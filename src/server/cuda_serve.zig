//! Shared ROCm/CUDA batched serving worker.
//! @section API Server
//!
//! The selected C shim supplies AMD HIP or NVIDIA CUDA execution; the
//! `cuda_serve` module name is shared by both native backends.
//!
//! One GPU **worker thread** runs the continuous-batching loop
//! (admit → prefill → `decodeBatch` → evict); many transport (HTTP) handler
//! threads `submit` requests concurrently and **stream each request's own tokens
//! incrementally** as the worker produces them. This is the threading model
//! proven token-identical to N isolated single-sequence runs by the `dbg_cuda
//! serve` harness (3a); 3b factors it into a reusable engine and adds the
//! per-token streaming registry the HTTP/SSE transport needs.
//!
//! ADDITIVE: the production single-sequence `decodeStep`/`prefillBatched` path is
//! untouched. The engine REUSES `Scheduler` + `ForwardGemma.decodeBatch` (proven
//! in increments 1+2); the only genuinely-new code here is the cross-thread
//! result registry + the GPU worker loop.
//!
//! Thread-safety model (identical to the 3a proof):
//!   * ALL GPU work (`decodeBatch`, prefill) runs ONLY on the worker thread. The
//!     CUDA shim rebinds the context per call (`cuCtxSetCurrent` at every entry),
//!     so a single GPU-owning thread needs no extra ceremony.
//!   * Cross-thread mutable state = the scheduler `pending` FIFO (handlers append
//!     via `enqueue`; worker drains via `admitNext`) + the per-request channel
//!     registry. Both are guarded by ONE `mutex`. Slot state (prefill / decode /
//!     append / release) and the scratch slices are worker-only and lock-free.
//!   * Each sequence's tokens depend only on its own slot KV + position (proven
//!     isolated in increment 1), so the nondeterministic admit/interleave ORDER
//!     across handler threads cannot change any sequence's output. Drafting
//!     (`draftSlot`, `draftSlots`) emits only what the verifier would have, so
//!     it cannot either.

const std = @import("std");
const host_io = @import("host_io");
const scheduler = @import("../scheduler/scheduler.zig");
const forwardgemma = @import("../compute/forward_cuda_gemma.zig");
const is_rocm = std.mem.eql(u8, @import("build_options").backend, "rocm");
const Inkling = if (is_rocm) @import("../compute/forward_inkling.zig").ForwardInkling else noreturn;
const Glimmer = if (is_rocm) @import("../compute/forward_glimmer.zig").ForwardGlimmer else noreturn;
const forwardcuda = @import("../compute/forward_cuda.zig");
const prefill_policy = @import("../compute/prefill_policy.zig");
const shim = @import("../cuda/c.zig").shim;
const mtp_policy = @import("mtp_policy.zig");
const candidate_sampler = @import("../compute/candidate_sampler.zig");
const request_pictures = @import("request_pictures.zig");
const prompt_turns = @import("prompt_turns.zig");
const slot_choice = @import("slot_choice.zig");
const slot_pipeline = @import("slot_pipeline.zig");
const slot_samplers = @import("slot_samplers.zig");

pub const MtpCapability = mtp_policy.Capability;
pub const SubmitOptions = struct {
    enable_mtp: ?bool = null,
    /// Sampling settings; null, or a model that cannot sample, decodes greedily.
    sampling: ?mtp_policy.Sampling = null,
    /// The pictures in the prompt, which live until the request has finished.
    pictures: []const request_pictures.Picture = &.{},
};
pub const MtpResult = mtp_policy.Result;

const log = std.log.scoped(.cuda_serve);

/// One line per request, in the same shape the Vulkan server emits, so the
/// benchmark harness records acceptance for ROCm server runs too
/// (tools/performance_suite.mjs parseZincSpeculative matches this prefix).
fn logMtpAcceptance(drafted: u64, accepted: u64, cycles: u64) void {
    const pct = if (drafted > 0)
        100.0 * @as(f64, @floatFromInt(accepted)) / @as(f64, @floatFromInt(drafted))
    else
        0.0;
    log.info("NextN/MTP: request accepted {d}/{d} draft tokens ({d:.1}%) over {d} cycles", .{ accepted, drafted, pct, cycles });
}

/// Architecture-dispatched GPU forward held by the serving engine. gemma4 dense
/// (`ForwardGemma`) and the qwen35/36 hybrid-SSM family (`ForwardCuda`) expose the
/// SAME batched serving primitives — `decodeBatch(tokens,positions,slots,out)` and
/// per-sequence slot-state alloc — only under different method names, so the engine
/// drives EITHER through this thin union. Effort 28 increment 4 (qwen serving): the
/// Scheduler / ReqChannel / worker threading are model-agnostic; only these calls
/// differ. The forward is owned by the caller (its frame outlives the engine).
pub const Forward = union(enum) {
    gemma: *forwardgemma.ForwardGemma,
    qwen: *forwardcuda.ForwardCuda,
    inkling: if (is_rocm) *Inkling else noreturn,
    /// Muse Glimmer 1.5 with packed weights (ZINC_GLIMMER_PACKED).
    glimmer: if (is_rocm) *Glimmer else noreturn,

    fn checkExecution(self: Forward) !void {
        const ctx = switch (self) {
            .gemma => |g| g.ctx,
            .qwen => |q| q.ctx,
            inline .inkling, .glimmer => |model| if (comptime is_rocm) model.ctx else unreachable,
        };
        if (shim.cuda_execution_failed(ctx) != 0) return error.GpuExecutionFailed;
    }

    fn computedPrefillTokens(self: Forward, total: usize) usize {
        return total -| switch (self) {
            inline .inkling, .glimmer => |model| if (comptime is_rocm) model.last_prefill_cached else unreachable,
            inline .gemma, .qwen => |f| f.last_prefill_cached,
        };
    }

    /// Have memory for the K/V of the prompt `tokens`. Only Qwen4's cache, with
    /// the start of the reply (ForwardCuda.holdPrompt), and Glimmer's take it as
    /// conversations grow.
    fn holdPrompt(self: Forward, slot: u32, tokens: []const u32) !void {
        switch (self) {
            .gemma, .inkling => {},
            .glimmer => |g| if (comptime is_rocm) try g.holdSlot(slot, @intCast(tokens.len)) else unreachable,
            .qwen => |q| try q.holdPrompt(slot, tokens),
        }
    }

    /// Whether `slot` can have a text of `rows` tokens while the requests in the
    /// slots `beside` go on. Qwen4's conversations can use system memory too.
    fn fits(self: Forward, slot: u32, rows: usize, pictures: bool, beside: []const u32) bool {
        return switch (self) {
            .gemma, .inkling => true,
            .qwen => |q| q.fitsSlot(slot, @intCast(rows), beside),
            .glimmer => |g| if (comptime is_rocm) g.fits(slot, @intCast(rows), pictures, beside) else unreachable,
        };
    }

    /// Have memory for the first `end` positions of `slot`, which decodes, or
    /// say whether it is there. Between passes: Qwen4's slots may share theirs,
    /// and then another's rows move. Glimmer's have theirs from `makeWay`.
    fn holdSlot(self: Forward, slot: u32, end: u32) !void {
        switch (self) {
            .gemma, .inkling, .glimmer => {},
            .qwen => |q| try q.holdSlot(slot, end),
        }
    }
    fn slotHasRows(self: Forward, slot: u32, end: usize) bool {
        return switch (self) {
            .gemma, .inkling, .glimmer => true,
            .qwen => |q| q.slotHasRows(slot, @intCast(end)),
        };
    }

    /// The prompt that `slot` reads has these pictures, until `closePictures`.
    /// Every prompt says so: Qwen4's tokens stand elsewhere behind some.
    fn openPictures(self: Forward, slot: u32, of_prompt: []const request_pictures.Picture) !void {
        switch (self) {
            .gemma, .inkling => if (of_prompt.len > 0) return error.PicturesUnavailable,
            .glimmer => |g| if (comptime is_rocm) g.setSlotPictures(slot, of_prompt) else unreachable,
            .qwen => |q| try q.openPictures(slot, of_prompt),
        }
    }
    fn closePictures(self: Forward, slot: u32) void {
        switch (self) {
            .gemma, .inkling => {},
            .glimmer => |g| if (comptime is_rocm) g.setSlotPictures(slot, &.{}) else unreachable,
            .qwen => |q| q.closePictures(slot),
        }
    }

    /// A request takes `slot`, or ended there: a conversation that waits for its
    /// next turn gives up memory for others.
    fn enterSlot(self: Forward, slot: u32) void {
        switch (self) {
            .gemma, .inkling => {},
            inline .qwen, .glimmer => |f| if (comptime @TypeOf(f) != noreturn) f.enterSlot(slot) else unreachable,
        }
    }
    fn leaveSlot(self: Forward, slot: u32) void {
        switch (self) {
            .gemma, .inkling => {},
            inline .qwen, .glimmer => |f| if (comptime @TypeOf(f) != noreturn) f.leaveSlot(slot) else unreachable,
        }
    }

    /// Between a prompt's chunks, ask `watch` whether to go on reading it
    /// (error.PromptStopped, error.PromptPaused); null reads every prompt to
    /// its end, as the other models always do.
    fn watchPrompt(self: Forward, watch: ?*PromptWatch) void {
        switch (self) {
            .gemma => {},
            inline .qwen, .inkling, .glimmer => |f| if (comptime @TypeOf(f) != noreturn) {
                f.prefill_check = if (watch) |w| .{ .context = w, .ask = PromptWatch.ask, .paused_at = w.paused_at } else null;
            },
        }
    }

    /// How many tokens of its prompt the request had read when it paused.
    fn promptPausedAt(self: Forward) usize {
        return switch (self) {
            .gemma, .inkling => unreachable,
            inline .qwen, .glimmer => |f| if (comptime @TypeOf(f) != noreturn) f.prefill_paused_at else unreachable,
        };
    }

    /// Whether a prompt can pause between two chunks for other requests: it
    /// goes on from what its slot keeps of it, as Qwen4's and Glimmer's do.
    fn promptsPause(self: Forward) bool {
        return switch (self) {
            .gemma, .inkling => false,
            .glimmer => |g| if (comptime is_rocm) g.slots > 1 and g.texts.reuse else unreachable,
            .qwen => |q| q.q4_slots != null and q.n_slots > 1 and (host_io.getenv("ZINC_PROMPT_CACHE") == null or !std.mem.eql(u8, host_io.getenv("ZINC_PROMPT_CACHE").?, "0")),
        };
    }

    fn allocSlots(self: Forward, nslots: u32, slot_ctx: u32) !void {
        switch (self) {
            .gemma => |g| try g.allocSlotKv(nslots, slot_ctx),
            .qwen => |q| try q.allocSlotState(nslots, slot_ctx),
            .inkling => |model| {
                if (comptime !is_rocm) unreachable;
                // Inkling's forward pass already owns one fixed-size sequence.
                if (nslots != 1 or slot_ctx != model.max_ctx) return error.InvalidParallelism;
            },
            .glimmer => |model| {
                if (comptime !is_rocm) unreachable;
                // Its caches were made for these slots.
                if (nslots != model.slots or slot_ctx != model.max_ctx) return error.InvalidParallelism;
            },
        }
    }
    fn freeSlots(self: Forward) void {
        switch (self) {
            .gemma => |g| g.freeSlotKv(),
            .qwen => |q| q.freeSlotState(),
            // Their deinit releases the sequences' buffers.
            .inkling, .glimmer => {},
        }
    }
    fn decodeBatch(self: Forward, tokens: []const u32, positions: []const u32, slots: []const u32, out: []u32) !void {
        try self.checkExecution();
        switch (self) {
            .gemma => |g| try g.decodeBatch(tokens, positions, slots, out),
            .qwen => |q| try q.decodeBatch(tokens, positions, slots, out),
            inline .inkling, .glimmer => |model| if (comptime is_rocm) try model.decodeBatch(tokens, positions, slots, out) else unreachable,
        }
        try self.checkExecution();
    }
    /// Whether several request slots may draft here: Qwen4's do (slotDrafting).
    fn slotsMayDraft(self: Forward) bool {
        return switch (self) {
            .qwen => |q| q.q4_slots != null,
            .glimmer => true,
            .gemma, .inkling => false,
        };
    }
    /// What a prompt finds in a free slot. Only the slots of Qwen4 and of the
    /// packed Glimmer engine keep prompts; the others are all alike, which
    /// keeps first-free admission.
    fn slotFit(self: Forward, slot: u32, tokens: []const u32) slot_choice.Fit {
        return switch (self) {
            inline .qwen, .glimmer => |f| if (comptime @TypeOf(f) != noreturn) .{
                .saved = f.slotPrefixReuse(slot, tokens),
                .lost = f.slotPrefixLoss(slot, tokens),
            } else unreachable,
            .gemma, .inkling => .{},
        };
    }
    /// The Qwen4 forward when `B` rows' slot passes may overlap
    /// (ForwardCuda.slotPipelineOk), else null.
    fn slotPipeline(self: Forward, B: usize) ?*forwardcuda.ForwardCuda {
        return switch (self) {
            .qwen => |q| if (B >= 2 and B <= slot_pipeline.max_rows and q.slotPipelineOk(@intCast(B))) q else null,
            .gemma, .inkling, .glimmer => null,
        };
    }
    /// Clear a reused slot's accumulated state before a new request prefills into
    /// it. No-op for gemma (attention-only, position-indexed KV overwritten on
    /// prefill); zeros the slot's SSM conv ring + recurrent state for qwen.
    fn resetSlot(self: Forward, slot: u32) !void {
        try self.checkExecution();
        switch (self) {
            .gemma => {},
            .qwen => |q| try q.resetSlot(slot),
            inline .inkling, .glimmer => |model| if (comptime is_rocm) try model.resetSlot(slot) else unreachable,
        }
        try self.checkExecution();
    }
    /// Batched prefill that writes state into the slot's per-sequence region.
    /// Falls back to per-token decodeBatch when unavailable (gemma or old build).
    fn prefillSlot(self: Forward, tokens: []const u32, slot: u32) !u32 {
        try self.checkExecution();
        const tok = switch (self) {
            .gemma => |g| try g.prefillBatchedSlot(tokens, slot),
            .qwen => |q| try q.prefillBatchedSlot(tokens, slot),
            inline .inkling, .glimmer => |model| if (comptime is_rocm) try model.prefillBatchedSlot(tokens, slot) else unreachable,
        };
        try self.checkExecution();
        return tok;
    }
};

/// Per-request published-token channel. The handler thread that submitted the
/// request OWNS this struct (it lives on the handler's stack/frame); the worker
/// appends generated tokens + flips `done`/`failed` under the engine mutex and
/// broadcasts. Registered by request id in `ServeEngine.registry`. ALL fields are
/// touched only under `ServeEngine.mutex` (the worker may realloc `tokens` while
/// the handler drains it, so the handler must copy out under the same lock).
pub const ReqChannel = struct {
    /// Tokens generated so far (worker appends under lock; `nextChunk` copies out).
    tokens: std.ArrayList(u32) = .empty,
    /// How many tokens the handler has already drained via `nextChunk`.
    consumed: usize = 0,
    /// True once the request finished (EOS or max_tokens) — no more tokens coming.
    done: bool = false,
    /// True if generation errored on the worker (GPU/alloc failure).
    failed: bool = false,
    /// For its client, when that was for want of memory: a smaller request
    /// still works. Written before `failed` is published.
    out_of_memory: ?[]const u8 = null,
    /// Transport disconnected or reached a stop sequence. The worker observes
    /// this under the mutex and releases the slot at the next token boundary.
    cancelled: bool = false,
    /// Written before done/failed is published; read after the channel drains.
    mtp: MtpResult = .{},
    /// The request's sampling settings and its prompt's pictures, set at submit.
    sampling: ?mtp_policy.Sampling = null,
    pictures: []const request_pictures.Picture = &.{},
    /// Per-request device timings. The worker records these before publishing
    /// completion; the HTTP handler reads them after `finished` is observed.
    prefill_tokens: u64 = 0,
    prefill_wall_ns: u64 = 0,
    prefill_includes_draft_priming: bool = false,
    decode_tokens: u64 = 0,
    decode_wall_ns: u64 = 0,
};

/// How far the prompt in a slot has been read.
const PromptProgress = struct {
    /// When its request got the slot, and the tokens there were to read then.
    since: u64 = 0,
    tokens: usize = 0,
    /// Tokens that need not run again.
    read: usize = 0,
    /// How often it paused, and where the last time.
    pauses: u32 = 0,
    paused_at: usize = 0,
    /// The log says that it waits for memory.
    told: bool = false,
};

/// Whether to go on reading a request's prompt. Its client is checked every
/// second meanwhile (nextChunkTimed), and other requests may want the device.
pub const PromptWatch = struct {
    engine: *ServeEngine,
    id: u64,
    /// Where the prompt paused last, 0 if it has not.
    paused_at: usize = 0,
    /// With `clock`, when its turn began and whether replies wait for theirs.
    clock: ?*host_io.Timer = null,
    since: u64 = 0,
    replies: bool = false,

    pub fn ask(context: *anyopaque) forwardcuda.PromptNext {
        const self: *PromptWatch = @ptrCast(@alignCast(context));
        const engine = self.engine;
        if (engine.requestCancelled(self.id)) return .give_up;
        const clock = self.clock orelse return .go_on;
        if (engine.arrivalFits()) return .pause;
        return if (self.replies and engine.turns.over(self.since, clock.read())) .pause else .go_on;
    }
};

/// Result of `nextChunk`: how many fresh tokens were copied into the caller's
/// buffer and whether the stream is now fully drained.
pub const Chunk = struct {
    n: usize,
    finished: bool,
    failed: bool,
};

/// Ranks a free slot for a request (`Scheduler.admitNextRanked`) by what its
/// prompt finds there (slot_choice.zig).
const SlotRanker = struct {
    fwd: Forward,
    choice: *const slot_choice.SlotChoice(scheduler_max),

    pub fn rank(self: SlotRanker, slot: u32, tokens: []const u32) i64 {
        return self.choice.rank(slot, self.fwd.slotFit(slot, tokens));
    }
};

pub const ServeEngine = struct {
    allocator: std.mem.Allocator,
    fwd: Forward,
    sched: scheduler.Scheduler,
    /// Stop token id (the tokenizer's EOS for real serving; overridable for the gate).
    eos: u32,
    /// Optional model-specific end-of-turn token (ATEM `<|eot|>`).
    eot: ?u32,
    slot_ctx: u32,
    /// Immutable after initialization, including successful context preparation.
    mtp_capability: MtpCapability = .{},
    /// Each slot's sampling request's sampler while it runs (only Qwen4
    /// samples); worker-only.
    samplers: slot_samplers.SlotSamplers(scheduler_max) = .{},
    /// With several slots that draft, each running request's MTP choice and
    /// counters; worker-only.
    slot_mtp: [scheduler_max]?MtpResult = @splat(null),
    /// Which free slot a prompt goes to; worker-only.
    choice: slot_choice.SlotChoice(scheduler_max) = .{},
    /// How prompts and replies share the device, and what each slot's prompt
    /// still has to read; worker-only.
    turns: prompt_turns.Turns = .{ .read_ns = 0 },
    prompts: [scheduler_max]PromptProgress = @splat(.{}),

    mutex: host_io.Mutex = .{},
    cond: host_io.Condition = .{},
    /// request id → channel. Entries inserted by `submit`, removed by `finish`.
    registry: std.AutoHashMapUnmanaged(u64, *ReqChannel) = .{},
    worker: ?std.Thread = null,
    stop: bool = false,

    /// Throughput counters (Effort 28, 3c — the aggregate-throughput gate). Only
    /// the worker thread writes them; `/stats` handler threads read via atomic
    /// load. `decode_*` cover the BATCHED decode step (the amortization win):
    /// `decode_tokens` sums the batch occupancy `ndec` per step, so
    /// decode_tokens/decode_wall_ns = aggregate decode tok/s and
    /// decode_tokens/decode_steps = mean batch occupancy. `prefill_*` cover the
    /// (still per-token B=1) prefill so the gate can see if admit dominates.
    decode_steps: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    decode_tokens: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    decode_wall_ns: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    prefill_tokens: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    prefill_wall_ns: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    peak_batch: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),

    /// Allocate slot-based per-sequence state + a scheduler with `nslots` concurrent
    /// slots, each `slot_ctx` tokens deep. The forward (`fwd`) must already be
    /// initialized; it may be EITHER a gemma or qwen forward (dispatched by `Forward`).
    pub fn init(
        allocator: std.mem.Allocator,
        fwd: Forward,
        nslots: u32,
        slot_ctx: u32,
        eos: u32,
        eot: ?u32,
    ) !ServeEngine {
        if (nslots == 0 or nslots > scheduler_max) return error.InvalidParallelism;
        try fwd.allocSlots(nslots, slot_ctx);
        errdefer fwd.freeSlots();
        const sched = try scheduler.Scheduler.init(allocator, nslots);
        const capability: MtpCapability = if (nslots != 1 and !fwd.slotsMayDraft())
            .{ .unavailable_reason = "MTP currently requires exactly one request slot." }
        else switch (fwd) {
            .gemma => .{ .unavailable_reason = "This model architecture does not expose the supported NextN/MTP layer." },
            .qwen => |q| prepareMtp(q),
            inline .inkling, .glimmer => |model| if (comptime is_rocm) prepareMtp(model) else unreachable,
        };
        // Once their drafters are there, whose caches count too.
        if (comptime is_rocm) switch (fwd) {
            inline .inkling, .glimmer => |model| model.keepPrompts(),
            .gemma, .qwen => {},
        };
        log.info("CUDA serve engine ready: {d} slots × {d} ctx, eos={d}, eot={?d}, mtp_supported={}, mtp_default={}", .{
            nslots, slot_ctx, eos, eot, capability.supports_mtp, capability.default_enabled,
        });
        return .{
            .allocator = allocator,
            .fwd = fwd,
            .sched = sched,
            .eos = eos,
            .eot = eot,
            .slot_ctx = slot_ctx,
            .mtp_capability = capability,
            .turns = .{ .read_ns = if (fwd.promptsPause()) promptTurnNs(host_io.getenv("ZINC_PROMPT_TURN_MS")) else 0 },
        };
    }

    /// ZINC_PROMPT_TURN_MS: how long a prompt is read while replies wait. 0
    /// reads it to its end.
    fn promptTurnNs(raw: ?[]const u8) u64 {
        const ms = std.fmt.parseInt(u32, raw orelse return prompt_turns.Turns.default_read_ns, 10) catch return prompt_turns.Turns.default_read_ns;
        return @as(u64, ms) * std.time.ns_per_ms;
    }

    fn prepareMtp(model: anytype) MtpCapability {
        if (model.mtpUnavailableReason()) |reason| return .{ .unavailable_reason = reason };
        const default_enabled = model.mtpDefaultEnabled();
        const previous = model.setMtpExecutionOverride(true);
        defer _ = model.setMtpExecutionOverride(previous);
        const prepared = model.mtpPrepare() catch |err| {
            log.warn("Draft setup failed ({s}); ordinary decode remains available", .{@errorName(err)});
            return .{ .unavailable_reason = "Draft preparation failed; ordinary decoding remains available." };
        };
        if (!prepared) return .{ .unavailable_reason = model.mtpUnavailableReason() orelse "Draft preparation did not produce a usable context." };
        return .{ .supports_mtp = true, .default_enabled = default_enabled, .unavailable_reason = "" };
    }

    /// Size Qwen4's runtime scratch now that the MTP state is made, so a
    /// context whose required scratch does not fit refuses to load instead of
    /// failing its first request (ForwardCuda.reserveRuntimeScratch).
    pub fn reserveRuntimeScratch(self: *ServeEngine) !void {
        switch (self.fwd) {
            .qwen => |q| try q.reserveRuntimeScratch(),
            .glimmer => |model| if (comptime is_rocm) try model.reserveSampling() else unreachable,
            .gemma, .inkling => {},
        }
    }

    pub fn mtpCapability(self: *const ServeEngine) MtpCapability {
        return self.mtp_capability;
    }

    /// Whether requests' temperature, top_p, top_k and seed take effect;
    /// otherwise every request decodes greedily.
    pub fn samplingSupported(self: *const ServeEngine) bool {
        return switch (self.fwd) {
            .qwen => |q| q.samplingSupported(),
            .glimmer => |model| if (comptime is_rocm) model.samplingSupported() else unreachable,
            .gemma, .inkling => false,
        };
    }

    pub fn deinit(self: *ServeEngine) void {
        self.samplers.deinit(self.allocator);
        self.registry.deinit(self.allocator);
        self.sched.deinit();
        self.fwd.freeSlots();
    }

    /// Spawn the GPU worker thread.
    pub fn start(self: *ServeEngine) !void {
        self.worker = try std.Thread.spawn(.{}, workerLoop, .{self});
    }

    /// Signal the worker to drain outstanding work and exit, then join it.
    pub fn shutdown(self: *ServeEngine) void {
        self.mutex.lock();
        self.stop = true;
        self.mutex.unlock();
        self.cond.broadcast();
        if (self.worker) |w| w.join();
        self.worker = null;
    }

    /// Submit a request: register its channel, enqueue the prompt, wake the worker.
    /// The caller MUST keep `prompt_tokens` alive until the request finishes
    /// (the `Request` borrows the slice), and call `finish(id)` afterward.
    /// @returns the request id (used to wait/finish).
    pub fn submit(self: *ServeEngine, prompt_tokens: []const u32, max_tokens: u32, chan: *ReqChannel) !u64 {
        return self.submitWithOptions(prompt_tokens, max_tokens, chan, .{});
    }

    pub fn submitWithOptions(self: *ServeEngine, prompt_tokens: []const u32, max_tokens: u32, chan: *ReqChannel, options: SubmitOptions) !u64 {
        const enabled = try mtp_policy.resolveRequest(self.mtp_capability, options.enable_mtp);
        if (prompt_tokens.len == 0) return error.EmptyPrompt;
        if (prompt_tokens.len >= self.slot_ctx) return error.ContextTooSmall;
        if (max_tokens == 0) return error.InvalidMaxTokens;
        const token_budget = @min(max_tokens, self.slot_ctx - @as(u32, @intCast(prompt_tokens.len)));
        self.mutex.lock();
        defer self.mutex.unlock();
        // Reserve registry space before enqueueing, so an allocation failure
        // cannot leave a queued request borrowing a handler's destroyed channel.
        try self.registry.ensureUnusedCapacity(self.allocator, 1);
        const id = try self.sched.enqueue(prompt_tokens, .{ .max_tokens = token_budget });
        chan.mtp = .{ .requested = options.enable_mtp, .enabled = enabled };
        chan.sampling = options.sampling;
        chan.pictures = options.pictures;
        self.registry.putAssumeCapacity(id, chan);
        self.cond.broadcast();
        return id;
    }

    pub fn cancel(self: *ServeEngine, chan: *ReqChannel) void {
        self.mutex.lock();
        chan.cancelled = true;
        self.mutex.unlock();
        self.cond.broadcast();
    }

    /// Block until fresh tokens are available for `chan` or it finishes, then copy
    /// up to `dst.len` newly-generated tokens into `dst` (all under the lock, since
    /// the worker may realloc `chan.tokens` concurrently). Returns the count copied
    /// and whether the stream is now fully drained. Loop calling this until
    /// `finished`.
    pub fn nextChunk(self: *ServeEngine, chan: *ReqChannel, dst: []u32) Chunk {
        self.mutex.lock();
        defer self.mutex.unlock();
        while (chan.tokens.items.len == chan.consumed and !chan.done and !chan.failed) {
            self.cond.wait(&self.mutex);
        }
        return takeChunkLocked(chan, dst);
    }

    /// As `nextChunk`, but once `timeout_ns` passes with nothing to read it
    /// returns an empty chunk that is not finished. A prefill sends no tokens
    /// for as long as it runs, so the handler wakes to check that its client
    /// is still there and cancels the request if not.
    pub fn nextChunkTimed(self: *ServeEngine, chan: *ReqChannel, dst: []u32, timeout_ns: u64) Chunk {
        self.mutex.lock();
        defer self.mutex.unlock();
        const timer = host_io.Timer.start() catch return takeChunkLocked(chan, dst);
        while (chan.tokens.items.len == chan.consumed and !chan.done and !chan.failed) {
            const waited = timer.read();
            if (waited >= timeout_ns) break;
            _ = self.cond.timedWait(&self.mutex, timeout_ns - waited);
        }
        return takeChunkLocked(chan, dst);
    }

    fn takeChunkLocked(chan: *ReqChannel, dst: []u32) Chunk {
        const avail = chan.tokens.items.len - chan.consumed;
        const n = @min(avail, dst.len);
        @memcpy(dst[0..n], chan.tokens.items[chan.consumed..][0..n]);
        chan.consumed += n;
        const drained = chan.consumed == chan.tokens.items.len;
        return .{
            .n = n,
            .finished = drained and (chan.done or chan.failed),
            .failed = chan.failed,
        };
    }

    pub const RequestCounts = struct { active: u32, queued: u32 };

    /// Requests submitted and not yet finished, split into those still waiting
    /// for a slot and those admitted. The registry and the scheduler's pending
    /// FIFO are both guarded by `mutex`; slot state is never read here.
    pub fn requestCounts(self: *ServeEngine) RequestCounts {
        self.mutex.lock();
        defer self.mutex.unlock();
        const in_flight: u32 = @intCast(self.registry.count());
        // Every pending request is registered, so pending <= in_flight; the
        // clamp keeps `active` from wrapping if that invariant ever breaks.
        const queued: u32 = @intCast(@min(self.sched.pending.items.len, in_flight));
        return .{ .active = in_flight - queued, .queued = queued };
    }

    /// Deregister + free a finished request's channel. Call once `done`/`failed`
    /// has been observed and all tokens drained.
    pub fn finish(self: *ServeEngine, id: u64, chan: *ReqChannel) void {
        self.mutex.lock();
        _ = self.registry.remove(id);
        self.mutex.unlock();
        chan.tokens.deinit(self.allocator);
    }

    pub fn executionFailed(self: *const ServeEngine) bool {
        self.fwd.checkExecution() catch return true;
        return false;
    }

    /// Write the cumulative throughput counters as JSON into `buf`. Lock-free
    /// (atomic loads) so `/stats` never contends the worker. The gate diffs two
    /// snapshots around each B-concurrent phase → pure decode tok/s + occupancy.
    pub fn statsJson(self: *ServeEngine, buf: []u8) ![]const u8 {
        return std.fmt.bufPrint(buf, "{{\"decode_steps\":{d},\"decode_tokens\":{d},\"decode_wall_ns\":{d}," ++
            "\"prefill_tokens\":{d},\"prefill_wall_ns\":{d},\"peak_batch\":{d}}}", .{
            self.decode_steps.load(.monotonic),
            self.decode_tokens.load(.monotonic),
            self.decode_wall_ns.load(.monotonic),
            self.prefill_tokens.load(.monotonic),
            self.prefill_wall_ns.load(.monotonic),
            self.peak_batch.load(.monotonic),
        });
    }

    // ── worker-thread internals ──────────────────────────────────────────────

    /// Append one token to a request's channel + wake its waiter (under lock).
    fn publish(self: *ServeEngine, id: u64, tok: u32) void {
        self.mutex.lock();
        if (self.registry.get(id)) |chan| {
            chan.tokens.append(self.allocator, tok) catch {
                chan.failed = true;
            };
        }
        self.mutex.unlock();
        self.cond.broadcast();
    }

    fn recordPrefillTiming(self: *ServeEngine, id: u64, tokens: usize, wall_ns: u64, includes_draft_priming: bool) void {
        self.mutex.lock();
        if (self.registry.get(id)) |chan| {
            chan.prefill_tokens += @intCast(tokens);
            chan.prefill_wall_ns += wall_ns;
            chan.prefill_includes_draft_priming = includes_draft_priming;
        }
        self.mutex.unlock();
    }

    fn recordDecodeTiming(self: *ServeEngine, id: u64, wall_ns: u64) void {
        self.recordDecodeTimingCount(id, 1, wall_ns);
    }

    fn recordDecodeTimingCount(self: *ServeEngine, id: u64, tokens: u64, wall_ns: u64) void {
        self.mutex.lock();
        if (self.registry.get(id)) |chan| {
            chan.decode_tokens += tokens;
            chan.decode_wall_ns += wall_ns;
        }
        self.mutex.unlock();
    }

    fn requestMtpResult(self: *ServeEngine, id: u64) MtpResult {
        self.mutex.lock();
        defer self.mutex.unlock();
        return if (self.registry.get(id)) |chan| chan.mtp else .{};
    }

    fn recordMtpResult(self: *ServeEngine, id: u64, result: MtpResult) void {
        self.mutex.lock();
        if (self.registry.get(id)) |chan| chan.mtp = result;
        self.mutex.unlock();
    }

    /// Why the model reads no pictures, or null if it does.
    pub fn picturesUnavailableReason(self: *const ServeEngine) ?[]const u8 {
        return switch (self.fwd) {
            .gemma, .inkling => request_pictures.unsupported,
            .glimmer => |g| if (comptime is_rocm) g.picturesUnavailableReason() else unreachable,
            .qwen => |q| if (q.q4 != null) q.picturesUnavailableReason() else request_pictures.unsupported,
        };
    }

    fn requestPictures(self: *ServeEngine, id: u64) []const request_pictures.Picture {
        self.mutex.lock();
        defer self.mutex.unlock();
        return if (self.registry.get(id)) |chan| chan.pictures else &.{};
    }

    fn requestCancelled(self: *ServeEngine, id: u64) bool {
        self.mutex.lock();
        defer self.mutex.unlock();
        return if (self.registry.get(id)) |chan| chan.cancelled else true;
    }

    fn publishChecked(self: *ServeEngine, id: u64, token: u32) !void {
        self.mutex.lock();
        defer self.mutex.unlock();
        const chan = self.registry.get(id) orelse return error.RequestGone;
        try chan.tokens.append(self.allocator, token);
        self.cond.broadcast();
    }

    /// Start sampling for the request in `slot_id` when it asked for a
    /// temperature and the model can sample (worker-only). Each slot's
    /// request gets its own sampler and seed, so its draws do not depend on
    /// the other requests decoding beside it.
    fn beginSampling(self: *ServeEngine, slot_id: u32, id: u64) void {
        switch (self.fwd) {
            .qwen => |q| self.beginSamplingWith(q, slot_id, id),
            .glimmer => |model| if (comptime is_rocm) self.beginSamplingWith(model, slot_id, id) else unreachable,
            .gemma, .inkling => {},
        }
    }

    fn beginSamplingWith(self: *ServeEngine, q: anytype, slot_id: u32, id: u64) void {
        self.mutex.lock();
        const request = if (self.registry.get(id)) |chan| chan.sampling else null;
        self.mutex.unlock();
        const wanted = request orelse return;
        if (wanted.temperature <= candidate_sampler.min_temperature or !q.samplingSupported()) return;
        const sampler = self.samplers.begin(self.allocator, slot_id, q.d.vocab, wanted) catch |err| {
            log.warn("request {d}: sampling unavailable ({s}); decoding greedily", .{ id, @errorName(err) });
            return;
        };
        q.setSlotSampler(slot_id, sampler) catch |err| {
            log.warn("request {d}: sampling unavailable ({s}); decoding greedily", .{ id, @errorName(err) });
            self.samplers.end(self.allocator, slot_id);
        };
    }

    /// Stop sampling for the request leaving `slot_id`, if it sampled, and
    /// free its sampler (worker-only; it finished, failed or was cancelled).
    fn endSampling(self: *ServeEngine, slot_id: u32) void {
        const sampler = self.samplers.get(slot_id) orelse return;
        switch (self.fwd) {
            .qwen => |q| {
                q.logSampling(sampler);
                q.setSlotSampler(slot_id, null) catch {};
            },
            .glimmer => |model| if (comptime is_rocm) {
                model.logSampling(sampler);
                model.setSlotSampler(slot_id, null) catch {};
            } else unreachable,
            .gemma, .inkling => {},
        }
        self.samplers.end(self.allocator, slot_id);
    }

    /// Prompt tokens before the last are not emitted, so a prefill that
    /// runs token by token draws only for the last (worker-only).
    fn pausePromptSampling(self: *ServeEngine, slot_id: u32, paused: bool) void {
        const sampler = self.samplers.get(slot_id) orelse return;
        switch (self.fwd) {
            .qwen => |q| q.setSlotSampler(slot_id, if (paused) null else sampler) catch {},
            .glimmer => |model| if (comptime is_rocm) model.setSlotSampler(slot_id, if (paused) null else sampler) catch {} else unreachable,
            .gemma, .inkling => {},
        }
    }

    /// The Qwen4 forward when its several request slots draft: a request does
    /// while it decodes alone (`draftSlot`) or with a few others (`draftSlots`).
    /// Null on a server with one slot, whose requests take `runMtpRequest`.
    fn slotDrafting(self: *const ServeEngine) ?*forwardcuda.ForwardCuda {
        if (self.sched.slots.len == 1 or !self.mtp_capability.supports_mtp) return null;
        return switch (self.fwd) {
            .qwen => |q| q,
            .gemma, .inkling, .glimmer => null,
        };
    }

    /// The packed Glimmer engine. Its passes hold every running request, each
    /// with a tree of drafts if it drafts (`decodeGlimmer`).
    fn glimmer(self: *const ServeEngine) ?*Glimmer {
        if (comptime !is_rocm) return null;
        return if (self.fwd == .glimmer) self.fwd.glimmer else null;
    }

    /// The request in `slot_id` drafts no more (worker-only).
    /// @returns Its MTP result, or null where `runMtpRequest` records it.
    fn endSlotMtp(self: *ServeEngine, slot_id: u32) ?MtpResult {
        var result = self.slot_mtp[slot_id] orelse return null;
        self.slot_mtp[slot_id] = null;
        if (self.slotDrafting()) |q| q.slotMtpEnd(slot_id);
        if (result.cycles > 0) logMtpAcceptance(result.drafted, result.accepted, result.cycles);
        // Its tokens after the first came from passes it shared.
        if (result.enabled and !result.used and result.fallback_reason == null and self.sched.slots[slot_id].?.generated_tokens.items.len > 1)
            result.fallback_reason = "Decoded together with other requests, without drafts.";
        return result;
    }

    /// Mark a request finished (worker-only): flip its channel `done`, free the slot.
    fn finishSlot(self: *ServeEngine, slot_id: u32) void {
        self.endSampling(slot_id);
        const mtp = self.endSlotMtp(slot_id);
        const req = &self.sched.slots[slot_id].?;
        const id = req.id;
        req.transition(.completed) catch {};
        self.mutex.lock();
        if (self.registry.get(id)) |chan| {
            if (mtp) |result| chan.mtp = result;
            chan.done = true;
        }
        self.mutex.unlock();
        self.cond.broadcast();
        self.choice.leave(slot_id);
        self.fwd.leaveSlot(slot_id);
        self.sched.release(slot_id); // worker-only; frees the slot for a waiter
    }

    /// `failSlot`, telling the client when `err` is a conversation or a picture
    /// that needs more memory than there is.
    fn failSlotWith(self: *ServeEngine, slot_id: u32, err: anyerror) void {
        self.mutex.lock();
        if (self.registry.get(self.sched.slots[slot_id].?.id)) |chan| chan.out_of_memory = switch (err) {
            error.KvCacheDoesNotFit => "The system has too little free memory for a conversation this long",
            error.OutOfMemory => if (self.fwd != .glimmer) null else if (chan.pictures.len > 0)
                "The card has too little free memory for this conversation and its pictures"
            else
                "The card has too little free memory for a conversation this long",
            error.CudaBufferAllocFailed => if (chan.pictures.len > 0) "The card has too little free memory for a picture this large" else null,
            else => null,
        };
        self.mutex.unlock();
        self.failSlot(slot_id);
    }

    /// Mark a request failed (worker-only) and free its slot.
    fn failSlot(self: *ServeEngine, slot_id: u32) void {
        self.endSampling(slot_id);
        const mtp = self.endSlotMtp(slot_id);
        const req = &self.sched.slots[slot_id].?;
        const id = req.id;
        req.transition(.failed) catch {};
        self.mutex.lock();
        if (self.registry.get(id)) |chan| {
            if (mtp) |result| chan.mtp = result;
            chan.failed = true;
        }
        self.mutex.unlock();
        self.cond.broadcast();
        self.choice.leave(slot_id);
        self.fwd.leaveSlot(slot_id);
        self.sched.release(slot_id);
    }

    fn requestShouldStop(self: *ServeEngine, req: anytype) bool {
        if (self.requestCancelled(req.id)) return true;
        return self.requestEnded(req);
    }

    /// The request reached its token budget or emitted EOS or EOT.
    fn requestEnded(self: *ServeEngine, req: anytype) bool {
        if (req.shouldStop(self.eos)) return true;
        const eot = self.eot orelse return false;
        if (req.generated_tokens.items.len == 0) return false;
        return req.generated_tokens.items[req.generated_tokens.items.len - 1] == eot;
    }

    /// Append to the request of each live row what a pass decoded for it, and
    /// publish that: `tokens[r]` for slot `slots[r]`. One lock and one
    /// broadcast do it for all rows, record the pass's decode time (null
    /// without a timer) and read the cancel flags. A request ends at its end
    /// token or its budget and drops what the pass decoded past that. It, or a
    /// cancelled one, frees its slot and clears its `live`.
    fn publishRows(self: *ServeEngine, slots: []const u32, live: []bool, tokens: []const []const u32, elapsed: ?u64) void {
        var count: [slot_pipeline.max_rows]usize = @splat(0);
        var ended: [slot_pipeline.max_rows]bool = @splat(false);
        var rows: u64 = 0;
        var appended: u64 = 0;
        for (slots, live, tokens, 0..) |slot, *alive, row, r| {
            if (!alive.*) continue;
            const req = &self.sched.slots[slot].?;
            for (row) |tok| {
                req.appendToken(tok) catch {
                    self.failSlot(slot);
                    alive.* = false;
                    break;
                };
                count[r] += 1;
                ended[r] = self.requestEnded(req);
                if (ended[r]) break;
            }
            if (!alive.*) continue;
            rows += 1;
            appended += count[r];
        }
        self.mutex.lock();
        for (slots, live, tokens, 0..) |slot, alive, row, r| {
            if (!alive) continue;
            const req = &self.sched.slots[slot].?;
            const chan = self.registry.get(req.id) orelse {
                ended[r] = true;
                continue;
            };
            chan.tokens.appendSlice(self.allocator, row[0..count[r]]) catch {
                chan.failed = true;
            };
            if (elapsed) |ns| if (ns != 0) {
                chan.decode_tokens += count[r];
                chan.decode_wall_ns += ns;
            };
            if (chan.cancelled) ended[r] = true;
        }
        self.mutex.unlock();
        self.cond.broadcast();
        if (elapsed) |ns| {
            _ = self.decode_wall_ns.fetchAdd(ns, .monotonic);
            _ = self.decode_tokens.fetchAdd(appended, .monotonic);
            _ = self.decode_steps.fetchAdd(1, .monotonic);
            if (rows > self.peak_batch.load(.monotonic)) self.peak_batch.store(rows, .monotonic);
        }
        for (slots, live, 0..) |slot, *alive, r| {
            if (!alive.* or !ended[r]) continue;
            self.finishSlot(slot);
            alive.* = false;
        }
    }

    /// slot_pipeline's device: the Qwen4 forward's slot passes.
    const SlotPassDevice = struct {
        q: *forwardcuda.ForwardCuda,

        pub fn beginHost(self: *SlotPassDevice, tokens: []const u32, positions: []const u32, slots: []const u32) !void {
            try self.q.checkExecution();
            try self.q.slotPassBegin(.{ .host = tokens }, positions, slots);
        }
        pub fn beginPrevious(self: *SlotPassDevice, positions: []const u32, slots: []const u32) !void {
            try self.q.slotPassBegin(.previous, positions, slots);
        }
        pub fn continueWith(self: *SlotPassDevice, tokens: []const u32) !void {
            try self.q.slotPassContinue(tokens);
        }
        pub fn finish(self: *SlotPassDevice, out: []u32) !void {
            try self.q.slotPassFinish(out);
        }
        pub fn abort(self: *SlotPassDevice) void {
            self.q.slotPassAbort();
        }
    };

    /// slot_pipeline's host: the requests in the pass's slots. It does
    /// per pass what the worker loop does after an ordinary pass, with one
    /// lock and one wake-up for all rows instead of several per row.
    const SlotPassHost = struct {
        engine: *ServeEngine,
        timer: *?host_io.Timer,
        /// When the last pass's tokens arrived, or the first pass began:
        /// each pass's decode time runs from there to its tokens.
        last_ns: u64,

        pub fn mayRunAhead(self: *SlotPassHost, slots: []const u32, live: []const bool) bool {
            const e = self.engine;
            var rows: [slot_pipeline.max_rows]slot_pipeline.RowState = undefined;
            e.mutex.lock();
            defer e.mutex.unlock();
            const due = self.promptDue();
            for (slots, live, rows[0..slots.len]) |slot, alive, *row| {
                // A row whose request ended has released its slot.
                const req = if (e.sched.slots[slot]) |*r| r else return false;
                row.* = .{
                    .live = alive,
                    .generated = req.generated_tokens.items.len,
                    .max_tokens = req.params.max_tokens,
                    .cancelled = if (e.registry.get(req.id)) |chan| chan.cancelled else true,
                    .samples = e.samplers.samples(slot),
                    // The pass in flight has the token before the next one's.
                    .room = e.fwd.slotHasRows(slot, req.prompt_tokens.len + req.generated_tokens.items.len + 1),
                };
            }
            const arrival = e.sched.pending.items.len != 0 and e.sched.hasFreeSlot();
            return slot_pipeline.runAheadAllowed(rows[0..slots.len], arrival or due);
        }

        /// Whether a prompt waits whose turn has come, and not for memory. The
        /// caller holds the mutex.
        fn promptDue(self: *SlotPassHost) bool {
            const e = self.engine;
            const tm = if (self.timer.*) |*tm| tm else return false;
            return e.sched.pendingPrefill().len != 0 and e.turns.mayRead(tm.read()) and e.nextPromptLocked(self.timer) != null;
        }

        pub fn publish(self: *SlotPassHost, slots: []const u32, live: []bool, out: []const u32) void {
            var elapsed: ?u64 = null;
            if (self.timer.*) |*tm| {
                const now = tm.read();
                elapsed = now -| self.last_ns;
                self.last_ns = now;
            }
            var rows: [slot_pipeline.max_rows][]const u32 = undefined;
            for (rows[0..out.len], 0..) |*row, r| row.* = out[r..][0..1];
            self.engine.publishRows(slots, live, rows[0..out.len], elapsed);
        }

        pub fn fail(self: *SlotPassHost, slots: []const u32, live: []bool, err: anyerror) void {
            const e = self.engine;
            log.err("batched decode failed for {d} active request(s): {s}", .{ slots.len, @errorName(err) });
            for (slots, live) |slot, *alive| {
                if (alive.* and e.sched.slots[slot] != null) e.failSlot(slot);
                alive.* = false;
            }
        }
    };

    /// What prefillSlot leaves: the reply's first token, and whether the MTP
    /// block has seen the prompt too.
    const SlotPrefill = struct { token: u32, primed: bool = false };

    /// Prefill `prompt` into slot `slot_id`. With several slots that draft, a
    /// request that wants MTP also primes the slot's drafting.
    fn prefillSlot(self: *ServeEngine, slot_id: u32, prompt: []const u32) !SlotPrefill {
        if (comptime is_rocm) if (self.glimmer()) |model| {
            const drafts = if (self.slot_mtp[slot_id]) |mtp| mtp.enabled else false;
            _ = model.setSlotDrafting(slot_id, drafts);
            return .{ .token = try self.fwd.prefillSlot(prompt, slot_id), .primed = drafts };
        };
        const q = self.slotDrafting() orelse return .{ .token = try self.fwd.prefillSlot(prompt, slot_id) };
        const mtp = if (self.slot_mtp[slot_id]) |*r| r else return .{ .token = try self.fwd.prefillSlot(prompt, slot_id) };
        const previous = q.setMtpExecutionOverride(mtp.enabled);
        defer _ = q.setMtpExecutionOverride(previous);
        const token = try self.fwd.prefillSlot(prompt, slot_id);
        if (!mtp.enabled) return .{ .token = token };
        const primed = q.mtpPrime(prompt) catch |err| blk: {
            try self.fwd.checkExecution();
            log.warn("slot {d}: MTP priming failed ({s}); using ordinary slot decoding", .{ slot_id, @errorName(err) });
            break :blk false;
        };
        if (!primed) mtp.fallback_reason = "MTP priming failed; used ordinary decoding.";
        return .{ .token = token, .primed = primed };
    }

    /// One draft and verify cycle for the request in `slot_id`, the only one
    /// that decodes, with several slots that draft. The worker looks for new
    /// requests between cycles.
    /// @returns False when the request takes an ordinary step instead.
    fn draftSlot(self: *ServeEngine, slot_id: u32, timer_opt: *?host_io.Timer) bool {
        const q = self.slotDrafting() orelse return false;
        const mtp = if (self.slot_mtp[slot_id]) |*r| r else return false;
        if (!mtp.enabled) return false;
        const req = &self.sched.slots[slot_id].?;
        const output = req.generated_tokens.items;
        const t0 = if (timer_opt.*) |*tm| tm.read() else 0;
        const ready = q.slotMtpResume(slot_id, req.prompt_tokens, output) catch |err| {
            log.err("request {d} MTP decoding failed: {s}", .{ req.id, @errorName(err) });
            mtp.fallback_reason = "MTP decoding failed after generation began.";
            self.failSlot(slot_id);
            return true;
        };
        if (!ready) {
            if (mtp.fallback_reason == null) {
                log.warn("request {d}: its slot cannot draft; using ordinary slot decoding", .{req.id});
                mtp.fallback_reason = "The slot could not draft; used ordinary decoding.";
            }
            return false;
        }
        if (timer_opt.*) |*tm| {
            const elapsed = tm.read() - t0;
            _ = self.decode_wall_ns.fetchAdd(elapsed, .monotonic);
            self.recordDecodeTimingCount(req.id, 0, elapsed);
        }
        var at: mtp_policy.Progress = .{
            .next = output[output.len - 1],
            .position = @intCast(req.prompt_tokens.len + output.len - 1),
            .produced = @intCast(output.len),
        };
        var context = MtpDecodeContext(forwardcuda.ForwardCuda){ .engine = self, .q = q, .slot_id = slot_id, .timer = timer_opt };
        const more = mtp_policy.decodeCycle(&context, self.mtpLimits(q, slot_id), &at, mtp) catch |err| {
            log.err("request {d} MTP decoding failed: {s}", .{ req.id, @errorName(err) });
            mtp.fallback_reason = "MTP decoding failed after generation began.";
            self.failSlot(slot_id);
            return true;
        };
        if (!more) self.finishSlot(slot_id);
        return true;
    }

    /// One cycle for the requests in `active`, all that decode: a token for
    /// each, and more for each whose drafts prove right. The worker looks for
    /// new requests between cycles.
    /// @returns False when none of them can draft: they take ordinary passes.
    fn draftSlots(self: *ServeEngine, active: []const u32, timer_opt: *?host_io.Timer) bool {
        const Qwen4 = forwardcuda.ForwardCuda;
        const q = self.slotDrafting() orelse return false;
        const n = active.len;
        if (n < 2 or n > Qwen4.slot_draft_requests) return false;
        // Where a pass has no room for a draft each, the oldest requests draft.
        // They leave sooner, and the others keep one long backlog for the MTP
        // block instead of many short ones.
        var by_age: [Qwen4.slot_draft_requests]u32 = undefined;
        const slots = by_age[0..n];
        @memcpy(slots, active);
        std.mem.sort(u32, slots, self, olderRequest);
        var requests: [Qwen4.slot_draft_requests]Qwen4.SlotDraftRequest = undefined;
        for (slots, requests[0..n]) |slot, *r| {
            const req = &self.sched.slots[slot].?;
            const output = req.generated_tokens.items;
            const wants = if (self.slot_mtp[slot]) |mtp| mtp.enabled else false;
            // Beside the next token, a draft is of use for every further one
            // that the reply has room for.
            const room = self.mtpLimits(q, slot).outputTokens() -| output.len -| 1;
            r.* = .{ .slot = slot, .prompt_len = @intCast(req.prompt_tokens.len), .output = output, .drafts = if (wants) @intCast(room) else 0 };
        }
        if (!q.slotDraftOk(requests[0..n])) return false;
        const t0 = if (timer_opt.*) |*tm| tm.read() else 0;
        var decoded: [Qwen4.slot_draft_requests]Qwen4.SlotDraftTokens = undefined;
        q.slotDraftCycle(requests[0..n], self.eos, decoded[0..n]) catch |err| {
            log.err("MTP decoding failed for {d} active request(s): {s}", .{ n, @errorName(err) });
            for (slots) |slot| {
                if (self.slot_mtp[slot]) |*mtp| if (mtp.enabled) {
                    mtp.fallback_reason = "MTP decoding failed after generation began.";
                };
                self.failSlot(slot);
            }
            return true;
        };
        var live: [Qwen4.slot_draft_requests]bool = @splat(true);
        var rows: [Qwen4.slot_draft_requests][]const u32 = undefined;
        for (slots, decoded[0..n], rows[0..n]) |slot, *d, *row| {
            row.* = d.tokens[0..d.n];
            if (d.drafted == 0) continue;
            const mtp = &self.slot_mtp[slot].?;
            mtp.used = true;
            mtp.cycles += 1;
            mtp.drafted += d.drafted;
            mtp.accepted += d.n - 1;
        }
        self.publishRows(slots, live[0..n], rows[0..n], if (timer_opt.*) |*tm| tm.read() - t0 else null);
        return true;
    }

    /// One pass for all running requests of a Glimmer server.
    fn decodeGlimmer(self: *ServeEngine, active: []const u32, timer_opt: *?host_io.Timer) bool {
        if (comptime !is_rocm) return false;
        const model = self.glimmer() orelse return false;
        if (active.len == 0) return true;
        const n = active.len;
        // The oldest draft where not all can.
        var by_age: [scheduler_max]u32 = undefined;
        const slots = by_age[0..n];
        @memcpy(slots, active);
        std.mem.sort(u32, slots, self, olderRequest);
        var texts: [scheduler_max]Glimmer.Text = undefined;
        for (slots, texts[0..n]) |slot, *t| {
            const req = &self.sched.slots[slot].?;
            const output = req.generated_tokens.items;
            const pos: u32 = @intCast(req.prompt_tokens.len + output.len - 1);
            const wants = if (self.slot_mtp[slot]) |mtp| mtp.enabled else false;
            const limits = self.mtpLimits(model, slot);
            t.* = .{ .slot = slot, .seed = output[output.len - 1], .pos = pos, .budget = if (wants) limits.draftBudget(@intCast(output.len), pos) else 0 };
        }
        const t0 = if (timer_opt.*) |*tm| tm.read() else 0;
        var cycles: [scheduler_max]Glimmer.Cycle = undefined;
        model.cycle(texts[0..n], self.eos, cycles[0..n]) catch |err| {
            log.err("decoding failed for {d} active request(s): {s}", .{ n, @errorName(err) });
            for (slots) |slot| {
                if (self.slot_mtp[slot]) |*mtp| if (mtp.enabled) {
                    mtp.fallback_reason = "MTP decoding failed after generation began.";
                };
                self.failSlot(slot);
            }
            return true;
        };
        var live: [scheduler_max]bool = @splat(true);
        var tokens: [scheduler_max][Glimmer.max_cycle_tokens]u32 = undefined;
        var rows: [scheduler_max][]const u32 = undefined;
        for (slots, cycles[0..n], tokens[0..n], rows[0..n]) |slot, c, *to, *row| {
            @memcpy(to[0..c.n_accepted], c.drafts[0..c.n_accepted]);
            to[c.n_accepted] = c.next_token;
            row.* = to[0 .. c.n_accepted + 1];
            if (c.n_drafted == 0) continue;
            const mtp = &self.slot_mtp[slot].?;
            mtp.used = true;
            mtp.cycles += 1;
            mtp.drafted += c.n_drafted;
            mtp.accepted += c.n_accepted;
        }
        self.publishRows(slots, live[0..n], rows[0..n], if (timer_opt.*) |*tm| tm.read() - t0 else null);
        return true;
    }

    fn olderRequest(self: *ServeEngine, a: u32, b: u32) bool {
        return self.sched.slots[a].?.id < self.sched.slots[b].?.id;
    }

    fn mtpLimits(self: *const ServeEngine, q: anytype, slot_id: u32) mtp_policy.DecodeLimits {
        const req = &self.sched.slots[slot_id].?;
        return .{
            .max_tokens = req.params.max_tokens,
            .initial_position = @intCast(req.prompt_tokens.len),
            .max_context = @min(self.slot_ctx, q.max_ctx),
            .eos = self.eos,
            .eot = self.eot,
            .draft_limit = if (comptime @hasDecl(@TypeOf(q.*), "draftLimit")) q.draftLimit() else 3,
        };
    }

    /// MTP owns the single-sequence KV while ordinary requests use slot KV.
    /// Reset and prefill the corresponding state at every request boundary.
    /// Every metadata update completes before finishSlot/failSlot wakes a reader.
    fn runMtpRequest(self: *ServeEngine, slot_id: u32, timer_opt: *?host_io.Timer) bool {
        // Several slots: prefillSlot and draftSlot.
        if (self.sched.slots.len != 1) return false;
        return switch (self.fwd) {
            .qwen => |q| self.runMtpWith(q, slot_id, timer_opt),
            .inkling => |model| if (comptime is_rocm) self.runMtpWith(model, slot_id, timer_opt) else unreachable,
            .gemma, .glimmer => false,
        };
    }

    fn runMtpWith(self: *ServeEngine, q: anytype, slot_id: u32, timer_opt: *?host_io.Timer) bool {
        const req = &self.sched.slots[slot_id].?;
        const id = req.id;
        var result = self.requestMtpResult(id);
        if (!result.enabled) return false;
        const previous = q.setMtpExecutionOverride(true);
        defer _ = q.setMtpExecutionOverride(previous);
        q.resetState() catch |err| {
            log.err("request {d} MTP state reset failed: {s}", .{ id, @errorName(err) });
            result.fallback_reason = "MTP state reset failed.";
            self.recordMtpResult(id, result);
            self.failSlot(slot_id);
            return true;
        };
        const pf_t0 = if (timer_opt.*) |*tm| tm.read() else 0;
        const seed = q.prefillBatched(req.prompt_tokens) catch |err| {
            if (@as(anyerror, err) == error.PromptStopped) {
                self.finishSlot(slot_id);
                return true;
            }
            self.fwd.checkExecution() catch {
                result.fallback_reason = "GPU execution failed during MTP prefill.";
                self.recordMtpResult(id, result);
                self.failSlot(slot_id);
                return true;
            };
            log.warn("request {d} MTP prefill failed ({s}); using ordinary slot decoding", .{ id, @errorName(err) });
            result.fallback_reason = "MTP prefill failed; used ordinary decoding.";
            self.recordMtpResult(id, result);
            return false;
        };
        const primed = q.mtpPrime(req.prompt_tokens) catch |err| blk: {
            self.fwd.checkExecution() catch {
                result.fallback_reason = "GPU execution failed during MTP priming.";
                self.recordMtpResult(id, result);
                self.failSlot(slot_id);
                return true;
            };
            log.warn("request {d} MTP priming failed ({s}); using ordinary slot decoding", .{ id, @errorName(err) });
            break :blk false;
        };
        if (!primed) {
            result.fallback_reason = "MTP priming failed; used ordinary decoding.";
            self.recordMtpResult(id, result);
            return false;
        }
        if (timer_opt.*) |*tm| {
            const elapsed = tm.read() - pf_t0;
            _ = self.prefill_wall_ns.fetchAdd(elapsed, .monotonic);
            const computed_tokens = self.fwd.computedPrefillTokens(req.prompt_tokens.len);
            _ = self.prefill_tokens.fetchAdd(computed_tokens, .monotonic);
            // The timer covers both the target prompt and the completed draft priming.
            self.recordPrefillTiming(id, computed_tokens, elapsed, true);
        }
        req.transition(.decoding) catch {};
        var context = MtpDecodeContext(@TypeOf(q.*)){ .engine = self, .q = q, .slot_id = slot_id, .timer = timer_opt };
        mtp_policy.runDecode(&context, self.mtpLimits(q, slot_id), seed, &result) catch |err| {
            log.err("request {d} MTP decoding failed: {s}", .{ id, @errorName(err) });
            result.fallback_reason = "MTP decoding failed after generation began.";
            self.recordMtpResult(id, result);
            self.failSlotWith(slot_id, err);
            return true;
        };
        self.recordMtpResult(id, result);
        if (result.cycles > 0) logMtpAcceptance(result.drafted, result.accepted, result.cycles);
        self.finishSlot(slot_id);
        return true;
    }

    fn MtpDecodeContext(comptime ForwardModel: type) type {
        const CycleResult = @typeInfo(@TypeOf(ForwardModel.mtpCycle)).@"fn".return_type.?;
        return struct {
            engine: *ServeEngine,
            q: *ForwardModel,
            slot_id: u32,
            timer: *?host_io.Timer,

            pub fn isCancelled(self: *@This()) bool {
                return self.engine.requestCancelled(self.engine.sched.slots[self.slot_id].?.id);
            }

            pub fn cycle(self: *@This(), seed: u32, pos: u32, budget: u32, eos: u32) CycleResult {
                const cycle_start = if (self.timer.*) |*tm| tm.read() else 0;
                const result = try self.q.mtpCycle(seed, pos, budget, eos);
                _ = self.engine.decode_steps.fetchAdd(1, .monotonic);
                if (self.timer.*) |*tm| {
                    const elapsed = tm.read() - cycle_start;
                    _ = self.engine.decode_wall_ns.fetchAdd(elapsed, .monotonic);
                    self.engine.recordDecodeTimingCount(self.engine.sched.slots[self.slot_id].?.id, 0, elapsed);
                }
                if (self.engine.peak_batch.load(.monotonic) < 1) self.engine.peak_batch.store(1, .monotonic);
                return result;
            }

            pub fn emit(self: *@This(), token: u32, is_decode: bool) !void {
                const req = &self.engine.sched.slots[self.slot_id].?;
                try req.appendToken(token);
                try self.engine.publishChecked(req.id, token);
                if (is_decode) {
                    _ = self.engine.decode_tokens.fetchAdd(1, .monotonic);
                    self.engine.recordDecodeTimingCount(req.id, 1, 0);
                }
            }
        };
    }

    /// Admit every pending arrival that fits a free slot, each into the slot
    /// that spares the most reading.
    fn admit(self: *ServeEngine, timer_opt: *?host_io.Timer) void {
        self.mutex.lock();
        defer self.mutex.unlock();
        while (self.sched.admitNextRanked(SlotRanker{ .fwd = self.fwd, .choice = &self.choice }) catch null) |slot| {
            const prompt = self.sched.slots[slot].?.prompt_tokens;
            const fit = self.fwd.slotFit(slot, prompt);
            self.choice.take(slot, fit);
            self.fwd.enterSlot(slot);
            self.prompts[slot] = .{ .since = if (timer_opt.*) |*tm| tm.read() else 0, .tokens = prompt.len -| fit.saved, .read = fit.saved };
        }
    }

    /// Whether a request waits that a free slot could take.
    fn arrivalFits(self: *ServeEngine) bool {
        self.mutex.lock();
        defer self.mutex.unlock();
        return self.sched.pending.items.len != 0 and self.sched.hasFreeSlot();
    }

    /// The slot whose prompt to read next, if one waits (prompt_turns.zig).
    fn nextPrompt(self: *ServeEngine, timer_opt: *?host_io.Timer) ?u32 {
        self.mutex.lock();
        defer self.mutex.unlock();
        return self.nextPromptLocked(timer_opt);
    }

    /// nextPrompt for a caller that holds the mutex.
    fn nextPromptLocked(self: *ServeEngine, timer_opt: *?host_io.Timer) ?u32 {
        var waiting: [scheduler_max]prompt_turns.Waiting = undefined;
        var by_age: [scheduler_max]u32 = undefined;
        const active = self.sched.activeDecoding();
        @memcpy(by_age[0..active.len], active);
        var n = active.len;
        const slots = self.sched.pendingPrefill();
        for (slots) |slot| if (self.holdsMemory(slot)) {
            by_age[n] = slot;
            n += 1;
        };
        const running = by_age[0..n];
        std.mem.sort(u32, running, self, olderRequest);
        for (slots, waiting[0..slots.len]) |slot, *w| {
            w.* = .{
                .slot = slot,
                .since = self.prompts[slot].since,
                .tokens = self.prompts[slot].tokens,
                .left = self.sched.slots[slot].?.text().len -| self.prompts[slot].read,
                .begun = self.holdsMemory(slot),
                .room = self.roomFor(slot, running),
            };
            if (w.room == .now or self.prompts[slot].told) continue;
            self.prompts[slot].told = true;
            log.info("request {d}, {d} prompt tokens, waits: others have the memory it needs", .{ self.sched.slots[slot].?.id, w.tokens });
        }
        const now = if (timer_opt.*) |*tm| tm.read() else 0;
        return if (self.turns.first(waiting[0..slots.len], now)) |w| w.slot else null;
    }

    /// Whether the prompt in `slot` was read in part and keeps its memory while
    /// it pauses, as a reply does. Glimmer's give theirs to others.
    fn holdsMemory(self: *const ServeEngine, slot: u32) bool {
        return self.fwd == .qwen and self.prompts[slot].pauses != 0;
    }

    /// Whether the prompt in `slot` has memory beside the requests in `running`,
    /// the oldest first. The caller holds the mutex.
    fn roomFor(self: *ServeEngine, slot: u32, running: []const u32) prompt_turns.Room {
        const req = &self.sched.slots[slot].?;
        // No less than `makeWay` asks for right after, or the reply would be put off again at once.
        const rows = req.text().len + @min(req.params.max_tokens -| req.generated_tokens.items.len, room_to_grow) + rows_ahead;
        const chan = self.registry.get(req.id);
        const pictures = if (chan) |c| c.pictures.len > 0 else false;
        if (running.len == 0 or self.fwd.fits(slot, rows, pictures, running)) return .now;
        // A cancelled one only leaves, and so does one whose channel is gone,
        // as in requestCancelled.
        if (if (chan) |c| c.cancelled else true) return .now;
        var older: usize = 0;
        while (older < running.len and self.olderRequest(running[older], slot)) older += 1;
        return if (self.fwd.fits(slot, rows, pictures, running[0..older])) .soon else .later;
    }

    /// Read the prompt in `slot_id` (batched, or token by token), publish the
    /// first generated token and promote the request to .decoding. Where
    /// prompts pause, it may take several calls: with `replies`, the turn that
    /// began at `since` ends when `turns` says so.
    fn readPrompt(self: *ServeEngine, slot_id: u32, timer_opt: *?host_io.Timer, since: u64, replies: bool) void {
        const fwd = self.fwd;
        const req = &self.sched.slots[slot_id].?;
        const prompt = req.text();
        const np = prompt.len;
        if (self.requestCancelled(req.id)) {
            self.finishSlot(slot_id);
            return;
        }
        const progress = &self.prompts[slot_id];
        const resumed = progress.pauses != 0;
        if (!resumed) self.beginSampling(slot_id, req.id);
        var watch = PromptWatch{ .engine = self, .id = req.id, .paused_at = progress.paused_at, .since = since, .replies = replies };
        if (self.turns.read_ns != 0) if (timer_opt.*) |*tm| {
            watch.clock = tm;
        };
        fwd.watchPrompt(&watch);
        defer fwd.watchPrompt(null);
        // They belong to the request, which may be over when this returns.
        const pictures = self.requestPictures(req.id);
        fwd.openPictures(slot_id, pictures) catch |err| {
            log.err("request {d} refused, {d} pictures: {s}", .{ req.id, pictures.len, @errorName(err) });
            self.failSlot(slot_id);
            return;
        };
        defer fwd.closePictures(slot_id);
        // Before any of the prompt runs: without this memory no
        // fallback below could finish it either.
        fwd.holdPrompt(slot_id, prompt) catch |err| {
            log.err("request {d} refused, {d} prompt tokens: {s}", .{ req.id, np, @errorName(err) });
            self.failSlotWith(slot_id, err);
            return;
        };
        if (!resumed and (self.slotDrafting() != null or fwd == .glimmer)) self.slot_mtp[slot_id] = self.requestMtpResult(req.id);
        if (self.runMtpRequest(slot_id, timer_opt)) return;
        const pf_t0 = if (timer_opt.*) |*tm| tm.read() else 0;
        // Clear any accumulated state from this slot's previous request
        // BEFORE prefilling the new one from pos=0 (qwen SSM recurrent state;
        // no-op for gemma). Slots are reused when nslots < concurrent clients.
        fwd.resetSlot(slot_id) catch |err| {
            log.err("request {d} slot reset failed: {s}", .{ req.id, @errorName(err) });
            self.failSlot(slot_id);
            return;
        };
        // Short single-slot MoE uses the same batched prefill and SSM
        // reduction as CLI, and a dense Qwen its kernels for short prompts.
        // Other short prompts keep per-token prefill; long prompts retain the
        // existing batched path.
        // A/B toggle: ZINC_BATCHED_PREFILL=0 disables (uses per-token fallback).
        const short_batched = switch (fwd) {
            .qwen => |q| q.useCliMoeSlotPrefill(np) or (np > 1 and q.readsShortPrompts()),
            .gemma, .inkling, .glimmer => false,
        };
        // Only a batched prefill has the rows of pictures.
        const use_batched = pictures.len > 0 or
            (np >= prefill_policy.batch_threshold or short_batched or fwd == .inkling or fwd == .glimmer) and
                (host_io.getenv("ZINC_BATCHED_PREFILL") == null or
                    !std.mem.eql(u8, host_io.getenv("ZINC_BATCHED_PREFILL").?, "0"));
        const batched = if (use_batched)
            (self.prefillSlot(slot_id, prompt) catch |err| blk: {
                if (err == error.PromptStopped) {
                    self.finishSlot(slot_id);
                    return;
                }
                if (err == error.PromptPaused) {
                    progress.pauses += 1;
                    progress.paused_at = fwd.promptPausedAt();
                    progress.read = progress.paused_at;
                    self.countPrefill(req.id, fwd.computedPrefillTokens(progress.read), pf_t0, timer_opt, false);
                    return;
                }
                if (pictures.len > 0) {
                    log.err("request {d} failed, a prompt with {d} pictures: {s}", .{ req.id, pictures.len, @errorName(err) });
                    self.failSlotWith(slot_id, err);
                    return;
                }
                log.warn("request {d} batched slot prefill failed ({s}); resetting before fallback", .{ req.id, @errorName(err) });
                // A failed chunk/layer may already have advanced the
                // recurrent state. Restart the fallback at position 0
                // only after clearing that partial state. A poisoned
                // GPU context fails reset and never enters fallback.
                fwd.resetSlot(slot_id) catch |reset_err| {
                    log.err("request {d} fallback reset failed: {s}", .{ req.id, @errorName(reset_err) });
                    self.failSlot(slot_id);
                    return;
                };
                break :blk null;
            })
        else
            null;
        // The MTP block sees a prompt only in a batched prefill.
        if (batched == null) if (self.slot_mtp[slot_id]) |*mtp| if (mtp.enabled) {
            mtp.fallback_reason = "The prompt was read token by token; used ordinary decoding.";
        };
        if (batched) |first| {
            self.countPrefill(req.id, fwd.computedPrefillTokens(np), pf_t0, timer_opt, first.primed);
            if (req.so_far.len > 0) log.info("request {d} goes on, {d} tokens into its reply", .{ req.id, req.generated_tokens.items.len }) else if (resumed)
                log.info("request {d}: {d} prompt tokens read, with {d} pauses for other requests", .{ req.id, np, progress.pauses });
            req.appendToken(first.token) catch {
                self.failSlot(slot_id);
                return;
            };
            req.transition(.decoding) catch {};
            self.publish(req.id, first.token);
            if (self.requestShouldStop(req)) self.finishSlot(slot_id);
        } else {
            // Fallback: per-token B=1 decodeBatch prefill (gemma or error).
            // A long prompt can spend minutes here after a failed
            // batched prefill, so a cancelled request (a client that
            // hung up) stops between tokens.
            var pos: u32 = 0;
            var tok: u32 = 0;
            var k: usize = 0;
            self.pausePromptSampling(slot_id, np > 1);
            while (k < np) : (k += 1) {
                if (self.requestCancelled(req.id)) {
                    // The handler that cancelled has set write_failed and only
                    // drains, and this prefill publishes no tokens, so no
                    // partial reply reaches a client.
                    log.info("request {d} cancelled during prefill at token {d}/{d}", .{ req.id, k, np });
                    self.finishSlot(slot_id);
                    break;
                }
                if (k + 1 == np and np > 1) self.pausePromptSampling(slot_id, false);
                var tk = [_]u32{prompt[k]};
                var ps = [_]u32{pos};
                var sl = [_]u32{slot_id};
                var ot = [_]u32{0};
                fwd.decodeBatch(&tk, &ps, &sl, &ot) catch |err| {
                    log.err("request {d} prefill failed at token {d}/{d}: {s}", .{ req.id, k + 1, np, @errorName(err) });
                    self.failSlot(slot_id);
                    break;
                };
                tok = ot[0];
                pos += 1;
            } else {
                self.countPrefill(req.id, np, pf_t0, timer_opt, false);
                req.appendToken(tok) catch {
                    self.failSlot(slot_id);
                    return;
                };
                req.transition(.decoding) catch {};
                self.publish(req.id, tok);
                if (self.requestShouldStop(req)) self.finishSlot(slot_id);
            }
        }
    }

    /// Where Glimmer's slots share their memory, every reply needs some for the
    /// next pass: the oldest have it first, and the youngest go on later if
    /// there is not enough.
    fn makeWay(self: *ServeEngine, timer_opt: *?host_io.Timer) void {
        if (comptime !is_rocm) return;
        const model = self.glimmer() orelse return;
        var by_age: [scheduler_max]u32 = undefined;
        const active = self.sched.activeDecoding();
        @memcpy(by_age[0..active.len], active);
        var slots = by_age[0..active.len];
        std.mem.sort(u32, slots, self, olderRequest);
        var i: usize = 0;
        while (i < slots.len) {
            const req = &self.sched.slots[slots[i]].?;
            if (model.holdSlot(slots[i], @intCast(req.prompt_tokens.len + req.generated_tokens.items.len + rows_ahead))) {
                i += 1;
            } else |err| {
                const last = slots[slots.len - 1];
                slots = slots[0 .. slots.len - 1];
                if (slots.len > 0) self.putOff(last, timer_opt) else {
                    log.err("request {d} ended after {d} tokens of context: {s}", .{ req.id, req.prompt_tokens.len + req.generated_tokens.items.len, @errorName(err) });
                    self.failSlotWith(last, err);
                }
            }
        }
    }

    /// The reply in `slot_id` goes on later: all of its text is then read like a
    /// prompt that paused, most of it from where the engine keeps it.
    fn putOff(self: *ServeEngine, slot_id: u32, timer_opt: *?host_io.Timer) void {
        const req = &self.sched.slots[slot_id].?;
        req.putOff() catch |err| return self.failSlotWith(slot_id, err);
        self.glimmer().?.putOff(slot_id);
        const len = req.text().len;
        self.prompts[slot_id] = .{ .since = if (timer_opt.*) |*tm| tm.read() else 0, .tokens = len, .read = len - 1, .pauses = 1 };
        log.info("request {d} goes on later, {d} tokens into its reply: others need the memory", .{ req.id, req.generated_tokens.items.len });
    }

    /// `tokens` prompt tokens of request `id` ran since `since`.
    fn countPrefill(self: *ServeEngine, id: u64, tokens: usize, since: u64, timer_opt: *?host_io.Timer, primed: bool) void {
        const tm = if (timer_opt.*) |*tm| tm else return;
        const elapsed = tm.read() - since;
        _ = self.prefill_wall_ns.fetchAdd(elapsed, .monotonic);
        _ = self.prefill_tokens.fetchAdd(tokens, .monotonic);
        self.recordPrefillTiming(id, tokens, elapsed, primed);
        self.turns.learn(tokens, elapsed);
    }

    fn workerLoop(self: *ServeEngine) void {
        const fwd = self.fwd;
        // Local copies of the scratch slot-id slices (scratch is reused across
        // pendingPrefill/activeDecoding; copying decouples iteration from it).
        var dec_buf: [scheduler_max]u32 = undefined;
        var tks: [scheduler_max]u32 = undefined;
        var pss: [scheduler_max]u32 = undefined;
        var sls: [scheduler_max]u32 = undefined;
        var out: [scheduler_max]u32 = undefined;
        // Monotonic timer for the 3c throughput counters; non-fatal if absent.
        var timer_opt: ?host_io.Timer = host_io.Timer.start() catch null;

        while (true) {
            // Wait for work (or shutdown) while idle — event-driven, no poll.
            self.mutex.lock();
            while (!self.stop and self.sched.isIdle()) self.cond.wait(&self.mutex);
            if (self.stop and self.sched.isIdle()) {
                self.mutex.unlock();
                break;
            }
            self.mutex.unlock();
            self.admit(&timer_opt);

            // PREFILL: read the prompts that wait, the most urgent first, until
            // the replies are due their turn. A request that comes meanwhile
            // may be more urgent than the one that was being read.
            while (self.nextPrompt(&timer_opt)) |slot_id| {
                const replies = self.sched.activeDecoding().len != 0;
                const since = if (timer_opt) |*tm| tm.read() else 0;
                if (replies and !self.turns.mayRead(since)) break;
                self.readPrompt(slot_id, &timer_opt, since, replies);
                if (timer_opt) |*tm| self.turns.readFor(since, tm.read());
                self.admit(&timer_opt);
            }

            // DECODE one batched step over the whole running batch (mixed
            // positions/slots) — the amortization win: weights read once for all B.
            self.makeWay(&timer_opt);
            const dec = self.sched.activeDecoding();
            @memcpy(dec_buf[0..dec.len], dec);
            var ndec: usize = 0;
            for (dec_buf[0..dec.len]) |slot_id| {
                const req = &self.sched.slots[slot_id].?;
                if (self.requestCancelled(req.id)) {
                    self.finishSlot(slot_id);
                    continue;
                }
                const gen_n = req.generated_tokens.items.len;
                const pos: u32 = @intCast(req.prompt_tokens.len + gen_n - 1);
                // Here rather than in a pass, which would fail for all of them.
                fwd.holdSlot(slot_id, pos + 1 + rows_ahead) catch |err| {
                    log.err("request {d} ended after {d} tokens of context: {s}", .{ req.id, pos + 1, @errorName(err) });
                    self.failSlotWith(slot_id, err);
                    continue;
                };
                tks[ndec] = req.generated_tokens.items[gen_n - 1];
                pss[ndec] = pos;
                sls[ndec] = slot_id;
                dec_buf[ndec] = slot_id;
                ndec += 1;
            }
            if (self.decodeGlimmer(dec_buf[0..ndec], &timer_opt)) continue;
            // A request that decodes alone drafts, and so do a few together, a
            // cycle a turn.
            if (ndec == 1 and self.draftSlot(dec_buf[0], &timer_opt)) continue;
            if (self.draftSlots(dec_buf[0..ndec], &timer_opt)) continue;
            if (ndec > 0) if (fwd.slotPipeline(ndec)) |q| {
                // Qwen4 slot rows: overlap the passes until the batch changes
                // (slot_pipeline.zig). ZINC_SLOT_PIPELINE=0 takes the
                // pass-by-pass path below.
                var dev: SlotPassDevice = .{ .q = q };
                var host: SlotPassHost = .{ .engine = self, .timer = &timer_opt, .last_ns = if (timer_opt) |*tm| tm.read() else 0 };
                slot_pipeline.run(&dev, &host, sls[0..ndec], tks[0..ndec], pss[0..ndec]);
                continue;
            };
            if (ndec > 0) {
                const dec_t0 = if (timer_opt) |*tm| tm.read() else 0;
                fwd.decodeBatch(tks[0..ndec], pss[0..ndec], sls[0..ndec], out[0..ndec]) catch |err| {
                    log.err("batched decode failed for {d} active request(s): {s}", .{ ndec, @errorName(err) });
                    for (dec_buf[0..ndec]) |slot_id| {
                        if (self.sched.slots[slot_id] != null) self.failSlotWith(slot_id, err);
                    }
                    continue;
                };
                var dec_elapsed: u64 = 0;
                if (timer_opt) |*tm| {
                    dec_elapsed = tm.read() - dec_t0;
                    _ = self.decode_wall_ns.fetchAdd(dec_elapsed, .monotonic);
                    _ = self.decode_tokens.fetchAdd(ndec, .monotonic);
                    _ = self.decode_steps.fetchAdd(1, .monotonic);
                    if (ndec > self.peak_batch.load(.monotonic))
                        self.peak_batch.store(ndec, .monotonic);
                }
                for (dec_buf[0..ndec], 0..) |slot_id, i| {
                    const req = &self.sched.slots[slot_id].?;
                    if (dec_elapsed != 0) self.recordDecodeTiming(req.id, dec_elapsed);
                    req.appendToken(out[i]) catch {
                        self.failSlot(slot_id);
                        continue;
                    };
                    self.publish(req.id, out[i]);
                    if (self.requestShouldStop(req)) self.finishSlot(slot_id);
                }
            }
        }
        log.info("CUDA serve worker exited", .{});
    }
};

/// Positions past its next token that a request has memory for when it goes
/// into a pass: more than any drafting cycle writes.
const rows_ahead: u32 = 256;

/// Tokens that a reply may add before the ones that run must make room again,
/// for a prompt to be read beside them.
const room_to_grow: u32 = 8192;

/// Upper bound on concurrent slots the worker's stack buffers can hold. The
/// scheduler enforces the real limit (`max_parallel`); this just sizes the
/// fixed worker scratch. 64 is far above any practical single-GPU batch.
const scheduler_max = 64;
