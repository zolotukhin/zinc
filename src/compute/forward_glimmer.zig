//! ROCm inference for Muse Glimmer 1.5 with its 4-bit weights packed for RDNA4.
//! @section Inference Runtime
//!
//! The file's superblocks have one scale and one minimum for 256 weights, so
//! they repack without loss into panels for the integer matrix instruction.
//! Every input of a product is rounded to 8 bits with a scale for the same 256
//! values. A pass takes up to 256 rows and streams each layer's weights once:
//! 16 rows cost as much as one, 64 a tenth more. A row's result does not
//! depend on the rows beside it (glimmer.cu), so a prompt in any chunks, a
//! token at a time, several texts together and a tree of drafts all give the
//! same bits.
const std = @import("std");
const host_io = @import("host_io");
const loader = @import("../model/loader_cuda.zig");
const GGMLType = @import("../model/gguf.zig").GGMLType;
const pipeline = @import("../cuda/pipeline.zig");
const buffer = @import("../cuda/buffer.zig");
const command = @import("../cuda/command.zig");
const shim = @import("../cuda/c.zig").shim;
const plan = @import("glimmer_rows.zig");
const launch_chain = @import("launch_chain.zig");
const tree = @import("draft_tree.zig");
const LongCopies = @import("prompt_lookup.zig").LongCopies;
const drafting = @import("glimmer_drafter.zig");
const memory = @import("glimmer_memory.zig");
const vision = @import("glimmer_vision.zig");
const pictures = @import("prompt_pictures.zig");
const sampling = @import("candidate_sampler.zig");
const slot_texts = @import("glimmer_texts.zig");
const prompt_memory = @import("prompt_memory.zig");
const prompt_store = @import("prompt_store.zig");
const PromptCheck = @import("forward_cuda.zig").PromptCheck;
const LogitAdjust = @import("kl_eval.zig").LogitAdjust;

const is_rocm = std.mem.eql(u8, @import("build_options").backend, "rocm");
const log = std.log.scoped(.forward_glimmer);
const Buffer = buffer.CudaBuffer;
const Token = plan.Token;
pub const source = @import("cuda_kernels.zig").glimmer;
/// This engine's module in the context (rocm_create_pipeline).
pub const kernel_module = 1;

const width = 6656;
const inner = 19968;
const heads = 32;
const kv_heads = 2;
const head_dim = 128;
const attn_width = heads * head_dim;
const n_layers = memory.n_layers;
const max_rows = plan.max_rows;
/// Rows of a pass whose next tokens are wanted.
const max_heads = plan.max_tree;
/// Matrix rows of a panel, and panels of a launch group.
pub const panel_rows = 16;
pub const group_panels = 8;
/// Bytes of a cache block, the keys and values of 16 positions of a K/V head,
/// and of their scales.
pub const block_bytes = memory.block_bytes;
pub const scale_bytes = memory.scale_bytes;
const partial_bytes = 8448;
/// Tokens of a slot's context without `-c`, where the card has room for them.
const default_context = 524288;
/// Device memory that stays free at least, for what HIP and others take later.
const headroom = 128 << 20;
/// Layers whose matrices share an allocation, except for `down`, which can
/// leave (glimmer_memory.zig). HIP gives out steps of 2 MiB: three layers fill
/// them to 0.2 MiB, where a buffer for each matrix wastes 172 MiB in all.
const layers_together = 3;
pub const rope_base = 500000.0;
/// Rows of a pass whose launches start early. With more, the launches are so
/// long that the time between them no longer counts, and blocks that wait for
/// their turn cost more than that.
const chained_rows = 64;
/// Blocks of threads that share a feed-forward launch, four to a processor, and
/// the ticket from which on they work on its second product (feed_forward in
/// glimmer.cu). Too early, they wait for the first; too late, the last ones end alone.
pub const feed_blocks = 128;
const feed_early = 275;
/// Turns attention scores into powers of two, for the exponential.
pub const query_scale = std.math.log2e / @sqrt(@as(f32, head_dim));

const Kernel = enum {
    glimmer_embed,
    glimmer_norm,
    glimmer_front_t1,
    glimmer_front_t2,
    glimmer_front_t4,
    glimmer_attention,
    glimmer_attention_fold_r1,
    glimmer_attention_fold_r2,
    glimmer_attention_fold_r8,
    glimmer_finish,
    glimmer_product_t1,
    glimmer_product_t2,
    glimmer_product_t4,
    glimmer_gate_up_t1,
    glimmer_gate_up_t2,
    glimmer_gate_up_t4,
    glimmer_gate_up_wide,
    glimmer_feed_t1,
    glimmer_feed_t2,
    glimmer_feed_t4,
    glimmer_head_t1,
    glimmer_head_t2,
    glimmer_head_t4,
    glimmer_best_token,
    glimmer_top_list,
    glimmer_commit,
    glimmer_check,
    glimmer_repack,
    glimmer_clear,
    glimmer_move,
};

pub const EmbedPush = extern struct { eps: f32, raw: u32 = 0 };
pub const NormPush = extern struct { tiles: u32, eps_after: f32, eps: f32, after: u32, first: u32, tap: u32 };
const FrontPush = extern struct { tiles: u32, rows: u32, rope: u32, eps: f32, query_scale: f32, slot_blocks: u32, head_blocks: u32, block_mask: u32 };
/// What rows see of a layer's caches, and where it is.
const View = extern struct { window: u32, slot_blocks: u32, head_blocks: u32, block_mask: u32 };
const AttentionPush = extern struct { view: View, spans: u32 };
const FoldPush = extern struct { view: View, tiles: u32 };
const FinishPush = extern struct { tiles: u32, spans: u32, kind: u32 };
pub const ProductPush = extern struct { groups: u32, tiles: u32, rows: u32, stride: u32 };
const FeedPush = extern struct { tiles: u32, rows: u32, early: u32, ticket: u32, ready: u32 };
pub const HeadPush = extern struct { tiles: u32, rows: u32, vocab: u32, blocks: u32, keep: u32 = 0 };
const TopPush = extern struct { blocks: u32, vocab: u32, want: u32, room: u32 };
const CommitPush = extern struct { record_rows: u32, slots: u32, window_blocks: u32, context_blocks: u32 };
const MovePush = extern struct { heads: u32, slots: u32, slot: u32, length: u32, first: u32, stride: u32, at: u32, save: u32 };
pub const CheckPush = extern struct { superblocks: u32, rounded: u32 = 0 };
pub const RepackPush = extern struct { groups: u32, first_panel: u32, split: u32, paired: u32 = 0 };

/// A product's input: 8-bit values, and a scale and a sum for each 256 of them.
pub const Input = struct {
    values: Buffer = none,
    scales: Buffer = none,

    pub fn init(ctx: ?*shim.CudaCtx, columns: usize, rows: usize) !Input {
        const groups = columns / 256;
        const tiles = rows / 16;
        var self: Input = .{ .values = try buffer.createBuffer(ctx, groups * tiles * 4096) };
        errdefer buffer.freeBuffer(&self.values);
        self.scales = try buffer.createBuffer(ctx, groups * tiles * 256);
        return self;
    }

    pub fn deinit(self: *Input) void {
        buffer.freeBuffer(&self.values);
        buffer.freeBuffer(&self.scales);
    }
};

/// Launches the kernels of a pass, in passes of up to `chained_rows` rows so
/// that they start early (launch_chain.zig).
pub const Launcher = struct {
    /// Blocks done, and whether one ever ran before its turn (take_turn in
    /// glimmer.cu); then the counts of `feed`.
    counts: Buffer = none,
    chain: launch_chain.Chain = .{},
    early: bool = false,
    /// The next launch waits in the queue for all before it.
    ordered: bool = true,
    /// The matrix that the next product reads.
    matrix: ?*const Buffer = null,
    /// What the feed-forward launches so far have moved their counts by.
    tickets: u32 = 0,
    ready: u32 = 0,

    pub fn init(ctx: ?*shim.CudaCtx) !Launcher {
        var self = Launcher{ .counts = try buffer.createBuffer(ctx, 64) };
        self.restart(ctx);
        return self;
    }

    /// Count from zero, after a pass that did not run to its end.
    pub fn restart(self: *Launcher, ctx: ?*shim.CudaCtx) void {
        buffer.upload(ctx, &self.counts, std.mem.asBytes(&@as([16]u32, @splat(0))));
        self.chain.total = 0;
        self.tickets = 0;
        self.ready = 0;
    }

    /// The launches that follow belong to a pass of `rows` rows.
    pub fn pass(self: *Launcher, rows: u32) void {
        self.early = is_rocm and rows <= chained_rows;
    }

    /// Before the first launch of a command, or behind one that is no part of the chain.
    pub fn begin(self: *Launcher) void {
        self.ordered = true;
        self.matrix = null;
        self.chain.begin();
    }

    /// The next product reads `matrix`: launches up to it may ask for its first pages.
    pub fn expect(self: *Launcher, matrix: *const Buffer) void {
        self.expectPart(matrix, 0, matrix.size);
    }

    /// The same for a product that reads `bytes` bytes from byte `first` on.
    pub fn expectPart(self: *Launcher, matrix: *const Buffer, first: usize, bytes: usize) void {
        if (!self.early) return;
        self.matrix = matrix;
        self.chain.expect(first, bytes);
    }

    /// Each block takes `room` bytes of shared memory or more, a product's what
    /// launch_chain.share says: small blocks that start early would otherwise
    /// crowd into the processors that fall idle first.
    pub fn launch(self: *Launcher, cmd: *command.CudaCommand, pipe: *const pipeline.CudaPipeline, grid: [3]u32, threads: u32, buffers: []const *const Buffer, push: anytype, room: u32) void {
        const Push = extern struct { push: @TypeOf(push), turn: launch_chain.Turn };
        const blocks = grid[0] * grid[1] * grid[2];
        const ahead = self.matrix orelse &self.counts;
        const is_product = buffers[0] == ahead;
        const all: Push = .{ .push = push, .turn = self.chain.next(blocks, is_product) };
        if (is_product) self.matrix = null;
        var list: [20]*const Buffer = undefined;
        @memcpy(list[0..buffers.len], buffers);
        list[buffers.len..][0..2].* = .{ &self.counts, ahead };
        const block = [3]u32{ threads, 1, 1 };
        if (comptime is_rocm) {
            if (self.early and !self.ordered)
                return cmd.dispatchUnordered(pipe, grid, block, list[0 .. buffers.len + 2], &all, @sizeOf(Push), launch_chain.padding(if (is_product) launch_chain.share(blocks) else room, pipe.shared_mem));
        }
        self.ordered = false;
        cmd.dispatch(pipe, grid, block, list[0 .. buffers.len + 2], &all, @sizeOf(Push), 0);
    }

    /// What tells the blocks of the next launch of `glimmer_feed`, `feed_blocks`
    /// of them, their work: both products of a feed-forward block, for up to 64 rows.
    pub fn feed(self: *Launcher, rows: u32, tiles: u32) FeedPush {
        const push = FeedPush{ .tiles = tiles, .rows = rows, .early = feed_early, .ticket = self.tickets, .ready = self.ready };
        // Every block draws one ticket too many before it ends.
        self.tickets +%= (2 * inner + width) / panel_rows / group_panels + feed_blocks;
        self.ready +%= inner / 256 / 3;
        return push;
    }
};

const Layer = struct {
    attn_norm: *const Buffer,
    after_attn: *const Buffer,
    ffn_norm: *const Buffer,
    after_ffn: *const Buffer,
    q_norm: *const Buffer,
    k_norm: *const Buffer,
    /// Query, gate, key and value rows, in that order.
    front: Buffer = none,
    out: Buffer = none,
    /// Panels of eight gate rows and the same eight up rows.
    gate_up: Buffer = none,
    down: Buffer = none,
    /// Views of this layer's part of the caches and of the last pass's records.
    cache: Cache = .{},
    record: Buffer = none,
};

const none = Buffer{ .handle = null, .size = 0 };

/// Blocks of texts and their scales, both [layer][slot][K/V head][block].
pub const Cache = struct {
    blocks: Buffer = none,
    scales: Buffer = none,

    /// What gets addresses only, for `memory.Pages` to put memory behind.
    pub const Reserved = enum { nothing, blocks, everything };

    pub fn init(ctx: ?*shim.CudaCtx, count: usize, reserved: Reserved) !Cache {
        var self = Cache{ .blocks = try (if (reserved != .nothing) buffer.reserveBuffer(ctx, count * block_bytes) else buffer.createBuffer(ctx, count * block_bytes)) };
        errdefer self.deinit();
        self.scales = try (if (reserved == .everything) buffer.reserveBuffer(ctx, count * scale_bytes) else buffer.createBuffer(ctx, count * scale_bytes));
        return self;
    }

    /// A view of `count` blocks.
    fn part(self: *const Cache, first: usize, count: usize) !Cache {
        return .{
            .blocks = try buffer.aliasBuffer(&self.blocks, first * block_bytes, count * block_bytes),
            .scales = try buffer.aliasBuffer(&self.scales, first * scale_bytes, count * scale_bytes),
        };
    }

    pub fn deinit(self: *Cache) void {
        buffer.freeBuffer(&self.blocks);
        buffer.freeBuffer(&self.scales);
    }
};

const sliding_layers = n_layers - n_layers / 4;
const global_layers = n_layers / 4;
/// Blocks of a slot's ring in one sliding layer.
const ring_blocks = kv_heads * (plan.ring / plan.block);
const row_bytes = global_layers * kv_heads * (block_bytes + scale_bytes);

/// While so many matrices are away, a pass has them all in time over PCIe 4.0
/// x16: a copy takes 2.4 ms, a pass 24 or more.
const hidden_away = 9;

/// What a slot takes with a drafter or without one.
fn slotMemory(drafts: bool) plan.SlotMemory {
    const Drafter = drafting.Drafter;
    const blocks = sliding_layers * ring_blocks + @as(u64, if (drafts) Drafter.ring_layers * Drafter.ring_blocks else 0);
    return .{ .fixed = blocks * (block_bytes + scale_bytes), .per_block = row_bytes };
}

/// Bytes of a layer's packed matrices: front, out, gate_up and down.
const layer_sizes = [_]usize{ panelBytes(2 * attn_width + 2 * kv_heads * head_dim, width), panelBytes(width, attn_width), panelBytes(2 * inner, width), panelBytes(width, inner) };

/// A row's most likely next token, and its logit before the model's scale and
/// soft cap.
pub const Next = extern struct { token: u32, logit: f32 };

/// What a pass leaves for the host. `lists`, where requests sample: for each
/// row a count, then that many of its logits, the largest among them.
const Results = extern struct {
    next: [max_heads]Next,
    lists: [max_heads * (roomFor(sampling.max_top_k) + 1)]sampling.Candidate,

    /// A list's places for the `want` largest logits and a few more.
    fn roomFor(want: u32) u32 {
        return want + want / 4 + 8;
    }
};

/// What moves rows of texts between the slots' caches and system memory
/// (glimmer_texts.zig): a kernel, since HIP's own copies do not take the pages.
const SlotCaches = struct {
    engine: *ForwardGlimmer,

    /// System memory that kernels read and write over the bus.
    pub const Memory = Buffer;

    pub fn alloc(self: SlotCaches, bytes: usize) ?Buffer {
        return prompt_memory.alloc(self.engine.ctx, bytes);
    }

    pub fn free(_: SlotCaches, far: *Buffer) void {
        buffer.freeBuffer(far);
    }

    pub fn makeRoom(self: SlotCaches, slot: u32, rows: u32) !void {
        try self.engine.makeRoom(slot, rows, true);
    }

    pub fn moveRows(self: SlotCaches, slot: u32, far: *const Buffer, first: u32, count: u32, direction: slot_texts.Direction) !void {
        const e = self.engine;
        const piece = prompt_store.segment_rows / plan.block;
        var cmd = try e.beginCommand();
        e.move(&cmd, &e.global, far, global_layers, count, .{ .heads = kv_heads, .slots = e.slots, .slot = slot, .length = e.context_blocks, .first = first, .stride = piece, .at = first % piece, .save = @intFromBool(direction == .save) });
        try finishCommand(&cmd);
    }

    const sliding_heads = sliding_layers * kv_heads;
    const draft_heads = drafting.Drafter.ring_layers * drafting.Drafter.ring_heads;

    pub fn ringBlockBytes(self: SlotCaches) usize {
        const heads_of_all: usize = if (self.engine.drafter != null) sliding_heads + draft_heads else sliding_heads;
        return heads_of_all * (block_bytes + scale_bytes);
    }

    /// The sliding layers' rings, then the drafter's.
    pub fn moveRings(self: SlotCaches, slot: u32, far: *const Buffer, first: u32, count: u32, direction: slot_texts.Direction) !void {
        const e = self.engine;
        const own = @as(usize, sliding_heads) * count * (block_bytes + scale_bytes);
        var rest = none;
        defer buffer.freeBuffer(&rest);
        if (e.drafter != null) rest = try buffer.aliasBuffer(far, own, far.size - own);
        var push = MovePush{ .heads = kv_heads, .slots = e.slots, .slot = slot, .length = plan.ring / plan.block, .first = first, .stride = count, .at = 0, .save = @intFromBool(direction == .save) };
        var cmd = try e.beginCommand();
        e.move(&cmd, &e.sliding, far, sliding_layers, count, push);
        if (e.drafter) |*d| {
            push.heads = drafting.Drafter.ring_heads;
            e.move(&cmd, &d.cache, &rest, drafting.Drafter.ring_layers, count, push);
        }
        try finishCommand(&cmd);
    }
};

pub const ForwardGlimmer = struct {
    allocator: std.mem.Allocator,
    ctx: ?*shim.CudaCtx,
    d: struct { vocab: u32, n_embd: u32 = width, n_layers: u32 = n_layers },
    max_ctx: u32,
    slots: u32,
    eps: f32,
    pipes: [@typeInfo(Kernel).@"enum".field_names.len]pipeline.CudaPipeline = @splat(.{ .handle = null, .max_threads = 0, .shared_mem = 0 }),
    launcher: Launcher = .{},
    layers: [n_layers]Layer,
    together: [std.math.divCeil(usize, n_layers, layers_together) catch unreachable]Buffer = @splat(none),
    embed: Buffer = none,
    output_norm: *const Buffer,
    head: Buffer = none,
    head_panels: u32,

    sliding: Cache = .{},
    global: Cache = .{},
    context_blocks: u32,
    /// Where the slots' contexts and the weights do not all fit
    /// (glimmer_memory.zig): what gives the caches their memory, how much there
    /// is of it while every layer's `down` is on the device, how much more if
    /// they leave, and what sends them away. At least `least_away` are
    /// (ZINC_GLIMMER_AWAY, to try it out on any card).
    pages: ?memory.Pages = null,
    cache_room: i64 = 0,
    leave: i64 = 0,
    others: i64 = std.math.maxInt(i64),
    matrices: memory.Matrices,
    least_away: u32,
    /// What each slot's request does. Only a server says so (keepPrompts).
    use: [plan.max_tree]Use = @splat(.runs),
    /// When that began, counted in changes.
    used_at: [plan.max_tree]u64 = @splat(0),
    changes: u64 = 0,
    /// Keys and values of a tree's rows, [layer][row][K/V head], and the
    /// blocks they make with what the caches hold, [row][K/V head][2].
    records: Buffer = none,
    tails: Buffer = none,

    hidden: Buffer = none,
    delta: Buffer = none,
    x: Input = .{},
    x_out: Input = .{},
    x_down: Input = .{},
    act: Buffer = none,
    act_done: Buffer = none,
    queries: Buffer = none,
    gates: Buffer = none,
    partials: Buffer = none,
    best: Buffer = none,
    /// `Results`, and the part of it that has the lists.
    results: Buffer = none,
    lists: Buffer = none,
    /// Every logit of the last pass's rows where a request samples, and views of each row.
    logits: Buffer = none,
    logit_rows: [max_heads]Buffer = @splat(none),
    /// Cosines and sines of positions 0..1023, and of every 1024th.
    fine: Buffer = none,
    coarse: Buffer = none,

    ids: Buffer = none,
    row_plan: Buffer = none,
    spans: [2]Buffer = @splat(none),
    kept: Buffer = none,
    span_plan: []plan.Span,
    /// Accepted rows of the last pass whose keys and values are not yet in the caches, and their tokens.
    pending: [plan.max_tree]plan.Kept = undefined,
    pending_ids: [plan.max_tree]u32 = undefined,
    n_pending: u32 = 0,

    /// What each slot's caches hold, and the texts set aside.
    texts: slot_texts.Texts(SlotCaches),
    /// Tokens of the last prompt that did not run again.
    last_prefill_cached: usize = 0,
    /// Asked between the passes of a prompt, where a client may be gone
    /// (error.PromptStopped) or others may wait for the card
    /// (error.PromptPaused: the same call reads on after `prefill_paused_at`).
    prefill_check: ?PromptCheck = null,
    prefill_paused_at: usize = 0,

    /// The picture encoder's file, the encoder once a picture has come, and what
    /// it made of the last ones.
    vision_path: ?[]const u8,
    encoder: ?vision.Encoder = null,
    seen: pictures.Seen = .{ .width = width },
    /// The pictures of the prompt that each slot reads.
    pictures: [plan.max_tree][]const pictures.Picture = @splat(&.{}),
    /// The pictures' rows in a pass, and their copy in pinned host memory.
    pictured: Buffer = none,
    staged: []f32 = &.{},

    /// The companion file, and what proposes drafts once it is loaded.
    drafter_path: ?[]const u8,
    drafter: ?drafting.Drafter = null,
    /// Rows of the pass in flight that go to the drafter with it: those from
    /// `draft_from` on, and the last ones before `draft_end`.
    fresh: Buffer = none,
    draft_from: u32 = 0,
    draft_end: u32 = 0,
    /// Whether the drafter's taps hold the last tree's rows.
    tapped: bool = false,
    trees: [drafting.max_texts]tree.Tree = @splat(.{ .steps = .{}, .depth = 0 }),
    proposals: [drafting.max_texts]tree.Proposal = undefined,
    /// When each slot's text goes on as a copy of an earlier part of itself, and the tokens of the copies in a pass.
    /// ZINC_MTP_LOOKUP=0: never.
    repeats: [plan.max_tree]LongCopies = @splat(.{}),
    repeated: [drafting.max_texts][tree.max_nodes]u32 = undefined,
    looks_up: bool,
    tree_size: tree.Size = .{ .ms = .{ 28.8, 30, 33 } },
    perf: struct {
        cycles: u32 = 0,
        draft_ms: f64 = 0,
        target_ms: f64 = 0,
        restore_ms: f64 = 0,
        catchup_ms: f64 = 0,
        lookup_cycles: u32 = 0,
        lookup_drafted: u32 = 0,
        lookup_accepted: u32 = 0,
        lookup_vetoed: u32 = 0,
    } = .{},
    log_cycles: bool = false,
    /// Whether the text in each slot drafts.
    drafting: [plan.max_tree]bool = @splat(false),

    /// The samplers of the slots whose requests do not take the likeliest token.
    samplers: [plan.max_tree]?*sampling.Sampler = @splat(null),
    adjust: LogitAdjust,
    /// The host's copy of `results`, the places of a list in it, and room for a
    /// row's logits and for what a sampler can draw of them.
    host: Results = undefined,
    room: u32 = 0,
    row: []f32 = &.{},
    listed: []sampling.Candidate = &.{},

    /// Of `model`, whose matrices are still in the GGUF mapping (loader.packsGlimmer).
    /// error.UnsupportedGlimmer means this engine cannot run the file.
    /// @param context Tokens of each slot; null takes `default_context`, or what fits.
    pub fn init(allocator: std.mem.Allocator, model: *const loader.Model, context: ?u32, slots: u32) !*ForwardGlimmer {
        const c = model.config;
        if (c.architecture != .muse_glimmer or c.hidden_dim != width or c.intermediate_dim != inner or c.n_layers != n_layers or
            c.n_heads != heads or c.head_dim != head_dim or c.sliding_window_size != plan.window)
            return error.UnsupportedGlimmer;
        if ((context orelse 1) == 0 or slots == 0 or slots > plan.max_tree) return error.InvalidContext;

        const table = try matrix(model, "token_embd.weight", c.vocab_size, width);
        const output_norm = try vector(model, "output_norm.weight", width);

        const self = try allocator.create(ForwardGlimmer);
        errdefer allocator.destroy(self);
        const span_plan = try allocator.alloc(plan.Span, 2 * plan.max_tasks);
        errdefer allocator.free(span_plan);
        self.* = .{
            .allocator = allocator,
            .ctx = model.ctx,
            .d = .{ .vocab = c.vocab_size },
            .max_ctx = 0,
            .slots = slots,
            .eps = c.rms_norm_eps,
            .layers = undefined,
            .output_norm = output_norm,
            .head_panels = headPanels(c.vocab_size),
            .context_blocks = 0,
            .span_plan = span_plan,
            .drafter_path = model.drafter_path,
            .vision_path = model.vision_path,
            .adjust = .of(c),
            .texts = .{ .allocator = allocator, .reuse = !std.mem.eql(u8, host_io.getenv("ZINC_PROMPT_CACHE") orelse "", "0") },
            .looks_up = !std.mem.eql(u8, host_io.getenv("ZINC_MTP_LOOKUP") orelse "", "0"),
            .matrices = .{ .ctx = model.ctx, .home = undefined, .bytes = 0 },
            .least_away = leastAway(),
        };
        for (&self.layers, &self.matrices.home, 0..) |*layer, *home, i| {
            home.* = &layer.down;
            layer.* = .{
                .attn_norm = try layerVector(model, i, "attn_norm.weight", width),
                .after_attn = try layerVector(model, i, "post_attention_norm.weight", width),
                .ffn_norm = try layerVector(model, i, "ffn_norm.weight", width),
                .after_ffn = try layerVector(model, i, "post_ffw_norm.weight", width),
                .q_norm = try layerVector(model, i, "attn_q_norm.weight", head_dim),
                .k_norm = try layerVector(model, i, "attn_k_norm.weight", head_dim),
            };
        }
        errdefer self.releaseBuffers();
        // A pass reads only its tokens' rows, 3.7 KB each.
        const small_card = model.placement.host_embeddings;
        self.embed = try (if (small_card) buffer.uploadHostWeights(self.ctx, table.ptr, table.len) else buffer.uploadMmap(self.ctx, table.ptr, table.len));
        for (@typeInfo(Kernel).@"enum".field_names, &self.pipes) |name, *pipe|
            pipe.* = try pipeline.createModulePipeline(self.ctx, kernel_module, source, name);
        self.launcher = try Launcher.init(self.ctx);
        self.results = try buffer.createBuffer(self.ctx, @sizeOf(Results));
        self.lists = try buffer.aliasBuffer(&self.results, @offsetOf(Results, "lists"), @sizeOf(@FieldType(Results, "lists")));
        try self.packWeights(model);
        try self.allocateState();
        try self.makeRotations(c.context_length);
        self.loadDrafter(small_card) catch |err| log.warn("Block drafter not loaded ({s}): replies come a token at a time", .{@errorName(err)});
        // The caches take what everything else has left.
        try self.fitContext(context, c.context_length);
        try self.allocateCaches();
        try self.matrices.set(self.awayWith(0) orelse return error.ContextDoesNotFit);
        log.info("Muse Glimmer 1.5, packed 4-bit weights: {d} slot(s) of {d} tokens, {d} rows a pass", .{ slots, self.max_ctx, max_rows });
        // tools/benchmark_matched_mtp.py takes the format from here.
        log.info("KV cache: q8, {d} bytes a token", .{slotMemory(false).per_block / plan.block});
        if (self.pages) |*pages| {
            const beside = memory.Pages.mostTokens(@intCast(@max(0, self.cache_room)), pages.ringBytes(), self.max_ctx);
            if (beside > 0)
                log.info("Up to {d} tokens of text fit beside all weights. With more in the slots, passes bring part of the weights from host memory: more of them, the more text there is", .{beside})
            else
                log.info("Not all weights fit this card. Passes bring the others from host memory: more of them, the more text there is", .{});
            if (self.others > 256 << 20) log.warn("Other programs hold {d} MiB of this card. Without them, more weights would fit", .{@divTrunc(self.others, 1 << 20)});
        }
        return self;
    }

    /// A slot without a request gives its memory to others that need it, and so
    /// does one whose request waits, if nothing else helps.
    const Use = enum { idle, waits, runs };

    pub fn deinit(self: *ForwardGlimmer) void {
        _ = shim.rocm_direct_launches(self.ctx, 0);
        const allocator = self.allocator;
        self.releaseBuffers();
        allocator.free(self.span_plan);
        allocator.destroy(self);
    }

    fn releaseBuffers(self: *ForwardGlimmer) void {
        self.texts.deinit(.{ .engine = self });
        self.matrices.deinit();
        if (self.drafter) |*d| d.deinit();
        if (self.encoder) |*e| e.deinit();
        self.seen.deinit(self.allocator);
        if (self.staged.len > 0) buffer.freeHost(self.staged);
        for (&self.layers) |*layer| {
            for ([_]*Buffer{ &layer.front, &layer.out, &layer.gate_up, &layer.down, &layer.record }) |b| buffer.freeBuffer(b);
            layer.cache.deinit();
        }
        for ([_]*Cache{ &self.sliding, &self.global }) |cache| cache.deinit();
        for (&self.together) |*b| buffer.freeBuffer(b);
        for ([_]*Input{ &self.x, &self.x_out, &self.x_down }) |input| input.deinit();
        for (&self.logit_rows) |*b| buffer.freeBuffer(b);
        for ([_]*Buffer{
            &self.lists,    &self.head,            &self.records, &self.tails,    &self.hidden,   &self.delta,    &self.act,
            &self.act_done, &self.queries,         &self.gates,   &self.partials, &self.best,     &self.results,  &self.logits,
            &self.fine,     &self.coarse,          &self.ids,     &self.row_plan, &self.spans[0], &self.spans[1], &self.kept,
            &self.fresh,    &self.launcher.counts, &self.embed,   &self.pictured,
        }) |b| buffer.freeBuffer(b);
        for (&self.pipes) |*pipe| pipeline.freePipeline(pipe);
        self.allocator.free(self.row);
        self.allocator.free(self.listed);
    }

    // ---- weights ------------------------------------------------------------

    fn tensor(model: *const loader.Model, name: []const u8, kind: GGMLType, dims: []const u64) !*const loader.LoadedTensor {
        const t = model.tensor_map.get(name) orelse return error.UnsupportedGlimmer;
        if (t.info.type_ != kind) return error.UnsupportedGlimmer;
        for (t.info.dims, 0..) |have, i| if (have != if (i < dims.len) dims[i] else 1) return error.UnsupportedGlimmer;
        return t;
    }

    /// A 4-bit matrix, which the loader leaves in the GGUF mapping.
    fn matrix(model: *const loader.Model, name: []const u8, rows: u64, columns: u64) ![]const u8 {
        return model.mappedBytes(try tensor(model, name, .q4_k, &.{ columns, rows }));
    }

    fn vector(model: *const loader.Model, name: []const u8, columns: u64) !*const Buffer {
        return &(try tensor(model, name, .f32, &.{columns})).gpu_buffer;
    }

    fn layerName(buf: []u8, layer: usize, suffix: []const u8) []const u8 {
        return std.fmt.bufPrint(buf, "blk.{d}.{s}", .{ layer, suffix }) catch unreachable;
    }

    fn layerVector(model: *const loader.Model, layer: usize, suffix: []const u8, columns: u64) !*const Buffer {
        var buf: [64]u8 = undefined;
        return vector(model, layerName(&buf, layer, suffix), columns);
    }

    const Part = struct { suffix: []const u8, rows: u32, columns: u32 };
    const layer_parts = [_]Part{
        .{ .suffix = "attn_q.weight", .rows = attn_width, .columns = width },
        .{ .suffix = "attn_gate.weight", .rows = attn_width, .columns = width },
        .{ .suffix = "attn_k.weight", .rows = kv_heads * head_dim, .columns = width },
        .{ .suffix = "attn_v.weight", .rows = kv_heads * head_dim, .columns = width },
        .{ .suffix = "attn_output.weight", .rows = width, .columns = attn_width },
        .{ .suffix = "ffn_gate.weight", .rows = inner, .columns = width },
        .{ .suffix = "ffn_up.weight", .rows = inner, .columns = width },
        .{ .suffix = "ffn_down.weight", .rows = width, .columns = inner },
    };

    /// Repack the matrices, a layer at a time, so that the device never holds much
    /// more than in the end.
    fn packWeights(self: *ForwardGlimmer, model: *const loader.Model) !void {
        const ctx = self.ctx;
        const head = try matrix(model, "output.weight", self.d.vocab, width);
        var data: [n_layers][layer_parts.len][]const u8 = undefined;
        for (&data, 0..) |*of, l| for (of, layer_parts) |*bytes, part| {
            var buf: [64]u8 = undefined;
            bytes.* = try matrix(model, layerName(&buf, l, part.suffix), part.rows, part.columns);
        };
        // A panel has room for one scale and one offset for 256 values: `results` counts those with more.
        buffer.upload(ctx, &self.results, std.mem.asBytes(&@as(u32, 0)));
        {
            var from = try buffer.uploadMmap(ctx, head.ptr, head.len);
            defer buffer.freeBuffer(&from);
            self.head = try panels(ctx, self.head_panels * panel_rows, width);
            var cmd = try command.beginCommand(ctx);
            self.check(&cmd, &from, self.d.vocab, width);
            self.clear(&cmd, &self.head);
            self.repack(&cmd, &from, &from, &self.head, self.d.vocab, width, 0, false);
            try finishCommand(&cmd);
        }
        var from: [layer_parts.len]Buffer = @splat(none);
        defer for (&from) |*b| buffer.freeBuffer(b);
        for (&from, data[0]) |*b, bytes| b.* = try buffer.createBuffer(ctx, bytes.len);
        for (&self.layers, &data, 0..) |*layer, *of, l| {
            const sizes = layer_sizes[0..3];
            const each = sizes[0] + sizes[1] + sizes[2];
            const share = &self.together[l / layers_together];
            var at = l % layers_together * each;
            if (at == 0) share.* = try buffer.createBuffer(ctx, @min(layers_together, n_layers - l) * each);
            for ([_]*Buffer{ &layer.front, &layer.out, &layer.gate_up }, sizes) |b, size| {
                b.* = try buffer.aliasBuffer(share, at, size);
                at += size;
            }
            layer.down = try panels(ctx, width, inner);
            var cmd = try command.beginCommand(ctx);
            for (&from, of, layer_parts) |*b, bytes, part| {
                if (shim.cuda_copy_mmap(ctx, b.handle, bytes.ptr, bytes.len) == 0) return error.CudaMmapUploadFailed;
                self.check(&cmd, b, part.rows, part.columns);
            }
            var panel: u32 = 0;
            for (from[0..4], layer_parts[0..4]) |*b, part| {
                self.repack(&cmd, b, b, &layer.front, part.rows, width, panel, false);
                panel += part.rows / panel_rows;
            }
            self.repack(&cmd, &from[4], &from[4], &layer.out, width, attn_width, 0, false);
            self.repack(&cmd, &from[5], &from[6], &layer.gate_up, 2 * inner, width, 0, true);
            self.repack(&cmd, &from[7], &from[7], &layer.down, width, inner, 0, false);
            try finishCommand(&cmd);
        }
        self.matrices.bytes = self.layers[0].down.size;
        var bad: u32 = 0;
        buffer.download(ctx, &self.results, std.mem.asBytes(&bad));
        if (bad != 0) {
            log.info("{d} superblocks have more than one scale: not a file for the packed engine", .{bad});
            return error.UnsupportedGlimmer;
        }
    }

    fn check(self: *ForwardGlimmer, cmd: *command.CudaCommand, b: *const Buffer, rows: u32, columns: u32) void {
        const superblocks = rows * (columns / 256);
        self.launchAlone(cmd, .glimmer_check, .{ groupsOf(superblocks, 4096), 1, 1 }, 256, &.{ b, &self.results }, CheckPush{ .superblocks = superblocks });
    }

    fn repack(self: *ForwardGlimmer, cmd: *command.CudaCommand, a: *const Buffer, b: *const Buffer, to: *const Buffer, rows: u32, columns: u32, first_panel: u32, split: bool) void {
        self.launchAlone(cmd, .glimmer_repack, .{ rows / panel_rows, columns / 256, 1 }, 128, &.{ a, b, to }, RepackPush{
            .groups = columns / 256,
            .first_panel = first_panel,
            .split = @intFromBool(split),
        });
    }

    fn clear(self: *ForwardGlimmer, cmd: *command.CudaCommand, b: *const Buffer) void {
        const bytes: u64 = b.size;
        self.launchAlone(cmd, .glimmer_clear, .{ @intCast(std.math.divCeil(u64, bytes, 65536) catch unreachable), 1, 1 }, 256, &.{b}, bytes);
    }

    // ---- state --------------------------------------------------------------

    /// Take `asked` tokens a slot, or as many as fit up to `default_context`.
    /// Where the slots' contexts are too much beside the weights, they share the
    /// memory: a slot gets what its text needs, and matrices make room for that.
    fn fitContext(self: *ForwardGlimmer, asked: ?u32, trained: u32) !void {
        const slot = slotMemory(self.drafter != null);
        const want = asked orelse @min(trained, default_context);
        const limit = textLimit();
        if (self.matrices.away == 0 and self.least_away == 0 and limit == null and
            fitsWhole(slot, shim.cuda_free_memory(self.ctx), want, asked != null, self.slots, trained))
        {
            self.max_ctx = want;
            self.context_blocks = plan.SlotMemory.blocksOf(want);
            return;
        }
        // The scales of the rings have their memory from the start.
        const rings = slot.fixed / (block_bytes + scale_bytes) * block_bytes;
        self.cache_room = self.freeMemory() - @as(i64, @intCast(self.slots * (slot.fixed - rings)));
        if (loader.hostMemoryFits(most_away_bytes)) self.leave = @intCast(self.matrices.mostFreed());
        if (limit) |bytes| {
            self.cache_room = @min(self.cache_room, bytes);
            self.leave = 0;
        }
        const most = memory.Pages.mostTokens(@intCast(@max(0, self.cache_room + self.leave)), rings, trained);
        if (most == 0) {
            log.err("The {d} MiB beside the weights are too few for a text", .{@divTrunc(self.cache_room, 1 << 20)});
            return error.ContextDoesNotFit;
        }
        if (asked) |tokens| if (tokens > most) {
            log.err("-c {d} does not fit: this card holds a text of {d} tokens; pass -c {d} or less", .{ tokens, most, most });
            return error.ContextDoesNotFit;
        };
        self.max_ctx = @min(want, most);
        self.context_blocks = memory.Pages.blocksOf(self.max_ctx);
        self.pages = .{
            .ctx = self.ctx,
            .cache = &self.global.blocks,
            .slots = self.slots,
            .piece_bytes = @as(usize, self.context_blocks) * block_bytes,
            .rests = .{
                .{ .cache = &self.sliding.blocks, .layers = sliding_layers, .bytes = ring_blocks * block_bytes },
                if (self.drafter) |*d| .{ .cache = &d.cache.blocks, .layers = drafting.Drafter.ring_layers, .bytes = drafting.Drafter.ring_blocks * block_bytes } else .{},
                .{ .cache = &self.global.scales, .layers = global_layers, .bytes = memory.Pages.scalesOf(self.context_blocks) },
            },
        };
        // No text shall fail for want of host memory once it runs.
        const all = self.slots * self.pages.?.bytesWith(memory.Pages.stepsFor(self.max_ctx));
        try self.matrices.copyOut(self.awayWith(@min(@as(i64, @intCast(all)), self.cache_room + self.leave)) orelse return error.ContextDoesNotFit);
    }

    /// Whether `slots` slots of `tokens` each fit `free` bytes and leave some
    /// for later: more if nobody asked for so many.
    fn fitsWhole(slot: plan.SlotMemory, free: u64, tokens: u32, asked: bool, slots: u32, trained: u32) bool {
        const spare = @as(u64, if (asked) 256 else 1024) << 20;
        return tokens <= slot.mostTokens(free -| spare, slots, trained);
    }

    /// ZINC_GLIMMER_TEXT_MB: the slots share so many MiB, and no matrix makes
    /// room for them, to try that out on any card.
    fn textLimit() ?i64 {
        return @as(i64, std.fmt.parseInt(u32, host_io.getenv("ZINC_GLIMMER_TEXT_MB") orelse return null, 10) catch return null) << 20;
    }

    /// What a server takes once every slot's text is as long as its context, for
    /// `zinc --check`, which loads nothing.
    pub const Planned = struct {
        context: u32,
        /// On the card: the weights with the drafter's, the slots' caches, and
        /// everything else. What HIP holds already when a program has started is
        /// not counted; on a 16 GB card a server gives some of it back
        /// (rocm_open_small).
        weights: u64,
        caches: u64,
        state: u64,
        /// Host memory for the matrices that make room and the vocabulary's tables.
        host: u64,
    };

    /// All matrices that can leave the card.
    pub const most_away_bytes = n_layers * layer_sizes[3];

    /// Null if that is too much. `free`: the card's memory now. `host_fits`:
    /// whether the host can hold `most_away_bytes`.
    pub fn planned(vocab: u32, trained: u32, asked: ?u32, slots: u32, free: u64, small_card: bool, drafts: bool, host_fits: bool) ?Planned {
        const Drafter = drafting.Drafter;
        const matrices = memory.Matrices{ .ctx = null, .home = undefined, .bytes = layer_sizes[3] };
        const tables = vocab * (width / 256 * 144 + @as(u64, if (drafts) Drafter.table_columns else 0));
        var p = Planned{ .context = asked orelse @min(trained, default_context), .weights = 0, .caches = 0, .state = if (small_card) 32 << 20 else 160 << 20, .host = 0 };
        p.weights = panelBytes(headPanels(vocab) * panel_rows, width) + if (small_card) 0 else tables;
        for (layer_sizes) |bytes| p.weights += n_layers * bytes;
        if (drafts) p.weights += Drafter.weight_bytes;
        const slot = slotMemory(drafts);
        const left = free -| (p.weights + p.state);
        if (fitsWhole(slot, left, p.context, asked != null, slots, trained)) {
            p.caches = slots * (slot.fixed + slot.per_block * plan.SlotMemory.blocksOf(p.context));
            if (small_card) p.host = tables;
            return p;
        }
        // The slots share what the weights leave, and what matrices leave for them.
        const room = left -| headroom;
        const all = room + if (host_fits) matrices.mostFreed() else 0;
        const most = memory.Pages.mostTokens(all, slot.fixed, trained);
        // What this misses by a step or two may fit the engine's own numbers.
        if (most == 0 or (asked orelse 0) > most + 8192) return null;
        p.context = asked orelse @min(p.context, most);
        const texts = slots * (slot.fixed + slot.per_block * memory.Pages.blocksOf(p.context));
        p.caches = @min(all, texts);
        const away = matrices.awayFor(p.caches -| room) orelse n_layers;
        p.weights -= (away -| memory.places) * matrices.bytes;
        p.host = away * matrices.bytes + if (small_card) tables else 0;
        return p;
    }

    /// Device memory that this engine can still take if every matrix is on it.
    /// HIP does not count what the runtime and other programs hold (`others`),
    /// and the driver still counts what HIP has just freed: the least they have
    /// differed by is what others hold. A desktop gets room for a quarter more.
    fn freeMemory(self: *ForwardGlimmer) i64 {
        const free: i64 = @intCast(shim.cuda_free_memory(self.ctx));
        const by_driver: i64 = @intCast(shim.cuda_total_memory(self.ctx) -| shim.rocm_memory_in_use(self.ctx));
        self.others = @min(self.others, @max(0, free - by_driver));
        return free - self.others - @max(headroom, @divTrunc(self.others, 4)) - @as(i64, @intCast(self.matrices.freed()));
    }

    /// ZINC_GLIMMER_AWAY: so many matrices at least are away.
    fn leastAway() u32 {
        const n = std.fmt.parseInt(u32, host_io.getenv("ZINC_GLIMMER_AWAY") orelse "0", 10) catch 0;
        return if (n == 0) 0 else std.math.clamp(n, memory.places + 1, n_layers);
    }

    /// How many matrices must be away for the pages that have memory and `more`
    /// bytes of others, or null if that is too much.
    fn awayWith(self: *const ForwardGlimmer, more: i64) ?u32 {
        const pages = if (self.pages) |*p| p else return self.least_away;
        const short = @as(i64, @intCast(pages.mapped())) + more - self.cache_room;
        if (short > self.leave) return null;
        return @max(self.least_away, self.matrices.awayFor(@intCast(@max(0, short))) orelse return null);
    }

    /// The same if a slot's text had `steps` steps of memory.
    fn awayWithSteps(self: *const ForwardGlimmer, slot: u32, steps: u32) ?u32 {
        const pages = &self.pages.?;
        return self.awayWith(@as(i64, @intCast(pages.bytesWith(steps))) - @as(i64, @intCast(pages.bytesOf(slot))));
    }

    /// Give a slot's text memory for its first `rows` positions. If `anew`, the
    /// text is another one, and the rest of what the last one had is free again.
    /// Texts that no request uses now make room before matrices whose absence
    /// slows the others down.
    fn makeRoom(self: *ForwardGlimmer, slot: u32, rows: u32, anew: bool) !void {
        const pages = if (self.pages) |*p| p else return;
        var steps = memory.Pages.stepsFor(rows);
        const had = pages.steps[slot];
        const opens = !pages.open[slot];
        if (steps < had and anew) steps = self.stepsToKeep(slot, steps);
        if (!opens and (steps == had or (steps < had and !anew))) return;
        var timer = try host_io.Timer.start();
        defer log.debug("Slot {d}: memory for {d} tokens in {d:.1} ms, {d} of {d} matrices away", .{
            slot, pages.steps[slot] * memory.Pages.step, @as(f64, @floatFromInt(timer.read())) / std.time.ns_per_ms, self.matrices.away, n_layers,
        });
        if (steps < had) {
            pages.cut(slot, steps);
            return self.matrices.set(self.awayWith(0) orelse self.matrices.away);
        }
        while (true) {
            const away = self.awayWithSteps(slot, steps);
            if ((away == null or away.? > @max(self.least_away, hidden_away)) and self.vacate(.idle, slot)) continue;
            if (away == null and self.vacate(.waits, slot)) continue;
            // Beside other requests this one can go on later (a server's makeWay).
            try self.matrices.set(away orelse {
                if (pages.mapped() == pages.bytesOf(slot)) log.err("No device memory for {d} tokens: other programs have taken it", .{rows});
                return error.OutOfMemory;
            });
            if (pages.grow(slot, steps)) break else |_| self.cache_room -= @intCast(4 * self.matrices.bytes);
        }
        if (opens) try self.clearScales(slot);
    }

    /// Take the memory of one other slot whose request does `use`. Its text goes
    /// to system memory: of those without a request the one that has had none the
    /// longest, and of those that wait the last to begin.
    fn vacate(self: *ForwardGlimmer, use: Use, except: u32) bool {
        const pages = &self.pages.?;
        var best: ?u32 = null;
        for (0..self.slots) |i| {
            const slot: u32 = @intCast(i);
            if (slot == except or self.use[slot] != use or !pages.open[slot]) continue;
            if (best == null or (self.used_at[slot] < self.used_at[best.?]) == (use == .idle)) best = slot;
        }
        const slot = best orelse return false;
        self.dropPending(slot);
        self.texts.leave(.{ .engine = self }, slot);
        pages.close(slot);
        return true;
    }

    fn setUse(self: *ForwardGlimmer, slot: u32, use: Use) void {
        self.use[slot] = use;
        self.changes += 1;
        self.used_at[slot] = self.changes;
    }

    /// A server's request takes the slot, or leaves it.
    pub fn enterSlot(self: *ForwardGlimmer, slot: u32) void {
        self.setUse(slot, .waits);
    }
    pub fn leaveSlot(self: *ForwardGlimmer, slot: u32) void {
        self.setUse(slot, .idle);
    }

    /// Whether a slot's text can have `rows` tokens beside those that the slots
    /// `beside` have now, also while its pictures are read.
    pub fn fits(self: *const ForwardGlimmer, slot: u32, rows: u32, has_pictures: bool, beside: []const u32) bool {
        const pages = if (self.pages) |*p| p else return true;
        var bytes = pages.bytesWith(memory.Pages.stepsFor(@min(rows, self.max_ctx)));
        if (has_pictures) bytes += vision.Encoder.most_device_bytes;
        for (beside) |other| if (other != slot) {
            bytes += pages.bytesOf(other);
        };
        return bytes <= @max(0, self.cache_room + self.leave);
    }

    /// Have memory for the first `rows` tokens of a text that runs, between two passes.
    pub fn holdSlot(self: *ForwardGlimmer, slot: u32, rows: u32) !void {
        try self.makeRoom(slot, @min(rows, self.max_ctx), false);
    }

    /// The reply in a slot goes on later, when prefillBatchedSlot gets its whole
    /// text: another one needs the memory first.
    pub fn putOff(self: *ForwardGlimmer, slot: u32) void {
        self.dropPending(slot);
        self.texts.putOff(.{ .engine = self }, slot);
        self.setUse(slot, .waits);
    }

    /// How much memory a slot keeps when its next text needs `steps` steps: also
    /// what holds rows of texts set aside, if every matrix still fits beside it.
    /// Otherwise those rows go to system memory.
    fn stepsToKeep(self: *ForwardGlimmer, slot: u32, steps: u32) u32 {
        const aside = memory.Pages.stepsFor(self.texts.rowsAside(slot));
        if (aside <= steps) return steps;
        // Another slot's text may need the memory soon.
        if (self.slots == 1 and self.awayWithSteps(slot, aside) == self.least_away) return aside;
        const step_rows: u32 = memory.Pages.step;
        self.texts.saveRows(.{ .engine = self }, slot, steps * step_rows, self.pages.?.steps[slot] * step_rows);
        return steps;
    }

    fn allocateCaches(self: *ForwardGlimmer) !void {
        const ctx = self.ctx;
        const shared = self.pages != null;
        const sliding_layer = @as(usize, self.slots) * ring_blocks;
        const global_layer = @as(usize, self.slots) * kv_heads * self.context_blocks;
        self.sliding = try .init(ctx, sliding_layers * sliding_layer, if (shared) .blocks else .nothing);
        self.global = try .init(ctx, global_layers * global_layer, if (shared) .everything else .nothing);
        if (self.drafter) |*d| try d.createRings(if (shared) .blocks else .nothing);
        for (&self.layers, 0..) |*layer, l| {
            layer.cache = if (kindOf(l) == .global)
                try self.global.part(l / 4 * global_layer, global_layer)
            else
                try self.sliding.part((l - l / 4) * sliding_layer, sliding_layer);
        }
        // Attention multiplies masked positions by zero, so their scales must be numbers. Any byte is one.
        var cmd = try command.beginCommand(ctx);
        for ([_]*const Buffer{ &self.sliding.scales, &self.tails, &self.act_done }) |b| self.clear(&cmd, b);
        if (!shared) self.clear(&cmd, &self.global.scales);
        try finishCommand(&cmd);
    }

    /// The same for the scales of a slot that has just got its memory.
    fn clearScales(self: *ForwardGlimmer, slot: u32) !void {
        const bytes = memory.Pages.scalesOf(self.context_blocks);
        var parts: [global_layers]Buffer = @splat(none);
        defer for (&parts) |*b| buffer.freeBuffer(b);
        for (&parts, 0..) |*b, layer| b.* = try buffer.aliasBuffer(&self.global.scales, (layer * self.slots + slot) * bytes, bytes);
        var cmd = try self.beginCommand();
        for (&parts) |*b| self.clear(&cmd, b);
        try finishCommand(&cmd);
    }

    fn allocateState(self: *ForwardGlimmer) !void {
        const ctx = self.ctx;
        const f = @sizeOf(f32);
        const record: usize = plan.max_tree * kv_heads * 512;
        self.records = try buffer.createBuffer(ctx, n_layers * record);
        self.tails = try buffer.createBuffer(ctx, plan.max_tree * kv_heads * 2 * (block_bytes + scale_bytes));
        for (&self.layers, 0..) |*layer, l| layer.record = try buffer.aliasBuffer(&self.records, l * record, record);
        self.hidden = try buffer.createBuffer(ctx, max_rows * width * f);
        self.delta = try buffer.createBuffer(ctx, max_rows * width * f);
        self.x = try Input.init(ctx, width, max_rows);
        self.x_out = try Input.init(ctx, attn_width, max_rows);
        self.x_down = try Input.init(ctx, inner, max_rows);
        self.act = try buffer.createBuffer(ctx, max_rows * inner * f);
        self.act_done = try buffer.createBuffer(ctx, inner / 256 * (max_rows / 16) * @sizeOf(u32));
        self.queries = try buffer.createBuffer(ctx, max_rows * kv_heads * 4096);
        self.gates = try buffer.createBuffer(ctx, max_rows * attn_width * f);
        self.partials = try buffer.createBuffer(ctx, max_rows * plan.max_spans * kv_heads * partial_bytes);
        self.best = try buffer.createBuffer(ctx, max_heads * (self.head_panels / group_panels) * 8);
        self.ids = try buffer.createBuffer(ctx, max_rows * @sizeOf(u32));
        self.row_plan = try buffer.createBuffer(ctx, max_rows * @sizeOf(plan.Row));
        for (&self.spans) |*b| b.* = try buffer.createBuffer(ctx, plan.max_tasks * @sizeOf(plan.Span));
        self.kept = try buffer.createBuffer(ctx, plan.max_tree * @sizeOf(plan.Kept));
    }

    /// cos and sin of position x frequency come from two tables by the
    /// addition formula: both are rounded once, however large the position.
    fn makeRotations(self: *ForwardGlimmer, positions: u32) !void {
        const pairs = head_dim / 2;
        const theta: f64 = rope_base;
        const steps = [2]usize{ 1024, positions / 1024 + 1 };
        for (steps, [_]f64{ 1, 1024 }, [_]*Buffer{ &self.fine, &self.coarse }) |count, stride, to| {
            const table = try self.allocator.alloc([2]f32, count * pairs);
            defer self.allocator.free(table);
            for (table, 0..) |*v, i| {
                const frequency = std.math.pow(f64, theta, -@as(f64, @floatFromInt(i % pairs)) / pairs);
                const angle = @as(f64, @floatFromInt(i / pairs)) * stride * frequency;
                v.* = .{ @floatCast(@cos(angle)), @floatCast(@sin(angle)) };
            }
            to.* = try buffer.createBuffer(self.ctx, table.len * 8);
            buffer.upload(self.ctx, to, std.mem.sliceAsBytes(table));
        }
    }

    fn kindOf(layer: usize) plan.Kind {
        return if (layer % 4 == 3) .global else .sliding;
    }

    // ---- passes -------------------------------------------------------------

    /// The next launch of a pass.
    fn launch(self: *ForwardGlimmer, cmd: *command.CudaCommand, kernel: Kernel, grid: [3]u32, threads: u32, buffers: []const *const Buffer, push: anytype) void {
        self.launcher.launch(cmd, &self.pipes[@backingInt(kernel)], grid, threads, buffers, push, switch (kernel) {
            .glimmer_norm => 32 << 10,
            .glimmer_attention_fold_r1, .glimmer_attention_fold_r2, .glimmer_attention_fold_r8 => 64 << 10,
            else => 0,
        });
    }

    /// A launch that is no part of the chain: it and the next one wait in the queue.
    fn launchAlone(self: *ForwardGlimmer, cmd: *command.CudaCommand, kernel: Kernel, grid: [3]u32, threads: u32, buffers: []const *const Buffer, push: anytype) void {
        self.launcher.begin();
        cmd.dispatch(&self.pipes[@backingInt(kernel)], grid, .{ threads, 1, 1 }, buffers, &push, @sizeOf(@TypeOf(push)), 0);
    }

    fn beginCommand(self: *ForwardGlimmer) !command.CudaCommand {
        self.launcher.begin();
        return command.beginCommand(self.ctx);
    }

    /// Run a pass and give the next tokens of its last `out.len` rows. The keys
    /// and values of trees' rows stay out of the caches until `keep` says which
    /// are right. Rows of a text that turn out wrong are cut off (HeldText.cut).
    pub fn step(self: *ForwardGlimmer, tokens: []const Token, out: []Next) !void {
        const ctx = self.ctx;
        const n: u32 = @intCast(tokens.len);
        if (n == 0 or n > max_rows or out.len > @min(n, max_heads)) return error.InvalidGlimmerPass;
        var ids: [max_rows]u32 = undefined;
        var rows: [max_rows]plan.Row = undefined;
        var n_pictured: u32 = 0;
        for (tokens, ids[0..n]) |t, *id| {
            if (t.pos >= self.max_ctx or t.slot >= self.slots) return error.InvalidGlimmerToken;
            id.* = t.id;
            if (t.id < self.d.vocab) continue;
            const row = self.pictureRow(t) orelse return error.InvalidGlimmerToken;
            // What encoded the picture made room for a whole pass here.
            @memcpy(self.staged[n_pictured * width ..][0..width], row);
            id.* = pictures.first_id | n_pictured;
            n_pictured += 1;
        }
        for (tokens) |t| try self.makeRoom(t.slot, t.pos + 1, false);
        const trees = plan.planRows(tokens, rows[0..n]);
        // After a pass that failed, no slot's caches are known.
        errdefer {
            self.texts.forget(.{ .engine = self });
            self.launcher.restart(ctx);
            self.matrices.restart();
        }
        if (n_pictured > 0) buffer.upload(ctx, &self.pictured, std.mem.sliceAsBytes(self.staged[0 .. n_pictured * width]));
        _ = shim.rocm_direct_launches(ctx, 1);
        buffer.upload(ctx, &self.ids, std.mem.sliceAsBytes(ids[0..n]));
        var folds: [2]?u32 = undefined;
        var span_count: [2]u32 = undefined;
        for ([_]plan.Kind{ .sliding, .global }, &folds, &span_count) |kind, *fold, *count| {
            fold.* = plan.foldRows(kind, rows[0..n], trees);
            const spans = if (fold.*) |most| plan.planFolds(kind, rows[0..n], most, self.span_plan) else plan.planSpans(kind, rows[0..n], self.span_plan);
            count.* = @intCast(spans.len);
            buffer.upload(ctx, &self.spans[@backingInt(kind)], std.mem.sliceAsBytes(spans));
        }
        buffer.upload(ctx, &self.row_plan, std.mem.sliceAsBytes(rows[0..n]));
        for (tokens) |t| if (t.place == .text) self.texts.beforeWrite(.{ .engine = self }, t.slot, t.pos);
        const settling = self.uploadPending();
        // Rows that the drafter wants to know of: it gets those of texts with
        // this pass, and those of trees that `keep` chooses with the next.
        var fresh: [max_rows]plan.Kept = undefined;
        var n_fresh: u32 = 0;
        var tapped = false;
        for (tokens, 0..) |t, i| {
            const wants = self.drafter != null and self.drafting[t.slot] and
                (t.pos >= self.draft_from or (t.pos < self.draft_end and t.pos + drafting.prompt_rows >= self.draft_end));
            tapped = tapped or wants;
            if (t.place != .text) continue;
            if (wants) {
                fresh[n_fresh] = .{ .row = @intCast(i), .pos = t.pos, .slot = t.slot };
                n_fresh += 1;
            }
            self.texts.held(t.slot).add(self.allocator, t.pos, t.id, wants);
        }
        if (n_fresh > 0) buffer.upload(ctx, &self.fresh, std.mem.sliceAsBytes(fresh[0..n_fresh]));
        var want: u32 = 0;
        for (tokens[n - out.len ..]) |t| if (self.samplerOf(t.slot)) |s| {
            want = @max(want, s.params.effectiveTopK());
        };
        if (want > 0) try self.prepareSampling();

        const t = plan.tiles(n);
        const across = t.count / t.width;
        var cmd = try self.beginCommand();
        self.settle(&cmd, settling);
        self.launcher.pass(n);
        if (trees) self.tapped = tapped;
        self.launch(&cmd, .glimmer_embed, .{ n, 1, 1 }, width / 16, &.{ &self.embed, &self.ids, if (n_pictured > 0) &self.pictured else &self.embed, &self.hidden }, EmbedPush{ .eps = self.eps });
        for (&self.layers, 0..) |*layer, l| {
            const kind = kindOf(l);
            const head_blocks: u32 = if (kind == .global) self.context_blocks else plan.ring / plan.block;
            const block_mask: u32 = if (kind == .global) std.math.maxInt(u32) else plan.ring / plan.block - 1;
            const tap = if (tapped) self.drafter.?.tapOf(l) else null;
            self.launcher.expect(&layer.front);
            self.norm(&cmd, if (l > 0) self.layers[l - 1].after_ffn else null, layer.attn_norm, .{ .rows = n, .tiles = t.count, .tap = tap });
            self.launch(&cmd, wide(Kernel, "glimmer_front", t.width), .{ across, 2 * heads + 2 * kv_heads, 1 }, 256, &.{
                &layer.front, &self.x.values, &self.x.scales, &self.row_plan,      layer.q_norm,        layer.k_norm,  &self.fine,
                &self.coarse, &self.queries,  &self.gates,    &layer.cache.blocks, &layer.cache.scales, &layer.record, &self.tails,
            }, FrontPush{
                .tiles = t.count,
                .rows = n,
                .rope = @intFromBool(kind == .sliding),
                .eps = self.eps,
                // The products of queries and keys are 128 times as large (spread in glimmer.cu).
                .query_scale = query_scale / head_dim,
                .slot_blocks = kv_heads * head_blocks,
                .head_blocks = head_blocks,
                .block_mask = block_mask,
            });
            const spans = &self.spans[@backingInt(kind)];
            const view = View{
                .window = if (kind == .sliding) plan.window else 0,
                .slot_blocks = kv_heads * head_blocks,
                .head_blocks = head_blocks,
                .block_mask = block_mask,
            };
            const tasks = [3]u32{ span_count[@backingInt(kind)], kv_heads, 1 };
            self.launcher.expect(&layer.out);
            if (folds[@backingInt(kind)]) |most| {
                const kernel: Kernel = switch (most) {
                    1 => .glimmer_attention_fold_r1,
                    2 => .glimmer_attention_fold_r2,
                    else => .glimmer_attention_fold_r8,
                };
                self.launch(&cmd, kernel, tasks, 256, &.{
                    &self.queries, &layer.cache.blocks, &layer.cache.scales, &self.tails, &self.row_plan, spans, &self.gates, &self.x_out.values, &self.x_out.scales,
                }, FoldPush{ .view = view, .tiles = t.count });
            } else {
                self.launch(&cmd, .glimmer_attention, tasks, 512, &.{ &self.queries, &layer.cache.blocks, &layer.cache.scales, &self.tails, &self.row_plan, spans, &self.partials }, AttentionPush{ .view = view, .spans = plan.max_spans });
                self.launch(&cmd, .glimmer_finish, .{ n, 1, 1 }, 512, &.{ &self.partials, &self.gates, &self.row_plan, &self.x_out.values, &self.x_out.scales }, FinishPush{
                    .tiles = t.count,
                    .spans = plan.max_spans,
                    .kind = @backingInt(kind),
                });
            }
            self.product(&cmd, &layer.out, &self.x_out, attn_width, n, t);
            self.launcher.expect(&layer.gate_up);
            self.norm(&cmd, layer.after_attn, layer.ffn_norm, .{ .rows = n, .tiles = t.count });
            if (across == 1) {
                self.launch(&cmd, wide(Kernel, "glimmer_feed", t.width), .{ feed_blocks, 1, 1 }, 256, &.{
                    &layer.gate_up, self.matrices.take(l), &self.x.values, &self.x.scales, &self.act, &self.x_down.values, &self.x_down.scales, &self.act_done, &self.delta,
                }, self.launcher.feed(n, t.count));
                continue;
            }
            const gate_up = gateUp(Kernel, t);
            self.launch(&cmd, gate_up.kernel, .{ across, gate_up.blocks, 1 }, 256, &.{
                &layer.gate_up, &self.x.values, &self.x.scales, &self.act, &self.x_down.values, &self.x_down.scales, &self.act_done,
            }, ProductPush{ .groups = width / 256, .tiles = t.count, .rows = n, .stride = inner });
            self.product(&cmd, self.matrices.take(l), &self.x_down, inner, n, t);
        }
        if (out.len > 0) {
            const count: u32 = @intCast(out.len);
            const h = plan.tiles(count);
            const blocks = self.head_panels / group_panels;
            self.launcher.expect(&self.head);
            self.norm(&cmd, self.layers[n_layers - 1].after_ffn, self.output_norm, .{ .rows = count, .tiles = h.count, .first = n - count });
            self.launch(&cmd, wide(Kernel, "glimmer_head", h.width), .{ h.count / h.width, blocks, 1 }, 256, &.{ &self.head, &self.x.values, &self.x.scales, &self.best, if (want > 0) &self.logits else &self.best }, HeadPush{
                .tiles = h.count,
                .rows = count,
                .vocab = self.d.vocab,
                .blocks = blocks,
                .keep = @intFromBool(want > 0),
            });
            self.launch(&cmd, .glimmer_best_token, .{ count, 1, 1 }, 256, &.{ &self.best, &self.results }, blocks);
            self.room = Results.roomFor(want);
            if (want > 0) self.launch(&cmd, .glimmer_top_list, .{ count, 1, 1 }, 256, &.{ &self.best, &self.logits, &self.lists }, TopPush{
                .blocks = blocks,
                .vocab = self.d.vocab,
                .want = want,
                .room = self.room,
            });
        }
        if (n_fresh > 0) self.drafter.?.addText(&cmd, &self.fresh, n_fresh);
        try finishCommand(&cmd);
        if (out.len == 0) return;
        const lists = if (want > 0) out.len * (self.room + 1) else 0;
        buffer.download(ctx, &self.results, std.mem.asBytes(&self.host)[0 .. @offsetOf(Results, "lists") + lists * @sizeOf(sampling.Candidate)]);
        @memcpy(out, self.host.next[0..out.len]);
        for (out) |next| if (next.token >= self.d.vocab) return error.InvalidGlimmerOutput;
    }

    fn samplerOf(self: *const ForwardGlimmer, slot: u32) ?*sampling.Sampler {
        const s = self.samplers[slot] orelse return null;
        return if (s.samples()) s else null;
    }

    /// The next token after a row, one of those that the last pass had one for:
    /// the likeliest, or a draw if the request in `slot` samples. Each token of
    /// a reply takes one draw, so drafts change nothing about what is drawn.
    fn nextToken(self: *ForwardGlimmer, row: usize, slot: u32) !u32 {
        const s = self.samplerOf(slot) orelse return self.host.next[row].token;
        const list = self.host.lists[row * (self.room + 1) ..][0 .. self.room + 1];
        const count: u32 = @bitCast(list[0].value);
        const drawable = if (count <= self.room and !s.params.usesPenalty()) list[1..][0..count] else whole: {
            // Many equal logits, or tokens from anywhere that a penalty puts back.
            buffer.download(self.ctx, &self.logit_rows[row], std.mem.sliceAsBytes(self.row));
            s.stats.overflows += 1;
            break :whole s.listRow(self.row, self.listed);
        };
        if (drawable.len == 0) return error.InvalidGlimmerOutput;
        for (drawable) |*c| self.adjust.apply((&c.value)[0..1]);
        s.stats.add(0, @intCast(drawable.len));
        return s.draw(drawable);
    }

    /// Take the memory that sampling needs now rather than with the first request that samples.
    pub const reserveSampling = prepareSampling;

    fn prepareSampling(self: *ForwardGlimmer) !void {
        try self.allocateLogits();
        if (self.row.len == 0) self.row = try self.allocator.alloc(f32, self.d.vocab);
        if (self.listed.len == 0) self.listed = try self.allocator.alloc(sampling.Candidate, self.d.vocab + sampling.max_top_k);
    }

    fn allocateLogits(self: *ForwardGlimmer) !void {
        if (self.logits.handle != null) return;
        const bytes: usize = @as(usize, self.head_panels) * panel_rows * @sizeOf(f32);
        self.logits = try buffer.createBuffer(self.ctx, max_heads * bytes);
        errdefer buffer.freeBuffer(&self.logits);
        for (&self.logit_rows, 0..) |*b, i| b.* = try buffer.aliasBuffer(&self.logits, i * bytes, self.d.vocab * @sizeOf(f32));
    }

    /// The right rows of a tree of the last pass, from the root down. Their keys and
    /// values go to the caches with the next pass.
    pub fn keep(self: *ForwardGlimmer, tokens: []const Token, rows: []const u32) void {
        for (rows, self.pending[self.n_pending..][0..rows.len], self.pending_ids[self.n_pending..][0..rows.len]) |row, *kept, *id| {
            kept.* = .{ .row = row, .pos = tokens[row].pos, .slot = tokens[row].slot };
            id.* = tokens[row].id;
        }
        self.n_pending += @intCast(rows.len);
    }

    /// Ready the rows that `settle` gives the caches in the next command.
    fn uploadPending(self: *ForwardGlimmer) u32 {
        const n = self.n_pending;
        if (n > 0) buffer.upload(self.ctx, &self.kept, std.mem.sliceAsBytes(self.pending[0..n]));
        for (self.pending[0..n]) |kept| self.texts.beforeWrite(.{ .engine = self }, kept.slot, kept.pos);
        for (self.pending[0..n], self.pending_ids[0..n]) |kept, id| self.texts.held(kept.slot).add(self.allocator, kept.pos, id, self.tapped);
        return n;
    }

    /// Copy `count` blocks of a slot's K/V heads in `layers` layers of a cache to
    /// system memory, or back.
    fn move(self: *ForwardGlimmer, cmd: *command.CudaCommand, cache: *const Cache, far: *const Buffer, layers: u32, count: u32, push: MovePush) void {
        self.launchAlone(cmd, .glimmer_move, .{ layers * push.heads, count, 1 }, 256, &.{ &cache.blocks, &cache.scales, far }, push);
    }

    /// Give the caches, and the drafter, the `n` rows that `keep` chose from the last pass.
    fn settle(self: *ForwardGlimmer, cmd: *command.CudaCommand, n: u32) void {
        if (n == 0) return;
        self.launchAlone(cmd, .glimmer_commit, .{ n, n_layers, 1 }, 256, &.{ &self.records, &self.sliding.blocks, &self.sliding.scales, &self.global.blocks, &self.global.scales, &self.kept }, CommitPush{
            .record_rows = plan.max_tree,
            .slots = self.slots,
            .window_blocks = plan.ring / plan.block,
            .context_blocks = self.context_blocks,
        });
        if (self.tapped) self.drafter.?.addText(cmd, &self.kept, n);
        self.n_pending = 0;
    }

    const Rows = struct { rows: u32, tiles: u32, first: u32 = 0, tap: ?*const Buffer = null };

    /// hidden += norm(delta) x `after`, then norm(hidden) x `before` as the
    /// next product's input. `tap` gets the hidden rows.
    fn norm(self: *ForwardGlimmer, cmd: *command.CudaCommand, after: ?*const Buffer, before: *const Buffer, r: Rows) void {
        self.launch(cmd, .glimmer_norm, .{ r.rows, 1, 1 }, width / 16, &.{ &self.hidden, &self.delta, after orelse before, before, &self.x.values, &self.x.scales, r.tap orelse &self.delta }, NormPush{
            .tiles = r.tiles,
            .eps_after = 1e-8,
            .eps = self.eps,
            .after = @intFromBool(after != null),
            .first = r.first,
            .tap = @intFromBool(r.tap != null),
        });
    }

    /// delta = a matrix with `width` rows times `x`.
    fn product(self: *ForwardGlimmer, cmd: *command.CudaCommand, w: *const Buffer, x: *const Input, columns: u32, rows: u32, t: @TypeOf(plan.tiles(1))) void {
        self.launch(cmd, wide(Kernel, "glimmer_product", t.width), .{ t.count / t.width, width / panel_rows / group_panels, 1 }, 256, &.{ w, &x.values, &x.scales, &self.delta }, ProductPush{
            .groups = columns / 256,
            .tiles = t.count,
            .rows = rows,
            .stride = width,
        });
    }

    // ---- what the command line and the server call ---------------------------

    pub fn decodeStep(self: *ForwardGlimmer, id: u32, pos: u32, run_layers: bool) !u32 {
        if (!run_layers) return error.GlimmerRequiresFullStep;
        var out: [1]Next = undefined;
        try self.step(&.{.{ .id = id, .pos = pos }}, &out);
        return self.nextToken(0, 0);
    }

    pub fn prefillStep(self: *ForwardGlimmer, id: u32, pos: u32) !void {
        try self.step(&.{.{ .id = id, .pos = pos }}, &.{});
    }

    /// One step of several texts: each row's next token.
    pub fn decodeBatch(self: *ForwardGlimmer, ids: []const u32, positions: []const u32, slots: []const u32, out: []u32) !void {
        if (ids.len == 0 or ids.len > max_heads or positions.len != ids.len or slots.len != ids.len or out.len < ids.len) return error.InvalidGlimmerPass;
        var tokens: [max_heads]Token = undefined;
        for (tokens[0..ids.len], ids, positions, slots) |*t, id, pos, slot| t.* = .{ .id = id, .pos = pos, .slot = slot };
        var found: [max_heads]Next = undefined;
        try self.step(tokens[0..ids.len], found[0..ids.len]);
        for (out[0..ids.len], slots, 0..) |*id, slot, row| id.* = try self.nextToken(row, slot);
    }

    pub fn prefillBatched(self: *ForwardGlimmer, ids: []const u32) !u32 {
        return self.prefillBatchedSlot(ids, 0);
    }

    /// Read a prompt, from where its slot's text or one set aside has the same
    /// tokens. What it finds and where it pauses change nothing about its reply.
    pub fn prefillBatchedSlot(self: *ForwardGlimmer, ids: []const u32, slot: u32) !u32 {
        if (ids.len == 0 or ids.len > self.max_ctx) return error.InvalidGlimmerPass;
        try self.resetSlot(slot);
        const caches = SlotCaches{ .engine = self };
        self.setUse(slot, .runs);
        const start = try self.texts.begin(caches, slot, ids);
        try self.makeRoom(slot, @intCast(ids.len), true);
        self.repeats[slot] = .{};
        self.last_prefill_cached = start;
        if (start > 0) log.info("Reused {d}/{d} prompt tokens", .{ start, ids.len });
        var tokens: [max_rows]Token = undefined;
        var out: [1]Next = undefined;
        // A draft sees the end of a long prompt only, also of a beginning that others will go on from.
        self.draft_from = @intCast(ids.len - @min(ids.len, drafting.prompt_rows));
        self.draft_end = self.texts.slots[slot].parting;
        defer {
            self.draft_from = 0;
            self.draft_end = 0;
        }
        var at: usize = start;
        while (at < ids.len) {
            if (at > start) if (self.prefill_check) |watch| switch (watch.ask(watch.context)) {
                .go_on => {},
                .give_up => {
                    // What was read serves the client's next try.
                    self.texts.prompted(slot, @intCast(at));
                    log.info("Stopped reading a prompt after {d} of {d} tokens", .{ at, ids.len });
                    return error.PromptStopped;
                },
                // A prompt that lost what it had read while it paused is read to its end.
                .pause => if (self.texts.reuse and start >= watch.paused_at) {
                    self.texts.prompted(slot, @intCast(at));
                    self.setUse(slot, .waits);
                    self.prefill_paused_at = at;
                    return error.PromptPaused;
                },
            };
            const count = @min(ids.len - at, max_rows);
            for (tokens[0..count], ids[at..][0..count], at..) |*t, id, pos| t.* = .{ .id = id, .pos = @intCast(pos), .slot = slot };
            try self.encodePictures(slot, @intCast(at), @intCast(at + count));
            at += count;
            try self.step(tokens[0..count], if (at == ids.len) &out else out[0..0]);
            self.texts.read(caches, slot, ids, @intCast(at));
        }
        self.texts.prompted(slot, @intCast(ids.len));
        return self.nextToken(0, slot);
    }

    /// A server calls this once: texts that lose their slot to another go to
    /// system memory, from where their next turn goes on.
    pub fn keepPrompts(self: *ForwardGlimmer) void {
        @memset(self.use[0..self.slots], .idle);
        if (!self.texts.reuse) return;
        const piece = prompt_store.segment_rows / plan.block * row_bytes;
        const budget = prompt_memory.budget(piece, self.max_ctx);
        if (budget == 0) return;
        self.texts.keepTexts(budget, piece);
        log.info("Prompt cache: texts that lose their slot to another request keep up to {d} MiB of system memory", .{budget >> 20});
    }

    /// How many of `prompt`'s tokens need not run again in a slot.
    pub fn slotPrefixReuse(self: *const ForwardGlimmer, slot: u32, prompt: []const u32) usize {
        return self.texts.reusable(slot, prompt);
    }

    /// Tokens the slot's own text would have to read again after `prompt` ran here.
    pub fn slotPrefixLoss(self: *const ForwardGlimmer, slot: u32, prompt: []const u32) usize {
        return self.texts.lossTo(slot, prompt);
    }

    /// The slot's request is over. Its text stays for a next prompt to go on from.
    pub fn resetSlot(self: *ForwardGlimmer, slot: u32) !void {
        if (slot >= self.slots) return error.InvalidSlot;
        self.dropPending(slot);
    }

    /// Rows of the last pass that are not in the slot's caches yet do not get there.
    fn dropPending(self: *ForwardGlimmer, slot: u32) void {
        var n: u32 = 0;
        for (self.pending[0..self.n_pending], self.pending_ids[0..self.n_pending]) |kept, id| if (kept.slot != slot) {
            self.pending[n] = kept;
            self.pending_ids[n] = id;
            n += 1;
        };
        self.n_pending = n;
    }

    pub fn resetState(self: *ForwardGlimmer) !void {
        self.n_pending = 0;
    }

    pub fn samplingSupported(self: *const ForwardGlimmer) bool {
        _ = self;
        return true;
    }

    /// Draw the tokens of the text in `slot` from now on, or, with null, take the likeliest.
    pub fn setSlotSampler(self: *ForwardGlimmer, slot: u32, sampler: ?*sampling.Sampler) !void {
        if (slot >= self.slots) return error.InvalidSlot;
        if (sampler != null) try self.prepareSampling();
        self.samplers[slot] = sampler;
    }

    pub fn logSampling(self: *const ForwardGlimmer, sampler: *const sampling.Sampler) void {
        _ = self;
        const t = sampler.stats;
        if (t.rows > 0) log.debug("Sampled {d} tokens from {d:.1} logits each, {d} from a whole row", .{ t.rows, @as(f64, @floatFromInt(t.total_listed)) / @as(f64, @floatFromInt(t.rows)), t.overflows });
    }

    // ---- pictures -----------------------------------------------------------

    /// Why this engine reads no pictures, or null if it does.
    pub fn picturesUnavailableReason(self: *const ForwardGlimmer) ?[]const u8 {
        if (self.vision_path != null) return null;
        return "Muse Glimmer's picture encoder is not installed. `zinc model pull muse-glimmer-30b-q4k-m` adds it to the managed model; for other files, ZINC_VISION_FILE names it.";
    }

    /// The pictures of the prompt that `slot` reads next, or none again after it.
    pub fn setSlotPictures(self: *ForwardGlimmer, slot: u32, of_prompt: []const pictures.Picture) void {
        self.pictures[slot] = of_prompt;
    }

    /// The row that the encoder made for a picture's token.
    fn pictureRow(self: *ForwardGlimmer, t: Token) ?[]const f32 {
        const p = pictures.find(self.pictures[t.slot], t.id, t.pos) orelse return null;
        return (self.seen.get(p.key) orelse return null)[(t.pos - p.first) * width ..][0..width];
    }

    /// Have the rows of all pictures with tokens at `from` up to `end`.
    fn encodePictures(self: *ForwardGlimmer, slot: u32, from: u32, end: u32) !void {
        const since = self.seen.clock;
        for (self.pictures[slot]) |*p| {
            if (p.end() <= from or p.first >= end or self.seen.get(p.key) != null) continue;
            try self.encodePicture(slot, p, since);
        }
    }

    fn encodePicture(self: *ForwardGlimmer, slot: u32, p: *const pictures.Picture, since: u64) !void {
        var timer = try host_io.Timer.start();
        if (self.encoder == null) {
            self.encoder = try vision.Encoder.init(self.allocator, self.ctx, self.vision_path orelse return error.PicturesUnavailable);
            log.info("Picture encoder ready in {d:.0} ms; its weights stay in host memory", .{@as(f64, @floatFromInt(timer.lap())) / std.time.ns_per_ms});
        }
        const pixels = try p.open(self.allocator);
        defer p.close(self.allocator, pixels);
        if (self.staged.len == 0) self.staged = try buffer.allocHost(f32, max_rows * width);
        if (self.pictured.handle == null) self.pictured = try buffer.createBuffer(self.ctx, max_rows * width * @sizeOf(f32));
        var layout = try vision.Layout.init(self.allocator, 2 * p.rows, 2 * p.columns);
        defer layout.deinit(self.allocator);
        const rows = try self.seen.add(self.allocator, p.key, p.tokens(), since);
        errdefer self.seen.drop();
        // Matrices make room for the encoder where there is none.
        const bytes = vision.Encoder.deviceBytes(&layout);
        var away = if (self.pages != null) self.awayWith(@intCast(bytes)) else self.matrices.awayFor(@intCast(@max(0, @as(i64, @intCast(bytes)) - self.freeMemory())));
        while (away == null) : (away = self.awayWith(@intCast(bytes))) {
            if (self.pages == null or !self.vacate(.idle, slot) and !self.vacate(.waits, slot)) return error.OutOfMemory;
        }
        const usual = self.matrices.away;
        try self.matrices.set(@max(usual, away.?));
        defer self.matrices.set(usual) catch |err| log.err("Matrices stay away after a picture: {s}", .{@errorName(err)});
        self.matrices.stop();
        defer self.matrices.restart();
        try self.encoder.?.encode(&layout, pixels, rows);
        log.info("Picture of {d} x {d} tokens read in {d:.0} ms", .{ p.columns, p.rows, @as(f64, @floatFromInt(timer.lap())) / std.time.ns_per_ms });
    }

    // ---- drafts -------------------------------------------------------------

    /// What a text's pass gave: the drafts taken, then the token after them.
    pub const Cycle = struct { next_token: u32, n_drafted: u32, n_accepted: u32, drafts: [tree.max_nodes]u32 };

    /// The most tokens a text gets from a cycle.
    pub const max_cycle_tokens = tree.max_nodes + 1;

    /// A text to go on with: its last token, which no pass has had yet, and how
    /// many drafts it may take.
    pub const Text = struct { slot: u32 = 0, seed: u32, pos: u32, budget: u32 };

    pub fn mtpUnavailableReason(self: *const ForwardGlimmer) ?[]const u8 {
        if (!@import("forward_cuda.zig").ForwardCuda.readMtpProcessPolicy().operator_allowed) return "MTP was disabled by the server's ZINC_MTP setting.";
        if (self.drafter_path == null) return "Muse Glimmer's block drafter is not installed.";
        return null;
    }

    pub fn mtpDefaultEnabled(self: *const ForwardGlimmer) bool {
        return self.mtpUnavailableReason() == null;
    }

    /// Whether the text in `slot` drafts. Its drafter sees the text only while
    /// it does, so this belongs before the prompt.
    /// @returns The setting before.
    pub fn setSlotDrafting(self: *ForwardGlimmer, slot: u32, enabled: bool) bool {
        defer self.drafting[slot] = enabled;
        return self.drafting[slot];
    }

    pub fn setMtpExecutionOverride(self: *ForwardGlimmer, enabled: bool) bool {
        return self.setSlotDrafting(0, enabled);
    }

    pub fn draftLimit(self: *const ForwardGlimmer) u32 {
        _ = self;
        return tree.max_nodes;
    }

    pub fn mtpPrepare(self: *ForwardGlimmer) !bool {
        return self.drafter != null;
    }

    fn loadDrafter(self: *ForwardGlimmer, tables_on_host: bool) !void {
        if (self.mtpUnavailableReason() != null) return;
        self.fresh = try buffer.createBuffer(self.ctx, max_rows * @sizeOf(plan.Kept));
        errdefer buffer.freeBuffer(&self.fresh);
        const short = drafting.Drafter.weight_bytes - self.freeMemory();
        if (short > 0) try self.matrices.set(self.matrices.awayFor(@intCast(short)) orelse return error.OutOfMemory);
        self.drafter = try drafting.Drafter.init(self.allocator, self.ctx, self.drafter_path.?, .{
            .embed = &self.embed,
            .head = &self.head,
            .fine = &self.fine,
            .coarse = &self.coarse,
            .x_out = &self.x_out,
            .x_down = &self.x_down,
            .act = &self.act,
            .act_done = &self.act_done,
            .partials = &self.partials,
            .launcher = &self.launcher,
            .tables_on_host = tables_on_host,
        }, self.d.vocab, self.slots);
        @memset(self.drafting[0..self.slots], self.mtpDefaultEnabled());
        self.log_cycles = std.mem.eql(u8, host_io.getenv("ZINC_MTP_ADAPT_LOG") orelse "", "1");
        log.info("Block drafter loaded: trees of up to {d} drafts a cycle", .{tree.max_nodes});
    }

    /// The drafter saw the prompt as it went through the target.
    pub fn mtpPrime(self: *const ForwardGlimmer, prompt: []const u32) !bool {
        _ = prompt;
        return self.drafter != null and self.drafting[0];
    }

    pub fn mtpPerf(self: *const ForwardGlimmer) @FieldType(ForwardGlimmer, "perf") {
        return self.perf;
    }

    /// `cycle` for the one text in slot 0.
    /// @param budget How many drafts may be taken.
    pub fn mtpCycle(self: *ForwardGlimmer, seed: u32, pos: u32, budget: u32, eos: u32) !Cycle {
        if (self.drafter == null) return error.DraftUnavailable;
        var out: [1]Cycle = undefined;
        try self.cycle(&.{.{ .seed = seed, .pos = pos, .budget = budget }}, eos, &out);
        return out[0];
    }

    /// One pass for all `texts`, each in its own slot. What each goes on with is
    /// drafted first, where its slot drafts: copied, if its last tokens occurred
    /// before, or as a tree that hangs on its last token. The pass checks the
    /// likeliest drafts of all. The last tokens and the drafts that are what the
    /// target says are in the texts now, and each text's next token is known.
    pub fn cycle(self: *ForwardGlimmer, texts: []const Text, eos: u32, out: []Cycle) !void {
        if (texts.len == 0 or texts.len > max_heads or out.len != texts.len) return error.InvalidGlimmerPass;
        for (texts) |t| if (t.seed >= self.d.vocab or t.pos >= self.max_ctx or t.slot >= self.slots) return error.InvalidGlimmerToken;
        var timer = try host_io.Timer.start();
        // The first `copies` of the trees are copies.
        var tree_of: [max_heads]?u32 = @splat(null);
        const copies = self.copyFor(texts, &tree_of);
        const n_trees = try self.draftFor(texts, copies, &tree_of);
        const draft_ms = @as(f64, @floatFromInt(timer.read())) / 1e6;
        var take: [drafting.max_texts]u32 = undefined;
        self.tree_size.choose(self.trees[0..n_trees], @intCast(texts.len), take[0..n_trees]);
        // A copy's rows go into the caches at once, as those of a pass without any trees do.
        const trees = for (take[copies..n_trees]) |count| {
            if (count > 0) break true;
        } else false;

        var tokens: [plan.max_tree]Token = undefined;
        var roots: [max_heads]u32 = undefined;
        var n: u32 = 0;
        for (texts, tree_of[0..texts.len], roots[0..texts.len]) |t, which, *root| {
            const hangs = trees and (which orelse copies) >= copies;
            root.* = n;
            tokens[n] = .{ .id = t.seed, .pos = t.pos, .slot = t.slot, .place = if (hangs) .root else .text };
            n += 1;
            if (which) |w| for (self.trees[w].nodes()[0..take[w]]) |node| {
                const parent = if (node.parent) |p| root.* + 1 + p else root.*;
                tokens[n] = .{ .id = node.token, .pos = t.pos + node.depth, .slot = t.slot, .place = if (hangs) .{ .after = parent } else .text };
                n += 1;
            };
        }
        var found: [plan.max_tree]Next = undefined;
        try self.step(tokens[0..n], found[0..n]);

        for (texts, tree_of[0..texts.len], roots[0..texts.len], out) |t, which, root, *c| {
            const nodes: []const tree.Node = if (which) |w| self.trees[w].nodes()[0..take[w]] else &.{};
            c.* = .{ .next_token = try self.nextToken(root, t.slot), .n_drafted = @intCast(nodes.len), .n_accepted = 0, .drafts = undefined };
            var path: [1 + tree.max_nodes]u32 = undefined;
            path[0] = root;
            var at: ?u32 = null;
            while (c.next_token != eos) {
                at = tree.child(nodes, at, c.next_token) orelse break;
                c.drafts[c.n_accepted] = c.next_token;
                c.n_accepted += 1;
                path[c.n_accepted] = root + 1 + at.?;
                c.next_token = try self.nextToken(path[c.n_accepted], t.slot);
            }
            if (tokens[root].place != .text) {
                self.keep(tokens[0..n], path[0 .. 1 + c.n_accepted]);
            } else if (nodes.len > 0) {
                self.texts.held(t.slot).cut(t.pos + 1 + c.n_accepted);
                self.repeats[t.slot].learn(c.n_drafted, c.n_accepted);
                self.perf.lookup_cycles += 1;
                self.perf.lookup_drafted += c.n_drafted;
                self.perf.lookup_accepted += c.n_accepted;
            }
        }
        if (n_trees == 0) return;
        const ms = @as(f64, @floatFromInt(timer.read())) / 1e6;
        // The times it learns include a draft.
        if (n_trees > copies) self.tree_size.learn(n, @floatCast(ms));
        self.perf.cycles += 1;
        self.perf.draft_ms += draft_ms;
        self.perf.target_ms += ms - draft_ms;
        if (!self.log_cycles) return;
        var accepted: u32 = 0;
        for (out) |c| accepted += c.n_accepted;
        log.info("block-draft texts={d} drafts={d} accepted={d} draft_ms={d:.3} ms={d:.3} copies={d}", .{ texts.len, n - texts.len, accepted, draft_ms, ms, copies });
    }

    /// Start a copy for each of the texts that drafts and whose last tokens
    /// occurred before: `tree_of` says which.
    /// @returns How many there are.
    fn copyFor(self: *ForwardGlimmer, texts: []const Text, tree_of: []?u32) u32 {
        // A copy's only advantage over the drafter's trees is that it can be longer. With more
        // texts none has the rows for that, and a copy takes them from the others' trees.
        if (!self.looks_up or texts.len > 2) return 0;
        var n: u32 = 0;
        for (texts, tree_of[0..texts.len]) |t, *which| {
            const most = @min(t.budget, tree.max_nodes, self.max_ctx - 1 - t.pos);
            if (n == self.trees.len or most == 0 or !self.drafting[t.slot]) continue;
            // The text with what the caches do not have yet: the rows of the last tree and the last token.
            const text = &self.texts.held(t.slot).tokens;
            const known = text.items.len;
            defer text.shrinkRetainingCapacity(known);
            for (self.pending[0..self.n_pending], self.pending_ids[0..self.n_pending]) |kept, id| {
                if (kept.slot == t.slot) text.append(self.allocator, id) catch break;
            }
            text.append(self.allocator, t.seed) catch continue;
            if (text.items.len != t.pos + 1) continue;
            const copied = self.repeated[n][0..most];
            const chances = self.repeats[t.slot].find(text.items, copied) orelse continue;
            // The model writes no pictures.
            const words = for (copied, 0..) |id, i| {
                if (id >= self.d.vocab) break copied[0..i];
            } else copied;
            if (words.len == 0) continue;
            self.trees[n].startCopy(.{ .tokens = words, .chance = chances.first, .next = chances.next });
            which.* = n;
            n += 1;
        }
        return n;
    }

    /// Draft what follows each of the other texts that may, as long as there
    /// are trees, and start one for each: `tree_of` says which.
    /// @param copies The trees that are taken.
    /// @returns How many are now.
    fn draftFor(self: *ForwardGlimmer, texts: []const Text, copies: u32, tree_of: []?u32) !u32 {
        const d = if (self.drafter) |*d| d else return copies;
        // The texts alone may take every row of a pass.
        if (texts.len == plan.max_tree) return copies;
        var asked: [drafting.max_texts]drafting.Text = undefined;
        var depth: [drafting.max_texts]u32 = undefined;
        var n: u32 = 0;
        for (texts, tree_of[0..texts.len]) |t, *which| {
            const most = @min(t.budget, tree.max_depth, self.max_ctx - 1 - t.pos);
            if (which.* != null or copies + n == self.trees.len or most == 0 or !self.drafting[t.slot]) continue;
            asked[n] = .{ .token = t.seed, .pos = t.pos, .slot = t.slot, .first = undefined };
            depth[n] = most;
            which.* = copies + n;
            n += 1;
        }
        if (n == 0) return copies;
        errdefer {
            self.texts.forget(.{ .engine = self });
            self.launcher.restart(self.ctx);
        }
        _ = shim.rocm_direct_launches(self.ctx, 1);
        const settling = self.uploadPending();
        for (asked[0..n]) |*text| {
            const seen = self.texts.held(text.slot).rings.drafted;
            text.first = if (seen[1] == text.pos) seen[0] else text.pos;
        }
        d.place(asked[0..n]);
        var cmd = try self.beginCommand();
        self.settle(&cmd, settling);
        d.draft(&cmd, n);
        try finishCommand(&cmd);
        d.read(self.proposals[0..n]);
        for (self.trees[copies..][0..n], self.proposals[0..n], depth[0..n]) |*t, *proposal, most| t.start(proposal, most);
        return copies + n;
    }

    /// The head's output for the first row that the last pass had a next token
    /// for, before the model's scale and soft cap (kl_eval.LogitAdjust).
    pub fn readLogits(self: *ForwardGlimmer, out: []f32) void {
        self.computeLogits() catch |err| {
            log.err("Reading logits: {s}", .{@errorName(err)});
            return;
        };
        buffer.download(self.ctx, &self.logits, std.mem.sliceAsBytes(out[0..@min(out.len, self.d.vocab)]));
    }

    fn computeLogits(self: *ForwardGlimmer) !void {
        const stride = self.head_panels * panel_rows;
        try self.allocateLogits();
        var cmd = try self.beginCommand();
        self.launcher.pass(1);
        self.launch(&cmd, .glimmer_product_t1, .{ 1, self.head_panels / group_panels, 1 }, 256, &.{ &self.head, &self.x.values, &self.x.scales, &self.logits }, ProductPush{
            .groups = width / 256,
            .tiles = 1,
            .rows = 1,
            .stride = stride,
        });
        try finishCommand(&cmd);
    }
};

/// Room for a matrix in the kernels' panels of 16 rows.
pub fn panels(ctx: ?*shim.CudaCtx, rows: usize, columns: usize) !Buffer {
    return buffer.createBuffer(ctx, panelBytes(rows, columns));
}

/// Panels of the output head: whole launch groups.
fn headPanels(vocab: u32) u32 {
    return std.mem.alignForward(u32, std.math.divCeil(u32, vocab, panel_rows) catch unreachable, group_panels);
}

fn panelBytes(rows: usize, columns: usize) usize {
    return rows / panel_rows * @divExact(columns, 512) * (128 + 2 * 2048);
}

/// The kernel for the gate and up products of `t`, and its blocks a tile block. Above 64 rows two panels a wave are
/// quicker: they read the inputs from shared memory half as often, and there are still enough blocks for all processors.
pub fn gateUp(comptime Kernels: type, t: @TypeOf(plan.tiles(1))) struct { kernel: Kernels, blocks: u32 } {
    const blocks = 2 * inner / panel_rows / group_panels;
    if (t.count > 4) return .{ .kernel = .glimmer_gate_up_wide, .blocks = blocks / 2 };
    return .{ .kernel = wide(Kernels, "glimmer_gate_up", t.width), .blocks = blocks };
}

/// The kernel of a family for products of 16, 32 or 64 rows a launch group.
pub fn wide(comptime Kernels: type, comptime family: []const u8, tiles: u32) Kernels {
    return switch (tiles) {
        1 => @field(Kernels, family ++ "_t1"),
        2 => @field(Kernels, family ++ "_t2"),
        else => @field(Kernels, family ++ "_t4"),
    };
}

pub fn finishCommand(cmd: *command.CudaCommand) !void {
    const ok = shim.rocm_commit_and_wait_checked(cmd.handle) != 0;
    cmd.handle = null;
    if (!ok) return error.GlimmerDispatchFailed;
}

fn groupsOf(n: u32, size: u32) u32 {
    return std.math.divCeil(u32, n, size) catch unreachable;
}

test "the plan of `zinc --check` is what the engine takes" {
    const Case = struct { asked: ?u32 = null, slots: u32, free: f64, small: bool = false, context: u32, held: f64, host: f64 = 0 };
    // GiB that servers held on 2026-12-27, on an R9700 and an RX 9070 XT, less
    // the 0.25 that were taken when `zinc --check` had started. The slots of the
    // last three share the card, and fill it in the end.
    for ([_]Case{
        .{ .slots = 4, .free = 31.6, .context = 524288, .held = 29.00 },
        .{ .slots = 1, .free = 31.6, .context = 524288, .held = 18.75 },
        .{ .asked = 1048576, .slots = 1, .free = 31.6, .context = 1048576, .held = 22.05 },
        .{ .asked = 16384, .slots = 8, .free = 31.6, .context = 16384, .held = 17.09 },
        .{ .slots = 8, .free = 31.6, .context = 524288, .held = 31.45, .host = 3.3 },
        .{ .slots = 1, .free = 15.62, .small = true, .context = 524288, .held = 15.45, .host = 3.3 },
        .{ .slots = 4, .free = 15.62, .small = true, .context = 524288, .held = 15.45, .host = 4.2 },
    }) |case| {
        const gib = 1 << 30;
        const p = ForwardGlimmer.planned(202048, 1048576, case.asked, case.slots, @trunc(case.free * gib), case.small, true, true).?;
        const held = @as(f64, @floatFromInt(p.weights + p.caches + p.state)) / gib;
        const host = @as(f64, @floatFromInt(p.host)) / gib;
        errdefer std.debug.print("{d} slot(s): {d} tokens, {d:.2} GiB, {d:.2} GiB in the host\n", .{ case.slots, p.context, held, host });
        try std.testing.expectEqual(case.context, p.context);
        try std.testing.expectApproxEqAbs(case.held, held, 0.05);
        try std.testing.expectApproxEqAbs(case.host, host, 0.3);
    }
    try std.testing.expect(ForwardGlimmer.planned(202048, 1048576, 700000, 1, 15 << 30, true, true, true) == null);
    // Without memory in the host, only what fits beside all weights.
    try std.testing.expectEqual(163840, ForwardGlimmer.planned(202048, 1048576, null, 1, 15995 << 20, true, true, false).?.context);
}
