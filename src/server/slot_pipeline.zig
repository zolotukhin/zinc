//! Overlapped multi-slot decode passes for the ROCm serving worker.
//! @section API Server
//!
//! A batched decode pass of the Qwen4 request slots ends in a copy of its
//! tokens to the host, and the host then appends them to the requests,
//! streams them and builds the next pass. Run one after the other, the GPU
//! idles for that whole turnaround. `run` overlaps it:
//!
//!   1. record pass k+1's first layers (the device `beginPrevious`), which
//!      gather their embeddings from pass k's tokens on the device, before
//!      the host has those tokens;
//!   2. wait for pass k's tokens (`finish`);
//!   3. record the rest of pass k+1 (`continueWith`): the layers that need
//!      the tokens on the host (Qwen4's PLE rows come from a host table);
//!   4. only then publish pass k's tokens (`publish`) while pass k+1 runs.
//!
//! Every pass records the launches it records alone, so each row's
//! arithmetic is unchanged; only the host's order of work moves. Step 1
//! runs before the host knows whether a row ended at pass k, so it is taken
//! only when it cannot change what any request emits (`runAheadAllowed`):
//! every row is still running, none reaches its token budget at pass k,
//! none is cancelled, and no waiting request could take a free slot. A row
//! that then ends at pass k on its end-of-sequence token rides pass k+1
//! anyway: its token is dropped, and its slot, now free, is reset or
//! restored from its checkpoint before another request uses it. The next
//! pass is not run ahead, so the pipeline drains and the worker admits,
//! prefills and rebuilds the batch as it does between ordinary passes.
//!
//! A sampled row's token is drawn on the host from pass k's candidate
//! lists, so the device holds only its argmax, and step 1 cannot gather
//! it: while any row samples, the next pass is not run ahead. (Recording
//! pass k+1 from the drawn tokens before publishing pass k's measured the
//! same on Qwen4: the worker's turnaround is short next to a pass.)
//!
//! Rows decode independently of each other (a row's results are bit-equal
//! to its request decoded alone), so when a request joins or leaves never
//! changes another request's tokens.

const std = @import("std");
const mtp_policy = @import("mtp_policy.zig");

/// Most rows one pass may hold here; the forward pass has its own limit.
pub const max_rows = 64;

/// What `runAheadAllowed` needs to know about one row of the pass in flight.
pub const RowState = struct {
    /// The row's request is still running (it did not end at an earlier pass).
    live: bool,
    /// Tokens the request has generated so far, before the pass in flight.
    generated: usize,
    /// The request's token budget.
    max_tokens: usize,
    /// The request's client cancelled it or went away.
    cancelled: bool,
    /// The request draws its tokens on the host (it asked for a
    /// temperature), so its next input token is not on the device.
    samples: bool = false,
    /// Its cache has memory for the next pass's token. Rows of other requests
    /// may move to give it some, which waits until no pass is in flight.
    room: bool = true,
};

/// Whether the next pass may be recorded before the pass in flight is
/// finished: only when the batch it decodes is certain not to change except
/// by an end-of-sequence token. A request waiting for a slot that is free
/// is admitted between passes instead.
pub fn runAheadAllowed(rows: []const RowState, admission_waiting: bool) bool {
    if (admission_waiting) return false;
    for (rows) |row| {
        if (!row.live or row.cancelled or !row.room) return false;
        // The pass in flight appends one token; the request ends there if
        // that reaches its budget.
        if (row.generated + 1 >= row.max_tokens) return false;
        // The device holds a sampled row's argmax, not the token its
        // request draws.
        if (row.samples) return false;
    }
    return true;
}

/// Decode `slots` with overlapped passes until the batch must change, then
/// return with nothing in flight. The first pass reads `first_tokens` from
/// the host at `first_positions`; each later pass decodes every row one
/// position on.
///
/// `dev` records and finishes passes:
///   beginHost(tokens, positions, slots) !void, beginPrevious(positions, slots) !void,
///   continueWith(tokens) !void, finish(out) !void, abort() void.
/// `host` decides and publishes:
///   mayRunAhead(slots, live) bool, publish(slots, live, out) void (clears
///   `live` for each row whose request ended), fail(slots, live, err) void
///   (fails every live row's request after a device error; `dev` was
///   aborted first).
pub fn run(dev: anytype, host: anytype, slots: []const u32, first_tokens: []const u32, first_positions: []const u32) void {
    const B = slots.len;
    std.debug.assert(B >= 1 and B <= max_rows and first_tokens.len == B and first_positions.len == B);
    var live: [max_rows]bool = @splat(true);
    var pos: [max_rows]u32 = undefined;
    var next: [max_rows]u32 = undefined;
    var out: [max_rows]u32 = undefined;
    @memcpy(pos[0..B], first_positions);
    dev.beginHost(first_tokens, pos[0..B], slots) catch |err| return failAll(dev, host, slots, live[0..B], err);
    dev.continueWith(first_tokens) catch |err| return failAll(dev, host, slots, live[0..B], err);
    while (true) {
        const ahead = host.mayRunAhead(slots, live[0..B]);
        for (next[0..B], pos[0..B]) |*n, p| n.* = p + 1;
        if (ahead) dev.beginPrevious(next[0..B], slots) catch |err| return failAll(dev, host, slots, live[0..B], err);
        dev.finish(out[0..B]) catch |err| return failAll(dev, host, slots, live[0..B], err);
        if (ahead) dev.continueWith(out[0..B]) catch |err| return failAll(dev, host, slots, live[0..B], err);
        host.publish(slots, live[0..B], out[0..B]);
        if (!ahead) return;
        @memcpy(pos[0..B], next[0..B]);
    }
}

fn failAll(dev: anytype, host: anytype, slots: []const u32, live: []bool, err: anyerror) void {
    dev.abort();
    host.fail(slots, live, err);
}

// ── tests ───────────────────────────────────────────────────────────────────

test "runAheadAllowed only when the batch cannot change but by an end token" {
    const ok: RowState = .{ .live = true, .generated = 3, .max_tokens = 10, .cancelled = false };
    try std.testing.expect(runAheadAllowed(&.{ ok, ok }, false));
    try std.testing.expect(!runAheadAllowed(&.{ ok, ok }, true));
    var ended = ok;
    ended.live = false;
    try std.testing.expect(!runAheadAllowed(&.{ ok, ended }, false));
    var cancelled = ok;
    cancelled.cancelled = true;
    try std.testing.expect(!runAheadAllowed(&.{ cancelled, ok }, false));
    var full = ok;
    full.room = false;
    try std.testing.expect(!runAheadAllowed(&.{ ok, full }, false));
    // The pass in flight brings the request to 9 of 10: the next still runs.
    var near = ok;
    near.generated = 8;
    try std.testing.expect(runAheadAllowed(&.{ near, ok }, false));
    // It brings the request to its budget: the batch changes after it.
    near.generated = 9;
    try std.testing.expect(!runAheadAllowed(&.{ ok, near }, false));
    var sampled = ok;
    sampled.samples = true;
    try std.testing.expect(!runAheadAllowed(&.{ ok, sampled }, false));
    try std.testing.expect(!runAheadAllowed(&.{ sampled, sampled }, false));
}

/// A stand-in model for the tests: each slot keeps a running state that
/// every decoded row advances, and a row's token is a hash of its slot's
/// state, its position and its input token. Like the real pass, a row's
/// result depends only on its own slot.
const FakeModel = struct {
    const eos: u32 = 0;
    const vocab: u32 = 37;
    state: [max_rows]u64 = @splat(0),

    fn reset(self: *FakeModel, slot: u32, seed: u64) void {
        self.state[slot] = seed;
    }

    fn step(self: *FakeModel, slot: u32, pos: u32, token: u32) u32 {
        var h = std.hash.Wyhash.init(self.state[slot]);
        h.update(std.mem.asBytes(&pos));
        h.update(std.mem.asBytes(&token));
        self.state[slot] = h.final();
        return @intCast(self.state[slot] % vocab);
    }
};

/// A sampled request's draws, as the host makes them: from its own seeded
/// generator, never the device's argmax, so a pass that took the argmax as
/// the row's next input would decode the wrong token.
const FakeSampler = struct {
    prng: std.Random.DefaultPrng,

    fn init(seed: u64) FakeSampler {
        return .{ .prng = std.Random.DefaultPrng.init(seed) };
    }

    fn draw(self: *FakeSampler, argmax: u32) u32 {
        return (argmax + 1 + self.prng.random().uintLessThan(u32, FakeModel.vocab - 1)) % FakeModel.vocab;
    }
};

/// The device side of `run` over FakeModel, checking the protocol: a pass
/// run ahead decodes the same slots from the tokens the pass in flight
/// computed, before the host has seen them, and the tokens the host then
/// passes to continueWith are those same tokens. Like the forward pass,
/// `finish` draws each sampled row's token with its slot's sampler, and a
/// pass cannot begin while a pass with sampled rows is in flight.
const FakeDevice = struct {
    model: *FakeModel,
    /// Each slot's sampler, as the worker registers them (setSlotSampler).
    samplers: *[max_rows]?FakeSampler,
    open: bool = false,
    open_in: [max_rows]u32 = undefined,
    open_pos: [max_rows]u32 = undefined,
    open_slots: [max_rows]u32 = undefined,
    open_n: usize = 0,
    inflight: bool = false,
    inflight_out: [max_rows]u32 = undefined,
    inflight_slots: [max_rows]u32 = undefined,
    inflight_sampled: [max_rows]bool = @splat(false),
    inflight_n: usize = 0,
    passes: usize = 0,
    ahead: usize = 0,
    /// Draft and verify cycles of requests that decoded alone (FakeDrafting).
    cycles: usize = 0,
    fail_at_pass: ?usize = null,

    fn beginHost(self: *FakeDevice, tokens: []const u32, positions: []const u32, slots: []const u32) !void {
        try std.testing.expect(!self.open and !self.inflight);
        try self.begin(tokens, positions, slots);
    }

    fn beginPrevious(self: *FakeDevice, positions: []const u32, slots: []const u32) !void {
        try std.testing.expect(!self.open and self.inflight);
        try std.testing.expectEqualSlices(u32, self.inflight_slots[0..self.inflight_n], slots);
        // As ForwardCuda.slotPassBegin: the device holds a sampled row's
        // argmax, not its token.
        if (std.mem.indexOfScalar(bool, self.inflight_sampled[0..self.inflight_n], true) != null) return error.SlotPassSampled;
        self.ahead += 1;
        try self.begin(self.inflight_out[0..self.inflight_n], positions, slots);
    }

    fn begin(self: *FakeDevice, tokens: []const u32, positions: []const u32, slots: []const u32) !void {
        if (self.fail_at_pass) |n| if (self.passes == n) return error.GpuExecutionFailed;
        self.passes += 1;
        self.open = true;
        self.open_n = slots.len;
        @memcpy(self.open_in[0..slots.len], tokens);
        @memcpy(self.open_pos[0..slots.len], positions);
        @memcpy(self.open_slots[0..slots.len], slots);
    }

    fn continueWith(self: *FakeDevice, tokens: []const u32) !void {
        try std.testing.expect(self.open and !self.inflight);
        try std.testing.expectEqualSlices(u32, self.open_in[0..self.open_n], tokens);
        for (0..self.open_n) |r| {
            const slot = self.open_slots[r];
            self.inflight_out[r] = self.model.step(slot, self.open_pos[r], tokens[r]);
            self.inflight_sampled[r] = self.samplers[slot] != null;
        }
        @memcpy(self.inflight_slots[0..self.open_n], self.open_slots[0..self.open_n]);
        self.inflight_n = self.open_n;
        self.inflight = true;
        self.open = false;
    }

    fn finish(self: *FakeDevice, out: []u32) !void {
        try std.testing.expect(self.inflight);
        @memcpy(out, self.inflight_out[0..self.inflight_n]);
        // A row whose request ended since continueWith has no sampler left.
        for (out, self.inflight_slots[0..self.inflight_n], self.inflight_sampled[0..self.inflight_n]) |*tok, slot, sampled| {
            if (!sampled) continue;
            if (self.samplers[slot]) |*smp| tok.* = smp.draw(tok.*);
        }
        self.inflight = false;
    }

    fn abort(self: *FakeDevice) void {
        self.open = false;
        self.inflight = false;
    }
};

const FakeRequest = struct {
    prompt_seed: u64,
    max_tokens: usize,
    /// The client cancels once this many tokens reached it.
    cancel_after: ?usize = null,
    /// A sampled request's seed; null decodes greedily.
    sample_seed: ?u64 = null,
    tokens: std.ArrayList(u32) = .empty,
    cancelled: bool = false,
    done: bool = false,
    failed: bool = false,
};

/// The host side of `run` over a slot table, as ServeEngine keeps it.
const FakeHost = struct {
    allocator: std.mem.Allocator,
    samplers: *[max_rows]?FakeSampler,
    slot_req: [max_rows]?*FakeRequest = @splat(null),
    waiting: usize = 0,
    free_slots: usize = 0,

    fn mayRunAhead(self: *FakeHost, slots: []const u32, live: []const bool) bool {
        var rows: [max_rows]RowState = undefined;
        for (slots, live, rows[0..slots.len]) |slot, alive, *row| {
            const req = self.slot_req[slot] orelse return false;
            row.* = .{
                .live = alive,
                .generated = req.tokens.items.len,
                .max_tokens = req.max_tokens,
                .cancelled = req.cancelled,
                .samples = self.samplers[slot] != null,
            };
        }
        return runAheadAllowed(rows[0..slots.len], self.waiting > 0 and self.free_slots > 0);
    }

    /// The request in `slot` left it: free the slot and its sampler.
    fn leave(self: *FakeHost, slot: u32) void {
        self.slot_req[slot] = null;
        self.samplers[slot] = null;
        self.free_slots += 1;
    }

    fn publish(self: *FakeHost, slots: []const u32, live: []bool, out: []const u32) void {
        for (slots, live, out) |slot, *alive, tok| {
            if (!alive.*) continue;
            const req = self.slot_req[slot].?;
            req.tokens.append(self.allocator, tok) catch unreachable;
            if (req.cancel_after) |n| if (req.tokens.items.len >= n) {
                req.cancelled = true;
            };
            if (req.cancelled or tok == FakeModel.eos or req.tokens.items.len >= req.max_tokens) {
                req.done = true;
                alive.* = false;
                self.leave(slot);
            }
        }
    }

    fn fail(self: *FakeHost, slots: []const u32, live: []bool, err: anyerror) void {
        std.debug.assert(err == error.GpuExecutionFailed);
        for (slots, live) |slot, *alive| if (alive.*) {
            self.slot_req[slot].?.failed = true;
            alive.* = false;
            self.leave(slot);
        };
    }
};

/// The worker's drafting side (cuda_serve.zig's MtpDecodeContext): a cycle
/// for the request in `slot`, whose drafts are right three times in four. The
/// verifier decodes them on the slot's own state, up to the first wrong one.
const FakeDrafting = struct {
    dev: *FakeDevice,
    host: *FakeHost,
    slot: u32,
    luck: std.Random,

    const Cycle = struct { next_token: u32, n_drafted: u32 = 0, n_accepted: u32 = 0, drafts: [7]u32 = @splat(0) };

    pub fn cycle(self: *FakeDrafting, seed: u32, pos: u32, budget: u32, eos: u32) !Cycle {
        try std.testing.expect(!self.dev.open and !self.dev.inflight and budget > 0);
        self.dev.cycles += 1;
        var c: Cycle = .{ .next_token = self.decode(pos, seed) };
        const want = self.luck.intRangeAtMost(u32, 1, budget);
        while (c.n_drafted < want) {
            const right = self.luck.uintLessThan(u32, 4) != 0;
            c.drafts[c.n_drafted] = if (right) c.next_token else (c.next_token + 1) % FakeModel.vocab;
            c.n_drafted += 1;
            if (!right) break;
            c.n_accepted += 1;
            const drafted = c.next_token;
            c.next_token = self.decode(pos + c.n_accepted, drafted);
            if (drafted == eos) break;
        }
        return c;
    }

    fn decode(self: *FakeDrafting, pos: u32, token: u32) u32 {
        const argmax = self.dev.model.step(self.slot, pos, token);
        return if (self.dev.samplers[self.slot]) |*smp| smp.draw(argmax) else argmax;
    }

    pub fn emit(self: *FakeDrafting, token: u32, is_decode: bool) !void {
        try std.testing.expect(is_decode);
        const req = self.host.slot_req[self.slot].?;
        try req.tokens.append(self.host.allocator, token);
        if (req.cancel_after) |n| if (req.tokens.items.len >= n) {
            req.cancelled = true;
        };
    }

    pub fn isCancelled(self: *FakeDrafting) bool {
        return self.host.slot_req[self.slot].?.cancelled;
    }
};

/// A request decoded alone: what every request must emit when it shares
/// passes with others.
fn soloTokens(allocator: std.mem.Allocator, req: FakeRequest) ![]u32 {
    var model: FakeModel = .{};
    model.reset(0, req.prompt_seed);
    var sampler: ?FakeSampler = if (req.sample_seed) |seed| FakeSampler.init(seed) else null;
    var list: std.ArrayList(u32) = .empty;
    errdefer list.deinit(allocator);
    // The prompt's token: what prefill emits first.
    var tok = model.step(0, 0, @truncate(req.prompt_seed));
    if (sampler) |*smp| tok = smp.draw(tok);
    var pos: u32 = 1;
    while (true) {
        try list.append(allocator, tok);
        if (req.cancel_after) |n| if (list.items.len >= n) break;
        if (tok == FakeModel.eos or list.items.len >= req.max_tokens) break;
        tok = model.step(0, pos, tok);
        if (sampler) |*smp| tok = smp.draw(tok);
        pos += 1;
    }
    return list.toOwnedSlice(allocator);
}

/// Serve `reqs` on `nslots` slots the way the worker loop does: admit
/// waiting requests into free slots (a sampler for a sampled one, reset,
/// one-token prefill), then run the batch with `run` (overlapped) or pass
/// by pass, until all are done.
fn serve(allocator: std.mem.Allocator, reqs: []FakeRequest, nslots: u32, overlapped: bool, fail_at_pass: ?usize) !FakeDevice {
    return serveDrafting(allocator, reqs, nslots, overlapped, fail_at_pass, null);
}

/// `serve`, where a request that decodes alone drafts when `luck` is given.
fn serveDrafting(allocator: std.mem.Allocator, reqs: []FakeRequest, nslots: u32, overlapped: bool, fail_at_pass: ?usize, luck: ?std.Random) !FakeDevice {
    var model: FakeModel = .{};
    var samplers: [max_rows]?FakeSampler = @splat(null);
    var dev: FakeDevice = .{ .model = &model, .samplers = &samplers, .fail_at_pass = fail_at_pass };
    var host: FakeHost = .{ .allocator = allocator, .samplers = &samplers, .free_slots = nslots };
    var next_req: usize = 0;
    var prompt_pos: [max_rows]u32 = @splat(0);
    while (true) {
        // Admission and prefill: the request's first token comes from its prompt.
        var slot: u32 = 0;
        while (slot < nslots and next_req < reqs.len) : (slot += 1) {
            if (host.slot_req[slot] != null) continue;
            const req = &reqs[next_req];
            next_req += 1;
            host.free_slots -= 1;
            if (req.sample_seed) |seed| samplers[slot] = FakeSampler.init(seed);
            model.reset(slot, req.prompt_seed);
            var tok = model.step(slot, 0, @truncate(req.prompt_seed));
            if (samplers[slot]) |*smp| tok = smp.draw(tok);
            prompt_pos[slot] = 1;
            req.tokens.append(allocator, tok) catch unreachable;
            if (req.cancel_after) |n| if (req.tokens.items.len >= n) {
                req.cancelled = true;
            };
            if (req.cancelled or tok == FakeModel.eos or req.tokens.items.len >= req.max_tokens) {
                req.done = true;
                host.leave(slot);
                continue;
            }
            host.slot_req[slot] = req;
        }
        host.waiting = reqs.len - next_req;
        var slots: [max_rows]u32 = undefined;
        var toks: [max_rows]u32 = undefined;
        var pos: [max_rows]u32 = undefined;
        var n: usize = 0;
        for (host.slot_req[0..nslots], 0..) |r, s| if (r) |req| {
            slots[n] = @intCast(s);
            toks[n] = req.tokens.items[req.tokens.items.len - 1];
            pos[n] = prompt_pos[s] + @as(u32, @intCast(req.tokens.items.len)) - 1;
            n += 1;
        };
        if (n == 0) {
            if (next_req == reqs.len) break;
            continue;
        }
        if (n == 1) if (luck) |random| {
            const req = host.slot_req[slots[0]].?;
            var drafting: FakeDrafting = .{ .dev = &dev, .host = &host, .slot = slots[0], .luck = random };
            const produced: u32 = @intCast(req.tokens.items.len);
            var at: mtp_policy.Progress = .{ .next = toks[0], .position = pos[0], .produced = produced };
            var stats: mtp_policy.Result = .{ .enabled = true };
            const limits: mtp_policy.DecodeLimits = .{ .max_tokens = @intCast(req.max_tokens), .initial_position = prompt_pos[slots[0]], .max_context = 1 << 20, .eos = FakeModel.eos, .draft_limit = 7 };
            if (!try mtp_policy.decodeCycle(&drafting, limits, &at, &stats)) {
                req.done = true;
                host.leave(slots[0]);
            }
            continue;
        };
        if (overlapped) {
            run(&dev, &host, slots[0..n], toks[0..n], pos[0..n]);
        } else {
            var live: [max_rows]bool = @splat(true);
            var out: [max_rows]u32 = undefined;
            dev.beginHost(toks[0..n], pos[0..n], slots[0..n]) catch |err| {
                dev.abort();
                host.fail(slots[0..n], live[0..n], err);
                continue;
            };
            try dev.continueWith(toks[0..n]);
            try dev.finish(out[0..n]);
            host.publish(slots[0..n], live[0..n], out[0..n]);
        }
    }
    for (samplers) |smp| try std.testing.expect(smp == null);
    return dev;
}

fn testRequests() [11]FakeRequest {
    return .{
        .{ .prompt_seed = 11, .max_tokens = 40 },
        .{ .prompt_seed = 12, .max_tokens = 3 },
        .{ .prompt_seed = 13, .max_tokens = 1 },
        .{ .prompt_seed = 14, .max_tokens = 2 },
        .{ .prompt_seed = 15, .max_tokens = 64, .cancel_after = 9 },
        .{ .prompt_seed = 16, .max_tokens = 200 },
        .{ .prompt_seed = 17, .max_tokens = 25 },
        .{ .prompt_seed = 18, .max_tokens = 90 },
        .{ .prompt_seed = 19, .max_tokens = 7 },
        .{ .prompt_seed = 20, .max_tokens = 150, .cancel_after = 30 },
        .{ .prompt_seed = 21, .max_tokens = 12 },
    };
}

/// testRequests with some of them sampled: `pattern` bit i samples request i.
fn sampledRequests(pattern: u16) [11]FakeRequest {
    var reqs = testRequests();
    for (&reqs, 0..) |*r, i| if (pattern & (@as(u16, 1) << @intCast(i)) != 0) {
        r.sample_seed = 1000 + i;
    };
    return reqs;
}

fn expectSolo(a: std.mem.Allocator, reqs: []const FakeRequest) !void {
    for (reqs) |r| {
        const solo = try soloTokens(a, r);
        defer a.free(solo);
        try std.testing.expect(r.done and !r.failed);
        try std.testing.expectEqualSlices(u32, solo, r.tokens.items);
    }
}

test "overlapped slot passes emit what each request emits alone, across joins, ends and cancels" {
    const a = std.testing.allocator;
    for ([_]u32{ 2, 3, 4, 8 }) |nslots| {
        var reqs = testRequests();
        defer for (&reqs) |*r| r.tokens.deinit(a);
        const dev = try serve(a, &reqs, nslots, true, null);
        // The overlap must actually happen, not only drain.
        try std.testing.expect(dev.ahead > 0);
        var seq = testRequests();
        defer for (&seq) |*r| r.tokens.deinit(a);
        _ = try serve(a, &seq, nslots, false, null);
        try expectSolo(a, &reqs);
        try expectSolo(a, &seq);
    }
}

test "sampled rows are not run ahead and draw what each request draws alone" {
    const a = std.testing.allocator;
    // Every request, every other one, a single long one, and none sampled.
    for ([_]u16{ 0x7FF, 0x555, 0x020, 0x0AA, 0 }) |pattern| {
        for ([_]u32{ 2, 3, 4, 8 }) |nslots| {
            var reqs = sampledRequests(pattern);
            defer for (&reqs) |*r| r.tokens.deinit(a);
            // FakeDevice refuses to gather a sampled row's token, which a
            // pass run ahead with a sampled row would do.
            const dev = try serve(a, &reqs, nslots, true, null);
            try expectSolo(a, &reqs);
            // With every request sampled nothing runs ahead; greedy rows
            // still do once the batch holds no sampled row.
            if (pattern == 0x7FF) try std.testing.expectEqual(@as(usize, 0), dev.ahead);
            if (pattern == 0x020 or pattern == 0) try std.testing.expect(dev.ahead > 0);
            var seq = sampledRequests(pattern);
            defer for (&seq) |*r| r.tokens.deinit(a);
            _ = try serve(a, &seq, nslots, false, null);
            try expectSolo(a, &seq);
        }
    }
}

test "a request that decodes alone drafts between shared passes and emits what it emits alone" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(3);
    for ([_]u16{ 0, 0x555, 0x7FF }) |pattern| {
        for ([_]u32{ 1, 2, 3, 4 }) |nslots| {
            for (0..20) |_| {
                var reqs = sampledRequests(pattern);
                defer for (&reqs) |*r| r.tokens.deinit(a);
                const dev = try serveDrafting(a, &reqs, nslots, true, null, prng.random());
                try expectSolo(a, &reqs);
                try std.testing.expect(dev.cycles > 0);
                // One slot shares no pass; with several, requests do both.
                try std.testing.expectEqual(nslots > 1, dev.passes > 0);
            }
        }
    }
}

test "a device error fails the rows of the batch and the rest still serves" {
    const a = std.testing.allocator;
    for ([_]u16{ 0, 0x555 }) |pattern| {
        var reqs = sampledRequests(pattern);
        defer for (&reqs) |*r| r.tokens.deinit(a);
        _ = try serve(a, &reqs, 4, true, 6);
        var failed: usize = 0;
        for (reqs) |r| {
            try std.testing.expect(r.done or r.failed);
            if (r.failed) {
                failed += 1;
                continue;
            }
            const solo = try soloTokens(a, r);
            defer a.free(solo);
            try std.testing.expectEqualSlices(u32, solo, r.tokens.items);
        }
        try std.testing.expect(failed > 0);
    }
}
