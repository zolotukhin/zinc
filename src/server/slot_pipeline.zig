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
//! Rows decode independently of each other (a row's results are bit-equal
//! to its request decoded alone), so when a request joins or leaves never
//! changes another request's tokens.

const std = @import("std");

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
};

/// Whether the next pass may be recorded before the pass in flight is
/// finished: only when the batch it decodes is certain not to change except
/// by an end-of-sequence token. A request waiting for a slot that is free
/// is admitted between passes instead.
pub fn runAheadAllowed(rows: []const RowState, admission_waiting: bool) bool {
    if (admission_waiting) return false;
    for (rows) |row| {
        if (!row.live or row.cancelled) return false;
        // The pass in flight appends one token; the request ends there if
        // that reaches its budget.
        if (row.generated + 1 >= row.max_tokens) return false;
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
    // The pass in flight brings the request to 9 of 10: the next still runs.
    var near = ok;
    near.generated = 8;
    try std.testing.expect(runAheadAllowed(&.{ near, ok }, false));
    // It brings the request to its budget: the batch changes after it.
    near.generated = 9;
    try std.testing.expect(!runAheadAllowed(&.{ ok, near }, false));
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

/// The device side of `run` over FakeModel, checking the protocol: a pass
/// run ahead decodes the same slots from the tokens the pass in flight
/// computed, before the host has seen them, and the tokens the host then
/// passes to continueWith are those same tokens.
const FakeDevice = struct {
    model: *FakeModel,
    open: bool = false,
    open_in: [max_rows]u32 = undefined,
    open_pos: [max_rows]u32 = undefined,
    open_slots: [max_rows]u32 = undefined,
    open_n: usize = 0,
    inflight: bool = false,
    inflight_out: [max_rows]u32 = undefined,
    inflight_slots: [max_rows]u32 = undefined,
    inflight_n: usize = 0,
    passes: usize = 0,
    ahead: usize = 0,
    fail_at_pass: ?usize = null,

    fn beginHost(self: *FakeDevice, tokens: []const u32, positions: []const u32, slots: []const u32) !void {
        try std.testing.expect(!self.open and !self.inflight);
        try self.begin(tokens, positions, slots);
    }

    fn beginPrevious(self: *FakeDevice, positions: []const u32, slots: []const u32) !void {
        try std.testing.expect(!self.open and self.inflight);
        try std.testing.expectEqualSlices(u32, self.inflight_slots[0..self.inflight_n], slots);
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
        for (0..self.open_n) |r| self.inflight_out[r] = self.model.step(self.open_slots[r], self.open_pos[r], tokens[r]);
        @memcpy(self.inflight_slots[0..self.open_n], self.open_slots[0..self.open_n]);
        self.inflight_n = self.open_n;
        self.inflight = true;
        self.open = false;
    }

    fn finish(self: *FakeDevice, out: []u32) !void {
        try std.testing.expect(self.inflight);
        @memcpy(out, self.inflight_out[0..self.inflight_n]);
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
    tokens: std.ArrayList(u32) = .empty,
    cancelled: bool = false,
    done: bool = false,
    failed: bool = false,
};

/// The host side of `run` over a slot table, as ServeEngine keeps it.
const FakeHost = struct {
    allocator: std.mem.Allocator,
    slot_req: [max_rows]?*FakeRequest = @splat(null),
    waiting: usize = 0,
    free_slots: usize = 0,

    fn mayRunAhead(self: *FakeHost, slots: []const u32, live: []const bool) bool {
        var rows: [max_rows]RowState = undefined;
        for (slots, live, rows[0..slots.len]) |slot, alive, *row| {
            const req = self.slot_req[slot] orelse return false;
            row.* = .{ .live = alive, .generated = req.tokens.items.len, .max_tokens = req.max_tokens, .cancelled = req.cancelled };
        }
        return runAheadAllowed(rows[0..slots.len], self.waiting > 0 and self.free_slots > 0);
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
                self.slot_req[slot] = null;
                self.free_slots += 1;
            }
        }
    }

    fn fail(self: *FakeHost, slots: []const u32, live: []bool, err: anyerror) void {
        std.debug.assert(err == error.GpuExecutionFailed);
        for (slots, live) |slot, *alive| if (alive.*) {
            self.slot_req[slot].?.failed = true;
            self.slot_req[slot] = null;
            alive.* = false;
            self.free_slots += 1;
        };
    }
};

/// A request decoded alone: what every request must emit when it shares
/// passes with others.
fn soloTokens(allocator: std.mem.Allocator, req: FakeRequest) ![]u32 {
    var model: FakeModel = .{};
    model.reset(0, req.prompt_seed);
    var list: std.ArrayList(u32) = .empty;
    errdefer list.deinit(allocator);
    // The prompt's token: what prefill emits first.
    var tok = model.step(0, 0, @truncate(req.prompt_seed));
    var pos: u32 = 1;
    while (true) {
        try list.append(allocator, tok);
        if (req.cancel_after) |n| if (list.items.len >= n) break;
        if (tok == FakeModel.eos or list.items.len >= req.max_tokens) break;
        tok = model.step(0, pos, tok);
        pos += 1;
    }
    return list.toOwnedSlice(allocator);
}

/// Serve `reqs` on `nslots` slots the way the worker loop does: admit
/// waiting requests into free slots (reset + one-token prefill), then run
/// the batch with `run` (overlapped) or pass by pass, until all are done.
fn serve(allocator: std.mem.Allocator, reqs: []FakeRequest, nslots: u32, overlapped: bool, fail_at_pass: ?usize) !FakeDevice {
    var model: FakeModel = .{};
    var dev: FakeDevice = .{ .model = &model, .fail_at_pass = fail_at_pass };
    var host: FakeHost = .{ .allocator = allocator, .free_slots = nslots };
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
            model.reset(slot, req.prompt_seed);
            const tok = model.step(slot, 0, @truncate(req.prompt_seed));
            prompt_pos[slot] = 1;
            req.tokens.append(allocator, tok) catch unreachable;
            if (req.cancel_after) |n| if (req.tokens.items.len >= n) {
                req.cancelled = true;
            };
            if (req.cancelled or tok == FakeModel.eos or req.tokens.items.len >= req.max_tokens) {
                req.done = true;
                host.free_slots += 1;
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
        for (reqs, seq) |r, q| {
            const solo = try soloTokens(a, r);
            defer a.free(solo);
            try std.testing.expect(r.done and !r.failed);
            try std.testing.expectEqualSlices(u32, solo, r.tokens.items);
            try std.testing.expectEqualSlices(u32, solo, q.tokens.items);
        }
    }
}

test "a device error fails the rows of the batch and the rest still serves" {
    const a = std.testing.allocator;
    var reqs = testRequests();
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
