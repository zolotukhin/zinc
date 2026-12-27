//! Long contexts for the packed Muse Glimmer engine on cards that cannot hold
//! them beside the weights.
//! @section Inference Runtime
//!
//! The global layers' caches start as addresses for the whole context and get
//! device memory as the texts grow (`Pages`). When none is left, feed-forward
//! matrices make room (`Matrices`): one that is away stays in host memory, and
//! the GPU's copy engine brings it ahead of each launch that reads it, while
//! the launches before that one run. A pass reads them all in turn, so what
//! comes next is always known, and the copies use the time between two passes
//! too. They slow a pass down only where they take longer than all the rest.
const std = @import("std");
const buffer = @import("../cuda/buffer.zig");
const shim = @import("../cuda/c.zig").shim;
const plan = @import("glimmer_rows.zig");

const log = std.log.scoped(.glimmer_memory);
const Buffer = buffer.CudaBuffer;
const none = Buffer{ .handle = null, .size = 0 };

/// Layers of the model, and pieces that a slot's global caches have: two K/V
/// heads in each of 13 layers.
pub const n_layers = 52;
const kv_heads = 2;
const pieces = n_layers / 4 * kv_heads;
/// Bytes of 16 positions of a K/V head.
const block_bytes = 8192;

/// Buffers for the matrices that are away: one is read while the other fills. A
/// third would save a few more waits, but it takes the memory of a matrix.
pub const places = 2;

/// Layers in the order in which their matrices leave. However many are away,
/// they lie evenly between those that are not, and so do their copies: steps of
/// the golden section leave no gap much wider than the others.
const leaving: [n_layers]u8 = blk: {
    var order: [n_layers]u8 = undefined;
    var taken: u64 = 0;
    var n: usize = 0;
    var at: u32 = 0;
    while (n < n_layers) : (at +%= 0x9e3779b9) {
        const layer = @as(u64, at) * n_layers >> 32;
        if (taken >> @intCast(layer) & 1 != 0) continue;
        taken |= @as(u64, 1) << @intCast(layer);
        order[n] = @intCast(layer);
        n += 1;
    }
    break :blk order;
};

/// The first `n` layers that leave, in the order of a pass.
fn runOf(n: u32) [n_layers]u8 {
    var run = leaving;
    std.mem.sort(u8, run[0..n], {}, std.sort.asc(u8));
    return run;
}

/// One matrix of each layer, all of the same size, which every pass reads in the
/// order of the layers.
pub const Matrices = struct {
    ctx: ?*shim.CudaCtx,
    /// Where each is on the device. One without a handle is away.
    home: [n_layers]*Buffer,
    bytes: usize,
    /// Copies in host memory of those that are away or may have to leave.
    copies: [n_layers]?[]u8 = @splat(null),
    /// How many are away, the first of `leaving`, and their layers in order.
    /// Never as few as there are `places`, which take their memory.
    away: u32 = 0,
    run: [n_layers]u8 = leaving,
    /// The one in `run` that the next launch reads.
    next: u32 = 0,
    place: [places]Buffer = @splat(none),
    /// The copy into each place that is under way or done (rocm_fill), or 0.
    fill: [places]u64 = @splat(0),
    /// The place that the next launch reads.
    turn: u32 = 0,

    pub fn deinit(self: *Matrices) void {
        self.stop();
        for (&self.place) |*b| buffer.freeBuffer(b);
        for (self.copies) |copy| if (copy) |bytes| buffer.freeHost(bytes);
    }

    /// The matrix of `layer`, for the launch that the caller makes next.
    pub fn take(self: *Matrices, layer: usize) *const Buffer {
        if (self.home[layer].handle != null) return self.home[layer];
        std.debug.assert(self.run[self.next] == layer);
        const p = self.turn;
        self.turn = (p + 1) % places;
        self.next = (self.next + 1) % self.away;
        if (self.fill[p] != 0) {
            shim.rocm_read_fill(self.ctx, self.fill[p]);
            // This place is the last to be read again, after the others.
            self.fill[p] = self.startFill(p, (self.next + places - 1) % self.away, self.fill[p]);
        } else buffer.uploadAsync(self.ctx, &self.place[p], self.copies[layer].?);
        return &self.place[p];
    }

    fn startFill(self: *Matrices, p: usize, which: u32, after: u64) u64 {
        return shim.rocm_fill(self.ctx, self.place[p].handle, self.copies[self.run[which]].?.ptr, self.bytes, after);
    }

    /// Before copies of others (rocm_fill). `restart` goes on.
    pub fn stop(self: *Matrices) void {
        shim.rocm_end_fills(self.ctx);
        self.fill = @splat(0);
    }

    /// Fill the places with what a pass reads first, also after one that did not
    /// run to its end.
    pub fn restart(self: *Matrices) void {
        self.stop();
        self.next = 0;
        self.turn = 0;
        if (self.away == 0) return;
        _ = shim.rocm_direct_launches(self.ctx, 1);
        for (&self.fill, 0..) |*number, p| number.* = self.startFill(p, @intCast(p), 0);
    }

    /// Have host copies of the first `n` that leave.
    pub fn copyOut(self: *Matrices, n: u32) !void {
        for (leaving[0..n]) |layer| {
            if (self.copies[layer] != null) continue;
            const copy = try buffer.allocHost(u8, self.bytes);
            buffer.download(self.ctx, self.home[layer], copy);
            self.copies[layer] = copy;
        }
    }

    /// Send matrices away or bring them back until `n` are away, between two
    /// commands. Those that there is no memory for stay away.
    pub fn set(self: *Matrices, n: u32) !void {
        std.debug.assert(n <= n_layers and (n == 0 or n > places));
        if (n == self.away) return;
        try self.copyOut(n);
        self.stop();
        while (self.away < n) : (self.away += 1) {
            const home = self.home[leaving[self.away]];
            if (self.away < places) self.place[self.away] = home.* else buffer.freeBuffer(home);
            home.* = none;
        }
        while (self.away > n) {
            const last = self.away - 1;
            const layer = leaving[last];
            if (last < places) {
                self.home[layer].* = self.place[last];
                self.place[last] = none;
            } else self.home[layer].* = buffer.createBuffer(self.ctx, self.bytes) catch break;
            buffer.upload(self.ctx, self.home[layer], self.copies[layer].?);
            self.away = last;
        }
        self.run = runOf(self.away);
        self.restart();
    }

    /// How many must be away to free `bytes`, or null if all are too few.
    pub fn awayFor(self: *const Matrices, bytes: u64) ?u32 {
        if (bytes == 0) return 0;
        const n = std.math.divCeil(u64, bytes, self.bytes) catch unreachable;
        return if (n + places > n_layers) null else @intCast(n + places);
    }

    /// Device memory that those now away have freed, and the most they can.
    pub fn freed(self: *const Matrices) u64 {
        return @as(u64, self.away -| places) * self.bytes;
    }

    pub fn mostFreed(self: *const Matrices) u64 {
        return @as(u64, n_layers - places) * self.bytes;
    }
};

/// The global layers' caches, [layer][slot][K/V head][block], as addresses for
/// the whole context, of which the first positions of each slot have memory.
pub const Pages = struct {
    ctx: ?*shim.CudaCtx,
    cache: *const Buffer,
    slots: u32,
    /// Bytes of a K/V head's blocks for a slot's whole context: whole pages.
    piece_bytes: usize,
    /// Steps of positions that have memory, by slot.
    steps: [plan.max_tree]u32 = @splat(0),

    /// Positions that get their memory together, a page of each piece. Attention
    /// loads whole strides of 64 positions, and none reaches into the next step.
    pub const step = buffer.map_page / block_bytes * plan.block;
    const step_bytes = buffer.map_page;

    pub fn stepsFor(rows: u32) u32 {
        return std.math.divCeil(u32, rows, step) catch unreachable;
    }

    /// Blocks of the context in whole pages.
    pub fn blocksOf(tokens: u32) u32 {
        return @intCast(std.mem.alignForward(usize, std.math.divCeil(u32, tokens, plan.block) catch unreachable, buffer.map_page / block_bytes));
    }

    /// The largest context, in steps of 4,096 tokens, of which `slots` slots fill `bytes`.
    pub fn mostTokens(bytes: u64, slots: u32, most: u32) u32 {
        return @intCast(@min(most, bytes / slots / (pieces * step_bytes) * step));
    }

    /// Device memory of a slot's first `steps` steps, and of all that have some.
    pub fn bytesOf(self: *const Pages, steps: u32) u64 {
        return pieces * @min(@as(u64, steps) * step_bytes, self.piece_bytes);
    }

    pub fn mapped(self: *const Pages) u64 {
        var sum: u64 = 0;
        for (self.steps[0..self.slots]) |steps| sum += self.bytesOf(steps);
        return sum;
    }

    /// Where step `at` of a slot's piece begins and ends in the cache.
    pub fn rangeOf(self: *const Pages, slot: u32, piece: usize, at: u32) struct { first: usize, end: usize } {
        const start = ((piece / kv_heads * self.slots + slot) * kv_heads + piece % kv_heads) * self.piece_bytes;
        return .{
            .first = start + @min(@as(usize, at) * step_bytes, self.piece_bytes),
            .end = start + @min(@as(usize, at + 1) * step_bytes, self.piece_bytes),
        };
    }

    /// Give a slot memory until it has `steps` steps, or, if that fails, no more than before.
    pub fn grow(self: *Pages, slot: u32, steps: u32) !void {
        const had = self.steps[slot];
        errdefer self.cut(slot, had);
        for (had..steps) |at| for (0..pieces) |piece| {
            const range = self.rangeOf(slot, piece, @intCast(at));
            if (range.end > range.first) try buffer.mapPages(self.ctx, self.cache, range.first, range.end - range.first);
        };
        self.steps[slot] = steps;
    }

    /// Free the memory of a slot's steps from `steps` on.
    pub fn cut(self: *Pages, slot: u32, steps: u32) void {
        for (0..pieces) |piece| {
            const first = self.rangeOf(slot, piece, steps).first;
            const end = self.rangeOf(slot, piece, 0).first + self.piece_bytes;
            if (first < end) buffer.unmapRange(self.ctx, self.cache, first, end);
        }
        self.steps[slot] = steps;
    }

    /// Views of the pages of steps `from`..`steps` of a slot, for `use` to work on.
    pub fn eachNew(self: *const Pages, slot: u32, from: u32, user: anytype, comptime use: anytype) !void {
        for (from..self.steps[slot]) |at| for (0..pieces) |piece| {
            const range = self.rangeOf(slot, piece, @intCast(at));
            if (range.end == range.first) continue;
            var view = try buffer.aliasBuffer(self.cache, range.first, range.end - range.first);
            defer buffer.freeBuffer(&view);
            use(user, &view);
        };
    }
};

test "matrices leave from evenly spread layers, each once" {
    var seen: u64 = 0;
    for (leaving) |layer| seen |= @as(u64, 1) << @intCast(layer);
    try std.testing.expectEqual((@as(u64, 1) << n_layers) - 1, seen);
    for (places + 1..n_layers + 1) |n| {
        const run = runOf(@intCast(n));
        // The layers between two copies, also from the last of a pass to the first of the next.
        var most: usize = run[0] + n_layers - run[n - 1];
        for (run[1..n], run[0 .. n - 1]) |b, a| {
            try std.testing.expect(b > a);
            most = @max(most, b - a);
        }
        try std.testing.expect(most * n <= 2 * n_layers + n);
    }
}

test "as many matrices leave as a text needs" {
    var homes: [n_layers]Buffer = @splat(none);
    var m = Matrices{ .ctx = null, .home = undefined, .bytes = 68530176 };
    for (&m.home, &homes) |*to, *from| to.* = from;
    try std.testing.expectEqual(@as(?u32, 0), m.awayFor(0));
    // The first two only make places for others to come and go.
    try std.testing.expectEqual(@as(?u32, 3), m.awayFor(1));
    try std.testing.expectEqual(@as(?u32, 3), m.awayFor(m.bytes));
    try std.testing.expectEqual(@as(?u32, 4), m.awayFor(m.bytes + 1));
    try std.testing.expectEqual(@as(?u32, n_layers), m.awayFor(m.mostFreed()));
    try std.testing.expectEqual(@as(?u32, null), m.awayFor(m.mostFreed() + 1));
    for (0..n_layers + 1) |n| {
        m.away = @intCast(n);
        if (n > places) try std.testing.expectEqual(@as(?u32, @intCast(n)), m.awayFor(m.freed()));
    }
}

test "every slot's pages are its own, and hold its context" {
    for ([_]u32{ 1, 3 }) |slots| for ([_]u32{ 4096, 100_000, 262_144 }) |tokens| {
        const p = Pages{ .ctx = null, .cache = undefined, .slots = slots, .piece_bytes = @as(usize, Pages.blocksOf(tokens)) * block_bytes };
        try std.testing.expect(p.piece_bytes % buffer.map_page == 0);
        try std.testing.expect(p.piece_bytes / block_bytes * plan.block >= std.mem.alignForward(u32, tokens, 64));
        var end: usize = 0;
        for (0..n_layers / 4) |layer| for (0..slots) |slot| for (0..kv_heads) |head| {
            for (0..Pages.stepsFor(tokens)) |at| {
                const range = p.rangeOf(@intCast(slot), layer * kv_heads + head, @intCast(at));
                try std.testing.expectEqual(end, range.first);
                try std.testing.expect(range.end > range.first and range.end % buffer.map_page == 0);
                end = range.end;
            }
        };
        try std.testing.expectEqual(slots * p.bytesOf(Pages.stepsFor(tokens)), end);
    };
    // An RX 9070 XT: 1.1 GB beside all weights, and with what the matrices can free.
    const beside = 1_100_000_000;
    const most = beside + (n_layers - places) * 68_530_176;
    try std.testing.expectEqual(@as(u32, 81_920), Pages.mostTokens(beside, 1, 262_144));
    try std.testing.expectEqual(@as(u32, 262_144), Pages.mostTokens(most, 1, 262_144));
    try std.testing.expectEqual(@as(u32, 339_968), Pages.mostTokens(most, 1, 1 << 20));
    try std.testing.expectEqual(@as(u32, 167_936), Pages.mostTokens(most, 2, 1 << 20));
}
