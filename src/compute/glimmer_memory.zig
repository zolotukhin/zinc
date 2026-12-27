//! Long contexts for the packed Muse Glimmer engine on cards that cannot hold
//! them beside the weights.
//! @section Inference Runtime
//!
//! The slots' caches start as addresses for whole contexts. A slot gets device
//! memory when a text comes to it, and more as that grows (`Pages`). When none
//! is left, feed-forward matrices make room (`Matrices`): one that is away
//! stays in host memory, and the GPU's copy engine brings it ahead of each
//! launch that reads it, while the launches before that one run. A pass reads
//! them all in turn, so what comes next is always known, and the copies use the
//! time between two passes too. They slow a pass down only where they take
//! longer than all the rest.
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
/// Bytes of a cache block, the keys and values of 16 positions of a K/V head,
/// and of the scales of those.
pub const block_bytes = 4096;
pub const scale_bytes = 64;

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

/// The slots' device memory, where it does not hold every slot's whole context:
/// their caches are addresses at first (buffer.reserveBuffer). A slot that has
/// a text has its `rests`. The global layers' rows, [layer][slot][K/V head][block]
/// in `cache`, get memory as the text grows.
pub const Pages = struct {
    ctx: ?*shim.CudaCtx,
    cache: *const Buffer,
    slots: u32,
    /// Bytes of a K/V head's blocks for a slot's whole context: whole pages.
    piece_bytes: usize,
    /// The rings, the drafter's, and the scales of the global layers' rows.
    rests: [3]Rest = @splat(.{}),
    /// Whether a slot has those, and how many steps of positions have memory.
    open: [plan.max_tree]bool = @splat(false),
    steps: [plan.max_tree]u32 = @splat(0),

    /// What else a slot needs, by layer and slot: `bytes` each, in whole pages.
    pub const Rest = struct { cache: *const Buffer = &none, layers: u32 = 0, bytes: usize = 0 };

    /// Positions that get their memory together, a page of each piece. Attention
    /// loads whole strides of 64 positions, and none reaches into the next step.
    pub const step = buffer.map_page / block_bytes * plan.block;
    const step_bytes = buffer.map_page;

    pub fn stepsFor(rows: u32) u32 {
        return std.math.divCeil(u32, rows, step) catch unreachable;
    }

    /// Blocks of the context, so many that a slot's scales in a layer are whole pages.
    pub fn blocksOf(tokens: u32) u32 {
        return @intCast(std.mem.alignForward(usize, std.math.divCeil(u32, tokens, plan.block) catch unreachable, buffer.map_page / scale_bytes / kv_heads));
    }

    /// Bytes of a slot's scales in a layer.
    pub fn scalesOf(blocks: u32) usize {
        return @as(usize, kv_heads) * blocks * scale_bytes;
    }

    /// The longest context up to `most`, in steps of 8,192 tokens, that a slot
    /// can fill with `bytes`, of which its rings take `rings`.
    pub fn mostTokens(bytes: u64, rings: u64, most: u32) u32 {
        var steps = stepsFor(most);
        while (steps > 0) : (steps -= 1) {
            const tokens = @min(most, steps * step);
            if (rings + n_layers / 4 * scalesOf(blocksOf(tokens)) + pieces * @as(u64, steps) * step_bytes <= bytes) return tokens;
        }
        return 0;
    }

    /// What the rings take of that.
    pub fn ringBytes(self: *const Pages) u64 {
        return self.rests[0].layers * self.rests[0].bytes + self.rests[1].layers * self.rests[1].bytes;
    }

    /// Device memory of a slot whose text has `steps` steps, and what a slot has now.
    pub fn bytesWith(self: *const Pages, steps: u32) u64 {
        var sum: u64 = pieces * @min(@as(u64, steps) * step_bytes, self.piece_bytes);
        for (self.rests) |r| sum += r.layers * r.bytes;
        return sum;
    }
    pub fn bytesOf(self: *const Pages, slot: u32) u64 {
        return if (self.open[slot]) self.bytesWith(self.steps[slot]) else 0;
    }

    pub fn mapped(self: *const Pages) u64 {
        var sum: u64 = 0;
        for (0..self.slots) |slot| sum += self.bytesOf(@intCast(slot));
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
        const opens = !self.open[slot];
        errdefer if (opens) self.close(slot) else self.cut(slot, had);
        self.open[slot] = true;
        if (opens) for (self.rests) |r| for (0..r.layers) |layer| try buffer.mapPages(self.ctx, r.cache, (layer * self.slots + slot) * r.bytes, r.bytes);
        for (had..steps) |at| for (0..pieces) |piece| {
            const range = self.rangeOf(slot, piece, @intCast(at));
            if (range.end > range.first) try buffer.mapPages(self.ctx, self.cache, range.first, range.end - range.first);
        };
        self.steps[slot] = steps;
    }

    /// Free the memory of a slot's steps from `steps` on.
    pub fn cut(self: *Pages, slot: u32, steps: u32) void {
        self.free(slot, steps, false);
    }

    /// Free all of a slot's memory.
    pub fn close(self: *Pages, slot: u32) void {
        self.free(slot, 0, true);
        self.open[slot] = false;
    }

    fn free(self: *Pages, slot: u32, steps: u32, rests: bool) void {
        var gone = buffer.Unmapping(pieces + 2 * n_layers){};
        for (0..pieces) |piece| gone.add(self.cache, self.rangeOf(slot, piece, steps).first, self.rangeOf(slot, piece, 0).first + self.piece_bytes);
        if (rests) for (self.rests) |r| for (0..r.layers) |layer| {
            const first = (layer * self.slots + slot) * r.bytes;
            gone.add(r.cache, first, first + r.bytes);
        };
        gone.run(self.ctx);
        self.steps[slot] = steps;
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
    for ([_]u32{ 1, 3 }) |slots| for ([_]u32{ 4096, 100_000, 262_144, 300_000 }) |tokens| {
        const blocks = Pages.blocksOf(tokens);
        const p = Pages{ .ctx = null, .cache = undefined, .slots = slots, .piece_bytes = @as(usize, blocks) * block_bytes };
        try std.testing.expect(p.piece_bytes % buffer.map_page == 0 and Pages.scalesOf(blocks) % buffer.map_page == 0);
        try std.testing.expect(blocks * plan.block >= std.mem.alignForward(u32, tokens, 64));
        const steps: u32 = @intCast(p.piece_bytes / Pages.step_bytes);
        try std.testing.expect(Pages.stepsFor(tokens) <= steps);
        var end: usize = 0;
        for (0..n_layers / 4) |layer| for (0..slots) |slot| for (0..kv_heads) |head| {
            for (0..steps) |at| {
                const range = p.rangeOf(@intCast(slot), layer * kv_heads + head, @intCast(at));
                try std.testing.expectEqual(end, range.first);
                try std.testing.expect(range.end > range.first and range.end % buffer.map_page == 0);
                end = range.end;
            }
        };
        try std.testing.expectEqual(slots * p.bytesWith(steps), end);
    };
}

test "a slot without a text takes no memory, and one can take nearly all" {
    const rings = 39 * (2 << 20) + 5 * (8 << 20);
    var p = Pages{ .ctx = null, .cache = undefined, .slots = 4, .piece_bytes = @as(usize, Pages.blocksOf(524_288)) * block_bytes, .rests = .{
        .{ .layers = 39, .bytes = 2 << 20 },
        .{ .layers = 5, .bytes = 8 << 20 },
        .{ .layers = n_layers / 4, .bytes = Pages.scalesOf(Pages.blocksOf(524_288)) },
    } };
    try std.testing.expectEqual(@as(u64, 0), p.mapped());
    try std.testing.expectEqual(@as(u64, rings), p.ringBytes());
    p.open[1] = true;
    p.open[3] = true;
    p.steps[3] = 64;
    // 6,760 bytes a token, and what the scales take of a context that is not used up.
    try std.testing.expectEqual(@as(u64, 2 * (rings + (52 << 20)) + 64 * (52 << 20)), p.mapped());
    // An RX 9070 XT: 1.32 GB beside all weights, and with what the matrices can free.
    const beside = 1_320_000_000;
    const most = beside + (n_layers - places) * 68_530_176;
    try std.testing.expectEqual(@as(u32, 172_032), Pages.mostTokens(beside, rings, 524_288));
    try std.testing.expectEqual(@as(u32, 524_288), Pages.mostTokens(most, rings, 524_288));
    try std.testing.expectEqual(@as(u32, 679_936), Pages.mostTokens(most, rings, 1 << 20));
    try std.testing.expectEqual(@as(u32, 0), Pages.mostTokens(rings, rings, 1 << 20));
}
