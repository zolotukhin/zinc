//! Context-sized buffers that get memory as a conversation grows.
//! @section Inference Runtime
//! With Qwen4's expert cache (loader_cuda.ExpertPool) every byte of the card
//! that nothing else needs holds experts. The K/V cache and the index keys then
//! start as addresses for the whole context, and take memory from the experts
//! only for the positions in use (ForwardCuda.setRows). A context whose K/V the
//! card cannot hold keeps that of its first positions there and takes system
//! memory, which kernels read over the bus, for the later ones in use.
const std = @import("std");
const build_options = @import("build_options");
const buffer = @import("../cuda/buffer.zig");

const is_rocm = std.mem.eql(u8, build_options.backend, "rocm");

/// Positions that get their memory together: a step of device memory maps in
/// about 4 ms, and Qwen4's takes 200 to 260 MiB, about 140 experts.
pub const step: u32 = 16384;

/// One buffer: `row` bytes for every `per` positions, for up to `most` of them.
pub const Buf = struct {
    buf: *const buffer.CudaBuffer,
    /// Where the sequence's rows start in it, a multiple of buffer.map_page:
    /// request slots share a buffer.
    base: usize = 0,
    row: usize,
    per: u32 = 1,
    most: u32,
    /// Whether positions from PagedRows.device on have their rows in system
    /// memory: a K/V cache, of which a token reads a few blocks.
    spills: bool = false,

    /// Memory of the first `rows` positions.
    pub fn bytes(self: Buf, rows: u32) usize {
        const n = std.math.divCeil(usize, @min(rows, self.most), self.per) catch unreachable;
        return std.mem.alignForward(usize, n * self.row, buffer.map_page);
    }
};

/// The buffers of one sequence, all of which have memory for its first `rows`
/// positions.
pub const PagedRows = struct {
    bufs: []Buf,
    /// Positions of the context.
    max: u32,
    /// Positions whose K/V device memory can hold: a multiple of `step`, or the
    /// whole context. Slots share theirs, so there it moves (slot_pool.zig).
    device: u32,
    /// Positions that keep their memory whatever is in use.
    least: u32 = step,
    /// Short sequences get memory in smaller pieces, of this many positions
    /// (pieceOf), up to the first whole step. 0: only whole steps.
    piece: u32 = 0,
    rows: u32 = 0,
    /// Positions from `device` up to here have memory too, whatever `rows` is:
    /// rows in system memory of a longer sequence that is set aside. 0: none.
    kept: u32 = 0,

    /// The positions to have memory for so that the first `end` do.
    pub fn atLeast(self: *const PagedRows, end: u32) u32 {
        const unit = if (self.piece > 0 and end <= step / self.piece * self.piece) self.piece else step;
        return @min(self.max, @max(self.least, std.mem.alignForwardAnyAlign(u32, end, unit)));
    }

    /// The step before `rows` of them.
    pub fn before(self: *const PagedRows, rows: u32) u32 {
        const unit = if (self.piece > 0 and rows <= step) self.piece else step;
        return @min(self.max, @max(self.least, std.mem.alignBackwardAnyAlign(u32, rows -| 1, unit)));
    }

    /// Device memory of the first `rows` positions, and of those that are kept.
    pub fn bytes(self: *const PagedRows, rows: u32) u64 {
        var sum: u64 = 0;
        const from = @max(rows, self.device);
        for (self.bufs) |b| sum += if (b.spills) b.bytes(@min(rows, self.device)) else b.bytes(rows) + b.bytes(@max(from, self.kept)) - b.bytes(from);
        return sum;
    }

    /// System memory of the first `rows` positions, and of those that are kept.
    pub fn hostBytes(self: *const PagedRows, rows: u32) u64 {
        const end = @max(rows, self.kept);
        if (end <= self.device) return 0;
        var sum: u64 = 0;
        for (self.bufs) |b| if (b.spills) {
            sum += b.bytes(end) - b.bytes(self.device);
        };
        return sum;
    }

    /// Whether positions from `device` on can keep their memory while the ones
    /// before them have none: they share no page.
    pub fn splits(self: *const PagedRows) bool {
        for (self.bufs) |b| if (self.device < b.most and self.device / b.per * b.row % buffer.map_page != 0) return false;
        return true;
    }

    /// Give positions memory until the first `rows` have it, or as many steps
    /// as there is memory for.
    pub fn grow(self: *PagedRows, ctx: anytype, rows: u32) !void {
        defer if (self.kept <= self.rows) {
            self.kept = 0;
        };
        while (self.rows < rows) {
            const next = self.atLeast(self.rows + 1);
            if (self.rows >= self.device and next <= self.kept) {
                self.rows = next;
                continue;
            }
            errdefer self.unmap(ctx, .{ self.rows, next });
            for (self.bufs) |b| {
                const at = b.bytes(self.rows);
                const more = b.bytes(next) - at;
                if (more == 0) continue;
                if (b.spills and self.rows >= self.device) {
                    _ = try buffer.mapHostPages(ctx, b.buf, b.base + at, more);
                } else try buffer.mapPages(ctx, b.buf, b.base + at, more);
            }
            self.rows = next;
        }
    }

    /// Free the memory of all positions from `rows` on, a result of `atLeast`.
    pub fn shrink(self: *PagedRows, ctx: anytype, rows: u32) void {
        self.shrinkBut(ctx, rows, 0);
    }

    /// shrink, but those from `device` to `kept`, another result of `atLeast`,
    /// keep theirs (`splits`).
    pub fn shrinkBut(self: *PagedRows, ctx: anytype, rows: u32, kept: u32) void {
        const had = [2]u32{ self.rows, self.kept };
        self.rows = @min(rows, self.rows);
        self.kept = if (kept > @max(self.rows, self.device)) kept else 0;
        std.debug.assert(self.kept <= @max(had[0], had[1]));
        if (self.rows == had[0] and self.kept == had[1]) return;
        for (self.unused()) |range| self.unmap(ctx, range);
    }

    /// The positions without memory: from the first of each range to its end.
    fn unused(self: *const PagedRows) [2][2]u32 {
        if (self.kept == 0) return .{ .{ self.rows, self.max }, .{ self.max, self.max } };
        return .{ .{ @min(self.rows, self.device), self.device }, .{ self.kept, self.max } };
    }

    fn unmap(self: *const PagedRows, ctx: anytype, range: [2]u32) void {
        if (range[0] < range[1]) for (self.bufs) |b| buffer.unmapRange(ctx, b.buf, b.base + b.bytes(range[0]), b.base + b.bytes(range[1]));
    }
};

/// The positions, whole groups of 512, whose rows of `row` bytes one page
/// holds: a PagedRows.piece.
pub fn pieceOf(row: usize) u32 {
    const rows = buffer.map_page / row / 512 * 512;
    return if (rows < step) @intCast(rows) else 0;
}

/// Addresses for `size` bytes through `guard`, without memory.
pub fn reserve(guard: anytype, size: usize) !buffer.CudaBuffer {
    return guard.own(try buffer.reserveBuffer(guard.ctx, std.mem.alignForward(usize, size, buffer.map_page)));
}

/// A context-sized buffer of `size` bytes through `guard`, the first `device`
/// of them for positions device memory can hold: with an expert pool only its
/// addresses, else with the memory of those.
pub fn createBuffer(guard: anytype, model: anytype, size: usize, device: usize) !buffer.CudaBuffer {
    if (comptime is_rocm) if (model.expert_pool != null or device < size) {
        const buf = try reserve(guard, size);
        if (model.expert_pool == null and device > 0) try buffer.mapPages(guard.ctx, &buf, 0, std.mem.alignForward(usize, device, buffer.map_page));
        return buf;
    };
    return guard.createBuffer(size);
}

test "paged rows take whole pages, step by step, up to the context" {
    // Qwen4 on a 16 GB card: K and V in Q8, the raw keys' ring, one pooled key
    // for every four positions.
    var bufs = [_]Buf{
        .{ .buf = undefined, .row = 576, .most = 100000 },
        .{ .buf = undefined, .row = 256, .most = 65536 },
        .{ .buf = undefined, .row = 256, .per = 4, .most = 100000 },
    };
    const p = PagedRows{ .bufs = &bufs, .max = 100000, .device = 100000 };
    try std.testing.expectEqual(@as(u32, step), p.atLeast(0));
    try std.testing.expectEqual(@as(u32, step), p.atLeast(step));
    try std.testing.expectEqual(@as(u32, 2 * step), p.atLeast(step + 1));
    try std.testing.expectEqual(@as(u32, 100000), p.atLeast(99999));
    try std.testing.expectEqual(@as(u32, 6 * step), p.before(100000));
    try std.testing.expectEqual(@as(u32, step), p.before(2 * step));
    try std.testing.expectEqual(@as(u32, step), p.before(step));
    try std.testing.expectEqual(@as(u32, step), p.before(0));
    // 9, 4 and 1 MiB in 2 MiB pages; the ring stops at 65,536 positions.
    try std.testing.expectEqual(@as(u64, (10 + 4 + 2) << 20), p.bytes(step));
    try std.testing.expectEqual(@as(u64, (18 + 8 + 2) << 20), p.bytes(2 * step));
    try std.testing.expectEqual(@as(u64, (56 + 16 + 8) << 20), p.bytes(100000));
    // Every row lies in the memory of the step that holds it.
    var rows: u32 = p.atLeast(1);
    while (true) : (rows = p.atLeast(rows + 1)) {
        for (bufs) |b| try std.testing.expect(b.bytes(rows) * b.per >= @min(rows, b.most) * b.row);
        try std.testing.expectEqual(@as(u64, 0), p.hostBytes(rows));
        if (rows == p.max) break;
    }
}

test "K/V past the card's share is counted as system memory, and index keys never are" {
    // Qwen4's trained context, with the K/V of 262,144 tokens on the card.
    var bufs = [_]Buf{
        .{ .buf = undefined, .row = 576, .most = 1048576, .spills = true },
        .{ .buf = undefined, .row = 256, .per = 4, .most = 1048576 },
    };
    const p = PagedRows{ .bufs = &bufs, .max = 1048576, .device = 262144, .least = 262144 };
    // The card's share stays, and longer conversations grow in steps.
    try std.testing.expectEqual(@as(u32, 262144), p.atLeast(1));
    try std.testing.expectEqual(@as(u32, 262144), p.atLeast(262144));
    try std.testing.expectEqual(@as(u32, 262144 + step), p.atLeast(262145));
    try std.testing.expectEqual(@as(u32, 262144), p.before(262144 + step));
    try std.testing.expectEqual(@as(u32, 262144), p.before(262144));
    try std.testing.expectEqual(@as(u32, 1048576), p.atLeast(1048576));
    try std.testing.expectEqual(@as(u64, 144 << 20), p.bytes(262144) - bufs[1].bytes(262144));
    try std.testing.expectEqual(@as(u64, 0), p.hostBytes(262144));
    // 432 MiB of the buffer's 576 lie in system memory.
    try std.testing.expectEqual(@as(u64, 432 << 20), p.hostBytes(1048576));
    try std.testing.expectEqual(@as(u64, (144 + 64) << 20), p.bytes(1048576));
}

test "a long sequence set aside keeps its system memory beside a short one" {
    var bufs = [_]Buf{
        .{ .buf = undefined, .row = 576, .most = 1048576, .spills = true },
        .{ .buf = undefined, .row = 256, .per = 4, .most = 1048576 },
    };
    var p = PagedRows{ .bufs = &bufs, .max = 1048576, .device = 262144, .rows = step, .kept = 40 * step };
    try std.testing.expect(p.splits());
    // The card holds the short one's rows, and the index keys of both.
    const keys = @as(u64, 24 * step / 4 * 256);
    try std.testing.expectEqual(@as(u64, bufs[0].bytes(step) + bufs[1].bytes(step) + keys), p.bytes(step));
    try std.testing.expectEqual(p.bytes(40 * step), p.bytes(262144));
    try std.testing.expectEqual(@as(u64, 24 * step * 576), p.hostBytes(step));
    try std.testing.expectEqual(p.hostBytes(step), p.hostBytes(40 * step));
    try std.testing.expectEqual(@as(u64, 26 * step * 576), p.hostBytes(42 * step));
    try std.testing.expectEqual([2][2]u32{ .{ step, 262144 }, .{ 40 * step, 1048576 } }, p.unused());
    // Once the short one has grown past the card's share nothing lies between.
    p.rows = 20 * step;
    try std.testing.expectEqual([2][2]u32{ .{ 262144, 262144 }, .{ 40 * step, 1048576 } }, p.unused());
    // Neither does without a longer one.
    p.kept = 0;
    try std.testing.expectEqual([2][2]u32{ .{ 20 * step, 1048576 }, .{ 1048576, 1048576 } }, p.unused());
    // 17 steps of K/V end in the middle of a page.
    p.device = 17 * step;
    try std.testing.expect(!p.splits());
}

test "a short sequence takes one page of each buffer at a time" {
    var bufs = [_]Buf{
        .{ .buf = undefined, .row = 576, .most = 1048576, .spills = true },
        .{ .buf = undefined, .row = 256, .per = 4, .most = 1048576 },
    };
    const piece = pieceOf(576);
    try std.testing.expectEqual(@as(u32, 3584), piece);
    const p = PagedRows{ .bufs = &bufs, .max = 1048576, .device = 262144, .least = piece, .piece = piece };
    for ([_]u32{ 0, 1, 3584, 3585, 7169, 14336, 14337, step + 1 }, [_]u32{ 3584, 3584, 3584, 7168, 10752, 14336, step, 2 * step }) |end, rows|
        try std.testing.expectEqual(rows, p.atLeast(end));
    for ([_]u32{ 2 * step, step, 14336, 7168, 3584 }, [_]u32{ step, 14336, 10752, 3584, 3584 }) |rows, fewer|
        try std.testing.expectEqual(fewer, p.before(rows));
    for (1..5) |n| try std.testing.expectEqual(n * buffer.map_page, bufs[0].bytes(@intCast(n * piece)));
    try std.testing.expectEqual(5 * buffer.map_page, bufs[0].bytes(step));
    // Rows of a page or more have no smaller piece than a step.
    try std.testing.expectEqual(@as(u32, 0), pieceOf(128));
}
