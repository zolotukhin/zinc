//! Context-sized buffers that get device memory as a conversation grows.
//! @section Inference Runtime
//! With Qwen4's expert cache (loader_cuda.ExpertPool) every byte of the card
//! that nothing else needs holds experts. The K/V cache and the index keys then
//! start as addresses for the whole context, and take memory from the experts
//! only for the positions in use (ForwardCuda.setRows).
const std = @import("std");
const build_options = @import("build_options");
const buffer = @import("../cuda/buffer.zig");

const is_rocm = std.mem.eql(u8, build_options.backend, "rocm");

/// Positions that get their memory together: a step maps in about 4 ms, and
/// Qwen4's takes 200 to 260 MiB, about 140 experts.
pub const step: u32 = 16384;

/// One buffer: `row` bytes for every `per` positions, for up to `most` of them.
pub const Buf = struct {
    buf: *const buffer.CudaBuffer,
    row: usize,
    per: u32 = 1,
    most: u32,

    fn bytes(self: Buf, rows: u32) usize {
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
    rows: u32 = 0,

    /// The positions to have memory for so that the first `end` do.
    pub fn atLeast(self: *const PagedRows, end: u32) u32 {
        return @min(self.max, std.mem.alignForward(u32, @max(end, 1), step));
    }

    /// The step before `rows` of them; the first step stays.
    pub fn before(self: *const PagedRows, rows: u32) u32 {
        return @min(self.max, @max(step, std.mem.alignBackward(u32, rows -| 1, step)));
    }

    /// Device memory of the first `rows` positions.
    pub fn bytes(self: *const PagedRows, rows: u32) u64 {
        var sum: u64 = 0;
        for (self.bufs) |b| sum += b.bytes(rows);
        return sum;
    }

    /// Give positions memory until the first `rows` have it, or as many steps
    /// as there is memory for.
    pub fn grow(self: *PagedRows, ctx: anytype, rows: u32) !void {
        while (self.rows < rows) {
            const next = self.atLeast(self.rows + 1);
            errdefer self.unmap(ctx, self.rows);
            for (self.bufs) |b| {
                const at = b.bytes(self.rows);
                if (b.bytes(next) > at) try buffer.mapPages(ctx, b.buf, at, b.bytes(next) - at);
            }
            self.rows = next;
        }
    }

    /// Free the memory of all positions from `rows` on, a result of `atLeast`.
    pub fn shrink(self: *PagedRows, ctx: anytype, rows: u32) void {
        if (rows >= self.rows) return;
        self.rows = rows;
        self.unmap(ctx, rows);
    }

    fn unmap(self: *const PagedRows, ctx: anytype, rows: u32) void {
        for (self.bufs) |b| buffer.unmapPages(ctx, b.buf, b.bytes(rows));
    }
};

/// A context-sized buffer of `size` bytes through `guard`: with an expert pool
/// only its addresses, else its memory too.
pub fn createBuffer(guard: anytype, model: anytype, size: usize) !buffer.CudaBuffer {
    if (comptime is_rocm) if (model.expert_pool != null)
        return guard.own(try buffer.reserveBuffer(guard.ctx, std.mem.alignForward(usize, size, buffer.map_page)));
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
    const p = PagedRows{ .bufs = &bufs, .max = 100000 };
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
        if (rows == p.max) break;
    }
}
