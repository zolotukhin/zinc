//! Host loops split over a few threads.
//!
//! Prefill stages per-token rows on the CPU (embedding dequant, PLE gather)
//! while the GPU waits for them; splitting that loop over up to eight threads
//! shortens the wait.
//! @section Inference Runtime

const std = @import("std");
const host_io = @import("host_io");

const max_threads = 8;

/// ZINC_HOST_THREADS caps the threads (1 runs everything inline).
fn threadCap() usize {
    const v = host_io.getenv("ZINC_HOST_THREADS") orelse return max_threads;
    const n = std.fmt.parseInt(usize, v, 10) catch return max_threads;
    return std.math.clamp(n, 1, max_threads);
}

/// Call `func(ctx, begin, end)` on disjoint ranges that cover [0, n): the
/// caller's thread runs the first range and up to seven spawned threads
/// (fewer with ZINC_HOST_THREADS or fewer CPUs) run the rest, every range at
/// least `min_per` long. A range whose thread fails to spawn runs on the
/// caller's thread. Returns after all ranges are done.
pub fn forRanges(n: usize, min_per: usize, ctx: anytype, comptime func: fn (@TypeOf(ctx), usize, usize) void) void {
    const cpus = std.Thread.getCpuCount() catch 1;
    const parts = @min(@min(cpus, threadCap()), @max(1, n / @max(1, min_per)));
    if (parts <= 1) return func(ctx, 0, n);
    const per = (n + parts - 1) / parts;
    var threads: [max_threads]?std.Thread = @splat(null);
    var i: usize = 1;
    while (i < parts) : (i += 1) {
        const begin = i * per;
        if (begin >= n) break;
        const end = @min(n, begin + per);
        threads[i] = std.Thread.spawn(.{}, func, .{ ctx, begin, end }) catch blk: {
            func(ctx, begin, end);
            break :blk null;
        };
    }
    func(ctx, 0, @min(n, per));
    for (threads[1..parts]) |t| if (t) |thread| thread.join();
}

test "forRanges covers every index once" {
    var hits: [1000]u8 = @splat(0);
    const Ctx = struct {
        hits: []u8,
        fn run(c: *const @This(), begin: usize, end: usize) void {
            for (begin..end) |i| c.hits[i] += 1;
        }
    };
    const ctx = Ctx{ .hits = &hits };
    forRanges(hits.len, 64, &ctx, Ctx.run);
    for (hits) |h| try std.testing.expectEqual(@as(u8, 1), h);
    forRanges(10, 64, &ctx, Ctx.run);
    for (hits[0..10]) |h| try std.testing.expectEqual(@as(u8, 2), h);
}
