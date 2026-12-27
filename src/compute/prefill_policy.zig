//! Host-only routing for accelerator CLI, debug and slot prefill. Share the
//! decisions so prompt batching and SSM reduction selection cannot drift apart.
const std = @import("std");
// Only the WMMA scratch test below uses it (the host-side size of the batch
// Q8 scratch); it pulls no device code.
const native_memory_estimate = @import("../gpu/native_memory_estimate.zig");

pub const batch_threshold: usize = 32;

pub const Options = struct {
    rocm: bool,
    hybrid_dense: bool,
    mtp_prepared: bool = false,
    enabled: bool = true,
    /// The engine reads 2 to 31 tokens in one batch without a matvec for each
    /// (ForwardCuda.readsShortPrompts).
    short_prompts: bool = false,
};

pub fn useBatched(tokens: usize, options: Options) bool {
    if (!options.enabled or tokens < 2) return false;
    // Without the kernels for short prompts, a dense Qwen projection below 32
    // tokens takes a matvec per token. Batching the rest then saves nothing and
    // rounds differently: Qwen 3.6 27B's 19-token release prompt diverged at
    // generated token 16. So those prompts stay serial. MTP needs batched
    // hidden rows for priming; keep that path and MoE's routed prefill
    // unchanged. Long prompts must stay batched to meet the 4K timeout.
    return !options.rocm or !options.hybrid_dense or options.mtp_prepared or options.short_prompts or tokens >= batch_threshold;
}

/// How the short-prompt kernels take `T` tokens: `whole` of them 16 at a time,
/// the last 16 possibly not full, and a rest of up to 8 by itself.
pub fn shortLaunches(T: u32) struct { whole: u32, rest: u32 } {
    const rest = T % 16;
    return if (rest > 0 and rest <= 8) .{ .whole = T - rest, .rest = rest } else .{ .whole = T, .rest = 0 };
}

/// A launch of the ROCm int8 WMMA GEMMs over a prefill's token rows: `tiles`
/// tiles of `tile` tokens, the first starting at token `first`.
pub const WmmaLaunch = struct { tile: u32, tiles: u32, first: u32 };

/// The WMMA GEMMs' tile switches (ZINC_PREFILL_WMMA_TILES, _T80 and _TAIL).
pub const WmmaTiles = struct { tuned: bool = true, t80: bool = true, tail: bool = true };

/// The WMMA GEMMs' token launches for a T-row prefill GEMM (T >= 32): one
/// short-prompt kernel up to 80 tokens, else 112-token tiles. When a long
/// prompt's partial last tile fits a short kernel, that kernel takes it as a
/// second launch at its token offset.
pub fn wmmaLaunches(T: u32, o: WmmaTiles) struct { main: WmmaLaunch, tail: ?WmmaLaunch } {
    const short: u32 = if (o.tuned and T <= 48) 48 else if (o.tuned and T <= 64) 64 else if (o.t80 and T <= 80) 80 else 0;
    const whole = WmmaLaunch{ .tile = if (short != 0) short else 112, .tiles = (T + 111) / 112, .first = 0 };
    const rest = T % 112;
    if (short != 0 or !o.tail or !o.tuned or T <= 112 or rest == 0) return .{ .main = whole, .tail = null };
    const tile: u32 = if (rest <= 16) 16 else if (rest <= 48) 48 else if (rest <= 64) 64 else if (rest <= 80 and o.t80) 80 else 0;
    if (tile == 0) return .{ .main = whole, .tail = null };
    return .{ .main = .{ .tile = 112, .tiles = T / 112, .first = 0 }, .tail = .{ .tile = tile, .tiles = 1, .first = T - rest } };
}

/// How many token tiles one launch of the 256-row WMMA GEMMs takes. A launch
/// that needs more than 1 ms to hand out its blocks uses up the driver's time
/// slice, and the R9700 then idles for 0.26 ms (Linux 7.2). A long product
/// therefore goes out in parts. They write different tokens, so they need no
/// order between them.
pub fn wmmaTilesPerLaunch(M: u32, K: u32) u32 {
    const values: u64 = 450_000_000;
    return @intCast(@max(1, values / (@as(u64, M) * K)));
}

/// Whether the 112-token tiles of a product of `M` rows run in blocks of 256
/// rows instead of 128. Such a block takes 1.85 times as long as one of 128
/// rows, and 1.42 times with Q6_K weights (R9700). That pays unless the `wgps`
/// processors need more rounds for it: 40 blocks take 32 processors two
/// rounds, as long as 3.7 rounds with 128 rows, and the 80 blocks of 128 rows
/// need three.
pub fn wmmaWideBlocks(M: u32, tiles: u32, six_bits: bool, wgps: u32) bool {
    if (wgps == 0) return true;
    const wide: u64 = wmmaRounds(M, 256, tiles, wgps);
    const narrow: u64 = wmmaRounds(M, 128, tiles, wgps);
    return wide * @as(u64, if (six_bits) 142 else 185) < narrow * 100;
}

fn wmmaRounds(M: u32, block: u32, tiles: u32, wgps: u32) u32 {
    return ((M + block - 1) / block * tiles + wgps - 1) / wgps;
}

pub const SlotOptions = struct {
    rocm: bool,
    moe: bool,
    slots: u32,
    kv_f32: bool,
    b1_matvec: bool,
};

/// The MoE CLI batches short prompts with the warp SSM scan. Serial HTTP
/// prefill instead chose "box" where the CLI/reference chose "fridge". Merely
/// enabling slot batching still selects the block scan, so both the scheduler
/// and slot scan must use this decision. Restrict it to the F32 single-slot B=1
/// path; concurrent serving needs its existing batched-decode reduction.
pub fn useCliMoeSlotPrefill(tokens: usize, options: SlotOptions) bool {
    return options.rocm and options.moe and options.slots == 1 and
        options.kv_f32 and options.b1_matvec and tokens > 1 and tokens < batch_threshold;
}

/// A long request can allocate Q8 scratch that remains cached for later ones.
/// Its presence must not switch a fresh serial-prefilled request to different
/// decode arithmetic. Batched prefill still enables the existing Q8 fast path.
pub fn useSlotDecodeQ8(batched_prefill: bool, options: SlotOptions) bool {
    return batched_prefill or !options.rocm or options.slots != 1 or
        !options.kv_f32 or !options.b1_matvec;
}

test "short dense ROCm release prompts retain serial arithmetic" {
    const options: Options = .{ .rocm = true, .hybrid_dense = true };
    for ([_]usize{ 0, 1, 2, 18, 19, 22, 31 }) |tokens| {
        try std.testing.expect(!useBatched(tokens, options));
    }
    // Guard the boundary and the required long-context workload. Globally
    // disabling batching fixed the continuation but timed out at 4K.
    for ([_]usize{ 32, 33, 4032, 4096 }) |tokens| {
        try std.testing.expect(useBatched(tokens, options));
    }
}

test "the kernels for short prompts batch dense prompts from two tokens on" {
    var options: Options = .{ .rocm = true, .hybrid_dense = true, .short_prompts = true };
    for ([_]usize{ 2, 18, 19, 22, 31, 32, 4032 }) |tokens| try std.testing.expect(useBatched(tokens, options));
    for ([_]usize{ 0, 1 }) |tokens| try std.testing.expect(!useBatched(tokens, options));
    options.enabled = false;
    try std.testing.expect(!useBatched(19, options));
}

test "the launches for a short prompt cover every token once" {
    for (1..32) |tokens| {
        const T: u32 = @intCast(tokens);
        const plan = shortLaunches(T);
        try std.testing.expectEqual(T, plan.whole + plan.rest);
        try std.testing.expect(plan.rest <= 8 and (plan.rest == 0 or plan.whole % 16 == 0));
    }
    try std.testing.expectEqual(@as(u32, 0), shortLaunches(8).whole);
    try std.testing.expectEqual(@as(u32, 9), shortLaunches(9).whole);
    try std.testing.expectEqual(@as(u32, 16), shortLaunches(24).whole);
    try std.testing.expectEqual(@as(u32, 25), shortLaunches(25).whole);
}

test "MTP retains batched hidden rows and explicit opt-out wins" {
    const options: Options = .{ .rocm = true, .hybrid_dense = true, .mtp_prepared = true };
    for ([_]usize{ 2, 19, 31, 32, 4032 }) |tokens| {
        try std.testing.expect(useBatched(tokens, options));
        var disabled = options;
        disabled.enabled = false;
        try std.testing.expect(!useBatched(tokens, disabled));
    }
    try std.testing.expect(!useBatched(1, options));
}

test "MoE, Gemma and CUDA keep their existing prefill routing" {
    const unchanged = [_]Options{
        .{ .rocm = true, .hybrid_dense = false },
        .{ .rocm = false, .hybrid_dense = true },
        .{ .rocm = false, .hybrid_dense = false },
    };
    for (unchanged) |options| {
        try std.testing.expect(!useBatched(0, options));
        try std.testing.expect(!useBatched(1, options));
        try std.testing.expect(useBatched(2, options));
        try std.testing.expect(useBatched(31, options));
        try std.testing.expect(useBatched(32, options));
    }
}

test "short MoE slot prefill preserves CLI arithmetic at the batching boundary" {
    const options: SlotOptions = .{ .rocm = true, .moe = true, .slots = 1, .kv_f32 = true, .b1_matvec = true };
    for ([_]usize{ 2, 18, 19, 22, 31 }) |tokens| {
        try std.testing.expect(useCliMoeSlotPrefill(tokens, options));
    }
    for ([_]usize{ 0, 1, 32, 33, 4032, 4096 }) |tokens| {
        try std.testing.expect(!useCliMoeSlotPrefill(tokens, options));
    }
}

test "MoE slot exception leaves other backends, KV formats and concurrent decode alone" {
    const options: SlotOptions = .{ .rocm = true, .moe = true, .slots = 1, .kv_f32 = true, .b1_matvec = true };
    inline for (.{ "rocm", "moe", "kv_f32", "b1_matvec" }) |field| {
        var disabled = options;
        @field(disabled, field) = false;
        try std.testing.expect(!useCliMoeSlotPrefill(19, disabled));
    }
    for ([_]u32{ 0, 2, 4 }) |slots| {
        var concurrent = options;
        concurrent.slots = slots;
        try std.testing.expect(!useCliMoeSlotPrefill(19, concurrent));
    }
}

test "short long short slot reuse does not enable Q8 solely through cached scratch" {
    const options: SlotOptions = .{ .rocm = true, .moe = false, .slots = 1, .kv_f32 = true, .b1_matvec = true };
    var scratch = false;
    var batched_prefill = false;
    try std.testing.expect(!(scratch and useSlotDecodeQ8(batched_prefill, options)));
    scratch = true;
    batched_prefill = true;
    try std.testing.expect(scratch and useSlotDecodeQ8(batched_prefill, options));
    // Reset the request's mode, keeping its allocation for the next long input.
    batched_prefill = false;
    try std.testing.expect(!(scratch and useSlotDecodeQ8(batched_prefill, options)));
}

test "request-scoped Q8 routing preserves CLI, CUDA, Q8 KV and concurrent serving" {
    const options: SlotOptions = .{ .rocm = true, .moe = false, .slots = 1, .kv_f32 = true, .b1_matvec = true };
    inline for (.{ "rocm", "kv_f32", "b1_matvec" }) |field| {
        var unchanged = options;
        @field(unchanged, field) = false;
        try std.testing.expect(useSlotDecodeQ8(false, unchanged));
    }
    for ([_]u32{ 0, 2, 4 }) |slots| {
        var unchanged = options;
        unchanged.slots = slots;
        try std.testing.expect(useSlotDecodeQ8(false, unchanged));
    }
}

/// Where a WMMA GEMM tile's activation staging ends, in bytes from the start
/// of the Q8_1 scratch, for a GEMM over T tokens and K values: whole 256-word
/// rounds of the last [K/128][T] plane's 144-byte rows from token t0.
fn wmmaStagedEnd(T: u64, K: u64, tile: u64, t0: u64) u64 {
    return ((K / 128 - 1) * T + t0) * 144 + (tile * 36 + 255) / 256 * 256 * 4;
}

test "the Q8_1 scratch covers every WMMA GEMM tile's staging reads" {
    // Any tile from any first token below T, at any width: what
    // wmma_act_q8_slack bounds, whatever plan launches the tiles (the dense
    // dispatcher, the Gemma engine, MTP verifies or a caller to come).
    for ([_]u64{ 256, 4096, 17408 }) |K| {
        var T: u64 = 1;
        while (T <= 400) : (T += 1) {
            for ([_]u64{ 16, 48, 64, 80, 112 }) |tile| {
                var t0: u64 = 0;
                while (t0 < T) : (t0 += 1) try std.testing.expect(wmmaStagedEnd(T, K, tile, t0) <= native_memory_estimate.actQ8Bytes(T, K));
            }
        }
    }
    // The FFN down projections of Qwen 3.5 9B and Qwen 3.6 / 3.8 27B, whose
    // K (n_ff) is the widest, so their rows end where the rows of the scratch
    // do. Every launch of every plan stays inside the sized scratch, and the
    // launches cover every token once.
    const shapes = [_]u32{ 12288, 17408 };
    const switches = [_]WmmaTiles{ .{}, .{ .tail = false }, .{ .t80 = false }, .{ .tuned = false, .t80 = false } };
    for (shapes) |K| for (switches) |o| {
        var T: u32 = 32;
        while (T <= 4096) : (T += 1) {
            const plan = wmmaLaunches(T, o);
            const size = native_memory_estimate.actQ8Bytes(T, K);
            const main_last = plan.main.first + (plan.main.tiles - 1) * plan.main.tile;
            try std.testing.expect(wmmaStagedEnd(T, K, plan.main.tile, main_last) <= size);
            if (plan.tail) |tail| try std.testing.expect(wmmaStagedEnd(T, K, tail.tile, tail.first) <= size);
            const main_end = plan.main.first + plan.main.tiles * plan.main.tile;
            if (plan.tail) |tail| try std.testing.expectEqual(tail.first, main_end) else try std.testing.expect(main_end >= T);
        }
    };
    // The prompt lengths whose first prefill aborted with a GPU memory fault
    // when the scratch held exactly T rows: the last tile's read crossed the
    // allocator's 2 MiB granule after it at exactly these lengths (at most
    // 4,720 bytes past the rows with the default tiles).
    const faulted = [_][]const u32{ &.{ 455, 1972, 3034, 3489 }, &.{ 1285, 2570 } };
    for (shapes, faulted) |K, want| {
        var crossed: [8]u32 = undefined;
        var n: usize = 0;
        var T: u32 = 32;
        while (T <= 4096) : (T += 1) {
            const plan = wmmaLaunches(T, .{});
            const last = plan.tail orelse WmmaLaunch{ .tile = plan.main.tile, .tiles = 1, .first = plan.main.first + (plan.main.tiles - 1) * plan.main.tile };
            const rows: u64 = @as(u64, K / 128) * T * 144;
            const granule: u64 = 2 * 1024 * 1024;
            const end = wmmaStagedEnd(T, K, last.tile, last.first);
            if (end > (rows + granule - 1) / granule * granule) {
                try std.testing.expect(n < crossed.len);
                crossed[n] = T;
                n += 1;
            }
            try std.testing.expect(end <= rows + 4720);
        }
        try std.testing.expectEqualSlices(u32, want, crossed[0..n]);
    }
}

test "long 256-row WMMA GEMMs go out in parts, short ones whole" {
    // The projections of Qwen 3.8 27B in a chunk of 36 tiles, and of the 9B.
    try std.testing.expectEqual(@as(u32, 5), wmmaTilesPerLaunch(17408, 5120));
    try std.testing.expectEqual(@as(u32, 14), wmmaTilesPerLaunch(6144, 5120));
    try std.testing.expect(wmmaTilesPerLaunch(1024, 5120) >= 36);
    try std.testing.expectEqual(@as(u32, 8), wmmaTilesPerLaunch(12288, 4096));
    try std.testing.expectEqual(@as(u32, 1), wmmaTilesPerLaunch(1 << 18, 1 << 13));
}

test "few blocks of a WMMA GEMM keep 128 rows where 256 cost another round" {
    // Measured on the R9700 (32 processors) as one launch of whole tiles, us
    // with 128 and with 256 rows: 27B ffn_down (5120 x 17408) at 224 tokens
    // 530 / 660 and at 300 708 / 660, its Q6_K form at 224 874 / 765; 27B
    // attn_q (6144 x 5120) at 241 261 / 290 and at 349 316 / 295; 9B
    // ssm_out-sized (4096 x 4096) at 112 63 / 89 and at 508 215 / 235.
    try std.testing.expect(!wmmaWideBlocks(5120, 2, false, 32));
    try std.testing.expect(wmmaWideBlocks(5120, 3, false, 32));
    try std.testing.expect(wmmaWideBlocks(5120, 2, true, 32));
    try std.testing.expect(!wmmaWideBlocks(6144, 3, false, 32));
    try std.testing.expect(wmmaWideBlocks(6144, 4, false, 32));
    try std.testing.expect(!wmmaWideBlocks(4096, 1, false, 32));
    try std.testing.expect(!wmmaWideBlocks(4096, 5, false, 32));
    // Long prompts always take 256 rows, and so does a device that does not
    // say how many processors it has.
    for ([_]u32{ 1024, 4096, 5120, 6144, 10240, 12288, 17408 }) |M| {
        var tiles: u32 = 56;
        while (tiles <= 74) : (tiles += 1) try std.testing.expect(wmmaWideBlocks(M, tiles, false, 32));
        try std.testing.expect(wmmaWideBlocks(M, 1, false, 0));
    }
}

test "WMMA GEMM launch plan matches the tile switches" {
    try std.testing.expectEqual(@as(u32, 48), wmmaLaunches(47, .{}).main.tile);
    try std.testing.expectEqual(@as(u32, 112), wmmaLaunches(47, .{ .tuned = false, .t80 = false }).main.tile);
    try std.testing.expectEqual(@as(u32, 80), wmmaLaunches(47, .{ .tuned = false }).main.tile);
    try std.testing.expectEqual(@as(u32, 80), wmmaLaunches(79, .{}).main.tile);
    const p4096 = wmmaLaunches(4096, .{});
    try std.testing.expectEqual(@as(u32, 36), p4096.main.tiles);
    try std.testing.expectEqual(WmmaLaunch{ .tile = 64, .tiles = 1, .first = 4032 }, p4096.tail.?);
    try std.testing.expectEqual(WmmaLaunch{ .tile = 80, .tiles = 1, .first = 3920 }, wmmaLaunches(4000, .{}).tail.?);
    // A remainder past 80 tokens (100 here) stays in the 112-token launch.
    try std.testing.expectEqual(@as(?WmmaLaunch, null), wmmaLaunches(4020, .{}).tail);
    try std.testing.expectEqual(WmmaLaunch{ .tile = 112, .tiles = 36, .first = 0 }, wmmaLaunches(4020, .{}).main);
    try std.testing.expectEqual(@as(?WmmaLaunch, null), wmmaLaunches(4096, .{ .tail = false }).tail);
    try std.testing.expectEqual(@as(?WmmaLaunch, null), wmmaLaunches(3430, .{ .t80 = false }).tail);
}
