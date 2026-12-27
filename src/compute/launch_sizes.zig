//! Host-side launch sizes shared by accelerator paths.
//!
//! Computes bounded shared-memory byte counts before kernel dispatch, and the
//! split decode attention sizes a speculative verify's rows share with decode.
//! Explicit integer widths keep range inference from narrowing intermediate
//! arithmetic.
//! @section Inference Runtime
const std = @import("std");

/// Must match the bounded gate/beta tile in ssm_delta_net_warp_impl.
/// Widen @min's range-narrowed result before multiplying: its inferred integer
/// type cannot hold the byte count, even when the destination is a u32.
pub fn ssmWarpSharedBytes(tokens: u32) u32 {
    const tile_tokens: u32 = @min(tokens, 4096);
    return tile_tokens * (2 * @sizeOf(f32));
}

test "SSM shared memory remains valid across tile and hardware boundaries" {
    const cases = [_][2]u32{
        .{ 0, 0 },         .{ 1, 8 },                        .{ 127, 1016 },   .{ 4095, 32760 },
        .{ 4096, 32768 },  .{ 4097, 32768 },                 .{ 8192, 32768 }, .{ 8193, 32768 },
        .{ 32768, 32768 }, .{ std.math.maxInt(u32), 32768 },
    };
    for (cases) |case| try std.testing.expectEqual(case[1], ssmWarpSharedBytes(case[0]));
}

/// Most key splits of one head in split decode attention (attention_split_combine takes 256).
pub const attn_max_splits: u32 = 256;
/// Split decode attention runs from this many keys (or whenever QSA selects).
pub const attn_split_min_keys: u32 = 256;
/// Keys per split block: a block's V pass walks its keys serially, so many
/// short blocks beat a few long ones (Qwen4 at 3600 keys: 22.7 us per layer,
/// against 112 us for the one-block-per-head kernel).
pub const attn_split_block_keys: u32 = 16;

/// Key splits decode attention uses at `keys` keys.
pub fn attnSplits(keys: u32) u32 {
    return @min(attn_max_splits, (keys + attn_split_block_keys - 1) / attn_split_block_keys);
}

/// Whether a row that reads up to `max_keys` keys from a list, and at most `missing` fewer,
/// gets the same words when it is split by the keys it has as when it is split like decode,
/// attnSplits(max_keys) ways whatever it has. The combine adds the splits' values in whole
/// groups of four, and those past the last group to the first of its four sums, so it is
/// enough that only the last split may be empty and that no group ends with it.
pub fn listSplitsByKeys(max_keys: u32, missing: u32) bool {
    const splits = attnSplits(max_keys);
    if (splits < 5 or splits % 4 == 0 or max_keys > attn_max_splits * attn_split_block_keys) return false;
    return max_keys - missing >= (splits - 1) * attn_split_block_keys;
}

test "Qwen4's key lists may be split by the keys they have" {
    // kpool 4, n_top 512: 2,048 to 2,051 keys in 129 splits, the last of 0 to 3.
    try std.testing.expect(listSplitsByKeys(2051, 3));
    // A selection of 16 blocks, as the tests of the indexer use: 64 to 67 keys, 5 splits.
    try std.testing.expect(listSplitsByKeys(67, 3));
    // The fourth split of a group may not be the empty one.
    try std.testing.expect(!listSplitsByKeys(51, 3));
    try std.testing.expect(!listSplitsByKeys(128 * 16, 3));
    // Nor may two be empty, or a split hold more than 16 keys.
    try std.testing.expect(!listSplitsByKeys(2051, 4));
    try std.testing.expect(!listSplitsByKeys(4100, 3));
}

/// Qwen4 QSA selection, for a verify plan: the first position whose token
/// selects key blocks, and the most keys a selecting token attends to.
pub const VerifySparse = struct { first: u32, max_keys: u32 };

/// How a speculative verify's rows take decode's attention kernels when split
/// attention is available. Row t, at position base + t, holds base + t + 1
/// keys: rows [0, naive) take naive_attention (fewer than
/// attn_split_min_keys keys), rows [naive, dense) split attention over every
/// key, and rows [dense, T) split attention over their QSA key lists. Every
/// split launch shares `stride` as the partials' row stride.
pub const VerifyRowPlan = struct { naive: u32, dense: u32, stride: u32 };

/// The kernels decode would run for each row of a verify of `T` rows at
/// `base`; null when a dense row would need more splits than the shared
/// stride, so the rows must keep the batched kernels. A selecting row's list
/// launch must split like decode's, attnSplits(max_keys) ways, so that sets
/// the stride; a dense row holds at most `first` keys, which for Qwen4's QSA
/// equals max_keys.
pub fn verifyRowPlan(base: u32, T: u32, sparse: ?VerifySparse) ?VerifyRowPlan {
    const dense: u32 = if (sparse) |s| @min(T, s.first -| base) else T;
    const naive: u32 = @min(dense, (attn_split_min_keys - 1) -| base);
    const stride: u32 = if (sparse) |s| attnSplits(s.max_keys) else attnSplits(base + T);
    // Past `first` no row is dense: base's own split count says nothing.
    if (dense > naive and attnSplits(base + dense) > stride) return null;
    return .{ .naive = naive, .dense = dense, .stride = stride };
}

/// Whether Qwen4's indexer may launch early for the rows of a batch
/// (State.qsaDispatchEarly). It writes the rows' key lists and no mask, so the
/// attention after it must read the lists: decode's split attention on a short
/// verify's rows (`rows_attend`) does. The tokens that run again after a wrong
/// long draft (q4MtpReplay) take the batched attention, which reads the mask.
/// A pass that only stores keys (`kv_only`) reads neither.
pub fn indexesEarly(kv_only: bool, rows_attend: bool, split: bool) bool {
    return kv_only or (rows_attend and split);
}

test "the early indexer serves only rows that read key lists" {
    try std.testing.expect(indexesEarly(false, true, true)); // a short verify
    try std.testing.expect(!indexesEarly(false, false, true)); // tokens that run again
    try std.testing.expect(!indexesEarly(false, true, false)); // ZINC_ATTN_SPLIT=0
    try std.testing.expect(indexesEarly(true, false, true)); // the MTP block's catch-up
}

test "split decode attention splits as decode does" {
    try std.testing.expectEqual(@as(u32, 1), attnSplits(1));
    try std.testing.expectEqual(@as(u32, 16), attnSplits(256));
    try std.testing.expectEqual(@as(u32, 129), attnSplits(2051));
    try std.testing.expectEqual(@as(u32, 256), attnSplits(4096));
    try std.testing.expectEqual(@as(u32, 256), attnSplits(120170));
}

test "verify rows take decode's kernels on either side of 256 keys" {
    const Plan = VerifyRowPlan;
    // Below 256 keys every row is naive.
    try std.testing.expectEqual(Plan{ .naive = 4, .dense = 4, .stride = 1 }, verifyRowPlan(8, 4, null).?);
    // Rows at 249..255 keys stay naive, the row at 256 splits.
    try std.testing.expectEqual(Plan{ .naive = 7, .dense = 8, .stride = 16 }, verifyRowPlan(248, 8, null).?);
    // Every row past 256 keys splits, the stride being the last row's count.
    try std.testing.expectEqual(Plan{ .naive = 0, .dense = 8, .stride = 32 }, verifyRowPlan(504, 8, null).?);
    try std.testing.expectEqual(Plan{ .naive = 0, .dense = 8, .stride = 256 }, verifyRowPlan(34168, 8, null).?);
}

test "verify rows past Qwen4's first selecting position read their QSA lists" {
    const Plan = VerifyRowPlan;
    // kpool 4, n_top 512: the token at 2051 is the first to select, from at
    // most 2051 keys.
    const qsa = VerifySparse{ .first = 2051, .max_keys = 2051 };
    // Every row before 2051 attends to every key.
    try std.testing.expectEqual(Plan{ .naive = 0, .dense = 8, .stride = 129 }, verifyRowPlan(2040, 8, qsa).?);
    // Rows at 2048..2050 attend to every key, those from 2051 select.
    try std.testing.expectEqual(Plan{ .naive = 0, .dense = 3, .stride = 129 }, verifyRowPlan(2048, 8, qsa).?);
    // Long contexts: every row selects, whatever base's own split count.
    for ([_]u32{ 2051, 4096, 34168, 120170 }) |base| {
        try std.testing.expectEqual(Plan{ .naive = 0, .dense = 0, .stride = 129 }, verifyRowPlan(base, 8, qsa).?);
        try std.testing.expectEqual(Plan{ .naive = 0, .dense = 0, .stride = 129 }, verifyRowPlan(base, 2, qsa).?);
    }
}

test "a verify whose dense rows outgrow the list stride keeps the batched kernels" {
    // Not Qwen4's shape: dense rows past max_keys would split wider than the
    // list rows' stride.
    try std.testing.expectEqual(@as(?VerifyRowPlan, null), verifyRowPlan(4990, 8, .{ .first = 5000, .max_keys = 2051 }));
}
