//! GGUF metadata and CPU helpers for Qwen4 (`general.architecture = "qwen4exp"`).
//! @section Model Format & Loading
//!
//! Qwen4 keeps the Qwen 3.5/3.6 hybrid decoder (Gated DeltaNet layers with a
//! full-attention layer every fourth block, 256-expert MoE with a shared
//! expert) and adds three things this module describes:
//!
//! - Hyper-connections: `hc` parallel residual streams replace the pre-norms.
//! - PLE: one layer adds an n-gram hash embedding gathered from a large table
//!   that stays in host memory; the hash runs on the CPU.
//! - QSA: full-attention layers select key blocks with a small indexer once the
//!   context exceeds the indexer budget.
const std = @import("std");
const gguf = @import("gguf.zig");

pub const architecture = "qwen4exp";
pub const max_ple_heads = 32;
pub const max_ngram = 8;
/// IQ4_NL stores 32 values per 18-byte block: an f16 scale and 16 nibble pairs.
pub const iq4_nl_block_values = 32;
pub const iq4_nl_block_bytes = 18;
const iq4_nl_values = [16]i8{ -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

pub const Layout = struct {
    /// Residual streams per token (`hyper_connection.count`).
    hc: u32,
    /// Width of the low-rank hyper-connection mixer (`hyper_connection.low_rank`).
    hc_rank: u32,
    /// Decoder layer that adds the PLE embedding before its token mixer.
    ple_layer: ?u32,
    ngram: u32,
    heads_per_ngram: u32,
    /// Table rows gathered per token: `(ngram - 1) * heads_per_ngram`.
    ple_heads: u32,
    /// Values per table row (`embedding_length_per_layer_input`).
    ple_dim: u32,
    ple_conv: u32,
    eos: u32,
    image_token: u32,
    multipliers: [max_ngram]u64,
    head_offsets: [max_ple_heads]u32,
    head_vocab: [max_ple_heads]u32,
    indexer_heads: u32,
    indexer_dim: u32,
    /// Tokens each QSA query may attend to before block selection starts.
    indexer_top_k: u32,
    /// Keys per pooled indexer block; zero when every attention layer is dense.
    compress_ratio: u32,

    /// Read and validate the Qwen4-specific metadata.
    /// @param file Parsed GGUF whose architecture is `qwen4exp`.
    /// @returns The layout, or `error.InvalidQwen4Metadata` when a required key is absent or out of range.
    pub fn read(file: *const gguf.GGUFFile) !Layout {
        var layout: Layout = .{
            .hc = try integer(file, "hyper_connection.count"),
            .hc_rank = try integer(file, "hyper_connection.low_rank"),
            .ple_layer = null,
            .ngram = 0,
            .heads_per_ngram = 0,
            .ple_heads = 0,
            .ple_dim = 0,
            .ple_conv = 0,
            .eos = 0,
            .image_token = 0,
            .multipliers = @splat(0),
            .head_offsets = @splat(0),
            .head_vocab = @splat(0),
            .indexer_heads = try integer(file, "attention.indexer.head_count"),
            .indexer_dim = try integer(file, "attention.indexer.key_length"),
            .indexer_top_k = try integer(file, "attention.indexer.top_k"),
            .compress_ratio = 0,
        };
        if (layout.hc <= 1 or layout.hc_rank == 0) return error.InvalidQwen4Metadata;

        if (file.metadata.get(architecture ++ ".attention.compress_ratios")) |ratios| {
            if (ratios != .array) return error.InvalidQwen4Metadata;
            for (ratios.array) |item| {
                const r = item.asU32() orelse return error.InvalidQwen4Metadata;
                if (r == 0) continue;
                if (layout.compress_ratio != 0 and r != layout.compress_ratio) return error.InvalidQwen4Metadata;
                layout.compress_ratio = r;
            }
        }
        if (layout.compress_ratio == 1 or (layout.compress_ratio > 0 and layout.indexer_top_k % layout.compress_ratio != 0))
            return error.InvalidQwen4Metadata;

        const ple_layers = file.metadata.get(architecture ++ ".ple.layers") orelse return layout;
        if (ple_layers != .array) return error.InvalidQwen4Metadata;
        if (ple_layers.array.len == 0) return layout;
        if (ple_layers.array.len != 1) return error.InvalidQwen4Metadata;
        layout.ple_layer = ple_layers.array[0].asU32() orelse return error.InvalidQwen4Metadata;
        layout.ngram = try integer(file, "ple.ngram_size");
        layout.heads_per_ngram = try integer(file, "ple.heads_per_ngram");
        layout.ple_conv = try integer(file, "ple.conv_kernel");
        layout.eos = try integer(file, "ple.eos_token_id");
        layout.image_token = integerOr(file, "ple.image_token_id", 0);
        layout.ple_dim = try integer(file, "embedding_length_per_layer_input");
        if (layout.ngram < 2 or layout.ngram > max_ngram or layout.ple_conv == 0 or layout.ple_dim == 0)
            return error.InvalidQwen4Metadata;
        layout.ple_heads = (layout.ngram - 1) * layout.heads_per_ngram;
        if (layout.ple_heads == 0 or layout.ple_heads > max_ple_heads) return error.InvalidQwen4Metadata;

        const mult = try array(file, "ple.layer_multipliers", layout.ngram);
        for (0..layout.ngram) |i| layout.multipliers[i] = mult[i].asU64() orelse return error.InvalidQwen4Metadata;
        const offsets = try array(file, "ple.head_offsets", layout.ple_heads);
        const vocab = try array(file, "ple.head_vocab_sizes", layout.ple_heads);
        for (0..layout.ple_heads) |h| {
            const off = offsets[h].asU64() orelse return error.InvalidQwen4Metadata;
            const n = vocab[h].asU64() orelse return error.InvalidQwen4Metadata;
            if (n == 0 or off + n > std.math.maxInt(i32)) return error.InvalidQwen4Metadata;
            layout.head_offsets[h] = @intCast(off);
            layout.head_vocab[h] = @intCast(n);
        }
        return layout;
    }

    /// Keys per pooled indexer block of layer `L`; zero when it attends densely.
    pub fn compressRatio(file: *const gguf.GGUFFile, L: u32) u32 {
        const ratios = file.metadata.get(architecture ++ ".attention.compress_ratios") orelse return 0;
        if (ratios != .array or L >= ratios.array.len) return 0;
        return ratios.array[L].asU32() orelse 0;
    }

    /// Rows a table must hold for every head range to be addressable.
    pub fn pleRowsRequired(self: *const Layout) u64 {
        var rows: u64 = 0;
        for (0..self.ple_heads) |h| rows = @max(rows, @as(u64, self.head_offsets[h]) + self.head_vocab[h]);
        return rows;
    }

    /// Compute the PLE table rows for one token.
    /// The window is the token followed by its predecessors, newest first. A
    /// missing predecessor or an EOS reads as EOS, and an EOS also replaces every
    /// older predecessor; the token's own EOS does not cut its context.
    /// @param token Token at the current position.
    /// @param previous Preceding tokens of the same sequence, oldest first; may be shorter than `ngram - 1`.
    /// @param rows Output of `ple_heads` table row indices.
    pub fn pleRows(self: *const Layout, token: u32, previous: []const u32, rows: []u32) void {
        var window: [max_ngram]u64 = undefined;
        window[0] = token;
        var cut = false;
        for (1..self.ngram) |s| {
            const t: ?u32 = if (cut or s > previous.len) null else previous[previous.len - s];
            cut = cut or t == null or t.? == self.eos;
            window[s] = if (cut) self.eos else t.?;
        }
        for (2..self.ngram + 1) |n| {
            var mixed: u64 = window[0] *% self.multipliers[0];
            for (1..n) |j| mixed ^= window[j] *% self.multipliers[j];
            const base = (n - 2) * self.heads_per_ngram;
            for (0..self.heads_per_ngram) |g| {
                const h = base + g;
                rows[h] = @intCast(mixed % self.head_vocab[h] + self.head_offsets[h]);
            }
        }
    }
};

/// Decode one IQ4_NL row into f32 values.
/// @param raw Bytes of the whole table, rows packed back to back.
/// @param row Row index.
/// @param cols Values per row; a multiple of 32.
/// @param out Destination of `cols` values.
pub fn dequantIq4NlRow(raw: []const u8, row: u64, cols: u32, out: []f32) void {
    const blocks = cols / iq4_nl_block_values;
    const base: usize = @intCast(row * blocks * iq4_nl_block_bytes);
    for (0..blocks) |b| {
        const blk = raw[base + b * iq4_nl_block_bytes ..][0..iq4_nl_block_bytes];
        const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, blk[0..2], .little))));
        const y = out[b * iq4_nl_block_values ..][0..iq4_nl_block_values];
        for (0..16) |j| {
            const q = blk[2 + j];
            y[j] = d * @as(f32, @floatFromInt(iq4_nl_values[q & 0x0f]));
            y[j + 16] = d * @as(f32, @floatFromInt(iq4_nl_values[q >> 4]));
        }
    }
}

fn integer(file: *const gguf.GGUFFile, comptime suffix: []const u8) !u32 {
    const value = file.metadata.get(architecture ++ "." ++ suffix) orelse return error.InvalidQwen4Metadata;
    return value.asU32() orelse error.InvalidQwen4Metadata;
}

fn integerOr(file: *const gguf.GGUFFile, comptime suffix: []const u8, fallback: u32) u32 {
    const value = file.metadata.get(architecture ++ "." ++ suffix) orelse return fallback;
    return value.asU32() orelse fallback;
}

fn array(file: *const gguf.GGUFFile, comptime suffix: []const u8, min_len: usize) ![]gguf.MetadataValue {
    const value = file.metadata.get(architecture ++ "." ++ suffix) orelse return error.InvalidQwen4Metadata;
    if (value != .array or value.array.len < min_len) return error.InvalidQwen4Metadata;
    return value.array;
}

fn testLayout() Layout {
    var layout: Layout = .{
        .hc = 4,
        .hc_rank = 256,
        .ple_layer = 1,
        .ngram = 3,
        .heads_per_ngram = 8,
        .ple_heads = 16,
        .ple_dim = 128,
        .ple_conv = 4,
        .eos = 248044,
        .image_token = 248056,
        .multipliers = @splat(0),
        .head_offsets = @splat(0),
        .head_vocab = @splat(0),
        .indexer_heads = 4,
        .indexer_dim = 128,
        .indexer_top_k = 2048,
        .compress_ratio = 4,
    };
    layout.multipliers[0..3].* = .{ 23703573157769, 20109073645365, 8052911324071 };
    const offsets = [16]u32{ 0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747 };
    const vocab = [16]u32{ 10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339 };
    layout.head_offsets[0..16].* = offsets;
    layout.head_vocab[0..16].* = vocab;
    return layout;
}

test "Qwen4 PLE rows follow the reference n-gram hash" {
    const layout = testLayout();
    var rows: [16]u32 = undefined;
    // Computed by a Python port of llm_graph_input_qwen4exp_ple::set_input
    // (the reference implementation's src/models/qwen4exp.cpp) with the Qwen4-35B-A3B GGUF constants.
    layout.pleRows(9707, &.{ 151644, 872 }, &rows);
    const expected = [16]u32{
        5195486,  18112008, 25723113,  30598090,  46901776,  55468242,  67249079,  76351767,
        89346403, 99783113, 107314724, 111899311, 126292081, 131875212, 147098299, 158231458,
    };
    try std.testing.expectEqualSlices(u32, &expected, &rows);
}

test "Qwen4 PLE window reads missing and EOS predecessors as EOS" {
    const layout = testLayout();
    var fresh: [16]u32 = undefined;
    var explicit: [16]u32 = undefined;
    var cut: [16]u32 = undefined;
    layout.pleRows(42, &.{}, &fresh);
    layout.pleRows(42, &.{ layout.eos, layout.eos }, &explicit);
    try std.testing.expectEqualSlices(u32, &explicit, &fresh);
    // An EOS one step back hides the older predecessor.
    layout.pleRows(42, &.{ 77, layout.eos }, &cut);
    try std.testing.expectEqualSlices(u32, &explicit, &cut);
    // The token's own EOS does not reset its window.
    var own_eos: [16]u32 = undefined;
    var own_eos_fresh: [16]u32 = undefined;
    layout.pleRows(layout.eos, &.{ 5, 6 }, &own_eos);
    layout.pleRows(layout.eos, &.{}, &own_eos_fresh);
    try std.testing.expect(!std.mem.eql(u32, &own_eos, &own_eos_fresh));
}

test "IQ4_NL rows decode both nibbles with the block scale" {
    var block: [2 * iq4_nl_block_bytes]u8 = @splat(0);
    std.mem.writeInt(u16, block[iq4_nl_block_bytes..][0..2], @bitCast(@as(f16, 0.5)), .little);
    for (0..16) |j| block[iq4_nl_block_bytes + 2 + j] = @intCast((15 - j) << 4 | j);
    var out: [32]f32 = undefined;
    dequantIq4NlRow(&block, 1, 32, &out);
    try std.testing.expectEqual(@as(f32, -63.5), out[0]);
    try std.testing.expectEqual(@as(f32, 56.5), out[15]);
    try std.testing.expectEqual(@as(f32, 56.5), out[16]);
    try std.testing.expectEqual(@as(f32, -63.5), out[31]);
}
