//! Storage accounting for the ROCm Qwen KV cache.
//!
//! Computes checked allocation sizes for F32 rows and independently scaled
//! 32-value Q8 blocks. Cache storage is independent of GGUF weight quantization.
//! @section Inference Runtime
const std = @import("std");
const Architecture = @import("../model/config.zig").Architecture;

pub const Format = enum {
    f32,
    q8,

    /// Parse an explicit cache format, defaulting to F32 when unset.
    pub fn parse(raw: ?[]const u8) !Format {
        const value = raw orelse return .f32;
        return std.meta.stringToEnum(Format, value) orelse error.InvalidKvCacheFormat;
    }

    /// The format a run uses: `raw` (ZINC_KV_CACHE) when set; otherwise Q8
    /// for a context past `f32_max_context` when `auto_q8` (the backend is
    /// ROCm and `rocmQ8Architecture` holds for the model), else F32.
    pub fn resolve(raw: ?[]const u8, auto_q8: bool, max_ctx: u32) !Format {
        if (raw != null) return parse(raw);
        return if (auto_q8 and max_ctx > f32_max_context) .q8 else .f32;
    }

    /// Checked bytes per token's K or V row, including Q8 scales.
    pub fn rowBytes(self: Format, dimensions: u32) !usize {
        if (dimensions == 0) return error.InvalidKvDimensions;
        return switch (self) {
            .f32 => std.math.mul(usize, dimensions, @sizeOf(f32)),
            // One f32 scale and 32 signed bytes per independently scaled block.
            .q8 => if (dimensions % 32 == 0) std.math.mul(usize, dimensions / 32, 36) else error.InvalidKvDimensions,
        };
    }

    /// Checked size or row offset; zero tokens produces offset zero.
    pub fn bytes(self: Format, tokens: usize, dimensions: u32) !usize {
        return std.math.mul(usize, tokens, try self.rowBytes(dimensions));
    }
};

/// The largest context that keeps the F32 cache by default on ROCm. Past it, a
/// model whose forward reads the Q8 cache (`rocmQ8Architecture`) takes Q8.
/// Qwen4 has 11 attention layers (10 plus the MTP block): F32 K and V take
/// 5.5 GiB at 131,072 tokens and 11 GiB at 262,144, which does not fit beside
/// the weights on a 32 GB card, where Q8 takes 3.1 GiB. Qwen 3.6 and 3.8 27B
/// have 16 (17 with 3.8's MTP block): 34 GiB in F32 at 262,144 against
/// 9.6 GiB in Q8. F32 decodes about 2% faster, so contexts up to this one keep
/// it, and their cache is the same as before Q8 became automatic.
pub const f32_max_context: u32 = 131072;

/// Architectures whose ROCm forward reads the Q8 cache, and so take it past
/// `f32_max_context` unless ZINC_KV_CACHE names a format: the Qwen 3.5, 3.6
/// and 3.8 hybrids (`qwen35`, and `qwen2_moe` for their MoE variants), Qwen4,
/// and Gemma 4, whose global layers take it (its sliding layers keep a
/// window of F32 rows). Qwen4's request slots take it at any context
/// (main.zig nativeServePlan); the others' Q8 cache serves one slot. Muse
/// Glimmer keeps F32, except for a long context on a 16 GB card
/// (native_memory_estimate.readsQ8).
pub fn rocmQ8Architecture(arch: Architecture) bool {
    return arch == .qwen35 or arch == .qwen2_moe or arch == .qwen4 or arch == .gemma;
}

/// Whether `arch` is a Qwen 3.5, 3.6 or 3.8 hybrid.
pub fn isHybrid(arch: Architecture) bool {
    return arch == .qwen35 or arch == .qwen2_moe;
}

/// Whether a Qwen 3.5-3.8 hybrid's Q8 cache takes the kernels of its long
/// default context (ForwardCuda.long_q8): on ROCm (`rocm`) at any length, so
/// that a prompt reads and decodes alike whatever `-c` says; elsewhere past
/// `f32_max_context`, where the cache is always an asked-for one. Qwen4 and
/// Gemma 4 have their own long-context paths.
pub fn hybridLongQ8(format: Format, arch: Architecture, max_ctx: u32, rocm: bool) bool {
    return format == .q8 and isHybrid(arch) and (rocm or max_ctx > f32_max_context);
}

test "a hybrid's Q8 cache takes the long-context kernels at any length on ROCm" {
    for ([_]Architecture{ .qwen35, .qwen2_moe }) |arch| {
        try std.testing.expect(hybridLongQ8(.q8, arch, 262144, true));
        try std.testing.expect(hybridLongQ8(.q8, arch, 2048, true));
        // Elsewhere an asked-for Q8 cache at or below the F32 limit keeps the short-context kernels.
        try std.testing.expect(hybridLongQ8(.q8, arch, f32_max_context + 1, false));
        try std.testing.expect(!hybridLongQ8(.q8, arch, f32_max_context, false));
        try std.testing.expect(!hybridLongQ8(.f32, arch, 262144, true));
    }
    try std.testing.expect(!hybridLongQ8(.q8, .qwen4, 262144, true));
    try std.testing.expect(!hybridLongQ8(.q8, .gemma, 262144, true));
}

/// Q8 cache positions Qwen4's request slots have in device memory together
/// when `--parallel` asks for 2 to 8 of them. On ROCm each slot may use any of
/// them (compute/slot_pool.zig). On other backends, and beside the expert
/// cache of a 16 GB card, each gets this over N, rounded down to 4,096:
/// 131,072 tokens for 2, 65,536 for 4, 32,768 for 8. The default single slot
/// holds more (1,048,576, the K/V past 262,144 in system memory): its raw
/// indexer keys take one 65,536-row ring (qwen4_cuda raw_ring_max), the
/// slots' one each.
pub const qwen4_q8_slot_budget: u32 = 262144;

/// The least context of each request slot without `-c` where they share that
/// memory. Each gets the model's default, lowered to this where system memory
/// is short (main.zig fitLoadedQwen4Slots). What a context costs before a
/// conversation is that long is its share of the index's scratch: 24 MiB for
/// 262,144 positions, whatever the number of slots.
pub const qwen4_shared_slot_context: u32 = 262144;

/// F32 cache positions Qwen4's request slots share with ZINC_KV_CACHE=f32:
/// 49,152 tokens for 2 slots, 24,576 for 4, 12,288 for 8. On the R9700, 2, 4
/// and 8 slots at those contexts hold 26.5 to 26.8 GiB, against 26.4 GiB for
/// the default single 262,144-token slot with the Q8 cache.
pub const qwen4_f32_slot_budget: u32 = 98304;

/// Most request slots Qwen4 serves (ForwardCuda.allocQ4Slots).
pub const qwen4_max_slots: u32 = 8;

test "KV accounting includes scales at full native context" {
    try std.testing.expectEqual(@as(usize, 4 * 1024 * 1024 * 1024), 32 * try Format.f32.bytes(32768, 1024));
    try std.testing.expectEqual(@as(usize, 32 * 1024 * 1024 * 1024), 32 * try Format.f32.bytes(262144, 1024));
    try std.testing.expectEqual(@as(usize, 9 * 1024 * 1024 * 1024), 32 * try Format.q8.bytes(262144, 1024));
}

test "ROCm Qwen models default to the Q8 cache only past 131,072 tokens" {
    try std.testing.expectEqual(Format.q8, try Format.resolve(null, true, 262144));
    try std.testing.expectEqual(Format.q8, try Format.resolve(null, true, 131072 + 4096));
    try std.testing.expectEqual(Format.f32, try Format.resolve(null, true, 131072));
    try std.testing.expectEqual(Format.f32, try Format.resolve(null, true, 4096));
    try std.testing.expectEqual(Format.f32, try Format.resolve(null, false, 262144));
    for ([_]Architecture{ .qwen35, .qwen2_moe, .qwen4, .gemma }) |arch| try std.testing.expect(rocmQ8Architecture(arch));
    for ([_]Architecture{ .muse_glimmer, .inkling2_loop, .qwen2, .unknown }) |arch| try std.testing.expect(!rocmQ8Architecture(arch));
    // An explicit ZINC_KV_CACHE wins in both directions.
    try std.testing.expectEqual(Format.f32, try Format.resolve("f32", true, 262144));
    try std.testing.expectEqual(Format.q8, try Format.resolve("q8", true, 65536));
    try std.testing.expectError(error.InvalidKvCacheFormat, Format.resolve("q4", true, 262144));
}

test "KV format rejects unsupported names, misalignment and overflow" {
    try std.testing.expectEqual(Format.f32, try Format.parse(null));
    try std.testing.expectEqual(Format.q8, try Format.parse("q8"));
    try std.testing.expectError(error.InvalidKvCacheFormat, Format.parse("q4"));
    try std.testing.expectError(error.InvalidKvDimensions, Format.q8.rowBytes(513));
    try std.testing.expectError(error.InvalidKvDimensions, Format.f32.rowBytes(0));
    try std.testing.expectError(error.Overflow, Format.q8.bytes(std.math.maxInt(usize), 1024));
}
