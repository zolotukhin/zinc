//! Storage accounting for the opt-in ROCm Qwen KV cache.
//!
//! Computes checked allocation sizes for F32 rows and independently scaled
//! 32-value Q8 blocks. Cache storage is independent of GGUF weight quantization.
//! @section Inference Runtime
const std = @import("std");

pub const Format = enum {
    f32,
    q8,

    /// Parse an explicit cache format, defaulting to F32 when unset.
    pub fn parse(raw: ?[]const u8) !Format {
        const value = raw orelse return .f32;
        return std.meta.stringToEnum(Format, value) orelse error.InvalidKvCacheFormat;
    }

    /// The format a run uses: `raw` (ZINC_KV_CACHE) when set; otherwise Q8
    /// for a ROCm Qwen4 context past `qwen4_f32_max_context`, else F32.
    /// `qwen4_rocm`: the model is Qwen4 and the backend is ROCm.
    pub fn resolve(raw: ?[]const u8, qwen4_rocm: bool, max_ctx: u32) !Format {
        if (raw != null) return parse(raw);
        return if (qwen4_rocm and max_ctx > qwen4_f32_max_context) .q8 else .f32;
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

/// The largest Qwen4 context that keeps the F32 cache by default. Qwen4 has 11
/// attention layers (10 plus the MTP block): F32 K and V take 5.5 GiB at
/// 131,072 tokens and 11 GiB at 262,144, which does not fit beside the weights
/// on a 32 GB card, where Q8 takes 3.1 GiB. F32 decodes about 2% faster, so
/// contexts that fit it keep it.
pub const qwen4_f32_max_context: u32 = 131072;

/// Q8 cache positions Qwen4's request slots share when `--parallel` asks for
/// 2 to 8 of them, as they do by default: each slot gets this over N,
/// rounded down to 4,096 (131,072 tokens for 2, 65,536 for 4, 32,768 for 8).
/// It is the default single slot's context, so the slots' K and V take what
/// that slot's do.
pub const qwen4_q8_slot_budget: u32 = 262144;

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

test "ROCm Qwen4 defaults to the Q8 cache only past 131,072 tokens" {
    try std.testing.expectEqual(Format.q8, try Format.resolve(null, true, 262144));
    try std.testing.expectEqual(Format.f32, try Format.resolve(null, true, 131072));
    try std.testing.expectEqual(Format.f32, try Format.resolve(null, false, 262144));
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
