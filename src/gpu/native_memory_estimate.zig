//! Metadata-only ROCm/CUDA preflight estimate. Includes context and serving
//! slots; lazy prefill buffers and driver/compiler allocations remain estimates.
//! This must not be advertised as an allocation or inference success test.
//! @section Hardware Detection
const std = @import("std");
const ModelConfig = @import("../model/config.zig").ModelConfig;
const kv_storage = @import("../compute/kv_storage.zig");
const memory_plan = @import("memory_plan.zig");

/// Placement for the reduced-memory ROCm path. The caller supplies a nonzero
/// budget on eligible RDNA4 devices. Full-vocabulary output weights stay on
/// the device, so a checkpoint with tied embeddings uses ordinary placement.
pub const RocmWeightPlacement = struct {
    host_embeddings: bool = false,
    omitted_nextn_layer: ?u32 = null,

    pub fn choose(config: ModelConfig, file_bytes: u64, budget: u64, separate_output: bool) RocmWeightPlacement {
        const supported = config.architecture == .muse_glimmer or
            (config.architecture == .qwen35 and config.n_experts == 0);
        if (!supported or !separate_output or budget == 0 or budget -| file_bytes >= 1024 * 1024 * 1024)
            return .{};
        return .{
            .host_embeddings = true,
            .omitted_nextn_layer = if (config.architecture == .qwen35 and config.n_nextn_layers == 1)
                config.n_layers
            else
                null,
        };
    }

    pub fn inputEmbeddingOnHost(self: RocmWeightPlacement, name: []const u8) bool {
        return self.host_embeddings and std.mem.eql(u8, name, "token_embd.weight");
    }

    pub fn omitNextnTensor(self: RocmWeightPlacement, name: []const u8) bool {
        const layer = self.omitted_nextn_layer orelse return false;
        var buf: [24]u8 = undefined;
        const prefix = std.fmt.bufPrint(&buf, "blk.{d}.", .{layer}) catch unreachable;
        return std.mem.startsWith(u8, name, prefix);
    }
};

pub const Estimate = struct {
    weights_bytes: u64,
    kv_bytes: u64,
    recurrent_bytes: u64,
    runtime_reserve_bytes: u64,
    estimated_total_bytes: u64,
    context_length: u32,
    slots: u32,
};

/// Use the native server's F32 default (or explicit Q8). Multiple slots are
/// additive to the forward's original single-sequence KV/recurrent buffers.
/// Gemma metadata can combine per-layer maxima: this is deliberately an
/// estimate, not a reason to reject a model that has not tried allocating.
pub fn estimate(config: ModelConfig, weights: u64, context: u32, slots: u32, format: kv_storage.Format) !Estimate {
    if (context == 0 or slots == 0 or config.n_layers == 0 or config.head_dim == 0 or config.n_kv_heads == 0) return error.InvalidModelDimensions;
    if (config.ssm_d_inner > 0 and (config.ssm_dt_rank == 0 or config.ssm_d_conv == 0)) return error.InvalidModelDimensions;
    const copies = if (slots > 1) try std.math.add(u64, slots, 1) else 1;
    const kv_dim = try std.math.mul(u32, config.n_kv_heads, config.head_dim);
    var decoder_config = config;
    decoder_config.n_nextn_layers = 0;
    const decoder_kv_layers = memory_plan.kvLayerCount(decoder_config);
    const kv_layers = try std.math.add(u32, decoder_kv_layers, config.n_nextn_layers);
    const per_row: u64 = try format.rowBytes(kv_dim);
    const kv_bytes = try mul(&.{ per_row, context, kv_layers, 2, copies });
    const ssm_layers = config.n_layers - decoder_kv_layers;
    const recurrent_per_layer: u64 = if (config.ssm_d_inner > 0) blk: {
        const conv_channels = try std.math.add(u64, config.ssm_d_inner, try mul(&.{ 2, config.ssm_n_group, config.ssm_d_state }));
        const conv = try mul(&.{ config.ssm_d_conv - 1, conv_channels, 4 });
        const head = config.ssm_d_inner / config.ssm_dt_rank;
        const state = try mul(&.{ config.ssm_dt_rank, head, head, 4 });
        break :blk try std.math.add(u64, conv, state);
    } else 0;
    const recurrent_bytes = try mul(&.{ recurrent_per_layer, ssm_layers, copies });
    // A visible reserve, rather than treating weights + KV as the entire
    // runtime. Actual lazy scratch, optional caches and JIT costs can be larger.
    const reserve: u64 = 256 * 1024 * 1024;
    const total = try std.math.add(u64, try std.math.add(u64, weights, kv_bytes), try std.math.add(u64, recurrent_bytes, reserve));
    return .{ .weights_bytes = weights, .kv_bytes = kv_bytes, .recurrent_bytes = recurrent_bytes, .runtime_reserve_bytes = reserve, .estimated_total_bytes = total, .context_length = context, .slots = slots };
}

fn mul(values: []const u64) !u64 {
    var product: u64 = 1;
    for (values) |value| product = try std.math.mul(u64, product, value);
    return product;
}

test "ROCm placement keeps tied embeddings and full-memory drafting resident" {
    const gib = 1024 * 1024 * 1024;
    var config = std.mem.zeroes(ModelConfig);
    config.architecture = .qwen35;
    config.n_layers = 64;
    config.n_nextn_layers = 1;
    const low = RocmWeightPlacement.choose(config, 16 * gib, 16 * gib, true);
    try std.testing.expect(low.inputEmbeddingOnHost("token_embd.weight"));
    try std.testing.expect(!low.inputEmbeddingOnHost("output.weight"));
    try std.testing.expect(low.omitNextnTensor("blk.64.nextn.eh_proj.weight"));
    try std.testing.expect(!low.omitNextnTensor("blk.6.attn_q.weight"));
    try std.testing.expect(!low.omitNextnTensor("blk.640.attn_q.weight"));
    for ([_]u64{ 0, 32 * gib }) |budget|
        try std.testing.expect(!RocmWeightPlacement.choose(config, 16 * gib, budget, true).host_embeddings);
    try std.testing.expect(!RocmWeightPlacement.choose(config, 16 * gib, 16 * gib, false).host_embeddings);
    config.n_experts = 64;
    try std.testing.expect(!RocmWeightPlacement.choose(config, 16 * gib, 16 * gib, true).host_embeddings);
    config.architecture = .muse_glimmer;
    const muse = RocmWeightPlacement.choose(config, 16 * gib, 16 * gib, true);
    try std.testing.expect(muse.host_embeddings);
    try std.testing.expectEqual(null, muse.omitted_nextn_layer);
}

test "native memory includes context, additive serving slots and Q8 scales" {
    var config = std.mem.zeroes(ModelConfig);
    config.n_layers = 4;
    config.n_kv_heads = 2;
    config.head_dim = 128;
    const one = try estimate(config, 1000, 2048, 1, .f32);
    const longer = try estimate(config, 1000, 4096, 1, .f32);
    const parallel = try estimate(config, 1000, 2048, 4, .f32);
    const q8 = try estimate(config, 1000, 2048, 1, .q8);
    try std.testing.expectEqual(one.kv_bytes * 2, longer.kv_bytes);
    try std.testing.expectEqual(one.kv_bytes * 5, parallel.kv_bytes);
    try std.testing.expectEqual(one.kv_bytes / 128 * 36, q8.kv_bytes);
    config.n_nextn_layers = 1;
    const draft = try estimate(config, 1000, 2048, 1, .f32);
    try std.testing.expectEqual(one.kv_bytes / 4 * 5, draft.kv_bytes);
    config.n_nextn_layers = 0;
    try std.testing.expect(one.estimated_total_bytes > one.weights_bytes + one.kv_bytes);
    config.ssm_d_inner = 1024;
    config.ssm_d_conv = 4;
    config.ssm_dt_rank = 16;
    config.ssm_n_group = 1;
    config.ssm_d_state = 64;
    config.full_attn_interval = 2;
    const hybrid = try estimate(config, 1000, 2048, 1, .f32);
    try std.testing.expect(hybrid.recurrent_bytes > 0);
    try std.testing.expectEqual(one.kv_bytes / 2, hybrid.kv_bytes);
    try std.testing.expectError(error.Overflow, estimate(config, std.math.maxInt(u64), 2048, 1, .f32));
    config.head_dim = 0;
    try std.testing.expectError(error.InvalidModelDimensions, estimate(config, 1000, 2048, 1, .f32));
}
