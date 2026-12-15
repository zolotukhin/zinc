//! Metadata-only ROCm/CUDA preflight estimate. Includes context and serving
//! slots; lazy prefill buffers and driver/compiler allocations remain estimates.
//! This must not be advertised as an allocation or inference success test.
//! @section Hardware Detection
const std = @import("std");
const ModelConfig = @import("../model/config.zig").ModelConfig;
const kv_storage = @import("../compute/kv_storage.zig");
const memory_plan = @import("memory_plan.zig");
const config_mod = @import("../model/config.zig");
const inkling = @import("../model/inkling.zig");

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
    /// Prefill and attention scratch, where the forward's is modelled
    /// (`scratchModelled`); zero otherwise.
    scratch_bytes: u64 = 0,
    runtime_reserve_bytes: u64,
    estimated_total_bytes: u64,
    context_length: u32,
    slots: u32,
};

/// Prefill tokens per batch the hybrid Qwen forward (ForwardCuda) holds
/// scratch for: its default chunk, which ZINC_PREFILL_CHUNK overrides.
pub const hybrid_prefill_chunk: u32 = 4096;

/// The hybrid Qwen forward's chunk with host-resident input embeddings (the
/// reduced-memory placement), which also skips the F16 weight staging buffer.
pub const hybrid_host_embedding_chunk: u32 = 224;

/// Draft rows and verify-logit rows of the hybrid forward's MTP state
/// (forward_cuda.zig mtp_qwen3_max_draft and mtp_max_verify).
pub const hybrid_mtp_draft_rows: u64 = 3;
pub const hybrid_mtp_verify_rows: u64 = 64;

/// Architectures whose forward scratch `estimate` models, and so whose
/// default context `fitContext` can size: the hybrid Qwen forward without
/// Qwen4's own state (ForwardCuda for `qwen35` and `qwen2_moe`).
pub fn scratchModelled(arch: config_mod.Architecture) bool {
    return arch == .qwen35 or arch == .qwen2_moe;
}

/// Use the native server's F32 default (or explicit Q8). Multiple slots are
/// additive to the forward's original single-sequence KV/recurrent buffers.
/// Gemma metadata can combine per-layer maxima: this is deliberately an
/// estimate, not a reason to reject a model that has not tried allocating.
/// `host_embeddings`: the reduced-memory placement, whose prefill batches are
/// smaller (`hybrid_host_embedding_chunk`).
pub fn estimate(config: ModelConfig, weights: u64, context: u32, slots: u32, format: kv_storage.Format, host_embeddings: bool) !Estimate {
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
    var scratch_bytes: u64 = if (scratchModelled(config.architecture))
        try hybridScratchBytes(config, if (host_embeddings) hybrid_host_embedding_chunk else hybrid_prefill_chunk, !host_embeddings)
    else
        0;
    // A hybrid's NextN drafting state (ForwardCuda.ensureMtpState): every SSM
    // layer's recurrent state for each draft row, and the verify logits.
    if (scratchModelled(config.architecture) and config.n_nextn_layers > 0 and recurrent_per_layer > 0) {
        scratch_bytes = try std.math.add(u64, scratch_bytes, try mul(&.{ hybrid_mtp_draft_rows, recurrent_per_layer, ssm_layers }));
        scratch_bytes = try std.math.add(u64, scratch_bytes, try mul(&.{ hybrid_mtp_verify_rows, config.vocab_size, 4 }));
    }
    // A visible reserve, rather than treating weights + KV as the entire
    // runtime. Actual lazy scratch, optional caches and JIT costs can be larger.
    const reserve: u64 = 256 * 1024 * 1024;
    var total = try std.math.add(u64, try std.math.add(u64, weights, kv_bytes), try std.math.add(u64, recurrent_bytes, reserve));
    total = try std.math.add(u64, total, scratch_bytes);
    return .{ .weights_bytes = weights, .kv_bytes = kv_bytes, .recurrent_bytes = recurrent_bytes, .scratch_bytes = scratch_bytes, .runtime_reserve_bytes = reserve, .estimated_total_bytes = total, .context_length = context, .slots = slots };
}

/// The hybrid Qwen forward's largest scratch: one prefill batch of `T` tokens
/// (ForwardCuda.allocBatch, with `weight_staging` for its F16 weight buffer)
/// and the larger of its two tiled attention scratches for those rows
/// (allocF32AttentionScratch, q8BlasAttention, 1,024 keys a tile). Neither
/// grows with the context.
fn hybridScratchBytes(c: ModelConfig, T: u64, weight_staging: bool) !u64 {
    const q_dim: u64 = @as(u64, c.n_heads) * c.head_dim;
    const kv_dim: u64 = @as(u64, c.n_kv_heads) * c.head_dim;
    const conv: u64 = @as(u64, c.ssm_d_inner) + 2 * @as(u64, c.ssm_n_group) * c.ssm_d_state;
    const n_embd: u64 = c.hidden_dim;
    const n_ff: u64 = c.intermediate_dim;
    const d_inner: u64 = c.ssm_d_inner;
    const max_ff = @max(n_ff, c.shared_expert_intermediate_dim);
    const max_k = @max(@max(n_embd, q_dim), @max(d_inner, n_ff));
    const nu: u64 = @max(1, c.n_experts_used);
    // Per token: hidden, norm, o and ffn_norm; qfull (2x), q, attn_gate and
    // attn_out; k and v; qkv and conv_out; z, delta_out and ssm_gn; alpha
    // and beta; gate, up and swiglu.
    const floats = 4 * n_embd + 5 * q_dim + 2 * kv_dim + 2 * conv + 3 * d_inner + 2 * @as(u64, c.ssm_dt_rank) + 3 * max_ff;
    var bytes = try mul(&.{ T, floats, 4 });
    bytes = try std.math.add(u64, bytes, try mul(&.{ T, max_k, 2 })); // act_f16
    bytes = try std.math.add(u64, bytes, try mul(&.{ T, @max(max_k, nu * n_ff) / 32, 36 })); // act_q8
    if (weight_staging) {
        const max_w = try mul(&.{ @max(@max(conv, 2 * q_dim), n_ff), @max(n_embd, n_ff) });
        bytes = try std.math.add(u64, bytes, try mul(&.{ max_w, 2 }));
    }
    if (c.n_experts > 0) {
        // Router logits and table, gate/up/swiglu and down for every routed
        // expert, the shared expert's gate scalar, and the routing order.
        const per_token = c.n_experts + 2 * nu + 3 * nu * n_ff + nu * n_embd + 1 + nu;
        bytes = try std.math.add(u64, bytes, try mul(&.{ T, per_token, 4 }));
        bytes = try std.math.add(u64, bytes, try mul(&.{ 64 + 1, c.n_experts, 4 }));
    }
    const rows = try mul(&.{ c.n_heads, T });
    const keys = 1024;
    // F32 cache: F16 queries, F32 accumulator and softmax state, F32 scores
    // and F16 probabilities, F16 key and value tiles per KV head.
    const f32_attention = try std.math.add(u64, try mul(&.{ rows, @as(u64, c.head_dim) * 6 + 8 + keys * 6 }), try mul(&.{ 2, c.n_kv_heads, keys, c.head_dim, 2 }));
    // Q8 cache: F32 queries and accumulator, F32 scores, F32 key and value
    // tiles per query head.
    const q8_attention = try std.math.add(u64, try mul(&.{ rows, @as(u64, c.head_dim) * 8 + 8 + keys * 4 }), try mul(&.{ 2, c.n_heads, keys, c.head_dim, 4 }));
    return std.math.add(u64, bytes, @max(f32_attention, q8_attention));
}

/// Steps an automatically sized context takes below a model's default.
pub const fit_granule: u32 = 4096;

/// Device memory `fitContext` leaves beyond the estimate: the HIP runtime's
/// own allocations, BLAS workspaces, code objects loaded at first use, and
/// the estimate's own error.
pub const fit_headroom_bytes: u64 = 1024 * 1024 * 1024;

/// The device memory a Gemma 4 server holds beyond its weights, its K/V and
/// the long prefill's scratch: the HIP runtime, code objects and kernel
/// scratch, BLAS workspaces, the decode scratch, and the 62 MiB the driver
/// holds with no process. Measured on the R9700 (ROCm 10.2) as the peak
/// device memory in use, less those, while Gemma 4 31B served 4,096- and
/// 32,000-token prompts at 262,144 tokens: 946 MiB with 256-token chunks, 976
/// with 512 and 933 with 1,024.
pub const gemma_runtime_bytes: u64 = 1024 * 1024 * 1024;

/// Whether Gemma 4 keeps F32 K/V on its global layers at a context where Q8
/// would otherwise be automatic (past kv_storage.f32_max_context): when its
/// resident `weights`, that F32 cache (`f32_kv_bytes`, one sequence), the
/// measured runtime and `fit_headroom_bytes` fit the card's `device_bytes`.
/// So Q8 only reaches a context F32 cannot hold, and the choice depends on
/// the model, the context and the card, never on the memory free. The long
/// prefill's scratch is left out: its chunk shrinks to fit, the cache does not.
pub fn gemmaKeepsF32(weights: u64, f32_kv_bytes: u64, device_bytes: u64) bool {
    const need = weights +| f32_kv_bytes +| gemma_runtime_bytes +| fit_headroom_bytes;
    return need <= device_bytes;
}

pub const Fit = struct {
    context: u32,
    format: kv_storage.Format,
    estimate: Estimate,
};

/// The largest context for `slots` request slots, `ceiling` or a multiple of
/// `fit_granule` below it, whose estimate plus `fit_headroom_bytes` fits in
/// `device_bytes`, with the KV format that context resolves to from `kv_raw`
/// (ZINC_KV_CACHE) and `auto_q8` (kv_storage.Format.resolve). Contexts are
/// tried from the top: past the F32 limit the Q8 cache can fit a longer
/// context than F32 fits below it. Null when the forward's memory is not
/// modelled (`scratchModelled`) or not even `fit_granule` tokens fit.
pub fn fitContext(config: ModelConfig, weights: u64, ceiling: u32, slots: u32, host_embeddings: bool, kv_raw: ?[]const u8, auto_q8: bool, device_bytes: u64) !?Fit {
    if (!scratchModelled(config.architecture) or ceiling < fit_granule) return null;
    var context = ceiling;
    while (context >= fit_granule) {
        const format = try kv_storage.Format.resolve(kv_raw, auto_q8, context);
        const planned = try estimate(config, weights, context, slots, format, host_embeddings);
        if (planned.estimated_total_bytes <= device_bytes -| fit_headroom_bytes)
            return .{ .context = context, .format = format, .estimate = planned };
        // From a ceiling between steps to the step below it, then step by step.
        context = if (context % fit_granule != 0) context / fit_granule * fit_granule else context - fit_granule;
    }
    return null;
}

/// Inkling 2 Mini's ROCm engine (forward_inkling.zig) beyond its weights and
/// what grows with the context: the 64-row prompt scratch, verification
/// buffers, kernels and the HIP runtime's own. Measured on the R9700 as
/// 0.53 GiB (the peak across three 258K-token prompts at 262,144 tokens, less
/// the resident weights and inkling.Layout.contextBytes) and rounded up. The
/// engine allocates nearly everything at load, so that peak was only 11 MiB
/// above its idle footprint. The optional DSpark drafter
/// (ZINC_INKLING_DRAFT_MODEL) is not planned here: it adds its weights and
/// one full-context F16 cache, about 1.7 GiB at 262,144 tokens, which the
/// R9700 holds beside the default.
pub const inkling_runtime_bytes: u64 = 640 * 1024 * 1024;

/// Inkling 2 Mini's memory at `context` tokens: its F16 caches as KV, the
/// prompt-attention partials as scratch, and inkling_runtime_bytes.
pub fn inklingEstimate(layout: inkling.Layout, weights: u64, context: u32) !Estimate {
    if (context == 0) return error.InvalidModelDimensions;
    const kv_bytes = layout.cacheBytes(context);
    const scratch_bytes = layout.promptPartialBytes(context);
    const total = try std.math.add(u64, weights, try std.math.add(u64, kv_bytes, try std.math.add(u64, scratch_bytes, inkling_runtime_bytes)));
    return .{ .weights_bytes = weights, .kv_bytes = kv_bytes, .recurrent_bytes = 0, .scratch_bytes = scratch_bytes, .runtime_reserve_bytes = inkling_runtime_bytes, .estimated_total_bytes = total, .context_length = context, .slots = 1 };
}

/// The largest Inkling context, `ceiling` or a multiple of fit_granule below
/// it, whose inklingEstimate leaves fit_headroom_bytes of `device_bytes`
/// free; null when not even fit_granule tokens do.
pub fn fitInklingContext(layout: inkling.Layout, weights: u64, ceiling: u32, device_bytes: u64) !?u32 {
    var context = ceiling;
    while (context >= fit_granule) {
        const planned = try inklingEstimate(layout, weights, context);
        if (planned.estimated_total_bytes <= device_bytes -| fit_headroom_bytes) return context;
        context = if (context % fit_granule != 0) context / fit_granule * fit_granule else context - fit_granule;
    }
    return null;
}

/// How an explicit Inkling context sits on a card, by the rule the other
/// native models' `-c` follows: refused when its exact part, the resident
/// weights and the F16 caches, exceeds `device_bytes`, naming the largest
/// context fitInklingContext plans below it (null when not even fit_granule
/// tokens fit); only short of headroom when the estimated prompt partials and
/// runtime leave less than fit_headroom_bytes free.
pub const InklingExplicitFit = union(enum) {
    fits,
    short_headroom: Estimate,
    refused: struct { planned: Estimate, fit: ?u32 },
};

pub fn checkInklingContext(layout: inkling.Layout, weights: u64, context: u32, device_bytes: u64) !InklingExplicitFit {
    const planned = try inklingEstimate(layout, weights, context);
    if (planned.estimated_total_bytes +| fit_headroom_bytes <= device_bytes) return .fits;
    if (planned.weights_bytes +| planned.kv_bytes <= device_bytes) return .{ .short_headroom = planned };
    return .{ .refused = .{ .planned = planned, .fit = try fitInklingContext(layout, weights, context, device_bytes) } };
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
    const one = try estimate(config, 1000, 2048, 1, .f32, false);
    const longer = try estimate(config, 1000, 4096, 1, .f32, false);
    const parallel = try estimate(config, 1000, 2048, 4, .f32, false);
    const q8 = try estimate(config, 1000, 2048, 1, .q8, false);
    try std.testing.expectEqual(one.kv_bytes * 2, longer.kv_bytes);
    try std.testing.expectEqual(one.kv_bytes * 5, parallel.kv_bytes);
    try std.testing.expectEqual(one.kv_bytes / 128 * 36, q8.kv_bytes);
    config.n_nextn_layers = 1;
    const draft = try estimate(config, 1000, 2048, 1, .f32, false);
    try std.testing.expectEqual(one.kv_bytes / 4 * 5, draft.kv_bytes);
    config.n_nextn_layers = 0;
    try std.testing.expect(one.estimated_total_bytes > one.weights_bytes + one.kv_bytes);
    config.ssm_d_inner = 1024;
    config.ssm_d_conv = 4;
    config.ssm_dt_rank = 16;
    config.ssm_n_group = 1;
    config.ssm_d_state = 64;
    config.full_attn_interval = 2;
    const hybrid = try estimate(config, 1000, 2048, 1, .f32, false);
    try std.testing.expect(hybrid.recurrent_bytes > 0);
    try std.testing.expectEqual(one.kv_bytes / 2, hybrid.kv_bytes);
    try std.testing.expectError(error.Overflow, estimate(config, std.math.maxInt(u64), 2048, 1, .f32, false));
    config.head_dim = 0;
    try std.testing.expectError(error.InvalidModelDimensions, estimate(config, 1000, 2048, 1, .f32, false));
}

/// GGUF dimensions of the managed Qwen 3.5 9B (`nextn` 0) and Qwen 3.6/3.8
/// 27B (3.8: one NextN block), for the fit tests below.
fn testHybrid(comptime size: enum { b9, b27 }, nextn: u32) ModelConfig {
    var c = std.mem.zeroes(ModelConfig);
    c.architecture = .qwen35;
    c.n_nextn_layers = nextn;
    c.n_kv_heads = 4;
    c.head_dim = 256;
    c.vocab_size = 248320;
    c.context_length = 262144;
    c.full_attn_interval = 4;
    c.ssm_d_conv = 4;
    c.ssm_d_state = 128;
    c.ssm_n_group = 16;
    switch (size) {
        .b9 => {
            c.n_layers = 32;
            c.n_heads = 16;
            c.hidden_dim = 4096;
            c.intermediate_dim = 12288;
            c.ssm_d_inner = 4096;
            c.ssm_dt_rank = 32;
        },
        .b27 => {
            c.n_layers = 64;
            c.n_heads = 24;
            c.hidden_dim = 5120;
            c.intermediate_dim = 17408;
            c.ssm_d_inner = 6144;
            c.ssm_dt_rank = 48;
        },
    }
    return c;
}

/// Total memory of a 32 GB R9700 and the smallest 16 GB RDNA4 board the
/// reduced-memory path accepts (catalog.rocm_16gb_board_min_bytes).
const r9700_bytes: u64 = 34_208_743_424;

test "Gemma 4 keeps F32 past 131,072 positions where weights, cache, runtime and headroom fit the card" {
    const gib: u64 = 1024 * 1024 * 1024;
    const mib: u64 = 1024 * 1024;
    // 26B-A4B at 262,144: five F32 global layers take 10 GiB, the plain
    // sliding rings 400 MiB; with its 15.7 GiB of weights that fits, as on main.
    try std.testing.expect(gemmaKeepsF32(16_868_236_288, 10 * gib + 400 * mib, r9700_bytes));
    // 31B at 262,144: ten F32 global layers alone take 40 GiB.
    try std.testing.expect(!gemmaKeepsF32(18_307_897_584, 40 * gib + 1600 * mib, r9700_bytes));
    // The runtime and the headroom both count; nothing else is read.
    try std.testing.expect(gemmaKeepsF32(10 * gib, 10 * gib, 22 * gib));
    try std.testing.expect(!gemmaKeepsF32(10 * gib, 10 * gib, 22 * gib - 1));
    try std.testing.expect(!gemmaKeepsF32(std.math.maxInt(u64), 1, r9700_bytes));
}
const rdna4_16gb_bytes: u64 = (16 * 1024 - 128) * 1024 * 1024;

test "hybrid Qwen scratch is one prefill batch and one attention tile set" {
    const gib = 1024 * 1024 * 1024;
    const q38 = testHybrid(.b27, 1);
    const at_256k = try estimate(q38, 17_106_775_008, 262144, 1, .q8, false);
    // 17 attention layers' Q8 K and V, about 4.2 GiB of scratch, none of it
    // growing with the context.
    try std.testing.expectEqual(@as(u64, 17 * 2 * 1152 * 262144), at_256k.kv_bytes);
    try std.testing.expect(at_256k.scratch_bytes > 4 * gib and at_256k.scratch_bytes < 4 * gib + gib / 4);
    try std.testing.expectEqual(at_256k.scratch_bytes, (try estimate(q38, 17_106_775_008, 4096, 1, .f32, false)).scratch_bytes);
    // Of that, 3 draft rows of 48 SSM layers' state and 64 rows of verify
    // logits are the NextN block's: Qwen 3.6 27B has no such block.
    const mtp_state: u64 = 3 * 48 * (3 * (6144 + 2 * 16 * 128) * 4 + 48 * 128 * 128 * 4) + 64 * 248320 * 4;
    try std.testing.expectEqual(mtp_state, at_256k.scratch_bytes - (try estimate(testHybrid(.b27, 0), 1000, 262144, 1, .q8, false)).scratch_bytes);
    // The reduced-memory placement prefills 224 tokens a batch without F16
    // weight staging, and keeps the NextN block on the host, so inspection
    // reports no NextN layer and nothing drafts.
    try std.testing.expect((try estimate(testHybrid(.b27, 0), 15 * gib, 2048, 1, .f32, true)).scratch_bytes < gib / 4);
    // Forwards whose scratch is not modelled report none, as before.
    var qwen4 = q38;
    qwen4.architecture = .qwen4;
    try std.testing.expectEqual(@as(u64, 0), (try estimate(qwen4, 1000, 4096, 1, .f32, false)).scratch_bytes);
}

test "the default context fits 262,144 tokens of the hybrids on a 32 GB card, Q8 past 131,072" {
    const nine = testHybrid(.b9, 0);
    const q36 = testHybrid(.b27, 0);
    const q38 = testHybrid(.b27, 1);
    for ([_]struct { ModelConfig, u64 }{ .{ nine, 5_680_522_464 }, .{ q36, 16_817_244_384 }, .{ q38, 17_106_775_008 } }) |m| {
        const fit = (try fitContext(m[0], m[1], 262144, 1, false, null, true, r9700_bytes)).?;
        try std.testing.expectEqual(@as(u32, 262144), fit.context);
        try std.testing.expectEqual(kv_storage.Format.q8, fit.format);
        try std.testing.expect(fit.estimate.estimated_total_bytes + fit_headroom_bytes <= r9700_bytes);
    }
    // ZINC_KV_CACHE=f32 keeps F32, which holds 77,824 tokens of Qwen 3.8 27B.
    try std.testing.expectEqual(@as(u32, 77824), (try fitContext(q38, 17_106_775_008, 262144, 1, false, "f32", true, r9700_bytes)).?.context);
    // Request slots keep F32 (main.zig autoQ8): four 27B slots get 12,288 tokens each.
    const four = (try fitContext(q38, 17_106_775_008, 262144, 4, false, null, false, r9700_bytes)).?;
    try std.testing.expectEqual(@as(u32, 12288), four.context);
    try std.testing.expectEqual(kv_storage.Format.f32, four.format);
}

test "a 16 GB card fits the 9B's 262,144 tokens with Q8 and not the 27B's 4,096" {
    const nine = testHybrid(.b9, 0);
    const fit = (try fitContext(nine, 5_680_522_464, 262144, 1, false, null, true, rdna4_16gb_bytes)).?;
    try std.testing.expectEqual(@as(u32, 262144), fit.context);
    try std.testing.expectEqual(kv_storage.Format.q8, fit.format);
    // Past 131,072 the Q8 cache fits more than F32 does below it: F32 alone holds 110,592.
    try std.testing.expectEqual(@as(u32, 110592), (try fitContext(nine, 5_680_522_464, 262144, 1, false, "f32", true, rdna4_16gb_bytes)).?.context);
    // The 27B's reduced-memory path keeps its tested 2,048 tokens (main.zig native_fallback_context).
    try std.testing.expectEqual(@as(?Fit, null), try fitContext(testHybrid(.b27, 1), 15_000_000_000, 262144, 1, true, null, true, rdna4_16gb_bytes));
}

test "context fitting tries the ceiling, then 4,096-token steps, and skips unmodelled forwards" {
    const nine = testHybrid(.b9, 0);
    // A ceiling between steps is tried as is when it fits.
    try std.testing.expectEqual(@as(u32, 200000), (try fitContext(nine, 5_680_522_464, 200000, 1, false, null, true, rdna4_16gb_bytes)).?.context);
    // When it does not, the next context is the step below it.
    const tight = (try fitContext(nine, 5_680_522_464, 130000, 1, false, null, true, rdna4_16gb_bytes)).?;
    try std.testing.expectEqual(@as(u32, 110592), tight.context);
    try std.testing.expectEqual(@as(u32, 0), tight.context % fit_granule);
    try std.testing.expectEqual(@as(?Fit, null), try fitContext(nine, 5_680_522_464, 2048, 1, false, null, true, r9700_bytes));
    try std.testing.expectEqual(@as(?Fit, null), try fitContext(nine, 20 * 1024 * 1024 * 1024, 262144, 1, false, null, true, rdna4_16gb_bytes));
    var qwen4 = nine;
    qwen4.architecture = .qwen4;
    try std.testing.expectEqual(@as(?Fit, null), try fitContext(qwen4, 1000, 262144, 1, false, null, true, r9700_bytes));
    try std.testing.expectError(error.InvalidKvCacheFormat, fitContext(nine, 1000, 262144, 1, false, "q4", true, r9700_bytes));
}

test "Inkling's context fits by its caches and prompt partials" {
    const gib: u64 = 1024 * 1024 * 1024;
    var layout: inkling.Layout = undefined;
    layout.layers = 24;
    layout.core_start = 6;
    layout.core_end = 18;
    layout.passes = 3;
    layout.heads = 24;
    layout.kv_heads = 8;
    layout.head_dim = 128;
    layout.window = 1024;
    layout.sliding = @splat(true);
    for ([_]u32{ 5, 11, 17, 23 }) |global| layout.sliding[global] = false;
    const weights = 13 * gib;
    const full = try inklingEstimate(layout, weights, 262144);
    try std.testing.expectEqual(layout.cacheBytes(262144), full.kv_bytes);
    try std.testing.expectEqual(layout.promptPartialBytes(262144), full.scratch_bytes);
    try std.testing.expectEqual(weights + layout.contextBytes(262144) + inkling_runtime_bytes, full.estimated_total_bytes);
    // A 32 GB card keeps the whole default; 1 GiB less than that plan
    // takes the next step down.
    try std.testing.expectEqual(@as(?u32, 262144), try fitInklingContext(layout, weights, 262144, full.estimated_total_bytes + fit_headroom_bytes));
    try std.testing.expectEqual(@as(?u32, 258048), try fitInklingContext(layout, weights, 262144, full.estimated_total_bytes + fit_headroom_bytes - 1));
    try std.testing.expectEqual(@as(?u32, null), try fitInklingContext(layout, weights, 262144, weights + fit_headroom_bytes));
    const at_4k = try inklingEstimate(layout, weights, 4096);
    try std.testing.expectEqual(@as(?u32, 4096), try fitInklingContext(layout, weights, 262144, at_4k.estimated_total_bytes + fit_headroom_bytes));
    // The RX 9070 XT reports 16,304 MiB; with about the Q4_0 checkpoint's 13.89 GiB
    // of resident weights it plans the 4,096 tokens tested on it.
    const q4_0_weights: u64 = 14_914_000_000;
    try std.testing.expectEqual(@as(?u32, 4096), try fitInklingContext(layout, q4_0_weights, 262144, 16304 * 1024 * 1024));
}

test "an explicit Inkling context is refused only when its weights and caches exceed the card" {
    const gib: u64 = 1024 * 1024 * 1024;
    var layout: inkling.Layout = undefined;
    layout.layers = 24;
    layout.core_start = 6;
    layout.core_end = 18;
    layout.passes = 3;
    layout.heads = 24;
    layout.kv_heads = 8;
    layout.head_dim = 128;
    layout.window = 1024;
    layout.sliding = @splat(true);
    for ([_]u32{ 5, 11, 17, 23 }) |global| layout.sliding[global] = false;
    const weights = 13 * gib;
    const full = try inklingEstimate(layout, weights, 262144);
    try std.testing.expectEqual(InklingExplicitFit.fits, try checkInklingContext(layout, weights, 262144, full.estimated_total_bytes + fit_headroom_bytes));
    // Weights and caches fit; the estimated partials and runtime eat the headroom.
    const short = try checkInklingContext(layout, weights, 262144, weights + full.kv_bytes);
    try std.testing.expectEqual(full.estimated_total_bytes, short.short_headroom.estimated_total_bytes);
    // `-c 262144` on the RX 9070 XT's 16,304 MiB with the Q4_0 checkpoint:
    // refused, naming the 4,096 tokens that plan to fit.
    const q4_0_weights: u64 = 14_914_000_000;
    const card = 16304 * 1024 * 1024;
    const refused = (try checkInklingContext(layout, q4_0_weights, 262144, card)).refused;
    try std.testing.expect(refused.planned.weights_bytes + refused.planned.kv_bytes > card);
    try std.testing.expectEqual(@as(?u32, 4096), refused.fit);
    // Weights alone past the card: nothing fits.
    try std.testing.expectEqual(@as(?u32, null), (try checkInklingContext(layout, 17 * gib, 8192, card)).refused.fit);
}
