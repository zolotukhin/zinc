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

/// Bytes after a ROCm batch's Q8_1 activation scratch that the int8 WMMA
/// GEMMs (gemm_q4k/q5k/q6k_wmma_i8*) may read. The activations sit in
/// [K/128][T] planes of 144-byte token rows, and a token tile stages its rows
/// in whole 256-word rounds with no token check: at most 4,096 words (16,384
/// bytes) from its first row, which is below T. So a read ends at most
/// 16,384 - 144 bytes past the last plane's rows, for any T, K, tile or tile
/// switch. Without this slack a scratch of exactly T rows faulted at some
/// prompt lengths, when the read crossed into an unmapped 2 MiB granule (the
/// Qwen 3.5 9B at 455, 1,972, 3,034 and 3,489 tokens). The staging stays
/// unchecked on purpose: a per-word bound in the kernels cost 2.6-5.3% of the
/// 9B's prompt rate. Only a tile's masked output columns read those words.
pub const wmma_act_q8_slack: usize = 16 * 1024;

/// A batch Q8_1 activation scratch: `tokens` rows of up to `k` values (36
/// bytes per 32), plus wmma_act_q8_slack. Size every buffer the WMMA GEMMs
/// read as act_q8 with this.
pub fn actQ8Bytes(tokens: usize, k: usize) usize {
    return tokens * (k / 32) * 36 + wmma_act_q8_slack;
}

/// Placement for the reduced-memory ROCm path. The caller supplies a nonzero
/// budget on eligible RDNA4 devices. Full-vocabulary output weights stay on
/// the device, so a checkpoint with tied embeddings uses ordinary placement.
pub const RocmWeightPlacement = struct {
    host_embeddings: bool = false,
    omitted_nextn_layer: ?u32 = null,
    /// Qwen4: trunk layers from this one on keep their routed experts in
    /// pinned host memory, which the kernels read over PCIe.
    host_expert_start: ?u32 = null,
    /// The model's layers without a NextN block, set with host_expert_start.
    trunk_layers: u32 = 0,
    /// With the expert cache every trunk layer's experts are in host memory,
    /// and the ones used last in the VRAM that the forward's own buffers leave
    /// as well (ForwardCuda.initExpertSlots): at least this many bytes.
    /// 0: whole layers stay on either side.
    expert_cache_bytes: u64 = 0,
    /// The embedding table and the 8-bit LM head are in pinned host memory
    /// too: a token reads one row of the first, and about 12 of the second
    /// after the head's pre-pass.
    host_tables: bool = false,

    /// Device memory a 16 GB card keeps for everything but Qwen4's weights
    /// when whole expert layers leave it: a 262,144-token Q8 cache, prompt
    /// scratch, the runtime and a desktop session. Measured on an RX 9070 XT.
    pub const qwen4_reserve_bytes: u64 = 5 * 1024 * 1024 * 1024 + 256 * 1024 * 1024;

    /// The fewest experts worth a cache: a prompt chunk can use a whole layer's
    /// 256, and a long prompt borrows up to 342 (ForwardCuda.prefillSpan).
    pub const expert_cache_min_slots: u32 = 1024;

    /// How many of `n_layers` equal expert layers must leave the device for
    /// `weights` to fit beside qwen4_reserve_bytes on a card of `budget` bytes.
    pub fn hostExpertLayers(weights: u64, expert_bytes: u64, n_layers: u32, budget: u64) u32 {
        const room = budget -| qwen4_reserve_bytes;
        if (budget == 0 or weights <= room or n_layers == 0 or expert_bytes < n_layers) return 0;
        const per_layer = expert_bytes / n_layers;
        return @intCast(@min(n_layers, std.math.divCeil(u64, weights - room, per_layer) catch unreachable));
    }

    /// The fewest experts of `slices` bytes (gate, up, down) that fill whole
    /// pages of a power of two bytes in all three tensors.
    pub fn expertStep(slices: [3]u64, page: u64) u32 {
        var step: u64 = 1;
        for (slices) |slice| step = @max(step, page / std.math.gcd(slice, page));
        return @intCast(step);
    }

    /// How many of `experts` experts `room` bytes of VRAM hold, a multiple of
    /// expertStep.
    pub fn expertSlots(slices: [3]u64, experts: u32, room: u64, page: u64) u32 {
        const step = expertStep(slices, page);
        const fit = @min(experts, room / (slices[0] + slices[1] + slices[2]));
        return @intCast(fit / step * step);
    }

    pub fn choose(config: ModelConfig, file_bytes: u64, budget: u64, separate_output: bool) RocmWeightPlacement {
        const supported = config.architecture == .muse_glimmer or
            (config.architecture == .qwen35 and config.n_experts == 0);
        // Muse Glimmer 1.5's 15.7 GB file leaves 1.3 GiB of a 16 GB card, less
        // than its K/V, scratch and a desktop need at any useful context.
        const room: u64 = if (config.architecture == .muse_glimmer) 2 * 1024 * 1024 * 1024 else 1024 * 1024 * 1024;
        if (!supported or !separate_output or budget == 0 or budget -| file_bytes >= room)
            return .{};
        return .{
            .host_embeddings = true,
            .omitted_nextn_layer = if (config.architecture == .qwen35 and config.n_nextn_layers == 1)
                config.n_layers
            else
                null,
        };
    }

    /// Whether `name` is one of the tables `host_tables` moves.
    pub fn tableOnHost(self: RocmWeightPlacement, name: []const u8) bool {
        return self.host_tables and (std.mem.eql(u8, name, "token_embd.weight") or std.mem.eql(u8, name, "output.weight"));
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

/// Models whose forward scratch `estimate` models, and so whose default
/// context `fitContext` can size: the hybrid Qwen forward without Qwen4's own
/// state (ForwardCuda for `qwen35` and `qwen2_moe`), and Gemma 4 when the
/// loader read its sliding-window layout (ForwardGemma: `gemmaKvBytes`).
pub fn scratchModelled(config: ModelConfig) bool {
    return config.architecture == .qwen35 or config.architecture == .qwen2_moe or gemmaLayout(config);
}

/// The smallest chunk ForwardGemma's long prefill halves to while its scratch
/// would leave less than `fit_headroom_bytes` free, and so the scratch
/// `estimate` counts for Gemma: a context that fits leaves at least that.
pub const gemma_prefill_chunk_min: u32 = 256;

/// Whether the loader read which layers of a ForwardGemma model keep only a
/// sliding window, so that `estimate` sizes the cache layer by layer.
fn windowLayout(c: ModelConfig) bool {
    return (c.architecture == .gemma or c.architecture == .muse_glimmer) and
        c.swa_layer_count > 0 and c.swa_layer_count < c.n_layers and c.global_kv_dim > 0 and c.swa_kv_dim > 0;
}

/// Gemma 4 with that layout, whose scratch and runtime are modelled too.
fn gemmaLayout(c: ModelConfig) bool {
    return c.architecture == .gemma and windowLayout(c);
}

/// One sequence's Gemma 4 or Muse cache (ForwardGemma): `format` rows of `context`
/// positions on the global layers, F32 rows on the sliding ones. A sliding
/// layer keeps a ring of `window` rows, mirrored to twice that, once the
/// context is longer than the mirrored ring (swaRingFor). The forward drops
/// the mirror where its own cache with it would not leave 1.5 GiB free, before
/// request slots copy its layout: one sequence counts the plain ring
/// (`mirrored` false), slots the mirror.
fn gemmaKvBytes(c: ModelConfig, context: u32, format: kv_storage.Format, mirrored: bool) !u64 {
    const global = try mul(&.{ try format.rowBytes(c.global_kv_dim), context, c.n_layers - c.swa_layer_count, 2 });
    const window: u64 = c.sliding_window_size;
    const rows: u64 = if (window == 0 or context <= 2 * window) context else if (mirrored) 2 * window else window;
    return std.math.add(u64, global, try mul(&.{ rows, c.swa_kv_dim, 4, c.swa_layer_count, 2 }));
}

/// ForwardGemma's batch scratch for `T` tokens over a `context`-position
/// cache (ensureBatch): per token the hidden, norm, o, ffn_norm and down rows,
/// q and attn_out, k and v, gate, up and GeGLU, MoE models' expert rows, F16
/// and Q8 activations; per head a score and probability for every position.
/// A prompt prefilled as one batch holds this for its length.
fn gemmaBatchBytes(c: ModelConfig, context: u32, T: u64) !u64 {
    const n_embd: u64 = c.hidden_dim;
    const q_dim: u64 = @as(u64, c.n_heads) * c.head_dim;
    const kv_dim: u64 = @max(c.swa_kv_dim, c.global_kv_dim);
    const ff: u64 = @max(c.intermediate_dim, c.shared_expert_intermediate_dim);
    const nu: u64 = @max(1, c.n_experts_used);
    var floats = 5 * n_embd + 2 * q_dim + 2 * kv_dim + 3 * ff;
    // Shared expert, router input, routed norm and output, and grouped input;
    // router logits and table; routed gate, up, GeGLU, grouped gate and up; down.
    if (c.n_experts > 0) floats += (4 + nu) * n_embd + c.n_experts + 2 * nu + 5 * nu * c.intermediate_dim + nu * n_embd;
    var bytes = try mul(&.{ T, floats, 4 });
    bytes = try std.math.add(u64, bytes, try mul(&.{ T, @max(ff, @max(q_dim, n_embd)), 2 }));
    bytes = try std.math.add(u64, bytes, try mul(&.{ T, @max(nu * c.intermediate_dim, @max(ff, @max(q_dim, n_embd))) / 32, 36 }) + wmma_act_q8_slack);
    bytes = try std.math.add(u64, bytes, try mul(&.{ c.n_heads, context, 6 }));
    if (c.n_experts > 0) bytes = try std.math.add(u64, bytes, memory_plan.densePrefillWeightScratchBytes(c.hidden_dim, @intCast(q_dim), @intCast(ff)));
    return bytes;
}

/// ForwardGemma's hipBLAS attention scratch for a whole prompt of `T` tokens
/// (blasPrefillAttention on ROCm): F16 Q, K and V rows, and F32 scores with
/// F16 probabilities for query chunks of about 16M scores.
fn gemmaBlasAttnBytes(c: ModelConfig, T: u64) !u64 {
    const q_dim: u64 = @as(u64, c.n_heads) * c.head_dim;
    const kv_dim: u64 = @max(c.swa_kv_dim, c.global_kv_dim);
    const rows = @min(T, @max(16, (16 * 1024 * 1024) / @max(1, c.n_heads * T)));
    const scores = try mul(&.{ c.n_heads, rows, T });
    return std.math.add(u64, try mul(&.{ T, q_dim + 2 * kv_dim, 2 }), try mul(&.{ scores, 6 }));
}

/// ForwardGemma's key-tiled attention scratch for a long-prefill chunk of `T`
/// tokens (ensureTiled): per query-head row F16 queries, F32 accumulator and
/// softmax state, F32 scores and F16 probabilities for 1,024 keys; F16 K and V
/// for one tile.
fn gemmaTiledBytes(c: ModelConfig, T: u64) !u64 {
    const keys = 1024;
    const global_heads: u64 = c.global_kv_dim / @max(1, c.head_dim);
    return std.math.add(u64, try mul(&.{ c.n_heads, T, @as(u64, c.head_dim) * 6 + 8 + keys * 6 }), try mul(&.{ 2, global_heads, keys, c.head_dim, 2 }));
}

/// ForwardGemma's scratch for a long prefill of `T`-token chunks over a
/// `context`-position cache: one chunk's batch and its key-tiled attention.
fn gemmaScratchBytes(c: ModelConfig, context: u32, T: u64) !u64 {
    return std.math.add(u64, try gemmaBatchBytes(c, context, T), try gemmaTiledBytes(c, T));
}

/// The long prefill's chunk where it fits the card: main's chunk, so prompts
/// whose chunk fits keep their logits. A Q8 cache starts here too, though its
/// every prompt takes the long prefill: Gemma 4 26B-A4B prefills a
/// 4,014-token prompt on Q8 at 1,849 tok/s in two 2,048-token chunks and at
/// 1,809 in one 8,192-token chunk.
pub const gemma_prefill_chunk: u32 = 2048;

/// The first chunk of ForwardGemma's long prefill for `slots` sequences of
/// `context` positions on a card of `device_bytes`: `gemma_prefill_chunk`,
/// halved down to `gemma_prefill_chunk_min` while the estimate with that
/// chunk's scratch in place of the minimum's, plus `fit_headroom_bytes`,
/// would not fit. The chunk sets every batch's GEMM shapes, so it moves the
/// logits; this makes it a function of the model, its weights, the context,
/// the slots, the K/V format and the card only, never of the memory free when
/// a prompt runs.
/// A model whose layout `estimate` does not model keeps `gemma_prefill_chunk`.
pub fn gemmaPrefillChunk(config: ModelConfig, weights: u64, context: u32, slots: u32, format: kv_storage.Format, host_embeddings: bool, device_bytes: u64) !u32 {
    if (!gemmaLayout(config)) return gemma_prefill_chunk;
    const e = try estimate(config, weights, context, slots, format, host_embeddings);
    const fixed = try std.math.add(u64, e.estimated_total_bytes - e.scratch_bytes, fit_headroom_bytes);
    var chunk = gemma_prefill_chunk;
    while (chunk > gemma_prefill_chunk_min) : (chunk = @max(gemma_prefill_chunk_min, chunk / 2)) {
        if (try std.math.add(u64, fixed, try gemmaScratchBytes(config, context, chunk)) <= device_bytes) break;
    }
    return chunk;
}

/// What ForwardGemma's prefill holds beside the estimate's weights, K/V and
/// runtime (`gemmaPrefillPlan`). Each part moves memory, and the chunk, the
/// whole-prompt limit and the weight cache also move the logits, so all of
/// them come from the estimate for the card, never from the memory free.
pub const GemmaPrefillPlan = struct {
    /// The long prefill's chunk (`gemmaPrefillChunk`).
    chunk: u32,
    /// Whether one sequence's sliding rings are mirrored (logit-neutral).
    mirror: bool,
    /// Prompts of at most this many tokens prefill as one batch, whose
    /// scratch grows with the prompt; longer ones take the long prefill.
    whole_max: u32,
    /// Device bytes the prefill's F16 copies of Q8_0 weights may take.
    weight_cache_bytes: u64,
};

/// Whole prompts up to this many tokens come before the F16 weight copies in
/// `gemmaPrefillPlan`. Measured on the 26B at `-c 131072` (R9700, warm, a
/// 4,016-token prompt): one batch prefills 1.9x as fast as 2,048-token chunks
/// (3,343 vs 1,758 tok/s without copies), while all 3,137 MiB of copies gain
/// 1.3x (4,349 vs 3,343 whole). Past 8,192 tokens the copies come first, so a
/// context that holds both keeps every copy: the 26B's 131,072 keeps all of
/// them and whole prompts to 9,471 tokens.
pub const gemma_whole_first: u32 = 8192;

/// The prefill plan for `slots` sequences of `context` positions on a card of
/// `device_bytes`, in order of priority, each from what the earlier ones and
/// the 1 GiB `fit_headroom_bytes` leave:
///
/// 1. the long prefill's chunk (`gemmaPrefillChunk`), with its scratch;
/// 2. `mirror_bytes` of mirrored sliding rings for one sequence, when they
///    fit beside the chunk's scratch (request slots count theirs already);
/// 3. whole-prompt batches up to `gemma_whole_first` tokens (or `whole_start`,
///    if less);
/// 4. up to `weight_cache_want` bytes of F16 weight copies;
/// 5. longer whole-prompt batches, up to `whole_start` tokens.
///
/// A whole prompt's batch scratch and hipBLAS attention scratch must fit
/// beside a chunk's key-tiled attention scratch: each stays allocated once
/// used. A model whose layout `estimate` does not model keeps main's chunk and
/// limit, the mirror and no weight cache.
pub fn gemmaPrefillPlan(config: ModelConfig, weights: u64, context: u32, slots: u32, format: kv_storage.Format, host_embeddings: bool, device_bytes: u64, mirror_bytes: u64, whole_start: u32, weight_cache_want: u64) !GemmaPrefillPlan {
    const chunk = try gemmaPrefillChunk(config, weights, context, slots, format, host_embeddings, device_bytes);
    if (!gemmaLayout(config)) return .{ .chunk = chunk, .mirror = mirror_bytes > 0, .whole_max = whole_start, .weight_cache_bytes = 0 };
    const e = try estimate(config, weights, context, slots, format, host_embeddings);
    var fixed = try std.math.add(u64, e.estimated_total_bytes - e.scratch_bytes, fit_headroom_bytes);
    const scratch = try gemmaScratchBytes(config, context, chunk);
    const mirror = mirror_bytes > 0 and try std.math.add(u64, try std.math.add(u64, fixed, scratch), mirror_bytes) <= device_bytes;
    if (mirror) fixed += mirror_bytes;
    const room = device_bytes -| fixed;
    const tiled = try gemmaTiledBytes(config, chunk);
    const first = try gemmaWholeMax(config, context, chunk, 0, @min(whole_start, gemma_whole_first), room -| tiled);
    // The copies leave the first whole prompts, and a whole prompt of the
    // chunk's length, their scratch: every prompt the long prefill takes fits
    // beside the attention scratch a shorter whole prompt leaves allocated.
    const reserved = @max(
        try std.math.add(u64, scratch, try gemmaBlasAttnBytes(config, chunk)),
        try std.math.add(u64, try gemmaWholeBytes(config, context, chunk, first), tiled),
    );
    const cache = @min(weight_cache_want, room -| reserved);
    const whole_max = try gemmaWholeMax(config, context, chunk, first, whole_start, room -| cache -| tiled);
    return .{ .chunk = chunk, .mirror = mirror, .whole_max = whole_max, .weight_cache_bytes = cache };
}

/// Bytes a whole prompt of `tokens` keeps allocated: the batch scratch of the
/// longer of it and a chunk, which a later long prompt reuses or grows, and
/// its hipBLAS attention scratch.
fn gemmaWholeBytes(config: ModelConfig, context: u32, chunk: u32, tokens: u32) !u64 {
    return std.math.add(u64, try gemmaBatchBytes(config, context, @max(tokens, chunk)), try gemmaBlasAttnBytes(config, tokens));
}

/// The longest whole prompt from `lo` (assumed to fit) to `hi` tokens whose
/// `gemmaWholeBytes` fit in `left`.
fn gemmaWholeMax(config: ModelConfig, context: u32, chunk: u32, lo_start: u32, hi_start: u32, left: u64) !u32 {
    var lo = lo_start;
    var hi = @max(lo_start, hi_start);
    while (lo < hi) {
        const mid = lo + (hi - lo + 1) / 2;
        if (try gemmaWholeBytes(config, context, chunk, mid) <= left) lo = mid else hi = mid - 1;
    }
    return lo;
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
    const kv_bytes = if (windowLayout(config))
        try std.math.mul(u64, try gemmaKvBytes(config, context, format, slots > 1), copies)
    else
        try mul(&.{ per_row, context, kv_layers, 2, copies });
    const ssm_layers = config.n_layers - decoder_kv_layers;
    const recurrent_per_layer: u64 = if (config.ssm_d_inner > 0) blk: {
        const conv_channels = try std.math.add(u64, config.ssm_d_inner, try mul(&.{ 2, config.ssm_n_group, config.ssm_d_state }));
        const conv = try mul(&.{ config.ssm_d_conv - 1, conv_channels, 4 });
        const head = config.ssm_d_inner / config.ssm_dt_rank;
        const state = try mul(&.{ config.ssm_dt_rank, head, head, 4 });
        break :blk try std.math.add(u64, conv, state);
    } else 0;
    const recurrent_bytes = try mul(&.{ recurrent_per_layer, ssm_layers, copies });
    var scratch_bytes: u64 = if (gemmaLayout(config))
        try gemmaScratchBytes(config, context, gemma_prefill_chunk_min)
    else if (scratchModelled(config))
        try hybridScratchBytes(config, if (host_embeddings) hybrid_host_embedding_chunk else hybrid_prefill_chunk, host_embeddings)
    else
        0;
    // A hybrid's NextN drafting state (ForwardCuda.ensureMtpState): every SSM
    // layer's recurrent state for each draft row, and the verify logits.
    if (scratchModelled(config) and config.n_nextn_layers > 0 and recurrent_per_layer > 0) {
        scratch_bytes = try std.math.add(u64, scratch_bytes, try mul(&.{ hybrid_mtp_draft_rows, recurrent_per_layer, ssm_layers }));
        scratch_bytes = try std.math.add(u64, scratch_bytes, try mul(&.{ hybrid_mtp_verify_rows, config.vocab_size, 4 }));
    }
    // A visible reserve, rather than treating weights + KV as the entire
    // runtime. Actual lazy scratch, optional caches and JIT costs can be
    // larger; Gemma 4's is measured (`gemma_runtime_bytes`).
    const reserve: u64 = if (gemmaLayout(config)) gemma_runtime_bytes else 256 * 1024 * 1024;
    var total = try std.math.add(u64, try std.math.add(u64, weights, kv_bytes), try std.math.add(u64, recurrent_bytes, reserve));
    total = try std.math.add(u64, total, scratch_bytes);
    return .{ .weights_bytes = weights, .kv_bytes = kv_bytes, .recurrent_bytes = recurrent_bytes, .scratch_bytes = scratch_bytes, .runtime_reserve_bytes = reserve, .estimated_total_bytes = total, .context_length = context, .slots = slots };
}

/// `estimate` for Qwen4 request slots whose conversations share the device
/// memory of `tokens` positions (compute/slot_pool.zig), each up to `context`.
pub fn estimateSharedSlots(config: ModelConfig, weights: u64, context: u32, slots: u32, tokens: u32) !Estimate {
    const kv = try estimate(config, weights, tokens, 1, .q8, false);
    var e = try estimate(config, weights, tokens, slots, .q8, false);
    e.estimated_total_bytes = e.estimated_total_bytes - e.kv_bytes + kv.kv_bytes;
    e.kv_bytes = kv.kv_bytes;
    e.context_length = context;
    return e;
}

/// The scratch of a `T`-token prompt chunk with host-resident input embeddings.
pub fn hostChunkBytes(c: ModelConfig, T: u64) !u64 {
    return hybridScratchBytes(c, T, true);
}

/// The hybrid Qwen forward's largest scratch: one prefill batch of `T` tokens
/// (ForwardCuda.allocBatch) and the larger of its two tiled attention scratches
/// for those rows (allocF32AttentionScratch, q8BlasAttention, 1,024 keys a
/// tile). Neither grows with the context. With `host_embeddings` the batch has
/// no F16 weight buffer, its blocks share their buffers' memory, and attention
/// takes only the first scratch.
fn hybridScratchBytes(c: ModelConfig, T: u64, host_embeddings: bool) !u64 {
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
    // attn_out, k and v; qkv and conv_out, z, delta_out and ssm_gn, alpha and
    // beta; gate, up and swiglu.
    const attention = 5 * q_dim + 2 * kv_dim;
    const ssm = 2 * conv + 3 * d_inner + 2 * @as(u64, c.ssm_dt_rank);
    const ffn = 3 * max_ff;
    const floats = 4 * n_embd + if (host_embeddings) @max(attention, @max(ssm, ffn)) else attention + ssm + ffn;
    var bytes = try mul(&.{ T, floats, 4 });
    bytes = try std.math.add(u64, bytes, try mul(&.{ T, max_k, 2 })); // act_f16
    bytes = try std.math.add(u64, bytes, try mul(&.{ T, @max(max_k, nu * n_ff) / 32, 36 }) + wmma_act_q8_slack); // act_q8
    if (!host_embeddings) {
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
    if (host_embeddings) return std.math.add(u64, bytes, f32_attention);
    // Q8 cache: F32 queries and accumulator, F32 scores, F32 key and value
    // tiles per query head.
    const q8_attention = try std.math.add(u64, try mul(&.{ rows, @as(u64, c.head_dim) * 8 + 8 + keys * 4 }), try mul(&.{ 2, c.n_heads, keys, c.head_dim, 4 }));
    return std.math.add(u64, bytes, @max(f32_attention, q8_attention));
}

/// Steps an automatically sized context takes below a model's default.
pub const fit_granule: u32 = 4096;

/// Device memory `fitContext` leaves beyond the estimate: the HIP runtime's
/// own allocations, BLAS workspaces, code objects loaded at first use, and
/// the estimate's own error. Gemma 4's estimate counts its measured runtime
/// (`gemma_runtime_bytes`), so for it this is all margin.
pub const fit_headroom_bytes: u64 = 1024 * 1024 * 1024;

/// The device memory a Gemma 4 server holds beyond its weights, its K/V and
/// the long prefill's scratch (`estimate`'s reserve for Gemma): the HIP
/// runtime, code objects and kernel scratch, BLAS workspaces, the decode
/// scratch, and the 62 MiB the driver holds with no process. Measured on the
/// R9700 (ROCm 10.2) as the peak device memory in use, less those, while
/// Gemma 4 31B served 4,096- and 32,000-token prompts at 262,144 tokens: 946
/// MiB with 256-token chunks, 976 with 512 and 933 with 1,024.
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

/// The smallest card that holds all of Qwen4 35B-A3B's experts.
const qwen4_full_card_bytes: u64 = 28 * 1024 * 1024 * 1024;

/// Muse Glimmer's 15.7 GB file leaves a smaller card no room for F32 K/V of
/// more than muse_small_card_f32_context positions.
const muse_full_card_bytes: u64 = 18 * 1024 * 1024 * 1024;

/// The longest context whose 13 global layers keep F32 K/V in Muse Glimmer on
/// a 16 GB card: 832 MiB, in which Q8 holds 116,000 positions.
pub const muse_small_card_f32_context: u32 = 32768;

/// Whether the ROCm forward of `arch` reads a Q8 cache on a card of
/// `device_bytes` (0: unknown): kv_storage.rocmQ8Architecture, and Muse
/// Glimmer on a 16 GB card.
pub fn readsQ8(arch: @import("../model/config.zig").Architecture, device_bytes: u64) bool {
    return kv_storage.rocmQ8Architecture(arch) or
        (arch == .muse_glimmer and device_bytes > 0 and device_bytes < muse_full_card_bytes);
}

/// The K/V format `slots` sequences of `context` positions take: `kv_raw`
/// (ZINC_KV_CACHE) when set; else, where the context picks it (`auto_q8`),
/// Q8 past kv_storage.f32_max_context, except that Gemma 4 keeps F32 there
/// while its one-sequence F32 cache fits the card (`gemmaKeepsF32`), as
/// ForwardGemma decides it without a plan. Qwen4 takes Q8 at any context on a
/// card below `qwen4_full_card_bytes`, where F32 would push more experts off it,
/// and Muse Glimmer past `muse_small_card_f32_context` on a 16 GB card, else F32.
/// A Qwen 3.5-3.8 hybrid takes Q8 at a shorter context too where one
/// sequence's plan with the F32 cache leaves less than `fit_headroom_bytes` of
/// the card (`host_embeddings` as in `estimate`): that cache starts, but leaves
/// a prompt no memory to be read in batches.
pub fn resolveFormat(config: ModelConfig, weights: u64, context: u32, kv_raw: ?[]const u8, auto_q8: bool, host_embeddings: bool, device_bytes: u64) !kv_storage.Format {
    const format = try kv_storage.Format.resolve(kv_raw, auto_q8, context);
    if (kv_raw == null and config.architecture == .muse_glimmer)
        return if (auto_q8 and readsQ8(.muse_glimmer, device_bytes) and context > muse_small_card_f32_context) .q8 else .f32;
    if (kv_raw == null and auto_q8 and config.architecture == .qwen4 and device_bytes < qwen4_full_card_bytes) return .q8;
    if (kv_raw == null and auto_q8 and format == .f32 and kv_storage.isHybrid(config.architecture)) {
        const planned = try estimate(config, weights, context, 1, .f32, host_embeddings);
        return if (planned.estimated_total_bytes +| fit_headroom_bytes <= device_bytes) .f32 else .q8;
    }
    if (format != .q8 or kv_raw != null or !gemmaLayout(config)) return format;
    return if (gemmaKeepsF32(weights, try gemmaKvBytes(config, context, .f32, false), device_bytes)) .f32 else .q8;
}

pub const Fit = struct {
    context: u32,
    format: kv_storage.Format,
    estimate: Estimate,
};

/// The largest context for `slots` request slots, `ceiling` or a multiple of
/// `fit_granule` below it, whose estimate plus `fit_headroom_bytes` fits in
/// `device_bytes`, with the KV format that context resolves to from `kv_raw`
/// (ZINC_KV_CACHE) and `auto_q8` (resolveFormat). Contexts are
/// tried from the top: past the F32 limit the Q8 cache can fit a longer
/// context than F32 fits below it. Null when the forward's memory is not
/// modelled (`scratchModelled`) or not even `fit_granule` tokens fit.
pub fn fitContext(config: ModelConfig, weights: u64, ceiling: u32, slots: u32, host_embeddings: bool, kv_raw: ?[]const u8, auto_q8: bool, device_bytes: u64) !?Fit {
    if (!scratchModelled(config) or ceiling < fit_granule) return null;
    var context = ceiling;
    while (context >= fit_granule) {
        const format = try resolveFormat(config, weights, context, kv_raw, auto_q8, host_embeddings, device_bytes);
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

/// Device memory the ROCm forward keeps free beside its prompt scratch while it
/// fits that: hipBLASLt loads a GEMM's kernels at its first call and needs
/// memory for them.
pub const runtime_headroom_bytes: u64 = 64 * 1024 * 1024;

/// What the queues and hipBLAS take of a 16 GB card until a model's weights are
/// resident (RX 9070 XT, ROCm 10.2), for a plan made before they do. The loader
/// opens them without a scratch reserve there (rocm_open_small).
pub const loaded_runtime_bytes: u64 = 152 * 1024 * 1024;

/// Steps of a default context that is fitted to a card with its weights: the
/// keys of one prompt-attention tile.
const loaded_fit_granule: u32 = 1024;

const LoadedCard = @import("../cuda/loaded_card.zig").LoadedCard;

/// What a default context leaves for a desktop. It takes more as windows open,
/// and where it finds none the driver moves the whole model to system memory:
/// replies stall for seconds.
fn desktopRoom(card: LoadedCard) u64 {
    return if (card.hasDesktop()) qwen4_fit_headroom_bytes else 0;
}

/// The default context of a hybrid whose weights fill the card (RocmWeightPlacement
/// `host_embeddings`: Qwen 3.8 27B on 16 GB) once they are resident: the most up
/// to `ceiling` whose state fits beside prompt chunks of half their size and a
/// desktop's room, and never less than `planned`. Chunks of 112 tokens read 965
/// tokens/s where 224 read 1,217; the context is worth more.
pub fn fitLoadedHybridContext(config: ModelConfig, planned: u32, ceiling: u32, kv_raw: ?[]const u8, card: LoadedCard) !u32 {
    // The scratch, runtime_headroom_bytes, ZINC's kernels and the decode scratch.
    const fixed = try hybridScratchBytes(config, hybrid_host_embedding_chunk / 2, true) + runtime_headroom_bytes + 34 * 1024 * 1024 + desktopRoom(card);
    var context = ceiling / loaded_fit_granule * loaded_fit_granule;
    while (context > planned) : (context -= loaded_fit_granule) {
        const e = try estimate(config, 0, context, 1, try kv_storage.Format.resolve(kv_raw orelse "q8", true, context), true);
        if (e.kv_bytes + e.recurrent_bytes + fixed <= card.unused) return context;
    }
    return planned;
}

/// What Inkling's engine allocates once its weights are resident, beside its
/// caches and prompt partials and with 64-token prompt chunks: 221 MiB on an
/// RX 9070 XT (ROCm 10.2), rounded up. The HIP runtime has its memory by then.
const inkling_loaded_bytes: u64 = 240 * 1024 * 1024;

/// The scratch of a wider prompt chunk, for each token past the 64
/// (forward_inkling.zig Scratch: 34 MiB at 128 tokens, 237 at 512).
const inkling_chunk_token_bytes: u64 = 544 * 1024;

/// The context fitLoadedInklingContext gives before it narrows prompt chunks.
const inkling_chunk_context: u32 = 16384;

/// Inkling's default context once its weights are resident, where the plan made
/// from the card's size alone (fitInklingContext) stays below `ceiling`: the
/// most that leaves qwen4_fit_headroom_bytes of `unused`, the device memory no
/// program holds, and never less than `planned`. That is a desktop's room too.
/// Prompts read twice as fast in chunks of 512 tokens as in chunks of 64, so
/// those keep room beside a context of inkling_chunk_context tokens; below it
/// the context comes first.
pub fn fitLoadedInklingContext(layout: inkling.Layout, planned: u32, ceiling: u32, unused: u64) u32 {
    var best = planned;
    for ([_]u64{ 512, 256, 128, 64 }) |chunk| {
        const fixed = inkling_loaded_bytes + (chunk - 64) * inkling_chunk_token_bytes + qwen4_fit_headroom_bytes;
        var context = ceiling / loaded_fit_granule * loaded_fit_granule;
        while (context > best and layout.contextBytes(context) + fixed > unused) context -= loaded_fit_granule;
        best = @max(best, context);
        if (best >= inkling_chunk_context) break;
    }
    return best;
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

/// Bytes a context token takes in Qwen4's block-sparse attention beside its
/// K/V: 704 of pooled indexer keys (128 half-precision values per 4-token
/// block in each of 11 layers), the rest block scores, masks and tile lists.
/// With the Q8 cache a token takes 13,696 in all, the slope of the memory in
/// use after loading at 262,144, 393,216 and 524,288 tokens (R9700, ROCm 10.2).
pub const qwen4_qsa_token_bytes: u64 = 1024;

/// What a one-slot Qwen4 server takes beyond its weights and what grows with
/// the context: the HIP runtime, kernels, the 2,048-token prefill batch, MTP,
/// the LM head's small copy, the raw indexer keys' ring and the prompt
/// checkpoint. The same three measurements give 3,003 MiB each, rounded up.
pub const qwen4_runtime_bytes: u64 = 3 * 1024 * 1024 * 1024;

/// What a block drafter's weights, keys, values and scratch add to it with
/// `slots` request slots (compute/qwen4_dflash.zig, `ZINC_DFLASH`): each has
/// keys and values of its own.
pub fn qwen4DrafterBytes(slots: u32) u64 {
    return (187 + 21 * @as(u64, slots)) * 1024 * 1024;
}

/// What each request slot after the first adds to both, without its part of a
/// drafter: its recurrent state, that state's rings and its prompt checkpoint.
/// Eight slots took 1,178 MiB more than one, 147 of them their drafter's.
pub const qwen4_slot_bytes: u64 = 148 * 1024 * 1024;

/// Device memory `fitQwen4Context` leaves beyond the measured need. Smaller
/// than fit_headroom_bytes: the need is measured after everything a request
/// requires is allocated, and only the optional F16 weight cache comes later.
pub const qwen4_fit_headroom_bytes: u64 = 256 * 1024 * 1024;

/// The largest one-slot Qwen4 context, `ceiling` or a multiple of fit_granule
/// below it, whose K/V, sparse-attention state and runtime fit `free_bytes`,
/// the device memory left once the weights are resident (an attached NextN
/// sidecar's too: `config.n_nextn_layers`). Each context takes the K/V format
/// it resolves to on a card of `device_bytes` (resolveFormat). Null when not
/// even fit_granule tokens fit.
pub fn fitQwen4Context(config: ModelConfig, ceiling: u32, kv_raw: ?[]const u8, free_bytes: u64, device_bytes: u64) !?u32 {
    var context = ceiling;
    while (context >= fit_granule) {
        const format = try resolveFormat(config, 0, context, kv_raw, true, false, device_bytes);
        const kv_bytes = (try estimate(config, 0, context, 1, format, false)).kv_bytes;
        const need = kv_bytes +| qwen4_qsa_token_bytes * context +| qwen4_runtime_bytes +| qwen4_fit_headroom_bytes;
        if (need <= free_bytes) return context;
        context = if (context % fit_granule != 0) context / fit_granule * fit_granule else context - fit_granule;
    }
    return null;
}

/// Most context tokens whose K/V a split Qwen4 cache keeps in device memory.
/// More would fit a 32 GB card, but a 1,048,576-token server then has room for
/// 2,235 MiB of the F16 copies its prompts use, and with this many for all of
/// them. On the R9700 it read 863,706 tokens in 104.8 s with 393,216 on the
/// card and in 105.4 s with this many, and shorter prompts want the copies.
pub const qwen4_split_device_tokens: u32 = 262144;

/// A split cache's device part is a multiple of this: paged_rows.step.
pub const qwen4_split_granule: u32 = 16384;

/// System memory a split cache must leave available to the rest of the host.
pub const qwen4_split_host_reserve_bytes: u64 = 4 * 1024 * 1024 * 1024;

/// Where a one-slot Qwen4 server keeps the Q8 K/V of its context tokens.
pub const Qwen4KvSplit = struct {
    /// The first tokens, in device memory: the whole context unless it is split.
    device_tokens: u32,
    /// System memory for the K/V of the others.
    host_bytes: u64,
};

/// The split of `context` tokens' Q8 K/V that keeps `device_tokens` of them on
/// the device.
pub fn qwen4KvSplit(config: ModelConfig, context: u32, device_tokens: u32) !Qwen4KvSplit {
    return .{ .device_tokens = device_tokens, .host_bytes = try qwen4KvTokenBytes(config) * (context - device_tokens) };
}

fn qwen4KvTokenBytes(config: ModelConfig) !u64 {
    return (try estimate(config, 0, fit_granule, 1, .q8, false)).kv_bytes / fit_granule;
}

/// Split the Q8 K/V of `context` tokens for `free_bytes` of device memory, the
/// memory left once the weights are resident. All of it stays there when it
/// fits by the need `fitQwen4Context` uses. Otherwise the first
/// `qwen4_split_device_tokens` tokens stay, or the largest multiple of
/// `qwen4_split_granule` below that which fits, and the rest goes to system
/// memory. The sparse-attention state grows with the whole context and stays on
/// the device. Null when not even one granule fits there.
pub fn splitQwen4Context(config: ModelConfig, context: u32, free_bytes: u64) !?Qwen4KvSplit {
    const other = qwen4_qsa_token_bytes * context +| qwen4_runtime_bytes +| qwen4_fit_headroom_bytes;
    const room = (free_bytes -| other) / try qwen4KvTokenBytes(config);
    if (room >= context) return try qwen4KvSplit(config, context, context);
    const device: u32 = @intCast(@min(room, qwen4_split_device_tokens) / qwen4_split_granule * qwen4_split_granule);
    return if (device == 0) null else try qwen4KvSplit(config, context, device);
}

/// Most context tokens that Qwen4's default keeps whole on the card.
pub const qwen4_whole_tokens: u32 = 393216;

/// System memory its default leaves beyond qwen4_split_host_reserve_bytes, so
/// that other programs taking some between this plan and the cache's own check
/// do not keep the server from starting.
const qwen4_default_host_margin_bytes: u64 = 1024 * 1024 * 1024;

/// A one-slot Qwen4 server's context without `-c`: `ceiling`, or as much of it
/// as there is memory for. Past `qwen4_whole_tokens` the first
/// `qwen4_split_device_tokens` tokens stay on the device and the others take
/// system memory while a conversation is that long, of which `host_available`
/// bytes are available (null: unknown). Where a split context would be no
/// longer than that, or the device part has no room, the whole context stays
/// on the device (fitQwen4Context, whose other arguments these are).
pub fn fitDefaultQwen4Context(config: ModelConfig, ceiling: u32, kv_raw: ?[]const u8, free_bytes: u64, device_bytes: u64, host_available: ?u64) !?u32 {
    const whole = try fitQwen4Context(config, @min(ceiling, qwen4_whole_tokens), kv_raw, free_bytes, device_bytes);
    if (ceiling <= qwen4_whole_tokens or try resolveFormat(config, 0, ceiling, kv_raw, true, false, device_bytes) != .q8) return whole;
    const outside = ((host_available orelse return whole) -| (qwen4_split_host_reserve_bytes + qwen4_default_host_margin_bytes)) / try qwen4KvTokenBytes(config);
    var context: u32 = @intCast(@min(ceiling, qwen4_split_device_tokens +| outside) / qwen4_split_granule * qwen4_split_granule);
    while (context > qwen4_whole_tokens) : (context -= qwen4_split_granule) {
        const split = try splitQwen4Context(config, context, free_bytes) orelse continue;
        if (split.device_tokens >= qwen4_split_device_tokens) return context;
    }
    return whole;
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

test "Muse Glimmer 1.5 takes the 16 GB placement and not a 32 GB card's" {
    var config = std.mem.zeroes(ModelConfig);
    config.architecture = .muse_glimmer;
    try std.testing.expect(RocmWeightPlacement.choose(config, 15_686_273_440, 17_095_983_104, true).host_embeddings);
    try std.testing.expect(!RocmWeightPlacement.choose(config, 15_686_273_440, 34_208_743_424, true).host_embeddings);
    // Only there does it take Q8 K/V, and only past 32,768 positions.
    try std.testing.expectEqual(kv_storage.Format.f32, try resolveFormat(config, 0, 32768, null, true, false, 17_095_983_104));
    try std.testing.expectEqual(kv_storage.Format.q8, try resolveFormat(config, 0, 36864, null, true, false, 17_095_983_104));
    try std.testing.expectEqual(kv_storage.Format.f32, try resolveFormat(config, 0, 36864, "f32", true, false, 17_095_983_104));
    try std.testing.expectEqual(kv_storage.Format.f32, try resolveFormat(config, 0, 131072, null, true, false, 34_208_743_424));
    try std.testing.expectEqual(kv_storage.Format.f32, try resolveFormat(config, 0, 131072, null, false, false, 17_095_983_104));
    try std.testing.expect(readsQ8(.muse_glimmer, 17_095_983_104) and !readsQ8(.muse_glimmer, 34_208_743_424));
    try std.testing.expect(!readsQ8(.muse_glimmer, 0));
    // 13 of its 52 layers keep the whole context, the others 2,048 rows.
    config.n_layers = 52;
    config.n_kv_heads = 2;
    config.head_dim = 128;
    config.sliding_window_size = 2048;
    config.swa_layer_count = 39;
    config.swa_kv_dim = 256;
    config.global_kv_dim = 256;
    const mib = 1024 * 1024;
    try std.testing.expectEqual(@as(u64, (832 + 156) * mib), (try estimate(config, 0, 32768, 1, .f32, true)).kv_bytes);
    try std.testing.expectEqual(@as(u64, (819 + 156) * mib), (try estimate(config, 0, 114688, 1, .q8, true)).kv_bytes);
}

test "Qwen4 moves only the expert layers a 16 GB card cannot hold" {
    const mib = 1024 * 1024;
    // Qwen4 35B-A3B Q4_K_M without its PLE table: 432 MiB of experts a layer.
    const weights = 20376 * mib;
    const experts = 40 * 432 * mib;
    try std.testing.expectEqual(@as(u32, 22), RocmWeightPlacement.hostExpertLayers(weights, experts, 40, 17_095_983_104));
    try std.testing.expectEqual(@as(u32, 0), RocmWeightPlacement.hostExpertLayers(weights, experts, 40, 0));
    try std.testing.expectEqual(@as(u32, 0), RocmWeightPlacement.hostExpertLayers(weights, experts, 40, 34_208_743_424));
    try std.testing.expectEqual(@as(u32, 40), RocmWeightPlacement.hostExpertLayers(weights, experts, 40, 1));
    // Qwen4's slices are 9/32 of a 2 MiB page: slots come in groups of 32.
    const slice = 589_824;
    try std.testing.expectEqual(@as(u32, 32), RocmWeightPlacement.expertStep(@splat(slice), 2 << 20));
    try std.testing.expectEqual(@as(u32, 5376), RocmWeightPlacement.expertSlots(@splat(slice), 10240, 5400 * 3 * slice, 2 << 20));
    try std.testing.expectEqual(@as(u32, 0), RocmWeightPlacement.expertSlots(@splat(slice), 10240, 31 * 3 * slice, 2 << 20));
    try std.testing.expectEqual(@as(u32, 10240), RocmWeightPlacement.expertSlots(@splat(slice), 10240, 32 << 30, 2 << 20));
    const tables = RocmWeightPlacement{ .host_tables = true };
    try std.testing.expect(tables.tableOnHost("output.weight") and tables.tableOnHost("token_embd.weight") and !tables.tableOnHost("output_norm.weight"));
    try std.testing.expect(!(RocmWeightPlacement{}).tableOnHost("output.weight"));
    var config = std.mem.zeroes(ModelConfig);
    config.architecture = .qwen4;
    try std.testing.expectEqual(kv_storage.Format.q8, try resolveFormat(config, weights, 65536, null, true, false, 17_095_983_104));
    try std.testing.expectEqual(kv_storage.Format.f32, try resolveFormat(config, weights, 65536, "f32", true, false, 17_095_983_104));
    try std.testing.expectEqual(kv_storage.Format.f32, try resolveFormat(config, weights, 65536, null, true, false, 34_208_743_424));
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
pub fn testHybrid(comptime size: enum { b9, b27 }, nextn: u32) ModelConfig {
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
    // weight staging, in buffers that a layer's blocks share, and keeps the
    // NextN block on the host, so inspection reports no NextN layer and nothing
    // drafts. The engine allocates these bytes for its batch, and for its
    // attention tiles these rounded up to pages.
    try std.testing.expectEqual(@as(u64, 77_344_768 + 45_524_992), (try estimate(testHybrid(.b27, 0), 15 * gib, 2048, 1, .f32, true)).scratch_bytes);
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

/// GGUF dimensions of the managed Gemma 4 31B and 26B-A4B, for the fit tests below.
fn testGemma(comptime size: enum { b31, b26 }) ModelConfig {
    var c = std.mem.zeroes(ModelConfig);
    c.architecture = .gemma;
    c.head_dim = 512;
    c.vocab_size = 262144;
    c.context_length = 262144;
    c.sliding_window_size = 1024;
    switch (size) {
        .b31 => {
            c.n_layers = 60;
            c.swa_layer_count = 50;
            c.n_heads = 32;
            c.n_kv_heads = 16;
            c.hidden_dim = 5376;
            c.intermediate_dim = 21504;
            c.swa_kv_dim = 4096;
            c.global_kv_dim = 2048;
        },
        .b26 => {
            c.n_layers = 30;
            c.swa_layer_count = 25;
            c.n_heads = 16;
            c.n_kv_heads = 8;
            c.hidden_dim = 2816;
            c.intermediate_dim = 704;
            c.shared_expert_intermediate_dim = 2112;
            c.n_experts = 128;
            c.n_experts_used = 8;
            c.swa_kv_dim = 2048;
            c.global_kv_dim = 1024;
        },
    }
    return c;
}

test "Gemma 4's cache: Q8 global layers and a sliding ring, mirrored for request slots" {
    const gib: u64 = 1024 * 1024 * 1024;
    const g31 = testGemma(.b31);
    // Ten global layers in Q8 at 262,144 positions: 11.25 GiB; fifty plain rings: 1.5625 GiB.
    try std.testing.expectEqual(gib * 45 / 4 + gib * 25 / 16, (try estimate(g31, 0, 262144, 1, .q8, false)).kv_bytes);
    // Two slots and the forward's own cache, each with the mirrored ring.
    try std.testing.expectEqual(3 * (gib * 5 + gib * 25 / 8), (try estimate(g31, 0, 32768, 2, .f32, false)).kv_bytes);
    // Up to the mirrored ring's 2,048 rows, a sliding layer keeps every position.
    try std.testing.expectEqual(@as(u64, 2048) * (10 * 2048 + 50 * 4096) * 4 * 2, (try estimate(g31, 0, 2048, 1, .f32, false)).kv_bytes);
    // Scratch is a 256-token long-prefill chunk, not the prompt.
    const scratch = (try estimate(g31, 0, 262144, 1, .q8, false)).scratch_bytes;
    try std.testing.expect(scratch > 256 * 1024 * 1024 and scratch < 320 * 1024 * 1024);
}

test "a 32 GB card fits Gemma 4 26B-A4B's 262,144 tokens and the 31B's 253,952; F32 holds less below 131,072" {
    const g31 = testGemma(.b31);
    // The 31B's estimate at 262,144 leaves 0.73 GiB of the card, less than the
    // headroom: its default is fitted a step lower (-c 262144 still runs).
    const fit = (try fitContext(g31, 18_307_897_584, 262144, 1, false, null, true, r9700_bytes)).?;
    try std.testing.expectEqual(@as(u32, 253952), fit.context);
    try std.testing.expectEqual(kv_storage.Format.q8, fit.format);
    const full = try estimate(g31, 18_307_897_584, 262144, 1, .q8, false);
    try std.testing.expect(full.estimated_total_bytes <= r9700_bytes and full.estimated_total_bytes + fit_headroom_bytes > r9700_bytes);
    // Gemma's reserve is the runtime measured on the R9700.
    try std.testing.expectEqual(gemma_runtime_bytes, full.runtime_reserve_bytes);
    // -c 131,072 keeps F32, whose ten global layers would need 20 GiB: 69,632 fit.
    try std.testing.expectEqual(@as(u32, 69632), (try fitContext(g31, 18_307_897_584, 131072, 1, false, null, true, r9700_bytes)).?.context);
    // Four request slots keep F32 with five mirrored ring sets (15.6 GiB): none fit.
    try std.testing.expectEqual(@as(?Fit, null), try fitContext(g31, 18_307_897_584, 262144, 4, false, null, false, r9700_bytes));
    const g26 = (try fitContext(testGemma(.b26), 16_868_236_288, 262144, 1, false, null, true, r9700_bytes)).?;
    try std.testing.expectEqual(@as(u32, 262144), g26.context);
    // F32 holds the 26B's 131,072.
    const g26_f32 = (try fitContext(testGemma(.b26), 16_868_236_288, 131072, 1, false, null, true, r9700_bytes)).?;
    try std.testing.expectEqual(@as(u32, 131072), g26_f32.context);
    try std.testing.expectEqual(kv_storage.Format.f32, g26_f32.format);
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

test "a hybrid takes Q8 at a shorter context where the F32 cache leaves no headroom" {
    const nine = testHybrid(.b9, 0);
    const q38 = testHybrid(.b27, 1);
    const Case = struct { config: ModelConfig, weights: u64, context: u32, small: bool, card: u64, format: kv_storage.Format };
    for ([_]Case{
        // The most F32 tokens each card plans beside the weights, and the next step.
        .{ .config = nine, .weights = 5_680_522_464, .context = 110592, .small = false, .card = rdna4_16gb_bytes, .format = .f32 },
        .{ .config = nine, .weights = 5_680_522_464, .context = 114688, .small = false, .card = rdna4_16gb_bytes, .format = .q8 },
        .{ .config = nine, .weights = 5_680_522_464, .context = 131072, .small = false, .card = r9700_bytes, .format = .f32 },
        .{ .config = q38, .weights = 17_106_775_008, .context = 77824, .small = false, .card = r9700_bytes, .format = .f32 },
        .{ .config = q38, .weights = 17_106_775_008, .context = 81920, .small = false, .card = r9700_bytes, .format = .q8 },
        // The 27B fills a 16 GB card with its embeddings in system memory.
        .{ .config = q38, .weights = 16_090_000_000, .context = 2048, .small = true, .card = rdna4_16gb_bytes, .format = .q8 },
    }) |c| {
        try std.testing.expectEqual(c.format, try resolveFormat(c.config, c.weights, c.context, null, true, c.small, c.card));
        // Asked-for formats and request slots (no `auto_q8`) stay as they are.
        try std.testing.expectEqual(kv_storage.Format.f32, try resolveFormat(c.config, c.weights, c.context, "f32", true, c.small, c.card));
        try std.testing.expectEqual(kv_storage.Format.f32, try resolveFormat(c.config, c.weights, c.context, null, false, c.small, c.card));
    }
    // So a long context fits where F32 would stop: the 27B on a 24 GB card.
    const card24 = 24 * 1024 * 1024 * 1024 - 32 * 1024 * 1024;
    const fit = (try fitContext(q38, 17_106_775_008, 262144, 1, false, null, true, card24)).?;
    try std.testing.expectEqual(kv_storage.Format.q8, fit.format);
    try std.testing.expect(fit.context > 2 * (try fitContext(q38, 17_106_775_008, 262144, 1, false, "f32", true, card24)).?.context);
}

test "the default context of a hybrid that fills its card takes the memory its loaded weights leave" {
    const q38 = testHybrid(.b27, 0);
    const mib: u64 = 1024 * 1024;
    for ([_]struct { unused: u64, others: u64 = 100, context: u32 }{
        // An RX 9070 XT with a 4K text console, without, and with another program.
        .{ .unused = 715, .context = 11264 },
        .{ .unused = 751, .others = 64, .context = 12288 },
        .{ .unused = 515, .context = 5120 },
        .{ .unused = 420, .context = 3072 },
        .{ .unused = 0, .context = 2048 },
        // A desktop keeps room for its windows.
        .{ .unused = 715 - 60, .others = 160, .context = 9216 },
        .{ .unused = 715 - 61, .others = 161, .context = 2048 },
        .{ .unused = 715 - 350, .others = 450, .context = 2048 },
        .{ .unused = 715 + 256, .others = 450, .context = 11264 },
    }) |c| try std.testing.expectEqual(c.context, try fitLoadedHybridContext(q38, 2048, 262144, null, .{ .unused = c.unused * mib, .others = c.others * mib }));
    // An F32 cache holds less in the same memory, and no context passes the ceiling.
    try std.testing.expectEqual(@as(u32, 3072), try fitLoadedHybridContext(q38, 2048, 262144, "f32", .{ .unused = 715 * mib }));
    try std.testing.expectEqual(@as(u32, 8192), try fitLoadedHybridContext(q38, 2048, 8192, null, .{ .unused = 715 * mib }));
    // The plan before the weights load sees the same memory.
    const idle = 16204 * mib;
    try std.testing.expectEqual(@as(u32, 11264), try fitLoadedHybridContext(q38, 2048, 262144, null, .{ .unused = idle - 16_091_095_040 - loaded_runtime_bytes }));
}

test "context fitting tries the ceiling, then 4,096-token steps, and skips unmodelled forwards" {
    const nine = testHybrid(.b9, 0);
    // A ceiling between steps is tried as is when it fits.
    try std.testing.expectEqual(@as(u32, 200000), (try fitContext(nine, 5_680_522_464, 200000, 1, false, null, true, rdna4_16gb_bytes)).?.context);
    // When it does not, the next context is the step below it.
    const tight = (try fitContext(nine, 5_680_522_464, 130000, 1, false, "f32", true, rdna4_16gb_bytes)).?;
    try std.testing.expectEqual(@as(u32, 110592), tight.context);
    try std.testing.expectEqual(@as(u32, 0), tight.context % fit_granule);
    try std.testing.expectEqual(@as(?Fit, null), try fitContext(nine, 5_680_522_464, 2048, 1, false, null, true, r9700_bytes));
    try std.testing.expectEqual(@as(?Fit, null), try fitContext(nine, 20 * 1024 * 1024 * 1024, 262144, 1, false, null, true, rdna4_16gb_bytes));
    var qwen4 = nine;
    qwen4.architecture = .qwen4;
    try std.testing.expectEqual(@as(?Fit, null), try fitContext(qwen4, 1000, 262144, 1, false, null, true, r9700_bytes));
    try std.testing.expectError(error.InvalidKvCacheFormat, fitContext(nine, 1000, 262144, 1, false, "q4", true, r9700_bytes));
}

/// Whether a Qwen4 server has the memory for `slots` request slots of `context`
/// tokens each, whose conversations share the device memory of
/// `qwen4_split_device_tokens` (compute/slot_pool.zig): that and their states in
/// `free_bytes`, the device memory left once the weights are resident, and in
/// `host_available`, the system's (null: unknown), the rest of one conversation
/// that takes its whole context.
pub fn qwen4SlotsFit(config: ModelConfig, context: u32, slots: u32, free_bytes: u64, host_available: ?u64) !bool {
    const token = try qwen4KvTokenBytes(config);
    const device = token * qwen4_split_device_tokens +| qwen4_qsa_token_bytes * context +| qwen4_runtime_bytes +|
        qwen4_slot_bytes * (slots - 1) +| qwen4_fit_headroom_bytes;
    if (device > free_bytes) return false;
    const outside = token * (context -| qwen4_split_device_tokens);
    return outside == 0 or outside +| qwen4_split_host_reserve_bytes +| qwen4_default_host_margin_bytes <= host_available orelse return false;
}

test "Qwen4's request slots count the memory they share once" {
    var q4 = testHybrid(.b9, 1);
    q4.architecture = .qwen4;
    q4.n_layers = 40;
    q4.n_kv_heads = 2;
    const one = try estimate(q4, 1000, 262144, 1, .q8, false);
    for ([_]u32{ 2, 8 }) |n| for ([_]u32{ 262144, 1048576 }) |context| {
        const e = try estimateSharedSlots(q4, 1000, context, n, 262144);
        try std.testing.expectEqual(one.kv_bytes, e.kv_bytes);
        try std.testing.expectEqual(context, e.context_length);
        try std.testing.expectEqual(n, e.slots);
        // Every slot has its own recurrent state.
        try std.testing.expectEqual(one.recurrent_bytes * (n + 1), e.recurrent_bytes);
        try std.testing.expectEqual(e.weights_bytes + e.kv_bytes + e.recurrent_bytes + e.scratch_bytes + e.runtime_reserve_bytes, e.estimated_total_bytes);
    };
}

test "Qwen4's default context is lowered to the memory free beside its weights" {
    const gib: u64 = 1024 * 1024 * 1024;
    var q4 = testHybrid(.b9, 1);
    q4.architecture = .qwen4;
    q4.n_layers = 40;
    q4.n_kv_heads = 2;
    // Ten attention layers and the NextN block: 12,672 bytes a token in Q8.
    try std.testing.expectEqual(@as(u64, 12672 * 393216), (try estimate(q4, 0, 393216, 1, .q8, false)).kv_bytes);
    // An idle R9700 beside the managed weights and their sidecar's NextN
    // block, then beside the fine-tunes, whose files hold theirs: both keep
    // 393,216.
    const idle = r9700_bytes - gib / 4;
    const managed = idle - 21_366_575_616 - 915_168_256;
    const fine_tune = idle - 23_653_322_240;
    for ([_]u64{ managed, fine_tune }) |free|
        try std.testing.expectEqual(@as(?u32, 393216), try fitQwen4Context(q4, 393216, null, free, 32 * gib));
    // Another process holding 2 GiB costs only the fine-tunes context, 4 GiB both.
    try std.testing.expectEqual(@as(?u32, 393216), try fitQwen4Context(q4, 393216, null, managed - 2 * gib, 32 * gib));
    try std.testing.expectEqual(@as(?u32, 335872), try fitQwen4Context(q4, 393216, null, fine_tune - 2 * gib, 32 * gib));
    try std.testing.expectEqual(@as(?u32, 282624), try fitQwen4Context(q4, 393216, null, managed - 4 * gib, 32 * gib));
    // Below 135,168 tokens the format is F32 again, at 3.4 times the memory a token.
    try std.testing.expectEqual(@as(?u32, 135168), try fitQwen4Context(q4, 393216, null, 5 * gib, 32 * gib));
    try std.testing.expectEqual(@as(?u32, 36864), try fitQwen4Context(q4, 393216, null, 5 * gib - gib / 8, 32 * gib));
    // ZINC_KV_CACHE=f32 is sized as F32 at any context.
    try std.testing.expectEqual(@as(?u32, 176128), try fitQwen4Context(q4, 393216, "f32", managed, 32 * gib));
    try std.testing.expectEqual(@as(?u32, null), try fitQwen4Context(q4, 393216, null, 3 * gib, 32 * gib));
    // A 16 GB card's cache is Q8 at any context: 4,690 MiB free beside the
    // layers it holds (RX 9070 XT) fit 102,400 tokens, not the 32,768 of F32.
    try std.testing.expectEqual(@as(?u32, 102400), try fitQwen4Context(q4, 393216, null, 4690 * 1024 * 1024, 16 * gib));
    try std.testing.expectError(error.InvalidKvCacheFormat, fitQwen4Context(q4, 393216, "q4", managed, 32 * gib));
}

test "Qwen4's default context grows past the card by the system memory available" {
    const gib: u64 = 1024 * 1024 * 1024;
    var q4 = testHybrid(.b9, 1);
    q4.architecture = .qwen4;
    q4.n_layers = 40;
    q4.n_kv_heads = 2;
    const managed = r9700_bytes - gib / 4 - 21_366_575_616 - 915_168_256;
    const fine_tune = r9700_bytes - gib / 4 - 23_653_322_240;
    const Case = struct { free: u64, host: ?u64, context: u32 };
    for ([_]Case{
        .{ .free = managed, .host = 15 * gib, .context = 1048576 },
        .{ .free = fine_tune, .host = 15 * gib, .context = 1048576 },
        .{ .free = managed, .host = 10 * gib, .context = 671744 },
        // With too little of it, or none known, the whole K/V on the card.
        .{ .free = managed, .host = 6 * gib, .context = 393216 },
        .{ .free = managed, .host = 0, .context = 393216 },
        .{ .free = managed, .host = null, .context = 393216 },
        // Another process holds some of the card: the sparse-attention state of
        // the longest contexts no longer fits beside 262,144 tokens' K/V.
        .{ .free = managed - 2 * gib, .host = 60 * gib, .context = 1048576 },
        .{ .free = managed - 4 * gib, .host = 60 * gib, .context = 524288 },
        .{ .free = managed - 4 * gib, .host = null, .context = 282624 },
        .{ .free = 5 * gib, .host = 60 * gib, .context = 135168 },
    }) |case| {
        const context = (try fitDefaultQwen4Context(q4, 1048576, null, case.free, 32 * gib, case.host)).?;
        try std.testing.expectEqual(case.context, context);
        if (context <= qwen4_whole_tokens) continue;
        // The cache itself then finds room for both parts.
        const split = (try splitQwen4Context(q4, context, case.free)).?;
        try std.testing.expectEqual(qwen4_split_device_tokens, split.device_tokens);
        try std.testing.expect(split.host_bytes + qwen4_split_host_reserve_bytes + qwen4_default_host_margin_bytes <= case.host.?);
    }
    // Only a Q8 cache is split, and a ceiling the card holds is kept there.
    try std.testing.expectEqual(@as(?u32, 176128), try fitDefaultQwen4Context(q4, 1048576, "f32", managed, 32 * gib, 60 * gib));
    try std.testing.expectEqual(@as(?u32, 393216), try fitDefaultQwen4Context(q4, 393216, null, managed, 32 * gib, 60 * gib));
    try std.testing.expectEqual(@as(?u32, null), try fitDefaultQwen4Context(q4, 1048576, null, 3 * gib, 32 * gib, 60 * gib));
}

test "Qwen4's eight slots need little more than one, and the system memory of one conversation" {
    const gib: u64 = 1024 * 1024 * 1024;
    var q4 = testHybrid(.b9, 1);
    q4.architecture = .qwen4;
    q4.n_layers = 40;
    q4.n_kv_heads = 2;
    // An idle R9700, beside the managed weights and beside the fine-tunes.
    const managed = r9700_bytes - gib / 4 - 21_366_575_616 - 915_168_256;
    const fine_tune = r9700_bytes - gib / 4 - 23_653_322_240;
    for ([_]u64{ managed, fine_tune }) |free| {
        try std.testing.expect(try qwen4SlotsFit(q4, 1048576, 8, free, 15 * gib));
        // Whoever has less system memory gets the context that it holds.
        const context = (try fitDefaultQwen4Context(q4, 1048576, null, free, 32 * gib, 10 * gib)).?;
        try std.testing.expect(try qwen4SlotsFit(q4, context, 8, free, 10 * gib));
        try std.testing.expect(!try qwen4SlotsFit(q4, 1048576, 8, free, 10 * gib));
    }
    // One slot keeps 393,216 tokens on the card where the system has no memory
    // to spare. Shared, that card memory is for 262,144.
    try std.testing.expect(!try qwen4SlotsFit(q4, 393216, 8, managed, 6 * gib));
    try std.testing.expect(!try qwen4SlotsFit(q4, 393216, 8, managed, null));
    try std.testing.expect(try qwen4SlotsFit(q4, 262144, 8, managed, null));
    // Beside a desktop that holds 4 GiB of the card one slot still fits.
    try std.testing.expect(!try qwen4SlotsFit(q4, 262144, 8, managed - 4 * gib, 60 * gib));
    try std.testing.expect(try fitQwen4Context(q4, 262144, null, managed - 4 * gib, 32 * gib) != null);
}

test "a Qwen4 context past the card keeps its first 262,144 tokens' K/V there and the rest in system memory" {
    const gib: u64 = 1024 * 1024 * 1024;
    var q4 = testHybrid(.b9, 1);
    q4.architecture = .qwen4;
    q4.n_layers = 40;
    q4.n_kv_heads = 2;
    const managed = r9700_bytes - gib / 4 - 21_366_575_616 - 915_168_256;
    // An idle R9700 holds 524,288 tokens whole, and the trained 1,048,576 split.
    for ([_]u32{ 4096, 262144, 393216, 524288 }) |context|
        try std.testing.expectEqual(Qwen4KvSplit{ .device_tokens = context, .host_bytes = 0 }, (try splitQwen4Context(q4, context, managed)).?);
    try std.testing.expectEqual(Qwen4KvSplit{ .device_tokens = 262144, .host_bytes = 12672 * 786432 }, (try splitQwen4Context(q4, 1048576, managed)).?);
    // Whole exactly when fitQwen4Context keeps the context.
    var context: u32 = 135168;
    while (context <= 1048576) : (context += 4096) {
        const whole = (try splitQwen4Context(q4, context, managed)).?.host_bytes == 0;
        try std.testing.expectEqual(whole, (try fitQwen4Context(q4, context, null, managed, 32 * gib)).? == context);
    }
    // With less of the card free, fewer tokens stay on it, in whole steps.
    const tight = (try splitQwen4Context(q4, 1048576, managed - 4 * gib)).?;
    try std.testing.expectEqual(@as(u32, 212992), tight.device_tokens);
    try std.testing.expectEqual(@as(u64, 12672 * (1048576 - 212992)), tight.host_bytes);
    try std.testing.expectEqual(@as(?Qwen4KvSplit, null), try splitQwen4Context(q4, 1048576, 4 * gib));
}

/// The fields of Inkling 2 Mini's layout that size its context.
fn testInklingLayout() inkling.Layout {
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
    return layout;
}

test "Inkling's context fits by its caches and prompt partials" {
    const gib: u64 = 1024 * 1024 * 1024;
    const layout = testInklingLayout();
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

test "Inkling's default context takes the memory its loaded weights leave" {
    const layout = testInklingLayout();
    const mib: u64 = 1024 * 1024;
    for ([_]struct { unused: u64, context: u32 }{
        // An RX 9070 XT without a desktop, and with one of 250 MiB: room for
        // 512-token chunks beside the context.
        .{ .unused = 1850, .context = 24576 },
        .{ .unused = 1600, .context = 18432 },
        // Below 16,384 tokens the context goes before wider chunks.
        .{ .unused = 1300, .context = 16384 },
        .{ .unused = 981, .context = 8192 },
        // Never below the plan made from the card's size.
        .{ .unused = 500, .context = 4096 },
        .{ .unused = 0, .context = 4096 },
        .{ .unused = 17 * 1024, .context = 262144 },
    }) |c| try std.testing.expectEqual(c.context, fitLoadedInklingContext(layout, 4096, 262144, c.unused * mib));
    try std.testing.expectEqual(@as(u32, 12288), fitLoadedInklingContext(layout, 12288, 262144, 981 * mib));
}

test "an explicit Inkling context is refused only when its weights and caches exceed the card" {
    const gib: u64 = 1024 * 1024 * 1024;
    const layout = testInklingLayout();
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

test "Gemma 4's long-prefill chunk is a function of the estimate's inputs and the card" {
    const g31 = testGemma(.b31);
    const g26 = testGemma(.b26);
    const w31: u64 = 18_307_897_584;
    const w26: u64 = 16_868_236_288;
    const start = gemma_prefill_chunk;
    try std.testing.expectEqual(@as(u32, 2048), start);
    // Main's 2,048-token chunk is kept wherever it fits the card with the
    // headroom: the 26B at any context in either format, the 31B to 61,440
    // F32 tokens and 32,768 Q8 ones, and one 4,096-token slot of two.
    for ([_]kv_storage.Format{ .f32, .q8 }) |format| {
        for ([_]u32{ 32768, 131072, 262144 }) |ctx| try std.testing.expectEqual(start, try gemmaPrefillChunk(g26, w26, ctx, 1, format, false, r9700_bytes));
    }
    for ([_]u32{ 8192, 32768, 61440 }) |ctx| try std.testing.expectEqual(start, try gemmaPrefillChunk(g31, w31, ctx, 1, .f32, false, r9700_bytes));
    try std.testing.expectEqual(start, try gemmaPrefillChunk(g31, w31, 32768, 1, .q8, false, r9700_bytes));
    // It is lowered only where 2,048 would leave less than the headroom: the
    // 31B at 65,536 F32 (1,024), at its F32 limit of 69,632 (512), two F32
    // slots of 4,096 (1,024) or 8,192 (256), and 262,144 Q8, which leaves
    // less than the headroom at any chunk (the minimum).
    try std.testing.expectEqual(@as(u32, 1024), try gemmaPrefillChunk(g31, w31, 65536, 1, .f32, false, r9700_bytes));
    try std.testing.expectEqual(@as(u32, 512), try gemmaPrefillChunk(g31, w31, 69632, 1, .f32, false, r9700_bytes));
    try std.testing.expectEqual(@as(u32, 1024), try gemmaPrefillChunk(g31, w31, 4096, 2, .f32, false, r9700_bytes));
    try std.testing.expectEqual(@as(u32, 256), try gemmaPrefillChunk(g31, w31, 8192, 2, .f32, false, r9700_bytes));
    try std.testing.expectEqual(gemma_prefill_chunk_min, try gemmaPrefillChunk(g31, w31, 262144, 1, .q8, false, r9700_bytes));
    for ([_]u32{ 65536, 69632 }) |ctx| {
        const e = try estimate(g31, w31, ctx, 1, .f32, false);
        try std.testing.expect(e.estimated_total_bytes - e.scratch_bytes + fit_headroom_bytes + try gemmaScratchBytes(g31, ctx, start) > r9700_bytes);
    }
    // The same inputs give the same chunk: nothing else is read.
    for (0..3) |_| try std.testing.expectEqual(@as(u32, 1024), try gemmaPrefillChunk(g31, w31, 65536, 1, .f32, false, r9700_bytes));
    // Each halving is the largest whose estimate and headroom fit the card.
    const chunk = try gemmaPrefillChunk(g31, w31, 65536, 1, .f32, false, r9700_bytes);
    const e = try estimate(g31, w31, 65536, 1, .f32, false);
    const fixed = e.estimated_total_bytes - e.scratch_bytes + fit_headroom_bytes;
    try std.testing.expect(fixed + try gemmaScratchBytes(g31, 65536, chunk) <= r9700_bytes);
    try std.testing.expect(fixed + try gemmaScratchBytes(g31, 65536, 2 * chunk) > r9700_bytes);
    // It never goes below the minimum the fitted context counts.
    try std.testing.expectEqual(gemma_prefill_chunk_min, try gemmaPrefillChunk(g31, w31, 262144, 1, .q8, false, rdna4_16gb_bytes));
    // A larger card keeps main's chunk.
    try std.testing.expectEqual(start, try gemmaPrefillChunk(g31, w31, 262144, 1, .q8, false, 2 * r9700_bytes));
    // Without the sliding-window layout nothing is modelled: main's chunk.
    var unread = g31;
    unread.swa_layer_count = 0;
    try std.testing.expectEqual(start, try gemmaPrefillChunk(unread, w31, 262144, 1, .q8, false, r9700_bytes));
}

test "Gemma 4's prefill plan: the chunk, the mirror, whole prompts to 8,192 tokens, the weight cache, then longer whole prompts" {
    const g31 = testGemma(.b31);
    const g26 = testGemma(.b26);
    const w31: u64 = 18_307_897_584;
    const w26: u64 = 16_868_236_288;
    const mib: u64 = 1024 * 1024;
    // The mirrored rings' extra bytes: 25 or 50 sliding layers of 1,024 rows.
    const m26: u64 = 400 * mib;
    const m31: u64 = 1600 * mib;
    // The 26B's Q8_0 attention and shared-expert weights as F16.
    const want: u64 = 3137 * mib;
    // At 32,768 tokens the 26B holds every copy and whole prompts up to
    // 16,384 tokens; at 131,072, every copy and whole prompts to 9,471.
    const p32 = try gemmaPrefillPlan(g26, w26, 32768, 1, .f32, false, r9700_bytes, m26, 16384, want);
    try std.testing.expectEqual(GemmaPrefillPlan{ .chunk = 2048, .mirror = true, .whole_max = 16384, .weight_cache_bytes = want }, p32);
    const p131 = try gemmaPrefillPlan(g26, w26, 131072, 1, .f32, false, r9700_bytes, m26, 16384, want);
    try std.testing.expectEqual(GemmaPrefillPlan{ .chunk = 2048, .mirror = true, .whole_max = 9471, .weight_cache_bytes = want }, p131);
    // Past that, whole prompts up to 8,192 tokens come before the copies: at
    // 196,608 they take 8,193 tokens and leave the copies about 1,244 MiB; at
    // 262,144 whole prompts fit only to 5,683 tokens and leave no copy.
    const p196 = try gemmaPrefillPlan(g26, w26, 196608, 1, .f32, false, r9700_bytes, m26, 16384, want);
    try std.testing.expectEqual(@as(u32, 8193), p196.whole_max);
    try std.testing.expect(p196.weight_cache_bytes > 1200 * mib and p196.weight_cache_bytes < 1300 * mib);
    const p262 = try gemmaPrefillPlan(g26, w26, 262144, 1, .f32, false, r9700_bytes, m26, 16384, want);
    try std.testing.expectEqual(@as(u32, 2048), p262.chunk);
    try std.testing.expect(p262.mirror);
    try std.testing.expectEqual(@as(u32, 5683), p262.whole_max);
    try std.testing.expect(p262.weight_cache_bytes < mib);
    // Without copies to plan the whole-prompt limit is the same: the copies
    // never take room from whole prompts up to 8,192 tokens.
    try std.testing.expectEqual(p262.whole_max, (try gemmaPrefillPlan(g26, w26, 262144, 1, .f32, false, r9700_bytes, m26, 16384, 0)).whole_max);
    try std.testing.expect(gemma_whole_first == 8192);
    // Everything planned fits the card with the headroom, and one more
    // whole-prompt token would not.
    for ([_]u32{ 65536, 131072, 196608, 262144 }) |ctx| {
        const p = try gemmaPrefillPlan(g26, w26, ctx, 1, .f32, false, r9700_bytes, m26, 16384, want);
        const e = try estimate(g26, w26, ctx, 1, .f32, false);
        const fixed = e.estimated_total_bytes - e.scratch_bytes + fit_headroom_bytes + (if (p.mirror) m26 else 0) + p.weight_cache_bytes;
        try std.testing.expect(fixed + try gemmaScratchBytes(g26, ctx, p.chunk) <= r9700_bytes);
        const kept = fixed + try gemmaTiledBytes(g26, p.chunk);
        try std.testing.expect(kept + try gemmaBatchBytes(g26, ctx, @max(p.whole_max, p.chunk)) + try gemmaBlasAttnBytes(g26, p.whole_max) <= r9700_bytes);
        try std.testing.expect(kept + try gemmaBatchBytes(g26, ctx, @max(p.whole_max + 1, p.chunk)) + try gemmaBlasAttnBytes(g26, p.whole_max + 1) > r9700_bytes);
    }
    // The 31B has no copies to plan. At its F32 default of 69,632 it takes
    // 512-token chunks, no mirror (it would not fit beside them), and whole
    // prompts up to 642 tokens; at 8,192 tokens the mirror fits.
    try std.testing.expectEqual(GemmaPrefillPlan{ .chunk = 512, .mirror = false, .whole_max = 642, .weight_cache_bytes = 0 }, try gemmaPrefillPlan(g31, w31, 69632, 1, .f32, false, r9700_bytes, m31, 16384, 0));
    try std.testing.expectEqual(GemmaPrefillPlan{ .chunk = 2048, .mirror = false, .whole_max = 1265, .weight_cache_bytes = 0 }, try gemmaPrefillPlan(g31, w31, 61440, 1, .f32, false, r9700_bytes, m31, 16384, 0));
    try std.testing.expect((try gemmaPrefillPlan(g31, w31, 8192, 1, .f32, false, r9700_bytes, m31, 16384, 0)).mirror);
    // With Q8 at 262,144 nothing is left beside the minimum chunk. Its fitted
    // Q8 default of 253,952 also takes the minimum chunk and no mirror; the
    // whole-prompt limit goes unused there, a Q8 cache chunking every prompt.
    try std.testing.expectEqual(GemmaPrefillPlan{ .chunk = 256, .mirror = false, .whole_max = 0, .weight_cache_bytes = 0 }, try gemmaPrefillPlan(g31, w31, 262144, 1, .q8, false, r9700_bytes, m31, 16384, 0));
    const q8_default = try gemmaPrefillPlan(g31, w31, 253952, 1, .q8, false, r9700_bytes, m31, 16384, 0);
    try std.testing.expectEqual(@as(u32, 256), q8_default.chunk);
    try std.testing.expect(!q8_default.mirror);
    // The same inputs give the same plan: nothing else is read.
    for (0..3) |_| try std.testing.expectEqual(p262, try gemmaPrefillPlan(g26, w26, 262144, 1, .f32, false, r9700_bytes, m26, 16384, want));
    // Without the sliding-window layout nothing is modelled: main's chunk and
    // limit, the mirror where asked, and no copies.
    var unread = g26;
    unread.swa_layer_count = 0;
    try std.testing.expectEqual(GemmaPrefillPlan{ .chunk = 2048, .mirror = true, .whole_max = 16384, .weight_cache_bytes = 0 }, try gemmaPrefillPlan(unread, w26, 262144, 1, .f32, false, r9700_bytes, m26, 16384, want));
}
