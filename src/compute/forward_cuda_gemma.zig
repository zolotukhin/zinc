//! Shared ROCm/CUDA forward pass for Gemma and Muse Glimmer transformers.
//!
//! Separate from forward_cuda.zig's Qwen execution path. The selected native C
//! shim supplies AMD HIP or NVIDIA CUDA kernels; dense and MoE Gemma use this
//! module. Gemma 4 31B has the following per-layer geometry: sliding attention on
//! a period-6 pattern (5 SWA + 1 full), per-layer head dims (256 SWA / 512 full)
//! and KV-head counts (16 SWA / 4 full), per-head Q/K RMS norm + per-head V RMS
//! normalize, four norms per layer (pre/post attn + pre/post ffn), GeGLU FFN, a
//! learned per-layer output scale, scaled token embeddings, and a tied LM head.
//!
//! Norm convention: the gemma RMSNorm `(1 + weight)` offset is baked into the
//! GGUF weights at conversion (confirmed: attn_q_norm ≈ 1.0234), so every gemma
//! norm reuses the standard `rms_norm` kernel; V uses `rms_norm_noweight`.
//!
//! Attention scale: gemma4 sets f_attention_scale = 1.0 (no 1/sqrt(d) scaling).
//! Final-logit soft-cap is monotonic, so it does not change the greedy argmax
//! and is intentionally skipped here (correctness-first bring-up).
//!
//! @section Inference Runtime
const std = @import("std");
const host_io = @import("host_io");
const build_options = @import("build_options");
const buffer = @import("../cuda/buffer.zig");
const pipeline = @import("../cuda/pipeline.zig");
const command = @import("../cuda/command.zig");
const shim = @import("../cuda/c.zig").shim;
const gguf = @import("../model/gguf.zig");
const loader = @import("../model/loader_cuda.zig");
const memory_plan = @import("../gpu/memory_plan.zig");
const bounded_prefill = @import("bounded_prefill.zig");
const kv_storage = @import("kv_storage.zig");
const native_memory_estimate = @import("../gpu/native_memory_estimate.zig");
const rocm_memory_chunk = 224;

const log = std.log.scoped(.cuda_fwd_gemma);
const CudaBuffer = buffer.CudaBuffer;
const CudaPipeline = pipeline.CudaPipeline;
const LoadedTensor = loader.LoadedTensor;

const KERNELS_CU = @import("cuda_kernels.zig").source;
const is_rocm = std.mem.eql(u8, build_options.backend, "rocm");

// ---- kernel push-constant structs (must byte-match kernels.cu) --------------
const RmsPush = extern struct { N: u32, eps: f32 };
const RmsQ8Push = extern struct { N: u32, eps: f32, T: u32 };
const RmsResidualQ8Push = extern struct { N: u32, post_eps: f32, pre_eps: f32, T: u32 };
const DmmvPush = extern struct {
    M: u32,
    K: u32,
    a_offset: u32 = 0,
    x_offset: u32 = 0,
    y_offset: u32 = 0,
    acc_mode: u32 = 0,
};
const RopePush = extern struct {
    stride: u32,
    rope_dim: u32,
    n_heads: u32,
    position: u32,
    freq_base_bits: u32,
    attn_scale_bits: u32,
};
const GemmaAttnPush = extern struct {
    head_dim: u32,
    n_heads: u32,
    n_kv_heads: u32,
    seq_len: u32,
    scale_bits: u32,
    window: u32,
    ring: u32 = 0, // sliding-window KV ring length (see `swa_ring`); 0 = position i is row i
};
/// "No mirror row" / "no staged rows" in the push constants below.
const no_kv_row: u32 = 0xFFFFFFFF;
const GemmaAttnSoftmaxCausalPush = extern struct { head_dim: u32, n_rows: u32, row_stride: u32, q_base: u32, scale_bits: u32, window: u32 };
const GemmaAttnBatchPush = extern struct {
    head_dim: u32,
    n_heads: u32,
    n_kv_heads: u32,
    T: u32,
    scale_bits: u32,
    window: u32,
};
const RmsRopePush = extern struct { head_dim: u32, eps: f32, rope_dim: u32, position: u32, dst_offset: u32 };
const RmsKvWritePush = extern struct { head_dim: u32, eps: f32, dst_offset: u32 };
// Batched-prefill twins (grid.y = T): explicit per-token src/dst strides.
const RmsRopeBatchPush = extern struct { head_dim: u32, eps: f32, rope_dim: u32, base_position: u32, src_stride: u32, dst_stride: u32 };
const RmsKvWriteBatchPush = extern struct { head_dim: u32, eps: f32, src_stride: u32, dst_stride: u32 };
// Decode fusion: per-head Q/K rms_norm + RoPE + KV-write in one launch.
const RmsRopeQkvPush = extern struct { head_dim: u32, eps: f32, rope_dim: u32, position: u32, n_head: u32, n_kv_head: u32, kv_offset: u32, kv_offset2: u32 = no_kv_row };
// Effort 28 1c: batched-DECODE twin (grid.y = B) — per-seq position/slot from device arrays.
const RmsRopeQkvSeqPush = extern struct { head_dim: u32, eps: f32, rope_dim: u32, n_head: u32, n_kv_head: u32, slot_ctx: u32, ring: u32 = 0, mirror: u32 = 0 };
// Muse Glimmer: Q/K weighted RMSNorm, RoPE only on SWA layers, and raw V writes.
const MuseQkvPush = extern struct { head_dim: u32, eps: f32, rope_dim: u32, position: u32, n_head: u32, n_kv_head: u32, kv_offset: u32, use_rope: u32, kv_offset2: u32 = no_kv_row };
const MuseQkvBatchPush = extern struct { head_dim: u32, eps: f32, rope_dim: u32, base_position: u32, n_head: u32, n_kv_head: u32, use_rope: u32 };
const MuseQkvSeqPush = extern struct { head_dim: u32, eps: f32, rope_dim: u32, n_head: u32, n_kv_head: u32, slot_ctx: u32, use_rope: u32, write_f16: u32, ring: u32 = 0, mirror: u32 = 0 };
// slot_ctx: rows one slot holds in this layer; stage_base: first position read
// from the staged chunk rows instead of the cache.
const GemmaAttnSlotPush = extern struct { head_dim: u32, n_heads: u32, n_kv_heads: u32, slot_ctx: u32, scale_bits: u32, window: u32, ring: u32 = 0, stage_base: u32 = no_kv_row };
const GemmaKvRingStorePush = extern struct { kv_dim: u32, rows: u32, first: u32, ring: u32, mirror: u32, slot_rows: u32, slot: u32 };
const KvWritePush = extern struct { kv_dim: u32, dst_offset: u32 };
const KvWriteBatchPush = extern struct { kv_dim: u32, dst_base: u32, T: u32 };
const GemmaKvQ8RowsPush = extern struct { kv_dim: u32, slot_ctx: u32 };
const GemmaSplitPush = extern struct { head_dim: u32, n_heads: u32, n_kv_heads: u32, seq_len: u32, slot_ctx: u32, scale_bits: u32, chunk: u32, splits: u32 };
/// Split-key decode: the most partials per query head (gemma_attention_split_combine).
const split_max: u32 = 256;
/// Key-tiled attention (q8_attention_* and f32_attention_prepare_kv_f16 in kernels.cu).
const Q8BlasPush = extern struct { hd: u32, heads: u32, kv_heads: u32, rows: u32, scale: u32, sink: u32, base: u32, start: u32, keys: u32 };
/// Key-tiled attention over a sliding layer (f32_attention_prepare_kv_f16_ring, q8_attention_softmax_f16_window).
const RingBlasPush = extern struct { b: Q8BlasPush, window: u32, ring: u32, stage_base: u32 };
/// Keys per tile of the key-tiled prefill attention.
const tiled_max_keys: u32 = 1024;

/// Scratch for key-tiled prefill attention over `capacity` query rows: f16
/// queries, f32 accumulators and running max/sum, one tile's f32 scores and
/// f16 probabilities, and one tile's f16 K and V.
const TiledAttentionScratch = struct {
    capacity: u32 = 0,
    q: CudaBuffer = std.mem.zeroes(CudaBuffer),
    acc: CudaBuffer = std.mem.zeroes(CudaBuffer),
    state: CudaBuffer = std.mem.zeroes(CudaBuffer),
    scores: CudaBuffer = std.mem.zeroes(CudaBuffer),
    probabilities: CudaBuffer = std.mem.zeroes(CudaBuffer),
    k: CudaBuffer = std.mem.zeroes(CudaBuffer),
    v: CudaBuffer = std.mem.zeroes(CudaBuffer),
    /// One NaN per query head: no attention sink.
    sinks: CudaBuffer = std.mem.zeroes(CudaBuffer),

    fn deinit(self: *TiledAttentionScratch) void {
        inline for (.{ &self.q, &self.acc, &self.state, &self.scores, &self.probabilities, &self.k, &self.v, &self.sinks }) |b| buffer.freeBuffer(b);
        self.* = .{};
    }
};
const MuseAttnSoftmaxPush = extern struct { seq_len: u32, stride: u32, n_heads: u32, scale_bits: u32 };
const KvF16Push = extern struct { N: u32, offset: u32 };
const SwigluPush = extern struct { N: u32 };
const SigmoidMulPush = extern struct { N: u32 };
const F32ToF16Push = extern struct { N: u32 }; // cycle 12: activation downcast for the TC f16-A GEMM
const DequantQ4KPush = extern struct { M: u32, K: u32, a_offset: u32 = 0 }; // e26 c9: Q4_K weight → fp16 for the cuBLAS prefill GEMM
const DequantQ6KPush = extern struct { M: u32, K: u32, a_offset: u32 = 0 }; // e26 c10: Q6_K weight → fp16 for the cuBLAS prefill GEMM (ffn_down)
const DequantQ8_0Push = extern struct { M: u32, K: u32, a_offset: u32 = 0 };
const ScaleAccPush = extern struct { N: u32, scale: f32 };
const ScalarMulPush = extern struct { N: u32 };
const ArgmaxPush = extern struct { N: u32 };
const ArgmaxV2Push = extern struct { N: u32, partials: u32 };
// MoE router/combine kernels (byte-match kernels.cu).
const TopkPush = extern struct { n_experts: u32, k: u32 };
const MoeAccPush = extern struct { N: u32, n_used: u32, src_stride: u32 };
// Token-batched MoE combine (Effort 24 cycle 9): per-token strides so one launch
// (grid.y = T) does the weighted accumulate for all prompt tokens.
const MoeAccBatchPush = extern struct { N: u32, n_used: u32, src_stride: u32, a_tok_stride: u32, b_tok_stride: u32, routing_stride: u32 };
const MulVecPush = extern struct { N: u32, scale: f32 };
const MulVecBatchPush = extern struct { row: u32, total: u32, scale: f32 };
const ZeroPush = extern struct { N: u32 };
// Batched MoE expert matvec (one launch over all experts; ids read GPU-side).
const ExpertsPush = extern struct { M: u32, K: u32, slice: u32, x_stride: u32, n_used: u32, base: u32 = 0, fuse_activation: u32 = 0 };
// Token-batched routed-expert matvec (Effort 24 cycle 8): adds per-token strides
// so one launch (grid.y = T) covers all prompt tokens' routed experts.
const ExpertsBatchPush = extern struct { M: u32, K: u32, slice: u32, x_stride: u32, n_used: u32, base: u32 = 0, routing_stride: u32, x_tok_stride: u32, y_tok_stride: u32 };
// Effort 24 cycle 18: builds the expert-sorted (token,slot) work list for the
// grouped routed-expert matvecs (single-block counting sort over T*n_used items).
const BuildOrderPush = extern struct { T: u32, n_used: u32, n_experts: u32, routing_stride: u32 };
// T2 grouped Tensor-core MoE-expert GEMM glue (match kernels.cu).
const GatherOrderPush = extern struct { P: u32, K: u32, src_tok_stride: u32 };
const ScatterOrderPush = extern struct { P: u32, M: u32, dst_tok_stride: u32 };
// T2 v1: single-launch padded grouped TC GEMM (match kernels.cu).
const BuildOrderPadPush = extern struct { T: u32, n_used: u32, n_experts: u32, routing_stride: u32, max_pos: u32 };
const GroupedTCPush = extern struct { M: u32, K: u32, base: u32, gu_full: u32, dst_tok_stride: u32 };
const GroupedI8Push = extern struct { M: u32, K: u32, T: u32, base: u32, expert_stride: u32, dst_tok_stride: u32, route_stride: u32 };
const ExpertsQ8Push = extern struct { M: u32, K: u32, T: u32, slice: u32, up_base: u32, n_used: u32, routing_stride: u32, dst_tok_stride: u32, fuse_activation: u32 };
const GroupedTCDownPush = extern struct { M: u32, K: u32, slice: u32, n_used: u32, dst_tok_stride: u32 };
// Batched prefill GEMM (Effort 24): Y[T,M] = A[T,K]·W[M,K]^T over all T prompt
// tokens at once (the gemm_*_tiled_v2 kernels). Must byte-match `struct GemmPush`
// in kernels.cu. Offsets are in BYTES (the kernels shift them internally).
const GemmPush = extern struct {
    M: u32,
    K: u32,
    T: u32,
    a_offset: u32 = 0,
    x_offset: u32 = 0,
    y_offset: u32 = 0,
    acc_mode: u32 = 0,
    q8_stride: u32 = 0,
};
const QuantActPush = extern struct { K: u32, T: u32 };
// Decode fusion: fused dual Q4_K matvec (two same-input weights → two outputs in one launch).
const Dmmv2Push = extern struct { M0: u32, M1: u32, K: u32, pair_reduce: u32 = 0 };
const Dmmv3Push = extern struct { M0: u32, M1: u32, M2: u32, K: u32 };

/// Threads for the one-workgroup (single-token) norm kernels on the decode path.
/// At 256 each thread walks ~21 dependent loads per pass over a 5376-wide
/// vector (Gemma 4 31B), which made the fused norm+residual kernels 19 us each;
/// 1024 threads measured +3.8% Gemma 4 31B decode on the R9700.
/// ZINC_GEMMA_NORM_BLOCK overrides (multiple of 32, <= 1024).
// Below this many prompt tokens the per-(head, query) kernel is cheap enough.
const blas_prefill_attn_min_t: u32 = 32;
// Score scratch target for BLAS prefill attention (floats): 16M = 64 MiB.
const blas_prefill_attn_score_floats: usize = 16 * 1024 * 1024;

var gemma_norm_block_cached: u32 = 0;
fn gemmaNormBlock() u32 {
    if (gemma_norm_block_cached != 0) return gemma_norm_block_cached;
    var v: u32 = 1024;
    if (host_io.getenv("ZINC_GEMMA_NORM_BLOCK")) |raw| {
        const parsed = std.fmt.parseUnsigned(u32, std.mem.trim(u8, raw, " \t\r\n"), 10) catch 1024;
        if (parsed >= 32 and parsed <= 1024 and parsed % 32 == 0) v = parsed;
    }
    gemma_norm_block_cached = v;
    return v;
}

fn dmmvIdx(t: gguf.GGMLType) usize {
    return switch (t) {
        .q4_k => 0,
        .q5_k => 1,
        .q6_k => 2,
        .q8_0 => 3,
        .f32 => 4,
        .q5_1 => 5,
        else => 0,
    };
}

/// Per-layer geometry. gemma4 alternates 5 sliding-window layers (head_dim 256,
/// 16 KV heads, rope freq_base 1e4) with 1 full-attention layer (head_dim 512,
/// 4 KV heads, rope freq_base 1e6 + proportional rope_freqs) on a period of 6.
const LayerGeom = struct {
    is_swa: bool,
    head_dim: u32,
    n_kv_head: u32,
    q_dim: u32, // n_head * head_dim
    kv_dim: u32, // n_kv_head * head_dim
    rope_dim: u32, // == head_dim
};

const Derived = struct {
    is_muse: bool,
    n_embd: u32,
    n_ff: u32,
    n_head: u32,
    vocab: u32,
    rms_eps: f32,
    post_rms_eps: f32,
    n_layers: u32,
    sliding_window: u32,
    attn_scale: f32,
    // buffer-sizing maxima across layer types
    q_dim_max: u32,
    kv_dim_max: u32,
    head_dim_max: u32,
    // MoE (0 for the dense gemma4-31b; >0 for the gemma4-26b-a4b)
    n_experts: u32, // total routed experts (128)
    n_experts_used: u32, // top-k active experts per token (8)
    shexp_ff: u32, // shared-expert intermediate dim (2112)
    ff_buf_max: u32, // max(n_ff, shexp_ff) for FFN scratch sizing
};

const Pipelines = struct {
    rms_norm: CudaPipeline,
    rms_norm_quant_q8: CudaPipeline,
    rms_norm_noweight: CudaPipeline,
    rms_norm_residual: CudaPipeline,
    rms_norm_residual_norm_quant_q8: CudaPipeline,
    rms_norm_residual_scale: CudaPipeline,
    rms_norm_residual_norm: CudaPipeline,
    rms_norm_residual_scale_norm: CudaPipeline,
    rms_norm_rope: CudaPipeline,
    rms_norm_rope_qkv: CudaPipeline,
    rms_norm_rope_qkv_seq: CudaPipeline, // Effort 28 1c: batched-decode (grid.y=B) twin
    muse_norm_qkv: CudaPipeline,
    muse_norm_qkv_batched: CudaPipeline,
    muse_norm_qkv_seq: CudaPipeline,
    rms_norm_kvwrite: CudaPipeline,
    rms_norm_rope_batched: CudaPipeline,
    rms_norm_kvwrite_batched: CudaPipeline,
    dmmv: [6]CudaPipeline,
    dmmv_fast: [4]CudaPipeline,
    dmmv_q4k_btok: [26]CudaPipeline, // Effort 28: token-batch matvec B=2..27 (idx B-2)
    dmmv_q6k_btok: [26]CudaPipeline, // Effort 28: Q6_K small-B token-batch matvec (gemma ffn_down)
    dmmv_q5k_btok: [26]CudaPipeline, // Effort 28: Q5_K small-B token-batch matvec
    dmmv_q8_0_btok: [26]CudaPipeline, // Effort 28: Q8_0 small-B token-batch matvec
    dmmv_q4k_fast_dual: CudaPipeline, // fuse gate/up & Q/K same-input Q4_K matvecs
    dmmv_q4k_q8_fast: CudaPipeline,
    dmmv_q5k_q8_fast: CudaPipeline,
    dmmv_q6k_q8_fast: CudaPipeline,
    dmmv_q8_0_q8_fast: CudaPipeline,
    dmmv_q8_0_mrow2: CudaPipeline,
    dmmv_q8_0_fast_multi: CudaPipeline,
    dmmv_q4k_gate_up_swiglu_q8: CudaPipeline,
    dmmv_q4k_pair_q8: CudaPipeline,
    rope: CudaPipeline,
    gemma_attention: CudaPipeline,
    gemma_attention_decode_v2: CudaPipeline,
    gemma_attention_gqa2: CudaPipeline,
    gemma_attention_batched: CudaPipeline,
    gemma_attention_v2: CudaPipeline, // coalesced warp-per-key prefill attention (ZINC_ATTN_V2)
    gemma_attention_batched_seq: CudaPipeline, // Effort 28 1c: batched-decode per-seq slot attn
    gemma_attention_batched_seq_v2: CudaPipeline, // coalesced warp-per-key slot decode
    muse_attention_batched_seq_q8: CudaPipeline,
    muse_attention_softmax_inplace: CudaPipeline,
    gemma_attention_softmax_f32_inplace: CudaPipeline,
    gemma_attention_softmax_causal_f32: CudaPipeline,
    gemma_attention_softmax_causal_f16out: CudaPipeline,
    muse_kv_f32_to_f16: CudaPipeline,
    gemma_kv_ring_store: CudaPipeline,
    gemma_attention_split: CudaPipeline,
    gemma_attention_split_seq: CudaPipeline,
    /// The two above for sliding layers, whose ring is F32 beside a Q8 cache.
    gemma_attention_split_swa: CudaPipeline,
    gemma_attention_split_swa_seq: CudaPipeline,
    gemma_attention_split_combine: CudaPipeline,
    gemma_attention_split_combine_seq: CudaPipeline,
    tiled_prepare_q: CudaPipeline,
    tiled_prepare_kv: CudaPipeline,
    tiled_softmax: CudaPipeline,
    tiled_finish: CudaPipeline,
    tiled_prepare_kv_ring: CudaPipeline,
    tiled_softmax_window: CudaPipeline,
    muse_attention_split_combine_q8: CudaPipeline,
    kv_write_q8: CudaPipeline,
    kv_write_batched_q8: CudaPipeline,
    kv_q8_store_seq: CudaPipeline,
    geglu: CudaPipeline,
    swiglu: CudaPipeline,
    sigmoid_mul: CudaPipeline,
    sigmoid_mul_quant_q8: CudaPipeline,
    scale_accumulate: CudaPipeline,
    scalar_mul: CudaPipeline,
    argmax: CudaPipeline,
    argmax_partials: CudaPipeline,
    argmax_finalize: CudaPipeline,
    // MoE (compiled unconditionally; dispatched only when n_experts>0)
    softmax_topk: CudaPipeline,
    softmax_topk_batched: CudaPipeline, // gemma4-MoE prefill: top-k over all T tokens
    moe_weighted_acc: CudaPipeline,
    moe_weighted_acc_scaled: CudaPipeline, // batched MoE: folds down scale GPU-side
    moe_weighted_acc_scaled_batched: CudaPipeline, // gemma4-MoE prefill combine (all T)
    mul_vec_scaled: CudaPipeline,
    mul_vec_scaled_batched: CudaPipeline, // gemma4-MoE prefill router pre-scale (all T)
    zero_vec: CudaPipeline,
    dmmv_q4k_experts: CudaPipeline, // batched fused gate/up over all experts
    dmmv_q4k_experts_dual: CudaPipeline, // gate+up over all experts in ONE launch
    moe_combine_tail: CudaPipeline, // shared+moe → post_ffw_norm → hidden in ONE launch
    moe_norm_combine_tail: CudaPipeline, // post_ffw_norm_2 + combine fused (cycle 17)
    rms_norm_triple: CudaPipeline, // 3 MoE pre-norms off the same hidden → ONE launch
    rms_norm_residual_triple: CudaPipeline, // post-attn norm+residual + 3 MoE pre-norms → ONE launch (cycle 19)
    dmmv_q5_1_experts: CudaPipeline, // batched down over all experts
    dmmv_q4k_experts_batched: CudaPipeline, // token-batched gate/up (all T prompt tokens)
    dmmv_q5_1_experts_batched: CudaPipeline, // token-batched down (all T prompt tokens)
    // Effort 24 cycle 18: token-GROUPED routed-expert matvecs — same per-block math
    // as the _batched kernels but grid.y indexes a precomputed expert-sorted work
    // list (build_expert_order) so each expert's weight stays L2-resident across all
    // its tokens. Byte-identical output; opt-in via ZINC_BATCHED_EXPERTS_GROUPED.
    dmmv_q4k_experts_grouped: CudaPipeline,
    dmmv_q5_1_experts_grouped: CudaPipeline,
    dmmv_q4k_experts_grouped_q8_dual: CudaPipeline,
    dmmv_q5_1_experts_grouped_q8: CudaPipeline,
    dmmv_q5_1_experts_grouped_q8_m8: CudaPipeline,
    dmmv_q5_1_experts_grouped_q8_m16: CudaPipeline,
    dmmv_q5_1_experts_grouped_q8_m64: CudaPipeline,
    dmmv_q5_1_experts_grouped_q8_t4: CudaPipeline,
    dmmv_q5_1_experts_grouped_q8_t8: CudaPipeline,
    dmmv_q5_1_experts_grouped_q8_t16: CudaPipeline,
    build_expert_order: CudaPipeline, // single-block counting sort of (token,slot) by expert
    // T2: grouped Tensor-core MoE-expert GEMM (gate/up via gemm_q4k_tc over gathered tokens).
    build_expert_order_off: CudaPipeline, // sort + per-expert offsets[n_experts+1]
    gather_by_order: CudaPipeline, // gather token acts into expert-grouped order
    scatter_by_order: CudaPipeline, // scatter grouped GEMM output back to (token,slot)
    // T2 v1: single-launch padded grouped TC GEMM.
    build_expert_order_padded: CudaPipeline, // sort + pad runs to 64-tile + per-tile expert id
    build_expert_order_padded_16: CudaPipeline, // gfx12 short-prompt sort + pad runs to 16-route tiles
    build_expert_order_padded_4: CudaPipeline, // gfx12 Q5_1 down sort + pad runs to four-route reuse tiles
    build_expert_order_padded_8: CudaPipeline, // gfx12 Q5_1 down sort + pad runs to eight-route reuse tiles
    gemm_q4k_experts_grouped_tc: CudaPipeline, // one-launch grouped Tensor-core gate/up GEMM
    gemm_q4k_experts_grouped_i8: CudaPipeline, // gfx12 grouped Q4_K x Q8 expert GEMM
    gemm_q4k_experts_grouped_i8_direct: CudaPipeline, // gfx12 register-weight 64-route twin
    gemm_q4k_experts_grouped_i8_t16: CudaPipeline, // gfx12 short-prompt 16-route twin
    gemm_q4k_experts_grouped_i8_t16_direct: CudaPipeline, // gfx12 register-weight short-route twin
    gemm_q4k_experts_grouped_i8_t16_m64: CudaPipeline, // gfx12 half-shared 64-row occupancy twin
    gemm_q5_1_experts_grouped_i8: CudaPipeline, // gfx12 grouped affine Q5_1 down GEMM
    gemm_q5_1_experts_grouped_i8_t16: CudaPipeline, // gfx12 short-prompt 16-route twin
    gemm_q5_1_experts_grouped_i8_t16_direct: CudaPipeline, // gfx12 register-weight short-route twin
    gemm_q5_1_experts_grouped_tc: CudaPipeline, // one-launch grouped Tensor-core Q5_1 down GEMM
    // Effort 24: register-blocked prefill GEMMs (Q4_K / Q5_K / Q6_K / Q8_0 weights).
    gemm: [4]CudaPipeline,
    quantize_act_q8: CudaPipeline,
    gemm_q4k_wmma_i8: CudaPipeline,
    gemm_q5k_wmma_i8: CudaPipeline,
    gemm_q6k_wmma_i8: CudaPipeline,
    gemm_q4k_wmma_i8_t48: CudaPipeline,
    gemm_q5k_wmma_i8_t48: CudaPipeline,
    gemm_q6k_wmma_i8_t48: CudaPipeline,
    gemm_q4k_wmma_i8_t64: CudaPipeline,
    gemm_q5k_wmma_i8_t64: CudaPipeline,
    gemm_q6k_wmma_i8_t64: CudaPipeline,
    gemm_q4k_wmma_i8_t80: CudaPipeline,
    gemm_q5k_wmma_i8_t80: CudaPipeline,
    gemm_q6k_wmma_i8_t80: CudaPipeline,
    gemm_q8_0_wmma_i8: CudaPipeline,
    gemm_q8_0_wmma_i8_t48: CudaPipeline,
    gemm_q8_0_wmma_i8_t64: CudaPipeline,
    gemm_q8_0_wmma_i8_t64_m64: CudaPipeline,
    gemm_q8_0_wmma_i8_t64_m32: CudaPipeline,
    gemm_q8_0_wmma_i8_t80: CudaPipeline,
    gemm_q8_0_wmma_i8_t16: CudaPipeline,
    gemm_q4k_wmma_i8_t16: CudaPipeline,
    gemm_q5k_wmma_i8_t16: CudaPipeline,
    gemm_q6k_wmma_i8_t16: CudaPipeline,
    gemm_f32: CudaPipeline, // f32-weight prefill GEMM (gemma4-MoE batched router)
    // Effort 24 cycle 11: tensor-core (wmma) fp16 GEMM for Q4_K weights — the
    // dense prefill GEMMs' +2.2× lever, opt-in via ZINC_BATCHED_TC (NOT byte-
    // identical → its own token-correctness gate, never the default path).
    gemm_q4k_tc: CudaPipeline,
    // Effort 24 cycle 12: TC Q4_K GEMM reading a PRE-CONVERTED fp16 activation
    // (f32_to_f16 downcasts the activation once → halves the dominant f32-A read
    // traffic). Output byte-identical to gemm_q4k_tc. Opt-in with the TC path.
    gemm_q4k_tc_f16a: CudaPipeline,
    // Effort 24 cycle 13: same f16-A TC pattern extended to Q6_K weights (dense
    // gemma-31b's ffn_down etc.), which cycles 11/12 left on the f32 fallback.
    gemm_q6k_tc_f16a: CudaPipeline,
    // Effort 24 cycle 14: wider 128x64 M-tile variant of gemm_q4k_tc_f16a. The
    // f16-A activation is the dominant traffic and is re-read once per output
    // M-block (grid.x = M/BM); BM=128 halves grid.x → halves that read. Output is
    // byte-identical to gemm_q4k_tc_f16a (verified). NEGATIVE RESULT: the 44 KB
    // static shared caps occupancy at 1 block/SM (vs m64's 24 KB → 2 blocks/SM),
    // so the lost latency-hiding outweighs the saved A traffic — measured -11.8%
    // on gemma-31b (ABBA x2, 4090). Kept OPT-IN behind ZINC_BATCHED_TC_M128 as a
    // documented experiment; the TC path DEFAULTS to the proven 64x64 m64 kernel.
    gemm_q4k_tc_f16a_m128: CudaPipeline,
    // Effort 24 cycle 15: 8 KB-shared variant of gemm_q4k_tc_f16a — now the DEFAULT
    // Q4_K TC kernel. The prior m64 kernel's 24 KB static shared (dominated by the
    // 16 KB float Cs output stage) caps occupancy at 2 blocks/SM. This kernel reuses
    // the dead Ws+As region for a two-phase Cs output store → 8 KB total → ~3x
    // occupancy → +11.6% on gemma-31b (ABBA x2, 4090). Byte-identical to the m64
    // kernel (same wmma math; phases only reorder writes; GEN_IDS verified identical).
    // ZINC_BATCHED_TC_M64 is the A/B kill-switch back to the 24 KB m64 kernel.
    gemm_q4k_tc_f16a_lowsmem: CudaPipeline,
    // Effort 24 cycle 16: 8 KB-shared variant of gemm_q6k_tc_f16a (dense gemma-31b
    // ffn_down, idx 2) — the cycle-15 Q4_K two-phase-Cs occupancy trick extended to the
    // Q6_K dequant (prior 24 KB m64 kernel caps occupancy at 2 blocks/SM; this reuses the
    // dead Ws+As region for a two-phase Cs store → 8 KB → ~3x occupancy). Byte-identical
    // to gemm_q6k_tc_f16a (same wmma math; phases only reorder writes), but perf-NEUTRAL
    // (Q6_K is ~1/7 of the dense GEMM → below the boost floor) → kept OPT-IN via
    // ZINC_BATCHED_TC_Q6_LOWSMEM; the proven m64 gemm_q6k_tc_f16a stays the default.
    gemm_q6k_tc_f16a_lowsmem: CudaPipeline,
    // Effort 24 cycle 17: the SYNTHESIS of cycle 14 (wider 128x64 M-tile → grid.x = M/128
    // halves the dominant f16-A re-read) and cycle 15 (low-shared two-phase Cs → high
    // occupancy). Cycle 14's plain m128 was -11.8% ONLY because its 44 KB static shared
    // capped occupancy at 1 block/SM; this kernel writes the 128x64 tile in FOUR phases
    // reusing the dead Ws+As region → 12 KB static shared (vs 44 KB) → ~6 blocks/SM (same
    // as the lowsmem default), so the halved A read should now pay off. Byte-identical to
    // the m128/m64/lowsmem kernels (same wmma math; phases only reorder writes).
    gemm_q4k_tc_f16a_m128_lowsmem: CudaPipeline,
    f32_to_f16: CudaPipeline, // element-wise activation downcast for the TC f16-A path
    dequant_q4k_to_f16: CudaPipeline, // e26 c9: full Q4_K weight → fp16 for the cuBLAS prefill GEMM
    dequant_q6k_to_f16: CudaPipeline, // e26 c10: full Q6_K weight → fp16 for the cuBLAS prefill GEMM (ffn_down)
    dequant_q8_0_to_f16: CudaPipeline,
    // Cycle 21: fp16-EMITTING producers for the TC path — write the normalized /
    // GeGLU activation directly as half into act_f16 (byte-for-byte f32_to_f16 of
    // their f32 twins), dropping the per-GEMM recast launch entirely.
    rms_norm_f16: CudaPipeline,
    geglu_f16: CudaPipeline,
};

/// Per-prompt batched activation scratch (Effort 24 batched prefill). Allocated
/// lazily on the first `prefillBatched` call, sized to the prompt length T, and
/// laid out token-major ([T, dim] contiguous) so the gemm_*_tiled_v2 kernels can
/// read each weight once for all T tokens. Independent of the single-token decode
/// scratch (`hidden`/`q_buf`/… on ForwardGemma) — additive, never aliases it.
const BatchScratch = struct {
    t_cap: u32,
    positions: CudaBuffer, // absolute query positions for bounded prefill
    slots: CudaBuffer, // zero: KV descriptors already select the request slot
    hidden: CudaBuffer, // [T, n_embd] residual stream
    norm: CudaBuffer, // [T, n_embd] pre-attn / pre-ffn norm output
    q: CudaBuffer, // [T, q_dim_max]
    k: CudaBuffer, // [T, kv_dim_max]
    v: CudaBuffer, // [T, kv_dim_max]
    attn_out: CudaBuffer, // [T, q_dim_max]
    o: CudaBuffer, // [T, n_embd] O-projection
    ffn_norm: CudaBuffer, // [T, n_embd]
    gate: CudaBuffer, // [T, ff_buf_max]
    up: CudaBuffer, // [T, ff_buf_max]
    geglu: CudaBuffer, // [T, ff_buf_max]
    down: CudaBuffer, // [T, n_embd]
    shared: CudaBuffer, // [T, n_embd] gemma4-MoE shared-expert output (post_ffw_norm_1)
    // gemma4-MoE batched router (n_experts>0; size 1 on the dense model)
    router_in: CudaBuffer, // [T, n_embd] plain-RMS-normed residual × ffn_gate_inp.scale
    router_logits: CudaBuffer, // [T, n_experts] f32 router logits
    router_table: CudaBuffer, // [T, 2*n_used] u32: per-token ids then weight-bits
    // gemma4-MoE batched routed-expert FFN scratch (cycle 8; size 1 on the dense model)
    moe_norm_e: CudaBuffer, // [T, n_embd] pre_ffw_norm_2 of the residual, per token
    gate_e: CudaBuffer, // [T, n_used*ef] routed gate projection (slot-major per token)
    up_e: CudaBuffer, // [T, n_used*ef] routed up projection
    geglu_e: CudaBuffer, // [T, n_used*ef] GeGLU(gate,up)
    down_e: CudaBuffer, // [T, n_used*n_embd] routed down projection (slot-major per token)
    moe_out_e: CudaBuffer, // [T, n_embd] routed-expert weighted sum (post_ffw_norm_2), cycle 9
    expert_order: CudaBuffer, // [T*n_used] u32: (token<<16|slot) sorted by expert (cycle 18 grouped path; size 1 on dense)
    // Effort 24 cycle 12: fp16 activation scratch for the TC f16-A GEMM path
    // ([T, ff_buf_max] halves; sized to the largest activation; TC opt-in only).
    act_f16: CudaBuffer,
    act_q8: CudaBuffer, // ROCm: [T,maxK/32*36] Q8_1 activation tiles for integer WMMA
    attn_scores: CudaBuffer, // ROCm Muse decode: [n_head,max_ctx] grouped-BLAS fp32 scores
    attn_probs: CudaBuffer, // ROCm Muse decode: [n_head,max_ctx] grouped-BLAS fp16 probabilities
    // Effort 26 cycle 9: fp16 dense-weight scratch for the cuBLAS prefill GEMM
    // (dequant Q4_K [M,K] → here, then cublasGemmEx). Sized to the largest dense
    // Q4_K weight (max(ff,q_dim,n_embd)·max(n_embd,q_dim) halves). cuBLAS opt-in.
    w_f16: CudaBuffer,
    // T2 grouped Tensor-core MoE-expert GEMM scratch (size 1 on dense / when unused).
    a_grouped: CudaBuffer, // [P, n_embd] f32 token acts gathered by expert (P=T*n_used)
    yg_gate: CudaBuffer, // [P, ef] f32 grouped gate output
    yg_up: CudaBuffer, // [P, ef] f32 grouped up output
    expert_offsets: CudaBuffer, // [n_experts+1] u32 per-expert run boundaries in order[]
    // T2 v1 single-launch: padded order + per-tile expert id (size 1 when unused).
    padded_order: CudaBuffer, // [P + 64*n_experts] u32 ((token<<16|slot) or 0xFFFFFFFF)
    tile_expert: CudaBuffer, // [(P + 64*n_experts)/64] u32 (expert id per 64-tile or 0xFFFFFFFF)
};

/// The start of the last served prompt, for a next one that continues it (a
/// chat resends its history every turn). Layers that keep position p in row p
/// still hold it; a sliding layer's ring does not, once later positions wrap
/// onto its rows, so the rings are kept as this prefix left them.
const PromptCheckpoint = struct {
    tokens: std.ArrayList(u32) = .empty,
    /// Each ring layer's K, then its V, in pinned host memory.
    rings: ?[]u8 = null,
    /// The prefill chunk that reached it. Another would split the rest of the
    /// prompt, and so round it, differently from a prefill in full.
    chunk: u32 = 0,
    valid: bool = false,

    /// How many of `tokens` it saves: all it holds when they lead `tokens` and
    /// leave at least one to prefill, else none.
    fn reuse(self: *const PromptCheckpoint, tokens: []const u32, chunk: u32) usize {
        const n = self.tokens.items.len;
        if (!self.valid or self.chunk != chunk or n >= tokens.len) return 0;
        return if (std.mem.eql(u32, self.tokens.items, tokens[0..n])) n else 0;
    }

    fn deinit(self: *PromptCheckpoint, a: std.mem.Allocator) void {
        if (self.rings) |host| buffer.freeHost(host);
        self.tokens.deinit(a);
        self.* = .{};
    }
};

test "a kept prompt serves only a longer one that starts with it" {
    var held = PromptCheckpoint{ .chunk = 2, .valid = true };
    defer held.tokens.deinit(std.testing.allocator);
    try held.tokens.appendSlice(std.testing.allocator, &.{ 1, 2, 3, 4 });
    try std.testing.expectEqual(@as(usize, 4), held.reuse(&.{ 1, 2, 3, 4, 5 }, 2));
    for ([_][]const u32{ &.{ 1, 2, 3, 4 }, &.{ 1, 2, 3 }, &.{ 1, 2, 9, 4, 5 } }) |other|
        try std.testing.expectEqual(@as(usize, 0), held.reuse(other, 2));
    try std.testing.expectEqual(@as(usize, 0), held.reuse(&.{ 1, 2, 3, 4, 5 }, 4));
    held.valid = false;
    try std.testing.expectEqual(@as(usize, 0), held.reuse(&.{ 1, 2, 3, 4, 5 }, 2));
}

pub const ForwardGemma = struct {
    allocator: std.mem.Allocator,
    ctx: ?*shim.CudaCtx,
    model: *loader.Model,
    d: Derived,
    max_ctx: u32,
    geom: []LayerGeom,

    pipes: Pipelines,

    // activation scratch (device, f32)
    hidden: CudaBuffer,
    norm_buf: CudaBuffer,
    q_buf: CudaBuffer,
    k_buf: CudaBuffer,
    v_buf: CudaBuffer,
    attn_out_buf: CudaBuffer, // [q_dim_max]
    o_buf: CudaBuffer, // [n_embd] O-projection / post-attn-norm output
    ffn_norm_buf: CudaBuffer,
    gate_buf: CudaBuffer, // [ff_buf_max]
    up_buf: CudaBuffer, // [ff_buf_max]
    geglu_buf: CudaBuffer, // [ff_buf_max]
    down_buf: CudaBuffer, // [n_embd] dense; [n_used*n_embd] slot-major (MoE)
    logits_buf: CudaBuffer,
    argmax_buf: CudaBuffer,
    argmax_partial_buf: CudaBuffer,
    host_embed: []f32,
    // async decode command ring (dense path, n_experts==0): each per-block
    // command commitAsync's on the shared auto-ordered CUstream and stashes
    // here; the tail commitAndWait drains the stream and drainPending frees the
    // events. Sized for gemma-31b's ~180 ops/token (3 blocks × 60 layers). The
    // 26b MoE keeps the sync path (its router reads ids back mid-block).
    pending: [1024]command.CudaCommand = undefined,
    n_pending: u32 = 0,
    // Per-batch HIP/CUDA graph replay for serving decode. Muse currently uses
    // B=1 in the fair server suite; keeping the small per-B cache matches the
    // Qwen scheduler and leaves room for concurrent serving measurements.
    batch_graph: [9]?*shim.CudaGraph = @splat(null),
    batch_graph_on: bool = false,
    capturing: bool = false,
    lightweight_rocm_commands: bool = false,

    // MoE scratch (only used when n_experts > 0)
    shared_buf: CudaBuffer, // [n_embd] shared-expert output (post_ffw_norm_1)
    moe_norm_buf: CudaBuffer, // [n_embd] pre_ffw_norm_2 (expert input)
    moe_out_buf: CudaBuffer, // [n_embd] routed-expert weighted sum (post_ffw_norm_2)
    router_logits_buf: CudaBuffer, // [n_experts] f32 router logits
    router_out_buf: CudaBuffer, // [2*n_used] u32: ids then weight-bits
    host_router: []u32, // [2*n_used] downloaded ids + weight bits
    down_scales: []f32, // [n_layers*n_experts] per-expert ffn_down_exps scale

    // per-layer-type rope tables (host-precomputed effective inv_freq)
    inv_freq_swa: CudaBuffer, // [rope_dim_swa/2]
    inv_freq_full: CudaBuffer, // [rope_dim_full/2] (folds in rope_freqs)

    // KV cache per layer (sized by that layer's kv_dim)
    kv_k: []CudaBuffer,
    kv_v: []CudaBuffer,
    /// Sliding-window KV ring. A sliding layer attends to at most
    /// `d.sliding_window` positions, so when the context is longer its cache
    /// keeps a ring of that many rows: position p lives in row p % swa_ring.
    /// 0 keeps full-length sliding caches (short contexts, or
    /// ZINC_GEMMA_SWA_RING=0). Attention reads the same keys in the same order
    /// either way, so the ring changes no result.
    swa_ring: u32 = 0,
    /// Mirror the ring: every K/V row is also written at row + swa_ring, so
    /// any window is contiguous rows and the hipBLAS decode paths read it
    /// with one strided GEMM, exactly as they read a full-length cache.
    swa_mirror: bool = false,
    /// Decode attention on a layer without a window switches to split-key
    /// (flash decoding) kernels past this many keys; at or below it the
    /// existing kernels run, so short contexts keep their results.
    /// ZINC_GEMMA_SPLIT_MIN overrides it.
    split_min: u32 = split_min_default,
    /// Whether decode on sliding layers takes the split-key kernels too, and
    /// whether the long prefill attends to them in key tiles. On for Muse on
    /// the 16 GB placement (ZINC_GEMMA_SPLIT_SWA, ZINC_GEMMA_TILED_SWA). The
    /// tiles hold F16 K/V, as the global layers' tiles do on every card. Over
    /// 4,500 teacher-forced positions they moved Muse's mean NLL by +0.005 +-
    /// 0.005, no more than the split kernels' reordered F32 sums (+0.004 +-
    /// 0.005), and doubled prefill.
    split_swa: bool = false,
    tiled_swa: bool = false,
    /// The fewest prompt tokens whose GEMMs quantize the activations, as
    /// decode does; fewer take the F32 tile kernels. Those cost 2.2 ms a
    /// matrix on a 9070 XT however few the tokens, so a prompt that left a
    /// 7-token last chunk spent 0.9 s on it: 1 for Muse on the 16 GB placement.
    q8_gemm_min_t: u32 = 16,
    /// Keys per split block (ZINC_GEMMA_SPLIT_KEYS).
    split_keys: u32 = split_keys_default,
    /// Split-key partials: rows x n_head x split_max x (head_dim + 2) floats.
    split_part: ?CudaBuffer = null,
    split_part_rows: u32 = 0,
    /// Prompts longer than this prefill in chunks of at most
    /// `long_prefill_chunk` tokens, whatever the model (the whole-prompt
    /// paths keep a score per key in shared memory or scale with the square
    /// of the prompt). Global layers then attend with key-tiled hipBLAS
    /// GEMMs, sliding layers with the per-sequence kernels. Gemma's
    /// whole-prompt path stays faster up to 16,384 tokens; Muse's is not past
    /// 4,096 (`muse_long_prefill_min`). Lower where the whole prompt's batch
    /// scratch would not fit the card by the estimate (`prefillPlan`), so no
    /// prompt up to the context fails to allocate it.
    /// ZINC_GEMMA_LONG_PREFILL_MIN and ZINC_GEMMA_LONG_PREFILL_CHUNK override.
    long_prefill_min: u32 = split_min_default,
    /// The long prefill's chunk (`prefillPlan`), set for the cache at init
    /// and for the request slots by `allocSlotKv`.
    long_prefill_chunk: u32 = native_memory_estimate.gemma_prefill_chunk,
    /// Set while a long prefill runs.
    long_prefill: bool = false,
    tiled: ?TiledAttentionScratch = null,
    /// K/V format of the layers without a window: Q8 (36-byte blocks of 32
    /// values) or F32, as `initKv` is given or kv_storage.Format.resolve
    /// decides (on ROCm, Q8 past `kv_storage.f32_max_context` positions).
    /// Sliding layers always keep F32.
    global_kv: kv_storage.Format = .f32,
    /// F32 staging for decode K/V rows bound for a Q8 cache: row r holds the
    /// sequence in slot r (row 0 outside serving).
    kv_stage_k: ?CudaBuffer = null,
    kv_stage_v: ?CudaBuffer = null,
    kv_stage_rows: u32 = 0,

    // Slot-based KV for continuous decode, initialized by allocSlotKv.
    // One slot aliases kv_k/kv_v; multiple slots use independent allocations.
    // The K/V for (slot s, pos p) in layer L live at
    // (s*slot_ctx + p)*kv_dim(L). Null before serving state is allocated.
    kv_k_slots: ?[]CudaBuffer = null,
    kv_v_slots: ?[]CudaBuffer = null,
    // The long-context Muse attention path consumes fp16 inputs in hipBLAS.
    // Keep a stream-ordered half mirror rather than recasting the complete KV
    // history on every decoded token; the fp32 caches remain the source of
    // truth and the fallback path used by every other architecture.
    kv_k_f16_slots: ?[]CudaBuffer = null,
    kv_v_f16_slots: ?[]CudaBuffer = null,
    n_slots: u32 = 0,
    slot_ctx: u32 = 0,
    /// Whether a served prompt that continues the last one skips what they
    /// share: on for Muse on the 16 GB placement (ZINC_PROMPT_CACHE), with one
    /// request slot.
    prompt_cache_on: bool = false,
    prompt_checkpoint: PromptCheckpoint = .{},
    /// Tokens the last prefill took from `prompt_checkpoint`.
    last_prefill_cached: usize = 0,
    // E28 degradation fix: persistent device scratch for the per-step batched
    // decode positions[]/slots[] uploads. Allocated ONCE alongside the slot KV
    // (sized to n_slots, the max batch ≥ B) and reused every `decodeBatch` step
    // — so the serving loop no longer cudaMalloc/cudaFrees two u32 buffers per
    // decoded token (the per-step alloc/free fragments the allocator and drove
    // the observed monotonic throughput collapse over a sustained run).
    pos_scratch: ?CudaBuffer = null,
    slots_scratch: ?CudaBuffer = null,
    // E28 degradation fix (suspect #2): persistent per-step decode TAIL scratch.
    // `argmax_scratch` [n_slots] u32 collects every row's argmax into a distinct
    // slot so the whole tail (rms_norm → LM head → argmax for all B rows) runs in
    // ONE command buffer + ONE commitAndWait + ONE B-wide download, instead of B
    // serial commitAndWait+download round-trips per decoded token. `embed_host`
    // [n_slots·n_embd] f32 stages the per-step embedding dequant so decodeBatch no
    // longer does a host allocator.alloc/free of B·n_embd floats every step.
    argmax_scratch: ?CudaBuffer = null,
    embed_host: ?[]f32 = null,
    pos_host: ?[]u32 = null,
    slots_host: ?[]u32 = null,
    argmax_host: ?[]u32 = null,

    // Effort 24: lazily-allocated batched-prefill scratch (null until the first
    // ZINC_BATCHED_PREFILL run; freed in deinit).
    batch: ?BatchScratch = null,
    // ROCm prefill attention scores for hipBLAS Q·K^T (grown on demand).
    prefill_attn_scores: ?CudaBuffer = null,
    prefill_attn_scores_bytes: usize = 0,
    // ROCm f16 prefill attention scratch: Q, K, V (prompt rows) and the
    // probabilities as f16, one allocation grown on demand.
    prefill_attn_f16: ?CudaBuffer = null,
    prefill_attn_f16_bytes: usize = 0,
    // Effort 28 (perf lever): when a decodeBatch step has B==1 (the common
    // serving case — ALL per-token prefill + single-client decode), route the
    // per-layer projection/FFN GEMMs through the tuned `dmmv` matvec (exactly
    // what production `decodeStep` uses) instead of the 64×64-tiled batched TC
    // GEMM, which wastes 63/64 of its tile on one row (B=1 batched ≈2.2 vs
    // decodeStep ≈8 tok/s). Set per-call by `decodeBatch` (true only when B==1
    // AND `b1MatvecOn()`); never set by prefill/decodeStep, so those paths are
    // untouched even at T==1. `decode_b1_force` (harness-only) overrides the env
    // gate for an in-process A/B (null → use the env default).
    decode_b1: bool = false,
    decode_b1_force: ?bool = null,
    // Effort 28: small-B (2..8) Q4_K token-batch matvec. At a small decode batch
    // the 64×64-tiled batched GEMM wastes 56-62/64 row-slots and goes compute-bound
    // on tile padding; `dmmv_q4k_btok` reads each Q4_K weight row ONCE and amortizes
    // its dequant across the B token x-vectors → bandwidth-bound, no tile waste,
    // bit-identical to `dmmv_q4k_fast` per row. Set per-call by `decodeBatch` (true
    // only when 2≤B≤8 AND `mrowMatvecOn()`); never set by prefill/decodeStep.
    // OPT-IN, default-off (ZINC_BATCH_MROW); `decode_mrow_force` (harness-only)
    // overrides the env gate for an in-process A/B (null → env default).
    decode_mrow: bool = false,
    decode_mrow_force: ?bool = null,
    // Effort 24 cycle 11: route the dense batched Q4_K GEMMs through the fp16
    // tensor-core kernel (gemm_q4k_tc) instead of the f32 register-tiled GEMM.
    // Opt-in (ZINC_BATCHED_TC, read once per prefillBatched); off by default so
    // the proven byte-identical path is unchanged. NOT byte-identical when on.
    use_tc: bool = false,
    use_cublas: bool = false, // e26 c9: dense Q4_K prefill GEMMs via cuBLAS fp16 TC (dequant W→fp16 + cublasGemmEx). DEFAULT-ON (opt out ZINC_BATCHED_CUBLAS=0/off); supersedes the use_tc Q4_K (idx==0) branch when T >= cublas_min_t.
    use_cublas_q6: bool = false, // e26 c10: also route Q6_K dense GEMMs (gemma-31b ffn_down, ~1/7 of the dense GEMM, was still on gemm_q6k_tc_f16a) through cuBLAS fp16 TC. DEFAULT-ON when use_cublas (opt out ZINC_BATCHED_CUBLAS_NOQ6); same T >= cublas_min_t gate.
    cublas_min_t: u32 = 128, // e26 c9: only route Q4_K GEMMs through cuBLAS when the token batch T >= this (the dequant→fp16 round-trip is a fixed per-weight cost; cuBLAS wins +76% @T=512 / +15% @T=128 but is break-even @T=64). Below it, fall back to gemm_q4k_tc.
    use_tc_plain: bool = false, // cycle 12 A/B: force cycle-11 plain TC (no f16-A pre-convert)
    use_tc_q6: bool = true, // cycle 13 A/B: ZINC_BATCHED_TC_NOQ6 forces Q6_K back to f32 TC-off
    use_tc_m128: bool = false, // cycle 14 A/B: ZINC_BATCHED_TC_M128 opts into the wider 128x64 Q4_K TC kernel (NEGATIVE: -11.8%, off by default)
    use_tc_m64: bool = false, // cycle 15 A/B: ZINC_BATCHED_TC_M64 kill-switch forces the prior 24 KB-shared Q4_K TC kernel (cycle 12 default); the new default is the 8 KB-shared lowsmem kernel (+11.6%, byte-identical)
    use_tc_q6_lowsmem: bool = false, // cycle 16 A/B: ZINC_BATCHED_TC_Q6_LOWSMEM opts INTO the 8 KB-shared lowsmem Q6_K TC kernel (gemm_q6k_tc_f16a_lowsmem). Byte-identical to the default 24 KB m64 Q6_K kernel but in-noise on perf (Q6_K is ~1/7 of the dense GEMM → its occupancy win is below the box's boost floor; 2 ABBA runs nominally -1/-5%) → kept OPT-IN, the proven m64 kernel stays the default.
    use_grouped: bool = false, // cycle 18: ZINC_BATCHED_EXPERTS_GROUPED opts into token-GROUPED routed experts (build_expert_order + grouped matvecs → expert weight L2-resident across its tokens). Byte-identical to the cycle-8 _batched path; opt-in pending a measured win.
    use_attn_v2: bool = false, // ZINC_ATTN_V2: coalesced warp-per-key prefill attention (token-tolerance). A/B before default.
    use_decode_q8_ffn: bool = false,
    use_decode_q8_q6: bool = false,
    use_decode_q8_lm: bool = false,
    use_decode_q8_q4: bool = false,
    use_decode_q8_q8: bool = false,
    use_decode_q8_q6_proj: bool = false,
    use_decode_q8_q4_pair: bool = false,
    use_rocm_rms_q8: bool = false,
    use_argmax_v2: bool = false,
    use_muse_attn_blas: bool = false,
    use_muse_norm_chain: bool = false,
    muse_attn_blas_min: u32 = 0,
    use_tc_experts: bool = false, // T2: ZINC_MOE_TC routes the routed gate/up AND Q5_1 down experts through the fp16 Tensor cores (single-launch padded grouped-TC GEMMs: build_expert_order_padded → gemm_q4k_experts_grouped_tc gate/up + gemm_q5_1_experts_grouped_tc down). fp16 → token-tolerance gate, not bit-identical. DEFAULT-ON (opt out ZINC_MOE_TC=0/off), T-gated by moe_tc_min_t (the grouped TC GEMM pads each expert run to a 64-token tile, so it only beats the matvec once T is large enough to fill the tiles).
    tc_experts_forced: bool = false, // T2: ZINC_MOE_TC was set to an EXPLICIT truthy value (1/on/...) → force the grouped TC experts at ANY T, bypassing moe_tc_min_t. Lets validate_catalog exercise the TC path with a short prompt (set ZINC_MOE_TC=1). Unset env = default-on-but-gated; falsy = off.
    moe_tc_min_t: u32 = 256, // T2: only route the routed experts through the grouped TC GEMM when the prefill batch T >= this. RE-MEASURED 2026-06-22 after the FULL expert FFN moved onto TC (gate/up Q4_K + Q5_1 down all grouped-TC) — the crossover dropped well below the old 512 gate because the per-tile fixed cost is now amortized over the whole expert FFN, not just gate/up. 4090 / gemma-26b, single main binary, ZINC_MOE_TC=1 (forced TC) vs =0 (matvec), order-alternated to de-bias the cold-start boost lottery: T=256 tc-first TC/MV=1.556, mv-first 1.202 (TC wins +20% even when matvec gets the order/boost advantage) → geomean +37%; an earlier cold round was +21% tc-first. Gate lowered 512→256: T=256 is the decisive zero-regression crossover (de-biased lower bound +20%); below 256 the padded per-expert tiles are mostly empty (P=n_used*T over n_experts buckets, ~65 tok/expert at T=256 fills the 64-tile) so the proven _batched matvec stays. Earlier (gate/up-only on TC) crossover was T=512. Mirrors cublas_min_t.
    fuse_norm_combine: bool = false, // ZINC_MOE_NORM_COMBINE fuses the MoE decode post_ffw_norm_2 + combine tail into ONE single-block launch (moe_norm_combine_tail). Byte-identical; default-on for ROCm Gemma MoE, explicit 0 restores the two-launch path.
    fuse_attn_moe_norm: bool = false, // ZINC_ATTN_MOE_NORM fuses the MoE decode attention post-attn norm+residual + the 3 MoE pre-norms (rms_norm_triple) into ONE single-block launch (rms_norm_residual_triple). Byte-identical; default-on for ROCm Gemma MoE, explicit 0 restores the two-launch path.
    use_tc_m128_lowsmem: bool = false, // cycle 17 A/B: ZINC_BATCHED_TC_M128_LOWSMEM opts INTO the 12 KB-shared wider 128x64 M-tile Q4_K TC kernel (gemm_q4k_tc_f16a_m128_lowsmem) — synthesis of cycle 14's wider tile (halves the dominant f16-A read) + cycle 15's two-phase Cs (12 KB shared → ~6 blocks/SM, NOT m128's 44 KB→1 block/SM that lost -11.8%). Byte-identical to the m64/lowsmem default; measured this cycle to decide if it becomes the default.
    use_tc_sharea: bool = false, // cycle 19: ZINC_BATCHED_TC_SHAREA shares ONE f32→f16 activation recast across GEMMs that read the SAME input (attn Q/K/V from b.norm; FFN gate/up from b.ffn_norm) — skips the redundant per-GEMM f32_to_f16 launch + read for the 2nd/3rd GEMM of each group. Byte-identical (same __float2half bits, same act_f16 contents reused stream-ordered). Off → each GEMM recasts independently (cycle 12 behavior).
    use_tc_normf16: bool = false, // cycle 21: ZINC_BATCHED_TC_NORMF16 has the norm/GeGLU PRODUCERS emit fp16 directly into act_f16 (rms_norm_f16/geglu_f16) so ALL the dense TC GEMMs reading a produced activation (attn Q/K/V from the pre-attn norm; FFN gate/up from the pre-FFN norm; ffn_down from GeGLU) skip their per-GEMM f32→fp16 recast launch ENTIRELY — not just the shared-A dedup. Byte-identical to the per-GEMM-recast TC path (the producer __float2half's the SAME f32 value f32_to_f16 would). Off → cycle-12 per-GEMM recast.
    // Optional resident fp16 copies of Q8_0 attention/shared-expert weights.
    // The first prefill dequantizes each planned group once; later requests
    // call hipBLAS directly and avoid repeatedly unpacking the same weights.
    q8_f16_cache: ?std.AutoHashMap(usize, CudaBuffer) = null,
    q8_f16_cache_bytes: usize = 0,
    /// The cache's groups, in the order they are planned (`weightCacheGroups`).
    q8_f16_groups: []WeightCacheGroup = &.{},
    /// Each planned weight's buffer → its group in `q8_f16_groups`. Only these
    /// are cached, so which weights take the F16 path depends on the prefill
    /// plan (`planPrefill`), never on the memory free when a prompt runs.
    q8_f16_planned: std.AutoHashMapUnmanaged(usize, u32) = .{},
    /// The mirrored rings' extra bytes the plan counted at init: request slots
    /// on the same cache plan with the same. Kept when init falls back to a
    /// plain ring because the card's free memory is short: the plan, and with
    /// it the chunk and the longest whole prompt, which move the logits, is a
    /// function of the estimate's inputs, never of the memory free at init.
    /// That fallback only leaves the mirror's bytes unused.
    mirror_plan_bytes: u64 = 0,

    pub fn init(allocator: std.mem.Allocator, model: *loader.Model, max_ctx: u32) !ForwardGemma {
        return initKv(allocator, model, max_ctx, null);
    }

    /// `init` with the global layers' K/V format given rather than resolved
    /// from ZINC_KV_CACHE and `max_ctx`: the server's plan decides it with the
    /// slot count (main.zig planKvFormat). A model that cannot read a Q8
    /// cache (Muse) keeps F32 either way.
    pub fn initKv(allocator: std.mem.Allocator, model: *loader.Model, max_ctx: u32, kv: ?kv_storage.Format) !ForwardGemma {
        const ctx = model.ctx;
        var init_guard = @import("native_init_guard.zig").Native.init(allocator, ctx);
        defer init_guard.deinit();
        if (model.config.architecture != .gemma and model.config.architecture != .muse_glimmer) return error.UnsupportedArchitecture;
        const c = model.config;
        const is_muse = c.architecture == .muse_glimmer;

        // ---- per-layer geometry from the GGUF arrays ------------------------
        const arch_str = model.gguf_file.getString("general.architecture") orelse "gemma4";
        const n_layers = c.n_layers;
        const n_head = c.n_heads;
        const geom = try init_guard.alloc(LayerGeom, n_layers);

        const swa_pattern = try readBoolArray(allocator, &model.gguf_file, arch_str, "attention.sliding_window_pattern", n_layers);
        defer allocator.free(swa_pattern);
        const kv_heads = try readU32Array(allocator, &model.gguf_file, arch_str, "attention.head_count_kv", n_layers);
        defer allocator.free(kv_heads);

        const hd_full = c.head_dim; // attention.key_length (512)
        const hd_swa = readArchU32(&model.gguf_file, arch_str, "attention.key_length_swa") orelse hd_full;

        var q_dim_max: u32 = 0;
        var kv_dim_max: u32 = 0;
        var head_dim_max: u32 = 0;
        // Query heads per KV head on layers without a window (split decode).
        var global_group: u32 = 1;
        for (0..n_layers) |i| {
            const is_swa = swa_pattern[i];
            const hd: u32 = if (is_swa) hd_swa else hd_full;
            const nkv: u32 = kv_heads[i];
            const g = LayerGeom{
                .is_swa = is_swa,
                .head_dim = hd,
                .n_kv_head = nkv,
                .q_dim = n_head * hd,
                .kv_dim = nkv * hd,
                .rope_dim = hd,
            };
            geom[i] = g;
            if (!is_swa and nkv != 0) global_group = @max(global_group, ceilDiv(n_head, nkv));
            q_dim_max = @max(q_dim_max, g.q_dim);
            kv_dim_max = @max(kv_dim_max, g.kv_dim);
            head_dim_max = @max(head_dim_max, hd);
        }

        const d = Derived{
            .is_muse = is_muse,
            .n_embd = c.hidden_dim,
            .n_ff = c.intermediate_dim,
            .n_head = n_head,
            .vocab = c.vocab_size,
            .rms_eps = c.rms_norm_eps,
            .post_rms_eps = if (is_muse) 1e-8 else c.rms_norm_eps,
            .n_layers = n_layers,
            .sliding_window = c.sliding_window_size,
            .attn_scale = if (c.attn_scale != 0) c.attn_scale else if (is_muse) 0.0 else 1.0,
            .q_dim_max = q_dim_max,
            .kv_dim_max = kv_dim_max,
            .head_dim_max = head_dim_max,
            .n_experts = c.n_experts,
            .n_experts_used = c.n_experts_used,
            .shexp_ff = c.shared_expert_intermediate_dim,
            .ff_buf_max = @max(c.intermediate_dim, c.shared_expert_intermediate_dim),
        };

        // ---- compile kernels -----------------------------------------------
        const src = try allocator.dupeSentinel(u8, KERNELS_CU, 0);
        defer allocator.free(src);
        var pipes: Pipelines = undefined;
        pipes.rms_norm = try init_guard.createPipeline(src.ptr, "rms_norm");
        pipes.rms_norm_quant_q8 = try init_guard.createPipeline(src.ptr, "rms_norm_quant_q8_0");
        pipes.rms_norm_noweight = try init_guard.createPipeline(src.ptr, "rms_norm_noweight");
        pipes.rms_norm_residual = try init_guard.createPipeline(src.ptr, "rms_norm_residual");
        pipes.rms_norm_residual_norm_quant_q8 = try init_guard.createPipeline(src.ptr, "rms_norm_residual_norm_quant_q8_0");
        pipes.rms_norm_residual_scale = try init_guard.createPipeline(src.ptr, "rms_norm_residual_scale");
        pipes.rms_norm_residual_norm = try init_guard.createPipeline(src.ptr, "rms_norm_residual_norm");
        pipes.rms_norm_residual_scale_norm = try init_guard.createPipeline(src.ptr, "rms_norm_residual_scale_norm");
        pipes.rms_norm_rope = try init_guard.createPipeline(src.ptr, "rms_norm_rope");
        pipes.rms_norm_rope_qkv = try init_guard.createPipeline(src.ptr, "rms_norm_rope_qkv");
        pipes.rms_norm_rope_qkv_seq = try init_guard.createPipeline(src.ptr, "rms_norm_rope_qkv_seq");
        pipes.muse_norm_qkv = try init_guard.createPipeline(src.ptr, "muse_norm_qkv");
        pipes.muse_norm_qkv_batched = try init_guard.createPipeline(src.ptr, "muse_norm_qkv_batched");
        pipes.muse_norm_qkv_seq = try init_guard.createPipeline(src.ptr, "muse_norm_qkv_seq");
        pipes.rms_norm_kvwrite = try init_guard.createPipeline(src.ptr, "rms_norm_kvwrite");
        pipes.rms_norm_rope_batched = try init_guard.createPipeline(src.ptr, "rms_norm_rope_batched");
        pipes.rms_norm_kvwrite_batched = try init_guard.createPipeline(src.ptr, "rms_norm_kvwrite_batched");
        pipes.dmmv[0] = try init_guard.createPipeline(src.ptr, "dmmv_q4k");
        pipes.dmmv[1] = try init_guard.createPipeline(src.ptr, "dmmv_q5k");
        pipes.dmmv[2] = try init_guard.createPipeline(src.ptr, "dmmv_q6k");
        pipes.dmmv[3] = try init_guard.createPipeline(src.ptr, "dmmv_q8_0");
        pipes.dmmv[4] = try init_guard.createPipeline(src.ptr, "dmmv_f32");
        pipes.dmmv[5] = try init_guard.createPipeline(src.ptr, "dmmv_q5_1");
        pipes.dmmv_fast[0] = try init_guard.createPipeline(src.ptr, "dmmv_q4k_fast");
        pipes.dmmv_fast[1] = try init_guard.createPipeline(src.ptr, "dmmv_q5k_fast");
        pipes.dmmv_fast[2] = try init_guard.createPipeline(src.ptr, "dmmv_q6k_fast");
        pipes.dmmv_fast[3] = try init_guard.createPipeline(src.ptr, "dmmv_q8_0_fast");
        // Effort 28: token-batch matvecs B=2..16 (idx B-2) for every common decode
        // quant — the non-Q4_K decode GEMMs (gemma-31b ffn_down is Q6_K) otherwise
        // hit the tile-padding GEMM at small B. B=9..16 extends btok past the old
        // 8-cap into the higher-concurrency serving regime (btok stays bandwidth-
        // bound to the ~B≈27 roofline crossover vs the padded tile GEMM).
        inline for ([_][]const u8{ "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "20", "21", "22", "23", "24", "25", "26", "27" }, 0..) |suf, i| {
            pipes.dmmv_q4k_btok[i] = try init_guard.createPipeline(src.ptr, "dmmv_q4k_btok" ++ suf);
            pipes.dmmv_q6k_btok[i] = try init_guard.createPipeline(src.ptr, "dmmv_q6k_btok" ++ suf);
            pipes.dmmv_q5k_btok[i] = try init_guard.createPipeline(src.ptr, "dmmv_q5k_btok" ++ suf);
            pipes.dmmv_q8_0_btok[i] = try init_guard.createPipeline(src.ptr, "dmmv_q8_0_btok" ++ suf);
        }
        pipes.dmmv_q4k_fast_dual = try init_guard.createPipeline(src.ptr, "dmmv_q4k_fast_dual");
        pipes.dmmv_q4k_q8_fast = try init_guard.createPipeline(src.ptr, "dmmv_q4k_q8_fast");
        pipes.dmmv_q5k_q8_fast = try init_guard.createPipeline(src.ptr, "dmmv_q5k_q8_fast");
        pipes.dmmv_q6k_q8_fast = try init_guard.createPipeline(src.ptr, "dmmv_q6k_q8_fast");
        pipes.dmmv_q8_0_q8_fast = try init_guard.createPipeline(src.ptr, "dmmv_q8_0_q8_fast");
        pipes.dmmv_q8_0_mrow2 = try init_guard.createPipeline(src.ptr, "dmmv_q8_0_mrow2");
        pipes.dmmv_q8_0_fast_multi = try init_guard.createPipeline(src.ptr, "dmmv_q8_0_fast_multi");
        pipes.dmmv_q4k_gate_up_swiglu_q8 = try init_guard.createPipeline(src.ptr, "dmmv_q4k_gate_up_swiglu_q8");
        pipes.dmmv_q4k_pair_q8 = try init_guard.createPipeline(src.ptr, "dmmv_q4k_pair_q8");
        pipes.rope = try init_guard.createPipeline(src.ptr, "rope");
        pipes.gemma_attention = try init_guard.createPipeline(src.ptr, "gemma_attention");
        pipes.gemma_attention_decode_v2 = try init_guard.createPipeline(src.ptr, "gemma_attention_v2_decode");
        pipes.gemma_attention_gqa2 = try init_guard.createPipeline(src.ptr, "gemma_attention_gqa2");
        pipes.gemma_attention_batched = try init_guard.createPipeline(src.ptr, "gemma_attention_batched");
        pipes.gemma_attention_v2 = try init_guard.createPipeline(src.ptr, "gemma_attention_batched_v2");
        pipes.gemma_attention_batched_seq = try init_guard.createPipeline(src.ptr, "gemma_attention_batched_seq");
        pipes.gemma_attention_batched_seq_v2 = try init_guard.createPipeline(src.ptr, "gemma_attention_batched_seq_v2");
        pipes.muse_attention_batched_seq_q8 = try init_guard.createPipeline(src.ptr, "muse_attention_batched_seq_q8");
        pipes.muse_attention_softmax_inplace = try init_guard.createPipeline(src.ptr, "muse_attention_softmax_inplace");
        pipes.gemma_attention_softmax_f32_inplace = try init_guard.createPipeline(src.ptr, "gemma_attention_softmax_f32_inplace");
        pipes.gemma_attention_softmax_causal_f32 = try init_guard.createPipeline(src.ptr, "gemma_attention_softmax_causal_f32");
        pipes.gemma_attention_softmax_causal_f16out = try init_guard.createPipeline(src.ptr, "gemma_attention_softmax_causal_f16out");
        pipes.muse_kv_f32_to_f16 = try init_guard.createPipeline(src.ptr, "muse_kv_f32_to_f16");
        pipes.gemma_kv_ring_store = try init_guard.createPipeline(src.ptr, "gemma_kv_ring_store");
        // Split-key decode for layers without a window: Gemma's global layers
        // have 8 query heads per KV head of 512 dims, Muse's 16 of 128.
        const split_g16 = global_group > 8;
        const split_ok = (global_group <= 8 and hd_full <= 512) or (global_group <= 16 and hd_full <= 256);
        // Only the split-key kernels read a Q8 cache in decode. Muse Glimmer
        // (trained to 131,072 positions) keeps one only on a 16 GB card, past
        // native_memory_estimate.muse_small_card_f32_context. Past
        // 131,072 positions Q8 is the default only where F32 cannot fit the
        // card (native_memory_estimate.gemmaKeepsF32): Gemma 4 26B-A4B keeps
        // F32 at 262,144 on a 32 GB card, the 31B takes Q8. A server's plan
        // decides the same way (native_memory_estimate.resolveFormat).
        const kv_env = host_io.getenv("ZINC_KV_CACHE");
        var requested_kv = kv orelse try kv_storage.Format.resolve(kv_env, is_rocm and kv_storage.rocmQ8Architecture(c.architecture), max_ctx);
        if (kv == null and requested_kv == .q8 and kv_env == null) {
            const plain = swaRingFor(d.sliding_window, max_ctx, envFlag("ZINC_GEMMA_SWA_RING", true), false);
            if (native_memory_estimate.gemmaKeepsF32(try model.deviceWeightBytes(), kvCacheBytes(geom, .f32, plain, max_ctx), shim.cuda_total_memory(ctx)))
                requested_kv = .f32;
        }
        const small_muse = is_rocm and is_muse and model.placement.host_embeddings;
        const global_kv: kv_storage.Format = if (split_ok and (!d.is_muse or small_muse) and hd_full % 32 == 0) requested_kv else .f32;
        if (requested_kv != global_kv) log.info("Gemma engine: this model keeps F32 K/V on every layer", .{});
        const q8 = global_kv == .q8;
        pipes.gemma_attention_split = try init_guard.createPipeline(src.ptr, if (split_g16)
            (if (q8) "gemma_attention_split_g16_q8kv" else "gemma_attention_split_g16")
        else if (q8) "gemma_attention_split_g8_q8kv" else "gemma_attention_split_g8");
        pipes.gemma_attention_split_seq = try init_guard.createPipeline(src.ptr, if (split_g16)
            (if (q8) "gemma_attention_split_g16_q8kv_seq" else "gemma_attention_split_g16_seq")
        else if (q8) "gemma_attention_split_g8_q8kv_seq" else "gemma_attention_split_g8_seq");
        pipes.gemma_attention_split_swa = try init_guard.createPipeline(src.ptr, if (split_g16) "gemma_attention_split_g16" else "gemma_attention_split_g8");
        pipes.gemma_attention_split_swa_seq = try init_guard.createPipeline(src.ptr, if (split_g16) "gemma_attention_split_g16_seq" else "gemma_attention_split_g8_seq");
        pipes.gemma_attention_split_combine = try init_guard.createPipeline(src.ptr, "gemma_attention_split_combine");
        pipes.gemma_attention_split_combine_seq = try init_guard.createPipeline(src.ptr, "gemma_attention_split_combine_seq");
        // Key-tiled prefill attention for long prompts' global layers.
        pipes.tiled_prepare_q = try init_guard.createPipeline(src.ptr, "q8_attention_prepare_q_f16");
        pipes.tiled_prepare_kv = try init_guard.createPipeline(src.ptr, if (q8) "f32_attention_prepare_kv_f16_q8kv" else "f32_attention_prepare_kv_f16");
        pipes.kv_write_q8 = try init_guard.createPipeline(src.ptr, "kv_cache_write_q8");
        pipes.kv_write_batched_q8 = try init_guard.createPipeline(src.ptr, "kv_cache_write_batched_q8");
        pipes.kv_q8_store_seq = try init_guard.createPipeline(src.ptr, "gemma_kv_q8_store_seq");
        pipes.tiled_softmax = try init_guard.createPipeline(src.ptr, "q8_attention_softmax_f16");
        pipes.tiled_finish = try init_guard.createPipeline(src.ptr, "q8_attention_finish");
        pipes.tiled_prepare_kv_ring = try init_guard.createPipeline(src.ptr, "f32_attention_prepare_kv_f16_ring");
        pipes.tiled_softmax_window = try init_guard.createPipeline(src.ptr, "q8_attention_softmax_f16_window");
        pipes.muse_attention_split_combine_q8 = try init_guard.createPipeline(src.ptr, "muse_attention_split_combine_q8");
        pipes.geglu = try init_guard.createPipeline(src.ptr, "geglu");
        pipes.swiglu = try init_guard.createPipeline(src.ptr, "swiglu");
        pipes.sigmoid_mul = try init_guard.createPipeline(src.ptr, "sigmoid_mul");
        pipes.sigmoid_mul_quant_q8 = try init_guard.createPipeline(src.ptr, "sigmoid_mul_quant_q8_0");
        pipes.scale_accumulate = try init_guard.createPipeline(src.ptr, "scale_accumulate");
        pipes.scalar_mul = try init_guard.createPipeline(src.ptr, "scalar_mul");
        pipes.argmax = try init_guard.createPipeline(src.ptr, "argmax");
        pipes.argmax_partials = try init_guard.createPipeline(src.ptr, "argmax_partials");
        pipes.argmax_finalize = try init_guard.createPipeline(src.ptr, "argmax_finalize");
        pipes.softmax_topk = try init_guard.createPipeline(src.ptr, "softmax_topk");
        pipes.softmax_topk_batched = try init_guard.createPipeline(src.ptr, "softmax_topk_batched");
        pipes.moe_weighted_acc = try init_guard.createPipeline(src.ptr, "moe_weighted_acc");
        pipes.moe_weighted_acc_scaled = try init_guard.createPipeline(src.ptr, "moe_weighted_acc_scaled");
        pipes.moe_weighted_acc_scaled_batched = try init_guard.createPipeline(src.ptr, "moe_weighted_acc_scaled_batched");
        pipes.mul_vec_scaled = try init_guard.createPipeline(src.ptr, "mul_vec_scaled");
        pipes.mul_vec_scaled_batched = try init_guard.createPipeline(src.ptr, "mul_vec_scaled_batched");
        pipes.zero_vec = try init_guard.createPipeline(src.ptr, "zero_vec");
        pipes.dmmv_q4k_experts = try init_guard.createPipeline(src.ptr, "dmmv_q4k_experts");
        pipes.dmmv_q4k_experts_dual = try init_guard.createPipeline(src.ptr, "dmmv_q4k_experts_dual");
        pipes.moe_combine_tail = try init_guard.createPipeline(src.ptr, "moe_combine_tail");
        pipes.moe_norm_combine_tail = try init_guard.createPipeline(src.ptr, "moe_norm_combine_tail");
        pipes.rms_norm_triple = try init_guard.createPipeline(src.ptr, "rms_norm_triple");
        pipes.rms_norm_residual_triple = try init_guard.createPipeline(src.ptr, "rms_norm_residual_triple");
        pipes.dmmv_q5_1_experts = try init_guard.createPipeline(src.ptr, "dmmv_q5_1_experts");
        pipes.dmmv_q4k_experts_batched = try init_guard.createPipeline(src.ptr, "dmmv_q4k_experts_batched");
        pipes.dmmv_q5_1_experts_batched = try init_guard.createPipeline(src.ptr, "dmmv_q5_1_experts_batched");
        pipes.dmmv_q4k_experts_grouped = try init_guard.createPipeline(src.ptr, "dmmv_q4k_experts_grouped");
        pipes.dmmv_q5_1_experts_grouped = try init_guard.createPipeline(src.ptr, "dmmv_q5_1_experts_grouped");
        pipes.dmmv_q4k_experts_grouped_q8_dual = try init_guard.createPipeline(src.ptr, "dmmv_q4k_experts_grouped_q8_dual");
        pipes.dmmv_q5_1_experts_grouped_q8 = try init_guard.createPipeline(src.ptr, "dmmv_q5_1_experts_grouped_q8");
        pipes.dmmv_q5_1_experts_grouped_q8_m8 = try init_guard.createPipeline(src.ptr, "dmmv_q5_1_experts_grouped_q8_m8");
        pipes.dmmv_q5_1_experts_grouped_q8_m16 = try init_guard.createPipeline(src.ptr, "dmmv_q5_1_experts_grouped_q8_m16");
        pipes.dmmv_q5_1_experts_grouped_q8_m64 = try init_guard.createPipeline(src.ptr, "dmmv_q5_1_experts_grouped_q8_m64");
        pipes.dmmv_q5_1_experts_grouped_q8_t4 = try init_guard.createPipeline(src.ptr, "dmmv_q5_1_experts_grouped_q8_t4");
        pipes.dmmv_q5_1_experts_grouped_q8_t8 = try init_guard.createPipeline(src.ptr, "dmmv_q5_1_experts_grouped_q8_t8");
        pipes.dmmv_q5_1_experts_grouped_q8_t16 = try init_guard.createPipeline(src.ptr, "dmmv_q5_1_experts_grouped_q8_t16");
        pipes.build_expert_order = try init_guard.createPipeline(src.ptr, "build_expert_order");
        pipes.build_expert_order_off = try init_guard.createPipeline(src.ptr, "build_expert_order_off");
        pipes.gather_by_order = try init_guard.createPipeline(src.ptr, "gather_by_order");
        pipes.scatter_by_order = try init_guard.createPipeline(src.ptr, "scatter_by_order");
        pipes.build_expert_order_padded = try init_guard.createPipeline(src.ptr, "build_expert_order_padded");
        pipes.build_expert_order_padded_16 = try init_guard.createPipeline(src.ptr, "build_expert_order_padded_16");
        pipes.build_expert_order_padded_4 = try init_guard.createPipeline(src.ptr, "build_expert_order_padded_4");
        pipes.build_expert_order_padded_8 = try init_guard.createPipeline(src.ptr, "build_expert_order_padded_8");
        pipes.gemm_q4k_experts_grouped_tc = try init_guard.createPipeline(src.ptr, "gemm_q4k_experts_grouped_tc");
        pipes.gemm_q4k_experts_grouped_i8 = try init_guard.createPipeline(src.ptr, "gemm_q4k_experts_grouped_i8");
        pipes.gemm_q4k_experts_grouped_i8_direct = try init_guard.createPipeline(src.ptr, "gemm_q4k_experts_grouped_i8_direct");
        pipes.gemm_q4k_experts_grouped_i8_t16 = try init_guard.createPipeline(src.ptr, "gemm_q4k_experts_grouped_i8_t16");
        pipes.gemm_q4k_experts_grouped_i8_t16_direct = try init_guard.createPipeline(src.ptr, "gemm_q4k_experts_grouped_i8_t16_direct");
        pipes.gemm_q4k_experts_grouped_i8_t16_m64 = try init_guard.createPipeline(src.ptr, "gemm_q4k_experts_grouped_i8_t16_m64");
        pipes.gemm_q5_1_experts_grouped_i8 = try init_guard.createPipeline(src.ptr, "gemm_q5_1_experts_grouped_i8");
        pipes.gemm_q5_1_experts_grouped_i8_t16 = try init_guard.createPipeline(src.ptr, "gemm_q5_1_experts_grouped_i8_t16");
        pipes.gemm_q5_1_experts_grouped_i8_t16_direct = try init_guard.createPipeline(src.ptr, "gemm_q5_1_experts_grouped_i8_t16_direct");
        pipes.gemm_q5_1_experts_grouped_tc = try init_guard.createPipeline(src.ptr, "gemm_q5_1_experts_grouped_tc");
        // Effort 24: batched-prefill GEMMs (Q4_K / Q5_K / Q6_K).
        pipes.gemm[0] = try init_guard.createPipeline(src.ptr, "gemm_q4k_tiled_v2");
        pipes.gemm[1] = try init_guard.createPipeline(src.ptr, "gemm_q5k_tiled_v2");
        pipes.gemm[2] = try init_guard.createPipeline(src.ptr, "gemm_q6k_tiled_v2");
        pipes.gemm[3] = try init_guard.createPipeline(src.ptr, "gemm_q8_0_tiled_v2");
        pipes.quantize_act_q8 = try init_guard.createPipeline(src.ptr, "quantize_act_q8_0");
        pipes.gemm_q4k_wmma_i8 = try init_guard.createPipeline(src.ptr, "gemm_q4k_wmma_i8");
        pipes.gemm_q5k_wmma_i8 = try init_guard.createPipeline(src.ptr, "gemm_q5k_wmma_i8");
        pipes.gemm_q6k_wmma_i8 = try init_guard.createPipeline(src.ptr, "gemm_q6k_wmma_i8");
        pipes.gemm_q4k_wmma_i8_t48 = try init_guard.createPipeline(src.ptr, "gemm_q4k_wmma_i8_t48");
        pipes.gemm_q5k_wmma_i8_t48 = try init_guard.createPipeline(src.ptr, "gemm_q5k_wmma_i8_t48");
        pipes.gemm_q6k_wmma_i8_t48 = try init_guard.createPipeline(src.ptr, "gemm_q6k_wmma_i8_t48");
        pipes.gemm_q4k_wmma_i8_t64 = try init_guard.createPipeline(src.ptr, "gemm_q4k_wmma_i8_t64");
        pipes.gemm_q5k_wmma_i8_t64 = try init_guard.createPipeline(src.ptr, "gemm_q5k_wmma_i8_t64");
        pipes.gemm_q6k_wmma_i8_t64 = try init_guard.createPipeline(src.ptr, "gemm_q6k_wmma_i8_t64");
        pipes.gemm_q4k_wmma_i8_t80 = try init_guard.createPipeline(src.ptr, "gemm_q4k_wmma_i8_t80");
        pipes.gemm_q5k_wmma_i8_t80 = try init_guard.createPipeline(src.ptr, "gemm_q5k_wmma_i8_t80");
        pipes.gemm_q6k_wmma_i8_t80 = try init_guard.createPipeline(src.ptr, "gemm_q6k_wmma_i8_t80");
        pipes.gemm_q8_0_wmma_i8 = try init_guard.createPipeline(src.ptr, "gemm_q8_0_wmma_i8");
        pipes.gemm_q8_0_wmma_i8_t48 = try init_guard.createPipeline(src.ptr, "gemm_q8_0_wmma_i8_t48");
        pipes.gemm_q8_0_wmma_i8_t64 = try init_guard.createPipeline(src.ptr, "gemm_q8_0_wmma_i8_t64");
        pipes.gemm_q8_0_wmma_i8_t64_m64 = try init_guard.createPipeline(src.ptr, "gemm_q8_0_wmma_i8_t64_m64");
        pipes.gemm_q8_0_wmma_i8_t64_m32 = try init_guard.createPipeline(src.ptr, "gemm_q8_0_wmma_i8_t64_m32");
        pipes.gemm_q8_0_wmma_i8_t80 = try init_guard.createPipeline(src.ptr, "gemm_q8_0_wmma_i8_t80");
        pipes.gemm_q8_0_wmma_i8_t16 = try init_guard.createPipeline(src.ptr, "gemm_q8_0_wmma_i8_t16");
        pipes.gemm_q4k_wmma_i8_t16 = try init_guard.createPipeline(src.ptr, "gemm_q4k_wmma_i8_t16");
        pipes.gemm_q5k_wmma_i8_t16 = try init_guard.createPipeline(src.ptr, "gemm_q5k_wmma_i8_t16");
        pipes.gemm_q6k_wmma_i8_t16 = try init_guard.createPipeline(src.ptr, "gemm_q6k_wmma_i8_t16");
        pipes.gemm_f32 = try init_guard.createPipeline(src.ptr, "gemm_f32_tiled_v2");
        pipes.gemm_q4k_tc = try init_guard.createPipeline(src.ptr, "gemm_q4k_tc");
        pipes.gemm_q4k_tc_f16a = try init_guard.createPipeline(src.ptr, "gemm_q4k_tc_f16a");
        pipes.gemm_q6k_tc_f16a = try init_guard.createPipeline(src.ptr, "gemm_q6k_tc_f16a");
        pipes.gemm_q4k_tc_f16a_m128 = try init_guard.createPipeline(src.ptr, "gemm_q4k_tc_f16a_m128");
        pipes.gemm_q4k_tc_f16a_lowsmem = try init_guard.createPipeline(src.ptr, "gemm_q4k_tc_f16a_lowsmem");
        pipes.gemm_q6k_tc_f16a_lowsmem = try init_guard.createPipeline(src.ptr, "gemm_q6k_tc_f16a_lowsmem");
        pipes.gemm_q4k_tc_f16a_m128_lowsmem = try init_guard.createPipeline(src.ptr, "gemm_q4k_tc_f16a_m128_lowsmem");
        pipes.f32_to_f16 = try init_guard.createPipeline(src.ptr, "f32_to_f16");
        pipes.dequant_q4k_to_f16 = try init_guard.createPipeline(src.ptr, "dequant_q4k_to_f16");
        pipes.dequant_q6k_to_f16 = try init_guard.createPipeline(src.ptr, "dequant_q6k_to_f16");
        pipes.dequant_q8_0_to_f16 = try init_guard.createPipeline(src.ptr, "dequant_q8_0_to_f16");
        pipes.rms_norm_f16 = try init_guard.createPipeline(src.ptr, "rms_norm_f16");
        pipes.geglu_f16 = try init_guard.createPipeline(src.ptr, "geglu_f16");
        log.info("nvrtc: compiled gemma4 kernel pipelines", .{});

        const f4 = @sizeOf(f32);
        var ring = swaRingFor(d.sliding_window, max_ctx, envFlag("ZINC_GEMMA_SWA_RING", true), envFlag("ZINC_GEMMA_SWA_MIRROR", true));
        const plain_ring = swaRingFor(d.sliding_window, max_ctx, ring.ring != 0, false);
        const mirror_bytes = kvCacheBytes(geom, global_kv, ring, max_ctx) - kvCacheBytes(geom, global_kv, plain_ring, max_ctx);
        const cache_groups: []WeightCacheGroup = if (is_rocm and envFlag("ZINC_PRE_DEQUANT", c.n_experts > 0 and !is_muse))
            try weightCacheGroups(allocator, model, n_layers)
        else
            &.{};
        errdefer allocator.free(cache_groups);
        const plan = try prefillPlan(model, max_ctx, 1, global_kv, is_muse, mirror_bytes, cache_groups);
        // The mirror doubles the rings. Unless ZINC_GEMMA_SWA_MIRROR asks for
        // it, keep it only where the plan does (beside the long prefill's
        // scratch) and the cache with it leaves `mirror_reserve` free (Gemma 4
        // 31B at 262,144 positions does not). The mirror moves memory only.
        if (ring.mirror and host_io.getenv("ZINC_GEMMA_SWA_MIRROR") == null) {
            const need = kvCacheBytes(geom, global_kv, ring, max_ctx) + mirror_reserve;
            if (!plan.mirror or need > shim.cuda_free_memory(ctx)) {
                ring = plain_ring;
                log.info("Gemma sliding layers: the mirrored ring does not fit; keeping a plain ring", .{});
            }
        }
        var self = ForwardGemma{
            .allocator = allocator,
            .ctx = ctx,
            .model = model,
            .d = d,
            .max_ctx = max_ctx,
            .swa_ring = ring.ring,
            .swa_mirror = ring.mirror,
            .global_kv = global_kv,
            .geom = geom,
            .pipes = pipes,
            .hidden = try init_guard.createBuffer(d.n_embd * f4),
            .norm_buf = try init_guard.createBuffer(d.n_embd * f4),
            .q_buf = try init_guard.createBuffer(q_dim_max * f4),
            .k_buf = try init_guard.createBuffer(kv_dim_max * f4),
            .v_buf = try init_guard.createBuffer(kv_dim_max * f4),
            .attn_out_buf = try init_guard.createBuffer(q_dim_max * f4),
            .o_buf = try init_guard.createBuffer(d.n_embd * f4),
            .ffn_norm_buf = try init_guard.createBuffer(d.n_embd * f4),
            .gate_buf = try init_guard.createBuffer(@max(d.ff_buf_max, d.n_experts_used * d.n_ff) * f4),
            .up_buf = try init_guard.createBuffer(@max(d.ff_buf_max, d.n_experts_used * d.n_ff) * f4),
            .geglu_buf = try init_guard.createBuffer(@max(d.ff_buf_max, d.n_experts_used * d.n_ff) * f4),
            .down_buf = try init_guard.createBuffer(@max(d.n_embd, d.n_experts_used * d.n_embd) * f4),
            .logits_buf = try init_guard.createBuffer(d.vocab * f4),
            .argmax_buf = try init_guard.createBuffer(@sizeOf(u32)),
            .argmax_partial_buf = try init_guard.createBuffer(128 * (@sizeOf(f32) + @sizeOf(u32))),
            .host_embed = try init_guard.alloc(f32, d.n_embd),
            // MoE scratch (tiny-but-nonzero stubs keep the dense path uniform).
            .shared_buf = try init_guard.createBuffer(d.n_embd * f4),
            .moe_norm_buf = try init_guard.createBuffer(d.n_embd * f4),
            .moe_out_buf = try init_guard.createBuffer(d.n_embd * f4),
            .router_logits_buf = try init_guard.createBuffer(@max(@as(u32, 1), d.n_experts) * f4),
            .router_out_buf = try init_guard.createBuffer(@max(@as(u32, 1), 2 * d.n_experts_used) * @sizeOf(u32)),
            .host_router = try init_guard.alloc(u32, @max(@as(u32, 1), 2 * d.n_experts_used)),
            .down_scales = try init_guard.alloc(f32, @max(@as(u32, 1), d.n_layers * d.n_experts)),
            .inv_freq_swa = try init_guard.createBuffer(@max(@as(u32, 1), hd_swa / 2) * f4),
            .inv_freq_full = try init_guard.createBuffer(@max(@as(u32, 1), hd_full / 2) * f4),
            .kv_k = try init_guard.alloc(CudaBuffer, n_layers),
            .kv_v = try init_guard.alloc(CudaBuffer, n_layers),
        };

        // ---- per-layer KV cache --------------------------------------------
        for (0..n_layers) |li| {
            const rows = self.kvRows(@intCast(li), max_ctx);
            const row_bytes = self.kvRowBytes(@intCast(li));
            self.kv_k[li] = try init_guard.createBuffer(@as(usize, rows) * row_bytes);
            self.kv_v[li] = try init_guard.createBuffer(@as(usize, rows) * row_bytes);
        }
        if (global_kv == .q8) {
            log.info("Gemma global layers keep Q8 K/V ({d} positions)", .{max_ctx});
            self.kv_stage_k = try init_guard.createBuffer(kv_dim_max * f4);
            self.kv_stage_v = try init_guard.createBuffer(kv_dim_max * f4);
            self.kv_stage_rows = 1;
        }
        if (self.swa_ring != 0) log.info("Gemma sliding layers keep a {d}-position KV ring{s} instead of {d} positions", .{
            self.swa_ring, if (self.swa_mirror) " (mirrored)" else "", max_ctx,
        });

        // ---- rope tables ----------------------------------------------------
        // SWA layers: inv_freq[i] = 1 / freq_base_swa^(2i/rope_dim_swa).
        {
            const half = hd_swa / 2;
            const hf = try allocator.alloc(f32, half);
            defer allocator.free(hf);
            const fb = if (is_muse) c.rope_freq_base else c.rope_freq_base_swa;
            for (0..half) |k| {
                const exp = @as(f32, @floatFromInt(2 * k)) / @as(f32, @floatFromInt(hd_swa));
                hf[k] = 1.0 / std.math.pow(f32, fb, exp);
            }
            buffer.upload(ctx, &self.inv_freq_swa, std.mem.sliceAsBytes(hf));
        }
        // Full layers: inv_freq[i] = (1 / freq_base^(2i/rope_dim)) / rope_freqs[i].
        {
            const half = hd_full / 2;
            const hf = try allocator.alloc(f32, half);
            defer allocator.free(hf);
            const fb = c.rope_freq_base; // 1e6
            const rf = try allocator.alloc(f32, half);
            defer allocator.free(rf);
            @memset(rf, 1.0);
            // rope_freqs is stored PER-LAYER as `blk.{i}.rope_freqs.weight` on the
            // full-attention layers (the reference implementation `tn(LLM_TENSOR_ROPE_FREQS,"weight",i)`),
            // all sharing one copy (TENSOR_DUPLICATED) — NOT as a global tensor. The
            // old global `model.get("rope_freqs.weight")` returned null, so rf stayed
            // 1.0 and proportional rope was silently skipped on full layers, drifting
            // the argmax with position. Prefer the global name (some converters use
            // it) then fall back to the first full-attention layer's per-layer tensor.
            var rope_freqs_t: ?*const LoadedTensor = model.get("rope_freqs.weight");
            if (rope_freqs_t == null) {
                for (0..n_layers) |i| {
                    if (geom[i].is_swa) continue;
                    if (model.getLayer(@intCast(i), "rope_freqs.weight")) |t| {
                        rope_freqs_t = t;
                        break;
                    }
                }
            }
            if (rope_freqs_t) |t| {
                if (t.info.numElements() == half and t.info.type_ == .f32) {
                    buffer.download(ctx, &t.gpu_buffer, std.mem.sliceAsBytes(rf));
                }
            }
            for (0..half) |k| {
                const exp = @as(f32, @floatFromInt(2 * k)) / @as(f32, @floatFromInt(hd_full));
                const base = 1.0 / std.math.pow(f32, fb, exp);
                const ff = if (rf[k] != 0) rf[k] else 1.0;
                hf[k] = base / ff;
            }
            buffer.upload(ctx, &self.inv_freq_full, std.mem.sliceAsBytes(hf));
        }

        // ---- per-expert down scales (MoE) ----------------------------------
        // gemma4 MoE multiplies each routed expert's down output by a per-expert
        // scalar (ffn_down_exps.scale). Pre-download to the host so the routed
        // combine can fold it into the router weights.
        if (d.n_experts > 0) {
            @memset(self.down_scales, 1.0);
            for (0..n_layers) |li| {
                const ts = model.getLayer(@intCast(li), "ffn_down_exps.scale") orelse continue;
                if (ts.info.numElements() != d.n_experts) continue;
                buffer.download(ctx, &ts.gpu_buffer, std.mem.sliceAsBytes(self.down_scales[li * d.n_experts ..][0..d.n_experts]));
            }
        }

        // Both fusions are byte-identical and remove one single-block launch per
        // MoE layer. Back-to-back R9700 medians show the pair improving sustained
        // Gemma 26B decode by 2.3%, so ROCm Gemma MoE enables them by default while
        // retaining explicit `=0` fallbacks for diagnosis.
        const rocm_gemma_moe = is_rocm and d.n_experts > 0 and !d.is_muse;
        self.fuse_norm_combine = envFlag("ZINC_MOE_NORM_COMBINE", rocm_gemma_moe);
        self.fuse_attn_moe_norm = envFlag("ZINC_ATTN_MOE_NORM", rocm_gemma_moe);

        // Muse and dense Gemma decode reuse the packed-Q8 ROCm matvec path proven
        // by the Qwen backend. Same-GGUF quality checks established these
        // defaults; every switch remains individually opt-out for diagnosis.
        if (comptime is_rocm) {
            const packed_q8_default = is_muse or d.n_experts == 0;
            self.use_decode_q8_ffn = envFlag("ZINC_ROCM_DECODE_Q8_FFN", packed_q8_default);
            self.use_decode_q8_q6 = envFlag("ZINC_ROCM_DECODE_Q8_Q6", packed_q8_default);
            self.use_decode_q8_lm = envFlag("ZINC_ROCM_DECODE_Q8_LM", packed_q8_default);
            self.use_decode_q8_q4 = envFlag("ZINC_ROCM_DECODE_Q8_Q4", packed_q8_default);
            self.use_decode_q8_q8 = envFlag("ZINC_ROCM_DECODE_Q8_Q8", false);
            self.use_decode_q8_q6_proj = envFlag("ZINC_ROCM_DECODE_Q8_Q6_PROJ", false);
            self.use_decode_q8_q4_pair = envFlag("ZINC_ROCM_DECODE_Q8_Q4_PAIR", packed_q8_default);
            self.use_rocm_rms_q8 = envFlag("ZINC_ROCM_RMS_Q8", packed_q8_default);
            self.use_argmax_v2 = envFlag("ZINC_ROCM_ARGMAX_V2", true);
            self.use_muse_attn_blas = !model.placement.host_embeddings and envFlag("ZINC_ROCM_MUSE_ATTN_BLAS", is_muse);
            self.use_muse_norm_chain = envFlag("ZINC_ROCM_MUSE_NORM_CHAIN", is_muse);
            self.muse_attn_blas_min = envU32("ZINC_ROCM_MUSE_ATTN_BLAS_MIN", 0);
            if (host_io.getenv("ZINC_PREFILL_PROFILE") != null) {
                log.info("ROCm packed-Q8 policy: experts={d} used={d} ffn={} q6={} lm={} q4={} pair={} rms={}", .{
                    d.n_experts,
                    d.n_experts_used,
                    self.use_decode_q8_ffn,
                    self.use_decode_q8_q6,
                    self.use_decode_q8_lm,
                    self.use_decode_q8_q4,
                    self.use_decode_q8_q4_pair,
                    self.use_rocm_rms_q8,
                });
            }
        }
        self.batch_graph_on = shim.cuda_graph_supported() != 0 and envFlag("ZINC_BATCH_GRAPH", false);
        // ROCm launches are submitted immediately to one ordered stream. Gemma
        // MoE does not need a completion event after every small command group:
        // the decode tail (or waitPending fence) drains the entire stream. Avoiding
        // those per-group event records removes queue traffic without reordering a
        // single kernel. Keep an opt-out while this path remains ROCm-specific.
        self.lightweight_rocm_commands = is_rocm and
            envFlag("ZINC_ROCM_LIGHT_COMMANDS", true);
        self.q8_f16_groups = cache_groups;
        self.mirror_plan_bytes = mirror_bytes;
        if (cache_groups.len > 0) self.q8_f16_cache = std.AutoHashMap(usize, CudaBuffer).init(allocator);

        // The 16 GB placement has no room for the F16 K/V that Muse's hipBLAS
        // decode reads, and the per-head kernels read a layer's K and V again
        // for each of the 16 query heads that share them. So there the split
        // kernels start much sooner and take the sliding layers as well.
        self.split_swa = split_ok and sameHeads(geom) and envFlag("ZINC_GEMMA_SPLIT_SWA", small_muse);
        self.tiled_swa = sameHeads(geom) and envFlag("ZINC_GEMMA_TILED_SWA", small_muse);
        if (small_muse) self.q8_gemm_min_t = 1;
        self.prompt_cache_on = envFlag("ZINC_PROMPT_CACHE", small_muse);
        // An override may only lower the threshold: past 16,384 keys the
        // per-head kernels' scores no longer fit their shared memory.
        self.split_min = if (split_ok) @min(envU32("ZINC_GEMMA_SPLIT_MIN", if (small_muse) split_min_small_card else split_min_default), split_min_default) else std.math.maxInt(u32);
        self.split_keys = @max(32, envU32("ZINC_GEMMA_SPLIT_KEYS", if (self.split_swa) split_keys_small_card else split_keys_default));
        errdefer self.q8_f16_planned.deinit(allocator);
        try self.applyPrefillPlan(plan);
        if (max_ctx > self.split_min or global_kv == .q8) {
            self.split_part = try init_guard.createBuffer(self.splitPartBytes(1));
            self.split_part_rows = 1;
        }

        init_guard.commit();
        return self;
    }

    pub fn deinit(self: *ForwardGemma) void {
        if (self.prefill_attn_f16) |*buf| buffer.freeBuffer(buf);
        // The inline loop over Pipelines below costs branches per field.
        @setEvalBranchQuota(64 * @typeInfo(Pipelines).@"struct".field_names.len);
        const a = self.allocator;
        inline for (.{ &self.hidden, &self.norm_buf, &self.q_buf, &self.k_buf, &self.v_buf, &self.attn_out_buf, &self.o_buf, &self.ffn_norm_buf, &self.gate_buf, &self.up_buf, &self.geglu_buf, &self.down_buf, &self.logits_buf, &self.argmax_buf, &self.argmax_partial_buf, &self.inv_freq_swa, &self.inv_freq_full, &self.shared_buf, &self.moe_norm_buf, &self.moe_out_buf, &self.router_logits_buf, &self.router_out_buf }) |b| {
            buffer.freeBuffer(b);
        }
        for (self.kv_k) |*b| buffer.freeBuffer(b);
        for (self.kv_v) |*b| buffer.freeBuffer(b);
        if (self.prefill_attn_scores) |*b| buffer.freeBuffer(b);
        if (self.split_part) |*b| buffer.freeBuffer(b);
        if (self.tiled) |*t| t.deinit();
        if (self.kv_stage_k) |*b| buffer.freeBuffer(b);
        if (self.kv_stage_v) |*b| buffer.freeBuffer(b);
        a.free(self.kv_k);
        a.free(self.kv_v);
        a.free(self.geom);
        a.free(self.host_embed);
        a.free(self.host_router);
        a.free(self.down_scales);
        self.freeBatch();
        self.freeSlotKv();
        if (self.q8_f16_cache) |*cache| {
            var it = cache.valueIterator();
            while (it.next()) |buf| buffer.freeBuffer(buf);
            cache.deinit();
        }
        self.q8_f16_planned.deinit(a);
        a.free(self.q8_f16_groups);
        for (&self.batch_graph) |*bg| if (bg.*) |g| shim.cuda_graph_free(g);
        inline for (@typeInfo(Pipelines).@"struct".field_names) |f| {
            if (comptime std.mem.eql(u8, f, "dmmv")) {
                for (&self.pipes.dmmv) |*p| pipeline.freePipeline(p);
            } else if (comptime std.mem.eql(u8, f, "dmmv_fast")) {
                for (&self.pipes.dmmv_fast) |*p| pipeline.freePipeline(p);
            } else if (comptime std.mem.eql(u8, f, "dmmv_q4k_btok")) {
                for (&self.pipes.dmmv_q4k_btok) |*p| pipeline.freePipeline(p);
            } else if (comptime std.mem.eql(u8, f, "dmmv_q6k_btok")) {
                for (&self.pipes.dmmv_q6k_btok) |*p| pipeline.freePipeline(p);
            } else if (comptime std.mem.eql(u8, f, "dmmv_q5k_btok")) {
                for (&self.pipes.dmmv_q5k_btok) |*p| pipeline.freePipeline(p);
            } else if (comptime std.mem.eql(u8, f, "dmmv_q8_0_btok")) {
                for (&self.pipes.dmmv_q8_0_btok) |*p| pipeline.freePipeline(p);
            } else if (comptime std.mem.eql(u8, f, "gemm")) {
                for (&self.pipes.gemm) |*p| pipeline.freePipeline(p);
            } else {
                pipeline.freePipeline(&@field(self.pipes, f));
            }
        }
        self.* = undefined;
    }

    /// Rows one sequence of `ctx_len` positions holds in layer L's K or V cache.
    fn kvRows(self: *const ForwardGemma, L: u32, ctx_len: u32) u32 {
        const r = self.ringOf(L);
        if (r == 0) return ctx_len;
        return if (self.swa_mirror) 2 * r else r;
    }

    /// Layer L's ring length (0: position p is row p).
    fn ringOf(self: *const ForwardGemma, L: u32) u32 {
        return if (self.geom[L].is_swa) self.swa_ring else 0;
    }

    /// Layer L's cache row for position `pos`.
    fn kvRow(self: *const ForwardGemma, L: u32, pos: u32) u32 {
        const r = self.ringOf(L);
        return if (r == 0) pos else pos % r;
    }

    /// Whether the hipBLAS decode paths can read layer L's window as one run
    /// of rows: always for full-length caches, and for a mirrored ring.
    fn kvWindowContiguous(self: *const ForwardGemma, L: u32) bool {
        return self.ringOf(L) == 0 or self.swa_mirror;
    }

    /// Whether decode over `seq_len` keys on layer L takes the split-key
    /// kernels: past `split_min`, and always on a Q8 cache, which only they
    /// read (init then builds their _q8kv twins as these pipelines).
    /// (ZINC_ROCM_DECODE_Q8_* quantize activations, not the cache.)
    /// They read rows [0, span): on a sliding layer that is its window only
    /// while nothing has left the window, or in a ring, which holds nothing
    /// else (swaRingFor).
    fn useSplit(self: *const ForwardGemma, L: u32, seq_len: u32) bool {
        if (!self.geom[L].is_swa) return seq_len > self.split_min or self.global_kv == .q8;
        return self.split_swa and self.attnSpan(L, seq_len) > self.split_min and
            (self.swa_ring != 0 or seq_len <= self.d.sliding_window);
    }

    /// The key count past which useSplit splits the global layers: none with
    /// a Q8 cache.
    fn splitFrom(self: *const ForwardGemma) u32 {
        return if (self.global_kv == .q8) 0 else self.split_min;
    }

    /// Whether layer L keeps its K/V in Q8.
    fn layerQ8(self: *const ForwardGemma, L: u32) bool {
        return !self.geom[L].is_swa and self.global_kv == .q8;
    }

    /// Bytes of one K or V cache row of layer L: a Q8 row is kv_dim / 32
    /// blocks of a scale and 32 values (init keeps Q8 to multiples of 32).
    fn kvRowBytes(self: *const ForwardGemma, L: u32) usize {
        const kv_dim: usize = self.geom[L].kv_dim;
        return if (self.layerQ8(L)) kv_dim / 32 * 36 else kv_dim * @sizeOf(f32);
    }

    /// Room for `rows` decode rows of F32 staging ahead of a Q8 cache.
    fn ensureKvStage(self: *ForwardGemma, rows: u32) !void {
        if (self.global_kv != .q8 or self.kv_stage_rows >= rows) return;
        if (self.kv_stage_k) |*b| buffer.freeBuffer(b);
        if (self.kv_stage_v) |*b| buffer.freeBuffer(b);
        self.kv_stage_k = null;
        self.kv_stage_v = null;
        self.kv_stage_rows = 0;
        const bytes = @as(usize, rows) * self.d.kv_dim_max * @sizeOf(f32);
        self.kv_stage_k = try buffer.createBuffer(self.ctx, bytes);
        // A failed V allocation leaves no staging, not a K buffer without V.
        errdefer {
            if (self.kv_stage_k) |*b| buffer.freeBuffer(b);
            self.kv_stage_k = null;
            self.kv_stage_v = null;
            self.kv_stage_rows = 0;
        }
        self.kv_stage_v = try buffer.createBuffer(self.ctx, bytes);
        self.kv_stage_rows = rows;
    }

    fn splitPartBytes(self: *const ForwardGemma, rows: u32) usize {
        return @as(usize, rows) * self.d.n_head * split_max * (self.d.head_dim_max + 2) * @sizeOf(f32);
    }

    /// Grow the split-key partial sums to `rows` query rows (splitRows). Call
    /// before recording any work that reads them; in-flight work is drained
    /// before the old buffer is freed.
    fn ensureSplitPart(self: *ForwardGemma, rows: u32) !void {
        if (rows == 0 or (self.split_part != null and self.split_part_rows >= rows)) return;
        self.waitPending();
        if (self.split_part) |*old| buffer.freeBuffer(old);
        self.split_part = null;
        self.split_part_rows = 0;
        self.split_part = try buffer.createBuffer(self.ctx, self.splitPartBytes(rows));
        self.split_part_rows = rows;
    }

    /// Split-key decode over layer L with `rows` query rows whose longest
    /// sequence has `max_seq_len` keys, into `out` [rows, n_head * head_dim].
    /// `seq`: each row's keys come from its slot and position buffers.
    fn splitAttention(self: *ForwardGemma, cmd: *command.CudaCommand, L: u32, rows: u32, max_seq_len: u32, q: *const CudaBuffer, k: *const CudaBuffer, v: *const CudaBuffer, out: SplitOutput, seq: ?[2]*const CudaBuffer, slot_ctx: u32) !void {
        const g = self.geom[L];
        if (self.split_part == null or self.split_part_rows < rows) return error.SplitAttentionNotAllocated;
        const part = &self.split_part.?;
        const keys = self.attnSpan(L, max_seq_len);
        const plan = splitPlan(keys, self.split_keys);
        const push = GemmaSplitPush{
            .head_dim = g.head_dim,
            .n_heads = self.d.n_head,
            .n_kv_heads = g.n_kv_head,
            .seq_len = keys,
            .slot_ctx = slot_ctx,
            .scale_bits = if (self.d.attn_scale != 0) @bitCast(self.d.attn_scale) else 0,
            .chunk = plan.chunk,
            .splits = plan.splits,
        };
        if (seq) |bufs| {
            const pipe = if (g.is_swa) &self.pipes.gemma_attention_split_swa_seq else &self.pipes.gemma_attention_split_seq;
            cmd.dispatch(pipe, .{ g.n_kv_head, plan.splits, rows }, .{ 256, 1, 1 }, &.{ q, k, v, part, bufs[0], bufs[1] }, &push, @sizeOf(GemmaSplitPush), 0);
            switch (out) {
                .row => |dst| cmd.dispatch(&self.pipes.gemma_attention_split_combine_seq, .{ self.d.n_head, rows, 1 }, .{ 256, 1, 1 }, &.{ part, dst, bufs[0] }, &push, @sizeOf(GemmaSplitPush), 0),
                .muse_q8 => |m| cmd.dispatch(&self.pipes.muse_attention_split_combine_q8, .{ self.d.n_head, 1, 1 }, .{ 256, 1, 1 }, &.{ part, m.gate, m.packed_row, bufs[0] }, &push, @sizeOf(GemmaSplitPush), 0),
            }
        } else {
            const pipe = if (g.is_swa) &self.pipes.gemma_attention_split_swa else &self.pipes.gemma_attention_split;
            cmd.dispatch(pipe, .{ g.n_kv_head, plan.splits, rows }, .{ 256, 1, 1 }, &.{ q, k, v, part }, &push, @sizeOf(GemmaSplitPush), 0);
            cmd.dispatch(&self.pipes.gemma_attention_split_combine, .{ self.d.n_head, rows, 1 }, .{ 256, 1, 1 }, &.{ part, out.row }, &push, @sizeOf(GemmaSplitPush), 0);
        }
    }

    /// Shared-memory floats a softmax over `seq_len` keys needs on layer L:
    /// scores are kept relative to the window start.
    fn attnSpan(self: *const ForwardGemma, L: u32, seq_len: u32) u32 {
        const w: u32 = if (self.geom[L].is_swa) self.d.sliding_window else 0;
        return if (w != 0) @min(seq_len, w) else seq_len;
    }

    /// Whether the chunked prefill's per-row attention keeps every layer's
    /// scores over `seq_len` keys in shared memory. Past that only key-tiled
    /// attention (`prefillLong`) runs.
    fn chunkedAttentionFits(self: *const ForwardGemma, seq_len: u32) bool {
        const f4 = @sizeOf(f32);
        // prefillBatchedRange sets use_attn_v2 when it runs; read it as it will.
        const v2 = attnV2FromEnv();
        for (self.geom, 0..) |g, li| {
            const pipe = if (v2 and g.head_dim <= 512)
                &self.pipes.gemma_attention_batched_seq_v2
            else
                &self.pipes.gemma_attention_batched_seq;
            const shared = self.attnSpan(@intCast(li), seq_len) * f4;
            if (shared + shim.cuda_pipeline_shared_mem(pipe.handle) > shim.cuda_max_shared_mem_per_block(self.ctx)) return false;
        }
        return true;
    }

    /// Dequantize one embedding row using the architecture's input convention.
    /// Gemma scales by sqrt(hidden_dim); Muse instead applies a weightless RMSNorm.
    fn prepareEmbeddingRow(self: *ForwardGemma, token: u32, row: []f32) void {
        self.model.dequantEmbeddingRow(token, row);
        if (self.d.is_muse) {
            var sum_sq: f64 = 0.0;
            for (row) |v| sum_sq += @as(f64, v) * @as(f64, v);
            const mean_sq = sum_sq / @as(f64, @floatFromInt(row.len));
            const inv_rms: f32 = @floatCast(1.0 / @sqrt(mean_sq + @as(f64, self.d.rms_eps)));
            for (row) |*v| v.* *= inv_rms;
        } else {
            const embd_scale = std.math.sqrt(@as(f32, @floatFromInt(self.d.n_embd)));
            for (row) |*v| v.* *= embd_scale;
        }
    }

    /// One greedy decode step for `token` at sequence position `pos`.
    pub fn decodeStep(self: *ForwardGemma, token: u32, pos: u32, run_layers: bool) !u32 {
        const d = self.d;
        const ctx = self.ctx;

        // EMBED: architecture-specific dequant/normalization on the CPU, then upload.
        self.prepareEmbeddingRow(token, self.host_embed);
        buffer.upload(ctx, &self.hidden, std.mem.sliceAsBytes(self.host_embed));

        if (run_layers) {
            var L: u32 = 0;
            while (L < d.n_layers) : (L += 1) {
                try self.attentionLayer(L, pos);
                if (d.n_experts > 0 and self.model.getLayer(L, "ffn_gate_inp.weight") != null) {
                    try self.moeFfnBlock(L);
                } else {
                    try self.ffnBlock(L);
                }
                try self.layerOutScale(L);
            }
        }

        // TAIL: final rms_norm → LM head (tied token_embd) → argmax. The final
        // logit soft-cap is monotonic and omitted (greedy argmax unaffected).
        const out_norm = self.model.get("output_norm.weight") orelse return error.MissingTensor;
        const lm_head = self.model.get("output.weight") orelse self.model.get("token_embd.weight") orelse return error.MissingTensor;

        var cmd = try command.beginCommand(ctx);
        const rms = RmsPush{ .N = d.n_embd, .eps = d.rms_eps };
        const lm = DmmvPush{ .M = d.vocab, .K = d.n_embd };
        const lm_idx = dmmvIdx(lm_head.info.type_);
        const q8_lm = is_rocm and self.batch != null and
            self.use_decode_q8_lm and lm_head.info.type_ == .q5_k and
            (d.n_embd & 255) == 0;
        if (q8_lm) {
            if (self.use_rocm_rms_q8) {
                const rms_q8 = RmsQ8Push{ .N = d.n_embd, .eps = d.rms_eps, .T = 1 };
                cmd.dispatch(&self.pipes.rms_norm_quant_q8, .{ 1, 1, 1 }, .{ 1024, 1, 1 }, &.{ &self.hidden, &out_norm.gpu_buffer, &self.norm_buf, &self.batch.?.act_q8 }, &rms_q8, @sizeOf(RmsQ8Push), 0);
            } else {
                cmd.dispatch(&self.pipes.rms_norm, .{ 1, 1, 1 }, .{ gemmaNormBlock(), 1, 1 }, &.{ &self.hidden, &out_norm.gpu_buffer, &self.norm_buf }, &rms, @sizeOf(RmsPush), 0);
                const qp = QuantActPush{ .K = d.n_embd, .T = 1 };
                cmd.dispatch(&self.pipes.quantize_act_q8, .{ ceilDiv(d.n_embd, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &self.norm_buf, &self.batch.?.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
            }
            cmd.dispatch(&self.pipes.dmmv_q5k_q8_fast, .{ d.vocab, 1, 1 }, .{ 64, 1, 1 }, &.{ &lm_head.gpu_buffer, &self.batch.?.act_q8, &self.logits_buf }, &lm, @sizeOf(DmmvPush), 0);
        } else if (lm_idx < 4) {
            cmd.dispatch(&self.pipes.rms_norm, .{ 1, 1, 1 }, .{ gemmaNormBlock(), 1, 1 }, &.{ &self.hidden, &out_norm.gpu_buffer, &self.norm_buf }, &rms, @sizeOf(RmsPush), 0);
            cmd.dispatch(&self.pipes.dmmv_fast[lm_idx], .{ d.vocab, 1, 1 }, .{ 64, 1, 1 }, &.{ &lm_head.gpu_buffer, &self.norm_buf, &self.logits_buf }, &lm, @sizeOf(DmmvPush), 0);
        } else {
            cmd.dispatch(&self.pipes.rms_norm, .{ 1, 1, 1 }, .{ gemmaNormBlock(), 1, 1 }, &.{ &self.hidden, &out_norm.gpu_buffer, &self.norm_buf }, &rms, @sizeOf(RmsPush), 0);
            cmd.dispatch(&self.pipes.dmmv[lm_idx], .{ d.vocab, 1, 1 }, .{ 256, 1, 1 }, &.{ &lm_head.gpu_buffer, &self.norm_buf, &self.logits_buf }, &lm, @sizeOf(DmmvPush), 0);
        }
        self.argmaxDispatch(&cmd, &self.argmax_buf);
        cmd.commitAndWait(); // drains the shared stream incl. the async layer ops
        self.drainPending(); // free the stashed async commands (completion guaranteed)

        var tok: u32 = 0;
        buffer.download(ctx, &self.argmax_buf, std.mem.asBytes(&tok));
        return tok;
    }

    /// Prefill helper (mirrors ForwardCuda.prefillStep): run every layer to
    /// build the KV cache, but SKIP the tail rms_norm + LM head + argmax — a
    /// prompt-internal token's logits are never read. Saves the vocab-sized
    /// head matvec on T-1 of the T prompt tokens; the MoE gemma model (small
    /// active forward, full head) benefits most. Async layer ops drained here;
    /// bit-identical generation.
    pub fn prefillStep(self: *ForwardGemma, token: u32, pos: u32) !void {
        const d = self.d;
        const ctx = self.ctx;
        self.prepareEmbeddingRow(token, self.host_embed);
        buffer.upload(ctx, &self.hidden, std.mem.sliceAsBytes(self.host_embed));
        var L: u32 = 0;
        while (L < d.n_layers) : (L += 1) {
            try self.attentionLayer(L, pos);
            if (d.n_experts > 0 and self.model.getLayer(L, "ffn_gate_inp.weight") != null) {
                try self.moeFfnBlock(L);
            } else {
                try self.ffnBlock(L);
            }
            try self.layerOutScale(L);
        }
        self.waitPending(); // drain async layer ops; no logits for prompt-internal tokens
    }

    // ---- Effort 24: batched-GEMM prefill ------------------------------------

    /// Batched dense-gemma prefill: process ALL T prompt tokens at once, reading
    /// each weight ONCE for all tokens via the gemm_*_tiled_v2 register-blocked
    /// GEMMs (5.9× over the per-token matvec). Returns the last token's argmax
    /// (= the first generated token), exactly like running prefillStep on tokens
    /// [0..T-1] then decodeStep on the last. ADDITIVE: builds its own token-major
    /// scratch and never touches the single-token decode path.
    ///
    /// Dense and MoE Gemma share batched attention. MoE then runs its shared
    /// expert, F32 router, grouped routed experts and residual combination over
    /// the prompt rows. The serial-expert override isolates that FFN while
    /// retaining batched attention; the ROCm serial-prefill override replaces
    /// the whole path. Neither diagnostic reuses the other's norm scratch.
    pub fn prefillBatched(self: *ForwardGemma, tokens: []const u32) !u32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (tokens.len > self.max_ctx) return error.ContextLengthExceeded;
        if (is_rocm and self.d.n_experts > 0 and !self.d.is_muse and
            !envFlag("ZINC_ROCM_GEMMA_MOE_BATCHED_PREFILL", true))
        {
            // The corrected Q5_1/Q8_0 kernels retain partial 128-column tiles.
            // This Gemma/Muse engine's guard applies only to Gemma MoE.
            // Keep the serial opt-out for reference/performance diagnosis.
            // Decide before allocating batched scratch or executing a layer.
            // This entrypoint is shared by CLI and single-slot HTTP prefill;
            // preserve absolute positions and produce logits only for the tail.
            for (tokens[0 .. tokens.len - 1], 0..) |token, position| {
                try self.prefillStep(token, @intCast(position));
            }
            return self.decodeStep(tokens[tokens.len - 1], @intCast(tokens.len - 1), true);
        }
        // Only key-tiled attention reads a Q8 cache in prefill, so every prompt
        // on one takes the long prefill, short ones included. Deliberate: a Q8
        // cache keeps one prefill path. Attending over the batch's staged F32
        // rows instead would be a second numerics path for short prompts.
        self.last_prefill_cached = 0;
        if (tokens.len > self.long_prefill_min or self.global_kv == .q8) return self.prefillLong(tokens);
        self.prompt_checkpoint.valid = false; // the paths below write rows from 0
        // Use the absolute-position chunked path when the model needs a smaller
        // scratch allocation. Allocate and retry before writing any KV.
        const constrained = self.model.placement.host_embeddings;
        if (!constrained and (!is_rocm or self.d.n_experts > 0 or self.d.is_muse))
            return self.prefillBatchedRange(tokens, 0, false, true);
        const limit = if (constrained) @min(tokens.len, rocm_memory_chunk) else tokens.len;
        const requested = bounded_prefill.limit(@intCast(limit), host_io.getenv("ZINC_PREFILL_CHUNK"));
        const capacity = try bounded_prefill.fit(self, requested, ensureBatch);
        const chunked = capacity < tokens.len;
        // Chunks attend to the whole cache so far, which this path's kernel
        // holds in shared memory: near 16K keys only key tiles fit.
        if (chunked and !self.chunkedAttentionFits(@intCast(tokens.len))) return self.prefillLong(tokens);
        if (chunked) log.info("Gemma prefill scratch: {d} tokens per chunk for {d} prompt tokens", .{ capacity, tokens.len });
        var start: usize = 0;
        var next: u32 = 0;
        while (start < tokens.len) {
            const end = @min(tokens.len, start + capacity);
            next = try self.prefillBatchedRange(tokens[start..end], @intCast(start), chunked, end == tokens.len);
            start = end;
        }
        return next;
    }

    /// A prompt longer than `long_prefill_min`, or any prompt on a Q8 cache:
    /// chunks of at most `long_prefill_chunk` tokens, each attending to the
    /// cache written so far. See `long_prefill_min`.
    fn prefillLong(self: *ForwardGemma, tokens: []const u32) !u32 {
        // The chunk comes from the memory estimate for this card, context and
        // slot count (`longPrefillChunk`), not from the memory free now, so a
        // prompt's chunks, and so its logits, do not depend on what else holds
        // memory. Only a failed allocation halves it further.
        const capacity = try bounded_prefill.fit(self, @min(@as(u32, @intCast(tokens.len)), self.long_prefill_chunk), ensureLongBatch);
        log.info("Gemma long prefill: {d} tokens per chunk for {d} prompt tokens", .{ capacity, tokens.len });
        self.long_prefill = true;
        defer self.long_prefill = false;
        const keep = self.prompt_cache_on and self.n_slots == 1 and self.d.n_experts == 0;
        const held = &self.prompt_checkpoint;
        var start: usize = if (keep) held.reuse(tokens, capacity) else 0;
        held.valid = start > 0;
        errdefer held.valid = false;
        if (start > 0) {
            self.copyRings(start, .restore);
            self.last_prefill_cached = start;
            log.info("Reused {d}/{d} prompt tokens from the last request", .{ start, tokens.len });
        }
        // The end of the prompt opens the reply, which the next one replaces.
        const checkpoint = if (keep) (tokens.len -| 64) / capacity * capacity else 0;
        var next: u32 = 0;
        while (start < tokens.len) {
            const end = @min(tokens.len, start + capacity);
            next = try self.prefillBatchedRange(tokens[start..end], @intCast(start), true, end == tokens.len);
            if (end == checkpoint) self.keepPrompt(tokens[0..end], capacity);
            start = end;
        }
        return next;
    }

    /// Keeps the prompt prefix `tokens`, just prefilled in chunks of `chunk`,
    /// for a next prompt that continues it. Short of memory, it prefills in full.
    fn keepPrompt(self: *ForwardGemma, tokens: []const u32, chunk: u32) void {
        const held = &self.prompt_checkpoint;
        held.valid = false;
        held.tokens.resize(self.allocator, tokens.len) catch return;
        @memcpy(held.tokens.items, tokens);
        if (held.rings == null) {
            var bytes: usize = 0;
            for (0..self.d.n_layers) |li| bytes += 2 * self.ringBytes(@intCast(li));
            held.rings = buffer.allocHost(u8, bytes) catch {
                log.warn("No host memory to keep the prompt for the next request ({d} MiB)", .{bytes >> 20});
                return;
            };
        }
        self.copyRings(tokens.len, .save);
        held.chunk = chunk;
        held.valid = true;
    }

    /// Bytes of layer L's K or V ring, mirror included; 0 without a ring.
    fn ringBytes(self: *const ForwardGemma, L: u32) usize {
        return if (self.ringOf(L) == 0) 0 else self.kvRows(L, self.slot_ctx) * self.kvRowBytes(L);
    }

    /// Copies every ring, as `n` prompt tokens left it, to `prompt_checkpoint`
    /// or back. The copies take their place in the stream: ahead of the chunks
    /// that overwrite or read these rows.
    fn copyRings(self: *ForwardGemma, n: usize, way: enum { save, restore }) void {
        var at: usize = 0;
        for (0..self.d.n_layers) |li| {
            const L: u32 = @intCast(li);
            const room = self.ringBytes(L);
            if (room == 0) continue;
            // Before the ring wraps, position p is row p and the rest is unused.
            const bytes = if (self.swa_mirror) room else @min(room, n * self.kvRowBytes(L));
            for ([_]*const CudaBuffer{ &self.kv_k[li], &self.kv_v[li] }) |ring| {
                const host = self.prompt_checkpoint.rings.?[at..][0..bytes];
                switch (way) {
                    .save => buffer.downloadAsync(self.ctx, ring, host),
                    .restore => buffer.uploadAsync(self.ctx, ring, host),
                }
                at += room;
            }
        }
    }

    /// Batch scratch and key-tiled attention scratch for a long-prefill chunk
    /// of T tokens. On failure both are released, so a smaller retry starts
    /// from free memory.
    fn ensureLongBatch(self: *ForwardGemma, T: u32) !void {
        self.ensureTiled(T) catch |err| {
            self.freeBatch();
            return err;
        };
        _ = self.ensureBatch(T) catch |err| {
            self.waitPending();
            if (self.tiled) |*t| t.deinit();
            self.tiled = null;
            return err;
        };
    }

    fn ensureTiled(self: *ForwardGemma, T: u32) !void {
        if (self.tiled) |t| if (t.capacity >= T) return;
        self.waitPending();
        if (self.tiled) |*old| old.deinit();
        self.tiled = null;
        const d = self.d;
        const ctx = self.ctx;
        // Sized for the widest layer without a window.
        var hd: usize = 1;
        var kv_heads: usize = 1;
        for (self.geom) |g| if (!g.is_swa) {
            hd = @max(hd, g.head_dim);
            kv_heads = @max(kv_heads, g.n_kv_head);
        };
        const rows = @as(usize, d.n_head) * T;
        var t = TiledAttentionScratch{ .capacity = T };
        errdefer t.deinit();
        // Scores, probabilities and the K/V tile are sized for a full tile of
        // `tiled_max_keys` keys rather than the first chunk's: every later
        // chunk of a long prompt attends to at least that many keys, so they
        // reach it anyway, and this is allocated once per chunk size. At
        // T = 1,024 on Gemma 4 31B they are 200 MiB of the chunk's scratch,
        // which the chunk fit (bounded_prefill.fit) already counts.
        t.q = try buffer.createBuffer(ctx, rows * hd * 2);
        t.acc = try buffer.createBuffer(ctx, rows * hd * 4);
        t.state = try buffer.createBuffer(ctx, rows * 2 * 4);
        t.scores = try buffer.createBuffer(ctx, rows * tiled_max_keys * 4);
        t.probabilities = try buffer.createBuffer(ctx, rows * tiled_max_keys * 2);
        t.k = try buffer.createBuffer(ctx, kv_heads * tiled_max_keys * hd * 2);
        t.v = try buffer.createBuffer(ctx, kv_heads * tiled_max_keys * hd * 2);
        t.sinks = try buffer.createBuffer(ctx, @as(usize, d.n_head) * 4);
        const nan = try self.allocator.alloc(f32, d.n_head);
        defer self.allocator.free(nan);
        @memset(nan, std.math.nan(f32));
        buffer.upload(ctx, &t.sinks, std.mem.sliceAsBytes(nan));
        self.tiled = t;
    }

    /// Causal attention of T query rows at positions [base, base + T) over
    /// layer L's cache rows [0, base + T), in tiles of at most
    /// `tiled_max_keys` keys: f16 GEMMs with f32 accumulation and an online
    /// softmax (the Qwen engine's f32BlasAttention).
    ///
    /// Ordering: the kernels (`cmd.dispatch`) and the hipBLAS/cuBLAS GEMMs
    /// (`shim.cuda_cublas_hgemm_strided_batched`) run in program order on one
    /// stream. `cmd.dispatch` launches at once on the command's stream
    /// (command.zig `dispatch` -> the shim's `cuda_dispatch`, which calls
    /// hipModuleLaunchKernel / cuLaunchKernel on `cmd->stream`); every command
    /// takes the context's only stream (`cuda_begin_command`); and the shim
    /// binds the BLAS handle to that stream when it creates the context
    /// (`hipblasSetStream` / `cublasSetStream`, the only calls that set it).
    /// `cmd` must come from `self.ctx`, whose handle the GEMMs use.
    /// A sliding layer's rows see only its window: `stage` holds the chunk's own
    /// K/V when the cache is a ring that does not have them yet.
    fn tiledAttention(self: *ForwardGemma, cmd: *command.CudaCommand, L: u32, T: u32, base: u32, b: *BatchScratch, stage: ?[2]*const CudaBuffer) !void {
        const d = self.d;
        const g = self.geom[L];
        const s = if (self.tiled) |*t| t else return error.TiledAttentionNotAllocated;
        if (s.capacity < T) return error.TiledAttentionNotAllocated;
        const total = base + T;
        // From the first key the chunk's first row sees.
        const window: u32 = if (g.is_swa) d.sliding_window else 0;
        const first: u32 = if (window != 0) (base + 1) -| window else 0;
        const span = total - first;
        // Equal key tiles: 1500 keys run as 2 x 768, not 1024 + a mostly masked 1024.
        const keys = @min(tiled_max_keys, ceilDiv(ceilDiv(span, ceilDiv(span, tiled_max_keys)), 64) * 64);
        var push = Q8BlasPush{ .hd = g.head_dim, .heads = d.n_head, .kv_heads = g.n_kv_head, .rows = T, .scale = if (d.attn_scale != 0) @bitCast(d.attn_scale) else 0, .sink = 0, .base = base, .start = first, .keys = keys };
        const n = d.n_head * T * g.head_dim;
        cmd.dispatch(&self.pipes.tiled_prepare_q, .{ ceilDiv(n, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &b.q, &s.q, &s.acc, &s.state }, &push, @sizeOf(Q8BlasPush), 0);
        const rows = (d.n_head / g.n_kv_head) * T; // query rows per KV head
        const q_stride: i64 = @as(i64, rows) * g.head_dim;
        const kv_stride: i64 = @as(i64, keys) * g.head_dim;
        const score_stride: i64 = @as(i64, rows) * keys;
        while (push.start < total) : (push.start += keys) {
            const ring_push = RingBlasPush{ .b = push, .window = window, .ring = self.ringOf(L), .stage_base = if (stage != null) base else no_kv_row };
            const kv_grid = .{ ceilDiv(g.n_kv_head * keys * g.head_dim, 1024), 1, 1 };
            if (window != 0) {
                const staged: [2]*const CudaBuffer = stage orelse .{ &self.kv_k[L], &self.kv_v[L] };
                cmd.dispatch(&self.pipes.tiled_prepare_kv_ring, kv_grid, .{ 256, 1, 1 }, &.{ &self.kv_k[L], &self.kv_v[L], staged[0], staged[1], &s.k, &s.v }, &ring_push, @sizeOf(RingBlasPush), 0);
            } else {
                cmd.dispatch(&self.pipes.tiled_prepare_kv, kv_grid, .{ 256, 1, 1 }, &.{ &self.kv_k[L], &self.kv_v[L], &s.k, &s.v }, &push, @sizeOf(Q8BlasPush), 0);
            }
            shim.cuda_cublas_hgemm_strided_batched(self.ctx, 1, 0, keys, rows, g.head_dim, s.k.handle, 0, g.head_dim, kv_stride, s.q.handle, 0, g.head_dim, q_stride, s.scores.handle, 0, keys, score_stride, g.n_kv_head, 0);
            if (window != 0) {
                cmd.dispatch(&self.pipes.tiled_softmax_window, .{ d.n_head, T, 1 }, .{ 256, 1, 1 }, &.{ &s.scores, &s.acc, &s.state, &s.probabilities }, &ring_push, @sizeOf(RingBlasPush), 0);
            } else {
                cmd.dispatch(&self.pipes.tiled_softmax, .{ d.n_head, T, 1 }, .{ 256, 1, 1 }, &.{ &s.scores, &s.acc, &s.state, &s.probabilities }, &push, @sizeOf(Q8BlasPush), 0);
            }
            shim.cuda_cublas_hgemm_strided_batched(self.ctx, 0, 0, g.head_dim, rows, keys, s.v.handle, 0, g.head_dim, kv_stride, s.probabilities.handle, 0, keys, score_stride, s.acc.handle, 0, g.head_dim, q_stride, g.n_kv_head, 1);
        }
        cmd.dispatch(&self.pipes.tiled_finish, .{ ceilDiv(n, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &s.acc, &s.state, &s.sinks, &b.attn_out }, &push, @sizeOf(Q8BlasPush), 0);
    }

    fn prefillBatchedRange(self: *ForwardGemma, tokens: []const u32, base_position: u32, chunked: bool, last_chunk: bool) !u32 {
        const d = self.d;
        const ctx = self.ctx;
        const T: u32 = @intCast(tokens.len);
        const f4 = @sizeOf(f32);
        const moe = d.n_experts > 0; // gemma-26b-a4b: batched attn + per-token MoE FFN
        const profile = host_io.getenv("ZINC_PREFILL_PROFILE") != null;
        var prof_attn: i64 = 0;
        var prof_shared: i64 = 0;
        var prof_router: i64 = 0;
        var prof_routed: i64 = 0;
        var prof_combine: i64 = 0;
        var prof_dense: i64 = 0;
        // Cycle 11: fp16 tensor-core GEMM for the dense Q4_K projections/FFN.
        // Read once here so gemmDispatch can pick the kernel per weight without a
        // getenv per launch.
        // Effort 26 cycle 1: DEFAULT ON. Re-profiling on the RTX 5090 (Blackwell)
        // showed gemma-31b dense prefill is COMPUTE-bound (~100% util at full
        // 2850 MHz boost), not launch-bound — so the tensor-core GEMM is a real
        // end-to-end win here (+24% prefill, ABBA x3, 5090; catalog 5/5
        // token-correct). Effort 24 found it neutral on the 4090 (weaker fp16 TC),
        // never negative, so defaulting on is safe there. Opt out with
        // ZINC_BATCHED_TC=0/off/false/no (the A/B kill-switch back to the
        // f32 register-tiled GEMM).
        // The hand-written WMMA kernels are CUDA-only; their ROCm symbols are
        // deliberate no-op stubs. ROCm uses the register-tiled path for short
        // prompts and hipBLAS once the batch reaches cublas_min_t.
        self.use_tc = !is_rocm and tcDefaultOn();
        // Effort 26 cycle 9: dense Q4_K prefill GEMMs run on cuBLAS fp16 tensor
        // cores (dequant W→fp16 + cublasGemmEx). DEFAULT-ON (opt out
        // ZINC_BATCHED_CUBLAS=0/off/false/no) — validated catalog 5/5 token-correct
        // and +76% on gemma-31b dense prefill @T=512 (the effort's #1 gap row),
        // neutral on gemma-26b. Gated on T >= cublas_min_t in gemmDispatchA so
        // short prompts keep the proven gemm_q4k_tc path.
        self.use_cublas = !self.model.placement.host_embeddings and cublasDefaultOn();
        // Effort 26 cycle 10: extend the cuBLAS prefill GEMM to Q6_K dense weights
        // (gemma-31b ffn_down — ~1/7 of the dense GEMM, still on gemm_q6k_tc_f16a
        // after cycle 9). DEFAULT-ON when cuBLAS is on; ZINC_BATCHED_CUBLAS_NOQ6
        // forces Q6_K back to the hand TC kernel (the cycle-10 A/B kill-switch).
        self.use_cublas_q6 = self.use_cublas and host_io.getenv("ZINC_BATCHED_CUBLAS_NOQ6") == null;
        // Cycle 12 A/B knob: ZINC_BATCHED_TC_PLAIN forces the cycle-11 plain TC
        // GEMM (f32 activation re-read per M-block) instead of the cycle-12 f16-A
        // path (activation pre-converted to fp16 once). Lets us measure the f16-A
        // memory-traffic win in isolation. Unset → the f16-A path (cycle 12 default).
        self.use_tc_plain = host_io.getenv("ZINC_BATCHED_TC_PLAIN") != null;
        // Cycle 13 A/B knob: ZINC_BATCHED_TC_NOQ6 forces the dense Q6_K GEMMs
        // (ffn_down etc.) back onto the f32 register-tiled gemm_q6k_tiled_v2 even
        // when the TC path is on — lets us measure the Q6_K-on-TC increment in
        // isolation (= cycle-12 behavior: Q4_K on TC, Q6_K on f32). Unset → Q6_K
        // also runs the fp16 TC f16-A kernel (cycle 13 default).
        self.use_tc_q6 = host_io.getenv("ZINC_BATCHED_TC_NOQ6") == null;
        // Cycle 14 A/B knob: ZINC_BATCHED_TC_M128 opts INTO the wider 128x64 Q4_K
        // TC kernel (gemm_q4k_tc_f16a_m128). It halves the dominant f16-A re-read
        // (grid.x = M/128 vs M/64) but its 44 KB static shared caps occupancy at 1
        // block/SM → NEGATIVE: -11.8% on gemma-31b (ABBA x2, 4090). Default unset →
        // the proven 64x64 gemm_q4k_tc_f16a (cycle 12). plain-TC (A/B above) overrides.
        self.use_tc_m128 = host_io.getenv("ZINC_BATCHED_TC_M128") != null;
        // Cycle 15: the 8 KB-shared Q4_K TC kernel (gemm_q4k_tc_f16a_lowsmem) is now
        // the DEFAULT. Cycle 14's m128 result proved this GEMM is occupancy-bound; the
        // prior m64 kernel's 24 KB shared (dominated by the 16 KB float Cs output stage)
        // caps it at 2 blocks/SM. The lowsmem kernel reuses the dead Ws+As region for a
        // two-phase Cs store → 8 KB → ~3x occupancy → +11.6% on gemma-31b (ABBA x2, 4090),
        // byte-identical output (verified: GEN_IDS identical to m64 on collapsed + varied
        // prompts). ZINC_BATCHED_TC_M64 is the A/B kill-switch back to the prior 24 KB
        // kernel (gemm_q4k_tc_f16a, cycle 12 default). m128/plain-TC (above) override it.
        self.use_tc_m64 = host_io.getenv("ZINC_BATCHED_TC_M64") != null;
        // Cycle 16: the 8 KB-shared Q6_K TC kernel (gemm_q6k_tc_f16a_lowsmem) applies the
        // cycle-15 two-phase-Cs occupancy trick (24 KB→8 KB shared, 2→~8 blocks/SM) to the
        // dense gemma-31b ffn_down Q6_K GEMM (idx 2). Byte-identical to the default 24 KB m64
        // Q6_K kernel (gemm_q6k_tc_f16a) — but unlike the Q4_K lowsmem win it is perf-NEUTRAL
        // (in-noise): the Q6_K GEMM is only ~1/7 of the dense work, so its occupancy win is
        // below the box's ±10% boost floor (2 ABBA runs nominally -1%/-5%, ranges overlapping).
        // → kept OPT-IN; ZINC_BATCHED_TC_Q6_LOWSMEM opts into it, the proven m64 kernel stays default.
        self.use_tc_q6_lowsmem = host_io.getenv("ZINC_BATCHED_TC_Q6_LOWSMEM") != null;
        // Cycle 17: ZINC_BATCHED_TC_M128_LOWSMEM opts into the wider 128x64 M-tile Q4_K TC
        // kernel that ALSO uses the low-shared two-phase Cs trick — the synthesis of cycle 14
        // (halve the dominant f16-A re-read via grid.x=M/128) and cycle 15 (12 KB shared →
        // ~6 blocks/SM, avoiding the 44 KB→1 block/SM occupancy collapse that made plain m128
        // -11.8%). Byte-identical to the lowsmem default; if measured faster it becomes default.
        self.use_tc_m128_lowsmem = host_io.getenv("ZINC_BATCHED_TC_M128_LOWSMEM") != null;
        // Cycle 18: ZINC_BATCHED_EXPERTS_GROUPED routes the gemma-26b MoE routed-expert
        // matvecs through the GROUPED kernels (build_expert_order sorts the T*n_used
        // (token,slot) work-items by expert id so each expert's Q4_K/Q5_1 weight stays
        // L2-resident across all the tokens routed to it — a memory-traffic win beyond
        // the cycle-8 launch batching). Byte-identical output (same per-block math; each
        // output computed once). Off → the proven cycle-8 _batched matvecs.
        self.use_grouped = host_io.getenv("ZINC_BATCHED_EXPERTS_GROUPED") != null;
        // DEFAULT-ON (opt out ZINC_ATTN_V2=0/off/false/no): coalesced warp-per-key
        // prefill attention — validated token-identical to the naive kernel + ~+8%
        // gemma-26b prefill on the 5090 (softmax was 271ms/28% of prefill).
        self.use_attn_v2 = attnV2FromEnv();
        self.use_tc_experts = moeTcDefaultOn();
        self.tc_experts_forced = moeTcForced();
        if (is_rocm) self.moe_tc_min_t = 16;
        // Cycle 19: ZINC_BATCHED_TC_SHAREA shares one f32→f16 activation recast across
        // the GEMMs that read the SAME input on the TC path (attn Q/K/V all read b.norm;
        // FFN/shared-expert gate+up both read b.ffn_norm). With it on, only the FIRST GEMM
        // of each group runs f32_to_f16 into act_f16; the rest reuse it (a_preconv=true).
        // Byte-identical (same downcast bits, act_f16 untouched between the group's GEMMs,
        // stream-ordered reuse) — removes 2 recast launches/attn layer + 1/FFN + 1/shared.
        self.use_tc_sharea = host_io.getenv("ZINC_BATCHED_TC_SHAREA") != null;
        // Cycle 21: ZINC_BATCHED_TC_NORMF16 — the heavier half of the activation-fp16
        // lever: the norm/GeGLU producers EMIT fp16 (rms_norm_f16/geglu_f16) into act_f16
        // so every dense TC GEMM reading a produced activation skips its f32→fp16 recast
        // entirely (the O projection, whose input is the f32 attention output, still
        // recasts). Byte-identical to the per-GEMM-recast TC path; only meaningful with
        // ZINC_BATCHED_TC. Implies the shared-A reuse for the consumer GEMMs.
        self.use_tc_normf16 = host_io.getenv("ZINC_BATCHED_TC_NORMF16") != null;

        const b = try self.ensureBatch(T);

        // EMBED all T tokens into hidden [T, n_embd] (dequant row, scale, upload).
        const host = try self.allocator.alloc(f32, @as(usize, T) * d.n_embd);
        defer self.allocator.free(host);
        for (0..T) |t| {
            const row = host[t * d.n_embd ..][0..d.n_embd];
            self.prepareEmbeddingRow(tokens[t], row);
        }
        buffer.upload(ctx, &b.hidden, std.mem.sliceAsBytes(host));
        if (chunked) {
            const positions = try self.allocator.alloc(u32, T);
            defer self.allocator.free(positions);
            for (positions, 0..) |*position, row| position.* = base_position + @as(u32, @intCast(row));
            buffer.upload(ctx, &b.positions, std.mem.sliceAsBytes(positions));
            @memset(positions, 0);
            buffer.upload(ctx, &b.slots, std.mem.sliceAsBytes(positions));
        }

        var L: u32 = 0;
        while (L < d.n_layers) : (L += 1) {
            if (profile) self.waitPending();
            const attn_start = host_io.milliTimestamp();
            if (host_io.getenv("ZINC_GEMMA_ATTN_PREFILL_SERIAL") != null) {
                self.waitPending();
                const saved_hidden = self.hidden;
                var t: u32 = 0;
                while (t < T) : (t += 1) {
                    self.hidden = try buffer.aliasBuffer(&b.hidden, @as(usize, t) * d.n_embd * f4, d.n_embd * f4);
                    try self.attentionLayer(L, base_position + t);
                    buffer.freeBuffer(&self.hidden);
                }
                self.hidden = saved_hidden;
            } else {
                try self.attentionLayerBatched(L, T, b, base_position, chunked);
            }
            if (profile) {
                self.waitPending();
                prof_attn += host_io.milliTimestamp() - attn_start;
            }
            // Cycle 10: every batched-prefill block now COMMITS ASYNC on the single
            // shared CUstream (attention/shared/ffn no longer commitAndWait per layer),
            // so the CPU never blocks between layers — the same ~0.4ms WSL2 sync round-
            // trips (and the boost-starvation their idle gaps cause) that the decode
            // async ring removes are gone from prefill too. The stream still serializes
            // the GPU in submission order, so cross-layer buffer reuse is byte-identical;
            // the per-token MoE FALLBACK path (non-`pre`) still commitAndWaits internally
            // around its host id readback. All stashed commands are freed by the single
            // waitPending() before the tail (ring depth = blocks/layer × n_layers ≈ 5×48
            // for gemma-26b MoE, well under the 1024 ring; submit() syncs if it ever fills).
            // FFN type is per LAYER (a MoE model may carry dense layers): exactly
            // mirror the per-token path's `n_experts>0 && ffn_gate_inp present` test.
            const layer_is_moe = moe and self.model.getLayer(L, "ffn_gate_inp.weight") != null;
            if (layer_is_moe) {
                if (host_io.getenv("ZINC_GEMMA_MOE_PREFILL_SERIAL") != null) {
                    // Diagnostic/reference arm: retain batched attention, then run
                    // the proven single-token MoE block over each token row. This
                    // isolates the batched MoE stages without changing attention.
                    self.waitPending();
                    const saved_hidden = self.hidden;
                    // Batched attention writes its norms into batched scratch.
                    // The single-token block must compute its own norms instead
                    // of reusing the decode-only fused normalization buffers.
                    const saved_fused_norm = self.fuse_attn_moe_norm;
                    self.fuse_attn_moe_norm = false;
                    defer self.fuse_attn_moe_norm = saved_fused_norm;
                    var t: u32 = 0;
                    while (t < T) : (t += 1) {
                        self.hidden = try buffer.aliasBuffer(&b.hidden, @as(usize, t) * d.n_embd * f4, d.n_embd * f4);
                        try self.moeFfnBlock(L);
                        try self.layerOutScale(L);
                        buffer.freeBuffer(&self.hidden);
                    }
                    self.hidden = saved_hidden;
                    continue;
                }
                // The gemma4-MoE FFN is batched in stages over all T tokens, each a
                // bit-identical twin of the per-token path: the Q8_0 shared expert
                // (cycle 6 → b.shared), the F32 router (cycle 7 → b.router_table), the
                // routed gate/up/down expert matvecs (cycle 8 → b.down_e), and — cycle
                // 9 — the accumulate + post_ffw_norm + residual combine + output scale
                // (`moeRoutedCombineBatched`, the last per-token launches). With all
                // four batched, the prefill MoE FFN has NO per-token loop on the GPU-
                // side async expert path: each stage reads the batched streams in place.
                const shared_start = host_io.milliTimestamp();
                try self.sharedExpertBatched(L, T, b);
                if (profile) {
                    self.waitPending();
                    prof_shared += host_io.milliTimestamp() - shared_start;
                }
                const wgu = self.layer(L, "ffn_gate_up_exps.weight");
                const wde = self.layer(L, "ffn_down_exps.weight");
                // The batched router + routed-expert matvecs + combine run only on the
                // GPU-side async expert path (Q4_K gate_up + Q5_1 down); the host-
                // readback fallback keeps its per-token router/experts/combine loop.
                const pre = dmmvIdx(wgu.info.type_) == 0 and dmmvIdx(wde.info.type_) == 5;
                if (pre) {
                    const router_start = host_io.milliTimestamp();
                    try self.routerBatched(L, T, b);
                    if (profile) {
                        self.waitPending();
                        prof_router += host_io.milliTimestamp() - router_start;
                    }
                    const routed_start = host_io.milliTimestamp();
                    if (self.use_tc_experts and (self.tc_experts_forced or T >= self.moe_tc_min_t)) {
                        try self.moeRoutedExpertsTC(L, T, b);
                    } else if (self.use_grouped) {
                        try self.moeRoutedExpertsGrouped(L, T, b);
                    } else {
                        try self.moeRoutedExpertsBatched(L, T, b);
                    }
                    if (profile) {
                        self.waitPending();
                        prof_routed += host_io.milliTimestamp() - routed_start;
                    }
                    const combine_start = host_io.milliTimestamp();
                    try self.moeRoutedCombineBatched(L, T, b);
                    if (profile) {
                        self.waitPending();
                        prof_combine += host_io.milliTimestamp() - combine_start;
                    }
                } else {
                    // Fallback (non-Q4_K/Q5_1 experts): the router + routed matvecs are
                    // NOT batched, so loop the per-token combine, aliasing self.hidden /
                    // self.shared_buf to this token's batched slices (b.shared holds the
                    // already-batched shared expert; moeRoutedCombine computes this
                    // token's router + experts + combine into the single-token scratch).
                    const saved_hidden = self.hidden;
                    const saved_shared = self.shared_buf;
                    var t: u32 = 0;
                    while (t < T) : (t += 1) {
                        self.hidden = try buffer.aliasBuffer(&b.hidden, @as(usize, t) * d.n_embd * f4, d.n_embd * f4);
                        self.shared_buf = try buffer.aliasBuffer(&b.shared, @as(usize, t) * d.n_embd * f4, d.n_embd * f4);
                        try self.moeRoutedCombine(L, false, false);
                        try self.layerOutScale(L); // MoE's final write is scale_accumulate → standalone scale
                        buffer.freeBuffer(&self.hidden);
                        buffer.freeBuffer(&self.shared_buf);
                    }
                    self.hidden = saved_hidden;
                    self.shared_buf = saved_shared;
                }
            } else {
                const dense_start = host_io.milliTimestamp();
                try self.ffnBlockBatched(L, T, b);
                if (profile) {
                    self.waitPending();
                    prof_dense += host_io.milliTimestamp() - dense_start;
                }
                // dense layer_output_scale is folded into the post-ffn norm+residual.
            }
        }
        // Drain every layer's stashed async commands (attention/shared/ffn/MoE) before
        // the (synchronous) tail — the dense path now uses the ring too (cycle 10).
        self.waitPending();
        if (profile) {
            std.log.info("PREFILL_PROFILE: attn={d}ms shared={d}ms router={d}ms routed={d}ms combine={d}ms dense={d}ms total={d}ms (T={d})", .{
                prof_attn,
                prof_shared,
                prof_router,
                prof_routed,
                prof_combine,
                prof_dense,
                prof_attn + prof_shared + prof_router + prof_routed + prof_combine + prof_dense,
                T,
            });
        }

        // TAIL on the last token only: rms_norm → LM head → argmax. Reuse the
        // single-token decode scratch (norm_buf/logits_buf/argmax_buf) on the
        // last token's slice of the batched hidden stream.
        if (!last_chunk) return 0;
        const last = T - 1;
        const out_norm = self.model.get("output_norm.weight") orelse return error.MissingTensor;
        const lm_head = self.model.get("output.weight") orelse self.model.get("token_embd.weight") orelse return error.MissingTensor;
        var hid_last = try buffer.aliasBuffer(&b.hidden, @as(usize, last) * d.n_embd * f4, d.n_embd * f4);
        defer buffer.freeBuffer(&hid_last);

        var cmd = try command.beginCommand(ctx);
        const rms = RmsPush{ .N = d.n_embd, .eps = d.rms_eps };
        cmd.dispatch(&self.pipes.rms_norm, .{ 1, 1, 1 }, .{ gemmaNormBlock(), 1, 1 }, &.{ &hid_last, &out_norm.gpu_buffer, &self.norm_buf }, &rms, @sizeOf(RmsPush), 0);
        const lm = DmmvPush{ .M = d.vocab, .K = d.n_embd };
        const lm_idx = dmmvIdx(lm_head.info.type_);
        if (lm_idx < 4) {
            cmd.dispatch(&self.pipes.dmmv_fast[lm_idx], .{ d.vocab, 1, 1 }, .{ 64, 1, 1 }, &.{ &lm_head.gpu_buffer, &self.norm_buf, &self.logits_buf }, &lm, @sizeOf(DmmvPush), 0);
        } else {
            cmd.dispatch(&self.pipes.dmmv[lm_idx], .{ d.vocab, 1, 1 }, .{ 256, 1, 1 }, &.{ &lm_head.gpu_buffer, &self.norm_buf, &self.logits_buf }, &lm, @sizeOf(DmmvPush), 0);
        }
        self.argmaxDispatch(&cmd, &self.argmax_buf);
        cmd.commitAndWait();

        var tok: u32 = 0;
        buffer.download(ctx, &self.argmax_buf, std.mem.asBytes(&tok));
        return tok;
    }

    /// Server-mode batched prefill. Run the normal token-major prefill directly
    /// against one sequence's region of the slot KV cache, so the first decode
    /// step can continue at `tokens.len` without copying or replaying the prompt.
    pub fn prefillBatchedSlot(self: *ForwardGemma, tokens: []const u32, slot: u32) !u32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (slot >= self.n_slots) return error.InvalidSlot;
        if (tokens.len > self.slot_ctx) return error.ContextLengthExceeded;

        // Gemma MoE serving is intentionally limited to one active slot and its
        // decodeBatch path delegates to decodeStep, which reads the canonical
        // single-sequence KV cache. Populate that same cache during prefill. The
        // previous slot alias wrote the prompt into kv_*_slots and then restored
        // kv_k/kv_v, leaving decodeStep to attend to an empty/stale history.
        if (self.d.n_experts > 0) {
            if (self.n_slots != 1 or slot != 0) return error.Unsupported;
            return self.prefillBatched(tokens);
        }

        const slot_k = self.kv_k_slots orelse return error.SlotKvNotAllocated;
        const slot_v = self.kv_v_slots orelse return error.SlotKvNotAllocated;
        const n_layers: usize = self.d.n_layers;

        // Preserve the owning descriptors while `prefillBatched` uses a view
        // beginning at the chosen slot. With one slot, both views refer to the
        // same allocation; concurrent slots retain separate regions.
        const saved_k = self.kv_k;
        const saved_v = self.kv_v;
        const alias_k = try self.allocator.alloc(CudaBuffer, n_layers);
        var made_k: usize = 0;
        defer {
            for (alias_k[0..made_k]) |*b| buffer.freeBuffer(b);
            self.allocator.free(alias_k);
        }
        const alias_v = try self.allocator.alloc(CudaBuffer, n_layers);
        var made_v: usize = 0;
        defer {
            for (alias_v[0..made_v]) |*b| buffer.freeBuffer(b);
            self.allocator.free(alias_v);
        }
        for (0..n_layers) |li| {
            // A sliding layer's ring view spans the slot's whole ring.
            const L: u32 = @intCast(li);
            const rows: usize = if (self.ringOf(L) != 0) self.kvRows(L, self.slot_ctx) else tokens.len;
            const row_bytes = self.kvRowBytes(L);
            const bytes = rows * row_bytes;
            const off = @as(usize, slot) * self.kvRows(L, self.slot_ctx) * row_bytes;
            alias_k[li] = try buffer.aliasBuffer(&slot_k[li], off, bytes);
            made_k += 1;
            alias_v[li] = try buffer.aliasBuffer(&slot_v[li], off, bytes);
            made_v += 1;
        }

        self.kv_k = alias_k;
        self.kv_v = alias_v;
        defer {
            // `prefillBatched` drains its async command ring before returning.
            // LIFO: restore before the earlier defers release each view once.
            self.kv_k = saved_k;
            self.kv_v = saved_v;
        }

        const tok = try self.prefillBatched(tokens);

        // `prefillBatched` populated the canonical fp32 slot cache. Seed the
        // persistent half mirror once so long-context decode can use hipBLAS
        // without converting the entire history on every token. Decode appends
        // future K/V rows to both representations in muse_norm_qkv_seq.
        if (self.kv_k_f16_slots) |slot_k16| {
            const slot_v16 = self.kv_v_f16_slots.?;
            var cmd = try command.beginCommand(self.ctx);
            for (0..n_layers) |li| {
                const L: u32 = @intCast(li);
                const kv_dim = self.geom[li].kv_dim;
                // A ring layer converts its whole ring: rows hold positions by residue.
                const rows: usize = if (self.ringOf(L) != 0) self.kvRows(L, self.slot_ctx) else tokens.len;
                // The conversion kernel takes 32-bit element counts and offsets.
                const n = std.math.cast(u32, rows * kv_dim) orelse return error.ContextLengthExceeded;
                const offset = std.math.cast(u32, @as(usize, slot) * self.kvRows(L, self.slot_ctx) * kv_dim) orelse return error.ContextLengthExceeded;
                const push = KvF16Push{ .N = n, .offset = offset };
                cmd.dispatch(&self.pipes.muse_kv_f32_to_f16, .{ ceilDiv(n, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &slot_k[li], &slot_v[li], &slot_k16[li], &slot_v16[li] }, &push, @sizeOf(KvF16Push), 0);
            }
            cmd.commitAndWait();
        }
        return tok;
    }

    /// Batched attention block: pre-norm + Q/K/V projections + O projection via
    /// GEMM over all T tokens; per-head Q·K·V normalize, RoPE, KV write and the
    /// causal softmax LOOPED per token (reusing the single-token kernels through
    /// token-major aliases). Mirrors `attentionLayer` op-for-op so the output is
    /// the same residual stream, batched. One stream-ordered command per layer.
    /// hipBLAS prefill attention on ROCm. The per-(head, query) kernel re-reads
    /// K and V for every query; at 357 tokens it was a quarter of a Gemma 4 31B
    /// prefill (rocprofv3: 135 of 549 ms). ZINC_GEMMA_BLAS_PREFILL_ATTN=0 opts out.
    /// Gemma only: Muse measured -1.3% at 190 tokens (+2.5% at 330).
    fn blasPrefillAttnOn(self: *const ForwardGemma, T: u32, g: LayerGeom) bool {
        if (comptime !is_rocm) return false;
        if (self.d.is_muse or T < blas_prefill_attn_min_t or g.n_kv_head == 0) return false;
        if (self.d.n_head % g.n_kv_head != 0) return false;
        return envFlag("ZINC_GEMMA_BLAS_PREFILL_ATTN", true);
    }

    /// Causal (optionally sliding-window) attention for prompt tokens [0, T) as
    ///   S = Q·K^T  (strided-batched SGEMM, one call per head slot j in a GQA group)
    ///   P = causal softmax(S * scale)  (gemma_attention_softmax_causal_f32)
    ///   O = P·V    (strided-batched SGEMM)
    /// Queries are processed in chunks so the score buffer stays near
    /// blas_prefill_attn_score_floats. Layouts: Q/O token-major [T, n_head, hd];
    /// K/V cache [ctx, n_kv_head, hd]; scores [n_head][rows][keys].
    /// `k_src`/`v_src` hold the prompt's K/V rows [0, T): the layer's cache, or
    /// the staged rows of a sliding layer that keeps a ring.
    fn blasPrefillAttention(self: *ForwardGemma, cmd: *command.CudaCommand, L: u32, T: u32, b: *BatchScratch, window: u32, k_src: *const CudaBuffer, v_src: *const CudaBuffer) !void {
        const d = self.d;
        const g = self.geom[L];
        const hd = g.head_dim;
        const n_head = d.n_head;
        const n_kv = g.n_kv_head;
        const group = n_head / n_kv;
        const f4 = @sizeOf(f32);
        const rows_budget: usize = @max(@as(usize, 16), blas_prefill_attn_score_floats / (@as(usize, n_head) * T));
        const chunk: u32 = @intCast(@min(@as(usize, T), rows_budget));
        const need_bytes = @as(usize, n_head) * chunk * T * f4;
        if (self.prefill_attn_scores == null or self.prefill_attn_scores_bytes < need_bytes) {
            self.waitPending();
            if (self.prefill_attn_scores) |*old| buffer.freeBuffer(old);
            self.prefill_attn_scores = try buffer.createBuffer(self.ctx, need_bytes);
            self.prefill_attn_scores_bytes = need_bytes;
        }
        const scores = &self.prefill_attn_scores.?;
        if (is_rocm and envFlag("ZINC_ROCM_GEMMA_ATTN_F16", true)) {
            return self.blasPrefillAttentionF16(cmd, L, T, b, window, chunk, scores, k_src, v_src);
        }
        var t0: u32 = 0;
        while (t0 < T) : (t0 += chunk) {
            const rows = @min(chunk, T - t0);
            const keys = t0 + rows;
            const head_stride: i64 = @as(i64, rows) * keys;
            var j: u32 = 0;
            while (j < group) : (j += 1) {
                // S_h(i, r) = K_g(i, :) · Q_h(t0 + r, :), batched over groups g (h = g*group + j).
                shim.cuda_cublas_sgemm_strided_batched(
                    self.ctx,
                    1,
                    0,
                    keys,
                    rows,
                    hd,
                    k_src.handle,
                    0,
                    g.kv_dim,
                    hd,
                    b.q.handle,
                    (@as(usize, t0) * g.q_dim + @as(usize, j) * hd) * f4,
                    g.q_dim,
                    @as(i64, group) * hd,
                    scores.handle,
                    @as(usize, j) * @as(usize, @intCast(head_stride)) * f4,
                    keys,
                    @as(i64, group) * head_stride,
                    n_kv,
                    0.0,
                );
            }
            const sp = GemmaAttnSoftmaxCausalPush{
                .head_dim = hd,
                .n_rows = rows,
                .row_stride = keys,
                .q_base = t0,
                .scale_bits = if (d.attn_scale != 0) @bitCast(d.attn_scale) else 0,
                .window = window,
            };
            cmd.dispatch(&self.pipes.gemma_attention_softmax_causal_f32, .{ n_head, rows, 1 }, .{ 256, 1, 1 }, &.{scores}, &sp, @sizeOf(GemmaAttnSoftmaxCausalPush), 0);
            j = 0;
            while (j < group) : (j += 1) {
                // O_h(:, t0 + r) = V_g(:, keys) · P_h(keys, r).
                shim.cuda_cublas_sgemm_strided_batched(
                    self.ctx,
                    0,
                    0,
                    hd,
                    rows,
                    keys,
                    v_src.handle,
                    0,
                    g.kv_dim,
                    hd,
                    scores.handle,
                    @as(usize, j) * @as(usize, @intCast(head_stride)) * f4,
                    keys,
                    @as(i64, group) * head_stride,
                    b.attn_out.handle,
                    (@as(usize, t0) * g.q_dim + @as(usize, j) * hd) * f4,
                    g.q_dim,
                    @as(i64, group) * hd,
                    n_kv,
                    0.0,
                );
            }
        }
    }

    /// blasPrefillAttention on the matrix cores: Q, K and V are cast to f16,
    /// S = Q·K^T and O = P·V run as f16-input / f32-output strided-batched GEMMs,
    /// and the causal softmax writes f16 probabilities for the second GEMM.
    /// ZINC_ROCM_GEMMA_ATTN_F16=0 keeps the f32 GEMMs.
    fn blasPrefillAttentionF16(self: *ForwardGemma, cmd: *command.CudaCommand, L: u32, T: u32, b: *BatchScratch, window: u32, chunk: u32, scores: *const CudaBuffer, k_src: *const CudaBuffer, v_src: *const CudaBuffer) !void {
        const d = self.d;
        const g = self.geom[L];
        const hd = g.head_dim;
        const n_head = d.n_head;
        const n_kv = g.n_kv_head;
        const group = n_head / n_kv;
        const h2 = @sizeOf(u16);
        const f4 = @sizeOf(f32);
        const q_elems = @as(usize, T) * g.q_dim;
        const kv_elems = @as(usize, T) * g.kv_dim;
        const p_elems = @as(usize, n_head) * chunk * T;
        const need = (q_elems + 2 * kv_elems + p_elems) * h2;
        if (self.prefill_attn_f16 == null or self.prefill_attn_f16_bytes < need) {
            self.waitPending();
            if (self.prefill_attn_f16) |*old| buffer.freeBuffer(old);
            self.prefill_attn_f16 = try buffer.createBuffer(self.ctx, need);
            self.prefill_attn_f16_bytes = need;
        }
        const base = &self.prefill_attn_f16.?;
        var q16 = try buffer.aliasBuffer(base, 0, q_elems * h2);
        defer buffer.freeBuffer(&q16);
        var k16 = try buffer.aliasBuffer(base, q_elems * h2, kv_elems * h2);
        defer buffer.freeBuffer(&k16);
        var v16 = try buffer.aliasBuffer(base, (q_elems + kv_elems) * h2, kv_elems * h2);
        defer buffer.freeBuffer(&v16);
        var p16 = try buffer.aliasBuffer(base, (q_elems + 2 * kv_elems) * h2, p_elems * h2);
        defer buffer.freeBuffer(&p16);
        var k32 = try buffer.aliasBuffer(k_src, 0, kv_elems * f4);
        defer buffer.freeBuffer(&k32);
        var v32 = try buffer.aliasBuffer(v_src, 0, kv_elems * f4);
        defer buffer.freeBuffer(&v32);
        // f32_to_f16 counts elements in 32 bits.
        const cq = F32ToF16Push{ .N = std.math.cast(u32, q_elems) orelse return error.ContextLengthExceeded };
        cmd.dispatch(&self.pipes.f32_to_f16, .{ ceilDiv(cq.N, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &b.q, &q16 }, &cq, @sizeOf(F32ToF16Push), 0);
        const ckv = F32ToF16Push{ .N = std.math.cast(u32, kv_elems) orelse return error.ContextLengthExceeded };
        cmd.dispatch(&self.pipes.f32_to_f16, .{ ceilDiv(ckv.N, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &k32, &k16 }, &ckv, @sizeOf(F32ToF16Push), 0);
        cmd.dispatch(&self.pipes.f32_to_f16, .{ ceilDiv(ckv.N, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &v32, &v16 }, &ckv, @sizeOf(F32ToF16Push), 0);

        var t0: u32 = 0;
        while (t0 < T) : (t0 += chunk) {
            const rows = @min(chunk, T - t0);
            const keys = t0 + rows;
            const head_stride: i64 = @as(i64, rows) * keys;
            var j: u32 = 0;
            while (j < group) : (j += 1) {
                shim.cuda_cublas_hgemm_strided_batched(
                    self.ctx,
                    1,
                    0,
                    keys,
                    rows,
                    hd,
                    k16.handle,
                    0,
                    g.kv_dim,
                    hd,
                    q16.handle,
                    (@as(usize, t0) * g.q_dim + @as(usize, j) * hd) * h2,
                    g.q_dim,
                    @as(i64, group) * hd,
                    scores.handle,
                    @as(usize, j) * @as(usize, @intCast(head_stride)) * f4,
                    keys,
                    @as(i64, group) * head_stride,
                    n_kv,
                    0.0,
                );
            }
            const sp = GemmaAttnSoftmaxCausalPush{
                .head_dim = hd,
                .n_rows = rows,
                .row_stride = keys,
                .q_base = t0,
                .scale_bits = if (d.attn_scale != 0) @bitCast(d.attn_scale) else 0,
                .window = window,
            };
            cmd.dispatch(&self.pipes.gemma_attention_softmax_causal_f16out, .{ n_head, rows, 1 }, .{ 256, 1, 1 }, &.{ scores, &p16 }, &sp, @sizeOf(GemmaAttnSoftmaxCausalPush), 0);
            j = 0;
            while (j < group) : (j += 1) {
                shim.cuda_cublas_hgemm_strided_batched(
                    self.ctx,
                    0,
                    0,
                    hd,
                    rows,
                    keys,
                    v16.handle,
                    0,
                    g.kv_dim,
                    hd,
                    p16.handle,
                    @as(usize, j) * @as(usize, @intCast(head_stride)) * h2,
                    keys,
                    @as(i64, group) * head_stride,
                    b.attn_out.handle,
                    (@as(usize, t0) * g.q_dim + @as(usize, j) * hd) * f4,
                    g.q_dim,
                    @as(i64, group) * hd,
                    n_kv,
                    0.0,
                );
            }
        }
    }

    fn attentionLayerBatched(self: *ForwardGemma, L: u32, T: u32, b: *BatchScratch, base_position: u32, chunked: bool) !void {
        const d = self.d;
        const ctx = self.ctx;
        const g = self.geom[L];
        const f4 = @sizeOf(f32);
        const wan = self.layer(L, "attn_norm.weight");
        const wq = self.layer(L, "attn_q.weight");
        const wk = self.layer(L, "attn_k.weight");
        const wv_opt = self.model.getLayer(L, "attn_v.weight");
        const wqn = self.layer(L, "attn_q_norm.weight");
        const wkn = self.layer(L, "attn_k_norm.weight");
        const wagt = self.model.getLayer(L, "attn_gate.weight");
        if (d.is_muse and (wv_opt == null or wagt == null)) return error.MissingTensor;
        const wo = self.layer(L, "attn_output.weight");
        const wpan = self.layer(L, "post_attention_norm.weight");

        var cmd = try command.beginCommand(ctx);
        errdefer cmd.commitAndWait();
        const rms = RmsPush{ .N = d.n_embd, .eps = d.rms_eps };
        const post_rms = RmsPush{ .N = d.n_embd, .eps = d.post_rms_eps };
        // Batched pre-attention norm: one block per token.
        // Batched Q/K projections; V from Wv (SWA layers) else the raw K projection.
        // Cycle 19: Q/K/V all read b.norm — Q recasts it to fp16 (act_f16) on the TC
        // path; K/V reuse that recast (a_preconv) when ZINC_BATCHED_TC_SHAREA is set.
        // Cycle 21 (normf16): emit the pre-attn norm as fp16 DIRECTLY into act_f16
        // (rms_norm_f16) so Q/K/V (all Q4_K) all skip their recast (a_preconv=true).
        if (self.use_tc and self.use_tc_normf16) {
            cmd.dispatch(&self.pipes.rms_norm_f16, .{ T, 1, 1 }, .{ 256, 1, 1 }, &.{ &b.hidden, &wan.gpu_buffer, &b.act_f16 }, &rms, @sizeOf(RmsPush), 0);
            self.gemmDispatchA(&cmd, wq, &b.norm, &b.q, g.q_dim, d.n_embd, T, true);
            self.gemmDispatchA(&cmd, wk, &b.norm, &b.k, g.kv_dim, d.n_embd, T, true);
            if (wv_opt) |wv| self.gemmDispatchA(&cmd, wv, &b.norm, &b.v, g.kv_dim, d.n_embd, T, true);
            if (wagt) |wg| self.gemmDispatchA(&cmd, wg, &b.norm, &b.gate, g.q_dim, d.n_embd, T, true);
        } else {
            cmd.dispatch(&self.pipes.rms_norm, .{ T, 1, 1 }, .{ 256, 1, 1 }, &.{ &b.hidden, &wan.gpu_buffer, &b.norm }, &rms, @sizeOf(RmsPush), 0);
            self.gemmDispatch(&cmd, wq, &b.norm, &b.q, g.q_dim, d.n_embd, T);
            self.gemmDispatchA(&cmd, wk, &b.norm, &b.k, g.kv_dim, d.n_embd, T, true);
            if (wv_opt) |wv| self.gemmDispatchA(&cmd, wv, &b.norm, &b.v, g.kv_dim, d.n_embd, T, true);
            if (wagt) |wg| self.gemmDispatchA(&cmd, wg, &b.norm, &b.gate, g.q_dim, d.n_embd, T, true);
        }

        // Batched (grid.y = T) V normalize+KV-write and Q/K per-head norm+RoPE:
        // ONE launch each over all T tokens (token t at sequence position t),
        // replacing the per-token loop. Each (head,t) block does exactly the
        // single-token kernel's math (per-block reduction order unchanged), so
        // this is bit-identical to the per-token launches. No aliasing needed —
        // the kernels index the token-major scratch directly via t*stride.
        const inv_freq = if (g.is_swa) &self.inv_freq_swa else &self.inv_freq_full;
        const nr_sh = g.head_dim * f4;
        const v_base = if (wv_opt != null) &b.v else &b.k;
        // A sliding layer that keeps a ring stages the chunk's normalized K/V in
        // place in b.k/b.v (token-major, as the projections left them):
        // attention reads them there, then the rows still in the window move to
        // the ring. Its V must have its own projection to stay apart from K.
        const ring = self.ringOf(L);
        if (ring != 0 and wv_opt == null) return error.UnsupportedArchitecture;
        // A Q8 layer stages its F32 rows the same way (K in place in b.k, V
        // in b.v, apart from the raw K it is normalized from), quantizes them
        // into the cache, then attends over the cache with tiledAttention.
        const q8_kv = self.layerQ8(L);
        if (q8_kv and !(chunked and self.long_prefill)) return error.TiledAttentionNotAllocated;
        const staged = ring != 0 or q8_kv;
        const kv_bytes = @as(usize, T) * g.kv_dim * f4;
        var k_dest = if (staged) try buffer.aliasBuffer(&b.k, 0, kv_bytes) else try buffer.aliasBuffer(&self.kv_k[L], @as(usize, base_position) * g.kv_dim * f4, kv_bytes);
        defer buffer.freeBuffer(&k_dest);
        var v_dest = if (staged) try buffer.aliasBuffer(&b.v, 0, kv_bytes) else try buffer.aliasBuffer(&self.kv_v[L], @as(usize, base_position) * g.kv_dim * f4, kv_bytes);
        defer buffer.freeBuffer(&v_dest);
        // Prompt K/V for a whole-prompt attention: the cache, or the staged rows.
        const k_prompt: *const CudaBuffer = if (ring != 0) &k_dest else &self.kv_k[L];
        const v_prompt: *const CudaBuffer = if (ring != 0) &v_dest else &self.kv_v[L];
        if (d.is_muse) {
            // The kernel uses base_position for RoPE and indexes KV relative to these aliases.
            const qkv = MuseQkvBatchPush{ .head_dim = g.head_dim, .eps = d.rms_eps, .rope_dim = g.rope_dim, .base_position = base_position, .n_head = d.n_head, .n_kv_head = g.n_kv_head, .use_rope = @intFromBool(g.is_swa) };
            cmd.dispatch(&self.pipes.muse_norm_qkv_batched, .{ d.n_head + 2 * g.n_kv_head, T, 1 }, .{ 256, 1, 1 }, &.{ &b.q, &b.k, v_base, &wqn.gpu_buffer, &wkn.gpu_buffer, inv_freq, &b.q, &k_dest, &v_dest }, &qkv, @sizeOf(MuseQkvBatchPush), nr_sh);
        } else {
            // V per-head plain-normalize fused with the V KV-cache write.
            const kvw = RmsKvWriteBatchPush{ .head_dim = g.head_dim, .eps = d.rms_eps, .src_stride = g.kv_dim, .dst_stride = g.kv_dim };
            cmd.dispatch(&self.pipes.rms_norm_kvwrite_batched, .{ g.n_kv_head, T, 1 }, .{ 256, 1, 1 }, &.{ v_base, &v_dest }, &kvw, @sizeOf(RmsKvWriteBatchPush), 0);
            // Q/K per-head rms_norm fused with NEOX RoPE; K writes into kv_k.
            const nr_q = RmsRopeBatchPush{ .head_dim = g.head_dim, .eps = d.rms_eps, .rope_dim = g.rope_dim, .base_position = base_position, .src_stride = g.q_dim, .dst_stride = g.q_dim };
            const nr_k = RmsRopeBatchPush{ .head_dim = g.head_dim, .eps = d.rms_eps, .rope_dim = g.rope_dim, .base_position = base_position, .src_stride = g.kv_dim, .dst_stride = g.kv_dim };
            cmd.dispatch(&self.pipes.rms_norm_rope_batched, .{ d.n_head, T, 1 }, .{ 256, 1, 1 }, &.{ &b.q, &wqn.gpu_buffer, inv_freq, &b.q }, &nr_q, @sizeOf(RmsRopeBatchPush), nr_sh);
            cmd.dispatch(&self.pipes.rms_norm_rope_batched, .{ g.n_kv_head, T, 1 }, .{ 256, 1, 1 }, &.{ &b.k, &wkn.gpu_buffer, inv_freq, &k_dest }, &nr_k, @sizeOf(RmsRopeBatchPush), nr_sh);
        }

        // Single batched causal (sliding-window on SWA) softmax attention over all
        // T queries: grid=(n_head, T). Reads RoPE'd Q from b.q (token-major) and the
        // prompt region [0..T) of the KV cache; writes b.attn_out (token-major).
        // Replaces the T per-token gemma_attention launches; bit-identical math.
        const window: u32 = if (g.is_swa) d.sliding_window else 0;
        const attn = GemmaAttnBatchPush{
            .head_dim = g.head_dim,
            .n_heads = d.n_head,
            .n_kv_heads = g.n_kv_head,
            .T = T,
            .scale_bits = if (d.attn_scale != 0) @bitCast(d.attn_scale) else 0,
            .window = window,
        };
        if (q8_kv) {
            const store = KvWriteBatchPush{ .kv_dim = g.kv_dim, .dst_base = base_position, .T = T };
            cmd.dispatch(&self.pipes.kv_write_batched_q8, .{ ceilDiv(g.kv_dim, 256), T, 1 }, .{ 256, 1, 1 }, &.{ &k_dest, &self.kv_k[L], &v_dest, &self.kv_v[L] }, &store, @sizeOf(KvWriteBatchPush), 0);
        }
        if (chunked and self.long_prefill and (if (g.is_swa) self.tiled_swa else ring == 0)) {
            try self.tiledAttention(&cmd, L, T, base_position, b, if (ring != 0) .{ &k_dest, &v_dest } else null);
        } else if (chunked) {
            // Treat query rows as a batch of positions in the same cache. This
            // existing kernel keeps causal/SWA limits absolute and launches all
            // queries together; one launch per row made 8K prefill time out.
            // With a ring, earlier positions come from the ring and this
            // chunk's from the staged rows.
            const one_cache = GemmaAttnSlotPush{
                .head_dim = g.head_dim,
                .n_heads = d.n_head,
                .n_kv_heads = g.n_kv_head,
                .slot_ctx = self.kvRows(L, self.max_ctx),
                .scale_bits = attn.scale_bits,
                .window = window,
                .ring = ring,
                .stage_base = if (ring != 0) base_position else no_kv_row,
            };
            const pipe = if (self.use_attn_v2 and g.head_dim <= 512)
                &self.pipes.gemma_attention_batched_seq_v2
            else
                &self.pipes.gemma_attention_batched_seq;
            const shared = self.attnSpan(L, base_position + T) * f4;
            if (shared + shim.cuda_pipeline_shared_mem(pipe.handle) > shim.cuda_max_shared_mem_per_block(ctx))
                return error.AttentionContextTooLarge;
            cmd.dispatch(pipe, .{ d.n_head, T, 1 }, .{ 256, 1, 1 }, &.{ &b.q, &self.kv_k[L], &self.kv_v[L], &b.attn_out, &b.positions, &b.slots, &k_dest, &v_dest }, &one_cache, @sizeOf(GemmaAttnSlotPush), shared);
        } else if (self.blasPrefillAttnOn(T, g)) {
            try self.blasPrefillAttention(&cmd, L, T, b, window, k_prompt, v_prompt);
        } else if (self.use_attn_v2) {
            cmd.dispatch(&self.pipes.gemma_attention_v2, .{ d.n_head, T, 1 }, .{ 256, 1, 1 }, &.{ &b.q, k_prompt, v_prompt, &b.attn_out }, &attn, @sizeOf(GemmaAttnBatchPush), (self.attnSpan(L, T) + g.head_dim) * 4);
        } else {
            cmd.dispatch(&self.pipes.gemma_attention_batched, .{ d.n_head, T, 1 }, .{ 256, 1, 1 }, &.{ &b.q, k_prompt, v_prompt, &b.attn_out }, &attn, @sizeOf(GemmaAttnBatchPush), self.attnSpan(L, T) * 4);
        }
        if (ring != 0) {
            // Move the staged rows still inside the window into the ring. The
            // next chunk and decode read them from there; the stream orders
            // this after the attention above has read the staging.
            const rows = @min(T, ring);
            var k_last = try buffer.aliasBuffer(&k_dest, @as(usize, T - rows) * g.kv_dim * f4, @as(usize, rows) * g.kv_dim * f4);
            defer buffer.freeBuffer(&k_last);
            var v_last = try buffer.aliasBuffer(&v_dest, @as(usize, T - rows) * g.kv_dim * f4, @as(usize, rows) * g.kv_dim * f4);
            defer buffer.freeBuffer(&v_last);
            const store = GemmaKvRingStorePush{ .kv_dim = g.kv_dim, .rows = rows, .first = base_position + T - rows, .ring = ring, .mirror = @intFromBool(self.swa_mirror), .slot_rows = self.kvRows(L, self.max_ctx), .slot = 0 };
            cmd.dispatch(&self.pipes.gemma_kv_ring_store, .{ ceilDiv(g.kv_dim, 256), rows, 1 }, .{ 256, 1, 1 }, &.{ &k_last, &v_last, &self.kv_k[L], &self.kv_v[L] }, &store, @sizeOf(GemmaKvRingStorePush), 0);
        }

        if (d.is_muse) {
            const sm = SigmoidMulPush{ .N = T * g.q_dim };
            cmd.dispatch(&self.pipes.sigmoid_mul, .{ ceilDiv(T * g.q_dim, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &b.attn_out, &b.gate, &b.attn_out }, &sm, @sizeOf(SigmoidMulPush), 0);
        }

        // Batched O projection then the fused post-attention norm + residual add.
        self.gemmDispatch(&cmd, wo, &b.attn_out, &b.o, d.n_embd, g.q_dim, T);
        cmd.dispatch(&self.pipes.rms_norm_residual, .{ T, 1, 1 }, .{ 256, 1, 1 }, &.{ &b.o, &wpan.gpu_buffer, &b.hidden }, &post_rms, @sizeOf(RmsPush), 0);
        // Async on the shared stream (cycle 10): the FFN block + next layer chain after
        // this in submission order; the single tail waitPending() frees it. No host sync.
        self.submit(cmd);
    }

    /// Batched dense GeGLU FFN block: pre-norm + gate/up/down projections via
    /// GEMM over all T tokens, element-wise GeGLU across [T, n_ff], and the fused
    /// post-ffn norm + residual (folding the per-layer output scale when present).
    /// Mirrors `ffnBlock`, batched.
    fn ffnBlockBatched(self: *ForwardGemma, L: u32, T: u32, b: *BatchScratch) !void {
        const d = self.d;
        const ctx = self.ctx;
        const wfn = self.layer(L, "ffn_norm.weight");
        const wgate = self.layer(L, "ffn_gate.weight");
        const wup = self.layer(L, "ffn_up.weight");
        const wdown = self.layer(L, "ffn_down.weight");
        const wpfn = self.layer(L, "post_ffw_norm.weight");
        const wlos = self.model.getLayer(L, "layer_output_scale.weight");

        var cmd = try command.beginCommand(ctx);
        const rms = RmsPush{ .N = d.n_embd, .eps = d.rms_eps };
        const post_rms = RmsPush{ .N = d.n_embd, .eps = d.post_rms_eps };
        // GeGLU is element-wise over the whole [T, n_ff] tile.
        const sg = SwigluPush{ .N = T * d.n_ff };
        const q8_gate_up = is_rocm and T == 1 and self.decode_b1 and
            self.use_decode_q8_ffn and wgate.info.type_ == .q4_k and
            wup.info.type_ == .q4_k and (d.n_embd & 255) == 0;
        const q8_down_q4 = is_rocm and T == 1 and self.decode_b1 and
            self.use_decode_q8_q4 and wdown.info.type_ == .q4_k and
            (d.n_ff & 255) == 0;
        const q8_down_q6 = is_rocm and T == 1 and self.decode_b1 and
            self.use_decode_q8_q6 and wdown.info.type_ == .q6_k and
            (d.n_ff & 255) == 0;
        const q8_down = q8_down_q4 or q8_down_q6;
        const chained_ffn_norm = self.use_muse_norm_chain and q8_gate_up and self.use_rocm_rms_q8;
        // Cycle 21 (normf16): emit the pre-FFN norm as fp16 DIRECTLY into act_f16 so
        // gate/up (Q4_K) skip their recast; and (when ffn_down takes the act_f16 TC
        // path — Q4_K always, Q6_K only when use_tc_q6) emit GeGLU as fp16 so down
        // skips its recast too. Byte-identical to the per-GEMM-recast TC path.
        const ffn_normf16 = self.use_tc and self.use_tc_normf16;
        const down_act_f16 = !d.is_muse and ffn_normf16 and switch (wdown.info.type_) {
            .q4_k => true,
            .q6_k => self.use_tc_q6,
            else => false,
        };
        if (chained_ffn_norm) {
            // Attention's fused post tail already emitted b.ffn_norm + act_q8.
        } else if (q8_gate_up and self.use_rocm_rms_q8) {
            const rms_q8 = RmsQ8Push{ .N = d.n_embd, .eps = d.rms_eps, .T = 1 };
            cmd.dispatch(&self.pipes.rms_norm_quant_q8, .{ 1, 1, 1 }, .{ 1024, 1, 1 }, &.{ &b.hidden, &wfn.gpu_buffer, &b.ffn_norm, &b.act_q8 }, &rms_q8, @sizeOf(RmsQ8Push), 0);
        } else if (ffn_normf16) {
            cmd.dispatch(&self.pipes.rms_norm_f16, .{ T, 1, 1 }, .{ 256, 1, 1 }, &.{ &b.hidden, &wfn.gpu_buffer, &b.act_f16 }, &rms, @sizeOf(RmsPush), 0);
            self.gemmDispatchA(&cmd, wgate, &b.ffn_norm, &b.gate, d.n_ff, d.n_embd, T, true);
            self.gemmDispatchA(&cmd, wup, &b.ffn_norm, &b.up, d.n_ff, d.n_embd, T, true);
        } else {
            cmd.dispatch(&self.pipes.rms_norm, .{ T, 1, 1 }, .{ 256, 1, 1 }, &.{ &b.hidden, &wfn.gpu_buffer, &b.ffn_norm }, &rms, @sizeOf(RmsPush), 0);
            if (q8_gate_up) {
                const qp = QuantActPush{ .K = d.n_embd, .T = 1 };
                cmd.dispatch(&self.pipes.quantize_act_q8, .{ ceilDiv(d.n_embd, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &b.ffn_norm, &b.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
            } else {
                // Cycle 19: gate+up both read b.ffn_norm — up reuses gate's fp16 recast (shared-A).
                self.gemmDispatch(&cmd, wgate, &b.ffn_norm, &b.gate, d.n_ff, d.n_embd, T);
                self.gemmDispatchA(&cmd, wup, &b.ffn_norm, &b.up, d.n_ff, d.n_embd, T, true);
            }
        }
        if (q8_gate_up) {
            const gu = DmmvPush{ .M = d.n_ff, .K = d.n_embd, .acc_mode = @intFromBool(!d.is_muse) };
            const gu_block: u32 = if (host_io.getenv("ZINC_Q8_FFN_BLOCK128") != null) 128 else if (host_io.getenv("ZINC_Q8_FFN_BLOCK64") != null) 64 else 32;
            cmd.dispatch(&self.pipes.dmmv_q4k_gate_up_swiglu_q8, .{ d.n_ff, 1, 1 }, .{ gu_block, 1, 1 }, &.{ &wgate.gpu_buffer, &wup.gpu_buffer, &b.act_q8, &b.geglu }, &gu, @sizeOf(DmmvPush), 0);
        } else if (down_act_f16) {
            cmd.dispatch(&self.pipes.geglu_f16, .{ ceilDiv(T * d.n_ff, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &b.gate, &b.up, &b.act_f16 }, &sg, @sizeOf(SwigluPush), 0);
        } else {
            const activation = if (d.is_muse) &self.pipes.swiglu else &self.pipes.geglu;
            cmd.dispatch(activation, .{ ceilDiv(T * d.n_ff, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &b.gate, &b.up, &b.geglu }, &sg, @sizeOf(SwigluPush), 0);
        }
        if (q8_down) {
            const qp = QuantActPush{ .K = d.n_ff, .T = 1 };
            cmd.dispatch(&self.pipes.quantize_act_q8, .{ ceilDiv(d.n_ff, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &b.geglu, &b.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
            const down = DmmvPush{ .M = d.n_embd, .K = d.n_ff };
            if (q8_down_q4) {
                cmd.dispatch(&self.pipes.dmmv_q4k_q8_fast, .{ d.n_embd, 1, 1 }, .{ 64, 1, 1 }, &.{ &wdown.gpu_buffer, &b.act_q8, &b.down }, &down, @sizeOf(DmmvPush), 0);
            } else {
                const q6_block: u32 = if (host_io.getenv("ZINC_Q8_Q6_BLOCK128") != null) 128 else if (host_io.getenv("ZINC_Q8_Q6_BLOCK64") != null) 64 else 256;
                cmd.dispatch(&self.pipes.dmmv_q6k_q8_fast, .{ d.n_embd, 1, 1 }, .{ q6_block, 1, 1 }, &.{ &wdown.gpu_buffer, &b.act_q8, &b.down }, &down, @sizeOf(DmmvPush), 0);
            }
        } else if (down_act_f16) {
            self.gemmDispatchA(&cmd, wdown, &b.geglu, &b.down, d.n_embd, d.n_ff, T, true);
        } else {
            self.gemmDispatch(&cmd, wdown, &b.geglu, &b.down, d.n_embd, d.n_ff, T);
        }
        // Single-sequence decode: the one-row norm kernels are latency-bound at
        // 256 threads (Muse measured first; Gemma 4 31B shares the shape).
        const post_block: u32 = if (is_rocm and T == 1 and self.decode_b1) gemmaNormBlock() else 256;
        const next_wan = if (L + 1 < d.n_layers) self.model.getLayer(L + 1, "attn_norm.weight") else null;
        const next_wq = if (L + 1 < d.n_layers) self.model.getLayer(L + 1, "attn_q.weight") else null;
        const next_wk = if (L + 1 < d.n_layers) self.model.getLayer(L + 1, "attn_k.weight") else null;
        const next_wg = if (L + 1 < d.n_layers) self.model.getLayer(L + 1, "attn_gate.weight") else null;
        const chain_next_attn = self.use_muse_norm_chain and is_rocm and d.is_muse and T == 1 and self.decode_b1 and
            self.use_rocm_rms_q8 and self.use_decode_q8_q4 and wlos == null and
            next_wan != null and next_wq != null and next_wk != null and next_wg != null and
            next_wq.?.info.type_ == .q4_k and next_wk.?.info.type_ == .q4_k and next_wg.?.info.type_ == .q4_k;
        if (chain_next_attn) {
            const chain = RmsResidualQ8Push{ .N = d.n_embd, .post_eps = d.post_rms_eps, .pre_eps = d.rms_eps, .T = 1 };
            cmd.dispatch(&self.pipes.rms_norm_residual_norm_quant_q8, .{ 1, 1, 1 }, .{ 1024, 1, 1 }, &.{ &b.down, &wpfn.gpu_buffer, &b.hidden, &next_wan.?.gpu_buffer, &b.norm, &b.act_q8 }, &chain, @sizeOf(RmsResidualQ8Push), 0);
        } else if (wlos) |ws| {
            cmd.dispatch(&self.pipes.rms_norm_residual_scale, .{ T, 1, 1 }, .{ post_block, 1, 1 }, &.{ &b.down, &wpfn.gpu_buffer, &b.hidden, &ws.gpu_buffer }, &post_rms, @sizeOf(RmsPush), 0);
        } else {
            cmd.dispatch(&self.pipes.rms_norm_residual, .{ T, 1, 1 }, .{ post_block, 1, 1 }, &.{ &b.down, &wpfn.gpu_buffer, &b.hidden }, &post_rms, @sizeOf(RmsPush), 0);
        }
        // Async on the shared stream (cycle 10): chains before the next layer's attention
        // in submission order; freed by the single tail waitPending(). No per-layer sync.
        self.submit(cmd);
    }

    // ---- Effort 28 increment 1 sub-step 1b: batched DECODE ------------------

    /// Batched DECODE step: advance B independent sequences by
    /// ONE token each in a SINGLE B-row forward. The projections + FFN reuse the
    /// batched-prefill GEMM path — `gemmDispatch`/`ffnBlockBatched` read each
    /// weight ONCE for all B rows (the launch / weight-bandwidth amortization that
    /// makes batching a throughput win). The attention inner (per-head V/Q/K
    /// norm + RoPE + KV-write + causal softmax) LOOPS per row through the proven
    /// single-token kernels (`rms_norm_rope_qkv` / `gemma_attention`) against each
    /// sequence's OWN KV slot at its OWN position — so row b attends over slot
    /// `slots[b]`'s history [0..positions[b]] only. Fusing that per-row loop into
    /// one batched-seq attention kernel is sub-step 1c (a perf step; the looped
    /// form here is already correct for mixed positions). ADDITIVE — the production
    /// `decodeStep` / `prefillBatched` paths are untouched.
    ///
    /// Requires `allocSlotKv(n_slots, slot_ctx)` first, with n_slots > max(slots)
    /// and slot_ctx > max(positions). Each sequence b's slot must already hold its
    /// KV history for [0..positions[b]-1] (written by prior `decodeBatch` calls —
    /// e.g. a per-token B=1 prefill into the slot). Writes b's new K/V at its slot.
    ///
    ///   tokens[b]     input token for sequence b this step
    ///   positions[b]  sequence b's current position (slot holds [0..pos-1])
    ///   slots[b]      sequence b's KV slot index
    ///   out_tokens[b] greedy argmax for sequence b (caller advances pos + feeds back)
    pub fn decodeBatch(self: *ForwardGemma, tokens: []const u32, positions: []const u32, slots: []const u32, out_tokens: []u32) !void {
        const d = self.d;
        const ctx = self.ctx;
        const f4 = @sizeOf(f32);
        // Gemma MoE does not yet have a multi-row serving kernel. A one-slot
        // server can still use the established single-sequence forward, which
        // owns its normal KV cache and is the same path used by the CLI. The
        // server clamps Gemma MoE to one slot, so request reuse simply overwrites
        // KV positions from zero on the next request.
        if (d.n_experts > 0) {
            if (tokens.len != 1 or positions.len != 1 or slots.len != 1 or out_tokens.len != 1) {
                return error.Unsupported;
            }
            if (self.n_slots != 1 or slots[0] != 0) return error.Unsupported;
            out_tokens[0] = try self.decodeStep(tokens[0], positions[0], true);
            return;
        }
        if (self.kv_k_slots == null) return error.SlotKvNotAllocated;
        const B: u32 = @intCast(tokens.len);
        std.debug.assert(positions.len == B and slots.len == B and out_tokens.len == B);
        // A prompt prefilled here token by token overwrites the kept one.
        if (std.mem.min(u32, positions) < self.prompt_checkpoint.tokens.items.len) self.prompt_checkpoint.valid = false;

        // Effort 28 B==1 matvec fast path: when this step batches a single
        // sequence, route the per-layer projection/FFN GEMMs to the tuned matvec
        // (see `gemmDispatchA`). `defer` clears it so an early-return error never
        // leaks the flag into a later prefillBatched (which never sets it).
        self.decode_b1 = (B == 1) and (self.decode_b1_force orelse b1MatvecOn());
        defer self.decode_b1 = false;
        // Effort 28: small-B Q4_K token-batch matvec for 2≤B≤8 (opt-in, default-off;
        // see `gemmDispatchA`). `defer` clears it so an early-return error never
        // leaks the flag into a later prefillBatched (which never sets it).
        self.decode_mrow = (B >= 2 and B <= 27) and (self.decode_mrow_force orelse mrowMatvecOn());
        defer self.decode_mrow = false;

        // Mirror prefillBatched's GEMM knobs so the batched projections/FFN take
        // the same kernel path. cuBLAS self-gates on T >= cublas_min_t (128), so a
        // small decode batch keeps the hand TC / f32 GEMM; the env A/B knobs apply.
        self.use_tc = !is_rocm and tcDefaultOn();
        self.use_cublas = !self.model.placement.host_embeddings and cublasDefaultOn();
        self.use_cublas_q6 = self.use_cublas and host_io.getenv("ZINC_BATCHED_CUBLAS_NOQ6") == null;
        self.use_tc_plain = host_io.getenv("ZINC_BATCHED_TC_PLAIN") != null;
        self.use_tc_q6 = host_io.getenv("ZINC_BATCHED_TC_NOQ6") == null;
        self.use_tc_m128 = host_io.getenv("ZINC_BATCHED_TC_M128") != null;
        self.use_tc_m64 = host_io.getenv("ZINC_BATCHED_TC_M64") != null;
        self.use_tc_q6_lowsmem = host_io.getenv("ZINC_BATCHED_TC_Q6_LOWSMEM") != null;
        self.use_tc_m128_lowsmem = host_io.getenv("ZINC_BATCHED_TC_M128_LOWSMEM") != null;
        self.use_tc_sharea = host_io.getenv("ZINC_BATCHED_TC_SHAREA") != null;
        self.use_tc_normf16 = host_io.getenv("ZINC_BATCHED_TC_NORMF16") != null;

        std.debug.assert(B <= self.n_slots);
        const b = try self.ensureBatch(B);

        // EMBED all B input tokens into b.hidden [B, n_embd] using persistent
        // pinned staging (sized to n_slots ≥ B).
        const host = self.embed_host.?[0 .. B * d.n_embd];
        for (0..B) |bi| {
            const row = host[bi * d.n_embd ..][0..d.n_embd];
            self.prepareEmbeddingRow(tokens[bi], row);
        }

        // 1c: upload per-seq positions[]/slots[] ONCE (same for all layers) to device
        // u32 arrays the batched attention kernels index by blockIdx.y=b. Max causal
        // length across rows sizes the attention kernel's shared scratch.
        // E28 degradation fix: reuse the persistent pos/slots scratch (allocated
        // in allocSlotKv, sized to n_slots ≥ B) instead of a cudaMalloc/cudaFree
        // pair per step. The batched attention kernels read only the first B
        // entries. (Eliminates 2 device alloc + 2 free per decoded token.)
        const pos_buf = &self.pos_scratch.?;
        const slots_buf = &self.slots_scratch.?;
        const pos_host = self.pos_host.?[0..B];
        const slots_host = self.slots_host.?[0..B];
        @memcpy(pos_host, positions);
        @memcpy(slots_host, slots);
        var max_seq_len: u32 = 1;
        for (positions) |p| max_seq_len = @max(max_seq_len, p + 1);
        // allocSlotKv sized the split partials for n_slots rows when slot_ctx
        // passes split_min; positions past split_min in a shorter slot context
        // still get B rows here, before anything is recorded.
        try self.ensureSplitPart(splitRows(self.splitFrom(), max_seq_len, B));

        // Capture the pinned input copies together with the layer chain and tail;
        // beginning capture with outstanding async uploads on the stream is not
        // valid on every HIP runtime. B is bounded by the per-size graph cache.
        if (self.batch_graph_on and B < self.batch_graph.len) {
            return try self.decodeBatchGraph(B, b, pos_buf, slots_buf, max_seq_len, out_tokens);
        }

        buffer.uploadAsync(ctx, &b.hidden, std.mem.sliceAsBytes(host));
        buffer.uploadAsync(ctx, pos_buf, std.mem.sliceAsBytes(pos_host));
        buffer.uploadAsync(ctx, slots_buf, std.mem.sliceAsBytes(slots_host));

        var L: u32 = 0;
        while (L < d.n_layers) : (L += 1) {
            try self.attentionLayerBatchedDecode(L, B, b, pos_buf, slots_buf, max_seq_len);
            try self.ffnBlockBatched(L, B, b); // position-independent; dense LOS folded in
        }
        // TAIL: final rms_norm → LM head → per-row argmax for all B rows.
        // Suspect-#2 fix: chain every row's tail into ONE command buffer +
        // ONE commitAndWait + ONE B-wide download (was B serial commitAndWait +
        // B downloads per decoded token). The single decode scratch
        // (`norm_buf`/`logits_buf`) is reused across rows: on ONE stream the
        // dispatches execute strictly in order, so row b+1's rms_norm cannot run
        // until row b's LM head has consumed `norm_buf` — identical math to the
        // per-row-commitAndWait form. Only the argmax OUTPUT must be per-row, so
        // each row's argmax writes its own slot of `argmax_scratch` (aliased at
        // bi·4) and we download all B results once.
        const out_norm = self.model.get("output_norm.weight") orelse return error.MissingTensor;
        const lm_head = self.model.get("output.weight") orelse self.model.get("token_embd.weight") orelse return error.MissingTensor;
        const lm_idx = dmmvIdx(lm_head.info.type_);
        const argmax_out = &self.argmax_scratch.?;
        const q8_lm = is_rocm and B == 1 and self.use_decode_q8_lm and
            lm_head.info.type_ == .q5_k and (d.n_embd & 255) == 0;
        var cmd = try command.beginCommand(ctx);
        var bi: u32 = 0;
        while (bi < B) : (bi += 1) {
            var hid = try buffer.aliasBuffer(&b.hidden, @as(usize, bi) * d.n_embd * f4, d.n_embd * f4);
            defer buffer.freeBuffer(&hid);
            var am_slot = try buffer.aliasBuffer(argmax_out, bi * @sizeOf(u32), @sizeOf(u32));
            defer buffer.freeBuffer(&am_slot);
            const rms = RmsPush{ .N = d.n_embd, .eps = d.rms_eps };
            const lm = DmmvPush{ .M = d.vocab, .K = d.n_embd };
            if (q8_lm) {
                if (self.use_rocm_rms_q8) {
                    const rms_q8 = RmsQ8Push{ .N = d.n_embd, .eps = d.rms_eps, .T = 1 };
                    cmd.dispatch(&self.pipes.rms_norm_quant_q8, .{ 1, 1, 1 }, .{ 1024, 1, 1 }, &.{ &hid, &out_norm.gpu_buffer, &self.norm_buf, &b.act_q8 }, &rms_q8, @sizeOf(RmsQ8Push), 0);
                } else {
                    cmd.dispatch(&self.pipes.rms_norm, .{ 1, 1, 1 }, .{ gemmaNormBlock(), 1, 1 }, &.{ &hid, &out_norm.gpu_buffer, &self.norm_buf }, &rms, @sizeOf(RmsPush), 0);
                    const qp = QuantActPush{ .K = d.n_embd, .T = 1 };
                    cmd.dispatch(&self.pipes.quantize_act_q8, .{ ceilDiv(d.n_embd, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &self.norm_buf, &b.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
                }
                cmd.dispatch(&self.pipes.dmmv_q5k_q8_fast, .{ d.vocab, 1, 1 }, .{ 64, 1, 1 }, &.{ &lm_head.gpu_buffer, &b.act_q8, &self.logits_buf }, &lm, @sizeOf(DmmvPush), 0);
            } else if (lm_idx < 4) {
                cmd.dispatch(&self.pipes.rms_norm, .{ 1, 1, 1 }, .{ gemmaNormBlock(), 1, 1 }, &.{ &hid, &out_norm.gpu_buffer, &self.norm_buf }, &rms, @sizeOf(RmsPush), 0);
                cmd.dispatch(&self.pipes.dmmv_fast[lm_idx], .{ d.vocab, 1, 1 }, .{ 64, 1, 1 }, &.{ &lm_head.gpu_buffer, &self.norm_buf, &self.logits_buf }, &lm, @sizeOf(DmmvPush), 0);
            } else {
                cmd.dispatch(&self.pipes.rms_norm, .{ 1, 1, 1 }, .{ gemmaNormBlock(), 1, 1 }, &.{ &hid, &out_norm.gpu_buffer, &self.norm_buf }, &rms, @sizeOf(RmsPush), 0);
                cmd.dispatch(&self.pipes.dmmv[lm_idx], .{ d.vocab, 1, 1 }, .{ 256, 1, 1 }, &.{ &lm_head.gpu_buffer, &self.norm_buf, &self.logits_buf }, &lm, @sizeOf(DmmvPush), 0);
            }
            self.argmaxDispatch(&cmd, &am_slot);
        }
        // The layer commands, this tail, and the pinned D2H copy all share one
        // ordered stream. Enqueue the copy before the sole stream drain so serving
        // does not pay one event wait per layer plus a second download sync.
        const argmax_host = self.argmax_host.?[0..B];
        buffer.downloadAsync(ctx, argmax_out, std.mem.sliceAsBytes(argmax_host));
        cmd.commitAndWait();
        self.drainPending();
        @memcpy(out_tokens, argmax_host);
    }

    /// Capture and replay one complete serving token for a fixed batch size.
    /// Inputs and output use the persistent pinned staging allocated with slot KV,
    /// so HIP can include all copies in the graph and synchronize exactly once.
    fn decodeBatchGraph(self: *ForwardGemma, B: u32, b: *BatchScratch, pos_buf: *const CudaBuffer, slots_buf: *const CudaBuffer, max_seq_len: u32, out_tokens: []u32) !void {
        const d = self.d;
        const ctx = self.ctx;
        const f4 = @sizeOf(f32);
        if (self.batch_graph[B] == null) self.batch_graph[B] = shim.cuda_graph_create();
        const graph = self.batch_graph[B] orelse return error.CudaGraphCreateFailed;

        self.capturing = true;
        errdefer self.capturing = false;
        if (shim.cuda_graph_begin(ctx) == 0) return error.CudaGraphCaptureFailed;

        buffer.uploadAsync(ctx, &b.hidden, std.mem.sliceAsBytes(self.embed_host.?[0 .. B * d.n_embd]));
        buffer.uploadAsync(ctx, pos_buf, std.mem.sliceAsBytes(self.pos_host.?[0..B]));
        buffer.uploadAsync(ctx, slots_buf, std.mem.sliceAsBytes(self.slots_host.?[0..B]));

        var L: u32 = 0;
        while (L < d.n_layers) : (L += 1) {
            try self.attentionLayerBatchedDecode(L, B, b, pos_buf, slots_buf, max_seq_len);
            try self.ffnBlockBatched(L, B, b);
        }

        const out_norm = self.model.get("output_norm.weight") orelse return error.MissingTensor;
        const lm_head = self.model.get("output.weight") orelse self.model.get("token_embd.weight") orelse return error.MissingTensor;
        const lm_idx = dmmvIdx(lm_head.info.type_);
        const argmax_out = &self.argmax_scratch.?;
        const q8_lm = is_rocm and B == 1 and self.use_decode_q8_lm and
            lm_head.info.type_ == .q5_k and (d.n_embd & 255) == 0;
        var cmd = try command.beginCommand(ctx);
        var bi: u32 = 0;
        while (bi < B) : (bi += 1) {
            var hid = try buffer.aliasBuffer(&b.hidden, @as(usize, bi) * d.n_embd * f4, d.n_embd * f4);
            defer buffer.freeBuffer(&hid);
            var am_slot = try buffer.aliasBuffer(argmax_out, bi * @sizeOf(u32), @sizeOf(u32));
            defer buffer.freeBuffer(&am_slot);
            const rms = RmsPush{ .N = d.n_embd, .eps = d.rms_eps };
            const lm = DmmvPush{ .M = d.vocab, .K = d.n_embd };
            if (q8_lm) {
                if (self.use_rocm_rms_q8) {
                    const rms_q8 = RmsQ8Push{ .N = d.n_embd, .eps = d.rms_eps, .T = 1 };
                    cmd.dispatch(&self.pipes.rms_norm_quant_q8, .{ 1, 1, 1 }, .{ 1024, 1, 1 }, &.{ &hid, &out_norm.gpu_buffer, &self.norm_buf, &b.act_q8 }, &rms_q8, @sizeOf(RmsQ8Push), 0);
                } else {
                    cmd.dispatch(&self.pipes.rms_norm, .{ 1, 1, 1 }, .{ gemmaNormBlock(), 1, 1 }, &.{ &hid, &out_norm.gpu_buffer, &self.norm_buf }, &rms, @sizeOf(RmsPush), 0);
                    const qp = QuantActPush{ .K = d.n_embd, .T = 1 };
                    cmd.dispatch(&self.pipes.quantize_act_q8, .{ ceilDiv(d.n_embd, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &self.norm_buf, &b.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
                }
                cmd.dispatch(&self.pipes.dmmv_q5k_q8_fast, .{ d.vocab, 1, 1 }, .{ 64, 1, 1 }, &.{ &lm_head.gpu_buffer, &b.act_q8, &self.logits_buf }, &lm, @sizeOf(DmmvPush), 0);
            } else {
                cmd.dispatch(&self.pipes.rms_norm, .{ 1, 1, 1 }, .{ gemmaNormBlock(), 1, 1 }, &.{ &hid, &out_norm.gpu_buffer, &self.norm_buf }, &rms, @sizeOf(RmsPush), 0);
                if (lm_idx < 4) {
                    cmd.dispatch(&self.pipes.dmmv_fast[lm_idx], .{ d.vocab, 1, 1 }, .{ 64, 1, 1 }, &.{ &lm_head.gpu_buffer, &self.norm_buf, &self.logits_buf }, &lm, @sizeOf(DmmvPush), 0);
                } else {
                    cmd.dispatch(&self.pipes.dmmv[lm_idx], .{ d.vocab, 1, 1 }, .{ 256, 1, 1 }, &.{ &lm_head.gpu_buffer, &self.norm_buf, &self.logits_buf }, &lm, @sizeOf(DmmvPush), 0);
                }
            }
            self.argmaxDispatch(&cmd, &am_slot);
        }
        cmd.releaseCompleted();
        const argmax_host = self.argmax_host.?[0..B];
        buffer.downloadAsync(ctx, argmax_out, std.mem.sliceAsBytes(argmax_host));
        self.capturing = false;

        if (shim.cuda_graph_end_launch(ctx, graph) == 0) return error.CudaGraphLaunchFailed;
        @memcpy(out_tokens, argmax_host);
    }

    /// Decode variant of `attentionLayerBatched` (1c — batched attention kernels).
    /// The pre-norm + Q/K/V + O projections run BATCHED over B rows; the per-head
    /// V/Q/K norm+RoPE+KV-write and the causal softmax run as ONE launch each over
    /// all B rows via `rms_norm_rope_qkv_seq` / `gemma_attention_batched_seq`
    /// (grid.y = b). Each row b uses its OWN `positions[b]` (read from the device
    /// `pos_buf`) and its OWN KV slot `slots[b]` (`slot_buf`) — so the whole layer
    /// is FOUR batched launches (norm+QKV proj, qkv-norm/rope, attention, O+postnorm)
    /// with NO per-row host syncs. Submitted async on the shared stream like
    /// `attentionLayerBatched`; drained by `decodeBatch`'s single tail waitPending.
    /// The per-(b,head) block math is copied verbatim from the single-token kernels,
    /// so the output is bit-identical to the 1b per-row looped form.
    fn attentionLayerBatchedDecode(self: *ForwardGemma, L: u32, B: u32, b: *BatchScratch, pos_buf: *const CudaBuffer, slot_buf: *const CudaBuffer, max_seq_len: u32) !void {
        const d = self.d;
        const ctx = self.ctx;
        const g = self.geom[L];
        const f4 = @sizeOf(f32);
        const wan = self.layer(L, "attn_norm.weight");
        const wq = self.layer(L, "attn_q.weight");
        const wk = self.layer(L, "attn_k.weight");
        const wv_opt = self.model.getLayer(L, "attn_v.weight");
        const wqn = self.layer(L, "attn_q_norm.weight");
        const wkn = self.layer(L, "attn_k_norm.weight");
        const wagt = self.model.getLayer(L, "attn_gate.weight");
        if (d.is_muse and (wv_opt == null or wagt == null)) return error.MissingTensor;
        const wo = self.layer(L, "attn_output.weight");
        const wpan = self.layer(L, "post_attention_norm.weight");
        const wfn = self.layer(L, "ffn_norm.weight");
        const wfg = self.layer(L, "ffn_gate.weight");
        const wfu = self.layer(L, "ffn_up.weight");
        const kk = self.kv_k_slots.?;
        const vv = self.kv_v_slots.?;

        var cmd = try command.beginCommand(ctx);
        const rms = RmsPush{ .N = d.n_embd, .eps = d.rms_eps };
        const post_rms = RmsPush{ .N = d.n_embd, .eps = d.post_rms_eps };
        const q8_q4 = is_rocm and d.is_muse and B == 1 and self.decode_b1 and
            self.use_decode_q8_q4 and wq.info.type_ == .q4_k and
            wk.info.type_ == .q4_k and wagt.?.info.type_ == .q4_k and
            (d.n_embd & 255) == 0;
        const q8_qk = is_rocm and !d.is_muse and B == 1 and self.decode_b1 and
            self.use_decode_q8_q4 and wq.info.type_ == .q4_k and
            wk.info.type_ == .q4_k and (d.n_embd & 255) == 0;
        const q8_v_q4 = is_rocm and B == 1 and self.decode_b1 and wv_opt != null and
            self.use_decode_q8_q4 and wv_opt.?.info.type_ == .q4_k and
            (d.n_embd & 255) == 0;
        const q8_v_q6 = is_rocm and B == 1 and self.decode_b1 and wv_opt != null and
            self.use_decode_q8_q6_proj and wv_opt.?.info.type_ == .q6_k and
            (d.n_embd & 255) == 0;
        const q8_v = q8_v_q4 or q8_v_q6;
        const q8_front = q8_q4 or q8_qk or q8_v;
        const prev_has_scale = L > 0 and self.model.getLayer(L - 1, "layer_output_scale.weight") != null;
        const chained_attn_norm = self.use_muse_norm_chain and q8_q4 and self.use_rocm_rms_q8 and L > 0 and !prev_has_scale;

        // (1) Batched pre-attn norm + Q/K/V projections over B rows.
        if (chained_attn_norm) {
            // Previous layer's post-FFN fused tail already populated b.norm and
            // its packed-Q8 twin on the same ordered stream.
        } else if (q8_front and self.use_rocm_rms_q8) {
            const rms_q8 = RmsQ8Push{ .N = d.n_embd, .eps = d.rms_eps, .T = 1 };
            cmd.dispatch(&self.pipes.rms_norm_quant_q8, .{ 1, 1, 1 }, .{ 1024, 1, 1 }, &.{ &b.hidden, &wan.gpu_buffer, &b.norm, &b.act_q8 }, &rms_q8, @sizeOf(RmsQ8Push), 0);
        } else {
            cmd.dispatch(&self.pipes.rms_norm, .{ B, 1, 1 }, .{ 256, 1, 1 }, &.{ &b.hidden, &wan.gpu_buffer, &b.norm }, &rms, @sizeOf(RmsPush), 0);
            if (q8_front) {
                const qp = QuantActPush{ .K = d.n_embd, .T = 1 };
                cmd.dispatch(&self.pipes.quantize_act_q8, .{ ceilDiv(d.n_embd, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &b.norm, &b.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
            }
        }
        if (q8_q4) {
            const wg = wagt.?;
            if (self.use_decode_q8_q4_pair) {
                const pair = Dmmv2Push{ .M0 = g.q_dim, .M1 = g.q_dim, .K = d.n_embd, .pair_reduce = 1 };
                cmd.dispatch(&self.pipes.dmmv_q4k_pair_q8, .{ g.q_dim, 1, 1 }, .{ 64, 1, 1 }, &.{ &wq.gpu_buffer, &wg.gpu_buffer, &b.act_q8, &b.q, &b.gate }, &pair, @sizeOf(Dmmv2Push), 0);
            } else {
                const proj = DmmvPush{ .M = g.q_dim, .K = d.n_embd };
                cmd.dispatch(&self.pipes.dmmv_q4k_q8_fast, .{ g.q_dim, 1, 1 }, .{ 64, 1, 1 }, &.{ &wq.gpu_buffer, &b.act_q8, &b.q }, &proj, @sizeOf(DmmvPush), 0);
                cmd.dispatch(&self.pipes.dmmv_q4k_q8_fast, .{ g.q_dim, 1, 1 }, .{ 64, 1, 1 }, &.{ &wg.gpu_buffer, &b.act_q8, &b.gate }, &proj, @sizeOf(DmmvPush), 0);
            }
            const kproj = DmmvPush{ .M = g.kv_dim, .K = d.n_embd };
            cmd.dispatch(&self.pipes.dmmv_q4k_q8_fast, .{ g.kv_dim, 1, 1 }, .{ 64, 1, 1 }, &.{ &wk.gpu_buffer, &b.act_q8, &b.k }, &kproj, @sizeOf(DmmvPush), 0);
        } else if (q8_qk) {
            const pair = Dmmv2Push{ .M0 = g.q_dim, .M1 = g.kv_dim, .K = d.n_embd, .pair_reduce = 1 };
            cmd.dispatch(&self.pipes.dmmv_q4k_pair_q8, .{ g.q_dim, 1, 1 }, .{ 64, 1, 1 }, &.{ &wq.gpu_buffer, &wk.gpu_buffer, &b.act_q8, &b.q, &b.k }, &pair, @sizeOf(Dmmv2Push), 0);
        } else {
            self.gemmDispatch(&cmd, wq, &b.norm, &b.q, g.q_dim, d.n_embd, B);
            self.gemmDispatchA(&cmd, wk, &b.norm, &b.k, g.kv_dim, d.n_embd, B, true);
            if (wagt) |wg| self.gemmDispatchA(&cmd, wg, &b.norm, &b.gate, g.q_dim, d.n_embd, B, true);
        }
        if (wv_opt) |wv| {
            if (q8_v_q4) {
                const vproj = DmmvPush{ .M = g.kv_dim, .K = d.n_embd };
                cmd.dispatch(&self.pipes.dmmv_q4k_q8_fast, .{ g.kv_dim, 1, 1 }, .{ 64, 1, 1 }, &.{ &wv.gpu_buffer, &b.act_q8, &b.v }, &vproj, @sizeOf(DmmvPush), 0);
            } else if (q8_v_q6) {
                const vproj = DmmvPush{ .M = g.kv_dim, .K = d.n_embd };
                cmd.dispatch(&self.pipes.dmmv_q6k_q8_fast, .{ g.kv_dim, 1, 1 }, .{ 64, 1, 1 }, &.{ &wv.gpu_buffer, &b.act_q8, &b.v }, &vproj, @sizeOf(DmmvPush), 0);
            } else {
                self.gemmDispatchA(&cmd, wv, &b.norm, &b.v, g.kv_dim, d.n_embd, B, true);
            }
        }

        // (2) ONE batched per-seq V/Q/K norm+RoPE+KV-write into each row's slot at
        // its own position. v_in is b.v on SWA layers (Wv present) else the raw K
        // projection b.k (mirrors the production single-seq path's v_src fallback).
        const inv_freq = if (g.is_swa) &self.inv_freq_swa else &self.inv_freq_full;
        const nr_sh = g.head_dim * f4;
        const v_in: *const CudaBuffer = if (wv_opt != null) &b.v else &b.k;
        // Rows one slot holds in this layer: the ring's rows on sliding layers.
        const slot_rows = self.kvRows(L, self.slot_ctx);
        const ring = self.ringOf(L);
        const mirror: u32 = @intFromBool(ring != 0 and self.swa_mirror);
        // A Q8 layer's writer leaves each row's F32 K/V in staging row
        // slots[b] (one row a slot: slot_ctx 1, a ring of 1); the rows are
        // quantized into the cache below.
        const q8_kv = self.layerQ8(L);
        if (q8_kv and self.kv_stage_rows < self.n_slots) return error.KvStageNotAllocated;
        const write_rows: u32 = if (q8_kv) 1 else slot_rows;
        const write_ring: u32 = if (q8_kv) 1 else ring;
        const k_dst: *const CudaBuffer = if (q8_kv) &self.kv_stage_k.? else &kk[L];
        const v_dst: *const CudaBuffer = if (q8_kv) &self.kv_stage_v.? else &vv[L];
        if (d.is_muse) {
            const write_f16 = self.kv_k_f16_slots != null and self.kv_v_f16_slots != null;
            const k16: *const CudaBuffer = if (self.kv_k_f16_slots) |ks| &ks[L] else &b.act_f16;
            const v16: *const CudaBuffer = if (self.kv_v_f16_slots) |vs| &vs[L] else &b.act_f16;
            const qkv = MuseQkvSeqPush{ .head_dim = g.head_dim, .eps = d.rms_eps, .rope_dim = g.rope_dim, .n_head = d.n_head, .n_kv_head = g.n_kv_head, .slot_ctx = write_rows, .use_rope = @intFromBool(g.is_swa), .write_f16 = @intFromBool(write_f16 and !q8_kv), .ring = write_ring, .mirror = mirror };
            cmd.dispatch(&self.pipes.muse_norm_qkv_seq, .{ d.n_head + 2 * g.n_kv_head, B, 1 }, .{ 256, 1, 1 }, &.{ &b.q, &b.k, v_in, &wqn.gpu_buffer, &wkn.gpu_buffer, inv_freq, &b.q, k_dst, v_dst, &b.act_f16, k16, v16, pos_buf, slot_buf }, &qkv, @sizeOf(MuseQkvSeqPush), nr_sh);
        } else {
            const qkv = RmsRopeQkvSeqPush{ .head_dim = g.head_dim, .eps = d.rms_eps, .rope_dim = g.rope_dim, .n_head = d.n_head, .n_kv_head = g.n_kv_head, .slot_ctx = write_rows, .ring = write_ring, .mirror = mirror };
            cmd.dispatch(&self.pipes.rms_norm_rope_qkv_seq, .{ d.n_head + 2 * g.n_kv_head, B, 1 }, .{ 256, 1, 1 }, &.{ &b.q, &b.k, v_in, &wqn.gpu_buffer, &wkn.gpu_buffer, inv_freq, &b.q, k_dst, v_dst, pos_buf, slot_buf }, &qkv, @sizeOf(RmsRopeQkvSeqPush), nr_sh);
        }
        if (q8_kv) {
            const store = GemmaKvQ8RowsPush{ .kv_dim = g.kv_dim, .slot_ctx = slot_rows };
            cmd.dispatch(&self.pipes.kv_q8_store_seq, .{ ceilDiv(g.kv_dim, 256), B, 1 }, .{ 256, 1, 1 }, &.{ k_dst, &kk[L], v_dst, &vv[L], pos_buf, slot_buf }, &store, @sizeOf(GemmaKvQ8RowsPush), 0);
        }

        // (3) ONE batched per-seq causal (sliding-window on SWA) softmax attention:
        // grid=(n_head, B); row b reads slot slots[b]'s history [0..positions[b]].
        const window: u32 = if (g.is_swa) d.sliding_window else 0;
        const attn = GemmaAttnSlotPush{ .head_dim = g.head_dim, .n_heads = d.n_head, .n_kv_heads = g.n_kv_head, .slot_ctx = slot_rows, .scale_bits = if (d.attn_scale != 0) @bitCast(d.attn_scale) else 0, .window = window, .ring = ring };
        const span = self.attnSpan(L, max_seq_len);
        const q8_o = is_rocm and B == 1 and self.decode_b1 and
            self.use_decode_q8_q4 and wo.info.type_ == .q4_k and
            (g.q_dim & 255) == 0;
        const use_split = self.useSplit(L, max_seq_len);
        const use_muse_blas_attn = !use_split and q8_o and self.use_muse_attn_blas and !self.capturing and
            self.kvWindowContiguous(L) and
            self.kv_k_f16_slots != null and self.kv_v_f16_slots != null and
            max_seq_len >= self.muse_attn_blas_min and g.head_dim == 128 and
            d.n_head == 32 and g.n_kv_head == 2;
        const use_gemma_blas_attn = !use_split and is_rocm and !d.is_muse and B == 1 and
            !self.capturing and self.kvWindowContiguous(L) and envFlag("ZINC_ROCM_GEMMA_ATTN_BLAS", is_rocm);
        if (use_split) {
            const muse_q8 = d.is_muse and q8_o;
            try self.splitAttention(&cmd, L, B, max_seq_len, &b.q, &kk[L], &vv[L], if (muse_q8) .{ .muse_q8 = .{ .gate = &b.gate, .packed_row = &b.act_q8 } } else .{ .row = &b.attn_out }, .{ pos_buf, slot_buf }, slot_rows);
            const qp = QuantActPush{ .K = g.q_dim, .T = 1 };
            if (muse_q8) {
                // Gated and packed by the split's combine step.
            } else if (d.is_muse) {
                const sm = SigmoidMulPush{ .N = B * g.q_dim };
                cmd.dispatch(&self.pipes.sigmoid_mul, .{ ceilDiv(B * g.q_dim, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &b.attn_out, &b.gate, &b.attn_out }, &sm, @sizeOf(SigmoidMulPush), 0);
            } else if (q8_o) {
                cmd.dispatch(&self.pipes.quantize_act_q8, .{ ceilDiv(g.q_dim, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &b.attn_out, &b.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
            }
        } else if (use_gemma_blas_attn) {
            const active_seq_len = if (window != 0) @min(max_seq_len, window) else max_seq_len;
            const seq_start = max_seq_len - active_seq_len;
            const slot = self.slots_host.?[0];
            const heads_per_kv = d.n_head / g.n_kv_head;
            const score_stride = self.max_ctx;
            const kv_elem = (@as(usize, slot) * slot_rows + self.kvRow(L, seq_start)) * g.kv_dim;
            shim.cuda_cublas_sgemm_strided_batched(
                self.ctx,
                1,
                0,
                active_seq_len,
                heads_per_kv,
                g.head_dim,
                kk[L].handle,
                kv_elem * @sizeOf(f32),
                g.kv_dim,
                g.head_dim,
                b.q.handle,
                0,
                g.head_dim,
                heads_per_kv * g.head_dim,
                b.attn_scores.handle,
                0,
                score_stride,
                heads_per_kv * score_stride,
                g.n_kv_head,
                0.0,
            );
            const score_scale: f32 = if (d.attn_scale != 0) d.attn_scale else 1.0 / std.math.sqrt(@as(f32, @floatFromInt(g.head_dim)));
            const softmax = MuseAttnSoftmaxPush{ .seq_len = active_seq_len, .stride = score_stride, .n_heads = d.n_head, .scale_bits = @bitCast(score_scale) };
            cmd.dispatch(&self.pipes.gemma_attention_softmax_f32_inplace, .{ d.n_head, 1, 1 }, .{ 256, 1, 1 }, &.{&b.attn_scores}, &softmax, @sizeOf(MuseAttnSoftmaxPush), 0);
            shim.cuda_cublas_sgemm_strided_batched(
                self.ctx,
                0,
                0,
                g.head_dim,
                heads_per_kv,
                active_seq_len,
                vv[L].handle,
                kv_elem * @sizeOf(f32),
                g.kv_dim,
                g.head_dim,
                b.attn_scores.handle,
                0,
                score_stride,
                heads_per_kv * score_stride,
                b.attn_out.handle,
                0,
                g.head_dim,
                heads_per_kv * g.head_dim,
                g.n_kv_head,
                0.0,
            );
            if (q8_o) {
                const qp = QuantActPush{ .K = g.q_dim, .T = 1 };
                cmd.dispatch(&self.pipes.quantize_act_q8, .{ ceilDiv(g.q_dim, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &b.attn_out, &b.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
            }
        } else if (use_muse_blas_attn) {
            // For Muse's fixed 16:1 GQA groups, express attention as two fp16
            // input/fp32 accumulation GEMM pairs. QK writes [head,key] scores,
            // softmax packs probabilities to fp16, and PV emits fp32 attention.
            // Persistent half KV avoids an O(context) recast on every token.
            const seq_len = if (window != 0) @min(max_seq_len, window) else max_seq_len;
            const seq_start = max_seq_len - seq_len;
            const slot = self.slots_host.?[0];
            const heads_per_kv = d.n_head / g.n_kv_head;
            const score_stride = self.max_ctx;
            const kk16 = self.kv_k_f16_slots.?;
            const vv16 = self.kv_v_f16_slots.?;
            const kv_elem = (@as(usize, slot) * slot_rows + self.kvRow(L, seq_start)) * g.kv_dim;
            shim.cuda_cublas_hgemm_strided_batched(
                self.ctx,
                1,
                0,
                seq_len,
                heads_per_kv,
                g.head_dim,
                kk16[L].handle,
                kv_elem * @sizeOf(u16),
                g.kv_dim,
                g.head_dim,
                b.act_f16.handle,
                0,
                g.head_dim,
                heads_per_kv * g.head_dim,
                b.attn_scores.handle,
                0,
                score_stride,
                heads_per_kv * score_stride,
                g.n_kv_head,
                0.0,
            );
            const score_scale: f32 = if (d.attn_scale != 0) d.attn_scale else 1.0 / std.math.sqrt(@as(f32, @floatFromInt(g.head_dim)));
            const softmax = MuseAttnSoftmaxPush{ .seq_len = seq_len, .stride = score_stride, .n_heads = d.n_head, .scale_bits = @bitCast(score_scale) };
            cmd.dispatch(&self.pipes.muse_attention_softmax_inplace, .{ d.n_head, 1, 1 }, .{ 256, 1, 1 }, &.{ &b.attn_scores, &b.attn_probs }, &softmax, @sizeOf(MuseAttnSoftmaxPush), 0);
            shim.cuda_cublas_hgemm_strided_batched(
                self.ctx,
                0,
                0,
                g.head_dim,
                heads_per_kv,
                seq_len,
                vv16[L].handle,
                kv_elem * @sizeOf(u16),
                g.kv_dim,
                g.head_dim,
                b.attn_probs.handle,
                0,
                score_stride,
                heads_per_kv * score_stride,
                b.attn_out.handle,
                0,
                g.head_dim,
                heads_per_kv * g.head_dim,
                g.n_kv_head,
                0.0,
            );
            const qp = QuantActPush{ .K = g.q_dim, .T = 1 };
            cmd.dispatch(&self.pipes.sigmoid_mul_quant_q8, .{ ceilDiv(g.q_dim, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &b.attn_out, &b.gate, &b.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
        } else if (q8_o and d.is_muse) {
            cmd.dispatch(&self.pipes.muse_attention_batched_seq_q8, .{ d.n_head, B, 1 }, .{ 256, 1, 1 }, &.{ &b.q, &kk[L], &vv[L], &b.gate, &b.act_q8, pos_buf, slot_buf }, &attn, @sizeOf(GemmaAttnSlotPush), span * 4);
        } else {
            const seq_pipe = if (!d.is_muse and self.use_attn_v2 and g.head_dim <= 256)
                &self.pipes.gemma_attention_batched_seq_v2
            else
                &self.pipes.gemma_attention_batched_seq;
            // No staged rows in decode: the stage arguments are unused.
            cmd.dispatch(seq_pipe, .{ d.n_head, B, 1 }, .{ 256, 1, 1 }, &.{ &b.q, &kk[L], &vv[L], &b.attn_out, pos_buf, slot_buf, &kk[L], &vv[L] }, &attn, @sizeOf(GemmaAttnSlotPush), span * 4);
            if (d.is_muse) {
                const sm = SigmoidMulPush{ .N = B * g.q_dim };
                cmd.dispatch(&self.pipes.sigmoid_mul, .{ ceilDiv(B * g.q_dim, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &b.attn_out, &b.gate, &b.attn_out }, &sm, @sizeOf(SigmoidMulPush), 0);
            } else if (q8_o) {
                const qp = QuantActPush{ .K = g.q_dim, .T = 1 };
                cmd.dispatch(&self.pipes.quantize_act_q8, .{ ceilDiv(g.q_dim, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &b.attn_out, &b.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
            }
        }

        // (4) Batched O projection + fused post-attn norm + residual over B rows.
        if (q8_o) {
            const oproj = DmmvPush{ .M = d.n_embd, .K = g.q_dim };
            cmd.dispatch(&self.pipes.dmmv_q4k_q8_fast, .{ d.n_embd, 1, 1 }, .{ 64, 1, 1 }, &.{ &wo.gpu_buffer, &b.act_q8, &b.o }, &oproj, @sizeOf(DmmvPush), 0);
        } else {
            self.gemmDispatch(&cmd, wo, &b.attn_out, &b.o, d.n_embd, g.q_dim, B);
        }
        const post_block: u32 = if (is_rocm and B == 1 and self.decode_b1) gemmaNormBlock() else 256;
        const chain_ffn_norm = self.use_muse_norm_chain and q8_o and self.use_rocm_rms_q8 and
            self.use_decode_q8_ffn and wfg.info.type_ == .q4_k and wfu.info.type_ == .q4_k;
        if (chain_ffn_norm) {
            const chain = RmsResidualQ8Push{ .N = d.n_embd, .post_eps = d.post_rms_eps, .pre_eps = d.rms_eps, .T = 1 };
            cmd.dispatch(&self.pipes.rms_norm_residual_norm_quant_q8, .{ 1, 1, 1 }, .{ 1024, 1, 1 }, &.{ &b.o, &wpan.gpu_buffer, &b.hidden, &wfn.gpu_buffer, &b.ffn_norm, &b.act_q8 }, &chain, @sizeOf(RmsResidualQ8Push), 0);
        } else {
            cmd.dispatch(&self.pipes.rms_norm_residual, .{ B, 1, 1 }, .{ post_block, 1, 1 }, &.{ &b.o, &wpan.gpu_buffer, &b.hidden }, &post_rms, @sizeOf(RmsPush), 0);
        }
        // Async on the shared stream; chains before the FFN block + next layer.
        self.submit(cmd);
    }

    /// Batched prefill GEMM dispatch: Y[T,M] = A[T,K]·W[M,K]^T. Q4_K/Q5_K/Q6_K
    /// weights take the register-blocked gemm_*_tiled_v2 tile; any other quant
    /// (q8_0/f32) falls back to a per-token dmmv loop (correctness-first). Buffers
    /// are token-major [T,K] (x) and [T,M] (y), contiguous (a_offset/x/y == 0).
    fn gemmDispatch(self: *ForwardGemma, cmd: *command.CudaCommand, w: *const LoadedTensor, x: *const CudaBuffer, y: *const CudaBuffer, M: u32, K: u32, T: u32) void {
        self.gemmDispatchA(cmd, w, x, y, M, K, T, false);
    }

    /// As `gemmDispatch`, but `a_preconv=true` (cycle 19, only honored when
    /// `use_tc_sharea`) signals that act_f16 ALREADY holds this GEMM's input x
    /// downcast to fp16 — set by a PRECEDING gemmDispatch on the same command that
    /// read the SAME x (e.g. attn K/V after Q; FFN up after gate). The redundant
    /// f32_to_f16 recast is then skipped and the TC kernel reads the existing
    /// act_f16. Byte-identical: x is unchanged and nothing writes act_f16 between
    /// the group's GEMMs, so the staged half bits are bit-for-bit Q's/gate's.
    fn gemmDispatchA(self: *ForwardGemma, cmd: *command.CudaCommand, w: *const LoadedTensor, x: *const CudaBuffer, y: *const CudaBuffer, M: u32, K: u32, T: u32, a_preconv: bool) void {
        // Effort 28: B==1 decode → tuned matvec (decodeStep's path). All decode
        // projections/FFN GEMMs overwrite y (acc_mode 0) and are contiguous
        // (a_offset 0) at T==1, so this is a drop-in for the batched-GEMM tile.
        // Only set on a B==1 decodeBatch step; prefill (a_preconv staging) never
        // reaches here with decode_b1 true.
        if (T == 1 and self.decode_b1) {
            self.dmmvDispatch(cmd, w, x, y, M, K, 0, 0);
            return;
        }
        // Effort 28: small-B (2..8) Q4_K token-batch matvec. x/y are token-major
        // [T,*] (contiguous), and every decode GEMM here overwrites y (the residual
        // is the separate rms_norm_residual, not GEMM acc) → acc_mode 0. Reads each
        // Q4_K weight row ONCE, amortizing the dequant over the T tokens →
        // bandwidth-bound, no tile waste, bit-identical to dmmv_q4k_fast per row.
        // Skip when the normf16 opt-in staged the fp16 norm into act_f16 instead of
        // materializing the f32 x this kernel reads (a_preconv & use_tc_normf16).
        if (self.decode_mrow and T >= 2 and T <= 27 and !(a_preconv and self.use_tc_normf16)) {
            // Q4_K covers proj/gate/up; Q6_K covers gemma-31b's ffn_down; Q5_K/Q8_0
            // cover other mixed-quant dense weights. All bit-identical-per-row to
            // their *_fast matvec → token-identical to the serial decode path.
            const btok: ?*CudaPipeline = switch (w.info.type_) {
                .q4_k => &self.pipes.dmmv_q4k_btok[T - 2],
                .q6_k => &self.pipes.dmmv_q6k_btok[T - 2],
                .q5_k => &self.pipes.dmmv_q5k_btok[T - 2],
                .q8_0 => &self.pipes.dmmv_q8_0_btok[T - 2],
                else => null,
            };
            if (btok) |pipe| {
                const push = DmmvPush{ .M = M, .K = K };
                cmd.dispatch(pipe, .{ M, 1, 1 }, .{ 64, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &push, @sizeOf(DmmvPush), 0);
                return;
            }
        }
        const gi: ?usize = switch (w.info.type_) {
            .q4_k => 0,
            .q5_k => 1,
            .q6_k => 2,
            .q8_0 => 3,
            else => null,
        };
        if (gi) |idx| {
            const push = GemmPush{ .M = M, .K = K, .T = T };
            q8_cache: {
                if (is_rocm and idx == 3 and T >= 16) if (self.q8_f16_cache) |*cache| {
                    // Only the GEMM that converts the shared activation may
                    // copy its group, so the others follow its path even if
                    // free memory changes between them.
                    const w_f16_handle = self.cachedF16(cmd, cache, @intFromPtr(w.gpu_buffer.handle), !a_preconv) orelse break :q8_cache;
                    const b = &self.batch.?;
                    if (!a_preconv) {
                        const cvt = F32ToF16Push{ .N = T * K };
                        cmd.dispatch(&self.pipes.f32_to_f16, .{ ceilDiv(T * K, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ x, &b.act_f16 }, &cvt, @sizeOf(F32ToF16Push), 0);
                    }
                    shim.cuda_cublas_hgemm(self.ctx, @intCast(M), @intCast(T), @intCast(K), w_f16_handle, b.act_f16.handle, y.handle, 0.0);
                    return;
                };
            }
            if (is_rocm and idx == 3 and !envFlag("ZINC_ROCM_GEMMA_Q8_PREFILL", true)) {
                var t: u32 = 0;
                while (t < T) : (t += 1) {
                    const mv = DmmvPush{ .M = M, .K = K, .x_offset = t * K * 4, .y_offset = t * M * 4 };
                    cmd.dispatch(&self.pipes.dmmv_fast[3], .{ M, 1, 1 }, .{ 64, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &mv, @sizeOf(DmmvPush), 0);
                }
                return;
            }
            // RDNA4 integer-WMMA path shared with the Qwen ROCm backend. Quantize
            // each token row to Q8_1 once, then multiply the original K-quantized
            // weights directly; this avoids the CUDA-only fp16 WMMA stubs and the
            // full-weight dequantization cost of hipBLAS on short/medium prompts.
            if (comptime is_rocm) {
                const q8_wmma = envFlag("ZINC_ROCM_GEMMA_Q8_PREFILL", true);
                if (T >= self.q8_gemm_min_t and idx <= 3 and (idx != 3 or q8_wmma)) {
                    const b = &self.batch.?;
                    if (!a_preconv) {
                        const qp = QuantActPush{ .K = K, .T = T };
                        cmd.dispatch(&self.pipes.quantize_act_q8, .{ ceilDiv(K, 256), T, 1 }, .{ 256, 1, 1 }, &.{ x, &b.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
                    }
                    const q8push = GemmPush{ .M = M, .K = K, .T = T, .q8_stride = K / 32 * 36 };
                    const use_t48 = T <= 48;
                    const use_t64 = !use_t48 and T <= 64;
                    const use_t80 = !use_t48 and !use_t64 and T <= 80;
                    const qpipe = if (use_t48) switch (idx) {
                        0 => &self.pipes.gemm_q4k_wmma_i8_t48,
                        1 => &self.pipes.gemm_q5k_wmma_i8_t48,
                        2 => &self.pipes.gemm_q6k_wmma_i8_t48,
                        else => &self.pipes.gemm_q8_0_wmma_i8_t48,
                    } else if (use_t64) switch (idx) {
                        0 => &self.pipes.gemm_q4k_wmma_i8_t64,
                        1 => &self.pipes.gemm_q5k_wmma_i8_t64,
                        2 => &self.pipes.gemm_q6k_wmma_i8_t64,
                        else => if (envFlag("ZINC_Q8_M32", false))
                            &self.pipes.gemm_q8_0_wmma_i8_t64_m32
                        else if (envFlag("ZINC_Q8_M64", false))
                            &self.pipes.gemm_q8_0_wmma_i8_t64_m64
                        else
                            &self.pipes.gemm_q8_0_wmma_i8_t64,
                    } else if (use_t80) switch (idx) {
                        0 => &self.pipes.gemm_q4k_wmma_i8_t80,
                        1 => &self.pipes.gemm_q5k_wmma_i8_t80,
                        2 => &self.pipes.gemm_q6k_wmma_i8_t80,
                        else => &self.pipes.gemm_q8_0_wmma_i8_t80,
                    } else switch (idx) {
                        0 => &self.pipes.gemm_q4k_wmma_i8,
                        1 => &self.pipes.gemm_q5k_wmma_i8,
                        2 => &self.pipes.gemm_q6k_wmma_i8,
                        else => &self.pipes.gemm_q8_0_wmma_i8,
                    };
                    // Fewer than 16 tokens are a tail with no tiles before it.
                    const tail = if (T < 16) T else T % 112;
                    const use_t16_tail = T < 16 or (!use_t48 and !use_t64 and !use_t80 and T > 112 and tail > 0 and tail <= 16);
                    const main_tiles = if (use_t16_tail) T / 112 else ceilDiv(T, 112);
                    const q8_m32 = use_t64 and idx == 3 and envFlag("ZINC_Q8_M32", false);
                    const q8_m64 = use_t64 and idx == 3 and !q8_m32 and envFlag("ZINC_Q8_M64", false);
                    const tile_rows: u32 = if (q8_m32) 32 else if (q8_m64) 64 else 128;
                    const threads: u32 = if (q8_m32) 64 else if (q8_m64) 128 else 256;
                    if (main_tiles > 0) cmd.dispatch(qpipe, .{ ceilDiv(M, tile_rows), main_tiles, 1 }, .{ threads, 1, 1 }, &.{ &w.gpu_buffer, x, &b.act_q8, y }, &q8push, @sizeOf(GemmPush), 0);
                    if (use_t16_tail) {
                        const tail_pipe = switch (idx) {
                            0 => &self.pipes.gemm_q4k_wmma_i8_t16,
                            1 => &self.pipes.gemm_q5k_wmma_i8_t16,
                            2 => &self.pipes.gemm_q6k_wmma_i8_t16,
                            else => &self.pipes.gemm_q8_0_wmma_i8_t16,
                        };
                        var tail_push = q8push;
                        tail_push.x_offset = (T - tail) * K * @sizeOf(f32);
                        cmd.dispatch(tail_pipe, .{ ceilDiv(M, 128), 1, 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, x, &b.act_q8, y }, &tail_push, @sizeOf(GemmPush), 0);
                    }
                    return;
                }
            }
            // Effort 26 cycle 9: dense Q4_K GEMM (idx 0) on cuBLAS fp16 tensor
            // cores — ~6× gemm_q4k_tc in isolation. (1) dequant the Q4_K weight
            // [M,K] → fp16 (b.w_f16); (2) downcast the f32 activation [T,K] → fp16
            // (b.act_f16) once; (3) cublasGemmEx fp16→fp32. All three run on the
            // ctx stream (dequant/convert via cmd, cuBLAS via cublasSetStream) so
            // they are correctly ordered. fp16-rounded → token-correctness gate
            // (same as the TC path), NOT byte-identical. Gated on T >= cublas_min_t:
            // the full-weight dequant→fp16 round-trip is a fixed per-GEMM cost, so
            // cuBLAS only wins once it amortizes over enough tokens (+76% @T=512,
            // +15% @T=128, break-even @T=64) — below that, fall through to gemm_q4k_tc.
            // Cycle 10: idx==2 (Q6_K, gemma-31b ffn_down) also rides cuBLAS when
            // use_cublas_q6 — a dedicated dequant_q6k_to_f16 fills the SAME w_f16
            // scratch (sized to the largest dense weight = ff·n_embd, which covers
            // the down weight) and the cuBLAS call is shape-generic.
            if (self.use_cublas and T >= self.cublas_min_t and (idx == 0 or (idx == 2 and self.use_cublas_q6))) {
                const b = &self.batch.?;
                if (idx == 0) {
                    const dq = DequantQ4KPush{ .M = M, .K = K };
                    cmd.dispatch(&self.pipes.dequant_q4k_to_f16, .{ ceilDiv(M * K, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, &b.w_f16 }, &dq, @sizeOf(DequantQ4KPush), 0);
                } else {
                    const dq = DequantQ6KPush{ .M = M, .K = K };
                    cmd.dispatch(&self.pipes.dequant_q6k_to_f16, .{ ceilDiv(M * K, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, &b.w_f16 }, &dq, @sizeOf(DequantQ6KPush), 0);
                }
                const a16 = &b.act_f16;
                if (!(a_preconv and (self.use_tc_sharea or self.use_tc_normf16))) {
                    const cvt = F32ToF16Push{ .N = T * K };
                    cmd.dispatch(&self.pipes.f32_to_f16, .{ ceilDiv(T * K, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ x, a16 }, &cvt, @sizeOf(F32ToF16Push), 0);
                }
                shim.cuda_cublas_hgemm(self.ctx, @intCast(M), @intCast(T), @intCast(K), b.w_f16.handle, a16.handle, y.handle, 0.0);
                return;
            }
            // Cycle 11: when ZINC_BATCHED_TC is set, Q4_K GEMMs (idx 0 — the bulk of
            // the dense FLOPs: gate/up + attn Q/K/V/O) run on the fp16 tensor cores.
            if (self.use_tc and idx == 0 and self.use_tc_plain) {
                // Cycle 11 plain TC (A/B baseline): the kernel re-reads f32 A from
                // global once per output M-block. Same GemmPush/grid/block.
                cmd.dispatch(&self.pipes.gemm_q4k_tc, .{ ceilDiv(M, 64), ceilDiv(T, 64), 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &push, @sizeOf(GemmPush), 0);
                return;
            }
            if (self.use_tc and idx == 0) {
                // Cycle 12: pre-convert the f32 activation [T,K] to fp16 ONCE
                // (f32_to_f16) so the TC GEMM reads half-width A — the TC kernel
                // otherwise re-reads f32 A once per output M-block, and that f32
                // activation traffic (~7× the Q4_K weight traffic for a 64×64 tile)
                // is what makes the dense GEMM memory-bound. The downcast uses the
                // SAME __float2half the TC kernel applied in shared → byte-for-byte
                // identical output, just half the dominant A read traffic.
                const a16 = &self.batch.?.act_f16;
                // Cycle 19: skip the recast when a preceding same-x GEMM already
                // filled act_f16 (shared-A) — byte-identical, one fewer launch+read.
                // Cycle 21: also skip when the norm/GeGLU producer already emitted the
                // fp16 activation into act_f16 (normf16) — the recast is fully gone.
                if (!(a_preconv and (self.use_tc_sharea or self.use_tc_normf16))) {
                    const cvt = F32ToF16Push{ .N = T * K };
                    cmd.dispatch(&self.pipes.f32_to_f16, .{ ceilDiv(T * K, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ x, a16 }, &cvt, @sizeOf(F32ToF16Push), 0);
                }
                // Cycle 15: DEFAULT to the 8 KB-shared lowsmem kernel (same 64×64
                // grid/block as m64 but ~3x occupancy → +11.6%, byte-identical). The
                // 24 KB m64 kernel (gemm_q4k_tc_f16a, cycle 12 default) is the A/B
                // kill-switch via ZINC_BATCHED_TC_M64. The wider 128×64 M-tile kernel
                // (gemm_q4k_tc_f16a_m128) halves the dominant f16-A re-read but its
                // 44 KB shared caps occupancy at 1 block/SM → -11.8%; kept opt-in via
                // ZINC_BATCHED_TC_M128. Both byte-identical to the lowsmem default.
                if (self.use_tc_m128_lowsmem) {
                    // Cycle 17: wider 128×64 M-tile (grid.x = M/128 → halved f16-A read)
                    // WITH the low-shared two-phase Cs (12 KB → ~6 blocks/SM, not m128's
                    // 1 block/SM). Byte-identical to the lowsmem default.
                    cmd.dispatch(&self.pipes.gemm_q4k_tc_f16a_m128_lowsmem, .{ ceilDiv(M, 128), ceilDiv(T, 64), 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, a16, y }, &push, @sizeOf(GemmPush), 0);
                } else if (self.use_tc_m128) {
                    cmd.dispatch(&self.pipes.gemm_q4k_tc_f16a_m128, .{ ceilDiv(M, 128), ceilDiv(T, 64), 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, a16, y }, &push, @sizeOf(GemmPush), 0);
                } else if (self.use_tc_m64) {
                    cmd.dispatch(&self.pipes.gemm_q4k_tc_f16a, .{ ceilDiv(M, 64), ceilDiv(T, 64), 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, a16, y }, &push, @sizeOf(GemmPush), 0);
                } else {
                    cmd.dispatch(&self.pipes.gemm_q4k_tc_f16a_lowsmem, .{ ceilDiv(M, 64), ceilDiv(T, 64), 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, a16, y }, &push, @sizeOf(GemmPush), 0);
                }
                return;
            }
            if (self.use_tc and idx == 2 and self.use_tc_q6) {
                // Cycle 13: Q6_K weights (dense gemma-31b's ffn_down etc.) on the
                // fp16 tensor cores, same pre-converted-fp16-A pattern as Q4_K above
                // (f32_to_f16 once → half-width A read). gemm_q6k_tc_f16a mirrors the
                // f32 gemm_q6k_tiled_v2 dequant; fp16 rounding → token-correctness gate.
                const a16 = &self.batch.?.act_f16;
                if (!(a_preconv and (self.use_tc_sharea or self.use_tc_normf16))) { // cycle 19 shared-A + cycle 21 normf16 (see Q4_K branch)
                    const cvt = F32ToF16Push{ .N = T * K };
                    cmd.dispatch(&self.pipes.f32_to_f16, .{ ceilDiv(T * K, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ x, a16 }, &cvt, @sizeOf(F32ToF16Push), 0);
                }
                // Cycle 16: default to the proven 24 KB m64 Q6_K kernel (gemm_q6k_tc_f16a,
                // cycle 13); ZINC_BATCHED_TC_Q6_LOWSMEM opts into the byte-identical 8 KB-shared
                // lowsmem kernel (perf-neutral here — Q6_K is ~1/7 of the dense GEMM, below the
                // boost floor — so kept opt-in rather than promoted to default).
                if (self.use_tc_q6_lowsmem) {
                    cmd.dispatch(&self.pipes.gemm_q6k_tc_f16a_lowsmem, .{ ceilDiv(M, 64), ceilDiv(T, 64), 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, a16, y }, &push, @sizeOf(GemmPush), 0);
                } else {
                    cmd.dispatch(&self.pipes.gemm_q6k_tc_f16a, .{ ceilDiv(M, 64), ceilDiv(T, 64), 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, a16, y }, &push, @sizeOf(GemmPush), 0);
                }
                return;
            }
            // Same GemmPush / grid / block; gemm uses static shared only.
            cmd.dispatch(&self.pipes.gemm[idx], .{ ceilDiv(M, 64), ceilDiv(T, 64), 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &push, @sizeOf(GemmPush), 0);
            return;
        }
        // Fallback: loop the per-token matvec over the token-major buffers.
        const didx = dmmvIdx(w.info.type_);
        var t: u32 = 0;
        while (t < T) : (t += 1) {
            const push = DmmvPush{ .M = M, .K = K, .x_offset = t * K * 4, .y_offset = t * M * 4 };
            if (didx < 4) {
                cmd.dispatch(&self.pipes.dmmv_fast[didx], .{ M, 1, 1 }, .{ 64, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &push, @sizeOf(DmmvPush), 0);
            } else {
                cmd.dispatch(&self.pipes.dmmv[didx], .{ M, 1, 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &push, @sizeOf(DmmvPush), 0);
            }
        }
    }

    /// Allocate (or reuse) the token-major batched scratch for T tokens.
    fn ensureBatch(self: *ForwardGemma, T: u32) !*BatchScratch {
        if (self.batch) |*bb| {
            if (bb.t_cap >= T) return bb;
            self.freeBatch();
        }
        const d = self.d;
        const ctx = self.ctx;
        const f4 = @sizeOf(f32);
        const ff = d.ff_buf_max;
        var batch = std.mem.zeroes(BatchScratch);
        errdefer freeBatchBuffers(&batch);
        batch.t_cap = T;
        batch.positions = try buffer.createBuffer(ctx, @as(usize, T) * @sizeOf(u32));
        batch.slots = try buffer.createBuffer(ctx, @as(usize, T) * @sizeOf(u32));
        batch.hidden = try buffer.createBuffer(ctx, @as(usize, T) * d.n_embd * f4);
        batch.norm = try buffer.createBuffer(ctx, @as(usize, T) * d.n_embd * f4);
        batch.q = try buffer.createBuffer(ctx, @as(usize, T) * d.q_dim_max * f4);
        batch.k = try buffer.createBuffer(ctx, @as(usize, T) * d.kv_dim_max * f4);
        batch.v = try buffer.createBuffer(ctx, @as(usize, T) * d.kv_dim_max * f4);
        batch.attn_out = try buffer.createBuffer(ctx, @as(usize, T) * d.q_dim_max * f4);
        batch.o = try buffer.createBuffer(ctx, @as(usize, T) * d.n_embd * f4);
        batch.ffn_norm = try buffer.createBuffer(ctx, @as(usize, T) * d.n_embd * f4);
        batch.gate = try buffer.createBuffer(ctx, @as(usize, T) * ff * f4);
        batch.up = try buffer.createBuffer(ctx, @as(usize, T) * ff * f4);
        batch.geglu = try buffer.createBuffer(ctx, @as(usize, T) * ff * f4);
        batch.down = try buffer.createBuffer(ctx, @as(usize, T) * d.n_embd * f4);
        // Only MoE layers use the shared-expert, router and routed-expert rows
        // (sharedExpertBatched, routerBatched, moeRouted*): one row on a dense model.
        const moe_rows: usize = if (d.n_experts > 0) T else 1;
        batch.shared = try buffer.createBuffer(ctx, moe_rows * d.n_embd * f4);
        batch.router_in = try buffer.createBuffer(ctx, moe_rows * d.n_embd * f4);
        batch.router_logits = try buffer.createBuffer(ctx, @as(usize, T) * @max(@as(u32, 1), d.n_experts) * f4);
        batch.router_table = try buffer.createBuffer(ctx, @as(usize, T) * @max(@as(u32, 1), 2 * d.n_experts_used) * @sizeOf(u32));
        // Routed-expert FFN scratch: n_used routed experts × intermediate ef per token.
        batch.moe_norm_e = try buffer.createBuffer(ctx, moe_rows * d.n_embd * f4);
        batch.gate_e = try buffer.createBuffer(ctx, @as(usize, T) * @max(@as(u32, 1), d.n_experts_used * d.n_ff) * f4);
        batch.up_e = try buffer.createBuffer(ctx, @as(usize, T) * @max(@as(u32, 1), d.n_experts_used * d.n_ff) * f4);
        batch.geglu_e = try buffer.createBuffer(ctx, @as(usize, T) * @max(@as(u32, 1), d.n_experts_used * d.n_ff) * f4);
        batch.down_e = try buffer.createBuffer(ctx, @as(usize, T) * @max(@as(u32, 1), d.n_experts_used * d.n_embd) * f4);
        batch.moe_out_e = try buffer.createBuffer(ctx, moe_rows * d.n_embd * f4);
        batch.expert_order = try buffer.createBuffer(ctx, @as(usize, T) * @max(@as(u32, 1), d.n_experts_used) * @sizeOf(u32));
        // T2 grouped TC expert-GEMM scratch (P = T*n_used positions).
        batch.a_grouped = try buffer.createBuffer(ctx, moe_rows * @max(@as(u32, 1), d.n_experts_used) * d.n_embd * f4);
        batch.yg_gate = try buffer.createBuffer(ctx, @as(usize, T) * @max(@as(u32, 1), d.n_experts_used * d.n_ff) * f4);
        batch.yg_up = try buffer.createBuffer(ctx, @as(usize, T) * @max(@as(u32, 1), d.n_experts_used * d.n_ff) * f4);
        batch.expert_offsets = try buffer.createBuffer(ctx, (@max(@as(u32, 1), d.n_experts) + 1) * @sizeOf(u32));
        // T2 v1: max_pos = P + 64*n_experts bounds the padded order; tiles = max_pos/64.
        batch.padded_order = try buffer.createBuffer(ctx, @max(@as(usize, 1), @as(usize, T) * d.n_experts_used + 64 * @as(usize, d.n_experts)) * @sizeOf(u32));
        batch.tile_expert = try buffer.createBuffer(ctx, @max(@as(usize, 1), (@as(usize, T) * d.n_experts_used >> 2) + d.n_experts + 2) * @sizeOf(u32));
        // fp16 activation scratch: T × largest-activation halves (2 bytes each).
        // TC Q4_K GEMMs read A with K ∈ {n_embd (gate/up,Q/K/V), q_dim (O)};
        // size to the max of those and ff for headroom.
        batch.act_f16 = try buffer.createBuffer(ctx, @as(usize, T) * @max(ff, @max(d.q_dim_max, d.n_embd)) * @sizeOf(u16));
        batch.act_q8 = try buffer.createBuffer(ctx, native_memory_estimate.actQ8Bytes(T, @max(d.n_experts_used * d.n_ff, @max(ff, @max(d.q_dim_max, d.n_embd)))));
        batch.attn_scores = try buffer.createBuffer(ctx, @as(usize, d.n_head) * self.max_ctx * f4);
        batch.attn_probs = try buffer.createBuffer(ctx, @as(usize, d.n_head) * self.max_ctx * @sizeOf(u16));
        // Largest dense Q4_K weight: gate/up (ff·n_embd), O (n_embd·q_dim),
        // Q (q_dim·n_embd). Avoid an unused ff·q_dim allocation.
        // ROCm's T>=16 quantized GEMMs return through MMQ before the fp16
        // weight-staging branch. Reserving its unused 220.5 MiB prevents even
        // small batches from fitting beside Gemma 31B's 8K KV cache. Keep it for
        // CUDA and explicit BLAS thresholds below the MMQ boundary.
        if (!self.model.placement.host_embeddings)
            batch.w_f16 = try buffer.createBuffer(ctx, if (is_rocm and d.n_experts == 0 and !d.is_muse and self.cublas_min_t >= 16) 1 else memory_plan.densePrefillWeightScratchBytes(d.n_embd, d.q_dim_max, ff));
        self.batch = batch;
        return &self.batch.?;
    }

    fn freeBatchBuffers(batch: *BatchScratch) void {
        inline for (@typeInfo(BatchScratch).@"struct".field_names) |name| {
            if (comptime @TypeOf(@field(batch.*, name)) == CudaBuffer) buffer.freeBuffer(&@field(batch.*, name));
        }
    }

    /// Take `plan`'s long-prefill chunk and whole-prompt limit, and plan the
    /// weight cache: its groups in order, each whole while the plan's bytes
    /// hold it. Cached copies the new plan leaves out are freed.
    fn applyPrefillPlan(self: *ForwardGemma, plan: native_memory_estimate.GemmaPrefillPlan) !void {
        self.long_prefill_chunk = plan.chunk;
        self.long_prefill_min = plan.whole_max;
        const cache = if (self.q8_f16_cache) |*c| c else return;
        self.q8_f16_planned.clearRetainingCapacity();
        var bytes: u64 = 0;
        var want: u64 = 0;
        var planned: u32 = 0;
        for (self.q8_f16_groups, 0..) |g, i| {
            want += g.bytes;
            if (bytes + g.bytes > plan.weight_cache_bytes) continue;
            bytes += g.bytes;
            planned += 1;
            for (g.weights) |maybe| if (maybe) |t| try self.q8_f16_planned.put(self.allocator, @intFromPtr(t.gpu_buffer.handle), @intCast(i));
        }
        var stale: std.ArrayList(usize) = .empty;
        defer stale.deinit(self.allocator);
        var it = cache.keyIterator();
        while (it.next()) |key| if (!self.q8_f16_planned.contains(key.*)) try stale.append(self.allocator, key.*);
        if (stale.items.len > 0) self.waitPending();
        for (stale.items) |key| if (cache.fetchRemove(key)) |kv| {
            var b = kv.value;
            self.q8_f16_cache_bytes -= b.size;
            buffer.freeBuffer(&b);
        };
        log.info("Gemma prefill: whole prompts up to {d} tokens, long-prefill chunks of {d}, F16 weight copies {d} of {d} MiB ({d} of {d} groups)", .{
            plan.whole_max, plan.chunk, bytes / (1024 * 1024), want / (1024 * 1024), planned, self.q8_f16_groups.len,
        });
    }

    /// The F16 copy of the Q8_0 weight in buffer `key` for a prefill GEMM:
    /// cached, or, with `fill`, made now with the rest of its group when the
    /// plan holds it; null to take the Q8_0 path. A group whose copies cannot
    /// all be allocated leaves the plan whole, so its GEMMs keep one
    /// activation format.
    ///
    /// Only the GEMM that converts the activation (a_preconv false) passes
    /// `fill`. The use_tc normf16 paths call every GEMM of a group with
    /// a_preconv true, so none would fill and an uncopied one would read a
    /// stale act_q8: safe only because use_tc is off on ROCm, where this
    /// cache lives. A ROCm path like it must convert for the Q8 path itself.
    fn cachedF16(self: *ForwardGemma, cmd: *command.CudaCommand, cache: *std.AutoHashMap(usize, CudaBuffer), key: usize, fill: bool) ?*shim.CudaBuf {
        if (cache.get(key)) |b| return b.handle;
        if (!fill) return null;
        const gi = self.q8_f16_planned.get(key) orelse return null;
        const group = &self.q8_f16_groups[gi];
        cache.ensureUnusedCapacity(group.weights.len) catch return self.unplanGroup(gi);
        var made: [group_weights_max]CudaBuffer = undefined;
        var n: usize = 0;
        for (group.weights) |maybe| if (maybe) |t| {
            made[n] = buffer.createBuffer(self.ctx, t.info.numElements() * @sizeOf(u16)) catch {
                for (made[0..n]) |*b| buffer.freeBuffer(b);
                return self.unplanGroup(gi);
            };
            n += 1;
        };
        n = 0;
        for (group.weights) |maybe| if (maybe) |t| {
            const M: u32 = @intCast(t.info.dims[1]);
            const K: u32 = @intCast(t.info.dims[0]);
            const dq = DequantQ8_0Push{ .M = M, .K = K };
            cmd.dispatch(&self.pipes.dequant_q8_0_to_f16, .{ ceilDiv(M * K, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &t.gpu_buffer, &made[n] }, &dq, @sizeOf(DequantQ8_0Push), 0);
            cache.putAssumeCapacity(@intFromPtr(t.gpu_buffer.handle), made[n]);
            self.q8_f16_cache_bytes += made[n].size;
            n += 1;
        };
        return cache.get(key).?.handle;
    }

    fn unplanGroup(self: *ForwardGemma, gi: u32) ?*shim.CudaBuf {
        for (self.q8_f16_groups[gi].weights) |maybe| if (maybe) |t| {
            _ = self.q8_f16_planned.remove(@intFromPtr(t.gpu_buffer.handle));
        };
        log.warn("Gemma prefill: a planned group of F16 weight copies could not be allocated; it keeps Q8_0", .{});
        return null;
    }

    fn freeBatch(self: *ForwardGemma) void {
        if (self.batch) |*bb| {
            freeBatchBuffers(bb);
            self.batch = null;
        }
    }

    // ---- Effort 28 increment 1: slot-based KV (batched / continuous decode) --

    /// Allocate slot-based KV for `n_slots` concurrent sequences of up to
    /// `slot_ctx` positions each. A single slot reuses the existing cache through
    /// lightweight views; multiple slots retain independent allocations.
    /// Idempotent, including cleanup after a partial allocation failure.
    pub fn allocSlotKv(self: *ForwardGemma, n_slots: u32, slot_ctx: u32) !void {
        if (n_slots == 0 or slot_ctx == 0) return error.InvalidSlotCapacity;
        self.freeSlotKv();
        errdefer self.freeSlotKv();
        const ctx = self.ctx;
        inline for (.{ &self.kv_k_slots, &self.kv_v_slots }) |field| {
            field.* = try self.allocator.alloc(CudaBuffer, self.d.n_layers);
            @memset(field.*.?, std.mem.zeroes(CudaBuffer));
        }
        const kk = self.kv_k_slots.?;
        const vv = self.kv_v_slots.?;
        const reuse_single = n_slots == 1 and slot_ctx <= self.max_ctx;
        for (0..self.d.n_layers) |li| {
            const bytes = @as(usize, n_slots) * self.kvRows(@intCast(li), slot_ctx) * self.kvRowBytes(@intCast(li));
            kk[li] = if (reuse_single) try buffer.aliasBuffer(&self.kv_k[li], 0, bytes) else try buffer.createBuffer(ctx, bytes);
            vv[li] = if (reuse_single) try buffer.aliasBuffer(&self.kv_v[li], 0, bytes) else try buffer.createBuffer(ctx, bytes);
        }
        if (is_rocm and self.d.is_muse and self.use_muse_attn_blas) {
            inline for (.{ &self.kv_k_f16_slots, &self.kv_v_f16_slots }) |field| {
                field.* = try self.allocator.alloc(CudaBuffer, self.d.n_layers);
                @memset(field.*.?, std.mem.zeroes(CudaBuffer));
            }
            const kk16 = self.kv_k_f16_slots.?;
            const vv16 = self.kv_v_f16_slots.?;
            for (0..self.d.n_layers) |li| {
                const bytes = @as(usize, n_slots) * self.kvRows(@intCast(li), slot_ctx) * self.geom[li].kv_dim * @sizeOf(u16);
                kk16[li] = try buffer.createBuffer(ctx, bytes);
                vv16[li] = try buffer.createBuffer(ctx, bytes);
            }
        }
        try self.ensureKvStage(n_slots);
        try self.ensureSplitPart(splitRows(self.splitFrom(), slot_ctx, n_slots));
        // One slot views the cache planned at init, mirror included; more
        // slots' copies are counted by the estimate.
        try self.applyPrefillPlan(try prefillPlan(self.model, slot_ctx, n_slots, self.global_kv, self.d.is_muse, if (n_slots == 1) self.mirror_plan_bytes else 0, self.q8_f16_groups));
        self.n_slots = n_slots;
        self.slot_ctx = slot_ctx;
        // Persistent per-step decode scratch (see field comment): sized to the
        // max batch (n_slots) so every decodeBatch step just re-uploads into it.
        self.pos_scratch = try buffer.createBuffer(ctx, @as(usize, n_slots) * @sizeOf(u32));
        self.slots_scratch = try buffer.createBuffer(ctx, @as(usize, n_slots) * @sizeOf(u32));
        // Suspect-#2 tail scratch (see field comment): one argmax slot per row +
        // persistent pinned host staging, all sized to the max batch. Pinned host
        // memory lets the serving step enqueue its H2D/D2H copies on the compute
        // stream and drain the complete token step exactly once.
        self.argmax_scratch = try buffer.createBuffer(ctx, @as(usize, n_slots) * @sizeOf(u32));
        self.embed_host = try buffer.allocHost(f32, @as(usize, n_slots) * self.d.n_embd);
        self.pos_host = try buffer.allocHost(u32, n_slots);
        self.slots_host = try buffer.allocHost(u32, n_slots);
        self.argmax_host = try buffer.allocHost(u32, n_slots);
    }

    pub fn freeSlotKv(self: *ForwardGemma) void {
        // Captured graphs hold addresses into the slot KV and staging buffers.
        for (&self.batch_graph) |*graph| if (graph.*) |handle| {
            shim.cuda_graph_free(handle);
            graph.* = null;
        };
        self.prompt_checkpoint.deinit(self.allocator);
        if (self.kv_k_slots) |ks| {
            for (ks) |*b| buffer.freeBuffer(b);
            self.allocator.free(ks);
            self.kv_k_slots = null;
        }
        if (self.kv_v_slots) |vs| {
            for (vs) |*b| buffer.freeBuffer(b);
            self.allocator.free(vs);
            self.kv_v_slots = null;
        }
        if (self.kv_k_f16_slots) |ks| {
            for (ks) |*b| buffer.freeBuffer(b);
            self.allocator.free(ks);
            self.kv_k_f16_slots = null;
        }
        if (self.kv_v_f16_slots) |vs| {
            for (vs) |*b| buffer.freeBuffer(b);
            self.allocator.free(vs);
            self.kv_v_f16_slots = null;
        }
        if (self.pos_scratch) |*b| {
            buffer.freeBuffer(b);
            self.pos_scratch = null;
        }
        if (self.slots_scratch) |*b| {
            buffer.freeBuffer(b);
            self.slots_scratch = null;
        }
        if (self.argmax_scratch) |*b| {
            buffer.freeBuffer(b);
            self.argmax_scratch = null;
        }
        if (self.embed_host) |h| {
            buffer.freeHost(h);
            self.embed_host = null;
        }
        if (self.pos_host) |h| {
            buffer.freeHost(h);
            self.pos_host = null;
        }
        if (self.slots_host) |h| {
            buffer.freeHost(h);
            self.slots_host = null;
        }
        if (self.argmax_host) |h| {
            buffer.freeHost(h);
            self.argmax_host = null;
        }
        self.n_slots = 0;
        self.slot_ctx = 0;
    }

    /// Byte offset of sequence-slot `slot`'s K/V for position `pos` in layer `L`'s
    /// slot KV buffer: (slot*rows + row(pos))*kv_dim(L)*sizeof(f32), where a slot
    /// holds `kvRows` rows and a ring layer keeps position pos in row pos % ring.
    /// This is the exact indexing the per-sequence kv-write + slot attention
    /// kernels use.
    pub fn slotKvOffsetBytes(self: *const ForwardGemma, L: u32, slot: u32, pos: u32) usize {
        return (@as(usize, slot) * self.kvRows(L, self.slot_ctx) + self.kvRow(L, pos)) * self.kvRowBytes(L);
    }

    /// Sub-step 1a plumbing smoke: prove the slot-KV offset arithmetic round-trips
    /// and that distinct (slot,pos) pairs map to NON-overlapping device regions.
    /// Writes a sentinel into (slot 0, pos 0) and a distinct pattern into the LAST
    /// (slot, pos) of layer 0's K cache, reads both back, and checks neither write
    /// clobbered the other. Returns true on success. Requires allocSlotKv first.
    pub fn slotKvSmoke(self: *ForwardGemma) !bool {
        const ks = self.kv_k_slots orelse return error.SlotKvNotAllocated;
        if (self.n_slots == 0 or self.slot_ctx == 0) return error.SlotKvNotAllocated;
        const ctx = self.ctx;
        const kv_dim = self.geom[0].kv_dim;
        const f4 = @sizeOf(f32);
        const pat = try self.allocator.alloc(f32, kv_dim);
        defer self.allocator.free(pat);
        const sentinel = try self.allocator.alloc(f32, kv_dim);
        defer self.allocator.free(sentinel);
        const rd = try self.allocator.alloc(f32, kv_dim);
        defer self.allocator.free(rd);
        for (pat, 0..) |*v, i| v.* = 1234.5 + @as(f32, @floatFromInt(i));
        @memset(sentinel, -1.0);

        const off_pat = self.slotKvOffsetBytes(0, self.n_slots - 1, self.slot_ctx - 1);
        const off_sent = self.slotKvOffsetBytes(0, 0, 0);
        var v_pat = try buffer.aliasBuffer(&ks[0], off_pat, kv_dim * f4);
        defer buffer.freeBuffer(&v_pat);
        var v_sent = try buffer.aliasBuffer(&ks[0], off_sent, kv_dim * f4);
        defer buffer.freeBuffer(&v_sent);

        buffer.upload(ctx, &v_sent, std.mem.sliceAsBytes(sentinel)); // (0,0)
        buffer.upload(ctx, &v_pat, std.mem.sliceAsBytes(pat)); // far away
        buffer.download(ctx, &v_pat, std.mem.sliceAsBytes(rd));
        for (pat, rd) |x, y| if (x != y) return false;
        buffer.download(ctx, &v_sent, std.mem.sliceAsBytes(rd));
        for (sentinel, rd) |x, y| if (x != y) return false;
        return true;
    }

    // ---- per-block builders -------------------------------------------------

    fn attentionLayer(self: *ForwardGemma, L: u32, pos: u32) !void {
        const d = self.d;
        const ctx = self.ctx;
        const g = self.geom[L];
        const wan = self.layer(L, "attn_norm.weight");
        const wq = self.layer(L, "attn_q.weight");
        const wk = self.layer(L, "attn_k.weight");
        // gemma4 "alternative attention": full-attention layers omit attn_v and
        // reuse the raw K projection (pre-norm, pre-rope) as V.
        const wv_opt = self.model.getLayer(L, "attn_v.weight");
        const wqn = self.layer(L, "attn_q_norm.weight");
        const wkn = self.layer(L, "attn_k_norm.weight");
        const wagt = self.model.getLayer(L, "attn_gate.weight");
        if (d.is_muse and (wv_opt == null or wagt == null)) return error.MissingTensor;
        const wo = self.layer(L, "attn_output.weight");
        const wpan = self.layer(L, "post_attention_norm.weight");

        // Dense gemma folds each block's INPUT norm into the PRECEDING block's
        // output norm+residual (see rms_norm_residual_norm). When folding, the
        // pre-attn norm (norm_buf) is produced by the previous layer's fused
        // post-ffn kernel — only layer 0 needs the standalone pre-attn norm.
        const fold = d.n_experts == 0 and !d.is_muse;

        var cmd = try command.beginCommand(ctx);
        // pre-attention norm (gemma rms, +1 baked in)
        const rms = RmsPush{ .N = d.n_embd, .eps = d.rms_eps };
        const post_rms = RmsPush{ .N = d.n_embd, .eps = d.post_rms_eps };
        const q8_q4 = is_rocm and d.is_muse and self.batch != null and
            self.use_decode_q8_q4 and wq.info.type_ == .q4_k and
            wk.info.type_ == .q4_k and wagt.?.info.type_ == .q4_k and
            (d.n_embd & 255) == 0;
        const q8_qk = is_rocm and !d.is_muse and self.batch != null and
            self.use_decode_q8_q4 and wq.info.type_ == .q4_k and
            wk.info.type_ == .q4_k and (d.n_embd & 255) == 0;
        const q8_qk_q8 = is_rocm and !d.is_muse and self.batch != null and
            self.use_decode_q8_q8 and wq.info.type_ == .q8_0 and
            wk.info.type_ == .q8_0 and (d.n_embd & 255) == 0;
        const fused_q8_qkv = is_rocm and !d.is_muse and envFlag("ZINC_ROCM_Q8_FUSED", d.n_experts > 0) and
            wq.info.type_ == .q8_0 and wk.info.type_ == .q8_0 and
            (wv_opt == null or wv_opt.?.info.type_ == .q8_0);
        const q8_v_q4 = is_rocm and self.batch != null and wv_opt != null and
            self.use_decode_q8_q4 and wv_opt.?.info.type_ == .q4_k and
            (d.n_embd & 255) == 0;
        const q8_v_q6 = is_rocm and self.batch != null and wv_opt != null and
            self.use_decode_q8_q6_proj and wv_opt.?.info.type_ == .q6_k and
            (d.n_embd & 255) == 0;
        const q8_v_q8 = is_rocm and self.batch != null and wv_opt != null and
            self.use_decode_q8_q8 and wv_opt.?.info.type_ == .q8_0 and
            (d.n_embd & 255) == 0;
        const q8_v = q8_v_q4 or q8_v_q6 or q8_v_q8;
        const q8_front = q8_q4 or q8_qk or q8_qk_q8 or q8_v;
        if (!fold or L == 0) {
            if (q8_front and self.use_rocm_rms_q8) {
                const rms_q8 = RmsQ8Push{ .N = d.n_embd, .eps = d.rms_eps, .T = 1 };
                cmd.dispatch(&self.pipes.rms_norm_quant_q8, .{ 1, 1, 1 }, .{ 1024, 1, 1 }, &.{ &self.hidden, &wan.gpu_buffer, &self.norm_buf, &self.batch.?.act_q8 }, &rms_q8, @sizeOf(RmsQ8Push), 0);
            } else {
                cmd.dispatch(&self.pipes.rms_norm, .{ 1, 1, 1 }, .{ gemmaNormBlock(), 1, 1 }, &.{ &self.hidden, &wan.gpu_buffer, &self.norm_buf }, &rms, @sizeOf(RmsPush), 0);
                if (q8_front) {
                    const qp = QuantActPush{ .K = d.n_embd, .T = 1 };
                    cmd.dispatch(&self.pipes.quantize_act_q8, .{ ceilDiv(d.n_embd, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &self.norm_buf, &self.batch.?.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
                }
            }
        } else if (q8_front) {
            // Dense Gemma folds this norm into the preceding block, so only the
            // packed activation remains to be produced at layers after layer 0.
            const qp = QuantActPush{ .K = d.n_embd, .T = 1 };
            cmd.dispatch(&self.pipes.quantize_act_q8, .{ ceilDiv(d.n_embd, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &self.norm_buf, &self.batch.?.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
        }
        // Q, K projections; V from Wv if present, else the raw K projection. Q & K
        // share the pre-attention norm input — when both are Q4_K, fuse the two
        // matvecs into one launch (q_buf gets the Q rows, k_buf the K rows).
        if (q8_q4) {
            const wg = wagt.?;
            if (self.use_decode_q8_q4_pair) {
                const pair = Dmmv2Push{ .M0 = g.q_dim, .M1 = g.q_dim, .K = d.n_embd, .pair_reduce = 1 };
                cmd.dispatch(&self.pipes.dmmv_q4k_pair_q8, .{ g.q_dim, 1, 1 }, .{ 64, 1, 1 }, &.{ &wq.gpu_buffer, &wg.gpu_buffer, &self.batch.?.act_q8, &self.q_buf, &self.gate_buf }, &pair, @sizeOf(Dmmv2Push), 0);
            } else {
                const proj = DmmvPush{ .M = g.q_dim, .K = d.n_embd };
                cmd.dispatch(&self.pipes.dmmv_q4k_q8_fast, .{ g.q_dim, 1, 1 }, .{ 64, 1, 1 }, &.{ &wq.gpu_buffer, &self.batch.?.act_q8, &self.q_buf }, &proj, @sizeOf(DmmvPush), 0);
                cmd.dispatch(&self.pipes.dmmv_q4k_q8_fast, .{ g.q_dim, 1, 1 }, .{ 64, 1, 1 }, &.{ &wg.gpu_buffer, &self.batch.?.act_q8, &self.gate_buf }, &proj, @sizeOf(DmmvPush), 0);
            }
            const kproj = DmmvPush{ .M = g.kv_dim, .K = d.n_embd };
            cmd.dispatch(&self.pipes.dmmv_q4k_q8_fast, .{ g.kv_dim, 1, 1 }, .{ 64, 1, 1 }, &.{ &wk.gpu_buffer, &self.batch.?.act_q8, &self.k_buf }, &kproj, @sizeOf(DmmvPush), 0);
        } else if (q8_qk) {
            const pair = Dmmv2Push{ .M0 = g.q_dim, .M1 = g.kv_dim, .K = d.n_embd, .pair_reduce = 1 };
            cmd.dispatch(&self.pipes.dmmv_q4k_pair_q8, .{ g.q_dim, 1, 1 }, .{ 64, 1, 1 }, &.{ &wq.gpu_buffer, &wk.gpu_buffer, &self.batch.?.act_q8, &self.q_buf, &self.k_buf }, &pair, @sizeOf(Dmmv2Push), 0);
        } else if (q8_qk_q8) {
            const qproj = DmmvPush{ .M = g.q_dim, .K = d.n_embd };
            const kproj = DmmvPush{ .M = g.kv_dim, .K = d.n_embd };
            cmd.dispatch(&self.pipes.dmmv_q8_0_q8_fast, .{ g.q_dim, 1, 1 }, .{ 64, 1, 1 }, &.{ &wq.gpu_buffer, &self.batch.?.act_q8, &self.q_buf }, &qproj, @sizeOf(DmmvPush), 0);
            cmd.dispatch(&self.pipes.dmmv_q8_0_q8_fast, .{ g.kv_dim, 1, 1 }, .{ 64, 1, 1 }, &.{ &wk.gpu_buffer, &self.batch.?.act_q8, &self.k_buf }, &kproj, @sizeOf(DmmvPush), 0);
        } else if (fused_q8_qkv) {
            const wv = wv_opt orelse wq;
            const m2: u32 = if (wv_opt != null) g.kv_dim else 0;
            const multi = Dmmv3Push{ .M0 = g.q_dim, .M1 = g.kv_dim, .M2 = m2, .K = d.n_embd };
            cmd.dispatch(&self.pipes.dmmv_q8_0_fast_multi, .{ g.q_dim + g.kv_dim + m2, 1, 1 }, .{ 64, 1, 1 }, &.{ &wq.gpu_buffer, &wk.gpu_buffer, &wv.gpu_buffer, &self.norm_buf, &self.q_buf, &self.k_buf, &self.v_buf }, &multi, @sizeOf(Dmmv3Push), 0);
        } else if (dmmvIdx(wq.info.type_) == 0 and dmmvIdx(wk.info.type_) == 0) {
            self.dmmvDualQ4k(&cmd, wq, wk, &self.norm_buf, &self.q_buf, &self.k_buf, g.q_dim, g.kv_dim, d.n_embd);
        } else {
            self.dmmvDispatch(&cmd, wq, &self.norm_buf, &self.q_buf, g.q_dim, d.n_embd, 0, 0);
            self.dmmvDispatch(&cmd, wk, &self.norm_buf, &self.k_buf, g.kv_dim, d.n_embd, 0, 0);
        }
        const v_src: *const CudaBuffer = if (wv_opt) |wv| blk: {
            if (fused_q8_qkv) {
                break :blk &self.v_buf;
            } else if (q8_v_q4) {
                const vproj = DmmvPush{ .M = g.kv_dim, .K = d.n_embd };
                cmd.dispatch(&self.pipes.dmmv_q4k_q8_fast, .{ g.kv_dim, 1, 1 }, .{ 64, 1, 1 }, &.{ &wv.gpu_buffer, &self.batch.?.act_q8, &self.v_buf }, &vproj, @sizeOf(DmmvPush), 0);
            } else if (q8_v_q6) {
                const vproj = DmmvPush{ .M = g.kv_dim, .K = d.n_embd };
                cmd.dispatch(&self.pipes.dmmv_q6k_q8_fast, .{ g.kv_dim, 1, 1 }, .{ 64, 1, 1 }, &.{ &wv.gpu_buffer, &self.batch.?.act_q8, &self.v_buf }, &vproj, @sizeOf(DmmvPush), 0);
            } else if (q8_v_q8) {
                const vproj = DmmvPush{ .M = g.kv_dim, .K = d.n_embd };
                cmd.dispatch(&self.pipes.dmmv_q8_0_q8_fast, .{ g.kv_dim, 1, 1 }, .{ 64, 1, 1 }, &.{ &wv.gpu_buffer, &self.batch.?.act_q8, &self.v_buf }, &vproj, @sizeOf(DmmvPush), 0);
            } else {
                self.dmmvDispatch(&cmd, wv, &self.norm_buf, &self.v_buf, g.kv_dim, d.n_embd, 0, 0);
            }
            break :blk &self.v_buf;
        } else &self.k_buf;
        if (!q8_q4) if (wagt) |wg| {
            self.dmmvDispatch(&cmd, wg, &self.norm_buf, &self.gate_buf, g.q_dim, d.n_embd, 0, 0);
        };
        // Per-head V/Q/K norm FUSED into ONE launch (was 3): V plain-normalize +
        // KV-write (rms_norm_kvwrite), Q norm+rope, K norm+rope (rms_norm_rope ×2).
        // Grid = n_head + 2*n_kv_head blocks: Q heads first (norm+rope → q_buf,
        // offset 0), then K heads (norm+rope → kv_k at pos*kv_dim), then V heads
        // (plain norm → kv_v at pos*kv_dim). Bit-identical per-branch arithmetic;
        // no cross-block hazard (K→kv_k, V→kv_v, Q in-place; nobody reads another
        // block's destination), so v_src aliasing k_buf on full-attention layers is
        // safe (k_buf is read-only here — K writes straight to its cache).
        // The QKV kernels take this element offset as a 32-bit push constant.
        const ring = self.ringOf(L);
        const kv_off = std.math.mul(u32, self.kvRow(L, pos), g.kv_dim) catch return error.ContextLengthExceeded;
        const kv_off2: u32 = if (ring != 0 and self.swa_mirror) kv_off + ring * g.kv_dim else no_kv_row;
        const inv_freq = if (g.is_swa) &self.inv_freq_swa else &self.inv_freq_full;
        const nr_sh = g.head_dim * @sizeOf(f32);
        // A Q8 layer's writer leaves the F32 row in staging; it is quantized
        // into the cache below.
        const q8_kv = self.layerQ8(L);
        const k_cache: *const CudaBuffer = if (q8_kv) &self.kv_stage_k.? else &self.kv_k[L];
        const v_cache: *const CudaBuffer = if (q8_kv) &self.kv_stage_v.? else &self.kv_v[L];
        const write_off: u32 = if (q8_kv) 0 else kv_off;
        if (d.is_muse) {
            const qkv = MuseQkvPush{ .head_dim = g.head_dim, .eps = d.rms_eps, .rope_dim = g.rope_dim, .position = pos, .n_head = d.n_head, .n_kv_head = g.n_kv_head, .kv_offset = write_off, .use_rope = @intFromBool(g.is_swa), .kv_offset2 = kv_off2 };
            cmd.dispatch(&self.pipes.muse_norm_qkv, .{ d.n_head + 2 * g.n_kv_head, 1, 1 }, .{ 256, 1, 1 }, &.{ &self.q_buf, &self.k_buf, v_src, &wqn.gpu_buffer, &wkn.gpu_buffer, inv_freq, &self.q_buf, k_cache, v_cache }, &qkv, @sizeOf(MuseQkvPush), nr_sh);
        } else {
            const qkv = RmsRopeQkvPush{ .head_dim = g.head_dim, .eps = d.rms_eps, .rope_dim = g.rope_dim, .position = pos, .n_head = d.n_head, .n_kv_head = g.n_kv_head, .kv_offset = write_off, .kv_offset2 = kv_off2 };
            cmd.dispatch(&self.pipes.rms_norm_rope_qkv, .{ d.n_head + 2 * g.n_kv_head, 1, 1 }, .{ 256, 1, 1 }, &.{ &self.q_buf, &self.k_buf, v_src, &wqn.gpu_buffer, &wkn.gpu_buffer, inv_freq, &self.q_buf, k_cache, v_cache }, &qkv, @sizeOf(RmsRopeQkvPush), nr_sh);
        }
        if (q8_kv) {
            const store = KvWritePush{ .kv_dim = g.kv_dim, .dst_offset = kv_off };
            cmd.dispatch(&self.pipes.kv_write_q8, .{ ceilDiv(g.kv_dim, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ k_cache, &self.kv_k[L], v_cache, &self.kv_v[L] }, &store, @sizeOf(KvWritePush), 0);
        }
        // attention (scale=1.0, sliding window on SWA layers) → attn_out_buf
        const seq_len = pos + 1;
        const window: u32 = if (g.is_swa) d.sliding_window else 0;
        const attn = GemmaAttnPush{
            .head_dim = g.head_dim,
            .n_heads = d.n_head,
            .n_kv_heads = g.n_kv_head,
            .seq_len = seq_len,
            .scale_bits = if (d.attn_scale != 0) @bitCast(d.attn_scale) else 0,
            .window = window,
            .ring = ring,
        };
        const span = self.attnSpan(L, seq_len);
        const use_split = self.useSplit(L, seq_len);
        const use_blas_attn = !use_split and is_rocm and d.n_experts > 0 and self.batch != null and
            !self.capturing and self.kvWindowContiguous(L) and envFlag("ZINC_ROCM_GEMMA_ATTN_BLAS", is_rocm);
        const gqa2 = is_rocm and d.n_head == 2 * g.n_kv_head and
            envFlag("ZINC_ROCM_GEMMA_GQA2", is_rocm);
        if (use_split) {
            try self.splitAttention(&cmd, L, 1, seq_len, &self.q_buf, &self.kv_k[L], &self.kv_v[L], .{ .row = &self.attn_out_buf }, null, 0);
        } else if (use_blas_attn) {
            // Express GQA attention as two strided fp32 GEMMs. The KV cache and
            // decode Q already use fp32, so unlike the Muse fp16 BLAS path this
            // needs no per-token cache conversion. Each BLAS batch owns one KV
            // head and all of its query heads; the softmax kernel normalizes the
            // fp32 score rows in place for the second GEMM.
            const b = if (self.batch) |*batch| batch else unreachable;
            const active_seq_len = if (window != 0) @min(seq_len, window) else seq_len;
            const seq_start = seq_len - active_seq_len;
            const heads_per_kv = d.n_head / g.n_kv_head;
            const score_stride = self.max_ctx;
            // A mirrored ring holds the window as one run of rows from its start's row.
            const kv_elem = @as(usize, self.kvRow(L, seq_start)) * g.kv_dim;
            shim.cuda_cublas_sgemm_strided_batched(
                self.ctx,
                1,
                0,
                active_seq_len,
                heads_per_kv,
                g.head_dim,
                self.kv_k[L].handle,
                kv_elem * @sizeOf(f32),
                g.kv_dim,
                g.head_dim,
                self.q_buf.handle,
                0,
                g.head_dim,
                heads_per_kv * g.head_dim,
                b.attn_scores.handle,
                0,
                score_stride,
                heads_per_kv * score_stride,
                g.n_kv_head,
                0.0,
            );
            const score_scale: f32 = if (d.attn_scale != 0) d.attn_scale else 1.0 / std.math.sqrt(@as(f32, @floatFromInt(g.head_dim)));
            const softmax = MuseAttnSoftmaxPush{ .seq_len = active_seq_len, .stride = score_stride, .n_heads = d.n_head, .scale_bits = @bitCast(score_scale) };
            cmd.dispatch(&self.pipes.gemma_attention_softmax_f32_inplace, .{ d.n_head, 1, 1 }, .{ 256, 1, 1 }, &.{&b.attn_scores}, &softmax, @sizeOf(MuseAttnSoftmaxPush), 0);
            shim.cuda_cublas_sgemm_strided_batched(
                self.ctx,
                0,
                0,
                g.head_dim,
                heads_per_kv,
                active_seq_len,
                self.kv_v[L].handle,
                kv_elem * @sizeOf(f32),
                g.kv_dim,
                g.head_dim,
                b.attn_scores.handle,
                0,
                score_stride,
                heads_per_kv * score_stride,
                self.attn_out_buf.handle,
                0,
                g.head_dim,
                heads_per_kv * g.head_dim,
                g.n_kv_head,
                0.0,
            );
        } else if (gqa2) {
            cmd.dispatch(&self.pipes.gemma_attention_gqa2, .{ g.n_kv_head, 1, 1 }, .{ 256, 1, 1 }, &.{ &self.q_buf, &self.kv_k[L], &self.kv_v[L], &self.attn_out_buf }, &attn, @sizeOf(GemmaAttnPush), 2 * span * 4);
        } else {
            const attn_pipe = if (self.use_attn_v2 and g.head_dim <= 256)
                &self.pipes.gemma_attention_decode_v2
            else
                &self.pipes.gemma_attention;
            cmd.dispatch(attn_pipe, .{ d.n_head, 1, 1 }, .{ 256, 1, 1 }, &.{ &self.q_buf, &self.kv_k[L], &self.kv_v[L], &self.attn_out_buf }, &attn, @sizeOf(GemmaAttnPush), span * 4);
        }
        const q8_o_q4 = is_rocm and self.batch != null and
            self.use_decode_q8_q4 and wo.info.type_ == .q4_k and
            (g.q_dim & 255) == 0;
        const q8_o_q8 = is_rocm and self.batch != null and
            self.use_decode_q8_q8 and wo.info.type_ == .q8_0 and
            (g.q_dim & 255) == 0;
        const q8_o = q8_o_q4 or q8_o_q8;
        if (d.is_muse) {
            if (q8_o) {
                const qp = QuantActPush{ .K = g.q_dim, .T = 1 };
                cmd.dispatch(&self.pipes.sigmoid_mul_quant_q8, .{ ceilDiv(g.q_dim, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &self.attn_out_buf, &self.gate_buf, &self.batch.?.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
            } else {
                const sm = SigmoidMulPush{ .N = g.q_dim };
                cmd.dispatch(&self.pipes.sigmoid_mul, .{ ceilDiv(g.q_dim, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &self.attn_out_buf, &self.gate_buf, &self.attn_out_buf }, &sm, @sizeOf(SigmoidMulPush), 0);
            }
        } else if (q8_o) {
            const qp = QuantActPush{ .K = g.q_dim, .T = 1 };
            cmd.dispatch(&self.pipes.quantize_act_q8, .{ ceilDiv(g.q_dim, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &self.attn_out_buf, &self.batch.?.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
        }
        // O projection → o_buf (NOT accumulated; post-norm happens first)
        if (q8_o) {
            const oproj = DmmvPush{ .M = d.n_embd, .K = g.q_dim };
            if (q8_o_q4) {
                cmd.dispatch(&self.pipes.dmmv_q4k_q8_fast, .{ d.n_embd, 1, 1 }, .{ 64, 1, 1 }, &.{ &wo.gpu_buffer, &self.batch.?.act_q8, &self.o_buf }, &oproj, @sizeOf(DmmvPush), 0);
            } else {
                cmd.dispatch(&self.pipes.dmmv_q8_0_q8_fast, .{ d.n_embd, 1, 1 }, .{ 64, 1, 1 }, &.{ &wo.gpu_buffer, &self.batch.?.act_q8, &self.o_buf }, &oproj, @sizeOf(DmmvPush), 0);
            }
        } else {
            self.dmmvDispatch(&cmd, wo, &self.attn_out_buf, &self.o_buf, d.n_embd, g.q_dim, 0, 0);
        }
        // post-attention norm (gemma rms) on the attention output, fused with the
        // residual add into `hidden` (scale 1.0) — one launch, no o_buf round-trip.
        // When folding, the SAME launch also produces the pre-ffn norm
        // (ffn_norm_buf), so ffnBlock skips its standalone pre-ffn norm.
        if (fold) {
            const wfn = self.layer(L, "ffn_norm.weight");
            cmd.dispatch(&self.pipes.rms_norm_residual_norm, .{ 1, 1, 1 }, .{ gemmaNormBlock(), 1, 1 }, &.{ &self.o_buf, &wpan.gpu_buffer, &self.hidden, &wfn.gpu_buffer, &self.ffn_norm_buf }, &rms, @sizeOf(RmsPush), 0);
        } else if (self.fuse_attn_moe_norm) {
            // MoE layer: fold the 3 MoE pre-norms (rms_norm_triple off the just-
            // updated hidden) into THIS post-attn norm+residual launch → moeFfnBlock
            // skips its standalone rms_norm_triple. Byte-identical; one fewer launch.
            const wfn = self.layer(L, "ffn_norm.weight");
            const wpre2 = self.layer(L, "pre_ffw_norm_2.weight");
            cmd.dispatch(&self.pipes.rms_norm_residual_triple, .{ 1, 1, 1 }, .{ gemmaNormBlock(), 1, 1 }, &.{ &self.o_buf, &wpan.gpu_buffer, &self.hidden, &wfn.gpu_buffer, &wpre2.gpu_buffer, &self.ffn_norm_buf, &self.norm_buf, &self.moe_norm_buf }, &rms, @sizeOf(RmsPush), 0);
        } else {
            cmd.dispatch(&self.pipes.rms_norm_residual, .{ 1, 1, 1 }, .{ gemmaNormBlock(), 1, 1 }, &.{ &self.o_buf, &wpan.gpu_buffer, &self.hidden }, &post_rms, @sizeOf(RmsPush), 0);
        }
        self.submit(cmd);
    }

    fn ffnBlock(self: *ForwardGemma, L: u32) !void {
        const d = self.d;
        const ctx = self.ctx;
        const wfn = self.layer(L, "ffn_norm.weight");
        const wgate = self.layer(L, "ffn_gate.weight");
        const wup = self.layer(L, "ffn_up.weight");
        const wdown = self.layer(L, "ffn_down.weight");
        const wpfn = self.layer(L, "post_ffw_norm.weight");
        // gemma's per-layer output scale (optional). On the dense path it is the
        // LAST write to `hidden` in the layer, so fold it into the post-ffn
        // norm+residual instead of a standalone scalar_mul command (layerOutScale
        // self-skips dense layers). Absent → plain rms_norm_residual.
        const wlos = self.model.getLayer(L, "layer_output_scale.weight");

        // Dense gemma folds each block's INPUT norm into the PRECEDING block's
        // output norm+residual: the pre-ffn norm (ffn_norm_buf) was produced by
        // this layer's fused post-attn kernel, and this block's post-ffn kernel
        // produces the NEXT layer's pre-attn norm (norm_buf).
        const fold = d.n_experts == 0 and !d.is_muse;

        var cmd = try command.beginCommand(ctx);
        const rms = RmsPush{ .N = d.n_embd, .eps = d.rms_eps };
        const post_rms = RmsPush{ .N = d.n_embd, .eps = d.post_rms_eps };
        const q8_gate_up = is_rocm and self.batch != null and
            self.use_decode_q8_ffn and wgate.info.type_ == .q4_k and
            wup.info.type_ == .q4_k and (d.n_embd & 255) == 0;
        const q8_down_q4 = is_rocm and self.batch != null and
            self.use_decode_q8_q4 and wdown.info.type_ == .q4_k and
            (d.n_ff & 255) == 0;
        const q8_down_q6 = is_rocm and self.batch != null and
            self.use_decode_q8_q6 and wdown.info.type_ == .q6_k and
            (d.n_ff & 255) == 0;
        const q8_down = q8_down_q4 or q8_down_q6;
        // pre-ffn norm (skipped when folded — ffn_norm_buf already filled)
        if (!fold) {
            if (q8_gate_up and self.use_rocm_rms_q8) {
                const rms_q8 = RmsQ8Push{ .N = d.n_embd, .eps = d.rms_eps, .T = 1 };
                cmd.dispatch(&self.pipes.rms_norm_quant_q8, .{ 1, 1, 1 }, .{ 1024, 1, 1 }, &.{ &self.hidden, &wfn.gpu_buffer, &self.ffn_norm_buf, &self.batch.?.act_q8 }, &rms_q8, @sizeOf(RmsQ8Push), 0);
            } else {
                cmd.dispatch(&self.pipes.rms_norm, .{ 1, 1, 1 }, .{ gemmaNormBlock(), 1, 1 }, &.{ &self.hidden, &wfn.gpu_buffer, &self.ffn_norm_buf }, &rms, @sizeOf(RmsPush), 0);
            }
        }
        // GeGLU FFN: gelu(gate) * up → down. gate & up share the pre-ffn norm
        // input — when both are Q4_K, fuse the two matvecs into one launch.
        if (q8_gate_up) {
            if (!self.use_rocm_rms_q8 or fold) {
                const qp = QuantActPush{ .K = d.n_embd, .T = 1 };
                cmd.dispatch(&self.pipes.quantize_act_q8, .{ ceilDiv(d.n_embd, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &self.ffn_norm_buf, &self.batch.?.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
            }
            const gu = DmmvPush{ .M = d.n_ff, .K = d.n_embd, .acc_mode = @intFromBool(!d.is_muse) };
            const gu_block: u32 = if (host_io.getenv("ZINC_Q8_FFN_BLOCK128") != null) 128 else if (host_io.getenv("ZINC_Q8_FFN_BLOCK64") != null) 64 else 32;
            cmd.dispatch(&self.pipes.dmmv_q4k_gate_up_swiglu_q8, .{ d.n_ff, 1, 1 }, .{ gu_block, 1, 1 }, &.{ &wgate.gpu_buffer, &wup.gpu_buffer, &self.batch.?.act_q8, &self.geglu_buf }, &gu, @sizeOf(DmmvPush), 0);
        } else if (dmmvIdx(wgate.info.type_) == 0 and dmmvIdx(wup.info.type_) == 0) {
            self.dmmvDualQ4k(&cmd, wgate, wup, &self.ffn_norm_buf, &self.gate_buf, &self.up_buf, d.n_ff, d.n_ff, d.n_embd);
        } else {
            self.dmmvDispatch(&cmd, wgate, &self.ffn_norm_buf, &self.gate_buf, d.n_ff, d.n_embd, 0, 0);
            self.dmmvDispatch(&cmd, wup, &self.ffn_norm_buf, &self.up_buf, d.n_ff, d.n_embd, 0, 0);
        }
        if (!q8_gate_up) {
            const sg = SwigluPush{ .N = d.n_ff };
            const activation = if (d.is_muse) &self.pipes.swiglu else &self.pipes.geglu;
            cmd.dispatch(activation, .{ ceilDiv(d.n_ff, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &self.gate_buf, &self.up_buf, &self.geglu_buf }, &sg, @sizeOf(SwigluPush), 0);
        }
        if (q8_down) {
            const qp = QuantActPush{ .K = d.n_ff, .T = 1 };
            cmd.dispatch(&self.pipes.quantize_act_q8, .{ ceilDiv(d.n_ff, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &self.geglu_buf, &self.batch.?.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
            const down = DmmvPush{ .M = d.n_embd, .K = d.n_ff };
            if (q8_down_q4) {
                cmd.dispatch(&self.pipes.dmmv_q4k_q8_fast, .{ d.n_embd, 1, 1 }, .{ 64, 1, 1 }, &.{ &wdown.gpu_buffer, &self.batch.?.act_q8, &self.down_buf }, &down, @sizeOf(DmmvPush), 0);
            } else {
                const q6_block: u32 = if (host_io.getenv("ZINC_Q8_Q6_BLOCK128") != null) 128 else if (host_io.getenv("ZINC_Q8_Q6_BLOCK64") != null) 64 else 256;
                cmd.dispatch(&self.pipes.dmmv_q6k_q8_fast, .{ d.n_embd, 1, 1 }, .{ q6_block, 1, 1 }, &.{ &wdown.gpu_buffer, &self.batch.?.act_q8, &self.down_buf }, &down, @sizeOf(DmmvPush), 0);
            }
        } else {
            self.dmmvDispatch(&cmd, wdown, &self.geglu_buf, &self.down_buf, d.n_embd, d.n_ff, 0, 0);
        }
        // post-ffn norm (gemma rms) on the FFN output, fused with the residual add
        // into `hidden` (scale 1.0) — one launch, no down_buf round-trip. When the
        // per-layer output scale is present it is folded in here too (one launch).
        // When folding and not the last layer, the SAME launch also produces the
        // NEXT layer's pre-attn norm (norm_buf), so attentionLayer(L+1) skips it.
        const fold_next = fold and (L + 1 < d.n_layers);
        if (fold_next) {
            const wan_next = self.layer(L + 1, "attn_norm.weight");
            if (wlos) |ws| {
                cmd.dispatch(&self.pipes.rms_norm_residual_scale_norm, .{ 1, 1, 1 }, .{ gemmaNormBlock(), 1, 1 }, &.{ &self.down_buf, &wpfn.gpu_buffer, &self.hidden, &ws.gpu_buffer, &wan_next.gpu_buffer, &self.norm_buf }, &post_rms, @sizeOf(RmsPush), 0);
            } else {
                cmd.dispatch(&self.pipes.rms_norm_residual_norm, .{ 1, 1, 1 }, .{ gemmaNormBlock(), 1, 1 }, &.{ &self.down_buf, &wpfn.gpu_buffer, &self.hidden, &wan_next.gpu_buffer, &self.norm_buf }, &post_rms, @sizeOf(RmsPush), 0);
            }
        } else if (wlos) |ws| {
            cmd.dispatch(&self.pipes.rms_norm_residual_scale, .{ 1, 1, 1 }, .{ gemmaNormBlock(), 1, 1 }, &.{ &self.down_buf, &wpfn.gpu_buffer, &self.hidden, &ws.gpu_buffer }, &post_rms, @sizeOf(RmsPush), 0);
        } else {
            cmd.dispatch(&self.pipes.rms_norm_residual, .{ 1, 1, 1 }, .{ gemmaNormBlock(), 1, 1 }, &.{ &self.down_buf, &wpfn.gpu_buffer, &self.hidden }, &post_rms, @sizeOf(RmsPush), 0);
        }
        self.submit(cmd);
    }

    /// MoE FFN block (gemma4-26b-a4b). On entry `hidden` holds attn_out, the
    /// shared input to the dense shared expert, the routed experts, AND the
    /// router; it stays untouched until the final residual add. Mirrors the
    /// the reference implementation gemma4.cpp build graph:
    ///   shared = post_ffw_norm_1( geglu_ffn( ffn_norm(attn_out) ) )
    ///   logits = ffn_gate_inp · ( rms(attn_out)/sqrt(n_embd) * gate_inp_s )
    ///   moe    = post_ffw_norm_2( Σ_j w_j·downᵉ( geglu( gate_upᵉ( pre_ffw_norm_2(attn_out) ) ) ) )
    ///   cur    = post_ffw_norm( shared + moe );  hidden += cur
    /// The per-expert down scale (ffn_down_exps.scale) is folded into the router
    /// weights on the host before the weighted combine.
    fn moeFfnBlock(self: *ForwardGemma, L: u32) !void {
        const d = self.d;
        const ctx = self.ctx;
        const n_used = d.n_experts_used;
        const ef = d.n_ff; // routed-expert intermediate (704)
        const sf = d.shexp_ff; // shared-expert intermediate (2112)

        const wfn = self.layer(L, "ffn_norm.weight");
        const wgate = self.layer(L, "ffn_gate.weight");
        const wup = self.layer(L, "ffn_up.weight");
        const wdown = self.layer(L, "ffn_down.weight");
        const wpn1 = self.layer(L, "post_ffw_norm_1.weight");
        const wpre2 = self.layer(L, "pre_ffw_norm_2.weight");
        const wpn2 = self.layer(L, "post_ffw_norm_2.weight");
        const wpost = self.layer(L, "post_ffw_norm.weight");
        const wrouter = self.layer(L, "ffn_gate_inp.weight"); // [n_embd, n_experts] F32
        const wrscale = self.layer(L, "ffn_gate_inp.scale"); // [n_embd] F32
        const wgu = self.layer(L, "ffn_gate_up_exps.weight"); // [n_embd, 2*ef, n_experts]
        const wde = self.layer(L, "ffn_down_exps.weight"); // [ef, n_embd, n_experts]

        const rms = RmsPush{ .N = d.n_embd, .eps = d.rms_eps };

        // Batched path (fused gate_up Q4_K + down Q5_1): one launch over all experts,
        // ids read GPU-side, the down scale folded GPU-side in the weighted combine —
        // so the whole block runs async with NO host readback. Other expert quants
        // (e.g. a Q8_0 down layer) take the per-slot fallback, which reads ids back.
        const batched = dmmvIdx(wgu.info.type_) == 0 and dmmvIdx(wde.info.type_) == 5;

        // --- shared expert → shared_buf -------------------------------------
        {
            var cmd = try command.beginCommand(ctx);
            const shared_gu_q8 = is_rocm and self.batch != null and host_io.getenv("ZINC_ROCM_MOE_SHARED_Q8") != null and
                wgate.info.type_ == .q8_0 and wup.info.type_ == .q8_0 and (d.n_embd & 255) == 0;
            const shared_down_q8 = shared_gu_q8 and wdown.info.type_ == .q8_0 and (sf & 255) == 0;
            const shared_gu_fused = is_rocm and envFlag("ZINC_ROCM_Q8_FUSED", !d.is_muse and d.n_experts > 0) and
                wgate.info.type_ == .q8_0 and wup.info.type_ == .q8_0;
            // Fuse the THREE pre-norms off the (unchanged) hidden into one launch:
            // ffn_norm (here), the router's no-weight norm (→norm_buf), and the
            // routed-experts pre_ffw_norm_2 (→moe_norm_buf) share the identical
            // Σhidden² reduction. Byte-identical to the 3 originals; removes 2
            // launches + 2 redundant hidden reads/reductions per MoE layer.
            // When fuse_attn_moe_norm, the 3 pre-norms (ffn_norm_buf/norm_buf/
            // moe_norm_buf) were already produced by the attention block's fused
            // rms_norm_residual_triple — skip the standalone triple here.
            if (!self.fuse_attn_moe_norm) {
                cmd.dispatch(&self.pipes.rms_norm_triple, .{ 1, 1, 1 }, .{ gemmaNormBlock(), 1, 1 }, &.{ &self.hidden, &wfn.gpu_buffer, &wpre2.gpu_buffer, &self.ffn_norm_buf, &self.norm_buf, &self.moe_norm_buf }, &rms, @sizeOf(RmsPush), 0);
            }
            if (shared_gu_q8) {
                const qp = QuantActPush{ .K = d.n_embd, .T = 1 };
                cmd.dispatch(&self.pipes.quantize_act_q8, .{ ceilDiv(d.n_embd, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &self.ffn_norm_buf, &self.batch.?.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
                const gu = DmmvPush{ .M = sf, .K = d.n_embd };
                cmd.dispatch(&self.pipes.dmmv_q8_0_q8_fast, .{ sf, 1, 1 }, .{ 128, 1, 1 }, &.{ &wgate.gpu_buffer, &self.batch.?.act_q8, &self.gate_buf }, &gu, @sizeOf(DmmvPush), 0);
                cmd.dispatch(&self.pipes.dmmv_q8_0_q8_fast, .{ sf, 1, 1 }, .{ 128, 1, 1 }, &.{ &wup.gpu_buffer, &self.batch.?.act_q8, &self.up_buf }, &gu, @sizeOf(DmmvPush), 0);
            } else if (shared_gu_fused) {
                const multi = Dmmv3Push{ .M0 = sf, .M1 = sf, .M2 = 0, .K = d.n_embd };
                cmd.dispatch(&self.pipes.dmmv_q8_0_fast_multi, .{ 2 * sf, 1, 1 }, .{ 64, 1, 1 }, &.{ &wgate.gpu_buffer, &wup.gpu_buffer, &wgate.gpu_buffer, &self.ffn_norm_buf, &self.gate_buf, &self.up_buf, &self.gate_buf }, &multi, @sizeOf(Dmmv3Push), 0);
            } else {
                self.dmmvDispatch(&cmd, wgate, &self.ffn_norm_buf, &self.gate_buf, sf, d.n_embd, 0, 0);
                self.dmmvDispatch(&cmd, wup, &self.ffn_norm_buf, &self.up_buf, sf, d.n_embd, 0, 0);
            }
            const sg = SwigluPush{ .N = sf };
            cmd.dispatch(&self.pipes.geglu, .{ ceilDiv(sf, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &self.gate_buf, &self.up_buf, &self.geglu_buf }, &sg, @sizeOf(SwigluPush), 0);
            if (shared_down_q8) {
                const qp = QuantActPush{ .K = sf, .T = 1 };
                cmd.dispatch(&self.pipes.quantize_act_q8, .{ ceilDiv(sf, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &self.geglu_buf, &self.batch.?.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
                const down = DmmvPush{ .M = d.n_embd, .K = sf };
                cmd.dispatch(&self.pipes.dmmv_q8_0_q8_fast, .{ d.n_embd, 1, 1 }, .{ 64, 1, 1 }, &.{ &wdown.gpu_buffer, &self.batch.?.act_q8, &self.shared_buf }, &down, @sizeOf(DmmvPush), 0);
            } else {
                self.dmmvDispatch(&cmd, wdown, &self.geglu_buf, &self.shared_buf, d.n_embd, sf, 0, 0);
            }
            cmd.dispatch(&self.pipes.rms_norm, .{ 1, 1, 1 }, .{ gemmaNormBlock(), 1, 1 }, &.{ &self.shared_buf, &wpn1.gpu_buffer, &self.shared_buf }, &rms, @sizeOf(RmsPush), 0);
            self.submit(cmd);
        }

        // --- router logits + top-k softmax (computed from attn_out) ----------
        {
            var cmd = try command.beginCommand(ctx);
            // norm_buf (= rms_norm_noweight(hidden)) was produced up front by
            // rms_norm_triple; go straight to the router scale.
            const mv = MulVecPush{ .N = d.n_embd, .scale = 1.0 / std.math.sqrt(@as(f32, @floatFromInt(d.n_embd))) };
            cmd.dispatch(&self.pipes.mul_vec_scaled, .{ ceilDiv(d.n_embd, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &self.norm_buf, &wrscale.gpu_buffer }, &mv, @sizeOf(MulVecPush), 0);
            self.dmmvDispatch(&cmd, wrouter, &self.norm_buf, &self.router_logits_buf, d.n_experts, d.n_embd, 0, 0);
            const tk = TopkPush{ .n_experts = d.n_experts, .k = n_used };
            cmd.dispatch(&self.pipes.softmax_topk, .{ 1, 1, 1 }, .{ 64, 1, 1 }, &.{ &self.router_logits_buf, &self.router_out_buf }, &tk, @sizeOf(TopkPush), 0);
            if (batched) {
                self.submit(cmd); // async: experts read ids GPU-side, scale folded GPU-side
            } else {
                cmd.commitAndWait(); // sync: the fallback host-gathers ids + folds the scale next
                self.drainPending();
            }
        }

        // Fallback only: download ids+weights and fold the per-expert down scale into
        // the weights host-side. The batched path folds it GPU-side (moe_weighted_acc_scaled).
        if (!batched) {
            buffer.download(ctx, &self.router_out_buf, std.mem.sliceAsBytes(self.host_router[0 .. 2 * n_used]));
            const scales = self.down_scales[L * d.n_experts ..][0..d.n_experts];
            var j: u32 = 0;
            while (j < n_used) : (j += 1) {
                const id = self.host_router[j];
                const w: f32 = @bitCast(self.host_router[n_used + j]);
                self.host_router[n_used + j] = @bitCast(w * scales[id]);
            }
            buffer.upload(ctx, &self.router_out_buf, std.mem.sliceAsBytes(self.host_router[0 .. 2 * n_used]));
        }

        // --- routed experts → moe_out_buf -----------------------------------
        {
            // Per-expert byte strides into the fused gate_up / stacked down.
            const gu_half = expertSliceBytes(wgu.info.type_, ef, d.n_embd); // ef rows
            const gu_full = gu_half * 2; // 2*ef rows per expert
            const down_slice = expertSliceBytes(wde.info.type_, d.n_embd, ef);

            var cmd = try command.beginCommand(ctx);
            // moe_norm_buf (= rms_norm(hidden, pre_ffw_norm_2)) was produced up
            // front by rms_norm_triple; go straight to the routed experts.
            // Batched path (gate_up Q4_K + down Q5_1): one launch over all
            // experts, ids read GPU-side from router_out_buf, slot-major output.
            // The fused gate_up reuses dmmv_q4k_experts with base=gu_half for the
            // up half. Falls back to the per-slot loop for other expert quants.
            if (batched) {
                const nrows = n_used * ef;
                const down_q8 = is_rocm and self.batch != null and
                    envFlag("ZINC_ROCM_MOE_DOWN_Q8", !d.is_muse and d.n_experts > 0);
                const fused_gate_geglu = is_rocm and
                    envFlag("ZINC_ROCM_MOE_GATE_GEGLU", true);
                // Fuse gate (base 0) + up (base gu_half) into ONE launch sharing the
                // x-reads. On ROCm the same kernel also applies GeGLU from its two
                // reduced f32 accumulators and writes the down-projection input
                // directly, removing one launch plus the gate/up round trip.
                const pgu = ExpertsPush{ .M = ef, .K = d.n_embd, .slice = gu_full, .x_stride = 0, .n_used = n_used, .base = gu_half, .fuse_activation = @intFromBool(fused_gate_geglu) };
                const gate_dst = if (fused_gate_geglu) &self.geglu_buf else &self.gate_buf;
                cmd.dispatch(&self.pipes.dmmv_q4k_experts_dual, .{ nrows, 1, 1 }, .{ 64, 1, 1 }, &.{ &wgu.gpu_buffer, &self.moe_norm_buf, gate_dst, &self.up_buf, &self.router_out_buf }, &pgu, @sizeOf(ExpertsPush), 0);
                if (!fused_gate_geglu) {
                    const sgb = SwigluPush{ .N = nrows };
                    cmd.dispatch(&self.pipes.geglu, .{ ceilDiv(nrows, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &self.gate_buf, &self.up_buf, &self.geglu_buf }, &sgb, @sizeOf(SwigluPush), 0);
                }
                if (down_q8) {
                    const bb = &self.batch.?;
                    const qp = QuantActPush{ .K = ef, .T = n_used };
                    cmd.dispatch(&self.pipes.quantize_act_q8, .{ ceilDiv(ef, 256), n_used, 1 }, .{ 256, 1, 1 }, &.{ &self.geglu_buf, &bb.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
                    const bo = BuildOrderPush{ .T = 1, .n_used = n_used, .n_experts = d.n_experts, .routing_stride = 2 * n_used };
                    cmd.dispatch(&self.pipes.build_expert_order, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &.{ &self.router_out_buf, &bb.expert_order }, &bo, @sizeOf(BuildOrderPush), 0);
                    const pd = ExpertsQ8Push{ .M = d.n_embd, .K = ef, .T = n_used, .slice = down_slice, .up_base = 0, .n_used = n_used, .routing_stride = 2 * n_used, .dst_tok_stride = n_used * d.n_embd, .fuse_activation = 0 };
                    const down_m8 = envFlag("ZINC_MOE_DOWN_Q8_M8", true);
                    const down_m64 = !down_m8 and host_io.getenv("ZINC_MOE_DOWN_Q8_M64") != null;
                    const down_m16 = !down_m8 and !down_m64 and host_io.getenv("ZINC_MOE_DOWN_Q8_M16") != null;
                    const down_pipe = if (down_m8) &self.pipes.dmmv_q5_1_experts_grouped_q8_m8 else if (down_m64) &self.pipes.dmmv_q5_1_experts_grouped_q8_m64 else if (down_m16) &self.pipes.dmmv_q5_1_experts_grouped_q8_m16 else &self.pipes.dmmv_q5_1_experts_grouped_q8;
                    const down_rows: u32 = if (down_m8) 8 else if (down_m64) 64 else if (down_m16) 16 else 32;
                    cmd.dispatch(down_pipe, .{ ceilDiv(d.n_embd, down_rows), n_used, 1 }, .{ down_rows * 8, 1, 1 }, &.{ &wde.gpu_buffer, &bb.act_q8, &self.down_buf, &self.router_out_buf, &bb.expert_order }, &pd, @sizeOf(ExpertsQ8Push), 0);
                } else {
                    const pd = ExpertsPush{ .M = d.n_embd, .K = ef, .slice = down_slice, .x_stride = ef, .n_used = n_used, .base = 0 };
                    cmd.dispatch(&self.pipes.dmmv_q5_1_experts, .{ n_used * d.n_embd, 1, 1 }, .{ 64, 1, 1 }, &.{ &wde.gpu_buffer, &self.geglu_buf, &self.down_buf, &self.router_out_buf }, &pd, @sizeOf(ExpertsPush), 0);
                }
            } else {
                const sg = SwigluPush{ .N = ef };
                var j: u32 = 0;
                while (j < n_used) : (j += 1) {
                    const id = self.host_router[j];
                    // fused gate_up: gate = rows[0..ef], up = rows[ef..2ef].
                    self.dmmvDispatch(&cmd, wgu, &self.moe_norm_buf, &self.gate_buf, ef, d.n_embd, 0, id * gu_full);
                    self.dmmvDispatch(&cmd, wgu, &self.moe_norm_buf, &self.up_buf, ef, d.n_embd, 0, id * gu_full + gu_half);
                    cmd.dispatch(&self.pipes.geglu, .{ ceilDiv(ef, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &self.gate_buf, &self.up_buf, &self.geglu_buf }, &sg, @sizeOf(SwigluPush), 0);
                    const down_push = DmmvPush{ .M = d.n_embd, .K = ef, .acc_mode = 0, .a_offset = id * down_slice, .y_offset = j * d.n_embd * @sizeOf(f32) };
                    const didx = dmmvIdx(wde.info.type_);
                    if (didx < 4) {
                        cmd.dispatch(&self.pipes.dmmv_fast[didx], .{ d.n_embd, 1, 1 }, .{ 64, 1, 1 }, &.{ &wde.gpu_buffer, &self.geglu_buf, &self.down_buf }, &down_push, @sizeOf(DmmvPush), 0);
                    } else {
                        cmd.dispatch(&self.pipes.dmmv[didx], .{ d.n_embd, 1, 1 }, .{ 256, 1, 1 }, &.{ &wde.gpu_buffer, &self.geglu_buf, &self.down_buf }, &down_push, @sizeOf(DmmvPush), 0);
                    }
                }
            }
            // zero accumulator → weighted combine of the k slots → post_ffw_norm_2.
            const zp = ZeroPush{ .N = d.n_embd };
            cmd.dispatch(&self.pipes.zero_vec, .{ ceilDiv(d.n_embd, 64), 1, 1 }, .{ 64, 1, 1 }, &.{&self.moe_out_buf}, &zp, @sizeOf(ZeroPush), 0);
            const ma = MoeAccPush{ .N = d.n_embd, .n_used = n_used, .src_stride = d.n_embd };
            if (batched) {
                // Fold the per-expert down scale GPU-side (no host readback).
                const wdscale = self.layer(L, "ffn_down_exps.scale"); // [n_experts] F32
                cmd.dispatch(&self.pipes.moe_weighted_acc_scaled, .{ ceilDiv(d.n_embd, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &self.moe_out_buf, &self.down_buf, &self.router_out_buf, &wdscale.gpu_buffer }, &ma, @sizeOf(MoeAccPush), 0);
            } else {
                // Fallback: the down scale was already folded into the router weights host-side.
                cmd.dispatch(&self.pipes.moe_weighted_acc, .{ ceilDiv(d.n_embd, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &self.moe_out_buf, &self.down_buf, &self.router_out_buf }, &ma, @sizeOf(MoeAccPush), 0);
            }
            // Cycle 17: when fusing, skip the standalone post_ffw_norm_2 here — the
            // fused moe_norm_combine_tail does it from the raw weighted-acc moe_out_buf.
            if (!self.fuse_norm_combine)
                cmd.dispatch(&self.pipes.rms_norm, .{ 1, 1, 1 }, .{ gemmaNormBlock(), 1, 1 }, &.{ &self.moe_out_buf, &wpn2.gpu_buffer, &self.moe_out_buf }, &rms, @sizeOf(RmsPush), 0);
            if (batched) self.submit(cmd) else cmd.commitAndWait();
        }

        // --- combine: hidden += post_ffw_norm(shared + moe). ----------------
        // Fused: the old scale_acc(shared+=moe) + rms_norm(shared,wpost) +
        // scale_acc(hidden+=shared) chain (3 tiny n_embd launches, all bubbles
        // exposed) collapses to ONE byte-identical launch (moe_combine_tail);
        // t = shared+moe is recomputed in both passes, shared is never written.
        {
            var cmd = try command.beginCommand(ctx);
            if (self.fuse_norm_combine) {
                // Cycle 17: also fold post_ffw_norm_2 (above) into the combine — reads
                // moe_out_buf RAW, norms it internally. Two single-block launches → one.
                cmd.dispatch(&self.pipes.moe_norm_combine_tail, .{ 1, 1, 1 }, .{ gemmaNormBlock(), 1, 1 }, &.{ &self.hidden, &self.shared_buf, &self.moe_out_buf, &wpn2.gpu_buffer, &wpost.gpu_buffer }, &rms, @sizeOf(RmsPush), d.n_embd * @sizeOf(f32));
            } else {
                cmd.dispatch(&self.pipes.moe_combine_tail, .{ 1, 1, 1 }, .{ gemmaNormBlock(), 1, 1 }, &.{ &self.hidden, &self.shared_buf, &self.moe_out_buf, &wpost.gpu_buffer }, &rms, @sizeOf(RmsPush), 0);
            }
            if (batched) self.submit(cmd) else cmd.commitAndWait();
        }
    }

    /// Batched gemma4-MoE shared-expert FFN over all T tokens → b.shared[T,n_embd].
    /// Pre-norm + gate/up/down projections via GEMM (the Q8_0 shared weights now
    /// take gemm_q8_0_tiled_v2, read ONCE for all T tokens), element-wise GeGLU
    /// across [T, sf], then post_ffw_norm_1. Mirrors the shared-expert sub-block of
    /// `moeFfnBlock` op-for-op — the only change is the per-token dmmv → batched
    /// GEMM swap, the same one the proven dense `ffnBlockBatched` makes (token-level
    /// output-identical). The per-token `moeRoutedCombine` then reads b.shared[t].
    fn sharedExpertBatched(self: *ForwardGemma, L: u32, T: u32, b: *BatchScratch) !void {
        const d = self.d;
        const ctx = self.ctx;
        const sf = d.shexp_ff; // shared-expert intermediate (2112)
        const wfn = self.layer(L, "ffn_norm.weight");
        const wgate = self.layer(L, "ffn_gate.weight");
        const wup = self.layer(L, "ffn_up.weight");
        const wdown = self.layer(L, "ffn_down.weight");
        const wpn1 = self.layer(L, "post_ffw_norm_1.weight");

        var cmd = try command.beginCommand(ctx);
        const rms = RmsPush{ .N = d.n_embd, .eps = d.rms_eps };
        cmd.dispatch(&self.pipes.rms_norm, .{ T, 1, 1 }, .{ 256, 1, 1 }, &.{ &b.hidden, &wfn.gpu_buffer, &b.ffn_norm }, &rms, @sizeOf(RmsPush), 0);
        // Cycle 19: shared-expert gate+up both read b.ffn_norm — up reuses gate's recast.
        self.gemmDispatch(&cmd, wgate, &b.ffn_norm, &b.gate, sf, d.n_embd, T);
        self.gemmDispatchA(&cmd, wup, &b.ffn_norm, &b.up, sf, d.n_embd, T, true);
        const sg = SwigluPush{ .N = T * sf };
        cmd.dispatch(&self.pipes.geglu, .{ ceilDiv(T * sf, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &b.gate, &b.up, &b.geglu }, &sg, @sizeOf(SwigluPush), 0);
        self.gemmDispatch(&cmd, wdown, &b.geglu, &b.shared, d.n_embd, sf, T);
        cmd.dispatch(&self.pipes.rms_norm, .{ T, 1, 1 }, .{ 256, 1, 1 }, &.{ &b.shared, &wpn1.gpu_buffer, &b.shared }, &rms, @sizeOf(RmsPush), 0);
        // Async on the shared stream (cycle 10): the router/experts/combine stages chain
        // after this in submission order; freed by the single tail waitPending(). On the
        // per-token MoE fallback path the following moeRoutedCombine commitAndWaits, which
        // drains this safely. No host sync per MoE layer.
        self.submit(cmd);
    }

    /// Batched routed-expert matvecs (gemma4-MoE prefill, cycle 8). The pre_ffw_norm_2,
    /// the gate/up/down routed-expert matvecs and the GeGLU for ALL T prompt tokens run
    /// in single token-batched launches (grid.y = T) using the per-token routing already
    /// in b.router_table → b.down_e [T, n_used*n_embd] (slot-major per token). Each token's
    /// accumulate+combine tail (`moeRoutedCombine(preexperts=true)`) then reads its slice
    /// of b.down_e — so the only change vs the per-token path is that the heavy expert
    /// matvecs are issued ONCE over all T tokens instead of looped. Every launch is a
    /// bit-identical twin of the per-token kernel (same dequant + zinc_block_reduce_sum
    /// order), so the result is byte-for-byte the per-token path's. Valid only on the
    /// GPU-side async expert path (Q4_K gate_up + Q5_1 down); async on the shared stream.
    fn moeRoutedExpertsBatched(self: *ForwardGemma, L: u32, T: u32, b: *BatchScratch) !void {
        const d = self.d;
        const ctx = self.ctx;
        const n_used = d.n_experts_used;
        const ef = d.n_ff; // routed-expert intermediate (704)
        const wpre2 = self.layer(L, "pre_ffw_norm_2.weight");
        const wgu = self.layer(L, "ffn_gate_up_exps.weight");
        const wde = self.layer(L, "ffn_down_exps.weight");
        const gu_half = expertSliceBytes(wgu.info.type_, ef, d.n_embd); // ef rows
        const gu_full = gu_half * 2; // 2*ef rows per expert
        const down_slice = expertSliceBytes(wde.info.type_, d.n_embd, ef);
        const rt_stride = 2 * n_used;

        var cmd = try command.beginCommand(ctx);
        const rms = RmsPush{ .N = d.n_embd, .eps = d.rms_eps };
        // Batched pre_ffw_norm_2 of each token's residual → b.moe_norm_e.
        cmd.dispatch(&self.pipes.rms_norm, .{ T, 1, 1 }, .{ 256, 1, 1 }, &.{ &b.hidden, &wpre2.gpu_buffer, &b.moe_norm_e }, &rms, @sizeOf(RmsPush), 0);
        // gate (base 0) and up (base gu_half) routed-expert matvecs over all T tokens.
        const pg = ExpertsBatchPush{ .M = ef, .K = d.n_embd, .slice = gu_full, .x_stride = 0, .n_used = n_used, .base = 0, .routing_stride = rt_stride, .x_tok_stride = d.n_embd, .y_tok_stride = n_used * ef };
        cmd.dispatch(&self.pipes.dmmv_q4k_experts_batched, .{ n_used * ef, T, 1 }, .{ 64, 1, 1 }, &.{ &wgu.gpu_buffer, &b.moe_norm_e, &b.gate_e, &b.router_table }, &pg, @sizeOf(ExpertsBatchPush), 0);
        const pu = ExpertsBatchPush{ .M = ef, .K = d.n_embd, .slice = gu_full, .x_stride = 0, .n_used = n_used, .base = gu_half, .routing_stride = rt_stride, .x_tok_stride = d.n_embd, .y_tok_stride = n_used * ef };
        cmd.dispatch(&self.pipes.dmmv_q4k_experts_batched, .{ n_used * ef, T, 1 }, .{ 64, 1, 1 }, &.{ &wgu.gpu_buffer, &b.moe_norm_e, &b.up_e, &b.router_table }, &pu, @sizeOf(ExpertsBatchPush), 0);
        // GeGLU element-wise over the whole [T, n_used*ef] tile.
        const sg = SwigluPush{ .N = T * n_used * ef };
        cmd.dispatch(&self.pipes.geglu, .{ ceilDiv(T * n_used * ef, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &b.gate_e, &b.up_e, &b.geglu_e }, &sg, @sizeOf(SwigluPush), 0);
        // Routed-expert down matvec over all T tokens → b.down_e (slot-major per token).
        const pd = ExpertsBatchPush{ .M = d.n_embd, .K = ef, .slice = down_slice, .x_stride = ef, .n_used = n_used, .base = 0, .routing_stride = rt_stride, .x_tok_stride = n_used * ef, .y_tok_stride = n_used * d.n_embd };
        cmd.dispatch(&self.pipes.dmmv_q5_1_experts_batched, .{ n_used * d.n_embd, T, 1 }, .{ 64, 1, 1 }, &.{ &wde.gpu_buffer, &b.geglu_e, &b.down_e, &b.router_table }, &pd, @sizeOf(ExpertsBatchPush), 0);
        self.submit(cmd);
    }

    /// Effort 24 cycle 18: token-GROUPED routed-expert matvecs. Identical to
    /// `moeRoutedExpertsBatched` (same pre_ffw_norm_2, gate/up Q4_K + down Q5_1
    /// matvecs, GeGLU, same push params, same output buffers/layout) EXCEPT the
    /// heavy matvecs run the GROUPED kernels: `build_expert_order` first sorts the
    /// T*n_used (token,slot) work-items by expert id into b.expert_order, then each
    /// grouped matvec launches grid = (M output rows, P = T*n_used work-items) and
    /// reads order[blockIdx.y] for its (token,slot) — so consecutive work-items share
    /// the same expert weight, keeping it L2-resident across all tokens routed to it
    /// (a memory-traffic win beyond the cycle-8 launch batching). The per-block
    /// dequant + reduction + the y write location are byte-for-byte the _batched
    /// kernel's, and every output is computed exactly once → byte-identical result
    /// regardless of the order permutation. Async on the shared stream (order is
    /// written before the matvecs read it; both after routerBatched's router_table).
    fn moeRoutedExpertsGrouped(self: *ForwardGemma, L: u32, T: u32, b: *BatchScratch) !void {
        const d = self.d;
        const ctx = self.ctx;
        const n_used = d.n_experts_used;
        const ef = d.n_ff;
        const P = n_used * T; // total (token,slot) work-items
        const wpre2 = self.layer(L, "pre_ffw_norm_2.weight");
        const wgu = self.layer(L, "ffn_gate_up_exps.weight");
        const wde = self.layer(L, "ffn_down_exps.weight");
        const gu_half = expertSliceBytes(wgu.info.type_, ef, d.n_embd);
        const gu_full = gu_half * 2;
        const down_slice = expertSliceBytes(wde.info.type_, d.n_embd, ef);
        const rt_stride = 2 * n_used;

        var cmd = try command.beginCommand(ctx);
        const rms = RmsPush{ .N = d.n_embd, .eps = d.rms_eps };
        cmd.dispatch(&self.pipes.rms_norm, .{ T, 1, 1 }, .{ 256, 1, 1 }, &.{ &b.hidden, &wpre2.gpu_buffer, &b.moe_norm_e }, &rms, @sizeOf(RmsPush), 0);
        // Sort the (token,slot) work-items by expert id → b.expert_order (single block).
        const bo = BuildOrderPush{ .T = T, .n_used = n_used, .n_experts = d.n_experts, .routing_stride = rt_stride };
        cmd.dispatch(&self.pipes.build_expert_order, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &.{ &b.router_table, &b.expert_order }, &bo, @sizeOf(BuildOrderPush), 0);
        // gate (base 0) and up (base gu_half) — grid = (ef rows, P work-items).
        const pg = ExpertsBatchPush{ .M = ef, .K = d.n_embd, .slice = gu_full, .x_stride = 0, .n_used = n_used, .base = 0, .routing_stride = rt_stride, .x_tok_stride = d.n_embd, .y_tok_stride = n_used * ef };
        cmd.dispatch(&self.pipes.dmmv_q4k_experts_grouped, .{ ef, P, 1 }, .{ 64, 1, 1 }, &.{ &wgu.gpu_buffer, &b.moe_norm_e, &b.gate_e, &b.router_table, &b.expert_order }, &pg, @sizeOf(ExpertsBatchPush), 0);
        const pu = ExpertsBatchPush{ .M = ef, .K = d.n_embd, .slice = gu_full, .x_stride = 0, .n_used = n_used, .base = gu_half, .routing_stride = rt_stride, .x_tok_stride = d.n_embd, .y_tok_stride = n_used * ef };
        cmd.dispatch(&self.pipes.dmmv_q4k_experts_grouped, .{ ef, P, 1 }, .{ 64, 1, 1 }, &.{ &wgu.gpu_buffer, &b.moe_norm_e, &b.up_e, &b.router_table, &b.expert_order }, &pu, @sizeOf(ExpertsBatchPush), 0);
        const sg = SwigluPush{ .N = T * n_used * ef };
        cmd.dispatch(&self.pipes.geglu, .{ ceilDiv(T * n_used * ef, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &b.gate_e, &b.up_e, &b.geglu_e }, &sg, @sizeOf(SwigluPush), 0);
        // down — grid = (n_embd rows, P work-items).
        const pd = ExpertsBatchPush{ .M = d.n_embd, .K = ef, .slice = down_slice, .x_stride = ef, .n_used = n_used, .base = 0, .routing_stride = rt_stride, .x_tok_stride = n_used * ef, .y_tok_stride = n_used * d.n_embd };
        cmd.dispatch(&self.pipes.dmmv_q5_1_experts_grouped, .{ d.n_embd, P, 1 }, .{ 64, 1, 1 }, &.{ &wde.gpu_buffer, &b.geglu_e, &b.down_e, &b.router_table, &b.expert_order }, &pd, @sizeOf(ExpertsBatchPush), 0);
        self.submit(cmd);
    }

    /// T2 v1: routed gate/up experts on the fp16 Tensor cores in a SINGLE launch each
    /// (v0's per-expert launches + host readback were launch-bound, −27%).
    /// `build_expert_order_padded` sorts the T*n_used (token,slot) work-items by expert
    /// id, padding each expert's run to the 64-token GEMM tile and tagging each tile
    /// with its expert id; `gemm_q4k_experts_grouped_tc` then runs the gemm_q4k_tc
    /// dequant+wmma core ONCE over the whole padded order — picking the weight per
    /// tile's expert and gathering A / scattering Y via the order, NO per-expert launch
    /// and NO host readback (fully async on the shared stream). The gate/up land in the
    /// [T, n_used*ef] slot-major buffers; the GeGLU then feeds the Q5_1 down projection
    /// which ALSO runs on the Tensor cores (`gemm_q5_1_experts_grouped_tc`, reusing the
    /// same padded order/tile_expert). fp16 → token-tolerance gate, not bit-identical.
    fn moeRoutedExpertsTC(self: *ForwardGemma, L: u32, T: u32, b: *BatchScratch) !void {
        const d = self.d;
        const ctx = self.ctx;
        const n_used = d.n_experts_used;
        const ef = d.n_ff;
        const P = n_used * T;
        // gfx12 integer WMMA consumes a native 16-route fragment. Short prompts
        // therefore use 16-route expert buckets instead of doing four padded fragments.
        // This model routes only eight rows/token across 128 experts. At the
        // 346-token public prompt the average bucket is about 22 rows, so two
        // native fragments reuse each expert's weight without 64-route padding.
        const route64 = envFlag("ZINC_MOE_ROUTE64", false);
        const route_tile: u32 = if (!is_rocm)
            64
        else if (route64)
            64
        else
            16;
        const max_pos = P + route_tile * d.n_experts;
        const max_tiles = max_pos / route_tile;
        const wpre2 = self.layer(L, "pre_ffw_norm_2.weight");
        const wgu = self.layer(L, "ffn_gate_up_exps.weight");
        const wde = self.layer(L, "ffn_down_exps.weight");
        const gu_half = expertSliceBytes(wgu.info.type_, ef, d.n_embd);
        const gu_full = gu_half * 2;
        const down_slice = expertSliceBytes(wde.info.type_, d.n_embd, ef);
        const rt_stride = 2 * n_used;
        const exact_mode = host_io.getenv("ZINC_MOE_EXACT_Q8");
        const exact_disabled = if (exact_mode) |v| !envFlagValue(v) else false;
        // On ROCm the exact route-reuse Q5_1 down kernel is substantially faster
        // for short prompts than padding every expert to a WMMA tile. Gate/up keep
        // the grouped WMMA path unless explicitly requested with "gate" or "1".
        const exact_gate = is_rocm and P <= 65535 and exact_mode != null and !exact_disabled and
            !std.ascii.eqlIgnoreCase(exact_mode.?, "down");
        const direct_q51 = is_rocm and route_tile == 16 and envFlag("ZINC_MOE_Q51_DIRECT", is_rocm);
        const exact_down = is_rocm and !direct_q51 and !exact_disabled and
            (exact_mode == null or !std.ascii.eqlIgnoreCase(exact_mode.?, "gate"));

        var cmd = try command.beginCommand(ctx);
        const rms = RmsPush{ .N = d.n_embd, .eps = d.rms_eps };
        cmd.dispatch(&self.pipes.rms_norm, .{ T, 1, 1 }, .{ 256, 1, 1 }, &.{ &b.hidden, &wpre2.gpu_buffer, &b.moe_norm_e }, &rms, @sizeOf(RmsPush), 0);
        if (exact_gate) {
            const bo_exact = BuildOrderPush{ .T = T, .n_used = n_used, .n_experts = d.n_experts, .routing_stride = rt_stride };
            cmd.dispatch(&self.pipes.build_expert_order, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &.{ &b.router_table, &b.expert_order }, &bo_exact, @sizeOf(BuildOrderPush), 0);
            const qp_gate = QuantActPush{ .K = d.n_embd, .T = T };
            cmd.dispatch(&self.pipes.quantize_act_q8, .{ ceilDiv(d.n_embd, 256), T, 1 }, .{ 256, 1, 1 }, &.{ &b.moe_norm_e, &b.act_q8 }, &qp_gate, @sizeOf(QuantActPush), 0);
            const pgu = ExpertsQ8Push{ .M = ef, .K = d.n_embd, .T = T, .slice = gu_full, .up_base = gu_half, .n_used = n_used, .routing_stride = rt_stride, .dst_tok_stride = n_used * ef, .fuse_activation = 1 };
            cmd.dispatch(&self.pipes.dmmv_q4k_experts_grouped_q8_dual, .{ ceilDiv(ef, 16), P, 1 }, .{ 256, 1, 1 }, &.{ &wgu.gpu_buffer, &b.act_q8, &b.geglu_e, &b.geglu_e, &b.router_table, &b.expert_order }, &pgu, @sizeOf(ExpertsQ8Push), 0);
            try self.quantizeRoutedRows(&cmd, &b.geglu_e, &b.act_q8, ef, P);
            if (exact_down) {
                const pd = ExpertsQ8Push{ .M = d.n_embd, .K = ef, .T = P, .slice = down_slice, .up_base = 0, .n_used = n_used, .routing_stride = rt_stride, .dst_tok_stride = n_used * d.n_embd, .fuse_activation = 0 };
                cmd.dispatch(&self.pipes.dmmv_q5_1_experts_grouped_q8, .{ ceilDiv(d.n_embd, 32), P, 1 }, .{ 256, 1, 1 }, &.{ &wde.gpu_buffer, &b.act_q8, &b.down_e, &b.router_table, &b.expert_order }, &pd, @sizeOf(ExpertsQ8Push), 0);
            } else {
                const bo_pad = BuildOrderPadPush{ .T = T, .n_used = n_used, .n_experts = d.n_experts, .routing_stride = rt_stride, .max_pos = max_pos };
                const order_pipe = if (route_tile == 16)
                    &self.pipes.build_expert_order_padded_16
                else
                    &self.pipes.build_expert_order_padded;
                cmd.dispatch(order_pipe, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &.{ &b.router_table, &b.padded_order, &b.tile_expert }, &bo_pad, @sizeOf(BuildOrderPadPush), 0);
                const down_pipe = if (direct_q51)
                    &self.pipes.gemm_q5_1_experts_grouped_i8_t16_direct
                else if (route_tile == 16)
                    &self.pipes.gemm_q5_1_experts_grouped_i8_t16
                else
                    &self.pipes.gemm_q5_1_experts_grouped_i8;
                const pd = GroupedI8Push{ .M = d.n_embd, .K = ef, .T = P, .base = 0, .expert_stride = down_slice, .dst_tok_stride = n_used * d.n_embd, .route_stride = n_used };
                cmd.dispatch(down_pipe, .{ ceilDiv(d.n_embd, 128), max_tiles, 1 }, .{ 256, 1, 1 }, &.{ &wde.gpu_buffer, &b.act_q8, &b.padded_order, &b.tile_expert, &b.down_e }, &pd, @sizeOf(GroupedI8Push), 0);
            }
            self.submit(cmd);
            return;
        }
        // Padded counting sort: (token,slot) by expert, each run padded to a route tile,
        // with a per-tile expert id — fully GPU-side (no readback).
        const bo = BuildOrderPadPush{ .T = T, .n_used = n_used, .n_experts = d.n_experts, .routing_stride = rt_stride, .max_pos = max_pos };
        const order_pipe = if (route_tile == 16)
            &self.pipes.build_expert_order_padded_16
        else
            &self.pipes.build_expert_order_padded;
        cmd.dispatch(order_pipe, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &.{ &b.router_table, &b.padded_order, &b.tile_expert }, &bo, @sizeOf(BuildOrderPadPush), 0);
        if (comptime is_rocm) {
            const qp = QuantActPush{ .K = d.n_embd, .T = T };
            cmd.dispatch(&self.pipes.quantize_act_q8, .{ ceilDiv(d.n_embd, 256), T, 1 }, .{ 256, 1, 1 }, &.{ &b.moe_norm_e, &b.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
        }
        // Gate (base 0) + up (base gu_half): one grouped TC GEMM each over all tiles.
        if (comptime is_rocm) {
            const use_m64 = route_tile == 16 and host_io.getenv("ZINC_MOE_M64") != null;
            const use_direct = route_tile == 16 and !use_m64 and envFlag("ZINC_MOE_DIRECT_A", is_rocm);
            const grouped_pipe = if (use_m64)
                &self.pipes.gemm_q4k_experts_grouped_i8_t16_m64
            else if (use_direct)
                &self.pipes.gemm_q4k_experts_grouped_i8_t16_direct
            else if (envFlag("ZINC_MOE_DIRECT_A", is_rocm))
                &self.pipes.gemm_q4k_experts_grouped_i8_direct
            else if (route_tile == 16)
                &self.pipes.gemm_q4k_experts_grouped_i8_t16
            else
                &self.pipes.gemm_q4k_experts_grouped_i8;
            const grouped_m: u32 = if (use_m64) 64 else 128;
            const grouped_block: u32 = if (use_m64) 128 else 256;
            const pg = GroupedI8Push{ .M = ef, .K = d.n_embd, .T = T, .base = 0, .expert_stride = gu_full, .dst_tok_stride = n_used * ef, .route_stride = 0 };
            cmd.dispatch(grouped_pipe, .{ ceilDiv(ef, grouped_m), max_tiles, 1 }, .{ grouped_block, 1, 1 }, &.{ &wgu.gpu_buffer, &b.act_q8, &b.padded_order, &b.tile_expert, &b.gate_e }, &pg, @sizeOf(GroupedI8Push), 0);
            const pu = GroupedI8Push{ .M = ef, .K = d.n_embd, .T = T, .base = gu_half, .expert_stride = gu_full, .dst_tok_stride = n_used * ef, .route_stride = 0 };
            cmd.dispatch(grouped_pipe, .{ ceilDiv(ef, grouped_m), max_tiles, 1 }, .{ grouped_block, 1, 1 }, &.{ &wgu.gpu_buffer, &b.act_q8, &b.padded_order, &b.tile_expert, &b.up_e }, &pu, @sizeOf(GroupedI8Push), 0);
        } else {
            const pg = GroupedTCPush{ .M = ef, .K = d.n_embd, .base = 0, .gu_full = gu_full, .dst_tok_stride = n_used * ef };
            cmd.dispatch(&self.pipes.gemm_q4k_experts_grouped_tc, .{ ceilDiv(ef, 64), max_tiles, 1 }, .{ 256, 1, 1 }, &.{ &wgu.gpu_buffer, &b.moe_norm_e, &b.padded_order, &b.tile_expert, &b.gate_e }, &pg, @sizeOf(GroupedTCPush), 0);
            const pu = GroupedTCPush{ .M = ef, .K = d.n_embd, .base = gu_half, .gu_full = gu_full, .dst_tok_stride = n_used * ef };
            cmd.dispatch(&self.pipes.gemm_q4k_experts_grouped_tc, .{ ceilDiv(ef, 64), max_tiles, 1 }, .{ 256, 1, 1 }, &.{ &wgu.gpu_buffer, &b.moe_norm_e, &b.padded_order, &b.tile_expert, &b.up_e }, &pu, @sizeOf(GroupedTCPush), 0);
        }
        // GeGLU (unchanged), then the Q5_1 down projection ALSO on the Tensor cores:
        // one grouped TC GEMM over the SAME padded order/tile_expert the gate/up used
        // (no extra sort). A = GeGLU output [P, ef] (work-item-major), W = Q5_1 down.
        const sg = SwigluPush{ .N = T * n_used * ef };
        cmd.dispatch(&self.pipes.geglu, .{ ceilDiv(T * n_used * ef, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &b.gate_e, &b.up_e, &b.geglu_e }, &sg, @sizeOf(SwigluPush), 0);
        if (comptime is_rocm) {
            try self.quantizeRoutedRows(&cmd, &b.geglu_e, &b.act_q8, ef, P);
            if (exact_down) {
                const down_tile: u32 = if (envFlag("ZINC_MOE_T8", false)) 8 else if (envFlag("ZINC_MOE_T16", true)) 16 else 4;
                const max_pos_down = P + down_tile * d.n_experts;
                const max_tiles_down = max_pos_down / down_tile;
                const bo_down = BuildOrderPadPush{ .T = T, .n_used = n_used, .n_experts = d.n_experts, .routing_stride = rt_stride, .max_pos = max_pos_down };
                if (down_tile != route_tile) {
                    const order_down = if (down_tile == 16)
                        &self.pipes.build_expert_order_padded_16
                    else if (down_tile == 8)
                        &self.pipes.build_expert_order_padded_8
                    else
                        &self.pipes.build_expert_order_padded_4;
                    cmd.dispatch(order_down, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &.{ &b.router_table, &b.padded_order, &b.tile_expert }, &bo_down, @sizeOf(BuildOrderPadPush), 0);
                }
                const pd = ExpertsQ8Push{ .M = d.n_embd, .K = ef, .T = P, .slice = down_slice, .up_base = 0, .n_used = n_used, .routing_stride = rt_stride, .dst_tok_stride = n_used * d.n_embd, .fuse_activation = 0 };
                const down_pipe = if (down_tile == 16)
                    &self.pipes.dmmv_q5_1_experts_grouped_q8_t16
                else if (down_tile == 8)
                    &self.pipes.dmmv_q5_1_experts_grouped_q8_t8
                else
                    &self.pipes.dmmv_q5_1_experts_grouped_q8_t4;
                cmd.dispatch(down_pipe, .{ ceilDiv(d.n_embd, 32), max_tiles_down, 1 }, .{ 256, 1, 1 }, &.{ &wde.gpu_buffer, &b.act_q8, &b.down_e, &b.padded_order, &b.tile_expert }, &pd, @sizeOf(ExpertsQ8Push), 0);
            } else {
                const down_pipe = if (direct_q51)
                    &self.pipes.gemm_q5_1_experts_grouped_i8_t16_direct
                else if (route_tile == 16)
                    &self.pipes.gemm_q5_1_experts_grouped_i8_t16
                else
                    &self.pipes.gemm_q5_1_experts_grouped_i8;
                const pd = GroupedI8Push{ .M = d.n_embd, .K = ef, .T = P, .base = 0, .expert_stride = down_slice, .dst_tok_stride = n_used * d.n_embd, .route_stride = n_used };
                cmd.dispatch(down_pipe, .{ ceilDiv(d.n_embd, 128), max_tiles, 1 }, .{ 256, 1, 1 }, &.{ &wde.gpu_buffer, &b.act_q8, &b.padded_order, &b.tile_expert, &b.down_e }, &pd, @sizeOf(GroupedI8Push), 0);
            }
        } else {
            const pd = GroupedTCDownPush{ .M = d.n_embd, .K = ef, .slice = down_slice, .n_used = n_used, .dst_tok_stride = n_used * d.n_embd };
            cmd.dispatch(&self.pipes.gemm_q5_1_experts_grouped_tc, .{ ceilDiv(d.n_embd, 64), max_tiles, 1 }, .{ 256, 1, 1 }, &.{ &wde.gpu_buffer, &b.geglu_e, &b.padded_order, &b.tile_expert, &b.down_e }, &pd, @sizeOf(GroupedTCDownPush), 0);
        }
        self.submit(cmd);
    }

    /// Batched gemma4-MoE routed-expert accumulate + combine over all T tokens
    /// (Effort 24 cycle 9) — the last per-token cost on the prefill MoE FFN path.
    /// Replaces the per-token `moeRoutedCombine(prerouted, preexperts)` loop (one
    /// launch per token of zero/acc/norm/scale-acc/norm/scale-acc/output-scale) with
    /// ~7 batched launches/layer that read the already-batched b.down_e / b.shared /
    /// b.router_table / b.hidden streams in place. Every op is a bit-identical twin
    /// of the per-token tail:
    ///   - zero_vec / scale_accumulate / scalar_mul are element-wise → run over the
    ///     whole [T, n_embd] tile (N = T*n_embd); each element's result is exactly
    ///     the per-token launch's (contiguous, token-major layout).
    ///   - rms_norm (post_ffw_norm_2, post_ffw_norm) already indexes token=blockIdx.x
    ///     → grid.x = T reproduces the per-token reduction order block-for-block.
    ///   - moe_weighted_acc_scaled_batched is the per-token kernel with grid.y = T +
    ///     per-token strides, so the j-loop FMA order + GPU-side down scale are
    ///     unchanged. The combined output is byte-for-byte the per-token loop's.
    /// Async on the shared stream (stream order: experts/router write the buffers
    /// this reads). The standalone per-token `layerOutScale` is folded in as the
    /// final scalar_mul (self-skipping when the layer has no output scale).
    fn moeRoutedCombineBatched(self: *ForwardGemma, L: u32, T: u32, b: *BatchScratch) !void {
        const d = self.d;
        const ctx = self.ctx;
        const n_used = d.n_experts_used;
        const wpn2 = self.layer(L, "post_ffw_norm_2.weight");
        const wpost = self.layer(L, "post_ffw_norm.weight");
        const wdscale = self.layer(L, "ffn_down_exps.scale"); // [n_experts] F32
        const ws = self.model.getLayer(L, "layer_output_scale.weight"); // optional scalar
        const rms = RmsPush{ .N = d.n_embd, .eps = d.rms_eps };
        const total = T * d.n_embd;

        var cmd = try command.beginCommand(ctx);
        // zero the [T, n_embd] accumulator (moe_weighted_acc_scaled_batched is a +=).
        const zp = ZeroPush{ .N = total };
        cmd.dispatch(&self.pipes.zero_vec, .{ ceilDiv(total, 64), 1, 1 }, .{ 64, 1, 1 }, &.{&b.moe_out_e}, &zp, @sizeOf(ZeroPush), 0);
        // Weighted combine of each token's n_used routed-down slices (down scale
        // folded GPU-side) → b.moe_out_e[t]. grid.y = T, per-token strides.
        const ma = MoeAccBatchPush{ .N = d.n_embd, .n_used = n_used, .src_stride = d.n_embd, .a_tok_stride = d.n_embd, .b_tok_stride = n_used * d.n_embd, .routing_stride = 2 * n_used };
        cmd.dispatch(&self.pipes.moe_weighted_acc_scaled_batched, .{ ceilDiv(d.n_embd, 64), T, 1 }, .{ 64, 1, 1 }, &.{ &b.moe_out_e, &b.down_e, &b.router_table, &wdscale.gpu_buffer }, &ma, @sizeOf(MoeAccBatchPush), 0);
        // post_ffw_norm_2 over each token's combined routed output (grid.x = T).
        cmd.dispatch(&self.pipes.rms_norm, .{ T, 1, 1 }, .{ 256, 1, 1 }, &.{ &b.moe_out_e, &wpn2.gpu_buffer, &b.moe_out_e }, &rms, @sizeOf(RmsPush), 0);
        // shared += moe (element-wise over the whole tile).
        const acc = ScaleAccPush{ .N = total, .scale = 1.0 };
        cmd.dispatch(&self.pipes.scale_accumulate, .{ ceilDiv(total, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &b.shared, &b.moe_out_e }, &acc, @sizeOf(ScaleAccPush), 0);
        // post_ffw_norm(shared + moe) (grid.x = T).
        cmd.dispatch(&self.pipes.rms_norm, .{ T, 1, 1 }, .{ 256, 1, 1 }, &.{ &b.shared, &wpost.gpu_buffer, &b.shared }, &rms, @sizeOf(RmsPush), 0);
        // hidden += cur (element-wise over the whole tile).
        cmd.dispatch(&self.pipes.scale_accumulate, .{ ceilDiv(total, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &b.hidden, &b.shared }, &acc, @sizeOf(ScaleAccPush), 0);
        // layer_output_scale (folded-in per-token layerOutScale; scalar broadcast).
        if (ws) |wscale| {
            const sm = ScalarMulPush{ .N = total };
            cmd.dispatch(&self.pipes.scalar_mul, .{ ceilDiv(total, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &b.hidden, &wscale.gpu_buffer }, &sm, @sizeOf(ScalarMulPush), 0);
        }
        self.submit(cmd);
    }

    /// Batched gemma4-MoE router over all T tokens → b.router_table[T, 2*n_used]
    /// (per-token expert ids then renorm-softmax weight-bits). Computes the router
    /// input (plain-RMS-norm of the residual × ffn_gate_inp.scale × 1/sqrt(n_embd))
    /// for all T tokens, the F32 router logits via gemm_f32_tiled_v2 (the F32 router
    /// weight read ONCE instead of T times), and the per-token top-k softmax in one
    /// batched launch. Mirrors the per-token router sub-block of `moeRoutedCombine`
    /// op-for-op — the only change is batching, so the routing it produces is the
    /// per-token path's (token-correct; the F32 GEMM is the batched twin of looping
    /// dmmv_f32, same class as the proven dense quant GEMMs). The per-token
    /// `moeRoutedCombine(prerouted=true)` then reads its row of b.router_table.
    fn routerBatched(self: *ForwardGemma, L: u32, T: u32, b: *BatchScratch) !void {
        const d = self.d;
        const ctx = self.ctx;
        const wrouter = self.layer(L, "ffn_gate_inp.weight"); // [n_embd, n_experts] F32
        const wrscale = self.layer(L, "ffn_gate_inp.scale"); // [n_embd] F32

        var cmd = try command.beginCommand(ctx);
        const rms = RmsPush{ .N = d.n_embd, .eps = d.rms_eps };
        // Plain-RMS-norm of each token's residual (no learnable weight), batched.
        cmd.dispatch(&self.pipes.rms_norm_noweight, .{ T, 1, 1 }, .{ 256, 1, 1 }, &.{ &b.hidden, &b.router_in }, &rms, @sizeOf(RmsPush), 0);
        // Per-channel ffn_gate_inp.scale × 1/sqrt(n_embd), broadcast across tokens.
        const mv = MulVecBatchPush{ .row = d.n_embd, .total = T * d.n_embd, .scale = 1.0 / std.math.sqrt(@as(f32, @floatFromInt(d.n_embd))) };
        cmd.dispatch(&self.pipes.mul_vec_scaled_batched, .{ ceilDiv(T * d.n_embd, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &b.router_in, &wrscale.gpu_buffer }, &mv, @sizeOf(MulVecBatchPush), 0);
        // Router logits [T, n_experts] = router_in[T, n_embd] · wrouter[n_experts, n_embd]^T.
        // Expert selection depends on fine score differences. Keep the F32
        // weights and inputs here; the Q8 projection cache must not narrow them.
        // q8_f16_cache, act_f16 and f32_to_f16 still serve projections in
        // gemmDispatchA and the dense FFN/attention paths; only routing skips them.
        const gp = GemmPush{ .M = d.n_experts, .K = d.n_embd, .T = T };
        cmd.dispatch(&self.pipes.gemm_f32, .{ ceilDiv(d.n_experts, 64), ceilDiv(T, 64), 1 }, .{ 256, 1, 1 }, &.{ &wrouter.gpu_buffer, &b.router_in, &b.router_logits }, &gp, @sizeOf(GemmPush), 0);
        // Per-token top-k softmax → routing table (one block per token).
        const tk = TopkPush{ .n_experts = d.n_experts, .k = d.n_experts_used };
        cmd.dispatch(&self.pipes.softmax_topk_batched, .{ T, 1, 1 }, .{ 64, 1, 1 }, &.{ &b.router_logits, &b.router_table }, &tk, @sizeOf(TopkPush), 0);
        // Async on the shared stream: the per-token expert launches that follow read
        // the finished table by stream order (no host sync needed).
        self.submit(cmd);
    }

    /// gemma4-MoE routed-expert FFN + combine for ONE token, reading a pre-computed
    /// shared-expert output from `self.shared_buf`. This is exactly `moeFfnBlock`
    /// MINUS its shared-expert sub-block (now computed once for all T tokens by
    /// `sharedExpertBatched`): router top-k, routed experts, and the
    /// post_ffw_norm(shared+moe)+residual combine, all on `self.hidden` /
    /// `self.shared_buf` (aliased by the caller to this token's batched slices).
    /// The router/routed/combine kernels + push constants are identical to
    /// moeFfnBlock, so the per-token math is byte-for-byte the per-token path's.
    ///
    /// When `prerouted` is set (the batched prefill path), the per-token router
    /// sub-block is SKIPPED: `routerBatched` has already computed all T tokens'
    /// routing in one pass and the caller has aliased `self.router_out_buf` to this
    /// token's row of the table, so the routed-expert launches read it as before.
    ///
    /// When `preexperts` is set (cycle 8), the pre_ffw_norm_2 + the gate/up/down
    /// routed-expert matvecs + GeGLU are ALSO skipped: `moeRoutedExpertsBatched` has
    /// already produced this token's routed-down output and the caller has aliased
    /// `self.down_buf` to its slice of b.down_e, so only the per-token accumulate +
    /// post_ffw_norm + residual combine remain (byte-identical). Implies prerouted.
    fn moeRoutedCombine(self: *ForwardGemma, L: u32, prerouted: bool, preexperts: bool) !void {
        const d = self.d;
        const ctx = self.ctx;
        const n_used = d.n_experts_used;
        const ef = d.n_ff; // routed-expert intermediate (704)

        const wpre2 = self.layer(L, "pre_ffw_norm_2.weight");
        const wpn2 = self.layer(L, "post_ffw_norm_2.weight");
        const wpost = self.layer(L, "post_ffw_norm.weight");
        const wgu = self.layer(L, "ffn_gate_up_exps.weight"); // [n_embd, 2*ef, n_experts]
        const wde = self.layer(L, "ffn_down_exps.weight"); // [ef, n_embd, n_experts]

        const rms = RmsPush{ .N = d.n_embd, .eps = d.rms_eps };
        const batched = dmmvIdx(wgu.info.type_) == 0 and dmmvIdx(wde.info.type_) == 5;

        // --- router logits + top-k softmax (computed from this token's hidden) ---
        // Skipped when prerouted: routerBatched filled self.router_out_buf's row.
        if (!prerouted) {
            const wrouter = self.layer(L, "ffn_gate_inp.weight"); // [n_embd, n_experts] F32
            const wrscale = self.layer(L, "ffn_gate_inp.scale"); // [n_embd] F32
            var cmd = try command.beginCommand(ctx);
            cmd.dispatch(&self.pipes.rms_norm_noweight, .{ 1, 1, 1 }, .{ gemmaNormBlock(), 1, 1 }, &.{ &self.hidden, &self.norm_buf }, &rms, @sizeOf(RmsPush), 0);
            const mv = MulVecPush{ .N = d.n_embd, .scale = 1.0 / std.math.sqrt(@as(f32, @floatFromInt(d.n_embd))) };
            cmd.dispatch(&self.pipes.mul_vec_scaled, .{ ceilDiv(d.n_embd, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &self.norm_buf, &wrscale.gpu_buffer }, &mv, @sizeOf(MulVecPush), 0);
            self.dmmvDispatch(&cmd, wrouter, &self.norm_buf, &self.router_logits_buf, d.n_experts, d.n_embd, 0, 0);
            const tk = TopkPush{ .n_experts = d.n_experts, .k = n_used };
            cmd.dispatch(&self.pipes.softmax_topk, .{ 1, 1, 1 }, .{ 64, 1, 1 }, &.{ &self.router_logits_buf, &self.router_out_buf }, &tk, @sizeOf(TopkPush), 0);
            if (batched) {
                self.submit(cmd); // async: experts read ids GPU-side, scale folded GPU-side
            } else {
                cmd.commitAndWait(); // sync: the fallback host-gathers ids + folds the scale next
                self.drainPending();
            }

            // Fallback only: download ids+weights and fold the per-expert down scale
            // into the weights host-side. The batched path folds it GPU-side
            // (moe_weighted_acc_scaled). prerouted implies batched, so this never runs.
            if (!batched) {
                buffer.download(ctx, &self.router_out_buf, std.mem.sliceAsBytes(self.host_router[0 .. 2 * n_used]));
                const scales = self.down_scales[L * d.n_experts ..][0..d.n_experts];
                var j: u32 = 0;
                while (j < n_used) : (j += 1) {
                    const id = self.host_router[j];
                    const w: f32 = @bitCast(self.host_router[n_used + j]);
                    self.host_router[n_used + j] = @bitCast(w * scales[id]);
                }
                buffer.upload(ctx, &self.router_out_buf, std.mem.sliceAsBytes(self.host_router[0 .. 2 * n_used]));
            }
        }

        // --- routed experts → moe_out_buf -----------------------------------
        {
            var cmd = try command.beginCommand(ctx);
            // When preexperts: the matvecs ran batched over all T tokens already and
            // self.down_buf aliases this token's b.down_e slice → skip straight to the
            // accumulate. Otherwise compute this token's routed experts in place.
            if (!preexperts) {
                const gu_half = expertSliceBytes(wgu.info.type_, ef, d.n_embd); // ef rows
                const gu_full = gu_half * 2; // 2*ef rows per expert
                const down_slice = expertSliceBytes(wde.info.type_, d.n_embd, ef);
                cmd.dispatch(&self.pipes.rms_norm, .{ 1, 1, 1 }, .{ gemmaNormBlock(), 1, 1 }, &.{ &self.hidden, &wpre2.gpu_buffer, &self.moe_norm_buf }, &rms, @sizeOf(RmsPush), 0);
                if (batched) {
                    const nrows = n_used * ef;
                    const pg = ExpertsPush{ .M = ef, .K = d.n_embd, .slice = gu_full, .x_stride = 0, .n_used = n_used, .base = 0 };
                    cmd.dispatch(&self.pipes.dmmv_q4k_experts, .{ nrows, 1, 1 }, .{ 64, 1, 1 }, &.{ &wgu.gpu_buffer, &self.moe_norm_buf, &self.gate_buf, &self.router_out_buf }, &pg, @sizeOf(ExpertsPush), 0);
                    const pu = ExpertsPush{ .M = ef, .K = d.n_embd, .slice = gu_full, .x_stride = 0, .n_used = n_used, .base = gu_half };
                    cmd.dispatch(&self.pipes.dmmv_q4k_experts, .{ nrows, 1, 1 }, .{ 64, 1, 1 }, &.{ &wgu.gpu_buffer, &self.moe_norm_buf, &self.up_buf, &self.router_out_buf }, &pu, @sizeOf(ExpertsPush), 0);
                    const sgb = SwigluPush{ .N = nrows };
                    cmd.dispatch(&self.pipes.geglu, .{ ceilDiv(nrows, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &self.gate_buf, &self.up_buf, &self.geglu_buf }, &sgb, @sizeOf(SwigluPush), 0);
                    const pd = ExpertsPush{ .M = d.n_embd, .K = ef, .slice = down_slice, .x_stride = ef, .n_used = n_used, .base = 0 };
                    cmd.dispatch(&self.pipes.dmmv_q5_1_experts, .{ n_used * d.n_embd, 1, 1 }, .{ 64, 1, 1 }, &.{ &wde.gpu_buffer, &self.geglu_buf, &self.down_buf, &self.router_out_buf }, &pd, @sizeOf(ExpertsPush), 0);
                } else {
                    const sg = SwigluPush{ .N = ef };
                    var j: u32 = 0;
                    while (j < n_used) : (j += 1) {
                        const id = self.host_router[j];
                        self.dmmvDispatch(&cmd, wgu, &self.moe_norm_buf, &self.gate_buf, ef, d.n_embd, 0, id * gu_full);
                        self.dmmvDispatch(&cmd, wgu, &self.moe_norm_buf, &self.up_buf, ef, d.n_embd, 0, id * gu_full + gu_half);
                        cmd.dispatch(&self.pipes.geglu, .{ ceilDiv(ef, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &self.gate_buf, &self.up_buf, &self.geglu_buf }, &sg, @sizeOf(SwigluPush), 0);
                        const down_push = DmmvPush{ .M = d.n_embd, .K = ef, .acc_mode = 0, .a_offset = id * down_slice, .y_offset = j * d.n_embd * @sizeOf(f32) };
                        const didx = dmmvIdx(wde.info.type_);
                        if (didx < 4) {
                            cmd.dispatch(&self.pipes.dmmv_fast[didx], .{ d.n_embd, 1, 1 }, .{ 64, 1, 1 }, &.{ &wde.gpu_buffer, &self.geglu_buf, &self.down_buf }, &down_push, @sizeOf(DmmvPush), 0);
                        } else {
                            cmd.dispatch(&self.pipes.dmmv[didx], .{ d.n_embd, 1, 1 }, .{ 256, 1, 1 }, &.{ &wde.gpu_buffer, &self.geglu_buf, &self.down_buf }, &down_push, @sizeOf(DmmvPush), 0);
                        }
                    }
                }
            } // end if (!preexperts)
            const zp = ZeroPush{ .N = d.n_embd };
            cmd.dispatch(&self.pipes.zero_vec, .{ ceilDiv(d.n_embd, 64), 1, 1 }, .{ 64, 1, 1 }, &.{&self.moe_out_buf}, &zp, @sizeOf(ZeroPush), 0);
            const ma = MoeAccPush{ .N = d.n_embd, .n_used = n_used, .src_stride = d.n_embd };
            if (batched) {
                const wdscale = self.layer(L, "ffn_down_exps.scale"); // [n_experts] F32
                cmd.dispatch(&self.pipes.moe_weighted_acc_scaled, .{ ceilDiv(d.n_embd, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &self.moe_out_buf, &self.down_buf, &self.router_out_buf, &wdscale.gpu_buffer }, &ma, @sizeOf(MoeAccPush), 0);
            } else {
                cmd.dispatch(&self.pipes.moe_weighted_acc, .{ ceilDiv(d.n_embd, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &self.moe_out_buf, &self.down_buf, &self.router_out_buf }, &ma, @sizeOf(MoeAccPush), 0);
            }
            // Cycle 17: when fusing, skip the standalone post_ffw_norm_2 here — the
            // fused moe_norm_combine_tail does it from the raw weighted-acc moe_out_buf.
            if (!self.fuse_norm_combine)
                cmd.dispatch(&self.pipes.rms_norm, .{ 1, 1, 1 }, .{ gemmaNormBlock(), 1, 1 }, &.{ &self.moe_out_buf, &wpn2.gpu_buffer, &self.moe_out_buf }, &rms, @sizeOf(RmsPush), 0);
            if (batched) self.submit(cmd) else cmd.commitAndWait();
        }

        // --- combine: hidden += post_ffw_norm(shared + moe). ----------------
        // Fused: the old scale_acc(shared+=moe) + rms_norm(shared,wpost) +
        // scale_acc(hidden+=shared) chain (3 tiny n_embd launches, all bubbles
        // exposed) collapses to ONE byte-identical launch (moe_combine_tail);
        // t = shared+moe is recomputed in both passes, shared is never written.
        {
            var cmd = try command.beginCommand(ctx);
            if (self.fuse_norm_combine) {
                // Cycle 17: also fold post_ffw_norm_2 (above) into the combine — reads
                // moe_out_buf RAW, norms it internally. Two single-block launches → one.
                cmd.dispatch(&self.pipes.moe_norm_combine_tail, .{ 1, 1, 1 }, .{ gemmaNormBlock(), 1, 1 }, &.{ &self.hidden, &self.shared_buf, &self.moe_out_buf, &wpn2.gpu_buffer, &wpost.gpu_buffer }, &rms, @sizeOf(RmsPush), d.n_embd * @sizeOf(f32));
            } else {
                cmd.dispatch(&self.pipes.moe_combine_tail, .{ 1, 1, 1 }, .{ gemmaNormBlock(), 1, 1 }, &.{ &self.hidden, &self.shared_buf, &self.moe_out_buf, &wpost.gpu_buffer }, &rms, @sizeOf(RmsPush), 0);
            }
            if (batched) self.submit(cmd) else cmd.commitAndWait();
        }
    }

    /// Multiply the residual stream by the learned per-layer output scale.
    /// Dense layers fold this scale into the post-ffn rms_norm_residual_scale
    /// (the layer's last `hidden` write), so this self-skips them; only the MoE
    /// path — whose final write is a scale_accumulate — needs the standalone op.
    fn layerOutScale(self: *ForwardGemma, L: u32) !void {
        const d = self.d;
        const ctx = self.ctx;
        const is_moe = d.n_experts > 0 and self.model.getLayer(L, "ffn_gate_inp.weight") != null;
        if (!is_moe) return; // dense: folded into the post-ffn norm+residual
        const ws = self.model.getLayer(L, "layer_output_scale.weight") orelse return; // optional
        var cmd = try command.beginCommand(ctx);
        const sm = ScalarMulPush{ .N = d.n_embd };
        cmd.dispatch(&self.pipes.scalar_mul, .{ ceilDiv(d.n_embd, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &self.hidden, &ws.gpu_buffer }, &sm, @sizeOf(ScalarMulPush), 0);
        self.submit(cmd);
    }

    // ---- public per-block hooks (dbg_cuda per-layer residual diff) ----------
    // Mirror ForwardCuda's *Pub hooks so dbg_cuda can dump the residual stream
    // after each gemma layer block and diff it against the reference implementation `l_out-N`.
    pub fn attentionLayerPub(self: *ForwardGemma, L: u32, pos: u32) !void {
        try self.attentionLayer(L, pos);
        self.waitPending(); // block may be async in-flight; readHidden needs it done
    }
    /// FFN block dispatched exactly as decodeStep: routed MoE when this layer
    /// carries a router, dense GeGLU otherwise.
    pub fn ffnLayerPub(self: *ForwardGemma, L: u32) !void {
        if (self.d.n_experts > 0 and self.model.getLayer(L, "ffn_gate_inp.weight") != null) {
            try self.moeFfnBlock(L);
        } else {
            try self.ffnBlock(L);
        }
        self.waitPending();
    }
    pub fn layerOutScalePub(self: *ForwardGemma, L: u32) !void {
        try self.layerOutScale(L);
        self.waitPending();
    }

    pub fn readHidden(self: *ForwardGemma, out: []f32) void {
        buffer.download(self.ctx, &self.hidden, std.mem.sliceAsBytes(out[0..self.d.n_embd]));
    }
    /// Forget the last prompt, so that the next one is read in full from
    /// position 0 (teacher_force.zig, kl_eval.zig). Nothing else carries over:
    /// K/V rows are written before they are read.
    pub fn resetState(self: *ForwardGemma) !void {
        self.prompt_checkpoint.valid = false;
    }
    pub fn readLogits(self: *ForwardGemma, out: []f32) void {
        buffer.download(self.ctx, &self.logits_buf, std.mem.sliceAsBytes(out[0..@min(out.len, self.d.vocab)]));
    }

    // ---- helpers ------------------------------------------------------------

    fn layer(self: *ForwardGemma, L: u32, suffix: []const u8) *const LoadedTensor {
        return self.model.getLayer(L, suffix) orelse {
            log.err("missing tensor blk.{d}.{s}", .{ L, suffix });
            @panic("missing tensor");
        };
    }

    fn argmaxDispatch(self: *ForwardGemma, cmd: *command.CudaCommand, out: *const CudaBuffer) void {
        if (self.use_argmax_v2) {
            const push = ArgmaxV2Push{ .N = self.d.vocab, .partials = 128 };
            cmd.dispatch(&self.pipes.argmax_partials, .{ 128, 1, 1 }, .{ 256, 1, 1 }, &.{ &self.logits_buf, &self.argmax_partial_buf }, &push, @sizeOf(ArgmaxV2Push), 0);
            cmd.dispatch(&self.pipes.argmax_finalize, .{ 1, 1, 1 }, .{ 128, 1, 1 }, &.{ &self.argmax_partial_buf, out }, &push, @sizeOf(ArgmaxV2Push), 0);
        } else {
            const push = ArgmaxPush{ .N = self.d.vocab };
            cmd.dispatch(&self.pipes.argmax, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &.{ &self.logits_buf, out }, &push, @sizeOf(ArgmaxPush), 0);
        }
    }

    fn dmmvDispatch(self: *ForwardGemma, cmd: *command.CudaCommand, w: *const LoadedTensor, x: *const CudaBuffer, y: *const CudaBuffer, M: u32, K: u32, acc_mode: u32, a_offset: u32) void {
        const push = DmmvPush{ .M = M, .K = K, .acc_mode = acc_mode, .a_offset = a_offset };
        const idx = dmmvIdx(w.info.type_);
        if (is_rocm and w.info.type_ == .q8_0 and host_io.getenv("ZINC_ROCM_Q8_MROW2") != null) {
            cmd.dispatch(&self.pipes.dmmv_q8_0_mrow2, .{ ceilDiv(M, 2), 1, 1 }, .{ 64, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &push, @sizeOf(DmmvPush), 0);
        } else if (is_rocm and w.info.type_ == .q8_0 and host_io.getenv("ZINC_ROCM_Q8_BLOCK32") != null) {
            cmd.dispatch(&self.pipes.dmmv_fast[idx], .{ M, 1, 1 }, .{ 32, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &push, @sizeOf(DmmvPush), 0);
        } else if (idx < 4) {
            cmd.dispatch(&self.pipes.dmmv_fast[idx], .{ M, 1, 1 }, .{ 64, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &push, @sizeOf(DmmvPush), 0);
        } else {
            cmd.dispatch(&self.pipes.dmmv[idx], .{ M, 1, 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &push, @sizeOf(DmmvPush), 0);
        }
    }

    /// Fuse two same-input Q4_K matvecs (w0→y0 [M0 rows], w1→y1 [M1 rows], shared
    /// input x of inner dim K) into ONE launch over M0+M1 blocks — removes a
    /// kernel-launch boundary. Both weights MUST be Q4_K (caller-checked); each
    /// block's compute is bit-identical to dmmvDispatch's fast path. Used for the
    /// gemma FFN gate/up and attention Q/K pairs.
    fn dmmvDualQ4k(self: *ForwardGemma, cmd: *command.CudaCommand, w0: *const LoadedTensor, w1: *const LoadedTensor, x: *const CudaBuffer, y0: *const CudaBuffer, y1: *const CudaBuffer, M0: u32, M1: u32, K: u32) void {
        const push = Dmmv2Push{ .M0 = M0, .M1 = M1, .K = K };
        cmd.dispatch(&self.pipes.dmmv_q4k_fast_dual, .{ M0 + M1, 1, 1 }, .{ 64, 1, 1 }, &.{ &w0.gpu_buffer, &w1.gpu_buffer, x, y0, y1 }, &push, @sizeOf(Dmmv2Push), 0);
    }

    // ---- async decode command ring (mirror ForwardCuda) ---------------------
    /// Dense path (n_experts==0): commit the per-block command asynchronously on
    /// the shared auto-ordered CUstream and stash it — the CPU never blocks per
    /// block. The stream still serializes the GPU, so cross-block buffer reuse is
    /// safe (only the ~0.4 ms WSL2 CPU↔GPU sync round-trips are removed, which
    /// also stops the boost-starvation those idle gaps cause). The batched MoE path
    /// is async too (down scale folded GPU-side, no host id readback); the per-slot
    /// MoE fallback keeps explicit commitAndWait around its readback. Falls back to
    /// sync if the ring fills.
    /// MoE expands T prompt tokens into T * experts_used rows. Fold the row
    /// grid into Z above the Y limit, preserving the quantizer's original full-T
    /// MMQ layout [K/128][T][144] and every consumer's addressing.
    fn quantizeRoutedRows(self: *ForwardGemma, cmd: *command.CudaCommand, input: *const CudaBuffer, output: *const CudaBuffer, K: u32, rows: u32) !void {
        const push = QuantActPush{ .K = K, .T = rows };
        cmd.dispatch(&self.pipes.quantize_act_q8, quantizeActivationGrid(K, rows), .{ 256, 1, 1 }, &.{ input, output }, &push, @sizeOf(QuantActPush), 0);
    }

    fn submit(self: *ForwardGemma, cmd: command.CudaCommand) void {
        var c = cmd;
        if (self.capturing) {
            c.releaseCompleted();
            return;
        }
        if (self.lightweight_rocm_commands) {
            // cuda_dispatch/hipModuleLaunchKernel has already enqueued every
            // launch on the context's single stream. The command owns only its
            // unused completion event, so it can be released immediately; the
            // later tail/fence provides the sole required stream synchronization.
            c.releaseCompleted();
            return;
        }
        // Async whenever the ring has room. The batched MoE path (gate_up Q4_K +
        // down Q5_1) folds the down scale GPU-side, so it no longer reads ids back
        // mid-block — its commands chain on the same auto-ordered stream like the
        // dense path. The per-slot fallback still uses explicit commitAndWait around
        // its host id readback, so it never relies on this going async.
        if (self.n_pending < self.pending.len) {
            c.commitAsync();
            self.pending[self.n_pending] = c;
            self.n_pending += 1;
        } else {
            c.commitAndWait();
        }
    }

    /// Free the stashed async commands. Safe once a later same-stream
    /// commitAndWait (the tail) has drained the stream — completion guaranteed.
    fn drainPending(self: *ForwardGemma) void {
        var i: u32 = 0;
        while (i < self.n_pending) : (i += 1) self.pending[i].releaseCompleted();
        self.n_pending = 0;
    }

    /// Wait on + free the stashed async commands, for callers that read a GPU
    /// result before any tail sync (the per-block Pub wrappers).
    fn waitPending(self: *ForwardGemma) void {
        if (self.lightweight_rocm_commands) {
            // Some prefill/public helper paths do not have a synchronous tail.
            // An empty command still synchronizes the same ordered ROCm stream.
            var fence = command.beginCommand(self.ctx) catch return;
            fence.commitAndWait();
            return;
        }
        var i: u32 = 0;
        while (i < self.n_pending) : (i += 1) self.pending[i].wait();
        self.n_pending = 0;
    }
};

/// Shared with the dedicated GPU packing regression. Keep the full row stride
/// in QuantActPush; the kernel folds only its launch coordinates, not its data.
pub fn quantizeActivationGrid(K: u32, rows: u32) [3]u32 {
    std.debug.assert(K > 0 and rows > 0);
    const planes = ceilDiv(rows, 65535);
    return .{ ceilDiv(K, 256), ceilDiv(rows, planes), planes };
}

/// Gemma 4 and Muse Glimmer keep F32 K/V on their global layers up to this
/// context; past it, Q8 (the 31B's ten global layers take 40 GiB in F32 at
/// 262,144 positions, 11.25 GiB in Q8).
/// Past this many keys, decode on layers without a window takes the split-key
/// kernels (see `split_min`). The per-head kernels keep a score per key in
/// 64 KiB of shared memory, so they stop at 16,384 keys anyway.
const split_min_default: u32 = 16384;
/// The same for Muse on the 16 GB placement, where the split kernels take the
/// sliding layers too.
const split_min_small_card: u32 = 512;
/// Keys per split block (splitPlan).
const split_keys_default: u32 = 256;
/// The same there: more, shorter blocks (a 9070 XT runs Muse's 2,048-key
/// layer, both launches, in 16 us at 32 to 64 keys a block, 33 us at 256).
const split_keys_small_card: u32 = 32;

/// Split-key partial rows `rows` query rows need when the longest has
/// `max_seq_len` keys: one each past `split_min`, else none.
fn splitRows(split_min: u32, max_seq_len: u32, rows: u32) u32 {
    return if (max_seq_len > split_min) rows else 0;
}

test "batched decode past split_min gets a partial row per sequence" {
    // Four sequences, the longest at 20,000 keys: four rows.
    try std.testing.expectEqual(@as(u32, 4), splitRows(split_min_default, 20000, 4));
    // At split_min itself the per-head kernels still run: none.
    try std.testing.expectEqual(@as(u32, 0), splitRows(split_min_default, split_min_default, 4));
    // allocSlotKv sizes for every slot once the slot context passes split_min,
    // so any batch of at most n_slots rows within it is covered.
    const n_slots: u32 = 8;
    const allocated = splitRows(split_min_default, 32768, n_slots);
    var b: u32 = 1;
    while (b <= n_slots) : (b += 1) try std.testing.expect(splitRows(split_min_default, 32768, b) <= allocated);
    // Without split-key decode (split_ok false) nothing is allocated.
    try std.testing.expectEqual(@as(u32, 0), splitRows(std.math.maxInt(u32), 262144, n_slots));
}

/// Muse prompts longer than this prefill in chunks (`long_prefill_min`). On
/// the R9700, Muse Glimmer 30B's whole-prompt path prefills 8,192 tokens at
/// 194 tok/s and 16,000 at 81; in 2,048-token chunks, at 557 and 524.
const muse_long_prefill_min: u32 = 4096;
/// Muse's long-prefill chunk, as measured above. Its memory is not modelled
/// (native_memory_estimate.scratchModelled), so the chunk stays this.
const muse_long_prefill_chunk: u32 = 2048;
/// Muse's long-prefill chunk on the reduced-memory placement. The largest
/// chunk that allocates is the wrong one there: on an RX 9070 XT 1,024 tokens
/// left tens of MiB free, and once the desktop asked for memory the driver
/// moved the whole model to system memory and the prompt stalled. Two whole
/// 112-token GEMM tiles: 1,231 tok/s at 3,528 tokens there, against 1,060 with
/// 256 (three tiles, a quarter of them padding) and 1,282 with 336, which
/// leaves about 100 MiB of the card free.
const muse_small_card_chunk: u32 = rocm_memory_chunk;

/// The prefill plan (native_memory_estimate.gemmaPrefillPlan) for `slots`
/// sequences of `context` positions on this card, wishing for every group of
/// `groups`, with the overrides applied: Muse's fixed chunk, then
/// ZINC_GEMMA_LONG_PREFILL_CHUNK for the chunk, ZINC_GEMMA_LONG_PREFILL_MIN
/// for the whole-prompt limit, and ZINC_PRE_DEQUANT_MB as a cap on the cache.
/// The model, the context, the slots, the format and the card decide it, as
/// they decide the fitted context, never the memory free when a prompt runs.
fn prefillPlan(model: *const loader.Model, context: u32, slots: u32, format: kv_storage.Format, is_muse: bool, mirror_bytes: u64, groups: []const WeightCacheGroup) !native_memory_estimate.GemmaPrefillPlan {
    var want: u64 = 0;
    for (groups) |g| want += g.bytes;
    if (host_io.getenv("ZINC_PRE_DEQUANT_MB") != null) want = @min(want, @as(u64, envU32("ZINC_PRE_DEQUANT_MB", 0)) * 1024 * 1024);
    const whole_start = if (is_muse) muse_long_prefill_min else split_min_default;
    var plan = try native_memory_estimate.gemmaPrefillPlan(model.config, try model.deviceWeightBytes(), context, slots, format, model.placement.host_embeddings, shim.cuda_total_memory(model.ctx), mirror_bytes, whole_start, want);
    if (is_muse) plan.chunk = muse_long_prefill_chunk;
    if (is_muse and model.placement.host_embeddings) {
        plan.chunk = muse_small_card_chunk;
        plan.mirror = false;
        // Every chunked prompt takes the key-tiled long prefill.
        plan.whole_max = rocm_memory_chunk;
    }
    if (host_io.getenv("ZINC_GEMMA_LONG_PREFILL_CHUNK") != null) plan.chunk = @max(@as(u32, 32), envU32("ZINC_GEMMA_LONG_PREFILL_CHUNK", plan.chunk));
    if (host_io.getenv("ZINC_GEMMA_LONG_PREFILL_MIN") != null) plan.whole_max = envU32("ZINC_GEMMA_LONG_PREFILL_MIN", plan.whole_max);
    return plan;
}

/// Prefill GEMMs that share one converted activation (`a_preconv`) form a
/// group: Q, K, V and Muse's attention gate read the pre-attention norm, and
/// the FFN's (or the shared expert's) gate and up the pre-FFN norm. The first
/// converts it, to F16 on the F16-copy path or to Q8 on the Q8 path, and the
/// rest read that conversion. So a group's weights take F16 copies together
/// or not at all: a copied Q with an uncopied K would give K a Q8 activation
/// left over from an earlier GEMM. The attention output and the FFN down
/// projection convert their own activation and are groups of one.
const group_weights_max = 4;
const WeightCacheGroup = struct {
    weights: [group_weights_max]?*const LoadedTensor = @splat(null),
    /// Bytes of the group's F16 copies.
    bytes: u64 = 0,
};

/// The kinds of group, in the order the prefill plan takes them. Attention
/// comes first: on the 26B at a 4,016-token prompt its copies saved 0.10 ms
/// of prefill per MiB, the shared expert's 0.09 (R9700, warm).
const weight_cache_kinds = [_][]const []const u8{
    &.{ "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight" },
    &.{"attn_output.weight"},
    &.{ "ffn_gate.weight", "ffn_up.weight" },
    &.{"ffn_down.weight"},
};

/// The groups whose weights the F16 cache may copy, kind by kind in the order
/// of `weight_cache_kinds`, each kind's in layer order: the groups whose
/// weights are all 2-D Q8_0. A group with any other weight never takes the
/// F16 path, so it shares its activation consistently. `model` provides
/// getLayer(layer, name).
fn weightCacheGroups(allocator: std.mem.Allocator, model: anytype, n_layers: u32) ![]WeightCacheGroup {
    var groups: std.ArrayList(WeightCacheGroup) = .empty;
    errdefer groups.deinit(allocator);
    for (weight_cache_kinds) |names| {
        for (0..n_layers) |li| {
            var g = WeightCacheGroup{};
            var n: usize = 0;
            var q8 = true;
            for (names) |name| if (model.getLayer(@intCast(li), name)) |t| {
                q8 = q8 and t.info.type_ == .q8_0 and t.info.n_dims == 2;
                g.weights[n] = t;
                g.bytes += t.info.numElements() * @sizeOf(u16);
                n += 1;
            };
            if (n > 0 and q8) try groups.append(allocator, g);
        }
    }
    return groups.toOwnedSlice(allocator);
}

test "the F16 weight cache groups weights that share a converted activation" {
    const T = struct {
        fn tensor(t: gguf.GGMLType, rows: u64, cols: u64) LoadedTensor {
            return .{ .info = .{ .name = "", .n_dims = 2, .dims = .{ cols, rows, 1, 1 }, .type_ = t, .offset = 0 }, .gpu_buffer = .{ .handle = null, .size = 0 } };
        }
    };
    const E = struct { name: []const u8, t: LoadedTensor };
    const Fake = struct {
        layers: []const []const E,
        pub fn getLayer(self: *const @This(), layer: u32, name: []const u8) ?*const LoadedTensor {
            for (self.layers[layer]) |*e| if (std.mem.eql(u8, e.name, name)) return &e.t;
            return null;
        }
    };
    // Layer 0: a sliding layer, all Q8_0. Layer 1: a global layer without V.
    // Layer 2: a Q6_K V, so its attention group never takes the copies.
    const l0 = [_]E{
        .{ .name = "attn_q.weight", .t = T.tensor(.q8_0, 4096, 2816) },
        .{ .name = "attn_k.weight", .t = T.tensor(.q8_0, 2048, 2816) },
        .{ .name = "attn_v.weight", .t = T.tensor(.q8_0, 2048, 2816) },
        .{ .name = "attn_output.weight", .t = T.tensor(.q8_0, 2816, 4096) },
        .{ .name = "ffn_gate.weight", .t = T.tensor(.q8_0, 2112, 2816) },
        .{ .name = "ffn_up.weight", .t = T.tensor(.q8_0, 2112, 2816) },
        .{ .name = "ffn_down.weight", .t = T.tensor(.q8_0, 2816, 2112) },
    };
    const l1 = [_]E{
        .{ .name = "attn_q.weight", .t = T.tensor(.q8_0, 8192, 2816) },
        .{ .name = "attn_k.weight", .t = T.tensor(.q8_0, 1024, 2816) },
        .{ .name = "attn_output.weight", .t = T.tensor(.q4_k, 2816, 8192) },
    };
    const l2 = [_]E{
        .{ .name = "attn_q.weight", .t = T.tensor(.q8_0, 8192, 2816) },
        .{ .name = "attn_k.weight", .t = T.tensor(.q8_0, 2048, 2816) },
        .{ .name = "attn_v.weight", .t = T.tensor(.q6_k, 2048, 2816) },
    };
    const fake = Fake{ .layers = &.{ &l0, &l1, &l2 } };
    const q_kv_bytes: u64 = (4096 + 2048 + 2048) * 2816 * 2;
    const groups = try weightCacheGroups(std.testing.allocator, &fake, 3);
    defer std.testing.allocator.free(groups);
    // Q/K/V of layers 0 and 1 (layer 2's Q6_K V keeps its group on the Q8
    // path), then layer 0's output (layer 1's is Q4_K), gate/up and down.
    try std.testing.expectEqual(@as(usize, 5), groups.len);
    try std.testing.expectEqual(&l0[0].t, groups[0].weights[0].?);
    try std.testing.expectEqual(&l0[1].t, groups[0].weights[1].?);
    try std.testing.expectEqual(&l0[2].t, groups[0].weights[2].?);
    try std.testing.expectEqual(@as(?*const LoadedTensor, null), groups[0].weights[3]);
    try std.testing.expectEqual(q_kv_bytes, groups[0].bytes);
    try std.testing.expectEqual(&l1[0].t, groups[1].weights[0].?);
    try std.testing.expectEqual(&l1[1].t, groups[1].weights[1].?);
    try std.testing.expectEqual(@as(?*const LoadedTensor, null), groups[1].weights[2]);
    try std.testing.expectEqual(&l0[3].t, groups[2].weights[0].?);
    try std.testing.expectEqual(&l0[4].t, groups[3].weights[0].?);
    try std.testing.expectEqual(&l0[5].t, groups[3].weights[1].?);
    try std.testing.expectEqual(&l0[6].t, groups[4].weights[0].?);
}

/// ZINC_ATTN_V2 (default on; 0/off/false/no turn it off): the coalesced
/// warp-per-key prefill attention kernels.
fn attnV2FromEnv() bool {
    const e = host_io.getenv("ZINC_ATTN_V2") orelse return true;
    return !(std.mem.eql(u8, e, "0") or std.ascii.eqlIgnoreCase(e, "off") or
        std.ascii.eqlIgnoreCase(e, "false") or std.ascii.eqlIgnoreCase(e, "no"));
}

const SplitPlan = struct { chunk: u32, splits: u32 };

/// Where split-key decode leaves its rows: F32 attention output, or, for one
/// row of Muse, that output gated and packed for the Q8 output projection.
const SplitOutput = union(enum) {
    row: *const CudaBuffer,
    muse_q8: struct { gate: *const CudaBuffer, packed_row: *const CudaBuffer },
};

/// Whether every layer has the same heads, so the kernels and scratch chosen
/// for the global layers serve the sliding ones (Muse; not Gemma).
fn sameHeads(geom: []const LayerGeom) bool {
    for (geom) |g| if (g.head_dim != geom[0].head_dim or g.n_kv_head != geom[0].n_kv_head) return false;
    return true;
}

/// Keys per split block (a multiple of the kernel's 32-key tile) and the
/// number of splits for `n` keys: about `block` keys a block, at most `split_max`.
fn splitPlan(n: u32, block: u32) SplitPlan {
    const want = @max(@as(u32, 1), @min(split_max, ceilDiv(n, block)));
    const chunk = ceilDiv(ceilDiv(n, want), 32) * 32;
    return .{ .chunk = chunk, .splits = ceilDiv(n, chunk) };
}

test "split decode plans cover every key with at most split_max blocks" {
    for ([_]u32{ 1, 31, 32, 255, 256, 257, 16385, 100_000, 131_072, 262_144, 300_000 }) |n| {
        for ([_]u32{ 64, 256 }) |block| {
            const plan = splitPlan(n, block);
            try std.testing.expect(plan.chunk % 32 == 0);
            try std.testing.expect(plan.splits >= 1 and plan.splits <= split_max);
            try std.testing.expect(plan.chunk * plan.splits >= n);
            try std.testing.expect(plan.chunk * (plan.splits - 1) < n);
        }
    }
}

const SwaRing = struct { ring: u32, mirror: bool };

/// Device memory a mirrored ring must leave free beside the KV cache for
/// prefill scratch (a 2,048-token chunk of the 31B takes about 1.3 GiB).
const mirror_reserve: u64 = 1536 * 1024 * 1024;

/// Bytes of every layer's K and V cache for `max_ctx` positions: sliding
/// layers hold `ring`'s rows when it has some, global layers `global_kv`
/// rows (Q8: kv_dim / 32 blocks of 36 bytes).
fn kvCacheBytes(geom: []const LayerGeom, global_kv: kv_storage.Format, ring: SwaRing, max_ctx: u32) u64 {
    var total: u64 = 0;
    for (geom) |g| {
        const rows: u64 = if (g.is_swa and ring.ring != 0) (if (ring.mirror) 2 * @as(u64, ring.ring) else ring.ring) else max_ctx;
        const row_bytes: u64 = if (!g.is_swa and global_kv == .q8) g.kv_dim / 32 * 36 else @as(u64, g.kv_dim) * @sizeOf(f32);
        total += 2 * rows * row_bytes;
    }
    return total;
}

test "Gemma 4 31B's cache at 262,144 positions: Q8 globals and a 1,024-row ring" {
    var geom: [60]LayerGeom = undefined;
    for (&geom, 0..) |*g, i| {
        const global = i % 6 == 5;
        g.* = .{ .is_swa = !global, .head_dim = if (global) 512 else 256, .n_kv_head = if (global) 4 else 16, .q_dim = 0, .kv_dim = if (global) 2048 else 4096, .rope_dim = 0 };
    }
    const gib: u64 = 1024 * 1024 * 1024;
    // Ten global layers in Q8: 11.25 GiB. Fifty rings: 1.5625 GiB plain, 3.125 mirrored.
    try std.testing.expectEqual(gib * 45 / 4 + gib * 25 / 16, kvCacheBytes(&geom, .q8, .{ .ring = 1024, .mirror = false }, 262144));
    try std.testing.expectEqual(gib * 45 / 4 + gib * 25 / 8, kvCacheBytes(&geom, .q8, .{ .ring = 1024, .mirror = true }, 262144));
}

test "past 131,072 positions Gemma 4 takes Q8 only where its F32 cache does not fit the card" {
    const r9700: u64 = 34_208_743_424;
    const plain: SwaRing = .{ .ring = 1024, .mirror = false };
    var g31: [60]LayerGeom = undefined;
    for (&g31, 0..) |*g, i| {
        const global = i % 6 == 5;
        g.* = .{ .is_swa = !global, .head_dim = if (global) 512 else 256, .n_kv_head = if (global) 4 else 16, .q_dim = 0, .kv_dim = if (global) 2048 else 4096, .rope_dim = 0 };
    }
    var g26: [30]LayerGeom = undefined;
    for (&g26, 0..) |*g, i| {
        const global = i % 6 == 5;
        g.* = .{ .is_swa = !global, .head_dim = if (global) 512 else 256, .n_kv_head = if (global) 2 else 8, .q_dim = 0, .kv_dim = if (global) 1024 else 2048, .rope_dim = 0 };
    }
    // The 26B's F32 cache at 262,144 (10.4 GiB) fits beside its weights, as on main.
    try std.testing.expect(native_memory_estimate.gemmaKeepsF32(16_868_236_288, kvCacheBytes(&g26, .f32, plain, 262144), r9700));
    // The 31B's (41.6 GiB) does not: it takes Q8.
    try std.testing.expect(!native_memory_estimate.gemmaKeepsF32(18_307_897_584, kvCacheBytes(&g31, .f32, plain, 262144), r9700));
}

/// The sliding-window ring for a context of `max_ctx` positions: a ring of
/// `window` rows (twice that when mirrored) once the context is longer than
/// the ring's rows; otherwise none, and sliding layers keep full-length caches.
fn swaRingFor(window: u32, max_ctx: u32, enabled: bool, mirror: bool) SwaRing {
    if (!enabled or window == 0) return .{ .ring = 0, .mirror = false };
    const rows = if (mirror) 2 * window else window;
    if (max_ctx <= rows) return .{ .ring = 0, .mirror = false };
    return .{ .ring = window, .mirror = mirror };
}

test "sliding layers keep a ring only when it is shorter than the context" {
    try std.testing.expectEqual(SwaRing{ .ring = 0, .mirror = false }, swaRingFor(1024, 2048, true, true));
    try std.testing.expectEqual(SwaRing{ .ring = 1024, .mirror = true }, swaRingFor(1024, 2049, true, true));
    try std.testing.expectEqual(SwaRing{ .ring = 1024, .mirror = false }, swaRingFor(1024, 1025, true, false));
    try std.testing.expectEqual(SwaRing{ .ring = 0, .mirror = false }, swaRingFor(1024, 262144, false, true));
    try std.testing.expectEqual(SwaRing{ .ring = 0, .mirror = false }, swaRingFor(0, 262144, true, true));
}

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

fn envFlag(name: []const u8, default: bool) bool {
    const value = host_io.getenv(name) orelse return default;
    return envFlagValue(value);
}

fn envFlagValue(value: []const u8) bool {
    return !(std.mem.eql(u8, value, "0") or std.ascii.eqlIgnoreCase(value, "off") or
        std.ascii.eqlIgnoreCase(value, "false") or std.ascii.eqlIgnoreCase(value, "no"));
}

fn envU32(name: []const u8, default: u32) u32 {
    const value = host_io.getenv(name) orelse return default;
    return std.fmt.parseUnsigned(u32, std.mem.trim(u8, value, " \t\r\n"), 10) catch default;
}

/// Effort 26 cycle 1: the fp16 tensor-core dense GEMM is now ON by default for
/// gemma prefill (a real +24% on the RTX 5090, neutral on the 4090). True unless
/// ZINC_BATCHED_TC is explicitly off (0/off/false/no) — the A/B kill-switch back
/// to the f32 register-tiled GEMM. Mirrors batchedPrefillDefaultOn's parsing.
fn tcDefaultOn() bool {
    const v = host_io.getenv("ZINC_BATCHED_TC") orelse return true;
    return !(std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "off") or
        std.ascii.eqlIgnoreCase(v, "false") or std.ascii.eqlIgnoreCase(v, "no"));
}

/// T2: the single-launch grouped Tensor-core MoE-expert GEMM (the gemma-MoE
/// routed gate/up experts) is DEFAULT-ON for prefill (validated +18% on the
/// 4090 / gemma-26b @T=1037, token-correct), T-gated by `moe_tc_min_t` so short
/// prompts keep the proven `dmmv_*_experts_batched` matvec. True unless
/// ZINC_MOE_TC is explicitly off (0/off/false/no) — the A/B kill-switch back to
/// the matvec experts. Mirrors batchedPrefillDefaultOn's parsing.
fn moeTcDefaultOn() bool {
    const v = host_io.getenv("ZINC_MOE_TC") orelse return true;
    return !(std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "off") or
        std.ascii.eqlIgnoreCase(v, "false") or std.ascii.eqlIgnoreCase(v, "no"));
}

/// T2: true only when ZINC_MOE_TC is set to an EXPLICIT truthy value — then the
/// grouped TC experts run at ANY T (the `moe_tc_min_t` gate is bypassed). This
/// is the testing/force lever: `ZINC_MOE_TC=1 validate_catalog` exercises the TC
/// path even with the short catalog prompt. With the env unset the path is
/// default-on but gated (long prompts only); with a falsy value it is off.
fn moeTcForced() bool {
    const v = host_io.getenv("ZINC_MOE_TC") orelse return false;
    return !(std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "off") or
        std.ascii.eqlIgnoreCase(v, "false") or std.ascii.eqlIgnoreCase(v, "no"));
}

// Effort 28: the B==1 decodeBatch matvec fast path is default-ON (opt out
// ZINC_BATCH_B1_MATVEC=0/off/false/no). When a decode step batches just one
// sequence — every per-token prefill, and any single-client decode — the
// 64×64-tiled TC GEMM processes one row and wastes the tile, so routing those
// projections to the tuned `dmmv` matvec (the same kernel `decodeStep` uses)
// recovers the ~4× per-stream gap. Token-identical to the production decode
// matvec; argmax-identical to the batched-GEMM form (the BATCH_GATE tolerance).
fn b1MatvecOn() bool {
    const v = host_io.getenv("ZINC_BATCH_B1_MATVEC") orelse return true;
    return !(std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "off") or
        std.ascii.eqlIgnoreCase(v, "false") or std.ascii.eqlIgnoreCase(v, "no"));
}

// Effort 28: the small-B (2..8) token-batch matvec (`*_btok`) is now DEFAULT-ON
// (opt out with ZINC_BATCH_MROW=0/off/false/no). Same env knob as the qwen
// `decodeBatch` port. Flipped 2026-06-15 after the clean-window head-to-head gate:
// mrow ON
// clean-beats mrow OFF at every batched B (4.14×/2.83×/2.29× at B=2/4/8), no
// regression at B=1. The batched mrow-ON path is token-identical to N-serial
// (proven every cycle), so the flip just makes the validated-better path the
// serving default; serial decodeStep/prefill never sets decode_mrow → catalog
// correctness is unaffected by construction.
fn mrowMatvecOn() bool {
    const v = host_io.getenv("ZINC_BATCH_MROW") orelse return true;
    return !(std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "off") or
        std.ascii.eqlIgnoreCase(v, "false") or std.ascii.eqlIgnoreCase(v, "no"));
}

// Effort 26 cycle 9: the cuBLAS dense Q4_K prefill GEMM is default-ON (opt out
// ZINC_BATCHED_CUBLAS=0/off/false/no). It is +76% on gemma-31b dense prefill at
// T=512 (the effort's #1 gap row) and neutral on gemma-26b (whose FLOPs are in
// the experts, not the small dense attn-proj GEMMs cuBLAS touches). The win is
// T-dependent (the full-weight dequant→fp16 round-trip is a fixed cost amortized
// over T tokens): +76% @T=512, +15% @T=128, break-even @T=64 — so the dispatch
// gates cuBLAS on T >= cublas_min_t (128) and falls back to the proven gemm_q4k_tc
// path for short prompts. qwen (no batched gemma path) and all decode are
// untouched (prefill-only path).
fn cublasDefaultOn() bool {
    const v = host_io.getenv("ZINC_BATCHED_CUBLAS") orelse return true;
    return !(std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "off") or
        std.ascii.eqlIgnoreCase(v, "false") or std.ascii.eqlIgnoreCase(v, "no"));
}

/// Bytes for one expert's [rows × cols] slice in a stacked/fused MoE weight
/// tensor. cols is the quantized (contiguous) dim; rows is the number of output
/// rows. Matches the layout the dmmv kernels expect (a_offset in bytes).
fn expertSliceBytes(q: gguf.GGMLType, rows: u32, cols: u32) u32 {
    return rows * (cols / q.blockSize()) * q.bytesPerBlock();
}

fn readArchU32(gf: *const gguf.GGUFFile, arch: []const u8, suffix: []const u8) ?u32 {
    var buf: [128]u8 = undefined;
    const key = std.fmt.bufPrint(&buf, "{s}.{s}", .{ arch, suffix }) catch return null;
    return gf.getU32(key);
}

/// Read a per-layer u32 metadata array (e.g. head_count_kv). Falls back to a
/// scalar key (broadcast) if the value is not stored as an array.
fn readU32Array(allocator: std.mem.Allocator, gf: *const gguf.GGUFFile, arch: []const u8, suffix: []const u8, n: u32) ![]u32 {
    const out = try allocator.alloc(u32, n);
    errdefer allocator.free(out);
    var buf: [128]u8 = undefined;
    const key = std.fmt.bufPrint(&buf, "{s}.{s}", .{ arch, suffix }) catch return error.KeyFormat;
    if (gf.metadata.get(key)) |val| {
        switch (val) {
            .array => |arr| {
                for (0..n) |i| out[i] = if (i < arr.len) (arr[i].asU32() orelse 0) else 0;
                return out;
            },
            else => {
                const scalar = val.asU32() orelse 0;
                for (out) |*v| v.* = scalar;
                return out;
            },
        }
    }
    return error.MissingArray;
}

/// Read a per-layer bool metadata array (e.g. sliding_window_pattern).
fn readBoolArray(allocator: std.mem.Allocator, gf: *const gguf.GGUFFile, arch: []const u8, suffix: []const u8, n: u32) ![]bool {
    const out = try allocator.alloc(bool, n);
    errdefer allocator.free(out);
    var buf: [128]u8 = undefined;
    const key = std.fmt.bufPrint(&buf, "{s}.{s}", .{ arch, suffix }) catch return error.KeyFormat;
    if (gf.metadata.get(key)) |val| {
        switch (val) {
            .array => |arr| {
                for (0..n) |i| out[i] = if (i < arr.len) (arr[i].asBool() orelse false) else false;
                return out;
            },
            else => return error.MissingArray,
        }
    }
    return error.MissingArray;
}
