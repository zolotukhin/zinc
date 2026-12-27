//! Shared ROCm/CUDA Qwen forward pass for dense, MoE and hybrid-SSM models.
//!
//! Orchestrates the native device/buffer/pipeline/command modules through their
//! shared C ABI: AMD HIP kernels on ROCm or NVIDIA NVRTC kernels on CUDA. Weights
//! retain their GGUF quantization (Q4_K/Q5_K/Q6_K/Q8_0 blocks) during upload via
//! loader_cuda and are dequantized inside the matrix-vector kernels.
//!
//! Layer schedule (qwen35, full_attention_interval=4): layer L is full attention
//! when ((L+1) % 4 == 0) → L in {3,7,11,15,19,23,27,31}; the other 24 layers are
//! gated-delta-net SSM. Every layer is followed by a SwiGLU FFN block.
//!
//! @section Inference Runtime
const std = @import("std");
const host_io = @import("host_io");
const build_options = @import("build_options");
const buffer = @import("../cuda/buffer.zig");
const cuda_device = @import("../cuda/device.zig");
const pipeline = @import("../cuda/pipeline.zig");
const command = @import("../cuda/command.zig");
const shim = @import("../cuda/c.zig").shim;
const gguf = @import("../model/gguf.zig");
const loader = @import("../model/loader_cuda.zig");

const log = std.log.scoped(.cuda_fwd);
const CudaBuffer = buffer.CudaBuffer;
const CudaPipeline = pipeline.CudaPipeline;
const LoadedTensor = loader.LoadedTensor;
/// The Level Zero bring-up compiles kernels.cu's HIP dialect for Intel
/// (ZINC_ROCM plus ZINC_INTEL), so it follows the ROCm kernel choices below.
/// `is_level_zero` marks where it cannot: the gfx12 WMMA GEMMs are not in its
/// module, so prefill dequantizes to f16 for the shim's GEMM instead, MoE
/// experts stay on the matvecs, and MTP is off by default until its verify
/// kernels are validated on Intel.
const is_level_zero = std.mem.eql(u8, build_options.backend, "level_zero");
const is_rocm = std.mem.eql(u8, build_options.backend, "rocm") or is_level_zero;
const bounded_prefill = @import("bounded_prefill.zig");
// The prefill batches whose scratch native_memory_estimate plans for: the
// default chunk, and the reduced-memory placement's smaller one.
const host_memory = @import("../gpu/host_memory.zig");
const native_memory_estimate = @import("../gpu/native_memory_estimate.zig");
const rocm_memory_chunk = native_memory_estimate.hybrid_host_embedding_chunk;
// Kept as one constant because all decode call sites must use the same launch
// geometry; the dequantizing matvec is measured fastest with two wave32 warps.
const dmmv_fast_block: u32 = 64;

/// The CUDA kernel library, bundled into the binary and NVRTC-compiled on load.
const KERNELS_CU = @import("cuda_kernels.zig").source;
const launch_sizes = @import("launch_sizes.zig");
const kv_storage = @import("kv_storage.zig");
const paged_rows = @import("paged_rows.zig");
const prefill_policy = @import("prefill_policy.zig");
const mtp_draft_vocab = @import("mtp_draft_vocab.zig");
const slot_pool = @import("slot_pool.zig");
const slot_rings = @import("slot_rings.zig");
const tokenizer = @import("../model/tokenizer.zig");
const qwen4_cuda = @import("qwen4_cuda.zig");
const host_parallel = @import("host_parallel.zig");
const prompt_lookup = @import("prompt_lookup.zig");
const prompt_memory = @import("prompt_memory.zig");
const prompt_store = @import("prompt_store.zig");
const qwen4_draft_count = @import("qwen4_draft_count.zig");
const qwen4_dflash = @import("qwen4_dflash.zig");
const qwen4_pictures = @import("qwen4_pictures.zig");
const isPicture = @import("prompt_pictures.zig").isPicture;
const candidate_sampler = @import("candidate_sampler.zig");

// ---- kernel push-constant structs (must byte-match kernels.cu) --------------
const RmsPush = extern struct { N: u32, eps: f32 };
const RmsQ8Push = extern struct { N: u32, eps: f32, T: u32 };
const DmmvPush = extern struct {
    M: u32,
    K: u32,
    a_offset: u32 = 0,
    x_offset: u32 = 0,
    y_offset: u32 = 0,
    acc_mode: u32 = 0,
};
const DmmvPairPush = extern struct { M0: u32, M1: u32, K: u32, pair_reduce: u32 = 0 };
const RopePush = extern struct {
    stride: u32,
    rope_dim: u32,
    n_heads: u32,
    position: u32,
    freq_base_bits: u32,
    attn_scale_bits: u32,
};
const AttnPush = extern struct {
    head_dim: u32,
    n_heads: u32,
    n_kv_heads: u32,
    seq_len: u32,
    attn_scale_bits: u32,
    sink_offset: u32,
};
const KvWritePush = extern struct { kv_dim: u32, dst_offset: u32 };
const Q8BlasPush = extern struct { hd: u32, heads: u32, kv_heads: u32, rows: u32, scale: u32, sink: u32, base: u32, start: u32, keys: u32 };
const QsaBlasPush = extern struct { b: Q8BlasPush, words: u32, kpool: u32, n_top: u32 };
/// Wave-per-row MoE decode kernels (byte-matches `ExpertsWavePush` in kernels.cu).
const ExpertsWavePush = extern struct { M: u32, K: u32, slice_a: u32, slice_b: u32, n_used: u32, sh_rows: u32 };
const ExpertsWaveWarmPush = extern struct { p: ExpertsWavePush, slice_down: u32 };
/// Byte-match `ExpertCachePush` and `ExpertFetchPush` in kernels.cu.
const ExpertCachePush = extern struct { first: u32, prev: u32, n_experts: u32, n_used: u32, T: u32, tick: u32, base: u32, vram: u32, tiles: u32, grouped: u32 = 0 };
const ExpertFetchPush = extern struct { gate: u32, up: u32, down: u32, base: u32 };

const no_buffer = CudaBuffer{ .handle = null, .size = 0 };

/// Which experts of the model's ExpertPool are in VRAM, on the device: the
/// expert_cache_* kernels read and move them within the stream, and the host
/// never waits for them.
const ExpertSlots = struct {
    slot: CudaBuffer = no_buffer, // [experts] u32: the pool's place to read each at
    owner: CudaBuffer = no_buffer, // [slots] u32: the expert in each VRAM slot
    stamp: CudaBuffer = no_buffer, // [slots] u32: the last token that used it
    plan: CudaBuffer = no_buffer, // [1 + 2 * plan_max] u32: what to copy
    ahead: CudaBuffer = no_buffer, // the same for the next layer of a span (fetchLayerAhead)
    vram: [3]CudaBuffer = @splat(no_buffer), // the pool's tensors from the first VRAM slot on
    /// The first token of the pass being recorded, and of the next one.
    tick: u32 = 0,
    next_tick: u32 = 1,
    /// Device memory for the slots and for the K/V rows that a longer
    /// conversation takes from them (slotsBeside), and the most slots to make.
    room: u64,
    most: u32,
    /// The slots a span lends to its waiting chunks.
    lent: u32,
    /// Long prompts run layer by layer (prefillSpan); ZINC_EXPERT_SPANS=0:
    /// chunk by chunk.
    spans: bool = true,
    /// The last launch copies the down weights that the launch after the next
    /// one reads.
    down_beside: bool = false,
    /// A span is running: it sets `tick`, and has lent some slots out.
    in_span: bool = false,
    /// Workgroups of a fetch beside other launches: just enough outstanding
    /// reads to fill the bus. More hold up the memory reads of what runs
    /// beside it: on a 7 GB/s link, 8 copied as fast as 64 and cost a VRAM copy
    /// 7% of its time instead of 100%.
    beside_groups: u32 = 8,

    /// The most chunks of a span. A layer's fetch takes about as long as five
    /// chunks' compute on a PCIe 4.0 x4 link; from there on more of them only
    /// save the first layer's.
    const span_max = 10;
    /// Between two spans other requests write a little of their replies. With
    /// this many chunks that takes less than a second, and a layer's compute
    /// still hides most of its fetch.
    const span_among = 3;

    /// The most experts one plan lists: a layer's.
    const plan_max = 256;

    /// Device memory the slots leave: what loads with the first prompt, such
    /// as hipBLASLt's kernels (0.24 GiB on an RX 9070 XT), and room for other
    /// programs to grow.
    const headroom: u64 = 512 * 1024 * 1024;

    fn deinit(self: *ExpertSlots) void {
        inline for (.{ &self.slot, &self.owner, &self.stamp, &self.plan, &self.ahead, &self.vram[0], &self.vram[1], &self.vram[2] }) |b| buffer.freeBuffer(b);
    }
};
// FITQ routed experts (fitq_* kernels): t0 offsets the caller's token rows.
const FitqRotPush = extern struct { K: u32, b: u32, sign_off: u32, t0: u32 };
const FitqGuPush = extern struct { N: u32, K: u32, n_used: u32, sh_rows: u32, t0: u32, ks: u32 };
const FitqPrepPush = extern struct { N_gu: u32, K_dn: u32, n_used: u32, b_out: u32, b_in: u32, t0: u32 };
const FitqDownPush = extern struct { N: u32, K: u32, n_used: u32, sh_K: u32, t0: u32, ks: u32 };
const FitqSumPush = extern struct { N: u32, n_used: u32, b: u32, has_sh: u32, t0: u32 };
const FitqGroupPush = extern struct { N: u32, K: u32, n_used: u32, per_route: u32, down: u32 };
const ExpertsGroupPush = extern struct { M: u32, K: u32, slice_a: u32, slice_b: u32, n_used: u32, sh_rows: u32, T: u32 };
/// Byte-matches `RouterTopkPush` in kernels.cu.
const RouterTopkPush = extern struct { n_experts: u32, K: u32, k: u32, group_t: u32 = 0 };
/// Byte-matches `Bf16ExactPush` in kernels.cu.
const Bf16ExactPush = extern struct { n: u32 };
/// Byte-matches `DmmvWaitPush` in kernels.cu.
const DmmvWaitPush = extern struct { p: DmmvPush, target: u32 };
/// Byte-matches `RouterGuPush` in kernels.cu.
const RouterGuPush = extern struct { r: RouterTopkPush, g: ExpertsWaveWarmPush, r_blocks: u32, ticket_base: u32, done_target: u32 };
/// Byte-matches `RouterGuDownPush` in kernels.cu.
const RouterGuDownPush = extern struct { f: RouterGuPush, d: ExpertsWavePush, gu_blocks: u32, gu_target: u32 };
/// Byte-matches `DmmvMultiPush` in kernels.cu; types: 0 = Q8_0, 1 = BF16.
const DmmvMultiPush = extern struct { K: u32, rows: [4]u32, types: [4]u32 };
/// Byte-matches `DmmvMultiWaitPush` in kernels.cu.
const DmmvMultiWaitPush = extern struct { p: DmmvMultiPush, target: u32 };
/// Byte-matches `DmmvChainPush` in kernels.cu: a slot pass's B-row Q8_0
/// projection that waits for `target` first (chain_wait) and/or counts its
/// blocks done at the end (chain_signal).
const DmmvChainPush = extern struct { p: DmmvPush, target: u32, flags: u32 };
/// dmmv_multi4_btok8_p's push: the multi4 job, and chain_wait /
/// chain_signal in `flags` with the wait's `target`, as DmmvChainPush.
const DmmvMultiPPush = extern struct { p: DmmvMultiPush, target: u32, flags: u32 };
/// ZINC_CHAIN_WAIT and ZINC_CHAIN_SIGNAL in kernels.cu.
const chain_wait: u32 = 1;
const chain_signal: u32 = 2;
/// The blocks of qwen4_rows.cu's and qwen4_wide_rows.cu's routers, and the rows
/// of a block of their output and expert down projections.
const rows_router_blocks: u32 = 16;
const rows_out_rows: u32 = 32;
const rows_wide_out_rows: u32 = 16;
const rows_down_rows: u32 = 16;
/// chain_buf's words. Behind the counters, words 64 on are where
/// qwen4_wide_rows.cu's mixers note which processors a launch has reached: 256
/// for the token mixers and 256 for the others.
const chain_words = 64 + 2 * 256;

/// The blocks of qwen4_rows.cu's and qwen4_wide_rows.cu's input projections, 32
/// rows of a Q8_0 matrix or 16 of a BF16 one each; null where the matrices do
/// not divide so.
fn rowsInputBlocks(mp: DmmvMultiPush) ?u32 {
    if (mp.K != 2048) return null;
    var blocks: u32 = 0;
    for (mp.rows, mp.types) |rows, kind| {
        const each: u32 = if (kind == 0) 32 else 16;
        if (rows % each != 0) return null;
        blocks += rows / each;
    }
    return blocks;
}
/// The most rows at which a slot pass's mixer launch goes early beside its
/// block output's producer (ForwardCuda.slotEarlyHc). On the R9700 (Qwen4
/// 35B-A3B, server path) the early launch gained 0.3-0.8% at 2..7 rows and
/// lost 1.4% at 8.
const slot_early_hc_max_rows: u32 = 7;
/// Byte-matches `RouterTopkWaitPush` in kernels.cu.
const RouterTopkWaitPush = extern struct { r: RouterTopkPush, target: u32 };
/// Where a launch whose blocks count themselves done was recorded, and what
/// they write (see ForwardCuda.chain_live). `seq` is command.dispatch_seq
/// right after it and `target` the running total with its blocks: a slot
/// pass's consumer, perhaps in the next command (on ROCm the same stream),
/// goes early only when nothing was launched or copied in between
/// (ForwardCuda.chainLiveNext).
pub const ChainLive = struct { cmd: ?*anyopaque, count: u32, out: *const CudaBuffer, seq: u64 = 0, target: u32 = 0 };
const AttnSplitPush = extern struct {
    head_dim: u32,
    n_heads: u32,
    n_kv_heads: u32,
    seq_len: u32,
    attn_scale_bits: u32,
    sink_offset: u32,
    chunk: u32,
    splits: u32,
    /// Nonzero for rows of consecutive queries: each row splits its keys as
    /// decode would (see attention_split in kernels.cu).
    row_block_keys: u32 = 0,
    row_max_splits: u32 = 0,
    /// The launch's first row; row r of a QSA launch reads its key list at
    /// list_stride * r.
    row0: u32 = 0,
    list_stride: u32 = 0,
};
/// attention_split_list_rows' push (byte-match kernels.cu): the split for
/// every row, then each slot's cache `kv_stride` bytes apart and the rows.
const AttnSplitRowsPush = extern struct { a: AttnSplitPush, kv_stride: u32, t: qwen4_cuda.SlotRows };
/// naive_attention_rows' push: decode's attention push, each slot's cache
/// bytes, and the rows.
const AttnRowsPush = extern struct { a: AttnPush, kv_stride: u32, t: qwen4_cuda.SlotRows };
/// Most rows of a verify that attend with decode's kernels (the verifies
/// that record per-row state).
const verify_attn_max_rows: u32 = 8;
comptime {
    // A verify's QSA rows read the key lists qsaDispatch writes for them.
    std.debug.assert(verify_attn_max_rows <= qwen4_cuda.Qsa.list_rows);
    // The slot rows keep their slots and row indices in u32 masks.
    std.debug.assert(kv_storage.qwen4_max_slots <= 32 and verify_attn_max_rows <= 32);
}
// Split decode attention's sizes and a verify's row plan live in
// launch_sizes.zig, where the host tests cover them.
const attnSplits = launch_sizes.attnSplits;
const attn_max_splits = launch_sizes.attn_max_splits;
const attn_split_min_keys = launch_sizes.attn_split_min_keys;
const attn_split_block_keys = launch_sizes.attn_split_block_keys;
const ConvPush = extern struct {
    conv_channels: u32,
    d_conv: u32,
    kernel_is_f16: u32,
    state_offset: u32,
};
/// ssm_decode_fused (kernels.cu SsmDecodeFusedPush).
const SsmDecodeFusedPush = extern struct {
    conv_channels: u32,
    d_conv: u32,
    kernel_is_f16: u32,
    state_offset: u32,
    dt_rank: u32,
    d_inner: u32,
    d_state: u32,
    n_group: u32,
    ssm_a_is_f16: u32,
    dt_bias_is_f16: u32,
    gn_flags: u32,
    n_tok: u32,
};
/// Byte-matches `SsmRollbackPush` in kernels.cu (ssm_state_rollback).
const SsmRollbackPush = extern struct { n_group: u32, n_tok: u32 };
/// Byte-matches `SsmReplayFusedPush` in kernels.cu (ssm_decode_fused_pp_replay).
const SsmReplayFusedPush = extern struct { base: SsmDecodeFusedPush, n_replay: u32 };
/// Byte-matches `SsmPpWaitPush` in kernels.cu (ssm_decode_fused_pp_wait).
const SsmPpWaitPush = extern struct { base: SsmDecodeFusedPush, n_replay: u32, target: u32 };
/// Floats of one token's update vectors from ssm_decode_fused_pp
/// (zinc_ssm_vec_stride in kernels.cu): the group's normalized K, each
/// head column's d, each head's decay.
fn ssmVecStride(n_group: u32) u32 {
    return 3 * n_group * 128 + 2 * n_group;
}
/// ssm_decode_fused_rows' push (byte-match kernels.cu): decode's push for the
/// layer, then where each row's slot keeps its state, in floats per slot, and
/// each row's slot and conv offset.
const SsmDecodeRowsPush = extern struct {
    base: SsmDecodeFusedPush,
    conv_stride: u32,
    state_stride: u32,
    slot: [ssm_rows_max]u32,
    offset: [ssm_rows_max]u32,
};
/// ZINC_SSM_ROWS_MAX in kernels.cu.
const ssm_rows_max = 8;
/// Byte-matches `SsmRowsChainPush` in kernels.cu: ssm_decode_fused_rows_nt's
/// push and, for its _wait forms, the producers' total to wait for.
const SsmRowsChainPush = extern struct { r: SsmDecodeRowsPush, target: u32 };
/// Byte-matches `SsmSlotRowsPush` in kernels.cu (ssm_decode_slot_rows): decode's
/// push for the layer, the sizes of a slot's regions, the producers' total to
/// wait for, and each entry's slot, first row of the pass, position and
/// slot_rings.Step.flags.
const SsmSlotRowsPush = extern struct {
    base: SsmDecodeFusedPush,
    state_stride: u32,
    conv_rows: u32 = slot_rings.conv_rows,
    vec_rows: u32 = slot_rings.vec_rows,
    target: u32 = 0,
    slot: [ssm_rows_max]u32 = @splat(0),
    row: [ssm_rows_max]u32 = @splat(0),
    pos: [ssm_rows_max]u32 = @splat(0),
    flags: [ssm_rows_max]u32 = @splat(0),
};
/// Byte-matches `SsmSlotHomePush` in kernels.cu (ssm_slot_rows_home).
const SsmSlotHomePush = extern struct {
    conv_channels: u32,
    n_group: u32,
    conv_rows: u32 = slot_rings.conv_rows,
    vec_rows: u32 = slot_rings.vec_rows,
    pos: u32,
    n_replay: u32,
    home_taps: u32,
    home_first: u32,
};

/// Most tokens one ssm_decode_fused launch scans (a speculative verify). Its
/// 16 blocks scan one token after another, so prefill keeps the wide kernels.
/// ssm_decode_fused_history keeps the state after all but the last of them.
const ssm_fused_max_tok: u32 = 8;
comptime {
    std.debug.assert(ssm_fused_max_tok - 1 <= spec_history_rows); // the kernel's history rows
}

const ConvPreparePush = extern struct {
    conv_channels: u32,
    d_conv: u32,
    kernel_is_f16: u32,
    state_offset: u32,
    dt_rank: u32,
    d_inner: u32,
    d_state: u32,
    n_group: u32,
    ssm_a_is_f16: u32,
    dt_bias_is_f16: u32,
};
const DeltaNetPush = extern struct {
    d_inner: u32,
    dt_rank: u32,
    head_v_dim: u32,
    d_state: u32,
    n_group: u32,
    ssm_a_is_f16: u32,
    dt_bias_is_f16: u32,
    has_dt_bias: u32,
    has_ssm_a: u32,
    n_tok: u32,
    conv_stride_tok: u32,
    ab_stride_tok: u32,
    y_stride_tok: u32,
    preprocessed: u32,
};

const DeltaNetWarpPush = extern struct {
    dt_rank: u32,
    head_v_dim: u32,
    d_state: u32,
    n_group: u32,
    ssm_a_is_f16: u32,
    dt_bias_is_f16: u32,
    has_dt_bias: u32,
    has_ssm_a: u32,
    n_tok: u32,
    conv_stride_tok: u32,
    ab_stride_tok: u32,
    y_stride_tok: u32,
};
const DeltaNetPreparePush = extern struct {
    dt_rank: u32,
    d_state: u32,
    n_group: u32,
    ssm_a_is_f16: u32,
    dt_bias_is_f16: u32,
    has_dt_bias: u32,
    has_ssm_a: u32,
    n_tok: u32,
    conv_stride_tok: u32,
    ab_stride_tok: u32,
};
const DeltaNetColWarpPush = extern struct {
    dt_rank: u32,
    head_v_dim: u32,
    d_state: u32,
    n_group: u32,
    n_tok: u32,
    conv_stride_tok: u32,
    ab_stride_tok: u32,
    y_stride_tok: u32,
    fast_reduce: u32,
};
const DeltaNetChunkedPush = extern struct {
    dt_rank: u32,
    head_v_dim: u32,
    d_state: u32,
    n_group: u32,
    ssm_a_is_f16: u32,
    dt_bias_is_f16: u32,
    has_dt_bias: u32,
    has_ssm_a: u32,
    n_tok: u32,
    conv_stride_tok: u32,
    ab_stride_tok: u32,
    y_stride_tok: u32,
};
const GatedNormPush = extern struct {
    d_inner: u32,
    dt_rank: u32,
    head_v_dim: u32,
    d_state: u32,
    /// Bit 0: per-head norm weight. Bit 1: sigmoid output gate (Qwen4).
    flags: u32,
};
// Effort 28 4c-2b: batched-decode SSM-inner kernels (byte-match kernels.cu).
const ConvSeqPush = extern struct {
    conv_channels: u32,
    d_conv: u32,
    kernel_is_f16: u32,
    conv_state_len: u32,
};
const GatedNormSeqPush = extern struct {
    d_inner: u32,
    dt_rank: u32,
    head_v_dim: u32,
    d_state: u32,
    /// Bit 0: per-head norm weight. Bit 1: sigmoid output gate (Qwen4).
    flags: u32,
};
const DeltaNetSeqPush = extern struct {
    d_inner: u32,
    dt_rank: u32,
    head_v_dim: u32,
    d_state: u32,
    n_group: u32,
    ssm_a_is_f16: u32,
    dt_bias_is_f16: u32,
    has_dt_bias: u32,
    has_ssm_a: u32,
    conv_stride_tok: u32,
    ab_stride_tok: u32,
    y_stride_tok: u32,
    ssm_state_len: u32,
};
const SwigluPush = extern struct { N: u32 };
const SigmoidMulPush = extern struct { N: u32 };
const DeintPush = extern struct { head_dim: u32, n_head: u32 };
const QwenQkvPush = extern struct {
    head_dim: u32,
    eps: f32,
    rope_dim: u32,
    n_head: u32,
    n_kv_head: u32,
    position: u32,
    kv_offset: u32,
};
/// qwen_norm_rope_qkv_q8's push (byte-match kernels.cu).
const QwenQkvQ8Push = extern struct { head_dim: u32, eps: f32, rope_dim: u32, n_head: u32, n_kv_head: u32, position: u32, shift: u32 = 0 };
/// qwen_norm_rope_qkv_rows' and qwen_norm_rope_qkv_q8_rows' pushes: Qwen4's
/// slot rows' front-end, each row at its slot's cache, kv_stride bytes apart.
const QwenQkvRowsPush = extern struct { pc: QwenQkvPush, kv_stride: u32, t: qwen4_cuda.SlotRows };
const QwenQkvQ8RowsPush = extern struct { pc: QwenQkvQ8Push, kv_stride: u32, t: qwen4_cuda.SlotRows };
// Effort 28 4c-2: fused batched-decode attn front-end (byte-match kernels.cu).
const QwenQkvSeqPush = extern struct {
    head_dim: u32,
    eps: f32,
    rope_dim: u32,
    n_head: u32,
    n_kv_head: u32,
    slot_ctx: u32,
};
const AttnSlotPush = extern struct {
    head_dim: u32,
    n_heads: u32,
    n_kv_heads: u32,
    slot_ctx: u32,
    attn_scale_bits: u32,
    sink_offset: u32,
};
// Effort 28 4c: batched GEMM push (must byte-match `struct GemmPush` in kernels.cu).
// Output Y is token-major [T, M]; offsets are in BYTES; acc_mode 1 => Y += .
const SplitKPush = extern struct { M: u32, K: u32, T: u32, kchunk: u32 };
const SplitF16Push = extern struct { N: u32, lo_offset: u32 };
const SplitKReducePush = extern struct { n: u32, parts: u32 };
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
const ArgmaxPush = extern struct { N: u32 };
const ArgmaxV2Push = extern struct { N: u32, partials: u32 };
const LmQ4Push = extern struct { V: u32, K: u32, T: u32 };
const LmQ4FinalPush = extern struct { nb: u32 };

/// Exact greedy LM head through a 4-bit copy of a Q8_0 head (lmq4_* in
/// kernels.cu): the copy scores every row, and only rows within the error
/// bound of the best are rescored with the Q8_0 head's own arithmetic, so the
/// argmax is the full head's. `keys` and `done` are launch counters the last
/// pass-1 block clears.
const LmQ4 = struct {
    nib: CudaBuffer, // [ceil(vocab / 32)][K / 32][32] uint4: 32 nibbles per block
    sc: CudaBuffer, // same layout, (d, m) f16 pairs
    rowce: CudaBuffer, // [vocab rounded up to 32] float2 error-bound coefficients
    thr: CudaBuffer, // [lmq4_max_t][4] f32: threshold logit, |h|_2, |h|_1
    part: CudaBuffer, // [lmq4_max_t][blocks][2] pass-2 partial maxima
    keys: CudaBuffer, // [lmq4_max_t] u64
    done: CudaBuffer, // u32

    fn deinit(self: *LmQ4) void {
        inline for (.{ &self.nib, &self.sc, &self.rowce, &self.thr, &self.part, &self.keys, &self.done }) |b| buffer.freeBuffer(b);
    }
};
const lmq4_max_t: u32 = 8;
/// Byte-match LmQ2Push in kernels.cu; `rows` is the copy's, `V` or more.
const LmQ2Push = extern struct { V: u32, T: u32, flags: u32, target: u32 = 0, rows: u32 };
const lmq2_keep: u32 = 1; // ZINC_LMQ2_KEEP: pass 1 stores the scores beside their bounds
const lmq2_chain: u32 = 2; // ZINC_LMQ2_CHAIN: the launch counts itself done, or starts early and waits
/// The most blocks of a pass 2 launch: about as many as the card runs at once.
const lmq2_pass2_max_blocks: u32 = 256;

/// The same head through a 2-bit copy (lmq2_* in kernels.cu), which reads
/// under half the 4-bit one's bytes for a token. The 4-bit copy's error bound
/// always holds, this one but for a chance of 6e-16 a token.
const LmQ2 = struct {
    codes: CudaBuffer, // [ceil(vocab / 32)] groups of 32 rows: scales, norms and 2-bit codes
    fine: CudaBuffer, // two more bits a weight, for the rows the first two leave in reach
    input: CudaBuffer, // [lmq4_max_t] the rows of x in 8 bits, with their block sums
    est: CudaBuffer, // [lmq4_max_t][vocab] f32 scores without their bound, for sampling
    thr: CudaBuffer, // [lmq4_max_t][4] f32: threshold logit
    keys: CudaBuffer, // [lmq4_max_t] u64
    done: CudaBuffer, // two u32: blocks of pass 1 and of pass 2 that are done

    // Sizes in kernels.cu: ZINC_LMQ2_GROUP words a group, a row's second
    // layer (32 blocks of a uint4 and a byte), and LmQ2Input.
    const n_embd = 2048;
    const group_bytes = (64 + 4 * 32 * 4 + 32 * 32 * 4) * 4;
    const fine_bytes = 32 * 16 + 32;
    const input_bytes = n_embd + 32 * 16 + 64;

    fn deinit(self: *LmQ2) void {
        inline for (.{ &self.codes, &self.fine, &self.input, &self.est, &self.thr, &self.keys, &self.done }) |b| buffer.freeBuffer(b);
    }
};
/// Rows lmq4_sample_top keeps per 256-row group (ZINC_LMQ4_TOP_J in kernels.cu).
const lmq4_top_j: u32 = 4;
const LmQ4SamplePush = extern struct { V: u32, K: u32, T: u32, k: u32, cap: u32, margin: f32, anchor: u32 };
/// lmq4_sample_tau_rows / lmq4_sample_select_rows: each row's k, anchor and
/// margin; k = 0 marks a row that decodes greedily (byte-match kernels.cu).
const LmQ4SampleRowsPush = extern struct {
    V: u32,
    K: u32,
    T: u32,
    cap: u32,
    k: [lmq4_max_t]u32 = @splat(0),
    anchor: [lmq4_max_t]u32 = @splat(0),
    margin: [lmq4_max_t]f32 = @splat(0),
};
/// Candidates listed per sampled token: the exact top k within the margin
/// (k <= 128 plus the tokens a repetition penalty has seen), and ties.
const lmq4_sample_cap: u32 = 2048;

/// Sampling through the head's copy (lmq4_sample_* in kernels.cu): candidate
/// lists for up to one verify's rows, and their pinned host copies. Built on
/// the first sampled request.
const LmQ4Sample = struct {
    gmax: CudaBuffer, // [lmq4_max_t][ceil(vocab / 256)][lmq4_top_j] f32, reused per launch
    garg: CudaBuffer, // [lmq4_max_t][ceil(vocab / 256)][lmq4_top_j] u32, the row behind each
    tau: CudaBuffer, // [mtp_max_verify] f32 thresholds
    count: CudaBuffer, // [mtp_max_verify] u32 rows rescored exactly
    all: CudaBuffer, // [lmq4_max_t][vocab] (f32 logit, u32 row), reused per launch
    listed: CudaBuffer, // [mtp_max_verify] u32 rows listed, past the cap too
    cand: CudaBuffer, // [mtp_max_verify][lmq4_sample_cap] (f32 logit, u32 row)
    host_count: []u32,
    host_listed: []u32,
    host_cand: []candidate_sampler.Candidate,
    /// The full head's logits for a token whose list overflowed, as candidates.
    host_full: []f32 = &.{},
    full: []candidate_sampler.Candidate = &.{},
    /// ZINC_SAMPLE_CHECK=1: compare every list with the full head.
    check: bool = false,

    fn deinit(self: *LmQ4Sample, allocator: std.mem.Allocator) void {
        inline for (.{ &self.gmax, &self.garg, &self.tau, &self.count, &self.all, &self.listed, &self.cand }) |b| buffer.freeBuffer(b);
        buffer.freeHost(self.host_count);
        buffer.freeHost(self.host_listed);
        buffer.freeHost(self.host_cand);
        if (self.host_full.len != 0) buffer.freeHost(self.host_full);
        allocator.free(self.full);
    }
};
const EmbedPush = extern struct { K: u32, vocab: u32 };
// MoE router/combine kernels (byte-match kernels.cu).
const TopkPush = extern struct { n_experts: u32, k: u32 };
const TopkBatchPush = extern struct { n_experts: u32, k: u32, T: u32 };
const MoeAccPush = extern struct { N: u32, n_used: u32, src_stride: u32 };
const SigmoidAccPush = extern struct { N: u32 };
// Batched MoE expert matvec: one launch over all n_used experts, GPU-side ids.
const ExpertsPush = extern struct { M: u32, K: u32, slice: u32, x_stride: u32, n_used: u32, base: u32 = 0, fuse_activation: u32 = 0 };
// Effort 29 T2: token-batched (grid.y = T) MoE prefill twins — process ALL T
// prompt tokens' routed/shared experts in one launch each (vs the per-token loop).
const ExpertsBatchPush = extern struct { M: u32, K: u32, slice: u32, x_stride: u32, n_used: u32, base: u32, routing_stride: u32, x_tok_stride: u32, y_tok_stride: u32 };
const MoeAccBatchPush = extern struct { N: u32, n_used: u32, src_stride: u32, a_tok_stride: u32, b_tok_stride: u32, routing_stride: u32 };
const MoeCombinePush = extern struct { N: u32, n_used: u32, src_stride: u32, a_tok_stride: u32, b_tok_stride: u32, routing_stride: u32, s_tok_stride: u32, a_zero: u32 = 0 };
const MatvecBatchPush = extern struct { M: u32, K: u32, x_tok_stride: u32, y_tok_stride: u32 };
// T2 (qwen MoE port): grouped Tensor-core routed-expert gate/up GEMM. Twins of
// the gemma push structs (forward_cuda_gemma.zig) — the SAME kernels
// (build_expert_order_padded + gemm_q4k_experts_grouped_tc) serve both paths.
const BuildOrderPadPush = extern struct { T: u32, n_used: u32, n_experts: u32, routing_stride: u32, max_pos: u32 };
const GroupedTCPush = extern struct { M: u32, K: u32, base: u32, gu_full: u32, dst_tok_stride: u32 };
const GroupedI8Push = extern struct { M: u32, K: u32, T: u32, base: u32, expert_stride: u32, dst_tok_stride: u32, route_stride: u32 };
// Down-projection grouped-TC (Q5_K): A is the SwiGLU output indexed per work-item
// (token*n_used + slot), so it carries `slice`/`n_used` instead of `base`/`gu_full`.
const GroupedTCDownPush = extern struct { M: u32, K: u32, slice: u32, n_used: u32, dst_tok_stride: u32 };
// Effort 26 T0 (qwen batched prefill): cuBLAS fp16-TC dense GEMM helpers + the
// batched SSM/util kernels. Must byte-match kernels.cu.
const F32ToF16Push = extern struct { N: u32 };
const QuantActPush = extern struct { K: u32, T: u32 };
const GateUpSwigluPush = extern struct { M: u32, K: u32, T: u32, gate_a_offset: u32 = 0, up_a_offset: u32 = 0, x_offset: u32 = 0, y_offset: u32 = 0 };
const GemmQ8Push = extern struct { M: u32, K: u32, T: u32, a_offset: u32, x_q8_stride: u32 };
const DequantQ4KPush = extern struct { M: u32, K: u32, a_offset: u32 = 0 };
const DequantQ5KPush = extern struct { M: u32, K: u32, a_offset: u32 = 0 };
const DequantQ6KPush = extern struct { M: u32, K: u32, a_offset: u32 = 0 };
const DequantQ8_0Push = extern struct { M: u32, K: u32, a_offset: u32 = 0 };
const AddPush = extern struct { N: u32 };
const CopyPush = extern struct { N: u32, src_offset: u32 = 0, dst_offset: u32 = 0 };
const ConcatRowsPush = extern struct { N: u32, T: u32 };
const ConvBatchPush = extern struct { conv_channels: u32, d_conv: u32, kernel_is_f16: u32, n_tok: u32, state_offset: u32 };
const ConvPrepareParPush = extern struct { conv: ConvBatchPush, dt_rank: u32, d_state: u32, n_group: u32, ssm_a_is_f16: u32, dt_bias_is_f16: u32, qk_pairs: u32 };
const GatedNormBatchPush = extern struct { d_inner: u32, dt_rank: u32, head_v_dim: u32, d_state: u32, flags: u32, n_tok: u32 };
const SsmPromptFusedPush = extern struct { n_tok: u32, state_offset: u32, kernel_is_f16: u32, ssm_a_is_f16: u32, dt_bias_is_f16: u32, norm_per_head: u32, seq: u32 };
/// What ssm_prompt_fused needs of its `rows` scratch: 32 rings of 64 KiB, on a 64 KiB boundary.
const ssm_prompt_rows_bytes: usize = 33 * 64 * 1024;
// Effort 26 T0: batched attention-inner twins (grid.y = T).
const DeintBatchPush = extern struct { head_dim: u32, n_head: u32, T: u32 };
const RopeBatchPush = extern struct { stride: u32, rope_dim: u32, n_heads: u32, base_position: u32, freq_base_bits: u32, attn_scale_bits: u32 };
const KvWriteBatchPush = extern struct { kv_dim: u32, dst_base: u32, T: u32 };
const AttnBatchPush = extern struct { head_dim: u32, n_heads: u32, n_kv_heads: u32, T: u32, attn_scale_bits: u32, sink_offset: u32, base_position: u32 };

/// Map a GGUF quant type to its DMMV kernel pipeline (indexes ForwardCuda.dmmv).
fn dmmvIdx(t: gguf.GGMLType) usize {
    return switch (t) {
        .q4_k => 0,
        .q5_k => 1,
        .q6_k => 2,
        .q8_0 => 3,
        .f32 => 4,
        else => 0,
    };
}

/// Whether `dmmvDispatch` has a matvec for this type. `dmmvIdx` maps any
/// other type to the Q4_K kernel, so callers must check first.
fn denseMatvecSupported(t: gguf.GGMLType) bool {
    return switch (t) {
        .bf16, .q4_k, .q5_k, .q6_k, .q8_0, .f32 => true,
        else => false,
    };
}

/// Effort 28: a stacked-MoE expert weight type that has a GPU-side `dmmv_*_experts`
/// kernel (reads the chosen expert id from `router_out_buf` GPU-side, no host
/// readback). The async `batched_experts` path is enabled only when ALL of
/// gate/up/down are supported; any other type (q8_0/f32) keeps the host-id
/// fallback (correct, but per-row sync). Adding q6_k (cycle 2026-06-15) brings the
/// 5 mixed-quant Q6_K-expert layers of qwen36-35b-a3b onto the async/collapse path.
fn expertsSupported(t: gguf.GGMLType) bool {
    return switch (t) {
        .q4_k, .q5_k, .q6_k, .iq4_xs => true,
        else => false,
    };
}

/// Derived dims (one decode token, qwen35).
const Derived = struct {
    n_embd: u32,
    n_ff: u32,
    n_head: u32,
    n_kv_head: u32,
    head_dim: u32,
    q_dim: u32, // n_head * head_dim = 4096
    kv_dim: u32, // n_kv_head * head_dim = 1024
    vocab: u32,
    rms_eps: f32,
    n_layers: u32,
    full_attn_interval: u32,
    rope_dim: u32,
    rope_freq_base: f32,
    // SSM
    d_conv: u32,
    d_inner: u32,
    d_state: u32,
    dt_rank: u32,
    n_group: u32,
    head_v_dim: u32, // d_inner / dt_rank = 128
    conv_channels: u32, // d_inner + 2*n_group*d_state = 8192
    conv_state_len: u32, // (d_conv-1) * conv_channels per ssm layer
    ssm_state_len: u32, // dt_rank * head_v_dim * head_v_dim per ssm layer
    // MoE (0 for the dense qwen35; >0 for the qwen2_moe qwen36)
    n_experts: u32, // total routed experts (256)
    n_experts_used: u32, // top-k active experts per token (8)
    shexp_ff: u32, // shared-expert intermediate dim (512)

    fn from(c: anytype) Derived {
        const head_dim = c.head_dim;
        const q_dim = c.n_heads * head_dim;
        const kv_dim = c.n_kv_heads * head_dim;
        const head_v_dim = c.ssm_d_inner / c.ssm_dt_rank;
        const conv_channels = c.ssm_d_inner + 2 * c.ssm_n_group * c.ssm_d_state;
        return .{
            .n_embd = c.hidden_dim,
            .n_ff = c.intermediate_dim,
            .n_head = c.n_heads,
            .n_kv_head = c.n_kv_heads,
            .head_dim = head_dim,
            .q_dim = q_dim,
            .kv_dim = kv_dim,
            .vocab = c.vocab_size,
            .rms_eps = c.rms_norm_eps,
            .n_layers = c.n_layers,
            .full_attn_interval = c.full_attn_interval,
            .rope_dim = c.rope_dim,
            .rope_freq_base = c.rope_freq_base,
            .d_conv = c.ssm_d_conv,
            .d_inner = c.ssm_d_inner,
            .d_state = c.ssm_d_state,
            .dt_rank = c.ssm_dt_rank,
            .n_group = c.ssm_n_group,
            .head_v_dim = head_v_dim,
            .conv_channels = conv_channels,
            .conv_state_len = (c.ssm_d_conv - 1) * conv_channels,
            .ssm_state_len = c.ssm_dt_rank * head_v_dim * head_v_dim,
            .n_experts = c.n_experts,
            .n_experts_used = c.n_experts_used,
            .shexp_ff = c.shared_expert_intermediate_dim,
        };
    }
};

/// All NVRTC-compiled kernels used by the decode path.
const Pipelines = struct {
    rms_norm: CudaPipeline,
    rms_norm_quant_q8: CudaPipeline, // RMS norm + packed Q8_1 activation
    dmmv: [5]CudaPipeline, // q4k, q5k, q6k, q8_0, f32
    dmmv_fast: [4]CudaPipeline, // q4k_fast, q5k_fast, q6k_fast, q8_0_fast (block=64)
    dmmv_q8_0_dw: CudaPipeline, // dmmv_q8_0_fast reading nine dwords a block (Qwen4 decode)
    dmmv_q4k_q8_fast: CudaPipeline, // experimental Q4_K x Q8_1 decode matvec
    dmmv_q5k_q8_fast: CudaPipeline, // experimental Q5_K x Q8_1 decode matvec
    dmmv_q4k_q8_btok2: CudaPipeline, // two-token Q4_K x packed-Q8 verifier
    dmmv_q4k_q8_btok3: CudaPipeline, // three-token Q4_K x packed-Q8 verifier
    dmmv_q4k_q8_btok4: CudaPipeline, // four-token Q4_K x packed-Q8 verifier
    dmmv_q5k_q8_btok2: CudaPipeline, // Q5_K x packed-Q8 verifiers (T = 2..4)
    dmmv_q5k_q8_btok3: CudaPipeline,
    dmmv_q5k_q8_btok4: CudaPipeline,
    dmmv_q6k_q8_btok2: CudaPipeline, // two-token Q6_K x packed-Q8 verifier
    dmmv_q6k_q8_btok3: CudaPipeline, // three-token Q6_K x packed-Q8 verifier
    dmmv_q6k_q8_btok4: CudaPipeline, // four-token Q6_K x packed-Q8 verifier
    dmmv_q4k_gate_up_swiglu: CudaPipeline, // fused dense-decode FFN gate/up/SwiGLU
    dmmv_q4k_gate_up_swiglu_q8: CudaPipeline, // experimental Q8_1 activation decode FFN
    dmmv_q4k_gate_up_swiglu_q8_btok2: CudaPipeline, // two-token packed-Q8 FFN
    dmmv_q4k_gate_up_swiglu_q8_btok3: CudaPipeline, // three-token packed-Q8 FFN
    dmmv_q4k_gate_up_swiglu_q8_btok4: CudaPipeline, // four-token packed-Q8 FFN
    // v2 work split (one wave per row, 16 contiguous weight bytes per lane)
    dmmv_q4k_q8_btok2_v2: CudaPipeline,
    dmmv_q4k_q8_btok3_v2: CudaPipeline,
    dmmv_q4k_q8_btok4_v2: CudaPipeline,
    dmmv_q4k_gate_up_swiglu_q8_btok2_v2: CudaPipeline,
    dmmv_q4k_gate_up_swiglu_q8_btok3_v2: CudaPipeline,
    dmmv_q4k_gate_up_swiglu_q8_btok4_v2: CudaPipeline,
    dmmv_q4k_pair_q8_btok2_v2: CudaPipeline,
    dmmv_q4k_pair_q8_btok3_v2: CudaPipeline,
    dmmv_q4k_pair_q8_btok4_v2: CudaPipeline,
    dmmv_q5k_q8_btok2_v2: CudaPipeline,
    dmmv_q5k_q8_btok3_v2: CudaPipeline,
    dmmv_q5k_q8_btok4_v2: CudaPipeline,
    dmmv_q6k_q8_fast: CudaPipeline, // experimental Q6_K x Q8_1 decode matvec
    dmmv_f32_dual: CudaPipeline, // fused SSM alpha/beta projection
    dmmv_bf16: CudaPipeline, // BF16 weights (Qwen4 mixers and SSM beta/alpha)
    dmmv_bf16_btok: [7]CudaPipeline, // 2..8 tokens, bit-identical to dmmv_bf16
    dmmv_multi4_btok: [7]CudaPipeline, // 2..8 tokens, bit-identical to dmmv_multi4
    dmmv_multi4_btok8_x4: CudaPipeline, // 8 tokens, 16 rows per block over activations in LDS (bit-identical)
    dmmv_f32_dual_btok2: CudaPipeline, // packed two-token SSM alpha/beta projection
    dmmv_f32_dual_btok3: CudaPipeline, // packed three-token SSM alpha/beta projection
    dmmv_f32_dual_btok4: CudaPipeline, // packed four-token SSM alpha/beta projection
    dmmv_q4k_pair: CudaPipeline, // true same-input Q4_K projection pair
    dmmv_q4k_pair_q8: CudaPipeline, // experimental paired Q4_K x Q8_1 matvec
    dmmv_q4k_pair_q8_btok2: CudaPipeline, // two-token packed-Q8 projection pair
    dmmv_q4k_pair_q8_btok3: CudaPipeline, // three-token packed-Q8 projection pair
    dmmv_q4k_pair_q8_btok4: CudaPipeline, // four-token packed-Q8 projection pair
    // Effort 28 4c: batched-decode GEMM (one weight read amortized over B rows).
    gemm: [4]CudaPipeline, // q4k, q5k, q6k, q8_0 tiled_v2
    gemm_f32: CudaPipeline, // f32 weights (e.g. some ssm projections)
    gemm_f32_splitk: CudaPipeline, // narrow f32 GEMM split over K (Qwen4 router)
    splitk_reduce: CudaPipeline,
    f32_split_f16: CudaPipeline, // F32 -> F16 hi + lo halves for near-F32 hgemm
    gemm_q4k_tc: CudaPipeline, // tensor-core Q4_K GEMM (ZINC_PREFILL_TC=1)
    gemm_q4k_dp4a: CudaPipeline, // DP4a int8 Q4_K GEMM (ZINC_PREFILL_DP4A=1)
    gemm_q4k_wmma_i8: CudaPipeline, // gfx12 int8-WMMA Q4_K x Q8_1 GEMM
    gemm_q5k_wmma_i8: CudaPipeline, // gfx12 int8-WMMA Q5_K x Q8_1 GEMM
    gemm_q6k_wmma_i8: CudaPipeline, // gfx12 int8-WMMA Q6_K x Q8_1 GEMM
    gemm_wmma_i8_m256: [3]CudaPipeline, // the three above from blocks of 256 rows (ZINC_PREFILL_WMMA_M256)
    gemm_short: [6]CudaPipeline, // dmmv_fast's Q4_K, Q5_K and Q6_K for 8 tokens, then for 16 (short_prompts)
    gemm_q4k_wmma_i8_t48: CudaPipeline, // exact 48-token short-prompt tile
    gemm_q4k_wmma_i8_t48_direct: CudaPipeline, // register-direct Q4_K short-prompt tile
    gemm_q5k_wmma_i8_t48: CudaPipeline,
    gemm_q6k_wmma_i8_t48: CudaPipeline,
    gemm_q4k_wmma_i8_t64: CudaPipeline, // exact 64-token prompt tile
    gemm_q5k_wmma_i8_t64: CudaPipeline,
    gemm_q6k_wmma_i8_t64: CudaPipeline,
    gemm_q4k_wmma_i8_t80: CudaPipeline, // experimental 80-token prompt tile
    gemm_q5k_wmma_i8_t80: CudaPipeline,
    gemm_q6k_wmma_i8_t80: CudaPipeline,
    gemm_q8_0_wmma_i8: CudaPipeline,
    gemm_q8_0_wmma_i8_t48: CudaPipeline,
    gemm_q8_0_wmma_i8_t64: CudaPipeline,
    gemm_q8_0_wmma_i8_t80: CudaPipeline,
    gemm_q8_0_wmma_i8_t16: CudaPipeline,
    gemm_q4k_wmma_i8_t16: CudaPipeline, // short remainder tile after full 112-token tiles
    gemm_q5k_wmma_i8_t16: CudaPipeline,
    gemm_q6k_wmma_i8_t16: CudaPipeline,
    gemm_f16_tc: CudaPipeline, // fp16 pre-dequanted TC GEMM (ZINC_PREFILL_F16=1)
    gemm_q4k_tc_lowsmem: CudaPipeline, // 8KB-shared TC GEMM (3x occupancy)
    gemm_q4k_mma_lowsmem: CudaPipeline, // inline-PTX fp16 MMA path
    gemm_q4k_gate_up_swiglu: CudaPipeline, // fused gate+up+SwiGLU TC GEMM
    gemm_q8_0_tc_lowsmem: CudaPipeline, // 16KB-shared TC Q8_0 GEMM (shared experts)
    gemm_q6k_tc_lowsmem: CudaPipeline, // 16KB-shared TC Q6_K GEMM
    gemm_q5k_tc_lowsmem: CudaPipeline, // 16KB-shared TC Q5_K GEMM
    quantize_act_q8: CudaPipeline, // float→Q8_0 activation pre-quantizer
    gemm_q4k_q8_dp4a: CudaPipeline, // Q4_K × Q8_0 DP4a GEMM (pre-quant path)
    // Effort 28: Q4_K token-BATCH matvec for small-B decode (idx B-2, B=2..8).
    // Reads each weight row once + amortizes the dequant over B tokens, dodging
    // the 64-tile padding waste of the batched GEMM at small B (opt-in).
    dmmv_q4k_btok: [26]CudaPipeline, // Effort 28: token-batch matvec B=2..27 (idx B-2)
    dmmv_q6k_btok: [26]CudaPipeline, // Effort 28: Q6_K small-B token-batch matvec
    dmmv_q5k_btok: [26]CudaPipeline, // Effort 28: Q5_K small-B token-batch matvec
    dmmv_q8_0_btok: [26]CudaPipeline, // Effort 28: Q8_0 small-B token-batch matvec
    dmmv_q8_0_btok_r4: [7]CudaPipeline, // 2..8 tokens, four rows per block (bit-identical)
    dmmv_q8_0_btok8_r4x4: CudaPipeline, // 8 tokens, 16 rows per block over activations in LDS (bit-identical)
    dmmv_q8_0_btok8_r4x4_chain: CudaPipeline, // the same in a slot pass's chain: wait first and/or count done (ROCm)
    dmmv_q8_0_btok_r4_chain: [6]CudaPipeline, // dmmv_q8_0_btok<T>_r4_tr (T = 2..7) the same way (ROCm)
    rope: CudaPipeline,
    kv_cache_write: CudaPipeline,
    naive_attention: CudaPipeline,
    /// naive_attention, then the attention gate (sigmoid_mul) in the same launch.
    naive_attention_gate: CudaPipeline,
    attention_tiled: CudaPipeline,
    /// Decode attention over a key list (Qwen4 QSA), from either cache.
    naive_attention_list: CudaPipeline,
    attention_split: CudaPipeline,
    attention_split_list: CudaPipeline,
    attention_split_combine: CudaPipeline,
    // Qwen4's slot rows: the two above for several rows, each on its own slot.
    attention_split_list_rows: CudaPipeline,
    attention_split_combine_rows: CudaPipeline,
    // ... and decode's attention over every key, for rows QSA does not select for.
    attention_split_dense_rows: CudaPipeline,
    attention_split_combine_dense_rows: CudaPipeline,
    naive_attention_rows: CudaPipeline,
    // The last launch of each of these three with the attention gate in it
    // (use_slot_attn_gate).
    attention_split_combine_rows_gate: CudaPipeline,
    attention_split_combine_dense_rows_gate: CudaPipeline,
    naive_attention_rows_gate: CudaPipeline,
    attention_split_combine_gate: CudaPipeline,
    // Effort 28 4c-2: fused batched-decode attention (grid.y=B per-seq) twins.
    qwen_norm_rope_qkv_seq: CudaPipeline,
    qwen_norm_rope_qkv: CudaPipeline,
    qwen_norm_rope_qkv_q8: CudaPipeline,
    qwen_norm_rope_qkv_rows: CudaPipeline,
    qwen_norm_rope_qkv_q8_rows: CudaPipeline,
    naive_attention_batched_seq: CudaPipeline,
    attention_batched_seq_tiled: CudaPipeline,
    ssm_conv1d_seq: CudaPipeline,
    ssm_delta_net_seq: CudaPipeline,
    ssm_gated_norm_seq: CudaPipeline,
    sigmoid_mul: CudaPipeline,
    sigmoid_mul_quant_q8: CudaPipeline,
    deinterleave: CudaPipeline,
    ssm_conv1d: CudaPipeline,
    ssm_conv1d_prepare: CudaPipeline,
    ssm_decode_fused: CudaPipeline, // Qwen4: conv1d_prepare + delta-net + gated norm, a few tokens
    ssm_decode_fused_nt: CudaPipeline, // the same, writing the state with non-temporal stores
    ssm_decode_fused_rows: CudaPipeline, // Qwen4's slot rows: ssm_decode_fused for every row in one launch
    ssm_decode_fused_rows_nt: CudaPipeline, // the same as decode runs each row: NT state stores, inputs ahead (ROCm)
    ssm_decode_fused_rows_nt_sig: CudaPipeline, // ... counting its blocks done for an early out projection (ROCm)
    ssm_decode_fused_rows_nt_wait: CudaPipeline, // ... launched early beside the input projections (ROCm)
    ssm_decode_fused_rows_nt_wait_sig: CudaPipeline, // both (ROCm)
    ssm_decode_slot_rows: CudaPipeline, // the slots' states in rings by position (Q4SlotRings, ROCm)
    ssm_slot_rows_home: CudaPipeline, // a slot's state out of those rings (ROCm)
    ssm_decode_fused_history: CudaPipeline, // ... keeping each verify row's state
    ssm_decode_fused_pp: CudaPipeline, // ... keeping each verify row's update vectors instead
    ssm_state_rollback: CudaPipeline, // the state after a verify's first rows, from those vectors
    ssm_decode_fused_pp_replay: CudaPipeline, // ssm_state_rollback for the previous verify, then ssm_decode_fused_pp
    ssm_decode_fused_pp_wait: CudaPipeline, // either, launched early beside the input projections (ROCm)
    ssm_delta_net: CudaPipeline,
    ssm_delta_net_prepare: CudaPipeline, // normalize Q/K + activate gate/beta once per token/head
    ssm_delta_net_col_warp: CudaPipeline, // block-compatible state scan using four wave32 columns
    ssm_delta_net_col_warp_history: CudaPipeline, // speculative state after each row
    ssm_delta_net_warp: CudaPipeline, // warp-level scan (no __syncthreads in hot loop)
    ssm_delta_net_warp_history: CudaPipeline, // speculative state after each row
    ssm_delta_net_chunked: CudaPipeline, // chunked parallel delta-net (ZINC_SSM_CHUNKED)
    ssm_gated_norm: CudaPipeline,
    ssm_gated_norm_quant_q8: CudaPipeline,
    swiglu: CudaPipeline,
    argmax: CudaPipeline,
    argmax_partials: CudaPipeline,
    argmax_finalize: CudaPipeline,
    lmq4_quantize: CudaPipeline, // one-time 4-bit copy of a Q8_0 LM head
    lmq4_quantize_search: CudaPipeline, // the same copy with a per-block (d, m) search
    lmq4_pass1: [3]CudaPipeline, // 4-bit scores for 1, <=4, <=8 rows
    lmq4_pass2: CudaPipeline, // exact rescoring of the candidates
    lmq4_finalize: CudaPipeline,
    lmq4_sample_bound: CudaPipeline, // sampling: per-group largest lower bound
    lmq4_sample_tau: CudaPipeline, // sampling: each token's rescoring threshold
    lmq4_sample_cand: CudaPipeline, // sampling: exact logits of the rows that can matter
    lmq4_sample_select: CudaPipeline, // sampling: their exact top k, listed
    lmq4_sample_tau_rows: CudaPipeline, // slot pass sampling: tau with each row's settings
    lmq4_sample_select_rows: CudaPipeline, // slot pass sampling: select with each row's settings
    lmq4_sample_cand_rows: CudaPipeline, // slot pass sampling: cand reading each head row once for all tokens
    lmq4_sample_top: CudaPipeline, // sampling: each group's best rows by score
    lmq4_sample_tau_top: CudaPipeline, // sampling: tau from the exact logits of the best rows by score
    lmq4_sample_tau_top_rows: CudaPipeline, // slot pass sampling: tau_top with each row's settings
    lmq4_sample_select_tau: CudaPipeline, // sampling: select among the rescored rows at or above tau
    lmq4_sample_select_tau_rows: CudaPipeline, // slot pass sampling: select_tau with each row's settings
    // The 2-bit copy's; ROCm only.
    lmq2_quantize: CudaPipeline, // one-time 2-bit copy of a Q8_0 LM head
    lmq2_input: CudaPipeline, // the head's inputs in 8 bits
    lmq2_pass1: [5]CudaPipeline, // 2-bit scores and their bounds for 1, 2, 3, 4, <=8 rows
    lmq2_pass2: CudaPipeline, // exact rescoring of the candidates, and the argmax
    lmq2_cand: [3]CudaPipeline, // sampling: exact logits of the rows that can matter for 1, <=4, <=8 rows
    embed_q4k: CudaPipeline, // GPU-side Q4_K embedding-row dequant (Effort 25 c5)
    embed_q8_0: CudaPipeline, // GPU-side Q8_0 embedding-row gather (prefill)
    // MoE (qwen2_moe). Compiled unconditionally; only dispatched when n_experts>0.
    softmax_topk: CudaPipeline,
    softmax_topk_warp: CudaPipeline, // one-warp top-k, no block barriers
    softmax_topk_batched: CudaPipeline, // Effort 29 T2: per-token top-k over all T
    softmax_topk_batched_wave: CudaPipeline, // the same top-k, one wave per token
    moe_weighted_acc: CudaPipeline,
    sigmoid_scale_acc: CudaPipeline,
    dmmv_q4k_experts: CudaPipeline, // batched gate/up over all experts
    moe_router_topk: CudaPipeline, // Qwen4 decode: router logits + top-k in one launch
    moe_router_topk_bf16: CudaPipeline, // moe_router_topk on a router's exact BF16 copy
    moe_router_topk_bf16_wait: CudaPipeline, // the same launched early beside a slot pass's FFN mixer (ROCm)
    expert_cache_plan: CudaPipeline, // Qwen4's expert cache: up to 64 routes' experts to VRAM slots (ROCm)
    expert_cache_plan_batch: CudaPipeline, // the same for a longer prompt chunk
    expert_cache_fetch: CudaPipeline, // copies the experts either one lists into VRAM
    expert_cache_lend: CudaPipeline, // empties the VRAM slots a long prompt borrows
    moe_router_gu_wave: CudaPipeline, // Qwen4 decode: router, top-k and the experts' gate/up in one launch (ROCm)
    moe_router_gu_wave_bf16: CudaPipeline, // the same on the router's exact BF16 copy
    moe_router_gu_down_wave: CudaPipeline, // moe_router_gu_wave, then the experts' down in the same launch (ROCm)
    moe_router_gu_down_wave_bf16: CudaPipeline,
    moe_router_gu_down_wave_bf16_sig: CudaPipeline, // its down blocks also count themselves done (use_plain_early_hc)
    ssm_decode_fused_nt_sig: CudaPipeline, // ssm_decode_fused_nt signalling an early consumer (ROCm)
    dmmv_q8_0_dw_wait: CudaPipeline, // dmmv_q8_0_dw launched early beside its producer (ROCm)
    dmmv_q8_0_dw_wait_sig: CudaPipeline, // its blocks also count themselves done (use_plain_early_ffn_hc)
    f32_to_bf16_exact: CudaPipeline, // that copy, flagging any value BF16 cannot hold
    dmmv_multi4: CudaPipeline, // Qwen4 decode: up to four same-input matvecs in one launch
    dmmv_multi4_wait: CudaPipeline, // dmmv_multi4 launched beside the up mix that writes its input (ROCm)
    dmmv_multi4_btok_wait: [7]CudaPipeline, // dmmv_multi4_btok<T>_tr (T = 2..8) the same way, in a verify or slot pass (ROCm)
    dmmv_multi4_btok8_x4_wait: CudaPipeline, // dmmv_multi4_btok8_x4 the same way, in a slot pass of 8 rows (ROCm)
    dmmv_multi4_btok_wait_sig: [7]CudaPipeline, // the B-row waits counting their blocks done for an early SSM step (ROCm)
    dmmv_multi4_btok8_x4_wait_sig: CudaPipeline,
    dmmv_multi4_btok8_p: CudaPipeline, // dmmv_multi4_btok8_x4's words from resident blocks over x staged once (K = 2048, ROCm)
    dmmv_q8_0_btok8_ph: CudaPipeline, // dmmv_q8_0_btok8_r4x4's words at K = 4096 from resident blocks, four tokens each (ROCm)
    dmmv_q8_0_btok8_ph_chain: CudaPipeline, // the same in a slot pass's chain (dmmv_q8_0_btok8_r4x4_chain's flags)
    dmmv_multi4_btok_p: [btok_p_row_counts.len]CudaPipeline, // dmmv_multi4_btok<T>_tr's words from resident blocks over x staged once (K = 2048, ROCm)
    dmmv_q8_0_btok_ph: [btok_ph_row_counts.len]CudaPipeline, // dmmv_q8_0_btok<T>_r4_tr's words at K = 4096 from resident blocks (ROCm)
    dmmv_q8_0_btok_ph_chain: [btok_ph_row_counts.len]CudaPipeline, // the same in a slot pass's chain (dmmv_q8_0_btok<T>_r4_tr_chain's flags)
    dmmv_q4k_experts_gu_wave: CudaPipeline, // Qwen4 decode: routed + shared gate/up/SwiGLU, a wave per row
    dmmv_q4k_experts_gu_wave_warm: CudaPipeline, // the same, one more wave touching the down slices' pages
    dmmv_q4k_experts_down_wave: CudaPipeline, // Qwen4 decode: routed + shared down, summed into hidden
    dmmv_q4k_experts_gu_grouped: CudaPipeline, // Qwen4 verify: gu_wave grouped by expert across the tokens
    dmmv_q4k_experts_down_wave_t: CudaPipeline, // Qwen4 verify: down_wave with pointer-offset loads
    dmmv_q4k_experts_down_grouped: CudaPipeline, // ... one dequantization per expert row for all tokens
    dmmv_q4k_experts_gu_grouped_v2: CudaPipeline, // the grouped pair, scales decoded once per half-wave (RDNA)
    dmmv_q4k_experts_down_grouped_v2: CudaPipeline,
    dmmv_q4k_experts_down_grouped_v2_sig: CudaPipeline, // the same counting its blocks done (ROCm)
    dmmv_q4k_shared_scales_probe: CudaPipeline, // the _v2 pair's weights against the original's, once at load
    dmmv_q8_0_experts_gu_wave: CudaPipeline, // the same for Q8_0 routed experts (a NextN block)
    dmmv_q8_0_experts_down_wave: CudaPipeline,
    fitq_rot_quant: CudaPipeline, // FITQ experts: input rotation + int8 quantization
    fitq_experts_gu: CudaPipeline, // FITQ experts: routed gate/up tiles + Q8_0 shared expert
    fitq_experts_down_prep: CudaPipeline, // FITQ experts: SwiGLU + down input rotation
    fitq_experts_down_prep_w: CudaPipeline, // the same, one wave per slot (1024 gate/up rows)
    fitq_experts_down: CudaPipeline, // FITQ experts: routed down tiles + Q8_0 shared down
    fitq_experts_sum: CudaPipeline, // FITQ experts: output rotation + weighted sum
    fitq_experts_grouped: CudaPipeline, // FITQ experts, prefill: 16 routes of one expert per block
    dmmv_q5k_experts: CudaPipeline, // batched gate/up or down over all experts
    dmmv_q6k_experts: CudaPipeline, // batched down (the 4 Q6_K layers of 35b-a3b)
    dmmv_iq4xs_experts: CudaPipeline, // IQ4_XS gate/up of unsloth dynamic quants
    // Effort 29 T2: token-batched (grid.y = T) MoE prefill twins.
    dmmv_q4k_experts_batched: CudaPipeline,
    dmmv_q5k_experts_batched: CudaPipeline,
    dmmv_q6k_experts_batched: CudaPipeline,
    dmmv_iq4xs_experts_batched: CudaPipeline,
    dmmv_f32_batched: CudaPipeline, // router logits + shared gate scalar (all T)
    moe_weighted_acc_batched: CudaPipeline, // routed combine (all T)
    moe_combine_shared_batched: CudaPipeline, // routed combine + gated shared expert (all T)
    sigmoid_scale_acc_batched: CudaPipeline, // shared-expert gating (all T)
    // T2 (qwen MoE port): single-launch padded grouped Tensor-core gate/up GEMM
    // over the routed experts (ZINC_MOE_TC). Same kernels as the gemma path.
    build_expert_order_padded: CudaPipeline,
    build_expert_order_padded_scan: CudaPipeline,
    build_expert_order_padded_16: CudaPipeline,
    build_expert_order_padded_16_scan: CudaPipeline,
    gemm_q4k_experts_grouped_tc: CudaPipeline,
    gemm_q4k_experts_grouped_i8: CudaPipeline,
    gemm_q4k_experts_grouped_i8_direct: CudaPipeline,
    gemm_q4k_experts_grouped_i8_t16: CudaPipeline,
    gemm_q4k_experts_grouped_i8_t16_direct: CudaPipeline,
    gemm_q4k_experts_grouped_i8_direct_v2: CudaPipeline, // latency-tuned direct-A (ZINC_MOE_DIRECT_V2)
    gemm_q4k_experts_grouped_i8_m256: CudaPipeline, // its words from blocks of 256 rows (ZINC_MOE_M256)
    gemm_q4k_experts_gate_up_q8_m256: CudaPipeline, // gate, up and swiglu_quantize_act_q8 in one (ZINC_MOE_GATE_UP_Q8)
    gemm_q4k_experts_grouped_i8_t16_direct_v2: CudaPipeline,
    gemm_q4k_experts_grouped_i8_t16_m64: CudaPipeline,
    gemm_q4k_experts_grouped_i8_t16_m32: CudaPipeline,
    gemm_q5k_experts_grouped_i8: CudaPipeline,
    gemm_q5k_experts_grouped_i8_t16: CudaPipeline,
    gemm_q5k_experts_grouped_i8_t16_m32: CudaPipeline,
    gemm_q6k_experts_grouped_i8: CudaPipeline,
    gemm_q6k_experts_grouped_i8_t16: CudaPipeline,
    gemm_q6k_experts_grouped_i8_t16_m32: CudaPipeline,
    gemm_iq4xs_experts_grouped_i8: CudaPipeline,
    gemm_iq4xs_experts_grouped_i8_t16: CudaPipeline,
    gemm_iq4xs_experts_grouped_i8_direct: CudaPipeline, // weights in registers (ZINC_MOE_MIXED_DIRECT)
    gemm_iq4xs_experts_grouped_i8_t16_direct: CudaPipeline,
    gemm_q5k_experts_grouped_i8_direct: CudaPipeline,
    gemm_q5k_experts_grouped_i8_t16_direct: CudaPipeline,
    gemm_q6k_experts_grouped_i8_direct: CudaPipeline,
    gemm_q6k_experts_grouped_i8_t16_direct: CudaPipeline,
    gemm_q5k_experts_grouped_tc: CudaPipeline,
    gemm_q6k_experts_grouped_tc: CudaPipeline, // down twin for the 4 Q6_K layers
    // Effort 26 T0: batched-prefill GEMM + SSM kernels (qwen prefillBatched).
    dequant_q4k_to_f16: CudaPipeline, // full Q4_K weight [M,K] → fp16 for cuBLAS
    dequant_q5k_to_f16: CudaPipeline, // full Q5_K weight [M,K] → fp16 for cuBLAS (qwen attn_qkv/ssm_out)
    dequant_q6k_to_f16: CudaPipeline, // full Q6_K weight [M,K] → fp16 for cuBLAS
    dequant_q8_0_to_f16: CudaPipeline, // full Q8_0 weight [M,K] → fp16 for cuBLAS (shexp)
    dequant_q8_0_to_f16_blocks: CudaPipeline, // the same, a block a lane (q8ToF16)
    f32_to_f16: CudaPipeline, // activation downcast [T,K] → fp16 for cuBLAS
    zero_vec: CudaPipeline, // device fill with 0 (recurrent state reset)
    zero_vec_many: CudaPipeline, // zero_vec over up to 16 buffers in one launch
    ssm_conv1d_prepare_par: CudaPipeline, // token-parallel conv + delta-net prepare
    swiglu_quantize_act_q8: CudaPipeline, // routed SwiGLU straight to the down GEMM's Q8 rows (ROCm)
    swiglu_f16: CudaPipeline, // swiglu writing the F16 input of a half GEMM
    ssm_delta_net_regs: [3]CudaPipeline, // register-state prefill scan, 1/2/4 lanes per column
    ssm_delta_net_dpp: CudaPipeline, // the regs2 scan without LDS (DPP row broadcasts; ROCm)
    ssm_delta_net_sgpr: CudaPipeline, // the dpp scan, bit for bit, with q and k in scalar registers (ROCm)
    ssm_prompt_fused: CudaPipeline, // conv prepare, that scan and the gated norm of a prompt chunk in one launch (ROCm)
    ssm_delta_net_col_regs: CudaPipeline, // col_warp's fast scan, bit for bit, in two lanes' registers (ROCm)
    ssm_conv1d_batched_par: CudaPipeline, // token-parallel prefill conv (Qwen4)
    ssm_conv1d_state_tail: CudaPipeline, // ring update after the parallel conv
    bf16_to_f16: CudaPipeline, // BF16 weight → fp16 prefill cache (Qwen4)
    bf16_to_f16_x8: CudaPipeline, // the same, eight values a lane
    add_inplace: CudaPipeline, // residual fold: hidden += projection
    copy_f32: CudaPipeline, // device-local state checkpoint / row copy
    concat_rows: CudaPipeline, // NextN [token embedding | trunk hidden] input
    ssm_conv1d_batched: CudaPipeline, // one launch over all T (circular state)
    ssm_conv1d_batched_history: CudaPipeline, // speculative state after each row
    ssm_gated_norm_batched: CudaPipeline, // grid.y = T (stateless per token)
    ssm_gated_norm_batched_wave: CudaPipeline, // the same, one wave per (head, token)
    // Effort 26 T0: batched attention-inner kernels (collapse the per-token loop).
    deinterleave_batched: CudaPipeline,
    rope_batched: CudaPipeline,
    kv_cache_write_batched: CudaPipeline,
    attention_causal_batched: CudaPipeline,
    attention_causal_v2: CudaPipeline, // coalesced warp-per-key qwen prefill attention (ZINC_ATTN_V2)
    attention_causal_tiled: CudaPipeline,
    attention_causal_q8_prefill: CudaPipeline,
    attention_causal_q8_prefill32: CudaPipeline,
    q8_attention_prepare_q: CudaPipeline,
    q8_attention_prepare_kv: CudaPipeline,
    q8_attention_softmax: CudaPipeline,
    q8_attention_finish: CudaPipeline,
    f32_blas_prepare_q: CudaPipeline, // F32-cache BLAS prefill attention (f32BlasAttention)
    f32_blas_prepare_kv: CudaPipeline,
    f32_blas_softmax: CudaPipeline,
    // ROCm gfx12 only (f32BlasAttention's fused key tiles); absent elsewhere.
    f32_blas_prepare_kv_steps: CudaPipeline, // f32_blas_prepare_kv with K in the fused kernel's step order
    f32_blas_qk_softmax: CudaPipeline, // one 1,024-key tile's QK GEMM and softmax in one kernel
    f32_blas_prepare_kv_vtiles: CudaPipeline, // f32_blas_prepare_kv_steps with V tile-major too
    f32_blas_qk_softmax_pv: CudaPipeline, // f32_blas_qk_softmax and the tile's P.V GEMM in one kernel
    f32_blas_softmax_qsa: CudaPipeline,
};

/// What buffers of `sizes`, a struct of byte counts, take of a buffer.Block.
fn blockBytes(sizes: anytype) usize {
    var sum: usize = 0;
    inline for (@typeInfo(@TypeOf(sizes)).@"struct".field_names) |name| sum += buffer.Block.bytes(@field(sizes, name));
    return sum;
}

/// Make the buffers of `sizes`, each in the field of `into` with its name: views
/// into `block` or, without one, allocations of their own.
fn makeBuffers(ctx: ?*shim.CudaCtx, into: anytype, sizes: anytype, block: ?*buffer.Block) !void {
    inline for (@typeInfo(@TypeOf(sizes)).@"struct".field_names) |name| {
        const size: usize = @field(sizes, name);
        @field(into, name) = if (block) |b| try b.take(size) else try buffer.createBuffer(ctx, size);
    }
}

/// Token-major scratch for the batched prefill path (Effort 26 T0). Allocated
/// lazily by `ensureBatch(T)`; one buffer per [T, dim] activation. Buffers are
/// generously named per role; SSM-only and FFN-only buffers coexist (a layer
/// uses one or the other). Sized so a single allocation serves both the dense
/// qwen35 and the qwen36 MoE catalog rows.
const BatchScratch = struct {
    t_cap: u32,
    hidden: CudaBuffer, // [T, n_embd] residual stream
    norm: CudaBuffer, // [T, n_embd] pre-block norm output
    o: CudaBuffer, // [T, n_embd] projection output folded into hidden
    qfull: CudaBuffer, // [T, 2*q_dim] packed [Q|gate] (attn)
    q: CudaBuffer, // [T, q_dim]
    attn_gate: CudaBuffer, // [T, q_dim] deinterleaved attn gate
    k: CudaBuffer, // [T, kv_dim]
    v: CudaBuffer, // [T, kv_dim]
    attn_out: CudaBuffer, // [T, q_dim]
    qkv: CudaBuffer, // [T, conv_channels] ssm qkv projection (conv input)
    conv_out: CudaBuffer, // [T, conv_channels] conv1d output
    z: CudaBuffer, // [T, d_inner] ssm z-gate
    alpha: CudaBuffer, // [T, dt_rank]
    beta: CudaBuffer, // [T, dt_rank]
    delta_out: CudaBuffer, // [T, d_inner] delta-net scan output
    ssm_seen: CudaBuffer, // [32] u32: by q and k group, the last ssm_prompt_fused launch (its seq) that read the conv history
    ssm_gn: CudaBuffer, // [T, d_inner] gated-norm output (ssm out-proj input)
    ffn_norm: CudaBuffer, // [T, n_embd]
    gate_ff: CudaBuffer, // [T, n_ff]
    up_ff: CudaBuffer, // [T, n_ff]
    swiglu_ff: CudaBuffer, // [T, n_ff]
    act_f16: CudaBuffer, // [T, maxK] fp16 activation for cuBLAS
    w_f16: CudaBuffer, // [maxM*maxK] fp16 dequant'd weight for cuBLAS
    act_q8: CudaBuffer, // [T, maxK/32*34] Q8_0 pre-quantized activation for DP4a
    // Effort 29 T2: token-major MoE prefill scratch (n_experts>0; size-1 stubs on
    // the dense qwen35). Mirrors the per-token moeFfnBlock buffers, batched over T.
    router_logits_e: CudaBuffer, // [T, n_experts]
    router_table_e: CudaBuffer, // [T, 2*n_used] (ids then weight-bits per token)
    gate_e: CudaBuffer, // [T, n_used*ef] routed gate projection (slot-major/token)
    up_e: CudaBuffer, // [T, n_used*ef] routed up projection
    swiglu_e: CudaBuffer, // [T, n_used*ef] routed SwiGLU
    down_e: CudaBuffer, // [T, n_used*n_embd] routed down (slot-major per token)
    gate_scalar_e: CudaBuffer, // [T] shared-expert sigmoid gate logit per token
    // T2 (qwen MoE port): padded counting-sort order + per-tile expert id for the
    // single-launch grouped-TC gate/up GEMM (ZINC_MOE_TC). Stubs on dense qwen35.
    padded_order: CudaBuffer, // [P + 64*n_experts] u32 ((token<<16|slot) or INV)
    tile_expert: CudaBuffer, // [(P + 64*n_experts)/64] u32 (expert id per 64-tile)
    blocks: CudaBuffer, // the memory its block groups share, if they do (allocBatch)
};

/// Effort 28 4c: token-major [B, dim] activation scratch for batched decode.
/// Distinct from the single-token scratch on ForwardCuda — additive, never
/// aliases it. Sized to the per-row max over the attention / SSM / FFN blocks so
/// every batched projection (and the per-row inner on row b's slice) has room.
const DecodeBatch = struct {
    b_cap: u32,
    hidden: CudaBuffer, // [B, n_embd] residual stream
    norm: CudaBuffer, // [B, n_embd] pre-block rms norm
    qfull: CudaBuffer, // [B, 2*q_dim] packed [Q|gate] (attn)
    q: CudaBuffer, // [B, q_dim]
    k: CudaBuffer, // [B, kv_dim]
    v: CudaBuffer, // [B, kv_dim]
    gate: CudaBuffer, // [B, max(q_dim, d_inner, n_ff)] attn gate / ssm z / ffn gate
    attn_out: CudaBuffer, // [B, max(q_dim, conv_channels, d_inner)] attn out / ssm qkv / delta_out
    swiglu: CudaBuffer, // [B, max(n_ff, conv_channels, d_inner)] conv_out / gated_norm / ffn swiglu
    up: CudaBuffer, // [B, n_ff] ffn up
    alpha: CudaBuffer, // [B, dt_rank] ssm alpha
    beta: CudaBuffer, // [B, dt_rank] ssm beta
    ssm_delta: CudaBuffer, // [B, d_inner] ssm delta-net output (dedicated stride)
    ssm_y: CudaBuffer, // [B, d_inner] ssm gated-norm output → out-proj
    ffn_norm: CudaBuffer, // [B, n_embd] ffn pre-norm
    moe_down: CudaBuffer, // [B, n_embd] batched MoE shared-expert down output (pre-scale)
    moe_gate_scalar: CudaBuffer, // [B] batched MoE shared-expert sigmoid gate logit
    // Effort 29 T3: fp16 scratch for the B>27 serving-decode cuBLAS GEMM (one
    // dequant'd weight at a time + the B activation columns). Sized like the
    // prefill BatchScratch's w_f16/act_f16 (largest decode weight / B*max_k).
    w_f16: CudaBuffer, // [max_w] one dequant'd weight (fp16) for cuBLAS
    act_f16: CudaBuffer, // [B, max_k] fp16 activation column block for cuBLAS

    fn alloc(ctx: ?*shim.CudaCtx, d: Derived, b_cap: u32) !DecodeBatch {
        const f4 = @sizeOf(f32);
        const dt = @max(@as(u32, 1), d.dt_rank);
        const di = @max(@as(u32, 1), d.d_inner);
        const gate_n = @max(d.q_dim, @max(d.d_inner, d.n_ff));
        const aout_n = @max(d.q_dim, @max(d.conv_channels, d.d_inner));
        const swig_n = @max(d.n_ff, @max(d.conv_channels, d.d_inner));
        const max_k = @max(@max(d.n_embd, d.q_dim), @max(d.d_inner, d.n_ff));
        const max_w = @max(@max(d.conv_channels, 2 * d.q_dim), d.n_ff) * @max(d.n_embd, d.n_ff);
        return .{
            .b_cap = b_cap,
            .hidden = try buffer.createBuffer(ctx, b_cap * d.n_embd * f4),
            .norm = try buffer.createBuffer(ctx, b_cap * d.n_embd * f4),
            .qfull = try buffer.createBuffer(ctx, b_cap * 2 * d.q_dim * f4),
            .q = try buffer.createBuffer(ctx, b_cap * d.q_dim * f4),
            .k = try buffer.createBuffer(ctx, b_cap * d.kv_dim * f4),
            .v = try buffer.createBuffer(ctx, b_cap * d.kv_dim * f4),
            .gate = try buffer.createBuffer(ctx, b_cap * gate_n * f4),
            .attn_out = try buffer.createBuffer(ctx, b_cap * aout_n * f4),
            .swiglu = try buffer.createBuffer(ctx, b_cap * swig_n * f4),
            .up = try buffer.createBuffer(ctx, b_cap * d.n_ff * f4),
            .alpha = try buffer.createBuffer(ctx, b_cap * dt * f4),
            .beta = try buffer.createBuffer(ctx, b_cap * dt * f4),
            .ssm_delta = try buffer.createBuffer(ctx, b_cap * di * f4),
            .ssm_y = try buffer.createBuffer(ctx, b_cap * di * f4),
            .ffn_norm = try buffer.createBuffer(ctx, b_cap * d.n_embd * f4),
            .moe_down = try buffer.createBuffer(ctx, b_cap * d.n_embd * f4),
            .moe_gate_scalar = try buffer.createBuffer(ctx, b_cap * f4),
            .w_f16 = try buffer.createBuffer(ctx, max_w * @sizeOf(u16)),
            .act_f16 = try buffer.createBuffer(ctx, b_cap * max_k * @sizeOf(u16)),
        };
    }

    fn free(self: *DecodeBatch) void {
        inline for (.{ &self.hidden, &self.norm, &self.qfull, &self.q, &self.k, &self.v, &self.gate, &self.attn_out, &self.swiglu, &self.up, &self.alpha, &self.beta, &self.ssm_delta, &self.ssm_y, &self.ffn_norm, &self.moe_down, &self.moe_gate_scalar, &self.w_f16, &self.act_f16 }) |b| {
            buffer.freeBuffer(b);
        }
    }
};

/// Drafts per MTP cycle at most (Qwen4; its verify kernels take up to 8 rows).
/// Rows of a verify, seed included: Qwen4's MTP head drafts up to
/// q4_mtp_head_max_draft tokens, and prompt lookup up to mtp_max_draft.
const mtp_max_verify: u32 = 64;
const mtp_max_draft: u32 = mtp_max_verify - 1;
const q4_mtp_head_max_draft: u32 = qwen4_draft_count.max_draft;
/// Verify rows whose recurrent state is recorded after each row, so a
/// rejection restores the accepted row's state directly.
const spec_history_rows: u32 = 7;
/// Verify rows that use the bit-identical multi-token decode kernels and
/// record per-row state. A larger (prompt-lookup) verify runs prefill's
/// kernels, which cost little more per row, from a state snapshot: after a
/// rejection it restores the snapshot and replays the accepted tokens.
const q4_verify_btok_max_rows: u32 = spec_history_rows + 1;
/// eh_proj rows (tokens x hyper-connection streams) up to which a Qwen4 MTP
/// catch-up uses the bit-identical btok kernels.
const q4_catchup_btok_max_rows: u32 = 27;
/// Drafts per Qwen3.x MTP cycle at most: its paired verify kernels take 2..4 rows.
const mtp_qwen3_max_draft: u32 = 3;
const mtp_qwen3_max_verify: u32 = mtp_qwen3_max_draft + 1;
comptime {
    // The memory estimate sizes the hybrids' MTP state from these.
    std.debug.assert(native_memory_estimate.hybrid_mtp_draft_rows == mtp_qwen3_max_draft);
    std.debug.assert(native_memory_estimate.hybrid_mtp_verify_rows == mtp_max_verify);
}
/// Most tokens a Qwen4 MoE verify batch runs through the decode wave kernels.
const moe_verify_max_t: u32 = 8;
/// dmmv_multi4_btok8_p's block: 14 waves, so two blocks (64 KB of LDS
/// each) fit a gfx12 WGP at its ~200 VGPRs.
const btok8_p_block: u32 = 448;
/// Row counts below eight whose slot passes (and MTP verifies) take
/// dmmv_multi4_btok<T>_p, and dmmv_q8_0_btok<T>_ph for the Q8_0 out
/// projections, in place of the _tr kernels (the same words). The rest
/// measured no faster in a slot pass: multi4 below six rows, and the out
/// projection at four rows (0.2-2.1% slower at four slots, though faster
/// alone).
const btok_p_row_counts = [_]u32{ 6, 7 };
const btok_ph_row_counts = [_]u32{ 2, 3, 5, 6, 7 };
fn btokRowsIndex(comptime counts: []const u32, T: u32) ?usize {
    inline for (counts, 0..) |t, i| if (t == T) return i;
    return null;
}
/// dmmv_q8_0_btok8_ph's block: eight waves.
const btok8_ph_block: u32 = 256;
/// Host copies for one ZINC_FITQ_CHECK comparison.
const FitqCheck = struct {
    x: []f32,
    before: []f32,
    routing: []u32,

    fn deinit(self: *FitqCheck, a: std.mem.Allocator) void {
        a.free(self.x);
        a.free(self.before);
        a.free(self.routing);
    }
};

/// Row r of a Q8_0 matrix with K columns, dotted with x in fp64.
fn q8RowDot(bytes: []const u8, r: usize, K: usize, x: []const f32) f64 {
    const nb = K / 32;
    const row = bytes[r * nb * 34 ..][0 .. nb * 34];
    var acc: f64 = 0;
    for (0..nb) |b| {
        const blk = row[b * 34 ..][0..34];
        const dh: f16 = @bitCast(std.mem.readInt(u16, blk[0..2], .little));
        var part: f64 = 0;
        for (0..32) |i| part += @as(f64, @floatFromInt(@as(i8, @bitCast(blk[2 + i])))) * x[b * 32 + i];
        acc += @as(f64, @floatCast(dh)) * part;
    }
    return acc;
}

/// Tokens of the FITQ scratch for decode and verify rows.
const fitq_max_t: u32 = moe_verify_max_t;

/// Device scratch of the FITQ expert kernels for `cap` tokens: fitq_max_t
/// for decode and verify, grown to a prompt chunk by grouped prefill.
const FitqScratch = struct {
    cap: u32,
    xa: CudaBuffer, // int8 rotated FFN input [T, n_embd]
    xs: CudaBuffer, // its scale pairs [T, 2]
    yt_gu: CudaBuffer, // routed gate/up, rotated basis [T, n_used, 2 n_ff]
    da: CudaBuffer, // int8 rotated down input [T, n_used, n_ff]
    ds: CudaBuffer, // its scale pairs [T, n_used, 2]
    yt_dn: CudaBuffer, // routed down, rotated basis [T, n_used, n_embd]
    sh_act: CudaBuffer, // shared-expert SwiGLU [T, shexp_ff]
    gs: CudaBuffer, // shared-expert gate logits [T]
    sh_out: CudaBuffer, // gated shared-expert output [T, n_embd]
    /// Waves splitting each tile row's K tiles in the decode gate/up and down
    /// kernels (2, 4 or 8; a block holds 8 / ks tile rows, which must divide
    /// the n_ff / 8 gate/up and n_embd / 16 down tile rows: the loader's
    /// n_ff % 16 allows ks = 4 or 8). R9700, Qwen4 decode: 4 and 4 beat 8 and
    /// 8 by 2.5% (any setting is bit-identical).
    gu_ks: u32 = 4,
    dn_ks: u32 = 4,

    const names = [_][]const u8{ "xa", "xs", "yt_gu", "da", "ds", "yt_dn", "sh_act", "gs", "sh_out" };

    fn bytes(d: anytype, T: u32) [names.len]usize {
        const t: usize = T;
        const nu: usize = d.n_experts_used;
        const f4 = @sizeOf(f32);
        return .{ t * d.n_embd, t * 2 * f4, t * nu * 2 * d.n_ff * f4, t * nu * d.n_ff, t * nu * 2 * f4, t * nu * d.n_embd * f4, t * d.shexp_ff * f4, t * f4, t * d.n_embd * f4 };
    }

    /// Check that every FITQ layer has the trunk tensors the kernels read
    /// (moeWaveOk's Q8_0 shared expert, F32 router and gate) and allocate.
    fn init(guard: anytype, fwd: *const ForwardCuda) !FitqScratch {
        const d = fwd.d;
        const model = fwd.model;
        for (0..model.fitq.?.layers.len) |l| {
            const L: u32 = @intCast(l);
            const q8 = [_][]const u8{ "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight" };
            for (q8) |name| {
                const t = model.getLayer(L, name) orelse return fitqUnsupported(L, name);
                if (t.info.type_ != .q8_0) return fitqUnsupported(L, name);
            }
            for ([_][]const u8{ "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight" }) |name| {
                const t = model.getLayer(L, name) orelse return fitqUnsupported(L, name);
                if (t.info.type_ != .f32) return fitqUnsupported(L, name);
            }
        }
        if (d.n_experts > 256 or d.n_experts_used > 32 or d.shexp_ff % 32 != 0) return fitqUnsupported(0, "router");
        var self: FitqScratch = undefined;
        self.cap = fitq_max_t;
        self.gu_ks = 4;
        self.dn_ks = 4;
        const sizes = bytes(d, fitq_max_t);
        inline for (names, 0..) |n, i| @field(self, n) = try guard.createBuffer(sizes[i]);
        return self;
    }

    /// Reallocate for at least T tokens (contents are not kept).
    fn ensure(self: *FitqScratch, ctx: anytype, d: anytype, T: u32) !void {
        if (T <= self.cap) return;
        var next: FitqScratch = undefined;
        next.cap = T;
        next.gu_ks = self.gu_ks;
        next.dn_ks = self.dn_ks;
        const sizes = bytes(d, T);
        var made: usize = 0;
        errdefer {
            inline for (names, 0..) |n, i| {
                if (i < made) buffer.freeBuffer(&@field(next, n));
            }
        }
        inline for (names, 0..) |n, i| {
            @field(next, n) = try buffer.createBuffer(ctx, sizes[i]);
            made += 1;
        }
        self.deinit();
        self.* = next;
    }

    fn deinit(self: *FitqScratch) void {
        inline for (names) |n| buffer.freeBuffer(&@field(self, n));
    }
};

fn fitqUnsupported(L: u32, name: []const u8) error{UnsupportedModel} {
    log.err("FITQ experts need the GGUF's Q8_0 shared expert and F32 router (at most 256 experts, 32 used); layer {d} {s} does not fit", .{ L, name });
    return error.UnsupportedModel;
}
/// Words of the expert table moe_router_topk writes for a grouped verify:
/// a 4-word header, then 4 words per distinct expert (at most 8 per token).
const moe_group_words: u32 = 4 + 4 * moe_verify_max_t * 8;
/// Verifies of at least this many rows run gate/up grouped by expert: one
/// dequantization per expert row for every token routed to it (R9700, T=5:
/// 90.6 -> 73.6 us a layer; at T=2 it only pays for the router's table).
const moe_grouped_min_t: u32 = 3;
const mtp_default_drafts: u32 = 3;

/// Lazily allocated state for Qwen3.8's appended NextN block. The target's
/// attention KV remains in ForwardCuda's ordinary layer arrays; this owns only
/// rollback rows for recurrent layers and the small host/device staging used
/// by draft/verify cycles.
const MtpState = struct {
    // [row][layer]: recurrent/conv state after verify row `row` (every row but
    // the last). Each is sized like the live state so a rejection can swap it
    // with ssm_state/ssm_conv_state instead of copying. Rows past the model's
    // draft limit stay empty.
    recurrent_rows: [spec_history_rows][]CudaBuffer,
    conv_rows: [spec_history_rows][]CudaBuffer,
    /// [layer], Qwen4 with ZINC_SSM_PINGPONG: a verify scans with
    /// ssm_decode_fused_pp from the live state into pp_prev[layer], then the
    /// two trade places, so pp_prev holds the state before the verify and
    /// pp_vec each row's update vectors; a rejection replays the accepted
    /// rows from them (ssm_state_rollback). recurrent_rows then hold one
    /// value a layer. Empty otherwise.
    pp_prev: []CudaBuffer = &.{},
    pp_vec: []CudaBuffer = &.{},
    /// The last verify scanned with ssm_decode_fused_pp.
    pp_used: bool = false,
    /// Rows of the last ping-pong verify that a rejection kept but the live
    /// state does not have yet (0: none), in the layers marked in
    /// pp_pending_layer. Such a layer's live state still holds the state
    /// after every row, pp_prev the one before the verify and pp_vec its
    /// vectors. The next verify replays them in its own scan
    /// (ssm_decode_fused_pp_replay), layer by layer; anything else that
    /// reads, copies or replaces the recurrent state first calls
    /// settleSsmRollback.
    pp_pending: u32 = 0,
    /// [layer]: the layer still has pp_pending's replay to do.
    pp_pending_layer: []bool = &.{},
    conv_off_snapshot: []u32,
    verify_logits: CudaBuffer, // [mtp_max_verify, vocab] (Qwen4: draftLimit() + 1 rows)
    verify_argmax: CudaBuffer, // [mtp_max_verify] u32
    // [mtp_max_verify] u32: seed then each chained draft; the verify batch
    // embeds straight from it.
    verify_tokens: CudaBuffer,
    h_input: CudaBuffer, // one target/MTP hidden row for single-token drafting
    pending_h: []f32, // normalized target hidden preceding the next seed token
    target_h: []f32, // downloaded verification h rows
    pair_h: []f32, // shifted h rows paired with accepted target tokens
    /// Qwen4's MTP block keeps its h rows on the device.
    q4: ?Q4Mtp = null,
    /// Draft LM-head rows for the current request (restricted prefix or all).
    draft_vocab: mtp_draft_vocab.DraftVocab,
    /// Owned control/user-defined token flags that `draft_vocab` borrows.
    special_tokens: ?[]bool = null,
    primed: bool = false,
    cycles: u32 = 0,
    drafted: u32 = 0,
    accepted: u32 = 0,
    // Per-position acceptance estimates (exponential moving averages) that
    // pick two or three drafts per cycle.
    ema_p1: f32 = 0.7,
    ema_p2: f32 = 0.6,
    ema_p3: f32 = 0.5,
    p3_observed: u32 = 0,
    draft_ns: u64 = 0,
    target_ns: u64 = 0,
    restore_ns: u64 = 0,
    catchup_ns: u64 = 0,

    /// The entry for layer `li` that holds `handle`: where a cycle put the
    /// recurrent state's buffer when it took another as the live one.
    fn recurrentHolding(self: *MtpState, li: usize, handle: ?*shim.CudaBuf) ?*CudaBuffer {
        if (holding(&.{self.pp_prev}, li, handle)) |b| return b;
        if (self.q4) |*q| if (holding(&.{q.snap_rec}, li, handle)) |b| return b;
        return holding(&self.recurrent_rows, li, handle);
    }

    /// recurrentHolding for the convolution state.
    fn convHolding(self: *MtpState, li: usize, handle: ?*shim.CudaBuf) ?*CudaBuffer {
        if (self.q4) |*q| if (holding(&.{q.snap_conv}, li, handle)) |b| return b;
        return holding(&self.conv_rows, li, handle);
    }

    fn holding(lists: []const []CudaBuffer, li: usize, handle: ?*shim.CudaBuf) ?*CudaBuffer {
        for (lists) |bufs| if (li < bufs.len and bufs[li].handle == handle) return &bufs[li];
        return null;
    }

    fn deinit(self: *MtpState, allocator: std.mem.Allocator) void {
        for (&self.recurrent_rows, &self.conv_rows) |rec, conv| {
            for (rec) |*b| buffer.freeBuffer(b);
            for (conv) |*b| buffer.freeBuffer(b);
            allocator.free(rec);
            allocator.free(conv);
        }
        freeLayerBuffers(allocator, &self.pp_prev);
        freeLayerBuffers(allocator, &self.pp_vec);
        allocator.free(self.pp_pending_layer);
        allocator.free(self.conv_off_snapshot);
        buffer.freeBuffer(&self.verify_logits);
        buffer.freeBuffer(&self.verify_argmax);
        buffer.freeBuffer(&self.verify_tokens);
        buffer.freeBuffer(&self.h_input);
        allocator.free(self.pending_h);
        allocator.free(self.target_h);
        allocator.free(self.pair_h);
        if (self.q4) |*q| q.deinit(allocator);
        if (self.special_tokens) |m| allocator.free(m);
        self.* = undefined;
    }
};

/// Device state of Qwen4's MTP block (a NextN sidecar's blk.{n_layers}). Its h
/// is the target's hc-wide residual (hc * n_embd values) before the head mixer.
const Q4Mtp = struct {
    /// Batch scratch of the block's catch-up passes. It trades places with the
    /// Qwen4 state's batch scratch while one runs, so the target's residual
    /// rows there stay readable.
    sc: ?qwen4_cuda.Scratch,
    /// Rows per catch-up pass.
    cap: u32,
    /// eh_proj input: [enorm(e) ; hnorm(h)_s], cap * hc rows of 2 * n_embd.
    ehin: CudaBuffer,
    /// The target residual before the next seed token.
    pending: CudaBuffer,
    /// The verify batch's residual rows.
    target: CudaBuffer,
    /// A zero h for the first prompt position.
    zero: CudaBuffer,
    /// The PLE convolution history from before the verify batch.
    ple_snap: CudaBuffer,
    /// The MTP head's adaptive draft count (its estimates outlive requests).
    adapt: qwen4_draft_count.DraftCount = .{},
    /// How many of the block drafter's proposals to verify (`dflash`), for one
    /// request and for several in a pass.
    block: qwen4_draft_count.BlockCount = .{},
    pass: qwen4_draft_count.PassCount = .{},
    /// ZINC_MTP_ADAPT_LOG=1: print every MTP head cycle's draft count,
    /// acceptance and time, and the estimates every 32 cycles, to stderr.
    adapt_log: bool = false,
    /// The committed tokens (prompt, then output) while they track the
    /// cycle positions; prompt lookup drafts from them.
    history: std.ArrayList(u32) = .empty,
    history_ok: bool = false,
    copies: CopyRun = .{},
    /// Tokens copied in a row before the first long verify.
    first_long: u32 = LookupRun.first_long,
    lookup_cycles: u32 = 0,
    lookup_drafted: u32 = 0,
    lookup_accepted: u32 = 0,
    /// Lookup proposals dropped because the MTP head's first draft differed.
    lookup_vetoed: u32 = 0,
    /// The recurrent and convolution state from before a verify longer than
    /// q4_verify_btok_max_rows, one buffer per layer.
    snap_rec: []CudaBuffer = &.{},
    snap_conv: []CudaBuffer = &.{},

    /// Restart the history at a primed prompt, whose pictures' tokens are all
    /// `picture` in it: a draft copied from there must be of the vocabulary.
    fn resetHistory(self: *Q4Mtp, allocator: std.mem.Allocator, prompt: []const u32, picture: u32) void {
        self.history.clearRetainingCapacity();
        self.history_ok = true;
        self.history.appendSlice(allocator, prompt) catch {
            self.history_ok = false;
        };
        for (self.history.items) |*id| if (isPicture(id.*)) {
            id.* = picture;
        };
        self.copies = .{ .lookup = .{ .first = self.first_long, .long_after = self.first_long } };
    }

    /// Record `seed` at `pos` and copy drafts for the tokens after it
    /// (CopyRun.propose).
    /// @returns The number of drafts written; 0 means draft with the MTP head.
    fn lookupDrafts(self: *Q4Mtp, allocator: std.mem.Allocator, seed: u32, pos: u32, limit: u32, eos_id: u32, out: []u32) u32 {
        if (!self.history_ok or self.history.items.len != pos) {
            self.history_ok = false;
            return 0;
        }
        self.history.append(allocator, seed) catch {
            self.history_ok = false;
            return 0;
        };
        return self.copies.propose(self.history.items, limit, eos_id, out);
    }

    /// Commit a cycle's accepted drafts; `lookup`: they were copies.
    fn commitDrafts(self: *Q4Mtp, allocator: std.mem.Allocator, accepted: []const u32, lookup: bool, drafted: u32) void {
        if (self.history_ok) self.history.appendSlice(allocator, accepted) catch {
            self.history_ok = false;
        };
        self.copies.commit(lookup, drafted, @intCast(accepted.len));
    }

    fn deinit(self: *Q4Mtp, allocator: std.mem.Allocator) void {
        if (self.sc) |*sc| qwen4_cuda.State.destroyScratch(sc);
        inline for (.{ &self.ehin, &self.pending, &self.target, &self.zero, &self.ple_snap }) |b| buffer.freeBuffer(b);
        self.history.deinit(allocator);
        freeStateRow(allocator, &self.snap_rec, &self.snap_conv);
    }
};

/// Drafts copied from where the last tokens of a text stood in it before.
const CopyRun = struct {
    /// Drafts per cycle, from the run of copied tokens.
    lookup: LookupRun = .{},
    /// Consecutive cycles whose copies were all wrong, and the cycles left
    /// before copying is tried again after two of them.
    misses: u32 = 0,
    cooldown: u32 = 0,

    /// When the end of `text` occurred in it before, at least
    /// q4_lookup_min_len tokens long, write what followed it there to `out`:
    /// at most `limit` tokens, through the first EOS and short of a picture.
    /// @returns The number of drafts written.
    fn propose(self: *CopyRun, text: []const u32, limit: u32, eos_id: u32, out: []u32) u32 {
        if (!envFlag("ZINC_MTP_LOOKUP", true)) return 0;
        if (self.cooldown > 0) {
            self.cooldown -= 1;
            return 0;
        }
        const match = prompt_lookup.findSuffixMatch(text, q4_lookup_min_len, 32, q4_lookup_window) orelse return 0;
        // ZINC_MTP_LOOKUP_MAX=7 keeps every verify on the bit-identical
        // multi-token decode kernels; longer ones run prefill's.
        const cap = @max(@as(u32, 1), envU32("ZINC_MTP_LOOKUP_MAX", mtp_max_draft));
        const n = @min(limit, self.lookup.drafts, cap, @as(u32, @intCast(out.len)));
        _ = prompt_lookup.copyContinuation(text, match, out[0..n]);
        for (out[0..n], 0..) |t, i| {
            if (isPicture(t)) return LookupRun.worth(@intCast(i));
            if (t == eos_id) return LookupRun.worth(@intCast(i + 1));
        }
        return LookupRun.worth(n);
    }

    /// A cycle ended. If it verified `drafted` copies, of which `accepted` were
    /// right, set the next one's count, and pause after repeated misses.
    fn commit(self: *CopyRun, copied: bool, drafted: u32, accepted: u32) void {
        if (!copied) return self.lookup.stop();
        self.lookup.commit(drafted, accepted);
        self.misses = if (accepted > 0) 0 else self.misses + 1;
        if (self.misses < 2) return;
        self.misses = 0;
        self.cooldown = 16;
    }
};

/// Prompt lookup's draft count. A verify of up to 8 rows runs decode's
/// kernels, a longer one prefill's, which take about as long for 16 rows as
/// for 64: on the R9700 45 to 50 ms against 14 for 8 rows, and on an RX 9070 XT
/// that fetches its experts over PCIe 4.0 x4 95 to 175 ms against 36 to 60. A
/// rejection in a long one also runs the accepted rows again. So lookup stays
/// at 7 drafts until enough tokens in a row were copied, and then drafts the
/// most at once.
///
/// With the expert cache it waits longer. Over PCIe 4.0 x16, 64 rows take 95 ms
/// there and 8 take 16, so a long copy saves 30 ms when it is right and costs
/// 125 when it breaks off early. From 21 tokens on that made a summary of 60,000
/// tokens 11% slower and one of 290,000 a fifth; from 126 on none was wrong, and
/// a copied text kept most of what the long ones gain (640 against 490 tok/s).
const LookupRun = struct {
    /// Drafts of the next lookup cycle.
    drafts: u32 = short,
    /// Lookup tokens accepted since a cycle last rejected one.
    tokens: u32 = 0,
    /// Tokens in a row before a long verify: `first` to begin with, and twice as
    /// many each time one fails.
    long_after: u32 = first_long,
    first: u32 = first_long,

    const least = 3;
    const short = 7;
    const long = mtp_max_draft;
    const first_long = 3 * short;
    const first_long_cached = 18 * short;
    /// Fewer drafts than this take longer in one verify than in short ones.
    const least_long = 32;

    /// Of `n` drafts, those to verify at once.
    fn worth(n: u32) u32 {
        return if (n > short and n < least_long) short else n;
    }

    /// Whether the last cycle copied enough to do without the MTP head's word.
    fn trusted(self: *const LookupRun) bool {
        return self.tokens >= short;
    }

    /// A lookup cycle had `accepted` of its `drafted` tokens accepted.
    fn commit(self: *LookupRun, drafted: u32, accepted: u32) void {
        if (accepted < drafted) {
            if (drafted > short) self.long_after *|= 2;
            self.tokens = 0;
            self.drafts = if (accepted < short) least else short;
            return;
        }
        if (drafted > short) self.long_after = self.first;
        self.tokens +|= accepted;
        self.drafts = if (self.tokens >= self.long_after) long else short;
    }

    /// A cycle that copied nothing ends the run.
    fn stop(self: *LookupRun) void {
        self.tokens = 0;
        self.drafts = @min(self.drafts, short);
    }
};

test "prompt lookup drafts the most only after a run of copied tokens" {
    var run: LookupRun = .{};
    try std.testing.expect(!run.trusted());
    for ([_][3]u32{
        // drafted, accepted, then the next count
        .{ 7, 7, 7 },
        .{ 7, 7, 7 },
        .{ 7, 7, 63 },
        .{ 63, 63, 63 },
        // A rejection ends the run, and the next long verify waits twice as long.
        .{ 63, 30, 7 },
        .{ 7, 7, 7 },
        .{ 7, 7, 7 },
        .{ 7, 7, 7 },
        .{ 7, 7, 7 },
        .{ 7, 7, 7 },
        .{ 7, 7, 63 },
    }) |c| {
        run.commit(c[0], c[1]);
        try std.testing.expectEqual(c[2], run.drafts);
        try std.testing.expectEqual(c[0] == c[1], run.trusted());
    }
    // So does a cycle that copied nothing.
    run.stop();
    try std.testing.expectEqual(@as(u32, 7), run.drafts);
    try std.testing.expect(!run.trusted());
    run.commit(7, 2);
    try std.testing.expectEqual(@as(u32, 3), run.drafts);
    run.commit(3, 3);
    try std.testing.expectEqual(@as(u32, 7), run.drafts);
    // Where a limit keeps the cycles short, a run stays one.
    run = .{};
    for (0..9) |_| run.commit(7, 7);
    try std.testing.expectEqual(@as(u32, 63), run.drafts);
    try std.testing.expect(run.trusted());
}

test "with the expert cache a long copy waits for a longer run" {
    const first = LookupRun.first_long_cached;
    var run: LookupRun = .{ .first = first, .long_after = first };
    for (0..17) |_| run.commit(7, 7);
    try std.testing.expectEqual(@as(u32, 7), run.drafts);
    run.commit(7, 7);
    try std.testing.expectEqual(@as(u32, 63), run.drafts);
    // One that fails doubles the wait, one that is right ends that.
    run.commit(63, 20);
    try std.testing.expectEqual(2 * first, run.long_after);
    run.commit(63, 63);
    try std.testing.expectEqual(first, run.long_after);
}

test "a copy is verified in short pieces unless it is long" {
    // 40 tokens that repeat; the last 35 were there before.
    var text: [75]u32 = undefined;
    for (&text, 0..) |*t, i| t.* = @intCast(100 + i % 40);
    var out: [63]u32 = undefined;
    for ([_][2]u32{
        // Which copied token is the EOS, and the drafts.
        .{ 5, 5 }, .{ 7, 7 }, .{ 8, 7 }, .{ 31, 7 }, .{ 32, 32 }, .{ 40, 40 },
    }) |c| {
        var copies: CopyRun = .{ .lookup = .{ .drafts = 63 } };
        try std.testing.expectEqual(c[1], copies.propose(&text, 63, 100 + (34 + c[0]) % 40, &out));
    }
    // So does the room that is left for the reply.
    for ([_][2]u32{ .{ 6, 6 }, .{ 20, 7 }, .{ 40, 40 }, .{ 63, 63 } }) |c| {
        var copies: CopyRun = .{ .lookup = .{ .drafts = 63 } };
        try std.testing.expectEqual(c[1], copies.propose(&text, c[0], 0, &out));
    }
}

/// Free per-layer device buffers (allocLayerBuffers) and empty the slice.
fn freeLayerBuffers(allocator: std.mem.Allocator, bufs: *[]CudaBuffer) void {
    for (bufs.*) |*b| buffer.freeBuffer(b);
    if (bufs.len > 0) allocator.free(bufs.*);
    bufs.* = &.{};
}

/// Free one verify row's per-layer state buffers and empty the slices.
fn freeStateRow(allocator: std.mem.Allocator, rec: *[]CudaBuffer, conv: *[]CudaBuffer) void {
    for (rec.*) |*b| buffer.freeBuffer(b);
    for (conv.*) |*b| buffer.freeBuffer(b);
    if (rec.len > 0) allocator.free(rec.*);
    if (conv.len > 0) allocator.free(conv.*);
    rec.* = &.{};
    conv.* = &.{};
}

/// Prompt lookup drafts only from an earlier occurrence of at least this many
/// of the latest tokens: shorter matches in fresh text mostly mispredict.
const q4_lookup_min_len: u32 = 8;
/// How far back (tokens) prompt lookup searches.
const q4_lookup_window: usize = 1 << 17;

/// A verify batch's state-history buffers of layer `L`, one per row but the
/// last. Rows past the model's draft limit are never allocated and never
/// written (a kernel writes row t only below T - 1), so they repeat row 0.
fn specHistoryRows(rows: *const [spec_history_rows][]CudaBuffer, L: usize) [spec_history_rows]*const CudaBuffer {
    var out: [spec_history_rows]*const CudaBuffer = undefined;
    for (&out, rows) |*o, *row| o.* = if (row.len > 0) &row.*[L] else &rows[0][L];
    return out;
}

/// Tokens per Qwen4 MTP catch-up pass (prompt priming runs several).
const q4_mtp_catchup_rows: u32 = 256;
/// Rows of `host_rows`: a speculative verify's at most.
const host_rows_cap: u32 = mtp_max_verify;

pub const MtpCycleResult = struct {
    next_token: u32,
    n_drafted: u32,
    n_accepted: u32,
    drafts: [mtp_max_draft]u32,
};

pub const MtpPerf = struct {
    cycles: u32,
    draft_ms: f64,
    target_ms: f64,
    restore_ms: f64,
    catchup_ms: f64,
    /// Cycles whose drafts came from prompt lookup, and their draft counts.
    lookup_cycles: u32 = 0,
    lookup_drafted: u32 = 0,
    lookup_accepted: u32 = 0,
    lookup_vetoed: u32 = 0,
};

/// Most request slots Qwen4 serves at once.
const q4_max_slots: u32 = kv_storage.qwen4_max_slots;

/// Qwen4's per-sequence state for more than one request slot. Each backing
/// buffer holds one region per slot, and `useQ4Slot` points the ordinary
/// decode state (attention KV, SSM state and conv ring, the QSA indexer
/// caches, PLE's conv history and tokens) at one slot's regions, so prefill
/// and decode run unchanged on that slot. One slot keeps the ordinary state
/// and has no Q4Slots. Building one releases the ordinary buffers it replaces,
/// so it lives until the forward pass is deinitialized, and a later
/// allocSlotState that fits reuses it.
const Q4Slots = struct {
    n: u32,
    /// Positions each slot holds.
    ctx: u32,
    /// Positions from one slot's K/V and pooled index keys to the next one's,
    /// and from its raw index keys: `ctx` and what it keeps of them, unless
    /// `pool` needs whole pages.
    stride: u32,
    raw_stride: u32,
    /// State layers: the decoder's and any NextN block's.
    layers: u32,
    active: u32 = 0,
    /// Owning buffers, one per state layer (a zero handle where a layer keeps
    /// none), each holding `n` slot regions.
    kv_k: []CudaBuffer = &.{},
    kv_v: []CudaBuffer = &.{},
    ssm_state: []CudaBuffer = &.{},
    ssm_conv: []CudaBuffer = &.{},
    qsa_raw: []CudaBuffer = &.{},
    qsa_pooled: []CudaBuffer = &.{},
    ple_conv: CudaBuffer = .{ .handle = null, .size = 0 },
    /// Non-owning views of one slot's region, indexed [slot * layers + L].
    view_kv_k: []CudaBuffer = &.{},
    view_kv_v: []CudaBuffer = &.{},
    view_ssm_state: []CudaBuffer = &.{},
    view_ssm_conv: []CudaBuffer = &.{},
    view_qsa_raw: []CudaBuffer = &.{},
    view_qsa_pooled: []CudaBuffer = &.{},
    /// Indexed by slot.
    view_ple_conv: []CudaBuffer = &.{},
    /// PLE token history, [slot * ctx + pos], and the ordinary array it
    /// stands in for, restored on release.
    ple_tokens: []u32 = &.{},
    ple_tokens_own: ?[]u32 = null,
    /// Host conv ring offsets, [slot * layers + L].
    conv_off: []u32 = &.{},
    /// Each slot's prompt checkpoint (`promptCacheSlot`): a conversation that
    /// returns to its slot prefills only what follows it.
    prompt_caches: []?PromptCache = &.{},
    /// Whether rows of different slots decode in one pass (`q4DecodeRows`)
    /// rather than one after another, with that pass's head scores and tokens.
    batched: bool = false,
    logits: CudaBuffer = .{ .handle = null, .size = 0 },
    argmax: CudaBuffer = .{ .handle = null, .size = 0 },
    /// The rows' split-attention partials (`q4RowsAttention`): decode's
    /// attn_split layout for each of q4_max_slots rows. Empty without split
    /// attention.
    attn_rows: CudaBuffer = .{ .handle = null, .size = 0 },
    /// Whether a request that decodes alone may draft (`slotMtpResume`): the
    /// MTP block is there, and a pass of several slots can keep the rows it
    /// needs (`keepSlotRows`).
    can_draft: bool = false,
    /// Made by `mtpPrepare`.
    drafts: ?Q4SlotDrafts = null,
    /// The recurrent state's form in shared passes (use_slot_rings).
    rings: ?Q4SlotRings = null,
    /// Which slot has memory for how many of its rows, where the slots' whole
    /// contexts do not fit the device (slotsShareMemory). Null when each has
    /// memory for all of its own.
    pool: ?slot_pool.SlotPool = null,
    pool_bufs: []paged_rows.Buf = &.{},
    /// Device memory that rows pass through when they move (moveSlotRows).
    stage: CudaBuffer = .{ .handle = null, .size = 0 },

    fn deinit(self: *Q4Slots, allocator: std.mem.Allocator) void {
        if (self.pool) |*pool| pool.deinit(allocator);
        self.pool = null;
        allocator.free(self.pool_bufs);
        self.pool_bufs = &.{};
        buffer.freeBuffer(&self.stage);
        if (self.drafts) |*dr| dr.deinit();
        self.drafts = null;
        if (self.rings) |*rings| rings.deinit(allocator);
        self.rings = null;
        inline for (.{ &self.view_kv_k, &self.view_kv_v, &self.view_ssm_state, &self.view_ssm_conv, &self.view_qsa_raw, &self.view_qsa_pooled, &self.view_ple_conv, &self.kv_k, &self.kv_v, &self.ssm_state, &self.ssm_conv, &self.qsa_raw, &self.qsa_pooled }) |field| {
            for (field.*) |*b| buffer.freeBuffer(b);
            allocator.free(field.*);
            field.* = &.{};
        }
        buffer.freeBuffer(&self.ple_conv);
        buffer.freeBuffer(&self.logits);
        buffer.freeBuffer(&self.argmax);
        buffer.freeBuffer(&self.attn_rows);
        for (self.prompt_caches) |*cache| if (cache.*) |*c| c.deinit(allocator);
        allocator.free(self.prompt_caches);
        allocator.free(self.ple_tokens);
        allocator.free(self.conv_off);
        self.prompt_caches = &.{};
        self.ple_tokens = &.{};
        self.conv_off = &.{};
    }

    fn zeroed(allocator: std.mem.Allocator, n: usize) ![]CudaBuffer {
        const bufs = try allocator.alloc(CudaBuffer, n);
        @memset(bufs, std.mem.zeroes(CudaBuffer));
        return bufs;
    }

    /// Back `n` slots of `stride` bytes each with one buffer, and view each region.
    fn split(ctx: ?*shim.CudaCtx, n: u32, stride: usize, backing: *CudaBuffer, views: []CudaBuffer, at: usize, step: usize) !void {
        backing.* = try buffer.createBuffer(ctx, @as(usize, n) * stride);
        for (0..n) |slot| views[slot * step + at] = try buffer.aliasBuffer(backing, slot * stride, stride);
    }

    /// `split` for a cache: with `shared`, the buffer has addresses only, and
    /// `pool` gives them memory.
    fn splitCache(ctx: ?*shim.CudaCtx, shared: bool, n: u32, stride: usize, backing: *CudaBuffer, views: []CudaBuffer, at: usize, step: usize) !void {
        if (comptime is_rocm and !is_level_zero) if (shared) {
            backing.* = try buffer.reserveBuffer(ctx, @as(usize, n) * stride);
            for (0..n) |slot| views[slot * step + at] = try buffer.aliasBuffer(backing, slot * stride, stride);
            return;
        };
        return split(ctx, n, stride, backing, views, at, step);
    }
};

/// Positions whose K/V several Qwen4 request slots keep in device memory
/// together. ZINC_KV_DEVICE_TOKENS sets fewer, to test how they share them.
fn slotDeviceTokens() u32 {
    const forced = std.mem.alignForward(u32, envU32("ZINC_KV_DEVICE_TOKENS", 0), paged_rows.step);
    return if (forced > 0) forced else kv_storage.qwen4_q8_slot_budget;
}

/// Whether `n` Qwen4 request slots of `slot_ctx` positions share the memory of
/// slotDeviceTokens (slot_pool.zig) instead of having all of theirs. Beside the
/// expert cache they always do: experts have what no conversation needs.
fn slotsShareMemory(model: *const loader.Model, format: kv_storage.Format, n: u32, slot_ctx: u32) bool {
    if (comptime !is_rocm or is_level_zero) return false;
    return model.config.architecture == .qwen4 and format == .q8 and n > 1 and
        (model.expert_pool != null or @as(u64, n) * slot_ctx > slotDeviceTokens());
}

/// Device slots for the K/V blocks a prompt reads from system memory, where
/// request slots share device memory: 144 MiB. Prompts read the blocks past
/// them over the bus.
const slot_far_blocks: u32 = 32768;

/// The slots' recurrent state while they decode in shared passes, for each
/// recurrent layer: a ring of update vectors and one of convolution inputs a
/// slot, beside the state itself (slot_rings.zig). A slot enters at its first
/// shared pass (enterSlotRings) and leaves them when something reads or
/// replaces its ordinary state (settleSlotRings, dropSlotRings).
const Q4SlotRings = struct {
    /// [slots][slot_rings.conv_rows][conv_channels] and
    /// [slots][slot_rings.vec_rows][ssmVecStride], one buffer a recurrent layer.
    conv: []CudaBuffer = &.{},
    vec: []CudaBuffer = &.{},
    /// Non-owning views of one slot's rings, [slot * layers + L].
    view_conv: []CudaBuffer = &.{},
    view_vec: []CudaBuffer = &.{},
    slot: [q4_max_slots]slot_rings.Ring = @splat(.{}),
    /// The position each layer's state stands at, [slot * layers + L].
    base: []u32 = &.{},
    /// Each layer's number among the recurrent ones.
    order: []u32 = &.{},
    /// Every slot's PLE convolution history from before the last pass that had
    /// drafts (pleQ4Rows), and one slot's part of it.
    ple_before: CudaBuffer = .{ .handle = null, .size = 0 },
    view_ple_before: [q4_max_slots]CudaBuffer = @splat(.{ .handle = null, .size = 0 }),

    fn init(allocator: std.mem.Allocator, ctx: ?*shim.CudaCtx, n: u32, layer_is_attn: []const bool, d: Derived, ple_state_len: u32) !Q4SlotRings {
        const layers = layer_is_attn.len;
        var self: Q4SlotRings = .{};
        errdefer self.deinit(allocator);
        if (ple_state_len > 0) try Q4Slots.split(ctx, n, @as(usize, ple_state_len) * @sizeOf(f32), &self.ple_before, &self.view_ple_before, 0, 1);
        inline for (.{ &self.conv, &self.vec }) |field| field.* = try Q4Slots.zeroed(allocator, layers);
        inline for (.{ &self.view_conv, &self.view_vec }) |field| field.* = try Q4Slots.zeroed(allocator, n * layers);
        self.base = try allocator.alloc(u32, n * layers);
        @memset(self.base, 0);
        self.order = try allocator.alloc(u32, layers);
        var count: u32 = 0;
        for (layer_is_attn, self.order, 0..) |attn, *order, li| {
            order.* = count;
            if (attn) continue;
            count += 1;
            try Q4Slots.split(ctx, n, @as(usize, slot_rings.conv_rows) * d.conv_channels * @sizeOf(f32), &self.conv[li], self.view_conv, li, layers);
            try Q4Slots.split(ctx, n, @as(usize, slot_rings.vec_rows) * ssmVecStride(d.n_group) * @sizeOf(f32), &self.vec[li], self.view_vec, li, layers);
        }
        return self;
    }

    fn deinit(self: *Q4SlotRings, allocator: std.mem.Allocator) void {
        inline for (.{ &self.view_conv, &self.view_vec, &self.conv, &self.vec }) |field| {
            for (field.*) |*b| buffer.freeBuffer(b);
            allocator.free(field.*);
        }
        for (&self.view_ple_before) |*b| buffer.freeBuffer(b);
        buffer.freeBuffer(&self.ple_before);
        allocator.free(self.base);
        allocator.free(self.order);
        self.* = .{};
    }
};

/// Rows a slot's backlog has room for, one catch-up pass, and the rows after
/// which it runs through the MTP block: one slot's goes a pass, and the others
/// may grow by a row for each slot before them.
const q4_backlog_rows: u32 = q4_mtp_catchup_rows;
const q4_backlog_run: u32 = q4_backlog_rows - q4_max_slots;
/// The backlog's rows and the one before them.
const q4_slot_rows: u32 = 1 + q4_backlog_rows;

/// What Qwen4's request slots need to draft. MtpState's buffers serve the one
/// slot that runs drafting cycles, a request that decodes alone; its K/V and
/// indexer keys are the slot's own like every layer's. The MTP block must also
/// see each token of a pass of several slots beside the residual row before
/// it. So the pass keeps both in the slots' backlogs (`keepSlotRows`), which
/// run through the block many rows at a time (`drainSlotBacklog`), at the
/// latest when the slot drafts again: alone, or with the other requests
/// (`slotDraftCycle`). The block drafter needs none of this: it keeps a text for
/// every slot itself.
const Q4SlotDrafts = struct {
    /// [slots][q4_slot_rows]: residual rows of hc * n_embd values and their
    /// tokens (Q4SlotDraft.rows).
    rows: CudaBuffer = .{ .handle = null, .size = 0 },
    ids: CudaBuffer = .{ .handle = null, .size = 0 },
    /// Non-owning views of one slot's part of each, and of its first row: the
    /// residual row before the block's next token.
    view_pending: [q4_max_slots]CudaBuffer = @splat(.{ .handle = null, .size = 0 }),
    view_rows: [q4_max_slots]CudaBuffer = @splat(.{ .handle = null, .size = 0 }),
    view_ids: [q4_max_slots]CudaBuffer = @splat(.{ .handle = null, .size = 0 }),
    slot: [q4_max_slots]Q4SlotDraft = @splat(.{}),
    /// Drafts copied from each slot's own text, in passes of several slots.
    copies: [q4_max_slots]CopyRun = @splat(.{}),
    /// Counts the block drafter's cycles: not every request drafts in each.
    turn: u32 = 0,
    /// The slot whose request Q4Mtp's history and MtpState's draft vocabulary
    /// describe, and the tokens they have seen of it.
    history_slot: ?u32 = null,
    history_len: u32 = 0,

    /// `width`: a residual row's values, or 0 where the block drafter drafts.
    fn init(ctx: ?*shim.CudaCtx, n: u32, width: u32) !Q4SlotDrafts {
        var self: Q4SlotDrafts = .{};
        if (width == 0) return self;
        errdefer self.deinit();
        const row = @as(usize, width) * @sizeOf(f32);
        try Q4Slots.split(ctx, n, q4_slot_rows * row, &self.rows, &self.view_rows, 0, 1);
        try Q4Slots.split(ctx, n, @as(usize, q4_slot_rows) * @sizeOf(u32), &self.ids, &self.view_ids, 0, 1);
        for (self.view_pending[0..n], self.view_rows[0..n]) |*p, *r| p.* = try buffer.aliasBuffer(r, 0, row);
        return self;
    }

    fn deinit(self: *Q4SlotDrafts) void {
        for (&self.view_pending, &self.view_rows, &self.view_ids) |*p, *r, *i| {
            buffer.freeBuffer(p);
            buffer.freeBuffer(r);
            buffer.freeBuffer(i);
        }
        buffer.freeBuffer(&self.rows);
        buffer.freeBuffer(&self.ids);
    }
};

/// One request slot's part of Q4SlotDrafts on the host.
const Q4SlotDraft = struct {
    /// The prompt went through the MTP block, and since then every token
    /// either did or waits in the backlog.
    ready: bool = false,
    /// Positions the block has seen.
    covered: u32 = 0,
    /// Residual rows kept: those of the positions from covered - 1 on, the
    /// first of which the token at `covered` needs. None between the block's
    /// pass over the slot's newest token and the target's.
    rows: u32 = 0,
    /// The draft vocabulary's state after the prompt.
    vocab: mtp_draft_vocab.DraftVocab = .{ .rows = 0, .vocab = 0 },
    /// And after the reply's tokens before position `vocab_now_at`, once
    /// `vocabAt` ran (0: it did not).
    vocab_now: mtp_draft_vocab.DraftVocab = .{ .rows = 0, .vocab = 0 },
    vocab_now_at: u32 = 0,

    /// Take the row of the token at `pos`: its place among the slot's rows. A
    /// row that leaves a gap, or finds no room, ends the slot's drafting.
    fn keep(self: *Q4SlotDraft, pos: u32) ?u32 {
        if (!self.ready) return null;
        if (self.covered + self.rows != pos + 1 or self.rows == q4_slot_rows) {
            self.ready = false;
            return null;
        }
        defer self.rows += 1;
        return self.rows;
    }

    /// The backlog: tokens from `covered` on whose rows are here, and which
    /// the block has not seen.
    fn waiting(self: *const Q4SlotDraft) u32 {
        return self.rows -| 1;
    }

    /// Whether the slot can draft for the token at `pos`.
    fn reaches(self: *const Q4SlotDraft, pos: u32) bool {
        return self.ready and self.rows > 0 and self.covered + self.waiting() == pos;
    }

    /// The block has seen the whole backlog, and the last row moved to the
    /// first place.
    fn drained(self: *Q4SlotDraft) void {
        self.covered += self.waiting();
        self.rows = 1;
    }

    /// The block has seen the token at `pos` too, whose row the target's next
    /// pass makes.
    fn drafted(self: *Q4SlotDraft, pos: u32) void {
        self.covered = pos + 1;
        self.rows = 0;
    }

    /// The newest row was a wrong draft's: the next one takes its place.
    fn rejected(self: *Q4SlotDraft) void {
        if (!self.ready) return;
        std.debug.assert(self.rows > 1);
        self.rows -= 1;
    }

    /// The draft vocabulary's state before the last token of `output`, the
    /// reply to a prompt of `prompt_len` tokens.
    fn vocabAt(self: *Q4SlotDraft, prompt_len: u32, output: []const u32) mtp_draft_vocab.DraftVocab {
        const at = prompt_len + @as(u32, @intCast(output.len)) - 1;
        if (self.vocab_now_at < prompt_len or self.vocab_now_at > at) {
            self.vocab_now = self.vocab;
            self.vocab_now_at = prompt_len;
        }
        self.vocab_now.observe(output[self.vocab_now_at - prompt_len .. output.len - 1]);
        self.vocab_now_at = at;
        return self.vocab_now;
    }
};

test "a slot's backlog keeps consecutive rows and ends at a gap or without room" {
    var d: Q4SlotDraft = .{};
    try std.testing.expectEqual(@as(?u32, null), d.keep(10)); // not primed
    // After a prompt of ten tokens: the last one's row is there.
    d = .{ .ready = true, .covered = 10, .rows = 1 };
    try std.testing.expect(d.reaches(10) and !d.reaches(11));
    try std.testing.expectEqual(@as(?u32, 1), d.keep(10));
    try std.testing.expectEqual(@as(?u32, 2), d.keep(11));
    try std.testing.expect(d.reaches(12));
    try std.testing.expectEqual(@as(u32, 2), d.waiting());
    d.drained();
    try std.testing.expectEqual(@as(u32, 12), d.covered);
    try std.testing.expect(d.reaches(12));
    for (0..q4_backlog_rows) |i| try std.testing.expectEqual(@as(?u32, @intCast(1 + i)), d.keep(12 + @as(u32, @intCast(i))));
    try std.testing.expectEqual(@as(?u32, null), d.keep(12 + q4_backlog_rows));
    try std.testing.expect(!d.ready);
    d = .{ .ready = true, .covered = 5, .rows = 1 };
    try std.testing.expectEqual(@as(?u32, null), d.keep(6));
    try std.testing.expect(!d.ready and !d.reaches(5));
}

test "a rejected draft's row makes room for the token that takes its place" {
    var d: Q4SlotDraft = .{ .ready = true, .covered = 10, .rows = 1 };
    // The block drafts for the token at 10; its row and the draft's follow.
    d.drafted(10);
    try std.testing.expect(!d.reaches(10) and !d.reaches(11));
    try std.testing.expectEqual(@as(?u32, 0), d.keep(10));
    try std.testing.expectEqual(@as(?u32, 1), d.keep(11));
    d.rejected();
    // The next token stands at 11, and the block has seen all before it.
    try std.testing.expect(d.reaches(11) and !d.reaches(12));
    try std.testing.expectEqual(@as(u32, 0), d.waiting());
    // Its draft proves right: the block has yet to see that one.
    d.drafted(11);
    _ = d.keep(11);
    _ = d.keep(12);
    try std.testing.expect(d.reaches(13));
    try std.testing.expectEqual(@as(u32, 1), d.waiting());
    d.drained();
    try std.testing.expectEqual(@as(u32, 13), d.covered);
    // A slot that does not draft keeps nothing to take back.
    d.ready = false;
    d.rejected();
    try std.testing.expectEqual(@as(u32, 1), d.rows);
}

test "a slot's draft vocabulary follows its reply, from the prompt again for another reply" {
    var d: Q4SlotDraft = .{ .vocab = .{ .rows = 100, .vocab = 1000 } };
    const output: [40]u32 = @splat(500); // outside the 100 frequent ids
    try std.testing.expect(!d.vocabAt(7, output[0..1]).full);
    // Fifteen tokens before the last do not decide yet, sixteen do.
    try std.testing.expect(!d.vocabAt(7, output[0..10]).full);
    try std.testing.expect(!d.vocabAt(7, output[0..16]).full);
    try std.testing.expect(d.vocabAt(7, output[0..17]).full);
    try std.testing.expectEqual(@as(u32, 7 + 16), d.vocab_now_at);
    // A shorter reply is another one.
    try std.testing.expect(!d.vocabAt(7, output[0..5]).full);
}

/// One row of a Qwen4 multi-slot decode pass: the slot it decodes and the
/// position of its token.
const Q4Row = struct { slot: u32, pos: u32 };

/// Views of one row of the batch scratch, so a Qwen4 slot row can run
/// decode's one-row dispatches on it (`q4DecodeRows`).
const Q4RowViews = struct {
    const none: CudaBuffer = .{ .handle = null, .size = 0 };
    // Decode's one-row attention scratch, field for field.
    norm: CudaBuffer = none,
    qfull: CudaBuffer = none,
    k: CudaBuffer = none,
    v: CudaBuffer = none,
    q: CudaBuffer = none,
    gate: CudaBuffer = none,
    attn_out: CudaBuffer = none,
    // The SSM step's projections and output.
    qkv: CudaBuffer = none,
    alpha: CudaBuffer = none,
    beta: CudaBuffer = none,
    z: CudaBuffer = none,
    ssm_gn: CudaBuffer = none,
    // PLE's convolution inputs and the residual streams it adds to.
    ple_normed: CudaBuffer = none,
    ple_value: CudaBuffer = none,
    ple_gate: CudaBuffer = none,
    res: CudaBuffer = none,

    fn init(b: *const BatchScratch, sc: *const qwen4_cuda.Scratch, r: u32, d: Derived, st: *const qwen4_cuda.State) !Q4RowViews {
        var v: Q4RowViews = .{};
        errdefer v.deinit();
        v.norm = try rowView(&b.norm, r, d.n_embd);
        v.qfull = try rowView(&b.qfull, r, 2 * d.q_dim);
        v.k = try rowView(&b.k, r, d.kv_dim);
        v.v = try rowView(&b.v, r, d.kv_dim);
        v.q = try rowView(&b.q, r, d.q_dim);
        v.gate = try rowView(&b.attn_gate, r, d.q_dim);
        v.attn_out = try rowView(&b.attn_out, r, d.q_dim);
        v.qkv = try rowView(&b.qkv, r, d.conv_channels);
        v.alpha = try rowView(&b.alpha, r, d.dt_rank);
        v.beta = try rowView(&b.beta, r, d.dt_rank);
        v.z = try rowView(&b.z, r, d.d_inner);
        v.ssm_gn = try rowView(&b.ssm_gn, r, d.d_inner);
        if (sc.ple_normed.handle != null) { // the MTP block's scratch has none
            const hn = st.layout.hc * st.n;
            v.ple_normed = try rowView(&sc.ple_normed, r, hn);
            v.ple_value = try rowView(&sc.ple_value, r, st.n);
            v.ple_gate = try rowView(&sc.ple_gate, r, st.layout.hc);
            v.res = try rowView(&sc.res, r, hn);
        }
        return v;
    }

    fn rowView(base: *const CudaBuffer, r: u32, width: u32) !CudaBuffer {
        const bytes = @as(usize, width) * @sizeOf(f32);
        const view = try buffer.aliasBuffer(base, @as(usize, r) * bytes, bytes);
        std.debug.assert(!view.owns_handle);
        return view;
    }

    /// Release the views. They never own device memory (`aliasBuffer` sets
    /// `owns_handle = false`, asserted in `rowView`), so `freeBuffer` destroys
    /// only each view's wrapper, which must still be released to not leak.
    fn deinit(self: *Q4RowViews) void {
        inline for (@typeInfo(Q4RowViews).@"struct".field_names) |f| buffer.freeBuffer(&@field(self, f));
    }

    /// Exchange decode's one-row attention scratch with this row's views;
    /// a second call puts it back.
    fn swapDecodeScratch(self: *Q4RowViews, fwd: *ForwardCuda) void {
        std.mem.swap(CudaBuffer, &fwd.norm_buf, &self.norm);
        std.mem.swap(CudaBuffer, &fwd.qfull_buf, &self.qfull);
        std.mem.swap(CudaBuffer, &fwd.k_buf, &self.k);
        std.mem.swap(CudaBuffer, &fwd.v_buf, &self.v);
        std.mem.swap(CudaBuffer, &fwd.q_buf, &self.q);
        std.mem.swap(CudaBuffer, &fwd.gate_buf, &self.gate);
        std.mem.swap(CudaBuffer, &fwd.attn_out_buf, &self.attn_out);
    }
};

/// Where a Qwen4 slot pass's input tokens come from (slotPassBegin): the
/// host, or the tokens the pass recorded before it writes on the device, for
/// the same slots in the same row order.
pub const SlotPassTokens = union(enum) {
    host: []const u32,
    previous,
};

/// A Qwen4 slot pass whose first layers are recorded (q4PassBegin) and whose
/// layers from `resume_layer` on wait for its tokens on the host
/// (q4PassContinue), with the policy the pass replaced, restored when it
/// closes (q4PassClose).
const Q4OpenPass = struct {
    B: u32,
    rows: [q4_max_slots]Q4Row = undefined,
    views: [q4_max_slots]Q4RowViews = @splat(.{}),
    /// The first layer that reads the tokens on the host (PLE's), or
    /// n_layers.
    resume_layer: u32,
    moe_batched: bool,
    saved_spec: bool,
    saved_fuse: bool,
    saved_tc: bool,
    saved_tc_forced: bool,
    saved_tc_min_t: u32,

    /// Whether some of its rows are drafts: a slot has several rows then.
    fn drafts(self: *const Q4OpenPass) bool {
        for (self.rows[1..self.B], self.rows[0 .. self.B - 1]) |row, before| if (row.slot == before.slot) return true;
        return false;
    }
};

/// A Qwen4 slot pass recorded to its end: `done` completes once its tokens
/// have landed in its half of q4_tok_host (null: already synchronized).
/// Rows marked in `sampled` also have candidate lists coming back, from
/// which q4PassFinish draws their tokens.
const Q4PassInFlight = struct {
    done: ?command.CudaCommand,
    B: u32,
    half: u1,
    slots: [q4_max_slots]u32 = undefined,
    /// Its input tokens.
    tokens: [q4_max_slots]u32 = undefined,
    sampled: [q4_max_slots]bool = @splat(false),

    fn anySampled(self: *const Q4PassInFlight) bool {
        return std.mem.indexOfScalar(bool, self.sampled[0..self.B], true) != null;
    }
};

/// Whether Qwen4's request slots decode together in one pass, as they do
/// unless ZINC_QWEN4_SLOTS=serial asks for one after another: the reference
/// the pass is checked against, bit for bit.
pub fn qwen4SlotsBatched(value: ?[]const u8) bool {
    const v = value orelse return true;
    return !std.ascii.eqlIgnoreCase(std.mem.trim(u8, v, " \t\r\n"), "serial");
}

test "Qwen4 slots decode together unless ZINC_QWEN4_SLOTS=serial" {
    try std.testing.expect(qwen4SlotsBatched(null));
    try std.testing.expect(qwen4SlotsBatched("batched"));
    try std.testing.expect(qwen4SlotsBatched(" Batched\n"));
    try std.testing.expect(!qwen4SlotsBatched("serial"));
    try std.testing.expect(!qwen4SlotsBatched(" Serial\n"));
}

const PromptCache = struct {
    recurrent: []CudaBuffer,
    conv: []CudaBuffer,
    conv_off: []u32,
    h: []f32,
    // Qwen4: the PLE convolution history, and the MTP head's residual for the
    // token after the checkpoint (the next chunk's priming starts from it).
    ple: CudaBuffer = std.mem.zeroes(CudaBuffer),
    q4_pending: CudaBuffer = std.mem.zeroes(CudaBuffer),
    tokens: []const u32 = &.{},
    valid: bool = false,
    force_block: bool = false,
    mtp_primed: bool = false,

    fn deviceBuffers(self: *const PromptCache) [4][]const CudaBuffer {
        return .{ self.recurrent, self.conv, (&self.ple)[0..1], (&self.q4_pending)[0..1] };
    }

    fn deinit(self: *PromptCache, a: std.mem.Allocator) void {
        for (self.recurrent) |*b| buffer.freeBuffer(b);
        for (self.conv) |*b| buffer.freeBuffer(b);
        buffer.freeBuffer(&self.ple);
        buffer.freeBuffer(&self.q4_pending);
        a.free(self.recurrent);
        a.free(self.conv);
        a.free(self.conv_off);
        a.free(self.h);
        a.free(self.tokens);
    }
};

/// What to do between two chunks of a prompt.
pub const PromptNext = enum {
    go_on,
    /// Leave the device to others and come back for the rest.
    pause,
    /// Nobody waits for the reply any more.
    give_up,
};

/// Asked between the chunks of a prompt.
pub const PromptCheck = struct {
    context: *anyopaque,
    ask: *const fn (*anyopaque) PromptNext,
    /// Where the prompt paused last, 0 if it has not.
    paused_at: usize = 0,
};

/// What `PromptCache` holds besides its tokens, in system memory.
const PromptState = struct {
    /// Its device buffers, one after the other (ForwardCuda.movePromptState).
    memory: CudaBuffer,
    conv_off: []u32,
    h: []f32,
    force_block: bool,
    mtp_primed: bool,

    pub fn bytes(self: *const PromptState) usize {
        return self.memory.size;
    }

    pub fn deinit(self: *PromptState, device: PromptDevice) void {
        buffer.freeBuffer(&self.memory);
        device.fwd.allocator.free(self.conv_off);
        device.fwd.allocator.free(self.h);
    }

    /// The MTP head's rows are there only when it was primed.
    pub fn covers(self: *const PromptState, other: *const PromptState) bool {
        return self.force_block == other.force_block and (self.mtp_primed or !other.mtp_primed);
    }
};

/// What a prefill needs of a checkpoint, on the device or set aside.
const PromptNeed = struct {
    /// It primes the MTP head chunk by chunk, so the head must be primed
    /// through the checkpoint.
    primed: bool,
    force_block: bool,

    pub fn accepts(self: PromptNeed, checkpoint: anytype) bool {
        return checkpoint.force_block == self.force_block and (checkpoint.mtp_primed or !self.primed);
    }
};

/// The device cache and system memory behind `ForwardCuda.prompts`.
const PromptDevice = struct {
    fwd: *ForwardCuda,

    pub const State = PromptState;
    /// System memory that kernels read and write over the bus.
    pub const Memory = CudaBuffer;

    /// Null also when the host would be left short.
    pub fn alloc(self: PromptDevice, bytes: usize) ?CudaBuffer {
        return if (comptime is_rocm and !is_level_zero) prompt_memory.alloc(self.fwd.ctx, bytes) else null;
    }

    pub fn free(_: PromptDevice, memory: *CudaBuffer) void {
        buffer.freeBuffer(memory);
    }

    pub fn saveRows(self: PromptDevice, to: *const CudaBuffer, first: u32, count: u32) !void {
        try self.fwd.movePromptRows(to, first, count, true);
    }

    pub fn loadRows(self: PromptDevice, from: *const CudaBuffer, first: u32, count: u32) !void {
        try self.fwd.movePromptRows(from, first, count, false);
    }
};

/// Tokens of `tokens` a checkpoint would restore: all it holds when they lead
/// `tokens` and leave at least one to prefill, else none (restorePromptPrefix
/// also requires the engine's MTP and SSM settings to match the capture).
fn promptPrefixReuse(cache: *const PromptCache, tokens: []const u32) usize {
    const n = cache.tokens.len;
    if (!cache.valid or n == 0 or n >= tokens.len) return 0;
    return if (std.mem.eql(u32, cache.tokens, tokens[0..n])) n else 0;
}

test "a prompt checkpoint is reused only by a prompt it leads" {
    var cache = PromptCache{ .recurrent = &.{}, .conv = &.{}, .conv_off = &.{}, .h = &.{}, .tokens = &.{ 1, 2, 3, 4 }, .valid = true };
    try std.testing.expectEqual(@as(usize, 4), promptPrefixReuse(&cache, &.{ 1, 2, 3, 4, 5, 6 }));
    // The prompt itself, or a shorter one, leaves nothing to prefill after it.
    try std.testing.expectEqual(@as(usize, 0), promptPrefixReuse(&cache, &.{ 1, 2, 3, 4 }));
    try std.testing.expectEqual(@as(usize, 0), promptPrefixReuse(&cache, &.{ 1, 2, 3 }));
    // Another conversation, or one edited inside the checkpoint.
    try std.testing.expectEqual(@as(usize, 0), promptPrefixReuse(&cache, &.{ 1, 2, 9, 4, 5 }));
    cache.valid = false;
    try std.testing.expectEqual(@as(usize, 0), promptPrefixReuse(&cache, &.{ 1, 2, 3, 4, 5 }));
}

/// Bounded attention scratch, independent of the allocated context length.
const Q8AttentionScratch = struct {
    capacity: u32 = 0,
    q: CudaBuffer = std.mem.zeroes(CudaBuffer),
    k: CudaBuffer = std.mem.zeroes(CudaBuffer),
    v: CudaBuffer = std.mem.zeroes(CudaBuffer),
    scores: CudaBuffer = std.mem.zeroes(CudaBuffer),
    probabilities: CudaBuffer = std.mem.zeroes(CudaBuffer),
    acc: CudaBuffer = std.mem.zeroes(CudaBuffer),
    state: CudaBuffer = std.mem.zeroes(CudaBuffer),
    /// The memory of the others, if they are views (allocF32AttentionScratch).
    memory: CudaBuffer = std.mem.zeroes(CudaBuffer),

    fn deinit(self: *Q8AttentionScratch) void {
        inline for (.{ &self.q, &self.k, &self.v, &self.scores, &self.probabilities, &self.acc, &self.state, &self.memory }) |b| buffer.freeBuffer(b);
    }
};

/// Per-token GPU forward state for qwen35 greedy decode.
pub const ForwardCuda = struct {
    pub const MtpProcessPolicy = struct {
        operator_allowed: bool = true,
        default_enabled: bool = is_rocm and !is_level_zero,
    };

    pub fn readMtpProcessPolicy() MtpProcessPolicy {
        const configured = host_io.getenv("ZINC_MTP") != null;
        const enabled = envFlag("ZINC_MTP", is_rocm and !is_level_zero);
        return .{ .operator_allowed = !configured or enabled, .default_enabled = enabled };
    }

    allocator: std.mem.Allocator,
    ctx: ?*shim.CudaCtx,
    model: *loader.Model,
    d: Derived,
    max_ctx: u32,
    kv_format: kv_storage.Format = .f32,
    /// A Q8 cache that also moves decode's weight kernels and the slot
    /// policies to the arithmetic its MTP verifier shares. Qwen4 keeps the
    /// F32-cache arithmetic: there a Q8 cache changes only the cache.
    q8_kv_arith: bool = false,
    /// A hybrid's (not Qwen4's) Q8 cache with the kernels of its long default
    /// context (kv_storage.hybridLongQ8: at any length on ROCm): prefill
    /// attention runs on F16 GEMMs over the cache (f32BlasAttention), and
    /// decode takes naive_attention where it does not split the keys
    /// (attn_split), as a speculative verify does.
    long_q8: bool = false,
    q8_attention: ?Q8AttentionScratch = null,
    f32_attention: ?Q8AttentionScratch = null,
    /// f32BlasAttention runs a 1,024-key tile of at least 1,024 query rows
    /// per KV head as f32_attention_qk_softmax_f16, bit for bit its GEMM and
    /// softmax: set at init by checkFusedAttention, which compares the two on
    /// this model's shapes. ZINC_F32_ATTN_FUSED=0 keeps the GEMM.
    f32_attn_fused: bool = false,
    /// Tiles f32BlasAttention has run fused; checkFusedAttention reads it to
    /// confirm its fused pass took that path.
    f32_attn_fused_tiles: u64 = 0,
    /// Fused tiles also fold in their P.V GEMM
    /// (f32_attention_qk_softmax_pv_f16): set by checkFusedAttention with
    /// f32_attn_fused, only if the folded tiles matched too.
    /// ZINC_F32_ATTN_FUSED_PV=0 keeps the P.V GEMM.
    f32_attn_fused_pv: bool = false,
    /// Of f32_attn_fused_tiles, those that also folded P.V.
    f32_attn_fused_pv_tiles: u64 = 0,
    q8_attention_half: bool = false,
    q8_decode_v2_q4: bool = false,
    q8_decode_v2_q5: bool = false,

    pipes: Pipelines,

    // activation scratch (device, f32)
    hidden: CudaBuffer,
    norm_buf: CudaBuffer,
    qfull_buf: CudaBuffer, // [2*q_dim] packed [Q|gate] interleaved per head (attn)
    q_buf: CudaBuffer,
    k_buf: CudaBuffer,
    v_buf: CudaBuffer,
    gate_buf: CudaBuffer, // max(n_embd, n_ff) for FFN gate / attn-z gate
    attn_out_buf: CudaBuffer, // q_dim for attn; conv_channels for SSM qkv
    ffn_norm_buf: CudaBuffer,
    up_buf: CudaBuffer,
    swiglu_buf: CudaBuffer,
    router_buf: CudaBuffer, // ssm alpha [dt_rank]
    down_buf: CudaBuffer, // ssm beta [dt_rank]; MoE: slot-major down outputs [n_used*n_embd]
    logits_buf: CudaBuffer,
    argmax_buf: CudaBuffer, // u32 x1
    argmax_partial_buf: CudaBuffer, // 128 f32 values followed by 128 u32 indices
    tok_in_buf: CudaBuffer, // u32 x1: device token id, source for the GPU embed lookup
    use_fused_decode_ffn: bool = false,
    use_decode_pair_reduce: bool = false,
    use_q4_pair_reduce: bool = false,
    use_decode_q8_ffn: bool = false,
    use_decode_q8_q6: bool = false,
    use_decode_q8_lm: bool = false,
    use_decode_q8_q4: bool = false,
    use_decode_q8_q6_proj: bool = false,
    use_decode_q8_q5: bool = false,
    use_decode_q8_q4_pair: bool = false,
    use_argmax_v2: bool = false,
    /// The greedy LM head's 4-bit pre-pass (Qwen4), when built.
    lmq4: ?LmQ4 = null,
    /// Its 2-bit one, built in its place on ROCm. ZINC_LM_Q2=0 builds the other.
    lmq2: ?LmQ2 = null,
    /// The current request's sampler; null decodes greedily (see setSampler).
    sampler: ?*candidate_sampler.Sampler = null,
    /// With Qwen4's request slots, each slot's request's sampler, by slot
    /// (setSlotSampler); the one sequence uses `sampler`.
    slot_samplers: [q4_max_slots]?*candidate_sampler.Sampler = @splat(null),
    /// Slot passes sample each row with its own slot's sampler.
    /// ZINC_SLOT_SAMPLING=0 decodes every slot row greedily, as before.
    /// Read once at init.
    use_slot_sampling: bool = true,
    /// With the 4-bit copy, slot passes rescore a head row once for all the rows that
    /// list it (lmq4_sample_cand_rows), with the same logits as lmq4_sample_cand.
    /// ZINC_SLOT_SAMPLE_SHARED=0 uses lmq4_sample_cand. Read once at init.
    use_slot_sample_shared: bool = true,
    /// With the 4-bit copy, sampling thresholds come from the exact logits of the
    /// best rows by score (lmq4_sample_top, _tau_top), not one row per group:
    /// fewer rows rescored, the same lists. ZINC_SAMPLE_TAU_TOP=0 keeps
    /// lmq4_sample_bound and _tau. Read once at init.
    use_sample_tau_top: bool = true,
    /// select ranks only the rescored rows at or above the threshold
    /// (lmq4_sample_select_tau), about k of them, and radix-selects over
    /// every rescored row only when that many do not fit: the same lists.
    /// ZINC_SAMPLE_SELECT_TAU=0 keeps lmq4_sample_select. Read once at init.
    use_sample_select_tau: bool = true,
    lmq4_sample: ?LmQ4Sample = null,
    /// logits_buf holds pre-pass scores, not logits; readLogits recomputes.
    logits_stale: bool = false,
    use_decode_ssm_col_warp: bool = false,
    use_decode_ssm_fast: bool = false,
    use_fused_ssm_f32: bool = false,
    use_fused_q4_pairs: bool = false,
    use_fused_attn_frontend: bool = false,
    /// The attention front-end for the Q8 cache in one launch
    /// (qwen_norm_rope_qkv_q8), at decode and in verify; ZINC_FUSED_ATTN_Q8=0
    /// keeps its six separate launches.
    use_fused_attn_frontend_q8: bool = false,
    /// Qwen4's slot rows: the rows' indexer and attention (q4RowsAttention)
    /// and PLE convolution in one launch per step; ZINC_QSA_ROWS=0 and
    /// ZINC_PLE_ROWS=0 run each row alone. Read once at init.
    use_qsa_rows: bool = true,
    use_ple_rows: bool = true,
    /// Qwen4's slot rows that attend to every key (before QSA selects, or a
    /// layer without its indexer): the rows' indexer keys and split
    /// attention in one launch each per step (q4RowsDense);
    /// ZINC_ATTN_DENSE_ROWS=0 runs each row alone. Read once at init.
    use_dense_rows: bool = true,
    /// Qwen4's slot rows run each block combine, the next mixer's norm, its
    /// down projection and up mix in one launch, as a verify's rows do
    /// (hc_tok_fuse); ZINC_SLOT_HC_FUSE=0 keeps the separate launches. Read
    /// once at init.
    use_slot_hc_fuse: bool = true,
    /// Verify's rows take the fused attention front-end (F32 or Q8 cache);
    /// ZINC_MTP_FUSED_ATTN=0 keeps the separate launches. Read once at init.
    use_mtp_fused_attn: bool = true,
    /// A Qwen 3.x NextN head is primed from the prompt on the device: the
    /// shifted h rows are device copies and the embeddings the GPU gather
    /// (mtpPrimeDevice). ZINC_MTP_PRIME_GPU=0 keeps the host round trip.
    /// Read once at init.
    mtp_prime_device: bool = true,
    /// Qwen4's slot rows take one SSM step launch per layer (ssmRowsDispatch);
    /// ZINC_SSM_ROWS=0 runs each row alone. Read once at init.
    use_ssm_rows: bool = true,
    /// Qwen4 decode's split attention applies the attention gate in its combine
    /// (attention_split_combine_gate) instead of a sigmoid_mul launch, and a
    /// verify's row attention in its last launch (naive_attention_gate or the
    /// combine); ZINC_COMBINE_GATE=0 keeps the launch. Read once at init.
    use_combine_gate: bool = true,
    /// Decode's Q8_0 matvecs read each block as nine aligned dwords
    /// (dmmv_q8_0_dw, the same output words): Qwen4's, and any model's on
    /// Level Zero, where an Arc Pro B70 reads 357 GB/s so against 131.
    /// ZINC_Q8_DW=0 keeps the byte loads of dmmv_q8_0_fast. Read once at init.
    use_q8_dw: bool = true,
    /// Qwen4 decode's Q4_K gate/up wave also reads a word at each end of
    /// the routed down slices, so the down kernel finds their address
    /// translations cached (dmmv_q4k_experts_gu_wave_warm; the outputs are
    /// the same); ZINC_DOWN_WARM=0 keeps the plain kernel. Read once at init.
    use_down_warm: bool = true,
    /// ssm_decode_fused writes the recurrent state with non-temporal stores
    /// (ssm_decode_fused_nt; the same values), so the caches do not write it
    /// back during the next layer's expert down projection; ZINC_SSM_NT=0
    /// keeps the plain kernel. Read once at init.
    use_ssm_nt: bool = true,
    /// Qwen4 decode's Q8_0 Q, K and V projections in one dmmv_multi4 launch,
    /// and a verify's or slot batch's in one dmmv_multi4_btok launch;
    /// ZINC_QKV_MULTI=0 keeps three. Read once at init.
    use_qkv_multi: bool = true,
    /// A verify's grouped Q4_K expert kernels are the _v2 pair: on when
    /// groupedV2On and n_embd fit and the load-time probe (checkGroupedV2)
    /// found its weights equal to the original's.
    use_grouped_v2: bool = false,
    /// ssm_decode_fused's scan, decode and verify, issues its loads ahead of
    /// use (gn_flags bit 2, d_conv 4 only; the same bits);
    /// ZINC_SSM_PREFETCH=0 keeps the plain loads. Read once at init.
    use_ssm_prefetch: bool = true,
    /// Qwen4's slot rows' attention front-end in one launch
    /// (q4RowsFrontend); ZINC_QKV_ROWS=0 runs each row's alone.
    use_qkv_rows: bool = true,
    /// Qwen4 decode reads its token back in the step's own stream wait (a
    /// copy into the pinned host_tok queued behind the tail) instead of a
    /// separate copy and sync after it; ZINC_TOK_ONE_SYNC=0 keeps those.
    /// Read once at init.
    use_tok_one_sync: bool = true,
    use_rocm_rms_q8: bool = false,
    lightweight_rocm_commands: bool = false,
    /// The ROCm int8 WMMA GEMMs add a block's output projection into the
    /// residual (wmmaResidual); ZINC_PREFILL_WMMA_ACC=0 keeps b.o and the
    /// separate add_inplace. Read once at init.
    prefill_wmma_acc: bool = true,
    /// The WMMA GEMMs' 112-token tiles of Q4_K, Q5_K and Q6_K weights run in
    /// blocks of 256 rows (gemm_*_wmma_i8_m256, bit-identical) where that is
    /// faster (prefill_policy.wmmaWideBlocks), long products in several
    /// launches (gemmDispatchPrefillTo). ROCm; ZINC_PREFILL_WMMA_M256=0 keeps
    /// blocks of 128 rows. Read once at init.
    prefill_wmma_m256: bool = false,
    /// A long prompt's WMMA tail launch and the parts of its main launch run
    /// beside each other (gemmDispatchPrefillTo), and a projection beside the
    /// one before it that reads the same activations
    /// (gemmDispatchPrefillNext). It was off by default until the engine relied
    /// on the same queue rules in every decode step. ROCm;
    /// ZINC_PREFILL_WMMA_OVERLAP=0 launches them one after the other. Read
    /// once at init.
    prefill_wmma_overlap: bool = false,
    /// A dense Qwen 3.5-3.8 reads a prompt of 2 to 31 tokens in one batch, and
    /// its products read each weight once for up to 16 tokens
    /// (gemm_*_short_t16 and _t8) instead of once a token. They give the bits
    /// of dmmv_*_fast, a launch a token, which such a batch used before. ROCm;
    /// ZINC_SHORT_PROMPTS=0 keeps that, and without drafts reads such a prompt
    /// token by token, with decode's arithmetic. Read once at init.
    short_prompts: bool = false,
    /// Eight-token Q8_0 four-row and multi4 projections run 16 rows per block
    /// over activations staged in LDS (dmmv_q8_0_btok8_r4x4,
    /// dmmv_multi4_btok8_x4; bit-identical). ROCm; ZINC_BTOK_LDS=0 at init
    /// keeps the four-row kernels.
    use_btok_lds: bool = false,
    /// Eight rows at K = 2048 (a Qwen4 slot pass's SSM and attention input
    /// projections): dmmv_multi4_btok8_p, a few resident blocks that stage
    /// x once and stream the weights, instead of dmmv_multi4_btok8_x4 (the
    /// same words). ROCm; ZINC_BTOK8_P=0 at init keeps the x4 kernel.
    use_btok8_p: bool = false,
    /// Workgroup processors, of four SIMDs each (the unit HIP reports as a
    /// compute unit on RDNA); the register scans are spread over them.
    wgp_count: u32 = 0,
    /// dmmv_multi4_btok8_p's grid: two blocks per WGP, each holding 64 KB of
    /// LDS.
    btok8_p_grid: u32 = 0,
    /// Eight rows at K = 4096 (the out projections): dmmv_q8_0_btok8_ph,
    /// resident blocks of four tokens each, instead of dmmv_q8_0_btok8_r4x4
    /// (the same words). ROCm; ZINC_BTOK8_PH=0 at init keeps r4x4.
    use_btok8_ph: bool = false,
    /// dmmv_q8_0_btok8_ph's grid: four blocks per WGP, two resident at a
    /// time (64 KB of LDS each); faster in a slot pass than two of 448.
    btok8_ph_grid: u32 = 0,
    /// Below eight rows, at btok_p_row_counts / btok_ph_row_counts:
    /// dmmv_multi4_btok<T>_p and dmmv_q8_0_btok<T>_ph (and _chain) in place
    /// of the _tr kernels (the same words). ROCm; ZINC_BTOK_P_ROWS=0 /
    /// ZINC_BTOK_PH_ROWS=0 at init keep the _tr kernels.
    use_btok_p_rows: bool = false,
    use_btok_ph_rows: bool = false,
    /// Their grid: two blocks per WGP (448 threads for _p, 256 for _ph).
    btok_rows_grid: u32 = 0,
    // async decode command ring (dense path): commitAsync'd layer commands are
    // stashed here and freed after the tail commitAndWait drains the shared
    // CUstream. Defaults so the init literal need not list them.
    pending: [1024]command.CudaCommand = undefined,
    n_pending: u32 = 0,
    // CUDA-graph decode replay (Effort 25, behind ZINC_CUDA_GRAPH). When set, the
    // dense per-step kernel chain is stream-captured into a cached CUgraphExec and
    // replayed as ONE graph launch — collapsing the ~480 launch-bound kernel
    // dispatches/token into a single submission. `capturing` is true only while
    // recording, switching `submit`/attention to a no-sync capture path.
    graph: ?*shim.CudaGraph = null,
    capturing: bool = false,
    // Effort 28: CUDA-graph replay for the BATCHED dense-decode step (qwen35),
    // one cached CUgraphExec per distinct batch size B (index B). Opt-in via
    // ZINC_BATCH_GRAPH (`batch_graph_on`) / harness `batch_graph_force`. The
    // captured region is sync-free thanks to the dense launch-collapse (commit
    // 3c6ca650): every batched block rides the async `submit` no-sync path under
    // `capturing`, and the per-step scalars (positions/slots/tokens) live in
    // device scratch uploaded BEFORE capture, so the topology + push-constants are
    // invariant across steps → `cuGraphExecUpdate` is a cheap in-place no-op.
    // MoE is now ALSO capturable when `moe_graph_capturable` (cycle 2026-06-15):
    // after `4439e0be` (GPU-side expert-id for ALL supported quants) + `6516c010`
    // (per-row sync collapse), the batched MoE routed + shared path contains NO
    // host readback and NO commitAndWait — `submit`/`waitPending` are no-ops under
    // `capturing` — and the expert id is read GPU-side from a device buffer (not a
    // push constant), so topology + push-constants stay invariant across steps. Set
    // only by `decodeBatch`.
    batch_graph: [9]?*shim.CudaGraph = @splat(null),
    batch_graph_on: bool = false,
    batch_graph_force: ?bool = null,
    // True when EVERY MoE layer's gate/up/down expert tensors have a GPU-side
    // `dmmv_*_experts` kernel (`expertsSupported`) → no host id readback anywhere on
    // the routed path → the batched MoE decode step is stream-capturable. Computed
    // once at init (false for dense models, which use the `n_experts==0` graph gate).
    moe_graph_capturable: bool = false,
    // GPU-side embedding (Effort 25 cycle 5): when the token_embd tensor is Q4_K,
    // dequant the token's row on-GPU (reading the id from `tok_in_buf`) instead of
    // a per-token CPU dequant + full-row H2D. `embed_weight` points at the resident
    // token_embd.weight device buffer; null/false → fall back to the CPU path.
    embed_weight: ?*const CudaBuffer = null,
    embed_gpu: bool = false,
    // acc_mode for the speculative btok verifier dispatches (1 = y += W·x).
    spec_acc_mode: u32 = 0,
    // Effort 28 B==1 matvec fast path (qwen analog of ForwardGemma.decode_b1).
    // When a `decodeBatch` step batches a single sequence — every per-token
    // prefill and any single-client decode — its per-layer projection/FFN GEMMs
    // waste 63/64 of the 64×64 batched tile on one row. Set true only when B==1
    // AND `b1MatvecOn()` (default-on, opt out ZINC_BATCH_B1_MATVEC=0); routes
    // those GEMMs through the tuned `dmmvDispatch` matvec (exactly what production
    // `decodeStep` uses). Never set by `decodeStep`/`prefillStep`, so the serial
    // path is untouched. `decode_b1_force` (harness-only) overrides the env gate
    // for an in-process A/B (null → env default).
    decode_b1: bool = false,
    decode_b1_force: ?bool = null,
    // Effort 28: at small batch B (2..8) the 64×64 batched GEMM wastes 56-62/64
    // row-slots and goes compute-bound on tile padding (head-to-head: B=8 100%
    // util, slow). Set true in `decodeBatch` for 2≤B≤8 when `mrowMatvecOn()`
    // (opt-in, ZINC_BATCH_MROW=1); routes Q4_K projection/FFN GEMMs through the
    // token-batch matvec (`dmmv_q4k_btok`, weight read once + dequant amortized
    // over B → bandwidth-bound). Never set by `decodeStep`/`prefillStep`.
    // `decode_mrow_force` (harness-only) overrides the env gate for an in-process
    // A/B (null → env default).
    decode_mrow: bool = false,
    decode_mrow_force: ?bool = null,
    // Effort 28 MoE: batch the shared expert across ALL B rows of a decodeBatch
    // step. The shared-expert gate/up/down are DENSE weights (not per-expert), so
    // the per-row `moeFfnRowDecode` loop reads them B× redundantly; running them as
    // ONE GEMM each over B rows reads each weight ONCE. This is only a win through
    // the bandwidth-bound `btok` matvec (it rides the `decode_mrow` gate); through
    // the tile GEMM it loses to the per-row matvec at small B (tile-padding tax).
    // Enabled when `decode_mrow` AND `moeSharedBatchedOn()` (default-on, opt-out
    // ZINC_BATCH_MOE_SHARED=0); `_force` overrides the env gate for an in-process
    // A/B. Never set by decodeStep/prefillStep (they run the single-seq path).
    moe_shared_batched: bool = false,
    moe_shared_batched_force: ?bool = null,
    // Effort 28 MoE launch-collapse: in the batched-decode MoE block the B per-row
    // `moeFfnRoutedRowDecode` calls each ended with a blocking `waitPending` (to make
    // the shared per-row scratch safe to reuse next row). For the pure-GPU async
    // (`batched_experts`) path that sync is UNNECESSARY — all commands ride ONE
    // shared CUstream in-order, so the rows queue back-to-back and drain together at
    // the layer tail, removing B CPU↔GPU round-trips per MoE layer per token (the
    // boost-starved qwen MoE decode is launch-bound). Default-on when the batched
    // MoE path runs; `_force` lets the harness A/B it (false → restore per-row sync).
    moe_collapse: bool = true,
    moe_collapse_force: ?bool = null,
    // Effort 28 DENSE batched-decode launch-collapse: the per-layer batched blocks
    // (`attentionLayerBatchedDecode`/`ssmLayerBatchedDecode`/`ffnBlockBatchedDecode`)
    // each ended with a blocking `commitAndWait` so the shared per-layer scratch
    // (db.norm/db.qfull/db.gate/…) was safe to reuse next layer. That sync is
    // UNNECESSARY — all commands ride ONE shared CUstream in-order, so layer L+1's
    // writes serialize after layer L's reads with no host round-trip. Route those
    // blocks through the async `submit` ring instead and drain once at the decode
    // tail → removes ~2 CPU↔GPU round-trips per layer per token (boost-starved
    // launch-bound decode), AND is the structural prerequisite for graph-capturing
    // the batched step (a captured region must contain no commitAndWait). Default-on
    // when the batched path runs; `_force` lets the harness A/B it (false → restore
    // per-layer sync). Set only by `decodeBatch`; serial decodeStep never touches it.
    decode_collapse: bool = true,
    decode_collapse_force: ?bool = null,
    // MoE scratch (only used when n_experts > 0)
    router_logits_buf: CudaBuffer, // [n_experts] f32 router logits
    router_out_buf: CudaBuffer, // [2*n_experts_used] u32: ids then weight-bits
    gate_scalar_buf: CudaBuffer, // [1] f32 shared-expert sigmoid gate logit
    router_done_buf: CudaBuffer, // [moe_verify_max_t] u32 block counters of moe_router_topk, one per token; 0 between launches
    /// moe_router_topk's expert table for dmmv_q4k_experts_gu_grouped
    /// (moe_group_words u32); its word 1 is a counter, 0 between launches.
    moe_group_buf: CudaBuffer,
    /// The counters of launches whose blocks wait for other blocks
    /// (zinc_chain_* in kernels.cu), chain_words u32: [0] counts producer blocks
    /// done (mod 2^32; chain_total is the host's count of the producers
    /// recorded), [2] is set if a wait gave up, [32] counts tickets
    /// (chain_tickets). [1] and [3] are the same for chainInject, and [8], [9]
    /// and the words from 64 on give qwen4_wide_rows.cu's mixer blocks their
    /// roles.
    chain_buf: CudaBuffer,
    /// Per layer (MTP layers included), the BF16 copy of an F32 router whose
    /// values are all BF16 values, read by moe_router_topk_bf16 (the same
    /// logits from half the bytes); empty when off. ZINC_ROUTER_BF16=0 keeps
    /// the F32 router. Read once at init.
    router16: []CudaBuffer = &.{},
    /// Qwen4 decode's SSM out projection launches early beside the SSM step
    /// (ssm_decode_fused_nt_sig, dmmv_q8_0_dw_wait); ZINC_EARLY_SSM_OUT=0
    /// keeps the ordered pair. ROCm only. Read once at init.
    use_early_ssm_out: bool = false,
    /// Qwen4 multi-slot passes (2..8 rows) run their SSM step as decode runs
    /// each row: state written with non-temporal stores, inputs loaded ahead
    /// (ssm_decode_fused_rows_nt). ZINC_SLOT_SSM_NT=0 (or ZINC_SSM_NT=0) keeps
    /// ssm_decode_fused_rows. ROCm only. Read once at init.
    use_slot_ssm_nt: bool = false,
    /// With use_slot_ssm_nt, a slot pass's SSM out projection launches early
    /// beside the SSM step, whose blocks count themselves done before their
    /// state stores (ssm_decode_fused_rows_nt_sig, then the projection's
    /// _chain form; slotChainProj). ZINC_SLOT_EARLY_SSM_OUT=0 keeps them
    /// ordered. Read once at init.
    use_slot_early_ssm_out: bool = false,
    /// With use_slot_ssm_nt, a slot pass's SSM step launches early beside its
    /// input projections (dmmv_multi4_btok*_wait counting their blocks done):
    /// each block loads its state while they run, then waits for them
    /// (ssm_decode_fused_rows_nt_wait*). ZINC_SLOT_EARLY_SSM=0 keeps the step
    /// ordered. Read once at init.
    use_slot_early_ssm: bool = false,
    /// With use_slot_ssm_nt, a slot pass keeps the slots' recurrent state in
    /// rings by position (Q4SlotRings, ssm_decode_slot_rows): it writes each
    /// token's vectors instead of the state. ZINC_SLOT_RINGS=0 writes the state
    /// every pass. Read once at init.
    use_slot_rings: bool = false,
    /// A slot pass's mixer launch (qwen4_hc_norm_down_up_tok<B>) goes early
    /// beside the out projection or expert down that writes its block
    /// output, whose blocks count themselves done (x_wait in kernels.cu), at
    /// 2..slot_early_hc_max_rows rows. ZINC_SLOT_EARLY_HC=0 keeps it ordered.
    /// ROCm only. Read once at init.
    use_slot_early_hc: bool = false,
    /// A short MTP verify's mixer launches go early the same way (and its
    /// expert down and Q8_0 out projections count their blocks done for
    /// them; verify_early_hc). ZINC_VERIFY_EARLY_HC=0 keeps
    /// them ordered. ROCm only. Read once at init.
    use_verify_early_hc: bool = false,
    /// q4MtpVerify sets it for its layers when use_verify_early_hc holds.
    verify_early_hc: bool = false,
    /// In such a verify the SSM step, with the rejection it may have to
    /// replay, launches early beside its input projections
    /// (ssm_decode_fused_pp_wait). ZINC_VERIFY_EARLY_SSM=0 keeps it behind
    /// them. ROCm only. Read once at init.
    use_verify_early_ssm: bool = false,
    /// Qwen4's sparse-attention indexer, for one decode token or a verify of
    /// up to qwen4_cuda.qsa_early_rows rows, launches beside the layer's Q, K
    /// and V projections instead of after or before them
    /// (qwen4_cuda.State.qsaDispatchEarly). ZINC_QSA_EARLY=0 keeps its
    /// launches in order. ROCm only. Read once at init.
    use_early_indexer: bool = false,
    /// One-token decode: the attention mixer's launch goes early beside the
    /// MoE launch before it (moe_router_gu_down_wave_bf16_sig), resident
    /// (qwen4_cuda State.hc_res), drawing its tickets from chain_buf[48].
    /// ZINC_PLAIN_EARLY_HC=0 keeps it ordered. ROCm only. Read once at init.
    use_plain_early_hc: bool = false,
    /// With it, a recurrent layer's FFN mixer launch goes early beside the
    /// out projection launched early beside the SSM step
    /// (ssmEarlyOutDispatch, dmmv_q8_0_dw_wait_sig). ZINC_PLAIN_EARLY_FFN_HC=0
    /// keeps it ordered. ROCm only. Read once at init.
    use_plain_early_ffn_hc: bool = false,
    /// The MoE router of a slot pass, or of a short verify (verify_early_hc),
    /// launches early beside the FFN mixer's launch, whose up mix blocks
    /// count themselves done (moe_router_topk_bf16_wait).
    /// ZINC_SLOT_EARLY_ROUTER=0 keeps it ordered. ROCm only. Read once at init.
    use_slot_early_router: bool = false,
    /// The layers of a pass of 2 to 8 rows (a short verify, or that many
    /// request slots) run on qwen4_rows.cu's and qwen4_wide_rows.cu's kernels:
    /// each reads its weights while the launch that it waits for still
    /// computes. The same words. ZINC_QWEN4_ROWS=0 keeps the plain kernels. ROCm
    /// only, Qwen4 35B-A3B's sizes only. Read once at init.
    use_rows_kernels: bool = false,
    /// qwen4_wide_rows.cu's mixer blocks take their roles by the processor that
    /// they land on. That needs a processor for each of the 32 blocks of the
    /// down projection, or the launch would wait for blocks that cannot start:
    /// false for smaller cards, and when the environment keeps ROCm's queues
    /// off some of a card's processors.
    rows_spread: bool = false,
    /// The serving worker records a slot pass before it publishes the last
    /// pass's tokens, and records the next pass's first layers, reading
    /// their tokens on the device, before it waits for them
    /// (slotPipelineOk). ZINC_SLOT_PIPELINE=0 runs each pass to its end
    /// first. ROCm only. Read once at init.
    use_slot_pipeline: bool = false,
    /// ROCm: the launches of decode passes go through the shim's own HSA
    /// queue (directLaunches). ZINC_DIRECT_LAUNCHES=0 keeps HIP's stream.
    use_direct_launches: bool = false,
    /// Qwen4's slot rows apply the attention gate in their attention's last
    /// launch (attention_split_combine_rows_gate and the others), as decode
    /// and a verify do, instead of a sigmoid_mul launch over the pass's rows.
    /// ZINC_SLOT_ATTN_GATE=0 keeps the launch. ROCm only. Read once at init.
    use_slot_attn_gate: bool = false,
    /// Set by ssmLayerBatched in a slot pass with use_slot_early_ssm: its
    /// input projections, when they go early, count their blocks done
    /// (multi4BtokDispatch).
    slot_in_signal: bool = false,
    /// qwen4_cuda.btokTrOn() at init: the B-token Q8_0 kernels take their
    /// _tr forms, the only ones with _chain twins.
    btok_tr: bool = false,
    /// Qwen4 decode runs the MoE router and the experts' gate/up in one
    /// launch (moe_router_gu_wave); ZINC_ROUTER_GU=0 keeps two. ROCm only.
    /// Read once at init.
    use_router_gu: bool = false,
    /// With use_router_gu, the experts' down runs in that launch too
    /// (moe_router_gu_down_wave); ZINC_ROUTER_GU_DOWN=0 keeps it apart.
    use_router_gu_down: bool = false,
    /// The producer blocks counted in chain_buf so far (mod 2^32): an
    /// early-launched consumer waits for this total (chainTarget).
    chain_total: u32 = 0,
    /// The count at which the streams of the last Qwen4 mixer were written:
    /// the next one reads them ahead of its input (State.rowsMixer).
    chain_streams: u32 = 0,
    /// The tickets taken from chain_buf[32] so far (mod 2^32): a launch whose
    /// blocks pick their roles by ticket starts from this count
    /// (chainTickets).
    chain_tickets: u32 = 0,
    /// The tickets taken from chain_buf[48] so far (mod 2^32): by an early
    /// token mixer launch, while the one before or after it may still be
    /// drawing from chain_buf[32] (chainTicketsEarly).
    chain_tickets_early: u32 = 0,
    /// The mixers of five rows or more launched so far (mod 2^32; chainInject).
    chain_injects: u32 = 0,
    /// Set by a token mixer's down/up launch whose up mix blocks count
    /// themselves done (use_early_in_proj): the command and its dispatch
    /// count right after it. The layer's input projections launch early
    /// beside it only when they are the next dispatch on that command
    /// (multi4Dispatch).
    chain_live: ?ChainLive = null,
    /// A Qwen4 token mixer's input projections (dmmv_multi4) launch early
    /// beside its down/up launch (dmmv_multi4_wait); ZINC_EARLY_IN_PROJ=0
    /// keeps them ordered. Needs use_hc_down_up. ROCm only. Read once at
    /// init.
    use_early_in_proj: bool = false,
    /// Qwen4 one-token mixers run their down projection and up mix in one
    /// launch (qwen4_hc_down_up_*); ZINC_HC_DOWN_UP=0 keeps two. ROCm only.
    /// Read once at init.
    use_hc_down_up: bool = false,
    /// With use_hc_down_up, a one-token block's combine and the next mixer's
    /// norm run in that mixer's down/up launch (qwen4_hc_norm_down_up_*);
    /// ZINC_HC_NORM_DOWN_UP=0 keeps qwen4_hc_combine_norm. Off with
    /// ZINC_Q4_DIAG_POS, whose dumps read the streams between blocks.
    use_hc_norm_down_up: bool = false,
    /// The same for the 2..5 token rows of a Qwen4 MTP verify
    /// (qwen4_hc_norm_down_up_tok<B>_*); ZINC_HC_NORM_DOWN_UP_TOK=0 keeps
    /// the combine, down projection and up mix apart. ROCm only. Read once
    /// at init. Its own switch, apart from ZINC_HC_DOWN_UP's one-token
    /// launches, so a verify's launch can be measured or turned off alone.
    use_hc_norm_down_up_tok: bool = false,
    /// Set while q4MtpVerify records its layers: the batch scratch's next
    /// recording after a block combine is the next mixer's, so the combine
    /// may wait for that mixer's launch (qwen4_cuda.State.combineDispatch).
    hc_tok_fuse: bool = false,
    /// Qwen4 MoE activations of a wave-kernel verify batch: per token, the
    /// routed slots' then the shared expert's SwiGLU rows.
    moe_verify_act: CudaBuffer,
    host_embed: []f32, // PINNED: async embed H2D source (graph-capturable)
    /// PINNED, lazily allocated: embedding rows of a Qwen4 verify or prefill
    /// (first half) and of an MTP catch-up (second half), up to
    /// `host_rows_cap` tokens each, copied asynchronously.
    host_rows: []f32 = &.{},
    /// PINNED, lazily allocated: the token ids of a GPU embedding gather, in
    /// two halves like `host_rows`, `embed_tok_cap` ids each.
    host_tok_rows: []u32 = &.{},
    /// Device copy of the ids the gather reads (`embed_tok_cap` ids).
    embed_tok_buf: CudaBuffer = .{ .handle = null, .size = 0 },
    embed_tok_cap: u32 = 0,
    host_tok: []u32, // PINNED: async argmax D2H dest (graph-capturable), len 1
    /// PINNED, lazily allocated: a Qwen4 verify's per-row argmax.
    host_preds: []u32 = &.{},
    host_tok_in: []u32, // PINNED: token-id H2D source for the GPU embed lookup, len 1
    host_router_ids: []u32, // [n_experts_used] downloaded expert ids

    // constant buffers
    inv_freq: CudaBuffer, // [rope_dim/2]
    sinks: CudaBuffer, // [n_layers*n_head] NaN
    /// Split decode attention partials (Qwen4): per head and split, head_dim
    /// accumulators, a max and a sum. Empty when split attention is off.
    attn_split: CudaBuffer = .{ .handle = null, .size = 0 },
    /// attn_split's partials for the rows of a speculative verify.
    attn_split_rows: CudaBuffer = .{ .handle = null, .size = 0 },
    /// attentionLayerBatched writes the K/V cache only (an MTP catch-up,
    /// whose block output nothing reads).
    attn_kv_only: bool = false,

    // KV cache per attention layer (indexed by layer; only attn layers populated)
    kv_k: []CudaBuffer,
    kv_v: []CudaBuffer,
    // SSM state per layer (only ssm layers populated)
    ssm_conv_state: []CudaBuffer,
    ssm_state: []CudaBuffer,
    /// The memory of the caches and states above, where they are views (weightsFillCard).
    layer_memory: CudaBuffer = std.mem.zeroes(CudaBuffer),
    conv_off: []u32, // per-layer circular conv state offset
    /// Number of the last ssm_prompt_fused launch; 0 before the first.
    ssm_prompt_seq: u32 = 0,
    layer_is_attn: []bool, // per-layer: true=attention, false=SSM (detected from tensor names)

    // Effort 26 T0: batched prefill (qwen). Lazily-allocated token-major scratch
    // + the cuBLAS dense-GEMM toggles (mirrors the gemma prefillBatched path).
    batch: ?BatchScratch = null,
    // Qwen3.8 model-native speculative decode. Allocated only for CLI requests
    // that actually opt into/use the appended NextN layer, so ordinary serving
    // keeps its existing memory footprint.
    mtp: ?MtpState = null,
    // Serialized serving worker override; CLI keeps the environment default.
    mtp_execution_override: ?bool = null,
    /// Process policy is immutable after initialization; request overrides must
    /// not bypass an operator kill switch or change the advertised default.
    mtp_process_policy: MtpProcessPolicy = .{},

    use_spec_btok: bool = false,
    capture_spec_state: bool = false,
    use_attn_v2: bool = false, // ZINC_ATTN_V2: coalesced warp-per-key qwen prefill attention (token-tolerance)
    use_cublas: bool = false, // dense Q4_K/Q6_K prefill GEMMs via cuBLAS fp16 TC
    use_cublas_q4: bool = false, // route Q4_K dense GEMMs through cuBLAS
    use_cublas_q5: bool = false, // also route Q5_K dense GEMMs through cuBLAS (qwen attn_qkv/ssm_out)
    use_cublas_q6: bool = false, // also route Q6_K dense GEMMs through cuBLAS
    use_cublas_q8: bool = false, // also route Q8_0 dense GEMMs through cuBLAS (qwen36 shexp)
    cublas_min_t: u32 = 256, // cuBLAS for T>=256 (vendor wgmma, but needs large N for efficient tiling). Override with ZINC_CUBLAS_MIN_T
    // T2 (qwen MoE port): route the routed gate/up experts through the single-launch
    // padded grouped Tensor-core GEMM (build_expert_order_padded +
    // gemm_q4k_experts_grouped_tc) instead of the dmmv_*_experts_batched matvec.
    // Q4_K-only (the down + any non-Q4_K gate/up layer stay on the matvec). fp16 →
    // token-tolerance gate, not bit-identical. DEFAULT-ON (opt out ZINC_MOE_TC=0/off),
    // T-gated by moe_tc_min_t (the padded tiles are mostly empty at small T). An
    // EXPLICIT truthy ZINC_MOE_TC=1 bypasses the T-gate (lets validate_catalog
    // exercise the TC path with the short catalog prompt). Mirrors the gemma path.
    use_tc_experts: bool = false,
    tc_experts_forced: bool = false,
    // Crossover measured on the 4090 / qwen36-35b-a3b (256 experts, 8 active): the
    // grouped-TC win is gated higher than the gemma path's 256 because 256 experts
    // each pad to a 64-token tile — at small T the per-expert run (≈T·8/256) is far
    // below 64, so the padded tiles are mostly empty and the wasted TC work cancels
    // the weight-traffic win. The original 1536 gate was set when only gate/up ran
    // on TC; once the FULL expert FFN went on TC (Q5_K + Q6_K down-proj added) the
    // per-tile fixed cost amortizes over the whole FFN → the crossover dropped, the
    // same way the gemma gate fell 512→256 after its Q5_1 down-on-TC. Re-measured on a
    // CLEAN 4090 (order-alternated A/B, forced TC vs matvec, full FFN on TC, 4 rounds
    // each): T=768 4/4 win (TC/MV 1.27-1.51, matvec capped ~415 vs TC 503-590), T=640
    // 4/4 win (1.08-1.49, worst MV-first round +8.4% — clear of the ±1.6% order-bias
    // floor), T=512 MIXED (0.91/1.31/1.15/1.02 — a TC-loss + a tie round). So 640 is
    // the zero-regression crossover; lowered 1024→640 to route the [640,1024) band to
    // the grouped-TC experts (more prompts hit the 29× row's biggest lever). Below 640
    // the proven _batched matvec stays (256 experts → <20 tok/64-tile = mostly-empty
    // padded tiles, the wasted wmma cancels the weight-traffic win).
    moe_tc_min_t: u32 = 64,
    // Effort 29 T3: route the B>27 SERVING-decode dense GEMMs through the same
    // cuBLAS fp16-TC path (dequant W→fp16 + cublasGemmEx) instead of the f32
    // register-tiled gemm[idx]. btok covers B≤27 (bandwidth-bound, no round-trip);
    // past it the tile GEMM pads B to 64 and runs f32 ALU math, so cuBLAS's TC
    // throughput should win. Default-on, opt out ZINC_SERVE_CUBLAS=0. Set per
    // decodeBatch from the gate below; min-B tunable via ZINC_SERVE_CUBLAS_MINB.
    serve_cublas: bool = false,
    serve_cublas_force: ?bool = null,
    serve_cublas_min_b: u32 = 28,
    // Effort 29 T3 option-b: resident fp16 weight cache for the SERVING-decode
    // cuBLAS path. cycle-7's serve_cublas re-dequants the FULL weight to fp16
    // EVERY decode step (~8× btok's weight traffic — cycle-8 quantified the
    // per-step time as dequant-dominated). Serving keeps weights resident, so
    // dequant each dense weight ONCE into a resident fp16 buffer (keyed by its
    // device-ptr) and have the per-step GEMM read the cached fp16 directly,
    // killing the round-trip. Opt-in (ZINC_SERVE_WCACHE=1) — fp16 costs ~3.5×
    // the Q4_K bytes in VRAM, a serving batch-capacity trade; budget-capped
    // (ZINC_SERVE_WCACHE_MB, default 24 GB) with graceful per-GEMM fallback when
    // the cap or VRAM is exhausted. Lazily allocated on first serving GEMM.
    serve_wcache: ?std.AutoHashMap(usize, CudaBuffer) = null,
    serve_wcache_on: bool = false,
    serve_wcache_force: ?bool = null,
    serve_wcache_bytes: usize = 0,

    // When true, ssmLayerBatched uses the block-reduce kernel (state-compatible
    // with the decode ssm_delta_net_seq kernel). Set by prefillBatchedSlot so
    // the batched prefill's SSM state is bit-compatible with subsequent decode.
    force_block_ssm: bool = false,
    // Number of prompt rows already primed while bounded prefill chunks ran.
    mtp_prefill_tokens: usize = 0,
    /// Qwen4's block drafter, and whether loading it was tried.
    dflash: ?qwen4_dflash.Drafter = null,
    dflash_tried: bool = false,
    last_prefill_cached: usize = 0,
    /// Set for a served request, whose client may leave while its prompt is
    /// read (error.PromptStopped), or whose prompt may have to wait for others
    /// (error.PromptPaused: the same call reads on after `prefill_paused_at`).
    prefill_check: ?PromptCheck = null,
    prefill_paused_at: usize = 0,
    // The one slot's prefix checkpoint (promptCacheOn). KV before it remains
    // in place; recurrent/conv state and the NextN cross-input are copied out
    // before decode can advance them. Exact token equality guards every reuse.
    prompt_cache: ?PromptCache = null,
    /// Checkpointed prompts whose cache rows other requests have taken or may
    /// take. Only a one-slot ROCm server keeps them (ZINC_PROMPT_CACHE_MB).
    prompts: ?prompt_store.PromptStore(PromptDevice) = null,
    /// The current sequence writes no cache row below this one again, or no
    /// prompt set aside needs it (claimRows).
    own_rows: u32 = 0,
    /// Hyper-connection streams and PLE state; non-null only for Qwen4.
    q4: ?qwen4_cuda.State = null,
    /// Scratch of the FITQ routed experts; non-null when the model has them.
    fitq: ?FitqScratch = null,
    /// FITQ layers left to compare with the CPU (ZINC_FITQ_CHECK).
    fitq_check_left: u32 = 0,
    /// The expert cache's tables; non-null when the model has an ExpertPool.
    expert_slots: ?ExpertSlots = null,
    /// With the expert cache and one request slot: the positions that have K/V
    /// memory (setRows).
    paged: ?paged_rows.PagedRows = null,

    // Lazy fp16 weight cache for prefill GEMMs. Keyed by weight device-ptr.
    // On first prefill call, each Q4_K weight is dequanted to fp16 once and
    // cached. Subsequent calls hit the cache → skip the dequant kernel entirely
    // → cuBLAS runs at full fp16 TC throughput (no DRAM round-trip).
    // Decode path is unaffected (uses original Q4_K weights for dmmv).
    // Default-on for ROCm MoE when at least 6 GiB remains after loading the
    // model; opt out with ZINC_PRE_DEQUANT=0. Dense models and tighter devices
    // retain the quantized path. VRAM cost is bounded by the tensors reached.
    w_f16_cache: ?std.AutoHashMap(usize, buffer.CudaBuffer) = null,
    w_f16_cache_bytes: usize = 0,
    /// Qwen4's bounded-prefill chunk, fitted once by reserveRuntimeScratch
    /// before the first prefill; 0 until then.
    q4_chunk: u32 = 0,
    /// The prompt chunk of a model whose embeddings stay in host memory, at
    /// most rocm_memory_chunk tokens, fitted once by reserveHostScratch.
    host_chunk: u32 = 0,
    /// Set by a Qwen4 mixer for its next projection only: the batch `act_f16`
    /// already holds that projection's input, so skip the F16 conversion.
    act16_ready: bool = false,
    /// Within an act16 scope (see beginAct16Scope), the buffer whose F16
    /// copy `act_f16` holds, and its length; 0 when none.
    act16_src: usize = 0,
    act16_n: u32 = 0,
    act16_scope: bool = false,
    /// Set by a Qwen4 matrix-core up mix that also wrote its output's F16
    /// copy to `act_f16` (with `split`, f32_split_f16's hi and lo halves):
    /// the next act16 scope starts with it, so the block's first projection
    /// skips the conversion. Any other scope or mixer clears it.
    act16_pre: ?Act16Pre = null,
    /// Within an act16 scope, the buffer whose f32_split_f16 halves `act_f16`
    /// holds (hi at 0, lo `act16_n` halves in); 0 when none.
    act16_split_src: usize = 0,
    /// Set by a Qwen4 FFN up mix that also wrote its output's Q8 copy to the
    /// batch `act_q8` (quantize_act_q8_0's MMQ layout): the buffer it
    /// quantized, so the routed experts skip that launch. 0 when none; the
    /// next mixer clears it.
    act_q8_pre: usize = 0,
    /// Set by a Qwen4 prefill up mix that left out its zeros for the batch
    /// `hidden` (accSkippable): the mixer's out projection overwrites it, or
    /// the FFN's fused combine takes it as zero. Whoever reads `hidden`
    /// first clears it, and a path that would add to it zeroes it first.
    /// Invariant: every writer that accumulates into the batch `hidden`
    /// after an up mix calls zeroHiddenIfUnset before its first add; a new
    /// accumulating writer must do the same.
    hidden_unzeroed: bool = false,
    /// Set by a Qwen4 mixer around its down projection: free F32 scratch
    /// that lets a narrow, long-K hipBLAS GEMM split K (hgemmAct16).
    splitk_scratch: ?*const CudaBuffer = null,
    /// Set by a Qwen4 mixer that sums the split-K partials itself
    /// (qwen4_hc_lo_f16): hgemmAct16 then leaves them in `splitk_scratch`
    /// and records their count in `splitk_parts`. Every other projection
    /// path writes complete sums to its output and leaves `splitk_parts` 0,
    /// which qwen4_hc_lo_f16 reads as "the output already holds the sums".
    splitk_defer: bool = false,
    splitk_parts: u32 = 0,
    /// Block size of a verify batch's BF16 projections; see bf16ProjectionPrefill.
    bf16_btok_threads: u32 = 256,
    w_f16_cache_cap: usize = 8 * 1024 * 1024 * 1024,
    serve_wcache_cap: usize = 24 * 1024 * 1024 * 1024,

    // Effort 28 inc 4 — per-SEQUENCE slot state for batched decode (null until
    // allocSlotState; freed by freeSlotState). Mirrors the gemma slot KV but also
    // carries the hybrid-SSM per-slot conv + recurrent state: attn layers populate
    // the KV slots [n_slots*slot_ctx*kv_dim], ssm layers the conv [n_slots*
    // conv_state_len] + recurrent [n_slots*ssm_state_len] slots; the "wrong" layer
    // type gets a 1-elem stub so free is uniform. ADDITIVE — the single-sequence
    // kv_k/kv_v/ssm_conv_state/ssm_state above stay the production decodeStep path.
    kv_k_slots: ?[]CudaBuffer = null,
    kv_v_slots: ?[]CudaBuffer = null,
    ssm_conv_slots: ?[]CudaBuffer = null,
    ssm_state_slots: ?[]CudaBuffer = null,
    n_slots: u32 = 0,
    slot_ctx: u32 = 0,
    /// Qwen4's state for more than one request slot; null with one.
    q4_slots: ?*Q4Slots = null,
    /// The pictures in Qwen4's prompts, and what they do to its positions.
    pictures: ?qwen4_pictures.Pictures = null,
    /// The rows of the Qwen4 multi-slot pass in flight, with views of each
    /// row's scratch; empty outside `q4DecodeRows`. Non-empty, the batched
    /// layers run each row's per-sequence work on its own slot.
    q4_rows: []const Q4Row = &.{},
    q4_row_views: []Q4RowViews = &.{},
    /// A Qwen4 slot pass begun (slotPassBegin) whose layers from the first
    /// that reads its tokens on the host are not recorded yet.
    q4_open: ?Q4OpenPass = null,
    /// A Qwen4 slot pass recorded to its end, whose tokens are being copied
    /// to q4_tok_host (slotPassFinish waits for them).
    q4_inflight: ?Q4PassInFlight = null,
    /// Pinned landing for slot passes' tokens: two halves of q4_max_slots,
    /// so a pass's copy never lands where the previous pass's still waits.
    q4_tok_host: []u32 = &.{},
    q4_tok_half: u1 = 0,
    // Chosen per single-slot request, independently of cached batch allocation.
    // Otherwise a 4K prefill silently enables packed-Q8/fused decode on the
    // next short request, changing its continuation after the slot is reset.
    slot_decode_q8_allowed: bool = true,
    // E28 degradation fix: persistent device scratch for the per-step batched
    // decode positions[]/slots[] uploads — allocated ONCE alongside the slot
    // state (sized to n_slots ≥ B), reused every `decodeBatch` step so the
    // serving loop no longer cudaMalloc/cudaFrees two u32 buffers per decoded
    // token (per-step alloc/free fragments the allocator → monotonic collapse).
    pos_scratch: ?CudaBuffer = null,
    slots_scratch: ?CudaBuffer = null,
    // E28 lever C suspect #2 (qwen port of the gemma `bf4ad2a6` fix): persistent
    // scratch to collapse the per-step embed + tail B-serial GPU round-trips into
    // single batched ops. `argmax_scratch` [n_slots] u32 collects every row's tail
    // argmax (ONE B-wide download vs B downloads/token); `embed_host`
    // [n_slots*n_embd] stages the CPU embed (ONE upload vs B); `tok_scratch`
    // [n_slots] u32 holds the B token ids for the GPU embed path (ONE command
    // buffer vs B commitAndWaits). All sized to n_slots ≥ B, alloc'd in
    // allocSlotState / freed in freeSlotState. ADDITIVE — production decodeStep
    // (single-seq argmax_buf/host_embed/tok_in_buf) is untouched.
    argmax_scratch: ?CudaBuffer = null,
    embed_host: ?[]f32 = null,
    tok_scratch: ?CudaBuffer = null,

    // Effort 28 4c: token-major [B, dim] activation scratch for batched decode.
    // Lazily allocated on the first decodeBatch call, grown if B exceeds cap.
    // ADDITIVE — never aliases the single-sequence scratch above.
    decode_batch: ?DecodeBatch = null,

    /// Compile kernels, allocate every device buffer, upload inv_freq + sinks,
    /// zero the KV cache and SSM state.
    pub fn init(allocator: std.mem.Allocator, model: *loader.Model, max_ctx: u32) !ForwardCuda {
        return initKv(allocator, model, max_ctx, null);
    }

    /// `init` with the KV cache format given rather than resolved from
    /// ZINC_KV_CACHE and `max_ctx`: Qwen4's request slots take the Q8 cache
    /// at contexts where one slot would keep F32 (main.zig nativeServePlan).
    pub fn initKv(allocator: std.mem.Allocator, model: *loader.Model, max_ctx: u32, kv: ?kv_storage.Format) !ForwardCuda {
        return initSlots(allocator, model, max_ctx, kv, 1);
    }

    /// `initKv` for a server that will ask allocSlotState for `n_slots` slots
    /// of `max_ctx` positions.
    pub fn initSlots(allocator: std.mem.Allocator, model: *loader.Model, max_ctx: u32, kv: ?kv_storage.Format, n_slots: u32) !ForwardCuda {
        const ctx = model.ctx;
        var init_guard = @import("native_init_guard.zig").Native.init(allocator, ctx);
        defer init_guard.deinit();
        // The CUDA forward implements the qwen35/qwen36 hybrid-SSM family (dense +
        // qwen2_moe). Reject other architectures (e.g. gemma4) cleanly here rather
        // than dividing by zero on the absent SSM dims downstream.
        switch (model.config.architecture) {
            .qwen35, .qwen2_moe, .qwen4 => {},
            else => |a| {
                log.err("CUDA backend: architecture '{s}' is not implemented (only qwen35/qwen36 family)", .{@tagName(a)});
                return error.UnsupportedArchitecture;
            },
        }
        const d = Derived.from(model.config);
        const kv_format = kv orelse kv_storage.Format.resolve(host_io.getenv("ZINC_KV_CACHE"), is_rocm and kv_storage.rocmQ8Architecture(model.config.architecture), max_ctx) catch {
            log.err("ZINC_KV_CACHE must be f32 or q8", .{});
            return error.InvalidKvCacheFormat;
        };
        if (kv_format == .q8 and (!is_rocm or d.head_dim % 32 != 0)) {
            log.err("q8 KV currently requires ROCm Qwen with head dimensions divisible by 32", .{});
            return error.UnsupportedKvCacheFormat;
        }
        const kv_bytes = try kv_format.bytes(max_ctx, d.kv_dim);
        // Positions whose K/V device memory holds; system memory holds that of
        // the others once a conversation is that long. Request slots that share
        // their memory bring their own, so the one sequence made here has none
        // to begin with.
        const slots_share = slotsShareMemory(model, kv_format, n_slots, max_ctx);
        const kv_device_tokens = if (slots_share) 0 else try kvDeviceTokens(ctx, model, kv_format, max_ctx);
        const kv_device_bytes = try kv_format.bytes(kv_device_tokens, d.kv_dim);
        const q8_attention_half = envFlag("ZINC_Q8_ATTN_F16", false);
        const q8_kv_arith = kv_format == .q8 and model.config.architecture != .qwen4;
        const q8_decode_v2_q4 = q8_kv_arith and q4kBtokV2On();
        const q8_decode_v2_q5 = q8_kv_arith and envFlag("ZINC_Q5K_BTOK_V2", true);
        log.info("KV cache: {s}, {d} bytes per K/V attention layer, {d} context tokens", .{ @tagName(kv_format), kv_bytes, max_ctx });

        const src = try allocator.dupeSentinel(u8, KERNELS_CU, 0);
        defer allocator.free(src);

        var pipes: Pipelines = undefined;
        pipes.rms_norm = try init_guard.createPipeline(src.ptr, "rms_norm");
        pipes.rms_norm_quant_q8 = try init_guard.createPipeline(src.ptr, "rms_norm_quant_q8_0");
        pipes.dmmv[0] = try init_guard.createPipeline(src.ptr, "dmmv_q4k");
        pipes.dmmv[1] = try init_guard.createPipeline(src.ptr, "dmmv_q5k");
        pipes.dmmv[2] = try init_guard.createPipeline(src.ptr, "dmmv_q6k");
        pipes.dmmv[3] = try init_guard.createPipeline(src.ptr, "dmmv_q8_0");
        pipes.dmmv[4] = try init_guard.createPipeline(src.ptr, "dmmv_f32");
        // Fast single-row matvec variants (84-90% bandwidth peak vs ~12-15% base);
        // same DmmvPush ABI + [weight, x, y] buffer order, dispatched at block=64.
        pipes.dmmv_fast[0] = try init_guard.createPipeline(src.ptr, "dmmv_q4k_fast");
        pipes.dmmv_fast[1] = try init_guard.createPipeline(src.ptr, "dmmv_q5k_fast");
        pipes.dmmv_fast[2] = try init_guard.createPipeline(src.ptr, "dmmv_q6k_fast");
        pipes.dmmv_fast[3] = try init_guard.createPipeline(src.ptr, "dmmv_q8_0_fast");
        pipes.dmmv_q8_0_dw = try init_guard.createPipeline(src.ptr, "dmmv_q8_0_dw");
        pipes.dmmv_q4k_q8_fast = try init_guard.createPipeline(src.ptr, if (q8_decode_v2_q4) "dmmv_q4k_q8_btok1_v2" else "dmmv_q4k_q8_fast");
        pipes.dmmv_q5k_q8_fast = try init_guard.createPipeline(src.ptr, if (q8_decode_v2_q5) "dmmv_q5k_q8_btok1_v2" else "dmmv_q5k_q8_fast");
        pipes.dmmv_q4k_q8_btok2 = try init_guard.createPipeline(src.ptr, "dmmv_q4k_q8_btok2");
        pipes.dmmv_q4k_q8_btok3 = try init_guard.createPipeline(src.ptr, "dmmv_q4k_q8_btok3");
        pipes.dmmv_q5k_q8_btok2 = try init_guard.createPipeline(src.ptr, "dmmv_q5k_q8_btok2");
        pipes.dmmv_q5k_q8_btok3 = try init_guard.createPipeline(src.ptr, "dmmv_q5k_q8_btok3");
        pipes.dmmv_q5k_q8_btok4 = try init_guard.createPipeline(src.ptr, "dmmv_q5k_q8_btok4");
        pipes.dmmv_q4k_q8_btok4 = try init_guard.createPipeline(src.ptr, "dmmv_q4k_q8_btok4");
        pipes.dmmv_q6k_q8_btok2 = try init_guard.createPipeline(src.ptr, "dmmv_q6k_q8_btok2");
        pipes.dmmv_q6k_q8_btok3 = try init_guard.createPipeline(src.ptr, "dmmv_q6k_q8_btok3");
        pipes.dmmv_q6k_q8_btok4 = try init_guard.createPipeline(src.ptr, "dmmv_q6k_q8_btok4");
        pipes.dmmv_q4k_gate_up_swiglu = try init_guard.createPipeline(src.ptr, "dmmv_q4k_gate_up_swiglu");
        pipes.dmmv_q4k_gate_up_swiglu_q8 = try init_guard.createPipeline(src.ptr, if (q8_decode_v2_q4) "dmmv_q4k_gate_up_swiglu_q8_btok1_v2" else "dmmv_q4k_gate_up_swiglu_q8");
        pipes.dmmv_q4k_gate_up_swiglu_q8_btok2 = try init_guard.createPipeline(src.ptr, "dmmv_q4k_gate_up_swiglu_q8_btok2");
        pipes.dmmv_q4k_gate_up_swiglu_q8_btok3 = try init_guard.createPipeline(src.ptr, "dmmv_q4k_gate_up_swiglu_q8_btok3");
        pipes.dmmv_q4k_gate_up_swiglu_q8_btok4 = try init_guard.createPipeline(src.ptr, "dmmv_q4k_gate_up_swiglu_q8_btok4");
        pipes.dmmv_q4k_q8_btok2_v2 = try init_guard.createPipeline(src.ptr, "dmmv_q4k_q8_btok2_v2");
        pipes.dmmv_q4k_q8_btok3_v2 = try init_guard.createPipeline(src.ptr, "dmmv_q4k_q8_btok3_v2");
        pipes.dmmv_q4k_q8_btok4_v2 = try init_guard.createPipeline(src.ptr, "dmmv_q4k_q8_btok4_v2");
        pipes.dmmv_q4k_gate_up_swiglu_q8_btok2_v2 = try init_guard.createPipeline(src.ptr, "dmmv_q4k_gate_up_swiglu_q8_btok2_v2");
        pipes.dmmv_q4k_gate_up_swiglu_q8_btok3_v2 = try init_guard.createPipeline(src.ptr, "dmmv_q4k_gate_up_swiglu_q8_btok3_v2");
        pipes.dmmv_q4k_gate_up_swiglu_q8_btok4_v2 = try init_guard.createPipeline(src.ptr, "dmmv_q4k_gate_up_swiglu_q8_btok4_v2");
        pipes.dmmv_q4k_pair_q8_btok2_v2 = try init_guard.createPipeline(src.ptr, "dmmv_q4k_pair_q8_btok2_v2");
        pipes.dmmv_q4k_pair_q8_btok3_v2 = try init_guard.createPipeline(src.ptr, "dmmv_q4k_pair_q8_btok3_v2");
        pipes.dmmv_q4k_pair_q8_btok4_v2 = try init_guard.createPipeline(src.ptr, "dmmv_q4k_pair_q8_btok4_v2");
        pipes.dmmv_q5k_q8_btok2_v2 = try init_guard.createPipeline(src.ptr, "dmmv_q5k_q8_btok2_v2");
        pipes.dmmv_q5k_q8_btok3_v2 = try init_guard.createPipeline(src.ptr, "dmmv_q5k_q8_btok3_v2");
        pipes.dmmv_q5k_q8_btok4_v2 = try init_guard.createPipeline(src.ptr, "dmmv_q5k_q8_btok4_v2");
        pipes.dmmv_q6k_q8_fast = try init_guard.createPipeline(src.ptr, "dmmv_q6k_q8_fast");
        pipes.dmmv_f32_dual = try init_guard.createPipeline(src.ptr, "dmmv_f32_dual");
        pipes.dmmv_bf16 = try init_guard.createPipeline(src.ptr, "dmmv_bf16");
        // The 2..8-token matvecs' _tr kernels reduce each block's sums with
        // zinc_warp_sums, bit-identical (ZINC_BTOK_TR=0 keeps one reduction
        // per sum).
        const btok_tr = qwen4_cuda.btokTrOn();
        inline for (.{ "2", "3", "4", "5", "6", "7", "8" }, 0..) |suf, i| {
            pipes.dmmv_bf16_btok[i] = try init_guard.createPipeline(src.ptr, if (btok_tr) "dmmv_bf16_btok" ++ suf ++ "_tr" else "dmmv_bf16_btok" ++ suf);
            pipes.dmmv_multi4_btok[i] = try init_guard.createPipeline(src.ptr, if (btok_tr) "dmmv_multi4_btok" ++ suf ++ "_tr" else "dmmv_multi4_btok" ++ suf);
        }
        pipes.dmmv_multi4_btok8_x4 = try init_guard.createPipeline(src.ptr, "dmmv_multi4_btok8_x4");
        pipes.dmmv_f32_dual_btok2 = try init_guard.createPipeline(src.ptr, "dmmv_f32_dual_btok2");
        pipes.dmmv_f32_dual_btok3 = try init_guard.createPipeline(src.ptr, "dmmv_f32_dual_btok3");
        pipes.dmmv_f32_dual_btok4 = try init_guard.createPipeline(src.ptr, "dmmv_f32_dual_btok4");
        pipes.dmmv_q4k_pair = try init_guard.createPipeline(src.ptr, "dmmv_q4k_pair");
        pipes.dmmv_q4k_pair_q8 = try init_guard.createPipeline(src.ptr, if (q8_decode_v2_q4) "dmmv_q4k_pair_q8_btok1_v2" else "dmmv_q4k_pair_q8");
        pipes.dmmv_q4k_pair_q8_btok2 = try init_guard.createPipeline(src.ptr, "dmmv_q4k_pair_q8_btok2");
        pipes.dmmv_q4k_pair_q8_btok3 = try init_guard.createPipeline(src.ptr, "dmmv_q4k_pair_q8_btok3");
        pipes.dmmv_q4k_pair_q8_btok4 = try init_guard.createPipeline(src.ptr, "dmmv_q4k_pair_q8_btok4");
        pipes.rope = try init_guard.createPipeline(src.ptr, "rope");
        pipes.kv_cache_write = try init_guard.createPipeline(src.ptr, if (kv_format == .q8) "kv_cache_write_q8" else "kv_cache_write");
        pipes.naive_attention = try init_guard.createPipeline(src.ptr, if (kv_format == .q8) "naive_attention_q8kv" else "naive_attention");
        pipes.naive_attention_gate = try init_guard.createPipeline(src.ptr, if (kv_format == .q8) "naive_attention_gate_q8kv" else "naive_attention_gate");
        pipes.attention_tiled = try init_guard.createPipeline(src.ptr, if (kv_format == .q8) "attention_tiled_q8" else "attention_tiled");
        pipes.naive_attention_list = try init_guard.createPipeline(src.ptr, if (kv_format == .q8) "naive_attention_list_q8kv" else "naive_attention_list");
        pipes.attention_split = try init_guard.createPipeline(src.ptr, if (kv_format == .q8) "attention_split_q8kv" else "attention_split");
        pipes.attention_split_list = try init_guard.createPipeline(src.ptr, if (kv_format == .q8) "attention_split_list_q8kv" else "attention_split_list");
        pipes.attention_split_combine = try init_guard.createPipeline(src.ptr, "attention_split_combine");
        pipes.attention_split_list_rows = try init_guard.createPipeline(src.ptr, if (kv_format == .q8) "attention_split_list_q8kv_rows" else "attention_split_list_rows");
        pipes.attention_split_combine_rows = try init_guard.createPipeline(src.ptr, "attention_split_combine_rows");
        pipes.attention_split_dense_rows = try init_guard.createPipeline(src.ptr, if (kv_format == .q8) "attention_split_dense_q8kv_rows" else "attention_split_dense_rows");
        pipes.attention_split_combine_dense_rows = try init_guard.createPipeline(src.ptr, "attention_split_combine_dense_rows");
        pipes.naive_attention_rows = try init_guard.createPipeline(src.ptr, if (kv_format == .q8) "naive_attention_q8kv_rows" else "naive_attention_rows");
        pipes.attention_split_combine_rows_gate = try init_guard.createPipeline(src.ptr, "attention_split_combine_rows_gate");
        pipes.attention_split_combine_dense_rows_gate = try init_guard.createPipeline(src.ptr, "attention_split_combine_dense_rows_gate");
        pipes.naive_attention_rows_gate = try init_guard.createPipeline(src.ptr, if (kv_format == .q8) "naive_attention_q8kv_rows_gate" else "naive_attention_rows_gate");
        // ZINC_COMBINE_AHEAD=0: the gated combine without its loads ahead
        // (the same output words either way). Read once, here at init.
        pipes.attention_split_combine_gate = try init_guard.createPipeline(src.ptr, if (envFlag("ZINC_COMBINE_AHEAD", true)) "attention_split_combine_gate_ahead" else "attention_split_combine_gate");
        pipes.qwen_norm_rope_qkv_seq = try init_guard.createPipeline(src.ptr, "qwen_norm_rope_qkv_seq");
        pipes.qwen_norm_rope_qkv = try init_guard.createPipeline(src.ptr, "qwen_norm_rope_qkv");
        pipes.qwen_norm_rope_qkv_q8 = try init_guard.createPipeline(src.ptr, "qwen_norm_rope_qkv_q8");
        pipes.qwen_norm_rope_qkv_rows = try init_guard.createPipeline(src.ptr, "qwen_norm_rope_qkv_rows");
        pipes.qwen_norm_rope_qkv_q8_rows = try init_guard.createPipeline(src.ptr, "qwen_norm_rope_qkv_q8_rows");
        pipes.naive_attention_batched_seq = try init_guard.createPipeline(src.ptr, "naive_attention_batched_seq");
        pipes.attention_batched_seq_tiled = try init_guard.createPipeline(src.ptr, "attention_batched_seq_tiled");
        pipes.ssm_conv1d_seq = try init_guard.createPipeline(src.ptr, "ssm_conv1d_seq");
        pipes.ssm_delta_net_seq = try init_guard.createPipeline(src.ptr, "ssm_delta_net_seq");
        pipes.ssm_gated_norm_seq = try init_guard.createPipeline(src.ptr, "ssm_gated_norm_seq");
        pipes.sigmoid_mul = try init_guard.createPipeline(src.ptr, "sigmoid_mul");
        pipes.sigmoid_mul_quant_q8 = try init_guard.createPipeline(src.ptr, "sigmoid_mul_quant_q8_0");
        pipes.deinterleave = try init_guard.createPipeline(src.ptr, "deinterleave_qgate");
        pipes.ssm_conv1d = try init_guard.createPipeline(src.ptr, "ssm_conv1d");
        pipes.ssm_conv1d_prepare = try init_guard.createPipeline(src.ptr, "ssm_conv1d_prepare");
        pipes.ssm_decode_fused = try init_guard.createPipeline(src.ptr, "ssm_decode_fused");
        pipes.ssm_decode_fused_nt = try init_guard.createPipeline(src.ptr, "ssm_decode_fused_nt");
        pipes.ssm_decode_fused_rows = try init_guard.createPipeline(src.ptr, "ssm_decode_fused_rows");
        pipes.ssm_decode_fused_history = try init_guard.createPipeline(src.ptr, "ssm_decode_fused_history");
        pipes.ssm_decode_fused_pp = try init_guard.createPipeline(src.ptr, "ssm_decode_fused_pp");
        pipes.ssm_state_rollback = try init_guard.createPipeline(src.ptr, "ssm_state_rollback");
        pipes.ssm_decode_fused_pp_replay = try init_guard.createPipeline(src.ptr, "ssm_decode_fused_pp_replay");
        pipes.ssm_decode_fused_pp_wait = try init_guard.createPipeline(src.ptr, "ssm_decode_fused_pp_wait");
        pipes.ssm_delta_net = try init_guard.createPipeline(src.ptr, "ssm_delta_net");
        pipes.ssm_delta_net_prepare = try init_guard.createPipeline(src.ptr, "ssm_delta_net_prepare");
        pipes.ssm_delta_net_col_warp = try init_guard.createPipeline(src.ptr, "ssm_delta_net_col_warp");
        pipes.ssm_delta_net_col_warp_history = try init_guard.createPipeline(src.ptr, "ssm_delta_net_col_warp_history");
        pipes.ssm_delta_net_warp = try init_guard.createPipeline(src.ptr, "ssm_delta_net_warp");
        pipes.ssm_delta_net_warp_history = try init_guard.createPipeline(src.ptr, "ssm_delta_net_warp_history");
        pipes.ssm_delta_net_chunked = try init_guard.createPipeline(src.ptr, "ssm_delta_net_chunked");
        // Chunked kernel needs ~49KB shared memory (k_norm[32KB] + M[16KB] + misc)
        pipeline.setMaxDynamicShared(&pipes.ssm_delta_net_chunked, 64 * 128 * @sizeOf(f32) + 64 * 64 * @sizeOf(f32) + 2 * 64 * @sizeOf(f32));
        pipes.ssm_gated_norm = try init_guard.createPipeline(src.ptr, "ssm_gated_norm");
        pipes.ssm_gated_norm_quant_q8 = try init_guard.createPipeline(src.ptr, "ssm_gated_norm_quant_q8_0");
        pipes.swiglu = try init_guard.createPipeline(src.ptr, "swiglu");
        pipes.argmax = try init_guard.createPipeline(src.ptr, "argmax");
        pipes.argmax_partials = try init_guard.createPipeline(src.ptr, "argmax_partials");
        pipes.argmax_finalize = try init_guard.createPipeline(src.ptr, "argmax_finalize");
        pipes.lmq4_quantize = try init_guard.createPipeline(src.ptr, "lmq4_quantize");
        pipes.lmq4_quantize_search = try init_guard.createPipeline(src.ptr, "lmq4_quantize_search");
        inline for (.{ "lmq4_pass1_t1", "lmq4_pass1_t4", "lmq4_pass1_t8" }, 0..) |name, i| pipes.lmq4_pass1[i] = try init_guard.createPipeline(src.ptr, name);
        pipes.lmq4_pass2 = try init_guard.createPipeline(src.ptr, "lmq4_pass2");
        pipes.lmq4_finalize = try init_guard.createPipeline(src.ptr, "lmq4_finalize");
        pipes.lmq4_sample_bound = try init_guard.createPipeline(src.ptr, "lmq4_sample_bound");
        pipes.lmq4_sample_tau = try init_guard.createPipeline(src.ptr, "lmq4_sample_tau");
        pipes.lmq4_sample_cand = try init_guard.createPipeline(src.ptr, "lmq4_sample_cand");
        pipes.lmq4_sample_select = try init_guard.createPipeline(src.ptr, "lmq4_sample_select");
        pipes.lmq4_sample_tau_rows = try init_guard.createPipeline(src.ptr, "lmq4_sample_tau_rows");
        pipes.lmq4_sample_select_rows = try init_guard.createPipeline(src.ptr, "lmq4_sample_select_rows");
        pipes.lmq4_sample_cand_rows = try init_guard.createPipeline(src.ptr, "lmq4_sample_cand_rows");
        pipes.lmq4_sample_top = try init_guard.createPipeline(src.ptr, "lmq4_sample_top");
        pipes.lmq4_sample_tau_top = try init_guard.createPipeline(src.ptr, "lmq4_sample_tau_top");
        pipes.lmq4_sample_tau_top_rows = try init_guard.createPipeline(src.ptr, "lmq4_sample_tau_top_rows");
        pipes.lmq4_sample_select_tau = try init_guard.createPipeline(src.ptr, "lmq4_sample_select_tau");
        pipes.lmq4_sample_select_tau_rows = try init_guard.createPipeline(src.ptr, "lmq4_sample_select_tau_rows");
        pipes.embed_q4k = try init_guard.createPipeline(src.ptr, "embed_lookup_q4k");
        pipes.embed_q8_0 = try init_guard.createPipeline(src.ptr, "embed_lookup_q8_0");
        pipes.softmax_topk = try init_guard.createPipeline(src.ptr, "softmax_topk");
        pipes.softmax_topk_warp = try init_guard.createPipeline(src.ptr, "softmax_topk_warp");
        pipes.softmax_topk_batched = try init_guard.createPipeline(src.ptr, "softmax_topk_batched");
        pipes.softmax_topk_batched_wave = try init_guard.createPipeline(src.ptr, "softmax_topk_batched_wave");
        pipes.moe_weighted_acc = try init_guard.createPipeline(src.ptr, "moe_weighted_acc");
        pipes.sigmoid_scale_acc = try init_guard.createPipeline(src.ptr, "sigmoid_scale_acc");
        pipes.dmmv_q4k_experts = try init_guard.createPipeline(src.ptr, "dmmv_q4k_experts");
        pipes.moe_router_topk = try init_guard.createPipeline(src.ptr, "moe_router_topk");
        pipes.moe_router_topk_bf16 = try init_guard.createPipeline(src.ptr, "moe_router_topk_bf16");
        pipes.moe_router_gu_wave = try init_guard.createPipeline(src.ptr, "moe_router_gu_wave");
        pipes.moe_router_gu_wave_bf16 = try init_guard.createPipeline(src.ptr, "moe_router_gu_wave_bf16");
        pipes.moe_router_gu_down_wave = try init_guard.createPipeline(src.ptr, "moe_router_gu_down_wave");
        pipes.moe_router_gu_down_wave_bf16 = try init_guard.createPipeline(src.ptr, "moe_router_gu_down_wave_bf16");
        pipes.moe_router_gu_down_wave_bf16_sig = try init_guard.createPipeline(src.ptr, "moe_router_gu_down_wave_bf16_sig");
        pipes.ssm_decode_fused_nt_sig = try init_guard.createPipeline(src.ptr, "ssm_decode_fused_nt_sig");
        pipes.ssm_decode_fused_rows_nt = try init_guard.createPipeline(src.ptr, "ssm_decode_fused_rows_nt");
        pipes.ssm_decode_fused_rows_nt_sig = try init_guard.createPipeline(src.ptr, "ssm_decode_fused_rows_nt_sig");
        pipes.ssm_decode_fused_rows_nt_wait = try init_guard.createPipeline(src.ptr, "ssm_decode_fused_rows_nt_wait");
        pipes.ssm_decode_fused_rows_nt_wait_sig = try init_guard.createPipeline(src.ptr, "ssm_decode_fused_rows_nt_wait_sig");
        pipes.ssm_decode_slot_rows = try init_guard.createPipeline(src.ptr, "ssm_decode_slot_rows");
        pipes.ssm_slot_rows_home = try init_guard.createPipeline(src.ptr, "ssm_slot_rows_home");
        pipes.dmmv_q8_0_btok8_r4x4_chain = try init_guard.createPipeline(src.ptr, "dmmv_q8_0_btok8_r4x4_chain");
        inline for (.{ "2", "3", "4", "5", "6", "7" }, 0..) |suf, i| pipes.dmmv_q8_0_btok_r4_chain[i] = try init_guard.createPipeline(src.ptr, "dmmv_q8_0_btok" ++ suf ++ "_r4_tr_chain");
        pipes.moe_router_topk_bf16_wait = try init_guard.createPipeline(src.ptr, "moe_router_topk_bf16_wait");
        inline for (.{ "expert_cache_plan", "expert_cache_plan_batch", "expert_cache_fetch", "expert_cache_lend" }) |name| @field(pipes, name) = try init_guard.createPipeline(src.ptr, name);
        pipes.dmmv_q4k_experts_down_grouped_v2_sig = try init_guard.createPipeline(src.ptr, "dmmv_q4k_experts_down_grouped_v2_sig");
        pipes.dmmv_q8_0_dw_wait = try init_guard.createPipeline(src.ptr, "dmmv_q8_0_dw_wait");
        pipes.dmmv_q8_0_dw_wait_sig = try init_guard.createPipeline(src.ptr, "dmmv_q8_0_dw_wait_sig");
        pipes.f32_to_bf16_exact = try init_guard.createPipeline(src.ptr, "f32_to_bf16_exact");
        pipes.dmmv_multi4 = try init_guard.createPipeline(src.ptr, "dmmv_multi4");
        pipes.dmmv_multi4_wait = try init_guard.createPipeline(src.ptr, "dmmv_multi4_wait");
        inline for (.{ "2", "3", "4", "5", "6", "7", "8" }, 0..) |suf, i| pipes.dmmv_multi4_btok_wait[i] = try init_guard.createPipeline(src.ptr, "dmmv_multi4_btok" ++ suf ++ "_tr_wait");
        pipes.dmmv_multi4_btok8_x4_wait = try init_guard.createPipeline(src.ptr, "dmmv_multi4_btok8_x4_wait");
        inline for (.{ "2", "3", "4", "5", "6", "7", "8" }, 0..) |suf, i| pipes.dmmv_multi4_btok_wait_sig[i] = try init_guard.createPipeline(src.ptr, "dmmv_multi4_btok" ++ suf ++ "_tr_wait_sig");
        pipes.dmmv_multi4_btok8_x4_wait_sig = try init_guard.createPipeline(src.ptr, "dmmv_multi4_btok8_x4_wait_sig");
        pipes.dmmv_multi4_btok8_p = try init_guard.createPipeline(src.ptr, "dmmv_multi4_btok8_p");
        pipes.dmmv_q8_0_btok8_ph = try init_guard.createPipeline(src.ptr, "dmmv_q8_0_btok8_ph");
        pipes.dmmv_q8_0_btok8_ph_chain = try init_guard.createPipeline(src.ptr, "dmmv_q8_0_btok8_ph_chain");
        inline for (btok_p_row_counts, 0..) |t, i| pipes.dmmv_multi4_btok_p[i] = try init_guard.createPipeline(src.ptr, std.fmt.comptimePrint("dmmv_multi4_btok{d}_p", .{t}));
        inline for (btok_ph_row_counts, 0..) |t, i| {
            pipes.dmmv_q8_0_btok_ph[i] = try init_guard.createPipeline(src.ptr, std.fmt.comptimePrint("dmmv_q8_0_btok{d}_ph", .{t}));
            pipes.dmmv_q8_0_btok_ph_chain[i] = try init_guard.createPipeline(src.ptr, std.fmt.comptimePrint("dmmv_q8_0_btok{d}_ph_chain", .{t}));
        }
        pipes.dmmv_q4k_experts_gu_wave = try init_guard.createPipeline(src.ptr, "dmmv_q4k_experts_gu_wave");
        pipes.dmmv_q4k_experts_gu_wave_warm = try init_guard.createPipeline(src.ptr, "dmmv_q4k_experts_gu_wave_warm");
        pipes.dmmv_q4k_experts_down_wave = try init_guard.createPipeline(src.ptr, "dmmv_q4k_experts_down_wave");
        pipes.dmmv_q4k_experts_gu_grouped = try init_guard.createPipeline(src.ptr, "dmmv_q4k_experts_gu_grouped");
        pipes.dmmv_q4k_experts_down_wave_t = try init_guard.createPipeline(src.ptr, "dmmv_q4k_experts_down_wave_t");
        pipes.dmmv_q4k_experts_down_grouped = try init_guard.createPipeline(src.ptr, "dmmv_q4k_experts_down_grouped");
        pipes.dmmv_q4k_experts_gu_grouped_v2 = try init_guard.createPipeline(src.ptr, "dmmv_q4k_experts_gu_grouped_v2");
        pipes.dmmv_q4k_experts_down_grouped_v2 = try init_guard.createPipeline(src.ptr, "dmmv_q4k_experts_down_grouped_v2");
        pipes.dmmv_q4k_shared_scales_probe = try init_guard.createPipeline(src.ptr, "dmmv_q4k_shared_scales_probe");
        pipes.dmmv_q8_0_experts_gu_wave = try init_guard.createPipeline(src.ptr, "dmmv_q8_0_experts_gu_wave");
        pipes.dmmv_q8_0_experts_down_wave = try init_guard.createPipeline(src.ptr, "dmmv_q8_0_experts_down_wave");
        pipes.fitq_rot_quant = try init_guard.createPipeline(src.ptr, "fitq_rot_quant");
        pipes.fitq_experts_gu = try init_guard.createPipeline(src.ptr, "fitq_experts_gu");
        pipes.fitq_experts_down_prep = try init_guard.createPipeline(src.ptr, "fitq_experts_down_prep");
        pipes.fitq_experts_down_prep_w = try init_guard.createPipeline(src.ptr, "fitq_experts_down_prep_w");
        pipes.fitq_experts_down = try init_guard.createPipeline(src.ptr, "fitq_experts_down");
        pipes.fitq_experts_sum = try init_guard.createPipeline(src.ptr, "fitq_experts_sum");
        pipes.fitq_experts_grouped = try init_guard.createPipeline(src.ptr, "fitq_experts_grouped");
        pipes.dmmv_q5k_experts = try init_guard.createPipeline(src.ptr, "dmmv_q5k_experts");
        pipes.dmmv_q6k_experts = try init_guard.createPipeline(src.ptr, "dmmv_q6k_experts");
        pipes.dmmv_iq4xs_experts = try init_guard.createPipeline(src.ptr, "dmmv_iq4xs_experts");
        pipes.dmmv_q4k_experts_batched = try init_guard.createPipeline(src.ptr, "dmmv_q4k_experts_batched");
        pipes.dmmv_q5k_experts_batched = try init_guard.createPipeline(src.ptr, "dmmv_q5k_experts_batched");
        pipes.dmmv_q6k_experts_batched = try init_guard.createPipeline(src.ptr, "dmmv_q6k_experts_batched");
        pipes.dmmv_iq4xs_experts_batched = try init_guard.createPipeline(src.ptr, "dmmv_iq4xs_experts_batched");
        pipes.dmmv_f32_batched = try init_guard.createPipeline(src.ptr, "dmmv_f32_batched");
        pipes.moe_weighted_acc_batched = try init_guard.createPipeline(src.ptr, "moe_weighted_acc_batched");
        pipes.moe_combine_shared_batched = try init_guard.createPipeline(src.ptr, "moe_combine_shared_batched");
        pipes.sigmoid_scale_acc_batched = try init_guard.createPipeline(src.ptr, "sigmoid_scale_acc_batched");
        // T2 (qwen MoE port): grouped Tensor-core routed gate/up experts.
        pipes.build_expert_order_padded = try init_guard.createPipeline(src.ptr, "build_expert_order_padded");
        pipes.build_expert_order_padded_scan = try init_guard.createPipeline(src.ptr, "build_expert_order_padded_scan");
        pipes.build_expert_order_padded_16 = try init_guard.createPipeline(src.ptr, "build_expert_order_padded_16");
        pipes.build_expert_order_padded_16_scan = try init_guard.createPipeline(src.ptr, "build_expert_order_padded_16_scan");
        pipes.gemm_q4k_experts_grouped_tc = try init_guard.createPipeline(src.ptr, "gemm_q4k_experts_grouped_tc");
        pipes.gemm_q4k_experts_grouped_i8 = try init_guard.createPipeline(src.ptr, "gemm_q4k_experts_grouped_i8");
        pipes.gemm_q4k_experts_grouped_i8_direct = try init_guard.createPipeline(src.ptr, "gemm_q4k_experts_grouped_i8_direct");
        pipes.gemm_q4k_experts_grouped_i8_t16 = try init_guard.createPipeline(src.ptr, "gemm_q4k_experts_grouped_i8_t16");
        pipes.gemm_q4k_experts_grouped_i8_t16_direct = try init_guard.createPipeline(src.ptr, "gemm_q4k_experts_grouped_i8_t16_direct");
        pipes.gemm_q4k_experts_grouped_i8_direct_v2 = try init_guard.createPipeline(src.ptr, "gemm_q4k_experts_grouped_i8_direct_v2");
        pipes.gemm_q4k_experts_grouped_i8_m256 = try init_guard.createPipeline(src.ptr, "gemm_q4k_experts_grouped_i8_m256");
        pipes.gemm_q4k_experts_gate_up_q8_m256 = try init_guard.createPipeline(src.ptr, "gemm_q4k_experts_gate_up_q8_m256");
        pipes.gemm_q4k_experts_grouped_i8_t16_direct_v2 = try init_guard.createPipeline(src.ptr, "gemm_q4k_experts_grouped_i8_t16_direct_v2");
        pipes.gemm_q4k_experts_grouped_i8_t16_m64 = try init_guard.createPipeline(src.ptr, "gemm_q4k_experts_grouped_i8_t16_m64");
        pipes.gemm_q4k_experts_grouped_i8_t16_m32 = try init_guard.createPipeline(src.ptr, "gemm_q4k_experts_grouped_i8_t16_m32");
        pipes.gemm_q5k_experts_grouped_i8 = try init_guard.createPipeline(src.ptr, "gemm_q5k_experts_grouped_i8");
        pipes.gemm_q5k_experts_grouped_i8_t16 = try init_guard.createPipeline(src.ptr, "gemm_q5k_experts_grouped_i8_t16");
        pipes.gemm_q5k_experts_grouped_i8_t16_m32 = try init_guard.createPipeline(src.ptr, "gemm_q5k_experts_grouped_i8_t16_m32");
        pipes.gemm_q6k_experts_grouped_i8 = try init_guard.createPipeline(src.ptr, "gemm_q6k_experts_grouped_i8");
        pipes.gemm_q6k_experts_grouped_i8_t16 = try init_guard.createPipeline(src.ptr, "gemm_q6k_experts_grouped_i8_t16");
        pipes.gemm_q6k_experts_grouped_i8_t16_m32 = try init_guard.createPipeline(src.ptr, "gemm_q6k_experts_grouped_i8_t16_m32");
        pipes.gemm_iq4xs_experts_grouped_i8 = try init_guard.createPipeline(src.ptr, "gemm_iq4xs_experts_grouped_i8");
        pipes.gemm_iq4xs_experts_grouped_i8_t16 = try init_guard.createPipeline(src.ptr, "gemm_iq4xs_experts_grouped_i8_t16");
        pipes.gemm_iq4xs_experts_grouped_i8_direct = try init_guard.createPipeline(src.ptr, "gemm_iq4xs_experts_grouped_i8_direct");
        pipes.gemm_iq4xs_experts_grouped_i8_t16_direct = try init_guard.createPipeline(src.ptr, "gemm_iq4xs_experts_grouped_i8_t16_direct");
        pipes.gemm_q5k_experts_grouped_i8_direct = try init_guard.createPipeline(src.ptr, "gemm_q5k_experts_grouped_i8_direct");
        pipes.gemm_q5k_experts_grouped_i8_t16_direct = try init_guard.createPipeline(src.ptr, "gemm_q5k_experts_grouped_i8_t16_direct");
        pipes.gemm_q6k_experts_grouped_i8_direct = try init_guard.createPipeline(src.ptr, "gemm_q6k_experts_grouped_i8_direct");
        pipes.gemm_q6k_experts_grouped_i8_t16_direct = try init_guard.createPipeline(src.ptr, "gemm_q6k_experts_grouped_i8_t16_direct");
        pipes.gemm_q5k_experts_grouped_tc = try init_guard.createPipeline(src.ptr, "gemm_q5k_experts_grouped_tc");
        pipes.gemm_q6k_experts_grouped_tc = try init_guard.createPipeline(src.ptr, "gemm_q6k_experts_grouped_tc");
        // Effort 26 T0: batched-prefill GEMM + SSM kernels.
        pipes.dequant_q4k_to_f16 = try init_guard.createPipeline(src.ptr, "dequant_q4k_to_f16");
        pipes.dequant_q5k_to_f16 = try init_guard.createPipeline(src.ptr, "dequant_q5k_to_f16");
        pipes.dequant_q6k_to_f16 = try init_guard.createPipeline(src.ptr, "dequant_q6k_to_f16");
        pipes.dequant_q8_0_to_f16 = try init_guard.createPipeline(src.ptr, "dequant_q8_0_to_f16");
        pipes.dequant_q8_0_to_f16_blocks = try init_guard.createPipeline(src.ptr, "dequant_q8_0_to_f16_blocks");
        pipes.f32_to_f16 = try init_guard.createPipeline(src.ptr, "f32_to_f16");
        pipes.zero_vec = try init_guard.createPipeline(src.ptr, "zero_vec");
        pipes.zero_vec_many = try init_guard.createPipeline(src.ptr, "zero_vec_many");
        pipes.ssm_conv1d_prepare_par = try init_guard.createPipeline(src.ptr, "ssm_conv1d_prepare_par");
        pipes.swiglu_quantize_act_q8 = try init_guard.createPipeline(src.ptr, "swiglu_quantize_act_q8_0");
        pipes.swiglu_f16 = try init_guard.createPipeline(src.ptr, "swiglu_f16");
        pipes.ssm_delta_net_regs = .{
            try init_guard.createPipeline(src.ptr, "ssm_delta_net_regs1"),
            try init_guard.createPipeline(src.ptr, "ssm_delta_net_regs2"),
            try init_guard.createPipeline(src.ptr, "ssm_delta_net_regs4"),
        };
        pipes.ssm_conv1d_batched_par = try init_guard.createPipeline(src.ptr, "ssm_conv1d_batched_par");
        pipes.ssm_delta_net_dpp = try init_guard.createPipeline(src.ptr, "ssm_delta_net_dpp");
        pipes.ssm_delta_net_sgpr = try init_guard.createPipeline(src.ptr, "ssm_delta_net_sgpr");
        pipes.ssm_prompt_fused = try init_guard.createPipeline(src.ptr, "ssm_prompt_fused");
        pipes.ssm_delta_net_col_regs = try init_guard.createPipeline(src.ptr, "ssm_delta_net_col_regs");
        pipes.ssm_conv1d_state_tail = try init_guard.createPipeline(src.ptr, "ssm_conv1d_state_tail");
        pipes.bf16_to_f16 = try init_guard.createPipeline(src.ptr, "bf16_to_f16");
        pipes.bf16_to_f16_x8 = try init_guard.createPipeline(src.ptr, "bf16_to_f16_x8");
        pipes.add_inplace = try init_guard.createPipeline(src.ptr, "add_inplace");
        pipes.copy_f32 = try init_guard.createPipeline(src.ptr, "copy_f32");
        pipes.concat_rows = try init_guard.createPipeline(src.ptr, "concat_rows");
        pipes.ssm_conv1d_batched = try init_guard.createPipeline(src.ptr, "ssm_conv1d_batched");
        pipes.ssm_conv1d_batched_history = try init_guard.createPipeline(src.ptr, "ssm_conv1d_batched_history");
        pipes.ssm_gated_norm_batched = try init_guard.createPipeline(src.ptr, "ssm_gated_norm_batched");
        pipes.ssm_gated_norm_batched_wave = try init_guard.createPipeline(src.ptr, "ssm_gated_norm_batched_wave");
        pipes.deinterleave_batched = try init_guard.createPipeline(src.ptr, "deinterleave_qgate_batched");
        pipes.rope_batched = try init_guard.createPipeline(src.ptr, "rope_batched");
        pipes.kv_cache_write_batched = try init_guard.createPipeline(src.ptr, if (kv_format == .q8) "kv_cache_write_batched_q8" else "kv_cache_write_batched");
        pipes.attention_causal_batched = try init_guard.createPipeline(src.ptr, "attention_causal_batched");
        pipes.attention_causal_v2 = try init_guard.createPipeline(src.ptr, "attention_causal_batched_v2");
        pipes.attention_causal_tiled = try init_guard.createPipeline(src.ptr, if (kv_format == .q8) "attention_causal_tiled_q8" else "attention_causal_tiled");
        pipes.attention_causal_q8_prefill = try init_guard.createPipeline(src.ptr, "attention_causal_q8_prefill");
        pipes.attention_causal_q8_prefill32 = try init_guard.createPipeline(src.ptr, "attention_causal_q8_prefill32");
        pipes.q8_attention_prepare_q = try init_guard.createPipeline(src.ptr, if (q8_attention_half) "q8_attention_prepare_q_f16" else "q8_attention_prepare_q");
        pipes.q8_attention_prepare_kv = try init_guard.createPipeline(src.ptr, if (q8_attention_half) "q8_attention_prepare_kv_f16" else "q8_attention_prepare_kv");
        pipes.q8_attention_softmax = try init_guard.createPipeline(src.ptr, if (q8_attention_half) "q8_attention_softmax_f16" else "q8_attention_softmax");
        pipes.f32_blas_prepare_q = try init_guard.createPipeline(src.ptr, "q8_attention_prepare_q_f16");
        pipes.f32_blas_prepare_kv = try init_guard.createPipeline(src.ptr, if (kv_format == .q8) "f32_attention_prepare_kv_f16_q8kv" else "f32_attention_prepare_kv_f16");
        pipes.f32_blas_softmax = try init_guard.createPipeline(src.ptr, "q8_attention_softmax_f16");
        if (comptime is_rocm and !is_level_zero) {
            pipes.f32_blas_prepare_kv_steps = try init_guard.createPipeline(src.ptr, if (kv_format == .q8) "f32_attention_prepare_kv_f16_q8kv_steps" else "f32_attention_prepare_kv_f16_steps");
            pipes.f32_blas_qk_softmax = try init_guard.createPipeline(src.ptr, "f32_attention_qk_softmax_f16");
            pipes.f32_blas_prepare_kv_vtiles = try init_guard.createPipeline(src.ptr, if (kv_format == .q8) "f32_attention_prepare_kv_f16_q8kv_steps_vtiles" else "f32_attention_prepare_kv_f16_steps_vtiles");
            pipes.f32_blas_qk_softmax_pv = try init_guard.createPipeline(src.ptr, "f32_attention_qk_softmax_pv_f16");
            pipes.lmq2_quantize = try init_guard.createPipeline(src.ptr, "lmq2_quantize");
            pipes.lmq2_input = try init_guard.createPipeline(src.ptr, "lmq2_input");
            inline for (.{ "lmq2_pass1_t1", "lmq2_pass1_t2", "lmq2_pass1_t3", "lmq2_pass1_t4", "lmq2_pass1_t8" }, 0..) |name, i| pipes.lmq2_pass1[i] = try init_guard.createPipeline(src.ptr, name);
            pipes.lmq2_pass2 = try init_guard.createPipeline(src.ptr, "lmq2_pass2");
            inline for (.{ "lmq2_cand_t1", "lmq2_cand_t4", "lmq2_cand_t8" }, 0..) |name, i| pipes.lmq2_cand[i] = try init_guard.createPipeline(src.ptr, name);
        } else {
            // Kernels for gfx12, not in the CUDA or Level Zero module.
            const none: CudaPipeline = .{ .handle = null, .max_threads = 0, .shared_mem = 0 };
            pipes.f32_blas_prepare_kv_steps = none;
            pipes.f32_blas_qk_softmax = none;
            pipes.f32_blas_prepare_kv_vtiles = none;
            pipes.f32_blas_qk_softmax_pv = none;
            pipes.lmq2_quantize = none;
            pipes.lmq2_input = none;
            pipes.lmq2_pass1 = @splat(none);
            pipes.lmq2_pass2 = none;
            pipes.lmq2_cand = @splat(none);
        }
        pipes.f32_blas_softmax_qsa = try init_guard.createPipeline(src.ptr, "q8_attention_softmax_f16_qsa");
        pipes.q8_attention_finish = try init_guard.createPipeline(src.ptr, "q8_attention_finish");
        // Effort 28 4c: batched-decode GEMMs (weights read once over B rows).
        pipes.gemm[0] = try init_guard.createPipeline(src.ptr, "gemm_q4k_tiled_v2");
        pipes.gemm[1] = try init_guard.createPipeline(src.ptr, "gemm_q5k_tiled_v2");
        pipes.gemm[2] = try init_guard.createPipeline(src.ptr, "gemm_q6k_tiled_v2");
        pipes.gemm[3] = try init_guard.createPipeline(src.ptr, "gemm_q8_0_tiled_v2");
        pipes.gemm_f32 = try init_guard.createPipeline(src.ptr, "gemm_f32_tiled_v2");
        pipes.gemm_f32_splitk = try init_guard.createPipeline(src.ptr, "gemm_f32_tiled_splitk");
        pipes.splitk_reduce = try init_guard.createPipeline(src.ptr, "splitk_reduce");
        pipes.f32_split_f16 = try init_guard.createPipeline(src.ptr, "f32_split_f16");
        pipes.gemm_q4k_tc = try init_guard.createPipeline(src.ptr, "gemm_q4k_tc");
        pipes.gemm_q4k_dp4a = try init_guard.createPipeline(src.ptr, "gemm_q4k_dp4a");
        pipes.gemm_q4k_wmma_i8 = try init_guard.createPipeline(src.ptr, "gemm_q4k_wmma_i8");
        pipes.gemm_q5k_wmma_i8 = try init_guard.createPipeline(src.ptr, "gemm_q5k_wmma_i8");
        pipes.gemm_q6k_wmma_i8 = try init_guard.createPipeline(src.ptr, "gemm_q6k_wmma_i8");
        for (&pipes.gemm_wmma_i8_m256, [_][*:0]const u8{ "gemm_q4k_wmma_i8_m256", "gemm_q5k_wmma_i8_m256", "gemm_q6k_wmma_i8_m256" }) |*pipe, name| pipe.* = try init_guard.createPipeline(src.ptr, name);
        for (&pipes.gemm_short, [_][*:0]const u8{ "gemm_q4k_short_t8", "gemm_q5k_short_t8", "gemm_q6k_short_t8", "gemm_q4k_short_t16", "gemm_q5k_short_t16", "gemm_q6k_short_t16" }) |*pipe, name| pipe.* = try init_guard.createPipeline(src.ptr, name);
        pipes.gemm_q4k_wmma_i8_t48 = try init_guard.createPipeline(src.ptr, "gemm_q4k_wmma_i8_t48");
        pipes.gemm_q4k_wmma_i8_t48_direct = try init_guard.createPipeline(src.ptr, "gemm_q4k_wmma_i8_t48_direct");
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
        pipes.gemm_q8_0_wmma_i8_t80 = try init_guard.createPipeline(src.ptr, "gemm_q8_0_wmma_i8_t80");
        pipes.gemm_q8_0_wmma_i8_t16 = try init_guard.createPipeline(src.ptr, "gemm_q8_0_wmma_i8_t16");
        pipes.gemm_q4k_wmma_i8_t16 = try init_guard.createPipeline(src.ptr, "gemm_q4k_wmma_i8_t16");
        pipes.gemm_q5k_wmma_i8_t16 = try init_guard.createPipeline(src.ptr, "gemm_q5k_wmma_i8_t16");
        pipes.gemm_q6k_wmma_i8_t16 = try init_guard.createPipeline(src.ptr, "gemm_q6k_wmma_i8_t16");
        pipes.gemm_f16_tc = try init_guard.createPipeline(src.ptr, "gemm_f16_tc");
        pipes.gemm_q4k_tc_lowsmem = try init_guard.createPipeline(src.ptr, "gemm_q4k_tc_lowsmem");
        // mma.sync kernel: use nvcc-compiled cubin (NVRTC generates wrong SASS for mma.sync)
        pipes.gemm_q4k_mma_lowsmem = blk: {
            const cc = shim.cuda_compute_capability(ctx);
            log.info("mma.sync cubin: cc={d}, trying nvcc cubin path", .{cc});
            if (cc >= 89) {
                const cubin_data = if (cc >= 100) @embedFile("../cuda/cubins/mma_kernel.sm120.fatbin") else @embedFile("../cuda/cubins/mma_kernel.sm89.fatbin");
                log.info("mma.sync cubin: {d} bytes embedded", .{cubin_data.len});
                if (init_guard.createPipelineFromImage(cubin_data.ptr, cubin_data.len, "gemm_q4k_mma_lowsmem")) |pipe| {
                    log.info("mma.sync: nvcc cubin loaded OK", .{});
                    break :blk pipe;
                } else |err| {
                    log.warn("mma.sync: cubin load failed ({s}), falling back to NVRTC", .{@errorName(err)});
                }
            } else {
                log.info("mma.sync: cc<89, using NVRTC", .{});
            }
            break :blk init_guard.createPipeline(src.ptr, "gemm_q4k_mma_lowsmem") catch
                try init_guard.createPipeline(src.ptr, "gemm_q4k_tc_lowsmem");
        };
        pipes.gemm_q4k_gate_up_swiglu = try init_guard.createPipeline(src.ptr, "gemm_q4k_gate_up_swiglu_lowsmem");
        pipes.gemm_q8_0_tc_lowsmem = try init_guard.createPipeline(src.ptr, "gemm_q8_0_tc_lowsmem");
        pipes.gemm_q6k_tc_lowsmem = try init_guard.createPipeline(src.ptr, "gemm_q6k_tc_lowsmem");
        pipes.gemm_q5k_tc_lowsmem = try init_guard.createPipeline(src.ptr, "gemm_q5k_tc_lowsmem");
        pipes.quantize_act_q8 = try init_guard.createPipeline(src.ptr, "quantize_act_q8_0");
        pipes.gemm_q4k_q8_dp4a = try init_guard.createPipeline(src.ptr, "gemm_q4k_q8_dp4a");
        // Effort 28: token-batch matvecs B=2..16 (idx B-2) for every common decode
        // quant — Q4_K covers most proj/gate/up; Q6_K/Q5_K/Q8_0 cover the residual
        // O-proj/FFN-down/SSM-out on mixed-quant layers. B=9..16 extends btok past
        // the old 8-cap into the higher-concurrency serving regime (btok stays
        // bandwidth-bound to the ~B≈27 roofline crossover vs the padded tile GEMM).
        inline for ([_][]const u8{ "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "20", "21", "22", "23", "24", "25", "26", "27" }, 0..) |suf, i| {
            pipes.dmmv_q4k_btok[i] = try init_guard.createPipeline(src.ptr, "dmmv_q4k_btok" ++ suf);
            pipes.dmmv_q6k_btok[i] = try init_guard.createPipeline(src.ptr, "dmmv_q6k_btok" ++ suf);
            pipes.dmmv_q5k_btok[i] = try init_guard.createPipeline(src.ptr, "dmmv_q5k_btok" ++ suf);
            pipes.dmmv_q8_0_btok[i] = try init_guard.createPipeline(src.ptr, if (i < 7 and btok_tr) "dmmv_q8_0_btok" ++ suf ++ "_tr" else "dmmv_q8_0_btok" ++ suf);
        }
        inline for (.{ "2", "3", "4", "5", "6", "7", "8" }, 0..) |suf, i| {
            pipes.dmmv_q8_0_btok_r4[i] = try init_guard.createPipeline(src.ptr, if (btok_tr) "dmmv_q8_0_btok" ++ suf ++ "_r4_tr" else "dmmv_q8_0_btok" ++ suf ++ "_r4");
        }
        pipes.dmmv_q8_0_btok8_r4x4 = try init_guard.createPipeline(src.ptr, "dmmv_q8_0_btok8_r4x4");
        log.info("nvrtc: compiled {d} kernel pipelines", .{193});

        const f4 = @sizeOf(f32);
        const max_act = @max(d.n_ff, d.conv_channels); // 12288 vs 8192 → 12288
        // Batched MoE buffers hold all n_used experts' gate/up/swiglu (slot-major),
        // plus one more slot for a shared expert that runs with them.
        const moe_act = @max(max_act, (d.n_experts_used + 1) * d.n_ff);
        // MoE: down_buf is slot-major [n_used * n_embd]; keep ≥64 for the SSM beta reuse.
        const down_elems = @max(@as(u32, 64), d.n_experts_used * d.n_embd);
        // Tiny-but-nonzero stubs so the dense path (n_experts==0) still allocates/free uniformly.
        const router_logits_elems = @max(@as(u32, 1), d.n_experts);
        const router_out_elems = @max(@as(u32, 1), 2 * d.n_experts_used);
        const state_layers = d.n_layers + model.config.n_nextn_layers;
        var self = ForwardCuda{
            .mtp_process_policy = readMtpProcessPolicy(),
            .allocator = allocator,
            .ctx = ctx,
            .model = model,
            .d = d,
            .max_ctx = max_ctx,
            .kv_format = kv_format,
            .q8_kv_arith = q8_kv_arith,
            .long_q8 = kv_storage.hybridLongQ8(kv_format, model.config.architecture, max_ctx, is_rocm and !is_level_zero),
            .q8_attention_half = q8_attention_half,
            .q8_decode_v2_q4 = q8_decode_v2_q4,
            .q8_decode_v2_q5 = q8_decode_v2_q5,
            .pipes = pipes,
            .hidden = try init_guard.createBuffer(d.n_embd * f4),
            .norm_buf = try init_guard.createBuffer(d.n_embd * f4),
            .qfull_buf = try init_guard.createBuffer(2 * d.q_dim * f4),
            .q_buf = try init_guard.createBuffer(d.q_dim * f4),
            .k_buf = try init_guard.createBuffer(d.kv_dim * f4),
            .v_buf = try init_guard.createBuffer(d.kv_dim * f4),
            .gate_buf = try init_guard.createBuffer(moe_act * f4),
            .attn_out_buf = try init_guard.createBuffer(d.conv_channels * f4),
            .ffn_norm_buf = try init_guard.createBuffer(d.n_embd * f4),
            .up_buf = try init_guard.createBuffer(moe_act * f4),
            .swiglu_buf = try init_guard.createBuffer(moe_act * f4),
            .router_buf = try init_guard.createBuffer(64 * f4),
            .down_buf = try init_guard.createBuffer(down_elems * f4),
            .logits_buf = try init_guard.createBuffer(d.vocab * f4),
            .argmax_buf = try init_guard.createBuffer(@sizeOf(u32)),
            .argmax_partial_buf = try init_guard.createBuffer(128 * (@sizeOf(f32) + @sizeOf(u32))),
            .tok_in_buf = try init_guard.createBuffer(@sizeOf(u32)),
            .router_logits_buf = try init_guard.createBuffer(router_logits_elems * f4),
            .router_out_buf = try init_guard.createBuffer(router_out_elems * @sizeOf(u32)),
            .gate_scalar_buf = try init_guard.createBuffer(moe_verify_max_t * f4),
            .router_done_buf = try init_guard.createBuffer(moe_verify_max_t * @sizeOf(u32)),
            .moe_group_buf = try init_guard.createBuffer(moe_group_words * @sizeOf(u32)),
            .chain_buf = try init_guard.createBuffer(chain_words * @sizeOf(u32)),
            .moe_verify_act = try init_guard.createBuffer(if (d.n_experts > 0) moe_verify_max_t * moe_act * f4 else f4),
            .host_embed = try buffer.allocHost(f32, d.n_embd),
            .host_tok = try buffer.allocHost(u32, 1),
            .host_tok_in = try buffer.allocHost(u32, 1),
            .host_router_ids = try init_guard.alloc(u32, @max(@as(u32, 1), d.n_experts_used)),
            .inv_freq = try init_guard.createBuffer((d.rope_dim / 2) * f4),
            .sinks = try init_guard.createBuffer(state_layers * d.n_head * f4),
            .kv_k = try init_guard.alloc(CudaBuffer, state_layers),
            .kv_v = try init_guard.alloc(CudaBuffer, state_layers),
            .ssm_conv_state = try init_guard.alloc(CudaBuffer, state_layers),
            .ssm_state = try init_guard.alloc(CudaBuffer, state_layers),
            .conv_off = try init_guard.alloc(u32, state_layers),
            .layer_is_attn = try init_guard.alloc(bool, state_layers),
        };

        if (comptime is_rocm) {
            const fused_ffn = host_io.getenv("ZINC_ROCM_FUSED_FFN");
            self.use_fused_decode_ffn = if (fused_ffn) |v| !(std.mem.eql(u8, v, "0") or
                std.ascii.eqlIgnoreCase(v, "off") or std.ascii.eqlIgnoreCase(v, "false") or
                std.ascii.eqlIgnoreCase(v, "no")) else true;
            if (self.use_fused_decode_ffn) {
                log.info("ROCm fused dense FFN: Q4_K gate/up/SwiGLU share one kernel", .{});
            }
            const pair_reduce = host_io.getenv("ZINC_ROCM_DECODE_PAIR_REDUCE");
            self.use_decode_pair_reduce = if (pair_reduce) |v| !(std.mem.eql(u8, v, "0") or
                std.ascii.eqlIgnoreCase(v, "off") or std.ascii.eqlIgnoreCase(v, "false") or
                std.ascii.eqlIgnoreCase(v, "no")) else true;
            const q4_pair_reduce = host_io.getenv("ZINC_ROCM_Q4_PAIR_REDUCE");
            self.use_q4_pair_reduce = if (q4_pair_reduce) |v| !(std.mem.eql(u8, v, "0") or
                std.ascii.eqlIgnoreCase(v, "off") or std.ascii.eqlIgnoreCase(v, "false") or
                std.ascii.eqlIgnoreCase(v, "no")) else true;
            // Level Zero defaults: the FFN gate/up/SwiGLU kernel reads F32
            // activations. Its packed-Q8 form ran at ~45% of memory bandwidth
            // on the Arc Pro B70 (Qwen 3.5 9B decode 66 -> 80 tok/s without it).
            // The dedicated Q6_K down path is off too: the down projection then
            // takes the shared Q6_K projection path (still packed Q8, other
            // row width), at the same speed, and a 128-token greedy reply
            // matched ZINC Vulkan where the dedicated path diverged at a near
            // tie. Every other packed-Q8 matvec stays on: the F32 forms were
            // slower there. The environment variables still override.
            const decode_q8_ffn = host_io.getenv("ZINC_ROCM_DECODE_Q8_FFN");
            self.use_decode_q8_ffn = if (decode_q8_ffn) |v| !(std.mem.eql(u8, v, "0") or
                std.ascii.eqlIgnoreCase(v, "off") or std.ascii.eqlIgnoreCase(v, "false") or
                std.ascii.eqlIgnoreCase(v, "no")) else !is_level_zero;
            const decode_q8_q6 = host_io.getenv("ZINC_ROCM_DECODE_Q8_Q6");
            self.use_decode_q8_q6 = if (decode_q8_q6) |v| !(std.mem.eql(u8, v, "0") or
                std.ascii.eqlIgnoreCase(v, "off") or std.ascii.eqlIgnoreCase(v, "false") or
                std.ascii.eqlIgnoreCase(v, "no")) else !is_level_zero;
            const decode_q8_lm = host_io.getenv("ZINC_ROCM_DECODE_Q8_LM");
            self.use_decode_q8_lm = if (decode_q8_lm) |v| !(std.mem.eql(u8, v, "0") or
                std.ascii.eqlIgnoreCase(v, "off") or std.ascii.eqlIgnoreCase(v, "false") or
                std.ascii.eqlIgnoreCase(v, "no")) else true;
            const decode_q8_q4 = host_io.getenv("ZINC_ROCM_DECODE_Q8_Q4");
            self.use_decode_q8_q4 = if (decode_q8_q4) |v| !(std.mem.eql(u8, v, "0") or
                std.ascii.eqlIgnoreCase(v, "off") or std.ascii.eqlIgnoreCase(v, "false") or
                std.ascii.eqlIgnoreCase(v, "no")) else true;
            const decode_q8_q6_proj = host_io.getenv("ZINC_ROCM_DECODE_Q8_Q6_PROJ");
            self.use_decode_q8_q6_proj = if (decode_q8_q6_proj) |v| !(std.mem.eql(u8, v, "0") or
                std.ascii.eqlIgnoreCase(v, "off") or std.ascii.eqlIgnoreCase(v, "false") or
                std.ascii.eqlIgnoreCase(v, "no")) else true;
            const decode_q8_q5 = host_io.getenv("ZINC_ROCM_DECODE_Q8_Q5");
            self.use_decode_q8_q5 = if (decode_q8_q5) |v| !(std.mem.eql(u8, v, "0") or
                std.ascii.eqlIgnoreCase(v, "off") or std.ascii.eqlIgnoreCase(v, "false") or
                std.ascii.eqlIgnoreCase(v, "no")) else true;
            const decode_q8_q4_pair = host_io.getenv("ZINC_ROCM_DECODE_Q8_Q4_PAIR");
            self.use_decode_q8_q4_pair = if (decode_q8_q4_pair) |v| !(std.mem.eql(u8, v, "0") or
                std.ascii.eqlIgnoreCase(v, "off") or std.ascii.eqlIgnoreCase(v, "false") or
                std.ascii.eqlIgnoreCase(v, "no")) else true;
            const argmax_v2 = host_io.getenv("ZINC_ROCM_ARGMAX_V2");
            self.use_argmax_v2 = if (argmax_v2) |v| !(std.mem.eql(u8, v, "0") or
                std.ascii.eqlIgnoreCase(v, "off") or std.ascii.eqlIgnoreCase(v, "false") or
                std.ascii.eqlIgnoreCase(v, "no")) else true;
            const decode_ssm_col_warp = host_io.getenv("ZINC_ROCM_DECODE_SSM_COL_WARP");
            self.use_decode_ssm_col_warp = if (decode_ssm_col_warp) |v| !(std.mem.eql(u8, v, "0") or
                std.ascii.eqlIgnoreCase(v, "off") or std.ascii.eqlIgnoreCase(v, "false") or
                std.ascii.eqlIgnoreCase(v, "no")) else true;
            const decode_ssm_fast = host_io.getenv("ZINC_ROCM_DECODE_SSM_FAST");
            self.use_decode_ssm_fast = if (decode_ssm_fast) |v| !(std.mem.eql(u8, v, "0") or
                std.ascii.eqlIgnoreCase(v, "off") or std.ascii.eqlIgnoreCase(v, "false") or
                std.ascii.eqlIgnoreCase(v, "no")) else true;
            const fused_ssm_f32 = host_io.getenv("ZINC_ROCM_FUSED_SSM_F32");
            self.use_fused_ssm_f32 = if (fused_ssm_f32) |v| !(std.mem.eql(u8, v, "0") or
                std.ascii.eqlIgnoreCase(v, "off") or std.ascii.eqlIgnoreCase(v, "false") or
                std.ascii.eqlIgnoreCase(v, "no")) else true;
            if (self.use_fused_ssm_f32) {
                log.info("ROCm fused SSM F32: alpha/beta projections share one kernel", .{});
            }
            const fused_q4_pairs = host_io.getenv("ZINC_ROCM_FUSED_Q4_PAIRS");
            self.use_fused_q4_pairs = if (fused_q4_pairs) |v| !(std.mem.eql(u8, v, "0") or
                std.ascii.eqlIgnoreCase(v, "off") or std.ascii.eqlIgnoreCase(v, "false") or
                std.ascii.eqlIgnoreCase(v, "no")) else true;
            if (self.use_fused_q4_pairs) {
                log.info("ROCm fused Q4_K pairs: attention K/V and SSM qkv/gate share kernels", .{});
            }
            const fused_attn = host_io.getenv("ZINC_ROCM_FUSED_ATTN_FRONTEND");
            self.use_fused_attn_frontend = if (fused_attn) |v| !(std.mem.eql(u8, v, "0") or
                std.ascii.eqlIgnoreCase(v, "off") or std.ascii.eqlIgnoreCase(v, "false") or
                std.ascii.eqlIgnoreCase(v, "no")) else true;
            if (self.kv_format == .f32 and self.use_fused_attn_frontend) {
                log.info("ROCm fused attention front-end: deinterleave, norm, RoPE, and KV write share one kernel", .{});
            }
            // Its quantizer takes each head in whole 32-value groups.
            self.use_fused_attn_frontend_q8 = self.kv_format == .q8 and self.use_fused_attn_frontend and d.head_dim % 32 == 0 and
                envFlag("ZINC_FUSED_ATTN_Q8", true);
            if (self.use_fused_attn_frontend_q8) {
                log.info("ROCm fused attention front-end: deinterleave, norm, RoPE, and the Q8 KV write share one kernel", .{});
            }
            const rms_q8 = host_io.getenv("ZINC_ROCM_RMS_Q8");
            self.use_rocm_rms_q8 = if (rms_q8) |v| !(std.mem.eql(u8, v, "0") or
                std.ascii.eqlIgnoreCase(v, "off") or std.ascii.eqlIgnoreCase(v, "false") or
                std.ascii.eqlIgnoreCase(v, "no")) else true;
            if (self.use_rocm_rms_q8) {
                log.info("ROCm fused RMS + Q8 activation packing enabled", .{});
            }
            // A single ordered HIP stream does not require a completion event for
            // every asynchronously submitted command group. The final tail or an
            // explicit waitPending fence drains all prior launches. This is a
            // measured win across dense, hybrid, and MoE Qwen on the R9700; retain
            // an explicit `=0` fallback for diagnosis.
            self.lightweight_rocm_commands = envFlag("ZINC_ROCM_LIGHT_COMMANDS", true);
            self.use_btok_lds = envFlag("ZINC_BTOK_LDS", true);
            if (comptime !is_level_zero) {
                self.wgp_count = shim.cuda_sm_count(self.ctx);
                self.btok8_p_grid = 2 * shim.cuda_sm_count(self.ctx);
                self.use_btok8_p = self.use_btok_lds and self.btok8_p_grid > 0 and envFlag("ZINC_BTOK8_P", true);
                self.btok8_ph_grid = 4 * shim.cuda_sm_count(self.ctx);
                self.use_btok8_ph = self.use_btok_lds and self.btok8_ph_grid > 0 and envFlag("ZINC_BTOK8_PH", true);
                self.btok_rows_grid = 2 * shim.cuda_sm_count(self.ctx);
                self.use_btok_p_rows = self.use_btok_lds and self.btok_rows_grid > 0 and envFlag("ZINC_BTOK_P_ROWS", true);
                self.use_btok_ph_rows = self.use_btok_lds and self.btok_rows_grid > 0 and envFlag("ZINC_BTOK_PH_ROWS", true);
            }
            self.cublas_min_t = 1;
        }
        self.use_qsa_rows = envFlag("ZINC_QSA_ROWS", true);
        self.prefill_wmma_acc = envFlag("ZINC_PREFILL_WMMA_ACC", true);
        self.prefill_wmma_m256 = is_rocm and !is_level_zero and envFlag("ZINC_PREFILL_WMMA_M256", true);
        self.prefill_wmma_overlap = is_rocm and !is_level_zero and envFlag("ZINC_PREFILL_WMMA_OVERLAP", true);
        self.short_prompts = is_rocm and !is_level_zero and self.q4 == null and d.n_experts == 0 and d.n_embd % 1024 == 0 and envFlag("ZINC_SHORT_PROMPTS", true);
        self.use_ple_rows = envFlag("ZINC_PLE_ROWS", true);
        self.use_dense_rows = envFlag("ZINC_ATTN_DENSE_ROWS", true);
        self.use_slot_hc_fuse = envFlag("ZINC_SLOT_HC_FUSE", true);
        self.use_mtp_fused_attn = envFlag("ZINC_MTP_FUSED_ATTN", true);
        self.mtp_prime_device = envFlag("ZINC_MTP_PRIME_GPU", true);
        self.use_ssm_rows = envFlag("ZINC_SSM_ROWS", true);
        self.use_combine_gate = envFlag("ZINC_COMBINE_GATE", true);
        self.use_q8_dw = envFlag("ZINC_Q8_DW", true);
        self.use_down_warm = envFlag("ZINC_DOWN_WARM", true);
        self.use_ssm_nt = envFlag("ZINC_SSM_NT", true);
        self.use_hc_down_up = is_rocm and !is_level_zero and envFlag("ZINC_HC_DOWN_UP", true);
        self.use_hc_norm_down_up = self.use_hc_down_up and envFlag("ZINC_HC_NORM_DOWN_UP", true) and host_io.getenv("ZINC_Q4_DIAG_POS") == null;
        self.use_hc_norm_down_up_tok = is_rocm and !is_level_zero and envFlag("ZINC_HC_NORM_DOWN_UP_TOK", true) and host_io.getenv("ZINC_Q4_DIAG_POS") == null;
        self.use_early_ssm_out = is_rocm and !is_level_zero and envFlag("ZINC_EARLY_SSM_OUT", true);
        self.use_slot_ssm_nt = is_rocm and !is_level_zero and self.use_ssm_nt and envFlag("ZINC_SLOT_SSM_NT", true);
        self.use_slot_early_ssm_out = self.use_slot_ssm_nt and envFlag("ZINC_SLOT_EARLY_SSM_OUT", true);
        self.use_slot_early_ssm = self.use_slot_ssm_nt and envFlag("ZINC_SLOT_EARLY_SSM", true);
        self.use_slot_rings = self.use_slot_ssm_nt and self.use_ssm_rows and envFlag("ZINC_SLOT_RINGS", true);
        self.use_slot_early_hc = is_rocm and !is_level_zero and envFlag("ZINC_SLOT_EARLY_HC", true);
        self.use_verify_early_hc = is_rocm and !is_level_zero and envFlag("ZINC_VERIFY_EARLY_HC", true);
        self.use_verify_early_ssm = is_rocm and !is_level_zero and envFlag("ZINC_VERIFY_EARLY_SSM", true);
        self.use_early_indexer = is_rocm and !is_level_zero and envFlag("ZINC_QSA_EARLY", true);
        self.use_slot_early_router = is_rocm and !is_level_zero and envFlag("ZINC_SLOT_EARLY_ROUTER", true);
        self.use_rows_kernels = is_rocm and !is_level_zero and envFlag("ZINC_QWEN4_ROWS", true) and d.n_embd == 2048 and
            d.n_experts == 256 and d.n_experts_used == 8 and d.n_ff == 512 and d.shexp_ff == 512;
        self.rows_spread = self.wgp_count >= qwen4_cuda.rows_down_blocks and host_io.getenv("HSA_CU_MASK") == null and host_io.getenv("ROC_GLOBAL_CU_MASK") == null;
        self.use_slot_pipeline = is_rocm and !is_level_zero and envFlag("ZINC_SLOT_PIPELINE", true);
        self.use_direct_launches = is_rocm and !is_level_zero and envFlag("ZINC_DIRECT_LAUNCHES", true);
        self.use_slot_attn_gate = is_rocm and !is_level_zero and envFlag("ZINC_SLOT_ATTN_GATE", true);
        self.use_slot_sampling = envFlag("ZINC_SLOT_SAMPLING", true);
        self.use_slot_sample_shared = envFlag("ZINC_SLOT_SAMPLE_SHARED", true);
        self.use_sample_tau_top = envFlag("ZINC_SAMPLE_TAU_TOP", true);
        self.use_sample_select_tau = envFlag("ZINC_SAMPLE_SELECT_TAU", true);
        self.btok_tr = qwen4_cuda.btokTrOn();
        self.use_router_gu = is_rocm and !is_level_zero and envFlag("ZINC_ROUTER_GU", true);
        self.use_router_gu_down = self.use_router_gu and envFlag("ZINC_ROUTER_GU_DOWN", true);
        self.use_plain_early_hc = self.use_router_gu_down and envFlag("ZINC_PLAIN_EARLY_HC", true);
        self.use_plain_early_ffn_hc = self.use_plain_early_hc and self.use_early_ssm_out and envFlag("ZINC_PLAIN_EARLY_FFN_HC", true);
        self.use_early_in_proj = self.use_hc_down_up and envFlag("ZINC_EARLY_IN_PROJ", true);
        self.use_qkv_multi = envFlag("ZINC_QKV_MULTI", true);
        self.use_ssm_prefetch = envFlag("ZINC_SSM_PREFETCH", true);
        self.use_qkv_rows = envFlag("ZINC_QKV_ROWS", true);
        self.use_tok_one_sync = envFlag("ZINC_TOK_ONE_SYNC", true);

        // GPU-side embed: enable only when token_embd.weight is Q4_K and the row
        // length is a whole number of 256-superblocks (always true for these
        // dense qwen models). Other quants (e.g. the 35B MoE's Q8_0) keep the CPU
        // dequant path. The device buffer pointer is stable for the model's life.
        if (model.get("token_embd.weight")) |t| {
            self.embed_weight = &t.gpu_buffer;
            self.embed_gpu = t.gpu_buffer.handle != null and t.info.type_ == .q4_k and d.n_embd % 256 == 0;
        }

        // Per-layer KV / SSM state, sized only for the layer type. We still
        // allocate a tiny stub for the "wrong" type so deinit is uniform.
        // Detect layer type from tensor presence: attention layers have
        // attn_q.weight, SSM layers have attn_qkv.weight.
        for (self.layer_is_attn, 0..) |*attn, li| attn.* = model.getLayer(@intCast(li), "attn_q.weight") != null;
        // Where the weights fill the card, the caches and states are cut from
        // one allocation (buffer.Block): 96 MiB less for the 80 of Qwen 3.8 27B
        // at 4,096 tokens.
        var block: ?buffer.Block = null;
        if (self.weightsFillCard()) {
            var bytes: usize = 0;
            for (self.layer_is_attn) |attn| bytes += if (attn) 2 * buffer.Block.bytes(kv_bytes) else buffer.Block.bytes(d.conv_state_len * f4) + buffer.Block.bytes(d.ssm_state_len * f4);
            self.layer_memory = init_guard.createBuffer(bytes) catch |err| {
                logKvDoesNotFit(kv_format, max_ctx);
                return err;
            };
            block = .{ .memory = self.layer_memory };
        }
        for (0..state_layers) |li| {
            const L: u32 = @intCast(li);
            self.conv_off[li] = 0;
            if (li < 8 or li >= d.n_layers) log.info("  layer {d}: {s}", .{ li, if (self.layer_is_attn[li]) "attention" else "SSM" });
            if (li == 0 and d.n_experts > 0) {
                if (model.getLayer(L, "ffn_gate_exps.weight")) |w| log.info("  ffn_gate_exps: type={} dims={any}", .{ w.info.type_, w.info.dims[0..@min(w.info.n_dims, 3)] });
                if (model.getLayer(L, "ffn_down_exps.weight")) |w| log.info("  ffn_down_exps: type={} dims={any}", .{ w.info.type_, w.info.dims[0..@min(w.info.n_dims, 3)] });
                if (model.getLayer(L, "ffn_gate_shexp.weight")) |w| log.info("  ffn_gate_shexp: type={} dims={any}", .{ w.info.type_, w.info.dims[0..@min(w.info.n_dims, 3)] });
                if (model.getLayer(L, "ffn_down_shexp.weight")) |w| log.info("  ffn_down_shexp: type={} dims={any}", .{ w.info.type_, w.info.dims[0..@min(w.info.n_dims, 3)] });
                if (model.getLayer(L, "ffn_gate_inp.weight")) |w| log.info("  ffn_gate_inp: type={} dims={any}", .{ w.info.type_, w.info.dims[0..@min(w.info.n_dims, 3)] });
            }
            if (self.layer_is_attn[li]) {
                self.kv_k[li] = (if (block) |*b| layerView(&init_guard, b, kv_bytes) else paged_rows.createBuffer(&init_guard, model, kv_bytes, kv_device_bytes)) catch |err| {
                    logKvDoesNotFit(kv_format, max_ctx);
                    return err;
                };
                self.kv_v[li] = (if (block) |*b| layerView(&init_guard, b, kv_bytes) else paged_rows.createBuffer(&init_guard, model, kv_bytes, kv_device_bytes)) catch |err| {
                    logKvDoesNotFit(kv_format, max_ctx);
                    return err;
                };
                self.ssm_conv_state[li] = try init_guard.createBuffer(f4);
                self.ssm_state[li] = try init_guard.createBuffer(f4);
            } else {
                self.kv_k[li] = try init_guard.createBuffer(f4);
                self.kv_v[li] = try init_guard.createBuffer(f4);
                self.ssm_conv_state[li] = try if (block) |*b| layerView(&init_guard, b, d.conv_state_len * f4) else init_guard.createBuffer(d.conv_state_len * f4);
                self.ssm_state[li] = try if (block) |*b| layerView(&init_guard, b, d.ssm_state_len * f4) else init_guard.createBuffer(d.ssm_state_len * f4);
                // zero-init the SSM state
                try zeroBuffer(allocator, ctx, &self.ssm_conv_state[li], d.conv_state_len);
                try zeroBuffer(allocator, ctx, &self.ssm_state[li], d.ssm_state_len);
            }
        }

        // inv_freq[k] = 1 / (freq_base ^ (2k / rope_dim)), k = 0 .. rope_dim/2-1
        {
            const half = d.rope_dim / 2;
            const hf = try allocator.alloc(f32, half);
            defer allocator.free(hf);
            for (0..half) |k| {
                const exp = @as(f32, @floatFromInt(2 * k)) / @as(f32, @floatFromInt(d.rope_dim));
                hf[k] = 1.0 / std.math.pow(f32, d.rope_freq_base, exp);
            }
            buffer.upload(ctx, &self.inv_freq, std.mem.sliceAsBytes(hf));
        }

        // The router's block counters start at 0; each launch leaves them there.
        const zero_counters: [moe_verify_max_t]u32 = @splat(0);
        buffer.upload(ctx, &self.router_done_buf, std.mem.asBytes(&zero_counters));
        const zero_group: [moe_group_words]u32 = @splat(0);
        buffer.upload(ctx, &self.moe_group_buf, std.mem.asBytes(&zero_group));
        const chain_init: [chain_words]u32 = @splat(0);
        buffer.upload(ctx, &self.chain_buf, std.mem.asBytes(&chain_init));

        // sinks: all NaN → attention sink disabled.
        {
            const n = state_layers * d.n_head;
            const sk = try allocator.alloc(f32, n);
            defer allocator.free(sk);
            @memset(sk, std.math.nan(f32));
            buffer.upload(ctx, &self.sinks, std.mem.sliceAsBytes(sk));
        }

        // CUDA-graph decode replay. Capturable MoE (Effort-27 C2: qwen36-35b-a3b
        // decode +62%, output token-identical to non-graph) is DEFAULT-ON; opt out
        // with ZINC_CUDA_GRAPH=0/off/false/no. The dense path (n_experts==0) is now
        // DEFAULT-ON for SMALL dense models only (Effort-27 C3: qwen35-9b +6.7% on
        // this 4090); large dense (qwen36-27b) regresses ~3% so stays OPT-IN — see the
        // n_embd gate below. Effort-25 first proved the dense graph but left it opt-IN;
        // C3 productizes it for the size where it wins. The MoE path
        // is capturable ONLY when every layer takes
        // the batched async expert path (Effort-27 C1): it reads expert ids GPU-side
        // with NO host readback, so the whole MoE step is a static stream. Before C1's
        // q5k/q6k experts kernels, mixed-quant layers fell to a per-slot fallback that
        // synced + read ids back mid-block (illegal during capture) — why Effort-25 C4
        // found the catalog MoE non-capturable. Non-capturable MoE runs the async
        // per-step path (self.graph stays null).
        // Largest n_embd that still nets a win from the dense decode graph (see the
        // gate below). qwen35-9b (4096) wins; qwen36-27b (5120) regresses.
        const dense_graph_max_embd: u32 = 4096;
        const graphs_supported = shim.cuda_graph_supported() != 0;
        const graph_env = host_io.getenv("ZINC_CUDA_GRAPH");
        var graph_off = false;
        var graph_optin = false;
        if (graph_env) |e| {
            graph_off = std.mem.eql(u8, e, "0") or std.ascii.eqlIgnoreCase(e, "off") or
                std.ascii.eqlIgnoreCase(e, "false") or std.ascii.eqlIgnoreCase(e, "no");
            graph_optin = !graph_off;
        }
        // Both default-on gates below were measured on NVIDIA. On ROCm the same
        // capture is a measured REGRESSION: R9700, clocks normalized the way the
        // perf suite does, medians of three interleaved runs, token-identical —
        // qwen35-9b 91.1 tok/s captured vs 93.8 per-launch (-2.9%), qwen36-35b-a3b
        // 94.9 vs 99.1 (-4.4%). Models whose gate leaves the graph off measured
        // neutral, which is the control. HIP therefore keeps both gates opt-in
        // (ZINC_CUDA_GRAPH=1); CUDA keeps the defaults it was tuned with.
        const graph_default_on = !is_rocm;
        if (graphs_supported and !graph_off) {
            if (d.n_experts == 0) {
                // Dense decode graph (Effort-25 proof; Effort-27 C3 productized).
                // DEFAULT-ON only for SMALL dense models (n_embd <= 4096, e.g.
                // qwen35-9b: +6.7% on the 4090) where per-launch overhead dominates.
                // Large dense (qwen36-27b n_embd=5120) is OPT-IN: its big per-layer
                // matvecs swamp the launch-bubbles the graph removes, so the graph
                // re-instantiate cost makes it a ~3% REGRESSION (C3 measured 0.967
                // median, 4 rounds) — same size-gating Effort-25 C4 saw on MoE graphs.
                if ((graph_default_on and d.n_embd <= dense_graph_max_embd) or graph_optin) {
                    self.graph = shim.cuda_graph_create();
                    log.info("CUDA graph: dense decode enabled (n_embd={d}, opt out ZINC_CUDA_GRAPH=0)", .{d.n_embd});
                } else if (d.n_embd <= dense_graph_max_embd) {
                    log.info("CUDA graph: dense decode capturable but opt-in on this backend (set ZINC_CUDA_GRAPH=1)", .{});
                }
            } else if (self.moeGraphCapturable()) {
                if (graph_default_on or graph_optin) {
                    self.graph = shim.cuda_graph_create();
                    log.info("CUDA graph: capturable MoE decode default-on (opt out ZINC_CUDA_GRAPH=0)", .{});
                } else {
                    log.info("CUDA graph: capturable MoE decode but opt-in on this backend (set ZINC_CUDA_GRAPH=1)", .{});
                }
            } else {
                log.info("CUDA graph: MoE has a non-batched expert layer (per-slot fallback) — graph disabled", .{});
            }
        }
        // Effort 28: is the batched MoE decode step stream-capturable? Only when
        // EVERY MoE layer is on the GPU-side `batched_experts` path (all of
        // gate/up/down `expertsSupported`) — else a layer host-gathers its expert
        // ids (download + commitAndWait), illegal mid-capture. Dense models stay on
        // the `n_experts==0` gate. Scanned once here (model weights are loaded).
        if (d.n_experts > 0) {
            self.moe_graph_capturable = blk: {
                var L: u32 = 0;
                while (L < d.n_layers) : (L += 1) {
                    const wge = self.model.getLayer(L, "ffn_gate_exps.weight") orelse break :blk false;
                    const wue = self.model.getLayer(L, "ffn_up_exps.weight") orelse break :blk false;
                    const wde = self.model.getLayer(L, "ffn_down_exps.weight") orelse break :blk false;
                    if (!expertsSupported(wge.info.type_) or !expertsSupported(wue.info.type_) or !expertsSupported(wde.info.type_)) break :blk false;
                }
                break :blk true;
            };
        }
        // Effort 28: CUDA-graph replay for the BATCHED decode step. Per-B execs are
        // created lazily on first use in `decodeBatch`.
        // - MoE-capturable models (every routed layer reads expert ids GPU-side, no
        //   host readback) are DEFAULT-ON: validated WIN on a CLEAN 5090 window
        //   (qwen36-35b-a3b B=4, 3 boost-comparable rounds, graph ON +36..+46% agg,
        //   token-identical BATCH_GATE+SANITY) — the boost-starved MoE step recovers
        //   its per-step launch bubble via graph replay (mirrors e27's serial
        //   MoE-graph default-on). Opt OUT with ZINC_BATCH_GRAPH=0/off/false/no.
        // - Dense models stay OPT-IN (measured NEUTRAL-to-slightly-negative on a
        //   clean window — the dense batched step is already launch-collapsed): env
        //   must be set truthy.
        const bg_env = host_io.getenv("ZINC_BATCH_GRAPH");
        const bg_falsey = if (bg_env) |v| (std.mem.eql(u8, v, "0") or
            std.ascii.eqlIgnoreCase(v, "off") or std.ascii.eqlIgnoreCase(v, "false") or
            std.ascii.eqlIgnoreCase(v, "no")) else false;
        if (graphs_supported and self.moe_graph_capturable) {
            self.batch_graph_on = !bg_falsey; // default-on for MoE-capturable, opt-out
        } else if (graphs_supported and d.n_experts == 0) {
            self.batch_graph_on = (bg_env != null) and !bg_falsey; // dense opt-in
        }
        if (self.batch_graph_on) {
            log.info("ZINC_BATCH_GRAPH: batched decode will replay via per-B captured CUDA graphs (moe_capturable={})", .{self.moe_graph_capturable});
        }

        // Qwen MoE's resident Q8 shared weights are a proven prefill win. Let
        // each lazy allocation decide whether it fits instead of sampling free
        // VRAM once during init: after a sequence of large benchmark processes,
        // ROCm can report temporarily fragmented free space at that instant.
        const pre_dequant_default = is_rocm and d.n_experts > 0;
        buffer.weight_cache_refused = false;
        if (envFlag("ZINC_PRE_DEQUANT", pre_dequant_default) or envFlag("ZINC_PREFILL_F16", false)) {
            self.w_f16_cache = std.AutoHashMap(usize, buffer.CudaBuffer).init(allocator);
            self.w_f16_cache_cap = @as(usize, envU32("ZINC_PRE_DEQUANT_MB", 8 * 1024)) * 1024 * 1024;
            log.info("persistent fp16 prefill weight cache enabled (cap {d} MiB)", .{self.w_f16_cache_cap / (1024 * 1024)});
        }

        if (model.config.architecture == .qwen4) {
            self.q4 = try qwen4_cuda.State.init(allocator, &init_guard, model, src.ptr, max_ctx, kv_format == .q8);
            if (reads_pictures and d.n_embd == qwen4_pictures.width)
                self.pictures = .{ .allocator = allocator, .ctx = ctx, .path = model.vision_path, .block = @max(1, self.q4.?.layout.compress_ratio) };
            if (slots_share) {
                // Any row of a slot may move to system memory.
                try self.q4.?.stageFar(&init_guard, allocator, 0, slot_far_blocks, model.expert_pool != null);
                self.q4.?.farFrom(max_ctx);
            } else if (kv_device_tokens < max_ctx) try self.q4.?.stageFar(&init_guard, allocator, kv_device_tokens, qwen4_cuda.Qsa.max_far_slots, model.expert_pool != null);
            if (comptime is_rocm and !is_level_zero) if (model.expert_pool != null or kv_device_tokens < max_ctx) {
                const row = try kv_format.rowBytes(d.kv_dim);
                var n = 2 * std.mem.count(bool, self.layer_is_attn, &.{true});
                const kv_bufs = n;
                // Every token reads all index keys: they stay on the device.
                const keys_paged = model.expert_pool != null;
                if (keys_paged) if (self.q4.?.qsa) |*qsa| for (qsa.layers) |l| {
                    if (l != null) n += 2;
                };
                const bufs = try init_guard.alloc(paged_rows.Buf, n);
                n = 0;
                for (self.layer_is_attn, self.kv_k, self.kv_v) |attention, *k, *v| if (attention) {
                    bufs[n..][0..2].* = .{ .{ .buf = k, .row = row, .most = max_ctx, .spills = true }, .{ .buf = v, .row = row, .most = max_ctx, .spills = true } };
                    n += 2;
                };
                std.debug.assert(n == kv_bufs);
                if (keys_paged) if (self.q4.?.qsa) |*qsa| for (qsa.layers) |*layer_keys| if (layer_keys.*) |*l| {
                    bufs[n..][0..2].* = .{
                        .{ .buf = &l.raw, .row = qsa.dim * 2, .most = qsa.ring },
                        .{ .buf = &l.pooled, .row = qsa.dim * 2, .per = qsa.kpool, .most = qsa.max_blocks * qsa.kpool },
                    };
                    n += 2;
                };
                std.debug.assert(n == bufs.len);
                self.paged = .{ .bufs = bufs, .max = max_ctx, .device = if (slots_share) max_ctx else kv_device_tokens };
                if (keys_paged) {
                    self.paged.?.piece = paged_rows.pieceOf(row);
                    if (self.paged.?.piece > 0) self.paged.?.least = self.paged.?.piece;
                } else if (!slots_share) {
                    // The K/V's device part has its memory (paged_rows.createBuffer).
                    self.paged.?.least = kv_device_tokens;
                    self.paged.?.rows = kv_device_tokens;
                }
            };
            if (self.q4.?.ple) |*p| try zeroBuffer(allocator, ctx, &p.conv_state, p.conv_state_len);
            if (envFlag("ZINC_ROUTER_BF16", true)) try self.initRouter16();
            if (self.q4.?.qsa != null) {
                // Selected-key attention falls back to hipBLAS/cuBLAS (either cache).
                if (!cublasDefaultOn()) {
                    log.err("Qwen4 contexts past {d} tokens need hipBLAS/cuBLAS; pass -c {d} or less", .{ self.q4.?.qsa.?.firstSparse(), self.q4.?.qsa.?.firstSparse() });
                    return error.UnsupportedModel;
                }
                // Past the F32 cache's default limit the context is too long
                // for dense attention to stand in, whatever the KV format:
                // sparse attention's scratch must fit.
                if (is_rocm and max_ctx > kv_storage.f32_max_context)
                    self.q4.?.requireSparseAttention();
            }
            // Qwen4 decodes eagerly. A captured graph would freeze QSA's
            // position-dependent dispatches, and even without QSA its replay
            // measured slower on the R9700 (76-81 against 87 tok/s at -c 2048).
            if (self.graph) |g| {
                shim.cuda_graph_free(g);
                self.graph = null;
                log.info("CUDA graph: off for Qwen4", .{});
            }
            log.info("Qwen4: {d} hyper-connection streams, batched prefill in chunks of {d}", .{ self.q4.?.layout.hc, qwen4_prefill_chunk });
            // Prefill F16 GEMMs from rocm_shim.c's measured hipBLASLt table:
            // a deliberate change of summation order (not bit-identical to
            // hipblasGemmEx) for faster prompts; fixed per (M, K, N), so
            // deterministic. ZINC_HGEMM_TUNED=0 keeps hipblasGemmEx.
            if (comptime is_rocm) {
                if (envFlag("ZINC_HGEMM_TUNED", true)) {
                    var version: c_int = 0;
                    if (shim.rocm_hgemm_tuned(ctx, 1, &version) != 0)
                        log.info("Qwen4: prefill GEMMs use the tuned hipBLASLt table (hipBLASLt {d})", .{version})
                    else
                        log.info("Qwen4: no tuned GEMM table for this GPU and hipBLASLt {d}; prefill GEMMs use hipblasGemmEx", .{version});
                }
            }
            if (model.fitq != null) {
                self.fitq = try FitqScratch.init(&init_guard, &self);
                if (envFlag("ZINC_FITQ_CHECK", false)) self.fitq_check_left = @intCast(model.fitq.?.layers.len);
            }
            // Long-context decode attention splits each head's keys across blocks.
            if (attnSplitShape(d) and envFlag("ZINC_ATTN_SPLIT", true))
                self.attn_split = try init_guard.createBuffer(@as(usize, d.n_head) * attn_max_splits * (d.head_dim + 2) * f4);
        } else if ((self.long_q8 or is_rocm) and attnSplitShape(d) and envFlag("ZINC_ATTN_SPLIT", true)) {
            // A hybrid (never Qwen4) splits decode attention as Qwen4 does, on
            // ROCm in either cache: one workgroup per head would read every
            // key alone, 28 ms a token behind 8,671 of them on an RX 9070 XT
            // where the split takes 12 (Qwen 3.5 9B). On an Arc Pro B70 it is
            // 63.5 ms a token against 16.4 behind 17,193 keys.
            self.attn_split = try init_guard.createBuffer(@as(usize, d.n_head) * attn_max_splits * (d.head_dim + 2) * f4);
        }

        // Before the self-check below, whose memory the driver takes back late.
        // It holds nothing if it fails.
        if (self.weightsFillCard()) try self.reserveHostScratch();
        init_guard.commit();
        if (self.q4 != null) self.initHeadCopy();
        if (self.q4) |*state| state.startPrefault(allocator, model);
        self.checkFusedAttention();
        self.checkGroupedV2();
        if (self.q4) |*state| state.checkMixerLaunch(&self);
        return self;
    }

    /// Decide use_grouped_v2. The _v2 pair's weights take the nibbles as F16
    /// denormals; if this device, runtime or kernel build flushes them, the
    /// probe kernel sees its weights differ from zinc_q4k_deq16's and the
    /// original pair stays, with a log line. A probe that cannot run keeps
    /// the original pair too, never an error.
    fn checkGroupedV2(self: *ForwardCuda) void {
        self.use_grouped_v2 = false;
        if (self.d.n_experts == 0 or !groupedV2On() or self.d.n_embd % 512 != 0) return;
        const got = self.groupedV2Probe() catch |err| {
            log.warn("MoE verify: the original grouped Q4_K expert kernels (the _v2 probe could not run: {s})", .{@errorName(err)});
            return;
        };
        if (got[0] != 0 or got[1] == 0) {
            log.warn("MoE verify: the original grouped Q4_K expert kernels (the _v2 probe found {d} of {d} weights differ: F16 denormals flushed?)", .{ got[0], got[1] });
            return;
        }
        self.use_grouped_v2 = true;
        log.info("MoE verify: grouped Q4_K expert kernels _v2 (shared scales; the probe matched {d} weights bit for bit)", .{got[1]});
    }

    fn groupedV2Probe(self: *ForwardCuda) ![2]u32 {
        var out = try buffer.createBuffer(self.ctx, 8);
        defer buffer.freeBuffer(&out);
        var got = [2]u32{ 0, 0 };
        buffer.upload(self.ctx, &out, std.mem.sliceAsBytes(&got));
        var cmd = try command.beginCommand(self.ctx);
        cmd.dispatch(&self.pipes.dmmv_q4k_shared_scales_probe, .{ 1, 1, 1 }, .{ 64, 1, 1 }, &.{&out}, null, 0, 0);
        cmd.commitAndWait();
        try self.checkExecution();
        buffer.download(self.ctx, &out, std.mem.sliceAsBytes(&got));
        return got;
    }

    /// Decide f32_attn_fused and f32_attn_fused_pv, and log the prefill
    /// attention path. The fused kernels replay the start rules of the hipBLAS
    /// solutions that the GEMM path gets for these shapes, so this checks the
    /// two against each other at init. It runs f32BlasAttention itself twice,
    /// GEMM path then fused, on fixed pseudo-random queries and a cache in this
    /// model's KV format, and compares the outputs word for word. That covers
    /// the same hipBLAS calls on the same handle, the prepare kernels and, at
    /// a length the P.V fold does not take, the P.V GEMM.
    ///
    /// The fused pass folds P.V in wherever f32BlasAttention would, so each
    /// length checks the kernel that a prefill of that length runs. If a
    /// length that folded P.V differs, the check starts over without the fold
    /// (a runtime whose P.V GEMM moved its start rule, or whose compiler built
    /// the fold differently, can still keep the QK fusion); a length that
    /// differs without it keeps the GEMM for both.
    ///
    /// The check takes the chunk lengths the dispatch can see: the smallest
    /// fused one, 1,024 / G rounded up to 128, 1,024, 2,048, 3,072, 4,096 and
    /// the configured chunk (a placement that fits a smaller chunk to memory
    /// lands between them), each over at least two key tiles. Each context
    /// ends 100 keys short of a tile, as most prompts do, so the last tile
    /// also has keys past the context.
    ///
    /// It also takes the smallest fused length plus one and min(chunk, 4,096)
    /// minus one: odd lengths, as a prompt's last chunk usually has. The
    /// lengths above are mostly multiples of 128, and what this check guards
    /// can depend on the row count: hipBLAS picks its solution by shape (other
    /// solutions below 1,024 rows per KV head), and a build of a fused kernel
    /// can go wrong at some row counts only (a fully unrolled P.V fold that an
    /// older compiler spilled matched only at row counts that were multiples
    /// of 16). These two add row counts that are not multiples of 16
    /// at both ends of the range (4,095 * G is not one for any G below 16).
    ///
    /// The handle's workspace does not vary with free VRAM. rocm_shim.c
    /// creates it with hipblasCreate and never sets a workspace. These F16
    /// GEMMs (K = 256) take a solution without split-K: hipBLASLt logged the
    /// same solution index for this GEMM with 30 GiB free and with 48 MiB free
    /// (ROCm 10.2, R9700). So the solution checked here is the one a later
    /// prefill gets.
    ///
    /// Any allocation failure or mismatch keeps the GEMM path, with a log line
    /// and never an error. Everything allocated here is freed before it
    /// returns, so the lazy scratch allocation is unchanged. It holds the
    /// attention scratch for the longest length, that length's F32 queries and
    /// output, and a key/value cache of a few tiles: less than the first
    /// prefill of that length, which holds the same scratch with its batch
    /// buffers (queries and attention output among them, see ensureBatch). The
    /// success log line gives the size.
    fn checkFusedAttention(self: *ForwardCuda) void {
        if (comptime !is_rocm or is_level_zero) return;
        const d = self.d;
        // prefillLayersBatched's two non-Qwen4 branches into f32BlasAttention,
        // for a Q8 and an F32 cache, both on by default. (It sets use_cublas
        // from cublasDefaultOn at each prefill.)
        const blas = cublasDefaultOn() and envFlag("ZINC_F32_ATTN_BLAS", true);
        if (self.q4 != null or !blas or d.head_dim != 256 or d.n_kv_head == 0 or d.n_head % d.n_kv_head != 0) return;
        if (!envFlag("ZINC_F32_ATTN_FUSED", true)) {
            log.info("prefill attention: GEMM + softmax per key tile (ZINC_F32_ATTN_FUSED=0)", .{});
            return;
        }
        const had_scratch = self.f32_attention != null;
        defer if (!had_scratch) {
            if (self.f32_attention) |*scratch| scratch.deinit();
            self.f32_attention = null;
        };
        const fold_pv = envFlag("ZINC_F32_ATTN_FUSED_PV", true);
        const matched = self.fusedAttentionMatches(fold_pv) catch |err| {
            self.f32_attn_fused = false;
            self.f32_attn_fused_pv = false;
            log.warn("prefill attention: GEMM + softmax per key tile (the fused kernel's self-check could not run: {s})", .{@errorName(err)});
            return;
        };
        self.f32_attn_fused = matched.qk;
        self.f32_attn_fused_pv = matched.pv;
    }

    const FusedAttentionCheck = struct { qk: bool, pv: bool };

    fn fusedAttentionMatches(self: *ForwardCuda, fold_pv: bool) !FusedAttentionCheck {
        const t0 = host_io.milliTimestamp();
        const d = self.d;
        const G = d.n_head / d.n_kv_head;
        const chunk = if (self.host_chunk != 0) self.host_chunk else @max(1, envU32("ZINC_PREFILL_CHUNK", native_memory_estimate.hybrid_prefill_chunk));
        const t_min = @max(envU32("ZINC_F32_ATTN_BLAS_MIN_T", 64), ceilDiv(1024, G));
        if (chunk < t_min) {
            log.info("prefill attention: GEMM + softmax per key tile (the prefill chunk, {d} rows, is below the fused kernel's {d})", .{ chunk, t_min });
            return .{ .qk = false, .pv = false };
        }
        // Longest first: the scratch is allocated once.
        var lengths_buf: [9]u32 = undefined;
        var n_lengths: usize = 0;
        for ([_]u32{ chunk, 4096, @min(chunk, 4096) - 1, 3072, 2048, 1024, ceilDiv(ceilDiv(1024, G), 128) * 128, t_min +| 1, t_min }) |t| {
            if (t < t_min or t > chunk or std.mem.indexOfScalar(u32, lengths_buf[0..n_lengths], t) != null) continue;
            lengths_buf[n_lengths] = t;
            n_lengths += 1;
        }
        const lengths = lengths_buf[0..n_lengths];
        std.mem.sort(u32, lengths, {}, std.sort.desc(u32));
        const t_max = lengths[0];
        // Each length ends a context of at least two 1,024-key tiles whose last
        // is 100 keys short: still 1,024 keys a tile (f32BlasAttention's equal
        // split rounds 1,024 * n - 100 tokens over n tiles up to 1,024).
        const positions: usize = (ceilDiv(t_max, 1024) + 1) * 1024;
        const out_words = @as(usize, t_max) * d.n_head * d.head_dim;
        const kv_bytes = try self.kv_format.bytes(positions, d.kv_dim);

        var q_src = try buffer.createBuffer(self.ctx, out_words * 4);
        defer buffer.freeBuffer(&q_src);
        var k_src = try buffer.createBuffer(self.ctx, kv_bytes);
        defer buffer.freeBuffer(&k_src);
        var v_src = try buffer.createBuffer(self.ctx, kv_bytes);
        defer buffer.freeBuffer(&v_src);
        var out = try buffer.createBuffer(self.ctx, out_words * 4);
        defer buffer.freeBuffer(&out);

        // Fixed pseudo-random inputs: queries in [-2, 2), keys and values in
        // the cache's own format (Q8: scale 1/64, values -127..127).
        var prng = std.Random.DefaultPrng.init(0x5eed_f00d);
        const rnd = prng.random();
        {
            const host = try self.allocator.alloc(f32, out_words);
            defer self.allocator.free(host);
            for (host) |*x| x.* = rnd.float(f32) * 4.0 - 2.0;
            buffer.upload(self.ctx, &q_src, std.mem.sliceAsBytes(host));
            const kv_host = try self.allocator.alloc(u8, kv_bytes);
            defer self.allocator.free(kv_host);
            for ([_]*CudaBuffer{ &k_src, &v_src }) |dst| {
                switch (self.kv_format) {
                    .f32 => for (std.mem.bytesAsSlice(f32, kv_host)) |*x| {
                        x.* = rnd.float(f32) * 4.0 - 2.0;
                    },
                    .q8 => {
                        var i: usize = 0;
                        while (i < kv_host.len) : (i += 36) {
                            std.mem.writeInt(u32, kv_host[i..][0..4], @bitCast(@as(f32, 1.0 / 64.0)), .little);
                            for (kv_host[i + 4 .. i + 36]) |*b| b.* = @bitCast(@as(i8, @intCast(rnd.intRangeAtMost(i32, -127, 127))));
                        }
                    },
                }
                buffer.upload(self.ctx, dst, kv_host);
            }
        }
        const got_gemm = try self.allocator.alloc(u32, out_words);
        defer self.allocator.free(got_gemm);
        const got_fused = try self.allocator.alloc(u32, out_words);
        defer self.allocator.free(got_fused);
        defer {
            self.f32_attn_fused = false;
            self.f32_attn_fused_pv = false;
        }
        var pv = fold_pv;
        var pv_note: []const u8 = if (fold_pv) "" else "; P.V GEMM: ZINC_F32_ATTN_FUSED_PV=0";
        check: while (true) {
            for (lengths) |T| {
                const total = (ceilDiv(T, 1024) + 1) * 1024 - 100;
                const attn = AttnBatchPush{ .head_dim = d.head_dim, .n_heads = d.n_head, .n_kv_heads = d.n_kv_head, .T = T, .attn_scale_bits = 0, .sink_offset = 0, .base_position = total - T };
                const words = @as(usize, T) * d.n_head * d.head_dim;
                var folded = false;
                for ([_]bool{ false, true }) |fused| {
                    self.f32_attn_fused = fused;
                    self.f32_attn_fused_pv = fused and pv;
                    const tiles = self.f32_attn_fused_tiles;
                    const pv_tiles = self.f32_attn_fused_pv_tiles;
                    var cmd = try command.beginCommand(self.ctx);
                    if (!self.f32BlasAttention(&cmd, &q_src, &k_src, &v_src, &out, attn, false)) {
                        cmd.commitAndWait();
                        return error.OutOfDeviceMemory;
                    }
                    cmd.commitAndWait();
                    try self.checkExecution();
                    if (fused and self.f32_attn_fused_tiles == tiles) return error.FusedPathNotTaken;
                    if (fused) folded = self.f32_attn_fused_pv_tiles != pv_tiles;
                    buffer.download(self.ctx, &out, std.mem.sliceAsBytes((if (fused) got_fused else got_gemm)[0..words]));
                }
                var differ: usize = 0;
                for (got_gemm[0..words], got_fused[0..words]) |a, b| differ += @intFromBool(a != b);
                if (differ != 0 and folded) {
                    log.warn("prefill attention: the P.V fold differs from the GEMM path at {d} rows ({d} of {d} output words); checking QK + softmax alone", .{ T, differ, words });
                    pv = false;
                    pv_note = "; P.V GEMM: the fold differed";
                    continue :check;
                }
                if (differ != 0) {
                    log.warn("prefill attention: GEMM + softmax per key tile (the fused kernel differs from the GEMM path at {d} rows: {d} of {d} output words, so this hipBLAS starts its tiles elsewhere)", .{ T, differ, words });
                    return .{ .qk = false, .pv = false };
                }
            }
            break;
        }
        const s = &self.f32_attention.?;
        const held = q_src.size + out.size + k_src.size + v_src.size + s.q.size + s.k.size + s.v.size + s.scores.size + s.probabilities.size + s.acc.size + s.state.size;
        if (pv) {
            log.info("prefill attention: fused QK + softmax + P.V for 1,024-key tiles of {d}+ rows (matched the GEMM path word for word at {any} rows; the check held {d} MiB and took {d} ms)", .{ t_min, lengths, held >> 20, host_io.milliTimestamp() - t0 });
        } else {
            log.info("prefill attention: fused QK + softmax for 1,024-key tiles of {d}+ rows (matched the GEMM path word for word at {any} rows{s}; the check held {d} MiB and took {d} ms)", .{ t_min, lengths, pv_note, held >> 20, host_io.milliTimestamp() - t0 });
        }
        return .{ .qk = true, .pv = pv };
    }

    pub fn deinit(self: *ForwardCuda) void {
        // The `inline for` over Pipelines' fields below compares each field
        // name against several others at compile time, so the branch count
        // grows with the field count. A fixed quota broke the ROCm build when
        // two PRs each added pipelines; scale it with the struct instead.
        @setEvalBranchQuota(64 * @typeInfo(Pipelines).@"struct".field_names.len);
        const a = self.allocator;
        // A consumer that waited ~a second for its producer gave up and went on
        // (zinc_chain_wait): a pairing bug, so say so.
        if (self.chain_buf.handle != null and (self.use_early_ssm_out or self.use_hc_down_up or self.use_hc_norm_down_up_tok or self.use_router_gu or
            self.use_slot_ssm_nt or self.use_slot_early_hc or self.use_slot_early_router or self.use_verify_early_hc or self.use_plain_early_hc or self.use_plain_early_ffn_hc or self.use_early_indexer or self.use_rows_kernels or self.lmq2 != null))
        {
            var words: [4]u32 = @splat(0);
            buffer.download(self.ctx, &self.chain_buf, std.mem.asBytes(&words));
            if (words[2] != 0 or words[3] != 0) log.warn("a kernel stopped waiting for its producer; ZINC_HC_DOWN_UP=0 ZINC_HC_NORM_DOWN_UP_TOK=0 ZINC_ROUTER_GU=0 ZINC_EARLY_SSM_OUT=0 " ++
                "ZINC_SLOT_EARLY_SSM=0 ZINC_SLOT_EARLY_SSM_OUT=0 ZINC_SLOT_EARLY_HC=0 ZINC_SLOT_EARLY_ROUTER=0 ZINC_VERIFY_EARLY_HC=0 ZINC_VERIFY_EARLY_SSM=0 ZINC_PLAIN_EARLY_HC=0 ZINC_PLAIN_EARLY_FFN_HC=0 ZINC_QSA_EARLY=0 ZINC_QWEN4_ROWS=0 ZINC_LM_Q2=0 turn the waits off", .{});
        }
        if (self.q4) |*state| if (state.mixerGaveUp(self.ctx)) log.warn("a prompt mixer stopped waiting for its down projection; ZINC_HC_MIXER=0 turns that launch off", .{});
        // Before the ordinary state is released: it may hold views of slot buffers.
        self.releaseQ4Slots();
        self.freeBatch();
        if (self.q8_attention) |*scratch| scratch.deinit();
        if (self.f32_attention) |*scratch| scratch.deinit();
        self.freePrompts();
        if (self.prompt_cache) |*cache| cache.deinit(a);
        if (self.dflash) |*df| df.deinit();
        if (self.pictures) |*p| p.deinit();
        if (self.mtp) |*state| state.deinit(a);
        if (self.q4) |*state| state.deinit(a);
        if (self.fitq) |*scratch| scratch.deinit();
        if (self.expert_slots) |*slots| {
            slots.deinit();
            self.model.setExpertSlots(0) catch {};
        }
        if (self.paged) |*p| a.free(p.bufs);
        if (self.lmq4) |*lq| lq.deinit();
        if (self.lmq2) |*lq| lq.deinit();
        if (self.lmq4_sample) |*ls| ls.deinit(a);
        if (self.graph) |g| shim.cuda_graph_free(g);
        buffer.freeBuffer(&self.attn_split);
        buffer.freeBuffer(&self.attn_split_rows);
        for (&self.batch_graph) |*bg| if (bg.*) |g| shim.cuda_graph_free(g);
        inline for (.{ &self.hidden, &self.norm_buf, &self.qfull_buf, &self.q_buf, &self.k_buf, &self.v_buf, &self.gate_buf, &self.attn_out_buf, &self.ffn_norm_buf, &self.up_buf, &self.swiglu_buf, &self.router_buf, &self.down_buf, &self.logits_buf, &self.argmax_buf, &self.argmax_partial_buf, &self.tok_in_buf, &self.router_logits_buf, &self.router_out_buf, &self.gate_scalar_buf, &self.router_done_buf, &self.moe_group_buf, &self.chain_buf, &self.moe_verify_act, &self.inv_freq, &self.sinks }) |b| {
            buffer.freeBuffer(b);
        }
        for (self.router16) |*b| buffer.freeBuffer(b);
        if (self.router16.len != 0) a.free(self.router16);
        for (self.kv_k) |*b| buffer.freeBuffer(b);
        for (self.kv_v) |*b| buffer.freeBuffer(b);
        for (self.ssm_conv_state) |*b| buffer.freeBuffer(b);
        for (self.ssm_state) |*b| buffer.freeBuffer(b);
        buffer.freeBuffer(&self.layer_memory);
        if (self.decode_batch) |*db| db.free();
        if (self.serve_wcache) |*cache| {
            var it = cache.valueIterator();
            while (it.next()) |buf| buffer.freeBuffer(buf);
            cache.deinit();
        }
        if (self.w_f16_cache) |*cache| {
            var it = cache.valueIterator();
            while (it.next()) |buf| buffer.freeBuffer(buf);
            cache.deinit();
            // Its memory is free again: the next model's allocations are not late.
            buffer.weight_cache_refused = false;
        }
        self.freeSlotState();
        a.free(self.kv_k);
        a.free(self.kv_v);
        a.free(self.ssm_conv_state);
        a.free(self.ssm_state);
        a.free(self.conv_off);
        a.free(self.layer_is_attn);
        buffer.freeHost(self.host_embed);
        if (self.host_rows.len != 0) buffer.freeHost(self.host_rows);
        if (self.host_tok_rows.len != 0) buffer.freeHost(self.host_tok_rows);
        if (self.q4_tok_host.len != 0) buffer.freeHost(self.q4_tok_host);
        buffer.freeBuffer(&self.embed_tok_buf);
        buffer.freeHost(self.host_tok);
        if (self.host_preds.len != 0) buffer.freeHost(self.host_preds);
        buffer.freeHost(self.host_tok_in);
        a.free(self.host_router_ids);
        inline for (@typeInfo(Pipelines).@"struct".field_names) |f| {
            if (comptime std.mem.eql(u8, f, "dmmv")) {
                for (&self.pipes.dmmv) |*p| pipeline.freePipeline(p);
            } else if (comptime std.mem.eql(u8, f, "dmmv_fast")) {
                for (&self.pipes.dmmv_fast) |*p| pipeline.freePipeline(p);
            } else if (comptime std.mem.eql(u8, f, "gemm")) {
                for (&self.pipes.gemm) |*p| pipeline.freePipeline(p);
            } else if (comptime std.mem.eql(u8, f, "dmmv_q4k_btok")) {
                for (&self.pipes.dmmv_q4k_btok) |*p| pipeline.freePipeline(p);
            } else if (comptime std.mem.eql(u8, f, "dmmv_q6k_btok")) {
                for (&self.pipes.dmmv_q6k_btok) |*p| pipeline.freePipeline(p);
            } else if (comptime std.mem.eql(u8, f, "dmmv_q5k_btok")) {
                for (&self.pipes.dmmv_q5k_btok) |*p| pipeline.freePipeline(p);
            } else if (comptime std.mem.eql(u8, f, "dmmv_q8_0_btok")) {
                for (&self.pipes.dmmv_q8_0_btok) |*p| pipeline.freePipeline(p);
            } else if (comptime @typeInfo(@TypeOf(@field(self.pipes, f))) == .array) {
                for (&@field(self.pipes, f)) |*p| pipeline.freePipeline(p);
            } else {
                pipeline.freePipeline(&@field(self.pipes, f));
            }
        }
        self.* = undefined;
    }

    // ---- Effort 28 inc 4: per-sequence slot state (batched decode plumbing) ----

    /// A single slot shares the already allocated target KV/SSM cache when its
    /// capacity fits (including Q8 KV). Multiple slots need independent regions.
    pub fn canReuseSingleSlotState(n_slots: u32, slot_ctx: u32, max_ctx: u32) bool {
        return n_slots == 1 and slot_ctx > 0 and slot_ctx <= max_ctx;
    }

    /// Allocate per-sequence slot state for `n_slots` concurrent sequences, each
    /// with up to `slot_ctx` positions. Attn layers get slot KV; ssm layers get
    /// per-slot conv + recurrent state (zero-initialised). A single slot aliases
    /// the existing state instead of allocating a second full KV cache.
    pub fn allocSlotState(self: *ForwardCuda, n_slots: u32, slot_ctx: u32) !void {
        if (n_slots == 0 or slot_ctx == 0) return error.InvalidSlotCapacity;
        try self.settleSsmRollback();
        if (self.q4 != null) {
            if (slot_ctx > self.max_ctx) return error.UnsupportedKvSlotCount;
            if (self.q4_slots) |s| {
                // An earlier engine's slots: reuse them when they fit.
                if (n_slots > s.n or slot_ctx > s.ctx) {
                    log.err("Qwen4 already holds {d} request slots of {d} tokens; restart to serve {d} of {d}", .{ s.n, s.ctx, n_slots, slot_ctx });
                    return error.UnsupportedKvSlotCount;
                }
                try self.useQ4Slot(0);
                self.n_slots = n_slots;
                self.slot_ctx = slot_ctx;
                return;
            }
            // One slot is the ordinary decode state; see `decodeBatch`.
            if (n_slots == 1) {
                self.n_slots = 1;
                self.slot_ctx = slot_ctx;
                return self.keepPrompts();
            }
            return self.allocQ4Slots(n_slots, slot_ctx);
        }
        if (self.kv_format == .q8 and n_slots != 1) {
            log.err("q8 KV currently supports --parallel 1 only", .{});
            return error.UnsupportedKvSlotCount;
        }
        if (self.prompt_cache) |*cache| cache.valid = false;
        self.freeSlotState();
        errdefer self.freeSlotState();
        const ctx = self.ctx;
        const f4 = @sizeOf(f32);
        const d = self.d;
        // Publish each host array immediately and initialize every handle, so
        // any subsequent allocation failure can safely release the partial set.
        inline for (.{ &self.kv_k_slots, &self.kv_v_slots, &self.ssm_conv_slots, &self.ssm_state_slots }) |field| {
            field.* = try self.allocator.alloc(CudaBuffer, d.n_layers);
            @memset(field.*.?, std.mem.zeroes(CudaBuffer));
        }
        const kk = self.kv_k_slots.?;
        const vv = self.kv_v_slots.?;
        const cc = self.ssm_conv_slots.?;
        const ss = self.ssm_state_slots.?;
        const reuse_single = canReuseSingleSlotState(n_slots, slot_ctx, self.max_ctx);
        for (0..d.n_layers) |li| {
            const L: u32 = @intCast(li);
            if (self.layer_is_attn[L]) {
                const kv_bytes = try self.kv_format.bytes(@as(usize, n_slots) * slot_ctx, d.kv_dim);
                kk[li] = if (reuse_single) try buffer.aliasBuffer(&self.kv_k[li], 0, kv_bytes) else try buffer.createBuffer(ctx, kv_bytes);
                vv[li] = if (reuse_single) try buffer.aliasBuffer(&self.kv_v[li], 0, kv_bytes) else try buffer.createBuffer(ctx, kv_bytes);
                cc[li] = try buffer.createBuffer(ctx, f4);
                ss[li] = try buffer.createBuffer(ctx, f4);
            } else {
                kk[li] = try buffer.createBuffer(ctx, f4);
                vv[li] = try buffer.createBuffer(ctx, f4);
                const conv_bytes = @as(usize, n_slots) * d.conv_state_len * f4;
                const state_bytes = @as(usize, n_slots) * d.ssm_state_len * f4;
                cc[li] = if (reuse_single) try buffer.aliasBuffer(&self.ssm_conv_state[li], 0, conv_bytes) else try buffer.createBuffer(ctx, conv_bytes);
                ss[li] = if (reuse_single) try buffer.aliasBuffer(&self.ssm_state[li], 0, state_bytes) else try buffer.createBuffer(ctx, state_bytes);
                try zeroBuffer(self.allocator, ctx, &cc[li], n_slots * d.conv_state_len);
                try zeroBuffer(self.allocator, ctx, &ss[li], n_slots * d.ssm_state_len);
            }
        }
        self.n_slots = n_slots;
        self.slot_ctx = slot_ctx;
        // Persistent per-step decode scratch (see field comment): sized to the
        // max batch (n_slots) so every decodeBatch step just re-uploads into it.
        self.pos_scratch = try buffer.createBuffer(ctx, @as(usize, n_slots) * @sizeOf(u32));
        self.slots_scratch = try buffer.createBuffer(ctx, @as(usize, n_slots) * @sizeOf(u32));
        // Suspect-#2 port: persistent tail/embed scratch (see field comment).
        self.argmax_scratch = try buffer.createBuffer(ctx, @as(usize, n_slots) * @sizeOf(u32));
        self.tok_scratch = try buffer.createBuffer(ctx, @as(usize, n_slots) * @sizeOf(u32));
        self.embed_host = try self.allocator.alloc(f32, @as(usize, n_slots) * d.n_embd);
        if (reuse_single and self.promptCacheOn()) {
            // Now rather than at the first prompt, so that the F16 weight cache
            // leaves room for it.
            _ = self.ensurePromptCache() catch |err| log.warn("prompt checkpoint unavailable ({s})", .{@errorName(err)});
            try self.keepPrompts();
        }
    }

    pub fn freeSlotState(self: *ForwardCuda) void {
        // Qwen4's slot state stays until deinit, since the ordinary buffers it
        // replaced are gone; the next allocSlotState reuses it.
        inline for (.{ &self.kv_k_slots, &self.kv_v_slots, &self.ssm_conv_slots, &self.ssm_state_slots }) |field| {
            if (field.*) |bufs| {
                for (bufs) |*b| buffer.freeBuffer(b);
                self.allocator.free(bufs);
                field.* = null;
            }
        }
        inline for (.{ &self.pos_scratch, &self.slots_scratch, &self.argmax_scratch, &self.tok_scratch }) |field| {
            if (field.*) |*b| {
                buffer.freeBuffer(b);
                field.* = null;
            }
        }
        if (self.embed_host) |h| {
            self.allocator.free(h);
            self.embed_host = null;
        }
        self.n_slots = 0;
        self.slot_ctx = 0;
        self.slot_decode_q8_allowed = true;
    }

    /// Byte offset of slot `slot`'s K/V for position `pos` in attn layer `L`'s slot
    /// KV row offset using the active storage format, including Q8 scales.
    pub fn slotKvOffsetBytes(self: *const ForwardCuda, slot: u32, pos: u32) usize {
        return self.kv_format.bytes(@as(usize, slot) * self.slot_ctx + pos, self.d.kv_dim) catch unreachable;
    }
    /// Byte offset of slot `slot`'s conv ring (ssm layer): slot*conv_state_len*f4.
    pub fn slotConvOffsetBytes(self: *const ForwardCuda, slot: u32) usize {
        return @as(usize, slot) * self.d.conv_state_len * @sizeOf(f32);
    }
    /// Byte offset of slot `slot`'s recurrent state (ssm layer): slot*ssm_state_len*f4.
    pub fn slotStateOffsetBytes(self: *const ForwardCuda, slot: u32) usize {
        return @as(usize, slot) * self.d.ssm_state_len * @sizeOf(f32);
    }

    /// Whether `q4DecodeRows` can reproduce this model's solo decode: it runs
    /// each row's SSM step with decode's fused kernel, which needs ROCm and
    /// the layout ssmDecodeFusedOk checks, and scores with the head's copy.
    fn q4RowsSupported(self: *ForwardCuda) bool {
        if (!self.hasHeadCopy()) return false;
        for (0..self.d.n_layers) |li| {
            if (self.layer_is_attn[li]) continue;
            if (!self.ssmDecodeFusedOk(self.layer(@intCast(li), "ssm_out.weight").info.type_)) return false;
        }
        return true;
    }

    fn q4DecodeRows(self: *ForwardCuda, tokens: []const u32, positions: []const u32, slots: []const u32, out: []u32) !void {
        try self.q4PassBegin(.{ .host = tokens }, positions, slots);
        try self.q4PassContinue(tokens);
        try self.q4PassFinish(out);
        if (logitsHashOn()) try self.logPassHashes(positions, slots, out);
    }

    /// logLogitsHash for every row of the slot pass that has just finished.
    fn logPassHashes(self: *ForwardCuda, positions: []const u32, slots: []const u32, tokens: []const u32) !void {
        const d = self.d;
        const s = self.q4_slots.?;
        const b = &self.batch.?;
        for (positions, slots, tokens, 0..) |pos, slot, token, r| {
            var x = try buffer.aliasBuffer(&b.norm, r * d.n_embd * @sizeOf(f32), d.n_embd * @sizeOf(f32));
            defer buffer.freeBuffer(&x);
            var scores = try buffer.aliasBuffer(&s.logits, r * d.vocab * @sizeOf(f32), d.vocab * @sizeOf(f32));
            defer buffer.freeBuffer(&scores);
            self.logLogitsHash(&x, &scores, pos, slot, @intCast(positions.len), token);
        }
    }

    /// Whether the serving worker may overlap Qwen4 slot passes of `B` rows
    /// (use_slot_pipeline): record a pass before it publishes the previous
    /// pass's tokens, and the next pass's first layers before it waits for
    /// them, gathering their embeddings from the previous pass's device
    /// tokens. Each pass records the launches a pass run to its end records,
    /// so every row's arithmetic is unchanged. It needs the lightweight
    /// command path (no completion event to drain per command) and the
    /// device embedding gather, and is off while ZINC_LOGITS_HASH reads a
    /// finished pass's scratch.
    pub fn slotPipelineOk(self: *ForwardCuda, B: u32) bool {
        const s = self.q4_slots orelse return false;
        if (!self.use_slot_pipeline or !s.batched or self.q4 == null) return false;
        if (B < 2 or B > @min(s.n, q4_max_slots) or self.capturing) return false;
        if (!self.lightweight_rocm_commands or logitsHashOn()) return false;
        return self.embedRowsGather() != null;
    }

    /// Begin one Qwen4 slot pass over rows (positions[i], slots[i]): record
    /// it up to the first layer that reads the tokens on the host. With
    /// `.previous` the embeddings gather the tokens the pass already
    /// recorded writes on the device (slotPassFinish has not run for it
    /// yet), which must cover the same slots in the same order. Then
    /// slotPassFinish for that earlier pass, slotPassContinue for this one
    /// with the same tokens on the host, and slotPassFinish.
    pub fn slotPassBegin(self: *ForwardCuda, src: SlotPassTokens, positions: []const u32, slots: []const u32) !void {
        const s = self.q4_slots orelse return error.SlotStateNotAllocated;
        if (self.q4 == null or !s.batched) return error.SlotStateNotAllocated;
        if (positions.len != slots.len or positions.len < 2 or positions.len > q4_max_slots) return error.InvalidSlotCapacity;
        for (slots, 0..) |slot, i| {
            if (slot >= s.n) return error.SlotStateNotAllocated;
            for (slots[0..i]) |prev| if (prev == slot) return error.InvalidSlotCapacity;
        }
        switch (src) {
            .host => |tokens| if (tokens.len != positions.len) return error.InvalidSlotCapacity,
            .previous => {},
        }
        try self.settleSsmRollback();
        // As decodeBatch: a row at a position its slot's checkpoint holds
        // overwrites that prefix.
        for (positions, slots) |pos, slot| if (s.prompt_caches[slot]) |*cache| {
            if (pos < cache.tokens.len) cache.valid = false;
        };
        try self.q4PassBegin(src, positions, slots);
    }

    /// Record the rest of the pass slotPassBegin began, now that its tokens
    /// are on the host: from PLE's layer to the head, then copy the
    /// pass's tokens out. Every pass before it must be finished.
    pub fn slotPassContinue(self: *ForwardCuda, tokens: []const u32) !void {
        return self.q4PassContinue(tokens);
    }

    /// Wait for the recorded pass's tokens and copy them to `out`.
    pub fn slotPassFinish(self: *ForwardCuda, out: []u32) !void {
        return self.q4PassFinish(out);
    }

    /// Most requests in a pass that holds drafts too. A pass has at most eight
    /// rows, the most that rowsKernels' kernels take: with a draft each, four
    /// requests fill it, and of five or six the first ones draft in the rows
    /// that are left. One draft beside seven requests would not pay for itself.
    /// ZINC_SLOT_MTP_REQUESTS=N lowers it; 1 leaves drafting to a request that
    /// decodes alone.
    pub const slot_draft_requests = 6;
    /// Most drafts of the MTP head in such a pass, one for each request.
    const slot_drafts = qwen4_cuda.rows_max / 2;

    /// One request of slotDraftCycle.
    pub const SlotDraftRequest = struct {
        slot: u32,
        prompt_len: u32,
        /// Its reply so far. No pass has decoded the last token yet.
        output: []const u32,
        /// Most drafts it has a use for, beside its next token; 0 where it
        /// wants none.
        drafts: u32,

        fn position(self: *const SlotDraftRequest) u32 {
            return self.prompt_len + @as(u32, @intCast(self.output.len)) - 1;
        }
    };

    /// What slotDraftCycle decoded for a request: its next token, and those
    /// after it as far as the drafts were right.
    pub const SlotDraftTokens = struct {
        tokens: [slot_rings.slot_tokens_max]u32 = @splat(0),
        n: u32 = 1,
        drafted: u32 = 0,
    };

    /// Whether slotDraftCycle can draft for one of `requests`, or more.
    pub fn slotDraftOk(self: *ForwardCuda, requests: []const SlotDraftRequest) bool {
        const s = self.q4_slots orelse return false;
        if (requests.len < 2 or requests.len > @min(slot_draft_requests, envU32("ZINC_SLOT_MTP_REQUESTS", slot_draft_requests))) return false;
        if (s.rings == null or s.drafts == null or self.mtp == null or self.embedRowsGather() == null) return false;
        for (requests) |*r| if (self.slotDrafts(r) > 0) return true;
        return false;
    }

    /// Whether `slot` can draft for its token at `pos`. The block drafter can
    /// wherever it stands; the MTP head must have seen the tokens before it.
    fn slotReaches(self: *const ForwardCuda, slot: u32, pos: u32) bool {
        const d = &self.q4_slots.?.drafts.?.slot[slot];
        return if (self.dflash != null) d.ready else d.reaches(pos);
    }

    /// Most drafts that a pass can verify for this request.
    fn slotDrafts(self: *const ForwardCuda, r: *const SlotDraftRequest) u32 {
        const s = self.q4_slots.?;
        const st = &self.q4.?;
        const pos = r.position();
        if (!self.slotReaches(r.slot, pos)) return 0;
        const most: u32 = if (self.dflash != null) @min(qwen4_dflash.max_drafts, slot_rings.slot_tokens_max - 1) else 1;
        var n = @min(r.drafts, most, s.ctx - 1 - pos);
        // QSA's first selecting row reads keys that the last dense row would
        // store after it in the same pass.
        while (n > 0 and st.qsaSelects(pos) != st.qsaSelects(pos + n)) n -= 1;
        return n;
    }

    /// Decode the next token of each of `requests` in one pass, and the tokens
    /// after it as far as its drafts prove right: a request's rows in the pass
    /// are its last token and its drafts. Where the pass has too few rows, the
    /// first of `requests` that can draft do. A request's tokens are the ones it
    /// gets alone. A wrong draft costs its slot nothing: the recurrent state is
    /// in the rings (Q4SlotRings), where the next pass passes it over. `eos_id`:
    /// nothing is drafted after it.
    pub fn slotDraftCycle(self: *ForwardCuda, requests: []const SlotDraftRequest, eos_id: u32, out: []SlotDraftTokens) !void {
        const s = self.q4_slots orelse return error.SlotStateNotAllocated;
        std.debug.assert(requests.len <= slot_draft_requests and out.len == requests.len);
        if (self.q4_open != null or self.q4_inflight != null) return error.SlotPassRunning;
        errdefer self.slotPassAbort();
        self.directLaunches(true);
        // A drafting cycle of one request may have left its state elsewhere.
        try self.homeQ4Slot(.keep);
        // As slotPassBegin: these rows may overwrite a checkpoint's.
        for (requests) |*r| if (s.prompt_caches[r.slot]) |*cache| {
            if (r.position() < cache.tokens.len) cache.valid = false;
        };
        if (self.dflash != null) return self.slotBlockCycle(requests, eos_id, out);

        var timer = try host_io.Timer.start();
        var pass: SlotDraftPass = .{};
        var free = qwen4_cuda.rows_max - @as(u32, @intCast(requests.len));
        for (requests, out) |*r, *o| {
            o.* = .{ .drafted = @min(free, self.slotDrafts(r)) };
            free -= o.drafted;
            pass.add(r, (&[1]u32{0})[0..o.drafted]); // q4SlotDraftTokens fills it in
        }
        try self.q4SlotDraftTokens(requests, out, pass.first[0..requests.len], &pass.tokens);
        const draft_ns = timer.read();
        try self.runSlotDraftPass(&pass, requests, out);
        if (self.mtp.?.q4.?.adapt_log) pass.log(out, draft_ns, timer.read());
    }

    /// slotDraftCycle with the block drafter: it proposes tokens for several
    /// requests in the same launches and says how likely each is. The pass
    /// takes the likeliest of all, as many as pay for their rows. A request
    /// whose text repeats itself has drafts copied from there.
    fn slotBlockCycle(self: *ForwardCuda, requests: []const SlotDraftRequest, eos_id: u32, out: []SlotDraftTokens) !void {
        const dr = &self.q4_slots.?.drafts.?;
        const df = &self.dflash.?;
        const q = &self.mtp.?.q4.?;
        const n = requests.len;
        var timer = try host_io.Timer.start();
        const Proposals = struct {
            tokens: [qwen4_dflash.max_drafts]u32 = undefined,
            chance: [qwen4_dflash.max_drafts]f32 = undefined,
            n: u32 = 0,
            copied: bool = false,
        };
        var proposed: [slot_draft_requests]Proposals = @splat(.{});
        var copies: [slot_draft_requests]Proposals = @splat(.{});
        var limits: [slot_draft_requests]u32 = undefined;
        // The requests that want the drafter's proposals.
        var asks: [slot_draft_requests]usize = undefined;
        var n_asks: u32 = 0;
        var free = qwen4_cuda.rows_max - @as(u32, @intCast(n));
        for (requests, 0..) |*r, i| {
            limits[i] = self.slotDrafts(r);
            if (limits[i] == 0) continue;
            const run = &dr.copies[r.slot];
            const c = &copies[i];
            c.copied = true;
            c.n = run.propose(df.textTo(r.slot, r.position(), r.output[r.output.len - 1]), limits[i], eos_id, &c.tokens);
            c.chance = @splat(if (run.lookup.trusted()) 0.98 else 0.95);
            if (c.n > 0 and run.lookup.trusted()) {
                proposed[i] = c.*;
                free -|= c.n;
                continue;
            }
            asks[n_asks] = i;
            n_asks += 1;
        }
        var sets: u32 = 0;
        if (n_asks > 0 and free > 0) {
            const draft = qwen4_draft_count.PassCount.block(n_asks, free);
            var seeds: [slot_draft_requests]qwen4_dflash.Seed = undefined;
            var of: [slot_draft_requests]usize = undefined;
            var vocab_rows: u32 = 0;
            for (seeds[0..draft.requests], of[0..draft.requests], 0..) |*seed, *i, k| {
                i.* = asks[(dr.turn + k) % n_asks];
                const r = &requests[i.*];
                seed.* = .{ .slot = r.slot, .position = r.position(), .token = r.output[r.output.len - 1] };
                vocab_rows = @max(vocab_rows, dr.slot[r.slot].vocabAt(r.prompt_len, r.output).draftRows());
            }
            dr.turn +%= 1;
            // What MtpState follows is one request's text no longer.
            dr.history_slot = null;
            try self.q4BlockDrafts(seeds[0..draft.requests], draft.rows, vocab_rows);
            sets = df.sets();
            for (of[0..draft.requests], seeds[0..draft.requests], 0..) |i, seed, k| {
                const p = &proposed[i];
                p.n = @min(df.pick(k, seed.token, &p.tokens, &p.chance), limits[i]);
                if (std.mem.indexOfScalar(u32, p.tokens[0..p.n], eos_id)) |end| p.n = @intCast(end + 1);
                // Until a cycle has had every copy accepted, the drafter must
                // agree with the first one: a stray match then costs nothing.
                if (copies[i].n > 0 and copies[i].tokens[0] == p.tokens[0]) p.* = copies[i];
            }
        }
        const draft_ns = timer.read();

        var chances: [slot_draft_requests][]const f32 = undefined;
        for (chances[0..n], proposed[0..n]) |*c, *p| c.* = p.chance[0..p.n];
        var counts: [slot_draft_requests]u32 = undefined;
        q.pass.choose(chances[0..n], qwen4_cuda.rows_max, sets, counts[0..n]);
        const fixed = envU32("ZINC_MTP_DRAFTS", 0);
        if (fixed > 0) {
            var room = qwen4_cuda.rows_max - @as(u32, @intCast(n));
            for (counts[0..n], proposed[0..n]) |*count, p| {
                count.* = @min(fixed, p.n, room);
                room -= count.*;
            }
        }
        var pass: SlotDraftPass = .{};
        for (requests, out, proposed[0..n], counts[0..n]) |*r, *o, *p, count| {
            o.* = .{ .drafted = count };
            pass.add(r, p.tokens[0..count]);
        }
        try self.runSlotDraftPass(&pass, requests, out);
        if (pass.B > n) df.closeTaps();
        const ns = timer.read();
        for (requests, out, proposed[0..n]) |*r, o, p| {
            if (o.drafted > 0) dr.copies[r.slot].commit(p.copied, o.drafted, o.n - 1);
        }
        q.pass.observe(@intCast(n), pass.B, @as(f32, @floatFromInt(ns - draft_ns)) / 1e6, sets, @as(f32, @floatFromInt(draft_ns)) / 1e6);
        if (q.adapt_log) pass.log(out, draft_ns, ns);
    }

    /// The rows of a pass with drafts: for each request its last token, then
    /// its drafts.
    const SlotDraftPass = struct {
        tokens: [q4_max_slots]u32 = undefined,
        positions: [q4_max_slots]u32 = undefined,
        slots: [q4_max_slots]u32 = undefined,
        B: u32 = 0,
        /// Each request's first row.
        first: [slot_draft_requests]u32 = undefined,
        requests: u32 = 0,

        fn add(self: *SlotDraftPass, r: *const SlotDraftRequest, drafts: []const u32) void {
            self.first[self.requests] = self.B;
            self.requests += 1;
            for (0..1 + drafts.len) |k| {
                self.tokens[self.B] = if (k == 0) r.output[r.output.len - 1] else drafts[k - 1];
                self.positions[self.B] = r.position() + @as(u32, @intCast(k));
                self.slots[self.B] = r.slot;
                self.B += 1;
            }
        }

        fn log(self: *const SlotDraftPass, out: []const SlotDraftTokens, draft_ns: u64, ns: u64) void {
            var kept: u32 = 0;
            for (out) |o| kept += o.n;
            std.debug.print("mtp-slots requests={d} rows={d} tokens={d} draft_ms={d:.3} ms={d:.3}\n", .{ self.requests, self.B, kept, @as(f32, @floatFromInt(draft_ns)) / 1e6, @as(f32, @floatFromInt(ns)) / 1e6 });
        }
    };

    /// Run the pass, and keep of each request's drafts those that are the
    /// target's own tokens, up to the first that is not.
    fn runSlotDraftPass(self: *ForwardCuda, pass: *const SlotDraftPass, requests: []const SlotDraftRequest, out: []SlotDraftTokens) !void {
        const B = pass.B;
        const tokens = pass.tokens[0..B];
        var next: [q4_max_slots]u32 = undefined;
        try self.q4PassBegin(.{ .host = tokens }, pass.positions[0..B], pass.slots[0..B]);
        try self.q4PassContinue(tokens);
        try self.q4PassFinish(next[0..B]);
        if (logitsHashOn()) try self.logPassHashes(pass.positions[0..B], pass.slots[0..B], next[0..B]);
        for (requests, out, pass.first[0..requests.len]) |*r, *o, row| {
            o.n = 1;
            while (o.n <= o.drafted and next[row + o.n - 1] == tokens[row + o.n]) o.n += 1;
            @memcpy(o.tokens[0..o.n], next[row..][0..o.n]);
            if (o.n <= o.drafted) try self.rejectSlotRows(r.slot, row, o.n, o.drafted + 1 - o.n);
            // A pass without drafts has told the drafter already.
            if (self.dflash) |*df| if (B > requests.len) df.keepTaps(r.slot, tokens[row..][0..o.n]);
        }
    }

    /// Draft the token after the last one of each request marked `drafted`: row
    /// `first` + 1 of `tokens` gets the draft for row `first`. The MTP block
    /// takes all of them in one pass (q4SlotDraftPass), with the drafts that
    /// the last cycle accepted, which it has not seen yet. Waits for the
    /// drafts.
    fn q4SlotDraftTokens(self: *ForwardCuda, requests: []const SlotDraftRequest, out: []const SlotDraftTokens, first: []const u32, tokens: *[q4_max_slots]u32) !void {
        const L = self.d.n_layers;
        const m = &self.mtp.?;
        const dr = &self.q4_slots.?.drafts.?;
        const gather = self.embedRowsGather() orelse return error.SlotPipelineUnavailable;
        // An MTP block with other expert types runs a token at a time.
        // ZINC_SLOT_DRAFT_PASS=0 does so with any.
        const together = self.moeWaveOk(L) and self.moeFusedRouterOk(L) and envFlag("ZINC_SLOT_DRAFT_PASS", true);
        try self.ensureEmbedTokCap(2 * slot_drafts);
        var rows: [2 * slot_drafts]Q4Row = undefined;
        // The residual row before each of them, among its slot's rows.
        var before: qwen4_cuda.SlotRows = .{};
        var vocab: [slot_drafts]mtp_draft_vocab.DraftVocab = undefined;
        var n: u32 = 0;
        for (requests, out, first) |*r, o, row| {
            if (o.drafted == 0) continue;
            const sd = &dr.slot[r.slot];
            if (!together or sd.waiting() > 1) try self.drainSlotBacklog(r.slot);
            self.host_tok_rows[n] = tokens[row];
            rows[n] = .{ .slot = r.slot, .pos = r.position() };
            before.add(n, r.slot, sd.waiting(), 0);
            vocab[n] = sd.vocabAt(r.prompt_len, r.output);
            n += 1;
        }
        if (n == 0) return;
        const drafts = n;
        for (rows[0..drafts]) |row| if (dr.slot[row.slot].waiting() == 1) {
            const output = for (requests) |*r| {
                if (r.slot == row.slot) break r.output;
            } else unreachable;
            self.host_tok_rows[n] = output[output.len - 2];
            rows[n] = .{ .slot = row.slot, .pos = row.pos - 1 };
            before.add(n, row.slot, 0, 0);
            n += 1;
        };
        buffer.uploadAsync(self.ctx, &self.embed_tok_buf, std.mem.sliceAsBytes(self.host_tok_rows[0..n]));
        // What MtpState follows is one request's text no longer.
        dr.history_slot = null;
        var cmd: command.CudaCommand = undefined;
        if (together and n >= qwen4_cuda.rows_min) {
            // The head scores what the most demanding of them needs.
            m.draft_vocab = vocab[0];
            for (vocab[1..drafts]) |v| if (v.draftRows() > m.draft_vocab.draftRows()) {
                m.draft_vocab = v;
            };
            cmd = try self.q4SlotDraftPass(rows[0..n], drafts, &before, gather);
        } else for (rows[0..n], vocab[0..n], 0..) |row, v, i| {
            self.selectQ4Slot(row.slot);
            m.draft_vocab = v;
            var token = try buffer.aliasBuffer(&self.embed_tok_buf, i * @sizeOf(u32), @sizeOf(u32));
            defer buffer.freeBuffer(&token);
            var draft = try buffer.aliasBuffer(&m.verify_tokens, i * @sizeOf(u32), @sizeOf(u32));
            defer buffer.freeBuffer(&draft);
            cmd = try command.beginCommand(self.ctx);
            self.copyDispatch(&cmd, &dr.view_pending[row.slot], &m.h_input, self.q4MtpWidth());
            self.submit(cmd);
            cmd = try self.q4MtpDraftRecord(.{ .device = .{ .ids = &token, .gather = gather } }, row.pos, &draft);
            if (i + 1 < n) self.submit(cmd);
        }
        for (rows[0..drafts]) |row| dr.slot[row.slot].drafted(row.pos);
        if (self.host_preds.len == 0) self.host_preds = try buffer.allocHost(u32, mtp_max_verify);
        buffer.downloadAsync(self.ctx, &m.verify_tokens, std.mem.sliceAsBytes(self.host_preds[0..drafts]));
        cmd.commitAndWait();
        self.drainPending();
        try self.checkExecution();
        var k: u32 = 0;
        for (out, first) |o, row| if (o.drafted > 0) {
            tokens[row + 1] = self.host_preds[k];
            k += 1;
        };
    }

    /// One pass of the MTP block over tokens of several slots, whose ids stand
    /// in embed_tok_buf: `rows` names each one's slot and position and `before`
    /// the residual row of the token before it in Q4SlotDrafts.rows. The first
    /// `drafts` of them, each another slot's, get a draft in
    /// MtpState.verify_tokens, scored over MtpState.draft_vocab's rows; the
    /// others only leave their keys and values. The pass runs the kernels of a
    /// target pass over as many rows. The MTP block's rounding may differ from
    /// q4MtpDraftRecord's, so a draft may too, but never a reply. Returns the
    /// open command.
    fn q4SlotDraftPass(self: *ForwardCuda, rows: []const Q4Row, drafts: u32, before: *const qwen4_cuda.SlotRows, gather: EmbedGather) !command.CudaCommand {
        const d = self.d;
        const L = d.n_layers;
        const T: u32 = @intCast(rows.len);
        const st = &self.q4.?;
        const s = self.q4_slots.?;
        const dr = &s.drafts.?;
        const m = &self.mtp.?;
        const q = &m.q4.?;
        const b = try self.ensureBatch(T * st.layout.hc);
        // The block runs on its own scratch; the target's stays readable.
        std.mem.swap(?qwen4_cuda.Scratch, &st.batch, &q.sc);
        defer std.mem.swap(?qwen4_cuda.Scratch, &st.batch, &q.sc);
        const sc = &st.batch.?;
        std.debug.assert(T >= qwen4_cuda.rows_min and T <= qwen4_cuda.rows_max and T <= sc.cap);
        var views: [qwen4_cuda.rows_max]Q4RowViews = @splat(.{});
        defer for (&views) |*v| v.deinit();
        for (views[0..T], 0..) |*v, r| v.* = try Q4RowViews.init(b, sc, @intCast(r), d, st);
        const saved_spec = self.use_spec_btok;
        const saved_fuse = self.hc_tok_fuse;
        self.q4_rows = rows;
        self.q4_row_views = views[0..T];
        self.use_spec_btok = true;
        self.hc_tok_fuse = self.use_hc_norm_down_up_tok and self.use_slot_hc_fuse;
        defer {
            self.q4_rows = &.{};
            self.q4_row_views = &.{};
            self.use_spec_btok = saved_spec;
            self.hc_tok_fuse = saved_fuse;
        }

        var cmd = try command.beginCommand(self.ctx);
        const push = EmbedPush{ .K = d.n_embd, .vocab = d.vocab };
        cmd.dispatch(gather.pipe, .{ d.n_embd / 256, T, 1 }, .{ 256, 1, 1 }, &.{ gather.weight, &self.embed_tok_buf, &b.hidden }, &push, @sizeOf(EmbedPush), 0);
        st.mtpInputRowsDispatch(&cmd, &b.hidden, &dr.rows, q4_slot_rows, &self.layer(L, "nextn.enorm.weight").gpu_buffer, &self.layer(L, "nextn.hnorm.weight").gpu_buffer, &q.ehin, before);
        try self.q4MtpProjection(&cmd, &sc.res, T);
        qwen4_cuda.State.resetScratch(sc);
        self.submit(cmd);
        try self.attentionLayerBatched(L, T, b, 0);
        try self.moeFfnBlockBatched(L, T, b);

        cmd = try command.beginCommand(self.ctx);
        st.mixDispatch(self, &cmd, sc, drafts, L, .nextn_head, &b.norm, &b.hidden);
        self.headArgmaxDispatch(&cmd, &b.norm, &s.logits, drafts, m.draft_vocab.draftRows(), false, &m.verify_tokens);
        return cmd;
    }

    /// Of the last pass's rows for `slot`, which start at `row`, the `kept` first
    /// ones hold and the `wrong` ones after them were drafts of other tokens:
    /// the slot stands where it did before those. Their K/V and indexer keys
    /// stay until the tokens at their positions overwrite them.
    fn rejectSlotRows(self: *ForwardCuda, slot: u32, row: u32, kept: u32, wrong: u32) !void {
        const s = self.q4_slots.?;
        const st = &self.q4.?;
        const rings = &s.rings.?;
        rings.slot[slot].reject(wrong);
        if (self.dflash == null) s.drafts.?.slot[slot].rejected();
        if (st.ple == null) return;
        // The history from before the pass, and the slot's rows that hold.
        const width = @as(usize, self.q4MtpWidth()) * @sizeOf(f32);
        var normed = try buffer.aliasBuffer(&st.batch.?.ple_normed, row * width, kept * width);
        defer buffer.freeBuffer(&normed);
        var cmd = try command.beginCommand(self.ctx);
        st.pleRewindRows(&cmd, &normed, &rings.view_ple_before[slot], &s.view_ple_conv[slot], kept);
        self.submit(cmd);
    }

    /// Drop any slot pass begun or in flight after an error: wait for the
    /// stream, so nothing recorded still runs, and restore the policy an
    /// open pass replaced. The rows' state is then undefined; their
    /// requests must fail.
    pub fn slotPassAbort(self: *ForwardCuda) void {
        if (self.q4_open != null) self.q4PassClose();
        if (self.dflash) |*df| df.dropTaps();
        if (self.q4_inflight) |*f| {
            if (f.done) |*done| done.wait();
            self.q4_inflight = null;
        }
        if (command.beginCommand(self.ctx)) |fence_| {
            var fence = fence_;
            fence.commitAndWait();
        } else |_| {}
        self.drainPending();
    }

    /// Decode one token for each of 2 to 8 Qwen4 slots in one pass. The
    /// weight work (every projection, the hyper-connection mixes, MoE and the
    /// LM head) runs once over all rows with the kernels MTP's verify uses.
    /// Each row's per-sequence work runs on its own slot at its own position
    /// with decode's own dispatches: PLE's token history and convolution, the
    /// attention front-end with QSA and attention, and the fused SSM step
    /// with its conv offset. So each row takes the path it takes alone.
    ///
    /// The per-sequence work is deliberately per row: B launches where a
    /// batched kernel would take one, because those kernels read one
    /// sequence's state and this pass leaves kernels.cu alone. That is about
    /// 150 to 180 extra launches per extra row, estimated at 8% of a pass at
    /// B = 8. Batching them needs slot-indexed state in QSA's score and
    /// selection, attention, the SSM step and PLE's convolution, a follow-up.
    ///
    /// Switching slots between rows inside one command is safe because a
    /// dispatch reads its buffers' device pointers when it is recorded: both
    /// shims launch inside `cuda_dispatch`, copying the pointer values into
    /// the launch arguments (hipModuleLaunchKernel, cuLaunchKernel). A later
    /// `selectQ4Slot` therefore cannot change a dispatch already recorded.
    /// Graph capture would also fix pointers at record time; this pass
    /// never captures.
    ///
    /// The pass records in two parts. q4PassBegin records the embeddings and
    /// the layers before the first that reads the tokens on the host (PLE's
    /// n-gram rows come from the host table), q4PassContinue the rest and
    /// the head, and q4PassFinish waits for the tokens. Run back to back
    /// they record what one call did; the serving worker records a pass's
    /// first part while the previous pass still runs (slotPipelineOk).
    fn q4PassBegin(self: *ForwardCuda, src: SlotPassTokens, positions: []const u32, slots: []const u32) !void {
        const d = self.d;
        const ctx = self.ctx;
        const B: u32 = @intCast(positions.len);
        std.debug.assert(B >= 2 and B <= q4_max_slots and !self.capturing and slots.len == B);
        if (self.q4_open != null) return error.SlotPassOpen;
        const s = self.q4_slots.?;
        for (positions, slots) |pos, slot| {
            if (pos >= s.ctx) return error.ContextOverflow;
            try self.holdSlot(slot, pos + 1);
        }
        self.directLaunches(true);
        // A sampled row's token is drawn on the host from candidates that
        // its pass's batch rows still back (a list that overflowed is scored
        // again from them), and is not the token on the device: that pass
        // must be finished before another begins.
        if (self.q4_inflight) |*f| if (f.anySampled()) return error.SlotPassSampled;
        const st = &self.q4.?;
        // The rows read every slot's state in the slot's own regions.
        try self.homeQ4Slot(.keep);
        // Before the pass takes the batch scratch: one backlog at a time, so
        // that no pass waits for all of them.
        if (s.drafts) |*dr| {
            var longest: ?u32 = null;
            for (slots) |slot| if (slot < s.n and dr.slot[slot].waiting() >= q4_backlog_run) {
                if (longest == null or dr.slot[slot].rows > dr.slot[longest.?].rows) longest = slot;
            };
            if (longest) |slot| try self.drainSlotBacklog(slot);
        }
        const gather: ?EmbedGather = switch (src) {
            .host => null,
            .previous => blk: {
                // The previous pass's tokens sit on the device in its row
                // order, so this pass must decode the same slots in order,
                // and its scratch must already fit (nothing may be freed
                // while that pass runs).
                const prev = if (self.q4_inflight) |*f| f else return error.SlotPassNotRunning;
                if (prev.B != B or !std.mem.eql(u32, prev.slots[0..B], slots)) return error.SlotPassRowsChanged;
                const bb = if (self.batch) |*bb| bb else return error.SlotPassRowsChanged;
                const sc = if (st.batch) |*sc| sc else return error.SlotPassRowsChanged;
                if (bb.t_cap < B or sc.cap < B) return error.SlotPassRowsChanged;
                break :blk self.embedRowsGather() orelse return error.SlotPipelineUnavailable;
            },
        };
        var pass: Q4OpenPass = .{
            .B = B,
            .resume_layer = if (st.ple) |p| p.layer else d.n_layers,
            .moe_batched = qwenMoeBatchedOn(),
            .saved_spec = self.use_spec_btok,
            .saved_fuse = self.hc_tok_fuse,
            .saved_tc = self.use_tc_experts,
            .saved_tc_forced = self.tc_experts_forced,
            .saved_tc_min_t = self.moe_tc_min_t,
        };
        for (pass.rows[0..B], positions, slots) |*row, pos, slot| row.* = .{ .slot = slot, .pos = pos };
        if (s.rings) |*rings| for (slots, positions, 0..) |slot, pos, r| {
            // A slot's rows are neighbours at consecutive positions.
            if (r > 0 and slots[r - 1] == slot) std.debug.assert(positions[r - 1] + 1 == pos) else try self.enterSlotRings(slot, pos);
            rings.slot[slot].next = pos + 1;
        };

        const b = try self.ensureBatch(B);
        const sc = try st.batchScratch(ctx, B);
        // The views alias b and sc. Nothing later in the pass grows either
        // (only MTP's paths ask ensureBatch for more rows, and they run
        // between passes), so they stay valid until the pass ends.
        std.debug.assert(b.t_cap >= B and sc.cap >= B);
        // The views move into q4_open below; until then they are released here.
        var moved = false;
        errdefer if (!moved) for (&pass.views) |*v| v.deinit();
        for (pass.views[0..B], 0..) |*v, r| v.* = try Q4RowViews.init(b, sc, @intCast(r), d, st);

        // From here the pass owns the views and the policy fields;
        // q4PassClose restores them (and on an error below, before returning).
        self.q4_open = pass;
        moved = true;
        errdefer self.q4PassClose();
        const open = &self.q4_open.?;
        self.q4_rows = open.rows[0..B];
        self.q4_row_views = open.views[0..B];
        self.use_spec_btok = true;
        // A block combine runs in the next mixer's launch, as a verify's does
        // (qwen4_hc_norm_down_up_tok<B>): the same words as the four
        // launches. ZINC_SLOT_HC_FUSE=0 keeps them.
        self.hc_tok_fuse = self.use_hc_norm_down_up_tok and self.use_slot_hc_fuse;
        // Prefill's MoE policy, so the experts run the kernels verify uses
        // whatever ran last. Only the batched MoE path reads these fields
        // (solo decode does not), and prefill sets the same values; the pass
        // restores them anyway so it leaves no policy behind.
        self.use_tc_experts = moeTcDefaultOn();
        self.tc_experts_forced = moeTcForced();
        if (is_rocm) self.moe_tc_min_t = 16;

        switch (src) {
            .host => |tokens| try self.uploadEmbeddings(tokens, 0, &b.hidden, .synced),
            .previous => {
                const push = EmbedPush{ .K = d.n_embd, .vocab = d.vocab };
                var cmd = try command.beginCommand(ctx);
                cmd.dispatch(gather.?.pipe, .{ d.n_embd / 256, B, 1 }, .{ 256, 1, 1 }, &.{ gather.?.weight, &s.argmax, &b.hidden }, &push, @sizeOf(EmbedPush), 0);
                self.submit(cmd);
            },
        }
        var cmd = try command.beginCommand(ctx);
        st.initDispatch(&cmd, sc, B, &b.hidden);
        self.submit(cmd);
        var L: u32 = 0;
        while (L < open.resume_layer) : (L += 1) try self.q4PassLayer(L, null, b, sc);
    }

    /// The pass's layers from resume_layer on and its head (q4PassBegin).
    /// `tokens` are its input tokens on the host, row for row.
    fn q4PassContinue(self: *ForwardCuda, tokens: []const u32) !void {
        const open = if (self.q4_open) |*o| o else return error.SlotPassNotBegun;
        defer self.q4PassClose();
        // PLE's staging and the token copy's landing are reused per pass:
        // the previous pass must be finished.
        if (self.q4_inflight != null) return error.SlotPassRunning;
        const d = self.d;
        const ctx = self.ctx;
        const B = open.B;
        if (tokens.len != B) return error.InvalidSlotCapacity;
        const s = self.q4_slots.?;
        const st = &self.q4.?;
        const b = &self.batch.?;
        const sc = &st.batch.?;
        if (self.dflash) |*df| {
            // The block drafter learns every slot's tokens from its passes.
            var tapped: [q4_max_slots]qwen4_dflash.Row = undefined;
            for (tapped[0..B], open.rows[0..B]) |*to, row| to.* = .{ .slot = row.slot, .position = row.pos };
            var taps = try command.beginCommand(ctx);
            try df.openTaps(&taps, tapped[0..B]);
            self.submit(taps);
        }
        var L = open.resume_layer;
        while (L < d.n_layers) : (L += 1) try self.q4PassLayer(L, tokens, b, sc);
        // Of a pass with drafts, slotBlockCycle knows later which ones hold.
        if (self.dflash) |*df| if (!open.drafts()) {
            for (open.rows[0..B], tokens) |row, token| df.keepTaps(row.slot, &.{token});
            df.closeTaps();
        };
        // Each row samples with its own slot's sampler, or takes the argmax.
        var samplers: [q4_max_slots]?*candidate_sampler.Sampler = @splat(null);
        var any_sampled = false;
        if (self.n_slots > 1 and self.use_slot_sampling and self.lmq4_sample != null) {
            std.debug.assert(B <= lmq4_max_t);
            for (samplers[0..B], open.rows[0..B]) |*sampler, row| {
                const smp = self.slot_samplers[row.slot] orelse continue;
                if (!smp.samples()) continue;
                sampler.* = smp;
                any_sampled = true;
            }
        }
        var cmd = try command.beginCommand(ctx);
        st.mixDispatch(self, &cmd, sc, B, 0, .head, &b.norm, &b.hidden);
        self.headArgmaxDispatch(&cmd, &b.norm, &s.logits, B, d.vocab, any_sampled, &s.argmax);
        self.keepSlotRows(&cmd, sc, tokens);
        if (any_sampled) self.headSampleRowsDispatch(&cmd, &b.norm, &s.logits, samplers[0..B]);
        self.submit(cmd);
        if (self.q4_tok_host.len == 0) self.q4_tok_host = try buffer.allocHost(u32, 2 * q4_max_slots);
        const half = self.q4_tok_half;
        self.q4_tok_half +%= 1;
        buffer.downloadAsync(ctx, &s.argmax, std.mem.sliceAsBytes(self.q4_tok_host[@as(usize, half) * q4_max_slots ..][0..B]));
        if (any_sampled) self.queueSampleReadback(B);
        var inflight: Q4PassInFlight = .{ .done = null, .B = B, .half = half };
        for (inflight.slots[0..B], open.rows[0..B]) |*slot, row| slot.* = row.slot;
        @memcpy(inflight.tokens[0..B], tokens);
        for (inflight.sampled[0..B], samplers[0..B]) |*sampled, sampler| sampled.* = sampler != null;
        if (command.beginCommand(ctx)) |done_| {
            var done = done_;
            done.commitAsync();
            inflight.done = done;
        } else |_| {
            // No event to wait on: wait for the stream now instead.
            var fence = try command.beginCommand(ctx);
            fence.commitAndWait();
        }
        self.q4_inflight = inflight;
    }

    /// Keep the pass's residual rows and tokens for the MTP block, for each
    /// row whose slot may draft again (Q4SlotDrafts). Recorded after the
    /// head's launches: the first of them waited for the last layer, so the
    /// streams are final when this one starts beside the rest.
    fn keepSlotRows(self: *ForwardCuda, cmd: *command.CudaCommand, sc: *const qwen4_cuda.Scratch, tokens: []const u32) void {
        if (self.dflash != null) return;
        const dr = if (self.q4_slots.?.drafts) |*dr| dr else return;
        var push: qwen4_cuda.KeepRowsPush = .{ .width = self.q4MtpWidth(), .cap = q4_slot_rows };
        for (self.q4_rows, tokens, 0..) |row, token, r| {
            const at = dr.slot[row.slot].keep(row.pos) orelse continue;
            push.id[push.t.n] = token;
            push.t.add(@intCast(r), row.slot, at, 0);
        }
        if (push.t.n > 0) self.q4.?.keepRowsDispatch(cmd, sc, &dr.rows, &dr.ids, &push);
    }

    /// Wait for the recorded pass's tokens and copy them to `out`.
    fn q4PassFinish(self: *ForwardCuda, out: []u32) !void {
        var f = self.q4_inflight orelse return error.SlotPassNotRunning;
        self.q4_inflight = null;
        if (out.len != f.B) return error.InvalidSlotCapacity;
        if (f.done) |*done| done.wait();
        // A pass begun since then still records into the pending list.
        if (self.q4_open == null) self.drainPending();
        @memcpy(out, self.q4_tok_host[@as(usize, f.half) * q4_max_slots ..][0..f.B]);
        try self.checkExecution();
        if (!f.anySampled()) return;
        // Draw each sampled row's token, in row order. No pass began since
        // (q4PassBegin refuses while this one is in flight), so the batch
        // rows still hold the pass's rows for a list the full head must
        // score again. A row whose request ended since slotPassContinue has
        // no sampler: its token is dropped anyway.
        std.debug.assert(self.q4_open == null);
        var wrong_draft = false;
        for (out, f.slots[0..f.B], f.sampled[0..f.B], 0..) |*tok, slot, sampled, r| {
            // A slot's second row decoded a draft. Where that is not what the
            // first row drew, the row does not count, and draws nothing.
            const later = r > 0 and f.slots[r - 1] == slot;
            wrong_draft = later and (wrong_draft or out[r - 1] != f.tokens[r]);
            if (!sampled or wrong_draft) continue;
            const smp = self.slot_samplers[slot] orelse continue;
            tok.* = try self.drawSampleRow(smp, &self.batch.?.norm, @intCast(r));
        }
        try self.checkExecution();
    }

    /// End the open pass's recording: restore the policy it replaced and
    /// release its row views (their dispatches are recorded).
    fn q4PassClose(self: *ForwardCuda) void {
        const open = if (self.q4_open) |*o| o else return;
        self.use_spec_btok = open.saved_spec;
        self.hc_tok_fuse = open.saved_fuse;
        self.use_tc_experts = open.saved_tc;
        self.tc_experts_forced = open.saved_tc_forced;
        self.moe_tc_min_t = open.saved_tc_min_t;
        for (&open.views) |*v| v.deinit();
        self.q4_rows = &.{};
        self.q4_row_views = &.{};
        // A slot pass's last producer may have had no consumer.
        self.chain_live = null;
        self.q4_open = null;
    }

    /// One layer of the open slot pass. `tokens` (host) only for PLE's layer.
    fn q4PassLayer(self: *ForwardCuda, L: u32, tokens: ?[]const u32, b: *BatchScratch, sc: *qwen4_cuda.Scratch) !void {
        const d = self.d;
        const st = &self.q4.?;
        const open = &self.q4_open.?;
        const B = open.B;
        if (st.isPleLayer(L)) try self.pleQ4Rows(tokens.?, sc);
        if (self.layer_is_attn[L]) {
            try self.attentionLayerBatched(L, B, b, 0);
        } else {
            try self.ssmLayerBatched(L, B, b);
        }
        if (d.n_experts == 0) {
            try self.ffnBlockBatched(L, B, b);
        } else if (open.moe_batched and self.moeBatchedSupported(L)) {
            try self.moeFfnBlockBatched(L, B, b);
        } else {
            // Decode's per-token MoE block on each row. `row` is a
            // non-owning view of b.hidden, so freeing it releases only
            // the view's wrapper, after its dispatches were recorded;
            // self.hidden is restored before that, on every exit.
            const saved_hidden = self.hidden;
            for (0..B) |r| {
                var row = try buffer.aliasBuffer(&b.hidden, r * d.n_embd * @sizeOf(f32), d.n_embd * @sizeOf(f32));
                std.debug.assert(!row.owns_handle);
                defer buffer.freeBuffer(&row);
                self.hidden = row;
                defer self.hidden = saved_hidden;
                try self.moeFfnBlock(L);
            }
        }
    }

    /// PLE for the slot rows: each row's token joins its own slot's history
    /// and its rows are gathered from it; the projections, gate and norm run
    /// over all rows; each row's convolution carries its own slot's state.
    fn pleQ4Rows(self: *ForwardCuda, tokens: []const u32, sc: *qwen4_cuda.Scratch) !void {
        const st = &self.q4.?;
        for (self.q4_rows, tokens, 0..) |row, *token, r| {
            self.selectQ4Slot(row.slot);
            try st.stagePleAt(self.model, sc, token[0..1], row.pos, @intCast(r));
        }
        const B: u32 = @intCast(self.q4_rows.len);
        st.uploadPle(self.ctx, sc, B, true);
        var cmd = try command.beginCommand(self.ctx);
        st.pleMixDispatch(self, &cmd, sc, B);
        // Each row's convolution on its own slot's history: one launch, an
        // entry a slot, unless a slot has rows apart from each other. Then,
        // and with ZINC_PLE_ROWS=0, one launch a row.
        var t: qwen4_cuda.SlotRows = .{};
        var seen: u32 = 0;
        const together = for (self.q4_rows, 0..) |row, r| {
            const bit = @as(u32, 1) << @intCast(row.slot);
            if (r > 0 and self.q4_rows[r - 1].slot == row.slot) {
                t.pos[t.n - 1] += 1;
            } else if (seen & bit == 0) t.add(@intCast(r), row.slot, 1, 0) else break false;
            seen |= bit;
        } else true;
        const s = self.q4_slots.?;
        // A slot's further rows are drafts: rejectSlotRows goes back to this.
        if (t.n < B) if (s.rings) |*rings| self.copyDispatch(&cmd, &s.ple_conv, &rings.ple_before, s.n * st.pleStateLen());
        if (together and self.use_ple_rows) {
            st.pleConvRowsDispatch(&cmd, sc, &t, &s.ple_conv, st.pleStateLen());
        } else for (self.q4_rows, self.q4_row_views) |row, *v| {
            self.selectQ4Slot(row.slot);
            st.pleConvDispatch(&cmd, &v.ple_normed, &v.ple_value, &v.ple_gate, &v.res, 1);
        }
        self.submit(cmd);
    }

    /// Log hashes of a decoded row's head input and pre-pass scores
    /// (ZINC_LOGITS_HASH): equal hashes for a row decoded alone and in a
    /// multi-slot pass mean bit-identical results.
    fn logLogitsHash(self: *ForwardCuda, x: *const CudaBuffer, scores: *const CudaBuffer, pos: u32, slot: u32, rows: u32, token: u32) void {
        const a = self.allocator;
        const d = self.d;
        const host = a.alloc(f32, @max(d.n_embd, d.vocab)) catch return;
        defer a.free(host);
        buffer.download(self.ctx, x, std.mem.sliceAsBytes(host[0..d.n_embd]));
        const hx = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(host[0..d.n_embd]));
        buffer.download(self.ctx, scores, std.mem.sliceAsBytes(host[0..d.vocab]));
        const hs = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(host[0..d.vocab]));
        log.info("logits hash pos={d} slot={d} rows={d} token={d} x={x:0>16} scores={x:0>16}", .{ pos, slot, rows, token, hx, hs });
    }

    /// Allocate Qwen4's state for `n` > 1 slots of `slot_ctx` positions and
    /// make slot 0 the active one. Each slot's K and V take the run's cache
    /// format (`kv_format`), laid out as one slot's: Q8 by default, F32 with
    /// ZINC_KV_CACHE=f32. A request that decodes alone drafts as on a server
    /// with one slot (mtpCycle), and up to slot_draft_requests of them do in one
    /// pass (slotDraftCycle).
    fn allocQ4Slots(self: *ForwardCuda, n: u32, slot_ctx: u32) !void {
        std.debug.assert(self.q4_slots == null);
        if (n > q4_max_slots) {
            log.err("Qwen4 serves at most {d} request slots; pass --parallel {d} or less", .{ q4_max_slots, q4_max_slots });
            return error.UnsupportedKvSlotCount;
        }
        const a = self.allocator;
        const ctx = self.ctx;
        const d = self.d;
        const q4 = &self.q4.?;
        const layers: u32 = @intCast(self.kv_k.len);
        // One host conv offset per state layer, saved and restored per slot.
        std.debug.assert(self.conv_off.len == layers);
        const f4 = @sizeOf(f32);
        const s = try a.create(Q4Slots);
        const shared = slotsShareMemory(self.model, self.kv_format, n, slot_ctx);
        const raw = if (q4.qsa) |*qsa| qsa.rawPositions(slot_ctx) else 0;
        s.* = .{
            .n = n,
            .ctx = slot_ctx,
            .layers = layers,
            .stride = if (shared) std.mem.alignForward(u32, slot_ctx, slot_page_rows) else slot_ctx,
            .raw_stride = if (shared) std.mem.alignForward(u32, raw, slot_page_rows) else raw,
        };
        errdefer {
            s.deinit(a);
            a.destroy(s);
        }
        const per_layer = @as(usize, n) * layers;
        inline for (.{ &s.kv_k, &s.kv_v, &s.ssm_state, &s.ssm_conv, &s.qsa_raw, &s.qsa_pooled }) |field| field.* = try Q4Slots.zeroed(a, layers);
        inline for (.{ &s.view_kv_k, &s.view_kv_v, &s.view_ssm_state, &s.view_ssm_conv, &s.view_qsa_raw, &s.view_qsa_pooled }) |field| field.* = try Q4Slots.zeroed(a, per_layer);
        s.view_ple_conv = try Q4Slots.zeroed(a, n);
        s.conv_off = try a.alloc(u32, per_layer);
        @memset(s.conv_off, 0);
        s.prompt_caches = try a.alloc(?PromptCache, n);
        @memset(s.prompt_caches, null);
        for (0..layers) |li| {
            if (self.layer_is_attn[li]) {
                const kv_stride = try self.kv_format.bytes(s.stride, d.kv_dim);
                try Q4Slots.splitCache(ctx, shared, n, kv_stride, &s.kv_k[li], s.view_kv_k, li, layers);
                try Q4Slots.splitCache(ctx, shared, n, kv_stride, &s.kv_v[li], s.view_kv_v, li, layers);
            } else {
                try Q4Slots.split(ctx, n, @as(usize, d.ssm_state_len) * f4, &s.ssm_state[li], s.view_ssm_state, li, layers);
                try Q4Slots.split(ctx, n, @as(usize, d.conv_state_len) * f4, &s.ssm_conv[li], s.view_ssm_conv, li, layers);
                try zeroBuffer(a, ctx, &s.ssm_state[li], n * d.ssm_state_len);
                try zeroBuffer(a, ctx, &s.ssm_conv[li], n * d.conv_state_len);
            }
            if (q4.qsa) |*qsa| if (qsa.layers[li] != null) {
                try Q4Slots.splitCache(ctx, shared, n, @as(usize, s.raw_stride) * qsa.dim * 2, &s.qsa_raw[li], s.view_qsa_raw, li, layers);
                try Q4Slots.splitCache(ctx, shared, n, @as(usize, s.stride / qsa.kpool) * qsa.dim * 2, &s.qsa_pooled[li], s.view_qsa_pooled, li, layers);
            };
        }
        if (qwen4SlotsBatched(host_io.getenv("ZINC_QWEN4_SLOTS"))) {
            if (self.q4RowsSupported()) {
                s.batched = true;
                s.logits = try buffer.createBuffer(ctx, @as(usize, q4_max_slots) * d.vocab * f4);
                s.argmax = try buffer.createBuffer(ctx, @as(usize, q4_max_slots) * @sizeOf(u32));
                // attn_split is sized once, at init.
                if (self.attn_split.size != 0) s.attn_rows = try buffer.createBuffer(ctx, @as(usize, q4_max_slots) * self.attn_split.size);
                // ZINC_SLOT_MTP=0: no drafting with several slots. A backlog's
                // tokens are embedded from the device (drainSlotBacklog).
                s.can_draft = !is_level_zero and self.q4MtpUnavailableReason() == null and self.embedRowsGather() != null and envFlag("ZINC_SLOT_MTP", true);
                // The step's shape: a four-tap convolution over 512 channels a
                // group, inputs loaded ahead (ssmFusedFlags).
                if (self.use_slot_rings and self.use_ssm_prefetch and d.d_conv == 4 and d.conv_channels == 512 * d.n_group) {
                    s.rings = Q4SlotRings.init(a, ctx, n, self.layer_is_attn[0..layers], d, q4.pleStateLen()) catch |err| none: {
                        log.warn("Qwen4: no memory for the slots' state rings ({s}); each pass writes their whole recurrent state", .{@errorName(err)});
                        break :none null;
                    };
                }
            } else log.warn("Qwen4: this model or backend has no batched slot decode; slots decode one after another", .{});
        }
        if (q4.ple) |*p| {
            try Q4Slots.split(ctx, n, @as(usize, p.conv_state_len) * f4, &s.ple_conv, s.view_ple_conv, 0, 1);
            try zeroBuffer(a, ctx, &s.ple_conv, n * p.conv_state_len);
            s.ple_tokens = try a.alloc(u32, @as(usize, n) * slot_ctx);
            @memset(s.ple_tokens, 0);
        }
        if (shared) try self.shareSlotMemory(s);

        // Nothing below fails: release the ordinary per-sequence buffers and
        // stand slot 0 in for them. The prompt cache held that state's prefix.
        self.freePrompts();
        if (self.prompt_cache) |*cache| cache.valid = false;
        for (0..layers) |li| {
            if (self.layer_is_attn[li]) {
                buffer.freeBuffer(&self.kv_k[li]);
                buffer.freeBuffer(&self.kv_v[li]);
            } else {
                buffer.freeBuffer(&self.ssm_state[li]);
                buffer.freeBuffer(&self.ssm_conv_state[li]);
            }
            if (q4.qsa) |*qsa| if (qsa.layers[li]) |*l| {
                buffer.freeBuffer(&l.raw);
                buffer.freeBuffer(&l.pooled);
            };
        }
        if (q4.ple) |*p| {
            buffer.freeBuffer(&p.conv_state);
            s.ple_tokens_own = p.tokens;
        }
        if (self.paged) |*p| a.free(p.bufs);
        self.paged = null; // the slots' rows have theirs, or s.pool
        self.q4_slots = s;
        self.installQ4Slot(0);
        self.n_slots = n;
        self.slot_ctx = slot_ctx;
        log.info("Qwen4: {d} request slots of {d} tokens, {s} KV cache, decoded {s}", .{ n, slot_ctx, @tagName(self.kv_format), if (s.batched) "together" else "one after another" });
        if (s.pool) |*pool| log.info("Qwen4: the slots share {d} MiB of device memory for {d} tokens; longer conversations take system memory as they grow", .{ pool.budget / (1024 * 1024), slotDeviceTokens() });
    }

    /// Give the slots of `s` the device memory they share, the same to each to
    /// begin with, so that nothing else takes it.
    fn shareSlotMemory(self: *ForwardCuda, s: *Q4Slots) !void {
        if (comptime !is_rocm or is_level_zero) return error.UnsupportedKvSlotCount;
        const a = self.allocator;
        const row = try self.kv_format.rowBytes(self.d.kv_dim);
        const qsa = if (self.q4.?.qsa) |*qsa| qsa else null;
        var each: usize = 0;
        for (0..s.layers) |li| {
            if (self.layer_is_attn[li]) each += 2;
            if (qsa) |q| if (q.layers[li] != null) {
                each += 2;
            };
        }
        s.pool_bufs = try a.alloc(paged_rows.Buf, each * s.n);
        var n: usize = 0;
        for (0..s.n) |slot| for (0..s.layers) |li| {
            if (self.layer_is_attn[li]) {
                const base = slot * s.stride * row;
                s.pool_bufs[n..][0..2].* = .{
                    .{ .buf = &s.kv_k[li], .base = base, .row = row, .most = s.ctx, .spills = true },
                    .{ .buf = &s.kv_v[li], .base = base, .row = row, .most = s.ctx, .spills = true },
                };
                n += 2;
            }
            if (qsa) |q| if (q.layers[li] != null) {
                const key = @as(usize, q.dim) * 2;
                s.pool_bufs[n..][0..2].* = .{
                    .{ .buf = &s.qsa_raw[li], .base = slot * s.raw_stride * key, .row = key, .most = q.rawPositions(s.ctx) },
                    .{ .buf = &s.qsa_pooled[li], .base = slot * (s.stride / q.kpool) * key, .row = key, .per = q.kpool, .most = q.max_blocks * q.kpool },
                };
                n += 2;
            };
        };
        std.debug.assert(n == s.pool_bufs.len);
        s.stage = try buffer.createBuffer(self.ctx, s.pool_bufs[0].bytes(paged_rows.step));
        const experts = self.model.expert_pool != null;
        s.pool = try slot_pool.SlotPool.init(a, s.pool_bufs, s.n, s.ctx, if (experts) paged_rows.pieceOf(row) else 0);
        const pool = &s.pool.?;
        if (experts) {
            // The expert cache holds that memory until conversations need it.
            for (pool.slots, 0..) |*p, slot| pool.budget += p.bytes(pool.share(@intCast(slot), slotDeviceTokens()));
            return;
        }
        for (pool.slots, 0..) |*p, slot| p.grow(self.ctx, pool.share(@intCast(slot), slotDeviceTokens())) catch |err| {
            log.err("Qwen4: {d} request slots need device memory for {d} tokens, and {d} MiB are free: pass a smaller --parallel or -c", .{ s.n, slotDeviceTokens(), shim.cuda_free_memory(self.ctx) / (1024 * 1024) });
            return err;
        };
        pool.budget = pool.deviceBytes();
    }

    /// The pool the request slots' rows get their memory from, if they share it.
    fn slotPool(self: *const ForwardCuda) ?*slot_pool.SlotPool {
        if (comptime !is_rocm or is_level_zero) return null;
        const s = self.q4_slots orelse return null;
        return if (s.pool) |*pool| pool else null;
    }

    /// A request takes `slot`: whatever other slots need now, its conversation
    /// keeps its memory.
    pub fn enterSlot(self: *ForwardCuda, slot: u32) void {
        if (self.slotPool()) |pool| pool.enter(slot);
    }

    /// The request in `slot` ended. Its checkpoint's rows wait for the
    /// conversation's next turn; the others are free for other slots.
    pub fn leaveSlot(self: *ForwardCuda, slot: u32) void {
        const pool = self.slotPool() orelse return;
        const kept: u32 = if (self.q4_slots.?.prompt_caches[slot]) |*c| (if (c.valid) @intCast(c.tokens.len) else 0) else 0;
        pool.leave(slot, kept);
        // The system gets back what the next turn does not need. So do the
        // experts, when the next prompt is there (prefillBatched).
        const p = &pool.slots[slot];
        if (p.device < p.rows) self.shrinkSlot(slot, @max(p.device, p.atLeast(kept)));
    }

    /// Whether `slot` has memory for its first `end` positions.
    pub fn slotHasRows(self: *const ForwardCuda, slot: u32, end: u32) bool {
        const pool = self.slotPool() orelse return true;
        return !pool.short(slot, end);
    }

    /// Make sure `slot` has memory for its first `end` positions, for its next
    /// tokens. Between passes: rows of other slots may move.
    /// @returns `error.KvCacheDoesNotFit`, with the reason logged, when neither
    /// the device nor the system has room.
    pub fn holdSlot(self: *ForwardCuda, slot: u32, end: u32) !void {
        const pool = self.slotPool() orelse return;
        if (slot >= pool.slots.len) return error.SlotStateNotAllocated;
        pool.enter(slot);
        pool.used[slot] = @max(pool.used[slot], @min(end, self.q4_slots.?.ctx));
        if (!pool.short(slot, end)) return;
        defer self.farRowsChanged(slot);
        errdefer pool.moved(slot, pool.slots[slot].device);
        var work: SlotMoves = .{};
        while (try self.nextSlotMove(pool, slot, end)) |action| try self.moveSlots(pool, slot, action, &work);
        try self.holdStage();
        work.report(slot, pool);
    }

    fn nextSlotMove(self: *ForwardCuda, pool: *slot_pool.SlotPool, slot: u32, end: u32) !?slot_pool.Action {
        return pool.next(slot, end, slotHostRoom()) catch |err| {
            const mib = 1024 * 1024;
            log.err("Qwen4: no memory for the K/V of {d} tokens in slot {d}: the slots use their {d} MiB of device memory and {d} MiB of system memory, which has {d} MiB available ({d} MiB of it stay free)", .{
                end, slot, pool.budget / mib, pool.hostBytes() / mib, (host_memory.available() orelse 0) / mib, native_memory_estimate.qwen4_split_host_reserve_bytes / mib,
            });
            try self.checkExecution();
            return err;
        };
    }

    /// System memory that K/V rows may still take.
    fn slotHostRoom() u64 {
        const available = host_memory.available() orelse return std.math.maxInt(u64);
        return available -| native_memory_estimate.qwen4_split_host_reserve_bytes;
    }

    /// What it took to give a slot its memory.
    const SlotMoves = struct {
        to_host: u32 = 0,
        to_device: u32 = 0,
        dropped: u32 = 0,
        timer: ?host_io.Timer = null,

        fn report(self: *SlotMoves, slot: u32, pool: *const slot_pool.SlotPool) void {
            if (self.to_host + self.to_device + self.dropped == 0) return;
            log.info("Qwen4: slot {d} has memory for {d} tokens: the K/V of {d} tokens moved to system memory, that of {d} back, {d} conversations dropped, in {d:.1} ms; the slots use {d} MiB of system memory", .{
                slot, pool.slots[slot].rows, self.to_host, self.to_device, self.dropped, if (self.timer) |*t| @as(f64, @floatFromInt(t.read())) / std.time.ns_per_ms else 0, pool.hostBytes() / (1024 * 1024),
            });
        }
    };

    /// Do one of the pool's actions, for `slot`.
    fn moveSlots(self: *ForwardCuda, pool: *slot_pool.SlotPool, slot: u32, action: slot_pool.Action, work: *SlotMoves) !void {
        if (comptime !is_rocm or is_level_zero) return;
        if (work.timer == null) work.timer = host_io.Timer.start() catch null;
        switch (action) {
            .grow => |rows| {
                const p = &pool.slots[slot];
                try self.fitSlots(p.bytes(rows) - p.bytes(p.rows));
                p.grow(self.ctx, rows) catch {
                    log.err("Qwen4: no memory for the K/V rows of {d} tokens ({d} MiB of GPU memory free)", .{ rows, shim.cuda_free_memory(self.ctx) / (1024 * 1024) });
                    return error.KvCacheDoesNotFit;
                };
            },
            .trim => |t| self.shrinkSlot(t.slot, t.rows),
            .spill => |span| {
                try self.moveSlotRows(pool, span, .host);
                work.to_host += span.to - span.from;
            },
            .fetch => |span| {
                try self.fitSlots(pool.moveBytes(span));
                try self.moveSlotRows(pool, span, .device);
                work.to_device += span.to - span.from;
            },
            .drop => |other| {
                self.forgetSlot(pool, other);
                self.shrinkSlot(other, 0);
                work.dropped += 1;
            },
        }
    }

    /// The conversation that `slot` keeps is of no more use.
    fn forgetSlot(self: *ForwardCuda, pool: *slot_pool.SlotPool, slot: u32) void {
        if (self.q4_slots.?.prompt_caches[slot]) |*cache| cache.valid = false;
        pool.used[slot] = 0;
    }

    /// Free the memory of `slot`'s positions from `rows` on.
    fn shrinkSlot(self: *ForwardCuda, slot: u32, rows: u32) void {
        if (comptime !is_rocm or is_level_zero) return;
        const pool = self.slotPool().?;
        const p = &pool.slots[slot];
        p.shrink(self.ctx, rows); // once every launch is done
        pool.moved(slot, p.device);
        self.farRowsChanged(slot);
    }

    /// Free the memory of the rows that no conversation uses, for the experts,
    /// before `slot` reads a prompt that needs `end` positions.
    fn giveUnusedRows(self: *ForwardCuda, pool: *slot_pool.SlotPool, slot: u32, end: u32) void {
        for (pool.slots, pool.used, 0..) |*p, used, i| {
            const rows = p.atLeast(if (i == slot) end else used);
            if (rows < p.rows) self.shrinkSlot(@intCast(i), rows);
        }
    }

    /// Prompts of the active slot stage the blocks it has in system memory.
    fn farRowsChanged(self: *ForwardCuda, slot: u32) void {
        const s = self.q4_slots orelse return;
        const pool = if (s.pool) |*pool| pool else return;
        if (slot != s.active) return;
        const p = &pool.slots[slot];
        self.q4.?.farFrom(if (p.device < p.rows) p.device else p.max);
    }

    /// Move the K/V rows of `span` to the other memory: one buffer after
    /// another, through `stage`, to new pages at the same addresses.
    fn moveSlotRows(self: *ForwardCuda, pool: *slot_pool.SlotPool, span: slot_pool.Span, to: enum { device, host }) !void {
        if (comptime !is_rocm or is_level_zero) return;
        const stage = &self.q4_slots.?.stage;
        const f4 = @sizeOf(f32);
        self.directLaunches(false);
        for (pool.slots[span.slot].bufs) |b| {
            if (!b.spills) continue;
            const at = b.base + b.bytes(span.from);
            const size = b.base + b.bytes(span.to) - at;
            if (size == 0) continue;
            const n: u32 = @intCast(size / f4);
            var out = try command.beginCommand(self.ctx);
            try self.copyRangeDispatch(&out, b.buf, at / f4, stage, 0, n);
            out.commitAndWait();
            self.drainPending();
            try self.checkExecution();
            buffer.unmapRange(self.ctx, b.buf, at, at + size);
            const mapped = switch (to) {
                .host => if (buffer.mapHostPages(self.ctx, b.buf, at, size)) |_| true else |_| false,
                .device => if (buffer.mapPages(self.ctx, b.buf, at, size)) true else |_| false,
            };
            // Without the memory the rows go back to what they had. Without
            // that too, nothing is behind these addresses any more.
            if (!mapped) switch (to) {
                .host => try buffer.mapPages(self.ctx, b.buf, at, size),
                .device => _ = try buffer.mapHostPages(self.ctx, b.buf, at, size),
            };
            var in = try command.beginCommand(self.ctx);
            try self.copyRangeDispatch(&in, stage, 0, b.buf, at / f4, n);
            in.commitAndWait();
            self.drainPending();
            try self.checkExecution();
            if (!mapped) return error.KvCacheDoesNotFit;
        }
        pool.moved(span.slot, if (to == .host) span.from else span.to);
        self.farRowsChanged(span.slot);
    }

    /// Bring K/V rows of `slot` back to the device before it reads a prompt:
    /// all that find room, and up to `slot_exchanges` steps in the place of
    /// rows that wait.
    fn fetchSlotRows(self: *ForwardCuda, slot: u32) !void {
        const pool = self.slotPool() orelse return;
        var work: SlotMoves = .{};
        while (pool.back(slot, slotHostRoom())) |action| {
            if (action == .spill and work.to_host >= slot_exchanges * paged_rows.step) break;
            try self.moveSlots(pool, slot, action, &work);
        }
        try self.holdStage();
        work.report(slot, pool);
    }

    /// Point the ordinary decode state at `slot`'s regions.
    fn installQ4Slot(self: *ForwardCuda, slot: u32) void {
        const s = self.q4_slots.?;
        const q4 = &self.q4.?;
        const at = @as(usize, slot) * s.layers;
        for (0..s.layers) |li| {
            if (self.layer_is_attn[li]) {
                self.kv_k[li] = s.view_kv_k[at + li];
                self.kv_v[li] = s.view_kv_v[at + li];
            } else {
                self.ssm_state[li] = s.view_ssm_state[at + li];
                self.ssm_conv_state[li] = s.view_ssm_conv[at + li];
            }
            if (q4.qsa) |*qsa| if (qsa.layers[li]) |*l| {
                l.raw = s.view_qsa_raw[at + li];
                l.pooled = s.view_qsa_pooled[at + li];
            };
        }
        @memcpy(self.conv_off[0..s.layers], s.conv_off[at..][0..s.layers]);
        if (q4.ple) |*p| {
            p.conv_state = s.view_ple_conv[slot];
            p.tokens = s.ple_tokens[@as(usize, slot) * s.ctx ..][0..s.ctx];
        }
        s.active = slot;
        self.farRowsChanged(slot);
    }

    /// Make `slot` the sequence that Qwen4's prefill and decode run on.
    /// Everything already dispatched keeps the buffers it was given.
    fn useQ4Slot(self: *ForwardCuda, slot: u32) !void {
        const s = self.q4_slots orelse {
            if (slot != 0) return error.SlotStateNotAllocated;
            return;
        };
        if (slot >= s.n) return error.SlotStateNotAllocated;
        if (slot != s.active) try self.homeQ4Slot(.keep);
        self.selectQ4Slot(slot);
        try self.settleSlotRings(slot);
    }

    /// `slot` decodes in a shared pass from `pos` on, `tokens` rows of it: its
    /// state goes into the rings unless it is there. Its ordinary state must be
    /// home (homeQ4Slot).
    fn enterSlotRings(self: *ForwardCuda, slot: u32, pos: u32) !void {
        const s = self.q4_slots.?;
        const rings = if (s.rings) |*r| r else return;
        // As the ordinary state would, it goes on from whatever it holds.
        if (rings.slot[slot].on and rings.slot[slot].next != pos) try self.settleSlotRings(slot);
        if (rings.slot[slot].on) return;
        rings.slot[slot] = slot_rings.Ring.begin(pos);
        @memset(rings.base[@as(usize, slot) * s.layers ..][0..s.layers], pos);
    }

    /// Give `slot` its ordinary recurrent state back, for whatever reads it:
    /// the tokens it lags behind and the convolution's last inputs
    /// (ssm_slot_rows_home). Returns after recording.
    fn settleSlotRings(self: *ForwardCuda, slot: u32) !void {
        const s = self.q4_slots orelse return;
        const rings = if (s.rings) |*r| r else return;
        const ring = &rings.slot[slot];
        if (!ring.on) return;
        const d = self.d;
        const at = @as(usize, slot) * s.layers;
        if (ring.next != ring.enter) {
            var cmd = try command.beginCommand(self.ctx);
            for (0..s.layers) |li| {
                if (self.layer_is_attn[li]) continue;
                const off = if (slot == s.active) &self.conv_off[li] else &s.conv_off[at + li];
                const taps = ring.home(ring.next, off.*);
                const push = SsmSlotHomePush{ .conv_channels = d.conv_channels, .n_group = d.n_group, .pos = ring.next, .n_replay = ring.next - rings.base[at + li], .home_taps = taps.taps, .home_first = taps.first };
                cmd.dispatch(&self.pipes.ssm_slot_rows_home, .{ d.n_group, 1, 1 }, .{ 512, 1, 1 }, &.{ &s.view_ssm_state[at + li], &s.view_ssm_conv[at + li], &rings.view_conv[at + li], &rings.view_vec[at + li] }, &push, @sizeOf(SsmSlotHomePush), 0);
                off.* = 0;
            }
            self.submit(cmd);
        }
        ring.on = false;
    }

    /// Forget what `slot` has in the rings: its state is of no further use.
    fn dropSlotRings(self: *ForwardCuda, slot: u32) void {
        const s = self.q4_slots orelse return;
        if (s.rings) |*rings| rings.slot[slot].on = false;
    }

    /// Give the active slot its own regions back. A drafting cycle trades the
    /// live recurrent state with MtpState's buffers (a verify scans into the
    /// other of two, a rejection takes over a history row), which is fine
    /// until something reads the regions (`q4PassBegin`) or another slot
    /// becomes the active one. `.keep` copies what lives elsewhere; `.drop` is
    /// for a state no longer needed. Returns after recording.
    fn homeQ4Slot(self: *ForwardCuda, state: enum { keep, drop }) !void {
        const s = self.q4_slots orelse return;
        const m = if (self.mtp) |*m| m else return;
        if (state == .keep) try self.settleSsmRollback() else self.dropSsmRollback();
        const at = @as(usize, s.active) * s.layers;
        const own_rec = s.view_ssm_state[at..][0..self.d.n_layers];
        const own_conv = s.view_ssm_conv[at..][0..self.d.n_layers];
        const away = for (self.layer_is_attn[0..self.d.n_layers], 0..) |attn, li| {
            if (!attn and (self.ssm_state[li].handle != own_rec[li].handle or self.ssm_conv_state[li].handle != own_conv[li].handle)) break true;
        } else false;
        if (!away) return;
        var cmd = try command.beginCommand(self.ctx);
        // What was copied before an error is where its handle says.
        defer self.submit(cmd);
        for (self.layer_is_attn[0..self.d.n_layers], 0..) |attn, li| {
            if (attn) continue;
            if (self.ssm_state[li].handle != own_rec[li].handle) {
                const home = m.recurrentHolding(li, own_rec[li].handle) orelse return error.SlotStateLost;
                if (state == .keep) self.copyDispatch(&cmd, &self.ssm_state[li], home, self.d.ssm_state_len);
                std.mem.swap(CudaBuffer, &self.ssm_state[li], home);
            }
            if (self.ssm_conv_state[li].handle != own_conv[li].handle) {
                const home = m.convHolding(li, own_conv[li].handle) orelse return error.SlotStateLost;
                if (state == .keep) self.copyDispatch(&cmd, &self.ssm_conv_state[li], home, self.d.conv_state_len);
                std.mem.swap(CudaBuffer, &self.ssm_conv_state[li], home);
            }
        }
    }

    /// `useQ4Slot` for a slot already checked to exist.
    fn selectQ4Slot(self: *ForwardCuda, slot: u32) void {
        const s = self.q4_slots.?;
        std.debug.assert(slot < s.n);
        if (slot == s.active) return;
        @memcpy(s.conv_off[@as(usize, s.active) * s.layers ..][0..s.layers], self.conv_off[0..s.layers]);
        self.installQ4Slot(slot);
    }

    /// Free Qwen4's multi-slot state, from deinit only. The ordinary state
    /// held views of it, which are dropped here so its own release frees
    /// nothing twice.
    fn releaseQ4Slots(self: *ForwardCuda) void {
        const s = self.q4_slots orelse return;
        const q4 = &self.q4.?;
        // MtpState frees what it owns, which the live state may hold now.
        self.homeQ4Slot(.drop) catch |err| log.err("a request slot's state buffers are not where a drafting cycle leaves them ({s})", .{@errorName(err)});
        for (0..s.layers) |li| {
            if (self.layer_is_attn[li]) {
                self.kv_k[li] = std.mem.zeroes(CudaBuffer);
                self.kv_v[li] = std.mem.zeroes(CudaBuffer);
            } else {
                self.ssm_state[li] = std.mem.zeroes(CudaBuffer);
                self.ssm_conv_state[li] = std.mem.zeroes(CudaBuffer);
            }
            if (q4.qsa) |*qsa| if (qsa.layers[li]) |*l| {
                l.raw = std.mem.zeroes(CudaBuffer);
                l.pooled = std.mem.zeroes(CudaBuffer);
            };
        }
        if (q4.ple) |*p| {
            p.conv_state = std.mem.zeroes(CudaBuffer);
            if (s.ple_tokens_own) |own| p.tokens = own;
        }
        s.deinit(self.allocator);
        self.allocator.destroy(s);
        self.q4_slots = null;
    }

    /// Effort 28 increment 4 (qwen serving): zero a REUSED slot's SSM conv ring +
    /// recurrent state so a new request prefilling from pos=0 into this slot starts
    /// from clean state. The serving engine reuses slots across requests
    /// (nslots < concurrent clients) and qwen's SSM state is ACCUMULATED (not
    /// position-indexed), so without this a reused slot inherits the prior request's
    /// recurrent state → corruption. The attention slot KV needs NO reset (it is
    /// position-indexed and overwritten on prefill; reads never reach beyond the
    /// current sequence's positions — same reason gemma's slot KV reuses cleanly).
    /// No-op if slot state is unallocated. Call on ADMIT, before per-token prefill.
    pub fn resetSlot(self: *ForwardCuda, slot: u32) !void {
        if (self.q4 != null) {
            // Clears the active state, so point it at the slot first.
            if (self.q4_slots) |s| if (slot < s.n) {
                if (s.active == slot) try self.homeQ4Slot(.drop);
                self.dropSlotRings(slot);
            };
            try self.useQ4Slot(slot);
            return self.resetState();
        }
        try self.settleSsmRollback();
        try self.checkExecution();
        // Level Zero: decode's packed-Q8 matvecs need the batch scratch, which
        // only a batched prefill allocates, and short server prompts prefill
        // per token. The F32-activation matvecs they fall back to ran at about
        // half speed on the Arc Pro B70 (Qwen 3.5 9B server decode 52 vs 80
        // tok/s), so allocate it here. Without the memory, decode stays F32.
        if (is_level_zero and self.batch == null) {
            if (self.ensureBatch(1)) |_| {} else |err| log.warn("Level Zero: no memory for decode's packed-Q8 scratch ({s}); decode uses the slower F32-activation matvecs", .{@errorName(err)});
        }
        self.slot_decode_q8_allowed = prefill_policy.useSlotDecodeQ8(false, self.slotPrefillOptions());
        const cc = self.ssm_conv_slots orelse return;
        const ss = self.ssm_state_slots orelse return;
        const d = self.d;
        const f4 = @sizeOf(f32);
        std.debug.assert(slot < self.n_slots);
        var L: u32 = 0;
        while (L < d.n_layers) : (L += 1) {
            if (self.layer_is_attn[L]) continue; // attn KV is position-overwritten
            var convst = try buffer.aliasBuffer(&cc[L], self.slotConvOffsetBytes(slot), d.conv_state_len * f4);
            defer buffer.freeBuffer(&convst);
            try zeroBuffer(self.allocator, self.ctx, &convst, d.conv_state_len);
            var recst = try buffer.aliasBuffer(&ss[L], self.slotStateOffsetBytes(slot), d.ssm_state_len * f4);
            defer buffer.freeBuffer(&recst);
            try zeroBuffer(self.allocator, self.ctx, &recst, d.ssm_state_len);
        }
    }

    /// Upload distinct data into two device regions of `buf` and read both back to
    /// prove they do NOT alias (the slot-offset arithmetic carves non-overlapping
    /// per-sequence regions). Returns false if either write clobbered the other.
    fn nonOverlapCheck(self: *ForwardCuda, buf: *CudaBuffer, off_a: usize, off_b: usize, n: u32) !bool {
        const ctx = self.ctx;
        const f4 = @sizeOf(f32);
        const a = try self.allocator.alloc(f32, n);
        defer self.allocator.free(a);
        const b = try self.allocator.alloc(f32, n);
        defer self.allocator.free(b);
        const rd = try self.allocator.alloc(f32, n);
        defer self.allocator.free(rd);
        for (a, 0..) |*v, i| v.* = 7.5 + @as(f32, @floatFromInt(i));
        @memset(b, -3.0);
        var va = try buffer.aliasBuffer(buf, off_a, n * f4);
        defer buffer.freeBuffer(&va);
        var vb = try buffer.aliasBuffer(buf, off_b, n * f4);
        defer buffer.freeBuffer(&vb);
        buffer.upload(ctx, &vb, std.mem.sliceAsBytes(b));
        buffer.upload(ctx, &va, std.mem.sliceAsBytes(a));
        buffer.download(ctx, &va, std.mem.sliceAsBytes(rd));
        for (a, rd) |x, y| if (x != y) return false;
        buffer.download(ctx, &vb, std.mem.sliceAsBytes(rd));
        for (b, rd) |x, y| if (x != y) return false;
        return true;
    }

    /// Sub-step 4a plumbing smoke: prove the slot-offset arithmetic round-trips and
    /// that distinct slots map to NON-overlapping device regions for BOTH the
    /// attention KV and the SSM conv + recurrent state. Requires allocSlotState
    /// with n_slots >= 2 (so slot 0 and slot n_slots-1 differ). Returns true on
    /// success.
    pub fn slotStateSmoke(self: *ForwardCuda) !bool {
        try self.settleSsmRollback();
        if (self.kv_k_slots == null or self.n_slots < 2 or self.slot_ctx == 0) return error.SlotStateNotAllocated;
        const d = self.d;
        var attn_l: ?u32 = null;
        var ssm_l: ?u32 = null;
        for (0..d.n_layers) |li| {
            const L: u32 = @intCast(li);
            if (self.layer_is_attn[L]) {
                if (attn_l == null) attn_l = L;
            } else if (ssm_l == null) ssm_l = L;
        }
        // Attn KV: slot 0 / pos 0 vs the last slot / last position.
        if (attn_l) |L| {
            const ks = &self.kv_k_slots.?[L];
            const off_a = self.slotKvOffsetBytes(0, 0);
            const off_b = self.slotKvOffsetBytes(self.n_slots - 1, self.slot_ctx - 1);
            if (!try self.nonOverlapCheck(ks, off_a, off_b, d.kv_dim)) return false;
        }
        // SSM conv + recurrent: slot 0 vs the last slot.
        if (ssm_l) |L| {
            const cs = &self.ssm_conv_slots.?[L];
            if (!try self.nonOverlapCheck(cs, self.slotConvOffsetBytes(0), self.slotConvOffsetBytes(self.n_slots - 1), d.conv_state_len)) return false;
            const ss = &self.ssm_state_slots.?[L];
            if (!try self.nonOverlapCheck(ss, self.slotStateOffsetBytes(0), self.slotStateOffsetBytes(self.n_slots - 1), d.ssm_state_len)) return false;
        }
        return true;
    }

    /// Reset the single-sequence recurrent state to a fresh-process start:
    /// zero every ssm layer's conv ring + recurrent state (and Qwen4's PLE
    /// convolution history) and clear the per-layer conv offset. The attention
    /// KV cache needs no reset: it is position-indexed and each sequence
    /// overwrites from pos 0, reading only what it wrote. The server calls it
    /// before each request without a reusable prefix; the batch harness, to
    /// make its serial reference single-sequence. The zeroing is queued, not
    /// waited for: every later dispatch, upload and download (synchronous on
    /// the same stream) runs after it, and nothing reads these buffers on the
    /// host.
    pub fn resetState(self: *ForwardCuda) !void {
        try self.checkExecution();
        // The live state is zeroed below: a replay still owed to it is moot.
        self.dropSsmRollback();
        self.own_rows = 0;
        self.unprimeMtp();
        const d = self.d;
        // Zero the recurrent state on the stream: the next prefill or decode
        // is ordered after it. Host zeroing with synchronous uploads took
        // 12 ms per request for Qwen4's 60 MB.
        var cmd = try command.beginCommand(self.ctx);
        // Eight layers' conv and recurrent states per launch: a launch per
        // buffer cost Qwen4 60 launches (~0.4 ms of a short prompt's TTFT).
        // ZINC_STATE_ZERO_MANY=0 keeps one zero_vec per buffer.
        const many = d.conv_state_len % 4 == 0 and d.ssm_state_len % 4 == 0 and envFlag("ZINC_STATE_ZERO_MANY", true);
        var group: [16]*const CudaBuffer = undefined;
        var n_group: u32 = 0;
        for (0..d.n_layers) |li| {
            const L: u32 = @intCast(li);
            self.conv_off[li] = 0;
            if (self.layer_is_attn[L]) continue;
            if (!many) {
                self.zeroDevice(&cmd, &self.ssm_conv_state[li], d.conv_state_len);
                self.zeroDevice(&cmd, &self.ssm_state[li], d.ssm_state_len);
                continue;
            }
            group[n_group] = &self.ssm_conv_state[li];
            group[n_group + 1] = &self.ssm_state[li];
            n_group += 2;
            if (n_group == group.len) {
                self.zeroManyDispatch(&cmd, &group, n_group, d.conv_state_len, d.ssm_state_len);
                n_group = 0;
            }
        }
        if (n_group > 0) self.zeroManyDispatch(&cmd, &group, n_group, d.conv_state_len, d.ssm_state_len);
        if (self.q4) |*state| if (state.ple) |*p| self.zeroDevice(&cmd, &p.conv_state, p.conv_state_len);
        self.submit(cmd);
    }

    /// Zero the first `count` buffers of `group`: even entries hold `n_even`
    /// floats, odd ones `n_odd` (both multiples of 4). Unused slots repeat
    /// the first buffer; the kernel never touches them.
    fn zeroManyDispatch(self: *ForwardCuda, cmd: *command.CudaCommand, group: *[16]*const CudaBuffer, count: u32, n_even: u32, n_odd: u32) void {
        if (count == 0) return;
        for (count..group.len) |i| group[i] = group[0];
        const zp = ZeroManyPush{ .n_even = n_even, .n_odd = n_odd, .count = count };
        const blocks = @min(ceilDiv(@max(n_even, n_odd) / 4, 256), 1024);
        cmd.dispatch(&self.pipes.zero_vec_many, .{ blocks, count, 1 }, .{ 256, 1, 1 }, group, &zp, @sizeOf(ZeroManyPush), 0);
    }

    fn zeroDevice(self: *ForwardCuda, cmd: *command.CudaCommand, buf: *const CudaBuffer, n: u32) void {
        const zp = ZeroPush{ .N = n };
        cmd.dispatch(&self.pipes.zero_vec, .{ ceilDiv(n, 256), 1, 1 }, .{ 256, 1, 1 }, &.{buf}, &zp, @sizeOf(ZeroPush), 0);
    }

    /// Choose where the launches from here on go: with `on`, for a decode
    /// pass, through the ROCm shim's own queue, where a launch costs the GPU
    /// less than on HIP's stream (rocm_direct_launches). Prefill needs that
    /// stream for hipBLAS. The same kernels run in the same order on both.
    fn directLaunches(self: *ForwardCuda, on: bool) void {
        if (comptime !is_rocm or is_level_zero) return;
        if (self.use_direct_launches) _ = shim.rocm_direct_launches(self.ctx, @intFromBool(on));
    }

    pub fn checkExecution(self: *const ForwardCuda) !void {
        if (shim.cuda_execution_failed(self.ctx) != 0) return error.GpuExecutionFailed;
    }

    /// Run one greedy decode step for `token` at sequence position `pos`,
    /// returning the argmax token id. v0: embed → final rms_norm → LM head →
    /// argmax (layers are gated by `run_layers`).
    pub fn decodeStep(self: *ForwardCuda, token: u32, pos: u32, run_layers: bool) !u32 {
        const ctx = self.ctx;
        try self.settleSsmRollback();

        // EMBED. GPU path (Q4_K token_embd): stage the token id into the tiny pinned
        // host_tok_in and dequant its row on-GPU into `hidden` (no per-token CPU
        // dequant; H2D shrinks from a full n_embd row to 4 bytes). CPU fallback:
        // dequant the row into the pinned host_embed and upload it.
        const sampler = self.activeSampler();
        const use_graph = run_layers and self.graph != null and sampler == null;
        self.directLaunches(!use_graph and self.q4 != null);
        if (self.embed_gpu) {
            self.host_tok_in[0] = token;
        } else {
            self.model.dequantEmbeddingRow(token, self.host_embed);
            // Non-graph path uploads (sync) here. The graph path defers the H2D into
            // decodeStepGraph so it is CAPTURED as the graph's first node — pinned.
            // Qwen4 copies asynchronously: the step ends in a stream sync before
            // the pinned sources are written again.
            if (!use_graph) {
                if (self.q4 != null) buffer.uploadAsync(ctx, &self.hidden, std.mem.sliceAsBytes(self.host_embed)) else buffer.upload(ctx, &self.hidden, std.mem.sliceAsBytes(self.host_embed));
            }
        }
        if (self.q4) |*state| if (run_layers) {
            try state.stagePle(self.model, &state.one, &.{token}, pos);
            if (!use_graph) state.uploadPle(ctx, &state.one, 1, true);
        };

        // TAIL tensors (resolved up-front so the graph and async paths share them).
        // Qwen4 has no output norm: the final hyper-connection mixer replaces it.
        const out_norm = self.model.get("output_norm.weight") orelse self.model.get("output_hc_norm.weight") orelse return error.MissingTensor;
        const lm_head = self.model.get("output.weight") orelse return error.MissingTensor;

        // CUDA-graph replay path: capture the full dense per-step chain (embed +
        // layers + tail + argmax D2H) and launch it as one graph. Bit-identical
        // to the async chain (same kernels, same order, same single stream).
        if (use_graph) {
            return try self.decodeStepGraph(pos, &out_norm.gpu_buffer, &lm_head.gpu_buffer, lm_head.info.type_);
        }

        // Non-graph GPU embed: tiny token H2D, then the embed dispatch leads the
        // stream (ordered before the layer ops; drained by the tail commitAndWait).
        if (self.embed_gpu) {
            buffer.upload(ctx, &self.tok_in_buf, std.mem.sliceAsBytes(self.host_tok_in));
            try self.recordEmbed();
        }

        if (run_layers) try self.decodeLayers(pos);

        // TAIL: final rms_norm → LM head → argmax (or the sampler's draw).
        var cmd = try command.beginCommand(ctx);
        if (sampler != null) {
            // activeSampler implies Qwen4 with the head's copy.
            self.q4.?.mixDispatch(self, &cmd, &self.q4.?.one, 1, 0, .head, &self.norm_buf, &self.hidden);
            try self.headSampleDispatch(&cmd, sampler.?, &self.norm_buf, &self.logits_buf, 1, 0);
            self.queueSampleReadback(1);
        } else self.tailDispatch(&cmd, &out_norm.gpu_buffer, &lm_head.gpu_buffer, lm_head.info.type_);
        // Qwen4: the token comes back in this wait. Its copy into the pinned
        // host_tok is queued behind the tail, so no second copy and stream
        // sync follow the wait (on the R9700: 32 us less host time after the
        // wait, ~22 us more wait, ~18 us a token net).
        const one_sync = sampler == null and self.q4 != null and self.use_tok_one_sync;
        if (one_sync) buffer.downloadAsync(ctx, &self.argmax_buf, std.mem.sliceAsBytes(self.host_tok[0..1]));
        cmd.commitAndWait(); // drains the whole stream incl. the async layer ops
        self.drainPending(); // free the stashed async commands (completion guaranteed)

        if (sampler) |s| {
            var sampled: [1]u32 = undefined;
            try self.sampleRows(s, &self.norm_buf, 1, &.{}, &sampled);
            try self.checkExecution();
            return sampled[0];
        }
        var tok: u32 = 0;
        if (one_sync) tok = self.host_tok[0] else buffer.download(ctx, &self.argmax_buf, std.mem.asBytes(&tok));
        try self.checkExecution();
        if (self.q4 != null and self.hasHeadCopy() and logitsHashOn())
            self.logLogitsHash(&self.norm_buf, &self.logits_buf, pos, if (self.q4_slots) |qs| qs.active else 0, 1, tok);
        return tok;
    }

    /// Prefill helper: run every layer (build the KV cache) but SKIP the tail
    /// rms_norm + LM head + argmax. A prompt-internal token's logits are never
    /// used — only the final prompt token's argmax seeds generation — so the
    /// (vocab x n_embd) head matvec is pure waste on T-1 of the T prompt tokens.
    /// It is a large share for the MoE models, whose active per-token forward is
    /// small next to the full-vocab head. The async layer ops are drained here
    /// (waitPending) so the ring is freed each token; bit-identical generation.
    pub fn prefillStep(self: *ForwardCuda, token: u32, pos: u32) !void {
        const ctx = self.ctx;
        if (isPicture(token)) return error.PicturesUnavailable; // only prefillBatched has their rows
        try self.settleSsmRollback();
        self.model.dequantEmbeddingRow(token, self.host_embed);
        buffer.upload(ctx, &self.hidden, std.mem.sliceAsBytes(self.host_embed));
        if (self.q4) |*state| {
            try state.stagePle(self.model, &state.one, &.{token}, pos);
            state.uploadPle(ctx, &state.one, 1, false);
        }
        try self.decodeLayers(pos);
        self.waitPending(); // drain the async layer ops; no logits for prompt-internal tokens
        try self.checkExecution();
    }

    pub fn prefillBatched(self: *ForwardCuda, tokens: []const u32) !u32 {
        if (tokens.len == 0 or tokens.len > self.max_ctx) return error.InvalidPromptLength;
        // Decode turns its tokens as text, and with them the indexer block
        // that the first one completes.
        if (self.pictures) |*p| if (!p.endsInText(self.activeSlot(), @intCast(tokens.len))) return error.PictureAtPromptEnd;
        self.directLaunches(false);
        try self.settleSsmRollback();
        self.slot_decode_q8_allowed = true;
        var stopped = false;
        errdefer if (!stopped) if (self.promptCacheSlot().*) |*cache| {
            cache.valid = false;
        };
        self.unprimeMtp();
        // Bound activations independently of the KV capacity. Chunk boundaries
        // retain SSM/conv state and use absolute RoPE/KV/causal positions.
        // Here rather than at the end of init: nothing inserts into the F16
        // weight cache before the first prefill, and the server allocates the
        // MTP state (mtpPrepare) after init, so its memory comes first as before.
        try self.reserveRuntimeScratch();
        const requested = @max(@as(u32, 1), envU32("ZINC_PREFILL_CHUNK", if (self.q4 != null) qwen4_prefill_chunk else native_memory_estimate.hybrid_prefill_chunk));
        const chunk: usize = if (self.host_chunk != 0)
            self.host_chunk
        else if (self.q4 != null)
            // Fitted once, before the first prefill (reserveRuntimeScratch).
            self.q4_chunk
        else
            requested;
        const prime_chunks = tokens.len > chunk and self.mtpEnabled() and !self.force_block_ssm;
        // A served conversation resends its history every turn: an agent loop
        // otherwise prefills the whole of it again for each tool result. A
        // one-slot server checkpoints it, and so does each of Qwen4's slots.
        const cache_on = (self.n_slots == 1 or self.q4_slots != null) and self.promptCacheOn();
        if (cache_on) self.recallPrompt(tokens, prime_chunks);
        self.last_prefill_cached = if (cache_on) try self.restorePromptPrefix(tokens, prime_chunks) else 0;
        self.own_rows = @intCast(self.last_prefill_cached);
        // This prompt needs no rows past its own: after a longer conversation
        // the experts, the system or other request slots get their memory back.
        if (self.slotPool()) |pool| {
            const slot = self.q4_slots.?.active;
            pool.used[slot] = self.own_rows;
            const rows = self.promptRows(tokens.len);
            if (self.expert_slots != null) self.giveUnusedRows(pool, slot, rows);
            try self.holdSlot(slot, rows);
            try self.fetchSlotRows(slot);
        } else try self.setRows(self.promptRows(tokens.len));
        self.claimRows(@intCast(tokens.len));
        // Leave the changing assistant/template suffix outside the checkpoint.
        // Fixed chunk boundaries preserve the uncached operation order exactly.
        const checkpoint = ((tokens.len -| 64) / chunk) * chunk;
        if (self.dflash) |*df| df.startText(self.activeSlot(), tokens);
        // Prompts of one application begin alike, with its instructions and
        // tools. Where this one parts from one set aside, the next may too.
        const shared: usize = if (self.prompts) |*store| store.commonPrefix(tokens) / chunk * chunk else 0;
        const share = shared > self.last_prefill_cached and shared < checkpoint;
        var next: u32 = 0;
        var start: usize = self.last_prefill_cached;
        // A prompt that lost its checkpoint while it paused is read to its end.
        var may_pause = cache_on and (if (self.prefill_check) |check| self.last_prefill_cached >= check.paused_at else false);
        while (start < tokens.len) {
            if (start > self.last_prefill_cached) if (self.prefill_check) |check| switch (check.ask(check.context)) {
                .go_on => {},
                .give_up => {
                    // What was read serves the client's next try.
                    if (cache_on and start != checkpoint) self.checkpointPrompt(tokens[0..start]) catch {};
                    log.info("Stopped reading a prompt after {d} of {d} tokens", .{ start, tokens.len });
                    stopped = true;
                    return error.PromptStopped;
                },
                .pause => if (may_pause) {
                    // Fails only if the device has (checkpointPrompt). Without
                    // memory for the checkpoint the prompt is read on.
                    if (start != checkpoint) try self.checkpointPrompt(tokens[0..start]);
                    may_pause = self.promptContinues(tokens, prime_chunks) == start;
                    if (may_pause) {
                        self.prefill_paused_at = start;
                        stopped = true;
                        return error.PromptPaused;
                    }
                },
            };
            const span = self.spanChunks((if (share and start < shared) shared else tokens.len) - start, chunk);
            if (comptime is_rocm and !is_level_zero) if (span > 1) {
                const end = @min(tokens.len, start + span * chunk);
                try self.readPictures(@intCast(start), @intCast(end));
                if (self.dflash) |*df| df.openPrompt(self.activeSlot(), @intCast(start), @intCast(end - start), @intCast(tokens.len));
                next = try self.prefillSpan(tokens, start, end - start, chunk, if (cache_on and checkpoint > start and checkpoint <= end and (checkpoint - start) % chunk == 0) checkpoint - start else 0, prime_chunks);
                if (share and end == shared) {
                    try self.checkpointPrompt(tokens[0..end]);
                    try self.sharePrompt();
                }
                start = end;
                continue;
            };
            const end = @min(tokens.len, start + chunk);
            try self.readPictures(@intCast(start), @intCast(end));
            if (self.dflash) |*df| df.openPrompt(self.activeSlot(), @intCast(start), @intCast(end - start), @intCast(tokens.len));
            next = try self.prefillBatchedRange(tokens[start..end], @intCast(start), end == tokens.len);
            if (prime_chunks) {
                _ = try self.mtpPrimeRange(tokens[start..end], @intCast(start));
                self.mtp_prefill_tokens = end;
            }
            if (cache_on and (end == checkpoint or (share and end == shared))) {
                try self.checkpointPrompt(tokens[0..end]);
                if (end != checkpoint) try self.sharePrompt();
            }
            start = end;
        }
        return next;
    }

    // ---- pictures (Qwen4) ---------------------------------------------------

    /// Only the ROCm module has the kernels for them.
    const reads_pictures = is_rocm and !is_level_zero;

    /// Why Qwen4 reads no pictures, or null if it does.
    pub fn picturesUnavailableReason(self: *const ForwardCuda) ?[]const u8 {
        const p = if (self.pictures) |*p| p else return "Qwen4 reads pictures only with ZINC's ROCm build.";
        if (p.path != null) return null;
        return "Qwen4's picture encoder is not installed. `zinc model pull qwen4-35b-a3b-q4k-m` adds it to the managed model; for other files, ZINC_VISION_FILE names it.";
    }

    /// `slot` reads another prompt next, with these pictures in it. The
    /// positions behind them stay with the slot as long as it goes on with the
    /// text; the pictures themselves are needed until `closePictures`.
    pub fn openPictures(self: *ForwardCuda, slot: u32, of_prompt: []const qwen4_pictures.Picture) !void {
        const p = if (self.pictures) |*p| p else return if (of_prompt.len > 0) error.PicturesUnavailable else {};
        try p.open(slot, of_prompt);
        if (self.q4.?.ple) |*ple| ple.picture = p.token;
    }

    /// The prompt in `slot` is read, or given up.
    pub fn closePictures(self: *ForwardCuda, slot: u32) void {
        if (self.pictures) |*p| p.close(slot);
    }

    /// What a picture's tokens are where the model looks at words.
    fn pictureToken(self: *const ForwardCuda) u32 {
        return if (self.pictures) |*p| p.token else 0;
    }

    /// Have the rows of the pictures in the prompt from place `from` up to `end`.
    /// Between two chunks of a prompt nothing is in their scratch memory: on a
    /// full card, a large picture takes that, and then the weight cache's.
    fn readPictures(self: *ForwardCuda, from: u32, end: u32) !void {
        if (comptime !reads_pictures) return;
        const p = if (self.pictures) |*p| p else return;
        const slot = self.activeSlot();
        if (!p.missing(slot, from, end)) return;
        self.waitPending();
        defer _ = shim.rocm_direct_launches(self.ctx, 0); // the encoder's go to the shim's own queue
        var tries: u32 = 0;
        while (true) : (tries += 1) {
            p.encode(slot, from, end) catch |err| {
                if (err != error.CudaBufferAllocFailed) return err;
                if (tries == 0) {
                    self.freeBatch();
                    self.q4.?.freeBatchScratch();
                } else if (tries > 1 or !self.evictWeightCache()) return err;
                continue;
            };
            break;
        }
        try self.checkExecution();
    }

    /// Have the positions of the places from `base` up to `end` where the
    /// kernels for pictures read them, if pictures are among them.
    fn stageTurns(self: *ForwardCuda, base: u32, end: u32) !void {
        const p = if (self.pictures) |*p| p else return;
        const slot = self.activeSlot();
        if (!p.needsStage(slot, base, end)) return;
        self.waitPending(); // launches before this may read what it replaces
        try p.stage(slot, base, end);
    }

    /// The request slot whose text prefill and decode go on with.
    fn activeSlot(self: *const ForwardCuda) u32 {
        return if (self.q4_slots) |s| s.active else 0;
    }

    /// What the rotary position of the token at `pos` in `slot`'s text is ahead
    /// of it (Turn.shift).
    fn shiftAt(self: *const ForwardCuda, slot: u32, pos: u32) u32 {
        return if (self.pictures) |*p| p.shiftAt(slot, pos) else 0;
    }

    /// How the token that decode runs at `pos` is turned.
    fn ropeAt(self: *const ForwardCuda, pos: u32) qwen4_cuda.Rope {
        return .{ .inv_freq = &self.inv_freq, .dim = self.d.rope_dim, .turn = .{ .shift = self.shiftAt(self.activeSlot(), pos) } };
    }

    /// How the `T` tokens from `base` on are turned, of which some may be
    /// pictures' (stageTurns).
    fn ropeOver(self: *const ForwardCuda, base: u32, T: u32) !qwen4_cuda.Rope {
        return .{ .inv_freq = &self.inv_freq, .dim = self.d.rope_dim, .turn = if (self.pictures) |*p| try p.turn(self.activeSlot(), base, base + T) else .{} };
    }

    /// Whether a prompt leaves a checkpoint, from which the conversation's next
    /// turn goes on. ZINC_PROMPT_CACHE=0 reads every prompt in full, and =1
    /// checkpoints also on CUDA and where only the reduced-memory placement
    /// fits the card, which leaves no room for one.
    fn promptCacheOn(self: *const ForwardCuda) bool {
        return envFlag("ZINC_PROMPT_CACHE", self.q4 != null or (is_rocm and !is_level_zero and !self.model.placement.host_embeddings));
    }

    /// Keep prompts that lose the cache to another request, in as much system
    /// memory as prompt_memory.budget says.
    fn keepPrompts(self: *ForwardCuda) !void {
        if (comptime !is_rocm or is_level_zero) return;
        if (self.prompts != null or !self.promptCacheOn()) return;
        const piece = try self.promptPieceBytes();
        const budget = prompt_memory.budget(piece, self.max_ctx);
        if (budget == 0) return;
        self.prompts = .{ .allocator = self.allocator, .budget = budget, .segment_bytes = piece };
        log.info("Prompt cache: prompts that lose the KV cache to another request keep up to {d} MiB of system memory", .{budget >> 20});
    }

    fn freePrompts(self: *ForwardCuda) void {
        if (self.prompts) |*store| store.deinit(.{ .fwd = self });
        self.prompts = null;
    }

    /// The current sequence is about to write cache rows up to `end`: none of
    /// them may stay the only copy of a prompt set aside.
    fn claimRows(self: *ForwardCuda, end: u32) void {
        if (end <= self.own_rows) return;
        const store = if (self.prompts) |*s| s else return;
        const reach = @min(self.max_ctx, std.mem.alignForward(u32, end, prompt_store.segment_rows));
        const before = store.copied;
        const from = self.own_rows;
        self.own_rows = reach;
        var timer: ?host_io.Timer = host_io.Timer.start() catch null;
        store.protect(.{ .fwd = self }, from, reach);
        if (store.copied > before) log.info("Prompt cache: copied the rows of {d} tokens to system memory in {d:.1} ms; it holds {d} MiB", .{
            store.copied - before, if (timer) |*t| @as(f64, @floatFromInt(t.read())) / std.time.ns_per_ms else 0, store.held / (1024 * 1024),
        });
    }

    /// Memory a PromptStore piece takes (movePromptRows).
    fn promptPieceBytes(self: *const ForwardCuda) !usize {
        const rows = prompt_store.segment_rows;
        var bytes: usize = 0;
        for (self.layer_is_attn, 0..) |attn, li| if (attn) {
            bytes += 2 * rows * try self.kv_format.rowBytes(self.d.kv_dim);
            if (self.indexKeys(li)) |keys| bytes += rows / keys.per * keys.bytes;
        };
        return std.mem.alignForward(usize, bytes, buffer.map_page);
    }

    /// Layer `li`'s pooled index keys, one for every `per` positions.
    fn indexKeys(self: *const ForwardCuda, li: usize) ?struct { buf: *const CudaBuffer, per: u32, bytes: usize } {
        const st = if (self.q4) |*st| st else return null;
        const qsa = if (st.qsa) |*qsa| qsa else return null;
        if (li >= qsa.layers.len) return null;
        const keys = if (qsa.layers[li]) |*l| &l.pooled else return null;
        return .{ .buf = keys, .per = qsa.kpool, .bytes = @as(usize, qsa.dim) * 2 };
    }

    /// Copy `count` cache rows from row `first` on, all in one piece, between
    /// the device and a PromptStore piece: each attention layer's K and V, and
    /// the index keys of their blocks. By a kernel, since HIP copies no range
    /// that several rocm_map_pages back.
    fn movePromptRows(self: *ForwardCuda, piece: *const CudaBuffer, first: u32, count: u32, save: bool) !void {
        const rows = prompt_store.segment_rows;
        const row = try self.kv_format.rowBytes(self.d.kv_dim);
        const in_piece = first % rows;
        var cmd = try command.beginCommand(self.ctx);
        var at: usize = 0;
        for (self.layer_is_attn, self.kv_k, self.kv_v, 0..) |attn, *k, *v, li| {
            if (!attn) continue;
            for ([2]*const CudaBuffer{ k, v }) |cache| {
                try self.movePromptBytes(&cmd, cache, first * row, piece, at + in_piece * row, count * row, save);
                at += rows * row;
            }
            if (self.indexKeys(li)) |keys| {
                // Both ends are block ends (wholeBlocks).
                try self.movePromptBytes(&cmd, keys.buf, first / keys.per * keys.bytes, piece, at + in_piece / keys.per * keys.bytes, count / keys.per * keys.bytes, save);
                at += rows / keys.per * keys.bytes;
            }
        }
        cmd.commitAndWait();
        self.drainPending();
        try self.checkExecution();
    }

    /// `size` bytes from byte `from` of `device` to byte `to` of `host`, or
    /// back without `save`.
    fn movePromptBytes(self: *ForwardCuda, cmd: *command.CudaCommand, device: *const CudaBuffer, from: usize, host: *const CudaBuffer, to: usize, size: usize, save: bool) !void {
        const f4 = @sizeOf(f32);
        std.debug.assert(from % f4 == 0 and to % f4 == 0 and size % f4 == 0);
        if (size == 0) return;
        const n: u32 = @intCast(size / f4);
        if (save) try self.copyRangeDispatch(cmd, device, from / f4, host, to / f4, n) else try self.copyRangeDispatch(cmd, host, to / f4, device, from / f4, n);
    }

    /// Copy a checkpoint's device buffers to or from `PromptState.memory`.
    fn movePromptState(self: *ForwardCuda, cache: *const PromptCache, memory: *const CudaBuffer, save: bool) !void {
        var cmd = try command.beginCommand(self.ctx);
        var at: usize = 0;
        for (cache.deviceBuffers()) |group| for (group) |*b| {
            try self.movePromptBytes(&cmd, b, 0, memory, at, b.size, save);
            at += b.size;
        };
        cmd.commitAndWait();
        self.drainPending();
        try self.checkExecution();
    }

    /// Make the longest kept beginning of `tokens` the checkpoint that
    /// restorePromptPrefix looks at. The current prompt is set aside unless
    /// `tokens` continue it.
    fn recallPrompt(self: *ForwardCuda, tokens: []const u32, prime_mtp: bool) void {
        const store = if (self.prompts) |*s| s else return;
        const need = PromptNeed{ .primed = prime_mtp and self.dflash == null, .force_block = self.force_block_ssm };
        const here = if (self.prompt_cache) |*c| (if (need.accepts(c)) promptPrefixReuse(c, tokens) else 0) else 0;
        const wanted = store.find(tokens, need);
        if (here > 0 and (wanted == null or wanted.?.tokens.len <= here)) return;
        // Making room for the current prompt costs the oldest their place.
        if (wanted) |prompt| store.touch(prompt);
        self.setAsidePrompt();
        // So may memory for the rows of the one that comes back.
        if (store.find(tokens, need)) |prompt| if (self.paged) |*p| if (prompt.tokens.len > p.rows)
            self.setRows(@intCast(prompt.tokens.len)) catch return;
        const prompt = store.find(tokens, need) orelse return;
        const n = prompt.tokens.len;
        const saved = prompt.rows.count;
        var timer: ?host_io.Timer = host_io.Timer.start() catch null;
        const ok = if (self.bringBackPrompt(store, prompt)) true else |err| failed: {
            log.warn("A prompt set aside did not come back ({s}); reading it again", .{@errorName(err)});
            break :failed false;
        };
        store.release(.{ .fwd = self }, prompt, ok);
        if (ok) log.info("Prompt cache: {d} tokens are back, {d} of them from system memory, in {d:.1} ms", .{ n, saved, if (timer) |*t| @as(f64, @floatFromInt(t.read())) / std.time.ns_per_ms else 0 });
    }

    /// Bring `prompt`'s rows back and make it the checkpoint.
    fn bringBackPrompt(self: *ForwardCuda, store: *prompt_store.PromptStore(PromptDevice), prompt: *prompt_store.PromptStore(PromptDevice).Prompt) !void {
        try store.bringBack(.{ .fwd = self }, prompt);
        const cache = try self.ensurePromptCache();
        cache.valid = false;
        const state = &prompt.state;
        const own = try self.allocator.dupe(u32, prompt.tokens);
        self.allocator.free(cache.tokens);
        cache.tokens = own;
        try self.movePromptState(cache, &state.memory, false);
        @memcpy(cache.conv_off, state.conv_off);
        @memcpy(cache.h, state.h);
        cache.force_block = state.force_block;
        cache.mtp_primed = state.mtp_primed;
        // The PLE hashes each token with those before it.
        if (self.q4) |*st| if (st.ple) |*p| p.record(own, 0);
        cache.valid = true;
    }

    /// Keep the checkpointed prompt: another is about to take the cache. One
    /// without a checkpoint, or without memory for its state, is forgotten.
    fn setAsidePrompt(self: *ForwardCuda) void {
        self.own_rows = 0;
        const cache = if (self.prompt_cache) |*c| c else return;
        const valid = cache.valid;
        cache.valid = false;
        const store = if (self.prompts) |*s| s else return;
        const device = PromptDevice{ .fwd = self };
        if (!valid or !self.wholeBlocks(cache.tokens.len)) return store.forgetCurrent(device);
        const state = self.savePromptState(cache) catch |err| {
            log.debug("Prompt cache: no copy of a {d}-token prompt's state ({s})", .{ cache.tokens.len, @errorName(err) });
            return store.forgetCurrent(device);
        };
        const tokens = cache.tokens;
        cache.tokens = &.{};
        store.setAside(device, tokens, state) catch |err|
            log.debug("Prompt cache: a prompt was not kept ({s})", .{@errorName(err)});
    }

    /// Keep the beginning just checkpointed for other prompts that start with it.
    fn sharePrompt(self: *ForwardCuda) !void {
        const store = if (self.prompts) |*s| s else return;
        const cache = &self.prompt_cache.?;
        if (!cache.valid or !self.wholeBlocks(cache.tokens.len)) return;
        const state = self.savePromptState(cache) catch return self.checkExecution();
        store.addShared(.{ .fwd = self }, cache.tokens, state) catch return self.checkExecution();
        log.info("Prompt cache: kept the {d} tokens this prompt begins with, as another did", .{cache.tokens.len});
    }

    /// Whether `n` tokens end with a whole QSA block. The raw keys of a part
    /// of one are not kept.
    fn wholeBlocks(self: *const ForwardCuda, n: usize) bool {
        const st = if (self.q4) |*st| st else return true;
        return if (st.qsa) |*qsa| n % qsa.kpool == 0 else true;
    }

    fn savePromptState(self: *ForwardCuda, cache: *const PromptCache) !PromptState {
        const a = self.allocator;
        var bytes: usize = 0;
        for (cache.deviceBuffers()) |group| for (group) |*b| {
            bytes += b.size;
        };
        var memory = PromptDevice.alloc(.{ .fwd = self }, bytes) orelse return error.OutOfMemory;
        errdefer buffer.freeBuffer(&memory);
        try self.movePromptState(cache, &memory, true);
        const conv_off = try a.dupe(u32, cache.conv_off);
        errdefer a.free(conv_off);
        return .{ .memory = memory, .conv_off = conv_off, .h = try a.dupe(f32, cache.h), .force_block = cache.force_block, .mtp_primed = cache.mtp_primed };
    }

    /// The prompt checkpoint prefill captures and restores: the one sequence's,
    /// or with Qwen4's request slots the active slot's.
    fn promptCacheSlot(self: *ForwardCuda) *?PromptCache {
        if (self.q4_slots) |s| return &s.prompt_caches[s.active];
        return &self.prompt_cache;
    }

    fn ensurePromptCache(self: *ForwardCuda) !*PromptCache {
        return self.ensurePromptCacheIn(self.promptCacheSlot());
    }

    fn ensurePromptCacheIn(self: *ForwardCuda, target: *?PromptCache) !*PromptCache {
        if (target.*) |*cache| return cache;
        const a = self.allocator;
        const d = self.d;
        const rec = try a.alloc(CudaBuffer, d.n_layers);
        @memset(rec, std.mem.zeroes(CudaBuffer));
        errdefer {
            for (rec) |*b| buffer.freeBuffer(b);
            a.free(rec);
        }
        const conv = try a.alloc(CudaBuffer, d.n_layers);
        @memset(conv, std.mem.zeroes(CudaBuffer));
        errdefer {
            for (conv) |*b| buffer.freeBuffer(b);
            a.free(conv);
        }
        const offsets = try a.alloc(u32, self.conv_off.len);
        errdefer a.free(offsets);
        const h = try a.alloc(f32, d.n_embd);
        errdefer a.free(h);
        for (0..d.n_layers) |li| {
            if (self.layer_is_attn[li]) continue;
            rec[li] = try buffer.createBuffer(self.ctx, @as(usize, d.ssm_state_len) * @sizeOf(f32));
            conv[li] = try buffer.createBuffer(self.ctx, @as(usize, d.conv_state_len) * @sizeOf(f32));
        }
        var ple = std.mem.zeroes(CudaBuffer);
        errdefer buffer.freeBuffer(&ple);
        var pending = std.mem.zeroes(CudaBuffer);
        errdefer buffer.freeBuffer(&pending);
        if (self.q4) |*st| {
            const ple_len = st.pleStateLen();
            if (ple_len > 0) ple = try buffer.createBuffer(self.ctx, @as(usize, ple_len) * @sizeOf(f32));
            pending = try buffer.createBuffer(self.ctx, @as(usize, self.q4MtpWidth()) * @sizeOf(f32));
        }
        target.* = .{ .recurrent = rec, .conv = conv, .conv_off = offsets, .h = h, .ple = ple, .q4_pending = pending };
        return &target.*.?;
    }

    /// Copy layer `li`'s recurrent state to or from a checkpoint.
    fn copyPromptLayer(self: *ForwardCuda, cmd: *command.CudaCommand, cache: *PromptCache, li: usize, restore: bool) void {
        if (self.layer_is_attn[li]) return;
        const rec = CopyPush{ .N = self.d.ssm_state_len };
        const conv = CopyPush{ .N = self.d.conv_state_len };
        const rec_src = if (restore) &cache.recurrent[li] else &self.ssm_state[li];
        const rec_dst = if (restore) &self.ssm_state[li] else &cache.recurrent[li];
        const conv_src = if (restore) &cache.conv[li] else &self.ssm_conv_state[li];
        const conv_dst = if (restore) &self.ssm_conv_state[li] else &cache.conv[li];
        cmd.dispatch(&self.pipes.copy_f32, .{ ceilDiv(rec.N, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ rec_src, rec_dst }, &rec, @sizeOf(CopyPush), 0);
        cmd.dispatch(&self.pipes.copy_f32, .{ ceilDiv(conv.N, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ conv_src, conv_dst }, &conv, @sizeOf(CopyPush), 0);
    }

    /// Complete a checkpoint of `tokens` whose layers prefillSpan copied.
    fn finishPromptCapture(self: *ForwardCuda, cache: *PromptCache, tokens: []const u32) !void {
        const saved_tokens = try self.allocator.dupe(u32, tokens);
        cache.mtp_primed = self.mtpCheckpointable();
        if (cache.mtp_primed) {
            var cmd = try command.beginCommand(self.ctx);
            self.copyDispatch(&cmd, self.q4MtpPending(), &cache.q4_pending, self.q4MtpWidth());
            self.submit(cmd);
            @memcpy(cache.h, self.mtp.?.pending_h);
        }
        cache.force_block = self.force_block_ssm;
        self.allocator.free(cache.tokens);
        cache.tokens = saved_tokens;
        cache.valid = true;
    }

    /// `mtp`: also copy the Qwen4 MTP head's residual.
    fn copyPromptState(self: *ForwardCuda, cache: *PromptCache, restore: bool, mtp: bool) !void {
        var cmd = try command.beginCommand(self.ctx);
        for (0..self.d.n_layers) |li| self.copyPromptLayer(&cmd, cache, li, restore);
        if (self.q4) |*st| {
            if (restore) st.pleRestore(self, &cmd, &cache.ple) else st.pleSnapshot(self, &cmd, &cache.ple);
            if (mtp) {
                const pending = self.q4MtpPending();
                const src = if (restore) &cache.q4_pending else pending;
                const dst = if (restore) pending else &cache.q4_pending;
                self.copyDispatch(&cmd, src, dst, self.q4MtpWidth());
            }
        }
        cmd.commitAndWait();
        try self.checkExecution();
    }

    /// Whether the MTP head was primed through the prompt and holds a Qwen4
    /// residual where one is needed: the state a checkpoint can carry.
    fn mtpCheckpointable(self: *const ForwardCuda) bool {
        const m = if (self.mtp) |*m| m else return false;
        if (!m.primed or self.force_block_ssm or self.dflash != null) return false;
        return self.q4 == null or m.q4 != null;
    }

    /// capturePromptPrefix, going on without a checkpoint unless the device failed.
    fn checkpointPrompt(self: *ForwardCuda, tokens: []const u32) !void {
        self.capturePromptPrefix(tokens) catch |err| {
            if (self.promptCacheSlot().*) |*cache| cache.valid = false;
            try self.checkExecution();
            log.warn("Prompt checkpoint unavailable ({s}); continuing without reuse", .{@errorName(err)});
        };
    }

    fn capturePromptPrefix(self: *ForwardCuda, tokens: []const u32) !void {
        const cache = try self.ensurePromptCache();
        cache.valid = false;
        // A prefix that ends inside a QSA block needs that block's raw keys
        // when it is resumed, and once the raw key rows wrap they may be
        // overwritten by then (Qsa.ring). Checkpoints fall on chunk
        // boundaries, which are whole blocks unless ZINC_PREFILL_CHUNK says
        // otherwise.
        if (self.q4) |*st| if (st.qsa) |*qsa| if (qsa.ring_wraps and tokens.len % qsa.kpool != 0) return;
        const saved_tokens = try self.allocator.dupe(u32, tokens);
        errdefer self.allocator.free(saved_tokens);
        cache.mtp_primed = self.mtpCheckpointable();
        try self.copyPromptState(cache, false, cache.mtp_primed and self.q4 != null);
        @memcpy(cache.conv_off, self.conv_off);
        cache.force_block = self.force_block_ssm;
        if (cache.mtp_primed) @memcpy(cache.h, self.mtp.?.pending_h);
        self.allocator.free(cache.tokens);
        cache.tokens = saved_tokens;
        cache.valid = true;
    }

    /// How many of `tokens` the checkpoint holds, if a prefill of them can go
    /// on from it, else 0. `prime_mtp` as in restorePromptPrefix.
    fn promptContinues(self: *ForwardCuda, tokens: []const u32, prime_mtp: bool) usize {
        const cache = if (self.promptCacheSlot().*) |*c| c else return 0;
        const n = cache.tokens.len;
        // The block drafter takes the head's place and asks nothing of a
        // checkpoint: it knows itself which positions it has seen (startText).
        const mtp_ready = !prime_mtp or self.dflash != null or (cache.mtp_primed and self.mtp != null and (self.q4 == null or self.mtp.?.q4 != null));
        if (!cache.valid or n >= tokens.len or cache.force_block != self.force_block_ssm or !mtp_ready) return 0;
        return if (std.mem.eql(u32, cache.tokens, tokens[0..n])) n else 0;
    }

    /// `prime_mtp`: this prefill primes the MTP head chunk by chunk, so the
    /// checkpoint must carry a primed head (Qwen4: its residual and the MTP
    /// KV rows of the prefix, written by the prefill that captured it).
    fn restorePromptPrefix(self: *ForwardCuda, tokens: []const u32, prime_mtp: bool) !usize {
        const cache = if (self.promptCacheSlot().*) |*c| c else return 0;
        const n = self.promptContinues(tokens, prime_mtp);
        if (n == 0) {
            // A cold prefill will overwrite prefix KV, invalidating the backup.
            cache.valid = false;
            return 0;
        }
        // Only a prefill that primes the head continues its priming; another
        // leaves the head unprimed, so its own checkpoint will not claim one.
        const restore_mtp = prime_mtp and cache.mtp_primed;
        try self.copyPromptState(cache, true, restore_mtp and self.q4 != null);
        @memcpy(self.conv_off, cache.conv_off);
        if (restore_mtp) {
            @memcpy(self.mtp.?.pending_h, cache.h);
            self.mtp.?.primed = true;
            // The restored head is primed through the prefix; the chunk loop in
            // prefillBatched advances this count from here, as for a cold prefill.
            if (self.q4 != null) self.mtp_prefill_tokens = n;
        }
        const paused_at = if (self.prefill_check) |check| check.paused_at else 0;
        if (n != paused_at) log.info("Reused {d}/{d} prompt tokens from a recurrent checkpoint", .{ n, tokens.len });
        return n;
    }

    /// How many of `tokens` a prefill on Qwen4 request slot `slot` would take
    /// from its checkpoint: all the checkpoint holds when it leads `tokens`
    /// (restorePromptPrefix), else none. Without slots, or with the prompt
    /// cache off, none.
    pub fn slotPrefixReuse(self: *const ForwardCuda, slot: u32, tokens: []const u32) usize {
        const s = self.q4_slots orelse return 0;
        if (slot >= s.n) return 0;
        const cache = if (s.prompt_caches[slot]) |*c| c else return 0;
        return promptPrefixReuse(cache, tokens);
    }

    /// Tokens of Qwen4 request slot `slot`'s checkpoint that a prefill of
    /// `tokens` discards: all it holds, unless `tokens` continue it.
    pub fn slotPrefixLoss(self: *const ForwardCuda, slot: u32, tokens: []const u32) usize {
        const s = self.q4_slots orelse return 0;
        if (slot >= s.n) return 0;
        const cache = if (s.prompt_caches[slot]) |*c| c else return 0;
        return if (cache.valid and promptPrefixReuse(cache, tokens) == 0) cache.tokens.len else 0;
    }

    /// `final_chunk`: the prompt's last chunk, whose token is the one emitted
    /// (a sampled request draws for it alone). The others return 0.
    fn prefillBatchedRange(self: *ForwardCuda, tokens: []const u32, base_position: u32, final_chunk: bool) !u32 {
        const d = self.d;
        const ctx = self.ctx;
        const T: u32 = @intCast(tokens.len);
        const f4 = @sizeOf(f32);
        try self.prefillLayersBatched(tokens, base_position, true);
        const b = &self.batch.?;
        // Only the prompt's last token is scored: the chunks before the last
        // leave their residual rows and state, and no token.
        if (!final_chunk and envFlag("ZINC_PREFILL_SKIP_HEAD", true)) {
            try self.checkExecution();
            return 0;
        }

        // TAIL on the last token only: rms_norm → LM head → argmax.
        const last = T - 1;
        const lm_head = self.model.get("output.weight") orelse return error.MissingTensor;
        if (self.q4) |*state| return self.qwen4PrefillTail(state, T, lm_head, final_chunk);
        const out_norm = self.model.get("output_norm.weight") orelse return error.MissingTensor;
        var hid_last = try buffer.aliasBuffer(&b.hidden, last * d.n_embd * f4, d.n_embd * f4);
        defer buffer.freeBuffer(&hid_last);

        var cmd = try command.beginCommand(ctx);
        const want_q8 = self.use_decode_q8_lm and lm_head.info.type_ == .q6_k;
        const norm_q8_ready = self.rmsNormDecodeDispatch(&cmd, &hid_last, &out_norm.gpu_buffer, &self.norm_buf, d.n_embd, want_q8);
        self.lmHeadDispatch(&cmd, &lm_head.gpu_buffer, lm_head.info.type_, norm_q8_ready);
        self.argmaxDispatch(&cmd, &self.argmax_buf);
        cmd.commitAndWait();

        var tok: u32 = 0;
        buffer.download(ctx, &self.argmax_buf, std.mem.asBytes(&tok));
        try self.checkExecution();
        return tok;
    }

    /// Read the settings of a batched prefill.
    fn prefillPolicy(self: *ForwardCuda) void {
        // cuBLAS dense-GEMM defaults (mirror the gemma path): on unless opted out.
        self.use_attn_v2 = prefillAttnV2On();
        self.use_cublas = cublasDefaultOn();
        // On ROCm, Q4/Q5/Q6 use the native pre-quantized Q8 kernels: repeated
        // hipBLAS dequantization was slower on gfx1201. F32 (and Q8_0) still use
        // hipBLAS. CUDA keeps its established cuBLAS quant defaults. Level Zero
        // has no WMMA kernels, so it dequantizes to f16 for the shim's GEMM.
        const quant_blas = !is_rocm or is_level_zero;
        self.use_cublas_q4 = self.use_cublas and quant_blas and host_io.getenv("ZINC_BATCHED_CUBLAS_NOQ4") == null;
        self.use_cublas_q5 = self.use_cublas and quant_blas and host_io.getenv("ZINC_BATCHED_CUBLAS_NOQ5") == null;
        self.use_cublas_q6 = self.use_cublas and quant_blas and host_io.getenv("ZINC_BATCHED_CUBLAS_NOQ6") == null;
        self.use_cublas_q8 = self.use_cublas and !self.model.placement.host_embeddings and host_io.getenv("ZINC_BATCHED_CUBLAS_NOQ8") == null;
        // ROCm initializes this threshold to 1 because hipBLAS F32 projection
        // batching wins even on short prompts; CUDA retains its existing gate.
        if (host_io.getenv("ZINC_CUBLAS_MIN_T")) |mt| {
            if (std.fmt.parseInt(u32, mt, 10)) |val| self.cublas_min_t = val else |_| {}
        }
        // T2 (qwen MoE port): grouped Tensor-core routed gate/up experts
        // (ZINC_MOE_TC). The grouped expert kernels are still inert compatibility
        // symbols in the ROCm module, so dispatch the exact token-batched matvec
        // path there until native gfx12 grouped kernels exist. Calling the stubs
        // leaves routed-output scratch stale across requests and corrupts a reused
        // server after its first prompt.
        // Level Zero leaves the grouped expert GEMMs (gfx12 WMMA) out of its module.
        self.use_tc_experts = !is_level_zero and moeTcDefaultOn();
        self.tc_experts_forced = !is_level_zero and moeTcForced();
        if (is_rocm) self.moe_tc_min_t = 16;
    }

    /// Layer L's attention or SSM over the chunk of `T` tokens in the batch scratch.
    fn prefillMixer(self: *ForwardCuda, L: u32, T: u32, b: *BatchScratch, base_position: u32) !void {
        if (self.layer_is_attn[L]) {
            try self.attentionLayerBatched(L, T, b, base_position);
        } else {
            try self.ssmLayerBatched(L, T, b);
        }
    }

    /// Layer L's FFN over the chunk of `T` tokens in the batch scratch.
    fn prefillFfn(self: *ForwardCuda, L: u32, T: u32, b: *BatchScratch) !void {
        const d = self.d;
        if (d.n_experts == 0) return self.ffnBlockBatched(L, T, b);
        // Effort 29 T2: token-batched MoE FFN (qwen36). DEFAULT-ON; opt out to the
        // proven per-token loop via ZINC_QWEN_MOE_BATCHED=0 (for the A/B baseline).
        if (qwenMoeBatchedOn() and self.moeBatchedSupported(L)) return self.moeFfnBlockBatched(L, T, b);
        const saved_hidden = self.hidden;
        var t: u32 = 0;
        while (t < T) : (t += 1) {
            self.hidden = try buffer.aliasBuffer(&b.hidden, t * d.n_embd * @sizeOf(f32), d.n_embd * @sizeOf(f32));
            try self.moeFfnBlock(L);
            buffer.freeBuffer(&self.hidden);
        }
        self.hidden = saved_hidden;
    }

    /// How many chunks of a prompt with `left` tokens to go prefillSpan takes
    /// next: 1 without the expert cache, else an even share of what is left.
    fn spanChunks(self: *const ForwardCuda, left: usize, chunk: usize) usize {
        const n = std.math.divCeil(usize, left, chunk) catch unreachable;
        const c = if (self.expert_slots) |*c| c else return 1;
        if (n == 1 or !c.spans or self.model.expert_pool.?.slots < 4 * c.lent) return 1;
        const most: usize = if (self.othersRun()) ExpertSlots.span_among else ExpertSlots.span_max;
        return std.math.divCeil(usize, n, std.math.divCeil(usize, n, most) catch unreachable) catch unreachable;
    }

    /// Whether requests run in other slots than the active one.
    fn othersRun(self: *const ForwardCuda) bool {
        const pool = self.slotPool() orelse return false;
        for (pool.live, 0..) |live, slot| if (live and slot != self.q4_slots.?.active) return true;
        return false;
    }

    /// Prefill `tokens`, two or more chunks of `chunk` (the last may be short)
    /// at `base`, layer by layer: a layer takes every chunk in turn before the
    /// next one starts. With the expert cache a layer's experts then cross the
    /// bus once for all of them, and do so while the layer before it runs. A
    /// chunk's layer reads only what that layer left of the chunks before it
    /// and the chunk's own residual streams, so the result is that of
    /// prefillBatchedRange on each chunk. The waiting chunks' streams borrow
    /// expert slots, which decode then fills again.
    /// `checkpoint`: the tokens of `tokens` to keep a prompt checkpoint of, a
    /// multiple of `chunk`, or 0. `final`: the prompt ends here; its next token
    /// is returned.
    fn prefillSpan(self: *ForwardCuda, prompt: []const u32, base: usize, len: usize, chunk: usize, checkpoint: usize, prime: bool) !u32 {
        if (comptime !is_rocm or is_level_zero) unreachable;
        const d = self.d;
        const st = &self.q4.?;
        const slots = &self.expert_slots.?;
        const pool = &self.model.expert_pool.?;
        const n = std.math.divCeil(usize, len, chunk) catch unreachable;
        self.prefillPolicy();
        const b = try self.ensureBatch(@intCast(chunk));
        const sc = try st.batchScratch(self.ctx, @intCast(chunk));
        const Part = struct {
            tokens: []const u32,
            base: u32,
        };
        var parts: [ExpertSlots.span_max]Part = undefined;
        for (parts[0..n], 0..) |*part, c| {
            const at = base + c * chunk;
            part.* = .{ .tokens = prompt[at..@min(base + len, at + chunk)], .base = @intCast(at) };
        }

        // Every chunk's residual streams: the first keeps the scratch's own,
        // the others lie at the end of the pools' VRAM.
        const own = sc.res;
        defer sc.res = own;
        var res: [ExpertSlots.span_max]CudaBuffer = undefined;
        res[0] = own;
        const deep = std.math.divCeil(usize, n - 1, pool.tensors.len) catch unreachable;
        var first: u32 = pool.slots;
        for (pool.slices) |slice| first = @min(first, pool.slots -| @as(u32, @intCast(std.math.divCeil(usize, deep * own.size, slice) catch unreachable)));
        var made: usize = 1;
        defer for (res[1..made]) |*r| buffer.freeBuffer(r);
        for (res[1..n], 0..) |*r, i| {
            const k = i % pool.tensors.len;
            r.* = try buffer.aliasBuffer(&pool.tensors[k], @as(usize, pool.base + first) * pool.slices[k] + i / pool.tensors.len * own.size, own.size);
            made += 1;
        }
        sc.layer_major = true;
        defer sc.layer_major = false;
        slots.in_span = true;
        defer slots.in_span = false;
        const tick = slots.next_tick;
        slots.next_tick +%= @intCast(len);
        try self.stageTurns(@intCast(base), @intCast(base + len));

        {
            var cmd = try command.beginCommand(self.ctx);
            self.lendSlots(&cmd, first);
            self.fetchLayerAhead(&cmd, 0, d.n_layers - 1);
            self.submit(cmd);
        }
        // Also on an error: nothing may read a slot before its copy is done.
        defer if (command.beginCommand(self.ctx)) |begun| {
            var cmd = begun;
            cmd.joinBeside();
            self.submit(cmd);
        } else |_| {};
        for (parts[0..n], res[0..n], 0..) |part, r, c| {
            // The previous chunk's token ids are read from the same staging.
            if (c > 0) self.waitPending();
            sc.res = r;
            try self.uploadEmbeddings(part.tokens, part.base, &b.hidden, .synced);
            var cmd = try command.beginCommand(self.ctx);
            st.initDispatch(&cmd, sc, @intCast(part.tokens.len), &b.hidden);
            self.submit(cmd);
        }

        // A checkpoint takes each layer's state as the chunk that ends there
        // leaves it.
        const kept: ?*PromptCache = if (checkpoint == 0) null else self.ensurePromptCache() catch |err| blk: {
            log.warn("Prompt checkpoint unavailable ({s}); continuing without reuse", .{@errorName(err)});
            break :blk null;
        };
        if (kept) |cache| cache.valid = false;
        const kept_after = if (kept != null) checkpoint / chunk - 1 else n;

        var L: u32 = 0;
        while (L < d.n_layers) : (L += 1) {
            {
                // This layer's experts are here; send for the next layer's,
                // in place of those of the layer just done.
                var cmd = try command.beginCommand(self.ctx);
                cmd.joinBeside();
                if (L + 1 < d.n_layers) self.fetchLayerAhead(&cmd, L + 1, if (L == 0) d.n_layers - 1 else L - 1);
                self.submit(cmd);
            }
            for (parts[0..n], res[0..n], 0..) |part, r, c| {
                const T: u32 = @intCast(part.tokens.len);
                sc.res = r;
                slots.tick = tick +% @as(u32, @intCast(c * chunk));
                if (st.isPleLayer(L)) {
                    if (c > 0) self.waitPending();
                    try st.stagePle(self.model, sc, part.tokens, part.base);
                    st.uploadPle(self.ctx, sc, T, true);
                    var cmd = try command.beginCommand(self.ctx);
                    st.pleDispatch(self, &cmd, sc, T);
                    if (c == kept_after) st.pleSnapshot(self, &cmd, &kept.?.ple);
                    self.submit(cmd);
                }
                try self.prefillMixer(L, T, b, part.base);
                try self.prefillFfn(L, T, b);
                if (c == kept_after) {
                    var cmd = try command.beginCommand(self.ctx);
                    self.copyPromptLayer(&cmd, kept.?, L, false);
                    self.submit(cmd);
                    kept.?.conv_off[L] = self.conv_off[L];
                }
            }
        }
        self.waitPending();
        try self.checkExecution();

        var next: u32 = 0;
        for (parts[0..n], res[0..n], 0..) |part, r, c| {
            sc.res = r;
            if (part.base + part.tokens.len == prompt.len)
                next = try self.qwen4PrefillTail(st, @intCast(part.tokens.len), self.model.get("output.weight") orelse return error.MissingTensor, true);
            if (prime) {
                _ = try self.mtpPrimeRange(part.tokens, part.base);
                self.mtp_prefill_tokens = part.base + part.tokens.len;
            }
            if (c == kept_after) self.finishPromptCapture(kept.?, prompt[0 .. part.base + part.tokens.len]) catch |err| {
                log.warn("Prompt checkpoint unavailable ({s}); continuing without reuse", .{@errorName(err)});
            };
        }
        return next;
    }

    /// List every expert that layer L misses, to replace those of layer
    /// `done`, and copy them while the launches that follow run (joinBeside).
    fn fetchLayerAhead(self: *ForwardCuda, cmd: *command.CudaCommand, L: u32, done: u32) void {
        if (comptime !is_rocm or is_level_zero) unreachable;
        const c = &self.expert_slots.?;
        const pool = &self.model.expert_pool.?;
        const push = ExpertCachePush{ .first = L * self.d.n_experts, .prev = done * self.d.n_experts, .n_experts = self.d.n_experts, .n_used = 1, .T = 0, .tick = 0, .base = pool.base, .vram = pool.slots, .tiles = 0 };
        cmd.dispatch(&self.pipes.expert_cache_plan_batch, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &.{ &c.ahead, &c.ahead, &c.slot, &c.owner, &c.stamp, &c.ahead }, &push, @sizeOf(ExpertCachePush), 0);
        const fetch = self.expertFetchPush();
        cmd.dispatchBeside(&self.pipes.expert_cache_fetch, .{ c.beside_groups, 1, 1 }, .{ 256, 1, 1 }, &.{ &pool.tensors[0], &pool.tensors[1], &pool.tensors[2], &c.ahead }, &fetch, @sizeOf(ExpertFetchPush));
    }

    /// Run every decoder layer over `tokens` at `base_position` and leave
    /// their final residual rows in the batch scratch (Qwen4: its streams).
    /// Run every layer over `tokens`. With `drain` it returns once the GPU is
    /// done; without, the caller syncs the stream before reading anything or
    /// reusing the staged embeddings (a verify's tail does).
    fn prefillLayersBatched(self: *ForwardCuda, tokens: []const u32, base_position: u32, drain: bool) !void {
        const d = self.d;
        const ctx = self.ctx;
        const T: u32 = @intCast(tokens.len);
        try self.holdRows(base_position + T);
        const profile = host_io.getenv("ZINC_PREFILL_PROFILE") != null;
        var prof_attn: i64 = 0;
        var prof_ssm: i64 = 0;
        var prof_ffn: i64 = 0;
        self.prefillPolicy();
        if (profile and d.n_experts > 0) {
            log.info("MoE prefill policy: T={d} enabled={} forced={} min_t={d}", .{ T, self.use_tc_experts, self.tc_experts_forced, self.moe_tc_min_t });
        }

        const b = try self.ensureBatch(T);

        // EMBED all T tokens → hidden [T, n_embd] (qwen has no embedding scale).
        if (self.q4) |*state| {
            // The PLE rows are gathered later, before the PLE layer, while
            // the GPU runs the layers ahead of it.
            try self.stageTurns(base_position, base_position + T);
            try self.uploadEmbeddings(tokens, base_position, &b.hidden, .synced);
            const sc = try state.batchScratch(ctx, T);
            var cmd = try command.beginCommand(ctx);
            state.initDispatch(&cmd, sc, T, &b.hidden);
            self.submit(cmd);
        } else {
            // The GPU gather where it applies (bit-identical to
            // dequantEmbeddingRow), else the host rows on a few threads.
            // Every caller here drains the stream before returning (`drain`),
            // as the staging requires.
            try self.uploadEmbeddings(tokens, base_position, &b.hidden, .synced);
        }

        var L: u32 = 0;
        while (L < d.n_layers) : (L += 1) {
            if (self.q4) |*state| if (state.isPleLayer(L)) {
                // The host gathers this chunk's rows while the GPU runs the
                // layers enqueued before this one (a 2048-token chunk: 5 ms
                // on one thread). Every caller syncs the stream before this
                // function's previous call returned (`drain`, or the tail it
                // queues behind the layers), so that call's copy from the
                // pinned staging is done before the staging is rewritten.
                try state.stagePle(self.model, &state.batch.?, tokens, base_position);
                state.uploadPle(ctx, &state.batch.?, T, true);
                var cmd = try command.beginCommand(ctx);
                state.pleDispatch(self, &cmd, &state.batch.?, T);
                self.submit(cmd);
            };
            if (profile) {
                self.waitPending();
                const t0 = host_io.milliTimestamp();
                try self.prefillMixer(L, T, b, base_position);
                self.waitPending();
                const dt0 = host_io.milliTimestamp() - t0;
                if (self.layer_is_attn[L]) prof_attn += dt0 else prof_ssm += dt0;
                const t1 = host_io.milliTimestamp();
                try self.prefillFfn(L, T, b);
                self.waitPending();
                prof_ffn += host_io.milliTimestamp() - t1;
                log.info("prefill L{d} {s}: mixer {d} ms, ffn {d} ms (moe batched {})", .{
                    L,                                                                      if (self.layer_is_attn[L]) "attn" else "ssm",
                    dt0,                                                                    host_io.milliTimestamp() - t1,
                    d.n_experts > 0 and qwenMoeBatchedOn() and self.moeBatchedSupported(L),
                });
            } else {
                try self.prefillMixer(L, T, b, base_position);
                try self.prefillFfn(L, T, b);
            }
        }
        if (drain) self.waitPending(); // drain every layer's async commands before the tail.

        if (profile) {
            const total = prof_attn + prof_ssm + prof_ffn;
            std.log.info("PREFILL_PROFILE: attn={d}ms ssm={d}ms ffn={d}ms total={d}ms (T={d})", .{
                prof_attn, prof_ssm, prof_ffn, total, T,
            });
        }
    }

    /// Qwen4 prefill tail: the head mixer over the last token's streams, then
    /// the LM head and argmax, or with `sample` the active sampler's draw.
    fn qwen4PrefillTail(self: *ForwardCuda, state: *qwen4_cuda.State, T: u32, lm_head: *const LoadedTensor, sample: bool) !u32 {
        const sc = &state.batch.?;
        const hn: usize = @as(usize, state.layout.hc) * state.n;
        var row = sc.*;
        row.res = try buffer.aliasBuffer(&sc.res, (T - 1) * hn * @sizeOf(f32), hn * @sizeOf(f32));
        defer buffer.freeBuffer(&row.res);
        var cmd = try command.beginCommand(self.ctx);
        state.mixDispatch(self, &cmd, &row, 1, 0, .head, &self.norm_buf, &self.hidden);
        if (if (sample) self.activeSampler() else null) |s| {
            try self.headSampleDispatch(&cmd, s, &self.norm_buf, &self.logits_buf, 1, 0);
            self.queueSampleReadback(1);
            cmd.commitAndWait();
            var sampled: [1]u32 = undefined;
            try self.sampleRows(s, &self.norm_buf, 1, &.{}, &sampled);
            try self.checkExecution();
            return sampled[0];
        }
        if (self.hasHeadCopy()) {
            self.headArgmaxDispatch(&cmd, &self.norm_buf, &self.logits_buf, 1, self.d.vocab, false, &self.argmax_buf);
        } else {
            self.lmHeadDispatch(&cmd, &lm_head.gpu_buffer, lm_head.info.type_, false);
            self.argmaxDispatch(&cmd, &self.argmax_buf);
        }
        cmd.commitAndWait();
        var tok: u32 = 0;
        buffer.download(self.ctx, &self.argmax_buf, std.mem.asBytes(&tok));
        try self.checkExecution();
        return tok;
    }

    /// Model compatibility is separate from the default policy, allowing a
    /// CUDA server request to opt in while an unset CUDA default stays off.
    /// An explicit ZINC_MTP=0/off/false/no remains an operator kill switch.
    pub fn mtpUnavailableReason(self: *const ForwardCuda) ?[]const u8 {
        if (!self.mtp_process_policy.operator_allowed)
            return "MTP was disabled by the server's ZINC_MTP setting.";
        if (self.q4 != null and self.n_slots > 1 and self.mtpModelUnavailableReason() == null) {
            const s = self.q4_slots orelse return "Request slots are not allocated.";
            if (!s.can_draft) return "With several request slots this server decodes without drafts.";
        }
        return self.mtpModelUnavailableReason();
    }

    /// Inspect NextN compatibility without conflating the process default or
    /// operator policy with the weights supplied by the model.
    pub fn mtpModelUnavailableReason(self: *const ForwardCuda) ?[]const u8 {
        if (self.q4 != null) return self.q4MtpUnavailableReason();
        if (self.d.n_experts != 0) return "MTP serving currently requires a dense model.";
        if (self.model.placement.omitted_nextn_layer != null)
            return "The optional NextN block is in host memory to fit the decoder on this GPU.";
        if (self.model.config.n_nextn_layers != 1)
            return "This model does not contain exactly one compatible NextN/MTP layer.";
        const L = self.d.n_layers;
        if (self.model.getLayer(L, "nextn.eh_proj.weight") == null or
            self.model.getLayer(L, "nextn.enorm.weight") == null or
            self.model.getLayer(L, "nextn.hnorm.weight") == null or
            self.model.getLayer(L, "attn_q.weight") == null or
            self.model.getLayer(L, "ffn_gate.weight") == null)
            return "The model is missing weights required by its NextN/MTP layer.";
        return null;
    }

    pub fn mtpSupported(self: *const ForwardCuda) bool {
        return self.mtpUnavailableReason() == null;
    }

    pub fn mtpDefaultEnabled(self: *const ForwardCuda) bool {
        return self.mtpSupported() and self.mtp_process_policy.default_enabled;
    }

    /// Called only before starting the GPU worker, or by that worker while it
    /// owns the single sequence. Restore the returned value at the end of scope.
    pub fn setMtpExecutionOverride(self: *ForwardCuda, enabled: ?bool) ?bool {
        const previous = self.mtp_execution_override;
        self.mtp_execution_override = enabled;
        return previous;
    }

    pub fn mtpEnabled(self: *const ForwardCuda) bool {
        return self.mtpSupported() and (self.mtp_execution_override orelse self.mtp_process_policy.default_enabled);
    }

    fn ensureMtpState(self: *ForwardCuda) !*MtpState {
        if (self.mtp) |*state| return state;
        self.loadBlockDrafter();
        if (self.dflash == null) if (self.q4) |*st| if (st.nextn_head == null) return error.NoDrafter;

        const d = self.d;
        const a = self.allocator;
        const f4 = @sizeOf(f32);
        const n_layers: usize = @intCast(d.n_layers);
        // What only a draft of the MTP head uses.
        const head_drafts = self.dflash == null;

        var recurrent: [spec_history_rows][]CudaBuffer = @splat(&.{});
        var conv: [spec_history_rows][]CudaBuffer = @splat(&.{});
        errdefer for (&recurrent, &conv) |*rec, *cv| freeStateRow(a, rec, cv);
        // The rows of Qwen4's longest verify. One too long for the history
        // rows below needs a snapshot of the state before it.
        const q4_rows = self.draftLimit() + 1;
        const long_verifies = q4_rows > q4_verify_btok_max_rows;
        // Every Qwen4 verify that keeps history scans with the fused kernel
        // (at most ssm_fused_max_tok rows), so with ping-pong buffers the
        // recurrent rows are never written. A captured decode graph keeps the
        // live state's pointers, so it keeps the rows; so does ZINC_SSM_PROFILE,
        // which runs the scan unfused.
        const pp = self.q4 != null and self.graph == null and self.ssmBatchFusedOk(2) and
            host_io.getenv("ZINC_SSM_PROFILE") == null and ssmPingPongOn();
        var pp_prev: []CudaBuffer = &.{};
        errdefer freeLayerBuffers(a, &pp_prev);
        var pp_vec: []CudaBuffer = &.{};
        errdefer freeLayerBuffers(a, &pp_vec);
        if (pp) {
            pp_prev = try self.allocLayerBuffers(d.ssm_state_len);
            pp_vec = try self.allocLayerBuffers((ssm_fused_max_tok - 1) * ssmVecStride(d.n_group));
        }
        const rows: usize = if (self.q4 != null) spec_history_rows else self.draftLimit();
        for (recurrent[0..rows], conv[0..rows]) |*rec, *cv| try self.allocStateRow(rec, cv, !pp);

        const conv_off = try a.alloc(u32, n_layers);
        errdefer a.free(conv_off);
        const pending_layer = try a.alloc(bool, if (pp) n_layers else 0);
        errdefer a.free(pending_layer);
        @memset(pending_layer, false);
        const verify_logits = try buffer.createBuffer(self.ctx, @as(usize, if (self.q4 != null) q4_rows else mtp_max_verify) * d.vocab * f4);
        errdefer {
            var b = verify_logits;
            buffer.freeBuffer(&b);
        }
        const verify_argmax = try buffer.createBuffer(self.ctx, @as(usize, mtp_max_verify) * @sizeOf(u32));
        errdefer {
            var b = verify_argmax;
            buffer.freeBuffer(&b);
        }
        const verify_tokens = try buffer.createBuffer(self.ctx, @as(usize, mtp_max_verify) * @sizeOf(u32));
        errdefer {
            var b = verify_tokens;
            buffer.freeBuffer(&b);
        }
        // Qwen4 drafts from all hc residual streams.
        const h_width: usize = if (self.q4) |*st| @as(usize, st.layout.hc) * st.n else d.n_embd;
        const h_input = if (head_drafts) try buffer.createBuffer(self.ctx, h_width * f4) else std.mem.zeroes(CudaBuffer);
        errdefer {
            var b = h_input;
            buffer.freeBuffer(&b);
        }
        var q4: ?Q4Mtp = null;
        if (self.q4) |*st| {
            const cap = q4_mtp_catchup_rows;
            const none = std.mem.zeroes(CudaBuffer);
            var q: Q4Mtp = .{ .sc = null, .cap = cap, .ehin = none, .pending = none, .target = none, .zero = none, .ple_snap = none, .adapt_log = envFlag("ZINC_MTP_ADAPT_LOG", false) };
            if (self.model.expert_pool != null) q.first_long = LookupRun.first_long_cached;
            errdefer q.deinit(a);
            q.ple_snap = try buffer.createBuffer(self.ctx, @max(@as(usize, 1), st.pleStateLen()) * f4);
            if (long_verifies) try self.allocStateRow(&q.snap_rec, &q.snap_conv, true);
            if (head_drafts) {
                q.sc = try st.createScratch(self.ctx, cap);
                q.ehin = try buffer.createBuffer(self.ctx, @as(usize, cap) * h_width * 2 * f4);
                q.pending = try buffer.createBuffer(self.ctx, h_width * f4);
                q.target = try buffer.createBuffer(self.ctx, @as(usize, q4_rows) * h_width * f4);
                q.zero = try buffer.createBuffer(self.ctx, h_width * f4);
                const zeros = try a.alloc(f32, h_width);
                defer a.free(zeros);
                @memset(zeros, 0);
                buffer.upload(self.ctx, &q.zero, std.mem.sliceAsBytes(zeros));
                buffer.upload(self.ctx, &q.pending, std.mem.sliceAsBytes(zeros));
            }
            q4 = q;
        }
        errdefer if (q4) |*q| q.deinit(a);
        const pending_h = try a.alloc(f32, d.n_embd);
        errdefer a.free(pending_h);
        const target_h = try a.alloc(f32, @as(usize, mtp_max_verify) * d.n_embd);
        errdefer a.free(target_h);
        const pair_h = try a.alloc(f32, @as(usize, mtp_max_verify) * d.n_embd);
        errdefer a.free(pair_h);

        @memset(pending_h, 0);
        // The fallback is an optimization: without a mask it stays off rather
        // than failing MTP setup.
        const special_tokens = tokenizer.Tokenizer.specialTokenMask(&self.model.gguf_file, d.vocab, a) catch null;
        errdefer if (special_tokens) |m| a.free(m);
        if (special_tokens == null and envFlag("ZINC_MTP_DRAFT_FALLBACK", true)) {
            log.info("MTP draft-vocabulary fallback off: the GGUF has no usable token types", .{});
        }
        self.mtp = .{
            .draft_vocab = .{
                .rows = mtpDraftVocabFor(d.vocab, if (self.q4 != null) q4_mtp_draft_vocab else mtpDraftVocabDefault()),
                .vocab = d.vocab,
                .special = special_tokens orelse &.{},
                // Without token types, chat-template tokens would count as text
                // outside the prefix and switch every request.
                .fallback = special_tokens != null and envFlag("ZINC_MTP_DRAFT_FALLBACK", true),
            },
            .special_tokens = special_tokens,
            .recurrent_rows = recurrent,
            .conv_rows = conv,
            .pp_prev = pp_prev,
            .pp_vec = pp_vec,
            .pp_pending_layer = pending_layer,
            .conv_off_snapshot = conv_off,
            .verify_logits = verify_logits,
            .verify_argmax = verify_argmax,
            .verify_tokens = verify_tokens,
            .h_input = h_input,
            .pending_h = pending_h,
            .target_h = target_h,
            .pair_h = pair_h,
            .q4 = q4,
        };
        return &self.mtp.?;
    }

    fn mtpHeadNorm(self: *ForwardCuda) ?*const LoadedTensor {
        const L = self.d.n_layers;
        return self.model.getLayer(L, "nextn.shared_head_norm.weight") orelse
            self.model.get("output_norm.weight");
    }

    fn mtpHead(self: *ForwardCuda) ?*const LoadedTensor {
        const L = self.d.n_layers;
        return self.model.getLayer(L, "nextn.shared_head_head.weight") orelse
            self.model.get("output.weight");
    }

    /// Allocate the speculative context before prompt timing begins. This is
    /// model/runtime setup (equivalent to creating the reference draft context),
    /// not prompt processing, and can involve hundreds of MiB of rollback rows.
    pub fn mtpPrepare(self: *ForwardCuda) !bool {
        if (!self.mtpEnabled()) return false;
        self.loadBlockDrafter();
        if (!self.mtpEnabled()) return false; // without the drafter
        _ = try self.ensureMtpState();
        if (self.q4_slots) |s| if (s.drafts == null) {
            s.drafts = try Q4SlotDrafts.init(self.ctx, s.n, if (self.dflash == null) self.q4MtpWidth() else 0);
        };
        return true;
    }

    /// Whether the block drafter drafts, or will once it is loaded.
    fn draftsBlocks(self: *const ForwardCuda) bool {
        return self.dflash != null or (self.model.drafts_blocks and !self.dflash_tried);
    }

    /// Load the model's block drafter, once. Without one, or where it cannot
    /// run, the MTP head drafts if it is there: the loader leaves it out for a
    /// drafter that should run (loader_cuda.Model.drafts_blocks).
    fn loadBlockDrafter(self: *ForwardCuda) void {
        if (comptime !is_rocm or is_level_zero) return;
        if (self.dflash != null or self.dflash_tried) return;
        self.dflash_tried = true;
        const path = self.model.drafter_path orelse return;
        const embed = self.model.get("token_embd.weight");
        if (self.q4_slots) |s| if (!s.can_draft or s.rings == null) {
            log.info("Block drafter not used: the request slots do not draft together", .{});
            return;
        };
        // Its kernels hold the target's width, and it drafts from the head's
        // 2-bit copy and the 8-bit token table on the device.
        if (self.q4 == null or self.d.n_embd != 2048 or self.lmq2 == null or embed == null or embed.?.info.type_ != .q8_0 or self.embedRowsGather() == null) {
            log.warn("Block drafter not used: it needs Qwen4 35B-A3B with its head and token table in VRAM", .{});
            return;
        }
        const tokens = if (self.q4_slots) |s| s.ctx else self.max_ctx;
        self.dflash = qwen4_dflash.Drafter.init(self.allocator, self.ctx, path, self.d.vocab, tokens, self.n_slots) catch |err| {
            log.warn("Block drafter not loaded: {s}", .{@errorName(err)});
            return;
        };
        log.info("Block drafter loaded: up to {d} drafts a cycle, {d} MiB", .{ qwen4_dflash.max_drafts, self.dflash.?.deviceBytes() / (1024 * 1024) });
    }

    /// The active sequence starts over: nothing drafting knew of it holds.
    fn unprimeMtp(self: *ForwardCuda) void {
        self.mtp_prefill_tokens = 0;
        if (self.mtp) |*state| state.primed = false;
        if (self.q4_slots) |s| if (s.drafts) |*dr| {
            dr.slot[s.active].ready = false;
        };
    }

    /// Point mtpCycle at request slot `slot`, whose request is the only one
    /// that decodes. It has committed `prompt` and `output`, the last of which
    /// is the cycle's seed: no pass decoded it yet. The rows that passes of
    /// several slots left for the MTP block run through it first. Returns
    /// false when the slot cannot draft: its prompt was not primed, or a token
    /// was decoded without keeping its row.
    pub fn slotMtpResume(self: *ForwardCuda, slot: u32, prompt: []const u32, output: []const u32) !bool {
        const s = self.q4_slots orelse return false;
        const dr = if (s.drafts) |*dr| dr else return false;
        const m = if (self.mtp) |*m| m else return false;
        const q = if (m.q4) |*q| q else return false;
        if (slot >= s.n or output.len == 0) return false;
        if (self.q4_open != null or self.q4_inflight != null) return error.SlotPassRunning;
        const pos: u32 = @intCast(prompt.len + output.len - 1);
        const d = &dr.slot[slot];
        if (!self.slotReaches(slot, pos)) {
            d.ready = false;
            return false;
        }
        try self.useQ4Slot(slot);
        try self.drainSlotBacklog(slot);
        // They follow one request's tokens: maybe another slot's, or without
        // those that passes of several slots decoded since.
        if (dr.history_slot != slot or dr.history_len != pos) {
            q.resetHistory(self.allocator, prompt, self.pictureToken());
            if (q.history_ok) q.history.appendSlice(self.allocator, output[0 .. output.len - 1]) catch {
                q.history_ok = false;
            };
            m.draft_vocab = d.vocab;
            m.draft_vocab.observe(output[0 .. output.len - 1]);
            dr.history_slot = slot;
            dr.history_len = pos;
        }
        m.primed = true;
        return true;
    }

    /// The request in `slot` ended. Its state is of no further use, so what a
    /// cycle traded goes back without a copy.
    pub fn slotMtpEnd(self: *ForwardCuda, slot: u32) void {
        const s = self.q4_slots orelse return;
        if (slot >= s.n) return;
        self.dropSlotRings(slot);
        const dr = if (s.drafts) |*dr| dr else return;
        dr.slot[slot].ready = false;
        if (slot == s.active) self.homeQ4Slot(.drop) catch |err| log.err("request slot {d}: {s}", .{ slot, @errorName(err) });
    }

    /// Run `slot`'s backlog through the MTP block, which then has seen every
    /// token its request decoded. Makes `slot` the active one. Everything is
    /// queued: the tokens' embeddings are gathered from the backlog's ids on
    /// the device, so no staging has to outlive the call.
    fn drainSlotBacklog(self: *ForwardCuda, slot: u32) !void {
        const s = self.q4_slots.?;
        const dr = &s.drafts.?;
        const d = &dr.slot[slot];
        const waiting = d.waiting();
        if (waiting == 0) return;
        // The block has K/V and indexer keys, so the slot's recurrent state may
        // stay in the rings.
        if (slot != s.active) try self.homeQ4Slot(.keep);
        self.selectQ4Slot(slot);
        const width = self.q4MtpWidth();
        const rows = &dr.view_rows[slot];
        const gather = self.embedRowsGather() orelse return error.MtpNotPrimed;
        // As q4MtpPrimeRange: passes that fit the scratch, which a pass still
        // in flight reads.
        const batch = if (self.batch) |*b| b else return error.MtpNotPrimed;
        const most = @max(@as(u32, 1), @min(self.mtp.?.q4.?.cap, batch.t_cap / self.q4.?.layout.hc));
        var start: u32 = 0;
        while (start < waiting) {
            const n = @min(waiting - start, most);
            // Token `start` of the backlog lies at row 1 + start, after the row
            // of the token before it.
            var ids = try buffer.aliasBuffer(&dr.view_ids[slot], @as(usize, 1 + start) * @sizeOf(u32), @as(usize, n) * @sizeOf(u32));
            defer buffer.freeBuffer(&ids);
            try self.q4MtpCatchup(.{ .device = .{ .ids = &ids, .n = n, .gather = gather } }, rows, start, rows, start + 1, d.covered + start, false);
            start += n;
        }
        var cmd = try command.beginCommand(self.ctx);
        try self.copyRangeDispatch(&cmd, rows, @as(usize, waiting) * width, rows, 0, width);
        self.submit(cmd);
        d.drained();
    }

    /// Save the target's pre-verification circular offsets. The speculative SSM
    /// kernels record the full recurrent/conv state after each candidate row but
    /// the last, so rejection can adopt an exact accepted boundary without replay.
    fn mtpCheckpointTarget(self: *ForwardCuda) !void {
        self.waitPending();
        const state = &self.mtp.?;
        @memcpy(state.conv_off_snapshot, self.conv_off[0..self.d.n_layers]);
    }

    fn mtpRestoreTarget(self: *ForwardCuda, committed: u32) !void {
        self.waitPending();
        const state = &self.mtp.?;
        std.debug.assert(committed >= 1 and committed <= mtp_max_verify);

        std.debug.assert(committed < mtp_max_verify);
        const row = committed - 1;
        // A captured decode graph holds the live state's device pointers, so
        // it keeps them and takes a copy; otherwise the row buffer and the
        // live buffer trade places.
        const swap = self.graph == null;
        var cmd: ?command.CudaCommand = if (swap) null else try command.beginCommand(self.ctx);
        // A ping-pong verify left the state before it in pp_prev: replay the
        // accepted rows from there into the live buffer.
        // Only a rejection restores (committed < the verify's rows), so the
        // replay reads vectors the scan kept: it keeps every row's but the last.
        const pp = state.pp_used;
        state.pp_used = false;
        std.debug.assert(!pp or swap);
        std.debug.assert(!pp or committed < ssm_fused_max_tok);
        // The verify replayed any earlier rejection's rows in every layer.
        try self.settleSsmRollback();
        // The next verify replays the accepted rows inside its scan, which
        // saves this launch per layer (ZINC_SSM_ROLLBACK_FOLD=0 replays here).
        const fold = pp and ssmRollbackFoldOn();
        if (fold) state.pp_pending = committed;
        for (state.pp_pending_layer, 0..) |*pending, li| pending.* = fold and !self.layer_is_attn[li];
        var rb: ?command.CudaCommand = if (pp and !fold) try command.beginCommand(self.ctx) else null;
        for (0..self.d.n_layers) |li| {
            if (self.layer_is_attn[li]) continue;
            self.conv_off[li] = (state.conv_off_snapshot[li] + committed) % (self.d.d_conv - 1);
            if (pp) {
                if (rb) |*c| self.rollbackDispatch(c, @intCast(li), committed);
                std.mem.swap(CudaBuffer, &state.conv_rows[row][li], &self.ssm_conv_state[li]);
            } else if (cmd) |*c| {
                const rec = CopyPush{ .N = self.d.ssm_state_len };
                c.dispatch(&self.pipes.copy_f32, .{ ceilDiv(rec.N, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &state.recurrent_rows[row][li], &self.ssm_state[li] }, &rec, @sizeOf(CopyPush), 0);
                const cv = CopyPush{ .N = self.d.conv_state_len };
                c.dispatch(&self.pipes.copy_f32, .{ ceilDiv(cv.N, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &state.conv_rows[row][li], &self.ssm_conv_state[li] }, &cv, @sizeOf(CopyPush), 0);
            } else {
                std.mem.swap(CudaBuffer, &state.recurrent_rows[row][li], &self.ssm_state[li]);
                std.mem.swap(CudaBuffer, &state.conv_rows[row][li], &self.ssm_conv_state[li]);
            }
        }
        if (cmd) |*c| c.commitAndWait();
        if (rb) |c| self.submit(c);
    }

    /// Replay the accepted rows of the last ping-pong verify of layer `li`
    /// from pp_prev into the live state (ssm_state_rollback).
    fn rollbackDispatch(self: *ForwardCuda, cmd: *command.CudaCommand, li: u32, committed: u32) void {
        const state = &self.mtp.?;
        const rp = SsmRollbackPush{ .n_group = self.d.n_group, .n_tok = committed };
        cmd.dispatch(&self.pipes.ssm_state_rollback, .{ self.d.n_group, 1, 1 }, .{ 512, 1, 1 }, &.{ &state.pp_prev[li], &self.ssm_state[li], &state.pp_vec[li] }, &rp, @sizeOf(SsmRollbackPush), 0);
    }

    /// Give the live recurrent state the rows a rejection kept (pp_pending),
    /// for anything but the next verify's scan, which replays them itself.
    /// Stream-ordered: returns after recording.
    fn settleSsmRollback(self: *ForwardCuda) !void {
        const state = if (self.mtp) |*m| m else return;
        const committed = state.pp_pending;
        if (committed == 0) return;
        var cmd = try command.beginCommand(self.ctx);
        for (state.pp_pending_layer, 0..) |*pending, li| {
            if (pending.*) self.rollbackDispatch(&cmd, @intCast(li), committed);
            pending.* = false;
        }
        self.submit(cmd);
        state.pp_pending = 0;
    }

    /// Forget a replay the recurrent state no longer needs: it was zeroed
    /// or overwritten as a whole.
    fn dropSsmRollback(self: *ForwardCuda) void {
        const state = if (self.mtp) |*m| m else return;
        state.pp_pending = 0;
        @memset(state.pp_pending_layer, false);
    }

    /// Run the appended NextN block over already-committed target tokens. The
    /// shifted target hidden rows are supplied by the caller: token at p pairs
    /// with target h at p-1. This fills/repairs the draft head's own KV cache.
    fn mtpCatchup(self: *ForwardCuda, tokens: []const u32, h_pairs: []const f32, base_position: u32) !void {
        const T: u32 = @intCast(tokens.len);
        if (T == 0) return;
        const d = self.d;
        const rows: usize = @intCast(T);
        const width: usize = @intCast(d.n_embd);
        std.debug.assert(h_pairs.len == rows * width);

        const b = try self.ensureBatch(T);
        const embeddings = try self.allocator.alloc(f32, rows * width);
        defer self.allocator.free(embeddings);
        for (0..rows) |t| self.model.dequantEmbeddingRow(tokens[t], embeddings[t * width ..][0..width]);
        buffer.upload(self.ctx, &b.hidden, std.mem.sliceAsBytes(embeddings));
        buffer.upload(self.ctx, &b.o, std.mem.sliceAsBytes(h_pairs));
        try self.mtpCatchupRecord(T, base_position);
    }

    /// The NextN block over T rows whose inputs are staged in the batch
    /// scratch: the tokens' embeddings in `hidden` and their paired h rows in
    /// `o`. Writes only the block's K/V, then waits for the stream.
    fn mtpCatchupRecord(self: *ForwardCuda, T: u32, base_position: u32) !void {
        const d = self.d;
        const b = try self.ensureBatch(T);
        const L = d.n_layers;
        const enorm = self.layer(L, "nextn.enorm.weight");
        const hnorm = self.layer(L, "nextn.hnorm.weight");
        const eh = self.layer(L, "nextn.eh_proj.weight");
        const wan = self.layer(L, "attn_norm.weight");
        const wk = self.layer(L, "attn_k.weight");
        const wv = self.layer(L, "attn_v.weight");
        const wkn = self.layer(L, "attn_k_norm.weight");
        const saved_spec_btok = self.use_spec_btok;
        const saved_cublas_q8 = self.use_cublas_q8;
        self.use_spec_btok = T >= 2;
        // The Q8_0 EH projection is the only large Q8 matrix here. ROCm's
        // native tile avoids a per-call fp16 dequant plus hipBLAS setup and is
        // dramatically faster for both the 48-row prime and 1–2-row repair.
        if (is_rocm) self.use_cublas_q8 = false;
        defer {
            self.use_spec_btok = saved_spec_btok;
            self.use_cublas_q8 = saved_cublas_q8;
        }

        var cmd = try command.beginCommand(self.ctx);
        const rms = RmsPush{ .N = d.n_embd, .eps = d.rms_eps };
        cmd.dispatch(&self.pipes.rms_norm, .{ T, 1, 1 }, .{ 256, 1, 1 }, &.{ &b.hidden, &enorm.gpu_buffer, &b.norm }, &rms, @sizeOf(RmsPush), 0);
        cmd.dispatch(&self.pipes.rms_norm, .{ T, 1, 1 }, .{ 256, 1, 1 }, &.{ &b.o, &hnorm.gpu_buffer, &b.ffn_norm }, &rms, @sizeOf(RmsPush), 0);
        const concat = ConcatRowsPush{ .N = d.n_embd, .T = T };
        cmd.dispatch(&self.pipes.concat_rows, .{ ceilDiv(T * d.n_embd, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &b.norm, &b.ffn_norm, &b.gate_ff }, &concat, @sizeOf(ConcatRowsPush), 0);
        self.gemmDispatchPrefill(&cmd, eh, &b.gate_ff, &b.hidden, d.n_embd, 2 * d.n_embd, T);

        // Catch-up persists only this block's K/V. Its attention result, output
        // projection and FFN are discarded because committed rows use target
        // h as the next cycle's cross-input. Skipping them removes roughly an
        // entire draft block of dead work per verification cycle.
        cmd.dispatch(&self.pipes.rms_norm, .{ T, 1, 1 }, .{ 256, 1, 1 }, &.{ &b.hidden, &wan.gpu_buffer, &b.norm }, &rms, @sizeOf(RmsPush), 0);
        self.gemmDispatchPrefill(&cmd, wk, &b.norm, &b.k, d.kv_dim, d.n_embd, T);
        self.gemmDispatchPrefill(&cmd, wv, &b.norm, &b.v, d.kv_dim, d.n_embd, T);
        const rms_h = RmsPush{ .N = d.head_dim, .eps = d.rms_eps };
        cmd.dispatch(&self.pipes.rms_norm, .{ d.n_kv_head * T, 1, 1 }, .{ 256, 1, 1 }, &.{ &b.k, &wkn.gpu_buffer, &b.k }, &rms_h, @sizeOf(RmsPush), 0);
        const rope_k = RopeBatchPush{ .stride = d.head_dim, .rope_dim = d.rope_dim, .n_heads = d.n_kv_head, .base_position = base_position, .freq_base_bits = 0, .attn_scale_bits = 0 };
        cmd.dispatch(&self.pipes.rope_batched, .{ d.n_kv_head, T, 1 }, .{ 256, 1, 1 }, &.{ &b.k, &b.k, &self.inv_freq }, &rope_k, @sizeOf(RopeBatchPush), 0);
        const kvw = KvWriteBatchPush{ .kv_dim = d.kv_dim, .dst_base = base_position, .T = T };
        cmd.dispatch(&self.pipes.kv_cache_write_batched, .{ ceilDiv(d.kv_dim, 64), T, 1 }, .{ 64, 1, 1 }, &.{ &b.k, &self.kv_k[L], &b.v, &self.kv_v[L] }, &kvw, @sizeOf(KvWriteBatchPush), 0);
        self.submit(cmd);
        self.waitPending();
    }

    /// One autoregressive call to the single NextN head. h_input holds either
    /// the preceding target hidden row or the prior draft head's normalized row;
    /// the latter is copied back in-place for recursive draft steps.
    fn mtpDraftStep(self: *ForwardCuda, token: u32, pos: u32) !u32 {
        try self.mtpDraftRecord(null, token, pos, &self.argmax_buf, true);
        var tok: u32 = 0;
        buffer.download(self.ctx, &self.argmax_buf, std.mem.asBytes(&tok));
        try self.checkExecution();
        return tok;
    }

    /// Record one draft step. The token comes from `tok_buf` on the device
    /// (GPU embedding lookup, so steps chain without a host round trip) or,
    /// when null, from `host_tok`. The greedy draft lands in `out`; `wait`
    /// synchronizes the stream after the step.
    fn mtpDraftRecord(self: *ForwardCuda, tok_buf: ?*const CudaBuffer, host_tok: u32, pos: u32, out: *const CudaBuffer, wait: bool) !void {
        const d = self.d;
        const L = d.n_layers;
        const state = &self.mtp.?;
        const enorm = self.layer(L, "nextn.enorm.weight");
        const hnorm = self.layer(L, "nextn.hnorm.weight");
        const eh = self.layer(L, "nextn.eh_proj.weight");
        const head_norm = self.mtpHeadNorm() orelse return error.MissingTensor;
        const head = self.mtpHead() orelse return error.MissingTensor;

        if (tok_buf == null) {
            self.model.dequantEmbeddingRow(host_tok, self.host_embed);
            buffer.upload(self.ctx, &self.hidden, std.mem.sliceAsBytes(self.host_embed));
        }

        var cmd = try command.beginCommand(self.ctx);
        if (tok_buf) |tb| {
            const push = EmbedPush{ .K = d.n_embd, .vocab = d.vocab };
            cmd.dispatch(&self.pipes.embed_q4k, .{ d.n_embd / 256, 1, 1 }, .{ 256, 1, 1 }, &.{ self.embed_weight.?, tb, &self.hidden }, &push, @sizeOf(EmbedPush), 0);
        }
        const rms = RmsPush{ .N = d.n_embd, .eps = d.rms_eps };
        cmd.dispatch(&self.pipes.rms_norm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &.{ &self.hidden, &enorm.gpu_buffer, &self.ffn_norm_buf }, &rms, @sizeOf(RmsPush), 0);
        cmd.dispatch(&self.pipes.rms_norm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &.{ &state.h_input, &hnorm.gpu_buffer, &self.up_buf }, &rms, @sizeOf(RmsPush), 0);
        const concat = ConcatRowsPush{ .N = d.n_embd, .T = 1 };
        cmd.dispatch(&self.pipes.concat_rows, .{ ceilDiv(d.n_embd, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &self.ffn_norm_buf, &self.up_buf, &self.gate_buf }, &concat, @sizeOf(ConcatRowsPush), 0);
        self.dmmvDispatch(&cmd, eh, &self.gate_buf, &self.hidden, d.n_embd, 2 * d.n_embd, 0, 0);
        self.submit(cmd);

        try self.attentionLayer(L, pos);
        try self.ffnBlock(L);

        cmd = try command.beginCommand(self.ctx);
        const want_q8 = self.use_decode_q8_lm and head.info.type_ == .q6_k;
        const norm_q8_ready = self.rmsNormDecodeDispatch(&cmd, &self.hidden, &head_norm.gpu_buffer, &self.norm_buf, d.n_embd, want_q8);
        const save_h = CopyPush{ .N = d.n_embd };
        cmd.dispatch(&self.pipes.copy_f32, .{ ceilDiv(d.n_embd, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &self.norm_buf, &state.h_input }, &save_h, @sizeOf(CopyPush), 0);
        // Drafts are only proposals; the target verifies every token. Scoring
        // just the first ZINC_MTP_DRAFT_VOCAB rows (BPE ids run roughly from
        // frequent to rare) skips most of the 1 GB LM head per draft, unless
        // this request's text lies outside them (see mtp_draft_vocab.zig).
        const draft_rows = state.draft_vocab.draftRows();
        self.lmHeadDispatchRows(&cmd, &head.gpu_buffer, head.info.type_, norm_q8_ready, draft_rows);
        self.argmaxDispatchFromN(&cmd, &self.logits_buf, out, draft_rows);
        if (wait) {
            cmd.commitAndWait();
            self.drainPending();
        } else {
            self.submit(cmd);
        }
    }

    /// Run 1..4 proposed tokens through the real target in one weight-amortized
    /// batch. Every normalized final hidden row is retained for NextN catch-up;
    /// when `predictions` is non-null, each row's greedy next token is returned.
    fn mtpTargetBatch(self: *ForwardCuda, tokens: []const u32, base_position: u32, predictions: ?*[mtp_max_verify]u32) !void {
        const T: u32 = @intCast(tokens.len);
        std.debug.assert(T >= 1 and T <= mtp_max_verify);
        const b = try self.ensureBatch(T);
        const rows: usize = @intCast(T);
        const width: usize = @intCast(self.d.n_embd);
        const embeddings = try self.allocator.alloc(f32, rows * width);
        defer self.allocator.free(embeddings);
        for (0..rows) |t| self.model.dequantEmbeddingRow(tokens[t], embeddings[t * width ..][0..width]);
        buffer.upload(self.ctx, &b.hidden, std.mem.sliceAsBytes(embeddings));
        try self.mtpTargetBatchEmbedded(T, base_position, predictions);
    }

    /// mtpTargetBatch over T rows whose embeddings are already in batch.hidden.
    fn mtpTargetBatchEmbedded(self: *ForwardCuda, T: u32, base_position: u32, predictions: ?*[mtp_max_verify]u32) !void {
        const d = self.d;
        const rows: usize = @intCast(T);
        const width: usize = @intCast(d.n_embd);
        const b = try self.ensureBatch(T);

        const saved_spec_btok = self.use_spec_btok;
        const saved_capture = self.capture_spec_state;
        self.use_spec_btok = T >= 2;
        self.capture_spec_state = predictions != null;
        defer {
            self.use_spec_btok = saved_spec_btok;
            self.capture_spec_state = saved_capture;
        }

        var L: u32 = 0;
        while (L < d.n_layers) : (L += 1) {
            if (self.layer_is_attn[L]) {
                try self.attentionLayerBatched(L, T, b, base_position);
            } else {
                try self.ssmLayerBatched(L, T, b);
            }
            try self.ffnBlockBatched(L, T, b);
        }
        self.waitPending();

        const out_norm = self.model.get("output_norm.weight") orelse return error.MissingTensor;
        var cmd = try command.beginCommand(self.ctx);

        var logits_rows: [mtp_max_verify]CudaBuffer = undefined;
        var argmax_rows: [mtp_max_verify]CudaBuffer = undefined;
        var n_alias: usize = 0;
        defer {
            for (0..n_alias) |i| {
                buffer.freeBuffer(&logits_rows[i]);
                buffer.freeBuffer(&argmax_rows[i]);
            }
        }
        if (predictions != null) {
            const head = self.model.get("output.weight") orelse return error.MissingTensor;
            const head_uses_q8 = self.prefillUsesQ8(head, d.vocab, T);
            const norm_q8_ready = self.rmsNormPrefillDispatch(&cmd, &b.hidden, &out_norm.gpu_buffer, &b.norm, d.n_embd, T, head_uses_q8);
            self.gemmDispatchPrefillImpl(&cmd, head, &b.norm, &self.mtp.?.verify_logits, d.vocab, d.n_embd, T, norm_q8_ready);
            for (0..rows) |t| {
                logits_rows[t] = try buffer.aliasBuffer(&self.mtp.?.verify_logits, t * d.vocab * @sizeOf(f32), d.vocab * @sizeOf(f32));
                argmax_rows[t] = try buffer.aliasBuffer(&self.mtp.?.verify_argmax, t * @sizeOf(u32), @sizeOf(u32));
                n_alias += 1;
                self.argmaxDispatchFrom(&cmd, &logits_rows[t], &argmax_rows[t]);
            }
        } else {
            const rms = RmsPush{ .N = d.n_embd, .eps = d.rms_eps };
            cmd.dispatch(&self.pipes.rms_norm, .{ T, 1, 1 }, .{ 256, 1, 1 }, &.{ &b.hidden, &out_norm.gpu_buffer, &b.norm }, &rms, @sizeOf(RmsPush), 0);
        }
        cmd.commitAndWait();

        buffer.download(self.ctx, &b.norm, std.mem.sliceAsBytes(self.mtp.?.target_h[0 .. rows * width]));
        if (predictions) |out| {
            buffer.download(self.ctx, &self.mtp.?.verify_argmax, std.mem.sliceAsBytes(out[0..rows]));
        }
        try self.checkExecution();
    }

    /// One device buffer per layer: `ssm_elems` floats for a recurrent layer,
    /// one for an attention layer.
    fn allocLayerBuffers(self: *ForwardCuda, ssm_elems: u32) ![]CudaBuffer {
        const a = self.allocator;
        var out = try a.alloc(CudaBuffer, self.d.n_layers);
        @memset(out, std.mem.zeroes(CudaBuffer));
        errdefer freeLayerBuffers(a, &out);
        for (out, 0..) |*b, li| {
            const elems: u32 = if (self.layer_is_attn[li]) 1 else ssm_elems;
            b.* = try buffer.createBuffer(self.ctx, @as(usize, elems) * @sizeOf(f32));
        }
        return out;
    }

    /// Allocate one verify row's recurrent and convolution state (one buffer
    /// per layer; attention layers get a placeholder). On error nothing stays
    /// allocated and both slices stay empty. Without `rec_full` the recurrent
    /// buffers hold one value: the row is never written (MtpState.pp_prev).
    fn allocStateRow(self: *ForwardCuda, rec: *[]CudaBuffer, conv: *[]CudaBuffer, rec_full: bool) !void {
        const d = self.d;
        const a = self.allocator;
        const n_layers: usize = @intCast(d.n_layers);
        var r = try a.alloc(CudaBuffer, n_layers);
        @memset(r, std.mem.zeroes(CudaBuffer));
        var c = a.alloc(CudaBuffer, n_layers) catch |e| {
            a.free(r);
            return e;
        };
        @memset(c, std.mem.zeroes(CudaBuffer));
        errdefer freeStateRow(a, &r, &c);
        for (0..n_layers) |li| {
            const rec_elems: u32 = if (self.layer_is_attn[li] or !rec_full) 1 else d.ssm_state_len;
            const conv_elems: u32 = if (self.layer_is_attn[li]) 1 else d.conv_state_len;
            r[li] = try buffer.createBuffer(self.ctx, @as(usize, rec_elems) * @sizeOf(f32));
            c[li] = try buffer.createBuffer(self.ctx, @as(usize, conv_elems) * @sizeOf(f32));
        }
        rec.* = r;
        conv.* = c;
    }

    /// Prime the draft head from the target prompt hidden rows left by
    /// prefillBatched. Initialization is charged to prefill, matching the reference runtime.
    pub fn mtpPrime(self: *ForwardCuda, prompt_tokens: []const u32) !bool {
        try self.settleSsmRollback();
        const primed = (self.mtp_prefill_tokens == prompt_tokens.len and self.mtp != null and self.mtp.?.primed) or
            try self.mtpPrimeRange(prompt_tokens, 0);
        // The CLI and the server call this once per request, after prefill
        // (chunked prefill primes as it goes and takes the short-circuit), so
        // it is the request boundary for the per-request draft state.
        if (primed) {
            const m = &self.mtp.?;
            m.draft_vocab.begin(prompt_tokens);
            if (self.q4_slots) |s| {
                // slotMtpResume starts the history: another slot's request may
                // come before this one's first cycle.
                const dr = if (s.drafts) |*dr| dr else return false;
                dr.slot[s.active] = .{ .ready = true, .covered = @intCast(prompt_tokens.len), .rows = 1, .vocab = m.draft_vocab };
                dr.copies[s.active] = .{};
                dr.history_slot = null;
            } else if (m.q4) |*q| q.resetHistory(self.allocator, prompt_tokens, self.pictureToken());
        }
        return primed;
    }

    fn mtpPrimeRange(self: *ForwardCuda, prompt_tokens: []const u32, base_position: u32) !bool {
        if (!self.mtpEnabled() or prompt_tokens.len == 0 or self.batch == null) return false;
        if (self.q4 != null) return self.q4MtpPrimeRange(prompt_tokens, base_position);
        const T: u32 = @intCast(prompt_tokens.len);
        if (self.batch.?.t_cap < T) return false;
        _ = try self.ensureMtpState();

        const out_norm = self.model.get("output_norm.weight") orelse return error.MissingTensor;
        if (self.mtp_prime_device) {
            try self.mtpPrimeDevice(prompt_tokens, base_position, &out_norm.gpu_buffer);
        } else {
            try self.mtpPrimeHost(prompt_tokens, base_position, &out_norm.gpu_buffer);
        }
        try self.checkExecution();
        self.mtp.?.primed = true;
        log.info("Qwen NextN/MTP enabled: {d} prompt rows primed, draft window={d}", .{ T, @min(mtp_qwen3_max_draft, envU32("ZINC_MTP_DRAFTS", mtp_default_drafts)) });
        return true;
    }

    /// mtpPrimeRange through the host (ZINC_MTP_PRIME_GPU=0): the normalized
    /// rows come back to the host, which shifts them into h pairs, dequantizes
    /// the embeddings and uploads both for the catch-up.
    fn mtpPrimeHost(self: *ForwardCuda, prompt_tokens: []const u32, base_position: u32, out_norm: *const CudaBuffer) !void {
        const d = self.d;
        const T: u32 = @intCast(prompt_tokens.len);
        const rows: usize = prompt_tokens.len;
        const width: usize = @intCast(d.n_embd);
        const b = &self.batch.?;
        var cmd = try command.beginCommand(self.ctx);
        const rms = RmsPush{ .N = d.n_embd, .eps = d.rms_eps };
        cmd.dispatch(&self.pipes.rms_norm, .{ T, 1, 1 }, .{ 256, 1, 1 }, &.{ &b.hidden, out_norm, &b.norm }, &rms, @sizeOf(RmsPush), 0);
        cmd.commitAndWait();

        const target_h = try self.allocator.alloc(f32, rows * width);
        defer self.allocator.free(target_h);
        const pairs = try self.allocator.alloc(f32, rows * width);
        defer self.allocator.free(pairs);
        buffer.download(self.ctx, &b.norm, std.mem.sliceAsBytes(target_h));
        @memset(pairs, 0);
        if (base_position > 0) @memcpy(pairs[0..width], self.mtp.?.pending_h);
        if (rows > 1) @memcpy(pairs[width..], target_h[0 .. (rows - 1) * width]);
        @memcpy(self.mtp.?.pending_h, target_h[(rows - 1) * width ..][0..width]);

        try self.mtpCatchup(prompt_tokens, pairs, base_position);
    }

    /// mtpPrimeRange on the device, the same values as mtpPrimeHost without
    /// the host round trip (about 50 ms per 4,096-row chunk on a 27B):
    /// - h pairs, in `o`: row 0 is the h row before this range's first token
    ///   (pending_h, carried from the previous chunk or restored from a
    ///   prompt cache; zero at position 0) and row t is normalized row t-1,
    ///   all device copies of the same floats;
    /// - embeddings, in `hidden`: uploadEmbeddings, whose GPU gather is
    ///   bit-identical to dequantEmbeddingRow (embed_lookup_*), or the host
    ///   rows where no gather applies;
    /// - pending_h: the last normalized row, parked in h_input (free until
    ///   the next MTP cycle, which overwrites it with pending_h) because the
    ///   catch-up's enorm overwrites `norm`, and read back once the catch-up
    ///   has drained the stream.
    fn mtpPrimeDevice(self: *ForwardCuda, prompt_tokens: []const u32, base_position: u32, out_norm: *const CudaBuffer) !void {
        const d = self.d;
        const T: u32 = @intCast(prompt_tokens.len);
        const width = d.n_embd;
        const b = &self.batch.?;
        const state = &self.mtp.?;
        // Row 0 of the pairs. host_embed is pinned and one row wide; nothing
        // rewrites it before the catch-up below drains the stream.
        if (base_position > 0) {
            @memcpy(self.host_embed[0..width], state.pending_h);
            buffer.uploadAsync(self.ctx, &b.o, std.mem.sliceAsBytes(self.host_embed[0..width]));
        }
        var cmd = try command.beginCommand(self.ctx);
        if (base_position == 0) self.zeroDevice(&cmd, &b.o, width);
        const rms = RmsPush{ .N = d.n_embd, .eps = d.rms_eps };
        cmd.dispatch(&self.pipes.rms_norm, .{ T, 1, 1 }, .{ 256, 1, 1 }, &.{ &b.hidden, out_norm, &b.norm }, &rms, @sizeOf(RmsPush), 0);
        if (T > 1) try self.copyRangeDispatch(&cmd, &b.norm, 0, &b.o, width, (T - 1) * width);
        try self.copyRangeDispatch(&cmd, &b.norm, @as(usize, T - 1) * width, &state.h_input, 0, width);
        self.submit(cmd);
        try self.uploadEmbeddings(prompt_tokens, base_position, &b.hidden, .synced);
        try self.mtpCatchupRecord(T, base_position);
        buffer.download(self.ctx, &state.h_input, std.mem.sliceAsBytes(state.pending_h));
    }

    /// Drafts per MTP cycle at most for the loaded model. With several request
    /// slots prompt lookup stops where a verify would take prefill's kernels,
    /// whose rounding differs from decode's: a reply must not depend on when
    /// its request had the server to itself.
    pub fn draftLimit(self: *const ForwardCuda) u32 {
        if (self.q4 == null) return mtp_qwen3_max_draft;
        return if (self.n_slots > 1) q4_verify_btok_max_rows - 1 else mtp_max_draft;
    }

    pub fn mtpPerf(self: *const ForwardCuda) MtpPerf {
        const state = &self.mtp.?;
        return .{
            .cycles = state.cycles,
            .draft_ms = @as(f64, @floatFromInt(state.draft_ns)) / 1_000_000.0,
            .target_ms = @as(f64, @floatFromInt(state.target_ns)) / 1_000_000.0,
            .restore_ms = @as(f64, @floatFromInt(state.restore_ns)) / 1_000_000.0,
            .catchup_ms = @as(f64, @floatFromInt(state.catchup_ns)) / 1_000_000.0,
            .lookup_cycles = if (state.q4) |q| q.lookup_cycles else 0,
            .lookup_drafted = if (state.q4) |q| q.lookup_drafted else 0,
            .lookup_accepted = if (state.q4) |q| q.lookup_accepted else 0,
            .lookup_vetoed = if (state.q4) |q| q.lookup_vetoed else 0,
        };
    }

    /// Draft up to three tokens, verify them in one real-target batch, restore
    /// the recurrent state at the accepted boundary, then repair the NextN KV.
    /// The caller commits `seed` plus the returned accepted draft prefix only.
    pub fn mtpCycle(self: *ForwardCuda, seed: u32, pos: u32, max_drafts: u32, eos_id: u32) !MtpCycleResult {
        if (self.mtp == null or !self.mtp.?.primed) return error.MtpNotPrimed;
        if (self.q4 != null) return self.q4MtpCycle(seed, pos, max_drafts, eos_id);
        // Three drafts by default: with the v2 Q4_K verifiers a 4-row verify
        // costs only ~1.4 ms more than a 3-row one, and fixed 3 beat the
        // acceptance-adaptive 2/3 choice on all four suite prompts (server,
        // R9700). ZINC_MTP_ADAPT_C=<c> re-enables it: a third draft when
        // p1*p2*p3 > c*(1 + p1 + p1*p2).
        const want_drafts: u32 = if (host_io.getenv("ZINC_MTP_ADAPT_C") == null)
            @max(@as(u32, 1), envU32("ZINC_MTP_DRAFTS", mtp_default_drafts))
        else blk: {
            const m = &self.mtp.?;
            const e2 = 1.0 + m.ema_p1 + m.ema_p1 * m.ema_p2;
            const p3_est = if (m.p3_observed >= 8) m.ema_p3 else 0.9 * m.ema_p2;
            const c: f32 = std.fmt.parseFloat(f32, host_io.getenv("ZINC_MTP_ADAPT_C").?) catch 0.19;
            break :blk if (m.ema_p1 * m.ema_p2 * p3_est > c * e2) @as(u32, 3) else @as(u32, 2);
        };
        const n_limit: u32 = @min(max_drafts, @min(mtp_qwen3_max_draft, want_drafts));
        std.debug.assert(n_limit > 0);
        try self.holdRows(@min(self.max_ctx, pos + n_limit + 1));

        var phase_timer = try host_io.Timer.start();
        buffer.upload(self.ctx, &self.mtp.?.h_input, std.mem.sliceAsBytes(self.mtp.?.pending_h));
        var drafts: [mtp_max_draft]u32 = @splat(0);
        var n_drafted: u32 = 0;
        var target_tokens: [mtp_max_verify]u32 = @splat(0);
        target_tokens[0] = seed;
        var predictions: [mtp_max_verify]u32 = @splat(0);
        // Rows the verify batch actually ran; rejection restores below this.
        var verify_rows: u32 = 0;
        if (self.embed_gpu and envFlag("ZINC_MTP_DRAFT_CHAIN", true)) {
            // Drafts and verification queue back to back on the device: each
            // draft embeds the previous token from verify_tokens and writes its
            // argmax to the next slot, and the verify batch embeds all rows
            // from there, so the host waits once per cycle. An EOS draft still
            // gets verified rows after it; only the accepted prefix is used.
            const state = &self.mtp.?;
            // Size the batch scratch before queueing drafts: they use its Q8 tile.
            const b = try self.ensureBatch(n_limit + 1);
            var slots: [mtp_max_verify]CudaBuffer = undefined;
            var n_slots: usize = 0;
            defer for (slots[0..n_slots]) |*s| buffer.freeBuffer(s);
            for (0..n_limit + 1) |k| {
                slots[k] = try buffer.aliasBuffer(&state.verify_tokens, k * @sizeOf(u32), @sizeOf(u32));
                n_slots += 1;
            }
            self.host_tok_in[0] = seed;
            buffer.upload(self.ctx, &slots[0], std.mem.sliceAsBytes(self.host_tok_in));
            for (0..n_limit) |k| {
                try self.mtpDraftRecord(&slots[k], 0, pos + @as(u32, @intCast(k)), &slots[k + 1], false);
            }
            self.mtp.?.draft_ns += phase_timer.lap();

            verify_rows = n_limit + 1;
            @memcpy(state.conv_off_snapshot, self.conv_off[0..self.d.n_layers]);
            var cmd = try command.beginCommand(self.ctx);
            const push = EmbedPush{ .K = self.d.n_embd, .vocab = self.d.vocab };
            cmd.dispatch(&self.pipes.embed_q4k, .{ self.d.n_embd / 256, verify_rows, 1 }, .{ 256, 1, 1 }, &.{ self.embed_weight.?, &state.verify_tokens, &b.hidden }, &push, @sizeOf(EmbedPush), 0);
            self.submit(cmd);
            try self.mtpTargetBatchEmbedded(verify_rows, pos, &predictions);
            buffer.download(self.ctx, &state.verify_tokens, std.mem.sliceAsBytes(target_tokens[0..verify_rows]));
            @memcpy(drafts[0..n_limit], target_tokens[1 .. n_limit + 1]);
            while (n_drafted < n_limit) {
                n_drafted += 1;
                if (drafts[n_drafted - 1] == eos_id) break;
            }
        } else {
            var fed = seed;
            while (n_drafted < n_limit) : (n_drafted += 1) {
                const draft = try self.mtpDraftStep(fed, pos + n_drafted);
                drafts[n_drafted] = draft;
                fed = draft;
                if (draft == eos_id) {
                    n_drafted += 1;
                    break;
                }
            }
            self.mtp.?.draft_ns += phase_timer.lap();
            @memcpy(target_tokens[1 .. 1 + n_drafted], drafts[0..n_drafted]);
            verify_rows = n_drafted + 1;
            try self.mtpCheckpointTarget();
            try self.mtpTargetBatch(target_tokens[0..verify_rows], pos, &predictions);
        }
        self.mtp.?.target_ns += phase_timer.lap();

        var accepted: u32 = 0;
        while (accepted < n_drafted and predictions[accepted] == drafts[accepted]) : (accepted += 1) {}
        const committed = accepted + 1;
        if (committed < verify_rows) {
            try self.mtpRestoreTarget(committed);
        }
        self.mtp.?.restore_ns += phase_timer.lap();

        const width: usize = @intCast(self.d.n_embd);
        @memcpy(self.mtp.?.pair_h[0..width], self.mtp.?.pending_h);
        var row: usize = 1;
        while (row < committed) : (row += 1) {
            @memcpy(self.mtp.?.pair_h[row * width ..][0..width], self.mtp.?.target_h[(row - 1) * width ..][0..width]);
        }
        @memcpy(self.mtp.?.pending_h, self.mtp.?.target_h[(committed - 1) * width ..][0..width]);
        try self.mtpCatchup(target_tokens[0..committed], self.mtp.?.pair_h[0 .. @as(usize, committed) * width], pos);
        self.mtp.?.catchup_ns += phase_timer.lap();

        {
            const m = &self.mtp.?;
            const alpha: f32 = 0.1;
            if (n_drafted >= 1) m.ema_p1 += alpha * ((if (accepted >= 1) @as(f32, 1.0) else @as(f32, 0.0)) - m.ema_p1);
            if (n_drafted >= 2 and accepted >= 1) m.ema_p2 += alpha * ((if (accepted >= 2) @as(f32, 1.0) else @as(f32, 0.0)) - m.ema_p2);
            if (n_drafted >= 3 and accepted >= 2) {
                if (m.p3_observed == 0) m.ema_p3 = m.ema_p2;
                m.ema_p3 += alpha * ((if (accepted >= 3) @as(f32, 1.0) else @as(f32, 0.0)) - m.ema_p3);
                m.p3_observed += 1;
            }
        }
        self.mtp.?.draft_vocab.observe(target_tokens[0..committed]);
        self.mtp.?.cycles += 1;
        self.mtp.?.drafted += n_drafted;
        self.mtp.?.accepted += accepted;
        try self.checkExecution();
        return .{
            .next_token = predictions[accepted],
            .n_drafted = n_drafted,
            .n_accepted = accepted,
            .drafts = drafts,
        };
    }

    // ---- Qwen4 MTP ------------------------------------------------------------
    // The MTP block (the reference implementation's qwen4exp graph_mtp) is one full Qwen4 layer:
    // eh_proj over [enorm(e) ; hnorm(h)_s] for each residual stream s, the
    // attention and MoE blocks with their mixers, then its own head mixer and
    // the shared LM head. h is the target's residual streams before the head
    // mixer; a draft's output streams are the next draft's h.

    fn q4MtpUnavailableReason(self: *const ForwardCuda) ?[]const u8 {
        if (self.draftsBlocks()) return null;
        if (self.model.drafts_blocks) return "The block drafter could not be loaded; ZINC_DFLASH=off drafts with the NextN block instead.";
        if (self.model.placement.omitted_nextn_layer != null)
            return "The optional NextN block is in host memory to fit the decoder on this GPU.";
        if (self.model.config.n_nextn_layers != 1)
            return "Qwen4 MTP needs its NextN block; attach one with ZINC_MTP_SIDECAR.";
        const L = self.d.n_layers;
        if (self.q4.?.nextn_head == null or !self.layer_is_attn[L] or
            self.model.getLayer(L, "nextn.eh_proj.weight") == null or self.model.getLayer(L, "nextn.enorm.weight") == null or
            self.model.getLayer(L, "nextn.hnorm.weight") == null or self.model.getLayer(L, "ffn_gate_exps.weight") == null)
            return "The model is missing weights required by its NextN/MTP layer.";
        return null;
    }

    pub fn copyDispatch(self: *ForwardCuda, cmd: *command.CudaCommand, src: *const CudaBuffer, dst: *const CudaBuffer, n: u32) void {
        const push = CopyPush{ .N = n };
        cmd.dispatch(&self.pipes.copy_f32, .{ ceilDiv(n, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ src, dst }, &push, @sizeOf(CopyPush), 0);
    }

    /// Copy `n` values from `src` at value `src_off` to `dst` at `dst_off`.
    fn copyRangeDispatch(self: *ForwardCuda, cmd: *command.CudaCommand, src: *const CudaBuffer, src_off: usize, dst: *const CudaBuffer, dst_off: usize, n: u32) !void {
        const f4 = @sizeOf(f32);
        var s = try buffer.aliasBuffer(src, src_off * f4, @as(usize, n) * f4);
        defer buffer.freeBuffer(&s);
        var t = try buffer.aliasBuffer(dst, dst_off * f4, @as(usize, n) * f4);
        defer buffer.freeBuffer(&t);
        self.copyDispatch(cmd, &s, &t, n);
    }

    /// Which half of `host_rows` an upload stages in.
    const RowsUse = enum(u1) {
        /// A verify or prefill: its caller syncs the stream before returning.
        synced,
        /// An MTP cycle's catch-up, left queued; the verify between two
        /// catch-ups syncs.
        catchup,
    };

    /// Copy the embedding rows of `tokens` into `dst`, and over those of
    /// pictures the encoder's; the first token stands at `place` in the prompt
    /// (which text does not need).
    fn uploadEmbeddings(self: *ForwardCuda, tokens: []const u32, place: u32, dst: *const CudaBuffer, use: RowsUse) !void {
        try self.uploadWords(tokens, dst, use);
        if (self.pictures) |*p| try p.upload(self.activeSlot(), tokens, place, dst);
    }

    /// The rows of the vocabulary for `tokens`, any for a picture's. Up to
    /// `host_rows_cap` tokens stage in pinned memory and copy asynchronously
    /// (see RowsUse).
    fn uploadWords(self: *ForwardCuda, tokens: []const u32, dst: *const CudaBuffer, use: RowsUse) !void {
        // One grid row per token.
        if (tokens.len <= 65535) if (self.embedRowsGather()) |g| return self.gatherEmbeddings(g, tokens, dst, use);
        const width: usize = self.d.n_embd;
        const n = tokens.len * width;
        if (tokens.len <= host_rows_cap) {
            if (self.host_rows.len == 0) self.host_rows = try buffer.allocHost(f32, 2 * host_rows_cap * width);
            const rows = self.host_rows[@as(usize, @backingInt(use)) * host_rows_cap * width ..][0..n];
            dequantEmbeddingRows(self.model, tokens, rows, width);
            buffer.uploadAsync(self.ctx, dst, std.mem.sliceAsBytes(rows));
            return;
        }
        const host = try self.allocator.alloc(f32, n);
        defer self.allocator.free(host);
        dequantEmbeddingRows(self.model, tokens, host, width);
        buffer.upload(self.ctx, dst, std.mem.sliceAsBytes(host));
    }

    /// A device gather of embedding rows: its pipeline and the weight it reads.
    const EmbedGather = struct { pipe: *CudaPipeline, weight: *const CudaBuffer };

    /// The device gather for `token_embd.weight`, or null to dequantize on the
    /// host: off while capturing, with ZINC_EMBED_GPU_ROWS=0, for a table not
    /// resident on the device, and for quant types without a gather kernel.
    fn embedRowsGather(self: *ForwardCuda) ?EmbedGather {
        if (self.capturing or !envFlag("ZINC_EMBED_GPU_ROWS", true)) return null;
        const t = self.model.get("token_embd.weight") orelse return null;
        if (t.gpu_buffer.handle == null or self.d.n_embd % 256 != 0) return null;
        const pipe = switch (t.info.type_) {
            .q8_0 => &self.pipes.embed_q8_0,
            .q4_k => &self.pipes.embed_q4k,
            else => return null,
        };
        return .{ .pipe = pipe, .weight = &t.gpu_buffer };
    }

    /// Grow the embedding gather's token-id staging to at least `T` rows.
    fn ensureEmbedTokCap(self: *ForwardCuda, T: u32) !void {
        if (T <= self.embed_tok_cap) return;
        // Queued copies and gathers may still read the old staging.
        self.waitPending();
        const cap = std.mem.alignForward(u32, T, 256);
        const host = try buffer.allocHost(u32, 2 * @as(usize, cap));
        errdefer buffer.freeHost(host);
        const dev = try buffer.createBuffer(self.ctx, @as(usize, cap) * @sizeOf(u32));
        if (self.host_tok_rows.len != 0) buffer.freeHost(self.host_tok_rows);
        buffer.freeBuffer(&self.embed_tok_buf);
        self.host_tok_rows = host;
        self.embed_tok_buf = dev;
        self.embed_tok_cap = cap;
    }

    fn gatherEmbeddings(self: *ForwardCuda, g: EmbedGather, tokens: []const u32, dst: *const CudaBuffer, use: RowsUse) !void {
        const T: u32 = @intCast(tokens.len);
        if (T == 0) return;
        try self.ensureEmbedTokCap(T);
        const ids = self.host_tok_rows[@as(usize, @backingInt(use)) * self.embed_tok_cap ..][0..T];
        for (ids, tokens) |*to, id| to.* = if (isPicture(id)) 0 else id;
        buffer.uploadAsync(self.ctx, &self.embed_tok_buf, std.mem.sliceAsBytes(ids));
        const push = EmbedPush{ .K = self.d.n_embd, .vocab = self.d.vocab };
        var cmd = try command.beginCommand(self.ctx);
        cmd.dispatch(g.pipe, .{ self.d.n_embd / 256, T, 1 }, .{ 256, 1, 1 }, &.{ g.weight, &self.embed_tok_buf, dst }, &push, @sizeOf(EmbedPush), 0);
        self.submit(cmd);
    }

    /// The embedding rows of `tokens` into `out` (`width` values each), split
    /// over a few threads for a prefill chunk: the GPU waits for them.
    fn dequantEmbeddingRows(model: *const loader.Model, tokens: []const u32, out: []f32, width: usize) void {
        const Rows = struct {
            model: *const loader.Model,
            tokens: []const u32,
            out: []f32,
            width: usize,
            fn run(r: *const @This(), begin: usize, end: usize) void {
                for (begin..end) |t| r.model.dequantEmbeddingRow(if (isPicture(r.tokens[t])) 0 else r.tokens[t], r.out[t * r.width ..][0..r.width]);
            }
        };
        const rows = Rows{ .model = model, .tokens = tokens, .out = out, .width = width };
        host_parallel.forRanges(tokens.len, 256, &rows, Rows.run);
    }

    fn q4MtpWidth(self: *const ForwardCuda) u32 {
        const st = &self.q4.?;
        return st.layout.hc * st.n;
    }

    /// The residual row before the MTP block's next token: the one sequence's,
    /// or the active request slot's.
    fn q4MtpPending(self: *ForwardCuda) *const CudaBuffer {
        if (self.q4_slots) |s| if (s.drafts) |*dr| return &dr.view_pending[s.active];
        return &self.mtp.?.q4.?.pending;
    }

    /// One draft: the MTP block on `token` at `pos`, reading h from h_input
    /// and writing its output streams back there. Returns the greedy token.
    fn q4MtpDraft(self: *ForwardCuda, token: u32, pos: u32) !u32 {
        var cmd = try self.q4MtpDraftRecord(.{ .host = token }, pos, &self.argmax_buf);
        // One sync: the token comes back in the same stream wait (on the
        // R9700 this beats a sync and a separate copy, after a draft, a
        // verify and a full decode step alike).
        buffer.downloadAsync(self.ctx, &self.argmax_buf, std.mem.sliceAsBytes(self.host_tok[0..1]));
        cmd.commitAndWait();
        self.drainPending();
        const tok = self.host_tok[0];
        try self.checkExecution();
        return tok;
    }

    /// A draft's input token: known on the host, or the first id of a device
    /// buffer (an earlier draft's argmax, embedded by the device gather).
    const DraftToken = union(enum) { host: u32, device: struct { ids: *const CudaBuffer, gather: EmbedGather } };

    /// Queue one draft (see q4MtpDraft) whose greedy token lands in `out`, a
    /// single id on the device. Returns the draft's last command, open.
    fn q4MtpDraftRecord(self: *ForwardCuda, token: DraftToken, pos: u32, out: *const CudaBuffer) !command.CudaCommand {
        const d = self.d;
        const L = d.n_layers;
        const st = &self.q4.?;
        const m = &self.mtp.?;
        const q = &m.q4.?;
        const head = self.model.get("output.weight") orelse return error.MissingTensor;
        _ = try self.ensureBatch(st.layout.hc);

        var cmd = try command.beginCommand(self.ctx);
        switch (token) {
            .host => |id| {
                self.model.dequantEmbeddingRow(id, self.host_embed);
                // The cycle syncs the stream before host_embed is written again.
                buffer.uploadAsync(self.ctx, &self.hidden, std.mem.sliceAsBytes(self.host_embed));
            },
            // The gather's rows equal dequantEmbeddingRow's (embed_lookup_*).
            .device => |dv| {
                const push = EmbedPush{ .K = d.n_embd, .vocab = d.vocab };
                cmd.dispatch(dv.gather.pipe, .{ d.n_embd / 256, 1, 1 }, .{ 256, 1, 1 }, &.{ dv.gather.weight, dv.ids, &self.hidden }, &push, @sizeOf(EmbedPush), 0);
            },
        }
        st.mtpInputDispatch(&cmd, &self.hidden, &m.h_input, 0, &m.h_input, 0, &self.layer(L, "nextn.enorm.weight").gpu_buffer, &self.layer(L, "nextn.hnorm.weight").gpu_buffer, &q.ehin, 1);
        {
            const saved = self.use_spec_btok;
            defer self.use_spec_btok = saved;
            self.use_spec_btok = true;
            self.gemmDispatchPrefill(&cmd, self.layer(L, "nextn.eh_proj.weight"), &q.ehin, &st.one.res, d.n_embd, 2 * d.n_embd, st.layout.hc);
        }
        qwen4_cuda.State.resetScratch(&st.one);
        self.submit(cmd);

        try self.attentionLayer(L, pos);
        try self.moeFfnBlock(L);

        cmd = try command.beginCommand(self.ctx);
        self.copyDispatch(&cmd, &st.one.res, &m.h_input, self.q4MtpWidth());
        st.mixDispatch(self, &cmd, &st.one, 1, L, .nextn_head, &self.norm_buf, &self.hidden);
        // Drafts are only proposals: score the most frequent ids, or all of
        // them for a request whose text lies outside those.
        const rows = m.draft_vocab.draftRows();
        if (self.hasHeadCopy()) {
            self.headArgmaxDispatch(&cmd, &self.norm_buf, &self.logits_buf, 1, rows, false, out);
        } else {
            self.lmHeadDispatchRows(&cmd, &head.gpu_buffer, head.info.type_, false, rows);
            self.argmaxDispatchFromN(&cmd, &self.logits_buf, out, rows);
        }
        return cmd;
    }

    /// Queue drafts tokens[from + 1 .. n + 1] back to back: the first from
    /// tokens[from] on the host, each later one from the previous draft's
    /// argmax on the device, so the host waits once instead of once a draft.
    /// Every draft runs; the caller cuts the list at an EOS. Returns false,
    /// doing nothing, when the device cannot gather embedding rows.
    fn q4MtpDraftChain(self: *ForwardCuda, tokens: *[mtp_max_verify]u32, from: u32, n: u32, pos: u32) !bool {
        const gather = self.embedRowsGather() orelse return false;
        const m = &self.mtp.?;
        std.debug.assert(from < n and n < mtp_max_verify);
        var ids: [mtp_max_verify]CudaBuffer = undefined;
        var n_ids: u32 = 0;
        defer for (ids[0..n_ids]) |*b| buffer.freeBuffer(b);
        for (from + 1..n + 1) |k| {
            ids[n_ids] = try buffer.aliasBuffer(&m.verify_tokens, k * @sizeOf(u32), @sizeOf(u32));
            n_ids += 1;
        }
        var cmd: command.CudaCommand = undefined;
        var k = from;
        while (k < n) : (k += 1) {
            const i = k - from;
            const token: DraftToken = if (k == from) .{ .host = tokens[k] } else .{ .device = .{ .ids = &ids[i - 1], .gather = gather } };
            cmd = try self.q4MtpDraftRecord(token, pos + k, &ids[i]);
            if (k + 1 < n) self.submit(cmd);
        }
        if (self.host_preds.len == 0) self.host_preds = try buffer.allocHost(u32, mtp_max_verify);
        // Dispatches reach the stream as they are recorded (q4MtpDraft's one
        // sync relies on it too), so the copy follows the last draft's argmax.
        buffer.downloadAsync(self.ctx, &m.verify_tokens, std.mem.sliceAsBytes(self.host_preds[0 .. n + 1]));
        cmd.commitAndWait();
        self.drainPending();
        try self.checkExecution();
        @memcpy(tokens[from + 1 .. n + 1], self.host_preds[from + 1 .. n + 1]);
        return true;
    }

    /// Run `tokens` through the target at `pos`, recording the recurrent
    /// state after each row, and return each row's greedy next token. Their
    /// residual rows stay in the MTP state's `target`.
    fn q4MtpVerify(self: *ForwardCuda, tokens: []const u32, pos: u32, predictions: *[mtp_max_verify]u32) !void {
        const d = self.d;
        const T: u32 = @intCast(tokens.len);
        std.debug.assert(T >= 2 and T <= mtp_max_verify);
        const st = &self.q4.?;
        const m = &self.mtp.?;
        const q = &m.q4.?;
        const head = self.model.get("output.weight") orelse return error.MissingTensor;

        const long = T > q4_verify_btok_max_rows;
        // A long verify snapshots the state and scans with prefill's kernels.
        if (long) try self.settleSsmRollback();
        self.waitPending();
        @memcpy(m.conv_off_snapshot, self.conv_off[0..d.n_layers]);
        m.pp_used = false;
        var cmd = try command.beginCommand(self.ctx);
        st.pleSnapshot(self, &cmd, &q.ple_snap);
        if (long) for (0..d.n_layers) |li| {
            if (self.layer_is_attn[li]) continue;
            self.copyDispatch(&cmd, &self.ssm_state[li], &q.snap_rec[li], d.ssm_state_len);
            self.copyDispatch(&cmd, &self.ssm_conv_state[li], &q.snap_conv[li], d.conv_state_len);
        };
        if (self.dflash) |*df| {
            var tapped: [mtp_max_verify]qwen4_dflash.Row = undefined;
            for (tapped[0..T], 0..) |*row, i| row.* = .{ .slot = self.activeSlot(), .position = pos + @as(u32, @intCast(i)) };
            try df.openTaps(&cmd, tapped[0..T]);
        }
        self.submit(cmd);

        const saved_spec = self.use_spec_btok;
        const saved_capture = self.capture_spec_state;
        defer {
            self.use_spec_btok = saved_spec;
            self.capture_spec_state = saved_capture;
        }
        self.use_spec_btok = !long;
        self.capture_spec_state = !long;
        // A short verify's block combines may run in the next mixer's launch.
        self.hc_tok_fuse = !long and self.use_hc_norm_down_up_tok;
        defer self.hc_tok_fuse = false;
        // Its mixer launches may go early (verify_early_hc), past 4 rows only
        // with qwen4_wide_rows.cu's kernels.
        self.verify_early_hc = !long and (T <= 4 or self.use_rows_kernels) and self.use_verify_early_hc;
        defer self.verify_early_hc = false;
        // The tail below is stream-ordered behind the layers; its sync covers them.
        try self.prefillLayersBatched(tokens, pos, false);
        // Every recurrent layer's scan replayed the last rejection's rows.
        if (m.pp_pending > 0 and std.mem.indexOfScalar(bool, m.pp_pending_layer, true) == null) m.pp_pending = 0;

        const b = &self.batch.?;
        const sc = &st.batch.?;
        var logits_rows: [mtp_max_verify]CudaBuffer = undefined;
        var argmax_rows: [mtp_max_verify]CudaBuffer = undefined;
        var norm_rows: [mtp_max_verify]CudaBuffer = undefined;
        var n_alias: usize = 0;
        var n_norm: usize = 0;
        defer for (0..n_alias) |i| {
            buffer.freeBuffer(&logits_rows[i]);
            buffer.freeBuffer(&argmax_rows[i]);
        };
        defer for (norm_rows[0..n_norm]) |*nr| buffer.freeBuffer(nr);
        cmd = try command.beginCommand(self.ctx);
        if (self.dflash == null) self.copyDispatch(&cmd, &sc.res, &q.target, T * self.q4MtpWidth());
        st.mixDispatch(self, &cmd, sc, T, 0, .head, &b.norm, &b.hidden);
        if (self.activeSampler()) |s| {
            // Rows sample in order; each accepts its draft when the sample
            // equals it, and sampling stops at the first that does not.
            var r: u32 = 0;
            while (r < T) : (r += lmq4_max_t) {
                const n = @min(lmq4_max_t, T - r);
                var x_rows = try buffer.aliasBuffer(&b.norm, @as(usize, r) * d.n_embd * @sizeOf(f32), @as(usize, n) * d.n_embd * @sizeOf(f32));
                defer buffer.freeBuffer(&x_rows);
                var score_rows = try buffer.aliasBuffer(&m.verify_logits, @as(usize, r) * d.vocab * @sizeOf(f32), @as(usize, n) * d.vocab * @sizeOf(f32));
                defer buffer.freeBuffer(&score_rows);
                try self.headSampleDispatch(&cmd, s, &x_rows, &score_rows, n, r);
            }
            self.queueSampleReadback(T);
            cmd.commitAndWait();
            self.drainPending();
            try self.sampleRows(s, &b.norm, T, tokens[1..T], predictions[0..T]);
            try self.checkExecution();
            return;
        }
        if (self.hasHeadCopy() and T <= lmq4_max_t) {
            self.headArgmaxDispatch(&cmd, &b.norm, &m.verify_logits, T, d.vocab, false, &m.verify_argmax);
        } else if (self.hasHeadCopy()) {
            // Lookup drafts can verify more rows than one pre-pass scores:
            // score them in blocks. The full head's hipBLAS GEMM would need a
            // ~1 GB F16 copy of it, which a 128K context leaves no room for.
            var r: u32 = 0;
            while (r < T) : (r += lmq4_max_t) {
                const n = @min(lmq4_max_t, T - r);
                norm_rows[n_norm] = try buffer.aliasBuffer(&b.norm, @as(usize, r) * d.n_embd * @sizeOf(f32), @as(usize, n) * d.n_embd * @sizeOf(f32));
                n_norm += 1;
                logits_rows[n_alias] = try buffer.aliasBuffer(&m.verify_logits, @as(usize, r) * d.vocab * @sizeOf(f32), @as(usize, n) * d.vocab * @sizeOf(f32));
                argmax_rows[n_alias] = buffer.aliasBuffer(&m.verify_argmax, @as(usize, r) * @sizeOf(u32), @as(usize, n) * @sizeOf(u32)) catch |err| {
                    buffer.freeBuffer(&logits_rows[n_alias]);
                    return err;
                };
                n_alias += 1;
                self.headArgmaxDispatch(&cmd, &norm_rows[n_norm - 1], &logits_rows[n_alias - 1], n, d.vocab, false, &argmax_rows[n_alias - 1]);
            }
        } else {
            self.gemmDispatchPrefillImpl(&cmd, head, &b.norm, &m.verify_logits, d.vocab, d.n_embd, T, false);
            for (0..T) |t| {
                logits_rows[t] = try buffer.aliasBuffer(&m.verify_logits, t * d.vocab * @sizeOf(f32), d.vocab * @sizeOf(f32));
                argmax_rows[t] = try buffer.aliasBuffer(&m.verify_argmax, t * @sizeOf(u32), @sizeOf(u32));
                n_alias += 1;
                self.argmaxDispatchFrom(&cmd, &logits_rows[t], &argmax_rows[t]);
            }
        }
        // One sync: the predictions come back in the same stream wait.
        if (self.host_preds.len == 0) self.host_preds = try buffer.allocHost(u32, mtp_max_verify);
        buffer.downloadAsync(self.ctx, &m.verify_argmax, std.mem.sliceAsBytes(self.host_preds[0..T]));
        cmd.commitAndWait();
        self.drainPending();
        @memcpy(predictions[0..T], self.host_preds[0..T]);
        try self.checkExecution();
        // Each verify row is meant to match a decode step at its position bit
        // for bit: the hashes line up with a plain decode's (rows=1) lines.
        if (logitsHashOn() and self.hasHeadCopy() and T <= lmq4_max_t) for (0..T) |r| {
            var xr = try buffer.aliasBuffer(&b.norm, r * d.n_embd * @sizeOf(f32), d.n_embd * @sizeOf(f32));
            defer buffer.freeBuffer(&xr);
            var sr = try buffer.aliasBuffer(&m.verify_logits, r * d.vocab * @sizeOf(f32), d.vocab * @sizeOf(f32));
            defer buffer.freeBuffer(&sr);
            self.logLogitsHash(&xr, &sr, pos + @as(u32, @intCast(r)), if (self.q4_slots) |qs| qs.active else 0, T, predictions[r]);
        };
    }

    /// After a long verify rejected a draft: restore the target's recurrent,
    /// convolution and PLE state from before it, then run the committed
    /// `tokens` through the target again to advance that state. Their K/V
    /// and residual rows from the verify are already final.
    fn q4MtpReplay(self: *ForwardCuda, tokens: []const u32, pos: u32) !void {
        const d = self.d;
        const st = &self.q4.?;
        const m = &self.mtp.?;
        const q = &m.q4.?;
        self.waitPending();
        // A captured decode graph holds the live state's device pointers, so
        // it keeps them and takes a copy; otherwise the buffers trade places.
        const swap = self.graph == null;
        var cmd = try command.beginCommand(self.ctx);
        st.pleRestore(self, &cmd, &q.ple_snap);
        for (0..d.n_layers) |li| {
            if (self.layer_is_attn[li]) continue;
            self.conv_off[li] = m.conv_off_snapshot[li];
            if (swap) {
                std.mem.swap(CudaBuffer, &q.snap_rec[li], &self.ssm_state[li]);
                std.mem.swap(CudaBuffer, &q.snap_conv[li], &self.ssm_conv_state[li]);
            } else {
                self.copyDispatch(&cmd, &q.snap_rec[li], &self.ssm_state[li], d.ssm_state_len);
                self.copyDispatch(&cmd, &q.snap_conv[li], &self.ssm_conv_state[li], d.conv_state_len);
            }
        }
        self.submit(cmd);
        const saved_spec = self.use_spec_btok;
        const saved_capture = self.capture_spec_state;
        defer {
            self.use_spec_btok = saved_spec;
            self.capture_spec_state = saved_capture;
        }
        self.use_spec_btok = tokens.len <= q4_verify_btok_max_rows;
        self.capture_spec_state = false;
        try self.prefillLayersBatched(tokens, pos, true);
        self.waitPending();
        try self.checkExecution();
    }

    /// A catch-up's tokens: on the host, or the ids that slot passes kept on
    /// the device.
    const CatchupTokens = union(enum) {
        host: []const u32,
        device: struct { ids: *const CudaBuffer, n: u32, gather: EmbedGather },

        fn len(self: CatchupTokens) u32 {
            return switch (self) {
                .host => |t| @intCast(t.len),
                .device => |t| t.n,
            };
        }
    };

    /// Run the MTP block's attention over committed `tokens` at `base`,
    /// pairing token t with h row t - 1 (`h0` row `h0_row` for the first,
    /// then `h` from row `h_row`), to write its K/V and indexer keys. At most
    /// `q4_mtp_catchup_rows` tokens. Without `sync` the work is only queued:
    /// the caller syncs the stream before reusing the staged embeddings.
    fn q4MtpCatchup(self: *ForwardCuda, tokens: CatchupTokens, h0: *const CudaBuffer, h0_row: u32, h: *const CudaBuffer, h_row: u32, base: u32, sync: bool) !void {
        const d = self.d;
        const T = tokens.len();
        if (T == 0) return;
        const L = d.n_layers;
        const st = &self.q4.?;
        const q = &self.mtp.?.q4.?;
        std.debug.assert(T <= q.cap);
        // eh_proj runs one row per token and stream. Growing the batch also
        // replaces the target's scratch, so the prime sizes its passes to fit.
        // Growing frees buffers that queued work may still read.
        if (self.batch == null or self.batch.?.t_cap < T * st.layout.hc) {
            self.waitPending();
            _ = try self.ensureBatch(T * st.layout.hc);
        }
        const b = &self.batch.?;
        if (sync) self.waitPending();
        try self.stageTurns(base, base + T);
        switch (tokens) {
            .host => |ids| try self.uploadEmbeddings(ids, base, &b.hidden, if (sync) .synced else .catchup),
            .device => |t| {
                const push = EmbedPush{ .K = d.n_embd, .vocab = d.vocab };
                var embed = try command.beginCommand(self.ctx);
                embed.dispatch(t.gather.pipe, .{ d.n_embd / 256, T, 1 }, .{ 256, 1, 1 }, &.{ t.gather.weight, t.ids, &b.hidden }, &push, @sizeOf(EmbedPush), 0);
                self.submit(embed);
            },
        }

        // The block runs on its own scratch; the target's stays readable.
        std.mem.swap(?qwen4_cuda.Scratch, &st.batch, &q.sc);
        defer std.mem.swap(?qwen4_cuda.Scratch, &st.batch, &q.sc);
        const sc = &st.batch.?;
        const saved_spec = self.use_spec_btok;
        defer self.use_spec_btok = saved_spec;
        self.use_spec_btok = T * st.layout.hc <= q4_catchup_btok_max_rows;

        var cmd = try command.beginCommand(self.ctx);
        st.mtpInputDispatch(&cmd, &b.hidden, h0, h0_row, h, h_row, &self.layer(L, "nextn.enorm.weight").gpu_buffer, &self.layer(L, "nextn.hnorm.weight").gpu_buffer, &q.ehin, T);
        try self.q4MtpProjection(&cmd, &sc.res, T);
        qwen4_cuda.State.resetScratch(sc);
        self.submit(cmd);
        // Only the K/V and indexer keys persist, so the pass stops there.
        self.attn_kv_only = envFlag("ZINC_MTP_CATCHUP_KV_ONLY", true);
        defer self.attn_kv_only = false;
        try self.attentionLayerBatched(L, T, b, base);
        if (sync) self.waitPending();
    }

    /// The MTP block's eh_proj over the `T` tokens in `Q4Mtp.ehin`, into their
    /// residual streams `res`. Each btok row's sum is dmmv_q8_0_fast's
    /// whatever the row count, so it may run in launches of any size with the
    /// same bits. Past 8 rows the single-row btok kernels re-read every row's
    /// activations per weight row (281 us for 16 rows on the R9700), while the
    /// four-row r4 kernel takes 4 rows in about 20 us: 3 tokens or more run one
    /// launch per token's hc rows instead. ZINC_MTP_CATCHUP_SPLIT=0 keeps one
    /// launch.
    fn q4MtpProjection(self: *ForwardCuda, cmd: *command.CudaCommand, res: *const CudaBuffer, T: u32) !void {
        const n = self.d.n_embd;
        const hc = self.q4.?.layout.hc;
        const x = &self.mtp.?.q4.?.ehin;
        const eh = self.layer(self.d.n_layers, "nextn.eh_proj.weight");
        const rows = T * hc;
        if (!self.use_spec_btok or rows <= 8 or hc < 2 or hc > 8 or eh.info.type_ != .q8_0 or !catchupSplitOn()) {
            self.gemmDispatchPrefill(cmd, eh, x, res, n, 2 * n, rows);
            return;
        }
        const part = @as(usize, hc) * n * @sizeOf(f32);
        for (0..T) |t| {
            var from = try buffer.aliasBuffer(x, t * 2 * part, 2 * part);
            defer buffer.freeBuffer(&from);
            var to = try buffer.aliasBuffer(res, t * part, part);
            defer buffer.freeBuffer(&to);
            self.gemmDispatchPrefill(cmd, eh, &from, &to, n, 2 * n, hc);
        }
    }

    /// Prime the MTP block over prompt positions [base, base + len) from the
    /// target residual rows a batched prefill left in the Qwen4 scratch.
    fn q4MtpPrimeRange(self: *ForwardCuda, tokens: []const u32, base: u32) !bool {
        _ = try self.ensureMtpState();
        const st = &self.q4.?;
        const m = &self.mtp.?;
        const q = &m.q4.?;
        const T: u32 = @intCast(tokens.len);
        if (self.dflash != null) {
            m.primed = true; // it drafts instead, and has seen the prompt
            return true;
        }
        if (st.batch == null or st.batch.?.cap < T) return false;
        // A copy of the handle: the catch-up swaps the scratch the optional holds.
        const res_buf = st.batch.?.res;
        const res = &res_buf;
        const rows = @max(@as(u32, 1), @min(q.cap, self.batch.?.t_cap / st.layout.hc));
        var start: u32 = 0;
        while (start < T) {
            const end = @min(T, start + rows);
            // Token t pairs with the residual of t - 1; the prompt's first with zeros.
            if (start == 0) {
                const h0 = if (base == 0) &q.zero else self.q4MtpPending();
                try self.q4MtpCatchup(.{ .host = tokens[start..end] }, h0, 0, res, 0, base, true);
            } else {
                try self.q4MtpCatchup(.{ .host = tokens[start..end] }, res, start - 1, res, start, base + start, true);
            }
            start = end;
        }
        var cmd = try command.beginCommand(self.ctx);
        try self.copyRangeDispatch(&cmd, res, @as(usize, T - 1) * self.q4MtpWidth(), self.q4MtpPending(), 0, self.q4MtpWidth());
        cmd.commitAndWait();
        try self.checkExecution();
        m.primed = true;
        log.info("Qwen4 MTP enabled: {d} prompt rows primed, up to {d} drafts per cycle", .{ T, q4_mtp_head_max_draft });
        return true;
    }

    /// Draft the `length` - 1 tokens after each of `seeds` with the block
    /// drafter, in the same launches; its `pick` has them then. The head scores
    /// the first `vocab_rows` tokens, or more where the drafter wants them.
    fn q4BlockDrafts(self: *ForwardCuda, seeds: []const qwen4_dflash.Seed, length: u32, vocab_rows: u32) !void {
        const d = self.d;
        const df = &self.dflash.?;
        const gather = self.embedRowsGather() orelse return error.MissingTensor;
        const head = self.model.get("output.weight") orelse return error.MissingTensor;
        const target = qwen4_dflash.Target{ .embed_pipe = gather.pipe, .embed = gather.weight, .head = &head.gpu_buffer, .vocab = d.vocab };
        const rows = @max(vocab_rows, @min(d.vocab, qwen4_dflash.draft_vocab));
        var cmd = try command.beginCommand(self.ctx);
        try df.record(&cmd, target, seeds, length);
        var first: u32 = 0;
        while (first < df.proposals()) : (first += lmq4_max_t) {
            const n = @min(df.proposals() - first, lmq4_max_t);
            var part = try df.headPart(first, n, rows);
            defer part.deinit();
            self.lmQ2Dispatch(&cmd, &part.rows, &self.mtp.?.verify_logits, n, rows, true, null);
            const sp = LmQ4SamplePush{ .V = rows, .K = d.n_embd, .T = n, .k = 0, .cap = 0, .margin = 0, .anchor = 0 };
            cmd.dispatch(&self.pipes.lmq4_sample_top, .{ ceilDiv(rows, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &self.lmq2.?.est, &part.best, &part.best_row }, &sp, @sizeOf(LmQ4SamplePush), 0);
        }
        df.finish(&cmd, target, rows);
        cmd.commitAndWait();
        self.drainPending();
        try self.checkExecution();
    }

    /// Draft the tokens after tokens[0], the token at `pos`, with the block
    /// drafter: as many as should pay off, through the first EOS.
    /// @returns The number of drafts in `tokens`.
    fn q4BlockDraft(self: *ForwardCuda, pos: u32, limit: u32, eos_id: u32, tokens: *[mtp_max_verify]u32) !u32 {
        const m = &self.mtp.?;
        const n = qwen4_dflash.max_drafts;
        try self.q4BlockDrafts(&.{.{ .slot = self.activeSlot(), .position = pos, .token = tokens[0] }}, n + 1, m.draft_vocab.draftRows());
        var chance: [n]f32 = undefined;
        _ = self.dflash.?.pick(0, tokens[0], tokens[1..][0..n], &chance);
        const fixed = envU32("ZINC_MTP_DRAFTS", 0);
        const count = if (fixed > 0) @min(fixed, limit, n) else m.q4.?.block.choose(&chance, @min(limit, n));
        for (tokens[1..][0..count], 1..) |t, i| if (t == eos_id) return @intCast(i);
        return count;
    }

    fn q4MtpCycle(self: *ForwardCuda, seed: u32, pos: u32, max_drafts: u32, eos_id: u32) !MtpCycleResult {
        const m = &self.mtp.?;
        const q = &m.q4.?;
        const st = &self.q4.?;
        const width = self.q4MtpWidth();
        const pending = self.q4MtpPending();
        // A verify row costs more the more distinct experts the rows route to,
        // so the draft count follows the acceptance: ZINC_MTP_DRAFTS fixes it.
        const limit = @min(max_drafts, self.draftLimit());
        try self.holdRows(@min(self.max_ctx, pos + limit + 1));
        self.directLaunches(true);
        var cycle_timer = try host_io.Timer.start();
        var timer = try host_io.Timer.start();
        var tokens: [mtp_max_verify]u32 = @splat(0);
        tokens[0] = seed;
        // Text that repeats earlier context (code under edit, quotes) drafts
        // from the history; otherwise the MTP head drafts. Until a lookup
        // cycle has had every draft accepted, the head's first draft must
        // agree with the copy: a stray match then costs one draft step
        // instead of a verify.
        var copied: [mtp_max_draft]u32 = undefined;
        const n_copied = q.lookupDrafts(self.allocator, seed, pos, limit, eos_id, &copied);
        var n_drafted: u32 = 0;
        var lookup = false;
        var cmd: command.CudaCommand = undefined;
        var head_started = false;
        var block = false;
        if (n_copied > 0 and q.copies.lookup.trusted()) {
            lookup = true;
        } else if (self.dflash != null) {
            n_drafted = try self.q4BlockDraft(pos, limit, eos_id, &tokens);
            lookup = n_copied > 0 and tokens[1] == copied[0];
            block = !lookup;
            q.lookup_vetoed += @intFromBool(n_copied > 0 and block);
        } else if (n_copied > 0) {
            cmd = try command.beginCommand(self.ctx);
            self.copyDispatch(&cmd, pending, &m.h_input, width);
            self.submit(cmd);
            head_started = true;
            const first = try self.q4MtpDraft(seed, pos);
            if (first == copied[0]) {
                lookup = true;
            } else {
                tokens[1] = first;
                n_drafted = 1;
                q.lookup_vetoed += 1;
            }
        }
        if (lookup) {
            @memcpy(tokens[1 .. 1 + n_copied], copied[0..n_copied]);
            n_drafted = n_copied;
        } else if (!block and (n_drafted == 0 or tokens[n_drafted] != eos_id)) {
            const head_limit = @min(limit, q4_mtp_head_max_draft);
            const n_limit: u32 = if (host_io.getenv("ZINC_MTP_DRAFTS") != null)
                @min(head_limit, @max(@as(u32, 1), envU32("ZINC_MTP_DRAFTS", q4_mtp_head_max_draft)))
            else
                q.adapt.choose(head_limit);
            std.debug.assert(n_limit > 0);
            if (!head_started) {
                cmd = try command.beginCommand(self.ctx);
                self.copyDispatch(&cmd, pending, &m.h_input, width);
                self.submit(cmd);
            }
            if (n_limit - n_drafted >= 2 and draftChainOn() and try self.q4MtpDraftChain(&tokens, n_drafted, n_limit, pos)) {
                // The drafts after an EOS ran but are never verified.
                while (n_drafted < n_limit) {
                    n_drafted += 1;
                    if (tokens[n_drafted] == eos_id) break;
                }
            } else while (n_drafted < n_limit) {
                const draft = try self.q4MtpDraft(tokens[n_drafted], pos + n_drafted);
                n_drafted += 1;
                tokens[n_drafted] = draft;
                if (draft == eos_id) break;
            }
        }
        const draft_ns = timer.lap();
        m.draft_ns += draft_ns;

        const verify_rows = n_drafted + 1;
        var predictions: [mtp_max_verify]u32 = @splat(0);
        try self.q4MtpVerify(tokens[0..verify_rows], pos, &predictions);
        const target_ns = timer.lap();
        m.target_ns += target_ns;

        var accepted: u32 = 0;
        while (accepted < n_drafted and predictions[accepted] == tokens[accepted + 1]) : (accepted += 1) {}
        const committed = accepted + 1;
        if (self.dflash) |*df| {
            df.keepTaps(self.activeSlot(), tokens[0..committed]);
            df.closeTaps();
        }
        if (committed < verify_rows and verify_rows > q4_verify_btok_max_rows) {
            try self.q4MtpReplay(tokens[0..committed], pos);
        } else if (committed < verify_rows) {
            try self.mtpRestoreTarget(committed);
            cmd = try command.beginCommand(self.ctx);
            st.pleRewind(&cmd, &st.batch.?, &q.ple_snap, committed);
            self.submit(cmd);
        }
        m.restore_ns += timer.lap();

        // The committed tokens pair with the previous pending residual, then
        // with the verify rows before them. Nothing here is read back: the
        // next draft's or verify's stream sync covers it, so the host moves on
        // (restore and catch-up times count host work only).
        if (self.dflash == null) {
            try self.q4MtpCatchup(.{ .host = tokens[0..committed] }, pending, 0, &q.target, 0, pos, false);
            cmd = try command.beginCommand(self.ctx);
            try self.copyRangeDispatch(&cmd, &q.target, @as(usize, committed - 1) * width, pending, 0, width);
            self.submit(cmd);
        }
        if (self.q4_slots) |s| if (s.drafts) |*dr| {
            dr.slot[s.active].covered = pos + committed;
            std.debug.assert(dr.slot[s.active].rows == 1);
            dr.history_len = pos + committed;
        };
        m.catchup_ns += timer.lap();

        q.commitDrafts(self.allocator, tokens[1..committed], lookup, n_drafted);
        m.draft_vocab.observe(tokens[0..committed]);
        if (lookup) {
            q.lookup_cycles += 1;
            q.lookup_drafted += n_drafted;
            q.lookup_accepted += accepted;
            if (q.adapt_log) std.debug.print("mtp-lookup drafts={d} accepted={d} ms={d:.3}\n", .{ n_drafted, accepted, @as(f32, @floatFromInt(cycle_timer.read())) / 1e6 });
        } else if (block) {
            q.block.observe(n_drafted, @as(f32, @floatFromInt(target_ns)) / 1e6, @as(f32, @floatFromInt(draft_ns)) / 1e6);
            if (q.adapt_log) std.debug.print("block-draft drafts={d} accepted={d} draft_ms={d:.3} ms={d:.3}\n", .{ n_drafted, accepted, @as(f32, @floatFromInt(draft_ns)) / 1e6, @as(f32, @floatFromInt(cycle_timer.read())) / 1e6 });
        } else {
            // The MTP head's cost and acceptance estimates see its own cycles only.
            const elapsed_ms = @as(f32, @floatFromInt(cycle_timer.read())) / 1e6;
            q.adapt.observe(n_drafted, accepted, elapsed_ms);
            if (q.adapt_log) q.adapt.log(n_drafted, accepted, elapsed_ms);
        }
        m.cycles += 1;
        m.drafted += n_drafted;
        m.accepted += accepted;
        try self.checkExecution();
        var drafts: [mtp_max_draft]u32 = @splat(0);
        @memcpy(drafts[0..n_drafted], tokens[1..verify_rows]);
        return .{ .next_token = predictions[accepted], .n_drafted = n_drafted, .n_accepted = accepted, .drafts = drafts };
    }

    fn slotPrefillOptions(self: *const ForwardCuda) prefill_policy.SlotOptions {
        return .{
            .rocm = is_rocm,
            .moe = self.d.n_experts > 0,
            .slots = self.n_slots,
            .kv_f32 = !self.q8_kv_arith,
            .b1_matvec = b1MatvecOn(),
        };
    }

    pub fn useCliMoeSlotPrefill(self: *const ForwardCuda, tokens: usize) bool {
        var options = self.slotPrefillOptions();
        // A Qwen4 slot prefills with the one-sequence prefill on its own state
        // (prefillBatchedSlot), so it routes a prompt as one slot does. Else a
        // prompt under 32 tokens would prefill token by token in a slot and
        // batched alone, and the two would decode differently.
        if (self.q4 != null) options.slots = 1;
        return prefill_policy.useCliMoeSlotPrefill(tokens, options);
    }

    /// Batched prefill that writes KV cache + SSM state into the given slot's
    /// per-sequence region (instead of the single-seq scratch). Used by the
    /// serve engine so server-mode prefill gets the 5× batched-GEMM speedup
    /// instead of falling back to per-token decodeBatch (B=1).
    pub fn prefillBatchedSlot(self: *ForwardCuda, tokens: []const u32, slot: u32) !u32 {
        try self.settleSsmRollback();
        if (self.q4 != null) {
            try self.useQ4Slot(slot);
            return self.prefillBatched(tokens);
        }
        const d = self.d;
        const f4 = @sizeOf(f32);
        const T: u32 = @intCast(tokens.len);
        if (self.kv_k_slots == null) return error.SlotStateNotAllocated;

        // Save the descriptors, not just slices into the arrays being replaced.
        const saved_kv_k = try self.allocator.dupe(CudaBuffer, self.kv_k);
        defer self.allocator.free(saved_kv_k);
        const saved_kv_v = try self.allocator.dupe(CudaBuffer, self.kv_v);
        defer self.allocator.free(saved_kv_v);
        const saved_ssm = try self.allocator.dupe(CudaBuffer, self.ssm_state);
        defer self.allocator.free(saved_ssm);
        const saved_conv = try self.allocator.dupe(CudaBuffer, self.ssm_conv_state);
        defer self.allocator.free(saved_conv);
        const saved_conv_off = try self.allocator.dupe(u32, self.conv_off);
        defer self.allocator.free(saved_conv_off);
        @memset(self.conv_off, 0);
        for (0..d.n_layers) |li| {
            if (self.layer_is_attn[li]) {
                self.kv_k[li] = std.mem.zeroes(CudaBuffer);
                self.kv_v[li] = std.mem.zeroes(CudaBuffer);
            } else {
                self.ssm_state[li] = std.mem.zeroes(CudaBuffer);
                self.ssm_conv_state[li] = std.mem.zeroes(CudaBuffer);
            }
        }

        // Alias KV/SSM state to the slot's per-sequence region.
        var alias_err: ?anyerror = null;
        L_alias: for (0..d.n_layers) |li| {
            const L: u32 = @intCast(li);
            if (self.layer_is_attn[L]) {
                const kv_off = try self.kv_format.bytes(@as(usize, slot) * self.slot_ctx, d.kv_dim);
                self.kv_k[L] = buffer.aliasBuffer(&self.kv_k_slots.?[L], kv_off, try self.kv_format.bytes(T, d.kv_dim)) catch |e| {
                    alias_err = e;
                    break :L_alias;
                };
                self.kv_v[L] = buffer.aliasBuffer(&self.kv_v_slots.?[L], kv_off, try self.kv_format.bytes(T, d.kv_dim)) catch |e| {
                    alias_err = e;
                    break :L_alias;
                };
            } else {
                self.ssm_state[L] = buffer.aliasBuffer(&self.ssm_state_slots.?[L], self.slotStateOffsetBytes(slot), d.ssm_state_len * f4) catch |e| {
                    alias_err = e;
                    break :L_alias;
                };
                self.ssm_conv_state[L] = buffer.aliasBuffer(&self.ssm_conv_slots.?[L], self.slotConvOffsetBytes(slot), d.conv_state_len * f4) catch |e| {
                    alias_err = e;
                    break :L_alias;
                };
            }
        }
        if (alias_err) |e| {
            self.restorePrefillAliases(saved_kv_k, saved_kv_v, saved_ssm, saved_conv, d.n_layers);
            @memcpy(self.conv_off, saved_conv_off);
            return e;
        }

        // Short single-slot MoE must retain the CLI's warp scan as well as its
        // batching choice. The B=1 decoder uses the serial chain; forcing the
        // block scan here changed its continuation despite identical weights.
        // Other F32 slot batches keep the batched-decode reduction. Q8 retains
        // the prefill reduction shared with its MTP path.
        const saved_force_block_ssm = self.force_block_ssm;
        self.force_block_ssm = !self.q8_kv_arith and !self.useCliMoeSlotPrefill(tokens.len);
        defer self.force_block_ssm = saved_force_block_ssm;
        const tok = self.prefillBatched(tokens) catch |err| {
            self.restorePrefillAliases(saved_kv_k, saved_kv_v, saved_ssm, saved_conv, d.n_layers);
            @memcpy(self.conv_off, saved_conv_off);
            return err;
        };

        self.restorePrefillAliases(saved_kv_k, saved_kv_v, saved_ssm, saved_conv, d.n_layers);
        @memcpy(self.conv_off, saved_conv_off);
        try self.checkExecution();
        return tok;
    }

    fn restorePrefillAliases(self: *ForwardCuda, saved_kk: []CudaBuffer, saved_vv: []CudaBuffer, saved_ss: []CudaBuffer, saved_cc: []CudaBuffer, n_layers: u32) void {
        var i: u32 = 0;
        while (i < n_layers) : (i += 1) {
            // Only free the buffers that were actually aliased (per layer type).
            // Attention layers: kv_k/kv_v aliased; ssm_state/conv untouched.
            // SSM layers: ssm_state/conv aliased; kv_k/kv_v untouched.
            if (self.layer_is_attn[i]) {
                buffer.freeBuffer(&self.kv_k[i]);
                buffer.freeBuffer(&self.kv_v[i]);
            } else {
                buffer.freeBuffer(&self.ssm_state[i]);
                buffer.freeBuffer(&self.ssm_conv_state[i]);
            }
        }
        @memcpy(self.kv_k, saved_kk);
        @memcpy(self.kv_v, saved_vv);
        @memcpy(self.ssm_state, saved_ss);
        @memcpy(self.ssm_conv_state, saved_cc);
    }
    /// GEMM over all T tokens; the deinterleave-gate, per-head q/k norm, RoPE,
    /// KV-write, causal attention and sigmoid-gate are each ONE batched launch
    /// over all T tokens (Effort 26 T0), bit-identical to the old per-token loop
    /// (token t at sequence position t). qwen35-9b pp512 +32% vs per-token.
    fn attentionLayerBatched(self: *ForwardCuda, L: u32, T: u32, b: *BatchScratch, base_position: u32) !void {
        const d = self.d;
        const ctx = self.ctx;
        const wq = self.layer(L, "attn_q.weight");
        const wk = self.layer(L, "attn_k.weight");
        const wv = self.layer(L, "attn_v.weight");
        const wqn = self.layer(L, "attn_q_norm.weight");
        const wkn = self.layer(L, "attn_k_norm.weight");
        const wo = self.layer(L, "attn_output.weight");

        var cmd = try command.beginCommand(ctx);
        const wq_uses_q8 = self.prefillUsesQ8(wq, 2 * d.q_dim, T);
        const norm_q8_ready = self.blockInputPrefill(&cmd, L, "attn_norm.weight", .attn, T, b, &b.norm, wq_uses_q8);
        self.beginAct16Scope();
        const kv_only = self.attn_kv_only;
        // A Qwen4 verify or catch-up batch runs its Q8_0 Q, K and V (K and V
        // alone for a catch-up) in one launch, as decode does (dmmv_multi4),
        // instead of a launch per projection: the same values, bit for bit
        // (multi4BtokDispatch). ZINC_QKV_MULTI=0 keeps the separate launches.
        // A catch-up of one token, after a rejected first draft, takes
        // decode's launch: its separate launches are hipBLAS's, on weights
        // converted for each call, and sum in another order.
        const qkv_multi = self.q4 != null and self.use_qkv_multi and self.use_spec_btok and (T >= 2 or kv_only) and T <= 8 and
            !norm_q8_ready and (kv_only or wq.info.type_ == .q8_0) and wk.info.type_ == .q8_0 and wv.info.type_ == .q8_0 and
            d.n_embd % 32 == 0 and (2 * d.q_dim) % 4 == 0 and d.kv_dim % 4 == 0;
        // Slot rows have a position each (q4RowsFrontend).
        const rope: qwen4_cuda.Rope = if (self.q4_rows.len == 0) try self.ropeOver(base_position, T) else .{ .inv_freq = &self.inv_freq, .dim = d.rope_dim };
        // Qwen4 QSA: index these tokens' keys and select blocks for the
        // tokens past the indexer budget. A short verify's indexer launches
        // beside the projections, ahead of them.
        const indexed: ?bool = if (qkv_multi and self.q4_rows.len == 0) self.q4.?.qsaDispatchEarly(self, &cmd, L, &b.norm, T, base_position, rope, kv_only) else null;
        if (qkv_multi) {
            const mp = DmmvMultiPush{ .K = d.n_embd, .rows = if (kv_only) .{ 0, d.kv_dim, d.kv_dim, 0 } else .{ 2 * d.q_dim, d.kv_dim, d.kv_dim, 0 }, .types = .{ 0, 0, 0, 0 } };
            const w = [4]*const CudaBuffer{ &wq.gpu_buffer, &wk.gpu_buffer, &wv.gpu_buffer, &wv.gpu_buffer };
            const y = [4]*const CudaBuffer{ &b.qfull, &b.k, &b.v, &b.v };
            if (T == 1) self.multi4Dispatch(&cmd, &mp, w, &b.norm, y) else self.multi4BtokDispatch(&cmd, w, &b.norm, y, mp, T);
        } else if (!kv_only) self.gemmDispatchPrefillImpl(&cmd, wq, &b.norm, &b.qfull, 2 * d.q_dim, d.n_embd, T, norm_q8_ready);
        // Without the Q projection the K one quantizes the activations itself,
        // unless the norm already did.
        const reuse_q8_qk = prefillQ8ReuseOn() and
            (if (kv_only) norm_q8_ready else wq_uses_q8) and self.prefillUsesQ8(wk, d.kv_dim, T);
        const use_spec_kv_pair = self.use_spec_btok and T >= 2 and T <= mtp_qwen3_max_verify and mtpQ8TypeOn(0) and reuse_q8_qk and
            wk.info.type_ == .q4_k and wv.info.type_ == .q4_k;
        if (qkv_multi) {
            // done above
        } else if (use_spec_kv_pair) {
            self.dmmvQ4PairQ8Spec(&cmd, &wk.gpu_buffer, &wv.gpu_buffer, &b.k, &b.v, d.kv_dim, d.kv_dim, d.n_embd, T);
        } else {
            self.gemmDispatchPrefillNext(&cmd, wk, &b.norm, &b.k, d.kv_dim, d.n_embd, T, reuse_q8_qk);
            const reuse_q8_qkv = reuse_q8_qk and self.prefillUsesQ8(wv, d.kv_dim, T);
            self.gemmDispatchPrefillNext(&cmd, wv, &b.norm, &b.v, d.kv_dim, d.n_embd, T, reuse_q8_qkv);
        }
        if (self.q4_rows.len != 0) {
            self.endAct16Scope();
            // Qwen4 slot rows: each row's front-end, QSA and attention are
            // decode's, at its own position on its own slot.
            std.debug.assert(!kv_only and T == self.q4_rows.len);
            const front = self.q4RowsFrontend(&cmd, L, b, &wqn.gpu_buffer, &wkn.gpu_buffer);
            // Every row's attention gates its own output in its last launch
            // (use_slot_attn_gate), so no sigmoid_mul over the rows follows.
            const gate: ?*const CudaBuffer = if (self.use_slot_attn_gate) &b.attn_gate else null;
            var taken = self.q4RowsAttention(&cmd, L, b, &wqn.gpu_buffer, &wkn.gpu_buffer, front, gate);
            if (front) taken |= self.q4RowsDense(&cmd, L, b, taken, gate);
            for (self.q4_rows, self.q4_row_views, 0..) |row, *v, r| {
                if (taken & (@as(u32, 1) << @intCast(r)) != 0) continue;
                self.selectQ4Slot(row.slot);
                v.swapDecodeScratch(self);
                // gate_buf and attn_out_buf are this row's views here.
                const gated = self.attentionDecodeCore(&cmd, L, row.pos, &wqn.gpu_buffer, &wkn.gpu_buffer, !front, if (gate != null) &self.gate_buf else null, null);
                if (gate != null and !gated) {
                    const sm = SigmoidMulPush{ .N = d.q_dim };
                    cmd.dispatch(&self.pipes.sigmoid_mul, .{ ceilDiv(d.q_dim, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &self.attn_out_buf, &self.gate_buf, &self.attn_out_buf }, &sm, @sizeOf(SigmoidMulPush), 0);
                }
                v.swapDecodeScratch(self);
            }
            self.attentionLayerBatchedOut(&cmd, wo, T, b, gate != null);
            return;
        }
        // The indexer's K and Q projections read the attention's input, so
        // they are still in its act16 scope.
        const qsa = indexed orelse if (self.q4) |*state| state.qsaDispatch(self, &cmd, L, &b.norm, T, base_position, rope, kv_only) else false;
        self.endAct16Scope();

        // Effort 26 T0: batched attention inner — each of the per-token ops below
        // is collapsed into ONE launch over all T tokens (grid.y = T, or grid.x
        // scaled by T for the per-head norms), bit-identical to the per-token loop
        // (token t at sequence position t). Kernels in a stream run in order, so
        // the batched KV write completes before the causal attention reads it.
        // Verification has only 2..4 rows: reuse decode's fused front-end,
        // with grid.y selecting consecutive tokens and absolute KV positions.
        // Keep the separate launches as an exact A/B reference.
        // Qwen4 prompt chunks take the same launch (ZINC_PREFILL_FUSED_ATTN=0
        // keeps the separate launches below): its norm, rotation and KV write
        // are theirs, value for value.
        const fused_front = if (self.capture_spec_state)
            self.use_mtp_fused_attn
        else
            self.q4 != null and envFlag("ZINC_PREFILL_FUSED_ATTN", true);
        // It has one position a token. A chunk with pictures takes the sparse
        // attention below, which has a form for them, or the separate launches.
        const fused_rows = fused_front and rope.turn.table == null;
        // A prompt chunk's sparse attention over the Q8 cache does the queries'
        // part of that launch itself, and the gate and the F16 rounding of what
        // the out projection reads (sparseAttentionFused, bit for bit the same).
        const sparse_shape = qwen4_cuda.AttnShape{ .head_dim = d.head_dim, .n_head = d.n_head, .n_kv_head = d.n_kv_head, .scale_bits = 0, .sink_offset = L * d.n_head };
        const attn_fused = !kv_only and fused_front and self.kv_format == .q8 and self.use_fused_attn_frontend_q8 and T >= envU32("ZINC_QSA_SPARSE_ATTN_MIN_T", 16) and
            self.q4 != null and self.q4.?.fusedAttentionTakes(sparse_shape, d.rope_dim, T, base_position, qsa) and self.projReadsAct16Only(wo, d.n_embd, d.q_dim, T);
        if (attn_fused) {
            self.q4.?.sparseAttentionFused(&cmd, .{
                .q_gate = &b.qfull,
                .k = &b.k,
                .v = &b.v,
                .q_norm = &wqn.gpu_buffer,
                .k_norm = &wkn.gpu_buffer,
                .rope = rope,
                .turn = &b.q, // no launch writes the queries out
                .cache_k = &self.kv_k[L],
                .cache_v = &self.kv_v[L],
                .sinks = &self.sinks,
                .out = &b.act_f16,
            }, d.rms_eps, sparse_shape, T, base_position, qsa);
        } else if (!kv_only and self.kv_format == .f32 and fused_rows and self.use_fused_attn_frontend) {
            const qkv = QwenQkvPush{
                .head_dim = d.head_dim,
                .eps = d.rms_eps,
                .rope_dim = d.rope_dim,
                .n_head = d.n_head,
                .n_kv_head = d.n_kv_head,
                .position = base_position +% rope.turn.shift,
                .kv_offset = base_position * d.kv_dim,
            };
            cmd.dispatch(&self.pipes.qwen_norm_rope_qkv, .{ d.n_head + 2 * d.n_kv_head, T, 1 }, .{ 256, 1, 1 }, &.{ &b.qfull, &b.k, &b.v, &wqn.gpu_buffer, &wkn.gpu_buffer, &self.inv_freq, &b.q, &b.attn_gate, &self.kv_k[L], &self.kv_v[L] }, &qkv, @sizeOf(QwenQkvPush), d.head_dim * @sizeOf(f32));
        } else if (!kv_only and fused_rows and self.use_fused_attn_frontend_q8) {
            // The same for the Q8 cache: one launch for the verify rows.
            const qkv = QwenQkvQ8Push{ .head_dim = d.head_dim, .eps = d.rms_eps, .rope_dim = d.rope_dim, .n_head = d.n_head, .n_kv_head = d.n_kv_head, .position = base_position, .shift = rope.turn.shift };
            cmd.dispatch(&self.pipes.qwen_norm_rope_qkv_q8, .{ d.n_head + 2 * d.n_kv_head, T, 1 }, .{ 256, 1, 1 }, &.{ &b.qfull, &b.k, &b.v, &wqn.gpu_buffer, &wkn.gpu_buffer, &self.inv_freq, &b.q, &b.attn_gate, &self.kv_k[L], &self.kv_v[L] }, &qkv, @sizeOf(QwenQkvQ8Push), d.head_dim * @sizeOf(f32));
        } else {
            const rms_h = RmsPush{ .N = d.head_dim, .eps = d.rms_eps };
            if (!kv_only) {
                // Deinterleave the packed [Q|gate] projection for all T tokens.
                const deint = DeintBatchPush{ .head_dim = d.head_dim, .n_head = d.n_head, .T = T };
                cmd.dispatch(&self.pipes.deinterleave_batched, .{ ceilDiv(d.q_dim, 256), T, 1 }, .{ 256, 1, 1 }, &.{ &b.qfull, &b.q, &b.attn_gate }, &deint, @sizeOf(DeintBatchPush), 0);
                // Per-head q/k RMS norm: one block per (token, head) row of head_dim.
                cmd.dispatch(&self.pipes.rms_norm, .{ d.n_head * T, 1, 1 }, .{ 256, 1, 1 }, &.{ &b.q, &wqn.gpu_buffer, &b.q }, &rms_h, @sizeOf(RmsPush), 0);
            }
            cmd.dispatch(&self.pipes.rms_norm, .{ d.n_kv_head * T, 1, 1 }, .{ 256, 1, 1 }, &.{ &b.k, &wkn.gpu_buffer, &b.k }, &rms_h, @sizeOf(RmsPush), 0);
            // RoPE q/k over all T at their absolute positions.
            if (!kv_only) self.ropeDispatch(&cmd, &b.q, d.n_head, T, base_position, rope);
            self.ropeDispatch(&cmd, &b.k, d.n_kv_head, T, base_position, rope);
            // Write all T tokens' K/V into the cache at positions 0..T-1.
            const kvw = KvWriteBatchPush{ .kv_dim = d.kv_dim, .dst_base = base_position, .T = T };
            cmd.dispatch(&self.pipes.kv_cache_write_batched, .{ ceilDiv(d.kv_dim, 64), T, 1 }, .{ 64, 1, 1 }, &.{ &b.k, &self.kv_k[L], &b.v, &self.kv_v[L] }, &kvw, @sizeOf(KvWriteBatchPush), 0);
        }
        if (kv_only) {
            // The cache (and QSA's indexer keys) is all this pass keeps.
            self.submit(cmd);
            return;
        }
        // Causal attention for all T queries (block (head, t), seq_len = t+1).
        const attn = AttnBatchPush{ .head_dim = d.head_dim, .n_heads = d.n_head, .n_kv_heads = d.n_kv_head, .T = T, .attn_scale_bits = sparse_shape.scale_bits, .sink_offset = sparse_shape.sink_offset, .base_position = base_position };
        // A verify's row attention also applies the attention gate
        // (verifyRowsAttention); ZINC_COMBINE_GATE=0 keeps sigmoid_mul's launch.
        var gated = false;
        if (attn_fused) {
            // Recorded above, gate and all, with its output in act_f16.
            gated = true;
        } else if (try self.verifyRowsAttention(&cmd, L, T, b, base_position, qsa, if (self.use_combine_gate) &b.attn_gate else null)) {
            // Decode's attention, one row per verified token.
            gated = self.use_combine_gate;
        } else if (self.q4 != null and T >= envU32("ZINC_QSA_SPARSE_ATTN_MIN_T", 16) and
            self.q4.?.sparseAttention(&cmd, &b.q, &self.kv_k[L], &self.kv_v[L], &self.sinks, &b.attn_out, sparse_shape, T, base_position, qsa))
        {
            // Recorded by sparseAttention: only the key blocks each tile's tokens see.
        } else if (qsa) {
            // Only the BLAS path applies the selection (init requires BLAS); it reads either cache.
            if (!self.f32BlasAttention(&cmd, &b.q, &self.kv_k[L], &self.kv_v[L], &b.attn_out, attn, true)) {
                cmd.commitAndWait();
                return error.OutOfDeviceMemory;
            }
        } else if (self.long_q8 and is_rocm and self.use_cublas and d.head_dim % 4 == 0 and
            T >= envU32("ZINC_F32_ATTN_BLAS_MIN_T", 64) and envFlag("ZINC_F32_ATTN_BLAS", true) and
            self.f32BlasAttention(&cmd, &b.q, &self.kv_k[L], &self.kv_v[L], &b.attn_out, attn, false))
        {
            // A Q8 cache's prompt: F16 GEMMs over key tiles expanded once per
            // KV head, with F32 scores and softmax state. Without its scratch,
            // q8BlasAttention below. At 200K tokens these tiles agreed with
            // the reference's Q8 cache more closely than the FP32-input path
            // (mean |dlogp| 0.019 against 0.028 on Qwen 3.5 9B) and ran
            // 1.5x faster. ZINC_F32_ATTN_BLAS=0 restores q8BlasAttention.
        } else if (self.kv_format == .q8 and self.q4 == null and T >= 256 and envFlag("ZINC_Q8_ATTN_BLAS", true)) {
            try self.q8BlasAttention(&cmd, &b.q, &self.kv_k[L], &self.kv_v[L], &b.attn_out, attn);
        } else if ((self.kv_format == .f32 or self.q4 != null) and is_rocm and self.use_cublas and d.head_dim % 4 == 0 and
            T >= envU32("ZINC_F32_ATTN_BLAS_MIN_T", 64) and envFlag("ZINC_F32_ATTN_BLAS", true) and
            self.f32BlasAttention(&cmd, &b.q, &self.kv_k[L], &self.kv_v[L], &b.attn_out, attn, false))
        {
            // Recorded by f32BlasAttention, which stages Qwen4's Q8 cache once
            // per KV head; q8BlasAttention would expand it per query head.
            // A Qwen 3.5-3.8 F32 cache takes it by default too: on the R9700
            // it made 4K to 59K prompts 1.8x to 14x faster, with decode and
            // teacher-forced log-likelihood unchanged. ZINC_F32_ATTN_BLAS=0
            // keeps the F32 kernels below.
        } else if (self.kv_format == .q8 and d.head_dim == 256 and T >= 32) {
            cmd.dispatch(&self.pipes.attention_causal_q8_prefill32, .{ d.n_head, ceilDiv(T, 32), 1 }, .{ 256, 1, 1 }, &.{ &b.q, &self.kv_k[L], &self.kv_v[L], &self.sinks, &b.attn_out }, &attn, @sizeOf(AttnBatchPush), 0);
        } else if (self.kv_format == .q8 and d.head_dim <= 256 and T >= 8) {
            cmd.dispatch(&self.pipes.attention_causal_q8_prefill, .{ d.n_head, ceilDiv(T, 8), 1 }, .{ 256, 1, 1 }, &.{ &b.q, &self.kv_k[L], &self.kv_v[L], &self.sinks, &b.attn_out }, &attn, @sizeOf(AttnBatchPush), 0);
        } else if (self.kv_format == .q8 or base_position + T > 8192) {
            cmd.dispatch(&self.pipes.attention_causal_tiled, .{ d.n_head, T, ceilDiv(d.head_dim, 256) }, .{ 256, 1, 1 }, &.{ &b.q, &self.kv_k[L], &self.kv_v[L], &self.sinks, &b.attn_out }, &attn, @sizeOf(AttnBatchPush), 0);
        } else if (self.use_attn_v2) {
            cmd.dispatch(&self.pipes.attention_causal_v2, .{ d.n_head, T, 1 }, .{ 256, 1, 1 }, &.{ &b.q, &self.kv_k[L], &self.kv_v[L], &self.sinks, &b.attn_out }, &attn, @sizeOf(AttnBatchPush), (base_position + T + d.head_dim) * 4);
        } else {
            cmd.dispatch(&self.pipes.attention_causal_batched, .{ d.n_head, T, 1 }, .{ 256, 1, 1 }, &.{ &b.q, &self.kv_k[L], &self.kv_v[L], &self.sinks, &b.attn_out }, &attn, @sizeOf(AttnBatchPush), (base_position + T) * 4);
        }
        self.act16_ready = attn_fused;
        self.attentionLayerBatchedOut(&cmd, wo, T, b, gated);
        if (qsa and host_io.getenv("ZINC_QSA_DIAG") != null) self.qsaDiag(L, T, base_position);
    }

    /// Turn the `n_heads` heads of each of the `T` tokens in `x`, which stand
    /// from `base` on.
    fn ropeDispatch(self: *ForwardCuda, cmd: *command.CudaCommand, x: *const CudaBuffer, n_heads: u32, T: u32, base: u32, rope: qwen4_cuda.Rope) void {
        const push = RopeBatchPush{ .stride = self.d.head_dim, .rope_dim = rope.dim, .n_heads = n_heads, .base_position = base +% rope.turn.shift, .freq_base_bits = 0, .attn_scale_bits = 0 };
        const grid = [3]u32{ n_heads, T, 1 };
        if (rope.turn.table) |at| {
            cmd.dispatch(&self.q4.?.pipes.rope_pictures, grid, .{ 256, 1, 1 }, &.{ x, x, rope.inv_freq, at }, &push, @sizeOf(RopeBatchPush), 0);
        } else cmd.dispatch(&self.pipes.rope_batched, grid, .{ 256, 1, 1 }, &.{ x, x, rope.inv_freq }, &push, @sizeOf(RopeBatchPush), 0);
    }

    /// The attention gate (unless the attention applied it: `gated`), the O
    /// projection into the residual stream and the block output for `T`
    /// rows, then submit. With act16_ready the projection reads the gated
    /// output from act_f16 instead of attn_out.
    fn attentionLayerBatchedOut(self: *ForwardCuda, cmd: *command.CudaCommand, wo: *const LoadedTensor, T: u32, b: *BatchScratch, gated: bool) void {
        const d = self.d;
        // Sigmoid attention gate, element-wise over all [T, q_dim].
        if (!gated) {
            const sm = SigmoidMulPush{ .N = T * d.q_dim };
            cmd.dispatch(&self.pipes.sigmoid_mul, .{ ceilDiv(T * d.q_dim, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &b.attn_out, &b.attn_gate, &b.attn_out }, &sm, @sizeOf(SigmoidMulPush), 0);
        }
        // O projection, folded into the residual stream.
        self.mixerOutPrefill(cmd, wo, &b.attn_out, b, d.q_dim, T);
        self.act16_ready = false;
        self.blockOutputPrefill(cmd, T, b);
        self.submit(cmd.*);
    }

    /// Up to four same-input matvecs over T (2..8) verify rows in one launch
    /// (dmmv_multi4_btok<T>, or dmmv_multi4_btok8_x4 at 8 rows over
    /// activations in LDS): each row's arithmetic and reduction are
    /// dmmv_multi4's, so every (row, token) value is decode's, bit for bit.
    /// Every segment's row count must be a multiple of 4; a segment of 0 rows
    /// takes no blocks.
    /// Early, as multi4Dispatch, when the dispatch just before it on `cmd`
    /// was a B-row mixer's combine/down/up launch whose up mix blocks count
    /// themselves done (chain_live; it writes `x`): dmmv_multi4_btok<T>_tr_wait,
    /// or dmmv_multi4_btok8_x4_wait at 8 rows over LDS.
    fn multi4BtokDispatch(self: *ForwardCuda, cmd: *command.CudaCommand, w: [4]*const CudaBuffer, x: *const CudaBuffer, y: [4]*const CudaBuffer, mp: DmmvMultiPush, T: u32) void {
        std.debug.assert(T >= 2 and T <= 8);
        if (self.rowsKernels(T)) if (rowsInputBlocks(mp)) |blocks| {
            const at = self.rowsTarget(x);
            const signal = self.slot_in_signal;
            const pp = DmmvMultiPPush{ .p = mp, .target = at.target, .flags = T << 8 | if (signal) chain_signal else 0 };
            self.rowsDispatch(cmd, qwen4_cuda.rowsPipe(&self.q4.?.pipes.rows_in, T), blocks, &.{ w[0], w[1], w[2], w[3], x, y[0], y[1], y[2], y[3], &self.chain_buf }, &pp, @sizeOf(DmmvMultiPPush), at.early);
            if (signal) self.chainLiveSet(cmd, blocks, y[0]);
            return;
        };
        const blocks4 = (mp.rows[0] + mp.rows[1] + mp.rows[2] + mp.rows[3]) / 4;
        const lds = T == 8 and self.use_btok_lds;
        // dmmv_multi4_btok8_p stages all of x (64 KB) and takes four rows a
        // wave, so every segment's rows come in fours.
        const rows4 = mp.K == 2048 and mp.rows[0] % 4 == 0 and mp.rows[1] % 4 == 0 and mp.rows[2] % 4 == 0 and mp.rows[3] % 4 == 0;
        // dmmv_multi4_btok<T>_p below eight rows the same way, x staged once.
        const p_rows = if (T < 8 and self.use_btok_p_rows and rows4) btokRowsIndex(&btok_p_row_counts, T) else null;
        const p_pipe: ?*CudaPipeline = if (lds and self.use_btok8_p and rows4)
            &self.pipes.dmmv_multi4_btok8_p
        else if (p_rows) |i|
            &self.pipes.dmmv_multi4_btok_p[i]
        else
            null;
        const p_grid = if (T == 8) self.btok8_p_grid else self.btok_rows_grid;
        const p_block = btok8_p_block;
        // The record is used here or nowhere: a launch that does not take it
        // below is recorded in order, after the producer launch, and a record
        // left behind must not pair with a later launch.
        const live = self.chain_live;
        self.chain_live = null;
        if (comptime is_rocm) if (live) |l| if (l.cmd == @as(?*anyopaque, @ptrCast(cmd.handle)) and l.count == cmd.dispatch_count and l.out == x and !self.capturing and qwen4_cuda.btokTrOn()) {
            // slot_in_signal: the blocks also count themselves done for the
            // SSM step launched early beside them (ssmRowsDispatch).
            const signal = self.slot_in_signal;
            const wp = DmmvMultiWaitPush{ .p = mp, .target = l.target };
            const bufs = [_]*const CudaBuffer{ w[0], w[1], w[2], w[3], x, y[0], y[1], y[2], y[3], &self.chain_buf };
            if (p_pipe) |pipe| {
                const pp = DmmvMultiPPush{ .p = mp, .target = l.target, .flags = chain_wait | (if (signal) chain_signal else 0) };
                cmd.dispatchUnordered(pipe, .{ p_grid, 1, 1 }, .{ p_block, 1, 1 }, &bufs, &pp, @sizeOf(DmmvMultiPPush), 0);
                if (signal) self.chainLiveSet(cmd, p_grid, y[0]);
                return;
            }
            const grid = if (lds) ceilDiv(blocks4, 4) else blocks4;
            const pipe = if (lds)
                (if (signal) &self.pipes.dmmv_multi4_btok8_x4_wait_sig else &self.pipes.dmmv_multi4_btok8_x4_wait)
            else
                (if (signal) &self.pipes.dmmv_multi4_btok_wait_sig[T - 2] else &self.pipes.dmmv_multi4_btok_wait[T - 2]);
            cmd.dispatchUnordered(pipe, .{ grid, 1, 1 }, .{ if (lds) 256 else 64, 1, 1 }, &bufs, &wp, @sizeOf(DmmvMultiWaitPush), 0);
            if (signal) self.chainLiveSet(cmd, grid, y[0]);
            return;
        };
        if (p_pipe) |pipe| {
            const pp = DmmvMultiPPush{ .p = mp, .target = 0, .flags = 0 };
            cmd.dispatch(pipe, .{ p_grid, 1, 1 }, .{ p_block, 1, 1 }, &.{ w[0], w[1], w[2], w[3], x, y[0], y[1], y[2], y[3], &self.chain_buf }, &pp, @sizeOf(DmmvMultiPPush), 0);
            return;
        }
        const pipe = if (lds) &self.pipes.dmmv_multi4_btok8_x4 else &self.pipes.dmmv_multi4_btok[T - 2];
        cmd.dispatch(pipe, .{ if (lds) ceilDiv(blocks4, 4) else blocks4, 1, 1 }, .{ if (lds) 256 else 64, 1, 1 }, &.{ w[0], w[1], w[2], w[3], x, y[0], y[1], y[2], y[3] }, &mp, @sizeOf(DmmvMultiPush), 0);
    }

    /// Diagnostic (ZINC_QSA_DIAG): print the QSA blocks layer `L` selected for
    /// the last three tokens of a prefill chunk.
    fn qsaDiag(self: *ForwardCuda, L: u32, T: u32, base: u32) void {
        const sel = &self.q4.?.qsa.?;
        self.waitPending();
        self.q4.?.topDiag(self.allocator, self.ctx, L, base, T);
        const host = self.allocator.alloc(u32, @as(usize, T) * sel.words) catch return;
        defer self.allocator.free(host);
        buffer.download(self.ctx, &sel.mask, std.mem.sliceAsBytes(host));
        var t = T -| 3;
        while (t < T) : (t += 1) {
            const nv = (base + t + 1) / sel.kpool;
            std.debug.print("QSADIAG L={d} pos={d}:", .{ L, base + t });
            if (nv > sel.n_top) {
                for (0..nv) |g| if ((host[t * sel.words + g / 32] >> @intCast(g % 32)) & 1 != 0) std.debug.print(" {d}", .{g});
            }
            std.debug.print("\n", .{});
        }
    }

    /// A chunk's register scan (ssm_delta_net_dpp or ssm_delta_net_col_regs):
    /// eight waves a head, each walking all of the chunk's tokens, so the launch
    /// lasts as long as the fullest SIMD. As single-wave blocks they can land
    /// three or four on one SIMD and one on another, and once they do, they do
    /// so in every layer: Qwen4's 256 waves then take 1.6 times as long. Blocks
    /// of four waves that each reserve a share of the LDS leave no workgroup
    /// processor room for more than its even part (`scanBlockLds`). The bits do
    /// not depend on the launch shape. ZINC_SSM_SCAN_GROUPS=0 keeps single waves.
    fn deltaNetScan(self: *const ForwardCuda, cmd: *command.CudaCommand, pipe: *const CudaPipeline, bufs: []const *const CudaBuffer, push: *const DeltaNetColWarpPush) void {
        const heads = push.dt_rank;
        if (self.wgp_count > 0 and envFlag("ZINC_SSM_SCAN_GROUPS", true)) {
            cmd.dispatch(pipe, .{ heads, 2, 1 }, .{ 128, 1, 1 }, bufs, push, @sizeOf(DeltaNetColWarpPush), scanBlockLds(2 * heads, self.wgp_count));
        } else cmd.dispatch(pipe, .{ heads, 8, 1 }, .{ 32, 1, 1 }, bufs, push, @sizeOf(DeltaNetColWarpPush), 0);
    }

    /// Whether a chunk of `tokens` rows takes ssm_delta_net_sgpr: Qwen4's scan
    /// at Qwen4's layout, on a card with a workgroup processor for every head.
    /// Two heads on one would push each other's rows out of its scalar cache,
    /// so smaller cards keep ssm_delta_net_dpp, as do chunks too short to gain.
    /// ZINC_SSM_SGPR=0 keeps it for all, and choosing another scan by
    /// ZINC_SSM_REGS or ZINC_SSM_DPP still works.
    fn takesSgprScan(self: *const ForwardCuda, tokens: u32) bool {
        const d = self.d;
        return is_rocm and self.q4 != null and tokens >= 32 and self.wgp_count >= d.dt_rank and
            d.dt_rank == 32 and d.n_group == 16 and d.d_state == 128 and d.head_v_dim == 128 and
            envU32("ZINC_SSM_REGS", 2) == 2 and envFlag("ZINC_SSM_DPP", true) and envFlag("ZINC_SSM_SGPR", true);
    }

    /// Token-major SSM (gated delta-net) block: pre-norm + qkv/z/alpha/beta + out
    /// projections via batched GEMM; conv1d in ONE batched launch (circular state
    /// advances internally); the delta-net scan in ONE launch (`n_tok=T`,
    /// recurrence preserved); gated-norm batched over T. Bit-identical to ssmLayer.
    fn ssmLayerBatched(self: *ForwardCuda, L: u32, T: u32, b: *BatchScratch) !void {
        const d = self.d;
        const ctx = self.ctx;
        const wqkv = self.layer(L, "attn_qkv.weight");
        const wz = self.layer(L, "attn_gate.weight");
        const walpha = self.layer(L, "ssm_alpha.weight");
        const wbeta = self.layer(L, "ssm_beta.weight");
        const wconv = self.layer(L, "ssm_conv1d.weight");
        const wdt = self.layer(L, "ssm_dt.bias");
        const wa = self.layer(L, "ssm_a");
        const wnorm = self.layer(L, "ssm_norm.weight");
        const wout = self.layer(L, "ssm_out.weight");

        const ssm_profile = host_io.getenv("ZINC_SSM_PROFILE") != null;
        var prof_pre: i64 = 0;
        var prof_post: i64 = 0;

        // When NOT profiling, use a single command buffer (original behavior).
        // When profiling, split into pre-scan / scan / post-scan for timing.
        var cmd = try command.beginCommand(ctx);

        // === Pre-scan: RMS norm + GEMMs + conv1d ===
        const wqkv_uses_q8 = self.prefillUsesQ8(wqkv, d.conv_channels, T);
        // The block drafter keeps some layers' input.
        const norm = if (self.dflash) |*df| df.tap(L) orelse &b.norm else &b.norm;
        const norm_q8_ready = self.blockInputPrefill(&cmd, L, "attn_norm.weight", .attn, T, b, norm, wqkv_uses_q8);
        if (self.dflash) |*df| try df.promptTap(&cmd, L, norm, T);
        const reuse_q8_qkv_z = prefillQ8ReuseOn() and
            wqkv_uses_q8 and self.prefillUsesQ8(wz, d.d_inner, T);
        const use_spec_qkv_z_pair = self.use_spec_btok and T >= 2 and T <= mtp_qwen3_max_verify and mtpQ8TypeOn(0) and reuse_q8_qkv_z and
            wqkv.info.type_ == .q4_k and wz.info.type_ == .q4_k;
        // A Qwen4 verify batch runs qkv, z, alpha and beta in one launch, as
        // decode does (dmmv_multi4), reading each weight row once for its tokens.
        const multi_in_spec = self.q4 != null and self.use_spec_btok and T >= 2 and T <= 8 and !wqkv_uses_q8 and
            wqkv.info.type_ == .q8_0 and wz.info.type_ == .q8_0 and walpha.info.type_ == .bf16 and wbeta.info.type_ == .bf16 and
            d.n_embd % 32 == 0 and d.conv_channels % 4 == 0 and d.d_inner % 4 == 0 and d.dt_rank % 4 == 0 and
            envFlag("ZINC_SSM_IN_MULTI", true) and envFlag("ZINC_SSM_IN_MULTI_BTOK", true);
        self.beginAct16Scope();
        if (multi_in_spec) {
            const mp = DmmvMultiPush{ .K = d.n_embd, .rows = .{ d.conv_channels, d.d_inner, d.dt_rank, d.dt_rank }, .types = .{ 0, 0, 1, 1 } };
            // A slot pass's SSM step may launch beside these (ssmRowsDispatch),
            // and so may a short verify's (verifyEarlySsm).
            self.slot_in_signal = (self.use_slot_early_ssm and self.q4_rows.len == T) or self.verifyEarlySsm(T);
            defer self.slot_in_signal = false;
            self.multi4BtokDispatch(&cmd, .{ &wqkv.gpu_buffer, &wz.gpu_buffer, &walpha.gpu_buffer, &wbeta.gpu_buffer }, norm, .{ &b.qkv, &b.z, &b.alpha, &b.beta }, mp, T);
        } else if (use_spec_qkv_z_pair) {
            self.dmmvQ4PairQ8Spec(&cmd, &wqkv.gpu_buffer, &wz.gpu_buffer, &b.qkv, &b.z, d.conv_channels, d.d_inner, d.n_embd, T);
        } else {
            self.gemmDispatchPrefillImpl(&cmd, wqkv, norm, &b.qkv, d.conv_channels, d.n_embd, T, norm_q8_ready);
            self.gemmDispatchPrefillNext(&cmd, wz, norm, &b.z, d.d_inner, d.n_embd, T, reuse_q8_qkv_z);
        }
        const use_spec_ab_pair = self.use_spec_btok and T >= 2 and T <= mtp_qwen3_max_verify and
            self.use_fused_ssm_f32 and walpha.info.type_ == .f32 and wbeta.info.type_ == .f32;
        if (multi_in_spec) {
            // done above
        } else if (use_spec_ab_pair) {
            const pipe: *CudaPipeline = switch (T) {
                2 => &self.pipes.dmmv_f32_dual_btok2,
                3 => &self.pipes.dmmv_f32_dual_btok3,
                4 => &self.pipes.dmmv_f32_dual_btok4,
                else => unreachable,
            };
            const ab = DmmvPush{ .M = d.dt_rank, .K = d.n_embd };
            cmd.dispatch(pipe, .{ d.dt_rank, 1, 1 }, .{ 256, 1, 1 }, &.{ &walpha.gpu_buffer, &wbeta.gpu_buffer, norm, &b.alpha, &b.beta }, &ab, @sizeOf(DmmvPush), 0);
        } else {
            // Decode runs Qwen4's BF16 alpha/beta rows in dmmv_multi4's 64-thread blocks.
            if (self.q4 != null and walpha.info.type_ == .bf16 and envFlag("ZINC_SSM_IN_MULTI", true)) self.bf16_btok_threads = 64;
            defer self.bf16_btok_threads = 256;
            self.gemmDispatchPrefill(&cmd, walpha, norm, &b.alpha, d.dt_rank, d.n_embd, T);
            self.gemmDispatchPrefill(&cmd, wbeta, norm, &b.beta, d.dt_rank, d.n_embd, T);
        }
        self.endAct16Scope();
        if (self.q4_rows.len != 0) {
            // Qwen4 slot rows: each row's SSM step is decode's, on its own
            // slot's state, advancing that slot's conv offset.
            std.debug.assert(T == self.q4_rows.len);
            if (!self.ssmRowsDispatch(&cmd, L, b)) for (self.q4_rows, self.q4_row_views) |row, *v| {
                self.selectQ4Slot(row.slot);
                self.ssmDecodeFusedDispatch(&cmd, L, &v.qkv, &v.alpha, &v.beta, &v.z, &v.ssm_gn);
                self.conv_off[L] = (self.conv_off[L] + 1) % (d.d_conv - 1);
            };
            self.mixerOutPrefill(&cmd, wout, &b.ssm_gn, b, d.d_inner, T);
            self.blockOutputPrefill(&cmd, T, b);
            self.submit(cmd);
            return;
        }
        const conv = ConvBatchPush{ .conv_channels = d.conv_channels, .d_conv = d.d_conv, .kernel_is_f16 = boolU32(wconv.info.type_ == .f16), .n_tok = T, .state_offset = self.conv_off[L] };
        // Qwen4 verify: convolution, scan and gated norm in one launch.
        const fused = !ssm_profile and self.ssmBatchFusedOk(T);
        // With ping-pong buffers the recurrent history rows hold one value:
        // only the fused scan may keep history (ensureMtpState).
        if (self.capture_spec_state and !fused and self.mtp != null and self.mtp.?.pp_prev.len > 0) return error.MtpHistoryUnavailable;
        const use_chunked = !self.capture_spec_state and host_io.getenv("ZINC_SSM_CHUNKED") != null and
            std.mem.eql(u8, host_io.getenv("ZINC_SSM_CHUNKED").?, "1");
        // The prepared column scan shares Q/K normalization across ROCm rows.
        // ZINC_SSM_WARP=1 selects the old row scan for comparison.
        const prepared_column = d.d_state == d.head_v_dim and d.d_state <= 128 and ssmPreparedOn() and ssmColWarpOn();
        const use_warp = if (comptime is_rocm)
            !self.capture_spec_state and !self.force_block_ssm and !use_chunked and envFlag("ZINC_SSM_WARP", !prepared_column)
        else
            self.capture_spec_state or (!self.force_block_ssm and !use_chunked and
                (host_io.getenv("ZINC_SSM_WARP") == null or
                    !std.mem.eql(u8, host_io.getenv("ZINC_SSM_WARP").?, "0")));
        const use_preprocessed = !use_chunked and !use_warp and d.d_state == d.head_v_dim and d.d_state <= 128 and ssmPreparedOn();
        const use_col_warp = use_preprocessed and ssmColWarpOn();
        // The token-parallel conv also runs the prepared scan's Q/K
        // normalization and alpha/beta activation (ssm_delta_net_prepare)
        // in the same pass: one 128-channel group per block. Bit for bit the
        // sequential kernel's output, so ROCm runs it for every hybrid: the
        // sequential one walks a 4,096-token chunk one token at a time on a
        // few waves (3.1 ms per layer on the Qwen 3.5 9B, 5% of its prefill).
        const conv_par = T >= 2 and envFlag("ZINC_CONV_PAR", is_rocm or self.q4 != null);
        const conv_prep = conv_par and !fused and !self.capture_spec_state and use_preprocessed and
            d.d_state == 128 and d.d_conv == 4 and d.conv_channels == 2 * d.n_group * d.d_state + d.d_inner and
            d.d_inner % 128 == 0 and envFlag("ZINC_SSM_CONV_PREP", true);
        const sgpr_scan = conv_prep and use_col_warp and self.takesSgprScan(T);
        // When the out projection reads only the F16 activations (hipBLAS),
        // the norm writes them, not F32 for a separate conversion.
        const gn16 = !fused and self.q4 != null and envFlag("ZINC_GN_F16", true) and
            self.projReadsAct16Only(wout, d.n_embd, d.d_inner, T);
        const gn_flags = self.gatedNormFlags(wnorm) | @as(u32, if (gn16) 4 else 0);
        // Then the convolution, the scan and the norm of a chunk run side by
        // side in one launch, bit for bit what the separate ones compute, with
        // conv_out as the scratch of its rings. sgpr_scan fixes every shape
        // that the kernel has built in. ZINC_SSM_PROMPT_FUSED=0 keeps the
        // separate launches.
        const prompt_fused = sgpr_scan and !ssm_profile and gn_flags & 6 == 6 and
            b.conv_out.size >= ssm_prompt_rows_bytes and envFlag("ZINC_SSM_PROMPT_FUSED", true);
        if (prompt_fused) {
            self.ssm_prompt_seq = @max(self.ssm_prompt_seq +% 1, 1);
            const pf = SsmPromptFusedPush{
                .n_tok = T,
                .state_offset = self.conv_off[L],
                .kernel_is_f16 = boolU32(wconv.info.type_ == .f16),
                .ssm_a_is_f16 = boolU32(wa.info.type_ == .f16),
                .dt_bias_is_f16 = boolU32(wdt.info.type_ == .f16),
                .norm_per_head = gn_flags & 1,
                .seq = self.ssm_prompt_seq,
            };
            cmd.dispatch(&self.pipes.ssm_prompt_fused, .{ d.dt_rank, 1, 1 }, .{ 384, 1, 1 }, &.{ &b.qkv, &wconv.gpu_buffer, &self.ssm_conv_state[L], &wdt.gpu_buffer, &b.alpha, &b.beta, &wa.gpu_buffer, &self.ssm_state[L], &b.z, &wnorm.gpu_buffer, &b.act_f16, &b.conv_out, &b.ssm_seen }, &pf, @sizeOf(SsmPromptFusedPush), 0);
        } else if (fused) {
            const fp = SsmDecodeFusedPush{
                .conv_channels = d.conv_channels,
                .d_conv = d.d_conv,
                .kernel_is_f16 = boolU32(wconv.info.type_ == .f16),
                .state_offset = self.conv_off[L],
                .dt_rank = d.dt_rank,
                .d_inner = d.d_inner,
                .d_state = d.d_state,
                .n_group = d.n_group,
                .ssm_a_is_f16 = boolU32(wa.info.type_ == .f16),
                .dt_bias_is_f16 = boolU32(wdt.info.type_ == .f16),
                .gn_flags = self.ssmFusedFlags(wnorm),
                .n_tok = T,
            };
            if (self.capture_spec_state and self.mtp.?.pp_prev.len > 0) {
                const m = &self.mtp.?;
                const early: ?u32 = if (self.verifyEarlySsm(T) and fp.gn_flags & 4 != 0) self.chainLiveNext(&b.qkv) else null;
                if (early) |target| {
                    // Beside the input projections: either launch below in its
                    // _wait form.
                    const replay = m.pp_pending > 0 and m.pp_pending_layer[L];
                    const before = if (replay) &m.pp_prev[L] else &self.ssm_state[L];
                    const after = if (replay) &self.ssm_state[L] else &m.pp_prev[L];
                    const bufs = [_]*const CudaBuffer{ &b.qkv, &wconv.gpu_buffer, &self.ssm_conv_state[L], &wdt.gpu_buffer, &b.alpha, &b.beta, &wa.gpu_buffer, before, &b.z, &wnorm.gpu_buffer, &b.ssm_gn, after, &m.pp_vec[L] } ++
                        specHistoryRows(&m.conv_rows, L) ++ [_]*const CudaBuffer{&self.chain_buf};
                    const wp = SsmPpWaitPush{ .base = fp, .n_replay = if (replay) m.pp_pending else 0, .target = target };
                    if (comptime is_rocm and !is_level_zero) cmd.dispatchUnordered(&self.pipes.ssm_decode_fused_pp_wait, .{ d.n_group, 1, 1 }, .{ 512, 1, 1 }, &bufs, &wp, @sizeOf(SsmPpWaitPush), 0);
                    self.chainLiveSet(&cmd, d.n_group, &b.ssm_gn);
                    if (replay) m.pp_pending_layer[L] = false else std.mem.swap(CudaBuffer, &m.pp_prev[L], &self.ssm_state[L]);
                } else if (m.pp_pending > 0 and m.pp_pending_layer[L]) {
                    // The last verify's rejection is still to replay: the
                    // scan replays it from pp_prev in place, then writes the
                    // state after this verify over the live one, so the
                    // buffers already hold their roles.
                    m.pp_pending_layer[L] = false;
                    const bufs = [_]*const CudaBuffer{ &b.qkv, &wconv.gpu_buffer, &self.ssm_conv_state[L], &wdt.gpu_buffer, &b.alpha, &b.beta, &wa.gpu_buffer, &m.pp_prev[L], &b.z, &wnorm.gpu_buffer, &b.ssm_gn, &self.ssm_state[L], &m.pp_vec[L] } ++
                        specHistoryRows(&m.conv_rows, L);
                    const rp = SsmReplayFusedPush{ .base = fp, .n_replay = m.pp_pending };
                    cmd.dispatch(&self.pipes.ssm_decode_fused_pp_replay, .{ d.n_group, 1, 1 }, .{ 512, 1, 1 }, &bufs, &rp, @sizeOf(SsmReplayFusedPush), 0);
                } else {
                    const bufs = [_]*const CudaBuffer{ &b.qkv, &wconv.gpu_buffer, &self.ssm_conv_state[L], &wdt.gpu_buffer, &b.alpha, &b.beta, &wa.gpu_buffer, &self.ssm_state[L], &b.z, &wnorm.gpu_buffer, &b.ssm_gn, &m.pp_prev[L], &m.pp_vec[L] } ++
                        specHistoryRows(&m.conv_rows, L);
                    cmd.dispatch(&self.pipes.ssm_decode_fused_pp, .{ d.n_group, 1, 1 }, .{ 512, 1, 1 }, &bufs, &fp, @sizeOf(SsmDecodeFusedPush), 0);
                    // The scan wrote the state after the verify to pp_prev: it
                    // becomes the live state, and pp_prev keeps the one before.
                    std.mem.swap(CudaBuffer, &m.pp_prev[L], &self.ssm_state[L]);
                }
                m.pp_used = true;
            } else if (self.capture_spec_state) {
                const bufs = [_]*const CudaBuffer{ &b.qkv, &wconv.gpu_buffer, &self.ssm_conv_state[L], &wdt.gpu_buffer, &b.alpha, &b.beta, &wa.gpu_buffer, &self.ssm_state[L], &b.z, &wnorm.gpu_buffer, &b.ssm_gn } ++
                    specHistoryRows(&self.mtp.?.conv_rows, L) ++ specHistoryRows(&self.mtp.?.recurrent_rows, L);
                cmd.dispatch(&self.pipes.ssm_decode_fused_history, .{ d.n_group, 1, 1 }, .{ 512, 1, 1 }, &bufs, &fp, @sizeOf(SsmDecodeFusedPush), 0);
            } else {
                cmd.dispatch(self.ssmFusedPipe(), .{ d.n_group, 1, 1 }, .{ 512, 1, 1 }, &.{ &b.qkv, &wconv.gpu_buffer, &self.ssm_conv_state[L], &wdt.gpu_buffer, &b.alpha, &b.beta, &wa.gpu_buffer, &self.ssm_state[L], &b.z, &wnorm.gpu_buffer, &b.ssm_gn }, &fp, @sizeOf(SsmDecodeFusedPush), 0);
            }
        } else if (self.capture_spec_state) {
            const bufs = [_]*const CudaBuffer{ &b.qkv, &wconv.gpu_buffer, &self.ssm_conv_state[L], &b.conv_out } ++ specHistoryRows(&self.mtp.?.conv_rows, L);
            cmd.dispatch(&self.pipes.ssm_conv1d_batched_history, .{ ceilDiv(d.conv_channels, 64), 1, 1 }, .{ 64, 1, 1 }, &bufs, &conv, @sizeOf(ConvBatchPush), 0);
        } else if (conv_par) {
            // Bit-identical to the sequential kernel; one thread per (channel, token).
            if (conv_prep) {
                const cp = ConvPrepareParPush{
                    .conv = conv,
                    .dt_rank = d.dt_rank,
                    .d_state = d.d_state,
                    .n_group = d.n_group,
                    .ssm_a_is_f16 = boolU32(wa.info.type_ == .f16),
                    .dt_bias_is_f16 = boolU32(wdt.info.type_ == .f16),
                    .qk_pairs = boolU32(sgpr_scan),
                };
                cmd.dispatch(&self.pipes.ssm_conv1d_prepare_par, .{ d.conv_channels / 128, ceilDiv(T, 8), 1 }, .{ 128, 1, 1 }, &.{ &b.qkv, &wconv.gpu_buffer, &self.ssm_conv_state[L], &b.conv_out, &wdt.gpu_buffer, &b.alpha, &b.beta, &wa.gpu_buffer }, &cp, @sizeOf(ConvPrepareParPush), 0);
            } else {
                cmd.dispatch(&self.pipes.ssm_conv1d_batched_par, .{ ceilDiv(d.conv_channels, 256), T, 1 }, .{ 256, 1, 1 }, &.{ &b.qkv, &wconv.gpu_buffer, &self.ssm_conv_state[L], &b.conv_out }, &conv, @sizeOf(ConvBatchPush), 0);
            }
            cmd.dispatch(&self.pipes.ssm_conv1d_state_tail, .{ ceilDiv(d.conv_channels, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &b.qkv, &self.ssm_conv_state[L] }, &conv, @sizeOf(ConvBatchPush), 0);
        } else {
            cmd.dispatch(&self.pipes.ssm_conv1d_batched, .{ ceilDiv(d.conv_channels, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &b.qkv, &wconv.gpu_buffer, &self.ssm_conv_state[L], &b.conv_out }, &conv, @sizeOf(ConvBatchPush), 0);
        }
        self.conv_off[L] = (self.conv_off[L] + T) % (d.d_conv - 1);

        if (ssm_profile) {
            const t0 = host_io.milliTimestamp();
            self.submit(cmd);
            self.waitPending();
            prof_pre = host_io.milliTimestamp() - t0;
        }

        // === Delta-net scan ===
        if (ssm_profile) cmd = try command.beginCommand(ctx);
        if (ssm_profile and L == 0) log.info("SSM_PROFILE L0: prepared={}", .{use_preprocessed});
        if (use_preprocessed and !fused and !conv_prep) {
            const prep = DeltaNetPreparePush{
                .dt_rank = d.dt_rank,
                .d_state = d.d_state,
                .n_group = d.n_group,
                .ssm_a_is_f16 = boolU32(wa.info.type_ == .f16),
                .dt_bias_is_f16 = boolU32(wdt.info.type_ == .f16),
                .has_dt_bias = 1,
                .has_ssm_a = 1,
                .n_tok = T,
                .conv_stride_tok = d.conv_channels,
                .ab_stride_tok = d.dt_rank,
            };
            cmd.dispatch(&self.pipes.ssm_delta_net_prepare, .{ d.n_group, T, 1 }, .{ d.d_state, 1, 1 }, &.{ &b.conv_out, &wdt.gpu_buffer, &b.alpha, &b.beta, &wa.gpu_buffer }, &prep, @sizeOf(DeltaNetPreparePush), 0);
        }
        var prof_scan: i64 = 0;
        if (fused or prompt_fused) {
            // ssm_decode_fused or ssm_prompt_fused scanned above.
        } else if (use_chunked) {
            const dn_ch = DeltaNetChunkedPush{
                .dt_rank = d.dt_rank,
                .head_v_dim = d.head_v_dim,
                .d_state = d.d_state,
                .n_group = d.n_group,
                .ssm_a_is_f16 = boolU32(wa.info.type_ == .f16),
                .dt_bias_is_f16 = boolU32(wdt.info.type_ == .f16),
                .has_dt_bias = 1,
                .has_ssm_a = 1,
                .n_tok = T,
                .conv_stride_tok = d.conv_channels,
                .ab_stride_tok = d.dt_rank,
                .y_stride_tok = d.d_inner,
            };
            const smem_size = 64 * d.head_v_dim * @sizeOf(f32) + 64 * 64 * @sizeOf(f32) + 2 * 64 * @sizeOf(f32);
            cmd.dispatch(&self.pipes.ssm_delta_net_chunked, .{ d.dt_rank, ceilDiv(d.head_v_dim, 4), 1 }, .{ 32, 4, 1 }, &.{ &b.conv_out, &wdt.gpu_buffer, &b.alpha, &b.beta, &wa.gpu_buffer, &self.ssm_state[L], &b.delta_out }, &dn_ch, @sizeOf(DeltaNetChunkedPush), smem_size);
        } else if (use_warp) {
            const dn_warp = DeltaNetWarpPush{
                .dt_rank = d.dt_rank,
                .head_v_dim = d.head_v_dim,
                .d_state = d.d_state,
                .n_group = d.n_group,
                .ssm_a_is_f16 = boolU32(wa.info.type_ == .f16),
                .dt_bias_is_f16 = boolU32(wdt.info.type_ == .f16),
                .has_dt_bias = 1,
                .has_ssm_a = 1,
                .n_tok = T,
                .conv_stride_tok = d.conv_channels,
                .ab_stride_tok = d.dt_rank,
                .y_stride_tok = d.d_inner,
            };
            if (self.capture_spec_state) {
                const bufs = [_]*const CudaBuffer{ &b.conv_out, &wdt.gpu_buffer, &b.alpha, &b.beta, &wa.gpu_buffer, &self.ssm_state[L], &b.delta_out } ++ specHistoryRows(&self.mtp.?.recurrent_rows, L);
                cmd.dispatch(&self.pipes.ssm_delta_net_warp_history, .{ d.dt_rank, ceilDiv(d.head_v_dim, 4), 1 }, .{ 32, 4, 1 }, &bufs, &dn_warp, @sizeOf(DeltaNetWarpPush), launch_sizes.ssmWarpSharedBytes(T));
            } else {
                cmd.dispatch(&self.pipes.ssm_delta_net_warp, .{ d.dt_rank, ceilDiv(d.head_v_dim, 4), 1 }, .{ 32, 4, 1 }, &.{ &b.conv_out, &wdt.gpu_buffer, &b.alpha, &b.beta, &wa.gpu_buffer, &self.ssm_state[L], &b.delta_out }, &dn_warp, @sizeOf(DeltaNetWarpPush), launch_sizes.ssmWarpSharedBytes(T));
            }
        } else if (use_col_warp) {
            const dn_col = DeltaNetColWarpPush{
                .dt_rank = d.dt_rank,
                .head_v_dim = d.head_v_dim,
                .d_state = d.d_state,
                .n_group = d.n_group,
                .n_tok = T,
                .conv_stride_tok = d.conv_channels,
                .ab_stride_tok = d.dt_rank,
                .y_stride_tok = d.d_inner,
                .fast_reduce = boolU32(if (self.capture_spec_state) self.use_decode_ssm_fast else ssmColWarpFastOn()),
            };
            // Register-state scan (ZINC_SSM_REGS = lanes per column: 1, 2 or 4;
            // 0 = off). Qwen4 default. Its sums are not col_warp's, so the
            // other models take col_regs below, which is col_warp bit for bit;
            // an explicit ZINC_SSM_REGS still wins over it on purpose.
            const regs_lpc = envU32("ZINC_SSM_REGS", if (self.q4 != null) 2 else 0);
            const regs_idx: ?usize = switch (regs_lpc) {
                1 => 0,
                2 => 1,
                4 => 2,
                else => null,
            };
            if (self.capture_spec_state) {
                const bufs = [_]*const CudaBuffer{ &b.conv_out, &b.alpha, &b.beta, &self.ssm_state[L], &b.delta_out } ++ specHistoryRows(&self.mtp.?.recurrent_rows, L);
                cmd.dispatch(&self.pipes.ssm_delta_net_col_warp_history, .{ d.dt_rank, ceilDiv(d.head_v_dim, 4), 1 }, .{ 32, 4, 1 }, &bufs, &dn_col, @sizeOf(DeltaNetColWarpPush), 0);
            } else if (sgpr_scan) {
                cmd.dispatch(&self.pipes.ssm_delta_net_sgpr, .{ d.dt_rank, 1, 1 }, .{ 128, 1, 1 }, &.{ &b.conv_out, &b.alpha, &b.beta, &self.ssm_state[L], &b.delta_out }, &dn_col, @sizeOf(DeltaNetColWarpPush), 0);
            } else if (is_rocm and regs_lpc == 2 and d.d_state == 128 and d.head_v_dim == 128 and envFlag("ZINC_SSM_DPP", true)) {
                // regs2's arithmetic with DPP broadcasts in place of LDS
                // staging, whose bandwidth bounded it. ZINC_SSM_DPP=0 keeps regs2.
                self.deltaNetScan(&cmd, &self.pipes.ssm_delta_net_dpp, &.{ &b.conv_out, &b.alpha, &b.beta, &self.ssm_state[L], &b.delta_out }, &dn_col);
            } else if (regs_idx != null and d.d_state == 128 and d.head_v_dim == 128) {
                cmd.dispatch(&self.pipes.ssm_delta_net_regs[regs_idx.?], .{ d.dt_rank, 4 * regs_lpc, 1 }, .{ 32, 1, 1 }, &.{ &b.conv_out, &b.alpha, &b.beta, &self.ssm_state[L], &b.delta_out }, &dn_col, @sizeOf(DeltaNetColWarpPush), 0);
            } else if (is_rocm and !is_level_zero and dn_col.fast_reduce != 0 and d.d_state == 128 and d.head_v_dim == 128 and
                envFlag("ZINC_SSM_COL_REGS", true))
            {
                // The column scan's arithmetic in two lanes' registers per
                // column: bit for bit col_warp with fast_reduce (see
                // tools/validate_rocm_delta_scan.c). ZINC_SSM_COL_REGS=0 keeps
                // the column warps, as does Intel, whose shuffles make this
                // form six times slower there (it is not in that module).
                self.deltaNetScan(&cmd, &self.pipes.ssm_delta_net_col_regs, &.{ &b.conv_out, &b.alpha, &b.beta, &self.ssm_state[L], &b.delta_out }, &dn_col);
            } else {
                cmd.dispatch(&self.pipes.ssm_delta_net_col_warp, .{ d.dt_rank, ceilDiv(d.head_v_dim, 4), 1 }, .{ 32, 4, 1 }, &.{ &b.conv_out, &b.alpha, &b.beta, &self.ssm_state[L], &b.delta_out }, &dn_col, @sizeOf(DeltaNetColWarpPush), 0);
            }
        } else {
            const dn = DeltaNetPush{
                .d_inner = d.d_inner,
                .dt_rank = d.dt_rank,
                .head_v_dim = d.head_v_dim,
                .d_state = d.d_state,
                .n_group = d.n_group,
                .ssm_a_is_f16 = boolU32(wa.info.type_ == .f16),
                .dt_bias_is_f16 = boolU32(wdt.info.type_ == .f16),
                .has_dt_bias = 1,
                .has_ssm_a = 1,
                .n_tok = T,
                .conv_stride_tok = d.conv_channels,
                .ab_stride_tok = d.dt_rank,
                .y_stride_tok = d.d_inner,
                .preprocessed = boolU32(use_preprocessed),
            };
            cmd.dispatch(&self.pipes.ssm_delta_net, .{ d.dt_rank, d.head_v_dim, 1 }, .{ d.head_v_dim, 1, 1 }, &.{ &b.conv_out, &wdt.gpu_buffer, &b.alpha, &b.beta, &wa.gpu_buffer, &self.ssm_state[L], &b.delta_out }, &dn, @sizeOf(DeltaNetPush), 0);
        }

        if (ssm_profile) {
            const t0 = host_io.milliTimestamp();
            self.submit(cmd);
            self.waitPending();
            prof_scan = host_io.milliTimestamp() - t0;
            cmd = try command.beginCommand(ctx);
        }

        // === Post-scan: gated norm + output GEMM + residual ===
        const gn = GatedNormBatchPush{ .d_inner = d.d_inner, .dt_rank = d.dt_rank, .head_v_dim = d.head_v_dim, .d_state = d.d_state, .flags = gn_flags, .n_tok = T };
        if (!fused and !prompt_fused) {
            const gn_out = if (gn16) &b.act_f16 else &b.ssm_gn;
            // On ROCm (where it is measured) a wave per (head, token) runs
            // the same arithmetic as the 128-thread block (ZINC_GN_WAVE=0).
            if (is_rocm and !is_level_zero and d.head_v_dim == 128 and envFlag("ZINC_GN_WAVE", true)) {
                cmd.dispatch(&self.pipes.ssm_gated_norm_batched_wave, .{ ceilDiv(d.dt_rank * T, 8), 1, 1 }, .{ 256, 1, 1 }, &.{ &b.delta_out, &b.z, &wnorm.gpu_buffer, gn_out }, &gn, @sizeOf(GatedNormBatchPush), 0);
            } else {
                cmd.dispatch(&self.pipes.ssm_gated_norm_batched, .{ d.dt_rank, T, 1 }, .{ d.head_v_dim, 1, 1 }, &.{ &b.delta_out, &b.z, &wnorm.gpu_buffer, gn_out }, &gn, @sizeOf(GatedNormBatchPush), 0);
            }
        }
        self.act16_ready = gn16;
        self.mixerOutPrefill(&cmd, wout, &b.ssm_gn, b, d.d_inner, T);
        self.act16_ready = false;
        self.blockOutputPrefill(&cmd, T, b);

        if (ssm_profile) {
            const t0 = host_io.milliTimestamp();
            self.submit(cmd);
            self.waitPending();
            prof_post = host_io.milliTimestamp() - t0;
            if (L == 0)
                log.info("SSM_PROFILE L0: pre={d}ms scan={d}ms post={d}ms (T={d})", .{ prof_pre, prof_scan, prof_post, T });
        } else {
            self.submit(cmd);
        }
    }

    /// Token-major dense SwiGLU FFN: pre-norm + gate/up/down via batched GEMM,
    /// element-wise SwiGLU over [T, n_ff], fold down into the residual stream.
    fn ffnBlockBatched(self: *ForwardCuda, L: u32, T: u32, b: *BatchScratch) !void {
        const d = self.d;
        const ctx = self.ctx;
        const wfn = self.layer(L, "post_attention_norm.weight");
        const wgate = self.layer(L, "ffn_gate.weight");
        const wup = self.layer(L, "ffn_up.weight");
        const wdown = self.layer(L, "ffn_down.weight");

        // Fused gate+up+SwiGLU when both are Q4_K and the tile is big enough
        const fuse_gate_up_swiglu = prefillGateUpSwigluOn();
        const dense_gate_up_uses_cublas = self.use_cublas and T >= self.cublas_min_t;
        const can_fuse_gate_up = wgate.info.type_ == .q4_k and wup.info.type_ == .q4_k and
            T >= 32 and d.n_ff >= 64 and !dense_gate_up_uses_cublas and fuse_gate_up_swiglu;
        const can_fuse_spec_gate_up = is_rocm and self.use_spec_btok and T >= 2 and T <= mtp_qwen3_max_verify and mtpQ8TypeOn(0) and
            wgate.info.type_ == .q4_k and wup.info.type_ == .q4_k;

        // When the down projection reads Q8 rows (the ROCm int8 WMMA GEMMs),
        // the separate SwiGLU writes its rows straight into them
        // (swiglu_quantize_act_q8_0, bit for bit swiglu then quantize_act_q8_0)
        // instead of through swiglu_ff and a second pass. T >= 32 keeps the
        // speculative verifier's btok path, which quantizes swiglu_ff itself,
        // on the two kernels. ZINC_FFN_SWIGLU_Q8=0 keeps them everywhere.
        // gemmAccumulateSpec, which down_q8 skips, returns false past
        // mtp_qwen3_max_verify rows, so at T >= 32 the old path never took it.
        comptime std.debug.assert(mtp_qwen3_max_verify < 32);
        const down_q8 = is_rocm and T >= 32 and !can_fuse_gate_up and self.prefillUsesQ8(wdown, d.n_embd, T) and
            envFlag("ZINC_FFN_SWIGLU_Q8", true);

        var cmd = try command.beginCommand(ctx);
        const wgate_uses_q8 = can_fuse_spec_gate_up or (!can_fuse_gate_up and self.prefillUsesQ8(wgate, d.n_ff, T));
        const norm_q8_ready = self.rmsNormPrefillDispatch(&cmd, &b.hidden, &wfn.gpu_buffer, &b.ffn_norm, d.n_embd, T, wgate_uses_q8);
        if (can_fuse_spec_gate_up) {
            if (!norm_q8_ready) {
                const qp = QuantActPush{ .K = d.n_embd, .T = T };
                cmd.dispatch(&self.pipes.quantize_act_q8, .{ ceilDiv(d.n_embd, 256), T, 1 }, .{ 256, 1, 1 }, &.{ &b.ffn_norm, &b.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
            }
            const gp = DmmvPush{ .M = d.n_ff, .K = d.n_embd };
            const v2 = q4kBtokV2On();
            const pipe: *CudaPipeline = switch (T) {
                2 => if (v2) &self.pipes.dmmv_q4k_gate_up_swiglu_q8_btok2_v2 else &self.pipes.dmmv_q4k_gate_up_swiglu_q8_btok2,
                3 => if (v2) &self.pipes.dmmv_q4k_gate_up_swiglu_q8_btok3_v2 else &self.pipes.dmmv_q4k_gate_up_swiglu_q8_btok3,
                4 => if (v2) &self.pipes.dmmv_q4k_gate_up_swiglu_q8_btok4_v2 else &self.pipes.dmmv_q4k_gate_up_swiglu_q8_btok4,
                else => unreachable,
            };
            cmd.dispatch(pipe, .{ d.n_ff, 1, 1 }, .{ if (v2) 32 else dmmv_fast_block, 1, 1 }, &.{ &wgate.gpu_buffer, &wup.gpu_buffer, &b.act_q8, &b.swiglu_ff }, &gp, @sizeOf(DmmvPush), 0);
        } else if (can_fuse_gate_up) {
            const gp = GateUpSwigluPush{ .M = d.n_ff, .K = d.n_embd, .T = T };
            cmd.dispatch(&self.pipes.gemm_q4k_gate_up_swiglu, .{ ceilDiv(d.n_ff, 64), ceilDiv(T, 64), 1 }, .{ 256, 1, 1 }, &.{ &wgate.gpu_buffer, &wup.gpu_buffer, &b.ffn_norm, &b.swiglu_ff }, &gp, @sizeOf(GateUpSwigluPush), 0);
        } else {
            self.beginAct16Scope();
            self.gemmDispatchPrefillImpl(&cmd, wgate, &b.ffn_norm, &b.gate_ff, d.n_ff, d.n_embd, T, norm_q8_ready);
            const reuse_q8_gate_up = prefillQ8ReuseOn() and
                wgate_uses_q8 and self.prefillUsesQ8(wup, d.n_ff, T);
            self.gemmDispatchPrefillNext(&cmd, wup, &b.ffn_norm, &b.up_ff, d.n_ff, d.n_embd, T, reuse_q8_gate_up);
            self.endAct16Scope();
            if (down_q8) {
                const qp = QuantActPush{ .K = d.n_ff, .T = T };
                cmd.dispatch(&self.pipes.swiglu_quantize_act_q8, .{ ceilDiv(d.n_ff, 256), T, 1 }, .{ 256, 1, 1 }, &.{ &b.gate_ff, &b.up_ff, &b.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
            } else {
                const sg = SwigluPush{ .N = T * d.n_ff };
                cmd.dispatch(&self.pipes.swiglu, .{ ceilDiv(T * d.n_ff, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &b.gate_ff, &b.up_ff, &b.swiglu_ff }, &sg, @sizeOf(SwigluPush), 0);
            }
        }
        // The ROCm WMMA GEMMs add the down projection into the residual
        // themselves (gemmDispatchPrefillTo); other paths write b.o and add.
        const down_added = if (down_q8)
            self.gemmDispatchPrefillTo(&cmd, wdown, &b.swiglu_ff, &b.o, d.n_embd, d.n_ff, T, true, self.wmmaResidual(b), false)
        else
            self.gemmAccumulateSpec(&cmd, wdown, &b.swiglu_ff, &b.hidden, d.n_embd, d.n_ff, T) or
                self.gemmDispatchPrefillTo(&cmd, wdown, &b.swiglu_ff, &b.o, d.n_embd, d.n_ff, T, false, self.wmmaResidual(b), false);
        if (!down_added) {
            const add = AddPush{ .N = T * d.n_embd };
            cmd.dispatch(&self.pipes.add_inplace, .{ ceilDiv(T * d.n_embd, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &b.hidden, &b.o }, &add, @sizeOf(AddPush), 0);
        }
        self.submit(cmd);
    }

    /// True when layer L's routed experts come from the FITQ file.
    fn fitqLayer(self: *const ForwardCuda, L: u32) bool {
        if (self.fitq == null) return false;
        if (self.model.fitq) |*fq| return L < fq.layers.len;
        return false;
    }

    /// ZINC_FITQ_CHECK=1: the first decode token's FITQ layers each compare
    /// the MoE block's change to `hidden` with a CPU fp64 reference built
    /// from the FITQ file (routed experts) and the GGUF (Q8_0 shared expert).
    /// Returns the inputs to compare against, or null when not checking.
    fn fitqCheckBegin(self: *ForwardCuda, L: u32) !?FitqCheck {
        if (!self.fitqLayer(L) or self.fitq_check_left == 0) return null;
        self.waitPending();
        const d = self.d;
        const a = self.allocator;
        const c: FitqCheck = .{
            .x = try a.alloc(f32, d.n_embd),
            .before = try a.alloc(f32, d.n_embd),
            .routing = try a.alloc(u32, 2 * d.n_experts_used),
        };
        buffer.download(self.ctx, &self.ffn_norm_buf, std.mem.sliceAsBytes(c.x));
        buffer.download(self.ctx, &self.hidden, std.mem.sliceAsBytes(c.before));
        buffer.download(self.ctx, &self.router_out_buf, std.mem.sliceAsBytes(c.routing));
        return c;
    }

    fn fitqCheckEnd(self: *ForwardCuda, L: u32, c: *FitqCheck) !void {
        defer c.deinit(self.allocator);
        self.waitPending();
        self.fitq_check_left -= 1;
        const d = self.d;
        const a = self.allocator;
        const n = d.n_embd;
        const after = try a.alloc(f32, n);
        defer a.free(after);
        buffer.download(self.ctx, &self.hidden, std.mem.sliceAsBytes(after));
        const want = try a.alloc(f64, n);
        defer a.free(want);
        @memset(want, 0);
        const ye = try a.alloc(f32, n);
        defer a.free(ye);
        const nu = d.n_experts_used;
        for (0..nu) |e| {
            try self.model.fitq.?.cpuExpert(L, c.routing[e], c.x, ye);
            const w: f64 = @as(f32, @bitCast(c.routing[nu + e]));
            for (want, ye) |*o, v| o.* += w * v;
        }
        // The Q8_0 shared expert, gated by sigmoid(gate_inp_shexp . x).
        const sf = d.shexp_ff;
        const gi = self.tensorBytes(self.model.getLayer(L, "ffn_gate_inp_shexp.weight").?);
        var gate: f64 = 0;
        for (0..n) |k| gate += @as(f64, @as(f32, @bitCast(std.mem.readInt(u32, gi[k * 4 ..][0..4], .little)))) * c.x[k];
        gate = 1.0 / (1.0 + @exp(-gate));
        const wg = self.tensorBytes(self.model.getLayer(L, "ffn_gate_shexp.weight").?);
        const wu = self.tensorBytes(self.model.getLayer(L, "ffn_up_shexp.weight").?);
        const act = try a.alloc(f32, sf);
        defer a.free(act);
        for (act, 0..) |*o, r| {
            const g = q8RowDot(wg, r, n, c.x);
            o.* = @floatCast(g / (1.0 + @exp(-g)) * q8RowDot(wu, r, n, c.x));
        }
        const wd = self.tensorBytes(self.model.getLayer(L, "ffn_down_shexp.weight").?);
        for (want, 0..) |*o, r| o.* += gate * q8RowDot(wd, r, sf, act);
        var dot: f64 = 0;
        var na: f64 = 0;
        var nb: f64 = 0;
        var nd: f64 = 0;
        for (0..n) |i| {
            const got: f64 = @as(f64, after[i]) - c.before[i];
            dot += got * want[i];
            na += got * got;
            nb += want[i] * want[i];
            nd += (got - want[i]) * (got - want[i]);
        }
        log.info("FITQ check L{d}: cos {d:.6}, rel rms {d:.4} (|ref| {d:.4})", .{ L, dot / @sqrt(na * nb), @sqrt(nd / nb), @sqrt(nb) });
    }

    /// The GGUF bytes of a tensor, from the model's mapping.
    fn tensorBytes(self: *ForwardCuda, t: *const LoadedTensor) []const u8 {
        const off: usize = @intCast(self.model.gguf_file.tensor_data_offset + t.info.offset);
        return self.model.mmap_data.?[off..][0..@intCast(t.info.sizeBytes())];
    }

    /// Layer L's FITQ routed experts for tokens t0 .. t0+T-1 of `x` (the FFN
    /// input), `routing` (ids then weights per token) and `y` (summed into):
    /// input rotation and int8 quantization, gate/up tiles, SwiGLU with the
    /// down input rotation, down tiles, then each slot's output rotation in a
    /// weighted sum. `with_shared` also runs the Q8_0 shared expert and its
    /// sigmoid gate (moeWaveOk's layout). T <= fitq_max_t.
    fn fitqExpertsDispatch(self: *ForwardCuda, cmd: *command.CudaCommand, L: u32, x: *const CudaBuffer, routing: *const CudaBuffer, y: *const CudaBuffer, t0: u32, T: u32, with_shared: bool) void {
        std.debug.assert(T <= fitq_max_t);
        const d = self.d;
        const fl = &self.model.fitq.?.layers[L];
        const sc = &self.fitq.?;
        const n_used = d.n_experts_used;
        const ef = d.n_ff;
        const sf: u32 = if (with_shared) d.shexp_ff else 0;
        const sh_gate = &self.layer(L, "ffn_gate_shexp.weight").gpu_buffer;
        const sh_up = &self.layer(L, "ffn_up_shexp.weight").gpu_buffer;
        const sh_gi = &self.layer(L, "ffn_gate_inp_shexp.weight").gpu_buffer;
        const sh_down = &self.layer(L, "ffn_down_shexp.weight").gpu_buffer;
        const rp = FitqRotPush{ .K = d.n_embd, .b = fl.gu_rot_in, .sign_off = fl.gu_sign_off, .t0 = t0 };
        cmd.dispatch(&self.pipes.fitq_rot_quant, .{ 1, T, 1 }, .{ 256, 1, 1 }, &.{ x, &fl.buf, &sc.xa, &sc.xs }, &rp, @sizeOf(FitqRotPush), 0);
        const gp = FitqGuPush{ .N = 2 * ef, .K = d.n_embd, .n_used = n_used, .sh_rows = sf, .t0 = t0, .ks = sc.gu_ks };
        const gu_blocks = n_used * (2 * ef / 16) * sc.gu_ks / 8 + (if (with_shared) ceilDiv(sf + 1, 8) else 0);
        cmd.dispatch(&self.pipes.fitq_experts_gu, .{ gu_blocks, T, 1 }, .{ 256, 1, 1 }, &.{ &fl.buf, &sc.xa, &sc.xs, &sc.yt_gu, routing, x, sh_gate, sh_up, sh_gi, &sc.sh_act, &sc.gs }, &gp, @sizeOf(FitqGuPush), 0);
        self.fitqPrepDispatch(cmd, L, routing, t0, T);
        const dp = FitqDownPush{ .N = d.n_embd, .K = ef, .n_used = n_used, .sh_K = sf, .t0 = t0, .ks = sc.dn_ks };
        const dn_blocks = n_used * (d.n_embd / 16) * sc.dn_ks / 8 + (if (with_shared) d.n_embd / 8 else 0);
        cmd.dispatch(&self.pipes.fitq_experts_down, .{ dn_blocks, T, 1 }, .{ 256, 1, 1 }, &.{ &fl.buf, &sc.da, &sc.ds, &sc.yt_dn, routing, &sc.sh_act, sh_down, &sc.gs, &sc.sh_out }, &dp, @sizeOf(FitqDownPush), 0);
        const sp = FitqSumPush{ .N = d.n_embd, .n_used = n_used, .b = fl.dn_rot_out, .has_sh = @intFromBool(with_shared), .t0 = t0 };
        cmd.dispatch(&self.pipes.fitq_experts_sum, .{ d.n_embd / 128, T, 1 }, .{ 256, 1, 1 }, &.{ &fl.buf, &sc.yt_dn, routing, &sc.sh_out, y }, &sp, @sizeOf(FitqSumPush), 0);
    }

    /// SwiGLU between the gate/up and down tiles of layer L's routed slots:
    /// one wave per slot for Qwen4's shapes (all in registers), otherwise one
    /// block per slot.
    fn fitqPrepDispatch(self: *ForwardCuda, cmd: *command.CudaCommand, L: u32, routing: *const CudaBuffer, t0: u32, T: u32) void {
        const d = self.d;
        const fl = &self.model.fitq.?.layers[L];
        const sc = &self.fitq.?;
        const n_used = d.n_experts_used;
        const pp = FitqPrepPush{ .N_gu = 2 * d.n_ff, .K_dn = d.n_ff, .n_used = n_used, .b_out = fl.gu_rot_out, .b_in = fl.dn_rot_in, .t0 = t0 };
        const bufs = [_]*const CudaBuffer{ &fl.buf, &sc.yt_gu, routing, &sc.da, &sc.ds };
        if (d.n_ff == 512 and fl.gu_rot_out <= 512 and fl.dn_rot_in <= 512) {
            // Decode and verify rows spread their few slots over CUs.
            const waves: u32 = if (T <= fitq_max_t) 1 else 8;
            cmd.dispatch(&self.pipes.fitq_experts_down_prep_w, .{ ceilDiv(n_used, waves), T, 1 }, .{ 32 * waves, 1, 1 }, &bufs, &pp, @sizeOf(FitqPrepPush), 0);
        } else {
            cmd.dispatch(&self.pipes.fitq_experts_down_prep, .{ n_used, T, 1 }, .{ 256, 1, 1 }, &bufs, &pp, @sizeOf(FitqPrepPush), 0);
        }
    }

    /// Layer L's FITQ routed experts for a prompt of T tokens, summed into
    /// `b.hidden` (no shared expert): the routes are padded into 16-route
    /// tiles per expert, and each weight tile is decoded once per tile.
    fn fitqGroupedDispatch(self: *ForwardCuda, cmd: *command.CudaCommand, L: u32, T: u32, b: *BatchScratch) void {
        const d = self.d;
        const fl = &self.model.fitq.?.layers[L];
        const sc = &self.fitq.?;
        const n_used = d.n_experts_used;
        const ef = d.n_ff;
        const max_pos = T * n_used + 16 * d.n_experts;
        const bo = BuildOrderPadPush{ .T = T, .n_used = n_used, .n_experts = d.n_experts, .routing_stride = 2 * n_used, .max_pos = max_pos };
        cmd.dispatch(if (orderScanOn()) &self.pipes.build_expert_order_padded_16_scan else &self.pipes.build_expert_order_padded_16, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &.{ &b.router_table_e, &b.padded_order, &b.tile_expert }, &bo, @sizeOf(BuildOrderPadPush), 0);
        const rp = FitqRotPush{ .K = d.n_embd, .b = fl.gu_rot_in, .sign_off = fl.gu_sign_off, .t0 = 0 };
        cmd.dispatch(&self.pipes.fitq_rot_quant, .{ 1, T, 1 }, .{ 256, 1, 1 }, &.{ &b.ffn_norm, &fl.buf, &sc.xa, &sc.xs }, &rp, @sizeOf(FitqRotPush), 0);
        const gp = FitqGroupPush{ .N = 2 * ef, .K = d.n_embd, .n_used = n_used, .per_route = 0, .down = 0 };
        cmd.dispatch(&self.pipes.fitq_experts_grouped, .{ ceilDiv(2 * ef, 128), max_pos / 16, 1 }, .{ 256, 1, 1 }, &.{ &fl.buf, &sc.xa, &sc.xs, &sc.yt_gu, &b.padded_order, &b.tile_expert }, &gp, @sizeOf(FitqGroupPush), 0);
        self.fitqPrepDispatch(cmd, L, &b.router_table_e, 0, T);
        const dp = FitqGroupPush{ .N = d.n_embd, .K = ef, .n_used = n_used, .per_route = 1, .down = 1 };
        cmd.dispatch(&self.pipes.fitq_experts_grouped, .{ ceilDiv(d.n_embd, 128), max_pos / 16, 1 }, .{ 256, 1, 1 }, &.{ &fl.buf, &sc.da, &sc.ds, &sc.yt_dn, &b.padded_order, &b.tile_expert }, &dp, @sizeOf(FitqGroupPush), 0);
        const sp = FitqSumPush{ .N = d.n_embd, .n_used = n_used, .b = fl.dn_rot_out, .has_sh = 0, .t0 = 0 };
        cmd.dispatch(&self.pipes.fitq_experts_sum, .{ d.n_embd / 128, T, 1 }, .{ 256, 1, 1 }, &.{ &fl.buf, &sc.yt_dn, &b.router_table_e, &sc.sh_out, &b.hidden }, &sp, @sizeOf(FitqSumPush), 0);
    }

    /// Qwen4 decode runs the routed and shared experts in two wave-per-row
    /// launches; see dmmv_q4k_experts_gu_wave. The shared expert must be Q8_0
    /// and as wide as a routed expert.
    fn moeWaveOk(self: *ForwardCuda, L: u32) bool {
        const d = self.d;
        const ef = d.n_ff;
        const gate_t = self.layer(L, "ffn_gate_exps.weight").info.type_;
        return self.q4 != null and d.n_experts_used <= 8 and ef % 256 == 0 and d.n_embd % 256 == 0 and d.shexp_ff == ef and
            (gate_t == .q4_k or gate_t == .q8_0) and self.layer(L, "ffn_up_exps.weight").info.type_ == gate_t and
            self.layer(L, "ffn_down_exps.weight").info.type_ == gate_t and
            self.layer(L, "ffn_gate_shexp.weight").info.type_ == .q8_0 and self.layer(L, "ffn_up_shexp.weight").info.type_ == .q8_0 and
            self.layer(L, "ffn_down_shexp.weight").info.type_ == .q8_0 and self.layer(L, "ffn_gate_inp_shexp.weight").info.type_ == .f32 and
            envFlag("ZINC_MOE_WAVE", true);
    }

    /// The wave kernels of layer L's routed experts (Q4_K, or a NextN block's Q8_0).
    fn moeWavePipes(self: *ForwardCuda, L: u32) struct { gu: *CudaPipeline, down: *CudaPipeline } {
        return if (self.layer(L, "ffn_gate_exps.weight").info.type_ == .q8_0)
            .{ .gu = &self.pipes.dmmv_q8_0_experts_gu_wave, .down = &self.pipes.dmmv_q8_0_experts_down_wave }
        else
            .{ .gu = &self.pipes.dmmv_q4k_experts_gu_wave, .down = &self.pipes.dmmv_q4k_experts_down_wave };
    }

    /// The target of an early-launched consumer whose producer, recorded just
    /// before it, counts `producers` blocks into chain_buf: the running total
    /// (mod 2^32; zinc_chain_wait compares wrap-safe). Every producer and
    /// consumer of a pair is recorded together, in stream order.
    pub fn chainTarget(self: *ForwardCuda, producers: u32) u32 {
        self.chain_total +%= producers;
        return self.chain_total;
    }

    /// chainTickets for chain_buf[48] (use_plain_early_hc).
    pub fn chainTicketsEarly(self: *ForwardCuda, blocks: u32) u32 {
        const base = self.chain_tickets_early;
        self.chain_tickets_early +%= blocks;
        return base;
    }

    /// One-token decode whose attention mixer launch may go early beside the
    /// MoE launch that wrote its block output (use_plain_early_hc).
    pub fn plainEarlyHc(self: *const ForwardCuda) bool {
        return self.use_plain_early_hc and !self.capturing;
    }

    /// The mixers of five rows or more launched before this one. Each counts the
    /// inject values that it writes last in chain_buf[1], and the next one waits
    /// for them there. Only a layer's FFN mixer can start while its token mixer
    /// still writes them, and both have as many rows: any other two mixers have
    /// a launch in stream order between them, the experts' gate/up.
    pub fn chainInject(self: *ForwardCuda) u32 {
        const before = self.chain_injects;
        self.chain_injects +%= 1;
        return before;
    }

    /// The ticket count before a launch of `blocks` blocks that each take
    /// one ticket from chain_buf[32] (zinc_chain_ticket).
    pub fn chainTickets(self: *ForwardCuda, blocks: u32) u32 {
        const base = self.chain_tickets;
        self.chain_tickets +%= blocks;
        return base;
    }

    /// The target a launch reading `x` waits for when it goes early beside
    /// the producer chain_live records: that launch, writing `x`, was the
    /// last one recorded anywhere on the stream (command.dispatch_seq has
    /// not moved since), in this command or the one before. Null, and the
    /// launch is recorded in order, otherwise. Takes the record either way.
    /// Slot passes only: their layer commands follow each other with no
    /// stream work between them that dispatch_seq misses.
    pub fn chainLiveNext(self: *ForwardCuda, x: *const CudaBuffer) ?u32 {
        const live = self.chain_live;
        self.chain_live = null;
        if (comptime !is_rocm or is_level_zero) return null;
        const l = live orelse return null;
        if (self.capturing or l.out != x or l.seq != command.dispatch_seq) return null;
        return l.target;
    }

    /// Record a slot pass's launch of `blocks` blocks that each count
    /// themselves done once they have written `out`, so the next launch may
    /// wait for them (chainLiveNext). Counted whether or not one does.
    fn chainLiveSet(self: *ForwardCuda, cmd: *const command.CudaCommand, blocks: u32, out: *const CudaBuffer) void {
        const target = self.chainTarget(blocks);
        self.chain_live = .{ .cmd = @ptrCast(cmd.handle), .count = cmd.dispatch_count, .out = out, .seq = command.dispatch_seq, .target = target };
    }

    /// Whether a pass of `T` rows, a short verify's or request slots', runs its
    /// layers on qwen4_rows.cu's or qwen4_wide_rows.cu's kernels
    /// (use_rows_kernels).
    pub fn rowsKernels(self: *const ForwardCuda, T: u32) bool {
        return self.use_rows_kernels and !self.capturing and T >= qwen4_cuda.rows_min and T <= qwen4_cuda.rows_max and (self.q4_rows.len == T or self.verify_early_hc);
    }

    /// When one of rowsKernels' kernels that reads `x` may start: `early`, beside
    /// the launch that writes `x` and counts itself done (chainLiveNext), or in
    /// order, where the count that it waits for is already reached.
    pub fn rowsTarget(self: *ForwardCuda, x: *const CudaBuffer) struct { target: u32, early: bool } {
        if (self.chainLiveNext(x)) |target| return .{ .target = target, .early = true };
        return .{ .target = self.chain_total, .early = false };
    }

    /// Launch `blocks` blocks of one of rowsKernels' kernels.
    pub fn rowsDispatch(_: *const ForwardCuda, cmd: *command.CudaCommand, pipe: *const CudaPipeline, blocks: u32, bufs: []const *const CudaBuffer, push: *const anyopaque, push_size: usize, early: bool) void {
        if (comptime !is_rocm or is_level_zero) return;
        if (early)
            cmd.dispatchUnordered(pipe, .{ blocks, 1, 1 }, .{ 256, 1, 1 }, bufs, push, push_size, 0)
        else
            cmd.dispatch(pipe, .{ blocks, 1, 1 }, .{ 256, 1, 1 }, bufs, push, push_size, 0);
    }

    /// A slot pass of `T` rows (q4DecodeRows) whose mixer launches go early
    /// beside their block output's producer (use_slot_early_hc), up to
    /// slot_early_hc_max_rows rows; or a short verify's (verify_early_hc).
    pub fn slotEarlyHc(self: *const ForwardCuda, T: u32) bool {
        return self.use_slot_early_hc and !self.capturing and T >= 2 and T <= slot_early_hc_max_rows and (self.q4_rows.len == T or self.verify_early_hc);
    }

    /// A slot pass of `T` rows, or a short verify, whose MoE router goes
    /// early beside the FFN mixer's launch (use_slot_early_router): the
    /// router16 copy's kernel has the wait form.
    pub fn slotEarlyRouter(self: *const ForwardCuda, T: u32) bool {
        return self.use_slot_early_router and !self.capturing and T >= 2 and (self.q4_rows.len == T or self.verify_early_hc);
    }

    /// A verify whose SSM step may launch early beside its input projections
    /// (use_verify_early_ssm).
    fn verifyEarlySsm(self: *const ForwardCuda, T: u32) bool {
        return self.use_verify_early_ssm and self.verify_early_hc and !self.capturing and self.q4_rows.len == 0 and T >= 2;
    }

    /// Whether the indexer of `T` decode or verify tokens may launch beside
    /// their projections (use_early_indexer): qwen4_qsa_early_proj has the
    /// arithmetic of dmmv_bf16 at 256 threads, which one token always takes
    /// (projDispatch) and a verify's rows with these settings
    /// (bf16ProjectionPrefill).
    pub fn earlyIndexer(self: *const ForwardCuda, T: u32) bool {
        return self.use_early_indexer and !self.capturing and (T == 1 or (self.use_spec_btok and self.bf16_btok_threads == 256 and self.bf16BtokOn()));
    }

    /// Make router16: each layer's F32 router [n_experts, n_embd] converted to
    /// BF16 on the GPU, kept only if no value had a nonzero low half (one flag
    /// read back for all of them), so moe_router_topk_bf16 multiplies the same
    /// floats. Qwen4's routers are BF16 values stored as F32.
    /// The copy is exact or unused by construction (the flag), and the
    /// BF16 kernel's floats are then the F32 kernel's; both run only on the
    /// GPU, so the end-to-end check is the token and logits-hash comparison
    /// against ZINC_ROUTER_BF16=0 on the hardware, not a unit test.
    /// Layers without a copy keep a zeroed entry (null handle: freeBuffer
    /// skips it, routerTopkDispatch reads the F32 router).
    fn initRouter16(self: *ForwardCuda) !void {
        const d = self.d;
        const ctx = self.ctx;
        const a = self.allocator;
        const layers = d.n_layers + self.model.config.n_nextn_layers;
        const n = d.n_experts * d.n_embd;
        if (n == 0) return;
        const bufs = try a.alloc(CudaBuffer, layers);
        @memset(bufs, std.mem.zeroes(CudaBuffer));
        var keep = false;
        defer if (!keep) {
            for (bufs) |*b| buffer.freeBuffer(b);
            a.free(bufs);
        };
        var flag = try buffer.createBuffer(ctx, @sizeOf(u32));
        defer buffer.freeBuffer(&flag);
        const zero: u32 = 0;
        buffer.upload(ctx, &flag, std.mem.asBytes(&zero));
        var cmd = try command.beginCommand(ctx);
        var copies: u32 = 0;
        const push = Bf16ExactPush{ .n = n };
        for (0..layers) |li| {
            const t = self.model.getLayer(@intCast(li), "ffn_gate_inp.weight") orelse continue;
            if (t.info.type_ != .f32 or t.info.numElements() != n) continue;
            bufs[li] = buffer.createBuffer(ctx, @as(usize, n) * @sizeOf(u16)) catch |err| {
                cmd.commitAndWait();
                return err;
            };
            cmd.dispatch(&self.pipes.f32_to_bf16_exact, .{ ceilDiv(n, 256 * 16), 1, 1 }, .{ 256, 1, 1 }, &.{ &t.gpu_buffer, &bufs[li], &flag }, &push, @sizeOf(Bf16ExactPush), 0);
            copies += 1;
        }
        cmd.commitAndWait();
        try self.checkExecution();
        if (copies == 0) return;
        var inexact: u32 = 0;
        buffer.download(ctx, &flag, std.mem.asBytes(&inexact));
        if (inexact != 0) {
            log.info("router: an F32 router holds values BF16 cannot; keeping the F32 routers", .{});
            return;
        }
        keep = true;
        self.router16 = bufs;
        log.info("router: exact BF16 copies of {d} F32 routers ({d} MiB; ZINC_ROUTER_BF16=0 keeps F32)", .{ copies, (@as(usize, copies) * n * 2) >> 20 });
    }

    /// Give the expert cache the device memory that is left, now that every
    /// buffer a decode step or a prompt needs exists. Its slots start with the
    /// same share of every layer: the first prompts replace them with what they
    /// use.
    fn initExpertSlots(self: *ForwardCuda) !void {
        const Placement = native_memory_estimate.RocmWeightPlacement;
        const pool = &self.model.expert_pool.?;
        const ctx = self.ctx;
        const a = self.allocator;
        if (self.slotPool() == null) try self.holdRows(1);
        const free = @min(shim.cuda_free_memory(ctx), shim.cuda_total_memory(ctx) -| shim.rocm_memory_in_use(ctx));
        const mib = @as(u64, 1) << 20;
        const rows = self.rowMemory();
        const cap = (loader.expertCacheMib() orelse free / mib) * mib;
        // A span lends out the slots its other chunks' streams take: not worth
        // it, or not possible, when that is most of them.
        const lent = std.math.divCeil(usize, (ExpertSlots.span_max + 1) / 3 * @as(usize, self.q4_chunk) * self.q4.?.layout.hc * self.d.n_embd * @sizeOf(f32), @min(pool.slices[0], pool.slices[1], pool.slices[2])) catch unreachable;
        var c = ExpertSlots{
            .room = free -| ExpertSlots.headroom + rows.now,
            .most = @intCast(@min(pool.experts, cap / pool.expertBytes())),
            .lent = @intCast(lent),
            .spans = envFlag("ZINC_EXPERT_SPANS", true),
        };
        const least = self.slotsBeside(&c, rows.most);
        const beside = if (self.slotPool() != null) slotDeviceTokens() else self.max_ctx;
        if (least < Placement.expert_cache_min_slots) {
            log.err("Qwen4: conversations of {d} tokens leave {d} MiB of this card for experts, and they need {d}; pass a shorter -c, or free GPU memory and retry", .{
                beside, least * pool.expertBytes() / mib, Placement.expert_cache_min_slots * pool.expertBytes() / mib,
            });
            return error.ContextDoesNotFit;
        }
        const slots = self.slotsBeside(&c, rows.now);
        errdefer c.deinit();
        const plan_len = 1 + 2 * ExpertSlots.plan_max;
        inline for (.{ &c.slot, &c.owner, &c.stamp, &c.plan, &c.ahead }, .{ pool.experts, slots, slots, plan_len, plan_len }) |b, n|
            b.* = try buffer.createBuffer(ctx, @as(usize, n) * @sizeOf(u32));
        for (&c.vram, &pool.tensors, pool.slices) |*v, *t, slice| v.* = try buffer.aliasBuffer(t, @as(usize, pool.base) * slice, t.size - @as(usize, pool.base) * slice);
        self.expert_slots = c;
        errdefer {
            self.expert_slots = null;
            self.model.setExpertSlots(0) catch {};
        }
        try self.fitSlots(0);

        const n_layers = pool.experts / self.d.n_experts;
        const slot = try a.alloc(u32, pool.experts);
        defer a.free(slot);
        const owner = try a.alloc(u32, slots);
        defer a.free(owner);
        for (slot, 0..) |*s, i| s.* = @intCast(i);
        for (owner, 0..) |*o, i| {
            const s: u32 = @intCast(i);
            o.* = s % n_layers * self.d.n_experts + s / n_layers;
            slot[o.*] = pool.base + s;
        }
        buffer.upload(ctx, &c.slot, std.mem.sliceAsBytes(slot));
        buffer.upload(ctx, &c.owner, std.mem.sliceAsBytes(owner));
        try zeroBuffer(a, ctx, &c.stamp, slots);
        var fill = try host_io.Timer.start();
        var at: usize = 0;
        while (at < owner.len) : (at += ExpertSlots.plan_max) {
            var plan: [plan_len]u32 = undefined;
            const some = owner[at..@min(owner.len, at + ExpertSlots.plan_max)];
            plan[0] = @intCast(some.len);
            for (some, 0..) |e, r| plan[1 + 2 * r ..][0..2].* = .{ @intCast(at + r), e };
            buffer.upload(ctx, &c.plan, std.mem.sliceAsBytes(plan[0 .. 1 + 2 * some.len]));
            var cmd = try command.beginCommand(ctx);
            self.fetchExperts(&cmd, &c.plan);
            cmd.commitAndWait();
        }
        try self.checkExecution();
        const mb_per_s = slots * pool.expertBytes() * 1000 / @max(1, fill.read());
        self.expert_slots.?.beside_groups = @intCast(std.math.clamp(mb_per_s * 8 / 7000, 4, 64));
        log.info("Expert cache: {d} of {d} experts in VRAM, {d} beside conversations of {d} tokens; host memory reads at {d}.{d} GB/s", .{ slots, pool.experts, least, beside, mb_per_s / 1000, mb_per_s % 1000 / 100 });
    }

    /// Device memory of K/V rows and index keys: what conversations have, and
    /// the most they can get.
    fn rowMemory(self: *const ForwardCuda) struct { now: u64, most: u64 } {
        const stage = if (self.q4) |*q4| q4.farBytes() else 0;
        const open = if (stage > 0 and self.q4.?.farOpen()) stage else 0;
        if (self.slotPool()) |pool| return .{ .now = pool.deviceBytes() + open, .most = pool.budget + stage };
        const p = if (self.paged) |*p| p else return .{ .now = 0, .most = 0 };
        return .{ .now = p.bytes(p.rows) + open, .most = p.bytes(p.max) + stage };
    }

    /// After rows moved, came or went: prompts stage the K/V blocks they read
    /// from system memory (Qsa.far_slots) while a conversation has any there,
    /// and the expert cache has all that is left.
    fn holdStage(self: *ForwardCuda) !void {
        if (self.expert_slots == null) return;
        const q4 = &self.q4.?;
        const far = if (self.slotPool()) |pool| pool.hostBytes() > 0 else if (self.paged) |*p| p.rows > p.device else false;
        if (!far and q4.farOpen()) q4.closeFar(self.ctx);
        if (far and !q4.farOpen() and q4.farBytes() > 0) {
            try self.fitSlots(q4.farBytes());
            // Without it prompts read these blocks over the bus.
            q4.openFar(self.ctx) catch log.warn("Qwen4: no device memory to stage K/V blocks in: prompts past {d} tokens are read more slowly", .{slotDeviceTokens()});
        }
        try self.fitSlots(0);
    }

    /// The expert slots that fit beside `taken` bytes of K/V rows.
    fn slotsBeside(self: *const ForwardCuda, c: *const ExpertSlots, taken: u64) u32 {
        const pool = &self.model.expert_pool.?;
        return native_memory_estimate.RocmWeightPlacement.expertSlots(.{ pool.slices[0], pool.slices[1], pool.slices[2] }, c.most, c.room -| taken, buffer.map_page);
    }

    /// Give the expert cache the slots that conversations leave, now that they
    /// have rows or once they get `more` bytes of them.
    fn fitSlots(self: *ForwardCuda, more: u64) !void {
        const c = if (self.expert_slots) |*c| c else return;
        const slots = self.slotsBeside(c, self.rowMemory().now + more);
        if (slots < self.model.expert_pool.?.slots) {
            var cmd = try command.beginCommand(self.ctx);
            self.lendSlots(&cmd, slots);
            cmd.commitAndWait();
            try self.checkExecution();
        }
        try self.model.setExpertSlots(slots);
    }

    /// Empty the expert slots from `first` on: their experts are read from host
    /// memory until they come back to other slots.
    fn lendSlots(self: *ForwardCuda, cmd: *command.CudaCommand, first: u32) void {
        const c = &self.expert_slots.?;
        const pool = &self.model.expert_pool.?;
        const push = ExpertCachePush{ .first = first, .prev = 0, .n_experts = 0, .n_used = 0, .T = 0, .tick = 0, .base = pool.base, .vram = pool.slots, .tiles = 0 };
        cmd.dispatch(&self.pipes.expert_cache_lend, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &.{ &c.slot, &c.owner, &c.stamp }, &push, @sizeOf(ExpertCachePush), 0);
    }

    /// Rows for a prompt of `tokens` tokens and the start of its reply.
    fn promptRows(self: *const ForwardCuda, tokens: usize) u32 {
        return @intCast(@min(self.max_ctx, tokens + reply_rows));
    }

    /// Make sure the prompt `tokens` and the start of its reply have K/V memory
    /// in request slot `slot`. The rows past them keep theirs until
    /// prefillBatched knows that no checkpoint needs them. This writes no row,
    /// so prompts set aside keep all of theirs on the device: claimRows copies
    /// them once a prompt is about to overwrite them.
    pub fn holdPrompt(self: *ForwardCuda, slot: u32, tokens: []const u32) !void {
        const end = self.promptRows(tokens.len);
        if (self.slotPool()) |pool| {
            pool.enter(slot);
            // A prompt that does not go on from the slot's conversation takes
            // its place, but not in system memory.
            if (self.slotPrefixReuse(slot, tokens) == 0) {
                self.forgetSlot(pool, slot);
                const p = &pool.slots[slot];
                if (p.device < p.rows) self.shrinkSlot(slot, p.device);
            }
            return self.holdSlot(slot, end);
        }
        const p = if (self.paged) |*p| p else return;
        if (end > p.rows) try self.setRows(end);
    }

    /// Make sure positions [0, end) have K/V memory for the current sequence
    /// to write.
    fn holdRows(self: *ForwardCuda, end: u32) !void {
        if (self.q4_slots) |s| return self.holdSlot(s.active, end);
        if (self.paged) |*p| if (end > p.rows) try self.setRows(end);
        self.claimRows(end);
    }

    /// Give positions [0, end), rounded up to a step, K/V memory and no others:
    /// what a longer conversation needs comes from the expert cache, or for
    /// positions past `paged.device` from the system, and goes back there for a
    /// shorter one.
    /// @returns `error.KvCacheDoesNotFit`, with the reason logged, when there is
    /// too little: a shorter conversation still works.
    fn setRows(self: *ForwardCuda, end: u32) !void {
        if (comptime !is_rocm or is_level_zero) return;
        const p = if (self.paged) |*p| p else return;
        var rows = p.atLeast(end);
        const had = p.rows;
        // Prompts set aside have rows past the new end. Those in system memory
        // may as well stay; those that keep experts off the card move there.
        if (rows < had) if (self.prompts) |*store| {
            if (self.expert_slots == null) rows = @max(rows, p.atLeast(store.deviceRows())) else store.protect(.{ .fwd = self }, rows, if (p.splits()) @min(had, p.device) else had);
        };
        if (rows < had or self.farRows(p) < p.kept) try self.freeRows(p, rows);
        if (rows <= had) return;
        const mib = 1024 * 1024;
        while (p.hostBytes(rows) > p.hostBytes(had)) {
            const more = p.hostBytes(rows) - p.hostBytes(had);
            const available = host_memory.available() orelse break;
            if (more +| native_memory_estimate.qwen4_split_host_reserve_bytes <= available) break;
            // Prompts set aside give way to the conversation that grows.
            if (self.prompts) |*store| if (store.shrink(.{ .fwd = self })) {
                try self.freeRows(p, had);
                continue;
            };
            log.err("Qwen4: the K/V of {d} tokens needs {d} MiB more of system memory, which has {d} MiB available ({d} MiB of it stay free)", .{ rows, more / mib, available / mib, native_memory_estimate.qwen4_split_host_reserve_bytes / mib });
            return error.KvCacheDoesNotFit;
        }
        try self.fitSlots(p.bytes(rows) - p.bytes(had));
        p.grow(self.ctx, rows) catch {
            log.err("Qwen4: no memory for the K/V rows of {d} tokens ({d} MiB of GPU memory free); free some and retry", .{ rows, shim.cuda_free_memory(self.ctx) / mib });
            return error.KvCacheDoesNotFit;
        };
        try self.holdStage();
    }

    /// Free the K/V memory of the positions from `rows` on that no prompt set
    /// aside needs.
    fn freeRows(self: *ForwardCuda, p: *paged_rows.PagedRows, rows: u32) !void {
        const kept = self.farRows(p);
        if (rows >= p.rows and kept >= p.kept) return;
        var cmd = try command.beginCommand(self.ctx);
        cmd.commitAndWait();
        p.shrinkBut(self.ctx, rows, kept);
        try self.holdStage();
    }

    /// Where the rows end that a prompt set aside beside the expert cache has
    /// only in the cache's system memory. They stay there: copying a million
    /// tokens' takes seconds, and the experts gain nothing.
    fn farRows(self: *const ForwardCuda, p: *const paged_rows.PagedRows) u32 {
        if (self.expert_slots == null or !p.splits()) return 0;
        const rows = if (self.prompts) |*store| store.deviceRows() else 0;
        return if (rows > p.device) p.atLeast(rows) else 0;
    }

    /// Copy the experts `plan` lists into their VRAM slots.
    fn fetchExperts(self: *ForwardCuda, cmd: *command.CudaCommand, plan: *const CudaBuffer) void {
        const pool = &self.model.expert_pool.?;
        const push = self.expertFetchPush();
        cmd.dispatch(&self.pipes.expert_cache_fetch, .{ 64, 1, 1 }, .{ 256, 1, 1 }, &.{ &pool.tensors[0], &pool.tensors[1], &pool.tensors[2], plan }, &push, @sizeOf(ExpertFetchPush), 0);
    }

    fn expertFetchPush(self: *const ForwardCuda) ExpertFetchPush {
        const pool = &self.model.expert_pool.?;
        return .{ .gate = pool.slices[0], .up = pool.slices[1], .down = pool.slices[2], .base = pool.base };
    }

    /// Whether layer L reads its experts through the expert cache.
    fn expertsCached(self: *const ForwardCuda, L: u32) bool {
        return self.expert_slots != null and L < self.model.expert_pool.?.experts / self.d.n_experts;
    }

    /// Whether the kernels that group a verify's rows by expert can address
    /// layer L's experts: their byte offsets have 32 bits, too few for the
    /// expert cache's whole pool, but enough for the VRAM slots, where
    /// expert_cache_plan puts all of them.
    fn groupedExpertsOk(self: *const ForwardCuda, L: u32) bool {
        if (!self.expertsCached(L)) return true;
        const pool = &self.model.expert_pool.?;
        return !self.expert_slots.?.in_span and @as(u64, pool.slots) * @max(pool.slices[0], pool.slices[1], pool.slices[2]) <= 1 << 32;
    }

    /// With the expert cache: bring the experts of layer L that `routing` names
    /// for T tokens into VRAM, and turn its ids, and those of the first `tiles`
    /// tiles, into the places the expert kernels read; `grouped`: those of the
    /// router's expert table (moe_group_buf) into VRAM slots. Nothing after
    /// those kernels reads an id.
    fn cacheExperts(self: *ForwardCuda, cmd: *command.CudaCommand, L: u32, T: u32, routing: *const CudaBuffer, grouped: bool, tile_expert: ?*const CudaBuffer, tiles: u32) void {
        if (!self.expertsCached(L)) return;
        const c = &self.expert_slots.?;
        c.down_beside = false;
        const d = self.d;
        if (L == 0 and !c.in_span) {
            c.tick = c.next_tick;
            c.next_tick +%= T;
        }
        const pool = &self.model.expert_pool.?;
        const push = ExpertCachePush{ .first = L * d.n_experts, .prev = (if (L == 0) d.n_layers - 1 else L - 1) * d.n_experts, .n_experts = d.n_experts, .n_used = d.n_experts_used, .T = T, .tick = c.tick, .base = pool.base, .vram = pool.slots, .tiles = tiles, .grouped = @intFromBool(grouped) };
        // The plan of a few routes takes any slot, also the ones a span lent.
        if (T * d.n_experts_used <= 64 and tiles == 0 and !c.in_span) {
            cmd.dispatch(&self.pipes.expert_cache_plan, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &.{ routing, &c.slot, &c.owner, &c.stamp, &c.plan, &self.moe_group_buf }, &push, @sizeOf(ExpertCachePush), 0);
        } else {
            cmd.dispatch(&self.pipes.expert_cache_plan_batch, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &.{ routing, tile_expert orelse routing, &c.slot, &c.owner, &c.stamp, &c.plan }, &push, @sizeOf(ExpertCachePush), 0);
        }
        if (T * d.n_experts_used <= 64 and tiles == 0 and !c.in_span) {
            // The down projections run after gate/up: their weights may come
            // while it does (gateUpDispatch).
            var f = self.expertFetchPush();
            f.down = 0;
            const bufs = [_]*const CudaBuffer{ &pool.tensors[0], &pool.tensors[1], &pool.tensors[2], &c.plan };
            cmd.dispatch(&self.pipes.expert_cache_fetch, .{ 64, 1, 1 }, .{ 256, 1, 1 }, &bufs, &f, @sizeOf(ExpertFetchPush), 0);
            f = .{ .gate = 0, .up = 0, .down = pool.slices[2], .base = pool.base };
            cmd.dispatch(&self.pipes.expert_cache_fetch, .{ c.beside_groups, 1, 1 }, .{ 256, 1, 1 }, &bufs, &f, @sizeOf(ExpertFetchPush), 0);
            c.down_beside = true;
            return;
        }
        self.fetchExperts(cmd, &c.plan);
    }

    /// A few rows' gate/up launch, beside the copy of their down weights when
    /// cacheExperts just recorded one.
    fn gateUpDispatch(self: *ForwardCuda, cmd: *command.CudaCommand, pipe: *const CudaPipeline, grid: [3]u32, bufs: []const *const CudaBuffer, push: *const anyopaque, push_size: usize) void {
        if (comptime is_rocm and !is_level_zero) if (self.expert_slots) |*c| if (c.down_beside) {
            c.down_beside = false;
            return cmd.dispatchUnordered(pipe, grid, .{ 256, 1, 1 }, bufs, push, push_size, 0);
        };
        cmd.dispatch(pipe, grid, .{ 256, 1, 1 }, bufs, push, push_size, 0);
    }

    /// moe_router_topk over `T` tokens of `x` for layer L's router, reading
    /// its BF16 copy when router16 holds one (the same logits and top-k), with
    /// a kernel of qwen4_rows.cu or qwen4_wide_rows.cu for a few rows (rowsKernels).
    fn routerTopkDispatch(self: *ForwardCuda, cmd: *command.CudaCommand, L: u32, x: *const CudaBuffer, logits: *const CudaBuffer, out: *const CudaBuffer, T: u32, rp: *const RouterTopkPush) void {
        const d = self.d;
        const bf16 = L < self.router16.len and self.router16[L].size != 0;
        const w = if (bf16) &self.router16[L] else &self.layer(L, "ffn_gate_inp.weight").gpu_buffer;
        if (bf16 and self.rowsKernels(T)) {
            // Writes the expert table whatever `rp` says.
            const at = self.rowsTarget(x);
            var wp = RouterTopkWaitPush{ .r = rp.*, .target = at.target };
            wp.r.group_t = T;
            self.rowsDispatch(cmd, qwen4_cuda.rowsPipe(&self.q4.?.pipes.rows_router, T), rows_router_blocks, &.{ w, x, logits, out, &self.router_done_buf, &self.moe_group_buf, &self.chain_buf }, &wp, @sizeOf(RouterTopkWaitPush), at.early);
            return;
        }
        const pipe = if (bf16) &self.pipes.moe_router_topk_bf16 else &self.pipes.moe_router_topk;
        // A slot pass's router goes early beside the FFN mixer's launch,
        // whose up mix blocks write `x` and count themselves done
        // (fusedNormDownUpTok): moe_router_topk_bf16_wait waits for them.
        // Only the BF16 copy has a _wait form; otherwise the record stays
        // and lapses at the next check (this launch moves dispatch_seq).
        if (comptime is_rocm and !is_level_zero) if (bf16 and self.slotEarlyRouter(T)) if (self.chainLiveNext(x)) |target| {
            const wp = RouterTopkWaitPush{ .r = rp.*, .target = target };
            cmd.dispatchUnordered(&self.pipes.moe_router_topk_bf16_wait, .{ ceilDiv(d.n_experts, 4), T, 1 }, .{ 128, 1, 1 }, &.{ w, x, logits, out, &self.router_done_buf, &self.moe_group_buf, &self.chain_buf }, &wp, @sizeOf(RouterTopkWaitPush), 0);
            return;
        };
        cmd.dispatch(pipe, .{ ceilDiv(d.n_experts, 4), T, 1 }, .{ 128, 1, 1 }, &.{ w, x, logits, out, &self.router_done_buf, &self.moe_group_buf }, rp, @sizeOf(RouterTopkPush), 0);
    }

    /// Whether layer L's one-token router and gate/up run as one launch
    /// (moe_router_gu_wave): ROCm, Q4_K experts with the down warm, top-k
    /// of at most 8 of 256, and nothing on the host between them (not under
    /// capture, no router debug dump).
    fn routerGuOk(self: *ForwardCuda, L: u32, gate: gguf.GGMLType, up: gguf.GGMLType, down: gguf.GGMLType, n_used: u32, ef: u32) bool {
        if (comptime !is_rocm) return false;
        if (!self.use_router_gu or self.capturing or !self.use_down_warm) return false;
        if (gate != .q4_k or up != .q4_k or down != .q4_k) return false;
        if (n_used > 8 or self.d.n_experts > 256 or (n_used * ef) % 8 != 0 or ef % 8 != 0) return false;
        if ((L == 0 or L == 3 or L == 39) and host_io.getenv("ZINC_MOE_DEBUG") != null) return false;
        return true;
    }

    /// With the wave kernels, moe_router_topk computes the router logits and
    /// top-k in one launch.
    fn moeFusedRouterOk(self: *ForwardCuda, L: u32) bool {
        const d = self.d;
        return self.layer(L, "ffn_gate_inp.weight").info.type_ == .f32 and d.n_experts <= 256 and d.n_experts_used <= 32 and d.n_embd % 128 == 0;
    }

    /// Map a stacked-expert quant to its token-batched (grid.y = T) experts kernel.
    fn expertsPipeBatched(self: *ForwardCuda, t: gguf.GGMLType) ?*CudaPipeline {
        return switch (t) {
            .q4_k => &self.pipes.dmmv_q4k_experts_batched,
            .q5_k => &self.pipes.dmmv_q5k_experts_batched,
            .q6_k => &self.pipes.dmmv_q6k_experts_batched,
            .iq4_xs => &self.pipes.dmmv_iq4xs_experts_batched,
            else => null,
        };
    }

    /// `pipe`, an expert GEMM of `rows` x `K` on 64- or 16-route tiles, with
    /// the shape of its blocks. On ROCm the direct V2 form of Q4_K on 64-route
    /// tiles gives way to gemm_q4k_experts_grouped_i8_m256, which computes the
    /// same words, when both sizes are whole blocks of 256
    /// (ZINC_MOE_M256=0 keeps V2).
    fn expertGemm(self: *const ForwardCuda, pipe: *const CudaPipeline, rows: u32, K: u32) ExpertGemm {
        if (comptime is_rocm and !is_level_zero) {
            if (pipe == &self.pipes.gemm_q4k_experts_grouped_i8_direct_v2 and rows % 256 == 0 and K % 256 == 0 and envFlag("ZINC_MOE_M256", true))
                return .{ .pipe = &self.pipes.gemm_q4k_experts_grouped_i8_m256, .rows = 256, .threads = 512 };
        }
        return .{ .pipe = pipe, .rows = 128, .threads = 256 };
    }

    /// The grouped expert GEMM on ROCm for the weights a mixed file has beside
    /// Q4_K ones (Unsloth's dynamic Qwen4 quants), in 16- or 64-route tiles;
    /// null for other types. The direct kernels keep a lane's weights in
    /// registers and give the staged ones' output bit for bit
    /// (tools/validate_rocm_mixed_experts.c); ZINC_MOE_MIXED_DIRECT=0 keeps those.
    fn mixedExpertsPipe(self: *ForwardCuda, t: gguf.GGMLType, route16: bool) ?*CudaPipeline {
        const p = &self.pipes;
        const direct = envFlag("ZINC_MOE_MIXED_DIRECT", true);
        return switch (t) {
            .iq4_xs => if (direct)
                (if (route16) &p.gemm_iq4xs_experts_grouped_i8_t16_direct else &p.gemm_iq4xs_experts_grouped_i8_direct)
            else
                (if (route16) &p.gemm_iq4xs_experts_grouped_i8_t16 else &p.gemm_iq4xs_experts_grouped_i8),
            .q5_k => if (direct)
                (if (route16) &p.gemm_q5k_experts_grouped_i8_t16_direct else &p.gemm_q5k_experts_grouped_i8_direct)
            else
                (if (route16) &p.gemm_q5k_experts_grouped_i8_t16 else &p.gemm_q5k_experts_grouped_i8),
            .q6_k => if (direct)
                (if (route16) &p.gemm_q6k_experts_grouped_i8_t16_direct else &p.gemm_q6k_experts_grouped_i8_direct)
            else
                (if (route16) &p.gemm_q6k_experts_grouped_i8_t16 else &p.gemm_q6k_experts_grouped_i8),
            else => null,
        };
    }

    /// True when layer L's MoE block can run the token-batched prefill path: every
    /// routed expert tensor has a batched kernel and the router / shared gate-scalar
    /// weights are F32 (handled by dmmv_f32_batched). qwen36-35b-a3b is all-supported
    /// (Q4_K/Q5_K/Q6_K experts, F32 router); a future unsupported quant falls back.
    fn moeBatchedSupported(self: *ForwardCuda, L: u32) bool {
        if (self.fitqLayer(L)) return true;
        const wge = self.layer(L, "ffn_gate_exps.weight");
        const wue = self.layer(L, "ffn_up_exps.weight");
        const wde = self.layer(L, "ffn_down_exps.weight");
        const wrouter = self.layer(L, "ffn_gate_inp.weight");
        const wgi = self.layer(L, "ffn_gate_inp_shexp.weight");
        return self.expertsPipeBatched(wge.info.type_) != null and
            self.expertsPipeBatched(wue.info.type_) != null and
            self.expertsPipeBatched(wde.info.type_) != null and
            wrouter.info.type_ == .f32 and wgi.info.type_ == .f32;
    }

    /// Effort 29 T2: token-batched qwen2-MoE FFN over ALL T prompt tokens — the
    /// batched twin of the per-token `moeFfnBlock` loop that qwen36-35b-a3b prefill
    /// used to run (router + 8 routed experts + shared expert ≈ 14 launches × T ×
    /// 40 layers → launch-bound, pp256 ~50 t/s). Each heavy step is ONE launch over
    /// all T tokens (grid.y = T), reading token-major buffers; every per-(token)
    /// kernel is byte-for-byte the single-token kernel's, so the result is
    /// bit-identical to the per-token loop. Caller-gated by `moeBatchedSupported(L)`.
    fn moeFfnBlockBatched(self: *ForwardCuda, L: u32, T: u32, b: *BatchScratch) !void {
        const d = self.d;
        const ctx = self.ctx;
        const n_used = d.n_experts_used;
        const ef = d.n_ff; // routed-expert intermediate (512)
        const sf = d.shexp_ff; // shared-expert intermediate (512)
        const rt_stride = 2 * n_used;
        const wrouter = self.layer(L, "ffn_gate_inp.weight"); // [n_embd, n_experts] F32
        const wge = self.layer(L, "ffn_gate_exps.weight");
        const wue = self.layer(L, "ffn_up_exps.weight");
        const wde = self.layer(L, "ffn_down_exps.weight");
        const gate_slice = expertSliceBytes(wge.info.type_, ef, d.n_embd);
        const up_slice = expertSliceBytes(wue.info.type_, ef, d.n_embd);
        const down_slice = expertSliceBytes(wde.info.type_, d.n_embd, ef);
        // Null for Q8_0, an MTP block's, whose few rows take the wave kernels.
        const gate_pipe = self.expertsPipeBatched(wge.info.type_);
        const up_pipe = self.expertsPipeBatched(wue.info.type_);
        const down_pipe = self.expertsPipeBatched(wde.info.type_);

        var cmd = try command.beginCommand(ctx);
        // --- Router: batched rms_norm → F32 logits → per-token top-k softmax. -----
        _ = self.blockInputPrefill(&cmd, L, "post_attention_norm.weight", .ffn, T, b, &b.ffn_norm, false);
        // FITQ routed experts. A verify's rows take decode's fused router and
        // per-token launches with the shared expert; a prompt takes the GEMM
        // router, the expert-grouped FITQ launches and the dense shared expert.
        if (self.fitqLayer(L)) {
            self.zeroHiddenIfUnset(&cmd, T, b);
            if (T <= moe_verify_max_t) {
                const rp = RouterTopkPush{ .n_experts = d.n_experts, .K = d.n_embd, .k = n_used, .group_t = 0 };
                self.routerTopkDispatch(&cmd, L, &b.ffn_norm, &b.router_logits_e, &b.router_table_e, T, &rp);
                self.fitqExpertsDispatch(&cmd, L, &b.ffn_norm, &b.router_table_e, &b.hidden, 0, T, true);
                self.blockOutputPrefill(&cmd, T, b);
                self.submit(cmd);
                return;
            }
            try self.fitq.?.ensure(ctx, d, T);
            self.beginAct16Scope();
            self.gemmDispatchPrefill(&cmd, wrouter, &b.ffn_norm, &b.router_logits_e, d.n_experts, d.n_embd, T);
            self.topkBatchedDispatch(&cmd, T, b, false);
            self.fitqGroupedDispatch(&cmd, L, T, b);
            self.moeSharedPrefill(cmd, L, T, b, false);
            return;
        }
        // A few tokens (a speculative verify) run decode's router and wave
        // kernels with a token grid dimension: three launches, and each token's
        // result is bit-identical to a decode step's. ZINC_MOE_WAVE_BATCH=0
        // keeps the per-token matvecs below.
        if (T <= moe_verify_max_t and self.moeWaveOk(L) and self.moeFusedRouterOk(L) and envFlag("ZINC_MOE_WAVE_BATCH", true)) {
            self.zeroHiddenIfUnset(&cmd, T, b);
            // From moe_grouped_min_t rows, gate/up run grouped by expert,
            // reading an expert table the router writes. ZINC_MOE_GROUPED=0
            // keeps the per-token kernel (the same bits, slower).
            const grouped = T >= moe_grouped_min_t and wge.info.type_ == .q4_k and self.groupedExpertsOk(L) and envFlag("ZINC_MOE_GROUPED", true);
            // What they read: with the expert cache, its VRAM slots.
            const by_expert: [3]*const CudaBuffer = if (self.expertsCached(L)) blk: {
                const c = &self.expert_slots.?;
                break :blk .{ &c.vram[0], &c.vram[1], &c.vram[2] };
            } else .{ &wge.gpu_buffer, &wue.gpu_buffer, &wde.gpu_buffer };
            // The _v2 pair decodes each superblock's scales once per half-wave
            // and sums with DPP: the same bits (tools/validate_rocm_moe_grouped.c).
            // Its loop gives both half-waves the same trip count, which its
            // lane exchanges need, only for K a multiple of 512; checkGroupedV2
            // decides at load.
            const grouped_v2 = self.use_grouped_v2;
            // A few rows' down projection reads the expert table at two rows too.
            const rows_down = self.rowsKernels(T) and grouped_v2 and wde.info.type_ == .q4_k and self.groupedExpertsOk(L) and downGroupedOn();
            const table = grouped or rows_down;
            const rp = RouterTopkPush{ .n_experts = d.n_experts, .K = d.n_embd, .k = n_used, .group_t = if (table) T else 0 };
            self.routerTopkDispatch(&cmd, L, &b.ffn_norm, &b.router_logits_e, &b.router_table_e, T, &rp);
            self.cacheExperts(&cmd, L, T, &b.router_table_e, table, null, 0);
            const wp = self.moeWavePipes(L);
            const sh_gate = &self.layer(L, "ffn_gate_shexp.weight").gpu_buffer;
            const sh_up = &self.layer(L, "ffn_up_shexp.weight").gpu_buffer;
            const sh_gi = &self.layer(L, "ffn_gate_inp_shexp.weight").gpu_buffer;
            if (grouped) {
                const gq = ExpertsGroupPush{ .M = ef, .K = d.n_embd, .slice_a = gate_slice, .slice_b = up_slice, .n_used = n_used, .sh_rows = sf, .T = T };
                const gu_pipe = if (grouped_v2) &self.pipes.dmmv_q4k_experts_gu_grouped_v2 else &self.pipes.dmmv_q4k_experts_gu_grouped;
                self.gateUpDispatch(&cmd, gu_pipe, .{ sf / 8 + 1 + ceilDiv(T * n_used * ef, 8), 1, 1 }, &.{ by_expert[0], by_expert[1], &b.ffn_norm, &self.moe_verify_act, &self.moe_group_buf, sh_gate, sh_up, sh_gi, &self.gate_scalar_buf }, &gq, @sizeOf(ExpertsGroupPush));
            } else {
                const gp = ExpertsWavePush{ .M = ef, .K = d.n_embd, .slice_a = gate_slice, .slice_b = up_slice, .n_used = n_used, .sh_rows = sf };
                self.gateUpDispatch(&cmd, wp.gu, .{ ceilDiv(n_used * ef + sf + 1, 8), T, 1 }, &.{ &wge.gpu_buffer, &wue.gpu_buffer, &b.ffn_norm, &self.moe_verify_act, &b.router_table_e, sh_gate, sh_up, sh_gi, &self.gate_scalar_buf }, &gp, @sizeOf(ExpertsWavePush));
            }
            const sh_down = &self.layer(L, "ffn_down_shexp.weight").gpu_buffer;
            if (rows_down) {
                const dg = ExpertsGroupPush{ .M = d.n_embd, .K = ef, .slice_a = down_slice, .slice_b = 0, .n_used = n_used, .sh_rows = 1, .T = T };
                const blocks = d.n_embd / rows_down_rows;
                self.rowsDispatch(&cmd, qwen4_cuda.rowsPipe(&self.q4.?.pipes.rows_down, T), blocks, &.{ by_expert[2], &self.moe_verify_act, &b.hidden, &b.router_table_e, sh_down, &self.gate_scalar_buf, &self.moe_group_buf, &self.chain_buf }, &dg, @sizeOf(ExpertsGroupPush), false);
                self.chainLiveSet(&cmd, blocks, &b.hidden);
            } else if (grouped and wde.info.type_ == .q4_k and ef == 512 and downGroupedOn()) {
                // With the router's expert table, down runs grouped by expert
                // too (the same bits; ZINC_MOE_DOWN_GROUPED=0 keeps the kernel below).
                const dg = ExpertsGroupPush{ .M = d.n_embd, .K = ef, .slice_a = down_slice, .slice_b = 0, .n_used = n_used, .sh_rows = 1, .T = T };
                const grouped_down = if (grouped_v2) &self.pipes.dmmv_q4k_experts_down_grouped_v2 else &self.pipes.dmmv_q4k_experts_down_grouped;
                // In a slot pass its blocks also count themselves done, so the
                // next mixer's launch can go early beside it (_v2_sig; its
                // grid is exact for n_embd % 8 == 0).
                if (comptime is_rocm and !is_level_zero) if (grouped_v2 and d.n_embd % 8 == 0 and self.slotEarlyHc(T)) {
                    cmd.dispatch(&self.pipes.dmmv_q4k_experts_down_grouped_v2_sig, .{ d.n_embd / 8, 1, 1 }, .{ 256, 1, 1 }, &.{ by_expert[2], &self.moe_verify_act, &b.hidden, &b.router_table_e, sh_down, &self.gate_scalar_buf, &self.moe_group_buf, &self.chain_buf }, &dg, @sizeOf(ExpertsGroupPush), 0);
                    self.chainLiveSet(&cmd, d.n_embd / 8, &b.hidden);
                    self.blockOutputPrefill(&cmd, T, b);
                    self.submit(cmd);
                    return;
                };
                cmd.dispatch(grouped_down, .{ ceilDiv(d.n_embd, 8), 1, 1 }, .{ 256, 1, 1 }, &.{ by_expert[2], &self.moe_verify_act, &b.hidden, &b.router_table_e, sh_down, &self.gate_scalar_buf, &self.moe_group_buf }, &dg, @sizeOf(ExpertsGroupPush), 0);
            } else {
                const dp = ExpertsWavePush{ .M = d.n_embd, .K = ef, .slice_a = down_slice, .slice_b = 0, .n_used = n_used, .sh_rows = 1 };
                // Several rows take the pointer-offset twin of the Q4_K down kernel
                // (the same bits; faster here, slower in single-token decode).
                const wave_down = if (T >= 2 and wde.info.type_ == .q4_k) &self.pipes.dmmv_q4k_experts_down_wave_t else wp.down;
                cmd.dispatch(wave_down, .{ ceilDiv(d.n_embd, 8), T, 1 }, .{ 256, 1, 1 }, &.{ &wde.gpu_buffer, &self.moe_verify_act, &b.hidden, &b.router_table_e, sh_down, &self.gate_scalar_buf }, &dp, @sizeOf(ExpertsWavePush), 0);
            }
            self.blockOutputPrefill(&cmd, T, b);
            self.submit(cmd);
            return;
        }
        // F32 router: hipBLAS SGEMM, the batched matvec, or Qwen4's tiled GEMM.
        // Its split F16 halves include the shared expert's F16 input, which
        // the act16 scope keeps through the routed experts (they read act_q8).
        self.beginAct16Scope();
        self.gemmDispatchPrefill(&cmd, wrouter, &b.ffn_norm, &b.router_logits_e, d.n_experts, d.n_embd, T);
        // With `overlap` the shared expert's GEMMs run first, and the small
        // launches that read none of their results start beside them: the
        // top-k beside the gate GEMM, the expert order (one workgroup) beside
        // the up GEMM. Each kernel reads and writes what it always did.
        const overlap = self.moeOverlapOn(L, T);
        if (overlap) self.gemmDispatchPrefill(&cmd, self.layer(L, "ffn_gate_shexp.weight"), &b.ffn_norm, &b.gate_ff, d.shexp_ff, d.n_embd, T);
        self.topkBatchedDispatch(&cmd, T, b, overlap);
        if (overlap) {
            self.gemmDispatchPrefill(&cmd, self.layer(L, "ffn_up_shexp.weight"), &b.ffn_norm, &b.up_ff, d.shexp_ff, d.n_embd, T);
            self.endAct16Scope();
        }

        // --- Routed experts: gate/up → SwiGLU → down, slot-major per token. -------
        // T2 port: when ZINC_MOE_TC is on (T-gated) and both gate/up are Q4_K, run a
        // single-launch padded grouped Tensor-core GEMM each instead of the per-token
        // matvec — the matvec re-reads every routed token's expert weight (≈T·n_used/
        // n_experts× redundant), the grouped TC reads each expert weight ~once/tile.
        // The down + any non-Q4_K layer (the model's 1 Q5_K gate/up layer) stay on the
        // matvec. fp16 → token-tolerance, not bit-identical.
        // ROCm also groups Q5_K gate/up (Qwen 3.6 35B-A3B has one such layer):
        // the i8 grouped template covers both quants, and the per-token matvec
        // fallback made that single layer cost ~14 ms of a 315-token prefill.
        const gate_up_q5k_grouped = is_rocm and wge.info.type_ == .q5_k and wue.info.type_ == .q5_k and
            envFlag("ZINC_MOE_Q5K_GATE_UP_GROUPED", true);
        // Unsloth's dynamic Qwen4 quants carry IQ4_XS gate/up in some layers.
        const gate_up_iq4xs_grouped = is_rocm and wge.info.type_ == .iq4_xs and wue.info.type_ == .iq4_xs and
            envFlag("ZINC_MOE_IQ4XS_GROUPED", true);
        const use_tc = self.use_tc_experts and (self.tc_experts_forced or T >= self.moe_tc_min_t) and
            ((wge.info.type_ == .q4_k and wue.info.type_ == .q4_k) or gate_up_q5k_grouped or gate_up_iq4xs_grouped);
        if (host_io.getenv("ZINC_PREFILL_PROFILE") != null and L < 2) {
            log.info("MoE layer {d}: gate={} up={} grouped={}", .{ L, wge.info.type_, wue.info.type_, use_tc });
        }
        // Down projection: when gate/up take the grouped-TC path (use_tc), put down on
        // TC too — reuse the SAME padded order/tile_expert (same routing) with a
        // grouped-TC GEMM whose A is the per-work-item SwiGLU output. Down is 1/3 of
        // expert FLOPs and the matvec re-reads each expert's whole down weight per
        // routed token. qwen36-35b-a3b down = Q5_K ×36 + Q6_K ×4 — a per-quant kernel
        // each (the Q6_K matvec is the heaviest, 6-bit weight traffic). Any other
        // quant falls back to the matvec.
        const down_tc_pipe: ?*CudaPipeline = if (!is_rocm and use_tc and moeDownTcOn()) switch (wde.info.type_) {
            .q5_k => &self.pipes.gemm_q5k_experts_grouped_tc,
            .q6_k => if (moeDownQ6kTcOn()) &self.pipes.gemm_q6k_experts_grouped_tc else null, // the 4 Q6_K layers
            else => null,
        } else null;
        // gfx12 integer WMMA consumes native 16-route fragments. Avoid padding
        // every short-prompt expert bucket to the CUDA path's 64-route tile.
        // With 256 experts and eight routes/token, even a 322-token prompt
        // averages only ten rows per expert. Keep the native 16-route tile
        // through this sparse range; switching to 64 at T=256 padded most
        // long-context buckets with zeros and halved useful throughput.
        const rocm_route16 = is_rocm and T < moeRoute16MaxT(self.q4 != null);
        const rocm_down_m32 = rocm_route16 and host_io.getenv("ZINC_MOE_M32") != null;
        const rocm_down_pipe: ?*CudaPipeline = if (is_rocm and use_tc and moeDownTcOn()) switch (wde.info.type_) {
            // Q4_K downs (Qwen4) take the gate/up kernels; the direct-A variant
            // also reads the per-route SwiGLU rows through route_stride.
            .q4_k => if (rocm_down_m32)
                &self.pipes.gemm_q4k_experts_grouped_i8_t16_m32
            else if (rocm_route16)
                (if (envFlag("ZINC_MOE_DIRECT_A", true))
                    (if (moeDirectV2On()) &self.pipes.gemm_q4k_experts_grouped_i8_t16_direct_v2 else &self.pipes.gemm_q4k_experts_grouped_i8_t16_direct)
                else
                    &self.pipes.gemm_q4k_experts_grouped_i8_t16)
            else if (envFlag("ZINC_MOE_DIRECT_A", true))
                (if (moeDirectV2On()) &self.pipes.gemm_q4k_experts_grouped_i8_direct_v2 else &self.pipes.gemm_q4k_experts_grouped_i8_direct)
            else
                &self.pipes.gemm_q4k_experts_grouped_i8,
            .q5_k => if (rocm_down_m32) &self.pipes.gemm_q5k_experts_grouped_i8_t16_m32 else self.mixedExpertsPipe(.q5_k, rocm_route16),
            .q6_k => if (!moeDownQ6kTcOn())
                null
            else if (rocm_down_m32)
                &self.pipes.gemm_q6k_experts_grouped_i8_t16_m32
            else
                self.mixedExpertsPipe(.q6_k, rocm_route16),
            else => null,
        } else null;
        // The ROCm down GEMMs read Q8 rows: SwiGLU writes them directly
        // (ZINC_MOE_SWIGLU_Q8=0 keeps the F32 rows and a separate quantize).
        const swiglu_q8 = rocm_down_pipe != null and envFlag("ZINC_MOE_SWIGLU_Q8", true);
        // Where the ROCm down GEMMs find those rows: act_q8, which gate and up
        // have read by then, or with one launch for all three gate_e.
        var down_act: *const CudaBuffer = &b.act_q8;
        if (use_tc) {
            const P = n_used * T;
            const route_tile: u32 = if (rocm_route16) 16 else 64;
            const max_pos = P + route_tile * d.n_experts;
            const max_tiles = max_pos / route_tile;
            // Padded counting sort of the (token,slot) work-items by expert, each run
            // padded to one route tile with a per-tile expert id — GPU-side, no readback.
            const bo = BuildOrderPadPush{ .T = T, .n_used = n_used, .n_experts = d.n_experts, .routing_stride = rt_stride, .max_pos = max_pos };
            const scan = orderScanOn();
            const order_pipe = if (route_tile == 16)
                (if (scan) &self.pipes.build_expert_order_padded_16_scan else &self.pipes.build_expert_order_padded_16)
            else
                (if (scan) &self.pipes.build_expert_order_padded_scan else &self.pipes.build_expert_order_padded);
            dispatchBeside(&cmd, overlap, order_pipe, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &.{ &b.router_table_e, &b.padded_order, &b.tile_expert }, &bo, @sizeOf(BuildOrderPadPush), 0);
            self.cacheExperts(&cmd, L, T, &b.router_table_e, false, &b.tile_expert, max_tiles);
            // The FFN's up mix may have written this quantization already
            // (act_q8_pre): from there to here only the router and the
            // routing tables are written, never act_q8.
            if (comptime is_rocm) if (self.act_q8_pre != @intFromPtr(b.ffn_norm.handle)) {
                const qp = QuantActPush{ .K = d.n_embd, .T = T };
                cmd.dispatch(&self.pipes.quantize_act_q8, .{ ceilDiv(d.n_embd, 256), T, 1 }, .{ 256, 1, 1 }, &.{ &b.ffn_norm, &b.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
            };
            self.act_q8_pre = 0;
            // gate (wge) + up (wue) are SEPARATE tensors (gemma fuses them) → per-expert
            // stride = the whole slice, base 0. A = the per-token ffn_norm row.
            if (comptime is_rocm) {
                const use_m32 = route_tile == 16 and host_io.getenv("ZINC_MOE_M32") != null;
                const use_m64 = route_tile == 16 and !use_m32 and host_io.getenv("ZINC_MOE_M64") != null;
                const use_direct = route_tile == 16 and !use_m32 and !use_m64 and envFlag("ZINC_MOE_DIRECT_A", is_rocm);
                const grouped_pipe = if (gate_up_q5k_grouped or gate_up_iq4xs_grouped)
                    self.mixedExpertsPipe(wge.info.type_, route_tile == 16).?
                else if (use_m32)
                    &self.pipes.gemm_q4k_experts_grouped_i8_t16_m32
                else if (use_m64)
                    &self.pipes.gemm_q4k_experts_grouped_i8_t16_m64
                else if (use_direct)
                    (if (moeDirectV2On()) &self.pipes.gemm_q4k_experts_grouped_i8_t16_direct_v2 else &self.pipes.gemm_q4k_experts_grouped_i8_t16_direct)
                else if (envFlag("ZINC_MOE_DIRECT_A", is_rocm))
                    (if (moeDirectV2On()) &self.pipes.gemm_q4k_experts_grouped_i8_direct_v2 else &self.pipes.gemm_q4k_experts_grouped_i8_direct)
                else if (route_tile == 16)
                    &self.pipes.gemm_q4k_experts_grouped_i8_t16
                else
                    &self.pipes.gemm_q4k_experts_grouped_i8;
                const own_kernel = gate_up_q5k_grouped or gate_up_iq4xs_grouped;
                const gemm: ExpertGemm = if (!own_kernel and use_m32)
                    .{ .pipe = grouped_pipe, .rows = 32, .threads = 64 }
                else if (!own_kernel and use_m64)
                    .{ .pipe = grouped_pipe, .rows = 64, .threads = 128 }
                else
                    self.expertGemm(grouped_pipe, ef, d.n_embd);
                if (swiglu_q8 and gemm.pipe == &self.pipes.gemm_q4k_experts_grouped_i8_m256 and gate_slice == up_slice and envFlag("ZINC_MOE_GATE_UP_Q8", true)) {
                    // Gate, up and the packing of their SwiGLU in one launch
                    // (the same words). It writes to gate_e's memory because
                    // it still reads act_q8.
                    const gu = GroupedI8Push{ .M = ef, .K = d.n_embd, .T = T, .base = 0, .expert_stride = gate_slice, .dst_tok_stride = 0, .route_stride = n_used };
                    cmd.dispatch(&self.pipes.gemm_q4k_experts_gate_up_q8_m256, .{ ef / 256, max_tiles, 1 }, .{ 512, 1, 1 }, &.{ &wge.gpu_buffer, &wue.gpu_buffer, &b.act_q8, &b.padded_order, &b.tile_expert, &b.gate_e }, &gu, @sizeOf(GroupedI8Push), 0);
                    down_act = &b.gate_e;
                } else {
                    const pg = GroupedI8Push{ .M = ef, .K = d.n_embd, .T = T, .base = 0, .expert_stride = gate_slice, .dst_tok_stride = n_used * ef, .route_stride = 0 };
                    cmd.dispatch(gemm.pipe, .{ ceilDiv(ef, gemm.rows), max_tiles, 1 }, .{ gemm.threads, 1, 1 }, &.{ &wge.gpu_buffer, &b.act_q8, &b.padded_order, &b.tile_expert, &b.gate_e }, &pg, @sizeOf(GroupedI8Push), 0);
                    const pu = GroupedI8Push{ .M = ef, .K = d.n_embd, .T = T, .base = 0, .expert_stride = up_slice, .dst_tok_stride = n_used * ef, .route_stride = 0 };
                    // Beside the gate GEMM: its tiles fill the card while the gate's last ones finish.
                    dispatchBeside(&cmd, overlap, gemm.pipe, .{ ceilDiv(ef, gemm.rows), max_tiles, 1 }, .{ gemm.threads, 1, 1 }, &.{ &wue.gpu_buffer, &b.act_q8, &b.padded_order, &b.tile_expert, &b.up_e }, &pu, @sizeOf(GroupedI8Push), 0);
                }
            } else {
                const pg = GroupedTCPush{ .M = ef, .K = d.n_embd, .base = 0, .gu_full = gate_slice, .dst_tok_stride = n_used * ef };
                cmd.dispatch(&self.pipes.gemm_q4k_experts_grouped_tc, .{ ceilDiv(ef, 64), max_tiles, 1 }, .{ 256, 1, 1 }, &.{ &wge.gpu_buffer, &b.ffn_norm, &b.padded_order, &b.tile_expert, &b.gate_e }, &pg, @sizeOf(GroupedTCPush), 0);
                const pu = GroupedTCPush{ .M = ef, .K = d.n_embd, .base = 0, .gu_full = up_slice, .dst_tok_stride = n_used * ef };
                cmd.dispatch(&self.pipes.gemm_q4k_experts_grouped_tc, .{ ceilDiv(ef, 64), max_tiles, 1 }, .{ 256, 1, 1 }, &.{ &wue.gpu_buffer, &b.ffn_norm, &b.padded_order, &b.tile_expert, &b.up_e }, &pu, @sizeOf(GroupedTCPush), 0);
            }
        } else {
            self.cacheExperts(&cmd, L, T, &b.router_table_e, false, null, 0);
            const pg = ExpertsBatchPush{ .M = ef, .K = d.n_embd, .slice = gate_slice, .x_stride = 0, .n_used = n_used, .base = 0, .routing_stride = rt_stride, .x_tok_stride = d.n_embd, .y_tok_stride = n_used * ef };
            cmd.dispatch(gate_pipe.?, .{ n_used * ef, T, 1 }, .{ 64, 1, 1 }, &.{ &wge.gpu_buffer, &b.ffn_norm, &b.gate_e, &b.router_table_e }, &pg, @sizeOf(ExpertsBatchPush), 0);
            const pu = ExpertsBatchPush{ .M = ef, .K = d.n_embd, .slice = up_slice, .x_stride = 0, .n_used = n_used, .base = 0, .routing_stride = rt_stride, .x_tok_stride = d.n_embd, .y_tok_stride = n_used * ef };
            cmd.dispatch(up_pipe.?, .{ n_used * ef, T, 1 }, .{ 64, 1, 1 }, &.{ &wue.gpu_buffer, &b.ffn_norm, &b.up_e, &b.router_table_e }, &pu, @sizeOf(ExpertsBatchPush), 0);
        }
        if (!swiglu_q8) {
            const sg = SwigluPush{ .N = T * n_used * ef };
            cmd.dispatch(&self.pipes.swiglu, .{ ceilDiv(T * n_used * ef, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &b.gate_e, &b.up_e, &b.swiglu_e }, &sg, @sizeOf(SwigluPush), 0);
        }
        // On ROCm (where it is measured) the shared expert's gated add also makes
        // the routed experts' weighted combine, in the same pass
        // (moe_combine_shared_batched, the same arithmetic); nothing between
        // the down projection and there reads hidden or writes down_e.
        // ZINC_MOE_COMBINE_FUSED=0 keeps the two launches.
        const routed_in_shared = is_rocm and !is_level_zero and d.n_embd % 4 == 0 and envFlag("ZINC_MOE_COMBINE_FUSED", true);
        // The rest of the shared expert reads nothing of the routed ones: its
        // SwiGLU and gate scalar go beside the launches above, and the routed
        // SwiGLU below beside its down GEMM, which waits for all of them.
        if (overlap) self.moeSharedDown(&cmd, L, T, b, true);
        if (rocm_down_pipe) |dpipe| {
            const Pd = n_used * T;
            const route_tile: u32 = if (rocm_route16) 16 else 64;
            const max_pos_d = Pd + route_tile * d.n_experts;
            const max_tiles_d = max_pos_d / route_tile;
            // Each routed SwiGLU row is its own activation row, addressed
            // through (token,slot) in padded_order. gate_e has them in Q8
            // already when one launch made gate, up and this; then the launch
            // before the down GEMM is the shared expert's, which it neither
            // reads nor disturbs, and may run beside.
            const down_beside = overlap and down_act != &b.act_q8;
            if (down_act == &b.act_q8) {
                const qp = QuantActPush{ .K = ef, .T = Pd };
                if (swiglu_q8)
                    dispatchBeside(&cmd, overlap, &self.pipes.swiglu_quantize_act_q8, .{ ceilDiv(ef, 256), Pd, 1 }, .{ 256, 1, 1 }, &.{ &b.gate_e, &b.up_e, &b.act_q8 }, &qp, @sizeOf(QuantActPush), 0)
                else
                    dispatchBeside(&cmd, overlap, &self.pipes.quantize_act_q8, .{ ceilDiv(ef, 256), Pd, 1 }, .{ 256, 1, 1 }, &.{ &b.swiglu_e, &b.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
            }
            const parts = if (overlap and routed_in_shared and !rocm_down_m32) moeDownParts(T, n_used, d.n_embd) else 1;
            if (parts > 1) {
                try self.moeDownCombineParts(&cmd, dpipe, wde, T, b, down_act, parts, max_tiles_d, down_beside);
                self.blockOutputPrefill(&cmd, T, b);
                self.submit(cmd);
                return;
            }
            const pd = GroupedI8Push{ .M = d.n_embd, .K = ef, .T = Pd, .base = 0, .expert_stride = down_slice, .dst_tok_stride = n_used * d.n_embd, .route_stride = n_used };
            const gemm: ExpertGemm = if (rocm_down_m32) .{ .pipe = dpipe, .rows = 32, .threads = 64 } else self.expertGemm(dpipe, d.n_embd, ef);
            dispatchBeside(&cmd, down_beside, gemm.pipe, .{ ceilDiv(d.n_embd, gemm.rows), max_tiles_d, 1 }, .{ gemm.threads, 1, 1 }, &.{ &wde.gpu_buffer, down_act, &b.padded_order, &b.tile_expert, &b.down_e }, &pd, @sizeOf(GroupedI8Push), 0);
        } else if (down_tc_pipe) |dpipe| {
            const Pd = n_used * T;
            const max_pos_d = Pd + 64 * d.n_experts;
            const max_tiles_d = max_pos_d >> 6;
            const pd = GroupedTCDownPush{ .M = d.n_embd, .K = ef, .slice = down_slice, .n_used = n_used, .dst_tok_stride = n_used * d.n_embd };
            cmd.dispatch(dpipe, .{ ceilDiv(d.n_embd, 64), max_tiles_d, 1 }, .{ 256, 1, 1 }, &.{ &wde.gpu_buffer, &b.swiglu_e, &b.padded_order, &b.tile_expert, &b.down_e }, &pd, @sizeOf(GroupedTCDownPush), 0);
        } else {
            const pd = ExpertsBatchPush{ .M = d.n_embd, .K = ef, .slice = down_slice, .x_stride = ef, .n_used = n_used, .base = 0, .routing_stride = rt_stride, .x_tok_stride = n_used * ef, .y_tok_stride = n_used * d.n_embd };
            cmd.dispatch(down_pipe.?, .{ n_used * d.n_embd, T, 1 }, .{ 64, 1, 1 }, &.{ &wde.gpu_buffer, &b.swiglu_e, &b.down_e, &b.router_table_e }, &pd, @sizeOf(ExpertsBatchPush), 0);
        }
        // Weighted combine of each token's n_used routed-down slices → hidden +=.
        if (!routed_in_shared) {
            self.zeroHiddenIfUnset(&cmd, T, b);
            const ma = MoeAccBatchPush{ .N = d.n_embd, .n_used = n_used, .src_stride = d.n_embd, .a_tok_stride = d.n_embd, .b_tok_stride = n_used * d.n_embd, .routing_stride = rt_stride };
            cmd.dispatch(&self.pipes.moe_weighted_acc_batched, .{ ceilDiv(d.n_embd, 64), T, 1 }, .{ 64, 1, 1 }, &.{ &b.hidden, &b.down_e, &b.router_table_e }, &ma, @sizeOf(MoeAccBatchPush), 0);
        }

        if (!overlap) {
            self.moeSharedGateUp(&cmd, L, T, b);
            self.moeSharedDown(&cmd, L, T, b, false);
        }
        self.moeSharedCombine(cmd, T, b, routed_in_shared);
    }

    /// A prompt chunk's routed down projection and the combine that reads it,
    /// in `parts` by output row (moeDownParts). Each projection writes its own
    /// region of down_e, and all but the first run beside the combine of the
    /// part before, which waits for that part and nothing later. A row's
    /// arithmetic does not depend on its part. The shared expert's output and
    /// gate scalar must be recorded before; with `beside` the first projection
    /// may run beside their last launch. `act`: the routed rows in Q8.
    fn moeDownCombineParts(self: *ForwardCuda, cmd: *command.CudaCommand, dpipe: *const CudaPipeline, wde: *const LoadedTensor, T: u32, b: *BatchScratch, act: *const CudaBuffer, parts: u32, tiles: u32, beside: bool) !void {
        const d = self.d;
        const n_used = d.n_experts_used;
        const rows = d.n_embd / parts;
        const region = @as(usize, T) * n_used * rows * @sizeOf(f32);
        const gemm = self.expertGemm(dpipe, rows, d.n_ff);
        // hidden_unzeroed: the up mix left `hidden` to this combine.
        const a_zero = @intFromBool(self.hidden_unzeroed);
        self.hidden_unzeroed = false;
        for (0..parts) |part| {
            const first = @as(u32, @intCast(part)) * rows;
            const at = @as(usize, first) * @sizeOf(f32);
            var down = try buffer.aliasBuffer(&b.down_e, part * region, region);
            defer buffer.freeBuffer(&down);
            var hidden = try buffer.aliasBuffer(&b.hidden, at, b.hidden.size - at);
            defer buffer.freeBuffer(&hidden);
            var shared = try buffer.aliasBuffer(&b.o, at, b.o.size - at);
            defer buffer.freeBuffer(&shared);
            const pd = GroupedI8Push{ .M = rows, .K = d.n_ff, .T = n_used * T, .base = expertSliceBytes(wde.info.type_, first, d.n_ff), .expert_stride = expertSliceBytes(wde.info.type_, d.n_embd, d.n_ff), .dst_tok_stride = n_used * rows, .route_stride = n_used };
            dispatchBeside(cmd, part > 0 or beside, gemm.pipe, .{ rows / gemm.rows, tiles, 1 }, .{ gemm.threads, 1, 1 }, &.{ &wde.gpu_buffer, act, &b.padded_order, &b.tile_expert, &down }, &pd, @sizeOf(GroupedI8Push), 0);
            const cp = MoeCombinePush{ .N = rows, .n_used = n_used, .src_stride = rows, .a_tok_stride = d.n_embd, .b_tok_stride = n_used * rows, .routing_stride = 2 * n_used, .s_tok_stride = d.n_embd, .a_zero = a_zero };
            cmd.dispatch(&self.pipes.moe_combine_shared_batched, .{ ceilDiv(rows, 256), T, 1 }, .{ 64, 1, 1 }, &.{ &hidden, &down, &b.router_table_e, &shared, &b.gate_scalar_e }, &cp, @sizeOf(MoeCombinePush), 0);
        }
    }

    /// Whether a prompt chunk's MoE block launches its shared expert first
    /// and its small independent kernels beside it (moeFfnBlockBatched): on
    /// ROCm, where it is measured, when all three shared projections are
    /// hipBLAS GEMMs on the block input's F16 copy, which write none of the
    /// routed experts' scratch. ZINC_MOE_OVERLAP=0 keeps the old order.
    fn moeOverlapOn(self: *ForwardCuda, L: u32, T: u32) bool {
        if (comptime !is_rocm or is_level_zero) return false;
        const d = self.d;
        return envFlag("ZINC_MOE_OVERLAP", true) and
            self.projReadsAct16Only(self.layer(L, "ffn_gate_shexp.weight"), d.shexp_ff, d.n_embd, T) and
            self.projReadsAct16Only(self.layer(L, "ffn_up_shexp.weight"), d.shexp_ff, d.n_embd, T) and
            self.projReadsAct16Only(self.layer(L, "ffn_down_shexp.weight"), d.n_embd, d.shexp_ff, T);
    }

    /// Every token's routed experts and weights from its router logits. On
    /// ROCm (where it is measured) a wave per token runs the same selection
    /// and softmax (softmax_topk_batched_wave); ZINC_TOPK_WAVE=0 keeps the
    /// 64-thread block per token.
    /// With `beside` it may run beside the launch before it (dispatchBeside).
    fn topkBatchedDispatch(self: *ForwardCuda, cmd: *command.CudaCommand, T: u32, b: *BatchScratch, beside: bool) void {
        const d = self.d;
        if (is_rocm and !is_level_zero and d.n_experts <= 256 and d.n_experts_used <= 8 and envFlag("ZINC_TOPK_WAVE", true)) {
            const tw = TopkBatchPush{ .n_experts = d.n_experts, .k = d.n_experts_used, .T = T };
            dispatchBeside(cmd, beside, &self.pipes.softmax_topk_batched_wave, .{ ceilDiv(T, 8), 1, 1 }, .{ 256, 1, 1 }, &.{ &b.router_logits_e, &b.router_table_e }, &tw, @sizeOf(TopkBatchPush), 0);
            return;
        }
        const tk = TopkPush{ .n_experts = d.n_experts, .k = d.n_experts_used };
        dispatchBeside(cmd, beside, &self.pipes.softmax_topk_batched, .{ T, 1, 1 }, .{ 64, 1, 1 }, &.{ &b.router_logits_e, &b.router_table_e }, &tk, @sizeOf(TopkPush), 0);
    }

    /// The tail of moeFfnBlockBatched: the shared expert (dense GEMMs) gated
    /// by sigmoid(W_gi . x), added to `b.hidden`, then the block output; ends
    /// the act16 scope the router opened and submits `cmd_in`. With `routed`,
    /// the routed experts' weighted combine (b.down_e) is still to be added,
    /// and the gated add does it first.
    fn moeSharedPrefill(self: *ForwardCuda, cmd_in: command.CudaCommand, L: u32, T: u32, b: *BatchScratch, routed: bool) void {
        var cmd = cmd_in;
        self.moeSharedGateUp(&cmd, L, T, b);
        self.moeSharedDown(&cmd, L, T, b, false);
        self.moeSharedCombine(cmd, T, b, routed);
    }

    /// Whether one kernel runs the shared expert's gate, up and SwiGLU.
    fn moeSharedFused(self: *ForwardCuda, L: u32, T: u32) bool {
        const shared_gate_up_uses_cublas = self.use_cublas and T >= self.cublas_min_t;
        return self.layer(L, "ffn_gate_shexp.weight").info.type_ == .q4_k and self.layer(L, "ffn_up_shexp.weight").info.type_ == .q4_k and
            T >= 32 and self.d.shexp_ff >= 64 and !shared_gate_up_uses_cublas and prefillGateUpSwigluOn();
    }

    /// The shared expert's gate and up projections (dense GEMMs). Ends the
    /// act16 scope the router opened.
    fn moeSharedGateUp(self: *ForwardCuda, cmd: *command.CudaCommand, L: u32, T: u32, b: *BatchScratch) void {
        const d = self.d;
        const sf = d.shexp_ff;
        const wgs = self.layer(L, "ffn_gate_shexp.weight");
        const wus = self.layer(L, "ffn_up_shexp.weight");
        if (self.moeSharedFused(L, T)) {
            self.endAct16Scope();
            const gp = GateUpSwigluPush{ .M = sf, .K = d.n_embd, .T = T };
            cmd.dispatch(&self.pipes.gemm_q4k_gate_up_swiglu, .{ ceilDiv(sf, 64), ceilDiv(T, 64), 1 }, .{ 256, 1, 1 }, &.{ &wgs.gpu_buffer, &wus.gpu_buffer, &b.ffn_norm, &b.swiglu_ff }, &gp, @sizeOf(GateUpSwigluPush), 0);
            return;
        }
        self.gemmDispatchPrefill(cmd, wgs, &b.ffn_norm, &b.gate_ff, sf, d.n_embd, T);
        const reuse_q8_gate_up = prefillQ8ReuseOn() and
            self.prefillUsesQ8(wgs, sf, T) and self.prefillUsesQ8(wus, sf, T);
        self.gemmDispatchPrefillImpl(cmd, wus, &b.ffn_norm, &b.up_ff, sf, d.n_embd, T, reuse_q8_gate_up);
        self.endAct16Scope();
    }

    /// The shared expert's SwiGLU, gate scalar and down projection, after its
    /// gate and up. With `beside`, the SwiGLU and the scalar may run beside
    /// the launches before them (dispatchBeside): they write only act_f16 or
    /// swiglu_ff, and gate_scalar_e. The down GEMM waits for everything.
    fn moeSharedDown(self: *ForwardCuda, cmd: *command.CudaCommand, L: u32, T: u32, b: *BatchScratch, beside: bool) void {
        const d = self.d;
        const sf = d.shexp_ff;
        const wds = self.layer(L, "ffn_down_shexp.weight");
        const wgi = self.layer(L, "ffn_gate_inp_shexp.weight"); // [n_embd, 1] F32
        var swiglu16 = false;
        if (!self.moeSharedFused(L, T)) {
            const ssg = SwigluPush{ .N = T * sf };
            // A down projection that reads only F16 gets it from the SwiGLU.
            swiglu16 = envFlag("ZINC_SHEXP_SWIGLU_F16", true) and self.projReadsAct16Only(wds, d.n_embd, sf, T);
            if (swiglu16) {
                dispatchBeside(cmd, beside, &self.pipes.swiglu_f16, .{ ceilDiv(T * sf, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &b.gate_ff, &b.up_ff, &b.act_f16 }, &ssg, @sizeOf(SwigluPush), 0);
            } else {
                dispatchBeside(cmd, beside, &self.pipes.swiglu, .{ ceilDiv(T * sf, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &b.gate_ff, &b.up_ff, &b.swiglu_ff }, &ssg, @sizeOf(SwigluPush), 0);
            }
        }
        // Shared-expert gate scalar = sigmoid(W_gi · norm) per token (1 row, all T).
        const gs = MatvecBatchPush{ .M = 1, .K = d.n_embd, .x_tok_stride = d.n_embd, .y_tok_stride = 1 };
        dispatchBeside(cmd, beside, &self.pipes.dmmv_f32_batched, .{ 1, T, 1 }, .{ 256, 1, 1 }, &.{ &wgi.gpu_buffer, &b.ffn_norm, &b.gate_scalar_e }, &gs, @sizeOf(MatvecBatchPush), 0);
        self.act16_ready = swiglu16;
        self.gemmDispatchPrefill(cmd, wds, &b.swiglu_ff, &b.o, d.n_embd, sf, T);
        self.act16_ready = false;
    }

    /// The gated add of the shared expert (b.o) into `b.hidden`, with `routed`
    /// after the routed experts' weighted combine, then the block output.
    /// Submits `cmd_in`.
    fn moeSharedCombine(self: *ForwardCuda, cmd_in: command.CudaCommand, T: u32, b: *BatchScratch, routed: bool) void {
        var cmd = cmd_in;
        const d = self.d;
        const n_used = d.n_experts_used;
        const rt_stride = 2 * n_used;
        if (routed) {
            // hidden_unzeroed: the up mix left `hidden` to this combine.
            const cp = MoeCombinePush{ .N = d.n_embd, .n_used = n_used, .src_stride = d.n_embd, .a_tok_stride = d.n_embd, .b_tok_stride = n_used * d.n_embd, .routing_stride = rt_stride, .s_tok_stride = d.n_embd, .a_zero = @intFromBool(self.hidden_unzeroed) };
            self.hidden_unzeroed = false;
            cmd.dispatch(&self.pipes.moe_combine_shared_batched, .{ ceilDiv(d.n_embd, 256), T, 1 }, .{ 64, 1, 1 }, &.{ &b.hidden, &b.down_e, &b.router_table_e, &b.o, &b.gate_scalar_e }, &cp, @sizeOf(MoeCombinePush), 0);
        } else {
            self.zeroHiddenIfUnset(&cmd, T, b);
            const ssa = MoeAccBatchPush{ .N = d.n_embd, .n_used = n_used, .src_stride = d.n_embd, .a_tok_stride = d.n_embd, .b_tok_stride = d.n_embd, .routing_stride = rt_stride };
            cmd.dispatch(&self.pipes.sigmoid_scale_acc_batched, .{ ceilDiv(d.n_embd, 64), T, 1 }, .{ 64, 1, 1 }, &.{ &b.hidden, &b.o, &b.gate_scalar_e }, &ssa, @sizeOf(MoeAccBatchPush), 0);
        }
        self.blockOutputPrefill(&cmd, T, b);
        self.submit(cmd);
    }

    /// Batched dense GEMM y[T,M] = x[T,K] · W[M,K]ᵀ. cuBLAS fp16 tensor cores for
    /// Q4_K (idx 0) and Q6_K (idx 2) once T amortizes the dequant→fp16 round-trip
    /// (T >= cublas_min_t); otherwise (and for other quants / short prompts) loop
    /// the proven per-token matvec over the token-major buffers (bit-identical to
    /// prefillStep). Always OVERWRITES y (residual folds use add_inplace).
    fn gemmDispatchPrefill(self: *ForwardCuda, cmd: *command.CudaCommand, w: *const LoadedTensor, x: *const CudaBuffer, y: *const CudaBuffer, M: u32, K: u32, T: u32) void {
        self.gemmDispatchPrefillImpl(cmd, w, x, y, M, K, T, false);
    }

    /// y += W·x for 2..4 speculative verification rows, when a btok verifier
    /// kernel takes the projection (they accumulate in place with acc_mode);
    /// returns false and does nothing otherwise. Replaces the projection into
    /// a scratch row plus a separate add_inplace launch with the same float
    /// addition. ZINC_SPEC_ACC=0 keeps the separate add.
    /// Project a mixer's output `x` ([T, K]) and fold it into the residual
    /// `b.hidden`. A Qwen4 mixer's accumulator there is zero (mixDispatch
    /// cleared it, or left it to this overwrite: accSkippable), so the
    /// projection writes it directly instead of through `b.o` and an add
    /// (ZINC_QWEN4_OUT_DIRECT=0 keeps the add).
    fn mixerOutPrefill(self: *ForwardCuda, cmd: *command.CudaCommand, w: *const LoadedTensor, x: *const CudaBuffer, b: *BatchScratch, K: u32, T: u32) void {
        const M = self.d.n_embd;
        if (self.q4 != null and envFlag("ZINC_QWEN4_OUT_DIRECT", true)) {
            if (!self.slotChainProj(cmd, w, x, &b.hidden, M, K, T)) self.gemmDispatchPrefill(cmd, w, x, &b.hidden, M, K, T);
            self.hidden_unzeroed = false; // overwritten
            return;
        }
        self.zeroHiddenIfUnset(cmd, T, b);
        if (self.gemmAccumulateSpec(cmd, w, x, &b.hidden, M, K, T)) return;
        if (self.gemmDispatchPrefillTo(cmd, w, x, &b.o, M, K, T, false, self.wmmaResidual(b), false)) return;
        const add = AddPush{ .N = T * M };
        cmd.dispatch(&self.pipes.add_inplace, .{ ceilDiv(T * M, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &b.hidden, &b.o }, &add, @sizeOf(AddPush), 0);
    }

    /// The _chain twin of the kernel gemmDispatchPrefill runs for a slot
    /// pass's Q8_0 out projection of `T` rows (its 4-rows-per-block branch:
    /// dmmv_q8_0_btok8_r4x4, or dmmv_q8_0_btok<T>_r4_tr), with its grid and
    /// block; null when the projection takes another kernel or is not a
    /// slot pass's.
    fn slotChainProjKernel(self: *ForwardCuda, w: *const LoadedTensor, M: u32, T: u32) ?struct { pipe: *CudaPipeline, grid: u32, block: u32 } {
        if (comptime !is_rocm or is_level_zero) return null;
        if (self.capturing or T < 2 or T > 8 or (self.q4_rows.len != T and !self.verify_early_hc) or !self.use_spec_btok) return null;
        if (w.info.type_ != .q8_0 or M < 2048 or !envFlag("ZINC_Q8_BTOK_ROWS", true)) return null;
        if (T == 8 and self.use_btok8_ph and w.info.dims[0] == 4096 and M % 2 == 0) return .{ .pipe = &self.pipes.dmmv_q8_0_btok8_ph_chain, .grid = self.btok8_ph_grid, .block = btok8_ph_block };
        if (T == 8 and self.use_btok_lds) return .{ .pipe = &self.pipes.dmmv_q8_0_btok8_r4x4_chain, .grid = ceilDiv(M, 16), .block = 256 };
        if (T < 8 and self.use_btok_ph_rows and w.info.dims[0] == 4096 and M % 2 == 0) if (btokRowsIndex(&btok_ph_row_counts, T)) |i|
            return .{ .pipe = &self.pipes.dmmv_q8_0_btok_ph_chain[i], .grid = self.btok_rows_grid, .block = btok8_ph_block };
        if (T < 8 and self.btok_tr) return .{ .pipe = &self.pipes.dmmv_q8_0_btok_r4_chain[T - 2], .grid = ceilDiv(M, 4), .block = 64 };
        return null;
    }

    /// A slot pass's out projection y = W·x (mixerOutPrefill) in its _chain
    /// form (slotChainProjKernel): launched early beside the SSM step that
    /// wrote `x` when that one counts its blocks done (use_slot_early_ssm_out,
    /// chainLiveNext), and counting its own blocks done for the FFN mixer's
    /// launch (use_slot_early_hc). Each block computes what the plain kernel
    /// does, so y holds the same words. False, recording nothing, when
    /// neither applies or another kernel takes the projection. A few rows, a
    /// verify's too, take rowsKernels' kernel.
    fn slotChainProj(self: *ForwardCuda, cmd: *command.CudaCommand, w: *const LoadedTensor, x: *const CudaBuffer, y: *const CudaBuffer, M: u32, K: u32, T: u32) bool {
        if (comptime !is_rocm or is_level_zero) return false;
        if (self.rowsKernels(T) and w.info.type_ == .q8_0 and K == 4096 and M % rows_out_rows == 0) {
            const at = self.rowsTarget(x);
            const blocks = M / if (T >= qwen4_cuda.rows_wide_min) rows_wide_out_rows else rows_out_rows;
            const push = DmmvChainPush{ .p = .{ .M = M, .K = K, .acc_mode = self.spec_acc_mode }, .target = at.target, .flags = T << 8 };
            self.rowsDispatch(cmd, qwen4_cuda.rowsPipe(&self.q4.?.pipes.rows_out, T), blocks, &.{ &w.gpu_buffer, x, y, &self.chain_buf }, &push, @sizeOf(DmmvChainPush), at.early);
            self.chainLiveSet(cmd, blocks, y);
            return true;
        }
        const k = self.slotChainProjKernel(w, M, T) orelse return false;
        // A verify's stays behind its step: beside it, this kernel gained nothing.
        const wait: ?u32 = if (self.use_slot_early_ssm_out and self.q4_rows.len == T) self.chainLiveNext(x) else null;
        const signal = self.slotEarlyHc(T);
        if (wait == null and !signal) return false;
        const push = DmmvChainPush{
            .p = .{ .M = M, .K = K, .acc_mode = self.spec_acc_mode },
            .target = wait orelse 0,
            .flags = (if (wait != null) chain_wait else 0) | (if (signal) chain_signal else 0),
        };
        const bufs = [_]*const CudaBuffer{ &w.gpu_buffer, x, y, &self.chain_buf };
        if (wait != null)
            cmd.dispatchUnordered(k.pipe, .{ k.grid, 1, 1 }, .{ k.block, 1, 1 }, &bufs, &push, @sizeOf(DmmvChainPush), 0)
        else
            cmd.dispatch(k.pipe, .{ k.grid, 1, 1 }, .{ k.block, 1, 1 }, &bufs, &push, @sizeOf(DmmvChainPush), 0);
        if (signal) self.chainLiveSet(cmd, k.grid, y);
        return true;
    }

    fn gemmAccumulateSpec(self: *ForwardCuda, cmd: *command.CudaCommand, w: *const LoadedTensor, x: *const CudaBuffer, y: *const CudaBuffer, M: u32, K: u32, T: u32) bool {
        if (!self.use_spec_btok or T < 2 or T > mtp_qwen3_max_verify) return false;
        const idx = dmmvIdx(w.info.type_);
        if (idx >= 4) return false;
        const q8_btok = is_rocm and idx <= 2 and self.batch != null and mtpQ8TypeOn(idx);
        if (!q8_btok and (idx == 0 or idx == 2) and is_rocm and self.batch != null) return false;
        if (!envFlag("ZINC_SPEC_ACC", true)) return false;
        self.spec_acc_mode = 1;
        defer self.spec_acc_mode = 0;
        self.gemmDispatchPrefill(cmd, w, x, y, M, K, T);
        return true;
    }

    /// Whether a prompt of 2 to 31 tokens is read in one batch also without
    /// drafts (prefill_policy.Options.short_prompts).
    pub fn readsShortPrompts(self: *const ForwardCuda) bool {
        return self.short_prompts;
    }

    /// Whether this projection takes the shared Q8-activation GEMM path. Paired
    /// projections can use this to safely retain the quantized activation tile.
    fn prefillUsesQ8(self: *ForwardCuda, w: *const LoadedTensor, M: u32, T: u32) bool {
        if (w.info.type_ == .bf16) return false;
        const idx = dmmvIdx(w.info.type_);
        // The two-row speculative verifier mirrors decode's packed-Q8 matvecs.
        // Besides halving activation bandwidth versus f32 btok, using the same
        // quantization and reduction path keeps verification logits closely
        // aligned with ordinary greedy decode.
        if (is_rocm and self.use_spec_btok and T >= 2 and T <= mtp_qwen3_max_verify and self.batch != null and
            (idx == 0 or idx == 2) and M >= 1 and mtpQ8TypeOn(idx)) return true;
        if (self.use_cublas and T >= self.cublas_min_t and
            ((idx == 0 and self.use_cublas_q4) or (idx == 1 and self.use_cublas_q5) or
                (idx == 2 and self.use_cublas_q6) or (idx == 3 and self.use_cublas_q8))) return false;
        const use_f16 = idx == 0 and host_io.getenv("ZINC_PREFILL_F16") != null;
        const use_mma = !use_f16 and idx == 0 and host_io.getenv("ZINC_PREFILL_MMA") != null;
        const use_dp4a = !use_f16 and !use_mma and idx == 0 and host_io.getenv("ZINC_PREFILL_DP4A") != null;
        return self.batch != null and T >= 32 and M >= 64 and !use_f16 and !use_mma and !use_dp4a and
            (idx == 0 or (is_rocm and (idx == 1 or idx == 2 or idx == 3))) and prefillQ8On();
    }

    /// F32-weight projection over T tokens as one hipBLAS SGEMM: Y[T,M] = X[T,K]·W[M,K]^T.
    /// `dmmv_f32_batched` gives every (row, token) pair its own workgroup, so it
    /// re-reads the weight row T times; for Qwen 3.6's router (256x2048) and
    /// delta-net alpha/beta it was 15% of a 315-token prefill on the R9700.
    /// ROCm only (CUDA keeps its measured path); ZINC_F32_BLAS=0 opts out.
    /// Returns false when the caller should use the matvec.
    fn f32ProjectionBlas(self: *ForwardCuda, w: *const CudaBuffer, x: *const CudaBuffer, y: *const CudaBuffer, M: u32, K: u32, T: u32) bool {
        if (comptime !is_rocm) return false;
        if (T < f32_blas_min_t or M < f32_blas_min_m or !self.use_cublas) return false;
        if (!envFlag("ZINC_F32_BLAS", true)) return false;
        shim.cuda_cublas_sgemm_strided_batched(self.ctx, 1, 0, M, T, K, w.handle, 0, K, 0, x.handle, 0, K, 0, y.handle, 0, M, 0, 1, 0.0);
        return true;
    }

    /// The ROCm int8 WMMA GEMM for a weight type (dmmvIdx) and a token tile of
    /// 16, 48, 64, 80 or 112 (prefill_policy.wmmaLaunches).
    fn wmmaPipe(self: *ForwardCuda, idx: usize, tile: u32) *CudaPipeline {
        return switch (tile) {
            16 => switch (idx) {
                0 => &self.pipes.gemm_q4k_wmma_i8_t16,
                1 => &self.pipes.gemm_q5k_wmma_i8_t16,
                2 => &self.pipes.gemm_q6k_wmma_i8_t16,
                else => &self.pipes.gemm_q8_0_wmma_i8_t16,
            },
            48 => switch (idx) {
                0 => if (prefillWmmaQ4DirectOn()) &self.pipes.gemm_q4k_wmma_i8_t48_direct else &self.pipes.gemm_q4k_wmma_i8_t48,
                1 => &self.pipes.gemm_q5k_wmma_i8_t48,
                2 => &self.pipes.gemm_q6k_wmma_i8_t48,
                else => &self.pipes.gemm_q8_0_wmma_i8_t48,
            },
            64 => switch (idx) {
                0 => &self.pipes.gemm_q4k_wmma_i8_t64,
                1 => &self.pipes.gemm_q5k_wmma_i8_t64,
                2 => &self.pipes.gemm_q6k_wmma_i8_t64,
                else => &self.pipes.gemm_q8_0_wmma_i8_t64,
            },
            80 => switch (idx) {
                0 => &self.pipes.gemm_q4k_wmma_i8_t80,
                1 => &self.pipes.gemm_q5k_wmma_i8_t80,
                2 => &self.pipes.gemm_q6k_wmma_i8_t80,
                else => &self.pipes.gemm_q8_0_wmma_i8_t80,
            },
            112 => switch (idx) {
                0 => &self.pipes.gemm_q4k_wmma_i8,
                1 => &self.pipes.gemm_q5k_wmma_i8,
                2 => &self.pipes.gemm_q6k_wmma_i8,
                else => &self.pipes.gemm_q8_0_wmma_i8,
            },
            else => unreachable,
        };
    }

    /// The residual the ROCm WMMA GEMMs add a block's output projection into
    /// (gemmDispatchPrefillTo), or null with ZINC_PREFILL_WMMA_ACC=0, which
    /// keeps the projection in b.o and the separate add_inplace.
    fn wmmaResidual(self: *const ForwardCuda, b: *const BatchScratch) ?*const CudaBuffer {
        return if (self.prefill_wmma_acc) &b.hidden else null;
    }

    fn gemmDispatchPrefillImpl(self: *ForwardCuda, cmd: *command.CudaCommand, w: *const LoadedTensor, x: *const CudaBuffer, y: *const CudaBuffer, M: u32, K: u32, T: u32, reuse_q8: bool) void {
        _ = self.gemmDispatchPrefillTo(cmd, w, x, y, M, K, T, reuse_q8, null, false);
    }

    /// gemmDispatchPrefillImpl for a projection right after another one of the
    /// same activations. With `reuse_q8` the ROCm int8 WMMA GEMMs run beside
    /// the other projection's launches, which write another buffer: 2 to 9%
    /// less time for the two at 130 to 1,000 tokens, up to 1% at 4,096. They
    /// cannot start before the activations are quantized: the first launch of
    /// the other projection waits for that, and a queue starts its launches in
    /// order (gemmDispatchPrefillTo; the validator quantizes, multiplies and
    /// multiplies again beside it in one queue).
    fn gemmDispatchPrefillNext(self: *ForwardCuda, cmd: *command.CudaCommand, w: *const LoadedTensor, x: *const CudaBuffer, y: *const CudaBuffer, M: u32, K: u32, T: u32, reuse_q8: bool) void {
        _ = self.gemmDispatchPrefillTo(cmd, w, x, y, M, K, T, reuse_q8, null, reuse_q8 and self.prefill_wmma_overlap);
    }

    /// gemmDispatchPrefillImpl, which can also add the projection into a
    /// residual. When the ROCm int8 WMMA GEMMs or the short-prompt kernels
    /// take it and `acc_into` is set, they add their tiles into `acc_into`
    /// (acc_mode 1) and this returns true; `y` is left untouched. Every other
    /// path writes `y` and returns false, and the caller adds `y` into the
    /// residual itself. Their store's one f32 addition is add_inplace's, so the
    /// residual is the same bit for bit (tools/validate_rocm_wmma_acc.c,
    /// tools/validate_rocm_short_prompt.c). With `beside` the WMMA GEMMs'
    /// launches do not wait for the projection before this one
    /// (gemmDispatchPrefillNext).
    fn gemmDispatchPrefillTo(self: *ForwardCuda, cmd: *command.CudaCommand, w: *const LoadedTensor, x: *const CudaBuffer, y: *const CudaBuffer, M: u32, K: u32, T: u32, reuse_q8: bool, acc_into: ?*const CudaBuffer, beside: bool) bool {
        // dmmvIdx files unknown types under Q4_K; BF16 has its own route.
        if (w.info.type_ == .bf16) {
            self.bf16ProjectionPrefill(cmd, w, x, y, M, K, T);
            return false;
        }
        const idx = dmmvIdx(w.info.type_);

        // Plain-F32 projections are small in Qwen3.5's SSM (alpha/beta are
        // [48, 5120]) but occur twice per layer. The old fallback emitted one
        // dmmv launch per token: 212 * 2 * 48 = 20,352 launches for the reference
        // prompt. This kernel preserves the exact 256-thread reduction while
        // moving the token dimension into grid.y, collapsing that to 96 launches.
        if (idx == 4) {
            // Qwen4's router [n_embd -> 256]: hipBLAS picks an 8x8-tile SGEMM for
            // this narrow shape, several times slower than the 64x64 tiled kernel.
            if (self.q4) |*state| if (T >= 32 and envFlag("ZINC_F32_TILED", true)) {
                if (self.splitF16Projection(cmd, w, x, y, M, K, T)) return false;
                // Split K so the few 64x64 tiles of a narrow output fill the GPU.
                const parts: u32 = 8;
                const kchunk = ceilDiv(ceilDiv(K, parts), 32) * 32;
                const partial = if (parts > 1) state.splitScratch(@as(usize, parts) * T * M) else null;
                if (partial) |p| {
                    const sp = SplitKPush{ .M = M, .K = K, .T = T, .kchunk = kchunk };
                    cmd.dispatch(&self.pipes.gemm_f32_splitk, .{ ceilDiv(M, 64), ceilDiv(T, 64), ceilDiv(K, kchunk) }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, x, p }, &sp, @sizeOf(SplitKPush), 0);
                    const rp = SplitKReducePush{ .n = T * M, .parts = ceilDiv(K, kchunk) };
                    cmd.dispatch(&self.pipes.splitk_reduce, .{ ceilDiv(T * M, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ p, y }, &rp, @sizeOf(SplitKReducePush), 0);
                    return false;
                }
                const gp = GemmPush{ .M = M, .K = K, .T = T };
                cmd.dispatch(&self.pipes.gemm_f32, .{ ceilDiv(M, 64), ceilDiv(T, 64), 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &gp, @sizeOf(GemmPush), 0);
                return false;
            };
            if (self.f32ProjectionBlas(&w.gpu_buffer, x, y, M, K, T)) return false;
            const bp = MatvecBatchPush{
                .M = M,
                .K = K,
                .x_tok_stride = K,
                .y_tok_stride = M,
            };
            cmd.dispatch(&self.pipes.dmmv_f32_batched, .{ M, T, 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &bp, @sizeOf(MatvecBatchPush), 0);
            return false;
        }
        if (is_rocm and self.use_spec_btok and T >= 2 and T <= mtp_qwen3_max_verify and idx <= 2 and self.batch != null and mtpQ8TypeOn(idx)) {
            const b = &self.batch.?;
            if (!reuse_q8) {
                const qp = QuantActPush{ .K = K, .T = T };
                cmd.dispatch(&self.pipes.quantize_act_q8, .{ ceilDiv(K, 256), T, 1 }, .{ 256, 1, 1 }, &.{ x, &b.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
            }
            const q4k_v2 = idx == 0 and q4kBtokV2On();
            const q5k_v2 = idx == 1 and envFlag("ZINC_Q5K_BTOK_V2", true);
            const pipe: *CudaPipeline = switch (idx) {
                0 => switch (T) {
                    2 => if (q4k_v2) &self.pipes.dmmv_q4k_q8_btok2_v2 else &self.pipes.dmmv_q4k_q8_btok2,
                    3 => if (q4k_v2) &self.pipes.dmmv_q4k_q8_btok3_v2 else &self.pipes.dmmv_q4k_q8_btok3,
                    4 => if (q4k_v2) &self.pipes.dmmv_q4k_q8_btok4_v2 else &self.pipes.dmmv_q4k_q8_btok4,
                    else => unreachable,
                },
                1 => switch (T) {
                    2 => if (q5k_v2) &self.pipes.dmmv_q5k_q8_btok2_v2 else &self.pipes.dmmv_q5k_q8_btok2,
                    3 => if (q5k_v2) &self.pipes.dmmv_q5k_q8_btok3_v2 else &self.pipes.dmmv_q5k_q8_btok3,
                    4 => if (q5k_v2) &self.pipes.dmmv_q5k_q8_btok4_v2 else &self.pipes.dmmv_q5k_q8_btok4,
                    else => unreachable,
                },
                2 => switch (T) {
                    2 => &self.pipes.dmmv_q6k_q8_btok2,
                    3 => &self.pipes.dmmv_q6k_q8_btok3,
                    4 => &self.pipes.dmmv_q6k_q8_btok4,
                    else => unreachable,
                },
                else => unreachable,
            };
            const push = DmmvPush{ .M = M, .K = K, .acc_mode = self.spec_acc_mode };
            // Decode's Q6_K dense FFN down projection deliberately uses one
            // wave; mirror that work partition so each verifier row follows
            // the same accumulation tree. Other projections use two waves.
            const block: u32 = if (q4k_v2 or q5k_v2 or (idx == 2 and M == self.d.n_embd and K == self.d.n_ff)) 32 else dmmv_fast_block;
            cmd.dispatch(pipe, .{ M, 1, 1 }, .{ block, 1, 1 }, &.{ &w.gpu_buffer, &b.act_q8, y }, &push, @sizeOf(DmmvPush), 0);
            return false;
        }
        // Speculative target verification and MTP catch-up operate on 2..4
        // consecutive rows. The ordinary short-prefill fallback launches one
        // independent matvec per row and rereads every weight T times. Reuse the
        // serving btok kernels here: each weight row is decoded once and dotted
        // against every token, which is the key amortization behind verification.
        if (self.use_spec_btok and T >= 2 and T <= 27 and idx < 4) {
            const pipe: *CudaPipeline = switch (idx) {
                0 => &self.pipes.dmmv_q4k_btok[T - 2],
                1 => &self.pipes.dmmv_q5k_btok[T - 2],
                2 => &self.pipes.dmmv_q6k_btok[T - 2],
                3 => &self.pipes.dmmv_q8_0_btok[T - 2],
                else => unreachable,
            };
            const push = DmmvPush{ .M = M, .K = K, .acc_mode = self.spec_acc_mode };
            // Four rows per block share each activation load once the grid
            // stays wide (bit-identical; ZINC_Q8_BTOK_ROWS=0 keeps one row).
            if (idx == 3 and T <= 8 and M >= 2048 and envFlag("ZINC_Q8_BTOK_ROWS", true)) {
                if (T == 8 and self.use_btok8_ph and K == 4096 and M % 2 == 0) {
                    cmd.dispatch(&self.pipes.dmmv_q8_0_btok8_ph, .{ self.btok8_ph_grid, 1, 1 }, .{ btok8_ph_block, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &push, @sizeOf(DmmvPush), 0);
                    return false;
                }
                if (T == 8 and self.use_btok_lds) {
                    cmd.dispatch(&self.pipes.dmmv_q8_0_btok8_r4x4, .{ ceilDiv(M, 16), 1, 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &push, @sizeOf(DmmvPush), 0);
                    return false;
                }
                if (T < 8 and self.use_btok_ph_rows and K == 4096 and M % 2 == 0) if (btokRowsIndex(&btok_ph_row_counts, T)) |i| {
                    cmd.dispatch(&self.pipes.dmmv_q8_0_btok_ph[i], .{ self.btok_rows_grid, 1, 1 }, .{ btok8_ph_block, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &push, @sizeOf(DmmvPush), 0);
                    return false;
                };
                cmd.dispatch(&self.pipes.dmmv_q8_0_btok_r4[T - 2], .{ ceilDiv(M, 4), 1, 1 }, .{ 64, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &push, @sizeOf(DmmvPush), 0);
                return false;
            }
            cmd.dispatch(pipe, .{ M, 1, 1 }, .{ dmmv_fast_block, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &push, @sizeOf(DmmvPush), 0);
            return false;
        }
        if (self.use_cublas and T >= self.cublas_min_t and ((idx == 0 and self.use_cublas_q4) or (idx == 1 and self.use_cublas_q5) or (idx == 2 and self.use_cublas_q6) or (idx == 3 and self.use_cublas_q8))) cublas: {
            const b = &self.batch.?;

            // Determine fp16 weight source: lazy cache (persistent) or scratch
            // (per-GEMM dequant round-trip). The cache eliminates the dequant
            // kernel on 2nd+ prefill calls → ~30% GEMM speedup.
            var w_f16_handle = b.w_f16.handle; // default: scratch
            var need_dequant = true;

            if (self.w_f16_cache) |*cache| {
                const key = @intFromPtr(w.gpu_buffer.handle);
                if (cache.getPtr(key)) |cached| {
                    // Cache HIT: use persistent fp16 weight, skip dequant
                    w_f16_handle = cached.handle;
                    need_dequant = false;
                } else cache_fill: {
                    // Cache MISS: try to allocate persistent buffer + dequant into it
                    const bytes = @as(usize, M) * K * @sizeOf(u16);
                    if (!self.weightCacheRoom(bytes)) break :cache_fill;
                    cache.ensureUnusedCapacity(1) catch break :cache_fill;
                    const new_buf = self.weightCacheBuffer(bytes);
                    if (new_buf) |dq_buf| {
                        if (idx == 0) {
                            const dq = DequantQ4KPush{ .M = M, .K = K };
                            cmd.dispatch(&self.pipes.dequant_q4k_to_f16, .{ ceilDiv(M * K, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, &dq_buf }, &dq, @sizeOf(DequantQ4KPush), 0);
                        } else if (idx == 1) {
                            const dq = DequantQ5KPush{ .M = M, .K = K };
                            cmd.dispatch(&self.pipes.dequant_q5k_to_f16, .{ ceilDiv(M * K, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, &dq_buf }, &dq, @sizeOf(DequantQ5KPush), 0);
                        } else if (idx == 2) {
                            const dq = DequantQ6KPush{ .M = M, .K = K };
                            cmd.dispatch(&self.pipes.dequant_q6k_to_f16, .{ ceilDiv(M * K, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, &dq_buf }, &dq, @sizeOf(DequantQ6KPush), 0);
                        } else {
                            self.q8ToF16(cmd, &w.gpu_buffer, &dq_buf, M, K);
                        }
                        cache.putAssumeCapacity(key, dq_buf);
                        self.w_f16_cache_bytes += bytes;
                        w_f16_handle = dq_buf.handle;
                        need_dequant = false;
                    }
                    // else: alloc failed → fall through to scratch dequant below
                }
            }

            // Scratch dequant (first call or cache alloc failure)
            if (need_dequant) {
                // The scratch holds one layer weight. A larger one (an LM head)
                // with no room for a cached copy takes the quantized GEMM below:
                // the one kernel choice left to free VRAM (see f16Weight). Qwen4
                // never reaches it; its verify scores rows with the 4-bit head.
                if (@as(usize, M) * K * @sizeOf(u16) > b.w_f16.size) break :cublas;
                if (idx == 0) {
                    const dq = DequantQ4KPush{ .M = M, .K = K };
                    cmd.dispatch(&self.pipes.dequant_q4k_to_f16, .{ ceilDiv(M * K, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, &b.w_f16 }, &dq, @sizeOf(DequantQ4KPush), 0);
                } else if (idx == 1) {
                    const dq = DequantQ5KPush{ .M = M, .K = K };
                    cmd.dispatch(&self.pipes.dequant_q5k_to_f16, .{ ceilDiv(M * K, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, &b.w_f16 }, &dq, @sizeOf(DequantQ5KPush), 0);
                } else if (idx == 2) {
                    const dq = DequantQ6KPush{ .M = M, .K = K };
                    cmd.dispatch(&self.pipes.dequant_q6k_to_f16, .{ ceilDiv(M * K, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, &b.w_f16 }, &dq, @sizeOf(DequantQ6KPush), 0);
                } else {
                    self.q8ToF16(cmd, &w.gpu_buffer, &b.w_f16, M, K);
                }
                w_f16_handle = b.w_f16.handle;
            }

            self.act16Prepare(cmd, x, T * K);
            self.hgemmAct16(cmd, w_f16_handle, y, M, T, K);
            return false;
        }
        // Fallback: batched tiled GEMM for T >= 32 (reads weight once per tile
        // instead of Tx). Per-token DMMV for T < 32 (avoids 64-token tile waste).
        // ZINC_PREFILL_F16=1: use pre-dequanted fp16 weights (skip dequant entirely)
        // when a cached fp16 version exists. 10-30x faster GEMM.
        // ZINC_PREFILL_DP4A=1: DP4a int8 dot product.
        // ZINC_PREFILL_TC=0: opt out of Q4_K tensor-core (default on).
        // ZINC_PREFILL_Q8_TC=0: opt out of the Q8_0 tensor-core shared-expert path.
        const use_f16 = idx == 0 and host_io.getenv("ZINC_PREFILL_F16") != null;
        const use_mma = !use_f16 and idx == 0 and host_io.getenv("ZINC_PREFILL_MMA") != null;
        const use_dp4a = !use_f16 and !use_mma and idx == 0 and host_io.getenv("ZINC_PREFILL_DP4A") != null;
        const use_q8 = !use_f16 and !use_mma and !use_dp4a and
            (idx == 0 or (is_rocm and (idx == 1 or idx == 2))) and prefillQ8On();
        // Level Zero has none of the WMMA tiles below; when the f16 GEMM above
        // could not run (a weight larger than its dequant scratch), the plain
        // tiled kernels (pipes.gemm) do.
        const use_lowsmem = !is_level_zero and !use_f16 and !use_mma and !use_dp4a and !use_q8 and idx == 0 and (host_io.getenv("ZINC_PREFILL_LOWSMEM") == null or
            !std.mem.eql(u8, host_io.getenv("ZINC_PREFILL_LOWSMEM").?, "0"));
        const use_tc = !is_level_zero and !use_f16 and !use_dp4a and !use_lowsmem and idx == 0 and (host_io.getenv("ZINC_PREFILL_TC") == null or
            !std.mem.eql(u8, host_io.getenv("ZINC_PREFILL_TC").?, "0"));

        // Check for cached fp16 weight when ZINC_PREFILL_F16 is set
        if (use_f16) {
            if (self.w_f16_cache) |*cache| {
                const key = @intFromPtr(w.gpu_buffer.handle);
                if (cache.getPtr(key)) |cached| {
                    // Cache HIT: dispatch fp16 TC GEMM (no dequant!)
                    const push = GemmPush{ .M = M, .K = K, .T = T, .a_offset = 0 };
                    cmd.dispatch(&self.pipes.gemm_f16_tc, .{ ceilDiv(M, 64), ceilDiv(T, 64), 1 }, .{ 256, 1, 1 }, &.{ cached, x, y }, &push, @sizeOf(GemmPush), 0);
                    return false;
                }
                // Cache MISS: dequant to fp16 and cache for future use
                const new_buf = self.weightCacheBuffer(@as(usize, M) * K * @sizeOf(u16));
                if (new_buf) |dq_buf| {
                    if (idx == 0) {
                        const dq = DequantQ4KPush{ .M = M, .K = K };
                        cmd.dispatch(&self.pipes.dequant_q4k_to_f16, .{ ceilDiv(M * K, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, &dq_buf }, &dq, @sizeOf(DequantQ4KPush), 0);
                        cache.put(key, dq_buf) catch {};
                        if (cache.getPtr(key)) |cached| {
                            const push = GemmPush{ .M = M, .K = K, .T = T, .a_offset = 0 };
                            cmd.dispatch(&self.pipes.gemm_f16_tc, .{ ceilDiv(M, 64), ceilDiv(T, 64), 1 }, .{ 256, 1, 1 }, &.{ cached, x, y }, &push, @sizeOf(GemmPush), 0);
                            return false;
                        }
                    }
                }
                // Fall through to normal path if cache alloc failed
            }
        }
        // The ROCm WMMA GEMMs read whole 128-row weight tiles without a row
        // check; other widths (a Qwen4 UD quant's Q5_K MTP mixer has 260
        // rows) take the per-row matvec.
        const tiles_fit = !(comptime is_rocm) or !use_q8 or M % 128 == 0;
        if (T >= 32 and M >= 64 and idx < 4 and tiles_fit) {
            const push = GemmPush{ .M = M, .K = K, .T = T };
            if (use_mma) {
                cmd.dispatch(&self.pipes.gemm_q4k_mma_lowsmem, .{ ceilDiv(M, 64), ceilDiv(T, 64), 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &push, @sizeOf(GemmPush), 0);
            } else if (use_q8) {
                // Pre-quant tiled DP4a: quantize input to Q8_0, then tiled DP4a GEMM
                if (self.batch) |b| {
                    if (!reuse_q8) {
                        const qp = QuantActPush{ .K = K, .T = T };
                        cmd.dispatch(&self.pipes.quantize_act_q8, .{ ceilDiv(K, 256), T, 1 }, .{ 256, 1, 1 }, &.{ x, &b.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
                    }
                    if (comptime is_rocm) {
                        const out = acc_into orelse y;
                        const q8push = GemmPush{ .M = M, .K = K, .T = T, .q8_stride = K / 32 * 36, .acc_mode = @intFromBool(acc_into != null) };
                        // Long prompts usually end in a partial 112-column tile.
                        // Reuse the already-compiled short-prompt kernels for that
                        // remainder instead of making the generic seven-fragment
                        // kernel compute as many as 96 throwaway columns.
                        const plan = prefill_policy.wmmaLaunches(T, .{ .tuned = prefillWmmaTilesOn(), .t80 = prefillWmmaT80On(), .tail = prefillWmmaTailOn() });
                        if (plan.main.tile == 112 and idx <= 2 and self.prefill_wmma_m256 and prefill_policy.wmmaWideBlocks(M, plan.main.tiles, idx == 2, self.wgp_count)) {
                            const share = prefill_policy.wmmaTilesPerLaunch(M, K);
                            var first: u32 = 0;
                            while (first < plan.main.tiles) : (first += share) {
                                var part = q8push;
                                part.x_offset = first * 112 * K * 4;
                                const grid = [3]u32{ ceilDiv(M, 256), @min(share, plan.main.tiles - first), 1 };
                                // The parts write different tokens, so only the first waits for the launches before it. The rules
                                // this relies on are the tail's below.
                                if (beside or (first > 0 and self.prefill_wmma_overlap))
                                    cmd.dispatchUnordered(&self.pipes.gemm_wmma_i8_m256[idx], grid, .{ 512, 1, 1 }, &.{ &w.gpu_buffer, x, &b.act_q8, out }, &part, @sizeOf(GemmPush), 0)
                                else
                                    cmd.dispatch(&self.pipes.gemm_wmma_i8_m256[idx], grid, .{ 512, 1, 1 }, &.{ &w.gpu_buffer, x, &b.act_q8, out }, &part, @sizeOf(GemmPush), 0);
                            }
                        } else {
                            const main_pipe = self.wmmaPipe(idx, plan.main.tile);
                            const grid = [3]u32{ ceilDiv(M, 128), plan.main.tiles, 1 };
                            if (beside)
                                cmd.dispatchUnordered(main_pipe, grid, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, x, &b.act_q8, out }, &q8push, @sizeOf(GemmPush), 0)
                            else
                                cmd.dispatch(main_pipe, grid, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, x, &b.act_q8, out }, &q8push, @sizeOf(GemmPush), 0);
                        }
                        if (plan.tail) |tail| {
                            var tail_push = q8push;
                            tail_push.x_offset = tail.first * K * 4;
                            // The tail runs beside the main launch, on the
                            // processors its last round leaves free: a tenth
                            // to a quarter less time for a product of 130 to
                            // 510 tokens than one after the other, nothing at
                            // 4,096. rocm_dispatch_unordered launches it with
                            // hipExtAnyOrderLaunch, which clears its AQL
                            // barrier bit. Why that cannot reorder anything:
                            // - Its inputs. The tail reads act_q8, written by
                            //   the quantize above (or, with reuse_q8, by an
                            //   earlier ordered launch), and with acc_mode the
                            //   residual columns it adds into. The main launch
                            //   keeps its barrier bit, so it starts only once
                            //   every earlier launch has finished. The packet
                            //   processor launches packets in queue order, so
                            //   the tail cannot start before the main launch
                            //   has, and it sees every earlier write. Both are
                            //   the HSA AQL queue rules (packets launch in
                            //   order and may complete out of order; a packet
                            //   with the barrier bit set launches only after
                            //   all preceding packets complete), not properties
                            //   of one GPU or driver. A probe checked them on
                            //   the R9700 (PR #265).
                            // - What follows. The next ordered dispatch keeps
                            //   its barrier bit and waits for all of them.
                            //   Host waits drain both as well. The default
                            //   ZINC_ROCM_LIGHT_COMMANDS=1 fences with
                            //   hipStreamSynchronize; =0 records an event per
                            //   command group and waits on it. That switch
                            //   picks the host wait only. The stream, the
                            //   packet order and the barrier bits stay the same.
                            // - A projection beside this one
                            //   (gemmDispatchPrefillNext) reads the same
                            //   act_q8 and writes another buffer. Its main
                            //   launch is unordered too, but comes behind this
                            //   one's in the queue, so act_q8 is complete.
                            // - Each other. The main launch writes the token
                            //   columns [0, tail.first) of `out` and the tail
                            //   [tail.first, T) (wmmaLaunches; a prefill_policy
                            //   test checks that the launches cover every token
                            //   once). With acc_mode (out += tile) on, that
                            //   disjointness keeps the two launches'
                            //   read-modify-writes independent. `disjoint`
                            //   rechecks it here, so a plan that ever broke it
                            //   would launch the tail in order instead.
                            // A captured stream keeps the ordinary launch (see
                            // rocm_dispatch_unordered), and so does
                            // ZINC_PREFILL_WMMA_OVERLAP=0.
                            const tail_pipe = self.wmmaPipe(idx, tail.tile);
                            const disjoint = plan.main.tile * plan.main.tiles == tail.first;
                            if (disjoint and self.prefill_wmma_overlap)
                                cmd.dispatchUnordered(tail_pipe, .{ ceilDiv(M, 128), tail.tiles, 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, x, &b.act_q8, out }, &tail_push, @sizeOf(GemmPush), 0)
                            else
                                cmd.dispatch(tail_pipe, .{ ceilDiv(M, 128), tail.tiles, 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, x, &b.act_q8, out }, &tail_push, @sizeOf(GemmPush), 0);
                        }
                        return acc_into != null;
                    } else {
                        const q8push = GemmPush{ .M = M, .K = K, .T = T, .q8_stride = K / 32 * 36 };
                        cmd.dispatch(&self.pipes.gemm_q4k_dp4a, .{ ceilDiv(M, 64), ceilDiv(T, 64), 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, x, &b.act_q8, y }, &q8push, @sizeOf(GemmPush), 0);
                    }
                } else {
                    cmd.dispatch(&self.pipes.gemm_q4k_tc_lowsmem, .{ ceilDiv(M, 64), ceilDiv(T, 64), 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &push, @sizeOf(GemmPush), 0);
                }
            } else if (use_dp4a) {
                cmd.dispatch(&self.pipes.gemm_q4k_dp4a, .{ ceilDiv(M, 64), ceilDiv(T, 64), 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, x, x, y }, &push, @sizeOf(GemmPush), 0);
            } else if (is_level_zero) {
                cmd.dispatch(&self.pipes.gemm[idx], .{ ceilDiv(M, 64), ceilDiv(T, 64), 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &push, @sizeOf(GemmPush), 0);
            } else if (idx == 3 and q8TcLowsmemOn()) {
                cmd.dispatch(&self.pipes.gemm_q8_0_tc_lowsmem, .{ ceilDiv(M, 64), ceilDiv(T, 64), 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &push, @sizeOf(GemmPush), 0);
            } else if (idx == 2) {
                cmd.dispatch(&self.pipes.gemm_q6k_tc_lowsmem, .{ ceilDiv(M, 64), ceilDiv(T, 64), 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &push, @sizeOf(GemmPush), 0);
            } else if (idx == 1) {
                cmd.dispatch(&self.pipes.gemm_q5k_tc_lowsmem, .{ ceilDiv(M, 64), ceilDiv(T, 64), 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &push, @sizeOf(GemmPush), 0);
            } else if (use_lowsmem) {
                cmd.dispatch(&self.pipes.gemm_q4k_tc_lowsmem, .{ ceilDiv(M, 64), ceilDiv(T, 64), 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &push, @sizeOf(GemmPush), 0);
            } else if (use_tc) {
                cmd.dispatch(&self.pipes.gemm_q4k_tc, .{ ceilDiv(M, 64), ceilDiv(T, 64), 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &push, @sizeOf(GemmPush), 0);
            } else {
                cmd.dispatch(&self.pipes.gemm[idx], .{ ceilDiv(M, 64), ceilDiv(T, 64), 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &push, @sizeOf(GemmPush), 0);
            }
        } else {
            const push = DmmvPush{ .M = M, .K = K };
            if (self.short_prompts and T > 1 and T < 32 and idx < 3 and K % 1024 == 0) {
                // The bits of the matvecs below, from one pass over the weight.
                const plan = prefill_policy.shortLaunches(T);
                const short = GemmPush{ .M = M, .K = K, .T = plan.whole, .acc_mode = @intFromBool(acc_into != null) };
                const args = [_]*const CudaBuffer{ &w.gpu_buffer, x, acc_into orelse y };
                if (plan.whole > 0)
                    cmd.dispatch(&self.pipes.gemm_short[3 + idx], .{ ceilDiv(plan.whole, 16), ceilDiv(M, 32), 1 }, .{ 512, 1, 1 }, &args, &short, @sizeOf(GemmPush), 0);
                if (plan.rest > 0) {
                    var rest = short;
                    rest.T = plan.rest;
                    rest.x_offset = plan.whole * K * 4;
                    rest.y_offset = plan.whole * M * 4;
                    // Other tokens than the launch before it, which itself
                    // waited for all earlier ones: so beside it.
                    dispatchBeside(cmd, plan.whole > 0 and self.prefill_wmma_overlap, &self.pipes.gemm_short[idx], .{ 1, ceilDiv(M, 32), 1 }, .{ 512, 1, 1 }, &args, &rest, @sizeOf(GemmPush), 0);
                }
                return acc_into != null;
            }
            if (idx < 4) {
                cmd.dispatch(&self.pipes.dmmv_fast[idx], .{ M, T, 1 }, .{ dmmv_fast_block, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &push, @sizeOf(DmmvPush), 0);
            } else {
                var t: u32 = 0;
                while (t < T) : (t += 1) {
                    const tp = DmmvPush{ .M = M, .K = K, .x_offset = t * K * 4, .y_offset = t * M * 4 };
                    cmd.dispatch(&self.pipes.dmmv[idx], .{ M, 1, 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &tp, @sizeOf(DmmvPush), 0);
                }
            }
        }
        return false;
    }

    /// Allocate (or reuse) the token-major batched scratch for T tokens. When
    /// device memory runs out and the prefill weight cache holds copies, they
    /// are freed and the allocation retried (evictWeightCache). Qwen4 sizes
    /// its batch before the cache fills (reserveRuntimeScratch); this covers
    /// the models whose batch grows with the prompt.
    fn ensureBatch(self: *ForwardCuda, T: u32) !*BatchScratch {
        return self.allocBatch(T) catch |err| {
            if (err != error.CudaBufferAllocFailed or !self.evictWeightCache()) return err;
            return self.allocBatch(T);
        };
    }

    fn allocBatch(self: *ForwardCuda, T: u32) !*BatchScratch {
        @setEvalBranchQuota(4000);
        if (self.batch) |*bb| {
            if (bb.t_cap >= T) {
                if (self.q4) |*state| {
                    _ = try state.batchScratch(self.ctx, T);
                    try state.qsaScratch(self.ctx, T);
                }
                return bb;
            }
            self.freeBatch();
        }
        const d = self.d;
        const ctx = self.ctx;
        const f4 = @sizeOf(f32);
        // Qwen4's mixer down projections read all hc residual streams of a token.
        const hc_k: u32 = if (self.q4) |*state| state.layout.hc * d.n_embd else 0;
        const max_k = @max(@max(@max(d.n_embd, d.q_dim), @max(d.d_inner, d.n_ff)), hc_k);
        const max_w = @max(@max(d.conv_channels, 2 * d.q_dim), d.n_ff) * @max(d.n_embd, d.n_ff);
        // Effort 29 T2: MoE prefill scratch. n_ff is the routed-expert intermediate
        // (ef) on the MoE rows; gate/up/swiglu_ff also serve the shared expert
        // (shexp_ff), so size them to the larger of the two. The routed buffers are
        // size-1 stubs on the dense qwen35 (n_experts==0).
        const max_ff = @max(d.n_ff, d.shexp_ff);
        const moe = d.n_experts > 0;
        const nu = @max(@as(u32, 1), d.n_experts_used);
        const e_gu = if (moe) T * nu * d.n_ff * f4 else f4; // [T, n_used*ef]
        const e_dn = if (moe) T * nu * d.n_embd * f4 else f4; // [T, n_used*n_embd]
        var scratch = std.mem.zeroes(BatchScratch);
        errdefer inline for (@typeInfo(BatchScratch).@"struct".field_names) |name| {
            if (comptime @TypeOf(@field(scratch, name)) == CudaBuffer) buffer.freeBuffer(&@field(scratch, name));
        };
        scratch.t_cap = T;
        scratch.ssm_seen = try buffer.createBuffer(ctx, 32 * @sizeOf(u32));
        buffer.upload(ctx, &scratch.ssm_seen, std.mem.asBytes(&std.mem.zeroes([32]u32)));
        if (!self.model.placement.host_embeddings)
            scratch.w_f16 = try buffer.createBuffer(ctx, max_w * @sizeOf(u16));
        scratch.router_logits_e = try buffer.createBuffer(ctx, if (moe) T * d.n_experts * f4 else f4);
        scratch.router_table_e = try buffer.createBuffer(ctx, if (moe) T * 2 * nu * f4 else f4);
        // What a chunk keeps from block to block.
        const row = T * d.n_embd * f4;
        const kept = .{ .hidden = row, .norm = row, .o = row, .ffn_norm = row, .act_f16 = T * max_k * @sizeOf(u16), .act_q8 = native_memory_estimate.actQ8Bytes(T, @max(max_k, nu * d.n_ff)) };
        // Four groups of buffers that live only inside a block: attention's,
        // the SSM's, the routed experts' and a dense feed-forward's, which is
        // the shared expert's where there are routed ones. Blocks run one after
        // another, so where memory is short they use the same: the first three
        // beside the expert cache, 0.38 GiB less at 2,048 tokens, and all four
        // in a dense model whose weights fill the card, 62 MiB less at 224.
        const groups = .{
            .{ .qfull = T * 2 * d.q_dim * f4, .q = T * d.q_dim * f4, .attn_gate = T * d.q_dim * f4, .k = T * d.kv_dim * f4, .v = T * d.kv_dim * f4, .attn_out = T * d.q_dim * f4 },
            .{ .qkv = T * d.conv_channels * f4, .conv_out = T * d.conv_channels * f4, .z = T * d.d_inner * f4, .alpha = T * d.dt_rank * f4, .beta = T * d.dt_rank * f4, .delta_out = T * d.d_inner * f4, .ssm_gn = T * d.d_inner * f4 },
            .{ .gate_e = e_gu, .up_e = e_gu, .swiglu_e = e_gu, .down_e = e_dn },
            .{ .gate_ff = T * max_ff * f4, .up_ff = T * max_ff * f4, .swiglu_ff = T * max_ff * f4 },
        };
        const dense = self.weightsFillCard();
        const shared: usize = if (dense) 4 else if (self.model.expert_pool != null) 3 else 0;
        var most: usize = 0;
        inline for (groups, 0..) |group, i| {
            if (i < shared) most = @max(most, blockBytes(group));
        }
        if (shared > 0) scratch.blocks = try buffer.createBuffer(ctx, most + if (dense) blockBytes(kept) else 0);
        var block = buffer.Block{ .memory = scratch.blocks };
        inline for (groups, 0..) |group, i| {
            block.used = 0;
            try makeBuffers(ctx, &scratch, group, if (i < shared) &block else null);
        }
        block.used = most;
        try makeBuffers(ctx, &scratch, kept, if (dense) &block else null);
        scratch.gate_scalar_e = try buffer.createBuffer(ctx, if (moe) T * f4 else f4);
        scratch.padded_order = try buffer.createBuffer(ctx, if (moe) @max(@as(u32, 1), T * nu + 64 * d.n_experts) * @sizeOf(u32) else f4);
        scratch.tile_expert = try buffer.createBuffer(ctx, if (moe) @max(@as(u32, 1), (T * nu >> 4) + d.n_experts + 2) * @sizeOf(u32) else f4);
        // Qwen4's hyper-connection activations grow with the same chunk, so
        // bounded_prefill.fit sizes both. Grow them before publishing the new
        // scratch: if they run out of memory the errdefer above frees it, and
        // self.batch must not keep those handles for fit's smaller retry.
        if (self.q4) |*state| {
            _ = try state.batchScratch(ctx, T);
            try state.qsaScratch(ctx, T);
        }
        self.batch = scratch;
        return &self.batch.?;
    }

    fn freeBatch(self: *ForwardCuda) void {
        if (self.batch) |*bb| {
            inline for (.{ &bb.hidden, &bb.norm, &bb.o, &bb.qfull, &bb.q, &bb.attn_gate, &bb.k, &bb.v, &bb.attn_out, &bb.qkv, &bb.conv_out, &bb.z, &bb.alpha, &bb.beta, &bb.delta_out, &bb.ssm_seen, &bb.ssm_gn, &bb.ffn_norm, &bb.gate_ff, &bb.up_ff, &bb.swiglu_ff, &bb.act_f16, &bb.w_f16, &bb.act_q8, &bb.router_logits_e, &bb.router_table_e, &bb.gate_e, &bb.up_e, &bb.swiglu_e, &bb.down_e, &bb.gate_scalar_e, &bb.padded_order, &bb.tile_expert, &bb.blocks }) |buf| {
                buffer.freeBuffer(buf);
            }
            self.batch = null;
        }
    }

    pub fn decodeBatch(self: *ForwardCuda, tokens: []const u32, positions: []const u32, slots: []const u32, out: []u32) !void {
        try self.settleSsmRollback();
        // Per-token fallback can overwrite prefix KV from position zero: in
        // the one sequence, or in the slot that row decodes on.
        if (self.q4_slots) |s| {
            for (positions, slots) |pos, slot| if (slot < s.n) if (s.prompt_caches[slot]) |*cache| {
                if (pos < cache.tokens.len) cache.valid = false;
            };
        } else if (self.prompt_cache) |*cache| {
            for (positions) |pos| if (cache.valid and pos < cache.tokens.len) self.setAsidePrompt();
        }
        if (self.q4 != null) {
            // One slot is the ordinary decode state. Several decode one row
            // at a time, each on its own slot's state.
            if (self.q4_slots == null and (tokens.len != 1 or slots[0] != 0)) return error.SlotStateNotAllocated;
            // Check every row first, so a bad slot leaves `out` untouched.
            for (slots, 0..) |slot, i| {
                if (slot >= @max(self.n_slots, 1)) return error.SlotStateNotAllocated;
                for (slots[0..i]) |prev| if (prev == slot) return error.InvalidSlotCapacity;
            }
            if (tokens.len >= 2) if (self.q4_slots) |s| if (s.batched) return self.q4DecodeRows(tokens, positions, slots, out);
            for (tokens, positions, slots, out) |token, pos, slot, *next| {
                try self.useQ4Slot(slot);
                next.* = try self.decodeStep(token, pos, true);
            }
            return;
        }
        const d = self.d;
        const ctx = self.ctx;
        if (self.kv_k_slots == null) return error.SlotStateNotAllocated;
        // Prompts set aside may have rows where this one writes.
        if (self.n_slots == 1) for (positions) |pos| try self.holdRows(pos + 1);
        const B: u32 = @intCast(tokens.len);
        std.debug.assert(positions.len == B and slots.len == B and out.len == B);
        const f4 = @sizeOf(f32);

        // A single active HTTP request should use the same launch-collapsed,
        // fused matvec chain as CLI decode, with only the recurrent/KV buffers
        // redirected to its scheduler slot. The generic B-wide path otherwise
        // pays three synchronous metadata uploads and misses the serial fusion
        // set at B=1. True concurrent batches continue through the code below.
        if (B == 1 and (self.q8_kv_arith or b1MatvecOn())) {
            out[0] = try self.decodeSlotStep(tokens[0], positions[0], slots[0]);
            return;
        }

        // Effort 28 B==1 matvec fast path: when this step batches a single
        // sequence, route the per-layer projection/FFN GEMMs (`gemmDispatch`) to
        // the tuned matvec. `defer` clears it so an early-return error never leaks
        // the flag past this call (production decodeStep/prefillStep never set it).
        self.decode_b1 = (B == 1) and (self.decode_b1_force orelse b1MatvecOn());
        defer self.decode_b1 = false;
        // Small-B (2..8) Q4_K token-batch matvec fast path (opt-in). `defer` clears
        // it so an early-return error never leaks the flag past this call.
        self.decode_mrow = (B >= 2 and B <= 27) and (self.decode_mrow_force orelse mrowMatvecOn());
        defer self.decode_mrow = false;
        // MoE shared-expert batching RIDES the btok path: batching the dense shared
        // expert over B rows is only a win when the batched GEMM is the bandwidth-
        // bound `btok` matvec — through the 64×64 tile GEMM it is SLOWER than the
        // per-row matvec at small B (tile-padding tax, measured −16% at B=4). So gate
        // it on `decode_mrow` (= mrow/btok active) → no regression on the default
        // mrow-off path. `defer` clears it so a forced A/B value never leaks.
        self.moe_shared_batched = self.decode_mrow and (self.moe_shared_batched_force orelse moeSharedBatchedOn());
        defer self.moe_shared_batched = false;
        // MoE launch-collapse (async routed-expert path drops its per-row sync).
        // Default-on; harness `_force` restores the per-row sync for an A/B. `defer`
        // resets the live flag (the default field value stays true for serial paths
        // that never touch it — harmless since they never run the routed-batch path).
        self.moe_collapse = self.moe_collapse_force orelse true;
        defer self.moe_collapse = true;
        // DENSE batched-decode launch-collapse (async submit + single tail drain).
        // Default-on; `_force` restores the per-layer sync for the harness A/B.
        self.decode_collapse = self.decode_collapse_force orelse true;
        defer self.decode_collapse = true;
        // Effort 29 T3: route the B>27 serving GEMMs through cuBLAS fp16 TC (the
        // f32 tile GEMM's regime). Independent of decode_mrow (btok owns B≤27). The
        // min-B is tunable for the A/B sweep (ZINC_SERVE_CUBLAS_MINB). `defer` clears
        // the live flag so a forced value never leaks past this call.
        if (host_io.getenv("ZINC_SERVE_CUBLAS_MINB")) |mb| {
            self.serve_cublas_min_b = std.fmt.parseInt(u32, mb, 10) catch self.serve_cublas_min_b;
        }
        self.serve_cublas = (B >= self.serve_cublas_min_b) and (self.serve_cublas_force orelse serveCublasOn());
        defer self.serve_cublas = false;
        // Effort 29 T3 option-b: resident fp16 weight cache for the serving GEMMs.
        // Only meaningful when serve_cublas engages; lazily inits the map + reads
        // the budget cap on first enable. ADDITIVE — the cache only changes WHERE
        // the fp16 weight comes from (resident vs per-step scratch), the fp16 bytes
        // are bit-identical to the per-step dequant → same token-correctness.
        self.serve_wcache_on = self.serve_cublas and (self.serve_wcache_force orelse serveWcacheOn());
        if (self.serve_wcache_on and self.serve_wcache == null) {
            self.serve_wcache = std.AutoHashMap(usize, CudaBuffer).init(self.allocator);
            if (host_io.getenv("ZINC_SERVE_WCACHE_MB")) |mb| {
                if (std.fmt.parseInt(usize, mb, 10) catch null) |v| self.serve_wcache_cap = v * 1024 * 1024;
            }
        }

        const db = try self.ensureDecodeBatch(B);
        const out_norm = self.model.get("output_norm.weight") orelse return error.MissingTensor;
        const lm_head = self.model.get("output.weight") orelse return error.MissingTensor;

        // EMBED all B rows into db.hidden, SAME kernel/weight as serial decodeStep
        // so the projection inputs are bit-aligned. Suspect-#2 port: collapse the
        // per-row B-serial round-trips. GPU path: upload all B token ids ONCE to
        // tok_scratch, then ONE command buffer dispatches embed_q4k per row (the
        // kernel reads tok[0] → alias tok_scratch at bi·4 for the bi-th id) into
        // each row's db.hidden slice → ONE commitAndWait (was B). CPU path: dequant
        // all B rows into the persistent embed_host, ONE upload to the contiguous
        // [B,n_embd] db.hidden (was B uploads).
        var bi: u32 = 0;
        while (bi < B) : (bi += 1) std.debug.assert(slots[bi] < self.n_slots and positions[bi] < self.slot_ctx);
        if (self.embed_gpu) {
            const tok_buf = &self.tok_scratch.?;
            buffer.upload(ctx, tok_buf, std.mem.sliceAsBytes(tokens));
            const push = EmbedPush{ .K = d.n_embd, .vocab = d.vocab };
            const nsb = d.n_embd / 256;
            var cmd = try command.beginCommand(ctx);
            bi = 0;
            while (bi < B) : (bi += 1) {
                var hrow = try buffer.aliasBuffer(&db.hidden, bi * d.n_embd * f4, d.n_embd * f4);
                defer buffer.freeBuffer(&hrow);
                var trow = try buffer.aliasBuffer(tok_buf, bi * @sizeOf(u32), @sizeOf(u32));
                defer buffer.freeBuffer(&trow);
                cmd.dispatch(&self.pipes.embed_q4k, .{ nsb, 1, 1 }, .{ 256, 1, 1 }, &.{ self.embed_weight.?, &trow, &hrow }, &push, @sizeOf(EmbedPush), 0);
            }
            cmd.commitAndWait();
        } else {
            const host = self.embed_host.?[0 .. B * d.n_embd];
            bi = 0;
            while (bi < B) : (bi += 1) {
                self.model.dequantEmbeddingRow(tokens[bi], host[bi * d.n_embd ..][0..d.n_embd]);
            }
            buffer.upload(ctx, &db.hidden, std.mem.sliceAsBytes(host));
        }

        // 4c-step-2: upload per-seq positions[]/slots[] ONCE (same for all layers)
        // to device u32 buffers for the fused batched attention kernels.
        // E28 degradation fix: reuse the persistent pos/slots scratch (allocated
        // in allocSlotState, sized to n_slots ≥ B) instead of a cudaMalloc/free
        // pair per step. The fused batched kernels read only the first B entries.
        std.debug.assert(B <= self.n_slots);
        const pos_buf = &self.pos_scratch.?;
        const slot_buf = &self.slots_scratch.?;
        buffer.upload(ctx, pos_buf, std.mem.sliceAsBytes(positions));
        buffer.upload(ctx, slot_buf, std.mem.sliceAsBytes(slots));

        // Effort 28 CUDA-graph replay (opt-in): the batched-decode step is sync-free
        // after the launch-collapse, so capture the whole layer chain + tail into a
        // per-B cached exec and replay it as ONE graph launch. The embed + pos/slot
        // uploads above already ran (sync) into device scratch, so the captured
        // kernels read the current step's data. Requires `decode_collapse` (no
        // commitAndWait inside a captured region). For MoE, additionally requires the
        // capturable batched routed+shared path (`moe_shared_batched` + `moe_collapse`,
        // both ride `decode_mrow`) and `moe_graph_capturable` (no host id readback on
        // ANY MoE layer) — else the routed loop host-gathers ids mid-capture.
        const moe_graph_ok = d.n_experts == 0 or
            (self.moe_graph_capturable and self.moe_shared_batched and self.moe_collapse);
        const use_graph = shim.cuda_graph_supported() != 0 and moe_graph_ok and self.decode_collapse and (self.batch_graph_force orelse self.batch_graph_on);
        if (use_graph) {
            return try self.decodeBatchGraph(B, db, pos_buf, slot_buf, positions, slots, &out_norm.gpu_buffer, &lm_head.gpu_buffer, lm_head.info.type_, out);
        }

        // Layer-major: each block reads/writes db.hidden over ALL B rows. The big
        // projection/FFN GEMMs read each weight ONCE for all B rows (the
        // amortization win — 4c-step-1). Both the attention inner (4c-step-2a) AND
        // the SSM inner (conv1d/delta-net/gated-norm, 4c-step-2b) are now FUSED into
        // batched grid.y/z=B kernels — each block is ONE command buffer / one sync.
        var L: u32 = 0;
        while (L < d.n_layers) : (L += 1) {
            if (self.layer_is_attn[L]) {
                try self.attentionLayerBatchedDecode(L, B, db, pos_buf, slot_buf, positions, slots);
            } else {
                try self.ssmLayerBatchedDecode(L, B, db, pos_buf, slot_buf);
            }
            if (d.n_experts > 0) try self.moeFfnBlockBatchedDecode(L, B, db) else try self.ffnBlockBatchedDecode(L, B, db);
        }

        // TAIL: rms_norm → LM head → argmax for all B rows. Suspect-#2 port: chain
        // every row into ONE command buffer + ONE commitAndWait + ONE B-wide
        // download (was B serial commitAndWait+download per decoded token). On one
        // stream the dispatches execute strictly in order, so reusing the single
        // norm_buf/logits_buf scratch across rows is hazard-free (row b+1's rms_norm
        // can't run until row b's LM head consumed norm_buf) → identical math to the
        // per-row form. Only the argmax OUTPUT is per-row → each writes its own slot
        // of argmax_scratch (aliased bi·4), downloaded once into out[0..B].
        const argmax_out = &self.argmax_scratch.?;
        var cmd = try command.beginCommand(ctx);
        bi = 0;
        while (bi < B) : (bi += 1) {
            var hrow = try buffer.aliasBuffer(&db.hidden, bi * d.n_embd * f4, d.n_embd * f4);
            defer buffer.freeBuffer(&hrow);
            var am_slot = try buffer.aliasBuffer(argmax_out, bi * @sizeOf(u32), @sizeOf(u32));
            defer buffer.freeBuffer(&am_slot);
            const rms = RmsPush{ .N = d.n_embd, .eps = d.rms_eps };
            cmd.dispatch(&self.pipes.rms_norm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &.{ &hrow, &out_norm.gpu_buffer, &self.norm_buf }, &rms, @sizeOf(RmsPush), 0);
            self.lmHeadDispatch(&cmd, &lm_head.gpu_buffer, lm_head.info.type_, false);
            self.argmaxDispatch(&cmd, &am_slot);
        }
        cmd.commitAndWait();
        // The tail commitAndWait drained the shared stream (incl. any async layer
        // commands stashed by the dense launch-collapse) → their completion is
        // guaranteed; free the stashed handles. No-op when n_pending==0 (e.g. the
        // MoE path drains the ring each layer via its `waitPending`).
        self.drainPending();
        buffer.download(ctx, argmax_out, std.mem.sliceAsBytes(out));
        try self.checkExecution();
    }

    /// Single-request serving step: production serial scratch and fused kernels,
    /// scheduler-owned slot state. Alias wrappers may be released after dispatch
    /// because HIP/CUDA copies raw kernel arguments at launch; the parent slot
    /// allocations remain alive for the server lifetime. The tail is the sole
    /// stream synchronization, matching `decodeStep`.
    fn decodeSlotStep(self: *ForwardCuda, token: u32, pos: u32, slot: u32) !u32 {
        const d = self.d;
        const ctx = self.ctx;
        std.debug.assert(slot < self.n_slots and pos < self.slot_ctx);

        if (self.embed_gpu) {
            self.host_tok_in[0] = token;
            buffer.upload(ctx, &self.tok_in_buf, std.mem.sliceAsBytes(self.host_tok_in));
            try self.recordEmbed();
        } else {
            self.model.dequantEmbeddingRow(token, self.host_embed);
            buffer.upload(ctx, &self.hidden, std.mem.sliceAsBytes(self.host_embed));
        }

        var L: u32 = 0;
        while (L < d.n_layers) : (L += 1) {
            if (self.layer_is_attn[L]) {
                try self.attentionLayerSlot(L, pos, slot);
            } else {
                try self.ssmLayerSlot(L, pos, slot);
            }
            if (d.n_experts > 0) try self.moeFfnBlock(L) else try self.ffnBlock(L);
        }

        const out_norm = self.model.get("output_norm.weight") orelse return error.MissingTensor;
        const lm_head = self.model.get("output.weight") orelse return error.MissingTensor;
        var cmd = try command.beginCommand(ctx);
        self.tailDispatch(&cmd, &out_norm.gpu_buffer, &lm_head.gpu_buffer, lm_head.info.type_);
        cmd.commitAndWait();
        self.drainPending();

        var tok: u32 = 0;
        buffer.download(ctx, &self.argmax_buf, std.mem.asBytes(&tok));
        try self.checkExecution();
        return tok;
    }

    /// Effort 28: dense batched-decode step via CUDA-graph replay (one cached exec
    /// per B). The embed + per-seq pos/slot/token uploads already ran (sync) into
    /// device scratch in `decodeBatch`, so `db.hidden`/`pos_buf`/`slot_buf` hold this
    /// step's data; capture the layer chain + tail (all on ONE stream via the
    /// `submit` no-sync path under `capturing`) and launch as a single graph. Across
    /// steps the topology AND push-constants are invariant (every per-seq scalar is
    /// read from a device buffer, not a push constant) → `cuGraphExecUpdate` is a
    /// cheap in-place no-op. Bit-identical to the non-graph batched chain (same
    /// kernels, same order, same single stream) → token-identical to N serial runs.
    /// Dense OR MoE (MoE gated by the caller on `moe_graph_capturable` — every layer
    /// reads expert ids GPU-side, no host readback — plus `moe_shared_batched` +
    /// `moe_collapse` so the routed+shared path is the no-sync batched form).
    fn decodeBatchGraph(self: *ForwardCuda, B: u32, db: *DecodeBatch, pos_buf: *const CudaBuffer, slot_buf: *const CudaBuffer, positions: []const u32, slots: []const u32, out_norm: *const CudaBuffer, lm_head: *const CudaBuffer, lm_type: gguf.GGMLType, out: []u32) !void {
        const d = self.d;
        const ctx = self.ctx;
        const f4 = @sizeOf(f32);
        if (self.batch_graph[B] == null) self.batch_graph[B] = shim.cuda_graph_create();
        const g = self.batch_graph[B].?;

        // A Qwen4 slot pass switches slots between recorded dispatches, which
        // only launches made at record time allow; it must never be captured.
        std.debug.assert(self.q4_rows.len == 0);
        self.capturing = true;
        defer self.capturing = false;
        if (shim.cuda_graph_begin(ctx) == 0) return error.GpuExecutionFailed;
        // Layer chain — each batched block rides the async `submit` ring, which under
        // `capturing` records onto the captured stream with no event/sync. The
        // attention smem is sized at the constant slot_ctx (not at the longest
        // row) so the captured kernel-node shape is invariant across steps.
        var L: u32 = 0;
        while (L < d.n_layers) : (L += 1) {
            if (self.layer_is_attn[L]) {
                try self.attentionLayerBatchedDecode(L, B, db, pos_buf, slot_buf, positions, slots);
            } else {
                try self.ssmLayerBatchedDecode(L, B, db, pos_buf, slot_buf);
            }
            // MoE: the capturable batched routed+shared path (gated above on
            // moe_graph_capturable + moe_shared_batched + moe_collapse → no host
            // readback, submit/waitPending are no-ops under `capturing`).
            if (d.n_experts > 0) try self.moeFfnBlockBatchedDecode(L, B, db) else try self.ffnBlockBatchedDecode(L, B, db);
        }
        // TAIL: rms_norm → LM head → argmax for all B rows, recorded into ONE command
        // buffer (no commitAndWait — captured). On one stream the dispatches execute
        // in order so reusing norm_buf/logits_buf across rows is hazard-free; only the
        // argmax OUTPUT is per-row (each writes its own argmax_scratch slot).
        const argmax_out = &self.argmax_scratch.?;
        var cmd = try command.beginCommand(ctx);
        var bi: u32 = 0;
        while (bi < B) : (bi += 1) {
            var hrow = try buffer.aliasBuffer(&db.hidden, bi * d.n_embd * f4, d.n_embd * f4);
            defer buffer.freeBuffer(&hrow);
            var am_slot = try buffer.aliasBuffer(argmax_out, bi * @sizeOf(u32), @sizeOf(u32));
            defer buffer.freeBuffer(&am_slot);
            const rms = RmsPush{ .N = d.n_embd, .eps = d.rms_eps };
            cmd.dispatch(&self.pipes.rms_norm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &.{ &hrow, out_norm, &self.norm_buf }, &rms, @sizeOf(RmsPush), 0);
            self.lmHeadDispatch(&cmd, lm_head, lm_type, false);
            self.argmaxDispatch(&cmd, &am_slot);
        }
        cmd.releaseCompleted(); // captured onto the stream; no event record / no sync
        self.capturing = false;

        // End capture, instantiate-or-update the cached exec, launch + ONE sync
        // (drains the whole captured layer chain + tail).
        if (shim.cuda_graph_end_launch(ctx, g) == 0) return error.GpuExecutionFailed;
        // The argmax slots are now resident on the device; one B-wide D2H.
        buffer.download(ctx, argmax_out, std.mem.sliceAsBytes(out));
        try self.checkExecution();
    }

    /// (Re)allocate the [B, dim] batched-decode scratch, growing if B exceeds cap.
    fn ensureDecodeBatch(self: *ForwardCuda, B: u32) !*DecodeBatch {
        if (self.decode_batch) |*db| {
            if (db.b_cap >= B) return db;
            db.free();
            self.decode_batch = null;
        }
        self.decode_batch = DecodeBatch.alloc(self.ctx, self.d, B) catch |err| retry: {
            if (err != error.CudaBufferAllocFailed or !self.evictWeightCache()) return err;
            break :retry try DecodeBatch.alloc(self.ctx, self.d, B);
        };
        return &self.decode_batch.?;
    }

    /// Batched GEMM y[B,M] = x[B,K] · Wᵀ for B rows, reading W ONCE (token-major
    /// buffers; acc_mode 1 accumulates into y for the residual). The dense
    /// projection / FFN weights are all q4k/q5k/q6k/q8_0 (tiled gemm) or f32.
    fn gemmDispatch(self: *ForwardCuda, cmd: *command.CudaCommand, w: *const LoadedTensor, x: *const CudaBuffer, y: *const CudaBuffer, M: u32, K: u32, B: u32, acc_mode: u32) void {
        // Effort 28: B==1 decode → tuned matvec (decodeStep's path). At B==1 the
        // single-row x/y are contiguous (a_offset 0) and dmmvDispatch honors the
        // residual acc_mode (O-proj / FFN-down / SSM-out use acc_mode 1), so this
        // is a drop-in for the batched-GEMM tile across every decode weight type
        // (q4k/q5k/q6k/q8_0/f32). Only set on a B==1 decodeBatch step.
        if (B == 1 and self.decode_b1) {
            self.dmmvDispatch(cmd, w, x, y, M, K, acc_mode, 0);
            return;
        }
        // Effort 28: small-B Q4_K token-batch matvec. x/y are token-major [B,*]
        // (a_offset/x_offset/y_offset 0), and the kernel honors acc_mode for the
        // residual GEMMs (O-proj / FFN-down / SSM-out). Reads each weight row once,
        // amortizing the dequant over the B tokens → bandwidth-bound, no tile waste.
        if (self.decode_mrow and B >= 2 and B <= 27) {
            // Q4_K covers most proj/gate/up; Q6_K/Q5_K/Q8_0 cover the residual
            // O-proj/FFN-down/SSM-out on mixed-quant layers. Each btok is
            // bit-identical-per-row to its *_fast matvec → token-identical decode.
            const btok: ?*CudaPipeline = switch (w.info.type_) {
                .q4_k => &self.pipes.dmmv_q4k_btok[B - 2],
                .q6_k => &self.pipes.dmmv_q6k_btok[B - 2],
                .q5_k => &self.pipes.dmmv_q5k_btok[B - 2],
                .q8_0 => &self.pipes.dmmv_q8_0_btok[B - 2],
                else => null,
            };
            if (btok) |pipe| {
                const push = DmmvPush{ .M = M, .K = K, .acc_mode = acc_mode };
                cmd.dispatch(pipe, .{ M, 1, 1 }, .{ 64, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &push, @sizeOf(DmmvPush), 0);
                return;
            }
        }
        // Effort 29 T3: the B>27 serving regime. btok stops at B=27 (float sum[B]
        // register ceiling); past it the default f32 tile GEMM (below) pads B to 64
        // and runs ALU math. Route the same dense quants the prefill cuBLAS path
        // handles (Q4_K/Q6_K/Q8_0) through cuBLAS fp16 TC instead: dequant W→fp16
        // (db.w_f16, reused per GEMM, stream-ordered) + x→fp16 (db.act_f16) + one
        // cublasGemmEx. acc_mode==1 (O-proj/down/ssm-out) folds into the residual y
        // via beta=1; acc_mode==0 overwrites (beta=0). Token-correctness-tolerance
        // gate (fp16 TC reduction order differs from the f32 tile GEMM). q5_k/f32
        // have no dequant→fp16 kernel → fall through to the tile GEMM.
        if (self.serve_cublas) {
            const ci = dmmvIdx(w.info.type_);
            if (ci == 0 or ci == 2 or ci == 3) serve: {
                const db = &self.decode_batch.?;
                // Effort 29 T3 option-b: pick the fp16 weight SOURCE. With the
                // resident cache on, a HIT reuses the once-dequant'd buffer (skip
                // the dequant launch entirely); a MISS dequants ONCE into a freshly
                // allocated resident buffer (budget/VRAM permitting) and reuses it
                // forever after. Cache off / cap-exhausted / alloc-fail → the
                // per-step scratch `db.w_f16` (original cycle-7 round-trip path).
                var dq_target: *const CudaBuffer = &db.w_f16;
                var whandle = db.w_f16.handle;
                var need_dequant = true;
                if (self.serve_wcache_on and self.serve_wcache != null) {
                    const cache = &self.serve_wcache.?;
                    const key = @intFromPtr(w.gpu_buffer.handle);
                    if (cache.getPtr(key)) |cached| {
                        whandle = cached.handle;
                        need_dequant = false;
                    } else {
                        const wbytes = @as(usize, M) * @as(usize, K) * @sizeOf(u16);
                        if (self.serve_wcache_bytes + wbytes <= self.serve_wcache_cap) {
                            if (self.weightCacheBuffer(wbytes)) |newbuf| {
                                cache.put(key, newbuf) catch {
                                    buffer.freeBuffer(@constCast(&newbuf));
                                };
                                if (cache.getPtr(key)) |cp| {
                                    self.serve_wcache_bytes += wbytes;
                                    dq_target = cp; // dequant ONCE into the resident buffer
                                    whandle = cp.handle;
                                }
                            }
                        }
                    }
                }
                if (need_dequant) {
                    // The per-step scratch holds one layer weight; a larger one
                    // without a resident copy takes the tile GEMM below.
                    if (dq_target == &db.w_f16 and @as(usize, M) * K * @sizeOf(u16) > db.w_f16.size) break :serve;
                    if (ci == 0) {
                        const dq = DequantQ4KPush{ .M = M, .K = K };
                        cmd.dispatch(&self.pipes.dequant_q4k_to_f16, .{ ceilDiv(M * K, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, dq_target }, &dq, @sizeOf(DequantQ4KPush), 0);
                    } else if (ci == 2) {
                        const dq = DequantQ6KPush{ .M = M, .K = K };
                        cmd.dispatch(&self.pipes.dequant_q6k_to_f16, .{ ceilDiv(M * K, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, dq_target }, &dq, @sizeOf(DequantQ6KPush), 0);
                    } else {
                        self.q8ToF16(cmd, &w.gpu_buffer, dq_target, M, K);
                    }
                }
                const cvt = F32ToF16Push{ .N = B * K };
                cmd.dispatch(&self.pipes.f32_to_f16, .{ ceilDiv(B * K, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ x, &db.act_f16 }, &cvt, @sizeOf(F32ToF16Push), 0);
                const beta: f32 = if (acc_mode == 1) 1.0 else 0.0;
                shim.cuda_cublas_hgemm(self.ctx, @intCast(M), @intCast(B), @intCast(K), whandle, db.act_f16.handle, y.handle, beta);
                return;
            }
        }
        const idx = dmmvIdx(w.info.type_);
        const push = GemmPush{ .M = M, .K = K, .T = B, .acc_mode = acc_mode };
        if (w.info.type_ == .f32) {
            cmd.dispatch(&self.pipes.gemm_f32, .{ ceilDiv(M, 64), ceilDiv(B, 64), 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &push, @sizeOf(GemmPush), 0);
        } else {
            cmd.dispatch(&self.pipes.gemm[idx], .{ ceilDiv(M, 64), ceilDiv(B, 64), 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &push, @sizeOf(GemmPush), 0);
        }
    }

    /// 4c-step-2 attention block: pre-norm + Q(+gate)/K/V + O projections run as
    /// GEMMs over ALL B rows (each weight read once), AND the per-seq attention
    /// inner is now FUSED into two batched grid.y=B launches — collapsing the
    /// per-row deinterleave / q-k norm / RoPE / KV-write / softmax loop (mirrors
    /// gemma's 1c). One command buffer, ONE commitAndWait (was B per-row syncs):
    ///   1. batched pre-norm + Q(+gate)/K/V projections (GEMMs over B rows)
    ///   2. qwen_norm_rope_qkv_seq — fused deinterleave + per-head q/k norm + RoPE
    ///      + slot KV write + gate extract over (n_head+2*n_kv_head, B) at per-seq
    ///      positions[]/slots[] (device buffers)
    ///   3. slotRowsSplitAttention, or without it naive_attention_batched_seq —
    ///      per-(head,b) softmax(QK^T)V + sink over each row's slot KV history,
    ///      seq_len=positions[b]+1
    ///   4. sigmoid_mul — sigmoid-z gate over all B rows (token-major [B,q_dim])
    ///   5. batched O projection, accumulate into db.hidden (residual)
    /// Per-(head,b) arithmetic is copied from the per-row kernels → token-identical
    /// to N serial runs (ARGMAX-identical given the GEMM reduction order).
    fn attentionLayerBatchedDecode(self: *ForwardCuda, L: u32, B: u32, db: *DecodeBatch, pos_buf: *const CudaBuffer, slot_buf: *const CudaBuffer, positions: []const u32, slots: []const u32) !void {
        const d = self.d;
        const ctx = self.ctx;
        const wq = self.layer(L, "attn_q.weight");
        const wk = self.layer(L, "attn_k.weight");
        const wv = self.layer(L, "attn_v.weight");
        const wqn = self.layer(L, "attn_q_norm.weight");
        const wkn = self.layer(L, "attn_k_norm.weight");
        const wo = self.layer(L, "attn_output.weight");
        const wan = self.layer(L, "attn_norm.weight");

        var cmd = try command.beginCommand(ctx);

        // 1. Batched pre-attn norm + Q(+gate)/K/V projections over B rows.
        const rms = RmsPush{ .N = d.n_embd, .eps = d.rms_eps };
        cmd.dispatch(&self.pipes.rms_norm, .{ B, 1, 1 }, .{ 256, 1, 1 }, &.{ &db.hidden, &wan.gpu_buffer, &db.norm }, &rms, @sizeOf(RmsPush), 0);
        self.gemmDispatch(&cmd, wq, &db.norm, &db.qfull, 2 * d.q_dim, d.n_embd, B, 0);
        self.gemmDispatch(&cmd, wk, &db.norm, &db.k, d.kv_dim, d.n_embd, B, 0);
        self.gemmDispatch(&cmd, wv, &db.norm, &db.v, d.kv_dim, d.n_embd, B, 0);

        // 2. Fused per-seq deinterleave + q/k norm + RoPE + slot KV write + gate
        //    extract over (n_head + 2*n_kv_head, B). Writes db.q, db.gate, slot K/V.
        const qkv = QwenQkvSeqPush{ .head_dim = d.head_dim, .eps = d.rms_eps, .rope_dim = d.rope_dim, .n_head = d.n_head, .n_kv_head = d.n_kv_head, .slot_ctx = self.slot_ctx };
        const nr_sh: u32 = d.head_dim * 4;
        cmd.dispatch(&self.pipes.qwen_norm_rope_qkv_seq, .{ d.n_head + 2 * d.n_kv_head, B, 1 }, .{ 256, 1, 1 }, &.{ &db.qfull, &db.k, &db.v, &wqn.gpu_buffer, &wkn.gpu_buffer, &self.inv_freq, &db.q, &db.gate, &self.kv_k_slots.?[L], &self.kv_v_slots.?[L], pos_buf, slot_buf }, &qkv, @sizeOf(QwenQkvSeqPush), nr_sh);

        // 3. Batched per-seq attention over each row's slot KV history.
        const attn = AttnSlotPush{ .head_dim = d.head_dim, .n_heads = d.n_head, .n_kv_heads = d.n_kv_head, .slot_ctx = self.slot_ctx, .attn_scale_bits = 0, .sink_offset = L * d.n_head };
        // The kernel's dynamic shared mem holds up to `seq_len`=positions[b]+1 f32
        // scores per row. Under graph capture, request a bounded maximum
        // so the captured kernel-node smem size is invariant as positions grow →
        // the cached exec updates in place instead of re-instantiating each step.
        // The kernel still uses only seq_len entries (mirrors the serial path).
        const max_seq_len = std.mem.max(u32, positions) + 1;
        if (self.slotRowsSplitAttention(&cmd, L, db, positions, slots)) {
            // Each row attends as its slot would alone (attentionLayerSlot).
        } else if (max_seq_len > 8192) {
            cmd.dispatch(&self.pipes.attention_batched_seq_tiled, .{ d.n_head, B, ceilDiv(d.head_dim, 256) }, .{ 256, 1, 1 }, &.{ &db.q, &self.kv_k_slots.?[L], &self.kv_v_slots.?[L], &self.sinks, &db.attn_out, pos_buf, slot_buf }, &attn, @sizeOf(AttnSlotPush), 0);
        } else {
            const attn_smem: u32 = (if (self.capturing) @min(self.slot_ctx, 8192) else max_seq_len) * 4;
            cmd.dispatch(&self.pipes.naive_attention_batched_seq, .{ d.n_head, B, 1 }, .{ 256, 1, 1 }, &.{ &db.q, &self.kv_k_slots.?[L], &self.kv_v_slots.?[L], &self.sinks, &db.attn_out, pos_buf, slot_buf }, &attn, @sizeOf(AttnSlotPush), attn_smem);
        }

        // 4. Per-seq sigmoid-z gate over all B rows (token-major [B,q_dim] contiguous).
        const sm = SigmoidMulPush{ .N = B * d.q_dim };
        cmd.dispatch(&self.pipes.sigmoid_mul, .{ ceilDiv(B * d.q_dim, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &db.attn_out, &db.gate, &db.attn_out }, &sm, @sizeOf(SigmoidMulPush), 0);

        // 5. Batched O projection, accumulate into db.hidden (residual).
        self.gemmDispatch(&cmd, wo, &db.attn_out, &db.hidden, d.n_embd, d.q_dim, B, 1);
        if (self.decode_collapse) self.submit(cmd) else cmd.commitAndWait();
    }

    /// 4c-step-2b SSM block: pre-norm + qkv/z/alpha/beta + out projections run as
    /// GEMMs over ALL B rows (each weight read once), AND the conv1d / delta-net
    /// scan / gated-norm inner is now FUSED into three batched grid.y/z=B kernels
    /// (the genuinely-new hybrid-SSM batched work; gemma had no SSM). Collapses the
    /// per-row decode loop from B per-row `commitAndWait` syncs to ONE command
    /// buffer / ONE commitAndWait (mirrors 4c-step-2a's attention fusion):
    ///   1. batched pre-norm + qkv/z/alpha/beta projections (GEMMs over B rows)
    ///   2. ssm_conv1d_seq — per-(channel,b) depthwise causal conv + SiLU over each
    ///      row's slot conv ring at per-row state_offset = positions[b] % (d_conv-1)
    ///   3. ssm_delta_net_seq — per-(head,row,b) gated delta-net scan over each
    ///      row's slot recurrent state (one decode token per row)
    ///   4. ssm_gated_norm_seq — per-(head,b) gated RMS-norm over token-major rows
    ///   5. batched out projection, accumulate into db.hidden (residual)
    /// Per-element arithmetic is copied verbatim from the per-row kernels (slot/row
    /// bases derived from positions[]/slots[]) → token-identical to N serial runs.
    fn ssmLayerBatchedDecode(self: *ForwardCuda, L: u32, B: u32, db: *DecodeBatch, pos_buf: *const CudaBuffer, slot_buf: *const CudaBuffer) !void {
        const d = self.d;
        const ctx = self.ctx;
        const wan = self.layer(L, "attn_norm.weight");
        const wqkv = self.layer(L, "attn_qkv.weight");
        const wz = self.layer(L, "attn_gate.weight");
        const walpha = self.layer(L, "ssm_alpha.weight");
        const wbeta = self.layer(L, "ssm_beta.weight");
        const wconv = self.layer(L, "ssm_conv1d.weight");
        const wdt = self.layer(L, "ssm_dt.bias");
        const wa = self.layer(L, "ssm_a");
        const wnorm = self.layer(L, "ssm_norm.weight");
        const wout = self.layer(L, "ssm_out.weight");

        var cmd = try command.beginCommand(ctx);

        // 1. Batched pre-norm + qkv / z / alpha / beta projections over B rows.
        const rms = RmsPush{ .N = d.n_embd, .eps = d.rms_eps };
        cmd.dispatch(&self.pipes.rms_norm, .{ B, 1, 1 }, .{ 256, 1, 1 }, &.{ &db.hidden, &wan.gpu_buffer, &db.norm }, &rms, @sizeOf(RmsPush), 0);
        self.gemmDispatch(&cmd, wqkv, &db.norm, &db.attn_out, d.conv_channels, d.n_embd, B, 0);
        self.gemmDispatch(&cmd, wz, &db.norm, &db.gate, d.d_inner, d.n_embd, B, 0);
        self.gemmDispatch(&cmd, walpha, &db.norm, &db.alpha, d.dt_rank, d.n_embd, B, 0);
        self.gemmDispatch(&cmd, wbeta, &db.norm, &db.beta, d.dt_rank, d.n_embd, B, 0);

        // 2. Batched conv1d over (ceilDiv(conv_channels,64), B): each row reads/writes
        //    its slot conv ring at per-row state_offset = positions[b] % (d_conv-1).
        const conv = ConvSeqPush{ .conv_channels = d.conv_channels, .d_conv = d.d_conv, .kernel_is_f16 = boolU32(wconv.info.type_ == .f16), .conv_state_len = d.conv_state_len };
        cmd.dispatch(&self.pipes.ssm_conv1d_seq, .{ ceilDiv(d.conv_channels, 64), B, 1 }, .{ 64, 1, 1 }, &.{ &db.attn_out, &wconv.gpu_buffer, &self.ssm_conv_slots.?[L], &db.swiglu, pos_buf, slot_buf }, &conv, @sizeOf(ConvSeqPush), 0);

        // 3. Batched delta-net scan over (dt_rank, head_v_dim, B): each row reads/writes
        //    its slot recurrent state (one decode token per row).
        const dn = DeltaNetSeqPush{
            .d_inner = d.d_inner,
            .dt_rank = d.dt_rank,
            .head_v_dim = d.head_v_dim,
            .d_state = d.d_state,
            .n_group = d.n_group,
            .ssm_a_is_f16 = boolU32(wa.info.type_ == .f16),
            .dt_bias_is_f16 = boolU32(wdt.info.type_ == .f16),
            .has_dt_bias = 1,
            .has_ssm_a = 1,
            .conv_stride_tok = d.conv_channels,
            .ab_stride_tok = d.dt_rank,
            .y_stride_tok = d.d_inner,
            .ssm_state_len = d.ssm_state_len,
        };
        cmd.dispatch(&self.pipes.ssm_delta_net_seq, .{ d.dt_rank, d.head_v_dim, B }, .{ d.head_v_dim, 1, 1 }, &.{ &db.swiglu, &wdt.gpu_buffer, &db.alpha, &db.beta, &wa.gpu_buffer, &self.ssm_state_slots.?[L], &db.ssm_delta, slot_buf }, &dn, @sizeOf(DeltaNetSeqPush), 0);

        // 4. Batched gated norm over (dt_rank, B): position/slot-independent.
        const gn_flags = self.gatedNormFlags(wnorm);
        const gn = GatedNormSeqPush{ .d_inner = d.d_inner, .dt_rank = d.dt_rank, .head_v_dim = d.head_v_dim, .d_state = d.d_state, .flags = gn_flags };
        cmd.dispatch(&self.pipes.ssm_gated_norm_seq, .{ d.dt_rank, B, 1 }, .{ d.head_v_dim, 1, 1 }, &.{ &db.ssm_delta, &db.gate, &wnorm.gpu_buffer, &db.ssm_y }, &gn, @sizeOf(GatedNormSeqPush), 0);

        // 5. Batched out projection, accumulate into db.hidden (residual).
        self.gemmDispatch(&cmd, wout, &db.ssm_y, &db.hidden, d.n_embd, d.d_inner, B, 1);
        if (self.decode_collapse) self.submit(cmd) else cmd.commitAndWait();
    }

    /// 4c dense FFN block: fully batched over B rows (pre-norm + gate/up GEMMs +
    /// SwiGLU + down GEMM accumulate). Position/slot-independent. Mirrors `ffnBlock`.
    fn ffnBlockBatchedDecode(self: *ForwardCuda, L: u32, B: u32, db: *DecodeBatch) !void {
        const d = self.d;
        const ctx = self.ctx;
        const wfn = self.layer(L, "post_attention_norm.weight");
        const wgate = self.layer(L, "ffn_gate.weight");
        const wup = self.layer(L, "ffn_up.weight");
        const wdown = self.layer(L, "ffn_down.weight");

        var cmd = try command.beginCommand(ctx);
        const rms = RmsPush{ .N = d.n_embd, .eps = d.rms_eps };
        cmd.dispatch(&self.pipes.rms_norm, .{ B, 1, 1 }, .{ 256, 1, 1 }, &.{ &db.hidden, &wfn.gpu_buffer, &db.ffn_norm }, &rms, @sizeOf(RmsPush), 0);
        self.gemmDispatch(&cmd, wgate, &db.ffn_norm, &db.gate, d.n_ff, d.n_embd, B, 0);
        self.gemmDispatch(&cmd, wup, &db.ffn_norm, &db.up, d.n_ff, d.n_embd, B, 0);
        const sg = SwigluPush{ .N = B * d.n_ff };
        cmd.dispatch(&self.pipes.swiglu, .{ ceilDiv(B * d.n_ff, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &db.gate, &db.up, &db.swiglu }, &sg, @sizeOf(SwigluPush), 0);
        self.gemmDispatch(&cmd, wdown, &db.swiglu, &db.hidden, d.n_embd, d.n_ff, B, 1);
        if (self.decode_collapse) self.submit(cmd) else cmd.commitAndWait();
    }

    /// 4d: batched-decode MoE FFN block (qwen36-35b-a3b). The MoE FFN is STATELESS
    /// (no KV, no SSM recurrent state — it reads `hidden`, routes to experts, and
    /// accumulates the routed + shared-expert output back into `hidden`), so unlike
    /// the attention/SSM blocks it needs NO per-slot state and NO per-seq position.
    /// Each of the B rows is therefore an independent single-token MoE FFN: loop the
    /// rows, aliasing row b's slice of `db.hidden`, and run the production block math
    /// VERBATIM on it via `moeFfnRowDecode` (so batched == N-serial token-identical
    /// by construction). The per-row scratch (`ffn_norm_buf`/`gate_buf`/… and the
    /// host expert-id readback) is shared across rows, so each row runs to
    /// completion (`waitPending`) before the next reuses it. Fusing the per-row MoE
    /// over B rows (router GEMM [B,n_experts] + `build_expert_order` over B·n_used)
    /// is a later throughput sub-step; this first establishes correctness (mirrors
    /// 4b → 4c for attention/SSM). Production `moeFfnBlock`/`decodeStep` UNTOUCHED.
    ///
    /// Effort 28 MoE perf: the SHARED expert (gate/up/down) is a DENSE FFN — the same
    /// weights for every row — so the per-row loop reads them B× redundantly. When
    /// `moe_shared_batched` (default-on), split each row into router+routed-experts
    /// only (`moeFfnRowDecode` → routed accumulate into its `db.hidden` row), then run
    /// the shared expert ONCE batched over all B rows (`moeSharedExpertBatched`,
    /// reading each shared weight once). The shared input is the batched pre-norm
    /// `db.ffn_norm` (computed up front before the routed accumulation overwrites
    /// `db.hidden`), and the per-row routed path reads its own `db.ffn_norm` slice
    /// (so the per-row rms_norm is also collapsed to one launch over B rows). Math is
    /// byte-identical per row to the per-row shared expert (ARGMAX-identical given the
    /// GEMM reduction order) → batched == N-serial token-identical. When off (the A/B
    /// arm), fall back to the original full per-row `moeFfnRowDecode`.
    fn moeFfnBlockBatchedDecode(self: *ForwardCuda, L: u32, B: u32, db: *DecodeBatch) !void {
        const d = self.d;
        const f4 = @sizeOf(f32);
        if (!self.moe_shared_batched) {
            // A/B fallback: the original per-row MoE FFN (router + routed + shared).
            var bi: u32 = 0;
            while (bi < B) : (bi += 1) {
                var hrow = try buffer.aliasBuffer(&db.hidden, bi * d.n_embd * f4, d.n_embd * f4);
                defer buffer.freeBuffer(&hrow);
                try self.moeFfnRowDecode(L, &hrow);
            }
            return;
        }
        // Batched pre-norm for ALL B rows — the shared-expert input AND each routed
        // row's router/expert input. One launch over grid B (was one rms_norm per
        // row inside `moeFfnRowDecode`). Same per-row 256-thread reduction →
        // bit-identical per row. Computed BEFORE the routed loop accumulates into
        // db.hidden, so the shared expert reads the correct pre-norm.
        const wfn = self.layer(L, "post_attention_norm.weight");
        {
            var cmd = try command.beginCommand(self.ctx);
            const rms = RmsPush{ .N = d.n_embd, .eps = d.rms_eps };
            cmd.dispatch(&self.pipes.rms_norm, .{ B, 1, 1 }, .{ 256, 1, 1 }, &.{ &db.hidden, &wfn.gpu_buffer, &db.ffn_norm }, &rms, @sizeOf(RmsPush), 0);
            self.submit(cmd); // async on the shared stream; consumed in-order below
        }
        // Per-row router + routed experts: reads row b's db.ffn_norm slice, routes,
        // accumulates the routed (weighted) expert output into row b's db.hidden.
        var bi: u32 = 0;
        while (bi < B) : (bi += 1) {
            var nrow = try buffer.aliasBuffer(&db.ffn_norm, bi * d.n_embd * f4, d.n_embd * f4);
            var hrow = try buffer.aliasBuffer(&db.hidden, bi * d.n_embd * f4, d.n_embd * f4);
            defer {
                buffer.freeBuffer(&nrow);
                buffer.freeBuffer(&hrow);
            }
            try self.moeFfnRoutedRowDecode(L, &nrow, &hrow);
        }
        // Shared expert ONCE over all B rows (each shared weight read once).
        try self.moeSharedExpertBatched(L, B, db);
    }

    /// Batched MoE shared expert over all B rows (the `db.ffn_norm` pre-norm): the
    /// shared gate/up/down are DENSE weights, so they run as ONE `gemmDispatch` each
    /// over the [B, n_embd] norm (reading each weight once) — the
    /// `ffnBlockBatchedDecode` pattern. `swiglu` over the contiguous [B, sf] gate/up,
    /// the per-row sigmoid(gate-logit)·down scale is element-wise so it stays a tiny
    /// per-row dispatch (the weight reads — the cost — are batched). The down output
    /// goes to `db.moe_down` (NOT accumulated by the GEMM) because it must be scaled
    /// by sigmoid(gate logit) before accumulating into db.hidden. Byte-identical math
    /// per row to the per-row shared expert (ARGMAX-identical given GEMM reduction).
    fn moeSharedExpertBatched(self: *ForwardCuda, L: u32, B: u32, db: *DecodeBatch) !void {
        const d = self.d;
        const f4 = @sizeOf(f32);
        const sf = d.shexp_ff;
        const wgs = self.layer(L, "ffn_gate_shexp.weight");
        const wus = self.layer(L, "ffn_up_shexp.weight");
        const wds = self.layer(L, "ffn_down_shexp.weight");
        const wgi = self.layer(L, "ffn_gate_inp_shexp.weight"); // [hidden, 1] F32
        var cmd = try command.beginCommand(self.ctx);
        self.gemmDispatch(&cmd, wgs, &db.ffn_norm, &db.gate, sf, d.n_embd, B, 0);
        self.gemmDispatch(&cmd, wus, &db.ffn_norm, &db.up, sf, d.n_embd, B, 0);
        const sg = SwigluPush{ .N = B * sf };
        cmd.dispatch(&self.pipes.swiglu, .{ ceilDiv(B * sf, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &db.gate, &db.up, &db.swiglu }, &sg, @sizeOf(SwigluPush), 0);
        self.gemmDispatch(&cmd, wgi, &db.ffn_norm, &db.moe_gate_scalar, 1, d.n_embd, B, 0);
        self.gemmDispatch(&cmd, wds, &db.swiglu, &db.moe_down, d.n_embd, sf, B, 0);
        const ss = SigmoidAccPush{ .N = d.n_embd };
        var bi: u32 = 0;
        while (bi < B) : (bi += 1) {
            var hrow = try buffer.aliasBuffer(&db.hidden, bi * d.n_embd * f4, d.n_embd * f4);
            var drow = try buffer.aliasBuffer(&db.moe_down, bi * d.n_embd * f4, d.n_embd * f4);
            var srow = try buffer.aliasBuffer(&db.moe_gate_scalar, bi * f4, f4);
            defer {
                buffer.freeBuffer(&hrow);
                buffer.freeBuffer(&drow);
                buffer.freeBuffer(&srow);
            }
            cmd.dispatch(&self.pipes.sigmoid_scale_acc, .{ ceilDiv(d.n_embd, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &hrow, &drow, &srow }, &ss, @sizeOf(SigmoidAccPush), 0);
        }
        self.submit(cmd);
        self.waitPending();
    }

    /// Router + routed-experts only (NO shared expert), reading the caller's
    /// precomputed `norm_row` (a `db.ffn_norm` slice) instead of recomputing the
    /// per-row rms_norm, and accumulating the routed (weighted) expert output into
    /// `hidden_row`. The shared expert is run batched afterward by
    /// `moeSharedExpertBatched`. Body is the router+routed half of `moeFfnRowDecode`
    /// VERBATIM (same self.* per-row scratch, same `waitPending` so it is safe to
    /// reuse for the next row); split out so the dense shared expert can amortize
    /// across B rows. Used only by `moeFfnBlockBatchedDecode` (decode-batch path).
    fn moeFfnRoutedRowDecode(self: *ForwardCuda, L: u32, norm_row: *const CudaBuffer, hidden_row: *const CudaBuffer) !void {
        const d = self.d;
        const ctx = self.ctx;
        const n_used = d.n_experts_used;
        const ef = d.n_ff; // expert_ff = intermediate_dim
        const wrouter = self.layer(L, "ffn_gate_inp.weight"); // [hidden, n_experts] F32
        const wge = self.layer(L, "ffn_gate_exps.weight"); // stacked [hidden, ef, n_experts]
        const wue = self.layer(L, "ffn_up_exps.weight");
        const wde = self.layer(L, "ffn_down_exps.weight"); // stacked [ef, hidden, n_experts]

        const gate_slice = expertSliceBytes(wge.info.type_, ef, d.n_embd);
        const up_slice = expertSliceBytes(wue.info.type_, ef, d.n_embd);
        const down_slice = expertSliceBytes(wde.info.type_, d.n_embd, ef);
        // GPU-side async experts (no host id readback) when ALL of gate/up/down have
        // a `dmmv_*_experts` kernel. Adding q6_k (this cycle) brings the 5 mixed-quant
        // Q6_K-expert layers onto this path so they ride the launch-collapse too.
        const batched_experts = expertsSupported(wge.info.type_) and expertsSupported(wue.info.type_) and expertsSupported(wde.info.type_);

        // --- Router: logits → top-k softmax (rms_norm precomputed → norm_row). ----
        {
            var cmd = try command.beginCommand(ctx);
            self.dmmvDispatch(&cmd, wrouter, norm_row, &self.router_logits_buf, d.n_experts, d.n_embd, 0, 0);
            const tk = TopkPush{ .n_experts = d.n_experts, .k = n_used };
            self.topkDispatch(&cmd, &tk);
            if (batched_experts) {
                self.submit(cmd); // async: experts read the ids GPU-side, no readback
            } else {
                cmd.commitAndWait(); // sync: the fallback host-gathers the ids next
                self.drainPending();
            }
        }

        if (!batched_experts) {
            buffer.download(ctx, &self.router_out_buf, std.mem.sliceAsBytes(self.host_router_ids[0..n_used]));
        }

        // --- Routed experts → SwiGLU → down, slot-major into down_buf, then combine.
        {
            var cmd = try command.beginCommand(ctx);
            if (batched_experts) {
                const nrows_gu = n_used * ef;
                self.expertsDispatch(&cmd, wge, norm_row, &self.gate_buf, &self.router_out_buf, ef, d.n_embd, gate_slice, 0, n_used);
                self.expertsDispatch(&cmd, wue, norm_row, &self.up_buf, &self.router_out_buf, ef, d.n_embd, up_slice, 0, n_used);
                const sg = SwigluPush{ .N = nrows_gu };
                cmd.dispatch(&self.pipes.swiglu, .{ ceilDiv(nrows_gu, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &self.gate_buf, &self.up_buf, &self.swiglu_buf }, &sg, @sizeOf(SwigluPush), 0);
                self.expertsDispatch(&cmd, wde, &self.swiglu_buf, &self.down_buf, &self.router_out_buf, d.n_embd, ef, down_slice, ef, n_used);
            } else {
                if (!denseMatvecSupported(wge.info.type_) or !denseMatvecSupported(wue.info.type_) or !denseMatvecSupported(wde.info.type_))
                    return error.UnsupportedModel;
                const sg = SwigluPush{ .N = ef };
                var j: u32 = 0;
                while (j < n_used) : (j += 1) {
                    const id = self.host_router_ids[j];
                    self.dmmvDispatch(&cmd, wge, norm_row, &self.gate_buf, ef, d.n_embd, 0, id * gate_slice);
                    self.dmmvDispatch(&cmd, wue, norm_row, &self.up_buf, ef, d.n_embd, 0, id * up_slice);
                    cmd.dispatch(&self.pipes.swiglu, .{ ceilDiv(ef, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &self.gate_buf, &self.up_buf, &self.swiglu_buf }, &sg, @sizeOf(SwigluPush), 0);
                    const down_push = DmmvPush{ .M = d.n_embd, .K = ef, .acc_mode = 0, .a_offset = id * down_slice, .y_offset = j * d.n_embd * @sizeOf(f32) };
                    const didx = dmmvIdx(wde.info.type_);
                    if (didx < 4) {
                        cmd.dispatch(&self.pipes.dmmv_fast[didx], .{ d.n_embd, 1, 1 }, .{ dmmv_fast_block, 1, 1 }, &.{ &wde.gpu_buffer, &self.swiglu_buf, &self.down_buf }, &down_push, @sizeOf(DmmvPush), 0);
                    } else {
                        cmd.dispatch(&self.pipes.dmmv[didx], .{ d.n_embd, 1, 1 }, .{ 256, 1, 1 }, &.{ &wde.gpu_buffer, &self.swiglu_buf, &self.down_buf }, &down_push, @sizeOf(DmmvPush), 0);
                    }
                }
            }
            const ma = MoeAccPush{ .N = d.n_embd, .n_used = n_used, .src_stride = d.n_embd };
            cmd.dispatch(&self.pipes.moe_weighted_acc, .{ ceilDiv(d.n_embd, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ hidden_row, &self.down_buf, &self.router_out_buf }, &ma, @sizeOf(MoeAccPush), 0);
            self.submit(cmd);
        }
        // LAUNCH-COLLAPSE: the async (`batched_experts`) path is pure-GPU and every
        // command rides the context's ONE shared CUstream (strictly in-order), so
        // the next row's writes to the shared scratch (router_*/gate_buf/up_buf/
        // swiglu_buf/down_buf) serialize AFTER this row's reads — no per-row host
        // sync is needed. The B rows' commands queue back-to-back and are drained
        // together by the layer tail (`moeSharedExpertBatched`'s `waitPending`),
        // removing B blocking CPU↔GPU round-trips per MoE layer per token (the
        // boost-starved qwen MoE decode is launch-bound). The host-id FALLBACK
        // path STILL syncs per row — it downloads `router_out_buf` to host-gather
        // the expert ids and reuses the host `host_router_ids` scratch next row.
        if (!batched_experts or !self.moe_collapse) self.waitPending();
    }

    /// Per-row MoE FFN: the production `moeFfnBlock` body VERBATIM but reading/
    /// accumulating into the caller's `hidden_row` (a `db.hidden` row alias) instead
    /// of the single-seq `self.hidden`, and run SYNCHRONOUSLY (`waitPending` at the
    /// end) so the shared per-row scratch is safe to reuse for the next row. Keeping
    /// this a separate verbatim copy leaves production `moeFfnBlock` byte-identical.
    fn moeFfnRowDecode(self: *ForwardCuda, L: u32, hidden_row: *const CudaBuffer) !void {
        const d = self.d;
        const ctx = self.ctx;
        const n_used = d.n_experts_used;
        const ef = d.n_ff; // expert_ff = intermediate_dim
        const wfn = self.layer(L, "post_attention_norm.weight");
        const wrouter = self.layer(L, "ffn_gate_inp.weight"); // [hidden, n_experts] F32
        const wge = self.layer(L, "ffn_gate_exps.weight"); // stacked [hidden, ef, n_experts]
        const wue = self.layer(L, "ffn_up_exps.weight");
        const wde = self.layer(L, "ffn_down_exps.weight"); // stacked [ef, hidden, n_experts]

        const gate_slice = expertSliceBytes(wge.info.type_, ef, d.n_embd);
        const up_slice = expertSliceBytes(wue.info.type_, ef, d.n_embd);
        const down_slice = expertSliceBytes(wde.info.type_, d.n_embd, ef);
        const batched_experts = expertsSupported(wge.info.type_) and expertsSupported(wue.info.type_) and expertsSupported(wde.info.type_);

        // --- Router: rms_norm → logits → top-k softmax. -----------------------
        {
            var cmd = try command.beginCommand(ctx);
            const rms = RmsPush{ .N = d.n_embd, .eps = d.rms_eps };
            cmd.dispatch(&self.pipes.rms_norm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &.{ hidden_row, &wfn.gpu_buffer, &self.ffn_norm_buf }, &rms, @sizeOf(RmsPush), 0);
            self.dmmvDispatch(&cmd, wrouter, &self.ffn_norm_buf, &self.router_logits_buf, d.n_experts, d.n_embd, 0, 0);
            const tk = TopkPush{ .n_experts = d.n_experts, .k = n_used };
            self.topkDispatch(&cmd, &tk);
            if (batched_experts) {
                self.submit(cmd); // async: experts read the ids GPU-side, no readback
            } else {
                cmd.commitAndWait(); // sync: the fallback host-gathers the ids next
                self.drainPending();
            }
        }

        if (!batched_experts) {
            buffer.download(ctx, &self.router_out_buf, std.mem.sliceAsBytes(self.host_router_ids[0..n_used]));
        }

        // --- Routed experts → SwiGLU → down, slot-major into down_buf.
        {
            var cmd = try command.beginCommand(ctx);
            if (batched_experts) {
                const nrows_gu = n_used * ef;
                self.expertsDispatch(&cmd, wge, &self.ffn_norm_buf, &self.gate_buf, &self.router_out_buf, ef, d.n_embd, gate_slice, 0, n_used);
                self.expertsDispatch(&cmd, wue, &self.ffn_norm_buf, &self.up_buf, &self.router_out_buf, ef, d.n_embd, up_slice, 0, n_used);
                const sg = SwigluPush{ .N = nrows_gu };
                cmd.dispatch(&self.pipes.swiglu, .{ ceilDiv(nrows_gu, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &self.gate_buf, &self.up_buf, &self.swiglu_buf }, &sg, @sizeOf(SwigluPush), 0);
                self.expertsDispatch(&cmd, wde, &self.swiglu_buf, &self.down_buf, &self.router_out_buf, d.n_embd, ef, down_slice, ef, n_used);
            } else {
                if (!denseMatvecSupported(wge.info.type_) or !denseMatvecSupported(wue.info.type_) or !denseMatvecSupported(wde.info.type_))
                    return error.UnsupportedModel;
                const sg = SwigluPush{ .N = ef };
                var j: u32 = 0;
                while (j < n_used) : (j += 1) {
                    const id = self.host_router_ids[j];
                    self.dmmvDispatch(&cmd, wge, &self.ffn_norm_buf, &self.gate_buf, ef, d.n_embd, 0, id * gate_slice);
                    self.dmmvDispatch(&cmd, wue, &self.ffn_norm_buf, &self.up_buf, ef, d.n_embd, 0, id * up_slice);
                    cmd.dispatch(&self.pipes.swiglu, .{ ceilDiv(ef, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &self.gate_buf, &self.up_buf, &self.swiglu_buf }, &sg, @sizeOf(SwigluPush), 0);
                    const down_push = DmmvPush{ .M = d.n_embd, .K = ef, .acc_mode = 0, .a_offset = id * down_slice, .y_offset = j * d.n_embd * @sizeOf(f32) };
                    const didx = dmmvIdx(wde.info.type_);
                    if (didx < 4) {
                        cmd.dispatch(&self.pipes.dmmv_fast[didx], .{ d.n_embd, 1, 1 }, .{ dmmv_fast_block, 1, 1 }, &.{ &wde.gpu_buffer, &self.swiglu_buf, &self.down_buf }, &down_push, @sizeOf(DmmvPush), 0);
                    } else {
                        cmd.dispatch(&self.pipes.dmmv[didx], .{ d.n_embd, 1, 1 }, .{ 256, 1, 1 }, &.{ &wde.gpu_buffer, &self.swiglu_buf, &self.down_buf }, &down_push, @sizeOf(DmmvPush), 0);
                    }
                }
            }
            const ma = MoeAccPush{ .N = d.n_embd, .n_used = n_used, .src_stride = d.n_embd };
            cmd.dispatch(&self.pipes.moe_weighted_acc, .{ ceilDiv(d.n_embd, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ hidden_row, &self.down_buf, &self.router_out_buf }, &ma, @sizeOf(MoeAccPush), 0);
            self.submit(cmd);
        }

        // --- Shared expert: gate/up/SwiGLU/down, scaled by sigmoid(gate logit).
        {
            const wgs = self.layer(L, "ffn_gate_shexp.weight");
            const wus = self.layer(L, "ffn_up_shexp.weight");
            const wds = self.layer(L, "ffn_down_shexp.weight");
            const wgi = self.layer(L, "ffn_gate_inp_shexp.weight"); // [hidden, 1] F32
            const sf = d.shexp_ff;
            var cmd = try command.beginCommand(ctx);
            self.dmmvDispatch(&cmd, wgs, &self.ffn_norm_buf, &self.gate_buf, sf, d.n_embd, 0, 0);
            self.dmmvDispatch(&cmd, wus, &self.ffn_norm_buf, &self.up_buf, sf, d.n_embd, 0, 0);
            const sg = SwigluPush{ .N = sf };
            cmd.dispatch(&self.pipes.swiglu, .{ ceilDiv(sf, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &self.gate_buf, &self.up_buf, &self.swiglu_buf }, &sg, @sizeOf(SwigluPush), 0);
            self.dmmvDispatch(&cmd, wgi, &self.ffn_norm_buf, &self.gate_scalar_buf, 1, d.n_embd, 0, 0);
            self.dmmvDispatch(&cmd, wds, &self.swiglu_buf, &self.down_buf, d.n_embd, sf, 0, 0);
            const ss = SigmoidAccPush{ .N = d.n_embd };
            cmd.dispatch(&self.pipes.sigmoid_scale_acc, .{ ceilDiv(d.n_embd, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ hidden_row, &self.down_buf, &self.gate_scalar_buf }, &ss, @sizeOf(SigmoidAccPush), 0);
            self.submit(cmd);
        }
        self.waitPending(); // sync: shared per-row scratch reused by the next row
    }

    /// Expand one Q8 key tile at a time for BLAS attention, retaining FP32
    /// online-softmax state and output accumulation across tiles.
    fn q8BlasAttention(self: *ForwardCuda, cmd: *command.CudaCommand, q: *const CudaBuffer, k: *const CudaBuffer, v: *const CudaBuffer, out: *const CudaBuffer, attn: AttnBatchPush) !void {
        const keys: u32 = 1024;
        const d = self.d;
        if (self.q8_attention == null or self.q8_attention.?.capacity < attn.T) {
            self.waitPending();
            if (self.q8_attention) |*old| old.deinit();
            self.q8_attention = null;
            var scratch = Q8AttentionScratch{ .capacity = attn.T };
            errdefer scratch.deinit();
            const rows = @as(usize, d.n_head) * attn.T;
            const input_bytes: usize = if (self.q8_attention_half) 2 else 4;
            scratch.q = try buffer.createBuffer(self.ctx, rows * d.head_dim * input_bytes);
            scratch.acc = try buffer.createBuffer(self.ctx, rows * d.head_dim * 4);
            scratch.state = try buffer.createBuffer(self.ctx, rows * 2 * 4);
            scratch.scores = try buffer.createBuffer(self.ctx, rows * keys * 4);
            if (self.q8_attention_half) scratch.probabilities = try buffer.createBuffer(self.ctx, rows * keys * 2);
            scratch.k = try buffer.createBuffer(self.ctx, @as(usize, d.n_head) * keys * d.head_dim * input_bytes);
            scratch.v = try buffer.createBuffer(self.ctx, @as(usize, d.n_head) * keys * d.head_dim * input_bytes);
            self.q8_attention = scratch;
        }
        const s = &self.q8_attention.?;
        var push = Q8BlasPush{ .hd = d.head_dim, .heads = d.n_head, .kv_heads = d.n_kv_head, .rows = attn.T, .scale = attn.attn_scale_bits, .sink = attn.sink_offset, .base = attn.base_position, .start = 0, .keys = keys };
        const n = d.n_head * attn.T * d.head_dim;
        cmd.dispatch(&self.pipes.q8_attention_prepare_q, .{ ceilDiv(n, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ q, &s.q, &s.acc, &s.state }, &push, @sizeOf(Q8BlasPush), 0);
        const q_stride: i64 = @as(i64, attn.T) * d.head_dim;
        const kv_stride: i64 = @as(i64, keys) * d.head_dim;
        const score_stride: i64 = @as(i64, attn.T) * keys;
        while (push.start < attn.base_position + attn.T) : (push.start += keys) {
            cmd.dispatch(&self.pipes.q8_attention_prepare_kv, .{ ceilDiv(d.n_head * keys * d.head_dim, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ k, v, &s.k, &s.v }, &push, @sizeOf(Q8BlasPush), 0);
            if (self.q8_attention_half) {
                shim.cuda_cublas_hgemm_strided_batched(self.ctx, 1, 0, keys, attn.T, d.head_dim, s.k.handle, 0, d.head_dim, kv_stride, s.q.handle, 0, d.head_dim, q_stride, s.scores.handle, 0, keys, score_stride, d.n_head, 0);
                cmd.dispatch(&self.pipes.q8_attention_softmax, .{ d.n_head, attn.T, 1 }, .{ 256, 1, 1 }, &.{ &s.scores, &s.acc, &s.state, &s.probabilities }, &push, @sizeOf(Q8BlasPush), 0);
                shim.cuda_cublas_hgemm_strided_batched(self.ctx, 0, 0, d.head_dim, attn.T, keys, s.v.handle, 0, d.head_dim, kv_stride, s.probabilities.handle, 0, keys, score_stride, s.acc.handle, 0, d.head_dim, q_stride, d.n_head, 1);
            } else {
                shim.cuda_cublas_sgemm_strided_batched(self.ctx, 1, 0, keys, attn.T, d.head_dim, s.k.handle, 0, d.head_dim, kv_stride, s.q.handle, 0, d.head_dim, q_stride, s.scores.handle, 0, keys, score_stride, d.n_head, 0);
                cmd.dispatch(&self.pipes.q8_attention_softmax, .{ d.n_head, attn.T, 1 }, .{ 256, 1, 1 }, &.{ &s.scores, &s.acc, &s.state }, &push, @sizeOf(Q8BlasPush), 0);
                shim.cuda_cublas_sgemm_strided_batched(self.ctx, 0, 0, d.head_dim, attn.T, keys, s.v.handle, 0, d.head_dim, kv_stride, s.scores.handle, 0, keys, score_stride, s.acc.handle, 0, d.head_dim, q_stride, d.n_head, 1);
            }
        }
        cmd.dispatch(&self.pipes.q8_attention_finish, .{ ceilDiv(n, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &s.acc, &s.state, &self.sinks, out }, &push, @sizeOf(Q8BlasPush), 0);
    }

    /// Causal prefill attention over the F32 (or Qwen4's Q8) KV cache through F16 batched GEMMs
    /// and an online softmax, 1024 keys at a time. The query heads that share a
    /// KV head are contiguous in the packed queries, so each GEMM batches over KV
    /// heads with all of their query rows and each key tile is expanded once per
    /// KV head.
    /// Returns false, recording nothing, when its scratch cannot be allocated.
    /// With `qsa`, each token attends only to the Qwen4 QSA blocks selected
    /// in its mask row and to its tail.
    fn f32BlasAttention(self: *ForwardCuda, cmd: *command.CudaCommand, q: *const CudaBuffer, k: *const CudaBuffer, v: *const CudaBuffer, out: *const CudaBuffer, attn: AttnBatchPush, qsa: bool) bool {
        const max_keys: u32 = 1024;
        const d = self.d;
        if (self.f32_attention == null or self.f32_attention.?.capacity < attn.T) {
            self.waitPending();
            if (self.f32_attention) |*old| old.deinit();
            self.f32_attention = null;
            self.f32_attention = self.allocF32AttentionScratch(attn.T, max_keys) catch return false;
        }
        const s = &self.f32_attention.?;
        const total = attn.base_position + attn.T;
        // Equal key chunks: 1500 keys run as 2 x 768, not 1024 + a mostly masked 1024.
        const keys = @min(max_keys, ceilDiv(ceilDiv(total, ceilDiv(total, max_keys)), 64) * 64);
        var push = Q8BlasPush{ .hd = d.head_dim, .heads = d.n_head, .kv_heads = d.n_kv_head, .rows = attn.T, .scale = attn.attn_scale_bits, .sink = attn.sink_offset, .base = attn.base_position, .start = 0, .keys = keys };
        const n = d.n_head * attn.T * d.head_dim;
        cmd.dispatch(&self.pipes.f32_blas_prepare_q, .{ ceilDiv(n, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ q, &s.q, &s.acc, &s.state }, &push, @sizeOf(Q8BlasPush), 0);
        const rows = (d.n_head / d.n_kv_head) * attn.T; // query rows per KV head
        const q_stride: i64 = @as(i64, rows) * d.head_dim;
        const kv_stride: i64 = @as(i64, keys) * d.head_dim;
        const score_stride: i64 = @as(i64, rows) * keys;
        // The fused kernel's start rule is hipBLAS's for 1,024-key tiles of at
        // least 1,024 rows per KV head (G * T): below that hipBLAS takes other
        // solutions (G * T from 580 to 1,020 measured, ROCm 10.2), so those
        // tiles, the shorter key tiles of prompts up to 16,384 tokens, QSA and
        // Qwen4 keep the GEMM. checkFusedAttention set f32_attn_fused only if
        // this model's shapes matched word for word, and only for head_dim 256.
        const fused = self.f32_attn_fused and !qsa and self.q4 == null and keys == max_keys and rows >= 1024;
        // The fold replays the P.V GEMM's start rule as well; the same
        // self-check covers it.
        const fold_pv = fused and self.f32_attn_fused_pv;
        while (push.start < total) : (push.start += keys) {
            if (fold_pv) {
                cmd.dispatch(&self.pipes.f32_blas_prepare_kv_vtiles, .{ ceilDiv(d.n_kv_head * keys * d.head_dim, 1024), 1, 1 }, .{ 256, 1, 1 }, &.{ k, v, &s.k, &s.v }, &push, @sizeOf(Q8BlasPush), 0);
                cmd.dispatch(&self.pipes.f32_blas_qk_softmax_pv, .{ ceilDiv(rows, 32), d.n_kv_head, 1 }, .{ 256, 1, 1 }, &.{ &s.q, &s.k, &s.v, &s.acc, &s.state }, &push, @sizeOf(Q8BlasPush), 0);
                self.f32_attn_fused_tiles += 1;
                self.f32_attn_fused_pv_tiles += 1;
                continue;
            }
            if (fused) {
                cmd.dispatch(&self.pipes.f32_blas_prepare_kv_steps, .{ ceilDiv(d.n_kv_head * keys * d.head_dim, 1024), 1, 1 }, .{ 256, 1, 1 }, &.{ k, v, &s.k, &s.v }, &push, @sizeOf(Q8BlasPush), 0);
                cmd.dispatch(&self.pipes.f32_blas_qk_softmax, .{ ceilDiv(rows, 32), d.n_kv_head, 1 }, .{ 256, 1, 1 }, &.{ &s.q, &s.k, &s.acc, &s.state, &s.probabilities }, &push, @sizeOf(Q8BlasPush), 0);
                self.f32_attn_fused_tiles += 1;
            } else {
                cmd.dispatch(&self.pipes.f32_blas_prepare_kv, .{ ceilDiv(d.n_kv_head * keys * d.head_dim, 1024), 1, 1 }, .{ 256, 1, 1 }, &.{ k, v, &s.k, &s.v }, &push, @sizeOf(Q8BlasPush), 0);
                shim.cuda_cublas_hgemm_strided_batched(self.ctx, 1, 0, keys, rows, d.head_dim, s.k.handle, 0, d.head_dim, kv_stride, s.q.handle, 0, d.head_dim, q_stride, s.scores.handle, 0, keys, score_stride, d.n_kv_head, 0);
                if (qsa) {
                    const sel = &self.q4.?.qsa.?;
                    const qp = QsaBlasPush{ .b = push, .words = sel.words, .kpool = sel.kpool, .n_top = sel.n_top };
                    cmd.dispatch(&self.pipes.f32_blas_softmax_qsa, .{ d.n_head, attn.T, 1 }, .{ 256, 1, 1 }, &.{ &s.scores, &s.acc, &s.state, &s.probabilities, &sel.mask }, &qp, @sizeOf(QsaBlasPush), 0);
                } else {
                    cmd.dispatch(&self.pipes.f32_blas_softmax, .{ d.n_head, attn.T, 1 }, .{ 256, 1, 1 }, &.{ &s.scores, &s.acc, &s.state, &s.probabilities }, &push, @sizeOf(Q8BlasPush), 0);
                }
            }
            shim.cuda_cublas_hgemm_strided_batched(self.ctx, 0, 0, d.head_dim, rows, keys, s.v.handle, 0, d.head_dim, kv_stride, s.probabilities.handle, 0, keys, score_stride, s.acc.handle, 0, d.head_dim, q_stride, d.n_kv_head, 1);
        }
        cmd.dispatch(&self.pipes.q8_attention_finish, .{ ceilDiv(n, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &s.acc, &s.state, &self.sinks, out }, &push, @sizeOf(Q8BlasPush), 0);
        return true;
    }

    fn allocF32AttentionScratch(self: *ForwardCuda, T: u32, max_keys: u32) !Q8AttentionScratch {
        const d = self.d;
        var scratch = Q8AttentionScratch{ .capacity = T };
        errdefer scratch.deinit();
        const rows = @as(usize, d.n_head) * T;
        const kv = @as(usize, d.n_kv_head) * max_keys * d.head_dim * 2;
        const sizes = .{ .q = rows * d.head_dim * 2, .acc = rows * d.head_dim * 4, .state = rows * 2 * 4, .scores = rows * max_keys * 4, .probabilities = rows * max_keys * 2, .k = kv, .v = kv };
        if (self.weightsFillCard()) {
            scratch.memory = try buffer.createBuffer(self.ctx, blockBytes(sizes));
            var block = buffer.Block{ .memory = scratch.memory };
            try makeBuffers(self.ctx, &scratch, sizes, &block);
        } else try makeBuffers(self.ctx, &scratch, sizes, null);
        return scratch;
    }

    /// Slot-state variant of `attentionLayer`, with position-relative reads and
    /// writes into the selected slot's KV region. The parent allocation outlives
    /// queued commands that reference the temporary aliases.
    fn attentionLayerSlot(self: *ForwardCuda, L: u32, pos: u32, slot: u32) !void {
        const d = self.d;
        const ctx = self.ctx;
        const wq = self.layer(L, "attn_q.weight"); // packed [Q | gate], M = 2*q_dim
        const wk = self.layer(L, "attn_k.weight");
        const wv = self.layer(L, "attn_v.weight");
        const wqn = self.layer(L, "attn_q_norm.weight");
        const wkn = self.layer(L, "attn_k_norm.weight");
        const wo = self.layer(L, "attn_output.weight");
        const wan = self.layer(L, "attn_norm.weight");

        // Alias sequence `slot`'s KV region to its base; pos-relative offsets below.
        const kv_base = try self.kv_format.bytes(@as(usize, slot) * self.slot_ctx, d.kv_dim);
        const kv_span = try self.kv_format.bytes(self.slot_ctx, d.kv_dim);
        var kk = try buffer.aliasBuffer(&self.kv_k_slots.?[L], kv_base, kv_span);
        var vv = try buffer.aliasBuffer(&self.kv_v_slots.?[L], kv_base, kv_span);
        defer {
            buffer.freeBuffer(&kk);
            buffer.freeBuffer(&vv);
        }

        var cmd = try command.beginCommand(ctx);
        const norm_q8_ready = self.rmsNormDecodeDispatch(&cmd, &self.hidden, &wan.gpu_buffer, &self.norm_buf, d.n_embd, self.use_decode_q8_q4 and d.n_experts == 0 and wq.info.type_ == .q4_k);
        self.dmmvPreparedQ8Dispatch(&cmd, wq, &self.norm_buf, &self.qfull_buf, 2 * d.q_dim, d.n_embd, 0, 0, norm_q8_ready);
        if (self.use_fused_q4_pairs and wk.info.type_ == .q4_k and wv.info.type_ == .q4_k) {
            self.dmmvQ4PairDispatch(&cmd, &wk.gpu_buffer, &wv.gpu_buffer, &self.norm_buf, &self.k_buf, &self.v_buf, d.kv_dim, d.kv_dim, d.n_embd, norm_q8_ready);
        } else {
            self.dmmvPreparedQ8Dispatch(&cmd, wk, &self.norm_buf, &self.k_buf, d.kv_dim, d.n_embd, 0, 0, norm_q8_ready);
            self.dmmvPreparedQ8Dispatch(&cmd, wv, &self.norm_buf, &self.v_buf, d.kv_dim, d.n_embd, 0, 0, norm_q8_ready);
        }
        self.attentionFrontendDispatch(&cmd, &wqn.gpu_buffer, &wkn.gpu_buffer, &kk, &vv, pos);
        const seq_len = pos + 1;
        const attn = AttnPush{ .head_dim = d.head_dim, .n_heads = d.n_head, .n_kv_heads = d.n_kv_head, .seq_len = seq_len, .attn_scale_bits = 0, .sink_offset = L * d.n_head };
        if (self.splitDecodeAttention(&cmd, L, &kk, &vv, seq_len)) {
            // A server slot attends as decodeStep does (attentionDecodeCore),
            // so a request decodes with the CLI's kernels.
        } else if ((self.kv_format == .q8 and !self.long_q8) or seq_len > 8192) {
            cmd.dispatch(&self.pipes.attention_tiled, .{ d.n_head, 1, ceilDiv(d.head_dim, 256) }, .{ 256, 1, 1 }, &.{ &self.q_buf, &kk, &vv, &self.sinks, &self.attn_out_buf }, &attn, @sizeOf(AttnPush), 0);
        } else {
            cmd.dispatch(&self.pipes.naive_attention, .{ d.n_head, 1, 1 }, .{ 256, 1, 1 }, &.{ &self.q_buf, &kk, &vv, &self.sinks, &self.attn_out_buf }, &attn, @sizeOf(AttnPush), seq_len * 4);
        }
        const o_q8_ready = self.decodePreparedQ8Eligible(wo.info.type_, d.n_embd, d.q_dim);
        if (o_q8_ready) {
            const qp = QuantActPush{ .K = d.q_dim, .T = 1 };
            cmd.dispatch(&self.pipes.sigmoid_mul_quant_q8, .{ ceilDiv(d.q_dim, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &self.attn_out_buf, &self.gate_buf, &self.batch.?.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
            self.dmmvPreparedQ8Dispatch(&cmd, wo, &self.attn_out_buf, &self.hidden, d.n_embd, d.q_dim, 1, 0, true);
        } else {
            const sm = SigmoidMulPush{ .N = d.q_dim };
            cmd.dispatch(&self.pipes.sigmoid_mul, .{ ceilDiv(d.q_dim, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &self.attn_out_buf, &self.gate_buf, &self.attn_out_buf }, &sm, @sizeOf(SigmoidMulPush), 0);
            self.dmmvDispatch(&cmd, wo, &self.attn_out_buf, &self.hidden, d.n_embd, d.q_dim, 1, 0);
        }
        self.submit(cmd); // parent slot allocations outlive the queued alias pointers
    }

    /// Slot-state variant of `ssmLayer`: identical block math, but the conv ring
    /// + recurrent state read/write sequence `slot`'s aliased region, and the conv
    /// ring offset is DERIVED from the position (`pos % (d_conv-1)`) instead of the
    /// per-layer host counter — production advances `conv_off[L]` one step per
    /// token, so at position p it equals `p % (d_conv-1)`; deriving it makes each
    /// slot's conv offset self-consistent without extra per-slot host state. Runs
    /// SYNCHRONOUSLY so the per-row aliases are safe to free on return.
    fn ssmLayerSlot(self: *ForwardCuda, L: u32, pos: u32, slot: u32) !void {
        const d = self.d;
        const ctx = self.ctx;
        const f4 = @sizeOf(f32);
        const wan = self.layer(L, "attn_norm.weight");
        const wqkv = self.layer(L, "attn_qkv.weight");
        const wz = self.layer(L, "attn_gate.weight");
        const walpha = self.layer(L, "ssm_alpha.weight");
        const wbeta = self.layer(L, "ssm_beta.weight");
        const wconv = self.layer(L, "ssm_conv1d.weight");
        const wdt = self.layer(L, "ssm_dt.bias");
        const wa = self.layer(L, "ssm_a");
        const wnorm = self.layer(L, "ssm_norm.weight");
        const wout = self.layer(L, "ssm_out.weight");

        // Alias sequence `slot`'s conv ring + recurrent state to their bases.
        var convst = try buffer.aliasBuffer(&self.ssm_conv_slots.?[L], self.slotConvOffsetBytes(slot), d.conv_state_len * f4);
        var recst = try buffer.aliasBuffer(&self.ssm_state_slots.?[L], self.slotStateOffsetBytes(slot), d.ssm_state_len * f4);
        defer {
            buffer.freeBuffer(&convst);
            buffer.freeBuffer(&recst);
        }
        const conv_off = pos % (d.d_conv - 1);

        var cmd = try command.beginCommand(ctx);
        const fused_q4_pair = self.use_fused_q4_pairs and wqkv.info.type_ == .q4_k and wz.info.type_ == .q4_k;
        const want_pair_q8 = fused_q4_pair and self.use_decode_q8_q4_pair and d.n_experts == 0;
        const want_individual_q8 = !fused_q4_pair and
            self.decodePreparedQ8Eligible(wqkv.info.type_, d.conv_channels, d.n_embd) and
            self.decodePreparedQ8Eligible(wz.info.type_, d.d_inner, d.n_embd);
        const norm_q8_ready = self.rmsNormDecodeDispatch(&cmd, &self.hidden, &wan.gpu_buffer, &self.norm_buf, d.n_embd, want_pair_q8 or want_individual_q8);
        if (fused_q4_pair) {
            self.dmmvQ4PairDispatch(&cmd, &wqkv.gpu_buffer, &wz.gpu_buffer, &self.norm_buf, &self.attn_out_buf, &self.gate_buf, d.conv_channels, d.d_inner, d.n_embd, norm_q8_ready);
        } else {
            self.dmmvPreparedQ8Dispatch(&cmd, wqkv, &self.norm_buf, &self.attn_out_buf, d.conv_channels, d.n_embd, 0, 0, norm_q8_ready);
            self.dmmvPreparedQ8Dispatch(&cmd, wz, &self.norm_buf, &self.gate_buf, d.d_inner, d.n_embd, 0, 0, norm_q8_ready);
        }
        if (self.use_fused_ssm_f32 and walpha.info.type_ == .f32 and wbeta.info.type_ == .f32) {
            const ab = DmmvPush{ .M = d.dt_rank, .K = d.n_embd };
            cmd.dispatch(&self.pipes.dmmv_f32_dual, .{ d.dt_rank, 1, 1 }, .{ 256, 1, 1 }, &.{ &walpha.gpu_buffer, &wbeta.gpu_buffer, &self.norm_buf, &self.router_buf, &self.down_buf }, &ab, @sizeOf(DmmvPush), 0);
        } else {
            self.dmmvDispatch(&cmd, walpha, &self.norm_buf, &self.router_buf, d.dt_rank, d.n_embd, 0, 0);
            self.dmmvDispatch(&cmd, wbeta, &self.norm_buf, &self.down_buf, d.dt_rank, d.n_embd, 0, 0);
        }
        const conv_prepared = is_rocm and self.use_decode_ssm_col_warp and
            d.d_state == d.head_v_dim and d.d_state <= 128 and (d.d_state & 31) == 0;
        if (conv_prepared) {
            const cp = ConvPreparePush{
                .conv_channels = d.conv_channels,
                .d_conv = d.d_conv,
                .kernel_is_f16 = boolU32(wconv.info.type_ == .f16),
                .state_offset = conv_off,
                .dt_rank = d.dt_rank,
                .d_inner = d.d_inner,
                .d_state = d.d_state,
                .n_group = d.n_group,
                .ssm_a_is_f16 = boolU32(wa.info.type_ == .f16),
                .dt_bias_is_f16 = boolU32(wdt.info.type_ == .f16),
            };
            cmd.dispatch(&self.pipes.ssm_conv1d_prepare, .{ @max(d.n_group, ceilDiv(d.d_inner, d.d_state)), 1, 1 }, .{ d.d_state, 1, 1 }, &.{ &self.attn_out_buf, &wconv.gpu_buffer, &convst, &self.swiglu_buf, &wdt.gpu_buffer, &self.router_buf, &self.down_buf, &wa.gpu_buffer }, &cp, @sizeOf(ConvPreparePush), 0);
        } else {
            const conv = ConvPush{ .conv_channels = d.conv_channels, .d_conv = d.d_conv, .kernel_is_f16 = boolU32(wconv.info.type_ == .f16), .state_offset = conv_off };
            cmd.dispatch(&self.pipes.ssm_conv1d, .{ ceilDiv(d.conv_channels, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &self.attn_out_buf, &wconv.gpu_buffer, &convst, &self.swiglu_buf }, &conv, @sizeOf(ConvPush), 0);
        }
        self.deltaNetDecodeDispatch(&cmd, wdt, wa, &recst, conv_prepared);
        const gn_flags = self.gatedNormFlags(wnorm);
        const gn = GatedNormPush{ .d_inner = d.d_inner, .dt_rank = d.dt_rank, .head_v_dim = d.head_v_dim, .d_state = d.d_state, .flags = gn_flags };
        const out_q8_ready = (d.head_v_dim & 31) == 0 and self.decodePreparedQ8Eligible(wout.info.type_, d.n_embd, d.d_inner);
        if (out_q8_ready) {
            cmd.dispatch(&self.pipes.ssm_gated_norm_quant_q8, .{ d.dt_rank, 1, 1 }, .{ d.head_v_dim, 1, 1 }, &.{ &self.attn_out_buf, &self.gate_buf, &wnorm.gpu_buffer, &self.batch.?.act_q8 }, &gn, @sizeOf(GatedNormPush), 0);
            self.dmmvPreparedQ8Dispatch(&cmd, wout, &self.swiglu_buf, &self.hidden, d.n_embd, d.d_inner, 1, 0, true);
        } else {
            cmd.dispatch(&self.pipes.ssm_gated_norm, .{ d.dt_rank, 1, 1 }, .{ d.head_v_dim, 1, 1 }, &.{ &self.attn_out_buf, &self.gate_buf, &wnorm.gpu_buffer, &self.swiglu_buf }, &gn, @sizeOf(GatedNormPush), 0);
            self.dmmvDispatch(&cmd, wout, &self.swiglu_buf, &self.hidden, d.n_embd, d.d_inner, 1, 0);
        }
        self.submit(cmd); // parent slot allocations outlive the queued alias pointers
    }

    /// Dense decode step via CUDA-graph replay (Effort 25). `hidden` already holds
    /// the embedded token. Stream-captures the layer chain + tail into the cached
    /// CUgraphExec and launches it as one submission, eliminating the per-kernel
    /// launch + inter-kernel-bubble latency of the ~480-kernel launch-bound chain.
    /// While `capturing`, `submit` and the attention kernel take a no-sync,
    /// shape-invariant path so the captured topology is identical every step
    /// (only per-token push-constant scalars change → cheap in-place exec update).
    fn decodeStepGraph(self: *ForwardCuda, pos: u32, out_norm: *const CudaBuffer, lm_head: *const CudaBuffer, lm_type: gguf.GGMLType) !u32 {
        const ctx = self.ctx;

        // Never inside a Qwen4 slot pass (see decodeBatchGraph).
        std.debug.assert(self.q4_rows.len == 0);
        self.capturing = true;
        defer self.capturing = false;
        if (shim.cuda_graph_begin(ctx) == 0) return error.GpuExecutionFailed;
        // EMBED as the graph's first node(s). GPU path: a 4-byte token-id H2D then
        // the embed_lookup dispatch dequants the row into `hidden` on-device (the
        // per-token CPU dequant is gone entirely). CPU fallback: H2D the pre-
        // dequantized pinned host_embed row. Either way it rides the one launch.
        if (self.embed_gpu) {
            buffer.uploadAsync(ctx, &self.tok_in_buf, std.mem.sliceAsBytes(self.host_tok_in));
            try self.recordEmbed();
        } else {
            buffer.uploadAsync(ctx, &self.hidden, std.mem.sliceAsBytes(self.host_embed));
        }
        if (self.q4) |*state| state.uploadPle(ctx, &state.one, 1, true);
        // MoE layers are captured too when every layer is batched (moeGraphCapturable
        // gated this at setup); the batched expert path is a static stream.
        try self.decodeLayers(pos);
        var cmd = try command.beginCommand(ctx);
        self.tailDispatch(&cmd, out_norm, lm_head, lm_type);
        cmd.releaseCompleted(); // captured onto the stream; no event record / no sync
        // ARGMAX D2H as the graph's last node (pinned host_tok), so the predicted
        // token lands in host memory after the single graph-launch sync — no extra
        // per-token download sync.
        buffer.downloadAsync(ctx, &self.argmax_buf, std.mem.sliceAsBytes(self.host_tok));
        self.capturing = false;

        // End capture, instantiate-or-update the cached exec, launch + ONE sync
        // (drains the embed H2D, layer chain, tail, and argmax D2H together).
        if (shim.cuda_graph_end_launch(ctx, self.graph.?) == 0) return error.GpuExecutionFailed;

        try self.checkExecution();
        return self.host_tok[0];
    }

    /// Dispatch the GPU-side embedding lookup (Q4_K): dequant the token's row
    /// (id in `tok_in_buf`) into `hidden`. Routed through `submit` so it captures
    /// cleanly as the graph's first compute node and otherwise rides the async
    /// ring. One block per 256-superblock, 256 threads (one output each).
    fn recordEmbed(self: *ForwardCuda) !void {
        const d = self.d;
        var cmd = try command.beginCommand(self.ctx);
        const push = EmbedPush{ .K = d.n_embd, .vocab = d.vocab };
        const nsb = d.n_embd / 256;
        cmd.dispatch(&self.pipes.embed_q4k, .{ nsb, 1, 1 }, .{ 256, 1, 1 }, &.{ self.embed_weight.?, &self.tok_in_buf, &self.hidden }, &push, @sizeOf(EmbedPush), 0);
        self.submit(cmd);
    }

    fn lmHeadDispatch(self: *ForwardCuda, cmd: *command.CudaCommand, lm_head: *const CudaBuffer, lm_type: gguf.GGMLType, q8_ready: bool) void {
        self.lmHeadDispatchRows(cmd, lm_head, lm_type, q8_ready, self.d.vocab);
    }

    /// LM head over the first `rows` vocabulary rows only (rows <= vocab).
    fn lmHeadDispatchRows(self: *ForwardCuda, cmd: *command.CudaCommand, lm_head: *const CudaBuffer, lm_type: gguf.GGMLType, q8_ready: bool, rows: u32) void {
        const d = self.d;
        const lm = DmmvPush{ .M = rows, .K = d.n_embd };
        const lm_idx = dmmvIdx(lm_type);
        if (self.use_decode_q8_lm and lm_type == .q6_k and self.hasDecodeQ8Scratch() and (d.n_embd & 255) == 0) {
            if (!q8_ready) {
                const qp = QuantActPush{ .K = d.n_embd, .T = 1 };
                cmd.dispatch(&self.pipes.quantize_act_q8, .{ ceilDiv(d.n_embd, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &self.norm_buf, &self.batch.?.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
            }
            cmd.dispatch(&self.pipes.dmmv_q6k_q8_fast, .{ rows, 1, 1 }, .{ dmmv_fast_block, 1, 1 }, &.{ lm_head, &self.batch.?.act_q8, &self.logits_buf }, &lm, @sizeOf(DmmvPush), 0);
        } else if (lm_idx < 4) {
            const dw = is_level_zero and lm_type == .q8_0 and self.use_q8_dw and d.n_embd % 64 == 0;
            const pipe = if (dw) &self.pipes.dmmv_q8_0_dw else &self.pipes.dmmv_fast[lm_idx];
            cmd.dispatch(pipe, .{ rows, 1, 1 }, .{ dmmv_fast_block, 1, 1 }, &.{ lm_head, &self.norm_buf, &self.logits_buf }, &lm, @sizeOf(DmmvPush), 0);
        } else {
            cmd.dispatch(&self.pipes.dmmv[lm_idx], .{ rows, 1, 1 }, .{ 256, 1, 1 }, &.{ lm_head, &self.norm_buf, &self.logits_buf }, &lm, @sizeOf(DmmvPush), 0);
        }
    }

    /// Record every decoder layer for one token whose embedding is in `hidden`.
    /// Qwen4 first copies it into the hyper-connection streams and adds the PLE
    /// embedding (staged by the caller) at its layer.
    fn decodeLayers(self: *ForwardCuda, pos: u32) !void {
        const d = self.d;
        try self.holdRows(pos + 1);
        const diag = self.q4 != null and q4DiagPos() == pos;
        if (self.q4) |*state| {
            var cmd = try command.beginCommand(self.ctx);
            state.initDispatch(&cmd, &state.one, 1, &self.hidden);
            self.submit(cmd);
        }
        var L: u32 = 0;
        while (L < d.n_layers) : (L += 1) {
            if (self.q4) |*state| if (state.isPleLayer(L)) {
                var cmd = try command.beginCommand(self.ctx);
                state.pleDispatch(self, &cmd, &state.one, 1);
                self.submit(cmd);
                if (diag) self.q4DiagDump("ple", L);
            };
            if (self.layer_is_attn[L]) {
                try self.attentionLayer(L, pos);
            } else {
                try self.ssmLayer(L);
            }
            if (diag) self.q4DiagDump("mixer", L);
            if (d.n_experts > 0) try self.moeFfnBlock(L) else try self.ffnBlock(L);
            if (diag) self.q4DiagDump("l_last", L);
        }
    }

    /// Diagnostic: print the Qwen4 residual streams after a block, in the
    /// shape `llama-eval-callback` prints them, at `ZINC_Q4_DIAG_POS`.
    fn q4DiagDump(self: *ForwardCuda, tag: []const u8, L: u32) void {
        const state = &(self.q4 orelse return);
        var cmd = command.beginCommand(self.ctx) catch return;
        cmd.commitAndWait();
        self.drainPending();
        const n = state.n;
        const hc = state.layout.hc;
        const buf = self.allocator.alloc(f32, hc * n) catch return;
        defer self.allocator.free(buf);
        buffer.download(self.ctx, &state.one.res, std.mem.sliceAsBytes(buf));
        std.debug.print("Q4DIAG {s}-{d}:", .{ tag, L });
        var s: u32 = 0;
        while (s < hc) : (s += 1) {
            const row = buf[s * n ..][0..n];
            var sum: f64 = 0;
            for (row) |v| sum += v;
            std.debug.print(" [{d:.4} {d:.4} {d:.4} .. {d:.4} {d:.4} {d:.4} | sum {d:.4}]", .{ row[0], row[1], row[2], row[n - 3], row[n - 2], row[n - 1], sum });
        }
        std.debug.print("\n", .{});
        // The block output stays in `hidden`; the inject logits follow the low-rank rows.
        const out = buf[0..n];
        buffer.download(self.ctx, &self.hidden, std.mem.sliceAsBytes(out));
        std.debug.print("Q4DIAG {s}_out-{d}: [{d:.4} {d:.4} {d:.4} .. {d:.4} {d:.4} {d:.4}]", .{ tag, L, out[0], out[1], out[2], out[n - 3], out[n - 2], out[n - 1] });
        const rank = state.layout.hc_rank;
        const lo = buf[0 .. rank + hc];
        buffer.download(self.ctx, &state.one.lo, std.mem.sliceAsBytes(lo));
        std.debug.print(" inject [", .{});
        for (lo[rank..][0..hc]) |v| std.debug.print(" {d:.4}", .{v});
        std.debug.print(" ] lo [{d:.4} {d:.4} {d:.4}]\n", .{ lo[0], lo[1], lo[2] });
        if (std.mem.eql(u8, tag, "mixer") and !self.layer_is_attn[L]) {
            const d = self.d;
            self.q4DiagVec("hc_mixed", L, &self.norm_buf, d.n_embd);
            self.q4DiagVec("z", L, &self.gate_buf, d.d_inner);
            self.q4DiagVec("delta_out", L, &self.attn_out_buf, d.d_inner);
            self.q4DiagVec("swiglu_buf", L, &self.swiglu_buf, d.d_inner);
        }
    }

    fn q4DiagVec(self: *ForwardCuda, name: []const u8, L: u32, buf: *const CudaBuffer, len: u32) void {
        const host = self.allocator.alloc(f32, len) catch return;
        defer self.allocator.free(host);
        buffer.download(self.ctx, buf, std.mem.sliceAsBytes(host));
        std.debug.print("Q4DIAG {s}-{d}: [{d:.4} {d:.4} {d:.4} .. {d:.4} {d:.4} {d:.4}]\n", .{ name, L, host[0], host[1], host[2], host[len - 3], host[len - 2], host[len - 1] });
    }

    /// Record the input of a token mixer: the RMS norm of `hidden`, or for
    /// Qwen4 the hyper-connection mixer, which also clears `hidden` so the
    /// block's output projection accumulates the block output alone.
    /// Returns whether the norm also packed the Q8 activation.
    fn blockInputDispatch(self: *ForwardCuda, cmd: *command.CudaCommand, L: u32, norm_name: []const u8, mixer: qwen4_cuda.Mixer, out: *const CudaBuffer, want_q8: bool) bool {
        if (self.q4) |*state| {
            state.mixDispatch(self, cmd, &state.one, 1, L, mixer, out, &self.hidden);
            return false;
        }
        const w = self.layer(L, norm_name);
        return self.rmsNormDecodeDispatch(cmd, &self.hidden, &w.gpu_buffer, out, self.d.n_embd, want_q8);
    }

    /// Qwen4: add the block output accumulated in `hidden` into the streams.
    fn blockOutputDispatch(self: *ForwardCuda, cmd: *command.CudaCommand) void {
        if (self.q4) |*state| state.combineDispatch(self, cmd, &state.one, 1, &self.hidden);
    }

    /// Record the decode tail (final rms_norm → LM head matvec → argmax) onto
    /// `cmd`. Shared by the async and graph-capture paths.
    fn tailDispatch(self: *ForwardCuda, cmd: *command.CudaCommand, out_norm: *const CudaBuffer, lm_head: *const CudaBuffer, lm_type: gguf.GGMLType) void {
        const d = self.d;
        const want_q8 = self.use_decode_q8_lm and lm_type == .q6_k;
        const norm_q8_ready = if (self.q4) |*state| blk: {
            state.mixDispatch(self, cmd, &state.one, 1, 0, .head, &self.norm_buf, &self.hidden);
            if (self.hasHeadCopy()) {
                self.headArgmaxDispatch(cmd, &self.norm_buf, &self.logits_buf, 1, d.vocab, false, &self.argmax_buf);
                return;
            }
            break :blk false;
        } else self.rmsNormDecodeDispatch(cmd, &self.hidden, out_norm, &self.norm_buf, d.n_embd, want_q8);
        self.lmHeadDispatch(cmd, lm_head, lm_type, norm_q8_ready);
        self.argmaxDispatch(cmd, &self.argmax_buf);
    }

    /// Record the qwen attention front-end.  The fused ROCm path replaces six
    /// tiny launch-bound kernels with one block-per-head kernel while preserving
    /// the standalone reduction order and the exact cache layout.
    fn attentionFrontendDispatch(
        self: *ForwardCuda,
        cmd: *command.CudaCommand,
        wqn: *const CudaBuffer,
        wkn: *const CudaBuffer,
        kk: *const CudaBuffer,
        vv: *const CudaBuffer,
        pos: u32,
    ) void {
        const d = self.d;
        const shift = self.shiftAt(self.activeSlot(), pos);
        if (self.kv_format == .f32 and self.use_fused_attn_frontend) {
            const qkv = QwenQkvPush{
                .head_dim = d.head_dim,
                .eps = d.rms_eps,
                .rope_dim = d.rope_dim,
                .n_head = d.n_head,
                .n_kv_head = d.n_kv_head,
                .position = pos +% shift,
                .kv_offset = pos * d.kv_dim,
            };
            cmd.dispatch(
                &self.pipes.qwen_norm_rope_qkv,
                .{ d.n_head + 2 * d.n_kv_head, 1, 1 },
                .{ 256, 1, 1 },
                &.{ &self.qfull_buf, &self.k_buf, &self.v_buf, wqn, wkn, &self.inv_freq, &self.q_buf, &self.gate_buf, kk, vv },
                &qkv,
                @sizeOf(QwenQkvPush),
                d.head_dim * @sizeOf(f32),
            );
            return;
        }
        if (self.use_fused_attn_frontend_q8) {
            const qkv = QwenQkvQ8Push{ .head_dim = d.head_dim, .eps = d.rms_eps, .rope_dim = d.rope_dim, .n_head = d.n_head, .n_kv_head = d.n_kv_head, .position = pos, .shift = shift };
            cmd.dispatch(&self.pipes.qwen_norm_rope_qkv_q8, .{ d.n_head + 2 * d.n_kv_head, 1, 1 }, .{ 256, 1, 1 }, &.{ &self.qfull_buf, &self.k_buf, &self.v_buf, wqn, wkn, &self.inv_freq, &self.q_buf, &self.gate_buf, kk, vv }, &qkv, @sizeOf(QwenQkvQ8Push), d.head_dim * @sizeOf(f32));
            return;
        }

        const deint = DeintPush{ .head_dim = d.head_dim, .n_head = d.n_head };
        cmd.dispatch(&self.pipes.deinterleave, .{ ceilDiv(d.q_dim, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &self.qfull_buf, &self.q_buf, &self.gate_buf }, &deint, @sizeOf(DeintPush), 0);
        const rms_h = RmsPush{ .N = d.head_dim, .eps = d.rms_eps };
        cmd.dispatch(&self.pipes.rms_norm, .{ d.n_head, 1, 1 }, .{ 256, 1, 1 }, &.{ &self.q_buf, wqn, &self.q_buf }, &rms_h, @sizeOf(RmsPush), 0);
        cmd.dispatch(&self.pipes.rms_norm, .{ d.n_kv_head, 1, 1 }, .{ 256, 1, 1 }, &.{ &self.k_buf, wkn, &self.k_buf }, &rms_h, @sizeOf(RmsPush), 0);
        const rope_q = RopePush{ .stride = d.head_dim, .rope_dim = d.rope_dim, .n_heads = d.n_head, .position = pos +% shift, .freq_base_bits = 0, .attn_scale_bits = 0 };
        cmd.dispatch(&self.pipes.rope, .{ d.n_head, 1, 1 }, .{ 256, 1, 1 }, &.{ &self.q_buf, &self.q_buf, &self.inv_freq }, &rope_q, @sizeOf(RopePush), 0);
        const rope_k = RopePush{ .stride = d.head_dim, .rope_dim = d.rope_dim, .n_heads = d.n_kv_head, .position = pos +% shift, .freq_base_bits = 0, .attn_scale_bits = 0 };
        cmd.dispatch(&self.pipes.rope, .{ d.n_kv_head, 1, 1 }, .{ 256, 1, 1 }, &.{ &self.k_buf, &self.k_buf, &self.inv_freq }, &rope_k, @sizeOf(RopePush), 0);
        const kvw = KvWritePush{ .kv_dim = d.kv_dim, .dst_offset = pos * d.kv_dim };
        cmd.dispatch(&self.pipes.kv_cache_write, .{ ceilDiv(d.kv_dim, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &self.k_buf, kk, &self.v_buf, vv }, &kvw, @sizeOf(KvWritePush), 0);
    }

    // ---- per-block builders -------------------------------------------------

    /// Qwen4's slot rows: attention for the rows whose indexer selects in one
    /// workgroup (State.qsaRowSelects), with one launch per step for all of
    /// them where decode's path takes one per row. Each row's front-end is
    /// decode's, on its own slot; then the indexer (qsaRowsDispatch) and split
    /// attention over each row's key list (attention_split_list_rows and
    /// attention_split_combine_rows), each row on its own slot's cache with
    /// decode's kernel bodies and split. Returns the rows it took, a bit per
    /// row; the caller runs the others after these, one by one, as decode
    /// does: rows that select nothing or split their selection, and a slot's
    /// second row, which must see the first's key. ZINC_QSA_ROWS=0 takes none.
    /// Every row's attention front-end in one launch, each at its position on
    /// its slot's cache (qwen_norm_rope_qkv(_q8)_rows), where decode fuses it:
    /// the F32 cache's fused front-end, or the Q8 one's. A slot's rows have
    /// different positions, so the K and V writes are disjoint, and a row's
    /// attention reads no key past its own position. Returns false, launching
    /// nothing, where each row's front-end stays decode's.
    fn q4RowsFrontend(self: *ForwardCuda, cmd: *command.CudaCommand, L: u32, b: *BatchScratch, wqn: *const CudaBuffer, wkn: *const CudaBuffer) bool {
        const d = self.d;
        const s = self.q4_slots.?;
        const rows = self.q4_rows;
        const f32_front = self.kv_format == .f32 and self.use_fused_attn_frontend;
        if (!self.use_qkv_rows or rows.len > qwen4_cuda.slot_rows_max or !(f32_front or self.use_fused_attn_frontend_q8)) return false;
        const kv_stride = self.kv_format.bytes(s.stride, d.kv_dim) catch return false;
        if (kv_stride > std.math.maxInt(u32)) return false;
        var t: qwen4_cuda.SlotRows = .{};
        for (rows, 0..) |row, r| t.add(@intCast(r), row.slot, row.pos, self.shiftAt(row.slot, row.pos));
        const grid = [3]u32{ d.n_head + 2 * d.n_kv_head, t.n, 1 };
        const bufs = [_]*const CudaBuffer{ &b.qfull, &b.k, &b.v, wqn, wkn, &self.inv_freq, &b.q, &b.attn_gate, &s.kv_k[L], &s.kv_v[L] };
        if (f32_front) {
            const p = QwenQkvRowsPush{
                .pc = .{ .head_dim = d.head_dim, .eps = d.rms_eps, .rope_dim = d.rope_dim, .n_head = d.n_head, .n_kv_head = d.n_kv_head, .position = 0, .kv_offset = 0 },
                .kv_stride = @intCast(kv_stride),
                .t = t,
            };
            cmd.dispatch(&self.pipes.qwen_norm_rope_qkv_rows, grid, .{ 256, 1, 1 }, &bufs, &p, @sizeOf(QwenQkvRowsPush), d.head_dim * @sizeOf(f32));
        } else {
            const p = QwenQkvQ8RowsPush{
                .pc = .{ .head_dim = d.head_dim, .eps = d.rms_eps, .rope_dim = d.rope_dim, .n_head = d.n_head, .n_kv_head = d.n_kv_head, .position = 0 },
                .kv_stride = @intCast(kv_stride),
                .t = t,
            };
            cmd.dispatch(&self.pipes.qwen_norm_rope_qkv_q8_rows, grid, .{ 256, 1, 1 }, &bufs, &p, @sizeOf(QwenQkvQ8RowsPush), d.head_dim * @sizeOf(f32));
        }
        return true;
    }

    fn q4RowsAttention(self: *ForwardCuda, cmd: *command.CudaCommand, L: u32, b: *BatchScratch, wqn: *const CudaBuffer, wkn: *const CudaBuffer, front_done: bool, gate: ?*const CudaBuffer) u32 {
        const d = self.d;
        const s = self.q4_slots.?;
        const st = &self.q4.?;
        const qsa = if (st.qsa) |*q| q else return 0;
        const rows = self.q4_rows;
        const B: u32 = @intCast(rows.len);
        if (!self.use_qsa_rows or self.capturing or s.attn_rows.size == 0 or B > verify_attn_max_rows or !st.qsaRowsFit(B)) return 0;
        var t: qwen4_cuda.SlotRows = .{};
        var seen: u32 = 0;
        for (rows, 0..) |row, r| {
            // A later row on a slot attends over the keys of the rows before
            // it. With the front-end done for all rows they are there, or are
            // stored below for all rows first; else the one-row path writes
            // them after this launch.
            const bit = @as(u32, 1) << @intCast(row.slot);
            const first = front_done or seen & bit == 0;
            seen |= bit;
            if (!first or !st.qsaRowSelects(L, row.pos)) continue;
            t.add(@intCast(r), row.slot, row.pos, self.shiftAt(row.slot, row.pos));
        }
        if (t.n == 0) return 0;
        const kv_stride = self.kv_format.bytes(s.stride, d.kv_dim) catch return 0;
        if (kv_stride > std.math.maxInt(u32)) return 0;
        var taken: u32 = 0;
        for (t.row[0..t.n]) |r| {
            taken |= @as(u32, 1) << @intCast(r);
            if (front_done) continue;
            self.selectQ4Slot(rows[r].slot);
            const v = &self.q4_row_views[r];
            v.swapDecodeScratch(self);
            self.attentionFrontendDispatch(cmd, wqn, wkn, &self.kv_k[L], &self.kv_v[L], rows[r].pos);
            v.swapDecodeScratch(self);
        }
        st.qsaRowsDispatch(self, cmd, L, &b.norm, B, &t, &s.qsa_raw[L], &s.qsa_pooled[L], s.raw_stride * qsa.dim, s.stride / qsa.kpool * qsa.dim, &self.inv_freq, d.rope_dim);
        // Decode's split over a key list: maxKeys keys, whatever the row.
        const keys = qsa.maxKeys();
        const splits = attnSplits(keys);
        const sp = AttnSplitRowsPush{
            .a = .{ .head_dim = d.head_dim, .n_heads = d.n_head, .n_kv_heads = d.n_kv_head, .seq_len = 0, .attn_scale_bits = 0, .sink_offset = L * d.n_head, .chunk = ceilDiv(keys, splits), .splits = splits, .list_stride = qsa.listStride() },
            .kv_stride = @intCast(kv_stride),
            .t = t,
        };
        cmd.dispatch(&self.pipes.attention_split_list_rows, .{ d.n_kv_head, splits, t.n }, .{ 256, 1, 1 }, &.{ &b.q, &s.kv_k[L], &s.kv_v[L], &qsa.list, &s.attn_rows }, &sp, @sizeOf(AttnSplitRowsPush), 0);
        if (gate) |g| {
            cmd.dispatch(&self.pipes.attention_split_combine_rows_gate, .{ d.n_head, t.n, 1 }, .{ 256, 1, 1 }, &.{ &s.attn_rows, &self.sinks, g, &b.attn_out }, &sp, @sizeOf(AttnSplitRowsPush), 0);
        } else {
            cmd.dispatch(&self.pipes.attention_split_combine_rows, .{ d.n_head, t.n, 1 }, .{ 256, 1, 1 }, &.{ &s.attn_rows, &self.sinks, &b.attn_out }, &sp, @sizeOf(AttnSplitRowsPush), 0);
        }
        return taken;
    }

    /// Qwen4's slot rows not in `taken` whose attention reads every key (the
    /// layer's indexer selects nothing at their position, or it has none):
    /// attentionDecodeCore's work for them in one launch per step. For layer
    /// `L`, the indexer's keys of all of them (the K projection over the
    /// pass's rows with decode's arithmetic, qwen4_qsa_store_keys_rows and
    /// _pool_rows); then decode's attention for each at its own position on
    /// its own slot's cache: split attention and combine
    /// (attention_split_dense_rows, attention_split_combine_dense_rows) for
    /// rows of attn_split_min_keys keys or more, each split as decode splits
    /// it, and naive_attention_rows for the others. The front-end must have
    /// run for every row (q4RowsFrontend), so a slot's later row finds the
    /// keys of the rows before it. Returns the rows it took.
    fn q4RowsDense(self: *ForwardCuda, cmd: *command.CudaCommand, L: u32, b: *BatchScratch, taken_before: u32, gate: ?*const CudaBuffer) u32 {
        const d = self.d;
        const s = self.q4_slots.?;
        const st = &self.q4.?;
        const rows = self.q4_rows;
        const B: u32 = @intCast(rows.len);
        if (!self.use_dense_rows or self.capturing or s.attn_rows.size == 0 or self.attn_split.size == 0 or B > verify_attn_max_rows) return 0;
        const indexed = st.qsaIndexes(L);
        if (indexed and !st.qsaRowsFit(B)) return 0;
        var all: qwen4_cuda.SlotRows = .{};
        var split: qwen4_cuda.SlotRows = .{};
        var naive: qwen4_cuda.SlotRows = .{};
        var stride: u32 = 0;
        var most: u32 = 0;
        for (rows, 0..) |row, r| {
            if (taken_before & (@as(u32, 1) << @intCast(r)) != 0) continue;
            const keys = row.pos + 1;
            if (indexed and keys > st.qsa.?.firstSparse()) continue;
            all.add(@intCast(r), row.slot, row.pos, self.shiftAt(row.slot, row.pos));
            if (keys >= attn_split_min_keys) {
                split.add(@intCast(r), row.slot, row.pos, 0);
                stride = @max(stride, attnSplits(keys));
            } else {
                naive.add(@intCast(r), row.slot, row.pos, 0);
                most = @max(most, keys);
            }
        }
        if (all.n == 0) return 0;
        const kv_stride = self.kv_format.bytes(s.stride, d.kv_dim) catch return 0;
        if (kv_stride > std.math.maxInt(u32)) return 0;
        if (indexed) {
            // qsaDispatch's work for a token before the indexer selects: its
            // key into the slot's raw keys, and the pooled block it completes.
            const qsa = &st.qsa.?;
            st.qsaRowsKeysDispatch(self, cmd, L, &b.norm, B, &all, &s.qsa_raw[L], &s.qsa_pooled[L], s.raw_stride * qsa.dim, s.stride / qsa.kpool * qsa.dim, &self.inv_freq, d.rope_dim);
        }
        if (split.n != 0) {
            // Each entry's own split (zinc_attention_split_row's row path with
            // decode's split size and cap); `splits` is the partials' stride.
            const sp = AttnSplitRowsPush{
                .a = .{ .head_dim = d.head_dim, .n_heads = d.n_head, .n_kv_heads = d.n_kv_head, .seq_len = 0, .attn_scale_bits = 0, .sink_offset = L * d.n_head, .chunk = 0, .splits = stride, .row_block_keys = attn_split_block_keys, .row_max_splits = attn_max_splits },
                .kv_stride = @intCast(kv_stride),
                .t = split,
            };
            cmd.dispatch(&self.pipes.attention_split_dense_rows, .{ d.n_kv_head, stride, split.n }, .{ 256, 1, 1 }, &.{ &b.q, &s.kv_k[L], &s.kv_v[L], &s.attn_rows }, &sp, @sizeOf(AttnSplitRowsPush), 0);
            if (gate) |g| {
                cmd.dispatch(&self.pipes.attention_split_combine_dense_rows_gate, .{ d.n_head, split.n, 1 }, .{ 256, 1, 1 }, &.{ &s.attn_rows, &self.sinks, g, &b.attn_out }, &sp, @sizeOf(AttnSplitRowsPush), 0);
            } else {
                cmd.dispatch(&self.pipes.attention_split_combine_dense_rows, .{ d.n_head, split.n, 1 }, .{ 256, 1, 1 }, &.{ &s.attn_rows, &self.sinks, &b.attn_out }, &sp, @sizeOf(AttnSplitRowsPush), 0);
            }
        }
        if (naive.n != 0) {
            const np = AttnRowsPush{
                .a = .{ .head_dim = d.head_dim, .n_heads = d.n_head, .n_kv_heads = d.n_kv_head, .seq_len = 0, .attn_scale_bits = 0, .sink_offset = L * d.n_head },
                .kv_stride = @intCast(kv_stride),
                .t = naive,
            };
            if (gate) |g| {
                cmd.dispatch(&self.pipes.naive_attention_rows_gate, .{ d.n_head, naive.n, 1 }, .{ 256, 1, 1 }, &.{ &b.q, &s.kv_k[L], &s.kv_v[L], &self.sinks, g, &b.attn_out }, &np, @sizeOf(AttnRowsPush), most * 4);
            } else {
                cmd.dispatch(&self.pipes.naive_attention_rows, .{ d.n_head, naive.n, 1 }, .{ 256, 1, 1 }, &.{ &b.q, &s.kv_k[L], &s.kv_v[L], &self.sinks, &b.attn_out }, &np, @sizeOf(AttnRowsPush), most * 4);
            }
        }
        var taken: u32 = 0;
        for (all.row[0..all.n]) |r| taken |= @as(u32, 1) << @intCast(r);
        return taken;
    }

    /// One token's attention at `pos` for layer `L`, on decode's one-row
    /// scratch: Q/K norm, RoPE and the K/V write (from qfull_buf, k_buf and
    /// v_buf), QSA's indexer and selection (from norm_buf), then attention
    /// into attn_out_buf, leaving the gate in gate_buf. Qwen4's slot rows run
    /// it once per row with those fields pointed at the row (`q4DecodeRows`),
    /// without the front-end (`front` false) where q4RowsFrontend ran it.
    /// With `gate`, a split attention's combine also multiplies attn_out_buf
    /// by sigmoid(gate), as sigmoid_mul would; returns whether it did. With
    /// `indexed`, the token's indexer and selection already ran before its
    /// projections (qsaDispatchScores), with that result.
    fn attentionDecodeCore(self: *ForwardCuda, cmd: *command.CudaCommand, L: u32, pos: u32, wqn: *const CudaBuffer, wkn: *const CudaBuffer, front: bool, gate: ?*const CudaBuffer, indexed: ?bool) bool {
        const d = self.d;
        if (front) self.attentionFrontendDispatch(cmd, wqn, wkn, &self.kv_k[L], &self.kv_v[L], pos);
        const qsa = indexed orelse (if (self.q4) |*state| state.qsaDispatch(self, cmd, L, &self.norm_buf, 1, pos, self.ropeAt(pos), false) else false);
        // attention: out → attn_out_buf
        const seq_len = pos + 1;
        const attn = AttnPush{ .head_dim = d.head_dim, .n_heads = d.n_head, .n_kv_heads = d.n_kv_head, .seq_len = seq_len, .attn_scale_bits = 0, .sink_offset = L * d.n_head };
        // Full score arrays stay below 32 KiB, including during graph capture.
        // Beyond that, online softmax keeps shared memory independent of ctx.
        const split_keys: u32 = if (qsa) self.q4.?.qsa.?.maxKeys() else seq_len;
        if (self.attn_split.size != 0 and !self.capturing and (qsa or split_keys >= attn_split_min_keys)) {
            const splits = attnSplits(split_keys);
            const sp = AttnSplitPush{ .head_dim = d.head_dim, .n_heads = d.n_head, .n_kv_heads = d.n_kv_head, .seq_len = seq_len, .attn_scale_bits = 0, .sink_offset = L * d.n_head, .chunk = ceilDiv(split_keys, splits), .splits = splits };
            if (qsa) {
                cmd.dispatch(&self.pipes.attention_split_list, .{ d.n_kv_head, splits, 1 }, .{ 256, 1, 1 }, &.{ &self.q_buf, &self.kv_k[L], &self.kv_v[L], &self.q4.?.qsa.?.list, &self.attn_split }, &sp, @sizeOf(AttnSplitPush), 0);
            } else {
                cmd.dispatch(&self.pipes.attention_split, .{ d.n_kv_head, splits, 1 }, .{ 256, 1, 1 }, &.{ &self.q_buf, &self.kv_k[L], &self.kv_v[L], &self.attn_split }, &sp, @sizeOf(AttnSplitPush), 0);
            }
            if (gate) |g| {
                cmd.dispatch(&self.pipes.attention_split_combine_gate, .{ d.n_head, 1, 1 }, .{ 256, 1, 1 }, &.{ &self.attn_split, &self.sinks, g, &self.attn_out_buf }, &sp, @sizeOf(AttnSplitPush), 0);
                return true;
            }
            cmd.dispatch(&self.pipes.attention_split_combine, .{ d.n_head, 1, 1 }, .{ 256, 1, 1 }, &.{ &self.attn_split, &self.sinks, &self.attn_out_buf }, &sp, @sizeOf(AttnSplitPush), 0);
        } else if (qsa) {
            const sel = &self.q4.?.qsa.?;
            cmd.dispatch(&self.pipes.naive_attention_list, .{ d.n_head, 1, 1 }, .{ 256, 1, 1 }, &.{ &self.q_buf, &self.kv_k[L], &self.kv_v[L], &self.sinks, &self.attn_out_buf, &sel.list }, &attn, @sizeOf(AttnPush), sel.maxKeys() * 8);
        } else if ((self.kv_format == .q8 and self.q4 == null and !self.long_q8) or seq_len > 8192) {
            cmd.dispatch(&self.pipes.attention_tiled, .{ d.n_head, 1, ceilDiv(d.head_dim, 256) }, .{ 256, 1, 1 }, &.{ &self.q_buf, &self.kv_k[L], &self.kv_v[L], &self.sinks, &self.attn_out_buf }, &attn, @sizeOf(AttnPush), 0);
        } else {
            // Too few keys to split, in either cache: the kernel
            // verifyRowsAttention runs, so MTP's verified tokens match plain
            // greedy decode (not with a hybrid's F32 cache, see there).
            const attn_smem: u32 = (if (self.capturing) @min(self.max_ctx, 8192) else seq_len) * 4;
            cmd.dispatch(&self.pipes.naive_attention, .{ d.n_head, 1, 1 }, .{ 256, 1, 1 }, &.{ &self.q_buf, &self.kv_k[L], &self.kv_v[L], &self.sinks, &self.attn_out_buf }, &attn, @sizeOf(AttnPush), attn_smem);
        }
        return false;
    }

    /// Decode attention for one row over `seq_len` keys of `k`/`v` split
    /// across workgroups (attention_split, then attention_split_combine into
    /// attn_out_buf), when the split scratch exists, no graph is being
    /// captured and there are at least attn_split_min_keys keys: the dispatches
    /// attentionDecodeCore records for a row without QSA or a fused gate.
    /// False records nothing, and the caller falls back as attentionDecodeCore
    /// does: under graph capture (opt-in on ROCm) to the kernels a replay
    /// can run at any length, tiled online softmax past 8,192 keys.
    fn splitDecodeAttention(self: *ForwardCuda, cmd: *command.CudaCommand, L: u32, k: *const CudaBuffer, v: *const CudaBuffer, seq_len: u32) bool {
        const d = self.d;
        if (self.attn_split.size == 0 or self.capturing or seq_len < attn_split_min_keys) return false;
        const splits = attnSplits(seq_len);
        const sp = AttnSplitPush{ .head_dim = d.head_dim, .n_heads = d.n_head, .n_kv_heads = d.n_kv_head, .seq_len = seq_len, .attn_scale_bits = 0, .sink_offset = L * d.n_head, .chunk = ceilDiv(seq_len, splits), .splits = splits };
        cmd.dispatch(&self.pipes.attention_split, .{ d.n_kv_head, splits, 1 }, .{ 256, 1, 1 }, &.{ &self.q_buf, k, v, &self.attn_split }, &sp, @sizeOf(AttnSplitPush), 0);
        cmd.dispatch(&self.pipes.attention_split_combine, .{ d.n_head, 1, 1 }, .{ 256, 1, 1 }, &.{ &self.attn_split, &self.sinks, &self.attn_out_buf }, &sp, @sizeOf(AttnSplitPush), 0);
        return true;
    }

    /// splitDecodeAttention for the rows of a batched slot step
    /// (attentionLayerBatchedDecode), each on its slot's cache with its own
    /// split, in launches of up to verify_attn_max_rows rows. Rows with too
    /// few keys to split take naive_attention, as decode does. False, with
    /// nothing launched, without split attention or under graph capture.
    fn slotRowsSplitAttention(self: *ForwardCuda, cmd: *command.CudaCommand, L: u32, db: *DecodeBatch, positions: []const u32, slots: []const u32) bool {
        const d = self.d;
        if (self.attn_split.size == 0 or self.capturing) return false;
        const kv_stride = self.kv_format.bytes(self.slot_ctx, d.kv_dim) catch return false;
        if (kv_stride > std.math.maxInt(u32)) return false;
        if (self.attn_split_rows.size == 0)
            self.attn_split_rows = buffer.createBuffer(self.ctx, @as(usize, verify_attn_max_rows) * self.attn_split.size) catch return false;
        var at: usize = 0;
        while (at < positions.len) : (at += verify_attn_max_rows) {
            const end = @min(positions.len, at + verify_attn_max_rows);
            var split: qwen4_cuda.SlotRows = .{};
            var naive: qwen4_cuda.SlotRows = .{};
            var stride: u32 = 0;
            var most: u32 = 0;
            for (positions[at..end], slots[at..end], at..) |pos, slot, row| {
                if (pos + 1 >= attn_split_min_keys) {
                    split.add(@intCast(row), slot, pos, 0);
                    stride = @max(stride, attnSplits(pos + 1));
                } else {
                    naive.add(@intCast(row), slot, pos, 0);
                    most = @max(most, pos + 1);
                }
            }
            if (split.n != 0) {
                const sp = AttnSplitRowsPush{
                    .a = .{ .head_dim = d.head_dim, .n_heads = d.n_head, .n_kv_heads = d.n_kv_head, .seq_len = 0, .attn_scale_bits = 0, .sink_offset = L * d.n_head, .chunk = 0, .splits = stride, .row_block_keys = attn_split_block_keys, .row_max_splits = attn_max_splits },
                    .kv_stride = @intCast(kv_stride),
                    .t = split,
                };
                cmd.dispatch(&self.pipes.attention_split_dense_rows, .{ d.n_kv_head, stride, split.n }, .{ 256, 1, 1 }, &.{ &db.q, &self.kv_k_slots.?[L], &self.kv_v_slots.?[L], &self.attn_split_rows }, &sp, @sizeOf(AttnSplitRowsPush), 0);
                cmd.dispatch(&self.pipes.attention_split_combine_dense_rows, .{ d.n_head, split.n, 1 }, .{ 256, 1, 1 }, &.{ &self.attn_split_rows, &self.sinks, &db.attn_out }, &sp, @sizeOf(AttnSplitRowsPush), 0);
            }
            if (naive.n != 0) {
                const np = AttnRowsPush{
                    .a = .{ .head_dim = d.head_dim, .n_heads = d.n_head, .n_kv_heads = d.n_kv_head, .seq_len = 0, .attn_scale_bits = 0, .sink_offset = L * d.n_head },
                    .kv_stride = @intCast(kv_stride),
                    .t = naive,
                };
                cmd.dispatch(&self.pipes.naive_attention_rows, .{ d.n_head, naive.n, 1 }, .{ 256, 1, 1 }, &.{ &db.q, &self.kv_k_slots.?[L], &self.kv_v_slots.?[L], &self.sinks, &db.attn_out }, &np, @sizeOf(AttnRowsPush), most * 4);
            }
        }
        return true;
    }

    fn attentionLayer(self: *ForwardCuda, L: u32, pos: u32) !void {
        const d = self.d;
        const ctx = self.ctx;
        const wq = self.layer(L, "attn_q.weight"); // packed [Q | gate], M = 2*q_dim
        const wk = self.layer(L, "attn_k.weight");
        const wv = self.layer(L, "attn_v.weight");
        const wqn = self.layer(L, "attn_q_norm.weight");
        const wkn = self.layer(L, "attn_k_norm.weight");
        const wo = self.layer(L, "attn_output.weight");

        var cmd = try command.beginCommand(ctx);
        const norm_q8_ready = self.blockInputDispatch(&cmd, L, "attn_norm.weight", .attn, &self.norm_buf, self.use_decode_q8_q4 and d.n_experts == 0 and wq.info.type_ == .q4_k);
        // Q+gate, K, V projections from norm_buf.
        // qwen35 packs the attention gate INTO attn_q: wq outputs 2*q_dim, laid out
        // per head as [Q(head_dim) | gate(head_dim)] interleaved across heads
        // ([Q0,g0,Q1,g1,...]). Project the full 2*q_dim, then deinterleave into
        // contiguous q_buf (the Q halves) and gate_buf (the gate halves).
        // Qwen4's Q8_0 Q, K and V in one launch: dmmv_multi4's Q8_0 rows are
        // dmmv_q8_0_fast's at 64 threads, the launch each would take alone
        // (dmmvDispatch), bit for bit.
        const qkv_multi = self.use_qkv_multi and self.q4 != null and !norm_q8_ready and wq.info.type_ == .q8_0 and
            wk.info.type_ == .q8_0 and wv.info.type_ == .q8_0 and d.n_embd % 32 == 0;
        // The token's QSA indexer reads only norm_buf: it launches beside the
        // projections, ahead of them (qsaDispatchEarly). Without that, a token
        // that selects key blocks in one workgroup runs its indexer first,
        // then that workgroup inside the projections' launch, beside their
        // rows (ZINC_QKV_SELECT=0 keeps the selection after them). The merged
        // launch follows only when the indexer reports it left the selection.
        // Never in a captured graph: the choice depends on the position.
        var indexed: ?bool = if (qkv_multi) self.q4.?.qsaDispatchEarly(self, &cmd, L, &self.norm_buf, 1, pos, self.ropeAt(pos), false) else null;
        var merged = false;
        if (indexed == null and qkv_multi and !self.capturing and self.q4.?.qkvSelects(L, pos)) {
            const r = self.q4.?.qsaDispatchScores(self, &cmd, L, &self.norm_buf, pos, self.ropeAt(pos));
            indexed = r.qsa;
            merged = r.deferred;
        }
        if (merged) {
            self.q4.?.qkvSelectDispatch(&cmd, pos, d.n_embd, .{ 2 * d.q_dim, d.kv_dim, d.kv_dim }, .{ &wq.gpu_buffer, &wk.gpu_buffer, &wv.gpu_buffer }, &self.norm_buf, .{ &self.qfull_buf, &self.k_buf, &self.v_buf });
        } else if (qkv_multi) {
            const mp = DmmvMultiPush{ .K = d.n_embd, .rows = .{ 2 * d.q_dim, d.kv_dim, d.kv_dim, 0 }, .types = .{ 0, 0, 0, 0 } };
            self.multi4Dispatch(&cmd, &mp, .{ &wq.gpu_buffer, &wk.gpu_buffer, &wv.gpu_buffer, &wv.gpu_buffer }, &self.norm_buf, .{ &self.qfull_buf, &self.k_buf, &self.v_buf, &self.v_buf });
        } else {
            self.dmmvPreparedQ8Dispatch(&cmd, wq, &self.norm_buf, &self.qfull_buf, 2 * d.q_dim, d.n_embd, 0, 0, norm_q8_ready);
            if (self.use_fused_q4_pairs and wk.info.type_ == .q4_k and wv.info.type_ == .q4_k) {
                self.dmmvQ4PairDispatch(&cmd, &wk.gpu_buffer, &wv.gpu_buffer, &self.norm_buf, &self.k_buf, &self.v_buf, d.kv_dim, d.kv_dim, d.n_embd, norm_q8_ready);
            } else {
                self.dmmvPreparedQ8Dispatch(&cmd, wk, &self.norm_buf, &self.k_buf, d.kv_dim, d.n_embd, 0, 0, norm_q8_ready);
                self.dmmvPreparedQ8Dispatch(&cmd, wv, &self.norm_buf, &self.v_buf, d.kv_dim, d.n_embd, 0, 0, norm_q8_ready);
            }
        }
        // gate: attn_out *= sigmoid(gate), in a split attention's combine
        // unless the O projection takes it quantized with the gate.
        const o_q8_ready = self.decodePreparedQ8Eligible(wo.info.type_, d.n_embd, d.q_dim);
        const gated = self.attentionDecodeCore(&cmd, L, pos, &wqn.gpu_buffer, &wkn.gpu_buffer, true, if (self.use_combine_gate and self.q4 != null and !o_q8_ready) &self.gate_buf else null, indexed);
        if (o_q8_ready) {
            const qp = QuantActPush{ .K = d.q_dim, .T = 1 };
            cmd.dispatch(&self.pipes.sigmoid_mul_quant_q8, .{ ceilDiv(d.q_dim, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &self.attn_out_buf, &self.gate_buf, &self.batch.?.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
            self.dmmvPreparedQ8Dispatch(&cmd, wo, &self.attn_out_buf, &self.hidden, d.n_embd, d.q_dim, 1, 0, true);
        } else {
            if (!gated) {
                const sm = SigmoidMulPush{ .N = d.q_dim };
                cmd.dispatch(&self.pipes.sigmoid_mul, .{ ceilDiv(d.q_dim, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &self.attn_out_buf, &self.gate_buf, &self.attn_out_buf }, &sm, @sizeOf(SigmoidMulPush), 0);
            }
            // O projection, accumulate into hidden
            self.dmmvDispatch(&cmd, wo, &self.attn_out_buf, &self.hidden, d.n_embd, d.q_dim, 1, 0);
        }
        self.blockOutputDispatch(&cmd);
        self.submit(cmd);
    }

    /// ssm_decode_fused, or its twin with non-temporal state stores (ZINC_SSM_NT).
    fn ssmFusedPipe(self: *ForwardCuda) *CudaPipeline {
        return if (self.use_ssm_nt) &self.pipes.ssm_decode_fused_nt else &self.pipes.ssm_decode_fused;
    }

    /// One token's SSM step for layer `L` in a single launch: conv1d over the
    /// conv ring, the delta-net update of the recurrent state, and the gated
    /// norm into `out`. Reads the projections `qkv`, `alpha`, `beta` and `z`.
    /// Decode runs it on its one-row scratch; Qwen4's slot rows run it once
    /// per row on that row's slot (`q4DecodeRows`).
    fn ssmDecodeFusedDispatch(self: *ForwardCuda, cmd: *command.CudaCommand, L: u32, qkv: *const CudaBuffer, alpha: *const CudaBuffer, beta: *const CudaBuffer, z: *const CudaBuffer, out: *const CudaBuffer) void {
        self.ssmDecodeFusedDispatchChain(cmd, L, qkv, alpha, beta, z, out, null);
    }

    /// ssmDecodeFusedDispatch, its blocks counting themselves done in `chain`
    /// (ssm_decode_fused_nt_sig, one count per group) when one is given.
    fn ssmDecodeFusedDispatchChain(self: *ForwardCuda, cmd: *command.CudaCommand, L: u32, qkv: *const CudaBuffer, alpha: *const CudaBuffer, beta: *const CudaBuffer, z: *const CudaBuffer, out: *const CudaBuffer, chain: ?*const CudaBuffer) void {
        const d = self.d;
        const wconv = self.layer(L, "ssm_conv1d.weight");
        const wdt = self.layer(L, "ssm_dt.bias");
        const wa = self.layer(L, "ssm_a");
        const wnorm = self.layer(L, "ssm_norm.weight");
        const fp = SsmDecodeFusedPush{
            .conv_channels = d.conv_channels,
            .d_conv = d.d_conv,
            .kernel_is_f16 = boolU32(wconv.info.type_ == .f16),
            .state_offset = self.conv_off[L],
            .dt_rank = d.dt_rank,
            .d_inner = d.d_inner,
            .d_state = d.d_state,
            .n_group = d.n_group,
            .ssm_a_is_f16 = boolU32(wa.info.type_ == .f16),
            .dt_bias_is_f16 = boolU32(wdt.info.type_ == .f16),
            .gn_flags = self.ssmFusedFlags(wnorm),
            .n_tok = 1,
        };
        if (chain) |c| {
            cmd.dispatch(&self.pipes.ssm_decode_fused_nt_sig, .{ d.n_group, 1, 1 }, .{ 512, 1, 1 }, &.{ qkv, &wconv.gpu_buffer, &self.ssm_conv_state[L], &wdt.gpu_buffer, alpha, beta, &wa.gpu_buffer, &self.ssm_state[L], z, &wnorm.gpu_buffer, out, c }, &fp, @sizeOf(SsmDecodeFusedPush), 0);
            return;
        }
        cmd.dispatch(self.ssmFusedPipe(), .{ d.n_group, 1, 1 }, .{ 512, 1, 1 }, &.{ qkv, &wconv.gpu_buffer, &self.ssm_conv_state[L], &wdt.gpu_buffer, alpha, beta, &wa.gpu_buffer, &self.ssm_state[L], z, &wnorm.gpu_buffer, out }, &fp, @sizeOf(SsmDecodeFusedPush), 0);
    }

    /// dmmv_multi4 of one token (grid: the rows of its push, block:
    /// dmmv_fast_block = 64 threads, as both call sites launch it). Early when
    /// the dispatch just before it on `cmd` was a token mixer's down/up
    /// launch whose up mix blocks count themselves done (chain_live; it
    /// writes `x`): dmmv_multi4_wait loads its first weight blocks, then
    /// waits for them. It writes nothing that launch touches. The same
    /// products in the same order either way.
    fn multi4Dispatch(self: *ForwardCuda, cmd: *command.CudaCommand, mp: *const DmmvMultiPush, w: [4]*const CudaBuffer, x: *const CudaBuffer, y: [4]*const CudaBuffer) void {
        const rows = mp.rows[0] + mp.rows[1] + mp.rows[2] + mp.rows[3];
        const live = self.chain_live;
        self.chain_live = null;
        if (comptime is_rocm) if (live) |l| if (l.cmd == @as(?*anyopaque, @ptrCast(cmd.handle)) and l.count == cmd.dispatch_count and l.out == x and !self.capturing) {
            const wp = DmmvMultiWaitPush{ .p = mp.*, .target = l.target };
            cmd.dispatchUnordered(&self.pipes.dmmv_multi4_wait, .{ rows, 1, 1 }, .{ dmmv_fast_block, 1, 1 }, &.{ w[0], w[1], w[2], w[3], x, y[0], y[1], y[2], y[3], &self.chain_buf }, &wp, @sizeOf(DmmvMultiWaitPush), 0);
            return;
        };
        cmd.dispatch(&self.pipes.dmmv_multi4, .{ rows, 1, 1 }, .{ dmmv_fast_block, 1, 1 }, &.{ w[0], w[1], w[2], w[3], x, y[0], y[1], y[2], y[3] }, mp, @sizeOf(DmmvMultiPush), 0);
    }

    /// ssmLayer's SSM step and out projection with the projection launched
    /// early (ZINC_EARLY_SSM_OUT): ssm_decode_fused_nt_sig counts each group's
    /// block done once its part of swiglu_buf is written, and
    /// dmmv_q8_0_dw_wait, launched without the packet barrier, loads its rows
    /// while the step runs and waits for those blocks (zinc_chain_wait in
    /// kernels.cu). The same kernel bodies on the same inputs, so the same
    /// words. False, recording nothing, unless the pair would be
    /// ssm_decode_fused_nt then dmmv_q8_0_dw (dmmvDispatch's Q8_0 choice).
    fn ssmEarlyOutDispatch(self: *ForwardCuda, cmd: *command.CudaCommand, L: u32, wout: *const LoadedTensor) bool {
        const d = self.d;
        if (comptime !is_rocm) return false;
        if (!self.use_early_ssm_out or self.capturing or !self.use_ssm_nt or self.q4 == null) return false;
        if (wout.info.type_ != .q8_0 or !self.use_q8_dw or d.d_inner % 64 != 0) return false;
        self.ssmDecodeFusedDispatchChain(cmd, L, &self.attn_out_buf, &self.router_buf, &self.down_buf, &self.gate_buf, &self.swiglu_buf, &self.chain_buf);
        const wp = DmmvWaitPush{ .p = .{ .M = d.n_embd, .K = d.d_inner, .acc_mode = 1 }, .target = self.chainTarget(d.n_group) };
        // Its blocks count themselves done for the FFN mixer's early launch
        // (use_plain_early_ffn_hc).
        const sig = self.use_plain_early_ffn_hc and self.plainEarlyHc();
        cmd.dispatchUnordered(if (sig) &self.pipes.dmmv_q8_0_dw_wait_sig else &self.pipes.dmmv_q8_0_dw_wait, .{ d.n_embd, 1, 1 }, .{ dmmv_fast_block, 1, 1 }, &.{ &wout.gpu_buffer, &self.swiglu_buf, &self.hidden, &self.chain_buf }, &wp, @sizeOf(DmmvWaitPush), 0);
        if (sig) self.chainLiveSet(cmd, d.n_embd, &self.hidden);
        return true;
    }

    /// Qwen4's slot rows: every row's SSM step for layer `L` in one launch
    /// (ssm_decode_fused_rows), each on its own slot's conv ring and
    /// recurrent state, advancing that slot's conv offset. The rows' slots
    /// must differ, since their steps run side by side; returns false, having
    /// recorded nothing, when they do not or ZINC_SSM_ROWS=0, and the caller
    /// runs the rows one by one.
    fn ssmRowsDispatch(self: *ForwardCuda, cmd: *command.CudaCommand, L: u32, b: *BatchScratch) bool {
        const d = self.d;
        const s = self.q4_slots.?;
        const rows = self.q4_rows;
        if (rows.len > ssm_rows_max or !self.use_ssm_rows) return false;
        if (comptime is_rocm and !is_level_zero) if (s.rings) |*rings| {
            self.ssmRingRowsDispatch(cmd, L, b, s, rings);
            return true;
        };
        var seen: u32 = 0;
        for (rows) |row| {
            const bit = @as(u32, 1) << @intCast(row.slot);
            if (seen & bit != 0) return false;
            seen |= bit;
        }
        const wconv = self.layer(L, "ssm_conv1d.weight");
        const wdt = self.layer(L, "ssm_dt.bias");
        const wa = self.layer(L, "ssm_a");
        const wnorm = self.layer(L, "ssm_norm.weight");
        var push = SsmDecodeRowsPush{
            .base = .{
                .conv_channels = d.conv_channels,
                .d_conv = d.d_conv,
                .kernel_is_f16 = boolU32(wconv.info.type_ == .f16),
                .state_offset = 0,
                .dt_rank = d.dt_rank,
                .d_inner = d.d_inner,
                .d_state = d.d_state,
                .n_group = d.n_group,
                .ssm_a_is_f16 = boolU32(wa.info.type_ == .f16),
                .dt_bias_is_f16 = boolU32(wdt.info.type_ == .f16),
                .gn_flags = self.gatedNormFlags(wnorm),
                .n_tok = 1,
            },
            .conv_stride = d.conv_state_len,
            .state_stride = d.ssm_state_len,
            .slot = @splat(0),
            .offset = @splat(0),
        };
        for (rows, 0..) |row, r| {
            // The active slot's offsets live in conv_off; the others' in the
            // slots' copy (selectQ4Slot swaps them).
            const off = if (row.slot == s.active) &self.conv_off[L] else &s.conv_off[@as(usize, row.slot) * s.layers + L];
            push.slot[r] = row.slot;
            push.offset[r] = off.*;
            off.* = (off.* + 1) % (d.d_conv - 1);
        }
        const B: u32 = @intCast(rows.len);
        // As decode runs each row (use_slot_ssm_nt): NT state stores, inputs
        // loaded ahead; early beside the input projections when they count
        // their blocks done (use_slot_early_ssm), and counting its own for
        // an early out projection (use_slot_early_ssm_out).
        if (comptime is_rocm and !is_level_zero) if (self.use_slot_ssm_nt and !self.capturing) {
            push.base.gn_flags = self.ssmFusedFlags(wnorm);
            const wait: ?u32 = if (self.use_slot_early_ssm) self.chainLiveNext(&b.qkv) else null;
            const sig = self.use_slot_early_ssm_out and self.slotChainProjKernel(self.layer(L, "ssm_out.weight"), d.n_embd, B) != null;
            const cp = SsmRowsChainPush{ .r = push, .target = wait orelse 0 };
            const pipe = if (wait != null)
                (if (sig) &self.pipes.ssm_decode_fused_rows_nt_wait_sig else &self.pipes.ssm_decode_fused_rows_nt_wait)
            else
                (if (sig) &self.pipes.ssm_decode_fused_rows_nt_sig else &self.pipes.ssm_decode_fused_rows_nt);
            const bufs = [_]*const CudaBuffer{ &b.qkv, &wconv.gpu_buffer, &s.ssm_conv[L], &wdt.gpu_buffer, &b.alpha, &b.beta, &wa.gpu_buffer, &s.ssm_state[L], &b.z, &wnorm.gpu_buffer, &b.ssm_gn, &self.chain_buf };
            if (wait != null)
                cmd.dispatchUnordered(pipe, .{ d.n_group, B, 1 }, .{ 512, 1, 1 }, &bufs, &cp, @sizeOf(SsmRowsChainPush), 0)
            else
                cmd.dispatch(pipe, .{ d.n_group, B, 1 }, .{ 512, 1, 1 }, &bufs, &cp, @sizeOf(SsmRowsChainPush), 0);
            if (sig) self.chainLiveSet(cmd, d.n_group * B, &b.ssm_gn);
            return true;
        };
        cmd.dispatch(&self.pipes.ssm_decode_fused_rows, .{ d.n_group, B, 1 }, .{ 512, 1, 1 }, &.{ &b.qkv, &wconv.gpu_buffer, &s.ssm_conv[L], &wdt.gpu_buffer, &b.alpha, &b.beta, &wa.gpu_buffer, &s.ssm_state[L], &b.z, &wnorm.gpu_buffer, &b.ssm_gn }, &push, @sizeOf(SsmDecodeRowsPush), 0);
        return true;
    }

    /// ssmRowsDispatch with the slots' state in rings by position
    /// (ssm_decode_slot_rows): one entry a slot, with all its rows of the pass.
    /// Early beside the input projections when they count their blocks done;
    /// it counts its own for the out projection.
    fn ssmRingRowsDispatch(self: *ForwardCuda, cmd: *command.CudaCommand, L: u32, b: *BatchScratch, s: *const Q4Slots, rings: *Q4SlotRings) void {
        const d = self.d;
        const wconv = self.layer(L, "ssm_conv1d.weight");
        const wdt = self.layer(L, "ssm_dt.bias");
        const wa = self.layer(L, "ssm_a");
        const wnorm = self.layer(L, "ssm_norm.weight");
        var push = SsmSlotRowsPush{
            .base = .{
                .conv_channels = d.conv_channels,
                .d_conv = d.d_conv,
                .kernel_is_f16 = boolU32(wconv.info.type_ == .f16),
                .state_offset = 0,
                .dt_rank = d.dt_rank,
                .d_inner = d.d_inner,
                .d_state = d.d_state,
                .n_group = d.n_group,
                .ssm_a_is_f16 = boolU32(wa.info.type_ == .f16),
                .dt_bias_is_f16 = boolU32(wdt.info.type_ == .f16),
                .gn_flags = self.ssmFusedFlags(wnorm),
                .n_tok = 0,
            },
            .state_stride = d.ssm_state_len,
        };
        const rows = self.q4_rows;
        var n: u32 = 0;
        var r: usize = 0;
        while (r < rows.len) : (n += 1) {
            const slot = rows[r].slot;
            var tokens: u32 = 1;
            while (r + tokens < rows.len and rows[r + tokens].slot == slot) tokens += 1;
            const at = @as(usize, slot) * s.layers + L;
            // The active slot's offsets live in conv_off; the others' in the
            // slots' copy (selectQ4Slot swaps them).
            const off = if (slot == s.active) self.conv_off[L] else s.conv_off[at];
            const step = rings.slot[slot].step(&rings.base[at], rows[r].pos, tokens, rings.order[L] + slot, off);
            push.slot[n] = slot;
            push.row[n] = @intCast(r);
            push.pos[n] = step.pos;
            push.flags[n] = step.flags();
            r += tokens;
        }
        const live: ?u32 = if (self.use_slot_early_ssm) self.chainLiveNext(&b.qkv) else null;
        push.target = live orelse self.chain_total;
        const bufs = [_]*const CudaBuffer{ &b.qkv, &wconv.gpu_buffer, &s.ssm_conv[L], &wdt.gpu_buffer, &b.alpha, &b.beta, &wa.gpu_buffer, &s.ssm_state[L], &b.z, &wnorm.gpu_buffer, &b.ssm_gn, &rings.conv[L], &rings.vec[L], &self.chain_buf };
        if (comptime !is_rocm or is_level_zero) return;
        if (live != null)
            cmd.dispatchUnordered(&self.pipes.ssm_decode_slot_rows, .{ d.n_group, n, 1 }, .{ 512, 1, 1 }, &bufs, &push, @sizeOf(SsmSlotRowsPush), 0)
        else
            cmd.dispatch(&self.pipes.ssm_decode_slot_rows, .{ d.n_group, n, 1 }, .{ 512, 1, 1 }, &bufs, &push, @sizeOf(SsmSlotRowsPush), 0);
        self.chainLiveSet(cmd, d.n_group * n, &b.ssm_gn);
    }

    fn ssmLayer(self: *ForwardCuda, L: u32) !void {
        const d = self.d;
        const ctx = self.ctx;
        const wqkv = self.layer(L, "attn_qkv.weight");
        const wz = self.layer(L, "attn_gate.weight");
        const walpha = self.layer(L, "ssm_alpha.weight");
        const wbeta = self.layer(L, "ssm_beta.weight");
        const wconv = self.layer(L, "ssm_conv1d.weight");
        const wdt = self.layer(L, "ssm_dt.bias");
        const wa = self.layer(L, "ssm_a");
        const wnorm = self.layer(L, "ssm_norm.weight");
        const wout = self.layer(L, "ssm_out.weight");

        var cmd = try command.beginCommand(ctx);
        const fused_q4_pair = self.use_fused_q4_pairs and wqkv.info.type_ == .q4_k and wz.info.type_ == .q4_k;
        const want_pair_q8 = fused_q4_pair and self.use_decode_q8_q4_pair and d.n_experts == 0;
        const want_individual_q8 = !fused_q4_pair and
            self.decodePreparedQ8Eligible(wqkv.info.type_, d.conv_channels, d.n_embd) and
            self.decodePreparedQ8Eligible(wz.info.type_, d.d_inner, d.n_embd);
        const norm_q8_ready = self.blockInputDispatch(&cmd, L, "attn_norm.weight", .attn, &self.norm_buf, want_pair_q8 or want_individual_q8);
        // Qwen4: qkv, z, alpha and beta in one launch.
        const multi_in = self.q4 != null and !fused_q4_pair and !want_individual_q8 and wqkv.info.type_ == .q8_0 and
            wz.info.type_ == .q8_0 and walpha.info.type_ == .bf16 and wbeta.info.type_ == .bf16 and d.n_embd % 32 == 0 and
            envFlag("ZINC_SSM_IN_MULTI", true);
        // qkv (conv_channels) and z-gate (d_inner)
        if (multi_in) {
            const mp = DmmvMultiPush{ .K = d.n_embd, .rows = .{ d.conv_channels, d.d_inner, d.dt_rank, d.dt_rank }, .types = .{ 0, 0, 1, 1 } };
            self.multi4Dispatch(&cmd, &mp, .{ &wqkv.gpu_buffer, &wz.gpu_buffer, &walpha.gpu_buffer, &wbeta.gpu_buffer }, &self.norm_buf, .{ &self.attn_out_buf, &self.gate_buf, &self.router_buf, &self.down_buf });
        } else if (fused_q4_pair) {
            self.dmmvQ4PairDispatch(&cmd, &wqkv.gpu_buffer, &wz.gpu_buffer, &self.norm_buf, &self.attn_out_buf, &self.gate_buf, d.conv_channels, d.d_inner, d.n_embd, norm_q8_ready);
        } else {
            self.dmmvPreparedQ8Dispatch(&cmd, wqkv, &self.norm_buf, &self.attn_out_buf, d.conv_channels, d.n_embd, 0, 0, norm_q8_ready);
            self.dmmvPreparedQ8Dispatch(&cmd, wz, &self.norm_buf, &self.gate_buf, d.d_inner, d.n_embd, 0, 0, norm_q8_ready);
        }
        // alpha, beta (dt_rank), unless dmmv_multi4 did them
        if (multi_in) {
            // done above
        } else if (self.use_fused_ssm_f32 and walpha.info.type_ == .f32 and wbeta.info.type_ == .f32) {
            const ab = DmmvPush{ .M = d.dt_rank, .K = d.n_embd };
            cmd.dispatch(&self.pipes.dmmv_f32_dual, .{ d.dt_rank, 1, 1 }, .{ 256, 1, 1 }, &.{ &walpha.gpu_buffer, &wbeta.gpu_buffer, &self.norm_buf, &self.router_buf, &self.down_buf }, &ab, @sizeOf(DmmvPush), 0);
        } else {
            self.dmmvDispatch(&cmd, walpha, &self.norm_buf, &self.router_buf, d.dt_rank, d.n_embd, 0, 0);
            self.dmmvDispatch(&cmd, wbeta, &self.norm_buf, &self.down_buf, d.dt_rank, d.n_embd, 0, 0);
        }
        // Qwen4: the convolution, the scan and the gated norm in one launch.
        if (self.ssmDecodeFusedOk(wout.info.type_)) {
            if (!self.ssmEarlyOutDispatch(&cmd, L, wout)) {
                self.ssmDecodeFusedDispatch(&cmd, L, &self.attn_out_buf, &self.router_buf, &self.down_buf, &self.gate_buf, &self.swiglu_buf);
                self.dmmvDispatch(&cmd, wout, &self.swiglu_buf, &self.hidden, d.n_embd, d.d_inner, 1, 0);
            }
        } else {
            // conv1d (+ SiLU) over the qkv stream → swiglu_buf (conv_out)
            const conv_prepared = is_rocm and self.use_decode_ssm_col_warp and
                d.d_state == d.head_v_dim and d.d_state <= 128 and (d.d_state & 31) == 0;
            if (conv_prepared) {
                const cp = ConvPreparePush{
                    .conv_channels = d.conv_channels,
                    .d_conv = d.d_conv,
                    .kernel_is_f16 = boolU32(wconv.info.type_ == .f16),
                    .state_offset = self.conv_off[L],
                    .dt_rank = d.dt_rank,
                    .d_inner = d.d_inner,
                    .d_state = d.d_state,
                    .n_group = d.n_group,
                    .ssm_a_is_f16 = boolU32(wa.info.type_ == .f16),
                    .dt_bias_is_f16 = boolU32(wdt.info.type_ == .f16),
                };
                cmd.dispatch(&self.pipes.ssm_conv1d_prepare, .{ @max(d.n_group, ceilDiv(d.d_inner, d.d_state)), 1, 1 }, .{ d.d_state, 1, 1 }, &.{ &self.attn_out_buf, &wconv.gpu_buffer, &self.ssm_conv_state[L], &self.swiglu_buf, &wdt.gpu_buffer, &self.router_buf, &self.down_buf, &wa.gpu_buffer }, &cp, @sizeOf(ConvPreparePush), 0);
            } else {
                const conv = ConvPush{ .conv_channels = d.conv_channels, .d_conv = d.d_conv, .kernel_is_f16 = boolU32(wconv.info.type_ == .f16), .state_offset = self.conv_off[L] };
                cmd.dispatch(&self.pipes.ssm_conv1d, .{ ceilDiv(d.conv_channels, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &self.attn_out_buf, &wconv.gpu_buffer, &self.ssm_conv_state[L], &self.swiglu_buf }, &conv, @sizeOf(ConvPush), 0);
            }
            // delta-net scan: conv_out + dt_bias + alpha + beta + ssm_a + state → attn_out_buf (delta_out)
            self.deltaNetDecodeDispatch(&cmd, wdt, wa, &self.ssm_state[L], conv_prepared);
            // gated norm: (delta_out, z) → swiglu_buf, or directly into the
            // packed activation consumed by the output projection.
            const gn_flags = self.gatedNormFlags(wnorm);
            const gn = GatedNormPush{ .d_inner = d.d_inner, .dt_rank = d.dt_rank, .head_v_dim = d.head_v_dim, .d_state = d.d_state, .flags = gn_flags };
            const out_q8_ready = (d.head_v_dim & 31) == 0 and self.decodePreparedQ8Eligible(wout.info.type_, d.n_embd, d.d_inner);
            if (out_q8_ready) {
                cmd.dispatch(&self.pipes.ssm_gated_norm_quant_q8, .{ d.dt_rank, 1, 1 }, .{ d.head_v_dim, 1, 1 }, &.{ &self.attn_out_buf, &self.gate_buf, &wnorm.gpu_buffer, &self.batch.?.act_q8 }, &gn, @sizeOf(GatedNormPush), 0);
                self.dmmvPreparedQ8Dispatch(&cmd, wout, &self.swiglu_buf, &self.hidden, d.n_embd, d.d_inner, 1, 0, true);
            } else {
                cmd.dispatch(&self.pipes.ssm_gated_norm, .{ d.dt_rank, 1, 1 }, .{ d.head_v_dim, 1, 1 }, &.{ &self.attn_out_buf, &self.gate_buf, &wnorm.gpu_buffer, &self.swiglu_buf }, &gn, @sizeOf(GatedNormPush), 0);
                // out projection, accumulate into hidden
                self.dmmvDispatch(&cmd, wout, &self.swiglu_buf, &self.hidden, d.n_embd, d.d_inner, 1, 0);
            }
        }
        self.blockOutputDispatch(&cmd);
        self.submit(cmd);

        // advance circular conv offset (host), AFTER this token's conv.
        self.conv_off[L] = (self.conv_off[L] + 1) % (d.d_conv - 1);
    }

    fn ffnBlock(self: *ForwardCuda, L: u32) !void {
        const d = self.d;
        const ctx = self.ctx;
        // qwen35 names the FFN norm `post_attention_norm.weight` (not ffn_norm).
        const wfn = self.layer(L, "post_attention_norm.weight");
        const wgate = self.layer(L, "ffn_gate.weight");
        const wup = self.layer(L, "ffn_up.weight");
        const wdown = self.layer(L, "ffn_down.weight");

        var cmd = try command.beginCommand(ctx);
        const ffn_q8 = self.use_fused_decode_ffn and self.use_decode_q8_ffn and
            wgate.info.type_ == .q4_k and wup.info.type_ == .q4_k and
            self.hasDecodeQ8Scratch() and (d.n_embd & 255) == 0;
        const norm_q8_ready = self.rmsNormDecodeDispatch(&cmd, &self.hidden, &wfn.gpu_buffer, &self.ffn_norm_buf, d.n_embd, ffn_q8);
        if (self.use_fused_decode_ffn and wgate.info.type_ == .q4_k and wup.info.type_ == .q4_k and (d.n_embd & 255) == 0) {
            const gu = DmmvPush{ .M = d.n_ff, .K = d.n_embd, .acc_mode = boolU32(self.use_decode_pair_reduce) };
            if (self.use_decode_q8_ffn and self.hasDecodeQ8Scratch()) {
                if (!norm_q8_ready) {
                    const qp = QuantActPush{ .K = d.n_embd, .T = 1 };
                    cmd.dispatch(&self.pipes.quantize_act_q8, .{ ceilDiv(d.n_embd, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &self.ffn_norm_buf, &self.batch.?.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
                }
                // The shared Q8 kernel uses acc_mode as its activation selector
                // (0 = SiLU, 1 = GELU for Gemma), not as a reduction toggle.
                // Qwen 3.5/3.6/3.8 FFNs are SwiGLU; passing the pair-reduction
                // policy here accidentally selected GEGLU on the default path.
                var gu_silu = gu;
                gu_silu.acc_mode = 0;
                cmd.dispatch(&self.pipes.dmmv_q4k_gate_up_swiglu_q8, .{ d.n_ff, 1, 1 }, .{ self.q8DecodeBlock(.q4_k), 1, 1 }, &.{ &wgate.gpu_buffer, &wup.gpu_buffer, &self.batch.?.act_q8, &self.swiglu_buf }, &gu_silu, @sizeOf(DmmvPush), 0);
            } else {
                cmd.dispatch(&self.pipes.dmmv_q4k_gate_up_swiglu, .{ d.n_ff, 1, 1 }, .{ dmmv_fast_block, 1, 1 }, &.{ &wgate.gpu_buffer, &wup.gpu_buffer, &self.ffn_norm_buf, &self.swiglu_buf }, &gu, @sizeOf(DmmvPush), 0);
            }
        } else {
            self.dmmvDispatch(&cmd, wgate, &self.ffn_norm_buf, &self.gate_buf, d.n_ff, d.n_embd, 0, 0);
            self.dmmvDispatch(&cmd, wup, &self.ffn_norm_buf, &self.up_buf, d.n_ff, d.n_embd, 0, 0);
            const sg = SwigluPush{ .N = d.n_ff };
            cmd.dispatch(&self.pipes.swiglu, .{ ceilDiv(d.n_ff, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &self.gate_buf, &self.up_buf, &self.swiglu_buf }, &sg, @sizeOf(SwigluPush), 0);
        }
        if (self.use_decode_q8_q6 and wdown.info.type_ == .q6_k and self.hasDecodeQ8Scratch() and (d.n_ff & 255) == 0) {
            const qp = QuantActPush{ .K = d.n_ff, .T = 1 };
            cmd.dispatch(&self.pipes.quantize_act_q8, .{ ceilDiv(d.n_ff, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &self.swiglu_buf, &self.batch.?.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
            const down = DmmvPush{ .M = d.n_embd, .K = d.n_ff, .acc_mode = 1 };
            cmd.dispatch(&self.pipes.dmmv_q6k_q8_fast, .{ d.n_embd, 1, 1 }, .{ 32, 1, 1 }, &.{ &wdown.gpu_buffer, &self.batch.?.act_q8, &self.hidden }, &down, @sizeOf(DmmvPush), 0);
        } else {
            self.dmmvDispatch(&cmd, wdown, &self.swiglu_buf, &self.hidden, d.n_embd, d.n_ff, 1, 0);
        }
        self.submit(cmd);
    }

    /// MoE FFN block (qwen2_moe / qwen36). Replaces the dense ffnBlock when
    /// n_experts>0. Steps: rms_norm → router logits → top-k softmax → for each of
    /// the k routed experts run its gate/up/SwiGLU/down (addressed by a byte slice
    /// into the stacked expert weight) into a slot-major down_buf → weighted
    /// accumulate into hidden → shared expert (sigmoid-gated) accumulate into
    /// hidden. The routed combine and shared expert both += into hidden, so the
    /// residual is already present (no separate add).
    /// The batched single-launch routed-expert kernel for a quant, or null if we
    /// only have the per-slot path. q4k/q5k serve gate/up (and q5k down); q6k
    /// serves the 4 Q6_K ffn_down layers of qwen36-35b-a3b. When every routed
    /// tensor has one, the whole MoE block runs async with no host readback.
    fn expertsPipe(self: *ForwardCuda, t: gguf.GGMLType) ?*CudaPipeline {
        return switch (t) {
            .q4_k => &self.pipes.dmmv_q4k_experts,
            .q5_k => &self.pipes.dmmv_q5k_experts,
            .q6_k => &self.pipes.dmmv_q6k_experts,
            .iq4_xs => &self.pipes.dmmv_iq4xs_experts,
            else => null,
        };
    }

    /// MoE decode is graph-capturable iff EVERY layer takes the batched async
    /// expert path — i.e. each layer's gate/up/down expert tensors all have a
    /// batched experts kernel (`expertsPipe != null`). Any layer that would fall
    /// to the per-slot path syncs + reads ids back to the host mid-block, which is
    /// illegal during stream capture. Mirrors the `batched_experts` predicate in
    /// `moeFfnBlock`, checked over all layers up front.
    fn moeGraphCapturable(self: *ForwardCuda) bool {
        var L: u32 = 0;
        while (L < self.d.n_layers) : (L += 1) {
            const wge = self.layer(L, "ffn_gate_exps.weight");
            const wue = self.layer(L, "ffn_up_exps.weight");
            const wde = self.layer(L, "ffn_down_exps.weight");
            if (self.expertsPipe(wge.info.type_) == null) return false;
            if (self.expertsPipe(wue.info.type_) == null) return false;
            if (self.expertsPipe(wde.info.type_) == null) return false;
        }
        return true;
    }

    fn moeFfnBlock(self: *ForwardCuda, L: u32) !void {
        const d = self.d;
        const ctx = self.ctx;
        const n_used = d.n_experts_used;
        const ef = d.n_ff; // expert_ff = intermediate_dim = 512
        const wrouter = self.layer(L, "ffn_gate_inp.weight"); // [hidden, n_experts] F32
        const wge = self.layer(L, "ffn_gate_exps.weight"); // stacked [hidden, ef, n_experts]
        const wue = self.layer(L, "ffn_up_exps.weight");
        const wde = self.layer(L, "ffn_down_exps.weight"); // stacked [ef, hidden, n_experts]

        // Per-expert byte strides into the stacked tensors (quant may vary per layer).
        const gate_slice = expertSliceBytes(wge.info.type_, ef, d.n_embd);
        const up_slice = expertSliceBytes(wue.info.type_, ef, d.n_embd);
        const down_slice = expertSliceBytes(wde.info.type_, d.n_embd, ef);
        // Fast batched path: one launch over all experts, ids read GPU-side, no
        // host readback (so the whole MoE block stays async — no boost-starving
        // per-layer drain). Engages whenever every routed tensor has a batched
        // experts kernel: gate/up in {q4k,q5k}, down in {q5k,q6k}. The catalog
        // 35b-a3b has 4 Q6_K-down + 1 Q5_K-gate/up layers that USED to fall to
        // the sync per-slot path; q6k/q5k experts kernels keep them async too.
        // Else (any unsupported quant) the per-slot host path (correct for any).
        const gate_pipe = self.expertsPipe(wge.info.type_);
        const up_pipe = self.expertsPipe(wue.info.type_);
        const down_pipe = self.expertsPipe(wde.info.type_);
        const fitq_layer = self.fitqLayer(L);
        const wave = !fitq_layer and self.moeWaveOk(L);
        // The wave and FITQ kernels also read the expert ids on the GPU.
        const batched_experts = fitq_layer or wave or (gate_pipe != null and up_pipe != null and down_pipe != null);
        const fused_router = (wave or fitq_layer) and self.moeFusedRouterOk(L);
        // The router and the gate/up in one launch (moe_router_gu_wave), in
        // the experts' command below.
        const router_gu = fused_router and wave and !self.expertsCached(L) and self.routerGuOk(L, wge.info.type_, wue.info.type_, wde.info.type_, n_used, ef);

        // --- Router: rms_norm → logits → top-k softmax. -----------------------
        {
            var cmd = try command.beginCommand(ctx);
            if (self.q4) |*state| {
                state.mixDispatch(self, &cmd, &state.one, 1, L, .ffn, &self.ffn_norm_buf, &self.hidden);
            } else {
                const wfn = self.layer(L, "post_attention_norm.weight");
                const rms = RmsPush{ .N = d.n_embd, .eps = d.rms_eps };
                cmd.dispatch(&self.pipes.rms_norm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &.{ &self.hidden, &wfn.gpu_buffer, &self.ffn_norm_buf }, &rms, @sizeOf(RmsPush), 0);
            }
            if (router_gu) {
                // Recorded with the gate/up below.
            } else if (fused_router) {
                const rp = RouterTopkPush{ .n_experts = d.n_experts, .K = d.n_embd, .k = n_used };
                self.routerTopkDispatch(&cmd, L, &self.ffn_norm_buf, &self.router_logits_buf, &self.router_out_buf, 1, &rp);
            } else {
                self.dmmvDispatch(&cmd, wrouter, &self.ffn_norm_buf, &self.router_logits_buf, d.n_experts, d.n_embd, 0, 0);
                const tk = TopkPush{ .n_experts = d.n_experts, .k = n_used };
                self.topkDispatch(&cmd, &tk);
            }
            if (batched_experts) {
                self.submit(cmd); // async: experts read the ids GPU-side, no readback
            } else {
                cmd.commitAndWait(); // sync: the fallback host-gathers the ids next
                self.drainPending();
            }
        }

        // Fallback only: download the chosen expert ids for the per-slot path.
        if (!batched_experts) {
            buffer.download(ctx, &self.router_out_buf, std.mem.sliceAsBytes(self.host_router_ids[0..n_used]));
        }

        // Debug: dump router state for first decode step at specific layers
        if ((L == 0 or L == 3 or L == 39) and host_io.getenv("ZINC_MOE_DEBUG") != null and !self.capturing) {
            self.waitPending();
            var logits: [256]f32 = undefined;
            buffer.download(ctx, &self.router_logits_buf, std.mem.sliceAsBytes(logits[0..d.n_experts]));
            var router_out: [16]u32 = undefined;
            buffer.download(ctx, &self.router_out_buf, std.mem.sliceAsBytes(router_out[0 .. n_used * 2]));
            var max_logit: f32 = -1e30;
            var max_id: u32 = 0;
            for (0..d.n_experts) |i| {
                if (logits[i] > max_logit) {
                    max_logit = logits[i];
                    max_id = @intCast(i);
                }
            }
            log.info("MOE_DEBUG L{d}: max_logit={d:.4} at expert {d}, top-8 ids=[{d},{d},{d},{d},{d},{d},{d},{d}], weights=[{d:.4},{d:.4},{d:.4},{d:.4},{d:.4},{d:.4},{d:.4},{d:.4}]", .{
                L,                                          max_logit,                                  max_id,
                router_out[0],                              router_out[1],                              router_out[2],
                router_out[3],                              router_out[4],                              router_out[5],
                router_out[6],                              router_out[7],                              @as(f32, @bitCast(router_out[n_used])),
                @as(f32, @bitCast(router_out[n_used + 1])), @as(f32, @bitCast(router_out[n_used + 2])), @as(f32, @bitCast(router_out[n_used + 3])),
                @as(f32, @bitCast(router_out[n_used + 4])), @as(f32, @bitCast(router_out[n_used + 5])), @as(f32, @bitCast(router_out[n_used + 6])),
                @as(f32, @bitCast(router_out[n_used + 7])),
            });
        }

        // --- Routed experts → SwiGLU → down, slot-major into down_buf.
        var fitq_check = try self.fitqCheckBegin(L);
        {
            var cmd = try command.beginCommand(ctx);
            self.cacheExperts(&cmd, L, 1, &self.router_out_buf, false, null, 0);
            // Qwen4: one launch for the routed and shared experts' gate, up and
            // SwiGLU (and the shared gate scalar), one for their down
            // projections, routing weights and sigmoid gate, summed into hidden.
            if (fitq_layer) {
                self.fitqExpertsDispatch(&cmd, L, &self.ffn_norm_buf, &self.router_out_buf, &self.hidden, 0, 1, true);
            } else if (wave) experts: {
                const gp = ExpertsWavePush{ .M = ef, .K = d.n_embd, .slice_a = gate_slice, .slice_b = up_slice, .n_used = n_used, .sh_rows = ef };
                const wp = self.moeWavePipes(L);
                const sh_gate = &self.layer(L, "ffn_gate_shexp.weight").gpu_buffer;
                const sh_up = &self.layer(L, "ffn_up_shexp.weight").gpu_buffer;
                const sh_gi = &self.layer(L, "ffn_gate_inp_shexp.weight").gpu_buffer;
                const dp = ExpertsWavePush{ .M = d.n_embd, .K = ef, .slice_a = down_slice, .slice_b = 0, .n_used = n_used, .sh_rows = 1 };
                const sh_down = &self.layer(L, "ffn_down_shexp.weight").gpu_buffer;
                if (router_gu) {
                    const r_blocks = ceilDiv(d.n_experts, 8);
                    const gu_blocks = ceilDiv(n_used * ef + ef + 2, 8);
                    const with_down = self.use_router_gu_down and d.n_embd % 8 == 0;
                    const grid = r_blocks + gu_blocks + if (with_down) d.n_embd / 8 else 0;
                    const bf16 = L < self.router16.len and self.router16[L].size != 0;
                    const rw = if (bf16) &self.router16[L] else &wrouter.gpu_buffer;
                    const rg = RouterGuPush{
                        .r = .{ .n_experts = d.n_experts, .K = d.n_embd, .k = n_used },
                        .g = .{ .p = gp, .slice_down = down_slice },
                        .r_blocks = r_blocks,
                        .ticket_base = self.chainTickets(grid),
                        .done_target = self.chainTarget(1),
                    };
                    if (with_down) {
                        const rgd = RouterGuDownPush{ .f = rg, .d = dp, .gu_blocks = gu_blocks, .gu_target = self.chainTarget(gu_blocks) };
                        // Its down blocks count themselves done for the next
                        // mixer's early launch (plainEarlyHc).
                        if (bf16 and self.plainEarlyHc()) {
                            cmd.dispatch(&self.pipes.moe_router_gu_down_wave_bf16_sig, .{ grid, 1, 1 }, .{ 256, 1, 1 }, &.{ rw, &self.ffn_norm_buf, &self.router_logits_buf, &self.router_out_buf, &self.router_done_buf, &wge.gpu_buffer, &wue.gpu_buffer, &self.swiglu_buf, sh_gate, sh_up, sh_gi, &self.gate_scalar_buf, &wde.gpu_buffer, &self.hidden, sh_down, &self.chain_buf }, &rgd, @sizeOf(RouterGuDownPush), 0);
                            self.chainLiveSet(&cmd, d.n_embd / 8, &self.hidden);
                            break :experts;
                        }
                        cmd.dispatch(if (bf16) &self.pipes.moe_router_gu_down_wave_bf16 else &self.pipes.moe_router_gu_down_wave, .{ grid, 1, 1 }, .{ 256, 1, 1 }, &.{ rw, &self.ffn_norm_buf, &self.router_logits_buf, &self.router_out_buf, &self.router_done_buf, &wge.gpu_buffer, &wue.gpu_buffer, &self.swiglu_buf, sh_gate, sh_up, sh_gi, &self.gate_scalar_buf, &wde.gpu_buffer, &self.hidden, sh_down, &self.chain_buf }, &rgd, @sizeOf(RouterGuDownPush), 0);
                        // The launch above ran the down too.
                        break :experts;
                    }
                    cmd.dispatch(if (bf16) &self.pipes.moe_router_gu_wave_bf16 else &self.pipes.moe_router_gu_wave, .{ grid, 1, 1 }, .{ 256, 1, 1 }, &.{ rw, &self.ffn_norm_buf, &self.router_logits_buf, &self.router_out_buf, &self.router_done_buf, &wge.gpu_buffer, &wue.gpu_buffer, &self.swiglu_buf, sh_gate, sh_up, sh_gi, &self.gate_scalar_buf, &wde.gpu_buffer, &self.chain_buf }, &rg, @sizeOf(RouterGuPush), 0);
                } else if (self.use_down_warm and wge.info.type_ == .q4_k and wde.info.type_ == .q4_k) {
                    const wpush = ExpertsWaveWarmPush{ .p = gp, .slice_down = down_slice };
                    self.gateUpDispatch(&cmd, &self.pipes.dmmv_q4k_experts_gu_wave_warm, .{ ceilDiv(n_used * ef + ef + 2, 8), 1, 1 }, &.{ &wge.gpu_buffer, &wue.gpu_buffer, &self.ffn_norm_buf, &self.swiglu_buf, &self.router_out_buf, sh_gate, sh_up, sh_gi, &self.gate_scalar_buf, &wde.gpu_buffer }, &wpush, @sizeOf(ExpertsWaveWarmPush));
                } else {
                    self.gateUpDispatch(&cmd, wp.gu, .{ ceilDiv(n_used * ef + ef + 1, 8), 1, 1 }, &.{ &wge.gpu_buffer, &wue.gpu_buffer, &self.ffn_norm_buf, &self.swiglu_buf, &self.router_out_buf, sh_gate, sh_up, sh_gi, &self.gate_scalar_buf }, &gp, @sizeOf(ExpertsWavePush));
                }
                cmd.dispatch(wp.down, .{ ceilDiv(d.n_embd, 8), 1, 1 }, .{ 256, 1, 1 }, &.{ &wde.gpu_buffer, &self.swiglu_buf, &self.hidden, &self.router_out_buf, sh_down, &self.gate_scalar_buf }, &dp, @sizeOf(ExpertsWavePush), 0);
            } else if (batched_experts) {
                const nrows_gu = n_used * ef;
                const pg = ExpertsPush{ .M = ef, .K = d.n_embd, .slice = gate_slice, .x_stride = 0, .n_used = n_used };
                cmd.dispatch(gate_pipe.?, .{ nrows_gu, 1, 1 }, .{ 64, 1, 1 }, &.{ &wge.gpu_buffer, &self.ffn_norm_buf, &self.gate_buf, &self.router_out_buf }, &pg, @sizeOf(ExpertsPush), 0);
                const pu = ExpertsPush{ .M = ef, .K = d.n_embd, .slice = up_slice, .x_stride = 0, .n_used = n_used };
                cmd.dispatch(up_pipe.?, .{ nrows_gu, 1, 1 }, .{ 64, 1, 1 }, &.{ &wue.gpu_buffer, &self.ffn_norm_buf, &self.up_buf, &self.router_out_buf }, &pu, @sizeOf(ExpertsPush), 0);
                const sg = SwigluPush{ .N = nrows_gu };
                cmd.dispatch(&self.pipes.swiglu, .{ ceilDiv(nrows_gu, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &self.gate_buf, &self.up_buf, &self.swiglu_buf }, &sg, @sizeOf(SwigluPush), 0);
                const pd = ExpertsPush{ .M = d.n_embd, .K = ef, .slice = down_slice, .x_stride = ef, .n_used = n_used };
                cmd.dispatch(down_pipe.?, .{ n_used * d.n_embd, 1, 1 }, .{ 64, 1, 1 }, &.{ &wde.gpu_buffer, &self.swiglu_buf, &self.down_buf, &self.router_out_buf }, &pd, @sizeOf(ExpertsPush), 0);
            } else {
                if (!denseMatvecSupported(wge.info.type_) or !denseMatvecSupported(wue.info.type_) or !denseMatvecSupported(wde.info.type_))
                    return error.UnsupportedModel;
                const sg = SwigluPush{ .N = ef };
                var j: u32 = 0;
                while (j < n_used) : (j += 1) {
                    const id = self.host_router_ids[j];
                    self.dmmvDispatch(&cmd, wge, &self.ffn_norm_buf, &self.gate_buf, ef, d.n_embd, 0, id * gate_slice);
                    self.dmmvDispatch(&cmd, wue, &self.ffn_norm_buf, &self.up_buf, ef, d.n_embd, 0, id * up_slice);
                    cmd.dispatch(&self.pipes.swiglu, .{ ceilDiv(ef, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &self.gate_buf, &self.up_buf, &self.swiglu_buf }, &sg, @sizeOf(SwigluPush), 0);
                    const down_push = DmmvPush{ .M = d.n_embd, .K = ef, .acc_mode = 0, .a_offset = id * down_slice, .y_offset = j * d.n_embd * @sizeOf(f32) };
                    const didx = dmmvIdx(wde.info.type_);
                    if (didx < 4) {
                        cmd.dispatch(&self.pipes.dmmv_fast[didx], .{ d.n_embd, 1, 1 }, .{ dmmv_fast_block, 1, 1 }, &.{ &wde.gpu_buffer, &self.swiglu_buf, &self.down_buf }, &down_push, @sizeOf(DmmvPush), 0);
                    } else {
                        cmd.dispatch(&self.pipes.dmmv[didx], .{ d.n_embd, 1, 1 }, .{ 256, 1, 1 }, &.{ &wde.gpu_buffer, &self.swiglu_buf, &self.down_buf }, &down_push, @sizeOf(DmmvPush), 0);
                    }
                }
            }
            // weighted combine of the k slot outputs into hidden (the wave
            // and FITQ paths' last launch already did it).
            if (!wave and !fitq_layer) {
                const ma = MoeAccPush{ .N = d.n_embd, .n_used = n_used, .src_stride = d.n_embd };
                cmd.dispatch(&self.pipes.moe_weighted_acc, .{ ceilDiv(d.n_embd, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &self.hidden, &self.down_buf, &self.router_out_buf }, &ma, @sizeOf(MoeAccPush), 0);
            }
            self.submit(cmd);
        }

        if (fitq_check) |*c| try self.fitqCheckEnd(L, c);

        // --- Shared expert: gate/up/SwiGLU/down, scaled by sigmoid(gate logit).
        if (wave or fitq_layer) {
            var cmd = try command.beginCommand(ctx);
            self.blockOutputDispatch(&cmd);
            self.submit(cmd);
        } else {
            const wgs = self.layer(L, "ffn_gate_shexp.weight");
            const wus = self.layer(L, "ffn_up_shexp.weight");
            const wds = self.layer(L, "ffn_down_shexp.weight");
            const wgi = self.layer(L, "ffn_gate_inp_shexp.weight"); // [hidden, 1] F32
            const sf = d.shexp_ff;
            var cmd = try command.beginCommand(ctx);
            self.dmmvDispatch(&cmd, wgs, &self.ffn_norm_buf, &self.gate_buf, sf, d.n_embd, 0, 0);
            self.dmmvDispatch(&cmd, wus, &self.ffn_norm_buf, &self.up_buf, sf, d.n_embd, 0, 0);
            const sg = SwigluPush{ .N = sf };
            cmd.dispatch(&self.pipes.swiglu, .{ ceilDiv(sf, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &self.gate_buf, &self.up_buf, &self.swiglu_buf }, &sg, @sizeOf(SwigluPush), 0);
            // shared-expert gate scalar = W_gi · norm (1×hidden).
            self.dmmvDispatch(&cmd, wgi, &self.ffn_norm_buf, &self.gate_scalar_buf, 1, d.n_embd, 0, 0);
            // down → down_buf[0..hidden], then hidden += sigmoid(gate)*down.
            self.dmmvDispatch(&cmd, wds, &self.swiglu_buf, &self.down_buf, d.n_embd, sf, 0, 0);
            const ss = SigmoidAccPush{ .N = d.n_embd };
            cmd.dispatch(&self.pipes.sigmoid_scale_acc, .{ ceilDiv(d.n_embd, 64), 1, 1 }, .{ 64, 1, 1 }, &.{ &self.hidden, &self.down_buf, &self.gate_scalar_buf }, &ss, @sizeOf(SigmoidAccPush), 0);
            self.blockOutputDispatch(&cmd);
            self.submit(cmd); // async: deferred like the dense path
        }

        // Debug: dump hidden state norm after MoE FFN
        if ((L == 0 or L == 3 or L == 39) and host_io.getenv("ZINC_MOE_DEBUG") != null and !self.capturing) {
            self.waitPending();
            var hidden_sample: [8]f32 = undefined;
            buffer.download(ctx, &self.hidden, std.mem.sliceAsBytes(hidden_sample[0..8]));
            var gate_s: [1]f32 = undefined;
            buffer.download(ctx, &self.gate_scalar_buf, std.mem.sliceAsBytes(gate_s[0..1]));
            log.info("MOE_DEBUG L{d} post: hidden[0..3]=[{d:.4},{d:.4},{d:.4},{d:.4}] gate_s={d:.4} sig={d:.4}", .{
                L,
                hidden_sample[0],
                hidden_sample[1],
                hidden_sample[2],
                hidden_sample[3],
                gate_s[0],
                1.0 / (1.0 + @exp(-gate_s[0])),
            });
        }
    }

    // Public wrappers for the per-block builders (used by the v1 driver to run
    // and inspect one block type at a time).
    pub fn attentionLayerPub(self: *ForwardCuda, L: u32, pos: u32) !void {
        try self.attentionLayer(L, pos);
        self.waitPending(); // dump callers read hidden right after — make it sync
    }
    pub fn ssmLayerPub(self: *ForwardCuda, L: u32) !void {
        try self.settleSsmRollback();
        try self.ssmLayer(L);
        self.waitPending();
    }
    pub fn ffnBlockPub(self: *ForwardCuda, L: u32) !void {
        try self.ffnBlock(L);
        self.waitPending();
    }

    /// Async decode command ring. For the dense path (n_experts==0) each layer-op
    /// commits asynchronously and is stashed; the ops pipeline on the shared
    /// CUstream (the CPU never blocks per-op), then the tail's single
    /// commitAndWait drains the stream and `drainPending` frees the events. This
    /// removes the ~0.4 ms/op WSL2 CPU↔GPU sync round-trip (and the boost-
    /// starvation those idle gaps cause — see Effort 21 Cycles 7–8). MoE layers
    /// also pipeline now: only the per-layer router stays synchronous (it reads
    /// the chosen expert ids back to the host mid-block); the routed + shared
    /// expert commands defer like the dense path, so a MoE token drops from
    /// ~4 syncs/layer to 1 (the router) — recovering the starved GPU boost.
    fn submit(self: *ForwardCuda, cmd: command.CudaCommand) void {
        var c = cmd;
        if (self.capturing) {
            // Graph capture: the dispatches are already recorded onto the captured
            // stream. Don't record a completion event or sync — just free the
            // (unused) command handle; the single graph launch + its sync drains
            // all captured work at the end of the step.
            c.releaseCompleted();
            return;
        }
        if (self.lightweight_rocm_commands) {
            // cuda_dispatch has already enqueued each launch on the context's
            // ordered stream. Release the unused event now; the decode tail or
            // waitPending fence remains the sole synchronization point.
            c.releaseCompleted();
            return;
        }
        if (self.n_pending < self.pending.len) {
            c.commitAsync();
            self.pending[self.n_pending] = c;
            self.n_pending += 1;
        } else {
            c.commitAndWait();
        }
    }

    /// Free the stashed async commands. Safe once a later same-stream
    /// commitAndWait (the tail) has drained the stream — completion is guaranteed.
    fn drainPending(self: *ForwardCuda) void {
        var i: u32 = 0;
        while (i < self.n_pending) : (i += 1) self.pending[i].releaseCompleted();
        self.n_pending = 0;
    }

    /// Wait on + free the stashed async commands, for callers that read GPU
    /// results before any tail sync (the per-block Pub wrappers).
    fn waitPending(self: *ForwardCuda) void {
        if (self.lightweight_rocm_commands) {
            var fence = command.beginCommand(self.ctx) catch return;
            fence.commitAndWait();
            return;
        }
        var i: u32 = 0;
        while (i < self.n_pending) : (i += 1) self.pending[i].wait();
        self.n_pending = 0;
    }

    /// Download the current hidden state (for sanity checks).
    pub fn readHidden(self: *ForwardCuda, out: []f32) void {
        buffer.download(self.ctx, &self.hidden, std.mem.sliceAsBytes(out[0..self.d.n_embd]));
    }

    /// Download the top of the logits buffer (for top-k reporting).
    pub fn readLogits(self: *ForwardCuda, out: []f32) void {
        // The greedy head left pre-pass scores; score every row of the last
        // decode or prefill position (its normalized state is still in norm_buf).
        if (self.logits_stale) if (self.model.get("output.weight")) |head| {
            if (command.beginCommand(self.ctx)) |cmd_| {
                var cmd = cmd_;
                self.lmHeadDispatch(&cmd, &head.gpu_buffer, head.info.type_, false);
                cmd.commitAndWait();
                self.logits_stale = false;
            } else |_| {}
        };
        buffer.download(self.ctx, &self.logits_buf, std.mem.sliceAsBytes(out[0..@min(out.len, self.d.vocab)]));
    }

    // ---- helpers ------------------------------------------------------------

    fn hasDecodeQ8Scratch(self: *const ForwardCuda) bool {
        return self.batch != null and self.slot_decode_q8_allowed;
    }

    /// Decode-only normalization helper. When the next projection consumes the
    /// ROCm packed-Q8 activation, produce the normalized f32 row and that packed
    /// view together. Returns true when `batch.act_q8` is ready for immediate
    /// reuse by one or more same-input matvecs.
    fn rmsNormDecodeDispatch(
        self: *ForwardCuda,
        cmd: *command.CudaCommand,
        x: *const CudaBuffer,
        w: *const CudaBuffer,
        y: *const CudaBuffer,
        N: u32,
        want_q8: bool,
    ) bool {
        const fuse = self.use_rocm_rms_q8 and want_q8 and self.hasDecodeQ8Scratch() and (N & 255) == 0;
        if (fuse) {
            const rms_q8 = RmsQ8Push{ .N = N, .eps = self.d.rms_eps, .T = 1 };
            cmd.dispatch(&self.pipes.rms_norm_quant_q8, .{ 1, 1, 1 }, .{ 1024, 1, 1 }, &.{ x, w, y, &self.batch.?.act_q8 }, &rms_q8, @sizeOf(RmsQ8Push), 0);
        } else {
            const rms = RmsPush{ .N = N, .eps = self.d.rms_eps };
            cmd.dispatch(&self.pipes.rms_norm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &.{ x, w, y }, &rms, @sizeOf(RmsPush), 0);
        }
        return fuse;
    }

    /// Batched-prefill twin of `rmsNormDecodeDispatch`. One 1024-thread block
    /// owns each token, so all prompt rows remain independent while Q8 packing
    /// is folded into the normalization pass used by the first projection.
    fn rmsNormPrefillDispatch(
        self: *ForwardCuda,
        cmd: *command.CudaCommand,
        x: *const CudaBuffer,
        w: *const CudaBuffer,
        y: *const CudaBuffer,
        N: u32,
        T: u32,
        want_q8: bool,
    ) bool {
        const fuse = self.use_rocm_rms_q8 and want_q8 and self.batch != null and (N & 255) == 0;
        if (fuse) {
            const rms_q8 = RmsQ8Push{ .N = N, .eps = self.d.rms_eps, .T = T };
            cmd.dispatch(&self.pipes.rms_norm_quant_q8, .{ T, 1, 1 }, .{ 1024, 1, 1 }, &.{ x, w, y, &self.batch.?.act_q8 }, &rms_q8, @sizeOf(RmsQ8Push), 0);
        } else {
            const rms = RmsPush{ .N = N, .eps = self.d.rms_eps };
            cmd.dispatch(&self.pipes.rms_norm, .{ T, 1, 1 }, .{ 256, 1, 1 }, &.{ x, w, y }, &rms, @sizeOf(RmsPush), 0);
        }
        return fuse;
    }

    /// Whether a dense decode projection can consume the packed activation made
    /// by a preceding fused RMS kernel. Keeping this policy in one place lets
    /// same-input projection pairs pack once instead of each dispatcher launching
    /// its own identical quantizer.
    fn decodePreparedQ8Eligible(self: *ForwardCuda, type_: gguf.GGMLType, M: u32, K: u32) bool {
        if (self.d.n_experts != 0 or !self.hasDecodeQ8Scratch() or (K & 255) != 0) return false;
        return switch (type_) {
            .q4_k => self.use_decode_q8_q4,
            .q5_k => self.use_decode_q8_q5 and (M >= 4096 or self.q8_kv_arith),
            .q6_k => self.use_decode_q8_q6_proj and (M >= 4096 or self.q8_kv_arith),
            else => false,
        };
    }

    /// Match the verifier's accumulation tree for the Q8 cache path.
    fn q8DecodeBlock(self: *const ForwardCuda, kind: gguf.GGMLType) u32 {
        return if ((kind == .q4_k and self.q8_decode_v2_q4) or
            (kind == .q5_k and self.q8_decode_v2_q5)) 32 else dmmv_fast_block;
    }

    /// Matvec dispatch when a preceding fused RMS kernel has already packed the
    /// activation into `batch.act_q8`. Falls back to the ordinary dispatcher for
    /// unsupported quant/shape combinations.
    fn dmmvPreparedQ8Dispatch(
        self: *ForwardCuda,
        cmd: *command.CudaCommand,
        w: *const LoadedTensor,
        x: *const CudaBuffer,
        y: *const CudaBuffer,
        M: u32,
        K: u32,
        acc_mode: u32,
        a_offset: u32,
        q8_ready: bool,
    ) void {
        if (q8_ready and self.decodePreparedQ8Eligible(w.info.type_, M, K)) {
            const push = DmmvPush{ .M = M, .K = K, .acc_mode = acc_mode, .a_offset = a_offset };
            const pipe = switch (w.info.type_) {
                .q4_k => &self.pipes.dmmv_q4k_q8_fast,
                .q5_k => &self.pipes.dmmv_q5k_q8_fast,
                .q6_k => &self.pipes.dmmv_q6k_q8_fast,
                else => unreachable,
            };
            cmd.dispatch(pipe, .{ M, 1, 1 }, .{ self.q8DecodeBlock(w.info.type_), 1, 1 }, &.{ &w.gpu_buffer, &self.batch.?.act_q8, y }, &push, @sizeOf(DmmvPush), 0);
            return;
        }
        self.dmmvDispatch(cmd, w, x, y, M, K, acc_mode, a_offset);
    }

    fn layer(self: *ForwardCuda, L: u32, suffix: []const u8) *const LoadedTensor {
        return self.model.getLayer(L, suffix) orelse {
            log.err("missing tensor blk.{d}.{s}", .{ L, suffix });
            @panic("missing tensor");
        };
    }

    /// Dispatch the right DMMV kernel for `w`'s quant type: y[M] = W[M,K] · x.
    /// Quant types (idx < 4: q4k/q5k/q6k/q8_0) use the fast single-row variant at
    /// block=64; f32 (idx == 4) has no fast variant and keeps the base at block=256.
    fn dmmvDispatch(self: *ForwardCuda, cmd: *command.CudaCommand, w: *const LoadedTensor, x: *const CudaBuffer, y: *const CudaBuffer, M: u32, K: u32, acc_mode: u32, a_offset: u32) void {
        const push = DmmvPush{ .M = M, .K = K, .acc_mode = acc_mode, .a_offset = a_offset };
        if (w.info.type_ == .bf16) {
            cmd.dispatch(&self.pipes.dmmv_bf16, .{ M, 1, 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &push, @sizeOf(DmmvPush), 0);
            return;
        }
        const idx = dmmvIdx(w.info.type_);
        if (self.use_decode_q8_q4 and self.d.n_experts == 0 and idx == 0 and self.hasDecodeQ8Scratch() and (K & 255) == 0) {
            const qp = QuantActPush{ .K = K, .T = 1 };
            cmd.dispatch(&self.pipes.quantize_act_q8, .{ ceilDiv(K, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ x, &self.batch.?.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
            cmd.dispatch(&self.pipes.dmmv_q4k_q8_fast, .{ M, 1, 1 }, .{ self.q8DecodeBlock(w.info.type_), 1, 1 }, &.{ &w.gpu_buffer, &self.batch.?.act_q8, y }, &push, @sizeOf(DmmvPush), 0);
            return;
        }
        if (self.use_decode_q8_q6_proj and self.d.n_experts == 0 and idx == 2 and (M >= 4096 or self.q8_kv_arith) and self.hasDecodeQ8Scratch() and (K & 255) == 0) {
            const qp = QuantActPush{ .K = K, .T = 1 };
            cmd.dispatch(&self.pipes.quantize_act_q8, .{ ceilDiv(K, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ x, &self.batch.?.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
            cmd.dispatch(&self.pipes.dmmv_q6k_q8_fast, .{ M, 1, 1 }, .{ dmmv_fast_block, 1, 1 }, &.{ &w.gpu_buffer, &self.batch.?.act_q8, y }, &push, @sizeOf(DmmvPush), 0);
            return;
        }
        if (self.use_decode_q8_q5 and self.d.n_experts == 0 and idx == 1 and (M >= 4096 or self.q8_kv_arith) and self.hasDecodeQ8Scratch() and (K & 255) == 0) {
            const qp = QuantActPush{ .K = K, .T = 1 };
            cmd.dispatch(&self.pipes.quantize_act_q8, .{ ceilDiv(K, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ x, &self.batch.?.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
            cmd.dispatch(&self.pipes.dmmv_q5k_q8_fast, .{ M, 1, 1 }, .{ self.q8DecodeBlock(w.info.type_), 1, 1 }, &.{ &w.gpu_buffer, &self.batch.?.act_q8, y }, &push, @sizeOf(DmmvPush), 0);
            return;
        }
        if (idx < 4) {
            // Weights start 256-byte aligned (loader_cuda's weight_alignment),
            // so Q8_0 rows are 4-byte aligned when K % 64 == 0 and the offset is.
            const dw = idx == 3 and self.use_q8_dw and (self.q4 != null or is_level_zero) and K % 64 == 0 and a_offset % 4 == 0;
            const pipe = if (dw) &self.pipes.dmmv_q8_0_dw else &self.pipes.dmmv_fast[idx];
            cmd.dispatch(pipe, .{ M, 1, 1 }, .{ dmmv_fast_block, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &push, @sizeOf(DmmvPush), 0);
        } else {
            cmd.dispatch(&self.pipes.dmmv[idx], .{ M, 1, 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &push, @sizeOf(DmmvPush), 0);
        }
    }

    /// Decode matvec for helper modules (Qwen4 mixers and PLE): `y = W x`, or
    /// `y += W x` when `acc_mode` is 1. `a_offset` is a byte offset into W.
    pub fn matvecDispatch(self: *ForwardCuda, cmd: *command.CudaCommand, w: *const LoadedTensor, x: *const CudaBuffer, y: *const CudaBuffer, M: u32, K: u32, acc_mode: u32, a_offset: u32) void {
        self.dmmvDispatch(cmd, w, x, y, M, K, acc_mode, a_offset);
    }

    /// y = W·x over `T` token rows ([T, K] in, [T, M] out): the decode matvec
    /// for one token and the prefill GEMM for more. A BF16 weight (Qwen4 only)
    /// is widened to F32 for an SGEMM, or read directly for a few tokens.
    pub fn projDispatch(self: *ForwardCuda, cmd: *command.CudaCommand, w: *const LoadedTensor, x: *const CudaBuffer, y: *const CudaBuffer, M: u32, K: u32, T: u32) void {
        if (T == 1) return self.dmmvDispatch(cmd, w, x, y, M, K, 0, 0);
        self.gemmDispatchPrefill(cmd, w, x, y, M, K, T);
    }

    /// Whether a Qwen4 prefill up mix over `T` tokens may leave out its zeros
    /// for `acc` (see hidden_unzeroed). Only the batch `hidden` qualifies,
    /// and only when its next writer does not add to it: a layer mixer's
    /// out projection with ZINC_QWEN4_OUT_DIRECT (it overwrites; a KV-only
    /// pass never reaches it, so it keeps the zeros), or the FFN's fused
    /// combine on the grouped path, which takes it as +0, the value the
    /// zeros would have been. Any other path that adds to it zeroes it first
    /// (zeroHiddenIfUnset: the FITQ and verify-row MoE paths, the unfused
    /// combine, the out projection without ZINC_QWEN4_OUT_DIRECT), and a new
    /// accumulating writer must too. ROCm only, where it is measured;
    /// ZINC_QWEN4_ACC_SKIP=0 keeps the zeros.
    pub fn accSkippable(self: *ForwardCuda, acc: *const CudaBuffer, ffn: bool, L: u32, T: u32) bool {
        if (!is_rocm or is_level_zero or self.q4 == null or !envFlag("ZINC_QWEN4_ACC_SKIP", true)) return false;
        const b = if (self.batch) |*bb| bb else return false;
        if (acc.handle != b.hidden.handle) return false;
        if (!ffn) return !self.attn_kv_only and envFlag("ZINC_QWEN4_OUT_DIRECT", true);
        // moeFfnBlockBatched's grouped path with the fused combine.
        return qwenMoeBatchedOn() and self.moeBatchedSupported(L) and !self.fitqLayer(L) and
            T > moe_verify_max_t and self.d.n_embd % 4 == 0 and envFlag("ZINC_MOE_COMBINE_FUSED", true);
    }

    /// Zero the batch `hidden` for `T` tokens if an up mix left it unset
    /// (hidden_unzeroed) and the path about to add to it is not the one
    /// accSkippable expected.
    fn zeroHiddenIfUnset(self: *ForwardCuda, cmd: *command.CudaCommand, T: u32, b: *BatchScratch) void {
        if (!self.hidden_unzeroed) return;
        self.hidden_unzeroed = false;
        self.zeroDevice(cmd, &b.hidden, T * self.d.n_embd);
    }

    /// The batch's Q8 activation buffer, where a Qwen4 FFN up mix may store
    /// its `n_embd`-wide output as the MoE block's grouped experts would
    /// quantize it (act_q8_pre; it holds T * n_embd / 32 blocks). A block
    /// that takes another path leaves the copy unread. Null off ROCm or
    /// without routed experts.
    pub fn q8Activations(self: *ForwardCuda) ?*const CudaBuffer {
        if (!is_rocm or self.d.n_experts == 0) return null;
        const b = if (self.batch) |*b| b else return null;
        return &b.act_q8;
    }

    /// Where a Qwen4 grouped norm over `T` tokens may also write its F16 copy
    /// for the half-GEMM projections; null when those projections convert
    /// for themselves (decode, or no hipBLAS).
    pub fn halfActivations(self: *ForwardCuda, T: u32) ?*const CudaBuffer {
        if (!is_rocm or T < 2 or !self.use_cublas or T < self.cublas_min_t) return null;
        const b = if (self.batch) |*b| b else return null;
        return &b.act_f16;
    }

    /// Whether a prefill projection of `T` tokens through `w` [M, K] reads its
    /// input only from the batch `act_f16`: a hipBLAS GEMM on the weight's F16
    /// copy (`f16Weight`). Then the F32 input need not be written. Mirrors the
    /// routing of gemmDispatchPrefillImpl, and depends only on shapes and
    /// settings, never on what the weight cache holds.
    pub fn projReadsAct16Only(self: *ForwardCuda, w: *const LoadedTensor, M: u32, K: u32, T: u32) bool {
        // Up to 27 tokens may take the speculative-verifier matvecs instead.
        if (!is_rocm or !self.use_cublas or T < self.cublas_min_t or T <= 27 or self.batch == null) return false;
        switch (w.info.type_) {
            .q8_0 => if (!self.use_cublas_q8) return false,
            .bf16 => if (!envFlag("ZINC_BF16_HGEMM", true)) return false,
            else => return false,
        }
        return self.f16WeightFits(w, M, K);
    }

    /// Whether `f16Weight` returns a copy of `w` [M, K]: a Q8_0 or BF16
    /// weight no larger than the batch's weight scratch. A shape check, so a
    /// path gated on it runs whatever VRAM is free.
    pub fn f16WeightFits(self: *const ForwardCuda, w: *const LoadedTensor, M: u32, K: u32) bool {
        if (w.info.type_ != .q8_0 and w.info.type_ != .bf16) return false;
        const b = if (self.batch) |*bb| bb else return false;
        return @as(usize, M) * K * @sizeOf(u16) <= b.w_f16.size;
    }

    /// The F16 copy of a Q8_0 or BF16 weight [M, K] that the hipBLAS and
    /// matrix-core prefill kernels read: the persistent cache's, made on first
    /// use while VRAM allows, otherwise the same conversion into the batch's
    /// weight scratch. Both hold the same values, so no result depends on
    /// free VRAM. Null exactly when `f16WeightFits` is false. The pointer is
    /// valid until the next call (a cache insertion may move it, and the next
    /// miss converts into the same scratch); kernels run in stream order, so
    /// one recorded before that call reads this copy.
    pub fn f16Weight(self: *ForwardCuda, cmd: *command.CudaCommand, w: *const LoadedTensor, M: u32, K: u32) ?*const CudaBuffer {
        if (!self.f16WeightFits(w, M, K)) return null;
        if (self.f16WeightHeld(cmd, w, M, K)) |held| return held;
        const b = &self.batch.?;
        self.f16Convert(cmd, w, M, K, &b.w_f16);
        return &b.w_f16;
    }

    /// The persistent cache's F16 copy of `w`, made now if VRAM allows; null
    /// when it has none and no room for one.
    fn f16WeightHeld(self: *ForwardCuda, cmd: *command.CudaCommand, w: *const LoadedTensor, M: u32, K: u32) ?*const CudaBuffer {
        const cache = if (self.w_f16_cache) |*c| c else return null;
        const key = @intFromPtr(w.gpu_buffer.handle);
        if (cache.getPtr(key)) |hit| return hit;
        const bytes = @as(usize, M) * K * @sizeOf(u16);
        if (!self.weightCacheRoom(bytes)) return null;
        cache.ensureUnusedCapacity(1) catch return null;
        const half = self.weightCacheBuffer(bytes) orelse return null;
        self.f16Convert(cmd, w, M, K, &half);
        cache.putAssumeCapacity(key, half);
        self.w_f16_cache_bytes += bytes;
        return cache.getPtr(key).?;
    }

    /// The F16 copies of two weights that one launch reads (f16WeightPair).
    pub const F16Pair = struct {
        a: CudaBuffer,
        b: CudaBuffer,
        /// `b` is a view of the batch's weight scratch, released by deinit.
        view: bool = false,

        pub fn deinit(self: *F16Pair) void {
            if (self.view) buffer.freeBuffer(&self.b);
        }
    };

    /// Where the second copy of a pair starts in the weight scratch.
    fn f16PairOffset(Ma: u32, Ka: u32) usize {
        return std.mem.alignForward(usize, @as(usize, Ma) * Ka * @sizeOf(u16), 256);
    }

    /// Whether the batch's weight scratch holds the F16 copies of both
    /// weights, a [Ma, Ka] and b [Mb, Kb]. A shape check, as f16WeightFits.
    pub fn f16WeightPairFits(self: *const ForwardCuda, a: *const LoadedTensor, Ma: u32, Ka: u32, b: *const LoadedTensor, Mb: u32, Kb: u32) bool {
        const batch = if (self.batch) |*bb| bb else return false;
        return self.f16WeightFits(a, Ma, Ka) and self.f16WeightFits(b, Mb, Kb) and
            f16PairOffset(Ma, Ka) + @as(usize, Mb) * Kb * @sizeOf(u16) <= batch.w_f16.size;
    }

    /// f16Weight for two weights that one launch reads: a copy that the cache
    /// neither holds nor has room for is converted into the batch's weight
    /// scratch, the second behind the first. Null when f16WeightPairFits is
    /// false. Valid until the next call of either; deinit after recording.
    pub fn f16WeightPair(self: *ForwardCuda, cmd: *command.CudaCommand, a: *const LoadedTensor, Ma: u32, Ka: u32, b: *const LoadedTensor, Mb: u32, Kb: u32) ?F16Pair {
        if (!self.f16WeightPairFits(a, Ma, Ka, b, Mb, Kb)) return null;
        const first = (self.f16Weight(cmd, a, Ma, Ka) orelse return null).*;
        if (self.f16WeightHeld(cmd, b, Mb, Kb)) |held| return .{ .a = first, .b = held.* };
        const second = buffer.aliasBuffer(&self.batch.?.w_f16, f16PairOffset(Ma, Ka), @as(usize, Mb) * Kb * @sizeOf(u16)) catch return null;
        self.f16Convert(cmd, b, Mb, Kb, &second);
        return .{ .a = first, .b = second, .view = true };
    }

    /// Whether the prefill weight cache may take `bytes` more: under its cap,
    /// with 512 MiB of device memory left beside them. A refusal for device
    /// memory sets buffer.weight_cache_refused.
    ///
    /// This is the bound that lets the cache grow last: everything a run needs
    /// is allocated at load first (KV caches, request slots and their prompt
    /// checkpoints, reserveRuntimeScratch's scratch), and the cache only takes
    /// what is then free, less 512 MiB. A refused insert converts that weight
    /// on each use instead, which changes no result. With 8 Q8 slots and their
    /// checkpoints on the R9700 it stopped at 3,348 MiB, against about 3.5 GiB
    /// without the checkpoints, with the same prefill time.
    fn weightCacheRoom(self: *ForwardCuda, bytes: usize) bool {
        if (self.w_f16_cache_bytes + bytes > self.w_f16_cache_cap) return false;
        const reserve: u64 = 512 * 1024 * 1024;
        if (shim.cuda_free_memory(self.ctx) >= @as(u64, bytes) + reserve) return true;
        self.noteWeightCacheFull();
        return false;
    }

    /// A device buffer for a weight-cache insert, or null, which counts as a
    /// refusal for device memory.
    fn weightCacheBuffer(self: *ForwardCuda, bytes: usize) ?CudaBuffer {
        return buffer.createCacheBuffer(self.ctx, bytes) catch {
            self.noteWeightCacheFull();
            return null;
        };
    }

    fn noteWeightCacheFull(self: *const ForwardCuda) void {
        if (buffer.weight_cache_refused) return;
        buffer.weight_cache_refused = true;
        log.info("F16 weight cache full at {d} MiB: device memory is short, so further weights convert on each use", .{self.w_f16_cache_bytes >> 20});
    }

    /// Free every prefill F16 weight copy so a device allocation can retry.
    /// A copy only saves converting its weight again, so no result changes.
    /// Call only between commands, holding no pointer from f16Weight or
    /// splitHalfWeight; this waits for queued work that may read the copies.
    /// @returns Whether anything was freed.
    fn evictWeightCache(self: *ForwardCuda) bool {
        const cache = if (self.w_f16_cache) |*c| c else return false;
        if (cache.count() == 0) return false;
        self.waitPending();
        log.warn("freeing {d} MiB of cached F16 weights for a device allocation", .{self.w_f16_cache_bytes >> 20});
        var it = cache.valueIterator();
        while (it.next()) |b| buffer.freeBuffer(b);
        cache.clearRetainingCapacity();
        self.w_f16_cache_bytes = 0;
        return true;
    }

    /// Whether this is the reduced-memory placement of a dense hybrid, which a
    /// card gets that its weights nearly fill (RocmWeightPlacement.choose):
    /// Qwen 3.8 27B on 16 GB.
    fn weightsFillCard(self: *const ForwardCuda) bool {
        return self.q4 == null and self.model.placement.host_embeddings;
    }

    /// Fit `host_chunk`: the batch and attention scratch of a prompt chunk,
    /// halved until runtime_headroom is left beside them (see
    /// reserveRuntimeScratch). These weights fill the card: without that rest
    /// hipBLASLt cannot load its kernels, and a prompt that had memory for its
    /// scratch alone read 31 tokens/s where it now reads 1,217 (Qwen 3.8 27B at
    /// 8,192 tokens on an RX 9070 XT). An allocation that finds no memory pushes
    /// a desktop's out of the card, so beside one the chunk starts from what is
    /// unused.
    fn reserveHostScratch(self: *ForwardCuda) !void {
        var guard: ?CudaBuffer = buffer.createBuffer(self.ctx, runtime_headroom) catch null;
        defer if (guard) |*g| buffer.freeBuffer(g);
        const card = cuda_device.loadedCardOf(self.ctx);
        var most = self.hostChunkLimit();
        if (card.hasDesktop()) while (most > 1 and try native_memory_estimate.hostChunkBytes(self.model.config, most) > card.unused) {
            most /= 2;
        };
        self.host_chunk = bounded_prefill.fit(self, most, ensureHostScratch) catch |err| {
            log.err("{d} context tokens leave no device memory to read a prompt: pass a smaller -c", .{self.max_ctx});
            return err;
        };
        log.info("Prompt chunks of {d} tokens fit beside the weights", .{self.host_chunk});
    }

    fn hostChunkLimit(self: *const ForwardCuda) u32 {
        return std.math.clamp(envU32("ZINC_PREFILL_CHUNK", rocm_memory_chunk), 1, @min(rocm_memory_chunk, self.max_ctx));
    }

    /// The scratch of a `T`-token chunk, or none of it.
    fn ensureHostScratch(self: *ForwardCuda, T: u32) !void {
        _ = try self.ensureBatch(T);
        errdefer self.freeBatch();
        const tiled = cublasDefaultOn() and self.d.head_dim % 4 == 0 and envFlag("ZINC_F32_ATTN_BLAS", true) and T >= envU32("ZINC_F32_ATTN_BLAS_MIN_T", 64);
        if (tiled and self.f32_attention == null) self.f32_attention = try self.allocF32AttentionScratch(T, 1024);
    }

    /// Tokens of a Qwen4 prompt chunk before it is fitted to device memory.
    pub fn requestedChunk(self: *const ForwardCuda) u32 {
        _ = self;
        return @max(@as(u32, 1), envU32("ZINC_PREFILL_CHUNK", qwen4_prefill_chunk));
    }

    /// Size Qwen4's runtime scratch before the first prefill, while the F16
    /// weight cache is still empty: afterwards it takes the device memory
    /// left, so the only device allocations after this are its inserts (see
    /// buffer.weight_cache_refused). The bounded-prefill chunk is fitted here
    /// once, so a later request cannot get a smaller one and move the chunk
    /// boundaries. The scratch is sized from the chunk, the verify width and
    /// the sampler: the batch with Qwen4's mixer and QSA scratch, the BLAS
    /// attention and verify rows, FITQ, the embedding gather, the prompt
    /// checkpoint and sampling. One that cannot be made now stays lazy.
    /// The server calls this once its MTP state is made, so a context whose
    /// required scratch does not fit stops the load, not the first request.
    pub fn reserveRuntimeScratch(self: *ForwardCuda) !void {
        if (self.q4 == null or self.q4_chunk != 0) return;
        const requested = self.requestedChunk();
        const free_mib = shim.cuda_free_memory(self.ctx) / (1024 * 1024);
        const required = self.q4.?.sparseAttentionRequired();
        // hipBLASLt loads a GEMM's code object at its first call and, with no
        // device memory left, retries the load on every call (0.2 s each on the
        // R9700). Holding this guard until the reserve returns keeps the fit
        // and the soft items below from taking the last runtime_headroom bytes.
        var guard: ?CudaBuffer = buffer.createBuffer(self.ctx, runtime_headroom) catch |err| blk: {
            if (required) {
                logSparseScratchDoesNotFit(&self.q4.?, self.max_ctx, free_mib);
                return err;
            }
            break :blk null;
        };
        defer if (guard) |*g| buffer.freeBuffer(g);
        const chunk = bounded_prefill.fit(self, requested, ensureBatch) catch |err| {
            if (required) logSparseScratchDoesNotFit(&self.q4.?, self.max_ctx, free_mib);
            return err;
        };
        std.debug.assert(!required or self.q4.?.sparseAttentionReady());
        self.q4_chunk = chunk;
        log.info("Qwen4: prefill chunks of {d} tokens, fitted at load ({d} MiB were free)", .{ chunk, free_mib });
        const d = self.d;
        // Not self.use_cublas: prefillLayersBatched sets it from
        // cublasDefaultOn only after this runs.
        if (cublasDefaultOn() and d.head_dim % 4 == 0 and self.f32_attention == null) {
            // With block-sparse attention, f32BlasAttention takes only rows
            // too few for it; without, whole chunks. It reads either KV cache.
            const sparse = self.q4.?.sparseAttentionReady();
            const rows = if (sparse) @min(chunk, @max(1, envU32("ZINC_QSA_SPARSE_ATTN_MIN_T", 16) -| 1)) else chunk;
            self.f32_attention = self.allocF32AttentionScratch(rows, 1024) catch |err| blk: {
                log.warn("BLAS attention scratch for {d} rows unavailable ({s})", .{ rows, @errorName(err) });
                break :blk null;
            };
        }
        if (self.attn_split.size > 0 and self.attn_split_rows.size == 0) {
            self.attn_split_rows = buffer.createBuffer(self.ctx, @as(usize, verify_attn_max_rows) * self.attn_split.size) catch |err| blk: {
                log.warn("verify split-attention rows unavailable ({s})", .{@errorName(err)});
                break :blk .{ .handle = null, .size = 0 };
            };
        }
        if (self.fitq) |*f| f.ensure(self.ctx, d, chunk) catch |err| log.warn("FITQ scratch for {d} tokens unavailable ({s})", .{ chunk, @errorName(err) });
        if (self.embedRowsGather() != null)
            self.ensureEmbedTokCap(@max(chunk, q4_mtp_catchup_rows, mtp_max_verify)) catch |err| log.warn("embedding gather staging unavailable ({s})", .{@errorName(err)});
        if (envFlag("ZINC_PROMPT_CACHE", true)) {
            // Before the first prefill, so the F16 weight cache sizes itself
            // around them (weightCacheRoom) rather than leaving them to a
            // late allocation.
            if (self.q4_slots) |s| {
                for (s.prompt_caches) |*cache|
                    _ = self.ensurePromptCacheIn(cache) catch |err| {
                        log.warn("prompt checkpoint unavailable ({s})", .{@errorName(err)});
                        break;
                    };
            } else if (self.n_slots == 1) _ = self.ensurePromptCache() catch |err| log.warn("prompt checkpoint unavailable ({s})", .{@errorName(err)});
        }
        if (self.samplingSupported())
            self.ensureLmQ4Sample() catch |err| log.warn("sampling scratch unavailable ({s})", .{@errorName(err)});
        // Last: the expert cache takes the device memory all of that left, but
        // for a headroom of its own.
        if (comptime is_rocm and !is_level_zero) if (self.model.expert_pool != null and self.expert_slots == null) {
            if (guard) |*g| buffer.freeBuffer(g);
            guard = null;
            try self.initExpertSlots();
        };
    }

    /// Record the F16 conversion of Q8_0 or BF16 weight `w` [M, K] into `dst`.
    pub fn f16Convert(self: *ForwardCuda, cmd: *command.CudaCommand, w: *const LoadedTensor, M: u32, K: u32, dst: *const CudaBuffer) void {
        const elems = M * K;
        if (w.info.type_ == .bf16) {
            const push = F32ToF16Push{ .N = elems };
            const wide = f16ConvertWide();
            cmd.dispatch(if (wide) &self.pipes.bf16_to_f16_x8 else &self.pipes.bf16_to_f16, .{ ceilDiv(elems, if (wide) 2048 else 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, dst }, &push, @sizeOf(F32ToF16Push), 0);
        } else {
            self.q8ToF16(cmd, &w.gpu_buffer, dst, M, K);
        }
    }

    /// Launch the conversion of a Q8_0 weight [M, K] to F16. Weights that do
    /// not fit the prefill cache go through here on every use.
    fn q8ToF16(self: *ForwardCuda, cmd: *command.CudaCommand, src: *const CudaBuffer, dst: *const CudaBuffer, M: u32, K: u32) void {
        const dq = DequantQ8_0Push{ .M = M, .K = K };
        const wide = f16ConvertWide();
        cmd.dispatch(if (wide) &self.pipes.dequant_q8_0_to_f16_blocks else &self.pipes.dequant_q8_0_to_f16, .{ ceilDiv(M * K, if (wide) 8192 else 256), 1, 1 }, .{ 256, 1, 1 }, &.{ src, dst }, &dq, @sizeOf(DequantQ8_0Push), 0);
    }

    /// Cached F16 hi and lo halves of an F32 weight (see f32_split_f16), or
    /// null when the cache is off or full.
    fn splitHalfWeight(self: *ForwardCuda, cmd: *command.CudaCommand, w: *const LoadedTensor, elems: u32) ?[2]*shim.CudaBuf {
        const cache = if (self.w_f16_cache) |*c| c else return null;
        // Handles are pointers, so key + 1 never names another weight.
        const key = @intFromPtr(w.gpu_buffer.handle);
        if (cache.getPtr(key)) |hi| if (cache.getPtr(key + 1)) |lo| return .{ hi.handle.?, lo.handle.? };
        const bytes = @as(usize, elems) * @sizeOf(u16);
        if (!self.weightCacheRoom(2 * bytes)) return null;
        cache.ensureUnusedCapacity(2) catch return null;
        var hi = self.weightCacheBuffer(bytes) orelse return null;
        const lo = self.weightCacheBuffer(bytes) orelse {
            buffer.freeBuffer(&hi);
            return null;
        };
        const push = SplitF16Push{ .N = elems, .lo_offset = 0 };
        cmd.dispatch(&self.pipes.f32_split_f16, .{ ceilDiv(elems, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, &hi, &lo }, &push, @sizeOf(SplitF16Push), 0);
        cache.putAssumeCapacity(key, hi);
        cache.putAssumeCapacity(key + 1, lo);
        self.w_f16_cache_bytes += 2 * bytes;
        return .{ hi.handle.?, lo.handle.? };
    }

    /// Put the F16 copy of `x` (`n` floats) in the batch `act_f16` for a
    /// hipBLAS projection, unless it is there already: a Qwen4 mixer wrote it
    /// (act16_ready), or, within an act16 scope, the previous projection
    /// converted the same buffer.
    pub fn act16Prepare(self: *ForwardCuda, cmd: *command.CudaCommand, x: *const CudaBuffer, n: u32) void {
        if (self.act16_ready) return;
        const key = @intFromPtr(x.handle);
        if (self.act16_scope and self.act16_src == key and self.act16_n == n) return;
        const b = &self.batch.?;
        const cvt = F32ToF16Push{ .N = n };
        cmd.dispatch(&self.pipes.f32_to_f16, .{ ceilDiv(n, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ x, &b.act_f16 }, &cvt, @sizeOf(F32ToF16Push), 0);
        // An up mix's F16 copy (act16_pre) and any split halves are gone
        // once act_f16 is rewritten.
        self.act16_pre = null;
        self.act16_split_src = 0;
        if (self.act16_scope) {
            self.act16_src = key;
            self.act16_n = n;
        }
    }

    /// Open a scope for projections that share one input buffer: between
    /// begin and end, nothing may write that buffer or `act_f16` other than
    /// through act16Prepare. ZINC_ACT16_REUSE=0 converts for every projection.
    fn beginAct16Scope(self: *ForwardCuda) void {
        self.act16_scope = envFlag("ZINC_ACT16_REUSE", true);
        self.act16_src = 0;
        self.act16_split_src = 0;
        if (self.act16_pre) |p| if (self.act16_scope) {
            self.act16_src = p.src;
            self.act16_n = p.n;
            if (p.split) self.act16_split_src = p.src;
        };
        self.act16_pre = null;
    }

    fn endAct16Scope(self: *ForwardCuda) void {
        self.act16_scope = false;
        self.act16_src = 0;
        self.act16_split_src = 0;
        self.act16_pre = null;
    }

    /// K-slices of a narrow projection with a long K (hgemmAct16).
    pub fn hgemmParts(self: *const ForwardCuda) u32 {
        _ = self;
        return envU32("ZINC_HGEMM_SPLITK", 4);
    }

    /// y[T, M] = act_f16[T, K] . w16[M, K]^T. A narrow output with a long K
    /// (Qwen4's hc down projection, 260 x 8192) leaves most of the GPU idle
    /// as one GEMM, so with scratch it runs as `parts` K-slices batched into
    /// partials, then summed in slice order. ZINC_HGEMM_SPLITK sets the parts.
    fn hgemmAct16(self: *ForwardCuda, cmd: *command.CudaCommand, w16: anytype, y: *const CudaBuffer, M: u32, T: u32, K: u32) void {
        const b = &self.batch.?;
        if (self.splitk_scratch) |p| {
            const parts = self.hgemmParts();
            if (parts > 1 and M <= 512 and K >= 2048 and K % (parts * 64) == 0 and @as(usize, parts) * T * M * @sizeOf(f32) <= p.size) {
                const kc = K / parts;
                shim.cuda_cublas_hgemm_strided_batched(self.ctx, 1, 0, M, T, kc, w16, 0, K, kc, b.act_f16.handle, 0, K, kc, p.handle, 0, M, @as(i64, M) * T, parts, 0.0);
                if (self.splitk_defer) {
                    self.splitk_parts = parts;
                    return;
                }
                const rp = SplitKReducePush{ .n = T * M, .parts = parts };
                cmd.dispatch(&self.pipes.splitk_reduce, .{ ceilDiv(T * M, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ p, y }, &rp, @sizeOf(SplitKReducePush), 0);
                return;
            }
        }
        shim.cuda_cublas_hgemm(self.ctx, @intCast(M), @intCast(T), @intCast(K), w16, b.act_f16.handle, y.handle, 0.0);
    }

    /// F32 projection over `T` token rows (Qwen4's router) as three F16 GEMMs
    /// over hi/lo halves of the weight and the activations, accumulated in F32
    /// with the small terms first. Near-F32 accuracy on the matrix cores.
    /// Returns false when it cannot run; nothing is recorded then.
    fn splitF16Projection(self: *ForwardCuda, cmd: *command.CudaCommand, w: *const LoadedTensor, x: *const CudaBuffer, y: *const CudaBuffer, M: u32, K: u32, T: u32) bool {
        if (!is_rocm or !self.use_cublas or !envFlag("ZINC_F32_SPLIT16", true)) return false;
        const b = if (self.batch) |*bb| bb else return false;
        const n = T * K;
        if (@as(usize, 2) * n * @sizeOf(u16) > b.act_f16.size) return false;
        // The cache's hi and lo copies or, with the cache off or full, the
        // same split into the batch's weight scratch. Whether this runs is a
        // shape check, so the result does not depend on free VRAM
        // (gemm_f32_splitk would round differently).
        const lo_elems = std.mem.alignForward(usize, @as(usize, M) * K, 256);
        if (2 * lo_elems * @sizeOf(u16) > b.w_f16.size) return false;
        var w_hi: *shim.CudaBuf = undefined;
        var w_lo: *shim.CudaBuf = undefined;
        var lo_off: usize = 0;
        if (self.splitHalfWeight(cmd, w, M * K)) |wp| {
            w_hi = wp[0];
            w_lo = wp[1];
        } else {
            const wpush = SplitF16Push{ .N = M * K, .lo_offset = @intCast(lo_elems) };
            cmd.dispatch(&self.pipes.f32_split_f16, .{ ceilDiv(M * K, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, &b.w_f16, &b.w_f16 }, &wpush, @sizeOf(SplitF16Push), 0);
            w_hi = b.w_f16.handle.?;
            w_lo = w_hi;
            lo_off = lo_elems * @sizeOf(u16);
        }
        const push = SplitF16Push{ .N = n, .lo_offset = n };
        // The Qwen4 up mix that wrote x may have written these halves too.
        const presplit = self.act16_scope and self.act16_split_src == @intFromPtr(x.handle) and self.act16_n == n;
        if (!presplit) {
            cmd.dispatch(&self.pipes.f32_split_f16, .{ ceilDiv(n, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ x, &b.act_f16, &b.act_f16 }, &push, @sizeOf(SplitF16Push), 0);
            // act_f16 now holds exactly x's halves.
            self.act16_pre = null;
            self.act16_split_src = if (self.act16_scope) @intFromPtr(x.handle) else 0;
        }
        // The hi half is f32_to_f16's conversion of x (both round to nearest
        // even): later projections of x in the scope read it as is.
        if (self.act16_scope and envFlag("ZINC_SPLIT_ACT16_REUSE", true)) {
            self.act16_src = @intFromPtr(x.handle);
            self.act16_n = n;
        }
        const act = b.act_f16.handle;
        const lo_bytes: usize = @as(usize, n) * @sizeOf(u16);
        shim.cuda_cublas_hgemm_strided_batched(self.ctx, 1, 0, M, T, K, w_lo, lo_off, K, 0, act, 0, K, 0, y.handle, 0, M, 0, 1, 0.0);
        shim.cuda_cublas_hgemm_strided_batched(self.ctx, 1, 0, M, T, K, w_hi, 0, K, 0, act, lo_bytes, K, 0, y.handle, 0, M, 0, 1, 1.0);
        shim.cuda_cublas_hgemm_strided_batched(self.ctx, 1, 0, M, T, K, w_hi, 0, K, 0, act, 0, K, 0, y.handle, 0, M, 0, 1, 1.0);
        return true;
    }

    /// Whether bf16ProjectionPrefill may take the B-token kernels
    /// (ZINC_BF16_BTOK).
    pub fn bf16BtokOn(self: *const ForwardCuda) bool {
        _ = self;
        return envFlag("ZINC_BF16_BTOK", true);
    }

    /// BF16 projection over `T` token rows (Qwen4 mixers and SSM beta/alpha):
    /// an F16 GEMM on hipBLAS (`f16Weight`), else widened to F32 for an SGEMM
    /// when hipBLAS takes the shape, otherwise a matvec per (row, token).
    fn bf16ProjectionPrefill(self: *ForwardCuda, cmd: *command.CudaCommand, w: *const LoadedTensor, x: *const CudaBuffer, y: *const CudaBuffer, M: u32, K: u32, T: u32) void {
        // A speculative verify reads each weight once for its few tokens, with
        // decode's arithmetic: dmmv_bf16's 256 threads, or dmmv_multi4's 64
        // for the SSM alpha/beta rows (bf16_btok_threads).
        if (self.use_spec_btok and T >= 2 and T <= 8 and self.bf16BtokOn()) {
            const push = DmmvPush{ .M = M, .K = K, .acc_mode = self.spec_acc_mode };
            cmd.dispatch(&self.pipes.dmmv_bf16_btok[T - 2], .{ M, 1, 1 }, .{ self.bf16_btok_threads, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &push, @sizeOf(DmmvPush), 0);
            return;
        }
        // hipBLAS picks tiny-tile SGEMMs for these narrow shapes; the F16 copy
        // runs on the matrix cores like the Q8_0 projections.
        if (is_rocm and self.use_cublas and T >= self.cublas_min_t and self.batch != null and envFlag("ZINC_BF16_HGEMM", true)) {
            if (self.f16Weight(cmd, w, M, K)) |w16| {
                self.act16Prepare(cmd, x, T * K);
                self.hgemmAct16(cmd, w16.handle.?, y, M, T, K);
                return;
            }
        }
        if (self.q4) |*state| {
            if (is_rocm and self.use_cublas and T >= f32_blas_min_t and M >= f32_blas_min_m and
                @as(u64, M) * K * @sizeOf(f32) <= state.wide.size and envFlag("ZINC_F32_BLAS", true))
            {
                state.widenDispatch(cmd, &w.gpu_buffer, M * K);
                if (self.f32ProjectionBlas(&state.wide, x, y, M, K, T)) return;
            }
        }
        const push = DmmvPush{ .M = M, .K = K };
        cmd.dispatch(&self.pipes.dmmv_bf16, .{ M, T, 1 }, .{ 256, 1, 1 }, &.{ &w.gpu_buffer, x, y }, &push, @sizeOf(DmmvPush), 0);
    }

    /// Prefill twin of `blockInputDispatch` over the `T` token rows of `b`.
    fn blockInputPrefill(self: *ForwardCuda, cmd: *command.CudaCommand, L: u32, norm_name: []const u8, mixer: qwen4_cuda.Mixer, T: u32, b: *BatchScratch, out: *const CudaBuffer, want_q8: bool) bool {
        if (self.q4) |*state| {
            state.mixDispatch(self, cmd, &state.batch.?, T, L, mixer, out, &b.hidden);
            return false;
        }
        const w = self.layer(L, norm_name);
        return self.rmsNormPrefillDispatch(cmd, &b.hidden, &w.gpu_buffer, out, self.d.n_embd, T, want_q8);
    }

    /// Prefill twin of `blockOutputDispatch`.
    fn blockOutputPrefill(self: *ForwardCuda, cmd: *command.CudaCommand, T: u32, b: *BatchScratch) void {
        if (self.q4) |*state| state.combineDispatch(self, cmd, &state.batch.?, T, &b.hidden);
    }

    /// Decode router top-k over `router_logits_buf` into `router_out_buf`. The
    /// one-warp kernel is the Qwen4 default (ZINC_TOPK_WARP overrides either way);
    /// it differs from softmax_topk only in how it breaks exact ties.
    fn topkDispatch(self: *ForwardCuda, cmd: *command.CudaCommand, tk: *const TopkPush) void {
        if (tk.n_experts <= 256 and tk.k <= 32 and envFlag("ZINC_TOPK_WARP", self.q4 != null)) {
            cmd.dispatch(&self.pipes.softmax_topk_warp, .{ 1, 1, 1 }, .{ 32, 1, 1 }, &.{ &self.router_logits_buf, &self.router_out_buf }, tk, @sizeOf(TopkPush), 0);
            return;
        }
        cmd.dispatch(&self.pipes.softmax_topk, .{ 1, 1, 1 }, .{ 64, 1, 1 }, &.{ &self.router_logits_buf, &self.router_out_buf }, tk, @sizeOf(TopkPush), 0);
    }

    /// Flags for the SSM gated-norm kernels; see `GatedNormPush.flags`.
    /// Attend a speculative verify's T rows with decode's attention: row t, at
    /// position base + t, gets the kernel decode would run over base + t + 1
    /// keys and its exact arithmetic, so a verified row matches decode and
    /// long contexts keep decode's speed. Rows below decode's split threshold
    /// take naive_attention, the rest split attention, and rows that select
    /// QSA blocks (`qsa`) split attention over the key lists qsaDispatch wrote,
    /// so a verify reads only the selected keys, as decode does. False (the
    /// rows keep the batched kernels) outside a verify, and for a hybrid's F32
    /// cache below the split threshold. ZINC_VERIFY_ROW_ATTN=0 turns it off.
    /// With `gate` ([T, q_dim], the rows' attention gates), every row's output
    /// is also multiplied by sigmoid(gate) as sigmoid_mul would, in the
    /// attention's last launch (naive_attention_gate or
    /// attention_split_combine_gate, the same floats): when this returns
    /// true, the caller's sigmoid_mul is done.
    fn verifyRowsAttention(self: *ForwardCuda, cmd: *command.CudaCommand, L: u32, T: u32, b: *BatchScratch, base: u32, qsa: bool, gate: ?*const CudaBuffer) !bool {
        const d = self.d;
        if (!is_rocm or (self.q4 == null and !self.long_q8 and self.attn_split.size == 0) or !self.capture_spec_state or T > verify_attn_max_rows) return false;
        if (self.capturing or !envFlag("ZINC_VERIFY_ROW_ATTN", true)) return false;
        // Until a row has the keys that decode splits, a hybrid's F32 cache keeps
        // the batched kernels: naive_attention adds in another order, which
        // changes words of short replies without being needed for speed.
        if (self.q4 == null and !self.long_q8 and base + T < attn_split_min_keys) return false;
        const split = self.attn_split.size != 0;
        // Without split attention, decode's QSA kernel has no row form.
        if (qsa and !split) return false;
        if (!split) {
            // Decode attends with naive_attention up to 8192 keys.
            if (base + T > 8192) return false;
            const attn = AttnPush{ .head_dim = d.head_dim, .n_heads = d.n_head, .n_kv_heads = d.n_kv_head, .seq_len = base + 1, .attn_scale_bits = 0, .sink_offset = L * d.n_head };
            self.verifyNaiveRows(cmd, L, b, attn, T, (base + T) * 4, gate);
            return true;
        }
        // `qsa` comes from Qwen4's qsaDispatch and is false whenever q4 is
        // null, so a hybrid's verify never reaches this unwrap.
        const sel: ?*const qwen4_cuda.Qsa = if (qsa) &self.q4.?.qsa.? else null;
        const sparse: ?launch_sizes.VerifySparse = if (sel) |s| .{ .first = s.firstSparse(), .max_keys = s.maxKeys() } else null;
        const plan = launch_sizes.verifyRowPlan(base, T, sparse) orelse return false;
        const naive = plan.naive;
        const dense = plan.dense;
        const stride = plan.stride;
        if (dense > naive or (sel != null and dense < T)) {
            if (self.attn_split_rows.size == 0)
                self.attn_split_rows = try buffer.createBuffer(self.ctx, @as(usize, verify_attn_max_rows) * self.attn_split.size);
        }
        if (naive > 0) {
            const attn = AttnPush{ .head_dim = d.head_dim, .n_heads = d.n_head, .n_kv_heads = d.n_kv_head, .seq_len = base + 1, .attn_scale_bits = 0, .sink_offset = L * d.n_head };
            self.verifyNaiveRows(cmd, L, b, attn, naive, (base + naive) * 4, gate);
        }
        const base_push = AttnSplitPush{ .head_dim = d.head_dim, .n_heads = d.n_head, .n_kv_heads = d.n_kv_head, .seq_len = base + 1, .attn_scale_bits = 0, .sink_offset = L * d.n_head, .chunk = 0, .splits = stride };
        if (dense > naive) {
            var sp = base_push;
            sp.row_block_keys = attn_split_block_keys;
            sp.row_max_splits = attn_max_splits;
            sp.row0 = naive;
            cmd.dispatch(&self.pipes.attention_split, .{ d.n_kv_head, stride, dense - naive }, .{ 256, 1, 1 }, &.{ &b.q, &self.kv_k[L], &self.kv_v[L], &self.attn_split_rows }, &sp, @sizeOf(AttnSplitPush), 0);
            self.verifyCombineRows(cmd, b, &sp, dense - naive, gate);
        }
        if (sel) |s| if (dense < T) {
            // Decode's QSA launch: maxKeys() split `stride` ways, each row
            // over the keys its list holds.
            var sp = base_push;
            sp.chunk = ceilDiv(s.maxKeys(), stride);
            sp.row0 = dense;
            sp.list_stride = s.listStride();
            cmd.dispatch(&self.pipes.attention_split_list, .{ d.n_kv_head, stride, T - dense }, .{ 256, 1, 1 }, &.{ &b.q, &self.kv_k[L], &self.kv_v[L], &s.list, &self.attn_split_rows }, &sp, @sizeOf(AttnSplitPush), 0);
            self.verifyCombineRows(cmd, b, &sp, T - dense, gate);
        };
        return true;
    }

    /// verifyRowsAttention's naive rows 0 .. `rows`, gated with `gate`.
    fn verifyNaiveRows(self: *ForwardCuda, cmd: *command.CudaCommand, L: u32, b: *BatchScratch, attn: AttnPush, rows: u32, smem: u32, gate: ?*const CudaBuffer) void {
        const d = self.d;
        if (gate) |g| {
            cmd.dispatch(&self.pipes.naive_attention_gate, .{ d.n_head, rows, 1 }, .{ 256, 1, 1 }, &.{ &b.q, &self.kv_k[L], &self.kv_v[L], &self.sinks, g, &b.attn_out }, &attn, @sizeOf(AttnPush), smem);
        } else {
            cmd.dispatch(&self.pipes.naive_attention, .{ d.n_head, rows, 1 }, .{ 256, 1, 1 }, &.{ &b.q, &self.kv_k[L], &self.kv_v[L], &self.sinks, &b.attn_out }, &attn, @sizeOf(AttnPush), smem);
        }
    }

    /// verifyRowsAttention's combine of `rows` split rows from sp.row0,
    /// gated with `gate` (the combine indexes it by absolute row).
    fn verifyCombineRows(self: *ForwardCuda, cmd: *command.CudaCommand, b: *BatchScratch, sp: *const AttnSplitPush, rows: u32, gate: ?*const CudaBuffer) void {
        const d = self.d;
        if (gate) |g| {
            cmd.dispatch(&self.pipes.attention_split_combine_gate, .{ d.n_head, rows, 1 }, .{ 256, 1, 1 }, &.{ &self.attn_split_rows, &self.sinks, g, &b.attn_out }, sp, @sizeOf(AttnSplitPush), 0);
        } else {
            cmd.dispatch(&self.pipes.attention_split_combine, .{ d.n_head, rows, 1 }, .{ 256, 1, 1 }, &.{ &self.attn_split_rows, &self.sinks, &b.attn_out }, sp, @sizeOf(AttnSplitPush), 0);
        }
    }

    /// Whether Qwen4's SSM core (convolution, scan, gated norm) runs as one
    /// ssm_decode_fused launch: the layout it was written for (two 128-wide
    /// heads per Q/K group) on ROCm. ZINC_SSM_FUSED=0 keeps the separate
    /// kernels.
    fn ssmFusedOk(self: *const ForwardCuda) bool {
        const d = self.d;
        if (!is_rocm or self.q4 == null) return false;
        if (d.d_state != 128 or d.head_v_dim != 128 or d.dt_rank != 2 * d.n_group) return false;
        return envFlag("ZINC_SSM_FUSED", true);
    }

    /// A decode step's SSM core fuses where it would otherwise run the
    /// two-lanes-per-column scan the kernel reproduces, into an F32 gated norm.
    fn ssmDecodeFusedOk(self: *ForwardCuda, out_type: gguf.GGMLType) bool {
        const d = self.d;
        if (!self.ssmFusedOk() or !self.use_decode_ssm_col_warp) return false;
        if (envU32("ZINC_SSM_REGS_DECODE", 2) != 2) return false;
        return !self.decodePreparedQ8Eligible(out_type, d.n_embd, d.d_inner);
    }

    /// A batched pass of up to ssm_fused_max_tok tokens (a speculative verify,
    /// which keeps each row's state, or a replay) fuses where it would
    /// otherwise run a prepared column scan. Its scan is the decode scan, so
    /// a verify row's state is the state decode would have reached.
    fn ssmBatchFusedOk(self: *const ForwardCuda, T: u32) bool {
        if (T == 0 or T > ssm_fused_max_tok or !self.ssmFusedOk()) return false;
        if (self.force_block_ssm) return false;
        if (envU32("ZINC_SSM_REGS_DECODE", 2) != 2) return false;
        if (!ssmPreparedOn() or !ssmColWarpOn() or envFlag("ZINC_SSM_WARP", false)) return false;
        if (host_io.getenv("ZINC_SSM_CHUNKED")) |v| if (std.mem.eql(u8, v, "1")) return false;
        return envU32("ZINC_SSM_REGS", 2) == 2;
    }

    fn gatedNormFlags(self: *const ForwardCuda, wnorm: *const LoadedTensor) u32 {
        const per_head: u32 = if (wnorm.info.numElements() == self.d.d_inner) 1 else 0;
        const sigmoid_gate: u32 = if (self.q4 != null) 2 else 0;
        return per_head | sigmoid_gate;
    }

    /// gn_flags of ssm_decode_fused, _history and _pp: the gated norm's, and
    /// bit 2 for the scan that loads ahead of use (use_ssm_prefetch). Its
    /// registers hold a four-tap convolution's ring.
    fn ssmFusedFlags(self: *const ForwardCuda, wnorm: *const LoadedTensor) u32 {
        const prefetch: u32 = if (self.use_ssm_prefetch and self.d.d_conv == 4) 4 else 0;
        return self.gatedNormFlags(wnorm) | prefetch;
    }

    /// Whether the LM head goes through a small copy of itself (LmQ4, LmQ2),
    /// which slot passes and sampling need.
    fn hasHeadCopy(self: *const ForwardCuda) bool {
        return self.lmq4 != null or self.lmq2 != null;
    }

    /// Build the LM head's small copy (Qwen4 with a Q8_0 head) when the device
    /// keeps 1 GiB free beyond it; otherwise the full head stays in use.
    /// ZINC_LM_Q4=0 keeps the full head, ZINC_LM_Q2=0 the 4-bit copy where the
    /// 2-bit one is the default.
    fn initHeadCopy(self: *ForwardCuda) void {
        const d = self.d;
        const head = self.model.get("output.weight") orelse return;
        if (head.info.type_ != .q8_0 or d.n_embd % 32 != 0 or d.n_embd > 2048 or !envFlag("ZINC_LM_Q4", true)) return;
        const two = is_rocm and !is_level_zero and d.n_embd == LmQ2.n_embd and envFlag("ZINC_LM_Q2", true);
        const bits: u32 = if (two) 2 else 4;
        const rows: usize = (d.vocab + 31) / 32 * 32;
        const blocks = rows * (d.n_embd / 32);
        const sizes = if (two)
            [7]usize{ rows / 32 * LmQ2.group_bytes, rows * LmQ2.fine_bytes, lmq4_max_t * LmQ2.input_bytes, @as(usize, lmq4_max_t) * d.vocab * @sizeOf(f32), lmq4_max_t * 4 * 4, lmq4_max_t * 8, 64 }
        else
            [7]usize{ blocks * 16, blocks * 4, rows * 8, @as(usize, lmq4_max_t) * ceilDiv(d.vocab, 256) * 8, lmq4_max_t * 4 * 4, lmq4_max_t * 8, 64 };
        const bytes = sizes[0] + sizes[1] + sizes[2] + sizes[3];
        const reserve: u64 = 1024 * 1024 * 1024;
        if (shim.cuda_free_memory(self.ctx) < @as(u64, bytes) + reserve) {
            log.info("LM head: full Q8_0 head (no room for its {d} MiB {d}-bit copy)", .{ bytes >> 20, bits });
            return;
        }
        var bufs: [7]CudaBuffer = undefined;
        var n: usize = 0;
        while (n < sizes.len) : (n += 1) {
            bufs[n] = buffer.createBuffer(self.ctx, sizes[n]) catch {
                for (bufs[0..n]) |*b| buffer.freeBuffer(b);
                log.info("LM head: full Q8_0 head ({d}-bit copy allocation failed)", .{bits});
                return;
            };
        }
        const zeros: [16]u32 = @splat(0);
        buffer.upload(self.ctx, &bufs[5], std.mem.sliceAsBytes(zeros[0 .. lmq4_max_t * 2]));
        buffer.upload(self.ctx, &bufs[6], std.mem.sliceAsBytes(zeros[0..2]));
        var cmd = command.beginCommand(self.ctx) catch {
            for (&bufs) |*b| buffer.freeBuffer(b);
            return;
        };
        const grid = [3]u32{ @intCast(rows / 32), 1, 1 };
        const block = [3]u32{ 32, 1, 1 };
        if (two) {
            const push = LmQ2Push{ .V = d.vocab, .T = 0, .flags = 0, .rows = @intCast(rows) };
            cmd.dispatch(&self.pipes.lmq2_quantize, grid, block, &.{ &head.gpu_buffer, &bufs[0], &bufs[1] }, &push, @sizeOf(LmQ2Push), 0);
            self.lmq2 = .{ .codes = bufs[0], .fine = bufs[1], .input = bufs[2], .est = bufs[3], .thr = bufs[4], .keys = bufs[5], .done = bufs[6] };
        } else {
            const push = LmQ4Push{ .V = d.vocab, .K = d.n_embd, .T = 0 };
            // The searched copy has a smaller |r|_2, so fewer rows reach pass 2 and
            // the sampling rescoring; every result is the same (lmq4_quantize_search).
            // ZINC_LM_Q4_SEARCH=0 keeps the min/max copy.
            const quantize = if (envFlag("ZINC_LM_Q4_SEARCH", true)) &self.pipes.lmq4_quantize_search else &self.pipes.lmq4_quantize;
            cmd.dispatch(quantize, grid, block, &.{ &head.gpu_buffer, &bufs[0], &bufs[1], &bufs[2] }, &push, @sizeOf(LmQ4Push), 0);
            self.lmq4 = .{ .nib = bufs[0], .sc = bufs[1], .rowce = bufs[2], .part = bufs[3], .thr = bufs[4], .keys = bufs[5], .done = bufs[6] };
        }
        cmd.commitAndWait();
        log.info("LM head: exact logits for the rows that a {d} MiB {d}-bit pre-pass finds (ZINC_LM_Q4=0 for the full Q8_0 head)", .{ bytes >> 20, bits });
    }

    /// Greedy argmax of the LM head for the `T` rows of `x` (stride n_embd)
    /// over the first `rows` vocabulary rows, into the u32s of `out`; `scores`
    /// (T * rows floats) receives the pre-pass scores, so it no longer holds
    /// logits. `sampled`: headSampleRowsDispatch over the same rows follows.
    fn headArgmaxDispatch(self: *ForwardCuda, cmd: *command.CudaCommand, x: *const CudaBuffer, scores: *const CudaBuffer, T: u32, rows: u32, sampled: bool, out: *const CudaBuffer) void {
        if (scores.handle == self.logits_buf.handle) self.logits_stale = true;
        if (self.lmq2 != null) return self.lmQ2Dispatch(cmd, x, scores, T, rows, sampled, out);
        const lq = &self.lmq4.?;
        const head = self.model.get("output.weight").?;
        const push = LmQ4Push{ .V = rows, .K = self.d.n_embd, .T = T };
        const nb = ceilDiv(rows, 256);
        self.lmQ4Pass1Dispatch(cmd, x, scores, T, rows);
        cmd.dispatch(&self.pipes.lmq4_pass2, .{ nb, 1, 1 }, .{ 256, 1, 1 }, &.{ scores, &lq.rowce, &lq.thr, &head.gpu_buffer, x, &lq.part }, &push, @sizeOf(LmQ4Push), 0);
        const fp = LmQ4FinalPush{ .nb = nb };
        cmd.dispatch(&self.pipes.lmq4_finalize, .{ T, 1, 1 }, .{ 256, 1, 1 }, &.{ &lq.part, out }, &fp, @sizeOf(LmQ4FinalPush), 0);
    }

    /// The 4-bit copy's scores of `T` rows of `x`, and their thresholds.
    fn lmQ4Pass1Dispatch(self: *ForwardCuda, cmd: *command.CudaCommand, x: *const CudaBuffer, scores: *const CudaBuffer, T: u32, rows: u32) void {
        const lq = &self.lmq4.?;
        const head = self.model.get("output.weight").?;
        const push = LmQ4Push{ .V = rows, .K = self.d.n_embd, .T = T };
        const pipe = &self.pipes.lmq4_pass1[if (T == 1) 0 else if (T <= 4) 1 else 2];
        cmd.dispatch(pipe, .{ ceilDiv(rows, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &lq.nib, &lq.sc, x, &head.gpu_buffer, scores, &lq.keys, &lq.done, &lq.thr }, &push, @sizeOf(LmQ4Push), 0);
    }

    /// The 2-bit copy's launches. `bounds` receives each row's upper bound;
    /// `keep` leaves the scores alone in `est`; `out`, when given, the argmax.
    /// Each pass starts while the launch before it still runs and waits for it
    /// on the card (zinc_chain_wait).
    fn lmQ2Dispatch(self: *ForwardCuda, cmd: *command.CudaCommand, x: *const CudaBuffer, bounds: *const CudaBuffer, T: u32, rows: u32, keep: bool, out: ?*const CudaBuffer) void {
        if (comptime !is_rocm or is_level_zero) unreachable; // initHeadCopy
        std.debug.assert(T >= 1 and T <= lmq4_max_t);
        const lq = &self.lmq2.?;
        const head = self.model.get("output.weight").?;
        const early = !self.capturing;
        const launch = if (early) &command.CudaCommand.dispatchUnordered else &command.CudaCommand.dispatch;
        const block = [3]u32{ 256, 1, 1 };
        var push = LmQ2Push{
            .V = rows,
            .T = T,
            .flags = @as(u32, if (keep) lmq2_keep else 0) | @as(u32, if (early) lmq2_chain else 0),
            .rows = (self.d.vocab + 31) / 32 * 32,
        };
        cmd.dispatch(&self.pipes.lmq2_input, .{ T, 1, 1 }, block, &.{ x, &lq.input, &self.chain_buf }, &push, @sizeOf(LmQ2Push), 0);
        if (early) push.target = self.chainTarget(T);
        const pass1 = &self.pipes.lmq2_pass1[if (T <= 4) T - 1 else 4];
        launch(cmd, pass1, .{ ceilDiv(rows, 256), 1, 1 }, block, &.{ &lq.codes, &lq.input, x, &head.gpu_buffer, bounds, &lq.est, &lq.keys, &lq.done, &lq.thr, &self.chain_buf }, &push, @sizeOf(LmQ2Push), 0);
        // Counted whether or not pass 2 waits for it.
        if (early) push.target = self.chainTarget(1);
        const argmax = out orelse return;
        const blocks = @min(ceilDiv(T * ceilDiv(rows, 32), 64), lmq2_pass2_max_blocks);
        launch(cmd, &self.pipes.lmq2_pass2, .{ blocks, 1, 1 }, block, &.{ &lq.codes, &lq.fine, &lq.input, bounds, &lq.thr, &head.gpu_buffer, x, &lq.keys, &lq.done, argmax, &self.chain_buf }, &push, @sizeOf(LmQ2Push), 0);
    }

    /// Whether `setSampler` and `setSlotSampler` take effect: Qwen4 through
    /// the head's copy. Slot passes sample each row with its own slot's
    /// sampler unless ZINC_SLOT_SAMPLING=0, which decodes them greedily.
    pub fn samplingSupported(self: *const ForwardCuda) bool {
        return self.q4 != null and self.hasHeadCopy() and (self.n_slots <= 1 or self.use_slot_sampling);
    }

    /// Sample the tokens that follow with `sampler`, or decode greedily with
    /// null; returns the sampler it replaces. Drafts stay greedy: a verify row
    /// accepts its draft when the row's sample equals it, which leaves every
    /// emitted token distributed as the target's (candidate_sampler.zig).
    pub fn setSampler(self: *ForwardCuda, sampler: ?*candidate_sampler.Sampler) !?*candidate_sampler.Sampler {
        if (sampler != null) {
            if (!self.samplingSupported()) return error.SamplingUnsupported;
            try self.ensureLmQ4Sample();
        }
        const previous = self.sampler;
        self.sampler = sampler;
        return previous;
    }

    /// Sample the request in `slot` with `sampler` (null: greedily) until
    /// it is cleared. With one slot this is `setSampler`; with several,
    /// each slot pass row and the slot's prefill and lone decode steps
    /// sample with their own slot's sampler, so a row's draws never depend
    /// on the other rows. The caller keeps `sampler` alive and unmoved until
    /// it clears it, which it may do between slotPassContinue and
    /// slotPassFinish: that pass then leaves the row's draw out.
    pub fn setSlotSampler(self: *ForwardCuda, slot: u32, sampler: ?*candidate_sampler.Sampler) !void {
        if (self.n_slots <= 1) {
            if (slot != 0) return error.SlotStateNotAllocated;
            _ = try self.setSampler(sampler);
            return;
        }
        if (slot >= @min(self.n_slots, q4_max_slots)) return error.SlotStateNotAllocated;
        if (sampler != null) {
            if (!self.samplingSupported()) return error.SamplingUnsupported;
            try self.ensureLmQ4Sample();
        }
        self.slot_samplers[slot] = sampler;
    }

    /// Log what the GPU listed for `sampler`'s request, when it sampled.
    pub fn logSampling(self: *const ForwardCuda, sampler: *const candidate_sampler.Sampler) void {
        const st = sampler.stats;
        if (st.rows == 0) return;
        const check = if (self.lmq4_sample) |*ls| ls.check else false;
        const rows: f64 = @floatFromInt(st.rows);
        log.info("Sampling: {d} rows, {d:.0} rescored and {d:.1} listed per row (longest list {d}), {d} scored by the full head{s}", .{
            st.rows,
            @as(f64, @floatFromInt(st.rescored)) / rows,
            @as(f64, @floatFromInt(st.total_listed)) / rows,
            st.longest,
            st.overflows,
            if (!check) "" else if (st.check_failures == 0) "; every list matched the full head" else "; LISTS DIFFERED FROM THE FULL HEAD",
        });
    }

    /// The sampler of the sequence decoding now: the one sequence's, or with
    /// Qwen4's request slots the active slot's.
    fn currentSampler(self: *const ForwardCuda) ?*candidate_sampler.Sampler {
        if (self.n_slots > 1) {
            const s = self.q4_slots orelse return null;
            return if (s.active < q4_max_slots) self.slot_samplers[s.active] else null;
        }
        return self.sampler;
    }

    /// The sampler when this request samples; null when it decodes greedily.
    fn activeSampler(self: *const ForwardCuda) ?*candidate_sampler.Sampler {
        const s = self.currentSampler() orelse return null;
        if (!s.samples() or self.lmq4_sample == null) return null;
        return s;
    }

    fn ensureLmQ4Sample(self: *ForwardCuda) !void {
        if (self.lmq4_sample != null) return;
        const sizes = [7]usize{
            @as(usize, lmq4_max_t) * ceilDiv(self.d.vocab, 256) * lmq4_top_j * @sizeOf(f32),
            @as(usize, lmq4_max_t) * ceilDiv(self.d.vocab, 256) * lmq4_top_j * @sizeOf(u32),
            mtp_max_verify * @sizeOf(f32),
            mtp_max_verify * @sizeOf(u32),
            @as(usize, lmq4_max_t) * self.d.vocab * @sizeOf(candidate_sampler.Candidate),
            mtp_max_verify * @sizeOf(u32),
            @as(usize, mtp_max_verify) * lmq4_sample_cap * @sizeOf(candidate_sampler.Candidate),
        };
        var bufs: [7]CudaBuffer = undefined;
        var n: usize = 0;
        errdefer for (bufs[0..n]) |*b| buffer.freeBuffer(b);
        while (n < sizes.len) : (n += 1) bufs[n] = try buffer.createBuffer(self.ctx, sizes[n]);
        const host_count = try buffer.allocHost(u32, mtp_max_verify);
        errdefer buffer.freeHost(host_count);
        const host_listed = try buffer.allocHost(u32, mtp_max_verify);
        errdefer buffer.freeHost(host_listed);
        const host_cand = try buffer.allocHost(candidate_sampler.Candidate, @as(usize, mtp_max_verify) * lmq4_sample_cap);
        self.lmq4_sample = .{
            .gmax = bufs[0],
            .garg = bufs[1],
            .tau = bufs[2],
            .count = bufs[3],
            .all = bufs[4],
            .listed = bufs[5],
            .cand = bufs[6],
            .host_count = host_count,
            .host_listed = host_listed,
            .host_cand = host_cand,
            .check = envFlag("ZINC_SAMPLE_CHECK", false),
        };
    }

    /// The sampling counterpart of headArgmaxDispatch: pass 1 over the `T`
    /// rows of `x`, then their exact candidate lists for `s` into sample rows
    /// `base .. base + T`. `scores` receives the pre-pass scores. T <= lmq4_max_t.
    fn headSampleDispatch(self: *ForwardCuda, cmd: *command.CudaCommand, s: *const candidate_sampler.Sampler, x: *const CudaBuffer, scores: *const CudaBuffer, T: u32, base: u32) !void {
        std.debug.assert(T >= 1 and T <= lmq4_max_t and base + T <= mtp_max_verify);
        const ls = &self.lmq4_sample.?;
        const head = self.model.get("output.weight").?;
        const V = self.d.vocab;
        var tau = try buffer.aliasBuffer(&ls.tau, @as(usize, base) * @sizeOf(f32), @as(usize, T) * @sizeOf(f32));
        defer buffer.freeBuffer(&tau);
        var count = try buffer.aliasBuffer(&ls.count, @as(usize, base) * @sizeOf(u32), @as(usize, T) * @sizeOf(u32));
        defer buffer.freeBuffer(&count);
        var listed = try buffer.aliasBuffer(&ls.listed, @as(usize, base) * @sizeOf(u32), @as(usize, T) * @sizeOf(u32));
        defer buffer.freeBuffer(&listed);
        const row_bytes = @as(usize, lmq4_sample_cap) * @sizeOf(candidate_sampler.Candidate);
        var cand = try buffer.aliasBuffer(&ls.cand, @as(usize, base) * row_bytes, @as(usize, T) * row_bytes);
        defer buffer.freeBuffer(&cand);

        if (scores.handle == self.logits_buf.handle) self.logits_stale = true;
        if (self.lmq2 != null) self.lmQ2Dispatch(cmd, x, scores, T, V, true, null) else self.lmQ4Pass1Dispatch(cmd, x, scores, T, V);
        // Any of these T rows samples after at most T more seen tokens.
        const ranks = candidate_sampler.listRanks(s.params, s.seen_count +| T);
        const sp = LmQ4SamplePush{
            .V = V,
            .K = self.d.n_embd,
            .T = T,
            .k = ranks.k,
            .cap = lmq4_sample_cap,
            .margin = s.logitMargin(),
            .anchor = ranks.anchor,
        };
        const top = self.sampleTopDispatch(cmd, scores, &sp);
        const tau_pipe = if (top) &self.pipes.lmq4_sample_tau_top else &self.pipes.lmq4_sample_tau;
        cmd.dispatch(tau_pipe, .{ T, 1, 1 }, .{ 1024, 1, 1 }, &.{ &ls.gmax, &ls.garg, self.headThreshold(), &head.gpu_buffer, x, &tau, &count, &listed }, &sp, @sizeOf(LmQ4SamplePush), 0);
        self.sampleCandDispatch(cmd, x, scores, &tau, &count, &sp, false);
        if (self.use_sample_select_tau) {
            cmd.dispatch(&self.pipes.lmq4_sample_select_tau, .{ T, 1, 1 }, .{ 1024, 1, 1 }, &.{ &ls.all, &count, &tau, &cand, &listed }, &sp, @sizeOf(LmQ4SamplePush), 0);
        } else {
            cmd.dispatch(&self.pipes.lmq4_sample_select, .{ T, 1, 1 }, .{ 1024, 1, 1 }, &.{ &ls.all, &count, &cand, &listed }, &sp, @sizeOf(LmQ4SamplePush), 0);
        }
    }

    /// Pass 1's threshold logits, first of each token's four words.
    fn headThreshold(self: *const ForwardCuda) *const CudaBuffer {
        return if (self.lmq2) |*lq| &lq.thr else &self.lmq4.?.thr;
    }

    /// Each 256-row group's best rows into `gmax` and `garg`, for the
    /// threshold. True when they are the best by score (lmq4_sample_top),
    /// false when by lower bound (use_sample_tau_top).
    fn sampleTopDispatch(self: *ForwardCuda, cmd: *command.CudaCommand, scores: *const CudaBuffer, sp: *const LmQ4SamplePush) bool {
        const ls = &self.lmq4_sample.?;
        const grid = [3]u32{ ceilDiv(sp.V, 256), 1, 1 };
        if (self.lmq2 == null and !self.use_sample_tau_top) {
            const lq = &self.lmq4.?;
            cmd.dispatch(&self.pipes.lmq4_sample_bound, grid, .{ 256, 1, 1 }, &.{ scores, &lq.rowce, &lq.thr, &ls.gmax, &ls.garg }, sp, @sizeOf(LmQ4SamplePush), 0);
            return false;
        }
        const est = if (self.lmq2) |*lq| &lq.est else scores;
        cmd.dispatch(&self.pipes.lmq4_sample_top, grid, .{ 256, 1, 1 }, &.{ est, &ls.gmax, &ls.garg }, sp, @sizeOf(LmQ4SamplePush), 0);
        return true;
    }

    /// The exact logits of the rows that can reach `tau`, into `all`.
    /// `shared`: a row several tokens list is read once.
    fn sampleCandDispatch(self: *ForwardCuda, cmd: *command.CudaCommand, x: *const CudaBuffer, scores: *const CudaBuffer, tau: *const CudaBuffer, count: *const CudaBuffer, sp: *const LmQ4SamplePush, shared: bool) void {
        const ls = &self.lmq4_sample.?;
        const head = self.model.get("output.weight").?;
        const grid = [3]u32{ ceilDiv(sp.V, 256), 1, 1 };
        if (self.lmq2) |*lq| {
            const push = LmQ2Push{ .V = sp.V, .T = sp.T, .flags = 0, .rows = (sp.V + 31) / 32 * 32 };
            const pipe = &self.pipes.lmq2_cand[if (sp.T == 1) 0 else if (sp.T <= 4) 1 else 2];
            cmd.dispatch(pipe, grid, .{ 256, 1, 1 }, &.{ &lq.codes, &lq.fine, &lq.input, scores, &lq.est, tau, &head.gpu_buffer, x, &ls.all, count }, &push, @sizeOf(LmQ2Push), 0);
            return;
        }
        const lq = &self.lmq4.?;
        const pipe = if (shared) &self.pipes.lmq4_sample_cand_rows else &self.pipes.lmq4_sample_cand;
        cmd.dispatch(pipe, grid, .{ 256, 1, 1 }, &.{ scores, &lq.rowce, &lq.thr, tau, &head.gpu_buffer, x, &ls.all, count }, sp, @sizeOf(LmQ4SamplePush), 0);
    }

    /// A slot pass's candidate lists, into sample rows 0 .. T: row r's for
    /// `samplers[r]`, with the ranks and margin that sampler's request takes
    /// decoding alone (headSampleDispatch at T = 1), so the list does not
    /// depend on the other rows; a null row decodes greedily and lists
    /// nothing. headArgmaxDispatch with `sampled` over the same `T` rows of
    /// `x` into `scores` must be recorded just before: these launches read
    /// its pass 1 scores and thresholds.
    fn headSampleRowsDispatch(self: *ForwardCuda, cmd: *command.CudaCommand, x: *const CudaBuffer, scores: *const CudaBuffer, samplers: []const ?*candidate_sampler.Sampler) void {
        const T: u32 = @intCast(samplers.len);
        std.debug.assert(T >= 1 and T <= lmq4_max_t);
        const ls = &self.lmq4_sample.?;
        const head = self.model.get("output.weight").?;
        const V = self.d.vocab;
        var rp = LmQ4SampleRowsPush{ .V = V, .K = self.d.n_embd, .T = T, .cap = lmq4_sample_cap };
        for (samplers, 0..) |sampler, r| if (sampler) |s| {
            // The slot's rows before this one are drawn first.
            var ahead: u32 = 0;
            for (samplers[0..r]) |other| ahead += @intFromBool(other == s);
            const ranks = s.listRanksAfter(ahead);
            // A rank of 0 would read as a greedy row; listRanks never gives one.
            rp.k[r] = @max(ranks.k, 1);
            rp.anchor[r] = ranks.anchor;
            rp.margin[r] = s.logitMargin();
        };
        // The kernels before and after tau read no row's settings: only T and V.
        const sp = LmQ4SamplePush{ .V = V, .K = self.d.n_embd, .T = T, .k = 0, .cap = lmq4_sample_cap, .margin = 0, .anchor = 0 };
        const top = self.sampleTopDispatch(cmd, scores, &sp);
        const tau_pipe = if (top) &self.pipes.lmq4_sample_tau_top_rows else &self.pipes.lmq4_sample_tau_rows;
        cmd.dispatch(tau_pipe, .{ T, 1, 1 }, .{ 1024, 1, 1 }, &.{ &ls.gmax, &ls.garg, self.headThreshold(), &head.gpu_buffer, x, &ls.tau, &ls.count, &ls.listed }, &rp, @sizeOf(LmQ4SampleRowsPush), 0);
        self.sampleCandDispatch(cmd, x, scores, &ls.tau, &ls.count, &sp, self.use_slot_sample_shared);
        if (self.use_sample_select_tau) {
            cmd.dispatch(&self.pipes.lmq4_sample_select_tau_rows, .{ T, 1, 1 }, .{ 1024, 1, 1 }, &.{ &ls.all, &ls.count, &ls.tau, &ls.cand, &ls.listed }, &rp, @sizeOf(LmQ4SampleRowsPush), 0);
        } else {
            cmd.dispatch(&self.pipes.lmq4_sample_select_rows, .{ T, 1, 1 }, .{ 1024, 1, 1 }, &.{ &ls.all, &ls.count, &ls.cand, &ls.listed }, &rp, @sizeOf(LmQ4SampleRowsPush), 0);
        }
    }

    /// Queue the copy of sample rows 0 .. rows to the host behind the
    /// dispatches; the caller's stream sync completes it.
    fn queueSampleReadback(self: *ForwardCuda, rows: u32) void {
        const ls = &self.lmq4_sample.?;
        buffer.downloadAsync(self.ctx, &ls.count, std.mem.sliceAsBytes(ls.host_count[0..rows]));
        buffer.downloadAsync(self.ctx, &ls.listed, std.mem.sliceAsBytes(ls.host_listed[0..rows]));
        buffer.downloadAsync(self.ctx, &ls.cand, std.mem.sliceAsBytes(ls.host_cand[0 .. @as(usize, rows) * lmq4_sample_cap]));
    }

    /// After the readback, sample rows 0 .. T in order into `out`. Row t's
    /// sample is compared with `drafts[t]` while t < drafts.len, and sampling
    /// stops after the first row that differs (later rows are left 0), so each
    /// emitted token takes one draw. `x` holds the rows (stride n_embd) for a
    /// token whose list overflowed, which the full head then scores.
    fn sampleRows(self: *ForwardCuda, s: *candidate_sampler.Sampler, x: *const CudaBuffer, T: u32, drafts: []const u32, out: []u32) !void {
        @memset(out[0..T], 0);
        for (0..T) |t| {
            const token = try self.drawSampleRow(s, x, @intCast(t));
            out[t] = token;
            if (t >= drafts.len or token != drafts[t]) break;
        }
    }

    /// After the readback, draw sample row `t`'s token with `s`. `x` holds
    /// the rows (stride n_embd) for a list that overflowed, which the full
    /// head then scores.
    fn drawSampleRow(self: *ForwardCuda, s: *candidate_sampler.Sampler, x: *const CudaBuffer, t: u32) !u32 {
        const ls = &self.lmq4_sample.?;
        const n = ls.host_listed[t];
        s.stats.add(ls.host_count[t], n);
        const listed = ls.host_cand[@as(usize, t) * lmq4_sample_cap ..][0..@min(n, lmq4_sample_cap)];
        if (ls.check and n > 0 and n <= lmq4_sample_cap) try self.checkCandidates(s, x, t, listed);
        if (n == 0 or n > lmq4_sample_cap) {
            s.stats.overflows += 1;
            return s.draw(try self.fullHeadCandidates(x, t));
        }
        return s.draw(listed);
    }

    /// ZINC_SAMPLE_CHECK: the list must hold, with the full head's exact
    /// values, each of the full head's top k rows that lies within the margin
    /// of its best (the rest are less than e^-30 as likely). Logs and counts
    /// a list that does not.
    fn checkCandidates(self: *ForwardCuda, s: *candidate_sampler.Sampler, x: *const CudaBuffer, t: u32, listed: []const candidate_sampler.Candidate) !void {
        // Copy the list first: the full head shares no buffer with it, but
        // sorting in place would reorder what the sampler sees.
        const mine = try self.allocator.dupe(candidate_sampler.Candidate, listed);
        defer self.allocator.free(mine);
        const full = try self.fullHeadCandidates(x, t);
        const all = try self.allocator.dupe(candidate_sampler.Candidate, full);
        defer self.allocator.free(all);
        const order = struct {
            fn f(_: void, a: candidate_sampler.Candidate, b: candidate_sampler.Candidate) bool {
                return a.value > b.value or (a.value == b.value and a.row < b.row);
            }
        }.f;
        std.mem.sort(candidate_sampler.Candidate, all, {}, order);
        std.mem.sort(candidate_sampler.Candidate, mine, {}, order);
        const k = @min(s.params.effectiveTopK(), all.len);
        const floor = all[0].value - s.logitMargin();
        var required: usize = 0;
        while (required < k and all[required].value >= floor) required += 1;
        var ok = mine.len >= required;
        if (ok) for (all[0..required], mine[0..required]) |a, b| {
            if (a.row != b.row or a.value != b.value) ok = false;
        };
        if (!ok) {
            s.stats.check_failures += 1;
            log.err("sampling check: row {d}: a list of {d} lacks part of the full head's top {d} within the margin", .{ t, mine.len, required });
        }
    }

    /// Every vocabulary row of `x` row `t` through the full head, as
    /// candidates: the fallback for a list that overflowed (or found no
    /// finite logit). Synchronous.
    fn fullHeadCandidates(self: *ForwardCuda, x: *const CudaBuffer, t: u32) ![]const candidate_sampler.Candidate {
        const ls = &self.lmq4_sample.?;
        const d = self.d;
        const head = self.model.get("output.weight").?;
        if (ls.host_full.len == 0) ls.host_full = try buffer.allocHost(f32, d.vocab);
        if (ls.full.len == 0) ls.full = try self.allocator.alloc(candidate_sampler.Candidate, d.vocab);
        var cmd = try command.beginCommand(self.ctx);
        if (t != 0 or x.handle != self.norm_buf.handle) {
            var row = try buffer.aliasBuffer(x, @as(usize, t) * d.n_embd * @sizeOf(f32), @as(usize, d.n_embd) * @sizeOf(f32));
            defer buffer.freeBuffer(&row);
            self.copyDispatch(&cmd, &row, &self.norm_buf, d.n_embd);
        }
        self.lmHeadDispatch(&cmd, &head.gpu_buffer, head.info.type_, false);
        buffer.downloadAsync(self.ctx, &self.logits_buf, std.mem.sliceAsBytes(ls.host_full));
        cmd.commitAndWait();
        self.logits_stale = false;
        try self.checkExecution();
        for (ls.full, ls.host_full, 0..) |*c, v, i| c.* = .{ .value = v, .row = @intCast(i) };
        log.debug("sampling: candidate list overflowed; scored the full head", .{});
        return ls.full;
    }

    fn argmaxDispatch(self: *ForwardCuda, cmd: *command.CudaCommand, out: *const CudaBuffer) void {
        self.argmaxDispatchFrom(cmd, &self.logits_buf, out);
    }

    fn argmaxDispatchFrom(self: *ForwardCuda, cmd: *command.CudaCommand, logits: *const CudaBuffer, out: *const CudaBuffer) void {
        self.argmaxDispatchFromN(cmd, logits, out, self.d.vocab);
    }

    fn argmaxDispatchFromN(self: *ForwardCuda, cmd: *command.CudaCommand, logits: *const CudaBuffer, out: *const CudaBuffer, n: u32) void {
        if (self.use_argmax_v2) {
            const push = ArgmaxV2Push{ .N = n, .partials = 128 };
            cmd.dispatch(&self.pipes.argmax_partials, .{ 128, 1, 1 }, .{ 256, 1, 1 }, &.{ logits, &self.argmax_partial_buf }, &push, @sizeOf(ArgmaxV2Push), 0);
            cmd.dispatch(&self.pipes.argmax_finalize, .{ 1, 1, 1 }, .{ 128, 1, 1 }, &.{ &self.argmax_partial_buf, out }, &push, @sizeOf(ArgmaxV2Push), 0);
        } else {
            const push = ArgmaxPush{ .N = n };
            cmd.dispatch(&self.pipes.argmax, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &.{ logits, out }, &push, @sizeOf(ArgmaxPush), 0);
        }
    }

    fn deltaNetDecodeDispatch(
        self: *ForwardCuda,
        cmd: *command.CudaCommand,
        wdt: *const LoadedTensor,
        wa: *const LoadedTensor,
        state: *const CudaBuffer,
        prepared: bool,
    ) void {
        const d = self.d;
        if (self.use_decode_ssm_col_warp and d.d_state == d.head_v_dim and d.d_state <= 128) {
            if (!prepared) {
                const prep = DeltaNetPreparePush{
                    .dt_rank = d.dt_rank,
                    .d_state = d.d_state,
                    .n_group = d.n_group,
                    .ssm_a_is_f16 = boolU32(wa.info.type_ == .f16),
                    .dt_bias_is_f16 = boolU32(wdt.info.type_ == .f16),
                    .has_dt_bias = 1,
                    .has_ssm_a = 1,
                    .n_tok = 1,
                    .conv_stride_tok = d.conv_channels,
                    .ab_stride_tok = d.dt_rank,
                };
                cmd.dispatch(&self.pipes.ssm_delta_net_prepare, .{ d.n_group, 1, 1 }, .{ d.d_state, 1, 1 }, &.{ &self.swiglu_buf, &wdt.gpu_buffer, &self.router_buf, &self.down_buf, &wa.gpu_buffer }, &prep, @sizeOf(DeltaNetPreparePush), 0);
            }
            const scan = DeltaNetColWarpPush{
                .dt_rank = d.dt_rank,
                .head_v_dim = d.head_v_dim,
                .d_state = d.d_state,
                .n_group = d.n_group,
                .n_tok = 1,
                .conv_stride_tok = d.conv_channels,
                .ab_stride_tok = d.dt_rank,
                .y_stride_tok = d.d_inner,
                .fast_reduce = boolU32(self.use_decode_ssm_fast),
            };
            // Qwen4 decodes with the register-tiled scan its prefill uses (same
            // lanes per column, so the same arithmetic): a wave holds several
            // state columns, so the token's two dot products need one shuffle
            // instead of full-wave reductions. 1 and 4 lanes measured no faster.
            const regs_lpc = envU32("ZINC_SSM_REGS_DECODE", if (self.q4 != null) 2 else 0);
            const regs_idx: ?usize = switch (regs_lpc) {
                1 => 0,
                2 => 1,
                4 => 2,
                else => null,
            };
            if (regs_idx != null and d.d_state == 128 and d.head_v_dim == 128) {
                cmd.dispatch(&self.pipes.ssm_delta_net_regs[regs_idx.?], .{ d.dt_rank, 4 * regs_lpc, 1 }, .{ 32, 1, 1 }, &.{ &self.swiglu_buf, &self.router_buf, &self.down_buf, state, &self.attn_out_buf }, &scan, @sizeOf(DeltaNetColWarpPush), 0);
                return;
            }
            cmd.dispatch(&self.pipes.ssm_delta_net_col_warp, .{ d.dt_rank, ceilDiv(d.head_v_dim, 4), 1 }, .{ 32, 4, 1 }, &.{ &self.swiglu_buf, &self.router_buf, &self.down_buf, state, &self.attn_out_buf }, &scan, @sizeOf(DeltaNetColWarpPush), 0);
            return;
        }
        const scan = DeltaNetPush{
            .d_inner = d.d_inner,
            .dt_rank = d.dt_rank,
            .head_v_dim = d.head_v_dim,
            .d_state = d.d_state,
            .n_group = d.n_group,
            .ssm_a_is_f16 = boolU32(wa.info.type_ == .f16),
            .dt_bias_is_f16 = boolU32(wdt.info.type_ == .f16),
            .has_dt_bias = 1,
            .has_ssm_a = 1,
            .n_tok = 1,
            .conv_stride_tok = d.conv_channels,
            .ab_stride_tok = d.dt_rank,
            .y_stride_tok = d.d_inner,
            .preprocessed = 0,
        };
        cmd.dispatch(&self.pipes.ssm_delta_net, .{ d.dt_rank, d.head_v_dim, 1 }, .{ d.head_v_dim, 1, 1 }, &.{ &self.swiglu_buf, &wdt.gpu_buffer, &self.router_buf, &self.down_buf, &wa.gpu_buffer, state, &self.attn_out_buf }, &scan, @sizeOf(DeltaNetPush), 0);
    }

    fn dmmvQ4PairDispatch(
        self: *ForwardCuda,
        cmd: *command.CudaCommand,
        w0: *const CudaBuffer,
        w1: *const CudaBuffer,
        x: *const CudaBuffer,
        y0: *const CudaBuffer,
        y1: *const CudaBuffer,
        M0: u32,
        M1: u32,
        K: u32,
        q8_ready: bool,
    ) void {
        const push = DmmvPairPush{ .M0 = M0, .M1 = M1, .K = K, .pair_reduce = boolU32(self.use_q4_pair_reduce) };
        if (self.use_decode_q8_q4_pair and (M0 >= 4096 or self.q8_kv_arith) and self.hasDecodeQ8Scratch() and (K & 255) == 0) {
            if (!q8_ready) {
                const qp = QuantActPush{ .K = K, .T = 1 };
                cmd.dispatch(&self.pipes.quantize_act_q8, .{ ceilDiv(K, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ x, &self.batch.?.act_q8 }, &qp, @sizeOf(QuantActPush), 0);
            }
            cmd.dispatch(&self.pipes.dmmv_q4k_pair_q8, .{ @max(M0, M1), 1, 1 }, .{ self.q8DecodeBlock(.q4_k), 1, 1 }, &.{ w0, w1, &self.batch.?.act_q8, y0, y1 }, &push, @sizeOf(DmmvPairPush), 0);
        } else {
            cmd.dispatch(&self.pipes.dmmv_q4k_pair, .{ @max(M0, M1), 1, 1 }, .{ dmmv_fast_block, 1, 1 }, &.{ w0, w1, x, y0, y1 }, &push, @sizeOf(DmmvPairPush), 0);
        }
    }

    /// Multi-row verifier projection pair using the packed Q8 activation that
    /// rmsNormPrefillDispatch already produced. The paired kernel shares each
    /// activation load between the two Q4_K matrices and all speculative rows.
    fn dmmvQ4PairQ8Spec(
        self: *ForwardCuda,
        cmd: *command.CudaCommand,
        w0: *const CudaBuffer,
        w1: *const CudaBuffer,
        y0: *const CudaBuffer,
        y1: *const CudaBuffer,
        M0: u32,
        M1: u32,
        K: u32,
        T: u32,
    ) void {
        const push = DmmvPairPush{ .M0 = M0, .M1 = M1, .K = K, .pair_reduce = boolU32(self.use_q4_pair_reduce) };
        const v2 = q4kBtokV2On();
        const pipe: *CudaPipeline = switch (T) {
            2 => if (v2) &self.pipes.dmmv_q4k_pair_q8_btok2_v2 else &self.pipes.dmmv_q4k_pair_q8_btok2,
            3 => if (v2) &self.pipes.dmmv_q4k_pair_q8_btok3_v2 else &self.pipes.dmmv_q4k_pair_q8_btok3,
            4 => if (v2) &self.pipes.dmmv_q4k_pair_q8_btok4_v2 else &self.pipes.dmmv_q4k_pair_q8_btok4,
            else => unreachable,
        };
        cmd.dispatch(pipe, .{ @max(M0, M1), 1, 1 }, .{ if (v2) 32 else dmmv_fast_block, 1, 1 }, &.{ w0, w1, &self.batch.?.act_q8, y0, y1 }, &push, @sizeOf(DmmvPairPush), 0);
    }

    /// Effort 28: GPU-side stacked-MoE expert matvec over all `n_used` experts in
    /// ONE launch (block g handles expert e=g/M, row=g%M; the chosen expert id is
    /// read GPU-side from `ids`). Picks the `dmmv_*_experts` kernel by weight quant
    /// (q4_k/q5_k/q6_k); the per-row math equals `dmmvDispatch` on x[e] bit-for-bit,
    /// so the async path stays token-identical to the host-id fallback. `w.info.type_`
    /// must be `expertsSupported`. x is shared (x_stride=0) for gate/up or per-expert
    /// (x_stride=K) for down; output is slot-major y[e*M + row].
    fn expertsDispatch(self: *ForwardCuda, cmd: *command.CudaCommand, w: *const LoadedTensor, x: *const CudaBuffer, y: *const CudaBuffer, ids: *const CudaBuffer, M: u32, K: u32, slice: u32, x_stride: u32, n_used: u32) void {
        const p = ExpertsPush{ .M = M, .K = K, .slice = slice, .x_stride = x_stride, .n_used = n_used };
        const pipe = self.expertsPipe(w.info.type_) orelse unreachable; // gated by expertsSupported(w.info.type_)
        cmd.dispatch(pipe, .{ n_used * M, 1, 1 }, .{ 64, 1, 1 }, &.{ &w.gpu_buffer, x, y, ids }, &p, @sizeOf(ExpertsPush), 0);
    }
};

/// The decode position `ZINC_Q4_DIAG_POS` names for `q4DiagDump`, if any.
fn q4DiagPos() ?u32 {
    const v = host_io.getenv("ZINC_Q4_DIAG_POS") orelse return null;
    return std.fmt.parseInt(u32, std.mem.trim(u8, v, " \n\r\t"), 10) catch null;
}

// Effort 28: the B==1 decodeBatch matvec fast path is default-ON (opt out
// ZINC_BATCH_B1_MATVEC=0/off/false/no — the SAME env knob as the gemma path).
fn b1MatvecOn() bool {
    const v = host_io.getenv("ZINC_BATCH_B1_MATVEC") orelse return true;
    return !(std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "off") or
        std.ascii.eqlIgnoreCase(v, "false") or std.ascii.eqlIgnoreCase(v, "no"));
}

// Effort 28: the small-B (2..8) token-batch matvec (btok + MoE launch-collapse +
// shared-expert batching) is now DEFAULT-ON (opt out with ZINC_BATCH_MROW=0/off/
// false/no). Flipped 2026-06-15 after the clean-window head-to-head gate:
// ZINCM (mrow ON) clean-beats ZINC0 (mrow OFF) at every batched B — B=2/4/8 medians
// 34.76/48.02/60.33 vs 8.40/16.97/26.36 tok/s (4.14×/2.83×/2.29×), with NO
// regression at B=1 (mrow only engages for 2≤B≤8). The batched mrow-ON path is
// token-identical to N-serial (proven every cycle), so the default flip just makes
// the validated-better path the serving default; the serial decodeStep/prefill path
// never sets decode_mrow → catalog correctness is unaffected by construction.
fn mrowMatvecOn() bool {
    const v = host_io.getenv("ZINC_BATCH_MROW") orelse return true;
    return !(std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "off") or
        std.ascii.eqlIgnoreCase(v, "false") or std.ascii.eqlIgnoreCase(v, "no"));
}

// Effort 28: the MoE shared-expert batching is default-ON (opt out with
// ZINC_BATCH_MOE_SHARED=0/off/false/no) — it is token-identical, so unlike the
// opt-in matvec levers it ships on. The env knob exists for the in-process A/B.
fn moeSharedBatchedOn() bool {
    const v = host_io.getenv("ZINC_BATCH_MOE_SHARED") orelse return true;
    return !(std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "off") or
        std.ascii.eqlIgnoreCase(v, "false") or std.ascii.eqlIgnoreCase(v, "no"));
}

fn isFullAttn(L: u32, interval: u32) bool {
    return (L + 1) % interval == 0;
}

/// Head shapes the split decode attention kernels take.
fn attnSplitShape(d: Derived) bool {
    return d.head_dim <= 256 and d.head_dim % 4 == 0 and d.n_head / d.n_kv_head <= 8;
}

/// Alias token `t`'s row of a token-major [T, width] f32 buffer (Effort 26 T0).
/// The returned buffer does not own its handle — free it (wrapper only) after
/// the dispatches that read it; the device memory belongs to `buf`.
fn aliasRow(buf: *const CudaBuffer, t: u32, width: u32) !CudaBuffer {
    return buffer.aliasBuffer(buf, @as(usize, t) * width * @sizeOf(f32), @as(usize, width) * @sizeOf(f32));
}

/// Say what to change when the scratch a long Qwen4 context requires (its
/// prefill batch, with sparse attention's F16 staging under
/// ZINC_QSA_DIRECT_KV=0) cannot be allocated.
fn logSparseScratchDoesNotFit(state: *const qwen4_cuda.State, max_ctx: u32, free_mib: u64) void {
    if (state.sparseStagingBytes() == 0) {
        log.err("Qwen4's prefill scratch does not fit in the {d} MiB of device memory free ({d} MiB of it kept for run-time kernel loads) at {d} context tokens: pass a smaller -c", .{
            free_mib, runtime_headroom / (1024 * 1024), max_ctx,
        });
        return;
    }
    log.err("Qwen4's prefill scratch, with {d} MiB of block-sparse attention staging, does not fit in the {d} MiB of device memory free ({d} MiB of it kept for run-time kernel loads) at {d} context tokens: pass a smaller -c", .{
        state.sparseStagingBytes() / (1024 * 1024), free_mib, runtime_headroom / (1024 * 1024), max_ctx,
    });
}

/// Device memory reserveRuntimeScratch leaves free for what loads lazily at
/// run time, chiefly hipBLASLt's code objects (about 1 MB each).
const runtime_headroom: usize = native_memory_estimate.runtime_headroom_bytes;

/// How many of `max_ctx` tokens' K/V device memory holds, the rest going to
/// system memory once a conversation is that long (paged_rows.PagedRows): all
/// of them unless this is a Q8 Qwen4 cache that does not fit beside the
/// resident weights (native_memory_estimate.splitQwen4Context).
/// ZINC_KV_DEVICE_TOKENS sets the number, to compare a split cache with a whole
/// one at the same context.
/// @returns `error.KvCacheDoesNotFit`, with the reason logged, when the system
/// has too little memory available for its part.
fn kvDeviceTokens(ctx: ?*shim.CudaCtx, model: *const loader.Model, format: kv_storage.Format, max_ctx: u32) !u32 {
    if (comptime !is_rocm or is_level_zero) return max_ctx;
    if (model.config.architecture != .qwen4 or format != .q8) return max_ctx;
    const estimate = native_memory_estimate;
    // The expert cache gives up slots for K/V rows, all but the fewest it needs.
    const free = shim.cuda_free_memory(ctx) -| if (model.expert_pool) |*pool| pool.expertBytes() * estimate.RocmWeightPlacement.expert_cache_min_slots else 0;
    var split = (try estimate.splitQwen4Context(model.config, max_ctx, free)) orelse return max_ctx;
    const forced = std.mem.alignForward(u32, envU32("ZINC_KV_DEVICE_TOKENS", 0), paged_rows.step);
    if (forced > 0 and forced < max_ctx) split = try estimate.qwen4KvSplit(model.config, max_ctx, forced);
    if (split.host_bytes == 0) return max_ctx;
    const mib = 1024 * 1024;
    if (host_memory.available()) |available| if (split.host_bytes +| estimate.qwen4_split_host_reserve_bytes > available) {
        log.err("{d} context tokens keep {d} MiB of K/V in system memory, which has {d} MiB available ({d} MiB of it stay free): pass a smaller -c", .{
            max_ctx, split.host_bytes / mib, available / mib, estimate.qwen4_split_host_reserve_bytes / mib,
        });
        return error.KvCacheDoesNotFit;
    };
    log.info("KV cache: the first {d} tokens in device memory; a longer conversation takes system memory as it grows, up to {d} MiB for the other {d}", .{ split.device_tokens, split.host_bytes / mib, max_ctx - split.device_tokens });
    return split.device_tokens;
}

comptime {
    std.debug.assert(native_memory_estimate.qwen4_split_granule % paged_rows.step == 0);
}

/// Request slots that share memory begin at multiples of so many positions, so
/// that no page belongs to two of them: 18 MiB of K, 2 MiB of pooled and 8 MiB
/// of raw index keys.
const slot_page_rows: u32 = 32768;
comptime {
    for ([_]usize{ 576, 256 / 4, 256 }) |bytes| std.debug.assert(slot_page_rows * bytes % buffer.map_page == 0);
}

/// Most steps of K/V that change places when a prompt starts (fetchSlotRows):
/// each takes a few tens of milliseconds, and leaves a token at most the reads
/// of 26 MB over the bus.
const slot_exchanges: u32 = 4;

/// The next `size` bytes of the layers' block, owned by `guard` until the engine is up.
fn layerView(guard: anytype, block: *buffer.Block, size: usize) !CudaBuffer {
    return guard.own(try block.take(size));
}

/// Say what to change when an attention layer's KV cache cannot be allocated.
fn logKvDoesNotFit(format: kv_storage.Format, max_ctx: u32) void {
    log.err("the {s} KV cache for {d} context tokens does not fit in device memory: pass a smaller -c{s}", .{
        @tagName(format), max_ctx, if (format == .f32 and is_rocm) ", or ZINC_KV_CACHE=q8 for a ROCm Qwen model" else "",
    });
}

/// Effort 26 T0: cuBLAS dense-prefill GEMM defaults ON; opt out with
/// ZINC_BATCHED_CUBLAS=0/off/false/no (the A/B kill-switch to the matvec path).
fn cublasDefaultOn() bool {
    const v = host_io.getenv("ZINC_BATCHED_CUBLAS") orelse return true;
    return !(std.mem.eql(u8, v, "0") or std.mem.eql(u8, v, "off") or std.mem.eql(u8, v, "false") or std.mem.eql(u8, v, "no"));
}

/// Pre-quantized activation GEMM is the measured ROCm default for Q4/Q5/Q6
/// prefill. CUDA keeps it opt-in. ZINC_PREFILL_Q8 remains an A/B opt-out/opt-in.
fn prefillQ8On() bool {
    // The ROCm Q8 prefill GEMMs are gfx12 WMMA; Level Zero does not build them.
    if (is_level_zero) return false;
    const v = host_io.getenv("ZINC_PREFILL_Q8") orelse return is_rocm;
    return !(std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "off") or
        std.ascii.eqlIgnoreCase(v, "false") or std.ascii.eqlIgnoreCase(v, "no"));
}

/// Packed-Q8 two-token verifier. Q4_K and Q6_K are the measured/default pair
/// for Qwen3.8 Q4_K_M: they preserve greedy decode's arithmetic partition and
/// beat the float btok verifier. The knobs remain available for clean A/Bs.
fn mtpQ8On() bool {
    const v = host_io.getenv("ZINC_MTP_Q8") orelse return is_rocm;
    return !(std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "off") or
        std.ascii.eqlIgnoreCase(v, "false") or std.ascii.eqlIgnoreCase(v, "no"));
}

/// Vocabulary rows the NextN draft head scores (0 or >= vocab = all of them).
fn mtpDraftVocabDefault() u32 {
    // The Zig 0.17 R9700 server matrix favors 96K: longer coding drafts
    // accept more proposals, offsetting the extra draft-head weight traffic.
    // The target still verifies against the complete vocabulary. CUDA keeps
    // its existing default until measured on NVIDIA hardware.
    return if (is_rocm) 98304 else 65536;
}

/// Qwen4's draft head scores the first 64K tokens: on the R9700 they accept
/// as many three-draft proposals as 96K at two thirds of the head's traffic.
const q4_mtp_draft_vocab: u32 = 65536;

fn mtpDraftVocabFor(vocab: u32, default_rows: u32) u32 {
    const n = envU32("ZINC_MTP_DRAFT_VOCAB", default_rows);
    return if (n == 0 or n >= vocab) vocab else n;
}

fn mtpQ8TypeOn(idx: usize) bool {
    if (!mtpQ8On() or idx >= 4) return false;
    const enabled = host_io.getenv("ZINC_MTP_Q8_TYPES") orelse "012";
    return std.mem.indexOfScalar(u8, enabled, @as(u8, '0') + @as(u8, @intCast(idx))) != null;
}

/// Precompute the Q/K normalization and activated gate/beta values once per
/// token/head before the state-compatible block delta-net scan. Measured ROCm
/// default; CUDA remains opt-in. ZINC_SSM_PREPARED is the A/B opt-out/opt-in.
fn ssmPreparedOn() bool {
    const v = host_io.getenv("ZINC_SSM_PREPARED") orelse return is_rocm;
    return !(std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "off") or
        std.ascii.eqlIgnoreCase(v, "false") or std.ascii.eqlIgnoreCase(v, "no"));
}

/// Four-column wave32 scan that preserves the block kernel's state layout and
/// exact reduction order. Measured ROCm default; CUDA remains opt-in.
fn ssmColWarpOn() bool {
    const v = host_io.getenv("ZINC_SSM_COL_WARP") orelse return is_rocm;
    return !(std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "off") or
        std.ascii.eqlIgnoreCase(v, "false") or std.ascii.eqlIgnoreCase(v, "no"));
}

/// One-reduction variant of the state-compatible column scan. This changes
/// only floating-point association. Measured ROCm default; CUDA remains opt-in.
fn ssmColWarpFastOn() bool {
    const v = host_io.getenv("ZINC_SSM_COL_WARP_FAST") orelse return is_rocm;
    return !(std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "off") or
        std.ascii.eqlIgnoreCase(v, "false") or std.ascii.eqlIgnoreCase(v, "no"));
}

/// Reuse one Q8 activation tile across adjacent projections with the same input
/// (Q/K/V, QKV/Z, or gate/up). Exact-work-elimination ROCm default; CUDA opt-in.
fn prefillQ8ReuseOn() bool {
    const v = host_io.getenv("ZINC_PREFILL_Q8_REUSE") orelse return is_rocm;
    return !(std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "off") or
        std.ascii.eqlIgnoreCase(v, "false") or std.ascii.eqlIgnoreCase(v, "no"));
}

/// Coalesced wave-per-key prefill attention. Measured ROCm default; CUDA keeps
/// the original reduction-order kernel unless explicitly enabled.
fn prefillAttnV2On() bool {
    const v = host_io.getenv("ZINC_ATTN_V2") orelse return is_rocm;
    return !(std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "off") or
        std.ascii.eqlIgnoreCase(v, "false") or std.ascii.eqlIgnoreCase(v, "no"));
}

/// Shape-specialized gfx12 Q8-WMMA token tiles derived from the reference MMQ
/// strategy. Measured ROCm default; CUDA remains opt-in.
fn prefillWmmaTilesOn() bool {
    const v = host_io.getenv("ZINC_PREFILL_WMMA_TILES") orelse return is_rocm;
    return !(std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "off") or
        std.ascii.eqlIgnoreCase(v, "false") or std.ascii.eqlIgnoreCase(v, "no"));
}

/// Measured 80-column gfx12 WMMA tile for prompts in (48, 80]. ROCm default;
/// retain a dedicated opt-out so future GPUs can compare the generic tile.
fn prefillWmmaT80On() bool {
    const v = host_io.getenv("ZINC_PREFILL_WMMA_T80") orelse return is_rocm;
    return !(std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "off") or
        std.ascii.eqlIgnoreCase(v, "false") or std.ascii.eqlIgnoreCase(v, "no"));
}

/// Reuse exact short-prompt WMMA shapes for the final partial tile of a long
/// prompt. Measured ROCm default; retain an opt-out for other gfx12 revisions.
fn prefillWmmaTailOn() bool {
    const v = host_io.getenv("ZINC_PREFILL_WMMA_TAIL") orelse return is_rocm;
    return !(std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "off") or
        std.ascii.eqlIgnoreCase(v, "false") or std.ascii.eqlIgnoreCase(v, "no"));
}

/// Direct Q4_K fragment loads reduce LDS pressure for the 48-column tile.
fn prefillWmmaQ4DirectOn() bool {
    return envFlag("ZINC_PREFILL_WMMA_Q4_DIRECT", is_rocm);
}

/// Q8_0 prefill tensor-core GEMM for shared-expert dense projections. DEFAULT-ON;
/// opt out with ZINC_PREFILL_Q8_TC=0/off/false/no to fall back to gemm_q8_0_tiled_v2.
fn q8TcLowsmemOn() bool {
    const v = host_io.getenv("ZINC_PREFILL_Q8_TC") orelse return true;
    return !(std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "off") or
        std.ascii.eqlIgnoreCase(v, "false") or std.ascii.eqlIgnoreCase(v, "no"));
}

/// Experimental fused Q4_K gate+up+SwiGLU prefill kernel. Opt-in because the
/// qwen35 short-core A/B on the 5090 regressed prefill versus the unfused
/// lowsmem TC path.
fn prefillGateUpSwigluOn() bool {
    const v = host_io.getenv("ZINC_PREFILL_GATE_UP_SWIGLU") orelse return false;
    return std.mem.eql(u8, v, "1") or std.ascii.eqlIgnoreCase(v, "on") or
        std.ascii.eqlIgnoreCase(v, "true") or std.ascii.eqlIgnoreCase(v, "yes");
}

/// Effort 29 T3: the B>27 serving-decode cuBLAS GEMM path. DEFAULT-ON; opt out
/// with ZINC_SERVE_CUBLAS=0/off/false/no (the A/B kill-switch back to the f32
/// tile GEMM). Only engages for B > serve_cublas_min_b, so the production B==1
/// decodeStep and the B≤27 btok serving path are untouched.
fn serveCublasOn() bool {
    const v = host_io.getenv("ZINC_SERVE_CUBLAS") orelse return true;
    return !(std.mem.eql(u8, v, "0") or std.mem.eql(u8, v, "off") or std.mem.eql(u8, v, "false") or std.mem.eql(u8, v, "no"));
}

/// Effort 29 T3 option-b: resident fp16 weight cache for the serving-decode
/// cuBLAS GEMMs. OPT-IN (ZINC_SERVE_WCACHE=1) — it removes the per-step dequant
/// round-trip but costs ~3.5× the Q4_K bytes in VRAM (a serving batch-capacity
/// trade), so unlike serve_cublas it does NOT default on.
fn serveWcacheOn() bool {
    const v = host_io.getenv("ZINC_SERVE_WCACHE") orelse return false;
    return std.mem.eql(u8, v, "1") or std.ascii.eqlIgnoreCase(v, "on") or
        std.ascii.eqlIgnoreCase(v, "true") or std.ascii.eqlIgnoreCase(v, "yes");
}

/// Effort 29 T2: token-batched qwen2-MoE prefill FFN. DEFAULT-ON; ZINC_QWEN_MOE_BATCHED=0
/// opts out to the per-token loop (the A/B baseline arm).
/// ZINC_LOGITS_HASH: log each decoded row's head input and score hashes.
fn logitsHashOn() bool {
    return host_io.getenv("ZINC_LOGITS_HASH") != null;
}

fn qwenMoeBatchedOn() bool {
    const v = host_io.getenv("ZINC_QWEN_MOE_BATCHED") orelse return true;
    return !(std.mem.eql(u8, v, "0") or std.mem.eql(u8, v, "off") or std.mem.eql(u8, v, "false") or std.mem.eql(u8, v, "no"));
}

/// LDS each four-wave block of a register scan reserves (deltaNetScan): with
/// 128 KiB a workgroup processor, no more blocks fit one than its even share of
/// the launch. A block can hold 64 KiB at most, so where there are fewer blocks
/// than processors two may still share one.
fn scanBlockLds(blocks: u32, wgps: u32) u32 {
    const share = @max(1, ceilDiv(blocks, wgps));
    return @min(64 * 1024, (128 * 1024 / share) & ~@as(u32, 1023));
}

test "a register scan's blocks reserve what keeps every workgroup processor at its even share" {
    try std.testing.expectEqual(@as(u32, 64 * 1024), scanBlockLds(2 * 32, 32)); // Qwen4 on 32 processors
    try std.testing.expectEqual(@as(u32, 42 * 1024), scanBlockLds(2 * 48, 32)); // Qwen 3.8 27B
    try std.testing.expectEqual(@as(u32, 64 * 1024), scanBlockLds(2 * 8, 32));
    for (1..129) |blocks| for ([_]u32{ 16, 28, 32, 48 }) |wgps| {
        const share = ceilDiv(@intCast(blocks), wgps);
        const lds = scanBlockLds(@intCast(blocks), wgps);
        try std.testing.expect(share * lds <= 128 * 1024);
        if (share > 1) try std.testing.expect((share + 1) * lds > 128 * 1024);
    };
}

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

// Below these the per-(row, token) matvec launches too little work for a BLAS
// call to pay off (and M = 1 is the shared-expert gate scalar). Measured on
// Qwen 3.6 35B-A3B: +9% prefill at 153 tokens, +11% at 315, -2% at 35.
const f32_blas_min_t: u32 = 64;
const f32_blas_min_m: u32 = 16;

/// Qwen4 prefill chunk. Its activations take about 0.7 MB per token (the
/// hyper-connection streams are 4x the hidden size), so prefillBatched shrinks
/// the chunk when the scratch does not fit. 2048 beat 1024 by 5% at 1500 tokens.
const qwen4_prefill_chunk: u32 = 2048;
/// Positions a prompt gets K/V memory for past its own, so that most replies do
/// not stop for more (ForwardCuda.setRows).
const reply_rows: u32 = 2048;

/// Q4_K packed-Q8 verifier work split (kernels.cu, zinc_dmmv_q4k_q8_btok_v2):
/// one wave per row and 16 contiguous weight bytes per lane with the next
/// super-block prefetched. Verify -0.9 ms/cycle on Qwen 3.8 27B (R9700);
/// ZINC_Q4K_BTOK_V2=0 restores the v1 kernels.
fn q4kBtokV2On() bool {
    return envFlag("ZINC_Q4K_BTOK_V2", true);
}

/// Qwen4 verifies keep the recurrent state before them and each row's update
/// vectors (ssm_decode_fused_pp) instead of the state after every row, and a
/// rejection replays the accepted rows (ssm_state_rollback): the same bits
/// for a fraction of the writes, and no recurrent history rows.
/// ZINC_SSM_PINGPONG=0 keeps the history rows. Read when MTP state is set up.
fn ssmPingPongOn() bool {
    return envFlag("ZINC_SSM_PINGPONG", true);
}

/// A rejected ping-pong verify leaves its replay to the next verify's scan
/// (ssm_decode_fused_pp_replay) instead of an ssm_state_rollback launch per
/// layer right away: the same bits, one launch and one state read and write
/// fewer per layer. ZINC_SSM_ROLLBACK_FOLD=0 replays at once.
fn ssmRollbackFoldOn() bool {
    return envFlag("ZINC_SSM_ROLLBACK_FOLD", true);
}

/// A grouped Qwen4 verify's Q4_K down projection: dmmv_q4k_experts_down_grouped,
/// one dequantization per distinct expert row, rather than a row per token
/// (the same bits). ZINC_MOE_DOWN_GROUPED=0 keeps the per-token kernel.
fn downGroupedOn() bool {
    return envFlag("ZINC_MOE_DOWN_GROUPED", true);
}

/// The grouped Q4_K expert kernels' _v2 pair (the same bits). Default on
/// ROCm, where its shared scales and DPP sums exist; elsewhere it compiles
/// to the original arithmetic and stays off. ZINC_MOE_GROUPED_V2=0 keeps
/// the original pair.
fn groupedV2On() bool {
    return envFlag("ZINC_MOE_GROUPED_V2", is_rocm and !is_level_zero);
}

/// Qwen4 MTP catch-up of three or more tokens: eh_proj as one four-row btok
/// launch per token rather than one single-row btok launch over every row,
/// with the same bits. ZINC_MTP_CATCHUP_SPLIT=0 keeps the single launch.
fn catchupSplitOn() bool {
    return envFlag("ZINC_MTP_CATCHUP_SPLIT", true);
}

/// Queue an MTP cycle's drafts back to back, each embedding the previous
/// draft's argmax on the device, and wait once. ZINC_MTP_DRAFT_CHAIN=0 waits
/// after every draft, as it does for the other models' MTP heads.
fn draftChainOn() bool {
    return envFlag("ZINC_MTP_DRAFT_CHAIN", true);
}

/// Convert weights to F16 with a block of values a lane instead of one
/// (dequant_q8_0_to_f16_blocks, bf16_to_f16_x8): the same bits on ROCm, where
/// it was measured. ZINC_F16_CONVERT_WIDE=0 keeps the one-value kernels.
fn f16ConvertWide() bool {
    return is_rocm and !is_level_zero and envFlag("ZINC_F16_CONVERT_WIDE", true);
}

fn envFlag(name: []const u8, default: bool) bool {
    const value = host_io.getenv(name) orelse return default;
    return !(std.mem.eql(u8, value, "0") or std.ascii.eqlIgnoreCase(value, "off") or
        std.ascii.eqlIgnoreCase(value, "false") or std.ascii.eqlIgnoreCase(value, "no"));
}

fn envU32(name: []const u8, default: u32) u32 {
    const value = host_io.getenv(name) orelse return default;
    return std.fmt.parseUnsigned(u32, std.mem.trim(u8, value, " \t\r\n"), 10) catch default;
}

/// T2 (qwen MoE port): grouped Tensor-core routed gate/up experts. DEFAULT-ON;
/// opt out with ZINC_MOE_TC=0/off/false/no (the A/B kill-switch to the matvec).
fn moeTcDefaultOn() bool {
    const v = host_io.getenv("ZINC_MOE_TC") orelse return true;
    return !(std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "off") or
        std.ascii.eqlIgnoreCase(v, "false") or std.ascii.eqlIgnoreCase(v, "no"));
}

/// T2: true only when ZINC_MOE_TC is an EXPLICIT truthy value → run the grouped TC
/// experts at ANY T (bypass moe_tc_min_t) so validate_catalog can exercise the path
/// with the short catalog prompt. Unset = default-on but T-gated; falsy = off.
fn moeTcForced() bool {
    const v = host_io.getenv("ZINC_MOE_TC") orelse return false;
    return !(std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "off") or
        std.ascii.eqlIgnoreCase(v, "false") or std.ascii.eqlIgnoreCase(v, "no"));
}

/// Prompt chunks shorter than this route MoE experts in 16-row tiles on ROCm;
/// longer ones use 64-row tiles (ZINC_MOE_ROUTE16_MAX_T). With 256 experts and
/// eight routes per token an expert averages T/32 rows, so 64-row tiles are
/// mostly padding below T = 1024: Qwen4 measured 16-row tiles 6.5% faster at
/// T = 512 and even at 1024. Other models keep their tuned 512.
/// The direct-A Q4_K expert GEMMs take their V2 form, which preloads weights
/// and runs the Q4_K min term on the F16 matrix cores (see kernels.cu; ROCm;
/// ZINC_MOE_DIRECT_V2=0 keeps the first form).
fn moeDirectV2On() bool {
    return is_rocm and envFlag("ZINC_MOE_DIRECT_V2", true);
}

/// Prompts shorter than this use 16-route expert tiles. The V2 64-route
/// kernel skips a tile's empty 16-route fragments, so for Qwen4 it wins from
/// 256 tokens (R9700: +0.5% at 256, +2.7% at 512, +4.3% at 768; 16-route
/// tiles lead by 0.4-0.6% at 32-128).
fn moeRoute16MaxT(qwen4_model: bool) u32 {
    return envU32("ZINC_MOE_ROUTE16_MAX_T", if (qwen4_model) 256 else 512);
}

/// A grouped expert GEMM's kernel, and the output rows and threads of a block.
const ExpertGemm = struct { pipe: *const CudaPipeline, rows: u32, threads: u32 };

/// `cmd.dispatch`, or with `beside` on ROCm `cmd.dispatchUnordered`: the kernel
/// may then run beside the launches since the last ordered one. The caller
/// guarantees that those neither write what it reads nor touch what it writes.
fn dispatchBeside(cmd: *command.CudaCommand, beside: bool, pipe: *const CudaPipeline, grid: [3]u32, block: [3]u32, bufs: []const *const CudaBuffer, push: *const anyopaque, push_size: usize, shared_bytes: u32) void {
    if (comptime is_rocm and !is_level_zero) {
        if (beside) return cmd.dispatchUnordered(pipe, grid, block, bufs, push, push_size, shared_bytes);
    }
    cmd.dispatch(pipe, grid, block, bufs, push, push_size, shared_bytes);
}

/// In how many parts by output row a prompt chunk's routed down projection and
/// its combine run (moeDownCombineParts). For 2,048 Qwen4 tokens the projection
/// writes 128 MiB, which the combine reads back from memory. In four parts it
/// finds each in the R9700's 64 MiB last-level cache, and runs beside the next
/// part's projection. ZINC_MOE_DOWN_PARTS sets the number; 1 keeps one launch
/// each.
fn moeDownParts(T: u32, n_used: u32, n_embd: u32) u32 {
    return wholeTileParts(envU32("ZINC_MOE_DOWN_PARTS", partsOfAtMost32MiB(@as(u64, T) * n_used * n_embd * @sizeOf(f32))), n_embd);
}

/// Four parts, or the two or one that suffice for parts of up to 32 MiB: more
/// launches than that cost time instead of saving it.
fn partsOfAtMost32MiB(bytes: u64) u32 {
    const mib = 1024 * 1024;
    return if (bytes > 64 * mib) 4 else if (bytes > 32 * mib) 2 else 1;
}

/// `parts` when that divides `rows` into whole 128-row tiles, else 1.
fn wholeTileParts(parts: u32, rows: u32) u32 {
    return if (parts > 0 and rows % 128 == 0 and rows / 128 % parts == 0) parts else 1;
}

test "a down projection is only split into whole tiles" {
    try std.testing.expectEqual(@as(u32, 4), wholeTileParts(4, 2048));
    try std.testing.expectEqual(@as(u32, 1), wholeTileParts(3, 2048));
    try std.testing.expectEqual(@as(u32, 1), wholeTileParts(0, 2048));
    try std.testing.expectEqual(@as(u32, 1), wholeTileParts(4, 2560 + 64));
    try std.testing.expectEqual(@as(u32, 1), wholeTileParts(32, 2048));
}

test "a chunk's down projection is split by the size of its output" {
    const per_token = 8 * 2048 * @sizeOf(f32); // Qwen4: eight experts a token
    try std.testing.expectEqual(@as(u32, 4), partsOfAtMost32MiB(2048 * per_token));
    try std.testing.expectEqual(@as(u32, 4), partsOfAtMost32MiB(1025 * per_token));
    try std.testing.expectEqual(@as(u32, 2), partsOfAtMost32MiB(1024 * per_token));
    try std.testing.expectEqual(@as(u32, 1), partsOfAtMost32MiB(512 * per_token));
}

/// The routed experts' padded order finds each expert's first tile with a
/// block scan instead of one thread's loop, on ROCm where it is measured:
/// the same tiles (ZINC_MOE_ORDER_SCAN=0 keeps the loop).
fn orderScanOn() bool {
    return is_rocm and !is_level_zero and envFlag("ZINC_MOE_ORDER_SCAN", true);
}

/// T2 (qwen MoE port): put the Q5_K routed DOWN projection on the grouped TC GEMM
/// too (in addition to gate/up). DEFAULT-ON when the gate/up TC path runs; opt out
/// with ZINC_MOE_DOWN_TC=0/off → down falls back to the matvec (the A/B baseline).
fn moeDownTcOn() bool {
    const v = host_io.getenv("ZINC_MOE_DOWN_TC") orelse return true;
    return !(std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "off") or
        std.ascii.eqlIgnoreCase(v, "false") or std.ascii.eqlIgnoreCase(v, "no"));
}

/// T2 (qwen MoE port): extend down-TC to the 4 Q6_K down layers (gemm_q6k_experts_
/// grouped_tc), in addition to the 36 Q5_K layers. DEFAULT-ON when down-TC runs;
/// opt out / A/B-isolate the Q6_K layers with ZINC_MOE_DOWN_Q6K_TC=0/off → they
/// fall back to the matvec while Q5_K stays on TC.
fn moeDownQ6kTcOn() bool {
    const v = host_io.getenv("ZINC_MOE_DOWN_Q6K_TC") orelse return true;
    return !(std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "off") or
        std.ascii.eqlIgnoreCase(v, "false") or std.ascii.eqlIgnoreCase(v, "no"));
}

fn boolU32(b: bool) u32 {
    return if (b) 1 else 0;
}

/// Bytes for one expert's [rows × cols] slice in a stacked MoE weight tensor.
/// rows*cols must be the per-expert element count; `q.blockSize()` divides cols
/// (the contiguous/quantized dim) and `q.bytesPerBlock()` is the block width.
fn expertSliceBytes(q: gguf.GGMLType, rows: u32, cols: u32) u32 {
    return rows * (cols / q.blockSize()) * q.bytesPerBlock();
}

/// Zero a device buffer by uploading a host-side zero array of `n` f32.
const ZeroPush = extern struct { N: u32 };
/// See ForwardCuda.act16_pre.
pub const Act16Pre = struct { src: usize, n: u32, split: bool };
const ZeroManyPush = extern struct { n_even: u32, n_odd: u32, count: u32 };

fn zeroBuffer(allocator: std.mem.Allocator, ctx: ?*shim.CudaCtx, buf: *CudaBuffer, n: u32) !void {
    const z = try allocator.alloc(f32, n);
    defer allocator.free(z);
    @memset(z, 0);
    buffer.upload(ctx, buf, std.mem.sliceAsBytes(z));
}
