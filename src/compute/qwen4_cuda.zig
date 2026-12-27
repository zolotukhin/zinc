//! Qwen4 additions to the shared ROCm/CUDA forward pass.
//!
//! Qwen4 keeps the Qwen 3.6 token mixers and MoE, but its residual is `hc`
//! parallel streams. Before each token mixer and each MoE block a mixer
//! normalizes the streams, gates them through a low-rank projection and
//! averages them into the block input. After the block, a combine step adds the
//! block output back into every stream with its own weight. One layer also
//! adds a PLE n-gram embedding, hashed on the host and gathered from a table
//! that stays in the GGUF mapping.
//!
//! `ForwardCuda` owns one `State` for a Qwen4 model. It clears `hidden` in the
//! mixer, lets the unchanged block code accumulate its output there, and then
//! combines `hidden` into the streams.
//! @section Inference Runtime
const std = @import("std");
const buffer = @import("../cuda/buffer.zig");
const pipeline = @import("../cuda/pipeline.zig");
const command = @import("../cuda/command.zig");
const shim = @import("../cuda/c.zig").shim;
const gguf = @import("../model/gguf.zig");
const loader = @import("../model/loader_cuda.zig");
const qwen4 = @import("../model/qwen4.zig");
const host_parallel = @import("host_parallel.zig");
const kv_storage = @import("kv_storage.zig");
const paged_rows = @import("paged_rows.zig");
const pictures = @import("prompt_pictures.zig");
const Turn = @import("qwen4_pictures.zig").Turn;
const host_io = @import("host_io");
const build_options = @import("build_options");
const is_rocm = std.mem.eql(u8, build_options.backend, "rocm");

const log = std.log.scoped(.qwen4);
const CudaBuffer = buffer.CudaBuffer;
const CudaPipeline = pipeline.CudaPipeline;
const LoadedTensor = loader.LoadedTensor;
const f4: usize = @sizeOf(f32);
const no_buffer: CudaBuffer = .{ .handle = null, .size = 0 };

// Must byte-match kernels.cu.
const HcPush = extern struct { n: u32, hc: u32, rank: u32, stride: u32, eps: f32, f16_out: u32 = 0 };
const HcLoF16Push = extern struct { hc: u32, rank: u32, stride: u32, parts: u32, n_tot: u32, act_off: u32 = 0 };
const PlePush = extern struct { n: u32, hc: u32, T: u32, kern: u32, dil: u32, eps: f32, w_f16: u32 = 0 };
const CountPush = extern struct { n: u32 };
const UpMixPush = extern struct { n: u32, hc: u32, rank: u32, stride: u32, wtype: u32 };
/// Byte-matches `Qwen4DownUpPush` in kernels.cu.
const DownUpPush = extern struct { d: MatvecPush, u: UpMixPush, p_blocks: u32, ticket_base: u32, done_target: u32, signal: u32 };
/// Byte-matches `Qwen4NormDownUpPush` in kernels.cu.
const NormDownUpPush = extern struct { c: HcPush, d: MatvecPush, u: UpMixPush, p_blocks: u32, ticket_base: u32, norm_target: u32, done_target: u32, signal: u32 };
/// Byte-matches `Qwen4NormDownUpXPush` in kernels.cu: a slot pass's B-row
/// launch gone early beside its block output's producer (fusedNormDownUpTok).
const NormDownUpXPush = extern struct { p: NormDownUpPush, x_target: u32 };
/// Byte-matches `MixerPush` in qwen4_rows.cu.
const RowsMixerPush = extern struct { p: NormDownUpPush, x_target: u32, streams_target: u32 };
/// The rows of a pass that qwen4_rows.cu (up to four), qwen4_wide_rows.cu (from
/// rows_wide_min) and qwen4_many_rows.cu (from rows_many_min) have kernels for
/// (ForwardCuda.rowsKernels), and the first two's mixers' blocks for the down
/// projection and the up mix.
pub const rows_min: u32 = 2;
/// Most rows of one text: a verify's.
pub const rows_max: u32 = 8;
/// Most rows of a pass that several texts share.
pub const pass_rows_max: u32 = 16;
pub const rows_wide_min: u32 = 5;
pub const rows_many_min: u32 = rows_max + 1;
pub const rows_down_blocks: u32 = 32;
const rows_up_blocks: u32 = 64;
/// A kernel each for two, three and four rows, one for five to eight, and one for more.
const rows_kernels = [_]u32{ 2, 3, 4, rows_max, pass_rows_max };
const RowsPipes = [rows_kernels.len]CudaPipeline;
/// The kernel of `pipes` for a pass of `T` rows.
pub fn rowsPipe(pipes: *const RowsPipes, T: u32) *const CudaPipeline {
    return &pipes[if (T >= rows_many_min) rows_kernels.len - 1 else @min(T, rows_wide_min) - rows_min];
}
/// qwen4_many_rows.cu's launches: their blocks and a block's threads (the router,
/// gate/up and the out projection have others), and how many of a mixer's blocks
/// have combines and how many the up mix.
pub const many_blocks: u32 = 64;
pub const many_threads: u32 = 512;
const many_mixer_counts: u32 = 32;
/// Words of its router's expert table: how many experts there are, where each has its
/// rows in the list, and from many_table_list on the list.
pub const many_table_words: u32 = many_table_list + 256;
pub const many_table_list: u32 = 4 + 4 * 256;
/// Bytes that its input projections' and mixers' blocks keep parts of their sums in.
pub const many_parts_bytes: usize = (64 + 512 + 64 * 512 * 13) * @sizeOf(f32);
/// qwen4_resident_rows.cu's launches: a block for each of 32 processors, and its
/// threads (the router and the recurrent step have 256).
pub const resident_blocks: u32 = 32;
pub const resident_threads: u32 = 512;
/// Threads of a block of its input projections for a pass of `T` rows.
pub fn residentInThreads(T: u32) u32 {
    return if (T > rows_max) 384 else resident_threads;
}
/// In their push: the next launch is none of these, so no block waits for its blocks.
pub const resident_last: u32 = 1;
/// The counts and partial sums of its mixers, in bytes (kInjectParts there, and
/// 32 inject rows and 1,024 sums for each token).
pub const resident_parts_bytes: usize = (64 + pass_rows_max * (64 + 8 * 256)) * @sizeOf(f32);
/// qwen4_attention_rows.cu's launch: a row's blocks and their threads, the most keys that a
/// row may read, and the bytes in which the two blocks of a row's K/V head meet (kSplits and
/// kScratch there).
pub const attention_blocks: u32 = 4;
pub const attention_threads: u32 = 512;
pub const attention_keys_max: u32 = 132 * 16;
pub const attention_parts_bytes: usize = 96 << 10;
/// Byte-matches its Push. `launch` is no other launch's number and not 0, and `t.shift[i]` is
/// 1 for a row that reads the keys in its list.
pub const AttentionRowsPush = extern struct { sink_offset: u32, list_stride: u32, kv_stride: u32, launch: u32, attn_scale_bits: u32 = 0, t: SlotRows };
/// A kernel for up to four rows, one for up to eight and one for more. The recurrent
/// step of one text and the experts' gate/up have none for more.
const resident_kernels = [_]u32{ 4, rows_max, pass_rows_max };
const ResidentPipes = [resident_kernels.len]CudaPipeline;
/// The kernel of `pipes` for a pass of `T` rows.
pub fn residentPipe(pipes: *const ResidentPipes, T: u32) *const CudaPipeline {
    return &pipes[if (T > rows_max) 2 else @intFromBool(T > resident_kernels[0])];
}
/// A combine that combineDispatch left for the next mixer's launch
/// (qwen4_hc_norm_down_up_*): the block output, the combine's push (the
/// inject values' stride), the mixer whose norm it applies, its token rows
/// and where it writes the norm's F16 copy (push.f16_out bit 0).
const PendingCombine = struct { next: MixerRef, hidden: *const CudaBuffer, push: HcPush, T: u32 = 1, half: ?*const CudaBuffer = null };
/// Most token rows (a verify's, or a multi-slot decode pass's) whose
/// combines run in the next mixer's launch (qwen4_hc_norm_down_up_tok<B>_*,
/// B = 2..8).
const norm_down_up_tok_max: u32 = 8;
/// Down projection rows a block in the _rr fused mixer launches
/// (kZincHcRrRows in kernels.cu).
const hc_rr_rows: u32 = 2;
const HcUpMixWmmaPush = extern struct { n: u32, T: u32, rank: u32, act_off: u32 = 0, x16_mode: u32 = 0, x16_lo: u32 = 0, acc_zero: u32 = 1 };
const HcMixerPush = extern struct { n: u32, T: u32, rank: u32, stride: u32, eps: f32, lag: u32, k_shift: u32, x16_mode: u32 = 0, x16_lo: u32 = 0, acc_zero: u32 = 0 };
const HcMixerSumsPush = extern struct { T: u32 };
const RowsDifferPush = extern struct { rows: u32, cols: u32, stride: u32, first: u32 = 0 };
/// Fewest and most tokens whose mixer runs as one launch (State.mixerLaunch).
/// At 200 the four launches are as fast.
const mixer_launch_min: u32 = 256;
const mixer_launch_max: u32 = 4096;
/// Chunk lengths of one entry in State.mixer_shift.
const mixer_class: u32 = 16;
/// Token groups of qwen4_hc_mixer, and floats of a row of its partial sums.
const mixer_group: u32 = 32;
const mixer_part_row: u32 = 272;
/// K-slices of the down projection, one a residual stream: hgemmAct16's.
const mixer_parts: u32 = 4;
/// Words of qwen4_hc_mixer's sync buffer: a ticket counter, a give-up flag and,
/// from word 32, a counter for each group of a chunk.
const mixer_sync_words: u32 = 32 + mixer_launch_max / mixer_group;
const QsaKeyPush = extern struct { dim: u32, base: u32, T: u32, g0: u32, kpool: u32, rope_half: u32, eps: f32, ring: u32, shift: u32 = 0 };
const QsaQPush = extern struct { dim: u32, base: u32, rope_half: u32, eps: f32 };
/// Byte-match kernels.cu's QsaQStorePush, DmmvPush and DmmvBf16PairPush.
const QsaQStorePush = extern struct { q: QsaQPush, key: QsaKeyPush, heads: u32 };
const MatvecPush = extern struct { M: u32, K: u32, a_offset: u32 = 0, x_offset: u32 = 0, y_offset: u32 = 0, acc_mode: u32 = 0 };
const Bf16PairPush = extern struct { a: MatvecPush, b: MatvecPush };
const QsaScorePush = extern struct { t0: u32, base: u32, heads: u32, stride: u32, kpool: u32, n_top: u32, scale: f32 };
/// Byte-match the kernels.cu push structs of the same names.
const QsaScoreWmmaPush = extern struct { t0: u32, base: u32, heads: u32, stride: u32, kpool: u32, n_top: u32, scale: f32, rows: u32 };
const QsaScoreLanesPush = extern struct { t0: u32, base: u32, heads: u32, stride: u32, kpool: u32, n_top: u32, scale: f32, rows: u32 };
const QsaTopPush = extern struct { t0: u32, rows: u32, base: u32, heads: u32, kpool: u32, n_top: u32, words: u32, cap: u32, ucap: u32, scale: f32, kmax: f32 };
const QsaTileListPush = extern struct { T: u32, base: u32, kpool: u32, n_top: u32, words: u32, stride: u32, use_mask: u32 };
const QsaAttnPush = extern struct { T: u32, base: u32, heads: u32, kv_heads: u32, stride: u32, scale: u32, sink: u32 };
const QsaAttnFusedPush = extern struct { a: QsaAttnPush, eps: f32 };
const AttnFrontKvPush = extern struct { eps: f32, position: u32, shift: u32 = 0 };
const QsaStagePush = extern struct { blocks: u32, kv_heads: u32 };
const QsaFarPush = extern struct { stride: u32, first: u32, words: u32, cap: u32 };
const QsaSelectPush = extern struct { t0: u32, base: u32, kpool: u32, n_top: u32, stride: u32, words: u32, with_list: u32, list_stride: u32 };
const QkvSelectPush = extern struct { K: u32, rows: [3]u32, select: u32, sel: QsaSelectPush };
const QsaSelectSplitPush = extern struct { t0: u32, base: u32, kpool: u32, n_top: u32, words: u32, list_stride: u32, slice_words: u32, ws_stride: u32, stride: u32, pass: u32 };
/// Byte-match kernels.cu's push structs of the qwen4_qsa_early_* kernels.
const QsaEarlyProjPush = extern struct { rows_k: u32, rows_q: u32, T: u32, target: u32 };
const QsaEarlyNormPush = extern struct { key: QsaKeyPush, heads: u32, target: u32 };
const QsaEarlyScorePush = extern struct { p: QsaScoreLanesPush, target: u32, words: u32, layer: u32 };
const QsaEarlyPickPush = extern struct { p: QsaSelectPush, target: u32, layer: u32 };
/// The most tokens whose indexer launches early (State.qsaDispatchEarly): a
/// verify's rows at the default draft counts.
pub const qsa_early_rows: u32 = 4;
/// The most workgroups that score for them. A longer context gives a lane
/// several blocks, so that the projections beside them find room.
const qsa_early_score_groups: u32 = 96;
/// Rows with more blocks than this have the ones to pick from marked while
/// they are scored (kernels.cu's zinc_qsa_pick_max): 4 bits a block
/// (`qsa_cand_word_bits` words for each of at most `qsa_cand_max_words` words
/// of 32 blocks), behind the thresholds of `qsa_cand_layers` layers
/// (zinc_qsa_cand_bits words).
const qsa_pick_max: u32 = 4096;
const qsa_cand_max_words: u32 = 8192;
const qsa_cand_word_bits: u32 = 4;
const qsa_cand_layers: u32 = 64;

/// The rows of a Qwen4 multi-slot decode pass that one launch takes (kernels.cu's
/// ZincSlotRows): entry i is pass row `row[i]`, of slot `slot[i]`, at `pos[i]`,
/// whose rotary position is `shift[i]` ahead (Turn.shift).
pub const SlotRows = extern struct {
    n: u32 = 0,
    row: [slot_rows_max]u32 = @splat(0),
    slot: [slot_rows_max]u32 = @splat(0),
    pos: [slot_rows_max]u32 = @splat(0),
    shift: [slot_rows_max]u32 = @splat(0),

    pub fn add(self: *SlotRows, row: u32, slot: u32, pos: u32, shift: u32) void {
        std.debug.assert(self.n < slot_rows_max);
        self.row[self.n] = row;
        self.slot[self.n] = slot;
        self.pos[self.n] = pos;
        self.shift[self.n] = shift;
        self.n += 1;
    }
};
/// kernels.cu's ZINC_SLOT_ROWS_MAX.
pub const slot_rows_max = pass_rows_max;
/// Byte-match kernels.cu's QsaRowsPush and Qwen4PleRowsPush.
const QsaRowsPush = extern struct { key: QsaKeyPush, q: QsaQPush, score: QsaScorePush, sel: QsaSelectPush, raw_stride: u32, pooled_stride: u32, t: SlotRows };
const PleRowsPush = extern struct { pc: PlePush, state_stride: u32, t: SlotRows };
/// Byte-matches kernels.cu's Qwen4KeepRowsPush: `t.pos` is a row's place in
/// its slot's backlog of `cap` rows, `id` its token.
pub const KeepRowsPush = extern struct { width: u32, cap: u32, id: [slot_rows_max]u32 = @splat(0), t: SlotRows = .{} };

/// Bound on the block scores one selection pass holds; longer contexts score
/// fewer tokens per pass.
const qsa_score_bytes: usize = 32 << 20;

/// Tokens a prompt chunk scores and selects for at once: as many tiles of 16
/// as `floats` scores hold in rows of `stride`, a row for each token.
fn scoreRound(floats: usize, stride: u32, rows: u32) u32 {
    return @intCast(@min(floats / stride, std.mem.alignForward(u32, rows, 16)) & ~@as(usize, 15));
}
test "scoreRound: whole tiles, as many as the buffer holds" {
    const floats = qsa_score_bytes / @sizeOf(f32);
    // Up to 16,384 tokens (4,096 blocks) 32 MiB hold a whole chunk of 2,048.
    try std.testing.expectEqual(@as(u32, 2048), scoreRound(floats, 4096, 2048));
    try std.testing.expectEqual(@as(u32, 1360), scoreRound(floats, 6144, 2048));
    try std.testing.expectEqual(@as(u32, 1024), scoreRound(floats, 8192, 2048));
    // The last tile of a shorter chunk is counted whole.
    try std.testing.expectEqual(@as(u32, 608), scoreRound(floats, 4096, 595));
    // At a 393,216-token context a row of the whole context leaves 85, no
    // more than one round of score_rows.
    try std.testing.expectEqual(@as(u32, 80), scoreRound(floats, 98304, 2048));
    try std.testing.expectEqual(@as(u32, 0), scoreRound(15 * 64, 64, 2048));
}

/// qwen4_qsa_score_lanes scores a verify pass of 2 to 15 tokens from 2,048
/// pooled blocks (8K tokens) when tokens x blocks is at least 7,168 (two
/// tokens from 14K, four from 8K). Below that the per-token kernel's ~5 to
/// 7 us beats the lane kernel's ~9 us floor; above it the per-token kernel
/// grows with tokens x blocks (R9700, tools/validate_rocm_qsa_score_lanes.c).
/// A single decode token keeps the per-token kernel: its keys come from DRAM,
/// where the lane kernel's one read of them is no faster, and plain decode at
/// 239K measured 0.3% slower with it. ZINC_QSA_SCORE_LANES=0 keeps the
/// per-token kernel everywhere.
const qsa_lanes_min_blocks: u32 = 2048;
const qsa_lanes_min_work: u32 = 7168;
/// From this many pooled blocks each lane-kernel workgroup scores two
/// tokens, reading its keys once for both; below it, one token, so a short
/// context's tokens spread over more of the GPU.
const qsa_lanes_pair_blocks: u32 = 128 * 256;

/// The lane kernel's grid rows (token groups) for `rows` tokens whose last
/// scores `blocks` pooled blocks, or null when the per-token kernel is used.
/// tools/validate_rocm_qsa_score_lanes.c (lanes_groups) copies this rule to
/// time the grids it picks: change both together.
fn qsaLanesGroups(rows: u32, blocks: u32) ?u32 {
    if (rows < 2 or rows > 16) return null;
    if (blocks < qsa_lanes_min_blocks or rows * blocks < qsa_lanes_min_work) return null;
    return if (blocks >= qsa_lanes_pair_blocks) ceilDiv(rows, 2) else rows;
}
/// From this many complete blocks (32K tokens) a ROCm prefill chunk selects
/// without its scores in memory (State.topDispatch): the same blocks from six
/// launches, where the score buffer holds fewer tokens a pass the longer the
/// context. ZINC_QSA_TOP=0 keeps the scores.
const top_min_blocks: u32 = 8192;
/// Tokens one topDispatch selects for, the (block, score) pairs it keeps for
/// each. A token's guess lets about 1,024 pairs through; one that needs more
/// takes qwen4_qsa_top_full.
const top_rows: u32 = 2048;
const top_pairs: u32 = 2048;

/// The `pass` topRows goes by: `score_rows`, or past 524,288 tokens, the longest
/// context a 32 GB card holds whole, the 85 of the default context. Those would
/// score 32 tokens a pass, and the tokens that keep the per-token kernel would
/// be others than at the default: now the same text gets the same reply.
fn tailPass(max_blocks: u32, kpool: u32, score_rows: u32) u32 {
    return if (max_blocks > 524288 / kpool) qsa_score_bytes / (393216 / 4 * @sizeOf(f32)) else score_rows;
}

/// How many of a chunk's `rows` tokens State.topDispatch selects for, where the
/// score buffer holds `pass` tokens' scores: all but a last pass of under 16.
/// Those have too few tokens for a WMMA tile and score with the per-token
/// kernel, whose sums round differently and can select another block; they keep
/// that path, so that topDispatch changes no selection. At a 393,216-token
/// context a pass is 85 tokens and the last 8 of a 2,048-token chunk stay.
fn topRows(rows: u32, pass: u32) u32 {
    if (pass < 16) return 0;
    const tail = rows % pass;
    return if (tail < 16) rows - tail else rows;
}

test "a last score pass of under 16 tokens keeps the per-token kernel" {
    // 85 tokens a pass at a 393,216-token context, 128 at 262,144.
    try std.testing.expectEqual(@as(u32, 2040), topRows(2048, 85));
    try std.testing.expectEqual(@as(u32, 2048), topRows(2048, 128));
    try std.testing.expectEqual(@as(u32, 595), topRows(610, 85));
    try std.testing.expectEqual(@as(u32, 1040), topRows(1040, 85));
    try std.testing.expectEqual(@as(u32, 101), topRows(101, 85));
    try std.testing.expectEqual(@as(u32, 85), topRows(100, 85));
    try std.testing.expectEqual(@as(u32, 0), topRows(15, 85));
    try std.testing.expectEqual(@as(u32, 0), topRows(2048, 8));
}

test "a context past the card leaves the default's tokens to the per-token kernel" {
    try std.testing.expectEqual(@as(u32, 85), tailPass(393216 / 4, 4, 85));
    try std.testing.expectEqual(@as(u32, 64), tailPass(524288 / 4, 4, 64));
    try std.testing.expectEqual(@as(u32, 85), tailPass(1048576 / 4, 4, 32));
    // After the tokens up to there, a pass of either size takes the rest whole.
    for (1..2049) |rows| {
        const end = topRows(@intCast(rows), 85);
        try std.testing.expect(end == rows or rows - end < 16);
    }
}

/// The blocks a 16-token tile lists: room for a tile whose tokens share none.
/// The upper bounds let more blocks past the guess the longer the context.
/// tools/validate_rocm_qsa_top.c (ucap) copies this rule: change both together.
fn topListed(max_blocks: u32) u32 {
    return if (max_blocks > 65536) 32768 else 16384;
}

/// Fewest blocks (64K tokens) for which ROCm splits a decode or verify row's
/// selection over several workgroups (Qsa.split_min_blocks). The split costs
/// four launches and the last workgroups' serial steps, about 29 us however
/// short the row; the single kernel grows with the row. On the R9700 they
/// break even near 12,288 blocks (48K tokens), and at 16,384 the split is
/// 1.23x; the margin keeps rows near break-even, where launch gaps in a real
/// decode can tip it, on the single kernel (tools/validate_rocm_qsa_select.c).
const default_split_min_blocks: u32 = 16384;

/// Most raw indexer key rows a sequence keeps (Qsa.ring). A key is read only
/// to pool the block it completes, at most kpool - 1 positions later within
/// one launch's tokens, so the rows need only outlast a prefill chunk; at
/// 393,216 tokens the full table would hold 1,056 MiB, these 176 MiB.
pub const raw_ring_max: u32 = 65536;

/// Largest token count that takes the fused lo/up/mix kernel; wider batches
/// read the up weight once per GEMM instead of once per token.
const up_mix_max_t: u32 = 8;

/// Which hyper-connection mixer to run.
/// `nextn_head` is the MTP block's own head mixer (see State.nextn_head).
pub const Mixer = enum { attn, ffn, head, nextn_head };

/// One layer mixer, or the head mixer (layer 0).
const MixerRef = struct { L: u32, mixer: Mixer };

const Pipes = struct {
    hc_init: CudaPipeline,
    hc_norm: CudaPipeline,
    hc_lo: CudaPipeline,
    hc_lo_f16: CudaPipeline,
    hc_mix: CudaPipeline,
    hc_combine: CudaPipeline,
    ple_gate: CudaPipeline,
    ple_norm: CudaPipeline,
    ple_conv: CudaPipeline,
    ple_conv_par: CudaPipeline, // the same over blocks of tokens, for a prompt chunk
    ple_conv_rows: CudaPipeline,
    keep_rows: CudaPipeline,
    ple_rewind: CudaPipeline,
    mtp_input: CudaPipeline,
    mtp_input_rows: CudaPipeline,
    bf16_to_f32: CudaPipeline,
    hc_up_mix: CudaPipeline,
    /// hc_up_mix over 2..8 tokens per block (bit-identical).
    hc_up_mix_tok: [7]CudaPipeline,
    hc_up_mix_wmma: CudaPipeline,
    hc_up_mix_wmma_q8: CudaPipeline,
    /// A block combine and the next mixer over a prompt chunk in one launch (ROCm).
    hc_mixer: CudaPipeline,
    hc_mixer_q8: CudaPipeline,
    /// Compare its results with those of the launches it replaces.
    hc_mixer_sums_differ: CudaPipeline,
    rows_differ: CudaPipeline,
    /// A one-token mixer's down projection and up mix in one launch (ROCm).
    hc_down_up_q8: CudaPipeline,
    hc_down_up_bf16: CudaPipeline,
    /// The block combine and the next mixer's norm, down projection and up
    /// mix in one launch (ROCm, one token).
    hc_norm_down_up_q8: CudaPipeline,
    hc_norm_down_up_bf16: CudaPipeline,
    /// The same for 2..8 token rows (ROCm: a speculative verify, or the rows
    /// of a multi-slot decode pass).
    hc_norm_down_up_tok_q8: [norm_down_up_tok_max - 1]CudaPipeline,
    hc_norm_down_up_tok_bf16: [norm_down_up_tok_max - 1]CudaPipeline,
    /// The same launched early in a slot pass (_xw: every block first waits
    /// for the launch that wrote the block output).
    hc_norm_down_up_tok_q8_xw: [norm_down_up_tok_max - 1]CudaPipeline,
    hc_norm_down_up_tok_bf16_xw: [norm_down_up_tok_max - 1]CudaPipeline,
    /// The BF16 two above with the down projection's rows in registers,
    /// hc_rr_rows a block (_rr; State.hc_rows_reg).
    hc_norm_down_up_tok_bf16_rr: [norm_down_up_tok_max - 1]CudaPipeline,
    hc_norm_down_up_tok_bf16_rr_xw: [norm_down_up_tok_max - 1]CudaPipeline,
    /// The one-token launches with every block resident at once and its
    /// weights read before it waits (ROCm; State.hc_res).
    hc_norm_down_up_q8_res: CudaPipeline,
    hc_norm_down_up_bf16_res: CudaPipeline,
    /// The one-token ones gone early beside the launch that wrote the block
    /// output: the MoE launch or a recurrent layer's out projection
    /// (ForwardCuda.plainEarlyHc).
    hc_norm_down_up_q8_res_xw: CudaPipeline,
    hc_norm_down_up_bf16_res_xw: CudaPipeline,
    /// qwen4_rows.cu's and qwen4_wide_rows.cu's kernels (ROCm; rowsPipe).
    rows_mixer_q8: RowsPipes,
    rows_mixer_bf16: RowsPipes,
    rows_in: RowsPipes,
    rows_out: RowsPipes,
    rows_router: RowsPipes,
    rows_down: RowsPipes,
    rows_down_wait: RowsPipes, // beside the expert cache's copies
    /// Gate/up of more than eight rows, from the expert table of their router.
    many_gate_up: CudaPipeline,
    many_gate_up_wait: CudaPipeline, // beside the expert cache's copies
    /// qwen4_resident_rows.cu's kernels (ForwardCuda.residentRows).
    resident_mixer_q8: ResidentPipes,
    resident_mixer_bf16: ResidentPipes,
    resident_in: ResidentPipes,
    resident_step: ResidentPipes,
    /// The recurrent step over request slots, with two heads a block and with four
    /// (ForwardCuda.ssmRingRowsDispatch).
    resident_slot_step: [2]CudaPipeline,
    resident_out: ResidentPipes,
    resident_router: ResidentPipes,
    resident_gate_up: ResidentPipes,
    resident_down: ResidentPipes,
    attention_rows: CudaPipeline,
    hc_combine_norm: CudaPipeline,
    qsa_store: CudaPipeline,
    qsa_pool: CudaPipeline,
    qsa_q: CudaPipeline,
    qsa_score: CudaPipeline,
    qsa_select: CudaPipeline,
    qsa_select_hist: CudaPipeline,
    qsa_select_mask: CudaPipeline,
    // The indexer of a decode token or a short verify, beside its Q, K and V projections (qsaDispatchEarly).
    qsa_early_proj: CudaPipeline,
    qsa_early_norm: CudaPipeline,
    qsa_early_score: CudaPipeline,
    qsa_early_pick: CudaPipeline,
    /// qsa_store, _pool, _q, _score and _select for the rows of a slot pass.
    qsa_store_rows: CudaPipeline,
    qsa_pool_rows: CudaPipeline,
    qsa_q_rows: CudaPipeline,
    qsa_score_rows: CudaPipeline,
    qsa_select_rows: CudaPipeline,
    bf16_pair: CudaPipeline,
    qsa_q_store: CudaPipeline,
    /// A decode token's Q8_0 Q, K and V projections with its QSA selection.
    qkv_select: CudaPipeline,
    qsa_score_wmma: CudaPipeline,
    qsa_score_wmma_k8: CudaPipeline,
    qsa_score_lanes: CudaPipeline,
    /// A prefill chunk's selection without its scores (State.topDispatch).
    qsa_top_guess: CudaPipeline,
    qsa_top_scan: CudaPipeline,
    qsa_top_list: CudaPipeline,
    qsa_top_rescore: CudaPipeline,
    qsa_top_select: CudaPipeline,
    qsa_top_full: CudaPipeline,
    qsa_tile_list: CudaPipeline,
    /// The same lists built a 32-block word at a time (see qsa_tile_words).
    qsa_tile_list_words: CudaPipeline,
    /// The lists in the own-block order (see qsa_own_order).
    qsa_tile_list_quarters: CudaPipeline,
    qsa_attention: CudaPipeline,
    /// qsa_attention with its gathers pipelined (pipe) and its waves skipping
    /// the steps none of their tokens sees (skip); see qsa_attn.
    qsa_attention_pipe: CudaPipeline,
    qsa_attention_skip: CudaPipeline,
    /// The Q8 cache's prompt attention with its front end, gate and F16 output
    /// (sparseAttentionFused).
    qsa_attention_fused: CudaPipeline,
    attn_front_kv_q8: CudaPipeline,
    /// rope_batched, qsa_q, qsa_pool and attn_front_kv_q8 for prompt chunks with
    /// pictures (Rope.table).
    rope_pictures: CudaPipeline,
    qsa_q_pictures: CudaPipeline,
    qsa_pool_pictures: CudaPipeline,
    attn_front_kv_q8_pictures: CudaPipeline,
    /// Staging of the blocks in system memory, and qsa_attention_fused reading
    /// them from there (stageBlocks).
    qsa_far_mark: CudaPipeline,
    qsa_far_slots: CudaPipeline,
    qsa_far_copy: CudaPipeline,
    qsa_far_entries: CudaPipeline,
    qsa_attention_far: CudaPipeline,
    qsa_stage_kv: CudaPipeline,
};

/// The QSA indexer of one full-attention layer and its key caches.
const QsaLayer = struct {
    q_proj: *const LoadedTensor,
    k_proj: *const LoadedTensor,
    q_norm: *const LoadedTensor,
    k_norm: *const LoadedTensor,
    /// F16 raw indexer keys, `dim` values each, of the last Qsa.ring cache
    /// positions: position p at row p % ring. Only qwen4_qsa_pool reads them,
    /// for the block a key completes, so older rows are never read again.
    raw: CudaBuffer,
    /// F16 pooled key of every complete block of `kpool` positions.
    pooled: CudaBuffer,
    /// An upper bound of a pooled key's length: qwen4_qsa_pool scales `dim`
    /// values with an RMS of at most 1 by k_norm's weights, and rotates them.
    key_length: f32,
};

/// QSA block selection (the reference implementation's `qwen4exp` k-pool indexer). A token at
/// position p sees the (p + 1) / kpool complete blocks before it and its
/// incomplete tail. Once it sees more than `n_top` blocks, it attends only to
/// the `n_top` that score highest, plus the tail. Allocated only when the
/// context is long enough for selection to start.
pub const Qsa = struct {
    kpool: u32,
    heads: u32,
    dim: u32,
    n_top: u32,
    /// Blocks the context holds: the row stride of `scores`.
    max_blocks: u32,
    /// u32 words per `mask` row, one bit per block.
    words: u32,
    /// Rows of each layer's `raw` keys: the context, at most raw_ring_max
    /// positions (rawPositions).
    ring: u32,
    /// Whether `ring` is shorter than the context, so its rows are reused.
    ring_wraps: bool,
    /// Indexed by layer; null for a layer that attends to every key.
    layers: []?QsaLayer,
    /// Token rows `q`, `k` and `mask` hold.
    cap: u32 = 0,
    /// Set for a ROCm context past kv_storage.f32_max_context, whatever
    /// the KV format: dense attention reads the whole cache for each query
    /// row, so there it is many times slower than the maxKeys() keys sparse
    /// attention reads, and sparse attention's scratch is required, not best
    /// effort.
    sparse_required: bool = false,
    /// Indexer queries, `heads * dim` per token.
    q: CudaBuffer = no_buffer,
    /// Raw indexer keys, `dim` per token.
    k: CudaBuffer = no_buffer,
    /// Selected blocks per token of a chunk, `words` per token.
    mask: CudaBuffer = no_buffer,
    /// Blocks each 16-token tile of a chunk attends to, `tile_stride` entries
    /// per tile (see qwen4_qsa_tile_list), and their counts.
    tile_list: CudaBuffer = no_buffer,
    tile_count: CudaBuffer = no_buffer,
    /// Most blocks a tile lists. A token sees at most n_top blocks and its
    /// incomplete tail, so 16 of them see 16 (n_top + 1), whatever the
    /// context. A layer without the indexer attends to every block.
    tile_stride: u32,
    /// Whether qwen4_qsa_attention reads the layer's cache itself, converting
    /// to F16 as qwen4_qsa_stage_kv does (ZINC_QSA_DIRECT_KV=0 stages it), so
    /// no staging copy of the whole context is made or held.
    direct: bool = true,
    /// Without `direct`, the F16 copy of the attending layer's cache for
    /// qwen4_qsa_attention, one layer at a time: keys as cached, values
    /// transposed per block.
    stage_k: CudaBuffer = no_buffer,
    stage_v: CudaBuffer = no_buffer,
    /// The first block whose K/V system memory holds (paged_rows.PagedRows);
    /// max_blocks when device memory holds the whole cache. Request slots each
    /// have their own (farFrom).
    far_first: u32,
    /// Words of `far_ws` with one bit for each block that may be in system
    /// memory. Its other parts follow them, so this stays.
    far_words: u32 = 0,
    /// Device slots for such blocks, which a prompt chunk's attention reads
    /// instead of the cache (stageBlocks): their keys and values, and the
    /// marks, numbers and block list that fill them. 0 reads every such block
    /// over the bus, as often as the chunk's tiles list it.
    far_slots: u32 = 0,
    /// How many of them there are while they have memory (openFar).
    far_most: u32 = 0,
    far_k: CudaBuffer = no_buffer,
    far_v: CudaBuffer = no_buffer,
    far_ws: CudaBuffer = no_buffer,
    /// Values per cache position (kv_heads * head_dim).
    kv_dim: u32 = 0,
    /// Block scores of up to `score_rows` tokens for a whole context, of more
    /// for the blocks a prompt has so far (scoreRound), or topDispatch's pairs.
    scores: CudaBuffer,
    score_rows: u32,
    /// What decides which of a chunk's last tokens keep the per-token kernel
    /// (tailPass).
    tail_pass: u32,
    /// topDispatch's workspace: guesses, counts, block lists and their bits
    /// (kernels.cu's ZincQsaTopWs). Not made for a context too short to use it.
    top_ws: CudaBuffer = no_buffer,
    /// Key lists of decode's token, a verify's first `list_rows` tokens or the
    /// rows of a slot pass, `listStride()` words each: their count, then their
    /// cache positions in order.
    list: CudaBuffer,
    /// For the early indexer (kernels.cu's qwen4_qsa_early_score and _pick):
    /// each layer's last thresholds, then which blocks reach which guesses of
    /// the next, for up to `qsa_early_rows` tokens. Zeros to start with: the
    /// first guesses take every block. ROCm only.
    cand: CudaBuffer = no_buffer,
    /// Workspace of the split selection (qwen4_qsa_select_hist and _mask),
    /// `ws_stride` words per list row, zeroed once: each call leaves it ready
    /// for the next. Not made (ws_stride 0) when a row has more mask words
    /// than the kernels hold.
    ws: CudaBuffer = no_buffer,
    ws_stride: u32 = 0,
    /// Fewest blocks for which a list row's selection is split over several
    /// workgroups; shorter rows keep qwen4_qsa_select's one workgroup, since
    /// the split costs three more launches.
    split_min_blocks: u32 = std.math.maxInt(u32),

    /// Tokens of one text whose key lists qsaDispatch writes: decode's one, or a
    /// speculative verify's rows (forward_cuda's verify_attn_max_rows).
    pub const list_rows: u32 = 8;
    /// kernels.cu's zinc_qsa_ws_eq: words of a `ws` row before its per-word
    /// tie bits (three histograms and four words of state).
    const split_ws_head: u32 = 5124;
    /// kernels.cu's zinc_qsa_split_max_words.
    const split_max_words: u32 = 8192;
    /// About how many blocks each workgroup of a split selection scans, and
    /// the most workgroups a row is split over.
    const split_slice_blocks: u32 = 2048;
    const split_max_slices: u32 = 32;
    /// Most `far_slots`, and how many there are unless fewer blocks lie past
    /// the split: an entry's upper 16 bits hold a slot plus one. They take
    /// 288 MiB for Qwen4's 4,608-byte blocks. Far into a long prompt one layer
    /// of a chunk attends to up to 67,000 blocks past 262,144 tokens, and those
    /// without a slot cross the bus once for every tile that lists them: on the
    /// R9700 an 863,706-token prompt took 105.4 s with this many slots, 116.6
    /// with 32,768 and 133.5 with 16,384.
    pub const max_far_slots: u32 = 65535;

    /// Workgroups to split the selection of `rows` list rows over, the last
    /// of which has `blocks` blocks, and the mask words each scans; null for
    /// the single-workgroup kernel.
    pub fn splitSlices(self: *const Qsa, rows: u32, blocks: u32) ?struct { slices: u32, slice_words: u32 } {
        if (self.ws_stride == 0 or rows > list_rows or blocks < self.split_min_blocks) return null;
        const words = ceilDiv(blocks, 32);
        const want = std.math.clamp(ceilDiv(blocks, split_slice_blocks), 1, split_max_slices);
        const slice_words = ceilDiv(words, want);
        return .{ .slices = ceilDiv(words, slice_words), .slice_words = slice_words };
    }

    /// First position whose token selects blocks.
    pub fn firstSparse(self: *const Qsa) u32 {
        return (self.n_top + 1) * self.kpool - 1;
    }

    /// Raw key rows a sequence of `ctx` positions keeps: all of them up to
    /// raw_ring_max, then the last raw_ring_max (QsaLayer.raw).
    pub fn rawPositions(self: *const Qsa, ctx: u32) u32 {
        return @min(ctx, self.ring);
    }

    /// Most keys a selecting token attends to: its blocks and its tail.
    pub fn maxKeys(self: *const Qsa) u32 {
        return self.n_top * self.kpool + self.kpool - 1;
    }

    /// Words per token in `list`: the key count, then up to maxKeys keys.
    pub fn listStride(self: *const Qsa) u32 {
        return 1 + self.maxKeys();
    }

    fn destroyTokens(self: *Qsa) void {
        inline for (.{ &self.q, &self.k, &self.mask, &self.tile_list, &self.tile_count }) |b| buffer.freeBuffer(b);
        self.cap = 0;
    }
};

/// The PLE n-gram embedding of one layer and its per-sequence state.
const Ple = struct {
    layer: u32,
    table: *const LoadedTensor,
    key_w: *const LoadedTensor,
    value_w: *const LoadedTensor,
    norm_key: *const LoadedTensor,
    norm_query: *const LoadedTensor,
    norm_conv: *const LoadedTensor,
    conv_w: *const LoadedTensor,
    /// Token of each position seen so far; the hash reads the predecessors.
    tokens: []u32,
    /// The model's own token for a picture, which each of its tokens is here.
    picture: u32 = 0,
    conv_state: CudaBuffer,
    conv_state_len: u32,
    /// Background thread mapping the table's pages; null when not running.
    prefault: ?*Prefault = null,

    /// Take `ids` as the tokens of the positions from `pos` on.
    pub fn record(self: *const Ple, ids: []const u32, pos: usize) void {
        for (self.tokens[pos..][0..ids.len], ids) |*to, id| to.* = if (pictures.isPicture(id)) self.picture else id;
    }
};

/// Maps every page of the PLE table into the process in a background thread
/// by reading a byte of each. Each token gathers 16 rows from random pages of
/// the 11.5 GB table; without this, each first touch is a page fault in the
/// decode path, 100-700 us per speculative verify. The page cache keeps the
/// pages reclaimable; only the page tables (about 22 MB) stay. Faults take
/// per-VMA locks, so unlike MADV_POPULATE_READ, which holds the mmap lock,
/// this does not stall allocations while the model loads (a 67-token prefill
/// lost 120 ms to that). ZINC_PLE_PREFAULT=0 leaves the faults lazy.
const Prefault = struct {
    stop: std.atomic.Value(bool) = .init(false),
    ptr: [*]const u8,
    len: usize,
    thread: std.Thread = undefined,

    fn start(allocator: std.mem.Allocator, model: *const loader.Model, table: *const LoadedTensor) ?*Prefault {
        if (comptime @import("builtin").os.tag != .linux) return null;
        if (!envOn("ZINC_PLE_PREFAULT")) return null;
        const data = model.mmap_data orelse return null;
        const begin: usize = @intCast(model.gguf_file.tensor_data_offset + table.info.offset);
        const self = allocator.create(Prefault) catch return null;
        self.* = .{ .ptr = data.ptr + begin, .len = @intCast(table.info.sizeBytes()) };
        self.thread = std.Thread.spawn(.{}, run, .{self}) catch {
            allocator.destroy(self);
            return null;
        };
        return self;
    }

    fn run(self: *Prefault) void {
        const page = std.heap.page_size_min;
        const chunk: usize = 4 << 20;
        const t0 = host_io.milliTimestamp();
        var off: usize = 0;
        var sum: u8 = 0;
        while (off < self.len and !self.stop.load(.acquire)) : (off += chunk) {
            var at = off;
            const end = @min(self.len, off + chunk);
            while (at < end) : (at += page) sum +%= @as(*const volatile u8, @ptrCast(self.ptr + at)).*;
        }
        std.mem.doNotOptimizeAway(sum);
        log.debug("PLE table pages mapped in {d} ms", .{host_io.milliTimestamp() - t0});
    }

    fn finish(self: *Prefault, allocator: std.mem.Allocator) void {
        self.stop.store(true, .release);
        self.thread.join();
        allocator.destroy(self);
    }
};

/// Activations of the mixers and of the PLE block for up to `cap` tokens,
/// token-major. Decode uses a one-token set; prefill sizes a second one to
/// its chunk.
pub const Scratch = struct {
    cap: u32,
    /// Residual streams, `hc * n` values per token, stream-major.
    res: CudaBuffer,
    xn: CudaBuffer,
    /// 1/rms of each (token, stream) row, written instead of an F32 `xn`
    /// when the mixer recomputes it (see `xn32`).
    rinv: CudaBuffer = no_buffer,
    gate: CudaBuffer,
    /// Down projection output: `rank` low-rank values, then `hc` inject values.
    lo: CudaBuffer,
    /// SiLU of the low-rank values, packed `rank` per token for the up projection.
    lo_act: CudaBuffer,
    /// Pinned host staging for the gathered PLE rows, the source of the H2D copy.
    ple_host: []f32 = &.{},
    ple_emb: CudaBuffer = no_buffer,
    ple_key: CudaBuffer = no_buffer,
    ple_value: CudaBuffer = no_buffer,
    ple_gate: CudaBuffer = no_buffer,
    ple_normed: CudaBuffer = no_buffer,
    /// The mixer that fed the block now accumulating into `hidden`.
    last: ?MixerRef = null,
    /// Set by a fused combine: `xn` already holds this mixer's normalized input.
    xn_for: ?MixerRef = null,
    /// A combine not yet recorded: the mixer `next` runs it in its own launch
    /// (see State.combineDispatch). `xn_for` names that mixer meanwhile.
    pending: ?PendingCombine = null,
    /// Another chunk's block follows each layer (ForwardCuda.prefillSpan), so
    /// no combine normalizes the next layer's input: only `res` outlives a layer.
    layer_major: bool = false,
    /// The last grouped norm also wrote `xn` to the forward pass's F16
    /// activation buffer.
    xn16: bool = false,
    /// The last grouped norm wrote the F32 `xn`; otherwise only `rinv`, and
    /// the mixer must read its input from F16 copies and recompute `xn`.
    xn32: bool = true,

    /// Allocate through `maker.createBuffer`. With `owned`, a partial set is
    /// released on failure; otherwise `maker` (the init guard) owns that cleanup.
    fn create(maker: anytype, owned: bool, layout: qwen4.Layout, n: u32, cap: u32, with_ple: bool) !Scratch {
        const hn: usize = @as(usize, layout.hc) * n;
        const c: usize = cap;
        var sc: Scratch = .{ .cap = cap, .res = no_buffer, .xn = no_buffer, .gate = no_buffer, .lo = no_buffer, .lo_act = no_buffer };
        errdefer if (owned) sc.destroy() else if (sc.ple_host.len != 0) buffer.freeHost(sc.ple_host);
        sc.res = try maker.createBuffer(c * hn * f4);
        sc.xn = try maker.createBuffer(c * hn * f4);
        sc.rinv = try maker.createBuffer(c * layout.hc * f4);
        sc.gate = try maker.createBuffer(c * hn * f4);
        sc.lo = try maker.createBuffer(c * (layout.hc_rank + layout.hc) * f4);
        sc.lo_act = try maker.createBuffer(c * layout.hc_rank * f4);
        if (with_ple) {
            sc.ple_host = try buffer.allocHost(f32, c * n);
            sc.ple_emb = try maker.createBuffer(c * n * f4);
            sc.ple_key = try maker.createBuffer(c * hn * f4);
            sc.ple_value = try maker.createBuffer(c * n * f4);
            sc.ple_gate = try maker.createBuffer(c * layout.hc * f4);
            sc.ple_normed = try maker.createBuffer(c * hn * f4);
        }
        return sc;
    }

    fn destroy(self: *Scratch) void {
        inline for (.{ &self.res, &self.xn, &self.rinv, &self.gate, &self.lo, &self.lo_act, &self.ple_emb, &self.ple_key, &self.ple_value, &self.ple_gate, &self.ple_normed }) |b| buffer.freeBuffer(b);
        if (self.ple_host.len != 0) buffer.freeHost(self.ple_host);
        self.ple_host = &.{};
    }
};

/// A kernel that only the ROCm module has, for a path that only it takes.
fn rocmPipe(guard: anytype, src: [*:0]const u8, name: [*:0]const u8) !CudaPipeline {
    return if (comptime is_rocm) guard.createPipeline(src, name) else .{ .handle = null, .max_threads = 0, .shared_mem = 0 };
}

/// The kernels `role` of qwen4_rows.cu and qwen4_wide_rows.cu; only the ROCm
/// module has those files.
fn rowsPipes(guard: anytype, src: [*:0]const u8, comptime role: []const u8) !RowsPipes {
    var pipes: RowsPipes = @splat(.{ .handle = null, .max_threads = 0, .shared_mem = 0 });
    if (comptime is_rocm) inline for (&pipes, rows_kernels) |*p, rows| {
        p.* = try guard.createPipeline(src, std.fmt.comptimePrint("qwen4_rows{d}_{s}", .{ rows, role }));
    };
    return pipes;
}

/// The kernels `role` of qwen4_resident_rows.cu for up to `most` rows, likewise.
fn residentPipes(guard: anytype, src: [*:0]const u8, comptime role: []const u8, comptime most: u32) !ResidentPipes {
    var pipes: ResidentPipes = @splat(.{ .handle = null, .max_threads = 0, .shared_mem = 0 });
    if (comptime is_rocm) inline for (&pipes, resident_kernels) |*p, rows| if (rows <= most) {
        p.* = try guard.createPipeline(src, std.fmt.comptimePrint("qwen4_resident{d}_{s}", .{ rows, role }));
    };
    return pipes;
}

pub const State = struct {
    layout: qwen4.Layout,
    n: u32,
    eps: f32,
    pipes: Pipes,
    /// Decode activations (one token).
    one: Scratch,
    /// Prefill activations, sized to the largest chunk so far.
    batch: ?Scratch = null,
    /// F32 copy of a BF16 weight, so a prefill projection can run as an SGEMM.
    wide: CudaBuffer,
    /// Decoder layers, without the MTP (NextN) block.
    n_layers: u32,
    /// Per layer, the MTP block's included: the token-mixer mixer at 2L and
    /// the FFN mixer at 2L + 1.
    mixers: []MixerTensors,
    head: MixerTensors,
    /// The MTP block's head mixer, which feeds the shared LM head.
    nextn_head: ?MixerTensors,
    ple: ?Ple,
    /// Decode and short batches fold lo/up/mix into one kernel
    /// (ZINC_QWEN4_FUSED_MIX=0 restores the three-step path).
    fused_up_mix: bool,
    /// The 2..8-row fused mixer launches with BF16 down weights
    /// (qwen4_hc_norm_down_up_tok<T>_bf16*) run their down projection with
    /// each thread's rows in registers, hc_rr_rows a block (_rr): x read once
    /// per hc_rr_rows rows, the same words (ZINC_HC_TOK_ROWS_REG=0 keeps a
    /// row a 256-thread block).
    hc_rows_reg: bool,
    /// A one-token mixer's combine, norm, down projection and up mix run
    /// as the resident launch (qwen4_hc_norm_down_up_*_res in kernels.cu):
    /// every block resident at once, its weights read before it waits. The
    /// same words (ZINC_HC_RESIDENT=0 keeps the plain launch).
    hc_res: bool,
    /// A block's combine also runs the next mixer's grouped norm
    /// (ZINC_QWEN4_FUSED_COMBINE=0 keeps them apart).
    fused_combine: bool,
    /// The chunk lengths whose block combine runs with the next mixer as one
    /// launch (mixerLaunch): entry i is for 16 (i - 1) + 1 to 16 i tokens and
    /// holds HcMixerPush.k_shift, or 0 where that launch has not given the
    /// same words as the four it replaces (checkMixerLaunch).
    mixer_shift: [mixer_launch_max / mixer_class + 1]u8 = @splat(0),
    /// That launch's tickets and counters, all 0 between launches.
    mixer_sync: CudaBuffer = no_buffer,
    /// A decode token's indexer K and Q projections in one launch, then its
    /// key's store with the query heads (ZINC_QSA_PROLOGUE=0 keeps four).
    fused_prologue: bool,
    /// A decode token's QSA selection runs inside its Q, K and V launch
    /// (ZINC_QKV_SELECT=0 keeps it after them).
    qkv_select: bool,
    /// Prefill's sparse-attention tile lists from whole mask words
    /// (ZINC_QSA_TILE_WORDS=0 builds them a block at a time). Same lists.
    qsa_tile_words: bool,
    /// Prefill's sparse attention: gathers pipelined and per-wave step skips
    /// (skip, the default), pipelined only (ZINC_QSA_WAVE_SKIP=0), or neither
    /// (ZINC_QSA_ATTN_PIPE=0). All three give the same result, bit for bit.
    qsa_attn: enum { plain, pipe, skip },
    /// With the skip attention and a QSA selection, a tile's blocks ordered by
    /// the 4-token quarters that see them instead of by position: each token
    /// attends to the same blocks, in another order, so the online softmax
    /// rounds differently (ZINC_QSA_OWN_ORDER=0 keeps position order and the
    /// bit-exact result).
    qsa_own_order: bool,
    qsa: ?Qsa,

    /// Compile the Qwen4 kernels and allocate the decode buffers through `guard`,
    /// which releases them if a later step of the forward setup fails.
    /// @param guard The forward pass's native init guard.
    /// @param src NUL-terminated kernel source shared with the forward pass.
    pub fn init(allocator: std.mem.Allocator, guard: anytype, model: *const loader.Model, src: [*:0]const u8, max_ctx: u32, kv_q8: bool) !State {
        // Sparse attention reads the cache directly (Qsa.direct): staging it
        // held 512 MiB at 256K and rewrote the whole context every chunk.
        // Sparse attention itself is ROCm-only (sparseAttentionFits), and so
        // are the direct kernels: elsewhere they are NVRTC stubs, never run.
        const qsa_direct = is_rocm and envOn("ZINC_QSA_DIRECT_KV");
        const layout = try qwen4.Layout.read(&model.gguf_file);
        const n = model.config.hidden_dim;
        const hn = layout.hc * n;
        const pipes: Pipes = .{
            .hc_init = try guard.createPipeline(src, "qwen4_hc_init"),
            .hc_norm = try guard.createPipeline(src, "qwen4_hc_norm"),
            .hc_lo = try guard.createPipeline(src, "qwen4_hc_lo"),
            .hc_lo_f16 = try guard.createPipeline(src, "qwen4_hc_lo_f16"),
            .hc_mix = try guard.createPipeline(src, "qwen4_hc_mix"),
            .hc_combine = try guard.createPipeline(src, "qwen4_hc_combine"),
            .ple_gate = try guard.createPipeline(src, "qwen4_ple_gate"),
            .ple_norm = try guard.createPipeline(src, "qwen4_ple_norm"),
            .ple_conv = try guard.createPipeline(src, "qwen4_ple_conv"),
            .ple_conv_par = try guard.createPipeline(src, "qwen4_ple_conv_par"),
            .ple_conv_rows = try guard.createPipeline(src, "qwen4_ple_conv_rows"),
            .keep_rows = try guard.createPipeline(src, "qwen4_slot_keep_rows"),
            .ple_rewind = try guard.createPipeline(src, "qwen4_ple_rewind"),
            .mtp_input = try guard.createPipeline(src, "qwen4_mtp_input"),
            .mtp_input_rows = try guard.createPipeline(src, "qwen4_mtp_input_rows"),
            .bf16_to_f32 = try guard.createPipeline(src, "bf16_to_f32"),
            .hc_up_mix = try guard.createPipeline(src, "qwen4_hc_up_mix"),
            .hc_up_mix_tok = blk: {
                var tok: [7]CudaPipeline = undefined;
                const tr = btokTrOn();
                inline for (.{ "2", "3", "4", "5", "6", "7", "8" }, 0..) |suf, i| tok[i] = try guard.createPipeline(src, if (tr) "qwen4_hc_up_mix_tok" ++ suf ++ "_tr" else "qwen4_hc_up_mix_tok" ++ suf);
                break :blk tok;
            },
            .hc_up_mix_wmma = try guard.createPipeline(src, "qwen4_hc_up_mix_wmma"),
            .hc_up_mix_wmma_q8 = try guard.createPipeline(src, "qwen4_hc_up_mix_wmma_q8"),
            .hc_mixer = try guard.createPipeline(src, "qwen4_hc_mixer"),
            .hc_mixer_q8 = try guard.createPipeline(src, "qwen4_hc_mixer_q8"),
            .hc_mixer_sums_differ = try guard.createPipeline(src, "qwen4_hc_mixer_sums_differ"),
            .rows_differ = try guard.createPipeline(src, "rows_differ"),
            .hc_down_up_q8 = try guard.createPipeline(src, "qwen4_hc_down_up_q8"),
            .hc_down_up_bf16 = try guard.createPipeline(src, "qwen4_hc_down_up_bf16"),
            .hc_norm_down_up_q8 = try guard.createPipeline(src, "qwen4_hc_norm_down_up_q8"),
            .hc_norm_down_up_bf16 = try guard.createPipeline(src, "qwen4_hc_norm_down_up_bf16"),
            .hc_norm_down_up_tok_q8 = blk: {
                var tok: [norm_down_up_tok_max - 1]CudaPipeline = undefined;
                inline for (.{ "2", "3", "4", "5", "6", "7", "8" }, 0..) |suf, i| tok[i] = try guard.createPipeline(src, "qwen4_hc_norm_down_up_tok" ++ suf ++ "_q8");
                break :blk tok;
            },
            .hc_norm_down_up_tok_bf16 = blk: {
                var tok: [norm_down_up_tok_max - 1]CudaPipeline = undefined;
                inline for (.{ "2", "3", "4", "5", "6", "7", "8" }, 0..) |suf, i| tok[i] = try guard.createPipeline(src, "qwen4_hc_norm_down_up_tok" ++ suf ++ "_bf16");
                break :blk tok;
            },
            .hc_norm_down_up_tok_q8_xw = blk: {
                var tok: [norm_down_up_tok_max - 1]CudaPipeline = undefined;
                inline for (.{ "2", "3", "4", "5", "6", "7", "8" }, 0..) |suf, i| tok[i] = try guard.createPipeline(src, "qwen4_hc_norm_down_up_tok" ++ suf ++ "_q8_xw");
                break :blk tok;
            },
            .hc_norm_down_up_tok_bf16_xw = blk: {
                var tok: [norm_down_up_tok_max - 1]CudaPipeline = undefined;
                inline for (.{ "2", "3", "4", "5", "6", "7", "8" }, 0..) |suf, i| tok[i] = try guard.createPipeline(src, "qwen4_hc_norm_down_up_tok" ++ suf ++ "_bf16_xw");
                break :blk tok;
            },
            .hc_norm_down_up_tok_bf16_rr = blk: {
                var tok: [norm_down_up_tok_max - 1]CudaPipeline = undefined;
                inline for (.{ "2", "3", "4", "5", "6", "7", "8" }, 0..) |suf, i| tok[i] = try guard.createPipeline(src, "qwen4_hc_norm_down_up_tok" ++ suf ++ "_bf16_rr");
                break :blk tok;
            },
            .hc_norm_down_up_tok_bf16_rr_xw = blk: {
                var tok: [norm_down_up_tok_max - 1]CudaPipeline = undefined;
                inline for (.{ "2", "3", "4", "5", "6", "7", "8" }, 0..) |suf, i| tok[i] = try guard.createPipeline(src, "qwen4_hc_norm_down_up_tok" ++ suf ++ "_bf16_rr_xw");
                break :blk tok;
            },
            .hc_norm_down_up_q8_res = try guard.createPipeline(src, "qwen4_hc_norm_down_up_q8_res"),
            .hc_norm_down_up_bf16_res = try guard.createPipeline(src, "qwen4_hc_norm_down_up_bf16_res"),
            .hc_norm_down_up_q8_res_xw = try guard.createPipeline(src, "qwen4_hc_norm_down_up_q8_res_xw"),
            .hc_norm_down_up_bf16_res_xw = try guard.createPipeline(src, "qwen4_hc_norm_down_up_bf16_res_xw"),
            .rows_mixer_q8 = try rowsPipes(guard, src, "mixer_q8"),
            .rows_mixer_bf16 = try rowsPipes(guard, src, "mixer_bf16"),
            .rows_in = try rowsPipes(guard, src, "in"),
            .rows_out = try rowsPipes(guard, src, "out"),
            .rows_router = try rowsPipes(guard, src, "router"),
            .rows_down = try rowsPipes(guard, src, "down"),
            .rows_down_wait = try rowsPipes(guard, src, "down_wait"),
            .many_gate_up = try rocmPipe(guard, src, "qwen4_rows16_gate_up"),
            .many_gate_up_wait = try rocmPipe(guard, src, "qwen4_rows16_gate_up_wait"),
            .resident_mixer_q8 = try residentPipes(guard, src, "mixer_q8", pass_rows_max),
            .resident_mixer_bf16 = try residentPipes(guard, src, "mixer_bf16", pass_rows_max),
            .resident_in = try residentPipes(guard, src, "in", pass_rows_max),
            .resident_step = try residentPipes(guard, src, "step", rows_max),
            .resident_slot_step = .{ try rocmPipe(guard, src, "qwen4_resident_slot_step"), try rocmPipe(guard, src, "qwen4_resident_slot_step4") },
            .resident_out = try residentPipes(guard, src, "out", pass_rows_max),
            .resident_router = try residentPipes(guard, src, "router", pass_rows_max),
            .resident_gate_up = try residentPipes(guard, src, "gate_up", rows_max),
            .resident_down = try residentPipes(guard, src, "down", pass_rows_max),
            .attention_rows = try rocmPipe(guard, src, "qwen4_attention_rows_q8"),
            .hc_combine_norm = try guard.createPipeline(src, "qwen4_hc_combine_norm"),
            .qsa_store = try guard.createPipeline(src, "qwen4_qsa_store_keys"),
            .qsa_pool = try guard.createPipeline(src, "qwen4_qsa_pool"),
            .qsa_q = try guard.createPipeline(src, "qwen4_qsa_q"),
            .qsa_score = try guard.createPipeline(src, "qwen4_qsa_score"),
            .qsa_select = try guard.createPipeline(src, "qwen4_qsa_select"),
            .qsa_select_hist = try guard.createPipeline(src, "qwen4_qsa_select_hist"),
            .qsa_select_mask = try guard.createPipeline(src, "qwen4_qsa_select_mask"),
            .qsa_early_proj = try guard.createPipeline(src, "qwen4_qsa_early_proj"),
            .qsa_early_norm = try guard.createPipeline(src, "qwen4_qsa_early_norm"),
            .qsa_early_score = try guard.createPipeline(src, "qwen4_qsa_early_score"),
            .qsa_early_pick = try guard.createPipeline(src, "qwen4_qsa_early_pick"),
            .qsa_store_rows = try guard.createPipeline(src, "qwen4_qsa_store_keys_rows"),
            .qsa_pool_rows = try guard.createPipeline(src, "qwen4_qsa_pool_rows"),
            .qsa_q_rows = try guard.createPipeline(src, "qwen4_qsa_q_rows"),
            .qsa_score_rows = try guard.createPipeline(src, "qwen4_qsa_score_rows"),
            .qsa_select_rows = try guard.createPipeline(src, "qwen4_qsa_select_rows"),
            .bf16_pair = try guard.createPipeline(src, "dmmv_bf16_pair"),
            .qkv_select = try guard.createPipeline(src, "qwen4_qkv_select"),
            .qsa_q_store = try guard.createPipeline(src, "qwen4_qsa_q_store"),
            .qsa_score_wmma = try guard.createPipeline(src, "qwen4_qsa_score_wmma"),
            .qsa_score_wmma_k8 = try guard.createPipeline(src, "qwen4_qsa_score_wmma_k8"),
            .qsa_score_lanes = try guard.createPipeline(src, "qwen4_qsa_score_lanes"),
            .qsa_top_guess = try guard.createPipeline(src, "qwen4_qsa_top_guess"),
            .qsa_top_scan = try guard.createPipeline(src, "qwen4_qsa_top_scan"),
            .qsa_top_list = try guard.createPipeline(src, "qwen4_qsa_top_list"),
            .qsa_top_rescore = try guard.createPipeline(src, "qwen4_qsa_top_rescore"),
            .qsa_top_select = try guard.createPipeline(src, "qwen4_qsa_top_select"),
            .qsa_top_full = try guard.createPipeline(src, "qwen4_qsa_top_full"),
            .qsa_tile_list = try guard.createPipeline(src, "qwen4_qsa_tile_list"),
            .qsa_tile_list_words = try guard.createPipeline(src, "qwen4_qsa_tile_list_words"),
            .qsa_tile_list_quarters = try guard.createPipeline(src, "qwen4_qsa_tile_list_quarters"),
            .qsa_attention = try guard.createPipeline(src, if (!qsa_direct) "qwen4_qsa_attention" else if (kv_q8) "qwen4_qsa_attention_q8kv" else "qwen4_qsa_attention_f32kv"),
            .qsa_attention_pipe = try guard.createPipeline(src, if (!qsa_direct) "qwen4_qsa_attention_pipe" else if (kv_q8) "qwen4_qsa_attention_q8kv_pipe" else "qwen4_qsa_attention_f32kv_pipe"),
            .qsa_attention_skip = try guard.createPipeline(src, if (!qsa_direct) "qwen4_qsa_attention_skip" else if (kv_q8) "qwen4_qsa_attention_q8kv_skip" else "qwen4_qsa_attention_f32kv_skip"),
            .qsa_attention_fused = try guard.createPipeline(src, "qwen4_qsa_attention_fused_q8kv"),
            .attn_front_kv_q8 = try guard.createPipeline(src, "qwen4_attn_front_kv_q8"),
            .rope_pictures = try rocmPipe(guard, src, "rope_batched_pictures"),
            .qsa_q_pictures = try rocmPipe(guard, src, "qwen4_qsa_q_pictures"),
            .qsa_pool_pictures = try rocmPipe(guard, src, "qwen4_qsa_pool_pictures"),
            .attn_front_kv_q8_pictures = try rocmPipe(guard, src, "qwen4_attn_front_kv_q8_pictures"),
            .qsa_far_mark = try guard.createPipeline(src, "qwen4_qsa_far_mark"),
            .qsa_far_slots = try guard.createPipeline(src, "qwen4_qsa_far_slots"),
            .qsa_far_copy = try guard.createPipeline(src, "qwen4_qsa_far_copy"),
            .qsa_far_entries = try guard.createPipeline(src, "qwen4_qsa_far_entries"),
            .qsa_attention_far = try guard.createPipeline(src, "qwen4_qsa_attention_far_q8kv"),
            .qsa_stage_kv = try guard.createPipeline(src, if (kv_q8) "qwen4_qsa_stage_kv_q8kv" else "qwen4_qsa_stage_kv"),
        };
        const all_layers = model.config.n_layers + model.config.n_nextn_layers;
        const mixers = try guard.alloc(MixerTensors, 2 * all_layers);
        for (0..all_layers) |li| {
            var buf: [32]u8 = undefined;
            mixers[2 * li] = try resolveMixer(model, layout, n, try std.fmt.bufPrint(&buf, "blk.{d}.hc_attn", .{li}), true);
            mixers[2 * li + 1] = try resolveMixer(model, layout, n, try std.fmt.bufPrint(&buf, "blk.{d}.hc_ffn", .{li}), true);
        }
        const head = try resolveMixer(model, layout, n, "output_hc", false);
        const nextn_head: ?MixerTensors = if (model.config.n_nextn_layers == 0) null else blk: {
            var buf: [48]u8 = undefined;
            break :blk try resolveMixer(model, layout, n, try std.fmt.bufPrint(&buf, "blk.{d}.nextn.hc_head", .{model.config.n_layers}), false);
        };

        // The widest BF16 projection a prefill chunk runs: the mixers and the
        // SSM beta/alpha views.
        var wide_elems: u64 = 2 * @as(u64, model.config.ssm_dt_rank) * n;
        for (mixers) |m| inline for (.{ m.down, m.up }) |t| {
            if (t.info.type_ == .bf16) wide_elems = @max(wide_elems, t.info.numElements());
        };

        var ple: ?Ple = null;
        if (layout.ple_layer) |ple_layer| {
            const table = model.get("per_layer_token_embd.weight") orelse return error.MissingTensor;
            if (table.info.dims[0] != layout.ple_dim or table.info.dims[1] < layout.pleRowsRequired()) return error.InvalidQwen4Metadata;
            if (layout.ple_heads * layout.ple_dim != n) return error.InvalidQwen4Metadata;
            if (model.get("per_layer_token_embd.scale") != null) {
                log.err("Qwen4 PLE tables with a separate scale (FP8) are not supported", .{});
                return error.UnsupportedModel;
            }
            const L = ple_layer;
            const conv_w = try layerTensor(model, L, "ple_conv1d.weight");
            const norms = [_]*const LoadedTensor{
                try layerTensor(model, L, "ple_norm_key.weight"),
                try layerTensor(model, L, "ple_norm_query.weight"),
                try layerTensor(model, L, "ple_norm_conv.weight"),
            };
            for (norms) |t| if (t.info.type_ != .f32 or t.info.numElements() != hn) return error.InvalidQwen4Metadata;
            if ((conv_w.info.type_ != .bf16 and conv_w.info.type_ != .f16) or conv_w.info.numElements() != @as(u64, layout.ple_conv) * hn) {
                log.err("Qwen4: ple_conv1d must be BF16 or F16 [{d}, {d}]", .{ layout.ple_conv, hn });
                return error.UnsupportedModel;
            }
            const conv_state_len = (layout.ple_conv - 1) * layout.ngram * hn;
            ple = .{
                .layer = ple_layer,
                .table = table,
                .key_w = try layerTensor(model, L, "ple_key.weight"),
                .value_w = try layerTensor(model, L, "ple_value.weight"),
                .norm_key = norms[0],
                .norm_query = norms[1],
                .norm_conv = norms[2],
                .conv_w = conv_w,
                .tokens = try guard.alloc(u32, max_ctx),
                .conv_state = try guard.createBuffer(conv_state_len * f4),
                .conv_state_len = conv_state_len,
            };
            adviseWillNeed(model, table);
        }
        const qsa = try initQsa(allocator, guard, model, layout, max_ctx, qsa_direct);
        return .{
            .layout = layout,
            .n = n,
            .eps = model.config.rms_norm_eps,
            .pipes = pipes,
            .one = try Scratch.create(guard, false, layout, n, 1, ple != null),
            .wide = try guard.createBuffer(@intCast(wide_elems * f4)),
            .n_layers = model.config.n_layers,
            .mixers = mixers,
            .head = head,
            .nextn_head = nextn_head,
            .ple = ple,
            .fused_up_mix = envOn("ZINC_QWEN4_FUSED_MIX"),
            .hc_rows_reg = envOn("ZINC_HC_TOK_ROWS_REG"),
            .hc_res = is_rocm and envOn("ZINC_HC_RESIDENT"),
            .fused_combine = envOn("ZINC_QWEN4_FUSED_COMBINE"),
            .fused_prologue = envOn("ZINC_QSA_PROLOGUE"),
            .qkv_select = envOn("ZINC_QKV_SELECT"),
            .qsa_tile_words = envOn("ZINC_QSA_TILE_WORDS"),
            .qsa_attn = if (!envOn("ZINC_QSA_ATTN_PIPE")) .plain else if (!envOn("ZINC_QSA_WAVE_SKIP")) .pipe else .skip,
            .qsa_own_order = envOn("ZINC_QSA_OWN_ORDER"),
            .qsa = qsa,
        };
    }

    /// Start mapping the PLE table's pages (see Prefault). Call once the
    /// owner can no longer fail to initialize: deinit stops the thread, which
    /// must end before the model is unmapped.
    pub fn startPrefault(self: *State, allocator: std.mem.Allocator, model: *const loader.Model) void {
        if (self.ple) |*p| {
            if (p.prefault == null) p.prefault = Prefault.start(allocator, model, p.table);
        }
    }

    /// Resolve the indexer of every QSA layer and allocate its key caches,
    /// or return null when no position within `max_ctx` selects blocks.
    fn initQsa(allocator: std.mem.Allocator, guard: anytype, model: *const loader.Model, layout: qwen4.Layout, max_ctx: u32, direct: bool) !?Qsa {
        const kpool = layout.compress_ratio;
        // ZINC_QWEN4_QSA=0 attends to every key (a diagnostic, not the model).
        if (kpool == 0 or !envOn("ZINC_QWEN4_QSA")) return null;
        // ZINC_QWEN4_QSA_TOP_K overrides the key budget, for validation against
        // the reference implementation's --override-kv qwen4exp.attention.indexer.top_k=int:N.
        const top_k = if (host_io.getenv("ZINC_QWEN4_QSA_TOP_K")) |v| std.fmt.parseInt(u32, v, 10) catch layout.indexer_top_k else layout.indexer_top_k;
        if (top_k < kpool or top_k % kpool != 0) return error.InvalidQwen4Metadata;
        const n_top = top_k / kpool;
        if (max_ctx <= (n_top + 1) * kpool - 1) return null;
        // The scoring kernel gives each lane four of 128 values; its query tile holds 512.
        if (layout.indexer_dim != 128 or layout.indexer_heads == 0 or layout.indexer_heads * layout.indexer_dim > 512) {
            log.err("Qwen4 QSA: indexer of {d} heads x {d} is not supported (needs 128-wide heads, at most 4)", .{ layout.indexer_heads, layout.indexer_dim });
            return error.UnsupportedModel;
        }
        const dim = layout.indexer_dim;
        // Complete blocks only: with sparseAttention's base + T check, a chunk
        // reaching into a final partial block takes the BLAS path.
        const max_blocks = max_ctx / kpool;
        // The whole context up to raw_ring_max rows: position p is then row p
        // and nothing wraps, whatever max_ctx is. A longer context reuses
        // raw_ring_max rows, whole blocks, so a block's keys never straddle
        // the wrap.
        const ring = @min(max_ctx, raw_ring_max);
        if (ring < max_ctx and ring % kpool != 0) return error.UnsupportedModel;
        const all_layers = model.config.n_layers + model.config.n_nextn_layers;
        const key_weights = try allocator.alloc(f32, dim);
        defer allocator.free(key_weights);
        const layers = try guard.alloc(?QsaLayer, all_layers);
        @memset(layers, null);
        var count: u32 = 0;
        var every_block = false; // a layer attends to every block
        for (0..all_layers) |li| {
            const L: u32 = @intCast(li);
            if (model.getLayer(L, "attn_q.weight") == null) continue;
            if (qwen4.Layout.compressRatio(model.layerMetadata(L), L) == 0) {
                every_block = true;
                continue;
            }
            const q_proj = try layerTensor(model, L, "indexer.q_proj.weight");
            const k_proj = try layerTensor(model, L, "indexer.k_proj.weight");
            const q_norm = try layerTensor(model, L, "indexer.q_norm.weight");
            const k_norm = try layerTensor(model, L, "indexer.k_norm.weight");
            if (q_proj.info.dims[1] != layout.indexer_heads * dim or k_proj.info.dims[1] != dim or
                q_norm.info.type_ != .f32 or q_norm.info.numElements() != dim or
                k_norm.info.type_ != .f32 or k_norm.info.numElements() != dim)
                return error.InvalidQwen4Metadata;
            buffer.download(guard.ctx, &k_norm.gpu_buffer, std.mem.sliceAsBytes(key_weights));
            var largest: f32 = 0;
            for (key_weights) |w| largest = @max(largest, @abs(w));
            layers[li] = .{
                .q_proj = q_proj,
                .k_proj = k_proj,
                .q_norm = q_norm,
                .k_norm = k_norm,
                .raw = try keyBuffer(guard, model, @as(usize, ring) * dim * 2),
                .pooled = try keyBuffer(guard, model, @as(usize, max_blocks) * dim * 2),
                // The rotation and the rounding to F16 change it by under 0.06%.
                .key_length = 1.001 * @sqrt(@as(f32, @floatFromInt(dim))) * largest,
            };
            count += 1;
        }
        if (count == 0) return null;
        const score_rows: u32 = @intCast(std.math.clamp(qsa_score_bytes / (@as(usize, max_blocks) * f4), 1, 256));
        const top = is_rocm and max_blocks >= top_min_blocks;
        const top_words = 3 * @as(usize, top_rows) + ceilDiv(top_rows, 16) * (1 + @as(usize, topListed(max_blocks)) + ceilDiv(max_blocks, 32));
        log.info("QSA: {d} layers keep the top {d} of up to {d} blocks of {d} keys", .{ count, n_top, max_blocks, kpool });
        const words = ceilDiv(max_blocks, 32);
        // ROCm splits a long decode or verify row's selection over several
        // workgroups. ZINC_QSA_SELECT_SPLIT_BLOCKS sets the fewest blocks it
        // splits (0 never splits).
        var split_min_blocks: u32 = std.math.maxInt(u32);
        var ws: CudaBuffer = no_buffer;
        var ws_stride: u32 = 0;
        if (is_rocm and words <= Qsa.split_max_words) {
            split_min_blocks = if (host_io.getenv("ZINC_QSA_SELECT_SPLIT_BLOCKS")) |v| std.fmt.parseInt(u32, v, 10) catch default_split_min_blocks else default_split_min_blocks;
            if (split_min_blocks == 0) split_min_blocks = std.math.maxInt(u32);
        }
        if (split_min_blocks <= max_blocks) {
            ws_stride = std.mem.alignForward(u32, Qsa.split_ws_head + words, 64);
            const zeros = try allocator.alloc(u32, @as(usize, Qsa.list_rows) * ws_stride);
            defer allocator.free(zeros);
            @memset(zeros, 0);
            ws = try guard.createBuffer(zeros.len * @sizeOf(u32));
            buffer.upload(guard.ctx, &ws, std.mem.sliceAsBytes(zeros));
            log.info("QSA: decode and verify rows of {d} or more blocks ({d} tokens) split their selection over workgroups", .{ split_min_blocks, @as(u64, split_min_blocks) * kpool });
        }
        var cand: CudaBuffer = no_buffer;
        if (is_rocm and kpool == 4 and words <= qsa_cand_max_words) {
            const zeros = try allocator.alloc(u32, 4 * qsa_cand_layers + @as(usize, qsa_early_rows) * qsa_cand_word_bits * words);
            defer allocator.free(zeros);
            @memset(zeros, 0);
            cand = try guard.createBuffer(zeros.len * @sizeOf(u32));
            buffer.upload(guard.ctx, &cand, std.mem.sliceAsBytes(zeros));
        }
        return .{
            .direct = direct,
            .cand = cand,
            .ws = ws,
            .ws_stride = ws_stride,
            .split_min_blocks = split_min_blocks,
            .kpool = kpool,
            .heads = layout.indexer_heads,
            .dim = dim,
            .n_top = n_top,
            .max_blocks = max_blocks,
            .words = ceilDiv(max_blocks, 32),
            .tile_stride = if (every_block) max_blocks else @min(max_blocks, 16 * (n_top + 1)),
            .far_first = max_blocks,
            .ring = ring,
            .ring_wraps = ring < max_ctx,
            .layers = layers,
            // Decode's one-token scratch; prefill grows it with qsaScratch.
            .cap = 1,
            .q = try guard.createBuffer(@as(usize, layout.indexer_heads) * dim * f4),
            .k = try guard.createBuffer(@as(usize, dim) * f4),
            .mask = try guard.createBuffer(@as(usize, ceilDiv(max_blocks, 32)) * @sizeOf(u32)),
            .scores = try guard.createBuffer(@max(@as(usize, score_rows) * max_blocks * f4, if (is_rocm) @min(qsa_score_bytes, @as(usize, top_rows) * max_blocks * f4) else 0, if (top) @as(usize, top_rows) * top_pairs * 2 * @sizeOf(u32) else 0)),
            .score_rows = score_rows,
            .tail_pass = tailPass(max_blocks, kpool, score_rows),
            .top_ws = if (top) try guard.createBuffer(top_words * @sizeOf(u32)) else no_buffer,
            .kv_dim = model.config.n_kv_heads * model.config.head_dim,
            .list = try guard.createBuffer(@as(usize, slot_rows_max) * (1 + @as(usize, n_top) * kpool + kpool - 1) * @sizeOf(u32)),
        };
    }

    /// The indexer reads every key for every token: all of them are in device
    /// memory, whatever the K/V cache does.
    fn keyBuffer(guard: anytype, model: *const loader.Model, size: usize) !CudaBuffer {
        return paged_rows.createBuffer(guard, model, size, size);
    }

    /// Keep device slots for the K/V blocks from cache position `device_tokens`
    /// on, which system memory holds (paged_rows.PagedRows): `most` of them, or
    /// ZINC_QSA_FAR_SLOTS. 0 reads the blocks over the bus. Call once, while
    /// the owner initializes. With `later` they only have their addresses until
    /// openFar.
    pub fn stageFar(self: *State, guard: anytype, allocator: std.mem.Allocator, device_tokens: u32, most: u32, later: bool) !void {
        const qsa = if (self.qsa) |*q| q else return;
        self.farFrom(device_tokens);
        // qwen4_qsa_far_copy moves blocks of four keys of two 256-wide heads.
        if (!sparseAttentionFits(qsa) or !qsa.direct or qsa.far_first >= qsa.max_blocks or qsa.kpool != 4 or qsa.kv_dim != 512) return;
        const wanted = if (host_io.getenv("ZINC_QSA_FAR_SLOTS")) |v| std.fmt.parseInt(u32, v, 10) catch most else most;
        const slots = @min(wanted, Qsa.max_far_slots, qsa.max_blocks - qsa.far_first);
        if (slots == 0) return;
        qsa.far_words = ceilDiv(qsa.max_blocks - qsa.far_first, 32);
        const block_bytes = try kv_storage.Format.q8.bytes(qsa.kpool, qsa.kv_dim);
        // Slot 0 stays empty: an entry holds its slot plus one.
        const size = (@as(usize, slots) + 1) * block_bytes;
        inline for (.{ &qsa.far_k, &qsa.far_v }) |b| b.* = if (later) try paged_rows.reserve(guard, size) else try guard.createBuffer(size);
        // The marks start, and each use leaves them, clear.
        const zeros = try allocator.alloc(u32, 3 * @as(usize, qsa.far_words) + 2 + slots);
        defer allocator.free(zeros);
        @memset(zeros, 0);
        qsa.far_ws = try guard.createBuffer(zeros.len * @sizeOf(u32));
        buffer.upload(guard.ctx, &qsa.far_ws, std.mem.sliceAsBytes(zeros));
        qsa.far_most = slots;
        if (!later) qsa.far_slots = slots;
        log.info("QSA: prompt chunks stage up to {d} key blocks past {d} tokens in device memory", .{ slots, device_tokens });
    }

    /// Device memory that stageFar's slots take once they have some.
    pub fn farBytes(self: *const State) u64 {
        const qsa = if (self.qsa) |*q| q else return 0;
        return if (qsa.far_most > 0) qsa.far_k.size + qsa.far_v.size else 0;
    }

    pub fn farOpen(self: *const State) bool {
        return if (self.qsa) |*qsa| qsa.far_slots > 0 else false;
    }

    /// Give stageFar's slots, made with `later`, their memory.
    pub fn openFar(self: *State, ctx: ?*shim.CudaCtx) !void {
        const qsa = if (self.qsa) |*q| q else return;
        if (qsa.far_most == 0 or qsa.far_slots > 0) return;
        errdefer self.closeFar(ctx);
        for ([_]*const CudaBuffer{ &qsa.far_k, &qsa.far_v }) |b| try buffer.mapPages(ctx, b, 0, b.size);
        qsa.far_slots = qsa.far_most;
    }

    /// Take it back, once every launch is done.
    pub fn closeFar(self: *State, ctx: ?*shim.CudaCtx) void {
        const qsa = if (self.qsa) |*q| q else return;
        qsa.far_slots = 0;
        for ([_]*const CudaBuffer{ &qsa.far_k, &qsa.far_v }) |b| buffer.unmapPages(ctx, b, 0);
    }

    /// System memory holds the K/V of the current sequence from position
    /// `device_tokens` on: no earlier one than stageFar was given.
    pub fn farFrom(self: *State, device_tokens: u32) void {
        if (self.qsa) |*qsa| qsa.far_first = @min(qsa.max_blocks, device_tokens / qsa.kpool);
    }

    /// Copy the blocks in system memory that the `tiles` tile lists name to
    /// device slots, once each, and note the slots in the entries.
    fn stageBlocks(self: *const State, cmd: *command.CudaCommand, k: *const CudaBuffer, v: *const CudaBuffer, tiles: u32) void {
        const qsa = &self.qsa.?;
        const push = QsaFarPush{ .stride = qsa.tile_stride, .first = qsa.far_first, .words = qsa.far_words, .cap = qsa.far_slots };
        const size = @sizeOf(QsaFarPush);
        cmd.dispatch(&self.pipes.qsa_far_mark, .{ tiles, 1, 1 }, .{ 256, 1, 1 }, &.{ &qsa.tile_list, &qsa.tile_count, &qsa.far_ws }, &push, size, 0);
        cmd.dispatch(&self.pipes.qsa_far_slots, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &.{&qsa.far_ws}, &push, size, 0);
        cmd.dispatch(&self.pipes.qsa_far_copy, .{ @min(qsa.far_slots, 64), 1, 1 }, .{ 256, 1, 1 }, &.{ &qsa.far_ws, k, v, &qsa.far_k, &qsa.far_v }, &push, size, 0);
        cmd.dispatch(&self.pipes.qsa_far_entries, .{ tiles, 1, 1 }, .{ 256, 1, 1 }, &.{ &qsa.tile_list, &qsa.tile_count, &qsa.far_ws }, &push, size, 0);
    }

    /// Size the QSA token scratch for chunks of `T` tokens. Grows only; the
    /// caller guarantees no earlier work still reads it.
    pub fn qsaScratch(self: *State, ctx: ?*shim.CudaCtx, T: u32) !void {
        const qsa = if (self.qsa) |*q| q else return;
        if (qsa.cap >= T) return;
        // A launch stores its T keys, then pools from up to kpool - 1 rows
        // before them: those rows must not wrap onto each other.
        // Default chunks hold at most 4,096 tokens; only ZINC_PREFILL_CHUNK can
        // ask for this many.
        if (qsa.ring_wraps and T + qsa.kpool > qsa.ring) {
            log.err("Qwen4 QSA: a {d}-token prefill chunk does not fit the {d} raw key rows; lower ZINC_PREFILL_CHUNK", .{ T, qsa.ring });
            return error.PrefillChunkTooLarge;
        }
        qsa.destroyTokens();
        errdefer qsa.destroyTokens();
        const t: usize = T;
        qsa.q = try buffer.createBuffer(ctx, t * qsa.heads * qsa.dim * f4);
        qsa.k = try buffer.createBuffer(ctx, t * qsa.dim * f4);
        qsa.mask = try buffer.createBuffer(ctx, t * qsa.words * @sizeOf(u32));
        qsa.cap = T;
        // Best effort unless required: without these buffers sparseAttention
        // declines and the layer runs the BLAS attention path. A required
        // scratch's failure goes to the caller instead, where the chunk fit
        // shrinks the tile lists, ensureBatch evicts the weight cache, and
        // what still fails stops the load or the request.
        if (sparseAttentionFits(qsa)) allocSparse(ctx, qsa, T) catch |e| {
            if (qsa.sparse_required) return e;
            log.warn("block-sparse attention scratch unavailable ({s}); using dense attention", .{@errorName(e)});
        };
    }

    /// Require sparse attention's scratch (Qsa.sparse_required) when the
    /// model and ZINC_QSA_SPARSE_ATTN allow sparse attention at all:
    /// ZINC_QSA_SPARSE_ATTN=0 is how to ask for dense attention instead.
    pub fn requireSparseAttention(self: *State) void {
        const qsa = if (self.qsa) |*q| q else return;
        qsa.sparse_required = sparseAttentionFits(qsa);
    }

    pub fn sparseAttentionRequired(self: *const State) bool {
        return if (self.qsa) |*q| q.sparse_required else false;
    }

    /// Bytes of sparse attention's F16 staging: keys and values for the
    /// whole context.
    pub fn sparseStagingBytes(self: *const State) usize {
        const qsa = if (self.qsa) |*q| q else return 0;
        if (qsa.direct) return 0;
        return 2 * @as(usize, qsa.max_blocks) * qsa.kpool * qsa.kv_dim * 2;
    }

    /// Whether sparseAttention has its scratch: the F16 staging and the tile
    /// lists of the current token capacity.
    pub fn sparseAttentionReady(self: *const State) bool {
        const qsa = if (self.qsa) |*q| q else return false;
        return sparseAttentionFits(qsa) and (qsa.direct or qsa.stage_k.handle != null) and qsa.tile_list.handle != null;
    }

    /// Record the indexer of layer `L` for the `T` tokens at positions
    /// `base ..` whose attention input is `x`: store their raw keys, pool the
    /// blocks they complete, and, for tokens that select, score the blocks.
    /// Prefill marks the selected blocks of token t in `qsa.mask` row t; decode
    /// and verifies (`T` <= list_rows) also write each token's key list to
    /// `qsa.list`. With `keys_only` it stops after the pooled blocks, for a
    /// pass that only fills the caches.
    /// @returns True when some token selects, so attention must honor the selection.
    /// Whether qsaDispatch runs a decode token's indexer prologue fused:
    /// one token past the indexer budget, with both projections BF16 (the
    /// matrices projDispatch gives dmmv_bf16 for one token).
    fn fusedPrologue(self: *const State, ql: *const QsaLayer, T: u32, base: u32) bool {
        const qsa = &self.qsa.?;
        return self.fused_prologue and T == 1 and base + 1 > qsa.firstSparse() and qsa.dim <= 256 and qsa.dim % 32 == 0 and
            ql.k_proj.info.type_ == .bf16 and ql.q_proj.info.type_ == .bf16;
    }

    pub fn qsaDispatch(self: *const State, fwd: anytype, cmd: *command.CudaCommand, L: u32, x: *const CudaBuffer, T: u32, base: u32, rope: Rope, keys_only: bool) bool {
        return self.qsaRecord(fwd, cmd, L, x, T, base, rope, keys_only, null);
    }

    /// qsaDispatch for a decode token or a short verify, recorded before the
    /// Q, K and V projections of the same `x` and launched beside them
    /// (kernels.cu's qwen4_qsa_early_*). Each launch waits for the blocks of
    /// the one before it, the first for the mixer launch that wrote `x` if
    /// that counts its blocks done (chainLiveNext) and else in order; the
    /// record left in chain_live lets the projections start beside them all
    /// (multi4Dispatch, multi4BtokDispatch). The attention's next launch in
    /// order waits for everything. The words are those of qsaDispatch's
    /// launches, but for `qsa.mask`, which these do not write: at so few rows
    /// attention reads the key lists only.
    /// @returns What qsaDispatch would, or null, recording nothing, for a
    /// token count, position or shapes these kernels do not take, and for
    /// pictures.
    pub fn qsaDispatchEarly(self: *const State, fwd: anytype, cmd: *command.CudaCommand, L: u32, x: *const CudaBuffer, T: u32, base: u32, rope: Rope, keys_only: bool) ?bool {
        if (comptime !is_rocm) return null;
        if (rope.turn.table != null) return null;
        const qsa = if (self.qsa) |*q| q else return null;
        const ql = if (qsa.layers[L]) |*l| l else return null;
        if (!fwd.earlyIndexer(T) or T > qsa_early_rows or T > qsa.cap or T > qsa.score_rows or qsa.cand.handle == null or L >= qsa_cand_layers) return null;
        if (self.n != 2048 or qsa.dim != 128 or qsa.heads > 4 or ql.k_proj.info.type_ != .bf16 or ql.q_proj.info.type_ != .bf16) return null;
        const block = [3]u32{ 256, 1, 1 };
        const first = qsa.firstSparse();
        const selects = !keys_only and base + T > first;
        const heads: u32 = if (selects) qsa.heads else 0;
        const chain = &fwd.chain_buf;

        const live: ?u32 = fwd.chainLiveNext(x);
        const x_target = live orelse fwd.chain_total;
        const pp = QsaEarlyProjPush{ .rows_k = qsa.dim, .rows_q = heads * qsa.dim, .T = T, .target = x_target };
        const proj_blocks = (pp.rows_k + pp.rows_q) / 4;
        const proj_bufs = [_]*const CudaBuffer{ &ql.k_proj.gpu_buffer, &ql.q_proj.gpu_buffer, x, &qsa.k, &qsa.q, chain };
        if (live != null) {
            cmd.dispatchUnordered(&self.pipes.qsa_early_proj, .{ proj_blocks, 1, 1 }, block, &proj_bufs, &pp, @sizeOf(QsaEarlyProjPush), 0);
        } else {
            cmd.dispatch(&self.pipes.qsa_early_proj, .{ proj_blocks, 1, 1 }, block, &proj_bufs, &pp, @sizeOf(QsaEarlyProjPush), 0);
        }

        const g0 = base / qsa.kpool;
        const np = QsaEarlyNormPush{
            .key = .{ .dim = qsa.dim, .base = base, .T = T, .g0 = g0, .kpool = qsa.kpool, .rope_half = @min(rope.dim, qsa.dim) / 2, .eps = self.eps, .ring = qsa.ring, .shift = rope.turn.shift },
            .heads = heads,
            .target = fwd.chainTarget(proj_blocks),
        };
        const norm_blocks = (heads + 1) * T + (base + T) / qsa.kpool - g0;
        cmd.dispatchUnordered(&self.pipes.qsa_early_norm, .{ norm_blocks, 1, 1 }, .{ qsa.dim, 1, 1 }, &.{ &qsa.q, &ql.q_norm.gpu_buffer, rope.inv_freq, &qsa.k, &ql.raw, &ql.pooled, &ql.k_norm.gpu_buffer, chain }, &np, @sizeOf(QsaEarlyNormPush), 0);
        const done = fwd.chainTarget(norm_blocks);

        if (selects) {
            const t0: u32 = if (base >= first) 0 else first - base;
            const rows = T - t0;
            const blocks = (base + T) / qsa.kpool;
            const groups = @min(ceilDiv(blocks, 256), qsa_early_score_groups);
            const sp = QsaEarlyScorePush{
                .p = .{ .t0 = t0, .base = base, .heads = qsa.heads, .stride = qsa.max_blocks, .kpool = qsa.kpool, .n_top = qsa.n_top, .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(qsa.dim))), .rows = rows },
                .target = done,
                .words = if (blocks > qsa_pick_max) qsa.words else 0,
                .layer = L,
            };
            cmd.dispatchUnordered(&self.pipes.qsa_early_score, .{ groups, 1, 1 }, block, &.{ &qsa.q, &ql.pooled, &qsa.scores, &qsa.cand, chain }, &sp, @sizeOf(QsaEarlyScorePush), 0);
            const ep = QsaEarlyPickPush{ .p = selectPush(qsa, t0, base, T), .target = fwd.chainTarget(groups), .layer = L };
            cmd.dispatchUnordered(&self.pipes.qsa_early_pick, .{ rows, 1, 1 }, block, &.{ &qsa.scores, &qsa.cand, &qsa.list, chain }, &ep, @sizeOf(QsaEarlyPickPush), 0);
        }
        fwd.chain_live = .{ .cmd = @ptrCast(cmd.handle), .count = cmd.dispatch_count, .out = x, .seq = command.dispatch_seq, .target = x_target };
        return selects;
    }

    /// Whether decode runs the selection of the token at `pos` of layer `L`
    /// inside its Q, K and V launch: a token that selects in one workgroup
    /// (qsaRowSelects), unless ZINC_QKV_SELECT=0.
    pub fn qkvSelects(self: *const State, L: u32, pos: u32) bool {
        return self.qkv_select and self.qsaRowSelects(L, pos);
    }

    /// qsaDispatch for the decode token at `pos`, leaving its selection to
    /// qkvSelectDispatch when it takes one workgroup. `qsa` is qsaDispatch's
    /// result; `deferred` says whether the selection was left (then the token's
    /// scores are written and qkvSelectDispatch must follow). A token that
    /// selects nothing, or splits its selection, gets everything here.
    pub fn qsaDispatchScores(self: *const State, fwd: anytype, cmd: *command.CudaCommand, L: u32, x: *const CudaBuffer, pos: u32, rope: Rope) struct { qsa: bool, deferred: bool } {
        var deferred = false;
        const qsa = self.qsaRecord(fwd, cmd, L, x, 1, pos, rope, false, &deferred);
        return .{ .qsa = qsa, .deferred = deferred };
    }

    /// A decode token's Q8_0 Q, K and V projections (`rows` rows of `w`[s]
    /// from `x` into `y`[s], K = `k`) in one launch, with the QSA selection
    /// qsaDispatchScores left for the token at `pos`. Each row and the mask
    /// and key list are those of dmmv_q8_0_fast's launches and qwen4_qsa_select,
    /// bit for bit.
    pub fn qkvSelectDispatch(self: *const State, cmd: *command.CudaCommand, pos: u32, k: u32, rows: [3]u32, w: [3]*const CudaBuffer, x: *const CudaBuffer, y: [3]*const CudaBuffer) void {
        const qsa = if (self.qsa) |*q| q else unreachable; // after qsaDispatchScores deferred
        const push = QkvSelectPush{ .K = k, .rows = rows, .select = 1, .sel = selectPush(qsa, 0, pos, 1) };
        cmd.dispatch(&self.pipes.qkv_select, .{ 1 + ceilDiv(rows[0] + rows[1] + rows[2], 4), 1, 1 }, .{ 256, 1, 1 }, &.{ w[0], w[1], w[2], x, y[0], y[1], y[2], &qsa.scores, &qsa.mask, &qsa.list }, &push, @sizeOf(QkvSelectPush), 0);
    }

    fn selectPush(qsa: *const Qsa, t0: u32, base: u32, T: u32) QsaSelectPush {
        return .{ .t0 = t0, .base = base, .kpool = qsa.kpool, .n_top = qsa.n_top, .stride = qsa.max_blocks, .words = qsa.words, .with_list = @intFromBool(T <= Qsa.list_rows), .list_stride = qsa.listStride() };
    }

    /// Pool the `n` blocks that `kp`'s tokens complete.
    fn poolDispatch(self: *const State, cmd: *command.CudaCommand, ql: *const QsaLayer, n: u32, rope: Rope, kp: *const QsaKeyPush) void {
        const block = [3]u32{ kp.dim, 1, 1 };
        if (rope.turn.table) |at| {
            cmd.dispatch(&self.pipes.qsa_pool_pictures, .{ n, 1, 1 }, block, &.{ &ql.raw, &ql.pooled, &ql.k_norm.gpu_buffer, rope.inv_freq, at }, kp, @sizeOf(QsaKeyPush), 0);
        } else cmd.dispatch(&self.pipes.qsa_pool, .{ n, 1, 1 }, block, &.{ &ql.raw, &ql.pooled, &ql.k_norm.gpu_buffer, rope.inv_freq }, kp, @sizeOf(QsaKeyPush), 0);
    }

    /// qsaDispatch; with `deferred`, a single token whose selection takes one
    /// workgroup gets none (qkvSelectDispatch runs it), and `deferred` is set.
    fn qsaRecord(self: *const State, fwd: anytype, cmd: *command.CudaCommand, L: u32, x: *const CudaBuffer, T: u32, base: u32, rope: Rope, keys_only: bool, deferred: ?*bool) bool {
        const qsa = if (self.qsa) |*q| q else return false;
        const ql = if (qsa.layers[L]) |*l| l else return false;
        std.debug.assert(T <= qsa.cap);
        const rope_half = @min(rope.dim, qsa.dim) / 2;
        const kp = QsaKeyPush{ .dim = qsa.dim, .base = base, .T = T, .g0 = base / qsa.kpool, .kpool = qsa.kpool, .rope_half = rope_half, .eps = self.eps, .ring = qsa.ring, .shift = rope.turn.shift };
        const qp = QsaQPush{ .dim = qsa.dim, .base = base +% rope.turn.shift, .rope_half = rope_half, .eps = self.eps };
        const completed = (base + T) / qsa.kpool - kp.g0;
        const first = qsa.firstSparse();
        if (!keys_only and rope.turn.table == null and self.fusedPrologue(ql, T, base)) {
            // Decode past the budget: the K and Q projections in one launch
            // (each matrix's dmmv_bf16 rows, as projDispatch launches them
            // for one token), then the key's store beside the query heads'
            // norm and RoPE. The pool reads only the stored keys.
            const mp = Bf16PairPush{ .a = .{ .M = qsa.dim, .K = self.n }, .b = .{ .M = qsa.heads * qsa.dim, .K = self.n } };
            cmd.dispatch(&self.pipes.bf16_pair, .{ mp.a.M + mp.b.M, 1, 1 }, .{ 256, 1, 1 }, &.{ &ql.k_proj.gpu_buffer, &ql.q_proj.gpu_buffer, x, &qsa.k, &qsa.q }, &mp, @sizeOf(Bf16PairPush), 0);
            const qs = QsaQStorePush{ .q = qp, .key = kp, .heads = qsa.heads };
            cmd.dispatch(&self.pipes.qsa_q_store, .{ qsa.heads + 1, 1, 1 }, .{ qsa.dim, 1, 1 }, &.{ &qsa.q, &ql.q_norm.gpu_buffer, rope.inv_freq, &qsa.k, &ql.raw }, &qs, @sizeOf(QsaQStorePush), 0);
            if (completed > 0) self.poolDispatch(cmd, ql, completed, rope, &kp);
        } else {
            fwd.projDispatch(cmd, ql.k_proj, x, &qsa.k, qsa.dim, self.n, T);
            cmd.dispatch(&self.pipes.qsa_store, .{ T, 1, 1 }, .{ qsa.dim, 1, 1 }, &.{ &qsa.k, &ql.raw }, &kp, @sizeOf(QsaKeyPush), 0);
            if (completed > 0) self.poolDispatch(cmd, ql, completed, rope, &kp);
            if (keys_only or base + T <= first) return false;
            fwd.projDispatch(cmd, ql.q_proj, x, &qsa.q, qsa.heads * qsa.dim, self.n, T);
            const grid = [3]u32{ qsa.heads, T, 1 };
            if (rope.turn.table) |at| {
                cmd.dispatch(&self.pipes.qsa_q_pictures, grid, .{ qsa.dim, 1, 1 }, &.{ &qsa.q, &ql.q_norm.gpu_buffer, rope.inv_freq, at }, &qp, @sizeOf(QsaQPush), 0);
            } else cmd.dispatch(&self.pipes.qsa_q, grid, .{ qsa.dim, 1, 1 }, &.{ &qsa.q, &ql.q_norm.gpu_buffer, rope.inv_freq }, &qp, @sizeOf(QsaQPush), 0);
        }
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(qsa.dim)));
        var t0: u32 = if (base >= first) 0 else first - base;
        if (qsa.top_ws.handle != null and T > Qsa.list_rows and (base + t0 + 1) / qsa.kpool >= top_min_blocks and envOn("ZINC_QSA_TOP") and envOn("ZINC_QSA_SCORE_WMMA")) {
            const end = t0 + topRows(T - t0, qsa.tail_pass);
            while (t0 < end) : (t0 += top_rows) self.topDispatch(cmd, ql, t0, @min(top_rows, end - t0), base, scale);
            t0 = end;
        }
        // A prompt chunk scores for as many tokens at once as the buffer holds
        // when a token's row ends with the chunk's last block instead of the
        // context's. The same tokens as below take the WMMA kernel (topRows),
        // and what it computes for a token does not depend on its neighbours.
        // ZINC_QSA_SCORE_ROUNDS=0 keeps score_rows tokens a round.
        if (is_rocm and T > Qsa.list_rows and envOn("ZINC_QSA_SCORE_WMMA") and envOn("ZINC_QSA_SCORE_ROUNDS")) {
            const stride = std.mem.alignForward(u32, @max((base + T) / qsa.kpool, 1), 64);
            const end = t0 + topRows(T - t0, qsa.tail_pass);
            const round = scoreRound(qsa.scores.size / f4, stride, end - t0);
            if (round > qsa.score_rows) {
                while (t0 < end) : (t0 += round) {
                    const rows = @min(round, end - t0);
                    self.scoreWmmaDispatch(cmd, ql, t0, rows, base, stride, scale);
                    var sel = selectPush(qsa, t0, base, T);
                    sel.stride = stride;
                    cmd.dispatch(&self.pipes.qsa_select, .{ rows, 1, 1 }, .{ 256, 1, 1 }, &.{ &qsa.scores, &qsa.mask, &qsa.list }, &sel, @sizeOf(QsaSelectPush), 0);
                }
                t0 = end;
            }
        }
        while (t0 < T) : (t0 += qsa.score_rows) {
            const rows = @min(qsa.score_rows, T - t0);
            const blocks = (base + t0 + rows) / qsa.kpool;
            // WMMA scores 16 tokens per tile: prefill chunks only. Verifies at
            // longer contexts take qwen4_qsa_score_lanes, a lane per block that
            // reads its keys once for several tokens; its scores are the
            // per-token kernel's, bit for bit.
            const lanes_groups = if (is_rocm and rows < 16) qsaLanesGroups(rows, blocks) else null;
            if (is_rocm and rows >= 16 and envOn("ZINC_QSA_SCORE_WMMA")) {
                self.scoreWmmaDispatch(cmd, ql, t0, rows, base, qsa.max_blocks, scale);
            } else if (lanes_groups != null and envOn("ZINC_QSA_SCORE_LANES")) {
                const sp = QsaScoreLanesPush{ .t0 = t0, .base = base, .heads = qsa.heads, .stride = qsa.max_blocks, .kpool = qsa.kpool, .n_top = qsa.n_top, .scale = scale, .rows = rows };
                cmd.dispatch(&self.pipes.qsa_score_lanes, .{ ceilDiv(blocks, 256), lanes_groups.?, 1 }, .{ 256, 1, 1 }, &.{ &qsa.q, &ql.pooled, &qsa.scores }, &sp, @sizeOf(QsaScoreLanesPush), 0);
            } else {
                const sp = QsaScorePush{ .t0 = t0, .base = base, .heads = qsa.heads, .stride = qsa.max_blocks, .kpool = qsa.kpool, .n_top = qsa.n_top, .scale = scale };
                cmd.dispatch(&self.pipes.qsa_score, .{ ceilDiv(blocks, 32), rows, 1 }, .{ 256, 1, 1 }, &.{ &qsa.q, &ql.pooled, &qsa.scores }, &sp, @sizeOf(QsaScorePush), 0);
            }
            if (if (T <= Qsa.list_rows) qsa.splitSlices(rows, blocks) else null) |split| {
                var sp = QsaSelectSplitPush{ .t0 = t0, .base = base, .kpool = qsa.kpool, .n_top = qsa.n_top, .words = qsa.words, .list_stride = qsa.listStride(), .slice_words = split.slice_words, .ws_stride = qsa.ws_stride, .stride = qsa.max_blocks, .pass = 0 };
                while (sp.pass < 3) : (sp.pass += 1)
                    cmd.dispatch(&self.pipes.qsa_select_hist, .{ split.slices, rows, 1 }, .{ 256, 1, 1 }, &.{ &qsa.scores, &qsa.ws }, &sp, @sizeOf(QsaSelectSplitPush), 0);
                cmd.dispatch(&self.pipes.qsa_select_mask, .{ split.slices, rows, 1 }, .{ 256, 1, 1 }, &.{ &qsa.scores, &qsa.mask, &qsa.list, &qsa.ws }, &sp, @sizeOf(QsaSelectSplitPush), 0);
                continue;
            }
            if (deferred) |d| if (T == 1) {
                d.* = true;
                continue;
            };
            const sel = selectPush(qsa, t0, base, T);
            cmd.dispatch(&self.pipes.qsa_select, .{ rows, 1, 1 }, .{ 256, 1, 1 }, &.{ &qsa.scores, &qsa.mask, &qsa.list }, &sel, @sizeOf(QsaSelectPush), 0);
        }
        return true;
    }

    /// Scores of every block the chunk tokens t0 .. t0 + rows - 1 of `ql`
    /// see, in rows of `stride`, 16 tokens a WMMA tile.
    fn scoreWmmaDispatch(self: *const State, cmd: *command.CudaCommand, ql: *const QsaLayer, t0: u32, rows: u32, base: u32, stride: u32, scale: f32) void {
        const qsa = &self.qsa.?;
        const blocks = (base + t0 + rows) / qsa.kpool;
        const sp = QsaScoreWmmaPush{ .t0 = t0, .base = base, .heads = qsa.heads, .stride = stride, .kpool = qsa.kpool, .n_top = qsa.n_top, .scale = scale, .rows = rows };
        // _k8: each workgroup stages its 16 tokens' queries once for 1,024
        // key blocks instead of 128; the scores are the same.
        const k8 = envOn("ZINC_QSA_SCORE_K8");
        cmd.dispatch(if (k8) &self.pipes.qsa_score_wmma_k8 else &self.pipes.qsa_score_wmma, .{ ceilDiv(blocks, if (k8) 1024 else 128), ceilDiv(rows, 16), 1 }, .{ 256, 1, 1 }, &.{ &qsa.q, &ql.pooled, &qsa.scores }, &sp, @sizeOf(QsaScoreWmmaPush), 0);
    }

    /// Select blocks for the chunk tokens t0 .. t0 + rows - 1 of `ql` into
    /// `mask`, word for word as the score and select launches do, without
    /// writing a score for every token and block: a sampled guess of each
    /// token's threshold, an upper bound of every score from half the products,
    /// exact scores of the blocks that may pass, and the selection among those.
    /// The last launch finds the blocks of a token whose guess failed.
    fn topDispatch(self: *const State, cmd: *command.CudaCommand, ql: *const QsaLayer, t0: u32, rows: u32, base: u32, scale: f32) void {
        const qsa = &self.qsa.?;
        const push = QsaTopPush{ .t0 = t0, .rows = rows, .base = base, .heads = qsa.heads, .kpool = qsa.kpool, .n_top = qsa.n_top, .words = qsa.words, .cap = top_pairs, .ucap = topListed(qsa.max_blocks), .scale = scale, .kmax = ql.key_length };
        const size = @sizeOf(QsaTopPush);
        const tiles = ceilDiv(rows, 16);
        const block = [3]u32{ 256, 1, 1 };
        cmd.dispatch(&self.pipes.qsa_top_guess, .{ tiles, 1, 1 }, block, &.{ &qsa.q, &ql.pooled, &qsa.top_ws }, &push, size, 0);
        cmd.dispatch(&self.pipes.qsa_top_scan, .{ ceilDiv((base + t0 + rows) / qsa.kpool, 4096), ceilDiv(rows, 128), 1 }, block, &.{ &qsa.q, &ql.pooled, &qsa.top_ws }, &push, size, 0);
        cmd.dispatch(&self.pipes.qsa_top_list, .{ tiles, 1, 1 }, block, &.{&qsa.top_ws}, &push, size, 0);
        cmd.dispatch(&self.pipes.qsa_top_rescore, .{ ceilDiv(push.ucap, 1024), tiles, 1 }, block, &.{ &qsa.q, &ql.pooled, &qsa.top_ws, &qsa.scores }, &push, size, 0);
        cmd.dispatch(&self.pipes.qsa_top_select, .{ rows, 1, 1 }, block, &.{ &qsa.scores, &qsa.top_ws, &qsa.mask }, &push, size, 0);
        cmd.dispatch(&self.pipes.qsa_top_full, .{ rows, 1, 1 }, block, &.{ &qsa.q, &ql.pooled, &qsa.top_ws, &qsa.mask }, &push, size, 0);
    }

    /// Diagnostic (ZINC_QSA_DIAG): what the last topDispatch of layer `L`, for
    /// the chunk of `T` tokens from position `at`, kept. The device must be idle.
    pub fn topDiag(self: *const State, allocator: std.mem.Allocator, ctx: ?*shim.CudaCtx, L: u32, at: u32, T: u32) void {
        const qsa = &self.qsa.?;
        const rows = topRows(T, qsa.tail_pass);
        if (qsa.top_ws.handle == null or at / qsa.kpool < top_min_blocks or rows == 0 or rows > top_rows or !envOn("ZINC_QSA_TOP")) return;
        const host = allocator.alloc(u32, 3 * top_rows + top_rows / 16) catch return;
        defer allocator.free(host);
        buffer.download(ctx, &qsa.top_ws, std.mem.sliceAsBytes(host));
        var sums = [3]u64{ 0, 0, 0 };
        var most = [3]u32{ 0, 0, 0 };
        // Pairs a token, tokens selected from every score, blocks a tile.
        for ([3][]const u32{ host[top_rows..][0..rows], host[2 * top_rows ..][0..rows], host[3 * top_rows ..][0..ceilDiv(rows, 16)] }, 0..) |part, i| {
            for (part) |v| {
                sums[i] += v;
                most[i] = @max(most[i], v);
            }
        }
        std.debug.print("QSATOP L={d} pos={d} tokens={d}: pairs mean {d} most {d}, listed mean {d} most {d}, in full {d}\n", .{ L, at, rows, sums[0] / rows, most[0], sums[2] / ceilDiv(rows, 16), most[2], sums[1] });
    }

    /// Whether the token at `pos` of layer `L` selects key blocks in one
    /// workgroup when qsaDispatch runs it alone (qwen4_qsa_select): the tokens
    /// qsaRowsDispatch takes. A token before firstSparse selects nothing, and
    /// a long row splits its selection; those keep qsaDispatch.
    pub fn qsaRowSelects(self: *const State, L: u32, pos: u32) bool {
        const qsa = if (self.qsa) |*q| q else return false;
        if (qsa.layers[L] == null or pos + 1 <= qsa.firstSparse()) return false;
        return qsa.splitSlices(1, (pos + 1) / qsa.kpool) == null;
    }

    /// Whether the indexer selects keys for a token at `pos` (in the layers
    /// that have one).
    pub fn qsaSelects(self: *const State, pos: u32) bool {
        const qsa = if (self.qsa) |*q| q else return false;
        return pos + 1 > qsa.firstSparse();
    }

    /// Whether layer `L` has QSA's indexer (its decode token stores a key).
    pub fn qsaIndexes(self: *const State, L: u32) bool {
        const qsa = if (self.qsa) |*q| q else return false;
        return qsa.layers[L] != null;
    }

    /// Whether qsaRowsDispatch has scratch for `B` rows: the projections, the
    /// scores and the key lists.
    pub fn qsaRowsFit(self: *const State, B: u32) bool {
        const qsa = if (self.qsa) |*q| q else return false;
        return B <= qsa.cap and B <= qsa.score_rows and B <= slot_rows_max;
    }

    /// qsaDispatch for rows of one Qwen4 multi-slot decode pass, each one token
    /// at its own position on its own slot, in one launch per step: entry i of
    /// `t` is row t.row[i] of `x`, whose raw and pooled keys are its slot's
    /// regions of `raw` and `pooled` (the layer's buffers of all slots,
    /// `raw_stride` and `pooled_stride` halves apart). Every entry must select
    /// (qsaRowSelects) and name its own slot. The projections run over all `B`
    /// rows of `x` with decode's arithmetic (dmmv_bf16_btok); row r's key list
    /// lands in list row r, where its attention reads it.
    pub fn qsaRowsDispatch(self: *const State, fwd: anytype, cmd: *command.CudaCommand, L: u32, x: *const CudaBuffer, B: u32, t: *const SlotRows, raw: *const CudaBuffer, pooled: *const CudaBuffer, raw_stride: u32, pooled_stride: u32, inv_freq: *const CudaBuffer, rope_dim: u32) void {
        const qsa = &self.qsa.?;
        const ql = &qsa.layers[L].?;
        std.debug.assert(t.n > 0 and self.qsaRowsFit(B));
        const rope_half = @min(rope_dim, qsa.dim) / 2;
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(qsa.dim)));
        var most: u32 = 0;
        var pools = false;
        for (t.pos[0..t.n]) |p| {
            most = @max(most, (p + 1) / qsa.kpool);
            pools = pools or (p + 1) % qsa.kpool == 0;
        }
        const push = QsaRowsPush{
            .key = .{ .dim = qsa.dim, .base = 0, .T = 1, .g0 = 0, .kpool = qsa.kpool, .rope_half = rope_half, .eps = self.eps, .ring = qsa.ring },
            .q = .{ .dim = qsa.dim, .base = 0, .rope_half = rope_half, .eps = self.eps },
            .score = .{ .t0 = 0, .base = 0, .heads = qsa.heads, .stride = qsa.max_blocks, .kpool = qsa.kpool, .n_top = qsa.n_top, .scale = scale },
            .sel = .{ .t0 = 0, .base = 0, .kpool = qsa.kpool, .n_top = qsa.n_top, .stride = qsa.max_blocks, .words = qsa.words, .with_list = 1, .list_stride = qsa.listStride() },
            .raw_stride = raw_stride,
            .pooled_stride = pooled_stride,
            .t = t.*,
        };
        const size = @sizeOf(QsaRowsPush);
        fwd.projDispatch(cmd, ql.k_proj, x, &qsa.k, qsa.dim, self.n, B);
        cmd.dispatch(&self.pipes.qsa_store_rows, .{ t.n, 1, 1 }, .{ qsa.dim, 1, 1 }, &.{ &qsa.k, raw }, &push, size, 0);
        if (pools)
            cmd.dispatch(&self.pipes.qsa_pool_rows, .{ t.n, 1, 1 }, .{ qsa.dim, 1, 1 }, &.{ raw, pooled, &ql.k_norm.gpu_buffer, inv_freq }, &push, size, 0);
        fwd.projDispatch(cmd, ql.q_proj, x, &qsa.q, qsa.heads * qsa.dim, self.n, B);
        cmd.dispatch(&self.pipes.qsa_q_rows, .{ qsa.heads, t.n, 1 }, .{ qsa.dim, 1, 1 }, &.{ &qsa.q, &ql.q_norm.gpu_buffer, inv_freq }, &push, size, 0);
        cmd.dispatch(&self.pipes.qsa_score_rows, .{ ceilDiv(most, 32), t.n, 1 }, .{ 256, 1, 1 }, &.{ &qsa.q, pooled, &qsa.scores }, &push, size, 0);
        cmd.dispatch(&self.pipes.qsa_select_rows, .{ t.n, 1, 1 }, .{ 256, 1, 1 }, &.{ &qsa.scores, &qsa.mask, &qsa.list }, &push, size, 0);
    }

    /// The indexer keys of slot rows whose tokens select nothing yet (before
    /// firstSparse): what qsaDispatch records for such a token, in one launch
    /// per step for every entry of `t` (as qsaRowsDispatch's first three).
    /// The K projection runs over all `B` rows of `x` with decode's
    /// arithmetic; each entry stores its key into its own slot's raw keys and
    /// pools the block it completes, if any. The slots must differ.
    pub fn qsaRowsKeysDispatch(self: *const State, fwd: anytype, cmd: *command.CudaCommand, L: u32, x: *const CudaBuffer, B: u32, t: *const SlotRows, raw: *const CudaBuffer, pooled: *const CudaBuffer, raw_stride: u32, pooled_stride: u32, inv_freq: *const CudaBuffer, rope_dim: u32) void {
        const qsa = &self.qsa.?;
        const ql = &qsa.layers[L].?;
        std.debug.assert(t.n > 0 and self.qsaRowsFit(B));
        var pools = false;
        for (t.pos[0..t.n]) |p| pools = pools or (p + 1) % qsa.kpool == 0;
        const push = QsaRowsPush{
            .key = .{ .dim = qsa.dim, .base = 0, .T = 1, .g0 = 0, .kpool = qsa.kpool, .rope_half = @min(rope_dim, qsa.dim) / 2, .eps = self.eps, .ring = qsa.ring },
            .q = std.mem.zeroes(QsaQPush),
            .score = std.mem.zeroes(QsaScorePush),
            .sel = std.mem.zeroes(QsaSelectPush),
            .raw_stride = raw_stride,
            .pooled_stride = pooled_stride,
            .t = t.*,
        };
        const size = @sizeOf(QsaRowsPush);
        fwd.projDispatch(cmd, ql.k_proj, x, &qsa.k, qsa.dim, self.n, B);
        cmd.dispatch(&self.pipes.qsa_store_rows, .{ t.n, 1, 1 }, .{ qsa.dim, 1, 1 }, &.{ &qsa.k, raw }, &push, size, 0);
        if (pools)
            cmd.dispatch(&self.pipes.qsa_pool_rows, .{ t.n, 1, 1 }, .{ qsa.dim, 1, 1 }, &.{ raw, pooled, &ql.k_norm.gpu_buffer, inv_freq }, &push, size, 0);
    }

    /// F16 staging for the whole cache (once, unless `direct`) and the tile
    /// lists of `T` tokens. On failure it keeps what it had: staging made by
    /// an earlier call stays for the next growth, and a half-made pair or
    /// tile list is freed.
    fn allocSparse(ctx: ?*shim.CudaCtx, qsa: *Qsa, T: u32) !void {
        if (!qsa.direct and qsa.stage_k.handle == null) {
            const bytes = @as(usize, qsa.max_blocks) * qsa.kpool * qsa.kv_dim * 2;
            var k = try buffer.createBuffer(ctx, bytes);
            errdefer buffer.freeBuffer(&k);
            qsa.stage_v = try buffer.createBuffer(ctx, bytes);
            qsa.stage_k = k;
        }
        const tiles: usize = ceilDiv(T, 16);
        // An entry is a block and its token bits, two words (kernels.cu's
        // qwen4_qsa_tile_list). The attention reads a step's 8 entries at
        // once, up to 7 past the last tile's count (zinc_qsa_entries): 8
        // entries of slack.
        var list = try buffer.createBuffer(ctx, (tiles * qsa.tile_stride + 8) * 2 * @sizeOf(u32));
        errdefer buffer.freeBuffer(&list);
        qsa.tile_count = try buffer.createBuffer(ctx, tiles * @sizeOf(u32));
        qsa.tile_list = list;
    }

    /// Record causal attention for the `T` chunk tokens at `base` that visits
    /// only the key blocks the tokens see: with `masked`, the QSA selection
    /// qsaDispatch wrote to `qsa.mask` (plus each token's tail, and every block
    /// while a token has at most n_top); otherwise every block. Each 16-token
    /// tile attends to the union of its tokens' blocks and masks per token, so
    /// the work grows with the union instead of the context.
    /// q and out are [T, n_head, head_dim]; k and v are the layer's cache (F32 or Q8).
    /// Returns false, recording nothing, when the kernel's shape limits are not
    /// met or ZINC_QSA_SPARSE_ATTN=0.
    pub fn sparseAttention(self: *const State, cmd: *command.CudaCommand, q: *const CudaBuffer, k: *const CudaBuffer, v: *const CudaBuffer, sinks: *const CudaBuffer, out: *const CudaBuffer, shape: AttnShape, T: u32, base: u32, masked: bool) bool {
        if (!self.sparseTakes(shape, T, base, masked)) return false;
        const qsa = &self.qsa.?;
        if (!qsa.direct) {
            const sp = QsaStagePush{ .blocks = ceilDiv(base + T, qsa.kpool), .kv_heads = shape.n_kv_head };
            cmd.dispatch(&self.pipes.qsa_stage_kv, .{ ceilDiv(sp.blocks * sp.kv_heads * 128, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ k, v, &qsa.stage_k, &qsa.stage_v }, &sp, @sizeOf(QsaStagePush), 0);
        }
        self.tileLists(cmd, T, base, masked, false);
        const ap = attnPush(qsa, shape, T, base);
        const kv: [2]*const CudaBuffer = if (qsa.direct) .{ k, v } else .{ &qsa.stage_k, &qsa.stage_v };
        const attn_pipe = switch (self.qsa_attn) {
            .plain => &self.pipes.qsa_attention,
            .pipe => &self.pipes.qsa_attention_pipe,
            .skip => &self.pipes.qsa_attention_skip,
        };
        cmd.dispatch(attn_pipe, .{ ceilDiv(T, 16), shape.n_kv_head, 1 }, .{ 256, 1, 1 }, &.{ q, kv[0], kv[1], &qsa.tile_list, &qsa.tile_count, sinks, out }, &ap, @sizeOf(QsaAttnPush), 0);
        return true;
    }

    /// Whether the sparse attention serves `T` tokens at `base`: its kernels'
    /// shapes, and lists and staging that hold them.
    fn sparseTakes(self: *const State, shape: AttnShape, T: u32, base: u32, masked: bool) bool {
        const qsa = if (self.qsa) |*s| s else return false;
        if (!sparseAttentionFits(qsa) or qsa.cap < T or qsa.tile_list.handle == null) return false;
        if (shape.head_dim != 256 or shape.n_kv_head == 0 or shape.n_head != 8 * shape.n_kv_head) return false;
        // Without a selection a tile lists every block.
        if (!masked and ceilDiv(base + T, qsa.kpool) > qsa.tile_stride) return false;
        // Attention (and staging) read whole blocks, which must lie inside the cache.
        return (qsa.direct or qsa.stage_k.handle != null) and qsa.kv_dim == shape.n_kv_head * shape.head_dim and base + T <= qsa.max_blocks * qsa.kpool;
    }

    fn attnPush(qsa: *const Qsa, shape: AttnShape, T: u32, base: u32) QsaAttnPush {
        return .{ .T = T, .base = base, .heads = shape.n_head, .kv_heads = shape.n_kv_head, .stride = qsa.tile_stride, .scale = shape.scale_bits, .sink = shape.sink_offset };
    }

    /// The sparse attention's list of blocks for each 16 tokens. With `beside`
    /// it may run beside the launch before it, which must not write the
    /// selection.
    fn tileLists(self: *const State, cmd: *command.CudaCommand, T: u32, base: u32, masked: bool, beside: bool) void {
        const qsa = &self.qsa.?;
        const lp = QsaTileListPush{ .T = T, .base = base, .kpool = qsa.kpool, .n_top = qsa.n_top, .words = qsa.words, .stride = qsa.tile_stride, .use_mask = @intFromBool(masked) };
        // The order matters only where a selection makes the tokens' blocks differ.
        const own = self.qsa_own_order and self.qsa_attn == .skip and masked and (base + T) / qsa.kpool > qsa.n_top;
        const list_pipe = if (own) &self.pipes.qsa_tile_list_quarters else if (self.qsa_tile_words) &self.pipes.qsa_tile_list_words else &self.pipes.qsa_tile_list;
        const bufs = [_]*const CudaBuffer{ &qsa.mask, &qsa.tile_list, &qsa.tile_count };
        if (comptime is_rocm) {
            if (beside) return cmd.dispatchUnordered(list_pipe, .{ ceilDiv(T, 16), 1, 1 }, .{ 256, 1, 1 }, &bufs, &lp, @sizeOf(QsaTileListPush), 0);
        }
        cmd.dispatch(list_pipe, .{ ceilDiv(T, 16), 1, 1 }, .{ 256, 1, 1 }, &bufs, &lp, @sizeOf(QsaTileListPush), 0);
    }

    /// Whether sparseAttentionFused serves `T` prompt tokens at `base` over a
    /// Q8 cache: where sparseAttention would run its default kernel, at the
    /// only shape qwen4_qsa_attention_fused_q8kv is written for.
    /// ZINC_QSA_ATTN_FUSED=0 keeps the separate launches.
    pub fn fusedAttentionTakes(self: *const State, shape: AttnShape, rope_dim: u32, T: u32, base: u32, masked: bool) bool {
        return envOn("ZINC_QSA_ATTN_FUSED") and self.qsa_attn == .skip and T >= 16 and self.sparseTakes(shape, T, base, masked) and self.qsa.?.direct and
            shape.n_head == 16 and shape.n_kv_head == 2 and rope_dim == 64 and shape.scale_bits == 0;
    }

    /// sparseAttention together with the launches around it, bit for bit: the
    /// queries' and keys' norm and rotation, the Q8 cache's K and V, the
    /// attention, its gate and the F16 rounding of what the out projection
    /// reads. Only where fusedAttentionTakes.
    pub fn sparseAttentionFused(self: *const State, cmd: *command.CudaCommand, bufs: FusedAttnBufs, eps: f32, shape: AttnShape, T: u32, base: u32, masked: bool) void {
        const qsa = &self.qsa.?;
        const fp = AttnFrontKvPush{ .eps = eps, .position = base, .shift = bufs.rope.turn.shift };
        const front = [3]u32{ 2 * shape.n_kv_head, T, 1 };
        if (bufs.rope.turn.table) |at| {
            cmd.dispatch(&self.pipes.attn_front_kv_q8_pictures, front, .{ 256, 1, 1 }, &.{ bufs.k, bufs.v, bufs.k_norm, bufs.rope.inv_freq, bufs.turn, bufs.cache_k, bufs.cache_v, at }, &fp, @sizeOf(AttnFrontKvPush), 0);
        } else cmd.dispatch(&self.pipes.attn_front_kv_q8, front, .{ 256, 1, 1 }, &.{ bufs.k, bufs.v, bufs.k_norm, bufs.rope.inv_freq, bufs.turn, bufs.cache_k, bufs.cache_v }, &fp, @sizeOf(AttnFrontKvPush), 0);
        self.tileLists(cmd, T, base, masked, true);
        const ap = QsaAttnFusedPush{ .a = attnPush(qsa, shape, T, base), .eps = eps };
        const grid = [3]u32{ shape.n_kv_head, ceilDiv(T, 16), 1 };
        if (qsa.far_slots > 0 and ceilDiv(base + T, qsa.kpool) > qsa.far_first) {
            self.stageBlocks(cmd, bufs.cache_k, bufs.cache_v, grid[1]);
            return cmd.dispatch(&self.pipes.qsa_attention_far, grid, .{ 256, 1, 1 }, &.{ bufs.q_gate, bufs.q_norm, bufs.turn, bufs.cache_k, bufs.cache_v, &qsa.far_k, &qsa.far_v, &qsa.tile_list, &qsa.tile_count, bufs.sinks, bufs.out }, &ap, @sizeOf(QsaAttnFusedPush), 0);
        }
        cmd.dispatch(&self.pipes.qsa_attention_fused, grid, .{ 256, 1, 1 }, &.{ bufs.q_gate, bufs.q_norm, bufs.turn, bufs.cache_k, bufs.cache_v, &qsa.tile_list, &qsa.tile_count, bufs.sinks, bufs.out }, &ap, @sizeOf(QsaAttnFusedPush), 0);
    }

    /// Release what `init` allocated once the init guard has committed.
    pub fn deinit(self: *State, allocator: std.mem.Allocator) void {
        inline for (@typeInfo(Pipes).@"struct".field_names) |f| {
            const field = &@field(self.pipes, f);
            if (comptime @TypeOf(field.*) == CudaPipeline) pipeline.freePipeline(field) else for (field) |*p| pipeline.freePipeline(p);
        }
        if (self.qsa) |*qsa| {
            for (qsa.layers) |*entry| if (entry.*) |*l| {
                buffer.freeBuffer(&l.raw);
                buffer.freeBuffer(&l.pooled);
            };
            qsa.destroyTokens();
            buffer.freeBuffer(&qsa.scores);
            buffer.freeBuffer(&qsa.top_ws);
            buffer.freeBuffer(&qsa.stage_k);
            buffer.freeBuffer(&qsa.stage_v);
            buffer.freeBuffer(&qsa.far_k);
            buffer.freeBuffer(&qsa.far_v);
            buffer.freeBuffer(&qsa.far_ws);
            buffer.freeBuffer(&qsa.list);
            buffer.freeBuffer(&qsa.cand);
            buffer.freeBuffer(&qsa.ws);
            allocator.free(qsa.layers);
        }
        self.one.destroy();
        if (self.batch) |*sc| sc.destroy();
        buffer.freeBuffer(&self.mixer_sync);
        buffer.freeBuffer(&self.wide);
        allocator.free(self.mixers);
        if (self.ple) |*p| {
            if (p.prefault) |pf| pf.finish(allocator);
            buffer.freeBuffer(&p.conv_state);
            allocator.free(p.tokens);
        }
        self.* = undefined;
    }

    /// Clear the per-sequence PLE convolution history.
    /// Prefill activations for `T` tokens. Reallocates only to grow; the caller
    /// guarantees no earlier prefill work is still reading them.
    pub fn batchScratch(self: *State, ctx: ?*shim.CudaCtx, T: u32) !*Scratch {
        if (self.batch) |*sc| {
            if (sc.cap >= T) return sc;
            self.freeBatchScratch();
        }
        self.batch = try Scratch.create(DeviceMaker{ .ctx = ctx }, true, self.layout, self.n, T, self.ple != null);
        return &self.batch.?;
    }

    /// Until the next batchScratch.
    pub fn freeBatchScratch(self: *State) void {
        if (self.batch) |*sc| sc.destroy();
        self.batch = null;
    }

    /// Hash each token with its predecessors and gather its PLE rows into
    /// `sc`'s pinned staging. `tokens[t]` sits at position `pos + t`; each one
    /// is recorded for the later positions.
    pub fn stagePle(self: *State, model: *const loader.Model, sc: *const Scratch, tokens: []const u32, pos: u32) !void {
        return self.stagePleAt(model, sc, tokens, pos, 0);
    }

    /// `stagePle` into the scratch's rows from `first_row` on: Qwen4's slot rows
    /// stage one token per row, each from its own sequence's history.
    pub fn stagePleAt(self: *State, model: *const loader.Model, sc: *const Scratch, tokens: []const u32, pos: u32, first_row: u32) !void {
        const p = if (self.ple) |*p| p else return;
        if (first_row + tokens.len > sc.cap) return error.InvalidPromptLength;
        if (pos + tokens.len > p.tokens.len) return error.ContextOverflow;
        const data = model.mmap_data orelse return error.TensorNotMapped;
        const base: usize = @intCast(model.gguf_file.tensor_data_offset + p.table.info.offset);
        const table = data[base..][0..@intCast(p.table.info.sizeBytes())];
        // Record the chunk's tokens first: each row hash reads its predecessors.
        p.record(tokens, pos);
        const Gather = struct {
            layout: *const qwen4.Layout,
            table: []const u8,
            cols: u32,
            type_: gguf.GGMLType,
            history: []const u32,
            out: []f32,
            n: usize,
            pos: u32,
            fn run(g: *const @This(), begin: usize, end: usize) void {
                const dim = g.layout.ple_dim;
                for (begin..end) |t| {
                    const at = g.pos + @as(u32, @intCast(t));
                    const start = at -| (g.layout.ngram - 1);
                    var rows: [qwen4.max_ple_heads]u32 = undefined;
                    g.layout.pleRows(g.history[at], g.history[start..at], rows[0..g.layout.ple_heads]);
                    const out = g.out[t * g.n ..][0..g.n];
                    for (rows[0..g.layout.ple_heads], 0..) |row, h|
                        loader.dequantRow(g.table, row, g.cols, g.type_, out[h * dim ..][0..dim]);
                }
            }
        };
        const gather = Gather{ .layout = &self.layout, .table = table, .cols = @intCast(p.table.info.dims[0]), .type_ = p.table.info.type_, .history = p.tokens, .out = sc.ple_host[@as(usize, first_row) * self.n ..], .n = self.n, .pos = pos };
        host_parallel.forRanges(tokens.len, 128, &gather, Gather.run);
    }

    /// Copy the staged PLE rows of `T` tokens to the device (asynchronously when capturing).
    pub fn uploadPle(self: *const State, ctx: ?*shim.CudaCtx, sc: *const Scratch, T: u32, capture: bool) void {
        if (self.ple == null) return;
        const bytes = std.mem.sliceAsBytes(sc.ple_host[0 .. @as(usize, T) * self.n]);
        if (capture) buffer.uploadAsync(ctx, &sc.ple_emb, bytes) else buffer.upload(ctx, &sc.ple_emb, bytes);
    }

    /// Copy each token's embedding in `x` into all of its residual streams.
    pub fn initDispatch(self: *const State, cmd: *command.CudaCommand, sc: *Scratch, T: u32, x: *const CudaBuffer) void {
        self.flushCombine(cmd, sc);
        sc.last = null;
        sc.xn_for = null;
        sc.xn16 = false;
        sc.xn32 = true;
        const push = self.hcPush(0);
        cmd.dispatch(&self.pipes.hc_init, .{ ceilDiv(self.n, 256), T, 1 }, .{ 256, 1, 1 }, &.{ x, &sc.res }, &push, @sizeOf(HcPush), 0);
    }

    /// Run a mixer over the residual streams of `T` tokens and write the block
    /// inputs to `out`. Layer mixers also clear `acc`, where the block then
    /// accumulates its output.
    pub fn mixDispatch(self: *const State, fwd: anytype, cmd: *command.CudaCommand, sc: *Scratch, T: u32, L: u32, mixer: Mixer, out: *const CudaBuffer, acc: *const CudaBuffer) void {
        // Whichever launches below write the streams, the next mixer finds
        // them written at this count (rowsMixer).
        defer fwd.chain_streams = fwd.chain_total;
        // A combine left for this mixer runs in its launch below; one left
        // for another mixer (not expected) is recorded first.
        var pending: ?PendingCombine = if (sc.pending) |p| if (p.T == T and p.next.L == L and p.next.mixer == mixer) p else blk: {
            self.flushCombine(cmd, sc);
            break :blk null;
        } else null;
        sc.pending = null;
        const tensors = self.mixerTensors(L, mixer);
        const hn = self.layout.hc * self.n;
        const rank = self.layout.hc_rank;
        const stride: u32 = if (mixer == .head or mixer == .nextn_head) rank else rank + self.layout.hc;
        const push = self.hcPush(stride);
        const wmma = self.upMixWmma(fwd, T, tensors, stride);
        // A fused combine already normalized the streams, writing the F32
        // xn unless this mixer's projections read neither it nor `gate`.
        const prenormed = if (sc.xn_for) |r| r.L == L and r.mixer == mixer and (sc.xn32 or wmma) else false;
        if (!prenormed) {
            const half = fwd.halfActivations(T);
            var np = push;
            np.f16_out = self.normOut(half != null, wmma);
            cmd.dispatch(&self.pipes.hc_norm, .{ self.layout.hc, T, 1 }, .{ hc_norm_threads, 1, 1 }, &.{ &sc.res, &tensors.norm.gpu_buffer, &sc.xn, half orelse &sc.xn, &sc.rinv }, &np, @sizeOf(HcPush), 0);
            sc.xn16 = half != null;
            sc.xn32 = np.f16_out & 2 == 0;
        }
        sc.xn_for = null;
        sc.last = .{ .L = L, .mixer = mixer };
        fwd.act16_ready = sc.xn16;
        // The up projection below writes `gate`; until then it is free.
        fwd.splitk_scratch = &sc.gate;
        // The matrix-core up mix sums any split-K partials in qwen4_hc_lo_f16.
        const lo16 = wmma and envOn("ZINC_QWEN4_HC_LO_F16");
        // The matrix-core up mix also writes its output's F16 copy where the
        // block's projections read it (a layer's token mixer: f32_to_f16's;
        // its FFN: f32_split_f16's halves, for the F32 router), so they skip
        // their conversion launch. The low-rank activations then move past
        // both halves. ZINC_QWEN4_UP_MIX_X16=0 leaves the conversions to them.
        // Both halves and the low-rank rows fit in `act_f16`: the down
        // projection above already reads T * hn halves of it (wmma needs
        // halfActivations), and T * (2n + rank) <= T * hn for every chunk
        // size. The FFN's two halves are the larger need; the token mixer
        // writes one.
        const x16_fits = 2 * self.n + rank <= hn;
        const x16_mode: u32 = if (!lo16 or !x16_fits or !envOn("ZINC_QWEN4_UP_MIX_X16")) 0 else switch (mixer) {
            .attn => 1,
            .ffn => 2,
            .head, .nextn_head => 0,
        };
        const act_off: u32 = if (x16_mode != 0) 2 * T * self.n else 0;
        fwd.act16_pre = null;
        fwd.act_q8_pre = 0;
        if (pending) |p| if (T >= mixer_launch_min) {
            if (self.mixerLaunch(fwd, cmd, sc, p, tensors, L, mixer, x16_mode, out, acc)) {
                fwd.splitk_scratch = null;
                fwd.act16_ready = false;
                return;
            }
            // The four launches then: the combine and norm is the first.
            sc.pending = p;
            self.flushCombine(cmd, sc);
            pending = null;
        };
        const fused = if (T == 1) self.fusedDownUp(fwd, cmd, sc, pending, tensors, stride, mixer, out, acc, &sc.xn, &sc.lo) else if (pending) |p| self.fusedNormDownUpTok(fwd, cmd, sc, p, tensors, stride, mixer, out, acc) else false;
        if (fused) {
            fwd.splitk_defer = false;
            fwd.splitk_parts = 0;
            fwd.splitk_scratch = null;
            fwd.act16_ready = false;
            return;
        }
        fwd.splitk_defer = lo16;
        fwd.splitk_parts = 0;
        fwd.projDispatch(cmd, tensors.down, &sc.xn, &sc.lo, stride, hn, T);
        const parts = fwd.splitk_parts;
        fwd.splitk_defer = false;
        fwd.splitk_parts = 0;
        fwd.splitk_scratch = null;
        fwd.act16_ready = false;
        if (self.fused_up_mix and (T <= up_mix_max_t or fwd.rowsKernels(T)) and rank == 256) {
            const wtype: ?u32 = switch (tensors.up.info.type_) {
                .q8_0 => 0,
                .bf16 => 1,
                else => null,
            };
            if (wtype) |wt| {
                const um = UpMixPush{ .n = self.n, .hc = self.layout.hc, .rank = rank, .stride = stride, .wtype = wt };
                // A few tokens share each weight read (a speculative verify).
                if (T >= 2 and envOn("ZINC_QWEN4_UP_MIX_TOK")) {
                    if (T > up_mix_max_t) {
                        if (self.upMixHalves(cmd, sc, &tensors.up.gpu_buffer, out, acc, &um, T)) return;
                    } else {
                        cmd.dispatch(&self.pipes.hc_up_mix_tok[T - 2], .{ ceilDiv(self.n, 8), 1, 1 }, .{ 256, 1, 1 }, &.{ &tensors.up.gpu_buffer, &sc.lo, &sc.xn, out, acc }, &um, @sizeOf(UpMixPush), 0);
                        return;
                    }
                }
                cmd.dispatch(&self.pipes.hc_up_mix, .{ ceilDiv(self.n, 8), T, 1 }, .{ 256, 1, 1 }, &.{ &tensors.up.gpu_buffer, &sc.lo, &sc.xn, out, acc }, &um, @sizeOf(UpMixPush), 0);
                return;
            }
        }
        if (lo16) {
            const lp = HcLoF16Push{ .hc = self.layout.hc, .rank = rank, .stride = stride, .parts = parts, .n_tot = T * stride, .act_off = act_off };
            cmd.dispatch(&self.pipes.hc_lo_f16, .{ ceilDiv(stride, 256), T, 1 }, .{ 256, 1, 1 }, &.{ &sc.gate, &sc.lo, &sc.lo_act, fwd.halfActivations(T).? }, &lp, @sizeOf(HcLoF16Push), 0);
        } else {
            cmd.dispatch(&self.pipes.hc_lo, .{ ceilDiv(stride, 256), T, 1 }, .{ 256, 1, 1 }, &.{ &sc.lo, &sc.lo_act }, &push, @sizeOf(HcPush), 0);
        }
        // Prefill on the matrix cores: the up GEMM and the mix in one kernel,
        // from the F16 copies of the weight and the low-rank activations.
        if (wmma) {
            // upMixWmma checked that the copy exists.
            const w16 = fwd.f16Weight(cmd, tensors.up, hn, rank).?;
            if (!lo16) fwd.act16Prepare(cmd, &sc.lo_act, T * rank);
            // The zeros for `acc` are left out when the block's next write
            // there overwrites it or takes it as zero (accSkippable).
            // Invariant: with the zeros left out, `hidden` holds the previous
            // block's values, and every other path that adds into it calls
            // zeroHiddenIfUnset first. A new writer that accumulates into
            // `hidden` after an up mix must call it too, or it adds to
            // stale values.
            const skip_acc = (mixer == .attn or mixer == .ffn) and fwd.accSkippable(acc, mixer == .ffn, L, T);
            const p = HcUpMixWmmaPush{ .n = self.n, .T = T, .rank = rank, .act_off = act_off, .x16_mode = x16_mode, .x16_lo = T * self.n, .acc_zero = @intFromBool(!skip_acc) };
            if (skip_acc) fwd.hidden_unzeroed = true;
            const act16 = fwd.halfActivations(T).?;
            // The FFN's up mix also quantizes its output for the routed
            // experts (ZINC_QWEN4_UP_MIX_Q8=0 leaves it to quantize_act_q8_0).
            const q8: ?*const CudaBuffer = if (mixer == .ffn and envOn("ZINC_QWEN4_UP_MIX_Q8")) fwd.q8Activations() else null;
            if (q8) |q8_buf| {
                cmd.dispatch(&self.pipes.hc_up_mix_wmma_q8, .{ self.n / 128, ceilDiv(T, 32), 1 }, .{ 256, 1, 1 }, &.{ w16, act16, &sc.res, &sc.rinv, &tensors.norm.gpu_buffer, out, acc, act16, q8_buf }, &p, @sizeOf(HcUpMixWmmaPush), 0);
                fwd.act_q8_pre = @intFromPtr(out.handle);
            } else {
                cmd.dispatch(&self.pipes.hc_up_mix_wmma, .{ self.n / 128, ceilDiv(T, 32), 1 }, .{ 256, 1, 1 }, &.{ w16, act16, &sc.res, &sc.rinv, &tensors.norm.gpu_buffer, out, acc, act16 }, &p, @sizeOf(HcUpMixWmmaPush), 0);
            }
            if (x16_mode != 0) fwd.act16_pre = .{ .src = @intFromPtr(out.handle), .n = T * self.n, .split = x16_mode == 2 };
            return;
        }
        fwd.projDispatch(cmd, tensors.up, &sc.lo_act, &sc.gate, hn, rank, T);
        cmd.dispatch(&self.pipes.hc_mix, .{ ceilDiv(self.n, 256), T, 1 }, .{ 256, 1, 1 }, &.{ &sc.xn, &sc.gate, out, acc }, &push, @sizeOf(HcPush), 0);
    }

    /// qwen4_hc_up_mix_tok over `T` rows in two launches, for more rows than it has
    /// kernels for (up_mix_max_t); every row's words are the same. False, having
    /// recorded nothing, where there is no memory for the views.
    fn upMixHalves(self: *const State, cmd: *command.CudaCommand, sc: *const Scratch, up: *const CudaBuffer, out: *const CudaBuffer, acc: *const CudaBuffer, push: *const UpMixPush, T: u32) bool {
        if (comptime !is_rocm) return false;
        const first = ceilDiv(T, 2);
        const rows = [2][2]u32{ .{ 0, first }, .{ first, T - first } };
        const whole = [4]*const CudaBuffer{ &sc.lo, &sc.xn, out, acc };
        const widths = [4]usize{ push.stride, self.layout.hc * self.n, self.n, self.n };
        var views: [2][4]CudaBuffer = @splat(@splat(no_buffer));
        defer for (&views) |*half| for (half) |*v| buffer.freeBuffer(v);
        for (&views, rows) |*half, r| for (half, whole, widths) |*v, b, width| {
            v.* = buffer.aliasBuffer(b, r[0] * width * f4, r[1] * width * f4) catch return false;
        };
        for (&views, rows, 0..) |*half, r, i| {
            const pipe = &self.pipes.hc_up_mix_tok[r[1] - 2];
            const bufs = [_]*const CudaBuffer{ up, &half[0], &half[1], &half[2], &half[3] };
            const grid = [3]u32{ ceilDiv(self.n, 8), 1, 1 };
            // The second starts beside the first, which waited for what both read.
            if (i == 0) cmd.dispatch(pipe, grid, .{ 256, 1, 1 }, &bufs, push, @sizeOf(UpMixPush), 0) else cmd.dispatchUnordered(pipe, grid, .{ 256, 1, 1 }, &bufs, push, @sizeOf(UpMixPush), 0);
        }
        return true;
    }

    /// A one-token mixer's down projection and up mix in one launch
    /// (ZINC_HC_DOWN_UP, ROCm; qwen4_hc_down_up_* in kernels.cu), with the
    /// block combine and this mixer's norm that combineDispatch left
    /// `pending` in front (ZINC_HC_NORM_DOWN_UP, qwen4_hc_norm_down_up_*).
    /// The blocks take their roles in the order they start and wait for the
    /// roles before them (zinc_chain_ticket, zinc_chain_wait); each output
    /// word is the ordered launches': the same arithmetic on the same
    /// inputs. Returns false, recording nothing but a pending combine, when
    /// downUpFusible does not hold.
    fn fusedDownUp(self: *const State, fwd: anytype, cmd: *command.CudaCommand, sc: *Scratch, pending: ?PendingCombine, tensors: MixerTensors, stride: u32, mixer: Mixer, out: *const CudaBuffer, acc: *const CudaBuffer, xn: *const CudaBuffer, lo: *const CudaBuffer) bool {
        if (comptime !is_rocm) return false;
        if (!self.downUpFusible(fwd, tensors)) {
            // combineDispatch checked the same; record the combine anyway.
            if (pending != null) {
                sc.pending = pending;
                self.flushCombine(cmd, sc);
            }
            return false;
        }
        const hn = self.layout.hc * self.n;
        const wtype: u32 = if (tensors.up.info.type_ == .bf16) 1 else 0;
        const um = UpMixPush{ .n = self.n, .hc = 4, .rank = 256, .stride = stride, .wtype = wtype };
        // A token mixer's up mix blocks also count themselves done, so the
        // layer's input projections can launch beside them
        // (ForwardCuda.multi4Dispatch). Counted whether or not they do.
        const signal = mixer == .attn and fwd.use_early_in_proj;
        if (pending) |p| {
            // The combine, the norm, the down projection and the up mix in one
            // launch (qwen4_hc_norm_down_up_*): hc norm blocks, then the
            // projection's, then the up mix's.
            const q8 = tensors.down.info.type_ == .q8_0;
            // Resident (hc_res): hc_res_rows BF16 rows a block and up mix
            // blocks of 8 * hc_res_cols columns, few enough for all blocks to
            // run at once.
            const res = self.resFits();
            const rows: u32 = if (q8) 4 else if (res) hc_res_rows else 1;
            const p_blocks = ceilDiv(stride, rows);
            const up_blocks = ceilDiv(self.n, if (res) 8 * hc_res_cols else 8);
            const grid = 4 + p_blocks + up_blocks;
            // Resident, it may go early beside the launch that wrote the
            // block output (the MoE launch, or a recurrent layer's out
            // projection: ForwardCuda.plainEarlyHc), its tickets then from
            // chain_buf[48].
            const x_target: ?u32 = if (res and fwd.plainEarlyHc()) fwd.chainLiveNext(p.hidden) else null;
            const ticket_base = if (x_target != null) fwd.chainTicketsEarly(grid) else fwd.chainTickets(grid);
            const norm_target = fwd.chainTarget(4);
            const push = NormDownUpPush{ .c = p.push, .d = .{ .M = stride, .K = hn }, .u = um, .p_blocks = p_blocks, .ticket_base = ticket_base, .norm_target = norm_target, .done_target = fwd.chainTarget(p_blocks), .signal = @intFromBool(signal) };
            const bufs = [_]*const CudaBuffer{ &sc.res, p.hidden, lo, &tensors.norm.gpu_buffer, xn, &tensors.down.gpu_buffer, &tensors.up.gpu_buffer, out, acc, &fwd.chain_buf };
            if (x_target) |target| {
                const xp = NormDownUpXPush{ .p = push, .x_target = target };
                cmd.dispatchUnordered(if (q8) &self.pipes.hc_norm_down_up_q8_res_xw else &self.pipes.hc_norm_down_up_bf16_res_xw, .{ grid, 1, 1 }, .{ 256, 1, 1 }, &bufs, &xp, @sizeOf(NormDownUpXPush), 0);
            } else {
                const pipe = if (res)
                    (if (q8) &self.pipes.hc_norm_down_up_q8_res else &self.pipes.hc_norm_down_up_bf16_res)
                else if (q8) &self.pipes.hc_norm_down_up_q8 else &self.pipes.hc_norm_down_up_bf16;
                cmd.dispatch(pipe, .{ grid, 1, 1 }, .{ 256, 1, 1 }, &bufs, &push, @sizeOf(NormDownUpPush), 0);
            }
            if (signal) self.liveUpMix(fwd, cmd, out, up_blocks);
            return true;
        }
        // One launch (qwen4_hc_down_up_*): its first blocks to start are the
        // projection's (four Q8_0 rows or one BF16 row each), the rest the up
        // mix's, which wait for them.
        const q8 = tensors.down.info.type_ == .q8_0;
        const pipe = if (q8) &self.pipes.hc_down_up_q8 else &self.pipes.hc_down_up_bf16;
        const p_blocks = if (q8) ceilDiv(stride, 4) else stride;
        const grid = p_blocks + ceilDiv(self.n, 8);
        const push = DownUpPush{ .d = .{ .M = stride, .K = hn }, .u = um, .p_blocks = p_blocks, .ticket_base = fwd.chainTickets(grid), .done_target = fwd.chainTarget(p_blocks), .signal = @intFromBool(signal) };
        cmd.dispatch(pipe, .{ grid, 1, 1 }, .{ 256, 1, 1 }, &.{ &tensors.down.gpu_buffer, xn, lo, &tensors.up.gpu_buffer, out, acc, &fwd.chain_buf }, &push, @sizeOf(DownUpPush), 0);
        if (signal) self.liveUpMix(fwd, cmd, out, ceilDiv(self.n, 8));
        return true;
    }

    /// After a down/up launch with `signal`: its `blocks` up mix blocks
    /// count themselves done once they have written `out`, and the next
    /// dispatch on `cmd` may wait for them (ForwardCuda.chain_live).
    fn liveUpMix(self: *const State, fwd: anytype, cmd: *command.CudaCommand, out: *const CudaBuffer, blocks: u32) void {
        _ = self;
        const target = fwd.chainTarget(blocks);
        fwd.chain_live = .{ .cmd = @ptrCast(cmd.handle), .count = cmd.dispatch_count, .out = out, .seq = command.dispatch_seq, .target = target };
    }

    /// A B-row mixer's pending combine and norm, its down projection and its
    /// up mix in one launch (qwen4_hc_norm_down_up_tok<T>_*, kernels.cu):
    /// 4 * T combine blocks, then the projection's (four Q8_0 rows or one
    /// BF16 row each, as dmmv_q8_0_btok<T>_tr and dmmv_bf16_btok<T>_tr run
    /// them), then qwen4_hc_up_mix_tok<T>_tr's. Each word is the four
    /// launches'. Returns false, recording only the combine, when
    /// normDownUpTokFusible no longer holds.
    fn fusedNormDownUpTok(self: *const State, fwd: anytype, cmd: *command.CudaCommand, sc: *Scratch, p: PendingCombine, tensors: MixerTensors, stride: u32, mixer: Mixer, out: *const CudaBuffer, acc: *const CudaBuffer) bool {
        if (comptime !is_rocm) return false;
        const T = p.T;
        if (!self.normDownUpTokFusible(fwd, tensors, T, stride)) {
            sc.pending = p;
            self.flushCombine(cmd, sc);
            return false;
        }
        if (fwd.rowsKernels(T) and self.mixerFitsRegisters() and tensors.up.info.type_ == tensors.down.info.type_) {
            if (fwd.residentRows(T)) self.residentMixer(fwd, cmd, sc, p, tensors, stride, out, acc) else self.rowsMixer(fwd, cmd, sc, p, tensors, stride, mixer, out, acc);
            return true;
        }
        const hn = self.layout.hc * self.n;
        const q8 = tensors.down.info.type_ == .q8_0;
        // _rr: BF16 down weights, hc_rr_rows a block.
        const rr = self.hc_rows_reg and !q8;
        const p_blocks = if (q8) ceilDiv(stride, 4) else if (rr) ceilDiv(stride, hc_rr_rows) else stride;
        const grid = 4 * T + p_blocks + ceilDiv(self.n, 8);
        const wtype: u32 = if (tensors.up.info.type_ == .bf16) 1 else 0;
        // As fusedDownUp: a token mixer's input projections may launch
        // beside it (ForwardCuda.multi4BtokDispatch). In a slot pass the
        // FFN's router may too (ForwardCuda.routerTopkDispatch).
        const signal = (mixer == .attn and fwd.use_early_in_proj) or (mixer == .ffn and fwd.slotEarlyRouter(T));
        // In a slot pass the launch itself may go early beside the launch
        // that wrote the block output (the out projection or the experts'
        // down), recorded just before it: every block waits for that one's
        // blocks before it draws its ticket (x_wait in kernels.cu). Taken
        // before this launch's own counts, which follow it.
        const x_target: ?u32 = if (fwd.slotEarlyHc(T)) fwd.chainLiveNext(p.hidden) else null;
        const push = NormDownUpPush{
            .c = p.push,
            .d = .{ .M = stride, .K = hn, .acc_mode = fwd.spec_acc_mode },
            .u = .{ .n = self.n, .hc = 4, .rank = 256, .stride = stride, .wtype = wtype },
            .p_blocks = p_blocks,
            .ticket_base = fwd.chainTickets(grid),
            .norm_target = fwd.chainTarget(4 * T),
            .done_target = fwd.chainTarget(p_blocks),
            .signal = @intFromBool(signal),
        };
        const bufs = [_]*const CudaBuffer{ &sc.res, p.hidden, &sc.lo, &tensors.norm.gpu_buffer, &sc.xn, p.half orelse &sc.xn, &tensors.down.gpu_buffer, &tensors.up.gpu_buffer, out, acc, &fwd.chain_buf };
        if (x_target) |target| {
            const xp = NormDownUpXPush{ .p = push, .x_target = target };
            const pipe = if (rr) &self.pipes.hc_norm_down_up_tok_bf16_rr_xw[T - 2] else if (q8) &self.pipes.hc_norm_down_up_tok_q8_xw[T - 2] else &self.pipes.hc_norm_down_up_tok_bf16_xw[T - 2];
            cmd.dispatchUnordered(pipe, .{ grid, 1, 1 }, .{ 256, 1, 1 }, &bufs, &xp, @sizeOf(NormDownUpXPush), 0);
        } else {
            const pipe = if (rr) &self.pipes.hc_norm_down_up_tok_bf16_rr[T - 2] else if (q8) &self.pipes.hc_norm_down_up_tok_q8[T - 2] else &self.pipes.hc_norm_down_up_tok_bf16[T - 2];
            cmd.dispatch(pipe, .{ grid, 1, 1 }, .{ 256, 1, 1 }, &bufs, &push, @sizeOf(NormDownUpPush), 0);
        }
        if (signal) self.liveUpMix(fwd, cmd, out, ceilDiv(self.n, 8));
        return true;
    }

    /// fusedNormDownUpTok's launch as qwen4_rows.cu, qwen4_wide_rows.cu and
    /// qwen4_many_rows.cu have it: every block is resident at once and reads its
    /// weights before it waits. It goes early whenever the launch that wrote the
    /// block output counts itself done. It leaves out the norm's F16 copy: only
    /// this mixer could read that.
    fn rowsMixer(self: *const State, fwd: anytype, cmd: *command.CudaCommand, sc: *Scratch, p: PendingCombine, tensors: MixerTensors, stride: u32, mixer: Mixer, out: *const CudaBuffer, acc: *const CudaBuffer) void {
        const at = fwd.rowsTarget(p.hidden);
        // From five rows the down projection's blocks have the combines too, and
        // the inject values count apart (ForwardCuda.chainInject).
        const wide = p.T >= rows_wide_min;
        const many = p.T >= rows_many_min;
        const q8 = tensors.down.info.type_ == .q8_0;
        const norm_blocks = if (many) many_mixer_counts else if (wide) rows_down_blocks else 4 * p.T;
        // Of more than eight rows, those that add up the parts of the projection count.
        const down_counts: u32 = if (!many) rows_down_blocks else if (q8) 8 else 4;
        const grid = if (many) many_blocks else (if (wide) 0 else norm_blocks) + rows_down_blocks + rows_up_blocks;
        // A layer's FFN mixer starts beside its token mixer, whose blocks may
        // not all have drawn their tickets yet: the two count in different words.
        // Two mixers that count in the same one cannot meet: between them are the
        // experts' gate/up, 512 blocks a row and more, all of which wait for the
        // router behind the first of the two, and no card has room for as many.
        const own_tickets = mixer == .attn;
        const wide_flags = p.T << 8 | @as(u32, @intFromBool(fwd.rows_spread)) << 16;
        const push = RowsMixerPush{
            .p = .{
                .c = p.push,
                .d = .{ .M = stride, .K = self.layout.hc * self.n },
                .u = .{ .n = self.n, .hc = 4, .rank = 256, .stride = stride, .wtype = @intFromBool(tensors.up.info.type_ == .bf16) },
                .p_blocks = rows_down_blocks,
                .ticket_base = if (wide) fwd.chainInject() else if (own_tickets) fwd.chainTicketsEarly(grid) else fwd.chainTickets(grid),
                .norm_target = fwd.chainTarget(norm_blocks),
                .done_target = fwd.chainTarget(down_counts),
                .signal = @as(u32, if (own_tickets) 3 else 1) | if (wide) wide_flags else 0,
            },
            .x_target = at.target,
            .streams_target = if (at.early) fwd.chain_streams else at.target,
        };
        const pipes = if (q8) &self.pipes.rows_mixer_q8 else &self.pipes.rows_mixer_bf16;
        const bufs = [_]*const CudaBuffer{ &sc.res, p.hidden, &sc.lo, &tensors.norm.gpu_buffer, &sc.xn, &tensors.down.gpu_buffer, &tensors.up.gpu_buffer, out, acc, &fwd.chain_buf, &fwd.many_parts };
        fwd.rowsDispatch(cmd, rowsPipe(pipes, p.T), .{ grid, if (many) many_threads else 256 }, if (many) &bufs else bufs[0 .. bufs.len - 1], &push, @sizeOf(RowsMixerPush), at.early);
        // The up mix, and up to four rows the block that wrote the inject values.
        self.liveUpMix(fwd, cmd, out, if (many) many_mixer_counts else if (wide) rows_up_blocks else rows_up_blocks + 1);
    }

    /// The same launch of a verify on qwen4_resident_rows.cu's kernels
    /// (ForwardCuda.residentRows).
    fn residentMixer(self: *const State, fwd: anytype, cmd: *command.CudaCommand, sc: *Scratch, p: PendingCombine, tensors: MixerTensors, stride: u32, out: *const CudaBuffer, acc: *const CudaBuffer) void {
        const at = fwd.rowsTarget(p.hidden);
        // An attention layer's projections are none of these kernels.
        const last = p.next.mixer == .attn and fwd.layer_is_attn[p.next.L];
        const push = RowsMixerPush{
            .p = .{
                .c = p.push,
                .d = .{ .M = stride, .K = self.layout.hc * self.n },
                .u = .{ .n = self.n, .hc = 4, .rank = 256, .stride = stride, .wtype = @intFromBool(tensors.up.info.type_ == .bf16) },
                .p_blocks = resident_blocks,
                .ticket_base = fwd.chainInject(),
                .norm_target = fwd.chainTarget(resident_blocks),
                // One block of each group of eight adds up the projection's sums.
                .done_target = fwd.chainTarget(resident_blocks / 8),
                .signal = p.T << 8 | if (last) resident_last else 0,
            },
            .x_target = at.target,
            .streams_target = if (at.early) fwd.chain_streams else at.target,
        };
        const pipes = if (tensors.down.info.type_ == .q8_0) &self.pipes.resident_mixer_q8 else &self.pipes.resident_mixer_bf16;
        const bufs = [_]*const CudaBuffer{ &sc.res, p.hidden, &sc.lo, &tensors.norm.gpu_buffer, &sc.xn, &tensors.down.gpu_buffer, &tensors.up.gpu_buffer, out, acc, &fwd.chain_buf, &fwd.resident_parts };
        fwd.rowsDispatch(cmd, residentPipe(pipes, p.T), .{ resident_blocks, resident_threads }, &bufs, &push, @sizeOf(RowsMixerPush), at.early);
        self.liveUpMix(fwd, cmd, out, resident_blocks);
    }

    /// Whether the mixer after layer `L`'s FFN is the next layer's and adds that
    /// block's output to the streams itself (combineDispatch).
    pub fn mixesAfterFfn(self: *const State, layer_major: bool, L: u32) bool {
        return !layer_major and L + 1 < self.n_layers and !self.isPleLayer(L + 1);
    }

    /// Whether a mixer of `T` rows takes the B-token kernels fusedNormDownUpTok
    /// mirrors: ROCm, not under capture, for two to eight rows or, where the
    /// pass may have more, as qwen4_many_rows.cu's.
    fn normDownUpTokFusible(self: *const State, fwd: anytype, tensors: MixerTensors, T: u32, stride: u32) bool {
        if (!is_rocm or fwd.capturing or !fwd.use_spec_btok or T < 2) return false;
        if (T > @min(norm_down_up_tok_max, up_mix_max_t) and !(fwd.rowsKernels(T) and self.manyRowsMixer(tensors))) return false;
        return self.tokMixer(fwd, tensors, stride);
    }

    /// Whether qwen4_many_rows.cu's mixer kernels take this mixer, if tokMixer holds.
    fn manyRowsMixer(self: *const State, tensors: MixerTensors) bool {
        return self.mixerFitsRegisters() and tensors.up.info.type_ == tensors.down.info.type_;
    }

    /// Whether every layer's mixers can run on qwen4_many_rows.cu's kernels.
    pub fn takesManyRows(self: *const State, fwd: anytype) bool {
        for (0..self.n_layers) |L| for ([_]Mixer{ .attn, .ffn }) |mixer| {
            const tensors = self.mixerTensors(@intCast(L), mixer);
            if (!self.manyRowsMixer(tensors) or !self.tokMixer(fwd, tensors, self.layout.hc_rank + self.layout.hc)) return false;
        };
        return true;
    }

    /// The settings, sizes and types that fusedNormDownUpTok's kernels take: the up
    /// mix as qwen4_hc_up_mix_tok<T>_tr (hc 4, rank 256, Q8_0 or BF16 up weights),
    /// and a down projection that ForwardCuda.projDispatch runs as
    /// dmmv_q8_0_btok<T>_tr at 64 threads (fewer than 2048 rows) or as
    /// dmmv_bf16_btok<T>_tr at 256 threads on its vector path.
    fn tokMixer(self: *const State, fwd: anytype, tensors: MixerTensors, stride: u32) bool {
        if (!fwd.use_hc_norm_down_up_tok or !self.fused_up_mix or !envOn("ZINC_QWEN4_UP_MIX_TOK") or !btokTrOn()) return false;
        if (self.layout.hc != 4 or self.layout.hc_rank != 256) return false;
        if (tensors.up.info.type_ != .q8_0 and tensors.up.info.type_ != .bf16) return false;
        const hn = self.layout.hc * self.n;
        return switch (tensors.down.info.type_) {
            .q8_0 => stride < 2048 and hn % 32 == 0,
            .bf16 => hn % 8 == 0 and fwd.bf16_btok_threads == 256 and fwd.bf16BtokOn(),
            else => false,
        };
    }

    /// Whether a fusible mixer launch runs resident (hc_res).
    fn resFits(self: *const State) bool {
        return self.hc_res and self.mixerFitsRegisters();
    }

    /// Whether a fusible mixer has the size of Qwen4 35B-A3B's, for which the
    /// kernels that hold a thread's weights in registers are made: n = 2048
    /// with K = hc * n = 8192 (hc 4 and rank 256 the fusible checks already
    /// require).
    fn mixerFitsRegisters(self: *const State) bool {
        return self.n == 2048 and self.layout.hc * self.n == 8192;
    }

    /// Whether a one-token mixer's down projection and up mix can run as one
    /// launch with ticket roles (fusedDownUp): ROCm, not under capture (a
    /// replayed launch would count again and the host's running totals,
    /// chainTarget and chainTickets, would fall behind the device's), hc 4,
    /// rank 256, Q8_0 or BF16 up weights, and a down projection that
    /// dmmvDispatch would run as dmmv_q8_0_dw or dmmv_bf16.
    fn downUpFusible(self: *const State, fwd: anytype, tensors: MixerTensors) bool {
        if (!is_rocm or !fwd.use_hc_down_up or fwd.capturing or !self.fused_up_mix or self.layout.hc != 4 or self.layout.hc_rank != 256) return false;
        if (tensors.up.info.type_ != .q8_0 and tensors.up.info.type_ != .bf16) return false;
        return switch (tensors.down.info.type_) {
            .q8_0 => fwd.use_q8_dw and (self.layout.hc * self.n) % 64 == 0,
            .bf16 => true,
            else => false,
        };
    }

    /// Whether a block of a prompt mixer's launch gave up waiting for the ones
    /// before it (a bug: they run already when it starts) and went on.
    pub fn mixerGaveUp(self: *const State, ctx: ?*shim.CudaCtx) bool {
        if (self.mixer_sync.handle == null) return false;
        var words: [2]u32 = @splat(0);
        buffer.download(ctx, &self.mixer_sync, std.mem.asBytes(&words));
        return words[1] != 0;
    }

    /// HcMixerPush.k_shift for a chunk of `T` tokens, 0 for four launches.
    fn mixerShift(self: *const State, T: u32) u32 {
        return if (T >= mixer_launch_min and T <= mixer_launch_max) self.mixer_shift[ceilDiv(T, mixer_class)] else 0;
    }

    /// Whether a chunk of `T` tokens leaves a block's combine to the next
    /// mixer's launch (mixerLaunch): settings and shapes, never free VRAM.
    /// Only on the batch scratch, whose next recording is that mixer's
    /// (the prefill layer loop; see combineDispatch).
    fn mixerLaunchOn(self: *const State, fwd: anytype, sc: *const Scratch, T: u32, tensors: MixerTensors, stride: u32) bool {
        if (self.mixerShift(T) == 0 or self.batch == null or @intFromPtr(sc) != @intFromPtr(&self.batch.?)) return false;
        const hn = self.layout.hc * self.n;
        return envOn("ZINC_HC_MIXER") and fwd.hgemmParts() == mixer_parts and mixerPartBytes(T) <= sc.gate.size and
            fwd.f16WeightPairFits(tensors.down, stride, hn, tensors.up, hn, self.layout.hc_rank);
    }

    /// The combine and norm that combineDispatch left pending, this mixer's
    /// down projection, its low-rank activation and its up mix over a prompt
    /// chunk in one launch (qwen4_hc_mixer, ZINC_HC_MIXER): groups of 32
    /// tokens go through all of it while they are in the cache. The same words
    /// as the four launches, except that the normalized F16 rows and the
    /// low-rank values, which nothing reads after the mixer, stay on the
    /// chip. The partial sums go into `gate`, free until the next mixer.
    /// Returns false, with nothing but weight conversions recorded, when the
    /// weights' copies cannot be had.
    fn mixerLaunch(self: *const State, fwd: anytype, cmd: *command.CudaCommand, sc: *Scratch, p: PendingCombine, tensors: MixerTensors, L: u32, mixer: Mixer, x16_mode: u32, out: *const CudaBuffer, acc: *const CudaBuffer) bool {
        const T = p.T;
        const hn = self.layout.hc * self.n;
        const act16 = p.half orelse return false;
        var w = fwd.f16WeightPair(cmd, tensors.down, p.push.stride, hn, tensors.up, hn, self.layout.hc_rank) orelse return false;
        defer w.deinit();
        const skip_acc = fwd.accSkippable(acc, mixer == .ffn, L, T); // see mixDispatch
        const push = HcMixerPush{ .n = self.n, .T = T, .rank = self.layout.hc_rank, .stride = p.push.stride, .eps = self.eps, .lag = mixerLag(T), .k_shift = self.mixerShift(T), .x16_mode = x16_mode, .x16_lo = T * self.n, .acc_zero = @intFromBool(!skip_acc) };
        const q8: ?*const CudaBuffer = if (mixer == .ffn and envOn("ZINC_QWEN4_UP_MIX_Q8")) fwd.q8Activations() else null;
        cmd.dispatch(if (q8 != null) &self.pipes.hc_mixer_q8 else &self.pipes.hc_mixer, mixerGrid(T), .{ 1024, 1, 1 }, &.{ &sc.res, p.hidden, &sc.lo, &tensors.norm.gpu_buffer, &w.a, &w.b, &sc.rinv, &sc.gate, &self.mixer_sync, out, acc, act16, q8 orelse act16 }, &push, @sizeOf(HcMixerPush), 0);
        if (skip_acc) fwd.hidden_unzeroed = true;
        if (q8 != null) fwd.act_q8_pre = @intFromPtr(out.handle);
        if (x16_mode != 0) fwd.act16_pre = .{ .src = @intFromPtr(out.handle), .n = T * self.n, .split = x16_mode == 2 };
        return true;
    }

    /// Fill in mixer_shift: the chunk lengths for which one launch gives the
    /// same words here as the four it replaces. Its down projection adds up
    /// in hipBLASLt's order, which is hipBLASLt's own business: it depends on
    /// the length, and another version or card may do it differently. A length
    /// whose order is not one of the kernel's three keeps the four launches,
    /// and so do all of them after an error, with a log line. ZINC_HC_MIXER=0
    /// keeps them without a check.
    pub fn checkMixerLaunch(self: *State, fwd: anytype) void {
        if (comptime !is_rocm) return;
        if (!envOn("ZINC_HC_MIXER") or !self.fused_combine or !hcUpMixWmmaOn() or
            self.layout.hc != 4 or self.n != 2048 or self.layout.hc_rank != 256) return;
        for ([_]*const LoadedTensor{ self.mixers[0].down, self.mixers[0].up }) |w| if (w.info.type_ != .q8_0 and w.info.type_ != .bf16) return;
        self.findMixerShifts(fwd) catch |err| {
            self.mixer_shift = @splat(0);
            log.warn("prompt mixers: four launches each (the check of the single one failed: {s})", .{@errorName(err)});
        };
    }

    /// checkMixerLaunch's work, on the first layer's token mixer and
    /// pseudo-random streams: the partial sums for the longest and shortest
    /// length of every entry, then whole mixers. Frees everything it
    /// allocates but mixer_sync.
    fn findMixerShifts(self: *State, fwd: anytype) !void {
        const t0 = host_io.milliTimestamp();
        const ctx = fwd.ctx;
        const n = self.n;
        const hc = self.layout.hc;
        const hn = hc * n;
        const rank = self.layout.hc_rank;
        const stride = rank + hc;
        const tensors = self.mixers[0];
        const longest = @min(fwd.requestedChunk(), mixer_launch_max);
        if (longest < mixer_launch_min) return;
        const rows: usize = longest;

        self.mixer_sync = try buffer.createBuffer(ctx, mixer_sync_words * f4);
        const zeros: [mixer_sync_words]u32 = @splat(0);
        buffer.upload(ctx, &self.mixer_sync, std.mem.asBytes(&zeros));

        var bufs = CheckBuffers{ .ctx = ctx };
        defer bufs.deinit();
        const down16 = try bufs.make(@as(usize, stride) * hn * 2);
        const up16 = try bufs.make(@as(usize, hn) * rank * 2);
        const hidden = try bufs.make(rows * n * f4);
        const act16 = try bufs.make(rows * hn * 2);
        const sums = try bufs.make(rows * stride * mixer_parts * f4);
        const part = try bufs.make(mixerPartBytes(longest));
        const count = try bufs.make(2 * f4);
        buffer.upload(ctx, count, std.mem.asBytes(zeros[0..2]));
        // What the four launches (first) and the one work on.
        const Form = struct { res: *CudaBuffer, lo: *CudaBuffer, rinv: *CudaBuffer, out: *CudaBuffer };
        var forms: [2]Form = undefined;
        for (&forms) |*f| f.* = .{ .res = try bufs.make(rows * hn * f4), .lo = try bufs.make(rows * stride * f4), .rinv = try bufs.make(rows * hc * f4), .out = try bufs.make(rows * n * f4) };
        const four, const one = forms;

        // Streams and inject values, the same again every 128 tokens: what
        // changes from one block of tokens to the next is where its sums start.
        const values = try fwd.allocator.alloc(f32, rows * hn);
        defer fwd.allocator.free(values);
        const period = 128 * @as(usize, hn);
        var prng = std.Random.DefaultPrng.init(0x5eed_4a11);
        const rnd = prng.random();
        for (values[0..period]) |*x| x.* = rnd.float(f32) * 2.0 - 1.0;
        var at = period;
        while (at < values.len) : (at += period) @memcpy(values[at..][0..@min(period, values.len - at)], values[0..@min(period, values.len - at)]);
        const inject = std.mem.sliceAsBytes(values[0 .. rows * stride]);
        for (forms) |f| {
            buffer.upload(ctx, f.res, std.mem.sliceAsBytes(values));
            buffer.upload(ctx, f.lo, inject);
        }
        const block_out = std.mem.sliceAsBytes(values[0 .. rows * n]);

        const norm = &tensors.norm.gpu_buffer;
        const combine: HcPush = push: {
            var push = self.hcPush(stride);
            push.f16_out = 7;
            break :push push;
        };
        // First the order of the sums. A block output of zeros leaves the
        // streams as they are, so every launch starts from the same ones and
        // their normalized rows are needed once.
        {
            const nothing = try fwd.allocator.alloc(u8, block_out.len);
            defer fwd.allocator.free(nothing);
            @memset(nothing, 0);
            buffer.upload(ctx, hidden, nothing);
            var cmd = try command.beginCommand(ctx);
            fwd.f16Convert(&cmd, tensors.down, stride, hn, down16);
            fwd.f16Convert(&cmd, tensors.up, hn, rank, up16);
            cmd.dispatch(&self.pipes.hc_combine_norm, .{ hc, longest, 1 }, .{ hc_norm_threads, 1, 1 }, &.{ four.res, hidden, four.lo, norm, four.out, act16, four.rinv }, &combine, @sizeOf(HcPush), 0);
            cmd.commitAndWait();
            try fwd.checkExecution();
        }
        var counted = [2]u32{ 0, 0 };
        var lengths: u32 = 0;
        var last: u32 = 6;
        for (ceilDiv(mixer_launch_min, mixer_class)..ceilDiv(longest, mixer_class) + 1) |class| {
            const most: u32 = @min(@as(u32, @intCast(class)) * mixer_class, longest);
            const fewest: u32 = @max((@as(u32, @intCast(class)) - 1) * mixer_class + 1, mixer_launch_min);
            const shift: u32 = for ([_]u32{ last, 6, 7, 8 }, 0..) |s, i| {
                if (i != 0 and s == last) continue;
                const same = for ([_]u32{ most, fewest }) |T| {
                    var cmd = try command.beginCommand(ctx);
                    downSums(ctx, down16, act16, sums, stride, hn, T);
                    const push = HcMixerPush{ .n = n, .T = T, .rank = rank, .stride = stride, .eps = self.eps, .lag = mixerLag(T), .k_shift = s };
                    cmd.dispatch(&self.pipes.hc_mixer, mixerGrid(T), .{ 1024, 1, 1 }, &.{ one.res, hidden, one.lo, norm, down16, up16, one.rinv, part, &self.mixer_sync, one.out, one.out, act16, act16 }, &push, @sizeOf(HcMixerPush), 0);
                    cmd.dispatch(&self.pipes.hc_mixer_sums_differ, .{ ceilDiv(T, mixer_group), mixer_parts, 1 }, .{ stride, 1, 1 }, &.{ sums, part, count }, &HcMixerSumsPush{ .T = T }, @sizeOf(HcMixerSumsPush), 0);
                    cmd.commitAndWait();
                    if (!try sameWords(fwd, count, &counted, T * mixer_parts * stride)) break false;
                } else true;
                if (same) break s;
            } else 0;
            self.mixer_shift[class] = @intCast(shift);
            if (shift == 0) continue;
            last = shift;
            lengths += most - fewest + 1;
        }

        // Then whole mixers, with a block output to combine: the streams, the
        // inject values, 1/rms and the output. Both start from the same inject
        // values again (each launch above left its own mixer's in `one`), and
        // the next length goes on from what this one leaves, equal by then.
        buffer.upload(ctx, hidden, block_out);
        for (forms) |f| buffer.upload(ctx, f.lo, inject);
        for ([_]u32{ longest, 1000, 257 }) |T| {
            if (T > longest or self.mixerShift(T) == 0) continue;
            var cmd = try command.beginCommand(ctx);
            cmd.dispatch(&self.pipes.hc_combine_norm, .{ hc, T, 1 }, .{ hc_norm_threads, 1, 1 }, &.{ four.res, hidden, four.lo, norm, four.out, act16, four.rinv }, &combine, @sizeOf(HcPush), 0);
            downSums(ctx, down16, act16, sums, stride, hn, T);
            const lp = HcLoF16Push{ .hc = hc, .rank = rank, .stride = stride, .parts = mixer_parts, .n_tot = T * stride };
            cmd.dispatch(&self.pipes.hc_lo_f16, .{ ceilDiv(stride, 256), T, 1 }, .{ 256, 1, 1 }, &.{ sums, four.lo, four.out, act16 }, &lp, @sizeOf(HcLoF16Push), 0);
            const up = HcUpMixWmmaPush{ .n = n, .T = T, .rank = rank, .acc_zero = 0 };
            cmd.dispatch(&self.pipes.hc_up_mix_wmma, .{ n / 128, ceilDiv(T, 32), 1 }, .{ 256, 1, 1 }, &.{ up16, act16, four.res, four.rinv, norm, four.out, four.out, act16 }, &up, @sizeOf(HcUpMixWmmaPush), 0);
            const push = HcMixerPush{ .n = n, .T = T, .rank = rank, .stride = stride, .eps = self.eps, .lag = mixerLag(T), .k_shift = self.mixerShift(T) };
            cmd.dispatch(&self.pipes.hc_mixer, mixerGrid(T), .{ 1024, 1, 1 }, &.{ one.res, hidden, one.lo, norm, down16, up16, one.rinv, part, &self.mixer_sync, one.out, one.out, act16, act16 }, &push, @sizeOf(HcMixerPush), 0);
            const parts = [_]struct { *const CudaBuffer, *const CudaBuffer, RowsDifferPush }{
                .{ four.res, one.res, .{ .rows = T, .cols = hn, .stride = hn } },
                .{ four.lo, one.lo, .{ .rows = T, .cols = hc, .stride = stride, .first = rank } },
                .{ four.rinv, one.rinv, .{ .rows = T, .cols = hc, .stride = hc } },
                .{ four.out, one.out, .{ .rows = T, .cols = n, .stride = n } },
            };
            var words: u32 = 0;
            for (parts) |c| {
                cmd.dispatch(&self.pipes.rows_differ, .{ ceilDiv(c[2].rows * c[2].cols, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ c[0], c[1], count }, &c[2], @sizeOf(RowsDifferPush), 0);
                words += c[2].rows * c[2].cols;
            }
            cmd.commitAndWait();
            if (!try sameWords(fwd, count, &counted, words)) return error.WordsDiffer;
        }
        log.info("prompt mixers: one launch each, the same words as the four it replaces, for {d} of the {d} lengths from {d} to {d} tokens (the check held {d} MiB and took {d} ms)", .{ lengths, longest - mixer_launch_min + 1, mixer_launch_min, longest, bufs.bytes >> 20, host_io.milliTimestamp() - t0 });
    }

    /// Record a combine that combineDispatch left pending on `sc`, as it
    /// would have recorded it (qwen4_hc_combine_norm).
    pub fn flushCombine(self: *const State, cmd: *command.CudaCommand, sc: *Scratch) void {
        const p = sc.pending orelse return;
        sc.pending = null;
        const tensors = self.mixerTensors(p.next.L, p.next.mixer);
        cmd.dispatch(&self.pipes.hc_combine_norm, .{ self.layout.hc, p.T, 1 }, .{ hc_norm_threads, 1, 1 }, &.{ &sc.res, p.hidden, &sc.lo, &tensors.norm.gpu_buffer, &sc.xn, p.half orelse &sc.xn, &sc.rinv }, &p.push, @sizeOf(HcPush), 0);
    }

    /// Add the block output of `T` tokens, accumulated in `hidden`, into every
    /// residual stream, weighted by the inject values of the mixer that fed the
    /// block. When the next mixer is known and nothing else writes the streams
    /// before it (the PLE layer adds its embedding first), its grouped norm
    /// runs in the same pass and the mixer skips its own.
    pub fn combineDispatch(self: *const State, fwd: anytype, cmd: *command.CudaCommand, sc: *Scratch, T: u32, hidden: *const CudaBuffer) void {
        // The decoder's last layer and the MTP block feed head mixers.
        const next: ?MixerRef = if (!self.fused_combine) null else if (sc.last) |l| switch (l.mixer) {
            .attn => MixerRef{ .L = l.L, .mixer = .ffn },
            .ffn => if (self.mixesAfterFfn(sc.layer_major, l.L)) MixerRef{ .L = l.L + 1, .mixer = .attn } else null,
            .head, .nextn_head => null,
        } else null;
        sc.last = null;
        self.flushCombine(cmd, sc);
        var push = self.hcPush(self.layout.hc_rank + self.layout.hc);
        if (next) |nx| {
            const tensors = self.mixerTensors(nx.L, nx.mixer);
            const half = fwd.halfActivations(T);
            push.f16_out = self.normOut(half != null, self.upMixWmma(fwd, T, tensors, push.stride));
            // One token whose next mixer runs its down projection and up mix
            // in one launch: that launch runs this combine and norm too
            // (ZINC_HC_NORM_DOWN_UP). Only on the one-token scratch, whose
            // next recording is that mixer's (the decode layer loop; PLE
            // layers have no fused combine); mixDispatch and initDispatch
            // record a combine left for another mixer.
            if (T == 1 and @intFromPtr(sc) == @intFromPtr(&self.one) and fwd.use_hc_norm_down_up and push.f16_out == 0 and self.downUpFusible(fwd, tensors)) {
                sc.pending = .{ .next = nx, .hidden = hidden, .push = push };
                sc.xn_for = nx;
                sc.xn16 = false;
                sc.xn32 = true;
                return;
            }
            // The same for the rows of a speculative verify (the batch
            // scratch while fwd.hc_tok_fuse: its next recording is that
            // mixer's), whose norm may also write its F16 copy.
            if (T >= 2 and fwd.hc_tok_fuse and self.batch != null and @intFromPtr(sc) == @intFromPtr(&self.batch.?) and push.f16_out & 2 == 0 and self.normDownUpTokFusible(fwd, tensors, T, push.stride)) {
                sc.pending = .{ .next = nx, .hidden = hidden, .push = push, .T = T, .half = half };
                sc.xn_for = nx;
                sc.xn16 = half != null;
                sc.xn32 = true;
                return;
            }
            // The two values each thread adds up stay in its registers for the
            // norm (ZINC_HC_NORM_KEEP=0 reads them back): the same bits.
            if (is_rocm and T > 1 and envOn("ZINC_HC_NORM_KEEP")) push.f16_out |= 4;
            // A prompt chunk's go into the next mixer's launch (mixerLaunch).
            if (push.f16_out & 3 == 3 and self.mixerLaunchOn(fwd, sc, T, tensors, push.stride)) {
                sc.pending = .{ .next = nx, .hidden = hidden, .push = push, .T = T, .half = half };
                sc.xn_for = nx;
                sc.xn16 = true;
                sc.xn32 = false;
                return;
            }
            cmd.dispatch(&self.pipes.hc_combine_norm, .{ self.layout.hc, T, 1 }, .{ hc_norm_threads, 1, 1 }, &.{ &sc.res, hidden, &sc.lo, &tensors.norm.gpu_buffer, &sc.xn, half orelse &sc.xn, &sc.rinv }, &push, @sizeOf(HcPush), 0);
            sc.xn_for = nx;
            sc.xn16 = half != null;
            sc.xn32 = push.f16_out & 2 == 0;
            return;
        }
        cmd.dispatch(&self.pipes.hc_combine, .{ ceilDiv(self.n, 256), T, 1 }, .{ 256, 1, 1 }, &.{ &sc.res, hidden, &sc.lo }, &push, @sizeOf(HcPush), 0);
    }

    /// Whether a mixer of `T` tokens runs qwen4_hc_up_mix_wmma. It does when
    /// both of its projections read F16 copies of their inputs and weights
    /// (shape checks; see ForwardCuda.f16Weight); then nothing reads the F32
    /// `xn`.
    /// `stride` is the down projection's width (rank, plus hc inject values
    /// for a layer mixer).
    fn upMixWmma(self: *const State, fwd: anytype, T: u32, tensors: MixerTensors, stride: u32) bool {
        const rank = self.layout.hc_rank;
        if (T <= up_mix_max_t or self.layout.hc != 4 or self.n % 128 != 0 or rank % 64 != 0 or !hcUpMixWmmaOn()) return false;
        if (fwd.halfActivations(T) == null) return false;
        const hn = self.layout.hc * self.n;
        return fwd.projReadsAct16Only(tensors.down, stride, hn, T) and fwd.f16WeightFits(tensors.up, hn, rank);
    }

    /// The grouped norms' `f16_out` bits (see Qwen4HcPush in kernels.cu).
    fn normOut(self: *const State, half: bool, wmma: bool) u32 {
        _ = self;
        return @as(u32, @intFromBool(half)) | (@as(u32, @intFromBool(half and wmma)) << 1);
    }

    /// Prefill scratch for split-K partials of `floats` values: the batch
    /// `gate` buffer, which is free between a mixer and the next one (the
    /// router GEMM runs in that gap). Null when it is too small.
    pub fn splitScratch(self: *const State, floats: usize) ?*const CudaBuffer {
        const sc = if (self.batch) |*sc| sc else return null;
        return if (floats * f4 <= sc.gate.size) &sc.gate else null;
    }

    pub fn mixerTensors(self: *const State, L: u32, mixer: Mixer) MixerTensors {
        return switch (mixer) {
            .attn => self.mixers[2 * L],
            .ffn => self.mixers[2 * L + 1],
            .head => self.head,
            .nextn_head => self.nextn_head.?,
        };
    }

    /// Forget which mixer's norm `sc` holds, for a caller that writes the
    /// residual streams itself (the MTP block's input projection).
    pub fn resetScratch(sc: *Scratch) void {
        sc.pending = null;
        sc.last = null;
        sc.xn_for = null;
        sc.xn16 = false;
        sc.xn32 = true;
    }

    /// Scratch for `cap` tokens that the caller owns; release it with `destroyScratch`.
    pub fn createScratch(self: *const State, ctx: ?*shim.CudaCtx, cap: u32) !Scratch {
        return Scratch.create(DeviceMaker{ .ctx = ctx }, true, self.layout, self.n, cap, false);
    }

    pub fn destroyScratch(sc: *Scratch) void {
        sc.destroy();
    }

    /// Copy each of `T` rows of `x` (`n` values) into all `hc` streams of `out`.
    pub fn replicateDispatch(self: *const State, cmd: *command.CudaCommand, x: *const CudaBuffer, out: *const CudaBuffer, T: u32) void {
        const push = self.hcPush(0);
        cmd.dispatch(&self.pipes.hc_init, .{ ceilDiv(self.n, 256), T, 1 }, .{ 256, 1, 1 }, &.{ x, out }, &push, @sizeOf(HcPush), 0);
    }

    /// Record the MTP block's eh_proj input for `T` tokens: their embeddings
    /// `emb` (T rows of n) and residual rows `h` (`h0` row `h0_row` for the
    /// first token, then rows from `h_row` of `h`) into `out` (T * hc rows of 2n).
    pub fn mtpInputDispatch(self: *const State, cmd: *command.CudaCommand, emb: *const CudaBuffer, h0: *const CudaBuffer, h0_row: u32, h: *const CudaBuffer, h_row: u32, enorm: *const CudaBuffer, hnorm: *const CudaBuffer, out: *const CudaBuffer, T: u32) void {
        const push = MtpInPush{ .n = self.n, .hc = self.layout.hc, .h0_row = h0_row, .h_row = h_row, .eps = self.eps };
        // A draft's or catch-up's few tokens split their output over parts
        // (each recomputes the two sums); a prime's many tokens fill the GPU.
        const parts: u32 = if (T <= 8 and mtpInputPartsOn()) 8 else 1;
        cmd.dispatch(&self.pipes.mtp_input, .{ T, parts, 1 }, .{ 256, 1, 1 }, &.{ emb, h0, h, enorm, hnorm, out }, &push, @sizeOf(MtpInPush), 0);
    }

    /// mtpInputDispatch for the tokens of a pass over several request slots:
    /// entry i of `t` is row t.row[i] of `emb` and `out`, and the residual row
    /// before that token is row t.pos[i] of the `cap` rows of slot t.slot[i]
    /// in `rows`.
    pub fn mtpInputRowsDispatch(self: *const State, cmd: *command.CudaCommand, emb: *const CudaBuffer, rows: *const CudaBuffer, cap: u32, enorm: *const CudaBuffer, hnorm: *const CudaBuffer, out: *const CudaBuffer, t: *const SlotRows) void {
        const push = MtpInRowsPush{ .n = self.n, .hc = self.layout.hc, .cap = cap, .eps = self.eps, .t = t.* };
        cmd.dispatch(&self.pipes.mtp_input_rows, .{ t.n, 8, 1 }, .{ 256, 1, 1 }, &.{ emb, rows, enorm, hnorm, out }, &push, @sizeOf(MtpInRowsPush), 0);
    }

    /// Values of the PLE convolution history, or zero without PLE.
    pub fn pleStateLen(self: *const State) u32 {
        return if (self.ple) |p| p.conv_state_len else 0;
    }

    /// Copy the PLE convolution history to `dst` before a speculative batch.
    pub fn pleSnapshot(self: *const State, fwd: anytype, cmd: *command.CudaCommand, dst: *const CudaBuffer) void {
        const p = if (self.ple) |*p| p else return;
        fwd.copyDispatch(cmd, &p.conv_state, dst, p.conv_state_len);
    }

    /// Put back the PLE convolution history saved by pleSnapshot.
    pub fn pleRestore(self: *const State, fwd: anytype, cmd: *command.CudaCommand, src: *const CudaBuffer) void {
        const p = if (self.ple) |*p| p else return;
        fwd.copyDispatch(cmd, src, &p.conv_state, p.conv_state_len);
    }

    /// Set the PLE convolution history to what it was after the first
    /// `kept` tokens of the batch whose inputs are still in `sc`, given the
    /// history `snapshot` from before it.
    pub fn pleRewind(self: *const State, cmd: *command.CudaCommand, sc: *const Scratch, snapshot: *const CudaBuffer, kept: u32) void {
        const p = if (self.ple) |*p| p else return;
        self.pleRewindRows(cmd, &sc.ple_normed, snapshot, &p.conv_state, kept);
    }

    /// pleRewind for one slot of a pass of several: `normed` starts at the
    /// slot's first row there, and `state` is its history.
    pub fn pleRewindRows(self: *const State, cmd: *command.CudaCommand, normed: *const CudaBuffer, snapshot: *const CudaBuffer, state: *const CudaBuffer, kept: u32) void {
        const push = PlePush{ .n = self.n, .hc = self.layout.hc, .T = kept, .kern = self.layout.ple_conv, .dil = self.layout.ngram, .eps = self.eps };
        cmd.dispatch(&self.pipes.ple_rewind, .{ ceilDiv(self.layout.hc * self.n, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ snapshot, normed, state }, &push, @sizeOf(PlePush), 0);
    }

    /// True when layer `L` adds the PLE embedding before its token mixer.
    pub fn isPleLayer(self: *const State, L: u32) bool {
        const p = self.ple orelse return false;
        return p.layer == L;
    }

    /// Add the PLE embedding of `T` staged tokens to their residual streams.
    /// The convolution walks the tokens in order and carries its history.
    pub fn pleDispatch(self: *const State, fwd: anytype, cmd: *command.CudaCommand, sc: *const Scratch, T: u32) void {
        self.pleMixDispatch(fwd, cmd, sc, T);
        self.pleConvDispatch(cmd, &sc.ple_normed, &sc.ple_value, &sc.ple_gate, &sc.res, T);
    }

    /// PLE's projections, gate and norm for `T` rows. Each row is independent
    /// of the others, so rows from different sequences can share a launch.
    pub fn pleMixDispatch(self: *const State, fwd: anytype, cmd: *command.CudaCommand, sc: *const Scratch, T: u32) void {
        const p = if (self.ple) |*p| p else return;
        const hn = self.layout.hc * self.n;
        fwd.projDispatch(cmd, p.key_w, &sc.ple_emb, &sc.ple_key, hn, self.n, T);
        fwd.projDispatch(cmd, p.value_w, &sc.ple_emb, &sc.ple_value, self.n, self.n, T);
        const push = self.plePush(T);
        cmd.dispatch(&self.pipes.ple_gate, .{ self.layout.hc, T, 1 }, .{ 256, 1, 1 }, &.{ &sc.ple_key, &sc.res, &p.norm_key.gpu_buffer, &p.norm_query.gpu_buffer, &sc.ple_gate }, &push, @sizeOf(PlePush), 0);
        cmd.dispatch(&self.pipes.ple_norm, .{ self.layout.hc, T, 1 }, .{ 256, 1, 1 }, &.{ &sc.ple_value, &sc.ple_gate, &p.norm_conv.gpu_buffer, &sc.ple_normed }, &push, @sizeOf(PlePush), 0);
    }

    /// PLE's causal convolution over `T` consecutive tokens of one sequence,
    /// carrying its history in `conv_state`, added into the residual streams.
    pub fn pleConvDispatch(self: *const State, cmd: *command.CudaCommand, normed: *const CudaBuffer, value: *const CudaBuffer, gate: *const CudaBuffer, res: *const CudaBuffer, T: u32) void {
        const p = if (self.ple) |*p| p else return;
        const hn = self.layout.hc * self.n;
        const push = self.plePush(T);
        // A prompt chunk's tokens go over blocks of 16 (on ROCm, where it is
        // measured), and the history is copied after them: the same bits as
        // the kernel below, which walks the chunk on hn / 256 blocks.
        // ZINC_PLE_CONV_PAR=0 keeps that one.
        if (is_rocm and T >= 64 and self.layout.ple_conv == 4 and 3 * self.layout.ngram <= T and envOn("ZINC_PLE_CONV_PAR")) {
            cmd.dispatch(&self.pipes.ple_conv_par, .{ ceilDiv(hn, 256), ceilDiv(T, 16), 1 }, .{ 256, 1, 1 }, &.{ normed, value, gate, &p.conv_w.gpu_buffer, &p.conv_state, res }, &push, @sizeOf(PlePush), 0);
            cmd.dispatch(&self.pipes.ple_rewind, .{ ceilDiv(hn, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ &p.conv_state, normed, &p.conv_state }, &push, @sizeOf(PlePush), 0);
            return;
        }
        cmd.dispatch(&self.pipes.ple_conv, .{ ceilDiv(hn, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ normed, value, gate, &p.conv_w.gpu_buffer, &p.conv_state, res }, &push, @sizeOf(PlePush), 0);
    }

    /// pleConvDispatch for the rows of one Qwen4 multi-slot decode pass, in
    /// one launch: entry i of `t` is a slot whose t.pos[i] consecutive tokens
    /// are the rows from t.row[i] on. It reads and writes them in the scratch
    /// and steps its slot's history in `state` (all slots' histories,
    /// `state_stride` floats apart). The slots must differ.
    pub fn pleConvRowsDispatch(self: *const State, cmd: *command.CudaCommand, sc: *const Scratch, t: *const SlotRows, state: *const CudaBuffer, state_stride: u32) void {
        const p = if (self.ple) |*p| p else return;
        const hn = self.layout.hc * self.n;
        const push = PleRowsPush{ .pc = self.plePush(1), .state_stride = state_stride, .t = t.* };
        cmd.dispatch(&self.pipes.ple_conv_rows, .{ ceilDiv(hn, 256), t.n, 1 }, .{ 256, 1, 1 }, &.{ &sc.ple_normed, &sc.ple_value, &sc.ple_gate, &p.conv_w.gpu_buffer, state, &sc.res }, &push, @sizeOf(PleRowsPush), 0);
    }

    /// Copy rows of the residual streams, and their tokens' ids, to their
    /// slots' backlogs. Nothing recorded after the streams' last writer may
    /// still run when the launch before this one starts: it waits for none.
    pub fn keepRowsDispatch(self: *const State, cmd: *command.CudaCommand, sc: *const Scratch, rows: *const CudaBuffer, ids: *const CudaBuffer, push: *const KeepRowsPush) void {
        const bufs = [_]*const CudaBuffer{ &sc.res, rows, ids };
        const grid = [3]u32{ ceilDiv(push.width, 1024), push.t.n, 1 };
        if (comptime is_rocm)
            cmd.dispatchUnordered(&self.pipes.keep_rows, grid, .{ 256, 1, 1 }, &bufs, push, @sizeOf(KeepRowsPush), 0)
        else
            cmd.dispatch(&self.pipes.keep_rows, grid, .{ 256, 1, 1 }, &bufs, push, @sizeOf(KeepRowsPush), 0);
    }

    fn plePush(self: *const State, T: u32) PlePush {
        const p = &self.ple.?;
        return .{ .n = self.n, .hc = self.layout.hc, .T = T, .kern = self.layout.ple_conv, .dil = self.layout.ngram, .eps = self.eps, .w_f16 = @intFromBool(p.conv_w.info.type_ == .f16) };
    }

    /// Widen a BF16 weight of `elems` values into `wide` for an SGEMM.
    pub fn widenDispatch(self: *const State, cmd: *command.CudaCommand, w: *const CudaBuffer, elems: u32) void {
        const push = CountPush{ .n = elems };
        cmd.dispatch(&self.pipes.bf16_to_f32, .{ ceilDiv(elems, 256), 1, 1 }, .{ 256, 1, 1 }, &.{ w, &self.wide }, &push, @sizeOf(CountPush), 0);
    }

    fn hcPush(self: *const State, stride: u32) HcPush {
        return .{ .n = self.n, .hc = self.layout.hc, .rank = self.layout.hc_rank, .stride = stride, .eps = self.eps };
    }
};

const DeviceMaker = struct {
    ctx: ?*shim.CudaCtx,
    fn createBuffer(self: DeviceMaker, size: usize) !CudaBuffer {
        return buffer.createBuffer(self.ctx, size);
    }
};

const MtpInPush = extern struct { n: u32, hc: u32, h0_row: u32, h_row: u32, eps: f32 };
const MtpInRowsPush = extern struct { n: u32, hc: u32, cap: u32, eps: f32, t: SlotRows };

const MixerTensors = struct { norm: *const LoadedTensor, down: *const LoadedTensor, up: *const LoadedTensor };

fn layerTensor(model: *const loader.Model, L: u32, suffix: []const u8) !*const LoadedTensor {
    return model.getLayer(L, suffix) orelse {
        log.err("Qwen4: blk.{d}.{s} is missing", .{ L, suffix });
        return error.MissingTensor;
    };
}

/// Look up and validate one mixer's tensors. Only the merged down+inject
/// projection that the GGUF converter writes is supported.
fn resolveMixer(model: *const loader.Model, layout: qwen4.Layout, n: u32, prefix: []const u8, inject: bool) !MixerTensors {
    var buf: [64]u8 = undefined;
    const down_suffix = if (inject) "_down_inject.weight" else "_down.weight";
    const down = model.get(try std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, down_suffix })) orelse {
        log.err("Qwen4: {s}{s} is missing (separate down/inject projections are not supported)", .{ prefix, down_suffix });
        return error.MissingTensor;
    };
    const up = model.get(try std.fmt.bufPrint(&buf, "{s}_up.weight", .{prefix})) orelse return error.MissingTensor;
    const norm = model.get(try std.fmt.bufPrint(&buf, "{s}_norm.weight", .{prefix})) orelse return error.MissingTensor;
    const hn = layout.hc * n;
    const rows: u32 = layout.hc_rank + if (inject) layout.hc else 0;
    if (down.info.dims[0] != hn or down.info.dims[1] != rows or up.info.dims[0] != layout.hc_rank or up.info.dims[1] != hn or
        norm.info.type_ != .f32 or norm.info.numElements() != hn)
        return error.InvalidQwen4Metadata;
    inline for (.{ down, up }) |t| switch (t.info.type_) {
        .q8_0, .bf16, .f32, .q4_k, .q5_k, .q6_k => {},
        else => {
            log.err("Qwen4: {s} has unsupported type {s}", .{ t.info.name, @tagName(t.info.type_) });
            return error.UnsupportedModel;
        },
    };
    return .{ .norm = norm, .down = down, .up = up };
}

/// Ask the kernel to start reading the PLE table into the page cache; each
/// token touches 16 random rows of it.
fn adviseWillNeed(model: *const loader.Model, table: *const LoadedTensor) void {
    const data = model.mmap_data orelse return;
    const page = std.heap.page_size_min;
    const start: usize = @intCast(model.gguf_file.tensor_data_offset + table.info.offset);
    const aligned = std.mem.alignBackward(usize, start, page);
    const len: usize = @intCast(table.info.sizeBytes());
    const ptr: [*]align(page) u8 = @ptrCast(@alignCast(@constCast(data.ptr + aligned)));
    std.posix.madvise(ptr, start + len - aligned, std.posix.MADV.WILLNEED) catch |err| {
        log.debug("madvise(WILLNEED) on the PLE table failed: {s}", .{@errorName(err)});
    };
}

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

/// Device buffers that live as long as a start-up check.
const CheckBuffers = struct {
    ctx: ?*shim.CudaCtx,
    list: [16]CudaBuffer = @splat(no_buffer),
    len: usize = 0,
    bytes: usize = 0,

    fn make(self: *CheckBuffers, size: usize) !*CudaBuffer {
        self.list[self.len] = try buffer.createBuffer(self.ctx, size);
        self.len += 1;
        self.bytes += size;
        return &self.list[self.len - 1];
    }

    fn deinit(self: *CheckBuffers) void {
        for (self.list[0..self.len]) |*b| buffer.freeBuffer(b);
    }
};

/// Whether the comparisons since `counted` was last read found no difference
/// in `words` words. `count` holds the running totals of differing and of
/// compared words.
fn sameWords(fwd: anytype, count: *const CudaBuffer, counted: *[2]u32, words: u32) !bool {
    try fwd.checkExecution();
    var now: [2]u32 = undefined;
    buffer.download(fwd.ctx, count, std.mem.asBytes(&now));
    defer counted.* = now;
    if (now[1] -% counted[1] != words) return error.ComparisonIncomplete;
    return now[0] == counted[0];
}

/// A mixer's down projection of `T` tokens as hgemmAct16 runs it: four
/// K-slices of `k` / 4 columns, their partial sums one after another.
fn downSums(ctx: ?*shim.CudaCtx, w16: *const CudaBuffer, act16: *const CudaBuffer, sums: *const CudaBuffer, m: u32, k: u32, T: u32) void {
    const slice = k / mixer_parts;
    shim.cuda_cublas_hgemm_strided_batched(ctx, 1, 0, m, T, slice, w16.handle, 0, k, slice, act16.handle, 0, k, slice, sums.handle, 0, m, @as(i64, m) * T, mixer_parts, 0.0);
}

/// Blocks of qwen4_hc_mixer: six a step, a group's roles `lag` steps apart.
fn mixerGrid(T: u32) [3]u32 {
    return .{ 6 * (ceilDiv(T, mixer_group) + mixerLag(T)), 1, 1 };
}

/// Bytes of qwen4_hc_mixer's partial sums for `T` tokens, in whole groups.
fn mixerPartBytes(T: u32) usize {
    return @as(usize, ceilDiv(T, mixer_group)) * mixer_group * mixer_parts * mixer_part_row * f4;
}

/// Steps of six blocks from a token group's combines to its up mix in
/// qwen4_hc_mixer. The R9700 runs 64 blocks at a time: ten steps on, the
/// combines are done and most of their rows still cached. A shorter chunk's
/// rows all fit the last-level cache, so its up mixes can come later and
/// never wait.
fn mixerLag(T: u32) u32 {
    return if (T > 1536) 10 else 24;
}

/// Threads of the grouped-norm kernels (one block per stream and token). Both
/// use the same count so the fused and separate paths reduce in the same order;
/// 1024 shortens the decode passes, where only hc blocks run.
const hc_norm_threads: u32 = 1024;

/// The rotation of a launch's queries and keys: `dim` values of each head turn
/// by the frequencies `inv_freq`, at the positions that `turn` says.
pub const Rope = struct { inv_freq: *const CudaBuffer, dim: u32, turn: Turn = .{} };

/// Head layout of a sparseAttention call.
pub const AttnShape = struct { head_dim: u32, n_head: u32, n_kv_head: u32, scale_bits: u32, sink_offset: u32 };

/// What State.sparseAttentionFused reads and writes, for T tokens.
pub const FusedAttnBufs = struct {
    /// The Q projection's output: [T, n_head, 2 * head_dim], a head's gates after its queries.
    q_gate: *const CudaBuffer,
    /// The K and V projections' outputs, [T, n_kv_head * head_dim].
    k: *const CudaBuffer,
    v: *const CudaBuffer,
    q_norm: *const CudaBuffer,
    k_norm: *const CudaBuffer,
    rope: Rope,
    /// Scratch for the rotation's cosines and sines: 64 floats a token.
    turn: *const CudaBuffer,
    cache_k: *const CudaBuffer,
    cache_v: *const CudaBuffer,
    sinks: *const CudaBuffer,
    /// The gated outputs in F16, [T, n_head * head_dim].
    out: *const CudaBuffer,
};

/// Whether qwen4_qsa_attention can serve this QSA layout: ROCm (gfx12 WMMA)
/// and blocks of four keys. Its tile-list entries carry 32-bit block indices,
/// so any context does: through 0.5.0 they had 16, and a context past 262,144
/// tokens fell back to dense attention for every prefill chunk.
fn sparseAttentionFits(qsa: *const Qsa) bool {
    return is_rocm and qsa.kpool == 4 and envOn("ZINC_QSA_SPARSE_ATTN");
}

/// ZINC_QWEN4_UP_MIX_WMMA=0 runs a prefill mixer's up projection as a hipBLAS
/// GEMM followed by qwen4_hc_mix instead of qwen4_hc_up_mix_wmma (ROCm only:
/// halfActivations is null elsewhere).
fn hcUpMixWmmaOn() bool {
    return envOn("ZINC_QWEN4_UP_MIX_WMMA");
}

/// The 2..8-token matvecs and up_mix take their _tr kernels: each block's
/// sums reduced together by zinc_warp_sums, bit-identical. ZINC_BTOK_TR=0,
/// read when the kernels are created, keeps one reduction per sum.
pub fn btokTrOn() bool {
    return envOn("ZINC_BTOK_TR");
}

/// ZINC_MTP_INPUT_PARTS=0 runs a draft's or catch-up's MTP input as one block
/// per token (the same bits).
fn mtpInputPartsOn() bool {
    return envOn("ZINC_MTP_INPUT_PARTS");
}

/// The resident mixer launches' shape, which qwen4_hc_norm_down_up_*_res in
/// kernels.cu are built for: BF16 down rows a block and up mix columns a
/// warp.
const hc_res_rows: u32 = 4;
const hc_res_cols: u32 = 4;

/// Default-on switch: only "0" turns it off.
fn envOn(name: []const u8) bool {
    const value = host_io.getenv(name) orelse return true;
    return !std.mem.eql(u8, value, "0");
}
