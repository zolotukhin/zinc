//! ROCm text inference for the fixed-loop Inkling 2 Mini architecture.
//! @section Inference Runtime
//!
//! Prefill and decode share a layer schedule and pair each visit's attention
//! cache with the causal convolution history. The looped visits share weights.
const std = @import("std");
const host_io = @import("host_io");
const gguf = @import("../model/gguf.zig");
const inkling = @import("../model/inkling.zig");
const native_memory_estimate = @import("../gpu/native_memory_estimate.zig");
const loader = @import("../model/loader_cuda.zig");
const pipeline = @import("../cuda/pipeline.zig");
const buffer = @import("../cuda/buffer.zig");
const cuda_device = @import("../cuda/device.zig");
const command = @import("../cuda/command.zig");
const shim = @import("../cuda/c.zig").shim;
const dspark = @import("inkling_dspark.zig");
const depth_policy = @import("inkling_draft_depth.zig");
const prompt_memory = @import("prompt_memory.zig");
const prompt_store = @import("prompt_store.zig");
const PromptCheck = @import("forward_cuda.zig").PromptCheck;
const DraftDepth = depth_policy.Depth;

const log = std.log.scoped(.forward_inkling);
const Buffer = buffer.CudaBuffer;
const Weight = *const loader.LoadedTensor;
const Layout = inkling.Layout;
const empty_buffer = Buffer{ .handle = null, .size = 0 };
const threads = 64;
/// inkling_q4_0_panel's block: 16 waves with 16 weight rows each.
const panel_threads = 512;
const panel_rows = 256;
/// Linux gives the card to a queue for a millisecond at a time. A launch that
/// takes longer to hand out its blocks loses the card when it ends, for about
/// 0.26 ms (R9700, Linux 7.2). Long ones therefore go out in parts, which may
/// overlap: at most this many weights times tiles of 64 tokens, or this many
/// tiles of keys for 64 rows. Either takes the R9700 half a millisecond.
const part_weights: u64 = 512 * 1024 * 1024;
const part_far_tiles = 64;
/// The rows of an inkling_conv_prefill block.
const conv_rows = 64;
/// The block that sorts a prompt chunk's routes by expert.
const order_threads = 256;
const mini_width = 2304;
const q8_block_bytes = 36;
const prefill_panel = inkling.prefill_panel;
/// The most prompt rows one chunk may hold (ZINC_INKLING_PREFILL_BATCH).
const max_prefill_batch = 16 * prefill_panel;
/// Prompt rows per chunk unless ZINC_INKLING_PREFILL_BATCH says otherwise:
/// the widest. Each chunk streams every routed expert's weights once, so
/// wider chunks read them fewer times per prompt token.
const default_prefill_batch = max_prefill_batch;
/// The fewest rows of a chunk that give its dense Q4_0 projections and its
/// experts 64-column tiles. Narrower grids leave the card idle.
const default_wide_dense_rows = 256;
const default_wide_expert_rows = 128;
/// Device memory a chunk wider than 64 rows leaves free beside its scratch:
/// what the engine allocates after it (within
/// native_memory_estimate.inkling_runtime_bytes, which plans 64-row scratch)
/// and the context fit's 1 GiB headroom.
const wide_prefill_reserve: u64 = 1536 * 1024 * 1024;
/// The same where that much is not there for any wider chunk, as on a 16 GB
/// card, and no drafter follows: the engine then allocates 32 MiB more, beside
/// the headroom of native_memory_estimate.fitLoadedInklingContext.
const small_prefill_reserve: u64 = 40 * 1024 * 1024 + native_memory_estimate.qwen4_fit_headroom_bytes;
const attn_tile = inkling.attention_tile;
const logit_partials = 128;
const verify_rows = 8;
const graph_buckets = 1 + @as(usize, std.math.log2_int_ceil(u32, inkling.max_context / attn_tile));

const Kernel = enum {
    inkling_embed,
    inkling_norm,
    inkling_mix,
    inkling_mix_norm,
    inkling_pair_norm,
    inkling_control,
    inkling_control_rows,
    inkling_attention_pair_norm,
    inkling_attention_control_down,
    inkling_attention_control_rows,
    inkling_attention_control_norm,
    inkling_copy,
    inkling_matvec,
    inkling_matvec4,
    inkling_experts4,
    inkling_f32_decode,
    inkling_quantize,
    inkling_quantize_inputs,
    inkling_repack_q4,
    inkling_q4_0_q8,
    inkling_q4_shared_input,
    inkling_q4_verify_shared_input,
    inkling_q4_0_q8_shared4,
    inkling_q4_0_wmma,
    inkling_q4_0_wmma4,
    inkling_q4_0_panel,
    build_expert_order_padded_scan,
    build_expert_order_padded_4,
    build_expert_order_padded_16_scan,
    inkling_conv,
    inkling_conv_prefill,
    inkling_restore_conv,
    inkling_clip,
    inkling_kv,
    inkling_qkv_decode,
    inkling_attention,
    inkling_attention_lanes,
    inkling_attention_far,
    inkling_attention_near,
    inkling_attention_merge,
    inkling_attention_merge_long,
    inkling_attention_far_chunk,
    inkling_attention_near_chunk,
    inkling_split_offsets,
    inkling_ring_store,
    inkling_route,
    inkling_situ,
    inkling_situ_q8,
    inkling_combine,
    inkling_combine_conv,
    inkling_argmax_partial,
    inkling_argmax,
    dmmv_q6k_fast,
    inkling_verify_q6_2,
    inkling_verify_q6_3,
    inkling_verify_q6_4,
    inkling_verify_q6_5,
    inkling_verify_q6_6,
    inkling_verify_q6_7,
    inkling_verify_q6_8,
    inkling_q6_rows_verify_2,
    inkling_q6_rows_verify_3,
    inkling_q6_rows_verify_4,
    inkling_q6_rows_verify_5,
    inkling_q6_rows_verify_6,
    inkling_q6_rows_verify_7,
    inkling_q6_rows_verify_8,
};
const kernel_fields = @typeInfo(Kernel).@"enum".field_names;
const empty_pipeline = pipeline.CudaPipeline{ .handle = null, .max_threads = 0, .shared_mem = 0 };

const Matrix = extern struct { rows: u32, cols: u32, kind: u32, routes: u32, per_route: u32, blocked: u32 = 0 };
const ProjectionRegion = extern struct { weights: u64, output: u64, rows: u32, end_group: u32, input_block_offset: u32 };
const SharedQ4 = extern struct { regions: [8]ProjectionRegion, cols: u32, count: u32, tokens: u32 };
const MatrixTile = extern struct { rows: u32, cols: u32, count: u32, routes: u32, per_route: u32, blocked: u32, first_tile: u32 = 0 };
const Repack = extern struct { blocks: u32 };
const ExpertOrder = extern struct { count: u32, used: u32, experts: u32, stride: u32, padded: u32 };
const Quantize = extern struct { cols: u32 };
const QuantizeInputs = extern struct { cols: u32, tokens: u32, stride: u32, first_input: u32 };
const Dmmv = extern struct { rows: u32, cols: u32, weights_offset: u32 = 0, input_offset: u32 = 0, output_offset: u32 = 0, accum: u32 = 0 };
const Embed = extern struct { hidden: u32, kind: u32 };
const Norm = extern struct { width: u32, offset: u32, eps: f32, weighted: u32 };
const Mix = extern struct { hidden: u32, capacity: u32, first_token: u32, blocks: u32, block_ids: [inkling.max_depth_blocks]u32 };
const MixNorm = extern struct { mix: Mix, eps: f32 };
const PairNorm = extern struct { hidden: u32 };
const ControlRows = extern struct { width: u32, rank: u32 };
const AttentionControls = extern struct { rank: u32, count: u32, stride: u32, eps: f32 };
const Count = extern struct { n: u32 };
const Conv = extern struct {
    channels: u32,
    taps: u32,
    count: u32,
    history_offset: u32,
    dynamic_head_dim: u32,
    residual: u32,
    trace_offset: u32,
    trace_stride: u32,
    scale: f32,
};
const RestoreConv = extern struct { channels: u32, history_rows: u32, offset: u32, committed: u32 };
const Clip = extern struct { dim: u32, heads: u32, scale_floor: u32, limit: f32, alpha: f32 };
const KvWrite = extern struct { dim: u32, heads: u32, capacity: u32, clip: f32, eps: f32, first_row: u32 };
const DecodeKv = extern struct {
    dim: u32,
    heads: u32,
    kv_heads: u32,
    rel_dim: u32,
    taps: u32,
    scale_floor: u32,
    capacity: u32,
    dynamic: u32,
    q_clip: f32,
    rel_clip: f32,
    alpha: f32,
    eps: f32,
    conv_scale: f32,
};
const Attention = extern struct {
    dim: u32,
    heads: u32,
    kv_heads: u32,
    capacity: u32,
    window: u32,
    rel_dim: u32,
    rel_extent: u32,
    tiles: u32,
    first_row: u32 = 0,
    rows: u32 = 0,
    first_tile: u32 = 0,
    split: u32 = 0,
};
/// The two whole-chunk attention kernels' parameters, and the threads of their
/// blocks.
const FarChunk = extern struct { heads: u32, position: u32, rows: u32, slots: u32 };
const NearChunk = extern struct { heads: u32, position: u32, rows: u32, capacity: u32, sliding: u32, slots: u32 };
const chunk_threads = 384;
const Route = extern struct { experts: u32, active: u32, biased: u32, scale: f32 };
const Situ = extern struct { width: u32, beta: f32, linear_beta: f32 };
const Combine = extern struct { hidden: u32, active: u32 };
const CombineConv = extern struct { combine: Combine, taps: u32, offset: u32, scale: f32 };
const Argmax = extern struct { vocab: u32, partials: u32, cap: f32 };

const Controller = struct {
    down: Weight,
    gain: Weight,
    forget: Weight,
};
const Loop = struct { query: Weight, controls: [4]Controller };
const Projection = struct { weight: Weight, out: *const Buffer };
const MixOutput = union(enum) { raw: *const Buffer, normalized_inputs: [3]Weight };

const Layer = struct {
    q: Weight,
    k: Weight,
    v: Weight,
    gate: Weight,
    output: Weight,
    relative: Weight,
    sink: Weight,
    q_clip: Weight,
    rel_clip: Weight,
    rel_bias: Weight,
    k_conv: Weight,
    v_conv: Weight,
    attn_post: Weight,
    ffn_post: Weight,
    k_conv_proj: ?Weight,
    v_conv_proj: ?Weight,
    input_norms: [3]Weight,
    attn_query: ?Weight,
    ffn_query: Weight,
    ffn_norm: Weight,
    router: Weight,
    router_bias: ?Weight,
    gate_up: Weight,
    down: Weight,
    loop: ?Loop,

    fn read(model: *const loader.Model, d: Layout, layer: u32) !Layer {
        const h = d.hidden;
        const q = d.heads * d.head_dim;
        const kv = d.kv_heads * d.head_dim;
        const local = d.sliding[layer];
        const relative_extent = if (local) d.window else d.relative_extent;
        const norms = if (local) blk: {
            const norm = try layerWeight(model, layer, "attn_norm.weight", &.{h}, .float);
            break :blk [3]Weight{ norm, norm, norm };
        } else [3]Weight{
            try layerWeight(model, layer, "attn_q_inp_norm.weight", &.{h}, .float),
            try layerWeight(model, layer, "attn_k_inp_norm.weight", &.{h}, .float),
            try layerWeight(model, layer, "attn_v_inp_norm.weight", &.{h}, .float),
        };
        var loop: ?Loop = null;
        if (layer >= d.core_start and layer < d.core_end) {
            var controls: [4]Controller = undefined;
            inline for (.{ "q", "k", "v", "ffn" }, 0..) |name, i| {
                controls[i] = .{
                    .down = try layerWeight(model, layer, "loop_" ++ name ++ "_ctrl_down.weight", &.{ 2 * h, d.gate_rank }, .matrix),
                    .gain = try layerWeight(model, layer, "loop_" ++ name ++ "_ctrl_gain.weight", &.{ d.gate_rank, h }, .matrix),
                    .forget = try layerWeight(model, layer, "loop_" ++ name ++ "_ctrl_forget.weight", &.{ d.gate_rank, h }, .matrix),
                };
            }
            loop = .{
                .query = try layerWeight(model, layer, "loop_msg_query.weight", &.{ h, 4 }, .float),
                .controls = controls,
            };
        }
        return .{
            .q = try layerWeight(model, layer, "attn_q.weight", &.{ h, q }, .matrix),
            .k = try layerWeight(model, layer, "attn_k.weight", &.{ h, kv }, .matrix),
            .v = try layerWeight(model, layer, "attn_v.weight", &.{ h, kv }, .matrix),
            .gate = try layerWeight(model, layer, "attn_gate.weight", &.{ h, q }, .matrix),
            .output = try layerWeight(model, layer, "attn_output.weight", &.{ q, h }, .matrix),
            .relative = try layerWeight(model, layer, "attn_rel.weight", &.{ h, d.heads * d.relative_dim }, .matrix),
            .sink = try layerWeight(model, layer, "attn_sink_proj.weight", &.{ h, d.heads }, .matrix),
            .q_clip = try layerWeight(model, layer, "attn_q_clip.weight", &.{ d.head_dim, d.heads }, .float),
            .rel_clip = try layerWeight(model, layer, "attn_rel_clip.weight", &.{ d.relative_dim, d.heads }, .float),
            .rel_bias = try layerWeight(model, layer, "attn_rel_bias.weight", &.{ d.relative_dim, relative_extent }, .float),
            .k_conv = try layerWeight(model, layer, "attn_k_conv.weight", &.{ d.taps, kv }, .float),
            .v_conv = try layerWeight(model, layer, "attn_v_conv.weight", &.{ d.taps, kv }, .float),
            .attn_post = try layerWeight(model, layer, "attn_post_conv.weight", &.{ d.taps, h }, .float),
            .ffn_post = try layerWeight(model, layer, "ffn_post_conv.weight", &.{ d.taps, h }, .float),
            .k_conv_proj = if (local) null else try layerWeight(model, layer, "attn_k_conv_proj.weight", &.{ h, d.taps * d.kv_heads }, .matrix),
            .v_conv_proj = if (local) null else try layerWeight(model, layer, "attn_v_conv_proj.weight", &.{ h, d.taps * d.kv_heads }, .matrix),
            .input_norms = norms,
            .attn_query = if (layer == 0) null else try layerWeight(model, layer, "attn_res_query.weight", &.{ h, if (local) 1 else 3 }, .float),
            .ffn_query = try layerWeight(model, layer, "ffn_res_query.weight", &.{h}, .float),
            .ffn_norm = try layerWeight(model, layer, "ffn_norm.weight", &.{h}, .float),
            .router = try layerWeight(model, layer, "ffn_gate_inp.weight", &.{ h, d.experts }, .matrix),
            .router_bias = if (model.getLayer(layer, "exp_probs_b.bias")) |b| try checkWeight(b, &.{d.experts}, .float) else null,
            .gate_up = try layerWeight(model, layer, "ffn_gate_up_exps.weight", &.{ h, 2 * d.expert_width, d.experts }, .matrix),
            .down = try layerWeight(model, layer, "ffn_down_exps.weight", &.{ d.expert_width, h, d.experts }, .matrix),
            .loop = loop,
        };
    }
};

const Kind = enum { matrix, float };

fn checkWeight(weight: Weight, shape: []const u32, kind: Kind) !Weight {
    for (weight.info.dims, 0..) |dim, i| {
        if (dim != (if (i < shape.len) shape[i] else 1)) {
            log.err("Invalid Inkling tensor shape: {s}", .{weight.info.name});
            return error.InvalidInklingTensor;
        }
    }
    const supported = switch (kind) {
        .float => weight.info.type_ == .f32,
        .matrix => switch (weight.info.type_) {
            .f32, .f16, .bf16, .q4_0, .q5_0, .q8_0, .q4_k, .q5_k, .q6_k => shape[0] % weight.info.type_.blockSize() == 0,
            else => false,
        },
    };
    if (!supported) {
        log.err("Unsupported Inkling tensor type: {s} ({s})", .{ weight.info.name, @tagName(weight.info.type_) });
        return error.UnsupportedInklingQuantization;
    }
    return weight;
}

fn layerWeight(model: *const loader.Model, layer: u32, suffix: []const u8, shape: []const u32, kind: Kind) !Weight {
    const weight = model.getLayer(layer, suffix) orelse {
        log.err("Missing Inkling tensor: blk.{d}.{s}", .{ layer, suffix });
        return error.MissingInklingTensor;
    };
    return checkWeight(weight, shape, kind);
}

fn modelWeight(model: *const loader.Model, name: []const u8, shape: []const u32, kind: Kind) !Weight {
    const weight = model.get(name) orelse {
        log.err("Missing Inkling tensor: {s}", .{name});
        return error.MissingInklingTensor;
    };
    return checkWeight(weight, shape, kind);
}

const Cache = struct {
    index: u32 = 0,
    capacity: u32 = 0,
    k: Buffer = empty_buffer,
    v: Buffer = empty_buffer,
    convolution: Buffer = empty_buffer,

    fn deinit(self: *Cache) void {
        buffer.freeBuffer(&self.k);
        buffer.freeBuffer(&self.v);
        buffer.freeBuffer(&self.convolution);
    }
};

const Scratch = struct {
    tokens: Buffer = empty_buffer,
    cur: Buffer = empty_buffer,
    prelude: Buffer = empty_buffer,
    previous_pass: Buffer = empty_buffer,
    saved: Buffer = empty_buffer,
    messages: Buffer = empty_buffer,
    inputs: Buffer = empty_buffer,
    paired: Buffer = empty_buffer,
    rank: Buffer = empty_buffer,
    gain: Buffer = empty_buffer,
    forget: Buffer = empty_buffer,
    q: Buffer = empty_buffer,
    k_raw: Buffer = empty_buffer,
    v_raw: Buffer = empty_buffer,
    k: Buffer = empty_buffer,
    v: Buffer = empty_buffer,
    relative: Buffer = empty_buffer,
    sink: Buffer = empty_buffer,
    gate: Buffer = empty_buffer,
    k_taps: Buffer = empty_buffer,
    v_taps: Buffer = empty_buffer,
    attn_partial: Buffer = empty_buffer,
    attention: Buffer = empty_buffer,
    attn_raw: Buffer = empty_buffer,
    attn_hidden: Buffer = empty_buffer,
    route_logits: Buffer = empty_buffer,
    route_ids: Buffer = empty_buffer,
    route_weights: Buffer = empty_buffer,
    expert_order: Buffer = empty_buffer,
    expert_groups: Buffer = empty_buffer,
    gate_up: Buffer = empty_buffer,
    expert_hidden: Buffer = empty_buffer,
    expert_result: Buffer = empty_buffer,
    ffn_raw: Buffer = empty_buffer,
    logits: Buffer = empty_buffer,
    candidates: Buffer = empty_buffer,
    next: Buffer = empty_buffer,
    q8: Buffer = empty_buffer,

    /// Each buffer's bytes, in field order, for `batch` prompt rows.
    fn sizes(d: Layout, max_ctx: u32, q8: bool, batch: u32) [scratch_fields.len]usize {
        const h = @as(usize, batch) * d.hidden * 4;
        const q = @as(usize, batch) * d.heads * d.head_dim * 4;
        const kv = @as(usize, batch) * d.kv_heads * d.head_dim * 4;
        const route = @as(usize, batch) * d.active;
        const expert_groups = expertGroups(batch, d.active, d.experts, 4);
        const expert_order = @max(expert_groups * 4, if (q8) expertGroups(batch, d.active, d.experts, 64) * 64 else 0);
        const named = .{
            .tokens = (batch + 1) * @sizeOf(u32),
            .cur = h,
            .prelude = h,
            .previous_pass = h,
            .saved = h * inkling.max_depth_blocks,
            .messages = 4 * h,
            .inputs = 3 * h,
            .paired = 2 * h,
            .rank = @as(usize, batch) * d.gate_rank * 4,
            .gain = h,
            .forget = h,
            .q = q,
            .k_raw = kv,
            .v_raw = kv,
            .k = kv,
            .v = kv,
            .relative = @as(usize, batch) * d.heads * d.relative_dim * 4,
            .sink = @as(usize, batch) * d.heads * 4,
            .gate = q,
            .k_taps = @as(usize, batch) * d.kv_heads * d.taps * 4,
            .v_taps = @as(usize, batch) * d.kv_heads * d.taps * 4,
            // One panel's partials across the context, which the default's
            // fit counts with the caches (inkling.Layout.contextBytes).
            .attn_partial = @as(usize, @intCast(d.promptPartialBytes(max_ctx))),
            .attention = q,
            .attn_raw = h,
            .attn_hidden = h,
            .route_logits = @as(usize, batch) * d.experts * 4,
            .route_ids = route * 4,
            .route_weights = route * 4,
            .expert_order = @as(usize, expert_order) * @sizeOf(u32),
            .expert_groups = @as(usize, expert_groups) * @sizeOf(u32),
            .gate_up = route * 2 * d.expert_width * 4,
            .expert_hidden = route * d.expert_width * 4,
            .expert_result = route * d.hidden * 4,
            .ffn_raw = h,
            .logits = @as(usize, d.vocab) * 4,
            .candidates = logit_partials * 2 * 4,
            .next = 4,
            .q8 = if (q8) @as(usize, batch) * @max(3 * d.hidden, d.heads * d.head_dim, d.active * d.expert_width) / 32 * q8_block_bytes else 0,
        };
        var out: [scratch_fields.len]usize = undefined;
        inline for (scratch_fields, 0..) |field, i| out[i] = @field(named, field);
        return out;
    }

    fn bytes(d: Layout, max_ctx: u32, q8: bool, batch: u32) u64 {
        var total: u64 = 0;
        for (sizes(d, max_ctx, q8, batch)) |size| total += size;
        return total;
    }

    fn init(ctx: ?*shim.CudaCtx, d: Layout, max_ctx: u32, q8: bool, batch: u32) !Scratch {
        const size = sizes(d, max_ctx, q8, batch);
        var self: Scratch = .{};
        errdefer self.deinit();
        inline for (scratch_fields, 0..) |field, i| {
            if (size[i] != 0) @field(self, field) = try buffer.createBuffer(ctx, size[i]);
        }
        return self;
    }

    fn deinit(self: *Scratch) void {
        inline for (scratch_fields) |field| buffer.freeBuffer(&@field(self, field));
    }
};
const scratch_fields = @typeInfo(Scratch).@"struct".field_names;

const Depth = struct {
    blocks: [inkling.max_depth_blocks]u32 = undefined,
    len: u32 = 0,

    fn slice(self: *const Depth) []const u32 {
        return self.blocks[0..self.len];
    }

    fn append(self: *Depth, block: u32) void {
        self.blocks[self.len] = block;
        self.len += 1;
    }
};

const Verification = struct {
    const Mode = enum { rowwise, wmma, grouped };

    logits: Buffer,
    candidates: Buffer,
    next: Buffer,
    convolution: Buffer,
    mode: Mode = .rowwise,
    pending_rows: u32 = 0,

    fn init(ctx: ?*shim.CudaCtx, d: Layout) !Verification {
        var logits = try buffer.createBuffer(ctx, @as(usize, d.vocab) * verify_rows * @sizeOf(f32));
        errdefer buffer.freeBuffer(&logits);
        var candidates = try buffer.createBuffer(ctx, logit_partials * verify_rows * 2 * @sizeOf(u32));
        errdefer buffer.freeBuffer(&candidates);
        var next = try buffer.createBuffer(ctx, verify_rows * @sizeOf(u32));
        errdefer buffer.freeBuffer(&next);
        return .{
            .logits = logits,
            .candidates = candidates,
            .next = next,
            .convolution = try buffer.createBuffer(ctx, @as(usize, d.visitCount()) * traceStride(d) * @sizeOf(f32)),
        };
    }

    fn deinit(self: *Verification) void {
        buffer.freeBuffer(&self.convolution);
        buffer.freeBuffer(&self.next);
        buffer.freeBuffer(&self.candidates);
        buffer.freeBuffer(&self.logits);
    }
};

/// The state after a prompt's first tokens, but for their rows in the global
/// visits' caches: every visit's convolution history and the sliding visits'
/// rings, and the drafter's rings when it read the tokens too.
const PromptState = struct {
    /// One after the other in system memory (ForwardInkling.movePromptState).
    memory: Buffer,
    drafted: bool,

    pub fn bytes(self: *const PromptState) usize {
        return self.memory.size;
    }

    pub fn deinit(self: *PromptState, _: PromptDevice) void {
        buffer.freeBuffer(&self.memory);
    }

    /// The drafter has rows of a prompt only when it read it.
    pub fn covers(self: *const PromptState, other: *const PromptState) bool {
        return self.accepts(other.drafted);
    }

    /// Whether a prompt can go on from here, with a drafter or without.
    fn accepts(self: *const PromptState, drafting: bool) bool {
        return self.drafted or !drafting;
    }
};

/// The device caches and the system memory behind `ForwardInkling.prompts`.
const PromptDevice = struct {
    fwd: *ForwardInkling,

    pub const State = PromptState;
    /// System memory that kernels read and write over the bus.
    pub const Memory = Buffer;

    pub fn alloc(self: PromptDevice, bytes: usize) ?Buffer {
        return prompt_memory.alloc(self.fwd.ctx, bytes);
    }

    pub fn free(_: PromptDevice, memory: *Buffer) void {
        buffer.freeBuffer(memory);
    }

    pub fn saveRows(self: PromptDevice, to: *const Buffer, first: u32, count: u32) !void {
        try self.fwd.movePromptRows(to, first, count, true);
    }

    pub fn loadRows(self: PromptDevice, from: *const Buffer, first: u32, count: u32) !void {
        try self.fwd.movePromptRows(from, first, count, false);
    }
};

const Prompts = prompt_store.PromptStore(PromptDevice);

/// What a prompt asks of a state it is to go on from.
const PromptNeed = struct {
    drafting: bool,

    pub fn accepts(self: PromptNeed, state: *const PromptState) bool {
        return state.accepts(self.drafting);
    }
};

/// The current prompt's first tokens and the state after them, from which its
/// conversation's next turn goes on.
const Checkpoint = struct {
    tokens: []const u32,
    state: PromptState,

    /// Whether `ids` begin with its tokens and go on.
    fn leads(self: *const Checkpoint, ids: []const u32) bool {
        return self.tokens.len < ids.len and std.mem.startsWith(u32, ids, self.tokens);
    }
};

/// What chunkAttention needs beside the scratch: a chunk's own keys and values
/// in a sliding visit, the far keys' partial results, and each stored layer's
/// relative offsets as pairs of halves.
const WholeChunks = struct {
    keys: Buffer = empty_buffer,
    values: Buffer = empty_buffer,
    partial: Buffer = empty_buffer,
    offsets: []Buffer,

    fn deinit(self: *WholeChunks, allocator: std.mem.Allocator) void {
        for ([_]*Buffer{ &self.keys, &self.values, &self.partial }) |b| buffer.freeBuffer(b);
        for (self.offsets) |*b| buffer.freeBuffer(b);
        allocator.free(self.offsets);
    }
};

pub const ForwardInkling = struct {
    const Cycle = struct {
        next_token: u32,
        n_drafted: u32,
        n_accepted: u32,
        drafts: [dspark.max_drafts]u32,
    };
    allocator: std.mem.Allocator,
    ctx: ?*shim.CudaCtx,
    d: Layout,
    max_ctx: u32,
    prefill_batch: u32,
    layers: []Layer,
    visits: []Cache,
    embed: Weight,
    embed_norm: Weight,
    output: Weight,
    output_norm: Weight,
    output_query: Weight,
    scratch: Scratch,
    in: [3]Buffer = @splat(empty_buffer),
    /// The rows of `in` in Q8: a third of scratch.q8 each.
    packs: [3]Buffer = @splat(empty_buffer),
    messages: [4]Buffer = @splat(empty_buffer),
    pipes: [kernel_fields.len]pipeline.CudaPipeline = @splat(empty_pipeline),
    next_position: u32 = 0,
    use_q8: bool,
    blocked_experts: bool = false,
    use_graphs: bool,
    /// The fewest rows of a prompt chunk that give its dense Q4_0 projections
    /// (ZINC_INKLING_WIDE_DENSE) and its experts (ZINC_INKLING_WIDE_EXPERTS)
    /// 64-column tiles (inkling_q4_0_wmma4) in place of 16-column ones: the
    /// same bits, each weight block read once for up to 64 rows. 0 never.
    wide_dense_rows: u32,
    wide_expert_rows: u32,
    /// Test switch: without it, the 64-column tiles go through
    /// inkling_q4_0_wmma4, whose waves each fetch a tile's activations;
    /// inkling_q4_0_panel fetches them once for 256 rows. The same bits.
    q4_panels: bool,
    /// ZINC_INKLING_ATTN_LANES=0 gives prompt attention 16 lanes per key
    /// (inkling_attention) in place of one (inkling_attention_lanes), which
    /// writes the same bits with fewer instructions.
    attention_lanes: bool,
    /// Test switch: without it, attention reads a tile's keys and values again
    /// for each head and row, not once for 24 (inkling_attention_far and
    /// inkling_attention_near). The outputs are the same to the last bit.
    attention_shared: bool,
    /// ZINC_INKLING_WHOLE_CHUNKS=1 gives a prompt chunk's attention to the
    /// matrix units, all rows at once (chunkAttention), and each of its F32
    /// projections to hipBLAS in one call. Both add in another order than the
    /// panels of 64 rows do, so the last bits of the results differ.
    whole_chunks: ?WholeChunks = null,
    /// ZINC_INKLING_SITU_Q8=0 computes a prompt chunk's expert activation
    /// and packs it to Q8 in two kernels, as before; the bits are the same.
    situ_q8: bool,
    graphs: [graph_buckets]?*shim.CudaGraph = @splat(null),
    /// With a draft model active, replay recorded graphs for its single-row
    /// steps and its verification batches too (ZINC_INKLING_DSPARK_GRAPH).
    /// They record the draft's feature captures, so they get their own caches:
    /// by tile bucket, and for verification also by row count and mode.
    draft_graph: bool = true,
    draft_graphs: [graph_buckets]?*shim.CudaGraph = @splat(null),
    verify_graphs: [std.enums.values(Verification.Mode).len][verify_rows - 1][graph_buckets]?*shim.CudaGraph = @splat(@splat(@splat(null))),
    verification: ?Verification = null,
    draft: ?dspark.Draft = null,
    draft_active: bool = false,
    draft_limit: u32 = dspark.max_drafts,
    draft_depth: ?DraftDepth = null,
    /// Verify only the leading drafts whose cumulative draft probability
    /// stays at or above this value (ZINC_INKLING_DRAFT_CONFIDENCE; 0 = all).
    draft_confidence: f32 = 0.6,
    /// Ordinary steps after proposals the cut emptied, doubling up to this
    /// many while they repeat (ZINC_INKLING_DRAFT_PAUSE; 0 = never pause).
    draft_pause: depth_policy.Pause = .{ .cap = 8 },
    /// Verify `grouped_from` or more drafts with the shared-weight kernels
    /// (ZINC_INKLING_VERIFY_GROUPED_FROM). Both modes give the same rows.
    grouped_from: u32 = 1,
    /// Compute four rows of the verification head per workgroup
    /// (ZINC_INKLING_DSPARK_HEAD); the same rows as inkling_verify_q6_N.
    head_rows: bool = true,
    verifying: bool = false,
    /// A server's prompts leave a checkpoint (keepPrompts).
    keeps_prompts: bool = false,
    checkpoint: ?Checkpoint = null,
    /// Prompts that lost the caches to another one, or may.
    /// Null without system memory for them (ZINC_PROMPT_CACHE_MB).
    prompts: ?Prompts = null,
    /// Below this row, no global cache holds a kept prompt's only copy.
    own_rows: u32 = 0,
    /// Tokens of the last prompt that a checkpoint spared.
    last_prefill_cached: usize = 0,
    /// Asked between a prompt's chunks. Only `give_up` changes anything here.
    prefill_check: ?PromptCheck = null,

    pub fn init(allocator: std.mem.Allocator, model: *loader.Model, max_ctx: u32) !ForwardInkling {
        const d = try Layout.read(&model.gguf_file);
        if (max_ctx == 0 or max_ctx > d.context) return error.InvalidContextLength;
        if (model.inkling_expert_layout == .invalid) return error.InklingDispatchFailed;
        const embed = try modelWeight(model, "token_embd.weight", &.{ d.hidden, d.padded_vocab }, .matrix);
        const embed_norm = try modelWeight(model, "token_embd_norm.weight", &.{d.hidden}, .float);
        const output = try modelWeight(model, "output.weight", &.{ d.hidden, d.padded_vocab }, .matrix);
        const output_norm = try modelWeight(model, "output_norm.weight", &.{d.hidden}, .float);
        const output_query = try modelWeight(model, "output_res_query.weight", &.{d.hidden}, .float);

        const layers = try allocator.alloc(Layer, d.layers);
        errdefer allocator.free(layers);
        for (layers, 0..) |*layer, i| layer.* = try Layer.read(model, d, @intCast(i));

        const visits = try allocator.alloc(Cache, d.visitCount());
        @memset(visits, .{});
        errdefer {
            for (visits) |*visit| visit.deinit();
            allocator.free(visits);
        }
        const kv = d.kv_heads * d.head_dim;
        for (visits, 0..) |*visit, i| {
            visit.index = @intCast(i);
            visit.capacity = d.visitCapacity(@intCast(i), max_ctx);
            const bytes = @as(usize, visit.capacity) * kv * @sizeOf(f16);
            visit.k = try buffer.createBuffer(model.ctx, bytes);
            visit.v = try buffer.createBuffer(model.ctx, bytes);
            visit.convolution = try buffer.createBuffer(model.ctx, @as(usize, 2 * kv + 2 * d.hidden) * (d.taps - 1) * @sizeOf(f32));
        }

        const use_q8 = model.inkling_expert_layout == .blocked or tuningEnabled("ZINC_INKLING_Q8");
        const use_graphs = tuningEnabled("ZINC_INKLING_GRAPH") and host_io.getenv("ZINC_ROCM_TIME_KERNEL") == null;
        // Wider chunks need the packed Q8 path, whose kernels give every
        // panel the same result in a chunk of any width (inkling.promptChunkRows).
        // They take scratch that the context fit does not plan for, so they
        // narrow until wide_prefill_reserve stays free beside it, or
        // small_prefill_reserve.
        const requested = try prefillBatchSetting();
        var prefill_batch: u32 = prefill_panel;
        if (use_q8) {
            const free = cuda_device.loadedCardOf(model.ctx).unused;
            const cap = @min(requested, max_ctx / prefill_panel * prefill_panel);
            const small = host_io.getenv("ZINC_INKLING_DRAFT_MODEL") == null and
                Scratch.bytes(d, max_ctx, use_q8, 2 * prefill_panel) + wide_prefill_reserve > free;
            const reserve = if (small) small_prefill_reserve else wide_prefill_reserve;
            var rows = cap;
            while (rows > prefill_panel and Scratch.bytes(d, max_ctx, use_q8, rows) + reserve > free)
                rows = rows / 2 / prefill_panel * prefill_panel;
            prefill_batch = @max(rows, prefill_panel);
            if (prefill_batch < cap) log.info("Inkling prefill chunks narrowed to {d} rows to leave {d} MiB free", .{ prefill_batch, reserve >> 20 });
        }
        const wide = prefill_batch > prefill_panel;
        var scratch = Scratch.init(model.ctx, d, max_ctx, use_q8, prefill_batch) catch |err| blk: {
            if (!wide) return err;
            log.info("Inkling {d}-token prefill scratch allocation failed, retrying with {d} rows", .{ prefill_batch, prefill_panel });
            prefill_batch = prefill_panel;
            break :blk try Scratch.init(model.ctx, d, max_ctx, use_q8, prefill_batch);
        };
        errdefer scratch.deinit();

        var self: ForwardInkling = .{
            .allocator = allocator,
            .ctx = model.ctx,
            .d = d,
            .max_ctx = max_ctx,
            .prefill_batch = prefill_batch,
            .layers = layers,
            .visits = visits,
            .embed = embed,
            .embed_norm = embed_norm,
            .output = output,
            .output_norm = output_norm,
            .output_query = output_query,
            .scratch = scratch,
            .use_q8 = use_q8,
            .use_graphs = use_graphs,
            .wide_dense_rows = rowsSetting("ZINC_INKLING_WIDE_DENSE", default_wide_dense_rows),
            .wide_expert_rows = rowsSetting("ZINC_INKLING_WIDE_EXPERTS", default_wide_expert_rows),
            .q4_panels = tuningEnabled("ZINC_INKLING_Q4_PANELS"),
            .attention_lanes = tuningEnabled("ZINC_INKLING_ATTN_LANES"),
            .attention_shared = tuningEnabled("ZINC_INKLING_ATTN_SHARED"),
            .situ_q8 = !std.mem.eql(u8, host_io.getenv("ZINC_INKLING_SITU_Q8") orelse "1", "0"),
        };
        errdefer self.freeViewsAndPipelines();
        const row_size = @as(usize, d.hidden) * prefill_batch * @sizeOf(f32);
        for (&self.in, 0..) |*view, i| view.* = try buffer.aliasBuffer(&self.scratch.inputs, i * row_size, row_size);
        for (&self.messages, 0..) |*view, i| view.* = try buffer.aliasBuffer(&self.scratch.messages, i * row_size, row_size);
        const pack_size = self.scratch.q8.size / self.packs.len;
        if (use_q8) for (&self.packs, 0..) |*view, i| {
            view.* = try buffer.aliasBuffer(&self.scratch.q8, i * pack_size, pack_size);
        };
        inline for (kernel_fields, 0..) |field, i| {
            self.pipes[i] = try pipeline.createPipeline(model.ctx, @import("cuda_kernels.zig").source, field);
        }
        if (use_q8 and tuningEnabled("ZINC_INKLING_BLOCK_Q4") and model.inkling_expert_layout == .original)
            try self.repackExperts(model);
        self.blocked_experts = model.inkling_expert_layout == .blocked;
        if (use_q8 and std.mem.eql(u8, host_io.getenv("ZINC_INKLING_WHOLE_CHUNKS") orelse "0", "1")) try self.initWholeChunks();
        log.info("Inkling 2 Mini: {d} stored layers, {d} layer visits, {d} context, {d} prefill rows", .{ d.layers, d.visitCount(), max_ctx, prefill_batch });
        return self;
    }

    fn initWholeChunks(self: *ForwardInkling) !void {
        const d = self.d;
        // The kernels are written for the released model's shape.
        if (d.heads != 24 or d.kv_heads != 8 or d.head_dim != 128 or d.relative_dim != 16 or d.relative_extent != 1024 or d.window != 1024) return;
        const offsets = try self.allocator.alloc(Buffer, self.layers.len);
        @memset(offsets, empty_buffer);
        self.whole_chunks = .{ .offsets = offsets };
        const whole = &self.whole_chunks.?;
        const kv = @as(usize, self.prefill_batch) * d.kv_heads * d.head_dim * @sizeOf(f16);
        whole.keys = try buffer.createBuffer(self.ctx, kv);
        whole.values = try buffer.createBuffer(self.ctx, kv);
        // A chunk of at most 128, 512 or 1,024 rows has 4, 2 or 1 results a query.
        whole.partial = try buffer.createBuffer(self.ctx, @as(usize, max_prefill_batch) * d.heads * (d.head_dim + 2) * @sizeOf(f32));
        var cmd = try command.beginCommand(self.ctx);
        for (self.layers, offsets) |layer, *halves| {
            // 64 rows of zeros at both ends.
            const values = (d.relative_extent + 2 * 64) * d.relative_dim;
            halves.* = try buffer.createBuffer(self.ctx, @as(usize, values) * 2 * @sizeOf(f16));
            self.dispatch(&cmd, .inkling_split_offsets, .{ groups(values, threads), 1, 1 }, &.{ &layer.rel_bias.gpu_buffer, halves }, Count{ .n = d.relative_extent });
        }
        if (shim.rocm_commit_and_wait_checked(cmd.handle) == 0) return error.InklingDispatchFailed;
    }

    fn repackExperts(self: *const ForwardInkling, model: *loader.Model) !void {
        const d = self.d;
        if (d.hidden % 128 != 0 or d.expert_width % 128 != 0 or d.hidden > 4096 or d.expert_width > 4096) return;
        for (self.layers) |layer| {
            if (layer.gate_up.info.type_ != .q4_0 or layer.down.info.type_ != .q4_0) return;
        }
        var cmd = try command.beginCommand(self.ctx);
        model.inkling_expert_layout = .invalid;
        for (self.layers) |layer| {
            for ([_]Weight{ layer.gate_up, layer.down }) |w| {
                const p = Repack{ .blocks = @intCast(w.info.dims[0] / 32) };
                const groups_of_rows: u32 = @intCast(w.info.dims[1] * d.experts / 4);
                cmd.dispatch(&self.pipes[@backingInt(Kernel.inkling_repack_q4)], .{ groups_of_rows, 1, 1 }, .{ threads, 1, 1 }, &.{&w.gpu_buffer}, &p, @sizeOf(Repack), 4 * p.blocks * 18);
            }
        }
        if (shim.rocm_commit_and_wait_checked(cmd.handle) == 0) return error.InklingDispatchFailed;
        model.inkling_expert_layout = .blocked;
    }

    fn freeViewsAndPipelines(self: *ForwardInkling) void {
        for (&self.in) |*view| buffer.freeBuffer(view);
        for (&self.packs) |*view| buffer.freeBuffer(view);
        for (&self.messages) |*view| buffer.freeBuffer(view);
        for (&self.pipes) |*pipe| pipeline.freePipeline(pipe);
        if (self.whole_chunks) |*whole| whole.deinit(self.allocator);
    }

    pub fn deinit(self: *ForwardInkling) void {
        self.dropCheckpoint();
        if (self.prompts) |*store| store.deinit(.{ .fwd = self });
        if (self.draft) |*draft| draft.deinit();
        if (self.verification) |*verify| verify.deinit();
        for (self.graphs) |graph| shim.cuda_graph_free(graph);
        for (self.draft_graphs) |graph| shim.cuda_graph_free(graph);
        for (self.verify_graphs) |by_count| for (by_count) |by_bucket| for (by_bucket) |graph| shim.cuda_graph_free(graph);
        self.freeViewsAndPipelines();
        self.scratch.deinit();
        for (self.visits) |*visit| visit.deinit();
        self.allocator.free(self.visits);
        self.allocator.free(self.layers);
    }

    pub fn resetSlot(self: *ForwardInkling, slot: u32) !void {
        if (slot != 0) return error.InvalidSlot;
        self.next_position = 0;
        if (self.verification) |*state| state.pending_rows = 0;
        if (self.draft) |*draft| draft.position = 0;
        if (self.draft_depth != null) self.draft_depth = DraftDepth.init(self.draft_limit);
        self.draft_pause.reset();
    }

    pub fn resetState(self: *ForwardInkling) !void {
        try self.resetSlot(0);
    }

    pub fn mtpUnavailableReason(self: *const ForwardInkling) ?[]const u8 {
        if (!@import("forward_cuda.zig").ForwardCuda.readMtpProcessPolicy().operator_allowed)
            return "MTP was disabled by the server's ZINC_MTP setting.";
        if (self.d.hidden != 2304 or self.d.visitCount() != 48 or self.output.info.type_ != .q6_k)
            return "This checkpoint does not match the Inkling 2 Mini DSpark target.";
        if (host_io.getenv("ZINC_INKLING_DRAFT_MODEL") == null)
            return "Set ZINC_INKLING_DRAFT_MODEL to the Inkling 2 Mini DSpark GGUF.";
        return null;
    }

    pub fn mtpDefaultEnabled(self: *const ForwardInkling) bool {
        return self.mtpUnavailableReason() == null and std.mem.eql(u8, host_io.getenv("ZINC_INKLING_DSPARK_DEFAULT") orelse "", "1");
    }

    pub fn setMtpExecutionOverride(self: *ForwardInkling, enabled: bool) bool {
        const previous = self.draft_active;
        self.draft_active = enabled;
        return previous;
    }

    pub fn draftLimit(self: *const ForwardInkling) u32 {
        return self.draft_limit;
    }

    pub fn mtpPrepare(self: *ForwardInkling) !bool {
        if (self.mtpUnavailableReason() != null) return false;
        if (self.draft != null) return true;
        if (host_io.getenv("ZINC_INKLING_DRAFT_WINDOW")) |value| {
            self.draft_limit = try std.fmt.parseInt(u32, value, 10);
            if (self.draft_limit == 0 or self.draft_limit > dspark.max_drafts) return error.InvalidDraftWindow;
        }
        if (host_io.getenv("ZINC_INKLING_DRAFT_CONFIDENCE")) |value| {
            const threshold = std.fmt.parseFloat(f32, value) catch return error.InvalidDraftConfidence;
            if (!(threshold >= 0 and threshold < 1)) return error.InvalidDraftConfidence;
            self.draft_confidence = threshold;
        }
        if (host_io.getenv("ZINC_INKLING_DRAFT_PAUSE")) |value|
            self.draft_pause.cap = std.fmt.parseInt(u32, value, 10) catch return error.InvalidDraftPause;
        if (host_io.getenv("ZINC_INKLING_VERIFY_GROUPED_FROM")) |value|
            self.grouped_from = std.fmt.parseInt(u32, value, 10) catch return error.InvalidVerificationGrouping;
        self.draft_graph = tuningEnabled("ZINC_INKLING_DSPARK_GRAPH");
        self.head_rows = tuningEnabled("ZINC_INKLING_DSPARK_HEAD");
        var verify = try Verification.init(self.ctx, self.d);
        errdefer verify.deinit();
        var draft = try dspark.Draft.init(self.allocator, self.ctx, host_io.getenv("ZINC_INKLING_DRAFT_MODEL").?, self.max_ctx, self.d.vocab, self.embed, self.output, self.prefill_batch);
        draft.head_rows = self.head_rows;
        draft.shared_keys = self.attention_shared;
        self.draft = draft;
        self.verification = verify;
        self.draft_active = self.draft_active or self.mtpDefaultEnabled();
        if (std.mem.eql(u8, host_io.getenv("ZINC_INKLING_DRAFT_ADAPTIVE") orelse "", "1"))
            self.draft_depth = DraftDepth.init(self.draft_limit);
        return true;
    }

    pub fn mtpPrime(self: *const ForwardInkling, prompt: []const u32) !bool {
        return self.draft_active and self.draft != null and self.draft.?.position == prompt.len;
    }

    pub fn mtpCycle(self: *ForwardInkling, seed: u32, pos: u32, budget: u32, eos: u32) !Cycle {
        _ = eos;
        if (!self.draft_active or self.draft == null) return error.DraftUnavailable;
        const drafted = @min(budget, if (self.draft_depth) |policy| policy.depth else self.draft_limit);
        if (drafted == 0) return error.InvalidDraftWindow;
        var ids: [verify_rows]u32 = @splat(0);
        ids[0] = seed;
        if (self.draft_pause.take())
            return .{ .next_token = try self.runChunk(ids[0..1], pos, true), .n_drafted = 0, .n_accepted = 0, .drafts = ids[1..].* };
        var confidence: [dspark.max_drafts]f32 = @splat(0);
        const cut = self.draft_confidence > 0;
        try self.draft.?.propose(seed, pos, ids[1 .. 1 + drafted], if (cut) confidence[0..drafted] else null, self.draft_confidence);
        const n = if (cut) depth_policy.confidentPrefix(confidence[0..drafted], self.draft_confidence) else drafted;
        var predictions: [verify_rows]u32 = undefined;
        var kept: u32 = 0;
        if (n == 0) {
            // Not even the first draft is likely: one ordinary target step.
            // propose leaves the draft's position alone (it takes a const
            // Draft), and executeInput injects this row into the draft's
            // context as for any ordinary step, so nothing is left to commit.
            predictions[0] = try self.runChunk(ids[0..1], pos, true);
        } else {
            self.verification.?.mode = if (n >= self.grouped_from) .grouped else .rowwise;
            try self.verifyBatch(ids[0 .. 1 + n], pos, predictions[0 .. 1 + n]);
            while (kept < n and predictions[kept] == ids[1 + kept]) : (kept += 1) {}
            try self.commitVerification(1 + kept);
        }
        self.draft_pause.observe(n);
        if (self.draft_depth) |*policy| {
            // Every draft that was proposed counts, also the ones the cut
            // dropped, so the depth follows what the target accepted of them.
            const previous = policy.depth;
            policy.observe(drafted, kept);
            if (policy.depth != previous) log.info("DSpark draft depth {d} -> {d}", .{ previous, policy.depth });
        }
        return .{ .next_token = predictions[kept], .n_drafted = n, .n_accepted = kept, .drafts = ids[1..].* };
    }

    pub fn decodeBatch(self: *ForwardInkling, ids: []const u32, positions: []const u32, slots: []const u32, out: []u32) !void {
        if (ids.len != 1 or positions.len != 1 or slots.len != 1 or out.len != 1 or slots[0] != 0)
            return error.InvalidParallelism;
        out[0] = try self.decodeStep(ids[0], positions[0], true);
    }

    pub fn prefillBatchedSlot(self: *ForwardInkling, ids: []const u32, slot: u32) !u32 {
        try self.resetSlot(slot);
        return self.prefillBatched(ids);
    }

    /// Read a prompt. With keepPrompts, from the last chunk border up to which
    /// the caches or a prompt set aside hold the same tokens: the chunks after
    /// it are those of a prompt read in full, and so are their results.
    pub fn prefillBatched(self: *ForwardInkling, ids: []const u32) !u32 {
        if (ids.len == 0 or ids.len > self.max_ctx) return error.InvalidInklingBatch;
        const batch = self.prefill_batch;
        const kept = if (self.keeps_prompts) try self.resumePrompt(ids) else 0;
        self.last_prefill_cached = kept;
        // The template's end and the start of the reply change with the next
        // turn: they stay behind the checkpoint.
        const checkpoint = if (self.keeps_prompts) (ids.len -| 64) / batch * batch else 0;
        if (kept > 0 and checkpoint <= kept and self.checkpoint == null) self.keepState(ids[0..kept]);
        // Take all the rows it will write from the prompts set aside now, not
        // chunk by chunk (executeInput finds nothing left to copy).
        if (kept == 0) self.setAsidePrompt();
        self.claimRows(@intCast(ids.len));
        // Prompts of one application begin alike, with its instructions and
        // tools. Where this one parts from one set aside, the next may too.
        const shared: usize = if (self.prompts) |*store| store.commonPrefix(ids) / batch * batch else 0;
        var start = kept;
        while (true) {
            if (start > kept) {
                if (self.prefill_check) |check| if (check.ask(check.context) == .give_up) {
                    // What was read serves the client's next try.
                    if (self.keeps_prompts) self.keepState(ids[0..start]);
                    log.info("Stopped reading a prompt after {d} of {d} tokens", .{ start, ids.len });
                    return error.PromptStopped;
                };
                if (start == checkpoint) self.keepState(ids[0..start]) else if (start == shared and start < checkpoint) self.sharePrompt(ids[0..start]);
            }
            const end = start + inkling.promptChunkRows(ids.len - start, batch);
            const result = try self.runChunk(ids[start..end], @intCast(start), end == ids.len);
            if (end == ids.len) return result;
            start = end;
        }
    }

    /// A server calls this once, when its drafter is there: prompts leave a
    /// checkpoint, from which their conversation's next turn goes on instead of
    /// reading everything again, also after other requests.
    pub fn keepPrompts(self: *ForwardInkling) void {
        if (std.mem.eql(u8, host_io.getenv("ZINC_PROMPT_CACHE") orelse "1", "0")) return;
        self.keeps_prompts = true;
        const piece = self.promptPieceBytes();
        const budget = prompt_memory.budget(piece, self.max_ctx);
        if (budget == 0) return;
        self.prompts = .{ .allocator = self.allocator, .budget = budget, .segment_bytes = piece };
        log.info("Prompt cache: prompts that lose the KV cache to another request keep up to {d} MiB of system memory", .{budget >> 20});
    }

    /// Bring the device to the state after the most tokens of `ids` that a
    /// checkpoint holds, and return how many. The current prompt is set aside
    /// unless `ids` go on from its own.
    fn resumePrompt(self: *ForwardInkling, ids: []const u32) !usize {
        const need = PromptNeed{ .drafting = self.draft_active };
        const here = if (self.checkpoint) |*c| (if (c.leads(ids) and need.accepts(&c.state)) c.tokens.len else 0) else 0;
        if (self.prompts) |*store| {
            const wanted = store.find(ids, need);
            if (here == 0 or (wanted != null and wanted.?.tokens.len > here)) {
                // Making room for the current prompt costs the oldest their place.
                if (wanted) |prompt| store.touch(prompt);
                self.setAsidePrompt();
                return if (store.find(ids, need)) |prompt| self.bringBackPrompt(store, prompt) else 0;
            }
        }
        if (here == 0) return 0;
        const c = &self.checkpoint.?;
        try self.movePromptState(&c.state, false);
        self.goOnFrom(@intCast(here), c.state.drafted);
        log.info("Reused {d}/{d} prompt tokens from a checkpoint", .{ here, ids.len });
        return here;
    }

    /// Make `prompt` the current one: its rows are in the caches again, and the
    /// device in the state after its last token. 0 when that failed.
    fn bringBackPrompt(self: *ForwardInkling, store: *Prompts, prompt: *Prompts.Prompt) usize {
        const device = PromptDevice{ .fwd = self };
        const n = prompt.tokens.len;
        const saved = prompt.rows.count;
        const drafted = prompt.state.drafted;
        var timer: ?host_io.Timer = host_io.Timer.start() catch null;
        const ok = if (self.loadPrompt(store, prompt)) true else |err| failed: {
            log.warn("A prompt set aside did not come back ({s}); reading it again", .{@errorName(err)});
            break :failed false;
        };
        store.release(device, prompt, ok);
        if (!ok) return 0;
        self.goOnFrom(@intCast(n), drafted);
        log.info("Prompt cache: {d} tokens are back, {d} of them from system memory, in {d:.1} ms", .{ n, saved, milliseconds(&timer) });
        return n;
    }

    fn loadPrompt(self: *ForwardInkling, store: *Prompts, prompt: *Prompts.Prompt) !void {
        try store.bringBack(.{ .fwd = self }, prompt);
        try self.movePromptState(&prompt.state, false);
    }

    /// The device holds the state after `n` tokens of the text that follows.
    fn goOnFrom(self: *ForwardInkling, n: u32, drafted: bool) void {
        self.next_position = n;
        self.own_rows = n;
        if (drafted) self.draft.?.position = n;
    }

    /// Make the state after `tokens`, which the device holds, the current
    /// prompt's checkpoint. Without memory for it the prompt has none.
    fn keepState(self: *ForwardInkling, tokens: []const u32) void {
        // Its memory serves again. The rows before it stay as they are.
        const last = self.checkpoint;
        self.checkpoint = null;
        if (last) |c| self.allocator.free(c.tokens);
        const state = self.savePromptState(if (last) |c| c.state.memory else null) catch |err| {
            log.warn("Prompt checkpoint unavailable ({s}); continuing without reuse", .{@errorName(err)});
            return;
        };
        const own = self.allocator.dupe(u32, tokens) catch {
            var memory = state.memory;
            return buffer.freeBuffer(&memory);
        };
        self.checkpoint = .{ .tokens = own, .state = state };
    }

    /// Keep the beginning `tokens`, up to which the prompt was read, for others
    /// that start with it.
    fn sharePrompt(self: *ForwardInkling, tokens: []const u32) void {
        const store = &self.prompts.?;
        const state = self.savePromptState(null) catch return;
        store.addShared(.{ .fwd = self }, tokens, state) catch return;
        log.info("Prompt cache: kept the {d} tokens this prompt begins with, as another did", .{tokens.len});
    }

    /// Copy the device's state to `into`, which held one, or to new memory.
    fn savePromptState(self: *ForwardInkling, into: ?Buffer) !PromptState {
        const state = PromptState{
            .memory = into orelse prompt_memory.alloc(self.ctx, self.promptStateBytes()) orelse return error.OutOfMemory,
            .drafted = self.draft_active and self.draft.?.position == self.next_position,
        };
        errdefer {
            var memory = state.memory;
            buffer.freeBuffer(&memory);
        }
        try self.movePromptState(&state, true);
        return state;
    }

    /// Another text takes the caches: the current prompt goes to the store, or
    /// is forgotten.
    fn setAsidePrompt(self: *ForwardInkling) void {
        self.own_rows = 0;
        const store = if (self.prompts) |*store| store else return self.dropCheckpoint();
        const device = PromptDevice{ .fwd = self };
        const c = self.checkpoint orelse return store.forgetCurrent(device);
        self.checkpoint = null;
        store.setAside(device, c.tokens, c.state) catch |err|
            log.debug("Prompt cache: a prompt was not kept ({s})", .{@errorName(err)});
    }

    fn dropCheckpoint(self: *ForwardInkling) void {
        if (self.checkpoint) |*c| {
            c.state.deinit(.{ .fwd = self });
            self.allocator.free(c.tokens);
        }
        self.checkpoint = null;
    }

    /// The current text is about to write cache rows up to `end`: none of them
    /// may stay the only copy of a prompt set aside.
    fn claimRows(self: *ForwardInkling, end: u32) void {
        if (end <= self.own_rows) return;
        const store = if (self.prompts) |*store| store else return;
        const reach = @min(self.max_ctx, std.mem.alignForward(u32, end, prompt_store.segment_rows));
        const from = self.own_rows;
        const before = store.copied;
        self.own_rows = reach;
        var timer: ?host_io.Timer = host_io.Timer.start() catch null;
        store.protect(.{ .fwd = self }, from, reach);
        if (store.copied > before) log.info("Prompt cache: copied the rows of {d} tokens to system memory in {d:.1} ms; it holds {d} MiB", .{ store.copied - before, milliseconds(&timer), store.held >> 20 });
    }

    /// The K and V caches with a row for every position of the context: the
    /// global visits', then the drafter's.
    const WholeCaches = struct {
        fwd: *const ForwardInkling,
        next_visit: usize = 0,
        next_draft: usize = 0,

        fn next(self: *WholeCaches) ?[2]*const Buffer {
            const fwd = self.fwd;
            while (self.next_visit < fwd.visits.len) {
                const visit = &fwd.visits[self.next_visit];
                self.next_visit += 1;
                if (!fwd.d.sliding[fwd.d.physicalLayer(visit.index)]) return .{ &visit.k, &visit.v };
            }
            const draft = if (fwd.draft) |*draft| draft else return null;
            while (self.next_draft < draft.cache.len) {
                const cache = &draft.cache[self.next_draft];
                self.next_draft += 1;
                if (cache.window == 0) return .{ &cache.k, &cache.v };
            }
            return null;
        }
    };

    /// Memory that a piece of a prompt set aside takes (movePromptRows).
    fn promptPieceBytes(self: *const ForwardInkling) usize {
        var caches = WholeCaches{ .fwd = self };
        var row: usize = 0;
        while (caches.next()) |pair| for (pair) |cache| {
            row += cache.size / self.max_ctx;
        };
        return std.mem.alignForward(usize, prompt_store.segment_rows * row, buffer.map_page);
    }

    /// Copy rows [first, first + count) of the whole-context caches, all in one
    /// piece, to `piece` or back.
    fn movePromptRows(self: *ForwardInkling, piece: *const Buffer, first: u32, count: u32, save: bool) !void {
        const rows = prompt_store.segment_rows;
        var move = try Move.begin(self, piece, save);
        var caches = WholeCaches{ .fwd = self };
        while (caches.next()) |pair| for (pair) |cache| {
            const row = cache.size / self.max_ctx;
            try move.copy(cache, first * row, move.at + first % rows * row, count * row);
            move.at += rows * row;
        };
        try move.finish();
    }

    /// Memory for the state after a prompt's tokens (movePromptState).
    fn promptStateBytes(self: *const ForwardInkling) usize {
        var bytes: usize = 0;
        for (self.visits) |*visit| {
            bytes += visit.convolution.size;
            if (self.d.sliding[self.d.physicalLayer(visit.index)]) bytes += visit.k.size + visit.v.size;
        }
        if (self.draft) |*draft| for (&draft.cache) |*cache| if (cache.window != 0) {
            bytes += cache.k.size + cache.v.size;
        };
        return bytes;
    }

    /// Copy what PromptState holds between the device and its memory.
    fn movePromptState(self: *ForwardInkling, state: *const PromptState, save: bool) !void {
        var move = try Move.begin(self, &state.memory, save);
        for (self.visits) |*visit| {
            try move.whole(&visit.convolution);
            if (self.d.sliding[self.d.physicalLayer(visit.index)]) for ([2]*const Buffer{ &visit.k, &visit.v }) |ring| try move.whole(ring);
        }
        if (state.drafted) for (&self.draft.?.cache) |*cache| if (cache.window != 0) for ([2]*const Buffer{ &cache.k, &cache.v }) |ring| try move.whole(ring);
        try move.finish();
    }

    /// Copies between device buffers and one piece of system memory, by
    /// kernels: HIP's own do not take it.
    const Move = struct {
        fwd: *ForwardInkling,
        cmd: command.CudaCommand,
        host: *const Buffer,
        save: bool,
        /// Where the next buffer goes in `host`.
        at: usize = 0,

        fn begin(fwd: *ForwardInkling, host: *const Buffer, save: bool) !Move {
            return .{ .fwd = fwd, .cmd = try command.beginCommand(fwd.ctx), .host = host, .save = save };
        }

        fn whole(self: *Move, device: *const Buffer) !void {
            try self.copy(device, 0, self.at, device.size);
            self.at += device.size;
        }

        /// `size` bytes from byte `from` of `device` to byte `to` of the system
        /// memory, or back.
        fn copy(self: *Move, device: *const Buffer, from: usize, to: usize, size: usize) !void {
            var near = try buffer.aliasBuffer(device, from, size);
            defer buffer.freeBuffer(&near);
            var far = try buffer.aliasBuffer(self.host, to, size);
            defer buffer.freeBuffer(&far);
            self.fwd.copy(&self.cmd, if (self.save) &near else &far, if (self.save) &far else &near, @intCast(size / @sizeOf(f32)), .ordered);
        }

        fn finish(self: *Move) !void {
            if (shim.rocm_commit_and_wait_checked(self.cmd.handle) == 0) return error.InklingDispatchFailed;
        }
    };

    pub fn prefillStep(self: *ForwardInkling, id: u32, position: u32) !void {
        _ = try self.runChunk(&.{id}, position, false);
    }

    pub fn decodeStep(self: *ForwardInkling, id: u32, position: u32, run_layers: bool) !u32 {
        if (!run_layers) return error.InklingRequiresFullStep;
        return self.runChunk(&.{id}, position, true);
    }

    /// The LM head's output for the last position a prefill or decode step
    /// sampled, before the soft cap that the argmax kernels apply (the
    /// scorers apply it, as for the other native forward passes). A
    /// verification batch writes its rows elsewhere and leaves this alone.
    /// Fills `out[0..vocab]`, as the other native passes' readLogits do; the
    /// scorers (kl_eval, teacher_force) pass a row of exactly `d.vocab`.
    pub fn readLogits(self: *const ForwardInkling, out: []f32) void {
        buffer.download(self.ctx, &self.scratch.logits, std.mem.sliceAsBytes(out[0..@min(out.len, self.d.vocab)]));
    }

    fn verifyBatch(self: *ForwardInkling, ids: []const u32, pos: u32, predictions: []u32) !void {
        if (ids.len < 2 or ids.len > verify_rows or ids.len != predictions.len) return error.InvalidVerificationBatch;
        const state = &self.verification.?;
        if (state.pending_rows != 0) return error.UncommittedVerificationBatch;
        self.verifying = true;
        defer self.verifying = false;
        try self.executeInput(ids, pos, true);
        buffer.download(self.ctx, &state.next, std.mem.sliceAsBytes(predictions));
        state.pending_rows = @intCast(ids.len);
    }

    fn commitVerification(self: *ForwardInkling, committed: u32) !void {
        const d = self.d;
        const state = &self.verification.?;
        const verified = state.pending_rows;
        if (committed == 0 or committed > verified) return error.InvalidCommittedPrefix;
        const start = self.next_position - verified;
        if (committed < verified) {
            const channels = convolutionChannels(d);
            var cmd = try command.beginCommand(self.ctx);
            for (self.visits) |*cache| self.dispatch(&cmd, .inkling_restore_conv, .{ groups(channels, threads), 1, 1 }, &.{
                &cache.convolution, &state.convolution,
            }, RestoreConv{
                .channels = channels,
                .history_rows = d.taps - 1,
                .offset = cache.index * traceStride(d),
                .committed = committed,
            });
            if (shim.rocm_commit_and_wait_checked(cmd.handle) == 0) {
                state.pending_rows = 0;
                self.next_position = 0;
                return error.InklingDispatchFailed;
            }
            // Attention masks the rejected positions. The sliding KV rings
            // reserve enough extra rows for a full chunk before they wrap.
            self.next_position -= verified - committed;
        }
        state.pending_rows = 0;
        if (self.draft_active) try self.draft.?.inject(start, committed);
    }

    /// Whether a launch waits for all earlier ones, or may run alongside those
    /// since the last ordered one, with which it shares no written memory.
    const Order = enum { ordered, alongside };

    fn dispatch(self: *const ForwardInkling, cmd: *command.CudaCommand, kernel: Kernel, grid: [3]u32, args: []const *const Buffer, params: anytype) void {
        self.launch(cmd, .ordered, kernel, grid, threads, args, params);
    }

    fn launch(self: *const ForwardInkling, cmd: *command.CudaCommand, order: Order, kernel: Kernel, grid: [3]u32, block: u32, args: []const *const Buffer, params: anytype) void {
        const pipe = &self.pipes[@backingInt(kernel)];
        switch (order) {
            .ordered => cmd.dispatch(pipe, grid, .{ block, 1, 1 }, args, &params, @sizeOf(@TypeOf(params)), 0),
            .alongside => cmd.dispatchUnordered(pipe, grid, .{ block, 1, 1 }, args, &params, @sizeOf(@TypeOf(params)), 0),
        }
    }

    /// The graph cache entry for this chunk, or null to record it directly.
    /// The recording reads the token and position from device memory, so only
    /// the row count, the verification mode and the tile budget select one.
    /// A larger tile budget adds empty attention tiles, which the merge skips
    /// exactly.
    fn graphSlot(self: *ForwardInkling, count: u32, bucket: usize, sample: bool) ?*?*shim.CudaGraph {
        if (!self.use_graphs or !sample) return null;
        if (!self.draft_active) return if (count == 1) &self.graphs[bucket] else null;
        if (!self.draft_graph) return null;
        if (self.verifying) return &self.verify_graphs[@backingInt(self.verification.?.mode)][count - 2][bucket];
        return if (count == 1) &self.draft_graphs[bucket] else null;
    }

    fn runChunk(self: *ForwardInkling, ids: []const u32, position: u32, sample: bool) !u32 {
        try self.executeInput(ids, position, sample);
        if (!sample) return 0;
        var next_id = self.d.vocab;
        buffer.download(self.ctx, &self.scratch.next, std.mem.asBytes(&next_id));
        if (next_id >= self.d.vocab) return error.InvalidInklingOutput;
        return next_id;
    }

    fn executeInput(self: *ForwardInkling, ids: []const u32, position: u32, sample: bool) !void {
        if (self.verification) |v| if (v.pending_rows != 0) return error.UncommittedVerificationBatch;
        if (ids.len == 0 or ids.len > self.prefill_batch or position >= self.max_ctx or ids.len > self.max_ctx - position)
            return error.InvalidInklingBatch;
        if (position != 0 and position != self.next_position) return error.NonContiguousInklingPosition;
        for (ids) |id| if (id >= self.d.vocab) return error.InvalidInklingToken;

        const count: u32 = @intCast(ids.len);
        // A text that starts over takes the caches from the one before it.
        if (position == 0) self.setAsidePrompt();
        self.claimRows(position + count);
        var input: [max_prefill_batch + 1]u32 = undefined;
        input[0] = position;
        @memcpy(input[1..][0..count], ids);
        buffer.upload(self.ctx, &self.scratch.tokens, std.mem.sliceAsBytes(input[0 .. count + 1]));
        self.executeChunk(count, position, groups(position + count, attn_tile), sample) catch |err| {
            self.next_position = 0;
            return err;
        };
        self.next_position = position + count;
        if (self.draft_active and !self.verifying) try self.draft.?.inject(position, count);
    }

    fn executeChunk(self: *ForwardInkling, count: u32, position: u32, tiles: u32, sample: bool) !void {
        if (self.graphSlot(count, std.math.log2_int_ceil(u32, tiles), sample)) |cached| {
            // The graph reads the token and position from device memory. Cache
            // power-of-two tile budgets so replay also works across requests.
            if (cached.*) |graph| {
                if (shim.rocm_graph_replay(self.ctx, graph) != 0) return;
                self.use_graphs = false;
                return error.InklingDispatchFailed;
            }
            if (shim.cuda_graph_create()) |graph| {
                var kept = false;
                defer if (!kept) shim.cuda_graph_free(graph);
                var cmd = try command.beginCommand(self.ctx);
                if (shim.cuda_graph_begin(self.ctx) != 0) {
                    self.recordChunk(&cmd, count, position, inkling.graphTiles(tiles, self.max_ctx), sample);
                    const status = shim.rocm_graph_end_recorded(self.ctx, graph, cmd.handle);
                    if (status == 1) {
                        cached.* = graph;
                        kept = true;
                        return;
                    }
                    if (status < 0) {
                        self.use_graphs = false;
                        return error.InklingDispatchFailed;
                    }
                } else {
                    cmd.releaseCompleted();
                }
            }
            self.use_graphs = false;
        }
        var cmd = try command.beginCommand(self.ctx);
        self.recordChunk(&cmd, count, position, tiles, sample);
        if (shim.rocm_commit_and_wait_checked(cmd.handle) == 0) return error.InklingDispatchFailed;
    }

    fn recordChunk(self: *const ForwardInkling, cmd: *command.CudaCommand, count: u32, position: u32, tiles: u32, sample: bool) void {
        const d = self.d;
        const s = &self.scratch;
        self.dispatch(cmd, .inkling_embed, .{ groups(d.hidden, threads), count, 1 }, &.{ &self.embed.gpu_buffer, &s.tokens, &s.cur }, Embed{
            .hidden = d.hidden,
            .kind = @backingInt(self.embed.info.type_),
        });
        self.norm(cmd, &s.cur, self.embed_norm, &s.cur, count, 0, .ordered);

        var active: Depth = .{};
        var prelude: Depth = .{};
        var bank: Depth = .{};
        const core_span = d.core_end - d.core_start;
        const core_visits = d.passes * core_span;
        for (self.visits, 0..) |*cache, index| {
            const visit: u32 = @intCast(index);
            const physical = d.physicalLayer(visit);
            const in_core = visit >= d.core_start and visit < d.core_start + core_visits;
            const uses_message = in_core and visit >= d.core_start + core_span;

            if (visit == d.core_start) {
                prelude = active;
                self.copy(cmd, &s.cur, &s.prelude, count * d.hidden, .ordered);
            } else if (uses_message and physical == d.core_start) {
                bank = .{};
                for (active.slice()[prelude.len + 1 ..]) |block_id| bank.append(block_id);
                self.copy(cmd, &s.cur, &s.previous_pass, count * d.hidden, .ordered);
                self.copy(cmd, &s.prelude, &s.cur, count * d.hidden, .ordered);
                active = prelude;
            }
            if (self.draft_active) self.draft.?.capture(cmd, &s.cur, count, visit);
            const layer = &self.layers[physical];
            if (uses_message) {
                self.mix(cmd, &s.previous_pass, layer.loop.?.query, .{ .raw = &s.messages }, bank, count, 4, 0, .ordered);
            }

            const at_block_start = physical % d.block_size == 0;
            const local = d.sliding[physical];
            self.attention(cmd, layer, cache, active, local, uses_message, at_block_start, position, tiles, count);
            if (at_block_start) {
                const id = visit / d.block_size;
                self.norm(cmd, &s.cur, null, &s.saved, count, id * self.prefill_batch, .alongside);
                active.append(id);
            }
            self.ffn(cmd, layer, cache, active, uses_message, count);
        }

        if (self.draft_active) {
            self.mix(cmd, &s.cur, self.output_query, .{ .normalized_inputs = @splat(self.output_norm) }, active, count, 1, 0, .ordered);
            self.draft.?.capture(cmd, &self.in[0], count, d.visitCount());
        }
        if (sample) {
            const verify = if (self.verifying) &self.verification.? else null;
            const rows = if (verify != null) count else 1;
            const logits = if (verify) |v| &v.logits else &s.logits;
            const candidates = if (verify) |v| &v.candidates else &s.candidates;
            const next = if (verify) |v| &v.next else &s.next;
            // DSpark already captured these normalized target rows when the
            // head evaluates the entire chunk.
            if (!self.draft_active or rows != count) {
                self.mix(cmd, &s.cur, self.output_query, .{ .normalized_inputs = @splat(self.output_norm) }, active, rows, 1, count - rows, .ordered);
            }
            if (self.output.info.type_ == .q6_k) {
                const shared = verify != null and verify.?.mode != .rowwise;
                const head_rows = shared and self.head_rows;
                const kernel: Kernel = if (head_rows) switch (rows) {
                    2 => .inkling_q6_rows_verify_2,
                    3 => .inkling_q6_rows_verify_3,
                    4 => .inkling_q6_rows_verify_4,
                    5 => .inkling_q6_rows_verify_5,
                    6 => .inkling_q6_rows_verify_6,
                    7 => .inkling_q6_rows_verify_7,
                    8 => .inkling_q6_rows_verify_8,
                    else => unreachable,
                } else if (shared) switch (rows) {
                    2 => .inkling_verify_q6_2,
                    3 => .inkling_verify_q6_3,
                    4 => .inkling_verify_q6_4,
                    5 => .inkling_verify_q6_5,
                    6 => .inkling_verify_q6_6,
                    7 => .inkling_verify_q6_7,
                    8 => .inkling_verify_q6_8,
                    else => unreachable,
                } else .dmmv_q6k_fast;
                const grid: [3]u32 = if (head_rows) .{ groups(d.vocab, 4), 1, 1 } else .{ d.vocab, if (shared) 1 else rows, 1 };
                self.dispatch(cmd, kernel, grid, &.{ &self.output.gpu_buffer, &self.in[0], logits }, Dmmv{ .rows = d.vocab, .cols = d.hidden });
            } else {
                self.matrix(cmd, self.output, &self.in[0], logits, d.vocab, rows, 0, false, 0);
            }
            const arg = Argmax{ .vocab = d.vocab, .partials = logit_partials, .cap = d.logit_cap };
            self.dispatch(cmd, .inkling_argmax_partial, .{ logit_partials, rows, 1 }, &.{ logits, candidates }, arg);
            self.dispatch(cmd, .inkling_argmax, .{ 1, rows, 1 }, &.{ candidates, next }, arg);
        }
    }

    fn matrix(self: *const ForwardInkling, cmd: *command.CudaCommand, w: Weight, x: *const Buffer, y: *const Buffer, rows: u32, count: u32, routes: u32, per_route: bool, tile: u32) void {
        const s = &self.scratch;
        const params = Matrix{
            .rows = rows,
            .cols = @intCast(w.info.dims[0]),
            .kind = @backingInt(w.info.type_),
            .routes = routes,
            .per_route = @intFromBool(per_route),
            .blocked = @intFromBool(self.blocked_experts and routes != 0),
        };
        const bindings = [_]*const Buffer{ &w.gpu_buffer, x, &s.route_ids, y };
        if ((count == 1 or self.verifying) and routes == 0 and w.info.type_ == .f32 and params.cols % 4 == 0) {
            self.dispatch(cmd, .inkling_f32_decode, .{ groups(rows, 2), count, 1 }, &.{ &w.gpu_buffer, x, y }, params);
            return;
        }
        const panel = if (self.whole_chunks != null) count else prefill_panel;
        if (self.use_q8 and count >= 8 and routes == 0 and w.info.type_ == .f32 and
            shim.rocm_try_sgemm(self.ctx, rows, params.cols, count, panel, w.gpu_buffer.handle, x.handle, y.handle) != 0)
            return;

        const use_wmma = tile == 16 or tile == 64 or (routes == 0 and self.useMatrixTiles(count));
        if (self.use_q8 and w.info.type_ == .q4_0 and (count == 1 or use_wmma or params.blocked != 0 or self.verifying)) {
            self.packQ8(cmd, x, &s.q8, params.cols, if (per_route) count * routes else count, .ordered);
            self.packedQ4(cmd, w, &s.q8, y, params, count, use_wmma, .ordered);
        } else if (tile == 4) {
            const tiles = expertGroups(count, routes, self.d.experts, 4);
            self.dispatch(cmd, .inkling_experts4, .{ groups(rows, 4), tiles, 1 }, &.{
                &w.gpu_buffer, x, &s.expert_order, &s.expert_groups, y,
            }, params);
        } else if (routes == 0 and count % 4 == 0) {
            self.dispatch(cmd, .inkling_matvec4, .{ groups(rows, 4), count / 4, 1 }, &bindings, params);
        } else {
            self.dispatch(cmd, .inkling_matvec, .{ groups(rows, 4), count * @max(routes, 1), 1 }, &bindings, params);
        }
    }

    fn packQ8(self: *const ForwardInkling, cmd: *command.CudaCommand, x: *const Buffer, q8: *const Buffer, cols: u32, count: u32, order: Order) void {
        self.launch(cmd, order, .inkling_quantize, .{ groups(cols, threads), count, 1 }, threads, &.{ x, q8 }, Quantize{ .cols = cols });
    }

    fn packedQ4(self: *const ForwardInkling, cmd: *command.CudaCommand, w: Weight, q8: *const Buffer, y: *const Buffer, p: Matrix, count: u32, use_wmma: bool, order: Order) void {
        const s = &self.scratch;
        if (self.verifying and self.verification.?.mode == .grouped) {
            const tiles = if (p.routes == 0) groups(count, 4) else expertGroups(count, p.routes, self.d.experts, 4);
            self.dispatch(cmd, .inkling_q4_0_q8_shared4, .{ groups(p.rows, 4), tiles, 1 }, &.{
                &w.gpu_buffer, q8, &s.expert_order, &s.expert_groups, y,
            }, MatrixTile{ .rows = p.rows, .cols = p.cols, .count = count, .routes = p.routes, .per_route = p.per_route, .blocked = p.blocked });
            return;
        }
        if (!use_wmma) {
            self.launch(cmd, order, .inkling_q4_0_q8, .{ groups(p.rows, 4), count * @max(p.routes, 1), 1 }, threads, &.{
                &w.gpu_buffer, q8, &s.route_ids, y,
            }, p);
        } else {
            const columns: u32 = if (self.wideTiles(count, p.routes)) 64 else 16;
            const tiles = if (p.routes == 0) groups(count, columns) else expertGroups(count, p.routes, self.d.experts, columns);
            var params = MatrixTile{ .rows = p.rows, .cols = p.cols, .count = count, .routes = p.routes, .per_route = p.per_route, .blocked = p.blocked };
            const bindings = [_]*const Buffer{ &w.gpu_buffer, q8, &s.expert_order, &s.expert_groups, y };
            if (columns == 64 and self.q4_panels and p.rows % 16 == 0 and p.cols % 128 == 0) {
                const parts: u32 = @intCast(@as(u64, tiles) * p.rows * p.cols / part_weights + 1);
                const share = groups(tiles, parts);
                while (params.first_tile < tiles) : (params.first_tile += share) {
                    self.launch(cmd, if (params.first_tile == 0) order else .alongside, .inkling_q4_0_panel, .{
                        groups(p.rows, panel_rows), @min(share, tiles - params.first_tile), 1,
                    }, panel_threads, &bindings, params);
                }
                return;
            }
            self.launch(cmd, order, if (columns == 64) .inkling_q4_0_wmma4 else .inkling_q4_0_wmma, .{ groups(p.rows, 32), tiles, 1 }, threads, &bindings, params);
        }
    }

    fn project(self: *const ForwardInkling, cmd: *command.CudaCommand, w: Weight, x: *const Buffer, y: *const Buffer, count: u32) void {
        self.matrix(cmd, w, x, y, @intCast(w.info.dims[1]), count, 0, false, 0);
    }

    fn projectSharedInput(self: *const ForwardInkling, cmd: *command.CudaCommand, input: usize, projects: []const Projection, count: u32) void {
        if (self.projectSharedQ4(cmd, input, &.{projects}, count)) return;

        const x = &self.in[input];
        const q8 = &self.scratch.q8;
        var prepared = false;
        for (projects) |p| {
            if (self.use_q8 and (count == 1 or count >= 8 or self.verifying) and p.weight.info.type_ == .q4_0) {
                if (!prepared) self.packQ8(cmd, x, q8, self.d.hidden, count, .ordered);
                self.packedQ4(cmd, p.weight, q8, p.out, denseQ4(p.weight), count, self.useMatrixTiles(count), if (prepared) .alongside else .ordered);
                prepared = true;
            } else {
                self.project(cmd, p.weight, x, p.out, count);
            }
        }
    }

    /// Every input's products. A prompt's inputs are packed side by side
    /// first, so that no product waits for another input.
    fn projectInputs(self: *const ForwardInkling, cmd: *command.CudaCommand, input_groups: []const []const Projection, count: u32) void {
        if (self.projectSharedQ4(cmd, 0, input_groups, count)) return;
        var apart = self.use_q8 and !self.verifying and self.useMatrixTiles(count);
        for (input_groups) |projects| for (projects) |p| {
            apart = apart and p.weight.info.type_ == .q4_0;
        };
        if (!apart) {
            for (input_groups, 0..) |projects, input| self.projectSharedInput(cmd, input, projects, count);
            return;
        }
        var order: Order = .ordered;
        for (input_groups, 0..) |_, input| {
            self.packQ8(cmd, &self.in[input], &self.packs[input], self.d.hidden, count, order);
            order = .alongside;
        }
        order = .ordered;
        for (input_groups, 0..) |projects, input| for (projects) |p| {
            self.packedQ4(cmd, p.weight, &self.packs[input], p.out, denseQ4(p.weight), count, true, order);
            order = .alongside;
        };
    }

    fn projectSharedQ4(self: *const ForwardInkling, cmd: *command.CudaCommand, first_input: usize, input_groups: []const []const Projection, count: u32) bool {
        const grouped = self.verifying and self.verification.?.mode == .grouped;
        if (!self.use_q8 or (!grouped and (count != 1 or self.verifying))) return false;

        var params: SharedQ4 = std.mem.zeroes(SharedQ4);
        params.cols = self.d.hidden;
        params.tokens = count;
        const input_blocks = count * (params.cols / 32);
        if (input_groups.len * input_blocks * q8_block_bytes > self.scratch.q8.size) return false;

        var end_group: u32 = 0;
        for (input_groups, 0..) |projects, input_index| {
            for (projects) |projection| {
                const info = projection.weight.info;
                if (info.type_ != .q4_0 or info.dims[0] != params.cols or params.count == params.regions.len) return false;
                const rows: u32 = @intCast(info.dims[1]);
                end_group += groups(rows, 4);
                params.regions[params.count] = .{
                    .weights = projection.weight.gpu_buffer.devicePtr(),
                    .output = projection.out.devicePtr(),
                    .rows = rows,
                    .end_group = end_group,
                    .input_block_offset = @as(u32, @intCast(input_index)) * input_blocks,
                };
                params.count += 1;
            }
        }
        if (params.count < 2) return false;

        if (input_groups.len == 1) {
            self.packQ8(cmd, &self.in[first_input], &self.scratch.q8, params.cols, count, .ordered);
        } else {
            self.dispatch(cmd, .inkling_quantize_inputs, .{ groups(params.cols, threads), count, @intCast(input_groups.len) }, &.{
                &self.scratch.inputs, &self.scratch.q8,
            }, QuantizeInputs{ .cols = params.cols, .tokens = count, .stride = self.prefill_batch * self.d.hidden, .first_input = @intCast(first_input) });
        }
        const kernel: Kernel = if (grouped) .inkling_q4_verify_shared_input else .inkling_q4_shared_input;
        self.dispatch(cmd, kernel, .{ end_group, if (grouped) groups(count, 4) else 1, 1 }, &.{&self.scratch.q8}, params);
        return true;
    }

    fn norm(self: *const ForwardInkling, cmd: *command.CudaCommand, x: *const Buffer, w: ?Weight, y: *const Buffer, count: u32, offset: u32, order: Order) void {
        self.launch(cmd, order, .inkling_norm, .{ count, 1, 1 }, threads, &.{ x, if (w) |weight| &weight.gpu_buffer else x, y }, Norm{
            .width = self.d.hidden,
            .offset = offset,
            .eps = if (w != null) self.d.eps else 1e-6,
            .weighted = @intFromBool(w != null),
        });
    }

    fn copy(self: *const ForwardInkling, cmd: *command.CudaCommand, x: *const Buffer, y: *const Buffer, len: u32, order: Order) void {
        self.launch(cmd, order, .inkling_copy, .{ groups(len, threads), 1, 1 }, threads, &.{ x, y }, Count{ .n = len });
    }

    fn mix(self: *const ForwardInkling, cmd: *command.CudaCommand, cur: *const Buffer, query: Weight, target: MixOutput, depth: Depth, count: u32, queries: u32, first_token: u32, order: Order) void {
        var params = Mix{
            .hidden = self.d.hidden,
            .capacity = self.prefill_batch,
            .first_token = first_token,
            .blocks = depth.len,
            .block_ids = @splat(0),
        };
        @memcpy(params.block_ids[0..depth.len], depth.slice());
        const grid: [3]u32 = .{ count, queries, 1 };
        const out = switch (target) {
            .raw => |out| out,
            .normalized_inputs => |weights| blk: {
                const inputs = &self.scratch.inputs;
                if (self.d.hidden == mini_width) {
                    self.launch(cmd, order, .inkling_mix_norm, grid, threads, &.{
                        cur,                    &self.scratch.saved,    &query.gpu_buffer,      inputs,
                        &weights[0].gpu_buffer, &weights[1].gpu_buffer, &weights[2].gpu_buffer,
                    }, MixNorm{ .mix = params, .eps = self.d.eps });
                    return;
                }
                break :blk inputs;
            },
        };
        self.launch(cmd, order, .inkling_mix, grid, threads, &.{ cur, &self.scratch.saved, &query.gpu_buffer, out }, params);
        if (target == .normalized_inputs) {
            for (target.normalized_inputs[0..queries], 0..) |weight, index| {
                const input = &self.in[index];
                self.norm(cmd, input, weight, input, count, 0, if (index == 0) .ordered else .alongside);
            }
        }
    }

    fn control(self: *const ForwardInkling, cmd: *command.CudaCommand, weights: Controller, x: *const Buffer, index: usize, count: u32, order: Order) void {
        const s = &self.scratch;
        const msg = &self.messages[index];
        self.launch(cmd, order, .inkling_pair_norm, .{ count, 2, 1 }, threads, &.{ x, msg, &s.paired }, PairNorm{ .hidden = self.d.hidden });
        self.project(cmd, weights.down, &s.paired, &s.rank, count);
        if ((count == 1 or self.verifying) and weights.gain.info.type_ == .f32 and weights.forget.info.type_ == .f32) {
            self.dispatch(cmd, .inkling_control_rows, .{ groups(self.d.hidden, 4), count, 1 }, &.{
                x, msg, &s.rank, &weights.gain.gpu_buffer, &weights.forget.gpu_buffer,
            }, ControlRows{ .width = self.d.hidden, .rank = self.d.gate_rank });
            return;
        }
        self.project(cmd, weights.gain, &s.rank, &s.gain, count);
        self.project(cmd, weights.forget, &s.rank, &s.forget, count);
        const elems = count * self.d.hidden;
        self.dispatch(cmd, .inkling_control, .{ groups(elems, threads), 1, 1 }, &.{ x, msg, &s.gain, &s.forget }, Count{ .n = elems });
    }

    fn controlAttentionInputs(self: *const ForwardInkling, cmd: *command.CudaCommand, layer: *const Layer, count: u32) bool {
        if (self.d.hidden != mini_width or (count != 1 and !self.verifying) or count > self.prefill_batch / 3)
            return false;
        const controls = layer.loop.?.controls[0..3];
        for (controls) |weights| {
            if (weights.down.info.type_ != .f32 or weights.gain.info.type_ != .f32 or weights.forget.info.type_ != .f32)
                return false;
        }

        const s = &self.scratch;
        const p = AttentionControls{
            .rank = self.d.gate_rank,
            .count = count,
            .stride = self.prefill_batch * self.d.hidden,
            .eps = self.d.eps,
        };
        // The active Q, K and V rows fit together in the existing pair and rank
        // buffers. Bulk prefill keeps its original matrix multiplication path.
        self.dispatch(cmd, .inkling_attention_pair_norm, .{ count, 2, 3 }, &.{
            &s.inputs, &s.messages, &s.paired,
        }, p);
        self.dispatch(cmd, .inkling_attention_control_down, .{ groups(p.rank, 2), count, 3 }, &.{
            &s.paired,                    &s.rank,                      &controls[0].down.gpu_buffer,
            &controls[1].down.gpu_buffer, &controls[2].down.gpu_buffer,
        }, p);
        self.dispatch(cmd, .inkling_attention_control_rows, .{ groups(self.d.hidden, 4), count, 3 }, &.{
            &s.inputs,                      &s.messages,                    &s.rank,
            &controls[0].gain.gpu_buffer,   &controls[1].gain.gpu_buffer,   &controls[2].gain.gpu_buffer,
            &controls[0].forget.gpu_buffer, &controls[1].forget.gpu_buffer, &controls[2].forget.gpu_buffer,
        }, p);
        self.dispatch(cmd, .inkling_attention_control_norm, .{ count, 1, 3 }, &.{
            &s.inputs,                        &layer.input_norms[0].gpu_buffer,
            &layer.input_norms[1].gpu_buffer, &layer.input_norms[2].gpu_buffer,
        }, p);
        return true;
    }

    fn conv(self: *const ForwardInkling, cmd: *command.CudaCommand, cache: *const Cache, x: *const Buffer, w: Weight, dynamic: ?*const Buffer, residual: ?*const Buffer, y: *const Buffer, offset: u32, count: u32, order: Order) void {
        const taps = self.d.taps;
        const n: u32 = @intCast(w.info.dims[1]);
        const trace = if (self.verifying) &self.verification.?.convolution else &cache.convolution;
        const parallel = !self.verifying and count >= 32 and n % threads == 0 and taps == 4;
        const kernel: Kernel = if (parallel) .inkling_conv_prefill else .inkling_conv;
        self.launch(cmd, order, kernel, .{ groups(n, threads), if (parallel) groups(count, conv_rows) else 1, 1 }, threads, &.{
            x, &w.gpu_buffer, dynamic orelse x, &cache.convolution, residual orelse x, y, &self.scratch.tokens, trace,
        }, Conv{
            .channels = n,
            .taps = taps,
            .count = count,
            .history_offset = offset,
            .dynamic_head_dim = if (dynamic != null) self.d.head_dim else 0,
            .residual = @intFromBool(residual != null),
            .trace_offset = cache.index * traceStride(self.d) + offset,
            .trace_stride = if (self.verifying) convolutionChannels(self.d) else 0,
            .scale = convolutionScale(taps, dynamic != null),
        });
    }

    /// Tiles to launch inkling_attention_far for, out of `tiles`: those whose
    /// keys all lie at least `relative_extent` tokens before a prompt panel's
    /// first row, at `position`. Global visits' caches hold the whole context,
    /// so a tile is in one piece. A decode step or a verification launches its
    /// whole budget, because its graph replays at later positions; the blocks
    /// find out for themselves. Too few to be worth a launch count as none.
    fn farTiles(self: *const ForwardInkling, tiles: u32, replayed: bool, position: u32) u32 {
        if (replayed) return if (tiles < 64) 0 else tiles;
        const far = inkling.farTiles(position, self.d.relative_extent);
        return if (far < 4) 0 else far;
    }

    fn attention(self: *const ForwardInkling, cmd: *command.CudaCommand, l: *const Layer, cache: *const Cache, depth: Depth, local: bool, with_message: bool, block_start: bool, position: u32, tile_budget: u32, count: u32) void {
        const d = self.d;
        const s = &self.scratch;
        const kv = d.kv_heads * d.head_dim;
        const queries: u32 = if (local) 1 else 3;
        if (l.attn_query) |query| {
            const target: MixOutput = if (with_message) .{ .raw = &s.inputs } else .{ .normalized_inputs = l.input_norms };
            // The messages, mixed just before, take nothing from this visit.
            self.mix(cmd, &s.cur, query, target, depth, count, queries, 0, if (with_message) .alongside else .ordered);
        } else {
            self.copy(cmd, &s.cur, &self.in[0], count * d.hidden, .ordered);
            if (!local) {
                self.copy(cmd, &s.cur, &self.in[1], count * d.hidden, .alongside);
                self.copy(cmd, &s.cur, &self.in[2], count * d.hidden, .alongside);
            }
        }
        if (local and with_message) {
            self.copy(cmd, &self.in[0], &self.in[1], count * d.hidden, .ordered);
            self.copy(cmd, &self.in[0], &self.in[2], count * d.hidden, .alongside);
        }
        const distinct = !local or with_message;
        const grouped_controls = with_message and self.controlAttentionInputs(cmd, l, count);
        if (!grouped_controls and (with_message or l.attn_query == null)) {
            for (0..if (distinct) @as(usize, 3) else 1) |i| {
                // Each input has a row buffer of its own.
                const order: Order = if (i == 0) .ordered else .alongside;
                if (with_message) self.control(cmd, l.loop.?.controls[i], &self.in[i], i, count, order);
                self.norm(cmd, &self.in[i], l.input_norms[i], &self.in[i], count, 0, if (with_message) .ordered else order);
            }
        }
        const query = [_]Projection{
            .{ .weight = l.q, .out = &s.q },
            .{ .weight = l.relative, .out = &s.relative },
            .{ .weight = l.sink, .out = &s.sink },
            .{ .weight = l.gate, .out = &s.gate },
        };
        const key_projection: Projection = .{ .weight = l.k, .out = &s.k_raw };
        const value_projection: Projection = .{ .weight = l.v, .out = &s.v_raw };
        if (distinct) {
            const key = [_]Projection{ key_projection, .{ .weight = l.k_conv_proj orelse l.k, .out = &s.k_taps } };
            const value = [_]Projection{ value_projection, .{ .weight = l.v_conv_proj orelse l.v, .out = &s.v_taps } };
            const projection_count = if (local) @as(usize, 1) else 2;
            self.projectInputs(cmd, &.{ &query, key[0..projection_count], value[0..projection_count] }, count);
        } else {
            const all = query ++ [_]Projection{ key_projection, value_projection };
            self.projectInputs(cmd, &.{&all}, count);
        }
        self.finishAttentionInputs(cmd, l, cache, local, count);
        var params = Attention{
            .dim = d.head_dim,
            .heads = d.heads,
            .kv_heads = d.kv_heads,
            .capacity = cache.capacity,
            .window = if (local) d.window else 0,
            .rel_dim = d.relative_dim,
            .rel_extent = if (local) d.window else d.relative_extent,
            .tiles = 0,
        };
        // Consume one panel before storing the next panel's keys and values.
        // This keeps both the sliding cache and the partials sized for 64 rows.
        var first: u32 = 0;
        var merging = false;
        const whole = self.whole_chunks != null and !self.verifying and count >= 16 and position % prefill_panel == 0;
        const stored = whole and local;
        if (whole) {
            self.chunkAttention(cmd, cache, local, position, count);
            first = count;
        }
        while (first < count) {
            const rows = @min(prefill_panel, count - first);
            // Decode steps and verifications keep the budget they were
            // recorded with, because executeChunk replays their graphs at
            // every position of a bucket (inkling.graphTiles); a prompt panel
            // spans the tiles up to its own last row (inkling.panelTiles).
            const budget = inkling.panelTiles(tile_budget, count == 1 or self.verifying, position + first + rows);
            const tiles = if (local) @min(budget, groups(d.window, attn_tile)) else budget;
            params.tiles = tiles;
            // The last panel's merge reads neither keys nor values.
            if (count != 1) self.launch(cmd, if (merging) .alongside else .ordered, .inkling_kv, .{ d.kv_heads, rows, 1 }, threads, &.{ &s.k, &s.v, &cache.k, &cache.v, &s.tokens }, KvWrite{
                .dim = d.head_dim,
                .heads = d.kv_heads,
                .capacity = cache.capacity,
                .clip = d.qk_clip,
                .eps = d.eps,
                .first_row = first,
            });
            params.first_row = first;
            params.rows = rows;
            const replayed = count == 1 or self.verifying;
            const full = d.head_dim == 128 and d.relative_dim == 16;
            const lanes = self.attention_lanes and !replayed and full;
            // Two kernels read a tile once for eight rows and the three heads
            // of a K/V head: one takes the keys far before the panel, the other
            // all others. A single tile is its own result, without a merge.
            const shared = self.attention_shared and full and d.kv_heads == 8 and d.heads == 24 and tiles > 1;
            const far = if (local or !shared) 0 else self.farTiles(tiles, replayed, position + first);
            params.split = @intFromBool(replayed and far != 0);
            // Decode's few rows stay one launch, whose blocks turn back early.
            const part = if (replayed) far else part_far_tiles;
            params.first_tile = 0;
            while (params.first_tile < far) : (params.first_tile += part) {
                self.launch(cmd, if (params.first_tile == 0) .ordered else .alongside, .inkling_attention_far, .{
                    d.kv_heads, groups(rows, 8), @min(far - params.first_tile, part),
                }, threads, &.{ &s.q, &cache.k, &cache.v, &s.attn_partial, &s.tokens }, params);
            }
            params.first_tile = if (replayed) 0 else far;
            if (shared) {
                self.launch(cmd, if (far == 0) .ordered else .alongside, .inkling_attention_near, .{ d.kv_heads, groups(rows, 8), tiles - params.first_tile }, threads, &.{
                    &s.q, &s.relative, &l.rel_bias.gpu_buffer, &cache.k, &cache.v, &s.attn_partial, &s.tokens,
                }, params);
            } else self.dispatch(cmd, if (lanes) .inkling_attention_lanes else .inkling_attention, .{ d.heads, rows, tiles - params.first_tile }, &.{
                &s.q,            &s.relative, &l.rel_bias.gpu_buffer, &cache.k, &cache.v,
                &s.attn_partial, &s.tokens,   &s.sink,                &s.gate,  &s.attention,
            }, params);
            const long = shared and tiles > 32 and tiles <= 4096;
            merging = tiles > 1;
            if (merging) self.dispatch(cmd, if (long) .inkling_attention_merge_long else .inkling_attention_merge, .{ d.heads, rows, 1 }, &.{
                &s.attn_partial, &s.sink, &s.gate, &s.attention,
            }, params);
            first += rows;
        }
        self.project(cmd, l.output, &s.attention, &s.attn_raw, count);
        if (stored) self.storeRing(cmd, cache, count);
        self.conv(cmd, cache, &s.attn_raw, l.attn_post, null, if (block_start) null else &s.cur, &s.attn_hidden, 2 * kv, count, .ordered);
    }

    /// Every row of a prompt chunk in two launches: the keys at least 1,024
    /// tokens before each panel of 64 rows, then the others and the rest of the
    /// softmax. A sliding visit's ring gets the chunk's keys and values last
    /// (storeRing), because they replace some that its first rows still see.
    fn chunkAttention(self: *const ForwardInkling, cmd: *command.CudaCommand, cache: *const Cache, local: bool, position: u32, count: u32) void {
        const d = self.d;
        const s = &self.scratch;
        const whole = &self.whole_chunks.?;
        const panels = groups(count, prefill_panel);
        self.dispatch(cmd, .inkling_kv, .{ d.kv_heads, count, 1 }, &.{
            &s.k, &s.v, if (local) &whole.keys else &cache.k, if (local) &whole.values else &cache.v, &s.tokens,
        }, KvWrite{
            .dim = d.head_dim,
            .heads = d.kv_heads,
            .capacity = if (local) 0 else cache.capacity,
            .clip = d.qk_clip,
            .eps = d.eps,
            .first_row = 0,
        });
        // Fewer rows go to more blocks, each with a share of the far keys, so
        // that the card stays busy.
        const slots: u32 = if (local or position + (panels - 1) * prefill_panel <= d.relative_extent)
            0
        else if (count > 512) 1 else if (count > 128) 2 else 4;
        if (slots != 0) self.launch(cmd, .ordered, .inkling_attention_far_chunk, .{ d.kv_heads, panels, slots }, chunk_threads, &.{
            &s.q, &cache.k, &cache.v, &whole.partial,
        }, FarChunk{ .heads = d.heads, .position = position, .rows = count, .slots = slots });
        self.launch(cmd, .ordered, .inkling_attention_near_chunk, .{ d.kv_heads, panels, 1 }, chunk_threads, &.{
            &s.q,          &s.relative,    &whole.offsets[d.physicalLayer(cache.index)], &cache.k, &cache.v,     &whole.keys,
            &whole.values, &whole.partial, &s.sink,                                      &s.gate,  &s.attention,
        }, NearChunk{ .heads = d.heads, .position = position, .rows = count, .capacity = cache.capacity, .sliding = @intFromBool(local), .slots = slots });
    }

    /// Runs alongside the attention's output projection, which reads neither
    /// the ring nor the chunk's keys and values.
    fn storeRing(self: *const ForwardInkling, cmd: *command.CudaCommand, cache: *const Cache, count: u32) void {
        const whole = &self.whole_chunks.?;
        self.launch(cmd, .alongside, .inkling_ring_store, .{ count, 1, 1 }, threads, &.{
            &whole.keys, &whole.values, &cache.k, &cache.v, &self.scratch.tokens,
        }, Count{ .n = cache.capacity });
    }

    fn finishAttentionInputs(self: *const ForwardInkling, cmd: *command.CudaCommand, l: *const Layer, cache: *const Cache, local: bool, count: u32) void {
        const d = self.d;
        const s = &self.scratch;
        const alpha = if (local) 0 else d.scale_alpha;
        if (count == 1) {
            self.dispatch(cmd, .inkling_qkv_decode, .{ 2 * d.heads + d.kv_heads, 1, 1 }, &.{
                &s.q,                 &s.relative,          &l.q_clip.gpu_buffer, &l.rel_clip.gpu_buffer, &s.k_raw,           &s.v_raw,
                &l.k_conv.gpu_buffer, &l.v_conv.gpu_buffer, &s.k_taps,            &s.v_taps,              &cache.convolution, &cache.k,
                &cache.v,             &s.tokens,
            }, DecodeKv{
                .dim = d.head_dim,
                .heads = d.heads,
                .kv_heads = d.kv_heads,
                .rel_dim = d.relative_dim,
                .taps = d.taps,
                .scale_floor = d.scale_floor,
                .capacity = cache.capacity,
                .dynamic = @intFromBool(!local),
                .q_clip = d.qk_clip,
                .rel_clip = d.relative_clip,
                .alpha = alpha,
                .eps = d.eps,
                .conv_scale = convolutionScale(d.taps, !local),
            });
            return;
        }
        self.conv(cmd, cache, &s.k_raw, l.k_conv, if (local) null else &s.k_taps, null, &s.k, 0, count, .ordered);
        self.conv(cmd, cache, &s.v_raw, l.v_conv, if (local) null else &s.v_taps, null, &s.v, d.kv_heads * d.head_dim, count, .alongside);
        self.launch(cmd, .alongside, .inkling_clip, .{ d.heads, count, 1 }, threads, &.{ &s.q, &l.q_clip.gpu_buffer, &s.tokens }, Clip{
            .dim = d.head_dim,
            .heads = d.heads,
            .scale_floor = d.scale_floor,
            .limit = d.qk_clip,
            .alpha = alpha,
        });
        self.launch(cmd, .alongside, .inkling_clip, .{ d.heads, count, 1 }, threads, &.{ &s.relative, &l.rel_clip.gpu_buffer, &s.tokens }, Clip{
            .dim = d.relative_dim,
            .heads = d.heads,
            .scale_floor = d.scale_floor,
            .limit = d.relative_clip,
            .alpha = alpha,
        });
    }

    fn ffn(self: *const ForwardInkling, cmd: *command.CudaCommand, l: *const Layer, cache: *const Cache, depth: Depth, with_message: bool, count: u32) void {
        const d = self.d;
        const s = &self.scratch;
        const target: MixOutput = if (with_message) .{ .raw = &s.inputs } else .{ .normalized_inputs = @splat(l.ffn_norm) };
        self.mix(cmd, &s.attn_hidden, l.ffn_query, target, depth, count, 1, 0, .ordered);
        if (with_message) {
            self.control(cmd, l.loop.?.controls[3], &self.in[0], 3, count, .ordered);
            self.norm(cmd, &self.in[0], l.ffn_norm, &self.in[0], count, 0, .ordered);
        }
        self.project(cmd, l.router, &self.in[0], &s.route_logits, count);
        self.dispatch(cmd, .inkling_route, .{ count, 1, 1 }, &.{
            &s.route_logits, if (l.router_bias) |bias| &bias.gpu_buffer else &s.route_logits, &s.route_ids, &s.route_weights,
        }, Route{
            .experts = d.experts,
            .active = d.active,
            .biased = @intFromBool(l.router_bias != null),
            .scale = d.router_scale,
        });
        const tile: u32 = if (self.verifying and self.verification.?.mode == .grouped)
            4
        else if (!self.useMatrixTiles(count))
            0
        else if (self.use_q8 and l.gate_up.info.type_ == .q4_0 and l.down.info.type_ == .q4_0)
            (if (self.wideTiles(count, d.active)) @as(u32, 64) else 16)
        else
            4;
        if (tile != 0) {
            const tiles = expertGroups(count, d.active, d.experts, tile);
            const kernel: Kernel = switch (tile) {
                64 => .build_expert_order_padded_scan,
                16 => .build_expert_order_padded_16_scan,
                else => .build_expert_order_padded_4,
            };
            self.launch(cmd, .ordered, kernel, .{ 1, 1, 1 }, if (tile == 4) threads else order_threads, &.{
                &s.route_ids, &s.expert_order, &s.expert_groups,
            }, ExpertOrder{
                .count = count,
                .used = d.active,
                .experts = d.experts,
                .stride = d.active,
                .padded = tiles * tile,
            });
        }
        const blocked = @intFromBool(self.blocked_experts);
        const q4_0 = @backingInt(gguf.GGMLType.q4_0);
        if (tile >= 16) {
            // The order of the experts' rows can be found meanwhile.
            self.packQ8(cmd, &self.in[0], &s.q8, d.hidden, count, .alongside);
            self.packedQ4(cmd, l.gate_up, &s.q8, &s.gate_up, .{
                .rows = 2 * d.expert_width,
                .cols = d.hidden,
                .kind = q4_0,
                .routes = d.active,
                .per_route = 0,
                .blocked = blocked,
            }, count, true, .ordered);
        } else self.matrix(cmd, l.gate_up, &self.in[0], &s.gate_up, 2 * d.expert_width, count, d.active, false, tile);
        const activation = Situ{
            .width = d.expert_width,
            .beta = d.situ_beta,
            .linear_beta = d.situ_linear_beta,
        };
        const activation_grid = .{ groups(d.expert_width, threads), count * d.active, @as(u32, 1) };
        // Wherever the down projection packs its input to Q8 (as matrix()
        // does), pack the activation as it is computed: the same blocks.
        const packed_down = count == 1 or self.verifying or (self.situ_q8 and (tile >= 16 or self.blocked_experts));
        if (packed_down and self.use_q8 and l.down.info.type_ == .q4_0) {
            self.dispatch(cmd, .inkling_situ_q8, activation_grid, &.{ &s.gate_up, &s.q8 }, activation);
            self.packedQ4(cmd, l.down, &s.q8, &s.expert_result, .{
                .rows = d.hidden,
                .cols = d.expert_width,
                .kind = q4_0,
                .routes = d.active,
                .per_route = 1,
                .blocked = blocked,
            }, count, tile >= 16, .ordered);
        } else {
            self.dispatch(cmd, .inkling_situ, activation_grid, &.{ &s.gate_up, &s.expert_hidden }, activation);
            self.matrix(cmd, l.down, &s.expert_hidden, &s.expert_result, d.hidden, count, d.active, true, tile);
        }
        const combine = Combine{ .hidden = d.hidden, .active = d.active };
        const offset = 2 * d.kv_heads * d.head_dim + d.hidden;
        if (count == 1) {
            self.dispatch(cmd, .inkling_combine_conv, .{ groups(d.hidden, threads), 1, 1 }, &.{
                &s.expert_result, &s.route_weights, &l.ffn_post.gpu_buffer, &cache.convolution,
                &s.attn_hidden,   &s.cur,           &s.tokens,
            }, CombineConv{ .combine = combine, .taps = d.taps, .offset = offset, .scale = convolutionScale(d.taps, false) });
            return;
        }
        self.dispatch(cmd, .inkling_combine, .{ groups(d.hidden, threads), count, 1 }, &.{
            &s.expert_result, &s.route_weights, &s.ffn_raw,
        }, combine);
        self.conv(cmd, cache, &s.ffn_raw, l.ffn_post, null, &s.attn_hidden, &s.cur, offset, count, .ordered);
    }

    fn wideTiles(self: *const ForwardInkling, count: u32, routes: u32) bool {
        const least = if (routes == 0) self.wide_dense_rows else self.wide_expert_rows;
        return !self.verifying and least != 0 and count >= least;
    }

    fn useMatrixTiles(self: *const ForwardInkling, count: u32) bool {
        return if (self.verifying) self.verification.?.mode == .wmma else count >= 8;
    }
};

fn convolutionChannels(d: Layout) u32 {
    return 2 * (d.kv_heads * d.head_dim + d.hidden);
}

fn traceStride(d: Layout) u32 {
    return convolutionChannels(d) * (d.taps - 1 + verify_rows);
}

fn convolutionScale(taps: u32, dynamic: bool) f32 {
    return 1.0 / @sqrt(@as(f32, @floatFromInt((if (dynamic) taps * 2 else taps) + 1)));
}

fn rowsSetting(name: [:0]const u8, default: u32) u32 {
    const value = host_io.getenv(name) orelse return default;
    return std.fmt.parseInt(u32, value, 10) catch {
        log.err("{s}={s} is not a row count; using {d}", .{ name, value, default });
        return default;
    };
}

/// ZINC_INKLING_PREFILL_BATCH: prompt rows per chunk, a multiple of 64 up to
/// max_prefill_batch. 64 restores the 64-row schedule.
fn prefillBatchSetting() !u32 {
    const value = host_io.getenv("ZINC_INKLING_PREFILL_BATCH") orelse return default_prefill_batch;
    const rows = std.fmt.parseInt(u32, value, 10) catch return error.InvalidInklingPrefillBatch;
    if (rows < prefill_panel or rows > max_prefill_batch or rows % prefill_panel != 0) {
        log.err("ZINC_INKLING_PREFILL_BATCH must be a multiple of {d} from {d} to {d}", .{ prefill_panel, prefill_panel, max_prefill_batch });
        return error.InvalidInklingPrefillBatch;
    }
    return rows;
}

fn milliseconds(timer: *?host_io.Timer) f64 {
    return if (timer.*) |*t| @as(f64, @floatFromInt(t.read())) / std.time.ns_per_ms else 0;
}

fn tuningEnabled(name: [:0]const u8) bool {
    return std.mem.eql(u8, host_io.getenv(name) orelse "1", "1");
}

fn groups(n: u32, width: u32) u32 {
    return (n + width - 1) / width;
}

fn denseQ4(w: Weight) Matrix {
    return .{
        .rows = @intCast(w.info.dims[1]),
        .cols = @intCast(w.info.dims[0]),
        .kind = @backingInt(gguf.GGMLType.q4_0),
        .routes = 0,
        .per_route = 0,
    };
}

fn expertGroups(count: u32, active: u32, experts: u32, tile: u32) u32 {
    const routes = count * active;
    return (routes + (tile - 1) * @min(routes, experts)) / tile;
}
