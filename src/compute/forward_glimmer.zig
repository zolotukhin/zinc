//! ROCm inference for Muse Glimmer 1.5 with its 4-bit weights packed for RDNA4.
//! @section Inference Runtime
//!
//! The file's superblocks have one scale and one minimum for 256 weights, so
//! they repack without loss into panels for the integer matrix instruction.
//! Every input of a product is rounded to 8 bits with a scale for the same 256
//! values. A pass takes up to 256 rows and streams each layer's weights once:
//! 16 rows cost as much as one, 64 a tenth more. A row's result does not
//! depend on the rows beside it (glimmer.cu), so a prompt in any chunks, a
//! token at a time, several texts together and a tree of drafts all give the
//! same bits.
const std = @import("std");
const host_io = @import("host_io");
const loader = @import("../model/loader_cuda.zig");
const pipeline = @import("../cuda/pipeline.zig");
const buffer = @import("../cuda/buffer.zig");
const command = @import("../cuda/command.zig");
const shim = @import("../cuda/c.zig").shim;
const plan = @import("glimmer_rows.zig");

const log = std.log.scoped(.forward_glimmer);
const Buffer = buffer.CudaBuffer;
const Token = plan.Token;
const source = @embedFile("../shaders/cuda/glimmer.cu");
/// This engine's module in the context (rocm_create_pipeline).
const kernel_module = 1;

const width = 6656;
const inner = 19968;
const heads = 32;
const kv_heads = 2;
const head_dim = 128;
const attn_width = heads * head_dim;
const n_layers = 52;
const max_rows = plan.max_rows;
/// Rows of a pass whose next tokens are wanted.
const max_heads = plan.max_tree;
/// Matrix rows of a panel, and panels of a launch group.
const panel_rows = 16;
const group_panels = 8;
/// Bytes of a cache block: keys and values of 16 positions of a K/V head.
const block_bytes = 8192;
const partial_bytes = 8448;
/// The global layers' spans load whole strides of four blocks.
const spare_blocks = 4;

const Kernel = enum {
    glimmer_embed,
    glimmer_norm,
    glimmer_front_t1,
    glimmer_front_t2,
    glimmer_front_t4,
    glimmer_attention,
    glimmer_finish,
    glimmer_product_t1,
    glimmer_product_t2,
    glimmer_product_t4,
    glimmer_gate_up_t1,
    glimmer_gate_up_t2,
    glimmer_gate_up_t4,
    glimmer_head_t1,
    glimmer_head_t2,
    glimmer_head_t4,
    glimmer_best_token,
    glimmer_commit,
    glimmer_check,
    glimmer_repack,
    glimmer_clear,
};

const EmbedPush = extern struct { eps: f32 };
const NormPush = extern struct { tiles: u32, eps_after: f32, eps: f32, after: u32, first: u32, tap: u32 };
const FrontPush = extern struct { tiles: u32, rows: u32, rope: u32, eps: f32, query_scale: f32, slot_blocks: u32, head_blocks: u32, block_mask: u32 };
const AttentionPush = extern struct { window: u32, slot_blocks: u32, head_blocks: u32, block_mask: u32, spans: u32 };
const FinishPush = extern struct { tiles: u32, spans: u32, kind: u32 };
const ProductPush = extern struct { groups: u32, tiles: u32, rows: u32, stride: u32 };
const HeadPush = extern struct { tiles: u32, rows: u32, vocab: u32, blocks: u32 };
const CommitPush = extern struct { record_rows: u32, slots: u32, window_blocks: u32, context_blocks: u32 };
const RepackPush = extern struct { groups: u32, first_panel: u32, split: u32 };

/// A product's input: 8-bit values, and a scale and a sum for each 256 of them.
const Input = struct {
    values: Buffer = none,
    scales: Buffer = none,

    fn init(ctx: ?*shim.CudaCtx, columns: usize) !Input {
        const groups = columns / 256;
        const tiles = max_rows / 16;
        var self: Input = .{ .values = try buffer.createBuffer(ctx, groups * tiles * 4096) };
        errdefer buffer.freeBuffer(&self.values);
        self.scales = try buffer.createBuffer(ctx, (groups + 1) / 2 * tiles * 256);
        return self;
    }

    fn deinit(self: *Input) void {
        buffer.freeBuffer(&self.values);
        buffer.freeBuffer(&self.scales);
    }
};

const Layer = struct {
    attn_norm: *const Buffer,
    after_attn: *const Buffer,
    ffn_norm: *const Buffer,
    after_ffn: *const Buffer,
    q_norm: *const Buffer,
    k_norm: *const Buffer,
    /// Query, gate, key and value rows, in that order.
    front: Buffer = none,
    out: Buffer = none,
    /// Panels of eight gate rows and the same eight up rows.
    gate_up: Buffer = none,
    down: Buffer = none,
    /// Views of this layer's part of the caches and of the last pass's records.
    cache: Buffer = none,
    record: Buffer = none,
};

const none = Buffer{ .handle = null, .size = 0 };

/// A row's most likely next token, and its logit before the model's scale and
/// soft cap.
pub const Next = extern struct { token: u32, logit: f32 };

pub const ForwardGlimmer = struct {
    allocator: std.mem.Allocator,
    ctx: ?*shim.CudaCtx,
    d: struct { vocab: u32, n_embd: u32 = width, n_layers: u32 = n_layers },
    max_ctx: u32,
    slots: u32,
    eps: f32,
    pipes: [@typeInfo(Kernel).@"enum".field_names.len]pipeline.CudaPipeline = @splat(.{ .handle = null, .max_threads = 0, .shared_mem = 0 }),
    layers: [n_layers]Layer,
    embed: *const Buffer,
    output_norm: *const Buffer,
    head: Buffer = none,
    head_panels: u32,

    /// K/V blocks, [layer of its kind][slot][K/V head][block].
    sliding: Buffer = none,
    global: Buffer = none,
    context_blocks: u32,
    /// Keys and values of a tree's rows, [layer][row][K/V head], and the
    /// blocks they make with what the caches hold, [row][K/V head][2].
    records: Buffer = none,
    tails: Buffer = none,

    hidden: Buffer = none,
    delta: Buffer = none,
    x: Input = .{},
    x_out: Input = .{},
    x_down: Input = .{},
    act: Buffer = none,
    act_done: Buffer = none,
    queries: Buffer = none,
    gates: Buffer = none,
    partials: Buffer = none,
    best: Buffer = none,
    next: Buffer = none,
    logits: Buffer = none,
    /// Cosines and sines of positions 0..1023, and of every 1024th.
    fine: Buffer = none,
    coarse: Buffer = none,

    ids: Buffer = none,
    row_plan: Buffer = none,
    spans: [2]Buffer = @splat(none),
    kept: Buffer = none,
    span_plan: []plan.Span,
    /// Accepted rows of the last pass whose keys and values are not yet in the caches.
    pending: [plan.max_tree]plan.Kept = undefined,
    n_pending: u32 = 0,

    /// Whether ZINC_GLIMMER_PACKED asks for this engine.
    pub fn wanted() bool {
        return std.mem.eql(u8, host_io.getenv("ZINC_GLIMMER_PACKED") orelse "", "1");
    }

    /// Take over `model`'s matrices: each is repacked and its original freed.
    /// error.UnsupportedGlimmer means this engine cannot run the file, and
    /// leaves `model` as it was.
    pub fn init(allocator: std.mem.Allocator, model: *loader.Model, max_ctx: u32, slots: u32) !*ForwardGlimmer {
        const c = model.config;
        if (c.architecture != .muse_glimmer or c.hidden_dim != width or c.intermediate_dim != inner or c.n_layers != n_layers or
            c.n_heads != heads or c.head_dim != head_dim or c.sliding_window_size != plan.window or model.placement.host_embeddings)
            return error.UnsupportedGlimmer;
        if (max_ctx == 0 or slots == 0 or slots > plan.max_tree) return error.InvalidContext;

        const self = try allocator.create(ForwardGlimmer);
        errdefer allocator.destroy(self);
        const span_plan = try allocator.alloc(plan.Span, 2 * plan.max_tasks);
        self.* = .{
            .allocator = allocator,
            .ctx = model.ctx,
            .d = .{ .vocab = c.vocab_size },
            .max_ctx = max_ctx,
            .slots = slots,
            .eps = c.rms_norm_eps,
            .layers = undefined,
            .embed = &(try matrix(model, "token_embd.weight", c.vocab_size, width)).gpu_buffer,
            .output_norm = &(try tensor(model, "output_norm.weight", .f32, &.{width})).gpu_buffer,
            .head_panels = std.mem.alignForward(u32, std.math.divCeil(u32, c.vocab_size, panel_rows) catch unreachable, group_panels),
            .context_blocks = max_ctx / plan.block + 1 + spare_blocks,
            .span_plan = span_plan,
        };
        errdefer self.release();
        for (&self.layers, 0..) |*layer, i| {
            const l: u32 = @intCast(i);
            layer.* = .{
                .attn_norm = &(try layerTensor(model, l, "attn_norm.weight", width)).gpu_buffer,
                .after_attn = &(try layerTensor(model, l, "post_attention_norm.weight", width)).gpu_buffer,
                .ffn_norm = &(try layerTensor(model, l, "ffn_norm.weight", width)).gpu_buffer,
                .after_ffn = &(try layerTensor(model, l, "post_ffw_norm.weight", width)).gpu_buffer,
                .q_norm = &(try layerTensor(model, l, "attn_q_norm.weight", head_dim)).gpu_buffer,
                .k_norm = &(try layerTensor(model, l, "attn_k_norm.weight", head_dim)).gpu_buffer,
            };
        }
        for (@typeInfo(Kernel).@"enum".field_names, &self.pipes) |name, *pipe|
            pipe.* = try pipeline.createModulePipeline(self.ctx, kernel_module, source, name);
        self.next = try buffer.createBuffer(self.ctx, max_heads * @sizeOf(Next));
        try self.checkWeights(model);
        try self.repackWeights(model);
        try self.allocateState();
        log.info("Muse Glimmer 1.5, packed 4-bit weights: {d} context, {d} slot(s), {d} rows a pass", .{ max_ctx, slots, max_rows });
        return self;
    }

    pub fn deinit(self: *ForwardGlimmer) void {
        _ = shim.rocm_direct_launches(self.ctx, 0);
        const allocator = self.allocator;
        self.release();
        allocator.destroy(self);
    }

    fn release(self: *ForwardGlimmer) void {
        for (&self.layers) |*layer| for ([_]*Buffer{ &layer.front, &layer.out, &layer.gate_up, &layer.down, &layer.cache, &layer.record }) |b| buffer.freeBuffer(b);
        for ([_]*Input{ &self.x, &self.x_out, &self.x_down }) |input| input.deinit();
        for ([_]*Buffer{
            &self.head,     &self.sliding, &self.global,   &self.records,  &self.tails,    &self.hidden, &self.delta,  &self.act,
            &self.act_done, &self.queries, &self.gates,    &self.partials, &self.best,     &self.next,   &self.logits, &self.fine,
            &self.coarse,   &self.ids,     &self.row_plan, &self.spans[0], &self.spans[1], &self.kept,
        }) |b| buffer.freeBuffer(b);
        for (&self.pipes) |*pipe| pipeline.freePipeline(pipe);
        self.allocator.free(self.span_plan);
    }

    // ---- weights ------------------------------------------------------------

    fn tensor(model: *loader.Model, name: []const u8, kind: @import("../model/gguf.zig").GGMLType, dims: []const u64) !*loader.LoadedTensor {
        const t = model.tensor_map.get(name) orelse return error.UnsupportedGlimmer;
        if (t.info.type_ != kind or t.gpu_buffer.handle == null) return error.UnsupportedGlimmer;
        for (t.info.dims, 0..) |have, i| if (have != if (i < dims.len) dims[i] else 1) return error.UnsupportedGlimmer;
        return t;
    }

    fn matrix(model: *loader.Model, name: []const u8, rows: u64, columns: u64) !*loader.LoadedTensor {
        return tensor(model, name, .q4_k, &.{ columns, rows });
    }

    fn layerName(buf: []u8, layer: u32, suffix: []const u8) []const u8 {
        return std.fmt.bufPrint(buf, "blk.{d}.{s}", .{ layer, suffix }) catch unreachable;
    }

    fn layerTensor(model: *loader.Model, layer: u32, suffix: []const u8, columns: u64) !*loader.LoadedTensor {
        var buf: [64]u8 = undefined;
        return tensor(model, layerName(&buf, layer, suffix), .f32, &.{columns});
    }

    const Part = struct { suffix: []const u8, rows: u32, columns: u32 };
    const layer_parts = [_]Part{
        .{ .suffix = "attn_q.weight", .rows = attn_width, .columns = width },
        .{ .suffix = "attn_gate.weight", .rows = attn_width, .columns = width },
        .{ .suffix = "attn_k.weight", .rows = kv_heads * head_dim, .columns = width },
        .{ .suffix = "attn_v.weight", .rows = kv_heads * head_dim, .columns = width },
        .{ .suffix = "attn_output.weight", .rows = width, .columns = attn_width },
        .{ .suffix = "ffn_gate.weight", .rows = inner, .columns = width },
        .{ .suffix = "ffn_up.weight", .rows = inner, .columns = width },
        .{ .suffix = "ffn_down.weight", .rows = width, .columns = inner },
    };

    fn layerPart(model: *loader.Model, layer: u32, part: Part) !*loader.LoadedTensor {
        var buf: [64]u8 = undefined;
        return matrix(model, layerName(&buf, layer, part.suffix), part.rows, part.columns);
    }

    /// A panel has room for one scale and one offset for 256 values.
    fn checkWeights(self: *ForwardGlimmer, model: *loader.Model) !void {
        buffer.upload(self.ctx, &self.next, std.mem.asBytes(&@as(u32, 0)));
        var cmd = try command.beginCommand(self.ctx);
        for (0..n_layers) |l| for (layer_parts) |part|
            self.check(&cmd, try layerPart(model, @intCast(l), part), part.rows, part.columns);
        self.check(&cmd, try matrix(model, "output.weight", self.d.vocab, width), self.d.vocab, width);
        try self.finishCommand(&cmd);
        var bad: u32 = 0;
        buffer.download(self.ctx, &self.next, std.mem.asBytes(&bad));
        if (bad != 0) {
            log.info("{d} superblocks have more than one scale: not a file for the packed engine", .{bad});
            return error.UnsupportedGlimmer;
        }
    }

    fn check(self: *ForwardGlimmer, cmd: *command.CudaCommand, t: *const loader.LoadedTensor, rows: u32, columns: u32) void {
        const superblocks = rows * (columns / 256);
        self.launch(cmd, .glimmer_check, .{ groupsOf(superblocks, 4096), 1, 1 }, 256, &.{ &t.gpu_buffer, &self.next }, superblocks);
    }

    fn repackWeights(self: *ForwardGlimmer, model: *loader.Model) !void {
        for (&self.layers, 0..) |*layer, i| {
            const l: u32 = @intCast(i);
            var parts: [layer_parts.len]*loader.LoadedTensor = undefined;
            for (&parts, layer_parts) |*t, part| t.* = try layerPart(model, l, part);
            layer.front = try self.panels(2 * attn_width + 2 * kv_heads * head_dim, width);
            layer.out = try self.panels(width, attn_width);
            layer.gate_up = try self.panels(2 * inner, width);
            layer.down = try self.panels(width, inner);
            var cmd = try command.beginCommand(self.ctx);
            var at: u32 = 0;
            for (parts[0..4], layer_parts[0..4]) |t, part| {
                self.repack(&cmd, &t.gpu_buffer, &t.gpu_buffer, &layer.front, part.rows, width, at, false);
                at += part.rows / panel_rows;
            }
            self.repack(&cmd, &parts[4].gpu_buffer, &parts[4].gpu_buffer, &layer.out, width, attn_width, 0, false);
            self.repack(&cmd, &parts[5].gpu_buffer, &parts[6].gpu_buffer, &layer.gate_up, 2 * inner, width, 0, true);
            self.repack(&cmd, &parts[7].gpu_buffer, &parts[7].gpu_buffer, &layer.down, width, inner, 0, false);
            try self.finishCommand(&cmd);
            for (parts) |t| drop(t);
        }
        const t = try matrix(model, "output.weight", self.d.vocab, width);
        self.head = try self.panels(self.head_panels * panel_rows, width);
        var cmd = try command.beginCommand(self.ctx);
        self.clear(&cmd, &self.head);
        self.repack(&cmd, &t.gpu_buffer, &t.gpu_buffer, &self.head, self.d.vocab, width, 0, false);
        try self.finishCommand(&cmd);
        drop(t);
    }

    fn drop(t: *loader.LoadedTensor) void {
        buffer.freeBuffer(&t.gpu_buffer);
        t.gpu_buffer = none;
    }

    fn panels(self: *ForwardGlimmer, rows: usize, columns: usize) !Buffer {
        return buffer.createBuffer(self.ctx, rows / panel_rows * panelBytes(columns / 256));
    }

    fn panelBytes(groups: usize) usize {
        return (groups + 7) / 8 * 512 + groups * 2048;
    }

    fn repack(self: *ForwardGlimmer, cmd: *command.CudaCommand, a: *const Buffer, b: *const Buffer, to: *const Buffer, rows: u32, columns: u32, first_panel: u32, split: bool) void {
        self.launch(cmd, .glimmer_repack, .{ rows / panel_rows, columns / 256, 1 }, 128, &.{ a, b, to }, RepackPush{
            .groups = columns / 256,
            .first_panel = first_panel,
            .split = @intFromBool(split),
        });
    }

    fn clear(self: *ForwardGlimmer, cmd: *command.CudaCommand, b: *const Buffer) void {
        const bytes: u64 = b.size;
        self.launch(cmd, .glimmer_clear, .{ @intCast(std.math.divCeil(u64, bytes, 65536) catch unreachable), 1, 1 }, 256, &.{b}, bytes);
    }

    // ---- state --------------------------------------------------------------

    fn allocateState(self: *ForwardGlimmer) !void {
        const ctx = self.ctx;
        const f = @sizeOf(f32);
        const sliding_layer: usize = @as(usize, self.slots) * kv_heads * (plan.ring / plan.block) * block_bytes;
        const global_layer: usize = @as(usize, self.slots) * kv_heads * self.context_blocks * block_bytes;
        self.sliding = try buffer.createBuffer(ctx, (n_layers - n_layers / 4) * sliding_layer);
        self.global = try buffer.createBuffer(ctx, n_layers / 4 * global_layer);
        const record: usize = plan.max_tree * kv_heads * 512;
        self.records = try buffer.createBuffer(ctx, n_layers * record);
        self.tails = try buffer.createBuffer(ctx, plan.max_tree * kv_heads * 2 * block_bytes);
        for (&self.layers, 0..) |*layer, l| {
            layer.record = try buffer.aliasBuffer(&self.records, l * record, record);
            layer.cache = if (kindOf(l) == .global)
                try buffer.aliasBuffer(&self.global, l / 4 * global_layer, global_layer)
            else
                try buffer.aliasBuffer(&self.sliding, (l - l / 4) * sliding_layer, sliding_layer);
        }
        self.hidden = try buffer.createBuffer(ctx, max_rows * width * f);
        self.delta = try buffer.createBuffer(ctx, max_rows * width * f);
        self.x = try Input.init(ctx, width);
        self.x_out = try Input.init(ctx, attn_width);
        self.x_down = try Input.init(ctx, inner);
        self.act = try buffer.createBuffer(ctx, max_rows * inner * f);
        self.act_done = try buffer.createBuffer(ctx, inner / 256 * (max_rows / 16) * @sizeOf(u32));
        self.queries = try buffer.createBuffer(ctx, max_rows * kv_heads * 4096);
        self.gates = try buffer.createBuffer(ctx, max_rows * attn_width * f);
        self.partials = try buffer.createBuffer(ctx, max_rows * plan.max_spans * kv_heads * partial_bytes);
        self.best = try buffer.createBuffer(ctx, max_heads * (self.head_panels / group_panels) * 8);
        self.ids = try buffer.createBuffer(ctx, max_rows * @sizeOf(u32));
        self.row_plan = try buffer.createBuffer(ctx, max_rows * @sizeOf(plan.Row));
        for (&self.spans) |*b| b.* = try buffer.createBuffer(ctx, plan.max_tasks * @sizeOf(plan.Span));
        self.kept = try buffer.createBuffer(ctx, plan.max_tree * @sizeOf(plan.Kept));
        try self.makeRotations();
        // Attention multiplies masked positions by zero, so they must hold numbers.
        var cmd = try command.beginCommand(ctx);
        for ([_]*const Buffer{ &self.sliding, &self.global, &self.tails, &self.records, &self.act_done }) |b| self.clear(&cmd, b);
        try self.finishCommand(&cmd);
    }

    /// cos and sin of position x frequency come from two tables by the
    /// addition formula: both are rounded once, however large the position.
    fn makeRotations(self: *ForwardGlimmer) !void {
        const pairs = head_dim / 2;
        const theta: f64 = 500000.0;
        const steps = [2]usize{ 1024, self.max_ctx / 1024 + 1 };
        for (steps, [_]f64{ 1, 1024 }, [_]*Buffer{ &self.fine, &self.coarse }) |count, stride, to| {
            const table = try self.allocator.alloc([2]f32, count * pairs);
            defer self.allocator.free(table);
            for (table, 0..) |*v, i| {
                const frequency = std.math.pow(f64, theta, -@as(f64, @floatFromInt(i % pairs)) / pairs);
                const angle = @as(f64, @floatFromInt(i / pairs)) * stride * frequency;
                v.* = .{ @floatCast(@cos(angle)), @floatCast(@sin(angle)) };
            }
            to.* = try buffer.createBuffer(self.ctx, table.len * 8);
            buffer.upload(self.ctx, to, std.mem.sliceAsBytes(table));
        }
    }

    fn kindOf(layer: usize) plan.Kind {
        return if (layer % 4 == 3) .global else .sliding;
    }

    // ---- passes -------------------------------------------------------------

    fn launch(self: *const ForwardGlimmer, cmd: *command.CudaCommand, kernel: Kernel, grid: [3]u32, threads: u32, buffers: []const *const Buffer, push: anytype) void {
        cmd.dispatch(&self.pipes[@backingInt(kernel)], grid, .{ threads, 1, 1 }, buffers, &push, @sizeOf(@TypeOf(push)), 0);
    }

    /// The kernel of a family for products of 16, 32 or 64 rows a launch group.
    fn wide(comptime family: []const u8, tiles: u32) Kernel {
        return switch (tiles) {
            1 => @field(Kernel, family ++ "_t1"),
            2 => @field(Kernel, family ++ "_t2"),
            else => @field(Kernel, family ++ "_t4"),
        };
    }

    fn finishCommand(self: *ForwardGlimmer, cmd: *command.CudaCommand) !void {
        _ = self;
        const ok = shim.rocm_commit_and_wait_checked(cmd.handle) != 0;
        cmd.handle = null;
        if (!ok) return error.GlimmerDispatchFailed;
    }

    /// Run a pass and give the next tokens of its last `out.len` rows. With
    /// `parents` the rows are a tree of drafts (glimmer_rows.treeRows), whose
    /// keys and values stay out of the caches until `keep` says which are right.
    pub fn step(self: *ForwardGlimmer, tokens: []const Token, parents: ?[]const ?u32, out: []Next) !void {
        const ctx = self.ctx;
        const n: u32 = @intCast(tokens.len);
        if (n == 0 or n > max_rows or out.len > @min(n, max_heads)) return error.InvalidGlimmerPass;
        var ids: [max_rows]u32 = undefined;
        var rows: [max_rows]plan.Row = undefined;
        for (tokens, 0..) |t, i| {
            if (t.id >= self.d.vocab or t.pos >= self.max_ctx or t.slot >= self.slots) return error.InvalidGlimmerToken;
            ids[i] = t.id;
        }
        if (parents) |p| plan.treeRows(tokens, p, rows[0..n]) else for (tokens, rows[0..n]) |t, *row| row.* = plan.plainRow(t);
        _ = shim.rocm_direct_launches(ctx, 1);
        buffer.upload(ctx, &self.ids, std.mem.sliceAsBytes(ids[0..n]));
        buffer.upload(ctx, &self.row_plan, std.mem.sliceAsBytes(rows[0..n]));
        var span_count: [2]u32 = undefined;
        for ([_]plan.Kind{ .sliding, .global }, &span_count) |kind, *count| {
            const spans = plan.planSpans(kind, rows[0..n], self.span_plan);
            count.* = @intCast(spans.len);
            buffer.upload(ctx, &self.spans[@backingInt(kind)], std.mem.sliceAsBytes(spans));
        }
        if (self.n_pending > 0) buffer.upload(ctx, &self.kept, std.mem.sliceAsBytes(self.pending[0..self.n_pending]));

        const t = plan.tiles(n);
        const across = t.count / t.width;
        var cmd = try command.beginCommand(ctx);
        if (self.n_pending > 0) {
            self.launch(&cmd, .glimmer_commit, .{ self.n_pending, n_layers, 1 }, 256, &.{ &self.records, &self.sliding, &self.global, &self.kept }, CommitPush{
                .record_rows = plan.max_tree,
                .slots = self.slots,
                .window_blocks = plan.ring / plan.block,
                .context_blocks = self.context_blocks,
            });
            self.n_pending = 0;
        }
        self.launch(&cmd, .glimmer_embed, .{ n, 1, 1 }, width / 16, &.{ self.embed, &self.ids, &self.hidden }, EmbedPush{ .eps = self.eps });
        for (&self.layers, 0..) |*layer, l| {
            const kind = kindOf(l);
            const head_blocks: u32 = if (kind == .global) self.context_blocks else plan.ring / plan.block;
            const block_mask: u32 = if (kind == .global) std.math.maxInt(u32) else plan.ring / plan.block - 1;
            self.norm(&cmd, if (l > 0) self.layers[l - 1].after_ffn else null, layer.attn_norm, n, t.count, 0);
            self.launch(&cmd, wide("glimmer_front", t.width), .{ across, 2 * heads + 2 * kv_heads, 1 }, 256, &.{
                &layer.front, &self.x.values, &self.x.scales, &self.row_plan, layer.q_norm,  layer.k_norm, &self.fine,
                &self.coarse, &self.queries,  &self.gates,    &layer.cache,   &layer.record, &self.tails,
            }, FrontPush{
                .tiles = t.count,
                .rows = n,
                .rope = @intFromBool(kind == .sliding),
                .eps = self.eps,
                // Scores in powers of two, for the exponential.
                .query_scale = std.math.log2e / @sqrt(@as(f32, head_dim)),
                .slot_blocks = kv_heads * head_blocks,
                .head_blocks = head_blocks,
                .block_mask = block_mask,
            });
            const spans = &self.spans[@backingInt(kind)];
            self.launch(&cmd, .glimmer_attention, .{ span_count[@backingInt(kind)], kv_heads, 1 }, 512, &.{ &self.queries, &layer.cache, &self.tails, &self.row_plan, spans, &self.partials }, AttentionPush{
                .window = if (kind == .sliding) plan.window else 0,
                .slot_blocks = kv_heads * head_blocks,
                .head_blocks = head_blocks,
                .block_mask = block_mask,
                .spans = plan.max_spans,
            });
            self.launch(&cmd, .glimmer_finish, .{ n, 1, 1 }, 512, &.{ &self.partials, &self.gates, &self.row_plan, &self.x_out.values, &self.x_out.scales }, FinishPush{
                .tiles = t.count,
                .spans = plan.max_spans,
                .kind = @backingInt(kind),
            });
            self.product(&cmd, &layer.out, &self.x_out, attn_width, n, t);
            self.norm(&cmd, layer.after_attn, layer.ffn_norm, n, t.count, 0);
            self.launch(&cmd, wide("glimmer_gate_up", t.width), .{ across, 2 * inner / panel_rows / group_panels, 1 }, 256, &.{
                &layer.gate_up, &self.x.values, &self.x.scales, &self.act, &self.x_down.values, &self.x_down.scales, &self.act_done,
            }, ProductPush{ .groups = width / 256, .tiles = t.count, .rows = n, .stride = inner });
            self.product(&cmd, &layer.down, &self.x_down, inner, n, t);
        }
        if (out.len > 0) {
            const count: u32 = @intCast(out.len);
            const h = plan.tiles(count);
            const blocks = self.head_panels / group_panels;
            self.norm(&cmd, self.layers[n_layers - 1].after_ffn, self.output_norm, count, h.count, n - count);
            self.launch(&cmd, wide("glimmer_head", h.width), .{ h.count / h.width, blocks, 1 }, 256, &.{ &self.head, &self.x.values, &self.x.scales, &self.best }, HeadPush{
                .tiles = h.count,
                .rows = count,
                .vocab = self.d.vocab,
                .blocks = blocks,
            });
            self.launch(&cmd, .glimmer_best_token, .{ count, 1, 1 }, 256, &.{ &self.best, &self.next }, blocks);
        }
        try self.finishCommand(&cmd);
        if (out.len == 0) return;
        buffer.download(ctx, &self.next, std.mem.sliceAsBytes(out));
        for (out) |next| if (next.token >= self.d.vocab) return error.InvalidGlimmerOutput;
    }

    /// The right rows of the last tree, from the root down. Their keys and
    /// values go to the caches with the next pass.
    pub fn keep(self: *ForwardGlimmer, tokens: []const Token, rows: []const u32) void {
        for (rows, self.pending[self.n_pending..][0..rows.len]) |row, *kept| kept.* = .{ .row = row, .pos = tokens[row].pos, .slot = tokens[row].slot };
        self.n_pending += @intCast(rows.len);
    }

    /// hidden += norm(delta) x `after`, then norm(hidden) x `before` as the next product's input.
    fn norm(self: *const ForwardGlimmer, cmd: *command.CudaCommand, after: ?*const Buffer, before: *const Buffer, rows: u32, tiles: u32, first: u32) void {
        self.launch(cmd, .glimmer_norm, .{ rows, 1, 1 }, width / 16, &.{ &self.hidden, &self.delta, after orelse before, before, &self.x.values, &self.x.scales, &self.delta }, NormPush{
            .tiles = tiles,
            .eps_after = 1e-8,
            .eps = self.eps,
            .after = @intFromBool(after != null),
            .first = first,
            .tap = 0,
        });
    }

    /// delta = a matrix with `width` rows times `x`.
    fn product(self: *const ForwardGlimmer, cmd: *command.CudaCommand, w: *const Buffer, x: *const Input, columns: u32, rows: u32, t: @TypeOf(plan.tiles(1))) void {
        self.launch(cmd, wide("glimmer_product", t.width), .{ t.count / t.width, width / panel_rows / group_panels, 1 }, 256, &.{ w, &x.values, &x.scales, &self.delta }, ProductPush{
            .groups = columns / 256,
            .tiles = t.count,
            .rows = rows,
            .stride = width,
        });
    }

    // ---- what the command line and the server call ---------------------------

    pub fn decodeStep(self: *ForwardGlimmer, id: u32, pos: u32, run_layers: bool) !u32 {
        if (!run_layers) return error.GlimmerRequiresFullStep;
        var out: [1]Next = undefined;
        try self.step(&.{.{ .id = id, .pos = pos }}, null, &out);
        return out[0].token;
    }

    pub fn prefillStep(self: *ForwardGlimmer, id: u32, pos: u32) !void {
        try self.step(&.{.{ .id = id, .pos = pos }}, null, &.{});
    }

    /// One step of several texts: each row's next token.
    pub fn decodeBatch(self: *ForwardGlimmer, ids: []const u32, positions: []const u32, slots: []const u32, out: []u32) !void {
        if (ids.len == 0 or ids.len > max_heads or positions.len != ids.len or slots.len != ids.len or out.len < ids.len) return error.InvalidGlimmerPass;
        var tokens: [max_heads]Token = undefined;
        for (tokens[0..ids.len], ids, positions, slots) |*t, id, pos, slot| t.* = .{ .id = id, .pos = pos, .slot = slot };
        var found: [max_heads]Next = undefined;
        try self.step(tokens[0..ids.len], null, found[0..ids.len]);
        for (out[0..ids.len], found[0..ids.len]) |*id, next| id.* = next.token;
    }

    pub fn prefillBatched(self: *ForwardGlimmer, ids: []const u32) !u32 {
        return self.prefillBatchedSlot(ids, 0);
    }

    pub fn prefillBatchedSlot(self: *ForwardGlimmer, ids: []const u32, slot: u32) !u32 {
        if (ids.len == 0 or ids.len > self.max_ctx) return error.InvalidGlimmerPass;
        var tokens: [max_rows]Token = undefined;
        var out: [1]Next = undefined;
        var at: usize = 0;
        while (at < ids.len) {
            const count = @min(ids.len - at, max_rows);
            for (tokens[0..count], ids[at..][0..count], at..) |*t, id, pos| t.* = .{ .id = id, .pos = @intCast(pos), .slot = slot };
            at += count;
            try self.step(tokens[0..count], null, if (at == ids.len) &out else out[0..0]);
        }
        return out[0].token;
    }

    pub fn resetSlot(self: *ForwardGlimmer, slot: u32) !void {
        if (slot >= self.slots) return error.InvalidSlot;
        self.n_pending = 0;
    }

    pub fn resetState(self: *ForwardGlimmer) !void {
        self.n_pending = 0;
    }

    /// The head's output for the first row that the last pass had a next token
    /// for, before the model's scale and soft cap (kl_eval.LogitAdjust).
    pub fn readLogits(self: *ForwardGlimmer, out: []f32) void {
        self.computeLogits() catch |err| {
            log.err("Reading logits: {s}", .{@errorName(err)});
            return;
        };
        buffer.download(self.ctx, &self.logits, std.mem.sliceAsBytes(out[0..@min(out.len, self.d.vocab)]));
    }

    fn computeLogits(self: *ForwardGlimmer) !void {
        const stride = self.head_panels * panel_rows;
        if (self.logits.handle == null) self.logits = try buffer.createBuffer(self.ctx, @as(usize, stride) * @sizeOf(f32));
        var cmd = try command.beginCommand(self.ctx);
        self.launch(&cmd, .glimmer_product_t1, .{ 1, self.head_panels / group_panels, 1 }, 256, &.{ &self.head, &self.x.values, &self.x.scales, &self.logits }, ProductPush{
            .groups = width / 256,
            .tiles = 1,
            .rows = 1,
            .stride = stride,
        });
        try self.finishCommand(&cmd);
    }
};

fn groupsOf(n: u32, size: u32) u32 {
    return std.math.divCeil(u32, n, size) catch unreachable;
}
