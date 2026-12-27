//! Muse Glimmer 1.5's block drafter (DFlash2) on ROCm, for the packed engine.
//!
//! A companion GGUF from the model's makers holds five transformer layers that
//! fill in the 15 tokens after the last one in a single pass over 16
//! positions. They attend to the text through keys and values made from the
//! target's residual stream at five depths (`taps`), and give each position 16
//! candidates with a score after each candidate of the position before: a tree
//! of drafts (draft_tree.zig), whose likeliest part the target checks in one
//! pass. The target decides every token, so the drafter's own rounding changes
//! how fast they come, never which.
//! @section Inference Runtime
const std = @import("std");
const host_io = @import("host_io");
const gguf = @import("../model/gguf.zig");
const pipeline = @import("../cuda/pipeline.zig");
const buffer = @import("../cuda/buffer.zig");
const command = @import("../cuda/command.zig");
const shim = @import("../cuda/c.zig").shim;
const plan = @import("glimmer_rows.zig");
const tree = @import("draft_tree.zig");
const engine = @import("forward_glimmer.zig");

const Buffer = buffer.CudaBuffer;
const Input = engine.Input;
const none = Buffer{ .handle = null, .size = 0 };
const f4 = @sizeOf(f32);

const n_layers = 5;
const width = 6656;
const inner = 19968;
const heads = 32;
const kv_heads = 8;
const head_dim = 128;
/// Rows of a layer's two convolutions' weights: two taps for 416 groups of columns each.
const mix_rows = 1664;
const rank = 256;
/// Positions of a draft pass: the last token, then masks.
const block_rows = 16;
/// The layers of the target whose input the drafter reads.
const tap_layers = [n_layers]u32{ 2, 14, 26, 38, 50 };
/// The token that stands for one to propose.
const mask_token = 201818;
/// Positions before its own that a block attends to, and those whose keys and
/// values are kept.
const window = 2032;
const ring = 4096;
/// Pieces a head's keys go through attention in, and bytes of each one's result.
const parts = 16;
const partial_bytes = 8448;
/// Rows of the target's head that a launch group scores, and the best ones it
/// passes on (all 16 candidates come from fewer groups only now and then).
const head_block = engine.panel_rows * engine.group_panels;
const head_best = 2;
/// Texts that one pass drafts for.
pub const max_texts = 8;
/// The last tokens of a prompt that a draft gets to see.
pub const prompt_rows = window + block_rows;

const Kernel = enum {
    glimmer_embed,
    glimmer_norm,
    glimmer_product_t1,
    glimmer_product_t2,
    glimmer_product_t4,
    glimmer_gate_up_t1,
    glimmer_gate_up_t2,
    glimmer_gate_up_t4,
    glimmer_gate_up_wide,
    glimmer_feed_t1,
    glimmer_feed_t2,
    glimmer_feed_t4,
    glimmer_draft_front_t1,
    glimmer_draft_front_t2,
    glimmer_draft_front_t4,
    glimmer_draft_head_t1,
    glimmer_draft_head_t2,
    glimmer_draft_head_t4,
    glimmer_draft_input,
    glimmer_draft_norm,
    glimmer_draft_mix,
    glimmer_draft_attention,
    glimmer_draft_finish,
    glimmer_draft_top,
    glimmer_draft_pairs,
    glimmer_check,
    glimmer_repack,
    glimmer_quantize,
    glimmer_clear,
};

// These must byte-match glimmer.cu.
const GatherPush = extern struct { tiles: u32, tap_rows: u32 };
const DraftNormPush = extern struct { tiles: u32, eps: f32, add: u32 };
const DraftFrontPush = extern struct { tiles: u32, rows: u32, eps: f32, query_scale: f32, layer: u32, slots: u32, head_blocks: u32 = ring / plan.block };
const DraftAttentionPush = extern struct { window: u32 = window, layer: u32, slots: u32, head_blocks: u32 = ring / plan.block };

const Layer = struct {
    attn_norm: Buffer = none,
    ffn_norm: Buffer = none,
    /// Each convolution's own weights, [before or after its block][tap][column].
    attn_base: Buffer = none,
    ffn_base: Buffer = none,
    /// Makes what the text adds to them.
    attn_mix: Buffer = none,
    ffn_mix: Buffer = none,
    out: Buffer = none,
    gate_up: Buffer = none,
    down: Buffer = none,
};

/// What a drafter uses of the engine it drafts for: the token table, the head
/// and the rotations, and buffers that hold nothing between passes.
pub const Shared = struct {
    embed: *const Buffer,
    head: *const Buffer,
    fine: *const Buffer,
    coarse: *const Buffer,
    x_out: *const Input,
    x_down: *const Input,
    act: *const Buffer,
    act_done: *const Buffer,
    partials: *const Buffer,
    launcher: *engine.Launcher,
    /// Whether the token table is in host memory, where this drafter's own go too then.
    tables_on_host: bool,
};

/// A text's last token, which is not in any cache yet, and the first position
/// from which on the drafter has seen all before it.
pub const Text = struct { token: u32, pos: u32, slot: u32, first: u32 };

pub const Drafter = struct {
    allocator: std.mem.Allocator,
    ctx: ?*shim.CudaCtx,
    shared: Shared,
    slots: u32,
    vocab: u32,
    eps: f32 = 1e-5,
    pipes: [@typeInfo(Kernel).@"enum".field_names.len]pipeline.CudaPipeline = @splat(.{ .handle = null, .max_threads = 0, .shared_mem = 0 }),
    layers: [n_layers]Layer = @splat(.{}),
    /// Every layer's query, key and value rows, one layer after another.
    front: Buffer = none,
    q_norms: Buffer = none,
    k_norms: Buffer = none,
    tap_mix: Buffer = none,
    text_norm: Buffer = none,
    out_norm: Buffer = none,
    selector: Buffer = none,
    /// Which token follows which: a BF16 row of `rank` for each.
    before: Buffer = none,
    after: Buffer = none,

    /// The residual stream of the target's last pass, [tap][row][column].
    taps: Buffer = none,
    tap: [n_layers]Buffer = @splat(none),
    text_in: Input = .{},
    text: Buffer = none,
    text_x: Input = .{},
    /// K/V blocks, [layer][slot][K/V head][block].
    cache: Buffer = none,

    ids: Buffer = none,
    places: Buffer = none,
    h: Buffer = none,
    y: Buffer = none,
    x: Buffer = none,
    dyn: Buffer = none,
    xq: Input = .{},
    queries: Buffer = none,
    own: Buffer = none,
    best: Buffer = none,
    top: Buffer = none,
    selected: Buffer = none,
    proposals: Buffer = none,

    /// @param path The companion GGUF; error.UnsupportedDrafter if it is not one for this model.
    pub fn init(allocator: std.mem.Allocator, ctx: ?*shim.CudaCtx, path: []const u8, shared: Shared, vocab: u32, slots: u32) !Drafter {
        const file = try std.Io.Dir.cwd().openFile(host_io.io, path, .{});
        defer file.close(host_io.io);
        const stat = try file.stat(host_io.io);
        const mapped = try std.posix.mmap(null, stat.size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, file.handle, 0);
        defer std.posix.munmap(mapped);
        var g = try gguf.parse(mapped, allocator);
        defer g.deinit();
        try check(&g);

        var self: Drafter = .{ .allocator = allocator, .ctx = ctx, .shared = shared, .slots = slots, .vocab = vocab };
        errdefer self.deinit();
        for (@typeInfo(Kernel).@"enum".field_names, &self.pipes) |name, *pipe|
            pipe.* = try pipeline.createModulePipeline(ctx, engine.kernel_module, engine.source, name);
        self.top = try buffer.createBuffer(ctx, max_texts * block_rows * tree.candidates * 8);
        try self.loadWeights(.{ .g = &g, .mapped = mapped, .drafter = &self });
        try self.createBuffers();
        return self;
    }

    pub fn deinit(self: *Drafter) void {
        for (&self.layers) |*l| inline for (@typeInfo(Layer).@"struct".field_names) |field| buffer.freeBuffer(&@field(l, field));
        for (&self.tap) |*b| buffer.freeBuffer(b);
        inline for (@typeInfo(Drafter).@"struct".field_names) |field| switch (@FieldType(Drafter, field)) {
            Buffer => buffer.freeBuffer(&@field(self, field)),
            Input => @field(self, field).deinit(),
            else => {},
        };
        for (&self.pipes) |*p| pipeline.freePipeline(p);
        self.* = undefined;
    }

    /// About what one takes of the device's memory without its rings and tables,
    /// and the bytes a token has in those.
    pub const weight_bytes = 1_640_000_000;
    pub const table_columns = 2 * rank * 2;

    /// About what loading one takes of the device's memory for `slots` texts, without its tables.
    pub fn deviceBytes(slots: u32) i64 {
        return weight_bytes + @as(i64, slots) * ring_layers * ring_bytes;
    }

    /// Whether the GGUF is the drafter that the kernels are written for.
    fn check(g: *const gguf.GGUFFile) !void {
        const numbers = .{
            .{ "dflash.block_count", n_layers },          .{ "dflash.block_size", block_rows },
            .{ "dflash.embedding_length", width },        .{ "dflash.feed_forward_length", inner },
            .{ "dflash.attention.head_count", heads },    .{ "dflash.attention.head_count_kv", kv_heads },
            .{ "dflash.attention.key_length", head_dim }, .{ "dflash.attention.value_length", head_dim },
            .{ "dflash.conv_kernel_size", 2 },            .{ "dflash.conv_group_size", 16 },
            .{ "dflash.selector_rank", rank },            .{ "dflash.selector_top_k", tree.candidates },
            .{ "dflash.attention.sliding_window", 2048 }, .{ "tokenizer.ggml.mask_token_id", mask_token },
        };
        if (!std.mem.eql(u8, g.getString("general.architecture") orelse "", "dflash")) return error.UnsupportedDrafter;
        inline for (numbers) |n| if ((g.getU32(n[0]) orelse 0) != n[1]) return error.UnsupportedDrafter;
        if ((g.getF32("dflash.rope.freq_base") orelse 0) != engine.rope_base or (g.getBool("dflash.attention.causal") orelse true)) return error.UnsupportedDrafter;
        const layers = g.metadata.get("dflash.target_layers") orelse return error.UnsupportedDrafter;
        if (layers != .array or layers.array.len != n_layers) return error.UnsupportedDrafter;
        for (layers.array, tap_layers) |entry, id| if (entry.asU32() != id) return error.UnsupportedDrafter;
    }

    // ---- weights ------------------------------------------------------------

    const File = struct {
        g: *const gguf.GGUFFile,
        mapped: []const u8,
        drafter: *Drafter,

        fn bytes(self: File, layer: ?usize, name: []const u8, kind: gguf.GGMLType, dims: []const u64) ![]const u8 {
            var scratch: [80]u8 = undefined;
            const key = if (layer) |l| try std.fmt.bufPrint(&scratch, "blk.{d}.{s}", .{ l, name }) else name;
            return @import("qwen4_dflash.zig").tensorBytes(self.g, self.mapped, key, kind, dims);
        }

        fn vector(self: File, layer: ?usize, name: []const u8, dims: []const u64) !Buffer {
            const data = try self.bytes(layer, name, .f32, dims);
            const to = try buffer.createBuffer(self.drafter.ctx, data.len);
            buffer.upload(self.drafter.ctx, &to, data);
            return to;
        }

        /// A 4-bit matrix's rows as the panels from `first` on.
        fn repack(self: File, layer: ?usize, name: []const u8, columns: u32, rows: u32, to: *const Buffer, first: u32, paired: bool) !void {
            try self.repackTwo(layer, .{ name, name }, columns, rows, to, first, .{ .paired = paired });
        }

        const Order = struct { paired: bool = false, split: bool = false };
        fn repackTwo(self: File, layer: ?usize, names: [2][]const u8, columns: u32, rows: u32, to: *const Buffer, first: u32, order: Order) !void {
            const d = self.drafter;
            const groups = columns / 256;
            var from: [2]Buffer = @splat(none);
            defer for (&from) |*b| buffer.freeBuffer(b);
            for (&from, names, 0..) |*b, name, i| {
                if (i == 1 and !order.split) break;
                const data = try self.bytes(layer, name, .q4_k, &.{ columns, rows });
                b.* = try buffer.uploadMmap(d.ctx, data.ptr, data.len);
            }
            const second = if (order.split) &from[1] else &from[0];
            buffer.upload(d.ctx, &d.top, std.mem.asBytes(&@as(u32, 0)));
            var cmd = try command.beginCommand(d.ctx);
            for ([_]*const Buffer{ &from[0], second }) |b|
                d.launchAlone(&cmd, .glimmer_check, .{ divCeil(rows * groups, 4096), 1, 1 }, 256, &.{ b, &d.top }, engine.CheckPush{ .superblocks = rows * groups, .rounded = 1 });
            const both: u32 = if (order.split) 2 else 1;
            d.launchAlone(&cmd, .glimmer_repack, .{ both * rows / engine.panel_rows, groups, 1 }, 128, &.{ &from[0], second, to }, engine.RepackPush{
                .groups = groups,
                .first_panel = first,
                .split = @intFromBool(order.split),
                .paired = @intFromBool(order.paired),
            });
            try engine.finishCommand(&cmd);
            var bad: u32 = 0;
            buffer.download(d.ctx, &d.top, std.mem.asBytes(&bad));
            if (bad != 0) return error.UnsupportedDrafter;
        }

        /// A BF16 matrix in 4 bits.
        fn quantize(self: File, layer: ?usize, name: []const u8, columns: u32, rows: u32) !Buffer {
            const d = self.drafter;
            const data = try self.bytes(layer, name, .bf16, &.{ columns, rows });
            var from = try buffer.uploadMmap(d.ctx, data.ptr, data.len);
            defer buffer.freeBuffer(&from);
            var to = try engine.panels(d.ctx, rows, columns);
            errdefer buffer.freeBuffer(&to);
            var cmd = try command.beginCommand(d.ctx);
            d.launchAlone(&cmd, .glimmer_quantize, .{ rows / engine.panel_rows, columns / 256, 1 }, 256, &.{ &from, &to }, columns / 256);
            try engine.finishCommand(&cmd);
            return to;
        }

        /// All layers' norms of a head's queries or keys, in the order that `paired` rows have.
        fn headNorms(self: File, name: []const u8) !Buffer {
            var all: [n_layers][head_dim]f32 = undefined;
            for (&all, 0..) |*to, l| {
                const data = try self.bytes(l, name, .f32, &.{head_dim});
                for (to, 0..) |*v, i| {
                    const at = i / 2 + (i % 2) * (head_dim / 2);
                    v.* = @bitCast(std.mem.readInt(u32, data[at * 4 ..][0..4], .little));
                }
            }
            const to = try buffer.createBuffer(self.drafter.ctx, @sizeOf(@TypeOf(all)));
            buffer.upload(self.drafter.ctx, &to, std.mem.asBytes(&all));
            return to;
        }
    };

    fn loadWeights(self: *Drafter, file: File) !void {
        const attn = heads * head_dim;
        const kv = kv_heads * head_dim;
        self.front = try engine.panels(self.ctx, n_layers * (attn + 2 * kv), width);
        self.q_norms = try file.headNorms("attn_q_norm.weight");
        self.k_norms = try file.headNorms("attn_k_norm.weight");
        for (&self.layers, 0..) |*l, i| {
            const first: u32 = @intCast(i * (attn + 2 * kv) / engine.panel_rows);
            try file.repack(i, "attn_q.weight", width, attn, &self.front, first, true);
            try file.repack(i, "attn_k.weight", width, kv, &self.front, first + attn / engine.panel_rows, true);
            try file.repack(i, "attn_v.weight", width, kv, &self.front, first + (attn + kv) / engine.panel_rows, false);
            l.attn_norm = try file.vector(i, "attn_norm.weight", &.{width});
            l.ffn_norm = try file.vector(i, "ffn_norm.weight", &.{width});
            l.attn_base = try file.vector(i, "attn_conv_base", &.{ width, 2, 2 });
            l.ffn_base = try file.vector(i, "ffn_conv_base", &.{ width, 2, 2 });
            l.attn_mix = try file.quantize(i, "attn_conv_proj.weight", width, mix_rows);
            l.ffn_mix = try file.quantize(i, "ffn_conv_proj.weight", width, mix_rows);
            l.out = try engine.panels(self.ctx, width, attn);
            try file.repack(i, "attn_output.weight", attn, width, &l.out, 0, false);
            l.gate_up = try engine.panels(self.ctx, 2 * inner, width);
            try file.repackTwo(i, .{ "ffn_gate.weight", "ffn_up.weight" }, width, inner, &l.gate_up, 0, .{ .split = true });
            l.down = try engine.panels(self.ctx, width, inner);
            try file.repack(i, "ffn_down.weight", inner, width, &l.down, 0, false);
        }
        self.tap_mix = try engine.panels(self.ctx, width, n_layers * width);
        try file.repack(null, "fc.weight", n_layers * width, width, &self.tap_mix, 0, false);
        self.text_norm = try file.vector(null, "enc.output_norm.weight", &.{width});
        self.out_norm = try file.vector(null, "output_norm.weight", &.{width});
        self.selector = try file.quantize(null, "selector_hidden.weight", width, rank);
        for ([_]*Buffer{ &self.before, &self.after }, [_][]const u8{ "selector_predecessor.weight", "selector_successor.weight" }) |to, name| {
            const data = try file.bytes(null, name, .bf16, &.{ rank, self.vocab });
            // A draft reads some 500 of their rows, 512 bytes each.
            to.* = try (if (self.shared.tables_on_host) buffer.uploadHostWeights(self.ctx, data.ptr, data.len) else buffer.uploadMmap(self.ctx, data.ptr, data.len));
        }
    }

    fn createBuffers(self: *Drafter) !void {
        const ctx = self.ctx;
        const rows = max_texts * block_rows;
        const tap_bytes = plan.max_rows * width * f4;
        self.taps = try buffer.createBuffer(ctx, n_layers * tap_bytes);
        for (&self.tap, 0..) |*b, i| b.* = try buffer.aliasBuffer(&self.taps, i * tap_bytes, tap_bytes);
        self.text_in = try Input.init(ctx, n_layers * width, plan.max_rows);
        self.text = try buffer.createBuffer(ctx, tap_bytes);
        self.text_x = try Input.init(ctx, width, plan.max_rows);
        self.cache = try buffer.createBuffer(ctx, @as(usize, n_layers) * self.slots * kv_heads * (ring / plan.block) * engine.block_bytes);
        self.ids = try buffer.createBuffer(ctx, rows * 4);
        self.places = try buffer.createBuffer(ctx, rows * @sizeOf(plan.Kept));
        self.h = try buffer.createBuffer(ctx, rows * width * f4);
        self.y = try buffer.createBuffer(ctx, rows * width * f4);
        self.x = try buffer.createBuffer(ctx, rows * width * f4);
        self.dyn = try buffer.createBuffer(ctx, rows * mix_rows * f4);
        self.xq = try Input.init(ctx, width, rows);
        self.queries = try buffer.createBuffer(ctx, max_texts * heads * 4096);
        self.own = try buffer.createBuffer(ctx, max_texts * kv_heads * engine.block_bytes);
        self.best = try buffer.createBuffer(ctx, rows * self.headBlocks() * head_best * 8);
        self.selected = try buffer.createBuffer(ctx, rows * rank * f4);
        self.proposals = try buffer.createBuffer(ctx, max_texts * @sizeOf(tree.Proposal));
        std.debug.assert(self.shared.partials.size >= max_texts * heads * parts * partial_bytes);
        // Attention multiplies the positions it hides by zero, so they must hold numbers.
        var cmd = try command.beginCommand(ctx);
        for ([_]*const Buffer{ &self.cache, &self.own }) |b|
            self.launchAlone(&cmd, .glimmer_clear, .{ @intCast(std.math.divCeil(usize, b.size, 65536) catch unreachable), 1, 1 }, 256, &.{b}, @as(u64, b.size));
        try engine.finishCommand(&cmd);
    }

    // ---- passes -------------------------------------------------------------

    /// The next launch of a pass, part of the engine's chain.
    fn launch(self: *const Drafter, cmd: *command.CudaCommand, kernel: Kernel, grid: [3]u32, threads: u32, buffers: []const *const Buffer, push: anytype) void {
        self.shared.launcher.launch(cmd, &self.pipes[@backingInt(kernel)], grid, threads, buffers, push, 0);
    }

    fn launchAlone(self: *const Drafter, cmd: *command.CudaCommand, kernel: Kernel, grid: [3]u32, threads: u32, buffers: []const *const Buffer, push: anytype) void {
        self.shared.launcher.begin();
        cmd.dispatch(&self.pipes[@backingInt(kernel)], grid, .{ threads, 1, 1 }, buffers, &push, @sizeOf(@TypeOf(push)), 0);
    }

    /// Where the target puts the rows of `layer`'s input, if the drafter reads them.
    pub fn tapOf(self: *const Drafter, layer: usize) ?*const Buffer {
        for (tap_layers, &self.tap) |l, *b| if (l == layer) return b;
        return null;
    }

    /// Make keys and values of `n` rows of the target's last pass, whose taps
    /// are in place: `kept` says which, and where in which text.
    pub fn addText(self: *const Drafter, cmd: *command.CudaCommand, kept: *const Buffer, n: u32) void {
        const t = plan.tiles(n);
        const chain = self.shared.launcher;
        chain.pass(n);
        chain.expect(&self.tap_mix);
        self.launch(cmd, .glimmer_draft_input, .{ n, n_layers, 1 }, width / 16, &.{ &self.taps, kept, &self.text_in.values, &self.text_in.scales }, GatherPush{
            .tiles = t.count,
            .tap_rows = plan.max_rows,
        });
        self.product(cmd, &self.tap_mix, &self.text_in, &self.text, .{ .columns = n_layers * width, .to = width, .rows = n });
        // Its keys and values take some rows of every layer's: the first layer's are enough to read ahead.
        const layer_bytes = self.front.size / n_layers;
        chain.expectPart(&self.front, layer_bytes * heads / (heads + 2 * kv_heads), layer_bytes * 2 * kv_heads / (heads + 2 * kv_heads));
        self.launch(cmd, .glimmer_norm, .{ n, 1, 1 }, width / 16, &.{ &self.text, &self.text, &self.text_norm, &self.text_norm, &self.text_x.values, &self.text_x.scales, &self.text }, engine.NormPush{
            .tiles = t.count,
            .eps_after = 0,
            .eps = self.eps,
            .after = 0,
            .first = 0,
            .tap = 0,
        });
        self.fronts(cmd, &self.text_x, kept, n, n_layers);
    }

    /// Upload the texts that the next `draft` is for.
    pub fn place(self: *const Drafter, texts: []const Text) void {
        std.debug.assert(texts.len > 0 and texts.len <= max_texts);
        const rows = texts.len * block_rows;
        var ids: [max_texts * block_rows]u32 = @splat(mask_token);
        var places: [max_texts * block_rows]plan.Kept = undefined;
        for (texts, 0..) |text, i| {
            ids[i * block_rows] = text.token;
            for (places[i * block_rows ..][0..block_rows], 0..) |*p, k| p.* = .{ .row = 0, .pos = text.pos + @as(u32, @intCast(k)), .slot = text.slot, .first = text.first };
        }
        buffer.upload(self.ctx, &self.ids, std.mem.sliceAsBytes(ids[0..rows]));
        buffer.upload(self.ctx, &self.places, std.mem.sliceAsBytes(places[0..rows]));
    }

    /// Propose what follows the last token of each of the `n` texts of the
    /// last `place`. Everything before it must have gone through `addText`.
    pub fn draft(self: *const Drafter, cmd: *command.CudaCommand, n: u32) void {
        const rows = n * block_rows;
        const s = self.shared;
        const t = plan.tiles(rows);
        const chain = s.launcher;
        const layer_bytes = self.front.size / n_layers;
        chain.pass(rows);
        self.launch(cmd, .glimmer_embed, .{ rows, 1, 1 }, width / 16, &.{ s.embed, &self.ids, s.embed, &self.h }, engine.EmbedPush{ .eps = self.eps, .raw = 1 });
        var base: ?*const Buffer = null;
        for (&self.layers, 0..) |*l, i| {
            const layer: u32 = @intCast(i);
            chain.expect(&l.attn_mix);
            self.norm(cmd, base, &l.attn_norm, rows, t.count);
            self.product(cmd, &l.attn_mix, &self.xq, &self.dyn, .{ .columns = width, .to = mix_rows, .rows = rows });
            chain.expectPart(&self.front, i * layer_bytes, layer_bytes);
            self.mix(cmd, &l.attn_base, rows, t.count);
            self.fronts(cmd, &self.xq, &self.places, rows, layer);
            chain.expect(&l.out);
            self.launch(cmd, .glimmer_draft_attention, .{ n, kv_heads * parts, 1 }, 128, &.{ &self.queries, &self.own, &self.cache, &self.places, s.partials }, DraftAttentionPush{ .layer = layer, .slots = self.slots });
            self.launch(cmd, .glimmer_draft_finish, .{ n, heads / 2, 1 }, 512, &.{ s.partials, &s.x_out.values, &s.x_out.scales }, t.count);
            self.product(cmd, &l.out, s.x_out, &self.y, .{ .columns = heads * head_dim, .to = width, .rows = rows });
            chain.expect(&l.ffn_mix);
            self.norm(cmd, &l.attn_base, &l.ffn_norm, rows, t.count);
            self.product(cmd, &l.ffn_mix, &self.xq, &self.dyn, .{ .columns = width, .to = mix_rows, .rows = rows });
            chain.expect(&l.gate_up);
            self.mix(cmd, &l.ffn_base, rows, t.count);
            if (t.count == t.width) {
                self.launch(cmd, engine.wide(Kernel, "glimmer_feed", t.width), .{ engine.feed_blocks, 1, 1 }, 256, &.{
                    &l.gate_up, &l.down, &self.xq.values, &self.xq.scales, s.act, &s.x_down.values, &s.x_down.scales, s.act_done, &self.y,
                }, chain.feed(rows, t.count));
            } else {
                const gate_up = engine.gateUp(Kernel, t);
                self.launch(cmd, gate_up.kernel, .{ t.count / t.width, gate_up.blocks, 1 }, 256, &.{
                    &l.gate_up, &self.xq.values, &self.xq.scales, s.act, &s.x_down.values, &s.x_down.scales, s.act_done,
                }, engine.ProductPush{ .groups = width / 256, .tiles = t.count, .rows = rows, .stride = inner });
                self.product(cmd, &l.down, s.x_down, &self.y, .{ .columns = inner, .to = width, .rows = rows });
            }
            base = &l.ffn_base;
        }
        chain.expect(s.head);
        self.norm(cmd, base, &self.out_norm, rows, t.count);
        self.product(cmd, &self.selector, &self.xq, &self.selected, .{ .columns = width, .to = rank, .rows = rows });
        const blocks = self.headBlocks();
        self.launch(cmd, engine.wide(Kernel, "glimmer_draft_head", t.width), .{ t.count / t.width, blocks, 1 }, 256, &.{ s.head, &self.xq.values, &self.xq.scales, &self.best }, engine.HeadPush{
            .tiles = t.count,
            .rows = rows,
            .vocab = self.vocab,
            .blocks = blocks,
        });
        self.launch(cmd, .glimmer_draft_top, .{ rows, 1, 1 }, 512, &.{ &self.best, &self.top }, blocks * head_best);
        self.launch(cmd, .glimmer_draft_pairs, .{ rows, 1, 1 }, 256, &.{ &self.top, &self.ids, &self.selected, &self.before, &self.after, &self.proposals }, @as(u32, rank));
    }

    fn headBlocks(self: *const Drafter) u32 {
        return divCeil(self.vocab, head_block);
    }

    /// Bytes of a slot's rings in one layer, and the layers' rings of `slot` in `cache`.
    pub const ring_bytes = kv_heads * (ring / plan.block) * engine.block_bytes;
    pub const ring_layers = n_layers;
    pub fn ringOf(self: *const Drafter, layer: usize, slot: u32) !Buffer {
        return buffer.aliasBuffer(&self.cache, (layer * self.slots + slot) * ring_bytes, ring_bytes);
    }

    /// The last draft's proposals, one for each of its texts.
    pub fn read(self: *const Drafter, out: []tree.Proposal) void {
        buffer.download(self.ctx, &self.proposals, std.mem.sliceAsBytes(out));
    }

    const Shape = struct { columns: u32, to: u32, rows: u32 };
    fn product(self: *const Drafter, cmd: *command.CudaCommand, w: *const Buffer, x: *const Input, y: *const Buffer, shape: Shape) void {
        const t = plan.tiles(shape.rows);
        self.launch(cmd, engine.wide(Kernel, "glimmer_product", t.width), .{ t.count / t.width, shape.to / engine.panel_rows / engine.group_panels, 1 }, 256, &.{ w, &x.values, &x.scales, y }, engine.ProductPush{
            .groups = shape.columns / 256,
            .tiles = t.count,
            .rows = shape.rows,
            .stride = shape.to,
        });
    }

    /// h += the last block's output through its second convolution (if there
    /// was one, with its `base`), then x = norm(h) x `weight`.
    fn norm(self: *const Drafter, cmd: *command.CudaCommand, base: ?*const Buffer, weight: *const Buffer, rows: u32, tiles: u32) void {
        self.launch(cmd, .glimmer_draft_norm, .{ rows, 1, 1 }, width / 16, &.{ &self.h, &self.y, &self.dyn, base orelse &self.layers[0].attn_base, weight, &self.x, &self.xq.values, &self.xq.scales }, DraftNormPush{
            .tiles = tiles,
            .eps = self.eps,
            .add = @intFromBool(base != null),
        });
    }

    /// The next block's input through its first convolution, whose weights are in `dyn`.
    fn mix(self: *const Drafter, cmd: *command.CudaCommand, base: *const Buffer, rows: u32, tiles: u32) void {
        self.launch(cmd, .glimmer_draft_mix, .{ rows, 1, 1 }, width / 16, &.{ &self.x, &self.dyn, base, &self.xq.values, &self.xq.scales }, tiles);
    }

    /// Queries, keys and values of `layer` for blocks of drafts; with
    /// `n_layers`, keys and values of all layers for tokens of the texts.
    fn fronts(self: *const Drafter, cmd: *command.CudaCommand, x: *const Input, places: *const Buffer, rows: u32, layer: u32) void {
        const t = plan.tiles(rows);
        const text = layer == n_layers;
        self.launch(cmd, engine.wide(Kernel, "glimmer_draft_front", t.width), .{ t.count / t.width, if (text) n_layers * 2 * kv_heads else heads + 2 * kv_heads, 1 }, 256, &.{
            &self.front, &x.values, &x.scales, places, &self.q_norms, &self.k_norms, self.shared.fine, self.shared.coarse, &self.queries, &self.own, &self.cache,
        }, DraftFrontPush{
            .tiles = t.count,
            .rows = rows,
            .eps = self.eps,
            .query_scale = engine.query_scale,
            .layer = if (text) std.math.maxInt(u32) else layer,
            .slots = self.slots,
        });
    }
};

fn divCeil(n: u32, d: u32) u32 {
    return std.math.divCeil(u32, n, d) catch unreachable;
}
