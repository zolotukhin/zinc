//! Qwen4's block drafter (DFlash2) on ROCm.
//!
//! A companion GGUF holds five small transformer layers that propose the seven
//! tokens after the last one in a single pass over eight positions, where the
//! model's own MTP block drafts one token a pass. They attend to the positions
//! before through keys and values made from the target's activations there: the
//! inputs of five of its recurrent layers, which every verify leaves in `taps`.
//! A last step on the host picks each token by how well it follows the one
//! before (two tables of a row per token) and says how sure it is.
//!
//! The target checks every proposal (ForwardCuda.q4MtpVerify), so a drafter
//! changes how fast the tokens come, not which. Its matrices therefore run as
//! a 4-bit copy of the file's 8-bit ones, made on the GPU as it loads.
//! @section Inference Runtime
const std = @import("std");
const host_io = @import("host_io");
const gguf = @import("../model/gguf.zig");
const buffer = @import("../cuda/buffer.zig");
const command = @import("../cuda/command.zig");
const pipeline = @import("../cuda/pipeline.zig");
const shim = @import("../cuda/c.zig").shim;

const Buffer = buffer.CudaBuffer;
const none = Buffer{ .handle = null, .size = 0 };
const f4 = @sizeOf(f32);

const n_layers = 5;
const width = 2048;
const d_ff = 6144;
const d_head = 128;
const d_kv = 2 * d_head;
const d_dyn = 512;
const rank = 256;
const block_rows = 8;
/// Tokens a draft proposes at most.
pub const max_drafts = block_rows - 1;
/// Candidates for each token, best first, from the target's head.
const candidates = 16;
/// 2,048 columns of a row in 4 bits (qwen4_dflash.cu).
const record_bytes = 1152;
/// The recurrent layers of the target whose inputs the drafter reads.
const tap_layers = [n_layers]u32{ 20, 24, 28, 32, 36 };
/// The token that stands for one to propose.
const mask_token = 248077;
const rope_base = 1e7;
/// Positions before its own that a draft attends to at most.
const window = 2032;
/// Positions whose keys and values are kept.
const ring = 4096;
/// Verified rows whose activations can wait to become keys and values, and a
/// longest verify's behind them.
const tap_rows = 256 + 64;
/// Rows of the head that drafts are scored over: with the first 98,304 token
/// ids it accepts what it does with all, with 65,536 an eighth less of an
/// explanation.
pub const draft_vocab = 98_304;
/// The last tokens of a prompt that a draft gets to see.
const prompt_rows = 2048;
/// A position whose token the drafter was not told: no vocabulary has it.
const no_token = std.math.maxInt(u32);

const Kernel = enum {
    dflash_quantize,
    dflash_project,
    dflash_qkv,
    dflash_attention,
    dflash_out,
    dflash_gate_up,
    dflash_down,
    dflash_mix,
    dflash_context,
    dflash_top,
};
const kernel_names = @typeInfo(Kernel).@"enum".field_names;

// These must byte-match qwen4_dflash.cu.
const ProjectPush = extern struct { rows: u32 };
const AttentionPush = extern struct { position: u32, start: u32, capacity: u32 = ring };
const MixPush = extern struct { tokens: u32, first: u32, parts: u32, stride: u32 };
const ContextPush = extern struct { tokens: u32, position: u32, capacity: u32 = ring };
const TopPush = extern struct { n: u32, rows: u32 };

const Layer = struct {
    attn_norm: Buffer = none,
    ffn_norm: Buffer = none,
    q_norm: Buffer = none,
    k_norm: Buffer = none,
    /// Each convolution's weights before and after its block.
    attn_conv: [2]Buffer = @splat(none),
    ffn_conv: [2]Buffer = @splat(none),
    attn_dyn: Buffer = none,
    ffn_dyn: Buffer = none,
    q: Buffer = none,
    k: Buffer = none,
    v: Buffer = none,
    out: Buffer = none,
    gate: Buffer = none,
    up: Buffer = none,
    down: Buffer = none,
    keys: Buffer = none,
    values: Buffer = none,
};

/// What a draft's launches write for each other, by name and size.
const Work = struct {
    ids: Buffer = none,
    h: Buffer = none,
    x: Buffer = none,
    dyn: Buffer = none,
    q: Buffer = none,
    k: Buffer = none,
    v: Buffer = none,
    attended: Buffer = none,
    act: Buffer = none,
    act_scale: Buffer = none,
    act_bias: Buffer = none,
    best: Buffer = none,
    best_row: Buffer = none,
    /// `Result`, which goes back to the host.
    result: Buffer = none,
};

/// A candidate row of the head and its logit.
const Candidate = extern struct { id: u32, logit: f32 };
const Result = extern struct {
    hidden: [block_rows][rank]f32,
    top: [max_drafts][candidates]Candidate,
};

/// The target's side of a draft: its token table and its head.
pub const Target = struct {
    /// Gathers rows of the token table by the ids in a buffer.
    embed_pipe: *const pipeline.CudaPipeline,
    embed: *const Buffer,
    head: *const Buffer,
    vocab: u32,
};

pub const Drafter = struct {
    allocator: std.mem.Allocator,
    ctx: ?*shim.CudaCtx,
    vocab: u32,
    pipes: [kernel_names.len]pipeline.CudaPipeline = @splat(.{ .handle = null, .max_threads = 0, .shared_mem = 0 }),
    /// Every 4-bit matrix, and every vector.
    records: Buffer = none,
    vectors: Buffer = none,
    layers: [n_layers]Layer = @splat(.{}),
    tap_mix: Buffer = none,
    context: Buffer = none,
    context_norm: Buffer = none,
    context_k_norm: Buffer = none,
    selector: Buffer = none,
    out_norm: Buffer = none,
    /// Views into buffers of `work` that several launches share.
    after: Buffer = none,
    rows: Buffer = none,
    hidden: Buffer = none,
    top: Buffer = none,
    keys: Buffer = none,
    values: Buffer = none,
    turns: Buffer = none,
    /// [n_layers][tap_rows][width]: activations of the target.
    taps: Buffer = none,
    /// The rows of `taps` that the verify in flight writes, if one does.
    open: [n_layers]Buffer = @splat(none),
    is_open: bool = false,
    /// [prompt_rows][width]: activations of the five layers in one.
    mixed: Buffer = none,
    /// While a prompt's chunk runs: its first token that a draft can see, and
    /// how many from there on.
    chunk: ?struct { from: u32, n: u32 } = null,
    work: Work = .{},
    host: []Result = &.{},
    /// The tokens a draft starts from: the last one, then masks.
    host_ids: []u32 = &.{},
    /// Which token follows which: a row a token of `rank` 8-bit values in blocks.
    predecessor: []u8 = &.{},
    successor: []u8 = &.{},
    /// The token at each position that the drafter was shown or told of.
    text: []u32 = &.{},
    /// Positions [first, next) have keys and values. Of those after them,
    /// `prepared` ones are in `mixed`, then `waiting` ones in `taps`.
    first: u32 = 0,
    next: u32 = 0,
    prepared: u32 = 0,
    waiting: u32 = 0,

    pub fn init(allocator: std.mem.Allocator, ctx: ?*shim.CudaCtx, path: []const u8, vocab: u32, max_ctx: u32) !Drafter {
        const file = try std.Io.Dir.cwd().openFile(host_io.io, path, .{});
        defer file.close(host_io.io);
        const stat = try file.stat(host_io.io);
        const mapped = try std.posix.mmap(null, stat.size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, file.handle, 0);
        defer std.posix.munmap(mapped);
        var g = try gguf.parse(mapped, allocator);
        defer g.deinit();
        try check(&g);

        var self: Drafter = .{ .allocator = allocator, .ctx = ctx, .vocab = vocab };
        errdefer self.deinit();
        inline for (kernel_names, 0..) |name, i|
            self.pipes[i] = try pipeline.createPipeline(ctx, @import("cuda_kernels.zig").source, name);
        try self.loadWeights(&g, mapped);
        self.predecessor = try allocator.dupe(u8, try tensorBytes(&g, mapped, "selector_predecessor.weight", .q8_0, &.{ rank, vocab }));
        self.successor = try allocator.dupe(u8, try tensorBytes(&g, mapped, "selector_successor.weight", .q8_0, &.{ rank, vocab }));
        self.text = try allocator.alloc(u32, @as(usize, max_ctx) + tap_rows);
        @memset(self.text, no_token);
        try self.createBuffers(max_ctx);
        return self;
    }

    pub fn deinit(self: *Drafter) void {
        self.close();
        for (&self.layers) |*l| {
            for (&l.attn_conv) |*b| buffer.freeBuffer(b);
            for (&l.ffn_conv) |*b| buffer.freeBuffer(b);
            inline for (@typeInfo(Layer).@"struct".field_names) |field|
                if (@FieldType(Layer, field) == Buffer) buffer.freeBuffer(&@field(l, field));
        }
        inline for (@typeInfo(Drafter).@"struct".field_names) |field|
            if (@FieldType(Drafter, field) == Buffer and !std.mem.eql(u8, field, "records") and !std.mem.eql(u8, field, "vectors"))
                buffer.freeBuffer(&@field(self, field));
        inline for (@typeInfo(Work).@"struct".field_names) |field| buffer.freeBuffer(&@field(self.work, field));
        buffer.freeBuffer(&self.records);
        buffer.freeBuffer(&self.vectors);
        for (&self.pipes) |*p| pipeline.freePipeline(p);
        if (self.host.len != 0) buffer.freeHost(self.host);
        if (self.host_ids.len != 0) buffer.freeHost(self.host_ids);
        self.allocator.free(self.predecessor);
        self.allocator.free(self.successor);
        self.allocator.free(self.text);
        self.* = undefined;
    }

    /// Device memory it holds (native_memory_estimate.qwen4_drafter_bytes).
    pub fn deviceBytes(self: *const Drafter) usize {
        var total: usize = 0;
        for ([_]*const Buffer{ &self.records, &self.vectors, &self.keys, &self.values, &self.taps, &self.mixed, &self.turns }) |b| total += b.size;
        inline for (@typeInfo(Work).@"struct".field_names) |field| total += @field(self.work, field).size;
        return total;
    }

    /// Whether the GGUF is the drafter that the kernels are written for.
    fn check(g: *const gguf.GGUFFile) !void {
        const numbers = .{
            .{ "dflash.block_count", n_layers },                .{ "dflash.block_size", block_rows },
            .{ "dflash.embedding_length", width },              .{ "dflash.feed_forward_length", d_ff },
            .{ "dflash.attention.head_count", width / d_head }, .{ "dflash.attention.head_count_kv", d_kv / d_head },
            .{ "dflash.attention.key_length", d_head },         .{ "dflash.attention.value_length", d_head },
            .{ "dflash.rope.dimension_count", d_head },         .{ "dflash.conv_kernel_size", 2 },
            .{ "dflash.conv_group_size", 16 },                  .{ "dflash.selector_rank", rank },
            .{ "dflash.selector_top_k", candidates },           .{ "dflash.attention.sliding_window", 2048 },
            .{ "tokenizer.ggml.mask_token_id", mask_token },
        };
        if (!std.mem.eql(u8, g.getString("general.architecture") orelse "", "dflash")) return error.UnsupportedDrafter;
        inline for (numbers) |n| if ((g.getU32(n[0]) orelse 0) != n[1]) return error.UnsupportedDrafter;
        if ((g.getF32("dflash.rope.freq_base") orelse 0) != rope_base or (g.getF32("dflash.logit_scale") orelse 0) != 1 or
            !(g.getBool("dflash.attention.causal") orelse false)) return error.UnsupportedDrafter;
        const layers = g.metadata.get("dflash.target_layers") orelse return error.UnsupportedDrafter;
        if (layers != .array or layers.array.len != n_layers) return error.UnsupportedDrafter;
        for (layers.array, tap_layers) |entry, id| if (entry.asU32() != id) return error.UnsupportedDrafter;
    }

    /// Copy the vectors, and the matrices in 4 bits.
    fn loadWeights(self: *Drafter, g: *const gguf.GGUFFile, mapped: []const u8) !void {
        const layer_records = 2 * width + 2 * d_kv + 3 * d_ff + 2 * d_dyn;
        self.records = try buffer.createBuffer(self.ctx, @as(usize, n_layers * layer_records + 5 * width + rank) * record_bytes);
        const vector_floats = n_layers * (2 * width + 2 * d_head + 2 * 4 * width) + 2 * width;
        self.vectors = try buffer.createBuffer(self.ctx, vector_floats * f4);
        var at = Placer{ .drafter = self, .g = g, .mapped = mapped };
        // Every layer's keys and values rows lie together, as dflash_context reads them.
        self.context = try buffer.aliasBuffer(&self.records, 0, n_layers * 2 * d_kv * record_bytes);
        for (&self.layers, 0..) |*l, i| {
            l.k = try at.matrix(.{ i, "attn_k.weight" }, width, d_kv);
            l.v = try at.matrix(.{ i, "attn_v.weight" }, width, d_kv);
        }
        self.context_k_norm = try buffer.aliasBuffer(&self.vectors, 0, n_layers * d_head * f4);
        for (&self.layers, 0..) |*l, i| l.k_norm = try at.vector(.{ i, "attn_k_norm.weight" }, &.{d_head});
        for (&self.layers, 0..) |*l, i| {
            l.attn_norm = try at.vector(.{ i, "attn_norm.weight" }, &.{width});
            l.ffn_norm = try at.vector(.{ i, "ffn_norm.weight" }, &.{width});
            l.q_norm = try at.vector(.{ i, "attn_q_norm.weight" }, &.{d_head});
            inline for (.{ "attn_conv", "ffn_conv" }) |conv| {
                var base = try at.vector(.{ i, conv ++ "_base" }, &.{ width, 2, 2 });
                defer buffer.freeBuffer(&base);
                for (&@field(l, conv), 0..) |*side, s| side.* = try buffer.aliasBuffer(&base, s * 2 * width * f4, 2 * width * f4);
            }
            l.attn_dyn = try at.matrix(.{ i, "attn_conv_proj.weight" }, width, d_dyn);
            l.ffn_dyn = try at.matrix(.{ i, "ffn_conv_proj.weight" }, width, d_dyn);
            l.q = try at.matrix(.{ i, "attn_q.weight" }, width, width);
            l.out = try at.matrix(.{ i, "attn_output.weight" }, width, width);
            l.gate = try at.matrix(.{ i, "ffn_gate.weight" }, width, d_ff);
            l.up = try at.matrix(.{ i, "ffn_up.weight" }, width, d_ff);
            l.down = try at.matrix(.{ i, "ffn_down.weight" }, d_ff, width);
        }
        self.tap_mix = try at.matrix(.{ null, "fc.weight" }, 5 * width, width);
        self.selector = try at.matrix(.{ null, "selector_hidden.weight" }, width, rank);
        self.context_norm = try at.vector(.{ null, "enc.output_norm.weight" }, &.{width});
        self.out_norm = try at.vector(.{ null, "output_norm.weight" }, &.{width});
        std.debug.assert(at.record * record_bytes == self.records.size and at.float * f4 == self.vectors.size);
    }

    /// Places the file's tensors one after another in `records` and `vectors`.
    const Placer = struct {
        drafter: *const Drafter,
        g: *const gguf.GGUFFile,
        mapped: []const u8,
        record: usize = 0,
        float: usize = 0,

        const Name = struct { ?usize, []const u8 };

        fn bytes(self: *const Placer, name: Name, kind: gguf.GGMLType, dims: []const u64) ![]const u8 {
            var scratch: [80]u8 = undefined;
            const key = if (name[0]) |layer| try std.fmt.bufPrint(&scratch, "blk.{d}.{s}", .{ layer, name[1] }) else name[1];
            return tensorBytes(self.g, self.mapped, key, kind, dims);
        }

        fn vector(self: *Placer, name: Name, dims: []const u64) !Buffer {
            const data = try self.bytes(name, .f32, dims);
            const to = try buffer.aliasBuffer(&self.drafter.vectors, self.float * f4, data.len);
            buffer.upload(self.drafter.ctx, &to, data);
            self.float += data.len / f4;
            return to;
        }

        fn matrix(self: *Placer, name: Name, cols: u32, rows: u32) !Buffer {
            const data = try self.bytes(name, .q8_0, &.{ cols, rows });
            const n = rows * (cols / width);
            var from = try buffer.uploadMmap(self.drafter.ctx, data.ptr, data.len);
            defer buffer.freeBuffer(&from);
            const to = try buffer.aliasBuffer(&self.drafter.records, self.record * record_bytes, @as(usize, n) * record_bytes);
            var cmd = try command.beginCommand(self.drafter.ctx);
            cmd.dispatch(self.drafter.pipe(.dflash_quantize), .{ 8, n, 1 }, .{ 256, 1, 1 }, &.{ &from, &to }, null, 0, 0);
            cmd.commitAndWait();
            self.record += n;
            return to;
        }
    };

    fn createBuffers(self: *Drafter, max_ctx: u32) !void {
        const ctx = self.ctx;
        const ring_bytes = ring * d_kv * @sizeOf(f16);
        self.keys = try buffer.createBuffer(ctx, n_layers * ring_bytes);
        self.values = try buffer.createBuffer(ctx, n_layers * ring_bytes);
        for (&self.layers, 0..) |*l, i| {
            l.keys = try buffer.aliasBuffer(&self.keys, i * ring_bytes, ring_bytes);
            l.values = try buffer.aliasBuffer(&self.values, i * ring_bytes, ring_bytes);
        }
        self.taps = try buffer.createBuffer(ctx, n_layers * tap_rows * width * f4);
        self.mixed = try buffer.createBuffer(ctx, prompt_rows * width * f4);
        const row = block_rows * f4;
        const sizes = .{
            .ids = block_rows * @sizeOf(u32),
            .h = width * row,
            .x = width * row,
            .dyn = d_dyn * row,
            .q = width * row,
            .k = d_kv * row,
            .v = d_kv * row,
            .attended = width * row,
            .act = d_ff * block_rows,
            .act_scale = d_ff / 32 * row,
            .act_bias = d_ff / 32 * row,
            .best = bestOf(self.vocab) * row,
            .best_row = bestOf(self.vocab) * row,
            .result = @sizeOf(Result),
        };
        inline for (@typeInfo(Work).@"struct".field_names) |field|
            @field(self.work, field) = try buffer.createBuffer(ctx, @field(sizes, field));
        self.after = try buffer.aliasBuffer(&self.work.dyn, d_dyn / 2 * f4, self.work.dyn.size - d_dyn / 2 * f4);
        self.rows = try buffer.aliasBuffer(&self.work.x, width * f4, max_drafts * width * f4);
        self.hidden = try buffer.aliasBuffer(&self.work.result, @offsetOf(Result, "hidden"), @sizeOf(@FieldType(Result, "hidden")));
        self.top = try buffer.aliasBuffer(&self.work.result, @offsetOf(Result, "top"), @sizeOf(@FieldType(Result, "top")));
        self.host = try buffer.allocHost(Result, 1);
        self.host_ids = try buffer.allocHost(u32, block_rows);
        @memset(self.host_ids, mask_token);

        // A position that no query sees still takes part, times 0: no NaN there.
        const zeros = try self.allocator.alloc(u8, self.keys.size);
        defer self.allocator.free(zeros);
        @memset(zeros, 0);
        buffer.upload(ctx, &self.keys, zeros);
        buffer.upload(ctx, &self.values, zeros);
        const turns = try rotations(self.allocator, max_ctx + block_rows);
        defer self.allocator.free(turns);
        self.turns = try buffer.createBuffer(ctx, turns.len * @sizeOf([2]f32));
        buffer.upload(ctx, &self.turns, std.mem.sliceAsBytes(turns));
    }

    fn pipe(self: *const Drafter, kernel: Kernel) *const pipeline.CudaPipeline {
        return &self.pipes[@backingInt(kernel)];
    }

    fn launch(self: *const Drafter, cmd: *command.CudaCommand, kernel: Kernel, grid: [2]u32, args: []const *const Buffer, push: anytype) void {
        const block: u32 = switch (kernel) {
            .dflash_attention => 512,
            .dflash_top => 1024,
            else => 256,
        };
        const p = push;
        cmd.dispatch(self.pipe(kernel), .{ grid[0], grid[1], 1 }, .{ block, 1, 1 }, args, if (@sizeOf(@TypeOf(p)) == 0) null else &p, @sizeOf(@TypeOf(p)), 0);
    }

    // ---- The target's activations -----------------------------------------

    /// A prompt of `tokens` starts, or its end: what the drafter has of the
    /// text before holds as far as the prompt repeats it.
    pub fn startText(self: *Drafter, tokens: []const u32) void {
        const n = @min(tokens.len, self.text.len);
        const same = std.mem.indexOfDiff(u32, self.text[0..n], tokens[0..n]) orelse n;
        self.rewind(@min(self.end(), @as(u32, @intCast(same))));
        @memcpy(self.text[same..n], tokens[same..n]);
    }

    /// The position after the last whose activations the drafter has.
    fn end(self: *const Drafter) u32 {
        return self.next + self.prepared + self.waiting;
    }

    /// The target runs `n` tokens at `pos` after what `cmd` holds: where the
    /// drafter's layers of it leave their input (tap), behind those that wait.
    /// What the drafter had from `pos` on no longer holds; after a gap it
    /// starts over.
    pub fn openTaps(self: *Drafter, cmd: *command.CudaCommand, pos: u32, n: u32) !void {
        self.close();
        self.chunk = null;
        if (n > tap_rows) return error.DraftTapsTooLong;
        if (pos > self.end()) @memset(self.text[self.end()..pos], no_token);
        self.rewind(pos);
        if (self.waiting + n > tap_rows) self.absorb(cmd);
        for (&self.open, 0..) |*view, i|
            view.* = try buffer.aliasBuffer(&self.taps, (i * tap_rows + self.waiting) * width * f4, @as(usize, n) * width * f4);
        self.is_open = true;
    }

    /// Where the target's layer `layer` writes its input, or null.
    pub fn tap(self: *const Drafter, layer: u32) ?*const Buffer {
        if (!self.is_open) return null;
        const i = std.mem.indexOfScalar(u32, &tap_layers, layer) orelse return null;
        return &self.open[i];
    }

    /// Of the tokens openTaps was for, the first ones stay: `tokens`.
    pub fn keepTaps(self: *Drafter, tokens: []const u32) void {
        if (!self.is_open) return;
        self.close();
        self.addText(tokens);
    }

    /// `tokens` come next, and `taps` holds the activations of theirs.
    fn addText(self: *Drafter, tokens: []const u32) void {
        @memcpy(self.text[self.end()..][0..tokens.len], tokens);
        self.waiting += @intCast(tokens.len);
    }

    fn close(self: *Drafter) void {
        for (&self.open) |*view| buffer.freeBuffer(view);
        self.is_open = false;
    }

    /// The target runs the `n` tokens at `pos` of a prompt of `total` tokens
    /// from here on, and shows its layers' input to promptTap.
    pub fn openPrompt(self: *Drafter, pos: u32, n: u32, total: u32) void {
        self.close();
        self.rewind(pos);
        self.chunk = null;
        const from = @max(pos, total -| prompt_rows);
        if (from >= pos + n) return;
        self.rewind(from);
        self.chunk = .{ .from = from - pos, .n = pos + n - from };
    }

    /// The target's layer `layer` has its input for the prompt's chunk in `x`.
    pub fn promptTap(self: *Drafter, cmd: *command.CudaCommand, layer: u32, x: *const Buffer) !void {
        const c = self.chunk orelse return;
        const i = std.mem.indexOfScalar(u32, &tap_layers, layer) orelse return;
        // `mixed` takes the rows of one prompt, and no verify's.
        if (i == 0 and (self.waiting > 0 or self.prepared + c.n > prompt_rows)) self.absorb(cmd);
        const bytes = @as(usize, c.n) * width * f4;
        var from = try buffer.aliasBuffer(x, @as(usize, c.from) * width * f4, bytes);
        defer buffer.freeBuffer(&from);
        var to = try buffer.aliasBuffer(&self.mixed, @as(usize, self.prepared) * width * f4, bytes);
        defer buffer.freeBuffer(&to);
        self.launch(cmd, .dflash_mix, .{ width / 32, divCeil(c.n, 8) }, &.{ &from, &self.tap_mix, &to }, MixPush{ .tokens = c.n, .first = @intCast(i), .parts = 1, .stride = 0 });
        if (i + 1 < n_layers) return;
        self.prepared += c.n;
        self.chunk = null;
    }

    /// Forget every position from `pos` on, and all of them if some before
    /// it are missing.
    pub fn rewind(self: *Drafter, pos: u32) void {
        const prepared_end = self.next + self.prepared;
        if (pos < self.first or pos > prepared_end + self.waiting) {
            self.first = pos;
            self.next = pos;
            self.prepared = 0;
            self.waiting = 0;
            return;
        }
        self.waiting = pos -| prepared_end;
        self.prepared = @min(self.prepared, pos -| self.next);
        self.next = @min(self.next, pos);
    }

    /// Make keys and values of the activations that wait.
    fn absorb(self: *Drafter, cmd: *command.CudaCommand) void {
        self.addContext(cmd, self.prepared);
        self.prepared = 0;
        if (self.waiting == 0) return;
        self.launch(cmd, .dflash_mix, .{ width / 32, divCeil(self.waiting, 8) }, &.{ &self.taps, &self.tap_mix, &self.mixed }, MixPush{ .tokens = self.waiting, .first = 0, .parts = n_layers, .stride = tap_rows * width });
        self.addContext(cmd, self.waiting);
        self.waiting = 0;
    }

    fn addContext(self: *Drafter, cmd: *command.CudaCommand, n: u32) void {
        if (n == 0) return;
        self.launch(cmd, .dflash_context, .{ n_layers * 4, divCeil(n, 8) }, &.{ &self.mixed, &self.context_norm, &self.context, &self.context_k_norm, &self.turns, &self.keys, &self.values }, ContextPush{ .tokens = n, .position = self.next });
        self.next += n;
        self.first = @max(self.first, self.next -| ring);
    }

    // ---- A draft --------------------------------------------------------------

    /// Record the launches that propose the tokens after `seed`, the token at
    /// `pos`, up to the head: its input is `rows` then, a row a proposal.
    pub fn record(self: *Drafter, cmd: *command.CudaCommand, target: Target, seed: u32, pos: u32) void {
        self.rewind(pos);
        self.absorb(cmd);
        const w = &self.work;
        // Every draft is waited for, so the copy of the last one is done.
        self.host_ids[0] = seed;
        buffer.uploadAsync(self.ctx, &w.ids, std.mem.sliceAsBytes(self.host_ids));
        const embed = [2]u32{ width, target.vocab };
        cmd.dispatch(target.embed_pipe, .{ width / 256, block_rows, 1 }, .{ 256, 1, 1 }, &.{ target.embed, &w.ids, &w.h }, &embed, @sizeOf(@TypeOf(embed)), 0);
        const start = @max(self.first, std.mem.alignForward(u32, pos -| window, 16));
        for (&self.layers) |*l| {
            self.launch(cmd, .dflash_project, .{ d_dyn / 16, 1 }, &.{ &w.h, &l.attn_norm, &l.attn_dyn, &w.x, &w.dyn }, ProjectPush{ .rows = d_dyn });
            self.launch(cmd, .dflash_qkv, .{ (width + 2 * d_kv) / 32, 1 }, &.{ &w.x, &l.attn_conv[0], &w.dyn, &l.q, &l.k, &l.v, &w.q, &w.k, &w.v }, .{});
            self.launch(cmd, .dflash_attention, .{ 2, block_rows / 2 }, &.{ &w.q, &w.k, &w.v, &l.q_norm, &l.k_norm, &self.turns, &l.keys, &l.values, &w.attended }, AttentionPush{ .position = pos, .start = start });
            self.launch(cmd, .dflash_out, .{ width / 32, 1 }, &.{ &w.attended, &l.out, &l.attn_conv[1], &self.after, &w.h }, .{});
            self.launch(cmd, .dflash_project, .{ d_dyn / 16, 1 }, &.{ &w.h, &l.ffn_norm, &l.ffn_dyn, &w.x, &w.dyn }, ProjectPush{ .rows = d_dyn });
            self.launch(cmd, .dflash_gate_up, .{ d_ff / 64, 1 }, &.{ &w.x, &l.ffn_conv[0], &w.dyn, &l.gate, &l.up, &w.act, &w.act_scale, &w.act_bias }, .{});
            self.launch(cmd, .dflash_down, .{ width / 32, 1 }, &.{ &w.act, &w.act_scale, &w.act_bias, &l.down, &l.ffn_conv[1], &self.after, &w.h }, .{});
        }
        self.launch(cmd, .dflash_project, .{ rank / 16, 1 }, &.{ &w.h, &self.out_norm, &self.selector, &w.x, &self.hidden }, ProjectPush{ .rows = rank });
    }

    /// Behind the head's scores of the first `vocab_rows` tokens, whose best
    /// four of every 256 are in work.best and best_row: send the candidates
    /// to the host. They are there once the command is waited for.
    pub fn finish(self: *Drafter, cmd: *command.CudaCommand, target: Target, vocab_rows: u32) void {
        const w = &self.work;
        self.launch(cmd, .dflash_top, .{ max_drafts, 1 }, &.{ &w.best, &w.best_row, target.head, &self.rows, &self.top }, TopPush{ .n = bestOf(vocab_rows), .rows = vocab_rows });
        buffer.downloadAsync(self.ctx, &w.result, std.mem.sliceAsBytes(self.host));
    }

    /// Pick the proposals after `seed` from the candidates, and how likely
    /// each is if those before it are right.
    pub fn pick(self: *const Drafter, seed: u32, tokens: *[max_drafts]u32, chance: *[max_drafts]f32) void {
        const r = &self.host[0];
        var before = seed;
        for (tokens, chance, r.hidden[1..], &r.top) |*token, *p, *hidden, *top| {
            var scores: [candidates]f32 = undefined;
            const wanted = weighted(self.predecessor, before, hidden);
            for (&scores, top) |*s, c| s.* = if (c.id < self.vocab) c.logit + follow(self.successor, c.id, &wanted) else -std.math.inf(f32);
            const best = std.mem.indexOfMax(f32, &scores);
            var total: f32 = 0;
            for (scores) |s| total += @exp(s - scores[best]);
            token.* = @min(top[best].id, self.vocab - 1);
            p.* = 1 / total;
            before = token.*;
        }
    }
};

/// Rows that lmq4_sample_top keeps of the first `rows` of the head.
fn bestOf(rows: u32) u32 {
    return divCeil(rows, 256) * 4;
}

const Lanes = @Vector(32, f32);
const row_bytes = rank / 32 * 34;

/// 32 values of a table's row, and what each is worth.
fn values32(table: []const u8, token: u32, block: usize) struct { Lanes, f32 } {
    const at = table[@as(usize, token) * row_bytes + block * 34 ..][0..34];
    const q: @Vector(32, i8) = @bitCast(at[2..34].*);
    const scale: f16 = @bitCast(std.mem.readInt(u16, at[0..2], .little));
    return .{ @floatFromInt(q), scale };
}

/// The table's row for `token`, each value times that of `hidden`.
fn weighted(table: []const u8, token: u32, hidden: *const [rank]f32) [rank / 32]Lanes {
    var out: [rank / 32]Lanes = undefined;
    for (&out, 0..) |*o, b| {
        const q, const scale = values32(table, token, b);
        o.* = q * @as(Lanes, @splat(scale)) * @as(Lanes, hidden[b * 32 ..][0..32].*);
    }
    return out;
}

fn follow(table: []const u8, token: u32, wanted: *const [rank / 32]Lanes) f32 {
    var sum: f32 = 0;
    for (wanted, 0..) |w, b| {
        const q, const scale = values32(table, token, b);
        sum += @reduce(.Add, q * w) * scale;
    }
    return sum;
}

/// cos and sin of position p times each of a head's 64 frequencies: for p up to
/// 1,023, then for the multiples of 1,024 up to `positions`.
fn rotations(allocator: std.mem.Allocator, positions: u32) ![][2]f32 {
    const half = d_head / 2;
    const coarse = divCeil(positions, 1024) + 1;
    const out = try allocator.alloc([2]f32, @as(usize, 1024 + coarse) * half);
    for (0..1024 + coarse) |i| {
        const position: f64 = @floatFromInt(if (i < 1024) i else (i - 1024) * 1024);
        for (0..half) |d| {
            const angle = position * std.math.pow(f64, rope_base, -@as(f64, @floatFromInt(2 * d)) / d_head);
            out[i * half + d] = .{ @floatCast(@cos(angle)), @floatCast(@sin(angle)) };
        }
    }
    return out;
}

/// The bytes of a tensor that has to have this type and shape.
pub fn tensorBytes(g: *const gguf.GGUFFile, mapped: []const u8, name: []const u8, kind: gguf.GGMLType, dims: []const u64) ![]const u8 {
    for (g.tensors.items) |info| {
        if (!std.mem.eql(u8, info.name, name)) continue;
        if (info.type_ != kind or info.n_dims != dims.len or !std.mem.eql(u64, info.dims[0..dims.len], dims)) return error.InvalidDraftTensor;
        const from: usize = @intCast(g.tensor_data_offset + info.offset);
        const size: usize = @intCast(info.sizeBytes());
        if (from > mapped.len or size > mapped.len - from) return error.InvalidDraftTensor;
        return mapped[from..][0..size];
    }
    return error.MissingDraftTensor;
}

fn divCeil(n: u32, d: u32) u32 {
    return (n + d - 1) / d;
}

test "positions the drafter knows follow the target's" {
    // Keys and values of 100 to 149, 20 rows of a prompt behind them, then 10 of verifies.
    const start: Drafter = .{ .allocator = std.testing.allocator, .ctx = null, .vocab = 1, .first = 100, .next = 150, .prepared = 20, .waiting = 10 };
    for ([_][5]u32{
        // position, then first, next, prepared, waiting
        .{ 180, 100, 150, 20, 10 }, // the next verify
        .{ 173, 100, 150, 20, 3 },
        .{ 170, 100, 150, 20, 0 },
        .{ 151, 100, 150, 1, 0 },
        .{ 150, 100, 150, 0, 0 },
        .{ 120, 100, 120, 0, 0 }, // a prompt that repeats the text up to there
        .{ 100, 100, 100, 0, 0 },
        .{ 181, 181, 181, 0, 0 }, // a gap
        .{ 99, 99, 99, 0, 0 }, // another text
    }) |case| {
        var d = start;
        d.rewind(case[0]);
        try std.testing.expectEqual(case[1..].*, [4]u32{ d.first, d.next, d.prepared, d.waiting });
    }
}

test "a prompt keeps what the drafter has of the text it repeats" {
    var text: [40]u32 = @splat(no_token);
    // A prompt of 10 tokens and a reply of 6, the last of which no verify ran.
    const said = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    var d: Drafter = .{ .allocator = std.testing.allocator, .ctx = null, .vocab = 1, .text = &text };
    d.startText(said[0..10]);
    d.prepared = 10;
    d.addText(said[10..15]);
    try std.testing.expectEqual(@as(u32, 15), d.end());
    // The next turn repeats it all; another branches off at the reply's third token.
    const start = d;
    d.startText(&(said ++ [_]u32{ 20, 21, 22 }));
    try std.testing.expectEqual(.{ 10, 5 }, .{ d.prepared, d.waiting });
    try std.testing.expectEqual(@as(u32, 22), text[18]);
    d = start;
    d.startText(&(said[0..12].* ++ [_]u32{ 30, 31 }));
    try std.testing.expectEqual(.{ 10, 2, 30 }, .{ d.prepared, d.waiting, text[12] });
    // Its first ten tokens again: the rest is forgotten.
    d.startText(said[0..10]);
    try std.testing.expectEqual(@as(u32, 10), d.end());
    d.startText(&.{ 9, 9 });
    try std.testing.expectEqual(.{ 0, 0, 0 }, .{ d.first, d.end(), d.waiting });
}

test "a rotation comes from two table entries" {
    const turns = try rotations(std.testing.allocator, 393_216);
    defer std.testing.allocator.free(turns);
    for ([_]u32{ 0, 1023, 1024, 200_001, 393_215 }) |p| for ([_]usize{ 0, 1, 40, 63 }) |d| {
        const a = turns[(p & 1023) * 64 + d];
        const b = turns[(1024 + (p >> 10)) * 64 + d];
        const angle = @as(f64, @floatFromInt(p)) * std.math.pow(f64, rope_base, -@as(f64, @floatFromInt(2 * d)) / d_head);
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(@cos(angle))), a[0] * b[0] - a[1] * b[1], 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(@sin(angle))), a[0] * b[1] + a[1] * b[0], 1e-6);
    };
}

test "a proposal is the candidate that follows best" {
    const vocab = 40;
    const table = try std.testing.allocator.alloc(u8, vocab * row_bytes);
    defer std.testing.allocator.free(table);
    // Token t's row is 1.0 at column t and 0 elsewhere.
    for (0..vocab) |t| for (0..rank / 32) |b| {
        const at = table[t * row_bytes + b * 34 ..][0..34];
        std.mem.writeInt(u16, at[0..2], @bitCast(@as(f16, 1.0 / 64.0)), .little);
        for (at[2..], 0..) |*v, i| v.* = if (b * 32 + i == t) 64 else 0;
    };
    const successor = try std.testing.allocator.dupe(u8, table);
    defer std.testing.allocator.free(successor);
    // After token 3, token 7 gains 5: 3's row asks for column 7.
    for (table[3 * row_bytes ..][0 .. rank / 32 * 34], 0..) |*v, i| v.* = if (i == 2 + 7) 64 else if (i % 34 < 2) v.* else 0;
    var results = [1]Result{undefined};
    for (&results[0].hidden) |*h| h.* = @splat(5);
    for (&results[0].top, 0..) |*top, e| for (top, 0..) |*c, i| {
        c.* = .{ .id = @intCast((e * 11 + i) % vocab), .logit = @as(f32, @floatFromInt(candidates - i)) / 8 };
    };
    var d: Drafter = .{ .allocator = std.testing.allocator, .ctx = null, .vocab = vocab, .predecessor = table, .successor = successor, .host = &results };
    var tokens: [max_drafts]u32 = undefined;
    var chance: [max_drafts]f32 = undefined;
    d.pick(3, &tokens, &chance);
    try std.testing.expectEqual(@as(u32, 7), tokens[0]); // 9/8 + 5 against 16/8
    try std.testing.expectEqual(@as(u32, 11), tokens[1]); // 7's row asks for column 7, no candidate's: the best logit
    try std.testing.expect(chance[0] > 0.8 and chance[0] < 0.95);
    try std.testing.expect(chance[1] < chance[0]);
}
