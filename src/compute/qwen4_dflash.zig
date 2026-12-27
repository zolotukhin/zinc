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
//! Every request slot has a text of its own, with its keys and values, and a
//! draft takes several texts in the same launches. No position sees those after
//! it, so a draft for many texts can stop after three proposals each, or one.
//!
//! The target checks every proposal (ForwardCuda.q4MtpVerify), so a drafter
//! changes how fast the tokens come, not which. Its matrices therefore run as
//! a 4-bit copy of the file's 8-bit ones, made on the GPU as it loads.
//! @section Inference Runtime
const std = @import("std");
const host_io = @import("host_io");
const gguf = @import("../model/gguf.zig");
const drafter_file = @import("../model/qwen4_drafter_file.zig");
const buffer = @import("../cuda/buffer.zig");
const command = @import("../cuda/command.zig");
const pipeline = @import("../cuda/pipeline.zig");
const shim = @import("../cuda/c.zig").shim;

const Buffer = buffer.CudaBuffer;
const none = Buffer{ .handle = null, .size = 0 };
const f4 = @sizeOf(f32);

const n_layers = drafter_file.n_layers;
const width = drafter_file.width;
const d_ff = drafter_file.d_ff;
const d_head = drafter_file.d_head;
const d_kv = drafter_file.d_kv;
const d_dyn = 512;
const rank = drafter_file.rank;
const row_bytes = drafter_file.row_bytes;
const block_rows = drafter_file.block_rows;
pub const tensorBytes = drafter_file.tensorBytes;
/// Tokens a draft proposes at most.
pub const max_drafts = block_rows - 1;
/// Candidates for each token, best first, from the target's head.
const candidates = drafter_file.candidates;
/// 2,048 columns of a row in 4 bits (qwen4_dflash.cu).
const record_bytes = 1152;
const tap_layers = drafter_file.tap_layers;
const mask_token = drafter_file.mask_token;
const rope_base = drafter_file.rope_base;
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
/// Texts of a draft at most, one of each request slot (qwen4_dflash.cu).
pub const max_texts = 8;
const no_slot = std.math.maxInt(u32);
/// Rows that a launch of dflash_context takes from anywhere.
const context_rows = 32;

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
const TextPush = extern struct { length: u32 };
const ProjectPush = extern struct { rows: u32, skip: u32 = 0, length: u32 };
const Place = extern struct { position: u32 = 0, start: u32 = 0, slot: u32 = 0 };
const AttentionPush = extern struct { capacity: u32 = ring, length: u32, text: [max_texts]Place = @splat(.{}) };
const MixPush = extern struct { tokens: u32, first: u32, parts: u32, stride: u32 };
const ContextPush = extern struct { tokens: u32, run: u32 = 0, capacity: u32 = ring, row: [context_rows]Row = @splat(.{}) };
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
/// What a draft sends back for each text of eight rows: first all texts' Hidden, then their Top.
const Hidden = [block_rows][rank]f32;
const Top = [max_drafts][candidates]Candidate;
const result_bytes = @sizeOf(Hidden) + @sizeOf(Top);

/// A token of a request slot's text.
pub const Row = extern struct { slot: u32 = no_slot, position: u32 = 0 };

/// How a draft lies in the launches' rows. Each text has one for the token that
/// it starts from and one for each to propose after that; sets of eight rows,
/// of one text or several, run together (qwen4_dflash.cu).
const Shape = struct {
    texts: u32 = 0,
    /// Rows of a text: 8, 4 or 2.
    length: u32 = block_rows,

    fn sets(self: Shape) u32 {
        return divCeil(self.texts * self.length, block_rows);
    }

    fn proposals(self: Shape) u32 {
        return self.texts * (self.length - 1);
    }
};

/// Where a draft starts: the last token of a slot's text.
pub const Seed = struct { slot: u32, position: u32, token: u32 };

/// What the drafter has of a request slot's text.
const Text = struct {
    /// The token at each position that it was shown or told of.
    tokens: []u32 = &.{},
    /// Positions [first, next) have keys and values. The activations of the
    /// `waiting` ones after them are in `taps`.
    first: u32 = 0,
    next: u32 = 0,
    waiting: u32 = 0,

    /// The position after the last whose activations are here.
    fn end(self: *const Text) u32 {
        return self.next + self.waiting;
    }
};

/// The tokens of a prompt that the target runs now.
const Prompt = struct {
    slot: u32,
    /// The positions [from, end) of those that a draft can see: a row of
    /// `mixed` for each.
    from: u32,
    end: u32,
    /// The next position that each layer of tap_layers comes to.
    at: [n_layers]u32,

    /// The `n` tokens at `pos` of a prompt of `total`, if a draft can see any.
    fn of(slot: u32, pos: u32, n: u32, total: u32) ?Prompt {
        const from = @max(pos, total -| prompt_rows);
        return if (from < pos + n) .{ .slot = slot, .from = from, .end = pos + n, .at = @splat(pos) } else null;
    }

    /// Tap `i` has its input for the next `n` tokens.
    /// @returns Which of them a draft can see: the first one's place among the
    /// `n` and in `mixed`, and how many; null if none.
    fn take(self: *Prompt, i: usize, n: u32) ?struct { skip: u32, row: u32, n: u32 } {
        const pos = self.at[i];
        self.at[i] += n;
        const first = @max(self.from, pos);
        const stop = @min(self.end, pos + n);
        return if (first < stop) .{ .skip = first - pos, .row = first - self.from, .n = stop - first } else null;
    }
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
    /// Views into buffers of `work` that several launches share. The head's
    /// input is `rows`: those of a text's proposals after the text's before.
    after: Buffer = none,
    rows: Buffer = none,
    /// Where dflash_top writes with a draft of one set, two, and so on.
    top: [max_texts]Buffer = @splat(none),
    keys: Buffer = none,
    values: Buffer = none,
    turns: Buffer = none,
    /// [n_layers][tap_rows][width]: activations of the target.
    taps: Buffer = none,
    /// Whose activations the first `tapped` rows of `taps` are, and those of
    /// the `opened` ones after them, which the pass in flight writes.
    tap_of: [tap_rows]Row = @splat(.{}),
    tapped: u32 = 0,
    opened: u32 = 0,
    open: [n_layers]Buffer = @splat(none),
    /// [prompt_rows][width]: activations of the five layers in one.
    mixed: Buffer = none,
    prompt: ?Prompt = null,
    work: Work = .{},
    /// The last draft, and its results.
    shape: Shape = .{},
    host: []f32 = &.{},
    /// The tokens a draft starts from: the last one, then masks.
    host_ids: []u32 = &.{},
    /// Which token follows which: a row a token of `rank` 8-bit values in blocks.
    predecessor: []u8 = &.{},
    successor: []u8 = &.{},
    /// One of each request slot.
    texts: []Text = &.{},

    /// The drafter in the file at `path`, for `slots` texts of up to `max_ctx` tokens.
    pub fn init(allocator: std.mem.Allocator, ctx: ?*shim.CudaCtx, path: []const u8, vocab: u32, max_ctx: u32, slots: u32) !Drafter {
        if (slots == 0 or slots > max_texts) return error.TooManyDraftTexts;
        const file = try std.Io.Dir.cwd().openFile(host_io.io, path, .{});
        defer file.close(host_io.io);
        const stat = try file.stat(host_io.io);
        const mapped = try std.posix.mmap(null, stat.size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, file.handle, 0);
        defer std.posix.munmap(mapped);
        var g = try gguf.parse(mapped, allocator);
        defer g.deinit();
        try drafter_file.check(&g);

        var self: Drafter = .{ .allocator = allocator, .ctx = ctx, .vocab = vocab };
        errdefer self.deinit();
        inline for (kernel_names, 0..) |name, i|
            self.pipes[i] = try pipeline.createPipeline(ctx, @import("cuda_kernels.zig").source, name);
        try self.loadWeights(&g, mapped);
        self.predecessor = try allocator.dupe(u8, try tensorBytes(&g, mapped, "selector_predecessor.weight", .q8_0, &.{ rank, vocab }));
        self.successor = try allocator.dupe(u8, try tensorBytes(&g, mapped, "selector_successor.weight", .q8_0, &.{ rank, vocab }));
        self.texts = try allocator.alloc(Text, slots);
        @memset(self.texts, .{});
        for (self.texts) |*t| {
            t.tokens = try allocator.alloc(u32, @as(usize, max_ctx) + tap_rows);
            @memset(t.tokens, no_token);
        }
        try self.createBuffers(max_ctx);
        return self;
    }

    pub fn deinit(self: *Drafter) void {
        self.dropTaps();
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
        for (&self.top) |*b| buffer.freeBuffer(b);
        buffer.freeBuffer(&self.records);
        buffer.freeBuffer(&self.vectors);
        for (&self.pipes) |*p| pipeline.freePipeline(p);
        if (self.host.len != 0) buffer.freeHost(self.host);
        if (self.host_ids.len != 0) buffer.freeHost(self.host_ids);
        self.allocator.free(self.predecessor);
        self.allocator.free(self.successor);
        for (self.texts) |*t| self.allocator.free(t.tokens);
        self.allocator.free(self.texts);
        self.* = undefined;
    }

    /// Device memory it holds (native_memory_estimate.qwen4DrafterBytes).
    pub fn deviceBytes(self: *const Drafter) usize {
        var total: usize = 0;
        for ([_]*const Buffer{ &self.records, &self.vectors, &self.keys, &self.values, &self.taps, &self.mixed, &self.turns }) |b| total += b.size;
        inline for (@typeInfo(Work).@"struct".field_names) |field| total += @field(self.work, field).size;
        return total;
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
        const texts = self.texts.len;
        // A layer's launches find a slot's part n_layers rings further on for each slot before it.
        const ring_bytes = ring * d_kv * @sizeOf(f16);
        self.keys = try buffer.createBuffer(ctx, texts * n_layers * ring_bytes);
        self.values = try buffer.createBuffer(ctx, texts * n_layers * ring_bytes);
        for (&self.layers, 0..) |*l, i| {
            l.keys = try buffer.aliasBuffer(&self.keys, i * ring_bytes, self.keys.size - i * ring_bytes);
            l.values = try buffer.aliasBuffer(&self.values, i * ring_bytes, self.values.size - i * ring_bytes);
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
            .result = result_bytes,
        };
        inline for (@typeInfo(Work).@"struct".field_names) |field|
            @field(self.work, field) = try buffer.createBuffer(ctx, texts * @field(sizes, field));
        self.after = try buffer.aliasBuffer(&self.work.dyn, d_dyn / 2 * f4, self.work.dyn.size - d_dyn / 2 * f4);
        self.rows = try buffer.aliasBuffer(&self.work.x, 0, texts * max_drafts * width * f4);
        for (self.top[0..texts], 1..) |*top, n| top.* = try buffer.aliasBuffer(&self.work.result, n * @sizeOf(Hidden), n * @sizeOf(Top));
        self.host = try buffer.allocHost(f32, texts * result_bytes / f4);
        self.host_ids = try buffer.allocHost(u32, texts * block_rows);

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

    fn launch(self: *const Drafter, cmd: *command.CudaCommand, kernel: Kernel, grid: [3]u32, args: []const *const Buffer, push: anytype) void {
        const block: u32 = switch (kernel) {
            .dflash_attention => 512,
            .dflash_top => 1024,
            else => 256,
        };
        const p = push;
        cmd.dispatch(self.pipe(kernel), grid, .{ block, 1, 1 }, args, if (@sizeOf(@TypeOf(p)) == 0) null else &p, @sizeOf(@TypeOf(p)), 0);
    }

    // ---- The target's activations -----------------------------------------

    /// A prompt of `tokens` starts in `slot`, or its end: what the drafter has
    /// of the text before holds as far as the prompt repeats it.
    pub fn startText(self: *Drafter, slot: u32, tokens: []const u32) void {
        const t = &self.texts[slot];
        const n = @min(tokens.len, t.tokens.len);
        const same = std.mem.indexOfDiff(u32, t.tokens[0..n], tokens[0..n]) orelse n;
        self.rewind(slot, @min(t.end(), @as(u32, @intCast(same))));
        @memcpy(t.tokens[same..n], tokens[same..n]);
    }

    /// The target runs these tokens after what `cmd` holds: where the drafter's
    /// layers of it leave their input (tap), a row a token. A slot's tokens are
    /// neighbours at consecutive positions; what the drafter had of its text
    /// from the first on no longer holds, and after a gap that text starts over.
    pub fn openTaps(self: *Drafter, cmd: *command.CudaCommand, rows: []const Row) !void {
        self.dropTaps();
        self.prompt = null;
        if (rows.len > tap_rows) return error.DraftTapsTooLong;
        for (rows, 0..) |row, i| {
            if (i > 0 and rows[i - 1].slot == row.slot) {
                std.debug.assert(rows[i - 1].position + 1 == row.position);
                continue;
            }
            const t = &self.texts[row.slot];
            if (row.position > t.end()) @memset(t.tokens[t.end()..row.position], no_token);
            self.rewind(row.slot, row.position);
        }
        if (self.tapped + rows.len > tap_rows) try self.absorb(cmd);
        for (&self.open, 0..) |*view, i|
            view.* = try buffer.aliasBuffer(&self.taps, (i * tap_rows + self.tapped) * width * f4, rows.len * width * f4);
        @memcpy(self.tap_of[self.tapped..][0..rows.len], rows);
        self.opened = @intCast(rows.len);
    }

    /// Where the target's layer `layer` writes its input, or null.
    pub fn tap(self: *const Drafter, layer: u32) ?*const Buffer {
        if (self.opened == 0) return null;
        const i = std.mem.indexOfScalar(u32, &tap_layers, layer) orelse return null;
        return &self.open[i];
    }

    /// Of the tokens of `slot` that openTaps was for, the first ones stay: `tokens`.
    pub fn keepTaps(self: *Drafter, slot: u32, tokens: []const u32) void {
        const t = &self.texts[slot];
        @memcpy(t.tokens[t.end()..][0..tokens.len], tokens);
        t.waiting += @intCast(tokens.len);
    }

    /// Every slot's tokens that stay are known, and the launches that write
    /// their activations recorded. The rest is forgotten.
    pub fn closeTaps(self: *Drafter) void {
        self.settleTaps();
        self.dropTaps();
    }

    fn settleTaps(self: *Drafter) void {
        for (self.tap_of[self.tapped..][0..self.opened]) |*row| if (row.position >= self.texts[row.slot].end()) {
            row.slot = no_slot;
        };
        self.tapped += self.opened;
        self.opened = 0;
        while (self.tapped > 0 and self.tap_of[self.tapped - 1].slot == no_slot) self.tapped -= 1;
    }

    /// Forget the pass that openTaps was for.
    pub fn dropTaps(self: *Drafter) void {
        for (&self.open) |*view| buffer.freeBuffer(view);
        self.opened = 0;
    }

    /// The target runs the `n` tokens at `pos` of a prompt of `total` tokens
    /// from here on in `slot`, and shows its layers' input to promptTap: in one
    /// pass, or layer by layer in several chunks (prefillSpan).
    pub fn openPrompt(self: *Drafter, slot: u32, pos: u32, n: u32, total: u32) void {
        self.dropTaps();
        self.rewind(slot, pos);
        self.prompt = .of(slot, pos, n, total);
        if (self.prompt) |p| self.rewind(slot, p.from);
    }

    /// The target's layer `layer` has its input for the prompt's next `n`
    /// tokens in `x`.
    pub fn promptTap(self: *Drafter, cmd: *command.CudaCommand, layer: u32, x: *const Buffer, n: u32) !void {
        const p = if (self.prompt) |*p| p else return;
        const i = std.mem.indexOfScalar(u32, &tap_layers, layer) orelse return;
        // Both use `mixed`, and the text's rows before the prompt come first.
        if (i == 0) try self.absorb(cmd);
        const seen = p.take(i, n) orelse return;
        const row = width * f4;
        var from = try buffer.aliasBuffer(x, @as(usize, seen.skip) * row, @as(usize, seen.n) * row);
        defer buffer.freeBuffer(&from);
        var mixed = try buffer.aliasBuffer(&self.mixed, @as(usize, seen.row) * row, @as(usize, seen.n) * row);
        defer buffer.freeBuffer(&mixed);
        self.launch(cmd, .dflash_mix, .{ width / 32, divCeil(seen.n, 8), 1 }, &.{ &from, &self.tap_mix, &mixed }, MixPush{ .tokens = seen.n, .first = @intCast(i), .parts = 1, .stride = 0 });
        if (i + 1 < n_layers) return;
        const t = &self.texts[p.slot];
        std.debug.assert(t.next == p.from + seen.row and t.waiting == 0);
        var push = ContextPush{ .tokens = seen.n, .run = 1 };
        push.row[0] = .{ .slot = p.slot, .position = t.next };
        self.addContext(cmd, &mixed, push);
        t.next += seen.n;
        t.first = @max(t.first, t.next -| ring);
        if (t.next == p.end) self.prompt = null;
    }

    /// Forget every position of a slot's text from `pos` on, and all of them if
    /// some before it are missing.
    pub fn rewind(self: *Drafter, slot: u32, pos: u32) void {
        const t = &self.texts[slot];
        const missing = pos < t.first or pos > t.end();
        for (self.tap_of[0..self.tapped]) |*row| if (row.slot == slot and (missing or row.position >= pos)) {
            row.slot = no_slot;
        };
        while (self.tapped > 0 and self.tap_of[self.tapped - 1].slot == no_slot) self.tapped -= 1;
        if (missing) {
            t.first = pos;
            t.next = pos;
        }
        t.waiting = pos -| t.next;
        t.next = @min(t.next, pos);
    }

    /// Make keys and values of the activations that wait.
    fn absorb(self: *Drafter, cmd: *command.CudaCommand) !void {
        if (self.tapped == 0) return;
        const rows = self.tap_of[0..self.tapped];
        self.launch(cmd, .dflash_mix, .{ width / 32, divCeil(self.tapped, 8), 1 }, &.{ &self.taps, &self.tap_mix, &self.mixed }, MixPush{ .tokens = self.tapped, .first = 0, .parts = n_layers, .stride = tap_rows * width });
        const run = for (rows[1..], 1..) |row, i| {
            if (row.slot != rows[0].slot or row.position != rows[0].position + i) break false;
        } else true;
        if (run) {
            var push = ContextPush{ .tokens = self.tapped, .run = 1 };
            push.row[0] = rows[0];
            self.addContext(cmd, &self.mixed, push);
        } else {
            var at: u32 = 0;
            while (at < self.tapped) : (at += context_rows) {
                const n = @min(self.tapped - at, context_rows);
                var push = ContextPush{ .tokens = n };
                @memcpy(push.row[0..n], rows[at..][0..n]);
                var from = try buffer.aliasBuffer(&self.mixed, @as(usize, at) * width * f4, @as(usize, n) * width * f4);
                defer buffer.freeBuffer(&from);
                self.addContext(cmd, &from, push);
            }
        }
        for (self.texts) |*t| {
            t.next += t.waiting;
            t.waiting = 0;
            t.first = @max(t.first, t.next -| ring);
        }
        self.tapped = 0;
    }

    fn addContext(self: *Drafter, cmd: *command.CudaCommand, x: *const Buffer, push: ContextPush) void {
        self.launch(cmd, .dflash_context, .{ n_layers * 4, divCeil(push.tokens, 8), 1 }, &.{ x, &self.context_norm, &self.context, &self.context_k_norm, &self.turns, &self.keys, &self.values }, push);
    }

    // ---- A draft --------------------------------------------------------------

    /// Record the launches that propose the `length` - 1 tokens after each of
    /// `seeds`, up to the head: its input is `rows` then, a row a proposal,
    /// text by text. `length` is 8, 4 or 2.
    pub fn record(self: *Drafter, cmd: *command.CudaCommand, target: Target, seeds: []const Seed, length: u32) !void {
        self.shape = .{ .texts = @intCast(seeds.len), .length = length };
        const n = self.shape.sets();
        for (seeds) |s| self.rewind(s.slot, s.position);
        try self.absorb(cmd);
        const w = &self.work;
        // Every draft is waited for, so the copy of the last one is done.
        const ids = self.host_ids[0 .. n * block_rows];
        @memset(ids, mask_token);
        for (seeds, 0..) |s, i| ids[i * length] = s.token;
        buffer.uploadAsync(self.ctx, &w.ids, std.mem.sliceAsBytes(ids));
        const embed = [2]u32{ width, target.vocab };
        cmd.dispatch(target.embed_pipe, .{ width / 256, n * block_rows, 1 }, .{ 256, 1, 1 }, &.{ target.embed, &w.ids, &w.h }, &embed, @sizeOf(@TypeOf(embed)), 0);
        // A text that only fills the last set up sees nothing but itself.
        var places = AttentionPush{ .length = length };
        for (seeds, places.text[0..seeds.len]) |s, *place|
            place.* = .{ .position = s.position, .start = @max(self.texts[s.slot].first, std.mem.alignForward(u32, s.position -| window, 16)), .slot = s.slot };
        const text = TextPush{ .length = length };
        for (&self.layers) |*l| {
            self.launch(cmd, .dflash_project, .{ n, d_dyn / 16, 1 }, &.{ &w.h, &l.attn_norm, &l.attn_dyn, &w.x, &w.dyn }, ProjectPush{ .rows = d_dyn, .length = length });
            self.launch(cmd, .dflash_qkv, .{ n, (width + 2 * d_kv) / 32, 1 }, &.{ &w.x, &l.attn_conv[0], &w.dyn, &l.q, &l.k, &l.v, &w.q, &w.k, &w.v }, text);
            self.launch(cmd, .dflash_attention, .{ 2, length / 2, n * block_rows / length }, &.{ &w.q, &w.k, &w.v, &l.q_norm, &l.k_norm, &self.turns, &l.keys, &l.values, &w.attended }, places);
            self.launch(cmd, .dflash_out, .{ n, width / 32, 1 }, &.{ &w.attended, &l.out, &l.attn_conv[1], &self.after, &w.h }, text);
            self.launch(cmd, .dflash_project, .{ n, d_dyn / 16, 1 }, &.{ &w.h, &l.ffn_norm, &l.ffn_dyn, &w.x, &w.dyn }, ProjectPush{ .rows = d_dyn, .length = length });
            self.launch(cmd, .dflash_gate_up, .{ n, d_ff / 64, 1 }, &.{ &w.x, &l.ffn_conv[0], &w.dyn, &l.gate, &l.up, &w.act, &w.act_scale, &w.act_bias }, text);
            self.launch(cmd, .dflash_down, .{ n, width / 32, 1 }, &.{ &w.act, &w.act_scale, &w.act_bias, &l.down, &l.ffn_conv[1], &self.after, &w.h }, text);
        }
        self.launch(cmd, .dflash_project, .{ n, rank / 16, 1 }, &.{ &w.h, &self.out_norm, &self.selector, &self.rows, &w.result }, ProjectPush{ .rows = rank, .skip = 1, .length = length });
    }

    /// Behind the head's scores of the first `vocab_rows` tokens for the draft's
    /// rows, whose best four of every 256 are in work.best and best_row: send the
    /// candidates to the host. They are there once the command is waited for.
    pub fn finish(self: *Drafter, cmd: *command.CudaCommand, target: Target, vocab_rows: u32) void {
        const w = &self.work;
        const n_sets = self.shape.sets();
        const n = self.shape.proposals();
        self.launch(cmd, .dflash_top, .{ n, 1, 1 }, &.{ &w.best, &w.best_row, target.head, &self.rows, &self.top[n_sets - 1] }, TopPush{ .n = bestOf(vocab_rows), .rows = vocab_rows });
        const bytes = std.mem.sliceAsBytes(self.host);
        buffer.downloadAsync(self.ctx, &w.result, bytes[0 .. n_sets * @sizeOf(Hidden) + n * @sizeOf([candidates]Candidate)]);
    }

    /// Rows that the head scores for the draft.
    pub fn proposals(self: *const Drafter) u32 {
        return self.shape.proposals();
    }

    /// Sets of eight rows that the draft had: they are what it costs.
    pub fn sets(self: *const Drafter) u32 {
        return self.shape.sets();
    }

    /// The buffers of some of the rows that the head scores.
    pub const HeadPart = struct {
        rows: Buffer,
        best: Buffer,
        best_row: Buffer,

        pub fn deinit(self: *HeadPart) void {
            inline for (.{ &self.rows, &self.best, &self.best_row }) |b| buffer.freeBuffer(b);
        }
    };

    /// Rows [first, first + n). `vocab_rows`: the first tokens of the vocabulary
    /// that the head scores.
    pub fn headPart(self: *const Drafter, first: usize, n: usize, vocab_rows: u32) !HeadPart {
        const row = width * f4;
        const best = @as(usize, bestOf(vocab_rows)) * f4;
        var part: HeadPart = .{ .rows = try buffer.aliasBuffer(&self.rows, first * row, n * row), .best = none, .best_row = none };
        errdefer part.deinit();
        part.best = try buffer.aliasBuffer(&self.work.best, first * best, n * best);
        part.best_row = try buffer.aliasBuffer(&self.work.best_row, first * best, n * best);
        return part;
    }

    /// The text of `slot` up to `token` at `pos`, which no pass has decoded yet.
    /// A position whose token the drafter does not know has no word there.
    pub fn textTo(self: *Drafter, slot: u32, pos: u32, token: u32) []const u32 {
        const t = &self.texts[slot];
        if (pos > t.end()) @memset(t.tokens[t.end()..pos], no_token);
        t.tokens[pos] = token;
        return t.tokens[0 .. pos + 1];
    }

    /// Pick the proposals after `seed`, the draft's text `i`, from their
    /// candidates, and how likely each is if those before it are right.
    /// @returns How many there are.
    pub fn pick(self: *const Drafter, i: usize, seed: u32, tokens: *[max_drafts]u32, chance: *[max_drafts]f32) u32 {
        const all: []const u8 = std.mem.sliceAsBytes(self.host);
        const n = self.shape.length - 1;
        const seen: [*]const [rank]f32 = @ptrCast(@alignCast(all[i * (n + 1) * @sizeOf([rank]f32) ..].ptr));
        const best_of: [*]const [candidates]Candidate = @ptrCast(@alignCast(all[self.shape.sets() * @sizeOf(Hidden) + i * n * @sizeOf([candidates]Candidate) ..].ptr));
        var before = seed;
        for (tokens[0..n], chance[0..n], seen[1 .. n + 1], best_of[0..n]) |*token, *p, *hidden, *top| {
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
        return n;
    }
};

/// Rows that lmq4_sample_top keeps of the first `rows` of the head.
fn bestOf(rows: u32) u32 {
    return divCeil(rows, 256) * 4;
}

const Lanes = @Vector(32, f32);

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

fn divCeil(n: u32, d: u32) u32 {
    return (n + d - 1) / d;
}

fn testDrafter(texts: []Text) Drafter {
    return .{ .allocator = std.testing.allocator, .ctx = null, .vocab = 1, .texts = texts };
}

/// A pass's tokens as openTaps, keepTaps and closeTaps note them: `kept` of
/// `rows` tokens from the end of each slot's text on.
fn testPass(d: *Drafter, slots: []const u32, rows: u32, kept: []const []const u32) void {
    for (slots) |slot| for (0..rows) |i| {
        d.tap_of[d.tapped + d.opened] = .{ .slot = slot, .position = d.texts[slot].end() + @as(u32, @intCast(i)) };
        d.opened += 1;
    };
    for (slots, kept) |slot, tokens| d.keepTaps(slot, tokens);
    d.settleTaps();
}

test "positions the drafter knows follow the target's" {
    for ([_][4]u32{
        // position, then first, next, waiting
        .{ 160, 100, 150, 10 }, // the next verify
        .{ 153, 100, 150, 3 },
        .{ 150, 100, 150, 0 },
        .{ 120, 100, 120, 0 }, // a prompt that repeats the text up to there
        .{ 100, 100, 100, 0 },
        .{ 161, 161, 161, 0 }, // a gap
        .{ 99, 99, 99, 0 }, // another text
    }) |case| {
        // Keys and values of 100 to 149, and 10 rows of verifies behind them,
        // next to another slot's.
        var texts = [_]Text{ .{ .first = 100, .next = 150, .waiting = 10 }, .{ .next = 7, .waiting = 1 } };
        var d = testDrafter(&texts);
        for (0..10) |i| d.tap_of[i] = .{ .slot = 0, .position = @intCast(150 + i) };
        d.tap_of[10] = .{ .slot = 1, .position = 7 };
        d.tapped = 11;
        d.rewind(0, case[0]);
        const t = texts[0];
        try std.testing.expectEqual(case[1..].*, [3]u32{ t.first, t.next, t.waiting });
        try std.testing.expectEqual(@as(u32, 11), d.tapped);
        for (d.tap_of[0..10], 0..) |row, i| try std.testing.expectEqual(if (i < t.waiting) @as(u32, 0) else no_slot, row.slot);
        // The other slot starts over: nothing waits behind the first one's rows.
        d.rewind(1, 0);
        try std.testing.expectEqual(t.waiting, d.tapped);
    }
}

test "a pass leaves the rows of the tokens that stay" {
    var tokens: [3][16]u32 = @splat(@splat(no_token));
    var texts: [3]Text = undefined;
    for (&texts, &tokens) |*t, *of| t.* = .{ .tokens = of };
    var d = testDrafter(&texts);
    testPass(&d, &.{ 2, 0 }, 3, &.{ &.{ 21, 22, 23 }, &.{5} });
    // Slot 0's last two rows are free again, and slot 2's wrong ones are nobody's.
    try std.testing.expectEqual(@as(u32, 4), d.tapped);
    testPass(&d, &.{ 2, 0 }, 2, &.{ &.{24}, &.{ 6, 7 } });
    try std.testing.expectEqual(@as(u32, 8), d.tapped);
    const expected = [_]Row{
        .{ .slot = 2, .position = 0 }, .{ .slot = 2, .position = 1 },       .{ .slot = 2, .position = 2 }, .{ .slot = 0, .position = 0 },
        .{ .slot = 2, .position = 3 }, .{ .slot = no_slot, .position = 4 }, .{ .slot = 0, .position = 1 }, .{ .slot = 0, .position = 2 },
    };
    try std.testing.expectEqualSlices(Row, &expected, d.tap_of[0..8]);
    try std.testing.expectEqual(.{ 3, 0, 4 }, .{ texts[0].end(), texts[1].end(), texts[2].end() });
    try std.testing.expectEqualSlices(u32, &.{ 21, 22, 23, 24 }, tokens[2][0..4]);
}

test "a prompt keeps what the drafter has of the text it repeats" {
    var text: [40]u32 = @splat(no_token);
    // A prompt of 10 tokens and a reply of 6, the last of which no verify ran.
    const said = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    var texts = [_]Text{.{ .tokens = &text }};
    var d = testDrafter(&texts);
    const t = &texts[0];
    d.startText(0, said[0..10]);
    t.next = 10;
    testPass(&d, &.{0}, 5, &.{said[10..15]});
    try std.testing.expectEqual(@as(u32, 15), t.end());
    // The next turn repeats it all; another branches off at the reply's third token.
    d.startText(0, &(said ++ [_]u32{ 20, 21, 22 }));
    try std.testing.expectEqual(.{ 10, 5, 22 }, .{ t.next, t.waiting, text[18] });
    d.startText(0, &(said[0..12].* ++ [_]u32{ 30, 31 }));
    try std.testing.expectEqual(.{ 10, 2, 30 }, .{ t.next, t.waiting, text[12] });
    // Its first nine tokens again: the rest is forgotten.
    d.startText(0, said[0..9]);
    try std.testing.expectEqual(.{ 9, 0 }, .{ t.next, d.tapped });
    d.startText(0, &.{ 9, 9 });
    try std.testing.expectEqual(.{ 0, 0 }, .{ t.first, t.end() });
}

test "a draft sees the last tokens of a prompt, however it is read" {
    // The last 5,000 of 6,000 tokens: in one pass, and in chunks of 2,048 that
    // each layer takes one after another.
    for ([_][]const u32{ &.{5000}, &.{ 2048, 2048, 904 } }) |chunks| {
        var p = Prompt.of(0, 1000, 5000, 6000).?;
        for (0..n_layers) |i| {
            var pos: u32 = 1000;
            var row: u32 = 0;
            for (chunks) |n| {
                if (p.take(i, n)) |seen| {
                    try std.testing.expectEqual(.{ row, 3952 + row }, .{ seen.row, pos + seen.skip });
                    row += seen.n;
                }
                pos += n;
            }
            try std.testing.expectEqual(prompt_rows, row);
        }
    }
    // Nothing of a pass that ends before them.
    try std.testing.expectEqual(null, Prompt.of(0, 0, 3952, 6000));
    try std.testing.expectEqual(3952, Prompt.of(0, 0, 3953, 6000).?.from);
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
    // The second of two texts' results.
    var results: extern struct { hidden: [2]Hidden, top: [2]Top } = undefined;
    for (&results.hidden[1]) |*h| h.* = @splat(5);
    for (&results.top[1], 0..) |*top, e| for (top, 0..) |*c, i| {
        c.* = .{ .id = @intCast((e * 11 + i) % vocab), .logit = @as(f32, @floatFromInt(candidates - i)) / 8 };
    };
    var d: Drafter = .{ .allocator = std.testing.allocator, .ctx = null, .vocab = vocab, .predecessor = table, .successor = successor, .shape = .{ .texts = 2 }, .host = @ptrCast(std.mem.asBytes(&results)) };
    var tokens: [max_drafts]u32 = undefined;
    var chance: [max_drafts]f32 = undefined;
    try std.testing.expectEqual(max_drafts, d.pick(1, 3, &tokens, &chance));
    try std.testing.expectEqual(@as(u32, 7), tokens[0]); // 9/8 + 5 against 16/8
    try std.testing.expectEqual(@as(u32, 11), tokens[1]); // 7's row asks for column 7, no candidate's: the best logit
    try std.testing.expect(chance[0] > 0.8 and chance[0] < 0.95);
    try std.testing.expect(chance[1] < chance[0]);
    // The same as the third of three texts with four rows each, which lie in two sets.
    var short: extern struct { hidden: [2]Hidden, top: [9][candidates]Candidate } = undefined;
    for (short.hidden[1][0..4]) |*h| h.* = @splat(5);
    @memcpy(short.top[6..], results.top[1][0..3]);
    d.shape = .{ .texts = 3, .length = 4 };
    d.host = @ptrCast(std.mem.asBytes(&short));
    var fewer: [max_drafts]u32 = undefined;
    var sure: [max_drafts]f32 = undefined;
    try std.testing.expectEqual(@as(u32, 3), d.pick(2, 3, &fewer, &sure));
    try std.testing.expectEqualSlices(u32, tokens[0..3], fewer[0..3]);
    try std.testing.expectEqualSlices(f32, chance[0..3], sure[0..3]);
}
