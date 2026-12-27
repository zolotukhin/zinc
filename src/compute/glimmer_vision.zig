//! Muse Glimmer 1.5's picture encoder on ROCm: pixels in, and a row of 6,656
//! values for each of the picture's tokens out.
//! @section Inference Runtime
//!
//! 50 transformer layers run over patches of 14 x 14 pixels, then two by two
//! patches become a token. The 1.6 GB of weights stay in pinned host memory and
//! come to the device a layer at a time, so the encoder takes device memory only
//! while a picture runs: 0.2 GB for a small one and 0.5 GB for the largest.
//!
//! The patches lie window by window (`Layout`). Most layers attend within
//! windows of 32 x 32 patches, every fourth and the last to the whole picture.
const std = @import("std");
const host_io = @import("host_io");
const gguf = @import("../model/gguf.zig");
const buffer = @import("../cuda/buffer.zig");
const command = @import("../cuda/command.zig");
const pipeline = @import("../cuda/pipeline.zig");
const shim = @import("../cuda/c.zig").shim;
const kernels = @import("cuda_kernels.zig");

const log = std.log.scoped(.glimmer_vision);
const Buffer = buffer.CudaBuffer;
const none = Buffer{ .handle = null, .size = 0 };

/// Pixels along the side of a patch, and of a token.
pub const patch = 14;
pub const token_side = 2 * patch;
/// Values of a token's row: the text model's width.
pub const out_width = 6656;
/// The most tokens of a picture.
pub const max_tokens = 4096;

const width = 1536;
const inner = 8960;
const mid = 4096;
const n_layers = 50;
const heads = 16;
const head_dim = width / heads;
const patch_columns = 592;
const table_side = 32;
const window = 32;
/// Rows of a tile, and of a product's launch groups.
const tile = 16;
const block = 256;
/// Rows that go through the feed-forward products together.
const chunk = 4096;
/// Tiles that attention loads at a time, also where fewer are left.
const stride = 8;
const tile_bytes = tile * head_dim * 2;
/// Of the feed-forward values, which would not all fit F16.
const feed_scale = 1.0 / 16.0;

const kernel_module = 2;

const Kernel = enum {
    vision_unpack,
    vision_patches,
    vision_start,
    vision_norm,
    vision_merge,
    vision_heads,
    vision_attention,
    vision_add,
    vision_curve,
    vision_rows,
};

// ---- where the patches lie --------------------------------------------------

/// Up to 16 tiles of queries that attend to the same keys.
pub const Span = extern struct { first: u32, tiles: u32, key: u32, blocks: u32 };

/// Which row each patch of a picture has. Each window ends with a whole tile,
/// and all of them with whole launch groups; the rows between are empty.
pub const Layout = struct {
    /// Patches along the picture's sides.
    rows: u32,
    columns: u32,
    /// Each row's patch, x + y * 65536, or `empty`.
    places: []u32,
    /// Rows of each tile that are not empty.
    counts: []u8,
    windows: []Span,
    whole: []Span,
    /// The rows of each token's patches: upper left, upper right, lower left, lower right.
    four: [][4]u32,

    pub const empty = std.math.maxInt(u32);

    pub fn init(gpa: std.mem.Allocator, rows: u32, columns: u32) !Layout {
        if (rows == 0 or columns == 0 or rows % 2 != 0 or columns % 2 != 0 or @as(u64, rows) * columns > 4 * max_tokens) return error.InvalidPictureSize;
        var used: u32 = 0; // tiles
        var n_spans: usize = 0;
        for (0..groupsOf(rows, window)) |v| for (0..groupsOf(columns, window)) |h| {
            const tiles = groupsOf(partOf(rows, v) * partOf(columns, h), tile);
            used += tiles;
            n_spans += groupsOf(tiles, 16);
        };
        const count = std.mem.alignForward(u32, used * tile, block);
        var self: Layout = undefined;
        self.rows = rows;
        self.columns = columns;
        self.places = try gpa.alloc(u32, count);
        errdefer gpa.free(self.places);
        self.counts = try gpa.alloc(u8, count / tile);
        errdefer gpa.free(self.counts);
        self.windows = try gpa.alloc(Span, n_spans);
        errdefer gpa.free(self.windows);
        self.whole = try gpa.alloc(Span, groupsOf(used, 16));
        errdefer gpa.free(self.whole);
        self.four = try gpa.alloc([4]u32, rows * columns / 4);

        @memset(self.places, empty);
        @memset(self.counts, 0);
        var first: u32 = 0;
        var at: usize = 0;
        for (0..groupsOf(rows, window)) |v| for (0..groupsOf(columns, window)) |h| {
            const top: u32 = @intCast(v * window);
            const left: u32 = @intCast(h * window);
            const across = partOf(columns, h);
            const n = partOf(rows, v) * across;
            for (0..n) |i| {
                const x = left + @as(u32, @intCast(i % across));
                const y = top + @as(u32, @intCast(i / across));
                const row = first * tile + @as(u32, @intCast(i));
                self.places[row] = x | y << 16;
                self.counts[row / tile] += 1;
                self.four[y / 2 * (columns / 2) + x / 2][y % 2 * 2 + x % 2] = row;
            }
            const tiles = groupsOf(n, tile);
            var t: u32 = 0;
            while (t < tiles) : (t += 16) {
                self.windows[at] = .{ .first = first + t, .tiles = @min(16, tiles - t), .key = first, .blocks = tiles };
                at += 1;
            }
            first += tiles;
        };
        std.debug.assert(first == used and at == n_spans);
        for (self.whole, 0..) |*span, i| {
            const t: u32 = @intCast(i * 16);
            span.* = .{ .first = t, .tiles = @min(16, used - t), .key = 0, .blocks = used };
        }
        return self;
    }

    pub fn deinit(self: *Layout, gpa: std.mem.Allocator) void {
        gpa.free(self.places);
        gpa.free(self.counts);
        gpa.free(self.windows);
        gpa.free(self.whole);
        gpa.free(self.four);
        self.* = undefined;
    }

    /// Patches of window `i` along a side of `n`.
    fn partOf(n: u32, i: usize) u32 {
        return @min(window, n - @as(u32, @intCast(i * window)));
    }

    fn tokens(self: *const Layout) u32 {
        return @intCast(self.four.len);
    }
};

fn groupsOf(n: u32, size: u32) u32 {
    return std.math.divCeil(u32, n, size) catch unreachable;
}

// ---- the file ---------------------------------------------------------------

const Matrix = struct {
    name: []const u8,
    rows: u32,
    columns: u32,
    kind: gguf.GGMLType,
    /// Rows before it in the matrix that it becomes a part of.
    first: u32 = 0,

    fn fileBytes(m: Matrix) usize {
        return @as(usize, m.rows) * m.columns / m.kind.blockSize() * m.kind.bytesPerBlock();
    }

    fn bytes(m: Matrix) usize {
        return @as(usize, m.rows) * m.columns * 2;
    }
};

/// A layer's, in the order in which they lie in host memory and on the device.
const layer_matrices = [_]Matrix{
    .{ .name = "attn_q", .rows = width, .columns = width, .kind = .q4_1 },
    .{ .name = "attn_k", .rows = width, .columns = width, .kind = .q4_1, .first = width },
    .{ .name = "attn_v", .rows = width, .columns = width, .kind = .q8_0, .first = 2 * width },
    .{ .name = "attn_out", .rows = width, .columns = width, .kind = .q4_1 },
    .{ .name = "ffn_up", .rows = inner, .columns = width, .kind = .q4_1 },
    .{ .name = "ffn_down", .rows = width, .columns = inner, .kind = .q8_0 },
};
/// The projector's, which turn a token's 6,144 values into the text model's.
const projector = [_]Matrix{
    .{ .name = "mm.0.weight", .rows = mid, .columns = 4 * width, .kind = .bf16 },
    .{ .name = "mm.1.weight", .rows = mid, .columns = mid, .kind = .bf16 },
    .{ .name = "mm.2.weight", .rows = out_width, .columns = mid, .kind = .bf16 },
};

/// Where a layer's matrices begin on the device: queries, keys and values are one.
const out_at = 3 * layer_matrices[0].bytes();
const up_at = out_at + layer_matrices[3].bytes();
const down_at = up_at + layer_matrices[4].bytes();
const matrix_bytes = down_at + layer_matrices[5].bytes();

const Part = extern struct { from: u32 = 0, to: u32 = 0, first: u32 = 0, rows: u32 = 0, columns: u32 = 0, kind: u32 = 0, end: u32 = 0 };
const UnpackPush = extern struct { parts: [6]Part };

/// What one copy brings to the device, and what a launch makes of it.
const Piece = struct { at: usize, bytes: usize, push: UnpackPush, blocks: u32 };

/// The projector's matrices come in halves, no larger than a layer.
const n_pieces = n_layers + 2 * projector.len;
const layer_bytes = blk: {
    var sum: usize = 0;
    for (layer_matrices) |m| sum += m.fileBytes();
    break :blk sum;
};
const weight_bytes = blk: {
    var sum: usize = n_layers * layer_bytes;
    for (projector) |m| sum += m.fileBytes();
    break :blk sum;
};

const pieces: [n_pieces]Piece = blk: {
    @setEvalBranchQuota(10_000);
    var all: [n_pieces]Piece = undefined;
    var layer = UnpackPush{ .parts = @splat(.{}) };
    var from: usize = 0;
    var blocks: u32 = 0;
    for (&layer.parts, layer_matrices, [_]usize{ 0, 0, 0, out_at, up_at, down_at }) |*p, m, to| {
        blocks += m.rows / 8 * (m.columns / 256);
        p.* = .{ .from = from, .to = to, .first = m.first, .rows = m.rows, .columns = m.columns, .kind = @backingInt(m.kind), .end = blocks };
        from += m.fileBytes();
    }
    for (all[0..n_layers], 0..) |*piece, l| piece.* = .{ .at = l * layer_bytes, .bytes = layer_bytes, .push = layer, .blocks = blocks };
    var at: usize = n_layers * layer_bytes;
    for (projector, 0..) |m, i| for (0..2) |half| {
        const n = m.rows / 2;
        var push = UnpackPush{ .parts = @splat(.{}) };
        push.parts[0] = .{ .first = half * n, .rows = n, .columns = m.columns, .kind = @backingInt(m.kind), .end = n / 8 * (m.columns / 256) };
        all[n_layers + 2 * i + half] = .{ .at = at, .bytes = m.fileBytes() / 2, .push = push, .blocks = push.parts[0].end };
        at += m.fileBytes() / 2;
    };
    break :blk all;
};

const Norm = extern struct { scale: [width]f32, offset: [width]f32 };
const Vectors = extern struct {
    /// Biases, in the order of the matrices.
    heads: [3 * width]f32,
    out: [width]f32,
    up: [inner]f32,
    down: [width]f32,
    norm: [2]Norm,
};
/// All small tensors, which go to the device before the first layer.
const Tables = extern struct {
    layers: [n_layers]Vectors,
    before: Norm,
    after: Norm,
    /// The projector's biases: it has none.
    zeros: [mid]f32,
    places: [table_side * table_side][width]f32,
    /// The matrix of the patches' pixels, F16 in the kernels' order.
    patches: [width * patch_columns]f16,
};

const StartPush = extern struct { rows: u32, columns: u32 };
const ProductPush = extern struct { columns: u32, next: u32 = 0, first: u32 = 0, scale: f32 = 1 };

// ---- the encoder ------------------------------------------------------------

pub const Encoder = struct {
    allocator: std.mem.Allocator,
    ctx: ?*shim.CudaCtx,
    pipes: [@typeInfo(Kernel).@"enum".field_names.len]pipeline.CudaPipeline = @splat(.{ .handle = null, .max_threads = 0, .shared_mem = 0 }),
    /// The file's matrices as `pieces` says, pinned.
    weights: []u8 = &.{},
    tables: []Tables = &.{},

    /// @param path The GGUF with the picture encoder; error.UnsupportedVisionFile if it is not the one for this model.
    pub fn init(allocator: std.mem.Allocator, ctx: ?*shim.CudaCtx, path: []const u8) !Encoder {
        const file = try std.Io.Dir.cwd().openFile(host_io.io, path, .{});
        defer file.close(host_io.io);
        const stat = try file.stat(host_io.io);
        const mapped = try std.posix.mmap(null, stat.size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, file.handle, 0);
        defer std.posix.munmap(mapped);
        var g = try gguf.parse(mapped, allocator);
        defer g.deinit();
        try check(&g);

        var self: Encoder = .{ .allocator = allocator, .ctx = ctx };
        errdefer self.deinit();
        for (@typeInfo(Kernel).@"enum".field_names, &self.pipes) |name, *pipe|
            pipe.* = try pipeline.createModulePipeline(ctx, kernel_module, kernels.vision, name);
        self.weights = try buffer.allocHost(u8, weight_bytes);
        self.tables = try buffer.allocHost(Tables, 1);
        try self.load(.{ .g = &g, .mapped = mapped });
        return self;
    }

    pub fn deinit(self: *Encoder) void {
        for (&self.pipes) |*p| pipeline.freePipeline(p);
        if (self.weights.len > 0) buffer.freeHost(self.weights);
        if (self.tables.len > 0) buffer.freeHost(self.tables);
        self.* = undefined;
    }

    /// Whether the GGUF is the encoder that the kernels are written for.
    fn check(g: *const gguf.GGUFFile) !void {
        const numbers = .{
            .{ "clip.vision.projection_dim", out_width }, .{ "clip.vision.patch_size", patch },
            .{ "clip.vision.embedding_length", width },   .{ "clip.vision.feed_forward_length", inner },
            .{ "clip.vision.block_count", n_layers },     .{ "clip.vision.attention.head_count", heads },
            .{ "clip.vision.spatial_merge_size", 2 },
        };
        if (!std.mem.eql(u8, g.getString("clip.vision.projector_type") orelse "", "muse-glimmer-1.5")) return error.UnsupportedVisionFile;
        inline for (numbers) |n| if ((g.getU32(n[0]) orelse 0) != n[1]) return error.UnsupportedVisionFile;
        if ((g.getF32("clip.vision.attention.layer_norm_epsilon") orelse 0) != 1e-5 or !(g.getBool("clip.use_gelu") orelse false)) return error.UnsupportedVisionFile;
    }

    const File = struct {
        g: *const gguf.GGUFFile,
        mapped: []const u8,

        fn bytes(self: File, layer: ?usize, name: []const u8, end: []const u8, kind: gguf.GGMLType, dims: []const u64) ![]const u8 {
            var scratch: [80]u8 = undefined;
            const key = if (layer) |l| try std.fmt.bufPrint(&scratch, "v.blk.{d}.{s}.{s}", .{ l, name, end }) else name;
            return @import("qwen4_dflash.zig").tensorBytes(self.g, self.mapped, key, kind, dims) catch |err| {
                log.err("{s}: not the tensor that this encoder reads ({s})", .{ key, @errorName(err) });
                return error.UnsupportedVisionFile;
            };
        }

        fn floats(self: File, layer: ?usize, name: []const u8, end: []const u8, to: []f32) !void {
            @memcpy(std.mem.sliceAsBytes(to), try self.bytes(layer, name, end, .f32, &.{to.len}));
        }

        fn norm(self: File, layer: ?usize, comptime name: []const u8, to: *Norm) !void {
            const of_all = "v." ++ name;
            try self.floats(layer, if (layer == null) of_all ++ ".weight" else name, "weight", &to.scale);
            try self.floats(layer, if (layer == null) of_all ++ ".bias" else name, "bias", &to.offset);
        }
    };

    fn load(self: *Encoder, file: File) !void {
        const t = &self.tables[0];
        var at: usize = 0;
        for (&t.layers, 0..) |*v, l| {
            for (layer_matrices) |m| {
                @memcpy(self.weights[at..][0..m.fileBytes()], try file.bytes(l, m.name, "weight", m.kind, &.{ m.columns, m.rows }));
                at += m.fileBytes();
            }
            for ([_][]f32{ v.heads[0..width], v.heads[width..][0..width], v.heads[2 * width ..], &v.out, &v.up, &v.down }, layer_matrices) |to, m|
                try file.floats(l, m.name, "bias", to);
            try file.norm(l, "ln1", &v.norm[0]);
            try file.norm(l, "ln2", &v.norm[1]);
        }
        for (projector) |m| {
            @memcpy(self.weights[at..][0..m.fileBytes()], try file.bytes(null, m.name, "", m.kind, &.{ m.columns, m.rows }));
            at += m.fileBytes();
        }
        std.debug.assert(at == self.weights.len);
        try file.norm(null, "pre_ln", &t.before);
        try file.norm(null, "post_ln", &t.after);
        t.zeros = @splat(0);
        @memcpy(std.mem.asBytes(&t.places), try file.bytes(null, "v.position_embd.weight", "", .f32, &.{ width, table_side * table_side }));
        // The file has a matrix for each of a video's two frames; a picture is both.
        const pixels = patch * patch * 3;
        var frames: [2][]align(1) const f32 = undefined;
        for (&frames, [_][]const u8{ "v.patch_embd.weight", "v.patch_embd.weight.1" }) |*f, name|
            f.* = std.mem.bytesAsSlice(f32, try file.bytes(null, name, "", .f32, &.{ patch, patch, 3, width }));
        for (0..width) |row| for (0..patch_columns) |column| {
            t.patches[placeOf(patch_columns, row, column)] = if (column < pixels) @floatCast(frames[0][row * pixels + column] + frames[1][row * pixels + column]) else 0;
        };
    }

    /// Where a value lies in a matrix with `columns` columns (glimmer_vision.cu).
    fn placeOf(columns: usize, row: usize, column: usize) usize {
        return ((row / 256 * (columns / 16) + column / 16) * 8192 + row / 16 % 16 * 512 + (column / 8 % 2 * 16 + row % 16) * 16) / 2 + column % 8;
    }

    // ---- a picture ----------------------------------------------------------

    /// Device memory while a picture runs, in one allocation.
    const Work = struct {
        memory: Buffer = none,
        tables: Buffer = none,
        pixels: Buffer = none,
        places: Buffer = none,
        counts: Buffer = none,
        windows: Buffer = none,
        whole: Buffer = none,
        four: Buffer = none,
        turns: Buffer = none,
        hidden: Buffer = none,
        x: Buffer = none,
        /// Queries, keys and values, and later the tokens' rows.
        heads: Buffer = none,
        act: Buffer = none,
        matrices: Buffer = none,
        copied: [2]Buffer = @splat(none),

        const Sizes = std.enums.EnumFieldStruct(Field, usize, 0);
        const Field = enum { tables, pixels, places, counts, windows, whole, four, turns, hidden, x, heads, act, matrices };

        fn sizesOf(l: *const Layout) Sizes {
            const n = l.places.len;
            const tokens = std.mem.alignForward(usize, l.four.len, block);
            return .{
                .tables = @sizeOf(Tables),
                .pixels = @as(usize, l.rows) * l.columns * patch * patch * 3,
                .places = n * 4,
                .counts = l.counts.len,
                .windows = l.windows.len * @sizeOf(Span),
                .whole = l.whole.len * @sizeOf(Span),
                .four = l.four.len * 16,
                .turns = turnsOf(l) * @sizeOf([head_dim / 4][2]f32),
                .hidden = n * width * 4,
                .x = @max(n, 4 * tokens) * width * 2,
                .heads = @max(3 * headBytes(l), tokens * out_width * 4),
                .act = @max(@as(usize, @min(n, chunk)) * inner, 2 * tokens * mid) * 2,
                .matrices = matrix_bytes,
            };
        }

        /// Of the queries, or of the keys or values.
        fn headBytes(l: *const Layout) usize {
            return (l.counts.len * heads + stride) * tile_bytes;
        }

        fn turnsOf(l: *const Layout) usize {
            return @max(l.rows, l.columns) + 1;
        }

        fn bytesFor(l: *const Layout) usize {
            const sizes = sizesOf(l);
            var sum: usize = 2 * buffer.Block.bytes(layer_bytes);
            inline for (@typeInfo(Sizes).@"struct".field_names) |name| sum += buffer.Block.bytes(@field(sizes, name));
            return sum;
        }

        fn init(ctx: ?*shim.CudaCtx, l: *const Layout) !Work {
            var self = Work{};
            errdefer self.deinit();
            self.memory = try buffer.createBuffer(ctx, bytesFor(l));
            var cut = buffer.Block{ .memory = self.memory };
            const sizes = sizesOf(l);
            inline for (@typeInfo(Sizes).@"struct".field_names) |name| @field(self, name) = try cut.take(@field(sizes, name));
            for (&self.copied) |*b| b.* = try cut.take(layer_bytes);
            return self;
        }

        fn deinit(self: *Work) void {
            inline for (@typeInfo(Sizes).@"struct".field_names) |name| buffer.freeBuffer(&@field(self, name));
            for (&self.copied) |*b| buffer.freeBuffer(b);
            buffer.freeBuffer(&self.memory);
        }
    };

    /// Device memory that a picture of so many patches takes while it runs, and
    /// the most that one takes.
    pub fn deviceBytes(l: *const Layout) usize {
        return Work.bytesFor(l);
    }
    pub const most_device_bytes = 512 << 20;

    /// Encode a picture.
    /// @param pixels Red, green and blue of each pixel, line by line. The sides are whole tokens.
    /// @param out `out_width` values for each token, line by line.
    pub fn encode(self: *Encoder, l: *const Layout, pixels: []const u8, out: []f32) !void {
        if (out.len != l.four.len * out_width) return error.InvalidPictureSize;
        try self.run(l, pixels, n_layers, out);
    }

    /// The rows after the first `n` layers, in the order of `Layout.places`.
    pub fn encodeLayers(self: *Encoder, l: *const Layout, pixels: []const u8, n: u32, out: []f32) !void {
        if (n >= n_layers or out.len != l.places.len * width) return error.InvalidPictureSize;
        try self.run(l, pixels, n, out);
    }

    fn run(self: *Encoder, l: *const Layout, pixels: []const u8, layers: u32, out: []f32) !void {
        if (pixels.len != @as(usize, l.rows) * l.columns * patch * patch * 3) return error.InvalidPictureSize;
        const ctx = self.ctx;
        var w = try Work.init(ctx, l);
        defer w.deinit();
        const turns = try self.allocator.alloc([head_dim / 4][2]f32, Work.turnsOf(l));
        defer self.allocator.free(turns);
        for (turns, 0..) |*turn, by| for (turn, 0..) |*pair, j| {
            const angle = @as(f64, @floatFromInt(by)) * std.math.pow(f64, 10000, -@as(f64, @floatFromInt(j)) / (head_dim / 4));
            pair.* = .{ @floatCast(@cos(angle)), @floatCast(@sin(angle)) };
        };
        _ = shim.rocm_direct_launches(ctx, 1);
        buffer.uploadAsync(ctx, &w.tables, std.mem.sliceAsBytes(self.tables));
        buffer.upload(ctx, &w.pixels, pixels);
        buffer.upload(ctx, &w.places, std.mem.sliceAsBytes(l.places));
        buffer.upload(ctx, &w.counts, l.counts);
        buffer.upload(ctx, &w.windows, std.mem.sliceAsBytes(l.windows));
        buffer.upload(ctx, &w.whole, std.mem.sliceAsBytes(l.whole));
        buffer.upload(ctx, &w.four, std.mem.sliceAsBytes(l.four));
        buffer.upload(ctx, &w.turns, std.mem.sliceAsBytes(turns));

        var pass = Pass{ .of = self, .w = &w, .cmd = try command.beginCommand(ctx) };
        defer pass.deinit();
        const n: u32 = @intCast(l.places.len);
        const groups = n / block;
        const tiles: u32 = @intCast(l.counts.len);
        const side = Work.headBytes(l);
        const queries = try pass.part(&w.heads, 0, side);
        const keys = try pass.part(&w.heads, side, side);
        const values = try pass.part(&w.heads, 2 * side, side);

        pass.launch(.vision_patches, .{ n, 1, 1 }, 96, &.{ &w.pixels, &w.places, &w.x }, l.columns * patch);
        pass.launch(.vision_rows, .{ groups, width / block, 1 }, 512, &.{ try pass.table("patches"), &w.x, &w.hidden }, ProductPush{ .columns = patch_columns, .next = width });
        pass.launch(.vision_start, .{ n, 1, 1 }, width / 8, &.{
            &w.hidden, &w.places, try pass.table("places"), try pass.scaleOf("before"), try pass.offsetOf("before"),
        }, StartPush{ .rows = l.rows, .columns = l.columns });
        pass.startCopies(layers == n_layers);

        const out_matrix = try pass.part(&w.matrices, out_at, up_at - out_at);
        const up = try pass.part(&w.matrices, up_at, down_at - up_at);
        const down = try pass.part(&w.matrices, down_at, matrix_bytes - down_at);
        for (0..layers) |i| {
            const at = @offsetOf(Tables, "layers") + i * @sizeOf(Vectors);
            const norms = at + @offsetOf(Vectors, "norm");
            pass.unpack();
            pass.launch(.vision_norm, .{ n, 1, 1 }, width / 8, &.{
                &w.hidden, try pass.floats(norms, width), try pass.floats(norms + @offsetOf(Norm, "offset"), width), &w.x,
            }, {});
            pass.launch(.vision_heads, .{ groups, 3 * width / block, 1 }, 512, &.{
                &w.matrices, &w.x, try pass.floats(at + @offsetOf(Vectors, "heads"), 3 * width), &w.places, &w.turns, queries, keys, values,
            }, tiles);
            const everywhere = i % 4 == 3 or i + 1 == n_layers;
            const spans: u32 = @intCast(if (everywhere) l.whole.len else l.windows.len);
            pass.launch(.vision_attention, .{ spans, heads, 1 }, 512, &.{ queries, keys, values, &w.counts, if (everywhere) &w.whole else &w.windows, &w.x }, tiles);
            pass.launch(.vision_add, .{ groups, width / block, 1 }, 512, &.{ out_matrix, &w.x, try pass.floats(at + @offsetOf(Vectors, "out"), width), &w.hidden }, ProductPush{ .columns = width });
            pass.launch(.vision_norm, .{ n, 1, 1 }, width / 8, &.{
                &w.hidden, try pass.floats(norms + @sizeOf(Norm), width), try pass.floats(norms + @sizeOf(Norm) + @offsetOf(Norm, "offset"), width), &w.x,
            }, {});
            var row: u32 = 0;
            while (row < n) : (row += chunk) {
                const some = @as(u32, @min(chunk, n - row)) / block;
                const x = try pass.part(&w.x, @as(usize, row) * width * 2, @as(usize, some) * block * width * 2);
                pass.launch(.vision_curve, .{ some, inner / block, 1 }, 512, &.{ up, x, try pass.floats(at + @offsetOf(Vectors, "up"), inner), &w.act }, ProductPush{
                    .columns = width,
                    .next = inner,
                    .scale = feed_scale,
                });
                pass.launch(.vision_add, .{ some, width / block, 1 }, 512, &.{ down, &w.act, try pass.floats(at + @offsetOf(Vectors, "down"), width), &w.hidden }, ProductPush{
                    .columns = inner,
                    .first = row,
                    .scale = 1 / feed_scale,
                });
            }
        }
        if (layers == n_layers) {
            const tokens = groupsOf(l.tokens(), block);
            const half = @as(usize, tokens) * block * mid * 2;
            const once = try pass.part(&w.act, 0, half);
            const twice = try pass.part(&w.act, half, half);
            const zeros = try pass.table("zeros");
            pass.launch(.vision_merge, .{ tokens * block, 1, 1 }, width / 8, &.{ &w.hidden, &w.four, try pass.scaleOf("after"), try pass.offsetOf("after"), &w.x }, l.tokens());
            pass.unpack();
            pass.unpack();
            pass.launch(.vision_curve, .{ tokens, mid / block, 1 }, 512, &.{ &w.matrices, &w.x, zeros, once }, ProductPush{ .columns = 4 * width, .next = mid });
            pass.unpack();
            pass.unpack();
            pass.launch(.vision_curve, .{ tokens, mid / block, 1 }, 512, &.{ &w.matrices, once, zeros, twice }, ProductPush{ .columns = mid, .next = mid });
            pass.unpack();
            pass.unpack();
            pass.launch(.vision_rows, .{ tokens, out_width / block, 1 }, 512, &.{ &w.matrices, twice, &w.heads }, ProductPush{ .columns = mid, .next = out_width });
        }
        const done = shim.rocm_commit_and_wait_checked(pass.cmd.handle) != 0;
        pass.cmd.handle = null;
        if (!done) return error.VisionDispatchFailed;
        buffer.download(ctx, if (layers == n_layers) &w.heads else &w.hidden, std.mem.sliceAsBytes(out));
    }

    /// The launches of a picture, and the copies that bring the weights ahead of them.
    const Pass = struct {
        of: *Encoder,
        w: *Work,
        cmd: command.CudaCommand,
        /// Views that live until the launches are done.
        views: [2048]Buffer = undefined,
        n_views: usize = 0,
        /// The next piece to unpack, the end of them, and the copies under way (rocm_fill).
        next: usize = 0,
        end: usize = 0,
        fills: [2]u64 = @splat(0),

        fn deinit(self: *Pass) void {
            if (self.cmd.handle != null) self.cmd.commitAndWait();
            shim.rocm_end_fills(self.of.ctx);
            for (self.views[0..self.n_views]) |*b| buffer.freeBuffer(b);
        }

        fn launch(self: *Pass, kernel: Kernel, grid: [3]u32, threads: u32, buffers: []const *const Buffer, push: anytype) void {
            const size = @sizeOf(@TypeOf(push));
            self.cmd.dispatch(&self.of.pipes[@backingInt(kernel)], grid, .{ threads, 1, 1 }, buffers, if (size == 0) null else &push, size, 0);
        }

        fn part(self: *Pass, b: *const Buffer, at: usize, size: usize) !*const Buffer {
            if (self.n_views == self.views.len) return error.OutOfMemory;
            const view = &self.views[self.n_views];
            view.* = try buffer.aliasBuffer(b, at, size);
            self.n_views += 1;
            return view;
        }

        fn floats(self: *Pass, at: usize, n: usize) !*const Buffer {
            return self.part(&self.w.tables, at, n * 4);
        }

        fn table(self: *Pass, comptime name: []const u8) !*const Buffer {
            return self.part(&self.w.tables, @offsetOf(Tables, name), @sizeOf(@FieldType(Tables, name)));
        }

        fn scaleOf(self: *Pass, comptime name: []const u8) !*const Buffer {
            return self.floats(@offsetOf(Tables, name), width);
        }

        fn offsetOf(self: *Pass, comptime name: []const u8) !*const Buffer {
            return self.floats(@offsetOf(Tables, name) + @offsetOf(Norm, "offset"), width);
        }

        /// Copy the first two pieces beside whatever runs.
        fn startCopies(self: *Pass, all: bool) void {
            self.end = if (all) n_pieces else n_layers;
            for (0..2) |i| self.copy(i, 0);
        }

        fn copy(self: *Pass, i: usize, after: u64) void {
            const piece = pieces[i];
            self.fills[i % 2] = shim.rocm_fill(self.of.ctx, self.w.copied[i % 2].handle, self.of.weights[piece.at..].ptr, piece.bytes, after);
        }

        /// The next piece's matrices in F16.
        fn unpack(self: *Pass) void {
            const i = self.next;
            const piece = &pieces[i];
            const from = &self.w.copied[i % 2];
            const fill = self.fills[i % 2];
            self.next += 1;
            if (fill != 0) shim.rocm_read_fill(self.of.ctx, fill) else buffer.uploadAsync(self.of.ctx, from, self.of.weights[piece.at..][0..piece.bytes]);
            self.launch(.vision_unpack, .{ piece.blocks, 1, 1 }, 256, &.{ from, &self.w.matrices }, piece.push);
            if (fill != 0 and i + 2 < self.end) self.copy(i + 2, fill);
        }
    };
};

test "each patch has a row, windows are apart, and tokens find their patches" {
    const gpa = std.testing.allocator;
    for ([_][2]u32{ .{ 2, 2 }, .{ 8, 8 }, .{ 20, 32 }, .{ 40, 72 }, .{ 128, 128 }, .{ 2, 1000 } }) |size| {
        var l = try Layout.init(gpa, size[0], size[1]);
        defer l.deinit(gpa);
        try std.testing.expectEqual(0, l.places.len % block);
        const seen = try gpa.alloc(u32, size[0] * size[1]);
        defer gpa.free(seen);
        @memset(seen, Layout.empty);
        for (l.places, 0..) |at, row| {
            const used = l.counts[row / tile];
            try std.testing.expectEqual(row % tile >= used, at == Layout.empty);
            if (at != Layout.empty) seen[(at >> 16) * size[1] + (at & 0xffff)] = @intCast(row);
        }
        for (l.four, 0..) |four, token| for (four, 0..) |row, i| {
            const y = token / (size[1] / 2) * 2 + i / 2;
            const x = token % (size[1] / 2) * 2 + i % 2;
            try std.testing.expectEqual(seen[y * size[1] + x], row);
        };
        // The windows' tiles follow each other, and each attends to its own.
        var tiles: u32 = 0;
        for (l.windows) |span| {
            try std.testing.expectEqual(tiles, span.first);
            tiles += span.tiles;
            try std.testing.expect(span.key <= span.first and span.first + span.tiles <= span.key + span.blocks);
            const a = l.places[span.key * tile];
            for (l.places[span.key * tile ..][0 .. span.blocks * tile]) |at| if (at != Layout.empty) {
                try std.testing.expectEqual((a & 0xffff) / window, (at & 0xffff) / window);
                try std.testing.expectEqual((a >> 16) / window, (at >> 16) / window);
            };
        }
        for (l.whole) |span| try std.testing.expectEqual(tiles, span.blocks);
        try std.testing.expect(Encoder.deviceBytes(&l) <= Encoder.most_device_bytes);
        try std.testing.expectEqual(l.whole.len, groupsOf(tiles, 16));
    }
    try std.testing.expectError(error.InvalidPictureSize, Layout.init(gpa, 3, 4));
    try std.testing.expectError(error.InvalidPictureSize, Layout.init(gpa, 130, 128));
}

test "the pieces cover the weights, and fit a copy" {
    var at: usize = 0;
    for (pieces) |piece| {
        try std.testing.expectEqual(at, piece.at);
        try std.testing.expect(piece.bytes <= layer_bytes);
        at += piece.bytes;
    }
    try std.testing.expectEqual(weight_bytes, at);
}
