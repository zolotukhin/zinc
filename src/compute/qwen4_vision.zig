//! Qwen4's picture encoder on ROCm: pixels in, and a row of 2,048 values for
//! each of the picture's tokens out.
//! @section Inference Runtime
//!
//! 27 transformer layers run over patches of 16 x 16 pixels, every one over the
//! whole picture, then two by two patches become a token. The 0.9 GB of weights
//! stay in pinned host memory, in the order in which the kernels read them
//! (qwen4_vision.cu), and come to the device a layer at a time: into one buffer
//! while the launches read another. So the encoder takes device memory only
//! while a picture runs: 0.1 to 0.25 GB for up to 4,096 tokens.
const std = @import("std");
const host_io = @import("host_io");
const gguf = @import("../model/gguf.zig");
const buffer = @import("../cuda/buffer.zig");
const command = @import("../cuda/command.zig");
const pipeline = @import("../cuda/pipeline.zig");
const shim = @import("../cuda/c.zig").shim;
const host_parallel = @import("host_parallel.zig");
const kernels = @import("cuda_kernels.zig");

const log = std.log.scoped(.qwen4_vision);
const Buffer = buffer.CudaBuffer;
const none = Buffer{ .handle = null, .size = 0 };

/// Pixels along the side of a patch, and of a token.
pub const patch = 16;
pub const token_side = 2 * patch;
/// Values of a token's row: the text model's width.
pub const out_width = 2048;
/// The most tokens of a picture.
pub const max_tokens = 16384;

const width = 1152;
const inner = 4304;
const mid = 4 * width;
pub const n_layers = 27;
const heads = 16;
const channels = width / heads;
const table_side = 48;
const patch_values = patch * patch * 3;
/// Rows of a head's queries, keys or values: its channels and eight empty ones.
const head_rows = 80;
/// The empty one that takes the largest score off the others (qwen4_vision.cu).
const top_channel = 76;
/// The feed-forward products' inner rows, with sixteen empty ones.
const inner_rows = 4320;

/// Rows of a tile, and of the input that a product's launch group takes.
const tile = 16;
const block = 256;
/// Of one head's queries, keys or values.
const tile_bytes = tile * head_rows * 2;
/// Rows that go through attention and the feed-forward products together, in a
/// picture of more than `whole` rows: it takes less memory, and launches of
/// less than a millisecond.
const chunk = 4096;
const whole = 10240;

const kernel_module = 3;

const Kernel = enum {
    qwen_vision_patches,
    qwen_vision_start,
    qwen_vision_norm,
    qwen_vision_heads,
    qwen_vision_attention,
    qwen_vision_add,
    qwen_vision_rows,
    qwen_vision_curve,
    qwen_vision_curve_erf,

    /// Tiles of the matrix that a product's launch group takes, or of the queries, and its waves (qwen4_vision.cu).
    fn shape(self: Kernel) struct { tiles: u32, waves: u32 } {
        return switch (self) {
            .qwen_vision_heads => .{ .tiles = 30, .waves = 24 },
            .qwen_vision_attention => .{ .tiles = 32, .waves = 16 },
            .qwen_vision_curve => .{ .tiles = 27, .waves = 24 },
            else => .{ .tiles = 18, .waves = 24 },
        };
    }
};

// ---- the weights, as they lie in host memory and on the device --------------

/// Values of a matrix: its rows in whole launch groups.
fn matrix(rows: usize, columns: usize) usize {
    return std.mem.alignForward(usize, rows, block) * columns;
}

/// Scales, then offsets.
const Norm = [2 * width]f32;

const First = extern struct {
    table: [table_side * table_side * width]f32,
    patches: [matrix(width, patch_values)]f16,
    bias: [width]f32,
};
const Layer = extern struct {
    heads: [matrix(3 * heads * head_rows, width)]f16,
    out: [matrix(width, width)]f16,
    up: [matrix(inner_rows, width)]f16,
    down: [matrix(width, inner_rows)]f16,
    heads_bias: [3 * heads * head_rows]f32,
    out_bias: [width]f32,
    up_bias: [inner_rows]f32,
    down_bias: [width]f32,
    norm: [2]Norm,
};
/// The projector's first matrix, in halves no larger than a layer.
const Half = extern struct {
    matrix: [matrix(mid / 2, mid)]f16,
    bias: [mid / 2]f32,
    /// Of the patches' rows, before the projector.
    norm: Norm,
};
const Last = extern struct {
    matrix: [matrix(out_width, mid)]f16,
    bias: [out_width]f32,
};
const Weights = extern struct {
    first: First,
    layers: [n_layers]Layer,
    halves: [2]Half,
    last: Last,

    /// What one copy brings to the device: the parts in the order of their use.
    fn piece(self: *Weights, i: usize) []u8 {
        return switch (i) {
            0 => std.mem.asBytes(&self.first),
            1...n_layers => std.mem.asBytes(&self.layers[i - 1]),
            n_layers + 1, n_layers + 2 => std.mem.asBytes(&self.halves[i - n_layers - 1]),
            else => std.mem.asBytes(&self.last),
        };
    }
};
const n_pieces = n_layers + 4;
const piece_bytes = @max(@sizeOf(First), @sizeOf(Layer), @sizeOf(Half), @sizeOf(Last));

/// Where eight columns of a row begin in a matrix with `columns` columns (qwen4_vision.cu).
fn placeOf(columns: usize, row: usize, column: usize) usize {
    return ((row / 256 * (columns / 16) + column / 16) * 8192 + row / 16 % 16 * 512 + (column / 8 % 2 * 16 + row % 16) * 16) / 2;
}

/// The file's row for row `row` of the queries' (`kind` 0), keys' (1) and
/// values' (2) matrix, or null for an empty one. A head's channels i and
/// i + 36 turn together; for queries and keys they are neighbours, first those
/// that turn by a patch's row, then those that turn by its column.
fn headRow(row: usize) ?usize {
    const kind = row / (heads * head_rows);
    const head = row / head_rows % heads;
    const slot = row % head_rows;
    const channel = if (kind == 2) slot else blk: {
        const pair = slot % (head_rows / 2) / 2;
        if (pair >= channels / 4) return null;
        break :blk slot / (head_rows / 2) * (channels / 4) + pair + slot % 2 * (channels / 2);
    };
    return if (channel < channels) kind * width + head * channels + channel else null;
}

/// A matrix of the file, its rows one after another.
const Source = struct {
    bytes: []const u8 = &.{},
    kind: gguf.GGMLType = .f16,
    rows: usize = 0,
    columns: usize = 0,

    fn eight(self: Source, row: usize, column: usize) @Vector(8, f16) {
        const at = row * self.columns + column;
        switch (self.kind) {
            .f16 => return @bitCast(self.bytes[at * 2 ..][0..16].*),
            .bf16 => {
                const high: @Vector(8, u32) = @as(@Vector(8, u16), @bitCast(self.bytes[at * 2 ..][0..16].*));
                return @floatCast(@as(@Vector(8, f32), @bitCast(high << @splat(16))));
            },
            else => return @floatCast(@as(@Vector(8, f32), @bitCast(self.bytes[at * 4 ..][0..32].*))),
        }
    }

    /// Rows `first` and on, or with `head` those that `headRow` names, in the
    /// kernels' order. What the file does not have becomes 0.
    fn into(self: Source, to: []f16, rows: usize, columns: usize, first: usize, comptime head: bool) void {
        const empty: @Vector(8, f16) = @splat(0);
        for (0..rows / tile) |t| {
            var from: [tile]?usize = undefined;
            for (&from, t * tile + first..) |*f, row| f.* = if (head) headRow(row) else if (row < self.rows) row else null;
            for (0..columns / 8) |c| {
                const at = placeOf(columns, t * tile, c * 8);
                for (from, 0..) |f, j|
                    to[at + j * 8 ..][0..8].* = if (f != null and c * 8 < self.columns) self.eight(f.?, c * 8) else empty;
            }
        }
    }
};

// ---- a picture's place in device memory -------------------------------------

/// How much a picture takes of the device's memory, and where things lie in it.
const Plan = struct {
    /// Patches along the picture's sides, and of all of it.
    rows: u32,
    columns: u32,
    used: u32,
    /// Those, and empty ones for whole launch groups.
    all: u32,
    /// The tokens in whole launch groups.
    tokens: u32,
    /// The most rows that go through attention and the feed-forward products together.
    some: u32,

    const Field = enum { places, turns, hidden, x, shared };
    const Sizes = std.enums.EnumFieldStruct(Field, usize, null);

    fn init(columns: u32, rows: u32) !Plan {
        if (rows == 0 or columns == 0 or @as(u64, rows) * columns > max_tokens) return error.InvalidPictureSize;
        const all = std.mem.alignForward(u32, rows * columns * 4, block);
        const rest = all % chunk;
        return .{
            .rows = rows * 2,
            .columns = columns * 2,
            .used = rows * columns * 4,
            .all = all,
            .tokens = std.mem.alignForward(u32, rows * columns, block),
            // A small rest goes along with the rows before it.
            .some = if (all <= whole) all else if (rest <= chunk / 2) chunk + rest else chunk,
        };
    }

    /// Rows from `row` on that go together.
    fn together(p: *const Plan, row: u32) u32 {
        const left = p.all - row;
        return if (left <= p.some) left else chunk;
    }

    /// Of the keys, or of the values.
    fn keyBytes(p: *const Plan) usize {
        return @as(usize, p.all / tile) * heads * tile_bytes;
    }

    fn pixelBytes(p: *const Plan) usize {
        return @as(usize, p.used) * patch_values;
    }

    /// Where the patches' product finds its input behind the pixels.
    fn inputAt(p: *const Plan) usize {
        return std.mem.alignForward(usize, p.pixelBytes(), 4096);
    }

    /// Of the projector's input, or of its first product.
    fn midBytes(p: *const Plan) usize {
        return @as(usize, p.tokens) * mid * 2;
    }

    fn sizes(p: *const Plan) Sizes {
        const some: usize = p.some;
        const all: usize = p.all;
        return .{
            .places = all * 4,
            .turns = @as(usize, @max(p.rows, p.columns)) * @sizeOf(Turn),
            // The patches' rows, in the end the tokens'.
            .hidden = @max(all * width, p.tokens * out_width) * 4,
            .x = some * width * 2,
            // One after another: the pixels and the first product's input; keys,
            // values and queries; the feed-forward values; the projector's.
            .shared = @max(p.inputAt() + all * patch_values * 2, 2 * p.keyBytes() + some * heads * head_rows * 2, some * inner_rows * 2, 2 * p.midBytes()),
        };
    }

    fn bytes(p: *const Plan) usize {
        const all = p.sizes();
        var sum: usize = 2 * buffer.Block.bytes(piece_bytes);
        inline for (@typeInfo(Sizes).@"struct".field_names) |name| sum += buffer.Block.bytes(@field(all, name));
        return sum;
    }

    /// Each row's patch, x + y * 65536: token by token, and in a token upper
    /// left, upper right, lower left, lower right. Empty rows have the last one's.
    fn placesInto(p: *const Plan, to: []u32) void {
        @memset(to[p.used..], p.columns - 1 | (p.rows - 1) << 16);
        for (to[0..p.used], 0..) |*at, i| {
            const row: u32 = @intCast(i);
            const across = p.columns / 2;
            at.* = (row / 4 % across * 2 + row % 2) | (row / 4 / across * 2 + row / 2 % 2) << 16;
        }
    }
};

/// Cosine and sine of the angles by which a patch's row or column turns 18
/// pairs of a head's channels, and two empty pairs.
const Turn = [head_rows / 4][2]f32;

fn turnOf(by: usize) Turn {
    var turn: Turn = @splat(.{ 1, 0 });
    for (turn[0 .. channels / 4], 0..) |*pair, i| {
        const angle = @as(f64, @floatFromInt(by)) * std.math.pow(f64, 10000, -@as(f64, @floatFromInt(2 * i)) / (channels / 2));
        pair.* = .{ @floatCast(@cos(angle)), @floatCast(@sin(angle)) };
    }
    return turn;
}

fn groupsOf(n: u32, size: u32) u32 {
    return std.math.divCeil(u32, n, size) catch unreachable;
}

const StartPush = extern struct { used: u32, rows: u32, columns: u32 };
const NormPush = extern struct { first: u32, merge: u32 = 1, used: u32 };
const ProductPush = extern struct { columns: u32, tiles: u32, next: u32 = 0, first: u32 = 0, scale: f32 = 1 };
const HeadsPush = extern struct { used: u32, tiles: u32, some: u32, first: u32, matrix: u32, matrix_tiles: u32 };
const AttentionPush = extern struct { used: u32, tiles: u32, some: u32, first: u32, head: u32 };

// ---- the encoder ------------------------------------------------------------

pub const Encoder = struct {
    allocator: std.mem.Allocator,
    ctx: ?*shim.CudaCtx,
    pipes: [@typeInfo(Kernel).@"enum".field_names.len]pipeline.CudaPipeline = @splat(.{ .handle = null, .max_threads = 0, .shared_mem = 0 }),
    weights: []Weights = &.{},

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
        var sources: Sources = undefined;
        try sources.find(.{ .g = &g, .mapped = mapped });

        var self: Encoder = .{ .allocator = allocator, .ctx = ctx };
        errdefer self.deinit();
        for (@typeInfo(Kernel).@"enum".field_names, &self.pipes) |name, *pipe|
            pipe.* = try pipeline.createModulePipeline(ctx, kernel_module, kernels.qwen4_vision, name);
        self.weights = try buffer.allocHost(Weights, 1);
        host_parallel.forRanges(n_pieces, 1, Load{ .to = &self.weights[0], .from = &sources }, Load.pieces);
        return self;
    }

    pub fn deinit(self: *Encoder) void {
        for (&self.pipes) |*p| pipeline.freePipeline(p);
        if (self.weights.len > 0) buffer.freeHost(self.weights);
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
        const kind = g.getString("clip.projector_type") orelse g.getString("clip.vision.projector_type") orelse "";
        if (!std.mem.eql(u8, kind, "qwen3vl_merger")) return error.UnsupportedVisionFile;
        inline for (numbers) |n| if ((g.getU32(n[0]) orelse 0) != n[1]) return error.UnsupportedVisionFile;
        if ((g.getF32("clip.vision.attention.layer_norm_epsilon") orelse 0) != 1e-6 or !(g.getBool("clip.use_gelu") orelse false)) return error.UnsupportedVisionFile;
        // Pixels from -1 to 1, and rows of the last layer only.
        for ([_][]const u8{ "clip.vision.image_mean", "clip.vision.image_std" }) |key| {
            const list = g.metadata.get(key) orelse return error.UnsupportedVisionFile;
            if (list != .array or list.array.len != 3) return error.UnsupportedVisionFile;
            for (list.array) |v| if ((v.asF32() orelse 0) != 0.5) return error.UnsupportedVisionFile;
        }
        for (g.tensors.items) |t| if (std.mem.startsWith(u8, t.name, "v.deepstack")) return error.UnsupportedVisionFile;
    }

    // ---- a picture ----------------------------------------------------------

    /// Device memory that a picture of columns x rows tokens takes while it runs.
    pub fn deviceBytes(columns: u32, rows: u32) usize {
        const plan = Plan.init(columns, rows) catch return 0;
        return plan.bytes();
    }

    /// Encode a picture of columns x rows tokens. After error.CudaBufferAllocFailed, which comes
    /// before any work, a caller that finds `deviceBytes` of memory elsewhere may try again.
    /// @param pixels Red, green and blue of each pixel, line by line.
    /// @param out `out_width` values for each token, line by line.
    pub fn encode(self: *Encoder, columns: u32, rows: u32, pixels: []const u8, out: []f32) !void {
        const plan = try Plan.init(columns, rows);
        if (out.len != @as(usize, plan.used) / 4 * out_width) return error.InvalidPictureSize;
        try self.run(&plan, pixels, n_layers, out);
    }

    /// The patches' rows after the first `n` layers, the four of each token together.
    pub fn encodeLayers(self: *Encoder, columns: u32, rows: u32, pixels: []const u8, n: u32, out: []f32) !void {
        const plan = try Plan.init(columns, rows);
        if (n >= n_layers or out.len != @as(usize, plan.used) * width) return error.InvalidPictureSize;
        try self.run(&plan, pixels, n, out);
    }

    /// The device memory of a picture that runs.
    const Work = struct {
        places: Buffer = none,
        turns: Buffer = none,
        hidden: Buffer = none,
        x: Buffer = none,
        shared: Buffer = none,
        pieces: [2]Buffer = @splat(none),

        fn init(memory: *const Buffer, plan: *const Plan) !Work {
            var self = Work{};
            errdefer self.deinit();
            var cut = buffer.Block{ .memory = memory.* };
            const sizes = plan.sizes();
            inline for (@typeInfo(Plan.Sizes).@"struct".field_names) |name| @field(self, name) = try cut.take(@field(sizes, name));
            for (&self.pieces) |*b| b.* = try cut.take(piece_bytes);
            return self;
        }

        fn deinit(self: *Work) void {
            inline for (@typeInfo(Plan.Sizes).@"struct".field_names) |name| buffer.freeBuffer(&@field(self, name));
            for (&self.pieces) |*b| buffer.freeBuffer(b);
        }
    };

    fn run(self: *Encoder, p: *const Plan, pixels: []const u8, layers: u32, out: []f32) !void {
        if (pixels.len != p.pixelBytes()) return error.InvalidPictureSize;
        const ctx = self.ctx;
        var memory = try buffer.createCacheBuffer(ctx, p.bytes());
        defer buffer.freeBuffer(&memory);
        const places = try self.allocator.alloc(u32, p.all);
        defer self.allocator.free(places);
        p.placesInto(places);
        const turns = try self.allocator.alloc(Turn, @max(p.rows, p.columns));
        defer self.allocator.free(turns);
        for (turns, 0..) |*turn, by| turn.* = turnOf(by);

        var w = try Work.init(&memory, p);
        defer w.deinit();
        _ = shim.rocm_direct_launches(ctx, 1);
        var pass = Pass{ .of = self, .p = p, .w = &w, .end = if (layers == n_layers) n_pieces else 1 + layers, .cmd = try command.beginCommand(ctx) };
        defer pass.deinit();
        const pixels_there = try pass.part(&w.shared, 0, p.pixelBytes());
        const input = try pass.part(&w.shared, p.inputAt(), @as(usize, p.all) * patch_values * 2);
        buffer.upload(ctx, pixels_there, pixels);
        buffer.upload(ctx, &w.places, std.mem.sliceAsBytes(places));
        buffer.upload(ctx, &w.turns, std.mem.sliceAsBytes(turns));
        for (0..@min(2, pass.end)) |i| pass.copy(i, 0); // after the pixels, which would wait for them

        const start = StartPush{ .used = p.used, .rows = p.rows, .columns = p.columns };
        pass.launch(.qwen_vision_patches, .{ p.all, 1, 1 }, patch_values / 8, &.{ pixels_there, &w.places, input }, start);
        const first = pass.begin();
        pass.product(.qwen_vision_rows, p.all / block, &.{
            try pass.field(first, First, "patches"), input, try pass.field(first, First, "bias"), &w.hidden,
        }, .{ .columns = patch_values, .tiles = width / tile, .next = width, .scale = 2.0 / 255.0 });
        pass.last();
        pass.launch(.qwen_vision_start, .{ p.all, 1, 1 }, width / 8, &.{ &w.hidden, &w.places, try pass.field(first, First, "table") }, start);
        pass.done();

        for (0..layers) |_| try pass.layer();
        if (layers == n_layers) try pass.project();
        const good = shim.rocm_commit_and_wait_checked(pass.cmd.handle) != 0;
        pass.cmd.handle = null;
        if (!good) return error.VisionDispatchFailed;
        buffer.download(ctx, &w.hidden, std.mem.sliceAsBytes(out));
    }

    /// The launches of a picture, and the copies that bring the weights ahead of them.
    const Pass = struct {
        of: *Encoder,
        p: *const Plan,
        w: *Work,
        cmd: command.CudaCommand,
        /// Views that live until the launches are done.
        views: [512]Buffer = undefined,
        n_views: usize = 0,
        /// The piece of the weights that the launches read, the end of them, and the copies under way (rocm_fill).
        now: usize = 0,
        end: usize,
        fills: [2]u64 = @splat(0),

        fn deinit(self: *Pass) void {
            if (self.cmd.handle != null) self.cmd.commitAndWait();
            shim.rocm_end_fills(self.of.ctx);
            for (self.views[0..self.n_views]) |*b| buffer.freeBuffer(b);
        }

        fn launch(self: *Pass, kernel: Kernel, grid: [3]u32, threads: u32, buffers: []const *const Buffer, push: anytype) void {
            self.cmd.dispatch(&self.of.pipes[@backingInt(kernel)], grid, .{ threads, 1, 1 }, buffers, &push, @sizeOf(@TypeOf(push)), 0);
        }

        /// A product with `rows` launch groups of the input's rows.
        fn product(self: *Pass, kernel: Kernel, rows: u32, buffers: []const *const Buffer, push: ProductPush) void {
            const shape = kernel.shape();
            self.launch(kernel, .{ rows, groupsOf(push.tiles, shape.tiles), 1 }, shape.waves * 32, buffers, push);
        }

        fn part(self: *Pass, b: *const Buffer, at: usize, size: usize) !*const Buffer {
            if (self.n_views == self.views.len) return error.OutOfMemory;
            const view = &self.views[self.n_views];
            view.* = try buffer.aliasBuffer(b, at, size);
            self.n_views += 1;
            return view;
        }

        fn field(self: *Pass, piece: *const Buffer, comptime T: type, comptime name: []const u8) !*const Buffer {
            return self.part(piece, @offsetOf(T, name), @sizeOf(@FieldType(T, name)));
        }

        fn copy(self: *Pass, i: usize, after: u64) void {
            const from = self.of.weights[0].piece(i);
            self.fills[i % 2] = shim.rocm_fill(self.of.ctx, self.w.pieces[i % 2].handle, from.ptr, from.len, after);
        }

        /// The next piece of the weights: the launch after this is the first that reads it.
        fn begin(self: *Pass) *const Buffer {
            const to = &self.w.pieces[self.now % 2];
            const fill = self.fills[self.now % 2];
            if (fill != 0) shim.rocm_first_read(self.of.ctx, fill) else buffer.uploadAsync(self.of.ctx, to, self.of.weights[0].piece(self.now));
            return to;
        }

        /// The launch after this is the last that reads the piece.
        fn last(self: *Pass) void {
            shim.rocm_last_read(self.of.ctx, self.fills[self.now % 2]);
        }

        /// All launches that read the piece are recorded. The one after the next takes its memory.
        fn done(self: *Pass) void {
            const fill = self.fills[self.now % 2];
            if (fill != 0 and self.now + 2 < self.end) self.copy(self.now + 2, fill);
            self.now += 1;
        }

        fn layer(self: *Pass) !void {
            const p = self.p;
            const w = self.w;
            const piece = self.begin();
            const norms = try self.field(piece, Layer, "norm");
            const norm = [2]*const Buffer{ norms, try self.part(norms, @sizeOf(Norm), @sizeOf(Norm)) };
            const side = p.keyBytes();
            const all = Heads{
                .matrix = try self.field(piece, Layer, "heads"),
                .bias = try self.field(piece, Layer, "heads_bias"),
                .keys = try self.part(&w.shared, 0, side),
                .values = try self.part(&w.shared, side, side),
                .queries = try self.part(&w.shared, 2 * side, @as(usize, p.some) * heads * head_rows * 2),
            };
            const out = [2]*const Buffer{ try self.field(piece, Layer, "out"), try self.field(piece, Layer, "out_bias") };
            const up = [2]*const Buffer{ try self.field(piece, Layer, "up"), try self.field(piece, Layer, "up_bias") };
            const down = [2]*const Buffer{ try self.field(piece, Layer, "down"), try self.field(piece, Layer, "down_bias") };
            const act = try self.part(&w.shared, 0, @as(usize, p.some) * inner_rows * 2);

            // Attention needs all keys and values, but only some queries at a time.
            const at_once = p.some == p.all;
            const query_tiles = heads * head_rows / tile;
            var row: u32 = 0;
            while (row < p.all) : (row += p.together(row)) {
                self.normalize(norm[0], row);
                self.turned(all, row, if (at_once) 0 else query_tiles, 3 * query_tiles);
            }
            row = 0;
            while (row < p.all) : (row += p.together(row)) {
                if (!at_once) {
                    self.normalize(norm[0], row);
                    self.turned(all, row, 0, query_tiles);
                }
                self.attend(all, row);
                self.product(.qwen_vision_add, self.groups(row), &.{ out[0], &w.x, out[1], &w.hidden }, .{ .columns = width, .tiles = width / tile, .first = row });
            }
            row = 0;
            while (row < p.all) : (row += p.together(row)) {
                self.normalize(norm[1], row);
                self.product(.qwen_vision_curve, self.groups(row), &.{ up[0], &w.x, up[1], act }, .{ .columns = width, .tiles = inner_rows / tile, .next = inner_rows });
                if (row + p.together(row) == p.all) self.last();
                self.product(.qwen_vision_add, self.groups(row), &.{ down[0], act, down[1], &w.hidden }, .{ .columns = inner_rows, .tiles = width / tile, .first = row });
            }
            self.done();
        }

        /// Launch groups for the rows from `row` on that go together.
        fn groups(self: *const Pass, row: u32) u32 {
            return self.p.together(row) / block;
        }

        fn normalize(self: *Pass, norm: *const Buffer, row: u32) void {
            self.launch(.qwen_vision_norm, .{ self.groups(row) * block, 1, 1 }, 160, &.{ &self.w.hidden, norm, &self.w.x }, NormPush{ .first = row, .used = self.p.used });
        }

        const Heads = struct { matrix: *const Buffer, bias: *const Buffer, queries: *const Buffer, keys: *const Buffer, values: *const Buffer };

        /// Tiles `from` to `end` of the matrix of queries, keys and values, for the rows from `row` on.
        fn turned(self: *Pass, h: Heads, row: u32, from: u32, end: u32) void {
            const p = self.p;
            const shape = Kernel.qwen_vision_heads.shape();
            self.launch(.qwen_vision_heads, .{ self.groups(row), groupsOf(end - from, shape.tiles), 1 }, shape.waves * 32, &.{
                h.matrix, &self.w.x, h.bias, &self.w.places, &self.w.turns, h.queries, h.keys, h.values,
            }, HeadsPush{ .used = p.used, .tiles = p.all / tile, .some = p.some / tile, .first = row, .matrix = from, .matrix_tiles = end });
        }

        /// The rows from `row` on, by launches of less than about a millisecond, which run side by side.
        fn attend(self: *Pass, h: Heads, row: u32) void {
            const p = self.p;
            const shape = Kernel.qwen_vision_attention.shape();
            const together: u32 = @intCast(std.math.clamp(heads * chunk * chunk / (@as(u64, p.together(row)) * p.all), 1, heads));
            var head: u32 = 0;
            while (head < heads) : (head += together) {
                const push = AttentionPush{ .used = p.used, .tiles = p.all / tile, .some = p.some / tile, .first = row, .head = head };
                const grid = [3]u32{ groupsOf(self.groups(row) * (block / tile), shape.tiles), @min(together, heads - head), 1 };
                const buffers = [_]*const Buffer{ h.queries, h.keys, h.values, &self.w.x };
                const pipe = &self.of.pipes[@backingInt(Kernel.qwen_vision_attention)];
                if (head == 0)
                    self.cmd.dispatch(pipe, grid, .{ shape.waves * 32, 1, 1 }, &buffers, &push, @sizeOf(AttentionPush), 0)
                else
                    self.cmd.dispatchUnordered(pipe, grid, .{ shape.waves * 32, 1, 1 }, &buffers, &push, @sizeOf(AttentionPush), 0);
            }
        }

        /// Four patches make a token, and two products the text model's row of it.
        fn project(self: *Pass) !void {
            const p = self.p;
            const w = self.w;
            const x = try self.part(&w.shared, 0, p.midBytes());
            const act = try self.part(&w.shared, p.midBytes(), p.midBytes());
            const tokens = p.tokens / block;
            for (0..2) |i| {
                const piece = self.begin();
                if (i == 0) self.launch(.qwen_vision_norm, .{ p.all, 1, 1 }, 160, &.{ &w.hidden, try self.field(piece, Half, "norm"), x }, NormPush{ .first = 0, .merge = 4, .used = p.used });
                self.last();
                self.product(.qwen_vision_curve_erf, tokens, &.{ try self.field(piece, Half, "matrix"), x, try self.field(piece, Half, "bias"), act }, .{
                    .columns = mid,
                    .tiles = mid / 2 / tile,
                    .next = mid,
                    .first = @intCast(i * mid / 2),
                });
                self.done();
            }
            const piece = self.begin();
            self.last();
            self.product(.qwen_vision_rows, tokens, &.{ try self.field(piece, Last, "matrix"), act, try self.field(piece, Last, "bias"), &w.hidden }, .{
                .columns = mid,
                .tiles = out_width / tile,
                .next = out_width,
            });
            self.done();
        }
    };
};

// ---- the file ---------------------------------------------------------------

/// Where the file has the weights.
const Sources = struct {
    const Of = struct { weight: Source = .{}, bias: []align(1) const f32 = &.{} };
    const OfLayer = struct { ln1: Of = .{}, ln2: Of = .{}, attn_qkv: Of = .{}, attn_out: Of = .{}, ffn_up: Of = .{}, ffn_down: Of = .{} };

    layers: [n_layers]OfLayer,
    /// The patches' matrix is the sum of two, one for each of a video's frames: a picture is both.
    frames: [2]Source,
    bias: []align(1) const f32,
    table: Source,
    post_ln: Of,
    first: Of,
    second: Of,

    const File = struct {
        g: *const gguf.GGUFFile,
        mapped: []const u8,

        /// A tensor with these dimensions, F32, or for a matrix F16 or BF16.
        fn tensor(self: File, name: []const u8, dims: []const u64) !Source {
            const info = self.g.findTensor(name) orelse {
                log.err("{s} is missing", .{name});
                return error.UnsupportedVisionFile;
            };
            const kind = info.type_;
            const small = dims.len == 1;
            const bytes = if (kind == .f32 or (!small and (kind == .f16 or kind == .bf16)))
                @import("qwen4_dflash.zig").tensorBytes(self.g, self.mapped, name, kind, dims) catch null
            else
                null;
            var rows: usize = 1;
            for (dims[1..]) |n| rows *= @intCast(n);
            return .{ .kind = kind, .rows = rows, .columns = @intCast(dims[0]), .bytes = bytes orelse {
                log.err("{s} is not the tensor that this encoder reads", .{name});
                return error.UnsupportedVisionFile;
            } };
        }

        fn floats(self: File, name: []const u8, n: u64) ![]align(1) const f32 {
            return std.mem.bytesAsSlice(f32, (try self.tensor(name, &.{n})).bytes);
        }

        /// `name`.weight and `name`.bias; a vector's weight if `columns` is 0.
        fn both(self: File, name: []const u8, rows: u64, columns: u64) !Of {
            var scratch: [2][64]u8 = undefined;
            const weight = try std.fmt.bufPrint(&scratch[0], "{s}.weight", .{name});
            const bias = try std.fmt.bufPrint(&scratch[1], "{s}.bias", .{name});
            return .{
                .weight = try self.tensor(weight, if (columns == 0) &.{rows} else &.{ columns, rows }),
                .bias = try self.floats(bias, rows),
            };
        }
    };

    fn find(self: *Sources, file: File) !void {
        for (&self.layers, 0..) |*layer, l| {
            inline for (.{
                .{ "ln1", width, 0 },          .{ "ln2", width, 0 },        .{ "attn_qkv", 3 * width, width },
                .{ "attn_out", width, width }, .{ "ffn_up", inner, width }, .{ "ffn_down", width, inner },
            }) |of| {
                var scratch: [32]u8 = undefined;
                @field(layer, of[0]) = try file.both(try std.fmt.bufPrint(&scratch, "v.blk.{d}.{s}", .{ l, of[0] }), of[1], of[2]);
            }
        }
        for (&self.frames, [_][]const u8{ "v.patch_embd.weight", "v.patch_embd.weight.1" }) |*frame, name| {
            frame.* = try file.tensor(name, &.{ patch, patch, 3, width });
            frame.rows = width;
            frame.columns = patch_values;
        }
        self.bias = try file.floats("v.patch_embd.bias", width);
        self.table = try file.tensor("v.position_embd.weight", &.{ width, table_side * table_side });
        self.post_ln = try file.both("v.post_ln", width, 0);
        self.first = try file.both("mm.0", mid, mid);
        self.second = try file.both("mm.2", out_width, mid);
    }
};

/// Brings the file's values into the order of the kernels.
const Load = struct {
    to: *Weights,
    from: *const Sources,

    fn pieces(self: Load, begin: usize, end: usize) void {
        for (begin..end) |i| switch (i) {
            0 => self.start(),
            1...n_layers => self.layer(i - 1),
            n_layers + 1, n_layers + 2 => {
                const half = i - n_layers - 1;
                const to = &self.to.halves[half];
                const from = &self.from.first;
                from.weight.into(&to.matrix, mid / 2, mid, half * (mid / 2), false);
                @memcpy(&to.bias, from.bias[half * (mid / 2) ..][0 .. mid / 2]);
                norm(&to.norm, &self.from.post_ln);
            },
            else => {
                self.from.second.weight.into(&self.to.last.matrix, out_width, mid, 0, false);
                @memcpy(&self.to.last.bias, self.from.second.bias);
            },
        };
    }

    fn norm(to: *Norm, from: *const Sources.Of) void {
        @memcpy(std.mem.sliceAsBytes(to[0..width]), from.weight.bytes);
        @memcpy(to[width..], from.bias);
    }

    fn layer(self: Load, l: usize) void {
        const to = &self.to.layers[l];
        const from = &self.from.layers[l];
        from.attn_qkv.weight.into(&to.heads, 3 * heads * head_rows, width, 0, true);
        for (&to.heads_bias, 0..) |*b, row| b.* = if (headRow(row)) |r| from.attn_qkv.bias[r] else 0;
        for (0..heads) |head| {
            // Attention sums up its weights in an empty channel of the values, and takes
            // the largest score off the others by one of the keys: both are 1.
            to.heads_bias[(2 * heads + head) * head_rows + channels] = 1;
            to.heads_bias[(heads + head) * head_rows + top_channel] = 1;
        }
        from.attn_out.weight.into(&to.out, width, width, 0, false);
        @memcpy(&to.out_bias, from.attn_out.bias);
        from.ffn_up.weight.into(&to.up, inner_rows, width, 0, false);
        @memcpy(to.up_bias[0..inner], from.ffn_up.bias);
        @memset(to.up_bias[inner..], 0);
        from.ffn_down.weight.into(&to.down, width, inner_rows, 0, false);
        @memcpy(&to.down_bias, from.ffn_down.bias);
        norm(&to.norm[0], &from.ln1);
        norm(&to.norm[1], &from.ln2);
    }

    /// The kernels take pixels from 0 to 255, which F16 holds exactly, for values from -1 to 1: the bias makes up for it.
    fn start(self: Load) void {
        const to = &self.to.first;
        const table = self.from.table;
        for (0..table_side * table_side * width / 8) |i| {
            const v: @Vector(8, f32) = if (table.kind == .f32) @bitCast(table.bytes[i * 32 ..][0..32].*) else table.eight(0, i * 8);
            to.table[i * 8 ..][0..8].* = v;
        }
        for (0..width) |row| {
            var sum: f64 = 0;
            for (0..patch_values / 8) |c| {
                var v: @Vector(8, f32) = @splat(0);
                for (self.from.frames) |frame| v += if (frame.kind == .f32) @as(@Vector(8, f32), @bitCast(frame.bytes[(row * patch_values + c * 8) * 4 ..][0..32].*)) else frame.eight(row, c * 8);
                const rounded: @Vector(8, f16) = @floatCast(v);
                to.patches[placeOf(patch_values, row, c * 8)..][0..8].* = rounded;
                sum += @reduce(.Add, @as(@Vector(8, f64), rounded));
            }
            to.bias[row] = @floatCast(self.from.bias[row] - sum);
        }
    }
};

test "a head's channels that turn together are neighbours, and none is missing" {
    var seen: [3 * width]u8 = @splat(0);
    for (0..3 * heads * head_rows) |row| {
        const from = headRow(row) orelse continue;
        seen[from] += 1;
        const kind = row / (heads * head_rows);
        try std.testing.expectEqual(kind, from / width);
        try std.testing.expectEqual(row / head_rows % heads, from % width / channels);
        const channel = from % channels;
        if (kind == 2) {
            try std.testing.expectEqual(row % head_rows, channel);
        } else {
            const pair = channel % (channels / 2);
            // The first half of the pairs turns by the row, with the first 40 matrix rows of the head.
            try std.testing.expectEqual(pair >= channels / 4, row % head_rows >= head_rows / 2);
            if (row % 2 == 0) try std.testing.expectEqual(from + channels / 2, headRow(row + 1).?);
        }
    }
    for (seen) |n| try std.testing.expectEqual(1, n);
    // Two of the empty ones are 1 for attention.
    for (0..heads) |head| {
        try std.testing.expectEqual(null, headRow((heads + head) * head_rows + top_channel));
        try std.testing.expectEqual(null, headRow((2 * heads + head) * head_rows + channels));
    }
}

test "matrices get into the kernels' order from each of the file's types" {
    const gpa = std.testing.allocator;
    const rows = 40;
    const columns = 24;
    var values: [rows * columns]f32 = undefined;
    for (&values, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) / 8 - 50;
    var small: [rows * columns]f16 = undefined;
    for (&small, values) |*s, v| s.* = @floatCast(v);
    const to = try gpa.alloc(f16, matrix(48, 32));
    defer gpa.free(to);
    for ([_]Source{
        .{ .bytes = std.mem.sliceAsBytes(&values), .kind = .f32, .rows = rows, .columns = columns },
        .{ .bytes = std.mem.sliceAsBytes(&small), .kind = .f16, .rows = rows, .columns = columns },
    }) |source| {
        @memset(to, -1);
        source.into(to, 32, 32, 16, false);
        for (0..32) |row| for (0..32) |column| {
            const there = row + 16 < rows and column < columns;
            const want: f16 = if (there) @floatCast(values[(row + 16) * columns + column]) else 0;
            try std.testing.expectEqual(want, to[placeOf(32, row, column) + column % 8]);
        };
    }
    // 1, -2, 0.5 and 100 as BF16.
    const brain = [8]u16{ 0x3f80, 0xc000, 0x3f00, 0x42c8, 0, 0, 0, 0 };
    const eight: [8]f16 = (Source{ .bytes = std.mem.sliceAsBytes(&brain), .kind = .bf16, .rows = 1, .columns = 8 }).eight(0, 0);
    try std.testing.expectEqual([8]f16{ 1, -2, 0.5, 100, 0, 0, 0, 0 }, eight);
}

test "patches lie token by token" {
    const gpa = std.testing.allocator;
    for ([_][2]u32{ .{ 1, 1 }, .{ 2, 1 }, .{ 14, 8 }, .{ 3, 200 }, .{ 53, 49 }, .{ 64, 41 }, .{ 128, 128 }, .{ 1, max_tokens } }) |size| {
        const p = try Plan.init(size[0], size[1]);
        try std.testing.expect(p.all % block == 0 and p.all >= p.used and p.all - p.used < block);
        const places = try gpa.alloc(u32, p.all);
        defer gpa.free(places);
        p.placesInto(places);
        for (places[0..p.used], 0..) |at, row| {
            const x = at & 0xffff;
            const y = at >> 16;
            try std.testing.expect(x < p.columns and y < p.rows);
            try std.testing.expectEqual(row, (y / 2 * size[0] + x / 2) * 4 + y % 2 * 2 + x % 2);
        }
        for (places[p.used..]) |at| try std.testing.expectEqual(places[p.used - 1], at);
        // Every row goes through the layers' launches once, in whole launch groups.
        var row: u32 = 0;
        while (row < p.all) : (row += p.together(row))
            try std.testing.expect(p.together(row) % block == 0 and p.together(row) > 0 and p.together(row) <= p.some and row + p.together(row) <= p.all);
        try std.testing.expectEqual(p.all, row);
    }
    for ([_][2]u32{ .{ 0, 1 }, .{ 1, 0 }, .{ 129, 128 }, .{ 65536, 65536 } }) |size|
        try std.testing.expectError(error.InvalidPictureSize, Plan.init(size[0], size[1]));
}

test "the memory of a picture" {
    try std.testing.expectEqual(0, Encoder.deviceBytes(0, 4));
    // The two buffers for the weights and little else, up to a quarter of a gigabyte for 4,096 tokens.
    try std.testing.expect(Encoder.deviceBytes(8, 8) < 80 << 20);
    try std.testing.expect(Encoder.deviceBytes(32, 32) < 130 << 20);
    try std.testing.expect(Encoder.deviceBytes(64, 64) < 250 << 20);
    try std.testing.expect(Encoder.deviceBytes(128, 128) < 900 << 20);
    var pieces: usize = 0;
    const weights = try std.testing.allocator.create(Weights);
    defer std.testing.allocator.destroy(weights);
    for (0..n_pieces) |i| {
        try std.testing.expect(weights.piece(i).len <= piece_bytes);
        pieces += weights.piece(i).len;
    }
    try std.testing.expectEqual(@sizeOf(Weights), pieces);
}

test "angles of rows and columns" {
    try std.testing.expectEqual([2]f32{ 1, 0 }, turnOf(0)[17]);
    const turn = turnOf(5);
    try std.testing.expectApproxEqAbs(@cos(5.0), turn[0][0], 1e-7);
    try std.testing.expectApproxEqAbs(@sin(5.0 / @sqrt(10000.0)), turn[9][1], 1e-7);
    // The empty pairs do not turn: one of the keys' is 1 in every row.
    try std.testing.expectEqual([2]f32{ 1, 0 }, turn[18]);
}
