//! GGUF metadata and execution layout for the fixed-loop Inkling 2 Mini decoder.
//! @section Model Format & Loading
//!
//! The layout maps chronological visits to physical weight layers while
//! keeping an independent cache slot for each visit.
const std = @import("std");
pub const default_context_length: u32 = 4096;
const gguf = @import("gguf.zig");

pub const architecture = "inkling2_loop";
pub const max_layers = 64;
pub const max_visits = 128;
pub const max_depth_blocks = 16;
pub const max_context = 1_048_576;
/// Headroom for Vulkan allocations and display use outside the tensor/cache plan.
pub const vulkan_memory_reserve = 256 * 1024 * 1024;
/// Prompt rows the ROCm engine (forward_inkling.zig) attends together, and the
/// keys one of its prompt-attention groups covers. Here so that contextBytes,
/// which every backend's tests build, sizes what that engine allocates.
pub const prefill_panel: u32 = 64;
pub const attention_tile: u32 = 128;
/// The fewest rows the ROCm prompt kernels give matrix tiles; fewer take
/// row-wise kernels.
pub const min_tile_rows: u32 = 8;

/// Rows of the next prompt chunk when `remaining` rows are left and a chunk
/// holds at most `batch` rows, a multiple of prefill_panel. Chunks start on
/// panel boundaries, and every panel meets the kernels and FP32 GEMM shapes it
/// would as a chunk of its own: the matrix kernels compute each row alone,
/// the FP32 GEMMs split at 64 rows, and attention runs and tiles per panel.
/// So any width gives the 64-row schedule's results. A last panel shorter
/// than min_tile_rows takes the row-wise kernels in that schedule, so it
/// stays a chunk of its own here too.
pub fn promptChunkRows(remaining: usize, batch: u32) usize {
    if (remaining > batch) return batch;
    const tail = remaining % prefill_panel;
    if (remaining > prefill_panel and tail != 0 and tail < min_tile_rows) return remaining - tail;
    return remaining;
}

/// Attention tiles of attention_tile keys that `keys` keys fill.
pub fn keyTiles(keys: u32) u32 {
    return std.math.divCeil(u32, keys, attention_tile) catch unreachable;
}

/// The key tiles that the ROCm engine records into a cached decode or
/// verification graph for a chunk that needs `tiles`: the power of two at or
/// above it, capped at the context's tiles. One graph serves every chunk of
/// that power-of-two bucket, so panelTiles keeps this budget on replay.
pub fn graphTiles(tiles: u32, context: u32) u32 {
    return @min(@as(u32, 1) << @intCast(std.math.log2_int_ceil(u32, tiles)), keyTiles(context));
}

/// The key tiles that one attention panel spans when the keys up to its last
/// row are `keys`. A decode step or a verification (`replayed`) keeps the
/// budget its chunk was recorded with (graphTiles): its graph replays at later
/// positions of the bucket, whose newest tiles that budget still covers. A
/// prompt panel spans the tiles up to its own last row, as when it is a chunk
/// of its own: one tile writes the output directly, more merge partials, and
/// the two round differently.
pub fn panelTiles(recorded: u32, replayed: bool, keys: u32) u32 {
    return if (replayed) recorded else keyTiles(keys);
}

/// The leading tiles whose keys all lie at least `extent` tokens before the
/// row at `position`. In a global visit no relative offset applies to them, and
/// the ROCm engine reads their keys once for several rows and heads
/// (inkling_attention_far).
pub fn farTiles(position: u32, extent: u32) u32 {
    return (position + 1 -| extent) / attention_tile;
}

pub const Layout = struct {
    layers: u32,
    hidden: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    experts: u32,
    active: u32,
    expert_width: u32,
    vocab: u32,
    padded_vocab: u32,
    context: u32,
    eps: f32,
    window: u32,
    sliding: [max_layers]bool,
    taps: u32,
    block_size: u32,
    relative_dim: u32,
    relative_extent: u32,
    qk_clip: f32,
    relative_clip: f32,
    scale_floor: u32,
    scale_alpha: f32,
    router_scale: f32,
    situ_beta: f32,
    situ_linear_beta: f32,
    logit_cap: f32,
    core_start: u32,
    core_end: u32,
    passes: u32,
    gate_rank: u32,

    pub fn read(file: *const gguf.GGUFFile) !Layout {
        const layers = try integer(file, "block_count");
        if (layers == 0 or layers > max_layers) return error.InvalidInklingMetadata;
        const pattern = file.metadata.get(architecture ++ ".attention.sliding_window_pattern") orelse
            return error.InvalidInklingMetadata;
        var sliding: [max_layers]bool = @splat(false);
        if (pattern != .array or pattern.array.len != layers) return error.InvalidInklingMetadata;
        for (pattern.array, 0..) |item, i| sliding[i] = item.asBool() orelse return error.InvalidInklingMetadata;
        const layout: Layout = .{
            .layers = layers,
            .hidden = try integer(file, "embedding_length"),
            .heads = try uniformInteger(file, "attention.head_count", layers),
            .kv_heads = try uniformInteger(file, "attention.head_count_kv", layers),
            .head_dim = try integer(file, "attention.key_length"),
            .experts = try integer(file, "expert_count"),
            .active = try integer(file, "expert_used_count"),
            .expert_width = try uniformInteger(file, "expert_feed_forward_length", layers),
            .padded_vocab = try integer(file, "vocab_size"),
            .vocab = try integer(file, "vocab_size_unpadded"),
            .context = try integer(file, "context_length"),
            .eps = try positive(file, "attention.layer_norm_rms_epsilon"),
            .window = try integer(file, "attention.sliding_window"),
            .sliding = sliding,
            .taps = try integer(file, "shortconv.l_cache"),
            .block_size = try integer(file, "attn_res.block_size"),
            .relative_dim = try integer(file, "attention.relative_length"),
            .relative_extent = try integer(file, "attention.relative_extent"),
            .qk_clip = try positive(file, "attention.qk_clip"),
            .relative_clip = try positive(file, "attention.relative_clip"),
            .scale_floor = try integer(file, "attention.log_scale_floor"),
            .scale_alpha = try nonnegative(file, "attention.log_scale_alpha", null),
            .router_scale = try nonnegative(file, "expert_weights_scale", 1),
            .situ_beta = try positive(file, "activation.situ_beta"),
            .situ_linear_beta = try positive(file, "activation.situ_linear_beta"),
            .logit_cap = try nonnegative(file, "final_logit_softcapping", 0),
            .core_start = try integer(file, "loop.start"),
            .core_end = try integer(file, "loop.end"),
            .passes = try integer(file, "loop.count"),
            .gate_rank = try integer(file, "loop.gate_rank"),
        };
        if (file.getBool(architecture ++ ".loop.varying") orelse false) return error.UnsupportedInklingLayout;
        if ((file.getU32(architecture ++ ".attention.value_length") orelse layout.head_dim) != layout.head_dim or
            (file.getU32(architecture ++ ".attention.key_length_swa") orelse layout.head_dim) != layout.head_dim or
            (file.getU32(architecture ++ ".attention.value_length_swa") orelse layout.head_dim) != layout.head_dim)
            return error.UnsupportedInklingLayout;
        if (layout.heads > 64 or layout.head_dim > 128 or layout.heads % layout.kv_heads != 0 or
            layout.experts > 256 or layout.active > @min(layout.experts, 16) or layout.relative_dim > 64 or
            layout.hidden > 8192 or layout.expert_width > 8192 or layout.gate_rank > 256 or
            layout.padded_vocab > 1_000_000 or layout.vocab > layout.padded_vocab or
            layout.context > max_context or layout.window > layout.context or layout.relative_extent > layout.context or
            layout.taps < 2 or layout.taps > 64 or
            layout.core_start >= layout.core_end or layout.core_end > layers or
            layout.core_start % layout.block_size != 0 or layout.core_end % layout.block_size != 0 or
            layout.passes < 2 or layout.passes > 8)
            return error.UnsupportedInklingLayout;
        if (layout.visitCount() > max_visits or (layout.visitCount() - 1) / layout.block_size + 1 > max_depth_blocks)
            return error.UnsupportedInklingLayout;
        const tokens = file.metadata.get("tokenizer.ggml.tokens") orelse return error.InvalidInklingMetadata;
        if (tokens != .array or tokens.array.len != layout.vocab) return error.InvalidInklingMetadata;
        return layout;
    }

    pub fn visitCount(self: Layout) u32 {
        return self.layers + (self.passes - 1) * (self.core_end - self.core_start);
    }

    /// Rows of a visit's K/V cache in a `context`-token engine: a sliding
    /// layer's visit keeps its window and one prefill panel, a global one
    /// the whole context.
    pub fn visitCapacity(self: Layout, visit: u32, context: u32) u32 {
        return if (self.sliding[self.physicalLayer(visit)]) @min(context, self.window + prefill_panel - 1) else context;
    }

    /// Device bytes of the ROCm engine's allocations that grow with the
    /// context: its caches (cacheBytes) and prompt attention's partial
    /// results (promptPartialBytes). The rest does not depend on the context.
    pub fn contextBytes(self: Layout, context: u32) u64 {
        return self.cacheBytes(context) + self.promptPartialBytes(context);
    }

    /// Every visit's F16 K and V cache.
    pub fn cacheBytes(self: Layout, context: u32) u64 {
        const row: u64 = 2 * @as(u64, self.kv_heads) * self.head_dim * @sizeOf(f16);
        var total: u64 = 0;
        for (0..self.visitCount()) |visit| total += row * self.visitCapacity(@intCast(visit), context);
        return total;
    }

    /// Prompt attention's partial results: one per panel row, head and
    /// attention_tile keys of the context.
    pub fn promptPartialBytes(self: Layout, context: u32) u64 {
        const key_groups = std.math.divCeil(u64, context, attention_tile) catch unreachable;
        return @as(u64, prefill_panel) * self.heads * key_groups * (self.head_dim + 2) * @sizeOf(f32);
    }

    /// Traverse the prefix, the loop body once per pass, and then the suffix.
    /// The visit index is the cache slot. The physical index only selects weights.
    pub fn physicalLayer(self: Layout, visit: u32) u32 {
        if (visit < self.core_start) return visit;
        const span = self.core_end - self.core_start;
        const loop_visits = self.passes * span;
        const offset = visit - self.core_start;
        if (offset < loop_visits) return self.core_start + offset % span;
        return self.core_end + offset - loop_visits;
    }
};

pub const Depth = struct {
    ids: [max_depth_blocks]u32 = @splat(0),
    len: u32 = 0,

    pub fn slice(self: *const Depth) []const u32 {
        return self.ids[0..self.len];
    }

    fn append(self: *Depth, id: u32) void {
        self.ids[self.len] = id;
        self.len += 1;
    }
};

/// The saved residual blocks visible at each visit. On a loop restart the
/// active depth is restored to the prelude and the prior pass becomes the
/// separate message bank.
pub const Traversal = struct {
    active: Depth = .{},
    prelude: Depth = .{},
    bank: Depth = .{},

    pub const Step = struct {
        physical: u32,
        uses_message: bool,
        save_prelude: bool,
        restart_pass: bool,
        attn_depth: Depth,
        save_block: ?u32,
    };

    pub fn visit(self: *Traversal, d: Layout, index: u32) Step {
        const physical = d.physicalLayer(index);
        const span = d.core_end - d.core_start;
        const uses_message = index >= d.core_start + span and index < d.core_start + d.passes * span;
        const save_prelude = index == d.core_start;
        const restart_pass = uses_message and physical == d.core_start;
        if (save_prelude) {
            self.prelude = self.active;
        } else if (restart_pass) {
            self.bank = .{};
            for (self.active.slice()[self.prelude.len + 1 ..]) |id| self.bank.append(id);
            self.active = self.prelude;
        }
        const attn_depth = self.active;
        const save_block = if (physical % d.block_size == 0) index / d.block_size else null;
        if (save_block) |id| self.active.append(id);
        return .{
            .physical = physical,
            .uses_message = uses_message,
            .save_prelude = save_prelude,
            .restart_pass = restart_pass,
            .attn_depth = attn_depth,
            .save_block = save_block,
        };
    }
};

fn integer(file: *const gguf.GGUFFile, comptime field: []const u8) !u32 {
    const value = file.getU32(architecture ++ "." ++ field) orelse return error.InvalidInklingMetadata;
    return if (value > 0) value else error.InvalidInklingMetadata;
}

fn uniformInteger(file: *const gguf.GGUFFile, comptime field: []const u8, layers: u32) !u32 {
    const key = architecture ++ "." ++ field;
    const value = file.metadata.get(key) orelse return error.InvalidInklingMetadata;
    if (value.asU32() != null) return integer(file, field);
    if (value != .array or value.array.len != layers) return error.InvalidInklingMetadata;
    const first = value.array[0].asU32() orelse return error.InvalidInklingMetadata;
    if (first == 0) return error.InvalidInklingMetadata;
    for (value.array[1..]) |item| {
        if (item.asU32() != first) return error.UnsupportedInklingLayout;
    }
    return first;
}

fn nonnegative(file: *const gguf.GGUFFile, comptime field: []const u8, default: ?f32) !f32 {
    const value = file.getF32(architecture ++ "." ++ field) orelse default orelse return error.InvalidInklingMetadata;
    if (!std.math.isFinite(value) or value < 0) return error.InvalidInklingMetadata;
    return value;
}

fn positive(file: *const gguf.GGUFFile, comptime field: []const u8) !f32 {
    const value = try nonnegative(file, field, null);
    return if (value > 0) value else error.InvalidInklingMetadata;
}

test "loop visits share only the middle layers' weights" {
    var layout: Layout = undefined;
    layout.layers = 24;
    layout.core_start = 6;
    layout.core_end = 18;
    layout.passes = 3;
    layout.block_size = 6;
    try std.testing.expectEqual(@as(u32, 48), layout.visitCount());
    const boundaries = [_][2]u32{ .{ 0, 0 }, .{ 5, 5 }, .{ 6, 6 }, .{ 17, 17 }, .{ 18, 6 }, .{ 29, 17 }, .{ 30, 6 }, .{ 41, 17 }, .{ 42, 18 }, .{ 47, 23 } };
    for (boundaries) |pair| try std.testing.expectEqual(pair[1], layout.physicalLayer(pair[0]));

    var traversal: Traversal = .{};
    for (0..layout.visitCount()) |index| {
        const step = traversal.visit(layout, @intCast(index));
        if (index == 18 or index == 30) {
            try std.testing.expect(step.restart_pass);
            try std.testing.expectEqualSlices(u32, &.{0}, step.attn_depth.slice());
            try std.testing.expectEqualSlices(u32, &.{@as(u32, @intCast(index / 6 - 1))}, traversal.bank.slice());
        }
    }
    try std.testing.expectEqualSlices(u32, &.{ 0, 5, 6, 7 }, traversal.active.slice());
}

test "an Inkling 2 Mini context's device bytes" {
    var layout: Layout = undefined;
    layout.layers = 24;
    layout.core_start = 6;
    layout.core_end = 18;
    layout.passes = 3;
    layout.heads = 24;
    layout.kv_heads = 8;
    layout.head_dim = 128;
    layout.window = 1024;
    layout.sliding = @splat(true);
    for ([_]u32{ 5, 11, 17, 23 }) |global| layout.sliding[global] = false;
    // Layers 5 and 23 are visited once, 11 and 17 three times: 8 global visits of 48.
    var globals: u32 = 0;
    for (0..layout.visitCount()) |visit| {
        if (layout.visitCapacity(@intCast(visit), 262144) == 262144) globals += 1 else try std.testing.expectEqual(@as(u32, 1087), layout.visitCapacity(@intCast(visit), 262144));
    }
    try std.testing.expectEqual(@as(u32, 8), globals);
    const row = 2 * 8 * 128 * 2;
    const partials = 64 * 24 * 130 * 4;
    try std.testing.expectEqual(@as(u64, row * (8 * 262144 + 40 * 1087)), layout.cacheBytes(262144));
    try std.testing.expectEqual(@as(u64, partials * 2048), layout.promptPartialBytes(262144));
    try std.testing.expectEqual(@as(u64, row * (8 * 262144 + 40 * 1087) + partials * 2048), layout.contextBytes(262144));
    try std.testing.expectEqual(@as(u64, row * 48 * 1000 + partials * 8), layout.contextBytes(1000));
}

test "far tiles end the relative extent before a panel's first row" {
    try std.testing.expectEqual(@as(u32, 0), farTiles(0, 1024));
    try std.testing.expectEqual(@as(u32, 0), farTiles(1150, 1024));
    // Key 127 is 1,024 tokens before position 1151.
    try std.testing.expectEqual(@as(u32, 1), farTiles(1151, 1024));
    for ([_]u32{ 1152, 4096, 9001, 262143 }) |position| for ([_]u32{ 256, 1024 }) |extent| {
        const next = farTiles(position, extent) * attention_tile;
        try std.testing.expect(position - (next - 1) >= extent);
        try std.testing.expect(position + 1 < next + attention_tile + extent);
    };
}

test "prompt chunks keep 64-row panels and leave short tails alone" {
    const cases = [_]struct { rows: usize, batch: u32, chunks: []const usize }{
        .{ .rows = 53, .batch = 512, .chunks = &.{53} },
        .{ .rows = 73, .batch = 512, .chunks = &.{73} },
        .{ .rows = 67, .batch = 512, .chunks = &.{ 64, 3 } },
        .{ .rows = 1027, .batch = 512, .chunks = &.{ 512, 512, 3 } },
        .{ .rows = 579, .batch = 512, .chunks = &.{ 512, 64, 3 } },
        .{ .rows = 4001, .batch = 1024, .chunks = &.{ 1024, 1024, 1024, 929 } },
        .{ .rows = 200, .batch = 64, .chunks = &.{ 64, 64, 64, 8 } },
        .{ .rows = 197, .batch = 64, .chunks = &.{ 64, 64, 64, 5 } },
    };
    for (cases) |case| {
        var start: usize = 0;
        for (case.chunks) |expected| {
            const rows = promptChunkRows(case.rows - start, case.batch);
            try std.testing.expectEqual(expected, rows);
            try std.testing.expect(start % prefill_panel == 0);
            start += rows;
        }
        try std.testing.expectEqual(case.rows, start);
    }
}

test "a graph recorded at the start of its tile bucket reaches the newest tile at its end" {
    const context: u32 = 393_216;
    for ([_]u32{ 1, 2, 5, 8 }) |rows| {
        var bucket: u5 = 0;
        while (true) : (bucket += 1) {
            const low: u32 = if (bucket == 0) 1 else (@as(u32, 1) << (bucket - 1)) + 1;
            const high = @min(@as(u32, 1) << bucket, keyTiles(context));
            if (low > high) break;
            // The first and the last chunk position whose tiles fall in this bucket.
            const first = ((low - 1) * attention_tile + 1) -| rows;
            const last = @min(high * attention_tile, context) - rows;
            // The graph recorded at the first position is the one the last
            // position replays, with the panel tiles chosen when recording.
            const recorded = graphTiles(keyTiles(first + rows), context);
            try std.testing.expectEqual(recorded, graphTiles(keyTiles(last + rows), context));
            try std.testing.expect(panelTiles(recorded, true, first + rows) >= keyTiles(last + rows));
            // A prompt panel's own tiles at the bucket's start fall short of
            // its end, so a replayed graph must not take them.
            try std.testing.expectEqual(low, panelTiles(recorded, false, first + rows));
            if (bucket >= 2) try std.testing.expect(low < keyTiles(last + rows));
        }
    }
}
