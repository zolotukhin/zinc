//! Checks a DFlash2 drafter GGUF (`general.architecture = qwen35-dflash-draft`)
//! against the target it will draft for, before any weight is uploaded: its
//! sizes, the captured target layers, and every tensor's name, type, shape
//! and place in the file. See docs/DFLASH2_QWEN38_PORT.md.
//!
//! The metadata keys and tensor names are those of Lucebox's converter,
//! server/scripts/convert_dflash_to_gguf.py in github.com/Luce-Org/lucebox
//! (Apache-2.0), for z-lab's DFlash2 model (github.com/z-lab/dflash, MIT).
//! @section Model Format & Loading
const std = @import("std");
const gguf = @import("gguf.zig");

pub const arch = "qwen35-dflash-draft";
/// Most target layers a drafter may read.
pub const max_taps = 16;

/// What the drafter must agree with.
pub const Target = struct {
    n_embd: u32,
    vocab: u32,
    n_layers: u32,
};

/// The drafter's sizes, as checked.
pub const Spec = struct {
    hidden: u32,
    layers: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    ff: u32,
    vocab: u32,
    block: u32,
    mask_id: u32,
    conv_k: u32,
    conv_group: u32,
    rank: u32,
    top_k: u32,
    rope_theta: f32,
    eps: f32,
    n_taps: u32,
    /// Target layers read, in the order their rows are concatenated for `fc`.
    taps: [max_taps]u32,

    pub fn tapList(self: *const Spec) []const u32 {
        return self.taps[0..self.n_taps];
    }
};

pub const Error = error{ NotDflash2Draft, UnsupportedDraft, DraftTargetMismatch, MissingDraftTensor, InvalidDraftTensor, TruncatedDraft };

/// Why a drafter was refused, for the caller to report.
pub const Diagnostic = struct {
    buf: [256]u8 = undefined,
    len: usize = 0,

    pub fn message(self: *const Diagnostic) []const u8 {
        return self.buf[0..self.len];
    }
};

fn refuse(diag: ?*Diagnostic, err: Error, comptime fmt: []const u8, args: anytype) Error {
    if (diag) |d| {
        const s = std.fmt.bufPrint(&d.buf, fmt, args) catch blk: {
            @memcpy(d.buf[d.buf.len - 3 ..], "...");
            break :blk d.buf[0..];
        };
        d.len = s.len;
    }
    return err;
}

fn key(comptime suffix: []const u8) []const u8 {
    return arch ++ "." ++ suffix;
}

fn need(g: *const gguf.GGUFFile, comptime suffix: []const u8, diag: ?*Diagnostic) Error!u32 {
    const v = g.getU32(key(suffix)) orelse {
        return refuse(diag, error.UnsupportedDraft, "the drafter has no {s}", .{key(suffix)});
    };
    if (v == 0) {
        return refuse(diag, error.UnsupportedDraft, "the drafter's {s} is 0", .{key(suffix)});
    }
    return v;
}

fn needF32(g: *const gguf.GGUFFile, comptime suffix: []const u8, diag: ?*Diagnostic) Error!f32 {
    const v = g.getF32(key(suffix)) orelse {
        return refuse(diag, error.UnsupportedDraft, "the drafter has no {s}", .{key(suffix)});
    };
    if (!std.math.isFinite(v) or v <= 0) {
        return refuse(diag, error.UnsupportedDraft, "the drafter's {s} is {d}", .{ key(suffix), v });
    }
    return v;
}

/// Check the parsed drafter `g` (from a file of `file_len` bytes) against
/// `target`. The first problem found goes to `diag`.
pub fn validate(g: *const gguf.GGUFFile, file_len: u64, target: Target, diag: ?*Diagnostic) Error!Spec {
    const name = g.getString("general.architecture") orelse "";
    if (!std.mem.eql(u8, name, arch)) {
        return refuse(diag, error.NotDflash2Draft, "the drafter's architecture is \"{s}\", not {s}", .{ name, arch });
    }
    var s: Spec = .{
        .hidden = try need(g, "embedding_length", diag),
        .layers = try need(g, "block_count", diag),
        .heads = try need(g, "attention.head_count", diag),
        .kv_heads = try need(g, "attention.head_count_kv", diag),
        .head_dim = try need(g, "attention.key_length", diag),
        .ff = try need(g, "feed_forward_length", diag),
        .vocab = try need(g, "vocab_size", diag),
        .block = try need(g, "dflash.block_size", diag),
        .mask_id = g.getU32(key("dflash.mask_token_id")) orelse {
            return refuse(diag, error.UnsupportedDraft, "the drafter has no {s}", .{key("dflash.mask_token_id")});
        },
        .conv_k = try need(g, "dflash.dflash2.conv_kernel_size", diag),
        .conv_group = try need(g, "dflash.dflash2.conv_group_size", diag),
        .rank = try need(g, "dflash.dflash2.selector_rank", diag),
        .top_k = try need(g, "dflash.dflash2.selector_top_k", diag),
        .rope_theta = try needF32(g, "rope.freq_base", diag),
        .eps = try needF32(g, "attention.layer_norm_rms_epsilon", diag),
        .n_taps = try need(g, "dflash.n_target_layers", diag),
        .taps = @splat(0),
    };

    // The port runs every layer as full, non-causal attention with plain RoPE.
    if (g.metadata.get(key("attention.sliding_window")) != null or g.metadata.get(key("rope.scaling.type")) != null) {
        return refuse(diag, error.UnsupportedDraft, "the drafter uses sliding-window attention or scaled RoPE, which this drafter path does not run", .{});
    }
    if ((try need(g, "attention.value_length", diag)) != s.head_dim or s.head_dim % 2 != 0 or s.heads % s.kv_heads != 0) {
        return refuse(diag, error.UnsupportedDraft, "the drafter's heads ({d} query, {d} K/V, {d} wide) are not a shape this path runs", .{ s.heads, s.kv_heads, s.head_dim });
    }
    if (s.hidden % s.conv_group != 0 or s.block < 2 or s.top_k > s.vocab or s.mask_id >= s.vocab) {
        return refuse(diag, error.UnsupportedDraft, "the drafter's block ({d} rows, mask {d}), conv groups ({d}) or selector (top {d}) do not fit its sizes", .{ s.block, s.mask_id, s.conv_group, s.top_k });
    }
    if (s.hidden != target.n_embd or s.vocab != target.vocab) {
        return refuse(diag, error.DraftTargetMismatch, "the drafter is {d} wide over {d} tokens; the model is {d} wide over {d}", .{ s.hidden, s.vocab, target.n_embd, target.vocab });
    }

    const taps_val = g.metadata.get(key("dflash.target_layer_ids")) orelse {
        return refuse(diag, error.UnsupportedDraft, "the drafter has no {s}", .{key("dflash.target_layer_ids")});
    };
    const taps = switch (taps_val) {
        .array => |a| a,
        else => return refuse(diag, error.UnsupportedDraft, "the drafter's target layer list is not an array", .{}),
    };
    if (taps.len != s.n_taps or s.n_taps > max_taps) {
        return refuse(diag, error.UnsupportedDraft, "the drafter lists {d} target layers but reads {d}", .{ taps.len, s.n_taps });
    }
    for (taps, 0..) |v, i| {
        const layer = v.asU32() orelse return refuse(diag, error.UnsupportedDraft, "the drafter's target layer list holds a non-integer", .{});
        if (layer >= target.n_layers or std.mem.indexOfScalar(u32, s.taps[0..i], layer) != null) {
            return refuse(diag, error.DraftTargetMismatch, "the drafter reads target layer {d}; the model has {d} layers, and each may be read once", .{ layer, target.n_layers });
        }
        s.taps[i] = layer;
    }

    try checkTensors(g, file_len, &s, diag);
    return s;
}

const q8_0 = gguf.GGMLType.q8_0;
const f32_t = gguf.GGMLType.f32;

fn checkTensors(g: *const gguf.GGUFFile, file_len: u64, s: *const Spec, diag: ?*Diagnostic) Error!void {
    const H: u64 = s.hidden;
    const groups = s.hidden / s.conv_group;
    const q_dim: u64 = @as(u64, s.heads) * s.head_dim;
    const kv_dim: u64 = @as(u64, s.kv_heads) * s.head_dim;
    const dyn: u64 = 2 * @as(u64, s.conv_k) * groups;
    var expected: u64 = 0;

    try expect(g, file_len, "dflash.fc.weight", q8_0, &.{ s.n_taps * H, H }, &expected, diag);
    try expect(g, file_len, "dflash.hidden_norm.weight", f32_t, &.{H}, &expected, diag);
    try expect(g, file_len, "dflash.selector.hproj.weight", q8_0, &.{ H, s.rank }, &expected, diag);
    try expect(g, file_len, "dflash.selector.pred_cb", q8_0, &.{ s.rank, s.vocab }, &expected, diag);
    try expect(g, file_len, "dflash.selector.succ_cb", q8_0, &.{ s.rank, s.vocab }, &expected, diag);
    try expect(g, file_len, "output_norm.weight", f32_t, &.{H}, &expected, diag);
    const per_layer = [_]struct { []const u8, gguf.GGMLType, [3]u64, u32 }{
        .{ "attn_norm.weight", f32_t, .{ H, 0, 0 }, 1 },
        .{ "ffn_norm.weight", f32_t, .{ H, 0, 0 }, 1 },
        .{ "attn_q.weight", q8_0, .{ H, q_dim, 0 }, 2 },
        .{ "attn_k.weight", q8_0, .{ H, kv_dim, 0 }, 2 },
        .{ "attn_v.weight", q8_0, .{ H, kv_dim, 0 }, 2 },
        .{ "attn_output.weight", q8_0, .{ q_dim, H, 0 }, 2 },
        .{ "attn_q_norm.weight", f32_t, .{ s.head_dim, 0, 0 }, 1 },
        .{ "attn_k_norm.weight", f32_t, .{ s.head_dim, 0, 0 }, 1 },
        .{ "ffn_gate.weight", q8_0, .{ H, s.ff, 0 }, 2 },
        .{ "ffn_up.weight", q8_0, .{ H, s.ff, 0 }, 2 },
        .{ "ffn_down.weight", q8_0, .{ s.ff, H, 0 }, 2 },
        .{ "attn_conv.base", f32_t, .{ H, s.conv_k, 2 }, 3 },
        .{ "ffn_conv.base", f32_t, .{ H, s.conv_k, 2 }, 3 },
        .{ "attn_conv.proj.weight", q8_0, .{ H, dyn, 0 }, 2 },
        .{ "ffn_conv.proj.weight", q8_0, .{ H, dyn, 0 }, 2 },
    };
    for (0..s.layers) |l| {
        for (per_layer) |t| {
            var buf: [96]u8 = undefined;
            const name = std.fmt.bufPrint(&buf, "blk.{d}.{s}", .{ l, t[0] }) catch return refuse(diag, error.InvalidDraftTensor, "drafter tensor name too long", .{});
            try expect(g, file_len, name, t[1], t[2][0..t[3]], &expected, diag);
        }
    }
    if (g.tensors.items.len != expected) {
        return refuse(diag, error.InvalidDraftTensor, "the drafter holds {d} tensors; a {d}-layer DFlash2 drafter has {d}", .{ g.tensors.items.len, s.layers, expected });
    }
}

fn expect(g: *const gguf.GGUFFile, file_len: u64, name: []const u8, type_: gguf.GGMLType, dims: []const u64, count: *u64, diag: ?*Diagnostic) Error!void {
    count.* += 1;
    const t = g.findTensor(name) orelse {
        return refuse(diag, error.MissingDraftTensor, "the drafter has no tensor {s}", .{name});
    };
    if (t.type_ != type_ or t.n_dims != dims.len or !std.mem.eql(u64, t.dims[0..dims.len], dims) or
        (type_ == q8_0 and dims[0] % 32 != 0))
    {
        return refuse(diag, error.InvalidDraftTensor, "drafter tensor {s} is {s} {any}; expected {s} {any}", .{ name, @tagName(t.type_), t.dims[0..t.n_dims], @tagName(type_), dims });
    }
    var elems: u64 = 1;
    for (dims) |d| elems = std.math.mul(u64, elems, d) catch return refuse(diag, error.InvalidDraftTensor, "drafter tensor {s} is too large", .{name});
    const bytes = elems / type_.blockSize() * type_.bytesPerBlock();
    const end = std.math.add(u64, g.tensor_data_offset, t.offset) catch return refuse(diag, error.TruncatedDraft, "drafter tensor {s} starts past the end of the file", .{name});
    if (end > file_len or bytes > file_len - end) {
        return refuse(diag, error.TruncatedDraft, "drafter tensor {s} runs past the end of the file", .{name});
    }
}

// ---- tests ------------------------------------------------------------------

const testing = std.testing;

/// A drafter header with every tensor in place, for edit-and-check tests.
const TestFile = struct {
    hidden: u32 = 64,
    layers: u32 = 2,
    heads: u32 = 4,
    kv_heads: u32 = 2,
    head_dim: u32 = 16,
    value_dim: ?u32 = null,
    ff: u32 = 96,
    vocab: u32 = 100,
    block: u32 = 8,
    mask_id: u32 = 99,
    conv_k: u32 = 2,
    conv_group: u32 = 16,
    rank: u32 = 32,
    top_k: u32 = 16,
    taps: []const u32 = &.{ 1, 3, 6 },
    n_taps: ?u32 = null,
    arch_name: []const u8 = arch,
    sliding_window: bool = false,
    /// Replace this tensor's type with Q4_0.
    retype: ?[]const u8 = null,
    /// Leave this tensor out.
    drop: ?[]const u8 = null,
    /// Add an unexpected tensor.
    extra: bool = false,
    /// Bytes cut from the end of the file.
    cut: u64 = 0,

    fn put(out: *std.ArrayList(u8), comptime T: type, v: T) !void {
        var b: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &b, v, .little);
        try out.appendSlice(testing.allocator, &b);
    }

    fn str(out: *std.ArrayList(u8), s: []const u8) !void {
        try put(out, u64, s.len);
        try out.appendSlice(testing.allocator, s);
    }

    fn kvU32(out: *std.ArrayList(u8), n: *u64, k: []const u8, v: u32) !void {
        try str(out, k);
        try put(out, u32, 4);
        try put(out, u32, v);
        n.* += 1;
    }

    /// Build the header; `len` receives the file length it describes.
    fn build(self: TestFile, len: *u64) ![]u8 {
        const a = testing.allocator;
        var kv: std.ArrayList(u8) = .empty;
        defer kv.deinit(a);
        var n_kv: u64 = 0;
        var kb: [96]u8 = undefined;
        try str(&kv, "general.architecture");
        try put(&kv, u32, 8);
        try str(&kv, self.arch_name);
        n_kv += 1;
        const P = arch ++ ".";
        const u32s = [_]struct { []const u8, u32 }{
            .{ "embedding_length", self.hidden },                                                .{ "block_count", self.layers },
            .{ "feed_forward_length", self.ff },                                                 .{ "attention.head_count", self.heads },
            .{ "attention.head_count_kv", self.kv_heads },                                       .{ "attention.key_length", self.head_dim },
            .{ "attention.value_length", self.value_dim orelse self.head_dim },                  .{ "vocab_size", self.vocab },
            .{ "dflash.n_target_layers", self.n_taps orelse @as(u32, @intCast(self.taps.len)) }, .{ "dflash.block_size", self.block },
            .{ "dflash.mask_token_id", self.mask_id },                                           .{ "dflash.dflash2.conv_kernel_size", self.conv_k },
            .{ "dflash.dflash2.conv_group_size", self.conv_group },                              .{ "dflash.dflash2.selector_rank", self.rank },
            .{ "dflash.dflash2.selector_top_k", self.top_k },
        };
        for (u32s) |e| try kvU32(&kv, &n_kv, try std.fmt.bufPrint(&kb, P ++ "{s}", .{e[0]}), e[1]);
        if (self.sliding_window) try kvU32(&kv, &n_kv, P ++ "attention.sliding_window", 2048);
        for ([_]struct { []const u8, f32 }{ .{ "rope.freq_base", 1e7 }, .{ "attention.layer_norm_rms_epsilon", 1e-6 } }) |e| {
            try str(&kv, try std.fmt.bufPrint(&kb, P ++ "{s}", .{e[0]}));
            try put(&kv, u32, 6);
            try put(&kv, u32, @bitCast(e[1]));
            n_kv += 1;
        }
        try str(&kv, P ++ "dflash.target_layer_ids");
        try put(&kv, u32, 9);
        try put(&kv, u32, 5);
        try put(&kv, u64, self.taps.len);
        for (self.taps) |t| try put(&kv, i32, @intCast(t));
        n_kv += 1;

        // The tensor table, in the published file's order.
        const T = struct { name: []const u8, type_: gguf.GGMLType, dims: [3]u64, n: u32 };
        var tensors: std.ArrayList(T) = .empty;
        defer tensors.deinit(a);
        var names: std.ArrayList([]u8) = .empty;
        defer {
            for (names.items) |nm| a.free(nm);
            names.deinit(a);
        }
        const H: u64 = self.hidden;
        const dyn: u64 = 2 * @as(u64, self.conv_k) * (self.hidden / self.conv_group);
        const q: u64 = @as(u64, self.heads) * self.head_dim;
        const kvd: u64 = @as(u64, self.kv_heads) * self.head_dim;
        const top = [_]T{
            .{ .name = "dflash.fc.weight", .type_ = q8_0, .dims = .{ self.taps.len * H, H, 0 }, .n = 2 },
            .{ .name = "dflash.hidden_norm.weight", .type_ = f32_t, .dims = .{ H, 0, 0 }, .n = 1 },
            .{ .name = "dflash.selector.hproj.weight", .type_ = q8_0, .dims = .{ H, self.rank, 0 }, .n = 2 },
            .{ .name = "dflash.selector.pred_cb", .type_ = q8_0, .dims = .{ self.rank, self.vocab, 0 }, .n = 2 },
            .{ .name = "dflash.selector.succ_cb", .type_ = q8_0, .dims = .{ self.rank, self.vocab, 0 }, .n = 2 },
            .{ .name = "output_norm.weight", .type_ = f32_t, .dims = .{ H, 0, 0 }, .n = 1 },
        };
        try tensors.appendSlice(a, &top);
        const layer = [_]T{
            .{ .name = "attn_conv.base", .type_ = f32_t, .dims = .{ H, self.conv_k, 2 }, .n = 3 },
            .{ .name = "attn_conv.proj.weight", .type_ = q8_0, .dims = .{ H, dyn, 0 }, .n = 2 },
            .{ .name = "attn_k.weight", .type_ = q8_0, .dims = .{ H, kvd, 0 }, .n = 2 },
            .{ .name = "attn_k_norm.weight", .type_ = f32_t, .dims = .{ self.head_dim, 0, 0 }, .n = 1 },
            .{ .name = "attn_norm.weight", .type_ = f32_t, .dims = .{ H, 0, 0 }, .n = 1 },
            .{ .name = "attn_output.weight", .type_ = q8_0, .dims = .{ q, H, 0 }, .n = 2 },
            .{ .name = "attn_q.weight", .type_ = q8_0, .dims = .{ H, q, 0 }, .n = 2 },
            .{ .name = "attn_q_norm.weight", .type_ = f32_t, .dims = .{ self.head_dim, 0, 0 }, .n = 1 },
            .{ .name = "attn_v.weight", .type_ = q8_0, .dims = .{ H, kvd, 0 }, .n = 2 },
            .{ .name = "ffn_conv.base", .type_ = f32_t, .dims = .{ H, self.conv_k, 2 }, .n = 3 },
            .{ .name = "ffn_conv.proj.weight", .type_ = q8_0, .dims = .{ H, dyn, 0 }, .n = 2 },
            .{ .name = "ffn_down.weight", .type_ = q8_0, .dims = .{ self.ff, H, 0 }, .n = 2 },
            .{ .name = "ffn_gate.weight", .type_ = q8_0, .dims = .{ H, self.ff, 0 }, .n = 2 },
            .{ .name = "ffn_norm.weight", .type_ = f32_t, .dims = .{ H, 0, 0 }, .n = 1 },
            .{ .name = "ffn_up.weight", .type_ = q8_0, .dims = .{ H, self.ff, 0 }, .n = 2 },
        };
        for (0..self.layers) |l| {
            for (layer) |t| {
                const nm = try std.fmt.allocPrint(a, "blk.{d}.{s}", .{ l, t.name });
                try names.append(a, nm);
                var copy = t;
                copy.name = nm;
                try tensors.append(a, copy);
            }
        }
        if (self.extra) try tensors.append(a, .{ .name = "dflash.unknown.weight", .type_ = f32_t, .dims = .{ H, 0, 0 }, .n = 1 });

        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        var count: u64 = 0;
        for (tensors.items) |t| {
            if (self.drop == null or !std.mem.eql(u8, t.name, self.drop.?)) count += 1;
        }
        try out.appendSlice(a, "GGUF");
        try put(&out, u32, 3);
        try put(&out, u64, count);
        try put(&out, u64, n_kv);
        try out.appendSlice(a, kv.items);
        var offset: u64 = 0;
        for (tensors.items) |t| {
            if (self.drop != null and std.mem.eql(u8, t.name, self.drop.?)) continue;
            const type_ = if (self.retype != null and std.mem.eql(u8, t.name, self.retype.?)) gguf.GGMLType.q4_0 else t.type_;
            try str(&out, t.name);
            try put(&out, u32, t.n);
            for (t.dims[0..t.n]) |d| try put(&out, u64, d);
            try put(&out, u32, @backingInt(type_));
            try put(&out, u64, offset);
            var elems: u64 = 1;
            for (t.dims[0..t.n]) |d| elems *= d;
            offset += std.mem.alignForward(u64, elems / type_.blockSize() * type_.bytesPerBlock(), 32);
        }
        try out.appendNTimes(a, 0, std.mem.alignForward(usize, out.items.len, 32) - out.items.len);
        len.* = out.items.len + offset - self.cut;
        return out.toOwnedSlice(a);
    }

    fn check(self: TestFile, target: Target) Error!Spec {
        var diag: Diagnostic = .{};
        return self.checkDiag(target, &diag);
    }

    fn checkDiag(self: TestFile, target: Target, diag: *Diagnostic) Error!Spec {
        var len: u64 = 0;
        const bytes = self.build(&len) catch unreachable;
        defer testing.allocator.free(bytes);
        var g = gguf.parseWithOptions(bytes, testing.allocator, .{ .log_summary = false }) catch unreachable;
        defer g.deinit();
        return validate(&g, len, target, diag);
    }
};

const small_target: Target = .{ .n_embd = 64, .vocab = 100, .n_layers = 8 };

test "a complete drafter header passes and reports its sizes" {
    const s = try (TestFile{}).check(small_target);
    try testing.expectEqual(@as(u32, 64), s.hidden);
    try testing.expectEqual(@as(u32, 2), s.layers);
    try testing.expectEqual(@as(u32, 8), s.block);
    try testing.expectEqual(@as(u32, 99), s.mask_id);
    try testing.expectEqual(@as(u32, 32), s.rank);
    try testing.expectEqual(@as(f32, 1e7), s.rope_theta);
    try testing.expectEqualSlices(u32, &.{ 1, 3, 6 }, s.tapList());
}

test "the published Qwen 3.8 27B drafter's sizes pass against that model" {
    // Header of Lucebox/Qwen3.8-27B-DFlash2-GGUF, built here with no payload
    // bytes: validation reads only the header and the file length.
    const s = try (TestFile{
        .hidden = 5120,
        .layers = 5,
        .heads = 32,
        .kv_heads = 8,
        .head_dim = 128,
        .ff = 17408,
        .vocab = 248320,
        .mask_id = 248070,
        .rank = 256,
        .taps = &.{ 5, 19, 33, 47, 61 },
    }).check(.{ .n_embd = 5120, .vocab = 248320, .n_layers = 64 });
    try testing.expectEqualSlices(u32, &.{ 5, 19, 33, 47, 61 }, s.tapList());
    try testing.expectEqual(@as(u32, 16), s.top_k);
}

test "drafter headers that do not fit are refused" {
    const cases = [_]struct { Error, TestFile, Target }{
        .{ error.NotDflash2Draft, .{ .arch_name = "dflash" }, small_target },
        .{ error.DraftTargetMismatch, .{}, .{ .n_embd = 128, .vocab = 100, .n_layers = 8 } },
        .{ error.DraftTargetMismatch, .{}, .{ .n_embd = 64, .vocab = 101, .n_layers = 8 } },
        .{ error.DraftTargetMismatch, .{ .taps = &.{ 1, 3, 8 } }, small_target },
        .{ error.DraftTargetMismatch, .{ .taps = &.{ 1, 3, 3 } }, small_target },
        .{ error.UnsupportedDraft, .{ .n_taps = 4 }, small_target },
        .{ error.UnsupportedDraft, .{ .mask_id = 100 }, small_target },
        .{ error.UnsupportedDraft, .{ .conv_group = 24 }, small_target },
        .{ error.UnsupportedDraft, .{ .kv_heads = 3 }, small_target },
        .{ error.UnsupportedDraft, .{ .value_dim = 32 }, small_target },
        .{ error.UnsupportedDraft, .{ .block = 1 }, small_target },
        .{ error.UnsupportedDraft, .{ .sliding_window = true }, small_target },
        .{ error.InvalidDraftTensor, .{ .retype = "blk.1.ffn_up.weight" }, small_target },
        .{ error.InvalidDraftTensor, .{ .retype = "dflash.selector.succ_cb" }, small_target },
        .{ error.MissingDraftTensor, .{ .drop = "blk.0.attn_conv.base" }, small_target },
        .{ error.InvalidDraftTensor, .{ .extra = true }, small_target },
        .{ error.TruncatedDraft, .{ .cut = 1 }, small_target },
    };
    for (cases, 0..) |c, i| {
        errdefer std.debug.print("case {d}\n", .{i});
        var diag: Diagnostic = .{};
        try testing.expectError(c[0], c[1].checkDiag(c[2], &diag));
        try testing.expect(diag.message().len > 0);
    }
    var diag: Diagnostic = .{};
    try testing.expectError(error.MissingDraftTensor, (TestFile{ .drop = "blk.0.attn_conv.base" }).checkDiag(small_target, &diag));
    try testing.expectEqualStrings("the drafter has no tensor blk.0.attn_conv.base", diag.message());
}
