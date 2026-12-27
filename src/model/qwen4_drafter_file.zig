//! The file of Qwen4's block drafter, a DFlash2 GGUF.
//!
//! What its numbers have to be for the kernels that run it, and whether it fits
//! a model. The loader and `zinc --check` ask that before anything loads, so
//! there is no device code here: compute/qwen4_dflash.zig has it.
//! @section Model Format & Loading
const std = @import("std");
const host_io = @import("host_io");
const gguf = @import("gguf.zig");

pub const n_layers = 5;
pub const width = 2048;
pub const d_ff = 6144;
pub const d_head = 128;
pub const d_kv = 2 * d_head;
pub const rank = 256;
/// Positions of a draft: the last token's, and those it proposes tokens for.
pub const block_rows = 8;
/// Candidates for each token.
pub const candidates = 16;
/// The recurrent layers of the target whose inputs the drafter reads.
pub const tap_layers = [n_layers]u32{ 20, 24, 28, 32, 36 };
/// The token that stands for one to propose.
pub const mask_token = 248077;
pub const rope_base = 1e7;
/// A token's row in one of the two tables that say which token follows which.
pub const row_bytes = rank / 32 * 34;

/// The file and vocabulary that `fits` said yes to last. One start of a model
/// asks three times, and the header holds a whole vocabulary: reading it takes
/// over 20 ms.
var known: struct { mutex: host_io.Mutex = .{}, key: ?u64 = null } = .{};

/// Whether the file at `path` holds a drafter for a model `embd` wide with
/// `vocab` tokens. A look at its header, which loads nothing.
pub fn fits(allocator: std.mem.Allocator, path: []const u8, embd: u32, vocab: u32) bool {
    if (embd != width) return false;
    const file = std.Io.Dir.cwd().openFile(host_io.io, path, .{}) catch return false;
    defer file.close(host_io.io);
    const stat = file.stat(host_io.io) catch return false;
    var hash = std.hash.Wyhash.init(vocab);
    hash.update(path);
    hash.update(std.mem.asBytes(&stat.inode));
    hash.update(std.mem.asBytes(&stat.size));
    hash.update(std.mem.asBytes(&stat.mtime.nanoseconds));
    const key = hash.final();
    known.mutex.lock();
    defer known.mutex.unlock();
    if (known.key == key) return true;
    if (!headerFits(allocator, file, stat.size, vocab)) return false;
    known.key = key;
    return true;
}

fn headerFits(allocator: std.mem.Allocator, file: std.Io.File, size: u64, vocab: u32) bool {
    const mapped = std.posix.mmap(null, size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, file.handle, 0) catch return false;
    defer std.posix.munmap(mapped);
    var g = gguf.parse(mapped, allocator) catch return false;
    defer g.deinit();
    check(&g) catch return false;
    for ([_][]const u8{ "selector_predecessor.weight", "selector_successor.weight" }) |name|
        _ = tensorBytes(&g, mapped, name, .q8_0, &.{ rank, vocab }) catch return false;
    for (g.tensors.items) |t| if (g.tensor_data_offset + t.offset + t.sizeBytes() > mapped.len) return false;
    return true;
}

/// Whether the GGUF is the drafter that the kernels are written for.
pub fn check(g: *const gguf.GGUFFile) !void {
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

/// For tests: a drafter's file for `vocab` tokens with its numbers and its two
/// tables, which is what `fits` looks at.
pub fn testFile(allocator: std.mem.Allocator, vocab: u32) ![]u8 {
    var file: std.Io.Writer.Allocating = .init(allocator);
    defer file.deinit();
    const w = &file.writer;
    const put = struct {
        fn key(out: *std.Io.Writer, name: []const u8, kind: u32) !void {
            try string(out, name);
            try out.writeInt(u32, kind, .little);
        }
        fn string(out: *std.Io.Writer, text: []const u8) !void {
            try out.writeInt(u64, text.len, .little);
            try out.writeAll(text);
        }
    };
    const numbers = [_]struct { []const u8, u32 }{
        .{ "dflash.block_count", n_layers },        .{ "dflash.block_size", block_rows },         .{ "dflash.embedding_length", width },
        .{ "dflash.feed_forward_length", d_ff },    .{ "dflash.attention.head_count", 16 },       .{ "dflash.attention.head_count_kv", 2 },
        .{ "dflash.attention.key_length", d_head }, .{ "dflash.attention.value_length", d_head }, .{ "dflash.rope.dimension_count", d_head },
        .{ "dflash.conv_kernel_size", 2 },          .{ "dflash.conv_group_size", 16 },            .{ "dflash.selector_rank", rank },
        .{ "dflash.selector_top_k", candidates },   .{ "dflash.attention.sliding_window", 2048 }, .{ "tokenizer.ggml.mask_token_id", mask_token },
    };
    const tables = [_][]const u8{ "selector_predecessor.weight", "selector_successor.weight" };
    try w.writeAll("GGUF");
    try w.writeInt(u32, 3, .little);
    try w.writeInt(u64, tables.len, .little);
    try w.writeInt(u64, numbers.len + 5, .little);
    try put.key(w, "general.architecture", 8); // string
    try put.string(w, "dflash");
    for (numbers) |n| {
        try put.key(w, n[0], 4); // u32
        try w.writeInt(u32, n[1], .little);
    }
    for ([_]struct { []const u8, f32 }{ .{ "dflash.rope.freq_base", rope_base }, .{ "dflash.logit_scale", 1 } }) |n| {
        try put.key(w, n[0], 6); // f32
        try w.writeInt(u32, @bitCast(n[1]), .little);
    }
    try put.key(w, "dflash.attention.causal", 7); // bool
    try w.writeByte(1);
    try put.key(w, "dflash.target_layers", 9); // array of u32
    try w.writeInt(u32, 4, .little);
    try w.writeInt(u64, tap_layers.len, .little);
    for (tap_layers) |id| try w.writeInt(u32, id, .little);
    const table_bytes = @as(u64, vocab) * row_bytes;
    for (tables, 0..) |name, i| {
        try put.string(w, name);
        try w.writeInt(u32, 2, .little);
        try w.writeInt(u64, rank, .little);
        try w.writeInt(u64, vocab, .little);
        try w.writeInt(u32, @backingInt(gguf.GGMLType.q8_0), .little);
        try w.writeInt(u64, i * std.mem.alignForward(u64, table_bytes, 32), .little);
    }
    const header = file.written().len;
    try w.splatByteAll(0, @intCast(std.mem.alignForward(u64, header, 32) - header + std.mem.alignForward(u64, table_bytes, 32) + table_bytes));
    return file.toOwnedSlice();
}

test "a drafter's file fits the model that it was made for" {
    const allocator = std.testing.allocator;
    const bytes = try testFile(allocator, 40);
    defer allocator.free(bytes);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(host_io.io, .{ .sub_path = "whole.gguf", .data = bytes });
    try tmp.dir.writeFile(host_io.io, .{ .sub_path = "part.gguf", .data = bytes[0 .. bytes.len - 1] });
    const dir = try tmp.dir.realPathFileAlloc(host_io.io, ".", allocator);
    defer allocator.free(dir);
    for ([_]struct { name: []const u8, embd: u32 = width, vocab: u32 = 40, fits: bool = false }{
        .{ .name = "whole.gguf", .fits = true },
        .{ .name = "whole.gguf", .embd = 2304 },
        .{ .name = "whole.gguf", .vocab = 41 },
        .{ .name = "part.gguf" },
        .{ .name = "none.gguf" },
    }) |case| {
        const path = try std.fs.path.join(allocator, &.{ dir, case.name });
        defer allocator.free(path);
        // The second answer is the remembered one.
        for (0..2) |_| try std.testing.expectEqual(case.fits, fits(allocator, path, case.embd, case.vocab));
    }
    // Another file under the same name is looked at again.
    const path = try std.fs.path.join(allocator, &.{ dir, "whole.gguf" });
    defer allocator.free(path);
    try std.testing.expect(fits(allocator, path, width, 40));
    try tmp.dir.writeFile(host_io.io, .{ .sub_path = "whole.gguf", .data = bytes[0 .. bytes.len - 1] });
    try std.testing.expect(!fits(allocator, path, width, 40));
}
