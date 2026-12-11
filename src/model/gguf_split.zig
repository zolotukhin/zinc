//! Merge a split GGUF (`<name>-0000i-of-0000N.gguf`) into one file while it
//! downloads, byte for byte as `llama-gguf-split --merge` writes it.
//! @section Managed Models
//!
//! The merged header depends on every part's tensor list, so `zinc model pull`
//! reads the parts' headers first (HTTP range requests), writes the merged
//! header, then streams each part's tensor data straight into the merged file.
//! No second copy of the model is staged on disk.
//!
//! The reference implementation's merge keeps the first part's metadata in order, except that it
//! rewrites `split.count` to 0 (so the output is not treated as a split) and
//! that rewrite moves the key to the end. Tensors follow in part order; their
//! offsets restart from 0 and each tensor's data is padded with zeros to the
//! 32-byte alignment.
const std = @import("std");

/// GGUF data alignment. Splits written by the reference implementation do not set `general.alignment`.
pub const alignment: u64 = 32;
const max_dims = 4;
const max_array_depth = 4;

/// One tensor descriptor of a split part.
pub const Tensor = struct {
    /// Borrows the part header's bytes.
    name: []const u8,
    n_dims: u32,
    dims: [max_dims]u64,
    type_id: u32,
    /// Offset from the part's data section.
    offset: u64,
    /// Payload bytes, without alignment padding.
    size: u64,
};

/// A metadata entry's raw serialized bytes: key, type tag and value.
const KvRange = struct {
    key: []const u8,
    start: usize,
    end: usize,
};

/// Parsed header of one split part.
pub const Header = struct {
    allocator: std.mem.Allocator,
    /// Owned copy of the header bytes; keys and tensor names borrow it.
    bytes: []u8,
    kvs: []KvRange,
    tensors: []Tensor,
    /// File offset of the part's tensor data section.
    data_offset: u64,
    split_no: ?u64 = null,
    split_count: ?u64 = null,
    split_tensors_count: ?u64 = null,

    /// Parse a part header from the first bytes of the file.
    /// @param allocator Owns the copied header bytes and descriptor arrays.
    /// @param prefix The first bytes of the part; may extend past the header.
    /// @returns `error.Truncated` when `prefix` ends inside the header; fetch more bytes and retry.
    pub fn parse(allocator: std.mem.Allocator, prefix: []const u8) !Header {
        var r = Reader{ .data = prefix };
        if (!std.mem.eql(u8, try r.take(4), "GGUF")) return error.InvalidMagic;
        const version = try r.int(u32);
        if (version != 2 and version != 3) return error.UnsupportedGgufVersion;
        const n_tensors = try r.int(u64);
        const n_kv = try r.int(u64);
        // A header needs at least 8 bytes per key and 24 per tensor; reject
        // counts that could not fit in any real file before allocating.
        if (n_kv > prefix.len / 8 + 1 or n_tensors > prefix.len / 24 + 1) {
            if (prefix.len < 64 * 1024 * 1024) return error.Truncated;
            return error.InvalidSplitHeader;
        }

        const kvs = try allocator.alloc(KvRange, @intCast(n_kv));
        errdefer allocator.free(kvs);
        const tensors = try allocator.alloc(Tensor, @intCast(n_tensors));
        errdefer allocator.free(tensors);

        var split_no: ?u64 = null;
        var split_count: ?u64 = null;
        var split_tensors_count: ?u64 = null;
        for (kvs) |*kv| {
            const start = r.pos;
            const key = try r.string();
            const type_tag = try r.int(u32);
            const value_start = r.pos;
            try skipValue(&r, type_tag, 0);
            kv.* = .{ .key = key, .start = start, .end = r.pos };
            if (std.mem.eql(u8, key, "general.alignment")) {
                if (scalarValue(prefix[value_start..r.pos], type_tag) != alignment) return error.UnsupportedAlignment;
            } else if (std.mem.eql(u8, key, "split.no")) {
                split_no = scalarValue(prefix[value_start..r.pos], type_tag);
            } else if (std.mem.eql(u8, key, "split.count")) {
                split_count = scalarValue(prefix[value_start..r.pos], type_tag);
            } else if (std.mem.eql(u8, key, "split.tensors.count")) {
                split_tensors_count = scalarValue(prefix[value_start..r.pos], type_tag);
            }
        }

        var previous_end: u64 = 0;
        for (tensors) |*t| {
            const name = try r.string();
            const n_dims = try r.int(u32);
            if (n_dims == 0 or n_dims > max_dims) return error.InvalidSplitHeader;
            var dims: [max_dims]u64 = .{ 1, 1, 1, 1 };
            var elements: u64 = 1;
            for (dims[0..n_dims]) |*d| {
                d.* = try r.int(u64);
                elements = std.math.mul(u64, elements, d.*) catch return error.InvalidSplitHeader;
            }
            const type_id = try r.int(u32);
            const offset = try r.int(u64);
            const traits = typeTraits(type_id) orelse return error.UnsupportedTensorType;
            if (elements % traits.block != 0) return error.InvalidSplitHeader;
            const size = elements / traits.block * traits.bytes;
            // Streaming requires the descriptors in data order, as every GGUF
            // writer emits them.
            if (offset < previous_end or offset % alignment != 0) return error.UnsupportedSplitLayout;
            previous_end = offset + size;
            t.* = .{ .name = name, .n_dims = n_dims, .dims = dims, .type_id = type_id, .offset = offset, .size = size };
        }
        const data_offset = std.mem.alignForward(u64, r.pos, alignment);

        // Rebase the borrowed slices onto an owned copy of the header.
        const bytes = try allocator.dupe(u8, prefix[0..r.pos]);
        for (kvs) |*kv| kv.key = rebase(bytes, prefix, kv.key);
        for (tensors) |*t| t.name = rebase(bytes, prefix, t.name);
        return .{
            .allocator = allocator,
            .bytes = bytes,
            .kvs = kvs,
            .tensors = tensors,
            .data_offset = data_offset,
            .split_no = split_no,
            .split_count = split_count,
            .split_tensors_count = split_tensors_count,
        };
    }

    pub fn deinit(self: *Header) void {
        self.allocator.free(self.bytes);
        self.allocator.free(self.kvs);
        self.allocator.free(self.tensors);
        self.* = undefined;
    }

    /// End of the part's last tensor payload; bytes past it are never read.
    pub fn dataEnd(self: *const Header) u64 {
        if (self.tensors.len == 0) return self.data_offset;
        const last = self.tensors[self.tensors.len - 1];
        return self.data_offset + last.offset + last.size;
    }
};

fn rebase(owned: []const u8, original: []const u8, slice: []const u8) []const u8 {
    const start = @intFromPtr(slice.ptr) - @intFromPtr(original.ptr);
    return owned[start..][0..slice.len];
}

const Reader = struct {
    data: []const u8,
    pos: usize = 0,

    fn take(self: *Reader, n: u64) ![]const u8 {
        if (n > self.data.len - self.pos) return error.Truncated;
        const out = self.data[self.pos..][0..@intCast(n)];
        self.pos += @intCast(n);
        return out;
    }

    fn int(self: *Reader, comptime T: type) !T {
        return std.mem.readInt(T, (try self.take(@sizeOf(T)))[0..@sizeOf(T)], .little);
    }

    fn string(self: *Reader) ![]const u8 {
        return self.take(try self.int(u64));
    }
};

/// Byte width of a scalar GGUF metadata type, or null for strings and arrays.
fn scalarWidth(type_tag: u32) ?u64 {
    return switch (type_tag) {
        0, 1, 7 => 1, // u8, i8, bool
        2, 3 => 2, // u16, i16
        4, 5, 6 => 4, // u32, i32, f32
        10, 11, 12 => 8, // u64, i64, f64
        else => null,
    };
}

fn skipValue(r: *Reader, type_tag: u32, depth: u32) !void {
    if (scalarWidth(type_tag)) |width| {
        _ = try r.take(width);
        return;
    }
    switch (type_tag) {
        8 => _ = try r.string(),
        9 => {
            if (depth >= max_array_depth) return error.InvalidSplitHeader;
            const element_type = try r.int(u32);
            const count = try r.int(u64);
            if (scalarWidth(element_type)) |width| {
                _ = try r.take(std.math.mul(u64, width, count) catch return error.Truncated);
            } else {
                for (0..count) |_| try skipValue(r, element_type, depth + 1);
            }
        },
        else => return error.InvalidSplitHeader,
    }
}

/// An unsigned scalar's value, or null for other types.
fn scalarValue(bytes: []const u8, type_tag: u32) ?u64 {
    return switch (type_tag) {
        0 => bytes[0],
        2 => std.mem.readInt(u16, bytes[0..2], .little),
        4 => std.mem.readInt(u32, bytes[0..4], .little),
        5 => if (std.mem.readInt(i32, bytes[0..4], .little) >= 0) @intCast(std.mem.readInt(i32, bytes[0..4], .little)) else null,
        10 => std.mem.readInt(u64, bytes[0..8], .little),
        else => null,
    };
}

const TypeTraits = struct { block: u64, bytes: u64 };

/// ggml's block size and block bytes per tensor type (ggml.c `type_traits`).
fn typeTraits(type_id: u32) ?TypeTraits {
    return switch (type_id) {
        0 => .{ .block = 1, .bytes = 4 }, // F32
        1 => .{ .block = 1, .bytes = 2 }, // F16
        2 => .{ .block = 32, .bytes = 18 }, // Q4_0
        3 => .{ .block = 32, .bytes = 20 }, // Q4_1
        6 => .{ .block = 32, .bytes = 22 }, // Q5_0
        7 => .{ .block = 32, .bytes = 24 }, // Q5_1
        8 => .{ .block = 32, .bytes = 34 }, // Q8_0
        9 => .{ .block = 32, .bytes = 36 }, // Q8_1
        10 => .{ .block = 256, .bytes = 84 }, // Q2_K
        11 => .{ .block = 256, .bytes = 110 }, // Q3_K
        12 => .{ .block = 256, .bytes = 144 }, // Q4_K
        13 => .{ .block = 256, .bytes = 176 }, // Q5_K
        14 => .{ .block = 256, .bytes = 210 }, // Q6_K
        15 => .{ .block = 256, .bytes = 292 }, // Q8_K
        16 => .{ .block = 256, .bytes = 66 }, // IQ2_XXS
        17 => .{ .block = 256, .bytes = 74 }, // IQ2_XS
        18 => .{ .block = 256, .bytes = 98 }, // IQ3_XXS
        19 => .{ .block = 256, .bytes = 50 }, // IQ1_S
        20 => .{ .block = 32, .bytes = 18 }, // IQ4_NL
        21 => .{ .block = 256, .bytes = 110 }, // IQ3_S
        22 => .{ .block = 256, .bytes = 82 }, // IQ2_S
        23 => .{ .block = 256, .bytes = 136 }, // IQ4_XS
        24 => .{ .block = 1, .bytes = 1 }, // I8
        25 => .{ .block = 1, .bytes = 2 }, // I16
        26 => .{ .block = 1, .bytes = 4 }, // I32
        27 => .{ .block = 1, .bytes = 8 }, // I64
        28 => .{ .block = 1, .bytes = 8 }, // F64
        29 => .{ .block = 256, .bytes = 56 }, // IQ1_M
        30 => .{ .block = 1, .bytes = 2 }, // BF16
        34 => .{ .block = 256, .bytes = 54 }, // TQ1_0
        35 => .{ .block = 256, .bytes = 66 }, // TQ2_0
        39 => .{ .block = 32, .bytes = 17 }, // MXFP4
        else => null,
    };
}

/// Check that `parts` are one complete split set, in order.
pub fn validateSet(parts: []const Header) !void {
    if (parts.len == 0) return error.InvalidSplitSet;
    var total: u64 = 0;
    for (parts, 0..) |part, i| {
        if (part.split_no != i or part.split_count != parts.len) return error.InvalidSplitSet;
        total += part.tensors.len;
    }
    if (parts[0].split_tensors_count != total) return error.InvalidSplitSet;
}

fn appendInt(list: *std.ArrayList(u8), allocator: std.mem.Allocator, comptime T: type, value: T) !void {
    var buf: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &buf, value, .little);
    try list.appendSlice(allocator, &buf);
}

/// Number of dimensions ggml records for a shape: trailing 1s are dropped.
fn ggmlDims(t: Tensor) u32 {
    var n: u32 = max_dims;
    while (n > 1 and t.dims[n - 1] == 1) n -= 1;
    return n;
}

/// The merged file's header, padded to the data alignment.
/// @param parts Every part of one split set, in order (see `validateSet`).
/// @returns Owned bytes; the merged tensor data follows immediately.
pub fn mergedHeader(allocator: std.mem.Allocator, parts: []const Header) ![]u8 {
    try validateSet(parts);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    var n_tensors: u64 = 0;
    for (parts) |part| n_tensors += part.tensors.len;
    try out.appendSlice(allocator, "GGUF");
    try appendInt(&out, allocator, u32, 3);
    try appendInt(&out, allocator, u64, n_tensors);
    try appendInt(&out, allocator, u64, parts[0].kvs.len);
    for (parts[0].kvs) |kv| {
        if (std.mem.eql(u8, kv.key, "split.count")) continue;
        try out.appendSlice(allocator, parts[0].bytes[kv.start..kv.end]);
    }
    const split_count_key = "split.count";
    try appendInt(&out, allocator, u64, split_count_key.len);
    try out.appendSlice(allocator, split_count_key);
    try appendInt(&out, allocator, u32, 2); // u16
    try appendInt(&out, allocator, u16, 0);

    var offset: u64 = 0;
    for (parts) |part| {
        for (part.tensors) |t| {
            try appendInt(&out, allocator, u64, t.name.len);
            try out.appendSlice(allocator, t.name);
            const n_dims = ggmlDims(t);
            try appendInt(&out, allocator, u32, n_dims);
            for (t.dims[0..n_dims]) |d| try appendInt(&out, allocator, u64, d);
            try appendInt(&out, allocator, u32, t.type_id);
            try appendInt(&out, allocator, u64, offset);
            offset += std.mem.alignForward(u64, t.size, alignment);
        }
    }
    try out.appendNTimes(allocator, 0, @intCast(std.mem.alignForward(u64, out.items.len, alignment) - out.items.len));
    return out.toOwnedSlice(allocator);
}

/// Total size of the merged file.
pub fn mergedSize(header_len: u64, parts: []const Header) u64 {
    var size = header_len;
    for (parts) |part| {
        for (part.tensors) |t| size += std.mem.alignForward(u64, t.size, alignment);
    }
    return size;
}

/// Copies one part's tensor payloads, fed as the part's bytes arrive in file
/// order, into the merged stream: each payload followed by its zero padding.
pub const PartCopier = struct {
    header: *const Header,
    /// Bytes of the part consumed so far.
    pos: u64 = 0,
    /// The tensor whose payload is being copied.
    index: usize = 0,

    /// Feed the next bytes of the part.
    /// @param sink Receives merged bytes through `writeAll([]const u8)`.
    pub fn feed(self: *PartCopier, chunk: []const u8, sink: anytype) !void {
        const chunk_start = self.pos;
        const chunk_end = chunk_start + chunk.len;
        self.pos = chunk_end;
        while (self.index < self.header.tensors.len) {
            const t = self.header.tensors[self.index];
            const start = self.header.data_offset + t.offset;
            const end = start + t.size;
            if (chunk_end <= start) return;
            const from = @max(start, chunk_start);
            const to = @min(end, chunk_end);
            if (to > from) try sink.writeAll(chunk[@intCast(from - chunk_start)..@intCast(to - chunk_start)]);
            if (chunk_end < end) return;
            const zeros: [alignment]u8 = @splat(0);
            try sink.writeAll(zeros[0..@intCast(std.mem.alignForward(u64, t.size, alignment) - t.size)]);
            self.index += 1;
        }
    }

    /// Confirm every payload arrived.
    pub fn finish(self: *const PartCopier) !void {
        if (self.index != self.header.tensors.len) return error.TruncatedSplitPart;
    }
};

// ---- tests -----------------------------------------------------------------

const TestTensor = struct { name: []const u8, dims: []const u64, type_id: u32 };

/// Serialize a GGUF part with deterministic payload bytes (the reference implementation's layout).
fn buildTestFile(allocator: std.mem.Allocator, kv_bytes: []const u8, n_kv: u64, tensors: []const TestTensor, fill: u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "GGUF");
    try appendInt(&out, allocator, u32, 3);
    try appendInt(&out, allocator, u64, tensors.len);
    try appendInt(&out, allocator, u64, n_kv);
    try out.appendSlice(allocator, kv_bytes);
    var offset: u64 = 0;
    for (tensors) |t| {
        try appendInt(&out, allocator, u64, t.name.len);
        try out.appendSlice(allocator, t.name);
        try appendInt(&out, allocator, u32, @intCast(t.dims.len));
        for (t.dims) |d| try appendInt(&out, allocator, u64, d);
        try appendInt(&out, allocator, u32, t.type_id);
        try appendInt(&out, allocator, u64, offset);
        offset += std.mem.alignForward(u64, testSize(t), alignment);
    }
    try out.appendNTimes(allocator, 0, @intCast(std.mem.alignForward(u64, out.items.len, alignment) - out.items.len));
    for (tensors, 0..) |t, i| {
        const size = testSize(t);
        for (0..size) |j| try out.append(allocator, fill +% @as(u8, @truncate(i * 31 + j)));
        // Nonzero padding in a part must not reach the merged file.
        try out.appendNTimes(allocator, 0xAA, @intCast(std.mem.alignForward(u64, size, alignment) - size));
    }
    return out.toOwnedSlice(allocator);
}

fn testSize(t: TestTensor) u64 {
    var n: u64 = 1;
    for (t.dims) |d| n *= d;
    const traits = typeTraits(t.type_id).?;
    return n / traits.block * traits.bytes;
}

fn kvU16(out: *std.ArrayList(u8), allocator: std.mem.Allocator, key: []const u8, value: u16) !void {
    try appendInt(out, allocator, u64, key.len);
    try out.appendSlice(allocator, key);
    try appendInt(out, allocator, u32, 2);
    try appendInt(out, allocator, u16, value);
}

fn kvI32(out: *std.ArrayList(u8), allocator: std.mem.Allocator, key: []const u8, value: i32) !void {
    try appendInt(out, allocator, u64, key.len);
    try out.appendSlice(allocator, key);
    try appendInt(out, allocator, u32, 5);
    try appendInt(out, allocator, i32, value);
}

fn kvString(out: *std.ArrayList(u8), allocator: std.mem.Allocator, key: []const u8, value: []const u8) !void {
    try appendInt(out, allocator, u64, key.len);
    try out.appendSlice(allocator, key);
    try appendInt(out, allocator, u32, 8);
    try appendInt(out, allocator, u64, value.len);
    try out.appendSlice(allocator, value);
}

fn kvStringArray(out: *std.ArrayList(u8), allocator: std.mem.Allocator, key: []const u8, values: []const []const u8) !void {
    try appendInt(out, allocator, u64, key.len);
    try out.appendSlice(allocator, key);
    try appendInt(out, allocator, u32, 9);
    try appendInt(out, allocator, u32, 8);
    try appendInt(out, allocator, u64, values.len);
    for (values) |v| {
        try appendInt(out, allocator, u64, v.len);
        try out.appendSlice(allocator, v);
    }
}

const CollectSink = struct {
    list: *std.ArrayList(u8),
    allocator: std.mem.Allocator,
    pub fn writeAll(self: *CollectSink, bytes: []const u8) !void {
        try self.list.appendSlice(self.allocator, bytes);
    }
};

test "split parts merge into llama-gguf-split's single-file layout" {
    const a = std.testing.allocator;
    const part0_tensors = [_]TestTensor{};
    const part1_tensors = [_]TestTensor{
        .{ .name = "token_embd.weight", .dims = &.{ 64, 3 }, .type_id = 8 }, // Q8_0, 204 bytes
        .{ .name = "blk.0.attn_norm.weight", .dims = &.{ 5, 1 }, .type_id = 0 }, // trailing 1 dropped
    };
    const part2_tensors = [_]TestTensor{
        .{ .name = "output.weight", .dims = &.{ 256, 2 }, .type_id = 12 }, // Q4_K, 288 bytes
        .{ .name = "output_norm.weight", .dims = &.{7}, .type_id = 0 },
    };

    // Part 0: the model metadata with split keys in the reference implementation's order.
    var kv0: std.ArrayList(u8) = .empty;
    defer kv0.deinit(a);
    try kvString(&kv0, a, "general.architecture", "qwen4exp");
    try kvStringArray(&kv0, a, "tokenizer.ggml.tokens", &.{ "a", "bc", "def" });
    try kvU16(&kv0, a, "split.no", 0);
    try kvU16(&kv0, a, "split.count", 3);
    try kvI32(&kv0, a, "split.tensors.count", 4);
    const file0 = try buildTestFile(a, kv0.items, 5, &part0_tensors, 0);
    defer a.free(file0);

    var files: [2][]u8 = undefined;
    for ([_][]const TestTensor{ &part1_tensors, &part2_tensors }, 0..) |tensors, i| {
        var kv: std.ArrayList(u8) = .empty;
        defer kv.deinit(a);
        try kvU16(&kv, a, "split.no", @intCast(i + 1));
        try kvU16(&kv, a, "split.count", 3);
        try kvI32(&kv, a, "split.tensors.count", 4);
        files[i] = try buildTestFile(a, kv.items, 3, tensors, @intCast(17 * (i + 1)));
    }
    defer for (files) |f| a.free(f);

    // A header-only prefix reports truncation so the caller can fetch more.
    try std.testing.expectError(error.Truncated, Header.parse(a, file0[0..40]));

    var parts: [3]Header = undefined;
    parts[0] = try Header.parse(a, file0);
    defer parts[0].deinit();
    parts[1] = try Header.parse(a, files[0]);
    defer parts[1].deinit();
    parts[2] = try Header.parse(a, files[1]);
    defer parts[2].deinit();

    const header = try mergedHeader(a, &parts);
    defer a.free(header);

    var merged: std.ArrayList(u8) = .empty;
    defer merged.deinit(a);
    try merged.appendSlice(a, header);
    var sink = CollectSink{ .list = &merged, .allocator = a };
    for (parts[1..], files) |*part, file| {
        var copier = PartCopier{ .header = part };
        // Feed in uneven chunks to cross tensor and padding boundaries.
        var pos: usize = 0;
        var step: usize = 1;
        while (pos < file.len) : (step = step % 23 + 7) {
            const n = @min(step, file.len - pos);
            try copier.feed(file[pos..][0..n], &sink);
            pos += n;
        }
        try copier.finish();
    }
    try std.testing.expectEqual(mergedSize(header.len, &parts), merged.items.len);

    // Expected bytes, written the way llama-gguf-split --merge writes them.
    var expected: std.ArrayList(u8) = .empty;
    defer expected.deinit(a);
    var expected_kv: std.ArrayList(u8) = .empty;
    defer expected_kv.deinit(a);
    try kvString(&expected_kv, a, "general.architecture", "qwen4exp");
    try kvStringArray(&expected_kv, a, "tokenizer.ggml.tokens", &.{ "a", "bc", "def" });
    try kvU16(&expected_kv, a, "split.no", 0);
    try kvI32(&expected_kv, a, "split.tensors.count", 4);
    try kvU16(&expected_kv, a, "split.count", 0);
    const all = [_]TestTensor{
        part1_tensors[0],
        .{ .name = "blk.0.attn_norm.weight", .dims = &.{5}, .type_id = 0 },
        part2_tensors[0],
        part2_tensors[1],
    };
    const expected_header_file = try buildTestFile(a, expected_kv.items, 5, &all, 0);
    defer a.free(expected_header_file);
    try std.testing.expectEqualSlices(u8, expected_header_file[0..header.len], header);
    var offset = header.len;
    for (parts[1..], files) |part, file| {
        for (part.tensors) |t| {
            const src = file[@intCast(part.data_offset + t.offset)..][0..@intCast(t.size)];
            try std.testing.expectEqualSlices(u8, src, merged.items[offset..][0..src.len]);
            const padded: usize = @intCast(std.mem.alignForward(u64, t.size, alignment));
            for (merged.items[offset + src.len .. offset + padded]) |b| try std.testing.expectEqual(@as(u8, 0), b);
            offset += padded;
        }
    }
    try std.testing.expectEqual(merged.items.len, offset);
}

test "split sets must be complete and in order" {
    const a = std.testing.allocator;
    var kv: std.ArrayList(u8) = .empty;
    defer kv.deinit(a);
    try kvU16(&kv, a, "split.no", 1);
    try kvU16(&kv, a, "split.count", 2);
    try kvI32(&kv, a, "split.tensors.count", 0);
    const file = try buildTestFile(a, kv.items, 3, &.{}, 0);
    defer a.free(file);
    var part = try Header.parse(a, file);
    defer part.deinit();
    try std.testing.expectError(error.InvalidSplitSet, validateSet(&.{part}));
    var copier = PartCopier{ .header = &part };
    try copier.finish();
}

test "a part whose payloads stop early is reported" {
    const a = std.testing.allocator;
    var kv: std.ArrayList(u8) = .empty;
    defer kv.deinit(a);
    try kvU16(&kv, a, "split.no", 0);
    try kvU16(&kv, a, "split.count", 1);
    try kvI32(&kv, a, "split.tensors.count", 1);
    const tensors = [_]TestTensor{.{ .name = "w", .dims = &.{40}, .type_id = 0 }};
    const file = try buildTestFile(a, kv.items, 3, &tensors, 1);
    defer a.free(file);
    var part = try Header.parse(a, file);
    defer part.deinit();
    var merged: std.ArrayList(u8) = .empty;
    defer merged.deinit(a);
    var sink = CollectSink{ .list = &merged, .allocator = a };
    var copier = PartCopier{ .header = &part };
    try copier.feed(file[0 .. file.len - 100], &sink);
    try std.testing.expectError(error.TruncatedSplitPart, copier.finish());
    try copier.feed(file[file.len - 100 ..], &sink);
    try copier.finish();
}
