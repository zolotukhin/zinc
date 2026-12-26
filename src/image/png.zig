//! Decode PNG files of every colour type and bit depth.
//! @section API Server
//!
//! The rows are decompressed, unfiltered and converted one at a time, so
//! beside the finished picture there are only the compressed data, two rows
//! and the 64 KiB window of the decompressor. Samples of 16 bits keep their
//! high byte. Transparent pixels are blended over white: a diagram drawn in
//! black on a transparent background would be lost on black. Colour profiles,
//! gamma and the frames of an animation after the first are ignored.
const std = @import("std");
const flate = std.compress.flate;
const picture = @import("picture.zig");
const Picture = picture.Picture;
const DecodeError = picture.DecodeError;

/// The eight bytes every PNG file starts with.
pub const signature = "\x89PNG\r\n\x1a\n";

/// Deflate spends at least two bits on a copy of at most 258 bytes, so a byte
/// of compressed data never gives more than this many bytes.
const max_expansion = 1032;

/// Decode a PNG file.
/// @param gpa Allocator for the pixels and for the memory used meanwhile.
/// @param bytes The whole file, starting with `signature`.
/// @param limits The largest size to accept.
/// @returns A picture the caller owns.
pub fn decode(gpa: std.mem.Allocator, bytes: []const u8, limits: picture.Limits) DecodeError!Picture {
    if (!std.mem.startsWith(u8, bytes, signature)) return error.CorruptPicture;
    var chunks: Chunks = .{ .rest = bytes[signature.len..] };

    const first = try chunks.next();
    if (!first.is("IHDR")) return error.CorruptPicture;
    const header: Header = try .parse(try first.checked());
    try limits.check(header.width, header.height);

    // Everything that decides about the pixels stands before the image data.
    // Its chunks follow one another, and nothing after them is read: a file
    // without its last few bytes still shows its picture.
    var colours: Colours = .{};
    var chunk = try chunks.next();
    while (!chunk.is("IDAT")) : (chunk = try chunks.next()) {
        if (chunk.is("PLTE")) {
            try colours.setPalette(try chunk.checked());
        } else if (chunk.is("tRNS")) {
            colours.transparency = try chunk.checked();
        } else if (chunk.isCritical()) {
            // Also a file without image data, which ends with IEND here.
            return if (chunk.is("IEND")) error.CorruptPicture else error.UnsupportedPictureVariant;
        }
    }
    // The decompressor reads one buffer, while most files split their image
    // data. All of it together is smaller than the file.
    var compressed: std.ArrayList(u8) = try .initCapacity(gpa, bytes.len);
    defer compressed.deinit(gpa);
    compressed.appendSliceAssumeCapacity(try chunk.checked());
    while (chunks.nextImageData()) |piece| compressed.appendSliceAssumeCapacity(try piece.checked());

    // A header that announces more than the data can expand to is lying. So a
    // tiny file cannot reserve memory for a huge picture.
    var raw_len: u64 = 0;
    for (header.passes()) |pass| raw_len +|= @as(u64, pass.height) *| (1 + header.rowBytes(pass.width));
    if (raw_len / max_expansion > compressed.items.len) return error.CorruptPicture;

    try colours.prepare(header);
    const rgb = try gpa.alloc(u8, std.math.mul(usize, @as(usize, header.width) * header.height, 3) catch return error.PictureTooLarge);
    errdefer gpa.free(rgb);
    try decodeRows(gpa, header, &colours, compressed.items, rgb);
    return .{ .width = header.width, .height = header.height, .rgb = rgb };
}

/// The chunks of a file: a length, a name, the data and a checksum each.
const Chunks = struct {
    rest: []const u8,

    fn next(self: *Chunks) error{CorruptPicture}!Chunk {
        if (self.rest.len < 12) return error.CorruptPicture;
        const len = std.mem.readInt(u32, self.rest[0..4], .big);
        if (len > self.rest.len - 12) return error.CorruptPicture;
        const chunk: Chunk = .{
            .named = self.rest[4 .. 8 + @as(usize, len)],
            .data = self.rest[8..][0..len],
            .checksum = std.mem.readInt(u32, self.rest[8 + @as(usize, len) ..][0..4], .big),
        };
        for (chunk.named[0..4]) |letter| if (!std.ascii.isAlphabetic(letter)) return error.CorruptPicture;
        self.rest = self.rest[12 + @as(usize, len) ..];
        return chunk;
    }

    /// The next piece of image data, or null where another chunk or the
    /// (possibly damaged) end of the file follows.
    fn nextImageData(self: *Chunks) ?Chunk {
        const chunk = self.next() catch return null;
        return if (chunk.is("IDAT")) chunk else null;
    }
};

const Chunk = struct {
    /// The name and the data: what the checksum covers.
    named: []const u8,
    data: []const u8,
    checksum: u32,

    fn is(self: Chunk, name: *const [4]u8) bool {
        return std.mem.eql(u8, self.named[0..4], name);
    }

    /// Whether a decoder that does not know the chunk must refuse the file.
    fn isCritical(self: Chunk) bool {
        return std.ascii.isUpper(self.named[0]);
    }

    /// The data, once its checksum was found to match.
    fn checked(self: Chunk) error{CorruptPicture}![]const u8 {
        if (std.hash.Crc32.hash(self.named) != self.checksum) return error.CorruptPicture;
        return self.data;
    }
};

const Header = struct {
    width: u32,
    height: u32,
    /// Bits per sample, or per palette index: 1, 2, 4, 8 or 16.
    depth: u8,
    kind: Kind,
    interlaced: bool,

    const Kind = enum {
        grey,
        rgb,
        palette,
        grey_alpha,
        rgb_alpha,

        fn samples(self: Kind) usize {
            return switch (self) {
                .grey, .palette => 1,
                .grey_alpha => 2,
                .rgb => 3,
                .rgb_alpha => 4,
            };
        }
    };

    fn parse(data: []const u8) DecodeError!Header {
        if (data.len != 13) return error.CorruptPicture;
        const kind: Kind = switch (data[9]) {
            0 => .grey,
            2 => .rgb,
            3 => .palette,
            4 => .grey_alpha,
            6 => .rgb_alpha,
            else => return error.CorruptPicture,
        };
        const header: Header = .{
            .width = std.mem.readInt(u32, data[0..4], .big),
            .height = std.mem.readInt(u32, data[4..8], .big),
            .depth = data[8],
            .kind = kind,
            .interlaced = data[12] == 1,
        };
        const depth_fits = switch (header.depth) {
            1, 2, 4 => kind == .grey or kind == .palette,
            8 => true,
            16 => kind != .palette,
            else => false,
        };
        if (!depth_fits or header.width == 0 or header.height == 0) return error.CorruptPicture;
        // Compression and filter methods other than 0 were never defined.
        if (data[10] != 0 or data[11] != 0 or data[12] > 1) return error.CorruptPicture;
        return header;
    }

    fn rowBytes(self: Header, width: u32) usize {
        return @divCeil(@as(usize, width) * self.kind.samples() * self.depth, 8);
    }

    /// The parts of the picture in file order: one, or the seven of Adam7.
    /// A part without pixels takes no bytes in the file; it has no rows here.
    fn passes(self: Header) [7]Pass {
        var parts: [7]Pass = @splat(.{ .x = 0, .y = 0, .dx = 1, .dy = 1, .width = 0, .height = 0 });
        if (!self.interlaced) {
            parts[0].width = self.width;
            parts[0].height = self.height;
            return parts;
        }
        const starts = [7][4]u32{ .{ 0, 0, 8, 8 }, .{ 4, 0, 8, 8 }, .{ 0, 4, 4, 8 }, .{ 2, 0, 4, 4 }, .{ 0, 2, 2, 4 }, .{ 1, 0, 2, 2 }, .{ 0, 1, 1, 2 } };
        for (&parts, starts) |*part, start| {
            const x, const y, const dx, const dy = start;
            const width = @divCeil(self.width -| x, dx);
            part.* = .{ .x = x, .y = y, .dx = dx, .dy = dy, .width = width, .height = if (width == 0) 0 else @divCeil(self.height -| y, dy) };
        }
        return parts;
    }
};

/// One interlacing pass: its pixel (column, row) belongs to the picture's
/// pixel (x + column * dx, y + row * dy).
const Pass = struct { x: u32, y: u32, dx: u32, dy: u32, width: u32, height: u32 };

/// What the chunks before the image data say about colours.
const Colours = struct {
    /// The palette, blended over white by `prepare`. An index beyond the
    /// file's palette is black, as in other decoders.
    palette: [256][3]u8 = @splat(@splat(0)),
    palette_len: usize = 0,
    /// The raw tRNS chunk: an alpha value per palette entry, or the one grey
    /// or RGB value (16 bits per sample) that is fully transparent.
    transparency: ?[]const u8 = null,
    key: ?[3]u16 = null,

    fn setPalette(self: *Colours, data: []const u8) error{CorruptPicture}!void {
        if (data.len == 0 or data.len % 3 != 0 or data.len > 3 * self.palette.len) return error.CorruptPicture;
        self.palette_len = data.len / 3;
        @memcpy(std.mem.asBytes(&self.palette)[0..data.len], data);
    }

    fn prepare(self: *Colours, header: Header) error{CorruptPicture}!void {
        if (header.kind == .palette and self.palette_len == 0) return error.CorruptPicture;
        const data = self.transparency orelse return;
        switch (header.kind) {
            .palette => for (self.palette[0..self.palette_len], 0..) |*entry, index| {
                if (index < data.len) entry.* = overWhite(entry.*, data[index]);
            },
            .grey, .rgb => {
                const samples = header.kind.samples();
                if (data.len != 2 * samples) return error.CorruptPicture;
                var key: [3]u16 = undefined;
                for (&key, 0..) |*sample, i| {
                    // Samples of fewer bits stand in the lowest ones, and the
                    // standard wants the others ignored.
                    const value = std.mem.readInt(u16, data[2 * (i % samples) ..][0..2], .big);
                    sample.* = value & @as(u16, 0xffff) >> @truncate(16 - header.depth);
                }
                self.key = key;
            },
            // The pixels have an alpha of their own; the chunk is not allowed.
            .grey_alpha, .rgb_alpha => {},
        }
    }
};

const white: [3]u8 = @splat(255);

fn overWhite(colour: [3]u8, alpha: u32) [3]u8 {
    var out: [3]u8 = undefined;
    // At most 255 * 255 + 127, so the quotient fits a byte.
    for (&out, colour) |*o, c| o.* = @truncate((c * alpha + 255 * (255 - alpha) + 127) / 255);
    return out;
}

/// Decompress, unfilter and convert all rows into `rgb`.
fn decodeRows(gpa: std.mem.Allocator, header: Header, colours: *const Colours, compressed: []const u8, rgb: []u8) DecodeError!void {
    // The deflate data stands between a two-byte zlib header and a checksum
    // that the checksums of the chunks make superfluous.
    if (compressed.len < 2) return error.CorruptPicture;
    const zlib = std.mem.readInt(u16, compressed[0..2], .big);
    if (zlib % 31 != 0 or zlib >> 8 & 0xf != 8 or zlib & 0x20 != 0) return error.CorruptPicture;

    const row_bytes = header.rowBytes(header.width);
    const wide = @as(usize, header.width) * 3;
    const memory = try gpa.alloc(u8, flate.max_window_len + 2 * row_bytes + wide);
    defer gpa.free(memory);
    var input: std.Io.Reader = .fixed(compressed[2..]);
    var stream: flate.Decompress = .init(&input, .raw, memory[0..flate.max_window_len]);
    var row = memory[flate.max_window_len..][0..row_bytes];
    var above = memory[flate.max_window_len + row_bytes ..][0..row_bytes];
    const sparse = memory[flate.max_window_len + 2 * row_bytes ..][0..wide];

    // The filters refer to the byte of the same sample one pixel to the left.
    const pixel_bytes = @max(1, header.kind.samples() * header.depth / 8);
    for (header.passes()) |pass| {
        const bytes = header.rowBytes(pass.width);
        @memset(above[0..bytes], 0);
        for (0..pass.height) |line| {
            var filter: [1]u8 = undefined;
            try readAll(&stream, &filter);
            try readAll(&stream, row[0..bytes]);
            try unfilter(filter[0], row[0..bytes], above[0..bytes], pixel_bytes);

            const target = rgb[(pass.y + line * pass.dy) * wide ..][0..wide];
            if (pass.dx == 1) {
                toRgb(header, colours, row[0..bytes], target);
            } else {
                const dense = sparse[0 .. @as(usize, pass.width) * 3];
                toRgb(header, colours, row[0..bytes], dense);
                for (0..pass.width) |column| {
                    target[(pass.x + column * pass.dx) * 3 ..][0..3].* = dense[column * 3 ..][0..3].*;
                }
            }
            std.mem.swap([]u8, &row, &above);
        }
    }
}

/// Fill `out` from the decompressor. It works ahead of the rows, so an error
/// counts only once the bytes it delivered before are used up.
fn readAll(stream: *flate.Decompress, out: []u8) error{CorruptPicture}!void {
    var filled: usize = 0;
    while (true) {
        const ready = stream.reader.buffered();
        const n = @min(ready.len, out.len - filled);
        @memcpy(out[filled..][0..n], ready[0..n]);
        stream.reader.toss(n);
        filled += n;
        if (filled == out.len) return;
        // It must not run on after an error: it would take whatever follows
        // for a new block.
        if (stream.err != null) return error.CorruptPicture;
        stream.reader.fillMore() catch if (stream.reader.bufferedLen() == 0) return error.CorruptPicture;
    }
}

/// Undo the prediction of one row. `above` is the finished row before it.
fn unfilter(filter: u8, row: []u8, above: []const u8, pixel_bytes: usize) error{CorruptPicture}!void {
    switch (filter) {
        0 => {},
        1 => for (row[pixel_bytes..], row[0 .. row.len - pixel_bytes]) |*x, left| {
            x.* +%= left;
        },
        2 => for (row, above) |*x, up| {
            x.* +%= up;
        },
        3 => {
            for (row[0..pixel_bytes], above[0..pixel_bytes]) |*x, up| x.* +%= up / 2;
            for (row[pixel_bytes..], row[0 .. row.len - pixel_bytes], above[pixel_bytes..]) |*x, left, up| {
                x.* +%= @truncate((@as(u32, left) + up) / 2);
            }
        },
        4 => {
            for (row[0..pixel_bytes], above[0..pixel_bytes]) |*x, up| x.* +%= up;
            for (row[pixel_bytes..], row[0 .. row.len - pixel_bytes], above[pixel_bytes..], above[0 .. row.len - pixel_bytes]) |*x, left, up, corner| {
                x.* +%= paeth(left, up, corner);
            }
        },
        else => return error.CorruptPicture,
    }
}

/// Whichever of the three neighbours is closest to left + up - corner.
fn paeth(left: u8, up: u8, corner: u8) u8 {
    const to_left = @abs(@as(i32, up) - corner);
    const to_up = @abs(@as(i32, left) - corner);
    const to_corner = @abs(@as(i32, left) + up - 2 * @as(i32, corner));
    if (to_left <= to_up and to_left <= to_corner) return left;
    return if (to_up <= to_corner) up else corner;
}

/// Convert one unfiltered row into `out.len / 3` RGB pixels.
fn toRgb(header: Header, colours: *const Colours, row: []const u8, out: []u8) void {
    // Two loops for the pictures that people send most, without a look at
    // depth or transparency for every pixel.
    if (header.depth == 8 and header.kind == .rgb and colours.key == null) return @memcpy(out, row);
    if (header.depth == 8 and header.kind == .rgb_alpha) {
        for (0..out.len / 3) |x| {
            const pixel = row[x * 4 ..][0..4];
            out[x * 3 ..][0..3].* = if (pixel[3] == 255) pixel[0..3].* else overWhite(pixel[0..3].*, pixel[3]);
        }
        return;
    }
    const samples = header.kind.samples();
    for (0..out.len / 3) |x| {
        var raw: [4]u16 = undefined;
        for (raw[0..samples], x * samples..) |*sample, at| sample.* = sampleAt(row, header.depth, at);
        const pixel = out[x * 3 ..][0..3];
        switch (header.kind) {
            .palette => pixel.* = colours.palette[raw[0] & 0xff],
            .grey, .rgb => {
                const colour: [3]u16 = if (samples == 1) @splat(raw[0]) else raw[0..3].*;
                const transparent = if (colours.key) |key| std.mem.eql(u16, &colour, &key) else false;
                pixel.* = if (transparent) white else eightBits(colour, header.depth);
            },
            .grey_alpha => pixel.* = overWhite(@splat(eightBit(raw[0], header.depth)), eightBit(raw[1], header.depth)),
            .rgb_alpha => pixel.* = overWhite(eightBits(raw[0..3].*, header.depth), eightBit(raw[3], header.depth)),
        }
    }
}

/// Sample `index` of a row, with the value it has in the file.
fn sampleAt(row: []const u8, depth: u8, index: usize) u16 {
    return switch (depth) {
        8 => row[index],
        16 => std.mem.readInt(u16, row[index * 2 ..][0..2], .big),
        // Several samples share a byte, the first in its highest bits.
        inline 1, 2, 4 => |bits| blk: {
            const per_byte = 8 / bits;
            const shift: u3 = @intCast((per_byte - 1 - index % per_byte) * bits);
            break :blk row[index / per_byte] >> shift & ((1 << bits) - 1);
        },
        else => 0,
    };
}

/// Scale a sample to 0...255. For 16 bits that is its high byte.
fn eightBit(sample: u16, depth: u8) u8 {
    return @truncate(switch (depth) {
        1 => sample * 255,
        2 => sample * 85,
        4 => sample * 17,
        16 => sample >> 8,
        else => sample,
    });
}

fn eightBits(colour: [3]u16, depth: u8) [3]u8 {
    var out: [3]u8 = undefined;
    for (&out, colour) |*o, c| o.* = eightBit(c, depth);
    return out;
}

const testing = std.testing;

fn bigEndian(value: u32) [4]u8 {
    return @bitCast(std.mem.nativeToBig(u32, value));
}

fn testChunk(arena: std.mem.Allocator, name: []const u8, data: []const u8) ![]const u8 {
    const named = try std.mem.concat(arena, u8, &.{ name, data });
    return std.mem.concat(arena, u8, &.{ &bigEndian(@intCast(data.len)), named, &bigEndian(std.hash.Crc32.hash(named)) });
}

const TestFile = struct {
    width: u32,
    height: u32,
    depth: u8,
    colour: u8,
    interlace: u8 = 0,
    /// Whole chunks between the header and the image data.
    extra: []const u8 = "",
    /// The rows with their filter bytes. They are stored, not compressed.
    rows: []const u8 = "",
    /// Compressed data to use instead of the rows.
    compressed: ?[]const u8 = null,

    fn build(self: TestFile, arena: std.mem.Allocator) ![]const u8 {
        const len: u16 = @intCast(self.rows.len);
        const stored = [5]u8{ 1, @truncate(len), @truncate(len >> 8), @truncate(~len), @truncate(~len >> 8) };
        const data = self.compressed orelse try std.mem.concat(arena, u8, &.{ "\x78\x01", &stored, self.rows, &bigEndian(std.hash.Adler32.hash(self.rows)) });
        const header = bigEndian(self.width) ++ bigEndian(self.height) ++ [_]u8{ self.depth, self.colour, 0, 0, self.interlace };
        return std.mem.concat(arena, u8, &.{
            signature,
            try testChunk(arena, "IHDR", &header),
            self.extra,
            try testChunk(arena, "IDAT", data),
            try testChunk(arena, "IEND", ""),
        });
    }

    /// Decode the file and compare it with colours written as 0xRRGGBB.
    fn expect(self: TestFile, want: []const u24) !void {
        var arena: std.heap.ArenaAllocator = .init(testing.allocator);
        defer arena.deinit();
        var got = try decode(testing.allocator, try self.build(arena.allocator()), .{});
        defer got.deinit(testing.allocator);
        try testing.expectEqual([2]u32{ self.width, self.height }, [2]u32{ got.width, got.height });
        try testing.expectEqual(want.len * 3, got.rgb.len);
        for (want, 0..) |colour, i| {
            try testing.expectEqual(colour, std.mem.readInt(u24, got.rgb[i * 3 ..][0..3], .big));
        }
    }

    fn expectError(self: TestFile, want: DecodeError) !void {
        var arena: std.heap.ArenaAllocator = .init(testing.allocator);
        defer arena.deinit();
        try testing.expectError(want, decode(testing.allocator, try self.build(arena.allocator()), .{}));
    }
};

/// 23x22 RGBA from another encoder: each filter type in turn, compressed with
/// codes of its own, in four pieces.
const filters_png = @embedFile("testdata/filters.png");
const filters_crc = 0xe97c0c57;

test "every colour type and bit depth" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const palette = try testChunk(arena.allocator(), "PLTE", "\x10\x20\x30\x40\x50\x60\x70\x80\x90");
    const Case = struct { colour: u8, depth: u8, row: []const u8, want: []const u24 };
    for ([_]Case{
        .{ .colour = 0, .depth = 1, .row = &.{ 0b1011_0000, 0b1000_0000 }, .want = &.{ 0xffffff, 0, 0xffffff, 0xffffff, 0, 0, 0, 0, 0xffffff } },
        .{ .colour = 0, .depth = 2, .row = &.{ 0b00_01_10_11, 0b01_00_00_00 }, .want = &.{ 0, 0x555555, 0xaaaaaa, 0xffffff, 0x555555 } },
        .{ .colour = 0, .depth = 4, .row = &.{ 0x07, 0xf0 }, .want = &.{ 0, 0x777777, 0xffffff } },
        .{ .colour = 0, .depth = 8, .row = &.{ 0, 128, 255 }, .want = &.{ 0, 0x808080, 0xffffff } },
        .{ .colour = 0, .depth = 16, .row = &.{ 0, 255, 128, 0, 255, 255 }, .want = &.{ 0, 0x808080, 0xffffff } },
        .{ .colour = 2, .depth = 8, .row = &.{ 1, 2, 3, 250, 251, 252 }, .want = &.{ 0x010203, 0xfafbfc } },
        .{ .colour = 2, .depth = 16, .row = &.{ 1, 255, 2, 255, 3, 255 }, .want = &.{0x010203} },
        // The palette has three entries. An index beyond them is black.
        .{ .colour = 3, .depth = 1, .row = &.{0b0100_0000}, .want = &.{ 0x102030, 0x405060 } },
        .{ .colour = 3, .depth = 2, .row = &.{0b00_01_10_11}, .want = &.{ 0x102030, 0x405060, 0x708090, 0 } },
        .{ .colour = 3, .depth = 4, .row = &.{ 0x21, 0x0f }, .want = &.{ 0x708090, 0x405060, 0x102030, 0 } },
        .{ .colour = 3, .depth = 8, .row = &.{ 2, 0, 255 }, .want = &.{ 0x708090, 0x102030, 0 } },
        // Alpha blends over white: 100 * 128 / 255 + 127 is 177.2, and
        // 1 * 127 / 255 + 128 is 128.498, which must not be rounded up.
        .{ .colour = 4, .depth = 8, .row = &.{ 0, 255, 0, 0, 100, 128, 1, 127 }, .want = &.{ 0, 0xffffff, 0xb1b1b1, 0x808080 } },
        .{ .colour = 4, .depth = 16, .row = &.{ 100, 255, 128, 255 }, .want = &.{0xb1b1b1} },
        .{ .colour = 6, .depth = 8, .row = &.{ 10, 20, 30, 255, 10, 20, 30, 0, 10, 20, 30, 128 }, .want = &.{ 0x0a141e, 0xffffff, 0x84898e } },
        .{ .colour = 6, .depth = 16, .row = &.{ 10, 1, 20, 2, 30, 3, 128, 4 }, .want = &.{0x84898e} },
    }) |case| {
        errdefer std.debug.print("colour type {d}, {d} bits\n", .{ case.colour, case.depth });
        // The second row says that it equals the first.
        const zeros: [16]u8 = @splat(0);
        const file: TestFile = .{
            .width = @intCast(case.want.len),
            .height = 2,
            .depth = case.depth,
            .colour = case.colour,
            .extra = if (case.colour == 3) palette else "",
            .rows = try std.mem.concat(arena.allocator(), u8, &.{ "\x00", case.row, "\x02", zeros[0..case.row.len] }),
        };
        try file.expect(try std.mem.concat(arena.allocator(), u24, &.{ case.want, case.want }));
    }
}

test "transparent colours and palette entries" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const Case = struct { colour: u8, depth: u8, trns: []const u8, row: []const u8, want: []const u24 };
    for ([_]Case{
        // One alpha value per entry; those left out are opaque.
        .{ .colour = 3, .depth = 8, .trns = "\x00\x80", .row = "\x00\x01\x02", .want = &.{ 0xffffff, 0x9fa7af, 0x708090 } },
        .{ .colour = 0, .depth = 2, .trns = "\x00\x01", .row = &.{0b00_01_10_11}, .want = &.{ 0, 0xffffff, 0xaaaaaa, 0xffffff } },
        .{ .colour = 0, .depth = 8, .trns = "\x00\x80", .row = "\x7f\x80", .want = &.{ 0x7f7f7f, 0xffffff } },
        // Only the low bits of the value count, as many as a sample has.
        .{ .colour = 0, .depth = 8, .trns = "\x80\x80", .row = "\x7f\x80", .want = &.{ 0x7f7f7f, 0xffffff } },
        // With 16 bits both bytes must match, although one of them is shown.
        .{ .colour = 0, .depth = 16, .trns = "\x20\x01", .row = "\x20\x00\x20\x01", .want = &.{ 0x202020, 0xffffff } },
        .{ .colour = 2, .depth = 8, .trns = "\x00\x01\x00\x02\x00\x03", .row = "\x01\x02\x03\x01\x02\x04", .want = &.{ 0xffffff, 0x010204 } },
        .{ .colour = 2, .depth = 16, .trns = "\x01\x01\x02\x02\x03\x03", .row = "\x01\x01\x02\x02\x03\x03\x01\x01\x02\x02\x03\x04", .want = &.{ 0xffffff, 0x010203 } },
    }) |case| {
        errdefer std.debug.print("colour type {d}, {d} bits\n", .{ case.colour, case.depth });
        const palette = try testChunk(arena.allocator(), "PLTE", "\x10\x20\x30\x40\x50\x60\x70\x80\x90");
        const file: TestFile = .{
            .width = @intCast(case.want.len),
            .height = 1,
            .depth = case.depth,
            .colour = case.colour,
            .extra = try std.mem.concat(arena.allocator(), u8, &.{ if (case.colour == 3) palette else "", try testChunk(arena.allocator(), "tRNS", case.trns) }),
            .rows = try std.mem.concat(arena.allocator(), u8, &.{ "\x00", case.row }),
        };
        try file.expect(case.want);
    }
}

test "interlaced pictures of all sizes up to 9x9" {
    // The pattern of the standard: the pass each pixel of an 8x8 tile is in.
    const pattern = [8]*const [8]u8{ "16462646", "77777777", "56565656", "77777777", "36463646", "77777777", "56565656", "77777777" };
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    for ([_]u8{ 2, 8 }) |depth| for (1..10) |height| for (1..10) |width| {
        errdefer std.debug.print("{d}x{d}, {d} bits\n", .{ width, height, depth });
        _ = arena.reset(.retain_capacity);
        const gpa = arena.allocator();
        var rows: std.ArrayList(u8) = .empty;
        var want: std.ArrayList(u24) = .empty;
        for ("1234567") |pass| {
            // The first row of a pass has only zeros above, whatever came
            // before it. So this filter changes nothing.
            var filter: u8 = 2;
            for (0..height) |y| {
                var row: std.ArrayList(u8) = .empty;
                try row.append(gpa, filter);
                var bits: usize = 8;
                for (0..width) |x| {
                    if (pattern[y % 8][x % 8] != pass) continue;
                    if (bits % 8 == 0) try row.append(gpa, 0);
                    const sample: u8 = @intCast(if (depth == 8) y * 16 + x else (y + x) % 4);
                    row.items[bits / 8] |= sample << @intCast(8 - depth - bits % 8);
                    bits += depth;
                }
                if (bits == 8) continue;
                try rows.appendSlice(gpa, row.items);
                filter = 0;
            }
        }
        for (0..height) |y| for (0..width) |x| {
            const grey: u24 = @intCast(if (depth == 8) y * 16 + x else (y + x) % 4 * 85);
            try want.append(gpa, grey * 0x010101);
        };
        const file: TestFile = .{ .width = @intCast(width), .height = @intCast(height), .depth = depth, .colour = 0, .interlace = 1, .rows = rows.items };
        try file.expect(want.items);
    };
}

test "equally close neighbours" {
    // The left one comes before the corner, and so does the one above.
    try testing.expectEqual(20, paeth(20, 5, 10));
    try testing.expectEqual(20, paeth(5, 20, 10));
    try testing.expectEqual(10, paeth(9, 11, 10));
}

test "a file from another encoder" {
    var got = try decode(testing.allocator, filters_png, .{});
    defer got.deinit(testing.allocator);
    try testing.expectEqual([2]u32{ 23, 22 }, [2]u32{ got.width, got.height });
    try testing.expectEqual(filters_crc, std.hash.Crc32.hash(got.rgb));
}

test "chunks that do not matter are skipped" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    var file: TestFile = .{ .width = 1, .height = 1, .depth = 8, .colour = 0, .rows = "\x00\x07" };
    // Nobody reads this one, so nobody notices that its checksum is wrong.
    file.extra = "\x00\x00\x00\x01gAMA\x00\x00\x00\x00\x00";
    try file.expect(&.{0x070707});
    // Image data beyond the last row is not even decompressed.
    file.rows = "\x00\x07\x09\x09\x09";
    try file.expect(&.{0x070707});
    // A chunk with a capital letter matters, whatever it is.
    file.extra = try testChunk(arena.allocator(), "ABCD", "");
    try file.expectError(error.UnsupportedPictureVariant);
}

test "damaged files are refused" {
    // Cut off anywhere before the end of the image data.
    const end = std.mem.findLast(u8, filters_png, "\x00\x00\x00\x00IEND").?;
    for (0..end) |len| {
        try testing.expectError(error.CorruptPicture, decode(testing.allocator, filters_png[0..len], .{}));
    }
    var whole = try decode(testing.allocator, filters_png[0..end], .{});
    whole.deinit(testing.allocator);

    // One wrong bit in any chunk that is read.
    for (signature.len..end) |at| {
        var file = filters_png.*;
        file[at] ^= 0x10;
        var got = decode(testing.allocator, &file, .{}) catch continue;
        got.deinit(testing.allocator);
        return error.TestUnexpectedResult;
    }

    const good: TestFile = .{ .width = 2, .height = 1, .depth = 8, .colour = 0, .rows = "\x00\x01\x02" };
    var bad = good;
    bad.rows = "\x00\x01";
    try bad.expectError(error.CorruptPicture);
    bad.rows = "\x05\x01\x02";
    try bad.expectError(error.CorruptPicture);
    bad = good;
    bad.width = 0;
    try bad.expectError(error.CorruptPicture);
    bad = good;
    bad.interlace = 2;
    try bad.expectError(error.CorruptPicture);
    for ([_][2]u8{ .{ 0, 3 }, .{ 0, 0 }, .{ 1, 8 }, .{ 2, 4 }, .{ 3, 16 }, .{ 4, 4 }, .{ 5, 8 }, .{ 6, 2 }, .{ 7, 8 } }) |kind| {
        bad = good;
        bad.colour, bad.depth = kind;
        try bad.expectError(error.CorruptPicture);
    }

    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    bad = good;
    bad.colour = 3;
    try bad.expectError(error.CorruptPicture); // no palette
    bad.extra = try testChunk(arena.allocator(), "PLTE", "\x01\x02");
    try bad.expectError(error.CorruptPicture);
    bad = good;
    bad.extra = try testChunk(arena.allocator(), "tRNS", "\x01");
    try bad.expectError(error.CorruptPicture);
    bad.extra = try testChunk(arena.allocator(), "IEND", "");
    try bad.expectError(error.CorruptPicture);
}

test "compressed data that is damaged behind a valid checksum" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    // One stored row.
    const block = "\x01\x02\x00\xfd\xff\x00\x07";
    for ([_][]const u8{
        // Nothing, half a header, a header alone.
        "",
        "\x78",
        "\x78\x01",
        // A header that is none, another method, a dictionary nobody has.
        "\x78\x02" ++ block,
        "\x79\x18" ++ block,
        "\x78\x20" ++ block,
        // An unknown kind of block, a length that contradicts itself.
        "\x78\x01\x07",
        "\x78\x01\x01\x02\x00\x02\x00\x00\x07",
        // Half a row, a copy from before the start of the data, and then a
        // block with the other half. What follows an error does not count.
        "\x78\x01\x63\x00\xe2\xb1\x03\x00",
    }) |data| {
        const file: TestFile = .{ .width = 1, .height = 1, .depth = 8, .colour = 0, .compressed = data };
        try file.expectError(error.CorruptPicture);
    }
    const file_with_header: TestFile = .{ .width = 1, .height = 1, .depth = 8, .colour = 0, .compressed = "\x78\x01" ++ block };
    try file_with_header.expect(&.{0x070707});

    var chunks: Chunks = .{ .rest = filters_png[signature.len..] };
    var data: std.ArrayList(u8) = .empty;
    while (true) {
        const chunk = try chunks.next();
        if (chunk.is("IDAT")) try data.appendSlice(arena, chunk.data);
        if (chunk.is("IEND")) break;
    }
    var prng: std.Random.DefaultPrng = .init(1);
    const random = prng.random();
    for (0..2000) |_| {
        const damaged = try testing.allocator.dupe(u8, data.items);
        defer testing.allocator.free(damaged);
        for (0..random.intRangeAtMost(usize, 1, 3)) |_| damaged[random.uintLessThan(usize, damaged.len)] = random.int(u8);
        const file: TestFile = .{ .width = 23, .height = 22, .depth = 8, .colour = 6, .compressed = damaged };
        var file_arena: std.heap.ArenaAllocator = .init(testing.allocator);
        defer file_arena.deinit();
        var got = decode(testing.allocator, try file.build(file_arena.allocator()), .{}) catch |err| {
            try testing.expectEqual(error.CorruptPicture, err);
            continue;
        };
        got.deinit(testing.allocator);
    }
}

test "the header is judged before memory is reserved for the picture" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    var file: TestFile = .{ .width = 101, .height = 7, .depth = 8, .colour = 6, .rows = "" };
    const wide = try file.build(arena.allocator());
    try testing.expectError(error.PictureTooLarge, decode(testing.failing_allocator, wide, .{ .max_side = 100 }));
    try testing.expectError(error.PictureTooLarge, decode(testing.failing_allocator, wide, .{ .max_pixels = 706 }));

    // Within the limits, but these few bytes cannot be so many pixels. The
    // only memory it gets is that for its compressed data.
    file.width = 8000;
    file.height = 8000;
    var one_allocation: testing.FailingAllocator = .init(testing.allocator, .{ .fail_index = 1 });
    try testing.expectError(error.CorruptPicture, decode(one_allocation.allocator(), try file.build(arena.allocator()), .{}));
}

test "running out of memory" {
    try testing.checkAllAllocationFailures(testing.allocator, struct {
        fn run(gpa: std.mem.Allocator) !void {
            var got = try decode(gpa, filters_png, .{});
            got.deinit(gpa);
        }
    }.run, .{});
}
