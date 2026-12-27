//! Decode WebP files: lossy, lossless, transparent and animated ones.
//! @section API Server
//!
//! The pixels equal those of libwebp with its default settings (`dwebp`),
//! because browsers show them and vision models are trained on them.
//!
//! A lossy picture is a key frame of a VP8 video (RFC 6386): squares of 16x16
//! pixels, predicted from their neighbours and corrected, with colour at half
//! the resolution. A lossless one (RFC 9649) consists of pixels and copies of
//! earlier pixels, after transforms that make them easier to compress. The
//! transparency of a lossy picture is stored like a lossless one.
//!
//! Transparent pixels are blended over white. Of an animation, the first frame
//! is shown on its canvas. Colour profiles are ignored.
const std = @import("std");
const picture = @import("picture.zig");
const Picture = picture.Picture;
const DecodeError = picture.DecodeError;

/// Tell a WebP file from others.
/// @param bytes The file, or at least its first 12 bytes.
/// @returns Whether it is one.
pub fn isWebp(bytes: []const u8) bool {
    return bytes.len >= 12 and std.mem.eql(u8, bytes[0..4], "RIFF") and std.mem.eql(u8, bytes[8..12], "WEBP");
}

/// Decode a WebP file.
/// @param gpa Allocator for the pixels and for the memory used meanwhile.
/// @param bytes The whole file.
/// @param limits The largest size to accept.
/// @returns A picture the caller owns, upright by its EXIF orientation.
pub fn decode(gpa: std.mem.Allocator, bytes: []const u8, limits: picture.Limits) DecodeError!Picture {
    if (!isWebp(bytes)) return error.CorruptPicture;
    const chunks: Chunks = .of(bytes[12..]);
    var stored = if (chunks.ANMF) |frame|
        try decodeFrame(gpa, chunks.VP8X orelse "", frame, limits)
    else
        try decodeImage(gpa, chunks, limits);
    // Some programs put the name before it that EXIF data have in JPEG files.
    const exif = chunks.EXIF orelse "";
    const orientation = picture.exifOrientation(std.mem.cutPrefix(u8, exif, "Exif\x00\x00") orelse exif) orelse 1;
    if (orientation == 1) return stored;

    defer stored.deinit(gpa);
    const target: picture.Placement = .init(orientation, stored.width, stored.height);
    const rgb = try gpa.alloc(u8, stored.rgb.len);
    const wide = @as(usize, stored.width) * 3;
    for (0..stored.height) |y| target.put(rgb, stored.rgb[y * wide ..][0..wide], y);
    const turned = orientation > 4;
    return .{
        .width = if (turned) stored.height else stored.width,
        .height = if (turned) stored.width else stored.height,
        .rgb = rgb,
    };
}

/// The chunks that make up a picture, the first of each kind. The others are
/// for colour management, for people, or unknown.
const Chunks = struct {
    VP8X: ?[]const u8 = null,
    ANMF: ?[]const u8 = null,
    ALPH: ?[]const u8 = null,
    @"VP8 ": ?[]const u8 = null,
    VP8L: ?[]const u8 = null,
    EXIF: ?[]const u8 = null,

    /// Find them in a file or in the frame of an animation. What is cut off
    /// at the end counts as missing.
    fn of(bytes: []const u8) Chunks {
        var chunks: Chunks = .{};
        var rest = bytes;
        while (rest.len >= 8) {
            const len: usize = std.mem.readInt(u32, rest[4..8], .little);
            if (len > rest.len - 8) break;
            inline for (comptime std.meta.fieldNames(Chunks)) |name| {
                const chunk = &@field(chunks, name);
                if (chunk.* == null and std.mem.eql(u8, rest[0..4], name)) chunk.* = rest[8..][0..len];
            }
            // Behind an odd length there is a byte that does not count.
            rest = rest[@min(rest.len, 8 + len + len % 2)..];
        }
        return chunks;
    }
};

/// Decode the image of a file or of a frame.
fn decodeImage(gpa: std.mem.Allocator, chunks: Chunks, limits: picture.Limits) DecodeError!Picture {
    if (chunks.VP8L) |data| return decodeLossless(gpa, data, limits);
    return decodeLossy(gpa, chunks.@"VP8 " orelse return error.CorruptPicture, chunks.ALPH, limits);
}

/// Show the first frame of an animation on its canvas.
fn decodeFrame(gpa: std.mem.Allocator, header: []const u8, frame: []const u8, limits: picture.Limits) DecodeError!Picture {
    if (header.len < 10 or frame.len < 16) return error.CorruptPicture;
    const width = @as(u32, std.mem.readInt(u24, header[4..7], .little)) + 1;
    const height = @as(u32, std.mem.readInt(u24, header[7..10], .little)) + 1;
    try limits.check(width, height);
    const left = @as(usize, std.mem.readInt(u24, frame[0..3], .little)) * 2;
    const top = @as(usize, std.mem.readInt(u24, frame[3..6], .little)) * 2;
    var image = try decodeImage(gpa, .of(frame[16..]), limits);
    defer image.deinit(gpa);
    if (left + image.width > width or top + image.height > height) return error.CorruptPicture;

    const rgb = try gpa.alloc(u8, @as(usize, width) * height * 3);
    @memset(rgb, 255);
    const wide = @as(usize, image.width) * 3;
    for (0..image.height) |y| {
        @memcpy(rgb[((top + y) * width + left) * 3 ..][0..wide], image.rgb[y * wide ..][0..wide]);
    }
    return .{ .width = width, .height = height, .rgb = rgb };
}

/// A pixel of a lossless picture: blue, green, red and alpha.
const Pixel = @Vector(4, u8);

/// The same, with room for a sign and for sums.
const Wide = @Vector(4, i16);

const black: Pixel = .{ 0, 0, 0, 255 };

fn decodeLossless(gpa: std.mem.Allocator, data: []const u8, limits: picture.Limits) DecodeError!Picture {
    if (data.len < 5 or data[0] != 0x2f) return error.CorruptPicture;
    const header = std.mem.readInt(u32, data[1..5], .little);
    const width = (header & 0x3fff) + 1;
    const height = (header >> 14 & 0x3fff) + 1;
    // Without this bit the alpha values mean nothing, whatever they are.
    const transparent = header >> 28 & 1 == 1;
    if (header >> 29 != 0) return error.UnsupportedPictureVariant;
    try limits.check(width, height);

    const pixels = try Lossless.read(gpa, data[5..], width, height);
    defer gpa.free(pixels);
    const rgb = try gpa.alloc(u8, pixels.len * 3);
    for (pixels, 0..) |pixel, i| {
        const colour = [3]u8{ pixel[2], pixel[1], pixel[0] };
        rgb[i * 3 ..][0..3].* = if (transparent and pixel[3] != 255) picture.overWhite(colour, pixel[3]) else colour;
    }
    return .{ .width = width, .height = height, .rgb = rgb };
}

/// Read the transparency of a lossy picture, a byte per pixel.
fn readAlpha(gpa: std.mem.Allocator, data: []const u8, width: usize, height: usize) DecodeError![]u8 {
    if (data.len == 0) return error.CorruptPicture;
    const alpha = try gpa.alloc(u8, width * height);
    errdefer gpa.free(alpha);
    switch (data[0] & 3) {
        0 => {
            if (data.len - 1 < alpha.len) return error.CorruptPicture;
            @memcpy(alpha, data[1..][0..alpha.len]);
        },
        1 => {
            const pixels = try Lossless.read(gpa, data[1..], width, height);
            defer gpa.free(pixels);
            for (alpha, pixels) |*value, pixel| value.* = pixel[1];
        },
        else => return error.UnsupportedPictureVariant,
    }
    // The values may be differences from what their neighbours suggest. In the
    // first row and column there is only one of them.
    const filter = data[0] >> 2 & 3;
    if (filter != 0) for (1..alpha.len) |at| {
        const way = if (at < width) 1 else if (at % width == 0) 2 else filter;
        alpha[at] +%= switch (way) {
            1 => alpha[at - 1],
            2 => alpha[at - width],
            else => clamp(@as(i32, alpha[at - 1]) + alpha[at - width] - alpha[at - width - 1]),
        };
    };
    return alpha;
}

fn clamp(value: i32) u8 {
    return @intCast(std.math.clamp(value, 0, 255));
}

/// Reads the pixels of a lossless picture.
const Lossless = struct {
    /// Lives until all is read. It holds the codes and the small images that
    /// steer the transforms.
    arena: std.mem.Allocator,
    bits: BitReader,

    /// The format allows 65536 groups of codes, which would take hundreds of
    /// megabytes. Encoders make a few, or about a thousand at their best.
    const most_groups = 1 << 13;

    fn read(gpa: std.mem.Allocator, data: []const u8, width: usize, height: usize) DecodeError![]Pixel {
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        var self: Lossless = .{ .arena = arena.allocator(), .bits = .{ .bytes = data } };
        // Each kind comes once at most. They are undone in reverse order.
        var transforms: std.ArrayList(Transform) = .empty;
        var stored_width = width;
        while (self.bits.take(1) == 1) {
            const kind: Transform.Kind = @fromBackingInt(@intCast(self.bits.take(2)));
            for (transforms.items) |earlier| if (earlier.kind == kind) return error.CorruptPicture;
            const transform = try self.readTransform(kind, stored_width, height);
            if (kind == .palette) stored_width = squares(stored_width, transform.shift);
            try transforms.append(self.arena, transform);
        }
        const pixels = try gpa.alloc(Pixel, width * height);
        errdefer gpa.free(pixels);
        try self.readPixels(pixels[0 .. stored_width * height], stored_width, true);
        while (transforms.pop()) |transform| transform.undo(pixels[0 .. transform.width * height]);
        return pixels;
    }

    fn readTransform(self: *Lossless, kind: Transform.Kind, width: usize, height: usize) DecodeError!Transform {
        var transform: Transform = .{ .kind = kind, .width = width };
        switch (kind) {
            .prediction, .colour => {
                transform.shift = @intCast(self.bits.take(3) + 2);
                transform.data = try self.readImage(squares(width, transform.shift), squares(height, transform.shift));
            },
            .green => {},
            .palette => {
                const size = self.bits.take(8) + 1;
                // An index beyond the palette is a transparent pixel.
                const colours = try self.arena.alloc(Pixel, 256);
                @memset(colours, @splat(0));
                try self.readPixels(colours[0..size], size, false);
                for (colours[1..size], colours[0 .. size - 1]) |*colour, before| colour.* +%= before;
                transform.data = colours;
                // With so few colours, a pixel holds several indices.
                transform.shift = if (size > 16) 0 else if (size > 4) 1 else if (size > 2) 2 else 3;
            },
        }
        return transform;
    }

    /// Read a small image that has no transforms of its own.
    fn readImage(self: *Lossless, width: usize, height: usize) DecodeError![]Pixel {
        const pixels = try self.arena.alloc(Pixel, width * height);
        try self.readPixels(pixels, width, false);
        return pixels;
    }

    /// Read all pixels of an image. Only the main one can have several groups
    /// of codes, for different squares of it.
    fn readPixels(self: *Lossless, out: []Pixel, width: usize, main: bool) DecodeError!void {
        const bits = &self.bits;
        // Colours that were seen lately, each at a place that follows from
        // its value.
        var recent: [1 << 11]Pixel = @splat(@splat(0));
        var recent_bits: u5 = 0;
        if (bits.take(1) == 1) {
            recent_bits = @intCast(bits.take(4));
            if (recent_bits < 1 or recent_bits > 11) return error.CorruptPicture;
        }
        const recent_len = if (recent_bits == 0) 0 else @as(usize, 1) << recent_bits;

        var map: []const Pixel = &.{black};
        var shift: u5 = 31;
        var count: usize = 1;
        if (main and bits.take(1) == 1) {
            shift = @intCast(bits.take(3) + 2);
            map = try self.readImage(squares(width, shift), squares(out.len / width, shift));
            for (map) |pixel| count = @max(count, groupOf(pixel) + 1);
            if (count > most_groups) return error.UnsupportedPictureVariant;
        }
        const groups = try self.arena.alloc([5]PrefixCode, count);
        for (groups) |*group| {
            for (group, [5]usize{ 256 + 24 + recent_len, 256, 256, 256, 40 }) |*code, symbols| code.* = try self.readCode(symbols);
        }

        var at: usize = 0;
        while (at < out.len) {
            const codes = &groups[groupOf(map[squareOf(at, width, shift)])];
            const symbol = bits.symbol(&codes[0]);
            var len: usize = 1;
            if (symbol < 256) {
                const red = bits.symbol(&codes[1]);
                const blue = bits.symbol(&codes[2]);
                const alpha = bits.symbol(&codes[3]);
                out[at] = .{ @truncate(blue), @truncate(symbol), @truncate(red), @truncate(alpha) };
            } else if (symbol < 256 + 24) {
                len = bits.number(symbol - 256);
                const distance = distanceOf(bits.number(bits.symbol(&codes[4])), width);
                if (distance > at or len > out.len - at) return error.CorruptPicture;
                // The pixels may be among those that are copied.
                for (out[at..][0..len], out[at - distance ..][0..len]) |*to, from| to.* = from;
            } else {
                out[at] = recent[symbol - (256 + 24)];
            }
            if (bits.count < 0) return error.CorruptPicture;
            if (recent_len != 0) for (out[at..][0..len]) |pixel| {
                recent[@as(u32, @bitCast(pixel)) *% 0x1e35a7bd >> @intCast(32 - @as(u6, recent_bits))] = pixel;
            };
            at += len;
        }
    }

    fn groupOf(pixel: Pixel) usize {
        return @as(usize, pixel[2]) << 8 | pixel[1];
    }

    /// Read a prefix code: how many bits each of its symbols takes.
    fn readCode(self: *Lossless, symbols: usize) DecodeError!PrefixCode {
        const bits = &self.bits;
        var lengths: [256 + 24 + (1 << 11)]u8 = @splat(0);
        if (bits.take(1) == 1) {
            // One or two symbols, written out.
            const two = bits.take(1) == 1;
            lengths[bits.take(if (bits.take(1) == 1) 8 else 1)] = 1;
            if (two) lengths[bits.take(8)] = 1;
            return .init(self.arena, lengths[0..symbols]);
        }
        // The lengths have a prefix code, too, and its lengths come first.
        var lengths_lengths: [19]u8 = @splat(0);
        const order = [19]u8{ 17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
        for (order[0 .. bits.take(4) + 4]) |symbol| lengths_lengths[symbol] = @intCast(bits.take(3));
        const code: PrefixCode = try .init(self.arena, &lengths_lengths);
        var left = symbols;
        if (bits.take(1) == 1) left = bits.take(@intCast(bits.take(3) * 2 + 2)) + 2;
        var at: usize = 0;
        var last: u8 = 8;
        while (at < symbols and left > 0) : (left -= 1) {
            const symbol: u8 = @intCast(bits.symbol(&code));
            const len, const times = switch (symbol) {
                // The last length that was not 0, or zeros, several times.
                16 => .{ last, bits.take(2) + 3 },
                17 => .{ 0, bits.take(3) + 3 },
                18 => .{ 0, bits.take(7) + 11 },
                else => .{ symbol, 1 },
            };
            if (times > symbols - at) return error.CorruptPicture;
            @memset(lengths[at..][0..times], len);
            at += times;
            if (len != 0) last = len;
        }
        return .init(self.arena, lengths[0..symbols]);
    }
};

/// How many squares of `1 << shift` pixels it takes for `len` pixels.
fn squares(len: usize, shift: u5) usize {
    return (len + (@as(usize, 1) << shift) - 1) >> shift;
}

/// Which of these squares a pixel is in, if they are counted row by row.
fn squareOf(at: usize, width: usize, shift: u5) usize {
    return (at / width >> shift) * squares(width, shift) + (at % width >> shift);
}

/// How far back a copy starts. Most codes say it directly; the first 120 stand
/// for the nearest pixels, given as columns to the left and rows up.
fn distanceOf(code: usize, width: usize) usize {
    const near = [120][2]i8{
        .{ 0, 1 },  .{ 1, 0 },  .{ 1, 1 },  .{ -1, 1 }, .{ 0, 2 },  .{ 2, 0 },  .{ 1, 2 },  .{ -1, 2 }, .{ 2, 1 },  .{ -2, 1 }, .{ 2, 2 }, .{ -2, 2 },
        .{ 0, 3 },  .{ 3, 0 },  .{ 1, 3 },  .{ -1, 3 }, .{ 3, 1 },  .{ -3, 1 }, .{ 2, 3 },  .{ -2, 3 }, .{ 3, 2 },  .{ -3, 2 }, .{ 0, 4 }, .{ 4, 0 },
        .{ 1, 4 },  .{ -1, 4 }, .{ 4, 1 },  .{ -4, 1 }, .{ 3, 3 },  .{ -3, 3 }, .{ 2, 4 },  .{ -2, 4 }, .{ 4, 2 },  .{ -4, 2 }, .{ 0, 5 }, .{ 3, 4 },
        .{ -3, 4 }, .{ 4, 3 },  .{ -4, 3 }, .{ 5, 0 },  .{ 1, 5 },  .{ -1, 5 }, .{ 5, 1 },  .{ -5, 1 }, .{ 2, 5 },  .{ -2, 5 }, .{ 5, 2 }, .{ -5, 2 },
        .{ 4, 4 },  .{ -4, 4 }, .{ 3, 5 },  .{ -3, 5 }, .{ 5, 3 },  .{ -5, 3 }, .{ 0, 6 },  .{ 6, 0 },  .{ 1, 6 },  .{ -1, 6 }, .{ 6, 1 }, .{ -6, 1 },
        .{ 2, 6 },  .{ -2, 6 }, .{ 6, 2 },  .{ -6, 2 }, .{ 4, 5 },  .{ -4, 5 }, .{ 5, 4 },  .{ -5, 4 }, .{ 3, 6 },  .{ -3, 6 }, .{ 6, 3 }, .{ -6, 3 },
        .{ 0, 7 },  .{ 7, 0 },  .{ 1, 7 },  .{ -1, 7 }, .{ 5, 5 },  .{ -5, 5 }, .{ 7, 1 },  .{ -7, 1 }, .{ 4, 6 },  .{ -4, 6 }, .{ 6, 4 }, .{ -6, 4 },
        .{ 2, 7 },  .{ -2, 7 }, .{ 7, 2 },  .{ -7, 2 }, .{ 3, 7 },  .{ -3, 7 }, .{ 7, 3 },  .{ -7, 3 }, .{ 5, 6 },  .{ -5, 6 }, .{ 6, 5 }, .{ -6, 5 },
        .{ 8, 0 },  .{ 4, 7 },  .{ -4, 7 }, .{ 7, 4 },  .{ -7, 4 }, .{ 8, 1 },  .{ 8, 2 },  .{ 6, 6 },  .{ -6, 6 }, .{ 8, 3 },  .{ 5, 7 }, .{ -5, 7 },
        .{ 7, 5 },  .{ -7, 5 }, .{ 8, 4 },  .{ 6, 7 },  .{ -6, 7 }, .{ 7, 6 },  .{ -7, 6 }, .{ 8, 5 },  .{ 7, 7 },  .{ -7, 7 }, .{ 8, 6 }, .{ 8, 7 },
    };
    if (code > near.len) return code - near.len;
    const x, const y = near[code - 1];
    return @intCast(@max(1, @as(isize, y) * @as(isize, @intCast(width)) + x));
}

/// Reads numbers whose lowest bits come first.
const BitReader = struct {
    bytes: []const u8,
    at: usize = 0,
    /// The bits loaded and not used yet, the next one lowest; zeros follow.
    window: u64 = 0,
    /// How many there are. Behind the end of the data the reader delivers
    /// zeros and this drops below 0.
    count: i32 = 0,

    /// Load bytes until there are at least 32 bits, or the data ends.
    fn refill(self: *BitReader) void {
        if (self.count < 32) while (self.count <= 56 and self.at < self.bytes.len) : (self.at += 1) {
            self.window |= @as(u64, self.bytes[self.at]) << @intCast(self.count);
            self.count += 8;
        };
    }

    fn take(self: *BitReader, n: u5) u32 {
        self.refill();
        defer self.window >>= n;
        self.count -= n;
        return @intCast(self.window & (@as(u64, 1) << n) - 1);
    }

    /// A length or a distance. The code stands for a range of numbers, and
    /// further bits for one of them.
    fn number(self: *BitReader, code: u32) usize {
        if (code < 4) return code + 1;
        const extra: u5 = @intCast((code - 2) >> 1);
        return ((2 + (code & 1)) << extra) + self.take(extra) + 1;
    }

    fn symbol(self: *BitReader, code: *const PrefixCode) u32 {
        self.refill();
        var entry = code.short[self.window & 255];
        if (entry.bits > 8) entry = code.find(@bitReverse(@as(u16, @truncate(self.window))));
        self.window >>= entry.bits;
        self.count -= entry.bits;
        return entry.symbol;
    }
};

/// A code in which frequent symbols take fewer bits than others.
const PrefixCode = struct {
    /// What the next 8 bits of the data stand for. If they are only the start
    /// of a code, the entry has more bits.
    short: [256]Entry = undefined,
    /// All symbols in the order of their codes.
    symbols: []const u16,
    /// Where the codes of each length end, if all are extended to 16 bits.
    ends: [16]u32 = @splat(0),
    /// The place of the symbol for a code of each length, minus the code.
    offsets: [16]u32 = @splat(0),

    const Entry = struct { symbol: u16, bits: u4 };

    /// Make the code from the length that each symbol has, 0 for those that
    /// do not occur.
    fn init(arena: std.mem.Allocator, lengths: []const u8) DecodeError!PrefixCode {
        var counts: [16]u32 = @splat(0);
        for (lengths) |len| counts[len] += 1;
        const symbols = try arena.alloc(u16, lengths.len - counts[0]);
        var self: PrefixCode = .{ .symbols = symbols };
        // Codes are handed out in ascending order, the short ones first.
        var places: [16]u32 = undefined;
        var place: u32 = 0;
        var code: u32 = 0;
        for (1..16) |len| {
            places[len] = place;
            self.offsets[len] = place -% code;
            place += counts[len];
            code += counts[len];
            self.ends[len] = code << @intCast(16 - len);
            code *= 2;
        }
        for (lengths, 0..) |len, symbol| if (len != 0) {
            symbols[places[len]] = @intCast(symbol);
            places[len] += 1;
        };
        if (symbols.len == 1) {
            // The only symbol takes no bits at all.
            self.short = @splat(.{ .symbol = symbols[0], .bits = 0 });
            return self;
        }
        // Whatever the bits are, there must be one code for them.
        if (code != 1 << 16) return error.CorruptPicture;
        for (&self.short, 0..) |*entry, bits| entry.* = self.find(@bitReverse(@as(u16, @intCast(bits))));
        return self;
    }

    /// Find the code that these bits start with, the first one highest.
    fn find(self: *const PrefixCode, bits: u16) Entry {
        var len: u4 = 1;
        while (bits >= self.ends[len]) len += 1;
        return .{ .symbol = self.symbols[(bits >> @intCast(16 - @as(u5, len))) +% self.offsets[len]], .bits = len };
    }
};

/// What an encoder did to the pixels so that they compress better.
const Transform = struct {
    kind: Kind,
    /// Pixels per row once it is undone.
    width: usize,
    /// The side of the squares that share a pixel of `data`, or how many
    /// indices share a pixel, as a power of 2.
    shift: u5 = 0,
    data: []const Pixel = &.{},

    const Kind = enum(u2) { prediction, colour, green, palette };

    fn undo(self: Transform, pixels: []Pixel) void {
        switch (self.kind) {
            .prediction => self.undoPrediction(pixels),
            .colour => self.undoColour(pixels),
            .green => for (pixels) |*pixel| {
                pixel.* +%= Pixel{ pixel.*[1], 0, pixel.*[1], 0 };
            },
            .palette => self.undoPalette(pixels),
        }
    }

    /// The pixels are differences from a prediction. The green value of a
    /// pixel in `data` names the way to predict a square.
    fn undoPrediction(self: Transform, pixels: []Pixel) void {
        const width = self.width;
        pixels[0] +%= black;
        for (1..width) |at| pixels[at] +%= pixels[at - 1];
        for (width..pixels.len) |at| {
            const way = if (at % width == 0) 2 else self.data[squareOf(at, width, self.shift)][1] & 15;
            // In the last column, the pixel above and to the right is the
            // first one of the same row.
            pixels[at] +%= predict(way, pixels[at - 1], pixels[at - width -| 1], pixels[at - width], pixels[at - width + 1]);
        }
    }

    /// Red and blue were made smaller by what other colours suggest. For each
    /// square, `data` has the factors.
    fn undoColour(self: Transform, pixels: []Pixel) void {
        for (pixels, 0..) |*pixel, at| {
            const factors = self.data[squareOf(at, self.width, self.shift)];
            const blue, const green, const red, const alpha = @as([4]u8, pixel.*);
            const new_red = red +% share(factors[0], green);
            pixel.* = .{ blue +% share(factors[1], green) +% share(factors[2], new_red), green, new_red, alpha };
        }
    }

    /// Both are signed, and the factor has 5 bits behind the point.
    fn share(factor: u8, colour: u8) u8 {
        const product = @as(i32, @as(i8, @bitCast(factor))) * @as(i8, @bitCast(colour));
        return @bitCast(@as(i8, @truncate(product >> 5)));
    }

    /// The green value of a pixel has the indices of one or several pixels in
    /// the palette. From the end on, none is overwritten before it is read.
    fn undoPalette(self: Transform, pixels: []Pixel) void {
        const stored_width = squares(self.width, self.shift);
        const bits = @as(usize, 8) >> self.shift;
        var at = pixels.len;
        while (at > 0) {
            at -= 1;
            const x = at % self.width;
            const indices: usize = pixels[at / self.width * stored_width + (x >> self.shift)][1];
            const place = x & (@as(usize, 1) << self.shift) - 1;
            pixels[at] = self.data[indices >> @intCast(place * bits) & (@as(usize, 1) << @intCast(bits)) - 1];
        }
    }
};

/// Predict a pixel from the one to its left and three above it.
fn predict(way: u8, left: Pixel, corner: Pixel, above: Pixel, right: Pixel) Pixel {
    switch (way) {
        1 => return left,
        2 => return above,
        3 => return right,
        4 => return corner,
        5 => return average(average(left, right), above),
        6 => return average(left, corner),
        7 => return average(left, above),
        8 => return average(corner, above),
        9 => return average(above, right),
        10 => return average(average(left, corner), average(above, right)),
        11 => {
            // Whichever is closer to left + above - corner.
            const to_left = @reduce(.Add, @as(Wide, @intCast(@abs(@as(Wide, above) - corner))));
            const to_above = @reduce(.Add, @as(Wide, @intCast(@abs(@as(Wide, left) - corner))));
            return if (to_left < to_above) left else above;
        },
        12 => return clampAll(@as(Wide, left) + above - corner),
        13 => {
            const middle: Wide = average(left, above);
            return clampAll(middle + @divTrunc(middle - corner, @as(Wide, @splat(2))));
        },
        else => return black,
    }
}

fn average(a: Pixel, b: Pixel) Pixel {
    return (a & b) + ((a ^ b) >> @splat(1));
}

fn clampAll(values: Wide) Pixel {
    return @intCast(std.math.clamp(values, @as(Wide, @splat(0)), @as(Wide, @splat(255))));
}

fn decodeLossy(gpa: std.mem.Allocator, data: []const u8, alpha: ?[]const u8, limits: picture.Limits) DecodeError!Picture {
    if (data.len < 10 or !std.mem.eql(u8, data[3..6], "\x9d\x01\x2a")) return error.CorruptPicture;
    const tag = std.mem.readInt(u24, data[0..3], .little);
    // It must be a key frame, and one to be shown.
    if (tag & 0x11 != 0x10) return error.CorruptPicture;
    if (tag >> 1 & 7 > 3) return error.UnsupportedPictureVariant;
    // Decoders ignore the upper two bits, which ask for a larger picture.
    const width = std.mem.readInt(u16, data[6..8], .little) & 0x3fff;
    const height = std.mem.readInt(u16, data[8..10], .little) & 0x3fff;
    if (width == 0 or height == 0) return error.CorruptPicture;
    try limits.check(width, height);
    const columns = squares(width, 4);
    const rows = squares(height, 4);
    const len = tag >> 5;
    // How a macroblock is predicted takes more than a bit.
    if (len > data.len - 10 or len * 8 < columns * rows) return error.CorruptPicture;

    const opacity = if (alpha) |values| try readAlpha(gpa, values, width, height) else null;
    defer if (opacity) |values| gpa.free(values);
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var frame: KeyFrame = try .init(arena.allocator(), columns, rows, data[10..][0..len], data[10 + len ..]);
    try frame.readMacroblocks(arena.allocator());
    frame.smooth();
    return .{ .width = width, .height = height, .rgb = try frame.render(gpa, width, height, opacity) };
}

/// A key frame of a VP8 video, which is what a lossy picture is.
const KeyFrame = struct {
    /// Macroblocks, the squares of 16x16 pixels, across and down.
    columns: usize,
    rows: usize,
    /// Brightness, and two planes of colour at half its resolution.
    planes: [3]Plane,
    /// What was read of each macroblock and matters once all are there.
    edges: []Edges,
    /// How the macroblocks are predicted.
    modes: BoolReader,
    /// Their coefficients. The rows of macroblocks take turns with the parts.
    parts: []BoolReader = &.{},

    segments: [4]Segment = undefined,
    /// How likely a macroblock belongs to one or the other, if there are any.
    segment_odds: ?[3]u8 = null,
    /// How likely it has coefficients, if those without are marked.
    skip_odds: ?u8 = null,
    token_odds: [4][8][3][11]u8 = default_token_odds,
    /// The simple kind of smoothing.
    simple: bool = false,
    sharpness: u5 = 0,

    /// Parts of the picture can have settings of their own.
    const Segment = struct {
        /// What the coefficients are multiplied by, the first of a block and
        /// the others: for brightness, for the averages of its blocks and for
        /// colour.
        luma: [2]i32,
        averages: [2]i32,
        colour: [2]i32,
        /// How much to smooth the edges: of macroblocks that were predicted
        /// as a whole, and of others.
        levels: [2]u6,
    };

    const Edges = struct {
        level: u6,
        /// Whether to smooth the edges between the blocks inside, too.
        inner: bool,
    };

    fn init(arena: std.mem.Allocator, columns: usize, rows: usize, header: []const u8, rest: []const u8) DecodeError!KeyFrame {
        var self: KeyFrame = .{
            .columns = columns,
            .rows = rows,
            .planes = .{ try .init(arena, columns, rows, 16), try .init(arena, columns, rows, 8), try .init(arena, columns, rows, 8) },
            .edges = try arena.alloc(Edges, columns * rows),
            .modes = .{ .bytes = header },
        };
        self.parts = try arena.alloc(BoolReader, self.readHeader());
        // The lengths of all parts but the last come before the first.
        const table = (self.parts.len - 1) * 3;
        if (table > rest.len) return error.CorruptPicture;
        var data = rest[table..];
        for (self.parts, 0..) |*part, i| {
            const len = if (i * 3 == table) data.len else std.mem.readInt(u24, rest[i * 3 ..][0..3], .little);
            if (len > data.len) return error.CorruptPicture;
            part.* = .{ .bytes = data[0..len] };
            data = data[len..];
        }
        return self;
    }

    /// Read the settings.
    /// @returns How many parts the coefficients are in.
    fn readHeader(self: *KeyFrame) usize {
        const bits = &self.modes;
        // The kind of colours, and a promise about their range.
        _ = bits.number(2);
        const segmented = bits.flag();
        // Whether the settings of a segment replace the common ones or are
        // added to them. Without any, libwebp uses zeros.
        var absolute = segmented;
        var quantizers: [4]i32 = @splat(0);
        var levels: [4]i32 = @splat(0);
        if (segmented) {
            const mapped = bits.flag();
            if (bits.flag()) {
                absolute = bits.flag();
                for (&quantizers) |*value| value.* = bits.signed(7);
                for (&levels) |*value| value.* = bits.signed(6);
            }
            if (mapped) {
                self.segment_odds = @splat(255);
                for (&self.segment_odds.?) |*odds| if (bits.flag()) {
                    odds.* = @intCast(bits.number(8));
                };
            }
        }
        self.simple = bits.flag();
        const level = bits.number(6);
        self.sharpness = @intCast(bits.number(3));
        // The first of these is for key frames, the fifth for macroblocks that
        // are not predicted as a whole.
        var level_deltas: [8]i32 = @splat(0);
        if (bits.flag() and bits.flag()) for (&level_deltas) |*delta| {
            delta.* = bits.signed(6);
        };
        const part_count = @as(usize, 1) << @intCast(bits.number(2));

        const base = bits.number(7);
        var deltas: [5]i32 = undefined;
        for (&deltas) |*delta| delta.* = bits.signed(4);
        for (&self.segments, quantizers, levels) |*segment, quantizer, own_level| {
            const q = if (absolute) quantizer else base + quantizer;
            const strength = (if (absolute) own_level else level + own_level) + level_deltas[0];
            segment.* = .{
                .luma = .{ stepAt(&dc_steps, q + deltas[0]), stepAt(&ac_steps, q) },
                .averages = .{ 2 * stepAt(&dc_steps, q + deltas[1]), @max(8, @divTrunc(stepAt(&ac_steps, q + deltas[2]) * 155, 100)) },
                .colour = .{ @min(132, stepAt(&dc_steps, q + deltas[3])), stepAt(&ac_steps, q + deltas[4]) },
                .levels = if (level == 0) .{ 0, 0 } else .{ clampLevel(strength), clampLevel(strength + level_deltas[4]) },
            };
        }
        // Whether later frames are to use the same odds.
        _ = bits.flag();
        const token_odds: *[4 * 8 * 3 * 11]u8 = @ptrCast(&self.token_odds);
        for (token_odds, token_odds_change) |*odds, change| if (bits.read(change)) {
            odds.* = @intCast(bits.number(8));
        };
        if (bits.flag()) self.skip_odds = @intCast(bits.number(8));
        return part_count;
    }

    fn stepAt(steps: *const [128]u16, index: i32) i32 {
        return steps[@intCast(std.math.clamp(index, 0, 127))];
    }

    fn clampLevel(level: i32) u6 {
        return @intCast(std.math.clamp(level, 0, 63));
    }

    /// Read and predict everything. What is seen in the end is smoothed, but
    /// the prediction starts from what was there before.
    fn readMacroblocks(self: *KeyFrame, arena: std.mem.Allocator) DecodeError!void {
        const above = try arena.alloc(Neighbour, self.columns);
        @memset(above, .{});
        for (0..self.rows) |row| {
            const tokens = &self.parts[row % self.parts.len];
            var left: Neighbour = .{};
            for (above, 0..) |*up, column| {
                const segment = self.readSegment();
                const skipped = if (self.skip_odds) |odds| self.modes.read(odds) else false;
                const modes: Modes = .read(&self.modes, up, &left);
                const whole = modes.luma != null;
                var blocks: [24]Block = @splat(.{});
                if (skipped) {
                    // Without averages, their last neighbours still count.
                    const len: usize = if (whole) 9 else 8;
                    @memset(up.filled[0..len], false);
                    @memset(left.filled[0..len], false);
                } else {
                    self.readBlocks(tokens, segment, whole, &blocks, &up.filled, &left.filled);
                }
                if (self.modes.count < 0 or tokens.count < 0) return error.CorruptPicture;
                self.show(column, row, &modes, &blocks);

                var inner = !whole;
                for (&blocks) |*block| inner = inner or !block.isEmpty();
                self.edges[row * self.columns + column] = .{ .level = segment.levels[@intFromBool(!whole)], .inner = inner };
            }
        }
    }

    /// Read which settings a macroblock has.
    fn readSegment(self: *KeyFrame) *const Segment {
        const odds = self.segment_odds orelse return &self.segments[0];
        const upper: usize = @intFromBool(self.modes.read(odds[0]));
        return &self.segments[upper * 2 + @intFromBool(self.modes.read(odds[1 + upper]))];
    }

    /// Read the coefficients of a macroblock. If it was predicted as a whole,
    /// the averages of its 16 blocks of brightness are a block, too.
    fn readBlocks(self: *const KeyFrame, tokens: *BoolReader, segment: *const Segment, whole: bool, blocks: *[24]Block, up: *[9]bool, left: *[9]bool) void {
        if (whole) {
            var averages: Block = .{};
            averages.read(tokens, &self.token_odds[1], &up[8], &left[8], 0, segment.averages);
            for (blocks[0..16], untransform(averages.values, averagesStep)) |*block, sum| {
                block.values[0] = @as(i16, @truncate((sum + 3) >> 3));
            }
        }
        for (blocks[0..16], 0..) |*block, i| {
            block.read(tokens, &self.token_odds[if (whole) 0 else 3], &up[i % 4], &left[i / 4], @intFromBool(whole), segment.luma);
        }
        for (blocks[16..], 0..) |*block, i| {
            const plane = 4 + i / 4 * 2;
            block.read(tokens, &self.token_odds[2], &up[plane + i % 2], &left[plane + i / 2 % 2], 0, segment.colour);
        }
    }

    /// Predict a macroblock, and correct what the prediction got wrong.
    fn show(self: *const KeyFrame, column: usize, row: usize, modes: *const Modes, blocks: *const [24]Block) void {
        const luma = self.planes[0];
        const start = luma.at(column, row);
        if (modes.luma) |mode| luma.predictWhole(column, row, mode);
        // The blocks at the right side continue the row above the macroblock,
        // because what is next to them comes later.
        const corner = start - luma.stride + 16;
        const right: [4]u8 = if (column + 1 < self.columns) luma.samples[corner..][0..4].* else @splat(luma.samples[corner - 1]);
        for (blocks[0..16], modes.blocks, 0..) |*block, mode, i| {
            const at = start + i / 4 * 4 * luma.stride + i % 4 * 4;
            if (modes.luma == null) luma.predictBlock(at, mode, if (i % 4 == 3) right else luma.samples[at - luma.stride + 4 ..][0..4].*);
            block.addTo(luma, at);
        }
        for (self.planes[1..], 0..) |plane, p| {
            plane.predictWhole(column, row, modes.colour);
            const at = plane.at(column, row);
            for (blocks[16 + p * 4 ..][0..4], 0..) |*block, i| block.addTo(plane, at + i / 2 * 4 * plane.stride + i % 2 * 4);
        }
    }

    /// Smooth the edges between macroblocks and between blocks. The result of
    /// one is what the next one starts from, so the order matters.
    fn smooth(self: *const KeyFrame) void {
        for (self.edges, 0..) |edges, i| {
            if (edges.level == 0) continue;
            var inside: u8 = edges.level;
            if (self.sharpness > 0) inside = @min(inside >> if (self.sharpness > 4) 2 else 1, 9 - self.sharpness);
            inside = @max(inside, 1);
            const inner: Smoothing = .{
                .limit = 2 * @as(u8, edges.level) + inside,
                .inside = if (self.simple) null else inside,
                .busy = if (edges.level >= 40) 2 else if (edges.level >= 15) 1 else 0,
                .wide = false,
            };
            var outer = inner;
            outer.limit += 4;
            outer.wide = true;
            for (self.planes[0..if (self.simple) 1 else 3]) |plane| {
                const at = plane.at(i % self.columns, i / self.columns);
                // Going across, there is an edge if there is a macroblock to
                // the left; going down, if there is one above.
                for ([2]usize{ 1, plane.stride }, [2]usize{ plane.stride, 1 }, [2]bool{ i % self.columns > 0, i >= self.columns }) |across, along, has_outer| {
                    if (has_outer) outer.apply(plane.samples, at, across, along, plane.size);
                    if (edges.inner) for (1..plane.size / 4) |k| {
                        inner.apply(plane.samples, at + k * 4 * across, across, along, plane.size);
                    };
                }
            }
        }
    }

    /// Put the picture together from its planes.
    fn render(self: *const KeyFrame, gpa: std.mem.Allocator, width: usize, height: usize, opacity: ?[]const u8) DecodeError![]u8 {
        const rgb = try gpa.alloc(u8, width * height * 3);
        const last_x = (width - 1) / 2;
        const last_y = (height - 1) / 2;
        for (0..height) |y| {
            const luma = self.planes[0].rowAt(y);
            // The nearest rows of colour samples, the closer one first.
            const other_y = if (y % 2 == 0) y / 2 -| 1 else @min(y / 2 + 1, last_y);
            const u = [2][]const u8{ self.planes[1].rowAt(y / 2), self.planes[1].rowAt(other_y) };
            const v = [2][]const u8{ self.planes[2].rowAt(y / 2), self.planes[2].rowAt(other_y) };
            for (luma[0..width], 0..) |light, x| {
                const other_x = if (x % 2 == 0) x / 2 -| 1 else @min(x / 2 + 1, last_x);
                const colour = toRgb(light, between(u, x / 2, other_x), between(v, x / 2, other_x));
                const at = y * width + x;
                rgb[at * 3 ..][0..3].* = if (opacity) |values| picture.overWhite(colour, values[at]) else colour;
            }
        }
        return rgb;
    }

    /// A colour between four samples: nine parts of the nearest, three of the
    /// next ones across and down and one of the last, rounded twice.
    fn between(rows: [2][]const u8, near: usize, other: usize) i32 {
        const nearest: i32 = rows[0][near];
        const sides = @as(i32, rows[0][other]) + rows[1][near];
        return (nearest + ((nearest + rows[1][other] + 3 * sides + 8) >> 3)) >> 1;
    }

    /// The weights are those of BT.601 for samples from 16 to 235, as libwebp
    /// rounds them.
    fn toRgb(y: i32, u: i32, v: i32) [3]u8 {
        const light = y * 19077 >> 8;
        return .{
            clamp((light + (v * 26149 >> 8) - 14234) >> 6),
            clamp((light - (u * 6419 >> 8) - (v * 13320 >> 8) + 8708) >> 6),
            clamp((light + (u * 33050 >> 8) - 17685) >> 6),
        };
    }
};

/// What a macroblock leaves for the next one and for the one below.
const Neighbour = struct {
    /// How the four blocks at the edge were predicted.
    modes: [4]Mode = @splat(.average),
    /// Whether the blocks at the edge had coefficients: four of brightness,
    /// two of each colour and the one with the averages.
    filled: [9]bool = @splat(false),
};

/// How samples follow from those above and to the left.
const Mode = enum(u4) {
    average,
    /// What is above plus what is on the left, minus what is in the corner.
    gradient,
    /// From here on, the samples along the edge are continued in a direction.
    vertical,
    horizontal,
    down_left,
    down_right,
    vertical_right,
    vertical_left,
    horizontal_down,
    horizontal_up,

    /// Where the 16 samples of a block come from, for the modes with a
    /// direction. The edge runs from the lower left to the upper right. Every
    /// odd number stands for a sample there, smoothed with the ones next to
    /// it, and every even number for the average of two.
    const paths = [_][16]u8{
        .{ 11, 13, 15, 17, 11, 13, 15, 17, 11, 13, 15, 17, 11, 13, 15, 17 },
        .{ 7, 7, 7, 7, 5, 5, 5, 5, 3, 3, 3, 3, 1, 1, 1, 1 },
        .{ 13, 15, 17, 19, 15, 17, 19, 21, 17, 19, 21, 23, 19, 21, 23, 25 },
        .{ 9, 11, 13, 15, 7, 9, 11, 13, 5, 7, 9, 11, 3, 5, 7, 9 },
        .{ 10, 12, 14, 16, 9, 11, 13, 15, 7, 10, 12, 14, 5, 9, 11, 13 },
        .{ 12, 14, 16, 18, 13, 15, 17, 19, 14, 16, 18, 21, 15, 17, 19, 23 },
        .{ 8, 9, 11, 13, 6, 7, 8, 9, 4, 5, 6, 7, 2, 3, 4, 5 },
        .{ 6, 5, 4, 3, 4, 3, 2, 1, 2, 1, 0, 0, 0, 0, 0, 0 },
    };
};

/// How a macroblock is predicted.
const Modes = struct {
    /// Null if each of its blocks has a mode of its own.
    luma: ?Mode,
    blocks: [16]Mode = undefined,
    colour: Mode = undefined,

    fn read(bits: *BoolReader, up: *Neighbour, left: *Neighbour) Modes {
        var self: Modes = .{ .luma = readLuma(bits) };
        if (self.luma) |mode| {
            up.modes = @splat(mode);
            left.modes = @splat(mode);
        } else for (&self.blocks, 0..) |*mode, i| {
            const above = &up.modes[i % 4];
            const before = &left.modes[i / 4];
            mode.* = readBlock(bits, &block_mode_odds[@backingInt(above.*)][@backingInt(before.*)]);
            above.* = mode.*;
            before.* = mode.*;
        }
        self.colour = if (!bits.read(142)) .average else if (!bits.read(114)) .vertical else if (!bits.read(183)) .horizontal else .gradient;
        return self;
    }

    fn readLuma(bits: *BoolReader) ?Mode {
        if (!bits.read(145)) return null;
        if (!bits.read(156)) return if (bits.read(163)) .vertical else .average;
        return if (bits.read(128)) .gradient else .horizontal;
    }

    fn readBlock(bits: *BoolReader, odds: *const [9]u8) Mode {
        if (!bits.read(odds[0])) return .average;
        if (!bits.read(odds[1])) return .gradient;
        if (!bits.read(odds[2])) return .vertical;
        if (!bits.read(odds[3])) {
            if (!bits.read(odds[4])) return .horizontal;
            return if (bits.read(odds[5])) .vertical_right else .down_right;
        }
        if (!bits.read(odds[6])) return .down_left;
        if (!bits.read(odds[7])) return .vertical_left;
        return if (bits.read(odds[8])) .horizontal_up else .horizontal_down;
    }
};

/// The samples of a colour channel, with a row above them and a column to
/// their left that stand for what is outside of the picture.
const Plane = struct {
    samples: []u8,
    stride: usize,
    /// The side of a macroblock.
    size: usize,

    fn init(arena: std.mem.Allocator, columns: usize, rows: usize, size: usize) DecodeError!Plane {
        const stride = columns * size + 1;
        const samples = try arena.alloc(u8, stride * (rows * size + 1));
        @memset(samples[0..stride], 127);
        for (1..rows * size + 1) |y| samples[y * stride] = 129;
        return .{ .samples = samples, .stride = stride, .size = size };
    }

    /// Where a macroblock starts.
    fn at(self: Plane, column: usize, row: usize) usize {
        return (row * self.size + 1) * self.stride + column * self.size + 1;
    }

    fn rowAt(self: Plane, y: usize) []const u8 {
        return self.samples[(y + 1) * self.stride + 1 ..][0 .. self.stride - 1];
    }

    /// Predict the brightness or a colour of a whole macroblock.
    fn predictWhole(self: Plane, column: usize, row: usize, mode: Mode) void {
        const start = self.at(column, row);
        const above = self.samples[start - self.stride ..][0..self.size];
        // The average is that of the samples inside of the picture.
        var sum: usize = 0;
        var count: usize = 0;
        if (row > 0) {
            for (above) |sample| sum += sample;
            count += self.size;
        }
        if (column > 0) {
            for (0..self.size) |y| sum += self.samples[start + y * self.stride - 1];
            count += self.size;
        }
        const flat: u8 = if (count == 0) 128 else @intCast((sum + count / 2) / count);
        for (0..self.size) |y| {
            const line = self.samples[start + y * self.stride - 1 ..][0 .. self.size + 1];
            switch (mode) {
                .average => @memset(line[1..], flat),
                .vertical => @memcpy(line[1..], above),
                .horizontal => @memset(line[1..], line[0]),
                .gradient => continueLine(line, above, self.samples[start - self.stride - 1]),
                else => unreachable,
            }
        }
    }

    /// Predict a block of 4x4 samples. `right` continues the row above it.
    fn predictBlock(self: Plane, start: usize, mode: Mode, right: [4]u8) void {
        var edge: [13]u8 = undefined;
        for (edge[0..4], 0..) |*sample, i| sample.* = self.samples[start + (3 - i) * self.stride - 1];
        edge[4..9].* = self.samples[start - self.stride - 1 ..][0..5].*;
        edge[9..13].* = right;

        var sum: u32 = 4;
        for (edge[0..4], edge[5..9]) |left, above| sum += @as(u32, left) + above;
        var smoothed: [26]u8 = undefined;
        for (edge, 0..) |sample, i| {
            const before: u32 = edge[i -| 1];
            smoothed[i * 2] = @intCast((before + sample + 1) >> 1);
            smoothed[i * 2 + 1] = @intCast((before + 2 * @as(u32, sample) + edge[@min(i + 1, 12)] + 2) >> 2);
        }
        for (0..4) |y| {
            const line = self.samples[start + y * self.stride - 1 ..][0..5];
            switch (mode) {
                .average => @memset(line[1..], @intCast(sum >> 3)),
                .gradient => continueLine(line, edge[5..9], edge[4]),
                else => for (line[1..], Mode.paths[@backingInt(mode) - 2][y * 4 ..][0..4]) |*sample, from| {
                    sample.* = smoothed[from];
                },
            }
        }
    }

    /// Predict a line from the sample to its left, which comes first in it.
    fn continueLine(line: []u8, above: []const u8, corner: u8) void {
        for (line[1..], above) |*sample, up| sample.* = clamp(@as(i32, line[0]) + up - corner);
    }
};

/// The coefficients of 4x4 samples, which say what the prediction got wrong.
const Block = struct {
    values: [16]i32 = @splat(0),
    /// How many were read, the skipped one before them included.
    count: usize = 0,

    const zigzag = [16]u4{ 0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15 };
    const bands = [16]u3{ 0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7 };

    /// Read the coefficients from `first` on, and multiply them by `steps`.
    /// Their number depends on whether the blocks above and to the left have
    /// any.
    fn read(self: *Block, bits: *BoolReader, band_odds: *const [8][3][11]u8, above: *bool, left: *bool, first: usize, steps: [2]i32) void {
        var context: usize = @as(usize, @intFromBool(above.*)) + @intFromBool(left.*);
        var after_zero = false;
        var n = first;
        while (n < 16) : (n += 1) {
            const odds = &band_odds[bands[n]][context];
            // After a zero there is always another one.
            if (!after_zero and !bits.read(odds[0])) break;
            after_zero = !bits.read(odds[1]);
            context = 0;
            if (after_zero) continue;
            const size = readSize(bits, odds);
            context = if (size == 1) 1 else 2;
            const value = (if (bits.flag()) -size else size) * steps[@intFromBool(n > 0)];
            self.values[zigzag[n]] = @as(i16, @truncate(value));
        }
        self.count = n;
        above.* = n > first;
        left.* = n > first;
    }

    /// How large a coefficient is that is not 0.
    fn readSize(bits: *BoolReader, odds: *const [11]u8) i32 {
        if (!bits.read(odds[2])) return 1;
        if (!bits.read(odds[3])) {
            if (!bits.read(odds[4])) return 2;
            return if (bits.read(odds[5])) 4 else 3;
        }
        // From here on it is in a range, and further bits say where.
        const start: i32, const rest: []const u8 = if (!bits.read(odds[6]))
            if (!bits.read(odds[7])) .{ 5, &.{159} } else .{ 7, &.{ 165, 145 } }
        else if (!bits.read(odds[8]))
            if (!bits.read(odds[9])) .{ 11, &.{ 173, 148, 140 } } else .{ 19, &.{ 176, 155, 140, 135 } }
        else if (!bits.read(odds[10])) .{ 35, &.{ 180, 157, 141, 134, 130 } } else .{ 67, &.{ 254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129 } };
        var extra: i32 = 0;
        for (rest) |bit_odds| extra = extra * 2 + @intFromBool(bits.read(bit_odds));
        return start + extra;
    }

    fn isEmpty(self: *const Block) bool {
        return self.count < 2 and self.values[0] == 0;
    }

    /// Correct a prediction.
    fn addTo(self: *const Block, plane: Plane, start: usize) void {
        if (self.isEmpty()) return;
        const values = untransform(self.values, cosineStep);
        for (0..4) |y| for (plane.samples[start + y * plane.stride ..][0..4], values[y * 4 ..][0..4]) |*sample, value| {
            sample.* = clamp(sample.* + ((value + 4) >> 3));
        };
    }
};

/// Undo a transform of 4x4 values: one step for each column, then for each row.
fn untransform(values: [16]i32, step: fn ([4]i32) [4]i32) [16]i32 {
    var out = values;
    for ([2]usize{ 4, 1 }, [2]usize{ 1, 4 }) |across, along| for (0..4) |i| {
        const v = out[i * along ..];
        for (step(.{ v[0], v[across], v[2 * across], v[3 * across] }), 0..) |value, k| v[k * across] = value;
    };
    return out;
}

/// For the averages of blocks.
fn averagesStep(v: [4]i32) [4]i32 {
    const a = v[0] + v[3];
    const b = v[1] + v[2];
    const c = v[1] - v[2];
    const d = v[0] - v[3];
    return .{ a + b, d + c, a - b, d - c };
}

/// For all other coefficients: a cosine transform.
fn cosineStep(v: [4]i32) [4]i32 {
    const a = v[0] + v[2];
    const b = v[0] - v[2];
    const c = scaled(v[1], 35468) - v[3] - scaled(v[3], 20091);
    const d = v[1] + scaled(v[1], 20091) + scaled(v[3], 35468);
    return .{ a + d, b + c, b - c, a - d };
}

/// `factor` parts of 65536. A damaged file can have large values.
fn scaled(value: i32, factor: i64) i32 {
    return @intCast(value * factor >> 16);
}

/// How to smooth an edge.
const Smoothing = struct {
    /// A larger step at the edge belongs to the picture and stays.
    limit: u8,
    /// The same for the steps next to it. The simple kind does not care.
    inside: ?u8,
    /// With larger steps right next to it, fewer samples change.
    busy: u8,
    /// Whether three samples on each side may change, or two.
    wide: bool,

    /// Smooth an edge of `len` samples from `start` on. `across` leads from
    /// one side of it to the other, `along` to the next sample.
    fn apply(self: Smoothing, samples: []u8, start: usize, across: usize, along: usize, len: usize) void {
        for (0..len) |i| self.smooth(samples, start + i * along, across);
    }

    /// Bring the samples on both sides of an edge closer together. `at` is the
    /// first one behind it.
    fn smooth(self: Smoothing, samples: []u8, at: usize, step: usize) void {
        var s: [8]i32 = undefined;
        for (&s, 0..) |*sample, k| sample.* = samples[at + k * step - 4 * step];
        const p1, const p0, const q0, const q1 = s[2..6].*;
        if (@abs(p0 - q0) * 2 + @abs(p1 - q1) / 2 > self.limit) return;
        if (self.inside) |inside| {
            for ([_]usize{ 0, 1, 2, 4, 5, 6 }) |k| if (@abs(s[k] - s[k + 1]) > inside) return;
        }
        const busy = self.inside == null or @abs(p1 - p0) > self.busy or @abs(q1 - q0) > self.busy;
        const outside = if (busy or self.wide) small(p1 - q1) else 0;
        const difference = small(outside + 3 * (q0 - p0));
        var changes: [3]i32 = @splat(0);
        if (self.wide and !busy) {
            for (&changes, [3]i32{ 27, 18, 9 }) |*change, weight| change.* = (weight * difference + 63) >> 7;
            s[3] += changes[0];
        } else {
            changes[0] = small(difference + 4) >> 3;
            s[3] += small(difference + 3) >> 3;
            if (!busy) changes[1] = (changes[0] + 1) >> 1;
        }
        s[4] -= changes[0];
        for (1..3) |k| {
            s[3 - k] += changes[k];
            s[4 + k] -= changes[k];
        }
        for (s[1..7], 1..) |sample, k| samples[at + k * step - 4 * step] = clamp(sample);
    }

    fn small(value: i32) i32 {
        return std.math.clamp(value, -128, 127);
    }
};

/// Reads the yes-or-no decisions that a lossy picture consists of. Each takes
/// less than a bit if the answer is the likely one.
const BoolReader = struct {
    bytes: []const u8,
    at: usize = 0,
    /// The bits loaded and not used yet, the next one highest; zeros follow.
    window: u64 = 0,
    /// How many there are. Behind the end of the data the reader goes on with
    /// zeros and this drops below 0.
    count: i32 = 0,
    range: u32 = 255,

    /// Read a decision. In `odds` of 256 cases, the answer is no.
    fn read(self: *BoolReader, odds: u8) bool {
        while (self.count < 8 and self.at < self.bytes.len) : (self.at += 1) {
            self.window |= @as(u64, self.bytes[self.at]) << @intCast(56 - self.count);
            self.count += 8;
        }
        const split = 1 + ((self.range - 1) * odds >> 8);
        const yes = self.window >= @as(u64, split) << 56;
        if (yes) {
            self.window -= @as(u64, split) << 56;
            self.range -= split;
        } else {
            self.range = split;
        }
        // Back to 128 at least.
        const shift: u3 = @intCast(@clz(@as(u8, @intCast(self.range))));
        self.range <<= shift;
        self.window <<= shift;
        self.count -= shift;
        return yes;
    }

    fn flag(self: *BoolReader) bool {
        return self.read(128);
    }

    fn number(self: *BoolReader, bits: usize) i32 {
        var value: i32 = 0;
        for (0..bits) |_| value = value * 2 + @intFromBool(self.flag());
        return value;
    }

    /// A number with a sign, or 0 if there is none.
    fn signed(self: *BoolReader, bits: usize) i32 {
        if (!self.flag()) return 0;
        const value = self.number(bits);
        return if (self.flag()) -value else value;
    }
};

/// What a coefficient is multiplied by, for each quality: the first one of a
/// block, and the others.
const dc_steps = [128]u16{
    4,  5,  6,  7,  8,  9,   10,  10,  11,  12,  13,  14,  15,  16,  17,  17,  18,  19,  20,  20,  21,  21,  22,  22,  23,  23,  24,  25,  25,  26,  27,  28,
    29, 30, 31, 32, 33, 34,  35,  36,  37,  37,  38,  39,  40,  41,  42,  43,  44,  45,  46,  46,  47,  48,  49,  50,  51,  52,  53,  54,  55,  56,  57,  58,
    59, 60, 61, 62, 63, 64,  65,  66,  67,  68,  69,  70,  71,  72,  73,  74,  75,  76,  76,  77,  78,  79,  80,  81,  82,  83,  84,  85,  86,  87,  88,  89,
    91, 93, 95, 96, 98, 100, 101, 102, 104, 106, 108, 110, 112, 114, 116, 118, 122, 124, 126, 128, 130, 132, 134, 136, 138, 140, 143, 145, 148, 151, 154, 157,
};
const ac_steps = [128]u16{
    4,   5,   6,   7,   8,   9,   10,  11,  12,  13,  14,  15,  16,  17,  18,  19,  20,  21,  22,  23,  24,  25,  26,  27,  28,  29,  30,  31,  32,  33,  34,  35,
    36,  37,  38,  39,  40,  41,  42,  43,  44,  45,  46,  47,  48,  49,  50,  51,  52,  53,  54,  55,  56,  57,  58,  60,  62,  64,  66,  68,  70,  72,  74,  76,
    78,  80,  82,  84,  86,  88,  90,  92,  94,  96,  98,  100, 102, 104, 106, 108, 110, 112, 114, 116, 119, 122, 125, 128, 131, 134, 137, 140, 143, 146, 149, 152,
    155, 158, 161, 164, 167, 170, 173, 177, 181, 185, 189, 193, 197, 201, 205, 209, 213, 217, 221, 225, 229, 234, 239, 245, 249, 254, 259, 264, 269, 274, 279, 284,
};

/// How likely each mode is for a block, by the modes of the block above it and
/// the one to its left.
const block_mode_odds: [10][10][9]u8 = @bitCast([900]u8{
    231, 120, 48,  89,  115, 113, 120, 152, 112, 152, 179, 64,  126, 170, 118, 46,  70,  95,  175, 69,  143, 80,  85,  82,  72,  155, 103, 56,  58,  10,
    171, 218, 189, 17,  13,  152, 144, 71,  10,  38,  171, 213, 144, 34,  26,  114, 26,  17,  163, 44,  195, 21,  10,  173, 121, 24,  80,  195, 26,  62,
    44,  64,  85,  170, 46,  55,  19,  136, 160, 33,  206, 71,  63,  20,  8,   114, 114, 208, 12,  9,   226, 81,  40,  11,  96,  182, 84,  29,  16,  36,
    134, 183, 89,  137, 98,  101, 106, 165, 148, 72,  187, 100, 130, 157, 111, 32,  75,  80,  66,  102, 167, 99,  74,  62,  40,  234, 128, 41,  53,  9,
    178, 241, 141, 26,  8,   107, 104, 79,  12,  27,  217, 255, 87,  17,  7,   74,  43,  26,  146, 73,  166, 49,  23,  157, 65,  38,  105, 160, 51,  52,
    31,  115, 128, 87,  68,  71,  44,  114, 51,  15,  186, 23,  47,  41,  14,  110, 182, 183, 21,  17,  194, 66,  45,  25,  102, 197, 189, 23,  18,  22,
    88,  88,  147, 150, 42,  46,  45,  196, 205, 43,  97,  183, 117, 85,  38,  35,  179, 61,  39,  53,  200, 87,  26,  21,  43,  232, 171, 56,  34,  51,
    104, 114, 102, 29,  93,  77,  107, 54,  32,  26,  51,  1,   81,  43,  31,  39,  28,  85,  171, 58,  165, 90,  98,  64,  34,  22,  116, 206, 23,  34,
    43,  166, 73,  68,  25,  106, 22,  64,  171, 36,  225, 114, 34,  19,  21,  102, 132, 188, 16,  76,  124, 62,  18,  78,  95,  85,  57,  50,  48,  51,
    193, 101, 35,  159, 215, 111, 89,  46,  111, 60,  148, 31,  172, 219, 228, 21,  18,  111, 112, 113, 77,  85,  179, 255, 38,  120, 114, 40,  42,  1,
    196, 245, 209, 10,  25,  109, 100, 80,  8,   43,  154, 1,   51,  26,  71,  88,  43,  29,  140, 166, 213, 37,  43,  154, 61,  63,  30,  155, 67,  45,
    68,  1,   209, 142, 78,  78,  16,  255, 128, 34,  197, 171, 41,  40,  5,   102, 211, 183, 4,   1,   221, 51,  50,  17,  168, 209, 192, 23,  25,  82,
    125, 98,  42,  88,  104, 85,  117, 175, 82,  95,  84,  53,  89,  128, 100, 113, 101, 45,  75,  79,  123, 47,  51,  128, 81,  171, 1,   57,  17,  5,
    71,  102, 57,  53,  41,  49,  115, 21,  2,   10,  102, 255, 166, 23,  6,   38,  33,  13,  121, 57,  73,  26,  1,   85,  41,  10,  67,  138, 77,  110,
    90,  47,  114, 101, 29,  16,  10,  85,  128, 101, 196, 26,  57,  18,  10,  102, 102, 213, 34,  20,  43,  117, 20,  15,  36,  163, 128, 68,  1,   26,
    138, 31,  36,  171, 27,  166, 38,  44,  229, 67,  87,  58,  169, 82,  115, 26,  59,  179, 63,  59,  90,  180, 59,  166, 93,  73,  154, 40,  40,  21,
    116, 143, 209, 34,  39,  175, 57,  46,  22,  24,  128, 1,   54,  17,  37,  47,  15,  16,  183, 34,  223, 49,  45,  183, 46,  17,  33,  183, 6,   98,
    15,  32,  183, 65,  32,  73,  115, 28,  128, 23,  128, 205, 40,  3,   9,   115, 51,  192, 18,  6,   223, 87,  37,  9,   115, 59,  77,  64,  21,  47,
    104, 55,  44,  218, 9,   54,  53,  130, 226, 64,  90,  70,  205, 40,  41,  23,  26,  57,  54,  57,  112, 184, 5,   41,  38,  166, 213, 30,  34,  26,
    133, 152, 116, 10,  32,  134, 75,  32,  12,  51,  192, 255, 160, 43,  51,  39,  19,  53,  221, 26,  114, 32,  73,  255, 31,  9,   65,  234, 2,   15,
    1,   118, 73,  88,  31,  35,  67,  102, 85,  55,  186, 85,  56,  21,  23,  111, 59,  205, 45,  37,  192, 55,  38,  70,  124, 73,  102, 1,   34,  98,
    102, 61,  71,  37,  34,  53,  31,  243, 192, 69,  60,  71,  38,  73,  119, 28,  222, 37,  68,  45,  128, 34,  1,   47,  11,  245, 171, 62,  17,  19,
    70,  146, 85,  55,  62,  70,  75,  15,  9,   9,   64,  255, 184, 119, 16,  37,  43,  37,  154, 100, 163, 85,  160, 1,   63,  9,   92,  136, 28,  64,
    32,  201, 85,  86,  6,   28,  5,   64,  255, 25,  248, 1,   56,  8,   17,  132, 137, 255, 55,  116, 128, 58,  15,  20,  82,  135, 57,  26,  121, 40,
    164, 50,  31,  137, 154, 133, 25,  35,  218, 51,  103, 44,  131, 131, 123, 31,  6,   158, 86,  40,  64,  135, 148, 224, 45,  183, 128, 22,  26,  17,
    131, 240, 154, 14,  1,   209, 83,  12,  13,  54,  192, 255, 68,  47,  28,  45,  16,  21,  91,  64,  222, 7,   1,   197, 56,  21,  39,  155, 60,  138,
    23,  102, 213, 85,  26,  85,  85,  128, 128, 32,  146, 171, 18,  11,  7,   63,  144, 171, 4,   4,   246, 35,  27,  10,  146, 174, 171, 12,  26,  128,
    190, 80,  35,  99,  180, 80,  126, 54,  45,  85,  126, 47,  87,  176, 51,  41,  20,  32,  101, 75,  128, 139, 118, 146, 116, 128, 85,  56,  41,  15,
    176, 236, 85,  37,  9,   62,  146, 36,  19,  30,  171, 255, 97,  27,  20,  71,  30,  17,  119, 118, 255, 17,  18,  138, 101, 38,  60,  138, 55,  70,
    43,  26,  142, 138, 45,  61,  62,  219, 1,   81,  188, 64,  32,  41,  20,  117, 151, 142, 20,  21,  163, 112, 19,  12,  61,  195, 128, 48,  4,   24,
});

/// How likely the parts of a coefficient are: for the four kinds of blocks, a
/// row for each of eight ranges of positions, and in it three times eleven
/// numbers, depending on what came before.
const default_token_odds: [4][8][3][11]u8 = @bitCast([4 * 8 * 3 * 11]u8{
    128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
    253, 136, 254, 255, 228, 219, 128, 128, 128, 128, 128, 189, 129, 242, 255, 227, 213, 255, 219, 128, 128, 128, 106, 126, 227, 252, 214, 209, 255, 255, 128, 128, 128,
    1,   98,  248, 255, 236, 226, 255, 255, 128, 128, 128, 181, 133, 238, 254, 221, 234, 255, 154, 128, 128, 128, 78,  134, 202, 247, 198, 180, 255, 219, 128, 128, 128,
    1,   185, 249, 255, 243, 255, 128, 128, 128, 128, 128, 184, 150, 247, 255, 236, 224, 128, 128, 128, 128, 128, 77,  110, 216, 255, 236, 230, 128, 128, 128, 128, 128,
    1,   101, 251, 255, 241, 255, 128, 128, 128, 128, 128, 170, 139, 241, 252, 236, 209, 255, 255, 128, 128, 128, 37,  116, 196, 243, 228, 255, 255, 255, 128, 128, 128,
    1,   204, 254, 255, 245, 255, 128, 128, 128, 128, 128, 207, 160, 250, 255, 238, 128, 128, 128, 128, 128, 128, 102, 103, 231, 255, 211, 171, 128, 128, 128, 128, 128,
    1,   152, 252, 255, 240, 255, 128, 128, 128, 128, 128, 177, 135, 243, 255, 234, 225, 128, 128, 128, 128, 128, 80,  129, 211, 255, 194, 224, 128, 128, 128, 128, 128,
    1,   1,   255, 128, 128, 128, 128, 128, 128, 128, 128, 246, 1,   255, 128, 128, 128, 128, 128, 128, 128, 128, 255, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
    198, 35,  237, 223, 193, 187, 162, 160, 145, 155, 62,  131, 45,  198, 221, 172, 176, 220, 157, 252, 221, 1,   68,  47,  146, 208, 149, 167, 221, 162, 255, 223, 128,
    1,   149, 241, 255, 221, 224, 255, 255, 128, 128, 128, 184, 141, 234, 253, 222, 220, 255, 199, 128, 128, 128, 81,  99,  181, 242, 176, 190, 249, 202, 255, 255, 128,
    1,   129, 232, 253, 214, 197, 242, 196, 255, 255, 128, 99,  121, 210, 250, 201, 198, 255, 202, 128, 128, 128, 23,  91,  163, 242, 170, 187, 247, 210, 255, 255, 128,
    1,   200, 246, 255, 234, 255, 128, 128, 128, 128, 128, 109, 178, 241, 255, 231, 245, 255, 255, 128, 128, 128, 44,  130, 201, 253, 205, 192, 255, 255, 128, 128, 128,
    1,   132, 239, 251, 219, 209, 255, 165, 128, 128, 128, 94,  136, 225, 251, 218, 190, 255, 255, 128, 128, 128, 22,  100, 174, 245, 186, 161, 255, 199, 128, 128, 128,
    1,   182, 249, 255, 232, 235, 128, 128, 128, 128, 128, 124, 143, 241, 255, 227, 234, 128, 128, 128, 128, 128, 35,  77,  181, 251, 193, 211, 255, 205, 128, 128, 128,
    1,   157, 247, 255, 236, 231, 255, 255, 128, 128, 128, 121, 141, 235, 255, 225, 227, 255, 255, 128, 128, 128, 45,  99,  188, 251, 195, 217, 255, 224, 128, 128, 128,
    1,   1,   251, 255, 213, 255, 128, 128, 128, 128, 128, 203, 1,   248, 255, 255, 128, 128, 128, 128, 128, 128, 137, 1,   177, 255, 224, 255, 128, 128, 128, 128, 128,
    253, 9,   248, 251, 207, 208, 255, 192, 128, 128, 128, 175, 13,  224, 243, 193, 185, 249, 198, 255, 255, 128, 73,  17,  171, 221, 161, 179, 236, 167, 255, 234, 128,
    1,   95,  247, 253, 212, 183, 255, 255, 128, 128, 128, 239, 90,  244, 250, 211, 209, 255, 255, 128, 128, 128, 155, 77,  195, 248, 188, 195, 255, 255, 128, 128, 128,
    1,   24,  239, 251, 218, 219, 255, 205, 128, 128, 128, 201, 51,  219, 255, 196, 186, 128, 128, 128, 128, 128, 69,  46,  190, 239, 201, 218, 255, 228, 128, 128, 128,
    1,   191, 251, 255, 255, 128, 128, 128, 128, 128, 128, 223, 165, 249, 255, 213, 255, 128, 128, 128, 128, 128, 141, 124, 248, 255, 255, 128, 128, 128, 128, 128, 128,
    1,   16,  248, 255, 255, 128, 128, 128, 128, 128, 128, 190, 36,  230, 255, 236, 255, 128, 128, 128, 128, 128, 149, 1,   255, 128, 128, 128, 128, 128, 128, 128, 128,
    1,   226, 255, 128, 128, 128, 128, 128, 128, 128, 128, 247, 192, 255, 128, 128, 128, 128, 128, 128, 128, 128, 240, 128, 255, 128, 128, 128, 128, 128, 128, 128, 128,
    1,   134, 252, 255, 255, 128, 128, 128, 128, 128, 128, 213, 62,  250, 255, 255, 128, 128, 128, 128, 128, 128, 55,  93,  255, 128, 128, 128, 128, 128, 128, 128, 128,
    128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
    202, 24,  213, 235, 186, 191, 220, 160, 240, 175, 255, 126, 38,  182, 232, 169, 184, 228, 174, 255, 187, 128, 61,  46,  138, 219, 151, 178, 240, 170, 255, 216, 128,
    1,   112, 230, 250, 199, 191, 247, 159, 255, 255, 128, 166, 109, 228, 252, 211, 215, 255, 174, 128, 128, 128, 39,  77,  162, 232, 172, 180, 245, 178, 255, 255, 128,
    1,   52,  220, 246, 198, 199, 249, 220, 255, 255, 128, 124, 74,  191, 243, 183, 193, 250, 221, 255, 255, 128, 24,  71,  130, 219, 154, 170, 243, 182, 255, 255, 128,
    1,   182, 225, 249, 219, 240, 255, 224, 128, 128, 128, 149, 150, 226, 252, 216, 205, 255, 171, 128, 128, 128, 28,  108, 170, 242, 183, 194, 254, 223, 255, 255, 128,
    1,   81,  230, 252, 204, 203, 255, 192, 128, 128, 128, 123, 102, 209, 247, 188, 196, 255, 233, 128, 128, 128, 20,  95,  153, 243, 164, 173, 255, 203, 128, 128, 128,
    1,   222, 248, 255, 216, 213, 128, 128, 128, 128, 128, 168, 175, 246, 252, 235, 205, 255, 255, 128, 128, 128, 47,  116, 215, 255, 211, 212, 255, 255, 128, 128, 128,
    1,   121, 236, 253, 212, 214, 255, 255, 128, 128, 128, 141, 84,  213, 252, 201, 202, 255, 219, 128, 128, 128, 42,  80,  160, 240, 162, 185, 255, 205, 128, 128, 128,
    1,   1,   255, 128, 128, 128, 128, 128, 128, 128, 128, 244, 1,   255, 128, 128, 128, 128, 128, 128, 128, 128, 238, 1,   255, 128, 128, 128, 128, 128, 128, 128, 128,
});

/// How likely a picture keeps each of these.
const token_odds_change = [4 * 8 * 3 * 11]u8{
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    176, 246, 255, 255, 255, 255, 255, 255, 255, 255, 255, 223, 241, 252, 255, 255, 255, 255, 255, 255, 255, 255, 249, 253, 253, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 244, 252, 255, 255, 255, 255, 255, 255, 255, 255, 234, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 253, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 246, 254, 255, 255, 255, 255, 255, 255, 255, 255, 239, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255, 254, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 248, 254, 255, 255, 255, 255, 255, 255, 255, 255, 251, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255, 251, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 254, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 254, 253, 255, 254, 255, 255, 255, 255, 255, 255, 250, 255, 254, 255, 254, 255, 255, 255, 255, 255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    217, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 225, 252, 241, 253, 255, 255, 254, 255, 255, 255, 255, 234, 250, 241, 250, 253, 255, 253, 254, 255, 255, 255,
    255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 223, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 238, 253, 254, 254, 255, 255, 255, 255, 255, 255, 255,
    255, 248, 254, 255, 255, 255, 255, 255, 255, 255, 255, 249, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 253, 255, 255, 255, 255, 255, 255, 255, 255, 255, 247, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255, 252, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 253, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 254, 253, 255, 255, 255, 255, 255, 255, 255, 255, 250, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    186, 251, 250, 255, 255, 255, 255, 255, 255, 255, 255, 234, 251, 244, 254, 255, 255, 255, 255, 255, 255, 255, 251, 251, 243, 253, 254, 255, 254, 255, 255, 255, 255,
    255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255, 236, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255, 251, 253, 253, 254, 254, 255, 255, 255, 255, 255, 255,
    255, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 254, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    248, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 250, 254, 252, 254, 255, 255, 255, 255, 255, 255, 255, 248, 254, 249, 253, 255, 255, 255, 255, 255, 255, 255,
    255, 253, 253, 255, 255, 255, 255, 255, 255, 255, 255, 246, 253, 253, 255, 255, 255, 255, 255, 255, 255, 255, 252, 254, 251, 254, 254, 255, 255, 255, 255, 255, 255,
    255, 254, 252, 255, 255, 255, 255, 255, 255, 255, 255, 248, 254, 253, 255, 255, 255, 255, 255, 255, 255, 255, 253, 255, 254, 254, 255, 255, 255, 255, 255, 255, 255,
    255, 251, 254, 255, 255, 255, 255, 255, 255, 255, 255, 245, 251, 254, 255, 255, 255, 255, 255, 255, 255, 255, 253, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 251, 253, 255, 255, 255, 255, 255, 255, 255, 255, 252, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 252, 255, 255, 255, 255, 255, 255, 255, 255, 255, 249, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 253, 255, 255, 255, 255, 255, 255, 255, 255, 250, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
};

const testing = std.testing;

/// Small files, with the checksum of the pixels that libwebp makes of each,
/// over white. The random ones are valid, but all choices in them were left to
/// chance, so they have what its encoder never writes.
const Fixture = struct {
    file: []const u8,
    width: u32,
    height: u32,
    crc: u32,

    const lossy: Fixture = .{ .file = @embedFile("testdata/lossy.webp"), .width = 71, .height = 49, .crc = 0xa468619e };
    const simple_filter: Fixture = .{ .file = @embedFile("testdata/simple_filter.webp"), .width = 59, .height = 48, .crc = 0xe405c07f };
    const random_lossy_1: Fixture = .{ .file = @embedFile("testdata/random_lossy_1.webp"), .width = 63, .height = 60, .crc = 0x5e51383f };
    const random_lossy_2: Fixture = .{ .file = @embedFile("testdata/random_lossy_2.webp"), .width = 48, .height = 38, .crc = 0x4a8f87f6 };
    const random_lossy_3: Fixture = .{ .file = @embedFile("testdata/random_lossy_3.webp"), .width = 43, .height = 34, .crc = 0xd7925354 };
    const random_lossy_4: Fixture = .{ .file = @embedFile("testdata/random_lossy_4.webp"), .width = 40, .height = 43, .crc = 0x4a140410 };
    const alpha: Fixture = .{ .file = @embedFile("testdata/alpha.webp"), .width = 39, .height = 30, .crc = 0x56300f4d };
    const lossless: Fixture = .{ .file = @embedFile("testdata/lossless.webp"), .width = 40, .height = 25, .crc = 0x3cb6af9f };
    const random_lossless_1: Fixture = .{ .file = @embedFile("testdata/random_lossless_1.webp"), .width = 40, .height = 25, .crc = 0xeb667a7c };
    const random_lossless_2: Fixture = .{ .file = @embedFile("testdata/random_lossless_2.webp"), .width = 21, .height = 31, .crc = 0x22e7c2c0 };
    const random_lossless_3: Fixture = .{ .file = @embedFile("testdata/random_lossless_3.webp"), .width = 38, .height = 33, .crc = 0x6da85d21 };
    const random_lossless_4: Fixture = .{ .file = @embedFile("testdata/random_lossless_4.webp"), .width = 36, .height = 24, .crc = 0x5d892cb4 };
    /// How many bits of a byte the index of a pixel takes.
    const palette_1bit: Fixture = .{ .file = @embedFile("testdata/palette_1bit.webp"), .width = 23, .height = 22, .crc = 0xb8c6aac2 };
    const palette_2bit: Fixture = .{ .file = @embedFile("testdata/palette_2bit.webp"), .width = 23, .height = 22, .crc = 0x6e383577 };
    const palette_4bit: Fixture = .{ .file = @embedFile("testdata/palette_4bit.webp"), .width = 23, .height = 22, .crc = 0xcf037f53 };
    const palette_8bit: Fixture = .{ .file = @embedFile("testdata/palette_8bit.webp"), .width = 23, .height = 22, .crc = 0x2820ebdb };
    /// The first frame is lossy, transparent and smaller than the canvas.
    const animation: Fixture = .{ .file = @embedFile("testdata/animation.webp"), .width = 40, .height = 32, .crc = 0xb74af293 };

    const all = [_]Fixture{
        lossy,        simple_filter,     random_lossy_1,    random_lossy_2,    random_lossy_3,    random_lossy_4,
        lossless,     random_lossless_1, random_lossless_2, random_lossless_3, random_lossless_4, palette_1bit,
        palette_2bit, palette_4bit,      palette_8bit,      alpha,             animation,
    };

    fn chunks(self: Fixture) Chunks {
        return .of(self.file[12..]);
    }

    /// Decode a file that must show the fixture's picture.
    fn expect(self: Fixture, file: []const u8) !void {
        var got = try decode(testing.allocator, file, .{});
        defer got.deinit(testing.allocator);
        try testing.expectEqual([2]u32{ self.width, self.height }, [2]u32{ got.width, got.height });
        try testing.expectEqual(self.crc, std.hash.Crc32.hash(got.rgb));
    }
};

fn expectDecodeError(want: DecodeError, file: []const u8) !void {
    try testing.expectError(want, decode(testing.allocator, file, .{}));
}

/// Put chunks into a file, each given by its name and data.
fn testFile(arena: std.mem.Allocator, chunks: []const [2][]const u8) ![]const u8 {
    var file: std.ArrayList(u8) = .empty;
    // Nobody looks at the length of the whole file.
    try file.appendSlice(arena, "RIFF\x00\x00\x00\x00WEBP");
    for (chunks) |chunk| {
        const name, const data = chunk;
        try file.print(arena, "{s}{s}{s}", .{ name, &std.mem.toBytes(std.mem.nativeToLittle(u32, @intCast(data.len))), data });
        if (data.len % 2 == 1) try file.append(arena, 0);
    }
    return file.items;
}

test "every kind of file gives the pixels of libwebp" {
    for (Fixture.all, 0..) |fixture, i| {
        errdefer std.debug.print("fixture {d}\n", .{i});
        try fixture.expect(fixture.file);
    }
}

test "chunks that do not matter are skipped" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const fixture: Fixture = .lossy;
    const image = fixture.chunks().@"VP8 ".?;
    // One of an odd length, one that nobody knows, and a second picture.
    const file = try testFile(arena.allocator(), &.{ .{ "ICCP", "odd" }, .{ "abcd", "" }, .{ "EXIF", "II" }, .{ "VP8 ", image }, .{ "VP8 ", image[0..9] } });
    try fixture.expect(file);
    // The end is missing.
    try fixture.expect(file[0 .. file.len - 1]);
    try fixture.expect(file[0 .. file.len - 15]);
}

test "pictures are turned upright" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const fixture: Fixture = .lossless;
    var stored = try decode(testing.allocator, fixture.file, .{});
    defer stored.deinit(testing.allocator);
    // Orientation 6, with a name and without.
    const exif = "Exif\x00\x00MM\x00*\x00\x00\x00\x08\x00\x01\x01\x12\x00\x03\x00\x00\x00\x01\x00\x06\x00\x00";
    for ([_][]const u8{ exif, exif[6..] }) |data| {
        const file = try testFile(arena.allocator(), &.{ .{ "VP8L", fixture.chunks().VP8L.? }, .{ "EXIF", data } });
        var got = try decode(testing.allocator, file, .{});
        defer got.deinit(testing.allocator);
        try testing.expectEqual([2]u32{ stored.height, stored.width }, [2]u32{ got.width, got.height });
        for (0..got.height) |y| for (0..got.width) |x| {
            const from = (stored.height - 1 - x) * stored.width + y;
            try testing.expectEqual(stored.rgb[from * 3 ..][0..3].*, got.rgb[(y * got.width + x) * 3 ..][0..3].*);
        };
    }
}

test "the first frame of an animation is put on its canvas" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const fixture: Fixture = .lossless;
    var image = try decode(testing.allocator, fixture.file, .{});
    defer image.deinit(testing.allocator);
    // 50 pixels wide and 40 high.
    const canvas = "\x02\x00\x00\x00\x31\x00\x00\x27\x00\x00";
    const still = try testFile(arena, &.{.{ "VP8L", fixture.chunks().VP8L.? }});
    // Half of the distance to the left and to the top, and which one fits.
    for ([_]struct { u8, u8, bool }{ .{ 5, 7, true }, .{ 0, 0, true }, .{ 6, 7, false }, .{ 5, 8, false } }) |case| {
        const left, const top, const fits = case;
        const place: [16]u8 = .{ left, 0, 0, top } ++ @as([12]u8, @splat(0));
        const frame = try std.mem.concat(arena, u8, &.{ &place, still[12..] });
        const file = try testFile(arena, &.{ .{ "VP8X", canvas }, .{ "ANIM", "\x00\x00\x00\xff\x00\x00" }, .{ "ANMF", frame }, .{ "ANMF", "" } });
        if (!fits) {
            try expectDecodeError(error.CorruptPicture, file);
            continue;
        }
        var got = try decode(testing.allocator, file, .{});
        defer got.deinit(testing.allocator);
        try testing.expectEqual([2]u32{ 50, 40 }, [2]u32{ got.width, got.height });
        for (0..40) |y| for (0..50) |x| {
            const inside = x >= left * 2 and x < left * 2 + image.width and y >= top * 2 and y < top * 2 + image.height;
            const want: [3]u8 = if (inside) image.rgb[((y - top * 2) * image.width + x - left * 2) * 3 ..][0..3].* else @splat(255);
            try testing.expectEqual(want, got.rgb[(y * 50 + x) * 3 ..][0..3].*);
        };
        try testing.expectError(error.PictureTooLarge, decode(testing.failing_allocator, file, .{ .max_side = 49 }));
        // No canvas, no image, no place.
        try expectDecodeError(error.CorruptPicture, try testFile(arena, &.{.{ "ANMF", frame }}));
        try expectDecodeError(error.CorruptPicture, try testFile(arena, &.{ .{ "VP8X", canvas }, .{ "ANMF", &place } }));
        try expectDecodeError(error.CorruptPicture, try testFile(arena, &.{ .{ "VP8X", canvas }, .{ "ANMF", place[0..15] } }));
    }
}

test "transparency that is not compressed" {
    // 4x3 values, as they are and with each filter undone. The last one needs
    // to be clamped at both ends.
    const values = "\x1a\x19\xe4\x47\x80\xdb\xa9\xeb\x23\x85\xd7\xe6";
    for ([_][12]u8{
        .{ 26, 25, 228, 71, 128, 219, 169, 235, 35, 133, 215, 230 },
        .{ 26, 51, 23, 94, 154, 117, 30, 9, 189, 66, 25, 255 },
        .{ 26, 51, 23, 94, 154, 14, 192, 73, 189, 147, 151, 47 },
        .{ 26, 51, 23, 94, 154, 142, 27, 77, 189, 54, 215, 229 },
    }, 0..) |want, filter| {
        // Whether the encoder has reduced the number of levels says nothing.
        for ([_]u8{ 0x00, 0x10 }) |reduced| {
            var data: [13]u8 = undefined;
            data[0] = reduced | @as(u8, @intCast(filter)) << 2;
            data[1..].* = values.*;
            const got = try readAlpha(testing.allocator, &data, 4, 3);
            defer testing.allocator.free(got);
            try testing.expectEqualSlices(u8, &want, got);
            try testing.expectError(error.CorruptPicture, readAlpha(testing.allocator, data[0..12], 4, 3));
        }
    }
}

test "the codes for the nearest pixels" {
    // They are sorted by distance, then by columns, and left comes before
    // right. So these are all pixels up to 7 rows up, 8 columns to the left and
    // 7 to the right, each once.
    var last = [3]isize{ 0, 0, 0 };
    for (1..121) |code| {
        const distance: isize = @intCast(distanceOf(code, 1000));
        const y = @divFloor(distance + 7, 1000);
        const x = distance - y * 1000;
        try testing.expect(y <= 7 and x <= 8 and distance > 0);
        const place = [3]isize{ x * x + y * y, @intCast(@abs(x)), -x };
        try testing.expectEqual(.lt, std.mem.order(isize, &last, &place));
        last = place;
    }
    try testing.expectEqual(1, distanceOf(121, 1000));
    // In a narrow picture, some of them would come later.
    try testing.expectEqual(1, distanceOf(4, 1));
}

/// Decode a lossless picture of one pixel, from numbers with their bits.
fn decodeBits(parts: []const []const [2]u32) DecodeError![3]u8 {
    var window: u256 = 0;
    var count: usize = 0;
    for (parts) |numbers| for (numbers) |number| {
        window |= @as(u256, number[0]) << @intCast(count);
        count += number[1];
    };
    const data = "\x2f\x00\x00\x00\x00".* ++ std.mem.toBytes(std.mem.nativeToLittle(u256, window));
    var got = try decodeLossless(testing.allocator, data[0 .. 5 + (count + 7) / 8], .{});
    defer got.deinit(testing.allocator);
    return got.rgb[0..3].*;
}

test "a lossless picture written by hand" {
    // Five codes with one symbol each: green, red, blue, alpha, distances.
    const pixel = [_][2]u32{ .{ 0b101, 3 }, .{ 0x34, 8 }, .{ 0b101, 3 }, .{ 0x42, 8 }, .{ 0b101, 3 }, .{ 0x56, 8 }, .{ 0b0001, 4 }, .{ 0b0001, 4 } };
    // No transform, no cache of colours, one group of codes.
    try testing.expectEqual("\x42\x34\x56".*, try decodeBits(&.{ &.{.{ 0b000, 3 }}, &pixel }));
    // Green was taken off red and blue. This can be done once.
    try testing.expectEqual("\x76\x34\x8a".*, try decodeBits(&.{ &.{ .{ 0b101, 3 }, .{ 0b000, 3 } }, &pixel }));
    try testing.expectError(error.CorruptPicture, decodeBits(&.{ &.{ .{ 0b101, 3 }, .{ 0b101, 3 }, .{ 0b000, 3 } }, &pixel }));
    // Caches of 0 and of 12 bits.
    for ([_]u32{ 0, 12 }) |bits| {
        try testing.expectError(error.CorruptPicture, decodeBits(&.{ &.{ .{ 0b10, 2 }, .{ bits, 4 }, .{ 0, 1 } }, &pixel }));
    }
    // The only square uses group 0x4234, so there have to be as many.
    try testing.expectError(error.UnsupportedPictureVariant, decodeBits(&.{ &.{ .{ 0b100, 3 }, .{ 0, 4 } }, &pixel, &pixel }));
}

test "kinds of files that are not supported" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    for ([_]struct { Fixture, []const u8, usize, u8, DecodeError }{
        // Later versions of both, and another compression of transparency.
        .{ .lossy, "VP8 ", 0, 0x08, error.UnsupportedPictureVariant },
        .{ .lossless, "VP8L", 4, 0x20, error.UnsupportedPictureVariant },
        .{ .alpha, "ALPH", 0, 0x02, error.UnsupportedPictureVariant },
        // Not a key frame, a hidden one, and wrong first bytes.
        .{ .lossy, "VP8 ", 0, 0x01, error.CorruptPicture },
        .{ .lossy, "VP8 ", 0, 0x10, error.CorruptPicture },
        .{ .lossy, "VP8 ", 4, 0x01, error.CorruptPicture },
        .{ .lossless, "VP8L", 0, 0x01, error.CorruptPicture },
        // The first part is shorter than what is in it.
        .{ .simple_filter, "VP8 ", 1, 0x09, error.CorruptPicture },
    }, 0..) |case, i| {
        errdefer std.debug.print("case {d}\n", .{i});
        const fixture, const name, const at, const bits, const want = case;
        const file = try arena.dupe(u8, fixture.file);
        file[std.mem.find(u8, file, name).? + 8 + at] ^= bits;
        try expectDecodeError(want, file);
    }
}

test "damaged files are refused" {
    for (Fixture.all) |fixture| {
        // Cut off anywhere before the end of the (first) picture.
        const end = if (fixture.chunks().ANMF) |frame| std.mem.find(u8, fixture.file, frame).? + frame.len else fixture.file.len - 1;
        for (0..end) |len| try expectDecodeError(error.CorruptPicture, fixture.file[0..len]);
        // The same in a chunk that claims to be whole. A few bytes at the end
        // may be more than the last pixel needs.
        const chunks = fixture.chunks();
        if (chunks.@"VP8 ") |data| for (0..data.len - 3) |len| {
            try testing.expectError(error.CorruptPicture, decodeLossy(testing.allocator, data[0..len], null, .{}));
        };
        if (chunks.VP8L) |data| for (0..data.len - 3) |len| {
            try testing.expectError(error.CorruptPicture, decodeLossless(testing.allocator, data[0..len], .{}));
        };
        if (chunks.ALPH) |data| for (0..data.len - 3) |len| {
            try testing.expectError(error.CorruptPicture, readAlpha(testing.allocator, data[0..len], fixture.width, fixture.height));
        };
    }
}

test "random damage does no harm" {
    var prng: std.Random.DefaultPrng = .init(1);
    const random = prng.random();
    var decoded: usize = 0;
    for (Fixture.all) |fixture| for (0..100) |_| {
        const file = try testing.allocator.dupe(u8, fixture.file);
        defer testing.allocator.free(file);
        for (0..random.uintAtMost(usize, 3)) |_| file[random.uintLessThan(usize, file.len)] = random.int(u8);
        // A size that was hit may be a large one. It must not cost much here.
        var got = decode(testing.allocator, file, .{ .max_pixels = 1 << 16 }) catch continue;
        got.deinit(testing.allocator);
        decoded += 1;
    };
    try testing.expect(decoded > 500);
}

test "the header is judged before memory is reserved for the picture" {
    for ([_]Fixture{ .lossy, .lossless, .animation }) |fixture| {
        const side = @max(fixture.width, fixture.height);
        try testing.expectError(error.PictureTooLarge, decode(testing.failing_allocator, fixture.file, .{ .max_side = side - 1 }));
        try testing.expectError(error.PictureTooLarge, decode(testing.failing_allocator, fixture.file, .{ .max_pixels = fixture.width * fixture.height - 1 }));
    }
    // Within the limits, but these few bytes cannot be so many macroblocks.
    var huge = Fixture.lossy.file[0..].*;
    huge[26..30].* = "\x40\x1f\x40\x1f".*;
    try testing.expectError(error.CorruptPicture, decode(testing.failing_allocator, &huge, .{}));
}

test "running out of memory" {
    for ([_]Fixture{ .alpha, .random_lossless_1, .animation }) |fixture| {
        try testing.checkAllAllocationFailures(testing.allocator, struct {
            fn run(gpa: std.mem.Allocator, file: []const u8) !void {
                var got = try decode(gpa, file, .{});
                got.deinit(gpa);
            }
        }.run, .{fixture.file});
    }
}
