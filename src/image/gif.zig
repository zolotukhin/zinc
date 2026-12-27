//! Decode GIF files.
//! @section API Server
//!
//! Of an animation, only the first frame is shown. It may be smaller than the
//! screen, the area that all frames share, or stand out beyond it. Where it is
//! transparent or leaves the screen open, the result is white.
const std = @import("std");
const picture = @import("picture.zig");
const Picture = picture.Picture;
const DecodeError = picture.DecodeError;

/// Tell a GIF file from others.
/// @param bytes The file, or at least its first six bytes.
/// @returns Whether it is one.
pub fn isGif(bytes: []const u8) bool {
    return std.mem.startsWith(u8, bytes, "GIF87a") or std.mem.startsWith(u8, bytes, "GIF89a");
}

/// Decode the first frame of a GIF file.
/// @param gpa Allocator for the pixels and for the memory used meanwhile.
/// @param bytes The whole file.
/// @param limits The largest size to accept.
/// @returns A picture the caller owns.
pub fn decode(gpa: std.mem.Allocator, bytes: []const u8, limits: picture.Limits) DecodeError!Picture {
    if (!isGif(bytes)) return error.CorruptPicture;
    var reader: Reader = .{ .rest = bytes[6..] };
    const width = try reader.number();
    const height = try reader.number();
    if (width == 0 or height == 0) return error.CorruptPicture;
    try limits.check(width, height);
    const screen_flags = (try reader.take(3))[0];
    const shared_palette = try reader.palette(screen_flags);
    const transparent = try reader.findFrame();

    const left = try reader.number();
    const top = try reader.number();
    const frame_width = try reader.number();
    const frame_height = try reader.number();
    if (frame_width == 0 or frame_height == 0) return error.CorruptPicture;
    try limits.check(frame_width, frame_height);
    const flags = (try reader.take(1))[0];
    const palette = try reader.palette(flags) orelse shared_palette orelse return error.CorruptPicture;
    const indices = try gpa.alloc(u8, @as(usize, frame_width) * frame_height);
    defer gpa.free(indices);
    try decompress(&reader, indices);

    const rgb = try gpa.alloc(u8, @as(usize, width) * height * 3);
    @memset(rgb, 255);
    // An interlaced frame has every eighth row first, then those between them.
    const Pass = struct { usize, usize };
    const passes: []const Pass = if (flags & 0x40 != 0) &.{ .{ 0, 8 }, .{ 4, 8 }, .{ 2, 4 }, .{ 1, 2 } } else &.{.{ 0, 1 }};
    var rows = std.mem.window(u8, indices, frame_width, frame_width);
    for (passes) |pass| {
        var y = top + pass[0];
        while (y < @as(usize, top) + frame_height) : (y += pass[1]) {
            const row = rows.next().?;
            if (y >= height) continue;
            for (row[0..@min(row.len, width -| left)], left..) |index, x| {
                // An index beyond the palette is transparent, too.
                if (index == transparent or index >= palette.len / 3) continue;
                rgb[(y * width + x) * 3 ..][0..3].* = palette[@as(usize, index) * 3 ..][0..3].*;
            }
        }
    }
    return .{ .width = width, .height = height, .rgb = rgb };
}

/// Decompress (LZW) as many bytes as `out` has.
///
/// Each code stands for a single value or for a sequence that has been there
/// before: every code but the first one adds the sequence before it, with one
/// more value, to the table.
fn decompress(reader: *Reader, out: []u8) DecodeError!void {
    const value_bits = (try reader.take(1))[0];
    if (value_bits < 2 or value_bits > 8) return error.CorruptPicture;
    const clear = @as(u16, 1) << @intCast(value_bits);
    const Sequence = struct { at: u32, len: u32 };
    var table: [4096]Sequence = undefined;
    var used: u16 = clear + 2;
    var bits: u5 = @intCast(value_bits + 1);
    var previous: ?Sequence = null;
    var at: usize = 0;
    while (at < out.len) {
        const code = try reader.code(bits);
        if (code == clear) {
            used = clear + 2;
            bits = @intCast(value_bits + 1);
            previous = null;
            continue;
        }
        if (code == clear + 1) return error.CorruptPicture;
        if (previous) |sequence| if (used < table.len) {
            table[used] = .{ .at = sequence.at, .len = sequence.len + 1 };
            used += 1;
            if (used == @as(u16, 1) << @intCast(bits) and bits < 12) bits += 1;
        };
        if (code >= used) return error.CorruptPicture;
        var len: usize = 1;
        if (code < clear) {
            out[at] = @intCast(code);
        } else {
            // The newest sequence ends with the first value of this one.
            const from = table[code].at;
            len = @min(table[code].len, out.len - at);
            for (out[at..][0..len], out[from..][0..len]) |*to, value| to.* = value;
        }
        previous = .{ .at = @intCast(at), .len = @intCast(len) };
        at += len;
    }
}

/// Reads a file from the start to the end.
const Reader = struct {
    rest: []const u8,
    /// Bytes of the current block of compressed data that were not read yet.
    block: usize = 0,
    /// Bits of compressed data that were read, but not used yet.
    window: u32 = 0,
    count: u5 = 0,

    fn take(self: *Reader, len: usize) DecodeError![]const u8 {
        if (len > self.rest.len) return error.CorruptPicture;
        defer self.rest = self.rest[len..];
        return self.rest[0..len];
    }

    fn number(self: *Reader) DecodeError!u16 {
        return std.mem.readInt(u16, (try self.take(2))[0..2], .little);
    }

    /// Red, green and blue of every colour, if `flags` say that they follow.
    fn palette(self: *Reader, flags: u8) DecodeError!?[]const u8 {
        if (flags & 0x80 == 0) return null;
        return try self.take(@as(usize, 6) << @intCast(flags & 7));
    }

    /// Go to the first frame.
    /// @returns The index that stands for transparent pixels, if there is one.
    fn findFrame(self: *Reader) DecodeError!?u8 {
        var transparent: ?u8 = null;
        while (true) switch ((try self.take(1))[0]) {
            ',' => return transparent,
            '!' => {
                const kind = (try self.take(1))[0];
                while (true) {
                    const data = try self.take((try self.take(1))[0]);
                    if (data.len == 0) break;
                    if (kind == 0xf9 and data.len >= 4) transparent = if (data[0] & 1 == 1) data[3] else null;
                }
            },
            else => return error.CorruptPicture,
        };
    }

    /// The next code of the compressed data, which comes in blocks of up to
    /// 255 bytes. The lowest bits are the first ones.
    fn code(self: *Reader, bits: u5) DecodeError!u16 {
        while (self.count < bits) {
            if (self.block == 0) self.block = (try self.take(1))[0];
            if (self.block == 0) return error.CorruptPicture;
            self.block -= 1;
            self.window |= @as(u32, (try self.take(1))[0]) << self.count;
            self.count += 8;
        }
        const value: u16 = @intCast(self.window & (@as(u32, 1) << bits) - 1);
        self.window >>= bits;
        self.count -= bits;
        return value;
    }
};

const testing = std.testing;

/// Small files from other encoders, with the checksum of the pixels that
/// FFmpeg makes of each, over white.
const Fixture = struct {
    file: []const u8,
    width: u32,
    height: u32,
    crc: u32,

    const interlaced: Fixture = .{ .file = @embedFile("testdata/interlaced.gif"), .width = 23, .height = 22, .crc = 0x4de0e716 };
    /// The first frame has transparent pixels and is smaller than the screen.
    const animation: Fixture = .{ .file = @embedFile("testdata/animation.gif"), .width = 40, .height = 32, .crc = 0x6cfcb2e0 };
    const all = [_]Fixture{ interlaced, animation };
};

test "files from other encoders" {
    for (Fixture.all) |fixture| {
        var got = try decode(testing.allocator, fixture.file, .{});
        defer got.deinit(testing.allocator);
        try testing.expectEqual([2]u32{ fixture.width, fixture.height }, [2]u32{ got.width, got.height });
        try testing.expectEqual(fixture.crc, std.hash.Crc32.hash(got.rgb));
    }
}

/// Packs codes into bytes.
const Packer = struct {
    bytes: std.ArrayList(u8) = .empty,
    window: u32 = 0,
    count: u5 = 0,

    fn put(self: *Packer, arena: std.mem.Allocator, code: u32, bits: u5) !void {
        self.window |= code << self.count;
        self.count += bits;
        while (self.count >= 8) : (self.count -= 8) {
            try self.bytes.append(arena, @truncate(self.window));
            self.window >>= 8;
        }
    }
};

/// Compress values, and divide the result into blocks of so many bytes. When
/// the table is full, there is a new one, or the old one stays.
fn compress(arena: std.mem.Allocator, value_bits: u5, values: []const u8, block: usize, renew: bool) ![]const u8 {
    const clear = @as(u32, 1) << value_bits;
    var codes: Packer = .{};
    var table: std.StringHashMapUnmanaged(u32) = .empty;
    var bits = value_bits + 1;
    var at: usize = 0;
    while (at < values.len) {
        try codes.put(arena, clear, bits);
        table.clearRetainingCapacity();
        var used = clear + 2;
        bits = value_bits + 1;
        while (at < values.len and (used < 4096 or !renew)) {
            var len: usize = 1;
            var code: u32 = values[at];
            while (at + len < values.len) : (len += 1) code = table.get(values[at..][0 .. len + 1]) orelse break;
            try codes.put(arena, code, bits);
            // Who reads this learns the new sequence with the next code.
            if (used == @as(u32, 1) << bits and bits < 12) bits += 1;
            if (used < 4096 and at + len < values.len) {
                try table.put(arena, values[at..][0 .. len + 1], used);
                used += 1;
            }
            at += len;
        }
    }
    try codes.put(arena, clear + 1, bits);
    try codes.put(arena, 0, 7);
    var out: std.ArrayList(u8) = .empty;
    try out.append(arena, value_bits);
    var blocks = std.mem.window(u8, codes.bytes.items, block, block);
    while (blocks.next()) |data| try out.print(arena, "{c}{s}", .{ @as(u8, @intCast(data.len)), data });
    try out.append(arena, 0);
    return out.items;
}

test "codes of all sizes" {
    var prng: std.Random.DefaultPrng = .init(1);
    const random = prng.random();
    for (2..9) |value_bits| for ([_]usize{ 1, 255 }, [_]bool{ true, false }) |block, renew| {
        errdefer std.debug.print("{d} bits, new tables: {}\n", .{ value_bits, renew });
        var arena: std.heap.ArenaAllocator = .init(testing.allocator);
        defer arena.deinit();
        // Enough for several tables, with sequences of many lengths.
        const values = try arena.allocator().alloc(u8, 30_000);
        for (values, 0..) |*value, i| {
            value.* = if (i > 0 and random.uintLessThan(u8, 3) == 0) values[i - 1] else random.int(u8) >> @intCast(8 - value_bits);
        }
        const got = try arena.allocator().alloc(u8, values.len);
        var reader: Reader = .{ .rest = try compress(arena.allocator(), @intCast(value_bits), values, block, renew) };
        try decompress(&reader, got);
        try testing.expectEqualSlices(u8, values, got);
    };
    // Without a clear code at the start: 1 and the new sequence of two.
    var reader: Reader = .{ .rest = "\x02\x01\x31" };
    var got: [3]u8 = undefined;
    try decompress(&reader, &got);
    try testing.expectEqualSlices(u8, "\x01\x01\x01", &got);
}

test "frames of all kinds on a screen" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    // The screen has 4x3 pixels. Colours 0 to 3 are in its palette, colours 4
    // to 7 in that of a frame which has one, and a dot stands for white.
    const Case = struct { frame: [4]u8 = .{ 0, 0, 4, 3 }, flags: u8 = 0, transparent: ?u8 = null, values: []const u8, want: *const [12]u8 };
    for ([_]Case{
        .{ .values = "012312302301", .want = "0123" ++ "1230" ++ "2301" },
        .{ .values = "012312302301", .want = "4567" ++ "5674" ++ "6745", .flags = 0x81 },
        .{ .values = "000022221111", .want = "0000" ++ "1111" ++ "2222", .flags = 0x40 },
        // The order of seven rows is 0, 4, 2, 6, 1, 3, 5.
        .{ .values = "0000" ++ "333333333333" ++ "111122222222", .want = "...." ++ "0000" ++ "1111", .flags = 0x40, .frame = .{ 0, 1, 4, 7 } },
        .{ .values = "012312302301", .want = "01.3" ++ "1.30" ++ ".301", .transparent = 2 },
        // An index that the palette does not have.
        .{ .values = "012712302301", .want = "012." ++ "1230" ++ "2301" },
        // Smaller than the screen, partly beyond it, and nowhere on it.
        .{ .values = "1223", .want = "...." ++ ".12." ++ ".23.", .frame = .{ 1, 1, 2, 2 } },
        .{ .values = "123321", .want = "...." ++ "...." ++ "..12", .frame = .{ 2, 2, 3, 2 } },
        .{ .values = "1", .want = "...." ++ "...." ++ "....", .frame = .{ 4, 3, 1, 1 } },
    }, 0..) |case, i| {
        errdefer std.debug.print("case {d}\n", .{i});
        const values = try arena.dupe(u8, case.values);
        for (values) |*value| value.* -= '0';
        var got = try decode(testing.allocator, try std.mem.concat(arena, u8, &.{
            "GIF89a\x04\x00\x03\x00\x81\x00\x00" ++ "\x00\x00\x00\x11\x11\x11\x22\x22\x22\x33\x33\x33",
            &.{ '!', 0xf9, 4, @intFromBool(case.transparent != null), 0, 0, case.transparent orelse 0, 0 },
            "!\xfe\x04text\x01s\x00",
            &.{ ',', case.frame[0], 0, case.frame[1], 0, case.frame[2], 0, case.frame[3], 0, case.flags },
            if (case.flags & 0x80 != 0) "\x44\x44\x44\x55\x55\x55\x66\x66\x66\x77\x77\x77" else "",
            try compress(arena, 3, values, 255, true),
        }), .{});
        defer got.deinit(testing.allocator);
        try testing.expectEqual([2]u32{ 4, 3 }, [2]u32{ got.width, got.height });
        for (case.want, 0..) |want, at| {
            const grey: u8 = if (want == '.') 255 else (want - '0') * 0x11;
            try testing.expectEqual(@as([3]u8, @splat(grey)), got.rgb[at * 3 ..][0..3].*);
        }
    }
}

test "damaged files are refused" {
    // Cut off anywhere before the last pixel.
    const file = Fixture.interlaced.file;
    for (0..file.len - 4) |len| {
        try testing.expectError(error.CorruptPicture, decode(testing.allocator, file[0..len], .{}));
    }

    const screen = "GIF89a\x01\x00\x01\x00";
    const palette = "\x80\x00\x00\x10\x20\x30\x40\x50\x60";
    const frame = ",\x00\x00\x00\x00\x01\x00\x01\x00\x00";
    var got = try decode(testing.allocator, screen ++ palette ++ frame ++ "\x02\x01\x44", .{});
    defer got.deinit(testing.allocator);
    try testing.expectEqualStrings("\x10\x20\x30", got.rgb);
    for ([_][]const u8{
        // No width, no height, no palette, no frame, something unknown.
        "GIF89a\x00\x00\x01\x00" ++ palette ++ frame ++ "\x02\x01\x44",
        "GIF89a\x01\x00\x00\x00" ++ palette ++ frame ++ "\x02\x01\x44",
        screen ++ palette ++ ",\x00\x00\x00\x00\x00\x00\x01\x00\x00\x02\x01\x44",
        screen ++ palette ++ ",\x00\x00\x00\x00\x01\x00\x00\x00\x00\x02\x01\x44",
        screen ++ "\x00\x00\x00" ++ frame ++ "\x02\x01\x44",
        screen ++ palette ++ ";",
        screen ++ palette ++ "\x00" ++ frame ++ "\x02\x01\x44",
        // Codes of 2 and of 10 bits, no codes, one that stands for nothing,
        // and the end before the first pixel.
        screen ++ palette ++ frame ++ "\x01\x01\x44",
        screen ++ palette ++ frame ++ "\x09\x02\x44\x44",
        screen ++ palette ++ frame ++ "\x02\x00",
        screen ++ palette ++ frame ++ "\x02\x01\x34",
        screen ++ palette ++ frame ++ "\x02\x01\x2c",
    }, 0..) |bad, i| {
        errdefer std.debug.print("file {d}\n", .{i});
        try testing.expectError(error.CorruptPicture, decode(testing.allocator, bad, .{}));
    }
}

test "random damage does no harm" {
    var prng: std.Random.DefaultPrng = .init(1);
    const random = prng.random();
    var decoded: usize = 0;
    for (Fixture.all) |fixture| for (0..1000) |_| {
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
    const file = Fixture.animation.file;
    try testing.expectError(error.PictureTooLarge, decode(testing.failing_allocator, file, .{ .max_side = 39 }));
    try testing.expectError(error.PictureTooLarge, decode(testing.failing_allocator, file, .{ .max_pixels = 40 * 32 - 1 }));
    // A frame can be larger than the screen.
    const frame = "GIF89a\x01\x00\x01\x00\x80\x00\x00\x10\x20\x30\x40\x50\x60,\x00\x00\x00\x00\xff\xff\xff\xff\x00\x02";
    try testing.expectError(error.PictureTooLarge, decode(testing.failing_allocator, frame, .{}));
}

test "running out of memory" {
    try testing.checkAllAllocationFailures(testing.allocator, struct {
        fn run(gpa: std.mem.Allocator) !void {
            var got = try decode(gpa, Fixture.animation.file, .{});
            got.deinit(gpa);
        }
    }.run, .{});
}
