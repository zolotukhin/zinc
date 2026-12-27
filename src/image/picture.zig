//! Turn the PNG, JPEG, WebP or GIF bytes of a chat request into RGB pixels.
//! @section API Server
//!
//! `decode` recognises a picture by its first bytes, never by a file name or a
//! declared type. What comes back is always tightly packed 8-bit RGB: grey and
//! palette pictures are expanded, transparent pixels are blended over white,
//! and a photo that carries an EXIF orientation is turned upright. Of an
//! animation, the first frame counts.
//! `resize.zig` then brings it to the size the vision model wants.
//!
//! The bytes come from the network and a ReleaseFast build checks nothing by
//! itself. So the decoders check every length, index and size where they read
//! it, and report a file that lies about itself as `error.CorruptPicture`.
const std = @import("std");
const gif = @import("gif.zig");
const jpeg = @import("jpeg.zig");
const png = @import("png.zig");
const resize = @import("resize.zig");
const webp = @import("webp.zig");

/// A decoded picture that owns its pixels.
pub const Picture = struct {
    width: u32,
    height: u32,
    /// Red, green and blue bytes of every pixel, rows from top to bottom,
    /// without padding: `width * height * 3` bytes.
    rgb: []u8,

    /// Free the pixels.
    /// @param gpa The allocator the picture was made with.
    pub fn deinit(self: *Picture, gpa: std.mem.Allocator) void {
        gpa.free(self.rgb);
        self.* = undefined;
    }
};

/// The largest picture `decode` accepts, checked against the file's header
/// before any memory is reserved for its pixels.
///
/// While it decodes, a picture takes at most about 9 bytes of memory per pixel
/// (a progressive CMYK JPEG). A usual photo takes 4.5 to 6; a PNG takes 3 and a
/// copy of its compressed data.
pub const Limits = struct {
    max_pixels: u64 = 64 << 20,
    max_side: u32 = 30_000,

    /// Compare the size a header announces with the limits.
    /// @param width Pixels per row.
    /// @param height Rows.
    pub fn check(self: Limits, width: u32, height: u32) error{PictureTooLarge}!void {
        if (width > self.max_side or height > self.max_side) return error.PictureTooLarge;
        if (@as(u64, width) * height > self.max_pixels) return error.PictureTooLarge;
    }
};

/// Why a picture could not be decoded. Each has a message of its own for the
/// person who sent it, so the names do not collide with the server's errors.
pub const DecodeError = error{
    /// None of the four. `formatName` may tell what it is.
    UnsupportedPictureFormat,
    /// Wider, higher or with more pixels than the limits allow.
    PictureTooLarge,
    /// Damaged, cut short, or not what its header says.
    CorruptPicture,
    /// A valid file of a kind that is not implemented: a JPEG with 12-bit
    /// samples, arithmetic coding or lossless compression, for example.
    UnsupportedPictureVariant,
    OutOfMemory,
};

/// Decode a PNG, JPEG, WebP or GIF file into RGB.
/// @param gpa Allocator for the pixels and for the memory used meanwhile.
/// @param bytes The whole file.
/// @param limits The largest size to accept.
/// @returns A picture the caller frees with `Picture.deinit`.
pub fn decode(gpa: std.mem.Allocator, bytes: []const u8, limits: Limits) DecodeError!Picture {
    if (std.mem.startsWith(u8, bytes, png.signature)) return png.decode(gpa, bytes, limits);
    if (std.mem.startsWith(u8, bytes, jpeg.signature)) return jpeg.decode(gpa, bytes, limits);
    if (gif.isGif(bytes)) return gif.decode(gpa, bytes, limits);
    if (webp.isWebp(bytes)) return webp.decode(gpa, bytes, limits);
    return error.UnsupportedPictureFormat;
}

/// Name the format of a file by its first bytes, so that a message can say
/// what was sent instead of one that can be read.
/// @param bytes The file, or at least its first few hundred bytes.
/// @returns A short name for people, or null for anything unknown.
pub fn formatName(bytes: []const u8) ?[]const u8 {
    const Magic = struct { []const u8, []const u8 };
    for ([_]Magic{
        .{ png.signature, "PNG" },
        .{ jpeg.signature, "JPEG" },
        .{ "BM", "BMP" },
        .{ "II*\x00", "TIFF" },
        .{ "MM\x00*", "TIFF" },
        .{ "II+\x00", "TIFF" }, // files over 4 GiB
        .{ "MM\x00+", "TIFF" },
        .{ "%PDF-", "PDF" },
    }) |magic| {
        if (std.mem.startsWith(u8, bytes, magic[0])) return magic[1];
    }
    if (gif.isGif(bytes)) return "GIF";
    if (webp.isWebp(bytes)) return "WebP";
    if (bytes.len >= 12 and std.mem.eql(u8, bytes[4..8], "ftyp")) return mediaBrand(bytes);
    if (isSvg(bytes)) return "SVG";
    return null;
}

/// Tell HEIC and AVIF from the videos that use the same container. The file
/// starts with a box that names its brand and those it is compatible with.
fn mediaBrand(bytes: []const u8) ?[]const u8 {
    const box = bytes[0..@min(bytes.len, std.mem.readInt(u32, bytes[0..4], .big), 4096)];
    var name: ?[]const u8 = null;
    var brands = std.mem.window(u8, box[@min(box.len, 8)..], 4, 4);
    while (brands.next()) |brand| {
        for ([_][]const u8{ "avif", "avis" }) |avif| {
            if (std.mem.eql(u8, brand, avif)) return "AVIF";
        }
        for ([_][]const u8{ "heic", "heix", "heim", "heis", "hevc", "hevx", "mif1", "msf1" }) |heic| {
            if (std.mem.eql(u8, brand, heic)) name = "HEIC";
        }
    }
    return name;
}

/// SVG is text: the element comes first, or after an XML declaration, a
/// document type or a comment.
fn isSvg(bytes: []const u8) bool {
    const bom = "\xef\xbb\xbf";
    const text = std.mem.trimStart(u8, if (std.mem.startsWith(u8, bytes, bom)) bytes[bom.len..] else bytes, " \t\r\n");
    if (!std.mem.startsWith(u8, text, "<")) return false;
    return std.mem.find(u8, text[0..@min(text.len, 4096)], "<svg") != null;
}

/// Show a colour that is not opaque on a white page.
/// @param colour Red, green and blue, not yet multiplied by `alpha`.
/// @param alpha From 0 (only the page is seen) to 255.
/// @returns The colour that is seen.
pub fn overWhite(colour: [3]u8, alpha: u32) [3]u8 {
    var out: [3]u8 = undefined;
    // At most 255 * 255 + 127, so the quotient fits a byte.
    for (&out, colour) |*o, c| o.* = @truncate((c * alpha + 255 * (255 - alpha) + 127) / 255);
    return out;
}

/// Where the pixels of a photo go so that it stands upright. All steps count
/// pixels in the finished picture, which is as wide as the stored one is high
/// for the orientations from 5 on.
pub const Placement = struct {
    origin: isize,
    along_row: isize,
    along_column: isize,

    /// @param orientation The EXIF orientation, 1 to 8.
    /// @param stored_width Pixels per row in the file.
    /// @param stored_height Rows in the file.
    pub fn init(orientation: u8, stored_width: usize, stored_height: usize) Placement {
        const w: isize = @intCast(stored_width);
        const h: isize = @intCast(stored_height);
        return switch (orientation) {
            2 => .{ .origin = w - 1, .along_row = -1, .along_column = w },
            3 => .{ .origin = w * h - 1, .along_row = -1, .along_column = -w },
            4 => .{ .origin = w * (h - 1), .along_row = 1, .along_column = -w },
            5 => .{ .origin = 0, .along_row = h, .along_column = 1 },
            6 => .{ .origin = h - 1, .along_row = h, .along_column = -1 },
            7 => .{ .origin = w * h - 1, .along_row = -h, .along_column = -1 },
            8 => .{ .origin = h * (w - 1), .along_row = -h, .along_column = 1 },
            else => .{ .origin = 0, .along_row = 1, .along_column = w },
        };
    }

    /// Put a row of the file where it belongs.
    /// @param rgb The finished picture.
    /// @param pixels The row.
    /// @param y Its number in the file.
    pub fn put(self: Placement, rgb: []u8, pixels: []const u8, y: usize) void {
        var at = self.origin + self.along_column * @as(isize, @intCast(y));
        for (0..pixels.len / 3) |x| {
            rgb[@as(usize, @intCast(at)) * 3 ..][0..3].* = pixels[x * 3 ..][0..3].*;
            at += self.along_row;
        }
    }
};

/// Find the orientation in EXIF data.
/// @param tiff The data, without a name before them. They look like a TIFF file.
/// @returns The tag (1 to 8). Null if there is none or if the data are
/// damaged: the picture is fine without it.
pub fn exifOrientation(tiff: []const u8) ?u8 {
    if (tiff.len < 8) return null;
    const endian: std.builtin.Endian = if (std.mem.startsWith(u8, tiff, "II*\x00")) .little else if (std.mem.startsWith(u8, tiff, "MM\x00*")) .big else return null;
    const directory = std.mem.readInt(u32, tiff[4..8], endian);
    if (directory > tiff.len - 2) return null;
    const count = std.mem.readInt(u16, tiff[directory..][0..2], endian);
    var entries = std.mem.window(u8, tiff[directory + 2 ..], 12, 12);
    for (0..count) |_| {
        const entry = entries.next() orelse return null;
        if (entry.len < 12) return null;
        const tag = std.mem.readInt(u16, entry[0..2], endian);
        const kind = std.mem.readInt(u16, entry[2..4], endian);
        const values = std.mem.readInt(u32, entry[4..8], endian);
        if (tag != 0x0112 or kind != 3 or values != 1) continue;
        const orientation = std.mem.readInt(u16, entry[8..10], endian);
        return if (orientation >= 1 and orientation <= 8) @intCast(orientation) else null;
    }
    return null;
}

test {
    _ = gif;
    _ = jpeg;
    _ = png;
    _ = resize;
    _ = webp;
}

const testing = std.testing;

test "the first bytes decide about the decoder" {
    for ([_][]const u8{
        @embedFile("testdata/filters.png"),
        @embedFile("testdata/2x2.jpg"),
        @embedFile("testdata/palette_8bit.webp"),
        @embedFile("testdata/interlaced.gif"),
    }) |file| {
        var got = try decode(testing.allocator, file, .{});
        defer got.deinit(testing.allocator);
        try testing.expectEqual([2]u32{ 23, 22 }, [2]u32{ got.width, got.height });
        try testing.expectEqual(23 * 22 * 3, got.rgb.len);
        try testing.expectError(error.PictureTooLarge, decode(testing.failing_allocator, file, .{ .max_side = 20 }));
        // Enough to know the format, but there is no picture.
        try testing.expectError(error.CorruptPicture, decode(testing.failing_allocator, file[0..12], .{}));
    }
    for ([_][]const u8{ "", "\x89PN", "\xff\xd8", "GIF88a", "RIFF\x04\x00\x00\x00WAVE", "<svg/>", "hello" }) |file| {
        try testing.expectError(error.UnsupportedPictureFormat, decode(testing.failing_allocator, file, .{}));
    }
}

test "names of the formats people send" {
    for ([_]struct { []const u8, ?[]const u8 }{
        .{ @embedFile("testdata/filters.png"), "PNG" },
        .{ @embedFile("testdata/2x2.jpg"), "JPEG" },
        .{ "GIF89a\x01\x00\x01\x00", "GIF" },
        .{ "GIF87a\x01\x00\x01\x00", "GIF" },
        .{ "BM\x3a\x00\x00\x00", "BMP" },
        .{ "II*\x00\x08\x00\x00\x00", "TIFF" },
        .{ "MM\x00*\x00\x00\x00\x08", "TIFF" },
        .{ "%PDF-1.7\n", "PDF" },
        .{ "RIFF\x24\x00\x00\x00WEBPVP8 ", "WebP" },
        .{ "RIFF\x24\x00\x00\x00WAVEfmt ", null },
        .{ "\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic", "HEIC" },
        .{ "\x00\x00\x00\x1cftypmif1\x00\x00\x00\x00mif1avifmiaf", "AVIF" },
        .{ "\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isommp41", null },
        // Boxes that lie about their length.
        .{ "\xff\xff\xff\xffftypheic", "HEIC" },
        .{ "\x00\x00\x00\x01ftypheic", null },
        .{ "<svg xmlns=\"http://www.w3.org/2000/svg\"/>", "SVG" },
        .{ "\xef\xbb\xbf \r\n<?xml version=\"1.0\"?>\n<!-- by hand -->\n<svg/>", "SVG" },
        .{ "<!doctype html><title>404</title>", null },
        .{ "a text about <svg>", null },
        .{ "", null },
    }) |case| {
        const name = formatName(case[0]);
        errdefer std.debug.print("{any} for {any}\n", .{ name, case[0] });
        if (case[1]) |want| try testing.expectEqualStrings(want, name orelse "nothing") else try testing.expectEqual(null, name);
        // However little of the file there is, it must not read beyond that.
        for (0..@min(case[0].len, 40)) |len| _ = formatName(case[0][0..len]);
    }
}

test "limits" {
    const limits: Limits = .{ .max_pixels = 1000, .max_side = 100 };
    try limits.check(100, 10);
    try testing.expectError(error.PictureTooLarge, limits.check(101, 1));
    try testing.expectError(error.PictureTooLarge, limits.check(1, 101));
    try testing.expectError(error.PictureTooLarge, limits.check(77, 13));
    const most = std.math.maxInt(u32);
    try testing.expectError(error.PictureTooLarge, (Limits{ .max_side = most }).check(most, most));
}
