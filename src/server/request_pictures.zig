//! Pictures of a chat request: from its `data:` URLs to what the model reads.
//! @section API Server
//!
//! The parser of the messages puts `mark` where a picture stands, and the chat
//! prompt has the model's own token for one there. `read` makes the pixels, and
//! `place` puts as many tokens in that place as the model reads for the picture.
const std = @import("std");
const host_io = @import("host_io");
pub const Picture = @import("../compute/prompt_pictures.zig").Picture;
const decoder = @import("../image/picture.zig");
const resize = @import("../image/resize.zig");
const Tokenizer = @import("../model/tokenizer.zig").Tokenizer;

/// Stands for a picture in the text of a message. JSON is UTF-8, which never
/// has this byte, so no client can write one.
pub const mark = "\xff";

pub const unsupported = "This model does not read pictures.";

/// How closely the model is to look at a picture. A request's `detail` says it;
/// `auto` is also for one without, and for words that no one knows here.
pub const Detail = enum(u8) {
    low,
    auto,
    high,

    pub fn of(word: ?[]const u8) Detail {
        return std.meta.stringToEnum(Detail, word orelse "") orelse .auto;
    }
};

/// How a model reads pictures.
pub const Reader = struct {
    /// Its own token for a picture in a chat prompt, and those around one.
    token: []const u8,
    start: []const u8,
    end: []const u8,
    /// Pixels along the sides of what one token stands for.
    side: u32,
    /// The most tokens for a picture. `high` is as the model was trained, and
    /// `auto` is less where that would take a prompt seconds longer.
    most: std.EnumArray(Detail, u32),
    /// The size at which it sees a picture, for a width, a height, `side` and the
    /// most tokens, and how the picture gets there.
    size: *const fn (u32, u32, u32, u32) resize.Size,
    filter: resize.Filter,

    /// @returns Null for a model without tokens for pictures.
    pub fn of(tokenizer: *const Tokenizer) ?*const Reader {
        for (&readers) |*r| if (Ids.of(tokenizer, r) != null) return r;
        return null;
    }
};

const readers = [_]Reader{
    // Muse Glimmer 1.5
    .{ .token = "<|patch|>", .start = "<|image_start|>", .end = "<|image_end|>", .side = 28, .most = .init(.{ .low = 256, .auto = 4096, .high = 4096 }), .size = resize.gridSize, .filter = .lanczos },
    // Qwen4
    .{ .token = "<|image_pad|>", .start = "<|vision_start|>", .end = "<|vision_end|>", .side = 32, .most = .init(.{ .low = 256, .auto = 4096, .high = 16384 }), .size = qwenSize, .filter = .bicubic },
};

/// Qwen's models get at least 64 tokens for a picture. One that is too narrow
/// for them has more here than any model reads.
fn qwenSize(width: u32, height: u32, side: u32, most: u32) resize.Size {
    return resize.smartSize(width, height, side, 64, most) catch .{ .width = 1 << 24, .height = side };
}

/// A picture as a request names it.
pub const Part = struct { url: []const u8 = "", detail: Detail = .auto };

/// What is wrong with a request's pictures, for its client.
pub const Problem = struct {
    text: [160]u8 = undefined,
    len: usize = 0,

    pub fn message(self: *const Problem) []const u8 {
        return self.text[0..self.len];
    }

    fn say(self: *Problem, comptime format: []const u8, args: anytype) error{BadPicture} {
        self.len = if (std.fmt.bufPrint(&self.text, format, args)) |text| text.len else |_| 0;
        return error.BadPicture;
    }
};

pub fn free(gpa: std.mem.Allocator, pictures: []const Picture) void {
    for (pictures) |*p| release(gpa, p);
    gpa.free(pictures);
}

fn release(gpa: std.mem.Allocator, picture: *const Picture) void {
    if (picture.source) |source| gpa.destroy(Again.of(source)) else gpa.free(picture.pixels);
}

/// The most bytes of pixels that a request has at once. Where it brings more new
/// pictures, the others are decoded again when the encoder gets to them.
const most_pixels: usize = 1 << 30;

/// Bring a request's pictures to the size at which `reader` sees them. Those that
/// are known from a request before, and more than `most_pixels`, come without pixels.
/// @param parts Live as long as the pictures.
/// @param room The most tokens they may have together.
/// @param problem Says what is wrong after `error.BadPicture`.
/// @returns Pictures without a place in the prompt yet, for `free`.
pub fn read(gpa: std.mem.Allocator, reader: *const Reader, parts: []const Part, room: u32, problem: *Problem) ![]Picture {
    return readKeeping(gpa, reader, parts, room, most_pixels, problem);
}

fn readKeeping(gpa: std.mem.Allocator, reader: *const Reader, parts: []const Part, room: u32, keep: usize, problem: *Problem) ![]Picture {
    var list: std.ArrayList(Picture) = .empty;
    errdefer {
        for (list.items) |*p| release(gpa, p);
        list.deinit(gpa);
    }
    try list.ensureTotalCapacityPrecise(gpa, parts.len);
    var tokens: u32 = 0;
    var pixels: usize = 0;
    for (parts, 1..) |part, number| {
        const picture = try readOne(gpa, reader, part, number, keep -| pixels, problem);
        list.appendAssumeCapacity(picture);
        tokens += picture.tokens();
        pixels += picture.pixels.len;
        // Before the next one is decoded: a small file can be a large picture.
        if (tokens > room) return problem.say("The first {d} pictures alone are longer than the context.", .{number});
    }
    return list.toOwnedSlice(gpa);
}

fn readOne(gpa: std.mem.Allocator, reader: *const Reader, part: Part, number: usize, room: usize, problem: *Problem) !Picture {
    const name = Known.nameOf(reader, part);
    const what = known.get(name) orelse what: {
        const picture = try decode(gpa, reader, part, number, problem);
        const what = Known.What{ .key = picture.key, .columns = picture.columns, .rows = picture.rows };
        known.put(name, what);
        if (picture.pixels.len <= room) return picture;
        gpa.free(picture.pixels);
        break :what what;
    };
    const again = try gpa.create(Again);
    again.* = .{ .reader = reader, .part = part };
    return .{ .key = what.key, .first = 0, .columns = what.columns, .rows = what.rows, .pixels = "", .source = &again.source };
}

/// The pictures that were decoded since the server started. A client sends those
/// of the whole conversation again with every turn, to decode a screenshot takes
/// tens of milliseconds, and an engine that goes on with the conversation needs
/// no more of them than their places in the prompt.
var known: Known = .{};

const Known = struct {
    mutex: host_io.Mutex = .{},
    map: std.AutoHashMapUnmanaged(Name, What) = .empty,

    /// When it is full, all leave: it is a megabyte, and what is in use comes
    /// back with the next turn.
    const most = 8192;

    /// Tells a request's text for a picture, and how it is read, from others.
    const Name = [32]u8;
    const What = struct { key: u128, columns: u32, rows: u32 };

    fn nameOf(reader: *const Reader, part: Part) Name {
        var hash = std.crypto.hash.Blake3.init(.{});
        // No two of `readers` have the same token for a picture.
        hash.update(reader.token);
        hash.update(&.{@backingInt(part.detail)});
        hash.update(part.url);
        var name: Name = undefined;
        hash.final(&name);
        return name;
    }

    fn get(self: *Known, name: Name) ?What {
        self.mutex.lock();
        defer self.mutex.unlock();
        return self.map.get(name);
    }

    /// Without the memory for it, the next turn decodes it again.
    fn put(self: *Known, name: Name, what: What) void {
        self.mutex.lock();
        defer self.mutex.unlock();
        if (self.map.count() >= most) self.map.clearRetainingCapacity();
        self.map.put(std.heap.smp_allocator, name, what) catch {};
    }
};

/// The file of a picture that comes without its pixels, for an encoder that has no
/// rows of it.
const Again = struct {
    source: Picture.Source = .{ .decode = pixelsOf },
    reader: *const Reader,
    part: Part,

    fn of(source: *const Picture.Source) *const Again {
        return @alignCast(@fieldParentPtr("source", source));
    }

    fn pixelsOf(source: *const Picture.Source, gpa: std.mem.Allocator) anyerror![]const u8 {
        var problem: Problem = .{};
        return (try decode(gpa, of(source).reader, of(source).part, 0, &problem)).pixels;
    }
};

/// One picture is decoded at a time: a large one needs hundreds of megabytes.
var decoding: host_io.Mutex = .{};

fn decode(gpa: std.mem.Allocator, reader: *const Reader, part: Part, number: usize, problem: *Problem) !Picture {
    decoding.lock();
    defer decoding.unlock();
    const file = try fileOf(gpa, part.url, number, problem);
    defer gpa.free(file);
    var whole = decoder.decode(gpa, file, .{}) catch |err| return switch (err) {
        error.OutOfMemory => |e| e,
        error.UnsupportedPictureFormat => problem.say("Picture {d} is {s}; PNG, JPEG, WebP and GIF files can be read.", .{ number, decoder.formatName(file) orelse "of an unknown format" }),
        error.PictureTooLarge => problem.say("Picture {d} is too large; the most are 64 million pixels, and 30,000 along a side.", .{number}),
        error.CorruptPicture => problem.say("Picture {d} is damaged or incomplete.", .{number}),
        error.UnsupportedPictureVariant => problem.say("Picture {d} is of a rare kind of {s} that cannot be read.", .{ number, decoder.formatName(file) orelse "file" }),
    };
    defer whole.deinit(gpa);
    const size = reader.size(whole.width, whole.height, reader.side, reader.most.get(part.detail));
    const columns = size.width / reader.side;
    const rows = size.height / reader.side;
    if (columns * rows > reader.most.get(.high)) return problem.say("Picture {d} is too narrow to be read.", .{number});
    const pixels = resize.resample(gpa, whole, size.width, size.height, reader.filter) catch |err| return switch (err) {
        error.OutOfMemory => |e| e,
        error.InvalidPictureSize => problem.say("Picture {d} is damaged or incomplete.", .{number}),
    };
    var hash = std.crypto.hash.Blake3.init(.{});
    hash.update(std.mem.asBytes(&[_]u32{ columns, rows }));
    hash.update(file);
    var key: [16]u8 = undefined;
    hash.final(&key);
    return .{ .key = @bitCast(key), .first = 0, .columns = columns, .rows = rows, .pixels = pixels.rgb };
}

/// The bytes in a `data:` URL.
fn fileOf(gpa: std.mem.Allocator, url: []const u8, number: usize, problem: *Problem) ![]u8 {
    const scheme = "data:";
    if (url.len < scheme.len or !std.ascii.eqlIgnoreCase(url[0..scheme.len], scheme))
        return problem.say("Picture {d} has to be in the request itself: a PNG, JPEG, WebP or GIF file as base64 in a data: URL.", .{number});
    const comma = std.mem.findScalar(u8, url, ',') orelse url.len;
    if (!std.ascii.endsWithIgnoreCase(url[0..comma], ";base64")) return problem.say("Picture {d} has to be base64 in its data: URL.", .{number});
    // Encoders differ in the padding at the end, and some break the lines.
    // (std.base64.standard_no_pad.decoderWithIgnore does have the padding
    // character in Zig 0.17.1, and must not be told to ignore it.)
    const text = url[@min(comma + 1, url.len)..];
    const codec = std.base64.Base64DecoderWithIgnore.init(std.base64.standard_alphabet_chars, null, " \t\r\n=");
    const bytes = try gpa.alloc(u8, codec.calcSizeUpperBound(text.len));
    errdefer gpa.free(bytes);
    const len = codec.decode(bytes, text) catch 0;
    if (len == 0) return problem.say("Picture {d} has no valid base64 data.", .{number});
    return gpa.realloc(bytes, len);
}

/// A reader's three tokens.
pub const Ids = struct {
    picture: u32,
    start: u32,
    end: u32,

    /// @returns Null if the model does not have them.
    pub fn of(tokenizer: *const Tokenizer, reader: *const Reader) ?Ids {
        return .{
            .picture = tokenizer.token_to_id.get(reader.token) orelse return null,
            .start = tokenizer.token_to_id.get(reader.start) orelse return null,
            .end = tokenizer.token_to_id.get(reader.end) orelse return null,
        };
    }
};

/// A chat prompt with the model's own token for a picture at each `mark`.
/// Models that read none get none, and their requests an error of their own.
pub fn withTokens(gpa: std.mem.Allocator, tokenizer: *const Tokenizer, prompt: []const u8) ![]u8 {
    return std.mem.replaceOwned(u8, gpa, prompt, mark, if (Reader.of(tokenizer)) |r| r.token else "");
}

/// For `error.PictureMarks`: a text that has the token too, or a picture where
/// the chat prompt has no place for one.
pub fn unplaced(reader: *const Reader, problem: *Problem) []const u8 {
    problem.say("The places of the pictures are unclear: with pictures, no message may contain the text {s}.", .{reader.token}) catch {};
    return problem.message();
}

/// Put the pictures' tokens where `prompt` has their marks, and tell each
/// picture where it is.
/// @returns The whole prompt, or `error.PictureMarks` if it has not as many marks.
pub fn place(gpa: std.mem.Allocator, prompt: []const u32, ids: Ids, pictures: []Picture) ![]u32 {
    var len = prompt.len + pictures.len;
    for (pictures) |*p| len += p.tokens();
    if (std.mem.countScalar(u32, prompt, ids.picture) != pictures.len) return error.PictureMarks;
    var whole = try std.ArrayList(u32).initCapacity(gpa, len);
    var next: usize = 0;
    for (prompt) |id| {
        if (id != ids.picture) {
            whole.appendAssumeCapacity(id);
            continue;
        }
        const p = &pictures[next];
        next += 1;
        whole.appendAssumeCapacity(ids.start);
        p.first = @intCast(whole.items.len);
        p.token = ids.picture;
        for (whole.addManyAsSliceAssumeCapacity(p.tokens()), 0..) |*to, i| to.* = p.id(@intCast(i));
        whole.appendAssumeCapacity(ids.end);
    }
    return whole.toOwnedSlice(gpa);
}

const testing = std.testing;

test "pictures take their marks' places in the prompt" {
    var list = [_]Picture{
        .{ .key = 1, .first = 0, .columns = 2, .rows = 2, .pixels = "" },
        .{ .key = 2, .first = 0, .columns = 1, .rows = 1, .pixels = "" },
    };
    const ids = Ids{ .picture = 92, .start = 80, .end = 81 };
    const prompt = try place(testing.allocator, &.{ 5, 92, 6, 92 }, ids, &list);
    defer testing.allocator.free(prompt);
    try testing.expectEqual(11, prompt.len);
    try testing.expectEqualSlices(u32, &.{ 5, 80 }, prompt[0..2]);
    try testing.expectEqual(2, list[0].first);
    try testing.expectEqual(list[0].id(3), prompt[5]);
    try testing.expectEqualSlices(u32, &.{ 81, 6, 80, list[1].id(0), 81 }, prompt[6..]);
    try testing.expectEqual(9, list[1].first);
    try testing.expectEqual(92, list[1].token);
    try testing.expectError(error.PictureMarks, place(testing.allocator, &.{ 5, 92, 6 }, ids, &list));
    try testing.expectError(error.PictureMarks, place(testing.allocator, &.{ 92, 92, 92 }, ids, &list));
}

test "known pictures leave all together when there are too many" {
    var list: Known = .{};
    defer list.map.deinit(std.heap.smp_allocator);
    var name: Known.Name = @splat(0);
    for (0..Known.most + 1) |i| {
        std.mem.writeInt(u32, name[0..4], @intCast(i), .little);
        try testing.expectEqual(null, list.get(name));
        list.put(name, .{ .key = i, .columns = 1, .rows = 2 });
        try testing.expectEqual(i, list.get(name).?.key);
    }
    try testing.expectEqual(1, list.map.count());
}

/// Two grey pixels side by side.
const small_png = "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAAAAADRSSBWAAAAC0lEQVR42mPQOAEAARsA8TGtiOcAAAAASUVORK5CYII=";
const small_webp = "UklGRiIAAABXRUJQVlA4TBYAAAAvAQAAAA9wFNCjgB4FdP4DDxWI6H8A";
const small_gif = "R0lGODlhAgABAIAAACgoKMjIyCwAAAAAAgABAAACAkQKADs=";

test "a data URL becomes pixels, and anything else says what is wrong" {
    var problem: Problem = .{};
    const good = [_]Part{ .{ .url = "data:image/png;base64," ++ small_png }, .{ .url = "DATA:image/png;BASE64," ++ small_png, .detail = .low } };
    for (&readers) |*r| {
        const list = try read(testing.allocator, r, &good, 200, &problem);
        defer free(testing.allocator, list);
        try testing.expectEqual(list[0].columns * list[0].rows * r.side * r.side * 3, list[0].pixels.len);
        // The same file at the same size is the same picture.
        try testing.expectEqual(list[0].key, list[1].key);
        // Sent again, they are decoded only for an encoder that asks.
        const again = try read(testing.allocator, r, &good, 200, &problem);
        defer free(testing.allocator, again);
        for (list, again) |*a, *b| {
            try testing.expectEqual(null, a.source);
            try testing.expectEqual(a.key, b.key);
            try testing.expectEqual([2]u32{ a.columns, a.rows }, [2]u32{ b.columns, b.rows });
            try testing.expectEqual(0, b.pixels.len);
            for ([_]*const Picture{ a, b }) |p| {
                const pixels = try p.open(testing.allocator);
                defer p.close(testing.allocator, pixels);
                try testing.expectEqualSlices(u8, a.pixels, pixels);
            }
        }
    }
    const reader = &readers[0];
    {
        // Three new files of the same pixels, and room for those of one.
        const list = try readKeeping(testing.allocator, reader, &.{ .{ .url = "data:;base64," ++ small_png }, .{ .url = "data:;base64," ++ small_webp }, .{ .url = "data:;base64, " ++ small_gif } }, 200, 28 * 28 * 3, &problem);
        defer free(testing.allocator, list);
        try testing.expectEqual(null, list[0].source);
        for (list[1..]) |*p| {
            const pixels = try p.open(testing.allocator);
            defer p.close(testing.allocator, pixels);
            try testing.expectEqual(0, p.pixels.len);
            try testing.expectEqualSlices(u8, list[0].pixels, pixels);
        }
    }
    for ([_]struct { []const u8, []const u8 }{
        .{ "https://example.com/a.png", "in the request itself" },
        .{ "", "in the request itself" },
        .{ "data:image/png," ++ small_png, "has to be base64" },
        .{ "data:image/png;base64", "no valid base64" },
        .{ "data:image/png;base64,####", "no valid base64" },
        .{ "data:image/bmp;base64,Qk0=", "is BMP; PNG, JPEG, WebP and GIF files can be read." },
        .{ "data:image/tiff;base64,SUkqAA==", "is TIFF; PNG" },
        .{ "data:image/svg+xml;base64,PHN2Zy8+", "is SVG; PNG" },
        .{ "data:image/heic;base64,AAAAGGZ0eXBoZWlj", "is HEIC; PNG" },
        .{ "data:image/avif;base64,AAAAGGZ0eXBhdmlm", "is AVIF; PNG" },
        .{ "data:image/png;base64,AAAA", "of an unknown format" },
        .{ "data:image/png;base64," ++ small_png[0..60], "damaged" },
    }) |bad| {
        try testing.expectError(error.BadPicture, read(testing.allocator, reader, &.{.{ .url = bad[0] }}, 100, &problem));
        try testing.expect(std.mem.indexOf(u8, problem.message(), bad[1]) != null);
    }
    try testing.expectError(error.BadPicture, read(testing.allocator, reader, &good, 0, &problem));
    try testing.expect(std.mem.indexOf(u8, problem.message(), "longer than the context") != null);
    try testing.expect(std.mem.endsWith(u8, unplaced(reader, &problem), "the text <|patch|>."));
}

test "Qwen4 sees a picture as at least 64 tokens, and none over 200 times as long as wide" {
    const reader = &readers[1];
    for ([_]struct { [2]u32, ?[]const u8, [2]u32 }{
        .{ .{ 2, 1 }, null, .{ 12, 6 } },
        .{ .{ 1920, 1080 }, "auto", .{ 60, 34 } },
        .{ .{ 1920, 1080 }, "low", .{ 21, 12 } },
        .{ .{ 1920, 1080 }, "high", .{ 60, 34 } },
        .{ .{ 3840, 2160 }, "sharp", .{ 85, 48 } },
        .{ .{ 3840, 2160 }, "high", .{ 120, 68 } },
        .{ .{ 8000, 6000 }, "high", .{ 147, 110 } },
    }) |case| {
        const size = reader.size(case[0][0], case[0][1], reader.side, reader.most.get(.of(case[1])));
        try testing.expectEqual([2]u32{ case[2][0] * reader.side, case[2][1] * reader.side }, [2]u32{ size.width, size.height });
    }
    for (reader.most.values) |most| {
        const size = reader.size(1, 201, reader.side, most);
        try testing.expect(size.width / reader.side * (size.height / reader.side) > reader.most.get(.high));
    }
}
