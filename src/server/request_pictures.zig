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

/// How a model reads pictures.
pub const Reader = struct {
    /// Its own token for a picture in a chat prompt, and those around one.
    token: []const u8,
    start: []const u8,
    end: []const u8,
    /// Pixels along the sides of what one token stands for.
    side: u32,
    /// The most tokens for a picture, as the model was trained, and for one that
    /// is asked for with `detail: "low"`.
    most: u32,
    low: u32 = 256,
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
    .{ .token = "<|patch|>", .start = "<|image_start|>", .end = "<|image_end|>", .side = 28, .most = 4096, .size = resize.gridSize, .filter = .lanczos },
};

/// A picture as a request names it.
pub const Part = struct { url: []const u8 = "", low: bool = false };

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
    for (pictures) |p| gpa.free(p.pixels);
    gpa.free(pictures);
}

/// Decode a request's pictures and bring them to the size at which `reader` sees
/// them.
/// @param room The most tokens they may have together.
/// @param problem Says what is wrong after `error.BadPicture`.
/// @returns Pictures without a place in the prompt yet, for `free`.
pub fn read(gpa: std.mem.Allocator, reader: *const Reader, parts: []const Part, room: u32, problem: *Problem) ![]Picture {
    var list: std.ArrayList(Picture) = .empty;
    errdefer {
        for (list.items) |p| gpa.free(p.pixels);
        list.deinit(gpa);
    }
    try list.ensureTotalCapacityPrecise(gpa, parts.len);
    var tokens: u32 = 0;
    for (parts, 1..) |part, number| {
        const picture = try readOne(gpa, reader, part, number, problem);
        list.appendAssumeCapacity(picture);
        tokens += picture.tokens();
        // Before the next one is decoded: a small file can be a large picture.
        if (tokens > room) return problem.say("The first {d} pictures alone are longer than the context.", .{number});
    }
    return list.toOwnedSlice(gpa);
}

/// One picture is decoded at a time: a large one needs hundreds of megabytes.
var decoding: host_io.Mutex = .{};

fn readOne(gpa: std.mem.Allocator, reader: *const Reader, part: Part, number: usize, problem: *Problem) !Picture {
    decoding.lock();
    defer decoding.unlock();
    const file = try fileOf(gpa, part.url, number, problem);
    defer gpa.free(file);
    var whole = decoder.decode(gpa, file, .{}) catch |err| return switch (err) {
        error.OutOfMemory => |e| e,
        error.UnsupportedPictureFormat => problem.say("Picture {d} is {s}; PNG and JPEG files can be read.", .{ number, decoder.formatName(file) orelse "of an unknown format" }),
        error.PictureTooLarge => problem.say("Picture {d} is too large; the most are 64 million pixels, and 30,000 along a side.", .{number}),
        error.CorruptPicture => problem.say("Picture {d} is damaged or incomplete.", .{number}),
        error.UnsupportedPictureVariant => problem.say("Picture {d} is of a rare kind of {s} that cannot be read.", .{ number, decoder.formatName(file) orelse "file" }),
    };
    defer whole.deinit(gpa);
    const size = reader.size(whole.width, whole.height, reader.side, if (part.low) reader.low else reader.most);
    const columns = size.width / reader.side;
    const rows = size.height / reader.side;
    if (columns * rows > reader.most) return problem.say("Picture {d} is too narrow to be read.", .{number});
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
        return problem.say("Picture {d} has to be in the request itself, as a data:image/png;base64 or data:image/jpeg;base64 URL.", .{number});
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
    try testing.expectError(error.PictureMarks, place(testing.allocator, &.{ 5, 92, 6 }, ids, &list));
    try testing.expectError(error.PictureMarks, place(testing.allocator, &.{ 92, 92, 92 }, ids, &list));
}

/// A grey PNG, 2 pixels wide and 1 high.
const small_png = "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAAAAADRSSBWAAAAC0lEQVR42mPQOAEAARsA8TGtiOcAAAAASUVORK5CYII=";

test "a data URL becomes pixels, and anything else says what is wrong" {
    var problem: Problem = .{};
    const good = [_]Part{ .{ .url = "data:image/png;base64," ++ small_png }, .{ .url = "DATA:image/png;BASE64," ++ small_png, .low = true } };
    const reader = &readers[0];
    const list = try read(testing.allocator, reader, &good, 100, &problem);
    defer free(testing.allocator, list);
    try testing.expectEqual(list[0].columns * list[0].rows * reader.side * reader.side * 3, list[0].pixels.len);
    // The same file at the same size is the same picture.
    try testing.expectEqual(list[0].key, list[1].key);
    for ([_]struct { []const u8, []const u8 }{
        .{ "https://example.com/a.png", "in the request itself" },
        .{ "", "in the request itself" },
        .{ "data:image/png," ++ small_png, "has to be base64" },
        .{ "data:image/png;base64", "no valid base64" },
        .{ "data:image/png;base64,####", "no valid base64" },
        .{ "data:image/png;base64,R0lGODlhAQABAAAAACw=", "is GIF; PNG and JPEG" },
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
