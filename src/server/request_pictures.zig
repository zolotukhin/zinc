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
    for (pictures) |p| gpa.free(p.pixels);
    gpa.free(pictures);
}

/// Decode a request's pictures, or find them among the last ones, and bring them
/// to the size at which `reader` sees them.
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
    const since = recent.clock.load(.monotonic);
    for (parts, 1..) |part, number| {
        const picture = try readOne(gpa, reader, part, number, since, problem);
        list.appendAssumeCapacity(picture);
        tokens += picture.tokens();
        // Before the next one is decoded: a small file can be a large picture.
        if (tokens > room) return problem.say("The first {d} pictures alone are longer than the context.", .{number});
    }
    return list.toOwnedSlice(gpa);
}

/// One picture is decoded at a time: a large one needs hundreds of megabytes.
var decoding: host_io.Mutex = .{};

/// The pictures that were read last, behind `decoding`. A client sends those of
/// the whole conversation again with every turn, and to decode a screenshot
/// takes tens of milliseconds.
var recent: Recent = .{};

const Recent = struct {
    /// Counts the uses. A request reads it without `decoding`.
    clock: std.atomic.Value(u64) = .init(0),
    list: std.ArrayList(Entry) = .empty,
    most_bytes: usize = 256 << 20,

    const Entry = struct { source: Source, picture: Picture, used: u64 };

    /// Tells a request's text for a picture, and how it is read, from others.
    const Source = [32]u8;

    fn sourceOf(reader: *const Reader, part: Part) Source {
        var hash = std.crypto.hash.Blake3.init(.{});
        // No two of `readers` have the same token for a picture.
        hash.update(reader.token);
        hash.update(&.{@backingInt(part.detail)});
        hash.update(part.url);
        var source: Source = undefined;
        hash.final(&source);
        return source;
    }

    fn get(self: *Recent, source: Source) ?Picture {
        for (self.list.items) |*entry| if (std.mem.eql(u8, &entry.source, &source)) {
            entry.used = self.tick();
            return entry.picture;
        };
        return null;
    }

    /// Keep a copy of `picture`. Those used longest ago make room, but none since
    /// `since`: of a conversation that is too large, a part stays from turn to
    /// turn instead of each picture pushing out the one that comes next.
    fn keep(self: *Recent, gpa: std.mem.Allocator, source: Source, picture: Picture, since: u64) !void {
        while (self.bytes() + picture.pixels.len > self.most_bytes) {
            gpa.free(self.list.swapRemove(self.oldest(since) orelse return).picture.pixels);
        }
        try self.list.ensureUnusedCapacity(gpa, 1);
        var copy = picture;
        copy.pixels = try gpa.dupe(u8, picture.pixels);
        self.list.appendAssumeCapacity(.{ .source = source, .picture = copy, .used = self.tick() });
    }

    fn oldest(self: *const Recent, since: u64) ?usize {
        var found: ?usize = null;
        for (self.list.items, 0..) |entry, i| {
            if (entry.used <= since and (found == null or entry.used < self.list.items[found.?].used)) found = i;
        }
        return found;
    }

    fn bytes(self: *const Recent) usize {
        var sum: usize = 0;
        for (self.list.items) |entry| sum += entry.picture.pixels.len;
        return sum;
    }

    fn tick(self: *Recent) u64 {
        return self.clock.fetchAdd(1, .monotonic) + 1;
    }
};

fn readOne(gpa: std.mem.Allocator, reader: *const Reader, part: Part, number: usize, since: u64, problem: *Problem) !Picture {
    const source = Recent.sourceOf(reader, part);
    decoding.lock();
    defer decoding.unlock();
    if (recent.get(source)) |known| {
        var picture = known;
        picture.pixels = try gpa.dupe(u8, known.pixels);
        return picture;
    }
    const picture = try decode(gpa, reader, part, number, problem);
    // Without the memory for it, the next turn decodes it again.
    recent.keep(std.heap.smp_allocator, source, picture, since) catch {};
    return picture;
}

fn decode(gpa: std.mem.Allocator, reader: *const Reader, part: Part, number: usize, problem: *Problem) !Picture {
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

test "of a conversation with too many pictures, a part stays from turn to turn" {
    const gpa = testing.allocator;
    var list = Recent{ .most_bytes = 10 };
    defer {
        for (list.list.items) |entry| gpa.free(entry.picture.pixels);
        list.list.deinit(gpa);
    }
    const Turn = struct {
        fn found(kept: *Recent, sources: []const u8) !usize {
            const since = kept.clock.load(.monotonic);
            var n: usize = 0;
            for (sources) |i| {
                if (kept.get(@splat(i)) != null) n += 1 else try kept.keep(testing.allocator, @splat(i), .{ .key = i, .first = 0, .columns = 1, .rows = 1, .pixels = "rgb!" }, since);
            }
            return n;
        }
    };
    try testing.expectEqual(0, try Turn.found(&list, &.{ 1, 2, 3, 4 }));
    try testing.expectEqual(2, try Turn.found(&list, &.{ 1, 2, 3, 4 }));
    try testing.expectEqual(2, try Turn.found(&list, &.{ 1, 2, 3, 4, 5 }));
    // Another conversation takes the place of the one before.
    try testing.expectEqual(0, try Turn.found(&list, &.{ 6, 7 }));
    try testing.expectEqual(2, try Turn.found(&list, &.{ 6, 7 }));
    try testing.expectEqual(7, list.get(@splat(7)).?.key);
}

/// A grey PNG, 2 pixels wide and 1 high.
const small_png = "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAAAAADRSSBWAAAAC0lEQVR42mPQOAEAARsA8TGtiOcAAAAASUVORK5CYII=";

test "a data URL becomes pixels, and anything else says what is wrong" {
    var problem: Problem = .{};
    const good = [_]Part{ .{ .url = "data:image/png;base64," ++ small_png }, .{ .url = "DATA:image/png;BASE64," ++ small_png, .detail = .low } };
    for (&readers) |*r| {
        const list = try read(testing.allocator, r, &good, 200, &problem);
        defer free(testing.allocator, list);
        try testing.expectEqual(list[0].columns * list[0].rows * r.side * r.side * 3, list[0].pixels.len);
        // The same file at the same size is the same picture.
        try testing.expectEqual(list[0].key, list[1].key);
        // Sent again, they are not decoded again.
        const known = recent.list.items.len;
        const again = try read(testing.allocator, r, &good, 200, &problem);
        defer free(testing.allocator, again);
        try testing.expectEqual(known, recent.list.items.len);
        for (list, again) |a, b| {
            try testing.expectEqual(a.key, b.key);
            try testing.expectEqualSlices(u8, a.pixels, b.pixels);
            try testing.expect(a.pixels.ptr != b.pixels.ptr);
        }
    }
    const reader = &readers[0];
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
