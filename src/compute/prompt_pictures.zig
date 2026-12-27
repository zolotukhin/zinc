//! Pictures in an engine's prompt: what stands for them among its tokens, and
//! the rows that the encoder made of them.
//! @section Inference Runtime
//!
//! A picture is a token for each square of so many pixels. Their ids lie above
//! the vocabulary and come from the picture itself, so a slot that holds the
//! same picture at the same place goes on behind it as behind any other text
//! (held_text.zig). A row that has to run gets its values from the encoder
//! instead of the embedding table.
const std = @import("std");
const buffer = @import("../cuda/buffer.zig");

/// Ids of pictures' tokens begin here, far above any vocabulary.
pub const first_id: u32 = 1 << 31;

pub fn isPicture(id: u32) bool {
    return id >= first_id;
}

/// A picture of a request, at its place in the prompt.
pub const Picture = struct {
    /// Tells it from others: a hash of its file and of the size it is read at.
    key: u128,
    /// The model's own token for a picture. Where a model looks at the words
    /// before a token, each of the picture's tokens counts as this one.
    token: u32 = 0,
    /// Which token of the prompt is its first one.
    first: u32,
    /// Tokens along its sides.
    columns: u32,
    rows: u32,
    /// Its red, green and blue bytes at that size, line by line. A picture that
    /// the server has decoded before comes without them: `open` for the encoder.
    pixels: []const u8,
    /// Set for a picture that comes without its pixels. This, and the file it
    /// decodes, which is in the request's own text, live until the request has
    /// finished.
    source: ?*const Source = null,

    pub const Source = struct {
        decode: *const fn (self: *const Source, gpa: std.mem.Allocator) anyerror![]const u8,
    };

    /// Its pixels, until `close`.
    pub fn open(self: *const Picture, gpa: std.mem.Allocator) ![]const u8 {
        return if (self.source) |source| source.decode(source, gpa) else self.pixels;
    }

    pub fn close(self: *const Picture, gpa: std.mem.Allocator, pixels: []const u8) void {
        if (self.source != null) gpa.free(pixels);
    }

    pub fn tokens(self: *const Picture) u32 {
        return self.columns * self.rows;
    }

    pub fn end(self: *const Picture) u32 {
        return self.first + self.tokens();
    }

    /// The id of its token `i`.
    pub fn id(self: *const Picture, i: u32) u32 {
        return idOf(self.key, i);
    }
};

pub fn idOf(key: u128, i: u32) u32 {
    return first_id | @as(u31, @truncate(std.hash.Wyhash.hash(i, std.mem.asBytes(&key))));
}

/// The picture whose token `id` is at `pos`, if there is one.
pub fn find(pictures: []const Picture, id: u32, pos: u32) ?*const Picture {
    for (pictures) |*p| {
        if (pos >= p.first and pos < p.end()) return if (p.id(pos - p.first) == id) p else null;
    }
    return null;
}

/// The rows of the pictures that were read last, in pinned host memory.
pub const Seen = struct {
    /// Values of a row.
    width: u32,
    list: std.ArrayList(Entry) = .empty,
    /// Counts the uses, for the oldest to leave.
    clock: u64 = 0,

    /// What is kept beside the picture in hand.
    const most_bytes = 256 << 20;

    const Entry = struct { key: u128, rows: []f32, used: u64 };

    pub fn deinit(self: *Seen, gpa: std.mem.Allocator) void {
        for (self.list.items) |entry| buffer.freeHost(entry.rows);
        self.list.deinit(gpa);
    }

    pub fn get(self: *Seen, key: u128) ?[]const f32 {
        for (self.list.items) |*entry| if (entry.key == key) {
            self.clock += 1;
            entry.used = self.clock;
            return entry.rows;
        };
        return null;
    }

    /// Room for a picture's rows, which the caller fills. Those that were used
    /// longest ago make room, but none since `since`.
    pub fn add(self: *Seen, gpa: std.mem.Allocator, key: u128, tokens: u32, since: u64) ![]f32 {
        const values = @as(usize, tokens) * self.width;
        while (self.leaves(values * 4, since)) |i| buffer.freeHost(self.list.swapRemove(i).rows);
        try self.list.ensureUnusedCapacity(gpa, 1);
        const rows = try buffer.allocHost(f32, values);
        self.clock += 1;
        self.list.appendAssumeCapacity(.{ .key = key, .rows = rows, .used = self.clock });
        return rows;
    }

    /// The caller could not fill what `add` gave last.
    pub fn drop(self: *Seen) void {
        buffer.freeHost(self.list.pop().?.rows);
    }

    /// Which entry has to leave for `more` bytes, or null if none has to or may.
    fn leaves(self: *const Seen, more: usize, since: u64) ?usize {
        var sum = more;
        var oldest: ?usize = null;
        for (self.list.items, 0..) |entry, i| {
            sum += entry.rows.len * 4;
            if (entry.used <= since and (oldest == null or entry.used < self.list.items[oldest.?].used)) oldest = i;
        }
        return if (sum > most_bytes) oldest else null;
    }
};

test "a picture's ids come from it, lie above the vocabulary and are found by position" {
    const a = Picture{ .key = 0x1234, .first = 5, .columns = 3, .rows = 2, .pixels = "" };
    const b = Picture{ .key = 0x1235, .first = 20, .columns = 1, .rows = 1, .pixels = "" };
    const both = [_]Picture{ a, b };
    var same: u32 = 0;
    for (0..6) |i| {
        const id = a.id(@intCast(i));
        try std.testing.expect(isPicture(id));
        try std.testing.expectEqual(&both[0], find(&both, id, 5 + @as(u32, @intCast(i))).?);
        same += @intFromBool(id == idOf(b.key, @intCast(i)));
    }
    try std.testing.expectEqual(0, same);
    try std.testing.expectEqual(&both[1], find(&both, b.id(0), 20).?);
    // Another picture's token at that place, a place behind it, and one between the two.
    try std.testing.expectEqual(null, find(&both, b.id(0), 5));
    try std.testing.expectEqual(null, find(&both, a.id(0), 6));
    try std.testing.expectEqual(null, find(&both, a.id(0), 11));
}

test "the pictures used longest ago make room, but none that is needed" {
    var seen = Seen{ .width = 1 };
    const mib = 1 << 20;
    var rows: [4]f32 = undefined;
    defer seen.list.deinit(std.testing.allocator);
    // Entries as large as they claim to be, without the memory.
    for ([_]struct { u128, usize, u64 }{ .{ 1, 100, 1 }, .{ 2, 100, 3 }, .{ 3, 40, 2 } }) |e| {
        var fake: []f32 = &rows;
        fake.len = e[1] * mib / 4;
        try seen.list.append(std.testing.allocator, .{ .key = e[0], .rows = fake, .used = e[2] });
    }
    seen.clock = 3;
    try std.testing.expectEqual(null, seen.leaves(16 * mib, 3));
    try std.testing.expectEqual(0, seen.leaves(17 * mib, 3).?);
    // The first two are older than what is needed; all are newer than clock 0.
    try std.testing.expectEqual(null, seen.leaves(100 * mib, 0));
    // A use makes the first the newest.
    try std.testing.expectEqual(100 * mib / 4, seen.get(1).?.len);
    try std.testing.expectEqual(2, seen.leaves(17 * mib, 4).?);
    try std.testing.expectEqual(null, seen.get(7));
}
