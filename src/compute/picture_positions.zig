//! Rotary positions of a text with pictures, for models that turn a picture's
//! tokens by their rows and columns (Qwen's interleaved M-RoPE).
//! @section Inference Runtime
//!
//! A token's rotary position is its place in the text until the first picture.
//! All of a picture's tokens have the position at which it begins, and beside
//! it one for their row and one for their column: a third of the frequencies
//! each. The text behind a picture goes on where its longer side ends. That is
//! before the place it has in the caches, by a shift that holds until the next
//! picture.
const std = @import("std");
const Picture = @import("prompt_pictures.zig").Picture;

/// The three positions of a place, as the kernels read them (a `uint4`).
pub const Entry = extern struct { text: u32, row: u32, column: u32, unused: u32 = 0 };

/// Where one text has its pictures.
pub const Positions = struct {
    /// In the text's order.
    spans: std.ArrayList(Span) = .empty,

    const Span = struct {
        first: u32,
        end: u32,
        columns: u32,
        /// The position at which it begins.
        at: u32,
        /// What a position is ahead of its place behind it, modulo 2^32.
        shift: u32,
    };

    pub fn deinit(self: *Positions, gpa: std.mem.Allocator) void {
        self.spans.deinit(gpa);
    }

    /// Take the pictures of another text, in its order. A text without any
    /// needs no memory.
    pub fn set(self: *Positions, gpa: std.mem.Allocator, pictures: []const Picture) !void {
        self.spans.clearRetainingCapacity();
        try self.spans.ensureTotalCapacity(gpa, pictures.len);
        var shift: u32 = 0;
        for (pictures) |*p| {
            const at = p.first +% shift;
            shift = at +% @max(p.rows, p.columns) -% p.end();
            self.spans.appendAssumeCapacity(.{ .first = p.first, .end = p.end(), .columns = p.columns, .at = at, .shift = shift });
        }
    }

    /// Whether a picture has one of the places from `from` up to `end`.
    pub fn touch(self: *const Positions, from: u32, end: u32) bool {
        var i = self.spans.items.len;
        while (i > 0) {
            i -= 1;
            const span = &self.spans.items[i];
            if (span.end <= from) return false;
            if (span.first < end) return true;
        }
        return false;
    }

    /// What the position of the text's token at `place` is ahead of the place,
    /// modulo 2^32. No picture may have the place.
    pub fn shiftAt(self: *const Positions, place: u32) u32 {
        var i = self.spans.items.len;
        while (i > 0) {
            i -= 1;
            const span = &self.spans.items[i];
            if (span.end <= place) return span.shift;
        }
        return 0;
    }

    /// The positions of the places from `from` on.
    pub fn write(self: *const Positions, from: u32, out: []Entry) void {
        var i: usize = 0;
        var shift: u32 = 0;
        for (out, from..) |*entry, at| {
            const place: u32 = @intCast(at);
            while (i < self.spans.items.len and self.spans.items[i].end <= place) : (i += 1) shift = self.spans.items[i].shift;
            if (i < self.spans.items.len and self.spans.items[i].first <= place) {
                const span = &self.spans.items[i];
                const token = place - span.first;
                entry.* = .{ .text = span.at, .row = span.at + token / span.columns, .column = span.at + token % span.columns };
            } else {
                const position = place +% shift;
                entry.* = .{ .text = position, .row = position, .column = position };
            }
        }
    }
};

const testing = std.testing;

fn picture(first: u32, columns: u32, rows: u32) Picture {
    return .{ .key = first, .token = 0, .first = first, .columns = columns, .rows = rows, .pixels = "" };
}

test "the text behind a picture goes on where its longer side ends" {
    var p: Positions = .{};
    defer p.deinit(testing.allocator);
    // Two words, a picture of 3 x 2 tokens, a word, one of 1 x 4, two words.
    try p.set(testing.allocator, &.{ picture(2, 3, 2), picture(9, 1, 4) });
    const expected = [_][3]u32{
        .{ 0, 0, 0 }, .{ 1, 1, 1 }, // words
        .{ 2, 2, 2 }, .{ 2, 2, 3 }, .{ 2, 2, 4 }, // its first row
        .{ 2, 3, 2 }, .{ 2, 3, 3 }, .{ 2, 3, 4 }, // its second row
        .{ 5, 5, 5 }, // the word between
        .{ 6, 6, 6 }, .{ 6, 7, 6 }, .{ 6, 8, 6 }, .{ 6, 9, 6 }, // four rows of one
        .{ 10, 10, 10 }, .{ 11, 11, 11 }, // the words behind
    };
    for (0..expected.len) |from| {
        var out: [expected.len]Entry = undefined;
        p.write(@intCast(from), out[from..]);
        for (out[from..], expected[from..], from..) |got, want, place| {
            try testing.expectEqualSlices(u32, &want, &.{ got.text, got.row, got.column });
            const at: u32 = @intCast(place);
            const pictured = (at >= 2 and at < 8) or (at >= 9 and at < 13);
            try testing.expectEqual(pictured, p.touch(at, at + 1));
            if (!pictured) try testing.expectEqual(want[0], at +% p.shiftAt(at));
        }
    }
    try testing.expect(!p.touch(0, 2));
    try testing.expect(p.touch(0, 3));
    try testing.expect(p.touch(7, 9));
    try testing.expect(!p.touch(8, 9));
    try testing.expect(p.touch(8, 20));
    try testing.expect(!p.touch(13, 1000));
}

test "another text's pictures replace the ones before" {
    var p: Positions = .{};
    defer p.deinit(testing.allocator);
    try p.set(testing.allocator, &.{picture(0, 100, 50)});
    try testing.expectEqual(100, 5000 +% p.shiftAt(5000));
    try p.set(testing.allocator, &.{});
    try testing.expectEqual(0, p.shiftAt(5000));
    try testing.expect(!p.touch(0, 5000));
    // A text without pictures counts its places.
    var out: [3]Entry = undefined;
    p.write(7, &out);
    for (out, 7..) |entry, place| try testing.expectEqual(Entry{ .text = @intCast(place), .row = @intCast(place), .column = @intCast(place) }, entry);
}
