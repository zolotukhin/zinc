//! Prompt-lookup drafting: when a sequence's recent tokens already occurred
//! earlier in it (code being edited, quoted text, repeated structure), the
//! tokens that followed that occurrence are likely to follow again. Drafts
//! found this way cost no model work; the target still verifies every one.
const std = @import("std");

/// An earlier occurrence of a sequence's suffix.
pub const Match = struct {
    /// Matched suffix length in tokens.
    len: u32,
    /// Index of the first token after the earlier occurrence.
    start: usize,
};

/// Find the longest earlier occurrence of `seq`'s suffix, from `min_len` to
/// `max_len` tokens long, among occurrences that end in the last `window`
/// tokens before the final one. Ties go to the most recent occurrence.
/// @param seq Committed tokens, the newest last.
/// @param min_len Shortest suffix worth reporting (at least 1).
/// @param max_len Longest suffix compared; the scan stops at the first occurrence this long.
/// @param window How far back occurrences may end.
/// @returns The match, or null when no occurrence reaches `min_len`.
pub fn findSuffixMatch(seq: []const u32, min_len: u32, max_len: u32, window: usize) ?Match {
    const n = seq.len;
    if (n < 2 or min_len == 0 or max_len < min_len) return null;
    const last = seq[n - 1];
    var best: ?Match = null;
    const lo = (n - 1) -| window;
    var e = n - 1;
    const Some = @Vector(16, u32);
    while (e > lo) {
        // Most of a text is not its last token.
        while (e - lo >= 16 and !@reduce(.Or, @as(Some, seq[e - 16 ..][0..16].*) == @as(Some, @splat(last)))) e -= 16;
        if (e == lo) break;
        e -= 1;
        if (seq[e] != last) continue;
        var k: u32 = 1;
        while (k < max_len and k <= e and seq[e - k] == seq[n - 1 - k]) : (k += 1) {}
        if (k >= min_len and (best == null or k > best.?.len)) {
            best = .{ .len = k, .start = e + 1 };
            if (k == max_len) break;
        }
    }
    return best;
}

/// Copy the continuation of `match` into `out`. A continuation that reaches
/// the end of `seq` repeats from the tokens already drafted, so a periodic
/// pattern keeps going.
/// @returns The number of tokens written: `out.len`.
pub fn copyContinuation(seq: []const u32, match: Match, out: []u32) usize {
    std.debug.assert(match.start < seq.len);
    for (out, 0..) |*o, i| {
        const src = match.start + i;
        o.* = if (src < seq.len) seq[src] else out[src - seq.len];
    }
    return out.len;
}

/// Long copies, for a model that checks 64 tokens in the time it takes to
/// draft and check 16: one pays even if only a third of it is right.
///
/// How sure a copy is comes from 427 of them in recorded replies (chat, code,
/// edits, summaries): the first token was right in 95 of 100, 16 in 61 and 63
/// in 22; after a copy that was right to its end in 100, 84 and 64.
pub const LongCopies = struct {
    /// Tokens at the end of the text that must have occurred before.
    least: u32 = shortest,
    /// Whether the last copy was right to its end.
    whole: bool = false,

    const shortest = 8;
    const window = 1 << 17;

    /// How likely a copy's first token is right, and each next one if the one before it is.
    pub const Chances = struct { first: f32, next: f32 };

    /// Fill `out` with what followed the longest earlier occurrence of the end of `text`.
    /// @returns Null if there is none that is long enough.
    pub fn find(self: *LongCopies, text: []const u32, out: []u32) ?Chances {
        const match = findSuffixMatch(text, self.least, 128, window) orelse {
            self.whole = false;
            return null;
        };
        _ = copyContinuation(text, match, out);
        return if (self.whole) .{ .first = 0.99, .next = 0.985 } else .{ .first = 0.92, .next = 0.96 };
    }

    /// The first `right` of `checked` copied tokens were. After a copy that broke
    /// off early the next one needs a longer match.
    pub fn learn(self: *LongCopies, checked: u32, right: u32) void {
        self.whole = right == checked;
        if (self.whole or right >= 16) {
            self.least = shortest;
        } else if (right < 8) {
            self.least = @min(2 * self.least, 64);
        }
    }
};

test "a long copy that fails early makes the next one need more" {
    // Two stretches of 30 tokens, the second a copy of the first so far.
    var text: [130]u32 = undefined;
    for (&text, 0..) |*t, i| t.* = @intCast(if (i < 100) i else i - 80);
    var out: [40]u32 = undefined;
    var copies: LongCopies = .{};
    const unsure = copies.find(&text, &out).?;
    for (out, 50..) |t, want| try std.testing.expectEqual(@as(u32, @intCast(want)), t);
    copies.learn(40, 40);
    try std.testing.expect(copies.find(&text, &out).?.next > unsure.next);
    copies.learn(40, 3);
    try std.testing.expectEqual(unsure, copies.find(&text, &out).?);
    // 30 tokens match: enough for 16, not for 32.
    copies.learn(40, 0);
    try std.testing.expectEqual(@as(?LongCopies.Chances, null), copies.find(&text, &out));
    copies.learn(40, 20);
    try std.testing.expect(copies.find(&text, &out) != null);
    try std.testing.expectEqual(@as(?LongCopies.Chances, null), copies.find(text[0..90], &out));
}

test "prompt lookup finds what a plain search finds" {
    var random = std.Random.DefaultPrng.init(5);
    const r = random.random();
    var text: [300]u32 = undefined;
    for (0..400) |round| {
        const kinds: u32 = if (round % 2 == 0) 3 else 40;
        for (&text) |*t| t.* = r.uintLessThan(u32, kinds);
        const seq = text[0 .. 2 + r.uintLessThan(usize, 298)];
        const least = 1 + r.uintLessThan(u32, 4);
        const most = least + r.uintLessThan(u32, 8);
        const window = 1 + r.uintLessThan(usize, 320);
        var want: ?Match = null;
        var end = seq.len - 1;
        while (end > (seq.len - 1) -| window) : (end -= 1) {
            var len: u32 = 0;
            while (len < most and len < end and seq[end - 1 - len] == seq[seq.len - 1 - len]) len += 1;
            if (len >= least and (want == null or len > want.?.len)) want = .{ .len = len, .start = end };
        }
        try std.testing.expectEqual(want, findSuffixMatch(seq, least, most, window));
    }
}

test "prompt lookup prefers the longest, then the most recent occurrence" {
    const seq = [_]u32{ 1, 2, 3, 9, 7, 2, 3, 8, 1, 2, 3, 5, 2, 3 };
    // "2 3" also ends at 2, 6 and 10, never preceded by 5: the most recent
    // occurrence (ending at 10) wins.
    const m = findSuffixMatch(&seq, 2, 32, 1 << 20).?;
    try std.testing.expectEqual(@as(u32, 2), m.len);
    try std.testing.expectEqual(@as(usize, 11), m.start);

    const seq2 = [_]u32{ 4, 1, 2, 3, 6, 9, 1, 2, 3, 7, 4, 1, 2, 3 };
    // "4 1 2 3" occurred at 0..3; "1 2 3" also at 6..8. The longer one wins.
    const m2 = findSuffixMatch(&seq2, 2, 32, 1 << 20).?;
    try std.testing.expectEqual(@as(u32, 4), m2.len);
    try std.testing.expectEqual(@as(usize, 4), m2.start);
    var out: [3]u32 = undefined;
    _ = copyContinuation(&seq2, m2, &out);
    try std.testing.expectEqualSlices(u32, &.{ 6, 9, 1 }, &out);

    try std.testing.expect(findSuffixMatch(&seq2, 5, 32, 1 << 20) == null);
    // The window excludes the occurrence at 0..3, leaving "1 2 3" at 6..8.
    const m3 = findSuffixMatch(&seq2, 2, 32, 6).?;
    try std.testing.expectEqual(@as(u32, 3), m3.len);
    try std.testing.expectEqual(@as(usize, 9), m3.start);
}

test "prompt lookup continues a periodic pattern past the end of the sequence" {
    const seq = [_]u32{ 5, 1, 2, 1, 2, 1, 2 };
    const m = findSuffixMatch(&seq, 2, 4, 1 << 20).?;
    try std.testing.expectEqual(@as(u32, 4), m.len);
    var out: [5]u32 = undefined;
    _ = copyContinuation(&seq, m, &out);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 1, 2, 1 }, &out);
    try std.testing.expect(findSuffixMatch(&[_]u32{7}, 1, 4, 8) == null);
    try std.testing.expect(findSuffixMatch(&[_]u32{ 3, 4 }, 1, 4, 8) == null);
}
