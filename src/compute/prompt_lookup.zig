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
    while (e > lo) {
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
