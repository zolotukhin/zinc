//! Detect a degenerate generation loop at the end of streamed chat text.
//! @section API Server
//!
//! A loop is the tail of the text repeating one block back to back. The chat
//! paths call `find` after every generated token on the open reasoning or the
//! visible answer, and end generation where it reports one.
//!
//! Two forms count. An exact repeat, such as one sentence written again and
//! again. And a numbered repeat: a list whose items cycle while their counter
//! keeps rising ("266. A", "267. B", ..., "272. A"), compared with every run of
//! digits read as one symbol. Writing about code, paths and numbers repeats
//! phrases without repeating whole blocks back to back, and neither form fires
//! on it. Rows of one shape, such as a table, JSON records or a list of links,
//! also repeat once digits are masked, but their numbers are data. So in a
//! numbered repeat every number must stay the same or advance by one fixed
//! step from copy to copy, the block must be long, and the masked tail must not
//! also repeat with a period shorter than that block.
const std = @import("std");

/// Bytes of the most recent text a check reads.
pub const window: usize = 1024;
/// The longest repeated block looked for.
pub const max_period: usize = 400;
/// The repeated blocks must cover this many bytes, and there must be at least
/// `min_repeats` of them: two or three copies of a line are often deliberate.
pub const min_span: usize = 128;
pub const min_repeats: usize = 4;
/// Letters a repeated block must hold. Indentation, separator rows, diagram
/// borders and runs of punctuation repeat without being a loop. Letters of
/// other scripts count, so a loop in any language is caught.
pub const min_letters: usize = 8;

pub const Options = struct {
    /// Shortest block that counts as an exact repeat.
    exact_min_period: usize = 16,
    /// Shortest block that counts as a numbered repeat. At least
    /// `min_span / min_repeats`, so that a numbered repeat is always
    /// `min_repeats` copies.
    numbered_min_period: usize = 64,
};

/// A loop at the end of the text.
pub const Loop = struct {
    /// Where to cut the text so that one copy of the repeated block remains.
    cut: usize,
    /// Bytes in the repeated block (after digit masking for a numbered repeat).
    period: usize,
    numbered: bool,
};

/// Find a loop that ends `text`. Reads at most the last `window` bytes.
pub fn find(text: []const u8, options: Options) ?Loop {
    std.debug.assert(repeats(options.numbered_min_period) == min_repeats);
    const base = text.len -| window;
    const tail = text[base..];
    var p = options.exact_min_period;
    // repeats(p) * p is not monotonic in p: skip a period whose span does not
    // fit, and stop once even min_repeats copies cannot.
    while (p <= max_period and min_repeats * p <= tail.len) : (p += 1) {
        const reps = repeats(p);
        if (reps * p > tail.len) continue;
        if (periodic(tail, p, reps) and letters(tail[tail.len - p ..]) >= min_letters) {
            return .{ .cut = text.len - (reps - 1) * p, .period = p, .numbered = false };
        }
    }

    var masked_buf: [window]u8 = undefined;
    var origin: [window]u16 = undefined;
    const masked = maskDigits(tail, &masked_buf, &origin) orelse return null;
    // Same-shape rows: a short period after masking is layout, not a loop.
    var q: usize = 1;
    while (q < options.numbered_min_period and min_repeats * q <= masked.len) : (q += 1) {
        const reps = repeats(q);
        if (reps * q > masked.len) continue;
        if (periodic(masked, q, reps)) return null;
    }
    p = options.numbered_min_period;
    while (p <= max_period and min_repeats * p <= masked.len) : (p += 1) {
        const reps = repeats(p);
        if (reps * p > masked.len) continue;
        if (!periodic(masked, p, reps) or letters(masked[masked.len - p ..]) < min_letters) continue;
        var bounds: [min_repeats + 1]usize = undefined;
        for (0..reps) |k| bounds[k] = origin[masked.len - (reps - k) * p];
        bounds[reps] = tail.len;
        if (countersOnly(tail, bounds[0 .. reps + 1])) {
            return .{ .cut = base + bounds[1], .period = p, .numbered = true };
        }
    }
    return null;
}

/// Whether the copies of a block, `text[bounds[k]..bounds[k + 1]]`, differ only
/// in counters: the n-th run of digits holds one value in every copy, or
/// advances by the same step from each copy to the next. The copies hold the
/// same number of digit runs, since they match once digits are masked.
fn countersOnly(text: []const u8, bounds: []const usize) bool {
    const copies = bounds.len - 1;
    var cursor: [min_repeats]usize = undefined;
    @memcpy(cursor[0..copies], bounds[0..copies]);
    while (true) {
        var runs: [min_repeats][]const u8 = undefined;
        for (0..copies) |k| {
            const end = bounds[k + 1];
            while (cursor[k] < end and !std.ascii.isDigit(text[cursor[k]])) cursor[k] += 1;
            if (cursor[k] == end) return true;
            const start = cursor[k];
            while (cursor[k] < end and std.ascii.isDigit(text[cursor[k]])) cursor[k] += 1;
            runs[k] = text[start..cursor[k]];
        }
        if (!steadyRuns(runs[0..copies])) return false;
    }
}

/// Whether digit runs hold one value, or advance by one fixed step.
fn steadyRuns(runs: []const []const u8) bool {
    var values: [min_repeats]i128 = undefined;
    for (runs, 0..) |run, k| {
        // Too long to be a counter: it must not change at all.
        values[k] = std.fmt.parseInt(u64, run, 10) catch {
            for (runs[1..]) |other| if (!std.mem.eql(u8, other, runs[0])) return false;
            return true;
        };
    }
    const step = values[1] - values[0];
    for (2..runs.len) |k| if (values[k] - values[k - 1] != step) return false;
    return true;
}

/// Copies of a `period`-byte block needed to cover `min_span`, at least `min_repeats`.
fn repeats(period: usize) usize {
    return @max(min_repeats, std.math.divCeil(usize, min_span, period) catch unreachable);
}

/// Whether the last `reps` blocks of `period` bytes are identical.
fn periodic(text: []const u8, period: usize, reps: usize) bool {
    const last = text[text.len - period ..];
    for (1..reps) |k| {
        const start = text.len - (k + 1) * period;
        if (!std.mem.eql(u8, text[start..][0..period], last)) return false;
    }
    return true;
}

/// Letters in a block, by code point. Outside ASCII, a letter is a character of
/// the blocks that hold the world's alphabets and syllabaries, U+00C0 to
/// U+1FFF, kana and CJK ideographs, or Hangul. Punctuation, arrows, math,
/// box drawing, shapes and emoji sit outside those ranges.
fn letters(block: []const u8) usize {
    var n: usize = 0;
    var i: usize = 0;
    while (i < block.len) {
        const c = block[i];
        if (c < 0x80) {
            if (std.ascii.isAlphabetic(c)) n += 1;
            i += 1;
            continue;
        }
        // A block may start or end inside a character: skip partial ones.
        const len = std.unicode.utf8ByteSequenceLength(c) catch {
            i += 1;
            continue;
        };
        if (i + len > block.len) break;
        const cp = std.unicode.utf8Decode(block[i..][0..len]) catch {
            i += 1;
            continue;
        };
        if (isScriptLetter(cp)) n += 1;
        i += len;
    }
    return n;
}

fn isScriptLetter(cp: u21) bool {
    return (cp >= 0xC0 and cp < 0x2000 and cp != 0xD7 and cp != 0xF7) or
        (cp >= 0x3040 and cp < 0xA000) or
        (cp >= 0xAC00 and cp < 0xD7B0);
}

/// `text` with each run of ASCII digits replaced by one '#'. `origin[i]` is the
/// index in `text` of the masked byte `i`. Null when `text` has no digits: the
/// exact tier has already searched it.
fn maskDigits(text: []const u8, buf: *[window]u8, origin: *[window]u16) ?[]const u8 {
    if (std.mem.indexOfAny(u8, text, "0123456789") == null) return null;
    var n: usize = 0;
    var in_digits = false;
    for (text, 0..) |c, i| {
        const digit = std.ascii.isDigit(c);
        if (digit and in_digits) continue;
        in_digits = digit;
        buf[n] = if (digit) '#' else c;
        origin[n] = @intCast(i);
        n += 1;
    }
    return buf[0..n];
}

/// Feed `text` as a stream, `step` bytes at a time, and return the first loop.
fn firstLoop(text: []const u8, step: usize, options: Options) ?Loop {
    var end: usize = @min(text.len, step);
    while (true) : (end = @min(text.len, end + step)) {
        if (find(text[0..end], options)) |found| return found;
        if (end == text.len) return null;
    }
}

test "a sentence written again and again is a loop, and one copy remains" {
    const sentence = "I should also mention type safety. ";
    const text = "Let me think. " ++ sentence ++ sentence ++ sentence ++ sentence;
    const found = find(text, .{}) orelse return error.TestExpectedLoop;
    try std.testing.expectEqual(sentence.len, found.period);
    try std.testing.expect(!found.numbered);
    try std.testing.expectEqualStrings("Let me think. " ++ sentence, text[0..found.cut]);
    // Three copies are not yet a loop.
    try std.testing.expectEqual(@as(?Loop, null), find("Let me think. " ++ sentence ++ sentence ++ sentence, .{}));
}

test "a numbered list cycling the same items is a loop" {
    var buf: [4096]u8 = undefined;
    var len: usize = 0;
    const items = [_][]const u8{ "Faster Qwen MTP (duplicate)", "Native context (duplicate)", "ROCm single-slot (duplicate)" };
    for (0..24) |i| {
        const line = try std.fmt.bufPrint(buf[len..], "{d}. {s}\n", .{ 240 + i, items[i % items.len] });
        len += line.len;
    }
    const found = find(buf[0..len], .{}) orelse return error.TestExpectedLoop;
    try std.testing.expect(found.numbered);
    // The block is the three items with their counters masked.
    try std.testing.expectEqual(@as(usize, "#. Faster Qwen MTP (duplicate)\n#. Native context (duplicate)\n#. ROCm single-slot (duplicate)\n".len), found.period);
    try std.testing.expect(std.mem.endsWith(u8, buf[0..found.cut], "(duplicate)\n"));
}

test "a loop in another script is caught, a diagram border is not" {
    const sentence = "Я должен упомянуть безопасность типов. ";
    const text = "Начнём. " ++ sentence ++ sentence ++ sentence ++ sentence;
    const found = find(text, .{}) orelse return error.TestExpectedLoop;
    try std.testing.expectEqualStrings("Начнём. " ++ sentence, text[0..found.cut]);
    var buf: [4096]u8 = undefined;
    var len: usize = 0;
    len += (try std.fmt.bufPrint(buf[len..], "One SM\n┌", .{})).len;
    for (0..120) |_| len += (try std.fmt.bufPrint(buf[len..], "─", .{})).len;
    len += (try std.fmt.bufPrint(buf[len..], "┐\n│ ", .{})).len;
    for (0..40) |_| len += (try std.fmt.bufPrint(buf[len..], "🚀✨ ", .{})).len;
    try std.testing.expectEqual(@as(?Loop, null), firstLoop(buf[0..len], 1, .{}));
}

test "tables, separators and indentation are not loops" {
    var buf: [4096]u8 = undefined;
    var len: usize = 0;
    len += (try std.fmt.bufPrint(buf[len..], "| Context | Prefill | Decode |\n| --- | --- | --- |\n", .{})).len;
    for (1..40) |i| {
        len += (try std.fmt.bufPrint(buf[len..], "| {d} | {d} tok/s | {d}.{d} tok/s |\n", .{ 1024 * i, 900 - 7 * i, 80 - i, i % 10 })).len;
    }
    try std.testing.expectEqual(@as(?Loop, null), firstLoop(buf[0..len], 1, .{}));
    len = 0;
    len += (try std.fmt.bufPrint(buf[len..], "| ", .{})).len;
    for (0..60) |_| len += (try std.fmt.bufPrint(buf[len..], "--- | ", .{})).len;
    try std.testing.expectEqual(@as(?Loop, null), firstLoop(buf[0..len], 1, .{}));
    len = 0;
    len += (try std.fmt.bufPrint(buf[len..], "if ok:\n", .{})).len;
    @memset(buf[len..][0..200], ' ');
    len += 200;
    len += (try std.fmt.bufPrint(buf[len..], "return value\n", .{})).len;
    try std.testing.expectEqual(@as(?Loop, null), firstLoop(buf[0..len], 1, .{}));
}

test "rows of one shape whose numbers are data are not loops" {
    var buf: [8192]u8 = undefined;
    var len: usize = 0;
    len += (try std.fmt.bufPrint(buf[len..], "Here is the data:\n\n```json\n[\n", .{})).len;
    var value: u64 = 7;
    for (1..30) |i| {
        value = (value * 37 + 11) % 997;
        len += (try std.fmt.bufPrint(buf[len..], "  {{\n    \"id\": {d},\n    \"temperature\": {d},\n    \"station\": \"north\"\n  }},\n", .{ i, value })).len;
    }
    try std.testing.expectEqual(@as(?Loop, null), firstLoop(buf[0..len], 1, .{}));
    len = 0;
    const skus = [_]u32{ 243916, 242615, 241598, 240001, 239982, 238870 };
    for (skus, 0..) |sku, i| {
        len += (try std.fmt.bufPrint(buf[len..], "- [Arc Pro B{d} Graphics specifications](https://example.com/products/sku/{d}/arc-pro-b{d}-graphics/specifications.html)\n", .{ 70 - 10 * i, sku, 70 - 10 * i })).len;
    }
    try std.testing.expectEqual(@as(?Loop, null), firstLoop(buf[0..len], 1, .{}));
}

test "real model text: legitimate reasoning never fires, real loops do" {
    const Case = struct { name: []const u8, loop: bool, text: []const u8 };
    const parsed = try std.json.parseFromSlice(struct { cases: []const Case }, std.testing.allocator, @embedFile("testdata/loop_corpus.json"), .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    try std.testing.expect(parsed.value.cases.len >= 20);
    for (parsed.value.cases) |case| {
        const found = firstLoop(case.text, 4, .{});
        if ((found != null) != case.loop) {
            std.debug.print("loop_corpus case \"{s}\": expected loop={}, found {any}\n", .{ case.name, case.loop, found });
            return error.TestUnexpectedResult;
        }
    }
}
