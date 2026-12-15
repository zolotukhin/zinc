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
//! on it. Rows of one shape, such as a table, JSON records, a list of links or
//! template instantiations, also repeat once digits are masked. So a numbered
//! repeat must cycle at least two lines, every number must stay the same or
//! advance by one fixed step from copy to copy, the block must be long, and
//! the masked tail must not also repeat with a period shorter than that block.
//!
//! A loop that is not exact cycles a few phrasings ("Let me run the test." /
//! "Step 1:" / "Running it now."), so a third form counts too: a stretch made
//! mostly of prose lines already written in that stretch.
//!
//! How much repetition makes a loop depends on where it is (`reasoning` and
//! `answer`). Both keep repetition up to about 2 KiB: a request can ask for
//! repeated output, and a model that thinks first drafts it in its reasoning.
//! The answer needs eight exact copies rather than four, and does not count
//! the numbered form: numbered records are what generated code and config
//! look like.
const std = @import("std");

/// The longest repeated block looked for.
pub const max_period: usize = 400;
/// Letters a repeated block must hold. Indentation, separator rows, diagram
/// borders and runs of punctuation repeat without being a loop. Letters of
/// other scripts count, so a loop in any language is caught.
pub const min_letters: usize = 8;
/// The most bytes any check reads, and the shortest numbered block it allows:
/// they bound the copies of a numbered repeat.
pub const max_window: usize = 4096;
const min_numbered_period: usize = 64;
const max_numbered_copies = max_window / min_numbered_period;

pub const Options = struct {
    /// Bytes of the most recent text read, at most `max_window`.
    window: usize,
    /// The repeated blocks must cover `min_span` bytes, and there must be at
    /// least `min_repeats` of them.
    min_span: usize,
    min_repeats: usize,
    /// Shortest block that counts as an exact repeat.
    exact_min_period: usize = 16,
    /// Whether a numbered repeat counts, and its shortest block, at least 64.
    numbered: bool = true,
    numbered_min_period: usize = min_numbered_period,
    /// A line repeat: over the last `line_window` bytes, at most `max_window`,
    /// at least `line_reuse_percent` of the bytes of its lines repeat a line
    /// seen earlier in that window. Zero turns it off. Only lines of
    /// `min_line_bytes` and `min_line_words` count, and they must make up a
    /// quarter of the window.
    line_window: usize = 0,
    line_reuse_percent: usize = 0,
};

pub const min_line_bytes: usize = 8;
/// A line counts when it is prose (`proseLine`): at least this many prose
/// words, which make up at least `min_prose_percent` of its non-space bytes.
/// Phrases count; the lines of JSON, YAML and code (`"native_after": true,`,
/// `image: worker:latest`, `eql(v, "off") or eql(v, "false")) else false;`),
/// which data and code repeat on every record, do not.
pub const min_line_words: usize = 3;
pub const min_prose_percent: usize = 60;

/// The open reasoning: four copies of a block over at least 2 KiB. A model
/// that thinks before answering drafts what it was asked for there, such as
/// a line asked for ten times, back to back; such a draft up to about 2 KiB is
/// kept, as it is in the answer. A real loop runs on and is cut a little later
/// than four copies would cut it (Inkling's 218-byte list at about 6.3 KB
/// instead of 5 KB).
pub const reasoning: Options = .{ .window = max_window, .min_span = 2048, .min_repeats = 4, .line_window = 3072, .line_reuse_percent = 75 };

/// The visible answer. A request can ask for one line ten times or a table of
/// identical rows, so a loop there needs eight copies over 2 KiB, or 3 KiB of
/// phrases that are mostly repeats: such a request up to about 2 KiB is left
/// alone, and a real loop, which runs on, is cut a few KiB later than in the
/// reasoning. Not the numbered form: a list of workers or kernels that differ
/// only in their number is a normal answer.
pub const answer: Options = .{ .window = max_window, .min_span = 2048, .min_repeats = 8, .numbered = false, .line_window = 3072, .line_reuse_percent = 75 };

/// A loop at the end of the text.
pub const Loop = struct {
    /// Where to cut the text: after one copy of the repeated block, or for a
    /// line repeat, before the first line that repeats an earlier one.
    cut: usize,
    /// Bytes in the repeated block (after digit masking for a numbered
    /// repeat), or in the window a line repeat was judged over.
    period: usize,
    kind: Kind,

    pub const Kind = enum { exact, numbered, lines };
};

/// Find a loop that ends `text`. Reads at most the last `options.window` bytes.
pub fn find(text: []const u8, options: Options) ?Loop {
    std.debug.assert(options.window <= max_window and options.line_window <= max_window and options.numbered_min_period >= min_numbered_period);
    const base = text.len -| options.window;
    const tail = text[base..];
    var p = options.exact_min_period;
    var block = SuffixLetters.init(tail, p);
    const run = sameByteRun(tail);
    // repeats(p) * p is not monotonic in p: skip a period whose span does not
    // fit, and stop once even min_repeats copies cannot. Letters are counted
    // before comparing copies, so a run of one symbol (a rule of '=' or a
    // stretch of spaces), which repeats at every period, costs no compares.
    while (p <= max_period and options.min_repeats * p <= tail.len) : ({
        p += 1;
        block.grow(p);
    }) {
        if (block.count < min_letters) continue;
        const reps = repeats(p, options);
        if (reps * p > tail.len) continue;
        if (periodic(tail, p, reps, run)) return .{ .cut = text.len - (reps - 1) * p, .period = p, .kind = .exact };
    }

    if (options.numbered) if (numberedLoop(tail, options)) |loop| return .{ .cut = base + loop.cut, .period = loop.period, .kind = .numbered };
    return if (options.line_window > 0) lineLoop(text, options) else null;
}

/// The numbered search over `tail`; the cut is relative to it.
fn numberedLoop(tail: []const u8, options: Options) ?Loop {
    var masked_buf: [max_window]u8 = undefined;
    var origin: [max_window]u16 = undefined;
    // No digits means no counters: the masked text would equal `tail`, whose
    // exact repeats `find` has already searched, so there is nothing to add.
    const masked = maskDigits(tail, &masked_buf, &origin) orelse return null;
    const run = sameByteRun(masked);
    // Same-shape rows: a short period after masking is layout, not a loop.
    var q: usize = 1;
    while (q < options.numbered_min_period and options.min_repeats * q <= masked.len) : (q += 1) {
        const reps = repeats(q, options);
        if (reps * q > masked.len) continue;
        if (periodic(masked, q, reps, run)) return null;
    }
    var p = options.numbered_min_period;
    var block = SuffixLetters.init(masked, p);
    while (p <= max_period and options.min_repeats * p <= masked.len) : ({
        p += 1;
        block.grow(p);
    }) {
        if (block.count < min_letters) continue;
        const reps = repeats(p, options);
        if (reps * p > masked.len) continue;
        if (!periodic(masked, p, reps, run)) continue;
        // One line, or none: rows of one shape, and so is every multiple.
        if (std.mem.count(u8, masked[masked.len - p ..], "\n") <= 1) return null;
        var bounds: [max_numbered_copies + 1]usize = undefined;
        for (0..reps) |k| bounds[k] = origin[masked.len - (reps - k) * p];
        bounds[reps] = tail.len;
        if (countersOnly(tail, bounds[0 .. reps + 1])) return .{ .cut = bounds[1], .period = p, .kind = .numbered };
    }
    return null;
}

/// The line repeat, judged when `text` ends a line. Lines are compared whole
/// after trimming spaces, by hash.
fn lineLoop(text: []const u8, options: Options) ?Loop {
    const w = options.line_window;
    if (text.len < w or text[text.len - 1] != '\n') return null;
    const base = text.len - w;
    // Complete lines only: the window may start inside one.
    var pos = base + (std.mem.indexOfScalar(u8, text[base..], '\n') orelse return null) + 1;
    var seen: LineSet = .{};
    var total: usize = 0;
    var repeated: usize = 0;
    var first_repeat: usize = text.len;
    while (pos < text.len) {
        const end = std.mem.indexOfScalarPos(u8, text, pos, '\n').?;
        const line = std.mem.trim(u8, text[pos..end], " \t\r");
        if (line.len >= min_line_bytes and proseLine(line)) {
            total += line.len;
            if (!seen.insert(std.hash.Wyhash.hash(0, line))) {
                repeated += line.len;
                first_repeat = @min(first_repeat, pos);
            }
        }
        pos = end + 1;
    }
    if (total * 4 < w or repeated * 100 < total * options.line_reuse_percent) return null;
    return .{ .cut = first_repeat, .period = w, .kind = .lines };
}

/// The hashes of the lines seen in a line window, open addressed: at most
/// `max_window / min_line_bytes` lines, in twice as many slots.
const LineSet = struct {
    const slots = 2 * std.math.ceilPowerOfTwoAssert(usize, max_window / min_line_bytes);
    keys: [slots]u64 = @splat(0),

    /// Add `hash`; false when it was already there.
    fn insert(self: *LineSet, hash: u64) bool {
        const key = hash | 1; // 0 marks an empty slot
        var i: usize = @intCast(hash & (slots - 1));
        while (self.keys[i] != 0) : (i = (i + 1) & (slots - 1)) {
            if (self.keys[i] == key) return false;
        }
        self.keys[i] = key;
        return true;
    }
};

/// Whether the copies of a block, `text[bounds[k]..bounds[k + 1]]`, differ only
/// in counters: the n-th run of digits holds one value in every copy, or
/// advances by the same step from each copy to the next. The copies hold the
/// same number of digit runs, since they match once digits are masked.
fn countersOnly(text: []const u8, bounds: []const usize) bool {
    const copies = bounds.len - 1;
    var cursor: [max_numbered_copies]usize = undefined;
    @memcpy(cursor[0..copies], bounds[0..copies]);
    while (true) {
        var runs: [max_numbered_copies][]const u8 = undefined;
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
    if (runs.len < 2) return true;
    var values: [max_numbered_copies]i128 = undefined;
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
fn repeats(period: usize, options: Options) usize {
    return @max(options.min_repeats, std.math.divCeil(usize, options.min_span, period) catch unreachable);
}

/// Whether the last `reps` blocks of `period` bytes are identical: whether
/// that span equals itself shifted by one block. `run` is the length of the
/// run of one byte that ends `text` (`sameByteRun`): inside it every shift
/// matches, so only the bytes before it are compared. They are compared from
/// the end back, in chunks, since text that is not a loop most often differs
/// from itself near its end.
fn periodic(text: []const u8, period: usize, reps: usize, run: usize) bool {
    const start = text.len - reps * period;
    var end = @max(start, @min(text.len - period, text.len - run));
    while (end > start) {
        const from = @max(start, end -| 256);
        if (!std.mem.eql(u8, text[from..end], text[from + period .. end + period])) return false;
        end = from;
    }
    return true;
}

/// The length of the run of one byte that ends `text`. A run of one letter
/// just short of a loop would otherwise cost every period a 2 KiB compare.
fn sameByteRun(text: []const u8) usize {
    if (text.len == 0) return 0;
    const last = text[text.len - 1];
    var i = text.len - 1;
    while (i > 0 and text[i - 1] == last) i -= 1;
    return text.len - i;
}

/// `letters(text[text.len - p ..])` for growing `p`, a byte at a time.
const SuffixLetters = struct {
    text: []const u8,
    count: usize,

    fn init(text: []const u8, p: usize) SuffixLetters {
        return .{ .text = text, .count = letters(text[text.len - @min(p, text.len) ..]) };
    }

    /// Extend the suffix to `p` bytes, one more than before.
    fn grow(self: *SuffixLetters, p: usize) void {
        if (p <= self.text.len) self.count += letterAt(self.text, self.text.len - p);
    }
};

/// Letters in a block, by code point. Outside ASCII, a letter is a character of
/// the blocks that hold the world's alphabets and syllabaries, U+00C0 to
/// U+1FFF, kana and CJK ideographs, or Hangul. Punctuation, arrows, math,
/// box drawing, shapes and emoji sit outside those ranges.
fn letters(block: []const u8) usize {
    var n: usize = 0;
    for (0..block.len) |i| n += letterAt(block, i);
    return n;
}

/// 1 when a letter starts at `block[i]`, else 0. A block may start or end
/// inside a character: a continuation byte, a partial character or invalid
/// UTF-8 counts 0, and so the bytes of a whole character sum to its count.
fn letterAt(block: []const u8, i: usize) usize {
    const c = block[i];
    if (c < 0x80) return @intFromBool(std.ascii.isAlphabetic(c));
    const len = std.unicode.utf8ByteSequenceLength(c) catch return 0;
    if (i + len > block.len) return 0;
    const cp = std.unicode.utf8Decode(block[i..][0..len]) catch return 0;
    return @intFromBool(isScriptLetter(cp));
}

/// Prose in a line: its space-separated tokens that, with punctuation trimmed
/// from both ends, are two or more letters, joined at most by apostrophes or
/// hyphens ("I'll", "pre-existing"); and the bytes of those tokens, against
/// the line's non-space bytes. Letters by code point, as in `letters`.
const Prose = struct { words: usize = 0, bytes: usize = 0, non_space: usize = 0 };

fn prose(line: []const u8) Prose {
    var result: Prose = .{};
    var tokens = std.mem.tokenizeAny(u8, line, " \t");
    while (tokens.next()) |raw| {
        result.non_space += raw.len;
        // Not `*` or `_`: they mark pointers and identifiers (`unsigned*`).
        const token = std.mem.trim(u8, raw, "\"'`([{.,:;!?)]}");
        if (token.len >= 2 and proseWord(token)) {
            result.words += 1;
            result.bytes += raw.len;
        }
    }
    return result;
}

fn proseLine(line: []const u8) bool {
    const p = prose(line);
    return p.words >= min_line_words and p.bytes * 100 >= p.non_space * min_prose_percent;
}

fn proseWord(token: []const u8) bool {
    var letter_count: usize = 0;
    var i: usize = 0;
    while (i < token.len) {
        const c = token[i];
        if (c < 0x80) {
            if (std.ascii.isAlphabetic(c)) {
                letter_count += 1;
            } else if (c != '\'' and c != '-') return false;
            i += 1;
            continue;
        }
        const len = std.unicode.utf8ByteSequenceLength(c) catch return false;
        if (i + len > token.len) return false;
        const cp = std.unicode.utf8Decode(token[i..][0..len]) catch return false;
        if (isScriptLetter(cp)) {
            letter_count += 1;
        } else if (cp != 0x2019) return false; // a typographic apostrophe
        i += len;
    }
    return letter_count >= 2;
}

fn isScriptLetter(cp: u21) bool {
    return (cp >= 0xC0 and cp < 0x2000 and cp != 0xD7 and cp != 0xF7) or
        (cp >= 0x3040 and cp < 0xA000) or
        (cp >= 0xAC00 and cp < 0xD7B0);
}

/// `text` with each run of ASCII digits replaced by one '#'. `origin[i]` is the
/// index in `text` of the masked byte `i`. Null when `text` has no digits: the
/// exact search has already covered it.
fn maskDigits(text: []const u8, buf: *[max_window]u8, origin: *[max_window]u16) ?[]const u8 {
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

const both = [_]Options{ reasoning, answer };

/// `prefix` and then `line` `count` times, in `buf`.
fn repeatLine(buf: []u8, prefix: []const u8, line: []const u8, count: usize) ![]const u8 {
    var len = (try std.fmt.bufPrint(buf, "{s}", .{prefix})).len;
    for (0..count) |_| len += (try std.fmt.bufPrint(buf[len..], "{s}", .{line})).len;
    return buf[0..len];
}

test "a sentence written again and again is a loop, and one copy remains" {
    var buf: [4096]u8 = undefined;
    const sentence = "I should also mention type safety. ";
    // 59 copies of this 35-byte sentence are the reasoning's 2 KiB.
    const text = try repeatLine(&buf, "Let me think. ", sentence, 59);
    const found = find(text, reasoning) orelse return error.TestExpectedLoop;
    try std.testing.expectEqual(sentence.len, found.period);
    try std.testing.expectEqual(Loop.Kind.exact, found.kind);
    try std.testing.expectEqualStrings("Let me think. " ++ sentence, text[0..found.cut]);
    var shorter: [4096]u8 = undefined;
    try std.testing.expectEqual(@as(?Loop, null), find(try repeatLine(&shorter, "Let me think. ", sentence, 58), reasoning));
}

test "a model drafting what it was asked for in its reasoning is not cut" {
    var buf: [16384]u8 = undefined;
    // Qwen 3.5 9B, asked for one line ten times with thinking on, drafted the
    // ten lines in its reasoning, indented, before answering.
    const draft = try repeatLine(&buf, "1.  **Analyze the Request:** the sentence, ten times, one per line.\n2.  **Draft:**\n", "    The loop detector must leave legitimate answers alone.\n", 10);
    try std.testing.expectEqual(@as(?Loop, null), firstLoop(draft, 1, reasoning));
    // A block that keeps coming is cut once it spans 2 KiB, one copy kept.
    const block = "Wait, I need to re-check the list. The third item repeats the first, so the list is wrong. Let me write it out again from the start.\n";
    const looping = try repeatLine(&buf, "Let me check the list.\n", block, 40);
    const found = firstLoop(looping, 1, reasoning) orelse return error.TestExpectedLoop;
    try std.testing.expect(found.cut <= "Let me check the list.\n".len + block.len);
}

test "an answer may repeat what was asked for, and a loop that runs on is still cut" {
    var buf: [16384]u8 = undefined;
    const sentence = "All work and no play makes Jack a dull boy.\n";
    // Ten copies, as asked, are kept.
    const ten = try repeatLine(&buf, "Here it is, ten times:\n\n", sentence, 10);
    for (both) |options| try std.testing.expectEqual(@as(?Loop, null), firstLoop(ten, 1, options));
    // Twenty identical rows of a table, 1,020 bytes.
    const table = try repeatLine(&buf, "| Setting | State | Retries | Backoff |\n| --- | --- | --- | --- |\n", "| retry | enabled | 3 attempts | exponential, 2 s base |\n", 20);
    try std.testing.expectEqual(@as(?Loop, null), firstLoop(table, 1, answer));
    // The same sentence without end is cut, one copy kept.
    const prefix = "Here it is:\n\n";
    const endless = try repeatLine(&buf, prefix, sentence, 300);
    const found = firstLoop(endless, 1, answer) orelse return error.TestExpectedLoop;
    // Streamed, the block first completes as "\nAll work ... boy.", so the
    // copy kept may lack its newline.
    try std.testing.expectEqualStrings(prefix ++ sentence, endless[0 .. found.cut + @intFromBool(endless[found.cut] == '\n')]);
}

test "an answer that cycles a few phrasings is a line loop" {
    var buf: [16384]u8 = undefined;
    var len: usize = 0;
    len += (try std.fmt.bufPrint(buf[len..], "The fix is in place. Let me verify the new test passes, then revert the test files.\n\n", .{})).len;
    const phrasings = [_][]const u8{ "Let me run the new test:\n\n", "Step 1:\n\n", "Let me run the new test now:\n\n", "Step 1 - run it:\n\n", "I'll run the test now.\n\n" };
    // No phrasing runs back to back long enough for the exact search.
    var state: u32 = 1;
    for (0..400) |_| {
        state = state *% 1103515245 +% 12345;
        len += (try std.fmt.bufPrint(buf[len..], "{s}", .{phrasings[(state >> 16) % phrasings.len]})).len;
    }
    const found = firstLoop(buf[0..len], 1, answer) orelse return error.TestExpectedLoop;
    try std.testing.expectEqual(Loop.Kind.lines, found.kind);
    try std.testing.expect(found.cut > 0 and found.cut < 4096);
}

test "a numbered list cycling the same items is a loop" {
    var buf: [4096]u8 = undefined;
    var len: usize = 0;
    const items = [_][]const u8{ "Faster Qwen MTP (duplicate)", "Native context (duplicate)", "ROCm single-slot (duplicate)" };
    for (0..80) |i| {
        const line = try std.fmt.bufPrint(buf[len..], "{d}. {s}\n", .{ 240 + i, items[i % items.len] });
        len += line.len;
    }
    const found = find(buf[0..len], reasoning) orelse return error.TestExpectedLoop;
    try std.testing.expectEqual(Loop.Kind.numbered, found.kind);
    // The block is the three items with their counters masked.
    try std.testing.expectEqual(@as(usize, "#. Faster Qwen MTP (duplicate)\n#. Native context (duplicate)\n#. ROCm single-slot (duplicate)\n".len), found.period);
    try std.testing.expect(std.mem.endsWith(u8, buf[0..found.cut], "(duplicate)\n"));
}

test "a loop in another script is caught, a diagram border is not" {
    const sentence = "Я должен упомянуть безопасность типов. ";
    var text_buf: [4096]u8 = undefined;
    const text = try repeatLine(&text_buf, "Начнём. ", sentence, 40);
    const found = firstLoop(text, 1, reasoning) orelse return error.TestExpectedLoop;
    // Streamed, the block first completes rotated (". Я ... типов"), so the
    // copy kept may lack its last two bytes.
    try std.testing.expect(std.mem.startsWith(u8, "Начнём. " ++ sentence, text[0..found.cut]));
    try std.testing.expect(found.cut + 2 >= ("Начнём. " ++ sentence).len);
    var buf: [4096]u8 = undefined;
    var len: usize = 0;
    len += (try std.fmt.bufPrint(buf[len..], "One SM\n┌", .{})).len;
    for (0..120) |_| len += (try std.fmt.bufPrint(buf[len..], "─", .{})).len;
    len += (try std.fmt.bufPrint(buf[len..], "┐\n│ ", .{})).len;
    for (0..40) |_| len += (try std.fmt.bufPrint(buf[len..], "🚀✨ ", .{})).len;
    for (both) |options| try std.testing.expectEqual(@as(?Loop, null), firstLoop(buf[0..len], 1, options));
}

test "tables, separators and indentation are not loops" {
    var buf: [4096]u8 = undefined;
    var len: usize = 0;
    len += (try std.fmt.bufPrint(buf[len..], "| Context | Prefill | Decode |\n| --- | --- | --- |\n", .{})).len;
    for (1..40) |i| {
        len += (try std.fmt.bufPrint(buf[len..], "| {d} | {d} tok/s | {d}.{d} tok/s |\n", .{ 1024 * i, 900 - 7 * i, 80 - i, i % 10 })).len;
    }
    for (both) |options| try std.testing.expectEqual(@as(?Loop, null), firstLoop(buf[0..len], 1, options));
    const separator = try repeatLine(&buf, "| ", "--- | ", 60);
    for (both) |options| try std.testing.expectEqual(@as(?Loop, null), firstLoop(separator, 1, options));
    len = 0;
    len += (try std.fmt.bufPrint(buf[len..], "if ok:\n", .{})).len;
    @memset(buf[len..][0..200], ' ');
    len += 200;
    len += (try std.fmt.bufPrint(buf[len..], "return value\n", .{})).len;
    for (both) |options| try std.testing.expectEqual(@as(?Loop, null), firstLoop(buf[0..len], 1, options));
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
    try std.testing.expectEqual(@as(?Loop, null), firstLoop(buf[0..len], 1, reasoning));
    len = 0;
    const skus = [_]u32{ 243916, 242615, 241598, 240001, 239982, 238870 };
    for (skus, 0..) |sku, i| {
        len += (try std.fmt.bufPrint(buf[len..], "- [Arc Pro B{d} Graphics specifications](https://example.com/products/sku/{d}/arc-pro-b{d}-graphics/specifications.html)\n", .{ 70 - 10 * i, sku, 70 - 10 * i })).len;
    }
    for (both) |options| try std.testing.expectEqual(@as(?Loop, null), firstLoop(buf[0..len], 1, options));
}

test "prose lines: phrases count, structured lines do not" {
    try std.testing.expect(proseLine("Let me run the new test:"));
    try std.testing.expect(proseLine("I'll run it."));
    try std.testing.expect(proseLine("Step 1 - run the new test:"));
    try std.testing.expect(!proseLine("std.ascii.eqlIgnoreCase(v, \"off\") or std.ascii.eqlIgnoreCase(v, \"false\")) else false;"));
    try std.testing.expectEqual(@as(usize, 6), prose("Let me run the new test:").words);
    // "Я" is one letter, not a word.
    try std.testing.expectEqual(@as(usize, 3), prose("Я должен упомянуть безопасность").words);
    try std.testing.expectEqual(@as(usize, 1), prose("\"native_after\": true,").words);
    try std.testing.expectEqual(@as(usize, 1), prose("image: example/worker:latest").words);
    try std.testing.expect(!proseLine("self.assertEqual(result, expected)"));
    try std.testing.expect(!proseLine("    const unsigned* a, const float* x, const unsigned char* xq, float* y, GemmPush pc) {"));
    try std.testing.expectEqual(@as(usize, 2), prose("| retry | enabled |").words);
}

test "generated code and config are not loops" {
    var buf: [16384]u8 = undefined;
    var len: usize = 0;
    // Template instantiations whose only change is a counter.
    for (1..33) |i| {
        len += (try std.fmt.bufPrint(buf[len..], "extern \"C\" __global__ void dmmv_q6k_btok{d}(const unsigned char* a, const float* x, float* y, DmmvPush pc) {{ dmmv_q6k_btok_impl<{d}>(a, x, y, pc); }}\n", .{ i, i })).len;
    }
    for (both) |options| try std.testing.expectEqual(@as(?Loop, null), firstLoop(buf[0..len], 1, options));
    // Pretty-printed records sharing their keys and most values.
    len = 0;
    for (0..60) |i| {
        len += (try std.fmt.bufPrint(buf[len..], "  {{\n    \"slot\": {d},\n    \"contiguous\": true,\n    \"type\": \"f32\",\n    \"scenario\": \"core\",\n    \"fnv1a64\": \"{x:0>16}\"\n  }},\n", .{ i, i *% 0x9E3779B97F4A7C15 })).len;
    }
    try std.testing.expectEqual(@as(?Loop, null), firstLoop(buf[0..len], 1, answer));
    // A compose file of numbered workers that differ only in their number:
    // kept as an answer, though drafting it in the reasoning would be cut.
    len = 0;
    len += (try std.fmt.bufPrint(buf[len..], "services:\n", .{})).len;
    for (1..40) |i| {
        len += (try std.fmt.bufPrint(buf[len..], "  worker-{d}:\n    image: example/worker:latest\n    restart: always\n    environment:\n      WORKER_ID: \"{d}\"\n", .{ i, i })).len;
    }
    try std.testing.expectEqual(@as(?Loop, null), firstLoop(buf[0..len], 1, answer));
}

test "real model text: legitimate reasoning and answers never fire, real loops do" {
    const Case = struct { name: []const u8, tier: []const u8, loop: bool, text: []const u8 };
    const parsed = try std.json.parseFromSlice(struct { cases: []const Case }, std.testing.allocator, @embedFile("testdata/loop_corpus.json"), .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    try std.testing.expect(parsed.value.cases.len >= 20);
    for (parsed.value.cases) |case| {
        const checks = [_]struct { name: []const u8, options: Options }{ .{ .name = "reasoning", .options = reasoning }, .{ .name = "answer", .options = answer } };
        for (checks) |check| {
            if (!std.mem.eql(u8, case.tier, "both") and !std.mem.eql(u8, case.tier, check.name)) continue;
            const found = firstLoop(case.text, 4, check.options);
            if ((found != null) != case.loop) {
                std.debug.print("loop_corpus case \"{s}\" as {s}: expected loop={}, found {any}\n", .{ case.name, check.name, case.loop, found });
                return error.TestUnexpectedResult;
            }
        }
    }
}
