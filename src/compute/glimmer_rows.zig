//! The rows of a packed Muse Glimmer pass: which keys each attends to, and in what pieces.
//! @section Inference Runtime
//!
//! A row is one token of one text at its position. Rows of several texts, a
//! stretch of a prompt, or a tree of drafts go through a pass together, and
//! each gets the result it would get alone: how its keys are cut into spans
//! depends on its position only. The structs are glimmer.cu's.
const std = @import("std");

/// The most rows of a pass, and of a pass over a tree of drafts.
pub const max_rows = 256;
pub const max_tree = 64;
/// Keys a sliding layer's row sees, itself included.
pub const window = 2048;
/// Positions of a block of the K/V caches, and of a sliding layer's ring.
pub const block = 16;
pub const ring = 4096;
/// Rows that share one launch group of attention.
pub const group = 16;
/// The most rows of a fold: a group that walks through all keys of its rows.
pub const fold_group = 8;
/// The most spans a row has.
pub const max_spans = 32;
/// Keys of a sliding layer's span, as a power of two.
const sliding_shift = 7;
/// Room for a pass's spans of one kind of layer: every group touches at most
/// one span more than a row can have.
pub const max_tasks = max_rows * (max_spans + 1);

/// The global layers' spans load whole strides of four blocks.
const spare_blocks = 4;

/// Device memory of a request slot's caches: `fixed` bytes for the rings, and
/// `per_block` bytes for every `block` positions of the layers that keep all.
pub const SlotMemory = struct {
    fixed: u64,
    per_block: u64,

    /// Blocks for `tokens` positions, and for rows of a pass that are dropped again.
    pub fn blocksOf(tokens: u32) u32 {
        return tokens / block + 1 + spare_blocks;
    }

    /// Positions that `slots` slots can each have in `bytes`, up to `most`, in steps of 4,096.
    pub fn mostTokens(self: SlotMemory, bytes: u64, slots: u32, most: u32) u32 {
        const blocks = ((bytes / slots) -| self.fixed) / self.per_block -| (1 + spare_blocks);
        if (blocks * block >= most) return most;
        return @intCast(blocks * block / 4096 * 4096);
    }
};

pub const Kind = enum(u1) { sliding, global };

/// `tail`: the first block that holds a position of the row's path which is
/// not in the caches (none: all are, as in a prompt). `kept`: how many of its
/// positions are. `below`: the rows whose paths this row is on, itself among
/// them. `spans`: how many spans the row has, by kind of layer.
pub const Row = extern struct { pos: u32, slot: u32, tail: u32 = none, kept: u32 = 0, below: [2]u32 = @splat(0), spans: [2]u32 };
/// Keys `key`..`end` for rows `row`..`row` + `rows`, in a grid of 1 << `shift` keys.
pub const Span = extern struct { row: u32, rows: u32, slot: u32, key: u32, end: u32, shift: u32, unused: [2]u32 = @splat(0) };
/// A row of the last pass whose keys and values go to the caches, or a row of
/// a draft: `first` is the first position of its text that the drafter has seen.
pub const Kept = extern struct { row: u32, pos: u32, slot: u32, first: u32 = 0 };
pub const none = std.math.maxInt(u32);

/// One row's token. `place` says where its keys and values go.
pub const Token = struct { id: u32, pos: u32, slot: u32 = 0, place: Place = .text };

/// A row of a text goes into the caches with its pass. The rows of a tree of
/// drafts stay out of them until it is known which are right. A tree hangs on
/// one token of its text, the root, and each draft continues a row before it.
pub const Place = union(enum) { text, root, after: u32 };

/// The length of a row's spans as a power of two: 128 keys in a sliding layer;
/// in a global one as many as it takes to have no more than `max_spans`.
pub fn spanShift(kind: Kind, pos: u32) u5 {
    var shift: u5 = sliding_shift;
    if (kind == .global) while (pos >> shift >= max_spans) : (shift += 1) {};
    return shift;
}

/// The first key a row at `pos` sees.
pub fn firstKey(kind: Kind, pos: u32) u32 {
    return if (kind == .global) 0 else (pos + 1) -| window;
}

fn spanCount(kind: Kind, pos: u32) u32 {
    const shift = spanShift(kind, pos);
    return (pos >> shift) - (firstKey(kind, pos) >> shift) + 1;
}

/// A row whose earlier keys are all in the caches, or go there in this pass.
pub fn plainRow(token: Token) Row {
    return .{ .pos = token.pos, .slot = token.slot, .spans = .{ spanCount(.sliding, token.pos), spanCount(.global, token.pos) } };
}

/// The rows of a pass. Those of trees must be among the first `max_tree`, and
/// a tree's root is the first token of its text that is not in the caches. No
/// path of a tree may have more than 17 rows: a row's own keys and values have
/// room for two blocks.
/// @returns Whether any row is part of a tree.
pub fn planRows(tokens: []const Token, out: []Row) bool {
    std.debug.assert(out.len == tokens.len);
    for (out, tokens) |*row, token| row.* = plainRow(token);
    var trees = false;
    for (tokens, 0..) |token, i| {
        if (token.place == .text) continue;
        std.debug.assert(i < max_tree);
        trees = true;
        var at: u32 = @intCast(i);
        while (true) {
            out[at].below[i / 32] |= @as(u32, 1) << @intCast(i % 32);
            at = switch (tokens[at].place) {
                .after => |row| row,
                .root => break,
                .text => unreachable,
            };
        }
        const root = tokens[at].pos;
        std.debug.assert(token.pos - root <= block);
        out[i].tail = root / block;
        out[i].kept = root % block;
    }
    return trees;
}

/// The first rows of `rows`, up to `most`, that can share a group: of one text,
/// with spans of one length; and the keys `first`..`last` that they see.
const Group = struct {
    rows: u32,
    first: u32,
    last: u32,
    shift: u5,

    fn of(kind: Kind, rows: []const Row, most: usize) Group {
        const shift = spanShift(kind, rows[0].pos);
        var g = Group{ .rows = 0, .first = none, .last = 0, .shift = shift };
        for (rows[0..@min(rows.len, most)]) |row| {
            if (row.slot != rows[0].slot or spanShift(kind, row.pos) != shift) break;
            // A text has one tree in a pass, so its rows agree on where the
            // caches end: the kernels read that from a group's first row.
            std.debug.assert(row.tail == rows[0].tail and row.kept == rows[0].kept);
            g.first = @min(g.first, firstKey(kind, row.pos));
            g.last = @max(g.last, row.pos);
            g.rows += 1;
        }
        return g;
    }
};

/// The spans of one kind of layer for a pass's rows, which are in the order of
/// their texts.
/// @returns The part of `out` that was filled.
pub fn planSpans(kind: Kind, rows: []const Row, out: []Span) []Span {
    var n: usize = 0;
    var from: u32 = 0;
    while (from < rows.len) {
        const g = Group.of(kind, rows[from..], group);
        var span = g.first >> g.shift;
        while (span <= g.last >> g.shift) : (span += 1) {
            out[n] = .{
                .row = from,
                .rows = g.rows,
                .slot = rows[from].slot,
                .key = span << g.shift,
                .end = @min((span + 1) << g.shift, g.last + 1),
                .shift = g.shift,
            };
            n += 1;
        }
        from += g.rows;
    }
    return out[0..n];
}

/// How many rows a fold of one kind of layer takes at most in a pass of these,
/// or null where spans are faster. A fold goes through all of its rows' keys on
/// one processor, so there have to be enough of them to keep all 32 busy, and
/// there is one for each of the two K/V heads: with few rows, one or two rows a
/// fold, and none where a row has many keys. Longer passes read their keys
/// once for `fold_group` rows, but from the caches only: rows of `trees`, whose
/// last keys are not there yet, stay at two.
pub fn foldRows(kind: Kind, rows: []const Row, trees: bool) ?u32 {
    const n = rows.len;
    var last: u32 = 0;
    for (rows) |row| last = @max(last, row.pos);
    const worth = if (kind == .sliding) n >= 4 else if (n <= 12) false else if (n <= 32) last < 8192 else if (n <= 64) last < 32768 else true;
    if (!worth) return null;
    return if (n <= 32) 1 else if (n <= 64 or trees) 2 else fold_group;
}

/// The same rows' keys as folds: one entry a group of up to `most` rows, for all
/// of its spans.
/// @returns The part of `out` that was filled.
pub fn planFolds(kind: Kind, rows: []const Row, most: u32, out: []Span) []Span {
    var n: usize = 0;
    var from: u32 = 0;
    while (from < rows.len) {
        const g = Group.of(kind, rows[from..], most);
        out[n] = .{
            .row = from,
            .rows = g.rows,
            .slot = rows[from].slot,
            .key = g.first >> g.shift << g.shift,
            .end = g.last + 1,
            .shift = g.shift,
        };
        n += 1;
        from += g.rows;
    }
    return out[0..n];
}

/// Rows of 16 a pass's products work on, and how many of them one launch
/// group takes: 1, 2 or 4.
pub fn tiles(rows: usize) struct { count: u32, width: u32 } {
    const count: u32 = @intCast(std.math.divCeil(usize, rows, 16) catch unreachable);
    const width: u32 = if (count == 1) 1 else if (count == 2) 2 else 4;
    return .{ .count = std.mem.alignForward(u32, count, width), .width = width };
}

test "a row's spans cover its keys once, however the pass is made up" {
    var out: [max_tasks]Span = undefined;
    var rows: [max_rows]Row = undefined;
    for ([_]u32{ 0, 100, 2000, 2040, 4090, 8190, 131000, 1048300 }) |start| {
        for (&rows, 0..) |*row, i| row.* = plainRow(.{ .id = 0, .pos = start + @as(u32, @intCast(i)), .slot = @intCast(i / 100) });
        for ([_]Kind{ .sliding, .global }) |kind| {
            const spans = planSpans(kind, &rows, &out);
            for (rows, 0..) |row, i| {
                const shift = spanShift(kind, row.pos);
                const first = firstKey(kind, row.pos);
                var seen: u32 = 0;
                var keys: u32 = 0;
                for (spans) |span| {
                    if (i < span.row or i >= span.row + span.rows) continue;
                    try std.testing.expectEqual(row.slot, span.slot);
                    try std.testing.expectEqual(@as(u32, shift), span.shift);
                    if (span.key > row.pos or span.key >> shift < first >> shift) continue;
                    try std.testing.expectEqual(seen, (span.key >> shift) - (first >> shift));
                    seen += 1;
                    keys += @min(span.end, row.pos + 1) - @max(span.key, first);
                }
                try std.testing.expectEqual(row.spans[@backingInt(kind)], seen);
                try std.testing.expect(seen <= max_spans);
                try std.testing.expectEqual(row.pos - first + 1, keys);
            }
        }
    }
}

test "folds are for passes that have enough of them" {
    var rows: [max_rows]Row = undefined;
    const Case = struct { rows: usize, last: u32, trees: bool = false, sliding: ?u32, global: ?u32 };
    for ([_]Case{
        .{ .rows = 1, .last = 100, .sliding = null, .global = null },
        .{ .rows = 4, .last = 100, .sliding = 1, .global = null },
        .{ .rows = 16, .last = 8191, .sliding = 1, .global = 1 },
        .{ .rows = 16, .last = 8192, .trees = true, .sliding = 1, .global = null },
        .{ .rows = 64, .last = 32767, .trees = true, .sliding = 2, .global = 2 },
        .{ .rows = 64, .last = 32768, .sliding = 2, .global = null },
        .{ .rows = 65, .last = 1 << 20, .sliding = 8, .global = 8 },
        .{ .rows = max_rows, .last = 300, .sliding = 8, .global = 8 },
        .{ .rows = max_rows, .last = 300, .trees = true, .sliding = 2, .global = 2 },
    }) |case| {
        for (rows[0..case.rows], 0..) |*row, i| row.* = plainRow(.{ .id = 0, .pos = case.last - @as(u32, @intCast(i)), .slot = 0 });
        try std.testing.expectEqual(case.sliding, foldRows(.sliding, rows[0..case.rows], case.trees));
        try std.testing.expectEqual(case.global, foldRows(.global, rows[0..case.rows], case.trees));
    }
}

test "a row is in one fold, which has all of its keys" {
    var out: [max_rows]Span = undefined;
    var rows: [max_rows]Row = undefined;
    for ([_]u32{ 0, 100, 2040, 4090, 8190, 131000, 1048300 }) |start| {
        for (&rows, 0..) |*row, i| row.* = plainRow(.{ .id = 0, .pos = start + @as(u32, @intCast(i)), .slot = @intCast(i / 100) });
        for ([_]Kind{ .sliding, .global }) |kind| {
            const most = 1 + start % fold_group;
            const folds = planFolds(kind, &rows, most, &out);
            var next: u32 = 0;
            for (folds) |fold| {
                try std.testing.expectEqual(next, fold.row);
                try std.testing.expect(fold.rows > 0 and fold.rows <= most);
                try std.testing.expectEqual(@as(u32, 0), fold.key % (@as(u32, 1) << @intCast(fold.shift)));
                for (rows[fold.row..][0..fold.rows]) |row| {
                    try std.testing.expectEqual(row.slot, fold.slot);
                    try std.testing.expectEqual(@as(u32, spanShift(kind, row.pos)), fold.shift);
                    try std.testing.expect(fold.key <= firstKey(kind, row.pos) and fold.end > row.pos);
                }
                next += fold.rows;
            }
            try std.testing.expectEqual(@as(u32, max_rows), next);
        }
    }
}

test "a tree's rows know the rows below them" {
    //      0 - 1 - 3
    //        \ 2 - 4 - 5
    const places = [_]Place{ .root, .{ .after = 0 }, .{ .after = 0 }, .{ .after = 1 }, .{ .after = 2 }, .{ .after = 4 } };
    const depth = [_]u32{ 0, 1, 1, 2, 2, 3 };
    const below = [_]u32{ 0b111111, 0b001010, 0b110100, 0b001000, 0b110000, 0b100000 };
    // Alone, and behind rows of another text.
    for ([_]u32{ 0, 5 }) |first| {
        var tokens: [5 + places.len]Token = undefined;
        for (tokens[0..first], 0..) |*token, i| token.* = .{ .id = 0, .pos = 70 + @as(u32, @intCast(i)), .slot = 1 };
        for (tokens[first..][0..places.len], places, depth) |*token, place, k| token.* = .{ .id = 0, .pos = 1000 + k, .place = switch (place) {
            .after => |row| .{ .after = first + row },
            else => place,
        } };
        var rows: [tokens.len]Row = undefined;
        const n = first + places.len;
        try std.testing.expect(planRows(tokens[0..n], rows[0..n]));
        for (rows[first..n], below) |row, want| {
            try std.testing.expectEqual(want << @intCast(first), row.below[0]);
            try std.testing.expectEqual(@as(u32, 0), row.below[1]);
            try std.testing.expectEqual(@as(u32, 1000 / 16), row.tail);
            try std.testing.expectEqual(@as(u32, 1000 % 16), row.kept);
        }
        for (rows[0..first], tokens[0..first]) |row, token| try std.testing.expectEqual(plainRow(token), row);
        // Rows that share a group agree on where their text's caches end.
        var spans: [max_tasks]Span = undefined;
        for ([_]Kind{ .sliding, .global }) |kind| for (planFolds(kind, rows[0..n], 2, &spans)) |fold| {
            for (rows[fold.row..][0..fold.rows]) |row| try std.testing.expectEqual(rows[fold.row].tail, row.tail);
        };
        if (first > 0) try std.testing.expect(!planRows(tokens[0..first], rows[0..first]));
    }
}

test "tiles" {
    for ([_][3]u32{ .{ 1, 1, 1 }, .{ 16, 1, 1 }, .{ 17, 2, 2 }, .{ 33, 4, 4 }, .{ 64, 4, 4 }, .{ 65, 8, 4 }, .{ 256, 16, 4 } }) |c| {
        const t = tiles(c[0]);
        try std.testing.expectEqual(c[1], t.count);
        try std.testing.expectEqual(c[2], t.width);
    }
}

test "slots share what the card has left" {
    const gib = 1 << 30;
    const slot = SlotMemory{ .fixed = 39 * 2 * 256 * 4160, .per_block = 13 * 2 * 4160 };
    // An R9700 beside the weights: 16.1 GiB.
    try std.testing.expectEqual(@as(u32, 524288), slot.mostTokens(15 * gib, 4, 524288));
    try std.testing.expectEqual(@as(u32, 1048576), slot.mostTokens(15 * gib, 2, 1048576));
    try std.testing.expectEqual(@as(u32, 282624), slot.mostTokens(15 * gib, 8, 524288));
    // A card with little left, and one with too little.
    try std.testing.expectEqual(@as(u32, 0), slot.mostTokens(gib / 2, 8, 262144));
    try std.testing.expectEqual(@as(u32, 5000), slot.mostTokens(gib, 1, 5000));
    for ([_]u64{ gib / 2, gib, 3 * gib, 7 * gib + 12345, 15 * gib }) |bytes| for (1..9) |n| {
        const slots: u32 = @intCast(n);
        const most = slot.mostTokens(bytes, slots, 1 << 20);
        try std.testing.expect(most % 4096 == 0);
        if (most > 0) try std.testing.expect(slots * (slot.fixed + slot.per_block * SlotMemory.blocksOf(most)) <= bytes);
        if (most < 1 << 20) try std.testing.expect(slots * (slot.fixed + slot.per_block * SlotMemory.blocksOf(most + 4096)) > bytes);
    };
}
