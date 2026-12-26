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
/// Rows of a fold: a group that walks through all keys of its rows.
pub const fold_group = 8;
/// A pass over that many rows or more, all of whose keys are in the caches,
/// takes folds. With fewer of them, many processors would have nothing to do.
pub const fold_rows = 96;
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

pub const Token = struct { id: u32, pos: u32, slot: u32 = 0 };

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

/// Rows of a tree of drafts that hangs on the token at `root`, the first one
/// not in the caches. `parents[i]` is the row that row i continues, an earlier
/// one, or null for the root itself. No path may have more than 17 rows: a
/// row's own keys and values have room for two blocks.
pub fn treeRows(tokens: []const Token, parents: []const ?u32, out: []Row) void {
    std.debug.assert(tokens.len <= max_tree and parents.len == tokens.len and out.len == tokens.len);
    for (out, tokens) |*row, token| row.* = plainRow(token);
    for (0..out.len) |i| {
        var at: u32 = @intCast(i);
        while (true) {
            out[at].below[i / 32] |= @as(u32, 1) << @intCast(i % 32);
            at = parents[at] orelse break;
        }
        const root = tokens[at].pos;
        std.debug.assert(tokens[i].pos - root <= block);
        out[i].tail = root / block;
        out[i].kept = root % block;
    }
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

/// The same rows' keys as folds: one entry a group, for all of its spans. Every
/// row then has one partial result, which `spans` says.
/// @returns The part of `out` that was filled.
pub fn planFolds(kind: Kind, rows: []Row, out: []Span) []Span {
    var n: usize = 0;
    var from: u32 = 0;
    while (from < rows.len) {
        const g = Group.of(kind, rows[from..], fold_group);
        out[n] = .{
            .row = from,
            .rows = g.rows,
            .slot = rows[from].slot,
            .key = g.first >> g.shift << g.shift,
            .end = g.last + 1,
            .shift = g.shift,
        };
        for (rows[from..][0..g.rows]) |*row| row.spans[@backingInt(kind)] = 1;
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

test "a row is in one fold, which has all of its keys" {
    var out: [max_rows]Span = undefined;
    var rows: [max_rows]Row = undefined;
    for ([_]u32{ 0, 100, 2040, 4090, 8190, 131000, 1048300 }) |start| {
        for (&rows, 0..) |*row, i| row.* = plainRow(.{ .id = 0, .pos = start + @as(u32, @intCast(i)), .slot = @intCast(i / 100) });
        for ([_]Kind{ .sliding, .global }) |kind| {
            const folds = planFolds(kind, &rows, &out);
            var next: u32 = 0;
            for (folds) |fold| {
                try std.testing.expectEqual(next, fold.row);
                try std.testing.expect(fold.rows > 0 and fold.rows <= fold_group);
                try std.testing.expectEqual(@as(u32, 0), fold.key % (@as(u32, 1) << @intCast(fold.shift)));
                for (rows[fold.row..][0..fold.rows]) |row| {
                    try std.testing.expectEqual(row.slot, fold.slot);
                    try std.testing.expectEqual(@as(u32, spanShift(kind, row.pos)), fold.shift);
                    try std.testing.expect(fold.key <= firstKey(kind, row.pos) and fold.end > row.pos);
                    try std.testing.expectEqual(@as(u32, 1), row.spans[@backingInt(kind)]);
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
    const parents = [_]?u32{ null, 0, 0, 1, 2, 4 };
    const depth = [_]u32{ 0, 1, 1, 2, 2, 3 };
    var tokens: [parents.len]Token = undefined;
    for (&tokens, depth) |*token, k| token.* = .{ .id = 0, .pos = 1000 + k };
    var rows: [parents.len]Row = undefined;
    treeRows(&tokens, &parents, &rows);
    const below = [_]u32{ 0b111111, 0b001010, 0b110100, 0b001000, 0b110000, 0b100000 };
    for (rows, below) |row, want| {
        try std.testing.expectEqual(want, row.below[0]);
        try std.testing.expectEqual(@as(u32, 0), row.below[1]);
        try std.testing.expectEqual(@as(u32, 1000 / 16), row.tail);
        try std.testing.expectEqual(@as(u32, 1000 % 16), row.kept);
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
    const slot = SlotMemory{ .fixed = 39 * 2 * 256 * 8192, .per_block = 13 * 2 * 8192 };
    // An R9700 beside the weights: 16.1 GiB.
    try std.testing.expectEqual(@as(u32, 262144), slot.mostTokens(15 * gib, 4, 262144));
    try std.testing.expectEqual(@as(u32, 1048576), slot.mostTokens(15 * gib, 1, 1048576));
    try std.testing.expectEqual(@as(u32, 135168), slot.mostTokens(15 * gib, 8, 262144));
    // A card with little left, and one with too little.
    try std.testing.expectEqual(@as(u32, 0), slot.mostTokens(gib, 8, 262144));
    try std.testing.expectEqual(@as(u32, 5000), slot.mostTokens(gib, 1, 5000));
    for ([_]u64{ gib / 2, gib, 3 * gib, 7 * gib + 12345, 15 * gib }) |bytes| for (1..9) |n| {
        const slots: u32 = @intCast(n);
        const most = slot.mostTokens(bytes, slots, 1 << 20);
        try std.testing.expect(most % 4096 == 0);
        if (most > 0) try std.testing.expect(slots * (slot.fixed + slot.per_block * SlotMemory.blocksOf(most)) <= bytes);
        if (most < 1 << 20) try std.testing.expect(slots * (slot.fixed + slot.per_block * SlotMemory.blocksOf(most + 4096)) > bytes);
    };
}
