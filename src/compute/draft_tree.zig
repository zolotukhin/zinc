//! Growing a tree of drafts from a block drafter's proposals.
//! @section Inference Runtime
//!
//! A block drafter (DFlash2) proposes `candidates` tokens for each of the next
//! positions at once, and scores each by how well it follows each candidate of
//! the position before. The paths through them that start at the last token
//! form a tree. Rows of one pass cost little more than one row, so the target
//! checks the likeliest part of the tree, not one path of it.
const std = @import("std");

/// Positions a proposal reaches, candidates of each, and drafts of a tree at most.
pub const max_depth = 15;
pub const candidates = 16;
pub const max_nodes = 63;

/// What a drafter's last launch leaves for the host: a position's candidates,
/// and score[candidate of the position before][candidate]. All rows of the
/// first position's scores are for the last token of the text.
pub const Proposal = extern struct {
    tokens: [max_depth][candidates]u32,
    scores: [max_depth][candidates][candidates]f32,
};

/// A draft: `parent` is the index of the draft it continues, or null for the
/// text's last token. `chance`: how likely the text takes the path to it.
pub const Node = struct { token: u32, parent: ?u32, depth: u32, chance: f32, candidate: u8 };

/// Drafts taken from an earlier part of the text itself: a tree that is one
/// path. `chance`: how likely the next of them is right, those before it
/// included. `next`: how likely each one after that, if the one before it is.
pub const Copy = struct { tokens: []const u32, chance: f32, next: f32 };

/// A drafter is surer than its hits justify; its scores are scaled down by this.
const sharpness = 0.65;

/// Drafts that follow a text's last token, taken one at a time, the likeliest
/// first: at any time the ones taken are a tree.
pub const Tree = struct {
    steps: Steps,
    /// The deepest draft it may take.
    depth: u32,
    room: [max_nodes]Node = undefined,
    n: u32 = 0,
    /// Each entry stands for a draft and, less likely than it, its later siblings.
    open: [2 * max_nodes + 1]Entry = undefined,
    n_open: u32 = 0,
    /// The entry of the likeliest draft not taken.
    best: u32 = 0,
    /// Where the drafts come from instead, if they are a copy.
    copy: ?Copy = null,

    /// @param copy Its tokens must outlive the tree.
    pub fn startCopy(self: *Tree, copy: Copy) void {
        std.debug.assert(copy.tokens.len <= max_nodes);
        self.copy = copy;
        self.n = 0;
    }

    /// @param proposal Must outlive the tree.
    pub fn start(self: *Tree, proposal: *const Proposal, depth: u32) void {
        std.debug.assert(depth <= max_depth);
        self.copy = null;
        self.steps.proposal = proposal;
        self.steps.known = @splat(0);
        self.depth = depth;
        self.n = 0;
        self.n_open = 0;
        if (depth == 0) return;
        self.open[0] = .{ .parent = null, .depth = 0, .from = 0, .rank = 0, .reach = 1, .chance = self.steps.get(0, 0).chance[0] };
        self.n_open = 1;
        self.best = 0;
    }

    pub fn nodes(self: *const Tree) []const Node {
        return self.room[0..self.n];
    }

    /// How likely the text takes the next draft; zero when none is left.
    pub fn chance(self: *const Tree) f32 {
        if (self.copy) |copy| return if (self.n == copy.tokens.len) 0 else copy.chance;
        return if (self.n_open == 0 or self.n == max_nodes) 0 else self.open[self.best].chance;
    }

    pub fn take(self: *Tree) void {
        if (self.copy) |*copy| {
            self.room[self.n] = .{ .token = copy.tokens[self.n], .parent = if (self.n == 0) null else self.n - 1, .depth = self.n + 1, .chance = copy.chance, .candidate = 0 };
            self.n += 1;
            copy.chance *= copy.next;
            return;
        }
        const at = self.open[self.best];
        self.n_open -= 1;
        self.open[self.best] = self.open[self.n_open];
        const step = self.steps.get(at.depth, at.from);
        const candidate = step.order[at.rank];
        self.room[self.n] = .{ .token = self.steps.proposal.tokens[at.depth][candidate], .parent = at.parent, .depth = at.depth + 1, .chance = at.chance, .candidate = candidate };
        self.n += 1;
        if (at.rank + 1 < candidates) {
            var next = at;
            next.rank += 1;
            next.chance = at.reach * step.chance[next.rank];
            self.push(next);
        }
        if (at.depth + 1 < self.depth) self.push(.{
            .parent = self.n - 1,
            .depth = at.depth + 1,
            .from = candidate,
            .rank = 0,
            .reach = at.chance,
            .chance = at.chance * self.steps.get(at.depth + 1, candidate).chance[0],
        });
        self.best = 0;
        for (self.open[0..self.n_open], 0..) |entry, i| if (entry.chance > self.open[self.best].chance) {
            self.best = @intCast(i);
        };
    }

    fn push(self: *Tree, entry: Entry) void {
        self.open[self.n_open] = entry;
        self.n_open += 1;
    }
};

/// The draft after `parent` that proposes `token`, if the tree has it.
pub fn child(nodes: []const Node, parent: ?u32, token: u32) ?u32 {
    const from: usize = if (parent) |p| p + 1 else 0;
    for (nodes[from..], from..) |node, i| if (node.token == token and node.parent == parent) return @intCast(i);
    return null;
}

/// 16 rows more cost a pass little, two or four times as many a bit more: how
/// many drafts to check, from the time a cycle takes with each count of rows
/// and the tokens that the drafts' chances promise.
pub const Size = struct {
    pub const rows = [_]u32{ 16, 32, 64 };
    /// Milliseconds a cycle takes with each count of rows, as measured so far.
    ms: [rows.len]f32,

    /// Fill the pass with drafts, whichever text they are for, the likeliest
    /// first, and say how many of each tree's to check. The last token of each
    /// of `texts` texts has a row of its own, drafts or not.
    pub fn choose(self: *const Size, trees: []Tree, texts: u32, take: []u32) void {
        std.debug.assert(take.len == trees.len and texts >= trees.len);
        @memset(take, 0);
        var rate: f32 = 0;
        var tokens: f32 = @floatFromInt(texts);
        var used = texts;
        for (rows, self.ms) |count, ms| {
            if (texts > count) continue;
            while (used < count) : (used += 1) {
                var most: f32 = 0;
                var next: ?*Tree = null;
                for (trees) |*tree| if (tree.chance() > most) {
                    most = tree.chance();
                    next = tree;
                };
                (next orelse break).take();
                tokens += most;
            }
            if (tokens / ms <= rate) continue;
            rate = tokens / ms;
            for (take, trees) |*n, tree| n.* = tree.n;
        }
    }

    pub fn learn(self: *Size, used: u32, ms: f32) void {
        for (rows, &self.ms) |count, *known| if (used <= count) {
            // A stall says nothing about the next cycle.
            if (ms < 2 * known.*) known.* += (ms - known.*) / 16;
            return;
        };
    }
};

const Entry = struct { parent: ?u32, depth: u32, from: u8, rank: u8, reach: f32, chance: f32 };

/// A position's candidates after one candidate of the position before, best first.
const Step = struct { order: [candidates]u8, chance: [candidates]f32 };
const Steps = struct {
    proposal: *const Proposal = undefined,
    known: [max_depth]u16 = @splat(0),
    table: [max_depth][candidates]Step = undefined,

    fn get(self: *Steps, depth: u32, from: u8) *const Step {
        const step = &self.table[depth][from];
        const bit = @as(u16, 1) << @intCast(from);
        if (self.known[depth] & bit != 0) return step;
        self.known[depth] |= bit;
        const scores = &self.proposal.scores[depth][from];
        for (&step.order, 0..) |*o, i| o.* = @intCast(i);
        std.sort.insertion(u8, &step.order, scores, struct {
            fn before(s: *const [candidates]f32, a: u8, b: u8) bool {
                return s[a] > s[b];
            }
        }.before);
        const top = scores[step.order[0]];
        var sum: f32 = 0;
        for (&step.chance, step.order) |*c, o| {
            c.* = @exp(sharpness * (scores[o] - top));
            sum += c.*;
        }
        for (&step.chance) |*c| c.* /= sum;
        return step;
    }
};

fn testProposal(seed: u64) Proposal {
    var random = std.Random.DefaultPrng.init(seed);
    var p: Proposal = undefined;
    for (&p.tokens, 0..) |*row, d| for (row, 0..) |*token, i| {
        token.* = @intCast(100 * d + i);
    };
    for (&p.scores) |*from| for (from) |*row| for (row) |*score| {
        score.* = 8 * random.random().floatNorm(f32);
    };
    p.scores[0] = @splat(p.scores[0][0]);
    return p;
}

fn testGrow(tree: *Tree, p: *const Proposal, depth: u32) []const Node {
    tree.start(p, depth);
    while (tree.chance() > 0) tree.take();
    return tree.nodes();
}

test "a tree holds the likeliest drafts, each after its parent" {
    const p = testProposal(7);
    var tree: Tree = .{ .steps = .{}, .depth = 0 };
    const nodes = testGrow(&tree, &p, max_depth);
    try std.testing.expectEqual(max_nodes, nodes.len);
    var last: f32 = 1;
    for (nodes, 0..) |node, i| {
        try std.testing.expect(node.chance <= last + 1e-6);
        last = node.chance;
        if (node.parent) |parent| {
            try std.testing.expect(parent < i);
            try std.testing.expectEqual(nodes[parent].depth + 1, node.depth);
            try std.testing.expect(node.chance <= nodes[parent].chance);
        } else try std.testing.expectEqual(@as(u32, 1), node.depth);
        try std.testing.expectEqual(p.tokens[node.depth - 1][node.candidate], node.token);
        try std.testing.expectEqual(@as(?u32, @intCast(i)), child(nodes, node.parent, node.token));
    }
    try std.testing.expectEqual(@as(?u32, null), child(nodes, null, 1 << 20));
    // Nothing likelier was left out: each draft's own best continuation that is
    // missing is no likelier than the last draft taken.
    var steps: Steps = .{ .proposal = &p };
    for (nodes, 0..) |node, i| {
        if (node.depth == max_depth) continue;
        const step = steps.get(node.depth, node.candidate);
        for (step.order, step.chance) |o, chance|
            if (child(nodes, @intCast(i), p.tokens[node.depth][o]) == null)
                try std.testing.expect(node.chance * chance <= last + 1e-6);
    }
}

test "a tree's depth is kept" {
    const p = testProposal(8);
    var tree: Tree = .{ .steps = .{}, .depth = 0 };
    for (testGrow(&tree, &p, 2)) |node| try std.testing.expect(node.depth <= 2);
    try std.testing.expectEqual(@as(usize, 0), testGrow(&tree, &p, 0).len);
    // One position has only its candidates.
    try std.testing.expectEqual(@as(usize, candidates), testGrow(&tree, &p, 1).len);
}

test "a copy is one path, and shares a pass with trees" {
    var sure = testProposal(9);
    for (&sure.scores) |*from| for (from) |*row| for (row, 0..) |*score, i| {
        score.* = if (i == 0) 20 else 0;
    };
    var tokens: [40]u32 = undefined;
    for (&tokens, 0..) |*token, i| token.* = @intCast(7 * i);
    var trees: [2]Tree = @splat(.{ .steps = .{}, .depth = 0 });
    // The same tree object goes from drafts to a copy and back.
    trees[0].start(&sure, max_depth);
    trees[0].take();
    trees[0].startCopy(.{ .tokens = &tokens, .chance = 0.9, .next = 0.95 });
    var last: f32 = 1;
    while (trees[0].chance() > 0) {
        try std.testing.expect(trees[0].chance() < last);
        last = trees[0].chance();
        trees[0].take();
    }
    var at: ?u32 = null;
    for (tokens, 0..) |token, i| {
        at = child(trees[0].nodes(), at, token);
        try std.testing.expectEqual(@as(?u32, @intCast(i)), at);
        try std.testing.expectEqual(@as(u32, @intCast(i + 1)), trees[0].nodes()[i].depth);
    }
    try std.testing.expectEqual(tokens.len, trees[0].nodes().len);
    // Beside 15 sure drafts it gets the rest of the rows. Alone, a sure one gets all it can use.
    const size: Size = .{ .ms = .{ 27, 28, 31 } };
    var take: [2]u32 = undefined;
    trees[0].startCopy(.{ .tokens = &tokens, .chance = 0.9, .next = 0.95 });
    trees[1].start(&sure, max_depth);
    size.choose(&trees, 2, &take);
    try std.testing.expect(take[0] >= 32 and take[1] >= 15);
    trees[0].startCopy(.{ .tokens = &tokens, .chance = 0.99, .next = 0.99 });
    size.choose(trees[0..1], 1, take[0..1]);
    try std.testing.expectEqual(@as(u32, tokens.len), take[0]);
    trees[0].start(&sure, 1);
    try std.testing.expectEqual(@as(u32, 0), trees[0].n);
    trees[0].take();
    try std.testing.expectEqual(sure.tokens[0][0], trees[0].nodes()[0].token);
}

test "a pass's size follows what its drafts promise" {
    // One likely draft after another, or 16 guesses at each position.
    var sure: Proposal = undefined;
    for (&sure.tokens, 0..) |*row, d| for (row, 0..) |*token, i| {
        token.* = @intCast(100 * d + i);
    };
    var guess = sure;
    for (&sure.scores) |*from| for (from) |*row| for (row, 0..) |*score, i| {
        score.* = if (i == 0) 20 else 0;
    };
    guess.scores = @splat(@splat(@splat(0)));
    var trees: [3]Tree = @splat(.{ .steps = .{}, .depth = 0 });
    var take: [3]u32 = undefined;
    var size: Size = .{ .ms = .{ 27, 29, 33 } };
    // Sure drafts fill a tile; beyond them only guesses are left.
    trees[0].start(&sure, max_depth);
    size.choose(trees[0..1], 1, take[0..1]);
    try std.testing.expectEqual(@as(u32, 15), take[0]);
    // Guesses, 1 in 16 each, are not worth the time of more rows.
    trees[0].start(&guess, max_depth);
    size.choose(trees[0..1], 1, take[0..1]);
    try std.testing.expectEqual(@as(u32, 15), take[0]);
    // Two sure texts want two tiles, and a third that only guesses gets what is left.
    trees[0].start(&sure, max_depth);
    trees[1].start(&guess, max_depth);
    trees[2].start(&sure, max_depth);
    size.choose(&trees, 3, &take);
    try std.testing.expectEqual(@as(u32, 15), take[0]);
    try std.testing.expectEqual(@as(u32, 0), take[1]);
    try std.testing.expectEqual(@as(u32, 14), take[2]);
    // Beside eleven texts that do not draft, 16 rows are too few for the sure
    // drafts; the second tile's other rows cost nothing, so guesses fill them.
    trees[0].start(&sure, max_depth);
    size.choose(trees[0..1], 12, take[0..1]);
    try std.testing.expectEqual(@as(u32, 20), take[0]);
    for (0..200) |_| size.learn(31, 40);
    try std.testing.expectApproxEqAbs(@as(f32, 40), size.ms[1], 0.1);
    size.learn(31, 400);
    try std.testing.expectApproxEqAbs(@as(f32, 40), size.ms[1], 0.1);
}
