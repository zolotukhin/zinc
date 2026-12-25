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

/// A drafter is surer than its hits justify; its scores are scaled down by this.
const sharpness = 0.65;

/// Fill `out` with the likeliest drafts, best first, none deeper than `depth`.
/// Any number of the first ones is a tree too.
/// @returns The part of `out` that was filled: all, unless drafts ran out.
pub fn grow(proposal: *const Proposal, depth: u32, out: []Node) []Node {
    std.debug.assert(depth <= max_depth and out.len <= max_nodes);
    if (depth == 0) return out[0..0];
    var steps: Steps = .{ .proposal = proposal };
    // Each entry stands for a draft and, less likely than it, its later siblings.
    var open: [2 * max_nodes + 1]Entry = undefined;
    open[0] = .{ .parent = null, .depth = 0, .from = 0, .rank = 0, .reach = 1, .chance = steps.get(0, 0).chance[0] };
    var n_open: usize = 1;
    var n: usize = 0;
    while (n < out.len and n_open > 0) : (n += 1) {
        var best: usize = 0;
        for (open[0..n_open], 0..) |entry, i| if (entry.chance > open[best].chance) {
            best = i;
        };
        const at = open[best];
        n_open -= 1;
        open[best] = open[n_open];
        const step = steps.get(at.depth, at.from);
        const candidate = step.order[at.rank];
        out[n] = .{ .token = proposal.tokens[at.depth][candidate], .parent = at.parent, .depth = at.depth + 1, .chance = at.chance, .candidate = candidate };
        if (at.rank + 1 < candidates) {
            open[n_open] = at;
            open[n_open].rank += 1;
            open[n_open].chance = at.reach * step.chance[at.rank + 1];
            n_open += 1;
        }
        if (at.depth + 1 < depth) {
            open[n_open] = .{
                .parent = @intCast(n),
                .depth = at.depth + 1,
                .from = candidate,
                .rank = 0,
                .reach = at.chance,
                .chance = at.chance * steps.get(at.depth + 1, candidate).chance[0],
            };
            n_open += 1;
        }
    }
    return out[0..n];
}

/// The draft after `parent` that proposes `token`, if the tree has it.
pub fn child(nodes: []const Node, parent: ?u32, token: u32) ?u32 {
    const from: usize = if (parent) |p| p + 1 else 0;
    for (nodes[from..], from..) |node, i| if (node.token == token and node.parent == parent) return @intCast(i);
    return null;
}

/// A tile (16 rows) more costs a pass little, two or four times as much a bit
/// more: how many drafts to check, from the time a cycle takes with each
/// count and the tokens the tree's chances promise.
pub const Size = struct {
    /// Drafts that fill one, two and four tiles with the last token.
    pub const counts = [_]u32{ 15, 31, 63 };
    /// Milliseconds a cycle takes with each count, as measured so far.
    ms: [counts.len]f32,

    pub fn choose(self: *const Size, nodes: []const Node) u32 {
        var best: u32 = 0;
        var rate: f32 = 0;
        var tokens: f32 = 1;
        var at: usize = 0;
        for (counts, self.ms) |count, ms| {
            const to = @min(count, nodes.len);
            for (nodes[at..to]) |node| tokens += node.chance;
            at = to;
            if (tokens / ms > rate) {
                rate = tokens / ms;
                best = @intCast(to);
            }
        }
        return best;
    }

    pub fn learn(self: *Size, drafts: u32, ms: f32) void {
        for (counts, &self.ms) |count, *known| if (drafts <= count) {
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
    proposal: *const Proposal,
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

test "a tree holds the likeliest drafts, each after its parent" {
    const p = testProposal(7);
    var room: [max_nodes]Node = undefined;
    const nodes = grow(&p, max_depth, &room);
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
    var room: [max_nodes]Node = undefined;
    for (grow(&p, 2, &room)) |node| try std.testing.expect(node.depth <= 2);
    try std.testing.expectEqual(@as(usize, 0), grow(&p, 0, &room).len);
    // One position has only its candidates.
    try std.testing.expectEqual(@as(usize, candidates), grow(&p, 1, &room).len);
}

test "a tree's size follows what its drafts promise" {
    var nodes: [max_nodes]Node = undefined;
    var size: Size = .{ .ms = .{ 27, 29, 33 } };
    for (&nodes) |*node| node.* = .{ .token = 0, .parent = null, .depth = 1, .chance = 0.001, .candidate = 0 };
    try std.testing.expectEqual(@as(u32, 15), size.choose(&nodes));
    for (&nodes) |*node| node.chance = 0.2;
    try std.testing.expectEqual(@as(u32, 63), size.choose(&nodes));
    for (nodes[31..]) |*node| node.chance = 0.01;
    try std.testing.expectEqual(@as(u32, 31), size.choose(&nodes));
    try std.testing.expectEqual(@as(u32, 9), size.choose(nodes[0..9]));
    for (0..200) |_| size.learn(31, 40);
    try std.testing.expectApproxEqAbs(@as(f32, 40), size.ms[1], 0.1);
    size.learn(31, 400);
    try std.testing.expectApproxEqAbs(@as(f32, 40), size.ms[1], 0.1);
    try std.testing.expectEqual(@as(u32, 63), size.choose(&nodes));
}
