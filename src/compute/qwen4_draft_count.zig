//! Adaptive draft count for Qwen4's MTP head.
//! @section Inference Runtime
//!
//! Picks the number of drafts per cycle with the most expected tokens per
//! millisecond, from running estimates of each count's cycle time and each
//! depth's acceptance. The estimates live as long as the engine, across
//! requests.
const std = @import("std");

/// Most drafts the MTP head proposes in one cycle.
pub const max_draft: u32 = 7;

/// Cycles between probes of a count next to the best one.
const probe_period: u32 = 32;

/// Weight of a new cycle in a running estimate once its first cycles have
/// been averaged in.
const alpha: f32 = 0.1;

pub const DraftCount = struct {
    /// Running cost of a cycle with k drafts (ms), index k; seeded from
    /// R9700 verify timings plus about 1 ms per draft. Until count k has been
    /// timed, its cost moves with every timed count's (observe): the seed
    /// gives the curve's shape, the cycles its level.
    cycle_ms: [max_draft + 1]f32 = .{ 0, 13.1, 15.6, 17.9, 20.4, 22.9, 25.8, 28.9 },
    /// Cycles that timed cycle_ms[k].
    cycle_seen: [max_draft + 1]u32 = @splat(0),
    /// Running acceptance of draft d given drafts before it were accepted.
    accept: [max_draft]f32 = .{ 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5 },
    /// Cycles that measured accept[d].
    accept_seen: [max_draft]u32 = @splat(0),
    cycles_since_probe: u32 = 0,
    /// The next probe tries one draft fewer than the best count (else one more).
    probe_down: bool = false,
    /// Cycles observed.
    cycles: u32 = 0,

    /// Draft count with the most expected tokens per millisecond, at most
    /// `limit` (and at least 1). A depth seen fewer than 8 times borrows the
    /// one before it.
    /// Every 32 cycles it tries one more, and the next time one fewer (the
    /// other way where `limit` or 1 leaves no choice), so the costs on both
    /// sides and the deeper acceptance stay measured: with probes one way
    /// only, a count below the best was never timed and kept its seed.
    pub fn choose(self: *DraftCount, requested_limit: u32) u32 {
        const limit = std.math.clamp(requested_limit, 1, max_draft);
        const top = self.best(limit);
        self.cycles_since_probe +|= 1;
        if (self.cycles_since_probe >= probe_period and limit > 1) {
            const down = top > 1 and (self.probe_down or top == limit);
            self.cycles_since_probe = 0;
            self.probe_down = !down;
            return if (down) top - 1 else top + 1;
        }
        return top;
    }

    /// The count choose() would take outside a probe; `limit` is 1..max_draft.
    pub fn best(self: *const DraftCount, limit: u32) u32 {
        var top: u32 = 1;
        var top_rate: f32 = 0;
        var expected: f32 = 1;
        var reach: f32 = 1;
        var p: f32 = self.accept[0];
        var k: u32 = 1;
        while (k <= limit) : (k += 1) {
            if (k == 1 or self.accept_seen[k - 1] >= 8) p = self.accept[k - 1];
            reach *= p;
            expected += reach;
            const rate = expected / self.cycle_ms[k];
            if (rate > top_rate) {
                top_rate = rate;
                top = k;
            }
        }
        return top;
    }

    /// Fold in a cycle of `k` drafts, `accepted` of them accepted, that took
    /// `ms`. Its time joins cycle_ms[k] as a running mean whose seed counts
    /// as one cycle, then with weight 0.1 per cycle. Counts not yet timed
    /// move by the same amount, so a slower context (or card) raises the
    /// whole curve and not only the count in use, which would otherwise look
    /// cheap next to stale seeds. Draft d is judged when every draft before
    /// it was accepted. A cycle without drafts (or past max_draft) is ignored.
    pub fn observe(self: *DraftCount, k: u32, accepted: u32, ms: f32) void {
        if (k == 0 or k > max_draft) return;
        const n = self.cycle_seen[k];
        const weight: f32 = @max(alpha, 1.0 / @as(f32, @floatFromInt(n + 2)));
        const delta = weight * (ms - self.cycle_ms[k]);
        self.cycle_ms[k] += delta;
        self.cycle_seen[k] = n + 1;
        for (self.cycle_ms[1..], self.cycle_seen[1..]) |*c, seen| {
            if (seen == 0) c.* = @max(0.1, c.* + delta);
        }
        for (0..@min(k, accepted + 1)) |d| {
            if (self.accept_seen[d] == 0 and d > 0) self.accept[d] = self.accept[d - 1];
            const hit: f32 = if (accepted > d) 1.0 else 0.0;
            self.accept[d] += alpha * (hit - self.accept[d]);
            self.accept_seen[d] += 1;
        }
        self.cycles +%= 1;
    }

    /// One stderr line per cycle (ZINC_MTP_ADAPT_LOG=1), and the estimates
    /// every 32 cycles.
    pub fn log(self: *const DraftCount, k: u32, accepted: u32, ms: f32) void {
        std.debug.print("mtp-adapt k={d} accepted={d} ms={d:.3}\n", .{ k, accepted, ms });
        if (self.cycles % probe_period != 0) return;
        std.debug.print("mtp-adapt-est cycle_ms", .{});
        for (self.cycle_ms[1..], self.cycle_seen[1..]) |c, seen| std.debug.print(" {d:.2}/{d}", .{ c, seen });
        std.debug.print(" accept", .{});
        for (self.accept, self.accept_seen) |a, seen| std.debug.print(" {d:.3}/{d}", .{ a, seen });
        std.debug.print("\n", .{});
    }
};

/// How many of a block drafter's proposals to verify. It proposes `max_draft`
/// tokens at once and says how likely each is if those before it are right, so
/// every cycle takes the count with the most expected tokens per millisecond.
pub const BlockCount = struct {
    /// Running time of a verify of k drafts (ms), index k; seeded from R9700
    /// timings, which give the curve's shape where a count was not timed.
    verify_ms: [max_draft + 1]f32 = .{ 0, 6.7, 7.2, 7.6, 8.8, 9.3, 9.7, 10.2 },
    /// Running time of a draft (ms).
    draft_ms: f32 = 0.75,

    /// The count for proposals with these chances; `limit` is 1 or more.
    pub fn choose(self: *const BlockCount, chance: []const f32, limit: u32) u32 {
        var top: u32 = 1;
        var top_rate: f32 = 0;
        var expected: f32 = 1;
        var reach: f32 = 1;
        for (chance[0..@min(limit, chance.len)], 1..) |p, k| {
            reach *= likely(p);
            expected += reach;
            const rate = expected / (self.verify_ms[k] + self.draft_ms);
            if (rate > top_rate) {
                top_rate = rate;
                top = @intCast(k);
            }
        }
        return top;
    }

    /// Fold in a cycle that verified `k` drafts in `verify_ms`.
    pub fn observe(self: *BlockCount, k: u32, verify_ms: f32, draft_ms: f32) void {
        if (k == 0 or k > max_draft) return;
        timed(self.verify_ms[1..], k - 1, verify_ms);
        timed((&self.draft_ms)[0..1], 0, draft_ms);
    }
};

/// Of several requests in one pass, how many of each one's proposals it
/// verifies: the likeliest of all, as many as give the most expected tokens per
/// millisecond.
pub const PassCount = struct {
    pub const max_requests = 8;
    pub const max_rows = 16;

    /// Running time of a pass (ms), by its requests and by its rows, one fewer
    /// each; seeded from R9700 timings.
    pass_ms: [max_requests][max_rows]f32 = seeds: {
        var ms: [max_requests][max_rows]f32 = undefined;
        for (&ms, 0..) |*of, others| for (of, [max_rows]f32{ 6.3, 7.1, 7.5, 8.3, 10.0, 10.6, 11.2, 11.8, 14.0, 14.6, 15.2, 15.8, 16.4, 17.0, 17.6, 18.2 }) |*m, one| {
            m.* = one + 0.35 * @as(f32, @floatFromInt(others));
        };
        break :seeds ms;
    },
    /// Running time of a draft with so many sets of eight rows (ms).
    draft_ms: [max_requests + 1]f32 = .{ 0, 0.75, 0.95, 1.2, 1.45, 1.7, 1.95, 2.2, 2.45 },

    /// Who gets proposals, and how many.
    pub const Block = struct {
        requests: u32,
        /// Rows of a request in the draft: 8, 4 or 2, one more than its proposals.
        rows: u32,
    };

    /// The draft for a pass with room for `free` proposals, of which `requests`
    /// requests want some. Eight rows cost 0.3 ms, so where few of them get into
    /// the pass, several requests share them, and not all have their turn. Two in
    /// a pass of eight rows gain from seven proposals each: the six that fit are
    /// then the likeliest of both.
    pub fn block(requests: u32, free: u32) Block {
        if (free >= 4 * requests or (requests == 2 and free >= 5)) return .{ .requests = requests, .rows = 8 };
        if (2 * free >= requests) return .{ .requests = @min(requests, free + 1), .rows = 4 };
        return .{ .requests = @min(requests, 4), .rows = 2 };
    }

    /// `chances[i]` are those of request i's proposals; `counts[i]` receives how
    /// many of them a pass of up to `most_rows` rows verifies. The draft had
    /// `sets` sets of eight rows.
    pub fn choose(self: *const PassCount, chances: []const []const f32, most_rows: u32, sets: u32, counts: []u32) void {
        const n = chances.len;
        var taken: [max_requests]u32 = @splat(0);
        var reach: [max_requests]f32 = @splat(1);
        var expected: f32 = @floatFromInt(n);
        var top_rate: f32 = 0;
        var pass_ms: f32 = 0;
        for (n..@min(most_rows, max_rows) + 1) |rows| {
            // One more row never makes a pass shorter, whatever was timed.
            pass_ms = @max(pass_ms, self.pass_ms[n - 1][rows - 1]);
            if (rows > n) {
                var best: ?usize = null;
                var best_reach: f32 = 0;
                for (chances, taken[0..n], reach[0..n], 0..) |c, k, r, i| if (k < c.len and r * likely(c[k]) > best_reach) {
                    best = i;
                    best_reach = r * likely(c[k]);
                };
                const i = best orelse return;
                taken[i] += 1;
                reach[i] = best_reach;
                expected += best_reach;
            }
            const rate = expected / (pass_ms + self.draft_ms[sets]);
            if (rate <= top_rate) continue;
            top_rate = rate;
            @memcpy(counts, taken[0..n]);
        }
    }

    /// Fold in a cycle: a draft of `sets` sets of eight rows, then a pass of
    /// `rows` rows for `requests` requests.
    pub fn observe(self: *PassCount, requests: u32, rows: u32, pass_ms: f32, sets: u32, draft_ms: f32) void {
        timed(self.pass_ms[requests - 1][requests - 1 ..], rows - requests, pass_ms);
        if (sets > 0) timed(self.draft_ms[1..], sets - 1, draft_ms);
    }
};

/// The chance that a proposal holds where the drafter says `p`. It is a little
/// too sure of itself: a power of 1.5 predicts the accepted tokens best.
fn likely(p: f32) f32 {
    return p * @sqrt(p);
}

/// Entry `i` of the running times `estimates` took `ms`. The others move by an
/// eighth as much: what slows one count, a longer context, slows them all.
fn timed(estimates: []f32, i: usize, ms: f32) void {
    const ratio = std.math.clamp(ms / estimates[i], 0.5, 2);
    for (estimates, 0..) |*e, k| e.* *= 1 + (ratio - 1) * @as(f32, if (k == i) alpha else alpha / 8);
}

test "the seeds pick three drafts, and probes alternate one more and one fewer" {
    var d: DraftCount = .{};
    for (0..31) |_| try std.testing.expectEqual(@as(u32, 3), d.choose(max_draft));
    try std.testing.expectEqual(@as(u32, 4), d.choose(max_draft));
    for (0..31) |_| try std.testing.expectEqual(@as(u32, 3), d.choose(max_draft));
    try std.testing.expectEqual(@as(u32, 2), d.choose(max_draft));
    for (0..31) |_| _ = d.choose(max_draft);
    try std.testing.expectEqual(@as(u32, 4), d.choose(max_draft));
}

test "a probe at the limit goes down, and one at a single draft goes up" {
    var d: DraftCount = .{};
    // A limit of one draft leaves nothing to probe.
    for (0..64) |_| try std.testing.expectEqual(@as(u32, 1), d.choose(1));
    // The seeds' best (3) is the limit: both probes go down.
    d = .{};
    d.cycles_since_probe = 31;
    try std.testing.expectEqual(@as(u32, 2), d.choose(3));
    d.cycles_since_probe = 31;
    try std.testing.expectEqual(@as(u32, 2), d.choose(3));
    // Then the next probe below the limit goes up.
    d.cycles_since_probe = 31;
    try std.testing.expectEqual(@as(u32, 4), d.choose(max_draft));
    // A best of one draft probes up even when down is due.
    var e: DraftCount = .{};
    for (0..40) |_| e.observe(3, 0, 13.0);
    e.cycles_since_probe = 31;
    e.probe_down = true;
    try std.testing.expectEqual(@as(u32, 2), e.choose(max_draft));
}

test "the first timed count moves every untimed seed with it" {
    var d: DraftCount = .{};
    d.observe(3, 3, 12.7);
    // A mean with the seed (17.9): 15.3, and every untimed seed 2.6 lower.
    try std.testing.expectApproxEqAbs(@as(f32, 15.3), d.cycle_ms[3], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 13.1 - 2.6), d.cycle_ms[1], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 28.9 - 2.6), d.cycle_ms[7], 1e-4);
    // The next cycle weighs a third: 15.3 - 2.6 / 3 * 2.
    d.observe(3, 3, 12.7);
    const third = (12.7 - 15.3) / 3.0;
    try std.testing.expectApproxEqAbs(@as(f32, 15.3 + third), d.cycle_ms[3], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 13.1 - 2.6 + third), d.cycle_ms[1], 1e-4);
    // A timed count keeps its own estimate when another count is timed.
    const four = d.cycle_ms[4];
    d.observe(4, 4, 14.0);
    const three = d.cycle_ms[3];
    try std.testing.expect(d.cycle_ms[4] < four);
    d.observe(2, 1, 9.0);
    try std.testing.expectEqual(three, d.cycle_ms[3]);
    // Weights never drop below 0.1.
    for (0..200) |_| d.observe(3, 3, 12.7);
    try std.testing.expectApproxEqAbs(@as(f32, 12.7), d.cycle_ms[3], 1e-3);
}

test "acceptance is judged up to the first rejected draft" {
    var d: DraftCount = .{};
    d.observe(3, 1, 12.0);
    // Draft 0 accepted, draft 1 rejected, draft 2 never judged.
    try std.testing.expectEqual(@as(u32, 1), d.accept_seen[0]);
    try std.testing.expectEqual(@as(u32, 1), d.accept_seen[1]);
    try std.testing.expectEqual(@as(u32, 0), d.accept_seen[2]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8 + 0.1 * 0.2), d.accept[0], 1e-6);
    // Depth 1 first starts from depth 0's estimate (0.82), then falls.
    try std.testing.expectApproxEqAbs(@as(f32, 0.82 - 0.1 * 0.82), d.accept[1], 1e-6);
}

test "limits outside 1..max_draft are clamped, and draftless cycles ignored" {
    var d: DraftCount = .{};
    try std.testing.expectEqual(@as(u32, 1), d.choose(0));
    try std.testing.expectEqual(@as(u32, 3), d.choose(100));
    d.observe(0, 0, 5.0);
    d.observe(max_draft + 1, 0, 5.0);
    try std.testing.expectEqual(@as(u32, 0), d.cycles);
    try std.testing.expectEqual(@as(f32, 17.9), d.cycle_ms[3]);
}

test "cheap cycles and high acceptance favor more drafts" {
    var d: DraftCount = .{};
    for (0..8) |_| d.observe(5, 5, 14.0);
    for (0..8) |_| d.observe(3, 3, 13.0);
    for (0..8) |_| d.observe(4, 4, 13.5);
    try std.testing.expect(d.best(max_draft) >= 5);
    var e: DraftCount = .{};
    for (0..40) |_| e.observe(3, 0, 13.0);
    try std.testing.expectEqual(@as(u32, 1), e.best(max_draft));
}

test "a block draft's count follows its chances" {
    var b: BlockCount = .{};
    try std.testing.expectEqual(@as(u32, 7), b.choose(&@as([7]f32, @splat(1)), 7));
    try std.testing.expectEqual(@as(u32, 3), b.choose(&@as([7]f32, @splat(1)), 3));
    try std.testing.expectEqual(@as(u32, 1), b.choose(&@as([7]f32, @splat(0.05)), 7));
    // Three sure tokens, then a guess: the step to a fifth row costs more than it brings.
    try std.testing.expectEqual(@as(u32, 3), b.choose(&.{ 1, 1, 1, 0.3, 0.3, 0.3, 0.3 }, 7));
    // Where every further row is dear, fewer.
    for (0..200) |_| b.observe(3, 24, 1);
    try std.testing.expect(b.verify_ms[3] > 23 and b.verify_ms[7] > 10.2);
    for (0..200) |_| for (4..max_draft + 1) |k| b.observe(@intCast(k), 24, 1);
    try std.testing.expect(b.choose(&.{ 0.9, 0.8, 0.8, 0.3, 0.3, 0.3, 0.3 }, 7) < 3);
}

test "a pass takes the likeliest proposals of all its requests" {
    const p: PassCount = .{};
    var counts: [4]u32 = undefined;
    // Two requests share eight rows: the sure one gets more of them.
    p.choose(&.{ &@as([7]f32, @splat(1)), &.{ 0.6, 0.6, 0.6, 0.6 } }, 8, 2, counts[0..2]);
    try std.testing.expectEqualSlices(u32, &.{ 6, 0 }, counts[0..2]);
    p.choose(&.{ &@as([7]f32, @splat(0.95)), &@as([7]f32, @splat(0.95)) }, 8, 2, counts[0..2]);
    try std.testing.expectEqualSlices(u32, &.{ 3, 3 }, counts[0..2]);
    // One that does not draft has its own row only.
    p.choose(&.{ &.{}, &.{ 0.9, 0.9 }, &.{0.9} }, 8, 2, counts[0..3]);
    try std.testing.expectEqualSlices(u32, &.{ 0, 2, 1 }, counts[0..3]);
    // Never more rows than there are, and none for hopeless drafts.
    p.choose(&@as([4][]const f32, @splat(&@as([7]f32, @splat(1)))), 8, 4, &counts);
    try std.testing.expectEqual(@as(u32, 4), counts[0] + counts[1] + counts[2] + counts[3]);
    p.choose(&@as([4][]const f32, @splat(&@as([7]f32, @splat(0.05)))), 8, 4, &counts);
    try std.testing.expectEqualSlices(u32, &.{ 0, 0, 0, 0 }, &counts);
}

test "passes of up to sixteen rows have drafts for eight requests" {
    const p: PassCount = .{};
    var counts: [8]u32 = undefined;
    const sure: [7]f32 = @splat(0.97);
    p.choose(&@as([8][]const f32, @splat(sure[0..3])), 16, 4, &counts);
    try std.testing.expectEqualSlices(u32, &@as([8]u32, @splat(1)), &counts);
    // Few requests get more rows each, and only as many as pay.
    p.choose(&@as([4][]const f32, @splat(&sure)), 16, 4, counts[0..4]);
    try std.testing.expectEqual(@as(u32, 12), counts[0] + counts[1] + counts[2] + counts[3]);
    p.choose(&@as([8][]const f32, @splat(&.{0.1})), 16, 4, &counts);
    try std.testing.expectEqualSlices(u32, &@as([8]u32, @splat(0)), &counts);
}

test "requests share a draft's rows where the pass has few to spare" {
    // With passes of eight rows, by the number of requests, and of 16.
    for ([_][2]u32{ .{ 1, 8 }, .{ 2, 8 }, .{ 3, 4 }, .{ 4, 4 }, .{ 4, 4 }, .{ 4, 2 }, .{ 4, 2 } }, 1..) |wanted, n| {
        const b = PassCount.block(@intCast(n), @intCast(8 - n));
        try std.testing.expectEqual(wanted, [2]u32{ b.requests, b.rows });
    }
    for ([_][2]u32{ .{ 1, 8 }, .{ 2, 8 }, .{ 3, 8 }, .{ 4, 4 }, .{ 5, 4 }, .{ 6, 4 }, .{ 7, 4 }, .{ 8, 4 } }, 1..) |wanted, n| {
        const b = PassCount.block(@intCast(n), @intCast(16 - n));
        try std.testing.expectEqual(wanted, [2]u32{ b.requests, b.rows });
    }
    // Two of three that run, and of four.
    try std.testing.expectEqual(PassCount.Block{ .requests = 2, .rows = 8 }, PassCount.block(2, 5));
    try std.testing.expectEqual(PassCount.Block{ .requests = 2, .rows = 4 }, PassCount.block(2, 4));
}

test "a pass's times move with what it took, and stay apart by its requests" {
    var p: PassCount = .{};
    const before = p;
    for (0..200) |_| p.observe(2, 6, 20, 2, 3);
    try std.testing.expectApproxEqAbs(@as(f32, 20), p.pass_ms[1][5], 0.1);
    try std.testing.expectApproxEqAbs(@as(f32, 3), p.draft_ms[2], 0.1);
    try std.testing.expect(p.pass_ms[1][1] > before.pass_ms[1][1] and p.draft_ms[1] > before.draft_ms[1]);
    try std.testing.expectEqual(before.pass_ms[2], p.pass_ms[2]);
    // Where six rows have become dear, fewer.
    var counts: [2]u32 = undefined;
    p.choose(&.{ &.{ 0.9, 0.8, 0.8 }, &.{ 0.9, 0.8, 0.8 } }, 8, 2, &counts);
    try std.testing.expect(counts[0] + counts[1] < 4);
}
