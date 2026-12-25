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
    verify_ms: [max_draft + 1]f32 = .{ 0, 7.1, 7.5, 8.3, 10.0, 10.6, 11.2, 11.8 },
    /// Running time of a draft (ms).
    draft_ms: f32 = 1.0,

    /// The count for proposals with these chances; `limit` is 1 or more.
    pub fn choose(self: *const BlockCount, chance: []const f32, limit: u32) u32 {
        var top: u32 = 1;
        var top_rate: f32 = 0;
        var expected: f32 = 1;
        var reach: f32 = 1;
        for (chance[0..@min(limit, chance.len)], 1..) |p, k| {
            // The drafter is a little too sure of itself: a power of 1.5 of
            // its chances predicts the accepted tokens best.
            reach *= p * @sqrt(p);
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
        const ratio = std.math.clamp(verify_ms / self.verify_ms[k], 0.5, 2);
        for (self.verify_ms[1..], 1..) |*ms, i| ms.* *= 1 + (ratio - 1) * @as(f32, if (i == k) alpha else alpha / 8);
        self.draft_ms += (std.math.clamp(draft_ms, self.draft_ms / 2, self.draft_ms * 2) - self.draft_ms) * alpha;
    }
};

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
    try std.testing.expect(b.verify_ms[3] > 23 and b.verify_ms[7] > 11.8);
    try std.testing.expect(b.choose(&.{ 0.9, 0.8, 0.8, 0.3, 0.3, 0.3, 0.3 }, 7) < 3);
}
