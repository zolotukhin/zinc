//! Temperature, top-k and top-p sampling from a list of exact candidate
//! logits.
//!
//! The ROCm Qwen4 head does not read back the whole vocabulary to sample. Its
//! pre-pass bounds every row's logit, the GPU rescores exactly the rows that
//! can matter, and then lists the rows `listRanks` describes (see
//! `lmq4_sample_*` in kernels.cu): the exact top `top_k` within
//! `margin(temperature)` of the best. A row left out is either outside the
//! top `top_k`, which the sampler drops anyway, or less likely than the best
//! row by a factor above e^`margin_units`. `sample` picks from that list.
//!
//! The order follows the other backends: repetition penalty, top-k,
//! temperature softmax, then top-p over the top-k weights. Top-p keeps the
//! smallest prefix whose mass reaches it, and always at least one row.
//!
//! Speculative decoding samples with the same rule. Drafts are deterministic,
//! so accepting a draft exactly when the target's sample equals it gives each
//! emitted token the target distribution; a rejected row's sample is then
//! distributed as the target without the draft, which is the residual
//! speculative sampling prescribes. One draw per emitted token also keeps a
//! seeded request's text independent of drafting.

const std = @import("std");

/// The largest `top_k` honored; a larger or disabled (0) top-k uses this.
pub const max_top_k: u32 = 128;

/// Rows at least this many temperature-scaled logit units below the best are
/// left out: each is less than e^-30 (about 1e-13) as likely as the best, so
/// all 248K rows of the Qwen4 vocabulary together hold less than 3e-8 of the
/// probability.
pub const margin_units: f32 = 30.0;

/// The raw-logit distance below the best row from which rows are left out.
pub fn margin(temperature: f32) f32 {
    return @max(temperature, min_temperature) * margin_units;
}

/// Temperatures at or below this decode greedily.
pub const min_temperature: f32 = 1e-4;

/// The layout the GPU writes: an exact logit and its vocabulary row.
pub const Candidate = extern struct {
    value: f32,
    row: u32,
};

pub const Params = struct {
    temperature: f32,
    top_p: f32 = 1.0,
    top_k: u32 = 64,
    repetition_penalty: f32 = 1.0,

    /// The top-k the GPU must rescore exactly.
    pub fn effectiveTopK(self: Params) u32 {
        return if (self.top_k == 0) max_top_k else @min(self.top_k, max_top_k);
    }

    pub fn usesPenalty(self: Params) bool {
        return self.repetition_penalty > 1.0001;
    }
};

/// The GPU lists every row at or above max(v_k, v_anchor - margin), with v_j
/// the j-th largest exact logit. A penalty lowers only seen rows, so with at
/// most `seen` of them the penalized top k lies within the top k + seen, and
/// the penalized best is at least the (seen + 1)-th logit.
pub const ListRanks = struct { k: u32, anchor: u32 };

pub fn listRanks(params: Params, seen: u32) ListRanks {
    const n: u32 = if (params.usesPenalty()) seen else 0;
    return .{ .k = params.effectiveTopK() +| n, .anchor = 1 +| n };
}

/// What the GPU listed for a request's sampled tokens, logged when it ends.
pub const Stats = struct {
    rows: u64 = 0,
    rescored: u64 = 0,
    total_listed: u64 = 0,
    longest: u32 = 0,
    /// Lists past their capacity, which the full head then scored.
    overflows: u32 = 0,
    /// ZINC_SAMPLE_CHECK: lists that differed from the full head.
    check_failures: u32 = 0,

    /// Count one token's list: `rescored` rows scored exactly, `listed` kept.
    pub fn add(self: *Stats, rescored: u32, listed: u32) void {
        self.rows += 1;
        self.rescored += rescored;
        self.total_listed += listed;
        self.longest = @max(self.longest, listed);
    }
};

/// Per-request sampling state: the parameters, a seeded generator, and the
/// tokens generated so far when a repetition penalty needs them.
pub const Sampler = struct {
    params: Params,
    prng: std.Random.DefaultPrng,
    seen: std.DynamicBitSetUnmanaged = .{},
    /// Rows set in `seen`.
    seen_count: u32 = 0,
    stats: Stats = .{},

    /// Whether this sampler draws; at or below the greedy floor its request
    /// decodes greedily (and takes no repetition penalty).
    pub fn samples(self: *const Sampler) bool {
        return self.params.temperature > min_temperature;
    }

    /// The ranks the GPU lists (listRanks) for the token drawn after `ahead`
    /// others whose lists are already recorded. One more token may be seen
    /// before those are drawn.
    pub fn listRanksAfter(self: *const Sampler, ahead: u32) ListRanks {
        return listRanks(self.params, self.seen_count +| 1 +| ahead);
    }

    pub fn init(allocator: std.mem.Allocator, vocab: u32, params: Params, seed: u64) !Sampler {
        var self = Sampler{ .params = params, .prng = std.Random.DefaultPrng.init(seed) };
        if (params.usesPenalty()) self.seen = try std.DynamicBitSetUnmanaged.initEmpty(allocator, vocab);
        return self;
    }

    pub fn deinit(self: *Sampler, allocator: std.mem.Allocator) void {
        self.seen.deinit(allocator);
    }

    /// The raw-logit distance below the best row from which rows are left out.
    pub fn logitMargin(self: *const Sampler) f32 {
        return margin(self.params.temperature);
    }

    /// The rows of a whole vocabulary's `logits` that this sampler can draw:
    /// the best ones it has not seen, as many as its top-k, and all it has.
    /// @param out Room for `max_top_k` rows and those seen.
    pub fn listRow(self: *const Sampler, logits: []const f32, out: []Candidate) []Candidate {
        const k = self.params.effectiveTopK();
        const seen: ?*const std.DynamicBitSetUnmanaged = if (self.params.usesPenalty()) &self.seen else null;
        var n: usize = 0;
        for (logits, 0..) |value, i| {
            // Most rows are below all that are listed.
            if (n == k and !(value > out[n - 1].value)) continue;
            const row: u32 = @intCast(i);
            if (!std.math.isFinite(value) or (seen != null and row < seen.?.bit_length and seen.?.isSet(row))) continue;
            var at = n;
            while (at > 0 and before(value, row, out[at - 1])) : (at -= 1) {}
            if (at >= k) continue;
            if (n < k) n += 1;
            var j = n - 1;
            while (j > at) : (j -= 1) out[j] = out[j - 1];
            out[at] = .{ .value = value, .row = row };
        }
        if (seen) |set| {
            var it = set.iterator(.{});
            while (it.next()) |i| if (i < logits.len and std.math.isFinite(logits[i])) {
                out[n] = .{ .value = logits[i], .row = @intCast(i) };
                n += 1;
            };
        }
        return out[0..n];
    }

    /// Sample the next token from `candidates` and record it as generated.
    pub fn draw(self: *Sampler, candidates: []const Candidate) u32 {
        const seen: ?*const std.DynamicBitSetUnmanaged = if (self.params.usesPenalty()) &self.seen else null;
        const token = sample(candidates, seen, self.params, self.prng.random());
        if (self.params.usesPenalty() and token < self.seen.bit_length and !self.seen.isSet(token)) {
            self.seen.set(token);
            self.seen_count += 1;
        }
        return token;
    }
};

fn penalized(value: f32, row: u32, seen: ?*const std.DynamicBitSetUnmanaged, penalty: f32) f32 {
    const s = seen orelse return value;
    if (row >= s.bit_length or !s.isSet(row)) return value;
    return if (value >= 0) value / penalty else value * penalty;
}

/// Higher logit first; equal logits by lower row, as argmax breaks ties.
fn before(value: f32, row: u32, other: Candidate) bool {
    return value > other.value or (value == other.value and row < other.row);
}

/// Sample a row from `candidates`, which need not be ordered. Non-finite
/// logits are skipped; with none left, the first candidate's row is returned.
pub fn sample(candidates: []const Candidate, seen: ?*const std.DynamicBitSetUnmanaged, params: Params, random: std.Random) u32 {
    std.debug.assert(candidates.len > 0);
    const k: usize = params.effectiveTopK();
    var top: [max_top_k]Candidate = undefined;
    var n: usize = 0;
    for (candidates) |c| {
        if (!std.math.isFinite(c.value)) continue;
        const v = penalized(c.value, c.row, seen, params.repetition_penalty);
        var at = n;
        while (at > 0 and before(v, c.row, top[at - 1])) : (at -= 1) {}
        if (at >= k) continue;
        if (n < k) n += 1;
        var j = n - 1;
        while (j > at) : (j -= 1) top[j] = top[j - 1];
        top[at] = .{ .value = v, .row = c.row };
    }
    if (n == 0) return candidates[0].row;
    if (params.temperature <= min_temperature or n == 1) return top[0].row;

    const t: f64 = params.temperature;
    var weights: [max_top_k]f64 = undefined;
    var total: f64 = 0;
    for (top[0..n], 0..) |c, i| {
        weights[i] = @exp((@as(f64, c.value) - @as(f64, top[0].value)) / t);
        total += weights[i];
    }
    var keep = n;
    const top_p: f64 = std.math.clamp(params.top_p, 0.0, 1.0);
    if (top_p < 1.0) {
        var cumulative: f64 = 0;
        for (weights[0..n], 0..) |w, i| {
            cumulative += w;
            if (cumulative >= top_p * total) {
                keep = i + 1;
                break;
            }
        }
    }
    var kept: f64 = 0;
    for (weights[0..keep]) |w| kept += w;
    const target = random.float(f64) * kept;
    var cumulative: f64 = 0;
    for (weights[0..keep], 0..) |w, i| {
        cumulative += w;
        if (target < cumulative) return top[i].row;
    }
    return top[keep - 1].row;
}

fn testCandidates(values: []const f32, buf: []Candidate) []Candidate {
    for (values, 0..) |v, i| buf[i] = .{ .value = v, .row = @intCast(i) };
    return buf[0..values.len];
}

test "a temperature at the greedy floor returns the argmax, ties to the lower row" {
    var buf: [4]Candidate = undefined;
    var prng = std.Random.DefaultPrng.init(1);
    const c = testCandidates(&.{ 1.0, 3.0, 3.0, 2.0 }, &buf);
    try std.testing.expectEqual(@as(u32, 1), sample(c, null, .{ .temperature = 0 }, prng.random()));
    // Unordered input: the GPU appends candidates in no particular order.
    const shuffled = [_]Candidate{ .{ .value = 3.0, .row = 9 }, .{ .value = 3.0, .row = 4 }, .{ .value = -1.0, .row = 0 } };
    try std.testing.expectEqual(@as(u32, 4), sample(&shuffled, null, .{ .temperature = 0 }, prng.random()));
}

test "top-k one and a tiny top-p keep only the best row" {
    var buf: [3]Candidate = undefined;
    var prng = std.Random.DefaultPrng.init(7);
    const c = testCandidates(&.{ 0.0, 0.5, 0.25 }, &buf);
    for (0..200) |_| {
        try std.testing.expectEqual(@as(u32, 1), sample(c, null, .{ .temperature = 1.0, .top_k = 1 }, prng.random()));
        try std.testing.expectEqual(@as(u32, 1), sample(c, null, .{ .temperature = 1.0, .top_p = 0.01 }, prng.random()));
    }
}

test "sampled frequencies follow the tempered softmax over the top k" {
    // Logits ln 4, ln 2, ln 1 and one row below the top 3: at temperature 1 the
    // top-3 probabilities are 4/7, 2/7, 1/7 and the fourth row never appears.
    var buf: [4]Candidate = undefined;
    const c = testCandidates(&.{ @log(4.0), @log(2.0), 0.0, -0.5 }, &buf);
    var prng = std.Random.DefaultPrng.init(42);
    var counts: [4]u32 = @splat(0);
    const n = 70_000;
    for (0..n) |_| counts[sample(c, null, .{ .temperature = 1.0, .top_k = 3 }, prng.random())] += 1;
    try std.testing.expectEqual(@as(u32, 0), counts[3]);
    for ([_]f64{ 4.0 / 7.0, 2.0 / 7.0, 1.0 / 7.0 }, 0..) |p, i| {
        const got = @as(f64, @floatFromInt(counts[i])) / n;
        try std.testing.expect(@abs(got - p) < 0.01);
    }
    // Temperature 2 flattens them to 2:sqrt(2):1.
    @memset(&counts, 0);
    for (0..n) |_| counts[sample(c, null, .{ .temperature = 2.0, .top_k = 3 }, prng.random())] += 1;
    const z = 2.0 + @sqrt(2.0) + 1.0;
    for ([_]f64{ 2.0 / z, @sqrt(2.0) / z, 1.0 / z }, 0..) |p, i| {
        const got = @as(f64, @floatFromInt(counts[i])) / n;
        try std.testing.expect(@abs(got - p) < 0.01);
    }
}

test "top-p keeps the smallest prefix that reaches it" {
    // Probabilities 0.5, 0.3, 0.2: top_p 0.7 keeps the first two (0.8).
    var buf: [3]Candidate = undefined;
    const c = testCandidates(&.{ @log(0.5), @log(0.3), @log(0.2) }, &buf);
    var prng = std.Random.DefaultPrng.init(3);
    var counts: [3]u32 = @splat(0);
    const n = 50_000;
    for (0..n) |_| counts[sample(c, null, .{ .temperature = 1.0, .top_p = 0.7 }, prng.random())] += 1;
    try std.testing.expectEqual(@as(u32, 0), counts[2]);
    try std.testing.expect(@abs(@as(f64, @floatFromInt(counts[0])) / n - 0.625) < 0.01);
}

test "the repetition penalty lowers generated rows only" {
    var buf: [2]Candidate = undefined;
    const c = testCandidates(&.{ 2.0, 1.9 }, &buf);
    var sampler = try Sampler.init(std.testing.allocator, 4, .{ .temperature = 0, .repetition_penalty = 1.5 }, 0);
    defer sampler.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(u32, 0), sampler.draw(c));
    // Row 0 is now penalized to 2.0 / 1.5 and row 1 wins.
    try std.testing.expectEqual(@as(u32, 1), sampler.draw(c));
}

test "a seeded sampler repeats its draws" {
    var buf: [5]Candidate = undefined;
    const c = testCandidates(&.{ 1.0, 1.1, 0.9, 1.05, 0.2 }, &buf);
    var a = try Sampler.init(std.testing.allocator, 5, .{ .temperature = 0.8, .top_p = 0.95, .top_k = 20 }, 1234);
    defer a.deinit(std.testing.allocator);
    var b = try Sampler.init(std.testing.allocator, 5, .{ .temperature = 0.8, .top_p = 0.95, .top_k = 20 }, 1234);
    defer b.deinit(std.testing.allocator);
    for (0..64) |_| try std.testing.expectEqual(a.draw(c), b.draw(c));
}

test "accepting a deterministic draft when the target sample equals it emits the target distribution" {
    // Two positions; the second depends on the first token. The draft always
    // proposes row 0. Verifying by sampling each row and stopping at the first
    // mismatch must emit, with the same seed, the sequence plain sampling does.
    var b0: [3]Candidate = undefined;
    const first = testCandidates(&.{ @log(0.6), @log(0.3), @log(0.1) }, &b0);
    var after: [3][3]Candidate = undefined;
    const second = [3][]Candidate{
        testCandidates(&.{ @log(0.2), @log(0.3), @log(0.5) }, &after[0]),
        testCandidates(&.{ @log(0.7), @log(0.2), @log(0.1) }, &after[1]),
        testCandidates(&.{ @log(0.1), @log(0.1), @log(0.8) }, &after[2]),
    };
    const params = Params{ .temperature = 1.0 };
    var accepted: u32 = 0;
    for (0..2000) |seed| {
        var plain = try Sampler.init(std.testing.allocator, 3, params, seed);
        defer plain.deinit(std.testing.allocator);
        const p0 = plain.draw(first);
        const p1 = plain.draw(second[p0]);

        var spec = try Sampler.init(std.testing.allocator, 3, params, seed);
        defer spec.deinit(std.testing.allocator);
        const draft: u32 = 0;
        // Verify rows: row 0 predicts after the seed, row 1 after the draft.
        const s0 = spec.draw(first);
        const s1 = if (s0 == draft) blk: {
            accepted += 1;
            break :blk spec.draw(second[draft]);
        } else spec.draw(second[s0]); // the next cycle, after the correction
        try std.testing.expectEqual(p0, s0);
        try std.testing.expectEqual(p1, s1);
    }
    // About 60% of first drafts are accepted.
    try std.testing.expect(accepted > 1100 and accepted < 1300);
}

test "the listed rows sample exactly as the whole vocabulary, with or without a penalty" {
    const V = 300;
    var prng = std.Random.DefaultPrng.init(99);
    const r = prng.random();
    var full: [V]Candidate = undefined;
    var sorted: [V]f32 = undefined;
    var listed: [V]Candidate = undefined;
    const temps = [_]f32{ 0.3, 0.7, 1.5 };
    const ks = [_]u32{ 1, 8, 20, 0 };
    const penalties = [_]f32{ 1.0, 1.3, 2.0 };
    for (0..600) |trial| {
        // Spread 3 keeps most rows within the margin; spread 20 cuts by it.
        const spread: f32 = if (trial % 2 == 0) 3.0 else 20.0;
        for (&full, 0..) |*c, i| c.* = .{ .value = @floatCast(r.floatNorm(f64) * spread), .row = @intCast(i) };
        const params = Params{
            .temperature = temps[trial % 3],
            .top_k = ks[(trial / 3) % 4],
            .top_p = if (trial % 5 == 0) 0.9 else 1.0,
            .repetition_penalty = penalties[(trial / 12) % 3],
        };
        var a = try Sampler.init(std.testing.allocator, V, params, trial);
        defer a.deinit(std.testing.allocator);
        var b = try Sampler.init(std.testing.allocator, V, params, trial);
        defer b.deinit(std.testing.allocator);
        // Seen rows: on odd trials the best ones, so the penalty reorders the top.
        for (full) |c| sorted[c.row] = c.value;
        std.mem.sort(f32, &sorted, {}, std.sort.desc(f32));
        var seen: u32 = 0;
        if (params.usesPenalty()) for (full) |c| {
            const pick = if (trial % 2 == 1) c.value >= sorted[25] else r.uintLessThan(u32, 8) == 0;
            if (!pick) continue;
            for ([_]*Sampler{ &a, &b }) |sm| {
                sm.seen.set(c.row);
                sm.seen_count += 1;
            }
            seen += 1;
        };
        const ranks = listRanks(params, seen);
        const vk = sorted[@min(ranks.k, V) - 1];
        const va = sorted[@min(ranks.anchor, V) - 1];
        const floor = @max(vk, va - margin(params.temperature));
        var n: usize = 0;
        for (full) |c| if (c.value >= floor) {
            listed[n] = c;
            n += 1;
        };
        if (!params.usesPenalty() and params.top_k != 0) try std.testing.expect(n <= params.top_k);
        try std.testing.expectEqual(a.draw(&full), b.draw(listed[0..n]));
    }
}

/// The threshold lmq4_sample_tau_top (kernels.cu) takes from the exact
/// logits of distinct rows, mirrored for the tests below:
/// max(e_k, e_anchor - margin), e_j the j-th largest of `exact` (no bound
/// when there are fewer than j), and e_1 at least `best`, the exact logit of
/// a row, when anchor is 1.
fn testThreshold(exact: []f32, k: u32, anchor: u32, margin_: f32, best: f32) f32 {
    std.mem.sort(f32, exact, {}, std.sort.desc(f32));
    const none = -std.math.floatMax(f32);
    const ek = if (k >= 1 and k <= exact.len) exact[k - 1] else none;
    var ea = if (anchor >= 1 and anchor <= exact.len) exact[anchor - 1] else none;
    if (anchor <= 1) ea = @max(ea, best);
    return @max(ek, ea - margin_);
}

/// select's list (kernels.cu, lmq4_sample_select_token) from the rescored
/// rows `rows` of `logits`: every one at or above max(v_k, v_anchor -
/// margin), the ranks taken among those rows and clamped to their count.
fn testSelect(logits: []const f32, rows: []const u32, k: u32, anchor: u32, margin_: f32, out: *std.ArrayList(u32), scratch: []f32) !void {
    out.clearRetainingCapacity();
    if (rows.len == 0) return;
    for (rows, 0..) |r, i| scratch[i] = logits[r];
    const v = scratch[0..rows.len];
    std.mem.sort(f32, v, {}, std.sort.desc(f32));
    const vk = v[@min(@max(k, 1), rows.len) - 1];
    const va = v[@min(@max(anchor, 1), rows.len) - 1];
    const floor = @max(vk, va - margin_);
    for (rows) |r| if (logits[r] >= floor) try out.append(std.testing.allocator, r);
    std.mem.sort(u32, out.items, {}, std.sort.asc(u32));
}

/// Higher score first; equal scores by lower row.
fn byScore(comptime V: usize) type {
    return struct {
        fn f(sc: *const [V]f32, a: u32, b: u32) bool {
            return sc[a] > sc[b] or (sc[a] == sc[b] and a < b);
        }
    };
}

/// lmq4_sample_select_tau's list (kernels.cu): the rescored rows at or
/// above `tau` only, ranked among themselves, with no k term when fewer
/// than k reach it.
fn testSelectTau(logits: []const f32, rows: []const u32, tau: f32, k: u32, anchor: u32, margin_: f32, out: *std.ArrayList(u32), scratch: []f32) !void {
    out.clearRetainingCapacity();
    var n: usize = 0;
    for (rows) |r| if (logits[r] >= tau) {
        scratch[n] = logits[r];
        n += 1;
    };
    const v = scratch[0..n];
    std.mem.sort(f32, v, {}, std.sort.desc(f32));
    const none = -std.math.floatMax(f32);
    const vk = if (k >= 1 and k <= n) v[k - 1] else none;
    const va = if (anchor >= 1 and anchor <= n) v[anchor - 1] else none;
    const floor = @max(vk, va - margin_);
    for (rows) |r| if (logits[r] >= tau and logits[r] >= floor) try out.append(std.testing.allocator, r);
    std.mem.sort(u32, out.items, {}, std.sort.asc(u32));
}

test "a threshold from the exact logits of the best rows by score lists what the whole head lists" {
    // Scores err from the logits by at most `bound`; rows are rescored when
    // score + bound reaches the threshold. The threshold must stay at or
    // below max(v_k, v_anchor - margin), and select's list from the rescored
    // rows must equal the whole head's, with or without penalty ranks.
    const V = 4096;
    const group = 256;
    const J = 4;
    const extra = 64; // ZINC_LMQ4_TOP_EXTRA
    var prng = std.Random.DefaultPrng.init(2026);
    const r = prng.random();
    var logits: [V]f32 = undefined;
    var score: [V]f32 = undefined;
    var all_rows: [V]u32 = undefined;
    var scratch: [V]f32 = undefined;
    var rescored: std.ArrayList(u32) = .empty;
    defer rescored.deinit(std.testing.allocator);
    var got: std.ArrayList(u32) = .empty;
    defer got.deinit(std.testing.allocator);
    var want: std.ArrayList(u32) = .empty;
    defer want.deinit(std.testing.allocator);
    for (&all_rows, 0..) |*x, i| x.* = @intCast(i);
    for (0..400) |trial| {
        const bound: f32 = if (trial % 3 == 0) 0.5 else 4.0;
        // Common rows cluster at the front, as in a BPE vocabulary.
        for (&logits, &score, 0..) |*l, *s, i| {
            const front: f64 = if (i < 300) 6.0 else 0.0;
            const spike: f64 = if (i % 97 == 0) 8.0 else 0.0;
            l.* = @floatCast(r.floatNorm(f64) * 3.0 + front + spike);
            s.* = l.* + (r.float(f32) * 2.0 - 1.0) * bound;
        }
        const k: u32 = ([_]u32{ 1, 20, 64, 128, 200 })[trial % 5];
        const anchor: u32 = if (trial % 4 == 0) 1 + @as(u32, @intCast(trial % 37)) else 1;
        const kk = @max(k, anchor);
        const m: f32 = ([_]f32{ 3.0, 21.0, 30.0 })[trial % 3];
        // Each group's J best rows by score, then the first kk + extra by score.
        var picked: [V / group * J]u32 = undefined;
        var n: usize = 0;
        var g: usize = 0;
        while (g < V) : (g += group) {
            var idx: [group]u32 = undefined;
            for (&idx, 0..) |*x, i| x.* = @intCast(g + i);
            std.mem.sort(u32, &idx, @as(*const [V]f32, &score), byScore(V).f);
            for (idx[0..J]) |x| {
                picked[n] = x;
                n += 1;
            }
        }
        std.mem.sort(u32, picked[0..n], @as(*const [V]f32, &score), byScore(V).f);
        const take = @min(kk + extra, n);
        var exact: [V / group * J]f32 = undefined;
        for (picked[0..take], 0..) |x, i| exact[i] = logits[x];
        const best_row = std.mem.indexOfMax(f32, &score);
        const tau = testThreshold(exact[0..take], k, anchor, m, logits[best_row]);

        var sorted = logits;
        std.mem.sort(f32, &sorted, {}, std.sort.desc(f32));
        const floor = @max(sorted[k - 1], sorted[anchor - 1] - m);
        try std.testing.expect(tau <= floor);

        rescored.clearRetainingCapacity();
        for (score, 0..) |s, i| if (s + bound >= tau) try rescored.append(std.testing.allocator, @intCast(i));
        try testSelect(&logits, rescored.items, k, anchor, m, &got, &scratch);
        try testSelect(&logits, &all_rows, k, anchor, m, &want, &scratch);
        try std.testing.expectEqualSlices(u32, want.items, got.items);
        // Selecting among the rescored rows at or above tau lists the same rows.
        try testSelectTau(&logits, rescored.items, tau, k, anchor, m, &got, &scratch);
        try std.testing.expectEqualSlices(u32, want.items, got.items);
    }
}

test "the margin scales with temperature" {
    try std.testing.expectApproxEqAbs(@as(f32, 21.0), margin(0.7), 1e-4);
    try std.testing.expectEqual(@as(u32, max_top_k), (Params{ .temperature = 1, .top_k = 0 }).effectiveTopK());
    try std.testing.expectEqual(@as(u32, 20), (Params{ .temperature = 1, .top_k = 20 }).effectiveTopK());
    try std.testing.expectEqual(@as(u32, max_top_k), (Params{ .temperature = 1, .top_k = 4096 }).effectiveTopK());
}

test "a whole row's list samples as all of its logits do" {
    const V = 400;
    var prng = std.Random.DefaultPrng.init(5);
    var logits: [V]f32 = undefined;
    var all: [V]Candidate = undefined;
    var room: [max_top_k + V]Candidate = undefined;
    for ([_]Params{
        .{ .temperature = 1.0, .top_p = 0.95, .top_k = 20 },
        .{ .temperature = 0.7, .top_k = 1 },
        .{ .temperature = 1.3, .top_k = 0, .repetition_penalty = 1.4 },
    }) |params| {
        var a = try Sampler.init(std.testing.allocator, V, params, 11);
        defer a.deinit(std.testing.allocator);
        var b = try Sampler.init(std.testing.allocator, V, params, 11);
        defer b.deinit(std.testing.allocator);
        for (0..300) |step| {
            // Few distinct values: ties go to the lower row either way.
            for (&logits, &all, 0..) |*v, *c, i| {
                v.* = @round(prng.random().floatNorm(f32) * 12) / 4;
                if (step % 7 == 0 and i % 5 == 0) v.* = -std.math.inf(f32);
                c.* = .{ .value = v.*, .row = @intCast(i) };
            }
            try std.testing.expectEqual(a.draw(&all), b.draw(b.listRow(&logits, &room)));
        }
    }
}
