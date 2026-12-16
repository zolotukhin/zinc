//! Score a model's decode path against a reference model's log-probabilities.
//! @section Inference Runtime
//!
//! `ZINC_KL_BASE=<file>[,<file>...]` turns a native CLI run into a quality measurement:
//! the file is the `--kl-divergence-base` output of the reference
//! perplexity tool (chunk tokens, then the reference model's quantized
//! log-probabilities for the second half of every chunk). For each chunk ZINC
//! prefills the first half, then feeds the remaining tokens one decode step at
//! a time and compares each step's full distribution with the reference: mean
//! KL divergence, same-top-token rate and both perplexities, as the reference
//! tool reports them. `ZINC_KL_CHUNKS` limits the chunks scored.
//!
//! Both this and `teacher_force.zig` score the logits as sampling ranks them:
//! `LogitAdjust` applies the model's `logit_scale` and final soft cap, which
//! the native forward passes leave out of the logits they read back.
const std = @import("std");
const host_io = @import("host_io");
const config_mod = @import("../model/config.zig");

const log = std.log.scoped(.kl_eval);

/// The model's own transform from the LM head's output to the logits it
/// samples from: multiply by `logit_scale`, then soft-cap at
/// `final_logit_softcapping` (`cap * tanh(x / cap)`). Zero turns either off.
/// The native forward passes read back the LM head's output (the greedy
/// argmax kernels fold the cap in on the device, which leaves their ranking
/// unchanged), so a score of the full distribution must apply it here.
pub const LogitAdjust = struct {
    scale: f32 = 0,
    cap: f32 = 0,

    pub fn of(config: config_mod.ModelConfig) LogitAdjust {
        return .{ .scale = config.logit_scale, .cap = config.final_logit_softcapping };
    }

    pub fn apply(self: LogitAdjust, row: []f32) void {
        if (self.scale > 0) for (row) |*v| {
            v.* *= self.scale;
        };
        if (self.cap > 0) for (row) |*v| {
            v.* = self.cap * std.math.tanh(v.* / self.cap);
        };
    }
};

/// Running sums of one evaluation.
pub const Stats = struct {
    count: u64 = 0,
    sum_kld: f64 = 0,
    sum_kld2: f64 = 0,
    sum_nll: f64 = 0,
    sum_nll_base: f64 = 0,
    same_top: u64 = 0,

    /// Add one position: `logits` from the model under test, `base` the
    /// reference row (two f32 words, scale and minimum log-prob, then one u16
    /// per token), `tok` the next token.
    pub fn add(self: *Stats, logits: []const f32, base: []const u16, tok: u32) void {
        var max_logit = logits[0];
        var imax: usize = 0;
        for (logits[1..], 1..) |v, i| {
            if (v > max_logit) {
                max_logit = v;
                imax = i;
            }
        }
        var sum_exp: f64 = 0;
        for (logits) |v| sum_exp += @exp(v - max_logit);
        const log_sum_exp: f32 = @floatCast(@log(sum_exp));
        const scale: f32 = @bitCast(@as(u32, base[0]) | (@as(u32, base[1]) << 16));
        const min_log_prob: f32 = @bitCast(@as(u32, base[2]) | (@as(u32, base[3]) << 16));
        const q = base[4..];
        self.sum_nll += max_logit + log_sum_exp - logits[tok];
        self.sum_nll_base += -(scale * @as(f32, @floatFromInt(q[tok])) + min_log_prob);
        const norm = max_logit + log_sum_exp;
        var kld: f64 = 0;
        var imax_base: usize = 0;
        var p_log_base_max: f32 = 0;
        for (logits, 0..) |v, i| {
            const p_log_base = scale * @as(f32, @floatFromInt(q[i])) + min_log_prob;
            if (i == 0 or p_log_base > p_log_base_max) {
                p_log_base_max = p_log_base;
                imax_base = i;
            }
            if (p_log_base > -16.0) kld += @exp(p_log_base) * (p_log_base - v + norm);
        }
        self.sum_kld += kld;
        self.sum_kld2 += kld * kld;
        self.count += 1;
        if (imax == imax_base) self.same_top += 1;
    }

    pub fn meanKld(self: Stats) f64 {
        return self.sum_kld / @as(f64, @floatFromInt(@max(self.count, 1)));
    }
};

/// Where the parts of a reference file are, checked against its size.
const Layout = struct {
    n_ctx: u32,
    n_vocab: u32,
    n_chunk: u32,
    /// Tokens prefilled per chunk; the remaining rows are scored.
    first: u32,
    rows_per_chunk: u32,
    /// u16 words per scored row: scale, minimum, then one per token.
    nv: usize,
    probs_off: usize,

    const tokens_off: usize = 20;

    /// Read the header (`_logits_`, then n_ctx, n_vocab and n_chunk as i32)
    /// and refuse a file whose sizes are out of range or whose parts do not fit.
    fn parse(map: []const u8) error{InvalidKlBase}!Layout {
        if (map.len < tokens_off or !std.mem.eql(u8, map[0..8], "_logits_")) return error.InvalidKlBase;
        const n_ctx = std.mem.readInt(i32, map[8..12], .little);
        const n_vocab = std.mem.readInt(i32, map[12..16], .little);
        const n_chunk = std.mem.readInt(i32, map[16..20], .little);
        // n_ctx / 2 tokens are prefilled and at least one row is scored.
        if (n_ctx < 3 or n_vocab < 1 or n_chunk < 1) return error.InvalidKlBase;
        const ctx: u32 = @intCast(n_ctx);
        const first = ctx / 2;
        const rows = ctx - 1 - first;
        const nv = 2 * ((@as(usize, @intCast(n_vocab)) + 1) / 2) + 4;
        const chunks: usize = @intCast(n_chunk);
        const token_bytes = mulAll(&.{ chunks, ctx, 4 }) orelse return error.InvalidKlBase;
        const prob_bytes = mulAll(&.{ chunks, rows, nv, 2 }) orelse return error.InvalidKlBase;
        const probs_off = std.math.add(usize, tokens_off, token_bytes) catch return error.InvalidKlBase;
        const end = std.math.add(usize, probs_off, prob_bytes) catch return error.InvalidKlBase;
        if (map.len < end) return error.InvalidKlBase;
        return .{ .n_ctx = ctx, .n_vocab = @intCast(n_vocab), .n_chunk = @intCast(n_chunk), .first = first, .rows_per_chunk = rows, .nv = nv, .probs_off = probs_off };
    }

    fn mulAll(factors: []const usize) ?usize {
        var p: usize = 1;
        for (factors) |f| p = std.math.mul(usize, p, f) catch return null;
        return p;
    }
};

/// Run the evaluation on `fwd` (needs resetState, prefillBatched, decodeStep,
/// readLogits and d.vocab) and log the result.
/// @param fwd A native forward pass.
/// @param path The reference log-probability file.
/// @param max_ctx The context the forward pass was built for.
/// @param bos The BOS token when the tokenizer prepends one: it replaces each
/// chunk's first token, as in the run that wrote the file (which stores the
/// text's own tokens).
/// @param adjust The model's logit scale and soft cap.
/// @param allocator Scratch allocator.
pub fn run(fwd: anytype, path: []const u8, max_ctx: u32, bos: ?u32, adjust: LogitAdjust, allocator: std.mem.Allocator) !void {
    const file = try std.Io.Dir.cwd().openFile(host_io.io, path, .{});
    defer file.close(host_io.io);
    const size = (try file.stat(host_io.io)).size;
    const map = try std.posix.mmap(null, size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, file.handle, 0);
    defer std.posix.munmap(map);
    const layout = Layout.parse(map) catch |err| {
        log.err("{s} is not a reference log-probability file this run can read (header or size)", .{path});
        return err;
    };
    const n_ctx = layout.n_ctx;
    const n_vocab = layout.n_vocab;
    const n_chunk = layout.n_chunk;
    if (n_vocab != fwd.d.vocab) {
        log.err("{s} has {d} vocabulary entries; the model has {d}", .{ path, n_vocab, fwd.d.vocab });
        return error.InvalidKlBase;
    }
    if (n_ctx > max_ctx) {
        log.err("{s} uses {d}-token chunks; pass -c {d} or more", .{ path, n_ctx, n_ctx });
        return error.InvalidKlBase;
    }
    const first = layout.first;
    const nv = layout.nv;
    const rows_per_chunk: usize = layout.rows_per_chunk;
    const tokens_off = Layout.tokens_off;
    const probs_off = layout.probs_off;
    const limit = if (host_io.getenv("ZINC_KL_CHUNKS")) |v| std.fmt.parseInt(u32, v, 10) catch n_chunk else n_chunk;
    const chunks = @min(n_chunk, limit);

    const toks = try allocator.alloc(u32, n_ctx);
    defer allocator.free(toks);
    const logits = try allocator.alloc(f32, n_vocab);
    defer allocator.free(logits);
    const row = try allocator.alloc(u16, nv);
    defer allocator.free(row);

    var total: Stats = .{};
    var timer = try host_io.Timer.start();
    for (0..chunks) |c| {
        for (toks, 0..) |*t, i| {
            // A token outside the vocabulary would index the logits and the embedding table.
            const v = std.mem.readInt(i32, map[tokens_off + (c * n_ctx + i) * 4 ..][0..4], .little);
            if (v < 0 or v >= n_vocab) {
                log.err("{s}: chunk {d} position {d} has token {d}, outside the {d}-entry vocabulary", .{ path, c, i, v, n_vocab });
                return error.InvalidKlBase;
            }
            t.* = @intCast(v);
        }
        if (bos) |id| if (id < n_vocab) {
            toks[0] = id;
        };
        try fwd.resetState();
        _ = try fwd.prefillBatched(toks[0..first]);
        var chunk: Stats = .{};
        for (0..rows_per_chunk) |r| {
            const pos: u32 = @intCast(first + r);
            _ = try fwd.decodeStep(toks[pos], pos, true);
            fwd.readLogits(logits);
            adjust.apply(logits);
            const src = map[probs_off + (c * rows_per_chunk + r) * nv * 2 ..][0 .. nv * 2];
            for (row, 0..) |*v, i| v.* = std.mem.readInt(u16, src[i * 2 ..][0..2], .little);
            chunk.add(logits, row, toks[pos + 1]);
        }
        inline for (@typeInfo(Stats).@"struct".field_names) |f| @field(total, f) += @field(chunk, f);
        log.info("KL chunk {d}/{d}: mean KLD {d:.6}, same top {d:.2}%, {d:.1} s", .{
            c + 1,                                                                                  chunks,                                      chunk.meanKld(),
            100.0 * @as(f64, @floatFromInt(chunk.same_top)) / @as(f64, @floatFromInt(chunk.count)), @as(f64, @floatFromInt(timer.read())) / 1e9,
        });
    }
    if (total.count == 0) {
        log.info("KL result {s}: no positions scored", .{path});
        return;
    }
    const n: f64 = @floatFromInt(total.count);
    const mean = total.meanKld();
    const sd = if (total.count > 1) @sqrt(@max(total.sum_kld2 / n - mean * mean, 0) / (n - 1)) else 0;
    log.info("KL result {s}: {d} positions, mean KLD {d:.6} +/- {d:.6}, same top {d:.3}%, PPL {d:.4} (base {d:.4})", .{
        path,                                                total.count,             mean,                         sd,
        100.0 * @as(f64, @floatFromInt(total.same_top)) / n, @exp(total.sum_nll / n), @exp(total.sum_nll_base / n),
    });
}

test "a distribution scores zero against its own quantized log-probabilities" {
    const logits = [_]f32{ 2.0, 1.0, 0.0, -1.0 };
    const max: f32 = 2.0;
    var sum: f64 = 0;
    for (logits) |v| sum += @exp(v - max);
    const lse: f32 = @floatCast(@log(sum));
    const min_logit: f32 = -1.0;
    const scale: f32 = (max - min_logit) / 65535.0;
    const min_log_prob: f32 = min_logit - max - lse;
    var row: [8]u16 = undefined;
    const sb: u32 = @bitCast(scale);
    const mb: u32 = @bitCast(min_log_prob);
    row[0] = @truncate(sb);
    row[1] = @truncate(sb >> 16);
    row[2] = @truncate(mb);
    row[3] = @truncate(mb >> 16);
    for (logits, 0..) |v, i| row[4 + i] = if (v > min_logit) @intFromFloat(@round((v - min_logit) / scale)) else 0;
    var s: Stats = .{};
    s.add(&logits, &row, 0);
    try std.testing.expectApproxEqAbs(@as(f64, 0), s.meanKld(), 1e-6);
    try std.testing.expectEqual(@as(u64, 1), s.same_top);
}

test "LogitAdjust scales, then soft-caps, and leaves a model without either alone" {
    var row = [_]f32{ 40.0, -40.0, 3.0 };
    LogitAdjust.apply(.{}, &row);
    try std.testing.expectEqualSlices(f32, &.{ 40.0, -40.0, 3.0 }, &row);
    LogitAdjust.apply(.{ .scale = 0.5, .cap = 30.0 }, &row);
    for (row, [_]f32{ 20.0, -20.0, 1.5 }) |got, scaled|
        try std.testing.expectApproxEqAbs(30.0 * std.math.tanh(scaled / 30.0), got, 1e-5);
    try std.testing.expect(row[0] < 20.0 and row[0] > 17.0);
}

fn testHeader(buf: []u8, n_ctx: i32, n_vocab: i32, n_chunk: i32) void {
    @memcpy(buf[0..8], "_logits_");
    std.mem.writeInt(i32, buf[8..12], n_ctx, .little);
    std.mem.writeInt(i32, buf[12..16], n_vocab, .little);
    std.mem.writeInt(i32, buf[16..20], n_chunk, .little);
}

test "Layout.parse places the tokens and rows and checks the file size" {
    // n_ctx 4: 2 prefilled, 1 row scored; n_vocab 3: nv = 2 * 2 + 4 = 8 words.
    const want = 20 + 2 * 4 * 4 + 2 * 1 * 8 * 2;
    var buf: [want]u8 = @splat(0);
    testHeader(&buf, 4, 3, 2);
    const l = try Layout.parse(&buf);
    try std.testing.expectEqual(@as(u32, 2), l.first);
    try std.testing.expectEqual(@as(u32, 1), l.rows_per_chunk);
    try std.testing.expectEqual(@as(usize, 8), l.nv);
    try std.testing.expectEqual(@as(usize, 20 + 32), l.probs_off);
    try std.testing.expectError(error.InvalidKlBase, Layout.parse(buf[0 .. want - 1]));
}

test "Layout.parse refuses out-of-range header fields and sizes that overflow" {
    var buf: [64]u8 = @splat(0);
    for ([_][3]i32{
        .{ -4, 3, 1 }, // negative n_ctx
        .{ 2, 3, 1 }, // no row to score
        .{ 4, 0, 1 }, // empty vocabulary
        .{ 4, 3, 0 }, // no chunks
        .{ 4, 3, -1 }, // negative n_chunk
        .{ std.math.maxInt(i32), std.math.maxInt(i32), std.math.maxInt(i32) }, // sizes past usize
    }) |h| {
        testHeader(&buf, h[0], h[1], h[2]);
        try std.testing.expectError(error.InvalidKlBase, Layout.parse(&buf));
    }
    @memcpy(buf[0..8], "_logitz_");
    std.mem.writeInt(i32, buf[8..12], 4, .little);
    try std.testing.expectError(error.InvalidKlBase, Layout.parse(&buf));
}
