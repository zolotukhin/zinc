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
const std = @import("std");
const host_io = @import("host_io");

const log = std.log.scoped(.kl_eval);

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

/// Run the evaluation on `fwd` (needs resetState, prefillBatched, decodeStep,
/// readLogits and d.vocab) and log the result.
/// @param fwd A native forward pass.
/// @param path The reference log-probability file.
/// @param max_ctx The context the forward pass was built for.
/// @param allocator Scratch allocator.
pub fn run(fwd: anytype, path: []const u8, max_ctx: u32, allocator: std.mem.Allocator) !void {
    const file = try std.Io.Dir.cwd().openFile(host_io.io, path, .{});
    defer file.close(host_io.io);
    const size = (try file.stat(host_io.io)).size;
    const map = try std.posix.mmap(null, size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, file.handle, 0);
    defer std.posix.munmap(map);
    if (size < 20 or !std.mem.eql(u8, map[0..8], "_logits_")) return error.InvalidKlBase;
    const n_ctx: u32 = @intCast(std.mem.readInt(i32, map[8..12], .little));
    const n_vocab: u32 = @intCast(std.mem.readInt(i32, map[12..16], .little));
    const n_chunk: u32 = @intCast(std.mem.readInt(i32, map[16..20], .little));
    if (n_vocab != fwd.d.vocab) {
        log.err("{s} has {d} vocabulary entries; the model has {d}", .{ path, n_vocab, fwd.d.vocab });
        return error.InvalidKlBase;
    }
    if (n_ctx > max_ctx) {
        log.err("{s} uses {d}-token chunks; pass -c {d} or more", .{ path, n_ctx, n_ctx });
        return error.InvalidKlBase;
    }
    const first = n_ctx / 2;
    const nv: usize = 2 * ((n_vocab + 1) / 2) + 4;
    const rows_per_chunk: usize = n_ctx - 1 - first;
    const tokens_off: usize = 20;
    const probs_off = tokens_off + @as(usize, n_chunk) * n_ctx * 4;
    if (size < probs_off + @as(usize, n_chunk) * rows_per_chunk * nv * 2) return error.InvalidKlBase;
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
        for (toks, 0..) |*t, i| t.* = @intCast(std.mem.readInt(i32, map[tokens_off + (c * n_ctx + i) * 4 ..][0..4], .little));
        try fwd.resetState();
        _ = try fwd.prefillBatched(toks[0..first]);
        var chunk: Stats = .{};
        for (0..rows_per_chunk) |r| {
            const pos: u32 = @intCast(first + r);
            _ = try fwd.decodeStep(toks[pos], pos, true);
            fwd.readLogits(logits);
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
    const n: f64 = @floatFromInt(total.count);
    const mean = total.meanKld();
    const sd = @sqrt(@max(total.sum_kld2 / n - mean * mean, 0) / (n - 1));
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
