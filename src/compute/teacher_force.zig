//! Teacher-forced scoring: how likely the model finds a given reply.
//! @section Inference Runtime
//!
//! `ZINC_TF_SCORE=<file>` turns a native CLI run into a numerics check. The
//! file holds a prompt's token ids and a reply's (`tools/teacher_force.py`
//! writes it from a reference server's greedy reply). ZINC prefills the prompt
//! in one batch, as the server does, then feeds the reply one decode step at a
//! time, as generation does, whatever ZINC itself would have picked. At each
//! reply token it writes the token's negative log-likelihood, its rank, and
//! ZINC's own top token and log-probability to `ZINC_TF_OUT` (default: the
//! input path with `.scores` appended).
//!
//! When two engines' greedy replies part ways, this tells drift from a fault:
//! on the reference's reply, a faithful engine shows about the reference's own
//! NLL, the same top token almost everywhere, and differences only where the
//! top two tokens are close.
//!
//! Every line also records the token the engine picked at that step (the
//! argmax `decodeStep` and `prefillBatched` return) and how far below the
//! scorer's top token its logit sits. The two come from different kernels, so
//! only near ties should differ; a larger gap means the scored logits are not
//! the ones the engine samples from (a stale row, a missing scale or cap), and
//! the run says so.
//!
//! A prompt with pictures has the model's own token for one in the place of
//! each, and `ZINC_TF_PICTURES=<file>,<file>` names their files in that order.
const std = @import("std");
const host_io = @import("host_io");
const kl_eval = @import("kl_eval.zig");
const request_pictures = @import("../server/request_pictures.zig");

const log = std.log.scoped(.teacher_force);

/// The first eight bytes of a scoring file.
pub const magic = "ZINC-TF1";

/// The largest logit gap, after the scale and soft cap, that still counts as a
/// tie between the engine's pick and the scorer's top token.
pub const tie_tolerance: f32 = 1e-3;

/// A scoring file: magic, u32 prompt count, u32 reply count (little endian),
/// then the prompt's ids and the reply's, u32 little endian each.
pub const Request = struct {
    n_prompt: u32,
    n_reply: u32,

    pub const header_bytes = magic.len + 8;

    /// Check the header and that the file holds exactly the ids it announces.
    pub fn parse(bytes: []const u8) error{InvalidTfScoreFile}!Request {
        if (bytes.len < header_bytes or !std.mem.eql(u8, bytes[0..magic.len], magic)) return error.InvalidTfScoreFile;
        const n_prompt = std.mem.readInt(u32, bytes[magic.len..][0..4], .little);
        const n_reply = std.mem.readInt(u32, bytes[magic.len + 4 ..][0..4], .little);
        if (n_prompt == 0 or n_reply == 0) return error.InvalidTfScoreFile;
        const count = std.math.add(usize, n_prompt, n_reply) catch return error.InvalidTfScoreFile;
        const id_bytes = std.math.mul(usize, count, 4) catch return error.InvalidTfScoreFile;
        if (bytes.len - header_bytes != id_bytes) return error.InvalidTfScoreFile;
        return .{ .n_prompt = n_prompt, .n_reply = n_reply };
    }

    /// Copy the ids out, refusing any outside the vocabulary (they index the
    /// logits and the embedding table).
    pub fn ids(self: Request, bytes: []const u8, vocab: u32, out: []u32) error{TokenOutOfVocabulary}!void {
        std.debug.assert(out.len == @as(usize, self.n_prompt) + self.n_reply);
        for (out, 0..) |*t, i| {
            t.* = std.mem.readInt(u32, bytes[header_bytes + 4 * i ..][0..4], .little);
            if (t.* >= vocab) return error.TokenOutOfVocabulary;
        }
    }
};

/// The pictures of a prompt, without their places, and the tokens for them.
pub const Pictures = struct {
    ids: request_pictures.Ids,
    list: []request_pictures.Picture,
};

/// One scored position.
pub const Position = struct {
    /// Negative log-likelihood of the forced token, in nats.
    nll: f64,
    /// Tokens with a strictly larger logit than the forced one.
    rank: u32,
    /// The scorer's top token (the first one on a tie).
    top: u32,
    /// Its log-probability.
    top_logprob: f64,
    /// How far the engine's own pick sits below `top`, in logits: 0 when it
    /// picked the same token or an equal one.
    engine_gap: f32,
};

/// Score `want` against one row of adjusted logits. `engine_top` is the token
/// the engine's argmax returned for the same row.
pub fn score(logits: []const f32, want: u32, engine_top: u32) Position {
    var top: u32 = 0;
    for (logits[1..], 1..) |v, i| if (v > logits[top]) {
        top = @intCast(i);
    };
    const max = logits[top];
    var sum: f64 = 0;
    for (logits) |v| sum += @exp(@as(f64, v - max));
    const lse = @as(f64, max) + @log(sum);
    var rank: u32 = 0;
    for (logits) |v| rank += @intFromBool(v > logits[want]);
    return .{
        .nll = lse - logits[want],
        .rank = rank,
        .top = top,
        .top_logprob = max - lse,
        .engine_gap = if (engine_top < logits.len) max - logits[engine_top] else std.math.inf(f32),
    };
}

/// Running totals over a reply.
pub const Summary = struct {
    count: u32 = 0,
    sum_nll: f64 = 0,
    /// Positions where the forced token is the scorer's top token.
    forced_top: u32 = 0,
    /// Positions where the engine picked a token with a lower logit than the
    /// scorer's top one (an equal one, on a tie, does not count).
    engine_differs: u32 = 0,
    max_engine_gap: f32 = 0,
    /// Positions whose row held a NaN or an infinity. Their scores are
    /// meaningless, and a NaN hides from the comparisons above.
    nonfinite: u32 = 0,

    pub fn add(self: *Summary, p: Position) void {
        self.count += 1;
        self.sum_nll += p.nll;
        if (p.rank == 0) self.forced_top += 1;
        if (p.engine_gap > 0) self.engine_differs += 1;
        self.max_engine_gap = @max(self.max_engine_gap, p.engine_gap);
    }

    /// The engine picked a token clearly below the scorer's top one somewhere,
    /// or a row was not finite.
    pub fn inconsistent(self: Summary) bool {
        return self.max_engine_gap > tie_tolerance or self.nonfinite != 0;
    }
};

/// Write one output line: index, forced token, NLL, rank, top token, its
/// log-probability, the engine's pick and its gap.
pub fn writeLine(out: *std.ArrayList(u8), allocator: std.mem.Allocator, index: usize, want: u32, engine_top: u32, p: Position) !void {
    try out.print(allocator, "{d} {d} {d:.6} {d} {d} {d:.6} {d} {d:.6}\n", .{ index, want, p.nll, p.rank, p.top, p.top_logprob, engine_top, p.engine_gap });
}

pub const header_line = "# index token nll rank top top_logprob engine_top engine_gap\n";

/// Run the scoring on `fwd` (needs resetState, prefillBatched, decodeStep,
/// readLogits and d.vocab; for pictures openPictures and closePictures) and write
/// the result.
/// @param fwd A native forward pass.
/// @param path The scoring file.
/// @param out_path Where the per-token lines go.
/// @param max_ctx The context the forward pass was built for.
/// @param adjust The model's logit scale and soft cap.
/// @param pictures Those of the prompt, if it has any.
/// @param allocator Scratch allocator.
pub fn run(fwd: anytype, path: []const u8, out_path: []const u8, max_ctx: u32, adjust: kl_eval.LogitAdjust, pictures: ?Pictures, allocator: std.mem.Allocator) !void {
    const file = try std.Io.Dir.cwd().openFile(host_io.io, path, .{});
    defer file.close(host_io.io);
    const size = (try file.stat(host_io.io)).size;
    if (size < Request.header_bytes) {
        log.err("{s} is not a teacher-forcing file (it is {d} bytes)", .{ path, size });
        return error.InvalidTfScoreFile;
    }
    const map = try std.posix.mmap(null, size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, file.handle, 0);
    defer std.posix.munmap(map);
    const request = Request.parse(map) catch |err| {
        log.err("{s} is not a teacher-forcing file this run can read (magic, counts or size)", .{path});
        return err;
    };
    const vocab: u32 = fwd.d.vocab;
    const all = try allocator.alloc(u32, @as(usize, request.n_prompt) + request.n_reply);
    defer allocator.free(all);
    request.ids(map, vocab, all) catch |err| {
        log.err("{s} has a token outside the model's {d}-entry vocabulary", .{ path, vocab });
        return err;
    };
    const reply = all[request.n_prompt..];
    const placed: ?[]u32 = if (pictures) |p| request_pictures.place(allocator, all[0..request.n_prompt], p.ids, p.list) catch |err| {
        log.err("{s} needs token {d} in the place of each of the {d} pictures", .{ path, p.ids.picture, p.list.len });
        return err;
    } else null;
    defer if (placed) |p| allocator.free(p);
    const prompt = placed orelse all[0..request.n_prompt];
    // The last token of the reply is scored and never fed.
    const needed = prompt.len + reply.len - 1;
    if (needed > max_ctx) {
        log.err("{s} needs {d} positions; pass -c {d} or more", .{ path, needed, needed });
        return error.ContextTooSmall;
    }
    const reads_pictures = comptime @hasDecl(std.meta.Child(@TypeOf(fwd)), "openPictures");
    if (pictures) |p| if (reads_pictures) try fwd.openPictures(0, p.list) else return error.PicturesUnavailable;
    defer if (reads_pictures and pictures != null) fwd.closePictures(0);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    var timer = try host_io.Timer.start();
    const summary = try forceReply(fwd, prompt, reply, adjust, &out, allocator);

    const of = try std.Io.Dir.cwd().createFile(host_io.io, out_path, .{});
    defer of.close(host_io.io);
    try of.writeStreamingAll(host_io.io, out.items);
    const n: f64 = @floatFromInt(summary.count);
    log.info("TF result {s}: {d} reply tokens, mean NLL {d:.4}, forced token on top {d}/{d}, engine pick differs {d} (max gap {d:.6}), {d:.1} s, wrote {s}", .{
        path,                                        summary.count, summary.sum_nll / n, summary.forced_top, summary.count, summary.engine_differs, summary.max_engine_gap,
        @as(f64, @floatFromInt(timer.read())) / 1e9, out_path,
    });
    if (summary.max_engine_gap > tie_tolerance)
        log.warn("TF: the engine picked a token up to {d:.6} logits below the scored top token; the scored logits are not the ones it samples from", .{summary.max_engine_gap});
    if (summary.nonfinite != 0)
        log.warn("TF: {d} of {d} scored rows held a NaN or an infinity", .{ summary.nonfinite, summary.count });
}

/// Prefill `prompt`, then score each reply token and feed it, but the last.
/// Appends the header and one line per reply token to `out`.
pub fn forceReply(fwd: anytype, prompt: []const u32, reply: []const u32, adjust: kl_eval.LogitAdjust, out: *std.ArrayList(u8), allocator: std.mem.Allocator) !Summary {
    const logits = try allocator.alloc(f32, fwd.d.vocab);
    defer allocator.free(logits);
    try out.appendSlice(allocator, header_line);
    var timer = try host_io.Timer.start();
    try fwd.resetState();
    var engine_top = try fwd.prefillBatched(prompt);
    log.info("TF prefilled {d} tokens in {d:.1} s", .{ prompt.len, @as(f64, @floatFromInt(timer.read())) / 1e9 });
    var summary: Summary = .{};
    for (reply, 0..) |want, i| {
        fwd.readLogits(logits);
        adjust.apply(logits);
        const p = score(logits, want, engine_top);
        summary.add(p);
        for (logits) |v| if (!std.math.isFinite(v)) {
            summary.nonfinite += 1;
            break;
        };
        try writeLine(out, allocator, i, want, engine_top, p);
        if (i + 1 < reply.len) engine_top = try fwd.decodeStep(want, @intCast(prompt.len + i), true);
    }
    return summary;
}

/// The default output path: the input path with `.scores` appended.
pub fn defaultOutPath(allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    return std.mem.concat(allocator, u8, &.{ path, ".scores" });
}

fn testFile(buf: []u8, n_prompt: u32, n_reply: u32, ids: []const u32) []u8 {
    @memcpy(buf[0..magic.len], magic);
    std.mem.writeInt(u32, buf[magic.len..][0..4], n_prompt, .little);
    std.mem.writeInt(u32, buf[magic.len + 4 ..][0..4], n_reply, .little);
    for (ids, 0..) |t, i| std.mem.writeInt(u32, buf[Request.header_bytes + 4 * i ..][0..4], t, .little);
    return buf[0 .. Request.header_bytes + 4 * ids.len];
}

test "Request.parse reads the counts and the ids, and checks the size exactly" {
    var buf: [64]u8 = undefined;
    const bytes = testFile(&buf, 2, 3, &.{ 7, 8, 1, 2, 3 });
    const r = try Request.parse(bytes);
    try std.testing.expectEqual(@as(u32, 2), r.n_prompt);
    try std.testing.expectEqual(@as(u32, 3), r.n_reply);
    var ids: [5]u32 = undefined;
    try r.ids(bytes, 10, &ids);
    try std.testing.expectEqualSlices(u32, &.{ 7, 8, 1, 2, 3 }, &ids);
    try std.testing.expectError(error.TokenOutOfVocabulary, r.ids(bytes, 8, &ids));
    // One id short, one byte long.
    try std.testing.expectError(error.InvalidTfScoreFile, Request.parse(bytes[0 .. bytes.len - 4]));
    try std.testing.expectError(error.InvalidTfScoreFile, Request.parse(buf[0 .. bytes.len + 1]));
}

test "Request.parse refuses a wrong magic, empty parts and counts the file does not hold" {
    var buf: [64]u8 = undefined;
    try std.testing.expectError(error.InvalidTfScoreFile, Request.parse(testFile(&buf, 0, 1, &.{1})));
    try std.testing.expectError(error.InvalidTfScoreFile, Request.parse(testFile(&buf, 1, 0, &.{1})));
    try std.testing.expectError(error.InvalidTfScoreFile, Request.parse(testFile(&buf, std.math.maxInt(u32), std.math.maxInt(u32), &.{})));
    try std.testing.expectError(error.InvalidTfScoreFile, Request.parse(buf[0..4]));
    const bytes = testFile(&buf, 1, 1, &.{ 1, 2 });
    bytes[0] = 'X';
    try std.testing.expectError(error.InvalidTfScoreFile, Request.parse(bytes));
}

test "score gives the forced token's NLL and rank, the top token and the engine's gap" {
    // Softmax over {2, 1, 0, 0}: lse = 2 + log(1 + e^-1 + 2e^-2).
    const logits = [_]f32{ 1.0, 2.0, 0.0, 0.0 };
    const lse = 2.0 + @log(1.0 + @exp(-1.0) + 2.0 * @exp(-2.0));
    const p = score(&logits, 0, 1);
    try std.testing.expectApproxEqAbs(lse - 1.0, p.nll, 1e-6);
    try std.testing.expectEqual(@as(u32, 1), p.rank);
    try std.testing.expectEqual(@as(u32, 1), p.top);
    try std.testing.expectApproxEqAbs(2.0 - lse, p.top_logprob, 1e-6);
    try std.testing.expectEqual(@as(f32, 0), p.engine_gap);
    // The engine picked token 0, one logit below the top.
    try std.testing.expectEqual(@as(f32, 1), score(&logits, 1, 0).engine_gap);
    // A tie: the scorer keeps the first, the engine's other pick costs nothing.
    const tied = [_]f32{ 0.0, 3.0, 3.0 };
    const t = score(&tied, 2, 2);
    try std.testing.expectEqual(@as(u32, 1), t.top);
    try std.testing.expectEqual(@as(u32, 0), t.rank);
    try std.testing.expectEqual(@as(f32, 0), t.engine_gap);
}

test "Summary counts top tokens and flags only a gap past a tie" {
    var s: Summary = .{};
    s.add(.{ .nll = 0.5, .rank = 0, .top = 3, .top_logprob = -0.5, .engine_gap = 0 });
    s.add(.{ .nll = 2.0, .rank = 1, .top = 4, .top_logprob = -0.1, .engine_gap = tie_tolerance / 2 });
    try std.testing.expectEqual(@as(u32, 2), s.count);
    try std.testing.expectEqual(@as(u32, 1), s.forced_top);
    try std.testing.expectEqual(@as(u32, 1), s.engine_differs);
    try std.testing.expect(!s.inconsistent());
    s.add(.{ .nll = 1.0, .rank = 2, .top = 4, .top_logprob = -0.1, .engine_gap = 0.25 });
    try std.testing.expect(s.inconsistent());
}

/// A host-only stand-in for a forward pass: the logits at position p favour
/// token (p + 1) % vocab, and the "engine" picks its argmax.
const FakeForward = struct {
    d: struct { vocab: u32 } = .{ .vocab = 5 },
    pos: u32 = 0,
    fed: [8]u32 = undefined,
    n_fed: u32 = 0,
    /// Put a NaN in the row read at this position.
    nan_at: ?u32 = null,

    fn resetState(self: *FakeForward) !void {
        self.pos = 0;
        self.n_fed = 0;
    }
    fn feed(self: *FakeForward, id: u32) u32 {
        self.fed[self.n_fed] = id;
        self.n_fed += 1;
        self.pos += 1;
        return self.pos % self.d.vocab;
    }
    fn prefillBatched(self: *FakeForward, ids: []const u32) !u32 {
        var top: u32 = 0;
        for (ids) |id| top = self.feed(id);
        return top;
    }
    fn decodeStep(self: *FakeForward, id: u32, position: u32, run_layers: bool) !u32 {
        std.debug.assert(run_layers and position == self.pos);
        return self.feed(id);
    }
    fn readLogits(self: *const FakeForward, out: []f32) void {
        for (out, 0..) |*v, i| v.* = if (i == self.pos % self.d.vocab) 30.0 else 0.0;
        if (self.nan_at == self.pos) out[0] = std.math.nan(f32);
    }
};

test "forceReply feeds the prompt, then each reply token but the last, and writes a line per reply token" {
    var fwd: FakeForward = .{};
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(std.testing.allocator);
    // Prompt 4, 4; reply 2 (the fake's top after two tokens), then 0 and 4.
    const summary = try forceReply(&fwd, &.{ 4, 4 }, &.{ 2, 0, 4 }, .{ .cap = 30 }, &out, std.testing.allocator);
    try std.testing.expectEqualSlices(u32, &.{ 4, 4, 2, 0 }, fwd.fed[0..fwd.n_fed]);
    try std.testing.expectEqual(@as(u32, 3), summary.count);
    try std.testing.expectEqual(@as(u32, 2), summary.forced_top);
    try std.testing.expect(!summary.inconsistent());
    var lines = std.mem.splitScalar(u8, std.mem.trimEnd(u8, out.items, "\n"), '\n');
    try std.testing.expectEqualStrings(header_line[0 .. header_line.len - 1], lines.next().?);
    // Position 2 favours token 2 (forced, rank 0); 3 favours 3 (forced 0, rank 1); 4 favours 4.
    const want = [_][3]u32{ .{ 2, 0, 2 }, .{ 0, 1, 3 }, .{ 4, 0, 4 } };
    for (want, 0..) |w, i| {
        var fields = std.mem.tokenizeScalar(u8, lines.next().?, ' ');
        try std.testing.expectEqual(i, try std.fmt.parseInt(usize, fields.next().?, 10));
        try std.testing.expectEqual(w[0], try std.fmt.parseInt(u32, fields.next().?, 10));
        _ = fields.next(); // nll
        try std.testing.expectEqual(w[1], try std.fmt.parseInt(u32, fields.next().?, 10));
        try std.testing.expectEqual(w[2], try std.fmt.parseInt(u32, fields.next().?, 10));
        _ = fields.next(); // top log-probability
        try std.testing.expectEqual(w[2], try std.fmt.parseInt(u32, fields.next().?, 10)); // engine pick
        try std.testing.expectEqual(@as(f64, 0), try std.fmt.parseFloat(f64, fields.next().?));
        try std.testing.expect(fields.next() == null);
    }
    try std.testing.expect(lines.next() == null);
}

test "forceReply counts a row with a NaN, which the engine-gap check alone would miss" {
    var fwd: FakeForward = .{ .nan_at = 3 };
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(std.testing.allocator);
    const summary = try forceReply(&fwd, &.{ 4, 4 }, &.{ 2, 3, 4 }, .{}, &out, std.testing.allocator);
    try std.testing.expectEqual(@as(u32, 1), summary.nonfinite);
    try std.testing.expect(summary.max_engine_gap <= tie_tolerance);
    try std.testing.expect(summary.inconsistent());
}
