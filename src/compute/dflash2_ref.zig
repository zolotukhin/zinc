//! CPU reference for the DFlash2 block drafter: the computation of
//! docs/DFLASH2_QWEN38_PORT.md in f32, one row at a time, for checking GPU
//! kernels on small inputs. Not a runtime path.
//!
//! Written from the formulas. The model (features through fc and hidden_norm,
//! the grouped dynamic convolution, non-causal block attention, the candidate
//! selector) is z-lab's DFlash2, dflash/model.py in github.com/z-lab/dflash
//! (MIT); the tensor layout is that of Lucebox's converter and draft graph,
//! github.com/Luce-Org/lucebox (Apache-2.0).
//! @section Inference Runtime
const std = @import("std");

/// Drafter sizes. The defaults are Qwen 3.8 27B's DFlash2 file.
pub const Config = struct {
    hidden: u32 = 5120,
    layers: u32 = 5,
    heads: u32 = 32,
    kv_heads: u32 = 8,
    head_dim: u32 = 128,
    ff: u32 = 17408,
    block: u32 = 8,
    conv_k: u32 = 2,
    conv_group: u32 = 16,
    rank: u32 = 256,
    top_k: u32 = 16,
    vocab: u32 = 248320,
    taps: u32 = 5,
    rope_theta: f32 = 1e7,
    eps: f32 = 1e-6,
    mask_id: u32 = 248070,

    pub fn groups(c: Config) u32 {
        return c.hidden / c.conv_group;
    }
    pub fn qDim(c: Config) u32 {
        return c.heads * c.head_dim;
    }
    pub fn kvDim(c: Config) u32 {
        return c.kv_heads * c.head_dim;
    }
    /// Width of a conv projection's output: prepare and finish, each tap, each group.
    pub fn dynWidth(c: Config) u32 {
        return 2 * c.conv_k * c.groups();
    }
};

/// One drafter layer. A matrix with `in` inputs and `out` outputs is `out`
/// rows of `in` values, as a GGUF tensor with dims [in, out] stores it.
pub const Layer = struct {
    attn_norm: []const f32,
    ffn_norm: []const f32,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    o: []const f32,
    q_norm: []const f32,
    k_norm: []const f32,
    gate: []const f32,
    up: []const f32,
    down: []const f32,
    /// [2][conv_k][hidden]: step (prepare, finish), tap, element.
    attn_base: []const f32,
    ffn_base: []const f32,
    /// [dynWidth][hidden].
    attn_proj: []const f32,
    ffn_proj: []const f32,
};

pub const Weights = struct {
    /// [hidden][taps * hidden]
    fc: []const f32,
    hidden_norm: []const f32,
    out_norm: []const f32,
    /// [rank][hidden]
    hproj: []const f32,
    /// [vocab][rank] each.
    pred_cb: []const f32,
    succ_cb: []const f32,
    layers: []const Layer,
};

/// The target tensors the drafter reads, [vocab][hidden] each.
pub const Target = struct {
    embd: []const f32,
    output: []const f32,
};

fn matvec(w: []const f32, x: []const f32, out: []f32) void {
    for (out, 0..) |*o, r| {
        var acc: f32 = 0;
        for (w[r * x.len ..][0..x.len], x) |a, b| acc += a * b;
        o.* = acc;
    }
}

fn rmsNorm(x: []const f32, w: []const f32, eps: f32, out: []f32) void {
    var ss: f32 = 0;
    for (x) |v| ss += v * v;
    const s = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + eps);
    for (out, x, w) |*o, v, g| o.* = v * s * g;
}

/// Normalize each head of `x` in place with `norm`, then rotate it to
/// `pos` (pairs i and i + head_dim / 2).
fn normRope(c: Config, x: []f32, n_heads: u32, norm: []const f32, pos: u32) void {
    const d = c.head_dim;
    const h = d / 2;
    for (0..n_heads) |j| {
        const head = x[j * d ..][0..d];
        rmsNorm(head, norm, c.eps, head);
        for (0..h) |i| {
            const f = @as(f32, @floatFromInt(pos)) * std.math.pow(f32, c.rope_theta, -2.0 * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(d)));
            const cs = @cos(f);
            const sn = @sin(f);
            const a = head[i];
            const b = head[i + h];
            head[i] = a * cs - b * sn;
            head[i + h] = b * cs + a * sn;
        }
    }
}

/// The grouped dynamic convolution along a block's rows (never across
/// context). `rows` and `out` are [n][hidden]; `dyn` is [n][dynWidth], the
/// conv projection of the prepare step's input; `t` is 0 (prepare) or 1
/// (finish). Row i takes taps from rows i and i - 1; row 0 has no predecessor.
pub fn dynConv(c: Config, rows: []const f32, dyn: []const f32, base: []const f32, t: u32, out: []f32) void {
    const H = c.hidden;
    const G = c.groups();
    const n = rows.len / H;
    std.debug.assert(out.len == rows.len and dyn.len == n * c.dynWidth() and base.len == 2 * c.conv_k * H);
    @memset(out, 0);
    for (0..n) |i| {
        for (0..c.conv_k) |k| {
            if (k > i) continue;
            const src = rows[(i - k) * H ..][0..H];
            const tk = t * c.conv_k + @as(u32, @intCast(k));
            for (0..H) |h| {
                const coef = base[tk * H + h] + dyn[i * c.dynWidth() + tk * G + h / c.conv_group];
                out[i * H + h] += coef * src[h];
            }
        }
    }
}

/// Keys and values of folded context positions 0 .. n-1, for every layer.
pub const ContextCache = struct {
    allocator: std.mem.Allocator,
    c: Config,
    cap: u32,
    n: u32 = 0,
    /// [layers][cap][kvDim], keys normalized and rotated.
    keys: []f32,
    values: []f32,

    pub fn init(allocator: std.mem.Allocator, c: Config, cap: u32) !ContextCache {
        const len = @as(usize, c.layers) * cap * c.kvDim();
        const keys = try allocator.alloc(f32, len);
        errdefer allocator.free(keys);
        const values = try allocator.alloc(f32, len);
        return .{ .allocator = allocator, .c = c, .cap = cap, .keys = keys, .values = values };
    }

    pub fn deinit(self: *ContextCache) void {
        self.allocator.free(self.keys);
        self.allocator.free(self.values);
    }

    fn at(self: *const ContextCache, buf: []f32, layer: usize, pos: usize) []f32 {
        const kv = self.c.kvDim();
        return buf[(layer * self.cap + pos) * kv ..][0..kv];
    }

    /// Fold the next position's target features ([taps * hidden]: the captured
    /// layers' residual rows in tap order) into every layer's keys and values.
    pub fn fold(self: *ContextCache, w: Weights, feature: []const f32) !void {
        const c = self.c;
        if (self.n == self.cap) return error.ContextFull;
        std.debug.assert(feature.len == c.taps * c.hidden);
        const row = try self.allocator.alloc(f32, c.hidden);
        defer self.allocator.free(row);
        matvec(w.fc, feature, row);
        rmsNorm(row, w.hidden_norm, c.eps, row);
        for (w.layers, 0..) |L, l| {
            const k = self.at(self.keys, l, self.n);
            matvec(L.k, row, k);
            normRope(c, k, c.kv_heads, L.k_norm, self.n);
            matvec(L.v, row, self.at(self.values, l, self.n));
        }
        self.n += 1;
    }
};

/// Run a block seeded with `seed` at position `cache.n` over the cached
/// context (its last `window` positions, or all when `window` is 0). Writes
/// the drafter's normalized output rows to `y` ([block][hidden]).
pub fn block(allocator: std.mem.Allocator, w: Weights, target: Target, cache: *const ContextCache, seed: u32, window: u32, y: []f32) !void {
    const c = cache.c;
    const B = c.block;
    const H = c.hidden;
    const d = c.head_dim;
    const start = cache.n;
    const first: u32 = if (window == 0) 0 else start -| window;
    const n_keys = start - first + B;
    std.debug.assert(y.len == B * H and seed < c.vocab);

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const x = try arena.alloc(f32, B * H);
    const n = try arena.alloc(f32, B * H);
    const t = try arena.alloc(f32, B * H);
    const dyn = try arena.alloc(f32, B * c.dynWidth());
    const q = try arena.alloc(f32, B * c.qDim());
    const kb = try arena.alloc(f32, B * c.kvDim());
    const vb = try arena.alloc(f32, B * c.kvDim());
    const attn = try arena.alloc(f32, B * c.qDim());
    const scores = try arena.alloc(f32, n_keys);
    const gate = try arena.alloc(f32, c.ff);
    const up = try arena.alloc(f32, c.ff);

    for (0..B) |i| {
        const tok = if (i == 0) seed else c.mask_id;
        @memcpy(x[i * H ..][0..H], target.embd[tok * H ..][0..H]);
    }
    for (w.layers, 0..) |L, l| {
        for (0..B) |i| {
            rmsNorm(x[i * H ..][0..H], L.attn_norm, c.eps, n[i * H ..][0..H]);
            matvec(L.attn_proj, n[i * H ..][0..H], dyn[i * c.dynWidth() ..][0..c.dynWidth()]);
        }
        dynConv(c, n, dyn, L.attn_base, 0, t);
        for (0..B) |i| {
            const pos: u32 = start + @as(u32, @intCast(i));
            const row = t[i * H ..][0..H];
            matvec(L.q, row, q[i * c.qDim() ..][0..c.qDim()]);
            normRope(c, q[i * c.qDim() ..][0..c.qDim()], c.heads, L.q_norm, pos);
            matvec(L.k, row, kb[i * c.kvDim() ..][0..c.kvDim()]);
            normRope(c, kb[i * c.kvDim() ..][0..c.kvDim()], c.kv_heads, L.k_norm, pos);
            matvec(L.v, row, vb[i * c.kvDim() ..][0..c.kvDim()]);
        }
        // No mask: every block row sees the window and every block row.
        const per_kv = c.heads / c.kv_heads;
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
        for (0..B) |i| {
            for (0..c.heads) |hq| {
                const kh = hq / per_kv;
                const qh = q[i * c.qDim() + hq * d ..][0..d];
                var max: f32 = -std.math.inf(f32);
                for (scores, 0..) |*s, j| {
                    const key = if (j < start - first)
                        cache.at(cache.keys, l, first + j)[kh * d ..][0..d]
                    else
                        kb[(j - (start - first)) * c.kvDim() + kh * d ..][0..d];
                    var dot: f32 = 0;
                    for (qh, key) |a, b| dot += a * b;
                    s.* = dot * scale;
                    max = @max(max, s.*);
                }
                var sum: f32 = 0;
                for (scores) |*s| {
                    s.* = @exp(s.* - max);
                    sum += s.*;
                }
                const out = attn[i * c.qDim() + hq * d ..][0..d];
                @memset(out, 0);
                for (scores, 0..) |s, j| {
                    const val = if (j < start - first)
                        cache.at(cache.values, l, first + j)[kh * d ..][0..d]
                    else
                        vb[(j - (start - first)) * c.kvDim() + kh * d ..][0..d];
                    for (out, val) |*o, v| o.* += s / sum * v;
                }
            }
        }
        for (0..B) |i| matvec(L.o, attn[i * c.qDim() ..][0..c.qDim()], n[i * H ..][0..H]);
        dynConv(c, n, dyn, L.attn_base, 1, t);
        for (x, t) |*a, b| a.* += b;

        for (0..B) |i| {
            rmsNorm(x[i * H ..][0..H], L.ffn_norm, c.eps, n[i * H ..][0..H]);
            matvec(L.ffn_proj, n[i * H ..][0..H], dyn[i * c.dynWidth() ..][0..c.dynWidth()]);
        }
        dynConv(c, n, dyn, L.ffn_base, 0, t);
        for (0..B) |i| {
            matvec(L.gate, t[i * H ..][0..H], gate);
            matvec(L.up, t[i * H ..][0..H], up);
            for (gate, up) |*g, u| g.* = g.* / (1.0 + @exp(-g.*)) * u;
            matvec(L.down, gate, n[i * H ..][0..H]);
        }
        dynConv(c, n, dyn, L.ffn_base, 1, t);
        for (x, t) |*a, b| a.* += b;
    }
    for (0..B) |i| rmsNorm(x[i * H ..][0..H], w.out_norm, c.eps, y[i * H ..][0..H]);
}

/// The `ids.len` largest values of `logits`, largest first; ties go to the
/// lower id.
pub fn topK(logits: []const f32, ids: []u32, values: []f32) void {
    std.debug.assert(ids.len == values.len and ids.len <= logits.len);
    var n: usize = 0;
    for (logits, 0..) |v, tok| {
        if (n == ids.len and !(v > values[n - 1])) continue;
        var at = if (n < ids.len) n else n - 1;
        while (at > 0 and v > values[at - 1]) : (at -= 1) {
            ids[at] = ids[at - 1];
            values[at] = values[at - 1];
        }
        ids[at] = @intCast(tok);
        values[at] = v;
        if (n < ids.len) n += 1;
    }
}

/// The candidate selector's greedy path over block rows 1 .. block-1 of `y`,
/// from `seed`: per row, the top_k target logits, each scored as its logit
/// plus sum_r pred_cb[prev][r] * (hproj y)[r] * succ_cb[cand][r]. Writes
/// block - 1 drafts.
pub fn selectChain(allocator: std.mem.Allocator, c: Config, w: Weights, target: Target, y: []const f32, seed: u32, drafts: []u32) !void {
    const H = c.hidden;
    std.debug.assert(drafts.len == c.block - 1 and y.len == c.block * H);
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const logits = try arena.alloc(f32, c.vocab);
    const hp = try arena.alloc(f32, c.rank);
    const ids = try arena.alloc(u32, c.top_k);
    const vals = try arena.alloc(f32, c.top_k);
    var prev = seed;
    for (drafts, 1..) |*out, i| {
        const row = y[i * H ..][0..H];
        matvec(target.output, row, logits);
        topK(logits, ids, vals);
        matvec(w.hproj, row, hp);
        var best: f32 = -std.math.inf(f32);
        var pick: u32 = ids[0];
        for (ids, vals) |tok, v| {
            var s = v;
            for (0..c.rank) |r| s += w.pred_cb[prev * c.rank + r] * hp[r] * w.succ_cb[tok * c.rank + r];
            if (s > best) {
                best = s;
                pick = tok;
            }
        }
        out.* = pick;
        prev = pick;
    }
}

// ---- tests ------------------------------------------------------------------

const testing = std.testing;
const fixture = @embedFile("fixtures/dflash2/vectors.txt");

/// Test weights: xorshift32 seeded with the FNV-1a hash of `name`, each value
/// `(x >> 8) / 2^24 - 0.5` times `scale`, plus `offset` (as
/// scripts/dflash2_vectors.py makes them).
fn genValues(allocator: std.mem.Allocator, name: []const u8, n: usize, scale: f32, offset: f32) ![]f32 {
    var h: u32 = 0x811C9DC5;
    for (name) |b| h = (h ^ b) *% 0x01000193;
    var x: u32 = if (h == 0) 1 else h;
    const out = try allocator.alloc(f32, n);
    for (out) |*v| {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        v.* = offset + scale * (@as(f32, @floatFromInt(x >> 8)) / 16777216.0 - 0.5);
    }
    return out;
}

const TestModel = struct {
    arena: std.heap.ArenaAllocator,
    c: Config,
    w: Weights,
    target: Target,
    features: []f32,

    fn init(c: Config) !TestModel {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        errdefer arena.deinit();
        const a = arena.allocator();
        const H = c.hidden;
        const layers = try a.alloc(Layer, c.layers);
        for (layers, 0..) |*L, l| {
            var buf: [64]u8 = undefined;
            const p = struct {
                fn name(b: []u8, layer: usize, s: []const u8) []const u8 {
                    return std.fmt.bufPrint(b, "blk.{d}.{s}", .{ layer, s }) catch unreachable;
                }
            }.name;
            L.* = .{
                .attn_norm = try genValues(a, p(&buf, l, "attn_norm.weight"), H, 0.25, 1),
                .ffn_norm = try genValues(a, p(&buf, l, "ffn_norm.weight"), H, 0.25, 1),
                .q = try genValues(a, p(&buf, l, "attn_q.weight"), c.qDim() * H, 0.25, 0),
                .k = try genValues(a, p(&buf, l, "attn_k.weight"), c.kvDim() * H, 0.25, 0),
                .v = try genValues(a, p(&buf, l, "attn_v.weight"), c.kvDim() * H, 0.25, 0),
                .o = try genValues(a, p(&buf, l, "attn_output.weight"), H * c.qDim(), 0.25, 0),
                .q_norm = try genValues(a, p(&buf, l, "attn_q_norm.weight"), c.head_dim, 0.25, 1),
                .k_norm = try genValues(a, p(&buf, l, "attn_k_norm.weight"), c.head_dim, 0.25, 1),
                .gate = try genValues(a, p(&buf, l, "ffn_gate.weight"), c.ff * H, 0.25, 0),
                .up = try genValues(a, p(&buf, l, "ffn_up.weight"), c.ff * H, 0.25, 0),
                .down = try genValues(a, p(&buf, l, "ffn_down.weight"), H * c.ff, 0.25, 0),
                .attn_base = try genValues(a, p(&buf, l, "attn_conv.base"), 2 * c.conv_k * H, 0.5, 0),
                .ffn_base = try genValues(a, p(&buf, l, "ffn_conv.base"), 2 * c.conv_k * H, 0.5, 0),
                .attn_proj = try genValues(a, p(&buf, l, "attn_conv.proj.weight"), c.dynWidth() * H, 0.25, 0),
                .ffn_proj = try genValues(a, p(&buf, l, "ffn_conv.proj.weight"), c.dynWidth() * H, 0.25, 0),
            };
        }
        return .{
            .c = c,
            .w = .{
                .fc = try genValues(a, "dflash.fc.weight", H * c.taps * H, 0.125, 0),
                .hidden_norm = try genValues(a, "dflash.hidden_norm.weight", H, 0.25, 1),
                .out_norm = try genValues(a, "output_norm.weight", H, 0.25, 1),
                .hproj = try genValues(a, "dflash.selector.hproj.weight", c.rank * H, 0.25, 0),
                .pred_cb = try genValues(a, "dflash.selector.pred_cb", c.vocab * c.rank, 1, 0),
                .succ_cb = try genValues(a, "dflash.selector.succ_cb", c.vocab * c.rank, 1, 0),
                .layers = layers,
            },
            .target = .{
                .embd = try genValues(a, "token_embd.weight", c.vocab * H, 1, 0),
                .output = try genValues(a, "output.weight", c.vocab * H, 0.5, 0),
            },
            .features = try genValues(a, "features", 8 * c.taps * H, 2, 0),
            .arena = arena,
        };
    }

    fn deinit(self: *TestModel) void {
        self.arena.deinit();
    }
};

fn parseConfig(line: []const u8) !Config {
    var c: Config = .{};
    var tok = std.mem.tokenizeScalar(u8, line, ' ');
    _ = tok.next();
    while (tok.next()) |key| {
        const val = tok.next() orelse return error.BadFixture;
        const info = @typeInfo(Config).@"struct";
        inline for (info.field_names, info.field_types) |name, T| {
            if (std.mem.eql(u8, key, name)) {
                @field(c, name) = if (T == f32) try std.fmt.parseFloat(f32, val) else try std.fmt.parseInt(u32, val, 10);
            }
        }
    }
    return c;
}

fn expectFloats(expected_line: []const u8, skip: usize, got: []const f32, tol: f32) !void {
    var tok = std.mem.tokenizeScalar(u8, expected_line, ' ');
    for (0..skip) |_| _ = tok.next();
    for (got) |g| {
        const e = try std.fmt.parseFloat(f32, tok.next() orelse return error.BadFixture);
        if (!(@abs(g - e) <= tol * (1 + @abs(e)))) {
            std.debug.print("expected {d}, got {d}\n", .{ e, g });
            return error.TestExpectedApproxEqual;
        }
    }
}

test "the block forward and selector match the independent vectors" {
    var lines = std.mem.splitScalar(u8, fixture, '\n');
    const c = try parseConfig(lines.next().?);
    try testing.expectEqual(@as(u32, 32), c.hidden);
    var m = try TestModel.init(c);
    defer m.deinit();
    const H = c.hidden;
    const y = try testing.allocator.alloc(f32, c.block * H);
    defer testing.allocator.free(y);
    var cases: u32 = 0;
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "case ")) continue;
        var tok = std.mem.tokenizeScalar(u8, line, ' ');
        _ = tok.next();
        _ = tok.next();
        _ = tok.next();
        const seed = try std.fmt.parseInt(u32, tok.next().?, 10);
        _ = tok.next();
        const start = try std.fmt.parseInt(u32, tok.next().?, 10);
        _ = tok.next();
        const lo = try std.fmt.parseInt(u32, tok.next().?, 10);
        const hi = try std.fmt.parseInt(u32, tok.next().?, 10);
        try testing.expectEqual(start, hi);

        var cache = try ContextCache.init(testing.allocator, c, 16);
        defer cache.deinit();
        for (0..hi) |p| try cache.fold(m.w, m.features[p * c.taps * H ..][0 .. c.taps * H]);
        try block(testing.allocator, m.w, m.target, &cache, seed, if (lo == 0) 0 else hi - lo, y);

        for (0..c.block) |i| try expectFloats(lines.next().?, 2, y[i * H ..][0..H], 2e-4);
        const logits = try testing.allocator.alloc(f32, c.vocab);
        defer testing.allocator.free(logits);
        for (1..c.block) |i| {
            const top_line = lines.next().?;
            var t = std.mem.tokenizeScalar(u8, top_line, ' ');
            _ = t.next();
            _ = t.next();
            var ids: [16]u32 = undefined;
            var vals: [16]f32 = undefined;
            matvec(m.target.output, y[i * H ..][0..H], logits);
            topK(logits, ids[0..c.top_k], vals[0..c.top_k]);
            for (ids[0..c.top_k]) |id| try testing.expectEqual(try std.fmt.parseInt(u32, t.next().?, 10), id);
            try expectFloats(top_line, 3 + c.top_k, vals[0..c.top_k], 2e-4);
            var hp: [16]f32 = undefined;
            matvec(m.w.hproj, y[i * H ..][0..H], hp[0..c.rank]);
            try expectFloats(lines.next().?, 2, hp[0..c.rank], 2e-4);
        }
        var drafts: [15]u32 = undefined;
        try selectChain(testing.allocator, c, m.w, m.target, y, seed, drafts[0 .. c.block - 1]);
        var d = std.mem.tokenizeScalar(u8, lines.next().?, ' ');
        try testing.expectEqualStrings("drafts", d.next().?);
        for (drafts[0 .. c.block - 1]) |got| try testing.expectEqual(try std.fmt.parseInt(u32, d.next().?, 10), got);
        cases += 1;
    }
    try testing.expectEqual(@as(u32, 3), cases);
}

test "dynConv adds the base and group terms of the row and its predecessor" {
    // hidden 4, two groups of 2, two taps: hand-computed.
    const c: Config = .{ .hidden = 4, .conv_group = 2, .conv_k = 2 };
    const rows = [_]f32{ 1, 2, 3, 4, 10, 20, 30, 40 };
    // base[t][k][h]
    var base: [16]f32 = @splat(0);
    for (0..4) |h| {
        base[0 * 4 + h] = 1; // prepare, tap 0
        base[1 * 4 + h] = 0.5; // prepare, tap 1
    }
    // dyn[i][(t*K + k)*G + g]
    var dyn: [16]f32 = @splat(0);
    dyn[0 * 8 + 0 * 2 + 1] = 2; // row 0, prepare tap 0, group 1
    dyn[1 * 8 + 1 * 2 + 0] = -1; // row 1, prepare tap 1, group 0
    var out: [8]f32 = undefined;
    dynConv(c, &rows, &dyn, &base, 0, &out);
    // Row 0: (1 + dyn) * x0, no predecessor.
    try testing.expectEqualSlices(f32, &.{ 1, 2, 9, 12 }, out[0..4]);
    // Row 1: 1 * x1 + (0.5 + dyn) * x0, dyn -1 on group 0.
    try testing.expectEqualSlices(f32, &.{ 10 - 0.5, 20 - 1, 30 + 1.5, 40 + 2 }, out[4..8]);
    // The finish step reads base[1] and dyn[(K + k)*G + g]: all zero here.
    dynConv(c, &rows, &dyn, &base, 1, &out);
    try testing.expectEqualSlices(f32, &(@as([8]f32, @splat(0))), &out);
}

test "topK keeps the largest values, ties to the lower id" {
    const logits = [_]f32{ 0.5, 3, 1, 3, -2, 2 };
    var ids: [3]u32 = undefined;
    var vals: [3]f32 = undefined;
    topK(&logits, &ids, &vals);
    try testing.expectEqualSlices(u32, &.{ 1, 3, 5 }, &ids);
    try testing.expectEqualSlices(f32, &.{ 3, 3, 2 }, &vals);
}
