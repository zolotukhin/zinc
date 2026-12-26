//! Q8_0 to Q4_K requantization at load.
//! @section Model Format & Loading
//! For weights that cannot change the output only: a NextN block's experts
//! propose tokens that the model then verifies, and in its own experts' format
//! they share the expert cache's VRAM slots and kernels (loader_cuda.ExpertPool).

const std = @import("std");

/// Bytes of 256 weights: eight Q8_0 blocks, one Q4_K superblock.
pub const q8_0_bytes = 8 * 34;
pub const q4_k_bytes = 144;

const Block = @Vector(32, f32);

/// Requantize every 256 weights of `src` (Q8_0) into `dst` (Q4_K).
pub fn fromQ8_0(src: []const u8, dst: []u8) void {
    std.debug.assert(src.len % q8_0_bytes == 0 and dst.len == src.len / q8_0_bytes * q4_k_bytes);
    for (0..src.len / q8_0_bytes) |i| superblock(src[i * q8_0_bytes ..][0..q8_0_bytes], dst[i * q4_k_bytes ..][0..q4_k_bytes]);
}

fn superblock(src: *const [q8_0_bytes]u8, dst: *[q4_k_bytes]u8) void {
    var x: [8]Block = undefined;
    var scale: [8]f32 = undefined;
    var low: [8]f32 = undefined;
    for (&x, 0..) |*v, j| {
        const from = src[j * 34 ..][0..34];
        const q: @Vector(32, i8) = @bitCast(from[2..].*);
        v.* = @as(Block, @floatFromInt(q)) * splat(readF16(from[0..2]));
        scale[j], low[j] = fit(v.*);
    }
    // Each block's scale and low take 6 bits, in units shared by the eight.
    const d = writeF16(dst[0..2], std.mem.max(f32, &scale) / 63);
    const dmin = writeF16(dst[2..4], std.mem.max(f32, &low) / 63);
    const scales = dst[4..16];
    const nibbles = dst[16..];
    var l: [8]@Vector(32, u8) = undefined;
    for (x, &l, 0..) |v, *out, j| {
        const s = sixBits(scale[j], d);
        const m = sixBits(low[j], dmin);
        if (j < 4) {
            scales[j] = s;
            scales[j + 4] = m;
        } else {
            scales[j - 4] |= s >> 4 << 6;
            scales[j] |= m >> 4 << 6;
            scales[j + 4] = (s & 15) | m << 4;
        }
        const step = d * @as(f32, @floatFromInt(s));
        out.* = if (step == 0) @splat(0) else nearest((v + splat(dmin * @as(f32, @floatFromInt(m)))) / splat(step));
    }
    for (0..4) |k| nibbles[k * 32 ..][0..32].* = l[2 * k] | l[2 * k + 1] << @splat(4);
}

/// The scale and the low that bring `scale * l - low`, l in 0..15, closest to
/// 32 weights, as the reference GGUF quantizer picks them for Q4_K: several
/// scales round the weights, and a least-squares fit follows each. Large weights
/// count for more. Seven scales are within 0.3% of the error of its 21.
fn fit(x: Block) struct { f32, f32 } {
    @setFloatMode(.optimized);
    const w = splat(@sqrt(@reduce(.Add, x * x) / 32)) + @abs(x);
    const sum_w = @reduce(.Add, w);
    const sum_x = @reduce(.Add, w * x);
    const min = @min(@reduce(.Min, x), 0);
    const range = @reduce(.Max, x) - min;
    if (range <= 0) return .{ 0, -min };
    var best = std.math.inf(f32);
    var scale: f32 = range / 15;
    var low = min;
    for (0..7) |i| {
        const l: Block = @floatFromInt(nearest((x - splat(min)) * splat((14 + 0.3 * @as(f32, @floatFromInt(i))) / range)));
        const sum_l = @reduce(.Add, w * l);
        const sum_l2 = @reduce(.Add, w * l * l);
        const sum_xl = @reduce(.Add, w * l * x);
        const det = sum_w * sum_l2 - sum_l * sum_l;
        if (det <= 0) continue;
        var s = (sum_w * sum_xl - sum_x * sum_l) / det;
        var m = (sum_l2 * sum_x - sum_l * sum_xl) / det;
        if (m > 0) {
            m = 0;
            s = sum_xl / sum_l2;
        }
        const off = splat(s) * l + splat(m) - x;
        const err = @reduce(.Add, w * off * off);
        if (err < best) {
            best = err;
            scale = s;
            low = m;
        }
    }
    return .{ scale, -low };
}

fn splat(v: f32) Block {
    return @splat(v);
}

/// The nearest of 0..15 to each value.
fn nearest(v: Block) @Vector(32, u8) {
    return @intFromFloat(@min(@max(v, splat(0)), splat(15)) + splat(0.5));
}

fn sixBits(v: f32, unit: f32) u8 {
    return if (unit == 0) 0 else @intFromFloat(@min(63, v / unit + 0.5));
}

fn readF16(bytes: *const [2]u8) f32 {
    return @as(f16, @bitCast(std.mem.readInt(u16, bytes, .little)));
}

/// Write `v` and return the value it reads back as.
fn writeF16(bytes: *[2]u8, v: f32) f32 {
    std.mem.writeInt(u16, bytes, @bitCast(@as(f16, @floatCast(v))), .little);
    return readF16(bytes);
}

test "fromQ8_0 keeps the weights within a 4-bit step" {
    var rng = std.Random.DefaultPrng.init(1);
    const r = rng.random();
    var src: [4 * q8_0_bytes]u8 = undefined;
    var dst: [4 * q4_k_bytes]u8 = undefined;
    var x: [4 * 256]f32 = undefined;
    for (0..32) |b| {
        const block = src[b * 34 ..][0..34];
        // Bell-shaped as trained weights are, one block all zero, one never negative.
        const d = writeF16(block[0..2], if (b == 5) 0 else 0.0002 + 0.001 * r.float(f32));
        for (block[2..], x[b * 32 ..][0..32]) |*q, *v| {
            const n = std.math.clamp(r.floatNorm(f32) * 40, -127, 127);
            const i: i8 = @intFromFloat(if (b == 9) @abs(n) else n);
            q.* = @bitCast(i);
            v.* = d * @as(f32, @floatFromInt(i));
        }
    }
    fromQ8_0(&src, &dst);
    var err: f64 = 0;
    var sum: f64 = 0;
    for (x, 0..) |v, i| {
        // As kernels.cu zinc_q4k_deq16 reads them.
        const sb = dst[i / 256 * q4_k_bytes ..][0..q4_k_bytes];
        const j = i % 256 / 32;
        const sc = sb[4..16];
        const s = if (j < 4) sc[j] & 63 else (sc[j + 4] & 15) | sc[j - 4] >> 6 << 4;
        const m = if (j < 4) sc[j + 4] & 63 else sc[j + 4] >> 4 | sc[j] >> 6 << 4;
        const pair = sb[16 + j / 2 * 32 + i % 32];
        const l = if (j % 2 == 0) pair & 15 else pair >> 4;
        const got = readF16(sb[0..2]) * @as(f32, @floatFromInt(s)) * @as(f32, @floatFromInt(l)) - readF16(sb[2..4]) * @as(f32, @floatFromInt(m));
        if (i / 32 == 5) try std.testing.expect(@abs(got) < 1e-4);
        err += (got - v) * (got - v);
        sum += v * v;
    }
    // 4 bits over about 4 standard deviations: a step of 0.27 of one, and a
    // rounding error of 0.27 / sqrt(12) = 8%.
    try std.testing.expect(@sqrt(err / sum) < 0.09);
}
