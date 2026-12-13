//! FITQ routed experts on ROCm: a GGUF supplies every tensor but the routed
//! experts, and a FITQ file supplies those (the "hybrid" Qwen4 build).
//! @section Model Format & Loading
//!
//! FITQ stores each expert matrix rotated, as trellis code, so the experts
//! keep FITQ's lower error at the same size while the trunk stays on the
//! GGUF's kernels. Each layer becomes one device blob: a table of
//! `meta_words` u32 per expert (byte offsets into the blob, code, unit), then
//! the layer's input sign vector and every expert's parts, copied unchanged.
//! The kernels that read it are the `fitq_*` kernels in
//! src/shaders/cuda/kernels.cu, whose `FITQ_M_*` indices mirror `Meta`.
const std = @import("std");
const host_io = @import("host_io");
const fitq = @import("fitq.zig");
const shim = @import("../cuda/c.zig").shim;
const cuda_buffer = @import("../cuda/buffer.zig");

const log = std.log.scoped(.fitq_experts);

/// u32 words of one expert's entry in a layer blob's table.
pub const meta_words: u32 = 16;
/// Offset value of a sign part that the matrix does not have (rotation 1).
pub const no_signs: u32 = 0xffff_ffff;
const part_align: u64 = 64;

/// Word indices of an expert's table entry (`FITQ_M_*` in kernels.cu).
pub const Meta = struct {
    pub const gu_streams = 0;
    pub const gu_srow = 1;
    pub const gu_osign = 2;
    pub const gu_code = 3;
    pub const gu_unit = 4;
    pub const dn_streams = 5;
    pub const dn_srow = 6;
    pub const dn_osign = 7;
    pub const dn_isign = 8;
    pub const dn_code = 9;
    pub const dn_unit = 10;
};

/// The model dimensions the FITQ experts must match.
pub const Shape = struct {
    n_layers: u32,
    n_experts: u32,
    n_embd: u32,
    /// Routed-expert intermediate width.
    n_ff: u32,
};

/// One layer's device blob and the rotations its kernels take as push values.
pub const Layer = struct {
    buf: cuda_buffer.CudaBuffer,
    /// Byte offset of the gate/up input sign vector, or `no_signs`.
    gu_sign_off: u32,
    gu_rot_in: u32,
    gu_rot_out: u32,
    dn_rot_in: u32,
    dn_rot_out: u32,
};

const Rotations = struct { gu_in: u64, gu_out: u64, dn_in: u64, dn_out: u64, gu_sign: ?[]const u8 };

/// FITQ experts resident on the device, with the mapped file for CPU checks.
pub const Experts = struct {
    gpa: std.mem.Allocator,
    shape: Shape,
    arena: cuda_buffer.CudaBuffer,
    layers: []Layer,
    file: fitq.File,
    mmap_data: []align(std.heap.page_size_min) const u8,
    mmap_file: std.Io.File,
    /// Record-name prefix before the layer number, e.g. "model.language_model.layers.".
    prefix: []const u8,
    device_bytes: u64,

    /// Map a FITQ file, check that it has packed t4/t5/t6 experts for every
    /// layer in `shape`, and upload them.
    /// @param gpa Allocator for the parsed header and the layer table.
    /// @param ctx The ROCm context that owns the device blobs.
    /// @param path The .fitq file.
    /// @param shape The GGUF model's dimensions.
    pub fn load(gpa: std.mem.Allocator, ctx: ?*shim.CudaCtx, path: []const u8, shape: Shape) !Experts {
        // n_embd is the gate/up K of fitq_experts_grouped, whose 16 routes'
        // activations fill its LDS at K = 2048.
        if (shape.n_embd > 2048 or shape.n_embd % 128 != 0 or shape.n_ff > 1024 or shape.n_ff % 16 != 0) {
            log.err("FITQ experts need n_embd <= 2048 (a multiple of 128) and n_ff <= 1024 (a multiple of 16); the model has {d} and {d}", .{ shape.n_embd, shape.n_ff });
            return error.UnsupportedFitqExperts;
        }
        const file = try std.Io.Dir.cwd().openFile(host_io.io, path, .{});
        errdefer file.close(host_io.io);
        const size = (try file.stat(host_io.io)).size;
        const mmap_data = try std.posix.mmap(null, size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, file.handle, 0);
        errdefer std.posix.munmap(mmap_data);
        var diag: fitq.Diagnostic = .{};
        var parsed = fitq.File.parse(gpa, mmap_data, size, &diag) catch |err| {
            if (err == error.Refused) log.err("{s}: {s}", .{ path, diag.message() });
            return err;
        };
        errdefer parsed.deinit();

        const prefix = for ([_][]const u8{ "model.language_model.layers.", "model.layers." }) |p| {
            var name_buf: [128]u8 = undefined;
            if (parsed.get(recordName(&name_buf, p, 0, 0, "gate_up")) != null) break p;
        } else {
            log.err("{s} has no routed-expert records (looked for model.language_model.layers.0.mlp.experts.0.gate_up)", .{path});
            return error.UnsupportedFitqExperts;
        };

        // Pass 1: check every record and size each layer's blob.
        const layers = try gpa.alloc(Layer, shape.n_layers);
        errdefer gpa.free(layers);
        const sizes = try gpa.alloc(u64, shape.n_layers);
        defer gpa.free(sizes);
        var total: u64 = 0;
        var largest: u64 = 0;
        for (0..shape.n_layers) |L| {
            const rot = try checkLayer(&parsed, prefix, @intCast(L), shape);
            checkLayerValues(&parsed, mmap_data, prefix, @intCast(L), shape, &diag) catch |err| {
                if (err == error.Refused) log.err("{s}: {s}", .{ path, diag.message() });
                return err;
            };
            sizes[L] = try layerSize(&parsed, prefix, @intCast(L), shape, rot);
            layers[L] = .{
                .buf = .{ .handle = null, .size = 0 },
                .gu_sign_off = if (rot.gu_sign != null) @intCast(tableBytes(shape)) else no_signs,
                .gu_rot_in = @intCast(rot.gu_in),
                .gu_rot_out = @intCast(rot.gu_out),
                .dn_rot_in = @intCast(rot.dn_in),
                .dn_rot_out = @intCast(rot.dn_out),
            };
            total = std.mem.alignForward(u64, total, 256) + sizes[L];
            largest = @max(largest, sizes[L]);
        }

        const free_bytes = shim.cuda_free_memory(ctx);
        if (total > free_bytes) {
            log.err("FITQ experts need {d} MiB of VRAM, but only {d} MiB is free", .{ total >> 20, free_bytes >> 20 });
            return error.ModelDoesNotFit;
        }
        var arena = try cuda_buffer.createBuffer(ctx, @intCast(total));
        errdefer cuda_buffer.freeBuffer(&arena);
        var views: usize = 0;
        errdefer for (layers[0..views]) |*l| cuda_buffer.freeBuffer(&l.buf);

        // Pass 2: build each blob in pinned memory and copy it up.
        const staging = try cuda_buffer.allocHost(u8, @intCast(largest));
        defer cuda_buffer.freeHost(staging);
        var offset: u64 = 0;
        for (0..shape.n_layers) |L| {
            offset = std.mem.alignForward(u64, offset, 256);
            const blob = staging[0..@intCast(sizes[L])];
            fillLayer(&parsed, mmap_data, prefix, @intCast(L), shape, blob);
            layers[L].buf = try cuda_buffer.aliasBuffer(&arena, @intCast(offset), blob.len);
            views += 1;
            cuda_buffer.upload(ctx, &layers[L].buf, blob);
            offset += sizes[L];
        }
        log.info("FITQ experts: {d} layers x {d} experts, {d} MiB on the device, from {s}", .{ shape.n_layers, shape.n_experts, total >> 20, path });
        return .{
            .gpa = gpa,
            .shape = shape,
            .arena = arena,
            .layers = layers,
            .file = parsed,
            .mmap_data = mmap_data,
            .mmap_file = file,
            .prefix = prefix,
            .device_bytes = total,
        };
    }

    /// Free the device blobs, the header and the mapping.
    pub fn deinit(self: *Experts) void {
        for (self.layers) |*l| cuda_buffer.freeBuffer(&l.buf);
        cuda_buffer.freeBuffer(&self.arena);
        self.gpa.free(self.layers);
        self.file.deinit();
        std.posix.munmap(self.mmap_data);
        self.mmap_file.close(host_io.io);
        self.* = undefined;
    }

    /// CPU reference for one routed expert with 16-bit-free activations:
    /// out = W_down (silu(W_gate x) * (W_up x)), from the rotated weights in fp64.
    /// @param L Layer.
    /// @param expert Expert id.
    /// @param x Input, n_embd values.
    /// @param out Output, n_embd values.
    pub fn cpuExpert(self: *const Experts, L: u32, expert: u32, x: []const f32, out: []f32) !void {
        const s = self.shape;
        var name_buf: [128]u8 = undefined;
        const gu = self.file.get(recordName(&name_buf, self.prefix, L, expert, "gate_up")).?;
        const gu_y = try self.gpa.alloc(f64, 2 * s.n_ff);
        defer self.gpa.free(gu_y);
        try self.matvec(gu, x.len, x, gu_y);
        const act = try self.gpa.alloc(f32, s.n_ff);
        defer self.gpa.free(act);
        for (act, 0..) |*a, j| {
            const g = gu_y[j];
            a.* = @floatCast(g / (1.0 + @exp(-g)) * gu_y[s.n_ff + j]);
        }
        const dn = self.file.get(recordName(&name_buf, self.prefix, L, expert, "down")).?;
        const dn_y = try self.gpa.alloc(f64, s.n_embd);
        defer self.gpa.free(dn_y);
        try self.matvec(dn, act.len, act, dn_y);
        for (out, dn_y) |*o, v| o.* = @floatCast(v);
    }

    /// y = R_out^-1(W~ R_in(x)) for one packed record, in fp64.
    fn matvec(self: *const Experts, r: *const fitq.Record, K: usize, x: []const f32, y: []f64) !void {
        const N: usize = @intCast(r.rows());
        std.debug.assert(r.cols() == K and y.len == N);
        const xt = try self.gpa.alloc(f64, K);
        defer self.gpa.free(xt);
        const sign_in: ?[]const u8 = if (r.sign_in) |n| self.file.partBytes(self.mmap_data, self.file.get(n).?.bits.?) else null;
        for (xt, 0..) |*v, i| v.* = if (sign_in != null and fitq.signSet(sign_in.?, i)) -@as(f64, x[i]) else x[i];
        fwht(xt, @intCast(r.rot_in));
        const w = try self.gpa.alloc(f32, N * K);
        defer self.gpa.free(w);
        fitq.decodeRotated(&self.file, r, self.mmap_data, w);
        for (y, 0..) |*o, row| {
            var acc: f64 = 0;
            for (w[row * K ..][0..K], xt) |wv, xv| acc += @as(f64, wv) * xv;
            o.* = acc;
        }
        fwht(y, @intCast(r.rot_out));
        if (r.out_signs) |p| {
            const bits = self.file.partBytes(self.mmap_data, p);
            for (y, 0..) |*v, i| {
                if (fitq.signSet(bits, i)) v.* = -v.*;
            }
        }
    }
};

/// Orthonormal had_b over each b-block of v.
fn fwht(v: []f64, b: usize) void {
    if (b <= 1) return;
    var base: usize = 0;
    while (base < v.len) : (base += b) {
        var h: usize = 1;
        while (h < b) : (h *= 2) {
            var j: usize = 0;
            while (j < b) : (j += 2 * h) {
                for (base + j..base + j + h) |i| {
                    const a = v[i];
                    const c = v[i + h];
                    v[i] = a + c;
                    v[i + h] = a - c;
                }
            }
        }
    }
    const inv = 1.0 / @sqrt(@as(f64, @floatFromInt(b)));
    for (v) |*x| x.* *= inv;
}

fn recordName(buf: []u8, prefix: []const u8, L: u32, expert: u32, which: []const u8) []const u8 {
    return std.fmt.bufPrint(buf, "{s}{d}.mlp.experts.{d}.{s}", .{ prefix, L, expert, which }) catch unreachable;
}

fn tableBytes(shape: Shape) u64 {
    return std.mem.alignForward(u64, @as(u64, shape.n_experts) * meta_words * 4, part_align);
}

const Which = enum { gate_up, down };

fn record(file: *const fitq.File, prefix: []const u8, L: u32, expert: u32, which: Which, shape: Shape) !*const fitq.Record {
    var buf: [128]u8 = undefined;
    const name = recordName(&buf, prefix, L, expert, @tagName(which));
    const r = file.get(name) orelse {
        log.err("FITQ file has no record {s}", .{name});
        return error.UnsupportedFitqExperts;
    };
    const rows: u64 = if (which == .gate_up) 2 * shape.n_ff else shape.n_embd;
    const cols: u64 = if (which == .gate_up) shape.n_embd else shape.n_ff;
    const code_ok = if (r.code) |c| c == .t4 or c == .t5 or c == .t6 else false;
    if (r.unknown != null or r.kind != .@"packed" or !code_ok or r.shape.len != 2 or r.rows() != rows or r.cols() != cols) {
        log.err("FITQ record {s}: need a packed t4/t5/t6 matrix of shape [{d}, {d}]", .{ name, rows, cols });
        return error.UnsupportedFitqExperts;
    }
    if (r.rot_out > 128 or (which == .gate_up and r.rot_out > shape.n_ff)) {
        log.err("FITQ record {s}: output rotation {d} is above 128", .{ name, r.rot_out });
        return error.UnsupportedFitqExperts;
    }
    return r;
}

/// The kernels take one rotation per role and layer, and quantize the gate/up
/// input once per layer: every expert must share them.
fn checkLayer(file: *const fitq.File, prefix: []const u8, L: u32, shape: Shape) !Rotations {
    const gu0 = try record(file, prefix, L, 0, .gate_up, shape);
    const dn0 = try record(file, prefix, L, 0, .down, shape);
    const rot: Rotations = .{ .gu_in = gu0.rot_in, .gu_out = gu0.rot_out, .dn_in = dn0.rot_in, .dn_out = dn0.rot_out, .gu_sign = gu0.sign_in };
    for (0..shape.n_experts) |e| {
        const gu = try record(file, prefix, L, @intCast(e), .gate_up, shape);
        const dn = try record(file, prefix, L, @intCast(e), .down, shape);
        const same_sign = if (gu.sign_in) |a| (if (rot.gu_sign) |b| std.mem.eql(u8, a, b) else false) else rot.gu_sign == null;
        if (gu.rot_in != rot.gu_in or gu.rot_out != rot.gu_out or dn.rot_in != rot.dn_in or dn.rot_out != rot.dn_out or !same_sign) {
            log.err("FITQ layer {d} expert {d}: its rotations or gate/up input signs differ from expert 0's", .{ L, e });
            return error.UnsupportedFitqExperts;
        }
    }
    return rot;
}

/// The format's value checks on layer L's expert records: finite, non-zero
/// row scales and clear unused sign bits. The kernels would turn a bad scale
/// into NaN or skewed logits instead of an error.
fn checkLayerValues(file: *const fitq.File, bytes: []const u8, prefix: []const u8, L: u32, shape: Shape, diag: *fitq.Diagnostic) !void {
    for (0..shape.n_experts) |e| {
        const parts = ExpertParts.get(file, prefix, L, @intCast(e), shape);
        try file.checkValues(parts.gu, bytes, diag);
        try file.checkValues(parts.dn, bytes, diag);
        if (parts.dn.sign_in) |n| try file.checkValues(file.get(n).?, bytes, diag);
    }
}

const ExpertParts = struct {
    gu: *const fitq.Record,
    dn: *const fitq.Record,
    dn_sign: ?fitq.Part,

    fn get(file: *const fitq.File, prefix: []const u8, L: u32, expert: u32, shape: Shape) ExpertParts {
        const gu = record(file, prefix, L, expert, .gate_up, shape) catch unreachable;
        const dn = record(file, prefix, L, expert, .down, shape) catch unreachable;
        return .{ .gu = gu, .dn = dn, .dn_sign = if (dn.sign_in) |n| file.get(n).?.bits.? else null };
    }

    /// The parts in blob order; null entries are absent signs.
    fn list(self: ExpertParts) [7]?fitq.Part {
        return .{ self.gu.streams.?, self.gu.s_row.?, self.gu.out_signs, self.dn.streams.?, self.dn.s_row.?, self.dn.out_signs, self.dn_sign };
    }
};

fn layerSize(file: *const fitq.File, prefix: []const u8, L: u32, shape: Shape, rot: Rotations) !u64 {
    var size = tableBytes(shape);
    if (rot.gu_sign) |n| size += std.mem.alignForward(u64, file.get(n).?.bits.?.nbytes, part_align);
    for (0..shape.n_experts) |e| {
        const parts = ExpertParts.get(file, prefix, L, @intCast(e), shape);
        for (parts.list()) |p| {
            if (p) |part| size += std.mem.alignForward(u64, part.nbytes, part_align);
        }
    }
    if (size > std.math.maxInt(u32)) return error.UnsupportedFitqExperts;
    return size;
}

fn fillLayer(file: *const fitq.File, bytes: []const u8, prefix: []const u8, L: u32, shape: Shape, blob: []u8) void {
    @memset(blob, 0);
    const table = std.mem.bytesAsSlice(u32, blob[0..@intCast(@as(u64, shape.n_experts) * meta_words * 4)]);
    var off: u64 = tableBytes(shape);
    const gu0 = ExpertParts.get(file, prefix, L, 0, shape).gu;
    if (gu0.sign_in) |n| off = put(file, bytes, blob, off, file.get(n).?.bits.?);
    for (0..shape.n_experts) |e| {
        const parts = ExpertParts.get(file, prefix, L, @intCast(e), shape);
        const m = table[e * meta_words ..][0..meta_words];
        @memset(m, 0);
        const slots = [_]usize{ Meta.gu_streams, Meta.gu_srow, Meta.gu_osign, Meta.dn_streams, Meta.dn_srow, Meta.dn_osign, Meta.dn_isign };
        for (parts.list(), slots) |p, slot| {
            if (p) |part| {
                m[slot] = @intCast(off);
                off = put(file, bytes, blob, off, part);
            } else m[slot] = no_signs;
        }
        m[Meta.gu_code] = @backingInt(parts.gu.code.?);
        m[Meta.gu_unit] = @bitCast(parts.gu.unit);
        m[Meta.dn_code] = @backingInt(parts.dn.code.?);
        m[Meta.dn_unit] = @bitCast(parts.dn.unit);
    }
    std.debug.assert(off == blob.len);
}

fn put(file: *const fitq.File, bytes: []const u8, blob: []u8, off: u64, part: fitq.Part) u64 {
    const src = file.partBytes(bytes, part);
    @memcpy(blob[@intCast(off)..][0..src.len], src);
    return std.mem.alignForward(u64, off + src.len, part_align);
}

test "the kernels' code numbers are the reader's enum values" {
    try std.testing.expectEqual(@as(u32, 4), @backingInt(fitq.CodeType.t4));
    try std.testing.expectEqual(@as(u32, 5), @backingInt(fitq.CodeType.t5));
    try std.testing.expectEqual(@as(u32, 6), @backingInt(fitq.CodeType.t6));
}

test "fwht is orthonormal per block" {
    var v = [_]f64{ 1, 0, 0, 0, 0, 2, 0, 0 };
    fwht(&v, 4);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), v[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), v[3], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), v[4], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, -1.0), v[5], 1e-12);
}
