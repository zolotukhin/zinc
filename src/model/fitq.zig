//! Read FITQ weight files: container, header records, integrity checks and exact CPU decoding.
//! @section Model Format & Loading
//!
//! FITQ (Morrowmake, https://github.com/Morrowmake/fitq) stores a model's
//! matrices in a Hadamard-rotated basis, as trellis codes (`t2` ... `t6`) or
//! as 8-bit bytes, with one fp16 scale per row. This module implements the
//! FITQ 1.0 specification (`FORMAT.md`, container version 1, `meta.snapshot`
//! "1.0"):
//!
//! - `File.parse` reads the header and applies every refusal of §11.1 that
//!   needs only the header: container, canonical-header integrity
//!   (`meta.signature`, `meta.weights_sha256`), record keys, part layout,
//!   shapes, rotations and sign-vector references.
//! - `File.verifyPayload` applies the refusals that need the payload: zero gap
//!   bytes, `meta.tensor_sha256`, row scales, unused sign bits, `packedrow`
//!   pad bits and `BOOL` bytes.
//! - The decode functions reproduce the reference values bit for bit: stored
//!   codes (§6), rotated weights (§6.7), table rows (§5.3, §5.6), exact tensors
//!   (§5.4) and original-basis weights (§7.4, computed in fp64).
//!
//! Nothing here touches a GPU; engines build their kernels' inputs from it.
const std = @import("std");

/// Bytes before the header: magic, container version and header length.
pub const prefix_len: u64 = 16;
/// Every part, and the payload itself, starts on this boundary.
pub const alignment: u64 = 64;
/// The only container version the 1.x series uses.
pub const container_version: u32 = 1;
const magic = "FITQ";
const signature_key = "\"signature\":\"";

// ---------------------------------------------------------------------------
// Code types (§6)
// ---------------------------------------------------------------------------

/// The seven FITQ trellis code types; every one decodes 4 values per step.
pub const CodeType = enum {
    t2,
    t2p5,
    t3,
    t3p5,
    t4,
    t5,
    t6,

    /// Look a code type up by its case-sensitive name.
    /// @param name The `code` string of a tensor record.
    /// @returns The code type, or null for a name FITQ 1.0 does not define.
    pub fn fromName(name: []const u8) ?CodeType {
        return std.meta.stringToEnum(CodeType, name);
    }

    /// Return the constants of the code type (§6.1 table).
    pub fn params(self: CodeType) CodeParams {
        return code_params[@backingInt(self)];
    }
};

/// Every code type, in specification order.
pub const all_code_types = [_]CodeType{ .t2, .t2p5, .t3, .t3p5, .t4, .t5, .t6 };

/// Constants of one code type (§6.1, §6.2, §6.3).
pub const CodeParams = struct {
    /// State window width in bits.
    L: u32,
    /// Stream bits per 4-value step.
    kS: u32,
    /// u32 words per 256-value tile.
    W: u32,
    /// Centre c times 256 (an integer for every code type).
    centre256: i32,
    /// Coarse bits per step for split-trellis codes; 0 for the monolithic `SyAv` codes.
    kS_c: u32,
    /// Uncoded fine bits per value for split-trellis codes; 0 for `SyAv`.
    f_bits: u32,
    /// Split-trellis coarse kernel: true = Q2 (one multiply), false = Q3.
    q2: bool,
    sc: u32,
    delta: u32,

    /// Return the centre c as fp32 (exact: c256 / 256).
    pub fn centre(self: CodeParams) f32 {
        return @as(f32, @floatFromInt(self.centre256)) / 256.0;
    }

    /// Return whether the code type uses one monolithic stream (§6.2).
    pub fn monolithic(self: CodeParams) bool {
        return self.f_bits == 0;
    }

    /// Return the u32 words a ring of `nvals` values occupies.
    /// @param nvals Values in the ring, a positive multiple of 32.
    pub fn ringWords(self: CodeParams, nvals: u32) u32 {
        return (nvals / 4 * self.kS + 31) / 32;
    }
};

const code_params = [_]CodeParams{
    .{ .L = 32, .kS = 8, .W = 16, .centre256 = 32347, .kS_c = 0, .f_bits = 0, .q2 = false, .sc = 0, .delta = 0 },
    .{ .L = 32, .kS = 10, .W = 20, .centre256 = 32347, .kS_c = 0, .f_bits = 0, .q2 = false, .sc = 0, .delta = 0 },
    .{ .L = 32, .kS = 12, .W = 24, .centre256 = 32347, .kS_c = 0, .f_bits = 0, .q2 = false, .sc = 0, .delta = 0 },
    .{ .L = 24, .kS = 14, .W = 28, .centre256 = 5376, .kS_c = 6, .f_bits = 2, .q2 = true, .sc = 1, .delta = 4 },
    .{ .L = 32, .kS = 16, .W = 32, .centre256 = 7296, .kS_c = 8, .f_bits = 2, .q2 = false, .sc = 1, .delta = 4 },
    .{ .L = 32, .kS = 20, .W = 40, .centre256 = 29312, .kS_c = 8, .f_bits = 3, .q2 = false, .sc = 4, .delta = 7 },
    .{ .L = 32, .kS = 24, .W = 48, .centre256 = 28800, .kS_c = 8, .f_bits = 4, .q2 = false, .sc = 4, .delta = 3 },
};

const syav_k = [4]u32{ 0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED };
const split_k0 = [4]u32{ 0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423 };
const split_k1 = [4]u32{ 0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37 };

fn streamBit(w: []const u32, bits: u64, x: i64) u32 {
    const xm: u64 = @intCast(@mod(x, @as(i64, @intCast(bits))));
    return (w[@intCast(xm >> 5)] >> @intCast(31 - (xm & 31))) & 1;
}

/// The L-bit window ending just before stream bit `end`, oldest bit most significant (§6.1).
fn window(w: []const u32, bits: u64, end: u64, L: u32) u32 {
    const start = (end + bits - L) % bits;
    if (start + L <= bits) {
        const wi: usize = @intCast(start >> 5);
        const off: u6 = @intCast(start & 31);
        const hi: u64 = w[wi];
        const lo: u64 = if (@as(u32, off) + L > 32) w[wi + 1] else 0;
        return @truncate(((hi << 32) | lo) << off >> @intCast(64 - L));
    }
    var s: u32 = 0;
    const e: i64 = @intCast(end);
    var i: u32 = 0;
    while (i < L) : (i += 1) s = (s << 1) | streamBit(w, bits, e - L + i);
    return s;
}

fn syavWord(x: u32, t: u32) u32 {
    const r1 = x *% syav_k[t & 3];
    return (r1 & 0x87878787) *% 0x11 +% r1;
}

fn coarseWord(x: u32, t: u32, q2: bool) u32 {
    const a = x *% split_k0[t & 3];
    const c = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F);
    if (q2) return c;
    const b = x *% split_k1[t & 3];
    return c + (b & 0x0F0F0F0F);
}

fn fineWord(wf: []const u32, t: u32, f_bits: u32) u32 {
    switch (f_bits) {
        2 => return (wf[t >> 2] >> @intCast(2 * (t & 3))) & 0x03030303,
        3 => {
            const g = (t >> 3) * 3;
            return switch (t & 7) {
                0 => wf[g] & 0x07070707,
                1 => (wf[g] >> 3) & 0x07070707,
                2 => wf[g + 1] & 0x07070707,
                3 => (wf[g + 1] >> 3) & 0x07070707,
                4 => wf[g + 2] & 0x07070707,
                5 => (wf[g + 2] >> 3) & 0x07070707,
                6 => ((wf[g] >> 6) & 0x03030303) | ((wf[g + 1] >> 4) & 0x04040404),
                else => ((wf[g + 1] >> 7) & 0x01010101) | ((wf[g + 2] >> 5) & 0x06060606),
            };
        },
        4 => {
            const u = wf[t >> 1];
            return if (t & 1 != 0) (u >> 4) & 0x0F0F0F0F else u & 0x0F0F0F0F;
        },
        else => unreachable,
    }
}

/// Decode one ring of stored codes into its unsigned 8-bit values (§6.1-§6.3).
/// @param code The ring's code type.
/// @param w The ring's words; at least `code.params().ringWords(nvals)` of them.
/// @param nvals Values in the ring: 256 for a tile, a positive multiple of 32 for a `packedrow` tail.
/// @param q Output, `nvals` values in ring order (value 4t+v is byte v of step t).
pub fn decodeRing(code: CodeType, w: []const u32, nvals: u32, q: []u8) void {
    const p = code.params();
    std.debug.assert(nvals > 0 and nvals % 32 == 0 and q.len >= nvals and w.len >= p.ringWords(nvals));
    const n_steps = nvals / 4;
    if (p.monolithic()) {
        const bits: u64 = @as(u64, n_steps) * p.kS;
        var t: u32 = 0;
        while (t < n_steps) : (t += 1) {
            const r = syavWord(window(w, bits, @as(u64, t + 1) * p.kS, p.L), t);
            std.mem.writeInt(u32, q[4 * t ..][0..4], r, .little);
        }
        return;
    }
    const bits_c: u64 = @as(u64, n_steps) * p.kS_c;
    const words_c: usize = @intCast((bits_c + 31) / 32);
    const wf = w[words_c..];
    var t: u32 = 0;
    while (t < n_steps) : (t += 1) {
        const x = window(w, bits_c, @as(u64, t + 1) * p.kS_c, p.L);
        const r = p.sc *% coarseWord(x, t, p.q2) +% p.delta *% fineWord(wf, t, p.f_bits);
        std.mem.writeInt(u32, q[4 * t ..][0..4], r, .little);
    }
}

/// Check a ring's pad bits (§5.6, §6.3): the unused low bits of the last
/// monolithic or coarse word must be zero.
/// @returns true when `nvals` is a positive multiple of 32 and every pad bit is zero.
pub fn padBitsZero(code: CodeType, w: []const u32, nvals: u32) bool {
    if (nvals == 0 or nvals % 32 != 0) return false;
    const p = code.params();
    const n_steps: u64 = nvals / 4;
    const bits: u64 = if (p.monolithic()) n_steps * p.kS else n_steps * p.kS_c;
    const words = (bits + 31) / 32;
    const pad: u6 = @intCast(32 * words - bits);
    if (pad == 0) return true;
    return w[@intCast(words - 1)] & ((@as(u32, 1) << @intCast(pad)) - 1) == 0;
}

/// Rotated-basis weight of one stored value (§6.7): ((q - c) * unit) * s_row in fp32.
/// @param code The record's code type.
/// @param q The decoded value.
/// @param unit The record's `unit`.
/// @param s_row The row scale, already converted from fp16.
pub fn rotatedValue(code: CodeType, q: u8, unit: f32, s_row: f32) f32 {
    return ((@as(f32, @floatFromInt(q)) - code.params().centre()) * unit) * s_row;
}

/// Convert fp16 bits to fp32 exactly, subnormals included.
pub fn f16ToF32(bits: u16) f32 {
    return @floatCast(@as(f16, @bitCast(bits)));
}

// ---------------------------------------------------------------------------
// Records (§4.3, §5)
// ---------------------------------------------------------------------------

/// How a tensor is stored (§5).
pub const Kind = enum { @"packed", plain8, int8row, packedrow, exact, signs };

/// Source dtypes of `exact` tensors (§5.4), named as safetensors names them.
pub const Dtype = enum {
    BOOL,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F16,
    BF16,
    F32,
    F64,
    F8_E4M3,
    F8_E5M2,

    /// Return the size of one element in bytes.
    pub fn itemSize(self: Dtype) u64 {
        return switch (self) {
            .BOOL, .U8, .I8, .F8_E4M3, .F8_E5M2 => 1,
            .U16, .I16, .F16, .BF16 => 2,
            .U32, .I32, .F32 => 4,
            .U64, .I64, .F64 => 8,
        };
    }
};

/// One byte range of the payload, offset counted from the payload start (§3.3).
pub const Part = struct {
    offset: u64,
    nbytes: u64,
};

/// One tensor record of the header (§4.3) with its kind's keys.
pub const Record = struct {
    name: []const u8,
    kind: Kind,
    /// Why this reader cannot use the record (unknown kind, code, dtype, key
    /// or part), or null for a record it knows (§11.1).
    unknown: ?[]const u8 = null,
    layer: i64,
    role: []const u8,
    shape: []const u64,
    /// Every part, sorted by part name; the named fields below point into it.
    parts: []const NamedPart,
    streams: ?Part = null,
    s_row: ?Part = null,
    out_signs: ?Part = null,
    bytes: ?Part = null,
    scale: ?Part = null,
    data: ?Part = null,
    bits: ?Part = null,
    code: ?CodeType = null,
    unit: f32 = 0,
    rot_in: u64 = 1,
    rot_out: u64 = 1,
    sign_in: ?[]const u8 = null,
    dtype: ?Dtype = null,
    n: u64 = 0,
    block: u64 = 0,

    /// Return the number of rows (`shape[0]`) of a matrix or table record.
    pub fn rows(self: *const Record) u64 {
        return self.shape[0];
    }

    /// Return the number of columns (`shape[1]`) of a matrix or table record.
    pub fn cols(self: *const Record) u64 {
        return self.shape[1];
    }

    /// Return the number of elements of the record's logical shape.
    pub fn elements(self: *const Record) u64 {
        var n: u64 = 1;
        for (self.shape) |d| n *= d;
        return n;
    }
};

/// A part with its name, as listed in a record's `parts` object.
pub const NamedPart = struct {
    name: []const u8,
    part: Part,
};

/// The model's own part names (`meta.names`, §4.2.3).
pub const Names = struct {
    layers: []const u8,
    experts: []const u8,
    embedding: []const u8,
    head: []const u8,
};

/// A record the reader skipped, with the reason (§11.1 asks a reader to say which).
pub const Skipped = struct {
    name: []const u8,
    reason: []const u8,
};

/// Why a file or record was refused: names the field and the reason (§11.1).
pub const Diagnostic = struct {
    buf: [320]u8 = undefined,
    len: usize = 0,

    /// Return the refusal message.
    pub fn message(self: *const Diagnostic) []const u8 {
        return self.buf[0..self.len];
    }
};

/// Errors of this module: `Refused` carries its reason in the `Diagnostic`.
pub const Error = error{ Refused, OutOfMemory };

fn refuse(diag: ?*Diagnostic, comptime fmt: []const u8, args: anytype) Error {
    if (diag) |d| {
        const s = std.fmt.bufPrint(&d.buf, fmt, args) catch blk: {
            const ellipsis = "...";
            @memcpy(d.buf[d.buf.len - ellipsis.len ..], ellipsis);
            break :blk d.buf[0..];
        };
        d.len = s.len;
    }
    return error.Refused;
}

fn isPow2(x: u64) bool {
    return x != 0 and (x & (x - 1)) == 0;
}

/// Round up to the part alignment; null when that overflows u64.
fn alignUp(x: u64) ?u64 {
    const y = std.math.add(u64, x, alignment - 1) catch return null;
    return y / alignment * alignment;
}

fn ceilDiv(a: u64, b: u64) u64 {
    return a / b + @intFromBool(a % b != 0);
}

fn mulChecked(a: u64, b: u64) ?u64 {
    return std.math.mul(u64, a, b) catch null;
}

// ---------------------------------------------------------------------------
// Header text spans (§4.2.1 hashes cover header text exactly as stored)
// ---------------------------------------------------------------------------

const Span = struct { start: usize, end: usize };

fn skipWs(t: []const u8, i: usize) usize {
    var j = i;
    while (j < t.len and (t[j] == ' ' or t[j] == '\t' or t[j] == '\n' or t[j] == '\r')) j += 1;
    return j;
}

fn skipString(t: []const u8, i: usize) ?usize {
    if (i >= t.len or t[i] != '"') return null;
    var j = i + 1;
    while (j < t.len) : (j += 1) {
        if (t[j] == '\\') {
            j += 1;
        } else if (t[j] == '"') {
            return j + 1;
        }
    }
    return null;
}

fn skipValue(t: []const u8, i: usize) ?usize {
    if (i >= t.len) return null;
    switch (t[i]) {
        '"' => return skipString(t, i),
        '{', '[' => {
            var depth: usize = 0;
            var j = i;
            while (j < t.len) {
                switch (t[j]) {
                    '"' => {
                        j = skipString(t, j) orelse return null;
                        continue;
                    },
                    '{', '[' => depth += 1,
                    '}', ']' => {
                        depth -= 1;
                        if (depth == 0) return j + 1;
                    },
                    else => {},
                }
                j += 1;
            }
            return null;
        },
        else => {
            var j = i;
            while (j < t.len and t[j] != ',' and t[j] != '}' and t[j] != ']' and t[j] != ' ' and
                t[j] != '\n' and t[j] != '\r' and t[j] != '\t') j += 1;
            return j;
        },
    }
}

/// Span of the value of member `key` of the object starting at `obj` (keys compared as raw text).
fn memberSpan(t: []const u8, obj: usize, key: []const u8) ?Span {
    var i = skipWs(t, obj);
    if (i >= t.len or t[i] != '{') return null;
    i = skipWs(t, i + 1);
    while (i < t.len and t[i] != '}') {
        const key_end = skipString(t, i) orelse return null;
        const raw_key = t[i + 1 .. key_end - 1];
        i = skipWs(t, key_end);
        if (i >= t.len or t[i] != ':') return null;
        const vstart = skipWs(t, i + 1);
        const vend = skipValue(t, vstart) orelse return null;
        if (std.mem.eql(u8, raw_key, key)) return .{ .start = vstart, .end = vend };
        i = skipWs(t, vend);
        if (i < t.len and t[i] == ',') i = skipWs(t, i + 1);
    }
    return null;
}

fn parseHex32(s: []const u8) ?[32]u8 {
    if (s.len != 64) return null;
    for (s) |c| if (!((c >= '0' and c <= '9') or (c >= 'a' and c <= 'f'))) return null;
    var out: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&out, s) catch return null;
    return out;
}

// ---------------------------------------------------------------------------
// JSON field access with the type rules of §11.1
// ---------------------------------------------------------------------------

fn jsonInt(v: std.json.Value) ?i64 {
    return switch (v) {
        .integer => |x| x,
        else => null,
    };
}

fn jsonUint(v: std.json.Value) ?u64 {
    const x = jsonInt(v) orelse return null;
    return if (x < 0) null else @intCast(x);
}

fn jsonReal(v: std.json.Value) ?f64 {
    return switch (v) {
        .float => |x| x,
        else => null,
    };
}

fn jsonStr(v: std.json.Value) ?[]const u8 {
    return switch (v) {
        .string => |s| s,
        else => null,
    };
}

// ---------------------------------------------------------------------------
// File
// ---------------------------------------------------------------------------

/// A parsed FITQ header with its tensor records; owns all of its memory.
pub const File = struct {
    arena: *std.heap.ArenaAllocator,
    /// Header length H (§3.1); the payload starts at 16 + H.
    header_len: u64,
    payload_offset: u64,
    file_size: u64,
    names: Names,
    /// Records sorted by name (the payload order of §3.3).
    records: []Record,
    index: std.StringHashMapUnmanaged(u32),
    /// `meta.tensor_sha256`, decoded, parallel to `records`.
    tensor_sha256: [][32]u8,
    weights_sha256: [32]u8,
    /// The parsed `meta` object (provenance, `model.config`, `drafter`, ...).
    meta: std.json.Value,
    /// Records this reader does not know, with the reason (§11.1).
    skipped: []const Skipped,

    /// Parse and check a FITQ header (every §11.1 refusal that needs no payload bytes).
    /// @param gpa Allocator for the returned file's arena.
    /// @param head The first bytes of the file: at least 16, and the whole header once its length is known.
    /// @param file_size The file's size in bytes.
    /// @param diag Optional; receives the refusal reason.
    /// @returns The parsed file, or error.Refused (with `diag` set) or error.NeedMoreBytes-style refusal when `head` is short.
    pub fn parse(gpa: std.mem.Allocator, head: []const u8, file_size: u64, diag: ?*Diagnostic) Error!File {
        const arena = try gpa.create(std.heap.ArenaAllocator);
        arena.* = std.heap.ArenaAllocator.init(gpa);
        errdefer {
            arena.deinit();
            gpa.destroy(arena);
        }
        const a = arena.allocator();

        if (head.len < prefix_len or file_size < prefix_len) return refuse(diag, "container: shorter than the 16-byte prefix", .{});
        if (!std.mem.eql(u8, head[0..4], magic)) return refuse(diag, "container: wrong magic", .{});
        const version = std.mem.readInt(u32, head[4..8], .little);
        if (version != container_version) return refuse(diag, "container: version {d}, expected 1", .{version});
        const h = std.mem.readInt(u64, head[8..16], .little);
        if (h > file_size - prefix_len or (prefix_len + h) % alignment != 0)
            return refuse(diag, "container: header length {d} breaks the layout of section 3.1", .{h});
        if (head.len < prefix_len + h) return refuse(diag, "container: {d} header bytes needed, {d} given", .{ prefix_len + h, head.len });
        const raw = head[prefix_len..][0..@intCast(h)];
        var text_len: usize = raw.len;
        while (text_len > 0 and raw[text_len - 1] == ' ') text_len -= 1;
        const text = raw[0..text_len];
        if (text_len == 0 or text[text_len - 1] != '}') return refuse(diag, "header: JSON text does not end with '}}'", .{});
        // text_len is the length of bytes in memory, so the sum cannot overflow.
        if (alignUp(prefix_len + text_len).? - prefix_len != h) return refuse(diag, "header: padding is not minimal", .{});
        if (!std.unicode.utf8ValidateSlice(text)) return refuse(diag, "header: not UTF-8", .{});

        const root = std.json.parseFromSliceLeaky(std.json.Value, a, text, .{ .duplicate_field_behavior = .@"error" }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.DuplicateField => return refuse(diag, "header: duplicate key", .{}),
            else => return refuse(diag, "header: not JSON ({s})", .{@errorName(err)}),
        };
        if (root != .object) return refuse(diag, "header: not an object", .{});
        const top = root.object;
        for (top.keys()) |k| {
            if (!(std.mem.eql(u8, k, "format") or std.mem.eql(u8, k, "meta") or std.mem.eql(u8, k, "tensors") or std.mem.eql(u8, k, "version")))
                return refuse(diag, "header: top-level key '{s}' is not allowed", .{k});
        }
        const format = top.get("format") orelse return refuse(diag, "header: 'format' missing", .{});
        if (!std.mem.eql(u8, jsonStr(format) orelse "", "FITQ")) return refuse(diag, "header: 'format' is not \"FITQ\"", .{});
        const hv = top.get("version") orelse return refuse(diag, "header: 'version' missing", .{});
        if ((jsonInt(hv) orelse -1) != 1) return refuse(diag, "header: 'version' is not 1", .{});
        const meta = top.get("meta") orelse return refuse(diag, "header: 'meta' missing", .{});
        if (meta != .object) return refuse(diag, "meta: not an object", .{});
        const tensors_v = top.get("tensors") orelse return refuse(diag, "header: 'tensors' missing", .{});
        if (tensors_v != .object or tensors_v.object.count() == 0) return refuse(diag, "header: 'tensors' is empty or not an object", .{});

        // §4.2.1 integrity keys over the stored header text.
        const m = meta.object;
        if (m.get("sizes") != null or m.get("stats") != null) return refuse(diag, "meta: 'sizes' or 'stats' in a 1.0 header", .{});
        const sig_v = jsonStr(m.get("signature") orelse return refuse(diag, "meta.signature: missing", .{})) orelse
            return refuse(diag, "meta.signature: not a string", .{});
        const sig = parseHex32(sig_v) orelse return refuse(diag, "meta.signature: not 64 lowercase hex digits", .{});
        const sig_pos = std.mem.indexOf(u8, text, signature_key) orelse return refuse(diag, "meta.signature: key not found in header text", .{});
        if (std.mem.indexOfPos(u8, text, sig_pos + 1, signature_key) != null)
            return refuse(diag, "meta.signature: '\"signature\":\"' occurs more than once", .{});
        const sig_val = sig_pos + signature_key.len;
        if (sig_val + 64 > text.len) return refuse(diag, "meta.signature: truncated", .{});
        {
            var hs = std.crypto.hash.sha2.Sha256.init(.{});
            hs.update(text[0..sig_val]);
            const zeros: [64]u8 = @splat('0');
            hs.update(&zeros);
            hs.update(text[sig_val + 64 ..]);
            var got: [32]u8 = undefined;
            hs.final(&got);
            if (!std.mem.eql(u8, &got, &sig)) return refuse(diag, "meta.signature: does not match the header", .{});
        }
        const ws_v = jsonStr(m.get("weights_sha256") orelse return refuse(diag, "meta.weights_sha256: missing", .{})) orelse
            return refuse(diag, "meta.weights_sha256: not a string", .{});
        const weights_sha = parseHex32(ws_v) orelse return refuse(diag, "meta.weights_sha256: not 64 lowercase hex digits", .{});
        {
            const meta_span = memberSpan(text, 0, "meta") orelse return refuse(diag, "header: cannot locate 'meta' in the text", .{});
            const ts_span = memberSpan(text, meta_span.start, "tensor_sha256") orelse return refuse(diag, "meta.tensor_sha256: missing", .{});
            const tr_span = memberSpan(text, 0, "tensors") orelse return refuse(diag, "header: cannot locate 'tensors' in the text", .{});
            var hs = std.crypto.hash.sha2.Sha256.init(.{});
            hs.update("{\"tensor_sha256\":");
            hs.update(text[ts_span.start..ts_span.end]);
            hs.update(",\"tensors\":");
            hs.update(text[tr_span.start..tr_span.end]);
            hs.update("}");
            var got: [32]u8 = undefined;
            hs.final(&got);
            if (!std.mem.eql(u8, &got, &weights_sha)) return refuse(diag, "meta.weights_sha256: does not match the header", .{});
        }
        if (m.get("source_files")) |sf| try checkSourceFiles(sf, diag);

        // §4.2.3 names.
        const names_v = m.get("names") orelse return refuse(diag, "meta.names: missing", .{});
        if (names_v != .object or names_v.object.count() != 4) return refuse(diag, "meta.names: not an object of exactly four keys", .{});
        var names: Names = undefined;
        inline for (.{ "embedding", "experts", "head", "layers" }) |key| {
            const s = jsonStr(names_v.object.get(key) orelse return refuse(diag, "meta.names." ++ key ++ ": missing", .{})) orelse
                return refuse(diag, "meta.names." ++ key ++ ": not a string", .{});
            if (s.len == 0) return refuse(diag, "meta.names." ++ key ++ ": empty", .{});
            @field(names, key) = s;
        }

        // Records, sorted by name.
        const tobj = tensors_v.object;
        const sorted_names = try a.dupe([]const u8, tobj.keys());
        std.mem.sort([]const u8, sorted_names, {}, lessName);
        const records = try a.alloc(Record, sorted_names.len);
        var skipped: std.ArrayList(Skipped) = .empty;
        var index: std.StringHashMapUnmanaged(u32) = .empty;
        try index.ensureTotalCapacity(a, @intCast(records.len));
        for (sorted_names, 0..) |name, i| {
            records[i] = try parseRecord(a, name, tobj.get(name).?, diag);
            if (records[i].unknown) |why| try skipped.append(a, .{ .name = name, .reason = why });
            index.putAssumeCapacity(name, @intCast(i));
        }

        // §4.2.1 tensor_sha256: exactly the names of `tensors`.
        const ts_v = m.get("tensor_sha256") orelse return refuse(diag, "meta.tensor_sha256: missing", .{});
        if (ts_v != .object) return refuse(diag, "meta.tensor_sha256: not an object", .{});
        if (ts_v.object.count() != records.len) return refuse(diag, "meta.tensor_sha256: names differ from 'tensors'", .{});
        const tsha = try a.alloc([32]u8, records.len);
        for (records, 0..) |r, i| {
            const s = jsonStr(ts_v.object.get(r.name) orelse return refuse(diag, "meta.tensor_sha256: '{s}' missing", .{r.name})) orelse
                return refuse(diag, "meta.tensor_sha256['{s}']: not a string", .{r.name});
            tsha[i] = parseHex32(s) orelse return refuse(diag, "meta.tensor_sha256['{s}']: not 64 lowercase hex digits", .{r.name});
        }

        // §3.3 part layout: code-point order of tensor names, then part names; 64-aligned; file ends at the last part.
        var expect: u64 = 0;
        var first = true;
        for (records) |r| {
            for (r.parts) |np| {
                const want = if (first) 0 else alignUp(expect) orelse
                    return refuse(diag, "tensors['{s}'].parts['{s}']: out of range", .{ r.name, np.name });
                if (np.part.offset != want)
                    return refuse(diag, "tensors['{s}'].parts['{s}']: offset {d}, expected {d}", .{ r.name, np.name, np.part.offset, want });
                if (np.part.nbytes == 0) return refuse(diag, "tensors['{s}'].parts['{s}']: empty part", .{ r.name, np.name });
                expect = std.math.add(u64, want, np.part.nbytes) catch return refuse(diag, "tensors['{s}'].parts['{s}']: out of range", .{ r.name, np.name });
                first = false;
            }
        }
        const payload_offset = prefix_len + h;
        if (std.math.add(u64, payload_offset, expect) catch std.math.maxInt(u64) != file_size)
            return refuse(diag, "container: file size {d}, the header describes {d}", .{ file_size, payload_offset +| expect });

        // Cross-record rotation checks for known matrices (§11.1).
        for (records) |*r| {
            if (r.unknown != null) continue;
            if (r.kind != .@"packed" and r.kind != .plain8) continue;
            if (r.sign_in) |sname| {
                const si = index.get(sname) orelse return refuse(diag, "tensors['{s}'].sign_in: no record '{s}'", .{ r.name, sname });
                const s = &records[si];
                if (s.unknown != null or s.kind != .signs) return refuse(diag, "tensors['{s}'].sign_in: '{s}' is not a signs record", .{ r.name, sname });
                if (s.n != r.cols() or s.block != r.rot_in)
                    return refuse(diag, "tensors['{s}'].sign_in: '{s}' has n {d} block {d}, expected {d} and {d}", .{ r.name, sname, s.n, s.block, r.cols(), r.rot_in });
            }
        }

        return .{
            .arena = arena,
            .header_len = h,
            .payload_offset = payload_offset,
            .file_size = file_size,
            .names = names,
            .records = records,
            .index = index,
            .tensor_sha256 = tsha,
            .weights_sha256 = weights_sha,
            .meta = meta,
            .skipped = try skipped.toOwnedSlice(a),
        };
    }

    /// Free everything the file owns.
    pub fn deinit(self: *File) void {
        const gpa = self.arena.child_allocator;
        self.arena.deinit();
        gpa.destroy(self.arena);
        self.* = undefined;
    }

    /// Return a record by name.
    /// @param name The tensor name, as stored in the header.
    pub fn get(self: *const File, name: []const u8) ?*const Record {
        const i = self.index.get(name) orelse return null;
        return &self.records[i];
    }

    /// Return the bytes of one part.
    /// @param bytes The whole file (for example a mapping of it).
    /// @param p A part of one of this file's records.
    /// `bytes` must be the whole file that `parse` read: `parse` refused any
    /// part that ends beyond `file_size`, so every part slice is in bounds.
    pub fn partBytes(self: *const File, bytes: []const u8, p: Part) []const u8 {
        std.debug.assert(bytes.len == self.file_size);
        const start: usize = @intCast(self.payload_offset + p.offset);
        return bytes[start..][0..@intCast(p.nbytes)];
    }

    /// Apply the payload refusals of §11.1 to the whole file: zero gap bytes,
    /// `meta.tensor_sha256` of every record, and the value checks of every known record.
    /// @param bytes The whole file.
    /// @param diag Optional; receives the refusal reason.
    pub fn verifyPayload(self: *const File, bytes: []const u8, diag: ?*Diagnostic) Error!void {
        if (bytes.len != self.file_size) return refuse(diag, "container: {d} bytes given, the file has {d}", .{ bytes.len, self.file_size });
        var prev_end: u64 = 0;
        for (self.records, 0..) |*r, i| {
            var hs = std.crypto.hash.sha2.Sha256.init(.{});
            for (r.parts) |np| {
                for (bytes[@intCast(self.payload_offset + prev_end)..@intCast(self.payload_offset + np.part.offset)]) |b| {
                    if (b != 0) return refuse(diag, "tensors['{s}'].parts['{s}']: preceded by non-zero gap bytes", .{ r.name, np.name });
                }
                hs.update(self.partBytes(bytes, np.part));
                prev_end = np.part.offset + np.part.nbytes;
            }
            var got: [32]u8 = undefined;
            hs.final(&got);
            if (!std.mem.eql(u8, &got, &self.tensor_sha256[i])) return refuse(diag, "meta.tensor_sha256['{s}']: does not match the payload", .{r.name});
            if (r.unknown == null) try self.checkValues(r, bytes, diag);
        }
    }

    /// Apply the value refusals of §11.1 to one known record: row scales,
    /// unused sign bits, `packedrow` pad bits and `BOOL` bytes.
    /// @param r A record of this file.
    /// @param bytes The whole file.
    /// @param diag Optional; receives the refusal reason.
    pub fn checkValues(self: *const File, r: *const Record, bytes: []const u8, diag: ?*Diagnostic) Error!void {
        for ([_]?Part{ r.s_row, r.scale }) |opt| {
            const p = opt orelse continue;
            const raw = self.partBytes(bytes, p);
            var i: usize = 0;
            while (i < raw.len) : (i += 2) {
                const hb = std.mem.readInt(u16, raw[i..][0..2], .little);
                if (hb & 0x7C00 == 0x7C00) return refuse(diag, "tensors['{s}']: row scale {d} not finite", .{ r.name, i / 2 });
                if (hb & 0x7FFF == 0) return refuse(diag, "tensors['{s}']: row scale {d} is zero", .{ r.name, i / 2 });
            }
        }
        for ([_]?Part{ r.out_signs, r.bits }) |opt| {
            const p = opt orelse continue;
            const n = r.shape[0];
            if (n % 32 == 0) continue;
            const raw = self.partBytes(bytes, p);
            // parse sized this part as 4 * ceil(n / 32) bytes with n >= 1: at least one word.
            const last = std.mem.readInt(u32, raw[raw.len - 4 ..][0..4], .little);
            if (last >> @intCast(n % 32) != 0) return refuse(diag, "tensors['{s}']: non-zero unused sign bits", .{r.name});
        }
        if (r.kind == .packedrow) {
            const code = r.code.?;
            const p = code.params();
            const d: u32 = @intCast(r.cols());
            const tail = d % 256;
            if (tail != 0) {
                const stride = rowStrideWords(code, d);
                const raw = self.partBytes(bytes, r.streams.?);
                var row: u64 = 0;
                var tw: [64]u32 = undefined;
                while (row < r.rows()) : (row += 1) {
                    const at: usize = @intCast((row * stride + (d / 256) * p.W) * 4);
                    const nw = p.ringWords(tail);
                    for (0..nw) |k| tw[k] = std.mem.readInt(u32, raw[at + 4 * k ..][0..4], .little);
                    if (!padBitsZero(code, tw[0..nw], tail)) return refuse(diag, "tensors['{s}']: non-zero pad bits in the tail piece of row {d}", .{ r.name, row });
                }
            }
        }
        if (r.kind == .exact and r.dtype.? == .BOOL) {
            for (self.partBytes(bytes, r.data.?)) |b| if (b > 1) return refuse(diag, "tensors['{s}']: BOOL byte other than 0 or 1", .{r.name});
        }
    }
};

fn lessName(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

fn lessPart(_: void, a: NamedPart, b: NamedPart) bool {
    return std.mem.order(u8, a.name, b.name) == .lt;
}

fn checkSourceFiles(v: std.json.Value, diag: ?*Diagnostic) Error!void {
    if (v != .object) return refuse(diag, "meta.source_files: not an object", .{});
    var it = v.object.iterator();
    while (it.next()) |e| {
        const name = e.key_ptr.*;
        const plain = name.len > 0 and !std.mem.eql(u8, name, ".") and !std.mem.eql(u8, name, "..") and
            !std.mem.endsWith(u8, name, ".fitq") and for (name) |c|
        {
            if (!(std.ascii.isAlphanumeric(c) or c == '_' or c == '.' or c == '-')) break false;
        } else true;
        if (!plain) return refuse(diag, "meta.source_files: '{s}' is not a plain file name", .{name});
        const f = e.value_ptr.*;
        if (f != .object or f.object.count() != 2) return refuse(diag, "meta.source_files['{s}']: not an object of 'bytes' and 'sha256'", .{name});
        _ = jsonUint(f.object.get("bytes") orelse return refuse(diag, "meta.source_files['{s}'].bytes: missing", .{name})) orelse
            return refuse(diag, "meta.source_files['{s}'].bytes: not an integer", .{name});
        const s = jsonStr(f.object.get("sha256") orelse return refuse(diag, "meta.source_files['{s}'].sha256: missing", .{name})) orelse "";
        if (parseHex32(s) == null) return refuse(diag, "meta.source_files['{s}'].sha256: not 64 lowercase hex digits", .{name});
    }
}

const common_keys = [_][]const u8{ "kind", "layer", "parts", "role", "shape" };
const packed_keys = [_][]const u8{ "L", "V", "centre", "code", "effort", "kS", "rot_in", "rot_out", "sign_in", "unit" };
const plain8_keys = [_][]const u8{ "rot_in", "rot_out", "sign_in" };
const packedrow_keys = [_][]const u8{ "L", "V", "centre", "code", "effort", "kS", "unit" };
const exact_keys = [_][]const u8{"dtype"};
const signs_keys = [_][]const u8{ "block", "n" };

fn kindKeys(kind: Kind) []const []const u8 {
    return switch (kind) {
        .@"packed" => &packed_keys,
        .plain8 => &plain8_keys,
        .int8row => &.{},
        .packedrow => &packedrow_keys,
        .exact => &exact_keys,
        .signs => &signs_keys,
    };
}

fn inList(list: []const []const u8, s: []const u8) bool {
    for (list) |x| if (std.mem.eql(u8, x, s)) return true;
    return false;
}

fn parseRecord(a: std.mem.Allocator, name: []const u8, v: std.json.Value, diag: ?*Diagnostic) Error!Record {
    if (v != .object) return refuse(diag, "tensors['{s}']: not an object", .{name});
    const o = v.object;
    const kind_s = jsonStr(o.get("kind") orelse return refuse(diag, "tensors['{s}'].kind: missing", .{name})) orelse
        return refuse(diag, "tensors['{s}'].kind: not a string", .{name});
    const layer = jsonInt(o.get("layer") orelse return refuse(diag, "tensors['{s}'].layer: missing", .{name})) orelse
        return refuse(diag, "tensors['{s}'].layer: not an integer", .{name});
    const role = jsonStr(o.get("role") orelse return refuse(diag, "tensors['{s}'].role: missing", .{name})) orelse
        return refuse(diag, "tensors['{s}'].role: not a string", .{name});
    const shape_v = o.get("shape") orelse return refuse(diag, "tensors['{s}'].shape: missing", .{name});
    if (shape_v != .array) return refuse(diag, "tensors['{s}'].shape: not an array", .{name});
    const shape = try a.alloc(u64, shape_v.array.items.len);
    for (shape_v.array.items, 0..) |d, i| shape[i] = jsonUint(d) orelse return refuse(diag, "tensors['{s}'].shape[{d}]: not an integer >= 0", .{ name, i });
    const parts_v = o.get("parts") orelse return refuse(diag, "tensors['{s}'].parts: missing", .{name});
    if (parts_v != .object) return refuse(diag, "tensors['{s}'].parts: not an object", .{name});
    const parts = try a.alloc(NamedPart, parts_v.object.count());
    for (parts_v.object.keys(), parts_v.object.values(), 0..) |pn, pv, i| {
        if (pv != .array or pv.array.items.len != 2) return refuse(diag, "tensors['{s}'].parts['{s}']: not [offset, nbytes]", .{ name, pn });
        const off = jsonUint(pv.array.items[0]) orelse return refuse(diag, "tensors['{s}'].parts['{s}']: offset not an integer", .{ name, pn });
        const nb = jsonUint(pv.array.items[1]) orelse return refuse(diag, "tensors['{s}'].parts['{s}']: nbytes not an integer", .{ name, pn });
        parts[i] = .{ .name = pn, .part = .{ .offset = off, .nbytes = nb } };
    }
    std.mem.sort(NamedPart, parts, {}, lessPart);

    var r = Record{ .name = name, .kind = .exact, .layer = layer, .role = role, .shape = shape, .parts = parts };
    r.kind = std.meta.stringToEnum(Kind, kind_s) orelse {
        r.unknown = try std.fmt.allocPrint(a, "unknown kind '{s}'", .{kind_s});
        return r;
    };
    const keys = kindKeys(r.kind);
    for (o.keys()) |k| {
        if (!inList(&common_keys, k) and !inList(keys, k)) {
            r.unknown = try std.fmt.allocPrint(a, "key '{s}' is not defined for kind '{s}'", .{ k, kind_s });
            return r;
        }
    }
    for (keys) |k| if (o.get(k) == null) return refuse(diag, "tensors['{s}'].{s}: missing", .{ name, k });

    if (r.kind == .@"packed" or r.kind == .packedrow) {
        const code_s = jsonStr(o.get("code").?) orelse return refuse(diag, "tensors['{s}'].code: not a string", .{name});
        _ = jsonStr(o.get("effort").?) orelse return refuse(diag, "tensors['{s}'].effort: not a string", .{name});
        r.code = CodeType.fromName(code_s) orelse {
            r.unknown = try std.fmt.allocPrint(a, "unknown code type '{s}'", .{code_s});
            return r;
        };
        const p = r.code.?.params();
        const unit = jsonReal(o.get("unit").?) orelse return refuse(diag, "tensors['{s}'].unit: not a real", .{name});
        const unit32: f32 = @floatCast(unit);
        if (!std.math.isFinite(unit) or unit <= 0 or @as(f64, unit32) != unit)
            return refuse(diag, "tensors['{s}'].unit: not a finite positive fp32 value", .{name});
        r.unit = unit32;
        const centre = jsonReal(o.get("centre").?) orelse return refuse(diag, "tensors['{s}'].centre: not a real", .{name});
        if (centre != @as(f64, @floatFromInt(p.centre256)) / 256.0) return refuse(diag, "tensors['{s}'].centre: differs from the code type's", .{name});
        const L = jsonUint(o.get("L").?) orelse return refuse(diag, "tensors['{s}'].L: not an integer", .{name});
        const kS = jsonUint(o.get("kS").?) orelse return refuse(diag, "tensors['{s}'].kS: not an integer", .{name});
        const V = jsonUint(o.get("V").?) orelse return refuse(diag, "tensors['{s}'].V: not an integer", .{name});
        if (L != p.L or kS != p.kS or V != 4) return refuse(diag, "tensors['{s}']: L, kS or V differs from the code type's", .{name});
    }
    if (r.kind == .@"packed" or r.kind == .plain8) {
        r.rot_in = jsonUint(o.get("rot_in").?) orelse return refuse(diag, "tensors['{s}'].rot_in: not an integer", .{name});
        r.rot_out = jsonUint(o.get("rot_out").?) orelse return refuse(diag, "tensors['{s}'].rot_out: not an integer", .{name});
        const si = o.get("sign_in").?;
        r.sign_in = switch (si) {
            .null => null,
            .string => |s| s,
            else => return refuse(diag, "tensors['{s}'].sign_in: not a string or null", .{name}),
        };
    }
    if (r.kind == .exact) {
        const ds = jsonStr(o.get("dtype").?) orelse return refuse(diag, "tensors['{s}'].dtype: not a string", .{name});
        r.dtype = std.meta.stringToEnum(Dtype, ds) orelse {
            r.unknown = try std.fmt.allocPrint(a, "unknown dtype '{s}'", .{ds});
            return r;
        };
    }
    if (r.kind == .signs) {
        r.n = jsonUint(o.get("n").?) orelse return refuse(diag, "tensors['{s}'].n: not an integer", .{name});
        r.block = jsonUint(o.get("block").?) orelse return refuse(diag, "tensors['{s}'].block: not an integer", .{name});
    }

    // Parts: names defined for the kind (an undefined one makes the record unknown), sizes per §5.
    const part_names: []const []const u8 = switch (r.kind) {
        .@"packed" => &.{ "out_signs", "s_row", "streams" },
        .plain8 => &.{ "out_signs", "s_row", "u8" },
        .int8row => &.{ "scale", "u8" },
        .packedrow => &.{ "scale", "streams" },
        .exact => &.{"data"},
        .signs => &.{"bits"},
    };
    for (parts) |np| {
        if (!inList(part_names, np.name)) {
            r.unknown = try std.fmt.allocPrint(a, "part '{s}' is not defined for kind '{s}'", .{ np.name, kind_s });
            return r;
        }
        const pp = np.part;
        if (std.mem.eql(u8, np.name, "streams")) r.streams = pp;
        if (std.mem.eql(u8, np.name, "s_row")) r.s_row = pp;
        if (std.mem.eql(u8, np.name, "out_signs")) r.out_signs = pp;
        if (std.mem.eql(u8, np.name, "u8")) r.bytes = pp;
        if (std.mem.eql(u8, np.name, "scale")) r.scale = pp;
        if (std.mem.eql(u8, np.name, "data")) r.data = pp;
        if (std.mem.eql(u8, np.name, "bits")) r.bits = pp;
    }
    try checkShapeAndSizes(&r, diag);
    return r;
}

fn wantPart(r: *const Record, p: ?Part, pname: []const u8, size: ?u64, diag: ?*Diagnostic) Error!void {
    const part = p orelse return refuse(diag, "tensors['{s}'].parts['{s}']: missing", .{ r.name, pname });
    const want = size orelse return refuse(diag, "tensors['{s}'].parts['{s}']: size overflows", .{ r.name, pname });
    if (part.nbytes != want) return refuse(diag, "tensors['{s}'].parts['{s}']: {d} bytes, expected {d}", .{ r.name, pname, part.nbytes, want });
}

fn checkShapeAndSizes(r: *Record, diag: ?*Diagnostic) Error!void {
    switch (r.kind) {
        .@"packed", .plain8 => {
            if (r.shape.len != 2) return refuse(diag, "tensors['{s}'].shape: not [N, K]", .{r.name});
            const N = r.shape[0];
            const K = r.shape[1];
            if (N == 0 or K == 0 or N % 16 != 0 or K % 16 != 0) return refuse(diag, "tensors['{s}'].shape: N and K must be positive multiples of 16", .{r.name});
            if (!isPow2(r.rot_in) or K % r.rot_in != 0) return refuse(diag, "tensors['{s}'].rot_in: {d} is not a power of two dividing K", .{ r.name, r.rot_in });
            if (!isPow2(r.rot_out) or N % r.rot_out != 0) return refuse(diag, "tensors['{s}'].rot_out: {d} is not a power of two dividing N", .{ r.name, r.rot_out });
            if ((r.sign_in == null) != (r.rot_in == 1)) return refuse(diag, "tensors['{s}'].sign_in: must be null exactly when rot_in is 1", .{r.name});
            if (r.kind == .@"packed") {
                const tiles = mulChecked(N / 16, K / 16);
                try wantPart(r, r.streams, "streams", if (tiles) |t| mulChecked(t, r.code.?.params().W * 4) else null, diag);
            } else {
                try wantPart(r, r.bytes, "u8", mulChecked(N, K), diag);
            }
            try wantPart(r, r.s_row, "s_row", mulChecked(N, 2), diag);
            if (r.rot_out > 1) {
                try wantPart(r, r.out_signs, "out_signs", 4 * ceilDiv(N, 32), diag);
            } else if (r.out_signs != null) return refuse(diag, "tensors['{s}'].parts['out_signs']: present with rot_out 1", .{r.name});
        },
        .int8row => {
            if (r.shape.len != 2 or r.shape[0] == 0 or r.shape[1] == 0) return refuse(diag, "tensors['{s}'].shape: not [R, d]", .{r.name});
            try wantPart(r, r.scale, "scale", mulChecked(r.shape[0], 2), diag);
            try wantPart(r, r.bytes, "u8", mulChecked(r.shape[0], r.shape[1]), diag);
        },
        .packedrow => {
            if (r.shape.len != 2 or r.shape[0] == 0 or r.shape[1] == 0 or r.shape[1] % 32 != 0)
                return refuse(diag, "tensors['{s}'].shape: not [R, d] with d a positive multiple of 32", .{r.name});
            if (r.shape[1] > std.math.maxInt(u32)) return refuse(diag, "tensors['{s}'].shape: row too wide", .{r.name});
            try wantPart(r, r.scale, "scale", mulChecked(r.shape[0], 2), diag);
            const stride = rowStrideWords(r.code.?, @intCast(r.shape[1]));
            try wantPart(r, r.streams, "streams", if (mulChecked(r.shape[0], stride)) |w| mulChecked(w, 4) else null, diag);
        },
        .exact => {
            var n: ?u64 = 1;
            for (r.shape) |d| n = if (n) |x| mulChecked(x, d) else null;
            try wantPart(r, r.data, "data", if (n) |x| mulChecked(x, r.dtype.?.itemSize()) else null, diag);
        },
        .signs => {
            if (r.shape.len != 1 or r.shape[0] != r.n or r.n == 0) return refuse(diag, "tensors['{s}']: n must equal shape[0] and be >= 1", .{r.name});
            if (!isPow2(r.block) or r.n % r.block != 0) return refuse(diag, "tensors['{s}'].block: not a power of two dividing n", .{r.name});
            try wantPart(r, r.bits, "bits", 4 * ceilDiv(r.n, 32), diag);
        },
    }
}

/// Return the u32 words of one `packedrow` row of `d` values (§5.6).
pub fn rowStrideWords(code: CodeType, d: u32) u64 {
    const p = code.params();
    const tail = d % 256;
    return @as(u64, d / 256) * p.W + (if (tail != 0) p.ringWords(tail) else 0);
}

// ---------------------------------------------------------------------------
// Decoding
// ---------------------------------------------------------------------------

fn loadWords(raw: []const u8, word: usize, out: []u32) void {
    for (out, 0..) |*w, k| w.* = std.mem.readInt(u32, raw[(word + k) * 4 ..][0..4], .little);
}

/// Return whether sign `i` of a sign-bit part is set (multiply by -1, §5.5).
/// @param bits The bytes of a `signs` record's `bits` part or a matrix's `out_signs` part.
/// @param i The coordinate index.
pub fn signSet(bits: []const u8, i: u64) bool {
    return (bits[@intCast((i / 32) * 4 + (i % 32) / 8)] >> @intCast(i % 8)) & 1 != 0;
}

/// Decode the stored values q of a `packed` matrix's tile row and the 16 rows it covers.
/// @param r A `packed` record.
/// @param streams The bytes of its `streams` part.
/// @param tile_row Tile row index i (rows 16i ... 16i+15).
/// @param q Output [16, K] in row-major order.
pub fn decodePackedTileRow(r: *const Record, streams: []const u8, tile_row: u64, q: []u8) void {
    const code = r.code.?;
    const W = code.params().W;
    const K = r.cols();
    const tiles = K / 16;
    var words: [48]u32 = undefined;
    var tile: [256]u8 = undefined;
    var j: u64 = 0;
    while (j < tiles) : (j += 1) {
        loadWords(streams, @intCast((tile_row * tiles + j) * W), words[0..W]);
        decodeRing(code, words[0..W], 256, &tile);
        for (0..16) |rr| @memcpy(q[@intCast(rr * K + j * 16)..][0..16], tile[rr * 16 ..][0..16]);
    }
}

/// Decode a `packed` or `plain8` matrix into rotated-basis fp32 weights (§5.1, §5.2, §6.7).
/// @param file The file holding the record.
/// @param r A `packed` or `plain8` record.
/// @param bytes The whole file.
/// @param out Output [N, K] in row-major order.
pub fn decodeRotated(file: *const File, r: *const Record, bytes: []const u8, out: []f32) void {
    const N = r.rows();
    const K = r.cols();
    std.debug.assert(out.len == N * K);
    const srow = file.partBytes(bytes, r.s_row.?);
    switch (r.kind) {
        .@"packed" => {
            // Decode tile by tile straight into `out`: no scratch beyond one tile.
            const streams = file.partBytes(bytes, r.streams.?);
            const code = r.code.?;
            const W = code.params().W;
            const tiles = K / 16;
            var words: [48]u32 = undefined;
            var tile: [256]u8 = undefined;
            var i: u64 = 0;
            while (i < N / 16) : (i += 1) {
                var s: [16]f32 = undefined;
                for (&s, 0..) |*v, rr| v.* = f16ToF32(std.mem.readInt(u16, srow[@intCast((i * 16 + rr) * 2)..][0..2], .little));
                var j: u64 = 0;
                while (j < tiles) : (j += 1) {
                    loadWords(streams, @intCast((i * tiles + j) * W), words[0..W]);
                    decodeRing(code, words[0..W], 256, &tile);
                    for (0..16) |rr| {
                        const row = out[@intCast((i * 16 + rr) * K + j * 16)..][0..16];
                        for (row, tile[rr * 16 ..][0..16]) |*o, q| o.* = rotatedValue(code, q, r.unit, s[rr]);
                    }
                }
            }
        },
        .plain8 => {
            const u = file.partBytes(bytes, r.bytes.?);
            for (0..@intCast(N)) |row| {
                const s = f16ToF32(std.mem.readInt(u16, srow[row * 2 ..][0..2], .little));
                for (0..@intCast(K)) |c| out[row * K + c] = s * (@as(f32, @floatFromInt(u[row * K + c])) - 128.0);
            }
        },
        else => unreachable,
    }
}

/// Apply had_b of §7.1 in fp64: Sylvester butterflies over each block, then divide by sqrt(b).
fn fwht64(x: []f64, b: usize) void {
    const inv = @sqrt(@as(f64, @floatFromInt(b)));
    var base: usize = 0;
    while (base < x.len) : (base += b) {
        const blk = x[base..][0..b];
        var h: usize = 1;
        while (h < b) : (h *= 2) {
            var j: usize = 0;
            while (j < b) : (j += 2 * h) {
                for (j..j + h) |i| {
                    const a = blk[i];
                    const c = blk[i + h];
                    blk[i] = a + c;
                    blk[i + h] = a - c;
                }
            }
        }
        for (blk) |*v| v.* /= inv;
    }
}

/// Decode a `packed` or `plain8` matrix into original-basis fp32 weights:
/// W = diag(s_out) had_out W~ had_in diag(s_in), computed in fp64 and rounded once (§7.2, §7.4).
/// @param gpa Scratch allocator (one fp64 copy of the matrix).
/// @param file The file holding the record.
/// @param r A `packed` or `plain8` record.
/// @param bytes The whole file.
/// @param out Output [N, K] in row-major order.
pub fn decodeOriginal(gpa: std.mem.Allocator, file: *const File, r: *const Record, bytes: []const u8, out: []f32) !void {
    const N: usize = @intCast(r.rows());
    const K: usize = @intCast(r.cols());
    decodeRotated(file, r, bytes, out);
    const x = try gpa.alloc(f64, N * K);
    defer gpa.free(x);
    for (out, x) |v, *d| d.* = v;
    if (r.rot_in > 1) {
        const sr = file.get(r.sign_in.?).?;
        const sbits = file.partBytes(bytes, sr.bits.?);
        for (0..N) |row| {
            const xr = x[row * K ..][0..K];
            fwht64(xr, @intCast(r.rot_in));
            for (xr, 0..) |*v, c| if (signSet(sbits, c)) {
                v.* = -v.*;
            };
        }
    }
    if (r.rot_out > 1) {
        const ob = file.partBytes(bytes, r.out_signs.?);
        const col = try gpa.alloc(f64, N);
        defer gpa.free(col);
        for (0..K) |c| {
            for (0..N) |row| col[row] = x[row * K + c];
            fwht64(col, @intCast(r.rot_out));
            for (0..N) |row| x[row * K + c] = if (signSet(ob, row)) -col[row] else col[row];
        }
    }
    for (out, x) |*o, v| o.* = @floatCast(v);
}

/// Decode one row of a lookup table (`int8row`, `packedrow`, or a 2-D `exact` tensor) into fp32 (§5.3, §5.6).
/// @param file The file holding the record.
/// @param r The table record.
/// @param bytes The whole file.
/// @param row Row index.
/// @param out Output, `shape[1]` values.
pub fn decodeTableRow(file: *const File, r: *const Record, bytes: []const u8, row: u64, out: []f32) void {
    const d = r.cols();
    std.debug.assert(out.len == d);
    switch (r.kind) {
        .int8row => {
            const s = f16ToF32(std.mem.readInt(u16, file.partBytes(bytes, r.scale.?)[@intCast(row * 2)..][0..2], .little));
            const u = file.partBytes(bytes, r.bytes.?)[@intCast(row * d)..][0..@intCast(d)];
            for (out, u) |*o, b| o.* = s * (@as(f32, @floatFromInt(b)) - 128.0);
        },
        .packedrow => {
            const code = r.code.?;
            const p = code.params();
            const s = f16ToF32(std.mem.readInt(u16, file.partBytes(bytes, r.scale.?)[@intCast(row * 2)..][0..2], .little));
            const streams = file.partBytes(bytes, r.streams.?);
            const stride = rowStrideWords(code, @intCast(d));
            var words: [64]u32 = undefined;
            var q: [256]u8 = undefined;
            var col: u64 = 0;
            var word: u64 = row * stride;
            while (col < d) {
                const n: u32 = @intCast(@min(256, d - col));
                const nw = if (n == 256) p.W else p.ringWords(n);
                loadWords(streams, @intCast(word), words[0..nw]);
                decodeRing(code, words[0..nw], n, &q);
                for (0..n) |k| out[@intCast(col + k)] = rotatedValue(code, q[k], r.unit, s);
                col += n;
                word += nw;
            }
        },
        .exact => decodeExact(r, file.partBytes(bytes, r.data.?)[@intCast(row * d * r.dtype.?.itemSize())..][0..@intCast(d * r.dtype.?.itemSize())], out),
        else => unreachable,
    }
}

/// Convert `exact` values to fp32 (RNE where the dtype is wider, §5.4).
/// @param r The `exact` record (for its dtype).
/// @param raw The values' bytes.
/// @param out Output, raw.len / itemSize values.
pub fn decodeExact(r: *const Record, raw: []const u8, out: []f32) void {
    const dt = r.dtype.?;
    const sz: usize = @intCast(dt.itemSize());
    std.debug.assert(out.len * sz == raw.len);
    for (out, 0..) |*o, i| {
        const b = raw[i * sz ..][0..sz];
        o.* = switch (dt) {
            .BOOL, .U8 => @floatFromInt(b[0]),
            .I8 => @floatFromInt(@as(i8, @bitCast(b[0]))),
            .U16 => @floatFromInt(std.mem.readInt(u16, b[0..2], .little)),
            .I16 => @floatFromInt(std.mem.readInt(i16, b[0..2], .little)),
            .U32 => @floatFromInt(std.mem.readInt(u32, b[0..4], .little)),
            .I32 => @floatFromInt(std.mem.readInt(i32, b[0..4], .little)),
            .U64 => @floatFromInt(std.mem.readInt(u64, b[0..8], .little)),
            .I64 => @floatFromInt(std.mem.readInt(i64, b[0..8], .little)),
            .F16 => f16ToF32(std.mem.readInt(u16, b[0..2], .little)),
            .BF16 => @bitCast(@as(u32, std.mem.readInt(u16, b[0..2], .little)) << 16),
            .F32 => @bitCast(std.mem.readInt(u32, b[0..4], .little)),
            .F64 => @floatCast(@as(f64, @bitCast(std.mem.readInt(u64, b[0..8], .little)))),
            .F8_E4M3 => f8ToF32(b[0], 4, 3, true),
            .F8_E5M2 => f8ToF32(b[0], 5, 2, false),
        };
    }
}

/// OCP 8-bit floats: E4M3 has no infinities (S.1111.111 is NaN); E5M2 is IEEE-style.
fn f8ToF32(v: u8, comptime ebits: u5, comptime mbits: u5, comptime e4m3: bool) f32 {
    const bias: i32 = (1 << (ebits - 1)) - 1;
    const sign: f32 = if (v & 0x80 != 0) -1.0 else 1.0;
    const e: i32 = @intCast((v >> mbits) & ((1 << ebits) - 1));
    const m: i32 = @intCast(v & ((1 << mbits) - 1));
    const emax: i32 = (1 << ebits) - 1;
    if (e4m3) {
        if (e == emax and m == (1 << mbits) - 1) return std.math.nan(f32);
    } else if (e == emax) {
        return if (m == 0) sign * std.math.inf(f32) else std.math.nan(f32);
    }
    const mf: f32 = @floatFromInt(m);
    const scale: f32 = @floatFromInt(@as(i32, 1) << mbits);
    if (e == 0) return sign * std.math.ldexp(mf / scale, 1 - bias);
    return sign * std.math.ldexp(1.0 + mf / scale, e - bias);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;
const fixture_rows = @embedFile("fixtures/fitq/rows.fitq");
const fixture_ends = @embedFile("fixtures/fitq/ends.fitq");
const fixture_drafter = @embedFile("fixtures/fitq/drafter.fitq");
const fixture_expected = @embedFile("fixtures/fitq/expected.json");
const fixture_vectors = @embedFile("fixtures/fitq/spec_vectors.txt");

fn xorshiftWords(out: []u32) void {
    var x: u32 = 0x12345678;
    for (out) |*w| {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        w.* = x;
    }
}

test "spec vectors of section 6.8 decode exactly" {
    var it = std.mem.splitScalar(u8, fixture_vectors, '\n');
    const Vec = struct { code: CodeType, ring: u32 = 256, unit: ?u32 = null, srow: u16 = 0, words: [64]u32 = undefined, nw: usize = 0, q: [64]u8 = undefined, nq: usize = 0, sum: u64 = 0, check: u32 = 0, w8: ?[8]u32 = null };
    var vecs: [32]Vec = undefined;
    var nv: usize = 0;
    while (it.next()) |line| {
        var tok = std.mem.tokenizeScalar(u8, line, ' ');
        const head = tok.next() orelse continue;
        if (std.mem.eql(u8, head, "code")) {
            vecs[nv] = .{ .code = CodeType.fromName(tok.next().?).? };
            if (tok.next()) |r| {
                try testing.expectEqualStrings("ring", r);
                vecs[nv].ring = try std.fmt.parseInt(u32, tok.next().?, 10);
            }
            nv += 1;
            continue;
        }
        const v = &vecs[nv - 1];
        if (std.mem.eql(u8, head, "unit")) {
            v.unit = try std.fmt.parseInt(u32, tok.next().?["f32:".len..], 16);
        } else if (std.mem.eql(u8, head, "srow")) {
            v.srow = try std.fmt.parseInt(u16, tok.next().?, 16);
        } else if (std.mem.eql(u8, head, "words")) {
            while (tok.next()) |t| : (v.nw += 1) v.words[v.nw] = try std.fmt.parseInt(u32, t, 16);
        } else if (std.mem.startsWith(u8, head, "q[")) {
            while (tok.next()) |t| : (v.nq += 1) v.q[v.nq] = try std.fmt.parseInt(u8, t, 10);
        } else if (std.mem.eql(u8, head, "sum")) {
            v.sum = try std.fmt.parseInt(u64, tok.next().?, 10);
        } else if (std.mem.eql(u8, head, "check")) {
            v.check = try std.fmt.parseInt(u32, tok.next().?, 16);
        } else if (std.mem.eql(u8, head, "w[0:8]")) {
            var w8: [8]u32 = undefined;
            for (&w8) |*x| x.* = try std.fmt.parseInt(u32, tok.next().?, 16);
            v.w8 = w8;
        } else return error.UnknownVectorLine;
    }
    try testing.expectEqual(@as(usize, 19), nv);
    var tiles_seen: [7]bool = @splat(false);
    for (vecs[0..nv]) |*v| {
        const p = v.code.params();
        try testing.expectEqual(p.ringWords(v.ring), @as(u32, @intCast(v.nw)));
        if (v.ring == 256) {
            tiles_seen[@backingInt(v.code)] = true;
            // Tile words are the xorshift32 sequence of section 6.8.
            var xs: [48]u32 = undefined;
            xorshiftWords(xs[0..p.W]);
            try testing.expectEqualSlices(u32, xs[0..p.W], v.words[0..v.nw]);
        }
        try testing.expect(padBitsZero(v.code, v.words[0..v.nw], v.ring));
        var q: [256]u8 = undefined;
        decodeRing(v.code, v.words[0..v.nw], v.ring, &q);
        try testing.expectEqualSlices(u8, v.q[0..v.nq], q[0..v.nq]);
        var sum: u64 = 0;
        var check: u32 = 0;
        for (q[0..v.ring], 0..) |x, i| {
            sum += x;
            check +%= @as(u32, @intCast(i + 1)) *% x;
        }
        try testing.expectEqual(v.sum, sum);
        try testing.expectEqual(v.check, check);
        if (v.w8) |w8| {
            const unit: f32 = @bitCast(v.unit.?);
            for (w8, 0..) |bits, i| try testing.expectEqual(bits, @as(u32, @bitCast(rotatedValue(v.code, q[i], unit, f16ToF32(v.srow)))));
        }
    }
    for (tiles_seen) |seen| try testing.expect(seen);
}

test "all-zero streams decode to zero and pad-bit faults are caught" {
    const zero: [48]u32 = @splat(0);
    for (all_code_types) |code| {
        var q: [256]u8 = undefined;
        decodeRing(code, &zero, 256, &q);
        for (q) |x| try testing.expectEqual(@as(u8, 0), x);
    }
    try testing.expect(CodeType.fromName("t7") == null);
    try testing.expect(CodeType.fromName("T3") == null);
    try testing.expect(CodeType.fromName("") == null);
    var bad3 = [_]u32{ 0, 0, 1 };
    try testing.expect(!padBitsZero(.t2p5, &bad3, 32));
    var bad4 = [_]u32{ 0, 1, 0, 0 };
    try testing.expect(!padBitsZero(.t3p5, &bad4, 32));
    var bad18: [18]u32 = @splat(0);
    bad18[7] = 1;
    try testing.expect(!padBitsZero(.t3p5, &bad18, 160));
    try testing.expect(!padBitsZero(.t5, &bad4, 16));
}

fn slowWindow(w: []const u32, bits: u64, end: u64, L: u32) u32 {
    var s: u32 = 0;
    var i: u32 = 0;
    while (i < L) : (i += 1) s = (s << 1) | streamBit(w, bits, @as(i64, @intCast(end)) - L + i);
    return s;
}

test "fast state window matches the bitwise reference on every ring" {
    var prng = std.Random.DefaultPrng.init(0x5eed);
    const rand = prng.random();
    var w: [48]u32 = undefined;
    for (all_code_types) |code| {
        const p = code.params();
        var nvals: u32 = 32;
        while (nvals <= 256) : (nvals += 32) {
            rand.bytes(std.mem.sliceAsBytes(&w));
            const n_steps: u64 = nvals / 4;
            const bits = if (p.monolithic()) n_steps * p.kS else n_steps * p.kS_c;
            const step = if (p.monolithic()) p.kS else p.kS_c;
            var t: u64 = 0;
            while (t < n_steps) : (t += 1) {
                const e = (t + 1) * step;
                try testing.expectEqual(slowWindow(&w, bits, e, p.L), window(&w, bits, e, p.L));
            }
        }
    }
}

fn hexOf(digest: [32]u8) [64]u8 {
    return std.fmt.bytesToHex(digest, .lower);
}

fn sha256F32(vals: []const f32) [64]u8 {
    var hs = std.crypto.hash.sha2.Sha256.init(.{});
    for (vals) |v| {
        var b: [4]u8 = undefined;
        std.mem.writeInt(u32, &b, @bitCast(v), .little);
        hs.update(&b);
    }
    var d: [32]u8 = undefined;
    hs.final(&d);
    return hexOf(d);
}

fn expectFirst16(want: std.json.Value, got: []const f32) !void {
    const items = want.array.items;
    try testing.expectEqual(@min(16, got.len), items.len);
    for (items, 0..) |x, i| {
        const f: f64 = switch (x) {
            .float => |v| v,
            .integer => |v| @floatFromInt(v),
            else => return error.BadExpected,
        };
        try testing.expectEqual(@as(u32, @bitCast(@as(f32, @floatCast(f)))), @as(u32, @bitCast(got[i])));
    }
}

/// §7.4: every row within 2^-22 of the row's largest reference magnitude.
fn rowwiseOk(got: []const f32, ref: []const f32, K: usize) bool {
    var row: usize = 0;
    while (row * K < got.len) : (row += 1) {
        var m: f64 = 0;
        for (ref[row * K ..][0..K]) |v| m = @max(m, @abs(@as(f64, v)));
        for (got[row * K ..][0..K], ref[row * K ..][0..K]) |a, b| {
            const d = @abs(@as(f64, a) - @as(f64, b));
            if (m == 0 and d != 0) return false;
            if (d > std.math.ldexp(@as(f64, 1.0), -22) * m) return false;
        }
    }
    return true;
}

fn checkGoldenFile(name: []const u8, bytes: []const u8, files: std.json.ObjectMap) !void {
    const gpa = testing.allocator;
    const e = files.get(name).?.object;
    try testing.expectEqual(@as(i64, @intCast(bytes.len)), e.get("bytes").?.integer);
    var d: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &d, .{});
    try testing.expectEqualStrings(e.get("file_sha256").?.string, &hexOf(d));

    var diag: Diagnostic = .{};
    var f = File.parse(gpa, bytes, bytes.len, &diag) catch |err| {
        std.debug.print("{s}: {s}\n", .{ name, diag.message() });
        return err;
    };
    defer f.deinit();
    f.verifyPayload(bytes, &diag) catch |err| {
        std.debug.print("{s}: {s}\n", .{ name, diag.message() });
        return err;
    };
    try testing.expectEqual(@as(usize, 0), f.skipped.len);

    const want_tensors = e.get("tensors").?.object;
    try testing.expectEqual(f.records.len, want_tensors.count());
    for (want_tensors.keys(), want_tensors.values()) |tn, tv| {
        const w = tv.object;
        const r = f.get(tn) orelse return error.MissingTensor;
        try testing.expectEqualStrings(w.get("kind").?.string, @tagName(r.kind));
        switch (r.kind) {
            .@"packed", .plain8 => {
                const n: usize = @intCast(r.elements());
                const rot = try gpa.alloc(f32, n);
                defer gpa.free(rot);
                decodeRotated(&f, r, bytes, rot);
                try testing.expectEqualStrings(w.get("rotated_f32_sha256").?.string, &sha256F32(rot));
                try expectFirst16(w.get("first16_rotated").?, rot);
                const orig = try gpa.alloc(f32, n);
                defer gpa.free(orig);
                try decodeOriginal(gpa, &f, r, bytes, orig);
                // §7.4 lets a reader differ from the reference on rare elements
                // where terms cancel. Two fixture matrices do, by around 1e-18;
                // `orig_diffs` lists those elements' reference values
                // ([index, fp32 bits]). With them patched in, the hash must
                // match exactly, and every original value must pass the per-row rule.
                if (w.get("orig_diffs")) |dv| {
                    const patched = try gpa.dupe(f32, orig);
                    defer gpa.free(patched);
                    for (dv.array.items) |pair| {
                        const idx: usize = @intCast(pair.array.items[0].integer);
                        patched[idx] = @bitCast(@as(u32, @intCast(pair.array.items[1].integer)));
                    }
                    try testing.expectEqualStrings(w.get("orig_f32_sha256").?.string, &sha256F32(patched));
                    try testing.expect(rowwiseOk(orig, patched, @intCast(r.cols())));
                } else {
                    try testing.expectEqualStrings(w.get("orig_f32_sha256").?.string, &sha256F32(orig));
                    try expectFirst16(w.get("first16_orig").?, orig);
                }
            },
            .int8row, .packedrow => {
                const code_v = w.get("code").?;
                if (r.code) |c| try testing.expectEqualStrings(code_v.string, @tagName(c)) else try testing.expect(code_v == .null);
                const n: usize = @intCast(r.elements());
                const vals = try gpa.alloc(f32, n);
                defer gpa.free(vals);
                const dcols: usize = @intCast(r.cols());
                for (0..@intCast(r.rows())) |row| decodeTableRow(&f, r, bytes, row, vals[row * dcols ..][0..dcols]);
                try testing.expectEqualStrings(w.get("values_f32_sha256").?.string, &sha256F32(vals));
                try expectFirst16(w.get("first16").?, vals);
            },
            .exact => {
                std.crypto.hash.sha2.Sha256.hash(f.partBytes(bytes, r.data.?), &d, .{});
                try testing.expectEqualStrings(w.get("raw_sha256").?.string, &hexOf(d));
                try testing.expectEqualStrings(w.get("dtype").?.string, @tagName(r.dtype.?));
            },
            .signs => {
                const bits = f.partBytes(bytes, r.bits.?);
                var hs = std.crypto.hash.sha2.Sha256.init(.{});
                var i: u64 = 0;
                while (i < r.n) : (i += 1) hs.update(&[_]u8{@intFromBool(signSet(bits, i))});
                hs.final(&d);
                try testing.expectEqualStrings(w.get("neg_sha256").?.string, &hexOf(d));
                try testing.expectEqual(@as(i64, @intCast(r.n)), w.get("n").?.integer);
                try testing.expectEqual(@as(i64, @intCast(r.block)), w.get("block").?.integer);
            },
        }
    }
}

test "golden files decode to the reference reader's values" {
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, fixture_expected, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("fitq-golden/1", parsed.value.object.get("format").?.string);
    const files = parsed.value.object.get("files").?.object;
    try checkGoldenFile("rows.fitq", fixture_rows, files);
    try checkGoldenFile("ends.fitq", fixture_ends, files);
    try checkGoldenFile("drafter.fitq", fixture_drafter, files);
}

fn expectRefused(bytes: []const u8, needle: []const u8, payload: bool) !void {
    var diag: Diagnostic = .{};
    var f = File.parse(testing.allocator, bytes, bytes.len, &diag) catch |err| {
        try testing.expectEqual(error.Refused, err);
        if (std.mem.indexOf(u8, diag.message(), needle) == null) {
            std.debug.print("refusal '{s}' does not name '{s}'\n", .{ diag.message(), needle });
            return error.WrongRefusal;
        }
        return;
    };
    defer f.deinit();
    if (!payload) return error.NotRefused;
    f.verifyPayload(bytes, &diag) catch |err| {
        try testing.expectEqual(error.Refused, err);
        if (std.mem.indexOf(u8, diag.message(), needle) == null) {
            std.debug.print("refusal '{s}' does not name '{s}'\n", .{ diag.message(), needle });
            return error.WrongRefusal;
        }
        return;
    };
    return error.NotRefused;
}

test "damaged files are refused with the field named" {
    const gpa = testing.allocator;
    const src = fixture_ends;
    const buf = try gpa.dupe(u8, src);
    defer gpa.free(buf);
    const h: usize = @intCast(std.mem.readInt(u64, src[8..16], .little));
    const text_end = std.mem.lastIndexOfScalar(u8, src[16 .. 16 + h], '}').? + 16 + 1;

    buf[0] = 'G';
    try expectRefused(buf, "magic", false);
    @memcpy(buf, src);

    std.mem.writeInt(u32, buf[4..8], 2, .little);
    try expectRefused(buf, "version", false);
    @memcpy(buf, src);

    // 64 more spaces after the header text: still aligned, no longer minimal.
    const padded = try gpa.alloc(u8, src.len + 64);
    defer gpa.free(padded);
    @memcpy(padded[0 .. 16 + h], src[0 .. 16 + h]);
    @memset(padded[16 + h ..][0..64], ' ');
    @memcpy(padded[16 + h + 64 ..], src[16 + h ..]);
    std.mem.writeInt(u64, padded[8..16], h + 64, .little);
    try expectRefused(padded, "padding", false);

    // A one-byte change inside a tensor_sha256 value breaks the signature.
    const ts = std.mem.indexOf(u8, src[0..text_end], "\"tensor_sha256\":{").?;
    const first_hex = std.mem.indexOfPos(u8, src, ts + 20, ":\"").? + 2;
    buf[first_hex] = if (src[first_hex] == '0') '1' else '0';
    try expectRefused(buf, "meta.signature", false);
    @memcpy(buf, src);

    // Renaming "role" to "kind" in one record makes a duplicate key.
    const role = std.mem.indexOf(u8, src[0..text_end], "\"role\":").?;
    @memcpy(buf[role + 1 ..][0..4], "kind");
    try expectRefused(buf, "duplicate key", false);
    @memcpy(buf, src);

    // One extra trailing byte.
    const longer = try gpa.alloc(u8, src.len + 1);
    defer gpa.free(longer);
    @memcpy(longer[0..src.len], src);
    longer[src.len] = 0;
    try expectRefused(longer, "file size", false);

    // Corrupt the last payload byte: the last record's hash no longer matches.
    buf[buf.len - 1] ^= 0x01;
    try expectRefused(buf, "meta.tensor_sha256", true);
    @memcpy(buf, src);

    // A non-zero byte in the first gap between parts.
    var f = try File.parse(gpa, src, src.len, null);
    defer f.deinit();
    var gap_at: ?u64 = null;
    var prev_end: u64 = 0;
    outer: for (f.records) |r| for (r.parts) |np| {
        if (np.part.offset > prev_end) {
            gap_at = f.payload_offset + prev_end;
            break :outer;
        }
        prev_end = np.part.offset + np.part.nbytes;
    };
    buf[@intCast(gap_at.?)] = 0xFF;
    try expectRefused(buf, "gap bytes", true);
}

test "f8 conversions follow the OCP formats" {
    try testing.expectEqual(@as(f32, 448.0), f8ToF32(0x7E, 4, 3, true));
    try testing.expect(std.math.isNan(f8ToF32(0x7F, 4, 3, true)));
    try testing.expectEqual(std.math.ldexp(@as(f32, 1.0), -9), f8ToF32(0x01, 4, 3, true));
    try testing.expectEqual(@as(f32, 57344.0), f8ToF32(0x7B, 5, 2, false));
    try testing.expect(std.math.isInf(f8ToF32(0x7C, 5, 2, false)));
    try testing.expectEqual(@as(f32, -1.0), f8ToF32(0xBC, 5, 2, false));
}
