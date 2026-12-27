//! Build-time helper for the Level Zero kernel module (build.zig runs it).
//!
//!   level_zero_kernels fix-ir <in.ll> <out.ll>
//!       clang's HIP -> spirv64 lowering passes every pointer kernel argument as
//!       `ptrtoint ptr addrspace(1)` followed by `inttoptr ... to ptr
//!       addrspace(4)`. Rewritten as one `addrspacecast`, the generic pointer
//!       keeps its global origin, so `opt -passes=infer-address-spaces` turns
//!       the loads, stores and atomics back into global ones; IGC otherwise
//!       emits generic-address dispatch on every access. The tool also adds
//!       `!opencl.enable.FP_CONTRACT`, without which IGC never fuses the
//!       kernels' multiply-adds and their results drift from the HIP build.
//!
//!   level_zero_kernels hash <kernels.cu> <out>
//!       Writes the 64-bit FNV-1a hash of the kernel source, in hex. The
//!       Level Zero shim refuses kernels built from a different source than
//!       the one compiled into the executable.
//!
//!   level_zero_kernels loader-stub <level_zero_shim.c> <out.c>
//!       Writes an empty function for each one the shim calls in Intel's
//!       loader, for the library check-level_zero links with instead.
const std = @import("std");

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    if (args.len != 4) return usage();
    const in = try std.Io.Dir.cwd().readFileAlloc(init.io, args[2], arena, .limited(1 << 31));
    const out = if (std.mem.eql(u8, args[1], "fix-ir"))
        try fixIr(arena, in)
    else if (std.mem.eql(u8, args[1], "hash"))
        try std.fmt.allocPrint(arena, "{x:0>16}\n", .{fnv1a64(in)})
    else if (std.mem.eql(u8, args[1], "loader-stub"))
        try loaderStub(arena, in)
    else
        return usage();
    try std.Io.Dir.cwd().writeFile(init.io, .{ .sub_path = args[3], .data = out });
}

fn usage() error{InvalidArguments} {
    std.debug.print("usage: level_zero_kernels fix-ir <in.ll> <out.ll> | hash <kernels.cu> <out> | loader-stub <shim.c> <out.c>\n", .{});
    return error.InvalidArguments;
}

fn fnv1a64(bytes: []const u8) u64 {
    var h: u64 = 0xcbf29ce484222325;
    for (bytes) |byte| {
        h ^= byte;
        h *%= 0x100000001b3;
    }
    return h;
}

/// `void zeInit(void) {}` for each name of Level Zero's loader (ze.. and zes..)
/// that `source` calls.
fn loaderStub(arena: std.mem.Allocator, source: []const u8) ![]const u8 {
    var names: std.StringArrayHashMapUnmanaged(void) = .empty;
    var at: usize = 0;
    while (std.mem.findPos(u8, source, at, "ze")) |start| {
        at = start + 2;
        if (start > 0 and isNameChar(source[start - 1])) continue;
        var end = at;
        while (end < source.len and isNameChar(source[end])) end += 1;
        const name = source[start..end];
        const verb = if (std.mem.startsWith(u8, name, "zes")) name[3..] else name[2..];
        if (verb.len > 0 and std.ascii.isUpper(verb[0]) and end < source.len and source[end] == '(') try names.put(arena, name, {});
        at = end;
    }
    var out: std.ArrayList(u8) = .empty;
    for (names.keys()) |name| try out.print(arena, "void {s}(void) {{}}\n", .{name});
    return out.items;
}

test "the loader stub has each function the shim calls once" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const source = "if (zeInit(0)) zesInit(0); zeInit(1); ze_result_t r = ze_ok(zeMemFree(c, p)); size_t n = realize(3); // zeMemFree does not wait";
    try std.testing.expectEqualStrings("void zeInit(void) {}\nvoid zesInit(void) {}\nvoid zeMemFree(void) {}\n", try loaderStub(arena.allocator(), source));
}

fn isNameChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_' or c == '.';
}

/// `%name` made of [A-Za-z0-9_.], as clang emits for unnamed and named values.
fn isValueName(s: []const u8) bool {
    if (s.len < 2 or s[0] != '%') return false;
    for (s[1..]) |c| if (!isNameChar(c)) return false;
    return true;
}

const Ptrtoint = struct { result: []const u8, source: []const u8 };

/// `  %a = ptrtoint ptr addrspace(1) %x to i64`
fn parsePtrtoint(line: []const u8) ?Ptrtoint {
    const body = std.mem.trimStart(u8, line, " \t");
    const eq = std.mem.indexOf(u8, body, " = ptrtoint ptr addrspace(1) ") orelse return null;
    const rest = body[eq + " = ptrtoint ptr addrspace(1) ".len ..];
    if (!std.mem.endsWith(u8, rest, " to i64")) return null;
    const result = body[0..eq];
    const source = rest[0 .. rest.len - " to i64".len];
    if (!isValueName(result) or !isValueName(source)) return null;
    return .{ .result = result, .source = source };
}

const Inttoptr = struct { indent: []const u8, result: []const u8, operand: []const u8, tail: []const u8 };

/// `  %b = inttoptr i64 %a to ptr addrspace(4)<tail>`
fn parseInttoptr(line: []const u8) ?Inttoptr {
    const body = std.mem.trimStart(u8, line, " \t");
    const indent = line[0 .. line.len - body.len];
    const eq = std.mem.indexOf(u8, body, " = inttoptr i64 ") orelse return null;
    const rest = body[eq + " = inttoptr i64 ".len ..];
    const to = std.mem.indexOf(u8, rest, " to ptr addrspace(4)") orelse return null;
    const result = body[0..eq];
    const operand = rest[0..to];
    if (!isValueName(result) or !isValueName(operand)) return null;
    return .{ .indent = indent, .result = result, .operand = operand, .tail = rest[to + " to ptr addrspace(4)".len ..] };
}

fn fixIr(arena: std.mem.Allocator, text: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.ensureTotalCapacity(arena, text.len + 64);
    // SSA names are function-local: the map restarts at every definition.
    var casts: std.StringHashMapUnmanaged([]const u8) = .empty;
    var lines = std.mem.splitScalar(u8, text, '\n');
    var first = true;
    while (lines.next()) |line| {
        if (!first) try out.append(arena, '\n');
        first = false;
        if (std.mem.startsWith(u8, line, "define ")) casts.clearRetainingCapacity();
        if (parsePtrtoint(line)) |p| try casts.put(arena, p.result, p.source);
        if (parseInttoptr(line)) |i| {
            if (casts.get(i.operand)) |source| {
                try out.print(arena, "{s}{s} = addrspacecast ptr addrspace(1) {s} to ptr addrspace(4){s}", .{ i.indent, i.result, source, i.tail });
                continue;
            }
        }
        try out.appendSlice(arena, line);
    }
    try out.appendSlice(arena, "\n!opencl.enable.FP_CONTRACT = !{}\n");
    return out.toOwnedSlice(arena);
}

test "fixIr rewrites kernel-argument pointer round trips" {
    const arena_state = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(arena_state);
    defer arena.deinit();
    const input =
        \\define spir_kernel void @k(ptr addrspace(1) %a) {
        \\  %0 = ptrtoint ptr addrspace(1) %a to i64
        \\  %1 = inttoptr i64 %0 to ptr addrspace(4), !dbg !1
        \\  %2 = inttoptr i64 %9 to ptr addrspace(4)
        \\}
        \\define spir_kernel void @j(ptr addrspace(1) %b) {
        \\  %3 = inttoptr i64 %0 to ptr addrspace(4)
        \\}
    ;
    const out = try fixIr(arena.allocator(), input);
    try std.testing.expect(std.mem.indexOf(u8, out, "  %1 = addrspacecast ptr addrspace(1) %a to ptr addrspace(4), !dbg !1\n") != null);
    // An operand from another function, or one not produced by ptrtoint, stays.
    try std.testing.expect(std.mem.indexOf(u8, out, "  %2 = inttoptr i64 %9 to ptr addrspace(4)\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "  %3 = inttoptr i64 %0 to ptr addrspace(4)\n") != null);
    try std.testing.expect(std.mem.endsWith(u8, out, "\n!opencl.enable.FP_CONTRACT = !{}\n"));
}

test "fnv1a64 matches the shim's hash" {
    try std.testing.expectEqual(@as(u64, 0xcbf29ce484222325), fnv1a64(""));
    try std.testing.expectEqual(@as(u64, 0xaf63dc4c8601ec8c), fnv1a64("a"));
}
