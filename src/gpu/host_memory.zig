//! How much system memory is left for this process to take.
//! @section Inference Runtime
//!
//! Plans that keep part of a model, of its K/V cache or earlier conversations
//! in system memory ask here, so that the memory limit of a container or a
//! service counts as well as what the machine has.
const std = @import("std");
const host_io = @import("host_io");

/// Bytes a new allocation can have without swapping, page cache that can be
/// dropped included: what /proc/meminfo says, or the limits of this process's
/// control groups, such as a container's or a service's, where they leave less.
/// Null where /proc/meminfo does not say.
pub fn available() ?u64 {
    var text: [4096]u8 = undefined;
    const files = std.Io.Dir.cwd();
    const bytes = systemMemory(files.readFile(host_io.io, "/proc/meminfo", &text) catch return null, "MemAvailable:") orelse return null;
    const group = controlGroup(files.readFile(host_io.io, "/proc/self/cgroup", &text) catch return bytes) orelse return bytes;
    const groups = std.Io.Dir.openDirAbsolute(host_io.io, "/sys/fs/cgroup", .{}) catch return bytes;
    defer groups.close(host_io.io);
    return leftInGroups(groups, group, bytes);
}

/// Bytes nothing uses, not even the page cache: what this machine can hand out
/// before it has to take pages back from something. Null where /proc/meminfo
/// does not say.
pub fn unused() ?u64 {
    var text: [4096]u8 = undefined;
    return systemMemory(std.Io.Dir.cwd().readFile(host_io.io, "/proc/meminfo", &text) catch return null, "MemFree:");
}

/// The line of /proc/meminfo that starts with `name`, in bytes.
fn systemMemory(meminfo: []const u8, name: []const u8) ?u64 {
    var lines = std.mem.tokenizeScalar(u8, meminfo, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, name)) continue;
        var words = std.mem.tokenizeAny(u8, line[name.len..], " \t");
        const kib = std.fmt.parseUnsigned(u64, words.next() orelse return null, 10) catch return null;
        return std.math.mul(u64, kib, 1024) catch null;
    }
    return null;
}

/// This process's control group from /proc/self/cgroup, such as `/user.slice`;
/// null without cgroup v2.
fn controlGroup(text: []const u8) ?[]const u8 {
    var lines = std.mem.tokenizeScalar(u8, text, '\n');
    while (lines.next()) |line| if (std.mem.startsWith(u8, line, "0::/")) return line["0::".len..];
    return null;
}

/// `most`, or what the limits of the group `leaf` and of those around it leave
/// if that is less. A container may see only its own group, at the top of
/// `groups` and not under the name the kernel gives: the walk ends there.
fn leftInGroups(groups: std.Io.Dir, leaf: []const u8, most: u64) u64 {
    const none = std.math.maxInt(u64);
    var bytes = most;
    var group = leaf;
    while (true) : (group = std.fs.path.dirnamePosix(group) orelse return bytes) {
        var small: [64]u8 = undefined;
        // "max" stands for no limit. Above `high` the kernel slows a group down
        // instead of ending it.
        const limit = @min(number(groupFile(groups, group, "max", &small)) orelse none, number(groupFile(groups, group, "high", &small)) orelse none);
        if (limit == none) continue;
        const used = number(groupFile(groups, group, "current", &small)) orelse continue;
        // The file may be longer: the page cache's lines are among its first.
        var stat: [4096]u8 = undefined;
        bytes = @min(bytes, limit -| (used -| pageCache(groupFile(groups, group, "stat", &stat))));
    }
}

/// One of a control group's memory files, empty if there is none.
fn groupFile(groups: std.Io.Dir, group: []const u8, name: []const u8, buffer: []u8) []const u8 {
    var path: [4096 + 64]u8 = undefined;
    return groups.readFile(host_io.io, std.fmt.bufPrint(&path, ".{s}/memory.{s}", .{ group, name }) catch return "", buffer) catch "";
}

/// Bytes a control group could drop, from its memory.stat, as MemAvailable
/// counts them.
fn pageCache(stat: []const u8) u64 {
    var bytes: u64 = 0;
    var lines = std.mem.tokenizeScalar(u8, stat, '\n');
    while (lines.next()) |line| for ([_][]const u8{ "inactive_file ", "active_file " }) |name| {
        if (std.mem.startsWith(u8, line, name)) bytes +|= number(line[name.len..]) orelse 0;
    };
    return bytes;
}

fn number(text: []const u8) ?u64 {
    return std.fmt.parseUnsigned(u64, std.mem.trim(u8, text, " \n"), 10) catch null;
}

test "MemAvailable and MemFree are read from /proc/meminfo" {
    const text = "MemTotal:       95826700 kB\nMemFree:        35010220 kB\nMemAvailable:   85012344 kB\nBuffers:          301224 kB\n";
    try std.testing.expectEqual(@as(?u64, 85012344 * 1024), systemMemory(text, "MemAvailable:"));
    try std.testing.expectEqual(@as(?u64, 35010220 * 1024), systemMemory(text, "MemFree:"));
    try std.testing.expectEqual(@as(?u64, null), systemMemory("MemTotal: 95826700 kB\n", "MemAvailable:"));
    try std.testing.expectEqual(@as(?u64, null), systemMemory("MemAvailable: unknown\n", "MemAvailable:"));
    try std.testing.expectEqual(@as(?u64, null), systemMemory("", "MemAvailable:"));
}

test "a process's control group is the one of cgroup v2" {
    try std.testing.expectEqualStrings("/system.slice/zinc.service", controlGroup("0::/system.slice/zinc.service\n").?);
    try std.testing.expectEqualStrings("/", controlGroup("12:cpu:/x\n0::/\n").?);
    try std.testing.expectEqual(@as(?[]const u8, null), controlGroup("12:memory:/x\n"));
}

test "the group that leaves least counts, page cache aside" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(host_io.io, "outer/inner");
    const put = struct {
        fn put(dir: std.Io.Dir, path: []const u8, data: []const u8) !void {
            try dir.writeFile(host_io.io, .{ .sub_path = path, .data = data });
        }
    }.put;
    try put(tmp.dir, "outer/memory.max", "5000\n");
    try put(tmp.dir, "outer/memory.high", "max\n");
    try put(tmp.dir, "outer/memory.current", "1500\n");
    try put(tmp.dir, "outer/memory.stat", "anon 1000\nfile 450\ninactive_anon 7\ninactive_file 300\nactive_file 100\n");
    try put(tmp.dir, "outer/inner/memory.max", "max\n");
    try put(tmp.dir, "outer/inner/memory.high", "max\n");
    try std.testing.expectEqual(@as(u64, 3900), leftInGroups(tmp.dir, "/outer/inner", 10_000));
    try std.testing.expectEqual(@as(u64, 1000), leftInGroups(tmp.dir, "/outer/inner", 1000));
    try put(tmp.dir, "outer/inner/memory.high", "3000\n");
    try put(tmp.dir, "outer/inner/memory.current", "200\n");
    try std.testing.expectEqual(@as(u64, 2800), leftInGroups(tmp.dir, "/outer/inner", 10_000));
    try put(tmp.dir, "outer/inner/memory.current", "4000\n");
    try std.testing.expectEqual(@as(u64, 0), leftInGroups(tmp.dir, "/outer/inner", 10_000));
    // As in a container that sees its own group only.
    try std.testing.expectEqual(@as(u64, 10_000), leftInGroups(tmp.dir, "/host/container", 10_000));
    try put(tmp.dir, "memory.max", "2000\n");
    try put(tmp.dir, "memory.current", "500\n");
    try std.testing.expectEqual(@as(u64, 1500), leftInGroups(tmp.dir, "/host/container", 10_000));
}
