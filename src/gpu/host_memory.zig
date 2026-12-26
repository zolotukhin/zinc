//! How much system memory is left for this process to take.
//! @section Inference Runtime
const std = @import("std");
const host_io = @import("host_io");

/// Bytes a new allocation can have without swapping, page cache that can be
/// dropped included: what /proc/meminfo says, or the limits of this process's
/// control groups, such as a container's or a service's, where they leave less.
/// Null where /proc/meminfo does not say.
pub fn available() ?u64 {
    var text: [4096]u8 = undefined;
    var bytes = systemAvailable(contents("/proc/meminfo", &text) orelse return null) orelse return null;
    var group = controlGroup(contents("/proc/self/cgroup", &text) orelse return bytes) orelse return bytes;
    while (true) : (group = std.fs.path.dirnamePosix(group) orelse return bytes) {
        var small: [64]u8 = undefined;
        var stat: [4096]u8 = undefined;
        // "max" for a group without a limit.
        const limit = number(groupFile(group, "max", &small) orelse continue) orelse continue;
        const used = number(groupFile(group, "current", &small) orelse continue) orelse continue;
        bytes = @min(bytes, limit -| (used -| pageCache(groupFile(group, "stat", &stat) orelse continue)));
    }
}

/// One of a control group's memory files.
fn groupFile(group: []const u8, name: []const u8, buffer: []u8) ?[]const u8 {
    var path: [4096 + 64]u8 = undefined;
    return contents(std.fmt.bufPrint(&path, "/sys/fs/cgroup{s}/memory.{s}", .{ if (group.len == 1) "" else group, name }) catch return null, buffer);
}

/// The beginning of one of the kernel's files, as much as `buffer` holds.
fn contents(path: []const u8, buffer: []u8) ?[]const u8 {
    const file = std.Io.Dir.openFileAbsolute(host_io.io, path, .{}) catch return null;
    defer file.close(host_io.io);
    return buffer[0 .. file.readPositionalAll(host_io.io, buffer, 0) catch return null];
}

/// The MemAvailable line of /proc/meminfo in bytes.
fn systemAvailable(meminfo: []const u8) ?u64 {
    var lines = std.mem.tokenizeScalar(u8, meminfo, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "MemAvailable:")) continue;
        var words = std.mem.tokenizeAny(u8, line["MemAvailable:".len..], " \t");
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

/// Bytes of a control group's memory.stat that it can drop, as MemAvailable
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

test "MemAvailable is read from /proc/meminfo" {
    const text = "MemTotal:       95826700 kB\nMemFree:        35010220 kB\nMemAvailable:   85012344 kB\nBuffers:          301224 kB\n";
    try std.testing.expectEqual(@as(?u64, 85012344 * 1024), systemAvailable(text));
    try std.testing.expectEqual(@as(?u64, null), systemAvailable("MemTotal: 95826700 kB\n"));
    try std.testing.expectEqual(@as(?u64, null), systemAvailable("MemAvailable: unknown\n"));
    try std.testing.expectEqual(@as(?u64, null), systemAvailable(""));
}

test "a control group is found, and its page cache" {
    try std.testing.expectEqualStrings("/system.slice/zinc.service", controlGroup("0::/system.slice/zinc.service\n").?);
    try std.testing.expectEqualStrings("/", controlGroup("12:cpu:/x\n0::/\n").?);
    try std.testing.expectEqual(@as(?[]const u8, null), controlGroup("12:memory:/x\n"));
    try std.testing.expectEqual(@as(u64, 5), pageCache("anon 9\nfile 7\ninactive_file 3\nactive_file 2\ninactive_anon 8\n"));
    try std.testing.expectEqual(@as(?u64, 17179869184), number("17179869184\n"));
    try std.testing.expectEqual(@as(?u64, null), number("max\n"));
}

test "what is available never exceeds the machine's MemAvailable" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const bytes = available() orelse return error.SkipZigTest;
    var text: [4096]u8 = undefined;
    // Other processes move it between the two readings.
    try std.testing.expect(bytes <= systemAvailable(contents("/proc/meminfo", &text).?).? + (1 << 30));
}
