//! `zinc upgrade`: move an installer-managed ZINC to another published release.
//! @section CLI & Entrypoints
//!
//! The release's own `install.sh` does the installing. It verifies the archive
//! checksum, the file inventory and the binary's identity, switches versions
//! atomically and keeps the previous release for `--rollback`. This command
//! only finds the installation this binary belongs to, picks the release,
//! downloads that release's installer and runs it with the same backend and
//! directories. Source checkouts and Nix profiles are left to their own tools.
const std = @import("std");
const builtin = @import("builtin");
const build_info = @import("build_info.zig");
const host_io = @import("host_io");

const repo = "zolotukhin/zinc";
const default_download_base = "https://github.com/" ++ repo ++ "/releases/download";
const latest_release_url = "https://github.com/" ++ repo ++ "/releases/latest";
const latest_tag_prefix = "https://github.com/" ++ repo ++ "/releases/tag/";
const installer_shebang = "#!/usr/bin/env bash\n";
const installer_size_limit = 1 << 20;
const redirect_buffer_len = 8192;

pub const Options = struct {
    /// Report whether a newer release exists; install nothing.
    check_only: bool = false,
    /// Switch back to the release that was active before the last install.
    rollback: bool = false,
    /// Install this release (for example `v0.3.1`) instead of the latest stable one.
    tag: ?[]const u8 = null,
};

pub const Installation = union(enum) {
    /// `<root>/zinc-v<version>-<target>/bin/zinc`, laid out by install.sh.
    managed: struct { root: []const u8, tree: []const u8 },
    /// `<checkout>/zig-out/bin/zinc` built from a source checkout.
    source: []const u8,
    nix,
    unknown,
};

/// Classify the installation that owns the executable at `exe_path`, which
/// must already be resolved through symlinks. Returned paths are slices of
/// `exe_path`.
pub fn classify(exe_path: []const u8) Installation {
    if (std.mem.startsWith(u8, exe_path, "/nix/store/")) return .nix;
    const bin = std.fs.path.dirname(exe_path) orelse return .unknown;
    if (!std.mem.eql(u8, std.fs.path.basename(bin), "bin")) return .unknown;
    const parent = std.fs.path.dirname(bin) orelse return .unknown;
    const parent_name = std.fs.path.basename(parent);
    if (std.mem.startsWith(u8, parent_name, "zinc-v") and existsUnder(parent, "INSTALL-METADATA")) {
        const root = std.fs.path.dirname(parent) orelse return .unknown;
        return .{ .managed = .{ .root = root, .tree = parent } };
    }
    if (std.mem.eql(u8, parent_name, "zig-out")) {
        const checkout = std.fs.path.dirname(parent) orelse return .unknown;
        if (existsUnder(checkout, "build.zig")) return .{ .source = checkout };
    }
    return .unknown;
}

fn existsUnder(dir: []const u8, name: []const u8) bool {
    var buffer: [std.fs.max_path_bytes]u8 = undefined;
    const joined = std.fmt.bufPrint(&buffer, "{s}/{s}", .{ dir, name }) catch return false;
    std.Io.Dir.accessAbsolute(host_io.io, joined, .{}) catch return false;
    return true;
}

/// The version of the active release, `<root>/current`, from the metadata the
/// installer validated when it switched to it. Null when it cannot be read.
fn activeVersion(allocator: std.mem.Allocator, root: []const u8) ?[]u8 {
    const path = std.fmt.allocPrint(allocator, "{s}/current/INSTALL-METADATA", .{root}) catch return null;
    defer allocator.free(path);
    const metadata = std.Io.Dir.cwd().readFileAlloc(host_io.io, path, allocator, .limited(4096)) catch return null;
    defer allocator.free(metadata);
    return versionFromMetadata(allocator, metadata);
}

fn versionFromMetadata(allocator: std.mem.Allocator, metadata: []const u8) ?[]u8 {
    var lines = std.mem.splitScalar(u8, metadata, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "version=")) continue;
        const version = line["version=".len..];
        if (parseSemver(version) == null or version[0] == 'v') return null;
        return allocator.dupe(u8, version) catch null;
    }
    return null;
}

const Semver = struct {
    major: u64,
    minor: u64,
    patch: u64,
    /// Empty for a stable release.
    pre: []const u8,
};

/// Parse `1.2.3`, `1.2.3-rc.1` or either with a `v` prefix; build metadata is ignored.
fn parseSemver(text: []const u8) ?Semver {
    var rest = if (std.mem.startsWith(u8, text, "v")) text[1..] else text;
    if (std.mem.indexOfScalar(u8, rest, '+')) |plus| rest = rest[0..plus];
    var pre: []const u8 = "";
    if (std.mem.indexOfScalar(u8, rest, '-')) |dash| {
        pre = rest[dash + 1 ..];
        if (pre.len == 0) return null;
        for (pre) |c| if (!(std.ascii.isAlphanumeric(c) or c == '.' or c == '-')) return null;
        rest = rest[0..dash];
    }
    var parts = std.mem.splitScalar(u8, rest, '.');
    var numbers: [3]u64 = undefined;
    for (&numbers) |*n| {
        const part = parts.next() orelse return null;
        if (part.len == 0 or (part.len > 1 and part[0] == '0')) return null;
        n.* = std.fmt.parseInt(u64, part, 10) catch return null;
    }
    if (parts.next() != null) return null;
    return .{ .major = numbers[0], .minor = numbers[1], .patch = numbers[2], .pre = pre };
}

/// A release tag the installer accepts: `v` followed by a semantic version.
pub fn isReleaseTag(text: []const u8) bool {
    return text.len > 1 and text[0] == 'v' and parseSemver(text) != null;
}

/// Order two versions by their core numbers; a prerelease sorts before its
/// release, and two prereleases compare as text.
fn compareVersions(a: Semver, b: Semver) std.math.Order {
    inline for (.{ "major", "minor", "patch" }) |field| {
        const order = std.math.order(@field(a, field), @field(b, field));
        if (order != .eq) return order;
    }
    if (a.pre.len == 0 and b.pre.len == 0) return .eq;
    if (a.pre.len == 0) return .gt;
    if (b.pre.len == 0) return .lt;
    return std.mem.order(u8, a.pre, b.pre);
}

/// The tag GitHub's `/releases/latest` redirect points at, or null when the
/// redirect does not name a stable release of this repository.
pub fn tagFromLatestRedirect(location: []const u8) ?[]const u8 {
    if (!std.mem.startsWith(u8, location, latest_tag_prefix)) return null;
    const tag = location[latest_tag_prefix.len..];
    const version = parseSemver(tag) orelse return null;
    if (!isReleaseTag(tag) or version.pre.len != 0) return null;
    return tag;
}

const Output = struct {
    buffer: [4096]u8 = undefined,
    writer: std.Io.File.Writer = undefined,

    fn init(self: *Output) *std.Io.Writer {
        self.writer = std.Io.File.stdout().writerStreaming(host_io.io, &self.buffer);
        return &self.writer.interface;
    }
};

/// Run `zinc upgrade`. Prints its own messages and returns the exit code.
pub fn run(allocator: std.mem.Allocator, options: Options) u8 {
    var out_state: Output = .{};
    const out = out_state.init();
    defer out.flush() catch {};
    return runTo(allocator, options, out) catch |err| {
        out.print("zinc upgrade: {s}\n", .{describeError(err)}) catch {};
        return 1;
    };
}

fn describeError(err: anyerror) []const u8 {
    return switch (err) {
        error.LatestReleaseUnavailable => "could not find the latest stable release on GitHub; name one, for example `zinc upgrade v0.3.1`",
        error.MirrorNeedsVersion => "ZINC_BASE_URL is set, so name the release to install, for example `zinc upgrade v0.3.1`",
        error.InstallerDownloadFailed => "could not download that release's installer; check the version and your connection",
        error.InstallerNotRecognized => "the downloaded installer does not look like ZINC's install.sh; nothing was changed",
        error.InstallerTooLarge => "the downloaded installer is larger than expected; nothing was changed",
        error.InstallerFailed => "the installer did not finish; its messages are above",
        error.NoPreviousRelease => "there is no previous release to roll back to",
        else => @errorName(err),
    };
}

fn runTo(allocator: std.mem.Allocator, options: Options, out: *std.Io.Writer) !u8 {
    if (builtin.os.tag != .linux and builtin.os.tag != .macos) {
        try out.writeAll("zinc upgrade supports Linux and macOS installations.\n");
        return 1;
    }
    const exe = try executablePath(allocator);
    defer allocator.free(exe);
    const installation = classify(exe);
    // "Installed" is the active release, which is this binary unless a
    // tree other than `current` was run directly.
    const active = switch (installation) {
        .managed => |m| activeVersion(allocator, m.root),
        else => null,
    };
    defer if (active) |version| allocator.free(version);
    const installed_text = active orelse build_info.version;
    const current = parseSemver(installed_text);

    if (options.check_only) return check(allocator, out, installed_text, current);

    const managed = switch (installation) {
        .managed => |m| m,
        .source => |checkout| {
            try out.print(
                \\This zinc was built from the source checkout at {s}.
                \\Update it there instead:
                \\  git -C {s} pull --ff-only
                \\  cd {s} && ./scripts/zig.sh build -Doptimize=ReleaseFast -Dbackend={s}
                \\
            , .{ checkout, checkout, checkout, build_info.backend });
            return 1;
        },
        .nix => {
            try out.writeAll("This zinc comes from a Nix profile or flake. Update it with Nix, for example `nix profile upgrade`.\n");
            return 1;
        },
        .unknown => {
            try out.print(
                \\This zinc ({s}) was not installed by ZINC's installer, so `zinc upgrade` cannot replace it.
                \\Install a release with install.sh: https://zolotukhin.ai/zinc/docs/getting-started/
                \\
            , .{exe});
            return 1;
        },
    };

    const download_base = host_io.getenv("ZINC_BASE_URL") orelse default_download_base;
    const mirror = host_io.getenv("ZINC_BASE_URL") != null;

    if (options.rollback) {
        if (!existsUnder(managed.root, "previous")) return error.NoPreviousRelease;
        const own_tag = try std.fmt.allocPrint(allocator, "v{s}", .{build_info.version});
        defer allocator.free(own_tag);
        try out.print("Rolling back from zinc {s} with the {s} installer.\n", .{ installed_text, own_tag });
        try out.flush();
        return runInstaller(allocator, out, download_base, own_tag, managed.root, true);
    }

    var latest_owned: ?[]u8 = null;
    defer if (latest_owned) |tag| allocator.free(tag);
    const tag = options.tag orelse blk: {
        if (mirror) return error.MirrorNeedsVersion;
        latest_owned = try latestStableTag(allocator);
        break :blk latest_owned.?;
    };
    const wanted = parseSemver(tag).?;

    if (current) |installed| switch (compareVersions(wanted, installed)) {
        .eq => {
            try out.print("zinc {s} ({s}) is already installed{s}.\n", .{ installed_text, build_info.backend, if (options.tag == null) ", the latest stable release" else "" });
            return 0;
        },
        .lt => try out.print("Installing {s}, older than the installed {s}.\n", .{ tag, installed_text }),
        .gt => try out.print("Upgrading zinc {s} to {s} ({s}).\n", .{ installed_text, tag, build_info.backend }),
    };
    try out.flush();
    const code = try runInstaller(allocator, out, download_base, tag, managed.root, false);
    if (code == 0) {
        try out.print(
            \\Restart any running zinc servers to use {s}. Cached models are kept.
            \\Undo with: zinc upgrade --rollback
            \\
        , .{tag});
    }
    return code;
}

fn check(allocator: std.mem.Allocator, out: *std.Io.Writer, installed_text: []const u8, current: ?Semver) !u8 {
    const latest = try latestStableTag(allocator);
    defer allocator.free(latest);
    const installed = current orelse {
        try out.print("The latest stable release is {s}; this build reports version {s}.\n", .{ latest, installed_text });
        return 0;
    };
    switch (compareVersions(parseSemver(latest).?, installed)) {
        .gt => try out.print("zinc {s} is available (installed: {s}). Run `zinc upgrade` to install it.\n", .{ latest, installed_text }),
        else => try out.print("zinc {s} is up to date (latest stable release: {s}).\n", .{ installed_text, latest }),
    }
    return 0;
}

fn executablePath(allocator: std.mem.Allocator) ![]u8 {
    const raw = try std.process.executablePathAlloc(host_io.io, allocator);
    defer allocator.free(raw);
    const resolved = try std.Io.Dir.realPathFileAbsoluteAlloc(host_io.io, raw, allocator);
    defer allocator.free(resolved);
    return allocator.dupe(u8, resolved);
}

fn latestStableTag(allocator: std.mem.Allocator) ![]u8 {
    var client: std.http.Client = .{ .allocator = allocator, .io = host_io.io };
    defer client.deinit();
    var req = client.request(.HEAD, try std.Uri.parse(latest_release_url), .{
        .redirect_behavior = .unhandled,
        .headers = .{ .user_agent = .{ .override = "zinc/" ++ build_info.version } },
    }) catch return error.LatestReleaseUnavailable;
    defer req.deinit();
    req.sendBodiless() catch return error.LatestReleaseUnavailable;
    var redirect_buffer: [redirect_buffer_len]u8 = undefined;
    const response = req.receiveHead(&redirect_buffer) catch return error.LatestReleaseUnavailable;
    if (response.head.status.class() != .redirect) return error.LatestReleaseUnavailable;
    const location = response.head.location orelse return error.LatestReleaseUnavailable;
    const tag = tagFromLatestRedirect(location) orelse return error.LatestReleaseUnavailable;
    return allocator.dupe(u8, tag);
}

fn downloadInstaller(allocator: std.mem.Allocator, url: []const u8) ![]u8 {
    var client: std.http.Client = .{ .allocator = allocator, .io = host_io.io };
    defer client.deinit();
    var req = client.request(.GET, try std.Uri.parse(url), .{
        .headers = .{
            .user_agent = .{ .override = "zinc/" ++ build_info.version },
            .accept_encoding = .{ .override = "identity" },
        },
    }) catch return error.InstallerDownloadFailed;
    defer req.deinit();
    req.sendBodiless() catch return error.InstallerDownloadFailed;
    var redirect_buffer: [redirect_buffer_len]u8 = undefined;
    var response = req.receiveHead(&redirect_buffer) catch return error.InstallerDownloadFailed;
    if (response.head.status != .ok) return error.InstallerDownloadFailed;
    const content_length = response.head.content_length;
    if (content_length) |total| if (total > installer_size_limit) return error.InstallerTooLarge;

    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(allocator);
    var transfer_buffer: [4096]u8 = undefined;
    var reader = response.reader(&transfer_buffer);
    var chunk: [4096]u8 = undefined;
    while (true) {
        // Reading past content-length panics in std.http; stop at the boundary.
        if (content_length) |total| if (body.items.len >= total) break;
        if (body.items.len > installer_size_limit) return error.InstallerTooLarge;
        const n = reader.readSliceShort(&chunk) catch return error.InstallerDownloadFailed;
        if (n == 0) break;
        try body.appendSlice(allocator, chunk[0..n]);
    }
    if (body.items.len > installer_size_limit) return error.InstallerTooLarge;
    if (!std.mem.startsWith(u8, body.items, installer_shebang) or
        std.mem.indexOf(u8, body.items, "zolotukhin/zinc") == null)
        return error.InstallerNotRecognized;
    return body.toOwnedSlice(allocator);
}

/// The directory holding a `zinc` symlink on PATH that points at this
/// installation, so the installer keeps updating the link the user runs.
fn linkedBinDir(allocator: std.mem.Allocator, root: []const u8) !?[]u8 {
    const path_env = host_io.getenv("PATH") orelse return null;
    const want = try std.fmt.allocPrint(allocator, "{s}/current/bin/zinc", .{root});
    defer allocator.free(want);
    var buffer: [std.fs.max_path_bytes]u8 = undefined;
    var link: [std.fs.max_path_bytes]u8 = undefined;
    var dirs = std.mem.splitScalar(u8, path_env, ':');
    while (dirs.next()) |dir| {
        if (dir.len == 0 or !std.fs.path.isAbsolute(dir)) continue;
        const candidate = std.fmt.bufPrint(&buffer, "{s}/zinc", .{dir}) catch continue;
        const n = std.Io.Dir.readLinkAbsolute(host_io.io, candidate, &link) catch continue;
        if (std.mem.eql(u8, link[0..n], want)) return try allocator.dupe(u8, dir);
    }
    return null;
}

fn runInstaller(
    allocator: std.mem.Allocator,
    out: *std.Io.Writer,
    download_base: []const u8,
    tag: []const u8,
    root: []const u8,
    rollback: bool,
) !u8 {
    const url = try std.fmt.allocPrint(allocator, "{s}/{s}/install.sh", .{ download_base, tag });
    defer allocator.free(url);
    try out.print("Downloading {s}\n", .{url});
    try out.flush();
    const script = try downloadInstaller(allocator, url);
    defer allocator.free(script);

    const script_path = try std.fmt.allocPrint(allocator, "{s}/.upgrade-install-{d}.sh", .{ root, std.c.getpid() });
    defer allocator.free(script_path);
    {
        const file = try std.Io.Dir.createFileAbsolute(host_io.io, script_path, .{ .exclusive = true });
        defer file.close(host_io.io);
        try file.writeStreamingAll(host_io.io, script);
    }
    defer std.Io.Dir.deleteFileAbsolute(host_io.io, script_path) catch {};

    const bin_dir = try linkedBinDir(allocator, root);
    defer if (bin_dir) |dir| allocator.free(dir);

    var argv: std.ArrayList([]const u8) = .empty;
    defer argv.deinit(allocator);
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |item| allocator.free(item);
        owned.deinit(allocator);
    }
    // env(1) adds these to the inherited environment, so ZINC_BASE_URL and
    // other installer overrides the user set still reach it.
    try argv.append(allocator, "/usr/bin/env");
    const settings = [_]struct { []const u8, ?[]const u8 }{
        .{ "ZINC_VERSION", if (rollback) null else tag },
        .{ "ZINC_BACKEND", build_info.backend },
        .{ "ZINC_INSTALL_DIR", root },
        .{ "ZINC_BIN_DIR", bin_dir },
    };
    for (settings) |setting| {
        const value = setting[1] orelse continue;
        const pair = try std.fmt.allocPrint(allocator, "{s}={s}", .{ setting[0], value });
        try owned.append(allocator, pair);
        try argv.append(allocator, pair);
    }
    try argv.appendSlice(allocator, &.{ "bash", script_path });
    if (rollback) try argv.append(allocator, "--rollback");

    var child = try std.process.spawn(host_io.io, .{ .argv = argv.items });
    const term = try child.wait(host_io.io);
    return switch (term) {
        .exited => |code| if (code == 0) 0 else error.InstallerFailed,
        else => error.InstallerFailed,
    };
}

test "release tags and semantic versions" {
    try std.testing.expect(isReleaseTag("v0.3.1"));
    try std.testing.expect(isReleaseTag("v1.0.0-rc.1"));
    try std.testing.expect(!isReleaseTag("0.3.1"));
    try std.testing.expect(!isReleaseTag("v0.3"));
    try std.testing.expect(!isReleaseTag("v01.2.3"));
    try std.testing.expect(!isReleaseTag("v0.3.1;rm"));
    try std.testing.expect(!isReleaseTag("v"));
    try std.testing.expect(parseSemver("dev") == null);

    const order = struct {
        fn of(a: []const u8, b: []const u8) std.math.Order {
            return compareVersions(parseSemver(a).?, parseSemver(b).?);
        }
    }.of;
    try std.testing.expectEqual(std.math.Order.gt, order("v0.3.2", "0.3.1"));
    try std.testing.expectEqual(std.math.Order.gt, order("v0.10.0", "0.9.9"));
    try std.testing.expectEqual(std.math.Order.eq, order("v0.3.1", "0.3.1+build.5"));
    try std.testing.expectEqual(std.math.Order.lt, order("v0.4.0-rc.1", "0.4.0"));
    try std.testing.expectEqual(std.math.Order.gt, order("v0.4.0-rc.2", "0.4.0-rc.1"));
    try std.testing.expectEqual(std.math.Order.lt, order("v0.2.0", "0.3.1"));
}

test "the active version comes from the installer's metadata" {
    const a = std.testing.allocator;
    const metadata = "format=1\nversion=0.3.1\ncommit=9f6f7c06c4fa31d5420f17df8b59e54e80a3223c\ntarget=linux-x86_64-rocm\n";
    const version = versionFromMetadata(a, metadata).?;
    defer a.free(version);
    try std.testing.expectEqualStrings("0.3.1", version);
    try std.testing.expect(versionFromMetadata(a, "format=1\nversion=v0.3.1\n") == null);
    try std.testing.expect(versionFromMetadata(a, "format=1\nversion=latest\n") == null);
    try std.testing.expect(versionFromMetadata(a, "") == null);
}

test "latest redirect names a stable tag of this repository" {
    try std.testing.expectEqualStrings("v0.3.1", tagFromLatestRedirect("https://github.com/zolotukhin/zinc/releases/tag/v0.3.1").?);
    try std.testing.expect(tagFromLatestRedirect("https://github.com/zolotukhin/zinc/releases/tag/v0.4.0-rc.1") == null);
    try std.testing.expect(tagFromLatestRedirect("https://github.com/someone/zinc/releases/tag/v9.0.0") == null);
    try std.testing.expect(tagFromLatestRedirect("https://github.com/zolotukhin/zinc/releases") == null);
    try std.testing.expect(tagFromLatestRedirect("https://github.com/zolotukhin/zinc/releases/tag/v0.3.1/../x") == null);
}

test "classify finds installer trees and source checkouts" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = host_io.io;
    try tmp.dir.createDirPath(io, "root/zinc-v0.3.1-linux-x86_64-rocm/bin");
    (try tmp.dir.createFile(io, "root/zinc-v0.3.1-linux-x86_64-rocm/INSTALL-METADATA", .{})).close(io);
    try tmp.dir.createDirPath(io, "checkout/zig-out/bin");
    (try tmp.dir.createFile(io, "checkout/build.zig", .{})).close(io);
    try tmp.dir.createDirPath(io, "loose/bin");
    try tmp.dir.createDirPath(io, "root/zinc-v0.2.0-linux-x86_64-rocm/bin");

    const base = try tmp.dir.realPathFileAlloc(io, ".", std.testing.allocator);
    defer std.testing.allocator.free(base);
    const a = std.testing.allocator;

    const managed_exe = try std.fmt.allocPrint(a, "{s}/root/zinc-v0.3.1-linux-x86_64-rocm/bin/zinc", .{base});
    defer a.free(managed_exe);
    switch (classify(managed_exe)) {
        .managed => |m| {
            try std.testing.expect(std.mem.endsWith(u8, m.root, "/root"));
            try std.testing.expect(std.mem.endsWith(u8, m.tree, "/zinc-v0.3.1-linux-x86_64-rocm"));
        },
        else => return error.TestUnexpectedResult,
    }

    const source_exe = try std.fmt.allocPrint(a, "{s}/checkout/zig-out/bin/zinc", .{base});
    defer a.free(source_exe);
    switch (classify(source_exe)) {
        .source => |checkout| try std.testing.expect(std.mem.endsWith(u8, checkout, "/checkout")),
        else => return error.TestUnexpectedResult,
    }

    // A tree without the installer's metadata is not managed.
    const bare_tree = try std.fmt.allocPrint(a, "{s}/root/zinc-v0.2.0-linux-x86_64-rocm/bin/zinc", .{base});
    defer a.free(bare_tree);
    try std.testing.expect(classify(bare_tree) == .unknown);

    const loose = try std.fmt.allocPrint(a, "{s}/loose/bin/zinc", .{base});
    defer a.free(loose);
    try std.testing.expect(classify(loose) == .unknown);
    try std.testing.expect(classify("/nix/store/abc-zinc-0.3.1/bin/zinc") == .nix);
}
