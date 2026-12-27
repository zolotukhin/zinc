//! Installed model inventory for accelerator HTTP model switching.
//! @section API Server
//!
//! Only the startup model's directory and curated managed-cache locations are
//! inspected. Clients select an advertised ID; they never supply a load path.
const std = @import("std");
const host_io = @import("host_io");
const catalog = @import("../model/catalog.zig");
const managed = @import("../model/managed.zig");

pub const DeviceBudget = struct {
    bytes: u64,
    profile: []const u8 = "",
    backend: ?catalog.CatalogBackend = std.meta.stringToEnum(catalog.CatalogBackend, @import("build_options").backend),
};

pub const Entry = struct {
    id: []const u8 = "",
    display_name: []const u8 = "",
    path: []const u8 = "",
    homepage_url: []const u8 = "",
    family: []const u8 = "",
    quantization: []const u8 = "",
    size_bytes: u64 = 0,
    required_vram_bytes: u64 = 0,
    preferred_context_length: ?u32 = null,
    installed: bool = true,
    managed: bool = false,
    can_activate: bool = true,
    supported_on_current_gpu: bool = true,
    fits_current_gpu: bool = true,
    fit_source: []const u8 = "estimate",

    fn deinit(self: *Entry, allocator: std.mem.Allocator) void {
        inline for (.{ "id", "display_name", "path", "homepage_url", "family", "quantization" }) |field| allocator.free(@field(self, field));
        self.* = .{};
    }
};

pub const Inventory = struct {
    allocator: std.mem.Allocator,
    entries: std.ArrayList(Entry) = .empty,
    /// Borrows the ID owned by the startup entry in `entries`.
    initial_model_id: []const u8 = "",

    pub fn init(allocator: std.mem.Allocator, initial_path: []const u8, budget: DeviceBudget) !Inventory {
        return collect(allocator, initial_path, budget, true);
    }

    /// `include_managed` permits hermetic filesystem tests without inspecting
    /// the user's cache. Production calls `init` and includes installed models.
    pub fn collect(allocator: std.mem.Allocator, initial_path: []const u8, budget: DeviceBudget, include_managed: bool) !Inventory {
        var paths: std.ArrayList([]const u8) = .empty;
        defer {
            for (paths.items) |path| allocator.free(path);
            paths.deinit(allocator);
        }
        if (include_managed) {
            for (catalog.entries) |entry| {
                const path = managed.resolveInstalledModelPath(entry.id, allocator) catch |err| switch (err) {
                    error.OutOfMemory => return err,
                    else => continue,
                };
                paths.append(allocator, path) catch |err| {
                    allocator.free(path);
                    return err;
                };
            }
        }
        return collectPaths(allocator, initial_path, budget, paths.items);
    }

    fn collectPaths(allocator: std.mem.Allocator, initial_path: []const u8, budget: DeviceBudget, managed_paths: []const []const u8) !Inventory {
        var self = Inventory{ .allocator = allocator };
        errdefer self.deinit();
        const absolute = try std.Io.Dir.cwd().realPathFileAlloc(host_io.io, initial_path, allocator);
        defer allocator.free(absolute);
        // Resolve directory traversal from the canonical target while retaining
        // the operator path long enough to recognize a managed catalog ID.
        try self.addFile(initial_path, budget, false, true);
        if (self.entries.items.len == 0) return error.InvalidInitialModel;
        self.initial_model_id = self.entries.items[0].id;

        // Explicit startup selection wins. For every other ID, an installed
        // managed model wins over a same-named file discovered beside it.
        // This keeps stale copies from shadowing release-pinned cache entries.
        for (managed_paths) |path| {
            self.addFile(path, budget, true, false) catch |err| switch (err) {
                error.OutOfMemory => return err,
                else => continue,
            };
        }

        const parent = std.fs.path.dirname(absolute) orelse return error.InvalidInitialModel;
        var dir = try std.Io.Dir.openDirAbsolute(host_io.io, parent, .{ .iterate = true });
        defer dir.close(host_io.io);
        var iterator = dir.iterate();
        while (try iterator.next(host_io.io)) |item| {
            if (item.kind != .file or !isGguf(item.name) or isCompanion(item.name)) continue;
            const path = try std.fs.path.join(allocator, &.{ parent, item.name });
            defer allocator.free(path);
            try self.addFile(path, budget, false, false);
        }
        return self;
    }

    pub fn deinit(self: *Inventory) void {
        for (self.entries.items) |*entry| entry.deinit(self.allocator);
        self.entries.deinit(self.allocator);
        self.initial_model_id = "";
    }

    /// Exact lookup only: strings resembling paths have no special meaning.
    pub fn find(self: *const Inventory, id: []const u8) ?*const Entry {
        for (self.entries.items) |*entry| if (std.mem.eql(u8, entry.id, id)) return entry;
        return null;
    }

    fn addFile(self: *Inventory, path: []const u8, budget: DeviceBudget, is_managed: bool, is_initial: bool) !void {
        // The operator's explicit startup path may be an extensionless cache
        // blob (including the target of a .gguf symlink). Only discovery of
        // additional files depends on the suffix; metadata validation still
        // decides whether the startup file is a supported GGUF.
        if (!is_initial and !isGguf(std.fs.path.basename(path))) return;
        const canonical = try std.Io.Dir.cwd().realPathFileAlloc(host_io.io, path, self.allocator);
        defer self.allocator.free(canonical);
        // Curated cache links and explicit startup links are operator-selected.
        // Arbitrary symlink siblings remain excluded by directory iteration and
        // the no-follow regular-file check.
        const size = regularFileSize(if (is_initial or is_managed) canonical else path) catch return;
        for (self.entries.items) |*entry| if (std.mem.eql(u8, entry.path, canonical)) {
            // A server can start with an installed model, as `--model-id` does.
            entry.managed = entry.managed or is_managed;
            return;
        };
        const known = catalog.findForLoadedModel(null, path, "") orelse catalog.findForLoadedModel(null, canonical, "");
        var entry = Entry{};
        errdefer entry.deinit(self.allocator);
        entry.id = if (known) |model| try self.allocator.dupe(u8, model.id) else blk: {
            var digest: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(canonical, &digest, .{});
            break :blk try std.fmt.allocPrint(self.allocator, "local-{s}", .{std.fmt.bytesToHex(digest[0..12], .lower)});
        };
        // Keep the explicit startup entry or earlier managed selection. Either
        // ID always resolves to one immutable, recorded canonical path.
        if (self.find(entry.id) != null) {
            entry.deinit(self.allocator);
            return;
        }
        entry.display_name = try self.allocator.dupe(u8, if (known) |model| model.display_name else std.fs.path.basename(canonical));
        entry.path = try self.allocator.dupe(u8, canonical);
        entry.homepage_url = try self.allocator.dupe(u8, if (known) |model| model.homepage_url else "");
        entry.family = try self.allocator.dupe(u8, if (known) |model| model.family else "");
        entry.quantization = try self.allocator.dupe(u8, if (known) |model| model.quantization else "");
        entry.size_bytes = size;
        var reduced_memory = false;
        if (known) |model| {
            if (budget.backend) |backend| {
                // A board that runs the model on the reduced-memory path
                // advertises that path's tested context. Otherwise a switch to
                // a model with its own ROCm default (1,048,576 for Qwen4; 262,144
                // for Qwen 3.5-3.8, Gemma 4 and Muse Glimmer) uses it rather
                // than the startup model's context, as `nativeDefaultContextFor`
                // does, and the server fits it to the card at load (main.zig
                // fittedServePlan) where that model's memory is modelled.
                reduced_memory = budget.bytes >= catalog.rocm_16gb_board_min_bytes and catalog.rocm16GbContext(model.*, budget.profile, backend) != null;
                const reduced_context = if (reduced_memory) catalog.rocm16GbFileContext(model.*, size) else null;
                entry.preferred_context_length = reduced_context orelse catalog.nativeDefaultContext(model.*, backend);
            }
        }
        entry.required_vram_bytes = if (reduced_memory)
            catalog.rocm_16gb_required_free_bytes
        else if (known) |model|
            model.required_vram_bytes
        else
            size;
        entry.fits_current_gpu = budget.bytes == 0 or entry.required_vram_bytes <= budget.bytes;
        entry.fit_source = if (known != null) "catalog" else "estimate";
        // An unrecognized sibling is not implicitly validated merely because
        // its extension is GGUF. The explicit startup selection is validated
        // before any resources are loaded.
        entry.supported_on_current_gpu = is_initial or (if (known) |model| backendMatches(model.*, budget.backend) else false);
        entry.can_activate = entry.supported_on_current_gpu;
        entry.managed = is_managed;
        try self.entries.append(self.allocator, entry);
    }
};

fn backendMatches(entry: catalog.CatalogEntry, target: ?catalog.CatalogBackend) bool {
    const backend = target orelse return false;
    return entry.tested_backend == null or entry.tested_backend.? == backend;
}

fn isGguf(name: []const u8) bool {
    return name.len > 5 and std.ascii.eqlIgnoreCase(name[name.len - 5 ..], ".gguf");
}

/// MTP draft blocks, block drafters and picture encoders sit beside their model
/// (a managed `mtp.gguf`, `dflash.gguf` or `vision.gguf`, upstream's
/// `mtp-<model>.gguf`, `dflash-<model>.gguf`, `dflash2-<model>.gguf` or
/// `mmproj-<model>.gguf`) and cannot be loaded on their own.
fn isCompanion(name: []const u8) bool {
    for (catalog.companion_file_names) |installed|
        if (std.mem.eql(u8, name, installed)) return true;
    for ([_][]const u8{ "mtp-", "dflash-", "dflash2-", "mmproj-" }) |prefix|
        if (std.ascii.startsWithIgnoreCase(name, prefix)) return true;
    return false;
}

/// Iteration checks the directory entry itself, so a symlink named `*.gguf`
/// cannot add a model from outside the authorized directory/cache locations.
fn regularFileSize(path: []const u8) !u64 {
    const parent = std.fs.path.dirname(path) orelse return error.InvalidPath;
    var dir = try std.Io.Dir.cwd().openDir(host_io.io, parent, .{ .iterate = true });
    defer dir.close(host_io.io);
    const name = std.fs.path.basename(path);
    var iterator = dir.iterate();
    while (try iterator.next(host_io.io)) |item| {
        if (!std.mem.eql(u8, item.name, name)) continue;
        if (item.kind != .file) return error.NotRegularFile;
        const stat = try dir.statFile(host_io.io, name, .{ .follow_symlinks = false });
        if (stat.kind != .file) return error.NotRegularFile;
        return stat.size;
    }
    return error.FileNotFound;
}

test "accelerator inventory discovers installed siblings without following symlinks or directories" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(host_io.io, .{ .sub_path = "start.gguf", .data = "weights" });
    try tmp.dir.writeFile(host_io.io, .{ .sub_path = "Other.GGUF", .data = "other" });
    try tmp.dir.writeFile(host_io.io, .{ .sub_path = "notes.txt", .data = "ignore" });
    try tmp.dir.createDir(host_io.io, "nested.gguf", .default_dir);
    try tmp.dir.symLink(host_io.io, "start.gguf", "alias.gguf", .{});
    const path = try tmp.dir.realPathFileAlloc(host_io.io, "start.gguf", allocator);
    defer allocator.free(path);
    var inventory = try Inventory.collect(allocator, path, .{ .bytes = 64 }, false);
    defer inventory.deinit();
    try std.testing.expectEqual(@as(usize, 2), inventory.entries.items.len);
    const initial = inventory.find(inventory.initial_model_id).?;
    try std.testing.expectEqualStrings("start.gguf", initial.display_name);
    try std.testing.expectEqualStrings(path, initial.path);
    try std.testing.expect(initial.fits_current_gpu);
    try std.testing.expect(inventory.find("../start.gguf") == null);
    try std.testing.expect(inventory.find(path) == null);
    try std.testing.expect(inventory.find("start.gguf") == null);
    for (inventory.entries.items) |entry| {
        if (std.mem.eql(u8, entry.display_name, "Other.GGUF")) {
            try std.testing.expect(!entry.can_activate);
            try std.testing.expect(!entry.supported_on_current_gpu);
            try std.testing.expectEqualStrings("estimate", entry.fit_source);
        }
    }
}

test "accelerator inventory matches curated names and preserves fit metadata" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const known = catalog.find("qwen38-27b-q4k-m").?;
    try tmp.dir.writeFile(host_io.io, .{ .sub_path = known.file_name, .data = "fixture" });
    const path = try tmp.dir.realPathFileAlloc(host_io.io, known.file_name, allocator);
    defer allocator.free(path);
    var inventory = try Inventory.collect(allocator, path, .{ .bytes = 1024 }, false);
    defer inventory.deinit();
    try std.testing.expectEqual(@as(usize, 1), inventory.entries.items.len);
    const entry = inventory.find(known.id).?;
    try std.testing.expectEqualStrings(known.display_name, entry.display_name);
    try std.testing.expectEqualStrings(known.homepage_url, entry.homepage_url);
    try std.testing.expectEqual(known.required_vram_bytes, entry.required_vram_bytes);
    try std.testing.expect(!entry.fits_current_gpu);
    try std.testing.expectEqualStrings(known.id, inventory.initial_model_id);
    try std.testing.expect(entry.can_activate);
    try std.testing.expectEqualStrings("catalog", entry.fit_source);
}

test "accelerator inventory does not discover models recursively" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(host_io.io, .{ .sub_path = "start.gguf", .data = "fixture" });
    try tmp.dir.createDir(host_io.io, "subdir", .default_dir);
    try tmp.dir.writeFile(host_io.io, .{ .sub_path = "subdir/hidden.gguf", .data = "hidden" });
    const path = try tmp.dir.realPathFileAlloc(host_io.io, "start.gguf", allocator);
    defer allocator.free(path);
    var inventory = try Inventory.collect(allocator, path, .{ .bytes = 0 }, false);
    defer inventory.deinit();
    try std.testing.expectEqual(@as(usize, 1), inventory.entries.items.len);
}

test "explicit startup symlink may resolve to an extensionless model blob" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(host_io.io, .{ .sub_path = "model-blob", .data = "fixture" });
    try tmp.dir.writeFile(host_io.io, .{ .sub_path = "unselected-blob", .data = "ignore" });
    try tmp.dir.symLink(host_io.io, "model-blob", "selected.gguf", .{});
    const parent = try tmp.dir.realPathFileAlloc(host_io.io, ".", allocator);
    defer allocator.free(parent);
    const selected = try std.fs.path.join(allocator, &.{ parent, "selected.gguf" });
    defer allocator.free(selected);
    var inventory = try Inventory.collect(allocator, selected, .{ .bytes = 0 }, false);
    defer inventory.deinit();
    try std.testing.expectEqual(@as(usize, 1), inventory.entries.items.len);
    const initial = inventory.find(inventory.initial_model_id).?;
    try std.testing.expectEqualStrings("model-blob", std.fs.path.basename(initial.path));
    try std.testing.expect(initial.can_activate);
}

fn allocationFixture(allocator: std.mem.Allocator, path: []const u8) !void {
    var inventory = try Inventory.collect(allocator, path, .{ .bytes = 0 }, false);
    defer inventory.deinit();
    try std.testing.expectEqual(@as(usize, 1), inventory.entries.items.len);
}

test "accelerator inventory cleans partial allocations and duplicate catalog ids" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const known = catalog.find("qwen38-27b-q4k-m").?;
    try tmp.dir.writeFile(host_io.io, .{ .sub_path = known.file_name, .data = "fixture" });
    // Compact punctuation matching maps both files to the same advertised ID.
    try tmp.dir.writeFile(host_io.io, .{ .sub_path = "Qwen3_8-27B-Q4_K_M.gguf", .data = "duplicate" });
    const path = try tmp.dir.realPathFileAlloc(host_io.io, known.file_name, allocator);
    defer allocator.free(path);
    try std.testing.checkAllAllocationFailures(allocator, allocationFixture, .{path});
}

test "managed cache links take precedence over stale discovered siblings" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const start = catalog.find("qwen38-27b-q4k-m").?;
    const other = catalog.find("gemma4-31b-q4k-m").?;
    try tmp.dir.writeFile(host_io.io, .{ .sub_path = start.file_name, .data = "startup" });
    try tmp.dir.writeFile(host_io.io, .{ .sub_path = other.file_name, .data = "stale" });
    try tmp.dir.writeFile(host_io.io, .{ .sub_path = "pinned-blob", .data = "current-pinned-bytes" });
    try tmp.dir.createDir(host_io.io, other.id, .default_dir);
    const link = try std.fs.path.join(allocator, &.{ other.id, "model.gguf" });
    defer allocator.free(link);
    try tmp.dir.symLink(host_io.io, "../pinned-blob", link, .{});
    const initial = try tmp.dir.realPathFileAlloc(host_io.io, start.file_name, allocator);
    defer allocator.free(initial);
    const parent = std.fs.path.dirname(initial).?;
    const managed_path = try std.fs.path.join(allocator, &.{ parent, link });
    defer allocator.free(managed_path);
    var inventory = try Inventory.collectPaths(allocator, initial, .{ .bytes = 0 }, &.{managed_path});
    defer inventory.deinit();
    const selected = inventory.find(other.id).?;
    try std.testing.expect(selected.managed);
    try std.testing.expectEqual(@as(u64, "current-pinned-bytes".len), selected.size_bytes);
    try std.testing.expectEqualStrings("pinned-blob", std.fs.path.basename(selected.path));
    try std.testing.expectEqualStrings(start.id, inventory.initial_model_id);
}

test "explicit managed startup keeps its catalog id when the cache link targets a blob" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const known = catalog.find("qwen38-27b-q4k-m").?;
    try tmp.dir.writeFile(host_io.io, .{ .sub_path = "pinned-blob", .data = "fixture" });
    try tmp.dir.createDir(host_io.io, known.id, .default_dir);
    const link = try std.fs.path.join(allocator, &.{ known.id, "model.gguf" });
    defer allocator.free(link);
    try tmp.dir.symLink(host_io.io, "../pinned-blob", link, .{});
    const blob = try tmp.dir.realPathFileAlloc(host_io.io, "pinned-blob", allocator);
    defer allocator.free(blob);
    const path = try std.fs.path.join(allocator, &.{ std.fs.path.dirname(blob).?, link });
    defer allocator.free(path);
    for ([_][]const []const u8{ &.{}, &.{path} }) |installed| {
        var inventory = try Inventory.collectPaths(allocator, path, .{ .bytes = 0 }, installed);
        defer inventory.deinit();
        try std.testing.expectEqualStrings(known.id, inventory.initial_model_id);
        const startup = inventory.find(known.id).?;
        try std.testing.expectEqualStrings(blob, startup.path);
        // Only an installed model gets advice about `zinc model pull`.
        try std.testing.expectEqual(installed.len > 0, startup.managed);
    }
}

test "companion files beside a model are not offered as models" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    for ([_][]const u8{ "model.gguf", "mtp.gguf", "mtp-Qwen4-35B-A3B-Q8_0.gguf", "dflash.gguf", "dflash2-Qwen4-35B-A3B-Q8_0.gguf", "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "vision.gguf", "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf", "other.gguf" }) |name|
        try tmp.dir.writeFile(host_io.io, .{ .sub_path = name, .data = "fixture" });
    const path = try tmp.dir.realPathFileAlloc(host_io.io, "model.gguf", allocator);
    defer allocator.free(path);
    var inventory = try Inventory.collect(allocator, path, .{ .bytes = 0 }, false);
    defer inventory.deinit();
    try std.testing.expectEqual(@as(usize, 2), inventory.entries.items.len);
    for (inventory.entries.items) |entry| try std.testing.expect(!isCompanion(std.fs.path.basename(entry.path)));
}

test "a native switch to Qwen4 uses its own 1M default context" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const qwen4 = catalog.find("qwen4-35b-a3b-q4k-m").?;
    const other = catalog.find("muse-glimmer-30b-q4k-m").?;
    for ([_]catalog.CatalogEntry{ qwen4.*, other.* }) |entry|
        try tmp.dir.writeFile(host_io.io, .{ .sub_path = entry.file_name, .data = "fixture" });
    const path = try tmp.dir.realPathFileAlloc(host_io.io, other.file_name, allocator);
    defer allocator.free(path);
    const board = DeviceBudget{ .bytes = 32 * 1024 * 1024 * 1024, .profile = "amd-rdna4-32gb", .backend = .rocm };
    var inventory = try Inventory.collect(allocator, path, board, false);
    defer inventory.deinit();
    const entry = inventory.find(qwen4.id).?;
    try std.testing.expectEqual(@as(?u32, 1048576), entry.preferred_context_length);
    try std.testing.expect(entry.fits_current_gpu and entry.supported_on_current_gpu);
    try std.testing.expectEqual(@as(?u32, 524288), inventory.find(other.id).?.preferred_context_length);
    // CUDA keeps its 2,048-token default (`nativeDefaultContextFor`).
    var cuda = try Inventory.collect(allocator, path, .{ .bytes = board.bytes, .profile = "nvidia-cuda", .backend = .cuda }, false);
    defer cuda.deinit();
    try std.testing.expectEqual(@as(?u32, null), cuda.find(qwen4.id).?.preferred_context_length);
    var vulkan = try Inventory.collect(allocator, path, .{ .bytes = board.bytes, .profile = board.profile, .backend = .vulkan }, false);
    defer vulkan.deinit();
    try std.testing.expect(!vulkan.find(qwen4.id).?.supported_on_current_gpu);
    try std.testing.expectEqual(@as(?u32, null), vulkan.find(qwen4.id).?.preferred_context_length);
}

test "the ROCm inventory advertises the tested context and fit independently of the startup model" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const qwen = catalog.find("qwen38-27b-q4k-m").?;
    const muse = catalog.find("muse-glimmer-30b-q4k-m").?;
    for ([_]catalog.CatalogEntry{ qwen.*, muse.* }) |entry|
        try tmp.dir.writeFile(host_io.io, .{ .sub_path = entry.file_name, .data = "fixture" });
    const path = try tmp.dir.realPathFileAlloc(host_io.io, qwen.file_name, allocator);
    defer allocator.free(path);
    const board = DeviceBudget{ .bytes = catalog.rocm_16gb_board_min_bytes, .profile = "amd-rdna4-16gb", .backend = .rocm };
    var inventory = try Inventory.collect(allocator, path, board, false);
    defer inventory.deinit();
    // The reduced-memory path's tested 12,288 tokens win over Qwen 3.8's
    // 262,144-token default on a 16 GB board.
    for ([_][]const u8{ qwen.id, muse.id }, [_]u32{ 12288, 524288 }) |id, context| {
        const entry = inventory.find(id).?;
        try std.testing.expectEqual(@as(?u32, context), entry.preferred_context_length);
        try std.testing.expect(entry.fits_current_gpu);
    }
    // A 32 GB board advertises the default.
    var full = try Inventory.collect(allocator, path, .{ .bytes = 32 * 1024 * 1024 * 1024, .profile = "amd-rdna4-32gb", .backend = .rocm }, false);
    defer full.deinit();
    try std.testing.expectEqual(@as(?u32, 262144), full.find(qwen.id).?.preferred_context_length);
    try std.testing.expectEqual(@as(?u32, 524288), full.find(muse.id).?.preferred_context_length);
    var vulkan = try Inventory.collect(allocator, path, .{ .bytes = board.bytes, .profile = board.profile, .backend = .vulkan }, false);
    defer vulkan.deinit();
    try std.testing.expectEqual(@as(?u32, null), vulkan.find(qwen.id).?.preferred_context_length);
    try std.testing.expect(!vulkan.find(qwen.id).?.fits_current_gpu);
}
