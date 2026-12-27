//! Kernel source shared by accelerator forwards because the context caches one module,
//! and the kernels that a build with -Dembed-kernels=true compiled from it.
//! @section CUDA Runtime
//!
//! The HIP compiler resolves the common kernels, Inkling's text kernels, and
//! Qwen4's kernels for a few rows and for its block drafter from this module,
//! including after a server model switch.
const std = @import("std");
const options = @import("build_options");
const files = @import("../shaders/cuda/sources.zig");
const shim = @import("../cuda/c.zig").shim;
const is_rocm = std.mem.eql(u8, options.backend, "rocm");

pub const source = joined(files.shared[0..if (is_rocm) files.shared.len else 1]);

/// The packed Muse Glimmer engine's, a module of its own.
pub const glimmer = joined(&files.glimmer);

/// Its picture encoder's.
pub const vision = joined(&files.vision);

/// Qwen4's picture encoder's.
pub const qwen4_vision = joined(&files.qwen4_vision);

fn joined(comptime names: []const []const u8) [:0]const u8 {
    comptime {
        var text: [:0]const u8 = "";
        for (names[1..]) |name| text = text ++ "\n" ++ @embedFile("../shaders/cuda/" ++ name);
        return @embedFile("../shaders/cuda/" ++ names[0]) ++ text;
    }
}

/// The GPU architectures whose kernels this build carries, every module's for
/// each, as tools/rocm_kernels.c compiled them.
const built_in = if (@hasDecl(options, "rocm_kernels")) options.rocm_kernels else [0][]const u8{};
const modules = .{
    .{ "rocm-kernels-", source },
    .{ "rocm-kernels-glimmer-", glimmer },
    .{ "rocm-kernels-vision-", vision },
    .{ "rocm-kernels-qwen4-vision-", qwen4_vision },
};

/// Let pipelines load the kernels this build carries instead of compiling them
/// at the first start. Call it once, before the first pipeline.
pub fn offerBuiltIn() void {
    inline for (built_in) |arch| inline for (modules) |module| {
        const kernels = @embedFile(module[0] ++ arch);
        shim.rocm_offer_kernels(std.fmt.comptimePrint("{s}", .{arch}), kernels.ptr, kernels.len);
    };
}

/// Whether this build carries the kernels for a GPU such as gfx1201. They start
/// with their source's fingerprint, by which rocm_shim.c picks them.
pub fn builtInFor(arch: []const u8) bool {
    inline for (built_in) |name| if (std.mem.eql(u8, name, arch)) {
        inline for (modules) |module| {
            const kernels = @embedFile(module[0] ++ name);
            if (std.mem.readInt(u64, kernels[0..8], .little) != std.hash.Fnv1a_64.hash(module[1])) return false;
        }
        return true;
    };
    return false;
}

test "a build carries the kernels of its own sources, or none" {
    inline for (built_in) |arch| try std.testing.expect(builtInFor(arch));
    try std.testing.expect(!builtInFor("gfx1100"));
}
