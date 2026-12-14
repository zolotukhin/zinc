//! GPU backend abstraction — comptime-resolved, zero runtime overhead.
//! macOS → Metal. Linux → ROCm/HIP by default on x86_64 when the ROCm development
//! headers are installed, Vulkan otherwise; `-Dbackend=` selects one explicitly.
//! @section Inference Runtime
const builtin = @import("builtin");
const std = @import("std");
const build_options = @import("build_options");

/// True when compiling for macOS (Metal backend).
pub const is_metal = builtin.os.tag == .macos;
/// True when compiling for Linux with the ROCm backend (AMD + HIP).
pub const is_rocm = builtin.os.tag == .linux and std.mem.eql(u8, build_options.backend, "rocm");
/// True when compiling for Linux with the native Intel backend on Level Zero
/// (bring-up). It runs kernels.cu's HIP dialect through the CUDA-family
/// orchestration, but none of ROCm's product features (Qwen4, Inkling, Q8 KV).
pub const is_level_zero = builtin.os.tag == .linux and std.mem.eql(u8, build_options.backend, "level_zero");
/// True for the CUDA-family orchestration shared by native CUDA, ROCm/HIP and Level Zero.
pub const is_cuda = builtin.os.tag == .linux and
    (std.mem.eql(u8, build_options.backend, "cuda") or is_rocm or is_level_zero);
/// True when compiling for Linux with the Vulkan backend (Intel Arc; legacy AMD path).
pub const is_vulkan = builtin.os.tag == .linux and !is_cuda;

// Backend-specific module imports, resolved at comptime.
// Only the active backend's code is compiled.
/// Platform-specific GPU device module (Metal / ROCm / CUDA / Vulkan).
pub const backend = if (is_metal)
    @import("../metal/device.zig")
else if (is_cuda)
    @import("../cuda/device.zig")
else
    @import("../vulkan/instance.zig");

/// Vulkan C bindings (empty struct off-Vulkan).
pub const vk = if (is_vulkan) @import("../vulkan/vk.zig") else struct {};
/// Device buffer allocation + H2D/D2H staging (ROCm/CUDA / Vulkan).
pub const buffer_mod = if (is_cuda)
    @import("../cuda/buffer.zig")
else if (is_vulkan)
    @import("../vulkan/buffer.zig")
else
    struct {};
/// Compute pipeline creation (HIP hipRTC / CUDA NVRTC / Vulkan).
pub const pipeline_mod = if (is_cuda)
    @import("../cuda/pipeline.zig")
else if (is_vulkan)
    @import("../vulkan/pipeline.zig")
else
    struct {};
/// Command/stream recording (HIP/CUDA streams and events / Vulkan command buffers).
pub const command_mod = if (is_cuda)
    @import("../cuda/command.zig")
else if (is_vulkan)
    @import("../vulkan/command.zig")
else
    struct {};
/// GPU detection / tuning (Vulkan only for now; ROCm/CUDA caps come from device.zig).
pub const gpu_detect_mod = if (is_vulkan) @import("../vulkan/gpu_detect.zig") else struct {};

test "backend selection is correct for this platform" {
    if (builtin.os.tag == .macos) {
        try std.testing.expect(is_metal);
        try std.testing.expect(!is_vulkan);
    } else if (builtin.os.tag == .linux) {
        try std.testing.expect(is_vulkan != is_cuda);
        try std.testing.expect(!is_metal);
    }
}
