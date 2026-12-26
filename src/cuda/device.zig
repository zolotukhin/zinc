//! Shared native device wrapper for NVIDIA CUDA and AMD ROCm/HIP.
//!
//! Owns context initialization and capability queries used by the loader,
//! diagnostics and native inference runtime. The CudaDevice name is shared;
//! the selected C shim supplies CUDA or HIP operations.
//! @section CUDA Runtime
const std = @import("std");
const host_io = @import("host_io");
const shim = @import("c.zig").shim;
const LoadedCard = @import("loaded_card.zig").LoadedCard;
const is_rocm = std.mem.eql(u8, @import("build_options").backend, "rocm");

/// Capability snapshot queried once from the active CUDA device.
pub const CudaCapabilities = struct {
    /// major*10 + minor, e.g. 120 = sm_120 (Blackwell), 89 = sm_89 (Ada).
    compute_capability: u32,
    sm_count: u32,
    warp_size: u32,
    max_threads_per_block: u32,
    max_shared_mem_per_block: u32,
    total_memory: u64,
};

/// Whether the HIP kernels build for a native target. The module uses RDNA4's
/// integer matrix instructions and compiles as one, so on another Radeon
/// nothing in it would run. rocm_shim.c refuses to compile by the same rule.
pub fn rocmKernelsBuildFor(target: []const u8) bool {
    return std.mem.startsWith(u8, target, "gfx120");
}

test "the HIP kernels build for RDNA4 only" {
    for ([_][]const u8{ "gfx1200", "gfx1201", "gfx1201:sramecc-:xnack-" }) |t| try std.testing.expect(rocmKernelsBuildFor(t));
    for ([_][]const u8{ "gfx1036", "gfx1100", "gfx1151", "gfx1250", "gfx942", "" }) |t| try std.testing.expect(!rocmKernelsBuildFor(t));
}

/// The major and minor version of a HIP runtime, given hipRuntimeGetVersion's
/// number, if it is older than ROCm 10.2.0's. That one calls itself 7.17, and
/// ZINC runs on nothing older: the hipBLASLt of ROCm 7.2 returned wrong results
/// now and then. rocm_shim.c refuses to compile by the same rule. Without a
/// number (0) the device's own error is the one to show.
fn hipTooOld(version: u32) ?[2]u32 {
    if (version == 0 or version >= 71700000) return null;
    return .{ version / 10_000_000, version / 100_000 % 100 };
}

/// The installed HIP runtime's version if ZINC does not run on it. ROCm only.
pub fn rocmTooOld() ?[2]u32 {
    return hipTooOld(shim.rocm_runtime_version());
}

test "HIP runtimes before ROCm 10.2.0 are too old" {
    try std.testing.expectEqual([2]u32{ 7, 2 }, hipTooOld(70253211).?);
    try std.testing.expectEqual([2]u32{ 7, 16 }, hipTooOld(71699999).?);
    for ([_]u32{ 0, 71700000, 71726434, 80000000 }) |version| try std.testing.expectEqual(null, hipTooOld(version));
}

/// What the programs on the card of `ctx` hold now. HIP counts only compute
/// programs, the driver a desktop too.
pub fn loadedCardOf(ctx: ?*shim.CudaCtx) LoadedCard {
    const free = if (ctx) |c| shim.cuda_free_memory(c) else 0;
    if (comptime !is_rocm) return .{ .unused = free };
    const unused = @min(free, shim.cuda_total_memory(ctx) -| shim.rocm_memory_in_use(ctx));
    return .{ .unused = unused, .others = free - unused };
}

/// Active CUDA device wrapper plus capability metadata used by the backend.
pub const CudaDevice = struct {
    ctx: ?*shim.CudaCtx,
    caps: CudaCapabilities,
    device_index: u32,
    allocator: std.mem.Allocator,

    /// Initialize a specific CUDA device by index and query its capabilities.
    /// @param allocator Allocator stored for future use by the backend.
    /// @param device_index Zero-based CUDA device ordinal.
    /// @returns Initialised `CudaDevice` with a live context, or `error.CudaInitFailed` if the shim rejects the index.
    pub fn init(allocator: std.mem.Allocator, device_index: u32) !CudaDevice {
        const ctx = shim.cuda_init(@intCast(device_index));
        if (ctx == null) return error.CudaInitFailed;
        return .{
            .ctx = ctx,
            .caps = queryCaps(ctx),
            .device_index = device_index,
            .allocator = allocator,
        };
    }

    /// Initialize the highest-compute-capability device (prefer 5090 over 4090).
    /// Probes up to 16 device indices, selects the one with the largest compute capability
    /// value, then opens a final context on that device via `init`.
    /// @param allocator Forwarded to `init` for the selected device.
    /// @returns Initialised `CudaDevice` for the best device, or `error.CudaNoDevice` if no device is found.
    pub fn initBest(allocator: std.mem.Allocator) !CudaDevice {
        // Allow explicit device override (e.g. ZINC_CUDA_DEVICE=1 for 4090)
        if (host_io.getenv("ZINC_CUDA_DEVICE")) |dev_str| {
            if (std.fmt.parseInt(u32, dev_str, 10)) |dev_idx| {
                return init(allocator, dev_idx);
            } else |_| {}
        }
        var best_index: i64 = -1;
        var best_cc: u32 = 0;
        var idx: u32 = 0;
        while (idx < 16) : (idx += 1) {
            const ctx = shim.cuda_init(@intCast(idx));
            if (ctx == null) break;
            const cc = shim.cuda_compute_capability(ctx);
            if (cc > best_cc) {
                best_cc = cc;
                best_index = @intCast(idx);
            }
            shim.cuda_destroy(ctx);
        }
        if (best_index < 0) return error.CudaNoDevice;
        return init(allocator, @intCast(best_index));
    }

    fn queryCaps(ctx: ?*shim.CudaCtx) CudaCapabilities {
        return .{
            .compute_capability = shim.cuda_compute_capability(ctx),
            .sm_count = shim.cuda_sm_count(ctx),
            .warp_size = shim.cuda_warp_size(ctx),
            .max_threads_per_block = shim.cuda_max_threads_per_block(ctx),
            .max_shared_mem_per_block = shim.cuda_max_shared_mem_per_block(ctx),
            .total_memory = shim.cuda_total_memory(ctx),
        };
    }

    /// Destroy the active CUDA context.
    pub fn deinit(self: *CudaDevice) void {
        if (self.ctx) |ctx| {
            shim.cuda_destroy(ctx);
            self.ctx = null;
        }
    }

    /// Total device memory (VRAM capacity) in bytes.
    pub fn totalMemory(self: *const CudaDevice) u64 {
        return self.caps.total_memory;
    }

    /// Take the device memory that running any model takes, so that `freeMemory`
    /// is what is left for one. ROCm opens its queues and hipBLAS late otherwise.
    pub fn open(self: *const CudaDevice) void {
        if (comptime is_rocm) shim.rocm_open(self.ctx);
    }

    /// Currently free device memory in bytes; 0 if the context has been destroyed.
    pub fn freeMemory(self: *const CudaDevice) u64 {
        if (self.ctx) |ctx| return shim.cuda_free_memory(ctx);
        return 0;
    }

    /// What the card's programs hold now.
    pub fn loadedCard(self: *const CudaDevice) LoadedCard {
        return loadedCardOf(self.ctx);
    }

    /// Compute capability encoded as `major*10 + minor` (e.g. 120 = sm_120).
    pub fn computeCapability(self: *const CudaDevice) u32 {
        return self.caps.compute_capability;
    }

    /// Number of streaming multiprocessors (SMs) on the device.
    pub fn smCount(self: *const CudaDevice) u32 {
        return self.caps.sm_count;
    }

    /// Threads per warp (32 on all current NVIDIA hardware).
    pub fn warpSize(self: *const CudaDevice) u32 {
        return self.caps.warp_size;
    }

    /// Maximum shared memory per block available with opt-in dynamic allocation, in bytes.
    pub fn maxSharedMemPerBlock(self: *const CudaDevice) u64 {
        return self.caps.max_shared_mem_per_block;
    }

    /// Copy the device name into `buf` and return the NUL-trimmed slice.
    /// @param buf Caller-supplied scratch buffer; 64–256 bytes is typically sufficient.
    /// @returns Slice into `buf` containing the device name without a trailing NUL, or an empty slice if the context has been destroyed.
    pub fn name(self: *const CudaDevice, buf: []u8) []const u8 {
        if (self.ctx) |ctx| {
            shim.cuda_device_name(ctx, buf.ptr, buf.len);
            const len = std.mem.indexOfScalar(u8, buf, 0) orelse buf.len;
            return buf[0..len];
        }
        return "";
    }

    /// Copy the native kernel compilation target (for example `sm_120` or
    /// `gfx1201`) into `buf` and return the NUL-trimmed slice.
    pub fn arch(self: *const CudaDevice, buf: []u8) []const u8 {
        if (self.ctx) |ctx| {
            shim.cuda_device_arch(ctx, buf.ptr, buf.len);
            const len = std.mem.indexOfScalar(u8, buf, 0) orelse buf.len;
            return buf[0..len];
        }
        return "";
    }
};
