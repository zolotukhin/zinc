//! Shared CUDA/ROCm kernel dispatch and stream/event synchronization.
//! A CudaCommand wraps the selected shim's native stream and completion event.
//! ROCm creates that event lazily in
//! `commitAsync`, while CUDA may allocate it when the command begins.
//! @section CUDA Runtime
const std = @import("std");
const shim = @import("c.zig").shim;
const CudaBuffer = @import("buffer.zig").CudaBuffer;
const CudaPipeline = @import("pipeline.zig").CudaPipeline;

/// Kernel launches recorded by any command so far, and uploads
/// (buffer.upload / uploadAsync). A launch that went early beside its
/// producer (ForwardCuda.chain_live) uses it to tell that nothing else went
/// on the stream in between, also across commands, which on ROCm share the
/// context's one stream. A plain global: commands are recorded on one
/// thread, the one running the forward pass.
pub var dispatch_seq: u64 = 0;

/// A recorded stream batch that launches compute kernels on the GPU.
pub const CudaCommand = struct {
    /// Opaque handle to the C shim command (stream + completion event).
    handle: ?*shim.CudaCmd,
    dispatch_count: u32 = 0,

    /// Launch a kernel on this command's stream.
    /// Bound `bufs` become the leading device-pointer args (capped at 32);
    /// `push_data` (push_size bytes) is the trailing by-value push-constant arg.
    /// @param pipe     Compiled CUDA pipeline (kernel + argument layout) to execute.
    /// @param grid     3-D grid dimensions in thread-blocks (x, y, z).
    /// @param block    3-D thread-block dimensions (x, y, z).
    /// @param bufs     Device buffers passed as pointer args before the push constant.
    /// @param push_data Pointer to the push-constant struct, or null if unused.
    /// @param push_size Byte size of the push-constant struct.
    /// @param shared_bytes Dynamic shared memory in bytes to allocate per block.
    pub fn dispatch(
        self: *CudaCommand,
        pipe: *const CudaPipeline,
        grid: [3]u32,
        block: [3]u32,
        bufs: []const *const CudaBuffer,
        push_data: ?*const anyopaque,
        push_size: usize,
        shared_bytes: u32,
    ) void {
        if (self.handle == null or pipe.handle == null) return;
        self.dispatch_count += 1;
        dispatch_seq +%= 1;

        var c_bufs: [32]?*shim.CudaBuf = undefined;
        const n_bufs: u32 = @intCast(@min(bufs.len, 32));
        for (bufs[0..n_bufs], 0..n_bufs) |b, i| {
            c_bufs[i] = b.handle;
        }

        shim.cuda_dispatch(
            self.handle,
            pipe.handle,
            &grid,
            &block,
            @ptrCast(&c_bufs),
            n_bufs,
            push_data,
            push_size,
            shared_bytes,
        );
    }

    /// ROCm: `dispatch`, except that the kernel may start before the launches
    /// since the last ordered one finish (rocm_dispatch_unordered). The caller
    /// guarantees it shares no written memory with them. Only ROCm and Level
    /// Zero builds may reference this.
    pub fn dispatchUnordered(
        self: *CudaCommand,
        pipe: *const CudaPipeline,
        grid: [3]u32,
        block: [3]u32,
        bufs: []const *const CudaBuffer,
        push_data: ?*const anyopaque,
        push_size: usize,
        shared_bytes: u32,
    ) void {
        comptime {
            const backend = @import("build_options").backend;
            if (!std.mem.eql(u8, backend, "rocm") and !std.mem.eql(u8, backend, "level_zero"))
                @compileError("dispatchUnordered: only the ROCm and Level Zero shims define rocm_dispatch_unordered");
        }
        if (self.handle == null or pipe.handle == null) return;
        self.dispatch_count += 1;
        dispatch_seq +%= 1;
        var c_bufs: [32]?*shim.CudaBuf = undefined;
        const n_bufs: u32 = @intCast(@min(bufs.len, 32));
        for (bufs[0..n_bufs], 0..n_bufs) |b, i| {
            c_bufs[i] = b.handle;
        }
        shim.rocm_dispatch_unordered(self.handle, pipe.handle, &grid, &block, @ptrCast(&c_bufs), n_bufs, push_data, push_size, shared_bytes);
    }

    /// ROCm: `dispatch`, except that the kernel runs on a stream of its own once
    /// the work recorded so far is done, and the launches after it do not wait
    /// for it (rocm_dispatch_beside) until `joinBeside`. One at a time. Only
    /// ROCm builds may reference this.
    pub fn dispatchBeside(
        self: *CudaCommand,
        pipe: *const CudaPipeline,
        grid: [3]u32,
        block: [3]u32,
        bufs: []const *const CudaBuffer,
        push_data: ?*const anyopaque,
        push_size: usize,
    ) void {
        if (self.handle == null or pipe.handle == null) return;
        self.dispatch_count += 1;
        dispatch_seq +%= 1;
        var c_bufs: [32]?*shim.CudaBuf = undefined;
        const n_bufs: u32 = @intCast(@min(bufs.len, c_bufs.len));
        for (bufs[0..n_bufs], c_bufs[0..n_bufs]) |b, *c| c.* = b.handle;
        shim.rocm_dispatch_beside(self.handle, pipe.handle, &grid, &block, @ptrCast(&c_bufs), n_bufs, push_data, push_size, 0);
    }

    /// Make the launches after this one wait for the last `dispatchBeside`.
    pub fn joinBeside(self: *CudaCommand) void {
        if (self.handle) |h| shim.rocm_join_beside(h);
    }

    /// Same-stream launches are implicitly ordered; no-op for a single stream.
    pub fn barrier(self: *CudaCommand) void {
        if (self.handle) |h| shim.cuda_barrier(h);
    }

    /// Record completion and block until the stream drains.
    pub fn commitAndWait(self: *CudaCommand) void {
        if (self.handle) |h| {
            shim.cuda_commit_and_wait(h);
            self.handle = null;
        }
    }

    /// Record completion and return immediately; call `wait` later to sync.
    pub fn commitAsync(self: *CudaCommand) void {
        if (self.handle) |h| {
            shim.cuda_commit_async(h);
            // handle stays valid — call wait() later
        }
    }

    /// Block on a previously async-committed command's completion event.
    pub fn wait(self: *CudaCommand) void {
        if (self.handle) |h| {
            shim.cuda_wait(h);
            self.handle = null;
        }
    }

    /// Release a command whose completion is guaranteed by a later queue-ordered
    /// synchronization (e.g. the caller waited on a subsequent command in the
    /// same stream).  Frees the shim handle without issuing another wait.
    pub fn releaseCompleted(self: *CudaCommand) void {
        if (self.handle) |h| {
            shim.cuda_release_completed(h);
            self.handle = null;
        }
    }
};

/// Begin a new command batch on the given context. The backend controls whether
/// its completion event is allocated now or lazily by `commitAsync`.
/// @param ctx    Active CUDA context that owns the stream; must not be null.
/// @returns      A fresh `CudaCommand` ready for kernel dispatches.
/// @note         Returns `error.CudaCommandFailed` if the shim cannot allocate
///               the underlying command resources.
pub fn beginCommand(ctx: ?*shim.CudaCtx) !CudaCommand {
    if (shim.cuda_execution_failed(ctx) != 0) return error.GpuExecutionFailed;
    const handle = shim.cuda_begin_command(ctx);
    if (handle == null) return error.CudaCommandFailed;
    return .{ .handle = handle };
}
