//! System memory for the prompts that a one-slot ROCm server sets aside.
//! @section Inference Runtime
//!
//! What the engines behind a PromptStore share: how much memory its prompts may
//! take, and where that comes from.
const std = @import("std");
const host_io = @import("host_io");
const buffer = @import("../cuda/buffer.zig");
const shim = @import("../cuda/c.zig").shim;
const host_memory = @import("../gpu/host_memory.zig");
const native_memory_estimate = @import("../gpu/native_memory_estimate.zig");
const prompt_store = @import("prompt_store.zig");

/// The most bytes of system memory for prompts set aside, whose pieces take
/// `piece` bytes each: ZINC_PROMPT_CACHE_MB, of which 0 keeps none, or
/// prompt_store.defaultBudget.
pub fn budget(piece: usize, context: u32) usize {
    const default = prompt_store.defaultBudget(piece, context, host_memory.available() orelse 0);
    const value = host_io.getenv("ZINC_PROMPT_CACHE_MB") orelse return default;
    const mib = std.fmt.parseUnsigned(u32, std.mem.trim(u8, value, " \t\r\n"), 10) catch return default;
    return @as(usize, mib) << 20;
}

/// `bytes` of system memory that kernels read and write over the bus, or null
/// when there are none, or when the rest of the system would be left short.
pub fn alloc(ctx: ?*shim.CudaCtx, bytes: usize) ?buffer.CudaBuffer {
    if (host_memory.available()) |available|
        if (bytes +| native_memory_estimate.qwen4_split_host_reserve_bytes > available) return null;
    return buffer.createHostBuffer(ctx, bytes) catch null;
}
