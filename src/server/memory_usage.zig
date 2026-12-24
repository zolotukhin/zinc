//! VRAM accounting the health and status endpoints report, shared by every backend.
//! @section API Server
//! Holds no backend types, so a ROCm or CUDA build reports memory without
//! compiling the Vulkan or Metal model managers.

/// VRAM accounting breakdown for the currently loaded model.
pub const MemoryUsage = struct {
    weights_bytes: u64,
    runtime_device_local_bytes: u64,
    context_reserved_bytes: u64,
    context_capacity_tokens: u32,
    context_bytes_per_token: u64,
    device_local_bytes: u64,
    device_local_budget_bytes: u64,

    /// Returns the effective context token count: `requested_tokens` clamped to `context_capacity_tokens`.
    /// @param requested_tokens The number of context tokens the caller wants to use.
    /// @returns The usable token count, which may be less than requested if the model was loaded with a smaller window.
    pub fn activeContextTokens(self: @This(), requested_tokens: u32) u32 {
        return @min(requested_tokens, self.context_capacity_tokens);
    }

    /// Returns the device-local VRAM bytes consumed by the effective context window.
    /// @param requested_tokens The desired context length in tokens; clamped via `activeContextTokens`.
    /// @returns Bytes = clamped token count × `context_bytes_per_token`.
    pub fn activeContextBytes(self: @This(), requested_tokens: u32) u64 {
        return @as(u64, self.activeContextTokens(requested_tokens)) * self.context_bytes_per_token;
    }
};
