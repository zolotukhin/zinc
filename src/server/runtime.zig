//! Backend-specific server runtime aliases and wrappers.
//! Keeps the HTTP/routes layer shared across Vulkan and Metal backends, and
//! its parsing and formatting usable by the ROCm and CUDA server.
//! @section API Server
const std = @import("std");
const gpu = @import("../gpu/interface.zig");

/// Whether the active GPU backend is Apple Metal.
pub const is_metal = gpu.is_metal;
/// Whether the active GPU backend is Vulkan.
pub const is_vulkan = gpu.is_vulkan;
/// Whether the backend supports loading/unloading models at runtime.
pub const supports_model_management = gpu.is_vulkan or gpu.is_metal;
/// Whether the backend supports temperature, top-p, top-k, and repetition penalty.
pub const supports_sampling_controls = gpu.is_vulkan or gpu.is_metal;
/// Whether the backend supports GPU kernel profiling during inference.
pub const supports_runtime_profiling = gpu.is_vulkan or gpu.is_metal;
/// Per-request MTP overrides are currently implemented by the native serving
/// worker. Vulkan retains its existing model/driver/environment policy; do not
/// equate the absence of this request control with an absent Vulkan verifier.
pub const mtp_unavailable_reason = "Per-request MTP control is unavailable on this backend; use the server's ZINC_MTP policy.";

pub fn mtpRequestError(enabled: ?bool) ?[]const u8 {
    // Vulkan may already be speculating under its global policy. Treating false
    // as a no-op would promise ordinary decode while still running MTP. Until
    // this runtime has a real request override, accept only the server default.
    return if (enabled != null) mtp_unavailable_reason else null;
}

/// Tokenizer module (shared across all backends).
pub const tokenizer_mod = @import("../model/tokenizer.zig");
/// Forward-pass module, selected by the active backend.
pub const forward_mod = if (gpu.is_metal) @import("../compute/forward_metal.zig") else if (gpu.is_vulkan) @import("../compute/vulkan_inference.zig") else native;
/// Model-loading module, selected by the active backend.
pub const loader_mod = if (gpu.is_metal) @import("../model/loader_metal.zig") else if (gpu.is_vulkan) @import("../model/loader.zig") else native;
/// Model-manager module, selected by the active backend.
pub const model_manager_mod = if (gpu.is_metal) @import("model_manager_metal.zig") else if (gpu.is_vulkan) @import("model_manager.zig") else native;

/// ROCm and CUDA serve through `runCudaServe` in main.zig, with their own
/// engine and manager, and take only request parsing and response formatting
/// from routes.zig. This is all that part needs from a manager; naming the
/// Vulkan modules here instead pulled them into the ROCm test build.
const native = struct {
    pub const ModelManager = struct {
        pub const MemoryUsage = @import("memory_usage.zig").MemoryUsage;
    };
};

/// Backend-specific inference engine that runs the forward pass.
pub const InferenceEngine = forward_mod.InferenceEngine;
/// Per-sequence decode state (KV cache position, token history, etc.).
pub const DecodeState = forward_mod.DecodeState;
pub const RequestControl = @import("../gpu/request_control.zig").RequestControl;

/// Vulkan checks client liveness between prefill tokens/submissions.
/// The Metal preview retains its existing decode-time cancellation behavior.
pub fn setPrefillControl(engine: *InferenceEngine, control: ?RequestControl) void {
    if (comptime gpu.is_vulkan) {
        // Only the synchronous, serialized handler owns this stack callback.
        switch (engine.*) {
            inline else => |*decoder| {
                if (control != null) std.debug.assert(decoder.prefill_control == null);
                decoder.prefill_control = control;
            },
        }
    }
}
/// Loaded model handle (weights, hyperparams, GGUF metadata).
pub const Model = loader_mod.Model;
/// Manages loading, unloading, and switching between models at runtime.
pub const ModelManager = model_manager_mod.ModelManager;

/// Token sampling parameters (shared across Vulkan and Metal backends).
pub const SamplingParams = forward_mod.SamplingParams;

/// Enable logits readback from GPU so sampling can inspect raw logits.
/// On Metal (UMA) logits are always CPU-accessible, so this is a no-op.
/// @param _engine Inference engine whose readback mode is updated.
pub fn enableLogitsReadback(_engine: *InferenceEngine) void {
    if (comptime gpu.is_vulkan) {
        _engine.enableLogitsReadback();
    } else if (comptime gpu.is_metal) {
        _engine.enableLogitsReadback();
    }
}

/// Return whether logits readback is currently enabled on the engine.
/// Always returns `true` on Metal because UMA makes logits CPU-accessible without an explicit readback step.
/// @param _engine Inference engine to query.
/// @returns `true` if the engine will expose logits after each decode step.
pub fn logitsReadbackEnabled(_engine: *const InferenceEngine) bool {
    if (comptime gpu.is_vulkan) {
        return _engine.logitsReadbackEnabled();
    } else if (comptime gpu.is_metal) {
        return _engine.logits_readback_enabled;
    }
    return false;
}

/// Set the logits readback intent flag on backends that can elide full logit materialization.
pub fn setLogitsReadbackEnabled(_engine: *InferenceEngine, _enabled: bool) void {
    if (comptime gpu.is_vulkan) {
        _engine.setLogitsReadbackEnabled(_enabled);
    } else if (comptime gpu.is_metal) {
        _engine.logits_readback_enabled = _enabled;
    }
}

/// Enable GPU kernel profiling on the inference engine.
/// Supported on both Vulkan and Metal backends; calls the backend's own `enableProfiling` method.
/// @param _engine Inference engine to configure for profiling.
/// @returns An error if the backend's profiling setup fails (e.g. out of GPU resources).
pub fn enableProfiling(_engine: *InferenceEngine) !void {
    if (comptime gpu.is_vulkan) {
        try _engine.enableProfiling();
    } else if (comptime gpu.is_metal) {
        try _engine.enableProfiling();
    }
}

/// Run a single autoregressive decode step, advancing the KV cache by one token.
/// @param _engine Inference engine that owns the model weights and KV cache.
/// @param _state Per-sequence decode state tracking position and token history.
/// @param _token_id Input token to feed into the model for this step.
/// @param _collect_output When `true`, copy output logits to CPU (Vulkan only; ignored on Metal where logits are always accessible).
/// @returns An error if the GPU submission or synchronisation fails.
pub fn decodeStep(
    _engine: *InferenceEngine,
    _state: *DecodeState,
    _token_id: u32,
    _collect_output: bool,
) !void {
    if (comptime gpu.is_vulkan) {
        try _engine.decodeStep(_state, _token_id, _collect_output);
    } else {
        try _engine.decodeStep(_state, _token_id);
    }
}

/// NextN/MTP speculative decoding (Vulkan backend). Greedy requests only.
pub const mtp_max_draft: u32 = if (gpu.is_vulkan) InferenceEngine.mtp_max_draft_tokens else 3;

/// Reset per-request MTP state; call before the prompt prefill.
pub fn mtpBeginRequest(_engine: *InferenceEngine) void {
    if (comptime gpu.is_vulkan) {
        if (_engine.* != .standard) return;
        // Prepare the draft state before the prompt prefill so the very first
        // request captures its prompt rows (preparing lazily in mtpPrime left
        // request 1 on ordinary decode).
        if (_engine.standard.mtpEnabled()) _ = _engine.standard.mtpPrepare() catch false;
        _engine.standard.mtpBeginRequest();
    }
}

/// Log counters for the completed request, before another request can reset them.
pub fn mtpLogRequest(_engine: *const InferenceEngine) void {
    if (comptime gpu.is_vulkan) if (_engine.* == .standard) _engine.standard.mtpLogRequest();
}

/// Prime the NextN block over the freshly prefilled prompt. Returns false when
/// MTP is unavailable (env off, model without NextN block, partial prefill).
pub fn mtpPrime(_engine: *InferenceEngine, _state: *DecodeState, _prompt_tokens: []const u32) bool {
    if (comptime gpu.is_vulkan) {
        if (_engine.* != .standard) return false;
        if (!_engine.standard.mtpEnabled()) return false;
        if (!(_engine.standard.mtpPrepare() catch false)) return false;
        return _engine.standard.mtpPrime(_state, _prompt_tokens) catch false;
    }
    return false;
}

/// Whether a chunked prefill primes the draft block chunk by chunk (off for
/// requests that sample non-greedily, where speculation is unused).
pub fn mtpSetPrimeDuringPrefill(_engine: *InferenceEngine, _on: bool) void {
    if (comptime gpu.is_vulkan) if (_engine.* == .standard) _engine.standard.mtpSetPrimeDuringPrefill(_on);
}

/// Recurrent-state checkpoints for chat reuse on hybrid models (see
/// InferenceEngine.ssm_checkpoint). All return false / null on other backends.
pub fn ssmCheckpointTake(_engine: *InferenceEngine, _state: *DecodeState) bool {
    if (comptime gpu.is_vulkan) if (_engine.* == .standard) return _engine.standard.ssmCheckpointTake(_state) catch false;
    return false;
}
pub fn ssmCheckpointRestore(_engine: *InferenceEngine, _state: *DecodeState) bool {
    if (comptime gpu.is_vulkan) if (_engine.* == .standard) return _engine.standard.ssmCheckpointRestore(_state) catch false;
    return false;
}
pub fn ssmCheckpointPosition(_engine: *const InferenceEngine) ?u32 {
    if (comptime gpu.is_vulkan) if (_engine.* == .standard) return _engine.standard.ssmCheckpointPosition();
    return null;
}
pub fn ssmCheckpointInvalidate(_engine: *InferenceEngine) void {
    if (comptime gpu.is_vulkan) if (_engine.* == .standard) _engine.standard.ssmCheckpointInvalidate();
}

/// A canonical suffix may overwrite old KV rows only when there is no
/// recurrent or draft state to restore. An enabled lazy draft counts too.
pub fn canRewindAttentionPrefix(_engine: *const InferenceEngine) bool {
    if (comptime gpu.is_vulkan) {
        if (_engine.* != .standard) return false;
        return @import("session_reuse_policy.zig").canRewindPrefix(true, _engine.standard.model.config.ssm_d_inner, _engine.standard.mtp != null or _engine.standard.mtpEnabled(), _engine.standard.active_kv_page_ids != null);
    }
    return false;
}

pub fn canonicalPrefixDefault(_engine: *const InferenceEngine) bool {
    if (comptime gpu.is_vulkan) {
        if (_engine.* != .standard) return false;
        const cfg = _engine.standard.model.config;
        return @import("session_reuse_policy.zig").defaultRewind(true, _engine.standard.gpu_config.vendor == .intel_arc_xe2, cfg.architecture == .gemma, cfg.n_experts, cfg.ssm_d_inner);
    }
    return false;
}

/// Forget captured prefill rows so the next prefill's capture starts at row 0.
pub fn mtpResetCapture(_engine: *InferenceEngine) void {
    if (comptime gpu.is_vulkan) if (_engine.* == .standard) _engine.standard.mtpResetCapture();
}

/// Prime the NextN block over only the tokens appended after a reused prompt
/// prefix. Returns false when the engine no longer holds that prefix, in which
/// case the caller keeps ordinary decode.
pub fn mtpPrimeSuffix(_engine: *InferenceEngine, _state: *DecodeState, _prompt_tokens: []const u32, _reused_prefix_len: u32) bool {
    if (comptime gpu.is_vulkan) {
        if (_engine.* != .standard) return false;
        if (!_engine.standard.mtpEnabled()) return false;
        if (!(_engine.standard.mtpPrepare() catch false)) return false;
        return _engine.standard.mtpPrimeSuffix(_state, _prompt_tokens, _reused_prefix_len) catch false;
    }
    return false;
}

/// Token source that replaces `decodeStep` + greedy `sample` with NextN/MTP
/// cycles when active, and falls back to the plain path otherwise.
pub const MtpSource = struct {
    active: bool = false,
    queue: [mtp_max_draft + 1]u32 = undefined,
    n: u32 = 0,
    i: u32 = 0,
    eos_id: u32 = std.math.maxInt(u32),

    /// Feed `prev` to the model and return the next token. `tokens_remaining`
    /// is the number of tokens the request may still produce (>= 1).
    pub fn step(
        self: *MtpSource,
        _engine: *InferenceEngine,
        _state: *DecodeState,
        prev: u32,
        tokens_remaining: u32,
        _params: SamplingParams,
        _random: std.Random,
    ) !u32 {
        if (comptime gpu.is_vulkan) {
            if (_engine.* == .standard and self.active) {
                if (self.i < self.n) {
                    const t = self.queue[self.i];
                    self.i += 1;
                    return t;
                }
                const context_room = _engine.standard.max_context_tokens -| _state.position;
                if (tokens_remaining >= 2 and context_room > 2) {
                    const max_drafts: u32 = @min(mtp_max_draft, @min(tokens_remaining - 1, context_room - 2));
                    const r = try _engine.standard.mtpCycle(_state, prev, _state.position, max_drafts, self.eos_id);
                    self.n = 0;
                    self.i = 0;
                    var k: u32 = 0;
                    while (k < r.n_accepted) : (k += 1) {
                        self.queue[self.n] = r.drafts[k];
                        self.n += 1;
                    }
                    self.queue[self.n] = r.next_token;
                    self.n += 1;
                    self.i = 1;
                    return self.queue[0];
                }
                // Last token of the request: plain step (the request ends here).
                self.active = false;
            }
        }
        if (comptime gpu.is_vulkan) {
            if (_engine.* == .standard and !_params.requiresLogitsReadback() and _engine.standard.chainedDecodeAvailable()) {
                return _engine.standard.decodeChained(_state, prev);
            }
        }
        try decodeStep(_engine, _state, prev, true);
        return sample(_engine, _state, _params, _random);
    }

    /// Wait for any decode step queued ahead by `step` (Vulkan chained greedy
    /// decode) so the engine is idle when the request ends.
    pub fn finish(_: *MtpSource, _engine: *InferenceEngine) void {
        if (comptime gpu.is_vulkan) if (_engine.* == .standard) _engine.standard.chainDrain() catch {};
    }
};

/// Sample the next token from the model's logit distribution.
/// @param _engine Inference engine holding the current logits.
/// @param _state Decode state used to retrieve generated-token history for repetition penalty.
/// @param _params Sampling configuration (temperature, top-p, top-k, repetition penalty, etc.).
/// @param _random PRNG source for stochastic sampling.
/// @returns The sampled token ID.
pub fn sample(
    _engine: *const InferenceEngine,
    _state: *const DecodeState,
    _params: SamplingParams,
    _random: std.Random,
) u32 {
    if (comptime gpu.is_vulkan) {
        return _engine.sample(_state, _params, _random);
    }
    return _engine.sample(_state.generated_tokens.items, _params, _random);
}
