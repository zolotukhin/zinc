//! Build runtime model state from GGUF metadata and GPU-resident tensor buffers.
//! @section Model Format & Loading
//! This module translates an on-disk GGUF file into the normalized model
//! configuration and uploaded tensors consumed by the inference runtime.
const std = @import("std");
const host_io = @import("host_io");
const gguf = @import("gguf.zig");
const config_mod = @import("config.zig");
const memory_plan = @import("../gpu/memory_plan.zig");
const inkling = @import("inkling.zig");
const vk = @import("../vulkan/vk.zig");
const Instance = @import("../vulkan/instance.zig").Instance;
const Buffer = @import("../vulkan/buffer.zig").Buffer;
const buffer_mod = @import("../vulkan/buffer.zig");
const CommandPool = @import("../vulkan/command.zig").CommandPool;

const log = std.log.scoped(.loader);

/// Supported model architectures (re-exported from config.zig).
pub const Architecture = config_mod.Architecture;

/// Normalized model dimensions and hyperparameters (re-exported from config.zig).
pub const ModelConfig = config_mod.ModelConfig;

/// Summary returned by `inspectModel`: config plus file and tensor size statistics.
pub const ModelInspection = struct {
    config: ModelConfig,
    file_size: u64,
    tensor_bytes: u64,
    /// Sum of MoE expert tensor bytes (the share that would be allocated in
    /// host-visible memory under `ZINC_OFFLOAD_MOE_EXPERTS=1`). Zero for dense
    /// models. Use this for exact, model-specific offload-fit accounting.
    offloadable_tensor_bytes: u64 = 0,
    /// Sum of Gemma's per-layer projection widths for one K/V cache. Unlike
    /// metadata maxima, this matches the mixed global/sliding allocations.
    /// Null retains conservative metadata accounting for other architectures.
    kv_dimension_sum: ?u64 = null,
    tensor_count: u64,
    metadata_count: usize,
};

/// A tensor descriptor paired with the GPU buffer that stores its contents.
pub const LoadedTensor = struct {
    /// GGUF tensor descriptor.
    info: gguf.TensorInfo,
    /// Device-local GPU buffer.
    gpu_buffer: Buffer,
};

/// Return true if this GGUF tensor name designates a fused MoE expert weight tensor.
/// Matches the four suffixes emitted by GGUF for sparse-MoE architectures:
/// `ffn_gate_exps.weight`, `ffn_up_exps.weight`, `ffn_down_exps.weight`, and
/// `ffn_down_exps_scale.weight` (Q4_K_M variants only).
/// Dense tensors and non-expert MoE tensors (router gate, attention, embeddings, etc.)
/// are not matched.
/// Whether `name` belongs to an appended NextN/MTP block, i.e. `blk.<i>.*`
/// with `i >= first_nextn_layer`. Those blocks are excluded from ordinary
/// inference, so with speculative decoding off their weights are dead VRAM —
/// 276 MiB on Qwen 3.8 27B, which is the difference between a 258K and the
/// model's full 262K context on a 32 GB card.
/// Mirror of the engine's `ZINC_MTP` switch (compute/forward.zig), read here so
/// the loader can drop weights the engine will never bind.
fn mtpWantedFromEnv() bool {
    const raw = host_io.getenv("ZINC_MTP") orelse return true;
    if (raw.len == 0) return true;
    return !(std.mem.eql(u8, raw, "0") or std.ascii.eqlIgnoreCase(raw, "false") or std.ascii.eqlIgnoreCase(raw, "off"));
}

pub fn isAppendedNextnTensor(name: []const u8, first_nextn_layer: u32) bool {
    if (!std.mem.startsWith(u8, name, "blk.")) return false;
    const rest = name["blk.".len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return false;
    const idx = std.fmt.parseInt(u32, rest[0..dot], 10) catch return false;
    return idx >= first_nextn_layer;
}

pub fn isMoEExpertTensor(name: []const u8) bool {
    return std.mem.endsWith(u8, name, "ffn_gate_exps.weight") or
        std.mem.endsWith(u8, name, "ffn_up_exps.weight") or
        std.mem.endsWith(u8, name, "ffn_down_exps.weight") or
        std.mem.endsWith(u8, name, "ffn_down_exps_scale.weight");
}

fn isExpertTensorFor(architecture: Architecture, name: []const u8) bool {
    return isMoEExpertTensor(name) or
        (architecture == .inkling2_loop and std.mem.endsWith(u8, name, "ffn_gate_up_exps.weight"));
}

fn offloadTensor(name: []const u8, is_inkling: bool, inkling_offload: bool) bool {
    return if (is_inkling) inkling_offload and isExpertTensorFor(.inkling2_loop, name) else shouldOffloadToHost(name);
}

fn applyInklingConfig(config: *ModelConfig, file: *const gguf.GGUFFile) !?inkling.Layout {
    if (config.architecture != .inkling2_loop) return null;
    const layout = try inkling.Layout.read(file);
    config.n_heads = layout.heads;
    config.n_kv_heads = layout.kv_heads;
    config.vocab_size = layout.vocab;
    return layout;
}

/// Decided offload state for the most recently loaded model:
///   -1 = no decision yet (no model has been loaded)
///    0 = decided off (model fits in VRAM, or env forces off)
///    1 = decided on (model needs offload to fit, or env forces on)
/// Set by `decideOffloadForLoad` once per `loader.load` call. Read by
/// `shouldOffloadToHost` from per-tensor allocation paths and from
/// `tensorBytes` budget accounting in forward.zig and model_manager.zig.
var offload_state: std.atomic.Value(i8) = .init(-1);

const OffloadOverride = enum { auto, force_on, force_off };

/// Read `ZINC_OFFLOAD_MOE_EXPERTS` if set. Recognized values:
///   "1"/"true"  → force on
///   "0"/"false" → force off
///   anything else (or unset) → auto-decide based on fit
fn readOffloadOverride() OffloadOverride {
    const val = host_io.getEnvVarOwned(std.heap.page_allocator, "ZINC_OFFLOAD_MOE_EXPERTS") catch return .auto;
    defer std.heap.page_allocator.free(val);
    if (std.mem.eql(u8, val, "1") or std.mem.eql(u8, val, "true")) return .force_on;
    if (std.mem.eql(u8, val, "0") or std.mem.eql(u8, val, "false")) return .force_off;
    return .auto;
}

/// Compute whether MoE expert tensors should be offloaded to host RAM, without
/// mutating any global state. Suitable for unit tests and for use by the
/// side-effecting `decideOffloadForLoad` wrapper.
/// @param override Explicit env-var override (.force_on/.force_off) or .auto.
/// @param total_tensor_bytes Total size of all model tensors in bytes.
/// @param offloadable_tensor_bytes Bytes belonging to MoE expert tensors only.
/// @param vram_budget_bytes Reported VRAM capacity in bytes (from Vulkan device).
/// @returns true if expert tensors should be placed in host-visible memory.
pub fn computeOffloadDecision(
    override: OffloadOverride,
    total_tensor_bytes: u64,
    offloadable_tensor_bytes: u64,
    vram_budget_bytes: u64,
) bool {
    return switch (override) {
        .force_on => true,
        .force_off => false,
        .auto => blk: {
            // Reserve ~20% of the VRAM budget for KV cache and runtime scratch.
            // Conservative heuristic — the alternative is OOM at runtime.
            const usable = vram_budget_bytes - vram_budget_bytes / 5;
            if (total_tensor_bytes <= usable) break :blk false;
            if (offloadable_tensor_bytes == 0) break :blk false;
            if (total_tensor_bytes - offloadable_tensor_bytes <= usable) break :blk true;
            break :blk false;
        },
    };
}

/// Decide whether to offload MoE expert tensors for the next model load and
/// cache the decision in `offload_state`. Honors `ZINC_OFFLOAD_MOE_EXPERTS` if
/// set, otherwise auto-decides:
///   - If the full model fits in VRAM (with headroom for KV/runtime): no offload.
///   - If the model only fits with MoE experts in host RAM: enable offload.
///   - If neither fits: don't enable (let allocation fail with a clear OOM
///     instead of pretending to fit).
/// @param total_tensor_bytes Total size of all model tensors in bytes.
/// @param offloadable_tensor_bytes Bytes belonging to MoE expert tensors only.
/// @param vram_budget_bytes Reported VRAM capacity in bytes (from Vulkan device).
/// @returns true if expert tensors will be placed in host-visible memory.
pub fn decideOffloadForLoad(total_tensor_bytes: u64, offloadable_tensor_bytes: u64, vram_budget_bytes: u64) bool {
    const override = readOffloadOverride();
    const decision = computeOffloadDecision(override, total_tensor_bytes, offloadable_tensor_bytes, vram_budget_bytes);
    offload_state.store(if (decision) 1 else 0, .release);
    if (decision) {
        const reason = if (override == .force_on) "ZINC_OFFLOAD_MOE_EXPERTS=1" else "auto: weights exceed VRAM budget";
        log.info("MoE expert offload: ON ({s}) | weights {d} MB, offloadable {d} MB, VRAM budget {d} MB", .{
            reason,
            total_tensor_bytes / (1024 * 1024),
            offloadable_tensor_bytes / (1024 * 1024),
            vram_budget_bytes / (1024 * 1024),
        });
    }
    return decision;
}

/// Return whether MoE expert tensors should be in host-visible memory for the
/// currently-loaded model. Reads the cached decision from `decideOffloadForLoad`.
/// Returns false until a load has happened.
pub fn offloadEnabled() bool {
    return offload_state.load(.acquire) == 1;
}

/// Return true if this tensor should be allocated in host-visible memory rather
/// than device-local VRAM. Returns true only when MoE expert offload is enabled
/// (see `offloadEnabled`) and the tensor name matches an expert weight suffix.
/// @param name GGUF tensor name to classify.
/// @returns true if the tensor belongs to a MoE expert and offload is active.
pub fn shouldOffloadToHost(name: []const u8) bool {
    return offloadEnabled() and isMoEExpertTensor(name);
}

/// Runtime model state backed by a memory-mapped GGUF file and uploaded tensor buffers.
pub const Model = struct {
    /// Model dimensions and metadata.
    config: ModelConfig,
    inkling_layout: ?inkling.Layout = null,
    /// Parsed GGUF header.
    gguf_file: gguf.GGUFFile,
    /// Tensor descriptors.
    tensors: std.ArrayList(LoadedTensor),
    /// Memory-mapped GGUF file view.
    mmap_data: ?[]align(std.heap.page_size_min) const u8,
    /// File handle for mmap.
    mmap_file: ?std.Io.File,
    /// Allocator for owned resources.
    allocator: std.mem.Allocator,

    pub fn get(self: *const Model, name: []const u8) ?*const LoadedTensor {
        for (self.tensors.items) |*tensor| {
            if (std.mem.eql(u8, tensor.info.name, name)) return tensor;
        }
        return null;
    }

    pub fn getLayer(self: *const Model, layer: u32, suffix: []const u8) ?*const LoadedTensor {
        var buf: [128]u8 = undefined;
        const name = std.fmt.bufPrint(&buf, "blk.{d}.{s}", .{ layer, suffix }) catch return null;
        return self.get(name);
    }

    pub fn deviceTensorBytes(self: *const Model) u64 {
        var bytes: u64 = 0;
        for (self.tensors.items) |*tensor| {
            if (tensor.gpu_buffer.mapped == null) bytes += tensor.gpu_buffer.size;
        }
        return bytes;
    }

    /// Release tensor buffers, GGUF metadata, and the backing file mapping owned by the model.
    /// @param self Model instance to tear down in place.
    /// @param instance Unused; accepted for call-site symmetry with other deinit patterns.
    pub fn deinit(self: *Model, instance: *const Instance) void {
        _ = instance;
        for (self.tensors.items) |*t| {
            var buf = t.gpu_buffer;
            buf.deinit();
        }
        self.tensors.deinit(self.allocator);

        if (self.mmap_data) |data| {
            std.posix.munmap(data);
        }
        if (self.mmap_file) |f| {
            var file = f;
            file.close(host_io.io);
        }

        self.gguf_file.deinit();
        self.* = undefined;
    }
};

const parseArchitecture = config_mod.parseArchitecture;

/// Extract model configuration from GGUF metadata.
fn extractConfigWithLogging(gf: *const gguf.GGUFFile, log_metadata: bool) ModelConfig {
    const arch_str = gf.getString("general.architecture") orelse "unknown";
    const arch = parseArchitecture(arch_str);
    const prefix = arch_str;

    // Helper to look up arch-prefixed metadata keys
    var key_buf: [128]u8 = undefined;

    const block_count = blk: {
        const key = std.fmt.bufPrint(&key_buf, "{s}.block_count", .{prefix}) catch break :blk @as(u32, 0);
        break :blk gf.getU32(key) orelse 0;
    };
    const declared_nextn_layers = blk: {
        const key = std.fmt.bufPrint(&key_buf, "{s}.nextn_predict_layers", .{prefix}) catch break :blk @as(u32, 0);
        break :blk gf.getU32(key) orelse 0;
    };
    const layer_counts = config_mod.normalizeLayerCounts(block_count, declared_nextn_layers);
    const n_layers = layer_counts.decoder;

    const n_heads = blk: {
        const key = std.fmt.bufPrint(&key_buf, "{s}.attention.head_count", .{prefix}) catch break :blk @as(u32, 0);
        break :blk gf.getU32(key) orelse 0;
    };

    const n_kv_heads = blk: {
        const key = std.fmt.bufPrint(&key_buf, "{s}.attention.head_count_kv", .{prefix}) catch break :blk n_heads;
        if (gf.getU32(key)) |v| break :blk v;
        // Gemma 4: head_count_kv is a per-layer array. Use the maximum value for buffer sizing.
        if (gf.metadata.get(key)) |val| {
            switch (val) {
                .array => |arr| {
                    var max_kv: u32 = 0;
                    for (arr) |item| {
                        const v = item.asU32() orelse continue;
                        if (v > max_kv) max_kv = v;
                    }
                    if (max_kv > 0) break :blk max_kv;
                },
                else => {},
            }
        }
        break :blk n_heads;
    };

    const hidden_dim = blk: {
        const key = std.fmt.bufPrint(&key_buf, "{s}.embedding_length", .{prefix}) catch break :blk @as(u32, 0);
        break :blk gf.getU32(key) orelse 0;
    };

    // head_dim: prefer attention.key_length from GGUF (Qwen3.5 uses 256, not hidden_dim/n_heads=128).
    // Gemma 4 has separate key_length (global=512) and key_length_swa (sliding=256).
    // Use the max for buffer allocation; the forward pass derives per-layer dims from tensors.
    const head_dim = blk: {
        const key = std.fmt.bufPrint(&key_buf, "{s}.attention.key_length", .{prefix}) catch break :blk if (n_heads > 0) hidden_dim / n_heads else @as(u32, 0);
        break :blk gf.getU32(key) orelse (if (n_heads > 0) hidden_dim / n_heads else 0);
    };

    const intermediate_dim = blk: {
        // For MoE models: use expert_feed_forward_length (per-expert intermediate dim)
        // Falls back to feed_forward_length, then 0
        const exp_key = std.fmt.bufPrint(&key_buf, "{s}.expert_feed_forward_length", .{prefix}) catch break :blk @as(u32, 0);
        const exp_val = gf.getU32(exp_key);
        if (exp_val) |v| if (v > 0) break :blk v;
        const key = std.fmt.bufPrint(&key_buf, "{s}.feed_forward_length", .{prefix}) catch break :blk @as(u32, 0);
        break :blk gf.getU32(key) orelse 0;
    };

    // Shared expert intermediate dim: prefer metadata, but Qwen3.5 GGUFs may omit it.
    // Fall back to the actual shared-expert tensor shape when the metadata is zero.
    const shared_expert_intermediate_dim = blk: {
        const shared_key = std.fmt.bufPrint(&key_buf, "{s}.expert_shared_feed_forward_length", .{prefix}) catch break :blk @as(u32, 0);
        if (gf.getU32(shared_key)) |v| {
            if (v > 0) break :blk v;
        }
        const key = std.fmt.bufPrint(&key_buf, "{s}.feed_forward_length", .{prefix}) catch break :blk @as(u32, 0);
        if (gf.getU32(key)) |v| {
            if (v > 0) break :blk v;
        }

        var name_buf: [96]u8 = undefined;
        for (0..n_layers) |layer| {
            const gate_name = std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_gate_shexp.weight", .{layer}) catch break;
            if (gf.findTensor(gate_name)) |t| break :blk @as(u32, @intCast(t.dims[1]));

            const up_name = std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_up_shexp.weight", .{layer}) catch break;
            if (gf.findTensor(up_name)) |t| break :blk @as(u32, @intCast(t.dims[1]));

            const down_name = std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_down_shexp.weight", .{layer}) catch break;
            if (gf.findTensor(down_name)) |t| break :blk @as(u32, @intCast(t.dims[0]));
        }

        break :blk @as(u32, 0);
    };

    const vocab_size = blk: {
        // Try metadata first
        const key = std.fmt.bufPrint(&key_buf, "{s}.vocab_size", .{prefix}) catch break :blk @as(u32, 0);
        const from_meta = gf.getU32(key);
        if (from_meta) |v| if (v > 0) break :blk v;
        // Infer from output.weight or token_embd.weight tensor
        if (gf.findTensor("output.weight")) |t| break :blk @as(u32, @intCast(t.dims[1]));
        if (gf.findTensor("token_embd.weight")) |t| break :blk @as(u32, @intCast(t.dims[1]));
        break :blk @as(u32, 0);
    };

    const context_length = blk: {
        const key = std.fmt.bufPrint(&key_buf, "{s}.context_length", .{prefix}) catch break :blk @as(u32, 4096);
        break :blk gf.getU32(key) orelse 4096;
    };

    const n_experts = blk: {
        const key = std.fmt.bufPrint(&key_buf, "{s}.expert_count", .{prefix}) catch break :blk @as(u32, 0);
        break :blk gf.getU32(key) orelse 0;
    };

    const n_experts_used = blk: {
        const key = std.fmt.bufPrint(&key_buf, "{s}.expert_used_count", .{prefix}) catch break :blk @as(u32, 0);
        break :blk gf.getU32(key) orelse 0;
    };

    // RoPE dimension count (partial rotation / IMRoPE)
    const rope_dim = gf.getU32(std.fmt.bufPrint(&key_buf, "{s}.rope.dimension_count", .{prefix}) catch "") orelse 0;
    const rms_norm_eps = blk: {
        const key = std.fmt.bufPrint(&key_buf, "{s}.attention.layer_norm_rms_epsilon", .{prefix}) catch break :blk @as(f32, 1e-6);
        break :blk gf.getF32(key) orelse 1e-6;
    };

    // SSM parameters (hybrid models like Qwen3.5)
    const ssm_d_conv = gf.getU32(std.fmt.bufPrint(&key_buf, "{s}.ssm.conv_kernel", .{prefix}) catch "") orelse 0;
    const ssm_d_inner = gf.getU32(std.fmt.bufPrint(&key_buf, "{s}.ssm.inner_size", .{prefix}) catch "") orelse 0;
    const ssm_d_state = gf.getU32(std.fmt.bufPrint(&key_buf, "{s}.ssm.state_size", .{prefix}) catch "") orelse 0;
    const ssm_dt_rank = gf.getU32(std.fmt.bufPrint(&key_buf, "{s}.ssm.time_step_rank", .{prefix}) catch "") orelse 0;
    const ssm_n_group = gf.getU32(std.fmt.bufPrint(&key_buf, "{s}.ssm.group_count", .{prefix}) catch "") orelse 0;
    const full_attn_interval = gf.getU32(std.fmt.bufPrint(&key_buf, "{s}.full_attention_interval", .{prefix}) catch "") orelse
        if (ssm_d_inner > 0) @as(u32, 4) else @as(u32, 1);

    if (log_metadata) {
        log.info("Architecture: {s} | {d} layers | {d} heads ({d} KV) | dim {d} | vocab {d}", .{
            arch_str, n_layers, n_heads, n_kv_heads, hidden_dim, vocab_size,
        });
        if (layer_counts.nextn > 0) {
            log.info("NextN/MTP: {d} appended block(s) retained but excluded from ordinary inference", .{layer_counts.nextn});
        } else if (declared_nextn_layers > 0) {
            log.warn("Ignoring invalid NextN/MTP layer count {d} for block_count {d}", .{ declared_nextn_layers, block_count });
        }
        if (rope_dim > 0) {
            log.info("RoPE: dim={d}/{d} freq_base={d:.0}", .{ rope_dim, head_dim, @as(f64, @floatCast(blk: {
                const key3 = std.fmt.bufPrint(&key_buf, "{s}.rope.freq_base", .{prefix}) catch break :blk @as(f32, 10000.0);
                const val2 = gf.metadata.get(key3);
                if (val2) |v| {
                    switch (v) {
                        .float32 => |fv| break :blk fv,
                        else => {},
                    }
                }
                break :blk @as(f32, 10000.0);
            })) });
        }
        if (gf.metadata.get(std.fmt.bufPrint(&key_buf, "{s}.rope.dimension_sections", .{prefix}) catch "")) |sections_val| {
            switch (sections_val) {
                .array => |arr| {
                    var vals: [8]u32 = @as([8]u32, @splat(0));
                    const n = @min(arr.len, vals.len);
                    for (arr[0..n], 0..) |item, i| vals[i] = item.asU32() orelse 0;
                    log.info("RoPE sections ({d}): [{d},{d},{d},{d},{d},{d},{d},{d}]", .{
                        arr.len,
                        vals[0],
                        vals[1],
                        vals[2],
                        vals[3],
                        vals[4],
                        vals[5],
                        vals[6],
                        vals[7],
                    });
                },
                else => {},
            }
        }
        log.info("RMSNorm epsilon: {d:.8}", .{rms_norm_eps});
        if (ssm_d_inner > 0) {
            log.info("SSM: d_conv={d} d_inner={d} d_state={d} dt_rank={d} n_group={d}", .{
                ssm_d_conv, ssm_d_inner, ssm_d_state, ssm_dt_rank, ssm_n_group,
            });
        }
    }

    return ModelConfig{
        .architecture = arch,
        .n_layers = n_layers,
        .n_nextn_layers = layer_counts.nextn,
        .n_heads = n_heads,
        .n_kv_heads = n_kv_heads,
        .head_dim = head_dim,
        .hidden_dim = hidden_dim,
        .intermediate_dim = intermediate_dim,
        .vocab_size = vocab_size,
        .context_length = context_length,
        .rope_freq_base = blk: {
            const key2 = std.fmt.bufPrint(&key_buf, "{s}.rope.freq_base", .{prefix}) catch break :blk @as(f32, 10000.0);
            const val = gf.metadata.get(key2);
            if (val) |v| {
                switch (v) {
                    .float32 => |f| break :blk f,
                    .uint32 => |u| break :blk @floatFromInt(u),
                    else => {},
                }
            }
            break :blk @as(f32, 10000.0);
        },
        .rope_freq_base_swa = blk: {
            const swa_key = std.fmt.bufPrint(&key_buf, "{s}.rope.freq_base_swa", .{prefix}) catch break :blk @as(f32, 0);
            const swa_val = gf.metadata.get(swa_key);
            if (swa_val) |v| {
                switch (v) {
                    .float32 => |fv| break :blk fv,
                    .uint32 => |u| break :blk @as(f32, @floatFromInt(u)),
                    else => {},
                }
            }
            break :blk @as(f32, 0);
        },
        .rms_norm_eps = rms_norm_eps,
        .n_experts = n_experts,
        .n_experts_used = n_experts_used,
        .rope_dim = rope_dim,
        .ssm_d_conv = ssm_d_conv,
        .ssm_d_inner = ssm_d_inner,
        .ssm_d_state = ssm_d_state,
        .ssm_dt_rank = ssm_dt_rank,
        .ssm_n_group = ssm_n_group,
        .full_attn_interval = full_attn_interval,
        .shared_expert_intermediate_dim = shared_expert_intermediate_dim,
        .final_logit_softcapping = blk: {
            const key4 = std.fmt.bufPrint(&key_buf, "{s}.final_logit_softcapping", .{prefix}) catch break :blk @as(f32, 0.0);
            break :blk gf.getF32(key4) orelse 0.0;
        },
        .logit_scale = blk: {
            const key_ls = std.fmt.bufPrint(&key_buf, "{s}.logit_scale", .{prefix}) catch break :blk @as(f32, 0.0);
            break :blk gf.getF32(key_ls) orelse 0.0;
        },
        .attn_scale = blk: {
            const key5 = std.fmt.bufPrint(&key_buf, "{s}.attention.scale", .{prefix}) catch break :blk @as(f32, 0.0);
            if (gf.getF32(key5)) |v| break :blk v;
            // Gemma 4 uses a fixed attention scaling factor of 1.0 even when
            // the GGUF omits an explicit attention.scale key.
            if (std.mem.eql(u8, arch_str, "gemma4")) break :blk @as(f32, 1.0);
            break :blk @as(f32, 0.0);
        },
        .sliding_window_size = gf.getU32(std.fmt.bufPrint(&key_buf, "{s}.attention.sliding_window", .{prefix}) catch "") orelse 0,
        .rope_scaling_factor = blk: {
            const rsk = std.fmt.bufPrint(&key_buf, "{s}.rope.scaling.factor", .{prefix}) catch break :blk @as(f32, 0.0);
            break :blk gf.getF32(rsk) orelse 0.0;
        },
        .rope_attn_factor = blk: {
            const atk = std.fmt.bufPrint(&key_buf, "{s}.rope.scaling.attn_factor", .{prefix}) catch break :blk @as(f32, 1.0);
            break :blk gf.getF32(atk) orelse 1.0;
        },
        .rope_original_context = gf.getU32(std.fmt.bufPrint(&key_buf, "{s}.rope.scaling.original_context_length", .{prefix}) catch "") orelse 0,
        .rope_sections = blk: {
            var sections = [_]u32{ 0, 0, 0, 0 };
            if (gf.metadata.get(std.fmt.bufPrint(&key_buf, "{s}.rope.dimension_sections", .{prefix}) catch "")) |val| {
                switch (val) {
                    .array => |arr| {
                        const n = @min(arr.len, sections.len);
                        for (arr[0..n], 0..) |item, i| sections[i] = item.asU32() orelse 0;
                    },
                    else => {},
                }
            }
            break :blk sections;
        },
    };
}

fn extractConfig(gf: *const gguf.GGUFFile) ModelConfig {
    return extractConfigWithLogging(gf, true);
}

/// Inspect a GGUF file and extract only the normalized model configuration.
/// @param path Path to the GGUF file on disk.
/// @param allocator Allocator used for the parsed metadata structures.
/// @returns A ModelConfig derived from GGUF metadata without uploading tensors to the GPU.
pub fn inspectConfig(path: []const u8, allocator: std.mem.Allocator) !ModelConfig {
    const file = try std.Io.Dir.cwd().openFile(host_io.io, path, .{});
    defer {
        var close_file = file;
        close_file.close(host_io.io);
    }

    const stat = try file.stat(host_io.io);
    const mmap_data = try std.posix.mmap(
        null,
        stat.size,
        .{ .READ = true },
        .{ .TYPE = .PRIVATE },
        file.handle,
        0,
    );
    defer std.posix.munmap(mmap_data);

    var gf = try gguf.parseWithOptions(mmap_data, allocator, .{ .log_summary = false });
    defer gf.deinit();

    var config = extractConfigWithLogging(&gf, false);
    _ = try applyInklingConfig(&config, &gf);
    return config;
}

/// Inspect a GGUF file and return a `ModelInspection` containing the normalized
/// model config, the on-disk file size, total tensor byte count, offloadable
/// (MoE expert) tensor byte count, tensor count, and metadata key count.
/// Does not allocate GPU resources or upload tensors.
/// @param path Path to the GGUF file on disk.
/// @param allocator Allocator used for the parsed GGUF metadata structures.
/// @returns A `ModelInspection` with config and tensor/file size statistics.
pub fn inspectModel(path: []const u8, allocator: std.mem.Allocator) !ModelInspection {
    const file = try std.Io.Dir.cwd().openFile(host_io.io, path, .{});
    defer {
        var close_file = file;
        close_file.close(host_io.io);
    }

    const stat = try file.stat(host_io.io);
    const mmap_data = try std.posix.mmap(
        null,
        stat.size,
        .{ .READ = true },
        .{ .TYPE = .PRIVATE },
        file.handle,
        0,
    );
    defer std.posix.munmap(mmap_data);

    var gf = try gguf.parseWithOptions(mmap_data, allocator, .{ .log_summary = false });
    defer gf.deinit();

    var config = extractConfigWithLogging(&gf, false);
    const inkling_layout = try applyInklingConfig(&config, &gf);
    var tensor_bytes: u64 = 0;
    var offloadable_tensor_bytes: u64 = 0;
    for (gf.tensors.items) |tensor_info| {
        // Qwen4's PLE n-gram table is read from the file mapping, never VRAM
        // (loader_cuda.tensorStaysOnHost).
        if (config.architecture == .qwen4 and std.mem.eql(u8, tensor_info.name, "per_layer_token_embd.weight")) continue;
        const raw_size = tensor_info.sizeBytes();
        const sz = if (inkling_layout != null) std.mem.alignForward(u64, raw_size, 4) else raw_size;
        tensor_bytes += sz;
        if (isExpertTensorFor(config.architecture, tensor_info.name)) offloadable_tensor_bytes += sz;
    }

    return .{
        .config = config,
        .file_size = stat.size,
        .tensor_bytes = tensor_bytes,
        .offloadable_tensor_bytes = offloadable_tensor_bytes,
        .kv_dimension_sum = inspectionKvDimensionSum(&gf, config),
        .tensor_count = gf.tensor_count,
        .metadata_count = gf.metadata.count(),
    };
}

fn inspectionKvDimensionSum(gf: *const gguf.GGUFFile, config: ModelConfig) ?u64 {
    if (config.architecture != .gemma or config.hidden_dim == 0) return null;
    const fallback = memory_plan.kvDimensionFromProjections(config.n_kv_heads * config.head_dim, null, null);
    var sum: u64 = 0;
    for (0..@as(usize, config.n_layers) + config.n_nextn_layers) |layer| {
        var used_fallback = true;
        const dim = blk: {
            var name: [128]u8 = undefined;
            const key_name = std.fmt.bufPrint(&name, "blk.{d}.attn_k.weight", .{layer}) catch break :blk fallback;
            const key = gf.findTensor(key_name) orelse break :blk fallback;
            if (key.numElements() % config.hidden_dim != 0) break :blk fallback;
            const key_rows = std.math.cast(u32, key.numElements() / config.hidden_dim) orelse break :blk fallback;
            const value_name = std.fmt.bufPrint(&name, "blk.{d}.attn_v.weight", .{layer}) catch break :blk fallback;
            // Global Gemma layers can reuse K as V; the runtime still owns
            // both caches, so count this width once and let the profile double it.
            const value = gf.findTensor(value_name) orelse key;
            if (value.numElements() % config.hidden_dim != 0) break :blk fallback;
            const value_rows = std.math.cast(u32, value.numElements() / config.hidden_dim) orelse break :blk fallback;
            used_fallback = key_rows == 0 or key_rows % 32 != 0 or key_rows != value_rows;
            break :blk memory_plan.kvDimensionFromProjections(fallback, key_rows, value_rows);
        };
        if (used_fallback) log.debug("Model preflight layer {d}: conservative KV width {d}; missing, mismatched or unaligned projections", .{ layer, dim });
        sum += dim;
    }
    return sum;
}

/// Load a GGUF model: memory-map the file, parse headers, and DMA tensors to GPU VRAM.
/// @param path Path to the GGUF file on disk.
/// @param instance Active Vulkan instance used for buffer allocation.
/// @param cmd_pool Command pool used for staging copy operations.
/// @param allocator Allocator used for metadata, tensor lists, and temporary state.
/// @returns A fully populated Model with parsed metadata and uploaded tensors.
pub fn load(
    path: []const u8,
    instance: *const Instance,
    cmd_pool: *const CommandPool,
    allocator: std.mem.Allocator,
) !Model {
    log.info("Loading model: {s}", .{path});

    // Open and memory-map the file
    const file = try std.Io.Dir.cwd().openFile(host_io.io, path, .{});
    errdefer file.close(host_io.io);

    const stat = try file.stat(host_io.io);
    const file_size = stat.size;
    log.info("File size: {d} MB", .{file_size / (1024 * 1024)});

    const mmap_data = try std.posix.mmap(
        null,
        file_size,
        .{ .READ = true },
        .{ .TYPE = .PRIVATE },
        file.handle,
        0,
    );
    errdefer std.posix.munmap(mmap_data);

    // Parse GGUF headers
    var gf = try gguf.parse(mmap_data, allocator);
    errdefer gf.deinit();

    const is_inkling = std.mem.eql(u8, gf.getString("general.architecture") orelse "", inkling.architecture);
    var config = extractConfigWithLogging(&gf, !is_inkling);
    const inkling_layout = try applyInklingConfig(&config, &gf);
    if (inkling_layout) |layout| {
        log.info("Architecture: {s} | {d} layers | {d} heads ({d} KV) | dim {d} | vocab {d}", .{
            inkling.architecture, layout.layers, layout.heads, layout.kv_heads, layout.hidden, layout.vocab,
        });
    }
    if (config.architecture == .unknown) {
        log.err("Unsupported model architecture. Supported: qwen2, qwen2_moe, qwen35, mistral, mamba, jamba", .{});
        return error.UnsupportedArchitecture;
    }

    // Load tensors to GPU
    var loaded_tensors: std.ArrayList(LoadedTensor) = .empty;
    errdefer {
        for (loaded_tensors.items) |*t| {
            var buf = t.gpu_buffer;
            buf.deinit();
        }
        loaded_tensors.deinit(allocator);
    }

    // Pass 1: sum tensor totals so the offload decision sees the model size
    // before any allocation happens. This is cheap (just integer adds) and
    // lets us avoid offloading when the model fits in VRAM.
    var total_tensor_bytes: u64 = 0;
    var offloadable_tensor_bytes: u64 = 0;
    for (gf.tensors.items) |tensor_info| {
        const raw_size = tensor_info.sizeBytes();
        const sz = if (is_inkling) std.mem.alignForward(u64, raw_size, 4) else raw_size;
        if (is_inkling and sz > instance.device_props.limits.maxStorageBufferRange) {
            log.err("Inkling tensor {s} exceeds the device storage buffer range", .{tensor_info.name});
            return error.InklingStorageBufferRangeExceeded;
        }
        total_tensor_bytes += sz;
        if (isExpertTensorFor(config.architecture, tensor_info.name)) offloadable_tensor_bytes += sz;
    }
    // The 14.9 GB Inkling Q4_0 checkpoint can fit in 16 GiB with its compact
    // sliding caches. The generic 20% reserve would offload it unnecessarily.
    const inkling_offload = if (is_inkling) switch (readOffloadOverride()) {
        .force_on => true,
        .force_off => false,
        .auto => total_tensor_bytes > instance.vramBytes() -| inkling.vulkan_memory_reserve,
    } else blk: {
        _ = decideOffloadForLoad(total_tensor_bytes, offloadable_tensor_bytes, instance.vramBytes());
        break :blk false;
    };

    // With speculative decoding off, the appended NextN block never runs, so
    // its weights are not uploaded at all (see isAppendedNextnTensor). The
    // engine's mtpModelEligible() then finds no NextN tensors and stays off,
    // which is consistent: the two decisions read the same switch.
    const skip_nextn = config.n_nextn_layers > 0 and !mtpWantedFromEnv();
    const first_nextn_layer = config.n_layers;
    var skipped_nextn_bytes: u64 = 0;

    // A full embedding/expert tensor can require hundreds of MiB of temporary
    // pinned host memory. Reuse one bounded window for all device-local weights.
    // Each transfer completes before that window is overwritten.
    const upload_plan = @import("../gpu/upload_plan.zig");
    var largest_device_tensor: u64 = 0;
    for (gf.tensors.items) |tensor_info| {
        if (skip_nextn and isAppendedNextnTensor(tensor_info.name, first_nextn_layer)) continue;
        if (!offloadTensor(tensor_info.name, is_inkling, inkling_offload)) {
            const size = tensor_info.sizeBytes();
            largest_device_tensor = @max(largest_device_tensor, if (is_inkling) std.mem.alignForward(u64, size, 4) else size);
        }
    }
    var staging: ?Buffer = if (largest_device_tensor != 0)
        try Buffer.initStaging(instance, upload_plan.stagingCapacity(largest_device_tensor))
    else
        null;
    defer if (staging) |*window| window.deinit();

    var total_vram: u64 = 0;
    var total_host_visible: u64 = 0;
    const load_arch_str = gf.getString("general.architecture") orelse "";
    const muse_rope_permute = parseArchitecture(load_arch_str) == .muse_glimmer;
    const muse_hidden_dim: u64 = gf.getU32("muse-glimmer.embedding_length") orelse 0;
    const muse_head_dim: u64 = gf.getU32("muse-glimmer.attention.key_length") orelse 0;
    for (gf.tensors.items) |tensor_info| {
        const tensor_size = tensor_info.sizeBytes();
        if (skip_nextn and isAppendedNextnTensor(tensor_info.name, first_nextn_layer)) {
            skipped_nextn_bytes += tensor_size;
            continue;
        }
        const data_offset = gf.tensor_data_offset + tensor_info.offset;
        const mmap_src = mmap_data[data_offset..][0..@intCast(tensor_size)];
        const permuted_owned: ?[]u8 = if (muse_rope_permute)
            try config_mod.museRopePermutedCopy(allocator, tensor_info.name, mmap_src, tensor_info.numElements(), muse_hidden_dim, muse_head_dim)
        else
            null;
        defer if (permuted_owned) |pbuf| allocator.free(pbuf);
        const src_data: []const u8 = permuted_owned orelse mmap_src;
        const gpu_size = if (is_inkling) std.mem.alignForward(u64, tensor_size, 4) else tensor_size;
        const offload = offloadTensor(tensor_info.name, is_inkling, inkling_offload);

        var gpu_buf = blk: {
            if (offload) {
                break :blk try Buffer.initHostVisibleStorage(instance, gpu_size);
            } else {
                break :blk try Buffer.initDeviceLocal(
                    instance,
                    gpu_size,
                    vk.c.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                );
            }
        };
        errdefer gpu_buf.deinit();

        if (offload) {
            // Host-visible: GPU reads directly over PCIe; memcpy from mmap, no staging.
            gpu_buf.upload(src_data);
            if (gpu_size > tensor_size) @memset(gpu_buf.mapped.?[tensor_size..gpu_size], 0);
            total_host_visible += gpu_size;
        } else {
            // Source and destination offsets advance together; the last window
            // copies its exact byte count instead of a padded staging capacity.
            // The scan and upload use the same selection rules. Still fail
            // explicitly if that invariant is broken rather than unwrapping null.
            const window = if (staging) |*allocated_window| allocated_window else return error.NoStagingWindow;
            var chunks = try upload_plan.Chunks.init(gpu_size, window.size);
            while (chunks.next()) |chunk| {
                const start: usize = @intCast(chunk.offset);
                const size: usize = @intCast(chunk.size);
                const available = @min(size, src_data.len -| start);
                if (available > 0) window.upload(src_data[start..][0..available]);
                if (available < size) @memset(window.mapped.?[available..size], 0);
                try buffer_mod.copyBufferRegion(instance, cmd_pool.handle, window, &gpu_buf, 0, chunk.offset, chunk.size);
            }
            total_vram += gpu_size;
        }

        try loaded_tensors.append(allocator, .{
            .info = tensor_info,
            .gpu_buffer = gpu_buf,
        });
    }

    if (skipped_nextn_bytes > 0) {
        log.info("NextN/MTP off: skipped {d} MB of appended block weights", .{skipped_nextn_bytes / (1024 * 1024)});
    }
    if (total_host_visible > 0) {
        log.info("Loaded {d} tensors | {d} MB device-local VRAM | {d} MB host-visible (system RAM)", .{
            loaded_tensors.items.len,
            total_vram / (1024 * 1024),
            total_host_visible / (1024 * 1024),
        });
    } else {
        log.info("Loaded {d} tensors | {d} MB VRAM", .{
            loaded_tensors.items.len,
            total_vram / (1024 * 1024),
        });
    }

    return Model{
        .config = config,
        .gguf_file = gf,
        .tensors = loaded_tensors,
        .mmap_data = mmap_data,
        .mmap_file = file,
        .allocator = allocator,
        .inkling_layout = inkling_layout,
    };
}

test "parseArchitecture" {
    try std.testing.expectEqual(Architecture.qwen2, parseArchitecture("qwen2"));
    try std.testing.expectEqual(Architecture.qwen2_moe, parseArchitecture("qwen2moe"));
    try std.testing.expectEqual(Architecture.qwen35, parseArchitecture("qwen35"));
    try std.testing.expectEqual(Architecture.qwen35, parseArchitecture("qwen3_5"));
    try std.testing.expectEqual(Architecture.qwen35, parseArchitecture("qwen3_6"));
    try std.testing.expectEqual(Architecture.mamba, parseArchitecture("mamba"));
    try std.testing.expectEqual(Architecture.unknown, parseArchitecture("gpt2"));
}

test "isMoEExpertTensor matches MoE expert tensor suffixes" {
    // Fused per-layer MoE expert tensors.
    try std.testing.expect(isMoEExpertTensor("blk.0.ffn_gate_exps.weight"));
    try std.testing.expect(isMoEExpertTensor("blk.47.ffn_up_exps.weight"));
    try std.testing.expect(isMoEExpertTensor("blk.7.ffn_down_exps.weight"));
    // Q4_K_M variants emit a separate per-row scale tensor.
    try std.testing.expect(isMoEExpertTensor("blk.3.ffn_down_exps_scale.weight"));

    // Non-expert tensors — must stay device-local.
    try std.testing.expect(!isMoEExpertTensor("blk.0.attn_q.weight"));
    try std.testing.expect(!isMoEExpertTensor("blk.0.attn_k.weight"));
    try std.testing.expect(!isMoEExpertTensor("blk.0.attn_v.weight"));
    try std.testing.expect(!isMoEExpertTensor("blk.0.attn_output.weight"));
    try std.testing.expect(!isMoEExpertTensor("blk.0.ffn_gate.weight"));
    try std.testing.expect(!isMoEExpertTensor("blk.0.ffn_up.weight"));
    try std.testing.expect(!isMoEExpertTensor("blk.0.ffn_down.weight"));
    try std.testing.expect(!isMoEExpertTensor("blk.0.ffn_gate_inp.weight"));
    try std.testing.expect(!isMoEExpertTensor("output.weight"));
    try std.testing.expect(!isMoEExpertTensor("token_embd.weight"));
}

test "shouldOffloadToHost is false until a load decides" {
    // The cache starts at -1 (no decision yet). offloadEnabled returns false in
    // that state, so even MoE expert tensors stay device-local. This is the
    // safe default before any model has been loaded.
    const prev = offload_state.load(.acquire);
    defer offload_state.store(prev, .release);
    offload_state.store(-1, .release);
    try std.testing.expect(!shouldOffloadToHost("blk.0.ffn_gate_exps.weight"));
}

test "computeOffloadDecision: auto fits without offload when weights are small" {
    // 10 GB weights, 30 GB budget → fits comfortably.
    try std.testing.expect(!computeOffloadDecision(.auto, 10 * 1024 * 1024 * 1024, 5 * 1024 * 1024 * 1024, 30 * 1024 * 1024 * 1024));
}

test "computeOffloadDecision: auto enables offload when weights exceed budget but offload-shape fits" {
    // 22 GB weights, 18 GB offloadable, 16 GB budget.
    // Without offload: 22 > 12.8 (16 * 0.8) → doesn't fit.
    // With offload: 22 - 18 = 4 GB ≤ 12.8 → fits.
    try std.testing.expect(computeOffloadDecision(.auto, 22 * 1024 * 1024 * 1024, 18 * 1024 * 1024 * 1024, 16 * 1024 * 1024 * 1024));
}

test "computeOffloadDecision: auto declines for dense model that doesn't fit" {
    // 30 GB dense weights (no offloadable share), 16 GB budget. Offload can't help.
    try std.testing.expect(!computeOffloadDecision(.auto, 30 * 1024 * 1024 * 1024, 0, 16 * 1024 * 1024 * 1024));
}

test "computeOffloadDecision: auto declines when neither full nor offloaded fits" {
    // 100 GB weights, 80 GB offloadable, 16 GB budget. Even offloaded (20 GB) > 12.8 GB usable.
    try std.testing.expect(!computeOffloadDecision(.auto, 100 * 1024 * 1024 * 1024, 80 * 1024 * 1024 * 1024, 16 * 1024 * 1024 * 1024));
}

test "computeOffloadDecision: force_on always offloads (even when it would fit normally)" {
    try std.testing.expect(computeOffloadDecision(.force_on, 1 * 1024 * 1024 * 1024, 1 * 1024 * 1024 * 1024, 100 * 1024 * 1024 * 1024));
}

test "computeOffloadDecision: force_off always disables (even when it wouldn't fit otherwise)" {
    try std.testing.expect(!computeOffloadDecision(.force_off, 100 * 1024 * 1024 * 1024, 80 * 1024 * 1024 * 1024, 16 * 1024 * 1024 * 1024));
}

test "decideOffloadForLoad caches the decision into offload_state" {
    const prev = offload_state.load(.acquire);
    defer offload_state.store(prev, .release);

    // Force_off via the env-aware wrapper is hard to set without setenv; skip.
    // Instead verify the auto path: 10 GB weights, 30 GB budget → fits.
    if (readOffloadOverride() != .auto) return;

    offload_state.store(-1, .release);
    _ = decideOffloadForLoad(10 * 1024 * 1024 * 1024, 5 * 1024 * 1024 * 1024, 30 * 1024 * 1024 * 1024);
    try std.testing.expectEqual(@as(i8, 0), offload_state.load(.acquire));
    try std.testing.expect(!offloadEnabled());

    // 22 GB weights with 18 GB offloadable on a 16 GB budget → offload kicks in.
    _ = decideOffloadForLoad(22 * 1024 * 1024 * 1024, 18 * 1024 * 1024 * 1024, 16 * 1024 * 1024 * 1024);
    try std.testing.expectEqual(@as(i8, 1), offload_state.load(.acquire));
    try std.testing.expect(offloadEnabled());
}

test "shouldOffloadToHost returns true for MoE tensors when gate forced on" {
    // Override the cache directly (same module = field access). The state is
    // restored at end-of-test so the gate-off test above keeps working under
    // any test order.
    const prev = offload_state.load(.acquire);
    defer offload_state.store(prev, .release);
    offload_state.store(1, .release);

    try std.testing.expect(shouldOffloadToHost("blk.0.ffn_gate_exps.weight"));
    try std.testing.expect(shouldOffloadToHost("blk.5.ffn_down_exps.weight"));
    // Dense tensors stay device-local even with gate on — the classifier
    // is independent of the gate.
    try std.testing.expect(!shouldOffloadToHost("blk.0.attn_q.weight"));
    try std.testing.expect(!shouldOffloadToHost("output.weight"));
}

test "shouldOffloadToHost returns false for MoE tensors when gate forced off" {
    const prev = offload_state.load(.acquire);
    defer offload_state.store(prev, .release);
    offload_state.store(0, .release);

    try std.testing.expect(!shouldOffloadToHost("blk.0.ffn_gate_exps.weight"));
    try std.testing.expect(!shouldOffloadToHost("blk.0.attn_q.weight"));
}

test "offloadEnabled reflects cached state and never mutates it" {
    const prev = offload_state.load(.acquire);
    defer offload_state.store(prev, .release);

    // Forced-on cache → returns true, cache unchanged.
    offload_state.store(1, .release);
    try std.testing.expect(offloadEnabled());
    try std.testing.expectEqual(@as(i8, 1), offload_state.load(.acquire));

    // Forced-off cache → returns false, cache unchanged.
    offload_state.store(0, .release);
    try std.testing.expect(!offloadEnabled());
    try std.testing.expectEqual(@as(i8, 0), offload_state.load(.acquire));

    // Uncached state (-1) is the safe default before any load: returns false
    // and stays -1 until decideOffloadForLoad sets it.
    offload_state.store(-1, .release);
    try std.testing.expect(!offloadEnabled());
    try std.testing.expectEqual(@as(i8, -1), offload_state.load(.acquire));
}

test "Gemma inspection keeps mixed KV projections, K-as-V, and conservative fallbacks" {
    const allocator = std.testing.allocator;
    var gf = gguf.GGUFFile{
        .version = .v3,
        .tensor_count = 0,
        .metadata = .{},
        .tensors = .empty,
        .tensor_data_offset = 0,
        .allocator = allocator,
    };
    defer gf.deinit();
    for ([_]struct { name: []const u8, rows: u64 }{
        .{ .name = "blk.0.attn_k.weight", .rows = 4096 },
        .{ .name = "blk.0.attn_v.weight", .rows = 4096 },
        .{ .name = "blk.1.attn_k.weight", .rows = 2048 },
    }) |tensor| {
        try gf.tensors.append(allocator, .{
            .name = try allocator.dupe(u8, tensor.name),
            .n_dims = 2,
            .dims = .{ 5376, tensor.rows, 1, 1 },
            .type_ = .f16,
            .offset = 0,
        });
    }
    var config: ModelConfig = std.mem.zeroes(ModelConfig);
    config.architecture = .gemma;
    config.hidden_dim = 5376;
    config.n_kv_heads = 16;
    config.head_dim = 512;
    config.n_layers = 2;
    try std.testing.expectEqual(@as(?u64, 4096 + 2048), inspectionKvDimensionSum(&gf, config));
    // Missing appended projections reserve the metadata maximum rather than
    // silently omitting a cache. Ordinary layers use the same fallback.
    config.n_nextn_layers = 1;
    try std.testing.expectEqual(@as(?u64, 4096 + 2048 + 8192), inspectionKvDimensionSum(&gf, config));
    config.n_nextn_layers = 0;
    gf.tensors.items[1].dims[1] = 2048; // Mismatched K/V widths.
    try std.testing.expectEqual(@as(?u64, 8192 + 2048), inspectionKvDimensionSum(&gf, config));
    gf.tensors.items[1].dims[1] = 4097; // Not block aligned.
    try std.testing.expectEqual(@as(?u64, 8192 + 2048), inspectionKvDimensionSum(&gf, config));
    gf.tensors.items[1].dims[0] = 5377; // Not a whole projection row.
    try std.testing.expectEqual(@as(?u64, 8192 + 2048), inspectionKvDimensionSum(&gf, config));
    config.architecture = .qwen2;
    try std.testing.expectEqual(@as(?u64, null), inspectionKvDimensionSum(&gf, config));
}

test "extractConfig defaults gemma4 attention scale to 1.0" {
    const allocator = std.testing.allocator;

    var gf = gguf.GGUFFile{
        .version = .v3,
        .tensor_count = 0,
        .metadata = .{},
        .tensors = .empty,
        .tensor_data_offset = 0,
        .allocator = allocator,
    };
    defer gf.deinit();

    try gf.metadata.put(allocator, try allocator.dupe(u8, "general.architecture"), .{ .string = try allocator.dupe(u8, "gemma4") });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "gemma4.block_count"), .{ .uint32 = 30 });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "gemma4.attention.head_count"), .{ .uint32 = 16 });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "gemma4.embedding_length"), .{ .uint32 = 2816 });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "gemma4.attention.key_length"), .{ .uint32 = 512 });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "gemma4.vocab_size"), .{ .uint32 = 262144 });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "gemma4.context_length"), .{ .uint32 = 8192 });

    const cfg = extractConfigWithLogging(&gf, false);
    try std.testing.expectEqual(@as(f32, 1.0), cfg.attn_scale);
}

test "extractConfig excludes appended NextN blocks from decoder layers" {
    const allocator = std.testing.allocator;

    var gf = gguf.GGUFFile{
        .version = .v3,
        .tensor_count = 0,
        .metadata = .{},
        .tensors = .empty,
        .tensor_data_offset = 0,
        .allocator = allocator,
    };
    defer gf.deinit();

    try gf.metadata.put(allocator, try allocator.dupe(u8, "general.architecture"), .{ .string = try allocator.dupe(u8, "qwen35") });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "qwen35.block_count"), .{ .uint32 = 65 });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "qwen35.nextn_predict_layers"), .{ .uint32 = 1 });

    const cfg = extractConfigWithLogging(&gf, false);
    try std.testing.expectEqual(@as(u32, 64), cfg.n_layers);
    try std.testing.expectEqual(@as(u32, 1), cfg.n_nextn_layers);
}

test "extractConfig uses max gemma4 head_count_kv array entry" {
    const allocator = std.testing.allocator;

    var gf = gguf.GGUFFile{
        .version = .v3,
        .tensor_count = 0,
        .metadata = .{},
        .tensors = .empty,
        .tensor_data_offset = 0,
        .allocator = allocator,
    };
    defer gf.deinit();

    const kv_heads = try allocator.alloc(gguf.MetadataValue, 4);
    kv_heads[0] = .{ .int32 = 2 };
    kv_heads[1] = .{ .int32 = 8 };
    kv_heads[2] = .{ .int32 = 4 };
    kv_heads[3] = .{ .int32 = 1 };

    try gf.metadata.put(allocator, try allocator.dupe(u8, "general.architecture"), .{ .string = try allocator.dupe(u8, "gemma4") });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "gemma4.block_count"), .{ .uint32 = 30 });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "gemma4.attention.head_count"), .{ .uint32 = 16 });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "gemma4.attention.head_count_kv"), .{ .array = kv_heads });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "gemma4.embedding_length"), .{ .uint32 = 2816 });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "gemma4.attention.key_length"), .{ .uint32 = 512 });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "gemma4.vocab_size"), .{ .uint32 = 262144 });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "gemma4.context_length"), .{ .uint32 = 8192 });

    const cfg = extractConfigWithLogging(&gf, false);
    try std.testing.expectEqual(@as(u32, 8), cfg.n_kv_heads);
}

test "extractConfig reads rope attention factor for gpt-oss YaRN models" {
    const allocator = std.testing.allocator;

    var gf = gguf.GGUFFile{
        .version = .v3,
        .tensor_count = 0,
        .metadata = .{},
        .tensors = .empty,
        .tensor_data_offset = 0,
        .allocator = allocator,
    };
    defer gf.deinit();

    try gf.metadata.put(allocator, try allocator.dupe(u8, "general.architecture"), .{ .string = try allocator.dupe(u8, "gpt-oss") });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "gpt-oss.block_count"), .{ .uint32 = 24 });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "gpt-oss.attention.head_count"), .{ .uint32 = 64 });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "gpt-oss.attention.head_count_kv"), .{ .uint32 = 8 });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "gpt-oss.embedding_length"), .{ .uint32 = 2880 });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "gpt-oss.attention.key_length"), .{ .uint32 = 512 });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "gpt-oss.vocab_size"), .{ .uint32 = 201088 });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "gpt-oss.context_length"), .{ .uint32 = 131072 });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "gpt-oss.rope.scaling.factor"), .{ .float32 = 32.0 });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "gpt-oss.rope.scaling.attn_factor"), .{ .float32 = 1.75 });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "gpt-oss.rope.scaling.original_context_length"), .{ .uint32 = 4096 });

    const cfg = extractConfigWithLogging(&gf, false);
    try std.testing.expectEqual(@as(f32, 32.0), cfg.rope_scaling_factor);
    try std.testing.expectEqual(@as(f32, 1.75), cfg.rope_attn_factor);
    try std.testing.expectEqual(@as(u32, 4096), cfg.rope_original_context);
}
