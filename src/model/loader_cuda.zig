//! Shared ROCm/CUDA model loading — mmap GGUF weights and upload tensors to
//! the native AMD HIP or NVIDIA CUDA device for the selected forward pass.
//!
//! Unlike the Metal loader (Apple unified memory, zero-copy
//! newBufferWithBytesNoCopy), this loader uses explicit native allocations, so
//! tensors are copied host->device at load time via `cuda_buffer.uploadMmap`.
//! The file mapping is kept alive after upload because the embedding lookup
//! (`dequantEmbeddingRow`) dequantizes a single `token_embd.weight` row on the
//! CPU directly out of the mapping.
//!
//! GGUF parsing and config extraction are backend-agnostic; the config
//! extractor below is copied verbatim from loader_metal.zig (pure metadata
//! reads, no backend dependency). `dequantRow`/`getScaleMinK4` are copied from
//! compute/forward_metal.zig to avoid importing the Metal forward pass (which
//! would drag in Metal-only dependencies).
//! @section Model Format & Loading
const std = @import("std");
const host_io = @import("host_io");
const host_memory = @import("../gpu/host_memory.zig");
const gguf = @import("gguf.zig");
const catalog = @import("catalog.zig");
const config_mod = @import("config.zig");
const ModelConfig = config_mod.ModelConfig;
const GGMLType = gguf.GGMLType;
const shim = @import("../cuda/c.zig").shim;
const cuda_buffer = @import("../cuda/buffer.zig");
const inkling = @import("inkling.zig");
const qwen4 = @import("qwen4.zig");
const qwen4_drafter_file = @import("qwen4_drafter_file.zig");
const fitq_experts = @import("fitq_experts.zig");
const q4k_quantize = @import("q4k_quantize.zig");
const host_parallel = @import("../compute/host_parallel.zig");
const is_rocm = std.mem.eql(u8, @import("build_options").backend, "rocm");
const is_level_zero = std.mem.eql(u8, @import("build_options").backend, "level_zero");
const weight_alignment = 256;
const RocmWeightPlacement = @import("../gpu/native_memory_estimate.zig").RocmWeightPlacement;

const log = std.log.scoped(.loader_cuda);

/// A GGUF tensor descriptor paired with the device buffer holding its weights.
/// `info` carries the on-disk shape/quant/offset metadata; `gpu_buffer` is the
/// device-local copy uploaded at load time.
pub const LoadedTensor = struct {
    info: gguf.TensorInfo,
    gpu_buffer: cuda_buffer.CudaBuffer,
};

/// Runtime model state: parsed config, CUDA context, resident weights and the
/// GGUF mapping used for CPU-side embedding lookup.
pub const Model = struct {
    config: ModelConfig,
    /// CUDA context that owns all device buffers (borrowed; not destroyed here).
    ctx: ?*shim.CudaCtx,
    allocator: std.mem.Allocator,

    // --- internal state ---
    /// Parsed GGUF header/metadata/tensor table (owns tensor-name strings).
    gguf_file: gguf.GGUFFile,
    /// Backing storage for every uploaded tensor; pointers into this array are
    /// stable for the model's lifetime (we never append after `load`).
    tensors: std.ArrayList(LoadedTensor),
    /// Name -> *LoadedTensor index for O(1) lookup by exact tensor name.
    tensor_map: std.StringHashMap(*LoadedTensor),
    /// The memory-mapped GGUF file; kept resident so `dequantEmbeddingRow` can
    /// read the raw `token_embd.weight` bytes on the CPU.
    mmap_data: ?[]align(std.heap.page_size_min) const u8,
    /// Open file handle backing the mapping; closed in `deinit`.
    mmap_file: ?std.Io.File,
    weight_arena: ?cuda_buffer.CudaBuffer = null,
    /// Names of the row-range views `addMergedViews` registers; owned here.
    view_names: std.ArrayList([]u8) = .empty,
    inkling_expert_layout: enum { original, blocked, invalid } = .original,
    placement: RocmWeightPlacement = .{},
    /// A NextN block attached from its own GGUF (attachNextnSidecar).
    sidecar: ?Sidecar = null,
    /// Routed experts from a FITQ file (ZINC_FITQ_EXPERTS); the GGUF's own
    /// routed-expert tensors then stay in the mapping, not on the device.
    fitq: ?fitq_experts.Experts = null,
    /// The trunk's routed experts, when only some fit in VRAM at a time.
    expert_pool: ?ExpertPool = null,
    /// Qwen4's block drafter: the GGUF that ForwardCuda loads it from.
    drafter_path: ?[]const u8 = null,
    /// It drafts in place of a NextN block, which therefore was not loaded.
    drafts_blocks: bool = false,
    /// The picture encoder's file that goes with the model, if one is installed.
    vision_path: ?[]const u8 = null,

    const Sidecar = struct {
        /// Owns the names of `tensors`, which are keys of `tensor_map`.
        file: NextnFile,
        tensors: std.ArrayList(LoadedTensor),
    };

    /// Map the GGUF and upload its weights for the standard native load path.
    pub fn load(allocator: std.mem.Allocator, ctx: ?*shim.CudaCtx, path: []const u8) !Model {
        return loadWithRocmBudget(allocator, ctx, path, 0);
    }

    /// Map the GGUF and upload the selected resident weights to `ctx`.
    /// @param allocator Owns the GGUF metadata, the tensor list, and the name map.
    /// @param ctx Live CUDA context that will own every uploaded weight buffer.
    /// @param path Filesystem path to the GGUF model.
    /// @param rocm_budget Total VRAM on an eligible RDNA4 device, otherwise zero.
    /// @returns A loaded `Model`; call `deinit` to release device and host memory.
    pub fn loadWithRocmBudget(allocator: std.mem.Allocator, ctx: ?*shim.CudaCtx, path: []const u8, rocm_budget: u64) !Model {
        log.info("Loading model (CUDA): {s}", .{path});

        // Open and memory-map the file (read-only, private). The mapping stays
        // alive for the model's lifetime — uploadMmap reads through it and the
        // embedding dequant reads the raw token_embd bytes later.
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

        // Parse GGUF headers (backend-agnostic).
        var gf = try gguf.parse(mmap_data, allocator);
        errdefer gf.deinit();

        var config = try inspectParsedConfig(&gf, true);
        if (config.architecture == .unknown) {
            log.err("Unsupported model architecture in {s}", .{path});
            return error.UnsupportedArchitecture;
        }
        try requireLevelZeroArchitecture(config);

        const repacks = packsGlimmer(config);
        var placement = modelPlacement(&gf, config, file_size, rocm_budget, true);
        // A model that leaves its token table to the host fills the card so far
        // that hipBLAS could not load its kernels beside a scratch reserve, and
        // Qwen 3.8 27B's longer prompts failed. Without it Inkling holds a longer
        // context on a 16 GB card. No launch of these needs scratch.
        const small = placement.host_embeddings or (rocm_budget != 0 and config.architecture == .inkling2_loop);
        if (is_rocm) if (small) shim.rocm_open_small(ctx, @intFromBool(!repacks)) else if (!repacks) shim.rocm_open(ctx);
        var expert_pool: ?ExpertPool = null;
        errdefer if (expert_pool) |*pool| pool.deinit();
        if (comptime is_rocm) if (placement.expert_cache_bytes > 0) {
            expert_pool = ExpertPool.load(ctx, &gf, config, mmap_data) catch |err| blk: {
                log.warn("No expert cache ({s}): keeping whole layers of experts in host memory", .{@errorName(err)});
                placement = modelPlacement(&gf, config, file_size, rocm_budget, false);
                break :blk null;
            };
        };
        // ZINC_DFLASH names a block drafter's GGUF; a managed model's
        // `dflash.gguf` beside its `model.gguf` loads without it.
        var drafter_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
        const drafter = drafterPath(path, config, placement, expert_pool != null, &drafter_buf);
        const drafts_blocks = if (drafter) |file_path| draftsBlocks(allocator, file_path, config, &gf) else false;
        if (drafts_blocks and config.n_nextn_layers == 1) placement.omitted_nextn_layer = config.n_layers;
        if (placement.omitted_nextn_layer != null) {
            config.n_nextn_layers = 0;
            log.info("Keeping the optional NextN block in the GGUF mapping{s}", .{if (drafts_blocks) ": the block drafter drafts" else " for ordinary decode"});
        }
        var arena: ?cuda_buffer.CudaBuffer = null;
        errdefer if (arena) |*allocation| cuda_buffer.freeBuffer(allocation);
        if (weightsInOne(config, placement)) {
            const resident_bytes = try residentWeightBytes(gf.tensors.items, placement, true) - placement.expert_cache_bytes;
            if (placement.host_embeddings and !repacks) {
                const free_bytes = shim.cuda_free_memory(ctx);
                if (resident_bytes > free_bytes) {
                    log.err("ROCm weights need {d} MiB of VRAM, but only {d} MiB is free. Free GPU memory and retry.", .{
                        resident_bytes / (1024 * 1024),
                        free_bytes / (1024 * 1024),
                    });
                    return error.ModelDoesNotFit;
                }
            }
            if (!repacks) arena = try cuda_buffer.createBuffer(ctx, @intCast(resident_bytes));
        }

        // Pre-size the tensor list so its backing buffer never reallocates while
        // we hand out *LoadedTensor pointers into it below.
        var tensors: std.ArrayList(LoadedTensor) = .empty;
        errdefer {
            for (tensors.items) |*t| cuda_buffer.freeBuffer(&t.gpu_buffer);
            tensors.deinit(allocator);
        }
        const merged_views = if (config.architecture == .qwen4) 2 * countMergedQwen4(gf.tensors.items) else 0;
        try tensors.ensureTotalCapacityPrecise(allocator, gf.tensors.items.len + merged_views);

        var tensor_map = std.StringHashMap(*LoadedTensor).init(allocator);
        errdefer tensor_map.deinit();
        try tensor_map.ensureTotalCapacity(@intCast(gf.tensors.items.len + merged_views));

        // ZINC_FITQ_EXPERTS names a FITQ file whose routed experts replace the
        // GGUF's (Qwen4 on ROCm): those GGUF tensors keep only their descriptors.
        const fitq_path: ?[]const u8 = if (is_rocm and config.architecture == .qwen4) host_io.getenv("ZINC_FITQ_EXPERTS") else null;

        // Keep the input embedding descriptor for CPU lookup when its weights
        // remain in the mapping. The decoder never looks up omitted draft tensors.
        var uploaded_bytes: u64 = 0;
        var uploaded_count: usize = 0;
        var arena_offset: usize = 0;
        var host_expert_bytes: u64 = 0;
        var pages = FilePages{ .data = mmap_data, .fd = file.handle };
        for (gf.tensors.items) |info| {
            const src_off: usize = @intCast(try std.math.add(u64, gf.tensor_data_offset, info.offset));
            const sz: usize = @intCast(info.sizeBytes());
            if (sz == 0 or src_off > mmap_data.len or sz > mmap_data.len - src_off)
                return error.InvalidTensorRange;
            if (placement.omitNextnTensor(info.name)) continue;
            const fitq_replaced = fitq_path != null and routedExpertLayer(info.name, config.n_layers) != null;
            const host_embedding = placement.inputEmbeddingOnHost(info.name) or tensorStaysOnHost(info.name) or fitq_replaced;
            const source = mmap_data.ptr + src_off;
            // Prompts read the token table's rows in the mapping: it stays.
            const give_back = !std.mem.eql(u8, info.name, "token_embd.weight") and pages.short(allocator, src_off, sz);
            const buf: cuda_buffer.CudaBuffer = if (fitq_replaced or (repacks and info.type_ == .q4_k))
                .{ .handle = null, .size = 0 }
            else if (host_embedding) blk: {
                log.info("Keeping {s} in the GGUF mapping ({d} MiB)", .{ info.name, sz / (1024 * 1024) });
                break :blk .{ .handle = null, .size = 0 };
            } else if (expertOnHost(info.name, placement)) blk: {
                if (comptime !is_rocm) unreachable;
                if (expert_pool) |*pool| break :blk try pool.view(info.name, routedExpertLayer(info.name, config.n_layers).?);
                host_expert_bytes += sz;
                break :blk try cuda_buffer.uploadHostWeights(ctx, source, sz);
            } else if (placement.tableOnHost(info.name)) blk: {
                if (comptime !is_rocm) unreachable;
                log.info("Keeping {s} in pinned host memory ({d} MiB)", .{ info.name, sz / (1024 * 1024) });
                break :blk try cuda_buffer.uploadHostWeights(ctx, source, sz);
            } else if (arena) |*allocation| blk: {
                arena_offset = std.mem.alignForward(usize, arena_offset, weight_alignment);
                var view = try cuda_buffer.aliasBuffer(allocation, arena_offset, sz);
                errdefer cuda_buffer.freeBuffer(&view);
                if (shim.cuda_copy_mmap(ctx, view.handle, source, sz) == 0)
                    return error.CudaMmapUploadFailed;
                arena_offset += sz;
                break :blk view;
            } else try cuda_buffer.uploadMmap(ctx, source, sz);
            if (give_back) pages.giveBack(src_off, sz);

            tensors.appendAssumeCapacity(.{ .info = info, .gpu_buffer = buf });
            const slot = &tensors.items[tensors.items.len - 1];
            // info.name is owned by the GGUF file (alive for the model lifetime),
            // so it is safe to use directly as the map key.
            tensor_map.putAssumeCapacity(slot.info.name, slot);
            if (buf.handle != null and !expertOnHost(info.name, placement) and !placement.tableOnHost(info.name)) {
                uploaded_bytes += sz;
                uploaded_count += 1;
            }
        }

        if (host_expert_bytes > 0) log.info("Routed experts of layers {d}-{d} stay in pinned host memory ({d} MiB)", .{ placement.host_expert_start.?, config.n_layers - 1, host_expert_bytes / (1024 * 1024) });
        log.info("Uploaded {d} tensors ({d} MB) to GPU", .{
            uploaded_count, uploaded_bytes / (1024 * 1024),
        });
        if (pages.given_back > 0) log.info("System memory is short: {d} MiB of the file were not kept in it for the next load", .{pages.given_back >> 20});

        var view_names: std.ArrayList([]u8) = .empty;
        errdefer {
            for (view_names.items) |name| allocator.free(name);
            view_names.deinit(allocator);
        }
        if (merged_views > 0) try addMergedViews(allocator, &tensors, &tensor_map, &view_names, config.ssm_d_inner);

        var fitq: ?fitq_experts.Experts = null;
        errdefer if (fitq) |*f| f.deinit();
        if (fitq_path) |p| fitq = try fitq_experts.Experts.load(allocator, ctx, p, .{
            .n_layers = config.n_layers,
            .n_experts = config.n_experts,
            .n_embd = config.hidden_dim,
            .n_ff = config.intermediate_dim,
        });

        var model = Model{
            .config = config,
            .ctx = ctx,
            .allocator = allocator,
            .gguf_file = gf,
            .tensors = tensors,
            .tensor_map = tensor_map,
            .mmap_data = mmap_data,
            .mmap_file = file,
            .weight_arena = arena,
            .view_names = view_names,
            .placement = placement,
            .fitq = fitq,
            .expert_pool = expert_pool,
        };
        if (drafter) |file_path| model.drafter_path = try allocator.dupe(u8, file_path);
        model.drafts_blocks = drafts_blocks;
        var companion_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
        if (visionPath(path, config, &companion_buf)) |encoder| model.vision_path = try allocator.dupe(u8, encoder);
        // ZINC_MTP_SIDECAR names a NextN GGUF to attach (see attachNextnSidecar);
        // a managed model's `mtp.gguf` beside its `model.gguf` attaches without
        // it, and ZINC_MTP_SIDECAR=off skips both. Without a sidecar, or when it
        // does not fit this model, MTP stays off.
        if (sidecarPath(path, placement, expert_pool != null, &companion_buf)) |side| {
            if (drafts_blocks)
                log.info("Leaving the NextN block in {s}: the block drafter drafts", .{side})
            else
                model.attachNextnSidecar(side) catch |err| log.warn("Not attaching the NextN block from {s}: {s}", .{ side, @errorName(err) });
        }
        return model;
    }

    /// Change how many places in VRAM the expert pool has, a multiple of
    /// expertStep; the ones both counts have keep their experts.
    /// With any, every layer's expert tensors view the whole pool, and the
    /// caller turns expert ids into places in it (ForwardCuda.cacheExperts).
    /// With none each views its own layer's experts, in host memory.
    pub fn setExpertSlots(self: *Model, slots: u32) !void {
        if (comptime !is_rocm) return;
        const pool = &self.expert_pool.?;
        const had = pool.slots;
        if (slots == had) return;
        errdefer for (&pool.tensors, pool.slices) |*t, slice| cuda_buffer.unmapPages(self.ctx, t, @as(usize, pool.base + had) * slice);
        const step = RocmWeightPlacement.expertStep(.{ pool.slices[0], pool.slices[1], pool.slices[2] }, cuda_buffer.map_page);
        std.debug.assert(slots % step == 0);
        for (&pool.tensors, pool.slices) |*t, slice| {
            if (slots < had) cuda_buffer.unmapPages(self.ctx, t, @as(usize, pool.base + slots) * slice);
            // Memory goes back in the pieces it came in: any later count of
            // slots ends between two of these.
            var at = had;
            while (at < slots) : (at += step) try cuda_buffer.mapPages(self.ctx, t, @as(usize, pool.base + at) * slice, @as(usize, step) * slice);
        }
        pool.slots = slots;
        if ((had == 0) == (slots == 0)) return;
        const side: []LoadedTensor = if (self.sidecar) |*sc| sc.tensors.items else &.{};
        for ([_][]LoadedTensor{ self.tensors.items, side }) |tensors| for (tensors) |*t| {
            const layer = routedExpertLayer(t.info.name, pool.experts / pool.per_layer) orelse continue;
            const place = try pool.view(t.info.name, layer);
            cuda_buffer.freeBuffer(&t.gpu_buffer);
            t.gpu_buffer = place;
        };
    }

    /// Bytes of the weights on the device, as `inspectModel` reports them
    /// before loading (the memory estimate's input).
    pub fn deviceWeightBytes(self: *const Model) !u64 {
        return residentWeightBytes(self.gguf_file.tensors.items, self.placement, weightsInOne(self.config, self.placement));
    }

    /// Look up a tensor by its exact GGUF name (e.g. `"blk.3.attn_q.weight"`).
    /// @returns A pointer to the loaded tensor, or null if absent.
    pub fn get(self: *const Model, name: []const u8) ?*const LoadedTensor {
        return self.tensor_map.get(name);
    }

    /// The GGUF whose per-layer metadata arrays cover layer `L`: an attached
    /// NextN sidecar for its block, else the main file.
    pub fn layerMetadata(self: *const Model, L: u32) *const gguf.GGUFFile {
        if (self.sidecar) |*sc| if (L >= self.config.n_layers) return &sc.file.gguf_file;
        return &self.gguf_file;
    }

    /// Look up a per-layer tensor by formatting `"blk.{layer}.{suffix}"`.
    /// @param layer Zero-based transformer block index.
    /// @param suffix Tensor suffix within the block, e.g. `"attn_q.weight"`.
    /// @returns A pointer to the loaded tensor, or null if absent.
    pub fn getLayer(self: *const Model, layer: u32, suffix: []const u8) ?*const LoadedTensor {
        var buf: [128]u8 = undefined;
        const name = std.fmt.bufPrint(&buf, "blk.{d}.{s}", .{ layer, suffix }) catch return null;
        return self.tensor_map.get(name);
    }

    /// Dequantize one row of `token_embd.weight` to f32 on the CPU.
    /// Reads the raw tensor bytes directly out of the live mapping (no device
    /// round-trip). `token_id` is clamped to the last valid row.
    /// @param token_id Token whose embedding row to fetch.
    /// @param out Destination slice of at least `hidden_dim` f32 values; filled in place.
    pub fn dequantEmbeddingRow(self: *const Model, token_id: u32, out: []f32) void {
        const t = self.get("token_embd.weight") orelse {
            log.warn("token_embd.weight missing; zeroing embedding row", .{});
            @memset(out, 0);
            return;
        };
        const data = self.mmap_data orelse {
            @memset(out, 0);
            return;
        };

        // GGUF stores token_embd as [hidden_dim, vocab_size] (innermost-first):
        // dims[0] = columns per row (hidden), dims[1] = number of rows (vocab).
        const cols: u32 = @intCast(t.info.dims[0]);
        const vocab: u32 = @intCast(t.info.dims[1]);
        const row: u32 = if (token_id >= vocab) (if (vocab > 0) vocab - 1 else 0) else token_id;

        const base: usize = @intCast(self.gguf_file.tensor_data_offset + t.info.offset);
        const sz: usize = @intCast(t.info.sizeBytes());
        const raw = data[base .. base + sz];

        const n = @min(out.len, @as(usize, cols));
        dequantRow(raw, row, cols, t.info.type_, out[0..n]);
    }

    /// Dequantize one row of any tensor that is still in the GGUF mapping.
    /// @param t Tensor from `get`; its rows are `dims[0]` values wide.
    /// @param row Row index; must be below `dims[1]`.
    /// @param out Destination of `dims[0]` values.
    /// @returns `error.TensorNotMapped` when the file mapping is gone.
    pub fn dequantMappedRow(self: *const Model, t: *const LoadedTensor, row: u32, out: []f32) !void {
        dequantRow(try self.mappedBytes(t), row, @intCast(t.info.dims[0]), t.info.type_, out);
    }

    /// Upload the matrices that `loadWithRocmBudget` has left to an engine that
    /// repacks them (packsGlimmer), for one that does not.
    pub fn uploadMatrices(self: *Model) !void {
        var bytes: usize = 0;
        for (self.tensors.items) |*t| if (self.leftOut(t)) {
            bytes = std.mem.alignForward(usize, bytes, weight_alignment) + @as(usize, @intCast(t.info.sizeBytes()));
        };
        self.weight_arena = try cuda_buffer.createBuffer(self.ctx, bytes);
        var at: usize = 0;
        for (self.tensors.items) |*t| if (self.leftOut(t)) {
            const data = try self.mappedBytes(t);
            at = std.mem.alignForward(usize, at, weight_alignment);
            t.gpu_buffer = try cuda_buffer.aliasBuffer(&self.weight_arena.?, at, data.len);
            if (shim.cuda_copy_mmap(self.ctx, t.gpu_buffer.handle, data.ptr, data.len) == 0) return error.CudaMmapUploadFailed;
            at += data.len;
        };
    }

    fn leftOut(self: *const Model, t: *const LoadedTensor) bool {
        return t.gpu_buffer.handle == null and t.info.type_ == .q4_k and !self.placement.inputEmbeddingOnHost(t.info.name);
    }

    /// A tensor's data in the GGUF mapping, or `error.TensorNotMapped`.
    pub fn mappedBytes(self: *const Model, t: *const LoadedTensor) ![]const u8 {
        const data = self.mmap_data orelse return error.TensorNotMapped;
        const base: usize = @intCast(self.gguf_file.tensor_data_offset + t.info.offset);
        return data[base..][0..@intCast(t.info.sizeBytes())];
    }

    /// Some GGUF releases (ggml-org's Qwen4) ship the MTP (NextN) block as a
    /// separate one-block GGUF whose block index is the main model's layer
    /// count. Upload that block and register its tensors under their
    /// `blk.{n_layers}.*` names, as if the main GGUF had appended it. The
    /// sidecar's own token_embd and output are skipped: the main model's are
    /// used. Call before creating the forward pass, which sizes its state by
    /// `config.n_nextn_layers`.
    pub fn attachNextnSidecar(self: *Model, path: []const u8) !void {
        if (self.sidecar != null or self.config.n_nextn_layers != 0) return error.NextnAlreadyPresent;
        var file = try NextnFile.open(self.allocator, path, self.config);
        errdefer file.deinit();
        const gf = &file.gguf_file;
        const data = file.mmap_data;
        const blocks = self.config.n_layers + 1;
        var count: usize = 0;
        for (gf.tensors.items) |info| {
            if (file.holds(info)) count += 1;
        }
        if (count == 0) return error.IncompatibleSidecar;

        var tensors: std.ArrayList(LoadedTensor) = .empty;
        errdefer {
            for (tensors.items) |*t| cuda_buffer.freeBuffer(&t.gpu_buffer);
            tensors.deinit(self.allocator);
        }
        try tensors.ensureTotalCapacityPrecise(self.allocator, count);
        try self.tensor_map.ensureUnusedCapacity(@intCast(count));
        var bytes: u64 = 0;
        // With the expert cache, the block's experts join the trunk's in it.
        var pooled: [3]?gguf.TensorInfo = @splat(null);
        for (gf.tensors.items) |info| {
            if (!file.holds(info)) continue;
            if (self.tensor_map.contains(info.name)) return error.IncompatibleSidecar;
            const off: usize = @intCast(try std.math.add(u64, gf.tensor_data_offset, info.offset));
            const sz: usize = @intCast(info.sizeBytes());
            if (sz == 0 or off > data.len or sz > data.len - off) return error.InvalidTensorRange;
            if (self.expert_pool) |*pool| if (routedExpertLayer(info.name, blocks) != null and pool.takesDraft(info)) {
                pooled[expertKind(info.name)] = info;
                continue;
            };
            const buf = try cuda_buffer.uploadMmap(self.ctx, data.ptr + off, sz);
            tensors.appendAssumeCapacity(.{ .info = info, .gpu_buffer = buf });
            bytes += sz;
        }
        if (pooled[0] != null or pooled[1] != null or pooled[2] != null) {
            const pool = &self.expert_pool.?;
            var q8: [3][]const u8 = undefined;
            for (pooled, &q8) |info, *from| {
                const t = info orelse return error.IncompatibleSidecar;
                from.* = data[@intCast(gf.tensor_data_offset + t.offset)..][0..@intCast(t.sizeBytes())];
            }
            try pool.addDraftLayer(self.ctx, q8);
            for (pooled) |info| {
                var t = info.?;
                t.type_ = .q4_k;
                tensors.appendAssumeCapacity(.{ .info = t, .gpu_buffer = try pool.view(t.name, self.config.n_layers) });
            }
        }
        for (tensors.items) |*t| self.tensor_map.putAssumeCapacity(t.info.name, t);
        self.sidecar = .{ .file = file, .tensors = tensors };
        self.config.n_nextn_layers = 1;
        log.info("Attached the NextN block from {s}: {d} tensors ({d} MB)", .{ path, count, bytes / (1024 * 1024) });
    }

    /// Release device buffers, the GGUF metadata, the name map, and the mapping.
    pub fn deinit(self: *Model) void {
        if (self.drafter_path) |p| self.allocator.free(p);
        self.drafter_path = null;
        if (self.vision_path) |p| self.allocator.free(p);
        self.vision_path = null;
        if (self.fitq) |*f| {
            f.deinit();
            self.fitq = null;
        }
        if (self.sidecar) |*sc| {
            for (sc.tensors.items) |*t| cuda_buffer.freeBuffer(&t.gpu_buffer);
            sc.tensors.deinit(self.allocator);
            sc.file.deinit();
            self.sidecar = null;
        }
        for (self.tensors.items) |*t| {
            cuda_buffer.freeBuffer(&t.gpu_buffer);
        }
        if (self.weight_arena) |*allocation| cuda_buffer.freeBuffer(allocation);
        if (self.expert_pool) |*pool| pool.deinit();
        self.tensors.deinit(self.allocator);
        self.tensor_map.deinit();
        for (self.view_names.items) |name| self.allocator.free(name);
        self.view_names.deinit(self.allocator);

        if (self.mmap_data) |data| {
            std.posix.munmap(data);
            self.mmap_data = null;
        }
        if (self.mmap_file) |f| {
            var file = f;
            file.close(host_io.io);
            self.mmap_file = null;
        }

        self.gguf_file.deinit();
        self.* = undefined;
    }
};

const merged_qwen4 = [_]struct { merged: []const u8, first: []const u8, second: []const u8 }{
    .{ .merged = "attn_qkv_gate.weight", .first = "attn_qkv.weight", .second = "attn_gate.weight" },
    .{ .merged = "ssm_beta_alpha.weight", .first = "ssm_beta.weight", .second = "ssm_alpha.weight" },
};

fn countMergedQwen4(infos: []const gguf.TensorInfo) usize {
    var count: usize = 0;
    for (infos) |info| {
        for (merged_qwen4) |m| {
            if (std.mem.endsWith(u8, info.name, m.merged)) count += 1;
        }
    }
    return count;
}

/// Qwen4 GGUFs store [qkv | z] and [beta | alpha] as one matrix each, because
/// each pair reads the same input. Register both parts under their Qwen 3.6
/// names as row-range views of the merged weight, so the decode and prefill
/// paths find the tensors they already use. The z part has `d_inner` rows; beta
/// and alpha split the rows evenly.
fn addMergedViews(
    allocator: std.mem.Allocator,
    tensors: *std.ArrayList(LoadedTensor),
    map: *std.StringHashMap(*LoadedTensor),
    names: *std.ArrayList([]u8),
    d_inner: u32,
) !void {
    const loaded = tensors.items.len;
    for (0..loaded) |i| {
        const merged = tensors.items[i];
        for (merged_qwen4, 0..) |m, kind| {
            if (!std.mem.endsWith(u8, merged.info.name, m.merged)) continue;
            if (merged.gpu_buffer.handle == null or merged.info.n_dims != 2) return error.InvalidTensorRange;
            const rows = merged.info.dims[1];
            const first_rows: u64 = if (kind == 0) rows -| d_inner else rows / 2;
            if (first_rows == 0 or first_rows >= rows) return error.InvalidTensorRange;
            const row_bytes = merged.info.dims[0] / merged.info.type_.blockSize() * merged.info.type_.bytesPerBlock();
            const prefix = merged.info.name[0 .. merged.info.name.len - m.merged.len];
            var start: u64 = 0;
            for ([_][]const u8{ m.first, m.second }, [_]u64{ first_rows, rows - first_rows }) |suffix, part_rows| {
                const name = try std.fmt.allocPrint(allocator, "{s}{s}", .{ prefix, suffix });
                names.append(allocator, name) catch |err| {
                    allocator.free(name);
                    return err;
                };
                var info = merged.info;
                info.name = name;
                info.dims[1] = part_rows;
                info.offset += start * row_bytes;
                const view = try cuda_buffer.aliasBuffer(&merged.gpu_buffer, @intCast(start * row_bytes), @intCast(part_rows * row_bytes));
                tensors.appendAssumeCapacity(.{ .info = info, .gpu_buffer = view });
                map.putAssumeCapacity(name, &tensors.items[tensors.items.len - 1]);
                start += part_rows;
            }
        }
    }
}

/// Inspect a GGUF model's config without uploading any weights to the GPU.
/// mmaps the file, parses the header, extracts the `ModelConfig`, then unmaps —
/// used by `zinc --check` to report architecture/dims on the CUDA backend.
/// @param path Filesystem path to the GGUF model.
/// @param allocator Owns the transient GGUF metadata (freed before returning).
/// @returns The parsed `ModelConfig`.
pub fn inspectConfig(path: []const u8, allocator: std.mem.Allocator) !ModelConfig {
    return (try inspectModel(path, allocator, 0)).config;
}

pub const ModelInspection = struct {
    config: ModelConfig,
    weights_bytes: u64,
    placement: RocmWeightPlacement,
    /// A block drafter drafts, so that no NextN block loads (Model.drafts_blocks).
    drafts_blocks: bool = false,
    /// Inkling 2 Mini's layout, which sizes its context (inkling.Layout.contextBytes).
    inkling: ?inkling.Layout = null,
};

/// A GGUF with the NextN block of another model, mapped read-only. The block's
/// index is that model's layer count.
const NextnFile = struct {
    gguf_file: gguf.GGUFFile,
    mmap_data: []align(std.heap.page_size_min) const u8,
    mmap_file: std.Io.File,
    trunk_layers: u32,

    /// `error.IncompatibleSidecar` unless the file at `path` was made for a
    /// model of this `config`.
    fn open(allocator: std.mem.Allocator, path: []const u8, config: ModelConfig) !NextnFile {
        const file = try std.Io.Dir.cwd().openFile(host_io.io, path, .{});
        errdefer file.close(host_io.io);
        const stat = try file.stat(host_io.io);
        const data = try std.posix.mmap(null, stat.size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, file.handle, 0);
        errdefer std.posix.munmap(data);
        var gf = try gguf.parse(data, allocator);
        errdefer gf.deinit();
        const arch = gf.getString("general.architecture") orelse return error.IncompatibleSidecar;
        var key_buf: [128]u8 = undefined;
        const blocks = gf.getU32(try std.fmt.bufPrint(&key_buf, "{s}.block_count", .{arch})) orelse 0;
        const nextn = gf.getU32(try std.fmt.bufPrint(&key_buf, "{s}.nextn_predict_layers", .{arch})) orelse 0;
        if (config_mod.parseArchitecture(arch) != config.architecture or nextn != 1 or blocks != config.n_layers + 1)
            return error.IncompatibleSidecar;
        return .{ .gguf_file = gf, .mmap_data = data, .mmap_file = file, .trunk_layers = config.n_layers };
    }

    /// Whether `info` is a tensor of the block. The file's own token table and
    /// LM head are not: the model has them.
    fn holds(self: *const NextnFile, info: gguf.TensorInfo) bool {
        var buf: [32]u8 = undefined;
        const prefix = std.fmt.bufPrint(&buf, "blk.{d}.", .{self.trunk_layers}) catch unreachable;
        return std.mem.startsWith(u8, info.name, prefix);
    }

    fn deinit(self: *NextnFile) void {
        self.gguf_file.deinit();
        std.posix.munmap(self.mmap_data);
        self.mmap_file.close(host_io.io);
        self.* = undefined;
    }
};

/// What loads with a model from other files (inspectCompanions).
pub const Companions = struct {
    /// Resident weights of the NextN block that attaches to the model; 0 if
    /// none does.
    nextn_bytes: u64 = 0,
    /// Whether a block drafter loads with it.
    drafter: bool = false,
};

/// The files that load with the model at `path`, by the rules of
/// Model.loadWithRocmBudget. One that does not fit the model counts as none,
/// as loading goes on without it. `inspection` is the model's own
/// (inspectModel).
pub fn inspectCompanions(path: []const u8, inspection: ModelInspection, allocator: std.mem.Allocator) Companions {
    const pooled = inspection.placement.expert_cache_bytes > 0;
    var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    var found: Companions = .{ .drafter = drafterPath(path, inspection.config, inspection.placement, pooled, &buf) != null };
    if (inspection.config.n_nextn_layers != 0 or inspection.drafts_blocks) return found;
    const side = sidecarPath(path, inspection.placement, pooled, &buf) orelse return found;
    var file = NextnFile.open(allocator, side, inspection.config) catch return found;
    defer file.deinit();
    for (file.gguf_file.tensors.items) |info| {
        // The expert cache holds the block's experts too.
        if (!file.holds(info) or (pooled and routedExpertLayer(info.name, inspection.config.n_layers + 1) != null)) continue;
        found.nextn_bytes += info.sizeBytes();
    }
    return found;
}

/// The kinds of routed-expert tensor, in ExpertPool's order.
const expert_tensors = [3][]const u8{ "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight" };

/// Every routed expert in host memory, and places in VRAM for some of them
/// (Model.setExpertSlots), which ForwardCuda moves there and back
/// (kernels.cu expert_cache_*).
pub const ExpertPool = struct {
    /// Gate, up and down: every expert in host memory, layer by layer, then
    /// `slots` places in VRAM from place `base` on.
    tensors: [3]cuda_buffer.CudaBuffer,
    /// Bytes of one expert's gate, up and down.
    slices: [3]u32,
    /// The trunk's, then a NextN block's once it is attached (addDraftLayer).
    experts: u32,
    per_layer: u32,
    base: u32,
    slots: u32 = 0,

    /// The bytes of one expert's gate, up and down, if every trunk layer has
    /// the same ones in Q4_K, the format whose kernels read experts by place.
    fn sliceBytes(file: *const gguf.GGUFFile, config: ModelConfig) ?[3]u64 {
        var slices: [3]u64 = undefined;
        for (expert_tensors, &slices) |suffix, *slice| for (0..config.n_layers) |layer| {
            var name: [64]u8 = undefined;
            const t = file.findTensor(std.fmt.bufPrint(&name, "blk.{d}.{s}", .{ layer, suffix }) catch return null) orelse return null;
            if (t.type_ != .q4_k or t.dims[2] != config.n_experts) return null;
            const bytes = t.sizeBytes() / config.n_experts;
            if (layer > 0 and bytes != slice.*) return null;
            slice.* = bytes;
        };
        return slices;
    }

    fn load(ctx: ?*shim.CudaCtx, file: *const gguf.GGUFFile, config: ModelConfig, data: []const u8) !ExpertPool {
        const slices = sliceBytes(file, config).?;
        const step = RocmWeightPlacement.expertStep(slices, cuda_buffer.map_page);
        const experts = config.n_layers * config.n_experts;
        if (experts % step != 0 or config.n_experts % step != 0) return error.UnsupportedModel;
        var self = ExpertPool{
            .tensors = undefined,
            .slices = undefined,
            .experts = experts,
            .per_layer = config.n_experts,
            .base = experts + config.n_experts,
        };
        var made: usize = 0;
        errdefer for (self.tensors[0..made]) |*t| cuda_buffer.freeBuffer(t);
        var host: [3][]u8 = undefined;
        for (slices, 0..) |slice, k| {
            self.tensors[k] = try cuda_buffer.reserveBuffer(ctx, @intCast(2 * self.base * slice));
            made += 1;
            self.slices[k] = @intCast(slice);
            host[k] = try cuda_buffer.mapHostPages(ctx, &self.tensors[k], 0, @intCast(experts * slice));
        }
        for (file.tensors.items) |info| {
            const layer = routedExpertLayer(info.name, config.n_layers) orelse continue;
            const k = expertKind(info.name);
            const from: usize = @intCast(file.tensor_data_offset + info.offset);
            const bytes: usize = config.n_experts * slices[k];
            if (from > data.len or bytes > data.len - from) return error.InvalidTensorRange;
            @memcpy(host[k][layer * bytes ..][0..bytes], data[from..][0..bytes]);
        }
        log.info("Routed experts: {d} in host memory ({d} MiB)", .{ experts, experts * self.expertBytes() >> 20 });
        return self;
    }

    /// Whether addDraftLayer can take the expert tensor `info` of a NextN block.
    fn takesDraft(self: *const ExpertPool, info: gguf.TensorInfo) bool {
        return info.type_ == .q8_0 and info.dims[0] % 256 == 0 and info.dims[2] == self.per_layer and
            info.numElements() / 256 * q4k_quantize.q4_k_bytes == @as(u64, self.per_layer) * self.slices[expertKind(info.name)];
    }

    /// Give a NextN block's Q8_0 experts (gate, up, down) the places after the
    /// trunk's, in the trunk's Q4_K: its few drafts then hold only the VRAM
    /// they use, and not 0.8 GiB.
    fn addDraftLayer(self: *ExpertPool, ctx: ?*shim.CudaCtx, q8: [3][]const u8) !void {
        std.debug.assert(self.slots == 0 and self.experts + self.per_layer == self.base);
        const Part = struct {
            src: []const u8,
            dst: []u8,
            fn run(p: *const @This(), begin: usize, end: usize) void {
                q4k_quantize.fromQ8_0(p.src[begin * q4k_quantize.q8_0_bytes .. end * q4k_quantize.q8_0_bytes], p.dst[begin * q4k_quantize.q4_k_bytes .. end * q4k_quantize.q4_k_bytes]);
            }
        };
        errdefer for (&self.tensors, self.slices) |*t, slice| cuda_buffer.unmapPages(ctx, t, @as(usize, self.experts) * slice);
        for (&self.tensors, self.slices, q8) |*t, slice, src| {
            const part = Part{ .src = src, .dst = try cuda_buffer.mapHostPages(ctx, t, @as(usize, self.experts) * slice, @as(usize, self.per_layer) * slice) };
            host_parallel.forRanges(src.len / q4k_quantize.q8_0_bytes, 4096, &part, Part.run);
        }
        self.experts += self.per_layer;
    }

    /// Bytes of one expert.
    pub fn expertBytes(self: *const ExpertPool) u64 {
        return @as(u64, self.slices[0]) + self.slices[1] + self.slices[2];
    }

    /// What the expert tensor `name` of layer `layer` reads: without
    /// places in VRAM its own layer's experts, else all of the pool.
    fn view(self: *const ExpertPool, name: []const u8, layer: u32) !cuda_buffer.CudaBuffer {
        const k = expertKind(name);
        const t = &self.tensors[k];
        if (self.slots > 0) return cuda_buffer.aliasBuffer(t, 0, t.size);
        const bytes = @as(usize, self.per_layer) * self.slices[k];
        return cuda_buffer.aliasBuffer(t, layer * bytes, bytes);
    }

    fn deinit(self: *ExpertPool) void {
        for (&self.tensors) |*t| cuda_buffer.freeBuffer(t);
    }
};

/// ZINC_EXPERT_CACHE: the most MiB of VRAM for cached experts. A number uses
/// the cache on any card, 0 keeps whole layers on either side, and unset leaves
/// both to the card.
pub fn expertCacheMib() ?u64 {
    return std.fmt.parseInt(u64, host_io.getenv("ZINC_EXPERT_CACHE") orelse return null, 10) catch null;
}

fn expertKind(name: []const u8) usize {
    for (expert_tensors, 0..) |suffix, k| if (std.mem.endsWith(u8, name, suffix)) return k;
    unreachable; // routedExpertLayer matched one of them
}

/// Whether Muse Glimmer starts on the engine that repacks 1.5's matrices
/// (forward_glimmer.zig): ZINC_GLIMMER_PACKED=0 keeps the ordinary one. It takes
/// them from the GGUF mapping, so the loader uploads none.
pub fn packsGlimmer(config: ModelConfig) bool {
    return is_rocm and config.architecture == .muse_glimmer and !saysOff(host_io.getenv("ZINC_GLIMMER_PACKED") orelse "");
}

/// Whether the value of an environment switch means no.
fn saysOff(value: []const u8) bool {
    for ([_][]const u8{ "0", "off", "false", "no" }) |word| if (std.ascii.eqlIgnoreCase(value, word)) return true;
    return false;
}

test "a switch is off with 0, off, false or no" {
    for ([_][]const u8{ "0", "off", "OFF", "False", "no" }) |value| try std.testing.expect(saysOff(value));
    for ([_][]const u8{ "", "1", "on", "true", "/models/dflash.gguf" }) |value| try std.testing.expect(!saysOff(value));
}

/// Keeps a load from filling system memory with the model's file on its way to
/// an Intel card. When memory runs out the kernel takes pages back, and its xe
/// driver then moves host buffers of running queues; a queue that does not stop
/// in time for that is reset, and the device is lost. Two loads of files larger
/// than the free memory ended so on an Arc Pro B70 (31 GiB of memory, Linux
/// 7.3.8). So on Level Zero a tensor that would be read from disk into the last
/// `spare` bytes of free memory gives its pages back once it is on the card.
/// What was in memory before, or fits, stays for the next load.
const FilePages = struct {
    data: []align(std.heap.page_size_min) const u8,
    fd: std.posix.fd_t,
    given_back: u64 = 0,

    const spare: u64 = 2 << 30;

    /// Asked before the upload of the `len` bytes at `start` of the file:
    /// whether to call giveBack after it.
    fn short(self: *const FilePages, allocator: std.mem.Allocator, start: usize, len: usize) bool {
        if (comptime !is_level_zero) return false;
        const page = std.heap.pageSize();
        const from = std.mem.alignBackward(usize, start, page);
        const in_memory = allocator.alloc(u8, (start + len - from + page - 1) / page) catch return false;
        defer allocator.free(in_memory);
        std.posix.mincore(@alignCast(@constCast(self.data.ptr + from)), start + len - from, in_memory.ptr) catch return false;
        var on_disk: u64 = 0;
        for (in_memory) |state| on_disk += if (state & 1 == 0) page else 0;
        if (on_disk == 0) return false;
        return (host_memory.unused() orelse return false) < on_disk + spare;
    }

    fn giveBack(self: *FilePages, start: usize, len: usize) void {
        if (comptime !is_level_zero) return;
        const page = std.heap.pageSize();
        const from = std.mem.alignForward(usize, start, page);
        const to = std.mem.alignBackward(usize, start + len, page);
        if (from >= to) return;
        // The page cache keeps pages that a process maps, so unmap them first.
        std.posix.madvise(@alignCast(@constCast(self.data.ptr + from)), to - from, std.posix.MADV.DONTNEED) catch return;
        _ = std.os.linux.fadvise(self.fd, @intCast(from), @intCast(to - from), std.os.linux.POSIX_FADV.DONTNEED);
        self.given_back += to - from;
    }
};

/// Whether host memory can hold `bytes` for good and leave the rest of the
/// model's file, and the system, room.
pub fn hostMemoryFits(bytes: u64) bool {
    return (host_memory.available() orelse return false) >= bytes + (8 << 30);
}

/// `cache`: allow the expert cache where experts do not all fit in VRAM.
fn modelPlacement(file: *const gguf.GGUFFile, config: ModelConfig, file_size: u64, rocm_budget: u64, cache: bool) RocmWeightPlacement {
    if (!is_rocm or file.findTensor("token_embd.weight") == null) return .{};
    var placement = RocmWeightPlacement.choose(config, file_size, rocm_budget, file.findTensor("output.weight") != null);
    if (config.architecture == .qwen4 and host_io.getenv("ZINC_FITQ_EXPERTS") == null) {
        // ZINC_HOST_EXPERT_LAYERS names a count of whole layers on any card.
        const named: ?u32 = if (host_io.getenv("ZINC_HOST_EXPERT_LAYERS")) |raw| std.fmt.parseInt(u32, raw, 10) catch 0 else null;
        var weights: u64 = 0;
        var experts: u64 = 0;
        for (file.tensors.items) |tensor| {
            if (tensorStaysOnHost(tensor.name)) continue;
            weights += tensor.sizeBytes();
            if (routedExpertLayer(tensor.name, config.n_layers) != null) experts += tensor.sizeBytes();
        }
        const layers = @min(config.n_layers, named orelse RocmWeightPlacement.hostExpertLayers(weights, experts, config.n_layers, rocm_budget));
        const mib = expertCacheMib();
        if (cache and named == null and mib != 0 and (layers > 0 or mib != null)) if (ExpertPool.sliceBytes(file, config)) |slices| {
            // Only the head's pre-pass (ForwardCuda.initHeadCopy) spares the
            // 8-bit one from being read whole for every token.
            const head = file.findTensor("output.weight");
            const tables = if (head) |t| t.type_ == .q8_0 and config.hidden_dim % 32 == 0 and config.hidden_dim <= 2048 and !std.mem.eql(u8, host_io.getenv("ZINC_LM_Q4") orelse "1", "0") else false;
            const table_bytes = if (tables) head.?.sizeBytes() + file.findTensor("token_embd.weight").?.sizeBytes() else 0;
            if (hostMemoryFits(experts + table_bytes)) {
                placement.host_expert_start = 0;
                placement.trunk_layers = config.n_layers;
                placement.expert_cache_bytes = RocmWeightPlacement.expert_cache_min_slots * (slices[0] + slices[1] + slices[2]);
                placement.host_tables = tables;
                return placement;
            }
        };
        if (layers > 0) {
            placement.host_expert_start = config.n_layers - layers;
            placement.trunk_layers = config.n_layers;
        }
    }
    return placement;
}

/// Whether `name` is a routed-expert tensor the placement keeps in pinned host
/// memory. A NextN block's experts are past the trunk and are not moved.
fn expertOnHost(name: []const u8, placement: RocmWeightPlacement) bool {
    const start = placement.host_expert_start orelse return false;
    return (routedExpertLayer(name, placement.trunk_layers) orelse return false) >= start;
}

/// Whether all weights on the device share one allocation, where every byte
/// counts: the driver rounds each allocation up to 2 MiB, and the few hundred
/// weights that Qwen4 keeps there beside its expert cache then take 445 MiB more
/// than they have, the room of 260 experts.
fn weightsInOne(config: ModelConfig, placement: RocmWeightPlacement) bool {
    return config.architecture == .inkling2_loop or placement.host_embeddings or placement.expert_cache_bytes > 0;
}

fn residentWeightBytes(tensors: []const gguf.TensorInfo, placement: RocmWeightPlacement, use_arena: bool) !u64 {
    var bytes: u64 = placement.expert_cache_bytes;
    for (tensors) |tensor| {
        if (placement.inputEmbeddingOnHost(tensor.name) or placement.omitNextnTensor(tensor.name) or tensorStaysOnHost(tensor.name) or expertOnHost(tensor.name, placement) or placement.tableOnHost(tensor.name)) continue;
        if (use_arena) bytes = try std.math.add(u64, bytes, (weight_alignment - bytes % weight_alignment) % weight_alignment);
        bytes = try std.math.add(u64, bytes, tensor.sizeBytes());
    }
    return bytes;
}

test "host experts leave the resident weight count, a NextN block's stay" {
    const tensors = [_]gguf.TensorInfo{
        .{ .name = "blk.0.ffn_up_exps.weight", .n_dims = 1, .dims = .{ 4, 1, 1, 1 }, .type_ = .f32, .offset = 0 },
        .{ .name = "blk.1.ffn_up_exps.weight", .n_dims = 1, .dims = .{ 8, 1, 1, 1 }, .type_ = .f32, .offset = 32 },
        .{ .name = "blk.1.ffn_up_shexp.weight", .n_dims = 1, .dims = .{ 1, 1, 1, 1 }, .type_ = .f32, .offset = 64 },
        .{ .name = "blk.2.ffn_up_exps.weight", .n_dims = 1, .dims = .{ 2, 1, 1, 1 }, .type_ = .f32, .offset = 96 },
    };
    try std.testing.expectEqual(@as(u64, 60), try residentWeightBytes(&tensors, .{}, false));
    try std.testing.expectEqual(@as(u64, 28), try residentWeightBytes(&tensors, .{ .host_expert_start = 1, .trunk_layers = 2 }, false));
    try std.testing.expectEqual(@as(u64, 112), try residentWeightBytes(&tensors, .{ .host_expert_start = 0, .trunk_layers = 2, .expert_cache_bytes = 100, .host_tables = true }, false));
}

test "reduced-memory arena aligns resident tensors and excludes host weights" {
    const tensors = [_]gguf.TensorInfo{
        .{ .name = "token_embd.weight", .n_dims = 1, .dims = .{ 32, 1, 1, 1 }, .type_ = .f32, .offset = 0 },
        .{ .name = "blk.0.attn_q.weight", .n_dims = 1, .dims = .{ 1, 1, 1, 1 }, .type_ = .f32, .offset = 128 },
        .{ .name = "blk.2.nextn.eh_proj.weight", .n_dims = 1, .dims = .{ 16, 1, 1, 1 }, .type_ = .f32, .offset = 160 },
        .{ .name = "output.weight", .n_dims = 1, .dims = .{ 3, 1, 1, 1 }, .type_ = .f32, .offset = 224 },
    };
    const placement: RocmWeightPlacement = .{ .host_embeddings = true, .omitted_nextn_layer = 2 };
    try std.testing.expectEqual(@as(u64, weight_alignment + 12), try residentWeightBytes(&tensors, placement, true));
    try std.testing.expectEqual(@as(u64, 208), try residentWeightBytes(&tensors, .{}, false));
}

/// Inspect native tensor payload sizes without uploading any model data.
pub fn inspectModel(path: []const u8, allocator: std.mem.Allocator, rocm_budget: u64) !ModelInspection {
    const file = try std.Io.Dir.cwd().openFile(host_io.io, path, .{});
    defer file.close(host_io.io);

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

    var gf = try gguf.parse(mmap_data, allocator);
    defer gf.deinit();

    var config = try inspectParsedConfig(&gf, false);
    try requireLevelZeroArchitecture(config);
    var placement = modelPlacement(&gf, config, stat.size, rocm_budget, true);
    var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const drafts_blocks = if (drafterPath(path, config, placement, placement.expert_cache_bytes > 0, &buf)) |drafter| draftsBlocks(allocator, drafter, config, &gf) else false;
    if (drafts_blocks and config.n_nextn_layers == 1) placement.omitted_nextn_layer = config.n_layers;
    if (placement.omitted_nextn_layer != null) config.n_nextn_layers = 0;
    return .{
        .config = config,
        .placement = placement,
        .drafts_blocks = drafts_blocks,
        .weights_bytes = try residentWeightBytes(gf.tensors.items, placement, weightsInOne(config, placement)),
        .inkling = if (config.architecture == .inkling2_loop) try inkling.Layout.read(&gf) else null,
    };
}

// ===========================================================================
// Config extraction — copied verbatim from loader_metal.zig:102-294.
// Pure GGUF metadata reads (no backend dependency): reads "{arch}.block_count",
// "{arch}.attention.head_count[_kv]", "{arch}.ssm.*",
// "{arch}.full_attention_interval", rope sections, etc.
// ===========================================================================

/// Extract model configuration from GGUF metadata (platform-independent).
fn extractConfigWithLogging(gf: *const gguf.GGUFFile, log_metadata: bool) ModelConfig {
    const arch_str = gf.getString("general.architecture") orelse "unknown";
    const arch = config_mod.parseArchitecture(arch_str);
    const prefix = arch_str;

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
    const head_dim = blk: {
        const key = std.fmt.bufPrint(&key_buf, "{s}.attention.key_length", .{prefix}) catch break :blk if (n_heads > 0) hidden_dim / n_heads else @as(u32, 0);
        break :blk gf.getU32(key) orelse (if (n_heads > 0) hidden_dim / n_heads else 0);
    };
    const intermediate_dim = blk: {
        const exp_key = std.fmt.bufPrint(&key_buf, "{s}.expert_feed_forward_length", .{prefix}) catch break :blk @as(u32, 0);
        const exp_val = gf.getU32(exp_key);
        if (exp_val) |v| if (v > 0) break :blk v;
        const key = std.fmt.bufPrint(&key_buf, "{s}.feed_forward_length", .{prefix}) catch break :blk @as(u32, 0);
        break :blk gf.getU32(key) orelse 0;
    };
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
        const key = std.fmt.bufPrint(&key_buf, "{s}.vocab_size", .{prefix}) catch break :blk @as(u32, 0);
        const from_meta = gf.getU32(key);
        if (from_meta) |v| if (v > 0) break :blk v;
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
    const rope_dim = gf.getU32(std.fmt.bufPrint(&key_buf, "{s}.rope.dimension_count", .{prefix}) catch "") orelse 0;
    const rms_norm_eps = blk: {
        const key = std.fmt.bufPrint(&key_buf, "{s}.attention.layer_norm_rms_epsilon", .{prefix}) catch break :blk @as(f32, 1e-6);
        break :blk gf.getF32(key) orelse 1e-6;
    };
    const ssm_d_conv = gf.getU32(std.fmt.bufPrint(&key_buf, "{s}.ssm.conv_kernel", .{prefix}) catch "") orelse 0;
    const ssm_d_inner = gf.getU32(std.fmt.bufPrint(&key_buf, "{s}.ssm.inner_size", .{prefix}) catch "") orelse 0;
    const ssm_d_state = gf.getU32(std.fmt.bufPrint(&key_buf, "{s}.ssm.state_size", .{prefix}) catch "") orelse 0;
    const ssm_dt_rank = gf.getU32(std.fmt.bufPrint(&key_buf, "{s}.ssm.time_step_rank", .{prefix}) catch "") orelse 0;
    const ssm_n_group = gf.getU32(std.fmt.bufPrint(&key_buf, "{s}.ssm.group_count", .{prefix}) catch "") orelse 0;
    const full_attn_interval = blk: {
        if (host_io.getenv("ZINC_FULL_ATTN_INTERVAL")) |v| {
            if (std.fmt.parseInt(u32, v, 10)) |parsed| break :blk parsed else |_| {}
        }
        break :blk gf.getU32(std.fmt.bufPrint(&key_buf, "{s}.full_attention_interval", .{prefix}) catch "") orelse
            if (ssm_d_inner > 0) @as(u32, 4) else @as(u32, 1);
    };
    log.info("full_attn_interval = {d} (override: ZINC_FULL_ATTN_INTERVAL)", .{full_attn_interval});
    log.info("rope_dim = {d}, head_dim = {d}, n_head = {d}, n_kv_head = {d}", .{ rope_dim, head_dim, n_heads, n_kv_heads });

    const rope_freq_base: f32 = blk: {
        const key = std.fmt.bufPrint(&key_buf, "{s}.rope.freq_base", .{prefix}) catch break :blk @as(f32, 10000.0);
        const val = gf.metadata.get(key);
        if (val) |v| {
            switch (v) {
                .float32 => |f| break :blk f,
                .uint32 => |u| break :blk @floatFromInt(u),
                else => {},
            }
        }
        break :blk @as(f32, 10000.0);
    };

    if (log_metadata) {
        log.info("Architecture: {s} | {d} layers | {d} heads ({d} KV) | dim {d} | vocab {d}", .{
            arch_str, n_layers, n_heads, n_kv_heads, hidden_dim, vocab_size,
        });
        if (layer_counts.nextn > 0) {
            log.info("NextN/MTP: {d} appended block(s) retained but excluded from ordinary inference", .{layer_counts.nextn});
        } else if (declared_nextn_layers > 0) {
            log.warn("Ignoring invalid NextN/MTP layer count {d} for block_count {d}", .{ declared_nextn_layers, block_count });
        }
        if (n_experts > 0) {
            log.info("MoE: {d} experts, {d} active | intermediate {d} | shared expert {d}", .{
                n_experts, n_experts_used, intermediate_dim, shared_expert_intermediate_dim,
            });
        }
        if (ssm_d_inner > 0) {
            log.info("SSM: d_conv={d} d_inner={d} d_state={d} dt_rank={d} n_group={d}", .{
                ssm_d_conv, ssm_d_inner, ssm_d_state, ssm_dt_rank, ssm_n_group,
            });
        }
    }

    const sliding = slidingLayout(gf, prefix, n_layers, n_kv_heads, head_dim);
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
        .rope_freq_base = rope_freq_base,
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
            const lsk = std.fmt.bufPrint(&key_buf, "{s}.logit_scale", .{prefix}) catch break :blk @as(f32, 0.0);
            break :blk gf.getF32(lsk) orelse 0.0;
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
        .rope_original_context = gf.getU32(std.fmt.bufPrint(&key_buf, "{s}.rope.scaling.original_context_length", .{prefix}) catch "") orelse 0,
        .swa_layer_count = sliding.swa_layers,
        .swa_kv_dim = sliding.swa_kv_dim,
        .global_kv_dim = sliding.global_kv_dim,
    };
}

const SlidingLayout = struct { swa_layers: u32 = 0, swa_kv_dim: u32 = 0, global_kv_dim: u32 = 0 };

/// Per-layer K/V widths from the sliding-window pattern, as ForwardGemma
/// derives its layer geometry: KV heads from head_count_kv (an array or one
/// value), head size from key_length_swa on sliding layers and key_length on
/// the others. Every key is optional: without a pattern of one flag per
/// layer, or with a head_count_kv array of another length, an entry that is
/// not a count, or widths that overflow, the layout is empty and the memory
/// estimate keeps its uniform layers (native_memory_estimate.scratchModelled).
/// Nothing here fails a load.
fn slidingLayout(gf: *const gguf.GGUFFile, prefix: []const u8, n_layers: u32, n_kv_heads: u32, head_dim: u32) SlidingLayout {
    var key_buf: [128]u8 = undefined;
    const flags = switch (gf.metadata.get(std.fmt.bufPrint(&key_buf, "{s}.attention.sliding_window_pattern", .{prefix}) catch return .{}) orelse return .{}) {
        .array => |a| a,
        else => return .{},
    };
    if (flags.len != n_layers) return .{};
    const kv_heads: ?[]gguf.MetadataValue = if (gf.metadata.get(std.fmt.bufPrint(&key_buf, "{s}.attention.head_count_kv", .{prefix}) catch return .{})) |v| switch (v) {
        .array => |a| a,
        else => null,
    } else null;
    if (kv_heads) |a| if (a.len != n_layers) return .{};
    const hd_swa = gf.getU32(std.fmt.bufPrint(&key_buf, "{s}.attention.key_length_swa", .{prefix}) catch return .{}) orelse head_dim;
    var out: SlidingLayout = .{};
    for (flags, 0..) |flag, i| {
        const swa = flag.asBool() orelse return .{};
        const heads = if (kv_heads) |a| a[i].asU32() orelse return .{} else n_kv_heads;
        const dim = std.math.mul(u32, heads, if (swa) hd_swa else head_dim) catch return .{};
        if (swa) {
            out.swa_layers += 1;
            out.swa_kv_dim = @max(out.swa_kv_dim, dim);
        } else out.global_kv_dim = @max(out.global_kv_dim, dim);
    }
    return out;
}

test "the sliding-window pattern gives Gemma's per-layer K/V widths" {
    const allocator = std.testing.allocator;
    var gf = gguf.GGUFFile{ .version = .v3, .tensor_count = 0, .metadata = .{}, .tensors = .empty, .tensor_data_offset = 0, .allocator = allocator };
    defer gf.deinit();
    // Gemma 4 31B's layout, two periods: five sliding layers of 16 x 256, then
    // a global layer of 4 x 512.
    const pattern = try allocator.alloc(gguf.MetadataValue, 12);
    const heads = try allocator.alloc(gguf.MetadataValue, 12);
    for (0..12) |i| {
        pattern[i] = .{ .bool_ = i % 6 != 5 };
        heads[i] = .{ .uint32 = if (i % 6 != 5) 16 else 4 };
    }
    const put = struct {
        fn f(g: *gguf.GGUFFile, a: std.mem.Allocator, key: []const u8, value: gguf.MetadataValue) !void {
            try g.metadata.put(a, try a.dupe(u8, key), value);
        }
    }.f;
    try put(&gf, allocator, "general.architecture", .{ .string = try allocator.dupe(u8, "gemma4") });
    try put(&gf, allocator, "gemma4.block_count", .{ .uint32 = 12 });
    try put(&gf, allocator, "gemma4.attention.head_count", .{ .uint32 = 32 });
    try put(&gf, allocator, "gemma4.attention.key_length", .{ .uint32 = 512 });
    try put(&gf, allocator, "gemma4.attention.key_length_swa", .{ .uint32 = 256 });
    try put(&gf, allocator, "gemma4.attention.sliding_window_pattern", .{ .array = pattern });
    try put(&gf, allocator, "gemma4.attention.head_count_kv", .{ .array = heads });
    const cfg = extractConfigWithLogging(&gf, false);
    try std.testing.expectEqual(@as(u32, 10), cfg.swa_layer_count);
    try std.testing.expectEqual(@as(u32, 4096), cfg.swa_kv_dim);
    try std.testing.expectEqual(@as(u32, 2048), cfg.global_kv_dim);
    // A pattern of another length than the layers leaves the layout empty.
    try std.testing.expectEqual(SlidingLayout{}, slidingLayout(&gf, "gemma4", 13, 16, 512));
}

/// A minimal Gemma 4 GGUF header for the tests below: no sliding-window
/// pattern, no key_length_swa, a scalar head_count_kv, and `pattern` as the
/// attention.sliding_window_pattern value when given.
fn testGemmaHeader(allocator: std.mem.Allocator, pattern: ?gguf.MetadataValue) !gguf.GGUFFile {
    var gf = gguf.GGUFFile{ .version = .v3, .tensor_count = 0, .metadata = .{}, .tensors = .empty, .tensor_data_offset = 0, .allocator = allocator };
    errdefer gf.deinit();
    const entries = [_]struct { []const u8, gguf.MetadataValue }{
        .{ "gemma4.block_count", .{ .uint32 = 12 } },
        .{ "gemma4.attention.head_count", .{ .uint32 = 32 } },
        .{ "gemma4.attention.head_count_kv", .{ .uint32 = 16 } },
        .{ "gemma4.attention.key_length", .{ .uint32 = 512 } },
    };
    try gf.metadata.put(allocator, try allocator.dupe(u8, "general.architecture"), .{ .string = try allocator.dupe(u8, "gemma4") });
    for (entries) |e| try gf.metadata.put(allocator, try allocator.dupe(u8, e[0]), e[1]);
    if (pattern) |p| try gf.metadata.put(allocator, try allocator.dupe(u8, "gemma4.attention.sliding_window_pattern"), p);
    return gf;
}

test "a GGUF without the sliding-window keys loads as before, with an empty layout" {
    const allocator = std.testing.allocator;
    {
        var gf = try testGemmaHeader(allocator, null);
        defer gf.deinit();
        const cfg = extractConfigWithLogging(&gf, false);
        try std.testing.expectEqual(@as(u32, 12), cfg.n_layers);
        try std.testing.expectEqual(@as(u32, 16), cfg.n_kv_heads);
        try std.testing.expectEqual(@as(u32, 512), cfg.head_dim);
        try std.testing.expectEqual(@as(u32, 0), cfg.swa_layer_count);
        try std.testing.expectEqual(@as(u32, 0), cfg.swa_kv_dim);
        try std.testing.expectEqual(@as(u32, 0), cfg.global_kv_dim);
    }
    // A pattern that is not an array, or whose flags are not booleans, is ignored.
    {
        var gf = try testGemmaHeader(allocator, .{ .uint32 = 1 });
        defer gf.deinit();
        try std.testing.expectEqual(SlidingLayout{}, slidingLayout(&gf, "gemma4", 12, 16, 512));
    }
    {
        const strings = try allocator.alloc(gguf.MetadataValue, 12);
        for (strings) |*v| v.* = .{ .float32 = 1.5 };
        var gf = try testGemmaHeader(allocator, .{ .array = strings });
        defer gf.deinit();
        try std.testing.expectEqual(SlidingLayout{}, slidingLayout(&gf, "gemma4", 12, 16, 512));
    }
    // With a boolean pattern, a scalar head_count_kv applies to every layer.
    {
        const pattern = try allocator.alloc(gguf.MetadataValue, 12);
        for (pattern, 0..) |*v, i| v.* = .{ .bool_ = i % 6 != 5 };
        var gf = try testGemmaHeader(allocator, .{ .array = pattern });
        defer gf.deinit();
        try std.testing.expectEqual(SlidingLayout{ .swa_layers = 10, .swa_kv_dim = 16 * 512, .global_kv_dim = 16 * 512 }, slidingLayout(&gf, "gemma4", 12, 16, 512));
    }
}

/// The block drafter that loads with the model at `path`, if any. An installed
/// one is left alone where it would not pay or cannot draft: for a Qwen4 that
/// reads whole layers of experts from host memory (`pooled`: with the expert
/// cache they come to the card), and for a Glimmer outside its packed engine
/// with the token table in host memory.
pub fn drafterPath(path: []const u8, config: ModelConfig, placement: RocmWeightPlacement, pooled: bool, buf: []u8) ?[]const u8 {
    if (!is_rocm or (config.architecture != .qwen4 and config.architecture != .muse_glimmer)) return null;
    const configured: ?[]const u8 = host_io.getenv("ZINC_DFLASH") orelse
        (if ((placement.host_expert_start != null and !pooled) or (placement.host_embeddings and !packsGlimmer(config))) @as([]const u8, "off") else null);
    return companionPath(path, configured, catalog.block_drafter_file_name, buf);
}

/// Whether the block drafter at `path` drafts in place of a NextN block for
/// the model in `file`: it reads that model's 8-bit token table and the 2-bit
/// copy of its 8-bit head (ForwardCuda.loadBlockDrafter).
fn draftsBlocks(allocator: std.mem.Allocator, path: []const u8, config: ModelConfig, file: *const gguf.GGUFFile) bool {
    if (config.architecture != .qwen4) return false;
    for ([_][]const u8{ "token_embd.weight", "output.weight" }) |name|
        if ((file.findTensor(name) orelse return false).type_ != .q8_0) return false;
    for ([_][]const u8{ "ZINC_LM_Q4", "ZINC_LM_Q2", "ZINC_EMBED_GPU_ROWS" }) |name|
        if (saysOff(host_io.getenv(name) orelse "")) return false;
    return qwen4_drafter_file.fits(allocator, path, config.hidden_dim, config.vocab_size);
}

/// The file whose NextN block attaches to the model at `path`, if any. An
/// installed one does not when whole layers of experts had to leave the
/// device: it would push out more of them.
fn sidecarPath(path: []const u8, placement: RocmWeightPlacement, pooled: bool, buf: []u8) ?[]const u8 {
    const configured: ?[]const u8 = host_io.getenv("ZINC_MTP_SIDECAR") orelse
        (if (placement.host_expert_start != null and !pooled) @as([]const u8, "off") else null);
    return companionPath(path, configured, catalog.mtp_sidecar_file_name, buf);
}

/// Whether models of this `config` read pictures here: Qwen4 and, with its
/// packed engine, Muse Glimmer.
pub fn readsPictures(config: ModelConfig) bool {
    return is_rocm and (config.architecture == .qwen4 or packsGlimmer(config));
}

/// The picture encoder for the model at `path`, or null for none.
pub fn visionPath(path: []const u8, config: ModelConfig, buf: []u8) ?[]const u8 {
    if (!readsPictures(config)) return null;
    return companionPath(path, host_io.getenv("ZINC_VISION_FILE"), catalog.vision_file_name, buf);
}

/// A file that goes with the model at `model_path`: the operator's choice (the
/// NextN block's `ZINC_MTP_SIDECAR`, the block drafter's `ZINC_DFLASH`, the
/// picture encoder's `ZINC_VISION_FILE`), else
/// `installed` beside a managed `model.gguf`, if it is there. `off`, `0` or an
/// empty value means none.
fn companionPath(model_path: []const u8, configured: ?[]const u8, installed: []const u8, buf: []u8) ?[]const u8 {
    if (configured) |value| {
        return if (value.len == 0 or saysOff(value)) null else value;
    }
    if (!std.mem.eql(u8, std.fs.path.basename(model_path), "model.gguf")) return null;
    const dir = std.fs.path.dirname(model_path) orelse ".";
    const candidate = std.fmt.bufPrint(buf, "{s}" ++ std.fs.path.sep_str ++ "{s}", .{ dir, installed }) catch return null;
    std.Io.Dir.cwd().access(host_io.io, candidate, .{}) catch return null;
    return candidate;
}

test "a block drafter drafts alone for a Qwen4 with an 8-bit token table and head" {
    const allocator = std.testing.allocator;
    var config = std.mem.zeroes(ModelConfig);
    config.architecture = .qwen4;
    config.hidden_dim = 2048;
    config.vocab_size = 40;
    var tensors = [_]gguf.TensorInfo{
        .{ .name = "token_embd.weight", .n_dims = 2, .dims = .{ 2048, 40, 1, 1 }, .type_ = .q8_0, .offset = 0 },
        .{ .name = "output.weight", .n_dims = 2, .dims = .{ 2048, 40, 1, 1 }, .type_ = .q8_0, .offset = 0 },
    };
    const model: gguf.GGUFFile = .{ .version = .v3, .tensor_count = 2, .metadata = .empty, .tensors = .fromOwnedSlice(&tensors), .tensor_data_offset = 0, .allocator = allocator };
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const bytes = try qwen4_drafter_file.testFile(allocator, 40);
    defer allocator.free(bytes);
    try tmp.dir.writeFile(host_io.io, .{ .sub_path = "dflash.gguf", .data = bytes });
    const path = try tmp.dir.realPathFileAlloc(host_io.io, "dflash.gguf", allocator);
    defer allocator.free(path);
    try std.testing.expect(draftsBlocks(allocator, path, config, &model));
    try std.testing.expect(!draftsBlocks(allocator, "/no/such/file", config, &model));
    // A fine-tuned file's table in 5 bits, which the drafter cannot read.
    tensors[0].type_ = .q5_k;
    try std.testing.expect(!draftsBlocks(allocator, path, config, &model));
    tensors[0].type_ = .q8_0;
    config.architecture = .muse_glimmer;
    try std.testing.expect(!draftsBlocks(allocator, path, config, &model));
}

test "managed models take an installed companion file unless the operator overrides it" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const allocator = std.testing.allocator;
    try tmp.dir.writeFile(host_io.io, .{ .sub_path = "model.gguf", .data = "m" });
    const dir = try tmp.dir.realPathFileAlloc(host_io.io, ".", allocator);
    defer allocator.free(dir);
    const model = try std.fs.path.join(allocator, &.{ dir, "model.gguf" });
    defer allocator.free(model);
    const mtp = catalog.mtp_sidecar_file_name;
    const drafter = catalog.block_drafter_file_name;
    var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    try std.testing.expect(companionPath(model, null, mtp, &buf) == null);
    try tmp.dir.writeFile(host_io.io, .{ .sub_path = mtp, .data = "s" });
    const found = companionPath(model, null, mtp, &buf) orelse return error.TestExpectedEqual;
    try std.testing.expectEqualStrings(mtp, std.fs.path.basename(found));
    try std.testing.expect(companionPath(model, null, drafter, &buf) == null);
    try std.testing.expect(companionPath(model, "off", mtp, &buf) == null);
    try std.testing.expectEqualStrings("/x/other.gguf", companionPath(model, "/x/other.gguf", mtp, &buf).?);
    // A file by path, not the managed layout, needs the variable.
    const other = try std.fs.path.join(allocator, &.{ dir, "Qwen4.gguf" });
    defer allocator.free(other);
    try std.testing.expect(companionPath(other, null, mtp, &buf) == null);
}

test "inspectCompanions counts the NextN block and block drafter installed beside a Qwen4" {
    const allocator = std.testing.allocator;
    // A GGUF with the block of a two-layer model, one of its routed-expert
    // tensors, and the token table such a file repeats.
    var file: std.Io.Writer.Allocating = .init(allocator);
    defer file.deinit();
    const w = &file.writer;
    const put = struct {
        fn string(out: *std.Io.Writer, text: []const u8) !void {
            try out.writeInt(u64, text.len, .little);
            try out.writeAll(text);
        }
        fn count(out: *std.Io.Writer, key: []const u8, value: u32) !void {
            try string(out, key);
            try out.writeInt(u32, 4, .little); // u32
            try out.writeInt(u32, value, .little);
        }
    };
    const tensors = [_]struct { name: []const u8, floats: u64 }{
        .{ .name = "token_embd.weight", .floats = 64 },
        .{ .name = "blk.2.nextn.eh_proj.weight", .floats = 16 },
        .{ .name = "blk.2.ffn_up_exps.weight", .floats = 8 },
    };
    try w.writeAll("GGUF");
    try w.writeInt(u32, 3, .little);
    try w.writeInt(u64, tensors.len, .little);
    try w.writeInt(u64, 3, .little);
    try put.string(w, "general.architecture");
    try w.writeInt(u32, 8, .little); // string
    try put.string(w, "qwen4exp");
    try put.count(w, "qwen4exp.block_count", 3);
    try put.count(w, "qwen4exp.nextn_predict_layers", 1);
    var offset: u64 = 0;
    for (tensors) |t| {
        try put.string(w, t.name);
        try w.writeInt(u32, 1, .little);
        try w.writeInt(u64, t.floats, .little);
        try w.writeInt(u32, 0, .little); // F32
        try w.writeInt(u64, offset, .little);
        offset += std.mem.alignForward(u64, t.floats * 4, 32);
    }
    try w.splatByteAll(0, @intCast(std.mem.alignForward(u64, file.written().len, 32) - file.written().len + offset));

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(host_io.io, .{ .sub_path = "model.gguf", .data = "m" });
    const dir = try tmp.dir.realPathFileAlloc(host_io.io, ".", allocator);
    defer allocator.free(dir);
    const path = try std.fs.path.join(allocator, &.{ dir, "model.gguf" });
    defer allocator.free(path);
    var model: ModelInspection = .{ .config = std.mem.zeroes(ModelConfig), .weights_bytes = 0, .placement = .{} };
    model.config.architecture = .qwen4;
    model.config.n_layers = 2;
    try std.testing.expectEqual(Companions{}, inspectCompanions(path, model, allocator));

    try tmp.dir.writeFile(host_io.io, .{ .sub_path = catalog.mtp_sidecar_file_name, .data = file.written() });
    try tmp.dir.writeFile(host_io.io, .{ .sub_path = catalog.block_drafter_file_name, .data = "d" });
    try std.testing.expectEqual(Companions{ .nextn_bytes = 96, .drafter = is_rocm }, inspectCompanions(path, model, allocator));
    // The block stays out where the drafter drafts in its place.
    model.drafts_blocks = true;
    try std.testing.expectEqual(Companions{ .drafter = is_rocm }, inspectCompanions(path, model, allocator));
    model.drafts_blocks = false;
    // The expert cache holds the block's experts, and the drafter runs beside it.
    model.placement = .{ .host_expert_start = 0, .trunk_layers = 2, .expert_cache_bytes = 1 };
    try std.testing.expectEqual(Companions{ .nextn_bytes = 64, .drafter = is_rocm }, inspectCompanions(path, model, allocator));
    // Neither drafts where whole layers of experts are read from host memory.
    model.placement.expert_cache_bytes = 0;
    try std.testing.expectEqual(Companions{}, inspectCompanions(path, model, allocator));
    // A block made for a model of other layers does not attach.
    model.placement = .{};
    model.config.n_layers = 3;
    try std.testing.expectEqual(Companions{ .drafter = is_rocm }, inspectCompanions(path, model, allocator));
}

/// Return the layer of a routed-expert tensor below `n_layers`
/// (`blk.L.ffn_{gate,up,down}_exps.weight`), or null for any other tensor.
fn routedExpertLayer(name: []const u8, n_layers: u32) ?u32 {
    if (!std.mem.startsWith(u8, name, "blk.")) return null;
    const dot = std.mem.indexOfScalarPos(u8, name, 4, '.') orelse return null;
    const L = std.fmt.parseInt(u32, name[4..dot], 10) catch return null;
    if (L >= n_layers) return null;
    const rest = name[dot + 1 ..];
    for ([_][]const u8{ "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight" }) |t| {
        if (std.mem.eql(u8, rest, t)) return L;
    }
    return null;
}

test "routedExpertLayer matches only the trunk's routed-expert tensors" {
    try std.testing.expectEqual(@as(?u32, 3), routedExpertLayer("blk.3.ffn_up_exps.weight", 40));
    try std.testing.expectEqual(@as(?u32, 39), routedExpertLayer("blk.39.ffn_down_exps.weight", 40));
    try std.testing.expectEqual(@as(?u32, null), routedExpertLayer("blk.40.ffn_gate_exps.weight", 40));
    try std.testing.expectEqual(@as(?u32, null), routedExpertLayer("blk.3.ffn_up_shexp.weight", 40));
    try std.testing.expectEqual(@as(?u32, null), routedExpertLayer("blk.3.ffn_gate_exps.weight.bias", 40));
}

/// Tables gathered row by row on the host each token. Qwen4's PLE n-gram table
/// is about 11.5 GB at IQ4_NL and contributes 16 rows per token, so it stays in
/// the GGUF mapping instead of VRAM.
fn tensorStaysOnHost(name: []const u8) bool {
    return std.mem.eql(u8, name, "per_layer_token_embd.weight");
}

/// The Level Zero bring-up runs forward_cuda.zig's Qwen 3.5-3.8 forward only.
/// Gemma and Muse Glimmer take forwards of their own, Qwen4 and Inkling are
/// ROCm-only, and no native forward has the others (plain Qwen3, GPT-OSS).
/// Refused here, a file is neither uploaded first nor called ready by
/// `zinc --check`.
fn requireLevelZeroArchitecture(config: ModelConfig) !void {
    if (!is_level_zero) return;
    switch (config.architecture) {
        .qwen35, .qwen2_moe => {},
        else => {
            log.err("The Level Zero backend runs Qwen 3.5 to 3.8 only so far, and this file is {s}; use the Vulkan build on Intel", .{@tagName(config.architecture)});
            return error.UnsupportedArchitecture;
        },
    }
}

fn inspectParsedConfig(file: *const gguf.GGUFFile, log_metadata: bool) !ModelConfig {
    const arch = file.getString("general.architecture") orelse "unknown";
    if (std.mem.eql(u8, arch, qwen4.architecture)) {
        const layout = try qwen4.Layout.read(file);
        if (log_metadata) {
            log.info("Qwen4: {d} hyper-connection streams (rank {d}), PLE at layer {?d} ({d} heads x {d}), QSA top-k {d}", .{
                layout.hc, layout.hc_rank, layout.ple_layer, layout.ple_heads, layout.ple_dim, layout.indexer_top_k,
            });
        }
        return extractConfigWithLogging(file, log_metadata);
    }
    if (!std.mem.eql(u8, arch, inkling.architecture)) return extractConfigWithLogging(file, log_metadata);
    if (!is_rocm) return error.UnsupportedArchitecture;
    const layout = try inkling.Layout.read(file);
    var config = extractConfigWithLogging(file, false);
    config.n_heads = layout.heads;
    config.n_kv_heads = layout.kv_heads;
    config.vocab_size = layout.vocab;
    config.intermediate_dim = layout.expert_width;
    config.n_nextn_layers = 0;
    if (log_metadata) {
        log.info("Inkling 2 Mini: {d} layers, {d} heads ({d} KV), {d} experts ({d} active)", .{
            layout.layers, layout.heads, layout.kv_heads, layout.experts, layout.active,
        });
    }
    return config;
}

// ===========================================================================
// Row dequantization — copied from compute/forward_metal.zig (getScaleMinK4 +
// dequantRow). Depends only on std + gguf.GGMLType; used for the CPU embedding
// lookup so we don't pull in the Metal forward pass.
// ===========================================================================

fn getScaleMinK4(j: usize, scales: []const u8) struct { sc: u8, m: u8 } {
    if (j < 4) {
        return .{ .sc = scales[j] & 63, .m = scales[j + 4] & 63 };
    } else {
        return .{
            .sc = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4),
            .m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        };
    }
}

/// Dequantize one row of quantized weight data to f32 values.
/// Supports f32, f16, bf16, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K, and MXFP4.
/// Unsupported types log a warning and zero the output slice.
/// @param raw_data Raw GGUF tensor bytes for the full matrix.
/// @param row Zero-based row index to dequantize.
/// @param cols Number of columns (elements) per row.
/// @param quant_type GGML quantization type describing the on-disk layout.
/// @param output Caller-allocated slice of at least `cols` f32 values; filled in place.
pub fn dequantRow(raw_data: []const u8, row: u32, cols: u32, quant_type: GGMLType, output: []f32) void {
    switch (quant_type) {
        .f32 => {
            const row_bytes = @as(usize, cols) * 4;
            const offset = @as(usize, row) * row_bytes;
            const src: [*]const f32 = @ptrCast(@alignCast(raw_data[offset..].ptr));
            @memcpy(output, src[0..cols]);
        },
        inline .f16, .bf16 => |dtype| {
            const offset = @as(usize, row) * @as(usize, cols) * 2;
            for (0..cols) |i| {
                const byte_off = offset + i * 2;
                const bits = std.mem.readInt(u16, raw_data[byte_off..][0..2], .little);
                output[i] = if (dtype == .bf16)
                    @bitCast(@as(u32, bits) << 16)
                else
                    @floatCast(@as(f16, @bitCast(bits)));
            }
        },
        .q5_0 => {
            const block_size: usize = 32;
            const bpb: usize = 22;
            const bpr = @as(usize, cols) / block_size;
            const row_off = @as(usize, row) * bpr * bpb;
            var out_i: usize = 0;
            for (0..bpr) |b| {
                const bo = row_off + b * bpb;
                const scale_bits = std.mem.readInt(u16, raw_data[bo..][0..2], .little);
                const scale: f32 = @floatCast(@as(f16, @bitCast(scale_bits)));
                const qh = std.mem.readInt(u32, raw_data[bo + 2 ..][0..4], .little);
                const qs = raw_data[bo + 6 .. bo + bpb];
                for (0..16) |j| {
                    const q_byte = qs[j];
                    const lo = q_byte & 0x0F;
                    const hi = q_byte >> 4;
                    const bit_lo = (qh >> @intCast(j)) & 1;
                    const bit_hi = (qh >> @intCast(j + 16)) & 1;
                    output[out_i + j] = scale * @as(f32, @floatFromInt(@as(i32, @intCast(lo | (bit_lo << 4))) - 16));
                    output[out_i + 16 + j] = scale * @as(f32, @floatFromInt(@as(i32, @intCast(hi | (bit_hi << 4))) - 16));
                }
                out_i += block_size;
            }
        },
        .q5_1 => {
            const block_size: usize = 32;
            const bpb: usize = 24;
            const bpr = @as(usize, cols) / block_size;
            const row_off = @as(usize, row) * bpr * bpb;
            var out_i: usize = 0;
            for (0..bpr) |b| {
                const bo = row_off + b * bpb;
                const scale_bits = std.mem.readInt(u16, raw_data[bo..][0..2], .little);
                const scale: f32 = @floatCast(@as(f16, @bitCast(scale_bits)));
                const min_bits = std.mem.readInt(u16, raw_data[bo + 2 ..][0..2], .little);
                const min_val: f32 = @floatCast(@as(f16, @bitCast(min_bits)));
                const qh = std.mem.readInt(u32, raw_data[bo + 4 ..][0..4], .little);
                const qs = raw_data[bo + 8 .. bo + bpb];
                for (0..16) |j| {
                    const q_byte = qs[j];
                    const lo = q_byte & 0x0F;
                    const hi = q_byte >> 4;
                    const bit_lo = (qh >> @intCast(j)) & 1;
                    const bit_hi = (qh >> @intCast(j + 16)) & 1;
                    output[out_i + j] = scale * @as(f32, @floatFromInt(lo | (bit_lo << 4))) + min_val;
                    output[out_i + 16 + j] = scale * @as(f32, @floatFromInt(hi | (bit_hi << 4))) + min_val;
                }
                out_i += block_size;
            }
        },
        .q8_0 => {
            const block_size: usize = 32;
            const bpb: usize = 34;
            const bpr = @as(usize, cols) / block_size;
            const row_off = @as(usize, row) * bpr * bpb;
            var out_i: usize = 0;
            for (0..bpr) |b| {
                const bo = row_off + b * bpb;
                const scale_bits = std.mem.readInt(u16, raw_data[bo..][0..2], .little);
                const scale: f32 = @floatCast(@as(f16, @bitCast(scale_bits)));
                for (0..block_size) |j| {
                    const v: i8 = @bitCast(raw_data[bo + 2 + j]);
                    output[out_i] = @as(f32, @floatFromInt(v)) * scale;
                    out_i += 1;
                }
            }
        },
        .q6_k => {
            const bpb: usize = 210;
            const bpr = @as(usize, cols) / 256;
            const row_off = @as(usize, row) * bpr * bpb;
            var out_i: usize = 0;
            for (0..bpr) |bi| {
                const bb = row_off + bi * bpb;
                const d_bits = std.mem.readInt(u16, raw_data[bb + 208 ..][0..2], .little);
                const d: f32 = @floatCast(@as(f16, @bitCast(d_bits)));

                var ql_off: usize = bb;
                var qh_off: usize = bb + 128;
                var sc_off: usize = bb + 192;
                for (0..2) |_| {
                    for (0..32) |l| {
                        const scale_idx = l / 16;
                        const ql_lo = raw_data[ql_off + l];
                        const ql_hi = raw_data[ql_off + l + 32];
                        const qh = raw_data[qh_off + l];

                        const rq0: u8 = (ql_lo & 0xF) | (((qh >> 0) & 3) << 4);
                        const rq1: u8 = (ql_hi & 0xF) | (((qh >> 2) & 3) << 4);
                        const rq2: u8 = (ql_lo >> 4) | (((qh >> 4) & 3) << 4);
                        const rq3: u8 = (ql_hi >> 4) | (((qh >> 6) & 3) << 4);

                        const q0: f32 = @floatFromInt(@as(i16, @intCast(rq0)) - 32);
                        const q1: f32 = @floatFromInt(@as(i16, @intCast(rq1)) - 32);
                        const q2: f32 = @floatFromInt(@as(i16, @intCast(rq2)) - 32);
                        const q3: f32 = @floatFromInt(@as(i16, @intCast(rq3)) - 32);

                        const s0: f32 = @floatFromInt(@as(i8, @bitCast(raw_data[sc_off + scale_idx])));
                        const s1: f32 = @floatFromInt(@as(i8, @bitCast(raw_data[sc_off + scale_idx + 2])));
                        const s2: f32 = @floatFromInt(@as(i8, @bitCast(raw_data[sc_off + scale_idx + 4])));
                        const s3: f32 = @floatFromInt(@as(i8, @bitCast(raw_data[sc_off + scale_idx + 6])));

                        output[out_i + l] = d * s0 * q0;
                        output[out_i + 32 + l] = d * s1 * q1;
                        output[out_i + 64 + l] = d * s2 * q2;
                        output[out_i + 96 + l] = d * s3 * q3;
                    }
                    ql_off += 64;
                    qh_off += 32;
                    sc_off += 8;
                    out_i += 128;
                }
            }
        },
        .q5_k => {
            const bpb: usize = 176;
            const bpr = @as(usize, cols) / 256;
            const row_off = @as(usize, row) * bpr * bpb;
            var out_i: usize = 0;
            for (0..bpr) |bi| {
                const bb = row_off + bi * bpb;
                const d_bits = std.mem.readInt(u16, raw_data[bb..][0..2], .little);
                const d: f32 = @floatCast(@as(f16, @bitCast(d_bits)));
                const dm_bits = std.mem.readInt(u16, raw_data[bb + 2 ..][0..2], .little);
                const dmin: f32 = @floatCast(@as(f16, @bitCast(dm_bits)));
                const scales = raw_data[bb + 4 .. bb + 16];
                const qh = raw_data[bb + 16 .. bb + 48];
                const qs = raw_data[bb + 48 .. bb + 176];
                var is: usize = 0;
                for (0..4) |j| {
                    const sm0 = getScaleMinK4(is, scales);
                    const d1 = d * @as(f32, @floatFromInt(sm0.sc));
                    const m1 = dmin * @as(f32, @floatFromInt(sm0.m));
                    const sm1 = getScaleMinK4(is + 1, scales);
                    const d2 = d * @as(f32, @floatFromInt(sm1.sc));
                    const m2 = dmin * @as(f32, @floatFromInt(sm1.m));

                    for (0..32) |l| {
                        const ql_lo: u8 = qs[j * 32 + l] & 0xF;
                        const ql_hi: u8 = qs[j * 32 + l] >> 4;
                        const hb_lo: u8 = (qh[l] >> @intCast(j * 2)) & 1;
                        const hb_hi: u8 = (qh[l] >> @intCast(j * 2 + 1)) & 1;
                        output[out_i + l] = d1 * @as(f32, @floatFromInt(ql_lo | (hb_lo << 4))) - m1;
                        output[out_i + 32 + l] = d2 * @as(f32, @floatFromInt(ql_hi | (hb_hi << 4))) - m2;
                    }
                    out_i += 64;
                    is += 2;
                }
            }
        },
        .q4_k => {
            const bpb: usize = 144;
            const bpr = @as(usize, cols) / 256;
            const row_off = @as(usize, row) * bpr * bpb;
            var out_i: usize = 0;
            for (0..bpr) |bi| {
                const bb = row_off + bi * bpb;
                const d_bits = std.mem.readInt(u16, raw_data[bb..][0..2], .little);
                const d: f32 = @floatCast(@as(f16, @bitCast(d_bits)));
                const dm_bits = std.mem.readInt(u16, raw_data[bb + 2 ..][0..2], .little);
                const dmin: f32 = @floatCast(@as(f16, @bitCast(dm_bits)));
                const scales = raw_data[bb + 4 .. bb + 16];
                const qs = raw_data[bb + 16 .. bb + 144];
                var is: usize = 0;
                var qo: usize = 0;
                for (0..4) |_| {
                    const sm0 = getScaleMinK4(is, scales);
                    const d1 = d * @as(f32, @floatFromInt(sm0.sc));
                    const m1 = dmin * @as(f32, @floatFromInt(sm0.m));
                    const sm1 = getScaleMinK4(is + 1, scales);
                    const d2 = d * @as(f32, @floatFromInt(sm1.sc));
                    const m2 = dmin * @as(f32, @floatFromInt(sm1.m));
                    for (0..32) |l| {
                        output[out_i] = d1 * @as(f32, @floatFromInt(qs[qo + l] & 0xF)) - m1;
                        out_i += 1;
                    }
                    for (0..32) |l| {
                        output[out_i] = d2 * @as(f32, @floatFromInt(qs[qo + l] >> 4)) - m2;
                        out_i += 1;
                    }
                    qo += 32;
                    is += 2;
                }
            }
        },
        .iq4_nl => qwen4.dequantIq4NlRow(raw_data, row, cols, output),
        .mxfp4 => {
            const bpb: usize = 17;
            const bpr = @as(usize, cols) / 32;
            const row_off = @as(usize, row) * bpr * bpb;
            const lut = [16]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6 };
            var out_i: usize = 0;
            for (0..bpr) |b| {
                const bo = row_off + b * bpb;
                const exp_byte = raw_data[bo];
                const d: f32 = @bitCast(if (exp_byte == 0) @as(u32, 0x00400000) else @as(u32, @intCast(exp_byte)) << 23);
                const qs = raw_data[bo + 1 .. bo + 17];
                for (0..16) |j| {
                    output[out_i + j] = d * lut[qs[j] & 0x0F];
                    output[out_i + j + 16] = d * lut[qs[j] >> 4];
                }
                out_i += 32;
            }
        },
        else => {
            log.warn("Unsupported quant type {d}, using zeros", .{@backingInt(quant_type)});
            @memset(output, 0);
        },
    }
}
