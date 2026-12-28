//! CLI entrypoints for configuring ZINC and starting local inference.
//! @section CLI & Entrypoints
//! This module wires together GPU initialization, model loading, tokenization,
//! and the single-process decode loop used for prompt-mode execution.
const builtin = @import("builtin");
const std = @import("std");
const host_io = @import("host_io");
const build_info = @import("build_info.zig");
const upgrade_mod = @import("upgrade.zig");
const diagnostic_report = @import("diagnostic_report.zig");
const capabilities_mod = @import("server/capabilities.zig");
const host_memory_mod = @import("server/host_memory.zig");
const gpu = @import("gpu/interface.zig");
const runtime_assets = @import("runtime_assets.zig");
const catalog_mod = @import("model/catalog.zig");
const diagnostics_mod = if (gpu.is_vulkan)
    @import("diagnostics.zig")
else if (gpu.is_metal)
    @import("diagnostics_metal.zig")
else
    struct {
        pub const ManagedModelInfo = struct {
            id: []const u8,
            display_name: []const u8,
            file_name: []const u8,
            size_bytes: u64,
            required_vram_bytes: u64,
            status_label: []const u8,
        };

        pub fn run(_: anytype, _: std.mem.Allocator) !void {
            return error.DiagnosticsUnsupportedOnThisBackend;
        }
    };
const gguf_mod = @import("model/gguf.zig");
const managed_mod = @import("model/managed.zig");
const hf_mod = @import("model/hf.zig");
const tokenizer_mod = @import("model/tokenizer.zig");
const graph_mod = @import("compute/graph.zig");
const memory_plan = @import("gpu/memory_plan.zig");
const kv_dtype = @import("compute/kv_dtype.zig");
const prefill_policy = @import("compute/prefill_policy.zig");
const kl_eval = @import("compute/kl_eval.zig");
const teacher_force = @import("compute/teacher_force.zig");
const process_lock_mod = @import("gpu/process_lock.zig");
const server_runtime = @import("server/runtime.zig");
// These modules import vulkan/ transitively — only available on Linux until T010-T014 refactor.
// On macOS they are stubbed out; the GPU abstraction refactor will make them platform-independent.
const loader_mod = if (gpu.is_vulkan) @import("model/loader.zig") else struct {};
const architecture_mod = if (gpu.is_vulkan) @import("model/architecture.zig") else struct {};
const forward_mod = if (gpu.is_vulkan) @import("compute/vulkan_inference.zig") else struct {};

// Backend-specific imports (only one branch compiles per platform)
const instance_mod = if (gpu.is_vulkan) @import("vulkan/instance.zig") else gpu.backend;
const gpu_detect = if (gpu.is_vulkan) @import("vulkan/gpu_detect.zig") else struct {};
// Shared CUDA/ROCm orchestration; the selected C shim supplies CUDA or HIP.
const cuda_device_mod = if (gpu.is_cuda) @import("cuda/device.zig") else struct {};
const loader_cuda_mod = if (gpu.is_cuda) @import("model/loader_cuda.zig") else struct {};
const forward_cuda_mod = if (gpu.is_cuda) @import("compute/forward_cuda.zig") else struct {};
const kv_storage_mod = @import("compute/kv_storage.zig");
const host_memory = @import("gpu/host_memory.zig");
const native_memory_estimate = @import("gpu/native_memory_estimate.zig");
const forward_cuda_gemma_mod = if (gpu.is_cuda) @import("compute/forward_cuda_gemma.zig") else struct {};
const forward_inkling_mod = if (gpu.is_rocm) @import("compute/forward_inkling.zig") else struct {};
const forward_glimmer_mod = if (gpu.is_rocm) @import("compute/forward_glimmer.zig") else struct {};
const inkling_model = @import("model/inkling.zig");
// CUDA/ROCm batched serving engine; inactive on Vulkan and Metal.
const cuda_serve_mod = if (gpu.is_cuda) @import("server/cuda_serve.zig") else struct {};
const accelerator_catalog = @import("server/accelerator_model_catalog.zig");
const model_replacement = @import("server/model_replacement.zig");
const http_mod = @import("server/http.zig");
const model_manager_mod = @import("server/model_manager_runtime.zig");
const routes_mod = @import("server/routes.zig");
const request_pictures = @import("server/request_pictures.zig");
const tool_format_mod = @import("server/tool_format.zig");
const model_discovery_mod = @import("server/model_discovery.zig");
const mtp_policy_mod = @import("server/mtp_policy.zig");
const CommandPool = if (gpu.is_vulkan) @import("vulkan/command.zig").CommandPool else struct {
    pub fn init(_: anytype) !@This() {
        return .{};
    }
    pub fn deinit(_: *@This()) void {}
};
const Graph = graph_mod.Graph;

const log = std.log.scoped(.zinc);
const inference_timing_log = std.log.scoped(.forward);
const accelerator_name = if (gpu.is_rocm) "ROCm" else if (gpu.is_level_zero) "Level Zero" else "CUDA";

/// Global flag enabling verbose debug log output when `--debug` is passed or the `ZINC_DEBUG` env var is set.
pub var is_debug_mode: bool = false;

/// Zig standard library options — sets log level to debug and wires the custom log function.
pub const std_options = std.Options{
    .log_level = .debug,
    .logFn = myLogFn,
};

/// Custom log handler that filters debug messages unless `is_debug_mode` is set.
/// @param level Severity level; debug messages are suppressed when `is_debug_mode` is false.
/// @param scope Call-site scope tag; displayed as `(<scope>):` or `: ` for the default scope.
/// @param format Comptime format string passed through to `std.debug.print`.
/// @param args Runtime arguments matched to `format`.
pub fn myLogFn(
    comptime level: std.log.Level,
    comptime scope: @TypeOf(.enum_literal),
    comptime format: []const u8,
    args: anytype,
) void {
    if (level == .debug and !is_debug_mode) return;
    const scope_prefix = if (scope == .default) ": " else "(" ++ @tagName(scope) ++ "): ";
    const prefix = @tagName(level) ++ scope_prefix;
    std.debug.print(prefix ++ format ++ "\n", args);
}

// Force compilation and testing of all modules (platform-conditional).
// Modules that directly import vulkan/ are only compiled on Linux.
// On macOS, Metal-specific modules are compiled instead.
// T010-T014 will refactor compute/ and model/ to use gpu/interface.zig,
// after which all modules compile on both platforms.
comptime {
    if (gpu.is_vulkan) {
        _ = @import("vulkan/vk.zig");
        _ = @import("vulkan/buffer.zig");
        _ = @import("vulkan/pipeline.zig");
        _ = @import("vulkan/command.zig");
        _ = @import("model/catalog.zig");
        _ = @import("model/managed.zig");
        // These modules import vulkan/ directly — Vulkan-only until T010-T014 refactor
        _ = @import("compute/dmmv.zig");
        _ = @import("compute/elementwise.zig");
        _ = @import("compute/attention.zig");
        _ = @import("compute/forward.zig");
        _ = @import("model/loader.zig");
        _ = @import("model/architecture.zig");
        _ = @import("server/model_manager.zig");
        _ = @import("server/routes.zig");
        _ = @import("bench_hot_decode.zig");
    }
    if (gpu.is_metal) {
        _ = @import("metal/device.zig");
        _ = @import("metal/buffer.zig");
        _ = @import("metal/pipeline.zig");
        _ = @import("metal/command.zig");
        _ = @import("model/loader_metal.zig");
        _ = @import("compute/forward_metal.zig");
        _ = @import("server/model_manager_metal.zig");
        _ = @import("server/model_manager_runtime.zig");
        _ = @import("server/routes.zig");
    }
    if (gpu.is_cuda) {
        // CUDA/ROCm: compile the shared native modules and catalog/model helpers.
        _ = @import("cuda/device.zig");
        _ = @import("cuda/buffer.zig");
        _ = @import("cuda/pipeline.zig");
        _ = @import("cuda/command.zig");
        _ = @import("model/loader_cuda.zig");
        _ = @import("model/fitq_experts.zig");
        _ = @import("compute/forward_cuda.zig");
        _ = @import("compute/forward_cuda_gemma.zig");
        if (gpu.is_rocm) _ = @import("compute/glimmer_memory.zig");
        if (gpu.is_rocm) _ = @import("compute/glimmer_vision.zig");
        if (gpu.is_rocm) _ = @import("compute/qwen4_vision.zig");
        _ = @import("model/catalog.zig");
        _ = @import("model/managed.zig");
    }
    // Platform-independent modules
    _ = @import("model/config.zig");
    _ = @import("model/inkling.zig");
    _ = @import("model/hf.zig");
    _ = @import("model/gguf.zig");
    _ = @import("model/gguf_split.zig");
    _ = @import("model/fitq.zig");
    _ = @import("model/q4k_quantize.zig");
    _ = @import("model/tokenizer.zig");
    _ = @import("compute/graph.zig");
    _ = @import("compute/launch_sizes.zig");
    _ = @import("compute/projection_specializations.zig");
    _ = @import("compute/kv_storage.zig");
    _ = @import("compute/kl_eval.zig");
    _ = @import("compute/teacher_force.zig");
    _ = @import("server/loop_detect.zig");
    _ = @import("image/picture.zig");
    _ = @import("image/png.zig");
    _ = @import("image/jpeg.zig");
    _ = @import("image/webp.zig");
    _ = @import("image/gif.zig");
    _ = @import("image/resize.zig");
    _ = request_pictures;
    _ = @import("compute/host_parallel.zig");
    _ = @import("build_info.zig");
    _ = upgrade_mod;
    _ = @import("runtime_assets.zig");
    _ = @import("regression_tests.zig");
    _ = @import("gpu/attention_window.zig");
    _ = @import("gpu/upload_plan.zig");
    _ = @import("gpu/host_memory.zig");
    _ = @import("gpu/native_memory_estimate.zig");
    _ = @import("compute/native_init_guard.zig");
    // Reached otherwise only from request handlers and the ROCm Inkling
    // engine, which the test binary never analyzes.
    _ = @import("server/prefill_progress.zig");
    _ = @import("compute/inkling_draft_depth.zig");
    _ = @import("compute/qwen4_draft_count.zig");
    _ = @import("compute/prompt_store.zig");
    _ = diagnostic_report;
    _ = capabilities_mod;
    _ = @import("gpu/prefill_policy.zig");
    _ = @import("gpu/matrix_bounds.zig");
    _ = prefill_policy;
    _ = @import("compute/bounded_prefill.zig");
    _ = @import("compute/prompt_lookup.zig");
    _ = @import("compute/mtp_draft_vocab.zig");
    _ = @import("compute/slot_pool.zig");
    _ = @import("compute/slot_rings.zig");
    _ = @import("compute/glimmer_rows.zig");
    _ = @import("compute/draft_tree.zig");
    _ = @import("compute/held_text.zig");
    _ = @import("compute/glimmer_texts.zig");
    _ = @import("compute/launch_chain.zig");
    _ = @import("compute/candidate_sampler.zig");
    _ = @import("server/http.zig");
    _ = @import("server/runtime.zig");
    _ = @import("server/slot_choice.zig");
    _ = @import("server/slot_pipeline.zig");
    _ = @import("server/slot_samplers.zig");
    if (builtin.is_test) {
        _ = @import("server/mtp_policy_test.zig");
        _ = accelerator_catalog;
        _ = model_replacement;
    }
    _ = @import("scheduler/request.zig");
    _ = @import("scheduler/scheduler.zig");
    _ = @import("scheduler/kv_cache.zig");
    if (gpu.is_vulkan) {
        _ = @import("diagnostics.zig");
    }
    if (gpu.is_metal) {
        _ = @import("diagnostics_metal.zig");
    }
}

/// Runtime configuration built from CLI flags and default values.
pub const Config = struct {
    /// Path to GGUF model file.
    model_path: ?[]const u8 = null,
    /// Managed model identifier from the built-in catalog/cache.
    model_id: ?[]const u8 = null,
    /// Hugging Face `owner/repo[:quant]` spec to download and load (`-hf`).
    hf_spec: ?[]const u8 = null,
    /// HTTP server port.
    port: u16 = 8080,
    /// GPU device index used when explicitly set with `-d/--device`.
    device_index: u32 = 0,
    /// True when `device_index` came from the CLI instead of the backend default.
    device_index_explicit: bool = false,
    /// Max sequence length. `null` means auto-size from GPU memory at load.
    context_length: ?u32 = null,
    /// Max concurrent requests.
    max_parallel: u32 = 4,
    /// Whether `max_parallel` came from `--parallel`. Some models take other
    /// request slots than `max_parallel` when it did not (placedServePlan).
    max_parallel_explicit: bool = false,
    /// CLI prompt text.
    prompt: ?[]const u8 = null,
    /// Optional system turn prepended when an explicit CLI chat prompt is used.
    system_prompt: ?[]const u8 = null,
    /// Maximum CLI decode tokens.
    max_tokens: u32 = 256,
    /// Whether `max_tokens` came from `-n`. Without it, a chat request to the
    /// ROCm/CUDA server that sets no limit has none (ServeReqBody.tokenLimit).
    max_tokens_explicit: bool = false,
    /// Wrap CLI prompt in the model's chat template before tokenization.
    chat: bool = false,
    /// Keep CLI prompt as a raw completion even for chat-first templates.
    raw_prompt: bool = false,
    /// KV-cache quantization bit-width: 0 disables TurboQuant, 2/3/4 select the quant level.
    kv_quant: u8 = 0, // 0=disabled, 2/3/4=TurboQuant bits
    /// Graph JSON report path.
    graph_report_path: ?[]const u8 = null,
    /// Graph DOT file path.
    graph_dot_path: ?[]const u8 = null,
    /// Enable per-dispatch GPU profiling.
    profile: bool = false,
    /// Enable verbose debug logging.
    debug: bool = false,
    /// Suppress automatic browser launch for chat on desktop backends.
    no_browser: bool = false,
    /// Print usage and exit.
    show_help: bool = false,
    /// Show extended help including developer-only flags.
    show_help_all: bool = false,
    /// Print version/build metadata and exit.
    show_version: bool = false,
    /// Run diagnostics and exit.
    check: bool = false,
    /// Optional model-management command.
    command: Command = .run,
    /// Positional model id for `zinc model ...`.
    command_model_id: ?[]const u8 = null,
    /// Options for `zinc upgrade`.
    upgrade: upgrade_mod.Options = .{},
    /// Force a managed-model command that would otherwise refuse.
    command_force: bool = false,
    /// Show unsupported catalog entries in `zinc model list`.
    show_all_models: bool = false,
    /// Structured output for model list, --check or --version.
    json_output: bool = false,

    fn gpuDevicePreference(self: Config) u32 {
        if (comptime gpu.is_vulkan) {
            return if (self.device_index_explicit) self.device_index else instance_mod.auto_select_device_index;
        }
        return self.device_index;
    }
};

/// Top-level CLI subcommands parsed from argv.
pub const Command = enum {
    run,
    chat,
    serve,
    model_list,
    model_pull,
    model_use,
    model_active,
    model_rm,
    upgrade,
};

const ConnectionWorker = struct {
    conn: http_mod.Connection,
    manager: *model_manager_mod.ModelManager,
    server_state: *routes_mod.ServerState,

    fn run(self: *@This()) void {
        defer std.heap.page_allocator.destroy(self);
        defer self.conn.close();

        routes_mod.handleConnection(
            &self.conn,
            self.manager,
            self.server_state,
            std.heap.page_allocator,
        ) catch |err| {
            log.warn("Request failed: {s}", .{@errorName(err)});
        };
    }
};

fn reportGpuProcessLockError(err: anyerror, backend: process_lock_mod.Backend, device_index: u32) noreturn {
    switch (err) {
        error.GpuAlreadyReserved => log.err(
            "GPU {s}:{d} is already reserved by another zinc process. Stop the other instance before loading a second model on the same GPU.",
            .{ @tagName(backend), device_index },
        ),
        else => log.err("Failed to acquire GPU process lock for {s}:{d}: {s}", .{
            @tagName(backend),
            device_index,
            @errorName(err),
        }),
    }
    std.process.exit(1);
}

fn runHttpServer(config: Config, manager: *model_manager_mod.ModelManager, allocator: std.mem.Allocator) void {
    if (config.profile) {
        if (manager.currentResources()) |resources| {
            if (comptime server_runtime.supports_runtime_profiling) {
                server_runtime.enableProfiling(&resources.engine) catch |err| {
                    log.warn("Failed to enable profiling: {s}", .{@errorName(err)});
                };
            } else {
                log.warn("Per-dispatch profiling is not available on the Metal HTTP server yet.", .{});
            }
        }
    }
    if (config.debug) {
        if (manager.currentResources()) |resources| {
            server_runtime.enableLogitsReadback(&resources.engine);
        }
    }

    var server = http_mod.Server.init(allocator, config.port) catch |err| {
        log.err("Failed to start HTTP server: {s}", .{@errorName(err)});
        std.process.exit(1);
    };
    defer server.deinit();
    log.info("Server listening on 0.0.0.0:{d}", .{config.port});
    log.info("API base URL: http://localhost:{d}/v1", .{config.port});
    log.info("Health: http://localhost:{d}/health", .{config.port});
    maybeLaunchChatUi(config, capabilities_mod.currentBackend(), launchChatUi);
    log.info("Press Ctrl+C to stop", .{});

    const posix = std.posix;
    const Handler = struct {
        var shutdown_requested: std.atomic.Value(bool) = .init(false);
        fn handler(_: std.posix.SIG) callconv(.c) void {
            shutdown_requested.store(true, .release);
        }
    };
    const sa = posix.Sigaction{
        .handler = .{ .handler = Handler.handler },
        .mask = std.mem.zeroes(posix.sigset_t),
        .flags = 0,
    };
    posix.sigaction(posix.SIG.INT, &sa, null);
    posix.sigaction(posix.SIG.TERM, &sa, null);

    var server_state = routes_mod.ServerState.init(host_io.timestamp());
    var poll_fds = [1]posix.pollfd{.{
        .fd = server.listener.socket.handle,
        .events = posix.POLL.IN,
        .revents = 0,
    }};

    while (!Handler.shutdown_requested.load(.acquire)) {
        poll_fds[0].revents = 0;
        const ready = posix.poll(&poll_fds, 100) catch |err| {
            log.warn("Listener poll failed: {s}", .{@errorName(err)});
            continue;
        };
        if (ready == 0) continue;

        var conn = server.accept() catch |err| {
            if (Handler.shutdown_requested.load(.acquire)) break;
            log.warn("Accept failed: {s}", .{@errorName(err)});
            continue;
        };

        const worker = std.heap.page_allocator.create(ConnectionWorker) catch |err| {
            log.warn("Failed to allocate connection worker: {s}", .{@errorName(err)});
            conn.close();
            continue;
        };
        worker.* = .{
            .conn = conn,
            .manager = manager,
            .server_state = &server_state,
        };

        const thread = std.Thread.spawn(.{}, ConnectionWorker.run, .{worker}) catch |err| {
            log.warn("Failed to spawn connection worker: {s}", .{@errorName(err)});
            std.heap.page_allocator.destroy(worker);
            conn.close();
            continue;
        };
        thread.detach();
    }

    while (server_state.active_requests.load(.monotonic) != 0 or
        server_state.queued_requests.load(.monotonic) != 0)
    {
        host_io.sleep(50 * std.time.ns_per_ms);
    }
    log.info("Shutting down...", .{});
}

// One decision and one opener for browser chat. Explicit serving is headless;
// HIP shares the embedded UI; experimental CUDA remains API-only.
fn maybeLaunchChatUi(config: Config, backend: capabilities_mod.Backend, opener: anytype) void {
    if (config.command == .chat and !config.no_browser and capabilities_mod.info(backend, null, null, false).capabilities.browser_ui) opener(config.port);
}

fn launchChatUi(port: u16) void {
    var url_buf: [128]u8 = undefined;
    const url = std.fmt.bufPrint(&url_buf, "http://127.0.0.1:{d}/chat", .{port}) catch |err| {
        log.warn("Failed to format chat URL: {s}", .{@errorName(err)});
        return;
    };
    log.info("Opening chat UI at {s}", .{url});
    launchBrowser(url) catch |err| {
        log.warn("Failed to open browser for {s}: {s}", .{ url, @errorName(err) });
    };
}

fn launchBrowser(url: []const u8) !void {
    const argv: []const []const u8 = switch (builtin.os.tag) {
        .macos => &[_][]const u8{ "open", url },
        .linux => &[_][]const u8{ "xdg-open", url },
        .windows => &[_][]const u8{ "cmd", "/c", "start", "", url },
        else => return error.BrowserLaunchUnsupported,
    };

    var child = try std.process.spawn(host_io.io, .{
        .argv = argv,
        .stdin = .ignore,
        .stdout = .ignore,
        .stderr = .ignore,
    });
    defer child.kill(host_io.io);
    const term = try child.wait(host_io.io);
    switch (term) {
        .exited => |code| {
            if (code != 0) return error.BrowserLauncherFailed;
        },
        else => return error.BrowserLauncherFailed,
    }
}

const PreparedPrompt = struct {
    text: []const u8,
    owned_buf: ?[]u8 = null,

    fn deinit(self: *PreparedPrompt, allocator: std.mem.Allocator) void {
        if (self.owned_buf) |buf| allocator.free(buf);
        self.* = undefined;
    }
};

const ResolvedStartupModel = struct {
    spec: model_manager_mod.LoadSpec,
    owned_path: ?[]u8 = null,
    owned_managed_id: ?[]u8 = null,

    fn deinit(self: *ResolvedStartupModel, allocator: std.mem.Allocator) void {
        if (self.owned_path) |path| allocator.free(path);
        if (self.owned_managed_id) |id| allocator.free(id);
        self.* = undefined;
    }
};

const ResolvedCheckTarget = struct {
    model_path: ?[]const u8 = null,
    managed_model: ?diagnostics_mod.ManagedModelInfo = null,
    owned_path: ?[]u8 = null,

    fn deinit(self: *ResolvedCheckTarget, allocator: std.mem.Allocator) void {
        if (self.owned_path) |path| allocator.free(path);
        self.* = undefined;
    }
};

fn helpText(show_all: bool) []const u8 {
    const backend: @import("cli_help.zig").Backend = if (gpu.is_metal) .metal else if (gpu.is_rocm) .rocm else if (gpu.is_level_zero) .level_zero else if (gpu.is_cuda) .cuda else .vulkan;
    return @import("cli_help.zig").render(backend, show_all);
}

/// Parse the process argument vector into a validated runtime configuration.
/// @param args Raw argv slice, including argv[0].
/// @returns A populated Config value or a validation error describing the first invalid flag.
pub fn parseArgs(args: []const [:0]const u8) !Config {
    var config = Config{};
    var port_explicit = false;
    var i: usize = 1; // skip argv[0]

    while (i < args.len) : (i += 1) {
        const arg = args[i];

        if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            config.show_help = true;
            return config;
        } else if (std.mem.eql(u8, arg, "--help-all")) {
            config.show_help = true;
            config.show_help_all = true;
            return config;
        } else if (std.mem.eql(u8, arg, "--version")) {
            config.show_version = true;
        } else if (std.mem.eql(u8, arg, "--no-browser")) {
            config.no_browser = true;
        } else if (std.mem.eql(u8, arg, "serve")) {
            if (config.command != .run) return error.UnknownArgument;
            config.command = .serve;
        } else if (std.mem.eql(u8, arg, "chat")) {
            if (config.command != .run) return error.UnknownArgument;
            config.command = .chat;
            if (!port_explicit) config.port = 9090;
        } else if (std.mem.eql(u8, arg, "model")) {
            if (config.command != .run) return error.UnknownArgument;
            i += 1;
            if (i >= args.len) return error.MissingModelSubcommand;
            const sub = args[i];
            if (std.mem.eql(u8, sub, "list")) {
                config.command = .model_list;
            } else if (std.mem.eql(u8, sub, "pull")) {
                config.command = .model_pull;
                i += 1;
                if (i >= args.len) return error.MissingArgValue;
                config.command_model_id = args[i];
            } else if (std.mem.eql(u8, sub, "use")) {
                config.command = .model_use;
                i += 1;
                if (i >= args.len) return error.MissingArgValue;
                config.command_model_id = args[i];
            } else if (std.mem.eql(u8, sub, "active")) {
                config.command = .model_active;
            } else if (std.mem.eql(u8, sub, "rm") or std.mem.eql(u8, sub, "remove")) {
                config.command = .model_rm;
                while (i + 1 < args.len and (std.mem.eql(u8, args[i + 1], "-f") or std.mem.eql(u8, args[i + 1], "--force"))) : (i += 1) {
                    config.command_force = true;
                }
                i += 1;
                if (i >= args.len) return error.MissingArgValue;
                config.command_model_id = args[i];
            } else {
                return error.UnknownArgument;
            }
        } else if (std.mem.eql(u8, arg, "upgrade")) {
            if (config.command != .run) return error.UnknownArgument;
            config.command = .upgrade;
            // Its flags are its own: `--check` here is not the diagnostics flag.
            while (i + 1 < args.len) {
                i += 1;
                const option = args[i];
                if (std.mem.eql(u8, option, "--check")) {
                    config.upgrade.check_only = true;
                } else if (std.mem.eql(u8, option, "--rollback")) {
                    config.upgrade.rollback = true;
                } else if (config.upgrade.tag == null and upgrade_mod.isReleaseTag(option)) {
                    config.upgrade.tag = option;
                } else {
                    return error.UnknownArgument;
                }
            }
            const chosen = @as(u8, @intFromBool(config.upgrade.check_only)) +
                @intFromBool(config.upgrade.rollback) + @intFromBool(config.upgrade.tag != null);
            if (chosen > 1) return error.UnknownArgument;
        } else if (std.mem.eql(u8, arg, "-m") or std.mem.eql(u8, arg, "--model")) {
            i += 1;
            if (i >= args.len) return error.MissingArgValue;
            config.model_path = args[i];
        } else if (std.mem.eql(u8, arg, "--model-id")) {
            i += 1;
            if (i >= args.len) return error.MissingArgValue;
            config.model_id = args[i];
        } else if (std.mem.eql(u8, arg, "-hf") or std.mem.eql(u8, arg, "--hf-repo")) {
            i += 1;
            if (i >= args.len) return error.MissingArgValue;
            config.hf_spec = args[i];
        } else if (std.mem.eql(u8, arg, "-p") or std.mem.eql(u8, arg, "--port")) {
            i += 1;
            if (i >= args.len) return error.MissingArgValue;
            config.port = std.fmt.parseInt(u16, args[i], 10) catch return error.InvalidPort;
            port_explicit = true;
        } else if (std.mem.eql(u8, arg, "-d") or std.mem.eql(u8, arg, "--device")) {
            i += 1;
            if (i >= args.len) return error.MissingArgValue;
            config.device_index = std.fmt.parseInt(u32, args[i], 10) catch return error.InvalidDevice;
            config.device_index_explicit = true;
        } else if (std.mem.eql(u8, arg, "-c") or std.mem.eql(u8, arg, "--context")) {
            i += 1;
            if (i >= args.len) return error.MissingArgValue;
            const parsed_ctx = std.fmt.parseInt(u32, args[i], 10) catch return error.InvalidContext;
            config.context_length = if (parsed_ctx == 0) null else parsed_ctx;
        } else if (std.mem.eql(u8, arg, "--parallel")) {
            i += 1;
            if (i >= args.len) return error.MissingArgValue;
            config.max_parallel = std.fmt.parseInt(u32, args[i], 10) catch return error.InvalidParallel;
            config.max_parallel_explicit = true;
        } else if (std.mem.eql(u8, arg, "--prompt")) {
            i += 1;
            if (i >= args.len) return error.MissingArgValue;
            config.prompt = args[i];
        } else if (std.mem.eql(u8, arg, "--system-prompt")) {
            i += 1;
            if (i >= args.len) return error.MissingArgValue;
            config.system_prompt = args[i];
        } else if (std.mem.eql(u8, arg, "-n") or std.mem.eql(u8, arg, "--max-tokens")) {
            i += 1;
            if (i >= args.len) return error.MissingArgValue;
            config.max_tokens = std.fmt.parseInt(u32, args[i], 10) catch return error.InvalidMaxTokens;
            config.max_tokens_explicit = true;
        } else if (std.mem.eql(u8, arg, "--chat")) {
            config.chat = true;
        } else if (std.mem.eql(u8, arg, "--raw")) {
            config.raw_prompt = true;
        } else if (std.mem.eql(u8, arg, "--kv-quant")) {
            i += 1;
            if (i >= args.len) return error.MissingArgValue;
            config.kv_quant = std.fmt.parseInt(u8, args[i], 10) catch return error.InvalidKvQuant;
            if (config.kv_quant != 0 and config.kv_quant != 2 and config.kv_quant != 3 and config.kv_quant != 4) {
                return error.InvalidKvQuant;
            }
        } else if (std.mem.eql(u8, arg, "--graph-report")) {
            i += 1;
            if (i >= args.len) return error.MissingArgValue;
            config.graph_report_path = args[i];
        } else if (std.mem.eql(u8, arg, "--graph-dot")) {
            i += 1;
            if (i >= args.len) return error.MissingArgValue;
            config.graph_dot_path = args[i];
        } else if (std.mem.eql(u8, arg, "--profile")) {
            config.profile = true;
        } else if (std.mem.eql(u8, arg, "--debug")) {
            config.debug = true;
        } else if (std.mem.eql(u8, arg, "--check")) {
            config.check = true;
        } else if (std.mem.eql(u8, arg, "--all")) {
            config.show_all_models = true;
        } else if (std.mem.eql(u8, arg, "--json")) {
            config.json_output = true;
        } else if (std.mem.eql(u8, arg, "-f") or std.mem.eql(u8, arg, "--force")) {
            config.command_force = true;
        } else {
            return error.UnknownArgument;
        }
    }

    if (config.command == .chat and config.prompt != null) return error.ChatCommandDoesNotTakePrompt;
    if (config.command == .serve and config.prompt != null) return error.ServeCommandDoesNotTakePrompt;
    if (config.json_output and !config.show_version and !config.check and config.command != .model_list) return error.UnsupportedJsonOutput;
    if (config.hf_spec != null and (config.model_path != null or config.model_id != null)) {
        return error.ConflictingModelSources;
    }
    if (config.chat and config.raw_prompt) {
        return error.ConflictingPromptModes;
    }
    if (config.system_prompt != null and (!config.chat or config.prompt == null)) {
        return error.SystemPromptRequiresChat;
    }

    return config;
}

fn shouldAutoChatCliPrompt(tokenizer: *const tokenizer_mod.Tokenizer, prompt: []const u8) bool {
    const tmpl = tokenizer.chat_template orelse return false;
    if (tokenizer.detectTemplateKind() == .inkling2) {
        return std.mem.indexOf(u8, prompt, "<|message_user|>") == null;
    }
    // ATEM (Muse Glimmer): a reasoning-tuned model that degenerates badly on
    // raw completion — auto-apply its chat template unless the caller already
    // wrote the turn markers themselves.
    if (std.mem.indexOf(u8, tmpl, "<atem:") != null) {
        return std.mem.indexOf(u8, prompt, "<|start|>") == null;
    }
    if (std.mem.indexOf(u8, tmpl, "<|turn>") == null) return false;
    if (std.mem.indexOf(u8, prompt, "<|turn>") != null) return false;
    return true;
}

/// Engine-level stop id for CLI generation: ATEM chats end their turn with
/// `<|eot|>` (distinct from EOS), so templated Muse prompts stop there.
fn cliGenerationStopId(tokenizer: *const tokenizer_mod.Tokenizer, use_chat_prompt: bool) u32 {
    if (use_chat_prompt and tokenizer.detectTemplateKind() == .atem) {
        if (tokenizer.eot_id) |eot| return eot;
    }
    return tokenizer.eosId();
}

fn indexOfAsciiIgnoreCase(haystack: []const u8, needle: []const u8) ?usize {
    if (needle.len == 0) return 0;
    if (needle.len > haystack.len) return null;

    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        var j: usize = 0;
        while (j < needle.len and std.ascii.toLower(haystack[i + j]) == std.ascii.toLower(needle[j])) : (j += 1) {}
        if (j == needle.len) return i;
    }
    return null;
}

fn isIncludedWordByte(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_' or c == '-';
}

fn requestedIncludedWord(prompt: []const u8) ?[]const u8 {
    const marker = "include the word ";
    const marker_idx = indexOfAsciiIgnoreCase(prompt, marker) orelse return null;
    var start = marker_idx + marker.len;
    while (start < prompt.len and
        (prompt[start] == ' ' or prompt[start] == '\t' or prompt[start] == '"' or prompt[start] == '\'' or prompt[start] == '`')) : (start += 1)
    {}

    var end = start;
    while (end < prompt.len and isIncludedWordByte(prompt[end])) : (end += 1) {}
    if (end == start) return null;
    return prompt[start..end];
}

fn promptFingerprint(text: []const u8) u64 {
    return std.hash.Wyhash.hash(0, text);
}

/// Room for a CLI chat of `text_len` bytes in any template: Muse Glimmer 1.5's
/// system turn takes about 900 bytes, and its escaping can lengthen the text
/// by half (`Tokenizer.appendMuseText`).
fn cliChatCapacity(text_len: usize) usize {
    return text_len + text_len / 2 + 1536;
}

fn prepareCliPrompt(
    tokenizer: *const tokenizer_mod.Tokenizer,
    prompt: []const u8,
    chat: bool,
    system_prompt: ?[]const u8,
    allocator: std.mem.Allocator,
) !PreparedPrompt {
    if (!chat) {
        return .{ .text = prompt };
    }

    // Llama 3 instruct models need a system prompt for best results.
    // Detect Llama-style templates (start_header_id) and prepend system message.
    const template_needs_system = if (tokenizer.chat_template) |tmpl|
        std.mem.indexOf(u8, tmpl, "start_header_id") != null
    else
        false;

    if (system_prompt != null or template_needs_system) {
        const roles = [_][]const u8{ "system", "user" };
        const system_content = system_prompt orelse "You are a helpful assistant.";
        const contents = [_][]const u8{ system_content, prompt };
        const chat_buf = try allocator.alloc(u8, cliChatCapacity(prompt.len + system_content.len));
        errdefer allocator.free(chat_buf);
        const formatted = try tokenizer.applyChatTemplate(&roles, &contents, chat_buf);
        return .{ .text = formatted, .owned_buf = chat_buf };
    }

    const use_gemma_turn_template = if (tokenizer.chat_template) |tmpl|
        std.mem.indexOf(u8, tmpl, "<|turn>") != null
    else
        false;

    var strengthened_prompt_buf: ?[]u8 = null;
    defer if (strengthened_prompt_buf) |buf| allocator.free(buf);

    const prompt_for_template = if (use_gemma_turn_template) blk: {
        const word = requestedIncludedWord(prompt) orelse break :blk prompt;
        const strengthened = try std.fmt.allocPrint(
            allocator,
            "Begin the answer with the exact word {s}. That word must be the first output word, then continue with the requested answer.\n\n{s}",
            .{ word, prompt },
        );
        strengthened_prompt_buf = strengthened;
        break :blk strengthened;
    } else prompt;

    const roles = [_][]const u8{"user"};
    const contents = [_][]const u8{prompt_for_template};
    const chat_buf = try allocator.alloc(u8, cliChatCapacity(prompt_for_template.len));
    errdefer allocator.free(chat_buf);

    const formatted = if (use_gemma_turn_template)
        // Gemma templates already define the default generation scaffold.
        // Respect that instead of forcing the explicit thinking branch.
        try tokenizer.applyChatTemplate(&roles, &contents, chat_buf)
    else if (tokenizer.supportsThinkingToggle())
        // Qwen-style ChatML models answer much more directly when the chat
        // template emits an explicit closed think block for generation.
        try tokenizer.applyChatTemplate(&roles, &contents, chat_buf)
    else
        try tokenizer.applyChatTemplate(&roles, &contents, chat_buf);
    return .{
        .text = formatted,
        .owned_buf = chat_buf,
    };
}

const cli_harmony_final_prefix = "<|channel|>final<|message|>";
const cli_harmony_stop_strs = [_][]const u8{
    "<|end|>",
    "<|return|>",
    "<|start|>",
    "<|channel|>",
};
const cli_chat_stop_strs = [_][]const u8{
    "<|im_end|>",
    "<turn|>",
    "<end_of_turn>",
    "<|endoftext|>",
    "<|return|>",
};

fn findFirstCliStop(text: []const u8, needles: []const []const u8) ?usize {
    var first: ?usize = null;
    for (needles) |needle| {
        if (std.mem.indexOf(u8, text, needle)) |idx| {
            if (first == null or idx < first.?) first = idx;
        }
    }
    return first;
}

fn trimCliOutputText(text: []const u8, chat: bool) []const u8 {
    if (!chat) return text;
    if (std.mem.indexOf(u8, text, cli_harmony_final_prefix)) |final_start| {
        const body = text[final_start + cli_harmony_final_prefix.len ..];
        const stop_pos = findFirstCliStop(body, cli_harmony_stop_strs[0..]) orelse body.len;
        return std.mem.trim(u8, body[0..stop_pos], " \t\r\n");
    }
    if (findFirstCliStop(text, cli_chat_stop_strs[0..])) |stop_pos| {
        return std.mem.trimEnd(u8, text[0..stop_pos], " \t\r\n");
    }
    return text;
}

fn resolveStartupModel(config: Config, allocator: std.mem.Allocator) !ResolvedStartupModel {
    if (config.hf_spec) |spec| {
        var stdout_buffer: [512]u8 = undefined;
        var stdout_writer = std.Io.File.stdout().writerStreaming(host_io.io, &stdout_buffer);
        const path = try hf_mod.ensureModel(spec, allocator, &stdout_writer.interface);
        return .{
            .spec = .{
                .model_path = path,
                .requested_context_length = config.context_length,
            },
            .owned_path = path,
        };
    }

    if (config.model_id) |model_id| {
        const path = try managed_mod.resolveInstalledModelPath(model_id, allocator);
        managed_mod.warnIfOutdated(model_id, allocator);
        const model_id_copy = try allocator.dupe(u8, model_id);
        return .{
            .spec = .{
                .model_path = path,
                .managed_id = model_id_copy,
                .requested_context_length = config.context_length,
            },
            .owned_path = path,
            .owned_managed_id = model_id_copy,
        };
    }

    if (config.model_path) |model_path| {
        return .{ .spec = .{
            .model_path = model_path,
            .requested_context_length = config.context_length,
        } };
    }

    const active = try managed_mod.readActiveSelection(allocator);
    if (active) |selection| {
        const path = try managed_mod.resolveInstalledModelPath(selection.model_id, allocator);
        managed_mod.warnIfOutdated(selection.model_id, allocator);
        return .{
            .spec = .{
                .model_path = path,
                .managed_id = selection.model_id,
                .requested_context_length = config.context_length,
            },
            .owned_path = path,
            .owned_managed_id = selection.model_id,
        };
    }

    return error.NoModelSpecified;
}

fn resolveCheckTarget(config: Config, allocator: std.mem.Allocator) !ResolvedCheckTarget {
    if (config.model_id) |model_id| {
        const entry = catalog_mod.find(model_id) orelse return error.UnknownManagedModel;

        var resolved = ResolvedCheckTarget{
            .managed_model = .{
                .id = entry.id,
                .display_name = entry.display_name,
                .file_name = entry.file_name,
                .size_bytes = entry.size_bytes,
                .required_vram_bytes = entry.required_vram_bytes,
                .status_label = @tagName(entry.status),
            },
        };

        if (managed_mod.isInstalled(model_id, allocator)) {
            const path = try managed_mod.resolveInstalledModelPath(model_id, allocator);
            resolved.model_path = path;
            resolved.owned_path = path;
        }

        return resolved;
    }

    if (config.model_path) |model_path| {
        return .{ .model_path = model_path };
    }

    return .{};
}

const ManagedGpuSupport = struct {
    profile: []u8,
    vram_budget_bytes: u64,
    from_cache: bool,

    fn deinit(self: *ManagedGpuSupport, allocator: std.mem.Allocator) void {
        allocator.free(self.profile);
        self.* = undefined;
    }
};

fn resolveManagedGpuSupport(device_index: u32, allocator: std.mem.Allocator) !ManagedGpuSupport {
    if (gpu.is_cuda) {
        // Probe the same native device as inference. ROCm derives an AMD
        // profile from its gfx target, while CUDA uses the NVIDIA profile.
        // Nothing is kept, so a new card is noticed, and nothing is taken of
        // the card, which another ZINC may fill.
        var device = try cuda_device_mod.CudaDevice.initBest(allocator);
        defer device.deinit();
        var arch_buf: [64]u8 = undefined;
        return .{
            .profile = try allocator.dupe(u8, nativeGpuProfile(&device, &arch_buf)),
            .vram_budget_bytes = nativeModelBudget(device.totalMemory()),
            .from_cache = false,
        };
    }

    const auto_vulkan = if (comptime gpu.is_vulkan)
        device_index == instance_mod.auto_select_device_index
    else
        false;
    if (!auto_vulkan) {
        if (try managed_mod.readCachedGpuProfile(device_index, allocator)) |cached| {
            defer {
                var owned = cached;
                owned.deinit(allocator);
            }
            return .{
                .profile = try allocator.dupe(u8, cached.profile),
                .vram_budget_bytes = cached.vram_budget_bytes,
                .from_cache = true,
            };
        }
    }

    if (gpu.is_vulkan) {
        var vk_instance = try instance_mod.Instance.init(allocator, device_index);
        defer vk_instance.deinit();

        const selected_device_index = vk_instance.selected_device_index;
        if (device_index == instance_mod.auto_select_device_index) {
            if (try managed_mod.readCachedGpuProfile(selected_device_index, allocator)) |cached| {
                defer {
                    var owned = cached;
                    owned.deinit(allocator);
                }
                return .{
                    .profile = try allocator.dupe(u8, cached.profile),
                    .vram_budget_bytes = cached.vram_budget_bytes,
                    .from_cache = true,
                };
            }
        }

        const gpu_config = gpu_detect.detect(&vk_instance);
        const profile = catalog_mod.profileForGpu(gpu_config);
        const vram_budget_bytes = vk_instance.vramBytes();

        try managed_mod.writeCachedGpuProfile(selected_device_index, profile, gpu_config.nameSlice(), vram_budget_bytes, allocator);

        return .{
            .profile = try allocator.dupe(u8, profile),
            .vram_budget_bytes = vram_budget_bytes,
            .from_cache = false,
        };
    }

    if (try managed_mod.readCachedGpuProfile(device_index, allocator)) |cached| {
        defer {
            var owned = cached;
            owned.deinit(allocator);
        }
        return .{
            .profile = try allocator.dupe(u8, cached.profile),
            .vram_budget_bytes = cached.vram_budget_bytes,
            .from_cache = true,
        };
    }

    if (gpu.is_metal) {
        const metal_device_mod = @import("metal/device.zig");

        var device = try metal_device_mod.MetalDevice.init(allocator, device_index);
        defer device.deinit();

        const profile = catalog_mod.profileForMetal();
        const vram_budget_bytes = blk: {
            const working_set = device.recommendedMaxWorkingSetSize();
            break :blk if (working_set > 0) working_set else device.totalMemory();
        };
        const device_name = @tagName(device.chip);

        try managed_mod.writeCachedGpuProfile(device_index, profile, device_name, vram_budget_bytes, allocator);

        return .{
            .profile = try allocator.dupe(u8, profile),
            .vram_budget_bytes = vram_budget_bytes,
            .from_cache = false,
        };
    }

    return error.GpuDetectionUnavailable;
}

fn printManagedModelList(config: Config, allocator: std.mem.Allocator) !void {
    var active = try managed_mod.readActiveSelection(allocator);
    defer if (active) |*selection| selection.deinit(allocator);

    var stdout_buffer: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(host_io.io, &stdout_buffer);
    const active_model_id = if (active) |selection| selection.model_id else null;
    const backend_name = if (gpu.is_metal) "Metal" else if (gpu.is_vulkan) "Vulkan" else accelerator_name;

    const support = resolveManagedGpuSupport(config.gpuDevicePreference(), allocator) catch |err| {
        if (!config.show_all_models and !config.json_output) {
            var stderr_buffer: [1024]u8 = undefined;
            var stderr = std.Io.File.stderr().writerStreaming(host_io.io, &stderr_buffer);
            try stderr.interface.print("Unable to initialize {s} for GPU detection: {s}\n", .{ backend_name, @errorName(err) });
            try stderr.interface.writeAll("Use `zinc model list --all` to inspect the catalog without live fit checks.\n");
            try stderr.interface.flush();
            return error.GpuDetectionUnavailable;
        }

        if (config.json_output) {
            try printManagedModelListJson(&stdout.interface, active_model_id, null, allocator);
            try stdout.interface.flush();
            return;
        }

        try stdout.interface.print("{s} GPU detection unavailable ({s}). Showing the full catalog without live fit checks.\n\n", .{ backend_name, @errorName(err) });
        try stdout.interface.writeAll("ID                             Released     Status      Fit    Installed   Active   Notes\n");
        for (catalog_mod.entries) |entry| {
            const installed = managed_mod.isInstalled(entry.id, allocator);
            const is_active = active_model_id != null and std.mem.eql(u8, active_model_id.?, entry.id);
            try stdout.interface.print(
                "{s: <30} {s: <12} {s: <11} {s: <6} {s: <11} {s: <8} {s}\n",
                .{
                    entry.id,
                    entry.release_date,
                    "catalog",
                    "n/a",
                    if (installed) "yes" else "no",
                    if (is_active) "yes" else "no",
                    "fit unavailable without live GPU probe",
                },
            );
        }
        try stdout.interface.flush();
        return;
    };
    defer {
        var owned = support;
        owned.deinit(allocator);
    }

    if (config.json_output) {
        try printManagedModelListJson(&stdout.interface, active_model_id, &support, allocator);
        try stdout.interface.flush();
        return;
    }

    try stdout.interface.print(
        "Detected GPU profile: {s}{s}\n\n",
        .{
            support.profile,
            if (support.from_cache) " (cached)" else "",
        },
    );
    try stdout.interface.writeAll("ID                             Released     Status              Fit       Installed   Active   Notes\n");

    var rendered_any = false;
    var any_requires_offload = false;
    for (catalog_mod.entries) |entry| {
        const backend_qualified = catalog_mod.supportsBackend(entry, managed_mod.catalog_backend);
        const tested_profile_match = catalog_mod.supportsProfileForBackend(entry, support.profile, managed_mod.catalog_backend);
        const installed = managed_mod.isInstalled(entry.id, allocator);
        const fit = managed_mod.describeFitForGpu(entry, support.profile, support.vram_budget_bytes, allocator) catch managed_mod.ModelFit{
            .required_vram_bytes = entry.required_vram_bytes,
            .fits_current_gpu = catalog_mod.fitsGpu(entry, support.vram_budget_bytes),
            .exact = false,
            .required_vram_with_offload_bytes = catalog_mod.requiredVramWithOffload(entry),
            .fit_state = catalog_mod.fitState(entry, support.vram_budget_bytes),
        };
        const supported_now = tested_profile_match and fit.fits_current_gpu;
        const supported_with_offload = tested_profile_match and fit.fit_state == .fits_with_offload;
        const visible = supported_now or supported_with_offload;
        if (!config.show_all_models and !visible) continue;

        rendered_any = true;
        if (supported_with_offload) any_requires_offload = true;
        const is_active = active_model_id != null and std.mem.eql(u8, active_model_id.?, entry.id);
        const status_label = if (!backend_qualified)
            "unqualified-backend"
        else if (supported_now)
            @tagName(entry.status)
        else if (supported_with_offload)
            switch (entry.status) {
                .supported => "supported (offload)",
                .experimental => "experimental (offload)",
                .hidden => "hidden (offload)",
                .deprecated => "deprecated (offload)",
            }
        else if (tested_profile_match)
            "too-large"
        else
            "hidden";
        const fit_label = switch (fit.fit_state) {
            .fits => "yes",
            .fits_with_offload => "offload",
            .does_not_fit => "no",
        };
        var notes_buf: [80]u8 = undefined;
        const tested_context = catalog_mod.rocm16GbContext(entry, support.profile, managed_mod.catalog_backend);
        const notes = if (!backend_qualified)
            "qualified for another backend"
        else if (!tested_profile_match)
            "GPU profile is unqualified"
        else if (supported_with_offload)
            "auto: MoE experts → host RAM (slower)"
        else if (tested_context != null and supported_now)
            try std.fmt.bufPrint(&notes_buf, "ROCm · {d} context tokens · one request slot", .{tested_context.?})
        else if (fit.exact)
            "tested + exact fit"
        else
            "tested + catalog fit";
        try stdout.interface.print(
            "{s: <30} {s: <12} {s: <19} {s: <9} {s: <11} {s: <8} {s}\n",
            .{
                entry.id,
                entry.release_date,
                status_label,
                fit_label,
                if (installed) "yes" else "no",
                if (is_active) "yes" else "no",
                notes,
            },
        );
    }

    if (!rendered_any) {
        try stdout.interface.writeAll("No managed models are currently marked supported and fitting for this GPU profile.\n");
        try stdout.interface.writeAll(empty_model_list_hint);
    }

    if (any_requires_offload) {
        try stdout.interface.writeAll("\nModels marked \"supported (offload)\" exceed your VRAM budget; the loader\n");
        try stdout.interface.writeAll("automatically routes MoE expert tensors to host RAM so they fit. Decode\n");
        try stdout.interface.writeAll("speed drops because experts are read over PCIe. Set ZINC_OFFLOAD_MOE_EXPERTS=0\n");
        try stdout.interface.writeAll("to opt out (the load will then OOM if the model doesn't fit otherwise).\n");
    }

    try stdout.interface.flush();
}

/// Format a byte count as a human-readable size string (e.g. "4.58 GiB").
fn formatSizeHuman(buf: *[32]u8, size_bytes: u64) []const u8 {
    const gib: f64 = @as(f64, @floatFromInt(size_bytes)) / (1024.0 * 1024.0 * 1024.0);
    if (gib >= 1.0) {
        return std.fmt.bufPrint(buf, "{d:.2} GiB", .{gib}) catch "??";
    }
    const mib: f64 = @as(f64, @floatFromInt(size_bytes)) / (1024.0 * 1024.0);
    return std.fmt.bufPrint(buf, "{d:.2} MiB", .{mib}) catch "??";
}

/// Write a JSON string value, escaping special characters.
fn writeJsonString(w: anytype, s: []const u8) !void {
    try w.writeAll("\"");
    for (s) |c| {
        switch (c) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            else => {
                const byte = [1]u8{c};
                try w.writeAll(&byte);
            },
        }
    }
    try w.writeAll("\"");
}

/// Keep unavailable GPU/fit evidence unknown in the JSON model listing.
fn modelListSupport(entry: catalog_mod.CatalogEntry, support: ?*const ManagedGpuSupport, fits_gpu: ?bool) ?bool {
    const current = support orelse return null;
    const fits = fits_gpu orelse return null;
    return catalog_mod.supportsProfileForBackend(entry, current.profile, managed_mod.catalog_backend) and fits;
}

fn writeModelQualificationJson(w: anytype, entry: catalog_mod.CatalogEntry, supported: ?bool) !void {
    try w.writeAll("    \"supported_on_current_gpu\": ");
    if (supported) |value| {
        try w.writeAll(if (value) "true" else "false");
    } else {
        try w.writeAll("null");
    }
    try w.writeAll(",\n    \"tested_backend\": ");
    if (entry.tested_backend) |backend| {
        try writeJsonString(w, @tagName(backend));
    } else {
        try w.writeAll("null");
    }
    try w.writeAll(",\n");
}

/// Output the full catalog as pretty-printed JSON.
/// When `support` is null, GPU detection was unavailable; `fits_gpu` is null and `requires_offload_to_fit` is false.
fn printManagedModelListJson(
    w: anytype,
    active_model_id: ?[]const u8,
    support: ?*const ManagedGpuSupport,
    allocator: std.mem.Allocator,
) !void {
    // Sort entries by id alphabetically.
    var sorted_indices: [catalog_mod.entries.len]usize = undefined;
    for (&sorted_indices, 0..) |*slot, idx| slot.* = idx;
    std.mem.sort(usize, &sorted_indices, {}, struct {
        fn lessThan(_: void, a: usize, b: usize) bool {
            return std.mem.order(u8, catalog_mod.entries[a].id, catalog_mod.entries[b].id) == .lt;
        }
    }.lessThan);

    try w.writeAll("[\n");
    var first = true;
    for (sorted_indices) |idx| {
        const entry = catalog_mod.entries[idx];
        if (!first) try w.writeAll(",\n");
        first = false;

        const installed = managed_mod.isInstalled(entry.id, allocator);
        const is_active = active_model_id != null and std.mem.eql(u8, active_model_id.?, entry.id);

        var size_buf: [32]u8 = undefined;
        const size_human = formatSizeHuman(&size_buf, entry.size_bytes);

        const status_str = @tagName(entry.status);

        // Compute fits_gpu when GPU support is available.
        const fits_gpu: ?bool = if (support) |s| blk: {
            const fit = managed_mod.describeFitForGpu(entry, s.profile, s.vram_budget_bytes, allocator) catch managed_mod.ModelFit{
                .required_vram_bytes = entry.required_vram_bytes,
                .fits_current_gpu = catalog_mod.fitsGpu(entry, s.vram_budget_bytes),
                .exact = false,
                .required_vram_with_offload_bytes = catalog_mod.requiredVramWithOffload(entry),
                .fit_state = catalog_mod.fitState(entry, s.vram_budget_bytes),
            };
            break :blk fit.fits_current_gpu;
        } else null;
        const supported_on_current_gpu = modelListSupport(entry, support, fits_gpu);
        const tested_context = if (support) |s| catalog_mod.rocm16GbContext(entry, s.profile, managed_mod.catalog_backend) else null;

        try w.writeAll("  {\n");

        try w.writeAll("    \"id\": ");
        try writeJsonString(w, entry.id);
        try w.writeAll(",\n");

        try w.writeAll("    \"display_name\": ");
        try writeJsonString(w, entry.display_name);
        try w.writeAll(",\n");

        try w.writeAll("    \"family\": ");
        try writeJsonString(w, entry.family);
        try w.writeAll(",\n");

        try w.writeAll("    \"release_date\": ");
        try writeJsonString(w, entry.release_date);
        try w.writeAll(",\n");

        try w.writeAll("    \"format\": ");
        try writeJsonString(w, entry.format);
        try w.writeAll(",\n");

        try w.writeAll("    \"quantization\": ");
        try writeJsonString(w, entry.quantization);
        try w.writeAll(",\n");

        try w.writeAll("    \"file_name\": ");
        try writeJsonString(w, entry.file_name);
        try w.writeAll(",\n");

        var sz_str_buf: [24]u8 = undefined;
        const size_bytes_str = std.fmt.bufPrint(&sz_str_buf, "{d}", .{entry.size_bytes}) catch "0";
        try w.writeAll("    \"size_bytes\": ");
        try w.writeAll(size_bytes_str);
        try w.writeAll(",\n");

        try w.writeAll("    \"size_human\": ");
        try writeJsonString(w, size_human);
        try w.writeAll(",\n");

        var vram_str_buf: [24]u8 = undefined;
        const vram_str = std.fmt.bufPrint(&vram_str_buf, "{d}", .{if (tested_context != null) catalog_mod.rocm_16gb_required_free_bytes else entry.required_vram_bytes}) catch "0";
        try w.writeAll("    \"required_vram_bytes\": ");
        try w.writeAll(vram_str);
        try w.writeAll(",\n");

        var vram_off_str_buf: [24]u8 = undefined;
        const vram_off_str = std.fmt.bufPrint(&vram_off_str_buf, "{d}", .{if (tested_context != null) catalog_mod.rocm_16gb_required_free_bytes else catalog_mod.requiredVramWithOffload(entry)}) catch "0";
        try w.writeAll("    \"required_vram_with_offload_bytes\": ");
        try w.writeAll(vram_off_str);
        try w.writeAll(",\n");

        const requires_offload = if (support) |s| catalog_mod.requiresOffloadToFit(entry, s.vram_budget_bytes) else false;
        try w.writeAll("    \"requires_offload_to_fit\": ");
        try w.writeAll(if (requires_offload) "true" else "false");
        try w.writeAll(",\n");

        var ctx_str_buf: [12]u8 = undefined;
        const ctx_str = std.fmt.bufPrint(&ctx_str_buf, "{d}", .{tested_context orelse entry.default_context_length}) catch "0";
        try w.writeAll("    \"default_context_length\": ");
        try w.writeAll(ctx_str);
        try w.writeAll(",\n");

        try w.writeAll("    \"homepage_url\": ");
        try writeJsonString(w, entry.homepage_url);
        try w.writeAll(",\n");

        try w.writeAll("    \"download_url\": ");
        try writeJsonString(w, entry.download_url);
        try w.writeAll(",\n");

        try w.writeAll("    \"sha256\": ");
        try writeJsonString(w, entry.sha256);
        try w.writeAll(",\n");

        try w.writeAll("    \"status\": ");
        try writeJsonString(w, status_str);
        try w.writeAll(",\n");

        try w.writeAll("    \"recommended_for_chat\": ");
        try w.writeAll(if (entry.recommended_for_chat) "true" else "false");
        try w.writeAll(",\n");

        try w.writeAll("    \"thinking_stable\": ");
        try w.writeAll(if (entry.thinking_stable) "true" else "false");
        try w.writeAll(",\n");

        try writeModelQualificationJson(w, entry, supported_on_current_gpu);

        try w.writeAll("    \"tested_profiles\": [");
        for (entry.tested_profiles, 0..) |profile, pi| {
            if (pi > 0) try w.writeAll(", ");
            try writeJsonString(w, profile);
        }
        try w.writeAll("],\n");

        try w.writeAll("    \"installed\": ");
        try w.writeAll(if (installed) "true" else "false");
        try w.writeAll(",\n");

        try w.writeAll("    \"active\": ");
        try w.writeAll(if (is_active) "true" else "false");
        try w.writeAll(",\n");

        try w.writeAll("    \"fits_gpu\": ");
        if (fits_gpu) |fits| {
            try w.writeAll(if (fits) "true" else "false");
        } else {
            try w.writeAll("null");
        }
        try w.writeAll("\n");

        try w.writeAll("  }");
    }
    try w.writeAll("\n]\n");
}

const LocalAdminRemoveResponse = struct {
    status: u16,
    payload: []u8,
    body: []const u8,

    fn deinit(self: *LocalAdminRemoveResponse, allocator: std.mem.Allocator) void {
        allocator.free(self.payload);
        self.* = undefined;
    }
};

const ManagedRemoveOutcome = struct {
    unloaded_from_gpu: bool,
    cleared_active_selection: bool,
    deleted_model: bool,
    deleted_manifest: bool,
    removed_dir: bool,
};

fn tryRemoveManagedModelViaLocalServer(
    port: u16,
    model_id: []const u8,
    force: bool,
    allocator: std.mem.Allocator,
) !?LocalAdminRemoveResponse {
    const address = try std.Io.net.IpAddress.parseIp4("127.0.0.1", port);
    var stream = address.connect(host_io.io, .{ .mode = .stream }) catch return null;
    defer stream.close(host_io.io);

    const request_body = try std.fmt.allocPrint(
        allocator,
        "{{\"model\":\"{s}\",\"force\":{s}}}",
        .{ model_id, if (force) "true" else "false" },
    );
    defer allocator.free(request_body);

    const request = try std.fmt.allocPrint(
        allocator,
        "POST /v1/models/remove HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ port, request_body.len, request_body },
    );
    defer allocator.free(request);
    try host_io.writeSocketAll(stream, request);

    var response: std.ArrayList(u8) = .empty;
    defer response.deinit(allocator);

    var buf: [4096]u8 = undefined;
    while (true) {
        const n = try host_io.readSocket(stream, &buf);
        if (n == 0) break;
        try response.appendSlice(allocator, buf[0..n]);
        if (response.items.len > 64 * 1024) return error.ResponseTooLarge;
    }

    const header_end = std.mem.indexOf(u8, response.items, "\r\n\r\n") orelse return null;
    const status = parseHttpStatus(response.items[0..header_end]) orelse return null;
    const payload = try allocator.dupe(u8, response.items);
    return .{
        .status = status,
        .payload = payload,
        .body = payload[header_end + 4 ..],
    };
}

fn parseHttpStatus(header: []const u8) ?u16 {
    const line_end = std.mem.indexOf(u8, header, "\r\n") orelse header.len;
    const line = header[0..line_end];
    const first_space = std.mem.indexOfScalar(u8, line, ' ') orelse return null;
    const rest = line[first_space + 1 ..];
    if (rest.len < 3) return null;
    return std.fmt.parseInt(u16, rest[0..3], 10) catch null;
}

fn jsonFieldIsTrue(body: []const u8, key: []const u8) bool {
    var needle_buf: [96]u8 = undefined;
    const compact = std.fmt.bufPrint(&needle_buf, "\"{s}\":true", .{key}) catch return false;
    if (std.mem.indexOf(u8, body, compact) != null) return true;
    const spaced = std.fmt.bufPrint(&needle_buf, "\"{s}\": true", .{key}) catch return false;
    return std.mem.indexOf(u8, body, spaced) != null;
}

fn extractJsonMessage(body: []const u8) ?[]const u8 {
    return extractJsonStringField(body, "message");
}

fn extractJsonStringField(body: []const u8, key: []const u8) ?[]const u8 {
    var needle_buf: [128]u8 = undefined;
    const compact = std.fmt.bufPrint(&needle_buf, "\"{s}\":\"", .{key}) catch return null;
    if (std.mem.indexOf(u8, body, compact)) |pos| {
        const start = pos + compact.len;
        return body[start .. start + (findJsonStringEnd(body[start..]) orelse return null)];
    }
    const spaced = std.fmt.bufPrint(&needle_buf, "\"{s}\": \"", .{key}) catch return null;
    if (std.mem.indexOf(u8, body, spaced)) |pos| {
        const start = pos + spaced.len;
        return body[start .. start + (findJsonStringEnd(body[start..]) orelse return null)];
    }
    return null;
}

fn findJsonStringEnd(s: []const u8) ?usize {
    var i: usize = 0;
    while (i < s.len) : (i += 1) {
        if (s[i] == '\\') {
            i += 1;
            continue;
        }
        if (s[i] == '"') return i;
    }
    return null;
}

fn printManagedRemoveSummary(model_id: []const u8, outcome: ManagedRemoveOutcome) !void {
    var stdout_buffer: [1024]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(host_io.io, &stdout_buffer);
    if (outcome.unloaded_from_gpu) {
        try stdout.interface.print("Unloaded {s} from GPU memory\n", .{model_id});
    }
    if (outcome.deleted_model) {
        try stdout.interface.writeAll("Deleted: model.gguf\n");
    }
    if (outcome.deleted_manifest) {
        try stdout.interface.writeAll("Deleted: manifest.json\n");
    }
    if (outcome.removed_dir) {
        try stdout.interface.writeAll("Removed empty cache directory\n");
    }
    if (outcome.cleared_active_selection) {
        try stdout.interface.writeAll("Cleared active model selection\n");
    }
    try stdout.interface.print("Removed: {s}\n", .{model_id});
    try stdout.interface.flush();
}

fn printCommandError(message: []const u8) !void {
    var stderr_buffer: [1024]u8 = undefined;
    var stderr = std.Io.File.stderr().writerStreaming(host_io.io, &stderr_buffer);
    try stderr.interface.print("{s}\n", .{message});
    try stderr.interface.flush();
}

const empty_model_list_hint = "Run 'zinc model list --all' to see the full catalog, or load a local GGUF with -m <file.gguf>.\n";

/// The backend name a user picks a release archive or `-Dbackend` build by.
fn backendBuildName(backend: catalog_mod.CatalogBackend) []const u8 {
    return switch (backend) {
        .rocm => "HIP / ROCm",
        .vulkan => "Vulkan",
        .metal => "Metal",
        .cuda => "CUDA",
    };
}

/// Explain an id this build's catalog does not list, with the next step.
fn writeUnknownManagedModel(w: *std.Io.Writer, model_id: []const u8, command: Command) !void {
    if (command == .model_rm) {
        try w.print("error: unknown managed model '{s}': it is not in this build's catalog and is not installed.\n", .{model_id});
        try w.writeAll("Run 'zinc model list --all' to see this build's catalog.\n");
    } else {
        try w.print("error: unknown managed model '{s}'.\n", .{model_id});
        try w.writeAll("Run 'zinc model list --all' to see this build's catalog; models added after this release need a newer build.\n");
    }
}

fn reportUnknownManagedModel(model_id: []const u8, command: Command) error{CommandAlreadyReported} {
    var stderr_buffer: [1024]u8 = undefined;
    var stderr = std.Io.File.stderr().writerStreaming(host_io.io, &stderr_buffer);
    writeUnknownManagedModel(&stderr.interface, model_id, command) catch {};
    stderr.interface.flush() catch {};
    return error.CommandAlreadyReported;
}

/// Name the backend builds that can load `entry`, for a build that cannot.
/// `forced` reports a `--force` override instead of a refusal.
fn writeBackendCannotLoad(w: *std.Io.Writer, entry: catalog_mod.CatalogEntry, built_for: catalog_mod.CatalogBackend, command: Command, forced: bool) !void {
    try w.print("{s}: {s} needs a ", .{ if (forced) "warning" else "error", entry.display_name });
    var listed = false;
    for ([_]catalog_mod.CatalogBackend{ .rocm, .vulkan, .metal, .cuda }) |backend| {
        if (!catalog_mod.backendLoadsEntry(entry, backend)) continue;
        if (listed) try w.writeAll(" or ");
        try w.writeAll(backendBuildName(backend));
        listed = true;
    }
    try w.print(" build; this zinc was built for {s}.\n", .{backendBuildName(built_for)});
    const is_pull = command == .model_pull;
    if (forced) {
        try w.writeAll(if (is_pull) "Downloading anyway because of --force.\n" else "Selecting it anyway because of --force.\n");
    } else {
        try w.writeAll(if (is_pull)
            "Nothing was downloaded. Re-run with --force to download it anyway.\n"
        else
            "The active model was not changed. Re-run with --force to select it anyway.\n");
    }
}

fn runModelCommand(config: Config, allocator: std.mem.Allocator) !void {
    switch (config.command) {
        .model_active => {
            var active = try managed_mod.readActiveSelection(allocator);
            defer if (active) |*selection| selection.deinit(allocator);

            var stdout_buffer: [1024]u8 = undefined;
            var stdout = std.Io.File.stdout().writerStreaming(host_io.io, &stdout_buffer);
            if (active) |selection| {
                try stdout.interface.print("{s}\n", .{selection.model_id});
            } else {
                try stdout.interface.writeAll("No active managed model configured.\n");
            }
            try stdout.interface.flush();
        },
        .model_list => try printManagedModelList(config, allocator),
        .model_pull, .model_use => {
            const model_id = config.command_model_id orelse return error.MissingArgValue;
            const entry = catalog_mod.find(model_id) orelse return reportUnknownManagedModel(model_id, config.command);

            // A model this build has no forward path for is a hard
            // incompatibility, unlike an untested GPU profile below. Decide it
            // before the GPU probe and before any download.
            const loadable = catalog_mod.backendLoadsEntry(entry.*, managed_mod.catalog_backend);
            if (!loadable) {
                var refusal_buffer: [1024]u8 = undefined;
                var refusal = std.Io.File.stderr().writerStreaming(host_io.io, &refusal_buffer);
                try writeBackendCannotLoad(&refusal.interface, entry.*, managed_mod.catalog_backend, config.command, config.command_force);
                try refusal.interface.flush();
                if (!config.command_force) return error.CommandAlreadyReported;
            }

            var support = try resolveManagedGpuSupport(config.gpuDevicePreference(), allocator);
            defer support.deinit(allocator);

            if (loadable and !catalog_mod.supportsProfileForBackend(entry.*, support.profile, managed_mod.catalog_backend)) {
                // A detected-but-untested GPU profile (e.g. a Strix Halo APU or a
                // brand-new board) is a soft signal, not a hard incompatibility:
                // `pull` only downloads weights, and activation is still worth
                // attempting. Warn instead of refusing; for `use`, require --force
                // so running an unvalidated path stays an explicit choice.
                var warn_buffer: [1024]u8 = undefined;
                var warn_writer = std.Io.File.stderr().writerStreaming(host_io.io, &warn_buffer);
                const warn = &warn_writer.interface;
                try warn.print(
                    "warning: {s} has not been validated on this backend/GPU profile ({s}/{s}).\n",
                    .{ entry.display_name, @tagName(managed_mod.catalog_backend), support.profile },
                );
                if (config.command == .model_use and !config.command_force) {
                    try warn.writeAll("Re-run with --force to activate it anyway, or run the file directly with -m <model.gguf>.\n");
                    try warn.flush();
                    return error.ModelUnsupportedOnThisGpu;
                }
                try warn.writeAll("Proceeding anyway; performance and correctness are unverified on this GPU.\n");
                try warn.flush();
            }

            if (config.command == .model_pull) {
                var stdout_buffer: [4096]u8 = undefined;
                var stdout = std.Io.File.stdout().writerStreaming(host_io.io, &stdout_buffer);
                try managed_mod.pullModel(entry.*, allocator, &stdout.interface);
                try stdout.interface.flush();
                return;
            }

            const installed_fit = try managed_mod.verifyActiveSelectionFits(model_id, support.vram_budget_bytes, allocator);
            const fit = if (catalog_mod.rocm16GbContext(entry.*, support.profile, managed_mod.catalog_backend) != null)
                try managed_mod.describeFitForGpu(entry.*, support.profile, support.vram_budget_bytes, allocator)
            else
                installed_fit;
            if (fit.fit_state == .does_not_fit) return error.ModelDoesNotFit;
            try managed_mod.writeActiveSelection(model_id, allocator);

            var stdout_buffer: [1024]u8 = undefined;
            var stdout = std.Io.File.stdout().writerStreaming(host_io.io, &stdout_buffer);
            try stdout.interface.print("Active model set to {s}\n", .{model_id});
            if (fit.fit_state == .fits_with_offload) {
                try stdout.interface.writeAll("Note: this model exceeds your VRAM budget. The loader will automatically\n");
                try stdout.interface.writeAll("route MoE expert tensors to host RAM so it fits. Expect slower decode.\n");
            }
            try stdout.interface.flush();
        },
        .model_rm => {
            const model_id = config.command_model_id orelse return error.MissingArgValue;
            // `-hf` downloads share the managed cache but have no catalog
            // entry, so accept any id that is installed on disk and only
            // reject ids that are neither in the catalog nor installed.
            if (catalog_mod.find(model_id) == null and !managed_mod.isInstalled(model_id, allocator)) {
                return reportUnknownManagedModel(model_id, config.command);
            }

            if (try tryRemoveManagedModelViaLocalServer(config.port, model_id, config.command_force, allocator)) |server_response| {
                defer {
                    var owned = server_response;
                    owned.deinit(allocator);
                }

                if (server_response.status >= 200 and server_response.status < 300) {
                    try printManagedRemoveSummary(model_id, .{
                        .unloaded_from_gpu = jsonFieldIsTrue(server_response.body, "unloaded_from_gpu"),
                        .cleared_active_selection = jsonFieldIsTrue(server_response.body, "cleared_active_selection"),
                        .deleted_model = jsonFieldIsTrue(server_response.body, "deleted_model"),
                        .deleted_manifest = jsonFieldIsTrue(server_response.body, "deleted_manifest"),
                        .removed_dir = jsonFieldIsTrue(server_response.body, "removed_dir"),
                    });
                    return;
                }

                try printCommandError(extractJsonMessage(server_response.body) orelse "Managed model removal failed through the local server.");
                return error.CommandAlreadyReported;
            }

            const removed = try managed_mod.removeInstalledModel(model_id, allocator);
            const cleared_active_selection = try managed_mod.clearActiveSelectionIfMatches(model_id, allocator);
            try printManagedRemoveSummary(model_id, .{
                .unloaded_from_gpu = false,
                .cleared_active_selection = cleared_active_selection,
                .deleted_model = removed.deleted_model,
                .deleted_manifest = removed.deleted_manifest,
                .removed_dir = removed.removed_dir,
            });
        },
        .run, .chat, .serve, .upgrade => {},
    }
}

/// Build the static decode graph from GGUF metadata and write debugging artifacts.
/// Only available on Vulkan backend (loader.zig depends on Vulkan until T010-T014 refactor).
const exportDecodeGraphArtifacts = if (gpu.is_vulkan) exportDecodeGraphArtifactsImpl else (struct {
    fn f(_: []const u8, _: ?[]const u8, _: ?[]const u8, _: std.mem.Allocator) !void {
        log.warn("Graph export not yet available on Metal backend", .{});
    }
}).f;

fn runServer(
    _: anytype,
    _: *tokenizer_mod.Tokenizer,
    _: anytype,
    _: Config,
    _: std.mem.Allocator,
) !void {
    return error.ServerModeUnavailableOnThisBackend;
}

fn exportDecodeGraphArtifactsImpl(
    model_path: []const u8,
    report_path: ?[]const u8,
    dot_path: ?[]const u8,
    allocator: std.mem.Allocator,
) !void {
    const model_config = try loader_mod.inspectConfig(model_path, allocator);
    const file = try std.Io.Dir.cwd().openFile(host_io.io, model_path, .{});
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

    var gguf_file = try gguf_mod.parse(mmap_data, allocator);
    defer gguf_file.deinit();

    var decode_graph = try architecture_mod.buildDecodeGraphDetailed(&model_config, allocator, &gguf_file);
    defer decode_graph.deinit();
    try writeDecodeGraphArtifacts(&decode_graph, report_path, dot_path, allocator);
}

fn writeDecodeGraphArtifacts(
    decode_graph: *const Graph,
    report_path: ?[]const u8,
    dot_path: ?[]const u8,
    allocator: std.mem.Allocator,
) !void {
    if (report_path) |path| {
        const file = try std.Io.Dir.cwd().createFile(host_io.io, path, .{ .truncate = true });
        defer {
            var close_file = file;
            close_file.close(host_io.io);
        }

        var file_buffer: [4096]u8 = undefined;
        var file_writer = file.writer(host_io.io, &file_buffer);
        try decode_graph.writeJsonReport(&file_writer.interface, allocator);
        try file_writer.interface.flush();
        log.info("Wrote decode graph JSON report to {s}", .{path});
    }

    if (dot_path) |path| {
        const file = try std.Io.Dir.cwd().createFile(host_io.io, path, .{ .truncate = true });
        defer {
            var close_file = file;
            close_file.close(host_io.io);
        }

        var file_buffer: [4096]u8 = undefined;
        var file_writer = file.writer(host_io.io, &file_buffer);
        try decode_graph.writeDot(&file_writer.interface, allocator);
        try file_writer.interface.flush();
        log.info("Wrote decode graph DOT export to {s}", .{path});
    }

    var analysis = try decode_graph.analyze(allocator);
    defer analysis.deinit();

    log.info(
        "Decode graph {s}: {d} nodes | {d} edges | critical path {d} nodes ({d} edges) | max parallel width {d}",
        .{
            analysis.name,
            analysis.node_count,
            analysis.edge_count,
            analysis.critical_path_node_count,
            analysis.critical_path_edge_count,
            analysis.max_parallel_width,
        },
    );

    const top_n = @min(analysis.op_counts.len, 5);
    for (analysis.op_counts[0..top_n]) |entry| {
        log.info("  op {s}: {d}", .{ @tagName(entry.op), entry.count });
    }

    const hotspot_n = @min(analysis.hotspots.len, 5);
    for (analysis.hotspots[0..hotspot_n]) |entry| {
        const bw_time = if (entry.estimated_bandwidth_time_us) |us|
            us
        else
            0.0;
        log.info("  hot {s}: {d:.1}% | {d:.2} MB | {d:.2} us bw-floor | {s}", .{
            entry.name,
            entry.estimated_share_pct,
            @as(f64, @floatFromInt(entry.total_bytes)) / 1_000_000.0,
            bw_time,
            @tagName(entry.bottleneck),
        });
    }
}

// Accelerator prompt/server entrypoint shared by the CUDA and ROCm backends.
// Only referenced (and therefore only analyzed) for those backends. Does a real greedy decode:
// load → forward init → tokenize → prefill (one decodeStep per prompt token) →
// greedy generate (feed argmax back) → detokenize → print, or start the
// accelerator HTTP server with model lifecycle management.
fn runCuda(config: Config, allocator: std.mem.Allocator) !void {
    const model_path = config.model_path orelse {
        log.err("{s} backend requires a resolved model path", .{accelerator_name});
        return error.NoModelSpecified;
    };

    // Refuse conflicting scoring requests before the model load, which can take minutes.
    if (host_io.getenv("ZINC_TF_SCORE") != null and host_io.getenv("ZINC_KL_BASE") != null) {
        log.err("Set ZINC_TF_SCORE or ZINC_KL_BASE, not both", .{});
        return error.InvalidArgument;
    }
    const requested_kv = @import("compute/kv_storage.zig").Format.parse(host_io.getenv("ZINC_KV_CACHE")) catch {
        log.err("ZINC_KV_CACHE must be f32 or q8", .{});
        return error.InvalidKvCacheFormat;
    };
    // The slot check waits for the model: Qwen4 serves one slot unless
    // --parallel asks for 2 to 8 (nativeServePlan).
    if (requested_kv == .q8 and !gpu.is_rocm) {
        log.err("q8 KV requires ROCm", .{});
        return error.UnsupportedKvCacheConfiguration;
    }

    if (comptime gpu.is_rocm) {
        if (cuda_device_mod.rocmTooOld()) |hip| {
            log.err("ZINC needs ROCm 10.2.0 or newer (HIP 7.17), and the HIP runtime here is {d}.{d}. To install it: https://zolotukhin.ai/zinc/docs/rocm/", .{ hip[0], hip[1] });
            return error.RocmTooOld;
        }
    }
    var device = try cuda_device_mod.CudaDevice.initBest(allocator);
    defer device.deinit();
    var name_buf: [256]u8 = undefined;
    if (comptime gpu.is_rocm) {
        log.info("ZINC ROCm backend — {s} ({d} CUs)", .{ device.name(&name_buf), device.smCount() });
        // Before the weights load: they take a while, and no kernel would build.
        var arch_buf: [64]u8 = undefined;
        const arch = device.arch(&arch_buf);
        if (!cuda_device_mod.rocmKernelsBuildFor(arch)) {
            log.err("The HIP / ROCm build needs an RDNA4 GPU (gfx1200 or gfx1201), and this one is {s}. For other Radeon cards install the Vulkan archive: ZINC_BACKEND=vulkan bash install.sh", .{arch});
            return error.UnsupportedGpu;
        }
        @import("compute/cuda_kernels.zig").offerBuiltIn();
    } else if (comptime gpu.is_level_zero) {
        log.info("ZINC Level Zero backend (bring-up) — {s} ({d} Xe cores)", .{ device.name(&name_buf), device.smCount() });
    } else {
        log.info("ZINC CUDA backend — {s} (sm_{d}, {d} SMs)", .{
            device.name(&name_buf), device.computeCapability(), device.smCount(),
        });
    }

    // The server owns its model resources so unload and activation can replace
    // them while retaining the same selected device and HTTP listener.
    const default_ctx: u32 = config.context_length orelse nativeDefaultContextFor(config.model_id, model_path, nativeRocmBudget(&device) != 0);
    // The server fits each model's context as it loads (fittedServePlan).
    // A scoring run (ZINC_TF_SCORE, ZINC_KL_BASE) reads its tokens from a
    // file and needs no prompt; anything else without one serves.
    if (config.prompt == null and !nativeScoringRun(config)) return runCudaServe(&device, model_path, config, default_ctx, allocator);
    // One sequence: the model's default fitted to the card, or `-c`. A file
    // that cannot be inspected fails to load below with its own error.
    var max_ctx = default_ctx;
    if (comptime checks_card_memory) if (loader_cuda_mod.inspectModel(model_path, allocator, nativeRocmBudget(&device))) |inspection| {
        const kv_cache = host_io.getenv("ZINC_KV_CACHE");
        if (config.context_length == null)
            max_ctx = fitDefaultContext(inspection.config, inspection.weights_bytes, inspection.placement.host_embeddings, default_ctx, 1, kv_cache, device.totalMemory(), inspection.inkling)
        else if (!loader_cuda_mod.packsGlimmer(inspection.config)) // which fits its own
            try checkExplicitContext(inspection.config, inspection.weights_bytes, inspection.placement.host_embeddings, max_ctx, 1, kv_cache, device.totalMemory(), inspection.inkling);
    } else |err| log.warn("Could not inspect {s} ({s}); loading at {d} tokens without fitting them to the card", .{ model_path, @errorName(err), default_ctx });

    // Load the model onto the GPU (weights uploaded verbatim-quantized).
    var model = loader_cuda_mod.Model.loadWithRocmBudget(allocator, device.ctx, model_path, nativeRocmBudget(&device)) catch |err| {
        log.err("Failed to load model: {s}", .{@errorName(err)});
        return err;
    };
    defer model.deinit();
    // One prompt takes one request slot, whatever --parallel says.
    if (config.model_id) |id| suggestCompanions(id, &model);
    if (config.context_length == null) {
        max_ctx = fitLoadedQwen4Context(model.config, max_ctx, host_io.getenv("ZINC_KV_CACHE"), freeBesideQwen4(&model, &device, 1), device.totalMemory(), host_memory.available());
        const layout = if (model.config.architecture == .inkling2_loop) try inkling_model.Layout.read(&model.gguf_file) else null;
        max_ctx = fitLoadedContext(model.config, layout, model.placement.host_embeddings, 1, max_ctx, default_ctx, host_io.getenv("ZINC_KV_CACHE"), device.loadedCard());
    }

    if (requested_kv == .q8 and !native_memory_estimate.readsQ8(model.config.architecture, device.totalMemory())) {
        log.err("q8 KV currently supports the ROCm Qwen hybrid, Qwen4 and Gemma 4 paths, and Muse Glimmer on a 16 GB card", .{});
        return error.UnsupportedKvCacheFormat;
    }

    // server_mode = no CLI prompt → multi-tenant HTTP serving (Effort 28). Both the
    // gemma4 dense forward AND the qwen35/36 hybrid-SSM+MoE forward expose the
    // batched serving path (decodeBatch + slot state); the server dispatches by
    // architecture via cuda_serve.Forward. Prompt mode (single-sequence) unchanged.

    if (comptime gpu.is_rocm) {
        if (model.config.architecture == .inkling2_loop) {
            var fwd = try forward_inkling_mod.ForwardInkling.init(allocator, &model, max_ctx);
            defer fwd.deinit();
            return runCudaDecode(&fwd, &model, config, max_ctx, allocator);
        }
    }

    if (try packedGlimmer(allocator, &model, config.context_length, 1)) |fwd| if (comptime gpu.is_rocm) {
        defer fwd.deinit();
        return runCudaDecode(fwd, &model, config, fwd.max_ctx, allocator);
    };
    max_ctx = ordinaryContext(config, model.config, max_ctx, model.placement.host_embeddings);

    // Build the forward state. max_ctx must cover prompt + generated tokens.
    // gemma4 and Muse Glimmer use the dense transformer forward path
    // (forward_cuda_gemma.zig); the
    // qwen35/qwen36 hybrid-SSM family uses forward_cuda.zig.
    if (model.config.architecture == .gemma or model.config.architecture == .muse_glimmer) {
        // One sequence: Gemma 4's global layers take Q8 past 131,072 tokens
        // where F32 does not fit the card.
        const kv = native_memory_estimate.resolveFormat(model.config, try model.deviceWeightBytes(), max_ctx, host_io.getenv("ZINC_KV_CACHE"), autoQ8(model.config, 1), model.placement.host_embeddings, device.totalMemory()) catch return error.InvalidKvCacheFormat;
        var fwd = forward_cuda_gemma_mod.ForwardGemma.initKv(allocator, &model, max_ctx, kv) catch |err| {
            log.err("Failed to init {s} forward pass: {s}", .{ accelerator_name, @errorName(err) });
            return err;
        };
        defer fwd.deinit();
        log.info("{s} {s} forward init OK (n_embd={d}, n_layers={d}, vocab={d}, max_ctx={d})", .{
            accelerator_name, @tagName(model.config.architecture), fwd.d.n_embd, fwd.d.n_layers, fwd.d.vocab, max_ctx,
        });
        return runCudaDecode(&fwd, &model, config, max_ctx, allocator);
    }

    const kv = native_memory_estimate.resolveFormat(model.config, try model.deviceWeightBytes(), max_ctx, host_io.getenv("ZINC_KV_CACHE"), autoQ8(model.config, 1), model.placement.host_embeddings, device.totalMemory()) catch return error.InvalidKvCacheFormat;
    var fwd = forward_cuda_mod.ForwardCuda.initKv(allocator, &model, max_ctx, kv) catch |err| {
        log.err("Failed to init {s} forward pass: {s}", .{ accelerator_name, @errorName(err) });
        return err;
    };
    defer fwd.deinit();
    log.info("{s} forward init OK (n_embd={d}, n_layers={d}, vocab={d}, max_ctx={d})", .{
        accelerator_name, fwd.d.n_embd, fwd.d.n_layers, fwd.d.vocab, max_ctx,
    });
    return runCudaDecode(&fwd, &model, config, max_ctx, allocator);
}

/// Batched prefill is enabled unless explicitly disabled (0/off/false/no).
/// Shape/model routing is handled separately by prefill_policy.
fn batchedPrefillDefaultOn() bool {
    const v = host_io.getenv("ZINC_BATCHED_PREFILL") orelse return true;
    return !(std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "off") or
        std.ascii.eqlIgnoreCase(v, "false") or std.ascii.eqlIgnoreCase(v, "no"));
}

/// A native CLI run (not `zinc serve` or `zinc chat`) that scores token files
/// instead of generating: `ZINC_TF_SCORE` (teacher_force.zig) or
/// `ZINC_KL_BASE` (kl_eval.zig).
fn nativeScoringRun(config: Config) bool {
    return config.command == .run and (host_io.getenv("ZINC_TF_SCORE") != null or host_io.getenv("ZINC_KL_BASE") != null);
}

/// The pictures of a scored prompt, from the files that `ZINC_TF_PICTURES` names.
fn scoredPictures(tokenizer: *const tokenizer_mod.Tokenizer, max_ctx: u32, allocator: std.mem.Allocator) !?teacher_force.Pictures {
    const names = host_io.getenv("ZINC_TF_PICTURES") orelse return null;
    const reader = request_pictures.Reader.of(tokenizer) orelse return error.PicturesUnavailable;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    var parts: std.ArrayList(request_pictures.Part) = .empty;
    var it = std.mem.splitScalar(u8, names, ',');
    while (it.next()) |name| {
        const file = try std.Io.Dir.cwd().readFileAlloc(host_io.io, name, arena.allocator(), .limited(64 << 20));
        try parts.append(arena.allocator(), .{ .url = try std.fmt.allocPrint(arena.allocator(), "data:image/png;base64,{b64}", .{file}) });
    }
    var problem: request_pictures.Problem = .{};
    const list = request_pictures.read(allocator, reader, parts.items, max_ctx, &problem) catch |err| {
        if (err == error.BadPicture) log.err("ZINC_TF_PICTURES: {s}", .{problem.message()});
        return err;
    };
    return .{ .ids = request_pictures.Ids.of(tokenizer, reader).?, .list = list };
}

/// Run the scoring that nativeScoringRun found instead of a prompt. runCuda
/// has already refused both variables at once.
fn runNativeScoring(fwd: anytype, model: *loader_cuda_mod.Model, tokenizer: *const tokenizer_mod.Tokenizer, max_ctx: u32, allocator: std.mem.Allocator) !void {
    const tf_path = host_io.getenv("ZINC_TF_SCORE");
    const kl_paths = host_io.getenv("ZINC_KL_BASE");
    const adjust = kl_eval.LogitAdjust.of(model.config);
    if (tf_path) |path| {
        const out_path = if (host_io.getenv("ZINC_TF_OUT")) |o| try allocator.dupe(u8, o) else try teacher_force.defaultOutPath(allocator, path);
        defer allocator.free(out_path);
        const pictures = try scoredPictures(tokenizer, max_ctx, allocator);
        defer if (pictures) |p| request_pictures.free(allocator, p.list);
        return teacher_force.run(fwd, path, out_path, max_ctx, adjust, pictures, allocator);
    }
    const bos = if (tokenizer.prepend_bos) tokenizer.bos_id else null;
    var it = std.mem.splitScalar(u8, kl_paths.?, ',');
    while (it.next()) |kl_path| try kl_eval.run(fwd, kl_path, max_ctx, bos, adjust, allocator);
}

/// Tokenize the prompt, prefill, greedily generate, and print — shared by the
/// Qwen and Gemma native CUDA/ROCm forward paths (`fwd` is duck-typed: needs `decodeStep`
/// and `d.vocab`).
fn runCudaDecode(fwd: anytype, model: *loader_cuda_mod.Model, config: Config, max_ctx: u32, allocator: std.mem.Allocator) !void {
    // Tokenizer is backend-agnostic — built from the GGUF metadata.
    var tokenizer = tokenizer_mod.Tokenizer.initFromGGUF(&model.gguf_file, allocator) catch |err| {
        log.err("Failed to init tokenizer from GGUF: {s}", .{@errorName(err)});
        return err;
    };
    defer tokenizer.deinit();

    const Fwd = @TypeOf(fwd.*);
    if (nativeScoringRun(config)) {
        if (comptime !(@hasDecl(Fwd, "readLogits") and @hasDecl(Fwd, "resetState") and @hasDecl(Fwd, "prefillBatched"))) {
            log.err("ZINC_TF_SCORE and ZINC_KL_BASE need a forward pass that reads back its logits; this model's does not", .{});
            return error.ScoringUnsupported;
        } else return runNativeScoring(fwd, model, &tokenizer, max_ctx, allocator);
    }
    const prompt = config.prompt.?;

    const auto_chat = !config.chat and !config.raw_prompt and shouldAutoChatCliPrompt(&tokenizer, prompt);
    const use_chat_prompt = config.chat or auto_chat;
    var prepared_prompt = try prepareCliPrompt(&tokenizer, prompt, use_chat_prompt, config.system_prompt, allocator);
    defer prepared_prompt.deinit(allocator);

    const prompt_tokens = try tokenizer.encodePrompt(prepared_prompt.text, allocator);
    defer allocator.free(prompt_tokens);
    if (prompt_tokens.len == 0) {
        log.err("Prompt tokenized to zero tokens.", .{});
        return error.EmptyPrompt;
    }

    log.info("Prompt: {s}", .{prompt});
    log.info("Prompt tokens ({d}): {any}", .{ prompt_tokens.len, prompt_tokens[0..@min(prompt_tokens.len, 30)] });

    const eos_id = cliGenerationStopId(&tokenizer, use_chat_prompt);
    const max_new: u32 = config.max_tokens;

    // Clamp generation so prompt + generated never exceeds the KV/SSM context.
    if (prompt_tokens.len >= max_ctx) {
        log.err("Prompt ({d} tokens) does not fit in context ({d}); pass -c <larger>.", .{ prompt_tokens.len, max_ctx });
        return error.ContextTooSmall;
    }

    var generated: std.ArrayList(u32) = .empty;
    defer generated.deinit(allocator);

    // MTP rollback/history buffers are execution-context setup, so allocate
    // them before prompt timing just as a separate draft context would be.
    var mtp_prepared = false;
    if (comptime @hasDecl(@TypeOf(fwd.*), "mtpPrepare")) {
        mtp_prepared = fwd.mtpPrepare() catch |err| blk: {
            log.warn("NextN/MTP context setup failed ({s}); using ordinary greedy decode", .{@errorName(err)});
            break :blk false;
        };
    }
    // So is Qwen4's prompt scratch, and the expert cache that takes what the
    // rest leaves of the card.
    if (comptime @hasDecl(@TypeOf(fwd.*), "reserveRuntimeScratch")) try fwd.reserveRuntimeScratch();

    // PREFILL: build the KV cache for every prompt token, but only the LAST
    // prompt token needs logits — its argmax is the first generated token.
    // Prompt-internal tokens use prefillStep, which skips the vocab-sized LM
    // head (pure waste otherwise — a large share for the MoE models, whose
    // active per-token forward is small). Same KV cache, bit-identical output.
    var pos: u32 = 0;
    var next_tok: u32 = 0;
    var prefill_timer = try host_io.Timer.start();
    // A dense ROCm Qwen reads a prompt under 32 tokens serially where the
    // engine has no kernels for short prompts. See the shared policy.
    var used_batched = false;
    if (comptime @hasDecl(@TypeOf(fwd.*), "prefillBatched")) {
        if (prefill_policy.useBatched(prompt_tokens.len, .{
            .rocm = gpu.is_rocm,
            .hybrid_dense = model.config.architecture == .qwen35 and model.config.n_experts == 0,
            .mtp_prepared = mtp_prepared,
            .enabled = batchedPrefillDefaultOn(),
            .short_prompts = if (comptime @hasDecl(@TypeOf(fwd.*), "readsShortPrompts")) fwd.readsShortPrompts() else false,
        })) {
            // Default-on path: degrade gracefully to the per-token loop if the
            // batched path fails (e.g. a large-prompt scratch allocation on a
            // memory-tight box) instead of aborting the whole run. The happy
            // path is byte-for-byte unchanged; a fallback is LOGGED so a real
            // regression on short prompts stays visible in the validate gate.
            // Mirrors the dbg_cuda harness, which already falls back on error.
            if (fwd.prefillBatched(prompt_tokens)) |first| {
                next_tok = first;
                pos = @intCast(prompt_tokens.len);
                used_batched = true;
            } else |err| {
                // The per-token path would run out of the same memory.
                if (err == error.KvCacheDoesNotFit) return err;
                log.warn("batched prefill failed ({s}); falling back to per-token", .{@errorName(err)});
            }
        }
    }
    if (!used_batched) {
        while (pos < prompt_tokens.len) : (pos += 1) {
            if (pos + 1 < prompt_tokens.len) {
                try fwd.prefillStep(prompt_tokens[pos], pos);
            } else {
                next_tok = try fwd.decodeStep(prompt_tokens[pos], pos, true);
            }
        }
    }
    var mtp_active = false;
    if (comptime @hasDecl(@TypeOf(fwd.*), "mtpPrime")) {
        if (mtp_prepared and used_batched) {
            mtp_active = fwd.mtpPrime(prompt_tokens) catch |err| blk: {
                log.warn("NextN/MTP initialization failed ({s}); using ordinary greedy decode", .{@errorName(err)});
                break :blk false;
            };
        }
    }
    const prefill_ms = @as(f64, @floatFromInt(prefill_timer.read())) / 1_000_000.0;
    const prefill_tps = if (prefill_ms > 0) @as(f64, @floatFromInt(prompt_tokens.len)) / (prefill_ms / 1000.0) else 0;
    log.info("Prefill complete: {d} tokens in {d:.1} ms ({d:.2} tok/s)", .{ prompt_tokens.len, prefill_ms, prefill_tps });

    // GENERATE: greedily feed the argmax back until EOS or the token budget /
    // context limit is reached.
    var produced: u32 = 0;
    var decode_timer = try host_io.Timer.start();
    var generated_with_mtp = false;
    var mtp_drafted: u32 = 0;
    var mtp_accepted: u32 = 0;
    if (comptime @hasDecl(@TypeOf(fwd.*), "mtpCycle")) {
        if (mtp_active) {
            generated_with_mtp = true;
            const draft_limit: u32 = if (comptime @hasDecl(@TypeOf(fwd.*), "draftLimit")) fwd.draftLimit() else 3;
            mtp_loop: while (produced < max_new and pos < max_ctx) {
                if (next_tok == eos_id) break;

                const token_room = max_new - produced;
                const context_room = max_ctx - pos;
                const max_drafts = @min(draft_limit, @min(token_room - 1, context_room - 1));
                if (max_drafts == 0) {
                    try generated.append(allocator, next_tok);
                    produced += 1;
                    break;
                }

                const result = try fwd.mtpCycle(next_tok, pos, max_drafts, eos_id);
                mtp_drafted += result.n_drafted;
                mtp_accepted += result.n_accepted;

                // The target always consumed and committed the seed token.
                try generated.append(allocator, next_tok);
                produced += 1;
                pos += 1;

                var i: u32 = 0;
                while (i < result.n_accepted) : (i += 1) {
                    const accepted = result.drafts[i];
                    if (accepted == eos_id) break :mtp_loop;
                    try generated.append(allocator, accepted);
                    produced += 1;
                    pos += 1;
                }
                next_tok = result.next_token;
            }
        }
    }
    if (!generated_with_mtp) {
        while (produced < max_new and pos < max_ctx) {
            if (next_tok == eos_id) break;
            try generated.append(allocator, next_tok);
            produced += 1;
            if (produced >= max_new or pos >= max_ctx) break;
            const fed = next_tok;
            next_tok = try fwd.decodeStep(fed, pos, true);
            pos += 1;
        }
    } else {
        const acceptance = if (mtp_drafted > 0)
            100.0 * @as(f64, @floatFromInt(mtp_accepted)) / @as(f64, @floatFromInt(mtp_drafted))
        else
            0.0;
        log.info("NextN/MTP: accepted {d}/{d} draft tokens ({d:.1}%)", .{ mtp_accepted, mtp_drafted, acceptance });
        if (comptime @hasDecl(@TypeOf(fwd.*), "mtpPerf")) {
            const perf = fwd.mtpPerf();
            log.info("NextN/MTP phases ({d} cycles): draft={d:.1} ms target={d:.1} ms restore={d:.1} ms catch-up={d:.1} ms", .{
                perf.cycles, perf.draft_ms, perf.target_ms, perf.restore_ms, perf.catchup_ms,
            });
            if (comptime @hasField(@TypeOf(perf), "lookup_cycles")) {
                if (perf.lookup_cycles + perf.lookup_vetoed > 0) log.info("NextN/MTP prompt lookup: {d} cycles, accepted {d}/{d} draft tokens, {d} proposals vetoed by the MTP head", .{
                    perf.lookup_cycles, perf.lookup_accepted, perf.lookup_drafted, perf.lookup_vetoed,
                });
            }
        }
    }
    const decode_ms = @as(f64, @floatFromInt(decode_timer.read())) / 1_000_000.0;
    const decode_tps = if (decode_ms > 0) @as(f64, @floatFromInt(produced)) / (decode_ms / 1000.0) else 0;
    const ms_per_token = if (produced > 0) decode_ms / @as(f64, @floatFromInt(produced)) else 0;
    log.info("Generated {d} tokens in {d:.1} ms — {d:.2} tok/s ({d:.2} ms/tok)", .{ produced, decode_ms, decode_tps, ms_per_token });

    if (config.debug) {
        log.debug("Generated tokens ({d}): {any}", .{
            generated.items.len, generated.items[0..@min(generated.items.len, 20)],
        });
    }

    // Detokenize → text.
    var text_buf: std.ArrayList(u8) = .empty;
    defer text_buf.deinit(allocator);
    for (generated.items) |tid| {
        var dec_buf: [256]u8 = undefined;
        const decoded = tokenizer.decodeToken(tid, &dec_buf);
        if (decoded.len > 0) {
            try text_buf.appendSlice(allocator, decoded);
        } else {
            try text_buf.appendSlice(allocator, "<?>");
        }
    }
    const template_kind = tokenizer.detectTemplateKind();
    if (use_chat_prompt and (template_kind == .inkling2 or template_kind == .atem)) {
        const normalized = try allocator.alloc(u8, text_buf.items.len);
        defer allocator.free(normalized);
        const text = try routes_mod.normalizeStructuredAssistantOutput(&tokenizer, text_buf.items, template_kind == .inkling2, normalized);
        log.info("Output ({d} tokens): {s}", .{ generated.items.len, text });
    } else {
        log.info("Output ({d} tokens): {s}", .{ generated.items.len, trimCliOutputText(text_buf.items, use_chat_prompt) });
    }
}

// ── Shared CUDA/ROCm HTTP/SSE serving ───────────────────────────────────────
//
// `zinc -m gemma.gguf` (no --prompt) → multi-tenant server: ONE GPU worker thread
// runs the continuous-batching loop (ServeEngine, src/server/cuda_serve.zig);
// each HTTP connection gets its own handler thread that tokenizes, enqueues, and
// SSE-streams its OWN tokens as the worker produces them. The serving path reuses
// the batched `decodeBatch` proven token-identical to N isolated single-sequence
// runs in increments 1+2; the production single-sequence prompt path is untouched.

/// A loaded accelerator model owns every object used by its worker. Heap
/// addresses stay stable while handler leases protect them from replacement.
const AcceleratorResources = struct {
    allocator: std.mem.Allocator,
    entry: *const accelerator_catalog.Entry,
    model: ?*loader_cuda_mod.Model = null,
    fwd: ?cuda_serve_mod.Forward = null,
    tokenizer: ?*tokenizer_mod.Tokenizer = null,
    engine: ?*cuda_serve_mod.ServeEngine = null,
    debug_ids: bool,
    slot_ctx: u32,

    fn load(allocator: std.mem.Allocator, device: *cuda_device_mod.CudaDevice, entry: *const accelerator_catalog.Entry, config: Config, max_ctx: u32) !*AcceleratorResources {
        const self = try allocator.create(AcceleratorResources);
        self.* = .{ .allocator = allocator, .entry = entry, .debug_ids = envIsOn("ZINC_SERVE_DEBUG_IDS"), .slot_ctx = max_ctx };
        errdefer self.destroy(device);
        const model = try allocator.create(loader_cuda_mod.Model);
        model.* = loader_cuda_mod.Model.loadWithRocmBudget(allocator, device.ctx, entry.path, nativeRocmBudget(device)) catch |err| {
            allocator.destroy(model);
            return err;
        };
        self.model = model;
        // `max_ctx` is one slot's context, fitted to the card here when it is
        // the model's default; Qwen4's slots have a budget instead.
        const kv_cache = host_io.getenv("ZINC_KV_CACHE");
        const inspection = loader_cuda_mod.inspectModel(entry.path, allocator, nativeRocmBudget(device)) catch |err| {
            log.err("Failed to inspect {s}: {s}", .{ entry.path, @errorName(err) });
            return err;
        };
        var plan = plan: {
            // Muse Glimmer's packed engine fits its context to what its weights
            // leave, which its slots share if they need more.
            if (try packedGlimmer(allocator, model, config.context_length, cudaServeSlotCount(config.max_parallel, false))) |fwd| if (comptime gpu.is_rocm) {
                self.fwd = .{ .glimmer = fwd };
                break :plan ServePlan{ .slots = fwd.slots, .context = fwd.max_ctx };
            };
            const context = ordinaryContext(config, model.config, max_ctx, model.placement.host_embeddings);
            break :plan fittedServePlan(config, model.config, inspection.weights_bytes, model.placement, context, kv_cache, device.totalMemory(), inspection.inkling) catch |err| switch (err) {
                error.ContextDoesNotFit => return err,
                else => |e| {
                    logServePlanError(e, config, model.config, kv_cache);
                    return e;
                },
            };
        };
        // Qwen4's defaults are fitted here, its weights being resident; `-c`
        // and `--parallel` are taken as asked.
        if (qwen4SlotDefaults(config, plan)) {
            plan = fitLoadedQwen4Slots(config, plan, model.config, kv_cache, .{ freeBesideQwen4(model, device, 1), freeBesideQwen4(model, device, plan.slots) }, device.totalMemory(), host_memory.available());
        } else if (config.context_length == null and plan.kv == null) {
            plan.context = fitLoadedQwen4Context(model.config, plan.context, kv_cache, freeBesideQwen4(model, device, 1), device.totalMemory(), host_memory.available());
            plan.context = fitLoadedContext(model.config, inspection.inkling, model.placement.host_embeddings, plan.slots, plan.context, max_ctx, kv_cache, device.loadedCard());
        }
        const slot_ctx = plan.context;
        self.slot_ctx = slot_ctx;
        // The Q8 cache serves one slot, except Qwen4's. ForwardCuda.initKv and
        // ForwardGemma.initKv take this format from the plan, and the
        // manager's budget (validate) resolves it from the same plan too.
        const kv = planKvFormat(plan, model.config, inspection.weights_bytes, model.placement.host_embeddings, kv_cache, device.totalMemory()) catch return error.UnsupportedKvCacheConfiguration;
        checkKvSlots(kv, plan.slots, model.config.architecture == .qwen4) catch |err| {
            log.err("the Q8 KV cache serves one request slot; pass --parallel 1", .{});
            return err;
        };
        if (self.fwd != null) {
            // Muse Glimmer's packed engine
        } else if (gpu.is_rocm and model.config.architecture == .inkling2_loop) {
            const fwd = try allocator.create(forward_inkling_mod.ForwardInkling);
            fwd.* = forward_inkling_mod.ForwardInkling.init(allocator, model, slot_ctx) catch |err| {
                allocator.destroy(fwd);
                return err;
            };
            self.fwd = .{ .inkling = fwd };
        } else if (model.config.architecture == .gemma or model.config.architecture == .muse_glimmer) {
            const fwd = try allocator.create(forward_cuda_gemma_mod.ForwardGemma);
            fwd.* = forward_cuda_gemma_mod.ForwardGemma.initKv(allocator, model, slot_ctx, kv) catch |err| {
                allocator.destroy(fwd);
                return err;
            };
            self.fwd = .{ .gemma = fwd };
        } else {
            const fwd = try allocator.create(forward_cuda_mod.ForwardCuda);
            fwd.* = forward_cuda_mod.ForwardCuda.initSlots(allocator, model, slot_ctx, kv, plan.slots) catch |err| {
                allocator.destroy(fwd);
                return err;
            };
            self.fwd = .{ .qwen = fwd };
        }
        const tokenizer = try allocator.create(tokenizer_mod.Tokenizer);
        tokenizer.* = tokenizer_mod.Tokenizer.initFromGGUF(&model.gguf_file, allocator) catch |err| {
            allocator.destroy(tokenizer);
            return err;
        };
        self.tokenizer = tokenizer;
        var eos = tokenizer.eosId();
        if (host_io.getenv("ZINC_SCHED_EOS")) |v| eos = std.fmt.parseInt(u32, std.mem.trim(u8, v, " \n\r\t"), 10) catch eos;
        const eot = if (self.debug_ids) null else if (tool_format_mod.forTokenizer(tokenizer).native_gemma) tokenizer.token_to_id.get("<|tool_response>") else if (tokenizer.detectTemplateKind() == .atem) tokenizer.eot_id else null;
        const nslots = plan.slots;
        if (self.fwd.? == .glimmer or (qwen4SlotDefaults(config, plan) and !config.max_parallel_explicit)) {
            log.info("{d} request slot{s} of {d} tokens; pass --parallel or -c to choose", .{ nslots, if (nslots == 1) "" else "s", slot_ctx });
        } else if (model.config.architecture == .qwen4 and nslots == 1 and !config.max_parallel_explicit)
            log.info("Qwen4 serves one request slot; pass --parallel 2 to {d} to decode requests together", .{kv_storage_mod.qwen4_max_slots})
        else if (longQ8SingleSlot(config, model.config, model.placement.host_embeddings, max_ctx) or gemmaDefaultSingleSlot(config, model.config, model.placement.host_embeddings, max_ctx))
            log.info("{s} serves one request slot at {d} tokens; pass --parallel 2 or more to decode requests together, with shorter F32 contexts", .{ @tagName(model.config.architecture), plan.context })
        else if (longDefaultSingleSlot(config, model.config, model.placement.host_embeddings, max_ctx))
            log.info("{s} serves one request slot at {d} tokens; pass --parallel 2 or more for slots of {d} tokens each, or -c to choose", .{ @tagName(model.config.architecture), plan.context, native_fallback_context })
        else if (nslots == 1 and config.max_parallel != 1)
            log.warn("{s} serving uses one request slot, ignoring --parallel {d}", .{ @tagName(model.config.architecture), config.max_parallel });
        if (entry.managed) suggestCompanions(entry.id, model);
        const engine = try allocator.create(cuda_serve_mod.ServeEngine);
        engine.* = cuda_serve_mod.ServeEngine.init(allocator, self.fwd.?, nslots, slot_ctx, eos, eot) catch |err| {
            allocator.destroy(engine);
            return err;
        };
        engine.reserveRuntimeScratch() catch |err| {
            engine.deinit();
            allocator.destroy(engine);
            return err;
        };
        self.engine = engine;
        try engine.start();
        return self;
    }

    fn destroy(self: *AcceleratorResources, device: *cuda_device_mod.CudaDevice) void {
        // CUDA contexts are thread-local. The existing memory query selects this
        // retained context before releasing buffers from a handler thread.
        _ = device.freeMemory();
        if (self.engine) |engine| {
            engine.shutdown();
            engine.deinit();
            self.allocator.destroy(engine);
        }
        if (self.tokenizer) |tokenizer| {
            tokenizer.deinit();
            self.allocator.destroy(tokenizer);
        }
        if (self.fwd) |fwd| switch (fwd) {
            .gemma => |ptr| {
                ptr.deinit();
                self.allocator.destroy(ptr);
            },
            .qwen => |ptr| {
                ptr.deinit();
                self.allocator.destroy(ptr);
            },
            .inkling => |ptr| if (comptime gpu.is_rocm) {
                ptr.deinit();
                self.allocator.destroy(ptr);
            } else unreachable,
            .glimmer => |ptr| if (comptime gpu.is_rocm) ptr.deinit() else unreachable,
        };
        if (self.model) |model| {
            model.deinit();
            self.allocator.destroy(model);
        }
        self.allocator.destroy(self);
    }
};

/// Muse Glimmer 1.5's engine with packed weights, unless ZINC_GLIMMER_PACKED=0
/// or the model's file has a shape it does not run, as 1.0's has. `context` is
/// `-c`; without it the engine takes what fits the card.
fn packedGlimmer(allocator: std.mem.Allocator, model: *loader_cuda_mod.Model, context: ?u32, slots: u32) !?(if (gpu.is_rocm) *forward_glimmer_mod.ForwardGlimmer else noreturn) {
    if (comptime !gpu.is_rocm) return null;
    if (!loader_cuda_mod.packsGlimmer(model.config)) return null;
    return forward_glimmer_mod.ForwardGlimmer.init(allocator, model, context, slots) catch |err| {
        if (err != error.UnsupportedGlimmer) return err;
        log.info("Muse Glimmer 1.5's own engine does not run this file; using the ordinary one, which is slower", .{});
        try model.uploadMatrices();
        return null;
    };
}

/// `context` for a model that no engine of its own runs. Muse Glimmer's default is
/// for the packed one: the ordinary engine starts with the longest context
/// measured on it, on a 16 GB card with Q8 K/V.
fn ordinaryContext(config: Config, cfg: @import("model/config.zig").ModelConfig, context: u32, small_card: bool) u32 {
    if (cfg.architecture != .muse_glimmer or config.context_length != null) return context;
    return @min(context, @as(u32, if (small_card) 114688 else 131072));
}

const AcceleratorManager = struct {
    allocator: std.mem.Allocator,
    device: *cuda_device_mod.CudaDevice,
    config: Config,
    max_ctx: u32,
    inventory: accelerator_catalog.Inventory,
    current: ?*AcceleratorResources = null,
    /// UNIX seconds when the server started, for `/health` uptime. No default:
    /// the one constructor (runCudaServe) must set it.
    started_at: i64,
    /// Every generation holds a shared lease until its channel has drained.
    /// Exclusive lifecycle operations therefore never release in-use weights.
    lifecycle: host_io.RwLock = .{},

    fn deinit(self: *AcceleratorManager) void {
        if (self.current) |current| current.destroy(self.device);
        self.inventory.deinit();
    }

    fn capability(self: *const AcceleratorManager) cuda_serve_mod.MtpCapability {
        return if (self.current) |current| current.engine.?.mtpCapability() else .{ .unavailable_reason = "No model is loaded." };
    }

    pub fn unload(self: *AcceleratorManager) void {
        if (self.current) |current| current.destroy(self.device);
        self.current = null;
    }

    /// Metadata-only validation runs before replacement releases a working
    /// model. Allocation and inference retain their own rollback handling.
    pub fn validate(self: *AcceleratorManager, entry: *const accelerator_catalog.Entry) !void {
        const inspection = loader_cuda_mod.inspectModel(entry.path, self.allocator, nativeRocmBudget(self.device)) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => return error.InvalidModel,
        };
        const cfg = inspection.config;
        // The same table refuses `zinc model pull` of models this build cannot run.
        if (!catalog_mod.backendLoadsArchitecture(managed_mod.catalog_backend, cfg.architecture)) return error.UnsupportedModelArchitecture;
        // The plan and format AcceleratorResources.load resolves, so the budget matches the load.
        const kv_cache = host_io.getenv("ZINC_KV_CACHE");
        const plan: ServePlan = if (loader_cuda_mod.packsGlimmer(cfg)) .{ .slots = 1, .context = native_fallback_context } else fittedServePlan(self.config, cfg, inspection.weights_bytes, inspection.placement, ordinaryContext(self.config, cfg, self.slotContext(entry), inspection.placement.host_embeddings), kv_cache, self.device.totalMemory(), inspection.inkling) catch |err| switch (err) {
            error.ContextDoesNotFit => return error.ModelDoesNotFit,
            else => |e| {
                logServePlanError(e, self.config, cfg, kv_cache);
                return error.UnsupportedKvCacheConfiguration;
            },
        };
        const format = planKvFormat(plan, cfg, inspection.weights_bytes, inspection.placement.host_embeddings, kv_cache, self.device.totalMemory()) catch return error.UnsupportedKvCacheConfiguration;
        if (format == .q8 and (!gpu.is_rocm or !native_memory_estimate.readsQ8(cfg.architecture, self.device.totalMemory()))) return error.UnsupportedKvCacheConfiguration;
        checkKvSlots(format, plan.slots, cfg.architecture == .qwen4) catch |err| return err;
        const estimate = native_memory_estimate.estimate(cfg, inspection.weights_bytes, plan.context, plan.slots, format, inspection.placement.host_embeddings) catch return error.InvalidModel;
        try validateAcceleratorMemoryBudget(estimate, self.device.totalMemory());
    }

    pub fn load(self: *AcceleratorManager, entry: *const accelerator_catalog.Entry) !*AcceleratorResources {
        return AcceleratorResources.load(self.allocator, self.device, entry, self.config, self.slotContext(entry));
    }

    fn slotContext(self: *const AcceleratorManager, entry: *const accelerator_catalog.Entry) u32 {
        return self.config.context_length orelse entry.preferred_context_length orelse self.max_ctx;
    }

    fn activate(self: *AcceleratorManager, entry: *const accelerator_catalog.Entry) !void {
        return model_replacement.activate(self, entry);
    }
};

fn validateAcceleratorMemoryBudget(estimate: @import("gpu/native_memory_estimate.zig").Estimate, total_bytes: u64) !void {
    // Tensor payloads are an exact lower bound; reject impossible uploads before
    // evicting the resident model. KV/runtime estimates are advisory, as in
    // --check: Gemma's metadata maxima can combine different layer geometries
    // and exceed the card even when its actual allocations fit. The loader
    // remains authoritative and replacement restores the old model on failure.
    if (estimate.weights_bytes > total_bytes) return error.ModelDoesNotFit;
}

test "native replacement permits a conservative Gemma estimate while rejecting impossible weights" {
    var cfg = std.mem.zeroes(@import("model/config.zig").ModelConfig);
    cfg.architecture = .gemma;
    cfg.n_layers = 60;
    cfg.n_kv_heads = 16;
    cfg.head_dim = 512;
    const budget = 32 * 1024 * 1024 * 1024;
    const estimate = try @import("gpu/native_memory_estimate.zig").estimate(cfg, 18_307_897_584, 4096, 1, .f32, false);
    try std.testing.expect(estimate.estimated_total_bytes > budget);
    try validateAcceleratorMemoryBudget(estimate, budget);
    var impossible = estimate;
    impossible.weights_bytes = budget + 1;
    try std.testing.expectError(error.ModelDoesNotFit, validateAcceleratorMemoryBudget(impossible, budget));
}

/// Per-connection context contains only stable manager state. A handler obtains
/// its current model pointers after acquiring a lifecycle lease.
const ServeConnCtx = struct {
    manager: *AcceleratorManager,
    conn: http_mod.Connection,
    allocator: std.mem.Allocator,
};

const ServeGenerateCtx = struct {
    engine: *cuda_serve_mod.ServeEngine,
    tokenizer: *tokenizer_mod.Tokenizer,
    allocator: std.mem.Allocator,
    debug_ids: bool,
    /// The operator's `-n`: the limit of requests that set none.
    default_max: ?u32,
    slot_ctx: u32,
    /// Model path for /v1/models endpoint (borrows config.model_path, lifetime spans server).
    model_path: ?[]const u8,
    /// Why the request's `model` does not name the active model, if it does not.
    /// Reported only after the body validates, as the Vulkan server orders it.
    model_error: ?[]const u8,
};

/// Context a ROCm/CUDA run starts from without `-c`: the catalog's ROCm
/// default for models qualified with one (catalog.nativeDefaultContext), else
/// `native_fallback_context`. fitDefaultContext then fits it to the card.
/// `small_card`: a 16 GB RDNA4 board, where a model with a context tested on
/// one starts from that.
fn nativeDefaultContextFor(model_id: ?[]const u8, model_path: []const u8, small_card: bool) u32 {
    const entry = catalog_mod.findForLoadedModel(model_id, model_path, "") orelse return native_fallback_context;
    if (small_card and entry.rocm_16gb_context_length != null) {
        const file_bytes = if (std.Io.Dir.cwd().statFile(host_io.io, model_path, .{})) |stat| stat.size else |_| 0;
        if (catalog_mod.rocm16GbFileContext(entry.*, file_bytes)) |context| return context;
    }
    return catalog_mod.nativeDefaultContext(entry.*, managed_mod.catalog_backend) orelse native_fallback_context;
}

/// Context per slot of a native model without a default of its own, and of
/// one whose default does not fit the card even at 4,096 tokens.
const native_fallback_context: u32 = 2048;

/// Whether the context picks the KV format (kv_storage.Format.resolve): on
/// ROCm, for a model whose forward reads the Q8 cache, serving one slot or
/// Qwen4's slots. The hybrids' Q8 cache serves one slot, so their request
/// slots keep F32 at any context. For Muse Glimmer the card decides as well
/// (native_memory_estimate.resolveFormat).
fn autoQ8(cfg: @import("model/config.zig").ModelConfig, slots: u32) bool {
    return gpu.is_rocm and (kv_storage_mod.rocmQ8Architecture(cfg.architecture) or cfg.architecture == .muse_glimmer) and (slots == 1 or cfg.architecture == .qwen4);
}

/// The context `slots` slots of a native model get without `-c`: `ceiling`,
/// the model's default, lowered in 4,096-token steps until their planned
/// memory fits `device_bytes` (native_memory_estimate.fitContext), else
/// `native_fallback_context`. Other backends, forwards whose memory is not
/// modelled, and ceilings of 4,096 tokens or less keep `ceiling`. Gemma 4
/// 26B-A4B's default keeps F32 K/V, the largest context its F32 cache fits,
/// so its default output is the F32 path's. Gemma 4 31B's takes Q8 past
/// 131,072 tokens where F32 cannot fit, as a `-c` does
/// (native_memory_estimate.resolveFormat): its F32 cache holds 69,632 tokens
/// on a 32 GB card, its Q8 cache 253,952.
fn fitDefaultContext(cfg: @import("model/config.zig").ModelConfig, weights_bytes: u64, host_embeddings: bool, ceiling: u32, slots: u32, kv_cache: ?[]const u8, device_bytes: u64, inkling: ?inkling_model.Layout) u32 {
    if (!gpu.is_rocm or ceiling <= native_memory_estimate.fit_granule) return ceiling;
    const context = if (inkling) |layout| inklingContext: {
        // Never below the size tested on every card, 16 GB ones included. A
        // fit is a multiple of fit_granule, so it is the floor or more; with
        // none the floor is kept, and said so.
        const floor = @min(ceiling, inkling_model.default_context_length);
        const fit = native_memory_estimate.fitInklingContext(layout, weights_bytes, ceiling, device_bytes) catch return ceiling;
        break :inklingContext fit orelse {
            log.info("This card's {d} MiB plans less than {d} context tokens beside the weights; keeping at least the {d} tested on 16 GB cards, pass -c to choose", .{ device_bytes / (1024 * 1024), native_memory_estimate.fit_granule, floor });
            return floor;
        };
    } else hybridContext: {
        if (!native_memory_estimate.scratchModelled(cfg)) return ceiling;
        const auto_q8 = autoQ8(cfg, slots) and (cfg.architecture != .gemma or cfg.n_experts == 0);
        const fit = native_memory_estimate.fitContext(cfg, weights_bytes, ceiling, slots, host_embeddings, kv_cache, auto_q8, device_bytes) catch return ceiling;
        break :hybridContext if (fit) |f| f.context else @min(native_fallback_context, ceiling);
    };
    if (context != ceiling) log.info("{d} context tokens per slot fit this card's {d} MiB ({d} by default); pass -c to choose", .{ context, device_bytes / (1024 * 1024), ceiling });
    return context;
}

/// The block drafter that would draft for the managed model `id` but is not
/// installed, as when an earlier version pulled the model. Nothing where none
/// can run: Qwen4's needs its experts on the card or the expert cache, Muse
/// Glimmer's the packed engine.
fn missingBlockDrafter(id: []const u8, cfg: @import("model/config.zig").ModelConfig, placement: native_memory_estimate.RocmWeightPlacement) ?catalog_mod.DownloadArtifact {
    const drafts = if (cfg.architecture == .muse_glimmer)
        gpu.is_rocm and loader_cuda_mod.packsGlimmer(cfg)
    else
        !placement.host_embeddings and (placement.host_expert_start == null or placement.expert_cache_bytes > 0);
    if (!drafts) return null;
    return (catalog_mod.find(id) orelse return null).block_drafter;
}

/// Say how to get the block drafter and the picture encoder that `model` was
/// installed without. Both run on ROCm only.
fn suggestCompanions(id: []const u8, model: *const loader_cuda_mod.Model) void {
    if (!gpu.is_rocm) return;
    const drafter = if (model.drafter_path != null or host_io.getenv("ZINC_DFLASH") != null) null else missingBlockDrafter(id, model.config, model.placement);
    const entry = catalog_mod.find(id) orelse return;
    const encoder = if (model.vision_path != null or host_io.getenv("ZINC_VISION_FILE") != null or !loader_cuda_mod.readsPictures(model.config)) null else entry.vision;
    if (drafter == null and encoder == null) return;
    // A pull would replace an earlier file rather than add to it, as warnIfOutdated says.
    if (managed_mod.isOutdated(id, model.allocator)) return;
    if (drafter) |file| log.info("{s} is installed without its block drafter, which speeds up replies; `zinc model pull {s}` adds it ({d} MB)", .{ id, id, file.size_bytes / 1_000_000 });
    if (encoder) |file| log.info("{s} is installed without its picture encoder, so it reads text only; `zinc model pull {s}` adds it ({d} MB)", .{ id, id, file.size_bytes / 1_000_000 });
}

test "a managed model without its block drafter gets a hint where one can draft" {
    const id = "qwen4-35b-a3b-q4k-m";
    var cfg = std.mem.zeroes(@import("model/config.zig").ModelConfig);
    cfg.architecture = .qwen4;
    try std.testing.expectEqualStrings(catalog_mod.find(id).?.block_drafter.?.url, missingBlockDrafter(id, cfg, .{}).?.url);
    // On a 16 GB card it drafts beside the expert cache, but not where whole
    // layers of experts are read from host memory.
    try std.testing.expect(missingBlockDrafter(id, cfg, .{ .host_expert_start = 0, .expert_cache_bytes = 1 << 30 }) != null);
    try std.testing.expect(missingBlockDrafter(id, cfg, .{ .host_expert_start = 20 }) == null);
    try std.testing.expect(missingBlockDrafter(id, cfg, .{ .host_embeddings = true }) == null);
    // Models without one, and files that are not in the catalog.
    try std.testing.expect(missingBlockDrafter("qwen38-27b-q4k-m", cfg, .{}) == null);
    try std.testing.expect(missingBlockDrafter("my-model", cfg, .{}) == null);
    // Muse Glimmer's packed engine drafts on a 16 GB card too.
    cfg.architecture = .muse_glimmer;
    try std.testing.expectEqual(gpu.is_rocm, missingBlockDrafter("muse-glimmer-30b-q4k-m", cfg, .{ .host_embeddings = true }) != null);
}

/// The device memory left for the state of a loaded Qwen4: its expert cache and
/// its block drafter, for `slots` request slots, still take theirs.
fn freeBesideQwen4(model: *const loader_cuda_mod.Model, device: *const cuda_device_mod.CudaDevice, slots: u32) u64 {
    const drafter: u64 = if (model.drafter_path != null) native_memory_estimate.qwen4DrafterBytes(slots) else 0;
    return device.freeMemory() -| model.placement.expert_cache_bytes -| drafter;
}

/// Qwen4's default context once its weights are resident: `ceiling`, lowered
/// until its state fits `free_bytes`, the device memory left, and
/// `host_available`, the system's
/// (native_memory_estimate.fitDefaultQwen4Context), else
/// `native_fallback_context`. fitDefaultContext does not size Qwen4. Its
/// default fits an idle 32 GB card in a host with 14 GiB available, so this
/// lowers it only where there is less. Other models keep `ceiling`.
fn fitLoadedQwen4Context(cfg: @import("model/config.zig").ModelConfig, ceiling: u32, kv_cache: ?[]const u8, free_bytes: u64, device_bytes: u64, host_available: ?u64) u32 {
    if (!gpu.is_rocm or cfg.architecture != .qwen4 or ceiling <= native_memory_estimate.fit_granule) return ceiling;
    const free_mib = free_bytes / (1024 * 1024);
    const fit = native_memory_estimate.fitDefaultQwen4Context(cfg, ceiling, kv_cache, free_bytes, device_bytes, host_available) catch return ceiling;
    const context = fit orelse {
        log.warn("The {d} MiB free beside the weights plan less than {d} context tokens; trying {d}, pass -c to choose", .{ free_mib, native_memory_estimate.fit_granule, native_fallback_context });
        return native_fallback_context;
    };
    if (context != ceiling) log.info("{d} context tokens fit the {d} MiB free beside the weights and the {d} MiB of system memory available ({d} by default); pass -c to choose", .{ context, free_mib, (host_available orelse 0) / (1024 * 1024), ceiling });
    return context;
}

/// Whether `plan` has request slots of Qwen4 that share their memory
/// (placedServePlan) and whose number or context is a default. Only Qwen4's
/// slot plans carry a KV format.
fn qwen4SlotDefaults(config: Config, plan: ServePlan) bool {
    const kv = plan.kv orelse return false;
    return plan.slots > 1 and qwen4SlotsShare(kv) and !(config.max_parallel_explicit and config.context_length != null);
}

/// The defaults of Qwen4's request slots once its weights are resident. Each has
/// the context that one slot would get. Without `--parallel` there are as many
/// as `plan` has where they fit (native_memory_estimate.qwen4SlotsFit), else
/// that one. With it there are as many as asked, and their context is not
/// lowered below `qwen4_shared_slot_context`. `free_bytes` is the device memory
/// left beside one slot's drafter and beside theirs; for the other arguments
/// see fitLoadedQwen4Context.
fn fitLoadedQwen4Slots(config: Config, plan: ServePlan, cfg: @import("model/config.zig").ModelConfig, kv_cache: ?[]const u8, free_bytes: [2]u64, device_bytes: u64, host_available: ?u64) ServePlan {
    if (config.max_parallel_explicit) {
        const fit = (native_memory_estimate.fitDefaultQwen4Context(cfg, plan.context, kv_cache, free_bytes[0], device_bytes, host_available) catch plan.context) orelse 0;
        const context = @max(fit, @min(plan.context, kv_storage_mod.qwen4_shared_slot_context));
        if (context != plan.context) log.info("{d} context tokens a request slot for the {d} MiB of system memory available ({d} by default); pass -c to choose", .{ context, (host_available orelse 0) / (1024 * 1024), plan.context });
        return .{ .slots = plan.slots, .context = context, .kv = plan.kv };
    }
    const context = config.context_length orelse fitLoadedQwen4Context(cfg, plan.context, kv_cache, free_bytes[0], device_bytes, host_available);
    if (context > kv_storage_mod.f32_max_context and (native_memory_estimate.qwen4SlotsFit(cfg, context, plan.slots, free_bytes[1], host_available) catch false))
        return .{ .slots = plan.slots, .context = context, .kv = plan.kv };
    return .{ .slots = 1, .context = context };
}

/// The default context of a model whose weights leave little of the card, once
/// they are resident: `planned` (fitDefaultContext, from the card's size alone),
/// raised up to `ceiling`, the model's default, to what fits `card`. An RX 9070
/// XT with a text console runs Inkling at 24,576 tokens where the plan keeps
/// 4,096, and Qwen 3.8 27B at 11,264 instead of 2,048. A drafter's memory is not
/// planned, so `planned` stays with one.
fn fitLoadedContext(cfg: @import("model/config.zig").ModelConfig, inkling: ?inkling_model.Layout, host_embeddings: bool, slots: u32, planned: u32, ceiling: u32, kv_cache: ?[]const u8, card: @import("cuda/loaded_card.zig").LoadedCard) u32 {
    if (!gpu.is_rocm or planned >= ceiling) return planned;
    const context = if (inkling) |layout| inklingContext: {
        if (host_io.getenv("ZINC_INKLING_DRAFT_MODEL") != null) return planned;
        break :inklingContext native_memory_estimate.fitLoadedInklingContext(layout, planned, ceiling, card.unused);
    } else if (host_embeddings and slots == 1 and kv_storage_mod.isHybrid(cfg.architecture))
        native_memory_estimate.fitLoadedHybridContext(cfg, planned, ceiling, kv_cache, card) catch return planned
    else
        return planned;
    if (context != planned) log.info("Context raised from {d} to {d} tokens: the weights leave {d} MiB of the card; pass -c to choose", .{ planned, context, card.unused / (1024 * 1024) });
    return context;
}

/// Native backends that check a planned context against the card's memory
/// before they allocate it. On Level Zero nothing below would refuse one: xe
/// evicts other buffers, the desktop's too, to make room for the next.
const checks_card_memory = gpu.is_rocm or gpu.is_level_zero;

/// What an explicit `-c` plans on the card (explicitContextVerdict).
const ContextVerdict = union(enum) {
    /// The estimate and the usual headroom fit, or nothing is modelled.
    fits,
    /// The exact part fits but the estimate leaves less than the headroom:
    /// `-c` is the operator's, so it runs with a warning.
    tight: u64,
    /// The exact part (resident weights, KV caches, recurrent state) exceeds
    /// the card: refused, naming the largest context these slots hold
    /// (`fit`), else what one slot holds (`single`).
    refused: struct { exact: u64, format: kv_storage_mod.Format, fit: ?u32, single: ?u32 },
};

/// Check an explicit `-c` against the card (checkExplicitContext logs it).
/// Refused when its exact part, the resident weights, KV cache and recurrent
/// state, exceeds the whole card; one whose estimated scratch and reserve
/// only leave less than the usual headroom is tight, since those are
/// estimates and `-c` is the operator's (the 16 GB path's tested 2,048
/// tokens among them).
fn explicitContextVerdict(cfg: @import("model/config.zig").ModelConfig, weights_bytes: u64, host_embeddings: bool, context: u32, slots: u32, kv_cache: ?[]const u8, device_bytes: u64) ContextVerdict {
    if (!checks_card_memory or !native_memory_estimate.scratchModelled(cfg)) return .fits;
    const format = native_memory_estimate.resolveFormat(cfg, weights_bytes, context, kv_cache, autoQ8(cfg, slots), host_embeddings, device_bytes) catch return .fits;
    const planned = native_memory_estimate.estimate(cfg, weights_bytes, context, slots, format, host_embeddings) catch return .fits;
    if (planned.estimated_total_bytes +| native_memory_estimate.fit_headroom_bytes <= device_bytes) return .fits;
    const exact = planned.weights_bytes +| planned.kv_bytes +| planned.recurrent_bytes;
    if (exact <= device_bytes) return .{ .tight = planned.estimated_total_bytes };
    const ceiling = @min(context, cfg.context_length);
    const fit = native_memory_estimate.fitContext(cfg, weights_bytes, ceiling, slots, host_embeddings, kv_cache, autoQ8(cfg, slots), device_bytes) catch null;
    // Where no context fits the slots, name what one slot holds.
    const single = if (fit == null and slots > 1) native_memory_estimate.fitContext(cfg, weights_bytes, ceiling, 1, host_embeddings, kv_cache, autoQ8(cfg, 1), device_bytes) catch null else null;
    return .{ .refused = .{ .exact = exact, .format = format, .fit = if (fit) |f| f.context else null, .single = if (single) |f| f.context else null } };
}

/// Refuse an explicit `-c` that cannot fit the card, naming what does, and
/// warn when it leaves less than the usual headroom (explicitContextVerdict).
/// Inkling 2 Mini (`inkling`) follows the same rule with its own estimate
/// (native_memory_estimate.checkInklingContext).
fn checkExplicitContext(cfg: @import("model/config.zig").ModelConfig, weights_bytes: u64, host_embeddings: bool, context: u32, slots: u32, kv_cache: ?[]const u8, device_bytes: u64, inkling: ?inkling_model.Layout) error{ContextDoesNotFit}!void {
    if (!checks_card_memory) return;
    if (inkling) |layout| return checkExplicitInklingContext(layout, weights_bytes, context, device_bytes);
    const mib = 1024 * 1024;
    switch (explicitContextVerdict(cfg, weights_bytes, host_embeddings, context, slots, kv_cache, device_bytes)) {
        .fits => return,
        .tight => |planned| {
            log.warn("-c {d} plans {d} MiB of this card's {d} MiB, leaving less than the usual {d} MiB free", .{ context, planned / mib, device_bytes / mib, native_memory_estimate.fit_headroom_bytes / mib });
            return;
        },
        .refused => |r| {
            if (r.fit) |f|
                log.err("-c {d} needs {d} MiB for weights and its {s} KV cache, more than this card's {d} MiB; pass -c {d} or less", .{ context, r.exact / mib, @tagName(r.format), device_bytes / mib, f })
            else if (r.single) |f|
                log.err("-c {d} needs {d} MiB for weights and {d} slots' {s} KV caches, more than this card's {d} MiB; with --parallel 1, pass -c {d} or less", .{ context, r.exact / mib, slots, @tagName(r.format), device_bytes / mib, f })
            else
                log.err("-c {d} needs {d} MiB for weights and its {s} KV cache, more than this card's {d} MiB; not even {d} tokens fit", .{ context, r.exact / mib, @tagName(r.format), device_bytes / mib, native_memory_estimate.fit_granule });
            return error.ContextDoesNotFit;
        },
    }
}

fn checkExplicitInklingContext(layout: inkling_model.Layout, weights_bytes: u64, context: u32, device_bytes: u64) error{ContextDoesNotFit}!void {
    const mib = 1024 * 1024;
    switch (native_memory_estimate.checkInklingContext(layout, weights_bytes, context, device_bytes) catch return) {
        .fits => {},
        .short_headroom => |planned| log.warn("-c {d} plans {d} MiB of this card's {d} MiB, leaving less than the usual {d} MiB free", .{ context, planned.estimated_total_bytes / mib, device_bytes / mib, native_memory_estimate.fit_headroom_bytes / mib }),
        .refused => |refused| {
            const exact = refused.planned.weights_bytes +| refused.planned.kv_bytes;
            if (refused.fit) |fit|
                log.err("-c {d} needs {d} MiB for weights and its F16 caches, more than this card's {d} MiB; pass -c {d} or less", .{ context, exact / mib, device_bytes / mib, fit })
            else
                log.err("-c {d} needs {d} MiB for weights and its F16 caches, more than this card's {d} MiB; not even {d} tokens fit", .{ context, exact / mib, device_bytes / mib, native_memory_estimate.fit_granule });
            return error.ContextDoesNotFit;
        },
    }
}

fn cudaServeSlotCount(requested: u32, single_sequence: bool) u32 {
    const clamped = std.math.clamp(requested, 1, 64);
    return if (single_sequence) 1 else clamped;
}

/// The Q8 KV cache serves one request slot, except for an architecture whose
/// slots take it (`q8_slots`: Qwen4, see nativeServePlan).
fn checkKvSlots(format: @import("compute/kv_storage.zig").Format, nslots: u32, q8_slots: bool) error{UnsupportedKvCacheConfiguration}!void {
    if (format == .q8 and nslots != 1 and !q8_slots) return error.UnsupportedKvCacheConfiguration;
}

// The catalog returns a static profile name after matching the temporary architecture string.
fn nativeGpuProfile(device: *const cuda_device_mod.CudaDevice, arch_buf: *[64]u8) []const u8 {
    return if (comptime gpu.is_rocm)
        catalog_mod.profileForRocm(device.arch(arch_buf), device.totalMemory())
    else if (comptime gpu.is_level_zero)
        // No catalog entry is qualified on the Level Zero bring-up yet.
        "intel-level-zero"
    else
        catalog_mod.profileForCuda();
}

/// What a card of `total` bytes has for a model when no other program uses it.
/// The memory free now would rule out a model because another one is loaded.
/// HIP and hipBLAS hold 272 MiB of an idle R9700.
fn nativeModelBudget(total: u64) u64 {
    return total -| 272 * 1024 * 1024;
}

test "a managed model is judged by the card, not by the memory free now" {
    try std.testing.expectEqual(@as(u64, 33_923_530_752), nativeModelBudget(34_208_743_424)); // free on an idle R9700
    // Every board that counts as one of 16 GB holds the reduced-memory path.
    try std.testing.expect(nativeModelBudget(catalog_mod.rocm_16gb_board_min_bytes) >= catalog_mod.rocm_16gb_required_free_bytes);
    try std.testing.expectEqual(@as(u64, 0), nativeModelBudget(0));
}

fn nativeRocmBudget(device: *const cuda_device_mod.CudaDevice) u64 {
    if (comptime !gpu.is_rocm) return 0;
    // Placement must agree before and after unloading the current model during a switch.
    const budget = device.totalMemory();
    var arch_buf: [64]u8 = undefined;
    const profile = nativeGpuProfile(device, &arch_buf);
    return if (budget >= catalog_mod.rocm_16gb_board_min_bytes and std.mem.eql(u8, profile, "amd-rdna4-16gb")) budget else 0;
}

/// Architectures that serve one request slot whatever `--parallel` says.
/// Qwen4 is one of them unless nativeServePlan grants it slots.
fn acceleratorSingleSlot(cfg: @import("model/config.zig").ModelConfig, reduced_memory: bool) bool {
    return reduced_memory or (cfg.architecture == .gemma and cfg.n_experts > 0) or cfg.architecture == .inkling2_loop or
        cfg.architecture == .qwen4;
}

/// What a native server allocates: request slots, each slot's context, and
/// the KV cache format when the plan decides it (Qwen4's slots); null
/// resolves it from ZINC_KV_CACHE and the context as before (planKvFormat).
const ServePlan = struct { slots: u32, context: u32, kv: ?kv_storage_mod.Format = null };

const ServePlanError = error{ TooManyQwen4Slots, Qwen4SlotContextTooLarge, InvalidKvCacheFormat };

/// The request slots a native server allocates, and each slot's context.
/// `context` is what one slot gets: `-c`, else the model's default.
/// `kv_cache` is ZINC_KV_CACHE.
///
/// Qwen4 serves one slot unless `--parallel N` asks for 2 to 8. Its N slots
/// then take the Q8 cache and share `qwen4_q8_slot_budget` positions, or with
/// ZINC_KV_CACHE=f32 the F32 cache and `qwen4_f32_slot_budget`: each slot gets
/// the budget over N rounded down to 4,096, or an explicit `-c` that fits in
/// it. They decode together in one pass, bit for bit as each would alone at the
/// same context and format; ZINC_QWEN4_SLOTS=serial decodes them one after
/// another instead, the reference for that check.
///
/// placedServePlan has the exception: slots that share their memory, which are
/// the default on ROCm.
fn nativeServePlan(config: Config, cfg: @import("model/config.zig").ModelConfig, reduced_memory: bool, context: u32, kv_cache: ?[]const u8) ServePlanError!ServePlan {
    if (cfg.architecture == .qwen4 and !reduced_memory and config.max_parallel_explicit and config.max_parallel > 1)
        return qwen4SlotPlan(config.max_parallel, config.context_length, try qwen4SlotKv(kv_cache));
    const single = acceleratorSingleSlot(cfg, reduced_memory) or longQ8SingleSlot(config, cfg, reduced_memory, context) or
        gemmaDefaultSingleSlot(config, cfg, reduced_memory, context);
    const slots = cudaServeSlotCount(config.max_parallel, single);
    if (slots == 1 or !longUnfittedDefault(config, cfg, context)) return .{ .slots = slots, .context = context };
    return if (config.max_parallel_explicit)
        .{ .slots = slots, .context = native_fallback_context }
    else
        .{ .slots = 1, .context = context };
}

/// nativeServePlan for a model whose weights are placed as `placement`. Where
/// Qwen4's request slots share one K/V memory (qwen4SlotsShare), each has a
/// whole context, `-c` or the default: a conversation uses the device memory
/// the others leave, then system memory.
///
/// Without `--parallel` there are `qwen4_max_slots` of them where the card holds
/// the whole model and one slot would keep its context in Q8 as well: they
/// answer one request as fast as one slot does, and take the next one while it
/// runs. A shorter context stays with one slot and the F32 cache, and a card
/// whose experts take turns with one slot, since more states would push experts
/// off it. fitLoadedQwen4Slots has the last word.
fn placedServePlan(config: Config, cfg: @import("model/config.zig").ModelConfig, placement: native_memory_estimate.RocmWeightPlacement, context: u32, kv_cache: ?[]const u8) ServePlanError!ServePlan {
    if (cfg.architecture == .qwen4 and !placement.host_embeddings and qwen4SlotsShare(try qwen4SlotKv(kv_cache))) {
        if (config.max_parallel_explicit) {
            if (config.max_parallel > 1) return qwen4SharedSlotPlan(config.max_parallel, config.context_length, context, cfg.context_length);
        } else if (context > kv_storage_mod.f32_max_context and context <= cfg.context_length and placement.host_expert_start == null and placement.expert_cache_bytes == 0)
            return .{ .slots = kv_storage_mod.qwen4_max_slots, .context = context, .kv = .q8 };
    }
    return nativeServePlan(config, cfg, placement.host_embeddings, context, kv_cache);
}

/// Whether a Qwen 3.5, 3.6 or 3.8 hybrid, or Gemma 4 31B, serves one request
/// slot at a context past kv_storage.f32_max_context (its 262,144-token
/// default, or `-c`) because `--parallel` was not given, as Qwen4 does: the
/// long context takes the Q8 cache, which serves one slot. Asked-for slots
/// take the F32 cache, each at the context that fits beside the others
/// (fitDefaultContext) or `-c`. Shorter contexts keep the usual slot count.
/// (Gemma 4 26B-A4B serves one slot anyway: acceleratorSingleSlot.)
fn longQ8SingleSlot(config: Config, cfg: @import("model/config.zig").ModelConfig, reduced_memory: bool, context: u32) bool {
    const batching = cfg.architecture == .qwen35 or cfg.architecture == .qwen2_moe or (cfg.architecture == .gemma and cfg.n_experts == 0);
    return batching and !reduced_memory and !config.max_parallel_explicit and context > kv_storage_mod.f32_max_context;
}

/// Whether Gemma 4 31B serves one request slot at its own default context
/// (the catalog's, not `-c`) because `--parallel` was not given: that default
/// is one sequence's, fitted to the card (fitDefaultContext), as the Qwen
/// hybrids' is past 131,072 (longQ8SingleSlot). Asked-for slots get the
/// context that fits beside each other.
fn gemmaDefaultSingleSlot(config: Config, cfg: @import("model/config.zig").ModelConfig, reduced_memory: bool, context: u32) bool {
    return cfg.architecture == .gemma and cfg.n_experts == 0 and !reduced_memory and !config.max_parallel_explicit and
        config.context_length == null and context > native_fallback_context;
}

/// Whether `context` is a model's own long default (Muse Glimmer's 131,072)
/// that fitDefaultContext cannot share among slots, its memory not being
/// modelled (native_memory_estimate.scratchModelled). Such a default is one
/// sequence's: the model serves one slot, or with an explicit --parallel the
/// former 2,048 tokens per slot.
fn longUnfittedDefault(config: Config, cfg: @import("model/config.zig").ModelConfig, context: u32) bool {
    return config.context_length == null and context > native_fallback_context and
        !native_memory_estimate.scratchModelled(cfg);
}

/// Whether a batching model serves one slot at its long default because
/// `--parallel` was not given (nativeServePlan).
fn longDefaultSingleSlot(config: Config, cfg: @import("model/config.zig").ModelConfig, reduced_memory: bool, context: u32) bool {
    return !config.max_parallel_explicit and config.max_parallel > 1 and longUnfittedDefault(config, cfg, context) and
        !acceleratorSingleSlot(cfg, reduced_memory);
}

/// nativeServePlan with the card in view: a slot context that is the model's
/// default rather than `-c` is fitted to `device_bytes` (fitDefaultContext),
/// and an explicit one that cannot fit is refused (checkExplicitContext).
/// Qwen4's request slots have their own budget instead.
fn fittedServePlan(config: Config, cfg: @import("model/config.zig").ModelConfig, weights_bytes: u64, placement: native_memory_estimate.RocmWeightPlacement, context: u32, kv_cache: ?[]const u8, device_bytes: u64, inkling: ?inkling_model.Layout) (ServePlanError || error{ContextDoesNotFit})!ServePlan {
    var plan = try placedServePlan(config, cfg, placement, context, kv_cache);
    // Only Qwen4's slot plans carry a KV format, with a context for the fixed
    // memory its slots have; Qwen4's memory is not modelled here
    // (native_memory_estimate.scratchModelled), so there is nothing to fit.
    if (plan.kv != null) return plan;
    const reduced_memory = placement.host_embeddings;
    if (config.context_length == null)
        plan.context = fitDefaultContext(cfg, weights_bytes, reduced_memory, plan.context, plan.slots, kv_cache, device_bytes, inkling);
    if (!config.max_parallel_explicit)
        plan.slots = fitSlotCount(cfg, weights_bytes, reduced_memory, plan.context, plan.slots, kv_cache, device_bytes);
    if (config.context_length == null)
        try checkSlotCount(cfg, weights_bytes, reduced_memory, plan.context, plan.slots, kv_cache, device_bytes)
    else
        try checkExplicitContext(cfg, weights_bytes, reduced_memory, plan.context, plan.slots, kv_cache, device_bytes, inkling);
    return plan;
}

/// The slots a server takes when `--parallel` was not given: `slots`, unless
/// they cannot allocate `context` tokens each on this card (slotOverflow),
/// then the most whose whole estimate fits, else one. Gemma 4 31B's four
/// default slots of 2,048 tokens need 17 GiB of K/V beside 17 GiB of
/// weights: two run on a 32 GB card. A count that allocates is kept, except a
/// Qwen 3.5-3.8 hybrid's: its estimate is close to what its slots take, and
/// four that only allocated failed at their first long prompts on a 16 GB
/// card. An asked-for count is refused instead (checkSlotCount,
/// checkExplicitContext).
fn fitSlotCount(cfg: @import("model/config.zig").ModelConfig, weights_bytes: u64, host_embeddings: bool, context: u32, slots: u32, kv_cache: ?[]const u8, device_bytes: u64) u32 {
    const over = slotOverflow(cfg, weights_bytes, host_embeddings, context, slots, kv_cache, device_bytes, kv_storage_mod.isHybrid(cfg.architecture)) orelse return slots;
    log.info("{d} request slots of {d} tokens fit this card's {d} MiB ({d} by default); pass --parallel to choose", .{ over.most, context, device_bytes / (1024 * 1024), slots });
    return over.most;
}

/// Bytes `slots` request slots of `context` tokens plan for, in the KV format
/// they resolve to: the exact part (`exact`: resident weights, KV caches and
/// recurrent state), else the whole estimate with `fit_headroom_bytes`, what
/// runs rather than only allocates. Null where the format or the estimate
/// cannot be resolved.
fn plannedSlotBytes(cfg: @import("model/config.zig").ModelConfig, weights_bytes: u64, host_embeddings: bool, context: u32, slots: u32, kv_cache: ?[]const u8, device_bytes: u64, exact: bool) ?u64 {
    const format = native_memory_estimate.resolveFormat(cfg, weights_bytes, context, kv_cache, autoQ8(cfg, slots), host_embeddings, device_bytes) catch return null;
    const e = native_memory_estimate.estimate(cfg, weights_bytes, context, slots, format, host_embeddings) catch return null;
    return if (exact) e.weights_bytes +| e.kv_bytes +| e.recurrent_bytes else e.estimated_total_bytes +| native_memory_estimate.fit_headroom_bytes;
}

/// What `slots` request slots of `context` tokens each need when they cannot
/// even allocate on this card (their exact part exceeds it; with `whole`,
/// when their whole estimate and the headroom do), with the most
/// slots whose whole estimate fits (`most`, at least one): four slots of
/// Gemma 4 31B, which keep every sliding position at 2,048 tokens, need 17
/// GiB of K/V beside 17 GiB of weights. Null when they allocate, or when the
/// forward's memory is not modelled.
fn slotOverflow(cfg: @import("model/config.zig").ModelConfig, weights_bytes: u64, host_embeddings: bool, context: u32, slots: u32, kv_cache: ?[]const u8, device_bytes: u64, whole: bool) ?struct { need: u64, most: u32 } {
    if (!checks_card_memory or slots < 2 or !native_memory_estimate.scratchModelled(cfg)) return null;
    const need = plannedSlotBytes(cfg, weights_bytes, host_embeddings, context, slots, kv_cache, device_bytes, !whole) orelse return null;
    if (need <= device_bytes) return null;
    const Planned = struct {
        cfg: @import("model/config.zig").ModelConfig,
        weights_bytes: u64,
        host_embeddings: bool,
        context: u32,
        kv_cache: ?[]const u8,
        device_bytes: u64,
        fn bytes(p: @This(), count: u32) ?u64 {
            return plannedSlotBytes(p.cfg, p.weights_bytes, p.host_embeddings, p.context, count, p.kv_cache, p.device_bytes, false);
        }
    };
    const planned = Planned{ .cfg = cfg, .weights_bytes = weights_bytes, .host_embeddings = host_embeddings, .context = context, .kv_cache = kv_cache, .device_bytes = device_bytes };
    return .{ .need = need, .most = mostSlotsFitting(slots, device_bytes, planned) };
}

/// The most slots below `slots`, down to one, whose estimate with the
/// headroom (`planned.bytes(count)`) fits `device_bytes`. A count whose
/// estimate fails does not fit: the search goes on to fewer slots, so `slots`
/// that cannot allocate are still refused.
fn mostSlotsFitting(slots: u32, device_bytes: u64, planned: anytype) u32 {
    var most = slots - 1;
    while (most > 1) : (most -= 1) {
        const fewer = planned.bytes(most) orelse continue;
        if (fewer <= device_bytes) break;
    }
    return most;
}

/// Refuse `slots` asked-for request slots (`--parallel`; fitSlotCount lowers
/// a default count) whose fitted default context (fitDefaultContext:
/// `native_fallback_context` when no 4,096-token step fits) cannot allocate
/// (slotOverflow), naming the most that run.
fn checkSlotCount(cfg: @import("model/config.zig").ModelConfig, weights_bytes: u64, host_embeddings: bool, context: u32, slots: u32, kv_cache: ?[]const u8, device_bytes: u64) error{ContextDoesNotFit}!void {
    const over = slotOverflow(cfg, weights_bytes, host_embeddings, context, slots, kv_cache, device_bytes, false) orelse return;
    const mib = 1024 * 1024;
    log.err("{d} request slots of {d} tokens need {d} MiB for weights and KV caches, more than this card's {d} MiB; pass --parallel {d} or less", .{ slots, context, over.need / mib, device_bytes / mib, over.most });
    return error.ContextDoesNotFit;
}

/// The KV format a plan's slots take: the plan's own, else what ZINC_KV_CACHE
/// (`kv_cache`), the context and the slot count resolve to (autoQ8).
fn planKvFormat(plan: ServePlan, cfg: @import("model/config.zig").ModelConfig, weights_bytes: u64, host_embeddings: bool, kv_cache: ?[]const u8, device_bytes: u64) !kv_storage_mod.Format {
    return plan.kv orelse native_memory_estimate.resolveFormat(cfg, weights_bytes, plan.context, kv_cache, autoQ8(cfg, plan.slots), host_embeddings, device_bytes);
}

/// Qwen4's slots take the Q8 cache unless ZINC_KV_CACHE names a format.
fn qwen4SlotKv(kv_cache: ?[]const u8) ServePlanError!kv_storage_mod.Format {
    const raw = kv_cache orelse return .q8;
    return kv_storage_mod.Format.parse(raw) catch error.InvalidKvCacheFormat;
}

/// The largest context each of `n` Qwen4 slots can take with the `kv` cache.
fn qwen4SlotContextLimit(n: u32, kv: kv_storage_mod.Format) u32 {
    const granule = 4096;
    const budget = switch (kv) {
        .q8 => kv_storage_mod.qwen4_q8_slot_budget,
        .f32 => kv_storage_mod.qwen4_f32_slot_budget,
    };
    return budget / n / granule * granule;
}

fn qwen4SlotPlan(n: u32, context: ?u32, kv: kv_storage_mod.Format) ServePlanError!ServePlan {
    if (n > kv_storage_mod.qwen4_max_slots) return error.TooManyQwen4Slots;
    const limit = qwen4SlotContextLimit(n, kv);
    const per_slot = context orelse limit;
    if (per_slot > limit) return error.Qwen4SlotContextTooLarge;
    return .{ .slots = n, .context = per_slot, .kv = kv };
}

/// Whether Qwen4's request slots share the device memory of their K/V
/// (compute/slot_pool.zig), as ForwardCuda.slotsShareMemory decides: on ROCm
/// with the Q8 cache.
fn qwen4SlotsShare(kv: kv_storage_mod.Format) bool {
    return gpu.is_rocm and kv == .q8;
}

/// `context` is `-c`, `default` what one slot would get without it.
fn qwen4SharedSlotPlan(n: u32, context: ?u32, default: u32, trained: u32) ServePlanError!ServePlan {
    if (n > kv_storage_mod.qwen4_max_slots) return error.TooManyQwen4Slots;
    const per_slot = context orelse @min(trained, @max(default, kv_storage_mod.qwen4_shared_slot_context));
    if (per_slot > trained) return error.Qwen4SlotContextTooLarge;
    return .{ .slots = n, .context = per_slot, .kv = .q8 };
}

/// The most tokens `-c` may ask for, for each of `n` Qwen4 request slots.
fn qwen4SlotContextMost(n: u32, cfg: @import("model/config.zig").ModelConfig, kv: kv_storage_mod.Format) u32 {
    return if (qwen4SlotsShare(kv)) cfg.context_length else qwen4SlotContextLimit(n, kv);
}

fn logServePlanError(err: ServePlanError, config: Config, cfg: @import("model/config.zig").ModelConfig, kv_cache: ?[]const u8) void {
    const most = kv_storage_mod.qwen4_max_slots;
    switch (err) {
        error.TooManyQwen4Slots => log.err("Qwen4 serves at most {d} request slots; pass --parallel {d} or less", .{ most, most }),
        error.Qwen4SlotContextTooLarge => {
            const kv = qwen4SlotKv(kv_cache) catch unreachable; // the plan parsed it first
            const limit = qwen4SlotContextMost(config.max_parallel, cfg, kv);
            log.err("{d} Qwen4 request slots take at most {d} tokens each with the {s} KV cache; pass -c {d} or less, or fewer slots", .{ config.max_parallel, limit, @tagName(kv), limit });
        },
        error.InvalidKvCacheFormat => log.err("ZINC_KV_CACHE must be f32 or q8", .{}),
    }
}

test "Qwen4 serves one slot unless --parallel asks for 2 to 8, which split the Q8 budget" {
    var cfg = std.mem.zeroes(@import("model/config.zig").ModelConfig);
    cfg.architecture = .qwen4;
    const default_ctx = catalog_mod.nativeDefaultContext(catalog_mod.find("qwen4-35b-a3b-q4k-m").?.*, .rocm).?;
    try std.testing.expectEqual(@as(u32, 1048576), default_ctx);
    // The default --parallel 4 is not a request for slots: one 1M slot,
    // whose format resolves from its context as before.
    try std.testing.expectEqual(ServePlan{ .slots = 1, .context = default_ctx }, try nativeServePlan(.{}, cfg, false, default_ctx, null));
    try std.testing.expectEqual(ServePlan{ .slots = 1, .context = default_ctx }, try nativeServePlan(.{ .max_parallel = 1, .max_parallel_explicit = true }, cfg, false, default_ctx, null));
    // Each of N slots gets 262,144 / N Q8 positions, rounded down to 4,096;
    // with ZINC_KV_CACHE=f32, 98,304 / N F32 positions.
    const expected = [_][3]u32{ .{ 2, 131072, 49152 }, .{ 3, 86016, 32768 }, .{ 4, 65536, 24576 }, .{ 5, 49152, 16384 }, .{ 6, 40960, 16384 }, .{ 7, 36864, 12288 }, .{ 8, 32768, 12288 } };
    for (expected) |e| {
        const config: Config = .{ .max_parallel = e[0], .max_parallel_explicit = true };
        try std.testing.expectEqual(ServePlan{ .slots = e[0], .context = e[1], .kv = .q8 }, try nativeServePlan(config, cfg, false, default_ctx, null));
        try std.testing.expectEqual(ServePlan{ .slots = e[0], .context = e[1], .kv = .q8 }, try nativeServePlan(config, cfg, false, default_ctx, "q8"));
        try std.testing.expectEqual(ServePlan{ .slots = e[0], .context = e[2], .kv = .f32 }, try nativeServePlan(config, cfg, false, default_ctx, "f32"));
        // The plan names the format: Q8 slots are at contexts where one slot
        // would resolve to F32.
        try std.testing.expectEqual(kv_storage_mod.Format.q8, try planKvFormat(try nativeServePlan(config, cfg, false, default_ctx, null), cfg, 0, false, null, 0));
    }
    // An explicit -c is per slot: taken when it fits, refused when it does not.
    const four: Config = .{ .max_parallel = 4, .max_parallel_explicit = true, .context_length = 8192 };
    try std.testing.expectEqual(ServePlan{ .slots = 4, .context = 8192, .kv = .q8 }, try nativeServePlan(four, cfg, false, 8192, null));
    var at = four;
    at.context_length = 65536;
    try std.testing.expectEqual(ServePlan{ .slots = 4, .context = 65536, .kv = .q8 }, try nativeServePlan(at, cfg, false, 65536, null));
    at.context_length = 65537;
    try std.testing.expectError(error.Qwen4SlotContextTooLarge, nativeServePlan(at, cfg, false, 65537, null));
    at.context_length = 24577;
    try std.testing.expectError(error.Qwen4SlotContextTooLarge, nativeServePlan(at, cfg, false, 24577, "f32"));
    try std.testing.expectError(error.InvalidKvCacheFormat, nativeServePlan(at, cfg, false, 24577, "q4"));
    try std.testing.expectError(error.TooManyQwen4Slots, nativeServePlan(.{ .max_parallel = 9, .max_parallel_explicit = true }, cfg, false, default_ctx, null));
    // A card that keeps the embeddings in host memory serves one slot.
    try std.testing.expectEqual(@as(u32, 1), (try nativeServePlan(.{ .max_parallel = 4, .max_parallel_explicit = true }, cfg, true, 65536, null)).slots);
    // Slots share less than the default single slot holds.
    try std.testing.expect(kv_storage_mod.qwen4_q8_slot_budget < default_ctx);
}

test "Qwen4's slots on ROCm share their memory, and each takes a whole context" {
    var cfg = std.mem.zeroes(@import("model/config.zig").ModelConfig);
    cfg.architecture = .qwen4;
    cfg.context_length = 1048576;
    for (2..9) |n| try std.testing.expectEqual(ServePlan{ .slots = @intCast(n), .context = 1048576, .kv = .q8 }, try qwen4SharedSlotPlan(@intCast(n), null, 1048576, cfg.context_length));
    try std.testing.expectEqual(ServePlan{ .slots = 8, .context = 1048576, .kv = .q8 }, try qwen4SharedSlotPlan(8, 1048576, 1048576, cfg.context_length));
    try std.testing.expectEqual(ServePlan{ .slots = 2, .context = 8192, .kv = .q8 }, try qwen4SharedSlotPlan(2, 8192, 8192, cfg.context_length));
    try std.testing.expectError(error.Qwen4SlotContextTooLarge, qwen4SharedSlotPlan(2, 1048577, 1048577, cfg.context_length));
    try std.testing.expectError(error.TooManyQwen4Slots, qwen4SharedSlotPlan(9, null, 1048576, cfg.context_length));
    // A file without a default of its own, and a model trained on less.
    try std.testing.expectEqual(@as(u32, 262144), (try qwen4SharedSlotPlan(4, null, 2048, cfg.context_length)).context);
    try std.testing.expectEqual(@as(u32, 131072), (try qwen4SharedSlotPlan(4, null, 1048576, 131072)).context);

    // The F32 cache and the other backends split their budgets as before. A
    // card that holds only part of the experts shares like a larger one.
    const eight: Config = .{ .max_parallel = 8, .max_parallel_explicit = true };
    const split = try nativeServePlan(eight, cfg, false, 393216, null);
    try std.testing.expectEqual(@as(u32, 32768), split.context);
    try std.testing.expectEqual(if (gpu.is_rocm) ServePlan{ .slots = 8, .context = 393216, .kv = .q8 } else split, try placedServePlan(eight, cfg, .{}, 393216, null));
    try std.testing.expectEqual(try placedServePlan(eight, cfg, .{}, 393216, null), try placedServePlan(eight, cfg, .{ .expert_cache_bytes = 1 << 30 }, 393216, null));
    try std.testing.expectEqual(try nativeServePlan(eight, cfg, false, 393216, "f32"), try placedServePlan(eight, cfg, .{}, 393216, "f32"));
}

test "Qwen4 serves eight slots on ROCm without --parallel, or one where they do not fit" {
    var cfg = std.mem.zeroes(@import("model/config.zig").ModelConfig);
    cfg.architecture = .qwen4;
    cfg.context_length = 1048576;
    const one = ServePlan{ .slots = 1, .context = 1048576 };
    const eight = ServePlan{ .slots = 8, .context = 1048576, .kv = .q8 };
    try std.testing.expectEqual(if (gpu.is_rocm) eight else one, try placedServePlan(.{}, cfg, .{}, 1048576, null));
    try std.testing.expectEqual(gpu.is_rocm, qwen4SlotDefaults(.{}, try placedServePlan(.{}, cfg, .{}, 1048576, null)));
    // `-c` is each slot's context, as long as it takes the Q8 cache.
    try std.testing.expectEqual(@as(u32, if (gpu.is_rocm) 8 else 1), (try placedServePlan(.{ .context_length = 131073 }, cfg, .{}, 131073, null)).slots);
    try std.testing.expectEqual(ServePlan{ .slots = 1, .context = 131072 }, try placedServePlan(.{ .context_length = 131072 }, cfg, .{}, 131072, null));
    try std.testing.expectEqual(ServePlan{ .slots = 1, .context = 2000000 }, try placedServePlan(.{ .context_length = 2000000 }, cfg, .{}, 2000000, null));
    // One slot if asked, with the F32 cache, and on a card that holds only a
    // part of the model.
    const asked: Config = .{ .max_parallel = 1, .max_parallel_explicit = true };
    try std.testing.expectEqual(one, try placedServePlan(asked, cfg, .{}, 1048576, null));
    try std.testing.expect(!qwen4SlotDefaults(asked, one));
    try std.testing.expectEqual(one, try placedServePlan(.{}, cfg, .{}, 1048576, "f32"));
    try std.testing.expectEqual(one, try placedServePlan(.{}, cfg, .{ .expert_cache_bytes = 1 << 30 }, 1048576, null));
    try std.testing.expectEqual(one, try placedServePlan(.{}, cfg, .{ .host_expert_start = 20 }, 1048576, null));
    try std.testing.expectEqual(one, try placedServePlan(.{}, cfg, .{ .host_embeddings = true }, 1048576, null));
    // The context of asked-for slots is a default too, unless `-c` gives it.
    var four: Config = .{ .max_parallel = 4, .max_parallel_explicit = true };
    try std.testing.expectEqual(gpu.is_rocm, qwen4SlotDefaults(four, try placedServePlan(four, cfg, .{}, 1048576, null)));
    four.context_length = 65536; // as much as four slots get where they do not share
    try std.testing.expect(!qwen4SlotDefaults(four, try placedServePlan(four, cfg, .{}, 65536, null)));
    if (comptime !gpu.is_rocm) return;

    // Qwen4 35B-A3B's K/V: ten attention layers and the MTP block's.
    cfg = native_memory_estimate.testHybrid(.b9, 1);
    cfg.architecture = .qwen4;
    cfg.n_layers = 40;
    cfg.n_kv_heads = 2;
    cfg.context_length = 1048576;
    const gib: u64 = 1024 * 1024 * 1024;
    const card = 32 * gib;
    try std.testing.expectEqual(eight, fitLoadedQwen4Slots(.{}, eight, cfg, null, .{ 11 * gib, 11 * gib }, card, 60 * gib));
    // Less system memory shortens every slot's context, as it does one slot's.
    const shorter = fitLoadedQwen4Slots(.{}, eight, cfg, null, .{ 11 * gib, 11 * gib }, card, 10 * gib);
    try std.testing.expectEqual(@as(u32, 8), shorter.slots);
    try std.testing.expect(shorter.context > 393216 and shorter.context < 1048576);
    // With none to spare, and beside another program on the card, one slot has
    // the longer context.
    try std.testing.expectEqual(ServePlan{ .slots = 1, .context = 393216 }, fitLoadedQwen4Slots(.{}, eight, cfg, null, .{ 11 * gib, 11 * gib }, card, 5 * gib));
    try std.testing.expectEqual(@as(u32, 1), fitLoadedQwen4Slots(.{}, eight, cfg, null, .{ 6 * gib, 6 * gib }, card, 60 * gib).slots);
    // As many slots as asked for, with the context that the system memory holds,
    // but no less than up to 0.7.0.
    four.context_length = null;
    const plan = ServePlan{ .slots = 4, .context = 1048576, .kv = .q8 };
    try std.testing.expectEqual(plan, fitLoadedQwen4Slots(four, plan, cfg, null, .{ 11 * gib, 11 * gib }, card, 60 * gib));
    try std.testing.expectEqual(ServePlan{ .slots = 4, .context = shorter.context, .kv = .q8 }, fitLoadedQwen4Slots(four, plan, cfg, null, .{ 11 * gib, 11 * gib }, card, 10 * gib));
    try std.testing.expectEqual(ServePlan{ .slots = 4, .context = 262144, .kv = .q8 }, fitLoadedQwen4Slots(four, plan, cfg, null, .{ 4 * gib, 4 * gib }, card, 2 * gib));
    // An asked-for context stays what it is.
    const long: Config = .{ .context_length = 262144 };
    try std.testing.expectEqual(ServePlan{ .slots = 8, .context = 262144, .kv = .q8 }, fitLoadedQwen4Slots(long, .{ .slots = 8, .context = 262144, .kv = .q8 }, cfg, null, .{ 11 * gib, 11 * gib }, card, 60 * gib));
    try std.testing.expectEqual(ServePlan{ .slots = 1, .context = 262144 }, fitLoadedQwen4Slots(long, .{ .slots = 8, .context = 262144, .kv = .q8 }, cfg, null, .{ 6 * gib, 6 * gib }, card, 60 * gib));
}

/// Gemma 4 31B's GGUF dimensions, sliding-window layout included, for the
/// serve plan tests below.
fn testGemma31Config() @import("model/config.zig").ModelConfig {
    var cfg = std.mem.zeroes(@import("model/config.zig").ModelConfig);
    cfg.architecture = .gemma;
    cfg.n_layers = 60;
    cfg.n_heads = 32;
    cfg.n_kv_heads = 16;
    cfg.head_dim = 512;
    cfg.hidden_dim = 5376;
    cfg.intermediate_dim = 21504;
    cfg.vocab_size = 262144;
    cfg.context_length = 262144;
    cfg.sliding_window_size = 1024;
    cfg.swa_layer_count = 50;
    cfg.swa_kv_dim = 4096;
    cfg.global_kv_dim = 2048;
    return cfg;
}

fn testGemma26Config() @import("model/config.zig").ModelConfig {
    var cfg = testGemma31Config();
    cfg.n_layers = 30;
    cfg.swa_layer_count = 25;
    cfg.n_heads = 16;
    cfg.n_kv_heads = 8;
    cfg.hidden_dim = 2816;
    cfg.intermediate_dim = 704;
    cfg.shared_expert_intermediate_dim = 2112;
    cfg.n_experts = 128;
    cfg.n_experts_used = 8;
    cfg.swa_kv_dim = 2048;
    cfg.global_kv_dim = 1024;
    return cfg;
}

test "other architectures keep their slot rules and context" {
    var cfg = std.mem.zeroes(@import("model/config.zig").ModelConfig);
    cfg.architecture = .qwen35;
    // Past 131,072 tokens the hybrids serve one slot unless --parallel asks
    // for more; shorter contexts keep four.
    try std.testing.expectEqual(ServePlan{ .slots = 1, .context = 262144 }, try nativeServePlan(.{}, cfg, false, 262144, null));
    try std.testing.expectEqual(ServePlan{ .slots = 4, .context = 131072 }, try nativeServePlan(.{}, cfg, false, 131072, null));
    try std.testing.expectEqual(ServePlan{ .slots = 4, .context = 2048 }, try nativeServePlan(.{}, cfg, false, 2048, null));
    try std.testing.expectEqual(ServePlan{ .slots = 4, .context = 262144 }, try nativeServePlan(.{ .max_parallel = 4, .max_parallel_explicit = true }, cfg, false, 262144, null));
    try std.testing.expectEqual(ServePlan{ .slots = 16, .context = 2048 }, try nativeServePlan(.{ .max_parallel = 16, .max_parallel_explicit = true }, cfg, false, 2048, null));
    // Their format is resolved, not planned, so an explicit Q8 still refuses slots.
    try std.testing.expectEqual(@as(?kv_storage_mod.Format, null), (try nativeServePlan(.{}, cfg, false, 2048, "q8")).kv);
    // Gemma 4 31B takes the hybrids' rule: past 131,072 tokens, default or
    // -c, one slot with Q8, unless --parallel asks for F32 slots, which
    // fitDefaultContext or checkExplicitContext then size.
    cfg = testGemma31Config();
    try std.testing.expectEqual(ServePlan{ .slots = 1, .context = 262144 }, try nativeServePlan(.{}, cfg, false, 262144, null));
    try std.testing.expectEqual(ServePlan{ .slots = 1, .context = 262144 }, try nativeServePlan(.{ .context_length = 262144 }, cfg, false, 262144, null));
    try std.testing.expectEqual(ServePlan{ .slots = 4, .context = 131072 }, try nativeServePlan(.{ .context_length = 131072 }, cfg, false, 131072, null));
    try std.testing.expectEqual(ServePlan{ .slots = 4, .context = 262144 }, try nativeServePlan(.{ .max_parallel = 4, .max_parallel_explicit = true }, cfg, false, 262144, null));
    if (gpu.is_rocm) try std.testing.expectEqual(kv_storage_mod.Format.q8, try planKvFormat(.{ .slots = 1, .context = 262144 }, cfg, 0, false, null, 0));
    try std.testing.expectEqual(kv_storage_mod.Format.f32, try planKvFormat(.{ .slots = 1, .context = 131072 }, cfg, 0, false, null, 0));
    try std.testing.expectEqual(kv_storage_mod.Format.f32, try planKvFormat(.{ .slots = 4, .context = 262144 }, cfg, 0, false, null, 0));
    cfg.architecture = .inkling2_loop;
    try std.testing.expectEqual(ServePlan{ .slots = 1, .context = 4096 }, try nativeServePlan(.{ .max_parallel = 4, .max_parallel_explicit = true }, cfg, false, 4096, null));
}

test "a long default whose memory is not modelled serves one slot unless --parallel asks for more" {
    var cfg = std.mem.zeroes(@import("model/config.zig").ModelConfig);
    // Muse Glimmer batches its slots.
    cfg.architecture = .muse_glimmer;
    try std.testing.expectEqual(ServePlan{ .slots = 1, .context = 131072 }, try nativeServePlan(.{}, cfg, false, 131072, null));
    // An explicit --parallel keeps the slots at the former 2,048 tokens each,
    try std.testing.expectEqual(ServePlan{ .slots = 4, .context = 2048 }, try nativeServePlan(.{ .max_parallel = 4, .max_parallel_explicit = true }, cfg, false, 131072, null));
    // and -c gives each slot what it names.
    try std.testing.expectEqual(ServePlan{ .slots = 4, .context = 65536 }, try nativeServePlan(.{ .context_length = 65536 }, cfg, false, 65536, null));
    // Without a long default nothing changes.
    try std.testing.expectEqual(ServePlan{ .slots = 4, .context = 2048 }, try nativeServePlan(.{}, cfg, false, 2048, null));
    // It keeps F32 at its default.
    try std.testing.expectEqual(kv_storage_mod.Format.f32, try planKvFormat(.{ .slots = 1, .context = 131072 }, cfg, 0, false, null, 0));
    try std.testing.expect(longDefaultSingleSlot(.{}, cfg, false, 131072));
    try std.testing.expect(!longDefaultSingleSlot(.{}, cfg, true, 131072));
    try std.testing.expect(!longDefaultSingleSlot(.{ .max_parallel = 4, .max_parallel_explicit = true }, cfg, false, 131072));
    // A Gemma GGUF whose sliding-window layout the loader could not read is
    // not modelled either, and keeps this rule.
    cfg.architecture = .gemma;
    try std.testing.expectEqual(ServePlan{ .slots = 4, .context = 2048 }, try nativeServePlan(.{ .max_parallel = 4, .max_parallel_explicit = true }, cfg, false, 262144, null));
    // With its layout, Gemma 4's memory is modelled: its default is fitted,
    // not this rule's (the 31B takes longQ8SingleSlot; the 26B MoE serves one
    // slot anyway).
    cfg = testGemma31Config();
    try std.testing.expect(!longDefaultSingleSlot(.{}, cfg, false, 262144));
    try std.testing.expectEqual(ServePlan{ .slots = 4, .context = 262144 }, try nativeServePlan(.{ .max_parallel = 4, .max_parallel_explicit = true }, cfg, false, 262144, null));
    try std.testing.expect(longQ8SingleSlot(.{}, cfg, false, 262144));
    cfg.n_experts = 128;
    try std.testing.expect(!longQ8SingleSlot(.{}, cfg, false, 262144));
    try std.testing.expectEqual(ServePlan{ .slots = 1, .context = 262144 }, try nativeServePlan(.{}, cfg, false, 262144, null));
    cfg.n_experts = 0;
    // A fitted forward (the Qwen hybrids) keeps its slots.
    cfg.architecture = .qwen35;
    try std.testing.expectEqual(ServePlan{ .slots = 4, .context = 131072 }, try nativeServePlan(.{}, cfg, false, 131072, null));
}

test "Gemma 4 31B's -c is checked against the card and its default fitted" {
    if (!gpu.is_rocm) return error.SkipZigTest;
    const cfg = testGemma31Config();
    const weights = 18_307_897_584;
    const r9700 = 34_208_743_424;
    // F32 at 131,072 tokens needs 20 GiB on the ten global layers: refused,
    // not allocated, naming the 69,632 that fit.
    const refused = explicitContextVerdict(cfg, weights, false, 131072, 1, null, r9700).refused;
    try std.testing.expectEqual(kv_storage_mod.Format.f32, refused.format);
    try std.testing.expectEqual(@as(?u32, 69632), refused.fit);
    try std.testing.expectEqual(@as(u32, 69632), fitDefaultContext(cfg, weights, false, 131072, 1, null, r9700, null));
    try std.testing.expect(explicitContextVerdict(cfg, weights, false, 69632, 1, null, r9700) == .fits);
    // Past 131,072 one slot takes Q8: F32 does not fit. An explicit 262,144
    // runs, leaving less than the usual headroom; a default from 262,144 is
    // fitted below it, on Q8. With ZINC_KV_CACHE=f32 it is the most F32 holds.
    try std.testing.expectEqual(kv_storage_mod.Format.q8, try planKvFormat(.{ .slots = 1, .context = 262144 }, cfg, weights, false, null, r9700));
    try std.testing.expect(explicitContextVerdict(cfg, weights, false, 262144, 1, null, r9700) == .tight);
    try std.testing.expectEqual(@as(u32, 253952), fitDefaultContext(cfg, weights, false, 262144, 1, null, r9700, null));
    try std.testing.expectEqual(@as(u32, 69632), fitDefaultContext(cfg, weights, false, 262144, 1, "f32", r9700, null));
    // Four F32 slots hold no 4,096-token step, nor 2,048 tokens each: refused,
    // naming the two that run.
    try std.testing.expectEqual(@as(u32, 2048), fitDefaultContext(cfg, weights, false, 262144, 4, null, r9700, null));
    try std.testing.expectEqual(@as(u32, 2), slotOverflow(cfg, weights, false, 2048, 4, null, r9700, false).?.most);
    const four = explicitContextVerdict(cfg, weights, false, 65536, 4, null, r9700).refused;
    try std.testing.expectEqual(@as(?u32, null), four.fit);
    try std.testing.expectEqual(@as(?u32, 65536), four.single);
    // Two slots take 4,096 tokens each.
    try std.testing.expectEqual(@as(u32, 4096), fitDefaultContext(cfg, weights, false, 262144, 2, null, r9700, null));
    try std.testing.expect(slotOverflow(cfg, weights, false, 4096, 2, null, r9700, false) == null);
    // Without the layout nothing is checked, as before.
    var unread = cfg;
    unread.swa_layer_count = 0;
    try std.testing.expect(explicitContextVerdict(unread, weights, false, 131072, 1, null, r9700) == .fits);
    try std.testing.expectEqual(@as(u32, 262144), fitDefaultContext(unread, weights, false, 262144, 1, null, r9700, null));
}

test "Gemma 4 26B-A4B keeps F32 past 131,072 tokens where it fits the card" {
    if (!gpu.is_rocm) return error.SkipZigTest;
    const cfg = testGemma26Config();
    const weights = 16_868_236_288;
    const r9700 = 34_208_743_424;
    // Its F32 cache at 262,144 (10.4 GiB) fits beside its weights, as on
    // main, so it keeps F32; ZINC_KV_CACHE names either.
    try std.testing.expectEqual(kv_storage_mod.Format.f32, try planKvFormat(.{ .slots = 1, .context = 262144 }, cfg, weights, false, null, r9700));
    try std.testing.expectEqual(kv_storage_mod.Format.q8, try planKvFormat(.{ .slots = 1, .context = 262144 }, cfg, weights, false, "q8", r9700));
    try std.testing.expectEqual(kv_storage_mod.Format.f32, try planKvFormat(.{ .slots = 1, .context = 262144 }, cfg, weights, false, "f32", r9700));
    // The fitted default resolves the same way.
    const fit = (try native_memory_estimate.fitContext(cfg, weights, 262144, 1, false, null, autoQ8(cfg, 1), r9700)).?;
    try std.testing.expectEqual(@as(u32, 262144), fit.context);
    try std.testing.expectEqual(kv_storage_mod.Format.f32, fit.format);
    // On a 16 GB card F32 would not fit: Q8.
    try std.testing.expectEqual(kv_storage_mod.Format.q8, try planKvFormat(.{ .slots = 1, .context = 262144 }, cfg, weights, false, null, 16 * 1024 * 1024 * 1024));
}

test "slotOverflow's search: a slot count whose estimate fails does not fit" {
    // Four slots asked for, and they cannot allocate. Three's estimate fails,
    // two fit: two run, and the four are still refused, naming them.
    const ThreeFails = struct {
        fn bytes(_: @This(), count: u32) ?u64 {
            return switch (count) {
                3 => null,
                2 => 10,
                else => 100,
            };
        }
    };
    try std.testing.expectEqual(@as(u32, 2), mostSlotsFitting(4, 50, ThreeFails{}));
    // No smaller count's estimate succeeds: one slot, the least.
    const AllFail = struct {
        fn bytes(_: @This(), _: u32) ?u64 {
            return null;
        }
    };
    try std.testing.expectEqual(@as(u32, 1), mostSlotsFitting(4, 50, AllFail{}));
    // The largest count that fits, not the smallest.
    const UpToThree = struct {
        fn bytes(_: @This(), count: u32) ?u64 {
            return if (count <= 3) 10 else 100;
        }
    };
    try std.testing.expectEqual(@as(u32, 3), mostSlotsFitting(8, 50, UpToThree{}));
}

test "without --parallel, Gemma 4 31B serves the most slots that fit; an asked-for count is refused" {
    if (!gpu.is_rocm) return error.SkipZigTest;
    const cfg = testGemma31Config();
    const weights = 18_307_897_584;
    const r9700 = 34_208_743_424;
    // Four default slots of 2,048 tokens would not allocate: two run.
    try std.testing.expectEqual(ServePlan{ .slots = 2, .context = 2048 }, try fittedServePlan(.{}, cfg, weights, .{}, 2048, null, r9700, null));
    // -c 8192 without --parallel: one slot.
    try std.testing.expectEqual(ServePlan{ .slots = 1, .context = 8192 }, try fittedServePlan(.{ .context_length = 8192 }, cfg, weights, .{}, 8192, null, r9700, null));
    // Slots that allocate are kept, and so is one slot.
    try std.testing.expectEqual(@as(u32, 2), fitSlotCount(cfg, weights, false, 4096, 2, null, r9700));
    try std.testing.expectEqual(@as(u32, 1), fitSlotCount(cfg, weights, false, 262144, 1, null, r9700));
    // --parallel 4 is the operator's: the plan keeps four slots, which the
    // checks refuse (slotOverflow, explicitContextVerdict) naming what runs.
    try std.testing.expectEqual(ServePlan{ .slots = 4, .context = 2048 }, try nativeServePlan(.{ .max_parallel = 4, .max_parallel_explicit = true }, cfg, false, 2048, null));
    try std.testing.expect(slotOverflow(cfg, weights, false, 2048, 4, null, r9700, false) != null);
    try std.testing.expect(explicitContextVerdict(cfg, weights, false, 8192, 4, null, r9700) == .refused);
    // Without the layout nothing is modelled: the slots stay.
    var unread = cfg;
    unread.swa_layer_count = 0;
    try std.testing.expectEqual(@as(u32, 4), fitSlotCount(unread, weights, false, 2048, 4, null, r9700));
}

test "without --parallel, a Qwen hybrid serves the most slots whose whole plan fits the card" {
    if (!gpu.is_rocm) return error.SkipZigTest;
    const cfg = native_memory_estimate.testHybrid(.b9, 0);
    const weights = 5_680_522_464;
    const card = 17_095_983_104;
    // Four slots of 24,576 tokens allocate on a 16 GB card, but left too
    // little for four long prompts at once; 16,384 tokens each ran.
    for ([_]struct { u32, u32 }{ .{ 16384, 4 }, .{ 24576, 3 }, .{ 32768, 2 }, .{ 131072, 1 } }) |c|
        try std.testing.expectEqual(ServePlan{ .slots = c[1], .context = c[0] }, try fittedServePlan(.{ .context_length = c[0] }, cfg, weights, .{}, c[0], null, card, null));
    // One slot takes Q8 where F32 does not fit.
    try std.testing.expectEqual(kv_storage_mod.Format.q8, try planKvFormat(.{ .slots = 1, .context = 131072 }, cfg, weights, false, null, card));
    // An asked-for count that allocates is the operator's.
    try std.testing.expectEqual(@as(u32, 4), (try fittedServePlan(.{ .context_length = 24576, .max_parallel_explicit = true }, cfg, weights, .{}, 24576, null, card, null)).slots);
}

test "Level Zero refuses a context past the card and lowers its default slots" {
    if (!gpu.is_level_zero) return error.SkipZigTest;
    // The 9B on a 16 GB card. Its K/V stay F32 at any length, 64 KiB a token.
    const cfg = native_memory_estimate.testHybrid(.b9, 0);
    const weights = 5_680_522_464;
    const card = 17_095_983_104;
    const refused = explicitContextVerdict(cfg, weights, false, 262144, 1, null, card).refused;
    try std.testing.expectEqual(kv_storage_mod.Format.f32, refused.format);
    try std.testing.expect(explicitContextVerdict(cfg, weights, false, refused.fit.?, 1, null, card) == .fits);
    // Four default slots become what fits.
    try std.testing.expectEqual(@as(u32, 1), slotOverflow(cfg, weights, false, 65536, 4, null, card, false).?.most);
    try std.testing.expectEqual(ServePlan{ .slots = 1, .context = 65536 }, try fittedServePlan(.{ .context_length = 65536 }, cfg, weights, .{}, 65536, null, card, null));
    try std.testing.expectEqual(@as(u32, 4), (try fittedServePlan(.{}, cfg, weights, .{}, native_fallback_context, null, card, null)).slots);
}

test "Gemma 4 31B serves one slot at its default, fitted to the card on Q8" {
    if (!gpu.is_rocm) return error.SkipZigTest;
    const cfg = testGemma31Config();
    const weights = 18_307_897_584;
    const r9700 = 34_208_743_424;
    // The catalog's 262,144 is fitted to the card: the F32 cache holds no
    // more than 69,632 tokens beside the weights, the Q8 cache 253,952.
    try std.testing.expect(gemmaDefaultSingleSlot(.{}, cfg, false, 262144));
    const plan = try fittedServePlan(.{}, cfg, weights, .{}, 262144, null, r9700, null);
    try std.testing.expectEqual(ServePlan{ .slots = 1, .context = 253952 }, plan);
    try std.testing.expectEqual(kv_storage_mod.Format.q8, try planKvFormat(plan, cfg, weights, false, null, r9700));
    // ZINC_KV_CACHE=f32 keeps the most F32 holds.
    const f32_plan = try fittedServePlan(.{}, cfg, weights, .{}, 262144, "f32", r9700, null);
    try std.testing.expectEqual(ServePlan{ .slots = 1, .context = 69632 }, f32_plan);
    try std.testing.expectEqual(kv_storage_mod.Format.f32, try planKvFormat(f32_plan, cfg, weights, false, "f32", r9700));
    // --parallel asks for slots, at the context that fits beside each other.
    try std.testing.expectEqual(ServePlan{ .slots = 2, .context = 4096 }, try fittedServePlan(.{ .max_parallel = 2, .max_parallel_explicit = true }, cfg, weights, .{}, 262144, null, r9700, null));
    // -c is the operator's; the fallback default keeps the usual slots.
    try std.testing.expect(!gemmaDefaultSingleSlot(.{ .context_length = 65536 }, cfg, false, 65536));
    try std.testing.expect(!gemmaDefaultSingleSlot(.{}, cfg, false, 2048));
    // -c 262144 takes Q8 on one slot.
    const long = try fittedServePlan(.{ .context_length = 262144 }, cfg, weights, .{}, 262144, null, r9700, null);
    try std.testing.expectEqual(ServePlan{ .slots = 1, .context = 262144 }, long);
    try std.testing.expectEqual(kv_storage_mod.Format.q8, try planKvFormat(long, cfg, weights, false, null, r9700));
    // The 26B MoE serves one slot anyway (acceleratorSingleSlot).
    var moe = cfg;
    moe.n_experts = 128;
    try std.testing.expect(!gemmaDefaultSingleSlot(.{}, moe, false, 131072));
}

test "Gemma 4 26B-A4B defaults to 262,144 tokens of F32 on a 32 GB card, and to F32 only" {
    if (!gpu.is_rocm) return error.SkipZigTest;
    const cfg = testGemma26Config();
    const weights = 16_868_236_288;
    const r9700 = 34_208_743_424;
    const plan = try fittedServePlan(.{}, cfg, weights, .{}, 262144, null, r9700, null);
    try std.testing.expectEqual(ServePlan{ .slots = 1, .context = 262144 }, plan);
    try std.testing.expectEqual(kv_storage_mod.Format.f32, try planKvFormat(plan, cfg, weights, false, null, r9700));
    // A card whose F32 cache cannot hold 262,144 gets the most F32 holds,
    // not a longer Q8 default; -c 262144 still takes Q8 there.
    const card24: u64 = 24 * 1024 * 1024 * 1024;
    const smaller = try fittedServePlan(.{}, cfg, weights, .{}, 262144, null, card24, null);
    try std.testing.expectEqual(ServePlan{ .slots = 1, .context = 147456 }, smaller);
    try std.testing.expectEqual(kv_storage_mod.Format.f32, try planKvFormat(smaller, cfg, weights, false, null, card24));
    try std.testing.expectEqual(kv_storage_mod.Format.q8, try planKvFormat(.{ .slots = 1, .context = 262144 }, cfg, weights, false, null, card24));
}

test "parseArgs: --parallel marks the slot count as asked for" {
    const default_args = [_][:0]const u8{"zinc"};
    try std.testing.expect(!(try parseArgs(&default_args)).max_parallel_explicit);
    const args = [_][:0]const u8{ "zinc", "--parallel", "4" };
    const config = try parseArgs(&args);
    try std.testing.expect(config.max_parallel_explicit);
    try std.testing.expectEqual(@as(u32, 4), config.max_parallel);
}

fn runCudaServe(device: *cuda_device_mod.CudaDevice, initial_path: []const u8, config: Config, max_ctx: u32, allocator: std.mem.Allocator) !void {
    var arch_buf: [64]u8 = undefined;
    var manager = AcceleratorManager{
        .allocator = allocator,
        .device = device,
        .config = config,
        .max_ctx = max_ctx,
        .started_at = host_io.timestamp(),
        .inventory = try accelerator_catalog.Inventory.init(allocator, initial_path, .{
            .bytes = device.totalMemory(),
            .profile = nativeGpuProfile(device, &arch_buf),
        }),
    };
    defer manager.deinit();
    const initial_entry = manager.inventory.find(manager.inventory.initial_model_id) orelse return error.InitialModelMissing;
    try manager.activate(initial_entry);

    var server = http_mod.Server.init(allocator, config.port) catch |err| {
        log.err("Failed to bind HTTP server on port {d}: {s}", .{ config.port, @errorName(err) });
        return err;
    };
    defer server.deinit();
    log.info("ZINC {s} server listening on :{d} (ctx={d}, model lifecycle enabled)", .{ accelerator_name, config.port, if (manager.current) |current| current.slot_ctx else manager.slotContext(initial_entry) });
    log.info("API base URL: http://localhost:{d}/v1", .{config.port});
    log.info("Health: http://localhost:{d}/health", .{config.port});
    maybeLaunchChatUi(config, capabilities_mod.currentBackend(), launchChatUi);
    while (true) {
        const conn = server.accept() catch |err| {
            log.warn("accept failed: {s}", .{@errorName(err)});
            continue;
        };
        const ctx = allocator.create(ServeConnCtx) catch {
            var c = conn;
            c.close();
            continue;
        };
        ctx.* = .{ .manager = &manager, .conn = conn, .allocator = allocator };
        const t = std.Thread.spawn(.{}, handleServeConn, .{ctx}) catch {
            ctx.conn.close();
            allocator.destroy(ctx);
            continue;
        };
        t.detach();
    }
}

/// Minimal request body the serve path reads (OpenAI-ish). Unknown fields ignored.
const ServeReqBody = struct {
    prompt: ?[]const u8 = null,
    max_tokens: ?u32 = null,
    max_completion_tokens: ?u32 = null,
    n_predict: ?u32 = null,
    /// Omitted means one JSON response, as in OpenAI's API (see serveStreams).
    stream: ?bool = null,
    /// Expose model reasoning in a `<think>` envelope when the template has a
    /// structured internal channel (including Muse Glimmer's ATEM protocol).
    enable_thinking: ?bool = null,
    enable_mtp: ?bool = null,
    model: ?[]const u8 = null,
    /// Sampling. Omitted or 0 decodes greedily; it applies where the model
    /// can sample (`samplingSupported`), and other models decode greedily.
    temperature: ?f32 = null,
    top_p: ?f32 = null,
    /// 0 or negative: the largest top-k the sampler keeps.
    top_k: ?i64 = null,
    repetition_penalty: ?f32 = null,
    /// Repeats a sampled request's text; omitted, each request draws a seed.
    seed: ?i64 = null,
    /// `none` keeps a chat reply's reasoning inline in `content`; otherwise it
    /// goes in `reasoning_content` (`routes_mod.reasoningFormatSplits`).
    reasoning_format: ?[]const u8 = null,

    /// The request's sampling settings; null decodes greedily.
    fn sampling(self: ServeReqBody, fallback_seed: u64) ?mtp_policy_mod.Sampling {
        const temperature = std.math.clamp(self.temperature orelse 0.0, 0.0, 2.0);
        if (!(temperature > 0.0001)) return null;
        const top_k = self.top_k orelse 64;
        return .{
            .temperature = temperature,
            .top_p = std.math.clamp(self.top_p orelse 1.0, 0.0, 1.0),
            .top_k = if (top_k <= 0) 0 else @intCast(@min(top_k, 1 << 20)),
            .repetition_penalty = std.math.clamp(self.repetition_penalty orelse 1.0, 1.0, 2.0),
            .seed = if (self.seed) |seed| @bitCast(seed) else fallback_seed,
        };
    }

    /// The most tokens the reply may have; 0 is as many as the context holds.
    /// `default` is the operator's `-n`, for requests that set no limit. Without
    /// it, a chat reply goes on to its own end, as with other OpenAI-compatible
    /// servers: the loop detector ends one that only repeats itself, and a client
    /// that hangs up ends its request. A raw completion, which may have no end,
    /// stops after 256.
    fn tokenLimit(self: ServeReqBody, is_chat: bool, default: ?u32) !u32 {
        // Match the shared chat parser's modern alias without changing raw
        // completion/n_predict compatibility or the server's configured default.
        if (is_chat) {
            if (self.max_completion_tokens) |modern| {
                if (self.max_tokens) |legacy| {
                    if (modern != legacy) return error.ConflictingTokenLimits;
                }
                return modern;
            }
        }
        return self.max_tokens orelse self.n_predict orelse default orelse if (is_chat) 0 else 256;
    }
};

/// The native worker supports explicit off independently of model capability:
/// false and null are valid; true requires initialized NextN state.
fn serveMtpRequestError(enabled: ?bool, capability: anytype) ?[]const u8 {
    if ((enabled orelse false) and !capability.supports_mtp) return capability.unavailable_reason;
    return null;
}

/// What the loaded model does with a request: honor temperature, top_p, top_k
/// and seed, and read pictures.
const ModelDoes = struct { sampling: bool = false, pictures: bool = false };

/// Managed native serving opts into lifecycle capabilities explicitly. This
/// preserves readonly discovery for binaries that use the generic native helper.
fn acceleratorInfo(model_id: ?[]const u8, context_length: u32, does: ModelDoes) !capabilities_mod.Info {
    var value = try capabilities_mod.nativeInfo(capabilities_mod.currentBackend(), model_id, context_length);
    value.capabilities.sampling = does.sampling;
    value.capabilities.image_input = does.pictures;
    value.capabilities.model_management = true;
    value.capabilities.model_switching = true;
    value.capabilities.model_unload = true;
    value.capabilities.model_pull = false;
    return value;
}

/// OpenAI clients get one JSON response unless they ask for `"stream": true`,
/// as on the Vulkan server.
///
/// Deliberate client-visible change: native servers up to 0.2.0 streamed when
/// `stream` was omitted. A client written against OpenAI's API (the contract
/// this endpoint implements) expects JSON then, and the OpenAI API smoke fails
/// on SSE. Clients that relied on the old default must send `"stream": true`;
/// the 0.3.0 release notes and the ROCM.md / RUNNING_ZINC.md troubleshooting
/// rows say so. A compatibility flag would keep the non-standard default alive.
fn serveStreams(body: ServeReqBody) bool {
    return body.stream orelse false;
}

test "native server replies with JSON unless a request asks to stream" {
    const allocator = std.testing.allocator;
    for ([_]struct { json: []const u8, streams: bool }{
        .{ .json = "{\"prompt\":\"hi\"}", .streams = false },
        .{ .json = "{\"prompt\":\"hi\",\"stream\":false}", .streams = false },
        .{ .json = "{\"prompt\":\"hi\",\"stream\":true}", .streams = true },
    }) |case| {
        const parsed = try std.json.parseFromSlice(ServeReqBody, allocator, case.json, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        try std.testing.expectEqual(case.streams, serveStreams(parsed.value));
    }
}

test "native server requests sample only with a positive temperature" {
    const allocator = std.testing.allocator;
    const greedy = [_][]const u8{
        "{\"prompt\":\"hi\"}",
        "{\"prompt\":\"hi\",\"temperature\":0}",
        "{\"prompt\":\"hi\",\"temperature\":-1,\"top_p\":0.5,\"top_k\":5}",
    };
    for (greedy) |json| {
        const parsed = try std.json.parseFromSlice(ServeReqBody, allocator, json, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        try std.testing.expect(parsed.value.sampling(7) == null);
    }
    {
        const parsed = try std.json.parseFromSlice(ServeReqBody, allocator, "{\"prompt\":\"hi\",\"temperature\":0.7}", .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        const s = parsed.value.sampling(7).?;
        try std.testing.expectApproxEqAbs(@as(f32, 0.7), s.temperature, 1e-6);
        try std.testing.expectEqual(@as(f32, 1.0), s.top_p);
        try std.testing.expectEqual(@as(u32, 64), s.top_k);
        try std.testing.expectEqual(@as(f32, 1.0), s.repetition_penalty);
        try std.testing.expectEqual(@as(u64, 7), s.seed);
    }
    {
        const json = "{\"prompt\":\"hi\",\"temperature\":3,\"top_p\":0.95,\"top_k\":20,\"seed\":42,\"repetition_penalty\":1.1,\"min_p\":0.05}";
        const parsed = try std.json.parseFromSlice(ServeReqBody, allocator, json, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        const s = parsed.value.sampling(7).?;
        try std.testing.expectEqual(@as(f32, 2.0), s.temperature);
        try std.testing.expectApproxEqAbs(@as(f32, 0.95), s.top_p, 1e-6);
        try std.testing.expectEqual(@as(u32, 20), s.top_k);
        try std.testing.expectApproxEqAbs(@as(f32, 1.1), s.repetition_penalty, 1e-6);
        try std.testing.expectEqual(@as(u64, 42), s.seed);
    }
    {
        const parsed = try std.json.parseFromSlice(ServeReqBody, allocator, "{\"prompt\":\"hi\",\"temperature\":1,\"top_k\":-1,\"seed\":-1}", .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        const s = parsed.value.sampling(7).?;
        try std.testing.expectEqual(@as(u32, 0), s.top_k);
        try std.testing.expectEqual(std.math.maxInt(u64), s.seed);
    }
}

/// Request load reported by the native server's `/health`, as the Vulkan
/// server reports it.
const ServeHealthLoad = struct {
    active_requests: u32 = 0,
    queued_requests: u32 = 0,
    uptime_seconds: u64 = 0,
};

fn buildCudaServeHealthJson(allocator: std.mem.Allocator, model_path: ?[]const u8, context_length: u32, capability: anytype, does: ModelDoes, load: ServeHealthLoad) ![]u8 {
    const value = try acceleratorInfo(model_path, context_length, does);
    return std.json.Stringify.valueAlloc(allocator, .{
        .status = "ok",
        .active_requests = load.active_requests,
        .queued_requests = load.queued_requests,
        .uptime_seconds = load.uptime_seconds,
        .schema_version = value.schema_version,
        .build = value.build,
        .backend = value.backend,
        .model = value.active_model orelse "",
        .active_model = value.active_model,
        .context_length = value.context_length,
        .capabilities = value.capabilities,
        .supports_model_management = true,
        .supports_model_unload = true,
        .supports_model_pull = false,
        .supports_mtp = capability.supports_mtp,
        .mtp_default_enabled = capability.default_enabled,
        .mtp_request_control = true,
        .mtp_unavailable_reason = capability.unavailable_reason,
    }, .{});
}

fn buildCudaServeModelsJson(allocator: std.mem.Allocator, model_path: ?[]const u8, context_length: u32, supports_thinking: bool, capability: anytype, does: ModelDoes) ![]u8 {
    const path = model_path orelse "zinc";
    const name = std.fs.path.basename(path);
    const catalog_entry = catalog_mod.findForLoadedModel(null, path, "");
    const entry = accelerator_catalog.Entry{
        .id = name,
        .display_name = if (catalog_entry) |item| item.display_name else name,
        .homepage_url = if (catalog_entry) |item| item.homepage_url else "",
    };
    return buildAcceleratorModelsJson(allocator, &.{entry}, entry.id, context_length, supports_thinking, capability, does);
}

/// Build discovery from the installed inventory, including unloaded candidates.
/// Paths remain internal; only an advertised opaque or catalog ID can activate.
fn buildAcceleratorModelsJson(allocator: std.mem.Allocator, entries: []const accelerator_catalog.Entry, active_id: ?[]const u8, context_length: u32, supports_thinking: bool, capability: anytype, does: ModelDoes) ![]u8 {
    const Info = struct {
        id: []const u8,
        object: []const u8 = "model",
        created: u64 = 0,
        owned_by: []const u8 = "zinc",
        display_name: []const u8,
        homepage_url: []const u8,
        family: []const u8,
        quantization: []const u8,
        size_bytes: u64,
        fit_source: []const u8,
        required_vram_bytes: u64,
        context_length: u32,
        installed: bool,
        active: bool,
        managed: bool,
        can_activate: bool,
        supported_on_current_gpu: bool,
        fits_current_gpu: bool,
        supports_thinking_toggle: bool,
        supports_mtp: bool,
        mtp_default_enabled: bool,
        mtp_request_control: bool = true,
        mtp_unavailable_reason: []const u8,
        /// Agents send pictures only to a model that lists them here.
        input_modalities: ?[]const []const u8,
        output_modalities: ?[]const []const u8,
    };
    const data = try allocator.alloc(Info, entries.len);
    defer allocator.free(data);
    for (entries, data) |entry, *info| {
        const active = if (active_id) |id| std.mem.eql(u8, id, entry.id) else false;
        info.* = .{
            .id = entry.id,
            .display_name = entry.display_name,
            .homepage_url = entry.homepage_url,
            .family = entry.family,
            .quantization = entry.quantization,
            .size_bytes = entry.size_bytes,
            .required_vram_bytes = entry.required_vram_bytes,
            .fit_source = entry.fit_source,
            .context_length = if (active) context_length else 0,
            .installed = entry.installed,
            .active = active,
            .managed = entry.managed,
            .can_activate = entry.can_activate,
            .supported_on_current_gpu = entry.supported_on_current_gpu,
            .fits_current_gpu = active or entry.fits_current_gpu,
            .supports_thinking_toggle = active and supports_thinking,
            .supports_mtp = active and capability.supports_mtp,
            .mtp_default_enabled = active and capability.default_enabled,
            .mtp_unavailable_reason = if (active) capability.unavailable_reason else "Load this model to check MTP support.",
            .input_modalities = if (!active) null else if (does.pictures) &.{ "text", "image" } else &.{"text"},
            .output_modalities = if (active) &.{"text"} else null,
        };
    }
    return std.json.Stringify.valueAlloc(allocator, .{
        .object = "list",
        .supports_model_management = true,
        .supports_model_unload = true,
        .supports_model_pull = false,
        .data = data,
    }, .{ .emit_null_optional_fields = false });
}

const ServeUsage = struct {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
    prompt_tokens_details: struct {
        /// Those of the prompt that an earlier request had read already.
        cached_tokens: usize,
    },

    /// `read`: the prompt tokens that ran for this request, at least its last
    /// one; 0 where nobody counted.
    fn init(prompt: usize, read: u64, completion: usize) ServeUsage {
        return .{
            .prompt_tokens = prompt,
            .completion_tokens = completion,
            .total_tokens = prompt + completion,
            .prompt_tokens_details = .{ .cached_tokens = if (read == 0) 0 else prompt -| @as(usize, @intCast(read)) },
        };
    }
};

const ServeTimings = struct {
    prompt_n: usize,
    prompt_ms: f64,
    prompt_per_second: f64,
    prefill_timing_scope: []const u8,
    predicted_n: usize,
    predicted_ms: f64,
    predicted_per_second: f64,
};

fn cudaServeTimings(prompt_tokens: usize, generated_tokens: usize, prefill_ns: u64, decode_ns: u64, includes_draft_priming: bool) ServeTimings {
    return .{
        .prompt_n = prompt_tokens,
        .prompt_ms = @as(f64, @floatFromInt(prefill_ns)) / 1_000_000.0,
        .prompt_per_second = if (prefill_ns == 0) 0 else @as(f64, @floatFromInt(prompt_tokens)) * 1_000_000_000.0 / @as(f64, @floatFromInt(prefill_ns)),
        .prefill_timing_scope = if (includes_draft_priming) "target-and-draft-prefill" else "target-prefill",
        .predicted_n = generated_tokens,
        .predicted_ms = @as(f64, @floatFromInt(decode_ns)) / 1_000_000.0,
        .predicted_per_second = if (decode_ns == 0) 0 else @as(f64, @floatFromInt(generated_tokens)) * 1_000_000_000.0 / @as(f64, @floatFromInt(decode_ns)),
    };
}

fn cudaServeFinishReason(generated_tokens: usize, max_tokens: u32, last_token: ?u32, eos: u32, eot: ?u32) []const u8 {
    if (last_token) |token| {
        if (token == eos or (eot != null and token == eot.?)) return "stop";
    }
    return if (generated_tokens >= @as(usize, max_tokens)) "length" else "stop";
}

/// Tokens between loop checks on a chat whose chunks end no line.
const serve_loop_check_tokens: usize = 16;

/// A chat choice's `finish_reason`, and `zinc_finish_detail` only when the
/// server cut a loop, as the Vulkan and Metal server reports it.
fn writeServeFinish(jw: anytype, finish_reason: []const u8, finish_detail: ?routes_mod.FinishDetail) !void {
    try jw.objectField("finish_reason");
    try jw.write(finish_reason);
    if (finish_detail) |detail| {
        try jw.objectField("zinc_finish_detail");
        try jw.write(@tagName(detail));
    }
}

fn buildCudaServeFinishJson(allocator: std.mem.Allocator, is_chat: bool, finish_reason: []const u8, finish_detail: ?routes_mod.FinishDetail, mtp: anytype, usage: ServeUsage, timings: ServeTimings) ![]u8 {
    if (is_chat) {
        const Choice = struct {
            finish_reason: []const u8,
            finish_detail: ?routes_mod.FinishDetail,
            pub fn jsonStringify(self: @This(), jw: anytype) !void {
                try jw.beginObject();
                try jw.objectField("index");
                try jw.write(@as(u32, 0));
                try jw.objectField("delta");
                try jw.beginObject();
                try jw.endObject();
                try writeServeFinish(jw, self.finish_reason, self.finish_detail);
                try jw.endObject();
            }
        };
        return std.json.Stringify.valueAlloc(allocator, .{
            .id = "chatcmpl-zinc",
            .created = 0,
            .model = "zinc",
            .object = "chat.completion.chunk",
            .choices = [_]Choice{.{ .finish_reason = finish_reason, .finish_detail = finish_detail }},
            .mtp = mtp,
            .usage = usage,
            .timings = timings,
        }, .{});
    }
    const Choice = struct { index: u32 = 0, text: []const u8 = "", finish_reason: []const u8 };
    return std.json.Stringify.valueAlloc(allocator, .{
        .id = "cmpl-zinc",
        .created = 0,
        .model = "zinc",
        .object = "text_completion",
        .choices = [_]Choice{.{ .finish_reason = finish_reason }},
        .mtp = mtp,
        .usage = usage,
        .timings = timings,
    }, .{});
}

/// `reasoning` is the chat reply's `reasoning_content`, omitted when null.
fn buildCudaServeResponseJson(allocator: std.mem.Allocator, is_chat: bool, content: []const u8, reasoning: ?[]const u8, finish_reason: []const u8, finish_detail: ?routes_mod.FinishDetail, mtp: anytype, usage: ServeUsage, timings: ServeTimings) ![]u8 {
    if (is_chat) {
        const Message = struct {
            content: []const u8,
            reasoning: ?[]const u8 = null,
            pub fn jsonStringify(self: @This(), jw: anytype) !void {
                try jw.beginObject();
                try jw.objectField("role");
                try jw.write("assistant");
                try jw.objectField("content");
                try jw.write(self.content);
                if (self.reasoning) |text| {
                    try jw.objectField("reasoning_content");
                    try jw.write(text);
                }
                try jw.endObject();
            }
        };
        const Choice = struct {
            message: Message,
            finish_reason: []const u8,
            finish_detail: ?routes_mod.FinishDetail,
            pub fn jsonStringify(self: @This(), jw: anytype) !void {
                try jw.beginObject();
                try jw.objectField("index");
                try jw.write(@as(u32, 0));
                try jw.objectField("message");
                try jw.write(self.message);
                try writeServeFinish(jw, self.finish_reason, self.finish_detail);
                try jw.endObject();
            }
        };
        return std.json.Stringify.valueAlloc(allocator, .{
            .id = "chatcmpl-zinc",
            .created = 0,
            .model = "zinc",
            .object = "chat.completion",
            .choices = [_]Choice{.{ .message = .{ .content = content, .reasoning = reasoning }, .finish_reason = finish_reason, .finish_detail = finish_detail }},
            .usage = usage,
            .mtp = mtp,
            .timings = timings,
        }, .{});
    }
    const Choice = struct { index: u32 = 0, text: []const u8, finish_reason: []const u8 };
    return std.json.Stringify.valueAlloc(allocator, .{
        .id = "cmpl-zinc",
        .created = 0,
        .model = "zinc",
        .object = "text_completion",
        .choices = [_]Choice{.{ .text = content, .finish_reason = finish_reason }},
        .usage = usage,
        .mtp = mtp,
        .timings = timings,
    }, .{});
}

fn buildCudaServeErrorJson(allocator: std.mem.Allocator, message: []const u8, mtp: anytype) ![]u8 {
    return std.json.Stringify.valueAlloc(allocator, .{
        .@"error" = .{ .type = "server_error", .message = message },
        .mtp = mtp,
    }, .{});
}

const TestServeMtpCapability = struct {
    supports_mtp: bool,
    default_enabled: bool,
    unavailable_reason: []const u8,
};

test "MTP serving request validates explicit opt-in without disabling defaults" {
    const unsupported = TestServeMtpCapability{ .supports_mtp = false, .default_enabled = false, .unavailable_reason = "This model has no NextN weights" };
    try std.testing.expect(serveMtpRequestError(null, unsupported) == null);
    try std.testing.expect(serveMtpRequestError(false, unsupported) == null);
    const parsed = try std.json.parseFromSlice(ServeReqBody, std.testing.allocator, "{\"prompt\":\"hello\",\"enable_mtp\":true}", .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings(unsupported.unavailable_reason, serveMtpRequestError(parsed.value.enable_mtp, unsupported).?);
    const supported = TestServeMtpCapability{ .supports_mtp = true, .default_enabled = true, .unavailable_reason = "" };
    try std.testing.expect(serveMtpRequestError(true, supported) == null);
    for ([_][]const u8{ "{\"prompt\":\"hello\"}", "{\"prompt\":\"hello\",\"enable_mtp\":null}" }) |body| {
        const request = try std.json.parseFromSlice(ServeReqBody, std.testing.allocator, body, .{});
        defer request.deinit();
        try std.testing.expect(request.value.enable_mtp == null);
    }
}

test "MTP serving health and model discovery report the same runtime capability" {
    const allocator = std.testing.allocator;
    for ([_]TestServeMtpCapability{
        .{ .supports_mtp = true, .default_enabled = true, .unavailable_reason = "" },
        .{ .supports_mtp = true, .default_enabled = false, .unavailable_reason = "" },
        .{ .supports_mtp = false, .default_enabled = false, .unavailable_reason = "MTP requires one request slot" },
    }) |capability| {
        const health = try buildCudaServeHealthJson(allocator, "/fixtures/Qwen3.8-27B-Q4_K_M.gguf", 8192, capability, .{ .pictures = true }, .{ .active_requests = 1, .queued_requests = 2, .uptime_seconds = 3 });
        defer allocator.free(health);
        const models = try buildCudaServeModelsJson(allocator, "/fixtures/Qwen3.8-27B-Q4_K_M.gguf", 8192, true, capability, .{ .pictures = true });
        defer allocator.free(models);
        var parsed_health = try std.json.parseFromSlice(std.json.Value, allocator, health, .{});
        defer parsed_health.deinit();
        var parsed_models = try std.json.parseFromSlice(std.json.Value, allocator, models, .{});
        defer parsed_models.deinit();
        const model = parsed_models.value.object.get("data").?.array.items[0];
        inline for (.{ "supports_mtp", "mtp_default_enabled", "mtp_request_control" }) |field| {
            try std.testing.expectEqual(parsed_health.value.object.get(field).?.bool, model.object.get(field).?.bool);
        }
        try std.testing.expectEqual(capability.supports_mtp, model.object.get("supports_mtp").?.bool);
        try std.testing.expectEqual(capability.default_enabled, model.object.get("mtp_default_enabled").?.bool);
        try std.testing.expectEqualStrings(capability.unavailable_reason, model.object.get("mtp_unavailable_reason").?.string);
        try std.testing.expect(model.object.get("active").?.bool);
        try std.testing.expect(model.object.get("supports_thinking_toggle").?.bool);
        try std.testing.expectEqualStrings("image", model.object.get("input_modalities").?.array.items[1].string);
        // Keep the common discovery contract while adding MTP: the basename ID
        // is also health's active_model and never reveals a parent directory.
        try std.testing.expectEqualStrings("Qwen3.8-27B-Q4_K_M.gguf", model.object.get("id").?.string);
        try std.testing.expectEqualStrings(model.object.get("id").?.string, parsed_health.value.object.get("active_model").?.string);
        try std.testing.expectEqualStrings("zinc", model.object.get("owned_by").?.string);
        try std.testing.expectEqual(@as(i64, 0), model.object.get("created").?.integer);
        try std.testing.expectEqual(@as(i64, 1), parsed_health.value.object.get("schema_version").?.integer);
        inline for (.{ .{ "active_requests", 1 }, .{ "queued_requests", 2 }, .{ "uptime_seconds", 3 } }) |field| {
            try std.testing.expectEqual(@as(i64, field[1]), parsed_health.value.object.get(field[0]).?.integer);
        }
        try std.testing.expect(parsed_health.value.object.get("build") != null);
        try std.testing.expect(parsed_health.value.object.get("capabilities").?.object.get("image_input").?.bool);
        try std.testing.expect(parsed_health.value.object.get("capabilities").?.object.get("browser_ui").?.bool == capabilities_mod.info(capabilities_mod.currentBackend(), null, null, false).capabilities.browser_ui);
        try std.testing.expect(std.mem.indexOf(u8, health, "/fixtures/") == null);
        try std.testing.expect(std.mem.indexOf(u8, models, "/fixtures/") == null);
    }
}

test "accelerator model discovery preserves reload candidates after unload and refreshes MTP after switching" {
    const allocator = std.testing.allocator;
    const entries = [_]accelerator_catalog.Entry{
        .{ .id = "first", .display_name = "First model" },
        .{ .id = "second", .display_name = "Second model" },
    };
    const capability = TestServeMtpCapability{ .supports_mtp = true, .default_enabled = true, .unavailable_reason = "" };
    for ([_]?[]const u8{ "first", null, "second" }) |active_id| {
        const json = try buildAcceleratorModelsJson(allocator, &entries, active_id, 4096, true, capability, .{});
        defer allocator.free(json);
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, json, .{});
        defer parsed.deinit();
        const object = parsed.value.object;
        try std.testing.expect(object.get("supports_model_management").?.bool);
        try std.testing.expect(object.get("supports_model_unload").?.bool);
        try std.testing.expect(!object.get("supports_model_pull").?.bool);
        const data = object.get("data").?.array.items;
        try std.testing.expectEqual(@as(usize, 2), data.len);
        for (data) |item| {
            const model = item.object;
            const active = if (active_id) |id| std.mem.eql(u8, id, model.get("id").?.string) else false;
            try std.testing.expectEqual(active, model.get("active").?.bool);
            try std.testing.expectEqual(active, model.get("supports_mtp").?.bool);
            try std.testing.expectEqual(active, model.get("mtp_default_enabled").?.bool);
            try std.testing.expect(model.get("installed").?.bool);
            try std.testing.expect(model.get("can_activate").?.bool);
            try std.testing.expect(model.get("path") == null);
            // Only the loaded model's are known: here text alone.
            if (active) try std.testing.expectEqual(@as(usize, 1), model.get("input_modalities").?.array.items.len) else try std.testing.expect(model.get("input_modalities") == null);
        }
    }
    const idle = try buildCudaServeHealthJson(allocator, null, 0, TestServeMtpCapability{ .supports_mtp = false, .default_enabled = false, .unavailable_reason = "No model is loaded." }, .{}, .{});
    defer allocator.free(idle);
    var parsed_idle = try std.json.parseFromSlice(std.json.Value, allocator, idle, .{});
    defer parsed_idle.deinit();
    try std.testing.expectEqualStrings("", parsed_idle.value.object.get("model").?.string);
    try std.testing.expect(!parsed_idle.value.object.get("supports_mtp").?.bool);
}

test "accelerator model requests reject stale selection after a switch" {
    try std.testing.expect(acceleratorModelRequestError(null, "active-id", "/fixtures/current.gguf") == null);
    try std.testing.expect(acceleratorModelRequestError("active-id", "active-id", "/fixtures/current.gguf") == null);
    try std.testing.expect(acceleratorModelRequestError("current.gguf", "active-id", "/fixtures/current.gguf") == null);
    try std.testing.expect(acceleratorModelRequestError("q", "active-id", "/fixtures/current.gguf") == null);
    try std.testing.expect(acceleratorModelRequestError("zinc", "active-id", "/fixtures/current.gguf") == null);
    try std.testing.expect(acceleratorModelRequestError("previous-id", "active-id", "/fixtures/current.gguf") != null);
    try std.testing.expect(acceleratorModelRequestError("../current.gguf", "active-id", "/fixtures/current.gguf") != null);
    try std.testing.expect(acceleratorModelRequestError("active-id", null, null) != null);
}

test "MTP terminal stream metadata preserves effective mode and actual fallback" {
    const allocator = std.testing.allocator;
    const result = .{ .requested = @as(?bool, null), .enabled = true, .used = false, .drafted = @as(u64, 0), .accepted = @as(u64, 0), .cycles = @as(u64, 0), .fallback_reason = @as(?[]const u8, "NextN priming failed") };
    for ([_]bool{ true, false }) |is_chat| {
        const usage = ServeUsage.init(3, 1, 2);
        const json = try buildCudaServeFinishJson(allocator, is_chat, "stop", null, result, usage, cudaServeTimings(3, 2, 30_000_000, 20_000_000, false));
        defer allocator.free(json);
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, json, .{});
        defer parsed.deinit();
        try std.testing.expectEqualStrings(if (is_chat) "chatcmpl-zinc" else "cmpl-zinc", parsed.value.object.get("id").?.string);
        try std.testing.expectEqualStrings("zinc", parsed.value.object.get("model").?.string);
        try std.testing.expectEqual(@as(i64, 0), parsed.value.object.get("created").?.integer);
        const mtp = parsed.value.object.get("mtp").?.object;
        try std.testing.expect(mtp.get("requested").? == .null);
        try std.testing.expect(mtp.get("enabled").?.bool);
        try std.testing.expect(!mtp.get("used").?.bool);
        try std.testing.expectEqualStrings("NextN priming failed", mtp.get("fallback_reason").?.string);
        const choice = parsed.value.object.get("choices").?.array.items[0];
        try std.testing.expectEqualStrings("stop", choice.object.get("finish_reason").?.string);
        const counts = parsed.value.object.get("usage").?.object;
        try std.testing.expectEqual(@as(i64, 2), counts.get("completion_tokens").?.integer);
        try std.testing.expectEqual(@as(i64, 5), counts.get("total_tokens").?.integer);
        // Two of the prompt's three tokens came from an earlier request.
        try std.testing.expectEqual(@as(i64, 2), counts.get("prompt_tokens_details").?.object.get("cached_tokens").?.integer);
        const timings = parsed.value.object.get("timings").?.object;
        try std.testing.expectEqualStrings("target-prefill", timings.get("prefill_timing_scope").?.string);
        const rate = timings.get("predicted_per_second").?;
        try std.testing.expectApproxEqAbs(@as(f64, 100), switch (rate) {
            .float => |value| value,
            .integer => |value| @as(f64, @floatFromInt(value)),
            else => return error.InvalidTimingNumber,
        }, 0.001);
    }
}

test "a ROCm chat reports a loop cut as zinc_finish_detail, and nothing otherwise" {
    const allocator = std.testing.allocator;
    const result = .{ .requested = @as(?bool, null), .enabled = false, .used = false, .drafted = @as(u64, 0), .accepted = @as(u64, 0), .cycles = @as(u64, 0), .fallback_reason = @as(?[]const u8, null) };
    const usage = ServeUsage.init(3, 3, 2);
    const timings = cudaServeTimings(3, 2, 30_000_000, 20_000_000, false);
    for ([_]?routes_mod.FinishDetail{ null, .reasoning_loop, .answer_loop }) |detail| {
        const finish = try buildCudaServeFinishJson(allocator, true, "stop", detail, result, usage, timings);
        defer allocator.free(finish);
        const response = try buildCudaServeResponseJson(allocator, true, "Paris", null, "stop", detail, result, usage, timings);
        defer allocator.free(response);
        for ([_][]const u8{ finish, response }) |json| {
            var parsed = try std.json.parseFromSlice(std.json.Value, allocator, json, .{});
            defer parsed.deinit();
            const choice = parsed.value.object.get("choices").?.array.items[0].object;
            try std.testing.expectEqualStrings("stop", choice.get("finish_reason").?.string);
            if (detail) |d| {
                try std.testing.expectEqualStrings(@tagName(d), choice.get("zinc_finish_detail").?.string);
            } else {
                try std.testing.expect(choice.get("zinc_finish_detail") == null);
            }
        }
    }
}

test "a ROCm chat reply carries reasoning_content only when it has reasoning" {
    const allocator = std.testing.allocator;
    const result = .{ .requested = @as(?bool, null), .enabled = false, .used = false, .drafted = @as(u64, 0), .accepted = @as(u64, 0), .cycles = @as(u64, 0), .fallback_reason = @as(?[]const u8, null) };
    const usage = ServeUsage.init(3, 3, 2);
    const timings = cudaServeTimings(3, 2, 30_000_000, 20_000_000, false);
    for ([_]?[]const u8{ null, "Plan \"it\".\nThen answer." }) |reasoning| {
        const json = try buildCudaServeResponseJson(allocator, true, "Paris", reasoning, "stop", null, result, usage, timings);
        defer allocator.free(json);
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, json, .{});
        defer parsed.deinit();
        const message = parsed.value.object.get("choices").?.array.items[0].object.get("message").?.object;
        try std.testing.expectEqualStrings("assistant", message.get("role").?.string);
        try std.testing.expectEqualStrings("Paris", message.get("content").?.string);
        if (reasoning) |text| {
            try std.testing.expectEqualStrings(text, message.get("reasoning_content").?.string);
        } else {
            try std.testing.expect(message.get("reasoning_content") == null);
        }
    }
    var buf: [4096]u8 = undefined;
    const chunk = try formatDeltaChunkJson(&buf, "Plan \"it\"", true, "reasoning_content");
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, chunk, .{});
    defer parsed.deinit();
    const delta = parsed.value.object.get("choices").?.array.items[0].object.get("delta").?.object;
    try std.testing.expectEqualStrings("Plan \"it\"", delta.get("reasoning_content").?.string);
    try std.testing.expect(delta.get("content") == null);
}

test "MTP serving response metadata describes emitted tokens and exact content" {
    const allocator = std.testing.allocator;
    const content = "Zig \"code\"\nline\t<&>";
    // A request can prime the drafter and finish without entering verification.
    const result = .{ .requested = @as(?bool, true), .enabled = true, .used = false, .drafted = @as(u64, 0), .accepted = @as(u64, 0), .cycles = @as(u64, 0), .fallback_reason = @as(?[]const u8, null) };
    const usage = ServeUsage.init(3, 0, 1);
    try std.testing.expectEqual(@as(usize, 0), usage.prompt_tokens_details.cached_tokens);
    for ([_]bool{ true, false }) |is_chat| {
        const json = try buildCudaServeResponseJson(allocator, is_chat, content, null, "length", null, result, usage, cudaServeTimings(3, 1, 30_000_000, 0, true));
        defer allocator.free(json);
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, json, .{});
        defer parsed.deinit();
        const choice = parsed.value.object.get("choices").?.array.items[0].object;
        const actual = if (is_chat) choice.get("message").?.object.get("content").?.string else choice.get("text").?.string;
        try std.testing.expectEqualStrings(content, actual);
        try std.testing.expect(!parsed.value.object.get("mtp").?.object.get("used").?.bool);
        try std.testing.expectEqual(@as(i64, 1), parsed.value.object.get("usage").?.object.get("completion_tokens").?.integer);
        const timings = parsed.value.object.get("timings").?.object;
        try std.testing.expectEqual(@as(i64, 1), timings.get("predicted_n").?.integer);
        try std.testing.expectEqualStrings("target-and-draft-prefill", timings.get("prefill_timing_scope").?.string);
        const rate = timings.get("predicted_per_second").?;
        try std.testing.expectEqual(@as(f64, 0), switch (rate) {
            .float => |value| value,
            .integer => |value| @as(f64, @floatFromInt(value)),
            else => return error.InvalidTimingNumber,
        });
    }
}

test "MTP serving errors preserve execution status and explain fallback" {
    const allocator = std.testing.allocator;
    const result = .{ .requested = @as(?bool, true), .enabled = true, .used = false, .drafted = @as(u64, 0), .accepted = @as(u64, 0), .cycles = @as(u64, 0), .fallback_reason = @as(?[]const u8, "GPU execution failed") };
    const json = try buildCudaServeErrorJson(allocator, "GPU generation failed", result);
    defer allocator.free(json);
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, json, .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings("GPU generation failed", parsed.value.object.get("error").?.object.get("message").?.string);
    try std.testing.expect(!parsed.value.object.get("mtp").?.object.get("used").?.bool);
    try std.testing.expectEqualStrings("GPU execution failed", parsed.value.object.get("mtp").?.object.get("fallback_reason").?.string);
}

test "MTP serving stop tokens take precedence over an exact output budget" {
    try std.testing.expectEqualStrings("stop", cudaServeFinishReason(1, 1, 2, 2, null));
    try std.testing.expectEqualStrings("stop", cudaServeFinishReason(4, 4, 10, 2, 10));
    try std.testing.expectEqualStrings("stop", cudaServeFinishReason(5, 5, 2, 2, 10));
    try std.testing.expectEqualStrings("length", cudaServeFinishReason(1, 1, 7, 2, 10));
    try std.testing.expectEqualStrings("length", cudaServeFinishReason(4, 4, 7, 2, null));
    try std.testing.expectEqualStrings("stop", cudaServeFinishReason(3, 4, 7, 2, null));
    try std.testing.expectEqualStrings("stop", cudaServeFinishReason(0, 1, null, 2, null));
}

const AcceleratorActionBody = struct {
    model: ?[]const u8 = null,
    model_id: ?[]const u8 = null,
};

fn tryBeginAcceleratorChange(lifecycle: *host_io.RwLock) error{ModelBusy}!void {
    if (!lifecycle.tryLock()) return error.ModelBusy;
}

test "accelerator lifecycle refuses model changes while a request owns a lease" {
    var lifecycle: host_io.RwLock = .{};
    lifecycle.lockShared();
    try std.testing.expectError(error.ModelBusy, tryBeginAcceleratorChange(&lifecycle));
    lifecycle.unlockShared();
    try tryBeginAcceleratorChange(&lifecycle);
    // No new generation may enter while model resources are being replaced.
    try std.testing.expect(!lifecycle.tryLockShared());
    lifecycle.unlock();
    lifecycle.lockShared();
    lifecycle.unlockShared();
}

fn acceleratorModelRequestError(requested: ?[]const u8, active_id: ?[]const u8, active_path: ?[]const u8) ?[]const u8 {
    const id = requested orelse return null;
    if (id.len == 0) return null;
    // Existing benchmark/OpenAI clients use these aliases for the active model.
    // Explicit advertised IDs still reject stale selections after a switch.
    if (active_id != null and (std.mem.eql(u8, id, "q") or std.mem.eql(u8, id, "zinc"))) return null;
    if (active_id) |current| if (std.mem.eql(u8, id, current)) return null;
    if (active_path) |path| if (std.mem.eql(u8, id, std.fs.path.basename(path))) return null;
    return "The requested model is not active. Refresh the model list and load it before generating.";
}

fn acceleratorUnloadTargetMatches(requested: ?[]const u8, active_id: ?[]const u8) bool {
    // Repeated unload is safe even if the original target is no longer loaded.
    const current = active_id orelse return true;
    const target = requested orelse return true;
    return target.len == 0 or std.mem.eql(u8, target, current);
}

fn buildAcceleratorUnloadJson(allocator: std.mem.Allocator, unloaded: bool) ![]u8 {
    return std.json.Stringify.valueAlloc(allocator, .{ .object = "model.unload", .unloaded_from_gpu = unloaded, .active = false, .deleted_model = false }, .{});
}

test "accelerator unload is idempotent and rejects only a different active target" {
    try std.testing.expect(acceleratorUnloadTargetMatches("previous", null));
    try std.testing.expect(acceleratorUnloadTargetMatches(null, null));
    try std.testing.expect(acceleratorUnloadTargetMatches(null, "current"));
    try std.testing.expect(acceleratorUnloadTargetMatches("", "current"));
    try std.testing.expect(acceleratorUnloadTargetMatches("current", "current"));
    try std.testing.expect(!acceleratorUnloadTargetMatches("previous", "current"));
    for ([_]bool{ true, false }) |unloaded| {
        const json = try buildAcceleratorUnloadJson(std.testing.allocator, unloaded);
        defer std.testing.allocator.free(json);
        var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, json, .{});
        defer parsed.deinit();
        const result = parsed.value.object;
        try std.testing.expectEqualStrings("model.unload", result.get("object").?.string);
        try std.testing.expectEqual(unloaded, result.get("unloaded_from_gpu").?.bool);
        try std.testing.expect(!result.get("active").?.bool);
        try std.testing.expect(!result.get("deleted_model").?.bool);
        try std.testing.expect(result.get("unloaded") == null);
    }
}

fn handleAcceleratorAction(manager: *AcceleratorManager, conn: *http_mod.Connection, body: []const u8, activate: bool, allocator: std.mem.Allocator) !void {
    const action_body = if (std.mem.trim(u8, body, " \r\n\t").len == 0) "{}" else body;
    const parsed = std.json.parseFromSlice(AcceleratorActionBody, allocator, action_body, .{ .ignore_unknown_fields = true }) catch {
        try conn.sendError(400, "invalid_request_error", "Invalid JSON in model action");
        return;
    };
    defer parsed.deinit();
    tryBeginAcceleratorChange(&manager.lifecycle) catch {
        try conn.sendError(409, "model_busy", "The model is in use. Wait for the current replies to finish.");
        return;
    };
    defer manager.lifecycle.unlock();
    const requested = parsed.value.model orelse parsed.value.model_id;
    if (activate) {
        const id = requested orelse {
            try conn.sendError(400, "invalid_request_error", "A model id is required");
            return;
        };
        const entry = manager.inventory.find(id) orelse {
            try conn.sendError(400, "invalid_request_error", "Unknown installed model id");
            return;
        };
        if (!entry.can_activate or !entry.supported_on_current_gpu or !entry.fits_current_gpu) {
            try conn.sendError(400, "invalid_request_error", "This model is not supported or does not fit the current GPU");
            return;
        }
        if (entry.managed) managed_mod.warnIfOutdated(entry.id, manager.allocator);
        manager.activate(entry) catch |err| {
            log.warn("Model activation failed: {s}", .{@errorName(err)});
            const invalid = err == error.InvalidModel or err == error.UnsupportedModelArchitecture or err == error.UnsupportedKvCacheConfiguration or err == error.ModelDoesNotFit;
            try conn.sendError(if (invalid) 400 else 500, if (invalid) "invalid_request_error" else "model_load_error", if (err == error.ModelDoesNotFit) "The model weights exceed the GPU memory budget. Select a smaller model." else if (invalid) "The model file or cache configuration is not supported by this backend." else if (manager.current != null) "Could not load the model. The previous model remains available." else "Could not load the model. No model is loaded; select an installed model to try again.");
            return;
        };
        const response = try std.json.Stringify.valueAlloc(allocator, .{ .object = "model.activation", .id = entry.id, .active = true }, .{});
        defer allocator.free(response);
        try conn.sendJson(200, response);
    } else {
        if (!acceleratorUnloadTargetMatches(requested, if (manager.current) |current| current.entry.id else null)) {
            try conn.sendError(409, "model_changed", "The active model changed. Refresh before unloading.");
            return;
        }
        const unloaded = manager.current != null;
        manager.unload();
        // Exclusive lifecycle ownership still prevents a new generation here.
        host_memory_mod.reclaimIdlePages();
        const response = try buildAcceleratorUnloadJson(allocator, unloaded);
        defer allocator.free(response);
        try conn.sendJson(200, response);
    }
}

fn handleServeConn(ctx: *ServeConnCtx) void {
    defer ctx.allocator.destroy(ctx);
    var conn = ctx.conn;
    defer conn.close();
    const req = conn.readRequest() catch return;
    const manager = ctx.manager;
    if (req.method == .OPTIONS) {
        conn.sendJson(200, "{}") catch {};
        return;
    }
    if (comptime gpu.is_rocm) {
        if (req.method == .GET and (std.mem.eql(u8, req.path, "/") or std.mem.eql(u8, req.path, "/chat"))) {
            routes_mod.serveChatUi(&conn) catch {};
            return;
        }
    }
    if (req.method == .POST and (std.mem.eql(u8, req.path, "/v1/models/activate") or std.mem.eql(u8, req.path, "/v1/models/unload"))) {
        handleAcceleratorAction(manager, &conn, req.body, std.mem.eql(u8, req.path, "/v1/models/activate"), ctx.allocator) catch |err| log.warn("Model action response failed: {s}", .{@errorName(err)});
        return;
    }
    if (req.method == .POST and std.mem.eql(u8, req.path, "/v1/chat/reset")) {
        const parsed = std.json.parseFromSlice(struct { session_id: []const u8 = "" }, ctx.allocator, req.body, .{ .ignore_unknown_fields = true }) catch {
            conn.sendError(400, "invalid_request_error", "Invalid chat reset request") catch {};
            return;
        };
        defer parsed.deinit();
        tryBeginAcceleratorChange(&manager.lifecycle) catch {
            conn.sendError(409, "model_busy", "Wait for the current replies to finish before resetting chat") catch {};
            return;
        };
        defer manager.lifecycle.unlock();
        // Accelerator serving resets KV/SSM at every request boundary and has no
        // cross-request prompt reuse. No live buffers need mutating here.
        conn.sendJson(200, "{\"object\":\"chat.reset\",\"reset\":true}") catch {};
        return;
    }
    manager.lifecycle.lockShared();
    defer manager.lifecycle.unlockShared();
    const current = manager.current;
    const active_id = if (current) |resource| resource.entry.id else null;
    const active_context = if (current) |resource| resource.slot_ctx else 0;
    const capability = manager.capability();
    const does: ModelDoes = if (current) |resource| .{
        .sampling = resource.engine.?.samplingSupported(),
        .pictures = resource.engine.?.picturesUnavailableReason() == null,
    } else .{};
    if (req.method == .GET and std.mem.eql(u8, req.path, "/health")) {
        if (current) |resource| {
            if (resource.engine.?.executionFailed()) {
                conn.sendError(503, "server_error", "GPU execution failed; restart the server") catch {};
                return;
            }
        }
        const counts: cuda_serve_mod.ServeEngine.RequestCounts = if (current) |resource| resource.engine.?.requestCounts() else .{ .active = 0, .queued = 0 };
        const body = buildCudaServeHealthJson(ctx.allocator, active_id, active_context, capability, does, .{
            .active_requests = counts.active,
            .queued_requests = counts.queued,
            .uptime_seconds = @intCast(@max(host_io.timestamp() - manager.started_at, 0)),
        }) catch {
            conn.sendError(500, "server_error", "Failed to describe runtime capability") catch {};
            return;
        };
        defer ctx.allocator.free(body);
        conn.sendJson(200, body) catch {};
        return;
    }
    if (req.method == .GET and std.mem.eql(u8, req.path, "/v1/capabilities")) {
        const info = acceleratorInfo(active_id, active_context, does) catch return;
        const body = std.json.Stringify.valueAlloc(ctx.allocator, info, .{}) catch return;
        defer ctx.allocator.free(body);
        conn.sendJson(200, body) catch {};
        return;
    }
    if (req.method == .GET and std.mem.eql(u8, req.path, "/v1/models")) {
        const body = buildAcceleratorModelsJson(ctx.allocator, manager.inventory.entries.items, active_id, active_context, if (current) |r| r.tokenizer.?.supportsThinkingToggle() else false, capability, does) catch {
            conn.sendError(500, "server_error", "Failed to describe installed models") catch {};
            return;
        };
        defer ctx.allocator.free(body);
        conn.sendJson(200, body) catch {};
        return;
    }
    if (req.method == .GET and std.mem.eql(u8, req.path, "/stats")) {
        var sbuf: [256]u8 = undefined;
        const js = if (current) |r| r.engine.?.statsJson(&sbuf) catch "{}" else "{}";
        conn.sendJson(200, js) catch {};
        return;
    }
    const is_gen = req.method == .POST and (std.mem.eql(u8, req.path, "/v1/completions") or std.mem.eql(u8, req.path, "/v1/chat/completions") or std.mem.eql(u8, req.path, "/generate"));
    if (!is_gen) {
        conn.sendError(404, "not_found", "unknown route") catch {};
        return;
    }
    const resource = current orelse {
        conn.sendError(503, "model_not_loaded", "No model is loaded. Select an installed model first.") catch {};
        return;
    };
    const parsed_model = std.json.parseFromSlice(struct { model: ?[]const u8 = null }, ctx.allocator, req.body, .{ .ignore_unknown_fields = true }) catch {
        conn.sendError(400, "invalid_request_error", "Invalid JSON request") catch {};
        return;
    };
    defer parsed_model.deinit();
    var active = ServeGenerateCtx{
        .engine = resource.engine.?,
        .tokenizer = resource.tokenizer.?,
        .allocator = ctx.allocator,
        .debug_ids = resource.debug_ids,
        .default_max = if (manager.config.max_tokens_explicit) manager.config.max_tokens else null,
        .slot_ctx = resource.slot_ctx,
        .model_path = resource.entry.path,
        .model_error = acceleratorModelRequestError(parsed_model.value.model, resource.entry.id, resource.entry.path),
    };
    const is_chat = std.mem.eql(u8, req.path, "/v1/chat/completions");
    handleServeGenerate(&active, &conn, req.body, is_chat) catch |err| log.warn("serve request failed: {s}", .{@errorName(err)});
}

fn handleServeGenerate(ctx: *ServeGenerateCtx, conn: *http_mod.Connection, body: []const u8, is_chat: bool) !void {
    const allocator = ctx.allocator;

    const parsed = std.json.parseFromSlice(ServeReqBody, allocator, body, .{ .ignore_unknown_fields = true }) catch {
        try conn.sendError(400, "invalid_request_error", "bad json");
        return;
    };
    defer parsed.deinit();
    if (serveMtpRequestError(parsed.value.enable_mtp, ctx.engine.mtpCapability())) |message| {
        try conn.sendError(400, "invalid_request_error", message);
        return;
    }
    var max_tokens = parsed.value.tokenLimit(is_chat, ctx.default_max) catch {
        try conn.sendError(400, "invalid_request_error", "max_tokens and max_completion_tokens must agree when both are provided");
        return;
    };
    const reasoning_format_splits = routes_mod.reasoningFormatSplits(parsed.value.reasoning_format) catch {
        try conn.sendError(400, "invalid_request_error", routes_mod.reasoning_format_error);
        return;
    };

    // ── Build the prompt token ids ───────────────────────────────────────────
    var prompt_tokens: []u32 = undefined;
    var owns_tokens = false;
    // Whether the chat prompt leaves the model inside its reasoning (`<think>`).
    var prompt_opens_reasoning = false;
    const stream_response = serveStreams(parsed.value);
    var enable_thinking = parsed.value.enable_thinking;
    var tools_active = false;
    var chat_request: ?routes_mod.ParsedChatRequest = null;
    defer if (chat_request) |*chat| chat.deinit();
    var tool_definitions: []const tool_format_mod.ToolDefinition = &.{};
    var forced_tool_name: ?[]u8 = null;
    defer if (forced_tool_name) |name| allocator.free(name);
    var forced_tool_first_arg: ?[]u8 = null;
    defer if (forced_tool_first_arg) |name| allocator.free(name);
    const enable_mtp = parsed.value.enable_mtp;

    if (ctx.debug_ids) {
        // Gate contract: body is JSON {"prompt":"t0,t1,...","max_tokens":N}; the
        // prompt is raw comma-separated token ids — bypasses tokenizer + detok so
        // the streamed ids compare exactly to the isolated reference.
        const ptxt = parsed.value.prompt orelse {
            try conn.sendError(400, "invalid_request_error", "missing prompt");
            return;
        };
        prompt_tokens = try parseTokenIdList(allocator, ptxt);
        owns_tokens = true;
    } else {
        var prompt_text: []const u8 = "";
        var chat_buf: ?[]u8 = null;
        defer if (chat_buf) |b| allocator.free(b);
        if (is_chat) {
            chat_request = routes_mod.parseChatRequest(allocator, body) catch {
                try conn.sendError(400, "invalid_request_error", "invalid chat messages or tools");
                return;
            };
            const chat = &chat_request.?;
            tool_definitions = chat.tools;
            if (routes_mod.checkReasoningEffort(chat, ctx.tokenizer)) |message| {
                try conn.sendError(400, "invalid_request_error", message);
                return;
            }
            routes_mod.prepareChatForTokenizer(chat, ctx.tokenizer) catch {
                try conn.sendError(400, "invalid_request_error", "invalid tool-call history");
                return;
            };
            // Content arrays, tool schemas and tool results parse as in the
            // Vulkan/Metal API; the shaping below is this backend's own and is
            // shared with `zinc-chat-render --server rocm`.
            const shape = routes_mod.shapeAcceleratorChatRequest(chat, ctx.tokenizer);
            if (chat.roles.len == 0) {
                try conn.sendError(400, "invalid_request_error", "missing messages");
                return;
            }
            tools_active = shape.tools_active;
            enable_thinking = shape.enable_thinking;
            const skip_thinking = shape.skip_thinking_template;
            if (tool_format_mod.forTokenizer(ctx.tokenizer).usesJsonPrefill()) {
                if (routes_mod.forcedSingleToolName(chat.tools, chat.tool_choice)) |name| {
                    forced_tool_name = try allocator.dupe(u8, name);
                    forced_tool_first_arg = try routes_mod.forcedSingleToolFirstArgumentNameAlloc(allocator, chat.tools, chat.tool_choice);
                }
            }
            const buf = routes_mod.allocChatPrompt(allocator, ctx.tokenizer, chat.roles, chat.contents, enable_thinking, skip_thinking, chat.tools, chat.tool_choice, chat.reasoning_effort) catch |err| {
                try conn.sendError(400, "invalid_request_error", "chat template failed");
                log.warn("chat template: {s}", .{@errorName(err)});
                return;
            };
            chat_buf = buf;
            prompt_text = buf;
            prompt_opens_reasoning = routes_mod.promptOpensReasoning(buf);
        } else {
            prompt_text = parsed.value.prompt orelse {
                try conn.sendError(400, "invalid_request_error", "missing prompt");
                return;
            };
        }
        prompt_tokens = try ctx.tokenizer.encodePrompt(prompt_text, allocator);
        owns_tokens = true;
    }
    defer if (owns_tokens) allocator.free(prompt_tokens);

    // A malformed body has had its 400 above, whatever model it names; only a
    // valid request learns that its model is not the active one.
    if (ctx.model_error) |message| {
        try conn.sendError(409, "model_changed", message);
        return;
    }

    // Until the request is over: the engine reads them with the prompt.
    var pictures: []request_pictures.Picture = &.{};
    defer request_pictures.free(allocator, pictures);
    if (chat_request) |chat| if (chat.pictures.len > 0) {
        const reader = request_pictures.Reader.of(ctx.tokenizer) orelse {
            try conn.sendError(400, "invalid_request_error", request_pictures.unsupported);
            return;
        };
        if (ctx.engine.picturesUnavailableReason()) |reason| {
            try conn.sendError(400, "invalid_request_error", reason);
            return;
        }
        var problem: request_pictures.Problem = .{};
        pictures = request_pictures.read(allocator, reader, chat.pictures, ctx.slot_ctx -| @as(u32, @intCast(prompt_tokens.len)), &problem) catch |err| {
            if (err != error.BadPicture) return err;
            try conn.sendError(400, "invalid_request_error", problem.message());
            return;
        };
        const whole = request_pictures.place(allocator, prompt_tokens, request_pictures.Ids.of(ctx.tokenizer, reader).?, pictures) catch |err| {
            if (err != error.PictureMarks) return err;
            try conn.sendError(400, "invalid_request_error", request_pictures.unplaced(reader, &problem));
            return;
        };
        allocator.free(prompt_tokens);
        prompt_tokens = whole;
    };

    const template_kind = ctx.tokenizer.detectTemplateKind();
    // Models that write every message of a reply to a channel: reasoning, text
    // and calls are read from there.
    const channels = if (is_chat and !ctx.debug_ids) tool_format_mod.forTokenizer(ctx.tokenizer).channels else null;
    const structured_chat = is_chat and !ctx.debug_ids and
        (template_kind == .atem or template_kind == .openai_moe or template_kind == .inkling2);
    // ATEM models always begin on their private reasoning channel. Expose that
    // channel by default (callers can still request enable_thinking=false), or a
    // short completion that has not reached the final channel serializes as an
    // empty assistant message even though the model generated valid tokens.
    const thinking_enabled = structured_chat and (enable_thinking orelse (template_kind == .atem or template_kind == .inkling2)) and
        (ctx.tokenizer.supportsThinkingToggle() or template_kind == .atem);
    // A reply to a prompt that opened `<think>` reasons first and closes the
    // block with a bare `</think>`. Its reasoning goes in `reasoning_content`
    // and the rest in `content`, as OpenAI-compatible servers return it,
    // unless the request asked for `reasoning_format: "none"`.
    const split_reasoning = is_chat and !ctx.debug_ids and !structured_chat and prompt_opens_reasoning and
        forced_tool_name == null and reasoning_format_splits;
    var reasoning_stream: routes_mod.ReasoningStream = .{};
    var channel_reply: ServeChannelReply = .{
        .stream = .{ .dialect = channels orelse .glimmer },
        .reasoning = if (!thinking_enabled) .hidden else if (reasoning_format_splits) .field else .tagged,
        // A request without tools, or that turned them off, gets no calls.
        .tools = if (tools_active) tool_definitions else &.{},
        .allocator = allocator,
    };
    defer channel_reply.controls.deinit(allocator);

    if (prompt_tokens.len == 0) {
        try conn.sendError(400, "invalid_request_error", "empty prompt");
        return;
    }
    // Clamp so prompt + generated never exceeds the slot KV depth.
    if (prompt_tokens.len >= ctx.slot_ctx) {
        try conn.sendError(400, "invalid_request_error", "prompt longer than context");
        return;
    }
    const room: u32 = ctx.slot_ctx - @as(u32, @intCast(prompt_tokens.len));
    if (max_tokens == 0 or max_tokens > room) max_tokens = room;

    const structured_capacity = @max(@as(usize, 64 * 1024), @as(usize, ctx.slot_ctx) * 32 + 256);
    const structured_buf: ?[]u8 = if (structured_chat and channels == null) try allocator.alloc(u8, structured_capacity) else null;
    defer if (structured_buf) |buf_to_free| allocator.free(buf_to_free);

    // ── Submit + stream ──────────────────────────────────────────────────────
    var chan = cuda_serve_mod.ReqChannel{};
    const sampling = parsed.value.sampling(@truncate(@as(u128, @bitCast(host_io.nanoTimestamp()))));
    const id = ctx.engine.submitWithOptions(prompt_tokens, max_tokens, &chan, .{ .enable_mtp = enable_mtp, .sampling = sampling, .pictures = pictures }) catch |err| {
        if (err == error.MtpUnavailable) {
            try conn.sendError(400, "invalid_request_error", ctx.engine.mtpCapability().unavailable_reason);
            return;
        }
        try conn.sendError(500, "server_error", "enqueue failed");
        return;
    };
    // From here the worker borrows `prompt_tokens` + `chan`; do not return without
    // draining to `finished` (so the worker is done touching them) then `finish`.
    defer {
        // Also covers any future allocation/write error added below: never
        // release a lifecycle lease while the worker still borrows this stack.
        drainQuietly(ctx.engine, &chan);
        ctx.engine.finish(id, &chan);
    }

    if (stream_response) {
        var opened = true;
        conn.sendSseStart() catch {
            opened = false;
        };
        // OpenAI chat streams open with the assistant role before any content.
        if (opened and is_chat) conn.writeSseEvent(serve_role_chunk) catch {
            opened = false;
        };
        if (!opened) {
            // Client gone before headers — still drain the engine so it frees the slot.
            ctx.engine.cancel(&chan);
            drainQuietly(ctx.engine, &chan);
            return;
        }
    }

    var buf: [32]u32 = undefined;
    var dec_buf: [256]u8 = undefined;
    var json_buf: [1024]u8 = undefined;
    var output: std.ArrayList(u8) = .empty;
    defer output.deinit(allocator);
    var stream_pending: std.ArrayList(u8) = .empty;
    defer stream_pending.deinit(allocator);
    var sent_structured_len: usize = 0;
    var write_failed = false;
    var generation_failed = false;
    var ended_on_eog = false;
    var last_generated_token: ?u32 = null;
    var detector = tool_format_mod.StreamingDetector{ .allocator = allocator, .tools = tool_definitions, .native_gemma = tool_format_mod.forTokenizer(ctx.tokenizer).native_gemma };
    defer detector.deinit();
    var any_tool_call_emitted = false;
    var tool_call_index: u32 = 0;
    var sent_tool_text_len: usize = 0;
    var last_tool_keepalive_ns = host_io.nanoTimestamp();
    // The loop check every chat without tools gets, as on the Vulkan and Metal
    // server (`routes_mod.findChatLoop`). It runs once per engine chunk, so an
    // MTP burst is judged once it is accepted, and only when the chunk ended a
    // line or `serve_loop_check_tokens` tokens have passed since the last check.
    const loop_check = is_chat and !tools_active and !ctx.debug_ids and routes_mod.loopCheckEnabled();
    const loop_in_reasoning = thinking_enabled or prompt_opens_reasoning;
    var loop_stop: ?routes_mod.ChatLoop = null;
    var loop_checked_len: usize = 0;
    var loop_unchecked_tokens: usize = 0;
    // A prefill sends no tokens while it runs, minutes for a long prompt the
    // server prefills a token at a time. Wake once a second meanwhile to
    // check the client as the other servers do (prefill_progress.zig): a
    // stream gets an SSE comment, which fails once the client has gone; a
    // plain request is checked for a reset. A client that has gone cancels
    // the request, so the worker stops it between tokens.
    var progress = @import("server/prefill_progress.zig").ConnectionProgress(http_mod.Connection){
        .conn = conn,
        .streaming = stream_response,
        .last_keepalive_ns = host_io.nanoTimestamp(),
    };
    while (true) {
        const ch = ctx.engine.nextChunkTimed(&chan, &buf, std.time.ns_per_s);
        // An empty chunk is drained, so a failed one is also finished.
        if (ch.n == 0 and !ch.finished and !ch.failed) {
            if (!write_failed and !@TypeOf(progress).poll(&progress)) {
                write_failed = true;
                ctx.engine.cancel(&chan);
            }
            continue;
        }
        if (ch.n > 0) last_generated_token = buf[ch.n - 1];
        generation_failed = generation_failed or ch.failed;
        // A tool call may buffer thousands of tokens before its closing tag.
        // Keep the stream live and detect a disconnected client while waiting.
        const now_ns = host_io.nanoTimestamp();
        if (stream_response and tools_active and !write_failed and now_ns - last_tool_keepalive_ns >= std.time.ns_per_s) {
            conn.writeSseComment("keepalive") catch {
                write_failed = true;
                // The worker borrows chan/prompt_tokens until finished: cancel
                // immediately, then keep draining rather than returning early.
                ctx.engine.cancel(&chan);
            };
            last_tool_keepalive_ns = now_ns;
        }
        var i: usize = 0;
        while (i < ch.n) : (i += 1) {
            const tok = buf[i];
            if (write_failed or loop_stop != null) continue; // keep draining the engine, stop writing
            // The worker counts EOS for scheduling/usage; it is a control token,
            // not visible assistant text or a tool-result history fragment.
            if (ctx.tokenizer.isEndOfGeneration(tok)) {
                ended_on_eog = true;
                if (!ctx.debug_ids) continue;
            }
            if (!stream_response) {
                if (ctx.debug_ids) {
                    if (output.items.len != 0) output.append(allocator, ',') catch {
                        write_failed = true;
                        continue;
                    };
                    output.print(allocator, "{d}", .{tok}) catch {
                        write_failed = true;
                        continue;
                    };
                } else {
                    const text = ctx.tokenizer.decodeToken(tok, &dec_buf);
                    if (channels != null) channel_reply.note(text, output.items.len) catch {
                        write_failed = true;
                        continue;
                    };
                    output.appendSlice(allocator, text) catch {
                        write_failed = true;
                        continue;
                    };
                }
            } else if (ctx.debug_ids) {
                const payload = std.fmt.bufPrint(&json_buf, "{d}", .{tok}) catch continue;
                conn.writeSseEvent(payload) catch {
                    write_failed = true;
                };
            } else if (channels != null) {
                const text = ctx.tokenizer.decodeToken(tok, &dec_buf);
                channel_reply.note(text, output.items.len) catch {
                    write_failed = true;
                    continue;
                };
                output.appendSlice(allocator, text) catch {
                    write_failed = true;
                    continue;
                };
                channel_reply.write(conn, routes_mod.completeUtf8Prefix(output.items), false) catch {
                    write_failed = true;
                };
            } else if (tools_active) {
                output.appendSlice(allocator, ctx.tokenizer.decodeToken(tok, &dec_buf)) catch {
                    write_failed = true;
                    continue;
                };
                // Token byte pieces can split a UTF-8 code point. Hold that
                // suffix until the next token before serializing an SSE event.
                const visible_tool_text = if (detector.native_gemma) tool_format_mod.gemma.visibleText(output.items) else output.items;
                if (split_reasoning) {
                    // Only the answer after `</think>` can hold tool calls.
                    const piece = reasoning_stream.next(routes_mod.completeUtf8Prefix(visible_tool_text), false);
                    writeServeReasoningPiece(conn, piece, &detector, &any_tool_call_emitted, &tool_call_index, allocator) catch {
                        write_failed = true;
                    };
                    continue;
                }
                const pending = routes_mod.completeUtf8Prefix(visible_tool_text[@min(sent_tool_text_len, visible_tool_text.len)..]);
                if (forced_tool_name == null and pending.len > 0 and std.unicode.utf8ValidateSlice(pending)) {
                    routes_mod.streamTextViaDetector(conn, pending, "chatcmpl-zinc", 0, "zinc", &detector, &any_tool_call_emitted, &tool_call_index, allocator, true) catch {
                        write_failed = true;
                    };
                    sent_tool_text_len += pending.len;
                }
            } else if (structured_chat) {
                const text = ctx.tokenizer.decodeToken(tok, &dec_buf);
                output.appendSlice(allocator, text) catch {
                    write_failed = true;
                    continue;
                };
                const normalized = routes_mod.completeUtf8Prefix(routes_mod.normalizeStructuredAssistantOutput(
                    ctx.tokenizer,
                    output.items,
                    thinking_enabled,
                    structured_buf.?,
                ) catch "");
                if (normalized.len > sent_structured_len and std.unicode.utf8ValidateSlice(normalized[sent_structured_len..])) {
                    writeServeContent(conn, normalized[sent_structured_len..], is_chat) catch {
                        write_failed = true;
                        continue;
                    };
                    sent_structured_len = normalized.len;
                }
            } else if (split_reasoning) {
                output.appendSlice(allocator, ctx.tokenizer.decodeToken(tok, &dec_buf)) catch {
                    write_failed = true;
                    continue;
                };
                const piece = reasoning_stream.next(routes_mod.completeUtf8Prefix(output.items), false);
                writeServeReasoningPiece(conn, piece, null, null, null, allocator) catch {
                    write_failed = true;
                };
            } else {
                const text = ctx.tokenizer.decodeToken(tok, &dec_buf);
                stream_pending.appendSlice(allocator, text) catch {
                    write_failed = true;
                    continue;
                };
                // The other paths keep the whole text in `output`; the loop check needs it here too.
                if (loop_check) output.appendSlice(allocator, text) catch {
                    write_failed = true;
                    continue;
                };
                const complete = routes_mod.completeUtf8Prefix(stream_pending.items);
                if (complete.len == 0) continue;
                writeServeContent(conn, complete, is_chat) catch {
                    write_failed = true;
                };
                const remaining = stream_pending.items.len - complete.len;
                std.mem.copyForwards(u8, stream_pending.items, stream_pending.items[complete.len..]);
                stream_pending.shrinkRetainingCapacity(remaining);
            }
        }
        if (loop_check and loop_stop == null and !write_failed) {
            loop_unchecked_tokens += ch.n;
            const text = output.items;
            // The line form only judges text that ends a line.
            const end: ?usize = if (std.mem.lastIndexOfScalar(u8, text[loop_checked_len..], '\n')) |rel|
                loop_checked_len + rel + 1
            else if (loop_unchecked_tokens >= serve_loop_check_tokens or ch.finished)
                text.len
            else
                null;
            if (end) |checked| {
                loop_checked_len = checked;
                loop_unchecked_tokens = 0;
                if (routes_mod.findChatLoop(template_kind == .inkling2, text[0..checked], loop_in_reasoning)) |found| {
                    // A stream has already sent the loop it was cut for: it ends
                    // here, and nothing sent is taken back. A reply that is not
                    // streamed is cut back to the loop's first copy below.
                    loop_stop = found;
                    ctx.engine.cancel(&chan);
                    var req_id_buf: [32]u8 = undefined;
                    routes_mod.logChatLoop(std.fmt.bufPrint(&req_id_buf, "request {d}", .{id}) catch "request", found.detail, found.loop, chan.consumed);
                }
            }
        }
        if (write_failed) ctx.engine.cancel(&chan);
        if (ch.finished) break;
    }
    if (loop_stop) |found| {
        if (!stream_response) output.shrinkRetainingCapacity(@min(found.cut, output.items.len));
    }
    const finish_detail: ?routes_mod.FinishDetail = if (loop_stop) |found| found.detail else null;
    const generated_tokens = chan.consumed;
    const finish_reason = if (ended_on_eog or loop_stop != null) "stop" else cudaServeFinishReason(generated_tokens, max_tokens, last_generated_token, ctx.engine.eos, ctx.engine.eot);
    // Usage counts the canonical prompt; timing counts only rows actually
    // computed, preserving prompt-cache benchmark semantics.
    const usage = ServeUsage.init(prompt_tokens.len, chan.prefill_tokens, generated_tokens);
    const timings = cudaServeTimings(@intCast(chan.prefill_tokens), generated_tokens, chan.prefill_wall_ns, chan.decode_wall_ns, chan.prefill_includes_draft_priming);
    logServeTimings(@intCast(chan.prefill_tokens), generated_tokens, chan.prefill_wall_ns, chan.decode_wall_ns);
    if (generation_failed) {
        log.warn("request {d} failed during GPU generation", .{id});
        const metadata = try buildCudaServeErrorJson(allocator, chan.out_of_memory orelse "GPU generation failed", chan.mtp);
        defer allocator.free(metadata);
        if (stream_response) {
            if (!write_failed) {
                conn.writeSseEvent(metadata) catch {};
                conn.writeSseDone() catch {};
            }
        } else {
            try conn.sendJson(if (chan.out_of_memory != null) 503 else 500, metadata);
        }
        return;
    }
    if (stream_response) {
        if (!write_failed and channels != null) {
            channel_reply.write(conn, routes_mod.completeUtf8Prefix(output.items), true) catch {
                write_failed = true;
            };
            any_tool_call_emitted = channel_reply.calls > 0;
        }
        if (!write_failed and split_reasoning) {
            // Send what the split held back: the reply is complete.
            const piece = reasoning_stream.next(routes_mod.completeUtf8Prefix(if (detector.native_gemma) tool_format_mod.gemma.visibleText(output.items) else output.items), true);
            writeServeReasoningPiece(conn, piece, if (tools_active) &detector else null, &any_tool_call_emitted, &tool_call_index, allocator) catch {
                write_failed = true;
            };
        }
        if (!write_failed) {
            if (tools_active and channels == null) {
                if (forced_tool_name != null) {
                    var arena = std.heap.ArenaAllocator.init(allocator);
                    defer arena.deinit();
                    const a = arena.allocator();
                    const parsed_tools = try routes_mod.parsePrefilledToolOutput(a, tool_format_mod.forTokenizer(ctx.tokenizer), tool_definitions, forced_tool_name, forced_tool_first_arg, output.items);
                    for (parsed_tools.tool_calls, 0..) |call, index| {
                        const event = try routes_mod.formatStreamingToolCallChunk(a, "chatcmpl-zinc", 0, "zinc", @intCast(index), call.id, call.name, call.arguments_json);
                        try conn.writeSseEvent(event);
                        any_tool_call_emitted = true;
                    }
                    if (parsed_tools.tool_calls.len == 0 and parsed_tools.text_content.len > 0) {
                        try routes_mod.streamText(conn, parsed_tools.text_content, "chatcmpl-zinc", 0, "zinc");
                    }
                } else {
                    const tail = detector.finalize();
                    if (tail.len > 0) try routes_mod.streamText(conn, tail, "chatcmpl-zinc", 0, "zinc");
                }
            }
            // Agent clients need a terminal finish reason to decide whether to
            // execute tools or finish their turn. Include usage for compaction.
            const reason: []const u8 = if (any_tool_call_emitted) "tool_calls" else finish_reason;
            const finish = try buildCudaServeFinishJson(allocator, is_chat, reason, finish_detail, chan.mtp, usage, timings);
            defer allocator.free(finish);
            if (!ctx.debug_ids) try conn.writeSseEvent(finish);
            try conn.writeSseDone();
        }
        return;
    }
    if (write_failed) {
        const metadata = try buildCudaServeErrorJson(allocator, "response buffering failed", chan.mtp);
        defer allocator.free(metadata);
        try conn.sendJson(500, metadata);
        return;
    }

    const response_output = routes_mod.completeUtf8Prefix(if (channels != null)
        output.items
    else if (structured_chat)
        routes_mod.normalizeStructuredAssistantOutput(ctx.tokenizer, output.items, thinking_enabled, structured_buf.?) catch ""
    else
        (if (tool_format_mod.forTokenizer(ctx.tokenizer).native_gemma and is_chat) tool_format_mod.gemma.visibleText(output.items) else output.items));
    if (!std.unicode.utf8ValidateSlice(response_output)) {
        try conn.sendError(500, "server_error", "model returned invalid UTF-8");
        return;
    }
    var response_content = response_output;
    var response_reasoning: ?[]const u8 = null;
    if (split_reasoning) {
        const split = routes_mod.splitOpenReasoning(response_output);
        response_content = split.content;
        if (split.reasoning.len > 0) response_reasoning = split.reasoning;
    }
    var fallback_content: ?[]u8 = null;
    defer if (fallback_content) |value| allocator.free(value);
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var channel_calls: []const tool_format_mod.ToolCall = &.{};
    if (channels) |dialect| {
        const reply = try tool_format_mod.channel_tools.readReply(dialect, channel_reply.written(response_output), channel_reply.reasoning, channel_reply.tools, a);
        response_content = reply.text;
        if (reply.reasoning.len > 0) response_reasoning = reply.reasoning;
        channel_calls = reply.calls;
    }
    if (tools_active or channel_calls.len > 0) {
        const parsed_tools: tool_format_mod.ParsedAssistantOutput = if (channels != null)
            .{ .text_content = response_content, .tool_calls = channel_calls }
        else
            try routes_mod.parsePrefilledToolOutput(a, tool_format_mod.forTokenizer(ctx.tokenizer), tool_definitions, forced_tool_name, forced_tool_first_arg, response_content);
        if (parsed_tools.tool_calls.len > 0) {
            const ApiTool = struct { id: []const u8, type: []const u8 = "function", function: struct { name: []const u8, arguments: []const u8 } };
            const api_tools = try a.alloc(ApiTool, parsed_tools.tool_calls.len);
            for (parsed_tools.tool_calls, api_tools) |tc, *api_tc| {
                api_tc.* = .{ .id = tc.id, .function = .{ .name = tc.name, .arguments = tc.arguments_json } };
            }
            const text = std.mem.trim(u8, parsed_tools.text_content, " \t\r\n");
            const ToolMessage = struct {
                /// What the model wrote ahead of the calls.
                content: ?[]const u8,
                reasoning: ?[]const u8,
                tool_calls: []const ApiTool,
                pub fn jsonStringify(self: @This(), jw: anytype) !void {
                    try jw.beginObject();
                    try jw.objectField("role");
                    try jw.write("assistant");
                    try jw.objectField("content");
                    try jw.write(self.content);
                    if (self.reasoning) |reasoning| {
                        try jw.objectField("reasoning_content");
                        try jw.write(reasoning);
                    }
                    try jw.objectField("tool_calls");
                    try jw.write(self.tool_calls);
                    try jw.endObject();
                }
            };
            const json = try std.json.Stringify.valueAlloc(a, .{
                .id = "chatcmpl-zinc",
                .object = "chat.completion",
                .created = 0,
                .model = "zinc",
                .choices = .{.{ .index = 0, .message = ToolMessage{ .content = if (text.len > 0) text else null, .reasoning = response_reasoning, .tool_calls = api_tools }, .finish_reason = "tool_calls" }},
                .usage = usage,
                .mtp = chan.mtp,
                .timings = timings,
            }, .{});
            try conn.sendJson(200, json);
            return;
        }
        if (forced_tool_name != null) {
            // Failed prefilled calls remain the same sanitized text as SSE.
            fallback_content = try allocator.dupe(u8, parsed_tools.text_content);
            response_content = fallback_content.?;
        }
    }
    const response = try buildCudaServeResponseJson(allocator, is_chat, response_content, response_reasoning, finish_reason, finish_detail, chan.mtp, usage, timings);
    defer allocator.free(response);
    try conn.sendJson(200, response);
}

fn logServeTimings(prompt_tokens: usize, generated_tokens: usize, prefill_ns: u64, decode_ns: u64) void {
    const prefill_ms = @as(f64, @floatFromInt(prefill_ns)) / 1_000_000.0;
    const decode_ms = @as(f64, @floatFromInt(decode_ns)) / 1_000_000.0;
    const prefill_tps = if (prefill_ns == 0) 0.0 else @as(f64, @floatFromInt(prompt_tokens)) * 1_000_000_000.0 / @as(f64, @floatFromInt(prefill_ns));
    const decode_tps = if (decode_ns == 0) 0.0 else @as(f64, @floatFromInt(generated_tokens)) * 1_000_000_000.0 / @as(f64, @floatFromInt(decode_ns));
    const ms_per_token = if (generated_tokens == 0) 0.0 else decode_ms / @as(f64, @floatFromInt(generated_tokens));
    inference_timing_log.info("Prefill: {d} tokens in {d:.1} ms ({d:.2} tok/s)", .{ prompt_tokens, prefill_ms, prefill_tps });
    inference_timing_log.info("Generated {d} tokens in {d:.1} ms — {d:.2} tok/s ({d:.1} ms/tok)", .{ generated_tokens, decode_ms, decode_tps, ms_per_token });
}

/// Drain a request's stream without writing (client disconnected) so the worker
/// runs it to completion and frees the slot.
fn drainQuietly(engine: *cuda_serve_mod.ServeEngine, chan: *cuda_serve_mod.ReqChannel) void {
    engine.cancel(chan);
    var buf: [32]u32 = undefined;
    while (true) {
        const ch = engine.nextChunk(chan, &buf);
        if (ch.finished) break;
    }
}

/// Parse a comma-separated list of decimal token ids (gate/debug-ids contract).
fn parseTokenIdList(allocator: std.mem.Allocator, text: []const u8) ![]u32 {
    var list: std.ArrayList(u32) = .empty;
    errdefer list.deinit(allocator);
    var it = std.mem.splitScalar(u8, text, ',');
    while (it.next()) |s| {
        const t = std.mem.trim(u8, s, " \t\r\n");
        if (t.len == 0) continue;
        try list.append(allocator, try std.fmt.parseInt(u32, t, 10));
    }
    return list.toOwnedSlice(allocator);
}

/// First chunk of a native chat stream: the assistant role, as OpenAI sends it.
const serve_role_chunk = "{\"id\":\"chatcmpl-zinc\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"zinc\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}";

/// Format one OpenAI-style streaming chunk carrying a single token's text,
/// with the same identity fields as the final chunk (buildCudaServeFinishJson).
fn formatChunkJson(buf: []u8, text: []const u8, is_chat: bool) ![]const u8 {
    return formatDeltaChunkJson(buf, text, is_chat, "content");
}

/// A chat chunk carries `text` in its delta's `field` (`content` or
/// `reasoning_content`); a completion chunk always in `text`.
fn formatDeltaChunkJson(buf: []u8, text: []const u8, is_chat: bool, field: []const u8) ![]const u8 {
    std.debug.assert(std.mem.eql(u8, field, "content") or std.mem.eql(u8, field, "reasoning_content"));
    var esc: [2048]u8 = undefined;
    const escaped = jsonEscape(&esc, text);
    if (is_chat) {
        return std.fmt.bufPrint(buf, "{{\"id\":\"chatcmpl-zinc\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"zinc\",\"choices\":[{{\"index\":0,\"delta\":{{\"{s}\":\"{s}\"}},\"finish_reason\":null}}]}}", .{ field, escaped });
    }
    return std.fmt.bufPrint(buf, "{{\"id\":\"cmpl-zinc\",\"object\":\"text_completion\",\"created\":0,\"model\":\"zinc\",\"choices\":[{{\"index\":0,\"text\":\"{s}\",\"finish_reason\":null}}]}}", .{escaped});
}

fn writeServeContent(conn: *http_mod.Connection, text: []const u8, is_chat: bool) !void {
    return writeServeDelta(conn, text, is_chat, "content");
}

fn writeServeDelta(conn: *http_mod.Connection, text: []const u8, is_chat: bool, field: []const u8) !void {
    if (!std.unicode.utf8ValidateSlice(text)) return error.InvalidUtf8;
    var offset: usize = 0;
    while (offset < text.len) {
        const part = routes_mod.completeUtf8Prefix(text[offset..@min(text.len, offset + 256)]);
        var payload: [4096]u8 = undefined;
        try conn.writeSseEvent(try formatDeltaChunkJson(&payload, part, is_chat, field));
        offset += part.len;
    }
}

/// Streams a `routes_mod.ReasoningStream` piece: its reasoning as
/// `reasoning_content` deltas, then its answer as `content`, through the
/// tool-call detector when the request has tools.
fn writeServeReasoningPiece(
    conn: *http_mod.Connection,
    piece: routes_mod.ReasoningStream.Piece,
    detector: ?*tool_format_mod.StreamingDetector,
    any_tool_call_emitted: ?*bool,
    tool_call_index: ?*u32,
    allocator: std.mem.Allocator,
) !void {
    if (piece.reasoning.len > 0) try writeServeDelta(conn, piece.reasoning, true, "reasoning_content");
    if (piece.content.len == 0) return;
    if (detector) |d| {
        if (!std.unicode.utf8ValidateSlice(piece.content)) return error.InvalidUtf8;
        try routes_mod.streamTextViaDetector(conn, piece.content, "chatcmpl-zinc", 0, "zinc", d, any_tool_call_emitted.?, tool_call_index.?, allocator, true);
    } else {
        try writeServeContent(conn, piece.content, true);
    }
}

/// Streams the reply of a model that writes every message to a channel:
/// reasoning and text as they come, each call once it is whole.
const ServeChannelReply = struct {
    stream: tool_format_mod.channel_tools.ReplyStream,
    reasoning: tool_format_mod.channel_tools.Reasoning,
    tools: []const tool_format_mod.ToolDefinition,
    allocator: std.mem.Allocator,
    /// Where the control tokens of the reply begin.
    controls: std.ArrayList(usize) = .empty,
    /// Calls sent so far.
    calls: u32 = 0,

    /// A token that `at` bytes of the reply came before.
    fn note(self: *ServeChannelReply, token: []const u8, at: usize) !void {
        if (tool_format_mod.channel_tools.Written.isControl(token)) try self.controls.append(self.allocator, at);
    }

    /// `text`, the whole reply so far, with its structure.
    fn written(self: *const ServeChannelReply, text: []const u8) tool_format_mod.channel_tools.Written {
        return .{ .text = text, .controls = self.controls.items };
    }

    /// Send what `text`, the whole reply so far, adds; with `final` all of it.
    fn write(self: *ServeChannelReply, conn: *http_mod.Connection, text: []const u8, final: bool) !void {
        const channel_tools = tool_format_mod.channel_tools;
        while (self.stream.next(self.written(text), final)) |piece| switch (piece.kind) {
            .reasoning => switch (self.reasoning) {
                .field => try writeServePiece(conn, piece, "reasoning_content"),
                .tagged => {
                    if (piece.first) try writeServeContent(conn, channel_tools.think_open, true);
                    try writeServeContent(conn, piece.text, true);
                    if (piece.last) try writeServeContent(conn, channel_tools.think_close, true);
                },
                .hidden => {},
            },
            .text => try writeServePiece(conn, piece, "content"),
            .call => {
                var arena = std.heap.ArenaAllocator.init(self.allocator);
                defer arena.deinit();
                const calls = try channel_tools.parseCalls(self.stream.dialect, piece.text, self.tools, arena.allocator());
                if (calls.len == 0) try writeServePiece(conn, piece, "content");
                for (calls) |call| {
                    try conn.writeSseEvent(try routes_mod.formatStreamingToolCallChunk(arena.allocator(), "chatcmpl-zinc", 0, "zinc", self.calls, call.id, call.name, call.arguments_json));
                    self.calls += 1;
                }
            },
        };
    }

    fn writeServePiece(conn: *http_mod.Connection, piece: tool_format_mod.channel_tools.ReplyStream.Piece, field: []const u8) !void {
        if (piece.again and piece.text.len > 0) try writeServeDelta(conn, tool_format_mod.channel_tools.message_gap, true, field);
        try writeServeDelta(conn, piece.text, true, field);
    }
};

/// Minimal JSON string escaper for SSE token payloads (truncates on overflow).
fn jsonEscape(buf: []u8, s: []const u8) []const u8 {
    var n: usize = 0;
    for (s) |c| {
        var control: [6]u8 = undefined;
        const rep: []const u8 = switch (c) {
            '"' => "\\\"",
            '\\' => "\\\\",
            '\n' => "\\n",
            '\r' => "\\r",
            '\t' => "\\t",
            else => if (c < 0x20) blk: {
                const hex = "0123456789abcdef";
                @memcpy(control[0..4], "\\u00");
                control[4] = hex[c >> 4];
                control[5] = hex[c & 15];
                break :blk &control;
            } else &[_]u8{c},
        };
        if (n + rep.len > buf.len) break;
        @memcpy(buf[n .. n + rep.len], rep);
        n += rep.len;
    }
    return buf[0..n];
}

fn jsonEscapeAlloc(allocator: std.mem.Allocator, s: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    for (s) |c| {
        var control: [6]u8 = undefined;
        const rep: []const u8 = switch (c) {
            '"' => "\\\"",
            '\\' => "\\\\",
            '\n' => "\\n",
            '\r' => "\\r",
            '\t' => "\\t",
            else => if (c < 0x20) blk: {
                const hex = "0123456789abcdef";
                @memcpy(control[0..4], "\\u00");
                control[4] = hex[c >> 4];
                control[5] = hex[c & 15];
                break :blk &control;
            } else &[_]u8{c},
        };
        try out.appendSlice(allocator, rep);
    }
    return out.toOwnedSlice(allocator);
}

test "accelerator SSE content preserves control bytes and Unicode through JSON" {
    const text = "hi\x00\x01\x08\x0c\n\r\t\"\\東京🚀";
    var buf: [2048]u8 = undefined;
    const payload = try formatChunkJson(&buf, text, true);
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, payload, .{});
    defer parsed.deinit();
    const content = parsed.value.object.get("choices").?.array.items[0].object.get("delta").?.object.get("content").?.string;
    try std.testing.expectEqualStrings(text, content);
    // Strict OpenAI clients check every chunk's identity, not just the last.
    try std.testing.expectEqualStrings("chat.completion.chunk", parsed.value.object.get("object").?.string);
    try std.testing.expectEqualStrings("chatcmpl-zinc", parsed.value.object.get("id").?.string);
    var raw_buf: [2048]u8 = undefined;
    const raw = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, try formatChunkJson(&raw_buf, "x", false), .{});
    defer raw.deinit();
    try std.testing.expectEqualStrings("text_completion", raw.value.object.get("object").?.string);
    const role = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, serve_role_chunk, .{});
    defer role.deinit();
    try std.testing.expectEqualStrings("chat.completion.chunk", role.value.object.get("object").?.string);
    try std.testing.expectEqualStrings("assistant", role.value.object.get("choices").?.array.items[0].object.get("delta").?.object.get("role").?.string);
    try std.testing.expectEqualStrings("x", raw.value.object.get("choices").?.array.items[0].object.get("text").?.string);
    const escaped = try jsonEscapeAlloc(std.testing.allocator, text);
    defer std.testing.allocator.free(escaped);
    try std.testing.expect(std.mem.indexOf(u8, escaped, "\\u0000") != null);
}

test "accelerator chat honors modern token budgets without changing raw completion defaults" {
    const cases = .{
        .{ "{}", @as(u32, 73), @as(u32, 73) },
        .{ "{\"max_completion_tokens\":1}", @as(u32, 1), @as(u32, 73) },
        .{ "{\"max_tokens\":2}", @as(u32, 2), @as(u32, 2) },
        .{ "{\"max_tokens\":null,\"max_completion_tokens\":3}", @as(u32, 3), @as(u32, 73) },
        .{ "{\"max_tokens\":4,\"max_completion_tokens\":4}", @as(u32, 4), @as(u32, 4) },
        .{ "{\"n_predict\":5}", @as(u32, 5), @as(u32, 5) },
        .{ "{\"n_predict\":5,\"max_completion_tokens\":6}", @as(u32, 6), @as(u32, 5) },
        .{ "{\"max_completion_tokens\":0}", @as(u32, 0), @as(u32, 73) },
    };
    inline for (cases) |case| {
        const parsed = try std.json.parseFromSlice(ServeReqBody, std.testing.allocator, case[0], .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        try std.testing.expectEqual(case[1], try parsed.value.tokenLimit(true, 73));
        try std.testing.expectEqual(case[2], try parsed.value.tokenLimit(false, 73));
    }
    // Without the operator's `-n`, a chat reply may fill the context.
    try std.testing.expectEqual(@as(u32, 0), try (ServeReqBody{}).tokenLimit(true, null));
    try std.testing.expectEqual(@as(u32, 256), try (ServeReqBody{}).tokenLimit(false, null));
    try std.testing.expectEqual(@as(u32, 5), try (ServeReqBody{ .n_predict = 5 }).tokenLimit(true, null));
    const conflicting = ServeReqBody{ .max_tokens = 1, .max_completion_tokens = 2 };
    try std.testing.expectError(error.ConflictingTokenLimits, conflicting.tokenLimit(true, 73));
    try std.testing.expectEqual(@as(u32, 1), try conflicting.tokenLimit(false, 73));
}

/// True if an env var is set to an "on" value (1/true/yes/on).
fn envIsOn(name: []const u8) bool {
    const v = host_io.getenv(name) orelse return false;
    return std.mem.eql(u8, v, "1") or std.ascii.eqlIgnoreCase(v, "true") or
        std.ascii.eqlIgnoreCase(v, "yes") or std.ascii.eqlIgnoreCase(v, "on");
}

// CUDA/ROCm preflight. Device diagnostics use native backend terminology:
// NVIDIA compute capability/SMs or AMD target/CUs. No Vulkan shader assets are needed.
fn printDiagnosticCheck(writer: *std.Io.Writer, report: *diagnostic_report.Report, status: diagnostic_report.Status, name: []const u8, comptime fmt: []const u8, args: anytype) !void {
    try report.add(name, status, fmt, args);
    try writer.print("  {s}: ", .{name});
    try writer.print(fmt, args);
    try writer.print(" [{s}]\n", .{status.label()});
}

fn modelInspectionFailureStatus(config: Config) diagnostic_report.Status {
    // -m/--model and --model-id explicitly request a model preflight, as on
    // Vulkan/Metal. A system-only check must not fail on optional inspection.
    return if (config.model_path != null or config.model_id != null) .fail else .warn;
}

fn runCudaCheck(config: Config, check_target: ResolvedCheckTarget, allocator: std.mem.Allocator, writer: *std.Io.Writer, report: *diagnostic_report.Report) !void {
    try writer.writeAll("\n=== ZINC System Diagnostics ===\n");
    try printDiagnosticCheck(writer, report, .ok, "Backend", "{s} on {s}/{s}", .{ build_info.backend, @tagName(builtin.os.tag), @tagName(builtin.cpu.arch) });
    if (comptime gpu.is_rocm) {
        if (cuda_device_mod.rocmTooOld()) |hip| {
            try printDiagnosticCheck(writer, report, .fail, "ROCm", "HIP {d}.{d}; ZINC needs ROCm 10.2.0 or newer (HIP 7.17): https://zolotukhin.ai/zinc/docs/rocm/", .{ hip[0], hip[1] });
            return error.DiagnosticsFailed;
        }
    }
    var device = cuda_device_mod.CudaDevice.initBest(allocator) catch |err| {
        try printDiagnosticCheck(writer, report, .fail, "Device", "Initialization failed: {s}", .{@errorName(err)});
        return error.DiagnosticsFailed;
    };
    defer device.deinit();
    const card_before = device.loadedCard();
    device.open();
    var name_buf: [256]u8 = undefined;
    const free = device.freeMemory();
    try report.setDevice(device.name(&name_buf), free);
    try printDiagnosticCheck(writer, report, .ok, "Device", "{s} (index {d}); {d:.2} GiB free / {d:.2} GiB total", .{
        report.device_name.?, device.device_index, bytesToGiBf(free), bytesToGiBf(device.totalMemory()),
    });
    if (comptime gpu.is_rocm) {
        var arch_buf: [64]u8 = undefined;
        const arch = device.arch(&arch_buf);
        if (!cuda_device_mod.rocmKernelsBuildFor(arch)) {
            try printDiagnosticCheck(writer, report, .fail, "Compute target", "{s}; the HIP / ROCm build needs RDNA4 (gfx1200 or gfx1201): install the Vulkan archive on this GPU", .{arch});
            return error.DiagnosticsFailed;
        }
        try printDiagnosticCheck(writer, report, .ok, "Compute target", "{s}; {d} CUs; wave{d}", .{ arch, device.smCount(), device.warpSize() });
        const built_in = @import("compute/cuda_kernels.zig").builtInFor(arch);
        try printDiagnosticCheck(writer, report, .ok, "GPU kernels", "{s}", .{if (built_in) "built in" else "compiled at the first start, which takes a minute or more"});
    } else if (comptime gpu.is_level_zero) {
        var arch_buf: [64]u8 = undefined;
        try printDiagnosticCheck(writer, report, .ok, "Compute target", "{s}; {d} Xe cores; sub-group {d}", .{ device.arch(&arch_buf), device.smCount(), device.warpSize() });
    } else {
        try printDiagnosticCheck(writer, report, .ok, "Compute target", "sm_{d}; {d} SMs", .{ device.computeCapability(), device.smCount() });
    }
    if (check_target.model_path) |path| {
        // An explicit model selection is part of the requested preflight:
        // unreadable/unsupported GGUFs must not produce a successful readiness
        // check. This intentionally corrects the earlier unconditional READY.
        const inspection = loader_cuda_mod.inspectModel(path, allocator, nativeRocmBudget(&device)) catch |err| {
            const status = modelInspectionFailureStatus(config);
            try printDiagnosticCheck(writer, report, status, "Model", "Inspection failed: {s}", .{@errorName(err)});
            if (status == .fail) return error.DiagnosticsFailed;
            return;
        };
        var cfg = inspection.config;
        // An installed NextN block becomes part of the model: its weights stay
        // on the card, and it has K/V of its own.
        const companions = loader_cuda_mod.inspectCompanions(path, inspection, allocator);
        if (companions.nextn_bytes > 0) cfg.n_nextn_layers = 1;
        if (cfg.architecture == .unknown) {
            const status = modelInspectionFailureStatus(config);
            try printDiagnosticCheck(writer, report, status, "Model", "Unsupported architecture", .{});
            if (status == .fail) return error.DiagnosticsFailed;
            return;
        }
        try printDiagnosticCheck(writer, report, .ok, "Model", "{s}; {d} layers", .{ @tagName(cfg.architecture), cfg.n_layers });
        if (comptime gpu.is_rocm) if (loader_cuda_mod.packsGlimmer(cfg)) return checkPackedGlimmer(config, path, inspection, free, writer, report);
        const default_context = nativeDefaultContextFor(config.model_id, path, nativeRocmBudget(&device) != 0);
        const one_slot_context = ordinaryContext(config, cfg, config.context_length orelse default_context, inspection.placement.host_embeddings);
        const kv_cache = host_io.getenv("ZINC_KV_CACHE");
        var plan: ServePlan = if (config.prompt != null) .{ .slots = 1, .context = one_slot_context } else placedServePlan(config, cfg, inspection.placement, one_slot_context, kv_cache) catch |err| {
            switch (err) {
                error.TooManyQwen4Slots => try printDiagnosticCheck(writer, report, .fail, "Request slots", "Qwen4 serves at most {d}; pass --parallel {d} or less", .{ kv_storage_mod.qwen4_max_slots, kv_storage_mod.qwen4_max_slots }),
                error.Qwen4SlotContextTooLarge => {
                    const limit = qwen4SlotContextMost(config.max_parallel, cfg, qwen4SlotKv(kv_cache) catch unreachable);
                    try printDiagnosticCheck(writer, report, .fail, "Request slots", "{d} Qwen4 slots take at most {d} tokens each; pass -c {d} or less", .{ config.max_parallel, limit, limit });
                },
                error.InvalidKvCacheFormat => try printDiagnosticCheck(writer, report, .fail, "KV format", "ZINC_KV_CACHE must be f32 or q8", .{}),
            }
            return error.DiagnosticsFailed;
        };
        // The context the run would take: the default fitted to the card.
        if (config.context_length == null and plan.kv == null)
            plan.context = fitDefaultContext(cfg, inspection.weights_bytes, inspection.placement.host_embeddings, plan.context, plan.slots, kv_cache, device.totalMemory(), inspection.inkling);
        if (config.context_length == null and plan.kv == null) {
            const host_embeddings = inspection.placement.host_embeddings;
            const unused = card_before.unused -| inspection.weights_bytes -| native_memory_estimate.loaded_runtime_bytes;
            plan.context = fitLoadedContext(cfg, inspection.inkling, host_embeddings, plan.slots, plan.context, one_slot_context, kv_cache, .{ .unused = unused, .others = card_before.others });
        }
        // And the slots a server would.
        if (!config.max_parallel_explicit and plan.kv == null)
            plan.slots = fitSlotCount(cfg, inspection.weights_bytes, inspection.placement.host_embeddings, plan.context, plan.slots, kv_cache, device.totalMemory());
        const drafts_blocks = companions.drafter and cfg.architecture == .qwen4;
        const resident = inspection.weights_bytes + companions.nextn_bytes;
        if (qwen4SlotDefaults(config, plan)) {
            var beside: [2]u64 = @splat(free -| resident);
            if (drafts_blocks) for (&beside, [2]u32{ 1, plan.slots }) |*bytes, slots| {
                bytes.* -|= native_memory_estimate.qwen4DrafterBytes(slots);
            };
            plan = fitLoadedQwen4Slots(config, plan, cfg, kv_cache, beside, device.totalMemory(), host_memory.available());
        }
        const drafter_bytes: u64 = if (drafts_blocks) native_memory_estimate.qwen4DrafterBytes(plan.slots) else 0;
        const weights_bytes = resident + drafter_bytes;
        const beside_weights = free -| weights_bytes;
        if (config.context_length == null and plan.slots == 1)
            plan.context = fitLoadedQwen4Context(cfg, plan.context, kv_cache, beside_weights, device.totalMemory(), host_memory.available());
        const context = plan.context;
        const format = planKvFormat(plan, cfg, inspection.weights_bytes, inspection.placement.host_embeddings, kv_cache, device.totalMemory()) catch |err| {
            try printDiagnosticCheck(writer, report, .fail, "KV format", "{s}", .{@errorName(err)});
            return error.DiagnosticsFailed;
        };
        const slots = plan.slots;
        if (format == .q8 and (!gpu.is_rocm or !native_memory_estimate.readsQ8(cfg.architecture, device.totalMemory()) or (slots != 1 and cfg.architecture != .qwen4))) {
            try printDiagnosticCheck(writer, report, .fail, "KV format", "Q8 requires a supported ROCm Qwen or Gemma 4 model and --parallel 1", .{});
            return error.DiagnosticsFailed;
        }
        const shared_tokens = kv_storage_mod.qwen4_q8_slot_budget;
        const shares = cfg.architecture == .qwen4 and qwen4SlotsShare(format) and slots > 1 and @as(u64, slots) * context > shared_tokens;
        const planned = if (inspection.inkling) |layout|
            native_memory_estimate.inklingEstimate(layout, weights_bytes, context)
        else if (shares)
            native_memory_estimate.estimateSharedSlots(cfg, weights_bytes, context, slots, shared_tokens)
        else
            native_memory_estimate.estimate(cfg, weights_bytes, context, slots, format, inspection.placement.host_embeddings);
        var estimate = planned catch |err| {
            try printDiagnosticCheck(writer, report, .fail, "Memory estimate", "{s}", .{@errorName(err)});
            return error.DiagnosticsFailed;
        };
        // Weights that fill the card leave the runtime less than the usual
        // reserve (rocm_open_small), and `free` is without what this check opened.
        const fills_card = gpu.is_rocm and inspection.placement.host_embeddings and kv_storage_mod.isHybrid(cfg.architecture);
        if (fills_card) {
            estimate.estimated_total_bytes -= estimate.runtime_reserve_bytes - native_memory_estimate.loaded_runtime_bytes;
            estimate.runtime_reserve_bytes = native_memory_estimate.loaded_runtime_bytes;
        }
        // A long Qwen4 context keeps part of its K/V in system memory.
        var host_kv_bytes: u64 = 0;
        if (gpu.is_rocm and cfg.architecture == .qwen4 and format == .q8 and slots == 1)
            if (native_memory_estimate.splitQwen4Context(cfg, context, beside_weights) catch null) |split| {
                host_kv_bytes = split.host_bytes;
                estimate.kv_bytes -= host_kv_bytes;
                estimate.estimated_total_bytes -= host_kv_bytes;
            };
        try reportMemoryEstimate(estimate, if (fills_card) card_before.unused else free, writer, report);
        if (shares) try printDiagnosticCheck(writer, report, .ok, "Request slots", "{d} of {d} tokens each share GPU memory for {d}; longer conversations take system memory", .{ slots, context, shared_tokens });
        if (host_kv_bytes > 0) {
            const available = host_memory.available() orelse 0;
            const fits = host_kv_bytes +| native_memory_estimate.qwen4_split_host_reserve_bytes <= available;
            try printDiagnosticCheck(writer, report, if (fits) .ok else .fail, "System memory", "{d:.2} GiB of K/V once a conversation is {d} tokens long, taken as it grows; {d:.2} GiB available, of which {d:.0} GiB stay free", .{
                bytesToGiBf(host_kv_bytes), context, bytesToGiBf(available), bytesToGiBf(native_memory_estimate.qwen4_split_host_reserve_bytes),
            });
        }
    } else if (check_target.managed_model) |managed| {
        try printDiagnosticCheck(writer, report, .warn, "Model fit (catalog)", "{s}: {d:.2} GiB catalog requirement vs {d:.2} GiB free; pull the model for a context/slot estimate", .{ managed.id, bytesToGiBf(managed.required_vram_bytes), bytesToGiBf(free) });
    } else {
        try printDiagnosticCheck(writer, report, .skip, "Model fit", "No model selected; only device readiness was checked", .{});
    }
    return endCheck(writer, report);
}

fn endCheck(writer: *std.Io.Writer, report: *const diagnostic_report.Report) !void {
    try writer.print("\nVerdict: {s}\n", .{@tagName(report.result())});
    if (report.fail != 0) return error.DiagnosticsFailed;
}

/// Record what a model would take of the card's `free` bytes, and print it.
fn reportMemoryEstimate(estimate: native_memory_estimate.Estimate, free: u64, writer: *std.Io.Writer, report: *diagnostic_report.Report) !void {
    report.memory = .{
        .source = .estimate,
        .weights_bytes = estimate.weights_bytes,
        .runtime_bytes = estimate.recurrent_bytes + estimate.scratch_bytes + estimate.runtime_reserve_bytes,
        .kv_bytes = estimate.kv_bytes,
        .total_bytes = estimate.estimated_total_bytes,
        .budget_bytes = free,
        .context_length = estimate.context_length,
        .slots = estimate.slots,
        .recurrent_bytes = estimate.recurrent_bytes,
        .runtime_reserve_bytes = estimate.runtime_reserve_bytes,
    };
    try printDiagnosticCheck(writer, report, if (estimate.weights_bytes > free) .fail else .warn, "Memory estimate", "{d:.2} GiB weights + {d:.2} GiB KV + {d:.2} GiB recurrent/scratch/runtime reserve = {d:.2} GiB vs {d:.2} GiB free; context {d}, slots {d}. Lazy scratch/JIT/cache costs vary; inference has not been tested", .{
        bytesToGiBf(estimate.weights_bytes),         bytesToGiBf(estimate.kv_bytes), bytesToGiBf(estimate.recurrent_bytes + estimate.scratch_bytes + estimate.runtime_reserve_bytes),
        bytesToGiBf(estimate.estimated_total_bytes), bytesToGiBf(free),              estimate.context_length,
        estimate.slots,
    });
    if (estimate.estimated_total_bytes > free and estimate.weights_bytes <= free) {
        try printDiagnosticCheck(writer, report, .warn, "Estimated budget exceeded", "Reduce --context or --parallel before inference; this is an estimate, not an allocation test", .{});
    }
}

/// The rest of the check for Muse Glimmer's packed engine, which plans its own
/// slots and context.
fn checkPackedGlimmer(config: Config, path: []const u8, inspection: loader_cuda_mod.ModelInspection, free: u64, writer: *std.Io.Writer, report: *diagnostic_report.Report) !void {
    const Engine = forward_glimmer_mod.ForwardGlimmer;
    const cfg = inspection.config;
    const small_card = inspection.placement.host_embeddings;
    const slots = cudaServeSlotCount(config.max_parallel, config.prompt != null);
    var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const drafts = loader_cuda_mod.drafterPath(path, cfg, inspection.placement, false, &buf) != null;
    const plan = Engine.planned(cfg.vocab_size, cfg.context_length, config.context_length, slots, free, small_card, drafts, loader_cuda_mod.hostMemoryFits(Engine.most_away_bytes)) orelse {
        try printDiagnosticCheck(writer, report, .fail, "Memory estimate", "A text of this context does not fit the card; pass a smaller -c", .{});
        return endCheck(writer, report);
    };
    try reportMemoryEstimate(.{
        .weights_bytes = plan.weights,
        .kv_bytes = plan.caches,
        .recurrent_bytes = 0,
        .runtime_reserve_bytes = plan.state,
        .estimated_total_bytes = plan.weights + plan.caches + plan.state,
        .context_length = plan.context,
        .slots = slots,
    }, free, writer, report);
    if (plan.host > 0)
        try printDiagnosticCheck(writer, report, .ok, "System memory", "{d:.2} GiB for the vocabulary's tables and the weights that make room for long texts; {d:.2} GiB available, of which 8 GiB stay free", .{ bytesToGiBf(plan.host), bytesToGiBf(host_memory.available() orelse 0) });
    return endCheck(writer, report);
}

// JSON mode buffers the human rendering but records checks at their source.
// It never parses terminal text and always emits one JSON document on stdout,
// including fatal model-resolution and driver failures.
fn runCheck(config: Config, allocator: std.mem.Allocator) !void {
    var report = diagnostic_report.Report.init(allocator);
    defer report.deinit();
    var hidden = std.Io.Writer.Allocating.init(allocator);
    defer hidden.deinit();
    var stdout_buffer: [8192]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(host_io.io, &stdout_buffer);
    const writer = if (config.json_output) &hidden.writer else &stdout.interface;
    const failure: ?anyerror = blk: {
        runCheckInto(config, allocator, writer, &report) catch |err| break :blk err;
        break :blk null;
    };
    if (failure) |err| {
        report.markFatal(err);
        if (!config.json_output) try writer.print("\nDiagnostics failed: {s} [FAIL]\n", .{@errorName(err)});
    }
    if (config.json_output) try report.writeJson(&stdout.interface);
    try stdout.interface.flush();
    if (failure) |err| return err;
}

fn runCheckInto(config: Config, allocator: std.mem.Allocator, writer: *std.Io.Writer, report: *diagnostic_report.Report) !void {
    var target = resolveCheckTarget(config, allocator) catch |err| {
        try printDiagnosticCheck(writer, report, .fail, "Model selection", "{s}", .{@errorName(err)});
        return err;
    };
    defer target.deinit(allocator);
    const model = if (target.managed_model) |managed| managed.id else if (target.model_path) |path| std.fs.path.basename(path) else null;
    if (model) |id| try report.setModel(id);
    if (comptime gpu.is_cuda) {
        try runCudaCheck(config, target, allocator, writer, report);
    } else {
        const shader_dir = runtime_assets.resolveShaderDir(allocator, if (gpu.is_metal) .metal else .spirv) catch |err| {
            try printDiagnosticCheck(writer, report, .fail, "Runtime assets", "{s}", .{@errorName(err)});
            return err;
        };
        defer allocator.free(shader_dir);
        try diagnostics_mod.run(.{
            .device_index = config.gpuDevicePreference(),
            .model_path = target.model_path,
            .requested_context_length = config.context_length,
            .managed_model = target.managed_model,
            .shader_dir = shader_dir,
            .report = report,
            .output_writer = writer,
        }, allocator);
    }
}

/// Bytes → GiB as f64 for diagnostics formatting.
fn bytesToGiBf(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0 * 1024.0);
}

/// Parse arguments, dispatch model-management commands, run diagnostics, or start inference.
/// In prompt mode the engine runs up to `max_tokens` forward passes and prints the decoded output.
/// In server mode an HTTP listener is started and requests are handled until SIGINT/SIGTERM.
/// @note Fatal startup errors are logged and the process exits rather than returning an error.
pub fn main(process_init: std.process.Init) !void {
    host_io.init(process_init);
    const allocator = process_init.gpa;

    const args = try host_io.argsAlloc(allocator);
    defer host_io.argsFree(allocator, args);

    const config = parseArgs(args) catch |err| {
        log.err("Argument error: {s}", .{@errorName(err)});
        std.Io.File.stderr().writeStreamingAll(host_io.io, helpText(false)) catch {};
        std.process.exit(1);
    };

    if (config.show_help) {
        std.Io.File.stdout().writeStreamingAll(host_io.io, helpText(config.show_help_all)) catch {};
        return;
    }

    if (config.show_version) {
        var stdout_buffer: [512]u8 = undefined;
        var stdout_writer = std.Io.File.stdout().writerStreaming(host_io.io, &stdout_buffer);
        if (config.json_output) {
            try build_info.writeVersionJson(&stdout_writer.interface);
        } else {
            try build_info.writeVersion(&stdout_writer.interface);
        }
        try stdout_writer.interface.flush();
        return;
    }

    if (config.command == .upgrade) {
        std.process.exit(upgrade_mod.run(allocator, config.upgrade));
    }

    if (config.check) {
        runCheck(config, allocator) catch |err| {
            if (!config.json_output) log.err("Diagnostics completed with error: {s}", .{@errorName(err)});
            std.process.exit(1);
        };
        return;
    }

    if (config.command != .run and config.command != .chat and config.command != .serve) {
        runModelCommand(config, allocator) catch |err| {
            if (err == error.CommandAlreadyReported) {
                std.process.exit(1);
            }
            if (err == error.GpuDetectionUnavailable) {
                std.process.exit(1);
            }
            log.err("Model command failed: {s}", .{@errorName(err)});
            std.process.exit(1);
        };
        return;
    }

    is_debug_mode = config.debug or host_io.getenv("ZINC_DEBUG") != null;

    const resolved_model: ?ResolvedStartupModel = blk: {
        break :blk resolveStartupModel(config, allocator) catch |err| {
            if (err == error.NoModelSpecified) {
                if ((config.command == .chat or config.command == .serve) and !gpu.is_cuda) {
                    log.info("No startup model specified; starting HTTP server with no model loaded.", .{});
                    break :blk null;
                }
                if (config.command == .serve or config.command == .chat) {
                    log.err("{s} serving needs a startup model. Pass --model-id <id> or -m <model.gguf>; use `zinc model list` to choose one.", .{accelerator_name});
                    std.process.exit(1);
                }
                log.warn("No model specified (-m/--model or --model-id) and no active managed model is configured. Use --help for common usage or --help-all for developer flags.", .{});
                return;
            }
            log.err("Failed to resolve model: {s}", .{@errorName(err)});
            std.process.exit(1);
        };
    };
    defer if (resolved_model) |startup_model| {
        var owned = startup_model;
        owned.deinit(allocator);
    };

    const model_path = if (resolved_model) |model| model.spec.model_path else null;
    if (model_path) |path| {
        log.info("Model: {s}", .{path});
    }

    const wants_graph_artifacts = config.graph_report_path != null or config.graph_dot_path != null;
    if (wants_graph_artifacts and config.prompt == null) {
        if (model_path) |path| {
            exportDecodeGraphArtifacts(path, config.graph_report_path, config.graph_dot_path, allocator) catch |err| {
                log.err("Failed to export decode graph artifacts: {s}", .{@errorName(err)});
                std.process.exit(1);
            };
            return;
        }
        log.warn("Ignoring graph export flags because no startup model is loaded.", .{});
    }

    // Initialize GPU backend
    if (comptime gpu.is_metal) {
        const metal_device = @import("metal/device.zig");
        const metal_loader = @import("model/loader_metal.zig");
        const forward_metal = @import("compute/forward_metal.zig");

        var device = metal_device.MetalDevice.init(allocator, config.device_index) catch |err| {
            log.err("Metal init failed: {s}", .{@errorName(err)});
            std.process.exit(1);
        };
        defer device.deinit();

        log.info("ZINC Metal backend — Apple Silicon (public GPU family {s})", .{@tagName(device.chip)});
        log.debug("Memory: {d} GB | Max buffer: {d} GB", .{
            device.totalMemory() / (1024 * 1024 * 1024),
            device.maxBufferSize() / (1024 * 1024 * 1024),
        });
        log.debug(
            "Metal caps: apple7={any} apple8={any} apple9={any} apple10={any} mac2={any} unified={any} raytracing={any} tgmem={d} KiB working-set={d} GiB",
            .{
                device.caps.supports_apple7,
                device.caps.supports_apple8,
                device.caps.supports_apple9,
                device.caps.supports_apple10,
                device.caps.supports_mac2,
                device.caps.has_unified_memory,
                device.caps.supports_raytracing,
                device.maxThreadgroupMemoryLength() / 1024,
                device.recommendedMaxWorkingSetSize() / (1024 * 1024 * 1024),
            },
        );
        log.debug(
            "Inference hints: simdgroup-width comes from pipeline threadExecutionWidth; apple10 => investigate TensorOps/M5 neural accelerators for large GEMMs; unified memory => avoid staging copies; raytracing is irrelevant for inference",
            .{},
        );

        if (config.prompt) |prompt| {
            var gpu_process_lock = process_lock_mod.acquire(.metal, device.selected_device_index) catch |err| {
                reportGpuProcessLockError(err, .metal, device.selected_device_index);
            };
            defer gpu_process_lock.deinit();

            // Load model (zero-copy mmap) for prompt-mode execution.
            var model = metal_loader.load(model_path.?, device.ctx, allocator) catch |err| {
                log.err("Failed to load model: {s}", .{@errorName(err)});
                std.process.exit(1);
            };
            defer model.deinit();
            if (config.context_length) |requested_context| {
                memory_plan.applyRequestedContextLimit(&model.config, requested_context);
            } else {
                const metal_budget = blk: {
                    const working_set = device.recommendedMaxWorkingSetSize();
                    break :blk if (working_set > 0) working_set else device.totalMemory();
                };
                const auto_context = memory_plan.autoContextTokensForDeviceBudget(
                    memory_plan.profile(model.config),
                    metal_loader.residentWeightBytes(&model),
                    metal_budget,
                    model.config.context_length,
                );
                memory_plan.applyRequestedContextLimit(&model.config, auto_context);
            }

            log.info("Prompt: {s}", .{prompt});

            var tokenizer = tokenizer_mod.Tokenizer.initFromGGUF(&model.gguf_file, allocator) catch |err| {
                log.err("Failed to init tokenizer from GGUF: {s}", .{@errorName(err)});
                std.process.exit(1);
            };
            defer tokenizer.deinit();

            const auto_chat = !config.chat and !config.raw_prompt and shouldAutoChatCliPrompt(&tokenizer, prompt);
            const use_chat_prompt = config.chat or auto_chat;
            var prepared_prompt = try prepareCliPrompt(&tokenizer, prompt, use_chat_prompt, config.system_prompt, allocator);
            defer prepared_prompt.deinit(allocator);
            if (use_chat_prompt) {
                log.info("Prompt mode: {s}chat template ({d} chars)", .{
                    if (auto_chat) "auto " else "",
                    prepared_prompt.text.len,
                });
            }

            const prompt_tokens = try tokenizer.encodePrompt(prepared_prompt.text, allocator);
            defer allocator.free(prompt_tokens);

            log.info("Prompt fingerprint: raw={x} prepared={x} mode={s} prompt_tokens={d}", .{
                promptFingerprint(prompt),
                promptFingerprint(prepared_prompt.text),
                if (use_chat_prompt) "chat" else "raw",
                prompt_tokens.len,
            });
            log.info("Prompt tokens ({d}): {any}", .{ prompt_tokens.len, prompt_tokens[0..@min(prompt_tokens.len, 30)] });

            // Initialize inference engine
            var engine = forward_metal.InferenceEngine.init(&model, &device, allocator, .{
                .profile_enabled = config.profile,
                .debug_validation_enabled = config.profile and config.debug,
            }) catch |err| {
                log.err("Failed to init Metal inference engine: {s}", .{@errorName(err)});
                std.process.exit(1);
            };
            defer engine.deinit();

            const eos_id = if (envIsOn("ZINC_BENCH_IGNORE_EOS")) std.math.maxInt(u32) else cliGenerationStopId(&tokenizer, use_chat_prompt);
            if (eos_id == std.math.maxInt(u32)) {
                log.info("Benchmark mode: ignoring EOS until max_tokens", .{});
            }

            // Generate
            // Benchmark mode runs to max_tokens; otherwise stop on every
            // end-of-generation token, not just the primary EOS.
            const extra_stop_ids: []const u32 = if (eos_id == std.math.maxInt(u32)) &.{} else tokenizer.eog_ids;
            const output_tokens = forward_metal.generate(&engine, prompt_tokens, config.max_tokens, eos_id, extra_stop_ids, allocator) catch |err| {
                log.err("Failed to generate: {s}", .{@errorName(err)});
                std.process.exit(1);
            };
            defer allocator.free(output_tokens);

            if (output_tokens.len == 0) {
                log.warn("Metal decode loop not yet implemented. Engine initialized successfully with {d} pipelines.", .{9});
            } else {
                if (config.profile) {
                    const vocab_size = model.config.vocab_size;
                    const logits_src = &engine.logits_buf;
                    const logits_ptr: [*]const f32 = @ptrCast(@alignCast(logits_src.cpu_ptr.?));
                    const logits = logits_ptr[0..vocab_size];
                    var top_ids: [5]u32 = .{ 0, 0, 0, 0, 0 };
                    var top_vals: [5]f32 = .{ -std.math.inf(f32), -std.math.inf(f32), -std.math.inf(f32), -std.math.inf(f32), -std.math.inf(f32) };
                    for (logits, 0..) |v, i| {
                        if (v <= top_vals[4]) continue;
                        top_vals[4] = v;
                        top_ids[4] = @intCast(i);
                        var j: usize = 4;
                        while (j > 0 and top_vals[j] > top_vals[j - 1]) : (j -= 1) {
                            const tv = top_vals[j];
                            top_vals[j] = top_vals[j - 1];
                            top_vals[j - 1] = tv;
                            const ti = top_ids[j];
                            top_ids[j] = top_ids[j - 1];
                            top_ids[j - 1] = ti;
                        }
                    }
                    for (0..5) |k| {
                        var dec_buf: [256]u8 = undefined;
                        const tok_str = tokenizer.decodeToken(top_ids[k], &dec_buf);
                        log.info("  metal prefill logit #{d}: id={d} val={d:.4} \"{s}\"", .{ k, top_ids[k], top_vals[k], tok_str });
                    }
                }

                if (config.debug) {
                    log.debug("Output tokens ({d}): {any}", .{
                        output_tokens.len,
                        output_tokens[0..@min(output_tokens.len, 20)],
                    });
                    const show_n = @min(output_tokens.len, 5);
                    for (0..show_n) |ti| {
                        const tok_str = if (output_tokens[ti] < tokenizer.vocab.len) tokenizer.vocab[output_tokens[ti]] else "?";
                        log.debug("  gen[{d}]: id={d} \"{s}\"", .{ ti, output_tokens[ti], tok_str });
                    }
                }

                // Decode tokens to text
                var text_buf: std.ArrayList(u8) = .empty;
                defer text_buf.deinit(allocator);
                for (output_tokens) |tid| {
                    var dec_buf: [256]u8 = undefined;
                    const decoded = tokenizer.decodeToken(tid, &dec_buf);
                    if (decoded.len > 0) {
                        try text_buf.appendSlice(allocator, decoded);
                    } else {
                        try text_buf.appendSlice(allocator, "<?>");
                    }
                }
                const output_text = trimCliOutputText(text_buf.items, use_chat_prompt or eos_id == std.math.maxInt(u32));
                log.info("Output ({d} tokens): {s}", .{ output_tokens.len, output_text });
            }
        } else {
            // Metal serialises generation behind ServerState.generation_mutex, so
            // --parallel is how many requests may be in flight (one running, the
            // rest queued), not how many decode at once. The native CUDA/ROCm path
            // has real slots.
            log.info("Server mode — port {d}, generation serialized, up to {d} request(s) in flight", .{ config.port, config.max_parallel });

            var manager = if (resolved_model) |startup_model|
                model_manager_mod.ModelManager.init(startup_model.spec, &device, allocator) catch |err| {
                    if (err == error.GpuAlreadyReserved) {
                        reportGpuProcessLockError(err, .metal, device.selected_device_index);
                    }
                    log.err("Failed to init Metal model manager: {s}", .{@errorName(err)});
                    std.process.exit(1);
                }
            else
                model_manager_mod.ModelManager.initEmpty(&device, config.context_length, allocator);
            defer manager.deinit();

            runHttpServer(config, &manager, allocator);
        }
        return;
    }

    // Native CUDA/ROCm backend. Placed before the Vulkan tail; the
    // `return` makes the Vulkan code below comptime-unreachable here (same
    // pattern as the Metal block above), so it is never analyzed here.
    if (comptime gpu.is_cuda) {
        // Use the same resolved startup selection as Metal/Vulkan: explicit
        // paths, managed IDs, active selections, and downloaded HF models.
        var accelerator_config = config;
        accelerator_config.model_path = model_path;
        runCuda(accelerator_config, allocator) catch |err| {
            log.err("{s} run failed: {s}", .{ accelerator_name, @errorName(err) });
            std.process.exit(1);
        };
        return;
    }

    // Vulkan backend (Linux)
    var vk_instance = instance_mod.Instance.init(allocator, config.gpuDevicePreference()) catch |err| {
        log.err("Vulkan init failed: {s}", .{@errorName(err)});
        std.process.exit(1);
    };
    defer vk_instance.deinit();

    // Detect GPU capabilities
    const gpu_config = gpu_detect.detect(&vk_instance);
    gpu_config.log_info();

    // Determine shader directory — probe relative paths first, then fall back
    // to a path relative to the running executable so that installed layouts
    // (e.g. Nix store: $out/bin/zinc → $out/share/zinc/shaders) work correctly.
    const shader_dir = resolveShaderDir(allocator) catch |err| {
        log.err("Could not locate shader directory: {s}", .{@errorName(err)});
        std.process.exit(1);
    };
    defer allocator.free(shader_dir);

    if (config.prompt) |prompt| {
        var gpu_process_lock = process_lock_mod.acquire(.vulkan, vk_instance.selected_device_index) catch |err| {
            reportGpuProcessLockError(err, .vulkan, vk_instance.selected_device_index);
        };
        defer gpu_process_lock.deinit();

        log.debug("Prompt: {s}", .{prompt});

        var cmd_pool = try CommandPool.init(&vk_instance);
        defer cmd_pool.deinit();

        var model = loader_mod.load(model_path.?, &vk_instance, &cmd_pool, allocator) catch |err| {
            log.err("Failed to load model: {s}", .{@errorName(err)});
            std.process.exit(1);
        };
        defer model.deinit(&vk_instance);
        if (config.context_length) |requested_context| {
            memory_plan.applyRequestedContextLimit(&model.config, requested_context);
        } else if (model.config.architecture == .inkling2_loop) {
            memory_plan.applyRequestedContextLimit(&model.config, @import("model/inkling.zig").default_context_length);
        } else {
            // Same vLLM-style auto context as the server and the Metal CLI:
            // spend 85% of VRAM on weights + KV. Handing the engine the
            // architectural ceiling instead lets it trim against the full
            // card, which fills VRAM to the last few hundred MB and spills
            // buffers to system memory (Qwen 3.8 27B on a 32 GB R9700 lost
            // 17% of MTP decode and 10% of plain decode that way).
            const auto_context = memory_plan.autoContextTokensForDeviceBudget(
                memory_plan.profileWithKvBlockBytes(model.config, kv_dtype.bytesPer32Elems()),
                forward_mod.tensorBytes(&model),
                vk_instance.vramBytes(),
                model.config.context_length,
            );
            memory_plan.applyRequestedContextLimit(&model.config, auto_context);
        }

        var engine = forward_mod.InferenceEngine.init(&model, &vk_instance, gpu_config, shader_dir, allocator) catch |err| {
            log.err("Failed to init inference engine: {s}", .{@errorName(err)});
            std.process.exit(1);
        };
        defer engine.deinit();

        if (wants_graph_artifacts) {
            const graph = engine.decodeGraph() orelse return error.UnsupportedArchitecture;
            writeDecodeGraphArtifacts(graph, config.graph_report_path, config.graph_dot_path, allocator) catch |err| {
                log.err("Failed to export decode graph artifacts: {s}", .{@errorName(err)});
                std.process.exit(1);
            };
        }

        if (config.profile) {
            engine.enableProfiling() catch |err| {
                log.warn("Failed to enable profiling: {s}", .{@errorName(err)});
            };
        }
        if (config.debug) {
            engine.enableLogitsReadback();
            if (config.profile) {
                engine.enableValidationDiagnostics();
            }
        }

        // A numerics check in place of the prompt, as on the native backends.
        if (host_io.getenv("ZINC_TF_SCORE")) |path| {
            var scorer = forward_mod.Scorer.init(&engine, allocator);
            defer scorer.deinit();
            const out_path = if (host_io.getenv("ZINC_TF_OUT")) |o| try allocator.dupe(u8, o) else try teacher_force.defaultOutPath(allocator, path);
            defer allocator.free(out_path);
            return teacher_force.run(&scorer, path, out_path, engine.contextCapacity(), kl_eval.LogitAdjust.of(model.config), null, allocator);
        }

        // Initialize native BPE tokenizer from GGUF metadata
        var tokenizer = tokenizer_mod.Tokenizer.initFromGGUF(&model.gguf_file, allocator) catch |err| {
            log.err("Failed to init tokenizer from GGUF: {s}", .{@errorName(err)});
            std.process.exit(1);
        };
        defer tokenizer.deinit();

        const auto_chat = !config.chat and !config.raw_prompt and shouldAutoChatCliPrompt(&tokenizer, prompt);
        const use_chat_prompt = config.chat or auto_chat;
        var prepared_prompt = try prepareCliPrompt(&tokenizer, prompt, use_chat_prompt, config.system_prompt, allocator);
        defer prepared_prompt.deinit(allocator);
        if (use_chat_prompt) {
            log.debug("Prompt mode: {s}chat template ({d} chars)", .{
                if (auto_chat) "auto " else "",
                prepared_prompt.text.len,
            });
        }

        // Tokenize prompt into caller-owned storage. This keeps CLI and server
        // prompt construction on the same code path, including BOS handling.
        const prompt_tokens = try tokenizer.encodePrompt(prepared_prompt.text, allocator);
        defer allocator.free(prompt_tokens);

        log.info("Prompt fingerprint: raw={x} prepared={x} mode={s} prompt_tokens={d}", .{
            promptFingerprint(prompt),
            promptFingerprint(prepared_prompt.text),
            if (use_chat_prompt) "chat" else "raw",
            prompt_tokens.len,
        });
        log.info("Prompt tokens ({d}): {any}", .{ prompt_tokens.len, prompt_tokens[0..@min(prompt_tokens.len, 30)] });
        // Decode prompt tokens for verification
        {
            var pt_buf: std.ArrayList(u8) = .empty;
            defer pt_buf.deinit(allocator);
            for (prompt_tokens) |tid| {
                if (tid < tokenizer.vocab.len) {
                    try pt_buf.appendSlice(allocator, tokenizer.vocab[tid]);
                } else {
                    try pt_buf.appendSlice(allocator, "<?>");
                }
            }
            log.debug("Prompt decoded: \"{s}\"", .{pt_buf.items});
        }

        const eos_id = if (envIsOn("ZINC_BENCH_IGNORE_EOS")) std.math.maxInt(u32) else cliGenerationStopId(&tokenizer, use_chat_prompt);
        if (eos_id == std.math.maxInt(u32)) {
            log.info("Benchmark mode: ignoring EOS until max_tokens", .{});
        }

        // Generate
        // Stop on every end-of-generation token (e.g. <|endoftext|> as well as
        // <|im_end|>), except in benchmark mode, which runs to max_tokens.
        const extra_stop_ids: []const u32 = if (eos_id == std.math.maxInt(u32)) &.{} else tokenizer.eog_ids;
        const output_tokens = try forward_mod.generate(&engine, prompt_tokens, config.max_tokens, eos_id, extra_stop_ids, allocator);
        defer allocator.free(output_tokens);

        // Output token IDs
        log.debug("Output tokens ({d}): {any}", .{
            output_tokens.len,
            output_tokens[0..@min(output_tokens.len, 20)],
        });

        // Debug: dump first 5 generated tokens with their vocabulary text
        if (config.debug) {
            const show_n = @min(output_tokens.len, 5);
            for (0..show_n) |ti| {
                const tok_str = if (output_tokens[ti] < tokenizer.vocab.len) tokenizer.vocab[output_tokens[ti]] else "?";
                log.debug("  gen[{d}]: id={d} \"{s}\"", .{ ti, output_tokens[ti], tok_str });
            }
        }
        // Debug: inspect the last logits, including the legacy Qwen anchors.
        if (config.debug) {
            const logits = engine.lastLogits();
            if (model.config.architecture != .inkling2_loop and logits.len > 11751) {
                log.debug("  logit[11751 'Paris']={d:.4} logit[524 'not']={d:.4} logit[264 'a']={d:.4}", .{
                    logits[11751], logits[524], logits[264],
                });
            }
            // Find top 5
            var top_ids: [5]u32 = .{ 0, 0, 0, 0, 0 };
            var top_vals: [5]f32 = .{ -std.math.inf(f32), -std.math.inf(f32), -std.math.inf(f32), -std.math.inf(f32), -std.math.inf(f32) };
            for (logits, 0..) |v, i| {
                if (v > top_vals[4]) {
                    top_vals[4] = v;
                    top_ids[4] = @intCast(i);
                    // Bubble sort to maintain top 5
                    var j: usize = 4;
                    while (j > 0 and top_vals[j] > top_vals[j - 1]) : (j -= 1) {
                        const tv = top_vals[j];
                        top_vals[j] = top_vals[j - 1];
                        top_vals[j - 1] = tv;
                        const ti = top_ids[j];
                        top_ids[j] = top_ids[j - 1];
                        top_ids[j - 1] = ti;
                    }
                }
            }
            for (0..5) |k| {
                const tok_str = if (top_ids[k] < tokenizer.vocab.len) tokenizer.vocab[top_ids[k]] else "?";
                log.debug("  logit #{d}: id={d} val={d:.4} \"{s}\"", .{ k, top_ids[k], top_vals[k], tok_str });
            }
            // Also check: are logits mostly zero? NaN? Inf?
            var n_zero: u32 = 0;
            var n_nan: u32 = 0;
            var n_inf: u32 = 0;
            var sum_abs: f64 = 0;
            for (logits) |v| {
                if (v == 0) n_zero += 1;
                if (std.math.isNan(v)) n_nan += 1;
                if (std.math.isInf(v)) n_inf += 1;
                sum_abs += @abs(@as(f64, v));
            }
            log.debug("  logit stats: zeros={d} NaN={d} Inf={d} mean_abs={d:.4}", .{
                n_zero, n_nan, n_inf, sum_abs / @as(f64, @floatFromInt(logits.len)),
            });
        }

        // Decode tokens to text using the vocabulary
        {
            var text_buf: std.ArrayList(u8) = .empty;
            defer text_buf.deinit(allocator);
            for (output_tokens) |tid| {
                var dec_buf: [256]u8 = undefined;
                const decoded = tokenizer.decodeToken(tid, &dec_buf);
                if (decoded.len > 0) {
                    try text_buf.appendSlice(allocator, decoded);
                } else {
                    try text_buf.appendSlice(allocator, "<?>");
                }
            }
            const structured = use_chat_prompt and tokenizer.detectTemplateKind() == .inkling2;
            const normalized = if (structured) try allocator.alloc(u8, text_buf.items.len) else null;
            defer if (normalized) |buf| allocator.free(buf);
            const output_text = if (normalized) |buf|
                try routes_mod.normalizeStructuredAssistantOutput(&tokenizer, text_buf.items, true, buf)
            else
                trimCliOutputText(text_buf.items, use_chat_prompt or eos_id == std.math.maxInt(u32));
            log.info("Output text: {s}", .{output_text});
            // Also log raw token IDs for debugging
            log.info("Output tokens ({d}): first20={any}", .{
                output_tokens.len,
                output_tokens[0..@min(output_tokens.len, 20)],
            });
        }
    } else {
        // Same as the Metal branch: one generation at a time behind
        // ServerState.generation_mutex; --parallel bounds the queue, not the
        // number of requests decoding together.
        log.info("Server mode — port {d}, generation serialized, up to {d} request(s) in flight", .{ config.port, config.max_parallel });

        var manager = if (resolved_model) |startup_model|
            model_manager_mod.ModelManager.init(startup_model.spec, &vk_instance, gpu_config, shader_dir, allocator) catch |err| {
                if (err == error.GpuAlreadyReserved) {
                    reportGpuProcessLockError(err, .vulkan, vk_instance.selected_device_index);
                }
                log.err("Failed to init model manager: {s}", .{@errorName(err)});
                std.process.exit(1);
            }
        else
            model_manager_mod.ModelManager.initEmpty(&vk_instance, gpu_config, shader_dir, config.context_length, allocator);
        defer manager.deinit();
        runHttpServer(config, &manager, allocator);
    }
}

test "parseArgs: defaults" {
    const args = [_][:0]const u8{"zinc"};
    const config = try parseArgs(&args);
    try std.testing.expectEqual(@as(u16, 8080), config.port);
    try std.testing.expect(config.context_length == null);
    try std.testing.expectEqual(@as(u8, 0), config.kv_quant);
    try std.testing.expect(config.model_path == null);
    try std.testing.expect(config.model_id == null);
    try std.testing.expectEqual(@as(u32, 0), config.device_index);
    try std.testing.expect(!config.device_index_explicit);
    if (comptime gpu.is_vulkan) {
        try std.testing.expectEqual(instance_mod.auto_select_device_index, config.gpuDevicePreference());
    } else {
        try std.testing.expectEqual(@as(u32, 0), config.gpuDevicePreference());
    }
    try std.testing.expect(config.prompt == null);
    try std.testing.expect(config.system_prompt == null);
    try std.testing.expect(!config.chat);
    try std.testing.expect(!config.raw_prompt);
    try std.testing.expectEqual(Command.run, config.command);
}

test "parseArgs: full args" {
    const args = [_][:0]const u8{
        "zinc",         "-m",         "model.gguf",     "--model-id",      "qwen35-9b-q4k-m",
        "-p",           "9090",       "-d",             "1",               "-c",
        "8192",         "--parallel", "8",              "--prompt",        "hello",
        "--max-tokens", "32",         "--chat",         "--system-prompt", "system guidance",
        "--kv-quant",   "3",          "--graph-report", "graph.json",      "--graph-dot",
        "graph.dot",
    };
    const config = try parseArgs(&args);
    try std.testing.expectEqualStrings("model.gguf", config.model_path.?);
    try std.testing.expectEqualStrings("qwen35-9b-q4k-m", config.model_id.?);
    try std.testing.expectEqual(@as(u16, 9090), config.port);
    try std.testing.expectEqual(@as(u32, 1), config.device_index);
    try std.testing.expect(config.device_index_explicit);
    try std.testing.expectEqual(@as(u32, 1), config.gpuDevicePreference());
    try std.testing.expectEqual(@as(?u32, 8192), config.context_length);
    try std.testing.expectEqual(@as(u32, 8), config.max_parallel);
    try std.testing.expectEqualStrings("hello", config.prompt.?);
    try std.testing.expectEqualStrings("system guidance", config.system_prompt.?);
    try std.testing.expectEqual(@as(u32, 32), config.max_tokens);
    try std.testing.expect(config.chat);
    try std.testing.expect(!config.raw_prompt);
    try std.testing.expectEqual(@as(u8, 3), config.kv_quant);
    try std.testing.expectEqualStrings("graph.json", config.graph_report_path.?);
    try std.testing.expectEqualStrings("graph.dot", config.graph_dot_path.?);
}

test "parseArgs: -hf sets hf_spec" {
    const args = [_][:0]const u8{ "zinc", "-hf", "unsloth/Qwen3.5-9B-GGUF:Q4_K_M" };
    const config = try parseArgs(&args);
    try std.testing.expectEqualStrings("unsloth/Qwen3.5-9B-GGUF:Q4_K_M", config.hf_spec.?);
}

test "parseArgs: -hf conflicts with -m and --model-id" {
    const with_model = [_][:0]const u8{ "zinc", "-hf", "a/b", "-m", "model.gguf" };
    try std.testing.expectError(error.ConflictingModelSources, parseArgs(&with_model));
    const with_id = [_][:0]const u8{ "zinc", "-hf", "a/b", "--model-id", "qwen35-9b-q4k-m" };
    try std.testing.expectError(error.ConflictingModelSources, parseArgs(&with_id));
}

test "CUDA serving clamps Gemma MoE to one slot" {
    try std.testing.expectEqual(@as(u32, 1), cudaServeSlotCount(4, true));
    try std.testing.expectEqual(@as(u32, 8), cudaServeSlotCount(8, false));
    try std.testing.expectEqual(@as(u32, 1), cudaServeSlotCount(0, false));
    try std.testing.expectEqual(@as(u32, 64), cudaServeSlotCount(128, false));
}

test "the Q8 KV cache refuses more than one resolved slot, except Qwen4's" {
    const Format = @import("compute/kv_storage.zig").Format;
    try checkKvSlots(.q8, 1, false);
    try checkKvSlots(.f32, 4, false);
    try std.testing.expectError(error.UnsupportedKvCacheConfiguration, checkKvSlots(.q8, 2, false));
    // Qwen4 without --parallel resolves to one slot, so its default Q8 serves;
    // an explicit Q8 on a model that takes --parallel 4 does not.
    try checkKvSlots(try Format.resolve(null, true, 262144), cudaServeSlotCount(4, true), false);
    try std.testing.expectError(error.UnsupportedKvCacheConfiguration, checkKvSlots(try Format.resolve("q8", true, 65536), cudaServeSlotCount(4, false), false));
}

test "Qwen4's planned slots serve with the Q8 cache and with F32" {
    var cfg = std.mem.zeroes(@import("model/config.zig").ModelConfig);
    cfg.architecture = .qwen4;
    // Model switching (validate) and loading (load) both take slots, context
    // and format from the plan, then check the format against the slots.
    for ([_]u32{ 2, 4, 8 }) |n| {
        for ([_]?[]const u8{ null, "q8", "f32" }) |kv_cache| {
            const plan = try nativeServePlan(.{ .max_parallel = n, .max_parallel_explicit = true }, cfg, false, 262144, kv_cache);
            try std.testing.expectEqual(n, plan.slots);
            try checkKvSlots(try planKvFormat(plan, cfg, 0, false, kv_cache, 0), plan.slots, true);
        }
    }
}

test "parseArgs: allows large context requests" {
    const args = [_][:0]const u8{ "zinc", "-c", "65536" };
    const config = try parseArgs(&args);
    try std.testing.expectEqual(@as(?u32, 65536), config.context_length);
}

test "parseArgs: -c 0 requests auto-sizing" {
    const args = [_][:0]const u8{ "zinc", "-c", "0" };
    const config = try parseArgs(&args);
    try std.testing.expect(config.context_length == null);
}

test "parseArgs: help flag" {
    const args = [_][:0]const u8{ "zinc", "--help" };
    const config = try parseArgs(&args);
    try std.testing.expect(config.show_help);
    try std.testing.expect(!config.show_help_all);
}

test "parseArgs: help-all flag" {
    const args = [_][:0]const u8{ "zinc", "--help-all" };
    const config = try parseArgs(&args);
    try std.testing.expect(config.show_help);
    try std.testing.expect(config.show_help_all);
}

test "parseArgs: version flag" {
    const args = [_][:0]const u8{ "zinc", "--version" };
    const config = try parseArgs(&args);
    try std.testing.expect(config.show_version);
}

test "parseArgs: upgrade takes one of --check, --rollback or a release tag" {
    const plain = try parseArgs(&[_][:0]const u8{ "zinc", "upgrade" });
    try std.testing.expect(plain.command == .upgrade);
    try std.testing.expect(!plain.upgrade.check_only and !plain.upgrade.rollback and plain.upgrade.tag == null);

    // `--check` after `upgrade` asks about releases, not for diagnostics.
    const checked = try parseArgs(&[_][:0]const u8{ "zinc", "upgrade", "--check" });
    try std.testing.expect(checked.upgrade.check_only and !checked.check);

    const pinned = try parseArgs(&[_][:0]const u8{ "zinc", "upgrade", "v0.3.1" });
    try std.testing.expectEqualStrings("v0.3.1", pinned.upgrade.tag.?);

    const back = try parseArgs(&[_][:0]const u8{ "zinc", "upgrade", "--rollback" });
    try std.testing.expect(back.upgrade.rollback);

    const rejected = [_][]const [:0]const u8{
        &.{ "zinc", "upgrade", "--check", "--rollback" },
        &.{ "zinc", "upgrade", "--rollback", "v0.3.1" },
        &.{ "zinc", "upgrade", "v0.3.1", "v0.3.0" },
        &.{ "zinc", "upgrade", "0.3.1" },
        &.{ "zinc", "upgrade", "--yes" },
        &.{ "zinc", "serve", "upgrade" },
    };
    for (rejected) |args| try std.testing.expectError(error.UnknownArgument, parseArgs(args));
}

test "parseArgs: invalid kv-quant" {
    const args = [_][:0]const u8{ "zinc", "--kv-quant", "5" };
    try std.testing.expectError(error.InvalidKvQuant, parseArgs(&args));
}

test "parseArgs: unknown argument" {
    const args = [_][:0]const u8{ "zinc", "--foo" };
    try std.testing.expectError(error.UnknownArgument, parseArgs(&args));
}

test "parseArgs: profile flag" {
    const args = [_][:0]const u8{ "zinc", "--profile", "--prompt", "test" };
    const config = try parseArgs(&args);
    try std.testing.expect(config.profile);
    try std.testing.expectEqualStrings("test", config.prompt.?);
}

test "parseArgs: profile defaults to false" {
    const args = [_][:0]const u8{ "zinc", "--prompt", "hi" };
    const config = try parseArgs(&args);
    try std.testing.expect(!config.profile);
}

test "parseArgs: max tokens flag" {
    for ([_][:0]const u8{ "-n", "--max-tokens" }) |flag| {
        const args = [_][:0]const u8{ "zinc", "--prompt", "hi", flag, "12" };
        const config = try parseArgs(&args);
        try std.testing.expectEqual(@as(u32, 12), config.max_tokens);
        try std.testing.expect(config.max_tokens_explicit);
    }
    const plain = [_][:0]const u8{ "zinc", "--prompt", "hi" };
    try std.testing.expect(!(try parseArgs(&plain)).max_tokens_explicit);
}

test "parseArgs: chat flag" {
    const args = [_][:0]const u8{ "zinc", "--prompt", "hi", "--chat" };
    const config = try parseArgs(&args);
    try std.testing.expect(config.chat);
    try std.testing.expectEqualStrings("hi", config.prompt.?);
}

test "model-list support keeps unknown fit nullable without probing a GPU" {
    const qwen4 = catalog_mod.find("qwen4-35b-a3b-q4k-m").?;
    var profile = "amd-rdna4-32gb".*;
    const support = ManagedGpuSupport{ .profile = &profile, .vram_budget_bytes = 32 * 1024 * 1024 * 1024, .from_cache = false };
    try std.testing.expectEqual(@as(?bool, null), modelListSupport(qwen4.*, null, true));
    try std.testing.expectEqual(@as(?bool, null), modelListSupport(qwen4.*, &support, null));
    try std.testing.expectEqual(@as(?bool, false), modelListSupport(qwen4.*, &support, false));
    try std.testing.expectEqual(@as(?bool, managed_mod.catalog_backend == .rocm), modelListSupport(qwen4.*, &support, true));
}

test "model commands give a next step for unknown ids and an empty list" {
    var buf: [512]u8 = undefined;
    for ([_]Command{ .model_pull, .model_use }) |command| {
        var w: std.Io.Writer = .fixed(&buf);
        try writeUnknownManagedModel(&w, "qwen9-future", command);
        try std.testing.expectEqualStrings(
            "error: unknown managed model 'qwen9-future'.\n" ++
                "Run 'zinc model list --all' to see this build's catalog; models added after this release need a newer build.\n",
            w.buffered(),
        );
    }
    var rm: std.Io.Writer = .fixed(&buf);
    try writeUnknownManagedModel(&rm, "qwen9-future", .model_rm);
    try std.testing.expect(std.mem.indexOf(u8, rm.buffered(), "'qwen9-future': it is not in this build's catalog and is not installed") != null);
    try std.testing.expect(std.mem.indexOf(u8, rm.buffered(), "zinc model list --all") != null);
    try std.testing.expect(std.mem.indexOf(u8, empty_model_list_hint, "zinc model list --all") != null);
    try std.testing.expect(std.mem.indexOf(u8, empty_model_list_hint, "-m <file.gguf>") != null);
}

test "pull and use name the build a model needs when this backend cannot load it" {
    var buf: [512]u8 = undefined;
    const qwen4 = catalog_mod.find("qwen4-35b-a3b-q4k-m").?.*;
    for ([_]catalog_mod.CatalogBackend{ .vulkan, .metal, .cuda }) |backend| {
        try std.testing.expect(!catalog_mod.backendLoadsEntry(qwen4, backend));
    }
    try std.testing.expect(catalog_mod.backendLoadsEntry(qwen4, .rocm));
    var pull: std.Io.Writer = .fixed(&buf);
    try writeBackendCannotLoad(&pull, qwen4, .vulkan, .model_pull, false);
    try std.testing.expectEqualStrings(
        "error: Qwen4 35B-A3B Q4_K_M needs a HIP / ROCm build; this zinc was built for Vulkan.\n" ++
            "Nothing was downloaded. Re-run with --force to download it anyway.\n",
        pull.buffered(),
    );

    const inkling = catalog_mod.find("inkling-2-mini-q4-0").?.*;
    var use: std.Io.Writer = .fixed(&buf);
    try writeBackendCannotLoad(&use, inkling, .metal, .model_use, false);
    try std.testing.expectEqualStrings(
        "error: Inkling 2 Mini Q4_0 needs a HIP / ROCm or Vulkan build; this zinc was built for Metal.\n" ++
            "The active model was not changed. Re-run with --force to select it anyway.\n",
        use.buffered(),
    );

    var forced: std.Io.Writer = .fixed(&buf);
    try writeBackendCannotLoad(&forced, qwen4, .cuda, .model_pull, true);
    try std.testing.expect(std.mem.startsWith(u8, forced.buffered(), "warning: Qwen4 35B-A3B Q4_K_M needs a HIP / ROCm build; this zinc was built for CUDA.\n"));
    try std.testing.expect(std.mem.endsWith(u8, forced.buffered(), "Downloading anyway because of --force.\n"));
}

test "model-list JSON serializes backend scope and nullable support without loading a model" {
    const allocator = std.testing.allocator;
    const qwen4 = catalog_mod.find("qwen4-35b-a3b-q4k-m").?;
    for ([_]?bool{ null, false, true }) |supported| {
        var output: std.Io.Writer.Allocating = .init(allocator);
        defer output.deinit();
        try output.writer.writeAll("{\n");
        try writeModelQualificationJson(&output.writer, qwen4.*, supported);
        try output.writer.writeAll("\"end\":true}");
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, output.written(), .{});
        defer parsed.deinit();
        const value = parsed.value.object.get("supported_on_current_gpu").?;
        if (supported) |expected| {
            try std.testing.expectEqual(expected, value.bool);
        } else {
            try std.testing.expect(value == .null);
        }
        try std.testing.expectEqualStrings("rocm", parsed.value.object.get("tested_backend").?.string);
    }
    // No support snapshot means the full producer does only installation
    // metadata checks, never a GPU probe or GGUF fit inspection.
    var output: std.Io.Writer.Allocating = .init(allocator);
    defer output.deinit();
    try printManagedModelListJson(&output.writer, null, null, allocator);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, output.written(), .{});
    defer parsed.deinit();
    var found = false;
    for (parsed.value.array.items) |row| {
        try std.testing.expect(row.object.get("supported_on_current_gpu").? == .null);
        if (std.mem.eql(u8, row.object.get("id").?.string, qwen4.id)) {
            found = true;
            try std.testing.expectEqualStrings("rocm", row.object.get("tested_backend").?.string);
            try std.testing.expect(row.object.get("recommended_for_chat").?.bool);
            try std.testing.expect(row.object.get("thinking_stable").?.bool);
        }
    }
    try std.testing.expect(found);
}

test "parseArgs: raw flag" {
    const args = [_][:0]const u8{ "zinc", "--prompt", "hi", "--raw" };
    const config = try parseArgs(&args);
    try std.testing.expect(config.raw_prompt);
    try std.testing.expect(!config.chat);
    try std.testing.expectEqualStrings("hi", config.prompt.?);
}

test "parseArgs: raw and chat conflict" {
    const args = [_][:0]const u8{ "zinc", "--prompt", "hi", "--chat", "--raw" };
    try std.testing.expectError(error.ConflictingPromptModes, parseArgs(&args));
}

test "parseArgs: system prompt requires explicit CLI chat mode" {
    const valid_args = [_][:0]const u8{ "zinc", "--prompt", "hi", "--chat", "--system-prompt", "be direct" };
    const valid = try parseArgs(&valid_args);
    try std.testing.expectEqualStrings("be direct", valid.system_prompt.?);

    const no_chat = [_][:0]const u8{ "zinc", "--prompt", "hi", "--system-prompt", "be direct" };
    try std.testing.expectError(error.SystemPromptRequiresChat, parseArgs(&no_chat));

    const no_prompt = [_][:0]const u8{ "zinc", "--chat", "--system-prompt", "be direct" };
    try std.testing.expectError(error.SystemPromptRequiresChat, parseArgs(&no_prompt));
}

test "helpText: short help hides developer-only flags" {
    const text = helpText(false);
    try std.testing.expect(std.mem.indexOf(u8, text, "--help-all") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "Common options:") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "--graph-report") == null);
    try std.testing.expect(std.mem.indexOf(u8, text, "--profile") == null);
    try std.testing.expect(std.mem.indexOf(u8, text, "--debug") == null);
}

test "helpText: full help includes supported developer-only flags" {
    const text = helpText(true);
    try std.testing.expect(std.mem.indexOf(u8, text, "Analysis and developer options:") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "--graph-report") != null);
    try std.testing.expectEqual(!gpu.is_cuda, std.mem.indexOf(u8, text, "--profile") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "--debug") != null);
}

test "parseArgs: managed model subcommands" {
    const list_args = [_][:0]const u8{ "zinc", "model", "list", "--all" };
    const list_config = try parseArgs(&list_args);
    try std.testing.expectEqual(Command.model_list, list_config.command);
    try std.testing.expect(list_config.show_all_models);

    const pull_args = [_][:0]const u8{ "zinc", "model", "pull", "qwen35-9b-q4k-m" };
    const pull_config = try parseArgs(&pull_args);
    try std.testing.expectEqual(Command.model_pull, pull_config.command);
    try std.testing.expectEqualStrings("qwen35-9b-q4k-m", pull_config.command_model_id.?);

    const active_args = [_][:0]const u8{ "zinc", "model", "active" };
    const active_config = try parseArgs(&active_args);
    try std.testing.expectEqual(Command.model_active, active_config.command);

    const rm_args = [_][:0]const u8{ "zinc", "model", "rm", "-f", "qwen35-9b-q4k-m" };
    const rm_config = try parseArgs(&rm_args);
    try std.testing.expectEqual(Command.model_rm, rm_config.command);
    try std.testing.expect(rm_config.command_force);
    try std.testing.expectEqualStrings("qwen35-9b-q4k-m", rm_config.command_model_id.?);

    const use_args = [_][:0]const u8{ "zinc", "model", "use", "qwen35-9b-q4k-m", "--force" };
    const use_config = try parseArgs(&use_args);
    try std.testing.expectEqual(Command.model_use, use_config.command);
    try std.testing.expect(use_config.command_force);
    try std.testing.expectEqualStrings("qwen35-9b-q4k-m", use_config.command_model_id.?);
}

test "parseArgs: chat command" {
    const args = [_][:0]const u8{ "zinc", "chat", "--model-id", "qwen35-9b-q4k-m" };
    const config = try parseArgs(&args);
    try std.testing.expectEqual(Command.chat, config.command);
    try std.testing.expectEqualStrings("qwen35-9b-q4k-m", config.model_id.?);
    try std.testing.expectEqual(@as(u16, 9090), config.port);
}

test "parseArgs: chat command preserves explicit port before subcommand" {
    const args = [_][:0]const u8{ "zinc", "-p", "8088", "chat" };
    const config = try parseArgs(&args);
    try std.testing.expectEqual(Command.chat, config.command);
    try std.testing.expectEqual(@as(u16, 8088), config.port);
}

test "parseArgs: chat command preserves explicit port after subcommand" {
    const args = [_][:0]const u8{ "zinc", "chat", "-p", "8088" };
    const config = try parseArgs(&args);
    try std.testing.expectEqual(Command.chat, config.command);
    try std.testing.expectEqual(@as(u16, 8088), config.port);
}

test "parseArgs: chat command rejects prompt mode" {
    const args = [_][:0]const u8{ "zinc", "chat", "--prompt", "hello" };
    try std.testing.expectError(error.ChatCommandDoesNotTakePrompt, parseArgs(&args));
}

test "parseArgs: chat command rejects model subcommands" {
    const args = [_][:0]const u8{ "zinc", "chat", "model", "list" };
    try std.testing.expectError(error.UnknownArgument, parseArgs(&args));
}

test "resolveCheckTarget returns general diagnostics target when no model is specified" {
    const config = Config{};
    var target = try resolveCheckTarget(config, std.testing.allocator);
    defer target.deinit(std.testing.allocator);

    try std.testing.expect(target.model_path == null);
    try std.testing.expect(target.managed_model == null);
}

test "resolveCheckTarget uses raw gguf path when no managed id is provided" {
    const config = Config{ .model_path = "model.gguf" };
    var target = try resolveCheckTarget(config, std.testing.allocator);
    defer target.deinit(std.testing.allocator);

    try std.testing.expectEqualStrings("model.gguf", target.model_path.?);
    try std.testing.expect(target.managed_model == null);
}

test "resolveCheckTarget prefers managed model id over raw gguf path" {
    const config = Config{
        .model_id = "qwen35-9b-q4k-m",
        .model_path = "raw.gguf",
    };
    var target = try resolveCheckTarget(config, std.testing.allocator);
    defer target.deinit(std.testing.allocator);

    try std.testing.expect(target.managed_model != null);
    try std.testing.expectEqualStrings("qwen35-9b-q4k-m", target.managed_model.?.id);
    if (target.model_path) |path| {
        try std.testing.expect(!std.mem.eql(u8, path, "raw.gguf"));
    }
}

/// Locate the compiled SPIR-V shader directory. Returns an allocated slice
/// owned by the caller.
fn resolveShaderDir(allocator: std.mem.Allocator) ![]u8 {
    return runtime_assets.resolveShaderDir(allocator, .spirv);
}

/// Test-friendly variant: probe `base_dir` for the cwd-relative candidates,
/// then fall back to `exe_dir_override/../share/zinc/shaders` (or the
/// running executable's directory when override is null).
fn resolveShaderDirFrom(allocator: std.mem.Allocator, base_dir: std.Io.Dir, exe_dir_override: ?[]const u8) ![]u8 {
    return runtime_assets.resolveShaderDirFrom(allocator, base_dir, exe_dir_override, .spirv);
}

test "resolveShaderDirFrom finds first cwd-relative candidate" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(host_io.io, "zig-out/share/zinc/shaders");
    const result = try resolveShaderDirFrom(std.testing.allocator, tmp.dir, "/nonexistent");
    defer std.testing.allocator.free(result);
    try std.testing.expectEqualStrings("zig-out/share/zinc/shaders", result);
}

test "resolveShaderDirFrom falls back to second candidate when first missing" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(host_io.io, "share/zinc/shaders");
    const result = try resolveShaderDirFrom(std.testing.allocator, tmp.dir, "/nonexistent");
    defer std.testing.allocator.free(result);
    try std.testing.expectEqualStrings("share/zinc/shaders", result);
}

test "resolveShaderDirFrom falls back to exe-relative when cwd has nothing" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    // Build an installed layout: <prefix>/bin/zinc with shaders at
    // <prefix>/share/zinc/shaders. POSIX path resolution requires each
    // component on the way to ".." to exist as a real directory, so create
    // both bin/ and share/zinc/shaders/.
    try tmp.dir.createDirPath(host_io.io, "install/bin");
    try tmp.dir.createDirPath(host_io.io, "install/share/zinc/shaders");
    const bin_dir = try tmp.dir.realPathFileAlloc(host_io.io, "install/bin", std.testing.allocator);
    defer std.testing.allocator.free(bin_dir);

    var empty = std.testing.tmpDir(.{});
    defer empty.cleanup();
    const result = try resolveShaderDirFrom(std.testing.allocator, empty.dir, bin_dir);
    defer std.testing.allocator.free(result);
    // The derived path is bin_dir + ../share/zinc/shaders → install/share/zinc/shaders.
    try std.testing.expect(std.mem.endsWith(u8, result, "share/zinc/shaders"));
}

test "resolveShaderDirFrom returns ShaderDirNotFound when no path exists" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try std.testing.expectError(error.ShaderDirNotFound, resolveShaderDirFrom(std.testing.allocator, tmp.dir, "/this/path/has/no/shaders"));
}

fn makeTestTokenizer(chat_template: ?[]const u8) tokenizer_mod.Tokenizer {
    return .{
        .vocab = &.{},
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = 1,
        .eos_id = 2,
        .prepend_bos = true,
        .chat_template = chat_template,
        .allocator = std.testing.allocator,
    };
}

test "prepareCliPrompt leaves non-chat prompts unowned" {
    var tok = makeTestTokenizer(null);
    defer tok.token_to_id.deinit();

    var prepared = try prepareCliPrompt(&tok, "hello", false, null, std.testing.allocator);
    defer prepared.deinit(std.testing.allocator);

    try std.testing.expectEqualStrings("hello", prepared.text);
    try std.testing.expect(prepared.owned_buf == null);
}

test "prepareCliPrompt returns full owned chat buffer" {
    var tok = makeTestTokenizer(null);
    defer tok.token_to_id.deinit();

    var prepared = try prepareCliPrompt(&tok, "Hello", true, null, std.testing.allocator);
    defer prepared.deinit(std.testing.allocator);

    try std.testing.expect(prepared.owned_buf != null);
    try std.testing.expect(prepared.text.ptr == prepared.owned_buf.?.ptr);
    try std.testing.expect(prepared.owned_buf.?.len >= prepared.text.len);
    try std.testing.expectEqualStrings("<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n", prepared.text);
}

test "prepareCliPrompt uses closed think scaffold for qwen chatml templates" {
    var tok = makeTestTokenizer(
        \\{%- if add_generation_prompt %}
        \\  {{- '<|im_start|>assistant\n' }}
        \\  {%- if enable_thinking is defined and enable_thinking is true %}
        \\    {{- '<think>\n' }}
        \\  {%- else %}
        \\    {{- '<think>\n\n</think>\n\n' }}
        \\  {%- endif %}
        \\{%- endif %}
    );
    defer tok.token_to_id.deinit();

    var prepared = try prepareCliPrompt(&tok, "Hello", true, null, std.testing.allocator);
    defer prepared.deinit(std.testing.allocator);

    try std.testing.expect(std.mem.indexOf(u8, prepared.text, "<|im_start|>user\nHello<|im_end|>\n") != null);
    try std.testing.expect(std.mem.endsWith(u8, prepared.text, "<|im_start|>assistant\n<think>\n\n</think>\n\n"));
}

test "prepareCliPrompt prepends an explicit system turn" {
    var tok = makeTestTokenizer(null);
    defer tok.token_to_id.deinit();

    var prepared = try prepareCliPrompt(
        &tok,
        "Review this code.",
        true,
        "You are a helpful assistant. Answer directly. Do not show analysis.",
        std.testing.allocator,
    );
    defer prepared.deinit(std.testing.allocator);

    try std.testing.expectEqualStrings(
        "<|im_start|>system\nYou are a helpful assistant. Answer directly. Do not show analysis.<|im_end|>\n" ++
            "<|im_start|>user\nReview this code.<|im_end|>\n<|im_start|>assistant\n",
        prepared.text,
    );
}

test "prepareCliPrompt uses gemma4 default closed-thought prompt in chat mode" {
    var tok = makeTestTokenizer(
        "{%- if enable_thinking is defined and enable_thinking -%}<|turn>system\n<|think|><turn|>\n{%- endif -%}<|turn>{{ role }}\n{{ content }}<turn|>\n{%- if add_generation_prompt -%}<|turn>model\n<|channel>thought\n<channel|>{%- endif -%}",
    );
    defer tok.token_to_id.deinit();
    tok.prepend_bos = true;
    tok.bos_id = 2;

    var prepared = try prepareCliPrompt(&tok, "Hello", true, null, std.testing.allocator);
    defer prepared.deinit(std.testing.allocator);

    try std.testing.expect(std.mem.indexOf(u8, prepared.text, "<bos><|turn>system\n<|think|><turn|>\n") == null);
    try std.testing.expect(std.mem.indexOf(u8, prepared.text, "<bos><|turn>user\nHello<turn|>\n<|turn>model\n<|channel>thought\n<channel|>") != null);
}

test "requestedIncludedWord extracts explicit CLI include-word constraint" {
    try std.testing.expectEqualStrings("benchmark", requestedIncludedWord("Focus on kernels and include the word benchmark.").?);
    try std.testing.expectEqualStrings("Benchmark", requestedIncludedWord("Include the word \"Benchmark\" in the first sentence.").?);
    try std.testing.expect(requestedIncludedWord("Focus on kernels.") == null);
}

test "prepareCliPrompt frontloads gemma4 include-word constraint in user turn" {
    var tok = makeTestTokenizer(
        "{%- if enable_thinking is defined and enable_thinking -%}<|turn>system\n<|think|><turn|>\n{%- endif -%}<|turn>{{ role }}\n{{ content }}<turn|>\n{%- if add_generation_prompt -%}<|turn>model\n<|channel>thought\n<channel|>{%- endif -%}",
    );
    defer tok.token_to_id.deinit();
    tok.prepend_bos = true;
    tok.bos_id = 2;

    var prepared = try prepareCliPrompt(
        &tok,
        "Write an implementation plan. Include the word benchmark.",
        true,
        null,
        std.testing.allocator,
    );
    defer prepared.deinit(std.testing.allocator);

    try std.testing.expect(std.mem.indexOf(u8, prepared.text, "<|turn>system\n") == null);
    try std.testing.expect(std.mem.indexOf(u8, prepared.text, "<|turn>user\nBegin the answer with the exact word benchmark. That word must be the first output word, then continue with the requested answer.\n\nWrite an implementation plan. Include the word benchmark.<turn|>\n") != null);
}

test "shouldAutoChatCliPrompt enables gemma4 turn templates" {
    var tok = makeTestTokenizer(
        "{%- if add_generation_prompt -%}<|turn>model\n<|channel>thought\n<channel|>{%- endif -%}",
    );
    defer tok.token_to_id.deinit();

    try std.testing.expect(shouldAutoChatCliPrompt(&tok, "Hello"));
    try std.testing.expect(!shouldAutoChatCliPrompt(&tok, "<|turn>user\nHello<turn|>"));
}

test "Muse Glimmer CLI auto-chat uses ATEM end-of-turn token" {
    var tok = makeTestTokenizer(
        "<atem:tool_call><|start|>{{ role }}<|message|>{{ content }}<|eot|>",
    );
    defer tok.token_to_id.deinit();
    tok.eot_id = 200021;

    try std.testing.expect(shouldAutoChatCliPrompt(&tok, "Hello"));
    try std.testing.expect(!shouldAutoChatCliPrompt(&tok, "<|start|>user<|message|>Hello<|eot|>"));
    try std.testing.expectEqual(@as(u32, 200021), cliGenerationStopId(&tok, true));
    try std.testing.expectEqual(tok.eosId(), cliGenerationStopId(&tok, false));
}

test "Inkling CLI auto-chat preserves an already formatted prompt" {
    var tok = makeTestTokenizer("<|message_model|><|content_model_end_sampling|>");
    defer tok.token_to_id.deinit();

    try std.testing.expect(shouldAutoChatCliPrompt(&tok, "Hello"));
    try std.testing.expect(!shouldAutoChatCliPrompt(&tok, "<|message_user|><|content_text|>Hello<|end_message|>"));
}

test "shouldAutoChatCliPrompt leaves ChatML templates raw" {
    var tok = makeTestTokenizer("<|im_start|>assistant\n");
    defer tok.token_to_id.deinit();

    try std.testing.expect(!shouldAutoChatCliPrompt(&tok, "Hello"));
}

test "trimCliOutputText strips chat terminator only in chat mode" {
    try std.testing.expectEqualStrings("Paris", trimCliOutputText("Paris<|im_end|>", true));
    try std.testing.expectEqualStrings("Paris", trimCliOutputText("Paris<turn|>", true));
    try std.testing.expectEqualStrings("Paris", trimCliOutputText("Paris<end_of_turn>", true));
    try std.testing.expectEqualStrings("Paris<|im_end|>", trimCliOutputText("Paris<|im_end|>", false));
    try std.testing.expectEqualStrings("Paris", trimCliOutputText("Paris", true));
}

test "trimCliOutputText extracts GPT-OSS Harmony final channel" {
    const raw =
        "<|channel|>analysis<|message|>Need answer.<|end|>" ++
        "<|start|>assistant<|channel|>final<|message|> Paris <|return|>";

    try std.testing.expectEqualStrings("Paris", trimCliOutputText(raw, true));
    try std.testing.expectEqualStrings(raw, trimCliOutputText(raw, false));
}

test "accelerator SSE escaping retains a full token of control bytes" {
    const text: [256]u8 = @splat(0);
    var buf: [4096]u8 = undefined;
    const payload = try formatChunkJson(&buf, &text, true);
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, payload, .{});
    defer parsed.deinit();
    const content = parsed.value.object.get("choices").?.array.items[0].object.get("delta").?.object.get("content").?.string;
    try std.testing.expectEqualStrings(&text, content);
}

test "explicit serving is headless and preserves existing port defaults" {
    const serve = try parseArgs(&.{ "zinc", "serve", "--model-id", "qwen35-9b-q4k-m" });
    try std.testing.expectEqual(Command.serve, serve.command);
    try std.testing.expectEqual(@as(u16, 8080), serve.port);
    const chat = try parseArgs(&.{ "zinc", "chat", "--no-browser", "-p", "9191" });
    try std.testing.expect(chat.no_browser);
    try std.testing.expectEqual(@as(u16, 9191), chat.port);
    try std.testing.expectError(error.ServeCommandDoesNotTakePrompt, parseArgs(&.{ "zinc", "serve", "--prompt", "hi" }));
    try std.testing.expectError(error.UnknownArgument, parseArgs(&.{ "zinc", "serve", "chat" }));
}

test "JSON diagnostics and version accept flags in either order" {
    for ([_][]const [:0]const u8{
        &.{ "zinc", "--version", "--json" }, &.{ "zinc", "--json", "--version" },
        &.{ "zinc", "--check", "--json" },   &.{ "zinc", "--json", "--check" },
    }) |args| {
        const config = try parseArgs(args);
        try std.testing.expect(config.json_output);
        try std.testing.expect(config.show_version or config.check);
    }
    try std.testing.expectError(error.UnsupportedJsonOutput, parseArgs(&.{ "zinc", "serve", "--json" }));
}

test "model-check failures require an explicit model selector" {
    try std.testing.expectEqual(diagnostic_report.Status.warn, modelInspectionFailureStatus(try parseArgs(&.{ "zinc", "--check" })));
    for ([_][]const [:0]const u8{
        &.{ "zinc", "--check", "-m", "/fixtures/unreadable.gguf" },
        &.{ "zinc", "--check", "--model-id", "qwen35-9b-q4k-m" },
    }) |args| {
        try std.testing.expectEqual(diagnostic_report.Status.fail, modelInspectionFailureStatus(try parseArgs(args)));
    }
}

test "chat opens one browser only on UI backends and respects no-browser" {
    const Fake = struct {
        var calls: usize = 0;
        var port: u16 = 0;
        fn open(value: u16) void {
            calls += 1;
            port = value;
        }
    };
    inline for (.{ capabilities_mod.Backend.vulkan, capabilities_mod.Backend.metal, capabilities_mod.Backend.rocm, capabilities_mod.Backend.cuda }) |backend| {
        Fake.calls = 0;
        maybeLaunchChatUi(.{ .command = .chat, .port = 9191 }, backend, Fake.open);
        try std.testing.expectEqual(@as(usize, if (backend != .cuda) 1 else 0), Fake.calls);
        if (Fake.calls != 0) try std.testing.expectEqual(@as(u16, 9191), Fake.port);
        Fake.calls = 0;
        maybeLaunchChatUi(.{ .command = .chat, .no_browser = true }, backend, Fake.open);
        maybeLaunchChatUi(.{ .command = .serve }, backend, Fake.open);
        maybeLaunchChatUi(.{}, backend, Fake.open);
        try std.testing.expectEqual(@as(usize, 0), Fake.calls);
    }
}
