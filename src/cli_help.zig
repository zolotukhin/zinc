//! Backend-specific CLI help, rendered without initializing a GPU.
//! @section CLI & Entrypoints
//! Renders the compiled backend's device selection, context defaults and serving
//! capabilities. Pure string generation keeps all four variants CPU-testable.
const std = @import("std");

/// `level_zero` is the native Intel bring-up (-Dbackend=level_zero): it runs
/// the CUDA-family orchestration and serves like CUDA (API only, one context
/// default) without ROCm's Qwen4 and Inkling support.
pub const Backend = enum { vulkan, metal, rocm, cuda, level_zero };

/// Keep short and full help on the same source text. The ROCm/CUDA orchestration
/// has different defaults and endpoints from the Vulkan/Metal server.
pub fn render(comptime backend: Backend, full: bool) []const u8 {
    const accelerator = comptime isAccelerator(backend);
    const identity = switch (backend) {
        .vulkan => "Vulkan (Linux)",
        .metal => "Metal (macOS; preview)",
        .rocm => "ROCm/HIP (Linux)",
        .cuda => "CUDA (Linux/WSL2; experimental)",
        .level_zero => "Level Zero (Linux, Intel; bring-up)",
    };
    const device_options = switch (backend) {
        .vulkan => "  -d, --device <id>        Vulkan device index (default: auto, prefers discrete GPU)\n",
        .metal => "  -d, --device <id>        Metal device index (default: 0)\n",
        .rocm => "  Device selection: set ROCR_VISIBLE_DEVICES before starting ZINC; --device is ignored.\n",
        .cuda => "  Device selection: set CUDA_VISIBLE_DEVICES before starting ZINC; --device is ignored.\n",
        .level_zero => "  Device selection: set ZE_AFFINITY_MASK before starting ZINC; --device is ignored.\n",
    };
    // Only ROCm runs Qwen4 and Inkling natively; those, Gemma 4 and Muse
    // Glimmer get the catalog's ROCm default context (main.zig
    // nativeDefaultContextFor). It is one slot's unless --parallel is given
    // (main.zig nativeServePlan), except Qwen4's eight and Glimmer's four; all
    // but Muse's are fitted to the card (fitDefaultContext before the load,
    // fitLoadedQwen4Slots after Qwen4's).
    // Vulkan sizes context to memory except Inkling's fixed default.
    const context_option = switch (backend) {
        .rocm =>
        \\  -c, --context <size>     Context tokens per slot (default: 2048; 0 = default)
        \\                           Managed Qwen4 defaults to 1048576 tokens, Muse
        \\                           Glimmer 1.5 to 524288, Qwen 3.5-3.8, Inkling and
        \\                           Gemma 4 to 262144;
        \\                           all lower it to fit the card, Qwen4 also to the
        \\                           system memory available
        \\                           (Gemma 4 31B with Q8 K/V: 253952 on a 32 GB card)
        \\
        ,
        .cuda, .level_zero => "  -c, --context <size>     Context tokens per slot (default: 2048; 0 also uses 2048)\n",
        .vulkan =>
        \\  -c, --context <size>     Context tokens (default: auto, sized to GPU memory; 0 = default)
        \\                           Inkling defaults to 4096 tokens
        \\
        ,
        .metal => "  -c, --context <size>     Context tokens (default: auto, sized to GPU memory; 0 = auto)\n",
    };
    const native_parallel_option = if (backend == .rocm)
        \\  --parallel <n>           Request slots (default: 4, or as many as fit); supported
        \\                           models batch decode
        \\                           Gemma MoE and Inkling use one slot; Qwen 3.5-3.8 and
        \\                           Gemma 4 31B use one past 131072 tokens unless given more,
        \\                           each then F32;
        \\                           Qwen4 uses 8 on a 32 GB card and one on a 16 GB card,
        \\                           or with -c 131072 and below; 2 to 8, each with the
        \\                           whole context, share GPU memory for 262144 tokens,
        \\                           and what conversations need past that takes system memory
        \\                           (98304 split evenly with ZINC_KV_CACHE=f32)
        \\                           Muse Glimmer 1.5 uses 4, which draft together and share
        \\                           the memory of a 16 GB card
        \\                           Single-slot MTP needs --parallel 1
        \\
    else
        \\  --parallel <n>           Request slots (default: 4); supported models batch decode
        \\                           Gemma MoE uses one slot; single-slot MTP needs --parallel 1
        \\
    ;
    const native_chat_option = if (backend == .rocm)
        "  chat                     Start the built-in browser chat (default port: 9090)\n"
    else
        "  chat                     Start the HTTP chat API on port 9090; no built-in browser UI\n";
    const serving_options = if (accelerator)
        native_parallel_option ++ native_chat_option ++ "\n"
    else
        \\  --parallel <n>           Requests in flight (default: 4); generation is serialized
        \\  chat                     Start the built-in browser chat (default port: 9090)
        \\
    ;
    const common =
        "ZINC — Zig INferenCe Engine for consumer GPUs and Apple Silicon\n" ++
        "Backend: " ++ identity ++ "\n\n" ++
        \\Usage:
        \\  zinc -m <model.gguf> --prompt "Hello"
        \\  zinc -m <model.gguf> [-p 8080]
        \\  zinc serve [-m <model.gguf> | --model-id <id>] [-p 8080]
        \\  zinc chat [-m <model.gguf> | --model-id <id>] [-p 9090]
        \\  zinc --model-id <id> [--prompt "Hello"]
        \\  zinc -hf <owner/model[:quant]> [--prompt "Hello"]
        \\  zinc --check [-m <model.gguf> | --model-id <id>]
        \\  zinc model <list|pull|use|active|rm> [args]
        \\  zinc upgrade [--check | --rollback | v<version>]
        \\
        \\Common options:
        \\  -m, --model <path>       GGUF model file to load
        \\  --model-id <id>          Managed model id from the local catalog/cache
        \\  -hf, --hf-repo <spec>    Hugging Face repo (owner/model[:quant]) to download and load
        \\  --prompt <text>          Run one prompt in CLI mode instead of starting the server
        \\  --chat                   Apply the model chat template to --prompt
        \\  --system-prompt <text>   Add an explicit system turn (requires --chat)
        \\  --raw                    Do not auto-apply chat templates to --prompt
        \\  -n, --max-tokens <n>     Max generated tokens in CLI mode (default: 256)
        \\                           ROCm/CUDA server: the limit of requests that set none
        \\                           (default: 256; a chat reply goes to its own end)
        \\
        ++ device_options ++ context_option ++
        \\
        \\Server options:
        \\  serve                    Start the HTTP API without opening a browser
        \\  --no-browser             Keep browser chat headless (HIP/Vulkan/Metal)
        \\  -p, --port <port>        Server port (default: 8080)
        \\
        ++ serving_options ++
        \\
        \\Model management:
        \\  model list [--all] [--json] List managed models (--json for machine-readable output)
        \\  model pull <id>          Download a supported managed model into the local cache
        \\  model use <id>           Set the active managed model for future runs
        \\  model active             Print the active managed model
        \\  model rm [-f] <id>       Remove a cached model (catalog or hf-- id)
        \\
        \\Upgrades (installations made by install.sh):
        \\  upgrade                  Install the latest stable release for this backend
        \\  upgrade v<version>       Install that release, for example v0.3.1
        \\  upgrade --check          Report whether a newer stable release exists
        \\  upgrade --rollback       Return to the release that was active before
        \\
        \\Diagnostics:
        \\  --check [--json]         Run system diagnostics and verify dependencies
        \\  --version [--json]       Show version and build metadata
        \\  -h, --help               Show the short help
        \\  --help-all               Show the full help
        \\
        ;
    const profiling_option = if (accelerator) "" else "  --profile                Runtime profiling (per-dispatch Vulkan; Metal phase summary)\n";
    const extended =
        \\Analysis and developer options:
        \\  --graph-report <path>    Write decode-graph analysis JSON report
        \\  --graph-dot <path>       Write decode-graph Graphviz DOT from GGUF metadata
        \\
    ++ profiling_option ++
        \\  --debug                  Enable verbose debug logging
        \\  --kv-quant <bits>        Reserved compatibility flag (0/2/3/4); no runtime effect
        \\
        \\Backend capabilities and KV configuration: https://zolotukhin.ai/zinc/docs/api/#backend-coverage
        \\
    ;
    return if (full) common ++ extended else common ++ "Use `--help-all` for analysis and compatibility flags.\n";
}

/// The CUDA-family backends share the native orchestration and its server.
pub fn isAccelerator(backend: Backend) bool {
    return backend == .rocm or backend == .cuda or backend == .level_zero;
}

test "help describes each backend without promising another backend's features" {
    inline for (.{ Backend.vulkan, Backend.metal, Backend.rocm, Backend.cuda, Backend.level_zero }) |backend| {
        inline for (.{ false, true }) |full| {
            const text = render(backend, full);
            const api_only = backend == .cuda or backend == .level_zero;
            if (!api_only) try std.testing.expect(std.mem.indexOf(u8, text, "Start the built-in browser chat") != null);
            if (isAccelerator(backend)) try std.testing.expect(std.mem.indexOf(u8, text, "MTP needs --parallel 1\n  chat") != null);
            if (isAccelerator(backend)) {
                try std.testing.expectEqual(api_only, std.mem.indexOf(u8, text, "no built-in browser UI") != null);
                try std.testing.expect(std.mem.indexOf(u8, text, "default: 2048") != null);
                try std.testing.expect(std.mem.indexOf(u8, text, "generation is serialized") == null);
                try std.testing.expect(std.mem.indexOf(u8, text, "--profile") == null);
                const selector = switch (backend) {
                    .rocm => "ROCR_VISIBLE_DEVICES",
                    .level_zero => "ZE_AFFINITY_MASK",
                    else => "CUDA_VISIBLE_DEVICES",
                };
                try std.testing.expect(std.mem.indexOf(u8, text, selector) != null);
            } else {
                try std.testing.expect(std.mem.indexOf(u8, text, "generation is serialized") != null);
                try std.testing.expect(std.mem.indexOf(u8, text, "Start the built-in browser chat") != null);
            }
            try std.testing.expectEqual(full, std.mem.indexOf(u8, text, "--kv-quant") != null);
            if (full) try std.testing.expect(std.mem.indexOf(u8, text, "no runtime effect") != null);
        }
    }
}

test "context and slot defaults match the models each backend runs" {
    const contains = struct {
        fn f(text: []const u8, needle: []const u8) bool {
            return std.mem.indexOf(u8, text, needle) != null;
        }
    }.f;
    const catalog = @import("model/catalog.zig");
    const qwen4 = catalog.find("qwen4-35b-a3b-q4k-m").?.*;
    const inkling = catalog.find("inkling-2-mini-q4-0").?.*;
    // The numbers in the help are the catalog's native defaults.
    try std.testing.expectEqual(@as(?u32, 1048576), catalog.nativeDefaultContext(qwen4, .rocm));
    try std.testing.expectEqual(@as(?u32, 524288), catalog.nativeDefaultContext(catalog.find("muse-glimmer-30b-q4k-m").?.*, .rocm));
    try std.testing.expectEqual(@as(?u32, 262144), catalog.nativeDefaultContext(inkling, .rocm));
    try std.testing.expectEqual(@as(u32, 4096), @import("model/inkling.zig").default_context_length);

    const rocm = render(.rocm, false);
    try std.testing.expect(contains(rocm, "Context tokens per slot (default: 2048; 0 = default)\n"));
    try std.testing.expect(contains(rocm, "Managed Qwen4 defaults to 1048576 tokens, Muse\n"));
    try std.testing.expect(contains(rocm, "Glimmer 1.5 to 524288, Qwen 3.5-3.8, Inkling and\n"));
    try std.testing.expect(contains(rocm, "all lower it to fit the card, Qwen4 also to the\n"));
    try std.testing.expectEqual(@as(?u32, 524288), catalog.rocm16GbContext(catalog.find("muse-glimmer-30b-q4k-m").?.*, "amd-rdna4-16gb", .rocm));
    try std.testing.expect(contains(rocm, "(Gemma 4 31B with Q8 K/V: 253952 on a 32 GB card)\n"));
    try std.testing.expectEqual(@as(?u32, 262144), catalog.nativeDefaultContext(catalog.find("gemma4-31b-q4k-m").?.*, .rocm));
    try std.testing.expectEqual(@as(?u32, 262144), catalog.nativeDefaultContext(catalog.find("gemma4-26b-a4b-q4k-m").?.*, .rocm));
    try std.testing.expect(contains(rocm, "Muse Glimmer 1.5 uses 4, which draft together and share\n"));
    try std.testing.expect(contains(rocm, "Request slots (default: 4, or as many as fit); supported\n"));
    try std.testing.expect(contains(rocm, "Gemma MoE and Inkling use one slot; Qwen 3.5-3.8 and\n"));
    try std.testing.expect(contains(rocm, "Gemma 4 31B use one past 131072 tokens unless given more,\n"));
    for ([_][]const u8{ "qwen35-9b-q4k-m", "qwen36-27b-q4k-m", "qwen38-27b-q4k-m" }) |id|
        try std.testing.expectEqual(@as(?u32, 262144), catalog.nativeDefaultContext(catalog.find(id).?.*, .rocm));
    // The help's numbers are each slot's context and the budgets they share.
    try std.testing.expectEqual(@as(u32, 262144), @import("compute/kv_storage.zig").qwen4_shared_slot_context);
    try std.testing.expectEqual(@as(u32, 262144), @import("compute/kv_storage.zig").qwen4_q8_slot_budget);
    try std.testing.expectEqual(@as(u32, 98304), @import("compute/kv_storage.zig").qwen4_f32_slot_budget);
    try std.testing.expect(contains(rocm, "Qwen4 uses 8 on a 32 GB card and one on a 16 GB card,\n"));
    try std.testing.expect(contains(rocm, "or with -c 131072 and below; 2 to 8, each with the\n"));
    try std.testing.expect(contains(rocm, "whole context, share GPU memory for 262144 tokens,\n"));
    try std.testing.expect(contains(rocm, "(98304 split evenly with ZINC_KV_CACHE=f32)\n"));
    try std.testing.expect(!contains(rocm, "0 also uses 2048"));

    // CUDA loads neither Qwen4 nor Inkling, so its fixed default holds.
    const cuda = render(.cuda, false);
    try std.testing.expect(contains(cuda, "(default: 2048; 0 also uses 2048)\n"));
    try std.testing.expect(!contains(cuda, "Qwen4") and !contains(cuda, "Inkling"));

    const vulkan = render(.vulkan, false);
    try std.testing.expect(contains(vulkan, "(default: auto, sized to GPU memory; 0 = default)\n"));
    try std.testing.expect(contains(vulkan, "Inkling defaults to 4096 tokens\n"));
    try std.testing.expect(!contains(vulkan, "Qwen4"));

    const metal = render(.metal, false);
    try std.testing.expect(contains(metal, "(default: auto, sized to GPU memory; 0 = auto)\n"));
    try std.testing.expect(!contains(metal, "Qwen4") and !contains(metal, "Inkling"));
}
