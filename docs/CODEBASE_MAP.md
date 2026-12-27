# Zinc codebase map

## Project Structure

```
src/
├── main.zig                     # CLI entry, arg parsing, server startup, chat subcommand
├── cli_help.zig                 # CPU-only backend-specific help and capability/default tests
├── diagnostic_report.zig        # Shared structured preflight results and JSON schema
├── bench_hot_decode.zig         # Hot decode microbenchmark binary
├── bench_support.zig            # Shared helpers for Metal benchmarks
├── regression_tests.zig         # Source-level regression guards
├── zig-struct-analyzer.zig      # Zig API/doc structure extraction helper
├── dump_struct_layouts.zig      # Public loader/forward memory layout tool
├── compute/
│   ├── forward.zig              # Vulkan inference engine — prefill + decode loop
│   ├── forward_metal.zig        # Metal inference engine — prefill + decode loop
│   ├── forward_cuda*.zig        # Shared CUDA/ROCm inference engines
│   ├── forward_zinc_rt.zig      # ZINC_RT inference engine
│   ├── dmmv.zig                 # DMMV dispatch (quantized matmul-vec)
│   ├── elementwise.zig          # Fused elementwise ops (RMS norm, SwiGLU, etc.)
│   ├── attention.zig            # Flash attention dispatch
│   ├── argmax.zig               # Argmax / sampling dispatch
│   ├── paged_rows.zig           # ROCm K/V whose memory is mapped as a conversation grows
│   ├── slot_pool.zig            # How Qwen4's request slots share that memory
│   └── graph.zig                # Decode graph builder and exporter
├── model/
│   ├── tokenizer.zig            # BPE tokenizer, chat templates, thinking toggle
│   ├── catalog.zig              # Managed model catalog with thinking_stable flag
│   ├── gguf.zig                 # GGUF file parser and tensor metadata
│   ├── loader.zig               # Model loader (Vulkan — mmap + DMA to VRAM)
│   ├── loader_metal.zig         # Model loader (Metal — zero-copy mmap)
│   ├── loader_cuda.zig          # Shared CUDA/ROCm model loader
│   ├── architecture.zig         # Architecture detection (Qwen, MoE, SSM, etc.)
│   ├── config.zig               # Model configuration from GGUF metadata
│   ├── gguf_split.zig           # Merge split GGUF parts while they download
│   ├── q4k_quantize.zig         # Q4_K encoder for the draft block's experts on 16 GB cards
│   ├── fitq.zig                 # FITQ weight files: header checks and exact decoding
│   ├── fitq_experts.zig         # FITQ routed experts for a Qwen4 GGUF on ROCm (ZINC_FITQ_EXPERTS)
│   └── managed.zig              # Managed model download, install, activation
├── server/
│   ├── routes.zig               # OpenAI-compatible API, streaming, stop detection
│   ├── request_pictures.zig     # Pictures of a chat request, from data URLs to prompt tokens
│   ├── loop_detect.zig          # Detects a generation loop that chat requests end on
│   ├── tool_format.zig          # Tool definitions and calls in the chat formats that support them
│   ├── channel_tools.zig        # Replies and tool calls of Muse Glimmer 1.5 and Inkling 2
│   ├── chat.html                # Built-in chat UI (embedded at compile time)
│   ├── http.zig                 # HTTP server and connection handling
│   ├── model_manager.zig        # Hot model switching and catalog view
│   ├── model_discovery.zig      # Minimal CUDA/ROCm loaded-model list serializer
│   ├── capabilities.zig         # Shared build, backend and client-capability discovery
│   ├── runtime.zig              # Backend runtime dispatch
│   ├── memory_usage.zig         # Device memory figures reported by the native server
│   └── session_reuse_policy.zig # Automatic chat session reuse policy
├── image/
│   ├── picture.zig              # Tells the formats apart and holds the decoded pixels
│   ├── png.zig                  # PNG decoder
│   ├── jpeg.zig                 # JPEG decoder, baseline and progressive
│   ├── webp.zig                 # WebP decoder, lossy and lossless
│   ├── gif.zig                  # GIF decoder
│   └── resize.zig               # Lanczos resize to what the model reads
├── vulkan/
│   ├── instance.zig             # Vulkan instance and device init
│   ├── pipeline.zig             # Compute pipeline and shader loading
│   ├── buffer.zig               # GPU buffer allocation and transfers
│   ├── command.zig              # Command buffer recording and submission
│   ├── gpu_detect.zig           # GPU vendor/capability detection
│   └── vk.zig                   # Vulkan C API bindings
├── metal/
│   ├── c.zig                    # Shared C shim import for Metal bindings
│   ├── device.zig               # Metal device init and capability query
│   ├── pipeline.zig             # MSL compute pipeline compilation
│   ├── buffer.zig               # Metal buffer management
│   ├── command.zig              # Command buffer and encoder
│   ├── shim.h                   # C header exposed to Zig
│   └── shim.m                   # Objective-C shim (Metal.framework bridge)
├── cuda/                        # Shared CUDA/ROCm orchestration and NVIDIA C shim/kernels
├── rocm/                        # HIP C shim and AMD kernels for the shared C ABI
├── zinc_rt/                     # Native GPU runtime, IR, rings, and ISA
├── gpu/
│   ├── interface.zig            # Compile-time Vulkan / Metal / ROCm / CUDA selection
│   ├── host_memory.zig          # System memory left, container limits included
│   ├── memory_plan.zig          # Cross-backend memory planning
│   ├── native_memory_estimate.zig # Metadata-only native context/slot preflight
│   ├── upload_plan.zig          # Bounded Vulkan staging windows and shared host tests
│   ├── process_lock.zig         # Cross-process GPU reservation lock
│   └── test_policy.zig          # Explicit opt-in for hardware unit tests
├── scheduler/
│   ├── request.zig              # Request/response scheduler types
│   ├── scheduler.zig            # Request scheduling
│   └── kv_cache.zig             # KV cache management
├── diagnostics.zig              # --check system diagnostics (Vulkan)
├── diagnostics_metal.zig        # --check system diagnostics (Metal)
├── shaders/
│   ├── *.comp                   # GLSL compute shaders (Vulkan/SPIR-V)
│   └── metal/*.metal            # MSL compute shaders (Apple Silicon)

benchmarks/
├── bandwidth.zig                # DMMV bandwidth utilization benchmark
├── dispatch.zig                 # Vulkan dispatch overhead benchmark
├── dispatch_overhead.c          # Vulkan dispatch overhead C helper
├── metal_inference.zig          # Metal inference benchmark + CPU-only CLI contract tests
└── metal_q8_shapes.zig          # Exact-shape Metal q8 benchmark suite

docs/                            # Technical documentation (published to site)
├── API.md                       # OpenAI-compatible API spec
├── APPLE_METAL_REFERENCE.md     # Metal/MSL kernel reference
├── APPLE_SILICON_METAL_ENABLEMENT.md # Metal port implementation notes
├── APPLE_SILICON_REFERENCE.md   # Apple Silicon M1–M5 reference
├── DEVELOPMENT.md               # Development guide (canonical dev reference)
├── GETTING_STARTED.md           # First run guide
├── AMD_GPU_REFERENCE.md         # RDNA3/RDNA4 hardware reference
├── HARDWARE_REQUIREMENTS.md     # GPU and host sizing guidance
├── RDNA4_TUNING.md              # RDNA4-specific optimizations
├── ROADMAP.md                   # Project roadmap
├── RUNNING_ZINC.md              # CLI usage and server mode
├── SPEC.md                      # Architecture overview
├── TURBOQUANT_SPEC.md           # TurboQuant KV cache compression spec
└── ZINC_RT_DESIGN.md            # ZINC's own GPU runtime — replaces Vulkan; design + milestone plan

site/                            # Astro website + docs frontend (zolotukhin.ai)
├── src/components/              # Shared Astro UI components
├── src/content/posts/           # Blog post markdown sources
├── src/layouts/                 # Page layouts
├── src/lib/                     # Search/docs/data loaders and tests
├── src/pages/                   # Site routes, docs, and API-ish endpoints
├── src/styles/                  # Global site styling
└── public/                      # Static assets served by Astro

tools/                           # API benchmarks, metadata inspectors, graph/report and release helpers
├── benchmark_api.mjs
├── inspect_qwen_meta.zig
├── print_test_summary.ts
└── render_graph_report.ts

tests/                           # TypeScript integration/smoke tests
├── chat_ui_*.test.ts            # Built-in chat UI behavior
├── managed_model_root.test.ts
├── mtp_ui_propagation.test.ts
├── source_hygiene.test.ts
├── test_openai_sdk.ts
├── test_qwen_smoke.ts
└── test_qwen_smoke.test.ts

assets/                          # Shared repo/media assets
research/                        # Notes on ZINC_RT experiments
scripts/                         # Deployment scripts
writing/                         # Blog guide and post template
```

## Code Navigation

The source changes frequently, so this section intentionally avoids line numbers,
buffer inventories, kernel counts, and tuning thresholds. Search for the named
types or functions before editing.

### Entrypoints and API

| Area                                        | Start here                                                |
| ------------------------------------------- | --------------------------------------------------------- |
| CLI, argument parsing, server startup       | `src/main.zig`                                            |
| HTTP transport and OpenAI-compatible routes | `src/server/http.zig`, `src/server/routes.zig`            |
| ROCm/CUDA HTTP serving                      | `src/main.zig`: `runCudaServe`, `handleServeConn`         |
| Backend selection and model switching       | `src/server/runtime.zig`, `src/server/model_manager*.zig` |
| Built-in chat UI                            | `src/server/chat.html`                                    |
| Tokenization and chat templates             | `src/model/tokenizer.zig`                                 |

ROCm deliberately reuses `cuda_*` module/type names behind its HIP C ABI.
`gpu.is_cuda` includes ROCm; `gpu.is_rocm` identifies the AMD implementation.
The Vulkan/Metal route/model-manager layer and native ROCm/CUDA transport have
[different HTTP capabilities](/zinc/docs/api/#backend-coverage).

### Models and inference

| Area                                | Start here                                                                                                             |
| ----------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| GGUF metadata and tensors           | `src/model/gguf.zig`, `src/model/config.zig`                                                                           |
| Architecture detection              | `src/model/architecture.zig`                                                                                           |
| Managed model catalog/cache         | `src/model/catalog.zig`, `src/model/managed.zig`                                                                       |
| Split GGUF downloads (merged)       | `src/model/gguf_split.zig`, called by `managed.zig`                                                                    |
| FITQ weight files (reader)          | `src/model/fitq.zig`; fixtures and their licence in `src/model/fixtures/fitq/`                                         |
| FITQ routed experts (ROCm Qwen4)    | `src/model/fitq_experts.zig` (device blobs), `fitq_*` kernels in `kernels.cu`, dispatch in `forward_cuda.zig`          |
| Qwen4 expert cache (ROCm, 16 GB)    | `ExpertPool` in `loader_cuda.zig`, `ExpertSlots` in `forward_cuda.zig`, `expert_cache_*` kernels in `kernels.cu`       |
| Vulkan model loading                | `src/model/loader.zig`                                                                                                 |
| Metal and native ROCm/CUDA loading  | `src/model/loader_metal.zig`, `src/model/loader_cuda.zig`                                                              |
| Vulkan inference                    | `src/compute/vulkan_inference.zig`, `src/compute/forward.zig`, `src/compute/forward_inkling_vulkan.zig`                |
| Metal inference                     | `src/compute/forward_metal.zig`                                                                                        |
| ROCm/CUDA inference                 | `src/compute/forward_cuda.zig`, `src/compute/forward_cuda_gemma.zig`, `src/compute/forward_inkling.zig` (ROCm Inkling) |
| Qwen4 (`qwen4exp`) metadata and PLE | `src/model/qwen4.zig`; the block drafter's file: `src/model/qwen4_drafter_file.zig`                                    |
| Qwen4 hyper-connections, PLE, QSA   | `src/compute/qwen4_cuda.zig` (state owned by `forward_cuda.zig`)                                                       |
| Qwen4 layers of 2-16 rows (ROCm)    | `qwen4_rows.cu` (2-4), `qwen4_wide_rows.cu` (5-8), `qwen4_many_rows.cu` (9-16); `rowsKernels` (`forward_cuda.zig`)     |
| The same, 32 processors or more     | `qwen4_resident_rows.cu` (2-16 rows, one block a processor); `residentRows` (`forward_cuda.zig`)                       |
| Attention of a Qwen4 pass (ROCm)    | `qwen4_attention_rows.cu` (1-16 rows in one launch, 8-bit cache); `attentionRowsDispatch` (`forward_cuda.zig`)         |
| Qwen4 block drafter (ROCm)          | `src/compute/qwen4_dflash.zig`, `qwen4_draft_count.zig`, `qwen4_dflash.cu`; `slotBlockCycle` (`forward_cuda.zig`)      |
| Muse Glimmer packed engine (ROCm)   | `src/compute/forward_glimmer.zig`, `glimmer_rows.zig`, `glimmer.cu`; [guide](ROCM_GLIMMER.md)                          |
| Glimmer block drafter and trees     | `src/compute/glimmer_drafter.zig`, `src/compute/draft_tree.zig`, `glimmer_draft_*` kernels in `glimmer.cu`             |
| Glimmer product loops (assembly)    | `tools/glimmer_loops.py` writes `src/shaders/cuda/glimmer_loops.cu`                                                    |
| What a slot of Glimmer holds        | `src/compute/held_text.zig` (prefix reuse), `src/compute/glimmer_texts.zig` (texts that take turns, ring copies)       |
| Early launches of a Glimmer pass    | `src/compute/launch_chain.zig`; `Launcher` in `forward_glimmer.zig`, `take_turn` and `feed_forward` in `glimmer.cu`    |
| Glimmer weights in system memory    | `src/compute/glimmer_memory.zig`; `rocm_fill` in `src/rocm/rocm_direct.h`, `rocm_open_small` in `rocm_shim.c`          |
| Glimmer's picture encoder (ROCm)    | `src/compute/glimmer_vision.zig`, `src/shaders/cuda/glimmer_vision.cu`                                                 |
| Qwen4's picture encoder (ROCm)      | `src/compute/qwen4_vision.zig`, `src/shaders/cuda/qwen4_vision.cu`                                                     |
| Pictures in requests and prompts    | `src/server/request_pictures.zig` (one entry a model), `src/compute/prompt_pictures.zig`, `src/image/`                 |
| Pictures in a Qwen4 prompt (ROCm)   | `src/compute/qwen4_pictures.zig` (rows, tables), `picture_positions.zig` (three positions a token)                     |
| ZINC_RT inference                   | `src/compute/forward_zinc_rt.zig`, `src/zinc_rt/`                                                                      |

The conceptual request path is: tokenize → load/activate model → prefill prompt →
decode tokens → sample → detokenize/stream. Architecture-specific attention, SSM,
dense FFN, and MoE branches live in the active backend's forward implementation.

### GPU operations

| Area                                    | Start here                                                                           |
| --------------------------------------- | ------------------------------------------------------------------------------------ |
| Compute graph                           | `src/compute/graph.zig`                                                              |
| Quantized matrix-vector dispatch        | `src/compute/dmmv.zig`                                                               |
| Attention, elementwise ops, sampling    | `src/compute/attention.zig`, `src/compute/elementwise.zig`, `src/compute/argmax.zig` |
| Vulkan infrastructure                   | `src/vulkan/`, `src/shaders/*.comp`                                                  |
| Metal infrastructure                    | `src/metal/`, `src/shaders/metal/*.metal`                                            |
| Shared ROCm/CUDA infrastructure         | `src/cuda/`                                                                          |
| ROCm C ABI and execution errors         | `src/rocm/rocm_shim.c`, `src/rocm/rocm_lt_*.h`, `src/cuda/command.zig`               |
| ROCm decode launches on their own queue | `src/rocm/rocm_direct.h`                                                             |
| ROCm kernels compiled ahead of time     | `tools/rocm_kernels.c`, `src/rocm/rocm_compile.h`, `src/compute/cuda_kernels.zig`    |
| Level Zero (Intel) C ABI and kernels    | `src/level_zero/level_zero_shim.c`, `tools/level_zero_kernels.zig`                   |
| Qwen chunked prefill and prompt reuse   | `src/compute/forward_cuda.zig`                                                       |
| ROCm Qwen KV storage accounting         | `src/compute/kv_storage.zig`                                                         |
| Prompts kept when they lose the cache   | `src/compute/prompt_store.zig`, `src/compute/prompt_memory.zig`                      |
| KL divergence vs reference logits       | `src/compute/kl_eval.zig` (`ZINC_KL_BASE`, native CUDA/ROCm CLI)                     |
| Teacher-forced reply scoring            | `src/compute/teacher_force.zig` (`ZINC_TF_SCORE`), `tools/teacher_force.py`          |
| CUDA/ROCm scheduler and slot lifecycle  | `src/server/cuda_serve.zig`                                                          |
| Overlapped multi-slot decode passes     | `src/server/slot_pipeline.zig` (`ZINC_SLOT_PIPELINE`)                                |
| Which free slot a prompt goes to        | `src/server/slot_choice.zig`                                                         |
| Prompts and replies taking turns        | `src/server/prompt_turns.zig` (`ZINC_PROMPT_TURN_MS`)                                |
| Per-slot request samplers               | `src/server/slot_samplers.zig` (`ZINC_SLOT_SAMPLING`)                                |
| Slots' recurrent state by position      | `src/compute/slot_rings.zig` (`ZINC_SLOT_RINGS`)                                     |
| Memory the slots' conversations share   | `src/compute/slot_pool.zig` (`ZINC_KV_DEVICE_TOKENS`)                                |
| Backend abstraction and memory planning | `src/gpu/`                                                                           |

### Tests and performance tooling

| Area                                                              | Start here                                                                            |
| ----------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| Zig regression tests                                              | `src/regression_tests.zig`                                                            |
| Integration and API tests                                         | `tests/`                                                                              |
| Microbenchmarks                                                   | `benchmarks/`, `src/bench_hot_decode.zig`                                             |
| Benchmark suite for every backend                                 | `tools/performance_suite.mjs`                                                         |
| Published ROCm rows with drafting off and on                      | `tools/benchmark_matched_mtp.py`, `tools/merge_matched_mtp.mjs`                       |
| Benchmark charts in the README                                    | `tools/render_benchmark_svg.mjs`                                                      |
| ROCm attention CPU/GPU reference checks                           | `tools/validate_rocm_attention.c`                                                     |
| Qwen4 B-token matvecs against main and the one-token kernels      | `tools/validate_rocm_btok_rows.c`                                                     |
| Qwen4 8-row persistent multi4 and out projection against main     | `tools/validate_rocm_btok8_persistent.c`                                              |
| Qwen4 2-7-row persistent multi4 and out projection against main   | `tools/validate_rocm_btok_persistent_rows.c`                                          |
| Qwen4 verify launch folds against main's launches                 | `tools/validate_rocm_verify_folds.c`                                                  |
| Qwen4 verify scan replaying a rejection, against main's rollback  | `tools/validate_rocm_ssm_replay.c`                                                    |
| Qwen4 slot rows with the state in rings, against decode's step    | `tools/validate_rocm_ssm_slot_rows.c`                                                 |
| Inkling attention that reads keys once for 24 queries, vs before  | `tools/validate_rocm_inkling_attention.c`                                             |
| Inkling's 4-bit products and convolution for prompts              | `tools/validate_rocm_inkling_prompt.c`                                                |
| Inkling attention of whole prompt chunks, against doubles         | `tools/validate_rocm_inkling_chunk_attention.c`                                       |
| ROCm launches on the shim's own queue against a CPU model         | `tools/validate_rocm_direct.c`                                                        |
| ROCm memory mapped where other memory was, against the CPU        | `tools/validate_rocm_remap.c`                                                         |
| Qwen4 Q8 KV kernels against their F32 twins                       | `tools/validate_rocm_q8kv_twins.c`                                                    |
| ROCm DPP warp sums against main, kernel by kernel                 | `tools/validate_rocm_warp_dpp.c`                                                      |
| ROCm packed matrix CPU/GPU and verifier row checks                | `tools/validate_rocm_q8_matvec.c`                                                     |
| Qwen4 MoE verify kernels against decode's, bit for bit            | `tools/validate_rocm_moe_grouped.c`                                                   |
| Qwen4 QSA selection, single and split, vs a reference and the CPU | `tools/validate_rocm_qsa_select.c`                                                    |
| Qwen4 K/V split over device and system memory, vs device memory   | `tools/validate_rocm_qsa_far.c`                                                       |
| Qwen4 QSA selection without stored scores, vs the kernels above   | `tools/validate_rocm_qsa_top.c`                                                       |
| Qwen4 QSA indexer beside the projections against the order before | `tools/validate_rocm_qsa_early.c`                                                     |
| The LM head's 2-bit and 4-bit copies against the full head        | `tools/validate_rocm_lm_head.c`                                                       |
| Qwen4 layers of 2-8 rows against the plain launches in order      | `tools/validate_rocm_qwen4_rows.c`                                                    |
| Qwen4 layers of 9-16 rows against the plain launches in halves    | `tools/validate_rocm_qwen4_many_rows.c`                                               |
| Qwen4 hc up/mix kernels against a reference, decode and verify    | `tools/validate_rocm_hc_up_mix.c`                                                     |
| Qwen4 prefill GEMM table: survey and generator                    | `tools/rocm_lt_gemm_survey.cpp`, `tools/rocm_lt_gemm_table.py`                        |
| Qwen4 prefill GEMM table at every token count, vs hipBLAS         | `tools/validate_rocm_lt_gemm.c`                                                       |
| hipBLASLt declarations against the real header, at compile time   | `tools/check_rocm_lt_abi.cpp`                                                         |
| Exact-prefix cache parity                                         | `tools/validate_rocm_prompt_cache.mjs`                                                |
| Qwen4 expert cache tables and copies against a CPU model          | `tools/validate_rocm_expert_cache.c`                                                  |
| Qwen4 request slots against one request, bit for bit              | `tools/validate_rocm_qwen4_slots.mjs`                                                 |
| Model-specific projection pipeline selection                      | `src/compute/projection_specializations.zig`, `src/compute/dmmv.zig`                  |
| Bounded Vulkan model uploads and byte-copy planning               | `src/model/loader.zig`, `src/vulkan/buffer.zig`, `src/gpu/upload_plan.zig`            |
| CPU upload-copy fault injection                                   | `tools/vulkan_upload_copy_contract.zig`, `tools/upload_copy_contract.test.ts`         |
| OpenCode setup, bounded tool hook, verified rounds                | `tools/setup_opencode.mjs`                                                            |
| CPU OpenCode protocol and lifecycle                               | `tools/validate_opencode_harness.mjs`                                                 |
| OpenCode preview CLI regressions                                  | `tools/setup_opencode_preview.test.ts`                                                |
| Hermes Agent project setup and tool protocol                      | `tools/setup_hermes.mjs`, `tools/setup_hermes.test.ts`                                |
| Pi project profile and tool protocol                              | `tools/setup_pi.mjs`, `tools/setup_pi.test.ts`                                        |
| Setup helpers compiled to native programs                         | `bun run compile:setup`, `tools/compiled_setup.test.ts`                               |
| Binary release policy, packaging, GPU certification and promotion | `config/release/targets.json`, `tools/release*.py`, `docs/RELEASING.md`               |
| Verified installation and rollback                                | `scripts/install.sh`, `tools/release_test.py`                                         |
| Restricted Intel SSH qualification transport                      | `tools/release_ssh.py`, `docs/RELEASE_SSH_WORKER.md`                                  |
| Intel Arc GPU performance and memory measurements                 | `tools/benchmark_intel.py`, `tools/benchmark_metrics.py`, `docs/INTEL_PERFORMANCE.md` |

Treat implementation source and command `--help` output as authoritative for
current environment flags, thresholds, supported formats, and benchmark cases.
Update this map only when ownership or major entrypoints move.
