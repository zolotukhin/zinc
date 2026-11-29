<p align="center">
  <img src="assets/zinc_trademark_new.png" alt="ZINC" width="240">
</p>

# ZINC

Run GGUF language models on your own GPU. ZINC gives you a command line
and an OpenAI-compatible API in one native binary. Linux HIP and Vulkan builds
and the Metal preview also include browser chat.

[![Tests](https://github.com/zolotukhin/zinc/actions/workflows/test.yml/badge.svg)](https://github.com/zolotukhin/zinc/actions/workflows/test.yml)
[![Zig 0.17.1](https://img.shields.io/badge/Zig-0.17.1-F7A41D?logo=zig&logoColor=white)](.zig-version)
[![MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

[Try Inkling 2 Mini](#inkling-2-mini-on-amd-rdna4) ·
[Install stable ZINC](https://zolotukhin.ai/zinc/docs/getting-started/) ·
[Documentation](https://zolotukhin.ai/zinc/docs/) ·
[Benchmarks](https://zolotukhin.ai/zinc/benchmarks/) ·
[Discord](https://discord.gg/QRUgWH2aGV)

## Use it your way

### Inkling 2 Mini on AMD RDNA4

Start with **Inkling 2 Mini Q4_0** on the Radeon RX 9070 XT or Radeon AI PRO
R9700. Both cards were tested at 4,096 tokens on ROCm and Vulkan. ROCm had
higher decode throughput on both cards. [AMD benchmarks and setup](https://zolotukhin.ai/blog/2026-11-26-inkling-2-mini-amd-rx-9070-xt-radeon-ai-pro-r9700-benchmarks/).

Install [ZINC v0.1.3 for Linux](#install-stable-linux) and pull the managed checkpoint.

```bash
zinc model pull inkling-2-mini-q4-0
```

**Browser chat** starts the UI and local API together. Open `http://127.0.0.1:9090/`.

```bash
zinc chat --model-id inkling-2-mini-q4-0 --context 4096 --parallel 1
```

**One prompt** from the terminal.

```bash
zinc --model-id inkling-2-mini-q4-0 --context 4096 \
  --chat --prompt "Explain a ring buffer." -n 256
```

**An existing app** can connect to `http://127.0.0.1:9090/v1` while the chat
server is running. [API guide](https://zolotukhin.ai/zinc/docs/api/).

[Vulkan and optional ROCm DSpark setup](docs/RUNNING_ZINC.md#inkling-2-mini-on-amd-rdna4).

Development ROCm builds can serve **Qwen 3.8 27B** and **Muse Glimmer 30B**
on the 16 GB RX 9070 XT with a 2,048-token context and one request slot.
[RX 9070 XT setup](docs/ROCM.md#larger-models-on-the-rx-9070-xt)

## Install stable Linux

For published archives, runtime requirements and verified installation/rollback,
see [binary releases](https://zolotukhin.ai/zinc/docs/getting-started/) and
[GitHub Releases](https://github.com/zolotukhin/zinc/releases).
[Linux 0.1.3](https://github.com/zolotukhin/zinc/releases/tag/v0.1.3)
is available for HIP/ROCm on AMD and Vulkan on Intel or as an AMD alternative.
The exact published binaries pass all three GPU profiles and public installation checks; see the
[release validation](https://github.com/zolotukhin/zinc/releases/download/v0.1.3/validation.json).
For AMD RDNA, use HIP/ROCm as the default path. Install the published Linux
release without a source checkout:

```bash
curl -fL https://github.com/zolotukhin/zinc/releases/download/v0.1.3/install.sh -o install.sh
```

Inspect the downloaded script, then install and add the command to PATH:

```bash
ZINC_VERSION=v0.1.3 ZINC_BACKEND=rocm bash install.sh
export PATH="$HOME/.local/bin:$PATH"
```

Install your GPU driver/runtime first. The installer keeps the executable and
its matching runtime assets together. HIP/ROCm needs its matching libraries
and runtime-compilation headers; see the [HIP setup guide](docs/ROCM.md).
No Zig compiler, Git or Python is needed. For Apple Silicon previews, experimental CUDA, or
unreleased changes, see [building from source](#build-and-contribute).

Then check your GPU, download a model, and start the API:

```bash
zinc --check
zinc model pull inkling-2-mini-q4-0
zinc serve --model-id inkling-2-mini-q4-0 -c 4096 --parallel 1
```

For a smaller checkpoint, try Qwen 3.5 9B. Check the
[memory requirements](https://zolotukhin.ai/zinc/docs/hardware-requirements/)
before downloading, or run `zinc model list` to browse the catalog.
You can also load an existing file with `-m /path/to/model.gguf`.

## Choose your GPU path

| Hardware                   | Backend                    | Setup                                                                           |
| -------------------------- | -------------------------- | ------------------------------------------------------------------------------- |
| AMD Radeon RDNA3 / RDNA4   | **HIP / ROCm · preferred** | [HIP setup; R9700 (`gfx1201`) qualified](https://zolotukhin.ai/zinc/docs/rocm/) |
| AMD Radeon                 | Vulkan · alternative       | [Linux Vulkan setup](https://zolotukhin.ai/zinc/docs/getting-started/)          |
| Apple Silicon              | Metal · preview            | [macOS](https://zolotukhin.ai/zinc/docs/getting-started/#macos-apple-silicon)   |
| Intel Arc Xe2 / Battlemage | Vulkan                     | [Intel guide](https://zolotukhin.ai/zinc/docs/intel-gpu-reference/)             |
| NVIDIA RTX                 | CUDA · experimental        | [Requirements](https://zolotukhin.ai/zinc/docs/hardware-requirements/)          |

Each binary contains one backend; there is no runtime switch or automatic
fallback between HIP/ROCm and Vulkan. Other RDNA cards need their own runtime,
model and memory checks. On Intel, or when choosing AMD Vulkan, install explicitly:

```bash
ZINC_VERSION=v0.1.3 ZINC_BACKEND=vulkan bash install.sh
zinc --check
```

Model coverage and performance vary by backend. The
[hardware guide](https://zolotukhin.ai/zinc/docs/hardware-requirements/) lists
validated cards, operating systems, drivers, and current limitations.

## Connect harnesses

The [agent and app workflow](https://zolotukhin.ai/zinc/docs/running-zinc/) covers
server startup, model discovery, context sizing, and client checks.

Connect **OpenClaw** with the [dedicated setup helper](tools/setup_openclaw.mjs):

```bash
npm install --global openclaw@2026.11.1
curl -fL https://zolotukhin.ai/zinc/harnesses/setup-openclaw.mjs -o setup-openclaw.mjs
node setup-openclaw.mjs setup --project ../my-project
node setup-openclaw.mjs check --project ../my-project
node setup-openclaw.mjs run --project ../my-project -- "Fix the failing tests and run them."
```

Use Node 24.16+ in the 24.x line, or Node 26.1+, and start ZINC first. The
[OpenClaw guide](https://zolotukhin.ai/zinc/docs/openclaw/) covers server contexts,
isolated task state, endpoint discovery, and independent verification.

Connect **OpenCode** to a running ZINC server with the
[setup script](tools/setup_opencode.mjs). It creates a portable config, checks
chat and streaming tool calls, and runs headless tasks:

```bash
bun add --global --trust @opencode/cli@2.2.6
curl -fL https://zolotukhin.ai/zinc/harnesses/setup-opencode.mjs -o setup-opencode.mjs
bun setup-opencode.mjs --project ../my-project --model qwen35-9b-q4k-m \
  --context auto --output 2048 --steps 16
bun setup-opencode.mjs check --project ../my-project
bun setup-opencode.mjs run --project ../my-project --auto \
  --verify 'bun test' -- "Fix the failing tests and run them."
```

Start Qwen 3.5 9B with `-c 16384 --parallel 1` for this example. Setup-only
`--context auto` discovers the running server's capacity; it does not allocate
more GPU memory. The [Intel model matrix](docs/INTEL_OPENCODE_VALIDATION.md)
records each model's tested context, task outcomes and limits. Replace `bun test`
with the project's acceptance command. Failed checks feed real diagnostics
back into short editing rounds; a failed check cannot produce a successful
harness exit. The config uses localhost; custom endpoints
and API keys come from environment variables at runtime.
[Setup, worktrees, and task evaluation](https://zolotukhin.ai/zinc/docs/opencode/) ·
[Download the standalone script](https://zolotukhin.ai/zinc/harnesses/setup-opencode.mjs)

The [end-to-end report](docs/OPENCODE_E2E_REPORT.md) records real repository
trials, review findings, and incomplete deliveries. The
[technical write-up](https://zolotukhin.ai/blog/2026-10-26-from-fast-tokens-to-a-verified-coding-task-on-rdna4/)
explains the failures, fixes, and reviewed feature result.

Connect **Hermes Agent** to a running ZINC server with at least 64,000 tokens
per slot. Install Hermes first, then configure and start a project session.

```bash
curl -fL https://zolotukhin.ai/zinc/harnesses/setup-hermes.mjs -o setup-hermes.mjs
node setup-hermes.mjs setup --project ../my-project
node setup-hermes.mjs check --project ../my-project
node setup-hermes.mjs run --project ../my-project
```

See the [Hermes Agent guide](docs/HERMES.md) for the upstream installer, a 64K
ROCm server example, and the streamed tool-call test.

Qwen 3.8 27B supports a **262,144-token** window. Its separate ROCm repository
trials use 32K context; the [native-context guide](docs/ROCM_NATIVE_CONTEXT.md)
explains the opt-in Q8 cache, precision choices and larger-context validation
on a 32GB ROCm card. Match the harness context to the server when changing it.

## Inspect the performance

Compare prompt processing and token generation on one **Radeon AI PRO R9700**,
with **ROCm on both engines**. Orange is ZINC; blue is llama.cpp. Speeds are
tokens per second, and each badge shows ZINC speed divided by llama.cpp speed.

<a href="https://zolotukhin.ai/zinc/benchmarks/#rdna-rocm">
  <picture>
    <source media="(max-width: 767px) and (prefers-color-scheme: dark)" srcset="assets/rocm-r9700-benchmark-mobile-dark.svg">
    <source media="(max-width: 767px)" srcset="assets/rocm-r9700-benchmark-mobile.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/rocm-r9700-benchmark-dark.svg">
    <img src="assets/rocm-r9700-benchmark.svg" alt="Six models on Radeon AI PRO R9700 with ROCm and MTP off for both engines. Paired bars show ZINC and llama.cpp tokens per second for prompt processing and generation. Per-model dates and builds are included." width="100%">
  </picture>
</a>

Speculative decoding is **off for both engines** in this chart. The
[benchmark dashboard](https://zolotukhin.ai/zinc/benchmarks/) includes every
workload, GPU, sample spread, build revision, and the speculative-decoding
on/off measurements. Each row shows both engines' MTP settings. Different or
unrecorded settings and correctness cautions are excluded from ratios. It also
retains incomplete results and cases where llama.cpp is ahead.

New campaigns [refresh and verify the latest llama.cpp](docs/BENCHMARKING.md#latest-llamacpp-and-matched-mtp-pairs)
and measure **on/on and off/off**; older measurements retain their original
build revisions and dates.

The chart uses the same GGUF files, prompt tokens, reusable servers, warmups,
and repeat counts for both engines. Dates and builds vary by model and are
shown in the graphic. Regenerate all four variants from
[`zinc-performance.json`](site/src/data/zinc-performance.json) with
`bun tools/render_benchmark_svg.mjs --readme`.
[Reproduce the suite](docs/BENCHMARKING.md), or read the
[matched 27B MTP comparison](docs/MATCHED_MTP_LLAMA_CPP.md) against current
llama.cpp, including the output controls that still need investigation.
The [fresh Gemma MoE measurements](docs/ROCM_GEMMA_MOE_PREFILL.md#fresh-r9700-measurements)
include the partial-tile fix, full reference checks, and restored batched prefill.
The [fresh Vulkan Gemma measurements](docs/VULKAN_GEMMA_SLIDING_WINDOW.md#fresh-vulkan-measurements)
cover both Gemmas on AMD and Intel, with full reference/recovery checks and
matched MTP-off server comparisons against the latest pre-campaign llama.cpp.
The earlier [Zig 0.17 MTP optimization study](docs/ROCM_MTP_0_17.md) records a
separate comparison between two ZINC builds.

## Build and contribute

Source builds use the pinned **Zig 0.17.1** compiler, downloaded and verified by
`scripts/zig.sh` when needed. Install the [build prerequisites](https://zolotukhin.ai/zinc/docs/getting-started/#install-dependencies)
for your backend, plus Git and Python 3 for the initial compiler download:

```bash
git clone https://github.com/zolotukhin/zinc.git
cd zinc
./scripts/zig.sh build -Doptimize=ReleaseFast
./zig-out/bin/zinc --check
```

The source build writes `zig-out/bin/zinc` and runtime assets under
`zig-out/share/zinc/`. Run that output directly, or add `"$PWD/zig-out/bin"`
to PATH to use the `zinc` commands above. Linux source builds default to Vulkan;
macOS defaults to Metal. See the [ROCm guide](docs/ROCM.md#build-from-source)
for an explicit HIP build.

JavaScript tooling requires **Bun 1.4.4 or newer**, pinned in [`.bun-version`](.bun-version).
Use `bun run format` to format changed files with `bun fmt`.

```bash
./scripts/zig.sh build test
```

[Development guide](docs/DEVELOPMENT.md) ·
[Contributing](CONTRIBUTING.md) ·
[Zig 0.17 migration](docs/ZIG_0_17_MIGRATION.md) ·
[Performance follow-up](docs/ZIG_0_17_BPE.md)
