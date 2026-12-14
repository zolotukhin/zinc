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

[Try Qwen4 35B-A3B](#qwen4-35b-a3b-on-amd-rdna4) ·
[Install stable ZINC](https://zolotukhin.ai/zinc/docs/getting-started/) ·
[Documentation](https://zolotukhin.ai/zinc/docs/) ·
[Benchmarks](https://zolotukhin.ai/zinc/benchmarks/) ·
[Discord](https://discord.gg/QRUgWH2aGV)

## Use it your way

### Qwen4 35B-A3B on AMD RDNA4

**Qwen4 35B-A3B** is ZINC's main model. On the 32 GB Radeon AI PRO R9700 with
HIP/ROCm it serves a 262,144-token (256K) context, and its own MTP block drafts tokens for
speculative decoding by default without changing the greedy output. In
256-token greedy CLI runs on 2026-12-10, it decoded 205 tok/s on a coding
prompt and 174 tok/s on an explanation, against 115 tok/s with MTP off, with
identical text. In the matched server benchmark on 2026-12-12, ZINC 0.3.0
decoded 121–122 tok/s with drafting off to 70–71 for llama.cpp's HIP build,
and 171–198 tok/s with each engine's MTP head drafting 3 tokens to llama.cpp's
116–129. Drafting left ZINC's text unchanged on all four prompts; it changed
llama.cpp's, so the [benchmarks](https://zolotukhin.ai/zinc/benchmarks/#rdna-rocm)
give those drafting-on rows no ratio.

Qwen4 runs on the [ZINC 0.4.0 ROCm archive](#install-stable-linux) and on
source builds with `-Dbackend=rocm`. The managed download is 34.9 GB: three
upstream parts merged into one GGUF as they arrive, plus the 2 GB MTP block.

```bash
zinc model pull qwen4-35b-a3b-q4k-m
zinc chat --model-id qwen4-35b-a3b-q4k-m --parallel 1
```

Browser chat and the API at `http://127.0.0.1:9090/v1` start together. Use
`zinc serve` instead of `zinc chat` for the API alone.
[Memory, context and MTP details](docs/ROCM.md#qwen4-35b-a3b).

### Inkling 2 Mini on AMD RDNA4

On the 16 GB Radeon RX 9070 XT, start
with **Inkling 2 Mini Q4_0**. It was tested on the RX 9070 XT and the Radeon AI
PRO R9700 at 4,096 tokens on ROCm and Vulkan. ROCm had higher decode throughput
on both cards. [AMD benchmarks and setup](https://zolotukhin.ai/blog/2026-11-26-inkling-2-mini-amd-rx-9070-xt-radeon-ai-pro-r9700-benchmarks/).

Install [ZINC v0.4.0 for Linux](#install-stable-linux) and pull the managed checkpoint.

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
  --chat --prompt "Explain a ring buffer." -n 512
```

**An existing app** can connect to `http://127.0.0.1:9090/v1` while the chat
server is running. [API guide](https://zolotukhin.ai/zinc/docs/api/).

[ROCm setup and the optional DSpark drafter](docs/RUNNING_ZINC.md#inkling-2-mini-on-amd-rdna4).

ZINC for ROCm can also serve **Qwen 3.8 27B** and **Muse Glimmer 30B**
on the 16 GB RX 9070 XT with a 2,048-token context and one request slot.
[RX 9070 XT setup](docs/ROCM.md#larger-models-on-the-rx-9070-xt)

## Install stable Linux

Setting up through a terminal agent? Use the [headless install and verification steps](https://zolotukhin.ai/zinc/docs/getting-started/#install-with-a-terminal-agent).

For published archives, runtime requirements and verified installation/rollback,
see [binary releases](https://zolotukhin.ai/zinc/docs/getting-started/) and
[GitHub Releases](https://github.com/zolotukhin/zinc/releases).
[Linux 0.4.0](https://github.com/zolotukhin/zinc/releases/tag/v0.4.0)
is available for HIP/ROCm on AMD and for Vulkan. The HIP binary passed its
R9700 profile on ROCm 10.2.0, the Vulkan binary passed its Intel Arc Pro B70
profile on Mesa, and both passed a clean install from the published release.
The qualified model rows are Qwen 3.5 9B, 3.6 27B and 3.8 27B at 4,096 tokens;
Qwen4 35B-A3B is validated on `main`, outside the release rows.
[Release validation](https://github.com/zolotukhin/zinc/releases/download/v0.4.0/validation.json).
For AMD RDNA, use HIP/ROCm. Install the published Linux release without a
source checkout:

```bash
curl -fL https://github.com/zolotukhin/zinc/releases/download/v0.4.0/install.sh -o install.sh
```

Inspect the downloaded script, then install and add the command to PATH:

```bash
ZINC_VERSION=v0.4.0 ZINC_BACKEND=rocm bash install.sh
export PATH="$HOME/.local/bin:$PATH"
```

Install your GPU driver/runtime first. The installer keeps the executable and
its matching runtime assets together. HIP/ROCm needs its matching libraries
and runtime-compilation headers; see the [HIP setup guide](docs/ROCM.md).
No Zig compiler, Git or Python is needed. From 0.4.0, releases update in
place with `zinc upgrade` and undo it with `zinc upgrade --rollback`
([upgrade and rollback](docs/GETTING_STARTED.md#upgrade-or-roll-back)).
For Apple Silicon previews, experimental CUDA, or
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

| Hardware                   | Backend             | Setup                                                                           |
| -------------------------- | ------------------- | ------------------------------------------------------------------------------- |
| AMD Radeon RDNA3 / RDNA4   | **HIP / ROCm**      | [HIP setup; R9700 (`gfx1201`) qualified](https://zolotukhin.ai/zinc/docs/rocm/) |
| Apple Silicon              | Metal · preview     | [macOS](https://zolotukhin.ai/zinc/docs/getting-started/#macos-apple-silicon)   |
| Intel Arc Xe2 / Battlemage | Vulkan              | [Intel setup](https://zolotukhin.ai/zinc/docs/getting-started/#install-zinc)    |
| NVIDIA RTX                 | CUDA · experimental | [Requirements](https://zolotukhin.ai/zinc/docs/hardware-requirements/)          |

Each binary contains one backend; there is no runtime switch or automatic
fallback between HIP/ROCm and Vulkan. Catalog models are tested on 16 GB and
32 GB RDNA4 cards such as the RX 9070 XT and R9700. On RDNA3 and smaller cards
`zinc model list` is empty: use `zinc model list --all` and check fit with
`zinc --check` before downloading. On Intel, install the Vulkan archive
explicitly; 0.4.0's was qualified on the Intel Arc Pro B70. On AMD, the same
archive is the legacy Vulkan path:

```bash
ZINC_VERSION=v0.4.0 ZINC_BACKEND=vulkan bash install.sh
zinc --check
```

Model coverage and performance vary by backend. The
[hardware guide](https://zolotukhin.ai/zinc/docs/hardware-requirements/) lists
validated cards, operating systems, drivers, and current limitations.

## Connect harnesses

- [Configure OpenClaw](https://zolotukhin.ai/zinc/docs/openclaw/)
- [Configure OpenCode](https://zolotukhin.ai/zinc/docs/opencode/)
- [Configure Hermes Agent](https://zolotukhin.ai/zinc/docs/hermes/)
- [Configure Pi](https://zolotukhin.ai/zinc/docs/pi/)

## Inspect the performance

Compare prompt processing and token generation on one **Radeon AI PRO R9700**,
with **ROCm on both engines**. Orange is ZINC; blue is llama.cpp. Speeds are
tokens per second, and each badge shows ZINC speed divided by llama.cpp speed.

<a href="https://zolotukhin.ai/zinc/benchmarks/#rdna-rocm">
  <picture>
    <source media="(max-width: 767px) and (prefers-color-scheme: dark)" srcset="assets/rocm-r9700-benchmark-mobile-dark.svg">
    <source media="(max-width: 767px)" srcset="assets/rocm-r9700-benchmark-mobile.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/rocm-r9700-benchmark-dark.svg">
    <img src="assets/rocm-r9700-benchmark.svg" alt="Qwen4 35B-A3B and the other active models on Radeon AI PRO R9700 with ROCm and drafting off. Paired bars show ZINC and llama.cpp prefill and decode rates, with per-model dates and builds." width="100%">
  </picture>
</a>

Speculative decoding is **off for both engines** in this chart. The
[benchmark dashboard](https://zolotukhin.ai/zinc/benchmarks/) includes every
workload, GPU, sample spread, build revision, and the speculative-decoding
on/off measurements. Each row shows both engines' drafting settings. Different or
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
For Inkling 2 Mini on both Radeon cards, see the published prefill, decode,
and DSpark results. [Inkling 2 Mini benchmark report](https://zolotukhin.ai/blog/2026-11-26-inkling-2-mini-amd-rx-9070-xt-radeon-ai-pro-r9700-benchmarks/)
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
to PATH to use the `zinc` commands above. Without `-Dbackend`, the build picks
Metal on macOS, ROCm on x86_64 Linux when the ROCm development headers (HIP,
hipRTC, hipBLAS, rocWMMA) are installed, and Vulkan otherwise. See the
[ROCm guide](docs/ROCM.md#build-from-source) for ROCm build prerequisites.

JavaScript tooling requires **Bun 1.4.4 or newer**, pinned in [`.bun-version`](.bun-version).
Use `bun run format` to format changed files with `bun fmt`.

```bash
./scripts/zig.sh build test
```

[Development guide](docs/DEVELOPMENT.md) ·
[Contributing](CONTRIBUTING.md) ·
[Zig 0.17 migration](docs/ZIG_0_17_MIGRATION.md) ·
[Performance follow-up](docs/ZIG_0_17_BPE.md)
