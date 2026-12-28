<p align="center">
  <img src="assets/zinc_trademark_new.png" alt="ZINC" width="240">
</p>

# ZINC

Run GGUF language models on your own GPU. One native binary gives you a
command line, an OpenAI-compatible API and, on Linux (HIP and Vulkan) and the
Metal preview, a browser chat.

[![Tests](https://github.com/zolotukhin/zinc/actions/workflows/test.yml/badge.svg)](https://github.com/zolotukhin/zinc/actions/workflows/test.yml)
[![Zig 0.17.1](https://img.shields.io/badge/Zig-0.17.1-F7A41D?logo=zig&logoColor=white)](.zig-version)
[![MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

[Quick start](#quick-start) ·
[Benchmarks](#benchmarks) ·
[Documentation](https://zolotukhin.ai/zinc/docs/) ·
[Benchmark dashboard](https://zolotukhin.ai/zinc/benchmarks/) ·
[Discord](https://discord.gg/QRUgWH2aGV)

**Qwen4 35B-A3B on one 32 GB Radeon AI PRO R9700 (ROCm):**

- **Decodes 156–157 tok/s with drafting off** and processes the benchmark
  prompts at 2,149–6,587 tok/s.
- **Reaches 257–360 tok/s with drafting on,** with the same greedy text
  as with it off on all four benchmark prompts.
- **Serves the 1,048,576 tokens the model was trained for, by default.** It reads a
  392,959-token prompt in 42 seconds and after it still decodes 137 tok/s, 273 with
  drafting.
- **Reads [pictures](docs/ROCM.md#pictures)** in every client of the server, the
  browser chat included.

The first two are from the [benchmarks](#benchmarks), the third from
[Long context](#long-context). On a 16 GB Radeon RX 9070 XT the same model decodes
[229–276 tok/s with drafting](#on-a-16-gb-card-the-radeon-rx-9070-xt).

## Quick start

These steps install the published Linux release for an AMD Radeon card
(HIP/ROCm). For Intel, macOS, NVIDIA or a source build, see
[Install](#install).

**1. Install ZINC 0.7.0.** Download the installer and read it first:

```bash
curl -fL https://github.com/zolotukhin/zinc/releases/download/v0.7.0/install.sh -o install.sh
```

Then install and put `zinc` on your PATH:

```bash
ZINC_VERSION=v0.7.0 ZINC_BACKEND=rocm bash install.sh
export PATH="$HOME/.local/bin:$PATH"
```

**2. Check your GPU.**

```bash
zinc --check
```

**3. Pull a model and chat.** Pick the model for your card:

```bash
# 32 GB card, such as the Radeon AI PRO R9700
zinc model pull qwen4-35b-a3b-q4k-m
zinc chat --model-id qwen4-35b-a3b-q4k-m

# 16 GB card, such as the Radeon RX 9070 XT
zinc model pull inkling-2-mini-q4-0
zinc chat --model-id inkling-2-mini-q4-0 --parallel 1
```

`zinc chat` starts the browser chat at `http://127.0.0.1:9090/` and the API
at `http://127.0.0.1:9090/v1` together. Use `zinc serve` instead for the API
alone. Setting up through a terminal agent? Follow the
[headless install and verification steps](https://zolotukhin.ai/zinc/docs/getting-started/#install-with-a-terminal-agent).

Any OpenAI-compatible app can use the API while ZINC is serving
([API guide](https://zolotukhin.ai/zinc/docs/api/)); for agent harnesses, see
[Connect harnesses](#connect-harnesses). To run one prompt from the terminal
instead:

```bash
zinc --model-id inkling-2-mini-q4-0 --context 4096 \
  --chat --prompt "Explain a ring buffer." -n 512
```

## Pick a model

| Your card                     | Model                                                | Tested context   | Guide                                                                                     |
| ----------------------------- | ---------------------------------------------------- | ---------------- | ----------------------------------------------------------------------------------------- |
| 32 GB, such as the R9700      | **Qwen4 35B-A3B** Q4_K_M (36.2 GB download)          | 1,048,576 tokens | [Memory, context and MTP](docs/ROCM.md#qwen4-35b-a3b)                                     |
| 16 GB, such as the RX 9070 XT | **Qwen4 35B-A3B**, with 26 GiB of system memory free | 1,048,576 tokens | [Qwen4 on 16 GB](docs/ROCM.md#qwen4-on-16-gb)                                             |
| 16 GB                         | Muse Glimmer 1.5 30B, on its packed engine           | 524,288 tokens   | [Glimmer on 16 GB](docs/ROCM_GLIMMER.md#on-a-16-gb-card)                                  |
| 16 GB                         | Inkling 2 Mini Q4_0, all of it on the card           | 24,576 tokens    | [Setup and the optional DSpark drafter](docs/RUNNING_ZINC.md#inkling-2-mini-on-amd-rdna4) |
| Any supported card            | Qwen 3.5 9B, a smaller checkpoint                    | 4,096 tokens     | [Memory requirements](https://zolotukhin.ai/zinc/docs/hardware-requirements/)             |

- These are the contexts of 0.7.0. Qwen 3.8 27B runs on 16 GB cards too, with
  [11,264 tokens](docs/ROCM.md#larger-models-on-the-rx-9070-xt).
- Qwen4's download is three upstream parts, merged into one GGUF as they
  arrive, plus its 2 GB MTP block, a 0.4 GB block drafter and the 0.9 GB encoder that
  reads [pictures](docs/ROCM.md#pictures).
- `zinc model list` browses the catalog. `-m /path/to/model.gguf` loads a file
  you already have.

## Benchmarks

### Latest results

These results are from one **Radeon AI PRO R9700 with ROCm**; those of the 16 GB
RX 9070 XT [follow below](#on-a-16-gb-card-the-radeon-rx-9070-xt). Each model has a
bar with drafting off and, where such a run was recorded, one with drafting on.

<a href="https://zolotukhin.ai/zinc/benchmarks/#rdna-rocm">
  <picture>
    <source media="(max-width: 767px) and (prefers-color-scheme: dark)" srcset="assets/rocm-r9700-benchmark-mobile-dark.svg">
    <source media="(max-width: 767px)" srcset="assets/rocm-r9700-benchmark-mobile.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/rocm-r9700-benchmark-dark.svg">
    <img src="assets/rocm-r9700-benchmark.svg" alt="ZINC speed on a Radeon AI PRO R9700 with ROCm, Quick chat prompt. Qwen4 35B-A3B processes the prompt at 2149.1 tok/s and generates 156.6 tok/s, 257.1 with drafting. Inkling 2 Mini, Muse Glimmer 1.5 30B and Qwen 3.8 27B follow." width="100%">
  </picture>
</a>

The chart shows the Quick chat prompt. The tables below add the longer
workloads.

**How it was measured** (2026-12-27, ZINC `main` at `adc4dcf1`, 0.7.0 before its
last fixes):

- One reusable server per model and drafting mode answered all four prompts.
- Each model had its whole default context: 1,048,576 tokens for Qwen4, 524,288 for
  Muse Glimmer and 262,144 for the others.
- Greedy decoding, one warmup, then the median of nine runs.

### Drafting: what it is

A drafter guesses the next few tokens. The full model then checks the guesses
in one pass, so one step can produce several tokens. Greedy text stays the same
as with drafting off, apart from
[one documented exception](docs/ROCM.md#qwen4-35b-a3b).

- **Qwen4** drafts by default. A small block drafter proposes seven tokens at
  once. Where it cannot run, the model's own MTP block (multi-token prediction)
  drafts. `ZINC_MTP=0` turns drafting off.
- **Muse Glimmer 1.5** has a block drafter for its
  [packed engine](docs/ROCM_GLIMMER.md).
- **Qwen 3.8 27B** has an MTP head in its own file, and **Inkling 2 Mini** can
  use the separate DSpark model.

### Qwen4 35B-A3B, drafting off and on

Tokens per second, at the default context of 1,048,576 tokens:

| Workload          | Prompt → reply tokens | Prefill | Decode, drafting off | Decode, drafting on |
| ----------------- | --------------------- | ------: | -------------------: | ------------------: |
| Quick chat        | 69 → 96               |   2,149 |                156.6 |           **257.1** |
| Coding review     | 194 → 160             |   4,246 |                156.4 |           **360.2** |
| Incident context  | 360 → 128             |   6,587 |                157.4 |           **275.4** |
| Long coding draft | 91 → 256              |   2,672 |                155.7 |           **341.8** |

- **Prefill** is with drafting off. With it on, it is 0–2% lower.
- **Effect:** decode is 1.64–2.30× as fast as with drafting off, with identical text
  on all four prompts. ZINC accepted 47–63% of the drafted tokens.

### All measured models, drafting off and on

Tokens per second for the Long coding draft workload (a prompt of 73 to 211 tokens,
then a 256-token reply):

| Model                | Prefill | Decode, drafting off | Decode, drafting on |
| -------------------- | ------: | -------------------: | ------------------: |
| Qwen4 35B-A3B        |   2,672 |                155.7 |               341.8 |
| Muse Glimmer 1.5 30B |   3,355 |                 45.0 |               136.2 |
| Inkling 2 Mini Q4_0  |   1,254 |                 88.7 |               102.6 |
| Qwen 3.8 27B         |     840 |                 32.3 |                77.4 |

- Drafting changed no text: every model wrote the same reply with it on and off, for
  all four prompts.
- **Muse Glimmer 1.5 30B** ran on its packed engine. Over the four workloads it
  decodes at 110–172 tok/s with drafting and 45 without.
- **Inkling 2 Mini** gains least: 91–103 tok/s with DSpark over the four workloads,
  87–90 without.
- **Qwen 3.8 27B:** 64–77 tok/s with its MTP head over the four workloads, 32–33
  without.
- The [benchmark dashboard](https://zolotukhin.ai/zinc/benchmarks/) has every
  GPU and workload, the slowest and fastest run behind each median, and the
  build and date of each result.

### On a 16 GB card: the Radeon RX 9070 XT

The same four prompts, measured the same way on 2026-12-27 with ZINC `main` shortly
before 0.7.0 (`356caa03`, Qwen4 35B-A3B at `cdac0404`), each model at the context in
the table below:

<a href="https://zolotukhin.ai/zinc/benchmarks/#rdna-rx9070xt-rocm">
  <picture>
    <source media="(max-width: 767px) and (prefers-color-scheme: dark)" srcset="assets/rocm-rx9070xt-benchmark-mobile-dark.svg">
    <source media="(max-width: 767px)" srcset="assets/rocm-rx9070xt-benchmark-mobile.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/rocm-rx9070xt-benchmark-dark.svg">
    <img src="assets/rocm-rx9070xt-benchmark.svg" alt="ZINC speed on a Radeon RX 9070 XT with ROCm, Quick chat prompt. Qwen4 35B-A3B processes the prompt at 1721.0 tok/s and generates 144.2 tok/s, 238.1 with drafting. Inkling 2 Mini, Muse Glimmer 1.5 30B and Qwen 3.8 27B follow." width="100%">
  </picture>
</a>

Tokens per second for the Long coding draft workload:

| Model                |   Context | Prefill | Decode, drafting off | Decode, drafting on |
| -------------------- | --------: | ------: | -------------------: | ------------------: |
| Qwen4 35B-A3B        | 1,048,576 |   1,431 |                137.3 |               276.2 |
| Muse Glimmer 1.5 30B |   262,144 |   3,213 |                 45.0 |               138.2 |
| Inkling 2 Mini Q4_0  |    24,576 |   1,249 |                 85.2 |                   – |
| Qwen 3.8 27B         |    11,264 |     872 |                 31.5 |                   – |

- **Qwen4 35B-A3B** is twice as large as the card. It keeps the experts it needs
  most there and the rest in [system memory](docs/ROCM.md#qwen4-on-16-gb). Over the
  four workloads it decodes at 229–276 tok/s with drafting and 135–144 without. On a
  mix of coding, math, writing and chat tasks at temperature 0.7, two requests at
  once get 346 tok/s together, four 375 and eight 351.
- **Muse Glimmer 1.5 30B** is as fast as on the R9700: 120–156 tok/s with drafting
  and 45 without.
- **Inkling 2 Mini and Qwen 3.8 27B** nearly fill the card, so they run without a
  drafter.
- Drafting changed no text here either.

### Long context

Qwen4 starts with the whole window it was trained for, 1,048,576 tokens (393,216 in
0.6.0). On the 32 GB R9700, ZINC holds 26.7 GiB after loading and peaks at 30.3 GiB.
The KV cache is in 8-bit (Q8) blocks. The card keeps the part of the first 262,144
tokens, and longer conversations put the rest in system memory, up to 8.4 GiB of it
([details](docs/ROCM_NATIVE_CONTEXT.md#past-what-the-card-holds)).

Time to read a prompt, and tokens per second for a greedy reply of 256 tokens after
it (41 after the longest), measured on 2026-12-27 with `main` at `adc4dcf1`:

| Prompt           |    Time |      Prefill | Decode, drafting off | Decode, drafting on |
| ---------------- | ------: | -----------: | -------------------: | ------------------: |
| 34,443 tokens    |   3.2 s | 10,637 tok/s |                  150 |                 242 |
| 142,013 tokens   |  14.1 s | 10,106 tok/s |                  147 |                 278 |
| 392,959 tokens   |  41.8 s |  9,394 tok/s |                  137 |                 273 |
| 1,015,125 tokens | 128.3 s |  7,913 tok/s |                  122 |                 260 |

- **Recall:** three codes planted in the 1,015,125-token prompt were all found.
- **Conversations that take turns** are kept: with a chat title in between, the next
  turn of a 371,440-token conversation begins after 0.16 seconds.
- **Shorter contexts:** `--parallel 1 -c 393216` keeps the whole cache on the card.

### Several requests at once

A server takes up to eight requests at once. Up to 0.7.0 that needs
`--parallel 8 -c 1048576`. Later versions do it by themselves on a 32 GB card, and
`--parallel 1` to `8` chooses another number. Each request gets the reply it would
get alone: the same greedy tokens, and for a seeded sampled request the same draws.
Each slot takes a conversation of up to 1,048,576 tokens. The slots share GPU memory
for 262,144 tokens, and what does not fit goes to system memory. Since 0.7.0 the
block drafter guesses for all of them.

Measured on 2026-12-27 with `main` at `c31cd863`: 512-token replies after 68- to
73-token prompts. The total counts the tokens all clients received per second of
wall time while every request was decoding:

| Requests at once | Total, greedy | Total, temperature 1 | Each request, greedy | 0.6.0, total, greedy |
| ---------------: | ------------: | -------------------: | -------------------: | -------------------: |
|                8 |         642.4 |                624.2 |                 81.5 |                572.9 |
|                4 |         535.6 |                530.4 |                134.0 |                471.9 |
|                2 |         392.4 |                374.2 |                201.5 |                350.2 |

Temperature 1 uses the default top-k of 64. One request alone decodes 256 tok/s greedy
and 224 at temperature 1 (256-token replies, prompt included), as fast with eight
slots as with one.

A long prompt pauses every 0.3 to 0.5 seconds, so that the other requests go on.
Each slot keeps its conversation, and a returning one prefills only its new turn
([serving](docs/ROCM.md#qwen4-35b-a3b)).

### Reproduce or read more

- [Reproduce the suite](docs/BENCHMARKING.md) on your own card.
- Regenerate the chart from
  [`zinc-performance.json`](site/src/data/zinc-performance.json) with
  `bun tools/render_benchmark_svg.mjs --readme`.
- [Inkling 2 Mini on the RX 9070 XT and R9700](https://zolotukhin.ai/blog/2026-11-26-inkling-2-mini-amd-rx-9070-xt-radeon-ai-pro-r9700-benchmarks/):
  prefill, decode and DSpark.
- [Zig 0.17 MTP optimization study](docs/ROCM_MTP_0_17.md), comparing two
  ZINC builds.

## Install

[Linux 0.7.0](https://github.com/zolotukhin/zinc/releases/tag/v0.7.0) ships
for HIP/ROCm on AMD and for Vulkan.

- **What 0.7.0 was qualified on:** the HIP binary on the R9700 with ROCm
  10.2.0, and the Vulkan binary on the same R9700 with RADV. No Intel hardware
  checked 0.7.0; 0.4.0 is the latest release qualified on the Intel Arc Pro
  B70. Both archives passed a clean install from the published release.
- **Models qualified with the release:** Qwen 3.8 27B at 4,096 tokens on both
  archives. The Vulkan archive also qualified Gemma 4 26B-A4B and 31B at 4,096
  tokens. Qwen4 35B-A3B at 1,048,576 tokens and the other models at their
  default contexts are validated on `main`, outside the release rows.
  Details are in
  [release validation](https://github.com/zolotukhin/zinc/releases/download/v0.7.0/validation.json).
- **What you need:** your GPU driver and runtime. HIP/ROCm needs
  ROCm 10.2.0 or newer with its libraries and runtime-compilation headers
  ([HIP setup](docs/ROCM.md)). No Zig, Git or Python is needed.
- **The installer** keeps the executable and its runtime assets together.
- **Upgrades:** `zinc upgrade` updates in place and
  `zinc upgrade --rollback` undoes it
  ([upgrade and roll back](docs/GETTING_STARTED.md#upgrade-or-roll-back)).

More on [binary releases](https://zolotukhin.ai/zinc/docs/getting-started/)
and [GitHub Releases](https://github.com/zolotukhin/zinc/releases).

### Choose your GPU path

| Hardware                   | Backend             | Setup                                                                           |
| -------------------------- | ------------------- | ------------------------------------------------------------------------------- |
| AMD Radeon RDNA4           | **HIP / ROCm**      | [HIP setup; R9700 (`gfx1201`) qualified](https://zolotukhin.ai/zinc/docs/rocm/) |
| AMD Radeon RDNA3 and older | Vulkan · legacy     | Not qualified; the HIP kernels need RDNA4                                       |
| Apple Silicon              | Metal · preview     | [macOS](https://zolotukhin.ai/zinc/docs/getting-started/#macos-apple-silicon)   |
| Intel Arc Xe2 / Battlemage | Vulkan              | [Intel setup](https://zolotukhin.ai/zinc/docs/getting-started/#install-zinc)    |
| NVIDIA RTX                 | CUDA · experimental | [Requirements](https://zolotukhin.ai/zinc/docs/hardware-requirements/)          |

- **One backend per binary.** There is no runtime switch or automatic
  fallback between HIP/ROCm and Vulkan.
- **Vulkan:** install the Vulkan archive explicitly. Use it on Intel; on AMD
  it is the legacy path.

  ```bash
  ZINC_VERSION=v0.7.0 ZINC_BACKEND=vulkan bash install.sh
  zinc --check
  ```

  0.7.0's Vulkan archive was not checked on Intel hardware. For 0.4.0, the
  latest Intel-qualified release, run
  [0.4.0's installer](https://github.com/zolotukhin/zinc/releases/download/v0.4.0/install.sh)
  with `ZINC_VERSION=v0.4.0 ZINC_BACKEND=vulkan`. On Intel cards 0.7.0 and
  earlier versions, 0.4.0 included, read prompts of 16 tokens or more inaccurately
  with Qwen 3.6 and 3.8 27B: set `ZINC_BATCHED_PREFILL=0` for them, which is slower.

- **Catalog coverage:** catalog models are tested on 16 GB and 32 GB RDNA4
  cards. On RDNA3 and smaller cards `zinc model list` is empty: use
  `zinc model list --all`, then check fit with `zinc --check` before
  downloading.
- **Apple Silicon, CUDA or unreleased changes:**
  [build from source](#build-from-source).

The [hardware guide](https://zolotukhin.ai/zinc/docs/hardware-requirements/)
lists validated cards, operating systems, drivers and current limitations.

## Connect harnesses

- [Configure OpenClaw](https://zolotukhin.ai/zinc/docs/openclaw/)
- [Configure OpenCode](https://zolotukhin.ai/zinc/docs/opencode/)
- [Configure Hermes Agent](https://zolotukhin.ai/zinc/docs/hermes/)
- [Configure Pi](https://zolotukhin.ai/zinc/docs/pi/)

## Build from source

Source builds use the pinned **Zig 0.17.1**, which `scripts/zig.sh`
downloads and verifies when needed. Install the
[build prerequisites](https://zolotukhin.ai/zinc/docs/getting-started/#install-dependencies)
for your backend, plus Git and Python 3 for the first compiler download:

```bash
git clone https://github.com/zolotukhin/zinc.git
cd zinc
./scripts/zig.sh build -Doptimize=ReleaseFast
./zig-out/bin/zinc --check
```

- The build writes `zig-out/bin/zinc` and its runtime assets under
  `zig-out/share/zinc/`. Run it from there, or add `"$PWD/zig-out/bin"` to
  PATH.
- Without `-Dbackend`, the build picks:
  - Metal on macOS;
  - ROCm on x86_64 Linux when the ROCm development headers (HIP, hipRTC,
    hipBLAS, rocWMMA) are installed
    ([ROCm build prerequisites](docs/ROCM.md#build-from-source));
  - Vulkan otherwise.

## Contribute

JavaScript tooling needs **Bun 1.5.0 or newer**, pinned in
[`.bun-version`](.bun-version). `bun run format` formats changed files with
`bun fmt`, and `bun run compile:setup` compiles the setup helpers for coding agents to
programs that need neither Bun nor Node. Run the tests with:

```bash
./scripts/zig.sh build test
```

[Development guide](docs/DEVELOPMENT.md) ·
[Contributing](CONTRIBUTING.md) ·
[Zig 0.17 migration](docs/ZIG_0_17_MIGRATION.md) ·
[Performance follow-up](docs/ZIG_0_17_BPE.md)
