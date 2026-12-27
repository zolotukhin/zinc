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

- **Decodes 155–156 tok/s with drafting off** and processes the benchmark
  prompts at 2,100–6,499 tok/s.
- **Reaches 248–319 tok/s with drafting on,** with the same greedy text
  as with it off on all four benchmark prompts.
- **Serves a 393,216-token (384K) context by default,** and with `-c 1048576` all
  1,048,576 tokens the model was trained for. It reads a 392,959-token prompt in
  41 seconds and after it still decodes 139 tok/s, 255 with drafting.

The first two are from the [benchmarks](#benchmarks), the last from
[Long context](#long-context). On a 16 GB Radeon RX 9070 XT the same model decodes
[229–276 tok/s with drafting](#on-a-16-gb-card-the-radeon-rx-9070-xt).

## Quick start

These steps install the published Linux release for an AMD Radeon card
(HIP/ROCm). For Intel, macOS, NVIDIA or a source build, see
[Install](#install).

**1. Install ZINC 0.6.0.** Download the installer and read it first:

```bash
curl -fL https://github.com/zolotukhin/zinc/releases/download/v0.6.0/install.sh -o install.sh
```

Then install and put `zinc` on your PATH:

```bash
ZINC_VERSION=v0.6.0 ZINC_BACKEND=rocm bash install.sh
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
zinc chat --model-id qwen4-35b-a3b-q4k-m --parallel 1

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

| Your card                     | Model                                                | Tested context | Guide                                                                                     |
| ----------------------------- | ---------------------------------------------------- | -------------- | ----------------------------------------------------------------------------------------- |
| 32 GB, such as the R9700      | **Qwen4 35B-A3B** Q4_K_M (35.3 GB download)          | 393,216 tokens | [Memory, context and MTP](docs/ROCM.md#qwen4-35b-a3b)                                     |
| 16 GB, such as the RX 9070 XT | **Qwen4 35B-A3B**, with 26 GiB of system memory free | 393,216 tokens | [Qwen4 on 16 GB](docs/ROCM.md#qwen4-on-16-gb)                                             |
| 16 GB                         | Muse Glimmer 1.5 30B, on its packed engine           | 262,144 tokens | [Glimmer on 16 GB](docs/ROCM_GLIMMER.md#on-a-16-gb-card)                                  |
| 16 GB                         | Inkling 2 Mini Q4_0, all of it on the card           | 24,576 tokens  | [Setup and the optional DSpark drafter](docs/RUNNING_ZINC.md#inkling-2-mini-on-amd-rdna4) |
| Any supported card            | Qwen 3.5 9B, a smaller checkpoint                    | 4,096 tokens   | [Memory requirements](https://zolotukhin.ai/zinc/docs/hardware-requirements/)             |

- The rows for 16 GB cards need 0.6.0 or newer. Qwen 3.8 27B runs there too, with
  [11,264 tokens](docs/ROCM.md#larger-models-on-the-rx-9070-xt).
- Qwen4's download is three upstream parts, merged into one GGUF as they
  arrive, plus its 2 GB MTP block and a 0.4 GB block drafter.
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
    <img src="assets/rocm-r9700-benchmark.svg" alt="ZINC speed on a Radeon AI PRO R9700 with ROCm, Quick chat prompt. Qwen4 35B-A3B processes the prompt at 2099.8 tok/s and generates 156.3 tok/s, 248.3 with drafting. Inkling 2 Mini, Muse Glimmer 1.5 30B and Qwen 3.8 27B follow." width="100%">
  </picture>
</a>

The chart shows the Quick chat prompt. The tables below add the longer
workloads.

**How it was measured** (2026-12-26, ZINC `main` at `0dc174a1`, Inkling at `1bc3e977`,
shortly before 0.6.0):

- One reusable server per model and drafting mode answered all four prompts.
- Each model had its whole default context: 393,216 tokens for Qwen4 and
  262,144 for the others.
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

Tokens per second, at the default context of 393,216 tokens:

| Workload          | Prompt → reply tokens | Prefill | Decode, drafting off | Decode, drafting on |
| ----------------- | --------------------- | ------: | -------------------: | ------------------: |
| Quick chat        | 69 → 96               |   2,100 |                156.3 |           **248.3** |
| Coding review     | 194 → 160             |   4,163 |                154.7 |           **314.6** |
| Incident context  | 360 → 128             |   6,499 |                155.0 |           **257.6** |
| Long coding draft | 91 → 256              |   2,613 |                154.6 |           **318.8** |

- **Prefill** is with drafting off. With it on, it is 2–3% lower.
- **Effect:** decode is 1.59–2.06× as fast as with drafting off, with identical
  text on all four prompts. ZINC accepted 52–64% of the drafted tokens.

### All measured models, drafting off and on

Tokens per second for the Long coding draft workload (a prompt of 73 to 211
tokens, then a 256-token reply):

| Model                | Prefill | Decode, drafting off | Decode, drafting on |
| -------------------- | ------: | -------------------: | ------------------: |
| Qwen4 35B-A3B        |   2,613 |                154.6 |               318.8 |
| Muse Glimmer 1.5 30B |   3,354 |                 45.0 |               136.4 |
| Inkling 2 Mini Q4_0  |   1,252 |                 88.8 |               102.8 |
| Qwen 3.8 27B         |     788 |                 32.3 |                77.4 |

- Drafting changed no text: every model wrote the same reply with it on and
  off, for all four prompts.
- **Muse Glimmer 1.5 30B** ran on its packed engine, the default since 0.6.0.
  Over the four workloads it decodes at 119–154 tok/s with drafting and 45
  without.
- **Inkling 2 Mini** gains least: 91–103 tok/s with DSpark over the four
  workloads, 87–90 without.
- **Qwen 3.8 27B:** 64–77 tok/s with its MTP head over the four workloads,
  32–33 without.
- The [benchmark dashboard](https://zolotukhin.ai/zinc/benchmarks/) has every
  GPU and workload, the slowest and fastest run behind each median, and the
  build and date of each result.

### On a 16 GB card: the Radeon RX 9070 XT

The same four prompts, measured the same way on 2026-12-27 with ZINC `main` at
`356caa03`, Qwen4 at `cdac0404`, each model at the context in the table below:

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

- **Qwen4 35B-A3B** is twice as large as the card. It keeps the experts used last
  there and the rest in [system memory](docs/ROCM.md#qwen4-on-16-gb). Over the four
  workloads it decodes at 229–276 tok/s with its block drafter and 135–144 without
  drafts. Its whole context and the block drafter on this card came after 0.6.0,
  which gives it 393,216 tokens and drafts with the MTP block.
- **Muse Glimmer 1.5 30B** is as fast as on the R9700: 120–156 tok/s with
  drafting and 45 without.
- **Inkling 2 Mini and Qwen 3.8 27B** nearly fill the card, so they run without a
  drafter.
- Drafting changed no text here either.

### Long context

Qwen4 defaults to a 393,216-token context (262,144 before 0.5.1), with the KV
cache in 8-bit (Q8) blocks past 131,072 tokens. ZINC then holds 28.8 GiB after
loading and peaks at 31.5 GiB on the 32 GB R9700.

Since 0.6.0, `-c 1048576` gives it the whole window it was trained for, and builds
from `main` after 0.6.0 do so by default. The cache of the first 262,144 tokens
stays on the card, and longer conversations keep the rest in system memory, up to
9.3 GiB of it (8.4 in builds after 0.6.0)
([details](docs/ROCM_NATIVE_CONTEXT.md#past-what-the-card-holds)).

Time to read a prompt with `-c 1048576`, and tokens per second for a greedy reply
of 256 tokens after it (41 after the longest), measured on 2026-12-26 with `main`
at `0dc174a1`:

| Prompt           |    Time |      Prefill | Decode, drafting off | Decode, drafting on |
| ---------------- | ------: | -----------: | -------------------: | ------------------: |
| 34,443 tokens    |   3.2 s | 10,841 tok/s |                  148 |                 224 |
| 142,013 tokens   |  13.8 s | 10,303 tok/s |                  146 |                 255 |
| 392,959 tokens   |  41.8 s |  9,412 tok/s |                  137 |                 253 |
| 1,015,125 tokens | 128.4 s |  7,905 tok/s |                  122 |                 228 |

- **At the default context** the first three take 3.3, 14.1 and 41.4 seconds, and
  their replies are the same, at the same speed.
- **Against 0.5.1:** a 327,699-token prompt is read in 34.2 s instead of 58.9 s, and
  a reply after 298,202 tokens runs at 206 tok/s instead of 162, or 141 instead of
  118 with drafting off.
- **Recall:** three codes planted in the 1,015,125-token prompt were all found. In
  a 25-minute test of the default, codes were planted in 36 prompts of up to
  about 380,000 tokens, and every one was recalled.
- **Conversations that take turns** are kept: with a chat title in between, the
  next turn of a 371,440-token conversation begins after 0.16 seconds. In 0.5.1
  it takes 68.

### Several requests at once

`--parallel 2` to `8` serves that many requests together. Each request gets the
reply it would get alone: the same greedy tokens, and for a seeded sampled request
the same draws. Each slot takes a conversation of up to 262,144 tokens, or up to
1,048,576 with `-c`. The slots share GPU memory for 262,144 tokens, and what does
not fit goes to system memory. In 0.5.1 each slot had a fixed part of the 262,144.

Measured on 2026-12-26 with `main` at `0dc174a1`: 512-token replies after 68- to
73-token prompts. The total counts the tokens all clients received per second of
wall time while every request was decoding:

| Requests at once | Total, greedy | Total, temperature 1 | Each request, greedy | 0.5.1, total, greedy |
| ---------------: | ------------: | -------------------: | -------------------: | -------------------: |
|                8 |         570.2 |                559.6 |                 70.3 |                466.7 |
|                4 |         472.1 |                467.3 |                117.2 |                345.7 |
|                2 |         352.1 |                339.4 |                175.6 |                226.2 |

Temperature 1 uses the default top-k of 64. One request alone on the default
server decodes 239 tok/s greedy and 213 at temperature 1 (256-token replies, prompt
included), so one user is better served by `--parallel 1`.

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

[Linux 0.6.0](https://github.com/zolotukhin/zinc/releases/tag/v0.6.0) ships
for HIP/ROCm on AMD and for Vulkan.

- **What 0.6.0 was qualified on:** the HIP binary on the R9700 with ROCm
  10.2.0, and the Vulkan binary on the same R9700 with RADV. No Intel hardware
  checked 0.6.0; 0.4.0 is the latest release qualified on the Intel Arc Pro
  B70. Both archives passed a clean install from the published release.
- **Models qualified with the release:** Qwen 3.8 27B at 4,096 tokens on both
  archives. The Vulkan archive also qualified Gemma 4 26B-A4B and 31B at 4,096
  tokens. Qwen4 35B-A3B at up to 1,048,576 tokens and the other models at their
  262,144-token defaults are validated on `main`, outside the release rows.
  Details are in
  [release validation](https://github.com/zolotukhin/zinc/releases/download/v0.6.0/validation.json).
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
  ZINC_VERSION=v0.6.0 ZINC_BACKEND=vulkan bash install.sh
  zinc --check
  ```

  0.6.0's Vulkan archive was not checked on Intel hardware. For 0.4.0, the
  latest Intel-qualified release, run
  [0.4.0's installer](https://github.com/zolotukhin/zinc/releases/download/v0.4.0/install.sh)
  with `ZINC_VERSION=v0.4.0 ZINC_BACKEND=vulkan`.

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
