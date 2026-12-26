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

- **Decodes nearly twice as fast as llama.cpp** with drafting off on both
  (135.8–137.3 against 68.5–69.1 tok/s), and processes prompts 2.8–3.2× as
  fast.
- **Reaches 174–226 tok/s with MTP drafting on,** with the same greedy text
  as with it off on all four benchmark prompts.
- **Serves a 393,216-token (384K) context by default.** It reads a
  387,090-token prompt in 68.8 seconds and recalled every code planted in it.
  After a 334,811-token prompt it still decodes 118 tok/s, 165 with drafting.

The first two are from the [matched benchmark](#benchmarks) at a 4,096-token
context, the last from [Long context](#long-context).

## Quick start

These steps install the published Linux release for an AMD Radeon card
(HIP/ROCm). For Intel, macOS, NVIDIA or a source build, see
[Install](#install).

**1. Install ZINC 0.5.1.** Download the installer and read it first:

```bash
curl -fL https://github.com/zolotukhin/zinc/releases/download/v0.5.1/install.sh -o install.sh
```

Then install and put `zinc` on your PATH:

```bash
ZINC_VERSION=v0.5.1 ZINC_BACKEND=rocm bash install.sh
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
zinc chat --model-id inkling-2-mini-q4-0 --context 4096 --parallel 1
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
| 32 GB, such as the R9700      | **Qwen4 35B-A3B** Q4_K_M (34.9 GB download)          | 393,216 tokens | [Memory, context and MTP](docs/ROCM.md#qwen4-35b-a3b)                                     |
| 16 GB, such as the RX 9070 XT | **Qwen4 35B-A3B**, with 26 GiB of system memory free | 393,216 tokens | [Qwen4 on 16 GB](docs/ROCM.md#qwen4-on-16-gb)                                             |
| 16 GB                         | Muse Glimmer 1.5 30B, on its packed engine           | 262,144 tokens | [Glimmer on 16 GB](docs/ROCM_GLIMMER.md#on-a-16-gb-card)                                  |
| 16 GB                         | Inkling 2 Mini Q4_0, all of it on the card           | 4,096 tokens   | [Setup and the optional DSpark drafter](docs/RUNNING_ZINC.md#inkling-2-mini-on-amd-rdna4) |
| Any supported card            | Qwen 3.5 9B, a smaller checkpoint                    | 4,096 tokens   | [Memory requirements](https://zolotukhin.ai/zinc/docs/hardware-requirements/)             |

- On 16 GB, Qwen4 and Glimmer 1.5 need a build newer than 0.5.1. Qwen 3.8 27B runs
  there too, with [2,048 tokens](docs/ROCM.md#larger-models-on-the-rx-9070-xt).
- Qwen4's download is three upstream parts, merged into one GGUF as they
  arrive, plus its 2 GB MTP block.
- `zinc model list` browses the catalog. `-m /path/to/model.gguf` loads a file
  you already have.

## Benchmarks

### Latest results

All results here are from one **Radeon AI PRO R9700 with ROCm on both
engines**. Orange is ZINC, blue is llama.cpp, and each badge is ZINC's speed
divided by llama.cpp's.

<a href="https://zolotukhin.ai/zinc/benchmarks/#rdna-rocm">
  <picture>
    <source media="(max-width: 767px) and (prefers-color-scheme: dark)" srcset="assets/rocm-r9700-benchmark-mobile-dark.svg">
    <source media="(max-width: 767px)" srcset="assets/rocm-r9700-benchmark-mobile.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/rocm-r9700-benchmark-dark.svg">
    <img src="assets/rocm-r9700-benchmark.svg" alt="Qwen4 35B-A3B and the other active models on Radeon AI PRO R9700 with ROCm and drafting off. Paired bars show ZINC and llama.cpp prefill and decode rates, with per-model dates and builds." width="100%">
  </picture>
</a>

The chart shows the Quick chat prompt with drafting off on both engines. The
tables below add MTP on and off.

**How it was measured** (2026-12-18, ZINC `main` at `be6bea16`, on its way to
0.5.1, against llama.cpp build 13438, `ce045362e`):

- Each engine ran one reusable server per model, with the same GGUF, prompts,
  context and KV cache format.
- Greedy decoding, one warmup, then the median of three runs.

### MTP: what it is

MTP (multi-token prediction) drafting uses the model's own MTP block to guess
the next few tokens. The full model then checks the guesses in one pass, so
one step can produce several tokens.

- It is **on by default** for Qwen4; `ZINC_MTP=0` turns it off.
- ZINC checks every draft with the full model, so greedy text stays the same
  as with MTP off, apart from
  [one documented exception](docs/ROCM.md#qwen4-35b-a3b).

### Qwen4 35B-A3B, MTP off and on

Decode speed in tokens per second, at a 4,096-token context:

| Workload          | Prompt → reply tokens | ZINC, MTP off | ZINC, MTP on | llama.cpp, MTP off | llama.cpp, MTP on |
| ----------------- | --------------------- | ------------: | -----------: | -----------------: | ----------------: |
| Quick chat        | 69 → 96               |         137.3 |    **174.0** |               69.1 |             115.0 |
| Coding review     | 194 → 160             |         136.1 |    **210.6** |               68.6 |             118.7 |
| Incident context  | 360 → 128             |         136.1 |    **204.8** |               68.5 |             115.7 |
| Long coding draft | 91 → 256              |         135.8 |    **226.4** |               68.9 |             128.4 |

- **MTP off:** ZINC decodes 1.97–1.99× faster than llama.cpp and processes
  prompts 2.8–3.2× faster (1,977–5,259 against 651–1,626 tok/s).
- **MTP on:** each engine's MTP head drafts 3 tokens per step from the
  model's Q8_0 MTP block. ZINC also drafts from earlier context when the
  output repeats it, as it does by default.
- **Effect on ZINC:** drafting made it 1.27–1.67× faster than with drafting
  off, with identical text on all four prompts. It accepted 43–59% of drafted
  tokens; the Quick chat reply accepts the fewest, so it gains the least.
- llama.cpp's text changed with drafting on, so the dashboard gives no
  ZINC/llama.cpp ratio for the MTP-on columns.

### All measured models, MTP off and on

Decode speed in tokens per second for the Long coding draft workload (a
prompt of 73 to 92 tokens, then a 256-token reply):

| Model               | ZINC, MTP off | ZINC, MTP on | llama.cpp, MTP off | llama.cpp, MTP on |
| ------------------- | ------------: | -----------: | -----------------: | ----------------: |
| Qwen4 35B-A3B       |         135.8 |        226.4 |               68.9 |             128.4 |
| Qwen 3.8 27B        |          32.7 |         79.6 |               32.4 |              61.4 |
| Muse Glimmer 30B    |          33.3 |            — |               31.8 |                 — |
| Inkling 2 Mini Q4_0 |          81.9 |         82.5 |               73.9 |             100.8 |

- **Qwen 3.8 27B:** drafting changed ZINC's greedy text on three of the
  four prompts, so its MTP-on rows carry a caution on the dashboard.
- **Muse Glimmer 30B** was measured with drafting off only, at a 2,048-token
  context.
- **Inkling 2 Mini** drafts with the separate DSpark model rather than an MTP
  block. On these short prompts DSpark gains ZINC little or nothing: 69–86
  tok/s across the four workloads, against 81–85 with drafting off.
  llama.cpp gains more from DSpark (71–101 tok/s) and is ahead of ZINC with
  drafting on. Its text stayed the same on the Quick chat prompt and changed
  on the other three. llama.cpp also processes Inkling's 213- and 336-token
  prompts faster than ZINC (1,329 and 1,262 against 984 and 1,008 tok/s).
- The [benchmark dashboard](https://zolotukhin.ai/zinc/benchmarks/) has
  every workload, the sample spread and each build, including rows where
  llama.cpp is ahead.

### Long context

Qwen4 defaults to a 393,216-token context (262,144 before 0.5.1), with the KV
cache in 8-bit (Q8) blocks past 131,072 tokens. The model itself allows
1,048,576. At the default ZINC holds 28.7 GiB after loading and peaks at
31.5 GiB on the 32 GB R9700. `-c 524288` fits there as well.

Builds from `main` after 0.5.1 also take `-c 1048576`, the model's whole window.
The cache of the first 262,144 tokens stays on the card, and longer
conversations keep the rest in system memory, up to 9.3 GiB of it. A
1,015,125-token prompt took 130 s to read, and all three codes planted in it
were recalled. Replies after prompts of 34,000 to 1,015,125 tokens ran at 241 to
268 tok/s with MTP drafting and at 148 to 121 tok/s without
([details](docs/ROCM_NATIVE_CONTEXT.md#past-what-the-card-holds)).

Time to read a prompt, measured on 2026-12-18 with the code 0.5.1 ships:

| Context (`-c`)        | Prompt         |   Time |     Prefill |
| --------------------- | -------------- | -----: | ----------: |
| 393,216 (the default) | 34,224 tokens  |  5.2 s | 6,601 tok/s |
|                       | 142,016 tokens | 22.6 s | 6,292 tok/s |
|                       | 387,090 tokens | 68.8 s | 5,624 tok/s |
| 524,288               | 510,743 tokens | 99.1 s | 5,154 tok/s |

- **Decode after long prompts** barely slows. Tokens per second for a 256-token
  reply at the default context, without and with MTP drafting, against 0.5.0
  at its own default of 262,144 tokens (measured 2026-12-24):

  | After a prompt of | 0.5.1 (MTP off / on) | 0.5.0 (MTP off / on) |
  | ----------------- | -------------------: | -------------------: |
  | 4,283 tokens      |            131 / 186 |            124 / 175 |
  | 26,409 tokens     |            129 / 186 |            123 / 167 |
  | 145,378 tokens    |            122 / 187 |            116 / 166 |
  | 228,954 tokens    |            120 / 168 |            115 / 160 |
  | 334,811 tokens    |            118 / 165 |                    – |

- **Recall:** in a 25-minute test of the default, codes were planted in 36
  prompts of up to about 380,000 tokens, and every one was recalled.

### Several requests at once

`--parallel 2` to `8` serves that many requests together. The slots share
262,144 tokens of Q8 KV cache, so at `--parallel 8` each slot holds 32,768
tokens. Each request gets the reply it
would get alone: the same greedy tokens, and for a seeded sampled request the
same draws. Measured on main `be6bea16` (2026-12-18) with 512-token replies
after 68- to 73-token prompts. The total counts the tokens all clients received
per second of wall time while every request was decoding:

| Requests at once | Total, greedy | Total, temperature 1 | Each request, greedy |
| ---------------: | ------------: | -------------------: | -------------------: |
|                8 |         466.5 |                459.1 |                 57.6 |
|                4 |         348.8 |                342.8 |                 86.6 |
|                2 |         226.9 |                225.0 |                113.2 |

Temperature 1 uses the default top-k of 64. After 3,239- to 4,314-token
prompts, eight requests decode 444.1 tok/s in total. One request alone on the
default server drafts with MTP and decodes 184 tok/s greedy and 166 at
temperature 1 (256-token replies, prompt included). Request slots do not
draft, so one user is better served by `--parallel 1`.
Each slot keeps its conversation's prompt, so a returning conversation
prefills only its new turn: four 52K to 56K-token conversations took 1.4 s
for their second turn together, against 33.9 s without
([serving](docs/ROCM.md#qwen4-35b-a3b)).

### Reproduce or read more

- [Reproduce the suite](docs/BENCHMARKING.md). New campaigns
  [refresh llama.cpp and pair MTP on/on and off/off](docs/BENCHMARKING.md#latest-llamacpp-and-matched-mtp-pairs).
- Regenerate the chart from
  [`zinc-performance.json`](site/src/data/zinc-performance.json) with
  `bun tools/render_benchmark_svg.mjs --readme`.
- [Matched 27B MTP comparison](docs/MATCHED_MTP_LLAMA_CPP.md) against current
  llama.cpp, including the output differences still under investigation.
- [Inkling 2 Mini on the RX 9070 XT and R9700](https://zolotukhin.ai/blog/2026-11-26-inkling-2-mini-amd-rx-9070-xt-radeon-ai-pro-r9700-benchmarks/):
  prefill, decode and DSpark.
- [Zig 0.17 MTP optimization study](docs/ROCM_MTP_0_17.md), comparing two
  ZINC builds.

## Install

[Linux 0.5.1](https://github.com/zolotukhin/zinc/releases/tag/v0.5.1) ships
for HIP/ROCm on AMD and for Vulkan.

- **What 0.5.1 was qualified on:** the HIP binary on the R9700 with ROCm
  10.2.0, and the Vulkan binary on the same R9700 with RADV. No Intel hardware
  checked 0.5.1; 0.4.0 is the latest release qualified on the Intel Arc Pro
  B70. Both archives passed a clean install from the published release.
- **Models qualified with the release:** Qwen 3.8 27B at 4,096 tokens on both
  archives. The Vulkan archive also qualified Gemma 4 26B-A4B and 31B at 4,096
  tokens. Qwen4 35B-A3B at its 393,216-token default and the other models at
  their 262,144-token defaults are validated on `main`, outside the release
  rows. Details are in
  [release validation](https://github.com/zolotukhin/zinc/releases/download/v0.5.1/validation.json).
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
  ZINC_VERSION=v0.5.1 ZINC_BACKEND=vulkan bash install.sh
  zinc --check
  ```

  0.5.1's Vulkan archive was not checked on Intel hardware. For 0.4.0, the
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

JavaScript tooling needs **Bun 1.4.4 or newer**, pinned in
[`.bun-version`](.bun-version). `bun run format` formats changed files with
`bun fmt`. Run the tests with:

```bash
./scripts/zig.sh build test
```

[Development guide](docs/DEVELOPMENT.md) ·
[Contributing](CONTRIBUTING.md) ·
[Zig 0.17 migration](docs/ZIG_0_17_MIGRATION.md) ·
[Performance follow-up](docs/ZIG_0_17_BPE.md)
