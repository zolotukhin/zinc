---
title: 'ZINC 0.3.0 runs Qwen4 35B-A3B on the AMD Radeon AI PRO R9700'
seoTitle: 'ZINC 0.3.0 Release | Qwen4 35B-A3B on AMD ROCm'
date: '2026-12-12'
tags:
  - zinc
  - releases
  - qwen4
  - qwen4-35b-a3b
  - amd
  - rocm
  - r9700
  - speculative-decoding
keywords:
  - ZINC 0.3.0 release
  - Qwen4 35B-A3B AMD
  - Qwen4 35B-A3B Radeon AI PRO R9700
  - Qwen4 ROCm 10.2
  - Qwen4 MTP speculative decoding
excerpt: 'ZINC 0.3.0 ships one Linux archive, for HIP / ROCm. Its main model is Qwen4 35B-A3B on the 32 GB Radeon AI PRO R9700, with MTP drafting on by default. Here are the matched llama.cpp numbers and the commands to run it.'
seoDescription: 'Install ZINC 0.3.0 on Linux with ROCm 10.2.0. Qwen4 35B-A3B on the Radeon AI PRO R9700 with MTP speculative decoding, matched llama.cpp benchmarks, and a 64K default context.'
---

ZINC 0.3.0 is out for Linux with one archive: HIP / ROCm on AMD. Its main model is **Qwen4 35B-A3B Q4_K_M** on the 32 GB Radeon AI PRO R9700, with a 65,536-token default context and the model's own MTP block drafting tokens by default. Drafting does not change the greedy output. [Download ZINC 0.3.0](https://github.com/zolotukhin/zinc/releases/tag/v0.3.0)

This release has no Vulkan archive. The Intel Arc host that qualifies it was offline when 0.3.0 was cut, so Intel Arc users, and anyone on the legacy AMD Vulkan path, should stay on [0.2.0](https://github.com/zolotukhin/zinc/releases/tag/v0.2.0) or build Vulkan from source. [Intel setup](/zinc/docs/intel-gpu-reference/)

## Qwen4 35B-A3B against llama.cpp on the R9700

On December 12 we ran the release build and llama.cpp 2ce91a90, built for HIP, as reusable single-slot servers on the same Radeon AI PRO R9700. Both had the same GGUF, an F32 KV cache, a 4,096-token context and ROCm 10.2.0. Each cell is the median **prefill / decode** in tokens per second across three measured requests after a warmup. [ZINC 0.3.0 source](https://github.com/zolotukhin/zinc/commit/40933f72c49b6536c77063e65ec8d3f957bac9d5) · [llama.cpp source](https://github.com/ggml-org/llama.cpp/commit/2ce91a907516f72be176f3bd9eb39a578b033060)

| Workload          | Prompt → output | ZINC, drafting off | llama.cpp, drafting off | ZINC, MTP drafting | llama.cpp, MTP drafting |
| ----------------- | --------------: | -----------------: | ----------------------: | -----------------: | ----------------------: |
| Quick Chat        |         69 → 96 |      1,811 / 121.5 |              657 / 70.8 |      1,793 / 170.8 |             595 / 115.8 |
| Coding Review     |       194 → 160 |      3,470 / 121.7 |            1,394 / 70.4 |      3,452 / 198.3 |           1,309 / 119.4 |
| Incident Context  |       360 → 128 |      4,798 / 121.1 |            1,662 / 70.3 |      4,742 / 175.3 |           1,573 / 116.3 |
| Long Coding Draft |        91 → 256 |      2,218 / 122.0 |              820 / 70.7 |      2,200 / 197.4 |             753 / 129.3 |

With drafting on, each engine's MTP head drafted 3 tokens per step from the same Q8_0 block, which llama.cpp loads as its draft model. Drafting left ZINC's replies byte-identical to its drafting-off replies on all four requests. It changed llama.cpp's on all four, so the dashboard gives those rows no ratio. Both engines' drafting-on prefill times include priming the draft head. ZINC drafts by default, so `zinc chat` and `zinc serve` need no flag for it.

The same session re-measured the other ROCm models. On the Quick Chat request with drafting off:

| Model             | ZINC prefill / decode | llama.cpp prefill / decode |
| ----------------- | --------------------: | -------------------------: |
| Qwen 3.5 9B       |          1,849 / 93.9 |                 893 / 93.0 |
| Qwen 3.8 27B      |            585 / 33.0 |                 308 / 32.0 |
| Muse Glimmer 30B  |            813 / 33.6 |                 535 / 31.3 |
| Inkling 2 Mini    |            941 / 85.0 |                 569 / 72.4 |

llama.cpp processes Inkling 2 Mini's medium and long prompts faster than ZINC, and its DSpark drafting decodes faster on three of four Inkling requests, though it changes llama.cpp's greedy output there. These figures replace a December 11 run that shared the test machine's CPU with other jobs. On the quiet machine, llama.cpp processed prompts 13–19% faster on Qwen 3.5 9B and Qwen4, so the December 11 ratios overstated ZINC's lead. Every workload, sample spread and output check is on the dashboard. [Matched ROCm benchmarks](/zinc/benchmarks/#rdna-rocm)

## Qwen4 35B-A3B, from download to first token

`zinc model pull qwen4-35b-a3b-q4k-m` merges the three upstream parts into one `model.gguf` as they download, 34.9 GB in all, checks its SHA256 and resumes a dropped connection. It also installs the model's 2 GB Q8_0 MTP block beside it. ZINC keeps the model's 11.5 GB n-gram table in the memory-mapped file instead of on the card, which is why Qwen4 fits on a 32 GB GPU with a 64K context. It does not fit on the 16 GB RX 9070 XT. [How Qwen4 was brought up and checked against llama.cpp](/blog/2026-12-11-qwen4-35b-a3b-amd-radeon-ai-pro-r9700-rdna4/)

`-c 131072` gives a 128K window on the R9700, with prompt processing 15–17% slower because less memory is left for cached weights. Past 2,051 tokens, prompt processing uses the model's QSA sparse attention block by block. MTP drafts score the first 65,536 token ids; when an eighth or more of a request falls outside them, as in Chinese, Japanese, Korean or Russian text, drafting uses the full vocabulary, which decodes those requests 6–23% faster. Qwen4 replaces Qwen 3.6 35B-A3B in the managed catalog.

## ROCm 10.2.0 is now required

The ROCm archive is built and qualified on **ROCm 10.2.0**. Upgrade from 7.2.x: its hipBLASLt intermittently returns corrupted results from some matrix products that prompt processing uses. On Qwen4 that hit about 1 in 5,000 shared-expert projections for prompts of 200–240 tokens, the size of an ordinary chat prompt. ZINC warns at start-up on an older runtime. If you must stay on 7.2.x, start ZINC with `TENSILE_AUTO_GSU_ALGO=1`. [ROCm setup](/zinc/docs/rocm/) · [The hipBLASLt bug](/blog/2026-12-11-qwen4-35b-a3b-amd-radeon-ai-pro-r9700-rdna4/#the-last-bug-was-in-hipblaslt)

ROCm is also the recommended AMD backend for source builds: a Linux build selects it when the HIP, hipRTC, hipBLAS and rocWMMA headers are installed, and builds Vulkan otherwise.

## API changes on the ROCm server

- A request without `stream` now gets one JSON response, as in OpenAI's API and on the Vulkan server. ROCm servers up to 0.2.0 streamed it. Send `"stream": true` to stream.
- Streaming chunks carry `id`, `object`, `created` and `model`, and a chat stream opens with the assistant role.
- `/health` reports `active_requests`, `queued_requests` and `uptime_seconds`.

## Install ZINC 0.3.0 on Linux

Install the [ROCm 10.2.0 prerequisites](/zinc/docs/rocm/#runtime-prerequisites), then download the pinned installer and choose the ROCm build:

```bash
curl -fL https://github.com/zolotukhin/zinc/releases/download/v0.3.0/install.sh -o install.sh
# Review install.sh before running it.
ZINC_VERSION=v0.3.0 ZINC_BACKEND=rocm bash install.sh
export PATH="$HOME/.local/bin:$PATH"

zinc --check
zinc model pull qwen4-35b-a3b-q4k-m
zinc chat --model-id qwen4-35b-a3b-q4k-m --parallel 1
```

`zinc chat` starts browser chat and the OpenAI-compatible API at `http://127.0.0.1:9090/v1` together. On the 16 GB RX 9070 XT, start with `inkling-2-mini-q4-0` instead. OpenCode, OpenClaw, Pi and Hermes Agent can connect to the same API. [Connect an agent](/zinc/docs/running-zinc/)

## What passed before publication

The exact archive passed the R9700 qualification on ROCm 10.2.0. Qwen 3.5 9B, Qwen 3.6 27B and Qwen 3.8 27B each matched a llama.cpp ROCm reference on 48 of 48 greedy tokens at a 4,096-token context. The archive also passed tokenizer agreement, 305 kernel reference cases, HTTP and cleanup checks, a lifecycle soak of 12 model operations without host-memory or file-descriptor growth, and recovery from a failed 262,144-token allocation. Qwen4 is not in that gate yet. In pre-release testing on the same card, it passed a 12-round soak of mixed chat and raw requests with identical repeated outputs and no steady-state memory growth. Its agreement with llama.cpp stays within llama.cpp's own run-to-run spread. [How Qwen4 was checked](/blog/2026-12-11-qwen4-35b-a3b-amd-radeon-ai-pro-r9700-rdna4/#checking-qwen4-against-llamacpp-is-a-statistical-test)

After publishing, the workflow verified the release assets against the approved candidate, then clean-installed, reinstalled and repaired the archive. [Public release validation](/zinc/validation/release-candidate-0.3.0.json) · [Publication checks](https://github.com/zolotukhin/zinc/actions/runs/48958009320)
