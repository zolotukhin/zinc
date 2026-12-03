---
title: 'ZINC 0.2.0 brings faster Inkling 2 Mini to AMD Radeon'
seoTitle: 'ZINC 0.2.0 Release | Inkling 2 Mini on AMD Radeon'
date: '2026-12-02'
tags:
  - zinc
  - releases
  - inkling-2-mini
  - amd
  - rocm
  - vulkan
  - intel-arc
keywords:
  - ZINC 0.2.0 release
  - Inkling 2 Mini AMD Radeon
  - Inkling 2 Mini RX 9070 XT
  - Inkling 2 Mini Radeon AI PRO R9700
  - Intel Arc Pro B70 local inference
excerpt: 'ZINC 0.2.0 ships Linux ROCm and Vulkan binaries. Here is what changed for Inkling 2 Mini on the RX 9070 XT and R9700, with llama.cpp comparisons and commands to try it.'
seoDescription: 'Install ZINC 0.2.0 on Linux. See Inkling 2 Mini on RX 9070 XT and Radeon AI PRO R9700, ROCm and Vulkan benchmarks, DSpark, and Intel Arc support.'
---

ZINC 0.2.0 is out for Linux with ROCm and Vulkan binaries. **Inkling 2 Mini Q4_0** is our starting model for the 16 GB Radeon RX 9070 XT and the 32 GB Radeon AI PRO R9700. The Vulkan archive also passed qualification on the Intel Arc Pro B70 with a separate set of GGUF models. [Download ZINC 0.2.0](https://github.com/zolotukhin/zinc/releases/tag/v0.2.0)

On the RX 9070 XT, the Inkling checkpoint takes about 13.9 GiB before allocating context or runtime buffers. The file holds 24 layers. The middle 12 run three times, so one generated token makes 48 layer visits. Every visit has its own attention and short-convolution history. The ROCm changes batch attention projections and recurrent launches during prompt processing. During DSpark verification, the target model reuses rows it has already normalized. [Exact Q4_0 GGUF](https://huggingface.co/codegood/Inkling-2-Mini-GGUF/blob/7d95146e8e432955d714c17db9a3d9703cd53263/Inkling-2-Mini-Q4_0.gguf) · [Inkling implementation and tests](/blog/2026-11-26-inkling-2-mini-amd-rx-9070-xt-radeon-ai-pro-r9700-benchmarks/)

## Prefill and decode on the RX 9070 XT and R9700

The incident-analysis request had 336 prompt tokens and generated 128. On December 1 we ran the linked development builds of ZINC and llama.cpp as reusable servers on each card, with the same GGUF, a 4,096-token context, F16 KV, and one active request. Each cell is the median **prefill / decode** in tokens per second across three measured requests after a warmup. Drafting was off in all four pairs. [ZINC benchmark source](https://github.com/zolotukhin/zinc/commit/8e4845c8f54ed23f82125a6cb72a17ca5b9e33f7) · [llama.cpp benchmark source](https://github.com/ggml-org/llama.cpp/commit/5b1ba66b59ef0e53d614ef525e6c1541855d3ca2)

| GPU                 | Backend on both engines | ZINC prefill / decode | llama.cpp prefill / decode |
| ------------------- | ----------------------- | --------------------: | -------------------------: |
| RX 9070 XT          | ROCm                    |        843.05 / 76.78 |              92.04 / 47.51 |
| RX 9070 XT          | Vulkan                  |        322.65 / 35.75 |             467.23 / 51.47 |
| Radeon AI PRO R9700 | ROCm                    |        830.95 / 81.62 |             251.70 / 55.21 |
| Radeon AI PRO R9700 | Vulkan                  |        297.87 / 34.09 |             622.54 / 46.77 |

<figure class="diagram-card diagram-wide">
  <img src="/blog/zinc-0-2-0/inkling-2-mini-rocm-benchmarks.png" width="1200" height="840" loading="lazy" decoding="async" alt="Matched Inkling 2 Mini ROCm benchmark bars for the RX 9070 XT and R9700 showing ZINC and llama.cpp prefill and decode with drafting off" />
  <figcaption>ROCm medians for the incident-analysis workload. The table also includes the paired Vulkan runs. <a href="/blog/zinc-0-2-0/inkling-2-mini-rocm-benchmarks.png">Open the full-size chart</a>.</figcaption>
</figure>

The backend choice mattered on both cards. ZINC led the ROCm pairs for prompt processing and generation. llama.cpp led the Vulkan pairs. With drafting off, the full R9700 ROCm request took 1.97 seconds in ZINC and 3.64 seconds in llama.cpp. With DSpark enabled on both ROCm servers, the RX 9070 XT measured **82.81 versus 30.54 tok/s**, and the R9700 measured **81.26 versus 51.49 tok/s**. On this request, DSpark helped ZINC on the 9070 XT, while the R9700 was slightly quicker with drafting off. The remaining workloads, build hashes, and request latency are in the dashboard. [Matched Radeon benchmarks](/zinc/benchmarks/#rdna-rocm)

## A context meter for the conversation you are actually running

In a check of the published binaries, we asked Inkling for the capital of France. It used every token of a 32-token output allowance before it showed a visible answer. With a 512-token allowance, both R9700 backends returned Paris, and their streamed and buffered answers matched. The browser composer now shows the active context limit and the server-reported token count and percentage after each completed reply. On ROCm those limits also update across the health and model API endpoints when you switch models. [Browser chat guide](/zinc/docs/running-zinc/)

On the same final archives, each backend accepted a **4,064-token prompt in a 4,096-token window**, generated 16 more tokens, and recovered after rejecting an oversized request. A separate ROCm test asked why a database flushes its write-ahead log before writing a dirty page. DSpark and ordinary greedy decoding returned the same answer and the same 409-token completion count. [Inkling checks on the published R9700 archives](/zinc/validation/inkling-0.2.0-r9700.json)

Longer windows have their own results. In earlier development tests, the 9070 XT recovered three planted tags from 10,929 input tokens in a 16,384-token window. On the R9700, a 62,591-token prompt yielded all three planted codes, while a different 64,870-token prompt yielded none. Available memory tells you whether the window fits. Retrieval tests tell you what the model can find inside it. [Long-context measurements on both Radeon cards](/blog/2026-11-26-inkling-2-mini-amd-rx-9070-xt-radeon-ai-pro-r9700-benchmarks/#how-far-32-gb-goes-on-the-r9700)

## Two larger models on the 16 GB RX 9070 XT

The release also includes the reduced-memory ROCm path for **Qwen 3.8 27B** and **Muse Glimmer 30B** in Q4_K_M. Their input embeddings stay in the memory-mapped GGUF while decoder and output weights stay on the GPU. That makes room for a 2,048-token context and one request slot on the 9070 XT. Muse Glimmer also keeps earlier attention state intact across prefill batches. [RX 9070 XT setup and model IDs](/zinc/docs/rocm/#larger-models-on-the-rx-9070-xt)

## Install ZINC 0.2.0 on Linux

On AMD RDNA4, install the ROCm prerequisites, download the pinned installer, and choose the ROCm build. Start Inkling with one request slot and its 4,096-token context. [ROCm requirements](/zinc/docs/rocm/#runtime-prerequisites)

```bash
curl -fL https://github.com/zolotukhin/zinc/releases/download/v0.2.0/install.sh -o install.sh
# Review install.sh before running it.
ZINC_VERSION=v0.2.0 ZINC_BACKEND=rocm bash install.sh
export PATH="$HOME/.local/bin:$PATH"

zinc --check
zinc model pull inkling-2-mini-q4-0
zinc chat --model-id inkling-2-mini-q4-0 --context 4096 --parallel 1
```

For Intel Arc Pro B70, set `ZINC_BACKEND=vulkan` when you run the same installer and start with `qwen35-9b-q4k-m`. On AMD RDNA4 Vulkan, use that archive and set `RADV_PERFTEST=coop_matrix` before starting ZINC. Apple Silicon users can build the Metal preview. [Intel setup](/zinc/docs/intel-gpu-reference/) · [Apple Silicon setup](/zinc/docs/getting-started/#build-from-source)

Pi and Hermes Agent can connect to ZINC’s local API. Their setup helpers read the active model and its context limit from the server and save project-specific settings. For a coding agent, choose a tool-capable model and leave space for the instructions and tool results. [Pi setup](/zinc/docs/pi/) · [Hermes Agent setup](/zinc/docs/hermes/)

## What passed before publication

The exact Linux archives passed 20 model and backend combinations across R9700 ROCm, R9700 Vulkan, and Intel Arc Pro B70 Vulkan. Those checks cover tokenizer agreement, greedy inference, streaming, cancellation, model reloads, and the configured context. After publishing, we downloaded all nine assets, verified their bytes against the approved bundle, and clean-installed both archives. [Public release validation](/zinc/validation/release-candidate-0.2.0.json) · [Publication checks](https://github.com/zolotukhin/zinc/actions/runs/47040409823)
