---
title: 'ZINC 0.4.0 gives Qwen4 35B-A3B a 256K context on one Radeon AI PRO R9700, and adds zinc upgrade'
seoTitle: 'ZINC 0.4.0 Release | Qwen4 256K Context and zinc upgrade'
date: '2026-12-14'
tags:
  - zinc
  - releases
  - qwen4
  - qwen4-35b-a3b
  - amd
  - rocm
  - r9700
  - long-context
  - kv-cache
  - speculative-decoding
  - vulkan
  - intel-arc
keywords:
  - ZINC 0.4.0 release
  - zinc upgrade
  - Qwen4 35B-A3B 256K context
  - Qwen4 262144 token context AMD
  - Qwen4 35B-A3B Radeon AI PRO R9700
  - Q8 KV cache Qwen4
excerpt: 'ZINC 0.4.0 gives Qwen4 35B-A3B a 262,144-token context by default on one 32 GB Radeon AI PRO R9700, decodes faster deep into long prompts, and adds zinc upgrade. Here are the Qwen4 numbers and the commands to upgrade.'
seoDescription: 'Upgrade to ZINC 0.4.0: Qwen4 35B-A3B serves a 256K context on one 32 GB Radeon AI PRO R9700. Long-context prefill and decode numbers, and zinc upgrade.'
---

ZINC 0.4.0 is out for Linux, with a HIP / ROCm archive for AMD and a Vulkan archive for Intel Arc. **Qwen4 35B-A3B Q4_K_M** now serves **262,144 tokens by default** on the 32 GB Radeon AI PRO R9700, up from 65,536, and decodes faster deep into a long prompt. The release also adds **`zinc upgrade`**, so 0.4.0 is the last release you have to install by hand. [Download ZINC 0.4.0](https://github.com/zolotukhin/zinc/releases/tag/v0.4.0)

## Upgrade to 0.4.0

Stop any running ZINC server first. From 0.3.1 or earlier, which have no `zinc upgrade`, rerun the pinned installer once:

```bash
curl -fL https://github.com/zolotukhin/zinc/releases/download/v0.4.0/install.sh -o install.sh
# Review install.sh before running it.
ZINC_VERSION=v0.4.0 ZINC_BACKEND=rocm bash install.sh   # ZINC_BACKEND=vulkan for Intel Arc
zinc --version
```

From 0.4.0 on, ZINC updates itself:

```bash
zinc upgrade --check     # is a newer stable release out?
zinc upgrade             # install the latest stable release for this backend
zinc upgrade v0.4.0      # install a specific release instead
zinc upgrade --rollback  # return to the release that was active before
```

`zinc upgrade` downloads the chosen release's own `install.sh` over HTTPS and runs it with your installation's backend and directories. That installer checks the archive against the release's checksums, switches the executable and its runtime assets together, and keeps your cached models. The installer stays beside the installation, so `--rollback` works without a network connection. A source checkout or a Nix profile gets told how to update itself instead. Before 0.4.0, roll back with `bash install.sh --rollback`. [Upgrade and roll back](/zinc/docs/getting-started/#upgrade-or-roll-back)

A Qwen4 model you already pulled needs no new download: the managed id picks up the new default context the next time it loads.

## Qwen4 35B-A3B now serves 256K by default

`zinc chat --model-id qwen4-35b-a3b-q4k-m` and `zinc serve` now open a 262,144-token context without `-c`. Past 131,072 tokens, ZINC stores the KV cache as 8-bit blocks (Q8): 3.1 GiB at 262,144 tokens, where F32 would need 11 GiB and would not fit beside the weights. Up to 131,072 tokens the cache stays F32. `ZINC_KV_CACHE=f32` or `q8` picks one explicitly.

On the R9700 with the managed Q4_K_M model, ZINC holds 28.2 GiB after loading and peaks at 31.5 GiB, as the F16 weight cache for prompt processing fills what is free. Measured with two fresh servers per mode on main c42fd305, the last commit before 0.4.0's decode change below, with the prompt cache off:

| Measurement at the 262,144-token default         | Drafting off         | MTP drafting         |
| ------------------------------------------------ | -------------------- | -------------------- |
| Prefill a 257,999-token prompt                   | 5,241 tok/s (49.2 s) | 5,089 tok/s (50.7 s) |
| Prefill a 130,281-token prompt                   | 5,767 tok/s          | 5,620 tok/s          |
| Decode a 512-token reply after a 51-token prompt | 118 tok/s            | 167 tok/s            |
| Decode a 512-token reply after 257,999 tokens    | 96 tok/s             | 137 tok/s            |

- **Recall.** Three passphrases planted at 10%, 50% and 90% of the 257,999-token prompt were all recalled in each of 20 runs, and in each of 42 runs at 130,281 tokens.
- **Stability.** A 45-minute soak with prompt caching, sampling and drafting on served 354 mixed requests up to 258K tokens, including cancelled 258K prefills and concurrent clients, without an error or a failed health check. A prompt longer than the context is refused with HTTP 400.
- **Quality of the Q8 cache.** Deep in a long prompt, Q8's next-token distributions stay close to F32's: after a 116,000-token prefix, the KL divergence from F32 was 0.0004–0.0075 nats on code, agent transcripts and prose, and no change in the real next token's log-likelihood was more than two standard errors from zero. Against the BF16 model, Q8 moves mean KL divergence by at most 0.001. [Native context report](/zinc/docs/rocm-native-context/)
- **The cost.** In a separate A/B of the two cache formats with the same short prompt, Q8 decoded about 2% slower than F32 (119.1 against 121.6 tok/s for 512-token replies without drafting; the table's 118 is from the other run). Prompts up to 30K tokens prefill within 1% of 0.3.x's 64K default.

0.4.0 also reserves the buffers a long context needs when the server starts. A GPU shared with other work can now refuse at startup, with a message naming the shortfall, where 0.3.x started and a long prompt could then fall back to dense attention at a fraction of the speed. Pass `-c 65536` to keep 0.3.x's context and F32 cache. [Qwen4 memory, context and MTP](/zinc/docs/rocm/#qwen4-35b-a3b)

## Faster deep into a long prompt

Past 2,051 tokens, each Qwen4 attention layer picks which earlier blocks of the context a token attends to (QSA sparse attention). 0.4.0 makes that selection about 1.5 times faster in decoding and 25 times faster in prompt processing. At 239K tokens that made prompt processing about 12% faster and decoding about 5% faster.

Before, a long decoding row's selection ran as one workgroup on one of the R9700's 64 compute units. 0.4.0 spreads it over up to 32. With fresh servers alternated A B B A, 256-token replies after a 239,133-token prompt:

| Decode after 239,133 tokens | Before the split | 0.4.0       | Change |
| --------------------------- | ---------------- | ----------- | -----: |
| Drafting off                | 96.3 tok/s       | 103.5 tok/s |  +7.5% |
| MTP drafting                | 143.2 tok/s      | 151.5 tok/s |  +5.8% |

Both changes are exact: they select the same blocks, and the replies were byte-identical to the same build without them.

## Qwen4 against llama.cpp

Our latest matched comparison with llama.cpp was run on December 12 with 0.3.0. Both engines served the same GGUF from reusable single-slot servers on the same R9700 with ROCm 10.2.0, a 4,096-token context and an F32 KV cache. Each cell is the median **prefill / decode** in tokens per second over three requests after a warmup. [ZINC 0.3.0 source](https://github.com/zolotukhin/zinc/commit/40933f72c49b6536c77063e65ec8d3f957bac9d5) · [llama.cpp source](https://github.com/ggml-org/llama.cpp/commit/2ce91a907516f72be176f3bd9eb39a578b033060)

| Workload          | Prompt → output | ZINC, drafting off | llama.cpp, drafting off | ZINC, MTP drafting | llama.cpp, MTP drafting |
| ----------------- | --------------: | -----------------: | ----------------------: | -----------------: | ----------------------: |
| Quick Chat        |         69 → 96 |      1,811 / 121.5 |              657 / 70.8 |      1,793 / 170.8 |             595 / 115.8 |
| Coding Review     |       194 → 160 |      3,470 / 121.7 |            1,394 / 70.4 |      3,452 / 198.3 |           1,309 / 119.4 |
| Incident Context  |       360 → 128 |      4,798 / 121.1 |            1,662 / 70.3 |      4,742 / 175.3 |           1,573 / 116.3 |
| Long Coding Draft |        91 → 256 |      2,218 / 122.0 |              820 / 70.7 |      2,200 / 197.4 |             753 / 129.3 |

With drafting off, ZINC decodes 1.7 times as fast as llama.cpp and processes these prompts 2.5–2.9 times as fast. With drafting on, both engines draft 3 tokens per step from the model's Q8_0 MTP block. Drafting left ZINC's greedy replies byte-identical on all four prompts and changed llama.cpp's on all four, so the dashboard gives those columns no ratio.

These prompts are short and the context is 4,096 tokens, so they exercise neither 0.4.0's QSA changes, which start at 2,051 tokens, nor its Q8 default, which starts past 131,072. We have not rerun the matched comparison on 0.4.0. [Matched ROCm benchmarks](/zinc/benchmarks/#rdna-rocm)

## Also new since 0.3.0

0.3.1 shipped yesterday without a post of its own. 0.4.0 includes it:

- **Qwen4 samples on ROCm.** The server honors `temperature`, `top_p`, `top_k`, `repetition_penalty` and `seed`, where 0.3.0 decoded every request greedily. Sampling finds the exact top k on the GPU and costs a few percent against greedy: 202.5 against 210.6 tok/s in BetterBench's weighted decode. Drafting samples exactly, so with the same `seed` a reply is the same with drafting on or off. [Sampling on ROCm](/zinc/docs/rocm/#sampling)
- **Drafting keeps its lead at long context.** Each draft is now verified through decode's own sparse attention. After a 120K-token prompt, drafting went from 2.3 times slower than plain decoding to 147–151 tok/s against 101.5.
- **The Vulkan archive is back**, and in 0.4.0 it is qualified on Intel Arc again, on the Arc Pro B70 with Mesa 26.3. That makes 0.4.0 the first release since 0.2.0 checked on Intel hardware.

## What passed before publication

The exact archives passed qualification on two machines: the HIP archive on the R9700 with ROCm 10.2.0, and the Vulkan archive on the Arc Pro B70. Qwen 3.5 9B, Qwen 3.6 27B and Qwen 3.8 27B each matched a llama.cpp reference on 48 of 48 greedy tokens at a 4,096-token context on both, and Qwen3 0.6B did the same at 2,048 tokens on the B70. Qwen4 35B-A3B and its 256K default are validated on `main`, with the measurements above, and are not release-qualification rows yet. After publishing, the workflow checked the release assets against the approved candidate and clean-installed them. [Release validation](https://github.com/zolotukhin/zinc/releases/download/v0.4.0/validation.json) · [Publication checks](https://github.com/zolotukhin/zinc/actions/runs/49199985223)

## Next: several Qwen4 requests on one card

Since 0.4.0, `main` can serve Qwen4 with `--parallel 2` to `8`. The requests decode together in one pass, and each gets the tokens it would get alone, bit for bit. On the R9700, eight 256-token replies after short prompts decode at over 330 tok/s in total, against about 120 for one request alone. Each request is slower, and slots do not draft, so one user is still better served by one slot. It will be in the next release. [Serving on ROCm](/zinc/docs/rocm/#qwen4-35b-a3b)

If you are new to ZINC, start with the [0.3.0 release post](/blog/2026-12-12-zinc-0-3-0-qwen4-35b-a3b-amd-radeon-r9700/) for the first-time install and the ROCm 10.2.0 requirement, and [how Qwen4 was brought up and checked against llama.cpp](/blog/2026-12-11-qwen4-35b-a3b-amd-radeon-ai-pro-r9700-rdna4/).
