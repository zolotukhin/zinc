---
title: 'Qwen4 35B-A3B on AMD RDNA4: bringing it up on the Radeon AI PRO R9700'
seoTitle: 'Qwen4 35B-A3B on AMD Radeon AI PRO R9700 | ROCm and MTP'
date: '2026-12-11'
tags:
  - zinc
  - qwen4
  - qwen4-35b-a3b
  - amd
  - rdna4
  - r9700
  - radeon-ai-pro-r9700
  - rocm
  - moe
  - speculative-decoding
  - long-context
  - llama-cpp
  - gguf
  - benchmarks
  - llm-inference
keywords:
  - Qwen4 35B-A3B
  - Qwen4 35B-A3B AMD
  - Qwen4 35B-A3B RDNA4
  - Qwen4 35B-A3B Radeon AI PRO R9700
  - Qwen4 35B-A3B RX 9070 XT
  - Qwen4 ROCm
  - Qwen4 GGUF Q4_K_M
  - Qwen4 MTP speculative decoding
  - Qwen4 llama.cpp comparison
excerpt: 'Qwen4 35B-A3B runs on the 32 GB Radeon AI PRO R9700 with the ZINC ROCm backend. How the new architecture was brought up, checked against llama.cpp, sped up with MTP, and freed from a ROCm library bug.'
seoDescription: 'Run Qwen4 35B-A3B Q4_K_M on AMD RDNA4 with ROCm. Radeon AI PRO R9700 results against llama.cpp, MTP speculative decoding, 64K context, and RX 9070 XT limits.'
faqs:
  - question: 'Can the AMD Radeon RX 9070 XT run Qwen4 35B-A3B?'
    answer: 'Not in ZINC today. The Q4_K_M puts about 21 GB of weights and a 2 GB MTP block on the GPU, more than the 16 GB card holds before any context. On the 16 GB RX 9070 XT, start with Inkling 2 Mini or Qwen 3.5 9B, or run Qwen 3.8 27B with a 2,048-token context on the reduced-memory path.'
  - question: 'How much VRAM does Qwen4 35B-A3B need?'
    answer: 'Plan for a 32 GB card such as the Radeon AI PRO R9700. ZINC keeps the 11.5 GB n-gram table in the memory-mapped file, so leave that much system RAM for the page cache. At the default 65,536-token context, a 59,236-token prompt peaked at 30.5 GiB of the 31.9 GiB the R9700 reports. With -c 131072, a 126,931-token prompt recalled a passphrase at a 31.6 GiB peak, and prompts processed 15 to 17% slower because less memory is left for cached F16 weights. A 262,144-token window does not fit.'
  - question: 'How fast is Qwen4 35B-A3B on the Radeon AI PRO R9700?'
    answer: 'In the December 12 benchmark of ZINC 0.3.0 on ROCm 10.2.0 with drafting off, ZINC decoded at 121.1 to 122.0 tok/s against 70.3 to 70.8 tok/s for llama.cpp 2ce91a90 on the same GGUF, and processed four short prompts 2.5 to 2.9 times faster. With each engine drafting 3 tokens from the MTP block, ZINC decoded at 171 to 198 tok/s against 116 to 129, with the same text as its plain greedy decoding. A development build reached 230 tok/s on a coding prompt.'
  - question: 'Does MTP speculative decoding change Qwen4 output in ZINC?'
    answer: 'Not in the tested server runs: every response matched plain greedy decoding byte for byte. Normal verifies use the same arithmetic as single-token decode. Long drafts copied from the context verify through the prefill kernels and can resolve a near tie differently. ZINC_MTP_LOOKUP_MAX=7 keeps every verify on the exact path.'
  - question: 'Which Qwen4 GGUF does ZINC use?'
    answer: 'The managed ID qwen4-35b-a3b-q4k-m pins the ggml-org Qwen4-35B-A3B Q4_K_M, published as three split parts, plus its separate Q8_0 MTP block. zinc model pull merges the parts into one model.gguf the way llama-gguf-split --merge does, checks the SHA256, and installs mtp.gguf beside it. The download is 34.9 GB.'
  # TODO(release): update availability when 0.3.0 ships
  - question: 'Is Qwen4 35B-A3B in ZINC 0.2.0?'
    answer: 'No. The v0.2.0 archives predate it. Build ZINC from main with -Dbackend=rocm on ROCm 10.2.0. The next release will include it.'
---

Qwen4 35B-A3B keeps about a third of its Q4_K_M file off the GPU, on purpose. Of the 32.9 GB GGUF, 11.5 GB is an n-gram hash table, and each token reads only 16 rows of it. ZINC leaves that table in the memory-mapped file and moves the rest to the card: about 21 GB of weights, plus a 2 GB block for multi-token prediction (MTP). That split is why the model runs on the 32 GB Radeon AI PRO R9700 with a 64K context, and why it does not fit on the 16 GB RX 9070 XT.

On December 12 we benchmarked ZINC 0.3.0 on the R9700 under ROCm 10.2.0 with speculative decoding off in both engines. ZINC's HIP/ROCm backend decoded at **121.1–122.0 tok/s** against **70.3–70.8 tok/s** for llama.cpp's HIP build on the same GGUF, and processed four short benchmark prompts 2.5–2.9× faster. With the model's own MTP block drafting tokens, a development build reached **230 tok/s** on a coding prompt, with the same text as plain greedy decoding.

Below is how it got there, including a rare wrong answer that turned out to be a ROCm library bug. To run it now, skip to [the commands](#run-qwen4-35b-a3b-on-amd-rdna4).

## Qwen4 35B-A3B against llama.cpp on the R9700

Each cell shows the median **prefill / decode** in tokens per second from three measured requests after one warmup. Both engines ran as reusable single-slot servers on the same Radeon AI PRO R9700 (32 GB, 576 GB/s) with the same Q4_K_M file, an F32 KV cache, a 4,096-token context, and drafting off. The baseline is llama.cpp master 2ce91a90 built for HIP; both ran on ROCm 10.2.0. These December 12 figures replace a December 11 run that shared the host's CPU with other jobs, which had cut llama.cpp's Qwen4 prompt rates by 13–16%. [Benchmark dashboard](/zinc/benchmarks/#rdna-rocm) · [llama.cpp source](https://github.com/ggml-org/llama.cpp/commit/2ce91a907516f72be176f3bd9eb39a578b033060) · [ZINC 0.3.0 source](https://github.com/zolotukhin/zinc/commit/40933f72c49b6536c77063e65ec8d3f957bac9d5)

| Workload          | Prompt → output tokens |       ZINC ROCm | llama.cpp ROCm | ZINC decode lead |
| ----------------- | ---------------------: | --------------: | -------------: | ---------------: |
| Quick Chat        |                69 → 96 | 1,811.0 / 121.5 |   656.5 / 70.8 |           +71.7% |
| Coding Review     |              194 → 160 | 3,469.9 / 121.7 | 1,393.9 / 70.4 |           +72.9% |
| Incident Context  |              360 → 128 | 4,797.8 / 121.1 | 1,662.0 / 70.3 |           +72.1% |
| Long Coding Draft |               91 → 256 | 2,217.9 / 122.0 |   820.2 / 70.7 |           +72.6% |

The Quick Chat request took 0.83 s end to end in ZINC and 1.45 s in llama.cpp. These prompts are short, so their prefill rates sit far below the long-prompt figures later in this post: ZINC finished the 69-token prompt in about 38 ms.

With drafting on, each engine's MTP head drafted 3 tokens per step from the same Q8_0 MTP block, which llama.cpp loads as its draft model. ZINC decoded these four requests at 170.8, 198.3, 175.3 and 197.4 tok/s, and llama.cpp at 115.8, 119.4, 116.3 and 129.3. ZINC's text was byte-identical to its drafting-off output on all four; llama.cpp's changed on all four, so the dashboard gives those rows no ratio.

## What is new in Qwen4 35B-A3B

Qwen4 keeps the hybrid decoder of Qwen 3.5 and 3.6: Gated DeltaNet layers, full attention in every fourth block, and a mixture of 256 experts plus a shared expert, with eight experts routed per token. The GGUF architecture name is `qwen4exp`. For an inference engine, four things are new. [Model page](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [Q4_K_M GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11)

- **Hyper-connections.** Each token carries four residual streams instead of one. Small low-rank mixers, stored in BF16, combine them in place of the usual pre-norms.
- **Per-layer n-gram embedding (PLE).** One layer adds an embedding found by hashing the current token with its predecessors. The hash picks 16 rows of an 11.5 GB IQ4_NL table, and it runs on the CPU.
- **QSA sparse attention.** Past 2,051 tokens, the full-attention layers stop reading every earlier key. An indexer pools keys into four-key blocks, scores the blocks with four query heads, and keeps the best 512 blocks for each token.
- **A separate MTP block.** The multi-token prediction layer ships as its own Q8_0 GGUF, so a runtime can load the model without it.

Because the PLE hash runs on the CPU, the table never has to reach VRAM. Its cost showed up elsewhere: page faults on freshly hashed rows added up to 0.7 ms to some speculative verify passes. A background thread now reads one byte from every page of the table at load, in about 530 ms that overlap prefill. `MADV_POPULATE_READ` was the obvious tool, but it held the memory-map lock long enough to stall `hipMalloc` and cost 50–120 ms of short-prompt prefill. [PLE prefaulting](https://github.com/zolotukhin/zinc/pull/152)

## Downloading the Qwen4 GGUF: 35 GB in three parts

ggml-org publishes the Q4_K_M as three split GGUF files. ZINC's cache stores one `model.gguf` per model, so `zinc model pull` builds the merged header from range requests, then streams each part's tensor data into a single file, byte for byte as `llama-gguf-split --merge` writes it. Nothing is staged twice on disk, and the result must match a pinned SHA256, the same hash as llama.cpp's own merge.

The first full pull died at 86%, exactly where the second part ends. A reused keep-alive HTTP connection had sat idle through that entire part. ZINC now opens a fresh connection for each transfer and resumes a dropped one with a range request at the first missing byte. A from-scratch pull of all 34.9 GB, MTP block included, then finished in 369 seconds on our test node. [Split downloads and resumable pulls](https://github.com/zolotukhin/zinc/pull/154)

## Checking Qwen4 against llama.cpp is a statistical test

The usual first check for a port is to greedy-decode a prompt in llama.cpp and in the new engine, then compare tokens. For Qwen4 that test fails between llama.cpp builds. On 60 prefixes of 25–1,500 tokens, llama.cpp's GPU and CPU builds chose the same top token on 57. A last-bit rounding difference can change which eight experts the router picks, and the recurrent state carries the difference forward. After the first different token, the two runs are continuing different texts.

So the bar became statistical: for each prefix, does ZINC's top token match llama.cpp's, and how far apart are their log probabilities? For the release check, ZINC on ROCm 10.2.0 scored 300 prefixes, one every five tokens of a 1,500-token text, against llama.cpp `2ce91a90`. Batched prefill chose llama.cpp's top token on 282 of them (94%). On the 259 positions where llama.cpp's top token led by more than one nat, it agreed on 255. The mean |Δlogprob| was 0.11 and the median 0.005. ZINC's token-by-token F32 decode path scored 284 of 300, so the batched kernels add almost nothing to the disagreement.

| ZINC path, 300 prefixes         | Top-1 matches | Confident positions | Mean \|Δlogprob\| | Max \|Δlogprob\| |
| ------------------------------- | ------------- | ------------------- | ----------------- | ---------------- |
| Batched prefill (default)       | 282           | 255 / 259           | 0.111             | 4.42             |
| Batched, F32 expert activations | 283           | 259 / 259           | 0.069             | 1.80             |
| Token-by-token decode           | 284           | 256 / 259           | 0.073             | 1.69             |

The default prefill quantizes each token's activations to 8 bits in blocks of 32, then multiplies them against the 4-bit expert weights with RDNA4's int8 WMMA instructions. The matrix-vector kernels, which keep the activations in F32, halve the largest deviations and bring the mean to the decode path's level. Top-1 agreement barely moves, and prompt processing runs six times slower, so the tensor-core path stays the default. Each disagreement we inspected was a near-tie or a position where the paths also disagreed with each other. A bisect showed the batched logits unchanged since the first Qwen4 commit.

QSA needed one more step. At the default budget of 512 blocks, so many keys survive that a wrong block choice barely moves the logits. Both engines can shrink the budget: llama.cpp with `--override-kv qwen4exp.attention.indexer.top_k=int:16`, and ZINC with `ZINC_QWEN4_QSA_TOP_K=16`. With only 16 keys to keep, a selection bug has nowhere to hide. ZINC's selected blocks matched llama.cpp's exactly in 18 of 20 layer-and-token dumps. The other two differed by one block with a near-tied score. [Qwen4 on ROCm](https://github.com/zolotukhin/zinc/pull/148)

The same bar judged every speed change after that. Block-sparse prefill attention moved top-1 agreement from 80 to 78 of 92 checked positions. The two paths flipped different positions, and neither was systematically closer. The next prefill round left the log probabilities bit-identical. [Block-sparse QSA parity](https://github.com/zolotukhin/zinc/pull/162)

## Decode: fewer launches, an exact LM head, then MTP

The first working build was dispatch-bound at 987 kernel launches per token. On the R9700, each dependent launch costs about 3.3 µs of GPU time, more than some of these kernels spend on actual work at decode sizes. Merging the expert, router, and SSM projection launches, among other changes, brought a token down to 617, and CLI decode rose from 87 to 113 tok/s. Running each SSM layer's convolution, scan, and gated norm as one launch later removed 60 more. [Fused SSM step](https://github.com/zolotukhin/zinc/pull/151)

The largest single read in a decode step is the LM head: 248,320 vocabulary rows of 2,048 Q8_0 weights, about 0.54 GB, or 0.86 ms of an 8.5 ms step. ZINC's ROCm engine decodes greedily, so it needs the winning token, not every logit. It now scores all rows against a 305 MiB 4-bit copy of the head, and the Cauchy–Schwarz inequality bounds how far each 4-bit score can be from the exact logit. Only rows whose bound still reaches the winner's exact logit get rescored at full precision, a median of 14 per token. The chosen token is provably the full head's, the head went from 889 to 556 µs, and plain decode rose from 118.5 to 122.9 tok/s with identical text. [Exact 4-bit LM head pre-pass](https://github.com/zolotukhin/zinc/pull/153)

Then MTP. The MTP block proposes the next tokens from the target's residual streams at about 0.58 ms per draft, and the target verifies the proposals in one batch. The draft count adapts and settles near three, because acceptance falls off quickly after the third draft. Two changes made verification cheap without changing the answer:

- **Decode arithmetic for every row.** Each multi-token kernel reads a weight once for all rows but keeps single-token decode's arithmetic for each row. A four-token verify dropped from 25.3 to 13.7 ms.
- **Experts grouped by expert.** A five-token verify routes 40 token-expert pairs to about 23 distinct experts. The expert kernel was limited by dequantization arithmetic, not memory, so ZINC now dequantizes each weight slice once for every token routed to it. The router and expert kernels went from 162 to 143 µs per layer.

When a reply repeats earlier text, as when it returns an edited file, ZINC drafts by copying from the context instead of running the MTP head, and it verifies up to 64 tokens at once. [MTP drafting](https://github.com/zolotukhin/zinc/pull/149) · [Grouped verify](https://github.com/zolotukhin/zinc/pull/152) · [Prompt lookup](https://github.com/zolotukhin/zinc/pull/150)

| Prompt, 256 greedy tokens           | ZINC, drafting off | ZINC MTP | llama.cpp MTP + n-gram |
| ----------------------------------- | -----------------: | -------: | ---------------------: |
| Code                                |              121.5 |    230.0 |                  137.2 |
| Math                                |              121.3 |    234.7 |                  138.5 |
| Explain                             |              121.5 |    212.7 |                  120.0 |
| Story                               |              121.6 |    136.7 |                   85.7 |
| Edit: return a file with one rename |              119.8 |      808 |                  697.8 |
| Edit: change every method           |              120.0 |      322 |                  242.5 |

These are development measurements in tok/s on the R9700, not the matched benchmark suite: one request at a time through the server API with thinking off, best of three runs for ZINC and best of two for llama.cpp. llama.cpp ran `--spec-type draft-mtp,ngram-simple --spec-draft-n-max 3` with the same Q8_0 MTP block, and decoded at 70.9 tok/s without drafting. Every ZINC response matched plain greedy decoding byte for byte. Free-form prose accepts fewer drafts, so the story prompt gains least.

Two caveats. llama.cpp's `ngram-mod` mode reached 1,002 tok/s on the first edit, but only when the identical request repeated, because it caches across requests. And in one 512-token CLI run of the second edit, long copied drafts, which verify through the prefill kernels, worded two near-tied docstrings differently from plain decoding. `ZINC_MTP_LOOKUP_MAX=7` keeps every verify on the exact path. [LM-head measurements](https://github.com/zolotukhin/zinc/pull/153) · [llama.cpp speculative baselines](https://github.com/zolotukhin/zinc/pull/150)

## Prefill: skip what QSA already discarded

Past 2,051 tokens, the first prefill path multiplied every query against the whole KV cache through hipBLAS and masked out the unselected blocks afterward, so most of its work landed on keys QSA had already thrown away. The block-sparse path gives each 16-token tile of queries only the blocks its tokens can see and runs a WMMA flash-attention kernel over them. Indexer scoring moved to WMMA too, from 770 to 90 ms at 32K tokens.

At 61,440 tokens, warm prefill went from 2,582 to 5,230 tok/s; llama.cpp's HIP build measured 2,446 tok/s at that length. Through the server, a 54.7K-token prompt with needles at 5%, 50%, and 90% depth finished prefill in 10.6 s instead of 20.5 s, and the model still retrieved all three. [Block-sparse QSA prefill](https://github.com/zolotukhin/zinc/pull/162)

The next round added 17–25% while keeping the log probabilities bit-identical. The surprise was the delta-net scan, the recurrence inside the Gated DeltaNet layers. It had been described as latency-bound, but it was limited by LDS bandwidth, the GPU's on-chip shared memory: every lane loaded the same q and k values with broadcast `ds_load_b128` instructions. Each lane now loads its own float4 and receives the rest from neighboring lanes through DPP `row_share` broadcasts. The scan went from 92 to 61 ms per 4K prompt, and prefill at 4,096 tokens rose from 5,971 to 7,462 tok/s, against 3,184 for llama.cpp in the earlier block-sparse run.

Not every idea worked. A second HIP stream for independent GEMMs lost 7% at 4K: once two queues were active, every gap between launches grew from about 5 µs to 15–20 µs. [Prefill follow-up](https://github.com/zolotukhin/zinc/pull/163)

## The last bug was in hipBLASLt

One problem remained. Rerunning the same short prompt in the same process sometimes produced slightly different log probabilities, and once in a while a response derailed. On a model this sensitive, that looks like chaos, and a statistical parity check cannot see a 1-in-5,000 event. A repeat test can: run the same prefill hundreds of times and count the results that differ.

The first suspect, recorded in the prefill follow-up, was ZINC's grouped expert GEMM, which fills each expert's bucket in atomic order. The cause was in a library. ROCm 7.2.4 ships hipBLASLt 1.2.2. For some short-prompt shapes, it splits an F16→F32 GEMM along K and sums the parts through extra buffers (GSU with a MultipleBuffer reduction). When a GEMM of a different shape had just run, some of those calls returned garbage tiles, with values up to 1e8 or NaN. In Qwen4 this hit about 1 in 5,000 shared-expert projections for prompts of 200–240 tokens, the size of an ordinary chat prompt. A standalone program outside ZINC reproduced it: 3 bad results in 1,000 calls on ROCm 7.2.4, and none in 1,000 on ROCm 10.2.0.

ROCm 10.2.0, with hipBLASLt 1.5.0, fixed it on the R9700:

- 0 of 400 repeated prefills differed, against 12 of 400 on 7.2.4.
- Prefill was 7% faster at 256 tokens and within 0.5% at 1K and 4K.
- Decode stayed at 122 tok/s, and MTP output matched plain greedy decoding in 6 of 6 cases.
- Agreement with llama.cpp stayed within the noise band.

ZINC source builds and future releases now target ROCm 10.2.0. On Ubuntu 24.04, the package for the R9700 and RX 9070 series is `amdrocm-core-dev10.2-gfx1201`. If you must stay on 7.2.x, start ZINC with `TENSILE_AUTO_GSU_ALGO=1`. It selects a reduction without the garbage tiles at no measured speed cost, though rounding still varies slightly from run to run. hipBLASLt reads the variable when it loads, so set it in the environment that launches ZINC. [ROCm 10.2.0 qualification](https://github.com/zolotukhin/zinc/pull/165) · [ROCm 7.2.x note](/zinc/docs/rocm/#rocm-7-2-x)

## Run Qwen4 35B-A3B on AMD RDNA4

Qwen4 35B-A3B is in ZINC builds from `main` with the ROCm backend. The v0.2.0 archives predate it, and the next release will include it. <!-- TODO(release): update availability when 0.3.0 ships --> You need a 32 GB card such as the Radeon AI PRO R9700, ROCm 10.2.0, and about 11.5 GB of free system RAM for the page cache. [ROCm prerequisites](/zinc/docs/rocm/#runtime-prerequisites)

```bash
git clone https://github.com/zolotukhin/zinc.git
cd zinc
ROCM_PATH=/opt/rocm ./scripts/zig.sh build -Dbackend=rocm -Doptimize=ReleaseFast
./zig-out/bin/zinc model pull qwen4-35b-a3b-q4k-m
./zig-out/bin/zinc chat --model-id qwen4-35b-a3b-q4k-m --parallel 1
```

`zinc chat` starts browser chat and the OpenAI-compatible API at `http://127.0.0.1:9090/v1` together. Use `zinc serve` with the same arguments for the API alone.

- **Context.** The managed ID defaults to 65,536 tokens, the minimum Hermes Agent accepts. A 59,236-token prompt in that window recalled a passphrase from its first pages and peaked at 30.5 GiB of the R9700's 31.9 GiB. ZINC holds 25.5 GiB after loading at 64K and 28.5 GiB at 128K; prefill scratch and cached F16 weights use the rest. Pass `-c 131072` for a 128K window: a 126,931-token prompt recalled a passphrase from its first pages, and a 125,531-token prompt generated 5,000 more tokens. With less memory left for cached weights, prompts of 4K to 60K tokens prefill 15–17% slower than at 64K, while decode speed is unchanged. A 262,144-token window does not fit.
- **MTP.** Drafting is on by default. `ZINC_MTP=0` turns it off, and `ZINC_MTP_SIDECAR=off` skips loading the block.
- **Serving.** One request slot. `enable_thinking: true` sets the template's reasoning effort to `high`. The ROCm server returns the reasoning inline in `content`, ending at `</think>`.
- **Other backends.** Vulkan, Metal, and CUDA builds cannot run Qwen4, and `zinc model pull` on them stops before downloading anything.

[Qwen4 setup guide](/zinc/docs/rocm/#qwen4-35b-a3b)

The [Hermes Agent](/zinc/docs/hermes/), [OpenCode](/zinc/docs/opencode/), [OpenClaw](/zinc/docs/openclaw/), and [Pi](/zinc/docs/pi/) guides list Qwen4 as the R9700 server option. Testing them exposed one client-side limit: the OpenClaw and Pi setup helpers capped replies at 1,024 and 2,048 tokens, which cut a whole-file `write` tool call in half. ZINC returned the truncated call as text rather than executing it, so the edit never happened. Both helpers now default to the smaller of 4,096 tokens and a quarter of the context. We are not publishing an agent pass rate for Qwen4 yet: those runs used an ad hoc harness, and Qwen4 misses a required trailing newline on OpenClaw's official receipt check. [Helper output budgets](https://github.com/zolotukhin/zinc/pull/156)

The catalog also pins a community abliterated build, `qwen4-35b-a3b-abliterated-ud-q4k-m`. It runs on ROCm with a 32 GB card and is neither benchmarked nor a recommended default. [Community fine-tunes](/zinc/docs/rocm/#community-fine-tunes)

### Can the RX 9070 XT run Qwen4 35B-A3B?

Not today. Even an 8K window peaked at 26.4 GiB at load on the R9700, and ZINC has no reduced-memory path for Qwen4. On the 16 GB RX 9070 XT, start with [Inkling 2 Mini Q4_0](/blog/2026-11-26-inkling-2-mini-amd-rx-9070-xt-radeon-ai-pro-r9700-benchmarks/) or Qwen 3.5 9B. The 0.2.0 reduced-memory path also runs Qwen 3.8 27B and Muse Glimmer 30B with a 2,048-token context and one request slot. [RX 9070 XT setup](/zinc/docs/rocm/#larger-models-on-the-rx-9070-xt)
