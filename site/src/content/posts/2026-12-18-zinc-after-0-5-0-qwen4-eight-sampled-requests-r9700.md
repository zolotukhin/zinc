---
title: 'Since ZINC 0.5.0: eight Qwen4 requests at 466 tok/s on one Radeon AI PRO R9700, each with its own sampling'
seoTitle: 'ZINC after 0.5.0 | Eight Qwen4 Requests at 466 tok/s on the R9700'
date: '2026-12-18'
tags:
  - zinc
  - qwen4
  - qwen4-35b-a3b
  - amd
  - rocm
  - r9700
  - speculative-decoding
  - benchmarks
  - long-context
keywords:
  - ZINC 0.5.1
  - Qwen4 35B-A3B parallel requests
  - Qwen4 35B-A3B sampling several requests
  - Qwen4 35B-A3B Radeon AI PRO R9700 tok/s
  - ZINC vs llama.cpp ROCm R9700
  - local LLM serving several users AMD GPU
excerpt: 'ZINC now serves eight Qwen4 35B-A3B requests at 466 tok/s on one Radeon AI PRO R9700, 23% more than 0.5.0, and each request samples with its own settings. One request decodes 5% to 13% faster, and Qwen4 decodes twice as fast as llama.cpp with drafting off. These changes ship in 0.5.1.'
seoDescription: 'ZINC main serves eight Qwen4 35B-A3B requests at 466 tok/s on one Radeon AI PRO R9700, 23% more than 0.5.0, with per-request sampling. One request decodes 5-13% faster; Qwen4 decodes 2x llama.cpp without drafting.'
---

Since 0.5.0, ZINC's `main` branch serves **eight Qwen4 35B-A3B requests at 466.5 tok/s** in total on one 32 GB Radeon AI PRO R9700, **23% more** than 0.5.0 on the same card, measured the same way. Each of those requests now samples with its own temperature, top-p, top-k, repetition penalty and seed; 0.5.0 quietly decoded them all greedily. One request alone decodes 5% faster without drafting and 8% to 13% faster with it, and the longest prompts reach their first token 7% sooner. Against a fresh llama.cpp build, Qwen4 decodes **1.97 to 1.99 times as fast** with drafting off.

All of this ships in ZINC 0.5.1. Every decode change is exact: in our runs, every reply to a short prompt that 0.5.0 got right came back byte for byte the same. The one change that rounds differently is in long-prompt attention, described below.

## Try it now, or wait for 0.5.1

Once 0.5.1 is out, `zinc upgrade` installs it. To run the changes today, build `main` on a Linux machine with ROCm (the [ROCm guide](/zinc/docs/rocm/) lists the prerequisites):

```bash
git clone https://github.com/zolotukhin/zinc.git && cd zinc
ROCM_PATH=/opt/rocm ./scripts/zig.sh build -Dbackend=rocm -Doptimize=ReleaseFast
./zig-out/bin/zinc serve --model-id qwen4-35b-a3b-q4k-m --parallel 8
```

The managed Qwen4 model and its drafting sidecar are the same files as in 0.5.0, so nothing needs a new download.

## 0.5.0's slots ignored your sampling settings

`zinc serve --parallel N` in 0.5.0 decoded every request greedily. It accepted `temperature`, `top_p`, `top_k`, `repetition_penalty` and `seed`, dropped them, and reported `capabilities.sampling: false`. The 0.5.0 post did say that slots decode greedily, but a client that sent a temperature got no error, only a greedy reply. Our benchmark shows it plainly: at 2, 4 and 8 slots, 0.5.0's replies to sampled requests were byte for byte its greedy replies.

Now every slot has its own sampler, created when its request is admitted and freed when it ends, fails or is cancelled. A pass builds each sampled row's candidate list with that request's own settings and draws its token from that request's own generator. A seeded request therefore writes the same reply alone, beside up to seven others, and on the one-slot server. We checked 128 seeded replies at eight slots against one slot, and four target requests run beside 1, 3 and 7 others, with late joins and clients that disconnect mid-stream. Unseeded, 384 replies per setting at eight slots and at one gave statistically indistinguishable word distributions. Greedy rows are unchanged, bit for bit.

## Eight requests at once, against 0.5.0

We ran 0.5.0 and the current code ([`be6bea16`](https://github.com/zolotukhin/zinc/commit/be6bea16d383a42d92dfdac76cdfd65396d94a7f)) on the same R9700 with the managed Q4_K_M model, one after the other in one session. Every client streamed a 512-token reply after a 68- to 73-token prompt, all N at once, and the long-prompt row sent 3,239- to 4,314-token prompts for 256-token replies. The total counts the tokens all clients received per second of wall time while all N requests were decoding. Eight slots ran three times on each version, four and two slots once.

| Requests at once, setting                | 0.5.0       | Now   | Change |
| ---------------------------------------- | ----------- | ----- | ------ |
| 8, greedy                                | 379.5 tok/s | 466.5 | +22.9% |
| 8, temperature 0.7, top-p 0.95, top-k 20 | 378.1\*     | 468.1 | +23.8% |
| 8, temperature 1, top-k 64 (the default) | 375.3\*     | 459.1 | +22.3% |
| 8, greedy, after ~4,000-token prompts    | 384.7       | 444.1 | +15.4% |
| 4, greedy                                | 300.3       | 348.8 | +16.2% |
| 4, temperature 1                         | 300.4\*     | 342.8 | +14.1% |
| 2, greedy                                | 199.8       | 226.9 | +13.6% |
| 2, temperature 1                         | 197.5\*     | 225.0 | +13.9% |

\* 0.5.0 decoded these requests greedily.

The three runs at eight slots stayed within 5 tok/s of each other on both versions. Each of the eight requests now decodes at 57.6 tok/s, against 47.0 in 0.5.0. Sampling now costs nothing measurable at temperature 0.7 with top-k 20 and 1.6% at temperature 1 with the default top-k of 64. The greedy replies were byte for byte 0.5.0's at 2, 4 and 8 slots, and the seeded replies were the same whether two, four or eight requests ran together.

### A note on the 0.5.0 number

The 0.5.0 post gave 448.6 tok/s for eight requests. That number added up the server's own decode rate for each of the eight requests, which comes out higher than what the clients receive. Counted at the clients, as in the table above, 0.5.0 decodes eight requests at 379.5 tok/s. We should have quoted the client count then, and we quote it from now on.

## Where the eight-request time went

A slot pass decodes one token for each busy slot. Like one-token decode, it was bound by GPU launches more than by arithmetic. Four changes cut them:

- **Half the launches** ([#287](https://github.com/zolotukhin/zinc/pull/287)). Rows that QSA does not select keys for yet, the first 2,051 positions, ran decode's one-row attention launches, four or five per row and layer. They now run once per pass for every row. The HC combine, norm, down and up mix became one launch, and the mixer's input projections launch beside it. An eight-row pass went from 767 launches in 21.0 ms to 391 in 19.1 ms.
- **Chained launches** ([#290](https://github.com/zolotukhin/zinc/pull/290)). Most of those launches still waited for the previous one to drain. Now a consumer is launched early, and each of its blocks waits on a device counter until the producer's blocks are done. The fused mixer's BF16 down projection also keeps two rows in registers, so it reads each input once for both.
- **The host off the critical path** ([#291](https://github.com/zolotukhin/zinc/pull/291)). Between passes, the GPU waited while the host collected the tokens, streamed them and uploaded the next ones. Now the worker records the next pass's first layer before it waits, and the gap between passes fell from 251 µs to 15.5 µs.
- **Resident kernels** ([#294](https://github.com/zolotukhin/zinc/pull/294), [#295](https://github.com/zolotukhin/zinc/pull/295)). The two Q8_0 matrix-vector kernels behind the input and out projections took 5.3 ms of an 18.4 ms eight-row pass, because their blocks re-staged the activations four tokens at a time behind barriers. The new kernels stage them once, stay resident and stream the weights, loading the next block while the current one computes. That was worth 5.4% at eight slots and 3.3% to 3.5% at six and seven.

Sampling had its own cost. A sampled row bounds every vocabulary row's logit with a 4-bit copy of the LM head, then rescores exactly the rows whose bound could put them on the candidate list. [#293](https://github.com/zolotukhin/zinc/pull/293) takes the threshold from the best rows by score instead of from one row per group, ranks only the rows that reach it, and searches the 4-bit copy's scales at load so its bounds are tighter. The lists hold the same tokens, so every draw and every seeded reply is unchanged, and far fewer rows are rescored:

| Rows rescored per sampled token        | Before #293 | After  |
| -------------------------------------- | ----------- | ------ |
| Temperature 0.7, top-p 0.95, top-k 20  | 15,759      | 3,087  |
| Temperature 1, top-k 64 (the default)  | 85,996      | 14,706 |
| Temperature 1, top-k 0                 | 172,046     | 32,657 |
| Temperature 0.8, top-k 40, penalty 1.1 | 154,429     | 29,896 |

## One request: plain decode and drafting

The default server, one slot with the 262,144-token Q8 context, ran 0.5.0 and the current code on the same requests: 256-token replies after 57- to 61-token prompts, seeded where they sample. The rate is tokens over each request's wall time, prompt included; the change is the geometric mean of the per-prompt changes.

| One request                                 | 0.5.0       | Now   | Change |
| ------------------------------------------- | ----------- | ----- | ------ |
| MTP drafting, greedy (4 prompts)            | 170.8 tok/s | 184.3 | +8.2%  |
| MTP drafting, temperature 0.7, top-k 20 (8) | 156.2       | 171.1 | +9.5%  |
| MTP drafting, temperature 1, top-k 64 (8)   | 146.9       | 166.2 | +13.1% |
| Drafting off, greedy (4 prompts)            | 127.6       | 134.0 | +5.0%  |

All 24 replies, greedy and seeded, were byte for byte the same on both versions, so each version accepted the same drafts and the difference is the engine's alone. Sampled drafting gains the most because each verify step now rescores a fifth as many head rows.

Most of the plain-decode gain is [#284](https://github.com/zolotukhin/zinc/pull/284). One-token decode on ROCm waits for each launch to drain before the next starts, and six producer and consumer pairs now run as one launch each: the HC down projection with the up mix, the MoE router with the experts' gate/up and down, and the SSM output projection with the SSM step, among others. Each block takes its role by ticket, in start order, so a waiting block only waits on blocks that are already running, and every role runs the separate kernels' arithmetic in the same order. [#281](https://github.com/zolotukhin/zinc/pull/281) reads the MoE routers from exact BF16 copies of their weights.

Drafting gains from [#277](https://github.com/zolotukhin/zinc/pull/277): its Q4_K expert kernels decode each superblock's scales once per half-wave and share them across lanes, a verify step projects Q, K and V in one launch and replays a rejected draft's rollback inside the next verify, and the draft count now adapts in both directions. [#285](https://github.com/zolotukhin/zinc/pull/285) fuses the verify's HC combine, norm, down and up mix into one launch.

## Long prompts

Past 2,048 keys, Qwen4's QSA sparse attention prefills faster. [#282](https://github.com/zolotukhin/zinc/pull/282) lists each tile's selected key blocks as words, pipelines the key gathers, and lets each wave skip the blocks none of its tokens selected, all bit for bit. [#283](https://github.com/zolotukhin/zinc/pull/283) then orders each tile's blocks by which of its tokens see them, so more steps are skipped. Server time to first token at the default 262,144-token context:

| Prompt         | Before #282 | Now     | Change |
| -------------- | ----------- | ------- | ------ |
| 32,461 tokens  | 4.83 s      | 4.68 s  | −3.2%  |
| 123,273 tokens | 20.06 s     | 18.91 s | −5.7%  |
| 257,716 tokens | 45.23 s     | 41.99 s | −7.2%  |

#283 is the one change since 0.5.0 that rounds differently. A token attends to the same keys, but its key blocks reach the softmax in a different order. In teacher-forced scoring of 64 tokens after 32K, 120K and 250K-token prompts, its mean NLL stayed inside the spread of the exact paths at every length, and its top token matched the scored continuation at 64 of 64 positions each time, as the exact order's did. It is also why the eight replies after ~4,000-token prompts in the table above differ from 0.5.0's. `ZINC_QSA_OWN_ORDER=0` restores the exact order.

Qwen 3.8 27B prefills long prompts faster too. At its default 262,144-token context, which runs attention through hipBLAS with the Q8 cache, [#272](https://github.com/zolotukhin/zinc/pull/272) moves each 1,024-key tile's P·V product into the fused QK and softmax kernel, so the probabilities never leave the chip. The output is word for word the hipBLAS path's. A 65K-token prompt prefills in 62.1 s instead of 67.7 (+9.1%), and a 32K one 5.4% faster.

## Against llama.cpp

We also refreshed the matched comparison on the R9700, against a HIP build of llama.cpp [`ce045362e`](https://github.com/ggml-org/llama.cpp/commit/ce045362e1b7d8ee0302c3f39da47a4e481c9e09) (build 13438), with the protocol the [dashboard](/zinc/benchmarks/#rdna-rocm) uses. Each engine ran one reusable server per model with the same GGUF, prompts, 4,096-token context and KV cache format, greedy decoding, prompt caching off, one warmup and the median of three runs. For Qwen4, each engine's MTP head drafted 3 tokens per step. The host's CPU was otherwise idle, at an average load of 1.05 on 16 threads.

| Qwen4 35B-A3B, decode tok/s | Prompt → reply | ZINC, MTP off | llama.cpp, MTP off | ZINC, MTP on | llama.cpp, MTP on |
| --------------------------- | -------------- | ------------: | -----------------: | -----------: | ----------------: |
| Quick chat                  | 69 → 96        |     **137.3** |               69.1 |    **174.0** |             115.0 |
| Coding review               | 194 → 160      |     **136.1** |               68.6 |    **210.6** |             118.7 |
| Incident context            | 360 → 128      |     **136.1** |               68.5 |    **204.8** |             115.7 |
| Long coding draft           | 91 → 256       |     **135.8** |               68.9 |    **226.4** |             128.4 |

With drafting off, ZINC decodes Qwen4 1.97 to 1.99 times as fast as llama.cpp, up from 1.72 times in the December 12 run, and processes its prompts 2.8 to 3.2 times as fast (1,977 to 5,259 tok/s against 651 to 1,626). Drafting left ZINC's text unchanged on all four prompts and changed llama.cpp's on all four, so the dashboard gives no ratio for those rows.

The other models:

- **Qwen 3.8 27B** decodes at parity with drafting off (32.6 to 33.0 tok/s against 32.1 to 32.5) and processes prompts 1.5 to 2.2 times as fast.
- **Muse Glimmer 30B** decodes about 5% faster and processes prompts 1.1 to 1.5 times as fast.
- **Inkling 2 Mini** decodes 10% to 15% faster with drafting off, but llama.cpp keeps two wins here. It processes the 213- and 336-token prompts 25% to 35% faster. And with DSpark drafting on, it decodes faster than ZINC on all four prompts (71 to 101 tok/s against 69 to 86).

Every row, with its spread, output check and raw samples, is on the [benchmark dashboard](/zinc/benchmarks/#rdna-rocm).

## Chat fixes

- **Reasoning in `reasoning_content`** ([#286](https://github.com/zolotukhin/zinc/pull/286)). With thinking on, the ROCm and CUDA servers now return the reasoning apart from the answer, in `message.reasoning_content` or in streamed `delta.reasoning_content` chunks, as other OpenAI-compatible servers do. When a client replays that reasoning in the history, Qwen4 renders it inside the turn's think block instead of as `<think></think>reasoning</think>answer`. `reasoning_format: "none"` keeps the inline form.
- **A loop check on ROCm and CUDA** ([#273](https://github.com/zolotukhin/zinc/pull/273)). 0.5.0 said this was coming. The ROCm and CUDA server now stops a chat that falls into a loop, as the Vulkan and Metal server does, ending it with `finish_reason: "stop"` and `zinc_finish_detail: "reasoning_loop"` or `"answer_loop"`. Inkling 2 Mini's chats are now checked on every server. Chats with tools are not checked, and `ZINC_LOOP_CHECK=0` turns the check off.

## What stayed the same

Every speedup in this post except #283 is exact: on the default server, all 24 test replies were byte for byte 0.5.0's, and at 2, 4 and 8 slots so were the greedy replies to short prompts. The rest of the [0.5.0 post](/blog/2026-12-16-zinc-0-5-0-qwen4-eight-requests-256k-defaults/) still applies: the 262,144-token default with the Q8 cache, the long-context defaults for the other ROCm models, and `zinc upgrade`.
