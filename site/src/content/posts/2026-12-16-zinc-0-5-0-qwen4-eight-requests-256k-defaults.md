---
title: 'ZINC 0.5.0 serves Qwen4 35B-A3B to eight requests at once on one Radeon AI PRO R9700'
seoTitle: 'ZINC 0.5.0 Release | Qwen4 Multi-Request Serving and 256K Defaults'
date: '2026-12-16'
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
  - gemma-4
  - qwen3
keywords:
  - ZINC 0.5.0 release
  - Qwen4 35B-A3B parallel requests
  - Qwen4 35B-A3B Radeon AI PRO R9700
  - Qwen 3.6 27B 256K context AMD
  - Gemma 4 256K context ROCm
  - local LLM serving several users AMD GPU
excerpt: 'ZINC 0.5.0 decodes Qwen4 35B-A3B 9% to 13% faster than 0.4.0 on the Radeon AI PRO R9700, serves it to up to eight requests at once, and starts Qwen 3.x, Inkling and Gemma 4 at long contexts by default. Here are the numbers and how to upgrade.'
seoDescription: 'Upgrade to ZINC 0.5.0: Qwen4 35B-A3B decodes 9-13% faster on the Radeon AI PRO R9700 and serves eight requests at once; Qwen 3.x, Inkling and Gemma 4 get long-context defaults on ROCm.'
---

ZINC 0.5.0 is out for Linux, with a HIP / ROCm archive for AMD and a Vulkan archive for Intel Arc. On the 32 GB Radeon AI PRO R9700, **Qwen4 35B-A3B** now decodes **9% to 14% faster** than in 0.4.0 (up to 18% with drafting), and `zinc serve --parallel 8` serves it to **eight requests at once** at about 449 tok/s in total. Qwen 3.5, 3.6 and 3.8, Inkling 2 Mini, Gemma 4 and Muse Glimmer now start at long contexts by default on ROCm, and a crash in prompt processing at certain prompt lengths is fixed. [Download ZINC 0.5.0](https://github.com/zolotukhin/zinc/releases/tag/v0.5.0)

None of the decode speed comes from approximation: each decode change in this release was checked to leave the reply byte-identical.

## Upgrade to 0.5.0

From 0.4.0, ZINC updates itself. Stop any running server first:

```bash
zinc upgrade --check     # confirm 0.5.0 is the latest stable release
zinc upgrade             # install it for this backend
zinc --version
zinc upgrade --rollback  # return to 0.4.0 if you need to
```

From 0.3.1 or earlier, which have no `zinc upgrade`, run the pinned installer once:

```bash
curl -fL https://github.com/zolotukhin/zinc/releases/download/v0.5.0/install.sh -o install.sh
# Review install.sh before running it.
ZINC_VERSION=v0.5.0 ZINC_BACKEND=rocm bash install.sh   # ZINC_BACKEND=vulkan for Intel Arc
```

Models you already pulled need no new download. A managed model picks up its new default context the next time it loads.

## Qwen4 35B-A3B against 0.4.0

We ran 0.4.0 and the 0.5.0 code on the same R9700 with the managed Q4_K_M model and its drafting sidecar, at the default 262,144-token context, with the prompt cache off. Each server got a fresh start, the builds alternated A B B A, and every request was a 256-token reply at temperature 0. For decode, 0.5.0 ran with `ZINC_HGEMM_TUNED=0` (explained below), so both versions wrote the same replies and accepted the same drafts, and the difference is the engine's alone. Prefill is as shipped.

| Prompt         | Decode, drafting off         | Decode, MTP drafting         | Prefill                      |
| -------------- | ---------------------------- | ---------------------------- | ---------------------------- |
| 51 tokens      | 119.5 → 130.0 tok/s (+8.8%)  | 159.8 → 173.9 tok/s (+8.8%)  |                              |
| 4,351 tokens   | 110.8 → 124.4 tok/s (+12.3%) | 175.6 → 197.3 tok/s (+12.4%) | 5,190 → 6,026 tok/s (+16.1%) |
| 33,355 tokens  | 107.3 → 121.9 tok/s (+13.6%) | 166.7 → 187.2 tok/s (+12.3%) | 6,425 → 6,830 tok/s (+6.3%)  |
| 239,133 tokens | 103.4 → 114.9 tok/s (+11.1%) | 151.0 → 177.9 tok/s (+17.8%) | 5,327 → 5,896 tok/s (+10.7%) |

Without drafting, every prompt gains 9% to 14%, about a millisecond per token at 4K and beyond. With drafting it is 9% to 12% up to 33K tokens and 18% after the 239K-token prompt.

One deliberate numerics change ships with the speed. Qwen4's F16 prompt-processing matrix multiplies now take their hipBLASLt algorithm from a table measured on the R9700, instead of hipBLAS's heuristic, which cut short-prompt time to first token by about 4%. The algorithms add in a different order, so a greedy reply can change where two tokens are nearly tied. The table is fixed, so a prompt gets the same reply on every run, and decode speed is the same with it or without it. A different reply can accept a different number of drafts, though: on the 4,351-token prompt, 0.5.0's default reply drafts at 169.7 tok/s because it accepts 2.4 tokens a cycle against 2.8, and over 96 fresh prompts drafting averaged 1.0 ± 0.8% slower with the table. `ZINC_HGEMM_TUNED=0` turns it off, and 0.5.0 then writes exactly 0.4.0's replies.

Short replies start sooner too. Streaming, the first token of a 51-token prompt arrives in 31.6 ms, down from 36.0, and a 246-token chat in 54.8 ms, down from 61.4. ZINC also holds less memory: 27.4 GiB after loading, down from 28.2, with a peak of 31.0 GiB during a 239K-token prompt, down from 31.5.

## Where the decode time went

A decode step of Qwen4 35B-A3B is several hundred GPU launches for one token, so most of 0.5.0's gain comes from doing the same arithmetic in fewer, cheaper launches. The attention layers now select their sparse key blocks, project Q, K and V, and apply their output gate in fewer launches. Warp reductions on RDNA exchange lanes with DPP instead of going through shared memory. The draft and verify cycle chains its drafts on the GPU and replays a rejected draft from small update vectors instead of copying 2 MB of state per layer and row.

One change is worth telling in detail, because the cause was not where the time showed up. In a kernel trace, the routed experts' down projection took either about 13 µs or about 21 µs, seemingly at random. The pattern was in the layer order: Qwen4 alternates three linear-attention (SSM) layers with one full-attention layer, and the down projection was slow mostly after an SSM layer: 58% of the time there, against 15% after an attention layer.

Each SSM layer rewrites its 2 MiB recurrent state every token. Those dirty cache lines are not written back to memory when the SSM step ends, but later, when the caches need the room, which is during the next layer's expert weights. The fix is a non-temporal store: the state goes straight to memory, since it is next read a whole token later.

| Expert down projection, per token | Before   | Non-temporal state stores |
| --------------------------------- | -------- | ------------------------- |
| Launches under 16 µs              | 53%      | 89%                       |
| After an SSM layer, mean          | 17.98 µs | 14.05 µs                  |
| Total                             | 682 µs   | 561 µs                    |

That table is a 64-token kernel trace of the same build with and without the change. The SSM step itself did not get slower, and the other weight streams gained too, so GPU busy time fell by 243 µs per token and decode got 2% faster. We traced the drafting path for the same pattern too. Its verify step showed none, so the change stops at plain decode.

## Eight requests at once

`zinc serve --parallel N`, with N from 2 to 8, gives Qwen4 N request slots that decode together in one pass. The slots share the 262,144 tokens of Q8 cache a single default slot holds: 131,072 each at N = 2, 65,536 at 4 and 32,768 at 8. Each request gets exactly the tokens it would get alone at the same context, bit for bit, which our validator checks for 2, 4 and 8 slots, including with every slot nearly full.

| On the R9700, 256-token replies          | Total         | Per request   |
| ---------------------------------------- | ------------- | ------------- |
| One request, MTP drafting                | 170–181 tok/s | 170–181 tok/s |
| Eight requests after 51-token prompts    | 448.6 tok/s   | 56.1 tok/s    |
| Eight requests after 4,351-token prompts | 441.5 tok/s   | 55.2 tok/s    |

Eight slots give about 2.5 times the total throughput of one drafting request, at about a third of the speed for each. Slots decode greedily and do not draft, so one person chatting is still better served by the default single slot. Slots are for agents and teams that send several requests at once.

Each slot also keeps its own conversation's prompt checkpoint, about 60 MB, and the server sends a returning conversation back to the slot that holds it. Four 52K to 56K-token conversations took 1.4 s for their second turn together, against 33.9 s when every turn was prefilled again. [Serving several requests](/zinc/docs/rocm/)

## Long contexts by default for more models

0.4.0 gave Qwen4 its 262,144-token window by default. 0.5.0 does the same for the other ROCm models, fitted to the card: ZINC builds each model's memory plan and steps the default down 4,096 tokens at a time until it fits with 1 GiB to spare. An explicit `-c` that cannot fit is refused before anything is allocated, with the largest context that would.

| Model                                   | Default on a 32 GB card            | KV cache                     |
| --------------------------------------- | ---------------------------------- | ---------------------------- |
| Qwen 3.5 9B, Qwen 3.6 27B, Qwen 3.8 27B | 262,144 tokens                     | Q8                           |
| Inkling 2 Mini                          | 262,144 tokens                     | F16, sliding layers windowed |
| Gemma 4 26B-A4B                         | 262,144 tokens                     | F32                          |
| Gemma 4 31B                             | 253,952 tokens                     | Q8                           |
| Muse Glimmer 30B                        | 131,072 tokens, its trained window | F32                          |

The Qwen 3.x models recalled three passphrases planted at 10%, 50% and 90% of a 258K-token prompt in 9 of 9 runs. Checked against llama.cpp ([2ce91a907](https://github.com/ggml-org/llama.cpp/commit/2ce91a907516f72be176f3bd9eb39a578b033060), HIP, same GGUF, q8_0 cache) after a 200K-token prompt, all three picked llama.cpp's token at 32 of 32 teacher-forced positions. Because the Q8 cache now applies from the first token, replies can differ from 0.4.0's, short prompts included.

Gemma 4 needed more work to get there. Its sliding-window layers kept a cache entry for every position, which for the 31B at 262,144 tokens would be 400 GiB; a ring of the window's rows takes 3.1 GiB. Decode attention now splits long key ranges across the GPU, and long prompts prefill in chunks. On the R9700, Gemma 4 26B-A4B at its 262,144-token default decodes at 84 tok/s after a 4K prompt.

Gemma 4 31B is the tight fit. Its `zinc serve` used to fail to allocate its default slots; it now starts at 253,952 tokens with the Q8 cache, holding 30.3 GiB of the card's 31.9. That costs it some speed on short prompts, because every prompt prefills in 256-token chunks: 427 tok/s and 20.3 tok/s decode after a 4K prompt, against 937 and 24.6 with `-c 32768`. If your prompts are short, pass `-c 32768`. After a 124K-token prompt it still decodes at 12.7 tok/s.

## Faster prompt processing for Qwen 3.5, 3.6 and 3.8

For these models the default context is also by far the fastest way to run them. In 0.4.0 they started at 2,048 tokens, and a long prompt needed `-c`, which kept the F32 cache and attention kernels that are much slower on long prompts. The 0.5.0 default runs the long-context path instead, with attention through hipBLAS and, new in this release, each 1,024-key tile's QK product and softmax fused into one kernel. One request at a time on the R9700, 128-token replies:

| Model, 58,762-token prompt | 0.4.0 at `-c 65536`, prefill / decode | 0.5.0 default, prefill / decode |
| -------------------------- | ------------------------------------- | ------------------------------- |
| Qwen 3.5 9B                | 258 / 9.1 tok/s                       | 3,434 / 65.1 tok/s              |
| Qwen 3.6 27B               | 85.4 / 4.4 tok/s                      | 1,037 / 24.8 tok/s              |
| Qwen 3.8 27B, MTP drafting | 85.2 / 10.3 tok/s                     | 1,026 / 36.5 tok/s              |

That is 12 to 13 times faster to process the prompt and 3.6 to 7 times faster to decode, for about 1 GiB more memory. At 4K tokens the default still prefills 1.7 to 2.1 times as fast. So keep the default: passing `-c 131072` or less, or `--parallel 2`, puts these models back on the slow F32 path.

The rest of the prompt-processing work is exact and shows at every context. At `-c 65536`, 0.5.0 writes 0.4.0's replies byte for byte and prefills a 4K prompt 10% to 16% faster: the delta-net scan now runs in registers, the convolution is token-parallel, SwiGLU is written straight to Q8, and projections add into the residual. The fused attention kernel is checked against the GEMM path word for word at startup and is skipped if they ever differ.

## Fixes

The most important fix is a crash. On ROCm, the first prefill of a Qwen 3.5, 3.6 or 3.8 prompt at certain lengths stopped the process with a GPU memory fault: Qwen 3.5 9B at 455, 1,972, 3,034 or 3,489 tokens, for example. The int8 matrix kernels stage activation rows in whole rounds and read up to 16 KiB past the end of the buffer, which faults only when that read crosses into an unmapped page. 0.4.0 has the same code. The buffer now has room for those reads, and no output changes.

Gemma 4 26B-A4B could also garble a reply when its F16 weight cache filled in the middle of a group of projections that share one converted activation; the cache now copies a whole group or none of it. And a request whose client disconnects during a long prompt is now cancelled, instead of holding the server and everything queued behind it.

Thinking-on chats also stop ending with an empty answer. The Vulkan and Metal server, and the built-in browser chat on every backend, ran a loop check that stopped ordinary reasoning when it named the same file path or list label a few times: replayed over 2,648 recorded Qwen4 reasoning segments, it fired on 411. A new detector fired on none of them and still stops real loops on the Vulkan and Metal server, saying so in a new `zinc_finish_detail` field. The ROCm server has no loop check yet, and neither does Inkling 2 Mini on the Vulkan server, whose channel format needs its own: there, in the browser as over the API, a reply that really loops runs to `max_tokens` until 0.5.1 adds them.

## What passed before publication

The exact archives passed qualification on the R9700: the ROCm archive on ROCm 10.2.0, and the Vulkan archive on the same card's RADV driver (Mesa 25.0.7). On ROCm, Qwen 3.5 9B, Qwen 3.6 27B and Qwen 3.8 27B each matched a llama.cpp reference on 48 of 48 greedy tokens at a 4,096-token context. On Vulkan, so did those three, Gemma 4 26B-A4B and Gemma 4 31B, and Qwen3 0.6B at 2,048 tokens. Both archives also passed tokenizer agreement, HTTP and cleanup checks, and a soak of model loads and switches (12 on ROCm, 24 on Vulkan) without host-memory or file-descriptor growth; the ROCm archive passed 305 kernel reference cases. These rows run at 4,096 tokens, below the new defaults. Qwen4, `--parallel` and the long-context defaults are validated on `main`, with the measurements above, and are not release-qualification rows yet.

The Intel Arc Pro B70 that normally qualifies the Vulkan archive was unreachable when 0.5.0 was cut, so, as for 0.3.1, the Vulkan archive was qualified on the R9700's Vulkan driver instead. This release changes no Vulkan inference code. A native Intel backend on Level Zero now builds from source with `-Dbackend=level_zero` and runs Qwen 3.5 9B on the Arc Pro B70; it is not in the release archives, and Vulkan stays Intel's default until it is faster and qualified.

Earlier releases also checked that the ROCm server recovers from a failed load: it switched from Qwen 3.5 9B to Qwen 3.8 27B at 262,144 tokens, where the 27B did not fit, and had to restore the 9B with the same reply. In 0.5.0 the 27B fits there with the Q8 cache, and at 131,072 tokens or less ZINC refuses it before allocating anything, so no allowed context reaches a failed load. 0.5.0 qualified without that check ([#275](https://github.com/zolotukhin/zinc/pull/275)); 0.5.1 will add one that forces a real failed load.

After publishing, the workflow checked the release assets against the approved candidate and clean-installed them. [Release validation](https://github.com/zolotukhin/zinc/releases/download/v0.5.0/validation.json) · [Publication checks](https://github.com/zolotukhin/zinc/actions/runs/49720256081)

If you are new to ZINC, start with the [0.4.0 release post](/blog/2026-12-14-zinc-0-4-0-qwen4-256k-context-zinc-upgrade/) for Qwen4's 256K context and `zinc upgrade`, and the [0.3.0 post](/blog/2026-12-12-zinc-0-3-0-qwen4-35b-a3b-amd-radeon-r9700/) for the first install.
