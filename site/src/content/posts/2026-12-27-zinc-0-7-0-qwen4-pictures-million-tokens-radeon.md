---
title: 'ZINC 0.7.0: Qwen4 35B-A3B reads pictures and starts with a million tokens, also on a 16 GB RX 9070 XT'
seoTitle: 'ZINC 0.7.0 | Qwen4 35B-A3B with pictures and 1M tokens'
date: '2026-12-27'
tags:
  - zinc
  - releases
  - qwen4
  - qwen4-35b-a3b
  - muse-glimmer
  - vision
  - amd
  - rocm
  - rdna4
  - r9700
  - rx-9070-xt
  - speculative-decoding
  - long-context
  - benchmarks
keywords:
  - ZINC 0.7.0 release
  - Qwen4 35B-A3B pictures AMD GPU
  - Qwen4 35B-A3B 1M context RX 9070 XT 16 GB
  - Qwen4 35B-A3B Radeon AI PRO R9700 tok/s
  - Muse Glimmer 1.5 16 GB AMD GPU
  - local LLM serving several users AMD GPU
excerpt: 'ZINC 0.7.0 reads pictures with Qwen4 35B-A3B and Muse Glimmer 1.5, and starts Qwen4 with all 1,048,576 tokens it was trained for, on 32 GB and on 16 GB cards. Eight requests at once reach 597 tok/s on one Radeon AI PRO R9700, and the RX 9070 XT now serves several requests at once too.'
seoDescription: 'ZINC 0.7.0 reads pictures with Qwen4 35B-A3B and starts it with 1,048,576 tokens of context, on a 32 GB Radeon AI PRO R9700 and a 16 GB RX 9070 XT.'
---

ZINC 0.7.0 reads pictures, with Qwen4 35B-A3B and with Muse Glimmer 1.5. Qwen4 now starts with all 1,048,576 tokens it was trained for, on a 32 GB card and on a 16 GB one. Eight requests at once reach **597 tok/s** in total on the Radeon AI PRO R9700, up from 487 in 0.6.0. And the 16 GB RX 9070 XT now gains from several requests at once, with both models.

Qwen4 writes the same replies as 0.6.0, only sooner. Muse Glimmer's can have other words ([why](#when-a-reply-can-differ)).

## Upgrade

```bash
zinc upgrade
zinc model pull qwen4-35b-a3b-q4k-m
zinc serve --model-id qwen4-35b-a3b-q4k-m
```

If you have Qwen4 or Glimmer from 0.6.0, `zinc model pull` adds only what is new, the picture encoder: 0.9 GB for `qwen4-35b-a3b-q4k-m` and 1.7 GB for `muse-glimmer-30b-q4k-m`. The ROCm build needs what 0.6.0 needed, an RDNA4 card (RX 9060, RX 9070 or R9700) and ROCm 10.2.0 or newer. To install from scratch, follow [Getting started](/zinc/docs/getting-started/).

## Pictures

In the browser chat, choose a picture with the new button, paste it or drop it. Programs send PNG, JPEG, WebP or GIF files as `data:` URLs in a message, the way OpenAI's API takes them ([guide](/zinc/docs/api/#pictures)). The setup helpers for OpenCode, Pi and OpenClaw tell the agent that the model can see, so a screenshot it takes reaches the model.

The time to the first word on the R9700, for a picture and a question of a few words:

| Picture                       | Qwen4  | Glimmer |
| ----------------------------- | ------ | ------- |
| Invoice, 900 x 640            | 0.11 s | 0.38 s  |
| Screenshot, 1920 x 1080       | 0.38 s | –       |
| Photo, 4032 x 3024            | 0.94 s | 2.1 s   |
| 3840 x 2160, at its full size | 2.3 s  | –       |

A picture takes at most 4,096 tokens of the context, and larger ones are made smaller first. With `"detail": "high"`, Qwen4 reads up to 16,384, as in the last row.

- **What it reads.** We asked Qwen4 22 questions about shapes, an invoice, a chart, photos of animals and a page of small print. It answered 21 right. In the last one, its reasoning used up all 700 tokens of the reply.
- **Memory.** The encoder's weights stay in system memory, and the card fetches them only while it reads a picture. The context keeps its length.
- **Long conversations.** A client sends all pictures of a conversation with every turn. ZINC recognizes them and does not read them twice: behind 100 full-HD screenshots, 204,731 tokens in all, Qwen4's next answer began after 0.3 s.
- **Not yet.** ZINC reads no videos and does not fetch pictures from the web.

The decoders for the four file formats are written in Zig, like the rest of ZINC, and add no dependency. The steps are in [#367](https://github.com/zolotukhin/zinc/pull/367), [#369](https://github.com/zolotukhin/zinc/pull/369), [#373](https://github.com/zolotukhin/zinc/pull/373), [#377](https://github.com/zolotukhin/zinc/pull/377) and [#378](https://github.com/zolotukhin/zinc/pull/378).

## A million tokens by default

In 0.6.0 you had to ask for Qwen4's whole window, with `-c 1048576` on a 32 GB card. Now it is the default there and on 16 GB cards ([#370](https://github.com/zolotukhin/zinc/pull/370), [#387](https://github.com/zolotukhin/zinc/pull/387)). A short chat pays nothing for it, because a conversation takes memory as it grows.

| Card              | Prompt           | Time to read it | Reply after it |
| ----------------- | ---------------- | --------------- | -------------- |
| R9700, 32 GB      | 1,015,125 tokens | 128 s           | 260 tok/s      |
| RX 9070 XT, 16 GB | 1,044,958 tokens | 212 s           | 126 tok/s      |

All three codes planted in each prompt came back. The whole window takes up to 8.4 GiB of system memory. With less available, the server starts with a shorter context and says so in its log.

You wait for a long text only once. On the RX 9070 XT, a chat of 1,021,026 tokens goes on after 0.70 s when another question came in between. To read it again would take 204 s.

## More requests at once

A mix of coding, math, writing and chat tasks at temperature 0.7 on the R9700, tokens per second for all requests together:

| Requests at once | 0.6.0 | 0.7.0 | Change |
| ---------------- | ----- | ----- | ------ |
| 1                | 279   | 336   | +20%   |
| 2                | 347   | 448   | +29%   |
| 4                | 451   | 527   | +17%   |
| 8                | 487   | 597   | +22%   |

A single request gains too, most where the drafter guesses well. With greedy replies of 256 tokens, code went from 413 to 500 tok/s, math from 451 to 516 and a story from 210 to 218. Eight tasks that edit a given text went from 555 to 637.

Four changes make the difference:

- **One drafter for everyone** ([#380](https://github.com/zolotukhin/zinc/pull/380)). The DFlash2 drafter of 0.6.0 guesses seven tokens at once, but it worked only on a server with one slot. Now it guesses for all requests in one go, and the guesses that are most likely right are checked first.
- **Wider passes** ([#390](https://github.com/zolotukhin/zinc/pull/390)). One pass over the model had room for eight tokens. With eight requests that was one token each, and no room for guesses. Now there is room for sixteen, and the weights are still read only once.
- **Kernels that wait with their weights** ([#390](https://github.com/zolotukhin/zinc/pull/390), [#394](https://github.com/zolotukhin/zinc/pull/394)). Each GPU kernel of a pass starts one step early and loads its weights while the one before it still computes. A layer with eight tokens takes 230 µs instead of 276.
- **Attention in one kernel** ([#397](https://github.com/zolotukhin/zinc/pull/397)). Behind prompts of 1,000 tokens and more, decode is another 3 to 11% faster.

## Qwen4 on the 16 GB RX 9070 XT

The card cannot hold all of Qwen4. Its 10,240 routed experts sit in system memory, and the card keeps those it needs most. In 0.6.0 we advised one request at a time there, because several pushed each other's experts off the card. That has changed. The same mix of tasks as above, all requests together:

| Requests at once | 0.7.0 |
| ---------------- | ----- |
| 1                | 331   |
| 2                | 346   |
| 4                | 375   |
| 8                | 351   |

Before these changes, `main` reached 223 tok/s with two requests at once and 189 with four:

- **Better choices.** An expert that many texts use now stays longer than one that a single token needed. That saves 8% of the copies with one text and up to a third with eight ([#392](https://github.com/zolotukhin/zinc/pull/392)).
- **More room.** Conversations take the card's memory only as they grow, and what they do not use holds experts: about 6,700 instead of 6,200 ([#388](https://github.com/zolotukhin/zinc/pull/388), [#393](https://github.com/zolotukhin/zinc/pull/393)).
- **No waiting for the others' copies.** While missing experts come over PCIe, the card already computes with those it has ([#396](https://github.com/zolotukhin/zinc/pull/396)).
- **The DFlash2 drafter** works here too ([#386](https://github.com/zolotukhin/zinc/pull/386)). JSON went from 293 to 438 tok/s with it and code from 252 to 306. Together with the three changes above, JSON reaches 504 tok/s and code 350.

As before, this needs 26 GiB of free system memory and a PCIe slot that runs at full width ([check yours](/zinc/docs/rocm/#qwen4-on-16-gb)).

## Muse Glimmer 1.5: half the memory per token

Glimmer now keeps attention's keys and values in 8 bits instead of 16 ([#384](https://github.com/zolotukhin/zinc/pull/384)). A token of context takes 6.8 KB instead of 13.5, and each of the four slots gets 524,288 tokens by default instead of 262,144. On a 16 GB card, a text of 180,000 tokens now fits beside all weights, where 82,000 did before. Longer ones still push some weights to system memory, but fewer:

| Text on the RX 9070 XT | Reading     | Writing   |
| ---------------------- | ----------- | --------- |
| 68,813 tokens          | 3,156 tok/s | 165 tok/s |
| 114,155 tokens         | 2,802 tok/s | 192 tok/s |
| 206,118 tokens         | 2,344 tok/s | 135 tok/s |
| 334,903 tokens         | 1,875 tok/s | 80 tok/s  |

0.6.0 wrote at 62 tok/s behind 231,685 tokens there, and longer texts did not fit its default context.

**Four requests at once fit a 16 GB card** ([#385](https://github.com/zolotukhin/zinc/pull/385)). 0.6.0 ran one. The slots now share the card's memory, and there is nothing to set. Four short stories come at 588 tok/s together, and four behind texts of 32,500 to 39,700 tokens at 505. With `--parallel 8`, eight run at once.

**Conversations take turns** ([#382](https://github.com/zolotukhin/zinc/pull/382)). As Qwen4 does since 0.6.0, Glimmer now sets a conversation aside when another one needs its place. On the RX 9070 XT, the next turn of one with 214,757 tokens starts after 0.35 s instead of 96.8.

## Qwen 3.5, 3.6 and 3.8

- **Short questions** ([#368](https://github.com/zolotukhin/zinc/pull/368)). Prompts under 32 tokens used to run token by token. Now one or two passes read them. With Qwen 3.8 27B on the R9700, the first word comes after 0.11 s instead of 0.48, the median of nine short questions.
- **Long prompts** ([#366](https://github.com/zolotukhin/zinc/pull/366)). The 27B reads 29,251 tokens at 1,338 tok/s instead of 1,165, with the same results to the last bit.

## Also new

- **Replies end by themselves.** A chat request without a limit used to stop after 256 tokens, often in the middle of a sentence. Now it runs until the model is done ([#379](https://github.com/zolotukhin/zinc/pull/379)).
- **Agents use the long context** ([#398](https://github.com/zolotukhin/zinc/pull/398)). The setup helper for OpenCode no longer cuts what an agent reads when the context is 65,536 tokens or longer. In a test project with five planted bugs, Qwen4 read 190,000 tokens and fixed all five in 145 seconds. With the old settings it had fixed one when its 24 steps were used up.
- **Clients see what was reused.** `usage` says how many tokens of the prompt were still in the cache: `cached_tokens` in `prompt_tokens_details`, OpenAI's field for it ([#375](https://github.com/zolotukhin/zinc/pull/375)).
- **A crash on the GPU no longer looks like a slow reply.** After a memory fault, requests fail at once and `/health` answers 503. Before, they hung ([#395](https://github.com/zolotukhin/zinc/pull/395)).
- **`zinc model use` judges by the card.** It used to measure the free memory once and keep that value. If another model was loaded at that moment, or the card was replaced later, it refused models that fit ([#404](https://github.com/zolotukhin/zinc/pull/404)).
- **The native Intel backend builds from source again** ([#383](https://github.com/zolotukhin/zinc/pull/383)). On an Arc Pro B70 it decodes 10 to 20% faster than the Vulkan build with four Qwen models. With three of them it reads prompts at less than half of Vulkan's speed, so the release's archives still use Vulkan on Intel.

## All four models on both cards

One greedy request at a time, with prompts of 53 to 448 tokens, replies of 96 to 256, and each model's default context. Decode in tokens per second, without and with drafting:

| Model                | R9700             | RX 9070 XT        |
| -------------------- | ----------------- | ----------------- |
| Qwen4 35B-A3B        | 156–157 / 257–360 | 135–144 / 229–276 |
| Muse Glimmer 1.5 30B | 45 / 110–172      | 45 / 120–156      |
| Inkling 2 Mini       | 87–90 / 91–103    | 84–86             |
| Qwen 3.8 27B         | 32–33 / 64–77     | 32                |

Medians of nine requests with ROCm 10.2.0. The R9700's rows are from the code of 0.7.0, apart from the last fixes ([#400](https://github.com/zolotukhin/zinc/pull/400), [#401](https://github.com/zolotukhin/zinc/pull/401), [#404](https://github.com/zolotukhin/zinc/pull/404)), which do not affect them. The RX 9070 XT's are from slightly older builds: `cdac0404` for Qwen4 and `356caa03` for the others, where Glimmer still had 262,144 tokens of context. Every row is on the [dashboard](/zinc/benchmarks/).

## When a reply can differ

Qwen4 wrote the same text as 0.6.0 in every request of the comparisons above, greedy and sampled. Two cases can differ, both where it copies a long passage. A near-tie between two words can fall the other way, because 0.7.0 checks such copies with the kernels that also write the reply ([#386](https://github.com/zolotukhin/zinc/pull/386)). And when such a copy broke off after its first one to three tokens, with more than 2,051 tokens of context, 0.6.0 went on from a slightly wrong state. 0.7.0 corrects that ([#400](https://github.com/zolotukhin/zinc/pull/400)). Inkling 2 Mini gave the same replies in our six tests, too. The other two models can differ:

- **Muse Glimmer 1.5** rounds keys, values and queries to 8 bits, so a reply can take another word where two are nearly as likely. We compared both versions with Meta's full-precision model over nine texts and 9,207 positions, three times each. The mean divergence was 0.0336 with 8 bits and 0.0338 with 16, which is no measurable difference.
- **Qwen 3.5, 3.6 and 3.8** can word a reply differently after a prompt of fewer than 32 tokens when drafting is off or the server has several slots. With one slot and drafting on, as by default, nothing changes.

## What passed before publication

The exact archives passed qualification on the R9700: the ROCm archive on ROCm 10.2.0, and the Vulkan archive on the same card's RADV driver (Mesa 25.0.7). On ROCm, Qwen 3.8 27B matched the reference on 48 of 48 greedy tokens at a 4,096-token context. On Vulkan, so did that model, Gemma 4 26B-A4B and Gemma 4 31B. Both archives also passed tokenizer agreement, HTTP and cleanup checks and repeated model loads, and the ROCm archive passed 305 kernel reference cases. Qwen4, Muse Glimmer 1.5, Inkling 2 Mini, pictures, several requests at once and the long contexts are validated on `main`, with the measurements above, and are not release-qualification rows.

No Intel hardware checked the Vulkan archive. This release changes no Vulkan inference code, and 0.4.0 is the latest release qualified on the Intel Arc Pro B70. One fault is known on Intel cards, and earlier versions have it too, 0.4.0 included: Qwen 3.6 and 3.8 27B read prompts of 16 tokens or more inaccurately. `ZINC_BATCHED_PREFILL=0` avoids that, but reads a prompt one token at a time.

After publishing, the workflow checked the release assets against the approved candidate and clean-installed them. [Release validation](https://github.com/zolotukhin/zinc/releases/download/v0.7.0/validation.json) · [Publication checks](https://github.com/zolotukhin/zinc/actions/runs/52185693861)

The full list of changes is in the [release notes](https://github.com/zolotukhin/zinc/releases/tag/v0.7.0).
