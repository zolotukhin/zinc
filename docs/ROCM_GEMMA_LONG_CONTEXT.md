# Gemma 4 and Muse Glimmer long context on ROCm

On ROCm, Gemma 4 31B and Gemma 4 26B-A4B run up to their trained **262,144
tokens** with `-c`. Muse Glimmer 1.5 30B, trained for 1,048,576 tokens, runs on
[an engine of its own](ROCM_GLIMMER.md) since 0.6.0, with 524,288 tokens
in each of four slots (262,144 in 0.6.0) or all 1,048,576 in one. What this page says of Muse is about
the ordinary engine, which 0.5.1 and `ZINC_GLIMMER_PACKED=0` use: **131,072** tokens
by default, or 114,688 on a 16 GB card. More than that has not been measured there.

Managed Gemma 4 defaults to one slot from 262,144 tokens, fitted to the card.
The 26B's default keeps F32 K/V, the most F32 holds, so its output is the F32
path's, bit for bit; with `-c` past that it takes the Q8 cache. The 31B's
default takes Q8 past 131,072 tokens where F32 cannot fit, as `-c` does. On a
32 GB card the 26B keeps 262,144 in F32 and the 31B 253,952 in Q8;
`ZINC_KV_CACHE=f32` gives the 31B the most F32 holds, 69,632.

- **Fitting.** ZINC models Gemma 4's memory from its layer layout and the
  runtime measured on the R9700 ([memory](#memory)). A `-c` whose weights and
  K/V cannot fit is refused before anything is allocated, naming the largest
  context that fits. One that fits but leaves less than 1 GiB free by the
  estimate starts with a warning. On a 32 GB card the 26B holds 262,144 in F32
  with room to spare, and the 31B runs `-c 262144` in Q8 with that warning:
  about 0.8 GiB stays free. Gemma 4 31B at `-c 131072` is refused: F32 K/V on its global
  layers needs 20 GiB there, so 69,632 is the most it holds below 131,072.
- **Slots.** Gemma 4 26B-A4B serves one request slot. Gemma 4 31B serves one
  at its default and past 131,072 tokens unless `--parallel` asks for more; those slots keep F32
  K/V at the context that fits beside each other (two: 4,096 tokens each).
  Without `--parallel`, a server whose default slots could not allocate takes
  the most that fit and logs the count: the 31B's four slots of 2,048 tokens
  need 17 GiB of K/V beside 17 GiB of weights, so it serves two (or one with
  `-c 8192`). An asked-for count that cannot hold its context is refused,
  naming the count that runs. Muse serves one slot at its default; given
  `--parallel`, each slot gets 2,048 tokens unless `-c` says otherwise.

```bash
ROCR_VISIBLE_DEVICES="${ZINC_GPU:?Set the ROCm device index}" \
  zinc serve --model-id gemma4-31b-q4k-m -c 262144 --port 9090
```

## Cache layout

Both families interleave sliding-window layers with global layers that attend
to every position.

| Model            | Layers | Global layers | Global K/V per position | Sliding window |
| ---------------- | -----: | ------------: | ----------------------: | -------------: |
| Gemma 4 31B      |     60 |            10 |      4 heads × 512 dims |          1,024 |
| Gemma 4 26B-A4B  |     30 |             5 |      2 heads × 512 dims |          1,024 |
| Muse Glimmer 30B |     52 |            13 |      2 heads × 128 dims |          2,048 |

- **Sliding layers** keep a ring of `window` rows rather than a row per
  position. By default the ring is mirrored: each row is also written at
  row + window, so any window is one run of rows. The mirror is dropped where
  it would not fit beside the long prefill's scratch and 1 GiB of headroom by
  the estimate, or would leave less than 1.5 GiB free; the plain ring reads a
  window as at most two runs.
- **Global layers** keep F32 K/V up to 131,072 positions. Past that, Gemma's
  take the Q8 cache that Qwen uses only where their F32 cache would not fit
  the card: its weights, the F32 cache, the measured runtime and 1 GiB of
  headroom against its total memory, never the memory free. On a 32 GB card
  the 31B takes Q8 and the 26B keeps F32 at 262,144. Q8 is an f32 scale and
  32 signed bytes per block of 32 values, 36 bytes in all. `ZINC_KV_CACHE=f32`
  or `q8` names the format. Muse keeps F32, except past 32,768 tokens on
  [a 16 GB card](ROCM.md#muse-glimmer-and-qwen-38-on-16-gb), where its default
  is 114,688.

| Model            | Context | Global K/V F32 | Global K/V Q8 | Sliding ring (mirrored) |
| ---------------- | ------: | -------------: | ------------: | ----------------------: |
| Gemma 4 31B      | 262,144 |         40 GiB |     11.25 GiB |                3.13 GiB |
| Gemma 4 26B-A4B  | 262,144 |         10 GiB |      2.81 GiB |                0.78 GiB |
| Muse Glimmer 30B | 131,072 |       3.25 GiB |             — |                0.30 GiB |

## Decode and prefill

- Decode on a global layer splits the keys over workgroups past 16,384 keys,
  and always with a Q8 cache, then merges the partial softmax sums.
- Prompts past 16,384 tokens (Muse: 4,096), and every prompt with a Q8 cache,
  prefill in chunks. So do shorter prompts whose whole batch would not fit:
  its scratch grows with the prompt (about 0.5 MiB a token on the 26B, 0.6 on
  the 31B), so the longest whole prompt is planned from the estimate with 1 GiB
  of headroom, and no prompt up to the context fails to allocate. On a 32 GB
  card the 26B prefills whole prompts of up to 9,497 tokens at 131,072 and
  5,711 at 262,144; the 31B up to 6,674 at 32,768 and 642 at 69,632 (F32).
  Each chunk writes
  its K/V first. Global layers attend over
  the cache in key tiles of at most 1,024 with f16 hipBLAS GEMMs and an online
  softmax; sliding layers attend over the ring. Scratch is bounded by the
  chunk, not the prompt.
- The chunk changes the GEMM shapes, and so the logits. Gemma keeps the
  2,048-token chunk of earlier releases wherever it fits, and halves it, down
  to 256, only while the memory estimate with its scratch would leave less
  than 1 GiB of the card free. On a 32 GB card the 26B keeps 2,048 at any
  context in either format. The 31B keeps 2,048 to 61,440 F32 tokens, takes
  1,024 at 65,536 and 512 at 69,632, and 256 at 262,144 with Q8. Muse keeps
  2,048.
- On the 26B, prefill GEMMs on Q8_0 weights (attention and the shared expert)
  read F16 copies of them through hipBLAS where the plan holds them, and
  quantize the activations to Q8 for the integer path where it does not. The
  copies are 3,137 MiB. Whole prompts up to 8,192 tokens come first: at 4,016
  tokens one batch prefills 1.9x as fast as chunks, all the copies 1.3x. So
  the plan holds every copy up to 147,456 tokens, about 1,244 MiB at 196,608,
  and none at 262,144, where whole prompts fit to 5,711 tokens. Attention's
  copies come before the shared expert's, saving slightly more time per byte.
  Q, K and V share one converted activation, as do the shared expert's gate
  and up, so each such group is copied whole or not at all.
  `ZINC_PRE_DEQUANT=0` turns the copies off.
- If your prompts are mostly short, pass `-c 131072` to the 26B: it keeps
  every F16 copy there, and a 4K prompt prefills at about 4,400 tokens/s
  against 3,300 at the 262,144 default. Likewise `-c 32768` for the 31B: at
  its default every prompt reads the Q8 cache in 256-token chunks and the
  sliding layers' mirror does not fit, so prefill runs at about 400-470
  tokens/s and decode at about 20. At 32,768 the cache is F32, prompts up to
  6,674 tokens are one batch and the mirror is kept: a 2K prompt prefills at
  about 1,000 tokens/s against 470, and decode runs at 24.6.
- The chunk, the longest whole prompt and the F16 copies depend on the model,
  the context, the slot count, the K/V format and the card's total memory, not
  on the memory free when a prompt runs; only a failed allocation halves the
  chunk further or drops a group of copies.
- Prompts prefilled whole at 131,072 tokens or fewer keep the earlier kernels,
  bit for bit.

## Memory

The estimate counts each model's weights, its K/V as laid out above, the long
prefill's scratch at the 256-token minimum, and 1 GiB for the runtime: the HIP
runtime, code objects, kernel scratch, BLAS workspaces, the decode scratch and
the 62 MiB the driver holds with no process. On the R9700 a Gemma 4 31B server
at 262,144 tokens held 933-976 MiB beyond its weights, K/V and chunk scratch at
peak. Beside that, the prefill plan places, in order: the long prefill's chunk
scratch, the sliding layers' mirror, whole-prompt batches up to 8,192 tokens,
the 26B's F16 weight copies, and longer whole-prompt batches.

| Model           | Context | K/V | Slots |   Estimate | Free by the estimate |
| --------------- | ------: | --- | ----: | ---------: | -------------------: |
| Gemma 4 31B     | 262,144 | Q8  |     1 | 31,877 MiB |              747 MiB |
| Gemma 4 31B     |  69,632 | F32 |     1 | 31,202 MiB |            1,422 MiB |
| Gemma 4 31B     |   4,096 | F32 |     2 | 30,230 MiB |            2,393 MiB |
| Gemma 4 26B-A4B | 262,144 | F32 |     1 | 27,987 MiB |            4,636 MiB |
| Gemma 4 26B-A4B | 131,072 | F32 |     1 | 22,855 MiB |            9,769 MiB |

The R9700 has 32,624 MiB.

## Measurements

R9700, warm `zinc serve`, one request at a time, 128 generated tokens.
Prefill in tokens/s; "chunks" marks a prompt the long prefill took.

Gemma 4 26B-A4B:

| Prompt tokens | 262,144 (default) |    `-c 131072` |
| ------------: | ----------------: | -------------: |
|         1,698 |             2,148 |          2,554 |
|         4,016 |             3,328 |          4,425 |
|        10,652 |    1,632 (chunks) | 1,885 (chunks) |
|        14,848 |    1,600 (chunks) | 1,844 (chunks) |
|        17,202 |    1,584 (chunks) | 1,823 (chunks) |

Decode runs at 84 tokens/s after a 4K prompt and 77 after 17K at either
context.

Gemma 4 31B:

| Context      | 1,713 tokens | 4,080 tokens | 7,805 tokens | Decode after 2K |
| ------------ | -----------: | -----------: | -----------: | --------------: |
| 32,768       |        1,015 |          937 | 450 (chunks) |            24.6 |
| 49,152       |        1,016 | 468 (chunks) | 449 (chunks) |            24.6 |
| 69,632 (F32) | 512 (chunks) | 451 (chunks) | 435 (chunks) |            21.1 |
| 262,144 (Q8) | 474 (chunks) | 426 (chunks) | 405 (chunks) |            20.3 |

At its 253,952 default (Q8) the 31B prefills a 4,014-token prompt at 427
tokens/s and decodes at 20.3 after it, a 31,976-token prompt at 376 and 17.9,
and a 124,248-token prompt at 315 and 12.7; the server held at most 30.7 GiB.

The 31B's sliding-layer mirror fits at 49,152 tokens but not at 53,248; it is
worth about 17% of its decode: at 49,152 with `ZINC_GEMMA_SWA_MIRROR=0` decode
runs at 21.1 tokens/s, and whole prompts reach 4,070 tokens instead of 2,512.
