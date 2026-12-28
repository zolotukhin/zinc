# Native context on the ROCm Qwen path

Qwen 3.8 27B has a native **262,144-token** window in its
[official configuration](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json).
The 32K capacity in the earlier [coding trial](ROCM_AGENT_CONTEXT.md) was an
explicit server/test setting. It was not the model's architectural limit or
the largest capacity the engine could allocate.

The ROCm Qwen cache format Q8 stores 32 values with one FP32 scale in each
36-byte block. It changes the runtime KV representation; the GGUF file and
weight quantization stay the same. Up to 131,072 tokens the cache is F32 where
the card has room for it. Past that, one sequence or request slot of the Qwen
3.5, 3.6 and 3.8 hybrids and of [Qwen4 35B-A3B](#qwen4-35b-a3b) takes Q8 unless
`ZINC_KV_CACHE` names a format: `f32` or `q8`. The hybrids' Q8 cache supports a
single request slot, so their slots keep F32, and head dimensions must be
divisible by 32. CUDA hardware, other model families, and multi-slot hybrid Q8
serving are outside this validation.

Since the [262,144-token default](#qwen-35-36-and-38-the-262144-token-default),
a managed Qwen 3.5, 3.6 or 3.8 model starts at its native window on ROCm:

```bash
zinc serve --model-id qwen38-27b-q4k-m --port 9090
```

The sections below record the investigation that preceded that default, with
an explicit `ZINC_KV_CACHE=q8` and `--context 262144`. Match the coding client's
capacity with `bun tools/setup_opencode.mjs --context 262144 --project ../my-project`,
or use setup-only `--context auto` to read the live server's advertised capacity.
The [repository end-to-end report](OPENCODE_E2E_REPORT.md) records actual OpenCode
coding requests above 32K, separately from the near-native retrieval below.
The window includes input and generated output, so leave space for the answer.
OpenCode may compact history earlier to reserve room for output and tool results.
At this capacity, the current helper previews a 4,096-token output limit and
69,632-token compaction reserve. That reserve is a client budget within the
server's total window.

## Memory accounting

The base 27B model has 16 full-attention layers, four KV heads per layer and
256 dimensions per head. There are two caches, K and V:

```text
F32 bytes = tokens × 16 layers × 2 × 4 heads × 256 dimensions × 4
Q8 bytes  = tokens × 16 layers × 2 × (4 × 256 / 32) × 36
```

| Allocated context | Base F32 KV | Base Q8 KV |
| ----------------: | ----------: | ---------: |
|            32,768 |       4 GiB |  1.125 GiB |
|            65,536 |       8 GiB |   2.25 GiB |
|           131,072 |      16 GiB |    4.5 GiB |
|           262,144 |      32 GiB |      9 GiB |

The appended NextN attention block adds another 1/16 of the base KV allocation:
at native capacity, **34 GiB total F32 KV versus 9.5625 GiB total Q8 KV**.
Weights, recurrent state, speculative checkpoints, optional prompt checkpoints
and prefill scratch are additional allocations. A model's supported window,
configured server capacity and actual prompt length are different quantities.

## Bounded prefill and decoding

Cache writes happen after K normalization and RoPE. Each block uses a symmetric
scale based on its maximum magnitude and rounds to signed 8-bit values.
Attention reconstructs values while reading the cache; it never allocates a
second full F32 copy. Slot aliases use the active row size, including scales.
NextN catch-up and speculative verification use the same format.

Decode splits each head's keys across workgroups in either cache, and prompt
attention multiplies F16 tiles for batches of at least 64 queries; see [the
default](#qwen-35-36-and-38-the-262144-token-default) for both.
`ZINC_F32_ATTN_BLAS=0` gives a Q8 cache its earlier BLAS path back, for batches
of at least 256 queries. It packs queries by head, expands one 1,024-key Q8 tile
at a time, computes QKᵀ, updates the running softmax and accumulates PV. The
score buffer is bounded by query chunk size × heads × 1,024, rather than query
chunk size × total context. GQA expansion is temporary and bounded by that key
tile. No second full F32 cache is allocated.

Smaller batches use scalar tiled kernels. For 256-dimensional prompt attention,
32 queries share a compressed 128-key tile in GPU shared memory. Four queries
per warp reuse reconstructed K/V values. An eight-query path and the general
tiled kernel cover smaller batches, tails and other supported head dimensions.
Prompt scratch is bounded by `ZINC_PREFILL_CHUNK`, defaulting to 4,096.

| Setting                  | Default    | Effect                                                                                                      |
| ------------------------ | ---------- | ----------------------------------------------------------------------------------------------------------- |
| `ZINC_KV_CACHE`          | by context | `f32` or `q8` chooses the cache; unset, Q8 past 131,072 tokens and where F32 leaves too little of the card  |
| `ZINC_Q8_ATTN_BLAS`      | `1`        | Set `0` to compare scalar Q8 prefill                                                                        |
| `ZINC_Q8_ATTN_F16`       | `0`        | Set `1` for FP16 matrix inputs and probabilities; scores, online-softmax state and accumulation remain FP32 |
| `ZINC_PREFILL_CHUNK`     | `4096`     | Bounds prompt scratch; larger chunks use more VRAM                                                          |
| `ZINC_ATTN_SPLIT`        | `1`        | Set `0` for one decode workgroup per head instead of split keys                                             |
| `ZINC_F32_ATTN_BLAS`     | `1`        | Set `0` for the Q8 BLAS prompt path, or an F32 cache's own kernels                                          |
| `ZINC_F32_ATTN_FUSED`    | `1`        | Set `0` to keep the GEMM and separate softmax for every F16 key tile (ROCm)                                 |
| `ZINC_F32_ATTN_FUSED_PV` | `1`        | Set `0` to keep the P.V GEMM after fused F16 key tiles (ROCm)                                               |
| `ZINC_PROMPT_CACHE`      | `1`        | Set `0` to read every prompt in full, as the native-capacity validation does                                |

## Precision is an explicit choice

Q8 is lossy. The validator downloads the production GPU writer's blocks and
checks guards, scales and rounding bounds before using their reconstructed
values in an independent double-precision attention reference. The FP32-input
BLAS path and scalar paths must produce finite results with error at most
`0.0003 * (1 + abs(reference))`.

FP16 matrix inputs introduce another precision change. The first mixed-precision
trial failed the original FP32-reference guard. That guard was not relaxed.
Instead, the mode remained off by default and is checked against a separately
declared reference: IEEE FP16 Q/K/V and unnormalized probabilities, with FP32
softmax state and accumulation. (Qwen 3.5-3.8 prompts now take F16 tiles by
default; see [the default](#qwen-35-36-and-38-the-262144-token-default).) It
passes the same tolerance against that reference. Against FP32 matrix inputs
over the same reconstructed Q8 cache, 24,064 sampled outputs had **0.000183
RMSE** and **0.00296 maximum absolute error**. These are measurements of the
sampled kernels, not a bound on model quality or all possible inputs.

A Q8 response need not match F32 byte for byte. Tool calls, streaming, retrieval
and repository coding require separate model-level checks.

### Ordinary and speculative decoding must agree on their inputs

The first cross-mode model check found a JSON-formatting difference between
NextN and ordinary greedy decoding. The F32 control passed all 48 responses.
In Q8, ordinary slot prefill forced a different recurrent reduction from the
single-sequence MTP path. Aligning prefill made its hidden state bit-identical,
but did not eliminate later output differences.

Layer traces then exposed two projection differences. The fast verifier used a
different matrix reduction from single-token decode, and small K/V projections
used packed Q8 activations in verification but float activations in ordinary
decode. Q8 now shares the verifier's one-wave projection templates through
one-row entry points and uses the same activation precision for these pairs.
The small Q5_K/Q6_K projection eligibility follows that policy too. On the
traced coding prompt, all 129 hidden-row checksums agree across prefill and
both block boundaries of the first decode step's 64 layers.
The F32 dispatch keeps its existing selection. A dedicated packed-matrix
validator checks 64 CPU-reference, one-row/verifier-parity and guard cases.

## Validation

The unchanged F32 attention path passes **26 GPU/reference cases**. Q8 passes
**68 cases**, including both writers, zero/tiny/outlier blocks, write guards
and offsets, 32K/64K/128K/262K key lengths, GQA, sinks, scales, head-dimension
stripes, graph updates, scalar query tails, both BLAS precisions and sticky
execution errors. The Q8 count includes the declared mixed-precision checks.

The clean release build also passes **48 MTP/ordinary JSON/SSE responses** at
4K capacity and **24 prefix-cache requests** at 32K capacity, split between MTP
off and on. Each cache mode matches its uncached control in output bytes and
usage, and the two MTP modes match each other on these fixtures. Shared-prefix
requests reuse 8,192 tokens; changed prefixes and resets correctly miss.

A frozen F32 64K server returned the exact key from 62,048 prompt tokens and
then passed a fresh short request. The following single-request diagnostics
used the same 27B GGUF, greedy prompt, NextN and disabled prefix reuse:

| Engine mode                | Allocated capacity | Actual prompt | Wall seconds | Exact key |
| -------------------------- | -----------------: | ------------: | -----------: | --------- |
| Frozen F32 KV              |             65,536 |        62,048 |       816.52 | pass      |
| Q8, scalar 32-query tile   |            262,144 |        62,048 |       454.90 | pass      |
| Q8, FP32-input BLAS        |            262,144 |        62,048 |       354.68 | pass      |
| Q8, opt-in FP16-input BLAS |            262,144 |        62,048 |       142.50 | pass      |

These are diagnostics, each with one long request, rather than repeated
headline benchmarks. The 142.50-second result is 5.73× faster than this frozen
F32 control. It combines cache format and prefill-kernel changes; it does not
isolate either change's contribution.
The Q8 candidates ran API checks before retrieval; the frozen control ran a
short warmup. Their capacity and warmup histories differ.

All **23 actual-model API checks** pass at native allocated capacity with Q8,
NextN and opt-in FP16-input attention. That covers JSON/SSE parity, Unicode,
structured tool arguments and history, truncation safety, validation failures,
context rejection and recovery.

The native-capacity server returned **`CEDAR_9482` exactly from 260,048 prompt
tokens**, with eight generated tokens, in **1,016.34 seconds** (16.94 minutes).
A fresh short request then returned a different exact key in 0.175 seconds.
The server stopped and all temporary power settings were restored. This proves
execution and one synthetic retrieval near the native limit; it is not a
long-document accuracy study or a 260K repository-task acceptance.

Earlier scalar and FP32-BLAS native probes were deliberately stopped for tuning
after their 62K checks; they are not counted as native-length passes. The initial eight-query prototype
was also stopped during its 62K prefill and is not a long-context pass.

## Matched server measurements

The canonical runner used one reusable server per engine, one discarded warmup
and five measured requests per workload. Both servers allocated **262,144 tokens**,
used the same GGUF and prompts, and disabled prefix reuse. ZINC used Q8 KV with
opt-in FP16-input attention and NextN; llama.cpp used `q8_0` KV and ordinary
decoding. Their quantized cache representations differ. The prompts below are
**58–349 tokens**, so these numbers describe short requests at native allocated
capacity, separately from the 260K retrieval above.

| Workload          | ZINC decode tok/s | llama.cpp decode tok/s |
| ----------------- | ----------------: | ---------------------: |
| Quick Chat        |             63.52 |                  29.43 |
| Coding Review     |             76.20 |                  29.33 |
| Incident Context  |             73.93 |                  29.37 |
| Long Coding Draft |             73.11 |                  29.39 |

All output budgets and prompt counts match. The captured previews pass the
output check after correcting a false positive for a valid Markdown table
delimiter in the long coding plan. The original flag and corrected classifier
review are retained in the portable evidence; timing samples were not changed.

A separate 32K F32 control checks the default path: captured text and token
counts match on all four workloads. Decode changes range from **−0.09% to
+0.08%**, and prefill from **−0.60% to −0.32%**. These small changes do not establish
a default-path speedup. Shared CPU work was active during the campaign; each
engine's measured host-load samples are retained in the evidence.

[Portable evidence](https://zolotukhin.ai/zinc/validation/rocm-native-context-2026-10-26.json)
pins runtime commit `59e91681`, binary/source/GGUF hashes, precision choices,
individual samples, failed trials and cleanup results.

## Qwen 3.5, 3.6 and 3.8: the 262,144-token default

Managed `qwen35-9b-q4k-m`, `qwen36-27b-q4k-m` and `qwen38-27b-q4k-m` start at
their native 262,144 tokens on ROCm when no `-c` is given. Past 131,072 tokens
the cache is Q8, so a default start is a Q8 start. A shorter `-c` takes F32
while the whole plan leaves 1 GiB of the card free, so that prompts can be read
in chunks: up to 110,592 tokens of the 9B on a 16 GB card, or 77,824 of the 3.8
27B on a 32 GB card. Above that one slot takes Q8 too. `ZINC_KV_CACHE=f32` or
`q8` decides it instead. Without `-c`, ZINC lowers the default in 4,096-token
steps until the weights, KV cache, recurrent state, prefill and attention
scratch and, with a NextN block, drafting state fit the card with 1 GiB to
spare; `--check` prints that plan. A server at such a context has one request
slot. `--parallel 2` or more gives each slot an F32 cache of the longest context
that fits. With a shorter `-c` and no `--parallel`, it takes as many of the
usual four slots as the card holds with that room to spare: the 9B gets four
slots of 16,384 tokens on a 16 GB card, three of 24,576 or two of 32,768.

Two kernels read either cache:

- Decode attention splits each head's keys over up to 256 workgroups and
  combines them, as Qwen4's does. That holds in the CLI, in one or several
  server slots and in a NextN verify, which attends row by row with the same
  kernels. `ZINC_ATTN_SPLIT=0` keeps one workgroup per head.
- Prompt attention multiplies F16 tiles of 1,024 keys, expanded once per KV
  head, with F32 scores and softmax state: Qwen4's prompt attention.
  `ZINC_F32_ATTN_BLAS=0` returns to the Q8 BLAS path with FP32 inputs. That
  reverses the earlier choice to keep FP16 inputs opt-in (see
  [precision](#precision-is-an-explicit-choice)); the parity rows below are
  what it rests on. A tile of at least 1,024 query rows per KV head computes
  its scores and softmax in one kernel that reproduces hipBLAS's results
  word for word, so the F32 scores never reach memory. ZINC checks that at
  startup on the model's own shapes, odd chunk lengths included, keeps the
  GEMM if any word differs, and logs which path it took;
  `ZINC_F32_ATTN_FUSED=0` keeps the GEMM. The same kernel also runs the
  tile's P.V product word for word, so the F16 probabilities stay on chip
  too. The startup check covers it at the same lengths and falls back to the
  P.V GEMM alone if it differs; `ZINC_F32_ATTN_FUSED_PV=0` keeps that GEMM.

An F32 cache, at 131,072 tokens or fewer, takes the same prompt attention by
default since 0.5.1; before, it was opt-in. On the R9700 with 4K, 32K and 59K
prompts it made prefill 1.8, 8.2 to 9.2 and 12.9 to 14.4 times faster on
Qwen 3.5 9B, 3.6 27B and 3.8 27B, kept decode within 0.2% and used 0.5 to
0.76 GiB more card memory. Teacher-forced over 128 positions of the same text,
mean negative log-likelihood went from 0.3007 to 0.2954 (Qwen 3.8, 4K), 0.2459
to 0.2443 (Qwen 3.8, 32K) and 0.1548 to 0.1547 (Qwen 3.6, 32K); the top token
matched at 126 or 127 of 128 positions, the others near-ties.
`ZINC_F32_ATTN_BLAS=0` keeps the F32 cache's own prompt kernels.

An F32 cache, and a Q8 cache of 131,072 tokens or fewer, split decode attention
since 0.6.0. Before, one workgroup per head read every key, so a reply
slowed down behind a long text. Qwen 3.5 9B on an RX 9070 XT, milliseconds a
token at `-c 40960` for one request and `-c 18432` for each of several:

| Tokens before the reply | About 50 | 1,900 | 4,430 | 8,680 | 15,000 | 26,209 |
| ----------------------- | -------: | ----: | ----: | ----: | -----: | -----: |
| One request, before     |     11.0 |  11.7 |  12.7 |  27.8 |   39.2 |   57.3 |
| One request             |     11.0 |  11.3 |  11.7 |  12.2 |   12.9 |   14.0 |
| Two at once, before     |     15.1 |  16.7 |  18.7 |  32.0 |   42.0 |        |
| Two at once             |     15.1 |  15.7 |  16.4 |  17.4 |   18.6 |        |
| Four at once, before    |     25.8 |  27.7 |  29.7 |  42.4 |   52.3 |        |
| Four at once            |     25.7 |  26.8 |  28.1 |  30.0 |   32.3 |        |

On the R9700, Qwen 3.8 27B went from 72 to 34 ms a token behind 10,900 tokens
without drafting, and from 28.7 to 16.4 ms with it. The split adds the same
products in another order, so a reply can be worded differently than before.
Teacher-forced over 2,056 tokens of documentation, source code, blog posts and
JSON, the 9B's mean negative log-likelihood was 1.305 before and 1.306 after,
and its first choice was right 1,401 to 1,403 times with either.

Measured on the R9700 with the managed Q4_K_M GGUFs, one server at the
default context, prompt cache off. Prefill is the server's own prompt timing
for one request; decode is that request's reply: 128 tokens, or at 258K the
27 to 29 tokens of a recall answer. Held is card memory in use after loading,
and peak the most during the requests, both less the idle card's. Recall
is three prompts of about 258,000 tokens, each with three passphrases planted
at 10%, 50% and 90%. Parity is 32 greedy tokens forced after a 200,000-token
prompt, against llama.cpp 2ce91a907 with a `q8_0` cache: top-1 agreement, and
mean and largest |Δ log p| of llama.cpp's top token.

| Model                  | Held / peak     | Prefill 4K / 32K / 128K / 258K      | Decode after 4K / 32K / 128K / 258K | Recall at 258K | 200K parity                 |
| ---------------------- | --------------- | ----------------------------------- | ----------------------------------- | -------------- | --------------------------- |
| Qwen 3.5 9B            | 10.3 / 12.9 GiB | 5,084 / 4,634 / 3,436 / 2,562 tok/s | 86.9 / 74.4 / 49.4 / 34.7 tok/s     | 9 of 9         | 32/32, 0.019 mean, 0.23 max |
| Qwen 3.6 27B           | 25.5 / 29.2 GiB | 957 / 863 / 536 / 353 tok/s         | 31.8 / 27.8 / 19.3 / 14.0 tok/s     | 9 of 9         | 32/32, 0.012 mean, 0.17 max |
| Qwen 3.8 27B, NextN on | 27.0 / 30.8 GiB | 1,436 / 1,338 / 995 / 741 tok/s     | 70.4 / 47.2 / 23.7 / 18.3 tok/s     | 9 of 9         | 32/32, 0.012 mean, 0.14 max |

The prefill of the 9B and of 3.8 27B was measured again for 0.7.0, on prompts of
4,081, 29,251, 121,061 and 243,404 tokens: the longest takes the 27B 328 seconds.
Everything else, and the 3.6 row, is from before 0.5.0. The 3.8 row drafts with
its NextN block. With `ZINC_MTP=0` its 128K reply is the same text and decodes at
19.3 tok/s. With `--parallel 4` the 3.8 server fits four F32 slots of 12,288
tokens.

A short prompt at the default context still runs on the Q8 cache and the two
kernels above, so its output differs slightly from F32's. The rows below are
teacher-forced on llama.cpp's greedy text with its f16 cache, over four
4,000-token prompts and 32 tokens each (128 positions): how often the top
token agrees, and the mean |Δ log p| of the second-named side's top token.

| Model        | Q8 default vs F32 | F32 vs llama.cpp | Q8 default vs llama.cpp |
| ------------ | ----------------- | ---------------- | ----------------------- |
| Qwen 3.5 9B  | 123/128, 0.028    | 117/128, 0.082   | 122/128, 0.074          |
| Qwen 3.6 27B | 126/128, 0.028    | 123/128, 0.021   | 125/128, 0.027          |
| Qwen 3.8 27B | 125/128, 0.030    | 125/128, 0.025   | 126/128, 0.025          |

llama.cpp's own `q8_0` cache kept its f16 greedy text for between 2 and 32 of
the 32 tokens on the same prompts.

A 16 GB card keeps all 262,144 tokens of the 9B. The table is from an RX 9070 XT
at that default, measured as above with ROCm 10.2 (2026-12-26). The server held
10.4 GiB after loading and at most 12.9 GiB, and named all three passphrases of
the longest prompt:

| Prompt tokens | Prefill, tok/s | Decode after it, tok/s |
| ------------: | -------------: | ---------------------: |
|         4,160 |          4,588 |                   79.6 |
|        32,110 |          4,230 |                   69.9 |
|       131,154 |          3,185 |                   47.6 |
|       261,947 |          2,411 |                   34.0 |

The 27B models take the [reduced-memory
placement](ROCM.md#larger-models-on-the-rx-9070-xt) there. Their default, up to
12,288 tokens, is what the weights leave once they are loaded: 11,264 on that
card. The scratch of a prompt chunk and the caches are cut from a few
allocations, because ROCm hands out device memory in steps of 2 MiB, and the
buffers of an attention, delta-net or feed-forward block use the same memory.
Chunks have 224 tokens, or fewer where less is free. A 10,224-token prompt was
read at 1,182 tok/s, and the reply after it came at 30 tok/s. Logits behind a
1,200-token prompt are the same to the last bit at 2,048, 8,192 and 11,264
tokens.

## Inkling 2 Mini: the 262,144-token default

Managed `inkling-2-mini-q4-0` and `inkling-2-mini-uncensored-ad-q4k` start at
262,144 tokens on ROCm when no `-c` is given; the model was trained for
1,048,576. Its one request slot reserves:

- an F16 cache of the whole context for each of its 8 global-attention visits:
  8 GiB at 262,144 tokens;
- 1,087 rows for each of its 40 sliding-window visits: the 1,024-token window
  plus one 64-row prompt panel;
- prompt attention's 128-key partial results for one panel across the whole
  context: 1.52 GiB at 262,144 tokens.

Without `-c`, ZINC lowers the default in 4,096-token steps until the weights,
those buffers and 0.6 GiB for the rest of the engine fit the card with 1 GiB to
spare. It never goes below 4,096, which is all that plan finds on a 16 GB card.
0.6.0 therefore fits it again once the weights are loaded, in
1,024-token steps and with 256 MiB to spare: an RX 9070 XT gets 24,576 tokens,
or 19,456 with 200 MiB in use by a desktop. With a DSpark drafter it keeps
4,096. `--check` prints the plan. Prompt chunks wider than 64 tokens take their
scratch, about 0.5 GiB at 1,024 tokens, only from memory beyond that plan; see
[prompt chunk size](RUNNING_ZINC.md#prompt-chunk-size-on-rocm).

The allocated context does not slow a short prompt. The same 3,935-token chat
request and 4,660-token raw completion were measured on the R9700:

| Checkpoint         | `-c 8192`        | Default 262,144  | Before this change, 4,096 |
| ------------------ | ---------------- | ---------------- | ------------------------- |
| Q4_0               | 849 / 78.3 tok/s | 846 / 78.2 tok/s | 845 / 78.3 tok/s          |
| Uncensored AD-Q4_K | 135 / 26.6 tok/s | 135 / 26.9 tok/s | 135 / 26.9 tok/s          |

Each cell is prefill / decode. The raw completion's 32 tokens were
byte-identical at `-c 8192` and 262,144 for both checkpoints. The uncensored
checkpoint is slower at every context because its Q4_K and Q5_0 experts take
the generic kernels; only Q4_0 experts are repacked for the Q8-activation path.

Measured on the R9700 with the managed Q4_0 GGUF, one server at the default
context (2026-12-26). Each prompt is documentation with three passphrases to
find; prefill and decode are the server's own timings, decode over the greedy
reply of 529 to 1,024 tokens. 0.5.1's rates are from the 0.5.0 measurements,
whose engine it kept:

| Prompt tokens | Read in | Prefill | 0.5.1 | Decode after it | 0.5.1 | Recall |
| ------------: | ------: | ------: | ----: | --------------: | ----: | ------ |
|         4,096 |   1.4 s |   3,009 |   847 |            85.4 |  78.0 | 3/3    |
|        32,768 |  14.1 s |   2,331 |   564 |            74.4 |  62.8 | 3/3    |
|       131,072 |   105 s |   1,246 |   267 |            51.3 |  35.5 | 3/3    |
|       258,000 |   334 s |     751 |   156 |            34.7 |  22.2 | 3/3    |

Rates are tokens per second. The longest prompt began with 7,168 tokens the
server still had from the one before, so it read 250,539. The server held
24.6 GiB after loading and as much after that prompt.

On a 16 GB RX 9070 XT at its default of 24,576 tokens, with 512-token chunks and
15.5 GiB held (2026-12-26, decode over 128 tokens):

| Prompt tokens | Prefill | Decode after it |
| ------------: | ------: | --------------: |
|         1,022 |   2,965 |            84.2 |
|         4,171 |   2,651 |            84.1 |
|        12,252 |   2,497 |            80.4 |
|        19,692 |   2,327 |            77.2 |

At `-c 4096` the same card reads a 3,161-token prompt at 2,955 tok/s in 1,024-token
chunks, where builds that kept 64-token chunks there read it at 1,038. It found
all three passphrases in a prompt of 19,221 tokens.

Every global visit reads all keys before a token, so the rates fall with length.
0.6.0 is faster through four changes, all with the same logits to
the last bit:

- Prompts come in chunks of 1,024 tokens instead of 64.
- Attention reads 128 keys from memory once for 24 queries (8 tokens and the 3
  heads that share a K/V head), where each query used to read them for itself:
  `inkling_attention_far` and `inkling_attention_near` in
  `src/shaders/cuda/inkling.cu`. `ZINC_INKLING_ATTN_SHARED=0` goes back.
- The 4-bit matrix products, most of them the experts', fetch the inputs of 64
  tokens once for 256 rows of weights, where every 16 rows used to fetch them:
  `inkling_q4_0_panel`. `ZINC_INKLING_Q4_PANELS=0` goes back.
- Launches that need nothing from each other run side by side, and the longest two
  go out in parts: a launch that takes more than 1 ms to hand out is interrupted
  by the driver, and the card then idles for a quarter of a millisecond. A
  convolution takes 64 tokens at a time: `inkling_conv_prefill`.

`tools/validate_rocm_inkling_attention.c` and `tools/validate_rocm_inkling_prompt.c`
compare the new kernels with the earlier ones word for word.

`ZINC_INKLING_WHOLE_CHUNKS=1` reads prompts 1.6 to 3.1 times as fast again. A
chunk's 1,024 tokens then go through attention in one piece, on the GPU's matrix
units (`inkling_attention_far_chunk` and `inkling_attention_near_chunk`), and
through each hipBLAS product in one call instead of 16. The same server and
prompts:

| Prompt tokens | Read in | Prefill | Default | Recall |
| ------------: | ------: | ------: | ------: | ------ |
|         4,096 |   0.9 s |   4,775 |   3,009 | 3/3    |
|        32,768 |   7.2 s |   4,544 |   2,331 | 3/3    |
|       131,072 |  40.2 s |   3,260 |   1,246 | 3/3    |
|       258,000 |   107 s |   2,344 |     751 | 3/3    |

It is off by default because it adds the same numbers in another order, which
changes the last bits of the logits: where two next tokens are nearly as likely,
a reply can take the other one. How much that is:

- Over 84 random prompt chunks, attention's results are within 0.8 millionths of
  double precision (root mean square), and within 0.4 millionths with the
  default's kernels: `tools/validate_rocm_inkling_chunk_attention.c`.
- Over 2,000 tokens of real text after 15,000, 60,000 and 120,000 others, the
  mean log loss moves by -0.001, -0.002 and +0.005, and another token is the most
  likely one at 38, 70 and 47 places. Adding the default's own partial sums in
  reverse order does as much: +0.002, 0.000 and +0.003, at 40, 74 and 53 places.

Decoding, drafting and prompts of fewer than 16 tokens stay as they are.

In 0.5.0 the 32 greedy tokens of a raw completion were compared with llama.cpp's
(2ce91a907), both with F16 caches. At 32K they are identical. At 200K they part
at the fourth token, where llama.cpp's top three were within 0.36 of each other
in log probability (`DRAFT` −1.21, `FULL` −1.29, `VOC` −1.56) and ZINC took
`VOC`; both continue coherently.

Recall was tested further with three greedy chat requests at about 258,000
tokens, each asking for three passphrases placed near tokens 27,800, 129,400 and
232,900. The two that ask only for the passphrases answered 3/3 after about 180
tokens. The third also asks for a detailed summary of the documents. ZINC's reasoning
names all three passphrases in its first 500 characters, as llama.cpp's does,
but its greedy path then falls into a repeating list of the documents'
sections and spends the 4,096-token budget there, while llama.cpp's answers
in 2,606. Teacher-forced on llama.cpp's reply after the same prompt, ZINC's
mean negative log-likelihood is 0.201 nats per token against llama.cpp's own
0.195, the gap stays near 0.006 in every quarter of the reply, ZINC's top
token matches llama.cpp's at 97.2% of positions, and both put every
passphrase token at a probability near 1. The two engines read the context
the same way; the miss is the greedy path parting at a near tie and then
looping.

Inkling reasons before its visible answer even with `enable_thinking: false`,
and a short `max_tokens` can end inside that reasoning with empty content:
128 tokens did, at every prompt length above. The first two recall requests
had 1,024 and answered after about 180. Give chat requests a budget of several
hundred tokens. The ROCm engine decodes Inkling greedily whatever the request's
`temperature`, so an open-ended request over a long context can loop in its
reasoning, as the third recall request did.

## Qwen4 35B-A3B

Qwen4 35B-A3B has 10 full-attention layers, plus one in its MTP block, each
with two KV heads of 256 dimensions. Past 2,051 tokens they attend through QSA
sparse attention, which picks key blocks by its own F16 indexer keys. Those
are computed from each layer's input, not read from this cache.

```text
F32 bytes = tokens × 11 layers × 2 × 2 heads × 256 dimensions × 4
Q8 bytes  = tokens × 11 layers × 2 × (2 × 256 / 32) × 36
```

| Allocated context |   F32 KV |    Q8 KV |
| ----------------: | -------: | -------: |
|            65,536 | 2.75 GiB | 0.77 GiB |
|           131,072 |  5.5 GiB | 1.55 GiB |
|           262,144 |   11 GiB | 3.09 GiB |
|           393,216 | 16.5 GiB | 4.64 GiB |
|           524,288 |   22 GiB | 6.19 GiB |

Since 0.7.0 the MTP block is not loaded where the block drafter drafts,
which is the default. That leaves the 10 layers, and each figure above is 9%
smaller.

The managed id starts at the model's whole 1,048,576 tokens since 0.7.0
(393,216 in 0.5.1 and 0.6.0), of which the card holds the cache of the first 262,144.
[Contexts past 262,144 tokens](#contexts-past-262144-tokens) has the
measurements.

Every kernel that reads the cache has a Q8 form, instantiated from the F32
kernel's template: decode and speculative-verify attention, split-key
attention, the QSA key-list forms of both, the BLAS path's F16 tile prepare
(prefill, and verification past 2,051 tokens), QSA's block-sparse prefill
attention, and the F16 staging that attention used to read
(`ZINC_QSA_DIRECT_KV=0` still does). `tools/validate_rocm_q8kv_twins.c` runs
each pair on one cache: the production writer's Q8 blocks, and for the F32
kernel the values those blocks decode to. All 139 cases pass. Attention outputs
are byte for byte the same in all 19 attention cases (decode, verify batches
of 2 to 8 rows, split-key attention over up to 70,001 keys, QSA lists of up to
8,195 keys) and agree with double-precision math. Of 277.9 million F16 copies,
15,607 differ by one F16 step: the F32 kernel rounds a decoded value twice, to
F32 and then to F16, and in every such case the Q8 kernel's value is the
nearer one. The block-sparse attention, which converts the cache to F16 as
the staging kernel does, gives the staged attention's bytes on each cache in
all 10 of its cases (37 to 2,048 tokens over random, empty and full block
selections, up to 266,240 positions). The word-scan tile list
(`ZINC_QSA_TILE_WORDS=0` restores the per-block scan) writes the same entries
and counts as the per-block list, and the pipelined attention
(`ZINC_QSA_ATTN_PIPE=0`) and its per-wave step skip (`ZINC_QSA_WAVE_SKIP=0`)
give the plain kernel's bytes on the F16 staging, F32 and Q8 caches in all
eight of their cases. The plain kernel is also checked, at three tokens a case,
against double-precision attention over exactly the keys each token selected:
the worst error is 0.0011 × (1 + |exact value|). The own-block order's lists
(below) hold the per-block list's entries, and its attention stays within
0.00018 of the position-order result in those cases. The
[prompt attention in two launches](#a-prompt-chunks-sparse-attention-in-two-launches)
gives the separate launches' bytes in all eight of its cases (28 to 2,048 tokens,
up to 266,240 positions), from the projections to the gated F16 output.

Measured on the R9700 with the managed Q4_K_M GGUF and its MTP block loaded,
one server slot, drafting off. Held after loading is with drafting at its
default; drafting off holds 0.55 GiB less. Each prompt hides a passphrase in
its first pages; decode is 256 tokens of a second request over the same
documents. The table was measured for #195 (0656eef2), before #206 sped up
block selection and #208 reserved the run-time scratch at startup, and has not
been measured again since.

| Context | Cache | Held after loading | Prompt tokens | Prefill tok/s |     Peak | Recall | Decode tok/s |
| ------: | ----- | -----------------: | ------------: | ------------: | -------: | ------ | -----------: |
|  65,536 | F32   |           25.5 GiB |        58,496 |         6,010 | 29.8 GiB | pass   |        107.1 |
|  65,536 | Q8    |           23.5 GiB |        58,496 |         6,068 | 27.8 GiB | pass   |        105.6 |
| 131,072 | F32   |           28.5 GiB |       120,506 |         5,373 | 31.5 GiB | pass   |        101.3 |
| 131,072 | Q8    |           24.5 GiB |       120,506 |         5,526 | 29.0 GiB | pass   |        100.1 |

At 262,144 tokens, which F32 cannot allocate, Q8 holds 28.2 GiB after loading
(27.7 GiB with drafting off), because the run-time scratch is reserved at
startup since #208, and peaks at 31.5 GiB. On main c42fd305, with two fresh
servers in each mode and the prompt cache off, a 257,999-token prompt
prefilled at 5,089 tok/s (50.7 s) with drafting on and 5,241 tok/s (49.2 s)
with it off, and passphrases planted at 10%, 50% and 90% of it were recalled
in every run; a 130,281-token prompt prefilled at 5,620 and 5,767 tok/s. After
the 257,999-token prompt, a 512-token reply decoded at 137 tok/s with drafting
and 96 without, and a 33-token reply at 184–189 and 96.7. Measured with the
table, a 4,646-token prompt prefills at 6,857 tok/s with F32 and 6,844 with
Q8, and both decode at 114 tok/s. Q8's 3% lead at 128K comes
from memory, not from attention: a weight whose F16 copy fits in the prefill
weight cache skips a conversion on each use, and the smaller KV cache leaves
room for more of them.

Quality, as mean KL divergence and same-top-token rate over plain decode.
Against the BF16 model, the first 8 of the 16 2,048-token chunks of the
[FITQ](ROCM.md#fitq-routed-experts-experimental) comparison's corpora, scoring
positions 1,024–2,047 of each (8,184 per corpus):

| Corpus                   | F32 KLD         | Q8 KLD          | Same top, F32 | Same top, Q8 |
| ------------------------ | --------------- | --------------- | ------------: | -----------: |
| Wiki text                | 0.0549 ± 0.0020 | 0.0543 ± 0.0020 |        91.41% |       91.72% |
| ZINC's Zig code          | 0.0163 ± 0.0006 | 0.0169 ± 0.0007 |        97.21% |       97.10% |
| Coding-agent transcripts | 0.0400 ± 0.0017 | 0.0410 ± 0.0018 |        93.96% |       93.92% |

Those positions stay below 2,051. Against llama.cpp running the same Q4_K_M
GGUF with its F16 cache, at positions 8,192–16,383 of one 16,384-token wiki
chunk, where QSA is active: F32 0.0185 ± 0.0007 and Q8 0.0191 ± 0.0008, same
top token 95.20% and 95.18%.

Deep in a long prompt, Q8 against F32 directly: KL(F32 ‖ Q8) over the 2,048
positions after a 2,048- or 116,000-token prefix of each corpus, at
`-c 131072` with drafting and the prompt cache off. The NLL difference is Q8
minus F32 on the real next token. A control comparing F32 with itself gives
exactly 0.

| Corpus                   |  Prefix | Mean KLD        | Same top | NLL difference   |
| ------------------------ | ------: | --------------- | -------: | ---------------- |
| Wiki text                |   2,048 | 0.0096 ± 0.0006 |   96.19% | +0.0044 ± 0.0033 |
| Wiki text                | 116,000 | 0.0075 ± 0.0004 |   96.24% | −0.0044 ± 0.0031 |
| Coding-agent transcripts |   2,048 | 0.0064 ± 0.0005 |   97.85% | +0.0026 ± 0.0025 |
| Coding-agent transcripts | 116,000 | 0.0039 ± 0.0006 |   99.07% | −0.0045 ± 0.0024 |
| ZINC's Zig code          |   2,048 | 0.0028 ± 0.0004 |   99.37% | −0.0019 ± 0.0018 |
| ZINC's Zig code          | 116,000 | 0.0004 ± 0.0001 |   99.95% | −0.0007 ± 0.0010 |

No NLL difference is more than two standard errors from zero. KLD is lower
deep in each corpus partly because the model is more confident there
(perplexity falls from 7.9 to 3.2 on wiki text), so this shows that Q8's
effect on the output does not grow with depth, not that its cache error
shrinks. Past 2,051 tokens QSA attends to at most 2,048 keys, which bounds how
much cache error reaches any token.

From 32,768 tokens on, a prompt chunk selects its key blocks without writing
every block's score to memory. It guesses a threshold for each token from one
block in 16, marks the blocks whose upper bound reaches a guess, and scores only
those exactly. A token whose guess let through too few or too many blocks is
selected from all its scores. The guess never decides which 512 blocks a token
gets, only how they are found: `tools/validate_rocm_qsa_top.c` compares them
with the full selection's, and `ZINC_QSA_TOP=0` restores that. Selecting for a
2,048-token chunk in one layer, on the R9700:

| Chunk at | Every score in memory |  Without |      |
| -------: | --------------------: | -------: | ---: |
|   32,768 |                779 us |   573 us | -26% |
|  131,072 |              2,400 us | 1,221 us | -49% |
|  262,144 |              5,277 us | 1,961 us | -63% |
|  393,216 |             10,114 us | 2,724 us | -73% |
|  524,288 |             13,690 us | 3,372 us | -75% |

A score pass at the default 393,216-token context holds 85 tokens, which leaves
8 of a chunk over. Those take the per-token kernels as before, whose sums round
differently, and their pass comes on top of the table's times. At that context a
131,793-token prompt with a 128-token reply took 21.0 s instead of 22.2, and a
383,201-token one 63.9 instead of 71.3, with the same replies.

Prefill attention past 2,051 tokens takes each 16-token tile through the key
blocks any of its tokens selected, masking each token to its own. The tile's
list is ordered by which of its 4-token quarters see each block, so a wave
skips more of the steps its tokens do not see. Every token attends to exactly
its own blocks, but they reach the online softmax in another order, which
changes the rounding: this one step is not bit for bit
(`ZINC_QSA_OWN_ORDER=0` keeps position order). It is 1.1% faster at 32,768
tokens and 1.5% at 120,000 and 240,000. Teacher-forced over the same 64 tokens
after each prompt at `-c 262144`, mean NLL and top-1 matches:

|  Prompt | Position order | Own order     | hipBLAS attention | llama.cpp (q8_0) |
| ------: | -------------- | ------------- | ----------------- | ---------------- |
|  32,768 | 0.0031, 64/64  | 0.0036, 64/64 | 0.0057, 64/64     | 0.0038, 64/64    |
| 120,000 | 0.0025, 64/64  | 0.0018, 64/64 | 0.0026, 64/64     | 0.0016, 64/64    |
| 250,000 | 0.0312, 64/64  | 0.0295, 64/64 | 0.0307, 64/64     | 0.0299, 63/64    |

The hipBLAS attention (`ZINC_QSA_SPARSE_ATTN=0`) is the same math with other
rounding, and moves NLL further from position order than the own order does.
With an F32 cache at 120,000 tokens the two orders give 0.0020 and 0.0022.
Greedy continuations of 64 tokens after the 32,768- and 120,000-token prompts
are the same in both orders, and three ~258K prompts with codes at 10%, 50%
and 90% recalled all three each through the server.

### Contexts past 262,144 tokens

`-c` accepts more than 262,144 tokens in earlier releases too, but their
prefill slowed down with the square of the prompt there. The block-sparse
attention's tile lists packed a key block's number into 16 bits, 262,144
tokens' worth, and any larger context fell back to dense attention over the
whole cache. The lists now hold 32-bit block numbers
([#301](https://github.com/zolotukhin/zinc/pull/301)). The attention itself
does the same arithmetic, so contexts up to 262,144 tokens give the same
replies as before.

QSA's raw indexer keys also stopped growing with the context. Each layer kept
an F16 key for every position, 2,816 bytes a token over the 11 layers, but only
reads the last few when a block of four completes. They now live in a ring of
at most 65,536 rows, 176 MiB in all, instead of 704 MiB at 262,144 tokens and
1,408 MiB at 524,288.

One managed Qwen4 server for each context, all on #301's build with drafting
at its default, on 2026-12-18. The prompts are read from the start each time:

| `-c`    | Held after loading |     Peak | 34,224 tokens | 84,679 tokens | 142,016 tokens |
| ------- | -----------------: | -------: | ------------: | ------------: | -------------: |
| 262,144 |           27.0 GiB | 30.6 GiB |        5.00 s |       12.96 s |        22.20 s |
| 393,216 |           28.7 GiB | 31.5 GiB |        5.19 s |       13.01 s |        22.57 s |
| 524,288 |           30.4 GiB | 31.5 GiB |        5.37 s |       13.47 s |        23.50 s |

A larger cache leaves less for the F16 weight cache, hence the slower prompts:
a weight without a cached F16 copy is converted on every use. 0.6.0
converts a block of 32 values at a time instead of one, 1.5 to 2.7 times as fast
with the same result (`ZINC_F16_CONVERT_WIDE=0` keeps the old kernels), which
reads a 16,384-token prompt 0.9% faster with the memory `-c 393216` leaves and
2.5% faster with what `-c 524288` leaves.

At `-c 393216` a 387,090-token prompt took 68.8 s and at `-c 524288` a
510,743-token one 99.1 s, each with its three planted codes recalled. Before
#301, a 389,185-token prompt at `-c 393216` took 368 s.

### Past what the card holds

Qwen4 was trained for 1,048,576 tokens, and that is what the managed id starts with
since 0.7.0. ZINC keeps the K/V of the first 262,144 tokens in device
memory and the rest in pinned system memory, and does the same for any `-c` past
what fits beside the weights (with fewer tokens on the card when something else
holds part of it). More would fit, but the F16
copies of the weights that prompts use need the room: with 393,216 tokens on the
card, a 1,048,576-token server had space for 2,235 MiB of them, with 262,144 for
all, and read an 863,706-token prompt as fast (104.8 and 105.4 s).

- Each K and V buffer is one address range, with card memory behind its first
  part. System memory goes behind the rest 16,384 tokens (180 MiB) at a time
  when a conversation gets that long, and back to the system when a shorter one
  follows. The whole window takes 8.4 GiB.
- The default is lowered to what the system memory available holds with 5 GiB to
  spare, or to 393,216 tokens on the card where that is more. An explicit `-c` is
  taken as given: loading fails with an explanation when the system part would leave
  less than 4 GiB of the memory available at that moment. When memory runs short
  later, a
  conversation that needs more gets a 503 before any of its prompt runs, and
  shorter ones keep working.
- Sparse attention reads only the 512 blocks a token selects, and the tokens of
  a prompt chunk select many of the same ones. A chunk copies each block of the
  system part that it needs once into one of 65,535 slots on the card (288 MiB)
  and then attends as usual. `ZINC_QSA_FAR_SLOTS` sets how many slots there are;
  with 0 every read crosses the bus. Decode reads its blocks over the bus.

Where the cache lives does not change the output. `tools/validate_rocm_qsa_far.c`
compares the attention over a split cache, staged and over the bus, with the
same cache in device memory, byte for byte. Greedy 128-token replies to prompts
of up to 392,959 tokens were the same with the whole cache on the card, with the
first 262,144, 131,072 or 65,536 tokens there (`ZINC_KV_DEVICE_TOKENS`), and at
`-c 1048576`.

One server at `-c 1048576` on the R9700, on 2026-12-26, with MTP at its default
and again with `ZINC_MTP=0`. Every prompt is read from its start and gets a
greedy reply of 128 tokens, the last one of 41:

| Prompt tokens | Time to read |      Prefill | Decode, MTP on | Decode, MTP off |
| ------------: | -----------: | -----------: | -------------: | --------------: |
|        34,443 |        3.3 s | 10,460 tok/s |      267 tok/s |       148 tok/s |
|       142,013 |       14.2 s |  9,967 tok/s |      268 tok/s |       146 tok/s |
|       190,984 |       19.5 s |  9,795 tok/s |      247 tok/s |       145 tok/s |
|       392,959 |       42.4 s |  9,259 tok/s |      241 tok/s |       137 tok/s |
|       657,297 |       76.2 s |  8,623 tok/s |      241 tok/s |       132 tok/s |
|     1,015,125 |      129.8 s |  7,819 tok/s |      265 tok/s |       121 tok/s |

Both servers recalled all three codes planted in the longest prompt. With MTP the
server held 27.8 GiB after loading and peaked at 31.4 GiB, the MTP block included;
without it, the default since 0.7.0, the figures are 26.7 and 30.3 GiB. At `-c 393216`, whose
cache is all on the card (28.6 and 31.5 GiB), the first four prompts read at
10,387, 9,887, 9,722 and 9,339 tok/s and decoded at 261, 266, 245 and 252 tok/s:
the longer window costs shorter prompts nothing to speak of, and a reply behind
393,000 tokens 4% of its speed.

### Request slots that share their memory

With `--parallel 2` to `8` each slot used to get a fixed part of 262,144 tokens,
32,768 of them with eight slots, however long or short the conversations were. Now
each slot has addresses for a whole context (the default one, up to 0.7.0 262,144
tokens, or what `-c` says) and gets memory for it in steps of 16,384 tokens (260 MiB) as its
conversation grows. All slots together have GPU memory for 262,144 tokens, as
before. A server without `--parallel` works like this too after 0.7.0, on a card that
holds the whole model: eight slots, each with addresses for the default context. When a conversation needs a step and none is free, in this order:

1. Steps that no conversation uses any more move over from another slot.
2. A conversation that waits for its next turn gives up K/V rows, the longest
   unused first: they move to system memory, from the end.
3. A longer conversation that is being answered gives up some of its rows.
4. The conversation keeps its own later rows in system memory.

Attention reads the rows in system memory as described above: a prompt's chunks
copy the blocks they need to the card first (up to 65,535 of them, 288 MiB, and
32,768 on a 16 GB card, as on all of them up to 0.7.0), and
decode reads them over the bus. The index keys stay on the card, a quarter of a
step, because every token reads all of them. When a waiting conversation goes on,
its rows come back if there is room or if others only wait. The server always
leaves 4 GiB of the available system memory alone. Before it would go below, it
forgets [conversations without a slot](ROCM_AGENT_CONTEXT.md#conversations-that-take-turns),
the longest unused first, and then those that wait in one. Their next turns are
read anew. A prompt that does not fit beside the requests that run waits until
one of them has ended, and the log says so. Only one that is too long by itself
gets a 503. In 0.7.0 both do.

Moving the K/V of a step takes 10 to 20 ms. One server with `--parallel 4 -c 1048576` on the
R9700, on 2026-12-26, whose conversations held 1,217,000 tokens in the end, with
12.4 GiB of them in system memory. Each reply is 160 tokens, greedy:

| Requests                                    | Prompt tokens           | First token after      |
| ------------------------------------------- | ----------------------- | ---------------------- |
| Three new conversations at once             | 94,678, 90,912, 371,256 | 9.4 s, 18.4 s, 61.1 s  |
| Their second turns at once                  | 94,862, 91,096, 371,440 | 0.13 s, 0.22 s, 0.31 s |
| A fourth conversation, which moves them out | 660,002                 | 79.8 s                 |
| The first three's third turns at once       | 95,043, 91,277, 371,621 | 0.24 s, 0.43 s, 0.60 s |

Every reply was the one a server with one slot gives. The server held 28.1 GiB
after loading and peaked at 31.6 GiB.

On a 16 GB card the cached experts hold the shared memory until a conversation
needs it. A conversation then starts with 3,584 tokens (80 MiB) and grows by as many
until it has a whole step, so that short ones cost few experts. The 144 MiB for the
blocks that prompts copy are taken only while some rows are in system memory. With one
slot, rows come in the same pieces, and those 288 MiB only for a conversation past
262,144 tokens.

None of this changes a reply. `tools/validate_rocm_qwen4_slots.mjs` compares every
row the slots decode with the same request alone, bit for bit; `--device-tokens`
makes the shared part small, so that rows move all the time.

### Launches side by side

A GPU launch normally waits for every launch before it. In a prompt chunk's MoE
block several of them need nothing from the one just before, so on ROCm they
start beside it (`hipExtAnyOrderLaunch`, as decode's fused launches do). The
shared expert's GEMMs now run first, with the top-k and the expert order beside
them; the routed up GEMM starts beside the gate GEMM, and both SwiGLUs and the
shared expert's gate scalar beside the up GEMM. Two launches also got smaller:
only the prompt's last chunk computes the output norm and head, since the
others' token is never read, and the n-gram block's convolution runs a chunk in
blocks of 16 tokens instead of walking it on one. The mixer's combine and norm,
which moves so much data that it runs at the speed of the memory, no longer
reads its result back between its two passes: each thread keeps its two values.

Each kernel reads and writes what it always did, so the output is bit for bit
the same: the logits after a prompt have the same hash with each part on and
off, and `tools/validate_rocm_prefill_twins.c` compares the two convolutions and
the two norms word for word. Prefill on the R9700, medians of interleaved runs in
one process:

| Setting                  | Effect when set to `0`                            | 4,000 tokens | 16,384 tokens |
| ------------------------ | ------------------------------------------------- | -----------: | ------------: |
| `ZINC_MOE_OVERLAP`       | Every launch of the MoE block waits its turn      |        +1.2% |         +1.0% |
| `ZINC_PLE_CONV_PAR`      | The n-gram convolution walks the chunk in a block |        +0.3% |         +0.4% |
| `ZINC_PREFILL_SKIP_HEAD` | Every chunk computes the output norm and head     |        +0.2% |         +0.2% |
| All three                | As before                                         |        +1.7% |         +1.6% |

The norm came later: `ZINC_HC_NORM_KEEP=0`, which reads the values back, takes
1.3% longer at 16,384 tokens (medians of four interleaved runs).

### An even share of the delta-net scan

A prompt chunk's delta-net scan (`ssm_delta_net_dpp`) is the one launch whose
work cannot be cut finer: each of Qwen4's 32 heads is eight groups of 16
columns, and a wave carries one group through all the chunk's tokens in order.
That makes 256 waves of the same length, exactly two for each of the R9700's 128
SIMDs, so the launch lasts as long as the fullest SIMD. As 256 workgroups of one
wave they often landed three on one SIMD and one on another. Nothing moves a
wave once it runs, and a process that placed them so kept doing it in every
layer: 1,320 us a launch and 280 us until the next one could start, against 977
and 14 when they lie evenly.

The scan now runs as 64 workgroups of four waves, each of which reserves half of
a workgroup processor's 128 KiB of shared memory. A processor then has room for
two of them and no more, which is its even share; the memory itself is not used.
A model with 48 heads (Qwen 3.8 27B) reserves a third, and reads an 8,192-token
prompt as fast as before. The bits do not depend on the launch shape, which
`tools/validate_rocm_delta_scan.c` compares.

A 16,384-token prompt on the R9700, medians of four interleaved runs in one
process, same logits:

| F16 weight cache                 | One wave a workgroup | Four, sharing evenly |       |
| -------------------------------- | -------------------: | -------------------: | ----: |
| 2,691 MiB (the default server's) |             2,291 ms |             2,170 ms | -5.3% |
| As much as fits (3,480 MiB)      |             2,257 ms |             2,134 ms | -5.4% |

`ZINC_SSM_SCAN_GROUPS=0` goes back to one wave a workgroup.

Both changes together, in one-request servers at the default 393,216 tokens:
prompt processing alone, medians of three servers each, taken in turn, with the
same replies from all nine. Of the three with one wave a workgroup, one placed
them evenly and two did not:

| Prompt | Launches in turn, one wave | Side by side, one wave       | Side by side, four waves |       |
| -----: | -------------------------: | ---------------------------- | -----------------------: | ----: |
|  4,191 |                     623 ms | 583, 615 and 616 ms          |                   584 ms | -6.3% |
| 27,315 |                   4,136 ms | 3,879, 4,082 and 4,091 ms    |                 3,887 ms | -6.0% |
| 68,085 |                  10,672 ms | 10,064, 10,552 and 10,571 ms |                10,067 ms | -5.7% |

### The delta-net scan in scalar registers

That scan still spent most of its time handing out numbers. Every step of a
state column needs the token's 128 q and 128 k values, and the kernel spread a
column over two lanes, so each value took a move of its own to reach them, at
half the speed of other instructions. `ssm_delta_net_sgpr` gives a lane one whole
column. All lanes of a wave then need the same q and k, which come through the
scalar cache into scalar registers, and the paired instructions of RDNA4 read
those at no extra cost.

Each of the 128 waves has a SIMD to itself, so nothing hides a wait and the loop
is written in assembly: a token's rows are asked for five tokens ahead, and a
barrier at every second token keeps the four waves of a head together. They share
each row while it is in the 16 KB scalar cache; a wave that fell behind would
find it gone, run three times slower and stay behind.

The sums are taken in the same order, so the output is bit for bit the same.
`tools/validate_rocm_delta_scan.c` compares outputs and state word for word, and
the logits after a prompt have the same hash. On the R9700 a 2,048-token scan
takes 382 us instead of 977. Prefill, medians of four to nine interleaved runs in
one process with the default server's 2,691 MiB of F16 weights:

| Prompt | `ZINC_SSM_SGPR=0` |  Default |       |
| -----: | ----------------: | -------: | ----: |
|    150 |           42.6 ms |  41.7 ms | -2.1% |
|  1,000 |          134.9 ms | 127.2 ms | -5.7% |
|  1,500 |          193.8 ms | 181.4 ms | -6.4% |
| 16,384 |          2,086 ms | 1,951 ms | -6.5% |

It needs a workgroup processor for every head, which are 32 in Qwen4. Smaller
cards such as the RX 9070 with its 28 keep the scan before it, and so does Qwen 3.8
27B with 48 heads; `ZINC_SSM_SCAN_GROUPS` only concerns that one.

### Convolution, scan and norm in one launch

Around that scan stood three more launches. The convolution before it wrote q, k
and v of the whole chunk to memory, 67 MB for 2,048 tokens, and the scan read
them back; the norm after it did the same with the scan's outputs. And while the
scan ran, 128 waves each at a chain of dependent sums, the vector units had
little else to do.

`ssm_prompt_fused` runs all of it side by side. A head has a workgroup of 12 waves
on a workgroup processor of its own: four scan, and eight work around them on
blocks of four tokens, two waves each for q, for k, for v with the gates, and for
the norm. v and the outputs pass through shared memory, and q and k through a ring
of 64 tokens that stays in the L2 cache, because the scan needs them in scalar
registers. Every wave publishes how far the scan may go, or how far it has gone,
and waits only for what it needs. In practice the scan hardly waits at all: the
launch takes 436 us for 2,048 tokens, where the four took about 750.

The arithmetic and its order are those of the four launches, so the results are bit
for bit the same. The SiLU and the gate use a shorter exponential inside the range
where it gives the same bits, checked for every float, and the old one outside.
`tools/validate_rocm_prefill_twins.c` compares outputs, convolution history and
state over chains of chunks of every length up to 72 tokens and up to 2,048.
`ZINC_SSM_PROMPT_FUSED=0` goes back to separate launches. Medians of interleaved
runs in one process with the default server's 2,691 MiB of F16 weights, the same
logits from both:

| Prompt | `ZINC_SSM_PROMPT_FUSED=0` |  Default |       |
| -----: | ------------------------: | -------: | ----: |
|    150 |                   41.7 ms |  40.9 ms | -1.9% |
|    300 |                   52.9 ms |  51.7 ms | -2.3% |
|    435 |                   62.4 ms |  61.0 ms | -2.2% |
|    600 |                   74.8 ms |  73.0 ms | -2.4% |
|  1,000 |                  107.7 ms | 103.8 ms | -3.6% |
|  1,500 |                  153.6 ms | 147.9 ms | -3.7% |
|  4,000 |                  384.3 ms | 367.3 ms | -4.4% |
| 16,384 |                  1,643 ms | 1,574 ms | -4.2% |

It runs wherever the scan in scalar registers does.

### The routed down projection in parts

For a 2,048-token chunk the routed experts' down projection writes 128 MiB, and
the launch after it, their weighted sum, reads all of it back from memory. Both
now run in four parts by output row. A part's 32 MiB are still in the 64 MiB
last-level cache when the sum reads them, and the next part's projection starts
beside that sum. Chunks of 513 to 1,024 tokens take two parts, shorter ones stay
whole. A row's arithmetic does not depend on its part, so the bits are the same,
which `tools/validate_rocm_prefill_twins.c` compares.

On the R9700 one launch each (`ZINC_MOE_DOWN_PARTS=1`) takes 2.0% longer for a
16,384-token prompt, 1.7% for 1,500 tokens and 1.3% for 1,000.

### A prompt chunk's mixer in one launch

Before every token mixer and every MoE block a hyper-connection mixer turns four
residual streams into the block's input. For a prompt chunk that took four
launches: add the last block's output to the streams and normalize them, project
their 8,192 columns down to 256, squash the result, and project it back up to
gate the streams. Each did little arithmetic on a lot of memory. The streams of
2,048 tokens are 67 MB, and they were read, written and read again, with a 34 MB
F16 copy written and read in between.

`qwen4_hc_mixer` does all four in one launch, 32 tokens at a time. A workgroup
keeps one stream of its 32 tokens in registers from the addition to the
projection, so the F16 copy is never written, and the way back up finds the
streams' rows still in the last-level cache. The workgroups take their work in
the order they start and count finished groups of tokens; the second half of a
group's work follows ten steps behind the first, late enough that it seldom waits
and early enough that its rows are still there.

The down projection was a hipBLAS call, and floating-point sums depend on their
order, so the kernel adds up in hipBLASLt's. That order changes with the number
of tokens: hipBLASLt has kernels of 64, 128 and 256 tokens a workgroup, and every
workgroup starts its sums at another column. At start-up the engine compares the
partial sums for all lengths from 256 tokens to a full chunk, and whole mixers for
three lengths. A length whose sums are not the same bits keeps the four launches,
and so does every length if the check fails. The log says which.

The way back up needs a sigmoid for every value of every stream. The kernel uses
a shorter one that gives the same bits for every input above -87.3. Tiles with a
gate below -87 are computed again with the long one, so the output is the same
for any input.

`ZINC_HC_MIXER=0` goes back to the four launches, which chunks of fewer than 256
tokens always use. `tools/validate_rocm_prefill_twins.c` compares everything that
later launches read.

### The routed experts in blocks of 256 rows

Multiplying Q4_K expert weights is the largest part of prompt processing. An
expert's tokens are split into tiles of up to 64, and a workgroup multiplied 128
rows of the expert with one tile. `gemm_q4k_experts_grouped_i8_m256` takes 256
rows, so a tile's activations make half as many trips from memory, and its loop
is written in assembly:

- Three activation buffers take turns in LDS. A wave stores its share of the next
  128 columns before it computes the current ones, and asks for the next weights
  as soon as registers are free, so it seldom waits for either.
- An activation row takes 144 bytes. LDS has 32 banks of four bytes, and at that
  distance eight lanes that read eight rows at once use all of them.
- The rows' scales stay in registers. They reach the lanes that need them by a
  permute with fixed selectors, which costs no more than an addition.

Every sum adds up in the order of the kernel before it, so the output is the same
word for word; `tools/validate_rocm_mixed_experts.c` compares both. On the R9700
a layer's gate or up projection for 2,048 tokens takes 357 us instead of 487, and
its down projection 549 instead of 622 as one launch. `ZINC_MOE_M256=0` goes back.
Weights of other types keep their own kernels.

An expert's gate and up projections multiply the same tile of activations, and all
that follows is their SwiGLU, packed to Q8 for the down projection.
`gemm_q4k_experts_gate_up_q8_m256` does the three in one launch: both products come
out of one loop with one staging of the activations, and only the 8 MB of packed rows
go to memory, where two launches wrote 67 MB for a third to read. For 2,048 tokens
that takes 716 us instead of 841, with the same words.
`ZINC_MOE_GATE_UP_Q8=0` keeps the three launches, and so does `ZINC_MOE_M256=0`.

Prefill with the mixer in one launch, the expert blocks of 256 rows, and gate and up
together, medians of five to seven interleaved runs in one process with the default
server's 2,691 MiB of F16 weights and the same logits from all of them. These runs
were made with the convolution, scan and norm still in separate launches:

| Prompt | None of the three | `ZINC_HC_MIXER=0` | `ZINC_MOE_M256=0` | `ZINC_MOE_GATE_UP_Q8=0` | All three |        |
| -----: | ----------------: | ----------------: | ----------------: | ----------------------: | --------: | -----: |
|    300 |           56.2 ms |           54.2 ms |           54.9 ms |                 53.4 ms |   52.8 ms |  -6.0% |
|    435 |           69.4 ms |           65.8 ms |           66.0 ms |                 64.0 ms |   62.4 ms | -10.1% |
|    600 |           84.6 ms |           78.9 ms |           80.6 ms |                 77.1 ms |   75.0 ms | -11.3% |
|  1,000 |          125.4 ms |          115.9 ms |          117.6 ms |                110.6 ms |  108.0 ms | -13.9% |
|  1,500 |          180.4 ms |          164.8 ms |          170.4 ms |                158.3 ms |  154.5 ms | -14.4% |
|  4,000 |          458.5 ms |          416.9 ms |          428.5 ms |                395.0 ms |  386.5 ms | -15.7% |
| 16,384 |          1,943 ms |          1,773 ms |          1,826 ms |                1,693 ms |  1,655 ms | -14.8% |

### A prompt chunk's sparse attention in two launches

Over the Q8 cache a prompt chunk's sparse attention took five launches: norm and
rotate the queries and keys and write K and V, list the key blocks each tile of 16
tokens needs, attend, apply the gate, and round the result to F16 for the out
projection. The queries, the gates and the F32 results, 100 MB for 2,048 tokens,
went through memory only to get from one launch to the next.

`qwen4_qsa_attention_fused_q8kv` norms and rotates its own queries, keeps them in
registers, and writes its results gated and in F16. In front of it only the K and V
part of the first launch is left (`qwen4_attn_front_kv_q8`), with the tile lists
beside it. The attention's loop is written in assembly:

- Keys and values take turns. While a step's keys are multiplied, its values are on
  their way from memory, and while the values are added up, the next step's keys
  are.
- A block's rows lie 528 and 272 bytes apart in LDS, so that the lanes of a load
  or store use different banks.
- A wave tells the others that it is done with a buffer, does work that needs
  nothing from them, and only then waits for them.
- As before, a wave skips the half steps that neither of its two tokens sees.

One layer's attention for a 2,048-token chunk, from the norm to the F16 result, in
traces of a 240,000-token prompt on the R9700:

| Chunk at | Five launches |      Now |      |
| -------: | ------------: | -------: | ---: |
|        0 |      1,170 us |   473 us | -60% |
|    2,048 |      2,165 us | 1,009 us | -53% |
|   14,336 |      3,302 us | 1,741 us | -47% |
|   61,440 |      4,356 us | 2,260 us | -48% |
|  120,832 |      3,916 us | 2,042 us | -48% |
|  237,568 |      5,313 us | 2,658 us | -50% |

Every norm, softmax and sum adds up in the order it did, so the output is the same
word for word. `ZINC_QSA_ATTN_FUSED=0` goes back to the separate launches. The F32
cache, which contexts of up to 131,072 tokens use, still takes them, and so do
fewer than 16 tokens at a time.

Prefill over the Q8 cache, with the default server's F16 weight cache:

| Prompt tokens |    Before |       Now |       |
| ------------: | --------: | --------: | ----: |
|           435 |   60.6 ms |   60.5 ms | -0.2% |
|         1,000 |  102.6 ms |  102.7 ms | +0.1% |
|         4,000 |    364 ms |    348 ms | -4.6% |
|        16,384 |  1,571 ms |  1,480 ms | -5.8% |
|       120,000 | 12,789 ms | 11,707 ms | -8.5% |
|       240,000 | 26,406 ms | 23,982 ms | -9.2% |

Whole requests to a default server (393,216 tokens of context, 128-token replies):

| Prompt tokens |  Before |     Now |        |
| ------------: | ------: | ------: | -----: |
|           491 |  0.73 s |  0.73 s |   0.0% |
|         4,191 |  1.16 s |  1.14 s |  -1.7% |
|        27,315 |  3.61 s |  3.33 s |  -7.8% |
|       131,793 | 15.56 s | 14.15 s |  -9.1% |
|       361,935 | 44.57 s | 40.04 s | -10.2% |

All logits and replies are the same, and so is the memory: 28.75 GiB held, 31.47 GiB
at the peak. With the expert cache of a 16 GB card, 27,315 tokens take 3.83 s instead
of 4.30 and 131,793 tokens 15.87 s instead of 17.45.

Below 32,768 tokens QSA scores every key block for a group of tokens and then
selects. How many tokens fit the 32 MiB score buffer at once was worked out for a
full context: 85 at the default one. It now depends on the blocks the prompt has so
far, which is a whole chunk up to 16,384 tokens. In a context just large enough for
the prompt, where the old groups had 256 tokens, `ZINC_QSA_SCORE_ROUNDS=0` takes
0.7% longer for 16,384 tokens and 0.4% for 4,000.

### MTP with the Q8 cache

Q8 is less forgiving than F32 of a verify that rounds differently from decode:
it stores each value as a multiple of 1/127 of the largest in its block of 32,
so a last-bit difference can move a value a whole step and the reply drifts
from there. Verification now runs decode's arithmetic on either cache: the
grouped MoE gate/up kernel rounds as the per-token one does, verify rows past
2,051 tokens attend through decode's QSA key lists, and the prompt's kernels
no longer depend on free VRAM ([0.3.1](releases/0.3.1-changes.md)). Greedy,
prompt cache off, drafting on against off:

| Prompts               | Reply                                           | KV cache                                                          |
| --------------------- | ----------------------------------------------- | ----------------------------------------------------------------- |
| 10 under 2,051 tokens | 10 of 10 identical, also with prompt lookup off | identical bytes on the 2 dumped, with 2, 3 and the default drafts |
| 1 of 57,995 tokens    | identical                                       | not compared                                                      |
| 1 of 120,170 tokens   | identical                                       | not compared                                                      |

That is one prompt at each long length, not a proof. As with F32, a
prompt-lookup draft of more than 7 tokens is verified by the prompt-processing
kernels (see MTP under [Qwen4 35B-A3B](ROCM.md#qwen4-35b-a3b)); neither long
prompt made a lookup draft. Decode over 256 tokens after those prompts, drafting
at its default: 159 tok/s against 105 without after 57,995 tokens, and 164
against 100 after 120,170.

## Reproduce

Run model and kernel jobs only on the GPU host, after checking existing GPU
users. The kernel validator loads no model:

```bash
cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
  -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_attention.c \
  src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
  -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-attention
ROCR_VISIBLE_DEVICES="${ZINC_GPU:?Set your visible GPU selector}" \
  /tmp/validate-rocm-attention --q8
```

The Qwen4 kernels' F32/Q8 twin validator builds the same way:

```bash
cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
  -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_q8kv_twins.c \
  src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
  -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-q8kv-twins
ROCR_VISIBLE_DEVICES="${ZINC_GPU:?Set your visible GPU selector}" \
  /tmp/validate-rocm-q8kv-twins
```

So does `tools/validate_rocm_direct.c`, which checks the shim's own launch queue
against a model on the CPU. Its arguments are the number of random launches
(100,000 by default) and a seed. With the word `fault` instead, a launch writes
outside its buffer, and the check is that the shim notices within seconds.

For a matched native-capacity comparison, the canonical runner can explicitly
select quantized KV for the baseline too:

```bash
ZINC_KV_CACHE=q8 ZINC_Q8_ATTN_F16=1 ZINC_MTP=1 ZINC_PROMPT_CACHE=0 \
  bun tools/performance_suite.mjs \
  --target rdna --phase all --models qwen38-27b-q4k-m \
  --rdna-backend rocm --rdna-context 262144 --rdna-llama-kv q8_0 \
  --runs 5 --warmup 1 --no-site-write --output /tmp/native-context-suite.json
```

Connection settings come from the environment or the ignored `.env` file;
set the baseline binary and source checkout as described in [ROCm](ROCM.md).

The suite records both KV selections, precision switches and matched capacity.
Its fixed prompts remain short: allocating a 262K cache is not a benchmark of
a 262K-token prompt. The baseline stays at its F16 default unless Q8 is
explicitly requested. ZINC Q8 uses an FP32 block scale; llama.cpp `q8_0` uses
its own representation, so quantized cache formats are not bit-identical.

Compile `tools/validate_rocm_q8_matvec.c` with the same shim and library flags
as the attention validator, then run it on the GPU host to check the packed
projections. The model-level parity fixture is public too:

```bash
ZINC_KV_CACHE=q8 ZINC_Q8_ATTN_F16=1 ZINC_PROMPT_CACHE=0 \
  ROCR_VISIBLE_DEVICES="${ZINC_GPU:?Set your visible GPU selector}" \
  python3 tools/validate_mtp_api.py \
  --baseline "$PWD" --candidate "$PWD" \
  --model /path/to/Qwen3.8-27B-Q4_K_M.gguf --device 0 \
  --cases tools/fixtures/rocm_q8_mtp_cases.json \
  --output /tmp/q8-mtp-parity.json
```

This checks one build across three serial servers: MTP on, MTP on again, and
MTP off. The output file must be fresh. The eight cases exercise 48 JSON/SSE
responses at 4,096-token capacity; native-length retrieval is a separate check.

For cache parity, use a fresh output directory for each mode:

```bash
for mtp in 0 1; do
  ZINC_Q8_ATTN_F16=1 bun tools/validate_rocm_prompt_cache.mjs \
    --model /path/to/Qwen3.8-27B-Q4_K_M.gguf \
    --gpu "${ZINC_GPU:?Set your visible GPU selector}" \
    --context 32768 --mtp "$mtp" --kv-cache q8 \
    --output "/tmp/q8-cache-mtp-$mtp"
done
```
