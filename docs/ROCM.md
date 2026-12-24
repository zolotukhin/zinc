# AMD HIP / ROCm setup

HIP / ROCm is the backend for AMD RDNA. Use the separate `rocm` archive and
verify that the installed runtime supports your GPU target. The Vulkan archive
still runs on AMD as the legacy path. For installation and the
first prompt, follow [Getting Started](GETTING_STARTED.md). For serving and
clients, follow [Run models and connect apps](RUNNING_ZINC.md#start-the-api).

Each executable contains one backend. A ROCm binary uses HIP and native AMD
kernels; it does not use Vulkan shaders, Mesa RADV, `glslc` or `RADV_PERFTEST`.
Check `zinc --version` before applying backend-specific settings.

## Runtime prerequisites

The ROCm archive needs Linux x86_64 with **glibc 2.39+** and the validated
**ROCm 10.2.0** stack: HIP, hipRTC, hipBLAS, HIP headers and rocWMMA headers.
Ubuntu 24.04 is the reference userspace. Even the prebuilt archive compiles
embedded kernels at runtime, so runtime libraries alone are insufficient. The
stable 0.5.1 archive was qualified on ROCm 10.2.0. The older 0.2.0 archive was
qualified on ROCm 7.2.4; it also loads on 10.2.0, but its release validation ran
only on 7.2.4.

On Ubuntu 24.04, AMD's ROCm 10.2 apt repository provides everything ZINC needs
in one per-GPU package. For the R9700 and RX 9070 series (`gfx1201`):

```bash
sudo mkdir -p /etc/apt/keyrings
curl -fsSL https://stable.repo.amd.com/rocm/gpg/packages.gpg | sudo tee /etc/apt/keyrings/amdrocm.asc > /dev/null
echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/amdrocm.asc] https://stable.repo.amd.com/rocm/core/packages/ubuntu2404 stable main" |
  sudo tee /etc/apt/sources.list.d/amdrocm.list
sudo apt update
sudo apt install amdrocm-core-dev10.2-gfx1201
```

Other GPUs use their own `gfx` suffix. For an existing ROCm installation, other
distributions, or the release tarball, follow AMD's
[ROCm installation guide](https://rocm.docs.amd.com/en/latest/install/rocm.html).
A toolkit outside `/opt/rocm` needs `ROCM_PATH` (see Troubleshooting). Then
verify that the runtime exposes the intended GPU:

```bash
rocminfo
zinc --version
zinc --check
```

The release reference is the Radeon AI PRO R9700 (`gfx1201`) with Linux kernel
7.2.2. That kernel version records the measured machine; it is not a fixed build
requirement. The running `amdgpu` driver, ROCr runtime and ROCm userspace must
support the same GPU target. This evidence does not qualify every RDNA3/RDNA4
card. See the [0.5.1 release results](/zinc/validation/release-candidate-0.5.1.json).

### ROCm 7.2.x

hipBLASLt 1.2.2, shipped with ROCm 7.2.4, sometimes returns garbage tiles from
the split-K GEMMs it picks for short prompts. This happens when a GEMM of
another shape ran just before. With Qwen4 35B-A3B on the R9700, about 1 in
5,000 shared-expert projections at 200–240 tokens was wrong, which can derail a
response. ROCm 10.2.0's hipBLASLt does not do this, and it makes ZINC's prefill
deterministic from run to run. If you must stay on 7.2.x, start ZINC with
`TENSILE_AUTO_GSU_ALGO=1`. It selects a reduction without the garbage tiles at no
measured speed cost, though run-to-run rounding still varies slightly. hipBLASLt
reads this variable when the library loads, so set it in the launching
environment, not after start-up. From 0.3.0, ZINC prints a warning at start-up
on a HIP runtime older than ROCm 10.2.0's (HIP 7.17) unless this variable is
set to `1`.

## Select a GPU

Set `ROCR_VISIBLE_DEVICES` before launching ZINC to restrict the native device
list. Set `ZINC_GPU` to your own machine's ROCm device index from `rocminfo`,
then verify the selection:

```bash
ROCR_VISIBLE_DEVICES="${ZINC_GPU:?Set the ROCm device index}" zinc --check
```

Use that same visibility setting for subsequent commands. ROCm currently
ignores `-d`; Vulkan's device indices are not HIP indices. The runtime chooses
the best visible native device.

## Serving limits

Use the [shared server recipe](RUNNING_ZINC.md#start-the-api) with an explicit
context and `--parallel 1` initially. Most ROCm models default to **2,048 tokens
per slot**, even with `-c 0`. Managed Qwen4 35B-A3B defaults to 393,216 tokens
(262,144 before 0.5.1), Qwen 3.5, 3.6 and 3.8 and Inkling to 262,144, managed
Gemma 4 26B-A4B to 262,144 with F32 K/V, 31B to 262,144 with Q8 past 131,072
tokens where F32 cannot fit, and managed Muse Glimmer 30B to its trained
131,072.
Qwen 3.5-3.8, Inkling and Gemma 4 lower theirs to what fits the card, Inkling to
no less than 4,096 ([Qwen](ROCM_NATIVE_CONTEXT.md#qwen-35-36-and-38-the-262144-token-default),
[Inkling](ROCM_NATIVE_CONTEXT.md#inkling-2-mini-the-262144-token-default));
on a 32 GB card the Gemma 4 26B keeps 262,144 and the 31B 253,952.
Qwen4 keeps its default on a 32 GB card with nothing else running. When another
process holds part of the card, it lowers the default to what fits beside its
weights and logs the size.
For mostly short prompts, `-c 131072` keeps the 26B's F16 weight copies: a 4K
prompt prefills at about 4,400 tokens/s there against 3,300 at 262,144. At its
default the 31B reads a Q8 cache and prefills every prompt in 256-token chunks,
about 400-470 tokens/s, and decodes at about 20 tokens/s, without the sliding
layers' mirror. `-c 32768` keeps F32 and the mirror and prefills prompts up to
6,674 tokens whole: a 2K prompt prefills at about 1,000 tokens/s against 470,
and decode runs at 24.6.
Qwen 3.5-3.8, Inkling and Gemma 4 refuse a `-c` that does not fit, naming the
largest that does.
Past 131,072 tokens Gemma 4 keeps its global layers' K/V in Q8 where F32 would
not fit the card, the 31B on a 32 GB card
([Gemma 4 and Muse long context](ROCM_GEMMA_LONG_CONTEXT.md)).
Inkling and Gemma 4 26B-A4B use one slot. So does Qwen4 unless `--parallel`
asks for 2 to 8 ([serving](#qwen4-35b-a3b)), and Qwen 3.5-3.8 and Gemma 4 31B
past 131,072 tokens, or at its default, unless it asks for more; those slots
keep F32 K/V at the context that fits beside each other. Muse uses one at its default context;
given `--parallel`, each slot gets 2,048 tokens unless `-c` says otherwise.
Without `--parallel`, Qwen 3.5-3.8 and Gemma 4 take the most slots that fit
where the default four would not allocate.

The ROCm server provides CLI and browser chat, HTTP chat and raw completions,
health, and installed-model switching. Qwen4 requests sample with
`temperature`, `top_p`, `top_k` and `seed`; other models decode greedily
([sampling](#sampling)). A request without
`stream` gets one JSON response (servers up to 0.2.0 streamed); send
`"stream": true` for SSE. The
[API matrix](API.md#backend-coverage) lists endpoint coverage.

## Larger models on the RX 9070 XT

Since 0.2.0, ZINC has a reduced-memory path for the RX 9070 XT. Start
with a **2,048-token context and one request slot** for the managed Q4_K_M
checkpoints.

```bash
zinc model list
zinc model pull qwen38-27b-q4k-m
zinc serve --model-id qwen38-27b-q4k-m -c 2048 --parallel 1
```

Use `muse-glimmer-30b-q4k-m` to run Muse. Both models read input embeddings
from the memory-mapped GGUF and keep decoder and output weights on the card.
Bounded prefill batches keep later chunks at their absolute token positions.
Qwen uses ordinary decoding on this path. Its optional NextN draft weights
remain in the file mapping.

Close other GPU workloads before loading these models. With the server context
left at its default, switching to either of these models selects the reduced
context. `/health`, `/v1/capabilities`, and `/v1/models` report the active
window after a switch. Check it before configuring a client.

Qwen 3.5 9B does not take this path. Its 262,144-token Q8 default plans about
12.6 GiB, which fits a 16 GB card; that is computed, not measured on one.

## Qwen4 35B-A3B

Qwen4 35B-A3B (GGUF architecture `qwen4exp`) is ZINC's main model on HIP. It
needs a 32 GB card such as the R9700 and runs on HIP only. The 0.3.0 and later
ROCm archives and source builds include the managed checkpoint; the v0.2.0 archives
predate it.

```bash
zinc model pull qwen4-35b-a3b-q4k-m
zinc chat --model-id qwen4-35b-a3b-q4k-m --parallel 1
```

The upstream Q4_K_M is published as three split parts. `zinc model pull`
streams them into one `model.gguf`, byte for byte as `llama-gguf-split --merge`
writes it, and checks the merged file's SHA256. No second copy is staged. It
also installs the Q8_0 MTP draft block as `mtp.gguf` beside the model. The
download is 34.9 GB.

- **Memory.** About 21 GB of weights go to the card, plus 2 GB for the MTP
  block. The 11.5 GB per-layer n-gram table stays in the file mapping and is
  read from host memory. Leave that much RAM for the page cache.
- **Context.** The managed id defaults to 393,216 tokens (262,144 before
  0.5.1); the model's own window is 1,048,576. Past 131,072 tokens the KV
  cache is Q8 (below). On the R9700, 28.7 GiB is held after loading, run-time
  scratch included, and the F16 weight cache for prompt processing takes what
  is left, up to a 31.5 GiB peak. A 387,090-token prompt prefills in 68.8 s
  (5,624 tok/s), and codes planted at 10%, 50% and 90% of it were all
  recalled. A 25-minute soak on a busy host served 107 mixed requests, some at
  the same time, with prompts of up to about 380,000 tokens. None failed, and
  all 36 prompts with planted codes had them recalled. A 390,016-token prompt
  and a 3,200-token reply filled the window; a longer prompt is refused with
  HTTP 400.
- **A larger or smaller window.** A token of context takes 13.4 KB of card
  memory that the F16 weight cache would otherwise use, so a larger window
  prefills every prompt a little slower. `-c 524288` fits the R9700 as well: a
  510,743-token prompt prefilled in 99.1 s with all three codes recalled. Past
  what the card holds, up to the model's 1,048,576 tokens, the cache of the
  first 262,144 tokens stays on the card and the rest goes to pinned system
  memory, mapped as a conversation gets that long: at most 9.3 GiB, and the
  server does not start if that would leave less than 4 GiB available
  ([Past what the card holds](ROCM_NATIVE_CONTEXT.md#past-what-the-card-holds)). At
  `-c 262144`, a 34K-token prompt prefills 3.5% faster than at the default and
  a 142K one 1.7%. `-c 131072` or less keeps the F32 cache: at 131,072 a
  126,931-token prompt recalled a passphrase from its first pages, and a
  125,531-token prompt generated 5,000 more tokens, peaking at 31.6 GiB.
  Hermes Agent needs at least 64,000 tokens. The measurements are in
  [Contexts past 262,144 tokens](ROCM_NATIVE_CONTEXT.md#contexts-past-262144-tokens).
- **Q8 KV cache.** Past 131,072 tokens, unless `ZINC_KV_CACHE` names a
  format, Qwen4 keeps K and V in 8-bit blocks, 28% of the F32 cache: F32
  would need 11 GiB at 262,144. `ZINC_KV_CACHE=f32` or `q8` chooses
  explicitly. With the same prompt, Q8 decodes about 2% slower than F32
  (119.1 against 121.6 tok/s for 512-token replies without drafting); the
  size of the window does not change decode speed. Decode rates by prompt
  length are in the [README](../README.md#long-context). At 128K, Q8 holds
  24.5 GiB after loading against F32's 28.5 GiB, and a 120,506-token prompt
  prefills 3% faster (5,526 tok/s against 5,373). Mean KL divergence from the
  BF16 model moves by at most 0.001 (code 0.0163 → 0.0169, agent transcripts
  0.0400 → 0.0410, wiki text 0.0549 → 0.0543). With drafting, greedy replies
  matched plain decode's on ten short test prompts and on a 58K- and a
  120K-token prompt. The measurements are in
  [Native context](ROCM_NATIVE_CONTEXT.md#qwen4-35b-a3b).
- **Prompt GEMMs.** With ROCm 10.2.0's hipBLASLt on a `gfx1201` card such as
  the R9700, Qwen4's F16 prompt-processing GEMMs take their hipBLASLt kernels
  from a fixed table rather than hipblasGemmEx's default choice: for each
  shape and range of prompt rows, the fastest kernel measured on the R9700
  that repeats bit for bit and needs no workspace. On the default server,
  prompts of 69 to 360 tokens prefill 4.1–4.5% faster, a 3,962-token prompt
  2.1% and a 31,624-token prompt 1.9%. These kernels add in a different
  order, so logits differ from hipblasGemmEx's in the last bits and a greedy
  reply can change at a near-tie. Teacher-forced against llama.cpp's HIP
  build, they stay as close to it as hipblasGemmEx's within the measurement:
  the mean difference in the log-probability of its greedy token is 0.0290
  against 0.0278 over 512 positions after 4K prompts (±0.0022), and 0.0004
  against 0.0005 after a 32K prompt. The table never times anything at run
  time, so a prompt gets the same reply on every run and after a restart.
  `ZINC_HGEMM_TUNED=0` keeps hipblasGemmEx's kernels. Other GPUs and any
  other hipBLASLt version or build use them anyway, until
  `tools/rocm_lt_gemm_survey.cpp` and `tools/rocm_lt_gemm_table.py` measure a
  table for them and `tools/check_rocm_lt_abi.cpp` compiles against that
  version's `hipblaslt.h`.
- **MTP.** Speculative decoding with the model's own MTP block is on by
  default and keeps its speedup at long context. A greedy reply matches one
  decoded without drafting, except after a prompt-lookup draft of more than
  7 tokens, whose verify runs the prompt-processing kernels and can round a
  near-tie differently; `ZINC_MTP_LOOKUP_MAX=7` keeps every verify on
  decode's arithmetic. `ZINC_MTP=0` turns drafting off;
  `ZINC_MTP_SIDECAR=off` skips loading the block. For a GGUF loaded by path,
  set `ZINC_MTP_SIDECAR` to the downloaded `mtp-Qwen4-35B-A3B-Q8_0.gguf`.
  Drafts score only the first 65,536 token ids (frequent English and code
  tokens) to save LM-head traffic. A request whose prompt, or first 16
  generated tokens, is at least one-eighth other text (Chinese, Japanese,
  Korean or Cyrillic, for example) drafts with the full vocabulary instead;
  chat-template tokens are not counted (this needs the GGUF's token types; a
  GGUF without them keeps the restricted head). `ZINC_MTP_DRAFT_FALLBACK=0`
  keeps the restricted head for every request. The number of drafts per
  cycle (1 to 7) adapts to the measured cycle times and acceptance;
  `ZINC_MTP_DRAFTS=N` fixes it. From 0.5.1, `ZINC_MTP_ADAPT_LOG=1` prints each
  cycle's count, acceptance and time, and the estimates, to stderr.
- **Serving.** Qwen4 serves one request at a time unless `--parallel N`
  asks for 2 to 8 slots. These share 262,144 tokens of Q8 cache: each slot
  gets the share rounded down to 4,096, which is 131,072 tokens at N = 2,
  65,536 at 4 and 32,768 at 8.
  `ZINC_KV_CACHE=f32` gives them the F32 cache instead, which holds
  98,304 tokens in all: 49,152 at N = 2, 24,576 at 4 and 12,288 at 8. `-c` sets a smaller context per slot; a larger one is
  refused with the largest that fits. The slots decode together in one
  pass, and each request gets the tokens it would get alone at the same
  context and cache format, bit for bit. A request that asks for a
  temperature samples with its own sampler and seed (see Sampling), so a
  seeded reply does not depend on which requests share its passes. The
  slots decode without drafting. Each slot keeps its own prompt checkpoint, about 60 MB, and the
  server sends a returning conversation to the free slot that holds its
  prefix, so a turn prefills only what is new, with the reply it would get
  from a full prefill. Four 52K to 56K-token conversations took 1.4 s for
  their second turn together, against 33.9 s without the checkpoints
  (`ZINC_PROMPT_CACHE=0`).
  On the R9700 with the drafting sidecar attached, as a managed install has
  it, 4 and 8 Q8 slots hold 27.7 and 28.1 GiB once loaded, checkpoints
  included. With every slot nearly full at once (four prompts of 56K to 62K
  tokens, or eight of 28K to 31K), they reach at most 31.5 GiB of 31.9, as
  the F16 weight cache fills, and log no allocation outside it and no
  scratch fallback. On main `be6bea16` (2026-12-18), eight 512-token replies
  after 68- to 73-token prompts decode at 466.5 tok/s in total, counting the
  tokens all clients receive per second while every request decodes, and
  eight 256-token replies after 3,239- to 4,314-token prompts at 444.1. Each
  request is slower (57.6 tok/s at N = 8), and one request alone drafts
  (about 184 tok/s greedy on the default server), so one user is better
  served by one slot. The 0.5.0 documentation's 443.7 tok/s added up the
  server's per-request decode rates, a different measure; counted at the
  client, 0.5.0 decodes 379.5.
  `ZINC_QWEN4_SLOTS=serial` decodes the slots one after another, the
  reference `tools/validate_rocm_qwen4_slots.mjs` checks the pass against.
  Past 2,051 tokens the attention layers switch to QSA sparse attention,
  which has its own kernels for either KV cache.
- **Thinking.** `enable_thinking: true` sets the template's reasoning effort to
  `high`; false or unset sets it to `off`. On ROCm the reply carries the
  model's reasoning inline, ending at `</think>`, as it does for the other
  Qwen models.

To load a file you already have instead:

```bash
ZINC_MTP_SIDECAR=mtp-Qwen4-35B-A3B-Q8_0.gguf \
  zinc serve -m Qwen4-35B-A3B-Q4_K_M.gguf
```

A file with the upstream name gets the managed id's default context.

### FITQ routed experts (experimental)

ZINC can take Qwen4's routed experts from a FITQ file (for example
`Launch80/Qwen4-35B-A3B-FITQ` on Hugging Face) and everything else from the
Q4_K_M GGUF: attention, the recurrent layers, the router, the shared expert,
the embeddings and the head. Set `ZINC_FITQ_EXPERTS` to the `.fitq` file:

```bash
ZINC_FITQ_EXPERTS=model.fitq ZINC_MTP_SIDECAR=mtp-Qwen4-35B-A3B-Q8_0.gguf \
  zinc serve -m Qwen4-35B-A3B-Q4_K_M.gguf -c 65536 --parallel 1
```

- **Quality.** Mean KL divergence from the BF16 model, 8 chunks of 2,048
  tokens per corpus: wiki text 0.0545 → 0.0396, ZINC's Zig code
  0.0162 → 0.0112, coding-agent transcripts 0.0393 → 0.0302. The top token
  agrees with BF16 more often on all three (91.5 → 92.6%, 97.3 → 97.6%,
  93.9 → 94.8%). The kernels quantize the experts' inputs to int8, as the
  FITQ format specifies; that costs nothing measurable here.
- **Speed.** On the R9700, decode runs at 115 tok/s against 122 with the
  Q4_K experts (6% slower), and a 3,675-token prompt prefills at 4,800 tok/s
  against 5,160 (7% slower). FITQ decodes each weight from a trellis code,
  which costs more arithmetic than Q4_K's nibbles; it reads 3% more bytes
  per token.
- **Memory.** Only the experts are read from the FITQ file. They take
  17.4 GiB on the card, 0.5 GiB more than the Q4_K experts they replace,
  which stay in the GGUF mapping and are not uploaded.
- **Scope.** HIP on RDNA4, Qwen4 35B-A3B only. MTP drafting works as with the
  GGUF alone. `ZINC_FITQ_CHECK=1` compares every layer of the first decode
  token with a CPU reference and logs the cosine and relative error.

`ZINC_KL_BASE=<file>[,<file>...]` makes a CLI run score its decode path
against the log-probabilities that `llama-perplexity --kl-divergence-base`
saves; `ZINC_KL_CHUNKS` limits the chunks. Pass `-c` of at least the file's
chunk size.

### Teacher-forced reply scoring

In 0.5.1 and later, `ZINC_TF_SCORE=<file>` makes a CLI run teacher-force a
reply instead of scoring against saved log-probabilities: it
prefills the file's prompt in one batch, then feeds the reply one decode step
at a time and writes each token's negative log-likelihood, its rank and
ZINC's own top token to `ZINC_TF_OUT` (default: the input path plus
`.scores`). When ZINC's greedy reply departs from llama.cpp's, this tells
drift from a fault: scored on llama.cpp's own reply, a faithful build shows
about llama.cpp's NLL, a flat gap from the first quarter of the reply to the
last, and different top tokens only at near ties. `tools/teacher_force.py`
gets the reply from a running `llama-server` and compares the two:

```bash
python3 tools/teacher_force.py reference --server http://127.0.0.1:<port> \
  --prompt-file prompt.txt --chat --max-tokens 1024 --out tf
ZINC_TF_SCORE=tf/tf.bin zinc -m model.gguf
python3 tools/teacher_force.py compare --reference tf/reference.jsonl \
  --zinc tf/tf.bin.scores --watch "<text in the reply>"
```

Both engines see the server's token ids, so tokenizers cannot differ. Each
line also records the token ZINC's argmax picked at that step; `compare`
fails if one sits more than 0.001 logits below the scored top token, which
would mean the scores are not of the logits ZINC samples from. A scoring run
needs no `--prompt`. Both scorers apply the model's logit scale and final
soft cap, as sampling does; the 0.5.0 `ZINC_KL_BASE` scored the raw LM-head
output, which skews Gemma 4, Muse Glimmer and Inkling figures (Qwen's are
unaffected). Native CLI only (ROCm, CUDA): Qwen, Gemma, Muse
and Inkling.

## Community fine-tunes

The catalog also pins three community checkpoints: two uncensored ones and
Swift, a Qwen4 fine-tune trained to think in fewer tokens. They run on HIP
only, on a 32 GB card. They are not benchmarked and not recommended defaults.
Their greedy output was checked against llama.cpp on an R9700.

| Managed id                           | Base                                  | Download |        Peak VRAM |
| ------------------------------------ | ------------------------------------- | -------: | ---------------: |
| `qwen4-35b-a3b-abliterated-ud-q4k-m` | Qwen4 35B-A3B, abliterated, UD-Q4_K_M |  35.2 GB | 31.5 GiB at 384K |
| `inkling-2-mini-uncensored-ad-q4k`   | Inkling 2 Mini, uncensored, AD-Q4_K   |  16.5 GB |   16.3 GiB at 4K |
| `swift-qwen4-35b-a3b-q4k-m`          | Swift Qwen4 35B-A3B, Q4_K_M           |  35.2 GB | 31.6 GiB at 384K |

The abliterated Qwen4 and Swift download as two split parts and merge like
the main Qwen4. Their MTP blocks are inside the model files, so there is no
`mtp.gguf`. Both default to 393,216 tokens with the Q8 KV cache, like the main
Qwen4 (262,144 before 0.5.1), and at that default each recalled the three
codes planted in a 387,090-token prompt (R9700, 2026-12-24). In 0.5.1 they read
prompts more slowly than the main model: that one took them 110 s against 71 s,
since most of their routed experts are IQ4_XS, Q5_K or Q6_K instead of Q4_K.
Builds after 0.5.1 have prompt kernels for those formats, and the abliterated
Qwen4 reads it in 75 s, with the same output (`ZINC_MOE_MIXED_DIRECT=0` keeps
the earlier kernels). Its larger weights still leave less memory for the F16
weight cache.

Uncensored Inkling stores its routed down experts as Q5_0, which the Vulkan
Inkling engine does not read. Its Q4_K and Q5_0 matrices take a generic HIP
path, so it prefills and decodes more slowly than the Q4_0 Inkling.

## Browser chat on HIP

The stable 0.5.1 archive serves browser chat at `/` and `/chat`. Start with an
installed model. On the RX 9070 XT or R9700, start with Inkling 2 Mini when
it appears in your supported model list.

```bash
zinc chat --model-id inkling-2-mini-q4-0 -c 4096 --parallel 1
```

This interface supports installed-model switching and unload/reload when the
server advertises them. Install weights with the model CLI first. Thinking and
MTP controls follow the active model's capabilities, and so does sampling.
Use `--no-browser` over SSH and forward the server port to your computer.
The [release record](/zinc/validation/release-candidate-0.5.1.json) includes the R9700 browser and API checks.

The [R9700 browser/API preview check](/zinc/validation/rocm-browser-chat-2026-11-17.json)
records 64K F32 capacity, a 21,040-token synthetic retrieval and a fresh request
afterwards. It is development evidence, separate from stable release qualification.

## Context, KV cache and MTP

Start with default precision and the release's tested model/context rows.
A successful small prompt does not qualify a long coding session.

The 16K examples are conservative starting configurations, not a model limit.
Managed Qwen 3.5, 3.6 and 3.8 start at their native 262,144 tokens with a Q8
cache and one request slot, lowered to what fits the card; the
[measurements](ROCM_NATIVE_CONTEXT.md#qwen-35-36-and-38-the-262144-token-default)
cover memory, recall, parity and speed on the 32 GB R9700. The Q8 cache
applies from the first token, so a short prompt at the default context can
differ slightly from F32 output. An explicit `-c` of 131,072 or less keeps the
F32 cache and its kernels, so its output is what it was before this default.
F32 KV at 64K uses about 8.5 GiB for Qwen 3.8 27B including the NextN
attention block, in addition to weights and runtime memory. Fit and an
advertised capacity do not prove long-task quality.

Five exact paths speed up the hybrids' prompt processing: their output is bit
for bit what the earlier kernels give. The convolution, SwiGLU, delta-net scan
and projection paths apply at any context. The attention softmax applies at the
262,144-token default, and also to Gemma 4's tiled prompt attention, which
shares it. Four have a switch back for comparison:

| Setting                 | Default | Effect when set to `0`                                                                      |
| ----------------------- | ------- | ------------------------------------------------------------------------------------------- |
| `ZINC_CONV_PAR`         | `1`     | The delta-net layers' convolution walks each chunk one token at a time                      |
| `ZINC_FFN_SWIGLU_Q8`    | `1`     | SwiGLU writes F32 rows, and the down projection quantizes them in a second pass             |
| `ZINC_SSM_COL_REGS`     | `1`     | The delta-net scan spreads each state column across a 32-lane warp                          |
| `ZINC_PREFILL_WMMA_ACC` | `1`     | The FFN down and mixer output GEMMs write a scratch that a second pass adds to the residual |

The fifth, an attention softmax that keeps each 1,024-key row in registers,
has none. On Qwen 3.5 9B the convolution, SwiGLU and softmax paths took the
server's prompt rate from 3,418 to 3,704 tokens/s at 4K, from 2,763 to 3,115 at
32K and from 2,260 to 2,635 at 65K; on Qwen 3.6 27B from 1,048 to 1,115 at 4K,
from 853 to 946 at 32K and from 710 to 811 at 65K. The scan, which holds each
state column in two lanes' registers, then took the 9B from 3,721 to 4,233 at
4K, from 3,127 to 3,480 at 32K and from 2,613 to 2,875 at 65K, and Qwen 3.6
27B from 1,110 to 1,262, from 949 to 1,055 and from 812 to 887. After the scan,
the projections that add into the residual took the 9B from 4,236 to 4,304 at
4K, from 3,458 to 3,533 at 32K and from 2,893 to 2,919 at 65K. Measured before
the scan, they took Qwen 3.6 27B from 1,112 to 1,127, from 950 to 957 and from
812 to 817.

One more exact path is opt-in. With `ZINC_PREFILL_WMMA_OVERLAP=1`, a long
prompt's last partial token tile runs alongside the rest of its GEMM instead of
after it (`hipExtAnyOrderLaunch`). That relies on the HSA queue's ordering
rules, so it stays off until it is validated across ROCm versions. On ROCm 10.2
it added 0.3 to 0.9% to the 9B's prompt rate and nothing on the 27Bs.

- [Agent context validation](ROCM_AGENT_CONTEXT.md) covers bounded prefill,
  long prompts, recovery and repository-task limits. Keep tool outputs and
  instructions small even when the model advertises a large native window.
- [Native context and Q8 KV](ROCM_NATIVE_CONTEXT.md) documents the Q8 cache
  that the Qwen models take past 131,072 tokens, `ZINC_KV_CACHE`, and the
  hybrids' single-slot requirement. Shorter contexts keep F32 KV.
- [Qwen3.8 MTP results](ROCM_MTP_0_17.md) record model-native drafting,
  controls and matched measurements. Eligible Qwen3.8 models with a NextN
  block use MTP in CLI and single-slot serving; `ZINC_MTP=0` disables it.
- [Gemma bounded prefill](ROCM_GEMMA_BOUNDED_PREFILL.md),
  [Gemma MoE prefill](ROCM_GEMMA_MOE_PREFILL.md) and
  [single-slot correctness](ROCM_SINGLE_SLOT_CORRECTNESS.md) preserve the
  model-specific investigations and regression evidence.

Check each report's source version before applying experimental controls to a
stable archive. Current performance is on the [ROCm benchmark dashboard](/zinc/benchmarks/#rdna-rocm);
[benchmarking](BENCHMARKING.md) explains the matched reusable-server method.

## Sampling

Qwen4 requests with a `temperature` above 0 sample. The `repetition_penalty`
(default 1.0) applies first, then `top_k` (default 64, at most 128), the
temperature and `top_p`; `seed` repeats a reply. A request without a
temperature and every other model on HIP decode greedily.
`GET /v1/capabilities` reports `capabilities.sampling` for the loaded model.

The 4-bit LM-head pre-pass that finds the greedy token also finds the
candidates. It bounds every vocabulary row's logit, rescores exactly the rows
that can be among the top k, and keeps on the GPU the exact top k within
`30 × temperature` logits of the best. The host draws from those k rows. A
row left out is either outside the top k or less than e^-30 as likely as the
best. With a repetition penalty, the list widens by the number of tokens
generated so far, since the penalty can push only those rows down. A request
with `ZINC_SAMPLE_CHECK=1` in the server's environment also scores every
sampled token with the full head and logs any list that differs from it.

The rows to rescore are those whose bound reaches the k-th largest exact
logit among the best rows by 4-bit score, which stays at or below the list's
floor. Only rescored logits at or above that threshold are ranked. On the R9700
a sampled token rescores about 3K of the 248K rows at top-k 20, 15K at top-k 64,
and 30–33K at top-k 0 or with a repetition penalty. The default one-slot server
(MTP drafting, 256-token replies, prefill included) decodes 167.7 tok/s at
temperature 0.7, top-p 0.95 and top-k 20, 162.5 at temperature 1 and top-k 64,
160.1 at top-k 0 and 161.4 with a repetition penalty of 1.1, against 179.2
greedy. Sampling costs more with drafting because a draft must match the
sample. `ZINC_SAMPLE_TAU_TOP=0`, `ZINC_SAMPLE_SELECT_TAU=0` and
`ZINC_LM_Q4_SEARCH=0` restore the earlier threshold, select and 4-bit copy
(read at startup). None of them changes a list.

With `--parallel` slots, each request samples with its own sampler, which
it takes when it gets a slot and frees when it ends, is cancelled or fails.
A slot pass lists every sampled row's candidates with that request's
settings, as one request alone lists them, and the host draws each row's
token from the row's own generator; greedy rows keep their argmax. A seeded
reply is therefore the same alone, beside other requests, and on the
one-slot server. A pass that holds a sampled row is not run ahead, since the
next pass needs the drawn token. On the R9700 at main `be6bea16` (512-token replies after
68- to 73-token prompts, every slot busy), eight slots decode 468.1 tok/s in
total at temperature 0.7, top-p 0.95 and top-k 20, and 459.1 at temperature 1
with the default top-k 64, against 466.5 greedy. Four slots decode 342.8 at
temperature 1 against 348.8 greedy, and two 225.0 against 226.9. A slot pass reads each rescored head
row once for all the rows that list it. `ZINC_SLOT_SAMPLING=0` decodes slot
rows greedily, as earlier servers did, and `ZINC_SLOT_SAMPLE_SHARED=0` reads a
head row again for each row that lists it (both are read at startup).

MTP drafting does not change sampled text. Drafts are the draft head's most
likely tokens; a verify row samples from the target and accepts its draft
only when the sample equals it, which is exact speculative sampling for a
deterministic draft. Each emitted token takes one draw, so with the same
`seed`, a reply is the same with drafting on or off, except after a
prompt-lookup draft of more than 7 tokens (see MTP above;
`ZINC_MTP_LOOKUP_MAX=7` avoids them). Acceptance is lower than
when decoding greedily, since a draft must match a sample rather than the most
likely token.

## Troubleshooting

| Failure                                              | What to check                                                                                                   |
| ---------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| No GPU / wrong GPU                                   | Inspect `rocminfo`, apply `ROCR_VISIBLE_DEVICES`, then rerun `zinc --check`.                                    |
| `hipErrorNoBinaryForGpu`                             | Ensure the installed runtime and hipRTC support the detected `gfx*` target.                                     |
| Missing shared library or runtime compilation header | Install the matching HIP/hipRTC/hipBLAS development files and HIP/rocWMMA headers.                              |
| Custom ROCm location no longer resolves              | Use the matching toolkit's `lib` in `LD_LIBRARY_PATH`, or rebuild for its new location.                         |
| Out of memory or long-prompt failure                 | Reduce context, use one slot and inspect the model-specific context report above. Preserve logs for GPU errors. |
| JSON parser fails on a completion                    | ROCm servers up to 0.2.0 stream when a request omits `stream`; send `"stream": false`.                          |

The standard `/opt/rocm` source build records its library location. A different
installation must make the matching libraries available to the dynamic linker.

## Build from source

Follow [Development prerequisites and backend builds](DEVELOPMENT.md#build).
Set `ROCM_PATH` to the installed toolkit root when building (default `/opt/rocm`).
On x86_64 Linux, a build without `-Dbackend` selects ROCm when the HIP, hipRTC,
hipBLAS and rocWMMA headers are found there. ZINC's ROCm
backend shares loader/scheduler interfaces with CUDA but uses HIP, hipRTC and
hipBLAS implementations. Internal kernels and tuning switches belong in the
source reference and linked validation reports, not in the installation flow.
