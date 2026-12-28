# AMD HIP / ROCm setup

HIP / ROCm is the backend for AMD RDNA4 (`gfx1200` and `gfx1201`: the RX 9060,
RX 9070 and R9700 cards). Its kernels use RDNA4's integer matrix instructions,
so they do not build for RDNA3 or older cards, on which `zinc --check` fails at
"Compute target". Those cards need the Vulkan archive, which still runs on AMD
as the legacy path. Use the separate `rocm` archive and verify that the
installed runtime supports your GPU target. For installation and the
first prompt, follow [Getting Started](GETTING_STARTED.md). For serving and
clients, follow [Run models and connect apps](RUNNING_ZINC.md#start-the-api).

Each executable contains one backend. A ROCm binary uses HIP and native AMD
kernels; it does not use Vulkan shaders, Mesa RADV, `glslc` or `RADV_PERFTEST`.
Check `zinc --version` before applying backend-specific settings.

## Runtime prerequisites

The ROCm archive needs Linux x86_64 with **glibc 2.39+** and **ROCm 10.2.0 or
newer**: HIP, hipRTC, hipBLAS, HIP headers and rocWMMA headers. Releases are
qualified on ROCm 10.2.0 with Ubuntu 24.04.

Since 0.6.0 the archives carry their GPU kernels compiled for RDNA4, so the first
start takes seconds. Ordinary source builds compile them at the first start of a
version, which takes a minute or more, and need the headers for that.
`zinc --check` says which kind a build is. `ZINC_ROCM_COMPILE_KERNELS=1` compiles
them on your machine all the same, for instance to try the compiler of a newer
ROCm.

On an older ROCm, ZINC stops at start-up and names the version it found,
`zinc --check` shows it as a failure, and the installer refuses before it downloads
anything. HIP has its own numbers: ROCm 10.2.0 contains HIP 7.17. Archives up to
0.5.1 still start on ROCm 7.2.x with a warning, but the hipBLASLt there can return
wrong results while a prompt is read, so upgrade ROCm for them too.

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
support the same GPU target. This evidence does not qualify every RDNA4
card. See the [0.7.0 release results](/zinc/validation/release-candidate-0.7.0.json).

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
per slot**, even with `-c 0`. Managed Qwen4 35B-A3B defaults to 1,048,576 tokens
(393,216 up to 0.6.0), Qwen 3.5, 3.6 and 3.8 and Inkling to 262,144, managed
Gemma 4 26B-A4B to 262,144 with F32 K/V, 31B to 262,144 with Q8 past 131,072
tokens where F32 cannot fit, and Muse Glimmer 1.5 30B to 524,288 in each of four
slots, which share the memory of a 16 GB card (262,144 in 0.6.0, and one slot there).
Qwen 3.5-3.8, Inkling and Gemma 4 lower theirs to what fits the card
([Qwen](ROCM_NATIVE_CONTEXT.md#qwen-35-36-and-38-the-262144-token-default),
[Inkling](ROCM_NATIVE_CONTEXT.md#inkling-2-mini-the-262144-token-default));
on a 32 GB card the Gemma 4 26B keeps 262,144 and the 31B 253,952. On a 16 GB
card that is 24,576 tokens for Inkling and 11,264 for Qwen 3.8 27B, which are
fitted once more when the weights are loaded.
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
Inkling and Gemma 4 26B-A4B use one slot. After 0.7.0, Qwen4 serves eight on a
32 GB card and one on a 16 GB card, unless `--parallel` says otherwise
([serving](#qwen4-35b-a3b)); up to 0.7.0 it is one everywhere. Qwen 3.5-3.8 and
Gemma 4 31B use one past 131,072 tokens, or at its default, unless `--parallel`
asks for more; those slots keep F32 K/V at the context that fits beside each other. Since 0.6.0,
Muse Glimmer 1.5 has [an engine of its own](ROCM_GLIMMER.md). Since 0.7.0 that
has four slots of 524,288 tokens, which
[share the memory](ROCM_GLIMMER.md#several-requests) of a 16 GB card, and
[reads pictures](ROCM_GLIMMER.md#pictures), as [Qwen4 does](#pictures). On the ordinary engine,
which `ZINC_GLIMMER_PACKED=0` selects, it has one slot; given `--parallel`, each gets 2,048 tokens
unless `-c` says otherwise.
Without `--parallel`, Qwen 3.5-3.8 take as many of the default four slots as the
card holds with room to read prompts, and Gemma 4 the most that fit where four
would not allocate.

The ROCm server provides CLI and browser chat, HTTP chat and raw completions,
health, and installed-model switching. Qwen4 requests sample with
`temperature`, `top_p`, `top_k` and `seed`, and so do those of Muse Glimmer
1.5 on its own engine; other models decode greedily
([sampling](#sampling)). A request without
`stream` gets one JSON response (servers up to 0.2.0 streamed); send
`"stream": true` for SSE. The
[API matrix](API.md#backend-coverage) lists endpoint coverage.

## Larger models on the RX 9070 XT

ZINC runs three models larger than the 16 GB RX 9070 XT on it, with one request
slot, or four for Muse Glimmer 1.5. Leave the context at its default: each managed
Q4_K_M checkpoint starts at a size tested on that card.

| Model                    | Default context | What leaves the card                                            |
| ------------------------ | --------------: | --------------------------------------------------------------- |
| `qwen4-35b-a3b-q4k-m`    |       1,048,576 | Routed experts, except those in use, and both vocabulary tables |
| `muse-glimmer-30b-q4k-m` |         524,288 | Its input embeddings, and some weights while the text is long   |
| `qwen38-27b-q4k-m`       |          11,264 | Input embeddings and the draft block                            |

```bash
zinc model list
zinc model pull qwen4-35b-a3b-q4k-m
zinc serve --model-id qwen4-35b-a3b-q4k-m --parallel 1
```

Close other GPU workloads before loading these models. With the server context
left at its default, switching to one of these models selects the context
above. `/health`, `/v1/capabilities`, and `/v1/models` report the active window
after a switch. Check it before configuring a client.

### Qwen4 on 16 GB

This needs 0.6.0 or newer. All 10,240 routed experts sit in pinned
system memory, and the card keeps the ones used last or often, about 6,700 of them
after loading. An expert that is not on the card is copied over PCIe before its layer
runs, so replies are the same wherever the experts sit.

- **System memory.** The experts and vocabulary tables pin 18 GiB. ZINC uses
  this layout when 26 GiB is available at load, within a container's memory
  limit too, and the 11.5 GB n-gram table wants page cache besides. With less, whole layers of experts move to system
  memory instead: decode drops to about 20 tok/s, without drafting, and the
  default context to about 110,000 tokens.
- **Context.** The default is the model's whole window, 1,048,576 tokens,
  since 0.7.0 (393,216 in 0.6.0). K/V memory is taken from the cached
  experts as a conversation grows, so the long default costs a short chat
  nothing. Past 262,144 tokens a conversation takes system memory instead, up to
  8.4 GiB for the whole window, and about 4,400 experts stay on the card. With
  less system memory available the server starts with a shorter context and logs
  it.
- **Drafting.** The block drafter drafts here too, where 0.6.0 used the MTP
  block. In a mix of eight kinds of tasks at temperature 0.7, JSON decodes at 504
  tok/s, math at 412, code at 350 and prose at 207, medians of 20 replies each. The
  MTP block reached 293, 289, 252 and 193 in an earlier build, over six other replies
  each. Which of the two drafts does not change a reply. `ZINC_DFLASH=off` goes back
  to the MTP block.
- **Requests.** `--parallel 2` to `8` decode requests together, each with the
  default context (up to 0.7.0 with 262,144 tokens) or what `-c` says,
  [as on a larger card](#qwen4-35b-a3b). The
  conversations share GPU memory for 262,144 tokens and take it from the cached
  experts as they grow. Requests also evict each other's experts, so more of them
  gain less than on a larger card: the mix above decodes at 331 tok/s one request at
  a time, 346 two at a time, 375 with four and 351 with eight. In 0.6.0 the slots
  took all of that memory at the start, and requests finished sooner one after
  another.
- **Settings.** `ZINC_EXPERT_CACHE=0` turns the cache off, and a number caps it
  in MiB. `ZINC_HOST_EXPERT_LAYERS=N` keeps the experts of the last N layers in
  system memory instead.

Measured on 2026-12-27 with ROCm 10.2.0 over PCIe 4.0 x16, at the default context,
with the block drafter and greedy decoding. The prompts of 60,170 and 1,044,958
tokens are lists with three planted codes, all recalled, and the others are source
code and prose:

| Prompt tokens | Prefill (tok/s) | Decode (tok/s) |
| ------------: | --------------: | -------------: |
|            34 |           1,007 |            217 |
|         2,222 |           5,514 |            228 |
|         8,108 |           8,556 |            227 |
|        20,431 |           9,262 |            217 |
|        60,170 |           9,024 |            262 |
|       289,776 |           6,399 |            189 |
|     1,044,958 |           4,934 |            126 |

The longest took 212 seconds to read. The first request after loading is slower, at
280 and 195 tok/s for the 34-token prompt, because the cache starts empty. How fast a
long conversation goes on after other requests is in
[Conversations that take turns](ROCM_AGENT_CONTEXT.md#conversations-that-take-turns).

Expert copies follow the PCIe link, so check that the slot runs at its full
width: at x4, a slightly older build reached 114 to 150 tok/s with these prompts and
47 with the longest. This prints the link of the slot under load, and an x16 slot
should not report `Width x4 (downgraded)`:

```bash
sudo lspci -vv -s <root-port> | grep LnkSta:
```

### Muse Glimmer and Qwen 3.8 on 16 GB

Both read input embeddings from the memory-mapped GGUF and keep decoder and
output weights on the card. Bounded prefill batches keep later chunks at their
absolute token positions. Qwen 3.8 uses ordinary decoding on this path. Its
optional NextN draft weights remain in the file mapping.

Qwen 3.8's weights leave about 0.7 GiB of the card. Its default context is what
fits in that with a Q8 cache: 11,264 tokens beside a text console and 12,288
without one. It then reads prompts at about 1,150 to
1,200 tok/s and replies at 30. Builds up to 0.5.1 could also fail there with an
error 500, or read a long prompt at 60 tok/s, because hipBLAS had no room to
load its kernels.

A desktop on the same card takes some of that memory, and the default leaves it
256 MiB more for its windows. With 200 MiB in use by a desktop, 2,048 tokens
remain; Inkling keeps about 19,500. Best close it, or connect the screen to the
processor's own graphics. A larger `-c` is taken as asked. Where the desktop
then finds the card full, the driver moves the model out for a moment, and a
reply stalls for about three seconds.

Since 0.6.0, Glimmer 1.5 runs [on an engine of its
own](ROCM_GLIMMER.md#on-a-16-gb-card), at 160 to 210 tok/s and with 524,288 tokens
of context (262,144 in 0.6.0). The rest of this section is about the ordinary engine, which writes 34
tok/s and which `ZINC_GLIMMER_PACKED=0` selects.

With that setting, Glimmer's default on this card is 114,688 tokens. Its global
layers then keep K/V in 8-bit blocks, which hold that many
tokens in the memory F32 needs for 32,768; `-c 32768` or less keeps F32. Three
codes planted in a 101,856-token prompt were all recalled, at 797 tok/s prefill
and 30 tok/s decode. On five prompts of 162 to 23,246 tokens both settings gave
the same replies, at 34 to 36 tok/s.

Prompt attention on this card reads 16-bit copies of K and V on the sliding
layers too, not only on the global ones. That doubles prefill: 1,180 against
570 tok/s on a 7,966-token prompt. `ZINC_GEMMA_TILED_SWA=0` keeps those layers
in 32 bits, and `ZINC_KV_CACHE=f32` or `q8` chooses the cache.

Neither format costs measurable accuracy. Over 4,500 teacher-forced positions
of ZINC's documentation and source code, after 6,000 to 28,000 tokens of
context, both together moved the mean negative log-likelihood (1.107) by +0.001
± 0.004, with the same most likely token at 97% of them. Only reordering the
additions of the 32-bit kernels moved it by +0.004 ± 0.005, also with 97%.

An installed Glimmer 1.0 keeps loading, with a warning at start, until
`zinc model pull muse-glimmer-30b-q4k-m` replaces it with 1.5. It is 1 GB
larger, so on this card its default stays at 2,048 tokens.

Qwen 3.5 9B does not need this: all of it fits a 16 GB card at its default of
262,144 tokens. On the RX 9070 XT it reads a 32,110-token prompt at 4,230 tok/s
and replies at 70 to 80 tok/s behind up to 32K tokens, 34 behind 262K
([measurements](ROCM_NATIVE_CONTEXT.md#qwen-35-36-and-38-the-262144-token-default)).

## Qwen4 35B-A3B

Qwen4 35B-A3B (GGUF architecture `qwen4exp`) is ZINC's main model on HIP. It
runs on HIP only, and is measured here on a 32 GB card, the R9700. A 16 GB card
runs it with [its experts in system memory](#qwen4-on-16-gb). The 0.3.0 and later
ROCm archives and source builds include the managed checkpoint; the v0.2.0 archives
predate it.

```bash
zinc model pull qwen4-35b-a3b-q4k-m
zinc chat --model-id qwen4-35b-a3b-q4k-m
```

The upstream Q4_K_M is published as three split parts. `zinc model pull`
streams them into one `model.gguf`, byte for byte as `llama-gguf-split --merge`
writes it, and checks the merged file's SHA256. No second copy is staged. It
also installs the Q8_0 MTP draft block as `mtp.gguf` beside the model, since 0.6.0
the block drafter (below) as `dflash.gguf`, and since 0.7.0 the encoder
for [pictures](#pictures) as `vision.gguf`. The download is 36.2 GB in all.

- **Memory.** About 21 GB of weights go to the card, plus 0.2 GB for the block
  drafter. Since 0.7.0 the MTP block stays in its file where that one
  drafts, which leaves 1.2 GiB more of the card free. The 11.5 GB per-layer
  n-gram table stays in the file mapping and is read from host memory. Leave
  that much RAM for the page cache.
- **Context.** The managed id defaults to the model's whole window, 1,048,576
  tokens, since 0.7.0 (393,216 in 0.6.0). Past 131,072 tokens the KV
  cache is Q8 (below). The cache of the first 262,144 tokens is on the card. A
  longer conversation keeps the rest in pinned system memory, which it takes as
  it grows, 8.4 GiB for the whole window, and gives back when a shorter one
  follows
  ([Past what the card holds](ROCM_NATIVE_CONTEXT.md#past-what-the-card-holds)).
  On the R9700, 26.7 GiB is held after loading with one request slot and 27.9 with
  eight, run-time scratch included, and the F16 weight cache for prompt processing
  brings that to 30.3 GiB and more. A
  392,959-token prompt prefills in 41.8 s, one of 1,015,125 tokens in 128.3 s, and
  codes planted at 10%, 50% and 90% of the longer one were all recalled. A prompt
  that does not fit the window is refused with HTTP 400.
- **Less system memory.** The default takes only as much context as leaves 5 GiB
  of the available system memory free, so a host with less than 13.4 GiB available
  starts with a shorter one, and the log names the size. Below about 6.5 GiB it is
  393,216 tokens, all on the card. When a conversation grows past 262,144 tokens
  and less than 4 GiB would stay free, the request waits for others that run, and
  with none running gets HTTP 503 (in 0.7.0 it gets that at once).
- **Another window.** `--parallel 1 -c 393216` keeps the whole cache on the card: a
  reply behind a 393,000-token prompt then decodes about 4% faster. `-c 524288` fits
  the R9700 that way too. An explicit `-c` is not lowered: the server does not start if the
  whole window would leave less than 4 GiB of system memory available.
  `-c 131072` or less keeps the F32 cache: at 131,072 a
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
- **MTP.** Speculative decoding is on by default and keeps its speedup at long
  context. The block drafter (below) proposes the tokens, or the model's own MTP
  block where that one is missing or cannot run. A greedy reply matches one
  decoded without drafting, except after a prompt-lookup draft of 32 tokens
  or more, whose verify runs the prompt-processing kernels and can round a
  near-tie differently; `ZINC_MTP_LOOKUP_MAX=7` (default 63) keeps every
  verify on decode's arithmetic. Prompt lookup drafts text that repeats the prompt or
  the reply (code under edit, quotes) by copying it: 7 tokens a cycle, and up
  to 63 after 21 right ones in a row. On a card that keeps part of the experts in
  system memory that takes 126 right ones, because a wrong long copy costs more
  there. Eight editing tasks decode at 637 tok/s on the R9700. `ZINC_MTP=0` turns drafting off;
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
- **Block drafter.** Since 0.6.0, `zinc model pull` also installs a
  DFlash2 drafter, five small layers that propose seven tokens in one pass. It
  drafts in place of the MTP block with one request slot (or on the command
  line), and since 0.7.0 with several slots too.
  For a model that is already installed, pull it again: only the drafter, 431 MB,
  is downloaded. `ZINC_DFLASH=off` goes back to the MTP block, and for a GGUF
  loaded by path `ZINC_DFLASH` names the drafter's file. It is
  [RadixArk's](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (Apache
  2.0) as
  [`dflash2-Qwen4-35B-A3B-Q8_0.gguf`](https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF),
  SHA256
  `1e439e77bc50babc765e0797434f5b30856005e05d64ad2ce21759bc5409704a`, whose
  tensors are the published weights in Q8_0.
  The target checks every proposal, so replies stay the same. On the R9700, code
  decodes at 416 tok/s instead of 334, a math solution at 461 instead of 326 and
  an explanation at 332 instead of 305; stories stay at 209, and long essays and
  sampled replies are 2-3% slower. It holds 193 MiB of VRAM, and 21 MiB more for
  each further slot. The MTP block drafts where the block drafter cannot: for a
  GGUF whose token table or head is not Q8_0, and in 0.6.0 on 16 GB cards.
  How it works is in the
  [decode notes](ROCM_QWEN4_DECODE_NOTES.md#the-block-drafter).
- **Serving.** After 0.7.0 a server on a 32 GB card has eight request slots, and
  each takes a conversation of up to the default context, 1,048,576 tokens. One
  request alone is as fast as on a server with one slot, and the next ones need not
  wait for it. The slots share GPU memory for 262,144 tokens of Q8 cache, and what
  their conversations need past that takes
  [system memory](ROCM_NATIVE_CONTEXT.md#request-slots-that-share-their-memory).
  There is one slot on a 16 GB card, with `-c 131072` or less (it then has the F32
  cache), and where other programs leave too little room on the card or in system
  memory; the log says how many there are. `--parallel 1` to `8` chooses the number, and `-c` the context of each. Up to
  0.7.0 a server has one slot without `--parallel`, and with it each takes 262,144
  tokens unless `-c` says otherwise.
  In 0.5.1 each slot had a fixed part of the 262,144: 131,072 tokens at N = 2,
  65,536 at 4 and 32,768 at 8. `ZINC_KV_CACHE=f32` still splits its cache so,
  98,304 tokens in all: 49,152 at N = 2, 24,576 at 4 and 12,288 at 8. A `-c`
  that is too large is refused with the largest that fits. The slots decode together in one
  pass, and each request gets the tokens it would get alone at the same
  context and cache format, bit for bit. A request that asks for a
  temperature samples with its own sampler and seed (see Sampling), so a
  seeded reply does not depend on which requests share its passes. Since
  0.6.0 the slots also draft, while one to six requests decode. Since
  0.7.0 the block drafter proposes for all of them at once, however many decode:
  seven tokens for each of up to three requests and three for each of four to
  eight. Up to sixteen rows then go through the model in one pass, each request's
  last token and the proposals most likely to be right. On the R9700 a mix of
  coding, math, writing and chat tasks at temperature 0.7 decodes at 336 tok/s for
  one request on an 8-slot server, 448 for two, 527 for four and 597 for eight,
  instead of 0.6.0's 279, 347, 451 and 487. Every reply is the same with and
  without drafts, whichever requests come and go. The [decode
  notes](ROCM_QWEN4_DECODE_NOTES.md#block-drafts-for-several-requests) have more.
  `ZINC_SLOT_PASS_ROWS=8` keeps passes at eight rows.
  `ZINC_SLOT_MTP_REQUESTS=N` drafts only while at most N requests decode, and
  `ZINC_SLOT_MTP=0` turns drafting off. A shared pass writes what its tokens
  change in each slot's recurrent state, 25 KB a layer, and stores the whole
  2 MB state only every sixth pass. `ZINC_SLOT_RINGS=0` stores it every pass:
  the same replies, 2 to 4% slower. Each slot keeps its own prompt
  checkpoint, about 60 MB, and the
  server sends a returning conversation to the free slot that holds its
  prefix, so a turn prefills only what is new, with the reply it would get
  from a full prefill. A new conversation takes an empty slot, or else the one
  with the fewest tokens to read again. A slot nobody returns to counts for
  less with every conversation given up elsewhere, so a long one that is over
  does not keep its slot for good. The conversation that had the slot is set aside in
  system memory and can come back into any slot (next point). Four 52K to 56K-token conversations took 1.4 s for
  their second turn together, against 33.9 s without the checkpoints
  (`ZINC_PROMPT_CACHE=0`).
  A long prompt does not hold up the other requests until it is read. While
  others decode, it is read for 0.3 to 0.5 s at a time and then waits 0.1 s for
  their replies, and it makes way for a new request that a free slot can take:
  of several prompts, the one with the least left to read goes first, unless
  another has taken twice the time it takes alone. It goes on from the
  checkpoint it left, with the chunks it would have had, so its reply stays the
  same too.
  While a 191,928-token prompt was read on the R9700, another request's reply
  paused for 0.44 s at most instead of 19.35, and two short questions had
  their first tokens after 0.05 and 0.15 s instead of 15.4 and 10.3. The long
  prompt's own came after 24.2 s instead of 19.3.
  `ZINC_PROMPT_TURN_MS` sets the time to read (300), of which the replies get a
  third; 0 reads every prompt to its end first, as 0.5.1 does.
  On the R9700, 2, 4 and 8 slots hold 26.4, 27.0 and 27.6 GiB once loaded, the
  drafter and all the memory they share included. Prompts then fill the F16 weight cache, up to
  31.6 GiB of 31.9 at most. On 2026-12-27, eight 512-token replies after 68- to
  73-token prompts decode at 642 tok/s in total, counting the tokens all
  clients receive per second while every request decodes (0.6.0: 573), four
  at 536 (472) and two at 392 (350). Each of eight requests is slower than one
  alone, at 82 tok/s.
  `ZINC_QWEN4_SLOTS=serial` decodes the slots one after another, the
  reference `tools/validate_rocm_qwen4_slots.mjs` checks the pass against.
  Past 2,051 tokens the attention layers switch to QSA sparse attention,
  which has its own kernels for either KV cache.
- **Conversations that take turns.** A request that does not continue a cached
  conversation (a title, a subagent, a second chat) no longer costs it its
  cache, on a server with one slot or, after 0.7.0, with several. The rows it
  writes over are copied to system memory, and back when the conversation goes
  on: on the R9700 one of 371,621 tokens starts its next reply after 0.21
  seconds, against 39.3 when it had to be read again. `ZINC_PROMPT_CACHE_MB` sets
  the memory this may take (by default enough for two whole contexts and at least
  8192, but at most a quarter of what is available; `0` turns it off). See
  [Conversations that take turns](ROCM_AGENT_CONTEXT.md#conversations-that-take-turns),
  which also has Qwen 3.5-3.8, Inkling and Glimmer.
- **Thinking.** `enable_thinking: true` sets the template's reasoning effort to
  `high`; false or unset sets it to `off`. On ROCm the reply carries the
  model's reasoning in `reasoning_content`, as it does for the other Qwen
  models.

To load a file you already have instead:

```bash
ZINC_VISION_FILE=mmproj-F16.gguf ZINC_MTP_SIDECAR=mtp-Qwen4-35B-A3B-Q8_0.gguf \
  zinc serve -m Qwen4-35B-A3B-Q4_K_M.gguf
```

A file with the upstream name gets the managed id's default context.

### Pictures

Since 0.7.0, Qwen4 reads pictures: PNG, JPEG, WebP or GIF files as `data:`
URLs in a message ([API](API.md#pictures)), those you add in the
[browser chat](RUNNING_ZINC.md#browser-chat), and those an agent sends
([OpenCode](OPENCODE.md), [Pi](PI.md), [OpenClaw](OPENCLAW.md)).

```bash
echo '{"messages": [{"role": "user", "content": [
  {"type": "text", "text": "What does this invoice add up to?"},
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,'$(base64 -w0 invoice.png)'"}}
]}]}' | curl http://localhost:9090/v1/chat/completions -H 'Content-Type: application/json' -d @-
```

For a model that is already installed, run `zinc model pull qwen4-35b-a3b-q4k-m` again:
only the encoder, 0.9 GB, is downloaded. For a model given with `-m`, and for the
[fine-tunes](#community-fine-tunes), `ZINC_VISION_FILE` names it: `mmproj-F16.gguf` from
[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).
`ZINC_VISION_FILE=off` leaves an installed one out.

A picture becomes one token for every 32 by 32 pixels, at least 64 and at most 4,096 of
them; a larger one is first made smaller, to about 2,048 by 2,048 pixels. With
`"detail": "high"` in the request it can have 16,384, so a 3,840 by 2,160 screenshot is
read at its full size, and with `"low"` 256. On an R9700, with a question of a few
words behind the picture:

| Picture               | Tokens | Encoder | First word after |
| --------------------- | -----: | ------: | ---------------: |
| 512 x 512             |    256 |   18 ms |            75 ms |
| 900 x 640             |    560 |   31 ms |           110 ms |
| 1920 x 1080           |  2,040 |  147 ms |           380 ms |
| 4032 x 3024, a photo  |  4,015 |  443 ms |           0.94 s |
| 3840 x 2160, `"high"` |  8,160 |   1.5 s |            2.3 s |

The first picture after a start takes 0.25 s more, for the encoder's weights.

- **Memory.** The encoder's weights stay in system memory, 0.9 GB from the first picture
  on, and the card fetches them for each picture. Only while it reads one does the
  encoder need room there: 0.08 GiB for 256 tokens, 0.23 GiB for 4,096 and 0.67 GiB
  for 16,384. On a full card it takes the prompt's working memory for that time.
- **Long conversations.** Pictures can stand anywhere in the context, and a
  conversation with pictures comes back like any other, with one slot and with several.
  The last 256 MiB of encoded pictures, about 32,000 tokens' worth, also stay in system
  memory, for a prompt that has to be read again. A client sends all pictures of a
  conversation with every turn, up to 256 MiB in all; the server knows those files and
  does not decode them again.
- **Drafts** work as in any other text.
- **Not read:** videos, and pictures by a web address.

How it works: `src/compute/qwen4_vision.zig` runs 27 layers over patches of 16 by 16
pixels, each over the whole picture, and four patches become one row of the text model.
`src/compute/qwen4_pictures.zig` puts those rows in the places of the picture's tokens.
Each of these has three positions, one in the text, one down and one across the picture,
and the text behind it goes on from the largest of them: the 2,040 tokens of a full-HD
screenshot move it on by 60 (`src/compute/picture_positions.zig`). The kernels that turn
queries and keys read the three from a table where a chunk of the prompt has a picture;
for text, before and behind, they take one number.
`tools/validate_rocm_picture_positions.c` compares the two.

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
needs no `--prompt`. For a prompt with pictures, give their files to
`reference` with `--picture` and to ZINC in `ZINC_TF_PICTURES`, separated by
commas (Qwen4 only). Both scorers apply the model's logit scale and final
soft cap, as sampling does; the 0.5.0 `ZINC_KL_BASE` scored the raw LM-head
output, which skews Gemma 4, Muse Glimmer and Inkling figures (Qwen's are
unaffected). Native CLI only (ROCm, CUDA): Qwen, Gemma, Muse
and Inkling.

## Community fine-tunes

The catalog also pins three community checkpoints: two uncensored ones and
Swift, a Qwen4 fine-tune trained to think in fewer tokens. They run on HIP
only, on a 32 GB card. They are not benchmarked and not recommended defaults.
Their greedy output was checked against llama.cpp on an R9700.

| Managed id                           | Base                                  | Download |      Peak VRAM |
| ------------------------------------ | ------------------------------------- | -------: | -------------: |
| `qwen4-35b-a3b-abliterated-ud-q4k-m` | Qwen4 35B-A3B, abliterated, UD-Q4_K_M |  35.2 GB | 31.5 GiB at 1M |
| `inkling-2-mini-uncensored-ad-q4k`   | Inkling 2 Mini, uncensored, AD-Q4_K   |  16.5 GB | 16.3 GiB at 4K |
| `swift-qwen4-35b-a3b-q4k-m`          | Swift Qwen4 35B-A3B, Q4_K_M           |  35.2 GB | 31.5 GiB at 1M |

The abliterated Qwen4 and Swift download as two split parts and merge like
the main Qwen4. Their MTP blocks are inside the model files, so there is no
`mtp.gguf`. Both default to 1,048,576 tokens like the main Qwen4 (393,216 in 0.5.1
and 0.6.0), and at that default each recalled the three codes planted in a
1,015,125-token prompt (R9700, 2026-12-26), which they read in 147 to 149 s. In
0.5.1 they read prompts more slowly than the main model: 387,090 tokens took
them 110 s against 71 s, since most of their routed experts are IQ4_XS, Q5_K or
Q6_K instead of Q4_K. 0.6.0 has prompt kernels for those formats, and the
abliterated Qwen4 read them in 75 s, with the same output
(`ZINC_MOE_MIXED_DIRECT=0` keeps the earlier kernels). Its larger weights still
leave less memory for the F16 weight cache.

Uncensored Inkling stores its routed down experts as Q5_0, which the Vulkan
Inkling engine does not read. Its Q4_K and Q5_0 matrices take a generic HIP
path, so it prefills and decodes more slowly than the Q4_0 Inkling.

## Browser chat on HIP

The stable 0.7.0 archive serves browser chat at `/` and `/chat`. Start with an
installed model. On the RX 9070 XT or R9700, start with Inkling 2 Mini when
it appears in your supported model list.

```bash
zinc chat --model-id inkling-2-mini-q4-0 -c 4096 --parallel 1
```

This interface supports installed-model switching and unload/reload when the
server advertises them. Install weights with the model CLI first. Thinking and
MTP controls follow the active model's capabilities, and so do sampling and the
button that adds pictures.
Use `--no-browser` over SSH and forward the server port to your computer.
The [release record](/zinc/validation/release-candidate-0.7.0.json) includes the R9700 browser and API checks.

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
differ slightly from F32 output. An explicit `-c` of 131,072 or less takes the
F32 cache where that leaves 1 GiB of the card free, and Q8 for one slot where it
does not. Since 0.6.0 it also decodes up to four times faster behind long
prompts in an F32 cache, in another order of additions, so a reply can be worded
differently than before.
F32 KV at 64K uses about 8.5 GiB for Qwen 3.8 27B including the NextN
attention block, in addition to weights and runtime memory. Fit and an
advertised capacity do not prove long-task quality.

Seven exact paths speed up the hybrids' prompt processing: their output is bit
for bit what the earlier kernels give. The convolution, SwiGLU, delta-net scan
and the three projection paths apply at any context. The attention softmax
applies at the 262,144-token default, and also to Gemma 4's tiled prompt
attention, which shares it. Six have a switch back for comparison:

| Setting                     | Default | Effect when set to `0`                                                                        |
| --------------------------- | ------- | --------------------------------------------------------------------------------------------- |
| `ZINC_CONV_PAR`             | `1`     | The delta-net layers' convolution walks each chunk one token at a time                        |
| `ZINC_FFN_SWIGLU_Q8`        | `1`     | SwiGLU writes F32 rows, and the down projection quantizes them in a second pass               |
| `ZINC_SSM_COL_REGS`         | `1`     | The delta-net scan spreads each state column across a 32-lane warp                            |
| `ZINC_PREFILL_WMMA_ACC`     | `1`     | The FFN down and mixer output GEMMs write a scratch that a second pass adds to the residual   |
| `ZINC_PREFILL_WMMA_M256`    | `1`     | The Q4_K, Q5_K and Q6_K GEMMs unpack 128 rows of weights at a time through shared memory      |
| `ZINC_PREFILL_WMMA_OVERLAP` | `1`     | The parts of a long GEMM, its partial last tile and a GEMM of the same activations take turns |

The seventh, an attention softmax that keeps each 1,024-key row in registers,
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

The 256-row GEMMs and the launches side by side then took Qwen 3.8 27B from 1,281
to 1,436 tokens/s at 4K, from 1,165 to 1,338 at 32K and from 904 to 995 at 128K,
at the default context. A prompt of 1,000 tokens takes 0.68 seconds instead of
0.80, and 0.19 instead of 0.23 on Qwen 3.5 9B; over twelve lengths from 60 to
3,000 tokens both models take 15% less time.

- [Agent context validation](ROCM_AGENT_CONTEXT.md) covers bounded prefill,
  long prompts, recovery and repository-task limits. Keep tool outputs and
  instructions small even when the model advertises a large native window.
- [Native context and Q8 KV](ROCM_NATIVE_CONTEXT.md) documents the Q8 cache
  that the Qwen models take past 131,072 tokens, `ZINC_KV_CACHE`, and the
  hybrids' single-slot requirement. Shorter contexts keep F32 KV where it fits.
- [Qwen3.8 MTP results](ROCM_MTP_0_17.md) record model-native drafting,
  controls and matched measurements. Eligible Qwen3.8 models with a NextN
  block use MTP in CLI and single-slot serving; `ZINC_MTP=0` disables it.
  Qwen4 also drafts [with several slots](#qwen4-35b-a3b).
- [Gemma bounded prefill](ROCM_GEMMA_BOUNDED_PREFILL.md),
  [Gemma MoE prefill](ROCM_GEMMA_MOE_PREFILL.md) and
  [single-slot correctness](ROCM_SINGLE_SLOT_CORRECTNESS.md) preserve the
  model-specific investigations and regression evidence.

Check each report's source version before applying experimental controls to a
stable archive. Current performance is on the [ROCm benchmark dashboard](/zinc/benchmarks/#rdna-rocm);
[benchmarking](BENCHMARKING.md) explains how it is measured.

### Prompts of less than 32 tokens

Up to 0.6.0, Qwen 3.5, 3.6 and 3.8 read such a prompt no faster than they write: every
token was a pass of its own over the weights. A chat's first "Hello" waited for that,
and so did a short next message. Since 0.7.0, ZINC passes over the weights once for up to 16
tokens. On an R9700, for the prompt alone:

| Prompt    | Qwen 3.8 27B, 0.6.0 | 0.7.0  | Qwen 3.5 9B, 0.6.0 | 0.7.0 |
| --------- | ------------------- | ------ | ------------------ | ----- |
| 2 tokens  | 60 to 62 ms         | 46 ms  | 19 to 22 ms        | 16 ms |
| 5 tokens  | 135 to 154 ms       | 47 ms  | 42 to 55 ms        | 16 ms |
| 11 tokens | 295 to 340 ms       | 71 ms  | 87 to 121 ms       | 23 ms |
| 16 tokens | 453 to 494 ms       | 73 ms  | 125 to 176 ms      | 24 ms |
| 23 tokens | 642 to 711 ms       | 111 ms | 198 to 253 ms      | 35 ms |
| 31 tokens | 853 to 958 ms       | 134 ms | 258 to 342 ms      | 41 ms |

- **With drafts,** the first figure of 0.6.0 and the default for a model with a NextN
  block: `gemm_*_short_t16` and `_t8` give the bits of the matrix-vector products that
  they replace, so replies stay the same to the word.
- **Without drafts,** the second figure: 0.6.0 read the prompt with the decoder's 8-bit
  activations. Now it is read in one batch with full activations, like a longer one,
  so a reply can be worded differently than before.

On a server with one slot, the first word of a reply to a short question then comes after
0.11 seconds instead of 0.48 with the 27B, and after 0.04 instead of 0.20 with the 9B.
`ZINC_SHORT_PROMPTS=0` brings the earlier way back. Models with experts, and those whose
width is not a multiple of 1,024 values, are read as before.

## Sampling

Qwen4 requests with a `temperature` above 0 sample. The `repetition_penalty`
(default 1.0) applies first, then `top_k` (default 64, at most 128), the
temperature and `top_p`; `seed` repeats a reply. A request without a
temperature decodes greedily, and so does every other model on HIP but Muse
Glimmer 1.5 on its [own engine](ROCM_GLIMMER.md), which takes the same settings.
`GET /v1/capabilities` reports `capabilities.sampling` for the loaded model.

The LM-head pre-pass that finds the greedy token also finds the candidates.
From a compressed copy of the head it bounds every vocabulary row's logit. It
rescores exactly the rows that can be among the top k, and keeps on the GPU the
exact top k within `30 × temperature` logits of the best. The host draws from
those k rows. A row left out is either outside the top k or less than e^-30 as
likely as the best. With a repetition penalty, the list widens by the number of
tokens generated so far, since the penalty can push only those rows down. A
request with `ZINC_SAMPLE_CHECK=1` in the server's environment also scores every
sampled token with the full head and logs any list that differs from it.

The copy has 2 bits a weight. Its bounds rest on a pseudo-random dither, so
they can fail in principle: a greedy token is wrong with a chance of at most
6e-16, once in 250,000 years at 200 tokens a second, and a list of k rows with
about k times that. [The decode notes](ROCM_QWEN4_DECODE_NOTES.md#the-output-head-from-a-2-bit-copy-built)
derive this. `ZINC_LM_Q2=0` goes back to the 4-bit copy of earlier versions,
whose bounds always hold, and `ZINC_LM_Q4=0` to the full head.

The rows to rescore are those whose bound reaches the k-th largest exact
logit among the best rows by estimated score, which stays at or below the
list's floor. Only rescored logits at or above that threshold are ranked. On
the R9700 a sampled token rescores about 170 of the 248K rows at top-k 20, 900
at top-k 64, and 10K at top-k 0 with a repetition penalty (2.6K, 12K and 61K
with the 4-bit copy). The default one-slot server (MTP drafting, 500-token
replies) decodes 230.9 tok/s at temperature 0.7, top-p 0.95 and top-k 20, 222.7
at temperature 1 and top-k 64, and 208.7 at temperature 1, top-k 0 and a
repetition penalty of 1.1. Greedy, with 800-token replies, it decodes 235.0.
Sampling costs more with drafting because a draft must match the sample.
`ZINC_SAMPLE_SELECT_TAU=0` restores the earlier select. With the 4-bit copy,
`ZINC_SAMPLE_TAU_TOP=0` and `ZINC_LM_Q4_SEARCH=0` restore its earlier threshold
and scales. All are read at startup, and none of them changes a list.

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
temperature 1 against 348.8 greedy, and two 225.0 against 226.9. With the 2-bit
copy and the kernels for a few rows, which came later, eight slots decode 563 at
temperature 1 against 581 greedy (400-token replies), and four, which then draft,
468 against 470. A slot pass reads each rescored head row once for
all the rows that list it. `ZINC_SLOT_SAMPLING=0` decodes slot rows greedily,
as earlier servers did. With the 4-bit copy, `ZINC_SLOT_SAMPLE_SHARED=0` reads a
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
| A GPU or HSA queue error while decoding              | Set `ZINC_DIRECT_LAUNCHES=0`, which launches decode through HIP's stream again, and report the log.             |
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
