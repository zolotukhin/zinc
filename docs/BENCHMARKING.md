# Benchmarking ZINC

How ZINC's published numbers are measured, how to reproduce them on your own card, and how to time single kernels with hot-bench.

## Published benchmarks (the canonical numbers)

The [benchmark page](https://zolotukhin.ai/zinc/benchmarks/) renders the measurements in `site/src/data/zinc-performance.json`: ZINC's prefill and decode rates for each machine, backend and model across four workloads: quick chat (`core`), coding review (`context-medium`), incident context (`context-long`), and long coding draft (`decode-extended`). Every rate carries the ZINC commit and the date of its run. Production is published with a manual Cloudflare Pages upload after validation; a push to `main` does not deploy it.

The page shows ROCm as the AMD results for the RX 9070 XT and Radeon AI PRO
R9700; their AMD Vulkan views are kept in a Legacy Vulkan section. On ROCm both
cards have rows for Qwen4 35B-A3B, Muse Glimmer 1.5 30B, Inkling 2 Mini and
Qwen 3.8 27B.
The table records the configured context and shows the failure reason when a
model or workload cannot run. Each rate is the median of three or more requests
after one warmup; a row's details give the count.

The R9700 ROCm rows were measured on December 26, 2026: ZINC `main` at
`0dc174a1`, Inkling at `1bc3e977`, under ROCm 10.2.0, each model with its
whole default context (393,216 tokens for Qwen4, 262,144 for the others) and with
prompt caching off. The host was quiet: its load average before and after the runs
was at most 1.3 on 16 threads. Each rate is the median of nine requests in three
rounds.

- **Drafting changed no text.** With it on, every model wrote byte for byte what it
  wrote with it off, on all four prompts.
- **Qwen4 35B-A3B** drafted with its DFlash2 block drafter. It decoded at
  155–156 tok/s with drafting off and at 248–319 tok/s with it on.
- **Muse Glimmer 1.5 30B** ran on its [packed engine](ROCM_GLIMMER.md) with Meta's
  block drafter: 45 tok/s with drafting off and 119–154 with it on.
- **Inkling 2 Mini** drafted with DSpark: 87–90 and 91–103 tok/s.
- **Qwen 3.8 27B** drafted with the MTP head in its model file: 32–33 and 64–77 tok/s.
- **Inkling 2 Mini and Muse Glimmer** received pre-rendered raw prompts. The
  Inkling prompt sets thinking effort to zero and ends at the start of the
  model's text response. The Muse Glimmer prompt uses its low-reasoning user
  channel. Earlier chat-based Inkling runs are in the
  [Inkling benchmark archive](https://zolotukhin.ai/blog/inkling-2-mini-amd/benchmark-results.json).

The RX 9070 XT ROCm rows were measured on December 27, 2026, with ZINC `main` at
`356caa03`, Qwen4 at `cdac0404`, under ROCm 10.2.0 and Linux 7.3, over PCIe 4.0 x16.
The protocol was the same, and the load average of the 32-thread host was at most
1.5.

- **Contexts:** 1,048,576 tokens for Qwen4, 262,144 for Muse Glimmer, 24,576 for
  Inkling and 11,264 for Qwen 3.8.
- **Qwen4 35B-A3B** kept its routed experts in system memory and those used last on
  the card, and drafted with its block drafter: 135–144 tok/s with drafting off and
  229–276 with it on.
- **Muse Glimmer 1.5 30B** ran on its packed engine: 45 and 120–156 tok/s.
- **Inkling 2 Mini** (84–86 tok/s) and **Qwen 3.8 27B** (32) nearly fill the card
  and were measured without a drafter.
- **Drafting changed no text** of Qwen4 or Muse Glimmer on the four prompts.

The December 1 RX 9070 XT Vulkan run completed all four Muse Glimmer
workloads with the original Q4_K_M weights and a 1,024-token F16 K/V context.
It used serial prefill with `ZINC_BATCHED_PREFILL=0`, `ZINC_MUSE_BATCHED=0`, and
`ZINC_PREFILL_SCRATCH_MB=96`.

The November 29 RX 9070 XT development runs cover matching reasoning effort,
Vulkan kernel timings, exact answers, and an 8K and 16K context check.
[Results and source](https://zolotukhin.ai/blog/2026-11-26-inkling-2-mini-amd-rx-9070-xt-radeon-ai-pro-r9700-benchmarks/#november-29-rx-9070-xt-follow-up)

### Inspect a published result

1. Choose a platform and read its **backend label**. ROCm is the AMD target; AMD Vulkan results are a separate, legacy target. **Exact configuration & methodology** holds the recorded backend, build, source commit, binary checksum when available, and run policy.
2. Choose a workload and, where both were recorded, **Speculative decoding** off or on. A model's **Prompt, timings & source** holds its user prompt, prompt and output token counts, requested cap, sample count, slowest and fastest run, phase times, request latency, and source revision. Model dates and revisions can differ within a partially refreshed target.
3. Download the [published JSON](https://zolotukhin.ai/zinc/benchmarks.json) for individual samples, output previews, provenance, and the drafting-off runs. The JSON is the same artifact used by the page. **Copy link to this view** preserves the backend, workload, and drafting setting.

**Prefill + decode** is the time that the two median rates give for a row's prompt and output: `prefill_tokens / prefill_tps + generated_tokens / decode_tps`. It excludes HTTP, process startup, and model loading. Averages are means of model medians. Missing measurements are not zeroes.

A row with a correctness review or a flagged output shows its recorded rates and is left out of the averages. An output preview is a sanity check, not an evaluation of answer quality.

Follow the runner link at the **recorded revision** to reproduce historical flags, templates, and system messages. Current defaults may have changed. Some older artifacts lack driver versions, model checksums, or exact build metadata; the page says **Not recorded** instead of filling those gaps from today's machine. Reproducing those records exactly may require a new run with the missing metadata captured.

The R9700 hardware metadata was corrected from 640 to **576 GB/s**, matching [AMD's datasheet](https://www.amd.com/content/dam/amd/en/documents/partner-hub/radeon-pro/radeon-ai-pro-r9700-datasheet.pdf). Recorded timings and sample values were not changed.

Remote machine details are intentionally supplied by `.env` or CLI flags. Do not commit public hostnames, public IP addresses, private SSH ports, or one-off benchmark node aliases into this document or into published site data.

### Measurement rules

- **One reusable server.** Headline RDNA numbers come from one ZINC server per model that stays up across all four workloads, with server-side timing for prefill and decode. A one-shot CLI run is a local diagnostic; do not put it beside a warmed server's numbers.
- **The same inputs.** Keep the GGUF, the prompts, the context, the K/V format, the warmup and the run count the same for every run you compare, such as two commits, or drafting off and on.
- **The same prompt.** Chat requests carry an explicit system turn and `enable_thinking: false`, so the prompt does not depend on a server default. For pre-rendered Inkling 2 Mini and Muse Glimmer runs, send the page's full recorded prompt as `prompt` to `/v1/completions`. Keep its model-native role and channel markers intact.
- **The full prompt.** Start with `ZINC_PROMPT_CACHE=0`. Otherwise a repeated prompt can come from the cache, and the prefill rate covers only its tail.
- **A quiet machine.** No other process on the GPU, and a host close to idle. Drivers, clocks and host load move the numbers, so measure both sides of a comparison in one session.

The RDNA requests intentionally omit the OpenAI `model` field. The model is selected by the server process at launch with `-m <gguf>`; sending `model: "q"` to ZINC can trigger managed-model routing instead of measuring the loaded GGUF.

### Check the output against llama.cpp before publishing

Fast is only interesting if it is right, and ZINC agreeing with itself proves nothing: a Gemma 4 tokenizer that merged by score instead of rank, and a Vulkan gate/up kernel that skipped half of every Q4_K block, both stayed "token-identical" from run to run for months while the model read misspelled words and its hidden states drifted from the reference. This check compares text, not speed, and is separate from the timing runs below. Run it before a model's numbers are first published, and after any tokenizer or kernel change, on the GPU machine with no server holding the GPU:

```bash
./scripts/zig.sh build -Dbackend=vulkan -Doptimize=ReleaseFast && ./scripts/zig.sh build tokenize-tool -Dbackend=vulkan -Doptimize=ReleaseFast
tools/llama_parity.sh --zinc-dir zig-out --llama-dir <llama.cpp>/build/bin \
  --llama-args "--device <llama-device> -ngl 99" \
  --prompt-file <long prompt> <model.gguf>...
```

Build Vulkan explicitly: the script's first-token comparison reads the `ZINC_LOG_TOPK` log, which only the Vulkan backend emits. It compares `zinc-tokenize` with `llama-tokenize --ids` over a built-in multilingual/code corpus, then lets llama-server render each chat prompt and has both engines greedily continue the identical text, comparing the first token and the continuation. Any difference exits non-zero. Compare token IDs, not just counts: a loose check of the counts once hid a Gemma 4 tokenizer bug that turned a 353-token prompt into 357. To localize a numeric difference, dump per-layer residuals with `ZINC_LAYER_DIAG_POS=<position>` (decode and the grouped Gemma prefill both support it) and compare them with `llama-eval-callback` rows (`l_out-N`, and stage tensors such as `attn_out-N`, `ffn_moe_out-N`).

### Run the suite

`tools/performance_suite.mjs` measures ZINC and needs no other engine:

```bash
# AMD RDNA default: native HIP / ROCm on the remote node from .env.
ZINC_PROMPT_CACHE=0 bun tools/performance_suite.mjs --target rdna --mtp off \
  --rdna-sync --rdna-build --rdna-backend rocm \
  --runs 3 --warmup 1 --no-site-write --output /tmp/zinc-rocm.json

# Legacy AMD Vulkan path.
ZINC_PROMPT_CACHE=0 bun tools/performance_suite.mjs --target rdna --mtp off \
  --rdna-sync --rdna-build --rdna-backend vulkan \
  --runs 3 --warmup 1 --no-site-write --output /tmp/zinc-vulkan.json

# Pick a specific RDNA node when .env defines ZINC_RDNA1_* and ZINC_RDNA2_*.
bun tools/performance_suite.mjs --target rdna \
  --rdna-node "${ZINC_RDNA_NODE:?Set your configured GPU node}" \
  --rdna-sync --rdna-build --rdna-backend rocm

# Intel Arc target (separate remote node from .env)
bun tools/performance_suite.mjs --target intel --intel-sync --intel-build

# Temporary password-only Intel nodes can use a process environment secret.
# Do not commit the value; prefer a throwaway shell export or password file.
export ZINC_INTEL_SSH_PASSWORD='<temporary-password>'
bun tools/performance_suite.mjs --target intel --intel-sync --intel-build

# Metal target. It runs on the Mac that starts it, so use a dedicated one.
bun tools/performance_suite.mjs --target metal

# Everything in one run
bun tools/performance_suite.mjs --target all --rdna-sync --rdna-build
```

Defaults are 1 warmup + 3 measured runs per scenario; pass `--runs N --warmup M` to override. Pass `--no-site-write` to leave `site/src/data/zinc-performance.json` alone (the run still emits a `/tmp` artifact via `--output`). The suite stamps `provenance.zinc.version` from `git describe --dirty`; when `--rdna-sync` is used, provenance comes from the local tree that was synced, not from the remote workdir's stale `.git` metadata. Commit (or stash) before publishing — a `-dirty` tag means reviewers cannot reproduce the exact tree.

Without `--no-site-write`, a run also publishes to the site data. A run of all models and workloads replaces the target. With `--models` or `--scenarios` it replaces only the workloads it measured; the others keep their own date and source. A new row replaces the old one whole, with its drafting-off run and its output reviews, because those belong to the older build. Add the drafting-off run again [as below](#drafting-off-and-on).

The RDNA backend defaults to HIP / ROCm. `ZINC_RDNA_BACKEND` changes that default;
an explicit `--rdna-backend` takes precedence. Use `--rdna-backend vulkan` for
legacy AMD Vulkan investigations. `--rdna-kv` chooses the K/V format: F32 by
default on ROCm and F16 on Vulkan. `--rdna-context` sets the context, which is
4,096 tokens unless the model has its own setting.

The run count, warmup count, timeout and RDNA device-index arguments require complete unsigned decimal safe integers. Leading zeroes are accepted. Fractions, exponents, signs, surrounding whitespace, suffixes and unsafe integers fail before a benchmark starts. Run count must be positive; the other three retain their existing zero behavior. The environment-based RDNA device selector follows the same validation.

RDNA suite runs sync into `/root/zinc-bench` by default. Keep that checkout isolated from optimization loops and ad-hoc experiments; sharing `/root/zinc` can overwrite `zig-out/bin/zinc` mid-suite and invalidate later model rows. The suite verifies `zinc --version` reports the requested backend before RDNA measurements, and before every ZINC scenario, so a stale or overwritten binary fails loudly instead of publishing mixed backend data.

`bun tools/performance_suite.mjs --help` lists every flag (target subset, model filtering, remote workdir / libc / model-root overrides, etc.).

For password-auth Intel nodes, the suite reads `ZINC_INTEL_SSH_PASSWORD`, `ZINC_INTEL_SSH_PASSWORD_ENV`, or `ZINC_INTEL_SSH_PASSWORD_FILE` and drives `ssh`/`rsync` through `SSH_ASKPASS`. The generic `loops/optimize_gpu.ts` loop accepts the same variables, plus the `ZINC_GPU_*` equivalents. The generated benchmark commands reference only the env-var name or file path, not the password itself. Remove the temporary secret after the node is converted to key-based SSH.

The default RDNA suite covers Inkling 2 Mini Q4_0, Muse Glimmer 1.5 30B Q4_K,
Qwen 3.8 27B Q4_K_M and, with `--rdna-backend rocm`,
Qwen4 35B-A3B Q4_K_M. Gemma runs only when named with `--models`.
To run Inkling alone, pass `--models inkling-2-mini-q4-0`. Its default context is
4,096 tokens. Choose an explicit Gemma model ID with `--models` for a local
diagnostic, and use `--no-site-write` to write only the diagnostic artifact.

## Drafting off and on

A model with a drafter is measured twice, with speculative decoding off and on.
In the site data the row itself is the run with drafting on, and
`variants.mtp_off` holds the run with drafting off. A model with one of the two
shows that one. The method is MTP (NextN) for Qwen 3.8 and Qwen4, DSpark for
Inkling 2 Mini, and a block drafter.

The suite accepts `--mtp on|off` and `--mtp-drafts N` for `--target rdna`. It
requires ZINC's acceptance counters for each request: a flag alone is
insufficient evidence that drafting ran. Every sample in an on run must show
drafting; an off run must not show it. `--mtp on` works for a model whose
drafter is in its GGUF, such as Qwen 3.8, or installed beside it. Publish the on
run, then attach the off run:

```bash
ZINC_PROMPT_CACHE=0 bun tools/performance_suite.mjs --target rdna --mtp on \
  --models qwen38-27b-q4k-m
ZINC_PROMPT_CACHE=0 bun tools/performance_suite.mjs --target rdna --mtp off \
  --models qwen38-27b-q4k-m --no-site-write --output /tmp/mtp-off.json
bun tools/merge_mtp_variant.mjs --target rdna-rocm --off /tmp/mtp-off.json
```

Greedy decoding should return the same text with drafting off and on. Where it
does not, the row carries a caution. The page then leaves it out of its
averages, and the README chart leaves out the drafting run.

With drafting on, the prefill timer can include draft priming. The server
reports what it covers in `timings.prefill_timing_scope`, and the page repeats it
in the row's details.

## Measure ROCm rows for the website

[`tools/benchmark_matched_mtp.py`](https://github.com/zolotukhin/zinc/blob/main/tools/benchmark_matched_mtp.py) measures one
model with drafting off and on, and
[`tools/merge_matched_mtp.mjs`](https://github.com/zolotukhin/zinc/blob/main/tools/merge_matched_mtp.mjs) publishes its
report. Use them for the rows of a release: they load a drafter from its own
file, send Inkling and Muse Glimmer their raw prompts, compare the text of the
two modes, and record the checksums of everything that ran.

Run it **on the Linux GPU machine**, from the commit that you will publish. The
machine must be idle; an existing GPU process or reservation fails without
terminating anything. Use the scheduler's shared reservation location, not
ZINC's native process-lock file. Each server and its children are owned and
reaped inside the invocation, including failures and cancellation.

```bash
./scripts/zig.sh build -Dbackend=rocm -Doptimize=ReleaseFast

python3 tools/benchmark_matched_mtp.py \
  --backend rocm --device "$ZINC_GPU_DEVICE" \
  --zinc ./zig-out/bin/zinc --zinc-source . \
  --model-id qwen38-27b-q4k-m --model "$MODEL_GGUF" --context 262144 \
  --reservation "$GPU_RESERVATION" --output "$REPORT_JSON"
```

Give `--context` the default that ZINC takes for this model on this card, and leave
the K/V format to ZINC, so that the rows show what an installed ZINC does. The
[ROCm guide](ROCM.md#serving-limits) has the defaults; `zinc --check` prints
the one for your card.

One report covers one model, whose file must match the catalog's checksum. Name
a drafter that has a file of its own with `--env` and its absolute path:

| Model id                 | Options to add                                                                                                                                |
| ------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------- |
| `qwen38-27b-q4k-m`       | None: the MTP head is in the model file.                                                                                                      |
| `qwen4-35b-a3b-q4k-m`    | `--env ZINC_MTP_SIDECAR=<mtp.gguf>`, and `--env ZINC_DFLASH=<dflash.gguf>` as well for the block drafter.                                     |
| `inkling-2-mini-q4-0`    | `--env ZINC_INKLING_DRAFT_MODEL=<dspark.gguf> --env ZINC_INKLING_DSPARK_DEFAULT=1`                                                            |
| `muse-glimmer-30b-q4k-m` | `--modes off` for the default engine, or `--env ZINC_GLIMMER_PACKED=1 --env ZINC_DFLASH=<dflash.gguf>` for the [packed one](ROCM_GLIMMER.md). |

The report lists every `--env` switch, and a file by its checksum and size. ZINC
chooses the number of drafts itself unless `--drafts N` fixes it. Qwen4 can
round a near-tie differently after a long prompt-lookup draft;
`--env ZINC_MTP_LOOKUP_MAX=7` [avoids that](ROCM.md#qwen4-35b-a3b).

Every request uses one slot, temperature zero, seed zero, no prompt caching, and
the suite's prompts and output caps. The row records the context and the K/V format
that ZINC's startup log names; `--env ZINC_KV_CACHE=f32` asks for another one.

Three rounds alternate the order of the two modes. Each mode keeps its server
alive across all workloads, excludes one warmup per workload and measures three
requests. That is nine measured samples per workload and mode, or 72 measured
requests plus 24 warmups per model. HTTP latency is captured separately from the
server's phase timing.

Repeats of a request must return the same text, or the run stops. It also stops
when drafting changes the text. For an investigation, `--record-output-drift`
keeps such a difference in the report as a failed control: `protocol_passed` is
true if the full timing matrix completed, and `passed` is false. Completing the
measurements does not clear it or establish that either wording is incorrect.
`--scenarios` selects a subset for a diagnosis, which cannot be published.

### Publish the reports

```bash
bun tools/merge_matched_mtp.mjs \
  --report <model-a.json> --report <model-b.json> \
  --harness-commit <full-commit-of-the-runner>
bun tools/render_benchmark_svg.mjs --readme
```

The merge verifies the report's checksums against the runner's files at that
commit, so commit them before the run. It writes each model's rows to
`site/src/data/zinc-performance.json`, copies the report to
`site/public/zinc/benchmarks/`, and moves the replaced row to the model's
`measurement_history`. A report with a failed output control needs
`--include-diagnostics`; its rows carry the caution.

Rows go to the R9700's ROCm target unless `--target` names another one, and a
report from another card is refused. For the RX 9070 XT, add
`--target rdna-rx9070xt-rocm` to both commands. The second one draws the chart
for that card: `assets/rocm-rx9070xt-benchmark.svg` and its dark and mobile
versions.

Then update the README tables, and check the site:

```bash
bun test tools site
cd site && bun run build && bun run check:benchmarks
```

## Measure ZINC (CLI diagnostics only)

Use this when you need quick engine logs, token traces, or a narrow sanity check. Do not use this path for published prefill/decode rates; those come from one reusable server.

```bash
source .env

# Sync source to test node
rsync -az --delete --exclude '.zig-cache' --exclude 'zig-out' --exclude 'node_modules' \
  --exclude '.DS_Store' --exclude 'site' \
  -e "ssh -p $ZINC_PORT" . $ZINC_USER@$ZINC_HOST:/root/zinc/

# Build and run
ssh -p $ZINC_PORT $ZINC_USER@$ZINC_HOST "cd /root/zinc && ./scripts/zig.sh build -Dbackend=rocm -Doptimize=ReleaseFast && \
  ./zig-out/bin/zinc \
  -m /root/models/qwen4-35b-a3b-q4k-m/Qwen4-35B-A3B-Q4_K_M.gguf \
  --prompt 'The capital of France is'"

# Key output lines:
#   info(zinc): Prefill complete: N tokens in X ms (Y tok/s)
#   info(zinc): Generated N tokens in X ms — Y tok/s (Z ms/tok)
```

## Measure ZINC (HTTP)

Use the HTTP benchmarks for end-to-end API latency, queueing behavior, or to compare the chat endpoint against the raw completions path. For headline RDNA numbers, prefer `tools/performance_suite.mjs`; it starts and stops the server and records its prefill and decode timings.

Caveats:

1. Bench a clean node. Any other process on the GPU contaminates latency and throughput.
2. `POST /v1/chat/completions` is an end-user latency benchmark, not a pure decode-throughput benchmark. The chat route applies templates and stop handling, so many prompts stop after only a handful of tokens.
3. Use `POST /v1/completions` for sustained HTTP decode throughput.
4. ROCm batches decode across requests, except Gemma MoE, Inkling and Qwen4, which run one slot. Vulkan and Metal servers serialize generation: with `concurrency > 1`, aggregate throughput stays roughly flat while per-request latency grows because requests queue behind one active decode. Report aggregate throughput and per-request latency separately.

Run the server and both HTTP benchmarks as one command on the node, after
syncing your checkout there. The
[one-command recipe in AGENT_BENCHMARKS.md](AGENT_BENCHMARKS.md#run-comparable-measurements)
refuses to start while another GPU process runs, builds with ROCm, starts one
server on :9090, runs `tools/benchmark_api.mjs` in `chat` and `raw` mode, and
stops the server on exit. Never `pkill` shared services or leave a server
running between commands.

## Latest single-stream reference

Current numbers for every (target, model, scenario) combination live on the benchmark page: [zolotukhin.ai/zinc/benchmarks/](https://zolotukhin.ai/zinc/benchmarks/). It shows prefill, decode, and the combined prompt-plus-decode time of each recorded run.

## Hot-bench: per-kernel microbenchmarks

Use the dedicated microbenchmark when whole-model decode says "MoE", "shared expert", or `ssm_delta_net` is hot and you need exact per-kernel numbers plus `RADV_DEBUG=shaderstats` feedback. Hot-bench measures the Vulkan kernels (the legacy AMD path), so build it with `-Dbackend=vulkan`; that build also compiles the SPIR-V shaders it loads.

Caveat: hot-bench rotates across multiple buffer sets to reduce cache-hot bias, but treat its GB/s as a kernel-comparison signal, not a final whole-model DRAM bandwidth number.

```bash
source .env

ssh -p $ZINC_PORT $ZINC_USER@$ZINC_HOST "\
  cd /root/zinc && \
  ./scripts/zig.sh build hot-bench -Dbackend=vulkan -Doptimize=ReleaseFast -- \
    --model /root/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf \
    --iterations 200 --warmup 25"
```

Single case + shader stats:

```bash
ssh -p $ZINC_PORT $ZINC_USER@$ZINC_HOST "\
  cd /root/zinc && \
  RADV_DEBUG=shaderstats ./scripts/zig.sh build hot-bench -Dbackend=vulkan -Doptimize=ReleaseFast -- \
    --model /root/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf \
    --case ssm_delta"
```

Available cases: `q8_router`, `q8_shared_gate_up`, `q8_shared_down`, `q8_ssm_out`, `ssm_delta`.

## Troubleshooting

If a rate drops without a code change, check in order:

1. **Dirty benchmark node** — stop your own stray `zinc` processes before comparing runs, and check the host's load.
2. **DPM stuck low** — long-running GPU processes can hold the R9700 in low-DPM. A reboot restores peak clocks. (Effort 10 baselines were corrupted by this for ~22 days.)
3. **GECC** — `cat /sys/module/amdgpu/parameters/ras_enable` must show 0; set `amdgpu.ras_enable=0` in `/etc/default/grub`.
4. **Wrong device** — device order can change across reboots, and mixed APU+dGPU nodes list two. ZINC's startup log names the GPU it runs on; `rocminfo` and `vulkaninfo --summary` list them.
5. **Mesa version** (Vulkan) — `dpkg -l mesa-vulkan-drivers` should show 25.0.7. 25.2.8 causes a ~14% RADV regression. Pin it in `/etc/apt/preferences.d/mesa-pin` to prevent an automatic upgrade.
6. **Reboot** — Mesa/driver changes need a reboot to take full effect.
7. **Wrong endpoint for the question** — `/v1/chat/completions` for chat latency and queueing, `/v1/completions` for sustained HTTP decode throughput.
8. **Early chat stops** — if chat completions are ending after a handful of tokens, change the prompt or switch to `/v1/completions`.

## Internal: the pinned reference build

Benchmarks do not need this section. For an investigation, three internal tools
can also time a pinned llama.cpp build: `--phase all` or `--phase baseline` in
the suite, `--engines zinc llama` in the ROCm runner, and the
[Intel Arc protocol](INTEL_PERFORMANCE.md#matched-gpu-benchmarks). The page, the
charts and the README do not show those timings.

These tools accept only the revision in
[`config/benchmark-reference.json`](https://github.com/zolotukhin/zinc/blob/main/config/benchmark-reference.json).
Refresh the pin, then build `llama-server` and `llama-tokenize` from exactly that
checkout on the GPU machine, for the backend that ZINC uses:

```bash
bun tools/benchmark_reference.mjs update

# LLAMA_SOURCE and LLAMA_BUILD are operator-supplied paths on the worker.
cmake -S "$LLAMA_SOURCE" -B "$LLAMA_BUILD" \
  -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=OFF \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build "$LLAMA_BUILD" -j4 --target llama-server llama-tokenize

# For ROCm use a separate build with -DGGML_HIP=ON instead of Vulkan,
# -DAMDGPU_TARGETS=<gpu-target>, and the ROCm clang/clang++ compilers.

bun tools/benchmark_reference.mjs check
```

Freeze the revision through an active investigation. Release correctness
qualification has its own pin in `config/release/targets.json`; refreshing this
one does not revise old release evidence.

`--phase all` measures ZINC first and the reference after it. `--phase baseline`
times only the reference and leaves the recorded ZINC rows, with their date and
source, as they are.

## Dated records

- Gemma's [Vulkan revalidation protocol](VULKAN_GEMMA_SLIDING_WINDOW.md#repeating-the-benchmark-after-a-correctness-fix)
  runs the numerical, tokenizer, complete continuation and recovery gates before
  the repeated server timings. Publication replaces only a passing model's rows
  and preserves its complete old record and caution in measurement history.
- The [Intel Arc protocol](INTEL_PERFORMANCE.md) covers the four Intel benchmark
  models (two of them gate releases) with correctness checks, streaming
  first-content latency, startup, and process/GPU memory evidence.

### Inkling DSpark output check

On the RX 9070 XT, llama.cpp at `5b1ba66b59ef` changed its greedy output
with DSpark on three of four benchmark prompts. The server used
the published Q4_0 target and Q8_0 drafter, one slot, and a 4,096-token
context. The token check sent the published raw prompts to `/completion`
with `return_tokens: true`, temperature zero, seed zero, and a cleared slot
before each request. Three consecutive requests at a five-token draft window
reproduced the same divergence points. [Published prompts and model hashes](https://zolotukhin.ai/zinc/benchmarks.json)

| Prompt            | First differing output token | Token ID off → on |
| ----------------- | ---------------------------: | ----------------- |
| Quick chat        |                           82 | 149876 → 165407   |
| Coding review     |                          113 | 152103 → 196997   |
| Incident context  |       All 128 tokens matched | —                 |
| Long coding draft |                            9 | 149887 → 150665   |

The two highest target scores reversed order at each first difference.
A one-token draft window still differed on three prompts. The December 1
rerun reproduced the same three first token differences at draft windows of
two, three, and four, with one request per prompt at each window. Disabling
Flash Attention on both runs also left three differences. Without DSpark,
reducing the microbatch size from 256 to one changed the long coding draft
by itself. The affected December 1 rows carry this note in the published JSON.
[Related llama.cpp issue](https://github.com/ggml-org/llama.cpp/issues/25618)
