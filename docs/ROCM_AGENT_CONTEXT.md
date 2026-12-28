# ROCm attention and coding-context fixes

The first [full-worktree OpenCode trial](OPENCODE_WORKTREE_REPORT.md) failed
before implementing its feature. It exposed two distinct limits: attention
allocated a full context of scores in shared memory, and prompt scratch plus
duplicate KV caches exhausted VRAM. A larger context setting alone did not
solve either problem.

The follow-up replaces those limits in the Qwen ROCm path. Validation used
Zig 0.17.0, Bun 1.4.4, ROCm 7.2.4, and a Radeon AI PRO R9700 with 32GB VRAM.
The model was Qwen 3.8 27B Q4_K_M, with NextN/MTP enabled and one request slot.
The [portable result summary](/zinc/validation/rocm-agent-context-2026-10-25.json)
records the source commits, checks, and scoped measurements without machine
addresses or local paths.

## What changed

- Attention above 8,192 keys uses 1,024-key tiles and an online softmax.
  Decode, causal prefill, MTP verification, and independent request slots share
  that bounded implementation. Each compiled kernel uses 4,364 bytes of static
  shared memory and no dynamic shared memory. The previous short-context
  kernels remain in use below the threshold.
- Prefill processes at most 4,096 tokens per chunk by default. Absolute RoPE
  positions, KV offsets, recurrent state, and convolution history carry across
  chunks. The NextN head is primed at the same boundaries, including the
  preceding chunk's final hidden row.
- A single request slot aliases the existing KV and recurrent allocations.
  It no longer allocates a second complete cache. Slot prefill also preserves
  buffer descriptors correctly, and partial scratch/slot allocation failures
  release allocations already made.
- GPU launch, transfer, BLAS, and synchronization failures latch an execution
  error. Generation fails instead of publishing stale results. A failed
  context returns HTTP 503 from `/health` and requires a server restart.
- Optional exact-prefix reuse restores a recurrent-state checkpoint before
  continuing prefill. It reuses only matching token IDs in a single Qwen
  request slot; it does not approximate or summarize the prompt.

The softmax recurrence follows the standard
[tiled attention formulation](https://arxiv.org/abs/2205.14135): a running
maximum rescales both the denominator and weighted values when a later tile
contains a larger score. Attention sinks participate in the final denominator.
Long-context floating-point reduction order differs from the old kernels;
numerical checks use an independent double-precision reference.

## Kernel and model checks

The GPU validator passed 25 cases. It covers tile tails, the 8K dispatch
boundary, the previously failing 16,080-token prefill, 16K/32K decode, custom
attention scales, attention sinks, GQA, head dimensions spanning multiple
output stripes, independent/permuted slots, speculative positions, and changed
parameters during graph capture/update. Legal short cases also compare with
the original GPU kernels. Output guards are checked. Invalid shared-memory
and kernel launches are rejected, and their execution errors remain latched.

The independent CPU comparison requires finite output and absolute error at
most `0.0003 * (1 + abs(reference))`. These are ROCm/R9700 GPU results; the
shared CUDA implementation needs its own hardware validation.

The 27B server then returned the exact requested key from the start of long
prompts:

| Prompt tokens | Result             |
| ------------: | ------------------ |
|         8,548 | Exact key returned |
|        17,048 | Exact key returned |
|        30,048 | Exact key returned |

A short request after those prompts also passed. A prompt above the 32,768-token
capacity returned HTTP 400, followed by another successful short request.
These retrieval probes check long-context execution; repository coding is a
separate acceptance test.

Two controlled fault-injection checks exercised recovery. An execution failure
before the first attention result produced HTTP 500 for JSON generation, HTTP
503 for health, and an SSE error without a successful finish reason. Later
generation requests also failed. No illegal GPU memory access was injected.

A separate Debug build simulated an allocation failure after a prefill chunk
had already advanced recurrent state. Clearing that partial state before the
ordinary-decode fallback produced identical response bytes and token counts
to an independent ordinary-decode control, for two requests using the same
slot. The injections exist only in private validation builds; production has
no fault-injection setting.

## Reuse repeated prompt prefixes

Agent clients resend the whole conversation with every tool result, and so do
chats with every message. A one-slot server of Qwen 3.5, 3.6, 3.8, Qwen4 or
Inkling reads only what is new, and so does each Qwen4 slot with `--parallel N`,
[Muse Glimmer's packed engine](ROCM_GLIMMER.md) and its ordinary one on a 16 GB
card. `ZINC_PROMPT_CACHE=0` reads every prompt in full. `ZINC_PROMPT_CACHE=1`
turns reuse on where it is off: for Glimmer's ordinary engine on larger cards, and
for Qwen's 27B models on 16 GB, which leave little room for a checkpoint. In
0.5.1, Qwen 3.5 to 3.8 needed it on every card, and Inkling read every prompt in
full.

At a fixed prefill-chunk boundary, ZINC saves what the model keeps besides its
rows in the KV cache, which stay in place. Glimmer's packed engine can go on from
any token, since its results do not depend on how a prompt is cut:

| Model        | Boundary, tokens | What is saved                                                                       | Where                     |
| ------------ | ---------------: | ----------------------------------------------------------------------------------- | ------------------------- |
| Qwen 3.5-3.8 |            4,096 | recurrent state, convolution history and offsets, NextN boundary state              | VRAM, 157 MB for the 27B  |
| Qwen4        |            2,048 | the same, its PLE convolution history and its MTP head's residual                   | VRAM, 66 MB a slot        |
| Inkling      |            1,024 | convolution histories, the sliding windows' rows, and its drafter's if it read them | system memory, 182-190 MB |
| Glimmer      |              any | the sliding layers' rows at the end of the prompt, and its drafter's                | system memory, 72-126 MB  |

A later request must have the exact same token prefix and execution mode to
restore such a checkpoint. A failed prefill invalidates it. This keeps chunk
boundaries and floating-point operation order unchanged, so a reply is the one a
full read gives.

It is not a disk cache. The API still reports the complete prompt length in
usage; `/stats` and the prefill timing log count only tokens actually computed.

### Conversations that take turns

The KV cache of a one-slot server holds one conversation. A request that does
not continue it, such as a chat title, a subagent's task or a second chat, used
to cost it its rows, and its next turn read the whole history again. A Qwen or
Inkling server on ROCm now sets such a conversation aside. Qwen4's request slots
do so too, for a conversation that has to give up its slot (up to 0.7.0 it was
forgotten), and so does Glimmer's packed engine, with one slot or several:

- **Its rows stay in VRAM** on a one-slot server. Only those the next request
  writes over are copied to system memory first. From one of several slots all
  are copied, since the slots share their memory. A token takes 12,224 bytes for
  Qwen4 with the Q8 cache (13,376 in 0.6.0), 39,168 for Qwen 3.8 27B with it,
  32,768 for Inkling, 36,864 with its drafter, and 6,760 for Glimmer. The
  checkpoint's state goes there as well.
  On a 16 GB card Qwen4's experts take that VRAM back, so there all of its rows on
  the card are copied, 2.8 GiB at most. Those past 262,144 tokens are in system
  memory already and stay where they are.
- **Its next turn copies them back** and goes on from the checkpoint, with the
  reply it would get had nothing come between. It can come back into any slot.
- **Prompts that begin alike share the copies.** When a prompt parts from an
  earlier one, the server also keeps a checkpoint at the last chunk boundary
  they share. The next prompt with that beginning, such as another
  subagent's with the same instructions, starts from there. With several Qwen4
  slots the earlier one may still be running in another slot, and a second reply
  asked for while the first is written starts from the first one's checkpoint.
- **A client that hangs up** while its prompt is read frees the server at the
  next chunk boundary. What was read is kept for its next try.

`ZINC_PROMPT_CACHE_MB` sets how much system memory this may take. The default is
enough for two whole contexts, for Qwen4 27,648 at 1,048,576 tokens and 10,368 at
393,216, and never less than 8192, but at most a quarter of what is available
when the server starts; `0` keeps only the last conversation of each slot. The conversations
used longest ago go first, and 4 GiB always stay free for the rest of the system.
In a container or a service with a memory limit, what the limit leaves is what is
available. Lines that start with `Prompt cache:` in the server log show what was
copied, and how long it took.

Time to Qwen4's first token on an R9700 at `-c 393216`, with drafting on
(2026-12-26). Every reply was the one the same conversation got on a server that
read each prompt in full:

| Request                                  | What came between                      | Reading it all |    Now |
| ---------------------------------------- | -------------------------------------- | -------------: | -----: |
| A second turn of 94,862 tokens           | a title request of 35 tokens           |          9.5 s | 0.11 s |
| A third turn of 95,043 tokens            | another conversation of 90,912 tokens  |          9.5 s | 0.23 s |
| A third turn of 371,621 tokens           | another conversation of 94,678 tokens  |         39.3 s | 0.21 s |
| A subagent's 19,840 tokens               | two that begin with the same 16,384    |          1.9 s | 0.35 s |
| 371,256 tokens again after a client left | a title request; 198,656 had been read |         39.3 s | 19.1 s |

With `-c 1048576`, two conversations of 660,367 and 371,440 tokens took turns the
same way: their next turns started after 0.62 and 0.31 seconds, against 76.7 and
39.7 when they are read in full. The default budget holds both on that machine,
which has 91 GiB of memory.

On a server with eight request slots, twelve chats of about 40,000 tokens took turns
(2026-12-27), so that each had lost its slot by its second turn. The first token of
that turn came after 0.2 seconds, and after 3.7 in 0.7.0.

Qwen 3.8 27B with its NextN block and Inkling 2 Mini, each at its default of
262,144 tokens, on the same day. Their replies were also the ones of a full read:

| Request                          | What came between                     | Reading it all |   Now |
| -------------------------------- | ------------------------------------- | -------------: | ----: |
| Qwen: a turn of 9,684 tokens     | a title request                       |          7.6 s | 1.3 s |
| Qwen: a turn of 25,252 tokens    | a title request                       |         21.1 s | 0.7 s |
| Qwen: a turn of 10,039 tokens    | another conversation of 25,252 tokens |          8.0 s | 1.6 s |
| Inkling: a turn of 11,104 tokens | a title request                       |          4.2 s | 0.4 s |
| Inkling: a turn of 32,765 tokens | a title request                       |         15.3 s | 0.7 s |
| Inkling: a turn of 11,125 tokens | another conversation of 32,765 tokens |          4.2 s | 0.4 s |

A turn reads again what follows the last boundary: up to 4,096 tokens for Qwen
3.8, and for Inkling its last reply and the end of the prompt before it. With its
drafter on, Inkling accepted as many drafts as after a full read.

Muse Glimmer 1.5 with its drafter on an RX 9070 XT, whose four slots share the memory
of 16 GB, on 2026-12-27 and with the replies of a full read as well:

| Request                  | What came between                      | Reading it all |    Now |
| ------------------------ | -------------------------------------- | -------------: | -----: |
| A turn of 28,948 tokens  | another conversation of 57,815 tokens  |          8.2 s | 0.06 s |
| A turn of 57,815 tokens  | another conversation of 28,928 tokens  |         17.8 s | 0.07 s |
| A turn of 83,095 tokens  | another conversation of 214,757 tokens |         27.7 s | 0.13 s |
| A turn of 214,757 tokens | another conversation of 83,075 tokens  |         93.7 s | 0.20 s |

Its turns go on from any token, so only what is new in them is read.

Qwen4 on the same card with its whole window, the default since 0.7.0 (2026-12-27):

| Request                    | What came between                     | Reading it all |    Now |
| -------------------------- | ------------------------------------- | -------------: | -----: |
| A turn of 1,021,026 tokens | a question of 29 tokens               |          204 s | 0.70 s |
| A turn of 1,021,058 tokens | another conversation of 66,927 tokens |          204 s | 0.77 s |

The question of 29 tokens had its first word after 0.32 seconds.

### Measurements of the checkpoint

On the R9700, six-request sequences with reuse off and on produced identical
greedy response hashes and token usage for both Qwen 3.5 9B and Qwen 3.8 27B
with NextN enabled. They cover two shared prefixes, a changed prefix, a short
request, and a long request after that reset. Only the two expected shared
prefixes reused tokens. The portable validator was also run against the
ReleaseFast 9B server: all 12 requests passed.

For Qwen4 35B-A3B Q4_K_M at a 64K context, the validator passed all 12
requests with MTP on and with MTP off. Each repeated shared prefix restored
8,192 tokens and answered in 0.16-0.18 seconds, against 1.27 seconds when it
was recomputed. Two 30-turn agent-shaped conversations each added about
1,000 tokens of code per turn and grew to about 30,000 tokens; 28 of the 30
turns restored a checkpoint:

| Conversation                           | Reuse off | Reuse on | Replies                   |
| -------------------------------------- | --------: | -------: | ------------------------- |
| Greedy, thinking off                   |    86.0 s |   21.9 s | identical on all 30 turns |
| Sampled (temperature 1.0), thinking on |    99.9 s |   32.8 s | sampled; not comparable   |

At turn 26 (26,052 prompt tokens) the greedy request took 0.75 seconds with
reuse and 4.57 seconds without.

A real OpenCode run of SWE-bench Verified `pylint-dev__pylint-7080` with
reuse took 458 seconds for 69 requests; 68 restored a checkpoint. The same
instance without reuse took 720 seconds for 70 requests. Sampled agent runs
take different paths: the run with reuse sent more prompt tokens (3.13M
against 2.31M, longest prompt 63,803 against 49,171), so this is a sanity
check, not a controlled speedup.

Run that validator on the GPU test host with an unused output directory:

```bash
bun tools/validate_rocm_prompt_cache.mjs \
  --zinc ./zig-out/bin/zinc --model /path/to/model.gguf \
  --gpu "${ZINC_GPU:?Set your visible GPU selector}" \
  --context 32768 --mtp 1 --output /tmp/zinc-prefix-validation
```

Use `--mtp 0` for a model without a NextN block, and `--max-tokens 400` for
Inkling, which reasons before its visible answer. The validator owns sequential
cache-off/cache-on servers, checks exact response/usage parity and computed
prefill counters, and stops both servers. Its public result JSON omits local
paths and device selectors; raw server logs stay in the chosen directory.
These are correctness diagnostics, not a replacement for the matched
performance suite.

A captured 25,649-token coding request also produced identical content, tool
arguments, finish reason, and token usage across two uncached runs and cold/
warm cached runs. The warm cached request took 26.22 seconds versus about
71.8 seconds without reuse in this diagnostic. A llama.cpp HIP reference replay
returned a valid tool call too, but used a different rendered prompt (25,925
tokens) and chose a different next action. That is neither an exact-template
comparison nor a coding-task pass.

## Repository coding result

The backend checks above do not establish reliable autonomous coding. The
follow-up full-worktree runs still needed supervision:

| Run                                               | Outcome                                                                                                                                                                |
| ------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 27B, 32K, normal OpenCode tools                   | Stopped after 1,686 seconds of inspection; 22 tool calls, no feature edits or project tests. No GPU execution error.                                                   |
| 9B, 32K                                           | Timed out after 900 seconds; 23 tool calls produced a partial, uncompilable discovery endpoint.                                                                        |
| Resumed 9B with exact-prefix reuse                | Timed out after 1,200 seconds; 141 tool calls, including repeated calls within individual model responses. The patch still failed validation.                          |
| 27B repair with independent checks between rounds | Repaired the serializer and server wiring, then added the missing module documentation after a failed project check. The overall run still timed out at 1,200 seconds. |

In the final run, the agent executed a command that passed the protected
serializer acceptance test, 725 Zig tests, 674 Bun tests, and ROCm compilation.
However, the wrapper had not completed its next independent check when the
timeout expired: the verbose successful command log had expanded the next
model request to 28,200 prompt tokens. This run is recorded as **timed out**,
not as a successful verified coding task.

The reviewed discovery implementation is included in the source. Supervisor
review added a long-name ownership test and corrected the separate managed
startup-path handoff. These supervisor changes are not attributed to the model.
The serializer now has ten CPU tests covering JSON shape, integer fields,
escaping, Unicode, basename privacy, and allocation ownership.

A later bounded feature task completed with the enforced tool limits and code
review feedback; its result is recorded below. It does not change the outcomes
of these earlier runs.

The harness now gives verified rounds a different contract: edit, finish the
round, and let the wrapper run the full check outside the model conversation.
Failures return bounded diagnostic excerpts, including errors in the middle of
large logs. The complete output still streams to stderr. Unit tests cover
same-session repair, failed checks, API errors, cancellation, timeouts, and
diagnostic truncation. The completed feature below exercises this contract
with actual model inference and code-review feedback.

### Harness recovery checks (2026-10-26)

Verified editing rounds now have a separate deadline, defaulting to five
minutes, and reserve time for the independent check. When editing reaches its
deadline, the wrapper stops OpenCode and checks the partial patch. A failed
check can resume the same session; a passing check can finish the task.
Cancellation and API errors still fail the run. Owned POSIX background tools
are stopped even when the main child exits first.

A CPU protocol fixture exercised actual OpenCode 1.19.4 with scripted streaming
responses. The first response wrote an incorrect implementation, then the
next response stalled. Both wrapper versions had the same 12-second overall
budget. The earlier wrapper exited 124 without running verification. The new
wrapper stopped editing after eight seconds, ran a failing acceptance check,
resumed the same session, applied the scripted correction, and passed the
independent check in 8.9 seconds. The acceptance test and portable configuration
remained unchanged. These are harness transport/lifecycle checks; no model
performed inference or demonstrated coding ability in this fixture.

That recovery change passed all 26 harness tests on Linux and macOS, covering cancellation and API
errors as well as real subprocess checks for partial edits and background
process cleanup.
The combined Zig/Bun CPU command passed; standalone Bun had 692 passing tests,
six skipped GPU/API tests, and no failures. The RDNA GPU was unavailable during
these protocol checks; they contain no model-driven coding or performance result.

### Harness failure checks (2026-10-26)

Further failure checks found that an OpenCode JSON API error could leave the
client alive until its editing deadline. The wrapper now stops that child as
soon as it reports the error, returns failure even if the child exits zero,
and skips independent verification. A real subprocess regression checks that
the stopped client cannot continue tool work after the error.

Empty or whitespace-only tasks are rejected before reading the project config
or launching commands. Task and round timeouts are limited to positive integer
milliseconds up to 2,147,483,647: a Bun probe confirmed that a larger native
timer instead fires after one millisecond. The overall budget now uses a
monotonic clock, and verification returning zero after that deadline cannot
produce success. User interruption still takes precedence over timeout.

All 31 harness tests pass on Linux and macOS. The full CPU suites pass with
697 Bun tests, six GPU/API skips, and no failures, plus the Zig suite.
Actual OpenCode 1.19.4 also passed two CPU protocol fixtures using scripted
responses: the timeout/repair sequence still completed, and an HTTP API error
produced a failing run without starting verification. The portable config
remained unchanged in both fixtures. These checks perform no model inference;
later sections record the completed GPU-dependent acceptance and performance
checks.

A portable [CPU protocol validator](https://github.com/zolotukhin/zinc/blob/main/tools/validate_opencode_harness.mjs)
now reproduces the timeout/repair and API-error cases, and the test workflow
runs it with actual OpenCode 1.19.4. It also passed locally with OpenCode
1.18.33 using a project path containing spaces and Unicode. CLI diagnostics
are captured separately from the JSON event stream; the validator's result
summary omits paths, endpoints, credentials, and session IDs. The latest local
CPU checks pass with 32 harness tests, 698 Bun tests, six GPU/API skips, and
the Zig suite. These remain protocol checks with scripted responses.

### Context limits in actual OpenCode

After GPU recovery, a fresh 27B coding task still failed before producing a
patch. Three whole-file reads returned 28,358, 16,630, and 36,181 characters.
The accumulated request exceeded the 32K server context after 200 seconds
and five tool calls. The wrapper returned failure on the HTTP 400 API error,
started no verification, and stopped its owned processes. Protected tests
and configuration remained unchanged.

The setup helper now installs a portable, versioned local OpenCode hook.
It caps reads at 80 lines and shortens tool outputs above 6,000 characters,
keeping the head and tail with an explicit notice. Offsets still work, and
truncation preserves Unicode boundaries. Compaction also reserves room for
new tool results. The hook has no package dependencies or captured environment.
Existing unrelated files and symlinks are not overwritten.

Headless runs load the hook: OpenCode's
[`--pure` mode disables external plugins](https://github.com/anomalyco/opencode/blob/v1.19.4/packages/opencode/src/plugin/index.ts),
including explicitly configured local hooks. An actual-CLI protocol fixture
checks a default whole-file read and a long Bash result before accepting its
scripted patch. This verifies tool limits without claiming model coding ability.
All three protocol cases pass with actual OpenCode 1.19.4 on Linux and 1.18.33
on macOS, including a project path with spaces and Unicode. The wrapper has
36 passing tests on both platforms; the full CPU suites pass with 702 Bun
tests, six GPU/API skips, and the Zig suite.

### A completed feature with review feedback

The next fresh Zinc worktree used OpenCode 1.19.4, the 27B model at 32K context,
NextN enabled, and exact-prefix reuse. The task added a setup-only `--dry-run`
configuration preview and documented it in the OpenCode guide.

The first editing round read source without making changes. Its independent
check failed and resumed the same session. The second round implemented the
feature and passed the initial checks after 465 seconds and 14 tool calls.
Code review then found two gaps in those acceptance checks: the preview emitted
an extra newline, and `run --dry-run` without a task gave a task-required error
instead of the setup-only error. The checks were strengthened before accepting
the patch.

The same model session repaired both issues after that feedback, using one
read, one edit, and one Bash call. The editing round reached its three-minute
deadline; the wrapper then accepted the partial work only after all twelve
stricter acceptance categories, the existing harness tests, the full project
CPU checks, formatting, and patch-whitespace checks passed. This exercised the
verified-timeout path with actual model inference.

The supervisor did not edit the implementation. Protected tests, configuration,
and the generated context hook remained unchanged. Twenty traced requests used
the passthrough proxy without synthetic or repaired responses. Both jobs
stopped their owned model server, proxy, and wrapper. Six permanent CLI tests
now cover exact preview bytes, option overrides, filesystem preservation,
runtime-value privacy, command scope, and invalid budgets; the full local CPU
suites pass with 715 Bun tests, six GPU/API skips, and the Zig suite. The
benchmark tooling has 81 passing tests covering backend device checks and
matched server context capacity.

This is one accepted repository feature **with review feedback**. The previous
timeouts and context failures remain recorded; broader unsupervised coding
reliability is not established.

## Remaining hardware validation

After the coding trial, a short-context regression comparison could not start:
the previously working R9700 failed to resume from PCIe sleep, and the older
control binary returned `CudaNoDevice` before loading the model. Kernel logs
reported a D3 power-state/resume failure. This is not a measured performance
regression. All owned model servers were stopped.

Active-power requests and device-only reset/rebind attempts did not recover
the GPU; a driver probe remained blocked in a firmware mailbox handshake.
The node returned after a reboot on October 26. ROCm and ZINC's own device
diagnostic then passed, the existing application services were running, and
systemd reported no failed services.

The parked GPU checks now pass against the frozen ReleaseFast/Debug builds:

- Direct GGUF and managed-ID startup both pass live discovery, basename
  privacy, context capacity, generation, and method-routing checks. The 27B
  server passes all 23 API checks, including JSON/SSE parity, Unicode, tools,
  malformed requests, cancellation, and a long prompt.
- The Debug 9B build passes nine ordinary slot checks and eleven graph checks
  at 32,768 tokens per slot. They include 17,048- and 30,048-token prompts,
  concurrent conversations with distinct keys, an actual two-row decode
  batch, and short requests after long ones. The graph boundary probe starts
  at 8,190 prompt tokens and ends at 8,198, crossing the 8K dispatch threshold.
- The matched short-context diagnostic uses one warmup and three measured
  runs of each of four scenarios. Greedy output hashes and token usage match
  the previous control binary exactly. Candidate median decode rates are
  0.19–0.29% lower, and wall times are 0.17–0.34% higher. This diagnostic
  checks short-context stability; it does not establish a speed improvement
  or replace the reusable-server performance suite.
- The llama.cpp HIP reference also returns the exact key from a 17,048-token
  prompt. Every validation job stops its owned model server.

The [portable results](/zinc/validation/rocm-agent-context-2026-10-25.json)
record source/binary fingerprints, the individual hardware checks, and the
accepted feature task with its review feedback.

### Matched throughput after recovery

The reusable-server suite was rerun with the same 27B GGUF, one slot, a
32,768-token capacity for both servers, one discarded warmup, and five
measured runs per scenario. ZINC used NextN with prompt reuse disabled;
llama.cpp used its HIP backend at commit `5f436dddb`. Both used the same
ASPM/clock policy. Prompt counts match exactly, and both engines reach every
requested output budget. The suite's automatic preview checks pass.

| Scenario          | Prompt tokens | Output tokens | ZINC decode | llama.cpp decode |
| ----------------- | ------------: | ------------: | ----------: | ---------------: |
| Quick Chat        |            58 |            96 |       64.33 |            30.13 |
| Coding Review     |           183 |           160 |       74.67 |            30.09 |
| Incident Context  |           349 |           128 |       67.59 |            30.10 |
| Long Coding Draft |            80 |           256 |       73.06 |            30.10 |

Decode values are median tokens per second. Summed prompt-plus-generation
phase time is **10.033 seconds for ZINC versus 22.555 seconds for llama.cpp**:
**2.248× the phase throughput**, or **55.52% less phase time**. These are the
suite's fixed short prompts; the 32K setting describes server capacity.

The runner now checks ROCm through ROCr inventory and uses logical device zero
after filtering visibility. `--rdna-context` makes capacity explicit for both
servers. The portable report retains each measured sample and source/binary
fingerprints. This campaign stopped its owned servers and restored the original
power settings.

## Reproduce the GPU validator

Run this only on the GPU test host, from the repository root. It loads no model.

```bash
cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
  -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_attention.c \
  src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
  -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-attention
ROCR_VISIBLE_DEVICES="${ZINC_GPU:?Set your visible GPU selector}" /tmp/validate-rocm-attention
```

For repository tasks on a suitable GPU, use `--context 32768 --parallel 1`
and match that limit in `tools/setup_opencode.mjs --context 32768`.
`ZINC_PREFILL_CHUNK=<positive token count>` changes the scratch bound; increasing
it consumes more VRAM. Keep file reads targeted and inspect the worktree and
test output independently of the agent's final message.
