# Qwen4 T=1 decode on ROCm: measured, built and set aside

These are ideas for Qwen4 35B-A3B single-token decode on gfx1201 (R9700) that
were measured or designed. Most were set aside, and are written down so they
are not redone; the resident mixer launches near the end were built. Times
are from a per-kernel trace of one decode pass (549 launches, ~7.5 ms of
kernel time, ~2.0 ms of gaps) and from standalone benches with weights
streamed from DRAM.

## HC grouped norm folded into the down projection

Each mixer runs `qwen4_hc_combine_norm` (grid (hc = 4, T), 1024 threads,
2.76 µs), then the down projection of the four normed streams
(`dmmv_q8_0_fast` 260 x 8192, 6.0 µs, or `dmmv_bf16`, 9.5 µs), then
`qwen4_hc_up_mix`. The idea was to drop the combine/norm launch (78 a token)
and have the down kernel compute it in a prologue.

- Redundant work: every down block needs all 8192 normed values, so each of
  the 260 blocks rereads `res` (32 KB) and the block output (8 KB) and redoes
  the four sums of squares: ~10.4 MB of L2 reads a mixer, ~40 float4 loads a
  lane before the dot starts. Estimated +1.5-2 µs on each down.
- Exact order: the 64-thread down block can reproduce combine_norm's
  reduction (32 warps of 32, a butterfly each, then a butterfly over the 32
  partials) by having each lane play one virtual lane of every virtual warp.
  The BF16 down (256-thread blocks) needs its own mapping: two fused kernels.
- Residual: all blocks read the old `res` while the new one is written, so
  `res` needs a ping-pong (or one ticketed block writes it). The one-row
  scratch's `res` has about 30 users (hc_init, combine and norm, PLE conv and
  gate, the MTP eh_proj write and h_input copy, slot row views, the debug
  download), each of which would read the current half; the MTP draft path
  shares that scratch.
- Inject values: the fused down overwrites `lo`, whose `[rank, rank + 4)`
  words hold the previous mixer's inject values that every block reads, so
  `qwen4_hc_up_mix` would have to copy them to a side buffer.
- Saving: 78 x (2.76 µs + ~1.7 µs launch) minus the prologue on 78 downs,
  ~200-235 µs a token (~2.2-2.6%) on paper; the prologue estimate is the soft
  part.

Not built: ~2% for a residual ping-pong across ~30 sites, an inject side
buffer and two emulated-tree kernels. Worth revisiting only with a larger
change to the HC scratch.

## Router dot loop fully unrolled

`moe_router_topk` with its 256 x 2048 F32 dot loop unrolled 16 instead of 8
(all of K in flight): the same words, 8.55 µs either way (76 -> 99 VGPRs).
Its time is the last block's top-k, not the loads.

## Shared expert in the router launch

The shared expert's gate/up rows and its gate scalar do not depend on
routing, so they can run in extra blocks of the `moe_router_topk` launch,
overlapping its top-k tail, leaving the gate/up kernel only the routed rows.
Every output word matches. Per layer, over 40 layers of weights: router 8.6 ->
11.6 µs, gate/up 24.8 -> 20.8 µs, router + gate/up + down 48.0 -> 47.2 µs:
-0.8 µs a layer, ~0.3% a token, for a router twin and a switch.

## HC up-mix with the weight type fixed at compile time

`qwen4_hc_up_mix` takes the weight type at run time, so a prefetched row
keeps both a BF16 `uint4` and eight converted Q8_0 floats live (103 VGPRs).
Twins with the type fixed at compile time, the Q8_0 quants kept as two raw
dwords, use 62 and 64 VGPRs. The Q8_0 twin matches word for word; the BF16 one
only with its multiply-adds written out (`fmaf(lo, a0, hi * a1)` per word).
Both were slower: Q8_0 8.7 -> 12.8 µs, BF16 11.1 -> 12.6 µs, most likely
because they lose the overlap of the first four rows' loads with the act
prologue.

## Launch gap

A dependent launch costs ~2.6-2.7 µs of wall time. None of these changed it:
`AMD_OPT_FLUSH`, `HIP_FORCE_DEV_KERNARG`, `ROC_USE_FGS_KERNARG` (worse at 64
blocks), `DEBUG_CLR_AQL_BARRIER_OPT`, `ROC_SYSTEM_SCOPE_SIGNAL`,
`AMD_DIRECT_DISPATCH`. Two things do: fewer launches, and packets of our own.

### Packets of our own (built)

HIP 10.2 gives every packet on gfx12.0 a system-scope acquire fence and keeps
kernel arguments in host memory. So a launch first waits for a cache
invalidation, then for reads over PCIe. The launches of decode passes now go
through an HSA queue that the shim opens itself (`src/rocm/rocm_direct.h`), with
an agent-scope fence and the arguments in video memory. In a chain of dependent
launches of 16 workgroups each, a launch then takes 2.35 us instead of 4.28.

| Pass                         | HIP's stream | The shim's queue |       |
| ---------------------------- | ------------ | ---------------- | ----- |
| One-token decode             | 141.0 tok/s  | 145.4 tok/s      | +3.1% |
| MTP cycle at 2 drafts        | 10,672 us    | 10,438 us        | -2.2% |
| MTP cycle at 3 drafts        | 12,235 us    | 11,957 us        | -2.3% |
| Eight slots, 400 tokens each | 468 tok/s    | 476 tok/s        | +1.6% |

What it took to be exact:

- **Arguments in cached memory need care.** The L2 may still hold what the
  argument ring held a lap ago, and an agent-scope fence does not empty it. The
  first launch of each lap therefore acquires at system scope, behind everything
  before it.
- **No two launches may share an L2 line, and those have 256 bytes.** With
  blocks of 128 bytes, a launch brought its neighbor's half of the line into the
  L2 before the CPU had written it. `tools/validate_rocm_direct.c` found that
  within 200,000 launches.
- Packets without any acquire fence gave wrong replies and saved nothing.
- Uncached argument memory costs 0.5 us a launch. The packet ring in video
  memory brought nothing.

`ZINC_DIRECT_LAUNCHES=0` keeps decode on HIP's stream, and
`ZINC_ROCM_DIRECT=0` never opens the queue. Prompt passes stay on HIP's stream:
hipBLAS needs it, and their launches are long.

## Expert down with its loads up front

A `dmmv_q4k_experts_down_wave` variant that issues all of a row's loads
before the dot products was slower: the extra VGPRs cost more occupancy than
the loads gained. Warming the routed down slices' translations from the
gate/up kernel (`ZINC_DOWN_WARM`) is the change that helped.

## Expert down with several rows per wave

`dmmv_q4k_experts_down_wave` launches exactly 2,048 waves, the whole GPU in
one round, and in a decode trace it was bimodal, at about 12.8 or 21.3 µs.
Twins with slack, two or four rows per wave or four-wave blocks, were exact
but slower in the bench (19.1, 24.6 and 15.7 µs, against 15.0-15.3): a wave's
rows run back to back, so their latency adds up. Occupancy was not the cause
either: `qwen4_hc_up_mix` also launches 2,048 waves of 256 and is not bimodal.

## Why the expert down was bimodal: SSM state writeback

The slow mode followed the layer order. Down was fast 85% of the time in a
layer right after full attention (L % 4 == 0) and 38% of the time after an
SSM layer. Each SSM layer rewrites its 2 MiB recurrent state; the dirty lines
are written back about a layer later, while the next layer's expert down
streams its weights. Ruled out on the way: the arena's 2 MB placement (fast
and slow layers share the same phases), persistence across layers, gate/up
time and the launch gap. Translation looked likely because the routed-slice
warm raised the fast share, but in one arena at the model's real offsets,
gate/up then down is 97% fast without it.

A bench that wraps each gate/up + down in an emulated layer (a 21 MB weight
read, the 2 MiB state read and written in SSM layers only, a 12 MB read)
reproduced it:

| State in SSM layers              | Down fast share | Down mean |
| -------------------------------- | --------------- | --------- |
| Read and written                 | 38.8%           | 18.29 µs  |
| Read only                        | 91.6%           | 13.86 µs  |
| None                             | 92.3%           |           |
| Written with non-temporal stores | 90.1%           | 14.05 µs  |

`ssm_decode_fused_nt` (#254) stores the state non-temporally, same values,
and `ZINC_SSM_NT=0` turns it off. In situ, the down's fast share went from
53% to 89% and its total from 682 to 561 µs a token; GPU busy time fell 243
µs a token and decode 2%.

## Non-temporal state stores on the drafting path

The DRAFTS=3 verify writes the state too (`ssm_decode_fused_pp` into the
ping-pong buffer, then `ssm_state_rollback` on a rejection), so `_pp_nt`,
`_history_nt` and `ssm_state_rollback_nt` twins were written and compiled.
A trace of the default path (r4, 64 tokens, 25 cycles) showed nothing for
them to win, so they were not merged:

- the verify's `dmmv_q4k_experts_down_grouped` has no split by layer class
  (both classes about 83% in 28-36 µs). Its slow mode follows routing: it
  clusters by verify and by layer, and the same layer's gate/up is slow with
  it, so it tracks how many distinct experts the four rows hit;
- a verify after a rejection is no slower than one after a full accept;
- the first draft pass after a rejection is 38 µs slower than after a full
  accept, but a rejection also means a narrower catch-up, so that is an upper
  bound on the rollback's writeback: about 11 µs a token, 0.2%.

The bigger targets on that path are the verify's grouped gate/up (914 µs a
committed token in that trace) and the launch gaps.

## Resident one-token mixer launches (built)

The one-token fused mixer launch (`qwen4_hc_norm_down_up_{q8,bf16}`: the
pending combine and norm, the down projection and the up mix, roles by
ticket) has more blocks than the R9700 runs at once. Its 256 up mix blocks
alone fill the 256 slots for 256-thread blocks, so its last up mix blocks
start only after the norm and down blocks end, and its down and up mix blocks
read their weights a block at a time after their wait. The resident twins
(`qwen4_hc_norm_down_up_{q8,bf16}_res`, `ZINC_HC_RESIDENT`) take four up mix
columns a warp and four BF16 down rows a block. That is 133 blocks, all
resident at once (`amdgpu_waves_per_eu(10)`; 116 and 111 VGPRs), and every
block loads its weights into registers before it waits. In
`tools/validate_rocm_hc_resident.c`, with the weights cold in the 64 MiB
cache, the Q8_0 launch went from 23.3 to 18.9 µs and the BF16 one from 24.4
to 21.8 µs.

Because the whole grid is resident, the launch can also go early, beside the
launch that writes its input (the `_xw` forms, sent as any-order launches).
Its down and up mix blocks then load their weights while the producer runs,
and only the four norm blocks wait for the producer:

- the attention mixer goes early beside the MoE launch, whose expert down
  blocks count themselves done (`moe_router_gu_down_wave_bf16_sig`,
  `ZINC_PLAIN_EARLY_HC`). The MoE launch takes its blocks' roles by ticket
  too and may still be drawing them, so the mixer draws its tickets from a
  second counter (`chain_buf[48]`);
- a recurrent layer's FFN mixer goes early beside the out projection, which
  already goes early beside the SSM step (`dmmv_q8_0_dw_wait_sig`,
  `ZINC_PLAIN_EARLY_FFN_HC`);
- a short MTP verify (up to four rows) sends its plain B-row mixer launches
  early beside their producers, as the slot passes do
  (`ZINC_VERIFY_EARLY_HC`).

Decode tok/s in the server, on main 9330bd06 and on that tree with these
launches. Both used the default 393,216-token context. The configurations
were interleaved, three visits each, and every visit ran eight prompts of 256
tokens per sampling set. Each cell is the median visit, with the range over
visits:

| Path                    | main                | with these launches | Change | Without the FFN mixer early |
| ----------------------- | ------------------- | ------------------- | ------ | --------------------------- |
| MTP off                 | 133.4 (133.4-133.5) | 138.2 (138.1-138.3) | +3.6%  | 137.5 (137.1-137.6), +3.1%  |
| MTP, 3 drafts           | 162.7 (162.5-162.7) | 164.4 (164.0-164.4) | +1.0%  | 163.9 (161.6-164.3), +0.7%  |
| MTP, adaptive (default) | 170.3 (169.0-170.9) | 172.6 (172.5-173.4) | +1.4%  | 172.4 (172.0-172.5), +1.3%  |

The FFN mixer going early (`ZINC_PLAIN_EARLY_FFN_HC`) is the last column's
difference. With MTP off it adds 0.5%, and every visit with it beat every
visit without it. With MTP it is no slower, so it is on by default. On a
4,314-token prompt the time to first token stayed at 0.64 s.

Every one of these is exact. The validator compares every word each form
writes against the plain launches in order, and in the server the logits
hashes at every position, the texts and, at three drafts, the accepted draft
counts matched main.

### Copying a kernel can change its rounding

The first resident build differed from the plain launch at every position of
a plain decode. hipcc and hipRTC contract `a * b + c` into an fma where they
choose, and in `a * b + c * d` either product can be the fused one, so a
copied expression can round differently in the copy:

- the norm's sum of squares: the plain loop compiles to one fma a square,
  chained from 0. With two squares unrolled, the compiler fused them as
  `fma(r0, r0, r1 * r1)`;
- the BF16 up mix dot: the plain launch computes a column pair as
  `fma(lo, a_even, hi * a_odd)` with the odd product rounded first. The copy
  fused the other product;
- in the 2-4-row forms (not built, below), an F16 copy written as a product
  and a conversion became one `v_fma_mixlo_f16`, which rounds once. An opaque
  `asm` on the product kept the two roundings.

The resident twins pin the plain launch's order with `__fmaf_rn` and
`__fmul_rn`. Read the plain kernel's ISA to see what it computes, and compare
words, not tolerances.

## A verify's SSM step and router beside their producers (built)

A short MTP verify (two to four rows) sends two more launches early, each
beside the launch that writes its input:

- the recurrent layers' SSM step beside their input projections
  (`ssm_decode_fused_pp_wait`, `ZINC_VERIFY_EARLY_SSM`). Each block loads its
  state while the projections run, replays the last verify's rejection if there
  is one, and only then waits for them. It stores the state non-temporally, as
  decode's step does;
- the MoE router beside the FFN mixer's launch, as the slot passes send it
  (`ZINC_SLOT_EARLY_ROUTER`).

When a verify rejects its first draft, the MTP block has one row to catch up
on. Its K and V projections now take decode's launch (`dmmv_multi4`) instead of
two hipBLAS calls on weights converted for each. The two sum in different
orders, so a later draft may differ, but a reply does not: the verify decides
every token.

Times on the R9700, in one server whose cycles took turns between the
configurations, over ten greedy replies of 800 tokens at the default context
(740 to 810 cycles of each kind):

| Cycle            | Verify, main | Cycle, main | Early step and router     | And the one-row catch-up  |
| ---------------- | ------------ | ----------- | ------------------------- | ------------------------- |
| 2 drafts, 3 rows | 9,502 us     | 10,672 us   | verify -2.3%, cycle -2.8% | verify -2.3%, cycle -3.4% |
| 3 drafts, 4 rows | 10,619 us    | 12,235 us   | verify -2.1%, cycle -2.5% | verify -2.0%, cycle -2.9% |

`tools/validate_rocm_slot_chain.c` compares every word of a layer's early step
with the launches in order, `tools/validate_rocm_ssm_replay.c` does so for
chains of verifies and rejections, and the replies match main's.

Two relatives were tried and dropped:

- **The gate rows of the input projections after the SSM step.** The step reads
  them last, so they were launched behind it, which let it start sooner: about
  0.6% to 1% more of a cycle. But then a launch waits for one that is behind it
  in the queue, and any packet between the two with its barrier bit set makes
  each wait for the other. That happened, and the step gave up its wait with
  wrong results. **A launch may only wait for launches ahead of it in the
  queue.**
- **One-token decode's step beside its input projections.** Exact, but slower:
  138.6 tok/s with MTP off against 141.2 with the switch off. Those projections
  (`dmmv_multi4_wait`) have a block a row, so 12,352 blocks count themselves
  done, where a verify's have four rows a block.

## The sparse-attention indexer beside the projections (built)

Past 2,051 tokens each attention layer first runs its indexer: it projects the
token's key and queries, pools the key blocks that the token completes, scores
every block of the context and picks the best 512. Decode and short verifies (up
to four rows) ran those launches in order with the layer's Q, K and V
projections. The projections only stream weights, and take 42 us whatever the
context is. The indexer's time grows with it.

The indexer's four launches (`qwen4_qsa_early_proj`, `_norm`, `_score` and
`_pick`) now go first, each waiting inside the kernel for the one before it, and
the projections start beside them. `ZINC_QSA_EARLY=0` keeps the old order.
Microseconds for one layer, from the attention's input to the end of its
projections and indexer (`tools/validate_rocm_qsa_early.c`):

| Tokens in the context | 1 row, in order | 1 row, early | 3 rows, in order | 3 rows, early |
| --------------------- | --------------- | ------------ | ---------------- | ------------- |
| 4,000                 | 59.1            | 54.2         | 80.1             | 55.3          |
| 30,000                | 68.7            | 57.1         | 95.4             | 60.9          |
| 100,000               | 105.2           | 69.8         | 121.9            | 72.4          |
| 200,000               | 117.1           | 80.5         | 144.6            | 86.7          |
| 390,000               | 142.6           | 101.1        | 177.6            | 113.3         |

**Picking from guesses.** The threshold that separates the best 512 blocks is
close to the least one of the layer's last launch: over a reply at 30,000 tokens
their ratio is 0.60 at the 1st percentile, 1.03 at the median and 1.76 at the
99th, and at 200,000 tokens 0.62, 1.02 and 1.66. So while it scores, the score
kernel also stores how many of eight bounds each block reaches, from 1.6 down to
0.51 times that last threshold. The pick takes the highest bound that at least
512 blocks reach and finds the best 512 among those blocks alone, if there are at
most 4,096. Otherwise it selects from all the scores as before, which happened
for 0.4% of the rows at 30,000 tokens and 0.5% at 200,000. The guesses decide how
the blocks are found, never which: the lists are the same words.

A single bound at 0.8 times the last threshold was not enough. It served 76% of
the rows at 30,000 tokens and 47% at 200,000, where the full selections of the
others cost more than the order had saved.

The MTP block's catch-up pass only fills the caches, yet it also projected,
scored and selected for its rows. It now stops after the pooled keys.

MTP cycles at two drafts, in one server whose cycles took turns between the two
orders:

| Context        | Cycles of each kind | Cycle, in order | Cycle, early |       |
| -------------- | ------------------- | --------------- | ------------ | ----- |
| Short          | 1,220               | 10,124 us       | 10,043 us    | -0.8% |
| 30,000 tokens  | 570                 | 10,986 us       | 10,594 us    | -3.6% |
| 200,000 tokens | 310                 | 11,781 us       | 11,047 us    | -6.2% |

Whole greedy replies in one GPU window, the same texts from both builds:

| Reply                        | Before      | With the early indexer |       |
| ---------------------------- | ----------- | ---------------------- | ----- |
| 10 x 800 tokens, MTP         | 192.2 tok/s | 192.7 tok/s            | +0.3% |
| After 30,000 tokens, MTP     | 206.6 tok/s | 222.0 tok/s            | +7.5% |
| After 200,000 tokens, MTP    | 201.6 tok/s | 218.6 tok/s            | +8.4% |
| 4 x 500 tokens, no MTP       | 144.0 tok/s | 147.5 tok/s            | +2.4% |
| After 30,000 tokens, no MTP  | 136.7 tok/s | 141.9 tok/s            | +3.8% |
| After 200,000 tokens, no MTP | 128.2 tok/s | 138.2 tok/s            | +7.8% |

## The output head from a 2-bit copy (built)

The greedy token of a row is found in two passes. The first one bounds the logit
of all 248,320 vocabulary rows from a compressed copy of the head, the second
scores exactly those rows whose bound reaches the best score. The first pass
used a 4-bit copy and lasted as long as memory needs for its 318 MB: 555 us of
a decoded token, 600 us of a three-row verify.

It now reads 145 MB: two bits a weight, and for each block of 64 weights a
minimum and a step of one byte each. A second layer of two more bits a weight
stays aside for the rows that the first one leaves in reach. Both together
(280 MB) take a little less video memory than the 4-bit copy did.

**The bound.** The 4-bit copy bounds a row's error by the Cauchy-Schwarz
inequality. That always holds, but it assumes that every weight's error points
the same way as the input. With two bits the errors are so large that such a
bound leaves most rows in reach. So the copy is quantized with a subtractive
dither: a pseudo-random offset per column is added before rounding and taken
off afterwards. A weight's error is then uniform and independent from column to
column whatever the weight is, and the error of a row's score has a known
deviation: the root of the sum of `(D x)^2 / 12`. The bound is 8.5 of those
deviations, plus outright bounds for the float roundings. The input, rounded to
eight bits, has a dither of its own.

**What that means for exactness.** Every row that the second pass scores gets
its exact logit, so the token is wrong only if the best row's bound came out
below its logit. The chance of that is at most `3 exp(-8.5^2 / 2)`, or 6e-16, a
token: once in 1.6e15 tokens, or in 250,000 years at 200 tokens a second. A
sampled token's list of k rows has about k times that chance. The 4-bit copy
has none. `ZINC_LM_Q2=0` goes back to it, and
`ZINC_LM_Q4=0` scores the full head.

`tools/validate_rocm_lm_head.c` compares both with the full head. Over 1,823
inputs taken from real replies no token differed, no row's logit exceeded its
bound (the largest error was 0.64 of it) and none of 1,334 sampling lists
differed. A greedy token leaves a median of 22 rows in reach of its first
layer, and 344 on average.

Microseconds for the whole head, from the input to the token, with those inputs:

| Rows of x | Draft head, 4-bit | 2-bit | Whole head, 4-bit | 2-bit | Top 20 sampled, 4-bit | 2-bit |
| --------- | ----------------- | ----- | ----------------- | ----- | --------------------- | ----- |
| 1         | 143.9             | 38.4  | 554.7             | 246.3 | 605.2                 | 316.8 |
| 2         | 149.1             | 36.4  | 573.6             | 255.1 | 623.2                 | 335.1 |
| 3         | 157.5             | 38.3  | 601.3             | 262.5 | 657.8                 | 357.0 |
| 4         | 172.5             | 42.6  | 636.8             | 268.7 | 698.8                 | 374.4 |
| 8         | 241.0             | 62.4  | 746.9             | 291.7 | 835.7                 | 431.2 |

The draft head scores the first 65,536 rows only. The passes also start early
now: the second waits inside the kernel for the first one's blocks, and the
first for the input's, which saves two gaps between launches. These times come
from a loop over the head alone. That leaves the draft head's 38 MB in the
card's 64 MB last-level cache. In a real cycle the verify before it has replaced
them, and it takes 73 to 88 us.

Whole replies on the R9700, tokens per second, each pair from one run with the
same text:

| Server                                                      | 4-bit | 2-bit | Change |
| ----------------------------------------------------------- | ----- | ----- | ------ |
| One request, greedy, MTP                                    | 196.0 | 206.6 | +5.4%  |
| One request, greedy, no MTP                                 | 147.6 | 154.0 | +4.3%  |
| One request, temperature 0.7, top-p 0.95, top-k 20          | 191.9 | 202.7 | +5.6%  |
| One request, temperature 1, top-k 64                        | 184.0 | 195.8 | +6.4%  |
| One request, temperature 1, top-k 0, repetition penalty 1.1 | 171.1 | 184.6 | +7.9%  |
| One request, greedy, MTP, the 16 GB cards' layout           | 176.9 | 188.3 | +6.4%  |
| Eight requests, greedy                                      | 477.4 | 491.1 | +2.9%  |
| Eight requests, temperature 1, top-k 64                     | 466.3 | 480.5 | +3.0%  |

Two variants lost. A bound from each row's largest step instead of every block's
own needs less arithmetic, but left a median of 304 rows in reach instead of 22.
And scoring those rows exactly at once, without the second layer, was no faster
on the real head. It would also read them all from host memory in the 16 GB
layout, where the exact head stays there.

## A few rows' layers read their weights before they wait (built)

A pass of two to four rows, a short verify's or that many request slots', is
nearly all weights to read. Three rows of a recurrent layer that use 18 experts
need 93 MB, 148 us of the R9700's memory, and took 213 us. The launches already
started early, but a block read most of its weights only when its input was
there, so the memory idled whenever one launch ended and the next began.

The kernels in `src/shaders/cuda/qwen4_rows.cu` turn that around. A wave owns
whole rows of a weight matrix, reads all of them into registers, and only then
waits for the launch that writes its input. A layer is now this chain
(`ZINC_QWEN4_ROWS=0` keeps the plain kernels):

| Launch             | Blocks (3 rows) | Starts beside                | Waits for                              |
| ------------------ | --------------- | ---------------------------- | -------------------------------------- |
| Token mixer        | 108             | The last layer's expert down | The last mixer's streams, its input    |
| Input projections  | 388             | The token mixer              | The token mixer                        |
| SSM step           | 16              | The input projections        | The input projections                  |
| Output projection  | 64              | The SSM step                 | The SSM step                           |
| FFN mixer          | 108             | The output projection        | The token mixer, the output projection |
| Router             | 16              | The FFN mixer                | The FFN mixer                          |
| Expert gate and up | 1,601           | Nothing: it stays in order   |                                        |
| Expert down        | 128             | Nothing: it stays in order   |                                        |

Three things made the difference between an early launch that helps and one that
does not:

- **At most three weight loads on the way per wave.** A compute unit works its
  loads off in order, whichever wave they are from. When every wave issued all of
  its loads at once, one whose input was ready still waited for the others'
  weights before it got that input. `s_wait_loadcnt 3` after each group of loads
  took a layer from 192.9 to 187.1 us; 1, 6 and 12 were all slower.
- **What a block reads before its wait needs a wait of its own.** The FFN mixer
  reads the streams and the inject values early, which the token mixer writes.
  Its blocks now count those writes done too, and the FFN mixer waits for that
  count first. In the bench the order had always come out right by chance.
- **Two ticket counters.** A mixer's blocks take their roles in the order in which
  they start. An FFN mixer's may start before the token mixer's have all drawn a
  ticket, so the two draw from different words.

Starting the expert launches early as well gained at most 0.4% and is left out.
Mixers split into three launches of their own lost 6% to the one launch.

`tools/validate_rocm_qwen4_rows.c` compares each kernel, then whole layers
launched as a verify launches them, with the plain launches in order: 1,476
outputs, every word the same. Speculative cycles on the R9700, in one server
whose cycles took turns between the old kernels and these:

| Cycle            | Cycles of each kind | Verify, before | Verify, now    | Whole cycle |
| ---------------- | ------------------- | -------------- | -------------- | ----------- |
| 1 draft, 2 rows  | 912                 | 8,022 us       | 7,073 us, -12% | -11.2%      |
| 2 drafts, 3 rows | 1,221               | 8,593 us       | 7,544 us, -12% | -11.2%      |
| 3 drafts, 4 rows | 700                 | 9,623 us       | 8,306 us, -14% | -12.1%      |

Whole replies, tokens per second in total, both builds in one GPU window and the
same text in every pair:

| Server                                                      | Before | Now   | Change |
| ----------------------------------------------------------- | ------ | ----- | ------ |
| One request, greedy, MTP                                    | 207.2  | 235.0 | +13.4% |
| One request, temperature 0.7, top-p 0.95, top-k 20          | 200.7  | 230.9 | +15.0% |
| One request, temperature 1, top-k 64                        | 192.4  | 222.7 | +15.7% |
| One request, temperature 1, top-k 0, repetition penalty 1.1 | 184.5  | 208.7 | +13.1% |
| One request after 30,000 tokens                             | 223.4  | 248.2 | +11.1% |
| One request after 200,000 tokens                            | 229.9  | 259.4 | +12.8% |
| One request, the 16 GB cards' layout                        | 188.4  | 210.2 | +11.6% |
| Two requests                                                | 240.7  | 262.0 | +8.8%  |
| Three requests                                              | 312.1  | 349.8 | +12.1% |
| Four requests                                               | 369.1  | 398.8 | +8.0%  |
| Four requests, temperature 1                                | 360.7  | 388.5 | +7.7%  |

The layer with 18 experts now takes 181 us. In a trace of three-row verifies in a
server, where 15 experts are more usual, a recurrent layer takes 174 us: 12 in the
token mixer once the last layer's experts are done, 48 in the input projections,
28 in the SSM step and the output projection, 13 in the FFN mixer and the router,
and 72 in the two expert launches with the gaps before them. An attention layer
takes 202 us. Its attention launches and its output projection still run one after
another, 61 us in all.

Time stamps from inside the kernels show where a recurrent layer still loses the
33 us between 181 and the 148 that its weights need. From the input projections
to the FFN mixer's weights the memory is busy, so faster arithmetic in the output
projection gains nothing. It is nearly idle for the 14 us in which the token mixer
computes, for the 11 us from the FFN mixer's input to the router's result, and for
about 4 us before and at the start of either expert launch.

## Several slots: the recurrent state in rings (built)

A recurrent layer keeps 2 MB of state for each slot. Every shared pass read that
state and wrote it back, one token further: at eight slots 34 MB a layer, more
than the 27 MB of the layer's four input projections. But a token changes the
state only by one key and value vector a head, 25 KB in all.

`ssm_decode_slot_rows` therefore writes those vectors and the token's convolution
input into two small rings by position, and leaves the state alone. The next pass
loads the state, replays in registers the vectors of the tokens since then (at
most seven), runs its own token and again writes only vectors. Every sixth pass
also stores the replayed state. Layers and slots take turns, so each pass stores
about a sixth of them. The replay repeats the step's fused multiply-adds in the
same order, so every value is the one that a store and a load would have given.

Two things follow from finding rows by position. A token that a verify rejects
needs no undoing, because the next pass replays only the accepted ones and writes
over the rest. And a slot can leave the rings at any time:
`ssm_slot_rows_home` replays what is pending and gives back the ordinary state,
which drafting alone and prompts still use.

The first version took 235 vector registers, so that only one of its 512-thread
blocks fitted a workgroup processor. The replayed vectors now go through local
memory and the step loads its key and query a quarter at a time, which takes 192
registers and fits two.

Greedy 400-token replies on the R9700, tokens per second in total, both builds in
one GPU window, every reply the same:

| Requests | Before | Now   | Change |
| -------- | ------ | ----- | ------ |
| 2        | 262.1  | 270.1 | +3.1%  |
| 4        | 401.4  | 418.7 | +4.3%  |
| 8        | 491.9  | 502.6 | +2.2%  |

The rings take 11 MB a slot. `ZINC_SLOT_RINGS=0` writes the state every pass
again. `tools/validate_rocm_ssm_slot_rows.c` compares random chains of passes,
with rejected tokens and trips home, word for word with decode's step.

## Five to eight rows on kernels of their own (built)

A pass of eight rows, eight requests' or four requests' with a draft each, still
ran the older kernels. A layer whose rows use 46 experts took 388 us, though its
weights need only 246 of the memory's time. `src/shaders/cuda/qwen4_wide_rows.cu` has the
launches of the table above for five to eight rows, one kernel a role for all
four counts: a token past the last repeats the last one's work and stores
nothing. The layer now takes 328 us. The design for fewer rows had to change in
three ways:

- **The input goes through shared memory.** Eight rows of input do not fit a
  wave's registers beside whole rows of weights. A block reads 1,024 values of
  each token at a time, with the next ones always on their way.
- **The code has to be small.** A processor (WGP) has 32 KB of instruction cache,
  a launch runs its code once, and code that is not in the cache costs the
  processor about 100 ns for every 128 bytes. The FFN mixer's down projection,
  written out for eight tokens, took 25 us from its input to its sums, and 3 as a
  loop. So the rounds are loops that pick their weights by register index
  (`v_movrels`), and a kernel asks for the code behind a wait before it waits.
  `s_prefetch_inst_pc_rel` does that, but only with MODE.SCALAR_PREFETCH_EN set.
- **A mixer's blocks choose their roles by where they land.** When two of the 32
  down blocks shared a processor, one of them ended about 5 us late, and the
  whole launch waited for it. Now a launch's first block on each processor takes a
  down role and the others mix (`role_of`): 8 us a layer less than roles in order
  of arrival. It needs 32 processors that take at most three blocks each, so
  smaller cards keep the order of arrival.

The gate and up launch is the old one, which already reads its experts at the
memory's rate. `tools/validate_rocm_qwen4_rows.c` covers two to eight rows: 2,296
outputs, every word the same as from the launches in order.

Greedy 400-token replies on the R9700, tokens per second in total, both builds in
one GPU window, every reply the same:

| Requests | Before | Now   | Change |
| -------- | ------ | ----- | ------ |
| 5        | 409.1  | 443.4 | +8.4%  |
| 6        | 454.8  | 494.0 | +8.6%  |
| 7        | 467.7  | 539.3 | +15.3% |
| 8        | 506.9  | 583.3 | +15.1% |

At temperature 1 eight requests decode 563 in total, and 571 at 0.7 (top-p 0.95,
top-k 20). Of an eight-row pass's 14.0 ms, the gate and up launches take 30% and the
expert down launches 16%.

The mixers and input projections of three rows, a one-request cycle's, now ask
for their code early too, which takes 1.0% off such a cycle. The gain also covers a
loss: where the linker places a kernel moves its time by up to 2%, and the new
file had made these cycles 0.7% slower.

## Nine to sixteen rows in a pass (built)

Eight requests with a draft each are sixteen rows. As two launches of eight for each
step they read the trunk's weights twice. `src/shaders/cuda/qwen4_many_rows.cu` has
the launches for nine to sixteen rows at once, one kernel a role:

- **Input projections:** sixteen rows of input do not fit a block's shared memory. Two
  blocks share a set of rows, each with half of the columns, and the later one adds up.
- **Mixers:** 32 blocks norm two streams each and then have the down projection's rows
  for a part of the columns, 32 others mix.
- **Experts:** the router's table lists each expert's rows apart from the experts, since
  up to sixteen rows can use one. An expert's weights are read once for all of them.
- **The vocabulary:** one scan of the head's 2-bit copy scores up to 32 rows with RDNA4's
  int8 matrix instruction (`lmq2_pass1_t16`, `_t32`). Sixteen rows take 432 us instead
  of 599, and 24 rows of drafts 161 instead of 217. It bounds the scores a little
  differently than the narrow scans, so other candidates may go on to the exact
  scores. Those decide, and the token is the same.
- **Reading ahead:** the output projection asks for the FFN mixer's weights with
  `s_prefetch_data` while it computes: 2 to 3% a layer (`ZINC_READ_AHEAD=0` leaves it
  out). A launch of its own that read ahead for the others gained nothing.

A recurrent layer on the R9700, 36 to 44 experts used, against two launches a step:

| Rows | Two launches | One    | Change |
| ---- | ------------ | ------ | ------ |
| 9    | 494 us       | 358 us | -28%   |
| 10   | 522 us       | 365 us | -30%   |
| 12   | 568 us       | 386 us | -32%   |
| 14   | 647 us       | 416 us | -36%   |
| 16   | 775 us       | 435 us | -44%   |

`tools/validate_rocm_qwen4_many_rows.c` compares each kernel and whole layers: 2,624
outputs, every word the same. Files whose experts are not Q4_K stay at eight rows a
pass, and `ZINC_SLOT_PASS_ROWS=8` does so everywhere. On a 16 GB card that keeps a part
of the experts in system memory, the plan of their copies (`expert_cache_plan`) then
takes 128 routes, and puts the places it finds into this router's table too.

## Layers as blocks that stay in place (built)

The kernels for up to eight rows still leave the memory idle for a third of a
layer: 278 us at eight rows for weights that need 187. Most of it goes at the
hand-overs. A launch of 64 to 400 blocks comes in piece by piece, each block
reads its weights only when it has a place, and the last ones find their places
late.

`src/shaders/cuda/qwen4_resident_rows.cu` has the whole layer as launches of one
kind, for two to eight rows, a request's verify or a pass over request slots.
**Every launch has 32 blocks, one for each processor (WGP), and starts one launch
early.** Its blocks read all or the first of their weights into registers while the
launch before computes, wait for its count, compute, and end. A processor holds two
blocks, so the places that a launch frees are the ones that the launch after next
takes.

| Launch            | Threads a block | A block's share                                                                               |
| ----------------- | --------------- | --------------------------------------------------------------------------------------------- |
| Mixers            | 512             | One stream's norm, 64 low-rank rows of an eighth of the columns, 64 outputs, inject rows last |
| Input projections | 512             | 256 Q, K and V rows and 128 gate rows, 64 at a time; an alpha and a beta row                  |
| Recurrent step    | 256             | One head: its 128 x 128 state stays in registers                                              |
| The same, slots   | 512             | Two heads of one slot, whose states are in registers when the inputs come                     |
| Output projection | 512             | 64 rows                                                                                       |
| Router            | 256             | 8 experts' rows; the last block writes the expert table                                       |
| Gate and up       | 512             | 16 rows of either matrix, the shared expert's first                                           |
| Expert down       | 512             | 64 rows, the shared expert's first                                                            |

That is for up to eight rows; [nine to sixteen](#nine-to-sixteen-rows-that-stay-in-place) are below.
Four things had to be right before such a chain gained anything:

- **No processor may get two blocks of one launch.** Then another gets none, and the
  blocks of every later launch double up in the same way, up to the end of the
  command: 40 to 60 us a layer. So each block reserves 48 to 64 KB of shared
  memory, of which a processor has 128, and a block that is done stays until the
  next launch's 32 have all come (`arrive`, `leave`). The first launch of a chain
  has to start in order, on an empty card.
- **The code has to be there when the wait ends.** The instruction cache holds
  32 KB for both blocks of a processor, and a kernel here has 7 to 24 KB. The block that
  arrives pushes out what the other still has to run, and that then comes back
  line by line. Asking for it before the wait is not enough. A block now asks
  again when 24 of the 32 blocks before it are done (`go`): 10 to 15 us a layer.
  At three rows that alone turned a loss of 15 us into a gain.
- **The waiting block must not get in the way.** The two blocks of a processor
  share its path to memory, which returns loads in order. A waiting block
  therefore has one group of loads a wave on the way, not three as before.
- **Products in pairs.** An RDNA4 instruction can hold two multiply-adds if their
  factors come from different register banks. The second token's values are
  stored as y, x, w, z, so that the products of two tokens pair without moves.

A pass over slots differs only in its recurrent step (`qwen4_resident_slot_step`), since
each slot has a state of its own. Two slots make a launch of 32 blocks, so of an odd
number the last block pair stands for nobody. A block loads its two heads' states and
replays what the slot's last passes left open before the inputs come. The other steps
work on rows, whichever slots they belong to.

It needs 32 processors and every expert on the card. Smaller cards, 16 GB cards, whose
experts take turns in a cache, and an attention layer's input projections keep the kernels
above (`ZINC_QWEN4_RESIDENT=0` does so everywhere, and 8 for more than eight rows). In
front of the expert cache these ones wait for the copies instead of starting early:
one request on the RX 9070 XT got 267 tok/s with them and 299 without.

`tools/validate_rocm_qwen4_rows.c` compares each kernel and whole layers of all
forms: 5,544 outputs, every word the same as from the launches in order. A
recurrent layer there, on the R9700:

| Rows | Experts used | In order | Kernels above | Resident | Change |
| ---- | ------------ | -------- | ------------- | -------- | ------ |
| 2    | 11           | 201 us   | 158 us        | 156 us   | -2%    |
| 3    | 18           | 231 us   | 176 us        | 172 us   | -2%    |
| 4    | 23           | 250 us   | 199 us        | 187 us   | -6%    |
| 5    | 28           | 277 us   | 237 us        | 209 us   | -12%   |
| 6    | 26           | 296 us   | 250 us        | 216 us   | -14%   |
| 7    | 27           | 335 us   | 268 us        | 229 us   | -15%   |
| 8    | 29           | 409 us   | 276 us        | 230 us   | -17%   |

One greedy request on the R9700 with the block drafter, 400 tokens at a fixed
number of drafts, every reply the same:

| Drafts           | Cycle, kernels above | Cycle, resident | Tokens per second     |
| ---------------- | -------------------- | --------------- | --------------------- |
| 1                | 7.84 ms              | 7.44 ms         | 195.0 -> 205.2, +5.2% |
| 2                | 8.18 ms              | 7.96 ms         | 219.7 -> 224.1, +2.0% |
| 3                | 9.00 ms              | 8.40 ms         | 209.8 -> 225.0, +7.2% |
| 4                | 10.72 ms             | 9.56 ms         | 180.0 -> 201.6, +12%  |
| 5                | 11.46 ms             | 10.01 ms        | 171.2 -> 195.7, +14%  |
| 6                | 12.17 ms             | 10.48 ms        | 163.0 -> 189.0, +16%  |
| 7                | 12.81 ms             | 10.92 ms        | 155.0 -> 181.6, +17%  |
| Chosen per cycle | 8.47 ms (mean)       | 8.21 ms (mean)  | 223.8 -> 233.5, +4.4% |

Where drafts are often right the controller takes more of them, and the gain is
larger. Greedy replies to other prompts, tokens per second, again word for word
the same:

| Prompt                       | Kernels above | Resident | Change |
| ---------------------------- | ------------- | -------- | ------ |
| Write a class                | 409           | 454      | +11%   |
| A calculation, step by step  | 456           | 520      | +14%   |
| Explain a subject            | 385           | 418      | +9%    |
| A story                      | 219           | 228      | +4%    |
| Edit a file, two examples    | 576 and 504   | 660, 571 | +14%   |
| Explain 4,000 tokens of code | 275           | 293      | +7%    |
| Explain 30,000 tokens        | 318           | 344      | +8%    |

Several requests on a server with eight slots, 400 tokens each, greedy and at
temperature 0.7, tokens per second in total. One binary, with and without these
kernels, every reply the same:

| Requests | Greedy         | Change | Temperature 0.7 | Change |
| -------- | -------------- | ------ | --------------- | ------ |
| 1        | 219.3 -> 234.5 | +7%    | 233.2 -> 240.6  | +3%    |
| 2        | 358.8 -> 384.7 | +7%    | 352.5 -> 386.5  | +10%   |
| 3        | 407.7 -> 436.8 | +7%    | 409.4 -> 450.1  | +10%   |
| 4        | 477.2 -> 524.8 | +10%   | 482.6 -> 527.2  | +9%    |
| 5        | 524.8 -> 559.6 | +7%    | 523.3 -> 556.2  | +6%    |
| 6        | 546.5 -> 570.6 | +4%    | 545.8 -> 569.1  | +4%    |
| 8        | 616.2 -> 624.1 | +1%    | 609.3 -> 616.0  | +1%    |

A pass of eight rows takes 1.1 to 1.7 ms less. Eight requests mostly have sixteen.

### Nine to sixteen rows that stay in place

Sixteen rows need more than wider blocks. Reading takes less time than computing in
some of the steps, and a block that holds twice as much no longer fits beside another:

- **Input projections:** a block reads and converts each weight once, for all sixteen
  tokens. It has their values for one half of the columns in shared memory, then for
  the other. Its products are written out as instructions, because their speed depends
  on the registers. Two multiply-adds that the card runs as one take 1.1 clocks if the
  values they read lie in different register banks, and 2.5 to 7.5 if not. So a pair
  is two rows of weights and one token, and the next pair the same weights and another
  token. A processor's shared memory gives 128 bytes a clock to all its waves together,
  and only for values that lie side by side.
- **Recurrent step, slots:** four heads a block, 256 KB of state in registers. The
  launch is through in one round instead of two. That needs four requests: with three,
  a quarter of the processors has nothing to do, and a layer takes 17 us longer.
- **Experts:** the gate and up launch has 88 blocks and more, so it still starts in
  order, and the router ends the chain. The down launch behind it has 64 blocks, two for
  each processor, that take half of its shared memory each. With less than that they
  left holes too small for the next launch, which then came in late: 80 us a layer.
- **Output projection, mixers, router:** as for eight rows, each block for all tokens.

A recurrent layer on the R9700, eight requests, 36 to 44 experts used:

| Rows | One launch a step | Resident | Change |
| ---- | ----------------- | -------- | ------ |
| 9    | 353 us            | 330 us   | -7%    |
| 10   | 364 us            | 341 us   | -6%    |
| 12   | 393 us            | 370 us   | -6%    |
| 14   | 419 us            | 397 us   | -5%    |
| 16   | 443 us            | 418 us   | -6%    |

`tools/validate_rocm_qwen4_many_rows.c` has 1,968 outputs of these and of the kernels
above, every word the same. The server with eight slots, 400 tokens for each request,
tokens per second in total. One binary, with these kernels for up to eight rows and for
all, every reply the same:

| Requests | Greedy         | Change | Temperature 0.7 | Change |
| -------- | -------------- | ------ | --------------- | ------ |
| 2        | 383.7 -> 387.9 | +1%    | 377.4 -> 382.4  | +1%    |
| 4        | 525.4 -> 525.9 | 0%     | 536.9 -> 540.7  | +1%    |
| 5        | 556.1 -> 554.5 | 0%     | 550.2 -> 559.3  | +2%    |
| 6        | 567.8 -> 570.5 | 0%     | 572.9 -> 577.4  | +1%    |
| 7        | 585.2 -> 599.0 | +2%    | 584.2 -> 601.2  | +3%    |
| 8        | 613.9 -> 637.2 | +4%    | 602.4 -> 629.4  | +4%    |

Up to six requests mostly have passes of eight rows.

Tried and left out, because the chain got no faster: expert down blocks
that also ask for the experts further on (4, 8 or 12 of them), input projections
that ask one or two pieces ahead, blocks that hold back their loads until the
launch before is nearly done, wave priorities that let the older block go first,
and four designs of the expert down projection that were faster on their own. The
36 us that remain above the memory's own time are spread over all the hand-overs.

## A pass's attention in one launch (built)

With the layers above, a pass behind a long prompt spent most of its idle time in the
attention layers: 441 us for eight rows of one request behind 30,000 tokens, where a
recurrent layer takes 235. The attention itself was the largest part, 99 us for
`attention_split` and 14 for `attention_split_combine_gate`. Eight rows with 2,051 keys
each are 134 million multiply-adds, which the card can do in about 6 us.

`attention_split` has a block for every 16 keys of a row and K/V head, 2,064 blocks for
those eight rows. Each one starts, loads its queries, then its keys, then their values, and
writes 258 floats for each query head, which the second launch reads again. Nearly all of
its time goes to waiting for these steps one after the other.

`src/shaders/cuda/qwen4_attention_rows.cu` has two blocks for each row and K/V head, for
all of its keys. They meet once:

1. **Scores.** Each block takes every other split of 16 keys. A wave holds the queries of
   all eight heads, a lane eight of the 256 columns, and the products come in fours of
   keys. The sums over the lanes are a tree, so a lane keeps one head's sum of one key and
   no result is computed twice. The block leaves each key's weight within its split, and
   each split's greatest score and sum of weights, in memory.
2. **Values.** Then each block adds up half of the columns over all keys. The combine step
   adds the splits in four sums, over every fourth split, and four sums are what four SIMDs
   can do at once. One wave on each takes one of them, with the weights in scalar registers
   and the values of the next two splits on their way. The other twelve waves work out the
   splits' shares, the last splits and the gates, which the last step needs.

Three facts carry it. The waves of a block are spread over the four SIMDs of a processor in
turn (0, 2, 1, 3), so waves 0 to 3 never share one. The second-level cache delivers about
8.8 TB/s, thirteen times what the memory does, so rows of one request may each read the same
keys. And a barrier has two halves: the four summing waves tell the others that they are
done with the last step's memory as they start, and look for the answer after their first
split.

Every word is the one that the two launches write. `attention_split` cuts a key list at the
same places whatever its length, which this kernel does only if the last piece is the only
one that can be empty (`launch_sizes.listSplitsByKeys`). Rows with fewer than 256 keys keep
`naive_attention`, a 32-bit cache keeps the two launches, and so does everything with
`ZINC_QWEN4_ATTENTION_ROWS=0`; `N` there keeps passes of fewer than N rows on them.
`tools/validate_rocm_qwen4_attention_rows.c` compares both ways on 200 random passes, 6.7
million words, and times them on the R9700, with keys that no cache still has:

| Rows | Requests | Behind 7,000 tokens | Behind 1,000 | Behind 300  |
| ---- | -------- | ------------------- | ------------ | ----------- |
| 1    | 1        | 31 -> 23 us         | 23 -> 13 us  | 18 -> 8 us  |
| 4    | 1        | 81 -> 26 us         | 41 -> 13 us  | 20 -> 8 us  |
| 8    | 1        | 120 -> 26 us        | 65 -> 16 us  | 32 -> 8 us  |
| 8    | 8        | 135 -> 46 us        | 65 -> 16 us  | 33 -> 9 us  |
| 16   | 8        | 259 -> 76 us        | 116 -> 24 us | 51 -> 11 us |

(The first number is from an RX 9070 XT, whose blocks are the same: the R9700 ran that case
first, with its clock still low.) In the engine an attention layer behind 30,000 tokens now
takes 350 us, and 80 of what is left are the indexer's launches behind the projections. The
partial sums of the two launches took 34 MB for eight rows and 68 for sixteen; they are now
made only when a pass needs them.

Tokens per second on the R9700, 400 tokens for one request and 300 for each of several,
against the version before, every reply the same:

| Requests | Behind | Greedy         | Change | Temperature 0.7 | Change |
| -------- | ------ | -------------- | ------ | --------------- | ------ |
| 1        | 100    | 233.7 -> 236.0 | +1%    | 247.0 -> 246.1  | 0%     |
| 1        | 1,000  | 449.8 -> 463.5 | +3%    | 461.7 -> 481.6  | +4%    |
| 1        | 4,000  | 291.2 -> 305.1 | +5%    | 297.1 -> 315.7  | +6%    |
| 1        | 30,000 | 281.3 -> 290.3 | +3%    | 305.6 -> 316.0  | +3%    |
| 2        | 6,000  | 395.1 -> 411.3 | +4%    |                 |        |
| 2        | 30,000 | 388.5 -> 427.7 | +10%   |                 |        |
| 4        | 6,000  | 529.7 -> 567.0 | +7%    |                 |        |
| 8        | 1,000  | 702.2 -> 743.4 | +6%    |                 |        |
| 8        | 6,000  | 619.1 -> 688.2 | +11%   |                 |        |

Without drafts, one row a pass, it is 1%: 150.5 -> 151.7 tokens per second behind 4,000.

## Which experts stay on a 16 GB card (built)

A card that keeps a part of the experts in system memory copies each one it lacks over
the bus before the layer runs, 63 us over PCIe 4.0 x16. With eight requests at once that
was most of the time: 28 ms in a pass of sixteen rows on the RX 9070 XT.

The card used to keep the experts used last. But some experts serve many tokens and
texts, and others a single token. So every expert now has a worth, which is a token
number too, and the one worth the least leaves. A first use makes it worth that token.
Each further one moves it up to 160 tokens further, less the longer ago the others were
(`expert_worth`). An expert keeps its worth while it is off the card.

Copies a token in a replay of 55,906 recorded tokens, eight kinds of texts, with room
for 6,200 of the 10,240 experts:

| Texts at once | Used last | By worth | If the future were known |
| ------------- | --------- | -------- | ------------------------ |
| 1             | 6.2       | 5.7      | 2.1                      |
| 2             | 8.5       | 6.4      | 2.6                      |
| 4             | 10.3      | 7.1      | 3.1                      |
| 8             | 12.1      | 8.1      | 3.7                      |

An exact decayed count with a half-life of 160 tokens gives the same numbers, and sums
of several half-lives save another 3 to 6%. A prompt's chunk still replaces the experts
of the layer before it first: letting it choose among all layers copied 20% more.

48 replies at temperature 0.7 on the RX 9070 XT, tokens per second in total, every word
the same:

| Requests at once | Eight rows a pass | Sixteen  | And by worth | And the faster plan |
| ---------------- | ----------------- | -------- | ------------ | ------------------- |
| 1                | 298.5             | the same | 302.1        | 304.3               |
| 2                | 297.9             | 301.4    | 306.0        | 311.0               |
| 4                | 292.0             | 298.0    | 315.6        | 322.5               |
| 8                | 237.3             | 242.5    | 277.4        | 282.9               |

The plan of what to copy runs alone before each layer's experts. It used to search all
of the card's places once for every missing expert, 39 us for sixteen rows. Now each of
its 256 threads finds the least valuable of its 40 places, the missing experts take the
lowest of those, and the same tables are ready in 6 us.

`tools/validate_rocm_expert_cache.c` compares every table with a plain model on the CPU
after each of 1,200 random passes, and the copies byte by byte.

## Where a 16 GB card's memory goes (built)

Every expert that the card has room for is one that no pass copies. A replay of recorded
tokens says what that is worth. With eight texts at once a token copies 15.9 experts when
the card holds 5,200, 12.3 at 5,600, 9.3 at 6,000 and 7.0 at 6,400. One text alone goes
from 4.9 at 6,400 to 3.2 at 7,000.

The driver rounds every allocation up to 2 MiB. For a card with half of the model in
system memory that adds up:

- Qwen4's 444 weights that stay on the card have 2,052 MiB and took 2,497. They now
  share one allocation, as Inkling's do.
- The 40 exact BF16 copies of the routers have 1 MiB each and took 2.
- The recurrent rings of eight request slots have 173 MiB and took 240.

Two buffers were there twice or not needed there at all. The rows of a split attention
launch are the same for request slots and for a single sequence. And each slot's
checkpoint of the recurrent state, 63 MiB, is written and read once a prompt, in 2 ms. It
lies in system memory now.

48 replies at temperature 0.7 on the RX 9070 XT, every word the same as before:

| Requests at once | Experts on the card | Tokens per second |
| ---------------- | ------------------- | ----------------- |
| 1                | 6,464 → 6,688       | 304.3 → 309.6     |
| 2                | 6,432 → 6,752       | 311.0 → 323.1     |
| 4                | 6,176 → 6,624       | 322.5 → 348.4     |
| 8                | 5,760 → 6,336       | 282.9 → 325.6     |

What is left besides the experts: 740 MiB of scratch for prompt chunks of 2,048 tokens,
the output head's copy (270 MiB), the drafter (144 MiB and 20 a slot), and 88 MiB for
each conversation, because every layer's K/V cache starts with 2 MiB.

## Copies beside the experts that are there (built)

Beside the expert cache, a layer's experts used to be a row of launches: the router, the
plan of the copies, the copies of gate and up, those of down beside gate/up, and down.
Each step waited for all of the one before it. So an expert that lay on the card waited
for the copies of the others, and every hand-over left the card empty for 4 us.

For two to sixteen rows, the plan, the copies, gate/up and down now start beside the
router and wait on the card for what they read, as the mixers do:

- **The plan** waits for the router's table and sorts it: first the experts that are on
  the card, then those on their way, in the order of their copies.
- **The copies** are one launch, all gate and up slices first. It counts for each expert
  when these two are there, and when its down slice is.
- **Gate/up** takes the experts in that order. A block whose expert is on its way waits
  for that expert's count only.
- **Down** adds up in the order of the slots, so it can compute in any other. It takes
  the experts in the order of the table too, and a wave that comes to one on its way
  waits for its count.

The copies have fewer threads than before, 8 blocks of 512 instead of 32 of 256. A
processor returns the loads of all that runs there in order, so a load from system memory
holds up those behind it. A few blocks fill the bus as well as many do (28.7 GB/s from 4
blocks of 1,024 threads as from 64 of 256), but they slow only the processors they are on:
a launch that reads video memory took 1.1 times as long beside the first and 2.3 times
beside the second. One block alone is too few once other launches share its processor.

The next plan writes over the list of copies. It therefore waits until every block of the
copies has read how long the list is, and the entries themselves are read only for experts
that somebody still waits for.

The number of experts in VRAM is in the table's third word. The second one belongs to
`moe_router_topk`, which counts finished tokens in it and needs a 0 to start from. That
router runs for the last few tokens of a prompt, right after passes of the kind above.

Replies at temperature 0.7 on the RX 9070 XT, tokens per second in total, every word the
same as before. One request is the mix of 184 replies, the others are 48 replies:

| Requests at once | One launch after the other | Early | And copies in 8 blocks |
| ---------------- | -------------------------- | ----- | ---------------------- |
| 1                | 309.6                      | 324.8 | 330.7                  |
| 2                | 323.1                      | 335.4 | 342.3                  |
| 4                | 348.4                      | 360.1 | 370.2                  |
| 8                | 325.6                      |       | 342.3                  |

Prompts of several chunks copy beside their computing as well, and the smaller copy
launch helps there too: 3,632 tokens take 410 ms, where 3,726 took 486.

`tools/validate_rocm_expert_cache.c` runs half of its decode steps this way, and
`validate_rocm_qwen4_rows.c` and `validate_rocm_qwen4_many_rows.c` compare gate/up and
down beside copies with the launches in order. `ZINC_EXPERTS_EARLY=0` goes back to those.
A link below 2 GB/s does so too: a wait on the card ends after half a second, whatever it
waits for, and a pass may lack 128 experts.

## Two to six requests draft in one pass (built)

This is how the MTP block drafts for several slots. Since then the [block
drafter](#block-drafts-for-several-requests) does it where it is loaded.

A pass of several slots used to hold one token a request. More rows cost
little: a pass of two takes 7.4 ms and one of four 8.8, since both read the same
weights except for the experts. So with two to four requests, `slotDraftCycle`
has the MTP block draft the next token of each, and gives each request two rows,
its last token and the draft. On the R9700 such a cycle takes 9.3 ms for two
requests and yields 3.28 tokens, 12.0 ms for three (4.83 tokens) and 13.7 ms for
four (6.44).

Nothing about a request's reply depends on the draft. Its rows use the kernels
that a pass without drafts uses, and the second row counts only if its token is
the one that the first row produced. A sampled request draws the second row's
token after the first one's, with the same sampler and seed, and draws nothing
for a row that does not count. A wrong draft leaves little behind:

- the recurrent state is in the rings, whose next pass skips the row;
- the K/V and indexer keys are overwritten by the token that takes its place;
- only PLE's convolution history has to go back, to a copy from before the pass.

The drafts take 0.50 ms of the cycle for two requests and 0.90 for four. The MTP
block runs once over all the requests' tokens, and over the drafts that the last
cycle accepted, which it has not seen yet. Drafting for two one after the other
took 0.80 ms.

A verify of four rows takes about 0.5 ms less for one request than for two. The
difference is in the experts: two texts agree on fewer of them, so the gate and up
projections take 57 µs a layer instead of 48, and the down projection 32 instead
of 29.

Greedy replies on the R9700, all requests together, tokens per second. Every
reply is the one that the request gets alone:

| Requests | Prompt tokens | Without drafts | With drafts | Change |
| -------- | ------------- | -------------- | ----------- | ------ |
| 2        | 70            | 270            | 353         | +31%   |
| 2        | 9,000         | 250            | 352         | +41%   |
| 2        | 84,000        | 227            | 285         | +26%   |
| 3        | 70            | 364            | 401         | +10%   |
| 4        | 70            | 417            | 469         | +12%   |
| 4        | 9,000         | 392            | 481         | +23%   |
| 4        | 40,000        | 382            | 471         | +23%   |
| 5        | 70            | 441            | 488         | +11%   |
| 6        | 70            | 494            | 522         | +6%    |

At temperature 1, 70-token prompts get 341 for two requests, 398 for three and
468 for four, and at 0.7 (top-p 0.95, top-k 20) 360, 414 and 488. Three and four
requests draft only since the kernels for eight rows: with the older ones they
would have gained nothing.

Eight rows are the most in a pass, so of five requests three draft and of six two:
the oldest, because they leave sooner. Such a pass takes 14.0 ms for 6.83 tokens
with five requests and 13.8 ms for 7.27 with six. Meanwhile the requests without a
draft wait that long for each token instead of 11.3 and 12.2 ms, and catch up once
the others have left: the last of five equal replies ends after 4.5 s instead of
4.7, the last of six after 4.9 instead of 5.1. Their tokens wait for the MTP block
until a slot has 248 of them or it gets to draft. One draft beside seven requests
would bring about 2%, so seven and eight requests share passes without drafts.
`ZINC_SLOT_MTP_REQUESTS=N` drafts only while at most N requests decode, and
`ZINC_SLOT_DRAFT_PASS=0` drafts one after the other.
`tools/validate_rocm_qwen4_slots.mjs` compares the logits of every row with those
of the request on its own.

## The block drafter

The MTP block drafts one token a pass, so three drafts are three passes. A
DFlash2 drafter proposes seven tokens in one: five layers of width 2,048 run over
eight positions, the last token and seven masks, and attend to up to 2,032
positions before them. The keys and values there come from the target: the inputs
of its recurrent layers 20, 24, 28, 32 and 36, which each verify leaves behind,
are mixed into one row a position and projected once. The head is the target's
own. Then the host walks from token to token: of the 16 best candidates it takes
the one with the highest logit plus a score for how well it follows the token
before (two tables of 256 values a token), and the softmax over the 16 says how
sure that is.

`qwen4_dflash.zig` and `qwen4_dflash.cu` run it in about 0.73 ms, 41 launches:

- The weights are a 4-bit copy made from the Q8_0 file at load (150 MB), and the
  activations int8. In a simulation on recorded activations that proposes as well
  as the file's own weights: 5.1 tokens a cycle against 5.0 on code, and 5.3 on a
  math problem and 3.3 on an explanation with both. Nothing has to repeat another
  kernel's words here, since the target checks every proposal.
- Proposals are scored over the first 98,304 token ids with the head's 2-bit copy.
  With 65,536, what the MTP head uses, the explanation gets an eighth fewer tokens
  a cycle; the full vocabulary gains nothing more.
- Keys and values live in rings of 4,096 positions (21 MB). A prompt's last 2,048
  tokens go through them as well, a chunk at a time, and a prompt that repeats
  earlier text keeps what the rings have of it.
- How many of the seven to verify follows from their chances: the count with the
  most expected tokens per millisecond, given the measured time of a verify of
  that many rows. A power of 1.5 of the drafter's own chances predicts the
  accepted tokens best.

Medians on the R9700, the draft included:

| Proposals verified | Cycle, ms |
| ------------------ | --------- |
| 1                  | 7.75      |
| 2                  | 8.11      |
| 3                  | 8.92      |
| 4                  | 10.53     |
| 5                  | 11.14     |
| 6                  | 11.90     |
| 7                  | 12.58     |

An MTP cycle takes 7.45 ms with one draft, 8.11 with two and 9.5 with three.
Greedy replies of 256 tokens on the default server, tokens per second; every reply
is the one without drafts:

| Prompt                          | MTP block | Block drafter | Change |
| ------------------------------- | --------- | ------------- | ------ |
| A Python class                  | 334       | 416           | +25%   |
| A math problem                  | 326       | 461           | +41%   |
| An explanation                  | 305       | 332           | +9%    |
| A story                         | 208       | 209           | 0%     |
| An edit of a file in the prompt | 1,004     | 1,047         | +4%    |
| A larger edit                   | 490       | 510           | +4%    |

Eight essays of 600 tokens go from 236 to 231 tok/s, replies at temperature 0.7
from 234 to 230 and at temperature 1 from 230 to 223: where one or two proposals
hold, the MTP block's cheaper cycle wins. Where the block drafter drafts, the MTP
block stays in its file: its weights and the K/V of its attention layer take 1.2 GiB
of the card and, at 1,048,576 tokens, 0.8 GiB of system memory.

Where the activations are taken matters. The drafter expects what a layer's mixer
makes of the four residual streams, as SGLang gives it. With the streams' mean from
before the mixer, the simulation accepts 3.4 tokens of code a cycle instead of 5.0,
and 4.6 of an edit instead of 7.7.

A variant of the drafter fine-tuned on long contexts
([incoai](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)) has the same shapes
and works too. It was about 1% slower at 30,000 and at 200,000 tokens of context,
4% slower on the math problem and within 2% on the other short prompts.

### Block drafts for several requests

The slots share the drafter. Each has its own rings of keys and values (21 MB), and
one group of launches proposes for all requests of a pass. Those launches take eight
rows, the last token of a text and seven masks, two texts of four rows or four of two:

| Requests | Proposals for each | Draft, ms |
| -------- | ------------------ | --------- |
| 1        | 7                  | 0.73      |
| 2        | 7                  | 1.00      |
| 3        | 3                  | 0.98      |
| 4 or 5   | 3                  | 1.00      |
| 6        | 1                  | 0.73      |

These are the drafts for a pass of eight rows. With [sixteen](#nine-to-sixteen-rows-in-a-pass-built)
each of up to three requests gets seven proposals and each of four to eight three, in
0.8 ms for one request, 1.2 for three and 1.8 for eight. The shapes come from a
simulation over 15,898 recorded drafts of 44 texts with the times of the passes: seven
proposals for each of four requests would cost 4 to 5%.

A pass has one row for each request's last token. The proposals of all requests
compete for the rest: the one most likely to be right, given all before it, is taken
first, until one more row would cost more time than the tokens it is expected to
bring (`PassCount.choose` in `qwen4_draft_count.zig`, which learns the times of
drafts and passes as they run). A request whose reply copies its prompt verifies the
copy instead and needs no proposals.

Cycles of at most eight rows on the R9700, before the kernels that stay in place, eight
greedy or sampled 400-token replies on an 8-slot server, the draft included:

| Requests | Tokens, MTP block | Cycle, ms | Tokens, block drafts | Cycle, ms |
| -------- | ----------------- | --------- | -------------------- | --------- |
| 2        | 3.30              | 9.45      | 3.75                 | 11.04     |
| 3        | 4.87              | 12.05     | 5.30                 | 12.82     |
| 4        | 6.55              | 13.73     | 6.66                 | 13.89     |
| 5        | 6.89              | 13.90     | 7.22                 | 14.37     |
| 6        | 7.33              | 13.96     | 7.56                 | 14.23     |

A mix of coding, math, writing and chat tasks at temperature 0.7, 15,275 tokens at
each level, tokens per second for all requests together:

| Requests at once | MTP block | Block drafts | 16 rows, and up to 8 that stay | All that stay |
| ---------------- | --------- | ------------ | ------------------------------ | ------------- |
| 1                | 279.7     | 305.6        | 332.4                          | 332.8         |
| 2                | 347.3     | 390.1        | 437.9                          | 439.8         |
| 4                | 450.7     | 460.0        | 509.5                          | 521.3         |
| 8                | 486.6     | 484.8        | 570.1                          | 588.3         |

All replies were the same, here and in the runs above, with one to eight requests.

## Other resident shapes (not built)

These are from before the [blocks that stay in
place](#layers-as-blocks-that-stay-in-place-built), one a processor.
Resident B-row forms (2-4 rows, the verify's) were exact but slower. In a
decode trace the 4-row BF16 launch took 46.3 µs against about 24 µs for the
plain one, and the server lost 1.1% with adaptive MTP and 3.9% at three
drafts. The other shapes tried:

- three columns and rows (155 Q8_0 or 177 BF16 blocks at
  `amdgpu_waves_per_eu(12)`): faster in the validator for BF16 (21.4 against
  22.3 µs), slower in the server (+3.1% against +4.1% with MTP off);
- two rows a block: the BF16 grid is 262 blocks, more than the 256 that fit;
- 5-8 rows (slot passes; a one-slot verify has at most four rows at the
  default three drafts): the three-row BF16 grids are 193-205 blocks against
  192 resident, and the 8-row Q8_0 form spills;
- `__builtin_amdgcn_sched_barrier` between the steps after the wait, to stop
  the compiler from starting every step's loads at once, made the spills
  worse. An empty `asm volatile` with a memory clobber works.

## FFN mixer early beside an attention layer's out projection (not built)

The 10 attention layers' out projection (`dmmv_q8_0_dw`) does not count its
blocks done, so their FFN mixer launch stays in order behind it. A signalling
twin of `dmmv_q8_0_dw` would let it go early, as the attention mixer does
beside the MoE launch. That covers 10 of the 40 FFN mixers a token; the 30
recurrent layers' early FFN mixers gave 0.5% with MTP off.
