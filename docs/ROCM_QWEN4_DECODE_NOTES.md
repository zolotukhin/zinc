# Qwen4 T=1 decode on ROCm: measured and not built

These are ideas for Qwen4 35B-A3B single-token decode on gfx1201 (R9700) that
were measured or designed and then set aside, so they are not redone. Times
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
`AMD_DIRECT_DISPATCH`. Fewer launches is the only lever found.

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
