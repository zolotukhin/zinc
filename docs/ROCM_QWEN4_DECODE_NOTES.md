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
