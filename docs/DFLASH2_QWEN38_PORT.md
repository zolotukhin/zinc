# DFlash2 drafter for Qwen 3.8 27B: port plan

Status: plan, CPU side only. Nothing here has run on a GPU.

Lucebox serves Qwen 3.8 27B on one R9700 with a DFlash2 drafter. Its post of
2026-08-21 reports, on ten HumanEval prompts at 256 tokens (greedy, decode
phase only): 32.3 tok/s without a drafter, 133.9 tok/s with 8-token blocks and
208.1 tok/s with 16-token blocks. ZINC decodes the same model at 62–81 tok/s
across its four suite workloads with its NextN MTP block ([ROCM_MTP_0_17.md](ROCM_MTP_0_17.md)). These are
different workloads and quants; the gap is worth checking, not a promise.

Most of the drafter already exists in ZINC as the Inkling DSpark drafter
(`src/compute/inkling_dspark.zig`, `src/shaders/cuda/inkling_dspark.cu`). This
page lists what DFlash2 computes, what can be reused, what is new, and the
target-side hooks.

Sources read for this page, all public:

- the drafter file's header (`Lucebox/Qwen3.8-27B-DFlash2-GGUF`, read with a
  range request; the weights were not downloaded);
- the reference model, `z-lab/dflash` `dflash/model.py` (MIT);
- Lucebox's engine, `Luce-Org/lucebox` at `66f7127039` (Apache-2.0):
  `server/src/draft/draft_graph.cpp`, `server/src/common/dflash/*`,
  `server/src/qwen35/qwen35_target_graph.cpp`,
  `server/scripts/convert_dflash_to_gguf.py`.

## The file

`Qwen3.8-27B-DFlash2-Q8_0.gguf`, 2,045,471,776 bytes, sha256
`bb727abc583498aa4deea8b3cd0c34c2d96553954cbff25b5f7bdd469f0f1306`. The model
card pairs it with `unsloth/Qwen3.8-27B-GGUF` `UD-IQ4_XS`; the drafter reads only
hidden states, the embedding table and the LM head, so it should pair with
ZINC's Q4_K_M as well (to be measured). z-lab publishes its own build of the
same drafter (`z-lab/Qwen3.8-27B-DFlash2-GGUF`); the two files differ.

Metadata (`general.architecture = qwen35-dflash-draft`; keys below drop that
prefix):

| Key | Value |
| --- | --- |
| `embedding_length` | 5120 (must equal the target's) |
| `block_count` | 5 |
| `feed_forward_length` | 17408 |
| `attention.head_count` / `head_count_kv` | 32 / 8 |
| `attention.key_length` / `value_length` | 128 / 128 |
| `vocab_size` | 248320 (must equal the target's) |
| `attention.layer_norm_rms_epsilon` | 1e-6 |
| `rope.freq_base` | 1e7 (no scaling keys) |
| `context_length` | 262144 |
| `dflash.n_target_layers` | 5 |
| `dflash.target_layer_ids` | [5, 19, 33, 47, 61] |
| `dflash.block_size` | 8 |
| `dflash.mask_token_id` | 248070 |
| `dflash.dflash2.conv_kernel_size` / `conv_group_size` | 2 / 16 |
| `dflash.dflash2.selector_rank` / `selector_top_k` | 256 / 16 |

No sliding-window keys, so every layer is full and non-causal.

Tensors (81; GGUF dims, first dim = input width):

| Tensor | Type | Dims |
| --- | --- | --- |
| `dflash.fc.weight` | Q8_0 | 25600, 5120 |
| `dflash.hidden_norm.weight` | F32 | 5120 |
| `dflash.selector.hproj.weight` | Q8_0 | 5120, 256 |
| `dflash.selector.pred_cb` | Q8_0 | 256, 248320 |
| `dflash.selector.succ_cb` | Q8_0 | 256, 248320 |
| `output_norm.weight` | F32 | 5120 |
| `blk.N.attn_norm.weight`, `ffn_norm.weight` | F32 | 5120 |
| `blk.N.attn_q.weight` | Q8_0 | 5120, 4096 |
| `blk.N.attn_k.weight`, `attn_v.weight` | Q8_0 | 5120, 1024 |
| `blk.N.attn_q_norm.weight`, `attn_k_norm.weight` | F32 | 128 |
| `blk.N.attn_output.weight` | Q8_0 | 4096, 5120 |
| `blk.N.ffn_gate.weight`, `ffn_up.weight` | Q8_0 | 5120, 17408 |
| `blk.N.ffn_down.weight` | Q8_0 | 17408, 5120 |
| `blk.N.attn_conv.base`, `ffn_conv.base` | F32 | 5120, 2, 2 |
| `blk.N.attn_conv.proj.weight`, `ffn_conv.proj.weight` | Q8_0 | 5120, 1280 |

There is no token embedding and no LM head: the drafter uses the target's
`token_embd.weight` and `output.weight`.

## What it computes

Notation: `H = 5120`, block `B` rows (8 as trained; Lucebox also runs 16),
`G = H / 16 = 320` conv groups, `K = 2` conv taps. `rms(x, w)` is RMSNorm with
eps 1e-6 times `w`.

**Features.** During every target forward (prompt and verify), copy the
residual stream at the end of decoder layers 5, 19, 33, 47 and 61 (after the
FFN's residual add, 0-based layer index) for every row. For a committed
position `p` the feature row is the concatenation, in that order:
`f[p] = [h5[p], h19[p], h33[p], h47[p], h61[p]]`, 25600 values. In the
reference this is `hidden_states[id + 1]`, the output of layer `id`.

**Context K/V, once per committed position.** For each drafter layer `l`:

```text
c[p]      = rms(fc · f[p], hidden_norm)            shared by all layers
K_ctx[l,p] = rope(rms_head(wk_l · c[p], k_norm_l), p)
V_ctx[l,p] = wv_l · c[p]
```

`rms_head` normalizes each 128-wide head. RoPE is NEOX-style (pairs `i` and
`i + 64`), theta 1e7, at the absolute position `p`. Context rows get no
`attn_norm`. These rows only depend on `f[p]`, so they are computed once when
`p` is committed and kept in a per-layer cache.

**Block forward, once per cycle.** The block covers positions `s .. s+B-1`,
where `s` is the position of the seed (the last committed token, not yet run
through the target). Inputs: `x[0] = E[seed]`, `x[i] = E[248070]` for
`i ≥ 1`, with `E` the target's embedding rows (no scale).

```text
for each layer l:
    n  = rms(x, attn_norm_l)
    d  = attn_conv.proj_l · n                         [B, 2*K*G]
    n  = conv(n, base = attn_conv.base_l[0], dyn = d[0])
    q  = rope(rms_head(wq_l · n, q_norm_l), s + i)
    kb = rope(rms_head(wk_l · n, k_norm_l), s + i);  vb = wv_l · n
    a  = attention(q; keys K_ctx[l, window] ++ kb; values V_ctx[l, window] ++ vb)
    x += conv(wo_l · a, base = attn_conv.base_l[1], dyn = d[1])
    n  = rms(x, ffn_norm_l)
    d  = ffn_conv.proj_l · n
    n  = conv(n, base = ffn_conv.base_l[0], dyn = d[0])
    x += conv(down_l · (silu(gate_l · n) * (up_l · n)), base = ffn_conv.base_l[1], dyn = d[1])
y = rms(x, output_norm)
```

Attention has no mask: every block row sees every context key in the window
and every block row, including later ones. Scale `1/sqrt(128)`, 32 query heads
over 8 K/V heads. The reference attends to the whole context; Lucebox keeps
the last 4096 positions (`draft_ctx_max`, a ring indexed by `p % cap`). The
window changes drafts, never output.

**The grouped dynamic convolution** runs along the block's rows only (never
over context), with two taps. For output row `i`, element `h` in group
`g = h / 16`, step `t ∈ {0, 1}` (prepare, finish):

```text
conv(x)[i][h] = Σ_{k=0..1, i-k ≥ 0} (base[t][k][h] + dyn[i][(t*K + k)*G + g]) * x[i-k][h]
```

`base` is stored as GGUF dims `[5120, 2, 2]`: element `(t, k, h)` is at
`(t*K + k)*5120 + h`. `dyn[i]` is the projection of the prepare step's input
row `i` (the normalized `n`), used for both steps. Row 0 has no predecessor.

**Candidates and the selector.** For block rows `i = 1 .. B-1`:

```text
logits_i = output · y[i]                          target LM head, no target norm
cand_i   = the 16 largest logits_i (values u_i[j], ids c_i[j])
r_i      = hproj · y[i]                           256 values
prev     = seed
for i = 1 .. B-1:
    j*   = argmax_j  u_i[j] + Σ_r pred_cb[prev][r] * r_i[r] * succ_cb[c_i[j]][r]
    draft[i] = c_i[j*];  prev = draft[i]
```

`pred_cb[t]` and `succ_cb[t]` are row `t` of the codebooks (256 Q8_0 values).
The reference scores with raw logits; Lucebox uses log-softmax values. The
argmax at one row is the same either way, since the two differ by a constant
per row. Greedy only: sampling would need the selector's distribution in the
acceptance test.

**One cycle.**

1. Run the block forward from `seed` at position `s`; select `B-1` drafts.
2. Verify `[seed, draft[1..B-1]]` at positions `s .. s+B-1` in one target
   batch, capturing features.
3. Accept the longest prefix where `draft[i+1] == argmax(target row i)`;
   `committed = accepted + 1` rows (seed included). Roll the target back to
   `s + committed`.
4. Fold the `committed` verified rows' features into the context cache at
   positions `s .. s+committed-1`.
5. The next seed is the target's argmax at row `accepted`.

After a prompt, fold in every prompt row (or the last 4096) and seed with the
prompt's argmax.

## Mapping onto ZINC

`inkling_dspark.zig` already has this shape: capture at target taps, `inject`
(fold context rows into a ring K/V cache) and `propose` (block forward plus
draft head). Reusable kernels, as they are:

| Need | DSpark kernel | Note |
| --- | --- | --- |
| feature copy at a tap | `dspark_capture` | needs a row stride: fc wants rows laid out `[row][tap][H]`, the kernel writes `[tap][row][H]` |
| Q8_0 GEMM, 1–16 rows | `inkling_quantize` + `dspark_q8_wmma` | fc (25600→5120), q/k/v/o, gate/up/down, conv proj, hproj |
| RMSNorm with weight | `inkling_norm` | width 5120 |
| per-head norm + NEOX RoPE | `dspark_qk_rope` | frequency table for theta 1e7 instead of 1e6 |
| K/V ring store | `dspark_store_kv` | f16, `p % capacity` |
| block attention | `dspark_attention` + `_merge` | already non-causal within the block, windowed by `first`; GQA 32/8, head 128 |
| residual add, SwiGLU | `dspark_add`, `dspark_swiglu` | |
| LM head, 2–8 rows | `dmmv_q6k_btok2..8` | if Qwen 3.8's `output.weight` is Q6_K; 16-row blocks need more |

New:

1. **Dynamic conv kernel**: one elementwise pass over `[rows, H]` reading
   `base` (F32) and `dyn` (F32 `[rows, 1280]`). Four calls per layer.
2. **Block embed**: plain target embedding rows for `[seed, mask × (B-1)]`.
   `dspark_embed` adds Inkling's embed norm and learned mask rows, which
   DFlash2 does not have.
3. **Per-row top-16** over 248320 logits (DSpark only needs the argmax).
4. **Selector**: gather `1 + 16(B-1)` predecessor and `16(B-1)` successor
   rows (Q8_0, 256 wide), then the chain above. It is tiny (7 × 16 × 256
   multiply-adds at B = 8); one single-block kernel, or the host.
5. **Loader**: `src/model/dflash2_draft.zig` checks the metadata and tensor
   table above against the target before upload: width and vocabulary equal
   the model's, every captured layer exists and is read once, the mask id is
   in the vocabulary, the conv groups divide the width, no sliding window or
   scaled RoPE, and every tensor has its name, type, shape and full payload
   in the file. A refusal says why in a `Diagnostic`.

The selector and conv math is new to ZINC, so kernels should be checked
against a CPU reference first. `src/compute/dflash2_ref.zig` is that
reference, in f32: context folding, the block forward, the dynamic
convolution, top-k and the selector. Its test compares it with vectors from
`scripts/dflash2_vectors.py`, a separate pure-Python implementation of the
reference model at tiny sizes (three cases: two cycles and a windowed
context). The test fails on each of these mistakes: causal block attention,
the conv's dynamic term taken from the source row, a selector without its
codebook term, adjacent RoPE pairs, and context rows normalized with
`attn_norm`.

Target side (`forward_cuda.zig`, Qwen 3.8 path):

- Call the capture after `ffnBlockBatched(L, ...)` for `L` in the five taps,
  in `prefillBatched` and in `mtpTargetBatchEmbedded`.
- Verify width: 8-row blocks give 8-row verifies. The fused DeltaNet verify
  (`ssm_fused_max_tok = 8`) and the 7 recorded state rows
  (`spec_history_rows`) cover exactly that. The Qwen 3.8 paired fast paths
  stop at 4 rows (`mtp_qwen3_max_verify`); rows 5–8 take the multi-row GEMV
  path (`T <= 27`). 16-row blocks need 15 state rows and a 16-token fused
  DeltaNet pass, or the snapshot-and-replay path Qwen4's prompt lookup uses
  for long verifies.
- Greedy output must stay identical to plain decode. Lucebox reports
  byte-identical output at widths 8, 12 and 16 on its served file, and one
  divergence in ten on another quant, from batched versus single-row
  arithmetic.

Memory on the R9700, besides the 17.1 GB Q4_K_M target:

| Part | Size |
| --- | --- |
| drafter weights | 2.0 GB |
| context K/V, f16, 5 layers, 4096-position window | 84 MB |
| features for one 8-row verify, f32 | 0.8 MB (prompt chunks: 0.1 MB per row) |
| extra DeltaNet state rows for 16-row blocks | 8 more rows of `ssm_state_len` per recurrent layer |

## Rough cost per cycle

Reads per cycle at 8-row blocks: about 1.9 GB of drafter weights (the two
135 MB codebooks are only gathered), plus the LM head for 7 rows, plus one target
verify. Lucebox measures 133.9 tok/s at this width on the R9700; at 16-row
blocks the drafter's weight reads barely grow, which is why its 16-row result
is 208 tok/s on code. ZINC's numbers will depend on its 8-row verify cost.

## Decisions and open questions

- Attach: opt-in through an environment path, as DSpark does. It does not
  replace NextN MTP unless it beats it in a matched R9700 run (same GGUF, the
  suite prompts, server-path numbers).
- In `qwen38-27b-q4k-m`, `output.weight` is Q6_K `[5120, 248320]` (so the
  `dmmv_q6k_btok` kernels fit the LM head) and `token_embd.weight` is Q4_K.
- Open: whether Qwen 3.8 verifies at 5–8 rows on the multi-row GEMV path are
  bit-identical to plain decode. Not assumed; an MTP on/off greedy comparison
  will tell. Verify rows that straddle decode's naive/split attention
  boundary at 256 keys (`verifyRowsAttention`) already differ from decode on
  Qwen4, and the same code serves Qwen 3.8.
