# Q8 KV cache for Qwen4 on ROCm: design note

Status: a plan, written from the source at `b7e3fa36` without a GPU. Nothing
here has run on the R9700. The memory figures are arithmetic checked against
the measurements in [ROCm](ROCM.md#qwen4-35b-a3b); every speed or quality
effect below is a prediction to measure.

## Why

Qwen4 35B-A3B runs only on the F32 KV cache once a context passes 2,051
tokens, because QSA sparse attention reads F32 (`forward_cuda.zig:2234`). The
default is 65,536 tokens. 131,072 fits at a 31.6 GiB peak and prefills 15–17%
slower, because the larger cache leaves less room for cached F16 weights.
262,144 does not fit. The model's configuration allows 1,048,576 positions.

The opt-in Q8 cache that Qwen 3.8 27B uses ([native context](ROCM_NATIVE_CONTEXT.md))
stores 32 values and one F32 scale in 36 bytes, 28% of F32. Lucebox reports
that its LuceQwen4-35B-Fast UD-Q4_K_XL build fits one 32 GB R9700 with a 256K
Q8_0 KV cache ([post](https://www.lucebox.com/blog/luceqwen4-fast)). That
build downloads as 36.2 GB against Swift's 35.2 GB, with the same 11.5 GB
n-gram table, so the extra gigabyte sits in GPU weights. Swift already peaks
at 31.6 GiB at 64K with F32, so a Q8 cache may also decide whether such
fine-tunes keep the 64K default.

## Memory

Qwen4 has 40 layers: 10 full-attention layers, one in every four, and 30 Gated
DeltaNet layers. Add the MTP block's attention layer: 11 caches of 2 KV heads
× 256 dimensions, `kv_dim` = 512. QSA keeps its own F16 indexer keys, 128 per
token per QSA layer, plus one pooled key per four tokens. The table counts the
10 full-attention layers as QSA layers; the MTP layer adds 320 bytes more if
the GGUF also gives it a compress ratio.

| Per token                          |      F32 |       Q8 |
| ---------------------------------- | -------: | -------: |
| K and V, 11 layers                 | 45,056 B | 12,672 B |
| QSA indexer keys, raw and pooled   |  3,200 B |  3,200 B |
| F16 staging of one layer (prefill) |  2,048 B |  2,048 B |

The first two rows predict 2.95 GiB per 65,536 tokens. The measured hold after
loading went from 25.5 GiB at 64K to 28.5 GiB at 128K, 3.0 GiB, so about
22.5 GiB does not depend on context.

| Context | F32 KV + indexer | Q8 KV + indexer |         Held after load, F32 | Held after load, Q8 |
| ------: | ---------------: | --------------: | ---------------------------: | ------------------: |
|  65,536 |         2.95 GiB |        0.97 GiB |           25.5 GiB, measured |      about 23.5 GiB |
| 131,072 |         5.89 GiB |        1.94 GiB |           28.5 GiB, measured |      about 24.5 GiB |
| 262,144 |        11.78 GiB |        3.88 GiB | about 34.3 GiB: does not fit |      about 26.4 GiB |

The staging row, prefill scratch and the F16 weight cache (up to 8 GiB,
`ZINC_PRE_DEQUANT_MB`) come on top. At 256K with Q8, about 5 GiB of the
R9700's 31.9 GiB would remain for them, more than the 3.4 GiB F32 leaves at
128K today. Expected: 256K fits, and at 64K and 128K prefill gets back the
room for cached weights that F32 takes.

Past 2,051 tokens, a QSA layer attends to at most 2,051 keys: 84 MB per
token over 10 layers in F32 and 24 MB in Q8, against 0.54 GB for the LM head
alone. If the MTP layer has no compress ratio in the GGUF
(`attention.compress_ratios` at its index), it attends to every key instead:
1.07 GB per draft step at 256K in F32, 0.30 GB in Q8. Plain decode should move
by a few percent at most, in either direction, since Q8 reads add a
dequantize. Long-context MTP drafting could gain more, if that layer is dense.

## What reads the F32 cache today

Each path, the F32-only piece, and the change. Line numbers are at `b7e3fa36`.

1. **Load check.** `forward_cuda.zig:2234` refuses QSA without F32 KV and
   hipBLAS. Allow `q8`; still require hipBLAS for the masked fallback.
2. **Decode past 2,051 tokens.** QSA decode runs `attention_split_list`
   (`forward_cuda.zig:7045`; the `zinc_attention_split` template at
   `kernels.cu:3255` loads K as `float4` and V as `float`).
   `naive_attention_list` (`:7052`) runs only when the split buffer is absent,
   and that buffer is allocated for F32 only (`:2250`). Template the split
   kernel on the cache type, reading K and V by Q8 block. Add
   `attention_split_q8` and `attention_split_list_q8`; the combine kernel reads
   F32 partials and stays as is. Allocate the split buffer for Q8 too. Create
   `pipes.attention_split` and `pipes.attention_split_list` from the Q8
   entries when the cache is Q8, as `attention_tiled` already does
   (`:1691`): the plain split also runs below 2,051 tokens once a context
   passes 256 keys, and would otherwise read Q8 blocks as floats. No Q8
   `naive_attention_list` is needed, since QSA decode takes the split path
   whenever the buffer exists.
3. **Prefill past 2,051 tokens, 16 or more tokens (block-sparse).**
   `sparseAttention` is gated on F32 (`:4414`) and its staging kernel
   `qwen4_qsa_stage_kv` (`kernels.cu:16109`) converts F32 to F16. Add
   `qwen4_qsa_stage_kv_q8`, which writes the same F16 layouts from Q8 blocks,
   and drop the gate. `qwen4_qsa_attention` already reads only the F16
   staging and does not change. Staging then reads 1.125 bytes per value
   instead of 4.
4. **Prefill or verify past 2,051 tokens, under 16 tokens, or without sparse
   scratch.** `f32BlasAttention(qsa = true)` expands each 1,024-key tile with
   `f32_attention_prepare_kv_f16`, which reads F32. Add a Q8 prepare kernel
   that writes the same F16 layout, one copy per KV head. The GEMMs and
   `q8_attention_softmax_f16_qsa` (`kernels.cu:14759`), which applies the QSA
   mask, do not change.
5. **Prefill without QSA, 256 or more tokens.** For a Q8 cache the dispatch
   picks `q8BlasAttention` first (`:4424`). It expands K and V once per query
   head and has no QSA mask. Qwen4 has 8 query heads per KV head, so route its
   Q8 cache through `f32BlasAttention` with the Q8 prepare from item 4, which
   expands each tile once per KV head. Qwen 3.8 keeps its current path.
6. **Short prefill.** The Q8 causal kernels for 256-wide heads exist
   (`attention_causal_q8_prefill32` and the others) and need nothing.
7. **MTP verify rows.** `verifyRowsAttention` returns false unless the cache is
   F32 (`:7949`), and it is skipped under QSA in either format. Below 2,051
   tokens, enable it for Q8 where it uses the split kernel (256 keys or more);
   under 256 keys it uses `naive_attention`, which has no Q8 version, so those
   verifies stay batched. Past 2,051 tokens nothing changes: verify runs the
   sparse or BLAS path in both formats, not decode's kernel.
8. **Fused attention front ends.** Decode (`:2031`) and MTP verify (`:4372`)
   fuse the F32 KV write and stay off for Q8. That costs a few launches per
   attention layer, about 70 µs per token over 11 layers at 3.3 µs each,
   under 1% of an 8 ms step. A Q8 version can follow if measured worth it.
9. **Slot prefill SSM reduction.** Q8 keeps the prefill reduction shared with
   the MTP path (`:4293`), the fix that made Qwen 3.8's Q8 slot prefill agree
   with MTP. Qwen4's fused SSM step has not been checked under it; the MTP
   test below covers it.

Unchanged: the Q8 KV writes (`kv_cache_write_q8`, `kernels.cu:3002`, and its
batched form) are already chosen when pipelines are created. The prompt
checkpoint copies recurrent, PLE and MTP state but not KV
(`copyPromptState`). Slot aliases size rows with `kv_format.bytes`. Q8 serves
one slot, and so does Qwen4.

## Precision

Q8 rounds every 32 values of K and V to 8 bits with one scale. Qwen4's F32
path already rounds K and V to F16 for both prefill attention paths; decode
reads F32. QSA chooses blocks from its own F16 indexer keys, computed from the
layer input rather than from K. The first QSA layer therefore selects the same
blocks in both formats. Later layers see slightly different inputs and can
flip a near tie, as two of 20 dumps did in the reference comparison at
`ZINC_QWEN4_QSA_TOP_K=16`.

## Validation on the R9700

1. **Kernels.** Extend the Q8 validator described in
   [native context](ROCM_NATIVE_CONTEXT.md#precision-is-an-explicit-choice) to
   the Q8 split and split-list kernels, the Q8 staging kernel and the Q8
   prepare kernel, with the same `0.0003 * (1 + abs(reference))` bound over
   reconstructed values. Compare the sparse WMMA path against itself on
   F32-staged and Q8-staged copies of the same reconstructed values.
2. **Selection.** With `ZINC_QWEN4_QSA_TOP_K=16`, dump selected blocks in both
   formats. The first QSA layer must match exactly.
3. **Quality.** KL divergence from F32 with the BOS-aware `kl_eval` (PR #194)
   at 4K, 32K and 128K contexts.
4. **Recall and generation.** The 126,931-token passphrase prompt, then one
   near 250K tokens, then 5,000 generated tokens after a prompt of about
   250K tokens.
5. **MTP.** Greedy output with MTP on and off must match byte for byte within
   Q8 on the suite prompts. Report prompts under and over 2,051 tokens
   separately, since past 2,051 verify and decode run different kernels in
   both formats.
6. **Memory and speed.** Peak VRAM, prefill and decode at 4K, 64K and 128K
   for F32 and Q8, and at 256K for Q8.

## Order of work

1. Kernels and plumbing behind `ZINC_KV_CACHE=q8` for Qwen4, with F32 still
   the default. This can be written without a GPU but builds and runs only on
   the GPU host.
2. Steps 1 and 2 of the validation, then memory and speed, then quality,
   recall and MTP.
3. Opt-in only. The managed default stays F32 at 65,536 tokens unless the
   measurements argue otherwise. ROCm and native-context docs record what was
   measured.

## Open questions

- Should `qwen4_qsa_attention` read Q8 blocks directly? That drops the staging
  pass and its 0.5 GiB at 256K, at the cost of a second kernel variant.
- Does Q8 change which near-tied tokens win often enough to show in the
  coding suite, beyond KL? Only the measurements above can say.
