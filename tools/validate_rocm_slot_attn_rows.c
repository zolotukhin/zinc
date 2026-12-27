// Run only on a GPU test host. No model is loaded.
// git show origin/main:src/shaders/cuda/kernels.cu > /tmp/zinc-rows-reference.cu
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_slot_attn_rows.c
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-slot-attn-rows
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-slot-attn-rows /tmp/zinc-rows-reference.cu
//
// Qwen4's slot rows: the indexer, split attention and PLE convolution of the
// rows of one multi-slot decode pass in one launch per step, against each
// row's own launches as decode records them.
//
// Three sides run the same inputs. The reference source's kernels run once
// per row, on views of that row and its slot, in table order, as decode's
// one-row path: qwen4_qsa_store_keys, qwen4_qsa_pool (when the key completes a
// block), qwen4_qsa_q, qwen4_qsa_score, qwen4_qsa_select, then
// attention_split_list (or _q8kv) and attention_split_combine. This tree's
// kernels of the same names run the same way, since this tree moves their
// bodies into helpers. And this tree's _rows kernels run once for the
// table. Every word of the indexer queries, both slots' raw and pooled key
// caches (a region after the last slot included), the scores, masks, key
// lists, split partials and attention output must match; rows the table
// does not name must keep their initial words. The PLE convolution's output
// and every slot's history are compared the same way.
//
// Tables mix positions: the first selecting position (2,051 with Qwen4's
// 512 top blocks of 4 keys) and those after it, keys that complete a pooled
// block and those that do not, the end of a slot, and a row just below the
// split-selection threshold (16,383 blocks); they name rows out of order,
// and some name only part of the pass, as when its other rows (below the
// indexer's budget, or past the split threshold) run alone. Both caches (F32
// and Q8), 1, 2 and 4 indexer heads, sinks on and off. Then it times both
// paths for 8 rows at Qwen4's shape.
//
// Rows that attend to every key (before the indexer selects, or a layer
// without it): decode's attention once per row over pos + 1 keys from the
// reference source, attention_split (or _q8kv) and attention_split_combine
// split as decode splits them (min(256, ceil(keys / 16)) ways) from 256 keys,
// naive_attention (or _q8kv) below, against this tree's
// attention_split_dense_rows (or _q8kv_rows) with
// attention_split_combine_dense_rows, and naive_attention_rows (or
// _q8kv_rows), once each for the table. Every attention output word, and
// each split row's partials of every split it uses, must match; rows the
// table does not name keep their initial words. Tables mix split counts (256
// keys, the least that splits, up to the 256-way cap) with naive rows and
// name rows out of order.
//
// The raw keys' ring (Qsa.ring): slots that keep only their last `ring` raw
// keys, over more than two wraps, against the reference kernels on slots that
// keep every key: this tree's _rows kernels a decode pass at a time, and its
// one-slot kernels over prefill passes that straddle the wrap.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { unsigned dim, base, T, g0, kpool, rope_half; float eps; unsigned ring, shift; } KeyPush;
typedef struct { unsigned dim, base, rope_half; float eps; } QPush;
typedef struct { unsigned t0, base, heads, stride, kpool, n_top; float scale; } ScorePush;
typedef struct { unsigned t0, base, kpool, n_top, stride, words, with_list, list_stride; } SelectPush;
typedef struct {
    unsigned head_dim, n_heads, n_kv_heads, seq_len, attn_scale_bits, sink_offset, chunk, splits;
    unsigned row_block_keys, row_max_splits, row0, list_stride;
} SplitPush;
enum { ROWS_MAX = 16 };
typedef struct { unsigned n, row[ROWS_MAX], slot[ROWS_MAX], pos[ROWS_MAX], shift[ROWS_MAX]; } Rows;
typedef struct { KeyPush key; QPush q; ScorePush score; SelectPush sel; unsigned raw_stride, pooled_stride; Rows t; } QsaRowsPush;
typedef struct { SplitPush a; unsigned kv_stride; Rows t; } SplitRowsPush;
typedef struct { unsigned head_dim, n_heads, n_kv_heads, seq_len, attn_scale_bits, sink_offset; } AttnPush;
typedef struct { AttnPush a; unsigned kv_stride; Rows t; } AttnRowsPush;
typedef struct { unsigned n, hc, T, kern, dil; float eps; unsigned w_f16; } PlePush;
typedef struct { PlePush pc; unsigned state_stride; Rows t; } PleRowsPush;

// Qwen4's indexer and attention.
enum { DIM = 128, KPOOL = 4, ROPE_HALF = 32, HD = 256, NH = 16, NKV = 2, KVD = NKV * HD, Q8_BLOCK = 36 };
static const float EPS = 1e-6f;
static const unsigned SPLIT_BLOCK_KEYS = 16, MAX_SPLITS = 256, MIN_SPLIT_KEYS = 256;

static void fail(const char *what) {
    fprintf(stderr, "FAIL: %s (%s)\n", what, cuda_last_error());
    exit(1);
}
static char *source(const char *name) {
    FILE *f = fopen(name, "rb");
    if (!f || fseek(f, 0, SEEK_END)) fail("open source");
    long n = ftell(f);
    if (n < 0 || fseek(f, 0, SEEK_SET)) fail("source size");
    char *s = malloc((size_t)n + 1);
    if (!s || fread(s, 1, (size_t)n, f) != (size_t)n) fail("read source");
    fclose(f); s[n] = 0; return s;
}
static void *host(size_t bytes) {
    void *p = malloc(bytes ? bytes : 1);
    if (!p) fail("host allocation");
    return p;
}
static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 32);
}
static float normal(void) {
    float u = ((float)rnd() + 1.0f) / 4294967296.0f, v = (float)rnd() / 4294967296.0f;
    return sqrtf(-2.0f * logf(u)) * cosf(6.2831853f * v);
}
static void fill_f32(float *x, size_t n, float scale) { for (size_t i = 0; i < n; i++) x[i] = scale * normal(); }
// Finite F16 values of either sign, magnitudes 2^-6 to 2^1.
static void fill_f16(uint16_t *x, size_t n) {
    for (size_t i = 0; i < n; i++) x[i] = (uint16_t)(((rnd() & 1u) << 15) | ((9u + rnd() % 8u) << 10) | (rnd() & 0x3ffu));
}
static void fill_q8(unsigned char *x, size_t blocks) {
    for (size_t b = 0; b < blocks; b++) {
        const float scale = 0.002f + 0.02f * (float)rnd() / 4294967296.0f;
        memcpy(x + b * Q8_BLOCK, &scale, 4);
        for (unsigned i = 0; i < 32; i++) x[b * Q8_BLOCK + 4 + i] = (unsigned char)(rnd() & 0xffu);
    }
}
static void fill_guard(void *x, size_t bytes) { memset(x, 0xa5, bytes); }

typedef struct {
    CudaCtx *ctx;
    CudaPipe *store, *pool, *q, *score, *select, *split, *split_q8, *combine, *ple, *dense, *dense_q8, *naive, *naive_q8;
    CudaPipe *r_store, *r_pool, *r_q, *r_score, *r_select, *r_split, *r_split_q8, *r_combine, *r_ple;
    CudaPipe *r_dense, *r_dense_q8, *r_dense_combine, *r_naive, *r_naive_q8;
} Side;

static CudaPipe *pipe(CudaCtx *ctx, const char *src, const char *name) {
    CudaPipe *p = cuda_create_pipeline(ctx, src, name, NULL, 0);
    if (!p) { fprintf(stderr, "compile %s\n", name); fail("compile"); }
    return p;
}
static Side side(const char *src, int rows) {
    Side s;
    memset(&s, 0, sizeof s);
    s.ctx = cuda_init(0);
    if (!s.ctx) fail("GPU init");
    s.store = pipe(s.ctx, src, "qwen4_qsa_store_keys");
    s.pool = pipe(s.ctx, src, "qwen4_qsa_pool");
    s.q = pipe(s.ctx, src, "qwen4_qsa_q");
    s.score = pipe(s.ctx, src, "qwen4_qsa_score");
    s.select = pipe(s.ctx, src, "qwen4_qsa_select");
    s.split = pipe(s.ctx, src, "attention_split_list");
    s.split_q8 = pipe(s.ctx, src, "attention_split_list_q8kv");
    s.combine = pipe(s.ctx, src, "attention_split_combine");
    s.ple = pipe(s.ctx, src, "qwen4_ple_conv");
    s.dense = pipe(s.ctx, src, "attention_split");
    s.dense_q8 = pipe(s.ctx, src, "attention_split_q8kv");
    s.naive = pipe(s.ctx, src, "naive_attention");
    s.naive_q8 = pipe(s.ctx, src, "naive_attention_q8kv");
    if (rows) {
        s.r_naive = pipe(s.ctx, src, "naive_attention_rows");
        s.r_naive_q8 = pipe(s.ctx, src, "naive_attention_q8kv_rows");
        s.r_dense = pipe(s.ctx, src, "attention_split_dense_rows");
        s.r_dense_q8 = pipe(s.ctx, src, "attention_split_dense_q8kv_rows");
        s.r_dense_combine = pipe(s.ctx, src, "attention_split_combine_dense_rows");
        s.r_store = pipe(s.ctx, src, "qwen4_qsa_store_keys_rows");
        s.r_pool = pipe(s.ctx, src, "qwen4_qsa_pool_rows");
        s.r_q = pipe(s.ctx, src, "qwen4_qsa_q_rows");
        s.r_score = pipe(s.ctx, src, "qwen4_qsa_score_rows");
        s.r_select = pipe(s.ctx, src, "qwen4_qsa_select_rows");
        s.r_split = pipe(s.ctx, src, "attention_split_list_rows");
        s.r_split_q8 = pipe(s.ctx, src, "attention_split_list_q8kv_rows");
        s.r_combine = pipe(s.ctx, src, "attention_split_combine_rows");
        s.r_ple = pipe(s.ctx, src, "qwen4_ple_conv_rows");
    }
    return s;
}

// One case's shape.
typedef struct {
    unsigned heads, n_top, slot_ctx, slots, B, q8, sink;
} Cfg;
static unsigned max_blocks(const Cfg *c) { return c->slot_ctx / KPOOL; }
static unsigned words(const Cfg *c) { return (max_blocks(c) + 31) / 32; }
static unsigned max_keys(const Cfg *c) { return c->n_top * KPOOL + KPOOL - 1; }
static unsigned list_stride(const Cfg *c) { return 1 + max_keys(c); }
static unsigned splits(const Cfg *c) {
    const unsigned s = (max_keys(c) + SPLIT_BLOCK_KEYS - 1) / SPLIT_BLOCK_KEYS;
    return s < MAX_SPLITS ? s : MAX_SPLITS;
}
static size_t kv_slot_bytes(const Cfg *c) {
    return c->q8 ? (size_t)c->slot_ctx * (KVD / 32) * Q8_BLOCK : (size_t)c->slot_ctx * KVD * 4;
}

// The buffers one side runs on; the host copies of every compared buffer.
enum { B_QIDX, B_KIDX, B_QA, B_RAW, B_POOLED, B_SCORES, B_MASK, B_LIST, B_PART, B_OUT, B_K, B_V, B_KW, B_QW, B_FREQ, B_SINKS, NBUF };
static const char *const g_names[NBUF] = {"indexer queries", "indexer keys", "attention queries", "raw keys", "pooled keys",
                                          "scores", "masks", "key lists", "split partials", "attention output",
                                          "K cache", "V cache", "key norm", "query norm", "inv_freq", "sinks"};
// Buffers a launch writes, compared after each case.
static const int g_written[] = {B_QIDX, B_RAW, B_POOLED, B_SCORES, B_MASK, B_LIST, B_PART, B_OUT};
typedef struct { void *h[NBUF]; size_t bytes[NBUF]; } Host;
typedef struct { CudaBuf *b[NBUF]; } Dev;

static void make_host(Host *h, const Cfg *c) {
    const size_t regions = c->slots + 1; // the last is no slot's
    h->bytes[B_QIDX] = (size_t)c->B * c->heads * DIM * 4;
    h->bytes[B_KIDX] = (size_t)c->B * DIM * 4;
    h->bytes[B_QA] = (size_t)c->B * NH * HD * 4;
    h->bytes[B_RAW] = regions * c->slot_ctx * DIM * 2;
    h->bytes[B_POOLED] = regions * max_blocks(c) * DIM * 2;
    h->bytes[B_SCORES] = (size_t)c->B * max_blocks(c) * 4;
    h->bytes[B_MASK] = (size_t)c->B * words(c) * 4;
    h->bytes[B_LIST] = (size_t)c->B * list_stride(c) * 4;
    h->bytes[B_PART] = (size_t)c->B * NH * splits(c) * (HD + 2) * 4;
    h->bytes[B_OUT] = (size_t)c->B * NH * HD * 4;
    h->bytes[B_K] = h->bytes[B_V] = regions * kv_slot_bytes(c);
    h->bytes[B_KW] = h->bytes[B_QW] = DIM * 4;
    h->bytes[B_FREQ] = ROPE_HALF * 4;
    h->bytes[B_SINKS] = NH * 4;
    for (int i = 0; i < NBUF; i++) h->h[i] = host(h->bytes[i]);
    fill_f32(h->h[B_QIDX], h->bytes[B_QIDX] / 4, 1.0f);
    fill_f32(h->h[B_KIDX], h->bytes[B_KIDX] / 4, 1.0f);
    fill_f32(h->h[B_QA], h->bytes[B_QA] / 4, 1.0f);
    fill_f16(h->h[B_RAW], h->bytes[B_RAW] / 2);
    fill_f16(h->h[B_POOLED], h->bytes[B_POOLED] / 2);
    fill_guard(h->h[B_SCORES], h->bytes[B_SCORES]);
    fill_guard(h->h[B_MASK], h->bytes[B_MASK]);
    fill_guard(h->h[B_LIST], h->bytes[B_LIST]);
    fill_guard(h->h[B_PART], h->bytes[B_PART]);
    fill_guard(h->h[B_OUT], h->bytes[B_OUT]);
    if (c->q8) {
        fill_q8(h->h[B_K], h->bytes[B_K] / Q8_BLOCK);
        fill_q8(h->h[B_V], h->bytes[B_V] / Q8_BLOCK);
    } else {
        fill_f32(h->h[B_K], h->bytes[B_K] / 4, 0.3f);
        fill_f32(h->h[B_V], h->bytes[B_V] / 4, 1.0f);
    }
    float *kw = h->h[B_KW], *qw = h->h[B_QW], *fr = h->h[B_FREQ], *sk = h->h[B_SINKS];
    for (unsigned i = 0; i < DIM; i++) { kw[i] = 1.0f + 0.2f * normal(); qw[i] = 1.0f + 0.2f * normal(); }
    for (unsigned i = 0; i < ROPE_HALF; i++) fr[i] = powf(10000.0f, -(float)i / ROPE_HALF);
    for (unsigned i = 0; i < NH; i++) sk[i] = c->sink ? normal() : NAN;
}
static void free_host(Host *h) { for (int i = 0; i < NBUF; i++) free(h->h[i]); }
static Dev upload(Side *sd, const Host *h) {
    Dev d;
    for (int i = 0; i < NBUF; i++) {
        d.b[i] = cuda_create_buffer(sd->ctx, h->bytes[i]);
        if (!d.b[i]) fail("device allocation");
        cuda_upload(sd->ctx, d.b[i], h->h[i], h->bytes[i]);
    }
    return d;
}
static void release(Dev *d) { for (int i = 0; i < NBUF; i++) cuda_free_buffer(d->b[i]); }

// Views made for one recording, freed after it.
static CudaBuf *g_views[16384];
static unsigned g_nviews;
static CudaBuf *view(CudaBuf *base, size_t off, size_t bytes) {
    if (g_nviews == sizeof g_views / sizeof g_views[0]) fail("too many views");
    CudaBuf *b = cuda_alias_buffer(base, off, bytes);
    if (!b) fail("alias");
    return g_views[g_nviews++] = b;
}
static void free_views(void) { while (g_nviews) cuda_free_buffer(g_views[--g_nviews]); }

// ring: raw key rows (Qsa.ring); these contexts keep every position's row.
static KeyPush key_push(unsigned pos) { KeyPush p = {DIM, pos, 1, pos / KPOOL, KPOOL, ROPE_HALF, EPS, 0xFFFFFFFFu, 0}; return p; }
static QPush q_push(unsigned pos) { QPush p = {DIM, pos, ROPE_HALF, EPS}; return p; }
static ScorePush score_push(const Cfg *c, unsigned pos) {
    ScorePush p = {0, pos, c->heads, max_blocks(c), KPOOL, c->n_top, 1.0f / sqrtf((float)DIM)};
    return p;
}
static SelectPush select_push(const Cfg *c, unsigned pos) {
    SelectPush p = {0, pos, KPOOL, c->n_top, max_blocks(c), words(c), 1, list_stride(c)};
    return p;
}
static SplitPush split_push(const Cfg *c, unsigned pos) {
    const unsigned s = splits(c);
    SplitPush p = {HD, NH, NKV, pos + 1, 0, 0, (max_keys(c) + s - 1) / s, s, 0, 0, 0, list_stride(c)};
    return p;
}

// Decode's one-row path for each entry of `t`, on views of its row and slot.
static void record_one(CudaCmd *cmd, Side *sd, Dev *d, const Cfg *c, const Rows *t) {
    const size_t raw_slot = (size_t)c->slot_ctx * DIM * 2, pooled_slot = (size_t)max_blocks(c) * DIM * 2;
    const size_t kv = kv_slot_bytes(c);
    for (unsigned i = 0; i < t->n; i++) {
        const unsigned r = t->row[i], sl = t->slot[i], pos = t->pos[i];
        CudaBuf *qidx = view(d->b[B_QIDX], (size_t)r * c->heads * DIM * 4, (size_t)c->heads * DIM * 4);
        CudaBuf *kidx = view(d->b[B_KIDX], (size_t)r * DIM * 4, DIM * 4);
        CudaBuf *raw = view(d->b[B_RAW], sl * raw_slot, raw_slot);
        CudaBuf *pooled = view(d->b[B_POOLED], sl * pooled_slot, pooled_slot);
        CudaBuf *scores = view(d->b[B_SCORES], (size_t)r * max_blocks(c) * 4, (size_t)max_blocks(c) * 4);
        CudaBuf *mask = view(d->b[B_MASK], (size_t)r * words(c) * 4, (size_t)words(c) * 4);
        CudaBuf *list = view(d->b[B_LIST], (size_t)r * list_stride(c) * 4, (size_t)list_stride(c) * 4);
        const size_t part_row = (size_t)NH * splits(c) * (HD + 2) * 4;
        CudaBuf *part = view(d->b[B_PART], r * part_row, part_row);
        CudaBuf *qa = view(d->b[B_QA], (size_t)r * NH * HD * 4, (size_t)NH * HD * 4);
        CudaBuf *out = view(d->b[B_OUT], (size_t)r * NH * HD * 4, (size_t)NH * HD * 4);
        CudaBuf *k = view(d->b[B_K], sl * kv, kv), *v = view(d->b[B_V], sl * kv, kv);
        KeyPush kp = key_push(pos);
        kp.shift = t->shift[i];
        const uint32_t b_dim[3] = {DIM, 1, 1}, b256[3] = {256, 1, 1}, one[3] = {1, 1, 1};
        CudaBuf *a0[] = {kidx, raw};
        cuda_dispatch(cmd, sd->store, one, b_dim, a0, 2, &kp, sizeof kp, 0);
        if ((pos + 1) % KPOOL == 0) {
            CudaBuf *a1[] = {raw, pooled, d->b[B_KW], d->b[B_FREQ]};
            cuda_dispatch(cmd, sd->pool, one, b_dim, a1, 4, &kp, sizeof kp, 0);
        }
        const QPush qp = q_push(pos + t->shift[i]);
        const uint32_t gq[3] = {c->heads, 1, 1};
        CudaBuf *a2[] = {qidx, d->b[B_QW], d->b[B_FREQ]};
        cuda_dispatch(cmd, sd->q, gq, b_dim, a2, 3, &qp, sizeof qp, 0);
        const ScorePush sp = score_push(c, pos);
        const uint32_t gs[3] = {((pos + 1) / KPOOL + 31) / 32, 1, 1};
        CudaBuf *a3[] = {qidx, pooled, scores};
        cuda_dispatch(cmd, sd->score, gs, b256, a3, 3, &sp, sizeof sp, 0);
        const SelectPush lp = select_push(c, pos);
        CudaBuf *a4[] = {scores, mask, list};
        cuda_dispatch(cmd, sd->select, one, b256, a4, 3, &lp, sizeof lp, 0);
        const SplitPush ap = split_push(c, pos);
        const uint32_t ga[3] = {NKV, ap.splits, 1}, gc[3] = {NH, 1, 1};
        CudaBuf *a5[] = {qa, k, v, list, part};
        cuda_dispatch(cmd, c->q8 ? sd->split_q8 : sd->split, ga, b256, a5, 5, &ap, sizeof ap, 0);
        CudaBuf *a6[] = {part, d->b[B_SINKS], out};
        cuda_dispatch(cmd, sd->combine, gc, b256, a6, 3, &ap, sizeof ap, 0);
    }
}
static void record_rows(CudaCmd *cmd, Side *sd, Dev *d, const Cfg *c, const Rows *t) {
    QsaRowsPush p;
    memset(&p, 0, sizeof p);
    p.key = key_push(0);
    p.key.g0 = 0;
    p.q = q_push(0);
    p.score = score_push(c, 0);
    p.sel = select_push(c, 0);
    p.raw_stride = c->slot_ctx * DIM;
    p.pooled_stride = max_blocks(c) * DIM;
    p.t = *t;
    unsigned most = 0, pools = 0;
    for (unsigned i = 0; i < t->n; i++) {
        const unsigned nv = (t->pos[i] + 1) / KPOOL;
        if (nv > most) most = nv;
        pools |= (t->pos[i] + 1) % KPOOL == 0;
    }
    const uint32_t b_dim[3] = {DIM, 1, 1}, b256[3] = {256, 1, 1}, gn[3] = {t->n, 1, 1};
    CudaBuf *a0[] = {d->b[B_KIDX], d->b[B_RAW]};
    cuda_dispatch(cmd, sd->r_store, gn, b_dim, a0, 2, &p, sizeof p, 0);
    if (pools) {
        CudaBuf *a1[] = {d->b[B_RAW], d->b[B_POOLED], d->b[B_KW], d->b[B_FREQ]};
        cuda_dispatch(cmd, sd->r_pool, gn, b_dim, a1, 4, &p, sizeof p, 0);
    }
    const uint32_t gq[3] = {c->heads, t->n, 1};
    CudaBuf *a2[] = {d->b[B_QIDX], d->b[B_QW], d->b[B_FREQ]};
    cuda_dispatch(cmd, sd->r_q, gq, b_dim, a2, 3, &p, sizeof p, 0);
    const uint32_t gs[3] = {(most + 31) / 32, t->n, 1};
    CudaBuf *a3[] = {d->b[B_QIDX], d->b[B_POOLED], d->b[B_SCORES]};
    cuda_dispatch(cmd, sd->r_score, gs, b256, a3, 3, &p, sizeof p, 0);
    CudaBuf *a4[] = {d->b[B_SCORES], d->b[B_MASK], d->b[B_LIST]};
    cuda_dispatch(cmd, sd->r_select, gn, b256, a4, 3, &p, sizeof p, 0);
    SplitRowsPush ap;
    memset(&ap, 0, sizeof ap);
    ap.a = split_push(c, 0);
    ap.a.seq_len = 0;
    ap.kv_stride = (unsigned)kv_slot_bytes(c);
    ap.t = *t;
    const uint32_t ga[3] = {NKV, ap.a.splits, t->n}, gc[3] = {NH, t->n, 1};
    CudaBuf *a5[] = {d->b[B_QA], d->b[B_K], d->b[B_V], d->b[B_LIST], d->b[B_PART]};
    cuda_dispatch(cmd, c->q8 ? sd->r_split_q8 : sd->r_split, ga, b256, a5, 5, &ap, sizeof ap, 0);
    CudaBuf *a6[] = {d->b[B_PART], d->b[B_SINKS], d->b[B_OUT]};
    cuda_dispatch(cmd, sd->r_combine, gc, b256, a6, 3, &ap, sizeof ap, 0);
}

static unsigned g_cases;

static void compare(const char *what, const void *x, const void *y, size_t bytes, const char *label) {
    const uint32_t *a = x, *b = y;
    for (size_t i = 0; i < bytes / 4; i++)
        if (a[i] != b[i]) {
            fprintf(stderr, "FAIL [%s] %s differs at word %zu: %08x against %08x\n", label, what, i, a[i], b[i]);
            exit(1);
        }
}

static void check(Side *ref, Side *cur, const Cfg *c, const Rows *t, const char *label) {
    Host h;
    make_host(&h, c);
    Dev d0 = upload(ref, &h), d1 = upload(cur, &h), d2 = upload(cur, &h);
    CudaCmd *cmd = cuda_begin_command(ref->ctx);
    record_one(cmd, ref, &d0, c, t);
    cuda_commit_and_wait(cmd);
    free_views();
    cmd = cuda_begin_command(cur->ctx);
    record_one(cmd, cur, &d1, c, t);
    record_rows(cmd, cur, &d2, c, t);
    cuda_commit_and_wait(cmd);
    free_views();
    if (*cuda_last_error()) fail("launch");
    for (unsigned w = 0; w < sizeof g_written / sizeof g_written[0]; w++) {
        const int i = g_written[w];
        void *a = host(h.bytes[i]), *b = host(h.bytes[i]), *e = host(h.bytes[i]);
        cuda_download(ref->ctx, d0.b[i], a, h.bytes[i]);
        cuda_download(cur->ctx, d1.b[i], b, h.bytes[i]);
        cuda_download(cur->ctx, d2.b[i], e, h.bytes[i]);
        char what[96];
        snprintf(what, sizeof what, "%s (this tree's one-row kernels)", g_names[i]);
        compare(what, a, b, h.bytes[i], label);
        snprintf(what, sizeof what, "%s (rows kernels)", g_names[i]);
        compare(what, a, e, h.bytes[i], label);
        free(a); free(b); free(e);
    }
    // Every named row selected: its list holds n_top blocks and its tail, and
    // its output is finite.
    uint32_t *list = host(h.bytes[B_LIST]);
    float *out = host(h.bytes[B_OUT]);
    cuda_download(cur->ctx, d2.b[B_LIST], list, h.bytes[B_LIST]);
    cuda_download(cur->ctx, d2.b[B_OUT], out, h.bytes[B_OUT]);
    for (unsigned i = 0; i < t->n; i++) {
        const unsigned r = t->row[i], pos = t->pos[i];
        const unsigned want = c->n_top * KPOOL + (pos + 1) % KPOOL;
        if (list[(size_t)r * list_stride(c)] != want) {
            fprintf(stderr, "FAIL [%s] row %u at %u lists %u keys, not %u\n", label, r, pos, list[(size_t)r * list_stride(c)], want);
            exit(1);
        }
        for (unsigned j = 0; j < NH * HD; j++)
            if (!isfinite(out[(size_t)r * NH * HD + j])) fail("an output is not finite");
    }
    free(list); free(out);
    release(&d0); release(&d1); release(&d2);
    // Behind pictures, a row turns by another position than its place.
    Rows s = *t;
    for (unsigned i = 0; i < s.n; i++) s.shift[i] = 0u - rnd() % (s.pos[i] + 1);
    d1 = upload(cur, &h);
    d2 = upload(cur, &h);
    cmd = cuda_begin_command(cur->ctx);
    record_one(cmd, cur, &d1, c, &s);
    record_rows(cmd, cur, &d2, c, &s);
    cuda_commit_and_wait(cmd);
    free_views();
    if (*cuda_last_error()) fail("shifted launch");
    for (unsigned w = 0; w < sizeof g_written / sizeof g_written[0]; w++) {
        const int i = g_written[w];
        void *a = host(h.bytes[i]), *b = host(h.bytes[i]);
        cuda_download(cur->ctx, d1.b[i], a, h.bytes[i]);
        cuda_download(cur->ctx, d2.b[i], b, h.bytes[i]);
        char what[96];
        snprintf(what, sizeof what, "%s (rows kernels with shifts)", g_names[i]);
        compare(what, a, b, h.bytes[i], label);
        free(a); free(b);
    }
    release(&d1); release(&d2);
    free_host(&h);
    g_cases++;
}

static CudaBuf *filled(CudaCtx *ctx, const void *x, size_t bytes) {
    CudaBuf *b = cuda_create_buffer(ctx, bytes);
    if (!b) fail("device allocation");
    cuda_upload(ctx, b, x, bytes);
    return b;
}
// key_push for a ring that wraps, which its own contexts never do.
static KeyPush ring_push(unsigned pos, unsigned T, unsigned ring) {
    KeyPush p = key_push(pos);
    p.T = T;
    p.ring = ring;
    return p;
}
enum { RING_SLOTS = 8 };
// The buffers of one ring case: the reference side keeps every key of `ctx`
// positions a slot, this tree's side keeps `ring` rows a slot and one ring
// after the last slot.
typedef struct {
    unsigned ctx, ring;
    size_t full, held, pooled; // F16 words: reference raw keys, rings, pooled keys (either side)
    uint16_t *full0, *held0, *pooled0;
    CudaBuf *raw[2], *pool[2], *w[2], *freq[2];
} Ring;
static void ring_reset(Side *const side[2], Ring *r) {
    cuda_upload(side[0]->ctx, r->raw[0], r->full0, r->full * 2);
    cuda_upload(side[1]->ctx, r->raw[1], r->held0, r->held * 2);
    for (int i = 0; i < 2; i++) cuda_upload(side[i]->ctx, r->pool[i], r->pooled0, r->pooled * 2);
}
// Both sides' pooled keys must match, the blocks after the last slot included.
// Slots 0 .. n - 1 stored every position before `end`: their rings must hold
// the reference's last `ring` keys. Every other ring keeps its initial words.
static void ring_compare(Side *const side[2], const Ring *r, unsigned n, const unsigned *end, const char *label) {
    uint16_t *a = host(r->full * 2), *b = host(r->held * 2), *x = host(r->pooled * 2), *y = host(r->pooled * 2);
    cuda_download(side[0]->ctx, r->raw[0], a, r->full * 2);
    cuda_download(side[1]->ctx, r->raw[1], b, r->held * 2);
    cuda_download(side[0]->ctx, r->pool[0], x, r->pooled * 2);
    cuda_download(side[1]->ctx, r->pool[1], y, r->pooled * 2);
    if (*cuda_last_error()) fail("ring launch");
    compare("pooled keys", x, y, r->pooled * 2, label);
    for (unsigned sl = 0; sl < n; sl++)
        for (unsigned pos = end[sl] - r->ring; pos < end[sl]; pos++)
            compare("raw keys", a + ((size_t)sl * r->ctx + pos) * DIM, b + ((size_t)sl * r->ring + pos % r->ring) * DIM, DIM * 2, label);
    const size_t used = (size_t)n * r->ring * DIM;
    compare("another slot's raw keys", b + used, r->held0 + used, (r->held - used) * 2, label);
    free(a); free(b); free(x); free(y);
    g_cases++;
}
static void check_ring(Side *ref, Side *cur, unsigned ring) {
    Side *const side[2] = {ref, cur};
    // Slots start at a block's first key, at positions of their own and up to
    // three passes late, so blocks complete in different passes.
    static const unsigned start[RING_SLOTS] = {0, 12, 60, 64, 100, 124, 36, 8};
    const unsigned passes = 2 * ring + ring / 2 + KPOOL;
    Ring r = {.ctx = 124 + passes, .ring = ring};
    const unsigned blocks = r.ctx / KPOOL;
    r.full = (size_t)RING_SLOTS * r.ctx * DIM;
    r.held = (size_t)(RING_SLOTS + 1) * ring * DIM;
    r.pooled = (size_t)(RING_SLOTS + 1) * blocks * DIM;
    r.full0 = host(r.full * 2); r.held0 = host(r.held * 2); r.pooled0 = host(r.pooled * 2);
    fill_f16(r.full0, r.full); fill_f16(r.held0, r.held); fill_f16(r.pooled0, r.pooled);
    const size_t nk = (size_t)passes * RING_SLOTS * DIM;
    float *keys = host(nk * 4), w[DIM], freq[ROPE_HALF];
    fill_f32(keys, nk, 1.0f);
    for (unsigned i = 0; i < DIM; i++) w[i] = 1.0f + 0.2f * normal();
    for (unsigned i = 0; i < ROPE_HALF; i++) freq[i] = powf(10000.0f, -(float)i / ROPE_HALF);
    CudaBuf *k[2];
    for (int i = 0; i < 2; i++) {
        CudaCtx *x = side[i]->ctx;
        k[i] = filled(x, keys, nk * 4);
        r.w[i] = filled(x, w, sizeof w);
        r.freq[i] = filled(x, freq, sizeof freq);
        r.raw[i] = i ? filled(x, r.held0, r.held * 2) : filled(x, r.full0, r.full * 2);
        r.pool[i] = filled(x, r.pooled0, r.pooled * 2);
    }
    const uint32_t b_dim[3] = {DIM, 1, 1}, one[3] = {1, 1, 1};
    char label[64];

    // Decode passes: the reference once per slot, the _rows kernels once.
    unsigned end[RING_SLOTS];
    memcpy(end, start, sizeof end);
    for (unsigned t = 0; t < passes; t++) {
        QsaRowsPush p;
        memset(&p, 0, sizeof p);
        p.key = ring_push(0, 1, ring);
        p.raw_stride = ring * DIM;
        p.pooled_stride = blocks * DIM;
        unsigned pools = 0;
        CudaCmd *cmd = cuda_begin_command(ref->ctx);
        for (unsigned j = 0; j < RING_SLOTS; j++) {
            const unsigned sl = (j * 3 + 1) % RING_SLOTS, row = (sl * 5 + 2) % RING_SLOTS;
            if (t < sl % 4) continue;
            const unsigned pos = end[sl]++;
            p.t.row[p.t.n] = row; p.t.slot[p.t.n] = sl; p.t.pos[p.t.n++] = pos;
            const KeyPush kp = ring_push(pos, 1, 0xFFFFFFFFu);
            CudaBuf *hist = view(r.raw[0], (size_t)sl * r.ctx * DIM * 2, (size_t)r.ctx * DIM * 2);
            CudaBuf *a0[] = {view(k[0], ((size_t)t * RING_SLOTS + row) * DIM * 4, DIM * 4), hist};
            cuda_dispatch(cmd, ref->store, one, b_dim, a0, 2, &kp, sizeof kp, 0);
            if ((pos + 1) % KPOOL) continue;
            pools = 1;
            CudaBuf *a1[] = {hist, view(r.pool[0], (size_t)sl * blocks * DIM * 2, (size_t)blocks * DIM * 2), r.w[0], r.freq[0]};
            cuda_dispatch(cmd, ref->pool, one, b_dim, a1, 4, &kp, sizeof kp, 0);
        }
        cuda_commit_and_wait(cmd);
        const uint32_t gn[3] = {p.t.n, 1, 1};
        cmd = cuda_begin_command(cur->ctx);
        CudaBuf *a0[] = {view(k[1], (size_t)t * RING_SLOTS * DIM * 4, (size_t)RING_SLOTS * DIM * 4), r.raw[1]};
        cuda_dispatch(cmd, cur->r_store, gn, b_dim, a0, 2, &p, sizeof p, 0);
        CudaBuf *a1[] = {r.raw[1], r.pool[1], r.w[1], r.freq[1]};
        if (pools) cuda_dispatch(cmd, cur->r_pool, gn, b_dim, a1, 4, &p, sizeof p, 0);
        cuda_commit_and_wait(cmd);
        free_views();
    }
    snprintf(label, sizeof label, "ring of %u, decode passes", ring);
    ring_compare(side, &r, RING_SLOTS, end, label);

    // Prefill passes of slot 0 from position 0, through the one-slot kernels.
    // A pass's first block may need the three keys before it, so the longest
    // pass is ring - 3 tokens.
    ring_reset(side, &r);
    static const unsigned sizes[] = {1, 3, 4, 7, 16, 0, 2, 5, 13}; // 0: the longest pass
    unsigned base = 0;
    for (unsigned i = 0; base < passes; i++) {
        unsigned T = sizes[i % (sizeof sizes / sizeof sizes[0])];
        if (!T) T = ring - (KPOOL - 1);
        if (T > passes - base) T = passes - base;
        const uint32_t gt[3] = {T, 1, 1}, gp[3] = {(base + T) / KPOOL - base / KPOOL, 1, 1};
        for (int s = 0; s < 2; s++) {
            const KeyPush kp = ring_push(base, T, s ? ring : 0xFFFFFFFFu);
            CudaCmd *cmd = cuda_begin_command(side[s]->ctx);
            CudaBuf *a0[] = {view(k[s], (size_t)base * DIM * 4, (size_t)T * DIM * 4), r.raw[s]};
            cuda_dispatch(cmd, side[s]->store, gt, b_dim, a0, 2, &kp, sizeof kp, 0);
            CudaBuf *a1[] = {r.raw[s], r.pool[s], r.w[s], r.freq[s]};
            if (gp[0]) cuda_dispatch(cmd, side[s]->pool, gp, b_dim, a1, 4, &kp, sizeof kp, 0);
            cuda_commit_and_wait(cmd);
        }
        free_views();
        base += T;
    }
    snprintf(label, sizeof label, "ring of %u, prefill passes", ring);
    ring_compare(side, &r, 1, &base, label);

    for (int i = 0; i < 2; i++) {
        cuda_free_buffer(k[i]); cuda_free_buffer(r.w[i]); cuda_free_buffer(r.freq[i]);
        cuda_free_buffer(r.raw[i]); cuda_free_buffer(r.pool[i]);
    }
    free(keys); free(r.full0); free(r.held0); free(r.pooled0);
}

// PLE: qwen4_ple_conv once per row (T = 1) on its row and slot, against
// qwen4_ple_conv_rows once. An entry's `pos` is its number of consecutive
// rows, from `row` on: a slot's newest token and the draft after it.
static void check_ple(Side *ref, Side *cur, unsigned n, unsigned hc, unsigned kern, unsigned dil, unsigned w_f16,
                      const Rows *t, unsigned B, unsigned slots) {
    const unsigned width = hc * n, hist = (kern - 1) * dil;
    const size_t st_len = (size_t)hist * width;
    float *normed = host((size_t)B * width * 4), *value = host((size_t)B * n * 4), *gate = host((size_t)B * hc * 4);
    float *res = host((size_t)B * width * 4), *state = host((slots + 1) * st_len * 4);
    uint16_t *w = host((size_t)width * kern * 2);
    fill_f32(normed, (size_t)B * width, 1.0f);
    fill_f32(value, (size_t)B * n, 1.0f);
    fill_f32(gate, (size_t)B * hc, 1.0f);
    fill_f32(res, (size_t)B * width, 1.0f);
    fill_f32(state, (slots + 1) * st_len, 1.0f);
    for (size_t i = 0; i < (size_t)width * kern; i++)
        w[i] = w_f16 ? (uint16_t)(((rnd() & 1u) << 15) | ((11u + rnd() % 4u) << 10) | (rnd() & 0x3ffu))
                     : (uint16_t)(((rnd() & 1u) << 15) | ((123u + rnd() % 4u) << 7) | (rnd() & 0x7fu));
    const PlePush pc = {n, hc, 1, kern, dil, EPS, w_f16};
    struct { const void *h; size_t bytes; } in[] = {{normed, (size_t)B * width * 4}, {value, (size_t)B * n * 4},
        {gate, (size_t)B * hc * 4}, {w, (size_t)width * kern * 2}, {state, (slots + 1) * st_len * 4}, {res, (size_t)B * width * 4}};
    CudaBuf *x[6], *y[6];
    for (int i = 0; i < 6; i++) {
        x[i] = cuda_create_buffer(ref->ctx, in[i].bytes);
        y[i] = cuda_create_buffer(cur->ctx, in[i].bytes);
        if (!x[i] || !y[i]) fail("device allocation");
        cuda_upload(ref->ctx, x[i], in[i].h, in[i].bytes);
        cuda_upload(cur->ctx, y[i], in[i].h, in[i].bytes);
    }
    const uint32_t grid[3] = {(width + 255) / 256, 1, 1}, blk[3] = {256, 1, 1};
    CudaCmd *cmd = cuda_begin_command(ref->ctx);
    for (unsigned i = 0; i < t->n; i++)
        for (unsigned r = t->row[i]; r < t->row[i] + t->pos[i]; r++) {
            if (r >= B) fail("a PLE row past the pass");
            CudaBuf *a[] = {view(x[0], (size_t)r * width * 4, (size_t)width * 4), view(x[1], (size_t)r * n * 4, (size_t)n * 4),
                            view(x[2], (size_t)r * hc * 4, (size_t)hc * 4), x[3],
                            view(x[4], t->slot[i] * st_len * 4, st_len * 4), view(x[5], (size_t)r * width * 4, (size_t)width * 4)};
            cuda_dispatch(cmd, ref->ple, grid, blk, a, 6, &pc, sizeof pc, 0);
        }
    cuda_commit_and_wait(cmd);
    free_views();
    PleRowsPush rp;
    memset(&rp, 0, sizeof rp);
    rp.pc = pc;
    rp.state_stride = (unsigned)st_len;
    rp.t = *t;
    const uint32_t gr[3] = {(width + 255) / 256, t->n, 1};
    cmd = cuda_begin_command(cur->ctx);
    cuda_dispatch(cmd, cur->r_ple, gr, blk, y, 6, &rp, sizeof rp, 0);
    cuda_commit_and_wait(cmd);
    if (*cuda_last_error()) fail("PLE launch");
    for (int i = 4; i < 6; i++) {
        void *a = host(in[i].bytes), *b = host(in[i].bytes);
        cuda_download(ref->ctx, x[i], a, in[i].bytes);
        cuda_download(cur->ctx, y[i], b, in[i].bytes);
        compare(i == 4 ? "PLE history" : "PLE output", a, b, in[i].bytes, "ple");
        if (i == 4 && !memcmp(a, state, in[i].bytes)) fail("no PLE history changed");
        free(a); free(b);
    }
    for (int i = 0; i < 6; i++) { cuda_free_buffer(x[i]); cuda_free_buffer(y[i]); }
    free(normed); free(value); free(gate); free(res); free(state); free(w);
    g_cases++;
}

// Decode's split of `keys` keys: min(256, ceil(keys / 16)) ways.
static unsigned dense_splits(unsigned keys) {
    const unsigned s = (keys + SPLIT_BLOCK_KEYS - 1) / SPLIT_BLOCK_KEYS;
    return s < MAX_SPLITS ? s : MAX_SPLITS;
}
static unsigned dense_stride(const Rows *t) {
    unsigned most = 0;
    for (unsigned i = 0; i < t->n; i++) {
        const unsigned s = dense_splits(t->pos[i] + 1);
        if (t->pos[i] + 1 >= MIN_SPLIT_KEYS && s > most) most = s;
    }
    return most;
}
// The entries of `t` with `split` (256 keys or more) or without.
static Rows dense_part(const Rows *t, int split) {
    Rows o;
    memset(&o, 0, sizeof o);
    for (unsigned i = 0; i < t->n; i++)
        if ((t->pos[i] + 1 >= MIN_SPLIT_KEYS) == !!split) {
            o.row[o.n] = t->row[i]; o.slot[o.n] = t->slot[i]; o.pos[o.n] = t->pos[i]; o.n++;
        }
    return o;
}
typedef struct { void *q, *k, *v, *part, *out, *sinks; size_t q_b, kv_b, part_b, out_b; } DenseHost;
typedef struct { CudaBuf *q, *k, *v, *part, *out, *sinks; } DenseDev;
// `slots` slots of `slot_ctx` positions (and a region past the last), B rows.
static DenseHost dense_host(unsigned slot_ctx, unsigned slots, unsigned B, unsigned q8, unsigned sink) {
    DenseHost h;
    const size_t regions = slots + 1;
    const size_t kv = q8 ? (size_t)slot_ctx * (KVD / 32) * Q8_BLOCK : (size_t)slot_ctx * KVD * 4;
    h.q_b = (size_t)B * NH * HD * 4;
    h.kv_b = regions * kv;
    h.part_b = (size_t)B * NH * MAX_SPLITS * (HD + 2) * 4;
    h.out_b = (size_t)B * NH * HD * 4;
    h.q = host(h.q_b); h.k = host(h.kv_b); h.v = host(h.kv_b); h.part = host(h.part_b); h.out = host(h.out_b); h.sinks = host(NH * 4);
    fill_f32(h.q, h.q_b / 4, 1.0f);
    if (q8) { fill_q8(h.k, h.kv_b / Q8_BLOCK); fill_q8(h.v, h.kv_b / Q8_BLOCK); }
    else { fill_f32(h.k, h.kv_b / 4, 0.3f); fill_f32(h.v, h.kv_b / 4, 1.0f); }
    fill_guard(h.part, h.part_b);
    fill_guard(h.out, h.out_b);
    float *sk = h.sinks;
    for (unsigned i = 0; i < NH; i++) sk[i] = sink ? normal() : NAN;
    return h;
}
static void dense_free_host(DenseHost *h) { free(h->q); free(h->k); free(h->v); free(h->part); free(h->out); free(h->sinks); }
static DenseDev dense_upload(Side *sd, const DenseHost *h) {
    DenseDev d;
    CudaBuf **b[] = {&d.q, &d.k, &d.v, &d.part, &d.out, &d.sinks};
    const void *src[] = {h->q, h->k, h->v, h->part, h->out, h->sinks};
    const size_t bytes[] = {h->q_b, h->kv_b, h->kv_b, h->part_b, h->out_b, NH * 4};
    for (int i = 0; i < 6; i++) {
        *b[i] = cuda_create_buffer(sd->ctx, bytes[i]);
        if (!*b[i]) fail("device allocation");
        cuda_upload(sd->ctx, *b[i], src[i], bytes[i]);
    }
    return d;
}
static void dense_release(DenseDev *d) {
    cuda_free_buffer(d->q); cuda_free_buffer(d->k); cuda_free_buffer(d->v);
    cuda_free_buffer(d->part); cuda_free_buffer(d->out); cuda_free_buffer(d->sinks);
}
// attentionDecodeCore's split attention for each entry of `t`, on views of
// its row (query, partials at MAX_SPLITS stride per row as decode's one-row
// scratch, output) and its slot's cache.
static void dense_one(CudaCmd *cmd, Side *sd, DenseDev *d, unsigned slot_ctx, unsigned q8, const Rows *t) {
    const size_t kv = q8 ? (size_t)slot_ctx * (KVD / 32) * Q8_BLOCK : (size_t)slot_ctx * KVD * 4;
    const size_t part_row = (size_t)NH * MAX_SPLITS * (HD + 2) * 4;
    for (unsigned i = 0; i < t->n; i++) {
        const unsigned r = t->row[i], keys = t->pos[i] + 1, s = dense_splits(keys);
        CudaBuf *q = view(d->q, (size_t)r * NH * HD * 4, (size_t)NH * HD * 4);
        CudaBuf *k = view(d->k, t->slot[i] * kv, kv), *v = view(d->v, t->slot[i] * kv, kv);
        CudaBuf *part = view(d->part, r * part_row, part_row);
        CudaBuf *out = view(d->out, (size_t)r * NH * HD * 4, (size_t)NH * HD * 4);
        if (keys < MIN_SPLIT_KEYS) {
            const AttnPush np = {HD, NH, NKV, keys, 0, 0};
            const uint32_t g[3] = {NH, 1, 1}, b[3] = {256, 1, 1};
            CudaBuf *a[] = {q, k, v, d->sinks, out};
            cuda_dispatch(cmd, q8 ? sd->naive_q8 : sd->naive, g, b, a, 5, &np, sizeof np, keys * 4);
            continue;
        }
        const SplitPush ap = {HD, NH, NKV, keys, 0, 0, (keys + s - 1) / s, s, 0, 0, 0, 0};
        const uint32_t ga[3] = {NKV, s, 1}, gc[3] = {NH, 1, 1}, b256[3] = {256, 1, 1};
        CudaBuf *a5[] = {q, k, v, part};
        cuda_dispatch(cmd, q8 ? sd->dense_q8 : sd->dense, ga, b256, a5, 4, &ap, sizeof ap, 0);
        CudaBuf *a6[] = {part, d->sinks, out};
        cuda_dispatch(cmd, sd->combine, gc, b256, a6, 3, &ap, sizeof ap, 0);
    }
}
static void dense_rows(CudaCmd *cmd, Side *sd, DenseDev *d, unsigned slot_ctx, unsigned q8, const Rows *t) {
    const unsigned kv_stride = (unsigned)(q8 ? (size_t)slot_ctx * (KVD / 32) * Q8_BLOCK : (size_t)slot_ctx * KVD * 4);
    const uint32_t b256[3] = {256, 1, 1};
    const Rows sp = dense_part(t, 1), nv = dense_part(t, 0);
    if (sp.n) {
        SplitRowsPush ap;
        memset(&ap, 0, sizeof ap);
        const unsigned stride = dense_stride(t);
        SplitPush a = {HD, NH, NKV, 0, 0, 0, 0, stride, SPLIT_BLOCK_KEYS, MAX_SPLITS, 0, 0};
        ap.a = a;
        ap.kv_stride = kv_stride;
        ap.t = sp;
        const uint32_t ga[3] = {NKV, stride, sp.n}, gc[3] = {NH, sp.n, 1};
        CudaBuf *a5[] = {d->q, d->k, d->v, d->part};
        cuda_dispatch(cmd, q8 ? sd->r_dense_q8 : sd->r_dense, ga, b256, a5, 4, &ap, sizeof ap, 0);
        CudaBuf *a6[] = {d->part, d->sinks, d->out};
        cuda_dispatch(cmd, sd->r_dense_combine, gc, b256, a6, 3, &ap, sizeof ap, 0);
    }
    if (nv.n) {
        AttnRowsPush np;
        memset(&np, 0, sizeof np);
        const AttnPush a = {HD, NH, NKV, 0, 0, 0};
        np.a = a;
        np.kv_stride = kv_stride;
        np.t = nv;
        unsigned most = 0;
        for (unsigned i = 0; i < nv.n; i++) if (nv.pos[i] + 1 > most) most = nv.pos[i] + 1;
        const uint32_t g[3] = {NH, nv.n, 1};
        CudaBuf *bufs[] = {d->q, d->k, d->v, d->sinks, d->out};
        cuda_dispatch(cmd, q8 ? sd->r_naive_q8 : sd->r_naive, g, b256, bufs, 5, &np, sizeof np, most * 4);
    }
}
static void check_dense(Side *ref, Side *cur, unsigned slot_ctx, unsigned slots, unsigned B, unsigned q8, unsigned sink,
                        const Rows *t, const char *label) {
    DenseHost h = dense_host(slot_ctx, slots, B, q8, sink);
    DenseDev d0 = dense_upload(ref, &h), d1 = dense_upload(cur, &h);
    CudaCmd *cmd = cuda_begin_command(ref->ctx);
    dense_one(cmd, ref, &d0, slot_ctx, q8, t);
    cuda_commit_and_wait(cmd);
    free_views();
    cmd = cuda_begin_command(cur->ctx);
    dense_rows(cmd, cur, &d1, slot_ctx, q8, t);
    cuda_commit_and_wait(cmd);
    if (*cuda_last_error()) fail("dense launch");
    float *a = host(h.out_b), *e = host(h.out_b);
    cuda_download(ref->ctx, d0.out, a, h.out_b);
    cuda_download(cur->ctx, d1.out, e, h.out_b);
    compare("dense attention output", a, e, h.out_b, label);
    free(a); free(e);
    // Each row's partials of the splits it uses: decode's at MAX_SPLITS per
    // row, head stride its own split count; the rows kernel's at the table's
    // stride for both.
    float *pa = host(h.part_b), *pe = host(h.part_b);
    cuda_download(ref->ctx, d0.part, pa, h.part_b);
    cuda_download(cur->ctx, d1.part, pe, h.part_b);
    const unsigned stride = dense_stride(t);
    for (unsigned i = 0; i < t->n; i++) {
        const unsigned r = t->row[i], s = dense_splits(t->pos[i] + 1);
        if (t->pos[i] + 1 < MIN_SPLIT_KEYS) continue;
        for (unsigned hh = 0; hh < NH; hh++)
            for (unsigned sp = 0; sp < s; sp++) {
                const float *x = pa + (size_t)r * NH * MAX_SPLITS * (HD + 2) + ((size_t)hh * s + sp) * (HD + 2);
                const float *y = pe + (size_t)r * NH * stride * (HD + 2) + ((size_t)hh * stride + sp) * (HD + 2);
                compare("dense split partial", x, y, (HD + 2) * 4, label);
            }
    }
    free(pa); free(pe);
    // Every named row's output is finite.
    float *out = host(h.out_b);
    cuda_download(cur->ctx, d1.out, out, h.out_b);
    for (unsigned i = 0; i < t->n; i++)
        for (unsigned j = 0; j < NH * HD; j++)
            if (!isfinite(out[(size_t)t->row[i] * NH * HD + j])) fail("a dense output is not finite");
    free(out);
    dense_release(&d0); dense_release(&d1);
    dense_free_host(&h);
    g_cases++;
}
static double dense_time_us(Side *sd, unsigned slot_ctx, unsigned q8, const Rows *t, int rows) {
    enum { LAYERS = 4, CALLS = 80 };
    DenseHost h = dense_host(slot_ctx, t->n, t->n, q8, 1);
    DenseDev d[LAYERS];
    for (int l = 0; l < LAYERS; l++) d[l] = dense_upload(sd, &h);
    double best = 1e30;
    for (int k = 0; k < 4; k++) {
        struct timespec t0, t1;
        CudaCmd *cmd = cuda_begin_command(sd->ctx);
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (unsigned i = 0; i < CALLS; i++) {
            if (rows) dense_rows(cmd, sd, &d[i % LAYERS], slot_ctx, q8, t);
            else dense_one(cmd, sd, &d[i % LAYERS], slot_ctx, q8, t);
        }
        cuda_commit_and_wait(cmd);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        free_views();
        const double us = ((t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) / 1e3) / CALLS;
        if (k > 0 && us < best) best = us;
    }
    if (*cuda_last_error()) fail("timed dense launch");
    for (int l = 0; l < LAYERS; l++) dense_release(&d[l]);
    dense_free_host(&h);
    return best;
}

static Rows rows_of(unsigned n, const unsigned *row, const unsigned *slot, const unsigned *pos) {
    Rows t;
    memset(&t, 0, sizeof t);
    t.n = n;
    for (unsigned i = 0; i < n; i++) { t.row[i] = row[i]; t.slot[i] = slot[i]; t.pos[i] = pos[i]; }
    return t;
}

// Microseconds per layer for the table, one-row launches or rows kernels,
// cycling through four layers' caches.
static double time_us(Side *sd, const Cfg *c, const Rows *t, int rows) {
    enum { LAYERS = 4, CALLS = 80 };
    Host h;
    make_host(&h, c);
    Dev d[LAYERS];
    for (int l = 0; l < LAYERS; l++) d[l] = upload(sd, &h);
    double best = 1e30;
    for (int k = 0; k < 4; k++) {
        struct timespec t0, t1;
        CudaCmd *cmd = cuda_begin_command(sd->ctx);
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (unsigned i = 0; i < CALLS; i++) {
            if (rows) record_rows(cmd, sd, &d[i % LAYERS], c, t);
            else record_one(cmd, sd, &d[i % LAYERS], c, t);
        }
        cuda_commit_and_wait(cmd);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        free_views();
        const double us = ((t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) / 1e3) / CALLS;
        if (k > 0 && us < best) best = us;
    }
    if (*cuda_last_error()) fail("timed launch");
    for (int l = 0; l < LAYERS; l++) release(&d[l]);
    free_host(&h);
    return best;
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "Pass the reference kernel source path.\n"); return 2; }
    char *current = source("src/shaders/cuda/kernels.cu"), *original = source(argv[1]);
    Side ref = side(original, 0), cur = side(current, 1);

    // Qwen4: 512 top blocks of 4 keys, so position 2,051 is the first that
    // selects; 2,055 completes a pooled block.
    const unsigned first = 513 * KPOOL - 1;
    for (unsigned q8 = 0; q8 < 2; q8++)
        for (unsigned heads = 1; heads <= 4; heads *= 2) {
            const unsigned sink = heads != 2;
            // Eight slots of 12,288 (Q8's slots are 32,768; the F32 default is 12,288).
            Cfg c = {heads, 512, 12288, 8, 8, q8, sink};
            static const unsigned all_r[] = {0, 1, 2, 3, 4, 5, 6, 7}, all_s[] = {5, 2, 7, 0, 3, 6, 1, 4};
            const unsigned all_p[] = {first, first + 1, first + 4, 3000, 4095, 8191, 12287, 5002};
            Rows t = rows_of(8, all_r, all_s, all_p);
            check(&ref, &cur, &c, &t, "8 rows, mixed positions");
            // Part of a pass: its other rows run alone (below the indexer's
            // budget, or a split selection).
            static const unsigned part_r[] = {6, 1, 4, 3}, part_s[] = {0, 7, 2, 5};
            const unsigned part_p[] = {first, 7000, first + 3, 12000};
            t = rows_of(4, part_r, part_s, part_p);
            check(&ref, &cur, &c, &t, "4 of 8 rows");
            static const unsigned one_r[] = {5}, one_s[] = {3};
            const unsigned one_p[] = {first + 2};
            t = rows_of(1, one_r, one_s, one_p);
            check(&ref, &cur, &c, &t, "1 of 8 rows");
            // Two slots of 65,536: a row of 16,383 blocks, the last before the
            // split selection, beside one at the first selecting position.
            Cfg w = {heads, 512, 65536, 2, 2, q8, sink};
            static const unsigned wide_r[] = {1, 0}, wide_s[] = {0, 1};
            const unsigned wide_p[] = {65534, first};
            t = rows_of(2, wide_r, wide_s, wide_p);
            check(&ref, &cur, &w, &t, "below the split threshold");
            const unsigned wide2_p[] = {65531, 65531};
            t = rows_of(2, wide_r, wide_s, wide2_p);
            check(&ref, &cur, &w, &t, "16,383 blocks, a completing key");
        }
    // A small indexer (16 top blocks, first position 67) walked across the
    // first positions that select and the pooled-block boundaries.
    for (unsigned q8 = 0; q8 < 2; q8++)
        for (unsigned p0 = 67; p0 < 67 + 12; p0 += 3) {
            Cfg c = {2, 16, 1024, 8, 6, q8, 1};
            static const unsigned r[] = {4, 0, 5, 2, 1, 3}, s[] = {1, 6, 3, 0, 7, 4};
            const unsigned p[] = {p0, p0 + 1, p0 + 2, p0 + 5, 500 + p0, 1023};
            Rows t = rows_of(6, r, s, p);
            check(&ref, &cur, &c, &t, "small indexer");
        }
    check_ring(&ref, &cur, 64);
    check_ring(&ref, &cur, 256);
    // PLE convolution: Qwen4-like widths, history 3 and 6, BF16 and F16.
    {
        static const unsigned r[] = {0, 1, 2, 3, 4, 5, 6, 7}, s[] = {3, 0, 6, 1, 7, 2, 5, 4}, p[] = {1, 1, 1, 1, 1, 1, 1, 1};
        Rows t = rows_of(8, r, s, p);
        check_ple(&ref, &cur, 2048, 4, 4, 1, 0, &t, 8, 8);
        check_ple(&ref, &cur, 2048, 4, 4, 2, 1, &t, 8, 8);
        static const unsigned r2[] = {2, 0}, s2[] = {1, 0};
        t = rows_of(2, r2, s2, p);
        check_ple(&ref, &cur, 512, 4, 3, 2, 0, &t, 3, 2);
        // Slots with two rows each, one with its token alone, one with four.
        static const unsigned r3[] = {5, 0, 2, 7}, s3[] = {1, 4, 0, 6}, p3[] = {2, 2, 2, 1};
        t = rows_of(4, r3, s3, p3);
        check_ple(&ref, &cur, 2048, 4, 4, 1, 0, &t, 8, 8);
        check_ple(&ref, &cur, 2048, 4, 4, 2, 1, &t, 8, 8);
        static const unsigned r4[] = {4, 0}, s4[] = {2, 1}, p4[] = {4, 3};
        t = rows_of(2, r4, s4, p4);
        check_ple(&ref, &cur, 2048, 4, 4, 1, 1, &t, 8, 4);
    }
    // Dense rows: every key, decode's split. 256 keys (16 splits) up to the
    // 256-way cap (4,096 keys and past it), and the first selecting position
    // less one (2,050: 2,051 keys).
    for (unsigned q8 = 0; q8 < 2; q8++)
        for (unsigned sink = 0; sink < 2; sink++) {
            static const unsigned r[] = {3, 0, 7, 1, 5, 2, 6, 4}, sl[] = {6, 1, 0, 4, 2, 7, 5, 3};
            const unsigned p[] = {255, 256, 1000, first - 1, 4095, 4096, 12287, 300};
            const unsigned pn[] = {0, 254, 1000, 17, 4095, 31, 12287, 100};
            Rows t = rows_of(8, r, sl, p);
            check_dense(&ref, &cur, 12288, 8, 8, q8, sink, &t, "dense, 8 rows");
            t = rows_of(8, r, sl, pn);
            check_dense(&ref, &cur, 12288, 8, 8, q8, sink, &t, "dense and naive, 8 rows");
            static const unsigned r2[] = {6, 2}, s2[] = {0, 5};
            const unsigned p2[] = {511, 270};
            t = rows_of(2, r2, s2, p2);
            check_dense(&ref, &cur, 12288, 8, 8, q8, sink, &t, "dense, 2 of 8 rows");
            static const unsigned r3[] = {1}, s3[] = {3};
            const unsigned p3[] = {2047};
            t = rows_of(1, r3, s3, p3);
            check_dense(&ref, &cur, 12288, 8, 8, q8, sink, &t, "dense, 1 of 8 rows");
        }
    // Every position from 0 to 63 and from 240 to 287 (the naive rows' and
    // split rows' first lengths; the split count and chunk change).
    for (unsigned q8 = 0; q8 < 2; q8++)
        for (unsigned p0 = 0; p0 < 288; p0 += p0 == 56 ? 184 : 8) {
            static const unsigned r[] = {0, 1, 2, 3, 4, 5, 6, 7}, sl[] = {7, 6, 5, 4, 3, 2, 1, 0};
            unsigned p[8];
            for (unsigned i = 0; i < 8; i++) p[i] = p0 + i;
            Rows t = rows_of(8, r, sl, p);
            check_dense(&ref, &cur, 1024, 8, 8, q8, 1, &t, "dense, consecutive positions");
        }
    printf("PASS: %u cases; the indexer, split attention and PLE convolution of the rows kernels and of this tree's one-row kernels "
           "match the reference's one-row launches word for word, and a wrapping ring of raw keys pools what a full history does\n", g_cases);

    printf("\nmicroseconds per layer, Qwen4's shape, 8 rows of 8 slots (indexer from its projections' output, then attention):\n");
    printf("cache  positions      one-row launches -> rows kernels\n");
    for (unsigned q8 = 0; q8 < 2; q8++)
        for (unsigned at = 0; at < 2; at++) {
            Cfg c = {4, 512, 12288, 8, 8, q8, 1};
            static const unsigned r[] = {0, 1, 2, 3, 4, 5, 6, 7}, s[] = {0, 1, 2, 3, 4, 5, 6, 7};
            unsigned p[8];
            for (unsigned i = 0; i < 8; i++) p[i] = (at ? 12000 : 4100) + 37 * i;
            Rows t = rows_of(8, r, s, p);
            const double one = time_us(&cur, &c, &t, 0), rows = time_us(&cur, &c, &t, 1);
            printf("%-5s  %-13s  %8.1f -> %8.1f  (%.2fx)\n", q8 ? "Q8" : "F32", at ? "about 12,000" : "about 4,100", one, rows, one / rows);
        }
    printf("\nmicroseconds per layer, Qwen4's shape, 8 rows of 8 slots attending to every key:\n");
    printf("cache  positions      one-row launches -> dense rows kernels\n");
    for (unsigned q8 = 0; q8 < 2; q8++)
        for (unsigned at = 0; at < 3; at++) {
            static const unsigned r[] = {0, 1, 2, 3, 4, 5, 6, 7}, sl[] = {0, 1, 2, 3, 4, 5, 6, 7};
            static const unsigned base[] = {100, 1000, 2000};  // naive rows below 256 keys
            unsigned p[8];
            for (unsigned i = 0; i < 8; i++) p[i] = base[at] + 5 * i;
            Rows t = rows_of(8, r, sl, p);
            const double one = dense_time_us(&cur, 4096, q8, &t, 0), rows = dense_time_us(&cur, 4096, q8, &t, 1);
            printf("%-5s  about %-7u  %8.1f -> %8.1f  (%.2fx)\n", q8 ? "Q8" : "F32", base[at], one, rows, one / rows);
        }
    return 0;
}
