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
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { unsigned dim, base, T, g0, kpool, rope_half; float eps; } KeyPush;
typedef struct { unsigned dim, base, rope_half; float eps; } QPush;
typedef struct { unsigned t0, base, heads, stride, kpool, n_top; float scale; } ScorePush;
typedef struct { unsigned t0, base, kpool, n_top, stride, words, with_list, list_stride; } SelectPush;
typedef struct {
    unsigned head_dim, n_heads, n_kv_heads, seq_len, attn_scale_bits, sink_offset, chunk, splits;
    unsigned row_block_keys, row_max_splits, row0, list_stride;
} SplitPush;
enum { ROWS_MAX = 8 };
typedef struct { unsigned n, row[ROWS_MAX], slot[ROWS_MAX], pos[ROWS_MAX]; } Rows;
typedef struct { KeyPush key; QPush q; ScorePush score; SelectPush sel; unsigned raw_stride, pooled_stride; Rows t; } QsaRowsPush;
typedef struct { SplitPush a; unsigned kv_stride; Rows t; } SplitRowsPush;
typedef struct { unsigned n, hc, T, kern, dil; float eps; unsigned w_f16; } PlePush;
typedef struct { PlePush pc; unsigned state_stride; Rows t; } PleRowsPush;

// Qwen4's indexer and attention.
enum { DIM = 128, KPOOL = 4, ROPE_HALF = 32, HD = 256, NH = 16, NKV = 2, KVD = NKV * HD, Q8_BLOCK = 36 };
static const float EPS = 1e-6f;
static const unsigned SPLIT_BLOCK_KEYS = 16, MAX_SPLITS = 256;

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
    CudaPipe *store, *pool, *q, *score, *select, *split, *split_q8, *combine, *ple;
    CudaPipe *r_store, *r_pool, *r_q, *r_score, *r_select, *r_split, *r_split_q8, *r_combine, *r_ple;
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
    if (rows) {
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

static KeyPush key_push(unsigned pos) { KeyPush p = {DIM, pos, 1, pos / KPOOL, KPOOL, ROPE_HALF, EPS}; return p; }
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
        const KeyPush kp = key_push(pos);
        const uint32_t b_dim[3] = {DIM, 1, 1}, b256[3] = {256, 1, 1}, one[3] = {1, 1, 1};
        CudaBuf *a0[] = {kidx, raw};
        cuda_dispatch(cmd, sd->store, one, b_dim, a0, 2, &kp, sizeof kp, 0);
        if ((pos + 1) % KPOOL == 0) {
            CudaBuf *a1[] = {raw, pooled, d->b[B_KW], d->b[B_FREQ]};
            cuda_dispatch(cmd, sd->pool, one, b_dim, a1, 4, &kp, sizeof kp, 0);
        }
        const QPush qp = q_push(pos);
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
    free_host(&h);
    g_cases++;
}

// PLE: qwen4_ple_conv once per row (T = 1) on its row and slot, against
// qwen4_ple_conv_rows once.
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
    for (unsigned i = 0; i < t->n; i++) {
        const unsigned r = t->row[i];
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
    // PLE convolution: Qwen4-like widths, history 3 and 6, BF16 and F16.
    {
        static const unsigned r[] = {0, 1, 2, 3, 4, 5, 6, 7}, s[] = {3, 0, 6, 1, 7, 2, 5, 4}, p[8] = {0};
        Rows t = rows_of(8, r, s, p);
        check_ple(&ref, &cur, 2048, 4, 4, 1, 0, &t, 8, 8);
        check_ple(&ref, &cur, 2048, 4, 4, 2, 1, &t, 8, 8);
        static const unsigned r2[] = {2, 0}, s2[] = {1, 0};
        t = rows_of(2, r2, s2, p);
        check_ple(&ref, &cur, 512, 4, 3, 2, 0, &t, 3, 2);
    }
    printf("PASS: %u cases; the indexer, split attention and PLE convolution of the rows kernels and of this tree's one-row kernels "
           "match the reference's one-row launches word for word\n", g_cases);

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
    return 0;
}
