// Run only on a GPU test host. No model is loaded.
// git show <reference>:src/shaders/cuda/kernels.cu > /tmp/zinc-qkv-reference.cu
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_slot_qkv_rows.c
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-slot-qkv-rows
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-slot-qkv-rows /tmp/zinc-qkv-reference.cu
//
// Qwen4's slot rows' attention front-end (deinterleave, Q and K norms, RoPE
// and the K/V write) in one launch, qwen_norm_rope_qkv_rows for the F32
// cache and qwen_norm_rope_qkv_q8_rows for the Q8 one, against each row's
// own launch as decode records it.
//
// Three sides run the same inputs. The reference source's qwen_norm_rope_qkv
// and qwen_norm_rope_qkv_q8 run once per row, in table order, on views of
// that row and its slot's cache, at its position. This tree's kernels of the
// same names run the same way, since this tree moves their bodies into
// helpers. And this tree's _rows kernels run once for the table. Every word
// of the queries, gates, K rows (the Q8 kernel leaves K normed and rotated
// there), V rows and both caches (a region past the last slot included) must
// match. Tables mix slots, positions (0, a slot's last, and a slot's two
// rows at consecutive positions), name rows out of order, and some name only
// part of the pass. Shapes: Qwen4's (head_dim 256, 16 query and 2 KV heads,
// RoPE over 64) and a full-rotation one (128, 8 and 4, RoPE over 128).
// Slots of 12,288 (F32), 32,768 and 131,072 positions (Q8).
//
// It also runs this tree's one-row kernels as verify does, over T rows from a
// base position (grid.y = T), against the reference's, since the move into
// helpers touched their row offsets. Then it times both paths for 8 rows.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { ROWS_MAX = 16, Q8_BLOCK = 36 };
typedef struct { unsigned n, row[ROWS_MAX], slot[ROWS_MAX], pos[ROWS_MAX], shift[ROWS_MAX]; } Rows;
typedef struct { unsigned head_dim; float eps; unsigned rope_dim, n_head, n_kv_head, position, kv_offset; } QkvPush;
typedef struct { unsigned head_dim; float eps; unsigned rope_dim, n_head, n_kv_head, position, shift; } QkvQ8Push;
typedef struct { QkvPush pc; unsigned kv_stride; Rows t; } QkvRowsPush;
typedef struct { QkvQ8Push pc; unsigned kv_stride; Rows t; } QkvQ8RowsPush;
static const float EPS = 1e-6f;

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
static uint64_t g_rng = 0x2545f4914f6cdd1dull;
static uint32_t rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 32);
}
static float normal(void) {
    float u = ((float)rnd() + 1.0f) / 4294967296.0f, v = (float)rnd() / 4294967296.0f;
    return sqrtf(-2.0f * logf(u)) * cosf(6.2831853f * v);
}
static void fill_f32(float *x, size_t n, float scale) { for (size_t i = 0; i < n; i++) x[i] = scale * normal(); }

typedef struct { CudaCtx *ctx; CudaPipe *f32, *q8, *r_f32, *r_q8; } Side;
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
    s.f32 = pipe(s.ctx, src, "qwen_norm_rope_qkv");
    s.q8 = pipe(s.ctx, src, "qwen_norm_rope_qkv_q8");
    if (rows) {
        s.r_f32 = pipe(s.ctx, src, "qwen_norm_rope_qkv_rows");
        s.r_q8 = pipe(s.ctx, src, "qwen_norm_rope_qkv_q8_rows");
    }
    return s;
}

typedef struct { unsigned hd, nh, nkv, rope, slot_ctx, slots, B, q8; } Cfg;
static unsigned q_dim(const Cfg *c) { return c->nh * c->hd; }
static unsigned kv_dim(const Cfg *c) { return c->nkv * c->hd; }
static size_t slot_bytes(const Cfg *c) {
    return c->q8 ? (size_t)c->slot_ctx * (kv_dim(c) / 32) * Q8_BLOCK : (size_t)c->slot_ctx * kv_dim(c) * 4;
}

enum { B_QFULL, B_K, B_V, B_WQ, B_WK, B_FREQ, B_Q, B_GATE, B_KC, B_VC, NBUF };
static const char *const g_names[NBUF] = {"qfull", "K rows", "V rows", "q norm", "k norm", "inv_freq", "queries", "gates", "K cache", "V cache"};
typedef struct { void *h[NBUF]; size_t bytes[NBUF]; } Host;
typedef struct { CudaBuf *b[NBUF]; } Dev;

static void make_host(Host *h, const Cfg *c, unsigned rows) {
    const size_t regions = c->slots + 1;
    h->bytes[B_QFULL] = (size_t)rows * 2 * q_dim(c) * 4;
    h->bytes[B_K] = h->bytes[B_V] = (size_t)rows * kv_dim(c) * 4;
    h->bytes[B_WQ] = h->bytes[B_WK] = (size_t)c->hd * 4;
    h->bytes[B_FREQ] = (size_t)c->rope / 2 * 4;
    h->bytes[B_Q] = h->bytes[B_GATE] = (size_t)rows * q_dim(c) * 4;
    h->bytes[B_KC] = h->bytes[B_VC] = regions * slot_bytes(c);
    for (int i = 0; i < NBUF; i++) h->h[i] = host(h->bytes[i]);
    fill_f32(h->h[B_QFULL], h->bytes[B_QFULL] / 4, 1.0f);
    fill_f32(h->h[B_K], h->bytes[B_K] / 4, 1.0f);
    fill_f32(h->h[B_V], h->bytes[B_V] / 4, 1.0f);
    float *wq = h->h[B_WQ], *wk = h->h[B_WK], *fr = h->h[B_FREQ];
    for (unsigned i = 0; i < c->hd; i++) { wq[i] = 1.0f + 0.2f * normal(); wk[i] = 1.0f + 0.2f * normal(); }
    for (unsigned i = 0; i < c->rope / 2; i++) fr[i] = powf(10000000.0f, -2.0f * (float)i / c->rope);
    memset(h->h[B_Q], 0xa5, h->bytes[B_Q]);
    memset(h->h[B_GATE], 0x5a, h->bytes[B_GATE]);
    memset(h->h[B_KC], 0xc3, h->bytes[B_KC]);
    memset(h->h[B_VC], 0x3c, h->bytes[B_VC]);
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

static CudaBuf *g_views[16384];
static unsigned g_nviews;
static CudaBuf *view(CudaBuf *base, size_t off, size_t bytes) {
    if (g_nviews == sizeof g_views / sizeof g_views[0]) fail("too many views");
    CudaBuf *b = cuda_alias_buffer(base, off, bytes);
    if (!b) fail("alias");
    return g_views[g_nviews++] = b;
}
static void free_views(void) { while (g_nviews) cuda_free_buffer(g_views[--g_nviews]); }

// shift: what the rotary position is ahead of the place in the cache.
static QkvPush f32_push(const Cfg *c, unsigned pos, unsigned shift) {
    QkvPush p = {c->hd, EPS, c->rope, c->nh, c->nkv, pos + shift, pos * kv_dim(c)};
    return p;
}
static QkvQ8Push q8_push(const Cfg *c, unsigned pos, unsigned shift) {
    QkvQ8Push p = {c->hd, EPS, c->rope, c->nh, c->nkv, pos, shift};
    return p;
}

// Decode's launch for each entry, on views of its row and slot.
static void record_one(CudaCmd *cmd, Side *sd, Dev *d, const Cfg *c, const Rows *t) {
    const size_t qf = (size_t)2 * q_dim(c) * 4, qd = (size_t)q_dim(c) * 4, kd = (size_t)kv_dim(c) * 4, sb = slot_bytes(c);
    const uint32_t grid[3] = {c->nh + 2 * c->nkv, 1, 1}, blk[3] = {256, 1, 1};
    for (unsigned i = 0; i < t->n; i++) {
        const unsigned r = t->row[i], sl = t->slot[i];
        CudaBuf *a[] = {view(d->b[B_QFULL], r * qf, qf), view(d->b[B_K], r * kd, kd), view(d->b[B_V], r * kd, kd),
                        d->b[B_WQ], d->b[B_WK], d->b[B_FREQ], view(d->b[B_Q], r * qd, qd), view(d->b[B_GATE], r * qd, qd),
                        view(d->b[B_KC], sl * sb, sb), view(d->b[B_VC], sl * sb, sb)};
        if (c->q8) {
            const QkvQ8Push p = q8_push(c, t->pos[i], t->shift[i]);
            cuda_dispatch(cmd, sd->q8, grid, blk, a, NBUF, &p, sizeof p, c->hd * 4);
        } else {
            const QkvPush p = f32_push(c, t->pos[i], t->shift[i]);
            cuda_dispatch(cmd, sd->f32, grid, blk, a, NBUF, &p, sizeof p, c->hd * 4);
        }
    }
}
static void record_rows(CudaCmd *cmd, Side *sd, Dev *d, const Cfg *c, const Rows *t) {
    const uint32_t grid[3] = {c->nh + 2 * c->nkv, t->n, 1}, blk[3] = {256, 1, 1};
    if (c->q8) {
        QkvQ8RowsPush p;
        memset(&p, 0, sizeof p);
        p.pc = q8_push(c, 0, 0);
        p.kv_stride = (unsigned)slot_bytes(c);
        p.t = *t;
        cuda_dispatch(cmd, sd->r_q8, grid, blk, d->b, NBUF, &p, sizeof p, c->hd * 4);
    } else {
        QkvRowsPush p;
        memset(&p, 0, sizeof p);
        p.pc = f32_push(c, 0, 0);
        p.kv_stride = (unsigned)slot_bytes(c);
        p.t = *t;
        cuda_dispatch(cmd, sd->r_f32, grid, blk, d->b, NBUF, &p, sizeof p, c->hd * 4);
    }
}
// Verify's launch: T rows from `base`, the whole buffers.
static void record_verify(CudaCmd *cmd, Side *sd, Dev *d, const Cfg *c, unsigned T, unsigned base) {
    const uint32_t grid[3] = {c->nh + 2 * c->nkv, T, 1}, blk[3] = {256, 1, 1};
    CudaBuf *kc = view(d->b[B_KC], 0, slot_bytes(c)), *vc = view(d->b[B_VC], 0, slot_bytes(c));
    CudaBuf *a[] = {d->b[B_QFULL], d->b[B_K], d->b[B_V], d->b[B_WQ], d->b[B_WK], d->b[B_FREQ], d->b[B_Q], d->b[B_GATE], kc, vc};
    if (c->q8) {
        const QkvQ8Push p = q8_push(c, base, 0);
        cuda_dispatch(cmd, sd->q8, grid, blk, a, NBUF, &p, sizeof p, c->hd * 4);
    } else {
        const QkvPush p = f32_push(c, base, 0);
        cuda_dispatch(cmd, sd->f32, grid, blk, a, NBUF, &p, sizeof p, c->hd * 4);
    }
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
static void compare_all(Side *x, Dev *dx, Side *y, Dev *dy, const Host *h, const char *who, const char *label) {
    for (int i = 0; i < NBUF; i++) {
        void *a = host(h->bytes[i]), *b = host(h->bytes[i]);
        cuda_download(x->ctx, dx->b[i], a, h->bytes[i]);
        cuda_download(y->ctx, dy->b[i], b, h->bytes[i]);
        char what[96];
        snprintf(what, sizeof what, "%s (%s)", g_names[i], who);
        compare(what, a, b, h->bytes[i], label);
        free(a); free(b);
    }
}

static void check(Side *ref, Side *cur, const Cfg *c, const Rows *t, const char *label) {
    Host h;
    make_host(&h, c, c->B);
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
    compare_all(ref, &d0, cur, &d1, &h, "this tree's one-row kernel", label);
    compare_all(ref, &d0, cur, &d2, &h, "rows kernel", label);
    // Every named row wrote its slot's cache at its position.
    unsigned char *kc = host(h.bytes[B_KC]);
    cuda_download(cur->ctx, d2.b[B_KC], kc, h.bytes[B_KC]);
    const size_t row_bytes = c->q8 ? (size_t)(kv_dim(c) / 32) * Q8_BLOCK : (size_t)kv_dim(c) * 4;
    for (unsigned i = 0; i < t->n; i++) {
        const unsigned char *at = kc + t->slot[i] * slot_bytes(c) + t->pos[i] * row_bytes;
        unsigned same = 1;
        for (size_t j = 0; j < row_bytes; j++) same &= at[j] == 0xc3;
        if (same) fail("a row's K was not written");
    }
    free(kc);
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
    compare_all(cur, &d1, cur, &d2, &h, "rows kernel with shifts", label);
    release(&d1); release(&d2);
    free_host(&h);
    g_cases++;
}
static void check_verify(Side *ref, Side *cur, const Cfg *c, unsigned T, unsigned base) {
    Host h;
    make_host(&h, c, T);
    Dev d0 = upload(ref, &h), d1 = upload(cur, &h);
    CudaCmd *cmd = cuda_begin_command(ref->ctx);
    record_verify(cmd, ref, &d0, c, T, base);
    cuda_commit_and_wait(cmd);
    cmd = cuda_begin_command(cur->ctx);
    record_verify(cmd, cur, &d1, c, T, base);
    cuda_commit_and_wait(cmd);
    free_views();
    if (*cuda_last_error()) fail("verify launch");
    char label[64];
    snprintf(label, sizeof label, "verify %s T=%u at %u", c->q8 ? "Q8" : "F32", T, base);
    compare_all(ref, &d0, cur, &d1, &h, "this tree's one-row kernel", label);
    release(&d0); release(&d1);
    free_host(&h);
    g_cases++;
}

static Rows rows_of(unsigned n, const unsigned *row, const unsigned *slot, const unsigned *pos) {
    Rows t;
    memset(&t, 0, sizeof t);
    t.n = n;
    for (unsigned i = 0; i < n; i++) { t.row[i] = row[i]; t.slot[i] = slot[i]; t.pos[i] = pos[i]; }
    return t;
}

static double time_us(Side *sd, const Cfg *c, const Rows *t, int rows) {
    enum { LAYERS = 4, CALLS = 200 };
    Host h;
    make_host(&h, c, c->B);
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

    // Qwen4's heads and a full-rotation shape; each cache at its slot sizes.
    static const unsigned shapes[2][4] = {{256, 16, 2, 64}, {128, 8, 4, 128}};
    for (unsigned sh = 0; sh < 2; sh++)
        for (unsigned q8 = 0; q8 < 2; q8++) {
            const unsigned *s = shapes[sh];
            const unsigned ctx = q8 ? 32768 : 12288;
            Cfg c = {s[0], s[1], s[2], s[3], ctx, 8, 8, q8};
            static const unsigned all_r[] = {0, 1, 2, 3, 4, 5, 6, 7}, all_s[] = {5, 2, 7, 0, 3, 6, 1, 4};
            const unsigned all_p[] = {0, 1, 2051, ctx - 1, 4095, 777, ctx / 2, 31};
            Rows t = rows_of(8, all_r, all_s, all_p);
            check(&ref, &cur, &c, &t, "8 rows, 8 slots");
            // A slot's two rows at consecutive positions, out of order.
            static const unsigned two_r[] = {3, 0, 6, 1, 5, 2}, two_s[] = {4, 4, 1, 0, 7, 1};
            const unsigned two_p[] = {9001, 9000, 300, ctx - 2, 12, 301};
            t = rows_of(6, two_r, two_s, two_p);
            check(&ref, &cur, &c, &t, "repeated slots");
            static const unsigned one_r[] = {6}, one_s[] = {7};
            const unsigned one_p[] = {ctx - 1};
            t = rows_of(1, one_r, one_s, one_p);
            check(&ref, &cur, &c, &t, "1 of 8 rows");
        }
    // Q8 at two slots of 131,072, positions past 65,536.
    {
        Cfg c = {256, 16, 2, 64, 131072, 2, 2, 1};
        static const unsigned r[] = {1, 0}, s[] = {0, 1};
        const unsigned p[] = {131071, 70001};
        Rows t = rows_of(2, r, s, p);
        check(&ref, &cur, &c, &t, "2 slots of 131,072");
    }
    // Verify's rows through this tree's one-row kernels.
    for (unsigned q8 = 0; q8 < 2; q8++)
        for (unsigned T = 1; T <= 5; T += 2) {
            Cfg c = {256, 16, 2, 64, 12288, 1, T, q8};
            check_verify(&ref, &cur, &c, T, 0);
            check_verify(&ref, &cur, &c, T, 12288 - T);
            check_verify(&ref, &cur, &c, T, 4093);
        }
    printf("PASS: %u cases; the rows kernels' and this tree's one-row kernels' queries, gates, K and V rows and caches "
           "match the reference's one-row launches word for word\n", g_cases);

    printf("\nmicroseconds per layer, Qwen4's shape, 8 rows of 8 slots:\n");
    printf("cache  one-row launches -> rows kernel\n");
    for (unsigned q8 = 0; q8 < 2; q8++) {
        Cfg c = {256, 16, 2, 64, q8 ? 32768 : 12288, 8, 8, q8};
        static const unsigned r[] = {0, 1, 2, 3, 4, 5, 6, 7}, s[] = {0, 1, 2, 3, 4, 5, 6, 7};
        const unsigned p[] = {4100, 4137, 4174, 4211, 12000, 12037, 12074, 12111};
        Rows t = rows_of(8, r, s, p);
        const double one = time_us(&cur, &c, &t, 0), rows = time_us(&cur, &c, &t, 1);
        printf("%-5s  %8.1f -> %8.1f  (%.2fx)\n", q8 ? "Q8" : "F32", one, rows, one / rows);
    }
    return 0;
}
