// Run only on a GPU test host. No model is loaded.
// git show <reference>:src/shaders/cuda/kernels.cu > /tmp/zinc-verify-reference.cu
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_verify_folds.c
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-verify-folds
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-verify-folds /tmp/zinc-verify-reference.cu
//
// The launches a Qwen4 verify (and a slot batch) drops, against the
// reference's kernels as the verify recorded them. Every output word must
// match.
//
// 1. Q, K and V in one dmmv_multi4_btok<T> launch (dmmv_multi4_btok8_x4 at 8
//    rows), rows {2 * q_dim, kv_dim, kv_dim, 0} and {0, kv_dim, kv_dim, 0}
//    (a catch-up's K and V), against the reference's Q as dmmv_q8_0_btok<T>_r4
//    (dmmv_q8_0_btok8_r4x4 at 8 rows) and K and V as dmmv_q8_0_btok<T> at 64
//    threads; both with and without the _tr reductions, T = 2..8.
// 2. naive_attention_gate (and its Q8-cache twin) over T verify rows, against
//    the reference's naive_attention and then sigmoid_mul over [T, q_dim] at
//    64 threads. Rows up to 8,192 keys, sinks on and off, gates of either
//    sign, zero and past sigmoid's saturation. This tree's naive_attention
//    also runs against the reference's, since its body gained the gate.
// 3. attention_split_combine_gate (the _ahead form and the plain one) over
//    verify rows from row0 > 0, against the reference's combine and then
//    sigmoid_mul.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { HD = 256, NH = 16, NKV = 2, QD = HD * NH, KVD = HD * NKV, EMBD = 2048, SINK_LAYERS = 4, MAX_KEYS = 8192 + 8 };
typedef struct { unsigned M, K, a_offset, x_offset, y_offset, acc_mode; } DmmvPush;
typedef struct { unsigned K, rows[4], types[4]; } MultiPush;
typedef struct { unsigned head_dim, n_heads, n_kv_heads, seq_len, attn_scale_bits, sink_offset; } AttnPush;
typedef struct {
    unsigned head_dim, n_heads, n_kv_heads, seq_len, attn_scale_bits, sink_offset, chunk, splits;
    unsigned row_block_keys, row_max_splits, row0, list_stride;
} SplitPush;
typedef struct { unsigned N; } SigPush;
typedef struct { float scale; signed char values[32]; } KvQ8;
_Static_assert(sizeof(KvQ8) == 36, "Host KV block ABI");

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
    fclose(f);
    s[n] = 0;
    return s;
}
static void *host(size_t bytes) {
    void *p = malloc(bytes ? bytes : 1);
    if (!p) fail("host allocation");
    return p;
}
static uint64_t g_rng = 0x3c6ef372fe94f82bull;
static uint32_t rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 32);
}
static float normal(void) {
    float u = ((float)rnd() + 1.0f) / 4294967296.0f, v = (float)rnd() / 4294967296.0f;
    return sqrtf(-2.0f * logf(u)) * cosf(6.2831853f * v);
}
static unsigned short half_bits(float f) {
    // Normal-range halves only (the weights' scales here are 2^-10 .. 2^-4).
    uint32_t u;
    memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u, e = ((u >> 23) & 0xffu) - 112u, m = (u >> 13) & 0x3ffu;
    return (unsigned short)(sign | (e << 10) | m);
}

// One context per kernel source (the shim compiles one module per context);
// both run on device 0, so they share the buffers, and every launch waits.
typedef struct { CudaCtx *ctx; const char *src; } Side;
typedef struct { CudaCtx *ctx; CudaPipe *p; } Kernel;
static Side g_ref, g_cur;
static CudaCtx *g_ctx; // uploads and downloads
static unsigned g_cases;
static Kernel pipe(Side side, const char *name) {
    CudaPipe *p = cuda_create_pipeline(side.ctx, side.src, name, NULL, 0);
    if (!p) { fprintf(stderr, "compile %s\n", name); fail("compile"); }
    return (Kernel){side.ctx, p};
}
static CudaBuf *buf_from(const void *data, size_t bytes) {
    CudaBuf *b = cuda_create_buffer(g_ctx, bytes);
    if (!b) fail("device allocation");
    cuda_upload(g_ctx, b, data, bytes);
    return b;
}
static CudaBuf *poisoned(size_t bytes) {
    void *p = host(bytes);
    memset(p, 0xa5, bytes);
    CudaBuf *b = buf_from(p, bytes);
    free(p);
    return b;
}
static void same_words(const CudaBuf *x, const CudaBuf *y, size_t offset, size_t bytes, const char *label) {
    uint32_t *a = host(offset + bytes), *b = host(offset + bytes);
    cuda_download(g_ctx, (CudaBuf *)x, a, offset + bytes);
    cuda_download(g_ctx, (CudaBuf *)y, b, offset + bytes);
    size_t nonzero = 0;
    for (size_t i = offset / 4; i < (offset + bytes) / 4; i++) {
        if (a[i] != b[i]) {
            fprintf(stderr, "FAIL [%s] word %zu: %08x against %08x\n", label, i, a[i], b[i]);
            exit(1);
        }
        nonzero += a[i] != 0u && a[i] != 0xa5a5a5a5u;
    }
    if (nonzero == 0) { fprintf(stderr, "FAIL [%s] no output written\n", label); exit(1); }
    free(a); free(b);
    g_cases++;
}
static void run(Kernel k, unsigned gx, unsigned gy, unsigned block, CudaBuf **bufs, uint32_t n, const void *push, size_t size, uint32_t smem) {
    const uint32_t g[3] = {gx, gy, 1}, b[3] = {block, 1, 1};
    CudaCmd *cmd = cuda_begin_command(k.ctx);
    cuda_dispatch(cmd, k.p, g, b, bufs, n, push, size, smem);
    cuda_commit_and_wait(cmd);
    if (*cuda_last_error()) fail("launch");
}

// ---- 1. Q, K and V in one launch ------------------------------------------
static CudaBuf *q8_weights(unsigned rows) {
    const size_t bpr = EMBD / 32, bytes = (size_t)rows * bpr * 34;
    unsigned char *w = host(bytes);
    for (size_t i = 0; i < (size_t)rows * bpr; i++) {
        unsigned char *blk = w + i * 34;
        const unsigned short h = half_bits(ldexpf(1.0f + (float)(rnd() % 1024) / 1024.0f, -10 + (int)(rnd() % 7)) * ((rnd() & 1) ? -1.0f : 1.0f));
        blk[0] = (unsigned char)h;
        blk[1] = (unsigned char)(h >> 8);
        for (int j = 0; j < 32; j++) blk[2 + j] = (unsigned char)(signed char)((int)(rnd() % 255) - 127);
    }
    CudaBuf *b = buf_from(w, bytes);
    free(w);
    return b;
}
static void check_qkv(unsigned T, int tr, int lds, CudaBuf *wq, CudaBuf *wk, CudaBuf *wv) {
    float *x = host((size_t)T * EMBD * 4);
    for (size_t i = 0; i < (size_t)T * EMBD; i++) x[i] = normal();
    CudaBuf *xb = buf_from(x, (size_t)T * EMBD * 4);
    free(x);
    char name[64], label[96];
    // The reference's launches, as gemmDispatchPrefillImpl recorded them.
    CudaBuf *rq = poisoned((size_t)T * 2 * QD * 4), *rk = poisoned((size_t)T * KVD * 4), *rv = poisoned((size_t)T * KVD * 4);
    if (lds) snprintf(name, sizeof name, "dmmv_q8_0_btok8_r4x4");
    else snprintf(name, sizeof name, "dmmv_q8_0_btok%u_r4%s", T, tr ? "_tr" : "");
    Kernel pq = pipe(g_ref, name);
    snprintf(name, sizeof name, "dmmv_q8_0_btok%u%s", T, tr ? "_tr" : "");
    Kernel pkv = pipe(g_ref, name);
    DmmvPush dq = {2 * QD, EMBD, 0, 0, 0, 0}, dkv = {KVD, EMBD, 0, 0, 0, 0};
    CudaBuf *aq[] = {wq, xb, rq}, *ak[] = {wk, xb, rk}, *av[] = {wv, xb, rv};
    if (lds) run(pq, 2 * QD / 16, 1, 256, aq, 3, &dq, sizeof dq, 0);
    else run(pq, 2 * QD / 4, 1, 64, aq, 3, &dq, sizeof dq, 0);
    run(pkv, KVD, 1, 64, ak, 3, &dkv, sizeof dkv, 0);
    run(pkv, KVD, 1, 64, av, 3, &dkv, sizeof dkv, 0);
    // This tree's one launch, both shapes.
    for (int kv_only = 0; kv_only < 2; kv_only++) {
        CudaBuf *cq = poisoned((size_t)T * 2 * QD * 4), *ck = poisoned((size_t)T * KVD * 4), *cv = poisoned((size_t)T * KVD * 4);
        MultiPush mp = {EMBD, {kv_only ? 0u : 2u * QD, KVD, KVD, 0}, {0, 0, 0, 0}};
        const unsigned blocks4 = (mp.rows[0] + mp.rows[1] + mp.rows[2]) / 4;
        CudaBuf *am[] = {wq, wk, wv, wv, xb, cq, ck, cv, cv};
        if (lds) {
            run(pipe(g_cur, "dmmv_multi4_btok8_x4"), (blocks4 + 3) / 4, 1, 256, am, 9, &mp, sizeof mp, 0);
        } else {
            snprintf(name, sizeof name, "dmmv_multi4_btok%u%s", T, tr ? "_tr" : "");
            run(pipe(g_cur, name), blocks4, 1, 64, am, 9, &mp, sizeof mp, 0);
        }
        snprintf(label, sizeof label, "QKV T=%u%s%s%s", T, tr ? " tr" : "", lds ? " lds" : "", kv_only ? " K/V only" : "");
        if (!kv_only) same_words(rq, cq, 0, (size_t)T * 2 * QD * 4, label);
        same_words(rk, ck, 0, (size_t)T * KVD * 4, label);
        same_words(rv, cv, 0, (size_t)T * KVD * 4, label);
        cuda_free_buffer(cq); cuda_free_buffer(ck); cuda_free_buffer(cv);
    }
    cuda_free_buffer(rq); cuda_free_buffer(rk); cuda_free_buffer(rv); cuda_free_buffer(xb);
}

// ---- 2. naive verify rows with the gate -----------------------------------
static float *make_gate(size_t n) {
    float *g = host(n * 4);
    for (size_t i = 0; i < n; i++) {
        const uint32_t pick = rnd() % 64;
        g[i] = pick == 0 ? 0.0f : pick == 1 ? 100.0f : pick == 2 ? -100.0f : pick == 3 ? -0.0f : 3.0f * normal();
    }
    return g;
}
static CudaBuf *g_kf, *g_vf, *g_kq, *g_vq;
static void make_cache(void) {
    const size_t n = (size_t)MAX_KEYS * KVD;
    float *kf = host(n * 4), *vf = host(n * 4);
    KvQ8 *kq = host(n / 32 * sizeof(KvQ8)), *vq = host(n / 32 * sizeof(KvQ8));
    for (size_t b = 0; b < n / 32; b++) {
        kq[b].scale = 0.02f + 0.01f * (float)(rnd() % 16);
        vq[b].scale = 0.02f + 0.01f * (float)(rnd() % 16);
        for (int j = 0; j < 32; j++) {
            kq[b].values[j] = (signed char)((int)(rnd() % 255) - 127);
            vq[b].values[j] = (signed char)((int)(rnd() % 255) - 127);
            kf[b * 32 + j] = 0.5f * normal();
            vf[b * 32 + j] = normal();
        }
    }
    g_kf = buf_from(kf, n * 4); g_vf = buf_from(vf, n * 4);
    g_kq = buf_from(kq, n / 32 * sizeof(KvQ8)); g_vq = buf_from(vq, n / 32 * sizeof(KvQ8));
    free(kf); free(vf); free(kq); free(vq);
}
static void check_naive(int q8, unsigned base, unsigned T, int sink) {
    const size_t on = (size_t)T * QD;
    float *q = host(on * 4), *gate = make_gate(on), sinks[SINK_LAYERS * NH];
    for (size_t i = 0; i < on; i++) q[i] = normal();
    for (unsigned i = 0; i < SINK_LAYERS * NH; i++) sinks[i] = sink ? normal() : NAN;
    CudaBuf *qb = buf_from(q, on * 4), *gb = buf_from(gate, on * 4), *sb = buf_from(sinks, sizeof sinks);
    CudaBuf *k = q8 ? g_kq : g_kf, *v = q8 ? g_vq : g_vf;
    const AttnPush ap = {HD, NH, NKV, base + 1, 0, (base % SINK_LAYERS) * NH};
    const uint32_t smem = (base + T) * 4;
    CudaBuf *ref = poisoned(on * 4), *plain = poisoned(on * 4), *fused = poisoned(on * 4);
    CudaBuf *a0[] = {qb, k, v, sb, ref};
    run(pipe(g_ref, q8 ? "naive_attention_q8kv" : "naive_attention"), NH, T, 256, a0, 5, &ap, sizeof ap, smem);
    const SigPush sp = {(unsigned)on};
    CudaBuf *a1[] = {ref, gb, ref};
    run(pipe(g_ref, "sigmoid_mul"), (unsigned)((on + 63) / 64), 1, 64, a1, 3, &sp, sizeof sp, 0);
    CudaBuf *a2[] = {qb, k, v, sb, plain};
    run(pipe(g_cur, q8 ? "naive_attention_q8kv" : "naive_attention"), NH, T, 256, a2, 5, &ap, sizeof ap, smem);
    run(pipe(g_cur, "sigmoid_mul"), (unsigned)((on + 63) / 64), 1, 64, (CudaBuf *[]){plain, gb, plain}, 3, &sp, sizeof sp, 0);
    CudaBuf *a3[] = {qb, k, v, sb, gb, fused};
    run(pipe(g_cur, q8 ? "naive_attention_gate_q8kv" : "naive_attention_gate"), NH, T, 256, a3, 6, &ap, sizeof ap, smem);
    char label[96];
    snprintf(label, sizeof label, "naive %s base %u T %u sinks %s", q8 ? "q8" : "f32", base, T, sink ? "on" : "off");
    same_words(ref, plain, 0, on * 4, label);
    same_words(ref, fused, 0, on * 4, label);
    cuda_free_buffer(ref); cuda_free_buffer(plain); cuda_free_buffer(fused);
    cuda_free_buffer(qb); cuda_free_buffer(gb); cuda_free_buffer(sb);
    free(q); free(gate);
}

// ---- 3. split rows' combine with the gate ---------------------------------
static void check_combine(const char *gated_name, unsigned rows, unsigned row0, unsigned seq_len) {
    const unsigned total = row0 + rows, stride = 256;
    const size_t pn = (size_t)total * NH * stride * (HD + 2), on = (size_t)total * QD;
    float *part = host(pn * 4), *gate = make_gate(on), sinks[SINK_LAYERS * NH];
    for (size_t i = 0; i < (size_t)total * NH * stride; i++) {
        float *s = part + i * (HD + 2);
        for (unsigned j = 0; j < HD; j++) s[j] = 3.0f * normal();
        s[HD] = 4.0f * normal();
        s[HD + 1] = 1.0f + 20.0f * (float)rnd() / 4294967296.0f;
    }
    for (unsigned i = 0; i < SINK_LAYERS * NH; i++) sinks[i] = normal();
    CudaBuf *pb = buf_from(part, pn * 4), *gb = buf_from(gate, on * 4), *sb = buf_from(sinks, sizeof sinks);
    SplitPush p;
    memset(&p, 0, sizeof p);
    p.head_dim = HD; p.n_heads = NH; p.n_kv_heads = NKV; p.seq_len = seq_len; p.splits = stride;
    p.row_block_keys = 16; p.row_max_splits = 256; p.row0 = row0; p.sink_offset = NH;
    CudaBuf *ref = poisoned(on * 4), *fused = poisoned(on * 4);
    CudaBuf *a0[] = {pb, sb, ref};
    run(pipe(g_ref, "attention_split_combine"), NH, rows, 256, a0, 3, &p, sizeof p, 0);
    const SigPush sp = {(unsigned)on};
    CudaBuf *a1[] = {ref, gb, ref};
    run(pipe(g_ref, "sigmoid_mul"), (unsigned)((on + 63) / 64), 1, 64, a1, 3, &sp, sizeof sp, 0);
    CudaBuf *a2[] = {pb, sb, gb, fused};
    run(pipe(g_cur, gated_name), NH, rows, 256, a2, 4, &p, sizeof p, 0);
    char label[128];
    snprintf(label, sizeof label, "%s rows %u from %u at %u", gated_name, rows, row0, seq_len);
    // Rows before row0 belong to another launch (the naive rows).
    same_words(ref, fused, (size_t)row0 * QD * 4, (size_t)rows * QD * 4, label);
    cuda_free_buffer(ref); cuda_free_buffer(fused);
    cuda_free_buffer(pb); cuda_free_buffer(gb); cuda_free_buffer(sb);
    free(part); free(gate);
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "Pass the reference kernel source path.\n"); return 2; }
    g_cur.src = source("src/shaders/cuda/kernels.cu");
    g_ref.src = source(argv[1]);
    g_ref.ctx = cuda_init(0);
    g_cur.ctx = cuda_init(0);
    if (!g_ref.ctx || !g_cur.ctx) fail("GPU init");
    g_ctx = g_cur.ctx;

    CudaBuf *wq = q8_weights(2 * QD), *wk = q8_weights(KVD), *wv = q8_weights(KVD);
    for (unsigned T = 2; T <= 8; T++)
        for (int tr = 0; tr < 2; tr++) check_qkv(T, tr, 0, wq, wk, wv);
    // 8 rows over activations in LDS (ZINC_BTOK_LDS): the K and V reference
    // launches are as above.
    check_qkv(8, 0, 1, wq, wk, wv);
    check_qkv(8, 1, 1, wq, wk, wv);

    make_cache();
    static const unsigned bases[][2] = {{0, 2}, {8, 4}, {100, 4}, {248, 8}, {251, 5}, {1000, 3}, {7000, 4}, {8184, 8}};
    for (int q8 = 0; q8 < 2; q8++)
        for (unsigned i = 0; i < sizeof bases / sizeof bases[0]; i++)
            for (int sink = 0; sink < 2; sink++) check_naive(q8, bases[i][0], bases[i][1], sink);

    static const char *combines[] = {"attention_split_combine_gate_ahead", "attention_split_combine_gate"};
    for (int c = 0; c < 2; c++) {
        check_combine(combines[c], 4, 0, 4096);
        check_combine(combines[c], 1, 7, 256);
        check_combine(combines[c], 3, 2, 300);
        check_combine(combines[c], 8, 1, 2051);
        check_combine(combines[c], 5, 3, 120170);
    }
    printf("PASS: %u checks; the verify's one Q/K/V launch and its gated attention match the reference's launches word for word\n", g_cases);
    return 0;
}
