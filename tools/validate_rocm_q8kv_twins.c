// GPU test host only; no model is loaded.
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_q8kv_twins.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-q8kv-twins
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-q8kv-twins
// The kernels that read Qwen4's Q8 KV cache (ZINC_KV_CACHE=q8) are templates
// shared with their F32-cache twins: decode and verify-row attention, split-key
// attention, the QSA key-list forms of both, the BLAS path's F16 tile prepare
// and QSA's F16 staging. Each pair runs here on one cache: the production
// writer's Q8 blocks for the Q8 kernel, and the values those blocks decode to
// for the F32 kernel. The pair must produce the same bytes, with one allowed
// exception: an F16 copy may be one F16 step apart where the F32 twin rounds
// the decoded value twice (to F32, then to F16). The Q8 kernel's value must
// then be the one nearer the exact product of scale and int8. Attention outputs
// are also checked against double-precision CPU math and the F16 copies
// against the decoded values, so a pair that is wrong the same way fails too.
// Block-sparse prefill attention reads the cache itself by default
// (qwen4_qsa_attention_f32kv and _q8kv): for each cache format it must give
// the bytes qwen4_qsa_attention gives over that format's F16 staging. Its
// tile lists built a mask word at a time (qwen4_qsa_tile_list_words) must be
// qwen4_qsa_tile_list's, and its pipelined and per-wave-skip kernels (_pipe,
// _skip) must give the plain kernel's bytes, for each source. The own-block
// order's lists (qwen4_qsa_tile_list_quarters) must hold the same entries
// in another order, and the skip kernel over them must stay within 4e-3 of
// the plain kernel (its rounding changes with the order; the largest
// difference is printed).
// A prompt chunk runs qwen4_attn_front_kv_q8 and qwen4_qsa_attention_fused_q8kv
// instead of qwen_norm_rope_qkv_q8, the skip kernel, sigmoid_mul and
// f32_to_f16: the cache rows and the F16 outputs must be the same bytes.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// POSITIONS passes 2^16 blocks of 4 keys, so the tile lists' 32-bit block
// indices are exercised past 262,144 tokens.
enum { HD = 256, HEADS = 16, KV_HEADS = 2, STRIDE = HD * KV_HEADS, POSITIONS = 266240 };
typedef struct { float scale; signed char values[32]; } KvQ8;
_Static_assert(sizeof(KvQ8) == 36, "Host KV block ABI");
typedef struct { unsigned dimensions, base, rows; } KvBatch;
typedef struct { unsigned hd, heads, kv_heads, seq, scale, sink; } AttnPush;
typedef struct { unsigned hd, heads, kv_heads, seq, scale, sink, chunk, splits, row_block_keys, row_max_splits, row0, list_stride; } SplitPush;
typedef struct { unsigned hd, heads, kv_heads, rows, scale, sink, base, start, keys; } BlasPush;
typedef struct { unsigned blocks, kv_heads; } StagePush;
typedef struct { unsigned T, base, kpool, n_top, words, stride, use_mask; } TileListPush;
typedef struct { unsigned T, base, heads, kv_heads, stride, scale, sink; } QsaAttnPush;
typedef struct { QsaAttnPush a; float eps; } QsaAttnFusedPush;
typedef struct { unsigned head_dim; float eps; unsigned rope_dim, n_head, n_kv_head, position, shift; } QkvQ8Push;
typedef struct { float eps; unsigned position, shift; } FrontKvPush;

static CudaCtx *ctx;
static char *src;
static unsigned cases;
static float *kf, *vf;                 // the values the Q8 blocks decode to, [POSITIONS, STRIDE]
static KvQ8 *kq, *vq;                  // the writer's blocks
static size_t double_rounded;          // F16 copies one step apart, Q8 nearer the exact value
static CudaBuf *k32, *v32, *k8, *v8;   // the same cache as F32 and as the writer's Q8 blocks
static float sinks[HEADS];
static CudaBuf *sink_buf;
static uint32_t rng = 0x5eed1234;

static float random_value(void) {
    rng = rng * 1664525u + 1013904223u;
    return (float)((rng >> 8) & 0xffffff) / 8388608.0f - 1.0f;
}
static void fail(const char *what) {
    fprintf(stderr, "FAIL: %s\n", what);
    exit(1);
}
static void *allocate(size_t n) {
    void *p = malloc(n);
    if (!p) fail("host allocation");
    return p;
}
static char *source(void) {
    FILE *f = fopen("src/shaders/cuda/kernels.cu", "rb");
    if (!f || fseek(f, 0, SEEK_END)) fail("open kernel source");
    long n = ftell(f);
    if (n < 0 || fseek(f, 0, SEEK_SET)) fail("kernel source size");
    char *s = allocate((size_t)n + 1);
    if (fread(s, 1, (size_t)n, f) != (size_t)n) fail("read kernel source");
    fclose(f);
    s[n] = 0;
    return s;
}
static CudaBuf *buffer(size_t n) {
    CudaBuf *b = cuda_create_buffer(ctx, n);
    if (!b) fail("device allocation");
    return b;
}
static CudaBuf *upload(const void *p, size_t n) {
    CudaBuf *b = buffer(n);
    cuda_upload(ctx, b, p, n);
    if (cuda_execution_failed(ctx)) fail("upload");
    return b;
}
static void download(CudaBuf *b, void *p, size_t n) {
    cuda_download(ctx, b, p, n);
    if (cuda_execution_failed(ctx)) fail("download");
}
static CudaPipe *pipeline(const char *name) {
    CudaPipe *p = cuda_create_pipeline(ctx, src, name, NULL, 0);
    if (!p) fail(name);
    return p;
}
static void run_threads(unsigned threads, CudaPipe *p, unsigned gx, unsigned gy, unsigned gz, CudaBuf **args, unsigned n,
                        const void *push, size_t push_size, unsigned shared) {
    unsigned grid[] = {gx, gy, gz}, block[] = {threads, 1, 1};
    CudaCmd *cmd = cuda_begin_command(ctx);
    if (!cmd) fail("command begin");
    cuda_dispatch(cmd, p, grid, block, args, n, push, push_size, shared);
    cuda_commit_and_wait(cmd);
    if (cuda_execution_failed(ctx)) fail("kernel launch");
}
static void run(CudaPipe *p, unsigned gx, unsigned gy, unsigned gz, CudaBuf **args, unsigned n,
                const void *push, size_t push_size, unsigned shared) {
    run_threads(256, p, gx, gy, gz, args, n, push, push_size, shared);
}
static float half_to_float(uint16_t h) {
    const unsigned sign = h >> 15, exponent = (h >> 10) & 31u, mantissa = h & 1023u;
    float value;
    if (exponent == 0) value = ldexpf((float)mantissa, -24);
    else if (exponent == 31) value = mantissa ? NAN : INFINITY;
    else value = ldexpf((float)(mantissa | 1024u), (int)exponent - 25);
    return sign ? -value : value;
}

// The production writer quantizes the cache; the host keeps what it decodes to.
// Block 0 is zero, block 1 tiny and block 2 holds one large outlier.
static void make_cache(void) {
    const size_t n = (size_t)POSITIONS * STRIDE, blocks = n / 32;
    float *k = allocate(n * 4), *v = allocate(n * 4);
    for (size_t i = 0; i < n; i++) { k[i] = random_value(); v[i] = random_value(); }
    for (unsigned j = 0; j < 32; j++) { k[j] = v[j] = 0.0f; k[32 + j] *= 1e-20f; v[32 + j] *= 1e-20f; }
    k[64] = 100.0f; v[64] = -100.0f;
    CudaBuf *kr = upload(k, n * 4), *vr = upload(v, n * 4);
    k8 = buffer(blocks * sizeof(KvQ8));
    v8 = buffer(blocks * sizeof(KvQ8));
    KvBatch pc = {STRIDE, 0, POSITIONS};
    const unsigned rows_per_grid = 4096;
    unsigned grid[] = {(STRIDE + 63) / 64, rows_per_grid, (POSITIONS + rows_per_grid - 1) / rows_per_grid}, threads[] = {64, 1, 1};
    CudaBuf *args[] = {kr, k8, vr, v8};
    CudaCmd *cmd = cuda_begin_command(ctx);
    cuda_dispatch(cmd, pipeline("kv_cache_write_batched_q8"), grid, threads, args, 4, &pc, sizeof pc, 0);
    cuda_commit_and_wait(cmd);
    if (cuda_execution_failed(ctx)) fail("KV quantization");
    kq = allocate(blocks * sizeof(KvQ8));
    vq = allocate(blocks * sizeof(KvQ8));
    for (unsigned side = 0; side < 2; side++) {
        float *values = side ? v : k;
        KvQ8 *q = side ? vq : kq;
        download(side ? v8 : k8, q, blocks * sizeof(KvQ8));
        for (size_t b = 0; b < blocks; b++) {
            float maximum = 0;
            for (unsigned j = 0; j < 32; j++) maximum = fmaxf(maximum, fabsf(values[b * 32 + j]));
            for (unsigned j = 0; j < 32; j++) {
                const float decoded = q[b].scale * q[b].values[j];
                if (q[b].values[j] == -128 || fabsf(decoded - values[b * 32 + j]) > maximum / 254.0f + 1e-6f * fmaxf(maximum, 1e-20f))
                    fail("KV rounding bound");
                values[b * 32 + j] = decoded;
            }
        }
    }
    kf = k; vf = v;
    k32 = upload(kf, n * 4);
    v32 = upload(vf, n * 4);
    cuda_free_buffer(kr);
    cuda_free_buffer(vr);
    for (unsigned h = 0; h < HEADS; h++) sinks[h] = h % 2 ? NAN : -0.25f;
    sink_buf = upload(sinks, sizeof sinks);
}

static void same_bytes(const char *what, const float *a, const float *b, size_t bytes) {
    if (!memcmp(a, b, bytes)) return;
    size_t differ = 0, first = 0;
    double worst = 0;
    for (size_t i = 0; i < bytes / 4; i++) {
        if (memcmp(a + i, b + i, 4)) {
            if (!differ) first = i;
            differ++;
            worst = fmax(worst, fabs((double)a[i] - b[i]));
        }
    }
    fprintf(stderr, "%s: %zu of %zu values differ, first at %zu, max abs diff %.3g\n", what, differ, bytes / 4, first, worst);
    fail("kernel differs from its twin");
}

static void close_value(double expected, float actual) {
    if (!isfinite(actual) || fabs(expected - actual) > 0.0003 * (1 + fabs(expected))) {
        fprintf(stderr, "expected=%.12g actual=%.9g\n", expected, actual);
        fail("numerical reference");
    }
}
// One query row (HEADS x HD) over cache positions keys[0..n), or 0..n when keys is NULL.
static void reference(const float *q, const unsigned *keys, unsigned n, const float *out) {
    const double scale = 1.0 / sqrt((double)HD);
    double *s = allocate((size_t)n * sizeof(double));
    for (unsigned h = 0; h < HEADS; h++) {
        const unsigned kh = h / (HEADS / KV_HEADS);
        double m = -INFINITY;
        for (unsigned i = 0; i < n; i++) {
            const float *kr = kf + (size_t)(keys ? keys[i] : i) * STRIDE + (size_t)kh * HD;
            double dot = 0;
            for (unsigned d = 0; d < HD; d++) dot += (double)q[(size_t)h * HD + d] * kr[d];
            s[i] = dot * scale;
            m = fmax(m, s[i]);
        }
        if (!isnan(sinks[h])) m = fmax(m, sinks[h]);
        double sum = isnan(sinks[h]) ? 0 : exp(sinks[h] - m);
        for (unsigned i = 0; i < n; i++) { s[i] = exp(s[i] - m); sum += s[i]; }
        for (unsigned d = 0; d < HD; d++) {
            double acc = 0;
            for (unsigned i = 0; i < n; i++) acc += s[i] * vf[(size_t)(keys ? keys[i] : i) * STRIDE + (size_t)kh * HD + d];
            close_value(acc / sum, out[(size_t)h * HD + d]);
        }
    }
    free(s);
}
static float *random_rows(unsigned rows) {
    float *q = allocate((size_t)rows * HEADS * HD * 4);
    for (size_t i = 0; i < (size_t)rows * HEADS * HD; i++) q[i] = random_value();
    return q;
}
// A QSA-like key list: list[0] = n, then n ascending cache positions, a few
// dropped from each run of 8 so the list is not a plain prefix.
static unsigned *key_list(unsigned n) {
    unsigned *list = allocate(((size_t)n + 1) * 4), key = 0;
    list[0] = n;
    for (unsigned i = 0; i < n; i++, key++) {
        if (key % 8 == 3 || key % 8 == 6) key++;
        if (key >= POSITIONS) fail("key list too long");
        list[1 + i] = key;
    }
    return list;
}

// Decode (rows = 1) and speculative-verify rows: row r attends seq + r keys.
static void naive(unsigned seq, unsigned rows) {
    static CudaPipe *f, *q8;
    if (!f) { f = pipeline("naive_attention"); q8 = pipeline("naive_attention_q8kv"); }
    const size_t out_bytes = (size_t)rows * HEADS * HD * 4;
    float *q = random_rows(rows), *a = allocate(out_bytes), *b = allocate(out_bytes);
    CudaBuf *qb = upload(q, out_bytes), *oa = buffer(out_bytes), *ob = buffer(out_bytes);
    AttnPush pc = {HD, HEADS, KV_HEADS, seq, 0, 0};
    const unsigned shared = (seq + rows - 1) * 4;
    run(f, HEADS, rows, 1, (CudaBuf *[]){qb, k32, v32, sink_buf, oa}, 5, &pc, sizeof pc, shared);
    run(q8, HEADS, rows, 1, (CudaBuf *[]){qb, k8, v8, sink_buf, ob}, 5, &pc, sizeof pc, shared);
    download(oa, a, out_bytes);
    download(ob, b, out_bytes);
    same_bytes("naive_attention_q8kv", a, b, out_bytes);
    for (unsigned r = 0; r < rows; r++) reference(q + (size_t)r * HEADS * HD, NULL, seq + r, a + (size_t)r * HEADS * HD);
    cuda_free_buffer(qb); cuda_free_buffer(oa); cuda_free_buffer(ob);
    free(q); free(a); free(b);
    printf("PASS naive_attention_q8kv seq=%u rows=%u\n", seq, rows);
    cases++;
}

static void naive_list(unsigned n) {
    static CudaPipe *f, *q8;
    if (!f) { f = pipeline("naive_attention_list"); q8 = pipeline("naive_attention_list_q8kv"); }
    const size_t out_bytes = (size_t)HEADS * HD * 4;
    unsigned *list = key_list(n);
    float *q = random_rows(1), *a = allocate(out_bytes), *b = allocate(out_bytes);
    CudaBuf *qb = upload(q, out_bytes), *lb = upload(list, ((size_t)n + 1) * 4), *oa = buffer(out_bytes), *ob = buffer(out_bytes);
    AttnPush pc = {HD, HEADS, KV_HEADS, 0, 0, 0};
    run(f, HEADS, 1, 1, (CudaBuf *[]){qb, k32, v32, sink_buf, oa, lb}, 6, &pc, sizeof pc, n * 8);
    run(q8, HEADS, 1, 1, (CudaBuf *[]){qb, k8, v8, sink_buf, ob, lb}, 6, &pc, sizeof pc, n * 8);
    download(oa, a, out_bytes);
    download(ob, b, out_bytes);
    same_bytes("naive_attention_list_q8kv", a, b, out_bytes);
    reference(q, list + 1, n, a);
    cuda_free_buffer(qb); cuda_free_buffer(lb); cuda_free_buffer(oa); cuda_free_buffer(ob);
    free(q); free(a); free(b); free(list);
    printf("PASS naive_attention_list_q8kv keys=%u\n", n);
    cases++;
}

static unsigned ceil_div(unsigned a, unsigned b) { return (a + b - 1) / b; }
// Split-key attention as decode (rows = 1, chunk from `keys`) and as verify rows
// (row_block_keys set: row r re-splits its own seq + r keys). With a list, the
// list holds n keys and the split shape comes from `keys` (QSA's largest list).
static void split(unsigned seq, unsigned rows, unsigned list_keys) {
    static CudaPipe *f, *q8, *fl, *q8l, *combine;
    if (!f) {
        f = pipeline("attention_split"); q8 = pipeline("attention_split_q8kv");
        fl = pipeline("attention_split_list"); q8l = pipeline("attention_split_list_q8kv");
        combine = pipeline("attention_split_combine");
    }
    const unsigned keys = list_keys ? 4 * 2048 + 3 : seq + rows - 1;
    const unsigned splits = keys / 16 < 256 ? ceil_div(keys, 16) : 256;
    SplitPush pc = {HD, HEADS, KV_HEADS, seq, 0, 0, ceil_div(keys, splits), splits, rows > 1 ? 16u : 0u, rows > 1 ? 256u : 0u, 0, 0};
    const size_t q_bytes = (size_t)rows * HEADS * HD * 4, part_bytes = (size_t)rows * HEADS * splits * (HD + 2) * 4;
    unsigned *list = list_keys ? key_list(list_keys) : NULL;
    float *q = random_rows(rows), *a = allocate(part_bytes), *b = allocate(part_bytes), *out = allocate(q_bytes);
    CudaBuf *qb = upload(q, q_bytes), *pa = buffer(part_bytes), *pb = buffer(part_bytes), *ob = buffer(q_bytes);
    CudaBuf *lb = list ? upload(list, ((size_t)list_keys + 1) * 4) : NULL;
    // Unused partial rows (splits past a row's own count) must match as well.
    cuda_upload(ctx, pa, memset(a, 0, part_bytes), part_bytes);
    cuda_upload(ctx, pb, a, part_bytes);
    if (list) {
        run(fl, KV_HEADS, splits, rows, (CudaBuf *[]){qb, k32, v32, lb, pa}, 5, &pc, sizeof pc, 0);
        run(q8l, KV_HEADS, splits, rows, (CudaBuf *[]){qb, k8, v8, lb, pb}, 5, &pc, sizeof pc, 0);
    } else {
        run(f, KV_HEADS, splits, rows, (CudaBuf *[]){qb, k32, v32, pa}, 4, &pc, sizeof pc, 0);
        run(q8, KV_HEADS, splits, rows, (CudaBuf *[]){qb, k8, v8, pb}, 4, &pc, sizeof pc, 0);
    }
    download(pa, a, part_bytes);
    download(pb, b, part_bytes);
    same_bytes(list ? "attention_split_list_q8kv" : "attention_split_q8kv", a, b, part_bytes);
    run(combine, HEADS, rows, 1, (CudaBuf *[]){pa, sink_buf, ob}, 3, &pc, sizeof pc, 0);
    download(ob, out, q_bytes);
    for (unsigned r = 0; r < rows; r++)
        reference(q + (size_t)r * HEADS * HD, list ? list + 1 : NULL, list ? list_keys : seq + r, out + (size_t)r * HEADS * HD);
    cuda_free_buffer(qb); cuda_free_buffer(pa); cuda_free_buffer(pb); cuda_free_buffer(ob);
    if (lb) cuda_free_buffer(lb);
    free(q); free(a); free(b); free(out); free(list);
    printf("PASS %s seq=%u rows=%u keys=%u splits=%u\n", list ? "attention_split_list_q8kv" : "attention_split_q8kv",
           seq, rows, list ? list_keys : keys, splits);
    cases++;
}

// The F16 copies of cache value c (side 0 K, 1 V) from the F32 twin and the Q8 kernel.
static void twin_half(uint16_t f32_twin, uint16_t q8, size_t c, unsigned side) {
    if (f32_twin == q8) return;
    const KvQ8 *b = (side ? vq : kq) + c / 32;
    const double exact = (double)b->scale * b->values[c % 32];
    const int adjacent = (f32_twin >> 15) == (q8 >> 15) && abs((int)(f32_twin & 0x7fff) - (int)(q8 & 0x7fff)) == 1;
    if (!adjacent || fabs(half_to_float(q8) - exact) > fabs(half_to_float(f32_twin) - exact)) {
        fprintf(stderr, "value %zu: exact %.12g, F32 twin %.9g, Q8 %.9g\n", c, exact, half_to_float(f32_twin), half_to_float(q8));
        fail("F16 copy differs from its F32 twin beyond double rounding");
    }
    double_rounded++;
}
static void check_half(const uint16_t *h, float expected) {
    const float x = half_to_float(*h);
    if (!(fabsf(x - expected) <= fabsf(expected) * (1.0f / 2048.0f) + 6.0e-8f)) {
        fprintf(stderr, "expected=%.9g half=%.9g\n", expected, x);
        fail("F16 copy");
    }
}

// One 1024-key tile of the BLAS path: positions start.., zero past base + rows.
static void prepare(unsigned start, unsigned base, unsigned rows) {
    static CudaPipe *f, *q8;
    if (!f) { f = pipeline("f32_attention_prepare_kv_f16"); q8 = pipeline("f32_attention_prepare_kv_f16_q8kv"); }
    const unsigned keys = 1024;
    const size_t n = (size_t)KV_HEADS * keys * HD, bytes = n * 2;
    BlasPush pc = {HD, HEADS, KV_HEADS, rows, 0, 0, base, start, keys};
    CudaBuf *ka = buffer(bytes), *va = buffer(bytes), *kb = buffer(bytes), *vb = buffer(bytes);
    const unsigned grid = (unsigned)((n / 4 + 255) / 256);
    run(f, grid, 1, 1, (CudaBuf *[]){k32, v32, ka, va}, 4, &pc, sizeof pc, 0);
    run(q8, grid, 1, 1, (CudaBuf *[]){k8, v8, kb, vb}, 4, &pc, sizeof pc, 0);
    uint16_t *a = allocate(bytes), *b = allocate(bytes);
    for (unsigned side = 0; side < 2; side++) {
        download(side ? va : ka, a, bytes);
        download(side ? vb : kb, b, bytes);
        const float *values = side ? vf : kf;
        for (size_t i = 0; i < n; i++) {
            const unsigned d = i % HD, key = (unsigned)((i / HD) % keys), h = (unsigned)(i / ((size_t)keys * HD));
            const unsigned position = start + key;
            const size_t c = (size_t)position * STRIDE + (size_t)h * HD + d;
            const int valid = position < base + rows;
            check_half(a + i, valid ? values[c] : 0.0f);
            if (valid) twin_half(a[i], b[i], c, side);
            else if (a[i] != b[i]) fail("F16 tile padding differs");
        }
    }
    cuda_free_buffer(ka); cuda_free_buffer(va); cuda_free_buffer(kb); cuda_free_buffer(vb);
    free(a); free(b);
    printf("PASS f32_attention_prepare_kv_f16_q8kv start=%u valid_to=%u (%zu double-rounded so far)\n", start, base + rows, double_rounded);
    cases++;
}

// QSA's F16 staging of blocks [0, blocks): k16 in cache layout, V per block transposed.
static void stage(unsigned blocks) {
    static CudaPipe *f, *q8;
    if (!f) { f = pipeline("qwen4_qsa_stage_kv"); q8 = pipeline("qwen4_qsa_stage_kv_q8kv"); }
    const size_t n = (size_t)blocks * 4 * STRIDE, bytes = n * 2;
    StagePush pc = {blocks, KV_HEADS};
    CudaBuf *ka = buffer(bytes), *va = buffer(bytes), *kb = buffer(bytes), *vb = buffer(bytes);
    const unsigned grid = (unsigned)(((size_t)blocks * KV_HEADS * 128 + 255) / 256);
    run(f, grid, 1, 1, (CudaBuf *[]){k32, v32, ka, va}, 4, &pc, sizeof pc, 0);
    run(q8, grid, 1, 1, (CudaBuf *[]){k8, v8, kb, vb}, 4, &pc, sizeof pc, 0);
    uint16_t *a = allocate(bytes), *b = allocate(bytes);
    for (unsigned side = 0; side < 2; side++) {
        download(side ? va : ka, a, bytes);
        download(side ? vb : kb, b, bytes);
        for (size_t i = 0; i < n; i++) {
            size_t c = i;
            if (side) {
                // vb[((block * KV_HEADS + h) * 256 + d) * 4 + j] holds V at position block * 4 + j.
                const unsigned j = i % 4, d = (unsigned)((i / 4) % 256), h = (unsigned)((i / 1024) % KV_HEADS);
                const size_t block = i / (1024 * KV_HEADS);
                c = (block * 4 + j) * STRIDE + (size_t)h * HD + d;
            }
            check_half(a + i, (side ? vf : kf)[c]);
            twin_half(a[i], b[i], c, side);
        }
    }
    cuda_free_buffer(ka); cuda_free_buffer(va); cuda_free_buffer(kb); cuda_free_buffer(vb);
    free(a); free(b);
    printf("PASS qwen4_qsa_stage_kv_q8kv blocks=%u (%zu double-rounded so far)\n", blocks, double_rounded);
    cases++;
}

// Tokens base .. base + T - 1 of block-sparse prefill attention, their tile
// lists made by qwen4_qsa_tile_list from random block selections of n_top
// blocks: the staged attention and the direct one, per cache format.
// fill: 0 selects about a quarter of the blocks, 1 none (the tile lists keep
// only what qwen4_qsa_tile_list always adds), 2 all of them.
static void qsa_direct(unsigned base, unsigned T, unsigned n_top, unsigned fill) {
    static CudaPipe *list_pipe, *stage_f, *stage_q8, *staged, *direct_f, *direct_q8;
    if (!list_pipe) {
        list_pipe = pipeline("qwen4_qsa_tile_list");
        stage_f = pipeline("qwen4_qsa_stage_kv");
        stage_q8 = pipeline("qwen4_qsa_stage_kv_q8kv");
        staged = pipeline("qwen4_qsa_attention");
        direct_f = pipeline("qwen4_qsa_attention_f32kv");
        direct_q8 = pipeline("qwen4_qsa_attention_q8kv");
    }
    if (base + T > POSITIONS) fail("QSA case past the cache");
    const unsigned tiles = ceil_div(T, 16), blocks = ceil_div(base + T, 4), words = ceil_div(blocks, 32);
    unsigned *mask = allocate((size_t)T * words * 4);
    for (size_t i = 0; i < (size_t)T * words; i++) {
        rng = rng * 1664525u + 1013904223u;
        mask[i] = fill == 0 ? rng & (rng >> 3) : fill == 1 ? 0u : 0xFFFFFFFFu;
    }
    // An entry is (block, token bits): two words.
    CudaBuf *mb = upload(mask, (size_t)T * words * 4), *lb = buffer(((size_t)tiles * blocks + 8) * 8), *cb = buffer((size_t)tiles * 4);
    TileListPush lp = {T, base, 4, n_top, words, blocks, 1};
    run(list_pipe, tiles, 1, 1, (CudaBuf *[]){mb, lb, cb}, 3, &lp, sizeof lp, 0);
    const size_t out_bytes = (size_t)T * HEADS * HD * 4, stage_bytes = (size_t)blocks * 4 * STRIDE * 2;
    float *q = random_rows(T), *a = allocate(out_bytes), *b = allocate(out_bytes);
    CudaBuf *qb = upload(q, out_bytes), *k16 = buffer(stage_bytes), *vb = buffer(stage_bytes);
    QsaAttnPush ap = {T, base, HEADS, KV_HEADS, blocks, 0, 0};
    StagePush sp = {blocks, KV_HEADS};
    const unsigned stage_grid = ceil_div(blocks * KV_HEADS * 128, 256);
    for (unsigned format = 0; format < 2; format++) {
        CudaBuf *kc = format ? k8 : k32, *vc = format ? v8 : v32;
        memset(a, 0, out_bytes);
        CudaBuf *oa = upload(a, out_bytes), *ob = upload(a, out_bytes);
        run(format ? stage_q8 : stage_f, stage_grid, 1, 1, (CudaBuf *[]){kc, vc, k16, vb}, 4, &sp, sizeof sp, 0);
        run(staged, tiles, KV_HEADS, 1, (CudaBuf *[]){qb, k16, vb, lb, cb, sink_buf, oa}, 7, &ap, sizeof ap, 0);
        run(format ? direct_q8 : direct_f, tiles, KV_HEADS, 1, (CudaBuf *[]){qb, kc, vc, lb, cb, sink_buf, ob}, 7, &ap, sizeof ap, 0);
        download(oa, a, out_bytes);
        download(ob, b, out_bytes);
        same_bytes(format ? "qwen4_qsa_attention_q8kv" : "qwen4_qsa_attention_f32kv", a, b, out_bytes);
        for (size_t i = 0; i < out_bytes / 4; i++) if (!isfinite(a[i])) fail("QSA attention output not finite");
        cuda_free_buffer(oa); cuda_free_buffer(ob);
        printf("PASS %s base=%u T=%u n_top=%u fill=%u\n", format ? "qwen4_qsa_attention_q8kv" : "qwen4_qsa_attention_f32kv", base, T, n_top, fill);
        cases++;
    }
    cuda_free_buffer(mb); cuda_free_buffer(lb); cuda_free_buffer(cb);
    cuda_free_buffer(qb); cuda_free_buffer(k16); cuda_free_buffer(vb);
    free(mask); free(q); free(a); free(b);
}

// Whether token t (position base + t) sees key block g: causal, and while it
// has more than n_top complete blocks with use_mask, selected or its tail.
static int qsa_sees(const unsigned *mask, unsigned words, unsigned base, unsigned t, unsigned n_top, unsigned use_mask, unsigned g) {
    const unsigned p = base + t, nv = (p + 1) / 4;
    if (4 * g > p) return 0;
    if (!use_mask || nv <= n_top || g >= nv) return 1;
    return (mask[(size_t)t * words + (g >> 5)] >> (g & 31u)) & 1u;
}
// The three tokens qsa_reference checks.
static void qsa_picks(unsigned T, unsigned picks[3]) {
    picks[0] = 0;
    picks[1] = T / 2;
    picks[2] = T - 1;
}
// Past 2^16 blocks, aims each checked token's query at one key in the highest
// block above 2^16 that it sees: four times that key (without the outlier
// dimension), so it takes nearly all the softmax weight and the output is
// close to its value. A block index that wraps at 2^16 then reads other keys,
// and the output misses the reference by about a value's size, far past the
// F16 rounding.
static void qsa_aim(float *q, const unsigned *mask, unsigned words, unsigned base, unsigned T, unsigned n_top, unsigned use_mask) {
    unsigned picks[3];
    qsa_picks(T, picks);
    for (unsigned i = 0; i < 3; i++) {
        const unsigned t = picks[i], p = base + t;
        unsigned g = (p + 1) / 4 - 1; // the last complete block: selected, or every block without use_mask
        while (g >= 65536 && !qsa_sees(mask, words, base, t, n_top, use_mask, g)) g--;
        if (g < 65536) fail("QSA aim: no visible block past 2^16");
        const unsigned key = 4 * g + (t & 3u) <= p ? 4 * g + (t & 3u) : 4 * g;
        for (unsigned h = 0; h < HEADS; h++) {
            const float *kr = kf + (size_t)key * STRIDE + (size_t)(h / (HEADS / KV_HEADS)) * HD;
            for (unsigned d = 0; d < HD; d++) q[((size_t)t * HEADS + h) * HD + d] = d == 64 ? 0.0f : 4.0f * kr[d];
        }
    }
}
// The largest |difference| of one query row's output (HEADS x HD) from a
// double-precision attention over cache positions keys[0..n), F32 cache,
// relative to 1 + |expected|.
static double attention_diff(const float *q, const unsigned *keys, unsigned n, const float *out) {
    const double scale = 1.0 / sqrt((double)HD);
    double *s = allocate(((size_t)n + 1) * sizeof(double)), worst = 0;
    for (unsigned h = 0; h < HEADS; h++) {
        const unsigned kh = h / (HEADS / KV_HEADS);
        double m = isnan(sinks[h]) ? -INFINITY : sinks[h];
        for (unsigned i = 0; i < n; i++) {
            const float *kr = kf + (size_t)keys[i] * STRIDE + (size_t)kh * HD;
            double dot = 0;
            for (unsigned d = 0; d < HD; d++) dot += (double)q[(size_t)h * HD + d] * kr[d];
            s[i] = dot * scale;
            m = fmax(m, s[i]);
        }
        double sum = isnan(sinks[h]) ? 0 : exp(sinks[h] - m);
        for (unsigned i = 0; i < n; i++) { s[i] = exp(s[i] - m); sum += s[i]; }
        for (unsigned d = 0; d < HD; d++) {
            double acc = 0;
            for (unsigned i = 0; i < n; i++) acc += s[i] * vf[(size_t)keys[i] * STRIDE + (size_t)kh * HD + d];
            const double expected = sum > 0 ? acc / sum : 0;
            const float actual = out[(size_t)h * HD + d];
            if (!isfinite(actual)) fail("QSA attention output not finite");
            worst = fmax(worst, fabs(expected - actual) / (1 + fabs(expected)));
        }
    }
    free(s);
    return worst;
}
// The plain kernel's output for three tokens against attention over the keys
// their mask gives them (qsa_sees). The kernel rounds queries, keys, values
// and probabilities to F16, about 1e-3 of each output; a wrong block index in
// the tile lists reads other keys and, with qsa_aim's queries, misses by about
// a value's size.
static void qsa_reference(const float *q, const unsigned *mask, unsigned words, unsigned base, unsigned T, unsigned n_top,
                          unsigned use_mask, const float *out) {
    unsigned picks[3];
    qsa_picks(T, picks);
    unsigned *keys = allocate(((size_t)base + T) * 4);
    double worst = 0;
    for (unsigned i = 0; i < 3; i++) {
        const unsigned t = picks[i], p = base + t;
        unsigned n = 0;
        for (unsigned g = 0; 4 * g <= p; g++)
            if (qsa_sees(mask, words, base, t, n_top, use_mask, g))
                for (unsigned k = 4 * g; k < 4 * g + 4 && k <= p; k++) keys[n++] = k;
        worst = fmax(worst, attention_diff(q + (size_t)t * HEADS * HD, keys, n, out + (size_t)t * HEADS * HD));
    }
    free(keys);
    printf("%s qwen4_qsa_attention_f32kv reference base=%u T=%u n_top=%u use_mask=%u max |diff|/(1+|ref|) %.3g\n",
           worst > 1e-2 ? "FAIL" : "PASS", base, T, n_top, use_mask, worst);
    fflush(stdout);
    if (worst > 1e-2) fail("QSA attention too far from the reference over its tokens' keys");
    cases++;
}
// Tile-list entries (block, token bits), ordered by block then bits.
static int cmp_entry(const void *a, const void *b) {
    const unsigned *x = a, *y = b;
    if (x[0] != y[0]) return x[0] < y[0] ? -1 : 1;
    return x[1] < y[1] ? -1 : x[1] > y[1];
}
// The same tokens and selections through qwen4_qsa_tile_list_words (the lists
// and counts must be qwen4_qsa_tile_list's) and through the _pipe and _skip
// attention kernels (the output must be the plain kernel's, byte for byte),
// over the F16 staging and both cache formats. use_mask 0 is the unselected
// path (every causal block).
static void qsa_variants(unsigned base, unsigned T, unsigned n_top, unsigned fill, unsigned use_mask) {
    static CudaPipe *list_pipe, *words_pipe, *quarters_pipe, *stage_q8, *attn[3][3];
    static const char *names[3][3] = {
        {"qwen4_qsa_attention", "qwen4_qsa_attention_pipe", "qwen4_qsa_attention_skip"},
        {"qwen4_qsa_attention_f32kv", "qwen4_qsa_attention_f32kv_pipe", "qwen4_qsa_attention_f32kv_skip"},
        {"qwen4_qsa_attention_q8kv", "qwen4_qsa_attention_q8kv_pipe", "qwen4_qsa_attention_q8kv_skip"},
    };
    if (!list_pipe) {
        list_pipe = pipeline("qwen4_qsa_tile_list");
        words_pipe = pipeline("qwen4_qsa_tile_list_words");
        quarters_pipe = pipeline("qwen4_qsa_tile_list_quarters");
        stage_q8 = pipeline("qwen4_qsa_stage_kv_q8kv");
        for (unsigned i = 0; i < 3; i++) for (unsigned j = 0; j < 3; j++) attn[i][j] = pipeline(names[i][j]);
    }
    if (base + T > POSITIONS) fail("QSA case past the cache");
    const unsigned tiles = ceil_div(T, 16), blocks = ceil_div(base + T, 4), words = ceil_div(blocks, 32);
    unsigned *mask = allocate((size_t)T * words * 4);
    for (size_t i = 0; i < (size_t)T * words; i++) {
        rng = rng * 1664525u + 1013904223u;
        mask[i] = fill == 0 ? rng & (rng >> 3) : fill == 1 ? 0u : 0xFFFFFFFFu;
    }
    // Entries are (block, token bits), two words; 8 entries of slack: the
    // pipelined kernels read a step's 8 entries at once.
    const size_t list_bytes = ((size_t)tiles * blocks + 8) * 8;
    CudaBuf *mb = upload(mask, (size_t)T * words * 4), *lb = buffer(list_bytes), *cb = buffer((size_t)tiles * 4);
    CudaBuf *lw = buffer(list_bytes), *cw = buffer((size_t)tiles * 4), *lq = buffer(list_bytes), *cq = buffer((size_t)tiles * 4);
    TileListPush lp = {T, base, 4, n_top, words, blocks, use_mask};
    run(list_pipe, tiles, 1, 1, (CudaBuf *[]){mb, lb, cb}, 3, &lp, sizeof lp, 0);
    run(words_pipe, tiles, 1, 1, (CudaBuf *[]){mb, lw, cw}, 3, &lp, sizeof lp, 0);
    run(quarters_pipe, tiles, 1, 1, (CudaBuf *[]){mb, lq, cq}, 3, &lp, sizeof lp, 0);
    unsigned *la = allocate(list_bytes), *lwb = allocate(list_bytes), *ca = allocate((size_t)tiles * 4), *cwb = allocate((size_t)tiles * 4);
    download(lb, la, list_bytes); download(lw, lwb, list_bytes);
    download(cb, ca, (size_t)tiles * 4); download(cw, cwb, (size_t)tiles * 4);
    same_bytes("qwen4_qsa_tile_list_words counts", (const float *)ca, (const float *)cwb, (size_t)tiles * 4);
    size_t entries = 0;
    for (unsigned i = 0; i < tiles; i++) {
        same_bytes("qwen4_qsa_tile_list_words entries", (const float *)(la + (size_t)i * blocks * 2), (const float *)(lwb + (size_t)i * blocks * 2), (size_t)ca[i] * 8);
        entries += ca[i];
    }
    printf("PASS qwen4_qsa_tile_list_words base=%u T=%u n_top=%u fill=%u use_mask=%u (%zu entries)\n", base, T, n_top, fill, use_mask, entries);
    cases++;
    {
        unsigned *lqb = allocate(list_bytes), *cqb = allocate((size_t)tiles * 4);
        download(lq, lqb, list_bytes);
        download(cq, cqb, (size_t)tiles * 4);
        same_bytes("qwen4_qsa_tile_list_quarters counts", (const float *)ca, (const float *)cqb, (size_t)tiles * 4);
        size_t moved = 0;
        for (unsigned i = 0; i < tiles; i++) {
            unsigned *x = la + (size_t)i * blocks * 2, *y = lqb + (size_t)i * blocks * 2;
            for (unsigned e = 0; e < ca[i]; e++) moved += x[2 * e] != y[2 * e] || x[2 * e + 1] != y[2 * e + 1];
            // Both sorted: the same entries, block and token bits.
            qsort(x, ca[i], 8, cmp_entry);
            qsort(y, ca[i], 8, cmp_entry);
            same_bytes("qwen4_qsa_tile_list_quarters entries (sorted)", (const float *)x, (const float *)y, (size_t)ca[i] * 8);
        }
        printf("PASS qwen4_qsa_tile_list_quarters base=%u T=%u n_top=%u fill=%u use_mask=%u (%zu of %zu entries moved)\n", base, T, n_top, fill, use_mask, moved, entries);
        cases++;
        free(lqb); free(cqb);
    }
    const size_t out_bytes = (size_t)T * HEADS * HD * 4, stage_bytes = (size_t)blocks * 4 * STRIDE * 2;
    float *q = random_rows(T), *a = allocate(out_bytes), *b = allocate(out_bytes);
    if (base + T > 4u * 65536u) qsa_aim(q, mask, words, base, T, n_top, use_mask);
    CudaBuf *qb = upload(q, out_bytes), *k16 = buffer(stage_bytes), *vb = buffer(stage_bytes);
    QsaAttnPush ap = {T, base, HEADS, KV_HEADS, blocks, 0, 0};
    StagePush sp = {blocks, KV_HEADS};
    const unsigned stage_grid = ceil_div(blocks * KV_HEADS * 128, 256);
    for (unsigned source = 0; source < 3; source++) {
        // source 0: the F16 staging of the Q8 cache; 1: the F32 cache; 2: the Q8 cache.
        CudaBuf *kc = source == 1 ? k32 : k8, *vc = source == 1 ? v32 : v8;
        if (source == 0) run(stage_q8, stage_grid, 1, 1, (CudaBuf *[]){k8, v8, k16, vb}, 4, &sp, sizeof sp, 0);
        CudaBuf *ks = source == 0 ? k16 : kc, *vs = source == 0 ? vb : vc;
        memset(a, 0, out_bytes);
        CudaBuf *oa = upload(a, out_bytes);
        run(attn[source][0], tiles, KV_HEADS, 1, (CudaBuf *[]){qb, ks, vs, lb, cb, sink_buf, oa}, 7, &ap, sizeof ap, 0);
        download(oa, a, out_bytes);
        for (size_t i = 0; i < out_bytes / 4; i++) if (!isfinite(a[i])) fail("QSA attention output not finite");
        if (source == 1) qsa_reference(q, mask, words, base, T, n_top, use_mask, a);
        for (unsigned v = 1; v < 3; v++) {
            memset(b, 0xFF, out_bytes);
            CudaBuf *ob = upload(b, out_bytes);
            run(attn[source][v], tiles, KV_HEADS, 1, (CudaBuf *[]){qb, ks, vs, lw, cw, sink_buf, ob}, 7, &ap, sizeof ap, 0);
            download(ob, b, out_bytes);
            same_bytes(names[source][v], a, b, out_bytes);
            cuda_free_buffer(ob);
            printf("PASS %s base=%u T=%u n_top=%u fill=%u use_mask=%u\n", names[source][v], base, T, n_top, fill, use_mask);
            cases++;
        }
        {
            memset(b, 0xFF, out_bytes);
            CudaBuf *ob = upload(b, out_bytes);
            run(attn[source][2], tiles, KV_HEADS, 1, (CudaBuf *[]){qb, ks, vs, lq, cq, sink_buf, ob}, 7, &ap, sizeof ap, 0);
            download(ob, b, out_bytes);
            cuda_free_buffer(ob);
            double worst = 0;
            for (size_t i = 0; i < out_bytes / 4; i++) {
                if (!isfinite(b[i])) fail("own-order QSA attention output not finite");
                worst = fmax(worst, fabs((double)a[i] - b[i]));
            }
            if (worst > 4e-3) fail("own-order QSA attention too far from the position-order result");
            printf("PASS %s own order base=%u T=%u n_top=%u fill=%u use_mask=%u max |diff| %.3g\n", names[source][2], base, T, n_top, fill, use_mask, worst);
            cases++;
        }
        cuda_free_buffer(oa);
    }
    cuda_free_buffer(mb); cuda_free_buffer(lb); cuda_free_buffer(cb); cuda_free_buffer(lw); cuda_free_buffer(cw);
    cuda_free_buffer(lq); cuda_free_buffer(cq);
    cuda_free_buffer(qb); cuda_free_buffer(k16); cuda_free_buffer(vb);
    free(mask); free(q); free(a); free(b); free(la); free(lwb); free(ca); free(cwb);
}

// A prompt chunk from its Q, K and V projections to what the out projection
// reads: the two launches of State.sparseAttentionFused against the four they
// replace, `repeats` times (a missed wait would show only now and then). Both
// sides keep a cache of their own, so that the chunk's own rows count too.
static void qsa_fused(unsigned base, unsigned T, unsigned n_top, unsigned fill, unsigned use_mask, unsigned repeats) {
    static CudaPipe *front, *skip, *gate_pipe, *to_f16, *list_pipe, *front_kv, *fused;
    static CudaBuf *cache[2][2];
    static unsigned char *side[2];
    const size_t cache_bytes = (size_t)POSITIONS * STRIDE / 32 * sizeof(KvQ8);
    if (!front) {
        front = pipeline("qwen_norm_rope_qkv_q8");
        skip = pipeline("qwen4_qsa_attention_q8kv_skip");
        gate_pipe = pipeline("sigmoid_mul");
        to_f16 = pipeline("f32_to_f16");
        list_pipe = pipeline("qwen4_qsa_tile_list_quarters");
        front_kv = pipeline("qwen4_attn_front_kv_q8");
        fused = pipeline("qwen4_qsa_attention_fused_q8kv");
        for (unsigned i = 0; i < 2; i++) {
            cache[i][0] = upload(kq, cache_bytes);
            cache[i][1] = upload(vq, cache_bytes);
            side[i] = allocate(cache_bytes);
        }
    }
    if (base + T > POSITIONS) fail("QSA case past the cache");
    const unsigned tiles = ceil_div(T, 16), blocks = ceil_div(base + T, 4), words = ceil_div(blocks, 32), values = T * HEADS * HD;
    unsigned *mask = allocate((size_t)T * words * 4);
    for (size_t i = 0; i < (size_t)T * words; i++) {
        rng = rng * 1664525u + 1013904223u;
        mask[i] = fill == 0 ? rng & (rng >> 3) : fill == 1 ? 0u : 0xFFFFFFFFu;
    }
    // Queries and gates; a token whose queries are 0, and gates far beyond the
    // range that zinc_gate_short takes.
    float *qg = allocate((size_t)values * 8), *kr = random_rows(T), *vr = random_rows(T), wq[HD], wk[HD], inv_freq[32];
    for (size_t i = 0; i < (size_t)values * 2; i++) {
        const unsigned t = (unsigned)(i / (2 * HEADS * HD)), is_gate = i / HD % 2;
        qg[i] = random_value() * (is_gate ? 8.0f : 3.0f);
        if (!is_gate && t == 1) qg[i] = 0.0f;
        if (is_gate && i % 97 == 0) qg[i] = i % 5 ? copysignf(80.0f + 140.0f * fabsf(random_value()), qg[i]) : copysignf(0.0f, qg[i]);
    }
    for (unsigned i = 0; i < HD; i++) { wq[i] = 1.0f + 0.3f * random_value(); wk[i] = 1.0f + 0.3f * random_value(); }
    for (unsigned i = 0; i < 32; i++) inv_freq[i] = (float)pow(1e6, -(double)i / 32);
    // qwen_norm_rope_qkv_q8 turns the keys in place: it gets a copy.
    CudaBuf *qb = upload(qg, (size_t)values * 8), *kb = upload(kr, (size_t)T * STRIDE * 4), *kt = upload(kr, (size_t)T * STRIDE * 4), *vb = upload(vr, (size_t)T * STRIDE * 4);
    CudaBuf *wqb = upload(wq, sizeof wq), *wkb = upload(wk, sizeof wk), *fb = upload(inv_freq, sizeof inv_freq);
    CudaBuf *mb = upload(mask, (size_t)T * words * 4), *lb = buffer(((size_t)tiles * blocks + 8) * 8), *cb = buffer((size_t)tiles * 4);
    CudaBuf *q = buffer((size_t)values * 4), *gates = buffer((size_t)values * 4), *o = buffer((size_t)values * 4), *turn = buffer((size_t)T * 256);
    // A tile of rows more than the chunk has, which nobody may write.
    const size_t out_bytes = ((size_t)values + 16 * HEADS * HD) * 2;
    unsigned char *a = allocate(out_bytes), *b = allocate(out_bytes);
    memset(a, 0xFF, out_bytes);
    CudaBuf *oa = upload(a, out_bytes);
    const TileListPush lp = {T, base, 4, n_top, words, blocks, use_mask};
    const QsaAttnPush ap = {T, base, HEADS, KV_HEADS, blocks, 0, 0};
    // Behind pictures, tokens turn by an earlier position than their place.
    const QkvQ8Push np = {HD, 1e-6f, 64, HEADS, KV_HEADS, base, 0u - base / 3};
    run(front, HEADS + 2 * KV_HEADS, T, 1, (CudaBuf *[]){qb, kt, vb, wqb, wkb, fb, q, gates, cache[0][0], cache[0][1]}, 10, &np, sizeof np, HD * 4);
    run(list_pipe, tiles, 1, 1, (CudaBuf *[]){mb, lb, cb}, 3, &lp, sizeof lp, 0);
    run(skip, tiles, KV_HEADS, 1, (CudaBuf *[]){q, cache[0][0], cache[0][1], lb, cb, sink_buf, o}, 7, &ap, sizeof ap, 0);
    run_threads(64, gate_pipe, ceil_div(values, 64), 1, 1, (CudaBuf *[]){o, gates, o}, 3, &values, sizeof values, 0);
    run(to_f16, ceil_div(values, 256), 1, 1, (CudaBuf *[]){o, oa}, 2, &values, sizeof values, 0);
    download(oa, a, out_bytes);
    for (size_t i = 0; i < values; i++) if (!isfinite(half_to_float(((uint16_t *)a)[i]))) fail("gated QSA attention output not finite");
    for (unsigned r = 0; r < repeats; r++) {
        memset(b, 0xFF, out_bytes);
        CudaBuf *ob = upload(b, out_bytes);
        const FrontKvPush fp = {np.eps, base, np.shift};
        const QsaAttnFusedPush up = {ap, np.eps};
        run(front_kv, 2 * KV_HEADS, T, 1, (CudaBuf *[]){kb, vb, wkb, fb, turn, cache[1][0], cache[1][1]}, 7, &fp, sizeof fp, 0);
        for (unsigned kv = 0; r == 0 && kv < 2; kv++) {
            for (unsigned i = 0; i < 2; i++) download(cache[i][kv], side[i], cache_bytes);
            same_bytes(kv ? "qwen4_attn_front_kv_q8 values" : "qwen4_attn_front_kv_q8 keys", (const float *)side[0], (const float *)side[1], cache_bytes);
        }
        run(fused, KV_HEADS, tiles, 1, (CudaBuf *[]){qb, wqb, turn, cache[1][0], cache[1][1], lb, cb, sink_buf, ob}, 9, &up, sizeof up, 0);
        download(ob, b, out_bytes);
        cuda_free_buffer(ob);
        same_bytes("qwen4_qsa_attention_fused_q8kv", (const float *)a, (const float *)b, out_bytes);
    }
    printf("PASS qwen4_qsa_attention_fused_q8kv base=%u T=%u n_top=%u fill=%u use_mask=%u, %u times\n", base, T, n_top, fill, use_mask, repeats);
    cases++;
    CudaBuf *used[] = {qb, kb, kt, vb, wqb, wkb, fb, mb, lb, cb, q, gates, o, turn, oa};
    for (unsigned i = 0; i < sizeof used / sizeof used[0]; i++) cuda_free_buffer(used[i]);
    free(mask); free(qg); free(kr); free(vr); free(a); free(b);
}

int main(void) {
    src = source();
    ctx = cuda_init(0);
    if (!ctx) fail("GPU init");
    make_cache();
    printf("cache: %u positions written by kv_cache_write_batched_q8\n", POSITIONS);
    const unsigned naive_cases[][2] = {{1, 1}, {37, 3}, {255, 1}, {2049, 8}, {8000, 2}};
    for (unsigned i = 0; i < sizeof naive_cases / sizeof naive_cases[0]; i++) naive(naive_cases[i][0], naive_cases[i][1]);
    const unsigned list_cases[] = {1, 517, 2051, 4000};
    for (unsigned i = 0; i < sizeof list_cases / sizeof list_cases[0]; i++) naive_list(list_cases[i]);
    const unsigned split_cases[][2] = {{256, 1}, {2051, 1}, {70001, 1}, {256, 3}, {4097, 8}, {65536, 2}};
    for (unsigned i = 0; i < sizeof split_cases / sizeof split_cases[0]; i++) split(split_cases[i][0], split_cases[i][1], 0);
    const unsigned split_lists[] = {1, 2051, 5000, 4 * 2048 + 3};
    for (unsigned i = 0; i < sizeof split_lists / sizeof split_lists[0]; i++) split(0, 1, split_lists[i]);
    prepare(0, 0, 1024);
    prepare(1024, 1500, 3);
    prepare(65536, 0, POSITIONS);
    stage(1);
    stage(513);
    stage(POSITIONS / 4);
    qsa_direct(0, 37, 512, 0);
    qsa_direct(2051, 2048, 512, 0);
    qsa_direct(POSITIONS - 2001, 2001, 64, 0);
    qsa_direct(4099, 301, 512, 1);
    qsa_direct(9001, 1023, 2048, 2);
    qsa_variants(0, 37, 512, 0, 1);
    qsa_variants(2051, 2048, 512, 0, 1);
    qsa_variants(POSITIONS - 2001, 2001, 64, 0, 1);
    qsa_variants(4099, 301, 512, 1, 1);
    qsa_variants(9001, 1023, 2048, 2, 1);
    qsa_variants(30001, 515, 512, 0, 0);
    // Past 2^16 blocks (262,144 tokens), selected and every causal block.
    qsa_variants(POSITIONS - 1001, 1001, 512, 0, 1);
    qsa_variants(POSITIONS - 517, 517, 512, 0, 0);
    qsa_fused(0, 28, 512, 0, 1, 3);
    qsa_fused(2051, 2048, 512, 0, 1, 3);
    qsa_fused(4099, 301, 512, 1, 1, 3);
    qsa_fused(9001, 1023, 2048, 2, 1, 3);
    qsa_fused(30001, 515, 512, 0, 0, 3);
    qsa_fused(POSITIONS - 2001, 2001, 64, 0, 1, 3);
    qsa_fused(POSITIONS - 1001, 1001, 512, 0, 1, 3);
    qsa_fused(14336, 2048, 512, 0, 1, 60);
    printf("PASS %u Q8/F32 twin cases; %zu F16 copies one step nearer the exact value than the F32 twin's\n", cases, double_rounded);
    return 0;
}
