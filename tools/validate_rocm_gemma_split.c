// GPU test host only; no model is loaded.
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_gemma_split.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-gemma-split
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-gemma-split [--long]
//
// Checks the Gemma/Muse split-key decode kernels (gemma_attention_split_*)
// against double-precision CPU attention: single-sequence and per-slot rows,
// Gemma's global-layer shapes (head_dim 512, 8 query heads per KV head) and
// Muse's (head_dim 128, 16), key counts that leave partial tiles and empty
// splits. Where the per-head kernel still fits, it is compared as well.
// The _q8kv twins read a Q8 cache (36-byte blocks: an f32 scale and 32
// signed values) against the same reference over the dequantized values,
// and the Q8 writers (kv_cache_write_q8, kv_cache_write_batched_q8,
// gemma_kv_q8_store_seq) must produce the CPU's blocks byte for byte.
// For Muse it also checks a sliding layer's ring: decode over a ring that has
// wrapped, the combine step that gates and packs the row (against combine
// followed by sigmoid_mul_quant_q8_0, byte for byte), and the key-tiled
// prefill of a chunk whose keys are part in the ring and part staged.
// --long adds one 262,144-key case; --part N runs one of the ten shapes, so
// they can run side by side. Run it from the repository root.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { unsigned hd, heads, kv_heads, seq_len, slot_ctx, scale_bits, chunk, splits; } SplitPush;
typedef struct { unsigned hd, heads, kv_heads, seq_len, scale_bits, window, ring; } AttnPush;
static CudaCtx *ctx;
// Q8 mode: caches are uploaded as Q8 blocks, references use their values.
static int q8_mode;
static uint32_t rng = 0x2b1d93c7;
static unsigned checked;
static double worst, tolerance = 3e-4;

static void fail(const char *what) {
    fprintf(stderr, "FAIL %s: %s\n", what, cuda_last_error());
    exit(1);
}
static void *allocate(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) fail("host allocation");
    return p;
}
static float random_value(void) {
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    return ((int)(rng % 4097) - 2048) / 1024.0f;
}
static float *random_array(size_t n) {
    float *p = allocate(n * sizeof(float));
    for (size_t i = 0; i < n; i++) p[i] = random_value();
    return p;
}
// One 32-value block as kernels.cu's zinc_kv_quantize writes it.
typedef struct { float scale; signed char values[32]; } KvQ8;
static void quantize_block(const float *x, KvQ8 *out) {
    float m = 0.0f;
    for (int i = 0; i < 32; i++) m = fmaxf(m, fabsf(x[i]));
    const float scale = m / 127.0f;
    out->scale = scale;
    for (int i = 0; i < 32; i++) {
        const float q = scale > 0.0f ? nearbyintf(x[i] / scale) : 0.0f;
        out->values[i] = (signed char)fmaxf(-127.0f, fminf(127.0f, q));
    }
}
// Q8 blocks of x (n a multiple of 32); x becomes their dequantized values.
static KvQ8 *quantize_array(float *x, size_t n) {
    KvQ8 *q = allocate(n / 32 * sizeof(KvQ8));
    for (size_t b = 0; b < n / 32; b++) {
        quantize_block(x + b * 32, q + b);
        for (int i = 0; i < 32; i++) x[b * 32 + i] = q[b].scale * (float)q[b].values[i];
    }
    return q;
}
static char *read_source(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f || fseek(f, 0, SEEK_END)) fail(path);
    long n = ftell(f);
    if (n < 0 || fseek(f, 0, SEEK_SET)) fail(path);
    char *s = allocate((size_t)n + 1);
    if (fread(s, 1, (size_t)n, f) != (size_t)n) fail(path);
    fclose(f);
    s[n] = 0;
    return s;
}
static CudaBuf *upload(const void *p, size_t bytes) {
    CudaBuf *b = cuda_create_buffer(ctx, bytes);
    if (!b) fail("device allocation");
    cuda_upload(ctx, b, p, bytes);
    return b;
}
static void run(CudaPipe *pipe, unsigned gx, unsigned gy, unsigned gz, CudaBuf **args, unsigned n,
                const void *push, size_t push_size, unsigned shared) {
    const uint32_t grid[3] = {gx, gy, gz}, block[3] = {256, 1, 1};
    CudaCmd *cmd = cuda_begin_command(ctx);
    cuda_dispatch(cmd, pipe, grid, block, args, n, push, push_size, shared);
    cuda_commit_and_wait(cmd);
    if (cuda_execution_failed(ctx)) fail("kernel launch");
}
// The host's plan (forward_cuda_gemma.zig splitPlan): about 256 keys a block.
static void plan(unsigned n, unsigned *chunk, unsigned *splits) {
    unsigned want = (n + 255) / 256;
    if (want > 256) want = 256;
    if (want < 1) want = 1;
    *chunk = ((n + want - 1) / want + 31) / 32 * 32;
    *splits = (n + *chunk - 1) / *chunk;
}
static void close_value(double expected, float actual, const char *what) {
    double error = fabs(expected - actual) / (1.0 + fabs(expected));
    if (error > worst) worst = error;
    if (!isfinite(actual) || error > tolerance) {
        fprintf(stderr, "%s: expected=%.12g actual=%.9g\n", what, expected, actual);
        fail("numerical reference");
    }
    checked++;
}
// One row: q [heads, hd] against n keys of a [*, kv_heads, hd] cache.
static void cpu_check(const float *q, const float *k, const float *v, const float *out,
                      unsigned hd, unsigned heads, unsigned kv_heads, unsigned n, const char *what) {
    double *s = allocate((size_t)n * sizeof(double)), *acc = allocate(hd * sizeof(double));
    const double scale = 1.0 / sqrt((double)hd);
    for (unsigned h = 0; h < heads; h++) {
        unsigned kh = h / (heads / kv_heads);
        double m = -INFINITY, sum = 0;
        for (unsigned i = 0; i < n; i++) {
            double dot = 0;
            const float *kr = k + ((size_t)i * kv_heads + kh) * hd;
            for (unsigned d = 0; d < hd; d++) dot += (double)q[(size_t)h * hd + d] * kr[d];
            s[i] = dot * scale;
            if (s[i] > m) m = s[i];
        }
        memset(acc, 0, hd * sizeof(double));
        for (unsigned i = 0; i < n; i++) {
            double w = exp(s[i] - m);
            sum += w;
            const float *vr = v + ((size_t)i * kv_heads + kh) * hd;
            for (unsigned d = 0; d < hd; d++) acc[d] += w * vr[d];
        }
        for (unsigned d = 0; d < hd; d++) close_value(acc[d] / sum, out[(size_t)h * hd + d], what);
    }
    free(s); free(acc);
}

static CudaPipe *split1, *split_seq, *combine1, *combine_seq, *per_head;

// A K/V cache on the device: F32, or Q8 blocks with `values` replaced by the
// blocks' dequantized values for the reference.
static CudaBuf *upload_cache(float *values, size_t n) {
    if (!q8_mode) return upload(values, n * 4);
    KvQ8 *q = quantize_array(values, n);
    CudaBuf *b = upload(q, n / 32 * sizeof(KvQ8));
    free(q);
    return b;
}

// One sequence: split decode, then the per-head kernel when it fits.
static void single_case(unsigned hd, unsigned heads, unsigned kv_heads, unsigned n) {
    const size_t kv = (size_t)n * kv_heads * hd, qn = (size_t)heads * hd;
    float *k = random_array(kv), *v = random_array(kv), *q = random_array(qn), *out = allocate(qn * 4);
    unsigned chunk, splits;
    plan(n, &chunk, &splits);
    CudaBuf *qb = upload(q, qn * 4), *kb = upload_cache(k, kv), *vb = upload_cache(v, kv), *ob = upload(out, qn * 4);
    CudaBuf *part = cuda_create_buffer(ctx, (size_t)heads * splits * (hd + 2) * 4);
    if (!part) fail("partials allocation");
    SplitPush pc = {hd, heads, kv_heads, n, 0, 0, chunk, splits};
    CudaBuf *a[] = {qb, kb, vb, part}, *c[] = {part, ob};
    run(split1, kv_heads, splits, 1, a, 4, &pc, sizeof pc, 0);
    run(combine1, heads, 1, 1, c, 2, &pc, sizeof pc, 0);
    cuda_download(ctx, ob, out, qn * 4);
    cpu_check(q, k, v, out, hd, heads, kv_heads, n, "split");
    if (!q8_mode && n * 4u + 64u <= cuda_max_shared_mem_per_block(ctx)) {
        AttnPush ap = {hd, heads, kv_heads, n, 0, 0, 0};
        CudaBuf *pa[] = {qb, kb, vb, ob};
        run(per_head, heads, 1, 1, pa, 4, &ap, sizeof ap, n * 4);
        cuda_download(ctx, ob, out, qn * 4);
        cpu_check(q, k, v, out, hd, heads, kv_heads, n, "per-head");
    }
    free(k); free(v); free(q); free(out);
    cuda_free_buffer(qb); cuda_free_buffer(kb); cuda_free_buffer(vb); cuda_free_buffer(ob); cuda_free_buffer(part);
}

// Rows in their own slots at different lengths, sharing the longest's plan.
static void seq_case(unsigned hd, unsigned heads, unsigned kv_heads, const unsigned *lengths, unsigned rows) {
    unsigned slot_ctx = 0;
    for (unsigned r = 0; r < rows; r++) if (lengths[r] > slot_ctx) slot_ctx = lengths[r];
    const size_t kv = (size_t)rows * slot_ctx * kv_heads * hd, qn = (size_t)rows * heads * hd;
    float *k = random_array(kv), *v = random_array(kv), *q = random_array(qn), *out = allocate(qn * 4);
    unsigned *positions = allocate(rows * 4), *slots = allocate(rows * 4);
    // Row r in slot rows - 1 - r, so a row's slot is not its index.
    for (unsigned r = 0; r < rows; r++) { positions[r] = lengths[r] - 1; slots[r] = rows - 1 - r; }
    unsigned chunk, splits;
    plan(slot_ctx, &chunk, &splits);
    CudaBuf *qb = upload(q, qn * 4), *kb = upload_cache(k, kv), *vb = upload_cache(v, kv), *ob = upload(out, qn * 4);
    CudaBuf *pb = upload(positions, rows * 4), *sb = upload(slots, rows * 4);
    CudaBuf *part = cuda_create_buffer(ctx, (size_t)rows * heads * splits * (hd + 2) * 4);
    if (!part) fail("partials allocation");
    SplitPush pc = {hd, heads, kv_heads, slot_ctx, slot_ctx, 0, chunk, splits};
    CudaBuf *a[] = {qb, kb, vb, part, pb, sb}, *c[] = {part, ob, pb};
    run(split_seq, kv_heads, splits, rows, a, 6, &pc, sizeof pc, 0);
    run(combine_seq, heads, rows, 1, c, 3, &pc, sizeof pc, 0);
    cuda_download(ctx, ob, out, qn * 4);
    for (unsigned r = 0; r < rows; r++) {
        const size_t slot = (size_t)slots[r] * slot_ctx * kv_heads * hd;
        cpu_check(q + (size_t)r * heads * hd, k + slot, v + slot, out + (size_t)r * heads * hd,
                  hd, heads, kv_heads, lengths[r], "split rows");
    }
    free(k); free(v); free(q); free(out); free(positions); free(slots);
    cuda_free_buffer(qb); cuda_free_buffer(kb); cuda_free_buffer(vb); cuda_free_buffer(ob);
    cuda_free_buffer(pb); cuda_free_buffer(sb); cuda_free_buffer(part);
}

// One Muse decode row at position `pos` over a ring of `window` rows, then the
// same partials through the combine that also gates and packs.
static void ring_decode_case(const char *src, unsigned window, unsigned pos) {
    const unsigned hd = 128, heads = 32, kv_heads = 2, n = pos + 1 < window ? pos + 1 : window;
    const size_t kv = (size_t)window * kv_heads * hd, qn = (size_t)heads * hd;
    float *k = random_array(kv), *v = random_array(kv), *q = random_array(qn), *gate = random_array(qn), *out = allocate(qn * 4);
    CudaPipe *fused = cuda_create_pipeline(ctx, src, "muse_attention_split_combine_q8", NULL, 0);
    CudaPipe *pack = cuda_create_pipeline(ctx, src, "sigmoid_mul_quant_q8_0", NULL, 0);
    if (!fused || !pack) fail("Muse combine compile");
    const unsigned slot = 0;
    for (unsigned block = 64; block <= 256; block *= 2) {
        unsigned splits = (n + block - 1) / block;
        SplitPush pc = {hd, heads, kv_heads, n, window, 0, block, splits};
        CudaBuf *qb = upload(q, qn * 4), *kb = upload(k, kv * 4), *vb = upload(v, kv * 4), *gb = upload(gate, qn * 4);
        CudaBuf *ob = upload(out, qn * 4), *pb = upload(&pos, 4), *sb = upload(&slot, 4);
        CudaBuf *part = cuda_create_buffer(ctx, (size_t)heads * splits * (hd + 2) * 4);
        const size_t packed = qn / 128 * 144;
        CudaBuf *one = cuda_create_buffer(ctx, packed), *two = cuda_create_buffer(ctx, packed);
        if (!part || !one || !two) fail("ring allocation");
        CudaBuf *a[] = {qb, kb, vb, part, pb, sb}, *c[] = {part, ob, pb};
        run(split_seq, kv_heads, splits, 1, a, 6, &pc, sizeof pc, 0);
        run(combine_seq, heads, 1, 1, c, 3, &pc, sizeof pc, 0);
        cuda_download(ctx, ob, out, qn * 4);
        // Every ring row in [0, n) is live; order does not matter to the sum.
        cpu_check(q, k, v, out, hd, heads, kv_heads, n, "ring decode");
        const unsigned qp[2] = {(unsigned)qn, 1};
        CudaBuf *pa[] = {ob, gb, two}, *f[] = {part, gb, one, pb};
        run(pack, (unsigned)((qn + 255) / 256), 1, 1, pa, 3, qp, sizeof qp, 0);
        run(fused, heads, 1, 1, f, 4, &pc, sizeof pc, 0);
        unsigned char *x = allocate(packed), *y = allocate(packed);
        cuda_download(ctx, one, x, packed);
        cuda_download(ctx, two, y, packed);
        if (memcmp(x, y, packed) != 0) fail("fused combine differs from combine + gate + pack");
        checked += (unsigned)packed;
        free(x); free(y);
        cuda_free_buffer(qb); cuda_free_buffer(kb); cuda_free_buffer(vb); cuda_free_buffer(gb); cuda_free_buffer(ob);
        cuda_free_buffer(pb); cuda_free_buffer(sb); cuda_free_buffer(part); cuda_free_buffer(one); cuda_free_buffer(two);
    }
    cuda_free_pipeline(fused); cuda_free_pipeline(pack);
    free(k); free(v); free(q); free(gate); free(out);
}

typedef struct { unsigned hd, heads, kv_heads, rows, scale, sink, base, start, keys; } BlasPush;
typedef struct { BlasPush b; unsigned window, ring, stage_base; } RingPush;
// A chunk of `rows` Muse queries at positions base.. on a sliding layer, as
// forward_cuda_gemma.zig tiledAttention runs it: earlier keys in the ring,
// the chunk's own staged. The random inputs are exact in F16, so only the F16
// probabilities separate this from the reference.
static void ring_prefill_case(const char *src, unsigned window, unsigned base, unsigned rows) {
    const unsigned hd = 128, heads = 32, kv_heads = 2, total = base + rows, G = heads / kv_heads;
    const size_t kv_dim = (size_t)kv_heads * hd, qn = (size_t)rows * heads * hd;
    float *k = random_array(total * kv_dim), *v = random_array(total * kv_dim), *q = random_array(qn), *out = allocate(qn * 4);
    float *rk = allocate(window * kv_dim * 4), *rv = allocate(window * kv_dim * 4);
    memset(rk, 0x7f, window * kv_dim * 4); memset(rv, 0x7f, window * kv_dim * 4);
    for (unsigned p = base > window ? base - window : 0; p < base; p++) {
        memcpy(rk + (p % window) * kv_dim, k + p * kv_dim, kv_dim * 4);
        memcpy(rv + (p % window) * kv_dim, v + p * kv_dim, kv_dim * 4);
    }
    const char *names[] = {"q8_attention_prepare_q_f16", "f32_attention_prepare_kv_f16_ring", "q8_attention_softmax_f16_window", "q8_attention_finish"};
    CudaPipe *p[4];
    for (int i = 0; i < 4; i++) if (!(p[i] = cuda_create_pipeline(ctx, src, names[i], NULL, 0))) fail(names[i]);
    const unsigned first = base + 1 > window ? base + 1 - window : 0, span = total - first, tiles = (span + 1023) / 1024;
    unsigned keys = ((span + tiles - 1) / tiles + 63) / 64 * 64;
    if (keys > 1024) keys = 1024;
    float sinks[32];
    for (int i = 0; i < 32; i++) sinks[i] = NAN;
    const size_t qrows = (size_t)heads * rows;
    CudaBuf *qb = upload(q, qn * 4), *kb = upload(rk, window * kv_dim * 4), *vb = upload(rv, window * kv_dim * 4);
    CudaBuf *ks = upload(k + base * kv_dim, rows * kv_dim * 4), *vs = upload(v + base * kv_dim, rows * kv_dim * 4), *ob = upload(out, qn * 4), *nb = upload(sinks, sizeof sinks);
    CudaBuf *q16 = cuda_create_buffer(ctx, qn * 2), *acc = cuda_create_buffer(ctx, qn * 4), *state = cuda_create_buffer(ctx, qrows * 8);
    CudaBuf *scores = cuda_create_buffer(ctx, qrows * keys * 4), *probs = cuda_create_buffer(ctx, qrows * keys * 2);
    CudaBuf *k16 = cuda_create_buffer(ctx, keys * kv_dim * 2), *v16 = cuda_create_buffer(ctx, keys * kv_dim * 2);
    if (!q16 || !acc || !state || !scores || !probs || !k16 || !v16) fail("tile allocation");
    RingPush rp = {{hd, heads, kv_heads, rows, 0, 0, base, first, keys}, window, window, base};
    CudaBuf *a0[] = {qb, q16, acc, state}, *a1[] = {kb, vb, ks, vs, k16, v16}, *a2[] = {scores, acc, state, probs}, *a3[] = {acc, state, nb, ob};
    run(p[0], (unsigned)((qn + 255) / 256), 1, 1, a0, 4, &rp.b, sizeof rp.b, 0);
    const int64_t qs = (int64_t)G * rows * hd, ts = (int64_t)keys * hd, ss = (int64_t)G * rows * keys;
    for (; rp.b.start < total; rp.b.start += keys) {
        run(p[1], (unsigned)((keys * kv_dim + 1023) / 1024), 1, 1, a1, 6, &rp, sizeof rp, 0);
        cuda_cublas_hgemm_strided_batched(ctx, 1, 0, (int)keys, (int)(G * rows), (int)hd, k16, 0, (int)hd, ts, q16, 0, (int)hd, qs, scores, 0, (int)keys, ss, (int)kv_heads, 0.0f);
        run(p[2], heads, rows, 1, a2, 4, &rp, sizeof rp, 0);
        cuda_cublas_hgemm_strided_batched(ctx, 0, 0, (int)hd, (int)(G * rows), (int)keys, v16, 0, (int)hd, ts, probs, 0, (int)keys, ss, acc, 0, (int)hd, qs, (int)kv_heads, 1.0f);
    }
    run(p[3], (unsigned)((qn + 255) / 256), 1, 1, a3, 4, &rp.b, sizeof rp.b, 0);
    cuda_download(ctx, ob, out, qn * 4);
    const double before = worst;
    tolerance = 2e-3;
    for (unsigned r = 0; r < rows; r += rows > 9 ? rows / 9 : 1) {
        const unsigned end = base + r + 1, begin = end > window ? end - window : 0;
        cpu_check(q + (size_t)r * heads * hd, k + begin * kv_dim, v + begin * kv_dim, out + (size_t)r * heads * hd, hd, heads, kv_heads, end - begin, "ring prefill");
    }
    tolerance = 3e-4;
    if (worst < before) worst = before;
    CudaBuf *all[] = {qb, kb, vb, ks, vs, ob, nb, q16, acc, state, scores, probs, k16, v16};
    for (unsigned i = 0; i < sizeof all / sizeof all[0]; i++) cuda_free_buffer(all[i]);
    for (int i = 0; i < 4; i++) cuda_free_pipeline(p[i]);
    free(k); free(v); free(q); free(out); free(rk); free(rv);
}

static void expect_blocks(CudaBuf *b, const KvQ8 *want, size_t blocks, const char *what) {
    KvQ8 *got = allocate(blocks * sizeof(KvQ8));
    cuda_download(ctx, b, got, blocks * sizeof(KvQ8));
    if (memcmp(got, want, blocks * sizeof(KvQ8)) != 0) fail(what);
    free(got);
}
// The Q8 writers: one row at an offset, a token-major batch at a base row,
// and per-slot rows from F32 staging (row slots[b] to row positions[b] of
// slot slots[b]). Untouched blocks keep a sentinel.
static void writer_case(const char *src, unsigned kv_dim) {
    const unsigned rows = 5, slot_ctx = 9, slots_n = 3;
    const size_t cache_blocks = (size_t)slots_n * slot_ctx * kv_dim / 32;
    KvQ8 *init = allocate(cache_blocks * sizeof(KvQ8));
    memset(init, 0x5a, cache_blocks * sizeof(KvQ8));
    float *k = random_array((size_t)rows * kv_dim), *v = random_array((size_t)rows * kv_dim);
    CudaBuf *kb = upload(k, (size_t)rows * kv_dim * 4), *vb = upload(v, (size_t)rows * kv_dim * 4);
    CudaPipe *one = cuda_create_pipeline(ctx, src, "kv_cache_write_q8", NULL, 0);
    CudaPipe *batch = cuda_create_pipeline(ctx, src, "kv_cache_write_batched_q8", NULL, 0);
    CudaPipe *seq = cuda_create_pipeline(ctx, src, "gemma_kv_q8_store_seq", NULL, 0);
    if (!one || !batch || !seq) fail("writer compile");
    const unsigned grid_x = (kv_dim + 255) / 256;
    KvQ8 *want = allocate(cache_blocks * sizeof(KvQ8));
    // kv_cache_write_q8: row 0 of the staging to cache row 7.
    {
        CudaBuf *kc = upload(init, cache_blocks * sizeof(KvQ8)), *vc = upload(init, cache_blocks * sizeof(KvQ8));
        const unsigned push[2] = {kv_dim, 7 * kv_dim};
        CudaBuf *a[] = {kb, kc, vb, vc};
        run(one, grid_x, 1, 1, a, 4, push, sizeof push, 0);
        memcpy(want, init, cache_blocks * sizeof(KvQ8));
        for (unsigned b = 0; b < kv_dim / 32; b++) quantize_block(k + b * 32, want + 7 * kv_dim / 32 + b);
        expect_blocks(kc, want, cache_blocks, "kv_cache_write_q8 K");
        memcpy(want, init, cache_blocks * sizeof(KvQ8));
        for (unsigned b = 0; b < kv_dim / 32; b++) quantize_block(v + b * 32, want + 7 * kv_dim / 32 + b);
        expect_blocks(vc, want, cache_blocks, "kv_cache_write_q8 V");
        cuda_free_buffer(kc); cuda_free_buffer(vc);
    }
    // kv_cache_write_batched_q8: rows 0..4 to cache rows 11..15.
    {
        CudaBuf *kc = upload(init, cache_blocks * sizeof(KvQ8)), *vc = upload(init, cache_blocks * sizeof(KvQ8));
        const unsigned push[3] = {kv_dim, 11, rows};
        CudaBuf *a[] = {kb, kc, vb, vc};
        run(batch, grid_x, rows, 1, a, 4, push, sizeof push, 0);
        memcpy(want, init, cache_blocks * sizeof(KvQ8));
        for (unsigned r = 0; r < rows; r++)
            for (unsigned b = 0; b < kv_dim / 32; b++) quantize_block(k + (size_t)r * kv_dim + b * 32, want + (size_t)(11 + r) * kv_dim / 32 + b);
        expect_blocks(kc, want, cache_blocks, "kv_cache_write_batched_q8 K");
        memcpy(want, init, cache_blocks * sizeof(KvQ8));
        for (unsigned r = 0; r < rows; r++)
            for (unsigned b = 0; b < kv_dim / 32; b++) quantize_block(v + (size_t)r * kv_dim + b * 32, want + (size_t)(11 + r) * kv_dim / 32 + b);
        expect_blocks(vc, want, cache_blocks, "kv_cache_write_batched_q8 V");
        cuda_free_buffer(kc); cuda_free_buffer(vc);
    }
    // gemma_kv_q8_store_seq: decode rows in slots 2, 0, 1 at positions 8, 0, 4.
    {
        CudaBuf *kc = upload(init, cache_blocks * sizeof(KvQ8)), *vc = upload(init, cache_blocks * sizeof(KvQ8));
        const unsigned positions[3] = {8, 0, 4}, slots[3] = {2, 0, 1};
        CudaBuf *pb = upload(positions, sizeof positions), *sb = upload(slots, sizeof slots);
        const unsigned push[2] = {kv_dim, slot_ctx};
        CudaBuf *a[] = {kb, kc, vb, vc, pb, sb};
        run(seq, grid_x, 3, 1, a, 6, push, sizeof push, 0);
        memcpy(want, init, cache_blocks * sizeof(KvQ8));
        for (unsigned r = 0; r < 3; r++)
            for (unsigned b = 0; b < kv_dim / 32; b++)
                quantize_block(k + (size_t)slots[r] * kv_dim + b * 32, want + ((size_t)slots[r] * slot_ctx + positions[r]) * kv_dim / 32 + b);
        expect_blocks(kc, want, cache_blocks, "gemma_kv_q8_store_seq K");
        memcpy(want, init, cache_blocks * sizeof(KvQ8));
        for (unsigned r = 0; r < 3; r++)
            for (unsigned b = 0; b < kv_dim / 32; b++)
                quantize_block(v + (size_t)slots[r] * kv_dim + b * 32, want + ((size_t)slots[r] * slot_ctx + positions[r]) * kv_dim / 32 + b);
        expect_blocks(vc, want, cache_blocks, "gemma_kv_q8_store_seq V");
        cuda_free_buffer(kc); cuda_free_buffer(vc); cuda_free_buffer(pb); cuda_free_buffer(sb);
    }
    checked += (2u + 2u * rows + 6u) * kv_dim;
    cuda_free_pipeline(one); cuda_free_pipeline(batch); cuda_free_pipeline(seq);
    cuda_free_buffer(kb); cuda_free_buffer(vb);
    free(init); free(want); free(k); free(v);
}

int main(int argc, char **argv) {
    int long_case = 0, part = -1;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--long")) long_case = 1;
        else if (!strcmp(argv[i], "--part") && i + 1 < argc) part = atoi(argv[++i]);
        else fail("usage: [--long] [--part 0..9]");
    }
    char *src = read_source("src/shaders/cuda/kernels.cu");
    ctx = cuda_init(0);
    if (!ctx) fail("GPU init");
    combine1 = cuda_create_pipeline(ctx, src, "gemma_attention_split_combine", NULL, 0);
    combine_seq = cuda_create_pipeline(ctx, src, "gemma_attention_split_combine_seq", NULL, 0);
    per_head = cuda_create_pipeline(ctx, src, "gemma_attention", NULL, 0);
    if (!combine1 || !combine_seq || !per_head) fail("kernel compile");
    // Gemma 4 31B and 26B-A4B global layers, Muse Glimmer's, then two shapes
    // whose groups do not fill their kernel; F32 caches, then Q8. --part runs
    // one of the ten alone, so they can run side by side.
    const unsigned shapes[][3] = {{512, 32, 4}, {512, 16, 2}, {128, 32, 2}, {256, 16, 8}, {64, 24, 2}};
    for (unsigned mi = 0; mi < 10; mi++) {
        if (part >= 0 && mi != (unsigned)part) continue;
        const unsigned si = mi % 5;
        q8_mode = mi >= 5;
        const unsigned hd = shapes[si][0], heads = shapes[si][1], kv_heads = shapes[si][2];
        const int g16 = heads / kv_heads > 8;
        char name[64];
        snprintf(name, sizeof name, "gemma_attention_split_g%s%s", g16 ? "16" : "8", q8_mode ? "_q8kv" : "");
        split1 = cuda_create_pipeline(ctx, src, name, NULL, 0);
        snprintf(name, sizeof name, "gemma_attention_split_g%s%s_seq", g16 ? "16" : "8", q8_mode ? "_q8kv" : "");
        split_seq = cuda_create_pipeline(ctx, src, name, NULL, 0);
        if (!split1 || !split_seq) fail("split kernel compile");
        const unsigned lengths[] = {1, 31, 32, 33, 257, 1000, 4097, 16384, 16385, 20000, 65537};
        for (unsigned li = 0; li < sizeof lengths / sizeof lengths[0]; li++) single_case(hd, heads, kv_heads, lengths[li]);
        const unsigned rows[] = {20000, 1, 16385, 300};
        seq_case(hd, heads, kv_heads, rows, 4);
        if (long_case && si == 0) single_case(hd, heads, kv_heads, 262144);
        if (q8_mode) writer_case(src, hd * kv_heads);
        if (!q8_mode && si == 2) {
            const unsigned at[] = {0, 700, 2047, 2048, 5000, 30001};
            for (unsigned i = 0; i < sizeof at / sizeof at[0]; i++) ring_decode_case(src, 2048, at[i]);
            const unsigned chunks[][2] = {{0, 256}, {256, 256}, {1792, 256}, {2048, 256}, {7680, 190}, {30001, 256}, {4096, 1}};
            for (unsigned i = 0; i < sizeof chunks / sizeof chunks[0]; i++) ring_prefill_case(src, 2048, chunks[i][0], chunks[i][1]);
        }
        printf("%s hd=%u heads=%u kv_heads=%u: pass (worst relative error %.3g)\n", q8_mode ? "q8" : "f32", hd, heads, kv_heads, worst);
        fflush(stdout);
        cuda_free_pipeline(split1);
        cuda_free_pipeline(split_seq);
    }
    printf("GEMMA_SPLIT_VALIDATE: PASS (%u values)\n", checked);
    return 0;
}
