// GPU test host only; no model is loaded.
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_gemma_ring.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-gemma-ring
// git show <base>:src/shaders/cuda/kernels.cu > /tmp/kernels-base.cu
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-gemma-ring /tmp/kernels-base.cu
//
// Gemma and Muse sliding layers may keep a ring of `window` K/V rows
// (forward_cuda_gemma.zig `swa_ring`), mirrored or not. That must change no
// result. For every Gemma/Muse attention kernel and K/V writer this compares,
// word for word, the ring layouts and a full-length cache against the same
// kernel compiled from the base source given on the command line (before the
// ring, with scores kept at absolute indices). Each source gets its own
// context: the shim compiles one module per context. Run it from the
// repository root.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { unsigned hd, heads, kv_heads, seq_len, scale_bits, window; } AttnOld;
typedef struct { unsigned hd, heads, kv_heads, seq_len, scale_bits, window, ring; } AttnNew;
typedef struct { unsigned hd, heads, kv_heads, T, scale_bits, window; } BatchPush;
typedef struct { unsigned hd, heads, kv_heads, slot_ctx, scale_bits, window; } SlotOld;
typedef struct { unsigned hd, heads, kv_heads, slot_ctx, scale_bits, window, ring, stage_base; } SlotNew;
typedef struct { unsigned hd; float eps; unsigned rope_dim, position, n_head, n_kv_head, kv_offset; } QkvOld;
typedef struct { unsigned hd; float eps; unsigned rope_dim, position, n_head, n_kv_head, kv_offset, kv_offset2; } QkvNew;
typedef struct { unsigned hd; float eps; unsigned rope_dim, position, n_head, n_kv_head, kv_offset, use_rope; } MuseQkvOld;
typedef struct { unsigned hd; float eps; unsigned rope_dim, position, n_head, n_kv_head, kv_offset, use_rope, kv_offset2; } MuseQkvNew;
typedef struct { unsigned hd; float eps; unsigned rope_dim, n_head, n_kv_head, slot_ctx; } QkvSeqOld;
typedef struct { unsigned hd; float eps; unsigned rope_dim, n_head, n_kv_head, slot_ctx, ring, mirror; } QkvSeqNew;
typedef struct { unsigned hd; float eps; unsigned rope_dim, n_head, n_kv_head, slot_ctx, use_rope, write_f16; } MuseSeqOld;
typedef struct { unsigned hd; float eps; unsigned rope_dim, n_head, n_kv_head, slot_ctx, use_rope, write_f16, ring, mirror; } MuseSeqNew;
typedef struct { unsigned kv_dim, rows, first, ring, mirror, slot_rows, slot; } RingStore;
typedef struct { unsigned hd, heads, kv_heads, window; } Shape;

enum { NO_ROW = 0xFFFFFFFFu };
enum { FULL, MIRRORED, PLAIN, LAYOUTS };
static const char *layout_name[] = {"full", "mirrored ring", "plain ring"};
// Buffers and transfers use `ctx`; kernels launch on their own module's context.
static CudaCtx *ctx, *base_ctx;
typedef struct { CudaPipe *pipe; CudaCtx *ctx; } Kernel;
static unsigned compared;
static uint32_t rng = 0x5eed1e55;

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
// Unwritten ring rows hold NaN, so reading one shows up in the comparison.
static float *nan_array(size_t n) {
    float *p = allocate(n * sizeof(float));
    for (size_t i = 0; i < n; i++) p[i] = NAN;
    return p;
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
static CudaBuf *buf(size_t bytes) {
    CudaBuf *b = cuda_create_buffer(ctx, bytes ? bytes : 4);
    if (!b) fail("device allocation");
    return b;
}
static CudaBuf *upload(const void *p, size_t bytes) {
    CudaBuf *b = buf(bytes);
    cuda_upload(ctx, b, p, bytes);
    return b;
}
static void *download(CudaBuf *b, size_t bytes) {
    void *p = allocate(bytes);
    cuda_download(ctx, b, p, bytes);
    if (cuda_execution_failed(ctx)) fail("kernel execution");
    return p;
}
static void run(Kernel k, unsigned gx, unsigned gy, CudaBuf **args, unsigned n,
                const void *push, size_t push_size, unsigned shared) {
    if (shared > cuda_max_shared_mem_per_block(k.ctx)) fail("test case exceeds shared memory");
    const uint32_t grid[3] = {gx, gy, 1}, block[3] = {256, 1, 1};
    CudaCmd *cmd = cuda_begin_command(k.ctx);
    cuda_dispatch(cmd, k.pipe, grid, block, args, n, push, push_size, shared);
    cuda_commit_and_wait(cmd);
    if (cuda_execution_failed(k.ctx)) fail("kernel launch");
}
static void same(const void *expected, const void *actual, size_t bytes, const char *what, unsigned a, unsigned b) {
    if (!memcmp(expected, actual, bytes)) { compared++; return; }
    const uint32_t *x = expected, *y = actual;
    size_t i = 0;
    while (i < bytes / 4 && x[i] == y[i]) i++;
    fprintf(stderr, "%s (%u, %u): word %zu expected %08x got %08x\n", what, a, b, i, x[i], y[i]);
    fail("word-for-word comparison");
}
static unsigned span(unsigned len, unsigned window) { return window && len > window ? window : len; }
static unsigned rows_of(unsigned layout, unsigned len, unsigned window) {
    return layout == FULL ? len : layout == MIRRORED ? 2 * window : window;
}
// The rows of one slot for positions [0, len) of `full` in a layout: position
// p in row p % window (and p % window + window when mirrored), in order.
static void place(float *dst, const float *full, unsigned layout, unsigned len, unsigned window, unsigned kv_dim) {
    for (unsigned p = 0; p < len; p++) {
        unsigned row = layout == FULL ? p : p % window;
        memcpy(dst + (size_t)row * kv_dim, full + (size_t)p * kv_dim, kv_dim * sizeof(float));
        if (layout == MIRRORED) memcpy(dst + (size_t)(row + window) * kv_dim, full + (size_t)p * kv_dim, kv_dim * sizeof(float));
    }
}

static Kernel compile(CudaCtx *c, const char *src, const char *name) {
    Kernel k = {cuda_create_pipeline(c, src, name, NULL, 0), c};
    if (!k.pipe) fail(name);
    return k;
}

// Decode: one query row against seq_len keys.
static void decode_case(Kernel old_pipe, Kernel new_pipe, int gqa2, Shape s, unsigned seq_len, unsigned window) {
    const unsigned kv_dim = s.kv_heads * s.hd, q_dim = s.heads * s.hd;
    float *k = random_array((size_t)seq_len * kv_dim), *v = random_array((size_t)seq_len * kv_dim);
    float *q = random_array(q_dim);
    CudaBuf *qb = upload(q, q_dim * 4), *out = buf(q_dim * 4);
    CudaBuf *kf = upload(k, (size_t)seq_len * kv_dim * 4), *vf = upload(v, (size_t)seq_len * kv_dim * 4);
    const unsigned grid = gqa2 ? s.kv_heads : s.heads, per = gqa2 ? 2 : 1;
    AttnOld po = {s.hd, s.heads, s.kv_heads, seq_len, 0, window};
    CudaBuf *args[] = {qb, kf, vf, out};
    run(old_pipe, grid, 1, args, 4, &po, sizeof po, per * seq_len * 4);
    float *expected = download(out, q_dim * 4);
    for (unsigned layout = 0; layout < LAYOUTS; layout++) {
        if (layout != FULL && (!window || seq_len <= window)) continue;
        const unsigned rows = rows_of(layout, seq_len, window);
        float *kr = nan_array((size_t)rows * kv_dim), *vr = nan_array((size_t)rows * kv_dim);
        place(kr, k, layout, seq_len, window, kv_dim);
        place(vr, v, layout, seq_len, window, kv_dim);
        CudaBuf *kb = upload(kr, (size_t)rows * kv_dim * 4), *vb = upload(vr, (size_t)rows * kv_dim * 4);
        AttnNew pn = {s.hd, s.heads, s.kv_heads, seq_len, 0, window, layout == FULL ? 0 : window};
        CudaBuf *nargs[] = {qb, kb, vb, out};
        run(new_pipe, grid, 1, nargs, 4, &pn, sizeof pn, per * span(seq_len, window) * 4);
        float *actual = download(out, q_dim * 4);
        same(expected, actual, q_dim * 4, layout_name[layout], seq_len, window);
        free(actual); free(kr); free(vr);
        cuda_free_buffer(kb); cuda_free_buffer(vb);
    }
    free(expected); free(k); free(v); free(q);
    cuda_free_buffer(qb); cuda_free_buffer(out); cuda_free_buffer(kf); cuda_free_buffer(vf);
}

// Whole-prompt prefill: T queries over the prompt's own token-major K/V.
static void prefill_case(Kernel old_pipe, Kernel new_pipe, int v2, Shape s, unsigned T, unsigned window) {
    const unsigned kv_dim = s.kv_heads * s.hd, q_dim = s.heads * s.hd;
    float *k = random_array((size_t)T * kv_dim), *v = random_array((size_t)T * kv_dim), *q = random_array((size_t)T * q_dim);
    CudaBuf *qb = upload(q, (size_t)T * q_dim * 4), *kb = upload(k, (size_t)T * kv_dim * 4), *vb = upload(v, (size_t)T * kv_dim * 4);
    CudaBuf *out = buf((size_t)T * q_dim * 4);
    BatchPush pc = {s.hd, s.heads, s.kv_heads, T, 0, window};
    CudaBuf *args[] = {qb, kb, vb, out};
    const unsigned extra = v2 ? s.hd : 0;
    run(old_pipe, s.heads, T, args, 4, &pc, sizeof pc, (T + extra) * 4);
    float *expected = download(out, (size_t)T * q_dim * 4);
    run(new_pipe, s.heads, T, args, 4, &pc, sizeof pc, (span(T, window) + extra) * 4);
    float *actual = download(out, (size_t)T * q_dim * 4);
    same(expected, actual, (size_t)T * q_dim * 4, v2 ? "prefill v2" : "prefill", T, window);
    free(expected); free(actual); free(k); free(v); free(q);
    cuda_free_buffer(qb); cuda_free_buffer(kb); cuda_free_buffer(vb); cuda_free_buffer(out);
}

// Per-sequence decode: row b is the sequence in slot b, at its own position.
// A slot's ring holds that sequence's latest `window` positions.
// `muse` selects muse_attention_batched_seq_q8 (gated, Q8 output).
static void seq_decode_case(Kernel old_pipe, Kernel new_pipe, int muse, Shape s,
                            const unsigned *positions, unsigned B) {
    const unsigned kv_dim = s.kv_heads * s.hd, q_dim = s.heads * s.hd, window = s.window, n_slots = B;
    unsigned ctx_len = 1, slots[8];
    if (B > 8) fail("too many test sequences");
    for (unsigned b = 0; b < B; b++) {
        slots[b] = b;
        if (positions[b] + 1 > ctx_len) ctx_len = positions[b] + 1;
    }
    float *k = random_array((size_t)n_slots * ctx_len * kv_dim), *v = random_array((size_t)n_slots * ctx_len * kv_dim);
    float *q = random_array((size_t)B * q_dim), *gate = random_array((size_t)B * q_dim);
    const size_t out_bytes = muse ? (size_t)(q_dim / 128) * B * 144 : (size_t)B * q_dim * 4;
    CudaBuf *qb = upload(q, (size_t)B * q_dim * 4), *gb = upload(gate, (size_t)B * q_dim * 4), *out = buf(out_bytes);
    CudaBuf *pb = upload(positions, B * 4), *sb = upload(slots, B * 4);
    CudaBuf *kf = upload(k, (size_t)n_slots * ctx_len * kv_dim * 4), *vf = upload(v, (size_t)n_slots * ctx_len * kv_dim * 4);
    SlotOld po = {s.hd, s.heads, s.kv_heads, ctx_len, 0, window};
    CudaBuf *oargs_m[] = {qb, kf, vf, gb, out, pb, sb}, *oargs[] = {qb, kf, vf, out, pb, sb};
    run(old_pipe, s.heads, B, muse ? oargs_m : oargs, muse ? 7 : 6, &po, sizeof po, ctx_len * 4);
    unsigned char *expected = download(out, out_bytes);
    for (unsigned layout = 0; layout < LAYOUTS; layout++) {
        const unsigned rows = rows_of(layout, ctx_len, window);
        float *kr = nan_array((size_t)n_slots * rows * kv_dim), *vr = nan_array((size_t)n_slots * rows * kv_dim);
        for (unsigned slot = 0; slot < n_slots; slot++) {
            const unsigned len = positions[slot] + 1;
            place(kr + (size_t)slot * rows * kv_dim, k + (size_t)slot * ctx_len * kv_dim, layout, len, window, kv_dim);
            place(vr + (size_t)slot * rows * kv_dim, v + (size_t)slot * ctx_len * kv_dim, layout, len, window, kv_dim);
        }
        CudaBuf *kb = upload(kr, (size_t)n_slots * rows * kv_dim * 4), *vb = upload(vr, (size_t)n_slots * rows * kv_dim * 4);
        SlotNew pn = {s.hd, s.heads, s.kv_heads, rows, 0, window, layout == FULL ? 0 : window, NO_ROW};
        CudaBuf *nargs_m[] = {qb, kb, vb, gb, out, pb, sb}, *nargs[] = {qb, kb, vb, out, pb, sb, kb, vb};
        run(new_pipe, s.heads, B, muse ? nargs_m : nargs, muse ? 7 : 8, &pn, sizeof pn, span(ctx_len, window) * 4);
        unsigned char *actual = download(out, out_bytes);
        same(expected, actual, out_bytes, muse ? "Muse slot decode" : "slot decode", layout, ctx_len);
        free(actual); free(kr); free(vr);
        cuda_free_buffer(kb); cuda_free_buffer(vb);
    }
    free(expected); free(k); free(v); free(q); free(gate);
    cuda_free_buffer(qb); cuda_free_buffer(gb); cuda_free_buffer(out); cuda_free_buffer(pb);
    cuda_free_buffer(sb); cuda_free_buffer(kf); cuda_free_buffer(vf);
}

// A chunked prefill: T queries at positions [base, base + T). With a ring,
// keys before `base` come from the ring and the chunk's own from staged rows.
static void chunk_case(Kernel old_pipe, Kernel new_pipe, Shape s, unsigned base, unsigned T, unsigned window) {
    const unsigned kv_dim = s.kv_heads * s.hd, q_dim = s.heads * s.hd, len = base + T;
    float *k = random_array((size_t)len * kv_dim), *v = random_array((size_t)len * kv_dim), *q = random_array((size_t)T * q_dim);
    unsigned *positions = allocate(T * 4), *slots = allocate(T * 4);
    for (unsigned t = 0; t < T; t++) { positions[t] = base + t; slots[t] = 0; }
    CudaBuf *qb = upload(q, (size_t)T * q_dim * 4), *out = buf((size_t)T * q_dim * 4);
    CudaBuf *pb = upload(positions, T * 4), *sb = upload(slots, T * 4);
    CudaBuf *kf = upload(k, (size_t)len * kv_dim * 4), *vf = upload(v, (size_t)len * kv_dim * 4);
    SlotOld po = {s.hd, s.heads, s.kv_heads, len, 0, window};
    CudaBuf *oargs[] = {qb, kf, vf, out, pb, sb};
    run(old_pipe, s.heads, T, oargs, 6, &po, sizeof po, len * 4);
    float *expected = download(out, (size_t)T * q_dim * 4);
    CudaBuf *ks = upload(k + (size_t)base * kv_dim, (size_t)T * kv_dim * 4), *vs = upload(v + (size_t)base * kv_dim, (size_t)T * kv_dim * 4);
    for (unsigned layout = 0; layout < LAYOUTS; layout++) {
        if (layout != FULL && !window) continue;
        const unsigned rows = rows_of(layout, len, window);
        float *kr = nan_array((size_t)rows * kv_dim), *vr = nan_array((size_t)rows * kv_dim);
        // A full cache already holds the chunk; a ring holds only earlier positions.
        place(kr, k, layout, layout == FULL ? len : base, window, kv_dim);
        place(vr, v, layout, layout == FULL ? len : base, window, kv_dim);
        CudaBuf *kb = upload(kr, (size_t)rows * kv_dim * 4), *vb = upload(vr, (size_t)rows * kv_dim * 4);
        SlotNew pn = {s.hd, s.heads, s.kv_heads, rows, 0, window, layout == FULL ? 0 : window, layout == FULL ? NO_ROW : base};
        CudaBuf *nargs[] = {qb, kb, vb, out, pb, sb, layout == FULL ? kb : ks, layout == FULL ? vb : vs};
        run(new_pipe, s.heads, T, nargs, 8, &pn, sizeof pn, span(len, window) * 4);
        float *actual = download(out, (size_t)T * q_dim * 4);
        same(expected, actual, (size_t)T * q_dim * 4, layout_name[layout], base, T);
        free(actual); free(kr); free(vr);
        cuda_free_buffer(kb); cuda_free_buffer(vb);
    }
    free(expected); free(k); free(v); free(q); free(positions); free(slots);
    cuda_free_buffer(qb); cuda_free_buffer(out); cuda_free_buffer(pb); cuda_free_buffer(sb);
    cuda_free_buffer(kf); cuda_free_buffer(vf); cuda_free_buffer(ks); cuda_free_buffer(vs);
}

static float *inv_freq_table(unsigned hd) {
    float *f = allocate(hd / 2 * sizeof(float));
    for (unsigned i = 0; i < hd / 2; i++) f[i] = (float)(1.0 / pow(10000.0, 2.0 * i / hd));
    return f;
}

// Single-token writers: Q in place of the old kernel's, K/V at the old row's
// ring row and, mirrored, at row + window as well.
static void writer_case(Kernel old_pipe, Kernel new_pipe, int muse, unsigned use_rope, Shape s, unsigned pos) {
    const unsigned kv_dim = s.kv_heads * s.hd, q_dim = s.heads * s.hd, W = s.window;
    float *qi = random_array(q_dim), *ki = random_array(kv_dim), *vi = random_array(kv_dim);
    float *wq = random_array(s.hd), *wk = random_array(s.hd), *f = inv_freq_table(s.hd);
    CudaBuf *qib = upload(qi, q_dim * 4), *kib = upload(ki, kv_dim * 4), *vib = upload(vi, kv_dim * 4);
    CudaBuf *wqb = upload(wq, s.hd * 4), *wkb = upload(wk, s.hd * 4), *fb = upload(f, s.hd / 2 * 4);
    const size_t full_rows = pos + 1, ring_rows = 2 * W;
    float *sentinel = nan_array((full_rows > ring_rows ? full_rows : ring_rows) * kv_dim);
    CudaBuf *qo = buf(q_dim * 4), *ko = upload(sentinel, full_rows * kv_dim * 4), *vo = upload(sentinel, full_rows * kv_dim * 4);
    CudaBuf *args[] = {qib, kib, vib, wqb, wkb, fb, qo, ko, vo};
    const unsigned grid = s.heads + 2 * s.kv_heads;
    if (muse) {
        MuseQkvOld po = {s.hd, 1e-6f, s.hd, pos, s.heads, s.kv_heads, pos * kv_dim, use_rope};
        run(old_pipe, grid, 1, args, 9, &po, sizeof po, s.hd * 4);
    } else {
        QkvOld po = {s.hd, 1e-6f, s.hd, pos, s.heads, s.kv_heads, pos * kv_dim};
        run(old_pipe, grid, 1, args, 9, &po, sizeof po, s.hd * 4);
    }
    float *q_old = download(qo, q_dim * 4), *k_old = download(ko, full_rows * kv_dim * 4), *v_old = download(vo, full_rows * kv_dim * 4);
    for (unsigned mirror = 0; mirror < 2; mirror++) {
        CudaBuf *kr = upload(sentinel, ring_rows * kv_dim * 4), *vr = upload(sentinel, ring_rows * kv_dim * 4);
        CudaBuf *nargs[] = {qib, kib, vib, wqb, wkb, fb, qo, kr, vr};
        const unsigned row = pos % W, off2 = mirror ? (row + W) * kv_dim : NO_ROW;
        if (muse) {
            MuseQkvNew pn = {s.hd, 1e-6f, s.hd, pos, s.heads, s.kv_heads, row * kv_dim, use_rope, off2};
            run(new_pipe, grid, 1, nargs, 9, &pn, sizeof pn, s.hd * 4);
        } else {
            QkvNew pn = {s.hd, 1e-6f, s.hd, pos, s.heads, s.kv_heads, row * kv_dim, off2};
            run(new_pipe, grid, 1, nargs, 9, &pn, sizeof pn, s.hd * 4);
        }
        float *q_new = download(qo, q_dim * 4), *k_new = download(kr, ring_rows * kv_dim * 4), *v_new = download(vr, ring_rows * kv_dim * 4);
        same(q_old, q_new, q_dim * 4, "writer Q", pos, mirror);
        same(k_old + (size_t)pos * kv_dim, k_new + (size_t)row * kv_dim, kv_dim * 4, "writer K", pos, mirror);
        same(v_old + (size_t)pos * kv_dim, v_new + (size_t)row * kv_dim, kv_dim * 4, "writer V", pos, mirror);
        // The mirror row matches when mirrored and is untouched otherwise.
        same(mirror ? k_old + (size_t)pos * kv_dim : sentinel, k_new + (size_t)(row + W) * kv_dim, kv_dim * 4, "writer K mirror", pos, mirror);
        same(mirror ? v_old + (size_t)pos * kv_dim : sentinel, v_new + (size_t)(row + W) * kv_dim, kv_dim * 4, "writer V mirror", pos, mirror);
        free(q_new); free(k_new); free(v_new);
        cuda_free_buffer(kr); cuda_free_buffer(vr);
    }
    free(q_old); free(k_old); free(v_old); free(sentinel);
    free(qi); free(ki); free(vi); free(wq); free(wk); free(f);
    CudaBuf *all[] = {qib, kib, vib, wqb, wkb, fb, qo, ko, vo};
    for (unsigned i = 0; i < 9; i++) cuda_free_buffer(all[i]);
}

// Per-sequence writers: B rows at (slot, position) pairs whose ring rows differ.
static void seq_writer_case(Kernel old_pipe, Kernel new_pipe, int muse, unsigned use_rope, Shape s,
                            const unsigned *positions, const unsigned *slots, unsigned B, unsigned n_slots) {
    const unsigned kv_dim = s.kv_heads * s.hd, q_dim = s.heads * s.hd, W = s.window;
    unsigned ctx_len = 1;
    for (unsigned b = 0; b < B; b++) if (positions[b] + 1 > ctx_len) ctx_len = positions[b] + 1;
    float *qi = random_array((size_t)B * q_dim), *ki = random_array((size_t)B * kv_dim), *vi = random_array((size_t)B * kv_dim);
    float *wq = random_array(s.hd), *wk = random_array(s.hd), *f = inv_freq_table(s.hd);
    CudaBuf *qib = upload(qi, (size_t)B * q_dim * 4), *kib = upload(ki, (size_t)B * kv_dim * 4), *vib = upload(vi, (size_t)B * kv_dim * 4);
    CudaBuf *wqb = upload(wq, s.hd * 4), *wkb = upload(wk, s.hd * 4), *fb = upload(f, s.hd / 2 * 4);
    CudaBuf *pb = upload(positions, B * 4), *sb = upload(slots, B * 4);
    const size_t full = (size_t)n_slots * ctx_len * kv_dim;
    float *sentinel = nan_array(full > (size_t)n_slots * 2 * W * kv_dim ? full : (size_t)n_slots * 2 * W * kv_dim);
    CudaBuf *qo = buf((size_t)B * q_dim * 4), *ko = upload(sentinel, full * 4), *vo = upload(sentinel, full * 4);
    // Half outputs (Muse): Q rows, then K/V with the f32 caches' layout.
    CudaBuf *q16 = buf((size_t)B * q_dim * 2), *k16 = upload(sentinel, full * 2), *v16 = upload(sentinel, full * 2);
    const unsigned grid = s.heads + 2 * s.kv_heads;
    if (muse) {
        MuseSeqOld po = {s.hd, 1e-6f, s.hd, s.heads, s.kv_heads, ctx_len, use_rope, 1};
        CudaBuf *args[] = {qib, kib, vib, wqb, wkb, fb, qo, ko, vo, q16, k16, v16, pb, sb};
        run(old_pipe, grid, B, args, 14, &po, sizeof po, s.hd * 4);
    } else {
        QkvSeqOld po = {s.hd, 1e-6f, s.hd, s.heads, s.kv_heads, ctx_len};
        CudaBuf *args[] = {qib, kib, vib, wqb, wkb, fb, qo, ko, vo, pb, sb};
        run(old_pipe, grid, B, args, 11, &po, sizeof po, s.hd * 4);
    }
    float *q_old = download(qo, (size_t)B * q_dim * 4), *k_old = download(ko, full * 4), *v_old = download(vo, full * 4);
    uint16_t *q16_old = download(q16, (size_t)B * q_dim * 2), *k16_old = download(k16, full * 2), *v16_old = download(v16, full * 2);
    for (unsigned layout = MIRRORED; layout < LAYOUTS; layout++) {
        const unsigned rows = rows_of(layout, ctx_len, W);
        const size_t ring = (size_t)n_slots * rows * kv_dim;
        CudaBuf *kr = upload(sentinel, ring * 4), *vr = upload(sentinel, ring * 4);
        CudaBuf *kr16 = upload(sentinel, ring * 2), *vr16 = upload(sentinel, ring * 2);
        if (muse) {
            MuseSeqNew pn = {s.hd, 1e-6f, s.hd, s.heads, s.kv_heads, rows, use_rope, 1, W, layout == MIRRORED};
            CudaBuf *args[] = {qib, kib, vib, wqb, wkb, fb, qo, kr, vr, q16, kr16, vr16, pb, sb};
            run(new_pipe, grid, B, args, 14, &pn, sizeof pn, s.hd * 4);
        } else {
            QkvSeqNew pn = {s.hd, 1e-6f, s.hd, s.heads, s.kv_heads, rows, W, layout == MIRRORED};
            CudaBuf *args[] = {qib, kib, vib, wqb, wkb, fb, qo, kr, vr, pb, sb};
            run(new_pipe, grid, B, args, 11, &pn, sizeof pn, s.hd * 4);
        }
        float *q_new = download(qo, (size_t)B * q_dim * 4), *k_new = download(kr, ring * 4), *v_new = download(vr, ring * 4);
        uint16_t *q16_new = download(q16, (size_t)B * q_dim * 2), *k16_new = download(kr16, ring * 2), *v16_new = download(vr16, ring * 2);
        same(q_old, q_new, (size_t)B * q_dim * 4, "slot writer Q", layout, B);
        if (muse) same(q16_old, q16_new, (size_t)B * q_dim * 2, "slot writer half Q", layout, B);
        for (unsigned b = 0; b < B; b++) {
            const size_t from = ((size_t)slots[b] * ctx_len + positions[b]) * kv_dim;
            const unsigned copies = layout == MIRRORED ? 2 : 1;
            for (unsigned c = 0; c < copies; c++) {
                const size_t to = ((size_t)slots[b] * rows + positions[b] % W + c * W) * kv_dim;
                same(k_old + from, k_new + to, kv_dim * 4, "slot writer K", b, c);
                same(v_old + from, v_new + to, kv_dim * 4, "slot writer V", b, c);
                if (muse) {
                    same(k16_old + from, k16_new + to, kv_dim * 2, "slot writer half K", b, c);
                    same(v16_old + from, v16_new + to, kv_dim * 2, "slot writer half V", b, c);
                }
            }
        }
        free(q_new); free(k_new); free(v_new); free(q16_new); free(k16_new); free(v16_new);
        cuda_free_buffer(kr); cuda_free_buffer(vr); cuda_free_buffer(kr16); cuda_free_buffer(vr16);
    }
    free(q_old); free(k_old); free(v_old); free(q16_old); free(k16_old); free(v16_old); free(sentinel);
    free(qi); free(ki); free(vi); free(wq); free(wk); free(f);
    CudaBuf *all[] = {qib, kib, vib, wqb, wkb, fb, pb, sb, qo, ko, vo, q16, k16, v16};
    for (unsigned i = 0; i < 14; i++) cuda_free_buffer(all[i]);
}

// Prefill's ring store: the staged rows' last positions land in their ring rows.
static void ring_store_case(Kernel pipe, unsigned kv_dim, unsigned rows, unsigned first, unsigned window, unsigned mirror) {
    const unsigned slot_rows = mirror ? 2 * window : window, n_slots = 2, slot = 1;
    const size_t ring = (size_t)n_slots * slot_rows * kv_dim;
    float *k = random_array((size_t)rows * kv_dim), *v = random_array((size_t)rows * kv_dim);
    float *ek = nan_array(ring), *ev = nan_array(ring);
    for (unsigned r = 0; r < rows; r++) {
        for (unsigned c = 0; c <= mirror; c++) {
            const size_t to = ((size_t)slot * slot_rows + (first + r) % window + c * window) * kv_dim;
            memcpy(ek + to, k + (size_t)r * kv_dim, kv_dim * 4);
            memcpy(ev + to, v + (size_t)r * kv_dim, kv_dim * 4);
        }
    }
    float *sentinel = nan_array(ring);
    CudaBuf *kb = upload(k, (size_t)rows * kv_dim * 4), *vb = upload(v, (size_t)rows * kv_dim * 4);
    CudaBuf *kr = upload(sentinel, ring * 4), *vr = upload(sentinel, ring * 4);
    RingStore pc = {kv_dim, rows, first, window, mirror, slot_rows, slot};
    CudaBuf *args[] = {kb, vb, kr, vr};
    run(pipe, (kv_dim + 255) / 256, rows, args, 4, &pc, sizeof pc, 0);
    float *ak = download(kr, ring * 4), *av = download(vr, ring * 4);
    same(ek, ak, ring * 4, "ring store K", first, rows);
    same(ev, av, ring * 4, "ring store V", first, rows);
    free(k); free(v); free(ek); free(ev); free(ak); free(av); free(sentinel);
    cuda_free_buffer(kb); cuda_free_buffer(vb); cuda_free_buffer(kr); cuda_free_buffer(vr);
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <base kernels.cu>\n", argv[0]);
        return 2;
    }
    char *cur = read_source("src/shaders/cuda/kernels.cu"), *base = read_source(argv[1]);
    ctx = cuda_init(0);
    base_ctx = cuda_init(0);
    if (!ctx || !base_ctx) fail("GPU init");
    const char *decode_names[] = {"gemma_attention", "gemma_attention_v2_decode", "gemma_attention_gqa2"};
    Kernel dec_old[3], dec_new[3];
    for (unsigned i = 0; i < 3; i++) { dec_old[i] = compile(base_ctx, base, decode_names[i]); dec_new[i] = compile(ctx, cur, decode_names[i]); }
    Kernel pre_old[2] = {compile(base_ctx, base, "gemma_attention_batched"), compile(base_ctx, base, "gemma_attention_batched_v2")};
    Kernel pre_new[2] = {compile(ctx, cur, "gemma_attention_batched"), compile(ctx, cur, "gemma_attention_batched_v2")};
    const char *seq_names[] = {"gemma_attention_batched_seq", "gemma_attention_batched_seq_v2", "muse_attention_batched_seq_q8"};
    Kernel seq_old[3], seq_new[3];
    for (unsigned i = 0; i < 3; i++) { seq_old[i] = compile(base_ctx, base, seq_names[i]); seq_new[i] = compile(ctx, cur, seq_names[i]); }
    const char *writer_names[] = {"rms_norm_rope_qkv", "muse_norm_qkv", "rms_norm_rope_qkv_seq", "muse_norm_qkv_seq"};
    Kernel wr_old[4], wr_new[4];
    for (unsigned i = 0; i < 4; i++) { wr_old[i] = compile(base_ctx, base, writer_names[i]); wr_new[i] = compile(ctx, cur, writer_names[i]); }
    Kernel store = compile(ctx, cur, "gemma_kv_ring_store");

    // Sliding layers of Gemma 4 31B, Gemma 4 26B-A4B and Muse Glimmer, plus a
    // short odd window that wraps often. Global layers: window 0.
    const Shape sliding[] = {{256, 32, 16, 1024}, {256, 16, 8, 1024}, {128, 16, 2, 2048}, {128, 8, 4, 37}};
    const Shape global[] = {{512, 32, 4, 0}, {512, 16, 2, 0}, {128, 16, 2, 0}};
    for (unsigned si = 0; si < 4; si++) {
        const Shape s = sliding[si];
        const unsigned W = s.window;
        const unsigned lengths[] = {1, W - 1, W, W + 1, 2 * W - 1, 2 * W, 2 * W + 1, 3 * W + 7, 4 * W + 3};
        for (unsigned li = 0; li < 9; li++) {
            for (unsigned i = 0; i < 3; i++) {
                if (i == 1 && s.hd > 256) continue;
                if (i == 2 && s.heads != 2 * s.kv_heads) continue;
                decode_case(dec_old[i], dec_new[i], i == 2, s, lengths[li], W);
            }
        }
        const unsigned prompts[] = {1, 37, W, W + 1, 2 * W + 3};
        for (unsigned pi = 0; pi < 5; pi++)
            for (unsigned v2 = 0; v2 < 2; v2++) prefill_case(pre_old[v2], pre_new[v2], v2, s, prompts[pi], W);
        // Five sequences before, at and past the window, then one alone.
        const unsigned pos[] = {0, W - 1, W, 2 * W + 5, 3 * W + 1};
        for (unsigned i = 0; i < 3; i++) {
            if (i == 2 && (s.hd > 256 || (s.heads * s.hd) % 128)) continue;
            seq_decode_case(seq_old[i], seq_new[i], i == 2, s, pos, 5);
            seq_decode_case(seq_old[i], seq_new[i], i == 2, s, pos + 4, 1);
        }
        const unsigned bases[] = {0, 3, W - 3, W, 3 * W + 2}, chunks[] = {1, 5, W, W + 7};
        for (unsigned bi = 0; bi < 5; bi++)
            for (unsigned ci = 0; ci < 4; ci++)
                for (unsigned i = 0; i < 2; i++) chunk_case(seq_old[i], seq_new[i], s, bases[bi], chunks[ci], W);
        const unsigned wpos[] = {0, W - 1, W, 3 * W + 2};
        for (unsigned pi = 0; pi < 4; pi++) {
            writer_case(wr_old[0], wr_new[0], 0, 1, s, wpos[pi]);
            for (unsigned rope = 0; rope < 2; rope++) writer_case(wr_old[1], wr_new[1], 1, rope, s, wpos[pi]);
        }
        // Distinct ring rows per slot: (0, 0) (1, W-1) (0, W+1) (2, 2W+5).
        const unsigned spos[] = {0, W - 1, W + 1, 2 * W + 5}, sslot[] = {0, 1, 0, 2};
        seq_writer_case(wr_old[2], wr_new[2], 0, 1, s, spos, sslot, 4, 3);
        for (unsigned rope = 0; rope < 2; rope++) seq_writer_case(wr_old[3], wr_new[3], 1, rope, s, spos, sslot, 4, 3);
        const unsigned kv_dim = s.kv_heads * s.hd;
        for (unsigned mirror = 0; mirror < 2; mirror++) {
            ring_store_case(store, kv_dim, 1, 0, W, mirror);
            ring_store_case(store, kv_dim, W, 0, W, mirror);
            ring_store_case(store, kv_dim, W, 3 * W + 5, W, mirror);
            ring_store_case(store, kv_dim, W > 7 ? W - 7 : 1, 2 * W - 1, W, mirror);
        }
        printf("sliding hd=%u heads=%u kv_heads=%u window=%u: pass\n", s.hd, s.heads, s.kv_heads, W);
        fflush(stdout);
    }
    for (unsigned gi = 0; gi < 3; gi++) {
        const Shape s = global[gi];
        const unsigned lengths[] = {1, 1023, 1024, 1025, 4097};
        for (unsigned li = 0; li < 5; li++) {
            decode_case(dec_old[0], dec_new[0], 0, s, lengths[li], 0);
            if (s.hd <= 256) decode_case(dec_old[1], dec_new[1], 0, s, lengths[li], 0);
        }
        for (unsigned v2 = 0; v2 < 2; v2++) prefill_case(pre_old[v2], pre_new[v2], v2, s, 1500, 0);
        for (unsigned i = 0; i < 2; i++) chunk_case(seq_old[i], seq_new[i], s, 1000, 300, 0);
        printf("global hd=%u heads=%u kv_heads=%u: pass\n", s.hd, s.heads, s.kv_heads);
        fflush(stdout);
    }
    printf("GEMMA_RING_VALIDATE: PASS (%u word-for-word comparisons)\n", compared);
    return 0;
}
