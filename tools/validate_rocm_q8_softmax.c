// Run only on a GPU test host. No model is loaded.
// git show origin/main:src/shaders/cuda/kernels.cu > /tmp/zinc-softmax-reference.cu
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_q8_softmax.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-q8-softmax
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-q8-softmax /tmp/zinc-softmax-reference.cu
//
// The key-tiled prompt attention's online softmax (zinc_q8_attention_softmax:
// q8_attention_softmax, _f16 and _f16_qsa) keeps a row of up to 1,024 keys in
// registers instead of writing its scaled scores back and reading them again,
// and leaves the accumulator alone when a tile does not raise the row's
// maximum (rescale 1; random carried states cover both). Part 1 runs the
// reference source's kernels and this tree's on the same inputs, three key
// tiles a case so the running max, sum and accumulator carry: rows of 1 to
// 2,048 keys (ragged tails; past 1,024 the two-pass loop runs), causal masks
// that cut tiles at the diagonal, QSA block masks, explicit and default
// scales, fresh and carried softmax states. After every tile the
// probabilities, the state and the accumulator, each with a guard region after
// it, must match word for word. The scores buffer is the QK GEMM's output,
// dead after the softmax (the next tile's GEMM overwrites it, or it holds the
// probabilities): this tree leaves it as the GEMM wrote it where the row fits
// in registers, and must match the reference past that. Part 2 times the
// softmax alone and f32BlasAttention's tile sequence through hipBLAS with each
// side's softmax.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { unsigned hd, heads, kv_heads, rows, scale, sink, base, start, keys; } BlasPush;
typedef struct { BlasPush b; unsigned words, kpool, n_top; } QsaPush;
enum { GUARD = 1024, SIDES = 2, BLOCK = 256 };
enum { V_F32, V_F16, V_QSA, VARIANTS };
static const char *variant_name[VARIANTS] = {"q8_attention_softmax", "q8_attention_softmax_f16", "q8_attention_softmax_f16_qsa"};
static const char *side_name[SIDES] = {"reference", "this tree"};
static const uint32_t SENTINEL = 0x7fc0dead; // a NaN no kernel writes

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
static CudaBuf *buffer(CudaCtx *c, const void *data, size_t bytes) {
    CudaBuf *b = cuda_create_buffer(c, bytes);
    if (!b) fail("device allocation");
    if (data) cuda_upload(c, b, data, bytes);
    return b;
}
static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 32);
}
static float uni(void) { return (float)(rnd() & 0xffffff) / 16777216.0f; }
static float normal(void) {
    float u = ((float)rnd() + 1.0f) / 4294967296.0f, v = (float)rnd() / 4294967296.0f;
    return sqrtf(-2.0f * logf(u)) * cosf(6.2831853f * v);
}
static uint16_t to_half(float f) { // round to nearest even, finite inputs well inside F16's range
    uint32_t x; memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int e = (int)((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) return (uint16_t)sign;
    uint32_t h = sign | ((uint32_t)e << 10) | (m >> 13);
    const uint32_t rest = m & 0x1fffu;
    if (rest > 0x1000u || (rest == 0x1000u && (h & 1u))) h++;
    return (uint16_t)h;
}
static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}

static CudaCtx *ctx[SIDES];
static CudaPipe *pipe_of[SIDES][VARIANTS];
static unsigned g_cases, g_tiles;

// Download `words` 32-bit words of each side's buffer and compare them, from word `from`.
static void same(CudaBuf **x, size_t words, size_t from, const char *what, const char *ctxt) {
    uint32_t *w[SIDES];
    for (int s = 0; s < SIDES; s++) {
        w[s] = host(words * 4);
        cuda_download(ctx[s], x[s], w[s], words * 4);
    }
    for (size_t i = from; i < words; i++)
        if (w[0][i] != w[1][i]) {
            fprintf(stderr, "FAIL: %s differs at word %zu (%s): reference %08x, this tree %08x\n", what, i, ctxt, w[0][i], w[1][i]);
            exit(1);
        }
    for (int s = 0; s < SIDES; s++) free(w[s]);
}
// Check that words [from, to) of one side's buffer still hold `want`.
static void unchanged(CudaCtx *c, CudaBuf *x, size_t words, size_t from, size_t to, const uint32_t *want, const char *what,
                      const char *ctxt) {
    uint32_t *w = host(words * 4);
    cuda_download(c, x, w, words * 4);
    for (size_t i = from; i < to; i++)
        if (w[i] != want[i]) {
            fprintf(stderr, "FAIL: %s word %zu written (%s): %08x, was %08x\n", what, i, ctxt, w[i], want[i]);
            exit(1);
        }
    free(w);
}

typedef struct {
    unsigned variant, heads, rows, hd, keys, base, first_start, tiles, scale_bits, kpool, n_top;
} Case;

static void run_case(const Case *k) {
    const size_t n_rows = (size_t)k->heads * k->rows;
    const size_t score_words = n_rows * k->keys + GUARD;
    const size_t prob_words = (k->variant == V_F32) ? score_words : (n_rows * k->keys + 1) / 2 + GUARD; // F16 pairs
    const size_t state_words = 2 * n_rows + GUARD, acc_words = n_rows * k->hd + GUARD;
    // QSA mask: one bit per kpool-key block of every visible position, per row.
    const unsigned positions = k->base + k->rows;
    // Blocks 0 .. positions / kpool inclusive (the last row's own block): that many bits, rounded up to words.
    const unsigned words = (positions / (k->kpool ? k->kpool : 1) + 32) / 32;
    const size_t mask_words = (size_t)k->rows * words;
    uint32_t *mask = host(mask_words * 4 + 4);
    for (size_t i = 0; i < mask_words; i++) mask[i] = rnd() & rnd() ? rnd() : 0u;

    float *state = host(state_words * 4), *acc = host(acc_words * 4);
    for (size_t r = 0; r < n_rows; r++) {
        if (rnd() % 3 == 0) { state[2 * r] = -3.4e38f; state[2 * r + 1] = 0.0f; }
        else { state[2 * r] = 3.0f * normal(); state[2 * r + 1] = 0.5f + 50.0f * uni(); }
    }
    for (size_t i = 0; i < n_rows * k->hd; i++) acc[i] = normal();
    for (size_t i = 0; i < GUARD; i++) {
        ((uint32_t *)state)[2 * n_rows + i] = rnd();
        ((uint32_t *)acc)[n_rows * k->hd + i] = rnd();
    }
    uint32_t *prob0 = host(prob_words * 4);
    for (size_t i = 0; i < prob_words; i++) prob0[i] = (i < prob_words - GUARD) ? SENTINEL : rnd();

    CudaBuf *scores[SIDES], *prob[SIDES], *st[SIDES], *ac[SIDES], *mk[SIDES];
    for (int s = 0; s < SIDES; s++) {
        scores[s] = buffer(ctx[s], NULL, score_words * 4);
        prob[s] = (k->variant == V_F32) ? scores[s] : buffer(ctx[s], prob0, prob_words * 4);
        st[s] = buffer(ctx[s], state, state_words * 4);
        ac[s] = buffer(ctx[s], acc, acc_words * 4);
        mk[s] = buffer(ctx[s], mask, mask_words * 4 + 4);
    }
    uint32_t *sc = host(score_words * 4);
    char ctxt[256];
    for (unsigned tile = 0; tile < k->tiles; tile++) {
        const unsigned start = k->first_start + tile * k->keys;
        if (start >= positions) break;
        float *f = (float *)sc;
        for (size_t i = 0; i < n_rows * k->keys; i++) {
            const uint32_t p = rnd() % 64;
            f[i] = p == 0 ? 0.0f : p == 1 ? 40.0f * normal() : p == 2 ? f[i ? i - 1 : 0] : 4.0f * normal();
        }
        for (size_t i = 0; i < GUARD; i++) sc[n_rows * k->keys + i] = rnd();
        BlasPush b = {k->hd, k->heads, 1, k->rows, k->scale_bits, 0, k->base, start, k->keys};
        snprintf(ctxt, sizeof ctxt, "%s heads %u rows %u hd %u keys %u base %u start %u scale %08x kpool %u n_top %u",
                 variant_name[k->variant], k->heads, k->rows, k->hd, k->keys, k->base, start, k->scale_bits, k->kpool, k->n_top);
        for (int s = 0; s < SIDES; s++) {
            cuda_upload(ctx[s], scores[s], sc, score_words * 4);
            // Every tile starts from unwritten probabilities, so each side must write every one it owns.
            if (k->variant != V_F32) cuda_upload(ctx[s], prob[s], prob0, prob_words * 4);
            CudaCmd *cmd = cuda_begin_command(ctx[s]);
            const uint32_t blk[3] = {BLOCK, 1, 1};
            if (k->variant == V_F32) {
                const uint32_t grid[3] = {k->heads, k->rows, 1};
                CudaBuf *a[] = {scores[s], ac[s], st[s]};
                cuda_dispatch(cmd, pipe_of[s][V_F32], grid, blk, a, 3, &b, sizeof b, 0);
            } else if (k->variant == V_QSA) {
                const QsaPush q = {b, words, k->kpool, k->n_top};
                const uint32_t grid[3] = {k->heads, k->rows, 1};
                CudaBuf *a[] = {scores[s], ac[s], st[s], prob[s], mk[s]};
                cuda_dispatch(cmd, pipe_of[s][V_QSA], grid, blk, a, 5, &q, sizeof q, 0);
            } else {
                const uint32_t grid[3] = {k->heads, k->rows, 1};
                CudaBuf *a[] = {scores[s], ac[s], st[s], prob[s]};
                cuda_dispatch(cmd, pipe_of[s][V_F16], grid, blk, a, 4, &b, sizeof b, 0);
            }
            cuda_commit_and_wait(cmd);
            if (*cuda_last_error()) fail(side_name[s]);
        }
        same(st, state_words, 0, "state", ctxt);
        same(ac, acc_words, 0, "accumulator", ctxt);
        unchanged(ctx[1], st[1], state_words, state_words - GUARD, state_words, (const uint32_t *)state, "state guard", ctxt);
        unchanged(ctx[1], ac[1], acc_words, acc_words - GUARD, acc_words, (const uint32_t *)acc, "accumulator guard", ctxt);
        if (k->variant == V_F32) {
            same(scores, score_words, 0, "probabilities (in the scores)", ctxt);
        } else {
            same(prob, prob_words, 0, "probabilities", ctxt);
            if (k->keys <= 4 * BLOCK) unchanged(ctx[1], scores[1], score_words, 0, score_words, sc, "scores", ctxt);
            else same(scores, score_words, 0, "scores", ctxt);
            unchanged(ctx[0], scores[0], score_words, score_words - GUARD, score_words, sc, "scores guard (reference)", ctxt);
        }
        g_tiles++;
    }
    for (int s = 0; s < SIDES; s++) {
        if (prob[s] != scores[s]) cuda_free_buffer(prob[s]);
        cuda_free_buffer(scores[s]); cuda_free_buffer(st[s]); cuda_free_buffer(ac[s]); cuda_free_buffer(mk[s]);
    }
    free(mask); free(state); free(acc); free(prob0); free(sc);
    g_cases++;
}

// ---- Part 2: timing. ----
typedef struct { unsigned heads, kv_heads, hd, T, base; const char *name; } Shape;
typedef struct { CudaBuf *q, *k, *v, *scores, *prob, *acc, *state; } Tiles;
enum { KEYS = 1024 };

// f32BlasAttention's tile sequence for one chunk (the base and T here make 1,024-key tiles).
static void tile_sequence(CudaCtx *c, const Shape *sh, Tiles *t, CudaPipe *softmax) {
    const unsigned hd = sh->hd, rows = sh->heads / sh->kv_heads * sh->T, total = sh->base + sh->T;
    const int64_t q_stride = (int64_t)rows * hd, kv_stride = (int64_t)KEYS * hd, score_stride = (int64_t)rows * KEYS;
    BlasPush b = {hd, sh->heads, sh->kv_heads, sh->T, 0, 0, sh->base, 0, KEYS};
    for (b.start = 0; b.start < total; b.start += KEYS) {
        const size_t kv_off = (size_t)(b.start / KEYS) * sh->kv_heads * KEYS * hd * 2; // this tile's K and V copies
        CudaCmd *cmd = cuda_begin_command(c);
        const uint32_t grid[3] = {sh->heads, sh->T, 1}, blk[3] = {BLOCK, 1, 1};
        CudaBuf *a[] = {t->scores, t->acc, t->state, t->prob};
        cuda_cublas_hgemm_strided_batched(c, 1, 0, KEYS, rows, hd, t->k, kv_off, hd, kv_stride, t->q, 0, hd, q_stride, t->scores, 0, KEYS,
                                          score_stride, sh->kv_heads, 0.0f);
        cuda_dispatch(cmd, softmax, grid, blk, a, 4, &b, sizeof b, 0);
        cuda_cublas_hgemm_strided_batched(c, 0, 0, hd, rows, KEYS, t->v, kv_off, hd, kv_stride, t->prob, 0, KEYS, score_stride, t->acc, 0, hd,
                                          q_stride, sh->kv_heads, 1.0f);
        cuda_commit_and_wait(cmd);
    }
    if (*cuda_last_error()) fail("tile sequence");
}

static Tiles make_tiles(CudaCtx *c, const Shape *sh, const uint16_t *q, const uint16_t *kv, const float *acc, const float *state) {
    Tiles t;
    const size_t hd = sh->hd, n_rows = (size_t)sh->heads * sh->T, tiles = (sh->base + sh->T + KEYS - 1) / KEYS;
    t.q = buffer(c, q, n_rows * hd * 2);
    t.k = buffer(c, kv, tiles * sh->kv_heads * KEYS * hd * 2);
    t.v = buffer(c, kv + tiles * sh->kv_heads * KEYS * hd, tiles * sh->kv_heads * KEYS * hd * 2);
    t.scores = buffer(c, NULL, n_rows * KEYS * 4);
    t.prob = buffer(c, NULL, n_rows * KEYS * 2);
    t.acc = buffer(c, acc, n_rows * hd * 4);
    t.state = buffer(c, state, n_rows * 2 * 4);
    return t;
}
static void free_tiles(Tiles *t) {
    CudaBuf *all[] = {t->q, t->k, t->v, t->scores, t->prob, t->acc, t->state};
    for (unsigned i = 0; i < 7; i++) cuda_free_buffer(all[i]);
}
// One chunk's attention with the reference's softmax and with this tree's, each on its own context.
static void chunk_timing(const Shape *sh) {
    const size_t hd = sh->hd, n_rows = (size_t)sh->heads * sh->T, tiles = (sh->base + sh->T + KEYS - 1) / KEYS;
    const size_t kv_n = 2 * tiles * sh->kv_heads * KEYS * hd;
    uint16_t *q = host(n_rows * hd * 2), *kv = host(kv_n * 2);
    for (size_t i = 0; i < n_rows * hd; i++) q[i] = to_half(normal());
    for (size_t i = 0; i < kv_n; i++) kv[i] = to_half(normal());
    float *acc = host(n_rows * hd * 4), *state = host(n_rows * 2 * 4);
    for (size_t i = 0; i < n_rows * hd; i++) acc[i] = 0.0f;
    for (size_t r = 0; r < n_rows; r++) { state[2 * r] = -3.4e38f; state[2 * r + 1] = 0.0f; }
    Tiles t[SIDES];
    for (int s = 0; s < SIDES; s++) t[s] = make_tiles(ctx[s], sh, q, kv, acc, state);
    enum { ROUNDS = 5 };
    double best[SIDES] = {1e30, 1e30};
    for (int round = 0; round < ROUNDS; round++)
        for (int k = 0; k < SIDES; k++) {
            const int s = (round & 1) ? 1 - k : k;
            cuda_upload(ctx[s], t[s].acc, acc, n_rows * hd * 4);
            cuda_upload(ctx[s], t[s].state, state, n_rows * 2 * 4);
            const double t0 = now_us();
            tile_sequence(ctx[s], sh, &t[s], pipe_of[s][V_F16]);
            const double us = now_us() - t0;
            if (round > 0 && us < best[s]) best[s] = us;
        }
    printf("  %s attention of one %u-token chunk after %u keys (%zu tiles), best of %d: reference softmax %.0f us, this tree %.0f us\n",
           sh->name, sh->T, sh->base, tiles, ROUNDS - 1, best[0], best[1]);
    for (int s = 0; s < SIDES; s++) free_tiles(&t[s]);
    free(q); free(kv); free(acc); free(state);
}

static void softmax_timing(const Shape *sh) {
    const size_t n_rows = (size_t)sh->heads * sh->T;
    float *sc = host(n_rows * KEYS * 4);
    for (size_t i = 0; i < n_rows * KEYS; i++) sc[i] = 4.0f * normal();
    float *st = host(n_rows * 2 * 4);
    for (size_t r = 0; r < n_rows; r++) { st[2 * r] = 1.0f; st[2 * r + 1] = 3.0f; }
    double best[SIDES] = {1e30, 1e30};
    CudaBuf *scores[SIDES], *prob[SIDES], *acc[SIDES], *state[SIDES];
    for (int s = 0; s < SIDES; s++) {
        scores[s] = buffer(ctx[s], sc, n_rows * KEYS * 4);
        prob[s] = buffer(ctx[s], NULL, n_rows * KEYS * 2);
        acc[s] = buffer(ctx[s], NULL, n_rows * sh->hd * 4);
        state[s] = buffer(ctx[s], st, n_rows * 2 * 4);
    }
    BlasPush b = {sh->hd, sh->heads, sh->kv_heads, sh->T, 0, 0, 1u << 20, 0, KEYS}; // every key visible
    enum { CALLS = 10, ROUNDS = 6 };
    for (int round = 0; round < ROUNDS; round++)
        for (int k = 0; k < SIDES; k++) {
            const int s = (round & 1) ? 1 - k : k;
            const double t0 = now_us();
            CudaCmd *cmd = cuda_begin_command(ctx[s]);
            const uint32_t grid[3] = {sh->heads, sh->T, 1}, blk[3] = {BLOCK, 1, 1};
            CudaBuf *a[] = {scores[s], acc[s], state[s], prob[s]};
            for (int i = 0; i < CALLS; i++) cuda_dispatch(cmd, pipe_of[s][V_F16], grid, blk, a, 4, &b, sizeof b, 0);
            cuda_commit_and_wait(cmd);
            const double us = (now_us() - t0) / CALLS;
            if (round > 0 && us < best[s]) best[s] = us;
        }
    if (*cuda_last_error()) fail("timed softmax");
    printf("  %s softmax of one 1,024-key tile (%u heads x %u rows), best of %d: reference %.0f us, this tree %.0f us\n", sh->name, sh->heads,
           sh->T, ROUNDS - 1, best[0], best[1]);
    for (int s = 0; s < SIDES; s++) {
        cuda_free_buffer(scores[s]); cuda_free_buffer(prob[s]); cuda_free_buffer(acc[s]); cuda_free_buffer(state[s]);
    }
    free(sc); free(st);
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "Pass the reference kernel source path.\n"); return 2; }
    char *current = source("src/shaders/cuda/kernels.cu"), *original = source(argv[1]);
    // The shim compiles one module per context: the reference gets its own.
    ctx[0] = cuda_init(0);
    ctx[1] = cuda_init(0);
    if (!ctx[0] || !ctx[1]) fail("GPU init");
    for (int v = 0; v < VARIANTS; v++) {
        if (!(pipe_of[0][v] = cuda_create_pipeline(ctx[0], original, variant_name[v], NULL, 0))) fail("compile the reference");
        if (!(pipe_of[1][v] = cuda_create_pipeline(ctx[1], current, variant_name[v], NULL, 0))) fail("compile this tree");
    }

    const unsigned keys_list[] = {1, 2, 31, 32, 33, 63, 64, 65, 255, 256, 257, 300, 511, 512, 513, 640, 767, 768, 769, 1000, 1023, 1024, 1025, 1536, 2048};
    const unsigned heads_list[] = {1, 3, 6};
    const unsigned rows_list[] = {1, 7, 33};
    const unsigned hd_list[] = {128, 256};
    unsigned pick = 0;
    for (unsigned v = 0; v < VARIANTS; v++)
        for (unsigned ki = 0; ki < sizeof keys_list / sizeof keys_list[0]; ki++)
            for (unsigned c = 0; c < 4; c++, pick++) {
                Case k;
                k.variant = v;
                k.keys = keys_list[ki];
                k.heads = heads_list[(pick + c) % 3];
                k.rows = rows_list[(pick / 3 + c) % 3];
                k.hd = hd_list[(pick + ki) % 2];
                k.scale_bits = (c & 1) ? 0x3d800000u /* 0.0625 */ : 0u;
                k.kpool = (c & 2) ? 16 : 4;
                k.n_top = 1 + c % 3;
                // Bases that put the diagonal inside the first, a middle or the last of three tiles.
                const unsigned bases[4] = {0, k.keys > k.rows ? k.keys - k.rows / 2 : 0, 2 * k.keys + k.keys / 3, 5 * k.keys};
                k.base = bases[c];
                const unsigned positions = k.base + k.rows, ntiles = (positions + k.keys - 1) / k.keys;
                k.tiles = 3;
                k.first_start = ntiles > 3 ? (ntiles - 3) * k.keys : 0;
                run_case(&k);
            }
    printf("PASS: %u cases, %u tiles; this tree's softmax kernels match the reference's probabilities, state and accumulator word for "
           "word (rows of 1 to 2,048 keys, causal and QSA masks), and the scores stay as the GEMM wrote them where a row fits in "
           "registers; guard regions untouched\n",
           g_cases, g_tiles);
    fflush(stdout);

    const Shape shapes[] = {{16, 4, 256, 4096, 0, "Qwen 3.5 9B"}, {16, 4, 256, 4096, 12288, "Qwen 3.5 9B"}, {24, 4, 256, 4096, 0, "Qwen 3.6 27B"},
                            {24, 4, 256, 4096, 12288, "Qwen 3.6 27B"}};
    for (unsigned i = 0; i < sizeof shapes / sizeof shapes[0]; i++) chunk_timing(&shapes[i]);
    softmax_timing(&shapes[0]);
    softmax_timing(&shapes[2]);
    return 0;
}
