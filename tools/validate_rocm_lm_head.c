// Run only on a GPU test host. No model is loaded.
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_lm_head.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-lm-head
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-lm-head [HEAD OFFSET INPUTS]
//
// Qwen4's LM head through its 2-bit copy (lmq2_* in kernels.cu) against the
// full head, dmmv_q8_0_fast over every row. For 1 to 32 tokens:
//   - each row's exact logit lies within the bound of its first-pass score;
//   - the token is the full head's argmax, ties to the lower row, with the
//     launches in order and with them started early, as the engine starts them;
//   - a sampled token's list has each row the full head has in it, with the
//     same logit, for one request's settings and for a slot pass's; the lists
//     are made for up to eight tokens at a time;
//   - a first pass for the scores alone, as a draft takes it, leaves the same
//     scores, and the bounds and the threshold as they were.
// The head is random, 248,320 x 2,048 in Q8_0, with some rows repeated so that
// their logits tie; each input leans toward a few rows, as a model's does. With
// arguments, the head is read from byte OFFSET of HEAD (a GGUF file's
// output.weight) and the inputs, rows of 2,048 floats, from INPUTS. Then it
// times the head from the 4-bit and the 2-bit copy, and for more than eight
// tokens the 2-bit one in eights and at once.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { unsigned M, K, a_offset, x_offset, y_offset, acc_mode; } DmmvPush;
typedef struct { unsigned V, K, T; } Q4Push;
typedef struct { unsigned nb; } FinalPush;
typedef struct { unsigned V, T, flags, target, rows; } Q2Push;
typedef struct { unsigned V, K, T, k, cap; float margin; unsigned anchor; } SamplePush;
typedef struct { unsigned V, K, T, cap, k[8], anchor[8]; float margin[8]; } SampleRowsPush;

enum { V = 248320, K = 2048, KB8 = K / 32, TMAX = 32, LIST_T = 8, CAP = 2048, TOP_J = 4 };
enum { GROUP = (64 + 4 * 32 * 4 + 32 * 32 * 4) * 4, FINE = 32 * 16 + 32, INPUT = 2048 + 32 * 16 + 64 };  // kernels.cu, bytes
enum { KEEP = 1, CHAIN = 2, SCORES = 4, PASS2_MOST = 256 };                                               // kernels.cu, forward_cuda.zig

static CudaCtx *ctx;
static const char *src;
static uint32_t g_total;  // ForwardCuda.chain_total

static void fail(const char *what) {
    fprintf(stderr, "FAIL: %s (%s)\n", what, cuda_last_error());
    exit(1);
}
static void *host(size_t bytes) {
    void *p = malloc(bytes);
    if (!p) fail("host allocation");
    return p;
}
static void *file(const char *name, long long at, size_t *bytes) {
    FILE *f = fopen(name, "rb");
    if (!f) fail(name);
    if (*bytes == 0) {
        if (fseeko(f, 0, SEEK_END)) fail(name);
        *bytes = (size_t)ftello(f);
    }
    char *s = host(*bytes + 1);
    if (fseeko(f, at, SEEK_SET) || fread(s, 1, *bytes, f) != *bytes) fail(name);
    fclose(f);
    s[*bytes] = 0;
    return s;
}
static CudaBuf *buffer(const void *data, size_t bytes) {
    CudaBuf *b = cuda_create_buffer(ctx, bytes);
    if (!b) fail("device allocation");
    void *z = data ? NULL : calloc(bytes, 1);
    cuda_upload(ctx, b, data ? data : z, bytes);
    free(z);
    return b;
}
static CudaPipe *pipe(const char *name) {
    CudaPipe *p = cuda_create_pipeline(ctx, src, name, NULL, 0);
    if (!p) {
        fprintf(stderr, "compile %s\n", name);
        fail("kernel");
    }
    return p;
}

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 32);
}
static float g_normal[65536];
static float normal(void) { return g_normal[rnd() >> 16]; }
static void normals(void) {
    for (int i = 0; i < 65536; i += 2) {
        const double u = (rnd() + 1.0) / 4294967297.0, a = rnd() * (6.283185307179586 / 4294967296.0), m = sqrt(-2.0 * log(u));
        g_normal[i] = (float)(m * cos(a));
        g_normal[i + 1] = (float)(m * sin(a));
    }
}
// A normal F16 for f in [2^-14, 65504).
static uint16_t half_of(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)((((u >> 23) - 112u) << 10) | (u >> 13 & 0x3ffu));
}
static float half_value(uint16_t h) { return ldexpf((float)((h & 0x3ffu) | 0x400u), (int)(h >> 10 & 31u) - 25); }

static unsigned char *h_head;
static float *h_inputs;
static unsigned n_inputs;
static const unsigned char *block_of(unsigned row, unsigned b) { return h_head + ((size_t)row * KB8 + b) * 34; }
static float weight(unsigned row, unsigned i) {
    const unsigned char *b = block_of(row, i / 32);
    return half_value((uint16_t)(b[0] | b[1] << 8)) * (float)(signed char)b[2 + i % 32];
}
// The norms spread as the model's do: 0.8 at the median, twice that at the top.
static void random_head(void) {
    h_head = host((size_t)V * KB8 * 34);
    for (size_t r = 0; r < V; r++) {
        const float s = 0.8f / sqrtf(K) * expf(0.25f * normal());
        for (size_t b = 0; b < KB8; b++) {
            float w[32], big = 1e-3f * s;
            for (int i = 0; i < 32; i++) {
                w[i] = s * normal();
                big = fmaxf(big, fabsf(w[i]));
            }
            const uint16_t h = half_of(big / 127.0f);
            const float d = half_value(h);
            unsigned char *o = h_head + (r * KB8 + b) * 34;
            o[0] = (unsigned char)(h & 0xff);
            o[1] = (unsigned char)(h >> 8);
            for (int i = 0; i < 32; i++) o[2 + i] = (unsigned char)(signed char)fmaxf(-127.0f, fminf(127.0f, rintf(w[i] / d)));
        }
    }
    // Rows that tie: 64 pairs, the copy above or below its original.
    for (int i = 0; i < 64; i++) memcpy(h_head + (size_t)(V - 1 - 97 * i) * KB8 * 34, h_head + (size_t)(5 + 131 * i) * KB8 * 34, KB8 * 34);
}
static void random_inputs(void) {
    n_inputs = 512;
    h_inputs = host((size_t)n_inputs * K * 4);
    for (unsigned n = 0; n < n_inputs; n++) {
        float *x = h_inputs + (size_t)n * K;
        for (int i = 0; i < K; i++) x[i] = 2.9f * normal();
        // Three rows ahead of the rest, the first of them a repeated one now and then.
        for (int j = 0; j < 3; j++) {
            const unsigned r = j == 0 && n % 4 == 0 ? 5 + 131 * (n / 4 % 64) : rnd() % V;
            const float a = (30.0f - 3.0f * (float)j) / 0.8f;
            for (int i = 0; i < K; i++) x[i] += a * weight(r, (unsigned)i);
        }
    }
}

static CudaBuf *q8, *nib, *sc, *rowce, *codes, *fine;                              // the heads
static CudaBuf *x_all, *xq_all, *full, *scores4, *upper_all, *est_all, *keys_all, *done, *thr_all, *part, *out_all, *chain;
static CudaBuf *gtop, *gtrow, *tau_all, *count_all, *listed_all, *all, *cand_all;  // sampling
static CudaPipe *p_full, *p4_q, *p4_1[3], *p4_2, *p4_f, *p2_q, *p2_in, *p2_1[TMAX + 1], *p2_2, *p2_cand[LIST_T + 1];
static CudaPipe *s_top, *s_tau, *s_tau_rows, *s_sel, *s_sel_rows, *s_cand4[LIST_T + 1];

static void launch(CudaCmd *cmd, CudaPipe *p, unsigned gx, unsigned gy, unsigned bx, CudaBuf **bufs, unsigned n, const void *push, size_t size, int early) {
    const uint32_t grid[3] = {gx, gy, 1}, blk[3] = {bx, 1, 1};
    if (early) rocm_dispatch_unordered(cmd, p, grid, blk, bufs, n, push, size, 0);
    else cuda_dispatch(cmd, p, grid, blk, bufs, n, push, size, 0);
}
#define LAUNCH(cmd, p, gx, gy, bx, push, early, ...)                                                  \
    do {                                                                                              \
        CudaBuf *a_[] = {__VA_ARGS__};                                                                \
        launch(cmd, p, gx, gy, bx, a_, sizeof a_ / sizeof a_[0], &(push), sizeof(push), early);       \
    } while (0)
static void wait_done(CudaCmd *cmd) {
    if (!rocm_commit_and_wait_checked(cmd)) fail("launch");
}

// ForwardCuda.lmQ4ArgmaxDispatch's launches; pass 1 alone for a sampled token.
static void head4(CudaCmd *cmd, unsigned T, unsigned rows, int greedy) {
    const Q4Push p = {rows, K, T};
    const FinalPush f = {(rows + 255) / 256};
    LAUNCH(cmd, p4_1[T == 1 ? 0 : T <= 4 ? 1 : 2], f.nb, 1, 256, p, 0, nib, sc, x_all, q8, scores4, keys_all, done, thr_all);
    if (!greedy) return;
    LAUNCH(cmd, p4_2, f.nb, 1, 256, p, 0, scores4, rowce, thr_all, q8, x_all, part);
    LAUNCH(cmd, p4_f, T, 1, 256, f, 0, part, out_all);
}
// The rows of b from `first` on, `bytes` each.
static CudaBuf *from(CudaBuf *b, unsigned first, size_t bytes) {
    static CudaBuf *views[64];  // the launches recorded with a view keep its address
    static unsigned at;
    CudaBuf **v = &views[at++ % 64];
    if (*v) cuda_free_buffer(*v);
    if (!(*v = cuda_alias_buffer(b, first * bytes, (TMAX - first) * bytes))) fail("view");
    return *v;
}
// ForwardCuda.lmQ2Dispatch's launches, for the tokens from `first` on. `keep`:
// 1 the scores too, 2 (not with `greedy`) nothing but them.
static void head2_at(CudaCmd *cmd, unsigned first, unsigned T, unsigned rows, int greedy, int keep, int early) {
    CudaBuf *x = from(x_all, first, K * 4), *xq = from(xq_all, first, INPUT), *upper = from(upper_all, first, (size_t)V * 4), *est = from(est_all, first, (size_t)V * 4);
    CudaBuf *keys = from(keys_all, first, 8), *thr = from(thr_all, first, 16), *out = from(out_all, first, 4);
    Q2Push p = {rows, T, (keep ? KEEP : 0u) | (early ? CHAIN : 0u) | (keep == 2 ? SCORES : 0u), 0, V};
    const unsigned blocks = (T * ((rows + 31) / 32) + 63) / 64;
    LAUNCH(cmd, p2_in, T, 1, 256, p, 0, x, xq, chain);
    if (early) p.target = g_total += T;
    const unsigned wide = T > 8 ? 512 : 256;
    LAUNCH(cmd, p2_1[T], (rows + wide - 1) / wide, 1, wide, p, early, codes, xq, x, q8, upper, est, keys, done, thr, chain);
    if (early) p.target = g_total += 1;
    if (greedy) LAUNCH(cmd, p2_2, blocks < PASS2_MOST ? blocks : PASS2_MOST, 1, 256, p, early, codes, fine, xq, upper, thr, q8, x, keys, done, out, chain);
}
static unsigned g_at_once = TMAX;
static void head2(CudaCmd *cmd, unsigned T, unsigned rows, int greedy, int keep, int early) {
    for (unsigned t = 0; t < T; t += g_at_once) head2_at(cmd, t, T - t < g_at_once ? T - t : g_at_once, rows, greedy, keep, early);
}
// The lists behind head2(keep) (ForwardCuda.lmQ4SampleDispatch), or behind head4.
static void lists_at(CudaCmd *cmd, unsigned first, unsigned T, unsigned k, unsigned anchor, float margin, int two) {
    CudaBuf *x = from(x_all, first, K * 4), *xq = from(xq_all, first, INPUT), *upper = from(upper_all, first, (size_t)V * 4), *est = from(est_all, first, (size_t)V * 4);
    CudaBuf *thr = from(thr_all, first, 16), *tau = from(tau_all, first, 4), *count = from(count_all, first, 4), *listed = from(listed_all, first, 4), *cand = from(cand_all, first, CAP * 8);
    const SamplePush p = {V, K, T, k, CAP, margin, anchor};
    const Q2Push c = {V, T, 0, 0, V};
    const unsigned nb = V / 256;
    LAUNCH(cmd, s_top, nb, 1, 256, p, 0, two ? est : scores4, gtop, gtrow);
    LAUNCH(cmd, s_tau, T, 1, 1024, p, 0, gtop, gtrow, thr, q8, x, tau, count, listed);
    if (two) LAUNCH(cmd, p2_cand[T], nb, 1, 256, c, 0, codes, fine, xq, upper, est, tau, q8, x, all, count);
    else LAUNCH(cmd, s_cand4[T], nb, 1, 256, p, 0, scores4, rowce, thr, tau, q8, x, all, count);
    LAUNCH(cmd, s_sel, T, 1, 1024, p, 0, all, count, tau, cand, listed);
}
static void lists(CudaCmd *cmd, unsigned T, unsigned k, unsigned anchor, float margin, int two) {
    for (unsigned t = 0; t < T; t += LIST_T) lists_at(cmd, t, T - t < LIST_T ? T - t : LIST_T, k, anchor, margin, two);
}
static void lists_rows(CudaCmd *cmd, unsigned first, const SampleRowsPush *r) {
    CudaBuf *x = from(x_all, first, K * 4), *xq = from(xq_all, first, INPUT), *upper = from(upper_all, first, (size_t)V * 4), *est = from(est_all, first, (size_t)V * 4);
    CudaBuf *thr = from(thr_all, first, 16), *tau = from(tau_all, first, 4), *count = from(count_all, first, 4), *listed = from(listed_all, first, 4), *cand = from(cand_all, first, CAP * 8);
    const SamplePush p = {V, K, r->T, 0, CAP, 0.0f, 0};
    const Q2Push c = {V, r->T, 0, 0, V};
    const unsigned nb = V / 256;
    LAUNCH(cmd, s_top, nb, 1, 256, p, 0, est, gtop, gtrow);
    LAUNCH(cmd, s_tau_rows, r->T, 1, 1024, *r, 0, gtop, gtrow, thr, q8, x, tau, count, listed);
    LAUNCH(cmd, p2_cand[r->T], nb, 1, 256, c, 0, codes, fine, xq, upper, est, tau, q8, x, all, count);
    LAUNCH(cmd, s_sel_rows, r->T, 1, 1024, *r, 0, all, count, tau, cand, listed);
}

static float *h_full, *h_upper, *h_est;
static unsigned g_wrong, g_outside, g_lists, g_bad_lists, g_scores, g_bad_scores;
static double g_most = -1.0;
static int by_int(const void *a, const void *b) { return *(const int *)a - *(const int *)b; }
static void set_inputs(unsigned from, unsigned T) {
    float *h = host((size_t)T * K * 4);
    for (unsigned t = 0; t < T; t++) memcpy(h + (size_t)t * K, h_inputs + (size_t)((from + t) % n_inputs) * K, K * 4);
    cuda_upload(ctx, x_all, h, (size_t)T * K * 4);
    free(h);
}
static void full_head(unsigned T) {
    const DmmvPush p = {V, K, 0, 0, 0, 0};
    CudaCmd *cmd = cuda_begin_command(ctx);
    LAUNCH(cmd, p_full, V, T, 64, p, 0, q8, x_all, full);
    wait_done(cmd);
    cuda_download(ctx, full, h_full, (size_t)T * V * 4);
}
static unsigned argmax(const float *l, unsigned rows) {
    unsigned b = 0;
    for (unsigned r = 1; r < rows; r++) if (l[r] > l[b]) b = r;
    return b;
}
static void check_tokens(unsigned T, unsigned rows, int early, const char *what) {
    uint32_t got[TMAX];
    cuda_download(ctx, out_all, got, T * 4);
    for (unsigned t = 0; t < T; t++) {
        const unsigned want = argmax(h_full + (size_t)t * V, rows);
        if (got[t] == want) continue;
        if (g_wrong++ < 8) fprintf(stderr, "%s, T=%u, %u rows, early=%d: token %u is row %u, not %u\n", what, T, rows, early, t, got[t], want);
    }
}
// A first pass for the scores alone, over `rows` rows, after one for all: h_est and h_upper hold what that one left.
static void check_scores(unsigned T, unsigned rows, int early) {
    static float *a, *u;
    if (!a) a = host((size_t)TMAX * V * 4), u = host((size_t)TMAX * V * 4);
    float thr[2][TMAX * 4];
    memset(a, 0x7f, (size_t)T * V * 4);
    cuda_upload(ctx, est_all, a, (size_t)T * V * 4);
    cuda_download(ctx, thr_all, thr[0], sizeof thr[0]);
    CudaCmd *cmd = cuda_begin_command(ctx);
    head2(cmd, T, rows, 0, 2, early);
    wait_done(cmd);
    cuda_download(ctx, est_all, a, (size_t)T * V * 4);
    cuda_download(ctx, upper_all, u, (size_t)T * V * 4);
    cuda_download(ctx, thr_all, thr[1], sizeof thr[1]);
    int bad = memcmp(thr[0], thr[1], sizeof thr[0]) != 0 || memcmp(u, h_upper, (size_t)T * V * 4) != 0;
    // Launches for part of the tokens start at a token's whole vocabulary.
    for (unsigned t = 0; t < T; t++) bad |= memcmp(a + (size_t)t * rows, h_est + (size_t)t * V, rows * 4) != 0;
    g_scores++;
    if (bad && g_bad_scores++ < 8) fprintf(stderr, "scores alone, T=%u, %u rows, early=%d: other words\n", T, rows, early);
}
// Token t's list against the full head's rows at or above the exact floor.
static unsigned check_list(unsigned t, unsigned k, unsigned anchor, float margin) {
    static unsigned char *seen;
    if (!seen) seen = host(V);
    const float *l = h_full + (size_t)t * V;
    float best[264];  // the k best, in order
    unsigned n_best = 0, want = 0, bad = 0;
    for (unsigned r = 0; r < V; r++) {
        if (n_best == k && !(l[r] > best[k - 1])) continue;
        unsigned i = n_best < k ? n_best++ : k - 1;
        for (; i > 0 && best[i - 1] < l[r]; i--) best[i] = best[i - 1];
        best[i] = l[r];
    }
    const float floor = fmaxf(best[k - 1], best[anchor - 1] - margin);
    for (unsigned r = 0; r < V; r++) want += l[r] >= floor;
    uint32_t n[TMAX], c[TMAX];
    cuda_download(ctx, listed_all, n, sizeof n);
    cuda_download(ctx, count_all, c, sizeof c);
    static struct { float value; uint32_t row; } h[TMAX * CAP];
    cuda_download(ctx, cand_all, h, sizeof h);
    if (n[t] != want) bad++;
    memset(seen, 0, V);
    for (unsigned i = 0; i < n[t] && i < CAP; i++) {
        const unsigned r = h[t * CAP + i].row;
        if (r >= V || seen[r] || h[t * CAP + i].value != l[r] || l[r] < floor) bad++;
        else seen[r] = 1;
    }
    g_lists++;
    if (bad && g_bad_lists++ < 8) fprintf(stderr, "list of token %u (top %u, anchor %u, margin %g): %u rows, not %u, or others\n", t, k, anchor, margin, n[t], want);
    return c[t];
}

static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1e6 + (double)t.tv_nsec * 1e-3;
}
static int by_double(const void *a, const void *b) {
    const double p = *(const double *)a, q = *(const double *)b;
    return p < q ? -1 : p > q;
}
// Median time of one head, over inputs that change from one to the next; k = -1u:
// of a first pass for the scores alone.
static double timed(int two, unsigned T, unsigned rows, unsigned k) {
    enum { REPS = 25, EACH = 8 };
    double us[REPS];
    for (int r = 0; r < REPS + 3; r++) {
        set_inputs((unsigned)r * 37, T);
        CudaCmd *cmd = cuda_begin_command(ctx);
        const double t0 = now_us();
        for (int i = 0; i < EACH; i++) {
            if (two) head2(cmd, T, rows, k == 0, k == -1u ? 2 : k != 0, 1);
            else head4(cmd, T, rows, k == 0);
            if (k && k != -1u) lists(cmd, T, k, 1, 30.0f, two);
        }
        wait_done(cmd);
        if (r >= 3) us[r - 3] = (now_us() - t0) / EACH;
    }
    qsort(us, REPS, sizeof us[0], by_double);
    return us[REPS / 2];
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (!(ctx = cuda_init(0))) fail("cuda_init");
    size_t bytes = 0;
    src = file("src/shaders/cuda/kernels.cu", 0, &bytes);
    normals();
    if (argc >= 4) {
        bytes = (size_t)V * KB8 * 34;
        h_head = file(argv[1], atoll(argv[2]), &bytes);
        bytes = 0;
        h_inputs = file(argv[3], 0, &bytes);
        n_inputs = (unsigned)(bytes / (K * 4));
    } else {
        random_head();
        random_inputs();
    }
    p_full = pipe("dmmv_q8_0_fast");
    p4_q = pipe("lmq4_quantize_search");
    p4_1[0] = pipe("lmq4_pass1_t1"), p4_1[1] = pipe("lmq4_pass1_t4"), p4_1[2] = pipe("lmq4_pass1_t8");
    p4_2 = pipe("lmq4_pass2"), p4_f = pipe("lmq4_finalize");
    p2_q = pipe("lmq2_quantize"), p2_in = pipe("lmq2_input"), p2_2 = pipe("lmq2_pass2");
    CudaPipe *t8 = pipe("lmq2_pass1_t8"), *c1 = pipe("lmq2_cand_t1"), *c4 = pipe("lmq2_cand_t4"), *c8 = pipe("lmq2_cand_t8");
    CudaPipe *one = pipe("lmq4_sample_cand"), *shared = pipe("lmq4_sample_cand_rows");
    CudaPipe *t16 = pipe("lmq2_pass1_t16"), *t32 = pipe("lmq2_pass1_t32");
    static const char *names[] = {"", "lmq2_pass1_t1", "lmq2_pass1_t2", "lmq2_pass1_t3", "lmq2_pass1_t4"};
    for (int t = 1; t <= TMAX; t++) p2_1[t] = t <= 4 ? pipe(names[t]) : t <= 8 ? t8 : t <= 16 ? t16 : t32;
    for (int t = 1; t <= LIST_T; t++) {
        p2_cand[t] = t == 1 ? c1 : t <= 4 ? c4 : c8;
        s_cand4[t] = t == 1 ? one : shared;
    }
    s_top = pipe("lmq4_sample_top"), s_tau = pipe("lmq4_sample_tau_top"), s_tau_rows = pipe("lmq4_sample_tau_top_rows");
    s_sel = pipe("lmq4_sample_select_tau"), s_sel_rows = pipe("lmq4_sample_select_tau_rows");
    rocm_direct_launches(ctx, 1);

    q8 = buffer(h_head, (size_t)V * KB8 * 34);
    nib = buffer(NULL, (size_t)V * KB8 * 16), sc = buffer(NULL, (size_t)V * KB8 * 4), rowce = buffer(NULL, (size_t)V * 8);
    codes = buffer(NULL, (size_t)(V / 32) * GROUP), fine = buffer(NULL, (size_t)V * FINE);
    x_all = buffer(NULL, TMAX * K * 4), xq_all = buffer(NULL, TMAX * INPUT);
    full = buffer(NULL, (size_t)TMAX * V * 4), scores4 = buffer(NULL, (size_t)TMAX * V * 4), upper_all = buffer(NULL, (size_t)TMAX * V * 4), est_all = buffer(NULL, (size_t)TMAX * V * 4);
    keys_all = buffer(NULL, TMAX * 8), done = buffer(NULL, 64), thr_all = buffer(NULL, TMAX * 16), part = buffer(NULL, TMAX * (V / 256 + 1) * 8);
    out_all = buffer(NULL, TMAX * 4), chain = buffer(NULL, 256);
    gtop = buffer(NULL, TMAX * (V / 256) * TOP_J * 4), gtrow = buffer(NULL, TMAX * (V / 256) * TOP_J * 4);
    tau_all = buffer(NULL, TMAX * 4), count_all = buffer(NULL, TMAX * 4), listed_all = buffer(NULL, TMAX * 4), all = buffer(NULL, (size_t)LIST_T * V * 8), cand_all = buffer(NULL, TMAX * CAP * 8);
    {
        const Q4Push p4 = {V, K, 1};
        const Q2Push p2 = {V, 1, 0, 0, V};
        CudaCmd *cmd = cuda_begin_command(ctx);
        LAUNCH(cmd, p4_q, V / 32, 1, 32, p4, 0, q8, nib, sc, rowce);
        wait_done(cmd);
        cmd = cuda_begin_command(ctx);
        const double t0 = now_us();
        LAUNCH(cmd, p2_q, V / 32, 1, 32, p2, 0, q8, codes, fine);
        wait_done(cmd);
        printf("2-bit copy made in %.1f ms: %.1f MB, and %.1f MB for sampling\n", (now_us() - t0) * 1e-3, (double)(V / 32) * GROUP * 1e-6, (double)V * FINE * 1e-6);
    }

    h_full = host((size_t)TMAX * V * 4), h_upper = host((size_t)TMAX * V * 4), h_est = host((size_t)TMAX * V * 4);
    static int near[8192];
    unsigned n_near = 0;
    double sum_near = 0;
    static const unsigned some[] = {65536, 4097, 33, 1};
    static const struct { unsigned k, anchor; float margin; } kinds[] = {{20, 1, 21.0f}, {64, 1, 30.0f}, {128, 1, 3.0f}, {264, 201, 30.0f}, {1, 1, 0.0f}};
    double rescored[5] = {0};
    unsigned n_kind[5] = {0};
    for (unsigned n = 0, i = 0; n < 200; n++) {
        const unsigned T = n < 80 ? 1 + n % 8 : 9 + (n - 80) % 24, kind = n < 80 ? n / 8 % 5 : (n - 80) / 24;
        set_inputs(i, T);
        i += T;
        full_head(T);
        for (int early = 0; early < 2; early++) {
            CudaCmd *cmd = cuda_begin_command(ctx);
            head2(cmd, T, V, 1, 1, early);
            wait_done(cmd);
            check_tokens(T, V, early, "greedy");
            const unsigned rows = some[(n + (unsigned)early) % 4];
            cmd = cuda_begin_command(ctx);
            head2(cmd, T, rows, 1, 0, early);
            wait_done(cmd);
            check_tokens(T, rows, early, "greedy");
        }
        CudaCmd *cmd = cuda_begin_command(ctx);
        head2(cmd, T, V, 0, 1, 1);
        lists(cmd, T, kinds[kind].k, kinds[kind].anchor, kinds[kind].margin, 1);
        wait_done(cmd);
        for (unsigned t = 0; t < T; t++) rescored[kind] += check_list(t, kinds[kind].k, kinds[kind].anchor, kinds[kind].margin), n_kind[kind]++;
        cuda_download(ctx, upper_all, h_upper, (size_t)T * V * 4);
        cuda_download(ctx, est_all, h_est, (size_t)T * V * 4);
        for (unsigned t = 0; t < T; t++) {
            const float *l = h_full + (size_t)t * V, *u = h_upper + (size_t)t * V, *a = h_est + (size_t)t * V;
            const float best = l[argmax(a, V)];
            int c = 0;
            for (unsigned r = 0; r < V; r++) {
                const double off = fabs((double)l[r] - a[r]) / ((double)u[r] - a[r]);
                if (!(off <= 1.0)) g_outside++;
                if (off > g_most) g_most = off;
                c += u[r] >= best;
            }
            near[n_near++] = c;
            sum_near += c;
        }
        check_scores(T, n % 3 ? 98304 : V, n % 2);
        // A slot pass: each row its own settings, some of them greedy.
        cmd = cuda_begin_command(ctx);
        head2(cmd, T, V, 1, 1, 1);
        for (unsigned t0 = 0; t0 < T; t0 += LIST_T) {
            SampleRowsPush rp = {V, K, T - t0 < LIST_T ? T - t0 : LIST_T, CAP, {0}, {0}, {0}};
            for (unsigned t = 0; t < rp.T; t++) {
                const unsigned j = (n + t0 + t) % 6;
                if (j < 5) rp.k[t] = kinds[j].k, rp.anchor[t] = kinds[j].anchor, rp.margin[t] = kinds[j].margin;
            }
            lists_rows(cmd, t0, &rp);
        }
        wait_done(cmd);
        check_tokens(T, V, 1, "slot pass");
        for (unsigned t = 0; t < T; t++) {
            uint32_t l[TMAX];
            const unsigned j = (n + t) % 6;
            if (j < 5) check_list(t, kinds[j].k, kinds[j].anchor, kinds[j].margin);
            else if (cuda_download(ctx, listed_all, l, sizeof l), l[t]) g_bad_lists++;
        }
    }
    // Inputs with no best row: all zero (every logit ties) and not a number.
    {
        float *h = calloc(2 * K, 4);
        for (int i = 0; i < K; i++) h[K + i] = NAN;
        cuda_upload(ctx, x_all, h, 2 * K * 4);
        free(h);
        uint32_t got[2], c[64];
        CudaCmd *cmd = cuda_begin_command(ctx);
        head2(cmd, 2, V, 1, 0, 1);
        wait_done(cmd);
        cuda_download(ctx, out_all, got, sizeof got);
        if (got[0] != 0 || got[1] != 0) g_wrong++, fprintf(stderr, "zero and NaN inputs: rows %u and %u, not 0\n", got[0], got[1]);
        cuda_download(ctx, chain, c, sizeof c);
        if (c[0] != g_total || c[2]) fail("a launch gave up waiting, or the block counts disagree");
    }
    qsort(near, n_near, sizeof near[0], by_int);
    printf("%s: %u wrong tokens; %u of %u bounds missed, the largest error %.3f of its bound; %u of %u lists and %u of %u scores alone differ\n",
           g_wrong || g_outside || g_bad_lists || g_bad_scores ? "FAIL" : "PASS", g_wrong, g_outside, n_near * V, g_most, g_bad_lists, g_lists, g_bad_scores, g_scores);
    printf("rows rescored for a greedy token: median %d, mean %.0f, p90 %d, most %d\n", near[n_near / 2], sum_near / n_near, near[n_near * 9 / 10], near[n_near - 1]);
    printf("rows rescored for a sampled token:");
    for (int k = 0; k < 5; k++) printf(" top %u %.0f%s", kinds[k].k, rescored[k] / n_kind[k], k < 4 ? "," : "\n");
    if (g_wrong || g_outside || g_bad_lists || g_bad_scores) return 1;

    printf("\nus a head, 4-bit and 2-bit copy: greedy over 65,536 rows, over all, a list of the top 20, of the top 64\n");
    static const unsigned tokens[] = {1, 2, 3, 4, 6, 8};
    for (int j = 0; j < 6; j++) {
        const unsigned T = tokens[j];
        printf("  %u tokens:", T);
        for (int k = 0; k < 4; k++) {
            const unsigned rows = k == 0 ? 65536 : V, top = k == 2 ? 20 : k == 3 ? 64 : 0;
            const double a = timed(0, T, rows, top), b = timed(1, T, rows, top);
            printf("   %6.1f %6.1f", a, b);
        }
        printf("\n");
    }
    printf("us a head, 2-bit copy, in eights and at once: greedy over 98,304 rows, over all; the scores alone over the same\n");
    static const unsigned more[] = {9, 12, 16, 20, 24, 32};
    for (int j = 0; j < 6; j++) {
        printf("  %u tokens:", more[j]);
        for (int k = 0; k < 4; k++) {
            const unsigned rows = k % 2 ? V : 98304, top = k < 2 ? 0 : -1u;
            g_at_once = 8;
            const double a = timed(1, more[j], rows, top);
            g_at_once = TMAX;
            printf("   %6.1f %6.1f", a, timed(1, more[j], rows, top));
        }
        printf("\n");
    }
    return 0;
}
