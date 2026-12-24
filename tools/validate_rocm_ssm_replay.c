// Run only on a GPU test host. No model is loaded.
// git show <reference>:src/shaders/cuda/kernels.cu > /tmp/zinc-ssm-reference.cu
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_ssm_replay.c
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-ssm-replay
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-ssm-replay /tmp/zinc-ssm-reference.cu
//
// A Qwen4 verify after a rejected one: the reference's ssm_state_rollback
// launch and then its ssm_decode_fused_pp, against this tree's
// ssm_decode_fused_pp_replay, which replays the rejection inside the scan.
// Each case runs a chain of verifies, every one but the last rejected at a
// random row, with the buffers trading roles as the host's do: the
// reference swaps the live state and pp_prev after each scan and rolls back
// into the live state; this tree leaves the rollback to the next scan, which
// writes the state before it back into pp_prev and the state after it over
// the live state. After every verify the live state, pp_prev, the update
// vectors, the output, the conv ring and the seven conv history rows, each
// with a guard region after it, must match word for word. The first verify
// of a chain (nothing to replay) runs ssm_decode_fused_pp on both sides, so
// this tree's ssm_decode_fused_pp is checked against the reference's too.
// The cases cover Qwen4's shape and two small ones, F32 and F16 conv
// kernels, A and dt bias, every gated-norm flag with and without the
// prefetch (d_conv 4), and 2 to 8 rows per verify. With the prefetch they run
// again with ssm_decode_fused_pp_chain in place of both of this tree's scans,
// its wait already met; it must count its n_group blocks done each time.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    unsigned conv_channels, d_conv, kernel_is_f16, state_offset;
    unsigned dt_rank, d_inner, d_state, n_group;
    unsigned ssm_a_is_f16, dt_bias_is_f16, gn_flags, n_tok;
} FusedPush;
typedef struct { FusedPush base; unsigned n_replay; } ReplayPush;
typedef struct { FusedPush base; unsigned n_replay, target; } ChainPush;
typedef struct { unsigned n_group, n_tok; } RollbackPush;
enum { D = 128, TOK_MAX = 8, HIST = 7, GUARD = 1024, REF = 0, CUR = 1 };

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
static uint64_t g_rng = 0xbb67ae8584caa73bull;
static uint32_t rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 32);
}
static float normal(void) {
    float u = ((float)rnd() + 1.0f) / 4294967296.0f, v = (float)rnd() / 4294967296.0f;
    return sqrtf(-2.0f * logf(u)) * cosf(6.2831853f * v);
}
static void fill(float *x, size_t n, float scale) {
    for (size_t i = 0; i < n; i++) x[i] = scale * normal();
}
static uint16_t half(unsigned sign, int lo, int hi) {
    const unsigned e = (unsigned)(15 + lo + (int)(rnd() % (unsigned)(hi - lo + 1)));
    return (uint16_t)((sign << 15) | (e << 10) | (rnd() & 0x3ffu));
}

typedef struct { unsigned n_group, d_conv; } Shape;
typedef struct { unsigned conv_channels, dt_rank, d_inner, conv_len, state_len, vec_len; } Dims;
static Dims dims(Shape s) {
    Dims d;
    d.dt_rank = 2 * s.n_group;
    d.d_inner = d.dt_rank * D;
    d.conv_channels = d.d_inner + 2 * s.n_group * D;
    d.conv_len = (s.d_conv - 1) * d.conv_channels;
    d.state_len = d.dt_rank * D * D;
    d.vec_len = (TOK_MAX - 1) * (3 * s.n_group * D + 2 * s.n_group); // zinc_ssm_vec_stride rows
    return d;
}

static CudaCtx *ctx[2];
static CudaPipe *pp[2], *rollback, *replay, *chained;
static CudaBuf *chain_buf;
static unsigned chain_total;
static unsigned g_cases, g_verifies;

static CudaBuf *buffer(CudaCtx *c, const void *data, size_t bytes) {
    CudaBuf *b = cuda_create_buffer(c, bytes);
    if (!b) fail("device allocation");
    if (data) cuda_upload(c, b, data, bytes);
    return b;
}

// One side's buffers. live and prev are the two recurrent states, conv the
// live ring, hist the rows the scan keeps; each with GUARD words after it.
typedef struct {
    CudaBuf *kernel, *dt, *a, *norm, *qkv, *alpha, *beta, *z, *out, *vec;
    CudaBuf *live, *prev, *conv, *hist[HIST];
} Side;

static void dispatch(CudaCmd *cmd, CudaPipe *p, Side *v, CudaBuf *state, CudaBuf *state_out, unsigned n_group, const void *push, size_t size) {
    const uint32_t grid[3] = {n_group, 1, 1}, blk[3] = {512, 1, 1};
    CudaBuf *a[21] = {v->qkv, v->kernel, v->conv, v->dt, v->alpha, v->beta, v->a, state, v->z, v->norm, v->out, state_out, v->vec};
    for (int i = 0; i < HIST; i++) a[13 + i] = v->hist[i];
    a[20] = chain_buf;
    cuda_dispatch(cmd, p, grid, blk, a, p == chained ? 21 : 20, push, size, 0);
}

static void same(CudaBuf *x, CudaBuf *y, size_t words, const char *what, unsigned verify, const float *guard) {
    uint32_t *a = host(words * 4), *b = host(words * 4);
    cuda_download(ctx[REF], x, a, words * 4);
    cuda_download(ctx[CUR], y, b, words * 4);
    for (size_t i = 0; i < words; i++)
        if (a[i] != b[i]) {
            fprintf(stderr, "FAIL: %s differs at word %zu after verify %u: reference %08x, this tree %08x\n", what, i, verify, a[i], b[i]);
            exit(1);
        }
    if (guard && memcmp(a + (words - GUARD), guard, (size_t)GUARD * 4)) {
        fprintf(stderr, "FAIL: %s guard region written after verify %u\n", what, verify);
        exit(1);
    }
    for (size_t i = 0; i < words - (guard ? GUARD : 0); i++)
        if (!isfinite(((float *)a)[i])) {
            fprintf(stderr, "FAIL: %s word %zu is not finite after verify %u\n", what, i, verify);
            exit(1);
        }
    free(a);
    free(b);
}

static void check(Shape sh, int kernel_f16, int ab_f16, unsigned gn, unsigned chain, int use_chained) {
    const Dims d = dims(sh);
    const size_t nk = (size_t)d.conv_channels * sh.d_conv;
    const size_t kernel_bytes = nk * (kernel_f16 ? 2 : 4), ab_bytes = (size_t)d.dt_rank * (ab_f16 ? 2 : 4);
    void *kernel = host(kernel_bytes), *dt = host(ab_bytes), *a = host(ab_bytes);
    for (size_t i = 0; i < nk; i++) {
        if (kernel_f16) ((uint16_t *)kernel)[i] = half(rnd() & 1, -4, 0);
        else ((float *)kernel)[i] = 0.5f * normal();
    }
    for (unsigned h = 0; h < d.dt_rank; h++) {
        if (ab_f16) {
            ((uint16_t *)dt)[h] = half(rnd() & 1, -3, 0);
            ((uint16_t *)a)[h] = half(1, -2, 1);
        } else {
            ((float *)dt)[h] = 0.5f * normal();
            ((float *)a)[h] = -(0.2f + 2.0f * (float)rnd() / 4294967296.0f);
        }
    }
    float *norm = host((size_t)d.d_inner * 4);
    for (unsigned i = 0; i < d.d_inner; i++) norm[i] = 1.0f + 0.1f * normal();
    const size_t conv_words = (size_t)d.conv_len + GUARD, state_words = (size_t)d.state_len + GUARD;
    const size_t vec_words = (size_t)d.vec_len + GUARD;
    float *conv = host(conv_words * 4), *state = host(state_words * 4), *other = host(state_words * 4), *vec = host(vec_words * 4);
    fill(conv, conv_words, 1.0f);
    fill(state, state_words, 0.05f);
    fill(other, state_words, 0.05f);
    fill(vec, vec_words, 1.0f);
    float *hist[HIST];
    for (int i = 0; i < HIST; i++) {
        hist[i] = host(conv_words * 4);
        fill(hist[i], conv_words, 1.0f);
    }
    // Each buffer's guard: its initial tail, which no launch may change.
    Side v[2];
    for (int s = 0; s < 2; s++) {
        v[s].kernel = buffer(ctx[s], kernel, kernel_bytes);
        v[s].dt = buffer(ctx[s], dt, ab_bytes);
        v[s].a = buffer(ctx[s], a, ab_bytes);
        v[s].norm = buffer(ctx[s], norm, (size_t)d.d_inner * 4);
        v[s].qkv = buffer(ctx[s], NULL, (size_t)TOK_MAX * d.conv_channels * 4);
        v[s].alpha = buffer(ctx[s], NULL, (size_t)TOK_MAX * d.dt_rank * 4);
        v[s].beta = buffer(ctx[s], NULL, (size_t)TOK_MAX * d.dt_rank * 4);
        v[s].z = buffer(ctx[s], NULL, (size_t)TOK_MAX * d.d_inner * 4);
        v[s].out = buffer(ctx[s], NULL, (size_t)TOK_MAX * d.d_inner * 4);
        v[s].vec = buffer(ctx[s], vec, vec_words * 4);
        v[s].live = buffer(ctx[s], state, state_words * 4);
        v[s].prev = buffer(ctx[s], other, state_words * 4);
        v[s].conv = buffer(ctx[s], conv, conv_words * 4);
        for (int i = 0; i < HIST; i++) v[s].hist[i] = buffer(ctx[s], hist[i], conv_words * 4);
    }
    // The guards: every state, ring and vector buffer starts from these
    // tails, whichever role it holds later.
    const float *state_guard = state + d.state_len, *other_guard = other + d.state_len;
    float *qkv = host((size_t)TOK_MAX * d.conv_channels * 4), *alpha = host((size_t)TOK_MAX * d.dt_rank * 4);
    float *beta = host((size_t)TOK_MAX * d.dt_rank * 4), *z = host((size_t)TOK_MAX * d.d_inner * 4);
    FusedPush p = {d.conv_channels, sh.d_conv, (unsigned)kernel_f16, rnd() % (sh.d_conv - 1), d.dt_rank, d.d_inner, D,
                   sh.n_group, (unsigned)ab_f16, (unsigned)ab_f16, gn, 0};
    unsigned pending = 0; // this tree's rows owed to its live state
    for (unsigned k = 0; k < chain; k++) {
        const unsigned T = 2 + rnd() % (TOK_MAX - 1);
        p.n_tok = T;
        fill(qkv, (size_t)T * d.conv_channels, 1.0f);
        fill(alpha, (size_t)T * d.dt_rank, 1.0f);
        fill(beta, (size_t)T * d.dt_rank, 1.0f);
        fill(z, (size_t)T * d.d_inner, 1.0f);
        for (int s = 0; s < 2; s++) {
            cuda_upload(ctx[s], v[s].qkv, qkv, (size_t)T * d.conv_channels * 4);
            cuda_upload(ctx[s], v[s].alpha, alpha, (size_t)T * d.dt_rank * 4);
            cuda_upload(ctx[s], v[s].beta, beta, (size_t)T * d.dt_rank * 4);
            cuda_upload(ctx[s], v[s].z, z, (size_t)T * d.d_inner * 4);
        }
        // Reference: a plain ping-pong scan, then the buffers trade places.
        {
            CudaCmd *cmd = cuda_begin_command(ctx[REF]);
            dispatch(cmd, pp[REF], &v[REF], v[REF].live, v[REF].prev, sh.n_group, &p, sizeof p);
            cuda_commit_and_wait(cmd);
            CudaBuf *t = v[REF].live; v[REF].live = v[REF].prev; v[REF].prev = t;
        }
        // This tree: the replaying scan when a rejection is owed, which leaves
        // the roles as they are; otherwise the plain scan and the swap.
        {
            CudaCmd *cmd = cuda_begin_command(ctx[CUR]);
            const ChainPush cp = {p, pending, chain_total};
            if (use_chained) {
                dispatch(cmd, chained, &v[CUR], pending ? v[CUR].prev : v[CUR].live, pending ? v[CUR].live : v[CUR].prev, sh.n_group, &cp, sizeof cp);
            } else if (pending) {
                const ReplayPush rp = {p, pending};
                dispatch(cmd, replay, &v[CUR], v[CUR].prev, v[CUR].live, sh.n_group, &rp, sizeof rp);
            } else {
                dispatch(cmd, pp[CUR], &v[CUR], v[CUR].live, v[CUR].prev, sh.n_group, &p, sizeof p);
            }
            cuda_commit_and_wait(cmd);
            if (!pending) { CudaBuf *t = v[CUR].live; v[CUR].live = v[CUR].prev; v[CUR].prev = t; }
            pending = 0;
        }
        if (*cuda_last_error()) fail("scan");
        if (use_chained) {
            unsigned c[3];
            chain_total += sh.n_group;
            cuda_download(ctx[CUR], chain_buf, c, sizeof c);
            if (c[0] != chain_total || c[2]) {
                fprintf(stderr, "FAIL: %u blocks counted themselves done, not %u, or a wait gave up\n", c[0], chain_total);
                exit(1);
            }
        }
        // The live state holds the state after the verify, pp_prev the one
        // before it. Its guard is the one of whichever host array it began as.
        same(v[REF].out, v[CUR].out, (size_t)T * d.d_inner, "output", k, NULL);
        same(v[REF].vec, v[CUR].vec, vec_words, "update vectors", k, vec + d.vec_len);
        same(v[REF].conv, v[CUR].conv, conv_words, "conv ring", k, NULL);
        for (int i = 0; i < HIST; i++) same(v[REF].hist[i], v[CUR].hist[i], conv_words, "conv history row", k, NULL);
        // The states only: after a replay this tree's live and prev began as
        // the other host array than the reference's (it skips a swap), so
        // their guards differ by design. Each guard is checked on its own below.
        same(v[REF].live, v[CUR].live, d.state_len, "state after the verify", k, NULL);
        same(v[REF].prev, v[CUR].prev, d.state_len, "state before the verify", k, NULL);
        {
            uint32_t *g = host(state_words * 4);
            for (int s = 0; s < 2; s++)
                for (int b = 0; b < 2; b++) {
                    cuda_download(ctx[s], b ? v[s].prev : v[s].live, g, state_words * 4);
                    if (memcmp(g + d.state_len, state_guard, GUARD * 4) && memcmp(g + d.state_len, other_guard, GUARD * 4)) {
                        fprintf(stderr, "FAIL: a state guard region was written after verify %u (%s, %s)\n", k, s == REF ? "reference" : "this tree",
                                b ? "state before" : "state after");
                        exit(1);
                    }
                }
            free(g);
        }
        g_verifies++;
        if (k + 1 == chain) break;
        // Reject: keep 1 .. T - 1 rows. The ring after them is history row
        // c - 1, which trades places with the live ring on both sides.
        const unsigned c = 1 + rnd() % (T - 1);
        for (int s = 0; s < 2; s++) { CudaBuf *t = v[s].conv; v[s].conv = v[s].hist[c - 1]; v[s].hist[c - 1] = t; }
        p.state_offset = (p.state_offset + c) % (sh.d_conv - 1);
        {
            const RollbackPush rb = {sh.n_group, c};
            const uint32_t grid[3] = {sh.n_group, 1, 1}, blk[3] = {512, 1, 1};
            CudaBuf *args[] = {v[REF].prev, v[REF].live, v[REF].vec};
            CudaCmd *cmd = cuda_begin_command(ctx[REF]);
            cuda_dispatch(cmd, rollback, grid, blk, args, 3, &rb, sizeof rb, 0);
            cuda_commit_and_wait(cmd);
            if (*cuda_last_error()) fail("rollback");
        }
        pending = c;
    }
    for (int s = 0; s < 2; s++) {
        CudaBuf *all[] = {v[s].kernel, v[s].dt, v[s].a, v[s].norm, v[s].qkv, v[s].alpha, v[s].beta, v[s].z, v[s].out, v[s].vec, v[s].live, v[s].prev, v[s].conv};
        for (unsigned i = 0; i < sizeof all / sizeof all[0]; i++) cuda_free_buffer(all[i]);
        for (int i = 0; i < HIST; i++) cuda_free_buffer(v[s].hist[i]);
    }
    for (int i = 0; i < HIST; i++) free(hist[i]);
    free(qkv); free(alpha); free(beta); free(z);
    free(kernel); free(dt); free(a); free(norm); free(conv); free(state); free(other); free(vec);
    g_cases++;
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "Pass the reference kernel source path.\n"); return 2; }
    const char *src[2] = {source(argv[1]), source("src/shaders/cuda/kernels.cu")};
    for (int s = 0; s < 2; s++) {
        ctx[s] = cuda_init(0);
        if (!ctx[s]) fail("GPU init");
        pp[s] = cuda_create_pipeline(ctx[s], src[s], "ssm_decode_fused_pp", NULL, 0);
        if (!pp[s]) fail("compile ssm_decode_fused_pp");
    }
    rollback = cuda_create_pipeline(ctx[REF], src[REF], "ssm_state_rollback", NULL, 0);
    replay = cuda_create_pipeline(ctx[CUR], src[CUR], "ssm_decode_fused_pp_replay", NULL, 0);
    chained = cuda_create_pipeline(ctx[CUR], src[CUR], "ssm_decode_fused_pp_chain", NULL, 0);
    if (!rollback || !replay || !chained) fail("compile rollback, replay or the chained scan");
    {
        const unsigned zero[64] = {0};
        chain_buf = buffer(ctx[CUR], zero, sizeof zero);
    }

    static const Shape shapes[] = {{16, 4}, {2, 4}, {4, 3}};
    for (unsigned si = 0; si < sizeof shapes / sizeof shapes[0]; si++)
        for (int kf = 0; kf < 2; kf++)
            for (int ab = 0; ab < 2; ab++)
                for (unsigned gn = 0; gn < 8; gn++) {
                    if ((gn & 4u) && shapes[si].d_conv != 4) continue; // the prefetch needs d_conv 4
                    for (int chained_too = 0; chained_too <= ((gn & 4u) != 0u); chained_too++) check(shapes[si], kf, ab, gn, si == 0 ? 6 : 4, chained_too);
                }
    printf("PASS: %u cases, %u verifies; the replaying scan matches the reference's rollback and scan word for word\n", g_cases, g_verifies);
    return 0;
}
