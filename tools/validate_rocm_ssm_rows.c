// Run only on a GPU test host. No model is loaded.
// git show origin/main:src/shaders/cuda/kernels.cu > /tmp/zinc-ssm-reference.cu
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_ssm_rows.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-ssm-rows
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-ssm-rows /tmp/zinc-ssm-reference.cu
//
// Runs the reference source's ssm_decode_fused once per row, as Qwen4's slot
// rows ran it, and this tree's ssm_decode_fused_rows once for all rows, on
// the same inputs. Eight slots share one conv buffer and one state buffer,
// with a ninth region after them that no row owns. Each case takes three
// steps with the rows in different orders, so state and conv offsets carry
// from step to step. After every step, every word of the output and of
// both whole buffers, the unowned region included, must match. The cases
// cover Qwen4's shape and a small one, F32 and F16 conv kernels, A and dt
// bias, every gated-norm flag, 1 to 8 rows and conv offsets 0 to 2.
// Then it times both for Qwen4's shape, cycling through enough layers that
// the state does not stay in the GPU's last-level cache.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    unsigned conv_channels, d_conv, kernel_is_f16, state_offset;
    unsigned dt_rank, d_inner, d_state, n_group;
    unsigned ssm_a_is_f16, dt_bias_is_f16, gn_flags, n_tok;
} FusedPush;
enum { ROWS_MAX = 8, SLOTS = 8, REGIONS = SLOTS + 1, D = 128 };
typedef struct {
    FusedPush base;
    unsigned conv_stride, state_stride;
    unsigned slot[ROWS_MAX], offset[ROWS_MAX];
} RowsPush;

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
static CudaBuf *buffer(CudaCtx *ctx, const void *data, size_t bytes) {
    CudaBuf *b = cuda_create_buffer(ctx, bytes);
    if (!b) fail("device allocation");
    if (data) cuda_upload(ctx, b, data, bytes);
    return b;
}
static CudaBuf *alias(CudaBuf *base, size_t offset, size_t bytes) {
    CudaBuf *b = cuda_alias_buffer(base, offset, bytes);
    if (!b) fail("alias");
    return b;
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
static void fill(float *x, size_t n, float scale) {
    for (size_t i = 0; i < n; i++) x[i] = scale * normal();
}
// An F16 value with the given sign and a binary exponent from lo to hi.
static uint16_t half(unsigned sign, int lo, int hi) {
    const unsigned e = (unsigned)(15 + lo + (int)(rnd() % (unsigned)(hi - lo + 1)));
    return (uint16_t)((sign << 15) | (e << 10) | (rnd() & 0x3ffu));
}

typedef struct { unsigned n_group, d_conv; } Shape;
typedef struct {
    unsigned conv_channels, dt_rank, d_inner, conv_len, state_len;
} Dims;
static Dims dims(Shape s) {
    Dims d;
    d.dt_rank = 2 * s.n_group; // a block steps heads g and g + n_group
    d.d_inner = d.dt_rank * D;
    d.conv_channels = d.d_inner + 2 * s.n_group * D;
    d.conv_len = (s.d_conv - 1) * d.conv_channels;
    d.state_len = d.dt_rank * D * D;
    return d;
}

typedef struct {
    CudaCtx *ctx;
    CudaPipe *one, *rows;
} Side;

// One layer's weights, the same on both sides.
typedef struct {
    void *kernel, *dt, *a;
    float *norm;
    size_t kernel_bytes, ab_bytes;
} Weights;
static Weights make_weights(Shape s, Dims d, int kernel_f16, int ab_f16) {
    Weights w;
    const size_t nk = (size_t)d.conv_channels * s.d_conv;
    w.kernel_bytes = nk * (kernel_f16 ? 2 : 4);
    w.kernel = host(w.kernel_bytes);
    for (size_t i = 0; i < nk; i++) {
        if (kernel_f16) ((uint16_t *)w.kernel)[i] = half(rnd() & 1, -4, 0);
        else ((float *)w.kernel)[i] = 0.5f * normal();
    }
    w.ab_bytes = (size_t)d.dt_rank * (ab_f16 ? 2 : 4);
    w.dt = host(w.ab_bytes);
    w.a = host(w.ab_bytes);
    for (unsigned h = 0; h < d.dt_rank; h++) {
        if (ab_f16) {
            ((uint16_t *)w.dt)[h] = half(rnd() & 1, -3, 0);
            ((uint16_t *)w.a)[h] = half(1, -2, 1); // negative, so the decay is below 1
        } else {
            ((float *)w.dt)[h] = 0.5f * normal();
            ((float *)w.a)[h] = -(0.2f + 2.0f * (float)rnd() / 4294967296.0f);
        }
    }
    w.norm = host((size_t)d.d_inner * 4);
    for (unsigned i = 0; i < d.d_inner; i++) w.norm[i] = 1.0f + 0.1f * normal();
    return w;
}
static void free_weights(Weights *w) { free(w->kernel); free(w->dt); free(w->a); free(w->norm); }

// A side's device state for one case.
typedef struct {
    CudaBuf *kernel, *dt, *a, *norm, *conv, *state, *qkv, *alpha, *beta, *z, *out;
} Dev;
static Dev upload(Side *sd, Dims d, const Weights *w, const float *conv, const float *state, unsigned rows) {
    Dev v;
    v.kernel = buffer(sd->ctx, w->kernel, w->kernel_bytes);
    v.dt = buffer(sd->ctx, w->dt, w->ab_bytes);
    v.a = buffer(sd->ctx, w->a, w->ab_bytes);
    v.norm = buffer(sd->ctx, w->norm, (size_t)d.d_inner * 4);
    v.conv = buffer(sd->ctx, conv, (size_t)REGIONS * d.conv_len * 4);
    v.state = buffer(sd->ctx, state, (size_t)REGIONS * d.state_len * 4);
    v.qkv = buffer(sd->ctx, NULL, (size_t)rows * d.conv_channels * 4);
    v.alpha = buffer(sd->ctx, NULL, (size_t)rows * d.dt_rank * 4);
    v.beta = buffer(sd->ctx, NULL, (size_t)rows * d.dt_rank * 4);
    v.z = buffer(sd->ctx, NULL, (size_t)rows * d.d_inner * 4);
    v.out = buffer(sd->ctx, NULL, (size_t)rows * d.d_inner * 4);
    return v;
}
static void release(Dev *v) {
    CudaBuf *all[] = {v->kernel, v->dt, v->a, v->norm, v->conv, v->state, v->qkv, v->alpha, v->beta, v->z, v->out};
    for (unsigned i = 0; i < sizeof all / sizeof all[0]; i++) cuda_free_buffer(all[i]);
}

static FusedPush base_push(Shape s, Dims d, int kernel_f16, int ab_f16, unsigned gn) {
    FusedPush p = {d.conv_channels, s.d_conv, (unsigned)kernel_f16, 0, d.dt_rank, d.d_inner, D, s.n_group,
                   (unsigned)ab_f16, (unsigned)ab_f16, gn, 1};
    return p;
}

// Views of each row and of its slot's regions, seven per row.
static void make_views(Dev *v, Dims d, const unsigned *slots, unsigned rows, CudaBuf **views) {
    for (unsigned r = 0; r < rows; r++) {
        const unsigned sl = slots[r];
        CudaBuf **vw = views + r * 7;
        vw[0] = alias(v->qkv, (size_t)r * d.conv_channels * 4, (size_t)d.conv_channels * 4);
        vw[1] = alias(v->conv, (size_t)sl * d.conv_len * 4, (size_t)d.conv_len * 4);
        vw[2] = alias(v->alpha, (size_t)r * d.dt_rank * 4, (size_t)d.dt_rank * 4);
        vw[3] = alias(v->beta, (size_t)r * d.dt_rank * 4, (size_t)d.dt_rank * 4);
        vw[4] = alias(v->state, (size_t)sl * d.state_len * 4, (size_t)d.state_len * 4);
        vw[5] = alias(v->z, (size_t)r * d.d_inner * 4, (size_t)d.d_inner * 4);
        vw[6] = alias(v->out, (size_t)r * d.d_inner * 4, (size_t)d.d_inner * 4);
    }
}
// The reference: ssm_decode_fused once per row, on its views, advancing that
// row's slot's offset.
static void record_one(CudaCmd *cmd, Side *sd, Dev *v, Shape s, FusedPush p,
                       const unsigned *slots, unsigned rows, unsigned *off, CudaBuf **views) {
    const uint32_t grid[3] = {s.n_group, 1, 1}, blk[3] = {512, 1, 1};
    for (unsigned r = 0; r < rows; r++) {
        const unsigned sl = slots[r];
        CudaBuf **vw = views + r * 7;
        CudaBuf *a[] = {vw[0], v->kernel, vw[1], v->dt, vw[2], vw[3], v->a, vw[4], vw[5], v->norm, vw[6]};
        p.state_offset = off[sl];
        off[sl] = (off[sl] + 1) % (s.d_conv - 1);
        cuda_dispatch(cmd, sd->one, grid, blk, a, 11, &p, sizeof p, 0);
    }
}
static void record_rows(CudaCmd *cmd, Side *sd, Dev *v, Shape s, Dims d, FusedPush p,
                        const unsigned *slots, unsigned rows, unsigned *off) {
    const uint32_t grid[3] = {s.n_group, rows, 1}, blk[3] = {512, 1, 1};
    RowsPush rp;
    memset(&rp, 0, sizeof rp);
    rp.base = p;
    rp.conv_stride = d.conv_len;
    rp.state_stride = d.state_len;
    for (unsigned r = 0; r < rows; r++) {
        rp.slot[r] = slots[r];
        rp.offset[r] = off[slots[r]];
        off[slots[r]] = (off[slots[r]] + 1) % (s.d_conv - 1);
    }
    CudaBuf *a[] = {v->qkv, v->kernel, v->conv, v->dt, v->alpha, v->beta, v->a, v->state, v->z, v->norm, v->out};
    cuda_dispatch(cmd, sd->rows, grid, blk, a, 11, &rp, sizeof rp, 0);
}

static unsigned g_cases, g_steps;

static void same(Side *ref, Side *cur, CudaBuf *x, CudaBuf *y, size_t words, const char *what, unsigned step) {
    uint32_t *a = host(words * 4), *b = host(words * 4);
    cuda_download(ref->ctx, x, a, words * 4);
    cuda_download(cur->ctx, y, b, words * 4);
    for (size_t i = 0; i < words; i++) {
        if (a[i] != b[i]) {
            fprintf(stderr, "FAIL: %s differs at word %zu, step %u: %08x against %08x\n", what, i, step, a[i], b[i]);
            exit(1);
        }
        const float f = ((float *)a)[i];
        if (!isfinite(f)) {
            fprintf(stderr, "FAIL: %s word %zu is not finite at step %u; the inputs should keep it finite\n", what, i, step);
            exit(1);
        }
    }
    free(a); free(b);
}

static void check(Side *ref, Side *cur, Shape s, int kernel_f16, int ab_f16, unsigned gn,
                  const unsigned *slots, unsigned rows) {
    const Dims d = dims(s);
    Weights w = make_weights(s, d, kernel_f16, ab_f16);
    const size_t conv_words = (size_t)REGIONS * d.conv_len, state_words = (size_t)REGIONS * d.state_len;
    float *conv = host(conv_words * 4), *state = host(state_words * 4);
    fill(conv, conv_words, 1.0f);
    fill(state, state_words, 0.05f);
    Dev a = upload(ref, d, &w, conv, state, rows), b = upload(cur, d, &w, conv, state, rows);
    const FusedPush p = base_push(s, d, kernel_f16, ab_f16, gn);
    unsigned off_a[SLOTS], off_b[SLOTS];
    for (unsigned sl = 0; sl < SLOTS; sl++) off_a[sl] = off_b[sl] = (sl + gn) % (s.d_conv - 1);
    float *qkv = host((size_t)rows * d.conv_channels * 4), *alpha = host((size_t)rows * d.dt_rank * 4);
    float *beta = host((size_t)rows * d.dt_rank * 4), *z = host((size_t)rows * d.d_inner * 4);
    CudaBuf **views = host(sizeof(CudaBuf *) * rows * 7);
    unsigned order[ROWS_MAX];
    for (unsigned step = 0; step < 3; step++) {
        // Step k takes the rows rotated by k, so each slot's row index changes.
        for (unsigned r = 0; r < rows; r++) order[r] = slots[(r + step) % rows];
        fill(qkv, (size_t)rows * d.conv_channels, 1.0f);
        fill(alpha, (size_t)rows * d.dt_rank, 1.0f);
        fill(beta, (size_t)rows * d.dt_rank, 1.0f);
        fill(z, (size_t)rows * d.d_inner, 1.0f);
        const struct { CudaBuf *x, *y; const float *h; size_t n; } in[] = {
            {a.qkv, b.qkv, qkv, (size_t)rows * d.conv_channels}, {a.alpha, b.alpha, alpha, (size_t)rows * d.dt_rank},
            {a.beta, b.beta, beta, (size_t)rows * d.dt_rank}, {a.z, b.z, z, (size_t)rows * d.d_inner}};
        for (unsigned i = 0; i < 4; i++) {
            cuda_upload(ref->ctx, in[i].x, in[i].h, in[i].n * 4);
            cuda_upload(cur->ctx, in[i].y, in[i].h, in[i].n * 4);
        }
        make_views(&a, d, order, rows, views);
        CudaCmd *cmd = cuda_begin_command(ref->ctx);
        record_one(cmd, ref, &a, s, p, order, rows, off_a, views);
        cuda_commit_and_wait(cmd);
        for (unsigned i = 0; i < rows * 7; i++) cuda_free_buffer(views[i]);
        cmd = cuda_begin_command(cur->ctx);
        record_rows(cmd, cur, &b, s, d, p, order, rows, off_b);
        cuda_commit_and_wait(cmd);
        if (*cuda_last_error()) fail("launch");
        same(ref, cur, a.out, b.out, (size_t)rows * d.d_inner, "output", step);
        same(ref, cur, a.conv, b.conv, conv_words, "conv buffer", step);
        same(ref, cur, a.state, b.state, state_words, "state buffer", step);
        g_steps++;
    }
    // The region no row owns, and every slot no row names, are untouched.
    float *after = host(state_words * 4);
    cuda_download(cur->ctx, b.state, after, state_words * 4);
    for (unsigned sl = 0; sl < REGIONS; sl++) {
        int used = 0;
        for (unsigned r = 0; r < rows; r++) used |= slots[r] == sl;
        if (!used && memcmp(after + (size_t)sl * d.state_len, state + (size_t)sl * d.state_len, (size_t)d.state_len * 4))
            fail("a region no row owns changed");
        if (used && !memcmp(after + (size_t)sl * d.state_len, state + (size_t)sl * d.state_len, (size_t)d.state_len * 4))
            fail("a row's state did not change");
    }
    free(after);
    release(&a); release(&b);
    free(qkv); free(alpha); free(beta); free(z); free(views); free(conv); free(state);
    free_weights(&w);
    g_cases++;
}

// Microseconds per layer for `rows` rows, cycling through `layers` layers of
// eight slots so the state streams from memory as in a pass.
static double time_us(Side *sd, Shape s, unsigned rows, int batched) {
    const Dims d = dims(s);
    enum { LAYERS = 12, CALLS = 240 };
    Weights w = make_weights(s, d, 0, 0);
    const size_t conv_words = (size_t)REGIONS * d.conv_len, state_words = (size_t)REGIONS * d.state_len;
    float *conv = host(conv_words * 4), *state = host(state_words * 4);
    fill(conv, conv_words, 1.0f);
    fill(state, state_words, 0.05f);
    Dev v[LAYERS];
    for (unsigned l = 0; l < LAYERS; l++) v[l] = upload(sd, d, &w, conv, state, rows);
    float *in = host((size_t)rows * d.conv_channels * 4);
    fill(in, (size_t)rows * d.conv_channels, 1.0f);
    for (unsigned l = 0; l < LAYERS; l++) {
        cuda_upload(sd->ctx, v[l].qkv, in, (size_t)rows * d.conv_channels * 4);
        cuda_upload(sd->ctx, v[l].alpha, in, (size_t)rows * d.dt_rank * 4);
        cuda_upload(sd->ctx, v[l].beta, in, (size_t)rows * d.dt_rank * 4);
        cuda_upload(sd->ctx, v[l].z, in, (size_t)rows * d.d_inner * 4);
    }
    const FusedPush p = base_push(s, d, 0, 0, 3);
    unsigned slots[ROWS_MAX], off[SLOTS] = {0};
    for (unsigned r = 0; r < rows; r++) slots[r] = (r * 3 + 1) % SLOTS;
    CudaBuf **views = host(sizeof(CudaBuf *) * LAYERS * rows * 7);
    for (unsigned l = 0; l < LAYERS; l++) make_views(&v[l], d, slots, rows, views + (size_t)l * rows * 7);
    double best = 1e30;
    for (int k = 0; k < 4; k++) {
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        CudaCmd *cmd = cuda_begin_command(sd->ctx);
        for (unsigned i = 0; i < CALLS; i++) {
            if (batched) record_rows(cmd, sd, &v[i % LAYERS], s, d, p, slots, rows, off);
            else record_one(cmd, sd, &v[i % LAYERS], s, p, slots, rows, off, views + (size_t)(i % LAYERS) * rows * 7);
        }
        cuda_commit_and_wait(cmd);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        const double us = ((t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) / 1e3) / CALLS;
        if (k > 0 && us < best) best = us; // the first of four warms up
    }
    if (*cuda_last_error()) fail("timed launch");
    for (size_t i = 0; i < (size_t)LAYERS * rows * 7; i++) cuda_free_buffer(views[i]);
    for (unsigned l = 0; l < LAYERS; l++) release(&v[l]);
    free(views); free(in); free(conv); free(state);
    free_weights(&w);
    return best;
}

static Side side(const char *src, int rows) {
    Side s;
    memset(&s, 0, sizeof s);
    s.ctx = cuda_init(0);
    if (!s.ctx) fail("GPU init");
    s.one = cuda_create_pipeline(s.ctx, src, "ssm_decode_fused", NULL, 0);
    if (!s.one) fail("compile ssm_decode_fused");
    if (rows) {
        s.rows = cuda_create_pipeline(s.ctx, src, "ssm_decode_fused_rows", NULL, 0);
        if (!s.rows) fail("compile ssm_decode_fused_rows");
    }
    return s;
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "Pass the reference kernel source path.\n"); return 2; }
    char *current = source("src/shaders/cuda/kernels.cu"), *original = source(argv[1]);
    Side ref = side(original, 0), cur = side(current, 1);

    const Shape qwen4 = {16, 4}; // 32 value heads of 128, 8,192 conv channels
    const Shape shapes[] = {qwen4, {2, 4}, {4, 3}};
    // Rows name distinct slots, in orders other than slot order.
    static const unsigned r1[] = {5}, r2[] = {3, 0}, r3[] = {1, 6, 4}, r4[] = {7, 2, 5, 0},
                          r5[] = {4, 0, 6, 2, 7}, r8[] = {6, 1, 7, 3, 0, 5, 2, 4};
    const struct { const unsigned *s; unsigned n; } lists[] = {{r1, 1}, {r2, 2}, {r3, 3}, {r4, 4}, {r5, 5}, {r8, 8}};
    for (unsigned si = 0; si < sizeof shapes / sizeof shapes[0]; si++)
        for (int kf = 0; kf < 2; kf++)
            for (int af = 0; af < 2; af++)
                for (unsigned gn = 0; gn < 4; gn++)
                    for (unsigned li = 0; li < sizeof lists / sizeof lists[0]; li++)
                        check(&ref, &cur, shapes[si], kf, af, gn, lists[li].s, lists[li].n);
    printf("PASS: %u cases, %u steps; each step's output and the whole conv and state buffers match per-row ssm_decode_fused word for word\n",
           g_cases, g_steps);

    printf("\nmicroseconds per layer, Qwen4's shape, 240 layers back to back over 12 layers' state:\n");
    printf("rows  one launch per row -> ssm_decode_fused_rows\n");
    const unsigned counts[] = {2, 4, 8};
    for (unsigned i = 0; i < 3; i++) {
        const double one = time_us(&cur, qwen4, counts[i], 0), rows = time_us(&cur, qwen4, counts[i], 1);
        printf("%4u  %8.1f -> %8.1f  (%.2fx)\n", counts[i], one, rows, one / rows);
    }
    return 0;
}
