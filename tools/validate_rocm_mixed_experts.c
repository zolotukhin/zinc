// Run only on a GPU test host. No model is loaded.
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -Isrc/rocm -I/opt/rocm/include tools/validate_rocm_mixed_experts.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-mixed-experts
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-mixed-experts [src/shaders/cuda/kernels.cu]
//
// The grouped expert GEMMs exist twice. For IQ4_XS, Q5_K and Q6_K weights:
// the staged kernels (gemm_*_experts_grouped_i8 and _t16), which unpack a tile
// of weights into LDS, and the direct ones (_direct), which keep a lane's
// weights in registers. For Q4_K in tiles of 64 routes:
// gemm_q4k_experts_grouped_i8_direct_v2, and gemm_q4k_experts_grouped_i8_m256
// with blocks of 256 output rows. Both of a pair run here on the same random
// weights, activations and routes, and every output word must agree, as must
// the words neither may write (padding routes, the rest of a token's row, a
// guard behind the buffer). Cases: Qwen4's gate/up (512 x 2048) and down
// (2048 x 512) shapes, output rows that do not fill a 128-row block (not for
// _m256, which wants whole blocks), one to 2,048 tokens, tiles of 16 and of 64
// routes, shared activations (gate/up) and one row a route (down), slices with
// a base offset and gaps between experts, experts without routes, experts with
// many tiles, and for Q4_K block scales that are zero or F16 denormals.
// Then gemm_q4k_experts_gate_up_q8_m256, which makes a routed expert's gate and
// up products and packs their SwiGLU as Q8 rows, against the two GEMMs and
// swiglu_quantize_act_q8_0, also with products so large that the sigmoid of
// many is 0 or 1.
// Part 2 times each kernel over 256 experts' weights and a 2,048-token chunk.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { unsigned M, K, T, base, expert_stride, dst_tok_stride, route_stride; } GroupedPush;
enum { Q4K, IQ4XS, Q5K, Q6K, FORMATS };
enum { GUARD = 512 };
static const char *format_name[FORMATS] = {"Q4_K", "IQ4_XS", "Q5_K", "Q6_K"};
static const unsigned block_bytes[FORMATS] = {144, 136, 176, 210}; // per 256 values
static const uint32_t SENTINEL = 0x7fc0dead; // a NaN no kernel writes
static CudaCtx *ctx;
static CudaPipe *gate_up_q8, *swiglu_q8;
static CudaPipe *staged[FORMATS][2], *direct[FORMATS][2]; // [][0] 64 routes a tile, [][1] 16; for Q4_K [0] direct_v2 and m256
static const char *earlier_name(int fmt) { return fmt == Q4K ? "direct V2" : "staged"; }
static const char *later_name(int fmt) { return fmt == Q4K ? "256 rows" : "direct"; }

static void fail(const char *what) {
    fprintf(stderr, "FAIL: %s (%s)\n", what, cuda_last_error());
    exit(1);
}
static void *host(size_t bytes) {
    void *p = malloc(bytes ? bytes : 1);
    if (!p) fail("host allocation");
    return p;
}
static char *source(const char *name) {
    FILE *f = fopen(name, "rb");
    if (!f || fseek(f, 0, SEEK_END)) fail("open source");
    const long n = ftell(f);
    if (n < 0 || fseek(f, 0, SEEK_SET)) fail("source size");
    char *s = host((size_t)n + 1);
    if (fread(s, 1, (size_t)n, f) != (size_t)n) fail("read source");
    fclose(f);
    s[n] = 0;
    return s;
}
static CudaBuf *buffer(const void *data, size_t bytes) {
    CudaBuf *b = cuda_create_buffer(ctx, bytes);
    if (!b) fail("device allocation");
    if (data) cuda_upload(ctx, b, data, bytes);
    return b;
}
static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 32);
}
static float uniform(void) { return (float)rnd() / 4294967296.0f; }
static float normal(void) {
    const float u = ((float)rnd() + 1.0f) / 4294967297.0f, v = uniform();
    return sqrtf(-2.0f * logf(u)) * cosf(6.2831853f * v);
}
static void put_half(unsigned char *p, float v) { const _Float16 h = (_Float16)v; memcpy(p, &h, 2); }
static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1e6 + (double)t.tv_nsec / 1e3;
}

// Random indices and scales; the block scales d (and Q4_K's and Q5_K's dmin)
// are halves near a real file's, of either sign. With `tiny` a quarter of them
// are zero or denormal.
static void weights(int fmt, unsigned char *p, size_t blocks, int tiny) {
    const unsigned B = block_bytes[fmt];
    size_t i = 0;
    for (; i + 4 <= blocks * B; i += 4) { const uint32_t r = rnd(); memcpy(p + i, &r, 4); }
    for (; i < blocks * B; i++) p[i] = (unsigned char)rnd();
    for (size_t b = 0; b < blocks; b++) {
        const float d = (rnd() & 1 ? 1.0f : -1.0f) * (1e-4f + 3e-3f * uniform());
        unsigned char *w = p + b * B;
        if (fmt == Q6K) put_half(w + 208, d);
        else put_half(w, d);
        if (fmt == Q4K || fmt == Q5K) put_half(w + 2, 1e-4f + 3e-3f * uniform());
        if (tiny && rnd() % 4 == 0) put_half(w + 2 * (rnd() & 1), (float)(rnd() % 1024) / 16777216.0f);
    }
}

// quantize_act_q8's layout: [K / 128][rows][4 x (scale, scale * sum) halves + 128 int8].
static void activations(unsigned char *p, unsigned K, unsigned rows, float size) {
    for (unsigned h = 0; h < K / 128; h++) for (unsigned r = 0; r < rows; r++) {
        unsigned char *q = p + ((size_t)h * rows + r) * 144;
        for (unsigned g = 0; g < 4; g++) {
            const float scale = size * (1e-3f + 2e-2f * uniform());
            int sum = 0;
            for (unsigned i = 0; i < 32; i++) {
                const int v = (int)(rnd() % 255) - 127;
                q[16 + g * 32 + i] = (unsigned char)(signed char)v;
                sum += v;
            }
            put_half(q + g * 4, scale);
            put_half(q + g * 4 + 2, scale * (float)sum);
        }
    }
}

// build_expert_order_padded: every expert's (token, slot) run, padded to R routes.
typedef struct { unsigned *order, *tile; unsigned tiles, filled; } Routes;
static Routes routes(unsigned E, unsigned T, unsigned used, unsigned R, float spread) {
    Routes r;
    const unsigned pos = T * used + R * E;
    unsigned *expert = host((size_t)T * used * 4), *count = calloc(E, 4), *start = calloc(E, 4);
    float *weight = host(E * sizeof(float));
    r.tiles = pos / R; r.filled = 0;
    r.order = host((size_t)pos * 4); r.tile = host((size_t)r.tiles * 4);
    if (!count || !start) fail("host allocation");
    for (unsigned e = 0; e < E; e++) weight[e] = expf(spread * normal());
    for (unsigned t = 0; t < T; t++) for (unsigned s = 0; s < used; s++) { // distinct experts, the likelier ones more often
        for (;;) {
            unsigned a = rnd() % E, b = rnd() % E, k = 0;
            const unsigned e = uniform() * (weight[a] + weight[b]) < weight[a] ? a : b;
            while (k < s && expert[t * used + k] != e) k++;
            if (k < s && E >= 2 * used) continue;
            expert[t * used + s] = e; count[e]++;
            break;
        }
    }
    memset(r.order, 0xff, (size_t)pos * 4); memset(r.tile, 0xff, (size_t)r.tiles * 4);
    for (unsigned e = 0; e < E; e++) {
        start[e] = r.filled * R;
        for (unsigned k = 0; k < (count[e] + R - 1) / R; k++) r.tile[r.filled++] = e;
        count[e] = 0;
    }
    for (unsigned t = 0; t < T; t++) for (unsigned s = 0; s < used; s++) {
        const unsigned e = expert[t * used + s];
        r.order[start[e] + count[e]++] = t << 16 | s;
    }
    free(expert); free(count); free(start); free(weight);
    return r;
}

static void launch(CudaCmd *cmd, CudaPipe *p, const GroupedPush *pc, unsigned tiles, CudaBuf *w, CudaBuf *x, CudaBuf *order, CudaBuf *tile, CudaBuf *y) {
    CudaBuf *args[5] = {w, x, order, tile, y};
    const unsigned rows = p == direct[Q4K][0] ? 256 : 128;
    const uint32_t grid[3] = {(pc->M + rows - 1) / rows, tiles, 1}, block[3] = {2 * rows, 1, 1};
    cuda_dispatch(cmd, p, grid, block, args, 5, pc, sizeof *pc, 0);
}

static unsigned cases;
static void check(int fmt, unsigned M, unsigned K, unsigned E, unsigned T, unsigned used, unsigned R, unsigned base, unsigned gap, int per_route, float spread, int tiny) {
    const size_t slice = (size_t)M * (K / 256) * block_bytes[fmt], stride = slice + gap, bytes = base + stride * E;
    const unsigned rows = per_route ? T * used : T, dst = used * M + 7; // seven words a token stay untouched
    const size_t words = (size_t)T * dst + GUARD;
    unsigned char *w = host(bytes), *x = host((size_t)K / 128 * rows * 144);
    uint32_t *out[2], *fill = host(words * 4);
    memset(w, 0xff, bytes); // a read outside the slices meets NaN scales
    for (unsigned e = 0; e < E; e++) weights(fmt, w + base + stride * e, (size_t)M * (K / 256), tiny);
    activations(x, K, rows, 1.0f);
    const Routes r = routes(E, T, used, R, spread);
    for (size_t i = 0; i < words; i++) fill[i] = SENTINEL;
    CudaBuf *bw = buffer(w, bytes), *bx = buffer(x, (size_t)K / 128 * rows * 144), *bo = buffer(r.order, (size_t)r.tiles * R * 4), *bt = buffer(r.tile, (size_t)r.tiles * 4), *by = buffer(NULL, words * 4);
    const GroupedPush pc = {M, K, rows, base, (unsigned)stride, dst, per_route ? used : 0};
    for (int k = 0; k < 2; k++) {
        cuda_upload(ctx, by, fill, words * 4);
        CudaCmd *cmd = cuda_begin_command(ctx);
        if (!cmd) fail("command");
        launch(cmd, (k ? direct : staged)[fmt][R == 16], &pc, r.tiles, bw, bx, bo, bt, by);
        if (!rocm_commit_and_wait_checked(cmd)) fail("launch");
        cuda_download(ctx, by, out[k] = host(words * 4), words * 4);
    }
    size_t written = 0, zero = 0;
    for (size_t i = 0; i < words; i++) {
        if (out[0][i] != out[1][i]) {
            float a, b;
            memcpy(&a, &out[0][i], 4); memcpy(&b, &out[1][i], 4);
            fprintf(stderr, "FAIL %s %ux%u, %u tokens, tiles of %u: token %zu word %zu is %.9g (%08x), the %s kernel gives %.9g (%08x)\n",
                    format_name[fmt], M, K, T, R, i / dst, i % dst, b, out[1][i], earlier_name(fmt), a, out[0][i]);
            exit(1);
        }
        float v; memcpy(&v, &out[0][i], 4);
        const int inside = i < (size_t)T * dst && i % dst < used * M;
        if (inside != (out[0][i] != SENTINEL) || (inside && !isfinite(v))) { fprintf(stderr, "FAIL word %zu of token %zu: %08x\n", i % dst, i / dst, out[0][i]); exit(1); }
        written += inside; zero += inside && v == 0.0f;
    }
    if (zero * 100 > written) { fprintf(stderr, "FAIL: %zu of %zu outputs are zero\n", zero, written); exit(1); }
    printf("PASS %-6s %4ux%-4u %3u experts, %4u tokens x %u, tiles of %u (%u filled), %s, base %u, gap %u%s: %zu words\n",
           format_name[fmt], M, K, E, T, used, R, r.filled, per_route ? "a row a route" : "a row a token", base, gap, tiny ? ", tiny scales" : "", written);
    cases++;
    CudaBuf *all[] = {bw, bx, bo, bt, by};
    for (unsigned i = 0; i < 5; i++) cuda_free_buffer(all[i]);
    free(w); free(x); free(fill); free(out[0]); free(out[1]); free(r.order); free(r.tile);
}

// Gate, up and the activation of T tokens: three launches (`fused` 0) or one.
static void gate_up(CudaCmd *cmd, int fused, unsigned M, unsigned K, unsigned T, unsigned used, unsigned base, size_t stride, unsigned tiles,
                    CudaBuf *gate, CudaBuf *up, CudaBuf *x, CudaBuf *order, CudaBuf *tile, CudaBuf *y[2], CudaBuf *q8) {
    if (fused) {
        const GroupedPush pc = {M, K, T, base, (unsigned)stride, 0, used};
        CudaBuf *args[6] = {gate, up, x, order, tile, q8};
        cuda_dispatch(cmd, gate_up_q8, (uint32_t[3]){M / 256, tiles, 1}, (uint32_t[3]){512, 1, 1}, args, 6, &pc, sizeof pc, 0);
        return;
    }
    const GroupedPush pc = {M, K, T, base, (unsigned)stride, used * M, 0};
    launch(cmd, direct[Q4K][0], &pc, tiles, gate, x, order, tile, y[0]);
    launch(cmd, direct[Q4K][0], &pc, tiles, up, x, order, tile, y[1]);
    const struct { unsigned K, T; } qp = {M, T * used};
    CudaBuf *args[3] = {y[0], y[1], q8};
    cuda_dispatch(cmd, swiglu_q8, (uint32_t[3]){M / 256, T * used, 1}, (uint32_t[3]){256, 1, 1}, args, 3, &qp, sizeof qp, 0);
}

static void check_gate_up(unsigned M, unsigned K, unsigned E, unsigned T, unsigned used, unsigned base, unsigned gap, float spread, int tiny, float size) {
    const size_t slice = (size_t)M * (K / 256) * 144, stride = slice + gap, bytes = base + stride * E;
    const size_t words = (size_t)M / 128 * T * used * 36 + GUARD;
    unsigned char *w = host(bytes), *x = host((size_t)K / 128 * T * 144);
    CudaBuf *bw[2];
    for (int k = 0; k < 2; k++) {
        memset(w, 0xff, bytes);
        for (unsigned e = 0; e < E; e++) weights(Q4K, w + base + stride * e, (size_t)M * (K / 256), tiny);
        bw[k] = buffer(w, bytes);
    }
    activations(x, K, T, size);
    const Routes r = routes(E, T, used, 64, spread);
    uint32_t *out[2], *fill = host(words * 4);
    for (size_t i = 0; i < words; i++) fill[i] = SENTINEL;
    const size_t f32 = (size_t)T * used * M * 4;
    CudaBuf *bx = buffer(x, (size_t)K / 128 * T * 144), *bo = buffer(r.order, (size_t)r.tiles * 64 * 4), *bt = buffer(r.tile, (size_t)r.tiles * 4), *bq = buffer(NULL, words * 4), *by[2] = {buffer(NULL, f32), buffer(NULL, f32)};
    for (int k = 0; k < 2; k++) {
        cuda_upload(ctx, bq, fill, words * 4);
        CudaCmd *cmd = cuda_begin_command(ctx);
        if (!cmd) fail("command");
        gate_up(cmd, k, M, K, T, used, base, stride, r.tiles, bw[0], bw[1], bx, bo, bt, by, bq);
        if (!rocm_commit_and_wait_checked(cmd)) fail("launch");
        cuda_download(ctx, bq, out[k] = host(words * 4), words * 4);
    }
    float *g = host(f32);
    cuda_download(ctx, by[0], g, f32);
    size_t steep = 0, zero = 0;
    for (size_t i = 0; i < f32 / 4; i++) steep += fabsf(g[i]) > 90.0f;
    for (size_t i = 0; i < words; i++) {
        const int guard = i >= words - GUARD;
        if (out[0][i] != out[1][i] || (guard && out[1][i] != SENTINEL)) {
            fprintf(stderr, "FAIL gate, up and SwiGLU %ux%u, %u tokens: row %zu word %zu is %08x, three launches give %08x\n", M, K, T, i / 36, i % 36, out[1][i], out[0][i]);
            exit(1);
        }
        zero += !guard && i % 36 >= 4 && out[1][i] == 0;
    }
    if ((size > 1.0f) != (steep * 10 > f32 / 4) || zero * 2 > words) { fprintf(stderr, "FAIL: %zu of %zu gate products beyond 90, %zu of %zu output words zero\n", steep, f32 / 4, zero, words); exit(1); }
    printf("PASS gate, up, SwiGLU %4ux%-4u %3u experts, %4u tokens x %u (%u tiles filled), base %u, gap %u%s: %zu words, %.0f%% of the gate products beyond 90\n",
           M, K, E, T, used, r.filled, base, gap, tiny ? ", tiny scales" : "", words - GUARD, 400.0 * (double)steep / (double)f32);
    cases++;
    CudaBuf *all[] = {bw[0], bw[1], bx, bo, bt, bq, by[0], by[1]};
    for (unsigned i = 0; i < 8; i++) cuda_free_buffer(all[i]);
    free(w); free(x); free(fill); free(g); free(out[0]); free(out[1]); free(r.order); free(r.tile);
}

// A 2,048-token chunk of Qwen4: 256 experts, eight a token, weights far larger than the caches.
static void timing(int fmt, int down) {
    const unsigned M = down ? 2048 : 512, K = down ? 512 : 2048, E = 256, T = 2048, used = 8, rows = down ? T * used : T, launches = 6;
    const size_t slice = (size_t)M * (K / 256) * block_bytes[fmt];
    unsigned char *w = host(slice * E), *x = host((size_t)K / 128 * rows * 144);
    g_rng = 0x1234567887654321ull; // the same routes for every format
    const Routes r = routes(E, T, used, 64, 0.8f);
    activations(x, K, rows, 1.0f); weights(fmt, w, (size_t)M * (K / 256) * E, 0);
    CudaBuf *bw = buffer(w, slice * E), *bx = buffer(x, (size_t)K / 128 * rows * 144), *bo = buffer(r.order, (size_t)r.tiles * 64 * 4), *bt = buffer(r.tile, (size_t)r.tiles * 4), *by = buffer(NULL, (size_t)T * used * M * 4);
    const GroupedPush pc = {M, K, rows, 0, (unsigned)slice, used * M, down ? used : 0};
    double best[2] = {1e30, 1e30};
    for (int rep = 0; rep < 6; rep++) for (int k = 0; k < 2; k++) {
        CudaPipe *p = (k ? direct : staged)[fmt][0];
        const double t0 = now_us();
        CudaCmd *cmd = cuda_begin_command(ctx);
        for (unsigned i = 0; i < launches; i++) launch(cmd, p, &pc, r.tiles, bw, bx, bo, bt, by);
        if (!rocm_commit_and_wait_checked(cmd)) fail("timed launch");
        const double us = (now_us() - t0) / launches;
        if (rep && us < best[k]) best[k] = us;
    }
    printf("TIME %-6s %s (%u of %u tiles filled, %.0f MB of weights): ", format_name[fmt], down ? "down   " : "gate/up", r.filled, r.tiles, (double)slice * E / 1e6);
    printf("%s %.0f us, %s %.0f us (%.2fx)\n", earlier_name(fmt), best[0], later_name(fmt), best[1], best[0] / best[1]);
    fflush(stdout);
    CudaBuf *all[] = {bw, bx, bo, bt, by};
    for (unsigned i = 0; i < 5; i++) cuda_free_buffer(all[i]);
    free(w); free(x); free(r.order); free(r.tile);
}

static void timing_gate_up(unsigned T) {
    const unsigned M = 512, K = 2048, E = 256, used = 8, launches = 6;
    const size_t slice = (size_t)M * (K / 256) * 144, f32 = (size_t)T * used * M * 4;
    unsigned char *w = host(slice * E), *x = host((size_t)K / 128 * T * 144);
    g_rng = 0x1234567887654321ull;
    const Routes r = routes(E, T, used, 64, 0.8f);
    activations(x, K, T, 1.0f); weights(Q4K, w, (size_t)M * (K / 256) * E, 0);
    CudaBuf *gate = buffer(w, slice * E), *up = buffer(w, slice * E), *bx = buffer(x, (size_t)K / 128 * T * 144), *bo = buffer(r.order, (size_t)r.tiles * 64 * 4), *bt = buffer(r.tile, (size_t)r.tiles * 4);
    CudaBuf *by[2] = {buffer(NULL, f32), buffer(NULL, f32)}, *bq = buffer(NULL, (size_t)M / 128 * T * used * 144);
    double best[2] = {1e30, 1e30};
    for (int rep = 0; rep < 8; rep++) for (int k = 0; k < 2; k++) {
        const double t0 = now_us();
        CudaCmd *cmd = cuda_begin_command(ctx);
        for (unsigned i = 0; i < launches; i++) gate_up(cmd, k, M, K, T, used, 0, slice, r.tiles, gate, up, bx, bo, bt, by, bq);
        if (!rocm_commit_and_wait_checked(cmd)) fail("timed launch");
        const double us = (now_us() - t0) / launches;
        if (rep && us < best[k]) best[k] = us;
    }
    printf("TIME gate, up, SwiGLU, %4u tokens (%u of %u tiles filled): three launches %.0f us, one %.0f us (%.2fx)\n", T, r.filled, r.tiles, best[0], best[1], best[0] / best[1]);
    fflush(stdout);
    CudaBuf *all[] = {gate, up, bx, bo, bt, by[0], by[1], bq};
    for (unsigned i = 0; i < 8; i++) cuda_free_buffer(all[i]);
    free(w); free(x); free(r.order); free(r.tile);
}

int main(int argc, char **argv) {
    char *src = source(argc > 1 ? argv[1] : "src/shaders/cuda/kernels.cu");
    ctx = cuda_init(0);
    if (!ctx) fail("init");
    static const char *names[FORMATS] = {"q4k", "iq4xs", "q5k", "q6k"};
    for (int f = IQ4XS; f < FORMATS; f++) for (int t16 = 0; t16 < 2; t16++) {
        char name[96];
        const char *tile = t16 ? "_t16" : "";
        snprintf(name, sizeof name, "gemm_%s_experts_grouped_i8%s", names[f], tile);
        if (!(staged[f][t16] = cuda_create_pipeline(ctx, src, name, NULL, 0))) fail(name);
        snprintf(name, sizeof name, "gemm_%s_experts_grouped_i8%s_direct", names[f], tile);
        if (!(direct[f][t16] = cuda_create_pipeline(ctx, src, name, NULL, 0))) fail(name);
    }
    staged[Q4K][0] = cuda_create_pipeline(ctx, src, "gemm_q4k_experts_grouped_i8_direct_v2", NULL, 0);
    direct[Q4K][0] = cuda_create_pipeline(ctx, src, "gemm_q4k_experts_grouped_i8_m256", NULL, 0);
    gate_up_q8 = cuda_create_pipeline(ctx, src, "gemm_q4k_experts_gate_up_q8_m256", NULL, 0);
    swiglu_q8 = cuda_create_pipeline(ctx, src, "swiglu_quantize_act_q8_0", NULL, 0);
    if (!staged[Q4K][0] || !direct[Q4K][0] || !gate_up_q8 || !swiglu_q8) fail("the Q4_K kernels");
    for (int tiny = 0; tiny < 2; tiny++) {
        check(Q4K, 512, 2048, 32, 1, 8, 64, 0, 0, 0, 0.8f, tiny);
        check(Q4K, 512, 2048, 32, 129, 8, 64, 0, 0, 0, 0.8f, tiny);
        check(Q4K, 2048, 512, 32, 129, 8, 64, 0, 0, 1, 0.8f, tiny);
        check(Q4K, 256, 256, 5, 200, 2, 64, 0, 8192, 1, 0.5f, tiny);     // one superblock, tens of tiles an expert
        check(Q4K, 768, 768, 256, 40, 8, 64, 4096, 512, 1, 2.0f, tiny);  // most experts empty
        check(Q4K, 512, 1280, 24, 77, 3, 64, 73728, 0, 0, 1.5f, tiny);
        check(Q4K, 512, 2048, 256, 2048, 8, 64, 0, 0, 0, 0.8f, tiny);
        check(Q4K, 512, 512, 256, 2048, 8, 64, 147456, 442368, 1, 0.8f, tiny); // the second of four parts of Qwen4's down projection
    }
    for (int size = 0; size < 2; size++) {
        const float s = size ? 300.0f : 1.0f;
        check_gate_up(512, 2048, 32, 1, 8, 0, 0, 0.8f, 0, s);
        check_gate_up(512, 2048, 32, 129, 8, 0, 0, 0.8f, 1, s);
        check_gate_up(256, 256, 5, 200, 2, 0, 8192, 0.5f, 0, 8.0f * s);
        check_gate_up(768, 1280, 24, 77, 3, 73728, 512, 1.5f, 1, s);
        check_gate_up(512, 2048, 256, 40, 8, 4096, 0, 2.0f, 0, s);
        check_gate_up(512, 2048, 256, 2048, 8, 0, 0, 0.8f, 0, s);
    }
    for (int f = IQ4XS; f < FORMATS; f++) for (int t16 = 0; t16 < 2; t16++) {
        const unsigned R = t16 ? 16 : 64;
        check(f, 512, 2048, 32, 1, 8, R, 0, 0, 0, 0.8f, 0);
        check(f, 512, 2048, 32, 129, 8, R, 0, 0, 0, 0.8f, 0);
        check(f, 2048, 512, 32, 129, 8, R, 0, 0, 1, 0.8f, 0);
        check(f, 300, 1280, 24, 77, 3, R, 4096, 0, 0, 1.5f, 0);  // the last block holds 44 rows
        check(f, 300, 256, 5, 200, 2, R, 0, 8192, 1, 0.5f, 0);   // tens of tiles an expert
        check(f, 129, 768, 256, 40, 8, R, 256, 512, 1, 2.0f, 0); // most experts empty
        if (R == 64) check(f, 512, 2048, 256, 2048, 8, R, 0, 0, 0, 0.8f, 0);
        if (R == 64) check(f, 2048, 512, 256, 2048, 8, R, 0, 0, 1, 0.8f, 0);
    }
    printf("PASS %u expert GEMM cases, every word\n", cases);
    for (int f = 0; f < FORMATS; f++) for (int down = 0; down < 2; down++) timing(f, down);
    static const unsigned tokens[] = {2048, 1000, 600, 300};
    for (unsigned i = 0; i < 4; i++) timing_gate_up(tokens[i]);
    return 0;
}
