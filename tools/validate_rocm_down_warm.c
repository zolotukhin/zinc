// Run only on a GPU test host. No model is loaded.
// git show <reference>:src/shaders/cuda/kernels.cu > /tmp/zinc-warm-reference.cu
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_down_warm.c
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-down-warm
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-down-warm /tmp/zinc-warm-reference.cu
//
// dmmv_q4k_experts_gu_wave_warm (ZINC_DOWN_WARM, the default) and this
// tree's dmmv_q4k_experts_gu_wave (the switch off) against the reference's
// dmmv_q4k_experts_gu_wave at Qwen4's decode shape: 256 Q4_K experts of
// 512 x 2048, a Q8_0 shared expert as wide, its F32 gate row. The whole act
// buffer, including a sentinel tail past the outputs, and the gate scalar
// must match word for word, so the extra wave writes nothing. Routes of 8,
// 7, 6, 1 slots, expert ids 0 and 255 (the first and last slice), shared
// expert on and off. Then it times gate/up plus the down kernel per layer
// over 40 layers of weights (gate, up and down: ~18 GB), with and without
// the warming wave.
#include "cuda_shim.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { unsigned M, K, slice_a, slice_b, n_used, sh_rows; } Push;
typedef struct { Push p; unsigned slice_down; } WarmPush;
enum { EF = 512, K = 2048, NE = 256, LAYERS = 40, SETS = 64, TAIL = 64 };
static const size_t SLICE = (size_t)EF * (K / 256) * 144;        // gate/up slice; down's (2048 x 512) is the same size
static const size_t SH = (size_t)EF * (K / 32) * 34;             // shared gate/up, and shared down

static void die(const char *w) { fprintf(stderr, "FAIL: %s (%s)\n", w, cuda_last_error()); exit(1); }
static char *source(const char *p) {
    FILE *f = fopen(p, "rb"); if (!f) die(p);
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *s = malloc(n + 1); if (fread(s, 1, n, f) != (size_t)n) die("read"); s[n] = 0; fclose(f); return s;
}
static uint64_t g = 0x6a09e667f3bcc909ull;
static uint32_t rnd(void) { g ^= g << 13; g ^= g >> 7; g ^= g << 17; return (uint32_t)(g >> 16); }
static float uni(void) { return (rnd() & 0xffffff) / 16777216.0f; }
static double now_us(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec / 1e3; }
static uint16_t half_scale(void) {
    uint32_t p = rnd() % 32;
    if (p == 0) return 0;                              // zero scale
    if (p == 1) return 0x0001 + rnd() % 0x3ff;         // subnormal
    if (p == 2) return 0x5000 + rnd() % 0x3ff;         // large
    return 0x1800 + rnd() % 0x1000;
}
static void fill_q4k(uint8_t *a, size_t sblocks) {
    for (size_t i = 0; i < sblocks; i++) {
        uint8_t *b = a + i * 144; uint16_t d = half_scale(), m = half_scale();
        b[0] = d & 0xff; b[1] = d >> 8; b[2] = m & 0xff; b[3] = m >> 8;
        for (int j = 4; j < 144; j++) b[j] = (uint8_t)rnd();
    }
}
static void fill_q8(uint8_t *a, size_t blocks) {
    for (size_t i = 0; i < blocks; i++) {
        uint8_t *b = a + i * 34; uint16_t h = half_scale(); b[0] = h & 0xff; b[1] = h >> 8;
        for (int j = 0; j < 32; j++) { uint32_t r = rnd(); b[2 + j] = (r % 16 == 0) ? 0x80 : (uint8_t)r; }
    }
}

static CudaCtx *ctx, *ref_ctx;  // the shim compiles one module per context: the reference gets its own
static CudaPipe *ref_gu, *cur_gu, *cur_warm, *cur_down;
static CudaBuf *wg[LAYERS], *wu[LAYERS], *wd[LAYERS], *shg[LAYERS], *shu[LAYERS], *shd[LAYERS], *shgi, *bx, *bact, *bgs, *bhid;

// Route words as the router writes them: n_used ids, then n_used weights.
static void make_route(uint32_t *r, unsigned n_used, int edges) {
    for (unsigned e = 0; e < n_used; e++) {
        uint32_t id; int dup;
        do { id = rnd() % NE; dup = 0; for (unsigned k = 0; k < e; k++) dup |= r[k] == id; } while (dup);
        r[e] = id; float w = uni() * 0.3f + 0.01f; memcpy(&r[n_used + e], &w, 4);
    }
    if (edges && n_used >= 2) { r[0] = 0; r[n_used - 1] = NE - 1; for (unsigned e = 1; e + 1 < n_used; e++) if (r[e] == 0 || r[e] == NE - 1) r[e] = 1 + e; }
}

static void gu(CudaCmd *cm, CudaPipe *p, int warm, int l, CudaBuf *route, unsigned n_used, unsigned sh_rows) {
    const Push pc = {EF, K, (unsigned)SLICE, (unsigned)SLICE, n_used, sh_rows};
    const unsigned waves = n_used * EF + sh_rows + (sh_rows != 0) + (warm ? 1 : 0);
    uint32_t gr[3] = {(waves + 7) / 8, 1, 1}, bl[3] = {256, 1, 1};
    CudaBuf *bb[10] = {wg[l], wu[l], bx, bact, route, shg[l], shu[l], shgi, bgs, wd[l]};
    if (warm) { WarmPush wp = {pc, (unsigned)SLICE}; cuda_dispatch(cm, p, gr, bl, bb, 10, &wp, sizeof wp, 0); }
    else cuda_dispatch(cm, p, gr, bl, bb, 9, &pc, sizeof pc, 0);
}
static void down(CudaCmd *cm, int l, CudaBuf *route, unsigned n_used) {
    const Push pc = {K, EF, (unsigned)SLICE, 0, n_used, 1};
    uint32_t gr[3] = {K / 8, 1, 1}, bl[3] = {256, 1, 1};
    CudaBuf *bb[6] = {wd[l], bact, bhid, route, shd[l], bgs};
    cuda_dispatch(cm, cur_down, gr, bl, bb, 6, &pc, sizeof pc, 0);
}

static int fail;
static unsigned cases;
static void check(unsigned n_used, unsigned sh_rows, int l, int edges) {
    uint32_t r[16]; make_route(r, n_used, edges);
    CudaBuf *br = cuda_create_buffer(ctx, sizeof r); cuda_upload(ctx, br, r, sizeof r);
    const size_t words = (size_t)(n_used + 1) * EF + TAIL;
    uint32_t *sentinel = malloc(words * 4), *out[3];
    for (size_t i = 0; i < words; i++) sentinel[i] = 0x7fc00000u | (uint32_t)i;
    uint32_t gs[3], gs0 = 0x7fc0beefu;
    static const char *names[3] = {"reference dmmv_q4k_experts_gu_wave", "dmmv_q4k_experts_gu_wave", "dmmv_q4k_experts_gu_wave_warm"};
    for (int v = 0; v < 3; v++) {
        cuda_upload(ctx, bact, sentinel, words * 4); cuda_upload(ctx, bgs, &gs0, 4);
        CudaCmd *cm = cuda_begin_command(v == 0 ? ref_ctx : ctx);
        gu(cm, v == 0 ? ref_gu : v == 1 ? cur_gu : cur_warm, v == 2, l, br, n_used, sh_rows);
        cuda_commit_and_wait(cm);
        if (*cuda_last_error()) die(names[v]);
        out[v] = malloc(words * 4); cuda_download(ctx, bact, out[v], words * 4); cuda_download(ctx, bgs, &gs[v], 4);
    }
    for (int v = 1; v < 3; v++) {
        if (memcmp(out[0], out[v], words * 4)) {
            size_t i = 0; while (out[0][i] == out[v][i]) i++;
            printf("MISMATCH %s, n_used %u sh_rows %u layer %d: word %zu %08x vs %08x\n", names[v], n_used, sh_rows, l, i, out[0][i], out[v][i]); fail = 1;
        }
        if (gs[0] != gs[v]) { printf("MISMATCH %s gate scalar, n_used %u sh_rows %u: %08x vs %08x\n", names[v], n_used, sh_rows, gs[0], gs[v]); fail = 1; }
    }
    if (sh_rows != 0 && gs[0] == gs0) { printf("gate scalar not written, n_used %u\n", n_used); fail = 1; }
    for (int v = 0; v < 3; v++) free(out[v]);
    free(sentinel); cuda_free_buffer(br); cases++;
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "Pass the reference kernel source path.\n"); return 2; }
    char *current = source("src/shaders/cuda/kernels.cu"), *original = source(argv[1]);
    ctx = cuda_init(0); ref_ctx = cuda_init(0); if (!ctx || !ref_ctx) die("init");
    if (!(ref_gu = cuda_create_pipeline(ref_ctx, original, "dmmv_q4k_experts_gu_wave", NULL, 0))) die("reference dmmv_q4k_experts_gu_wave");
    if (!(cur_gu = cuda_create_pipeline(ctx, current, "dmmv_q4k_experts_gu_wave", NULL, 0))) die("dmmv_q4k_experts_gu_wave");
    if (!(cur_warm = cuda_create_pipeline(ctx, current, "dmmv_q4k_experts_gu_wave_warm", NULL, 0))) die("dmmv_q4k_experts_gu_wave_warm");
    if (!(cur_down = cuda_create_pipeline(ctx, current, "dmmv_q4k_experts_down_wave", NULL, 0))) die("dmmv_q4k_experts_down_wave");

    const size_t wbytes = SLICE * NE;
    uint8_t *hw = malloc(wbytes), *hs = malloc(SH);
    for (int l = 0; l < LAYERS; l++) {
        if (!(wg[l] = cuda_create_buffer(ctx, wbytes)) || !(wu[l] = cuda_create_buffer(ctx, wbytes)) || !(wd[l] = cuda_create_buffer(ctx, wbytes)) ||
            !(shg[l] = cuda_create_buffer(ctx, SH)) || !(shu[l] = cuda_create_buffer(ctx, SH)) || !(shd[l] = cuda_create_buffer(ctx, SH))) die("alloc");
        // Distinct contents for the first layers (checked), reused after.
        if (l < 3) fill_q4k(hw, wbytes / 144);
        cuda_upload(ctx, wg[l], hw, wbytes);
        if (l < 3) fill_q4k(hw, wbytes / 144);
        cuda_upload(ctx, wu[l], hw, wbytes);
        if (l < 3) fill_q4k(hw, wbytes / 144);
        cuda_upload(ctx, wd[l], hw, wbytes);
        if (l < 3) fill_q8(hs, SH / 34);
        cuda_upload(ctx, shg[l], hs, SH); cuda_upload(ctx, shu[l], hs, SH); cuda_upload(ctx, shd[l], hs, SH);
    }
    float x[K], gi[K];
    for (int i = 0; i < K; i++) { x[i] = (i % 97 == 0) ? 0.0f : (uni() - 0.5f) * 3.0f; gi[i] = (uni() - 0.5f) * 0.2f; }
    bx = cuda_create_buffer(ctx, sizeof x); cuda_upload(ctx, bx, x, sizeof x);
    shgi = cuda_create_buffer(ctx, sizeof gi); cuda_upload(ctx, shgi, gi, sizeof gi);
    bact = cuda_create_buffer(ctx, ((size_t)9 * EF + TAIL) * 4); bgs = cuda_create_buffer(ctx, 4); bhid = cuda_create_buffer(ctx, K * 4);
    if (!bx || !shgi || !bact || !bgs || !bhid) die("alloc");

    static const unsigned nu[] = {8, 8, 7, 6, 1, 8};
    for (unsigned c = 0; c < sizeof nu / sizeof nu[0]; c++) {
        check(nu[c], EF, c % 3, c == 1);
        check(nu[c], 0, c % 3, c == 5);
    }
    printf(fail ? "FAIL\n" : "PASS: %u cases; the warming and plain gate/up waves match the reference's word for word, sentinel tail untouched\n", cases);
    fflush(stdout);
    if (fail) return 1;

    // Per layer: gate/up then down (8 routed + shared), routes from 64 sets,
    // 40 layers in turn. Modes: plain gu + down, warm gu + down, plain gu,
    // warm gu; down alone is the difference.
    CudaBuf *route[SETS];
    for (int s = 0; s < SETS; s++) { uint32_t r[16]; make_route(r, 8, 0); route[s] = cuda_create_buffer(ctx, sizeof r); cuda_upload(ctx, route[s], r, sizeof r); }
    double best[4] = {1e30, 1e30, 1e30, 1e30};
    for (int rep = 0; rep < 7; rep++) for (int mode = 0; mode < 4; mode++) {
        const int warm = mode & 1, with_down = mode < 2;
        const double t0 = now_us();
        CudaCmd *cm = cuda_begin_command(ctx);
        for (int k = 0; k < 480; k++) {
            const int l = k % LAYERS; CudaBuf *r = route[(k / LAYERS + rep) % SETS];
            gu(cm, warm ? cur_warm : cur_gu, warm, l, r, 8, EF);
            if (with_down) down(cm, l, r, 8);
        }
        cuda_commit_and_wait(cm);
        if (*cuda_last_error()) die("timed launch");
        const double per = (now_us() - t0) / 480;
        if (rep > 0 && per < best[mode]) best[mode] = per;
    }
    printf("experts per layer: plain gu + down %.2f us, warm gu + down %.2f us | gu %.2f / %.2f us | down after gu %.2f / %.2f us\n",
           best[0], best[1], best[2], best[3], best[0] - best[2], best[1] - best[3]);
    return 0;
}
