// Run only on a GPU test host. No model is loaded.
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -Isrc/rocm -I/opt/rocm/include tools/validate_rocm_f16_convert.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-f16-convert
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-f16-convert [src/shaders/cuda/kernels.cu]
//
// A Q8_0 or BF16 weight that does not fit the prefill weight cache is
// converted to F16 on every use. Two pairs of kernels do that: one value a
// lane (dequant_q8_0_to_f16, bf16_to_f16) and a block of values a lane
// (dequant_q8_0_to_f16_blocks, bf16_to_f16_x8). Their outputs must be the same
// bits for every input there is: all 65,536 scales with all 256 values, and
// all 65,536 BF16 values in each of a lane's eight places. Counts that eight
// does not divide, a source offset and a guard behind each output are checked
// too. Part 2 times both on the shapes of Qwen4's weights.
#include "cuda_shim.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { unsigned M, K, a_offset; } Q8Push;
typedef struct { unsigned n; } CountPush;
enum { GUARD = 256 }; // F16 values behind an output that no kernel may write
static const uint16_t UNWRITTEN = 0x7dad; // a signaling NaN with low bits set: no conversion gives it
static CudaCtx *ctx;
static CudaPipe *q8[2], *bf[2]; // [0] one value a lane, [1] many
static unsigned cases;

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
static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1e6 + (double)t.tv_nsec / 1e3;
}
static void launch(CudaCmd *cmd, CudaPipe *p, size_t n, unsigned a_group, CudaBuf *in, CudaBuf *out, const void *push, size_t push_bytes) {
    const uint32_t grid[3] = {(uint32_t)((n + a_group - 1) / a_group), 1, 1}, block[3] = {256, 1, 1};
    CudaBuf *bufs[2] = {in, out};
    cuda_dispatch(cmd, p, grid, block, bufs, 2, push, push_bytes, 0);
}
static void convert(int is_q8, int wide, unsigned M, unsigned K, unsigned offset, CudaBuf *in, CudaBuf *out) {
    CudaCmd *cmd = cuda_begin_command(ctx);
    if (is_q8) {
        const Q8Push pc = {M, K, offset};
        launch(cmd, q8[wide], (size_t)M * K, wide ? 8192 : 256, in, out, &pc, sizeof pc);
    } else {
        const CountPush pc = {M * K};
        launch(cmd, bf[wide], (size_t)M * K, wide ? 2048 : 256, in, out, &pc, sizeof pc);
    }
    if (!rocm_commit_and_wait_checked(cmd)) fail("launch");
}

// Both kernels on the same input, with every output value compared.
static void check(const char *what, int is_q8, const void *data, size_t bytes, unsigned M, unsigned K, unsigned offset) {
    const size_t n = (size_t)M * K, words = n + GUARD;
    uint16_t *fill = host(words * 2), *a = host(words * 2), *b = host(words * 2);
    for (size_t i = 0; i < words; i++) fill[i] = UNWRITTEN;
    CudaBuf *in = buffer(data, bytes), *out[2];
    for (int w = 0; w < 2; w++) {
        out[w] = buffer(fill, words * 2);
        convert(is_q8, w, M, K, offset, in, out[w]);
        cuda_download(ctx, out[w], w ? b : a, words * 2);
    }
    size_t differ = 0;
    for (size_t i = 0; i < n; i++) differ += a[i] != b[i] || b[i] == UNWRITTEN;
    for (size_t i = n; i < words; i++) differ += a[i] != UNWRITTEN || b[i] != UNWRITTEN;
    if (differ) {
        printf("%s: %zu values differ or are missing\n", what, differ);
        fail("the kernels disagree");
    }
    printf("PASS %s: %u x %u, all %zu values\n", what, M, K, n);
    fflush(stdout);
    cases++;
    cuda_free_buffer(in); cuda_free_buffer(out[0]); cuda_free_buffer(out[1]);
    free(fill); free(a); free(b);
}

static void timing(const char *what, int is_q8, unsigned M, unsigned K) {
    const size_t n = (size_t)M * K, bytes = is_q8 ? n / 32 * 34 : n * 2;
    const unsigned copies = 16, launches = 48; // other weights in between, so none stays in a cache
    unsigned char *w = host(bytes);
    for (size_t i = 0; i < bytes; i++) w[i] = (unsigned char)(i * 2654435761u >> 13);
    CudaBuf *in[16], *out = buffer(NULL, n * 2);
    for (unsigned c = 0; c < copies; c++) in[c] = buffer(w, bytes);
    double best[2] = {1e30, 1e30};
    for (int rep = 0; rep < 5; rep++) for (int k = 0; k < 2; k++) {
        const double t0 = now_us();
        CudaCmd *cmd = cuda_begin_command(ctx);
        for (unsigned i = 0; i < launches; i++) {
            const Q8Push q = {M, K, 0};
            const CountPush c = {M * K};
            if (is_q8) launch(cmd, q8[k], n, k ? 8192 : 256, in[i % copies], out, &q, sizeof q);
            else launch(cmd, bf[k], n, k ? 2048 : 256, in[i % copies], out, &c, sizeof c);
        }
        if (!rocm_commit_and_wait_checked(cmd)) fail("timed launch");
        const double us = (now_us() - t0) / launches;
        if (rep && us < best[k]) best[k] = us;
    }
    printf("TIME %-5s %-22s %5.1f MB: one value a lane %7.1f us, blocks %6.1f us (%.1fx)\n", is_q8 ? "Q8_0" : "BF16", what, (double)bytes / 1e6, best[0], best[1], best[0] / best[1]);
    fflush(stdout);
    for (unsigned c = 0; c < copies; c++) cuda_free_buffer(in[c]);
    cuda_free_buffer(out);
    free(w);
}

int main(int argc, char **argv) {
    char *src = source(argc > 1 ? argv[1] : "src/shaders/cuda/kernels.cu");
    ctx = cuda_init(0);
    if (!ctx) fail("init");
    static const char *names[4] = {"dequant_q8_0_to_f16", "dequant_q8_0_to_f16_blocks", "bf16_to_f16", "bf16_to_f16_x8"};
    for (int i = 0; i < 4; i++) {
        CudaPipe *p = cuda_create_pipeline(ctx, src, names[i], NULL, 0);
        if (!p) fail(names[i]);
        (i < 2 ? q8 : bf)[i & 1] = p;
    }
    { // every scale with every value: eight blocks a scale
        const unsigned M = 8192, K = 2048;
        const size_t blocks = (size_t)M * K / 32;
        unsigned char *w = host(blocks * 34 + 6);
        memset(w, 0xa5, 6);
        for (size_t b = 0; b < blocks; b++) {
            const uint16_t d = (uint16_t)(b / 8);
            memcpy(w + 6 + b * 34, &d, 2);
            for (unsigned i = 0; i < 32; i++) w[6 + b * 34 + 2 + i] = (unsigned char)((b % 8) * 32 + i);
        }
        check("Q8_0, every scale with every value", 1, w + 6, blocks * 34, M, K, 0);
        check("Q8_0, behind an offset", 1, w, blocks * 34 + 6, M, K, 6);
        check("Q8_0, one row", 1, w + 6, blocks * 34, 1, 2048, 0);
        check("Q8_0, a last group that is not full", 1, w + 6, blocks * 34, 260, 8192 - 32, 0);
        free(w);
    }
    { // every value in each of a lane's eight places
        const unsigned n = 65536 * 8;
        uint16_t *w = host((size_t)(n + 16) * 2);
        for (unsigned i = 0; i < n + 16; i++) w[i] = (uint16_t)(i + i / 65536);
        check("BF16, every value in every place", 0, w, (size_t)n * 2, 1, n, 0);
        for (unsigned r = 1; r < 8; r++) check("BF16, a count eight does not divide", 0, w, (size_t)(n + 16) * 2, 1, 4096 + r, 0);
        free(w);
    }
    printf("PASS %u F16 conversion cases, every value\n", cases);
    timing("attn_qkv_gate", 1, 12288, 2048);
    timing("attn_q", 1, 8192, 2048);
    timing("ssm_out", 1, 2048, 4096);
    timing("hc_attn_down_inject", 1, 260, 8192);
    timing("ffn_gate_shexp", 1, 512, 2048);
    timing("hc_ffn_down_inject", 0, 260, 8192);
    timing("hc_ffn_up", 0, 8192, 256);
    return 0;
}
