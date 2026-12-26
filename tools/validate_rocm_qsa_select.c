// Run only on a GPU test host. No model is loaded.
// git show origin/main:src/shaders/cuda/kernels.cu > /tmp/zinc-qsa-select-reference.cu
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_qsa_select.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-qsa-select
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-qsa-select /tmp/zinc-qsa-select-reference.cu
//
// Runs this tree's qwen4_qsa_select and the reference source's on the same
// block scores: decode rows, verify rows and prefill passes, from 4K to
// 524,288 tokens, with continuous scores, relu sums and heavy ties. Every word
// of both mask and key-list buffers, guards included, must match, and both
// must match an independent CPU selection (the n_top highest scores, ties to
// the lower block). Every row with a key list also goes through this tree's
// split selection (qwen4_qsa_select_hist x 3, then qwen4_qsa_select_mask),
// twice and with an odd slice count, on one workspace that is zeroed once:
// it must match too, and leave the workspace's histograms and counts at zero.
// A stress loop repeats the split on an 8-row verify. Then it times, per
// call with the launches back to back in one submission, the reference
// kernel, this tree's, and the split's four launches.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { unsigned t0, base, kpool, n_top, stride, words, with_list, list_stride; } Push;
typedef struct { unsigned t0, base, kpool, n_top, words, list_stride, slice_words, ws_stride, stride, pass; } SplitPush;
enum { KPOOL = 4, N_TOP = 512, LIST_ROWS = 8 };
// kernels.cu's zinc_qsa_ws_state, zinc_qsa_ws_eq and zinc_qsa_split_max_words;
// one workspace stride, as one Qsa keeps, for every case.
enum { WS_STATE = 5120, WS_HEAD = 5124, SPLIT_MAX_WORDS = 8192, WS_STRIDE = (WS_HEAD + SPLIT_MAX_WORDS + 63) / 64 * 64 };
static const unsigned guard_mask = 0xA5A5A5A5u, guard_list = 0x5A5A5A5Au;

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
    void *p = malloc(bytes);
    if (!p) fail("host allocation");
    return p;
}
static CudaBuf *buffer(CudaCtx *ctx, const void *data, size_t bytes) {
    CudaBuf *p = cuda_create_buffer(ctx, bytes);
    if (!p) fail("device allocation");
    if (data) cuda_upload(ctx, p, data, bytes);
    return p;
}

static uint32_t hash3(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t h = a * 2654435761u ^ (b + 0x9e3779b9u) * 40503u ^ c * 2246822519u;
    h ^= h >> 15; h *= 2246822507u; h ^= h >> 13; h *= 3266489917u; h ^= h >> 16;
    return h;
}
static float unit(uint32_t h) { return ((h >> 8) + 0.5f) / 16777216.0f; }
// Block g's score for row r. Real scores are weighted sums of relus over the
// indexer heads, so >= 0.
static float score(int gen, unsigned r, unsigned g) {
    const uint32_t h = hash3(g, r, 977u + (unsigned)gen);
    switch (gen) {
    case 0: { // four relu terms of normal dot products
        float s = 0;
        for (unsigned i = 0; i < 4; i++) {
            const float u1 = unit(hash3(h, i, 1)), u2 = unit(hash3(h, i, 2));
            const float z = sqrtf(-2 * logf(u1)) * cosf(6.2831853f * u2);
            if (z > 0) s += (0.5f + 0.25f * (float)i) * z;
        }
        return s;
    }
    case 1: return (float)(h % 1000000u) / 10000.0f;        // continuous, few ties
    case 2: return (float)(h % 97u) / 8.0f;                 // many ties
    case 3: return (float)(h % 3u);                         // ties everywhere
    case 4: return 1.5f;                                    // all equal
    case 5: return (h % 10u) ? 0.0f : (float)(h % 1000u) / 7.0f; // mostly exact zeros
    default: return g >= 1000u && g < 1000u + N_TOP ? 5.0f : 1.0f; // exactly n_top on top
    }
}
static const char *gen_name[] = {"relu sums", "continuous", "97 levels", "3 levels", "all equal", "mostly zero", "exact n_top"};
enum { GENS = 7 };

static uint32_t bits_of(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

// The CPU selection of row t: mask words [0, words_used) and, with a list,
// its key list, written into the same layout the kernel uses.
static unsigned *g_order_bits;
static int by_score(const void *a, const void *b) {
    const unsigned x = *(const unsigned *)a, y = *(const unsigned *)b;
    if (g_order_bits[x] != g_order_bits[y]) return g_order_bits[x] > g_order_bits[y] ? -1 : 1;
    return x < y ? -1 : x > y;
}
static void cpu_select(const float *row, Push p, unsigned t, unsigned *mask, unsigned *list) {
    const unsigned position = p.base + t, nv = (position + 1) / p.kpool;
    unsigned *mrow = mask + (size_t)t * p.words;
    const unsigned words_used = (nv + 31) / 32;
    for (unsigned w = 0; w < words_used; w++) mrow[w] = 0;
    if (nv <= p.n_top) {
        for (unsigned g = 0; g < nv; g++) mrow[g >> 5] |= 1u << (g & 31);
    } else {
        unsigned *idx = host((size_t)nv * 4), *b = host((size_t)nv * 4);
        for (unsigned g = 0; g < nv; g++) { idx[g] = g; b[g] = bits_of(row[g]); }
        g_order_bits = b;
        qsort(idx, nv, 4, by_score);
        for (unsigned i = 0; i < p.n_top; i++) mrow[idx[i] >> 5] |= 1u << (idx[i] & 31);
        free(idx); free(b);
    }
    if (!p.with_list) return;
    unsigned *l = list + (size_t)t * p.list_stride, n = 1;
    for (unsigned g = 0; g < nv; g++)
        if ((mrow[g >> 5] >> (g & 31)) & 1u) for (unsigned m = 0; m < p.kpool; m++) l[n++] = g * p.kpool + m;
    for (unsigned key = nv * p.kpool; key <= position; key++) l[n++] = key;
    l[0] = n - 1;
}

typedef struct { CudaCtx *ctx; CudaPipe *pipe; } Side;
typedef struct { CudaCtx *ctx; CudaPipe *hist, *mask; CudaBuf *ws; } Split;
static Split g_split;
static unsigned g_split_cases;

// qwen4_cuda.zig's Qsa.splitSlices: about 2,048 blocks a slice, at most 32,
// no empty slice. `forced` replaces the slice count it aims for.
static unsigned slices_for(unsigned blocks, unsigned forced, unsigned *slice_words) {
    const unsigned words = (blocks + 31) / 32;
    unsigned want = forced ? forced : (blocks + 2047) / 2048;
    if (want < 1) want = 1;
    if (want > 32) want = 32;
    *slice_words = (words + want - 1) / want;
    return (words + *slice_words - 1) / *slice_words;
}
static SplitPush split_push(Push p, unsigned slice_words) {
    SplitPush q = {p.t0, p.base, p.kpool, p.n_top, p.words, p.list_stride, slice_words, WS_STRIDE, p.stride, 0};
    return q;
}
static void split_dispatch(CudaCmd *cmd, CudaBuf *scores, CudaBuf *mask, CudaBuf *list, SplitPush p, unsigned slices, unsigned rows) {
    unsigned grid[] = {slices, rows, 1}, block[] = {256, 1, 1};
    CudaBuf *hb[] = {scores, g_split.ws}, *mb[] = {scores, mask, list, g_split.ws};
    for (p.pass = 0; p.pass < 3; p.pass++) cuda_dispatch(cmd, g_split.hist, grid, block, hb, 2, &p, sizeof p, 0);
    cuda_dispatch(cmd, g_split.mask, grid, block, mb, 4, &p, sizeof p, 0);
}
static void split_launch(CudaBuf *scores, CudaBuf *mask, CudaBuf *list, SplitPush p, unsigned slices, unsigned rows, unsigned times) {
    CudaCmd *cmd = cuda_begin_command(g_split.ctx);
    for (unsigned i = 0; i < times; i++) split_dispatch(cmd, scores, mask, list, p, slices, rows);
    cuda_commit_and_wait(cmd);
    if (*cuda_last_error()) fail("split launch");
}
// After a split call every row's histograms and finished-block count are zero.
static void check_ws_clean(const char *what) {
    static unsigned w[LIST_ROWS * WS_STRIDE];
    cuda_download(g_split.ctx, g_split.ws, w, sizeof w);
    for (unsigned r = 0; r < LIST_ROWS; r++) {
        const unsigned *row = w + (size_t)r * WS_STRIDE;
        for (unsigned i = 0; i < WS_STATE; i++) if (row[i]) { fprintf(stderr, "%s: row %u word %u\n", what, r, i); fail("split selection left a histogram dirty"); }
        if (row[WS_STATE + 3]) { fprintf(stderr, "%s: row %u\n", what, r); fail("split selection left its block count set"); }
    }
}
// The split selection of one case into fresh guarded buffers; returns its
// slice count.
static unsigned split_case(const float *sc, size_t sn, const unsigned *m0, size_t mn, const unsigned *l0, size_t ln,
                           Push p, unsigned rows, unsigned forced, unsigned *mo, unsigned *lo) {
    const unsigned blocks = (p.base + p.t0 + rows) / p.kpool;
    unsigned slice_words;
    const unsigned slices = slices_for(blocks, forced, &slice_words);
    CudaBuf *s = buffer(g_split.ctx, sc, sn * 4), *m = buffer(g_split.ctx, m0, mn * 4), *l = buffer(g_split.ctx, l0, ln * 4);
    split_launch(s, m, l, split_push(p, slice_words), slices, rows, 1);
    cuda_download(g_split.ctx, m, mo, mn * 4);
    cuda_download(g_split.ctx, l, lo, ln * 4);
    cuda_free_buffer(s); cuda_free_buffer(m); cuda_free_buffer(l);
    check_ws_clean("split case");
    return slices;
}

static void launch(Side s, CudaBuf *scores, CudaBuf *mask, CudaBuf *list, Push p, unsigned rows, unsigned times) {
    unsigned grid[] = {rows, 1, 1}, block[] = {256, 1, 1};
    CudaBuf *b[] = {scores, mask, list};
    CudaCmd *cmd = cuda_begin_command(s.ctx);
    for (unsigned i = 0; i < times; i++) cuda_dispatch(cmd, s.pipe, grid, block, b, 3, &p, sizeof p, 0);
    cuda_commit_and_wait(cmd);
    if (*cuda_last_error()) fail("launch");
}

// One case: rows t0 .. t0 + rows - 1 at base, through both kernels and the CPU.
static void test_case(Side cur, Side ref, int gen, unsigned base, unsigned t0, unsigned rows,
                      unsigned with_list, unsigned max_blocks) {
    Push p = {t0, base, KPOOL, N_TOP, max_blocks, (max_blocks + 31) / 32, with_list, 1 + N_TOP * KPOOL + KPOOL - 1};
    const size_t sn = (size_t)rows * max_blocks, mn = (size_t)(t0 + rows) * p.words + 64, ln = (size_t)LIST_ROWS * p.list_stride + 64;
    float *sc = host(sn * 4);
    for (unsigned tl = 0; tl < rows; tl++) {
        const unsigned nv = (base + t0 + tl + 1) / KPOOL;
        if (nv > max_blocks) fail("case exceeds max_blocks");
        for (unsigned g = 0; g < max_blocks; g++) sc[(size_t)tl * max_blocks + g] = g < nv ? score(gen, t0 + tl, g) : 0.0f;
    }
    unsigned *m0 = host(mn * 4), *l0 = host(ln * 4);
    for (size_t i = 0; i < mn; i++) m0[i] = guard_mask;
    for (size_t i = 0; i < ln; i++) l0[i] = guard_list;
    unsigned *mc = host(mn * 4), *lc = host(ln * 4), *mr = host(mn * 4), *lr = host(ln * 4);
    Side sides[2] = {cur, ref};
    unsigned *mo[2] = {mc, mr}, *lo[2] = {lc, lr};
    for (int k = 0; k < 2; k++) {
        CudaBuf *s = buffer(sides[k].ctx, sc, sn * 4), *m = buffer(sides[k].ctx, m0, mn * 4), *l = buffer(sides[k].ctx, l0, ln * 4);
        launch(sides[k], s, m, l, p, rows, 1);
        cuda_download(sides[k].ctx, m, mo[k], mn * 4);
        cuda_download(sides[k].ctx, l, lo[k], ln * 4);
        cuda_free_buffer(s); cuda_free_buffer(m); cuda_free_buffer(l);
    }
    if (memcmp(mc, mr, mn * 4) || memcmp(lc, lr, ln * 4)) {
        fprintf(stderr, "%s base=%u t0=%u rows=%u\n", gen_name[gen], base, t0, rows);
        fail("this tree's selection differs from the reference kernel's");
    }
    // The CPU writes the same words the kernel does; everything else keeps its guard.
    unsigned *me = host(mn * 4), *le = host(ln * 4);
    memcpy(me, m0, mn * 4); memcpy(le, l0, ln * 4);
    for (unsigned tl = 0; tl < rows; tl++) cpu_select(sc + (size_t)tl * max_blocks, p, t0 + tl, me, le);
    if (memcmp(mc, me, mn * 4) || memcmp(lc, le, ln * 4)) {
        fprintf(stderr, "%s base=%u t0=%u rows=%u\n", gen_name[gen], base, t0, rows);
        fail("selection differs from the CPU reference");
    }
    // The split selection, on what the previous calls left in the workspace:
    // twice with the host's slicing, then with seven slices.
    if (with_list && rows <= LIST_ROWS && p.words <= SPLIT_MAX_WORDS) {
        const unsigned forced[] = {0, 0, 7};
        for (int k = 0; k < 3; k++) {
            const unsigned slices = split_case(sc, sn, m0, mn, l0, ln, p, rows, forced[k], mc, lc);
            if (memcmp(mc, mr, mn * 4) || memcmp(lc, lr, ln * 4)) {
                fprintf(stderr, "%s base=%u t0=%u rows=%u slices=%u call=%d\n", gen_name[gen], base, t0, rows, slices, k);
                fail("the split selection differs from the reference kernel's");
            }
        }
        g_split_cases++;
    }
    free(sc); free(m0); free(l0); free(mc); free(lc); free(mr); free(lr); free(me); free(le);
}

// Back-to-back split calls of an 8-row verify at 239K, scores changing every
// call, each checked against the reference kernel.
static void stress_split(Side ref, unsigned calls) {
    const unsigned rows = 8, base = 239133, max_blocks = 65536;
    Push p = {0, base, KPOOL, N_TOP, max_blocks, (max_blocks + 31) / 32, 1, 1 + N_TOP * KPOOL + KPOOL - 1};
    const size_t sn = (size_t)rows * max_blocks, mn = (size_t)rows * p.words + 64, ln = (size_t)LIST_ROWS * p.list_stride + 64;
    float *sc = host(sn * 4);
    unsigned *m0 = host(mn * 4), *l0 = host(ln * 4), *mr = host(mn * 4), *lr = host(ln * 4), *ms = host(mn * 4), *ls = host(ln * 4);
    for (size_t i = 0; i < mn; i++) m0[i] = guard_mask;
    for (size_t i = 0; i < ln; i++) l0[i] = guard_list;
    unsigned slice_words;
    const unsigned slices = slices_for((base + rows) / KPOOL, 0, &slice_words);
    CudaBuf *ss = buffer(g_split.ctx, NULL, sn * 4), *sm = buffer(g_split.ctx, m0, mn * 4), *sl = buffer(g_split.ctx, l0, ln * 4);
    CudaBuf *rs = buffer(ref.ctx, NULL, sn * 4), *rm = buffer(ref.ctx, m0, mn * 4), *rl = buffer(ref.ctx, l0, ln * 4);
    for (unsigned c = 0; c < calls; c++) {
        const int gen = (int)(c % GENS);
        for (unsigned tl = 0; tl < rows; tl++) {
            const unsigned nv = (base + tl + 1) / KPOOL;
            for (unsigned g = 0; g < max_blocks; g++) sc[(size_t)tl * max_blocks + g] = g < nv ? score(gen, tl + 8 * c, g) : 0.0f;
        }
        cuda_upload(g_split.ctx, ss, sc, sn * 4);
        cuda_upload(ref.ctx, rs, sc, sn * 4);
        split_launch(ss, sm, sl, split_push(p, slice_words), slices, rows, 1);
        launch(ref, rs, rm, rl, p, rows, 1);
        cuda_download(g_split.ctx, sm, ms, mn * 4); cuda_download(g_split.ctx, sl, ls, ln * 4);
        cuda_download(ref.ctx, rm, mr, mn * 4); cuda_download(ref.ctx, rl, lr, ln * 4);
        if (memcmp(ms, mr, mn * 4) || memcmp(ls, lr, ln * 4)) {
            fprintf(stderr, "stress call %u (%s)\n", c, gen_name[gen]);
            fail("a repeated split selection differs from the reference kernel's");
        }
    }
    check_ws_clean("stress");
    cuda_free_buffer(ss); cuda_free_buffer(sm); cuda_free_buffer(sl);
    cuda_free_buffer(rs); cuda_free_buffer(rm); cuda_free_buffer(rl);
    free(sc); free(m0); free(l0); free(mr); free(lr); free(ms); free(ls);
}

static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}
// Microseconds per call: `times` calls in one submission, best of 3. A call
// is one launch of `s`, or with `split` the split selection's four.
static double time_side(Side s, int split, int gen, unsigned base, unsigned rows, unsigned with_list, unsigned max_blocks) {
    Push p = {0, base, KPOOL, N_TOP, max_blocks, (max_blocks + 31) / 32, with_list, 1 + N_TOP * KPOOL + KPOOL - 1};
    const size_t sn = (size_t)rows * max_blocks;
    float *sc = host(sn * 4);
    for (unsigned tl = 0; tl < rows; tl++) {
        const unsigned nv = (base + tl + 1) / KPOOL;
        for (unsigned g = 0; g < max_blocks; g++) sc[(size_t)tl * max_blocks + g] = g < nv ? score(gen, tl, g) : 0.0f;
    }
    CudaBuf *b = buffer(s.ctx, sc, sn * 4), *m = buffer(s.ctx, NULL, (size_t)rows * p.words * 4 + 256),
            *l = buffer(s.ctx, NULL, (size_t)LIST_ROWS * p.list_stride * 4);
    const unsigned times = rows >= 64 ? 10 : 200;
    unsigned slice_words;
    const unsigned slices = slices_for((base + rows) / KPOOL, 0, &slice_words);
    const SplitPush sp = split_push(p, slice_words);
    if (split) split_launch(b, m, l, sp, slices, rows, 5);
    else launch(s, b, m, l, p, rows, 5);
    double best = 1e30;
    for (int k = 0; k < 3; k++) {
        const double t0 = now_us();
        if (split) split_launch(b, m, l, sp, slices, rows, times);
        else launch(s, b, m, l, p, rows, times);
        const double us = (now_us() - t0) / times;
        if (us < best) best = us;
    }
    cuda_free_buffer(b); cuda_free_buffer(m); cuda_free_buffer(l); free(sc);
    return best;
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "Pass the reference kernel source path.\n"); return 2; }
    char *current = source("src/shaders/cuda/kernels.cu"), *original = source(argv[1]);
    Side cur = {cuda_init(0), NULL}, ref = {cuda_init(0), NULL};
    if (!cur.ctx || !ref.ctx) fail("GPU init");
    cur.pipe = cuda_create_pipeline(cur.ctx, current, "qwen4_qsa_select", NULL, 0);
    ref.pipe = cuda_create_pipeline(ref.ctx, original, "qwen4_qsa_select", NULL, 0);
    if (!cur.pipe || !ref.pipe) fail("compile kernels");
    g_split.ctx = cur.ctx;
    g_split.hist = cuda_create_pipeline(cur.ctx, current, "qwen4_qsa_select_hist", NULL, 0);
    g_split.mask = cuda_create_pipeline(cur.ctx, current, "qwen4_qsa_select_mask", NULL, 0);
    if (!g_split.hist || !g_split.mask) fail("compile the split kernels");
    {
        unsigned *z = calloc((size_t)LIST_ROWS * WS_STRIDE, 4);
        if (!z) fail("host allocation");
        g_split.ws = buffer(cur.ctx, z, (size_t)LIST_ROWS * WS_STRIDE * 4);
        free(z);
    }
    const unsigned B256K = 65536, B384K = 98304, B512K = 131072; // max_blocks at -c 262144, 393216 and 524288
    const unsigned B1M = 262144; // and at -c 1048576, the trained length
    unsigned count = 0;
    for (int gen = 0; gen < GENS; gen++) {
        test_case(cur, ref, gen, 100, 0, 1, 1, B256K);        // every block selected
        test_case(cur, ref, gen, 2047, 0, 1, 1, B256K);       // nv = n_top
        test_case(cur, ref, gen, 2051, 0, 1, 1, B256K);       // first sparse position
        test_case(cur, ref, gen, 4095, 0, 1, 1, B256K);       // decode
        test_case(cur, ref, gen, 120170, 0, 1, 1, B256K);
        test_case(cur, ref, gen, 239141, 0, 1, 1, B256K);
        test_case(cur, ref, gen, 262143, 0, 1, 1, B256K);     // last position of a 256K window
        test_case(cur, ref, gen, 239141, 0, 8, 1, B256K);     // an 8-row verify
        test_case(cur, ref, gen, 2048, 3, 5, 1, B256K);       // a verify straddling 2,051
        test_case(cur, ref, gen, 237000, 0, 256, 0, B256K);   // a prefill pass
        test_case(cur, ref, gen, 2040, 11, 6, 0, B256K);      // a prefill pass from t0
        test_case(cur, ref, gen, 300001, 0, 3, 1, 80000);     // more than one 2,048-word segment
        test_case(cur, ref, gen, 65535, 0, 1, 1, B256K);      // decode at 64K
        test_case(cur, ref, gen, 2050, 0, 2, 1, B256K);       // a row's nv just past n_top
        test_case(cur, ref, gen, 524287, 0, 1, 1, B512K);     // 4,096 mask words
        test_case(cur, ref, gen, 393215, 0, 1, 1, B384K);     // last position of a 384K window
        test_case(cur, ref, gen, 387090, 0, 8, 1, B384K);     // verifies and prefill passes past 2^16 blocks
        test_case(cur, ref, gen, 390000, 0, 64, 0, B384K);
        test_case(cur, ref, gen, 524280, 0, 8, 1, B512K);
        test_case(cur, ref, gen, 522000, 0, 64, 0, B512K);
        test_case(cur, ref, gen, 700001, 0, 3, 1, B1M);       // more than 4,096 mask words in use
        test_case(cur, ref, gen, 1048575, 0, 1, 1, B1M);      // last position of the trained window
        test_case(cur, ref, gen, 1048568, 0, 8, 1, B1M);      // an 8-row verify that ends there
        test_case(cur, ref, gen, 1048512, 0, 64, 0, B1M);     // a prefill pass that ends there
        count += 24;
    }
    printf("PASS: %u cases; masks, key lists and guards match the reference kernel and the CPU\n", count);
    printf("PASS: %u list cases through the split selection, three calls each, workspace clean after each\n", g_split_cases);
    stress_split(ref, 300);
    printf("PASS: 300 back-to-back split calls of an 8-row verify at 239K match the reference kernel\n");
    printf("\nmicroseconds per call (relu-sum scores, launches back to back): reference, this tree, split (4 launches)\n");
    const struct { const char *what; unsigned base, rows, with_list, max_blocks; } timed[] = {
        {"decode, 4,351 tokens", 4350, 1, 1, B256K},
        {"decode, 32,768 tokens", 32767, 1, 1, B256K},
        {"decode, 49,152 tokens", 49151, 1, 1, B256K},
        {"decode, 65,536 tokens", 65535, 1, 1, B256K},
        {"decode, 98,304 tokens", 98303, 1, 1, B256K},
        {"decode, 131,072 tokens", 131071, 1, 1, B256K},
        {"decode, 196,608 tokens", 196607, 1, 1, B256K},
        {"decode, 239,141 tokens", 239140, 1, 1, B256K},
        {"decode, 262,143 tokens", 262142, 1, 1, B256K},
        {"decode, 524,287 tokens", 524286, 1, 1, B1M},
        {"decode, 1,048,575 tokens", 1048574, 1, 1, B1M},
        {"verify 8 rows, 32,768 tokens", 32760, 8, 1, B256K},
        {"verify 8 rows, 65,536 tokens", 65528, 8, 1, B256K},
        {"verify 8 rows, 131,072 tokens", 131064, 8, 1, B256K},
        {"verify 8 rows, 239,141 tokens", 239140, 8, 1, B256K},
        {"verify 8 rows, 1,048,575 tokens", 1048567, 8, 1, B1M},
        {"prefill pass 256 rows, 237K tokens", 237000, 256, 0, B256K},
    };
    for (unsigned i = 0; i < sizeof timed / sizeof timed[0]; i++) {
        const double a = time_side(ref, 0, 0, timed[i].base, timed[i].rows, timed[i].with_list, timed[i].max_blocks);
        const double b = time_side(cur, 0, 0, timed[i].base, timed[i].rows, timed[i].with_list, timed[i].max_blocks);
        if (!timed[i].with_list) {
            printf("  %-36s %9.1f %9.1f\n", timed[i].what, a, b);
            continue;
        }
        unsigned slice_words;
        const unsigned slices = slices_for((timed[i].base + timed[i].rows) / KPOOL, 0, &slice_words);
        const double c = time_side(cur, 1, 0, timed[i].base, timed[i].rows, timed[i].with_list, timed[i].max_blocks);
        printf("  %-36s %9.1f %9.1f %9.1f  (%u slices, %.2fx)\n", timed[i].what, a, b, c, slices, a / c);
    }
    cuda_free_buffer(g_split.ws);
    cuda_free_pipeline(g_split.hist); cuda_free_pipeline(g_split.mask);
    cuda_free_pipeline(cur.pipe); cuda_free_pipeline(ref.pipe);
    cuda_destroy(cur.ctx); cuda_destroy(ref.ctx);
    free(current); free(original);
    return 0;
}
