// Run only on a GPU test host, from the repository's root. No model is loaded.
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 -Isrc/cuda -Isrc/rocm
//   -I/opt/rocm/include tools/validate_rocm_qwen4_attention_rows.c src/rocm/rocm_shim.c
//   -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -lhiprtc -lhipblas -lm
//   -o /tmp/validate-rocm-qwen4-attention-rows
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-qwen4-attention-rows [CASES [MODULE.cu]]
//
// Qwen4's attention for the rows of a pass in one launch (qwen4_attention_rows.cu) against
// the two launches whose words it writes: attention_split_list_q8kv_rows and
// attention_split_combine_rows_gate for the rows that read the keys in a list,
// attention_split_dense_q8kv_rows and attention_split_combine_dense_rows_gate for those that
// read all keys up to their own.
//
// The inputs are random: 1 to 16 rows of a pass in any order, on slots that may repeat, each
// row with a list or without; lists of 2,048 to 2,051 of a slot's keys, or 256 to 2,051 keys
// from the first on; queries whose weights are nearly even up to those that leave one key;
// caches with every 8-bit value; sinks or none. Every word of the output must match, and the
// rows that the table does not name must keep theirs.
//
// Then it times both ways, on keys and values that no cache still has.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { HD = 256, NH = 16, NKV = 2, KEY_BYTES = 576, Q8_BLOCK = 36, ROWS_MAX = 16, SLOTS = 32, KEYS = 8192, TOP = 2048, LIST = TOP + 4, SPLITS = 129, SCRATCH = 96 << 10 };
typedef struct {
    unsigned head_dim, n_heads, n_kv_heads, seq_len, attn_scale_bits, sink_offset, chunk, splits, row_block_keys, row_max_splits, row0, list_stride;
} SplitPush;
typedef struct { unsigned n, row[ROWS_MAX], slot[ROWS_MAX], pos[ROWS_MAX], shift[ROWS_MAX]; } Rows;
typedef struct { SplitPush a; unsigned kv_stride; Rows t; } SplitRowsPush;
typedef struct { unsigned sink_offset, list_stride, kv_stride, launch, attn_scale_bits; Rows t; } RowsPush; // t.shift[i]: 1 for a row with a list

static CudaCtx *ctx;
static void fail(const char *what) {
    fprintf(stderr, "FAIL: %s (%s)\n", what, cuda_last_error());
    exit(1);
}
static void *host(size_t bytes) {
    void *p = malloc(bytes ? bytes : 1);
    if (!p) fail("host allocation");
    return p;
}
static char *read_file(const char *name) {
    FILE *f = fopen(name, "rb");
    if (!f || fseek(f, 0, SEEK_END)) fail(name);
    const long size = ftell(f);
    rewind(f);
    char *s = host((size_t)size + 1);
    if (fread(s, 1, (size_t)size, f) != (size_t)size) fail(name);
    fclose(f);
    s[size] = 0;
    return s;
}
// The engine's module: kernels.cu and the files that only ROCm has.
static char *module(void) {
    static const char *const names[] = {"kernels", "inkling", "inkling_dspark", "qwen4_rows", "qwen4_wide_rows", "qwen4_many_rows", "qwen4_resident_rows", "qwen4_attention_rows", "qwen4_dflash"};
    char *all = NULL;
    size_t n = 0;
    for (size_t i = 0; i < sizeof names / sizeof *names; i++) {
        char file[96];
        snprintf(file, sizeof file, "src/shaders/cuda/%s.cu", names[i]);
        char *s = read_file(file);
        const size_t size = strlen(s);
        all = realloc(all, n + size + 2);
        if (!all) fail("host allocation");
        if (i) all[n++] = '\n';
        memcpy(all + n, s, size + 1);
        n += size;
        free(s);
    }
    return all;
}
static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void) {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return (uint32_t)(rng >> 32);
}
static float normal(void) {
    const float u = ((float)rnd() + 1.0f) / 4294967296.0f, v = (float)rnd() / 4294967296.0f;
    return sqrtf(-2.0f * logf(u)) * cosf(6.2831853f * v);
}
static CudaBuf *buffer(size_t bytes) {
    CudaBuf *b = cuda_create_buffer(ctx, bytes);
    if (!b) fail("device allocation");
    return b;
}
static CudaBuf *upload(void *data, size_t bytes) { // takes the host copy
    CudaBuf *b = buffer(bytes);
    cuda_upload(ctx, b, data, bytes);
    free(data);
    return b;
}
static CudaBuf *zeroed(size_t bytes) { return upload(calloc(bytes, 1), bytes); }
static CudaBuf *cache(void) {
    const size_t bytes = (size_t)SLOTS * KEYS * KEY_BYTES;
    unsigned char *h = host(bytes);
    for (size_t at = 0; at < bytes; at += Q8_BLOCK) {
        const float scale = 0.002f + 0.01f * (float)rnd() / 4294967296.0f;
        memcpy(h + at, &scale, 4);
        for (unsigned i = 4; i < Q8_BLOCK; i += 4) { const uint32_t w = rnd(); memcpy(h + at + i, &w, 4); }
    }
    return upload(h, bytes);
}

static CudaPipe *split_list, *combine_list, *split_all, *combine_all, *rows_kernel;
static CudaBuf *k, *v, *q, *list, *sinks, *gate, *part, *scratch, *chain, *out[2];
static const size_t out_bytes = (size_t)ROWS_MAX * NH * HD * 4;
static const uint32_t b256[3] = {256, 1, 1}, b512[3] = {512, 1, 1};

static unsigned splits_of(unsigned keys) { return (keys + 15) / 16; }
static void two_launches(CudaCmd *cmd, const Rows *t, unsigned sink) {
    for (unsigned listed = 0; listed < 2; listed++) {
        SplitRowsPush p;
        memset(&p, 0, sizeof p);
        unsigned most = 0;
        for (unsigned i = 0; i < t->n; i++)
            if (t->shift[i] == listed) {
                p.t.row[p.t.n] = t->row[i]; p.t.slot[p.t.n] = t->slot[i]; p.t.pos[p.t.n++] = t->pos[i];
                if (splits_of(t->pos[i] + 1) > most) most = splits_of(t->pos[i] + 1);
            }
        if (!p.t.n) continue;
        const SplitPush a = {HD, NH, NKV, 0, 0, sink, 16, SPLITS, 0, 0, 0, LIST}, b = {HD, NH, NKV, 0, 0, sink, 0, most, 16, 256, 0, 0};
        p.a = listed ? a : b;
        p.kv_stride = KEYS * KEY_BYTES;
        const uint32_t gs[3] = {NKV, p.a.splits, p.t.n}, gc[3] = {NH, p.t.n, 1};
        CudaBuf *with[] = {q, k, v, list, part}, *without[] = {q, k, v, part}, *c[] = {part, sinks, gate, out[0]};
        cuda_dispatch(cmd, listed ? split_list : split_all, gs, b256, listed ? with : without, listed ? 5 : 4, &p, sizeof p, 0);
        cuda_dispatch(cmd, listed ? combine_list : combine_all, gc, b256, c, 4, &p, sizeof p, 0);
    }
}
static unsigned launches;
static void one_launch(CudaCmd *cmd, const Rows *t, unsigned sink) {
    RowsPush p = {sink, LIST, KEYS * KEY_BYTES, ++launches, 0, *t};
    const uint32_t g[3] = {4 * t->n, 1, 1};
    CudaBuf *a[] = {q, k, v, list, sinks, gate, out[1], scratch, chain};
    cuda_dispatch(cmd, rows_kernel, g, b512, a, 9, &p, sizeof p, 0);
}

// Queries and gates of the pass, and a list of a slot's keys for every row of the table that has one.
static void inputs(const Rows *t) {
    static float hq[ROWS_MAX * NH * HD], hg[ROWS_MAX * NH * HD];
    static unsigned hl[ROWS_MAX * LIST];
    static const float widths[] = {0.05f, 1.0f, 1.0f, 4.0f, 60.0f};
    for (unsigned r = 0; r < ROWS_MAX; r++) {
        const float width = widths[rnd() % 5];
        for (unsigned i = 0; i < NH * HD; i++) { hq[r * NH * HD + i] = width * normal(); hg[r * NH * HD + i] = 3.0f * normal(); }
    }
    memset(hl, 0xff, sizeof hl); // a place that no kernel may read
    for (unsigned i = 0; i < t->n; i++) {
        if (!t->shift[i]) continue;
        unsigned *l = hl + t->row[i] * LIST, n = TOP + (t->pos[i] + 1) % 4, at = 0;
        l[0] = n;
        for (unsigned p = 0; p <= t->pos[i] && at < n; p++) // n of pos + 1, each choice as likely
            if (rnd() % (t->pos[i] + 1 - p) < n - at) l[++at] = p;
        if (at != n) fail("a list");
    }
    cuda_upload(ctx, q, hq, sizeof hq);
    cuda_upload(ctx, gate, hg, sizeof hg);
    cuda_upload(ctx, list, hl, sizeof hl);
}
static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}
static int by_value(const void *a, const void *b) { return (*(const double *)a > *(const double *)b) - (*(const double *)a < *(const double *)b); }
// Microseconds a layer: each call has other slots, 32 in turn.
static double time_us(Rows t, int one, unsigned slots) {
    enum { CALLS = 96, RUNS = 9 };
    double us[RUNS];
    for (int r = 0; r < RUNS; r++) {
        CudaCmd *cmd = cuda_begin_command(ctx);
        const double t0 = now_us();
        for (unsigned c = 0; c < CALLS; c++) {
            for (unsigned i = 0; i < t.n; i++) t.slot[i] = (c * slots + i % slots) % SLOTS;
            if (one) one_launch(cmd, &t, 0);
            else two_launches(cmd, &t, 0);
        }
        cuda_commit_and_wait(cmd);
        us[r] = (now_us() - t0) / CALLS;
    }
    qsort(us, RUNS, sizeof *us, by_value);
    return us[RUNS / 2];
}

int main(int argc, char **argv) {
    const unsigned cases = argc > 1 ? (unsigned)atoi(argv[1]) : 200;
    ctx = cuda_init(0);
    if (!ctx) fail("GPU init");
    char *src = argc > 2 ? read_file(argv[2]) : module();
    struct { CudaPipe **p; const char *name; } const pipes[] = {{&split_list, "attention_split_list_q8kv_rows"}, {&combine_list, "attention_split_combine_rows_gate"},
        {&split_all, "attention_split_dense_q8kv_rows"}, {&combine_all, "attention_split_combine_dense_rows_gate"}, {&rows_kernel, "qwen4_attention_rows_q8"}};
    for (size_t i = 0; i < sizeof pipes / sizeof *pipes; i++)
        if (!(*pipes[i].p = cuda_create_pipeline(ctx, src, pipes[i].name, NULL, 0))) fail(pipes[i].name);
    free(src);
    k = cache();
    v = cache();
    q = buffer(out_bytes);
    gate = buffer(out_bytes);
    list = buffer((size_t)ROWS_MAX * LIST * 4);
    part = buffer((size_t)ROWS_MAX * NH * SPLITS * (HD + 2) * 4);
    scratch = zeroed((size_t)ROWS_MAX * NKV * SCRATCH);
    chain = zeroed(4096);
    out[0] = buffer(out_bytes);
    out[1] = buffer(out_bytes);
    float *s = host(3 * NH * 4); // none, some, far above and below the scores
    for (unsigned i = 0; i < NH; i++) { s[i] = NAN; s[NH + i] = normal(); s[2 * NH + i] = i % 2 ? 40.0f : -40.0f; }
    sinks = upload(s, 3 * NH * 4);

    unsigned *got[2] = {host(out_bytes), host(out_bytes)}, *guard = host(out_bytes), wrong = 0;
    memset(guard, 0xa5, out_bytes);
    size_t words = 0;
    for (unsigned c = 0; c < cases; c++) {
        Rows t;
        memset(&t, 0, sizeof t);
        t.n = c < 32 ? 1 + c % ROWS_MAX : 1 + rnd() % ROWS_MAX;
        const unsigned kind = rnd() % 4; // lists only, none, or some
        unsigned order[ROWS_MAX];
        for (unsigned i = 0; i < ROWS_MAX; i++) order[i] = i;
        for (unsigned i = ROWS_MAX - 1; i; i--) { const unsigned j = rnd() % (i + 1), x = order[i]; order[i] = order[j]; order[j] = x; }
        for (unsigned i = 0; i < t.n; i++) {
            t.row[i] = order[i];
            t.slot[i] = rnd() % SLOTS;
            t.shift[i] = kind == 0 || (kind > 1 && rnd() % 2);
            t.pos[i] = t.shift[i] ? TOP + 3 + rnd() % (KEYS - TOP - 3) : 255 + rnd() % (rnd() % 4 ? TOP + 3 - 256 : 40);
        }
        inputs(&t);
        for (int o = 0; o < 2; o++) cuda_upload(ctx, out[o], guard, out_bytes);
        const unsigned sink = NH * (rnd() % 3);
        CudaCmd *cmd = cuda_begin_command(ctx);
        two_launches(cmd, &t, sink);
        one_launch(cmd, &t, sink);
        cuda_commit_and_wait(cmd);
        if (*cuda_last_error()) fail("launch");
        for (int o = 0; o < 2; o++) cuda_download(ctx, out[o], got[o], out_bytes);
        unsigned bad = 0, named = 0;
        for (size_t i = 0; i < out_bytes / 4; i++) {
            if (got[0][i] != got[1][i] && bad++ == 0) {
                float a, b;
                memcpy(&a, &got[0][i], 4);
                memcpy(&b, &got[1][i], 4);
                unsigned e = 0;
                while (e < t.n && t.row[e] != i / (NH * HD)) e++;
                printf("case %u, %u rows: row %zu (entry %u, %s, %u keys), head %zu, column %zu: %.9g, not %.9g\n", c, t.n, i / (NH * HD), e,
                       e == t.n ? "not named" : t.shift[e] ? "list" : "all keys", e == t.n ? 0 : t.shift[e] ? TOP + (t.pos[e] + 1) % 4 : t.pos[e] + 1,
                       i / HD % NH, i % HD, b, a);
            }
            named += got[0][i] != guard[i];
        }
        if (named < t.n * NH * HD * 9 / 10) fail("the reference wrote too little");
        if (bad) printf("  %u of %u words differ\n", bad, t.n * NH * HD);
        wrong += bad != 0;
        words += (size_t)t.n * NH * HD;
        if (wrong > 8) break;
    }
    unsigned state[8];
    cuda_download(ctx, chain, state, sizeof state);
    if (state[2]) fail("a block gave up waiting for the other one of its pair");
    if (wrong) { printf("FAIL: %u cases differ\n", wrong); return 1; }
    printf("PASS: %u cases, %zu output words as the two launches write them\n", cases, words);

    printf("\nmicroseconds a layer: split and combine -> one launch\n");
    static const struct { unsigned rows, slots; } shapes[] = {{1, 1}, {2, 1}, {4, 1}, {8, 1}, {2, 2}, {4, 4}, {8, 8}, {8, 4}, {16, 8}, {16, 4}, {16, 2}};
    static const unsigned lengths[] = {7000, 1000, 300};
    for (size_t l = 0; l < sizeof lengths / sizeof *lengths; l++)
        for (size_t i = 0; i < sizeof shapes / sizeof *shapes; i++) {
            Rows t;
            memset(&t, 0, sizeof t);
            t.n = shapes[i].rows;
            for (unsigned r = 0; r < t.n; r++) { t.row[r] = r; t.pos[r] = lengths[l] + r / shapes[i].slots; t.shift[r] = lengths[l] > TOP; }
            inputs(&t);
            // Rows of a slot choose nearly the same keys: here, the same ones.
            time_us(t, 1, shapes[i].slots);
            const double two = time_us(t, 0, shapes[i].slots), one = time_us(t, 1, shapes[i].slots);
            printf("%2u rows of %u slots, %4u tokens: %7.1f -> %6.1f\n", t.n, shapes[i].slots, lengths[l], two, one);
        }
    if (*cuda_last_error()) fail("timed launch");
    return 0;
}
