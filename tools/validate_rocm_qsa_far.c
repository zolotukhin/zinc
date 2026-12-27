// Run only on a GPU test host. No model is loaded.
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_qsa_far.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-qsa-far
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-qsa-far
//
// A Qwen4 K/V cache split between device and system memory (rocm_map_pages with
// and without cpu_ptr) must give the results of one in device memory.
// 1. A split buffer keeps what it holds while system memory is mapped behind
//    more of it, and copies to, from and within it keep every byte, at the
//    boundary too. Unmapping the later part leaves the earlier one.
// 2. Prompt attention over the split cache gives the bytes it gives over a
//    device copy of the same blocks: read over the bus
//    (qwen4_qsa_attention_fused_q8kv), and with the blocks past the split
//    staged in device slots (qwen4_qsa_far_mark, _slots, _copy, _entries, then
//    qwen4_qsa_attention_far_q8kv), with enough slots and with too few.
//    With enough, the system memory is overwritten between the staging and the
//    attention, so a block read from there shows.
// 3. The launches copy each distinct block once: their count is the CPU's, and
//    they leave the marks clear.
// Then it times a chunk's attention over each cache.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { HD = 256, HEADS = 16, KV_HEADS = 2, STRIDE = HD * KV_HEADS, KPOOL = 4, ROW = STRIDE / 32 * 36, BLOCK = KPOOL * ROW };
typedef struct { float scale; signed char values[32]; } KvQ8;
_Static_assert(sizeof(KvQ8) == 36 && BLOCK == 2304, "KV block ABI");
typedef struct { unsigned T, base, kpool, n_top, words, stride, use_mask; } TileListPush;
typedef struct { unsigned T, base, heads, kv_heads, stride, scale, sink; float eps; } AttnPush;
typedef struct { unsigned stride, first, words, cap; } FarPush;

static CudaCtx *ctx;
static char *src;
static unsigned cases;
static uint32_t rng = 0x5eed4321;
static CudaPipe *p_list, *p_fused, *p_mark, *p_slots, *p_copy, *p_entries, *p_far;
static const size_t page = 2 << 20; // cuda/buffer.zig's map_page

static void fail(const char *what) {
    fprintf(stderr, "FAIL: %s\n", what);
    exit(1);
}
static uint32_t next(void) {
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    return rng;
}
static void *allocate(size_t n) {
    void *p = malloc(n);
    if (!p) fail("host allocation");
    return p;
}
static char *source(void) {
    FILE *f = fopen("src/shaders/cuda/kernels.cu", "rb");
    if (!f || fseek(f, 0, SEEK_END)) fail("open kernel source");
    long n = ftell(f);
    if (n < 0 || fseek(f, 0, SEEK_SET)) fail("kernel source size");
    char *s = allocate((size_t)n + 1);
    if (fread(s, 1, (size_t)n, f) != (size_t)n) fail("read kernel source");
    fclose(f);
    s[n] = 0;
    return s;
}
static CudaPipe *pipeline(const char *name) {
    CudaPipe *p = cuda_create_pipeline(ctx, src, name, NULL, 0);
    if (!p) fail(name);
    return p;
}
static CudaBuf *buffer(size_t n) {
    CudaBuf *b = cuda_create_buffer(ctx, n);
    if (!b) fail("device allocation");
    return b;
}
static void put(CudaBuf *b, size_t at, const void *p, size_t n) {
    CudaBuf *view = cuda_alias_buffer(b, at, n);
    if (!view) fail("alias");
    cuda_upload(ctx, view, p, n);
    cuda_free_buffer(view);
    if (cuda_execution_failed(ctx)) fail("upload");
}
static void get(CudaBuf *b, size_t at, void *p, size_t n) {
    CudaBuf *view = cuda_alias_buffer(b, at, n);
    if (!view) fail("alias");
    cuda_download(ctx, view, p, n);
    cuda_free_buffer(view);
    if (cuda_execution_failed(ctx)) fail("download");
}
static CudaBuf *upload(const void *p, size_t n) {
    CudaBuf *b = buffer(n);
    put(b, 0, p, n);
    return b;
}
static void launch(CudaCmd *cmd, CudaPipe *p, unsigned gx, unsigned gy, CudaBuf **args, unsigned n, const void *push, size_t size) {
    const unsigned grid[] = {gx, gy, 1}, block[] = {256, 1, 1};
    cuda_dispatch(cmd, p, grid, block, args, n, push, size, 0);
}
static CudaCmd *begin(void) {
    CudaCmd *cmd = cuda_begin_command(ctx);
    if (!cmd) fail("command begin");
    return cmd;
}
static void finish(CudaCmd *cmd) {
    cuda_commit_and_wait(cmd);
    if (cuda_execution_failed(ctx)) fail("kernel launch");
}
static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec * 1e-3;
}
static unsigned ceil_div(unsigned a, unsigned b) { return (a + b - 1) / b; }

// The cache: K and V in device memory and split at block `first`, same bytes.
static unsigned positions, first;
static KvQ8 *kh, *vh;
static CudaBuf *kd, *vd, *ks, *vs;
static size_t cache_bytes(void) { return (size_t)positions * ROW; }
static size_t first_byte(void) { return (size_t)first * BLOCK; }

// Put memory behind bytes [from, to) of both split buffers, whole pages.
static void map(size_t from, size_t to, int system) {
    void *cpu;
    if (from % page || to % page) fail("a part of the cache is no whole number of pages");
    if (!rocm_map_pages(ctx, ks, from, to - from, system ? &cpu : NULL) || !rocm_map_pages(ctx, vs, from, to - from, system ? &cpu : NULL)) fail("mapping a part of the cache");
}

static void make_cache(unsigned tokens, unsigned device_tokens) {
    positions = tokens;
    first = device_tokens / KPOOL;
    const size_t n = cache_bytes() / sizeof(KvQ8);
    kh = allocate(cache_bytes());
    vh = allocate(cache_bytes());
    for (unsigned side = 0; side < 2; side++) {
        KvQ8 *b = side ? vh : kh;
        for (size_t i = 0; i < n; i++) {
            b[i].scale = (float)(1 + next() % 1000) / 60000.0f;
            for (unsigned j = 0; j < 32; j += 4) {
                const uint32_t w = next();
                for (unsigned k = 0; k < 4; k++) {
                    const signed char c = (signed char)(w >> (8 * k));
                    b[i].values[j + k] = c == -128 ? 0 : c;
                }
            }
        }
    }
    kd = upload(kh, cache_bytes());
    vd = upload(vh, cache_bytes());
    ks = rocm_reserve_buffer(ctx, cache_bytes());
    vs = rocm_reserve_buffer(ctx, cache_bytes());
    if (!ks || !vs) fail("split buffer");
    // Fill each step's bytes as soon as they have memory: the device part, a
    // third of the rest, then all of it. The last step goes once more.
    char *back = allocate(cache_bytes());
    const size_t steps[] = {0, first_byte(), first_byte() + (cache_bytes() - first_byte()) / 3 / page * page, cache_bytes(), cache_bytes()};
    for (unsigned i = 1; i < 5; i++) {
        size_t from = steps[i - 1];
        if (i == 4) {
            from = steps[2];
            rocm_unmap_pages(ctx, ks, from, SIZE_MAX);
            rocm_unmap_pages(ctx, vs, from, SIZE_MAX);
            get(ks, 0, back, from);
            if (memcmp(back, kh, from)) fail("split buffer: what an unmap must leave");
        }
        map(from, steps[i], i > 1);
        put(ks, from, (char *)kh + from, steps[i] - from);
        put(vs, from, (char *)vh + from, steps[i] - from);
    }
    get(ks, 0, back, cache_bytes());
    if (memcmp(back, kh, cache_bytes())) fail("split buffer: whole copy");
    get(vs, 0, back, cache_bytes());
    if (memcmp(back, vh, cache_bytes())) fail("split buffer: whole copy");
    // Ranges around the boundary.
    for (unsigned i = 0; i < 64; i++) {
        const size_t span = 4 * (1 + next() % (1u << 20)), at = (first_byte() - (4u << 20) + 4 * (size_t)(next() % (1u << 20))) & ~(size_t)3;
        if (at + span > cache_bytes()) continue;
        for (size_t j = 0; j < span; j++) ((char *)back)[at + j] = (char)(j * 31 + i);
        put(vs, at, back + at, span);
        memset(back + at, 0, span);
        get(vs, at, back + at, span);
        for (size_t j = 0; j < span; j++) if (back[at + j] != (char)(j * 31 + i)) fail("split buffer: copy at the boundary");
        put(vs, at, (char *)vh + at, span);
    }
    get(vs, 0, back, cache_bytes());
    if (memcmp(back, vh, cache_bytes())) fail("split buffer: bytes around a copy changed");
    free(back);
    printf("PASS split buffers: %u positions, blocks from %u in system memory, mapped in steps\n", positions, first);
    cases++;
}

static void same_bytes(const char *what, const uint16_t *a, const uint16_t *b, size_t bytes) {
    if (!memcmp(a, b, bytes)) return;
    size_t differ = 0;
    for (size_t i = 0; i < bytes / 2; i++) differ += a[i] != b[i];
    fprintf(stderr, "%s: %zu of %zu values differ\n", what, differ, bytes / 2);
    fail("the split cache changed the attention");
}

// T tokens from `base`: each selects n_top blocks, from a shared pool of
// `pool` of them (a real chunk's tokens select many of the same blocks).
typedef struct {
    unsigned T, base, tiles, stride, words, distinct, listed;
    CudaBuf *q, *norm, *turn, *mask, *list, *counts, *sinks, *out; // q: queries and gates, as the projection leaves them
    size_t out_bytes;
    TileListPush lp;
    AttnPush ap;
} Chunk;
static Chunk make_chunk(unsigned base, unsigned T, unsigned n_top, unsigned pool) {
    Chunk c = {.T = T, .base = base, .tiles = ceil_div(T, 16)};
    if (base + T > positions) fail("chunk past the cache");
    const unsigned blocks = ceil_div(base + T, KPOOL), old = base / KPOOL;
    c.stride = blocks < 16 * (n_top + 1) ? blocks : 16 * (n_top + 1);
    c.words = ceil_div(blocks, 32);
    unsigned *mask = calloc((size_t)T * c.words, 4), *from = allocate((size_t)pool * 4);
    if (!mask) fail("host allocation");
    for (unsigned i = 0; i < pool; i++) from[i] = next() % old;
    for (unsigned t = 0; t < T; t++)
        for (unsigned set = 0; set < n_top;) {
            const unsigned g = from[next() % pool], bit = 1u << (g & 31u);
            unsigned *w = &mask[(size_t)t * c.words + (g >> 5)];
            // A pool with repeats may hold fewer than n_top blocks.
            if (*w & bit) { if (next() % 64 == 0) set++; continue; }
            *w |= bit;
            set++;
        }
    c.mask = upload(mask, (size_t)T * c.words * 4);
    c.list = buffer(((size_t)c.tiles * c.stride + 8) * 8);
    c.counts = buffer((size_t)c.tiles * 4);
    c.lp = (TileListPush){T, base, KPOOL, n_top, c.words, c.stride, 1};
    c.ap = (AttnPush){T, base, HEADS, KV_HEADS, c.stride, 0, 0, 1e-6f};
    const size_t values = (size_t)T * HEADS * HD;
    c.out_bytes = values * 2;
    float *q = allocate(values * 8), *turn = allocate((size_t)T * 256), norm[HD], sinks[HEADS];
    for (size_t i = 0; i < values * 2; i++) q[i] = (float)(int32_t)next() / 2147483648.0f;
    for (size_t i = 0; i < (size_t)T * 32; i++) {
        const double angle = next() / 4294967296.0 * 6.283185307179586;
        turn[2 * i] = (float)cos(angle);
        turn[2 * i + 1] = (float)sin(angle);
    }
    for (unsigned i = 0; i < HD; i++) norm[i] = 1.0f + 0.3f * (float)(int32_t)next() / 2147483648.0f;
    for (unsigned h = 0; h < HEADS; h++) sinks[h] = h % 2 ? NAN : -0.25f;
    c.q = upload(q, values * 8);
    c.norm = upload(norm, sizeof norm);
    c.turn = upload(turn, (size_t)T * 256);
    c.sinks = upload(sinks, sizeof sinks);
    c.out = buffer(c.out_bytes);
    CudaCmd *cmd = begin();
    launch(cmd, p_list, c.tiles, 1, (CudaBuf *[]){c.mask, c.list, c.counts}, 3, &c.lp, sizeof c.lp);
    finish(cmd);
    // The distinct blocks past the split, by the CPU.
    unsigned *list = allocate((size_t)c.tiles * c.stride * 8), *counts = allocate((size_t)c.tiles * 4);
    unsigned char *seen = calloc(blocks, 1);
    if (!seen) fail("host allocation");
    get(c.list, 0, list, (size_t)c.tiles * c.stride * 8);
    get(c.counts, 0, counts, (size_t)c.tiles * 4);
    for (unsigned i = 0; i < c.tiles; i++) {
        if (counts[i] > c.stride) fail("a tile lists more blocks than its stride");
        for (unsigned e = 0; e < counts[i]; e++) {
            const unsigned g = list[((size_t)i * c.stride + e) * 2];
            if (g >= first) { c.listed++; c.distinct += !seen[g]; seen[g] = 1; }
        }
    }
    free(mask); free(from); free(q); free(turn); free(list); free(counts); free(seen);
    return c;
}
static void free_chunk(Chunk *c) {
    CudaBuf *all[] = {c->q, c->norm, c->turn, c->mask, c->list, c->counts, c->sinks, c->out};
    for (unsigned i = 0; i < sizeof all / sizeof all[0]; i++) cuda_free_buffer(all[i]);
}
static void attend(CudaCmd *cmd, const Chunk *c, CudaBuf *k, CudaBuf *v) {
    launch(cmd, p_fused, KV_HEADS, c->tiles, (CudaBuf *[]){c->q, c->norm, c->turn, k, v, c->list, c->counts, c->sinks, c->out}, 9, &c->ap, sizeof c->ap);
}
typedef struct { unsigned cap; CudaBuf *k, *v, *ws; FarPush pc; } Far;
static Far make_far(unsigned cap) {
    Far f = {.cap = cap, .k = buffer(((size_t)cap + 1) * BLOCK), .v = buffer(((size_t)cap + 1) * BLOCK)};
    f.pc = (FarPush){0, first, ceil_div(positions / KPOOL - first, 32), cap};
    const size_t n = 3 * (size_t)f.pc.words + 2 + cap;
    unsigned *zeros = calloc(n, 4);
    if (!zeros) fail("host allocation");
    f.ws = upload(zeros, n * 4);
    free(zeros);
    return f;
}
static void free_far(Far *f) { cuda_free_buffer(f->k); cuda_free_buffer(f->v); cuda_free_buffer(f->ws); }
static void stage(CudaCmd *cmd, const Chunk *c, Far *f) {
    f->pc.stride = c->stride;
    launch(cmd, p_mark, c->tiles, 1, (CudaBuf *[]){c->list, c->counts, f->ws}, 3, &f->pc, sizeof f->pc);
    launch(cmd, p_slots, 1, 1, (CudaBuf *[]){f->ws}, 1, &f->pc, sizeof f->pc);
    launch(cmd, p_copy, f->cap < 64 ? f->cap : 64, 1, (CudaBuf *[]){f->ws, ks, vs, f->k, f->v}, 5, &f->pc, sizeof f->pc);
    launch(cmd, p_entries, c->tiles, 1, (CudaBuf *[]){c->list, c->counts, f->ws}, 3, &f->pc, sizeof f->pc);
}
static void attend_far(CudaCmd *cmd, const Chunk *c, const Far *f) {
    launch(cmd, p_far, KV_HEADS, c->tiles, (CudaBuf *[]){c->q, c->norm, c->turn, ks, vs, f->k, f->v, c->list, c->counts, c->sinks, c->out}, 11, &c->ap, sizeof c->ap);
}
static void relist(CudaCmd *cmd, const Chunk *c) {
    launch(cmd, p_list, c->tiles, 1, (CudaBuf *[]){c->mask, c->list, c->counts}, 3, &c->lp, sizeof c->lp);
}

static void check(unsigned base, unsigned T, unsigned n_top, unsigned pool, unsigned cap) {
    Chunk c = make_chunk(base, T, n_top, pool);
    uint16_t *want = allocate(c.out_bytes), *got = allocate(c.out_bytes);
    CudaCmd *cmd = begin();
    attend(cmd, &c, kd, vd);
    finish(cmd);
    get(c.out, 0, want, c.out_bytes);
    for (size_t i = 0; i < c.out_bytes / 2; i++) if ((want[i] & 0x7C00u) == 0x7C00u) fail("attention output not finite");
    memset(got, 0xFF, c.out_bytes);
    put(c.out, 0, got, c.out_bytes);
    cmd = begin();
    attend(cmd, &c, ks, vs);
    finish(cmd);
    get(c.out, 0, got, c.out_bytes);
    same_bytes("over the bus", want, got, c.out_bytes);
    Far f = make_far(cap);
    const int whole = c.distinct <= cap;
    // Twice: the first use must leave the marks clear for the second.
    for (unsigned round = 0; round < 2; round++) {
        memset(got, 0xFF, c.out_bytes);
        put(c.out, 0, got, c.out_bytes);
        cmd = begin();
        relist(cmd, &c);
        stage(cmd, &c, &f);
        finish(cmd);
        const size_t host = first_byte(), host_bytes = cache_bytes() - host;
        if (whole && round == 1 && host_bytes) {
            char *junk = allocate(host_bytes);
            memset(junk, 0x7F, host_bytes);
            put(ks, host, junk, host_bytes);
            put(vs, host, junk, host_bytes);
            free(junk);
        }
        cmd = begin();
        attend_far(cmd, &c, &f);
        finish(cmd);
        get(c.out, 0, got, c.out_bytes);
        if (whole && round == 1 && host_bytes) {
            put(ks, host, (char *)kh + host, host_bytes);
            put(vs, host, (char *)vh + host, host_bytes);
        }
        same_bytes("staged", want, got, c.out_bytes);
        unsigned *ws = allocate((3 * (size_t)f.pc.words + 2) * 4);
        get(f.ws, 0, ws, (3 * (size_t)f.pc.words + 2) * 4);
        for (unsigned w = 0; w < f.pc.words; w++) if (ws[w]) fail("marks left set");
        const unsigned *state = ws + 3 * (size_t)f.pc.words;
        if (state[1] != c.distinct || state[0] != (whole ? c.distinct : cap)) {
            fprintf(stderr, "distinct blocks %u, launches counted %u and copied %u\n", c.distinct, state[1], state[0]);
            fail("block count");
        }
        free(ws);
    }
    printf("PASS base=%u T=%u n_top=%u: %u entries past the split, %u distinct blocks, %u slots%s\n", base, T, n_top, c.listed, c.distinct, cap, whole ? ", system memory overwritten" : "");
    cases++;
    free_far(&f);
    free_chunk(&c);
    free(want); free(got);
}

static void timing(unsigned base, unsigned T, unsigned pool) {
    Chunk c = make_chunk(base, T, 512, pool);
    Far f = make_far(16384);
    double us[3] = {1e30, 1e30, 1e30};
    const unsigned n = 8;
    for (unsigned round = 0; round < 4; round++)
        for (unsigned way = 0; way < 3; way++) {
            CudaCmd *cmd = begin();
            relist(cmd, &c);
            finish(cmd);
            const double t0 = now_us();
            cmd = begin();
            for (unsigned i = 0; i < n; i++) {
                relist(cmd, &c); // the staging rewrites the lists
                if (way == 2) { stage(cmd, &c, &f); attend_far(cmd, &c, &f); }
                else attend(cmd, &c, way ? ks : kd, way ? vs : vd);
            }
            finish(cmd);
            const double t = (now_us() - t0) / n;
            if (t < us[way]) us[way] = t;
        }
    printf("  %7u tokens, chunk %4u, %6u of %6u entries' blocks distinct: %8.0f %8.0f %8.0f\n", base, T, c.distinct, c.listed, us[0], us[1], us[2]);
    free_far(&f);
    free_chunk(&c);
}

int main(void) {
    src = source();
    ctx = cuda_init(0);
    if (!ctx) fail("GPU init");
    p_list = pipeline("qwen4_qsa_tile_list_quarters");
    p_fused = pipeline("qwen4_qsa_attention_fused_q8kv");
    p_mark = pipeline("qwen4_qsa_far_mark");
    p_slots = pipeline("qwen4_qsa_far_slots");
    p_copy = pipeline("qwen4_qsa_far_copy");
    p_entries = pipeline("qwen4_qsa_far_entries");
    p_far = pipeline("qwen4_qsa_attention_far_q8kv");
    make_cache(393216, 65536);
    // Selections across the split, chunks that straddle it, and chunks whose
    // own blocks lie past it.
    check(200000, 2048, 512, 16000, 40000);
    check(200000, 2048, 512, 16000, 16384);
    check(200001, 2047, 512, 3000, 16384);
    check(65000, 2048, 512, 8000, 16384);
    check(65530, 37, 512, 4000, 16384);
    check(393216 - 2048, 2048, 512, 60000, 65535);
    check(393216 - 515, 515, 64, 9000, 1);
    check(393216 - 515, 515, 64, 9000, 100);
    check(30000, 2048, 512, 6000, 16384); // nothing past the split
    printf("PASS %u cases: a split cache gives a device cache's attention, byte for byte\n", cases);
    printf("\nmicroseconds per layer and chunk (lists included): device memory, split read over the bus, split staged\n");
    const unsigned pools[] = {4000, 12000, 40000};
    for (unsigned i = 0; i < 3; i++) timing(380000, 2048, pools[i]);
    return 0;
}
