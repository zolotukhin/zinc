// GPU test host only; no model is loaded.
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_expert_cache.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-expert-cache
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-expert-cache [passes]
// Qwen4's expert cache (kernels.cu expert_cache_*) over small experts: random
// decode steps, prompt chunks, fetches ahead of a layer (on the side stream,
// beside other launches), lends of slots, and half of the slots' memory going
// and coming back. After each, the device's tables must be those of the CPU
// model below, every translated route and tile must name the place of its
// expert, and that place must hold the expert's own bytes. A decode step of up to
// sixteen rows also translates an expert table into VRAM slots: as moe_router_topk
// writes it, or, for more than eight rows, as qwen4_many_rows.cu's router does. Half of
// these steps launch the plan and the copies early (expert_cache_plan_early): the table
// then has the experts that were in VRAM first, and the counts say what arrived.
#include "cuda_shim.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { LAYERS = 10, PER_LAYER = 200, EXPERTS = LAYERS * PER_LAYER, USED = 8, SLOTS = 1024, MAX_T = 700, NONE = -1 };
// The VRAM slots start on a page: from place BASE on.
enum { SLICE = 4096, WORDS = SLICE / 4, PAGE = 2 << 20, BASE = (EXPERTS * SLICE + PAGE - 1) / PAGE * PAGE / SLICE, HALF = SLOTS / 2, PLAN = 1 + 4 * 256, LIST = 4 + 4 * 256, GROUP = LIST + 256 };
typedef struct { unsigned first, prev, n_experts, n_used, T, tick, base, vram, tiles, grouped; } CachePush;
typedef struct { unsigned gate, up, down, base; } FetchPush;
typedef struct { CachePush c; unsigned before, target; } CacheWaitPush;
typedef struct { FetchPush f; unsigned target; } FetchWaitPush;

static CudaCtx *ctx;
static uint32_t rng = 0x65787074;
static uint32_t next(void) {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
}
static void fail(const char *what, int pass) {
    fprintf(stderr, "FAIL (pass %d): %s %s\n", pass, what, cuda_last_error() ? cuda_last_error() : "");
    exit(1);
}
static uint32_t word(unsigned k, unsigned e, unsigned i) { return (e * 2654435761u) ^ (i * 40503u) ^ (k << 30); }

// The CPU model.
static uint32_t slot[BASE + EXPERTS], owner[SLOTS], stamp[SLOTS];
static uint32_t *const away = slot + BASE; // what an expert was worth when it left its slot
static unsigned have = SLOTS; // slots with memory: all, or the first half
static uint32_t worth(uint32_t w, uint32_t t) { // expert_worth: another use at token t
    const uint32_t later = w > t ? w : t, apart = w > t ? w - t : t - w;
    return later + (apart < 640 ? (640 - apart) / 4 : 0);
}
static void leave(uint32_t v) {
    if (owner[v] == (uint32_t)NONE) return;
    slot[owner[v]] = owner[v];
    away[owner[v]] = stamp[v];
}
static void move(uint32_t v, uint32_t e, uint32_t at, int used) {
    leave(v);
    slot[e] = BASE + v;
    owner[v] = e;
    stamp[v] = used ? worth(away[e], at) : away[e];
}
typedef struct { uint64_t key; uint32_t e; } Pick;
static int by_key(const void *a, const void *b) {
    const uint64_t x = ((const Pick *)a)->key, y = ((const Pick *)b)->key;
    return x < y ? -1 : x > y;
}

// A few routes: the slot worth the least of each thread's share, then the least of those.
static void model_few(const uint32_t *ids, unsigned P, uint32_t tick) {
    uint32_t miss[128], hit[SLOTS] = {0};
    unsigned m = 0, n = 0;
    for (unsigned i = 0; i < P; ++i) {
        if (slot[ids[i]] >= BASE) {
            const uint32_t v = slot[ids[i]] - BASE;
            if (!hit[v]) stamp[v] = worth(stamp[v], tick);
            hit[v] = 1;
            continue;
        }
        unsigned j = 0;
        while (j < m && miss[j] != ids[i]) ++j;
        if (j == m) miss[m++] = ids[i];
    }
    Pick old[256];
    for (unsigned t = 0; t < 256; ++t) {
        Pick best = {UINT64_MAX, 0};
        for (unsigned s = t; s < have; s += 256)
            if (!hit[s] && (((uint64_t)stamp[s] << 32) | s) < best.key) best = (Pick){((uint64_t)stamp[s] << 32) | s, s};
        if (best.key != UINT64_MAX) old[n++] = best;
    }
    qsort(old, n, sizeof *old, by_key);
    for (unsigned r = 0; r < m && r < n; ++r) move(old[r].e, miss[r], tick, 1);
}

// A chunk's routes, or with T = 0 a whole layer ahead of them.
static void model_chunk(const uint32_t *ids, unsigned T, unsigned L, unsigned done, uint32_t tick) {
    uint32_t last[PER_LAYER] = {0};
    for (unsigned i = 0; i < T * USED; ++i)
        if (last[ids[i] - L * PER_LAYER] < i / USED + 1) last[ids[i] - L * PER_LAYER] = i / USED + 1;
    Pick in[PER_LAYER], out[2 * PER_LAYER];
    unsigned m = 0, n = 0;
    for (unsigned e = 0; e < PER_LAYER; ++e) {
        const uint32_t x = L * PER_LAYER + e, s = slot[x];
        if (s >= BASE && last[e]) stamp[s - BASE] = worth(stamp[s - BASE], tick + last[e] - 1);
        if (s < BASE && (T == 0 || last[e])) in[m++] = (Pick){((uint64_t)(T ? ~last[e] : e) << 32) | e, x};
        if (s >= BASE && T && !last[e]) out[n++] = (Pick){(1ull << 63) | ((uint64_t)stamp[s - BASE] << 16) | e, x};
        const uint32_t p = slot[done * PER_LAYER + e];
        if (p >= BASE) out[n++] = (Pick){((uint64_t)stamp[p - BASE] << 16) | e, done * PER_LAYER + e};
    }
    qsort(in, m, sizeof *in, by_key);
    qsort(out, n, sizeof *out, by_key);
    for (unsigned r = 0; r < m && r < n; ++r) move(slot[out[r].e] - BASE, in[r].e, tick + last[in[r].e - L * PER_LAYER] - 1, T > 0);
}

int main(int argc, char **argv) {
    const int passes = argc > 1 ? atoi(argv[1]) : 400;
    ctx = cuda_init(0);
    if (!ctx) fail("device", 0);
    FILE *f = fopen("src/shaders/cuda/kernels.cu", "rb");
    if (!f) fail("run from the repository root", 0);
    fseek(f, 0, SEEK_END);
    const long size = ftell(f);
    rewind(f);
    char *src = calloc(1, (size_t)size + 1);
    if (!src || fread(src, 1, (size_t)size, f) != (size_t)size) fail("kernels.cu", 0);
    fclose(f);
    CudaPipe *few = cuda_create_pipeline(ctx, src, "expert_cache_plan", NULL, 0), *chunk = cuda_create_pipeline(ctx, src, "expert_cache_plan_batch", NULL, 0),
             *lend = cuda_create_pipeline(ctx, src, "expert_cache_lend", NULL, 0), *fetch = cuda_create_pipeline(ctx, src, "expert_cache_fetch", NULL, 0),
             *few_early = cuda_create_pipeline(ctx, src, "expert_cache_plan_early", NULL, 0), *fetch_early = cuda_create_pipeline(ctx, src, "expert_cache_fetch_early", NULL, 0);
    if (!few || !chunk || !lend || !fetch || !few_early || !fetch_early) fail("kernels", 0);

    CudaBuf *pool[3], *vram[3];
    for (unsigned k = 0; k < 3; ++k) {
        void *host;
        pool[k] = rocm_reserve_buffer(ctx, (BASE + SLOTS) * SLICE);
        if (!pool[k] || !rocm_map_pages(ctx, pool[k], 0, BASE * SLICE, &host)) fail("host pages", 0);
        if (!rocm_map_pages(ctx, pool[k], BASE * SLICE, HALF * SLICE, NULL) || !rocm_map_pages(ctx, pool[k], (BASE + HALF) * SLICE, HALF * SLICE, NULL)) fail("device pages", 0);
        if (rocm_map_pages(ctx, pool[k], (BASE + SLOTS) * SLICE, PAGE, NULL)) fail("pages mapped past the end", 0);
        vram[k] = cuda_alias_buffer(pool[k], BASE * SLICE, SLOTS * SLICE);
        for (unsigned e = 0; e < EXPERTS; ++e)
            for (unsigned i = 0; i < WORDS; ++i) ((uint32_t *)host)[(size_t)e * WORDS + i] = word(k, e, i);
    }
    CudaBuf *d_slot = cuda_create_buffer(ctx, sizeof slot), *d_owner = cuda_create_buffer(ctx, sizeof owner), *d_stamp = cuda_create_buffer(ctx, sizeof stamp),
            *plan = cuda_create_buffer(ctx, PLAN * 4), *ahead = cuda_create_buffer(ctx, PLAN * 4), *routing = cuda_create_buffer(ctx, MAX_T * 2 * USED * 4),
            *tile = cuda_create_buffer(ctx, 1024 * 4), *group = cuda_create_buffer(ctx, GROUP * 4), *chain = cuda_create_buffer(ctx, 64 * 4);
    if (!d_slot || !d_owner || !d_stamp || !plan || !ahead || !routing || !tile || !group || !chain) fail("buffers", 0);
    for (unsigned e = 0; e < EXPERTS; ++e) slot[e] = e;
    memset(owner, 0xff, sizeof owner);
    cuda_upload(ctx, d_slot, slot, sizeof slot);
    cuda_upload(ctx, d_owner, owner, sizeof owner);
    cuda_upload(ctx, d_stamp, stamp, sizeof stamp);
    // The counts, of which chained[0] is the plans', and the last plan's. It wraps on the way.
    uint32_t chained[64] = {0u - 400u}, planned = chained[0];
    cuda_upload(ctx, chain, chained, sizeof chained);

    static uint32_t table[MAX_T * 2 * USED], got[MAX_T * 2 * USED], ids[MAX_T * USED], tiles[1024], got_tiles[1024], t_slot[BASE + EXPERTS], t_owner[SLOTS], t_stamp[SLOTS];
    uint32_t *bytes = malloc(SLOTS * SLICE);
    const uint32_t one[3] = {1, 1, 1}, many[3] = {5, 1, 1}, block[3] = {256, 1, 1}, copiers[3] = {512, 1, 1};
    const FetchPush fp = {SLICE, SLICE, SLICE, BASE};
    uint32_t tick = 1;
    unsigned counts[6] = {0}, L = 0;
    for (int pass = 0; pass < passes; ++pass) {
        // 0 a decode step, 1 a chunk, 2 a fetch ahead, 3 a lend, 4 memory for half of the slots.
        const unsigned kind = pass < 16 ? 1 : next() % 8 == 0 ? 3 + next() % 2 : next() % 3;
        ++counts[kind];
        const unsigned done = L;
        L = (L + 1) % LAYERS;
        const unsigned T = kind == 0 ? 1 + next() % 16 : kind == 1 ? 9 + next() % (MAX_T - 8) : 0;
        // Few distinct experts in some passes, most of the layer in others.
        const unsigned spread = 1 + next() % PER_LAYER, n_tiles = kind == 1 ? next() % 1024 : 0;
        for (unsigned t = 0; t < T; ++t)
            for (unsigned u = 0; u < USED; ++u) {
                const unsigned e = (next() % spread + 37 * L) % PER_LAYER;
                ids[t * USED + u] = L * PER_LAYER + e;
                table[t * 2 * USED + u] = e;
                table[(t * 2 + 1) * USED + u] = next();
            }
        for (unsigned i = 0; i < n_tiles; ++i) tiles[i] = next() % 5 == 0 ? 0xFFFFFFFFu : table[next() % T * 2 * USED + next() % USED];
        if (T) cuda_upload(ctx, routing, table, T * 2 * USED * 4);
        if (n_tiles) cuda_upload(ctx, tile, tiles, n_tiles * 4);
        const int back = kind == 4 && have < SLOTS;
        if (back) {
            for (unsigned k = 0; k < 3; ++k)
                if (!rocm_map_pages(ctx, pool[k], (BASE + HALF) * SLICE, HALF * SLICE, NULL)) fail("device pages", pass);
            have = SLOTS;
        }
        CachePush pc = {L * PER_LAYER, done * PER_LAYER, PER_LAYER, USED, T, tick, BASE, have, n_tiles, kind != 0 || next() % 4 == 0 ? 0 : T <= 8 ? 1 : LIST};
        // group[0] distinct experts, then for each, by id: it, its count of routes, and those as bytes.
        // Or, past eight rows, the place of its first route in a list of id | route << 16; an
        // expert's routes come in any order there, here from the last to the first.
        static uint32_t groups[GROUP], got_groups[GROUP];
        if (kind == 0) {
            memset(groups, 0, sizeof groups);
            unsigned listed = 0;
            for (unsigned e = 0; e < PER_LAYER; ++e) {
                uint32_t *g = groups + 4 + 4 * groups[0];
                if (T > 8) g[2] = listed;
                for (unsigned i = 0; T <= 8 && i < T * USED; ++i)
                    if (ids[i] == L * PER_LAYER + e && g[1] < 8) g[2 + g[1] / 4] |= i << 8 * (g[1] % 4), g[0] = e, ++g[1];
                for (unsigned i = T * USED; T > 8 && i-- > 0;)
                    if (ids[i] == L * PER_LAYER + e) groups[LIST + listed++] = e | i << 16, g[0] = e, ++g[1];
                if (g[1] == 0) g[2] = 0;
                groups[0] += g[1] != 0;
            }
            cuda_upload(ctx, group, groups, sizeof groups);
        }
        const int early = pc.grouped != 0 && next() % 2 == 0;
        counts[5] += early;
        uint32_t by_id[128], late = 0; // the table's experts, and how many of them come
        CudaCmd *cmd = cuda_begin_command(ctx);
        if (back) {
        } else if (kind >= 3) {
            pc.first = kind == 4 ? HALF : have - next() % 200;
            cuda_dispatch(cmd, lend, one, block, (CudaBuf *[]){d_slot, d_owner, d_stamp}, 3, &pc, sizeof pc, 0);
            for (unsigned s = pc.first; s < have; ++s) {
                leave(s);
                owner[s] = (uint32_t)NONE;
                stamp[s] = 0;
            }
        } else if (early) {
            // Entry by entry and pair by pair: those in VRAM, then the others.
            static uint32_t moved[GROUP];
            memcpy(moved, groups, sizeof moved);
            uint32_t place[PER_LAYER] = {0}, stay = 0, at = 0, pairs = 0;
            for (unsigned i = 0; i < groups[0]; ++i) by_id[i] = L * PER_LAYER + groups[4 + 4 * i], stay += slot[by_id[i]] >= BASE;
            for (unsigned later = 0; later < 2; ++later)
                for (unsigned i = 0; i < groups[0]; ++i) {
                    if ((slot[by_id[i]] < BASE) != (int)later) continue;
                    uint32_t *g = moved + 4 + 4 * at++;
                    memcpy(g, groups + 4 + 4 * i, 16);
                    if (later) place[g[0]] = ++late;
                    if (T <= 8) continue;
                    memcpy(moved + LIST + pairs, groups + LIST + g[2], g[1] * 4);
                    for (unsigned k = 0; k < g[1]; ++k) moved[LIST + pairs + k] |= place[g[0]] << 24;
                    g[2] = pairs;
                    pairs += g[1];
                }
            memcpy(groups, moved, sizeof moved);
            groups[2] = stay; // and groups[1] stays 0, where a router counts
            const CacheWaitPush wp = {pc, planned, chained[0]};
            rocm_dispatch_unordered(cmd, few_early, one, block, (CudaBuf *[]){routing, d_slot, d_owner, d_stamp, plan, group, chain}, 7, &wp, sizeof wp, 0);
            planned = ++chained[0];
            const FetchWaitPush fw = {fp, planned};
            rocm_dispatch_unordered(cmd, fetch_early, many, copiers, (CudaBuf *[]){pool[0], pool[1], pool[2], plan, chain}, 5, &fw, sizeof fw, 0);
            chained[0] += many[0];
            model_few(by_id, groups[0], tick);
        } else if (kind == 0) {
            cuda_dispatch(cmd, few, one, block, (CudaBuf *[]){routing, d_slot, d_owner, d_stamp, plan, group}, 6, &pc, sizeof pc, 0);
            cuda_dispatch(cmd, fetch, many, copiers, (CudaBuf *[]){pool[0], pool[1], pool[2], plan}, 4, &fp, sizeof fp, 0);
            model_few(ids, T * USED, tick);
        } else {
            CudaBuf *to = kind == 1 ? plan : ahead;
            cuda_dispatch(cmd, chunk, one, block, (CudaBuf *[]){routing, tile, d_slot, d_owner, d_stamp, to}, 6, &pc, sizeof pc, 0);
            CudaBuf *args[] = {pool[0], pool[1], pool[2], to};
            if (kind == 1) cuda_dispatch(cmd, fetch, many, copiers, args, 4, &fp, sizeof fp, 0);
            else {
                rocm_dispatch_beside(cmd, fetch, many, copiers, args, 4, &fp, sizeof fp, 0);
                rocm_join_beside(cmd);
            }
            model_chunk(ids, T, L, done, tick);
        }
        tick += T;
        if (!rocm_commit_and_wait_checked(cmd)) fail("launch", pass);
        if (kind == 4 && !back) {
            for (unsigned k = 0; k < 3; ++k) rocm_unmap_pages(ctx, pool[k], (BASE + HALF) * SLICE, SIZE_MAX);
            have = HALF;
        }

        cuda_download(ctx, d_slot, t_slot, sizeof slot);
        cuda_download(ctx, d_owner, t_owner, sizeof owner);
        cuda_download(ctx, d_stamp, t_stamp, sizeof stamp);
        if (memcmp(slot, t_slot, sizeof slot)) fail("slot table", pass);
        if (memcmp(owner, t_owner, sizeof owner)) fail("owner table", pass);
        if (memcmp(stamp, t_stamp, sizeof stamp)) fail("stamps", pass);
        if (T) {
            cuda_download(ctx, routing, got, T * 2 * USED * 4);
            for (unsigned t = 0; t < T; ++t)
                for (unsigned u = 0; u < USED; ++u) {
                    if (got[t * 2 * USED + u] != slot[ids[t * USED + u]]) fail("route", pass);
                    if (got[(t * 2 + 1) * USED + u] != table[(t * 2 + 1) * USED + u]) fail("routing weight changed", pass);
                }
        }
        if (kind == 0) {
            for (unsigned i = 0; pc.grouped && i < groups[0]; ++i) groups[4 + 4 * i] = slot[L * PER_LAYER + groups[4 + 4 * i]] - BASE;
            for (unsigned i = 0; pc.grouped == LIST && i < T * USED; ++i) {
                uint32_t *g = groups + LIST + i;
                *g = (*g & 0xffff0000u) | (slot[L * PER_LAYER + (*g & 0xffffu)] - BASE);
            }
            if (early) {
                uint32_t listed[PLAN];
                cuda_download(ctx, plan, listed, sizeof listed);
                if (listed[0] != late) fail("copies planned", pass);
                for (unsigned r = 0; r < late; ++r)
                    if (listed[1 + 2 * 256 + r] != many[0] || listed[1 + 3 * 256 + r] != many[0]) fail("arrivals", pass);
                uint32_t now[64];
                cuda_download(ctx, chain, now, sizeof now);
                if (memcmp(now, chained, sizeof now)) fail("counts", pass);
            }
            cuda_download(ctx, group, got_groups, sizeof groups);
            if (memcmp(groups, got_groups, sizeof groups)) fail("expert table", pass);
        }
        if (n_tiles) {
            cuda_download(ctx, tile, got_tiles, n_tiles * 4);
            for (unsigned i = 0; i < n_tiles; ++i)
                if (got_tiles[i] != (tiles[i] == 0xFFFFFFFFu ? tiles[i] : slot[L * PER_LAYER + tiles[i]])) fail("tile", pass);
        }
        const unsigned k = (unsigned)pass % 3;
        cuda_download(ctx, vram[k], bytes, have * SLICE);
        for (unsigned s = 0; s < have; ++s)
            for (unsigned i = 0; owner[s] != (uint32_t)NONE && i < WORDS; ++i)
                if (bytes[(size_t)s * WORDS + i] != word(k, owner[s], i)) fail("a slot does not hold its expert", pass);
    }
    printf("PASS: %d passes (%u decode, %u of them early, %u chunk, %u ahead, %u lend, %u memory)\n", passes, counts[0], counts[5], counts[1], counts[2], counts[3], counts[4]);
    for (unsigned k = 0; k < 3; ++k) {
        cuda_free_buffer(vram[k]);
        cuda_free_buffer(pool[k]);
    }
    cuda_destroy(ctx);
    return 0;
}
