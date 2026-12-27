// Muse Glimmer 1.5 on RDNA4 (gfx12, wave32): its 4-bit weights times 8-bit activations with the integer matrix instruction.
//
// A pass takes any number of rows (a row is one token of one text at its position) and gives each row the same bits
// whatever rows go with it: every float sum runs over one row's values in an order its position fixes, and the products
// of codes add up as whole numbers.
//
// Layouts (a "lane" is a thread of a 32-lane wave; h = lane / 16, j = lane % 16; a "tile" is 16 rows)
//   weights      panels of 16 matrix rows. A panel is, for each two groups of 256 columns, 128 bytes of scales and
//                2 x 2,048 bytes of codes. All matrices have an even number of groups.
//                scales: lane l, 4 bytes: matrix row 8h + j % 8, group j / 8: (F16 scale, F16 -zero point).
//                codes:  64 columns c, lane l, 16 bytes: word s has columns 16 s + 8 h + 0..7 of row j, 0..3 in the low
//                nibbles and 4..7 in the high ones. A weight is scale x (code - zero point).
//   inputs       [group][tile] 4,096 bytes: int8 values 16 a + b as a plane of all a (signed) and one of all b, 2,048 bytes
//                each, with a row's nibbles where the weights have a matrix row's.
//   input scales [group][tile] 256 bytes: row j, 16 bytes: scale x the group's sum, the same again, scale x 2^-46, again.
//   queries      [row][K/V head] 4,096 bytes: 32 dimensions p, lane l, 16 int8: query j, dimensions 32 p + 8 h + 0..7, then
//                32 p + 16 + 8 h + 0..7. From 2,048 on: the queries' scales, F32.
//   keys/values  [K/V head][16 positions] 4,096 bytes: keys as the queries, j a position; then values: 32 dimensions p, lane l,
//                16 bytes: dimension 32 p + j of positions 8 h + 0..7, then dimension 32 p + 16 + j, each int8 + 128.
//   row scales   [K/V head][16 positions] 64 bytes: the scale of each position's key, then of its value, F16.
#if defined(ZINC_ROCM) && !defined(ZINC_INTEL)
#include <hip/hip_runtime.h>
#pragma clang fp contract(off)

namespace glimmer {

typedef unsigned char u8;
typedef int I8x8 __attribute__((__vector_size__(8)));   // eight int8
typedef int I32x8 __attribute__((__vector_size__(32))); // eight int32
typedef _Float16 F16x8 __attribute__((ext_vector_type(8)));
typedef float F32x8 __attribute__((ext_vector_type(8)));

constexpr unsigned kWidth = 6656, kInner = 19968, kHeads = 32, kHead = 128, kAttn = kHeads * kHead;
constexpr unsigned kBlock = 4096u, kValues = 2048u; // bytes of 16 positions of a K/V head, and where the values begin
constexpr unsigned kScales = 64u, kOwn = kBlock + kScales; // of their scales; of a block that has its scales behind it
constexpr float kLog2E = 1.4426950408889634f;

__device__ __forceinline__ float half_to_float(unsigned v) { return (float)__builtin_bit_cast(_Float16, (unsigned short)v); }
// A float's F16 bits. The empty asm keeps the compiler from rounding a product and this conversion in one step.
__device__ __forceinline__ unsigned float_to_half(float v) {
    asm volatile("" : "+v"(v));
    return __builtin_bit_cast(unsigned short, (_Float16)v);
}
__device__ __forceinline__ unsigned halves(float a, float b) { return float_to_half(a) | float_to_half(b) << 16; }
__device__ __forceinline__ uint4 load4(const void* p) { return *(const uint4*)p; }
__device__ __forceinline__ float exp2_fast(float v) { return __builtin_amdgcn_exp2f(v); }
__device__ __forceinline__ float sigmoid(float v) { return __builtin_amdgcn_rcpf(__fadd_rn(1.0f, exp2_fast(v * -kLog2E))); }

// Lane `sel` of each half of the wave, for the whole half; `sel` is the same in every lane.
__device__ __forceinline__ unsigned pick(unsigned v, unsigned sel) {
    return __builtin_amdgcn_permlane16(0u, v, sel * 0x11111111u, sel * 0x11111111u, true, false);
}
__device__ __forceinline__ float pick(float v, unsigned sel) { return __uint_as_float(pick(__float_as_uint(v), sel)); }
// The lane 16 away.
__device__ __forceinline__ unsigned across(unsigned v) { return __builtin_amdgcn_permlanex16(0u, v, 0x76543210u, 0xfedcba98u, true, false); }
__device__ __forceinline__ float across(float v) { return __uint_as_float(across(__float_as_uint(v))); }
// The lane X away within the half: X = 8, 4, 2 or 1.
template <unsigned X> __device__ __forceinline__ unsigned near(unsigned v) {
    constexpr unsigned lo = X == 8 ? 0xfedcba98u : X == 4 ? 0x32107654u : X == 2 ? 0x54761032u : 0x67452301u;
    constexpr unsigned hi = X == 8 ? 0x76543210u : X == 4 ? 0xba98fedcu : X == 2 ? 0xdcfe98bau : 0xefcdab89u;
    return __builtin_amdgcn_permlane16(0u, v, lo, hi, true, false);
}
template <unsigned X> __device__ __forceinline__ float near(float v) { return __uint_as_float(near<X>(__float_as_uint(v))); }
__device__ __forceinline__ float half_sum(float v) { v += near<8>(v); v += near<4>(v); v += near<2>(v); return v + near<1>(v); }
__device__ __forceinline__ float wave_sum(float v) { v = half_sum(v); return v + across(v); }
__device__ __forceinline__ int half_sum(int v) {
    v += (int)near<8>((unsigned)v); v += (int)near<4>((unsigned)v); v += (int)near<2>((unsigned)v);
    return v + (int)near<1>((unsigned)v);
}
__device__ __forceinline__ float half_max(float v) {
    v = fmaxf(v, near<8>(v)); v = fmaxf(v, near<4>(v)); v = fmaxf(v, near<2>(v));
    return fmaxf(v, near<1>(v));
}

// One row of a pass. A row may continue rows of its own pass (its path) instead of the cache: rows of a tree of drafts.
struct Row {
    unsigned pos;        // the token's position
    unsigned slot;       // the text's place in the caches
    unsigned tail;       // the first block of 16 positions the path reaches into; ~0: the path is all in the cache
    unsigned kept;       // positions of block `tail` that come from the cache
    unsigned below[2];   // the pass's rows whose paths this row is on, itself among them
    unsigned spans[2];   // key spans that end at this row, for a sliding and for a global layer
};

// ---- a pass as a chain of launches --------------------------------------------------------------------------------------

__device__ __forceinline__ unsigned uniform(unsigned v) { return (unsigned)__builtin_amdgcn_readfirstlane((int)v); }

__device__ __forceinline__ unsigned long long uniform64(unsigned long long v) { return (unsigned long long)uniform((unsigned)(v >> 32)) << 32 | uniform((unsigned)v); }

// A pass is some 370 launches, each in need of what those before it made. Launched in order, each would begin 2.5 us after
// the last one's end. So launches do not wait for each other; their blocks do, in here, until `after` blocks have counted
// themselves done in chain[0]. A queue places the blocks of its launches in order, so blocks only wait for blocks that
// run. chain[2] is set if a wait gives up, which `best_token` reports.
// While the blocks wait and the launches before them read no matrix, the memory is idle: once `from` blocks are done, the
// first `askers` blocks ask for `pieces` x 4 KB each of what a matrix product is about to read, from page `page` of
// `ahead` on, one piece every `pace` clocks. The product then finds that in the last-level cache.
// launch_chain.zig works all of that out.
struct Turn { unsigned after, from, page, pieces, askers, pace; };
template <typename P> struct Chained { P push; Turn turn; };

__device__ __forceinline__ unsigned shader_clock() {
    unsigned c;
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_SHADER_CYCLES_LO)" : "=s"(c));
    return c;
}
__device__ __forceinline__ void take_turn(unsigned* chain, const u8* ahead, const Turn& turn) {
    if (uniform(threadIdx.x) == 0u) { // a branch for a whole wave: past any other the compiler puts what it knows of the arguments into vector registers
        const unsigned block = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z), pieces = block < turn.askers ? turn.pieces : 0u;
        if (pieces != 0u) asm volatile("s_setreg_imm32_b32 hwreg(HW_REG_MODE, 24, 1), 1"); // or s_prefetch_data does nothing
        unsigned asked = 0u, since = 0u, polls = 0u;
        for (;;) {
            const unsigned done = uniform(__hip_atomic_load(chain, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
            if ((int)(done - turn.after) >= 0) break;
            const unsigned clock = shader_clock();
            if ((int)(done - turn.from) < 0) since = clock;
            else if (asked < pieces && clock - since >= asked * turn.pace) {
                asm volatile("s_wait_alu depctr_sa_sdst(0)\n\ts_prefetch_data %0, 0, null, 31" : :
                             "s"(uniform64((unsigned long long)ahead + (unsigned long long)(turn.page + asked * turn.askers + block) * 4096ull)));
                ++asked;
                continue;
            }
            __builtin_amdgcn_s_sleep(1);
            if (++polls == 1u << 22) {
                atomicOr(chain + 2, 1u);
                break;
            }
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    __syncthreads();
}
// The same within a launch, for what other blocks of it do: go on when `count` has come to `to`.
__device__ __forceinline__ void wait_for(const unsigned* count, unsigned to, unsigned* chain) {
    if (uniform(threadIdx.x) == 0u) {
        for (unsigned polls = 0u; (int)(uniform(__hip_atomic_load(count, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) - to) < 0;) {
            __builtin_amdgcn_s_sleep(1);
            if (++polls == 1u << 22) {
                atomicOr(chain + 2, 1u);
                break;
            }
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    __syncthreads();
}
// The end of a block, after everything it writes.
__device__ __forceinline__ void count_done(unsigned* chain) {
    __syncthreads();
    if (threadIdx.x == 0u) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        atomicAdd(chain, 1u);
    }
}
// Memory that an earlier launch of the chain writes. The compiler takes what is behind a kernel argument that this kernel
// only reads for the same all along, and could read it before the wait.
template <typename V> __device__ __forceinline__ V* fresh(V* p) {
    unsigned long long u = (unsigned long long)p;
    asm volatile("" : "+s"(u));
    return (V*)(__attribute__((address_space(1))) V*)u;
}

// ---- the product ---------------------------------------------------------------------------------------------------

__device__ __forceinline__ unsigned panel_bytes(unsigned groups) { return groups / 2u * 4224u; }
__device__ __forceinline__ unsigned group_offset(unsigned g) { return g / 2u * 4224u + 128u + (g & 1u) * 2048u; }

// Where a product begins and ends: groups from..to of `panel`, which has `all` of them. Both are even.
struct Stretch { unsigned all, from, to; };

// F += rows 8h + i of `panel` times rows j of tiles first..first + TILES - 1. The weights stream once from memory, a group
// ahead; the inputs go through shared memory in two alternating groups. Integer products of a group are exact.
template <unsigned TILES>
__device__ __forceinline__ void add_product(const u8* __restrict__ w, const u8* __restrict__ x, const u8* __restrict__ xs, Stretch along,
                                            unsigned tiles, unsigned first, unsigned panel, unsigned (*stage)[TILES][1024], float (&F)[TILES][8]) {
    const unsigned tid = threadIdx.x, lane = tid & 31u, j = lane & 15u, groups = along.to - along.from;
    const u8* wp = w + (size_t)panel * panel_bytes(along.all) + panel_bytes(along.from);
    const u8* xp = x + ((size_t)along.from * tiles + first) * 4096u + tid * 16u;
    const u8* sp = xs + ((size_t)along.from * tiles + first) * 256u + j * 16u + 4u;
    I32x8 H[TILES], L[TILES];
    uint4 nx[TILES], W[4];
    float2 S[TILES], nS[TILES];
    for (unsigned t = 0; t < TILES; ++t) H[t] = L[t] = I32x8{};
    for (unsigned t = 0; t < TILES; ++t) nx[t] = load4(xp + t * 4096u);
    unsigned scales = 0u, next_scales = *(const unsigned*)(wp + lane * 4u);
    for (unsigned t = 0; t < TILES; ++t) nS[t] = *(const float2*)(sp + t * 256u);
    for (unsigned c = 0; c < 4; ++c) W[c] = load4(wp + 128u + c * 512u + lane * 16u);
    for (unsigned t = 0; t < TILES; ++t) *(uint4*)&stage[0][t][tid * 4u] = nx[t];
    if (groups > 1u) for (unsigned t = 0; t < TILES; ++t) nx[t] = load4(xp + ((size_t)tiles + t) * 4096u);
    #pragma nounroll
    for (unsigned g = 0; g < groups; ++g) {
        if ((g & 1u) == 0u) {
            scales = next_scales;
            if (g + 2u < groups) next_scales = *(const unsigned*)(wp + (g / 2u + 1u) * 4224u + lane * 4u);
        }
        for (unsigned t = 0; t < TILES; ++t) {
            S[t] = nS[t];
            if (g + 1u < groups) nS[t] = *(const float2*)(sp + ((size_t)(g + 1u) * tiles + t) * 256u);
        }
        __syncthreads();
        if (g + 1u < groups) {
            for (unsigned t = 0; t < TILES; ++t) *(uint4*)&stage[(g + 1u) & 1u][t][tid * 4u] = nx[t];
            if (g + 2u < groups) for (unsigned t = 0; t < TILES; ++t) nx[t] = load4(xp + ((size_t)(g + 2u) * tiles + t) * 4096u);
        }
        const unsigned next = group_offset(g + 1u);
        #pragma unroll
        for (unsigned c = 0; c < 4; ++c) {
            const uint4 ww = W[c];
            if (g + 1u < groups) W[c] = load4(wp + next + c * 512u + lane * 16u);
            const I8x8 w0 = {(int)ww.x, (int)ww.y}, w1 = {(int)ww.z, (int)ww.w};
            #pragma unroll
            for (unsigned t = 0; t < TILES; ++t) {
                const uint4 p = *(const uint4*)&stage[g & 1u][t][c * 128u + lane * 4u], q = *(const uint4*)&stage[g & 1u][t][512u + c * 128u + lane * 4u];
                H[t] = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(false, w0, true, I8x8{(int)p.x, (int)p.y}, H[t], false);
                L[t] = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(false, w0, false, I8x8{(int)q.x, (int)q.y}, L[t], false);
                H[t] = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(false, w1, true, I8x8{(int)p.z, (int)p.w}, H[t], false);
                L[t] = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(false, w1, false, I8x8{(int)q.z, (int)q.w}, L[t], false);
            }
        }
        float sx[TILES];
        for (unsigned t = 0; t < TILES; ++t) sx[t] = __fmul_rn(S[t].y, 0x1p46f);
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const unsigned pair = pick(scales, (g & 1u) * 8u + i);
            const float d = half_to_float(pair), z = half_to_float(pair >> 16);
            #pragma unroll
            for (unsigned t = 0; t < TILES; ++t)
                F[t][i] = __fmaf_rn(d, __fmaf_rn(z, S[t].x, __fmul_rn((float)(int)(((unsigned)H[t][i] << 4) + (unsigned)L[t][i]), sx[t])), F[t][i]);
        }
        for (unsigned t = 0; t < TILES; ++t) H[t] = L[t] = I32x8{};
    }
}

// Where a wave of the loops in glimmer_loops.cu begins to read, and how far on the next two groups lie. The shared memory
// starts at address `shared`: the threads' offsets have it in them, and the pointers they are added to have it taken off.
struct LoopPlace {
    unsigned lane16, thread16, token16, lane4, pairs;
    unsigned long long w, x0, x1, s0, s1, xstep, sstep;
};
__device__ __forceinline__ LoopPlace loop_place(const u8* w, const u8* x, const u8* xs, Stretch along, unsigned tiles, unsigned first, unsigned panel, const void* stage) {
    const unsigned tid = threadIdx.x, lane = tid & 31u, shared = (unsigned)(size_t)(const __attribute__((address_space(3))) char*)stage;
    LoopPlace a;
    a.lane16 = shared + lane * 16u;
    a.thread16 = shared + tid * 16u;
    a.token16 = (lane & 15u) * 16u;
    a.lane4 = shared + lane * 4u;
    a.pairs = (along.to - along.from) / 2u;
    a.w = (unsigned long long)w + (unsigned long long)uniform(panel) * panel_bytes(along.all) + panel_bytes(along.from) - shared;
    a.x0 = (unsigned long long)x + (along.from * tiles + first) * 4096ull - shared;
    a.x1 = a.x0 + tiles * 4096ull;
    a.s0 = (unsigned long long)xs + (along.from * tiles + first) * 256ull;
    a.s1 = a.s0 + tiles * 256ull;
    a.xstep = tiles * 8192ull;
    a.sstep = tiles * 512ull;
    return a;
}
// The constant gets a register the compiler leaves alone: it does not see that vector instructions read it in there, so it
// would not wait for them before it wrote to it.
#define GLIMMER_LOOP_OPERANDS(A) [n] "+&s"((A).pairs), [w0] "+&s"((A).w), [x0] "+&s"((A).x0), [x1] "+&s"((A).x1), [s0] "+&s"((A).s0), [s1] "+&s"((A).s1)
#define GLIMMER_LOOP_INPUTS(A) [xstep] "s"((A).xstep), [sstep] "s"((A).sstep), [c0] "{s100}"(0xe22f9830u)

#ifndef GLIMMER_PLAIN_LOOPS
template <>
__device__ __forceinline__ void add_product<4>(const u8* __restrict__ w, const u8* __restrict__ x, const u8* __restrict__ xs, Stretch along, unsigned tiles,
                                               unsigned first, unsigned panel, unsigned (*stage)[4][1024], float (&F)[4][8]) {
    LoopPlace a = loop_place(w, x, xs, along, tiles, first, panel, stage);
    F32x8 R[4];
    for (unsigned t = 0; t < 4; ++t) for (unsigned i = 0; i < 8; ++i) R[t][i] = F[t][i];
    asm volatile(GLIMMER_LOOP_1 : GLIMMER_LOOP_1_SUMS(R), GLIMMER_LOOP_OPERANDS(a) : GLIMMER_LOOP_INPUTS(a), GLIMMER_LOOP_1_LANES(a) : "memory", "scc", GLIMMER_LOOP_1_CLOBBERS);
    for (unsigned t = 0; t < 4; ++t) for (unsigned i = 0; i < 8; ++i) F[t][i] = R[t][i];
}
#endif

template <unsigned TILES>
__device__ __forceinline__ void product(const u8* __restrict__ w, const u8* __restrict__ x, const u8* __restrict__ xs, unsigned groups, unsigned tiles,
                                        unsigned first, unsigned panel, unsigned (*stage)[TILES][1024], float (&F)[TILES][8]) {
    for (unsigned t = 0; t < TILES; ++t) for (unsigned i = 0; i < 8; ++i) F[t][i] = 0.0f;
    add_product<TILES>(w, x, xs, {groups, 0u, groups}, tiles, first, panel, stage, F);
}

// The same for PANELS neighbouring panels a wave: F[panel][tile]. Two panels read a tile's inputs from shared memory once,
// which saves time and power, but leave half as many blocks to spread over the processors.
template <unsigned TILES, unsigned PANELS>
__device__ __forceinline__ void products(const u8* __restrict__ w, const u8* __restrict__ x, const u8* __restrict__ xs, unsigned groups, unsigned tiles,
                                         unsigned first, unsigned panel, unsigned (*stage)[TILES][1024], float (&F)[PANELS][TILES][8]) {
    if constexpr (PANELS == 1) product<TILES>(w, x, xs, groups, tiles, first, panel, stage, F[0]);
    else {
        static_assert(TILES == 4 && PANELS == 2);
        LoopPlace a = loop_place(w, x, xs, {groups, 0u, groups}, tiles, first, panel, stage);
        unsigned long long second = a.w + panel_bytes(groups);
        F32x8 R[2][4] = {};
        asm volatile(GLIMMER_LOOP_2 : GLIMMER_LOOP_2_SUMS(R), GLIMMER_LOOP_OPERANDS(a), [w1] "+&s"(second) : GLIMMER_LOOP_INPUTS(a), GLIMMER_LOOP_2_LANES(a) : "memory", "scc", GLIMMER_LOOP_2_CLOBBERS);
        for (unsigned p = 0; p < 2; ++p) for (unsigned t = 0; t < 4; ++t) for (unsigned i = 0; i < 8; ++i) F[p][t][i] = R[p][t][i];
    }
}

// Quantize 256 values of one row and store them as a product's input. The 16 lanes of a half wave hold 16 values each:
// lane j columns 64 (j / 4) + 32 (j / 2 % 2) + 8 (j % 2) + 0..7 and + 16..23.
__device__ __forceinline__ void put_group(const float (&v)[16], u8* __restrict__ x, u8* __restrict__ xs, unsigned g, unsigned tiles, unsigned row) {
    const unsigned j = threadIdx.x & 15u, tile = row / 16u, r = row % 16u;
    float top = 0.0f;
    for (unsigned i = 0; i < 16; ++i) top = fmaxf(top, fabsf(v[i]));
    top = half_max(top);
    const float inverse = top > 0.0f ? 127.0f * __builtin_amdgcn_rcpf(top) : 0.0f, scale = top * (1.0f / 127.0f);
    unsigned word[4];
    int sum = 0;
    #pragma unroll
    for (unsigned k = 0; k < 4; ++k) {
        unsigned b[4];
        // Adding 1.5 x 2^23 rounds to a whole number and leaves it in the low byte.
        for (unsigned i = 0; i < 4; ++i) b[i] = __float_as_uint(__fmaf_rn(v[k * 4u + i], inverse, 12582912.0f));
        const unsigned packed = (b[0] & 255u) | (b[1] & 255u) << 8 | (b[2] & 255u) << 16 | b[3] << 24;
        sum = __builtin_amdgcn_sudot4(true, (int)packed, true, 0x01010101, sum, false);
        word[k] = packed;
    }
    sum = half_sum(sum);
    u8* to = x + ((size_t)g * tiles + tile) * 4096u + (j >> 2) * 512u + ((j & 1u) * 16u + r) * 16u + (j >> 1 & 1u) * 8u;
    constexpr unsigned kLow = 0x0f0f0f0fu;
    *(uint2*)to = make_uint2((word[0] >> 4 & kLow) | (word[1] & ~kLow), (word[2] >> 4 & kLow) | (word[3] & ~kLow));
    *(uint2*)(to + 2048u) = make_uint2((word[0] & kLow) | (word[1] << 4 & ~kLow), (word[2] & kLow) | (word[3] << 4 & ~kLow));
    if (j == 0u) {
        const float whole = __fmul_rn(scale, (float)sum), small = __fmul_rn(scale, 0x1p-46f);
        *(float4*)(xs + ((size_t)g * tiles + tile) * 256u + r * 16u) = make_float4(whole, whole, small, small);
    }
}
// The first of the 16 columns lane j of a half wave holds within a group; the others follow it and start 16 after it.
__device__ __forceinline__ unsigned group_column(unsigned j) { return (j >> 2) * 64u + (j >> 1 & 1u) * 32u + (j & 1u) * 8u; }
__device__ __forceinline__ void load_group(const float* p, float (&v)[16]) { // p: the lane's first column
    for (unsigned k = 0; k < 4; ++k) {
        const float4 f = *(const float4*)(p + (k & 1u) * 4u + (k >> 1) * 16u);
        v[k * 4u] = f.x; v[k * 4u + 1u] = f.y; v[k * 4u + 2u] = f.z; v[k * 4u + 3u] = f.w;
    }
}
__device__ __forceinline__ void store_group(float* p, const float (&v)[16]) {
    for (unsigned k = 0; k < 4; ++k) *(float4*)(p + (k & 1u) * 4u + (k >> 1) * 16u) = make_float4(v[k * 4u], v[k * 4u + 1u], v[k * 4u + 2u], v[k * 4u + 3u]);
}

// Plain rows: y[row][matrix row].
template <unsigned TILES>
__device__ __forceinline__ void put_plain(const float (&F)[TILES][8], float* y, unsigned stride, unsigned panel, unsigned first, unsigned rows) {
    const unsigned lane = threadIdx.x & 31u;
    #pragma unroll
    for (unsigned t = 0; t < TILES; ++t) {
        const unsigned row = (first + t) * 16u + (lane & 15u);
        if (row >= rows) continue;
        float* out = y + (size_t)row * stride + panel * 16u + (lane >> 4) * 8u;
        *(float4*)out = make_float4(F[t][0], F[t][1], F[t][2], F[t][3]);
        *(float4*)(out + 4) = make_float4(F[t][4], F[t][5], F[t][6], F[t][7]);
    }
}

struct ProductPush { unsigned groups, tiles, rows, stride; };

// grid = {tiles / TILES, panels / 8}, 256 threads.
template <unsigned TILES>
__device__ __forceinline__ void plain(const u8* w, const u8* x, const u8* xs, float* y, ProductPush pc) {
    __shared__ unsigned stage[2][TILES][1024];
    const unsigned first = blockIdx.x * TILES, panel = blockIdx.y * 8u + (threadIdx.x >> 5);
    float F[TILES][8];
    product<TILES>(w, x, xs, pc.groups, pc.tiles, first, panel, stage, F);
    put_plain(F, y, pc.stride, panel, first, pc.rows);
}

// ---- queries, gates, keys and values ---------------------------------------------------------------------------------

// A block of threads holds a head's 128 values for 16 TILES rows: wave w, half h, value i is dimension 16 w + 8 h + i. Norm
// them, and turn pairs 2 i, 2 i + 1 for the rows' positions. Positions split in 1024s, so two short tables serve any context.
template <unsigned TILES>
__device__ __forceinline__ void norm_and_turn(float (&F)[TILES][8], float (*sums)[TILES][16], const float* weight, const unsigned (&pos)[TILES], bool turned,
                                              const float2* fine, const float2* coarse, float eps) {
    const unsigned lane = threadIdx.x & 31u, wave = threadIdx.x >> 5, half = lane >> 4, j = lane & 15u;
    __syncthreads();
    #pragma unroll
    for (unsigned t = 0; t < TILES; ++t) {
        float ss = 0.0f;
        for (unsigned i = 0; i < 8; ++i) ss = __fmaf_rn(F[t][i], F[t][i], ss);
        ss += across(ss);
        if (half == 0u) sums[wave][t][j] = ss;
    }
    __syncthreads();
    float n[8];
    for (unsigned i = 0; i < 8; ++i) n[i] = weight[wave * 16u + half * 8u + i];
    #pragma unroll
    for (unsigned t = 0; t < TILES; ++t) {
        float ss = 0.0f;
        for (unsigned k = 0; k < 8; ++k) ss += sums[k][t][j];
        const float inverse = __builtin_amdgcn_rsqf(__fmaf_rn(ss, 1.0f / (float)kHead, eps));
        for (unsigned i = 0; i < 8; ++i) F[t][i] = __fmul_rn(n[i], __fmul_rn(F[t][i], inverse));
        if (!turned) continue;
        const unsigned pair = wave * 8u + half * 4u;
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const float2 a = fine[(pos[t] & 1023u) * 64u + pair + i], b = coarse[(pos[t] >> 10) * 64u + pair + i];
            const float c = __fmaf_rn(a.x, b.x, -__fmul_rn(a.y, b.y)), s = __fmaf_rn(a.y, b.x, __fmul_rn(a.x, b.y));
            const float v0 = F[t][2u * i], v1 = F[t][2u * i + 1u];
            F[t][2u * i] = __fmaf_rn(v0, c, -__fmul_rn(v1, s));
            F[t][2u * i + 1u] = __fmaf_rn(v0, s, __fmul_rn(v1, c));
        }
    }
}
__device__ __forceinline__ void eight_sums(float (&v)[8]) {
    #pragma unroll
    for (unsigned d = 1; d < 8; d *= 2)
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) if ((i & d) == 0u) {
            const float a = v[i], b = v[i + d];
            v[i] = __fadd_rn(a, b);
            v[i + d] = __fsub_rn(a, b);
        }
}
// Turn the 128 values of each query or key by a Hadamard matrix, so that every new one is a sum of all, with signs. The
// product of a query and a key is then just 128 times what it was. The largest value of a row decides the scale of all 128
// int8 values, and among sums it stands out less: 2.8 instead of 3.4 times the root mean square of a key.
template <unsigned TILES>
__device__ __forceinline__ void spread(float (&F)[TILES][8], float* stage) {
    const unsigned lane = threadIdx.x & 31u, wave = threadIdx.x >> 5;
    __syncthreads();
    #pragma unroll
    for (unsigned t = 0; t < TILES; ++t) {
        eight_sums(F[t]);
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const float other = across(F[t][i]);
            stage[t * 2048u + i * 256u + wave * 32u + lane] = lane < 16u ? __fadd_rn(F[t][i], other) : __fsub_rn(other, F[t][i]);
        }
    }
    __syncthreads();
    #pragma unroll
    for (unsigned t = 0; t < TILES; ++t) {
        #pragma unroll
        for (unsigned k = 0; k < 8; ++k) F[t][k] = stage[t * 2048u + wave * 256u + k * 32u + lane];
        eight_sums(F[t]);
    }
}
// The scale of each row's 128 values as int8. It is rounded up to 7 significant bits: so no value passes 127, and 1,152 times
// the scale is an F16 number too (eight_values).
template <unsigned TILES>
__device__ __forceinline__ void row_scales(const float (&F)[TILES][8], float (*tops)[TILES][16], float (&scale)[TILES]) {
    const unsigned lane = threadIdx.x & 31u, wave = threadIdx.x >> 5, j = lane & 15u;
    __syncthreads();
    #pragma unroll
    for (unsigned t = 0; t < TILES; ++t) {
        float top = 0.0f;
        for (unsigned i = 0; i < 8; ++i) top = fmaxf(top, fabsf(F[t][i]));
        top = fmaxf(top, across(top));
        if (lane < 16u) tops[wave][t][j] = top;
    }
    __syncthreads();
    #pragma unroll
    for (unsigned t = 0; t < TILES; ++t) {
        float top = 0.0f;
        for (unsigned k = 0; k < 8; ++k) top = fmaxf(top, tops[k][t][j]);
        scale[t] = __uint_as_float(__float_as_uint(fmaxf(top * (1.0f / 127.0f), 0x1p-14f)) + 0x1ffffu & ~0x1ffffu);
    }
}
__device__ __forceinline__ uint2 eight_bytes(const float (&v)[8], float scale) {
    const float inverse = __builtin_amdgcn_rcpf(scale);
    unsigned b[8];
    // Adding 1.5 x 2^23 rounds to a whole number and leaves it in the low byte.
    for (unsigned i = 0; i < 8; ++i) b[i] = __float_as_uint(__fmaf_rn(v[i], inverse, 12582912.0f)) & 255u;
    return make_uint2(b[0] | b[1] << 8 | b[2] << 16 | b[3] << 24, b[4] | b[5] << 8 | b[6] << 16 | b[7] << 24);
}
// Where among a head's 16 queries, or keys, this thread's eight dimensions of number `at` go.
__device__ __forceinline__ unsigned byte_place(unsigned at) {
    const unsigned lane = threadIdx.x & 31u, wave = threadIdx.x >> 5;
    return (wave >> 1) * 512u + ((lane & 16u) + at) * 16u + (wave & 1u) * 8u;
}
__device__ __forceinline__ void put_query(u8* queries, unsigned at, uint2 bytes, float scale) {
    *(uint2*)(queries + byte_place(at)) = bytes;
    if (threadIdx.x < 16u) *(float*)(queries + 2048u + at * 4u) = scale;
}
// The same of a key or value to position `at` of a block, and its scale.
__device__ __forceinline__ void put_row(u8* block, u8* scales, bool value, unsigned at, uint2 bytes, float scale) {
    const unsigned lane = threadIdx.x & 31u, wave = threadIdx.x >> 5;
    if (wave == 0u && lane < 16u) *(unsigned short*)(scales + (value ? 32u : 0u) + at * 2u) = float_to_half(scale);
    if (!value) {
        *(uint2*)(block + byte_place(at)) = bytes;
        return;
    }
    u8* to = block + kValues + (wave >> 1) * 512u + (wave & 1u) * 8u + ((at >> 3) * 16u + (lane >> 4) * 8u) * 16u + (at & 7u);
    for (unsigned i = 0; i < 4; ++i) {
        to[i * 16u] = bytes.x >> i * 8u;
        to[i * 16u + 64u] = bytes.y >> i * 8u;
    }
}

struct FrontPush {
    unsigned tiles, rows, rope;
    float eps, query_scale;
    unsigned slot_blocks, head_blocks, block_mask; // a slot's and a K/V head's place in the cache, in blocks of 16 positions
};

// The product of one layer's q (32 heads), gate, k and v (2 heads each) rows, 128 of them to a block of threads, and what
// follows it: a query or key is normed and turned, a gate goes through the sigmoid, keys and values go to the cache or,
// for rows of a tree, to the row's own record and to the tails of the rows below it.
// grid = {tiles / TILES, 68}, 256 threads.
template <unsigned TILES>
__device__ __forceinline__ void front(const u8* w, const u8* x, const u8* xs, const Row* rows, const float* q_norm, const float* k_norm, const float2* fine,
                                      const float2* coarse, u8* queries, float* gates, u8* cache, u8* scales, u8* record, u8* tails, FrontPush pc) {
    __shared__ unsigned stage[2][TILES][1024];
    const unsigned lane = threadIdx.x & 31u, wave = threadIdx.x >> 5, half = lane >> 4, j = lane & 15u;
    const unsigned first = blockIdx.x * TILES, head = blockIdx.y;
    float F[TILES][8];
    product<TILES>(w, x, xs, kWidth / 256u, pc.tiles, first, head * 8u + wave, stage, F);
    if (head >= 32u && head < 64u) {
        #pragma unroll
        for (unsigned t = 0; t < TILES; ++t) {
            const unsigned row = (first + t) * 16u + j;
            if (row >= pc.rows) continue;
            for (unsigned i = 0; i < 8; ++i) F[t][i] = sigmoid(F[t][i]);
            float* out = gates + (size_t)row * kAttn + (head - 32u) * kHead + wave * 16u + half * 8u;
            *(float4*)out = make_float4(F[t][0], F[t][1], F[t][2], F[t][3]);
            *(float4*)(out + 4) = make_float4(F[t][4], F[t][5], F[t][6], F[t][7]);
        }
        return;
    }
    const bool query = head < 32u, value = head >= 66u;
    if (!value) {
        unsigned pos[TILES];
        for (unsigned t = 0; t < TILES; ++t) {
            const unsigned row = (first + t) * 16u + j;
            pos[t] = row < pc.rows ? rows[row].pos : 0u;
        }
        norm_and_turn<TILES>(F, (float (*)[TILES][16])stage, query ? q_norm : k_norm, pos, pc.rope != 0u, fine, coarse, pc.eps);
        spread<TILES>(F, (float*)stage);
    }
    float scale[TILES];
    row_scales<TILES>(F, (float (*)[TILES][16])stage, scale);
    #pragma unroll
    for (unsigned t = 0; t < TILES; ++t) {
        const unsigned row = (first + t) * 16u + j;
        if (row >= pc.rows) continue;
        uint2 bytes = eight_bytes(F[t], scale[t]);
        if (query) {
            put_query(queries + ((size_t)row * 2u + head / 16u) * 4096u, head % 16u, bytes, scale[t] * pc.query_scale);
            continue;
        }
        if (value) bytes = make_uint2(bytes.x ^ 0x80808080u, bytes.y ^ 0x80808080u);
        const Row r = rows[row];
        const unsigned kv_head = head & 1u, block = r.pos >> 4, at = r.pos & 15u;
        if (r.tail == ~0u) {
            const size_t own = (size_t)r.slot * pc.slot_blocks + kv_head * pc.head_blocks + (block & pc.block_mask);
            put_row(cache + own * kBlock, scales + own * kScales, value, at, bytes, scale[t]);
            continue;
        }
        u8* kept = record + ((size_t)row * 2u + kv_head) * 512u;
        *(uint2*)(kept + (value ? 128u : 0u) + wave * 16u + half * 8u) = bytes;
        if (wave == 0u && half == 0u) *(unsigned short*)(kept + 256u + (value ? 2u : 0u)) = float_to_half(scale[t]);
        for (unsigned k = 0; k < 2; ++k) for (unsigned bits = r.below[k]; bits != 0u; bits &= bits - 1u) {
            u8* own = tails + ((size_t)(k * 32u + __ffs((int)bits) - 1) * 4u + kv_head * 2u + (block - r.tail)) * kOwn;
            put_row(own, own + kBlock, value, at, bytes, scale[t]);
        }
    }
}

// ---- the feed-forward block's first half -------------------------------------------------------------------------------

// silu(gate) x up, from the sums of a panel of 8 gate and 8 up rows. Lanes 0..15 hold the gates, 16..31 the ups: each half
// makes four of the eight products.
__device__ __forceinline__ float4 gated(const float (&sums)[8]) {
    const bool half = (threadIdx.x & 16u) != 0u;
    float a[4];
    for (unsigned i = 0; i < 4; ++i) {
        const float other = across(half ? sums[i] : sums[i + 4u]);
        const float g = half ? other : sums[i], u = half ? sums[i + 4u] : other;
        a[i] = __fmul_rn(__fmul_rn(g, sigmoid(g)), u);
    }
    return make_float4(a[0], a[1], a[2], a[3]);
}

// Panels of 8 gate and 8 up rows: silu(gate) x up of 64 x PANELS inner rows to a block of threads. The last of the blocks
// that make 256 inner rows quantizes them as the next product's input, so that needs no launch of its own.
// `done`: a counter for each 256 inner rows and block of tiles, never reset (it moves by 4 a layer).
// grid = {tiles / TILES, 312 / PANELS}, 256 threads.
template <unsigned TILES, unsigned PANELS>
__device__ __forceinline__ void gate_up(const u8* w, const u8* x, const u8* xs, float* act, u8* out, u8* out_scales, unsigned* done, ProductPush pc) {
    __shared__ unsigned stage[2][TILES][1024];
    const unsigned tid = threadIdx.x, lane = tid & 31u, half = lane >> 4, j = lane & 15u;
    const unsigned first = blockIdx.x * TILES, panel = (blockIdx.y * 8u + (tid >> 5)) * PANELS;
    float F[PANELS][TILES][8];
    products(w, x, xs, kWidth / 256u, pc.tiles, first, panel, stage, F);
    #pragma unroll
    for (unsigned p = 0; p < PANELS; ++p)
        #pragma unroll
        for (unsigned t = 0; t < TILES; ++t) {
            const unsigned row = (first + t) * 16u + j;
            const float4 a = gated(F[p][t]);
            if (row < pc.rows) *(float4*)(act + (size_t)row * kInner + (panel + p) * 8u + half * 4u) = a;
        }
    const unsigned g = blockIdx.y * PANELS / 4u;
    __threadfence();
    __syncthreads();
    if (tid == 0u) stage[0][0][0] = atomicAdd(done + g * ((pc.tiles + TILES - 1u) / TILES) + blockIdx.x, PANELS) & 3u;
    __syncthreads();
    if (stage[0][0][0] != 4u - PANELS) return;
    __threadfence();
    #pragma unroll 1
    for (unsigned t = 0; t < TILES; ++t) {
        const unsigned row = (first + t) * 16u + (tid >> 4);
        float v[16];
        load_group(act + (size_t)row * kInner + g * 256u + group_column(j), v);
        put_group(v, out, out_scales, g, pc.tiles, row);
    }
}

// ---- the feed-forward block in one launch ------------------------------------------------------------------------------

// A launch's end leaves processors idle one after another, and the next cannot begin before the last block is done. The
// feed-forward block's two products are most of a pass, so for up to 64 rows one launch does both. Its blocks stay and draw
// tickets from work[0]: 312 units of 8 panels of gate and up rows (gate_up above), and 52 units of 8 panels of down rows.
// Ticket `early` is the first for a unit of down rows. Such a unit goes along its 78 groups in stretches of 26 and waits
// before each, until work[1 + stretch] says that the groups are there.
// grid = blocks, 256 threads.
struct FeedPush { unsigned tiles, rows, early, ticket, ready; }; // work[0] and work[1..3] before this launch
template <unsigned TILES>
__device__ __forceinline__ void feed_forward(const u8* gate_up, const u8* down, const u8* x, const u8* xs, float* act, u8* mid, u8* mid_scales, unsigned* done,
                                             float* y, unsigned* chain, FeedPush pc) {
    constexpr unsigned kGroups = kInner / 256u, kStretch = kGroups / 3u, kGateUps = 4u * kGroups, kDowns = kWidth / 128u;
    __shared__ unsigned stage[2][TILES][1024];
    unsigned* const note = &stage[1][0][0]; // free from the end of a product to the first barrier of the next one
    unsigned* const work = chain + 8;
    const unsigned tid = threadIdx.x, lane = tid & 31u, half = lane >> 4, j = lane & 15u;
    if (tid == 0u) note[0] = atomicAdd(work, 1u) - pc.ticket;
    __syncthreads();
    unsigned ticket = uniform(note[0]), at = 0u;
    float F[TILES][8] = {};
    #pragma nounroll
    while (ticket < kGateUps + kDowns) {
        const bool downs = ticket - pc.early < kDowns;
        const unsigned unit = downs ? ticket - pc.early : ticket < pc.early ? ticket : ticket - kDowns, panel = unit * 8u + (tid >> 5);
        if (downs) wait_for(work + 1u + at / kStretch, pc.ready + kStretch, chain);
        const Stretch along = downs ? Stretch{kGroups, at, at + kStretch} : Stretch{kWidth / 256u, 0u, kWidth / 256u};
        add_product<TILES>(downs ? down : gate_up, downs ? mid : x, downs ? mid_scales : xs, along, pc.tiles, 0u, panel, stage, F);
        if (downs) {
            at += kStretch;
            if (at < kGroups) continue;
            at = 0u;
            put_plain(F, y, kWidth, panel, 0u, pc.rows);
            __syncthreads();
            if (tid == 0u) note[0] = atomicAdd(work, 1u) - pc.ticket;
            __syncthreads();
            ticket = uniform(note[0]);
        } else {
            #pragma unroll
            for (unsigned t = 0; t < TILES; ++t) {
                const float4 a = gated(F[t]);
                const unsigned row = t * 16u + j;
                if (row < pc.rows) *(float4*)(act + (size_t)row * kInner + panel * 8u + half * 4u) = a;
            }
            const unsigned g = unit / 4u;
            __threadfence();
            __syncthreads();
            if (tid == 0u) {
                note[0] = atomicAdd(work, 1u) - pc.ticket;
                note[1] = atomicAdd(done + g, 1u) & 3u;
            }
            __syncthreads();
            ticket = uniform(note[0]);
            if (uniform(note[1]) == 3u) {
                __threadfence();
                #pragma unroll 1
                for (unsigned t = 0; t < TILES; ++t) {
                    const unsigned row = t * 16u + (tid >> 4);
                    float v[16];
                    load_group(act + (size_t)row * kInner + g * 256u + group_column(j), v);
                    put_group(v, mid, mid_scales, g, pc.tiles, row);
                }
                __threadfence();
                __syncthreads();
                if (tid == 0u) atomicAdd(work + 1u + g / kStretch, 1u);
            }
        }
        for (unsigned t = 0; t < TILES; ++t) for (unsigned i = 0; i < 8; ++i) F[t][i] = 0.0f;
    }
}

// ---- norms ---------------------------------------------------------------------------------------------------------------

struct NormPush { unsigned tiles; float eps_after, eps; unsigned after, first, tap; };

// One row: hidden += norm(delta) x after (unless pc.after is 0), then norm(hidden) x before, quantized as the next
// product's input. `tap` gets the hidden row when pc.tap is set. Launch row r is row pc.first + r of the pass.
// grid = rows, 416 threads.
__device__ __forceinline__ float inverse_rms(float ss, float* sums, float eps) {
    const unsigned tid = threadIdx.x;
    ss = wave_sum(ss);
    __syncthreads();
    if ((tid & 31u) == 0u) sums[tid >> 5] = ss;
    __syncthreads();
    ss = 0.0f;
    for (unsigned k = 0; k < kWidth / 512u; ++k) ss += sums[k];
    return __builtin_amdgcn_rsqf(__fmaf_rn(ss, 1.0f / (float)kWidth, eps));
}
__device__ __forceinline__ void norm(float* hidden, const float* delta, const float* after, const float* before, u8* x, u8* xs, float* tap, NormPush pc) {
    __shared__ float sums[kWidth / 512u];
    const unsigned tid = threadIdx.x, row = blockIdx.x, column = (tid >> 4) * 256u + group_column(tid & 15u);
    float h[16], v[16];
    load_group(hidden + (size_t)(pc.first + row) * kWidth + column, h);
    if (pc.after) {
        float d[16], ss = 0.0f;
        load_group(delta + (size_t)(pc.first + row) * kWidth + column, d);
        load_group(after + column, v);
        for (unsigned i = 0; i < 16; ++i) ss = __fmaf_rn(d[i], d[i], ss);
        const float inverse = inverse_rms(ss, sums, pc.eps_after);
        for (unsigned i = 0; i < 16; ++i) h[i] = __fmaf_rn(__fmul_rn(d[i], inverse), v[i], h[i]);
        store_group(hidden + (size_t)(pc.first + row) * kWidth + column, h);
    }
    if (pc.tap) store_group(tap + (size_t)(pc.first + row) * kWidth + column, h);
    float ss = 0.0f;
    for (unsigned i = 0; i < 16; ++i) ss = __fmaf_rn(h[i], h[i], ss);
    load_group(before + column, v);
    const float inverse = inverse_rms(ss, sums, pc.eps);
    for (unsigned i = 0; i < 16; ++i) v[i] = __fmul_rn(__fmul_rn(h[i], inverse), v[i]);
    put_group(v, x, xs, tid >> 4, pc.tiles, row);
}

// The zero point of a superblock whose blocks share one scale and one minimum (`top`: its first 16 bytes). The model's
// weights are scale x (code - zero point) with an F16 scale and an F16 zero point; the file keeps the product of the two as
// an F16 number times a 6-bit one, which is close enough to give the zero point back.
__device__ __forceinline__ float zero_point(uint4 top) { return __fmul_rn(half_to_float(top.x >> 16), (float)(top.z & 63u)) / half_to_float(top.x); }

// A row's token out of the embedding table (4-bit superblocks as they are in the file), over its root mean square unless
// pc.raw is set. With the top bit set, the token is a row of `pictures` instead.
// grid = rows, 416 threads.
struct EmbedPush { float eps; unsigned raw; };
__device__ __forceinline__ void embed(const u8* table, const unsigned* tokens, const float* pictures, float* hidden, EmbedPush pc) {
    __shared__ float sums[kWidth / 512u];
    const unsigned tid = threadIdx.x, row = blockIdx.x, g = tid >> 4, j = tid & 15u, token = uniform(tokens[row]);
    float v[16], ss = 0.0f;
    if (token >> 31) {
        load_group(pictures + (size_t)(token & 0x7fffffffu) * kWidth + g * 256u + group_column(j), v);
    } else {
        const u8* sb = table + (size_t)token * (kWidth / 256u * 144u) + g * 144u;
        const uint4 top = *(const uint4*)sb;
        // 64 values to 32 bytes: 0..31 in the low nibbles, 32..63 in the high ones.
        const u8* codes = sb + 16u + (j >> 2) * 32u + (j & 1u) * 8u;
        const uint2 c0 = *(const uint2*)codes, c1 = *(const uint2*)(codes + 16);
        const unsigned word[4] = {c0.x, c0.y, c1.x, c1.y}, nibble = (j >> 1 & 1u) * 4u;
        const float d = half_to_float(top.x), z = half_to_float(float_to_half(zero_point(top)));
        for (unsigned i = 0; i < 16; ++i) v[i] = __fmul_rn(d, (float)(word[i >> 2] >> ((i & 3u) * 8u + nibble) & 15u) - z);
    }
    for (unsigned i = 0; i < 16; ++i) ss = __fmaf_rn(v[i], v[i], ss);
    if (!pc.raw) {
        const float inverse = inverse_rms(ss, sums, pc.eps);
        for (unsigned i = 0; i < 16; ++i) v[i] = __fmul_rn(v[i], inverse);
    }
    store_group(hidden + (size_t)row * kWidth + g * 256u + group_column(j), v);
}

// ---- attention -----------------------------------------------------------------------------------------------------------

// Keys key..end - 1 for up to 16 rows of one text. Spans begin at multiples of their length, 1 << shift, which depends on a
// row's position alone. A row's scores in a span are weighed against their largest and its values added up in the keys'
// order; `finish` puts the row's spans together, in order too.
struct Span { unsigned row, rows, slot, key, end, shift, unused[2]; };
struct AttentionPush { unsigned window, slot_blocks, head_blocks, block_mask, spans; }; // window 0: every key; spans: partial results a row has room for

constexpr unsigned kPartial = 8448u; // bytes: 8 x 16 dimensions of 16 queries, then (largest score, sum) of each query
__device__ __forceinline__ F16x8 as_halves(uint4 v) { return __builtin_bit_cast(F16x8, v); }

// dot += 32 dimensions of keys 8 h + i times those of query j.
__device__ __forceinline__ void add_dots(I32x8& dot, uint4 keys, uint4 query) {
    dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, I8x8{(int)keys.x, (int)keys.y}, true, I8x8{(int)query.x, (int)query.y}, dot, false);
    dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, I8x8{(int)keys.z, (int)keys.w}, true, I8x8{(int)query.z, (int)query.w}, dot, false);
}
// The scores of eight keys from these products and the scales.
__device__ __forceinline__ F32x8 scores(const I32x8& dot, float query_scale, uint4 key_scales) {
    const F16x8 scale = as_halves(key_scales);
    F32x8 v;
    #pragma unroll
    for (unsigned i = 0; i < 8; ++i) v[i] = __fmul_rn(__fmul_rn((float)dot[i], query_scale), (float)scale[i]);
    return v;
}
// Two dimensions of eight values as F16 numbers. Below the byte 0x64, a value's byte makes the number 1,024 + byte.
// 1,152 scales are finite up to a scale of 56, which is a value of 7,100. The weights allow no text a value above 97, and above
// 422 in the drafter.
__device__ __forceinline__ void eight_values(F16x8 (&v)[2], uint4 bytes, uint4 scales) {
    const F16x8 scale = as_halves(scales), zero = scale * (_Float16)-1152.0f;
    const unsigned word[4] = {bytes.x, bytes.y, bytes.z, bytes.w};
    #pragma unroll
    for (unsigned t = 0; t < 2; ++t) {
        unsigned n[4];
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) n[i] = __builtin_amdgcn_perm(0x64646464u, word[t * 2u + (i >> 1)], (i & 1u) ? 0x04030402u : 0x04010400u);
        v[t] = __builtin_elementwise_fma(as_halves(make_uint4(n[0], n[1], n[2], n[3])), scale, zero);
    }
}
// Of the halves for positions 8 h + 0..7 of a block those before `kept` from `old`, the others from `own`.
__device__ __forceinline__ uint4 first_of(uint4 old, uint4 own, unsigned kept) {
    const unsigned at = threadIdx.x >> 1 & 8u, was[4] = {old.x, old.y, old.z, old.w}, is[4] = {own.x, own.y, own.z, own.w};
    unsigned both[4];
    #pragma unroll
    for (unsigned w = 0; w < 4; ++w) {
        const unsigned mask = (at + w * 2u < kept ? 0xffffu : 0u) | (at + w * 2u + 1u < kept ? 0xffff0000u : 0u);
        both[w] = (was[w] & mask) | (is[w] & ~mask);
    }
    return make_uint4(both[0], both[1], both[2], both[3]);
}

// A block in shared memory.
struct Staged {
    uint4 keys[4][32], scales[2]; // [32 dimensions][lane]; the keys', [half]
    uint4 values[8][32];          // [16 dimensions][lane], F16
};
// What one of 128 threads brings there: 16 bytes of its keys or values, and the scales of eight positions.
struct Part { uint4 bytes, scales; };
__device__ __forceinline__ Part part_of(const u8* block, const u8* scales, bool value) {
    const unsigned tid = threadIdx.x & 127u;
    return {load4(block + (value ? kValues : 0u) + tid * 16u), load4(scales + (value ? 32u : 0u) + (tid & 16u))};
}
__device__ __forceinline__ void stage_keys(Staged& to, const Part& part) {
    const unsigned tid = threadIdx.x & 127u;
    to.keys[tid >> 5][tid & 31u] = part.bytes;
    if ((tid & 111u) == 0u) to.scales[tid >> 4] = part.scales;
}
__device__ __forceinline__ void stage_values(Staged& to, const Part& part) {
    const unsigned tid = threadIdx.x & 127u;
    F16x8 v[2];
    eight_values(v, part.bytes, part.scales);
    for (unsigned t = 0; t < 2; ++t) to.values[(tid >> 5) * 2u + t][tid & 31u] = __builtin_bit_cast(uint4, v[t]);
}

// grid = {spans, 2 K/V heads}, 512 threads: a wave is a row's 16 queries.
__device__ __forceinline__ void attention(const u8* __restrict__ queries, const u8* __restrict__ cache, const u8* __restrict__ scales, const u8* __restrict__ tails,
                                          const Row* rows, const Span* spans, u8* __restrict__ partials, AttentionPush pc) {
    __shared__ Staged stage[4]; // a stride of 64 positions
    const unsigned tid = threadIdx.x, lane = tid & 31u, half = lane >> 4, j = lane & 15u, wave = tid >> 5, kv_head = blockIdx.y;
    const Span span = spans[blockIdx.x];
    const unsigned key = uniform(span.key), shift = uniform(span.shift), row = uniform(span.row + (wave < span.rows ? wave : 0u));
    const unsigned pos = uniform(rows[row].pos), tail = uniform(rows[row].tail), kept = uniform(rows[row].kept);
    const unsigned from = pc.window != 0u && pos + 1u > pc.window ? pos + 1u - pc.window : 0u;
    const bool used = wave < uniform(span.rows) && key <= pos && (key >> shift) >= (from >> shift);
    const unsigned strides = uniform(span.end) - key + 63u >> 6;
    const size_t place = (size_t)uniform(span.slot) * pc.slot_blocks + kv_head * pc.head_blocks;
    const u8 *own = cache + place * kBlock, *own_scales = scales + place * kScales, *asked = queries + ((size_t)row * 2u + kv_head) * 4096u;
    const auto cached = [&](unsigned block) { return own + (size_t)(block & pc.block_mask) * kBlock; };
    const auto cached_scales = [&](unsigned block) { return own_scales + (size_t)(block & pc.block_mask) * kScales; };
    // The row's own block: positions of a tree, and before `kept` those of the cache.
    const auto tailed = [&](unsigned block) { return tails + ((size_t)row * 4u + kv_head * 2u + (block - tail)) * kOwn; };
    const auto part = [&](unsigned first, bool value) { return part_of(cached(first + (tid >> 7)), cached_scales(first + (tid >> 7)), value); };
    uint4 q[4];
    float query_scale = 0.0f;
    if (used) {
        for (unsigned p = 0; p < 4; ++p) q[p] = load4(asked + p * 512u + lane * 16u);
        query_scale = *(const float*)(asked + 2048u + j * 4u);
    }
    F32x8 sum[8];
    for (unsigned s = 0; s < 8; ++s) sum[s] = F32x8{};
    float top = -3.4e38f, total = 0.0f;
    Part ahead = part(key >> 4, false);
    stage_keys(stage[tid >> 7], ahead);
    ahead = part(key >> 4, true);
    #pragma nounroll
    for (unsigned n = 0; n < strides; ++n) {
        const unsigned block = (key >> 4) + n * 4u;
        float score[4][8];
        F16x8 weight[4];
        __syncthreads();
        stage_values(stage[tid >> 7], ahead);
        if (n + 1u < strides) ahead = part(block + 4u, false);
        if (used) {
            #pragma unroll
            for (unsigned b = 0; b < 4; ++b) {
                const unsigned first = (block + b) * 16u;
                for (unsigned i = 0; i < 8; ++i) score[b][i] = -__builtin_inff();
                if (first > pos || first + 15u < from) continue;
                I32x8 dot = {};
                uint4 key_scales;
                if (block + b < tail) {
                    #pragma unroll
                    for (unsigned p = 0; p < 4; ++p) add_dots(dot, stage[b].keys[p][lane], q[p]);
                    key_scales = stage[b].scales[half];
                } else {
                    const unsigned old = block + b == tail ? kept : 0u;
                    const u8* from_tail = tailed(block + b);
                    const u8* p = j < old ? cached(tail) : from_tail;
                    #pragma unroll
                    for (unsigned d = 0; d < 4; ++d) add_dots(dot, load4(p + d * 512u + lane * 16u), q[d]);
                    key_scales = first_of(load4(cached_scales(tail) + half * 16u), load4(from_tail + kBlock + half * 16u), old);
                }
                const F32x8 v = scores(dot, query_scale, key_scales);
                for (unsigned i = 0; i < 8; ++i) score[b][i] = v[i];
                if (first + 15u > pos || first < from) for (unsigned i = 0; i < 8; ++i) {
                    const unsigned at = first + half * 8u + i;
                    if (at > pos || at < from) score[b][i] = -__builtin_inff();
                }
            }
            float grown = top;
            for (unsigned b = 0; b < 4; ++b) for (unsigned i = 0; i < 8; ++i) grown = fmaxf(grown, score[b][i]);
            grown = fmaxf(grown, across(grown));
            if (n != 0u && __builtin_amdgcn_ballot_w32(grown != top) != 0u) {
                const float by = exp2_fast(top - grown), turned = half ? near<8>(by) : by;
                total = __fmul_rn(total, by);
                #pragma unroll
                for (unsigned i = 0; i < 8; ++i) {
                    const float f = pick(turned, i);
                    for (unsigned s = 0; s < 8; ++s) sum[s][i] = __fmul_rn(sum[s][i], f);
                }
            }
            top = grown;
            #pragma unroll
            for (unsigned b = 0; b < 4; ++b) for (unsigned i = 0; i < 8; ++i) {
                weight[b][i] = (_Float16)exp2_fast(score[b][i] - top);
                total = __fadd_rn(total, (float)weight[b][i]);
            }
        }
        __syncthreads();
        if (n + 1u < strides) {
            stage_keys(stage[tid >> 7], ahead);
            ahead = part(block + 4u, true);
        }
        if (used) {
            #pragma unroll
            for (unsigned b = 0; b < 4; ++b) {
                const unsigned first = (block + b) * 16u;
                if (first > pos || first + 15u < from) continue;
                uint4 v[8];
                if (block + b < tail) {
                    for (unsigned s = 0; s < 8; ++s) v[s] = stage[b].values[s][lane];
                } else {
                    const u8 *mine = tailed(block + b), *old = cached(tail);
                    #pragma unroll
                    for (unsigned p = 0; p < 4; ++p) {
                        const unsigned at = kValues + p * 512u + lane * 16u;
                        F16x8 is[2], was[2];
                        eight_values(is, load4(mine + at), load4(mine + kBlock + 32u + half * 16u));
                        eight_values(was, load4(old + at), load4(cached_scales(tail) + 32u + half * 16u));
                        for (unsigned t = 0; t < 2; ++t) v[p * 2u + t] = first_of(__builtin_bit_cast(uint4, was[t]), __builtin_bit_cast(uint4, is[t]), block + b == tail ? kept : 0u);
                    }
                }
                #pragma unroll
                for (unsigned s = 0; s < 8; ++s) sum[s] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(weight[b], as_halves(v[s]), sum[s]);
            }
        }
    }
    if (!used) return;
    total = __fadd_rn(total, across(total));
    u8* out = partials + (((size_t)row * pc.spans + ((key >> shift) - (from >> shift))) * 2u + kv_head) * kPartial;
    for (unsigned s = 0; s < 8; ++s) {
        float4* to = (float4*)(out + s * 1024u + lane * 32u);
        to[0] = make_float4(sum[s][0], sum[s][1], sum[s][2], sum[s][3]);
        to[1] = make_float4(sum[s][4], sum[s][5], sum[s][6], sum[s][7]);
    }
    if (half == 0u) *(float2*)(out + 8192u + j * 8u) = make_float2(top, total);
}

struct FinishPush { unsigned tiles, spans, kind; }; // kind: 0 sliding, 1 global

// One row: its spans' values together, over the sum of their weights, times the gate, quantized as the output product's
// input. grid = rows, 512 threads.
__device__ __forceinline__ void finish(const u8* partials, const float* gates, const Row* rows, u8* x, u8* xs, FinishPush pc) {
    constexpr unsigned kMost = 32u, kAhead = 8u; // spans a row has at most; partials on their way at a time
    __shared__ float2 fold[kMost][kHeads];
    __shared__ float whole[kHeads], y[kAttn];
    const unsigned tid = threadIdx.x, lane = tid & 31u, half = lane >> 4, j = lane & 15u, wave = tid >> 5, row = blockIdx.x;
    const unsigned count = uniform(rows[row].spans[pc.kind]);
    const u8* from = partials + (size_t)row * pc.spans * 2u * kPartial;
    const u8* mine = from + (wave >> 3) * kPartial + (wave & 7u) * 1024u + lane * 32u;
    for (unsigned n = wave; n < count; n += 16u) fold[n][lane] = *(const float2*)(from + ((size_t)n * 2u + half) * kPartial + 8192u + j * 8u);
    float4 part[kAhead][2];
    for (unsigned k = 0; k < kAhead; ++k) if (k < count) for (unsigned i = 0; i < 2; ++i) part[k][i] = *(const float4*)(mine + (size_t)k * 2u * kPartial + i * 16u);
    __syncthreads();
    if (wave == 0u) {
        float top = -3.4e38f, total = 0.0f;
        #pragma nounroll
        for (unsigned n = 0; n < count; ++n) {
            const float2 p = fold[n][lane];
            const float grown = fmaxf(top, p.x), a = exp2_fast(top - grown), b = exp2_fast(p.x - grown);
            total = __fmaf_rn(total, a, __fmul_rn(p.y, b));
            top = grown;
            fold[n][lane] = make_float2(a, b);
        }
        whole[lane] = __builtin_amdgcn_rcpf(total);
    }
    __syncthreads();
    float v[8];
    const unsigned query = (wave >> 3) * 16u + half * 8u;
    for (unsigned i = 0; i < 8; ++i) v[i] = 0.0f;
    #pragma nounroll
    for (unsigned n = 0; n < count; n += kAhead) {
        float4 now[kAhead][2];
        #pragma unroll
        for (unsigned k = 0; k < kAhead; ++k) for (unsigned i = 0; i < 2; ++i) {
            now[k][i] = part[k][i];
            if (n + kAhead + k < count) part[k][i] = *(const float4*)(mine + (size_t)(n + kAhead + k) * 2u * kPartial + i * 16u);
        }
        #pragma unroll
        for (unsigned k = 0; k < kAhead; ++k) {
            if (n + k >= count) break;
            const float2 f = fold[n + k][query + (j & 7u)];
            #pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                const float4 p = now[k][i >> 2];
                const float w = (i & 3u) == 0u ? p.x : (i & 3u) == 1u ? p.y : (i & 3u) == 2u ? p.z : p.w;
                v[i] = __fmaf_rn(v[i], pick(f.x, i), __fmul_rn(w, pick(f.y, i)));
            }
        }
    }
    const float part_of = whole[query + (j & 7u)];
    for (unsigned i = 0; i < 8; ++i) y[(query + i) * kHead + (wave & 7u) * 16u + j] = __fmul_rn(v[i], pick(part_of, i));
    __syncthreads();
    if (tid >= 256u) return;
    const unsigned g = tid >> 4, column = g * 256u + group_column(j);
    float gate[16], out[16];
    load_group(gates + (size_t)row * kAttn + column, gate);
    for (unsigned k = 0; k < 4; ++k) for (unsigned i = 0; i < 4; ++i) out[k * 4u + i] = __fmul_rn(y[column + (k & 1u) * 4u + (k >> 1) * 16u + i], gate[k * 4u + i]);
    put_group(out, x, xs, g, pc.tiles, row);
}

// The same for one or two rows of one text without partial results in memory. A fold is those rows and all keys of one K/V
// head that they see. Its 8 waves walk through those in strides of 64 and put each row's spans together in registers, by
// the same sums in the same order as `attention` and `finish`; then they write the output product's input.
// Waves share the work by what they read: wave k < 4 scores block k of every stride's four for all rows, wave 4 + v adds
// up slices 2 v and 2 v + 1 of the values. So keys and values go from the cache straight into registers, once a fold, and
// only the rows' weights pass through shared memory.
template <unsigned ROWS> struct FoldSpace { // room for folds of up to ROWS rows
    uint4 weights[3][4][ROWS][32]; // [stride % 3][block][row][lane]
    float4 tops[2][4][32];         // [stride % 2][block][lane]: the rows' largest scores
    float factors[3][ROWS][3][16]; // [stride % 3][row]: a query's factors for its sums so far, for all spans before, for this span
    unsigned grown[3][4];          // [stride % 3][row]: whether the first of them is not 1 for some query
    float parts[ROWS][16];         // [row]: 1 / the sum of a query's weights
};
struct FoldPush { unsigned window, slot_blocks, head_blocks, block_mask, tiles; };

// The two halves of a barrier. The waves of keys arrive when a stride's largest scores and the weights of the stride before
// are in shared memory, and need all scores to go on; those of values wait for a stride's weights and may be two strides
// behind, which is why the weights have three places.
__device__ __forceinline__ void arrive() { asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1" : : : "memory"); }
__device__ __forceinline__ void await() { asm volatile("s_barrier_wait -1" : : : "memory"); }

template <unsigned R> struct FoldPlan {
    const u8 *own, *own_scales, *tails;
    unsigned row, pos[R], from[R], from_most, pos_least; // the rows' keys: from..pos
    unsigned tail, kept;                                 // as in Row, the same for all
    unsigned base, strides, plain, ring, kv_head, mask;  // the first `plain` strides are in the cache; mask: keys of a span - 1
    __device__ __forceinline__ FoldPlan(const u8* cache, const u8* scales, const u8* own_blocks, const Row* rows, const Span& span, unsigned head, FoldPush pc) {
        kv_head = head;
        const size_t place = (size_t)uniform(span.slot) * pc.slot_blocks + kv_head * pc.head_blocks;
        own = cache + place * kBlock;
        own_scales = scales + place * kScales;
        tails = own_blocks;
        ring = pc.block_mask;
        row = uniform(span.row);
        from_most = 0u; pos_least = ~0u;
        unsigned from_least = ~0u, pos_most = 0u;
        #pragma unroll
        for (unsigned r = 0; r < R; ++r) {
            pos[r] = uniform(rows[row + r].pos);
            from[r] = pc.window != 0u && pos[r] + 1u > pc.window ? pos[r] + 1u - pc.window : 0u;
            from_most = from[r] > from_most ? from[r] : from_most; from_least = from[r] < from_least ? from[r] : from_least;
            pos_least = pos[r] < pos_least ? pos[r] : pos_least; pos_most = pos[r] > pos_most ? pos[r] : pos_most;
        }
        tail = uniform(rows[row].tail);
        kept = uniform(rows[row].kept);
        base = from_least >> 6;
        strides = (pos_most >> 6) - base + 1u;
        const unsigned first = tail / 4u;
        plain = tail == ~0u ? strides : first <= base ? 0u : first - base < strides ? first - base : strides;
        mask = (1u << uniform(span.shift)) - 1u;
    }
    __device__ __forceinline__ unsigned block(unsigned n) const { return (base + n) * 4u; }
    __device__ __forceinline__ const u8* cached(unsigned block) const { return own + (size_t)(block & ring) * kBlock; }
    __device__ __forceinline__ const u8* cached_scales(unsigned block) const { return own_scales + (size_t)(block & ring) * kScales; }
    __device__ __forceinline__ const u8* tailed(unsigned r, unsigned block) const { return tails + ((size_t)(row + r) * 4u + kv_head * 2u + (block - tail)) * kOwn; }
    // The first block of the stride after n; the last one's again after that.
    __device__ __forceinline__ unsigned next(unsigned n) const { return block(n + 1u < strides ? n + 1u : n); }
    // Whether a span begins or ends with stride n.
    __device__ __forceinline__ bool fresh(unsigned n) const { return n == 0u || ((base + n) * 64u & mask) == 0u; }
    __device__ __forceinline__ bool last(unsigned n) const { return n + 1u == strides || ((base + n + 1u) * 64u & mask) == 0u; }
};

template <unsigned R> struct FoldKeys {
    uint4 q[R][4];
    float query_scale[R];
    uint4 key[4], scales; // block k of the next stride
    float top[R], all;    // the largest score of the span so far, and of the spans before it, of row k
};
template <unsigned R, bool TAIL, unsigned ROWS>
__device__ __forceinline__ void fold_keys(FoldKeys<R>& z, const FoldPlan<R>& a, unsigned k, unsigned n, unsigned slot, FoldSpace<ROWS>& space) {
    const unsigned lane = threadIdx.x & 31u, half = lane >> 4, j = lane & 15u, block = a.block(n) + k, at = block * 16u;
    const u8 *ahead = a.cached(a.next(n) + k) + lane * 16u, *ahead_scales = a.cached_scales(a.next(n) + k) + half * 16u;
    const bool tree = TAIL && block - a.tail < 2u; // a block of the row's own; the first `kept` positions of the first are the cache's
    const unsigned kept = tree && block == a.tail ? a.kept : 0u;
    I32x8 dot[R] = {};
    F32x8 score[R];
    #pragma unroll
    for (unsigned p = 0; p < 4; ++p) {
        const uint4 key = z.key[p];
        z.key[p] = load4(ahead + p * 512u);
        #pragma unroll
        for (unsigned r = 0; r < R; ++r) add_dots(dot[r], tree && j >= kept ? load4(a.tailed(r, block) + p * 512u + lane * 16u) : key, z.q[r][p]);
    }
    #pragma unroll
    for (unsigned r = 0; r < R; ++r) score[r] = scores(dot[r], z.query_scale[r], tree ? first_of(z.scales, load4(a.tailed(r, block) + kBlock + half * 16u), kept) : z.scales);
    z.scales = load4(ahead_scales);
    if (at < a.from_most || at + 15u > a.pos_least) {
        #pragma unroll
        for (unsigned r = 0; r < R; ++r)
            #pragma unroll
            for (unsigned i = 0; i < 8; ++i) if (at + half * 8u + i - a.from[r] > a.pos[r] - a.from[r]) score[r][i] = -__builtin_inff();
    }
    float4* tops = &space.tops[n & 1u][0][lane];
    float most[4] = {};
    #pragma unroll
    for (unsigned r = 0; r < R; ++r) {
        float m = score[r][0];
        #pragma unroll
        for (unsigned i = 1; i < 8; ++i) m = fmaxf(m, score[r][i]);
        most[r] = fmaxf(m, across(m));
    }
    tops[k * 32u] = make_float4(most[0], most[1], most[2], most[3]);
    arrive();
    await();
    const float4 m0 = tops[0], m1 = tops[32], m2 = tops[64], m3 = tops[96];
    const float found[4][4] = {{m0.x, m1.x, m2.x, m3.x}, {m0.y, m1.y, m2.y, m3.y}, {m0.z, m1.z, m2.z, m3.z}, {m0.w, m1.w, m2.w, m3.w}};
    const bool fresh = a.fresh(n);
    #pragma unroll
    for (unsigned r = 0; r < R; ++r) {
        const float before = fresh ? -3.4e38f : z.top[r];
        const float now = fmaxf(fmaxf(fmaxf(before, found[r][0]), found[r][1]), fmaxf(found[r][2], found[r][3]));
        F16x8 weight;
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) weight[i] = (_Float16)exp2_fast(score[r][i] - now);
        space.weights[slot][k][r][lane] = __builtin_bit_cast(uint4, weight);
        z.top[r] = now;
        if (r != k) continue;
        const float whole = fmaxf(z.all, now);
        space.grown[slot][r] = __builtin_amdgcn_ballot_w32(now != before);
        if (half == 0u) {
            space.factors[slot][r][0][lane] = exp2_fast(before - now);
            space.factors[slot][r][1][lane] = exp2_fast(z.all - whole);
            space.factors[slot][r][2][lane] = exp2_fast(now - whole);
        }
        if (a.last(n)) z.all = whole;
    }
}

template <unsigned R> struct FoldValues {
    F32x8 sum[R][2], whole[R][2]; // of the span, and of all spans before it
    uint4 value[4], scales[4];    // the next stride's
    float total, whole_total;     // the sums of row v's weights, a half wave's in the span
};
// Eight queries' values times a factor each, plus eight others if there are any.
__device__ __forceinline__ void scale_eight(F32x8& v, const float* by) {
    const float4 a = *(const float4*)by, b = *(const float4*)(by + 4);
    v[0] = __fmul_rn(v[0], a.x); v[1] = __fmul_rn(v[1], a.y); v[2] = __fmul_rn(v[2], a.z); v[3] = __fmul_rn(v[3], a.w);
    v[4] = __fmul_rn(v[4], b.x); v[5] = __fmul_rn(v[5], b.y); v[6] = __fmul_rn(v[6], b.z); v[7] = __fmul_rn(v[7], b.w);
}
__device__ __forceinline__ void scale_add_eight(F32x8& v, const float* by, const F32x8& more) {
    const float4 a = *(const float4*)by, b = *(const float4*)(by + 4);
    v[0] = __fmaf_rn(v[0], a.x, more[0]); v[1] = __fmaf_rn(v[1], a.y, more[1]); v[2] = __fmaf_rn(v[2], a.z, more[2]); v[3] = __fmaf_rn(v[3], a.w, more[3]);
    v[4] = __fmaf_rn(v[4], b.x, more[4]); v[5] = __fmaf_rn(v[5], b.y, more[5]); v[6] = __fmaf_rn(v[6], b.z, more[6]); v[7] = __fmaf_rn(v[7], b.w, more[7]);
}
// Keep the compiler from interleaving what comes before with what comes after: it would need more registers than there are.
__device__ __forceinline__ void in_order() { asm volatile("" : : : "memory"); }

template <unsigned R, bool TAIL, unsigned ROWS>
__device__ __forceinline__ void fold_values(FoldValues<R>& z, const FoldPlan<R>& a, unsigned v, unsigned n, unsigned slot, const FoldSpace<ROWS>& space) {
    const unsigned lane = threadIdx.x & 31u, half = lane >> 4, j = lane & 15u, block = a.block(n), offset = kValues + v * 512u + lane * 16u, scales_at = 32u + half * 16u;
    const u8 *ahead = a.cached(a.next(n)) + offset, *ahead_scales = a.cached_scales(a.next(n)) + scales_at;
    await(); // stride n's weights are there
    if (n + 1u < a.strides) arrive();
    if (!a.fresh(n)) {
        const uint4 grown = *(const uint4*)&space.grown[slot][0];
        const unsigned any[4] = {uniform(grown.x), uniform(grown.y), uniform(grown.z), uniform(grown.w)};
        #pragma unroll
        for (unsigned r = 0; r < R; ++r) if (any[r] != 0u) for (unsigned t = 0; t < 2; ++t) scale_eight(z.sum[r][t], &space.factors[slot][r][0][half * 8u]);
        if (v < R) z.total = __fmul_rn(z.total, space.factors[slot][v][0][j]);
    }
    #pragma unroll
    for (unsigned b = 0; b < 4; ++b) {
        F16x8 weight[R];
        #pragma unroll
        for (unsigned r = 0; r < R; ++r) weight[r] = as_halves(space.weights[slot][b][r][lane]);
        const F16x8 mine = as_halves(space.weights[slot][b][v < R ? v : 0u][lane]);
        F16x8 value[2];
        eight_values(value, z.value[b], z.scales[b]);
        if (TAIL && block + b - a.tail < 2u) {
            const unsigned kept = block + b == a.tail ? a.kept : 0u;
            #pragma unroll
            for (unsigned r = 0; r < R; ++r) {
                const u8* p = a.tailed(r, block + b);
                F16x8 own[2];
                eight_values(own, load4(p + offset), load4(p + kBlock + scales_at));
                // One product for a block that is partly the cache's, or its sums would round differently.
                #pragma unroll
                for (unsigned t = 0; t < 2; ++t)
                    z.sum[r][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(weight[r], as_halves(first_of(__builtin_bit_cast(uint4, value[t]), __builtin_bit_cast(uint4, own[t]), kept)), z.sum[r][t]);
                in_order();
            }
        } else {
            #pragma unroll
            for (unsigned t = 0; t < 2; ++t)
                #pragma unroll
                for (unsigned r = 0; r < R; ++r) z.sum[r][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(weight[r], value[t], z.sum[r][t]);
        }
        z.value[b] = load4(ahead + b * kBlock);
        z.scales[b] = load4(ahead_scales + b * kScales);
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) z.total = __fadd_rn(z.total, (float)mine[i]);
    }
    if (!a.last(n)) return;
    #pragma unroll
    for (unsigned r = 0; r < R; ++r) {
        #pragma unroll
        for (unsigned t = 0; t < 2; ++t) {
            scale_eight(z.sum[r][t], &space.factors[slot][r][2][half * 8u]);
            scale_add_eight(z.whole[r][t], &space.factors[slot][r][1][half * 8u], z.sum[r][t]);
            z.sum[r][t] = F32x8{};
        }
        if (r & 1u) in_order();
    }
    if (v < R) z.whole_total = __fmaf_rn(z.whole_total, space.factors[slot][v][1][j], __fmul_rn(__fadd_rn(z.total, across(z.total)), space.factors[slot][v][2][j]));
    z.total = 0.0f;
}

// A K/V head's share of rows row..row + rows, which is in shared memory as [row][16 queries x 128 dimensions], times the
// gates: the output product's input.
__device__ __forceinline__ void put_sums(const float (*y)[2048], unsigned rows, unsigned row, unsigned kv_head, const float* gates, u8* x, u8* xs, unsigned tiles) {
    const unsigned tid = threadIdx.x;
    #pragma nounroll
    for (unsigned at = tid >> 4; at < rows * 8u; at += 16u) {
        const unsigned r = at >> 3, column = (at & 7u) * 256u + group_column(tid & 15u);
        float value[16], gate[16];
        load_group(&y[r][column], value);
        load_group(gates + (size_t)(row + r) * kAttn + kv_head * 2048u + column, gate);
        for (unsigned i = 0; i < 16; ++i) value[i] = __fmul_rn(value[i], gate[i]);
        put_group(value, x, xs, kv_head * 8u + (at & 7u), tiles, row + r);
    }
}

template <unsigned R, unsigned ROWS>
__device__ __forceinline__ void fold_rows(const u8* queries, const FoldPlan<R>& a, const float* gates, u8* x, u8* xs, unsigned tiles, FoldSpace<ROWS>& space) {
    const unsigned tid = threadIdx.x, lane = tid & 31u, half = lane >> 4, j = lane & 15u, wave = uniform(tid >> 5);
    float (*y)[2048] = (float (*)[2048])&space; // after the walk: [row][16 queries x 128 dimensions]
    unsigned n = 0u, slot = 0u;
    if (wave < 4u) {
        asm volatile("s_setprio 3"); // the waves of values have more to spare
        FoldKeys<R> z;
        #pragma unroll
        for (unsigned r = 0; r < R; ++r) {
            const u8* asked = queries + ((size_t)(a.row + r) * 2u + a.kv_head) * 4096u;
            #pragma unroll
            for (unsigned p = 0; p < 4; ++p) z.q[r][p] = load4(asked + p * 512u + lane * 16u);
            z.query_scale[r] = *(const float*)(asked + 2048u + j * 4u);
        }
        const u8* first = a.cached(a.block(0u) + wave) + lane * 16u;
        #pragma unroll
        for (unsigned p = 0; p < 4; ++p) z.key[p] = load4(first + p * 512u);
        z.scales = load4(a.cached_scales(a.block(0u) + wave) + half * 16u);
        #pragma unroll
        for (unsigned r = 0; r < R; ++r) z.top[r] = -3.4e38f;
        z.all = -3.4e38f;
        #pragma nounroll
        for (; n < a.plain; ++n, slot = slot == 2u ? 0u : slot + 1u) fold_keys<R, false>(z, a, wave, n, slot, space);
        #pragma nounroll
        for (; n < a.strides; ++n, slot = slot == 2u ? 0u : slot + 1u) fold_keys<R, true>(z, a, wave, n, slot, space);
        for (unsigned k = 0; k < 3; ++k) { // the last weights are there; they are read; the sums of the weights are there
            arrive();
            await();
        }
    } else {
        const unsigned v = wave - 4u;
        FoldValues<R> z;
        #pragma unroll
        for (unsigned r = 0; r < R; ++r) for (unsigned t = 0; t < 2; ++t) z.sum[r][t] = z.whole[r][t] = F32x8{};
        z.total = z.whole_total = 0.0f;
        #pragma unroll
        for (unsigned b = 0; b < 4; ++b) {
            z.value[b] = load4(a.cached(a.block(0u) + b) + kValues + v * 512u + lane * 16u);
            z.scales[b] = load4(a.cached_scales(a.block(0u) + b) + 32u + half * 16u);
        }
        arrive();
        await();
        arrive();
        #pragma nounroll
        for (; n < a.plain; ++n, slot = slot == 2u ? 0u : slot + 1u) fold_values<R, false>(z, a, v, n, slot, space);
        #pragma nounroll
        for (; n < a.strides; ++n, slot = slot == 2u ? 0u : slot + 1u) fold_values<R, true>(z, a, v, n, slot, space);
        if (v < R && half == 0u) space.parts[v][j] = __builtin_amdgcn_rcpf(z.whole_total);
        arrive();
        await();
        #pragma unroll
        for (unsigned r = 0; r < R; ++r) for (unsigned t = 0; t < 2; ++t) scale_eight(z.whole[r][t], &space.parts[r][half * 8u]);
        arrive();
        await();
        #pragma unroll
        for (unsigned r = 0; r < R; ++r) for (unsigned t = 0; t < 2; ++t)
            #pragma unroll
            for (unsigned i = 0; i < 8; ++i) y[r][(half * 8u + i) * 128u + (v * 2u + t) * 16u + j] = z.whole[r][t][i];
    }
    __syncthreads();
    put_sums(y, R, a.row, a.kv_head, gates, x, xs, tiles);
}
// grid = {folds, 2 K/V heads}, 256 threads. A fold has ROWS rows, or one: ROWS is 1 or 2.
template <unsigned ROWS>
__device__ __forceinline__ void attention_fold(const u8* __restrict__ queries, const u8* __restrict__ cache, const u8* __restrict__ scales, const u8* __restrict__ tails,
                                               const Row* rows, const Span* spans, const float* __restrict__ gates, u8* __restrict__ x, u8* __restrict__ xs, FoldPush pc) {
    constexpr unsigned kWalk = sizeof(FoldSpace<ROWS>), kSums = ROWS * 8192u;
    __shared__ __align__(16) char room[kWalk > kSums ? kWalk : kSums];
    FoldSpace<ROWS>& space = *(FoldSpace<ROWS>*)room;
    const Span& span = spans[blockIdx.x];
    const unsigned n = uniform(span.rows), head = blockIdx.y;
    if (ROWS > 1u && n == ROWS) fold_rows(queries, FoldPlan<ROWS>(cache, scales, tails, rows, span, head, pc), gates, x, xs, pc.tiles, space);
    else fold_rows(queries, FoldPlan<1>(cache, scales, tails, rows, span, head, pc), gates, x, xs, pc.tiles, space);
}

#define GLIMMER_V10(a) "v" #a "0", "v" #a "1", "v" #a "2", "v" #a "3", "v" #a "4", "v" #a "5", "v" #a "6", "v" #a "7", "v" #a "8", "v" #a "9"
// The loop of `fold_eight`, by hand: a compiler that has all but ten registers in use copies them back and forth.
// v0-63 the rows' results so far, v66-129 the span's sums, both [8 x 16 dimensions][8 queries]; v130-145 the queries, v147
// and v149 their scales; v150-157 two blocks' key scales; v164-195 a stride's 32 scores, then their weights in the first 16;
// v196-227 two blocks of keys or two half blocks of values; v228-243 what this thread stages next; v64 and v65 the largest
// score and the sum of the weights since the span's start, v249 and v250 of all before it. s44: nothing is in the sums yet.
// Dual instructions, and those with three operands, read faster from registers whose numbers differ modulo 4.
// Shared memory holds two strides, 32 KB apart: keys [block][32 dimensions][lane], at 8,192 the blocks' scales, and at
// 16,384 values [block][16 dimensions][lane] as F16 numbers.
#define GLIMMER_FOLD_LOOP \
    ".set gfW, 0\n" \
    ".set gfS, 66\n" \
    ".set gfQ, 130\n" \
    ".set gfT, 150\n" \
    ".set gfC, 164\n" \
    ".set gfK, 196\n" \
    ".set gfA, 228\n" \
    /* s[40:41]: the blocks of the stride d further on, or of this one if that is the last; s[50:51]: their scales. */ \
    ".macro GLF_PLACE d\n" \
    "  s_cmp_gt_u32 %[left], \\d\n" \
    "  s_cselect_b32 s42, 64*\\d, 0\n" \
    "  s_add_co_i32 s42, s42, %[key]\n" \
    "  s_lshl_b32 s42, s42, 8\n" \
    "  s_and_b32 s42, s42, %[ring]\n" \
    "  s_add_nc_u64 s[40:41], %[own], s[42:43]\n" \
    "  s_lshr_b32 s42, s42, 6\n" \
    "  s_add_nc_u64 s[50:51], %[scales], s[42:43]\n" \
    "  s_wait_alu depctr_sa_sdst(0)\n" \
    ".endm\n" \
    /* This thread's 32 bytes of a stride's keys, and one of its scales; or of its values, and their scales. */ \
    ".macro GLF_FETCH_KEYS d\n" \
    "  GLF_PLACE \\d\n" \
    "  global_load_b128 v[gfA:gfA+3], %[at], s[40:41]\n" \
    "  global_load_b128 v[gfA+4:gfA+7], %[at], s[40:41] offset:8192\n" \
    "  global_load_u8 v[gfA+8], %[id], s[50:51]\n" \
    ".endm\n" \
    ".macro GLF_STORE_KEYS\n" \
    "  v_and_or_b32 v246, %[ls], 0x8000, %[id]\n" \
    "  s_wait_loadcnt 0x0\n" \
    "  ds_store_b128 %[ls], v[gfA:gfA+3]\n" \
    "  ds_store_b128 %[ls], v[gfA+4:gfA+7] offset:4096\n" \
    "  ds_store_b8 v246, v[gfA+8] offset:8192\n" \
    ".endm\n" \
    ".macro GLF_FETCH_VALUES d\n" \
    "  GLF_PLACE \\d\n" \
    "  global_load_b128 v[gfA:gfA+3], %[at], s[40:41] offset:2048\n" \
    "  global_load_b128 v[gfA+4:gfA+7], %[at], s[40:41] offset:8192+2048\n" \
    "  global_load_b128 v[gfA+8:gfA+11], %[of], s[50:51] offset:32\n" \
    "  global_load_b128 v[gfA+12:gfA+15], %[of], s[50:51] offset:128+32\n" \
    ".endm\n" \
    /* The same as `eight_values`. */ \
    ".macro GLF_STORE_VALUES\n" \
    "  v_and_or_b32 v246, %[ls], 0x8000, %[to]\n" \
    "  s_wait_loadcnt 0x0\n" \
    "  .irp k, 0, 1\n" \
    "    .irp i, 0, 1, 2, 3\n" \
    "      v_pk_mul_f16 v[gfK+16+\\i], v[gfA+8+4*\\k+\\i], 0xe480 op_sel_hi:[1,0]\n" \
    "    .endr\n" \
    "    .irp i, 0, 1, 2, 3\n" \
    "      v_perm_b32 v[gfK+8*\\k+2*\\i], %[over], v[gfA+4*\\k+\\i], %[low]\n" \
    "      v_perm_b32 v[gfK+8*\\k+2*\\i+1], %[over], v[gfA+4*\\k+\\i], %[high]\n" \
    "    .endr\n" \
    "    .irp i, 0, 1, 2, 3, 4, 5, 6, 7\n" \
    "      v_pk_fma_f16 v[gfK+8*\\k+\\i], v[gfK+8*\\k+\\i], v[gfA+8+4*\\k+(\\i&3)], v[gfK+16+(\\i&3)]\n" \
    "    .endr\n" \
    "    ds_store_b128 v246, v[gfK+8*\\k:gfK+8*\\k+3] offset:16384+8192*\\k\n" \
    "    ds_store_b128 v246, v[gfK+8*\\k+4:gfK+8*\\k+7] offset:16384+8192*\\k+512\n" \
    "  .endr\n" \
    ".endm\n" \
    /* A block of keys; the scales of one (v248: where this half wave's begin); half a block of values, half h of eight. */ \
    ".macro GLF_KEYS b\n" \
    "  .irp i, 0, 1, 2, 3\n" \
    "    ds_load_b128 v[gfK+16*((\\b)&1)+4*\\i:gfK+16*((\\b)&1)+4*\\i+3], %[lr] offset:2048*(\\b)+512*\\i\n" \
    "  .endr\n" \
    ".endm\n" \
    ".macro GLF_KEY_SCALES b\n" \
    "  ds_load_b128 v[gfT+4*((\\b)&1):gfT+4*((\\b)&1)+3], v248 offset:8192+64*(\\b)\n" \
    ".endm\n" \
    ".macro GLF_VALUES h\n" \
    "  .irp i, 0, 1, 2, 3\n" \
    "    ds_load_b128 v[gfK+16*((\\h)&1)+4*\\i:gfK+16*((\\h)&1)+4*\\i+3], %[lr] offset:16384+2048*(\\h)+512*\\i\n" \
    "  .endr\n" \
    ".endm\n" \
    /* v (one value a query) to eight registers from `to` on: those of the queries this half wave has sums of. */ \
    ".macro GLF_SPREAD v, to\n" \
    "  v_permlane16_b32 v246, \\v, 0xfedcba98, %[sel] op_sel:[1,0]\n" \
    "  v_cndmask_b32_e64 v246, \\v, v246, %[upper]\n" \
    "  .irp i, 0, 1, 2, 3, 4, 5, 6, 7\n" \
    "    v_permlane16_b32 v[\\to+\\i], v246, 0x11111111*\\i, 0x11111111*\\i\n" \
    "  .endr\n" \
    ".endm\n" \
    /* Every sum times its query's factor, of eight from `by` on. */ \
    ".macro GLF_SCALE by\n" \
    "  .set gfi, 0\n" \
    "  .rept 32\n" \
    "    v_dual_mul_f32 v[gfS+gfi], v[\\by+(gfi&7)], v[gfS+gfi] :: v_dual_mul_f32 v[gfS+gfi+1], v[\\by+(gfi&7)+1], v[gfS+gfi+1]\n" \
    "    .set gfi, gfi+2\n" \
    "  .endr\n" \
    ".endm\n" \
    /* Keys 2 i and 2 i + 1 of block b from whole products to scores, in four steps: a number, x the query's scale, x the key's, the largest so far. */ \
    ".macro GLF_REFINE b, i, step\n" \
    "  .set gfc, gfC+8*(\\b)+2*(\\i)\n" \
    "  .if \\step == 0\n" \
    "    v_cvt_f32_i32_e32 v[gfc], v[gfc]\n" \
    "    v_cvt_f32_i32_e32 v[gfc+1], v[gfc+1]\n" \
    "  .elseif \\step == 1\n" \
    "    v_dual_mul_f32 v[gfc], v[gfc], v[147+2*((\\i)&1)] :: v_dual_mul_f32 v[gfc+1], v[147+2*((\\i)&1)], v[gfc+1]\n" \
    "  .elseif \\step == 2\n" \
    "    v_fma_mix_f32 v[gfc], v[gfc], v[gfT+4*((\\b)&1)+(\\i)], 0 op_sel_hi:[0,1,0]\n" \
    "    v_fma_mix_f32 v[gfc+1], v[gfc+1], v[gfT+4*((\\b)&1)+(\\i)], 0 op_sel:[0,1,0] op_sel_hi:[0,1,0]\n" \
    "  .elseif (\\b)+(\\i) == 0\n" \
    "    v_max3_num_f32 v244, v64, v[gfc], v[gfc+1]\n" \
    "  .else\n" \
    "    v_max3_num_f32 v244, v244, v[gfc], v[gfc+1]\n" \
    "  .endif\n" \
    ".endm\n" \
    /* The products of block b; between them block b - 1's become scores. */ \
    ".macro GLF_SCORE b\n" \
    "  .if (\\b) < 3\n" \
    "    s_wait_dscnt 0x5\n" \
    "  .else\n" \
    "    s_wait_dscnt 0x1\n" \
    "  .endif\n" \
    "  .irp i, 0, 1, 2, 3\n" \
    "    .if \\i == 0\n" \
    "      v_wmma_i32_16x16x16_iu8 v[gfC+8*(\\b):gfC+8*(\\b)+7], v[gfK+16*((\\b)&1):gfK+16*((\\b)&1)+1], v[gfQ:gfQ+1], 0 neg_lo:[1,1,0]\n" \
    "    .else\n" \
    "      v_wmma_i32_16x16x16_iu8 v[gfC+8*(\\b):gfC+8*(\\b)+7], v[gfK+16*((\\b)&1)+4*\\i:gfK+16*((\\b)&1)+4*\\i+1], v[gfQ+4*\\i:gfQ+4*\\i+1], v[gfC+8*(\\b):gfC+8*(\\b)+7] neg_lo:[1,1,0]\n" \
    "    .endif\n" \
    "    .if (\\b) > 0\n" \
    "      GLF_REFINE (\\b)-1, \\i, 0\n" \
    "      .if \\i > 0\n" \
    "        GLF_REFINE (\\b)-1, \\i-1, 2\n" \
    "      .endif\n" \
    "    .endif\n" \
    "    v_wmma_i32_16x16x16_iu8 v[gfC+8*(\\b):gfC+8*(\\b)+7], v[gfK+16*((\\b)&1)+4*\\i+2:gfK+16*((\\b)&1)+4*\\i+3], v[gfQ+4*\\i+2:gfQ+4*\\i+3], v[gfC+8*(\\b):gfC+8*(\\b)+7] neg_lo:[1,1,0]\n" \
    "    .if (\\b) > 0\n" \
    "      GLF_REFINE (\\b)-1, \\i, 1\n" \
    "      .if \\i > 0\n" \
    "        GLF_REFINE (\\b)-1, \\i-1, 3\n" \
    "      .endif\n" \
    "    .endif\n" \
    "  .endr\n" \
    "  .if (\\b) > 0\n" \
    "    GLF_REFINE (\\b)-1, 3, 2\n" \
    "    GLF_REFINE (\\b)-1, 3, 3\n" \
    "  .endif\n" \
    "  .if (\\b) < 2\n" \
    "    GLF_KEYS (\\b)+2\n" \
    "  .endif\n" \
    "  .if (\\b) < 3\n" \
    "    GLF_KEY_SCALES (\\b)+1\n" \
    "  .endif\n" \
    ".endm\n" \
    /* fresh 1: the sums start here. */ \
    ".macro GLF_VALUE h, fresh\n" \
    "  .if (\\h) < 7\n" \
    "    s_wait_dscnt 0x4\n" \
    "  .else\n" \
    "    s_wait_dscnt 0x0\n" \
    "  .endif\n" \
    "  .irp i, 0, 1, 2, 3\n" \
    "    .set gfs, gfS+32*((\\h)&1)+8*\\i\n" \
    "    .if \\fresh\n" \
    "      v_wmma_f32_16x16x16_f16 v[gfs:gfs+7], v[gfC+4*((\\h)/2):gfC+4*((\\h)/2)+3], v[gfK+16*((\\h)&1)+4*\\i:gfK+16*((\\h)&1)+4*\\i+3], 0\n" \
    "    .else\n" \
    "      v_wmma_f32_16x16x16_f16 v[gfs:gfs+7], v[gfC+4*((\\h)/2):gfC+4*((\\h)/2)+3], v[gfK+16*((\\h)&1)+4*\\i:gfK+16*((\\h)&1)+4*\\i+3], v[gfs:gfs+7]\n" \
    "    .endif\n" \
    "    .if \\i&1\n" \
    "      v_fma_mix_f32 v65, v[gfC+2*(\\h)+\\i/2], 1.0, v65 op_sel:[1,0,0] op_sel_hi:[1,0,0]\n" \
    "    .else\n" \
    "      v_fma_mix_f32 v65, v[gfC+2*(\\h)+\\i/2], 1.0, v65 op_sel_hi:[1,0,0]\n" \
    "    .endif\n" \
    "  .endr\n" \
    "  .if (\\h) < 6\n" \
    "    GLF_VALUES (\\h)+2\n" \
    "  .endif\n" \
    ".endm\n" \
    "  s_mov_b32 s43, 0\n" \
    "  s_mov_b32 s44, 1\n" \
    "  .irp i, 0, 1, 2, 3\n" \
    "    global_load_b128 v[gfQ+4*\\i:gfQ+4*\\i+3], %[lr], %[queries] offset:512*\\i\n" \
    "  .endr\n" \
    "  v_and_b32_e32 v246, 0xf0, %[lr]\n" \
    "  v_lshrrev_b32_e32 v246, 2, v246\n" \
    "  global_load_b32 v147, v246, %[queries] offset:2048\n" \
    "  .set gfi, 0\n" \
    "  .rept 32\n" \
    "    v_dual_mov_b32 v[gfW+gfi], 0 :: v_dual_mov_b32 v[gfW+gfi+1], 0\n" \
    "    .set gfi, gfi+2\n" \
    "  .endr\n" \
    "  v_mov_b32_e32 v64, %[least]\n" \
    "  v_mov_b32_e32 v65, 0\n" \
    "  v_mov_b32_e32 v249, %[least]\n" \
    "  v_mov_b32_e32 v250, 0\n" \
    "  GLF_FETCH_KEYS 0\n" \
    "  GLF_STORE_KEYS\n" \
    "  v_mov_b32_e32 v149, v147\n" \
    "  GLF_FETCH_VALUES 0\n" \
    "  GLF_STORE_VALUES\n" \
    "  GLF_FETCH_KEYS 1\n" \
    "  v_xor_b32_e32 %[ls], 0x8000, %[ls]\n" \
    "  s_wait_dscnt 0x0\n" \
    "  s_barrier_signal -1\n" \
    ".p2align 6\n" \
    ".Lglf_next_%=:\n" \
    /* The keys. What this thread stored for the next half stride, and read of the last one, is done. */ \
    "  s_barrier_wait -1\n" \
    "  s_wait_dscnt 0x0\n" \
    "  s_barrier_signal -1\n" \
    "  GLF_STORE_KEYS\n" \
    "  GLF_FETCH_VALUES 1\n" \
    "  s_add_co_i32 s46, %[key], 63\n" \
    "  s_cmp_ge_u32 s46, %[from]\n" \
    "  s_cselect_b32 s47, 1, 0\n" \
    "  s_cmp_le_u32 %[key], %[pos]\n" \
    "  s_cselect_b32 s47, s47, 0\n" \
    "  s_cmp_eq_u32 s47, 0\n" \
    "  s_cbranch_scc1 .Lglf_scored_%=\n" \
    "  v_lshrrev_b32_e32 v248, 4, %[lr]\n" \
    "  v_and_b32_e32 v248, 16, v248\n" \
    "  v_and_or_b32 v248, %[lr], 0x8000, v248\n" \
    "  GLF_KEYS 0\n" \
    "  GLF_KEYS 1\n" \
    "  GLF_KEY_SCALES 0\n" \
    "  .irp b, 0, 1, 2, 3\n" \
    "    GLF_SCORE \\b\n" \
    "  .endr\n" \
    "  s_wait_dscnt 0x0\n" \
    "  .irp step, 0, 1, 2\n" \
    "    .irp i, 0, 1, 2, 3\n" \
    "      GLF_REFINE 3, \\i, \\step\n" \
    "    .endr\n" \
    "  .endr\n" \
    "  s_cmp_lt_u32 %[key], %[from]\n" \
    "  s_cbranch_scc1 .Lglf_edge_%=\n" \
    "  s_cmp_le_u32 s46, %[pos]\n" \
    "  s_cbranch_scc1 .Lglf_inside_%=\n" \
    ".Lglf_edge_%=:\n" /* some of the keys are not this row's */ \
    "  s_sub_co_i32 s48, %[key], %[from]\n" \
    "  s_sub_co_i32 s49, %[pos], %[from]\n" \
    "  s_wait_alu depctr_sa_sdst(0)\n" \
    "  v_mov_b32_e32 v248, 0xff800000\n" \
    "  v_lshrrev_b32_e32 v244, 5, %[lr]\n" \
    "  v_and_b32_e32 v244, 8, v244\n" \
    "  v_add_nc_u32_e32 v244, s48, v244\n" \
    "  .irp b, 0, 1, 2, 3\n" \
    "    .irp i, 0, 1, 2, 3, 4, 5, 6, 7\n" \
    "      v_add_nc_u32_e32 v246, 16*\\b+\\i, v244\n" \
    "      v_cmp_lt_u32_e64 s[50+\\i], s49, v246\n" \
    "    .endr\n" \
    "    s_wait_alu depctr_va_sdst(0)\n" \
    "    .irp i, 0, 1, 2, 3, 4, 5, 6, 7\n" \
    "      v_cndmask_b32_e64 v[gfC+8*\\b+\\i], v[gfC+8*\\b+\\i], v248, s[50+\\i]\n" \
    "    .endr\n" \
    "  .endr\n" \
    "  v_max3_num_f32 v244, v64, v[gfC], v[gfC+1]\n" \
    "  .set gfi, 2\n" \
    "  .rept 11\n" \
    "    v_max3_num_f32 v244, v244, v[gfC+gfi], v[gfC+gfi+1]\n" \
    "    .set gfi, gfi+2\n" \
    "  .endr\n" \
    ".Lglf_inside_%=:\n" \
    "  v_max3_num_f32 v245, v[gfC+24], v[gfC+25], v[gfC+26]\n" \
    "  v_max3_num_f32 v246, v[gfC+27], v[gfC+28], v[gfC+29]\n" \
    "  v_max3_num_f32 v244, v244, v[gfC+30], v[gfC+31]\n" \
    "  s_delay_alu instid0(VALU_DEP_1)\n" \
    "  v_max3_num_f32 v244, v244, v245, v246\n" \
    "  s_delay_alu instid0(VALU_DEP_1)\n" \
    "  v_permlanex16_b32 v246, v244, %[sel], 0xfedcba98 op_sel:[1,0]\n" \
    "  s_delay_alu instid0(VALU_DEP_1)\n" \
    "  v_max_num_f32_e32 v247, v244, v246\n" \
    "  s_cmp_lg_u32 s44, 0\n" \
    "  s_cbranch_scc1 .Lglf_steady_%=\n" \
    "  v_cmp_neq_f32_e32 vcc_lo, v247, v64\n" \
    "  s_cbranch_vccz .Lglf_steady_%=\n" \
    "  v_sub_f32_e32 v244, v64, v247\n" \
    "  v_exp_f32_e32 v244, v244\n" \
    "  v_mul_f32_e32 v65, v65, v244\n" \
    "  GLF_SPREAD v244, gfK\n" \
    "  GLF_SCALE gfK\n" \
    ".Lglf_steady_%=:\n" \
    "  v_mov_b32_e32 v64, v247\n" \
    "  v_mov_b32_e32 v245, v247\n" \
    "  .set gfi, 0\n" \
    "  .rept 8\n" \
    "    v_dual_sub_f32 v[gfC+gfi], v[gfC+gfi], v247 :: v_dual_subrev_f32 v[gfC+gfi+1], v247, v[gfC+gfi+1]\n" \
    "    v_dual_sub_f32 v[gfC+gfi+2], v[gfC+gfi+2], v245 :: v_dual_subrev_f32 v[gfC+gfi+3], v245, v[gfC+gfi+3]\n" \
    "    .set gfi, gfi+4\n" \
    "  .endr\n" \
    "  .set gfi, 0\n" \
    "  .rept 32\n" \
    "    v_exp_f32_e32 v[gfC+gfi], v[gfC+gfi]\n" \
    "    .set gfi, gfi+1\n" \
    "  .endr\n" \
    "  .set gfi, 0\n" \
    "  .rept 16\n" \
    "    v_fma_mixlo_f16 v[gfC+gfi], v[gfC+2*gfi], 1.0, 0\n" \
    "    v_fma_mixhi_f16 v[gfC+gfi], v[gfC+2*gfi+1], 1.0, 0\n" \
    "    .set gfi, gfi+1\n" \
    "  .endr\n" \
    ".Lglf_scored_%=:\n" \
    /* The values. */ \
    "  s_barrier_wait -1\n" \
    "  s_wait_dscnt 0x0\n" \
    "  s_cmp_eq_u32 %[left], 1\n" \
    "  s_cbranch_scc1 .Lglf_last_%=\n" \
    "  s_barrier_signal -1\n" \
    ".Lglf_last_%=:\n" \
    "  GLF_STORE_VALUES\n" \
    "  GLF_FETCH_KEYS 2\n" \
    "  s_cmp_eq_u32 s47, 0\n" \
    "  s_cbranch_scc1 .Lglf_done_%=\n" \
    "  GLF_VALUES 0\n" \
    "  GLF_VALUES 1\n" \
    "  s_cmp_eq_u32 s44, 0\n" \
    "  s_cbranch_scc1 .Lglf_going_%=\n" \
    "  GLF_VALUE 0, 1\n" \
    "  GLF_VALUE 1, 1\n" \
    "  s_mov_b32 s44, 0\n" \
    "  s_branch .Lglf_more_%=\n" \
    ".Lglf_going_%=:\n" \
    "  GLF_VALUE 0, 0\n" \
    "  GLF_VALUE 1, 0\n" \
    ".Lglf_more_%=:\n" \
    "  .irp h, 2, 3, 4, 5, 6, 7\n" \
    "    GLF_VALUE \\h, 0\n" \
    "  .endr\n" \
    "  s_add_co_i32 s46, %[key], 64\n" \
    "  s_and_b32 s48, s46, %[span]\n" \
    "  s_cbranch_scc0 .Lglf_fold_%=\n" \
    "  s_cmp_le_u32 s46, %[pos]\n" \
    "  s_cbranch_scc1 .Lglf_done_%=\n" \
    ".Lglf_fold_%=:\n" /* the end of a span: what `finish` does with its partial result */ \
    "  v_permlanex16_b32 v244, v65, %[sel], 0xfedcba98 op_sel:[1,0]\n" \
    "  v_max_num_f32_e32 v163, v249, v64\n" \
    "  v_add_f32_e32 v65, v65, v244\n" \
    "  v_sub_f32_e32 v244, v249, v163\n" \
    "  v_sub_f32_e32 v248, v64, v163\n" \
    "  v_exp_f32_e32 v244, v244\n" \
    "  v_exp_f32_e32 v248, v248\n" \
    "  v_mov_b32_e32 v249, v163\n" \
    "  v_mul_f32_e32 v65, v65, v248\n" \
    "  v_fma_f32 v250, v250, v244, v65\n" \
    "  GLF_SPREAD v248, gfK\n" \
    "  GLF_SPREAD v244, gfK+9\n" \
    "  GLF_SCALE gfK\n" \
    "  .set gfi, 0\n" \
    "  .rept 64\n" \
    "    v_fma_f32 v[gfW+gfi], v[gfW+gfi], v[gfK+9+(gfi&7)], v[gfS+gfi]\n" \
    "    .set gfi, gfi+1\n" \
    "  .endr\n" \
    "  v_mov_b32_e32 v64, %[least]\n" \
    "  v_mov_b32_e32 v65, 0\n" \
    "  s_mov_b32 s44, 1\n" \
    ".Lglf_done_%=:\n" \
    "  v_xor_b32_e32 %[lr], 0x8000, %[lr]\n" \
    "  v_xor_b32_e32 %[ls], 0x8000, %[ls]\n" \
    "  s_add_co_i32 %[key], %[key], 64\n" \
    "  s_add_co_i32 %[left], %[left], -1\n" \
    "  s_wait_alu depctr_sa_sdst(0)\n" \
    "  s_cmp_lg_u32 %[left], 0\n" \
    "  s_cbranch_scc1 .Lglf_next_%=\n" \
    ".irp m, PLACE, FETCH_KEYS, STORE_KEYS, FETCH_VALUES, STORE_VALUES, KEYS, KEY_SCALES, VALUES, SPREAD, SCALE, REFINE, SCORE, VALUE\n" \
    "  .purgem GLF_\\m\n" \
    ".endr\n"

// Eight rows of a prompt, whose keys are all in the caches. Here a wave is a row's 16 queries, and all read the keys and
// values from shared memory, which holds those of this stride of 64 and of the next: they come from the cache once for eight
// rows, not for four, which counts once a row has many keys. A thread stores its part of the half stride after the next one
// before it computes, so a group's waves may be half a stride apart.
// Two groups fit a WGP, and each then has one of the two halves of its shared memory to itself.
__device__ __forceinline__ void fold_eight(const u8* __restrict__ queries, const u8* __restrict__ cache, const u8* __restrict__ scales, const Row* rows, const Span* spans,
                                           const float* __restrict__ gates, u8* __restrict__ x, u8* __restrict__ xs, FoldPush pc) {
    __shared__ __align__(16) char stage[4 * 16384];
    unsigned tid = threadIdx.x;
    const unsigned kv_head = blockIdx.y;
    const Span span = spans[blockIdx.x];
    const unsigned count = uniform(span.rows), first = uniform(span.row);
    const bool present = tid >> 5 < count;
    const unsigned row = uniform(first + (present ? tid >> 5 : 0u)), at = uniform(rows[row].pos);
    // A wave without a row takes part in no stride: none has keys from ~0 to 0.
    const unsigned pos = present ? at : 0u, from = !present ? ~0u : pc.window != 0u && at + 1u > pc.window ? at + 1u - pc.window : 0u;
    unsigned key = uniform(span.key), left = uniform(span.end) - key + 63u >> 6;
    const size_t place = (size_t)uniform(span.slot) * pc.slot_blocks + kv_head * pc.head_blocks;
    const unsigned shared = (unsigned)(size_t)(__attribute__((address_space(3))) char*)stage;
    unsigned read = shared + (tid & 31u) * 16u, write = shared + tid * 16u;
    F32x8 whole[8];
    float top, total;
    asm volatile(GLIMMER_FOLD_LOOP
        : "=&{v[0:7]}"(whole[0]), "=&{v[8:15]}"(whole[1]), "=&{v[16:23]}"(whole[2]), "=&{v[24:31]}"(whole[3]), "=&{v[32:39]}"(whole[4]), "=&{v[40:47]}"(whole[5]),
          "=&{v[48:55]}"(whole[6]), "=&{v[56:63]}"(whole[7]), "=&{v249}"(top), "=&{v250}"(total),
          [key] "+&s"(key), [left] "+&s"(left), [lr] "+&v"(read), [ls] "+&v"(write)
        : [own] "s"(cache + place * kBlock), [scales] "s"(scales + place * kScales), [queries] "s"(queries + ((size_t)row * 2u + kv_head) * 4096u),
          [from] "s"(from), [pos] "s"(pos), [ring] "s"(pc.block_mask * kBlock), [span] "s"((1u << uniform(span.shift)) - 1u),
          [sel] "s"(0x76543210u), [upper] "s"(0xffff0000u), [least] "s"(-3.4e38f), [over] "s"(0x64646464u), [low] "s"(0x04010400u), [high] "s"(0x04030402u),
          // This thread's place in a stride's keys and in the scales, its number, and where its values go.
          [at] "v"((tid >> 7) * kBlock + (tid & 127u) * 16u), [of] "v"((tid >> 7) * kScales + (tid & 16u)), [id] "v"(tid), [to] "v"((tid >> 5) * 1024u + (tid & 31u) * 16u)
        : "memory", "scc", "vcc", "s40", "s41", "s42", "s43", "s44", "s46", "s47", "s48", "s49", "s50", "s51", "s52", "s53", "s54", "s55", "s56", "s57", "v64", "v65", GLIMMER_V10(7), GLIMMER_V10(8), GLIMMER_V10(9), GLIMMER_V10(10),
          GLIMMER_V10(11), GLIMMER_V10(12), GLIMMER_V10(13), GLIMMER_V10(14), "v150", "v151", "v152", "v153", "v154", "v155", "v156", "v157", "v163", "v164", "v165", "v166", "v167", "v168", "v169", GLIMMER_V10(17), GLIMMER_V10(18), GLIMMER_V10(19), GLIMMER_V10(20),
          GLIMMER_V10(21), GLIMMER_V10(22), "v66", "v67", "v68", "v69", GLIMMER_V10(23), "v240", "v241", "v242", "v243", "v244", "v245", "v246", "v247", "v248");
    float (*y)[2048] = (float (*)[2048])stage;
    // The slowest wave has read the last stride.
    arrive();
    await();
    asm volatile("" : "+v"(tid)); // what follows from it is not to be kept over the loop, which has the registers
    const unsigned wave = tid >> 5, half = tid >> 4 & 1u, j = tid & 15u;
    if (wave < count) {
        const float part = __builtin_amdgcn_rcpf(total), mine = half ? near<8>(part) : part; // lanes 0-7: this half's queries
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const float by = pick(mine, i);
            #pragma unroll
            for (unsigned s = 0; s < 8; ++s) y[wave][(half * 8u + i) * 128u + s * 16u + j] = __fmul_rn(whole[s][i], by);
        }
    }
    arrive();
    await();
    put_sums(y, count, first, kv_head, gates, x, xs, pc.tiles);
}

// Accepted rows' keys and values from the records of the last pass to the caches. grid = {accepted, layers}, 256 threads.
struct Kept { unsigned row, pos, slot, first; };
struct CommitPush { unsigned record_rows, slots, window_blocks, context_blocks; }; // blocks of a K/V head in a sliding and a global layer
__device__ __forceinline__ void commit(const u8* records, u8* sliding, u8* sliding_scales, u8* global, u8* global_scales, const Kept* kept, CommitPush pc) {
    const unsigned kv_head = threadIdx.x >> 7, d = threadIdx.x & 127u, layer = blockIdx.y;
    const Kept k = kept[blockIdx.x];
    const bool all = (layer & 3u) == 3u;
    const unsigned blocks = all ? pc.context_blocks : pc.window_blocks, index = all ? layer >> 2 : layer - (layer >> 2), at = k.pos & 15u;
    const size_t own = (((size_t)index * pc.slots + k.slot) * 2u + kv_head) * blocks + (all ? k.pos >> 4 : (k.pos >> 4) & (blocks - 1u));
    const u8* from = records + (((size_t)layer * pc.record_rows + k.row) * 2u + kv_head) * 512u;
    u8 *to = (all ? global : sliding) + own * kBlock, *scales = (all ? global_scales : sliding_scales) + own * kScales;
    to[kValues + (d >> 5) * 512u + ((at >> 3) * 16u + (d & 15u)) * 16u + (d >> 4 & 1u) * 8u + (at & 7u)] = from[128u + d];
    if (d < 16u) *(uint2*)(to + (d >> 2) * 512u + ((d & 1u) * 16u + at) * 16u + (d >> 1 & 1u) * 8u) = *(const uint2*)(from + d * 8u);
    if (d < 2u) *(unsigned short*)(scales + d * 32u + at * 2u) = *(const unsigned short*)(from + 256u + d * 2u);
}

// ---- the head --------------------------------------------------------------------------------------------------------------

struct HeadPush { unsigned tiles, rows, vocab, blocks, keep; };

// The best of a block's 128 vocabulary rows for each row of the pass, to best[row][block], and with pc.keep every logit to
// logits[row][blocks x 128]. grid = {tiles / TILES, blocks}, 256 threads.
template <unsigned TILES>
__device__ __forceinline__ void head(const u8* w, const u8* x, const u8* xs, float2* best, float* logits, HeadPush pc) {
    __shared__ unsigned stage[2][TILES][1024];
    const unsigned tid = threadIdx.x, lane = tid & 31u, half = lane >> 4, j = lane & 15u, wave = tid >> 5;
    const unsigned first = blockIdx.x * TILES, panel = blockIdx.y * 8u + wave;
    float F[TILES][8];
    product<TILES>(w, x, xs, kWidth / 256u, pc.tiles, first, panel, stage, F);
    if (pc.keep) for (unsigned t = 0; t < TILES; ++t) {
        const unsigned row = (first + t) * 16u + j;
        float4* to = (float4*)(logits + (size_t)row * pc.blocks * 128u + panel * 16u + half * 8u);
        if (row >= pc.rows) continue;
        to[0] = make_float4(F[t][0], F[t][1], F[t][2], F[t][3]);
        to[1] = make_float4(F[t][4], F[t][5], F[t][6], F[t][7]);
    }
    float2 (*tops)[TILES][32] = (float2 (*)[TILES][32])stage;
    __syncthreads();
    #pragma unroll
    for (unsigned t = 0; t < TILES; ++t) {
        float value = -__builtin_inff();
        unsigned id = 0u;
        for (unsigned i = 0; i < 8; ++i) {
            const unsigned token = panel * 16u + half * 8u + i;
            if (token < pc.vocab && F[t][i] > value) { value = F[t][i]; id = token; }
        }
        tops[wave][t][lane] = make_float2(value, __uint_as_float(id));
    }
    __syncthreads();
    if (wave >= TILES) return; // wave t: tile t, a row for each two lanes
    float value = -__builtin_inff();
    unsigned id = 0u;
    for (unsigned k = 0; k < 16; ++k) {
        const float2 c = tops[k >> 1][wave][(k & 1u) * 16u + j];
        if (c.x > value) { value = c.x; id = __float_as_uint(c.y); }
    }
    const unsigned row = (first + wave) * 16u + j;
    if (half == 0u && row < pc.rows) best[(size_t)row * pc.blocks + blockIdx.y] = make_float2(value, __uint_as_float(id));
}

// The best of a row's blocks. out[row] = (token, its raw logit); no token if a block of the chain ran before its turn.
// grid = rows, 256 threads.
__device__ __forceinline__ void best_token(const float2* best, unsigned* out, const unsigned* chain, unsigned blocks) {
    __shared__ float2 tops[256];
    const unsigned tid = threadIdx.x, row = blockIdx.x;
    float value = -__builtin_inff();
    unsigned id = 0u;
    for (unsigned b = tid; b < blocks; b += 256u) {
        const float2 c = best[(size_t)row * blocks + b];
        const unsigned token = __float_as_uint(c.y);
        if (c.x > value) { value = c.x; id = token; }
    }
    #pragma unroll
    for (unsigned step = 128u; step != 0u; step >>= 1) {
        tops[tid] = make_float2(value, __uint_as_float(id));
        __syncthreads();
        if (tid < step) {
            const float2 c = tops[tid + step];
            const unsigned token = __float_as_uint(c.y);
            if (c.x > value || (c.x == value && token < id)) { value = c.x; id = token; }
        }
        __syncthreads();
    }
    if (tid == 0u) *(uint2*)(out + row * 2u) = make_uint2(__hip_atomic_load(chain + 2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) ? ~0u : id, __float_as_uint(value));
}

// How many threads of the workgroup's have `n` of something, in all: every thread gets the sum. Two barriers.
__device__ __forceinline__ unsigned group_total(unsigned* total, unsigned n) {
    if (threadIdx.x == 0u) *total = 0u;
    __syncthreads();
    if (n) atomicAdd(total, n);
    __syncthreads();
    const unsigned sum = *total;
    __syncthreads();
    return sum;
}

// A bound that at least `want` of the group's values reach, and few more: halves the range from `low`, which that many reach,
// to `high` until it fits or 40 halvings show that many values are equal.
template <typename F> __device__ __forceinline__ float bound_for(unsigned* total, float low, float high, unsigned want, unsigned most, F count) {
    #pragma nounroll
    for (unsigned step = 0; step < 40u; ++step) {
        const float mid = 0.5f * low + 0.5f * high;
        const unsigned n = group_total(total, count(mid));
        if (n >= want) low = mid; else high = mid;
        if (n >= want && n <= most) break;
    }
    return low;
}

// A row's `want` largest logits and a few more, for the host to sample from: list[row] = {count, 0}, then (logit, token) in
// no order. A count above `room` says that the list is not complete, and the host reads the row instead.
// grid = rows, 256 threads.
struct TopPush { unsigned blocks, vocab, want, room; };
__device__ __forceinline__ void top_list(const float2* best, const float* logits, float2* list, TopPush pc) {
    constexpr unsigned kMost = 2048u, kMine = 8u; // values held at a time; a thread's blocks
    __shared__ float2 found[kMost];
    __shared__ unsigned short wide[kMine * 256u];
    __shared__ unsigned total[3];
    __shared__ float range[8][2];
    const unsigned tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5, row = blockIdx.x;
    float mine[kMine], low = __builtin_inff(), high = -__builtin_inff();
    #pragma unroll
    for (unsigned i = 0; i < kMine; ++i) {
        const unsigned b = i * 256u + tid;
        const float v = b < pc.blocks ? best[(size_t)row * pc.blocks + b].x : -__builtin_inff();
        mine[i] = v;
        if (b < pc.blocks) low = fminf(low, v);
        high = fmaxf(high, v);
    }
    high = half_max(high); high = fmaxf(high, across(high));
    low = -half_max(-low); low = fminf(low, across(low));
    if (lane == 0u) { range[wave][0] = low; range[wave][1] = high; }
    if (tid == 0u) total[1] = total[2] = 0u;
    __syncthreads();
    for (unsigned k = 0; k < 8; ++k) { low = fminf(low, range[k][0]); high = fmaxf(high, range[k][1]); }
    // The row's `want` largest logits lie in blocks whose best reaches a bound that `want` blocks' bests reach.
    const float bound = bound_for(total, low, high, pc.want, pc.want + pc.want / 4u, [&](float v) {
        unsigned n = 0u;
        for (unsigned i = 0; i < kMine; ++i) n += mine[i] >= v ? 1u : 0u;
        return n;
    });
    unsigned at = 0u;
    for (unsigned i = 0; i < kMine; ++i) if (i * 256u + tid < pc.blocks && mine[i] >= bound) wide[atomicAdd(&total[1], 1u)] = (unsigned short)(i * 256u + tid);
    __syncthreads();
    const unsigned blocks = total[1];
    #pragma nounroll
    for (unsigned k = wave; k < blocks; k += 8u) {
        const unsigned token = (unsigned)wide[k] * 128u + lane * 4u;
        const float4 v = *(const float4*)(logits + (size_t)row * pc.blocks * 128u + token);
        const float four[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) if (four[i] >= bound && token + i < pc.vocab) {
            at = atomicAdd(&total[2], 1u);
            if (at < kMost) found[at] = make_float2(four[i], __uint_as_float(token + i));
        }
    }
    __syncthreads();
    const unsigned have = total[2];
    float2* out = list + (size_t)row * (pc.room + 1u);
    if (have > kMost) {
        if (tid == 0u) out[0] = make_float2(__uint_as_float(~0u), 0.0f);
        return;
    }
    float least = bound;
    if (have > pc.room) least = bound_for(total, bound, high, pc.want, pc.room, [&](float v) {
        unsigned n = 0u;
        for (unsigned k = tid; k < have; k += 256u) n += found[k].x >= v ? 1u : 0u;
        return n;
    });
    if (tid == 0u) total[1] = 0u;
    __syncthreads();
    #pragma nounroll
    for (unsigned k = tid; k < have; k += 256u) {
        const float2 c = found[k];
        if (c.x < least) continue;
        at = atomicAdd(&total[1], 1u);
        if (at < pc.room) out[1u + at] = c;
    }
    __syncthreads();
    if (tid == 0u) out[0] = make_float2(__uint_as_float(total[1]), 0.0f);
}

// ---- the block drafter -----------------------------------------------------------------------------------------------------

// Meta's drafter for the model (DFlash2): five layers of the same shape, but with 8 K/V heads and a small convolution before
// and after each half. It fills in a block of 16 positions at once, the last token and 15 masks. A block's rows see each
// other and the 2,032 positions before the block, whose keys and values come from the model's residual stream at five depths
// (the taps). A tile of a draft pass is one text's block. Only the model decides what is accepted, so rounding is free here.

constexpr unsigned kDraftKv = 8u, kDraftHeads = 32u, kDraftParts = 16u, kMix = 1664u; // kMix: 2 convolutions x 2 taps x 416 groups of 16 columns

// The taps of a pass's rows as the drafter's first product's input, 5 x 6,656 wide. grid = {rows, 5}, 416 threads.
struct GatherPush { unsigned tiles, tap_rows; };
__device__ __forceinline__ void draft_input(const float* taps, const Kept* kept, u8* x, u8* xs, GatherPush pc) {
    const unsigned tid = threadIdx.x, row = blockIdx.x, tap = blockIdx.y;
    float v[16];
    load_group(taps + ((size_t)tap * pc.tap_rows + kept[row].row) * kWidth + (tid >> 4) * 256u + group_column(tid & 15u), v);
    put_group(v, x, xs, tap * 26u + (tid >> 4), pc.tiles, row);
}

// 16 values of a row through one of the block's convolutions: over the row and the one before it, with weights base + dyn.
__device__ __forceinline__ void mixed(const float* x, const float* dyn, const float* base, unsigned side, unsigned row, unsigned column, float (&v)[16]) {
    float before[16], b0[16], b1[16];
    load_group(x + (size_t)row * kWidth + column, v);
    if (row & 15u) load_group(x + (size_t)(row - 1u) * kWidth + column, before);
    else for (unsigned i = 0; i < 16; ++i) before[i] = 0.0f;
    load_group(base + side * 2u * kWidth + column, b0);
    load_group(base + (side * 2u + 1u) * kWidth + column, b1);
    const float* d = dyn + (size_t)row * kMix + side * 832u + column / 16u;
    const float2 d0 = *(const float2*)d, d1 = *(const float2*)(d + 416);
    for (unsigned i = 0; i < 16; ++i) v[i] = fmaf(b0[i] + (i < 8u ? d0.x : d0.y), v[i], (b1[i] + (i < 8u ? d1.x : d1.y)) * before[i]);
}

// h += the last product's rows through the second convolution (pc.add), then x = norm(h) x weight, as floats for the first
// convolution and quantized for the product that makes its weights. grid = rows, 416 threads.
struct DraftNormPush { unsigned tiles; float eps; unsigned add; };
__device__ __forceinline__ void draft_norm(float* h, const float* y, const float* dyn, const float* base, const float* weight, float* x, u8* xq, u8* xs, DraftNormPush pc) {
    __shared__ float sums[kWidth / 512u];
    const unsigned tid = threadIdx.x, row = blockIdx.x, column = (tid >> 4) * 256u + group_column(tid & 15u);
    float v[16], a[16], ss = 0.0f;
    load_group(h + (size_t)row * kWidth + column, v);
    if (pc.add) {
        mixed(y, dyn, base, 1u, row, column, a);
        for (unsigned i = 0; i < 16; ++i) v[i] += a[i];
        store_group(h + (size_t)row * kWidth + column, v);
    }
    for (unsigned i = 0; i < 16; ++i) ss = fmaf(v[i], v[i], ss);
    load_group(weight + column, a);
    const float inverse = inverse_rms(ss, sums, pc.eps);
    for (unsigned i = 0; i < 16; ++i) v[i] = v[i] * inverse * a[i];
    store_group(x + (size_t)row * kWidth + column, v);
    put_group(v, xq, xs, tid >> 4, pc.tiles, row);
}

// The first convolution's output as the next product's input. grid = rows, 416 threads.
__device__ __forceinline__ void draft_mix(const float* x, const float* dyn, const float* base, u8* xq, u8* xs, unsigned tiles) {
    const unsigned tid = threadIdx.x;
    float v[16];
    mixed(x, dyn, base, 0u, blockIdx.x, (tid >> 4) * 256u + group_column(tid & 15u), v);
    put_group(v, xq, xs, tid >> 4, tiles, blockIdx.x);
}

// A layer's q (32 heads), k and v (8 heads each) rows for blocks of drafts; or, with pc.layer ~0, all layers' k and v rows
// for tokens of the text, which go to the drafter's caches. `places` has each row's position and slot.
// queries: [text][head] 4,096 bytes as in the model's layers, j a row of the block; own: [text][K/V head] a block of 16 keys
// and values with its scales behind it. grid = {tiles / TILES, 48} or {tiles / TILES, 80}, 256 threads.
struct DraftFrontPush { unsigned tiles, rows; float eps, query_scale; unsigned layer, slots, head_blocks; };
template <unsigned TILES>
__device__ __forceinline__ void draft_front(const u8* w, const u8* x, const u8* xs, const Kept* places, const float* q_norm, const float* k_norm, const float2* fine,
                                            const float2* coarse, u8* queries, u8* own, u8* cache, u8* scales, DraftFrontPush pc) {
    __shared__ unsigned stage[2][TILES][1024];
    const unsigned lane = threadIdx.x & 31u, wave = threadIdx.x >> 5, half = lane >> 4, j = lane & 15u, first = blockIdx.x * TILES;
    const bool text = pc.layer == ~0u;
    const unsigned layer = text ? blockIdx.y / 16u : pc.layer, head = text ? 32u + blockIdx.y % 16u : blockIdx.y, kv_head = head & 7u;
    float F[TILES][8];
    product<TILES>(w, x, xs, kWidth / 256u, pc.tiles, first, layer * 384u + head * 8u + wave, stage, F);
    const bool query = head < 32u, value = head >= 40u;
    if (!value) {
        unsigned pos[TILES];
        for (unsigned t = 0; t < TILES; ++t) {
            const unsigned row = (first + t) * 16u + j;
            pos[t] = row < pc.rows ? places[row].pos : 0u;
        }
        norm_and_turn<TILES>(F, (float (*)[TILES][16])stage, (query ? q_norm : k_norm) + layer * kHead, pos, true, fine, coarse, pc.eps);
    }
    float scale[TILES];
    row_scales<TILES>(F, (float (*)[TILES][16])stage, scale);
    #pragma unroll
    for (unsigned t = 0; t < TILES; ++t) {
        const unsigned row = (first + t) * 16u + j;
        if (row >= pc.rows) continue;
        uint2 bytes = eight_bytes(F[t], scale[t]);
        if (query) {
            put_query(queries + ((size_t)(first + t) * kDraftHeads + head) * 4096u, j, bytes, scale[t] * pc.query_scale);
            continue;
        }
        if (value) bytes = make_uint2(bytes.x ^ 0x80808080u, bytes.y ^ 0x80808080u);
        if (!text) {
            u8* to = own + ((size_t)(first + t) * kDraftKv + kv_head) * kOwn;
            put_row(to, to + kBlock, value, j, bytes, scale[t]);
            continue;
        }
        const Kept r = places[row];
        const size_t block = (((size_t)layer * pc.slots + r.slot) * kDraftKv + kv_head) * pc.head_blocks + (r.pos >> 4 & (pc.head_blocks - 1u));
        put_row(cache + block * kBlock, scales + block * kScales, value, r.pos & 15u, bytes, scale[t]);
    }
}

// Four heads' 16 rows of a block against one K/V head's keys, every 16th block of 16 of them. grid = {texts, 8 K/V heads x 16
// parts}, 128 threads: a wave is a head. Partial results as in `attention`, [text][head][part], with rows for queries.
struct DraftAttentionPush { unsigned window, layer, slots, head_blocks; };
__device__ __forceinline__ void draft_attention(const u8* __restrict__ queries, const u8* __restrict__ own, const u8* __restrict__ cache, const u8* __restrict__ scales,
                                                const Kept* places, u8* __restrict__ partials, DraftAttentionPush pc) {
    __shared__ Staged stage[2];
    const unsigned tid = threadIdx.x, lane = tid & 31u, half = lane >> 4, j = lane & 15u, wave = tid >> 5, text = blockIdx.x, kv_head = blockIdx.y / kDraftParts, part = blockIdx.y % kDraftParts;
    const unsigned pos = uniform(places[text * 16u].pos), slot = uniform(places[text * 16u].slot);
    const unsigned seen = uniform(places[text * 16u].first), near_enough = pos > pc.window ? pos - pc.window : 0u, from = seen > near_enough ? seen : near_enough;
    const unsigned old = pos == 0u ? 0u : ((pos - 1u) >> 4) - (from >> 4) + 1u, count = old + 1u;
    const size_t place = (((size_t)pc.layer * pc.slots + slot) * kDraftKv + kv_head) * pc.head_blocks;
    const u8* mine = own + ((size_t)text * kDraftKv + kv_head) * kOwn;
    const u8* asked = queries + ((size_t)text * kDraftHeads + kv_head * 4u + wave) * 4096u;
    const float query_scale = *(const float*)(asked + 2048u + j * 4u);
    uint4 q[4];
    for (unsigned p = 0; p < 4; ++p) q[p] = load4(asked + p * 512u + lane * 16u);
    // Block n of those the rows see: the text's, then the draft's own.
    const auto part_at = [&](unsigned n, bool value) {
        const size_t at = place + ((from >> 4) + n & (pc.head_blocks - 1u));
        return n < old ? part_of(cache + at * kBlock, scales + at * kScales, value) : part_of(mine, mine + kBlock, value);
    };
    F32x8 sum[8];
    for (unsigned s = 0; s < 8; ++s) sum[s] = F32x8{};
    float top = -3.4e38f, total = 0.0f;
    Part keys, values;
    #pragma nounroll
    for (unsigned n = part, turn = 0u; n < count; n += kDraftParts, turn ^= 1u) {
        const unsigned base = (from >> 4) + n;
        if (n == part) { // the first block; later ones are on their way
            keys = part_at(n, false);
            values = part_at(n, true);
            stage_keys(stage[0], keys);
            stage_values(stage[0], values);
        }
        const unsigned next = n + kDraftParts;
        if (next < count) {
            keys = part_at(next, false);
            values = part_at(next, true);
        }
        __syncthreads();
        float score[8];
        F16x8 weight;
        I32x8 dot = {};
        #pragma unroll
        for (unsigned p = 0; p < 4; ++p) add_dots(dot, stage[turn].keys[p][lane], q[p]);
        const F32x8 v = scores(dot, query_scale, stage[turn].scales[half]);
        for (unsigned i = 0; i < 8; ++i) {
            const unsigned at = base * 16u + half * 8u + i;
            score[i] = n < old && (at < from || at >= pos) ? -__builtin_inff() : v[i];
        }
        float grown = top;
        for (unsigned i = 0; i < 8; ++i) grown = fmaxf(grown, score[i]);
        grown = fmaxf(grown, across(grown));
        const float by = exp2_fast(top - grown), turned = half ? near<8>(by) : by;
        total *= by;
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const float f = pick(turned, i);
            for (unsigned s = 0; s < 8; ++s) sum[s][i] *= f;
        }
        top = grown;
        for (unsigned i = 0; i < 8; ++i) {
            weight[i] = (_Float16)exp2_fast(score[i] - top);
            total += (float)weight[i];
        }
        #pragma unroll
        for (unsigned s = 0; s < 8; ++s) sum[s] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(weight, as_halves(stage[turn].values[s][lane]), sum[s]);
        __syncthreads();
        if (next < count) {
            stage_keys(stage[turn ^ 1u], keys);
            stage_values(stage[turn ^ 1u], values);
        }
    }
    total += across(total);
    u8* out = partials + (((size_t)text * kDraftHeads + kv_head * 4u + wave) * kDraftParts + part) * kPartial;
    for (unsigned s = 0; s < 8; ++s) {
        float4* to = (float4*)(out + s * 1024u + lane * 32u);
        to[0] = make_float4(sum[s][0], sum[s][1], sum[s][2], sum[s][3]);
        to[1] = make_float4(sum[s][4], sum[s][5], sum[s][6], sum[s][7]);
    }
    if (half == 0u) *(float2*)(out + 8192u + j * 8u) = make_float2(top, total);
}

// Two heads of a block: their parts together, quantized as the output product's input. grid = {texts, 16}, 512 threads.
__device__ __forceinline__ void draft_finish(const u8* partials, u8* x, u8* xs, unsigned tiles) {
    __shared__ float2 fold[kDraftParts][32]; // [part][16 head + row]
    __shared__ float y[16][256];
    const unsigned tid = threadIdx.x, lane = tid & 31u, half = lane >> 4, j = lane & 15u, wave = tid >> 5, head = wave >> 3, s = wave & 7u;
    const u8* from = partials + ((size_t)blockIdx.x * kDraftHeads + blockIdx.y * 2u) * kDraftParts * kPartial;
    fold[wave][lane] = *(const float2*)(from + ((size_t)half * kDraftParts + wave) * kPartial + 8192u + j * 8u);
    __syncthreads();
    if (wave == 0u) {
        float2 p[kDraftParts];
        float top = -3.4e38f, total = 0.0f;
        for (unsigned n = 0; n < kDraftParts; ++n) { p[n] = fold[n][lane]; top = fmaxf(top, p[n].x); }
        for (unsigned n = 0; n < kDraftParts; ++n) { p[n].x = exp2_fast(p[n].x - top); total = fmaf(p[n].x, p[n].y, total); }
        const float inverse = __builtin_amdgcn_rcpf(total);
        for (unsigned n = 0; n < kDraftParts; ++n) fold[n][lane].x = p[n].x * inverse;
    }
    __syncthreads();
    float v[8];
    for (unsigned i = 0; i < 8; ++i) v[i] = 0.0f;
    const u8* mine = from + (size_t)head * kDraftParts * kPartial + s * 1024u + lane * 32u;
    #pragma unroll 1
    for (unsigned n = 0; n < kDraftParts; n += 8u) {
        float4 part[8][2];
        for (unsigned k = 0; k < 8; ++k) for (unsigned i = 0; i < 2; ++i) part[k][i] = *(const float4*)(mine + (size_t)(n + k) * kPartial + i * 16u);
        #pragma unroll
        for (unsigned k = 0; k < 8; ++k) {
            const float f = fold[n + k][head * 16u + half * 8u + (j & 7u)].x;
            const float4 a = part[k][0], b = part[k][1];
            const float p[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            #pragma unroll
            for (unsigned i = 0; i < 8; ++i) v[i] = fmaf(p[i], pick(f, i), v[i]);
        }
    }
    for (unsigned i = 0; i < 8; ++i) y[half * 8u + i][head * 128u + s * 16u + j] = v[i];
    __syncthreads();
    if (tid >= 256u) return;
    const unsigned row = tid >> 4, column = group_column(j);
    float out[16];
    for (unsigned k = 0; k < 4; ++k) for (unsigned i = 0; i < 4; ++i) out[k * 4u + i] = y[row][column + (k & 1u) * 4u + (k >> 1) * 16u + i];
    put_group(out, x, xs, blockIdx.y, tiles, blockIdx.x * 16u + row);
}

// The best two of a block's 128 vocabulary rows for each row, to best[row][block][2]. grid = {tiles / TILES, blocks}, 256 threads.
template <unsigned TILES>
__device__ __forceinline__ void draft_head(const u8* w, const u8* x, const u8* xs, float2* best, HeadPush pc) {
    __shared__ unsigned stage[2][TILES][1024];
    const unsigned tid = threadIdx.x, lane = tid & 31u, half = lane >> 4, j = lane & 15u, wave = tid >> 5;
    const unsigned first = blockIdx.x * TILES, panel = blockIdx.y * 8u + wave;
    float F[TILES][8];
    product<TILES>(w, x, xs, kWidth / 256u, pc.tiles, first, panel, stage, F);
    float4 (*tops)[TILES][32] = (float4 (*)[TILES][32])stage; // a lane's best two: (value, id, value, id)
    __syncthreads();
    #pragma unroll
    for (unsigned t = 0; t < TILES; ++t) {
        float a = -__builtin_inff(), b = -__builtin_inff();
        unsigned ia = 0u, ib = 0u;
        for (unsigned i = 0; i < 8; ++i) {
            const unsigned token = panel * 16u + half * 8u + i;
            const float v = token < pc.vocab ? F[t][i] : -__builtin_inff();
            const bool over = v > a, second = !over && v > b;
            b = over ? a : second ? v : b;
            ib = over ? ia : second ? token : ib;
            a = over ? v : a;
            ia = over ? token : ia;
        }
        tops[wave][t][lane] = make_float4(a, __uint_as_float(ia), b, __uint_as_float(ib));
    }
    __syncthreads();
    if (wave >= TILES || half != 0u) return;
    float a = -__builtin_inff(), b = -__builtin_inff();
    unsigned ia = 0u, ib = 0u;
    for (unsigned k = 0; k < 32; ++k) {
        const float4 c = tops[k >> 2][wave][(k >> 1 & 1u) * 16u + j];
        const float cx = c.x, cy = c.y, cz = c.z, cw = c.w, v = k & 1u ? cz : cx;
        const unsigned token = __float_as_uint(k & 1u ? cw : cy);
        const bool over = v > a, second = !over && v > b;
        b = over ? a : second ? v : b;
        ib = over ? ia : second ? token : ib;
        a = over ? v : a;
        ia = over ? token : ia;
    }
    const unsigned row = (first + wave) * 16u + j;
    if (row < pc.rows) *(float4*)(best + ((size_t)row * pc.blocks + blockIdx.y) * 2u) = make_float4(a, __uint_as_float(ia), b, __uint_as_float(ib));
}

// A row's 16 best of the blocks' best: each wave finds four among its share, the 64 are ranked. top[row][16] = (logit, id).
// grid = rows, 512 threads.
__device__ __forceinline__ void draft_top(const float2* best, float2* top, unsigned entries) {
    __shared__ float2 found[64];
    constexpr unsigned kMine = 8u;
    const unsigned tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u, row = blockIdx.x;
    float mine[kMine];
    unsigned ids[kMine];
    #pragma unroll
    for (unsigned i = 0; i < kMine; ++i) {
        const unsigned e = i * 512u + tid;
        const float2 c = e < entries ? best[(size_t)row * entries + e] : make_float2(-__builtin_inff(), 0.0f);
        mine[i] = c.x;
        ids[i] = __float_as_uint(c.y);
    }
    #pragma unroll
    for (unsigned k = 0; k < 4; ++k) {
        float value = -__builtin_inff();
        unsigned id = 0u, who = 0u;
        for (unsigned i = 0; i < kMine; ++i) {
            const bool over = mine[i] > value;
            value = over ? mine[i] : value;
            id = over ? ids[i] : id;
            who = over ? i : who;
        }
        float most = half_max(value);
        most = fmaxf(most, across(most));
        const unsigned holders = __builtin_amdgcn_ballot_w32(value == most), holder = holders ? (unsigned)__ffs((int)holders) - 1u : 0u;
        const unsigned token = (unsigned)__builtin_amdgcn_readlane((int)id, (int)holder);
        for (unsigned i = 0; i < kMine; ++i) mine[i] = lane == holder && i == who ? -__builtin_inff() : mine[i];
        if (lane == 0u) found[wave * 4u + k] = make_float2(most, __uint_as_float(token));
    }
    __syncthreads();
    if (tid >= 64u) return;
    const float2 me = found[tid];
    unsigned rank = 0u;
    #pragma unroll
    for (unsigned i = 0; i < 64u; ++i) {
        const float v = found[i].x;
        rank += v > me.x || (v == me.x && i < tid) ? 1u : 0u;
    }
    if (rank < 16u) top[(size_t)row * 16u + rank] = me;
}

// What the host grows a tree of drafts from: for each of a block's 15 open positions the 16 candidates, and each one's score
// after each candidate of the position before (after the last token, for the first). grid = rows, 256 threads.
struct Proposal { unsigned tokens[15][16]; float scores[15][16][16]; };
__device__ __forceinline__ void draft_pairs(const float2* top, const unsigned* tokens, const float* hidden, const unsigned short* before, const unsigned short* after, Proposal* out,
                                            unsigned rank) {
    const unsigned row = blockIdx.x, at = row & 15u, p = threadIdx.x >> 4, c = threadIdx.x & 15u;
    if (at == 0u) return;
    const float2 mine = top[(size_t)row * 16u + c];
    const unsigned token = __float_as_uint(mine.y), last = at == 1u ? tokens[row - 1u] : __float_as_uint(top[(size_t)(row - 1u) * 16u + p].y);
    const uint4* a = (const uint4*)(before + (size_t)last * rank);
    const uint4* b = (const uint4*)(after + (size_t)token * rank);
    const float4* h = (const float4*)(hidden + (size_t)row * rank);
    float score = mine.x;
    #pragma unroll 4
    for (unsigned k = 0; k < rank / 8u; ++k) {
        const uint4 x = a[k], y = b[k];
        const float4 h0 = h[k * 2u], h1 = h[k * 2u + 1u];
        const float hs[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
        const unsigned xs[4] = {x.x, x.y, x.z, x.w}, ys[4] = {y.x, y.y, y.z, y.w};
        for (unsigned i = 0; i < 4; ++i) {
            score = fmaf(__uint_as_float(xs[i] << 16) * hs[2u * i], __uint_as_float(ys[i] << 16), score);
            score = fmaf(__uint_as_float(xs[i] & 0xffff0000u) * hs[2u * i + 1u], __uint_as_float(ys[i] & 0xffff0000u), score);
        }
    }
    Proposal* to = out + row / 16u;
    to->scores[at - 1u][p][c] = score;
    if (p == 0u) to->tokens[at - 1u][c] = token;
}

// ---- weights ---------------------------------------------------------------------------------------------------------------

// How many of a 4-bit matrix's superblocks a panel cannot hold: their blocks have scales or minimums of their own, or the
// zero point is not an F16 number (an error of the file's product moves it by up to a fifth of the last place). With
// pc.rounded any zero point will do: the drafter's, which nothing depends on.
// grid = superblocks / 4096, 256 threads.
struct CheckPush { unsigned superblocks, rounded; };
__device__ __forceinline__ void check(const u8* a, unsigned* bad, CheckPush pc) {
    unsigned odd = 0u;
    for (unsigned k = 0; k < 16u; ++k) {
        const unsigned at = blockIdx.x * 4096u + k * 256u + threadIdx.x;
        if (at >= pc.superblocks) break;
        const uint4 top = *(const uint4*)(a + (size_t)at * 144u);
        const unsigned m = top.z & 63u; // six bits a block; for blocks 4..7 in the top bits of the first four and in top.w
        const bool same = top.y == 0x01010101u && top.z == (m | (m >> 4) << 6) * 0x01010101u && top.w == (1u | (m & 15u) << 4) * 0x01010101u;
        const float z = zero_point(top);
        if (!same || (pc.rounded == 0u && !(fabsf(z - half_to_float(float_to_half(z))) <= fabsf(z) * 0x1p-12f))) ++odd;
    }
    if (odd != 0u) atomicAdd(bad, odd);
}

// The file's superblocks as panels. `split`: rows 0..7 of a panel are matrix a's and 8..15 matrix b's, else all are a's.
// `paired`: rows 2 i and 2 i + 1 of a head of 128 are the file's i and i + 64. grid = {panels, groups}, 128 threads.
struct RepackPush { unsigned groups, first_panel, split, paired; };
__device__ __forceinline__ void repack(const u8* a, const u8* b, u8* out, RepackPush pc) {
    const unsigned tid = threadIdx.x, lane = tid & 31u, chunk = tid >> 5, half = lane >> 4, j = lane & 15u, g = blockIdx.y;
    const u8* from = pc.split && j >= 8u ? b : a;
    const unsigned r = pc.split ? blockIdx.x * 8u + (j & 7u) : blockIdx.x * 16u + j;
    const unsigned row = pc.paired ? (r & ~127u) | (r & 1u) << 6 | (r & 127u) >> 1 : r;
    const u8* sb = from + ((size_t)row * pc.groups + g) * 144u;
    u8* panel = out + (size_t)(pc.first_panel + blockIdx.x) * panel_bytes(pc.groups);
    unsigned word[4];
    #pragma unroll
    for (unsigned s = 0; s < 4; ++s) {
        // The file has 64 columns to 32 bytes: 0..31 in the low nibbles, 32..63 in the high ones.
        const unsigned nibble = (s >> 1) * 4u;
        const uint2 bytes = *(const uint2*)(sb + 16u + chunk * 32u + (s & 1u) * 16u + half * 8u);
        word[s] = (bytes.x >> nibble & 0x0f0f0f0fu) | (bytes.y >> nibble & 0x0f0f0f0fu) << 4;
    }
    *(uint4*)(panel + group_offset(g) + chunk * 512u + lane * 16u) = make_uint4(word[0], word[1], word[2], word[3]);
    if (tid >= 16u) return;
    const uint4 top = *(const uint4*)sb;
    *(unsigned*)(panel + g / 2u * 4224u + ((j >> 3) * 16u + (g & 1u) * 8u + (j & 7u)) * 4u) = (top.x & 0xffffu) | float_to_half(-zero_point(top)) << 16;
}

// A BF16 matrix as panels: for each 256 weights a scale and a zero point that reach from their least to their largest.
// grid = {panels, groups}, 256 threads: a half wave does a row.
__device__ __forceinline__ void quantize(const unsigned short* a, u8* out, unsigned groups) {
    const unsigned j = threadIdx.x >> 4, k = threadIdx.x & 15u, g = blockIdx.y;
    const unsigned short* from = a + ((size_t)blockIdx.x * 16u + j) * groups * 256u + g * 256u + group_column(k);
    float v[16];
    for (unsigned i = 0; i < 16; ++i) v[i] = __uint_as_float((unsigned)from[(i & 7u) + (i >> 3) * 16u] << 16);
    float low = 0.0f, high = 0.0f; // zero stays within the range, so the zero point fits F16
    for (unsigned i = 0; i < 16; ++i) { low = fminf(low, v[i]); high = fmaxf(high, v[i]); }
    high = half_max(high);
    low = -half_max(-low);
    const unsigned scale = float_to_half(fmaxf((high - low) / 15.0f, 0x1p-24f)), zero = float_to_half(low / half_to_float(scale));
    const float d = half_to_float(scale), z = half_to_float(zero);
    unsigned word[2] = {0u, 0u};
    #pragma unroll
    for (unsigned i = 0; i < 16; ++i) word[i >> 3] |= (unsigned)fminf(fmaxf(rintf(v[i] / d - z), 0.0f), 15.0f) << ((i & 3u) * 8u + (i & 4u));
    u8* panel = out + (size_t)blockIdx.x * panel_bytes(groups);
    *(uint2*)(panel + group_offset(g) + (k >> 2) * 512u + ((k & 1u) * 16u + j) * 16u + (k >> 1 & 1u) * 8u) = make_uint2(word[0], word[1]);
    if (k == 0u) *(unsigned*)(panel + g / 2u * 4224u + ((j >> 3) * 16u + (g & 1u) * 8u + (j & 7u)) * 4u) = scale | zero << 16;
}

// Zero `bytes` from the start. grid = bytes / 64 KB, 256 threads.
__device__ __forceinline__ void clear(u8* out, unsigned long long bytes) {
    for (unsigned k = 0; k < 16u; ++k) {
        const size_t at = ((size_t)blockIdx.x * 4096u + k * 256u + threadIdx.x) * 16u;
        if (at + 16u <= bytes) *(uint4*)(out + at) = make_uint4(0u, 0u, 0u, 0u);
    }
}

// ---- texts set aside -------------------------------------------------------------------------------------------------------

struct MovePush { unsigned heads, slots, slot, length, first, stride, at, save; };

// Blocks `first` on of each K/V head of a slot's caches, [layer][slot][head][`length` blocks], to blocks `at` on of `far`,
// [layer][head][`stride` blocks], or back, and their scales, which `far` has behind all blocks. A ring goes on at its start.
// grid = {layers x heads, blocks}, 256 threads.
__device__ __forceinline__ void move(u8* cache, u8* scales, u8* far, MovePush pc) {
    const unsigned head = blockIdx.x, block = blockIdx.y, at = threadIdx.x * 16u;
    const size_t own = ((size_t)(head / pc.heads * pc.slots + pc.slot) * pc.heads + head % pc.heads) * pc.length + (pc.first + block) % pc.length;
    const size_t place = (size_t)head * pc.stride + pc.at + block;
    const auto copy = [&](u8* here, u8* there) {
        if (pc.save) *(uint4*)(there + at) = load4(here + at);
        else *(uint4*)(here + at) = load4(there + at);
    };
    copy(cache + own * kBlock, far + place * kBlock);
    if (at < kScales) copy(scales + own * kScales, far + (size_t)gridDim.x * pc.stride * kBlock + place * kScales);
}

} // namespace glimmer
#define GLIMMER_KERNEL(NAME, THREADS, WAVES) extern "C" __global__ __launch_bounds__(THREADS) __attribute__((amdgpu_waves_per_eu(WAVES))) void NAME
// The last arguments and the body of a kernel whose launches are part of a chain.
#define GLIMMER_CHAIN(PUSH) unsigned* chain, const unsigned char* ahead, glimmer::Chained<PUSH> pc
#define GLIMMER_IN_TURN(...) { glimmer::take_turn(chain, ahead, pc.turn); __VA_ARGS__; glimmer::count_done(chain); }
#define GLIMMER_TILES(T, FRONT_WAVES, WAVES)                                                                                                       \
    GLIMMER_KERNEL(glimmer_front_t##T, 256, FRONT_WAVES)(const unsigned char* w, const unsigned char* x, const unsigned char* xs, const glimmer::Row* rows, const float* q_norm, \
        const float* k_norm, const float2* fine, const float2* coarse, unsigned char* queries, float* gates, unsigned char* cache, unsigned char* scales, \
        unsigned char* record, unsigned char* tails, GLIMMER_CHAIN(glimmer::FrontPush))                                                            \
        GLIMMER_IN_TURN(glimmer::front<T>(w, glimmer::fresh(x), glimmer::fresh(xs), rows, q_norm, k_norm, fine, coarse, queries, gates, cache, scales, record, tails, pc.push)) \
    GLIMMER_KERNEL(glimmer_product_t##T, 256, WAVES)(const unsigned char* w, const unsigned char* x, const unsigned char* xs, float* y, GLIMMER_CHAIN(glimmer::ProductPush)) \
        GLIMMER_IN_TURN(glimmer::plain<T>(w, glimmer::fresh(x), glimmer::fresh(xs), y, pc.push))                                                    \
    GLIMMER_KERNEL(glimmer_head_t##T, 256, WAVES)(const unsigned char* w, const unsigned char* x, const unsigned char* xs, float2* best, float* logits, \
        GLIMMER_CHAIN(glimmer::HeadPush)) GLIMMER_IN_TURN(glimmer::head<T>(w, glimmer::fresh(x), glimmer::fresh(xs), best, logits, pc.push))        \
    GLIMMER_KERNEL(glimmer_draft_front_t##T, 256, FRONT_WAVES)(const unsigned char* w, const unsigned char* x, const unsigned char* xs, const glimmer::Kept* places, \
        const float* q_norm, const float* k_norm, const float2* fine, const float2* coarse, unsigned char* queries, unsigned char* own, unsigned char* cache, \
        unsigned char* scales, GLIMMER_CHAIN(glimmer::DraftFrontPush))                                                                              \
        GLIMMER_IN_TURN(glimmer::draft_front<T>(w, glimmer::fresh(x), glimmer::fresh(xs), places, q_norm, k_norm, fine, coarse, queries, own, cache, scales, pc.push)) \
    GLIMMER_KERNEL(glimmer_draft_head_t##T, 256, WAVES)(const unsigned char* w, const unsigned char* x, const unsigned char* xs, float2* best, \
        GLIMMER_CHAIN(glimmer::HeadPush)) GLIMMER_IN_TURN(glimmer::draft_head<T>(w, glimmer::fresh(x), glimmer::fresh(xs), best, pc.push))
#define GLIMMER_FEED(T, WAVES)                                                                                                                      \
    GLIMMER_KERNEL(glimmer_feed_t##T, 256, WAVES)(const unsigned char* gate_up, const unsigned char* down, const unsigned char* x, const unsigned char* xs, float* act, \
        unsigned char* mid, unsigned char* mid_scales, unsigned* done, float* y, GLIMMER_CHAIN(glimmer::FeedPush))                                  \
        GLIMMER_IN_TURN(glimmer::feed_forward<T>(gate_up, down, glimmer::fresh(x), glimmer::fresh(xs), act, glimmer::fresh(mid), glimmer::fresh(mid_scales), done, y, chain, pc.push))
GLIMMER_FEED(1, 12)
GLIMMER_FEED(2, 9)
GLIMMER_FEED(4, 8)
#undef GLIMMER_FEED
GLIMMER_TILES(1, 12, 12)
GLIMMER_TILES(2, 9, 9)
GLIMMER_TILES(4, 6, 6)
#undef GLIMMER_TILES
#define GLIMMER_GATE_UP(NAME, T, PANELS, WAVES)                                                                                                    \
    GLIMMER_KERNEL(NAME, 256, WAVES)(const unsigned char* w, const unsigned char* x, const unsigned char* xs, float* act, unsigned char* out,       \
        unsigned char* out_scales, unsigned* done, GLIMMER_CHAIN(glimmer::ProductPush))                                                             \
        GLIMMER_IN_TURN(glimmer::gate_up<T, PANELS>(w, glimmer::fresh(x), glimmer::fresh(xs), act, out, out_scales, done, pc.push))
GLIMMER_GATE_UP(glimmer_gate_up_t1, 1, 1, 12)
GLIMMER_GATE_UP(glimmer_gate_up_t2, 2, 1, 9)
GLIMMER_GATE_UP(glimmer_gate_up_t4, 4, 1, 6)
GLIMMER_GATE_UP(glimmer_gate_up_wide, 4, 2, 6)
#undef GLIMMER_GATE_UP
GLIMMER_KERNEL(glimmer_norm, 416, 10)(float* hidden, const float* delta, const float* after, const float* before, unsigned char* x, unsigned char* xs, float* tap,
    GLIMMER_CHAIN(glimmer::NormPush)) GLIMMER_IN_TURN(glimmer::norm(glimmer::fresh(hidden), glimmer::fresh(delta), after, before, x, xs, tap, pc.push))
GLIMMER_KERNEL(glimmer_embed, 416, 10)(const unsigned char* table, const unsigned* tokens, const float* pictures, float* hidden, GLIMMER_CHAIN(glimmer::EmbedPush))
    GLIMMER_IN_TURN(glimmer::embed(table, tokens, pictures, hidden, pc.push))
GLIMMER_KERNEL(glimmer_attention, 512, 8)(const unsigned char* queries, const unsigned char* cache, const unsigned char* scales, const unsigned char* tails, const glimmer::Row* rows,
    const glimmer::Span* spans, unsigned char* partials, GLIMMER_CHAIN(glimmer::AttentionPush))
    GLIMMER_IN_TURN(glimmer::attention(glimmer::fresh(queries), glimmer::fresh(cache), glimmer::fresh(scales), glimmer::fresh(tails), rows, spans, partials, pc.push))
GLIMMER_KERNEL(glimmer_finish, 512, 8)(const unsigned char* partials, const float* gates, const glimmer::Row* rows, unsigned char* x, unsigned char* xs,
    GLIMMER_CHAIN(glimmer::FinishPush)) GLIMMER_IN_TURN(glimmer::finish(glimmer::fresh(partials), glimmer::fresh(gates), rows, x, xs, pc.push))
#define GLIMMER_FOLD(ROWS, WAVES)                                                                                                                    \
    GLIMMER_KERNEL(glimmer_attention_fold_r##ROWS, 256, WAVES)(const unsigned char* queries, const unsigned char* cache, const unsigned char* scales, const unsigned char* tails, \
        const glimmer::Row* rows, const glimmer::Span* spans, const float* gates, unsigned char* x, unsigned char* xs, GLIMMER_CHAIN(glimmer::FoldPush)) \
        GLIMMER_IN_TURN(glimmer::attention_fold<ROWS>(glimmer::fresh(queries), glimmer::fresh(cache), glimmer::fresh(scales), glimmer::fresh(tails), rows, spans, glimmer::fresh(gates), x, xs, pc.push))
GLIMMER_FOLD(1, 10)
GLIMMER_FOLD(2, 8)
GLIMMER_KERNEL(glimmer_attention_fold_r8, 256, 5)(const unsigned char* queries, const unsigned char* cache, const unsigned char* scales, const unsigned char* tails, const glimmer::Row* rows,
    const glimmer::Span* spans, const float* gates, unsigned char* x, unsigned char* xs, GLIMMER_CHAIN(glimmer::FoldPush))
    GLIMMER_IN_TURN(glimmer::fold_eight(glimmer::fresh(queries), glimmer::fresh(cache), glimmer::fresh(scales), rows, spans, glimmer::fresh(gates), x, xs, pc.push))
GLIMMER_KERNEL(glimmer_best_token, 256, 10)(const float2* best, unsigned* out, GLIMMER_CHAIN(unsigned)) GLIMMER_IN_TURN(glimmer::best_token(glimmer::fresh(best), out, chain, pc.push))
GLIMMER_KERNEL(glimmer_top_list, 256, 10)(const float2* best, const float* logits, float2* list, GLIMMER_CHAIN(glimmer::TopPush))
    GLIMMER_IN_TURN(glimmer::top_list(glimmer::fresh(best), glimmer::fresh(logits), list, pc.push))
GLIMMER_KERNEL(glimmer_draft_input, 416, 10)(const float* taps, const glimmer::Kept* kept, unsigned char* x, unsigned char* xs, GLIMMER_CHAIN(glimmer::GatherPush))
    GLIMMER_IN_TURN(glimmer::draft_input(glimmer::fresh(taps), kept, x, xs, pc.push))
GLIMMER_KERNEL(glimmer_draft_norm, 416, 10)(float* h, const float* y, const float* dyn, const float* base, const float* weight, float* x, unsigned char* xq, unsigned char* xs,
    GLIMMER_CHAIN(glimmer::DraftNormPush))
    GLIMMER_IN_TURN(glimmer::draft_norm(glimmer::fresh(h), glimmer::fresh(y), glimmer::fresh(dyn), base, weight, x, xq, xs, pc.push))
GLIMMER_KERNEL(glimmer_draft_mix, 416, 10)(const float* x, const float* dyn, const float* base, unsigned char* xq, unsigned char* xs, GLIMMER_CHAIN(unsigned))
    GLIMMER_IN_TURN(glimmer::draft_mix(glimmer::fresh(x), glimmer::fresh(dyn), base, xq, xs, pc.push))
GLIMMER_KERNEL(glimmer_draft_attention, 128, 8)(const unsigned char* queries, const unsigned char* own, const unsigned char* cache, const unsigned char* scales, const glimmer::Kept* places,
    unsigned char* partials, GLIMMER_CHAIN(glimmer::DraftAttentionPush))
    GLIMMER_IN_TURN(glimmer::draft_attention(glimmer::fresh(queries), glimmer::fresh(own), glimmer::fresh(cache), glimmer::fresh(scales), places, partials, pc.push))
GLIMMER_KERNEL(glimmer_draft_finish, 512, 8)(const unsigned char* partials, unsigned char* x, unsigned char* xs, GLIMMER_CHAIN(unsigned))
    GLIMMER_IN_TURN(glimmer::draft_finish(glimmer::fresh(partials), x, xs, pc.push))
GLIMMER_KERNEL(glimmer_draft_top, 512, 10)(const float2* best, float2* top, GLIMMER_CHAIN(unsigned)) GLIMMER_IN_TURN(glimmer::draft_top(glimmer::fresh(best), top, pc.push))
GLIMMER_KERNEL(glimmer_draft_pairs, 256, 10)(const float2* top, const unsigned* tokens, const float* hidden, const unsigned short* before, const unsigned short* after,
    glimmer::Proposal* out, GLIMMER_CHAIN(unsigned)) GLIMMER_IN_TURN(glimmer::draft_pairs(glimmer::fresh(top), tokens, glimmer::fresh(hidden), before, after, out, pc.push))
#undef GLIMMER_CHAIN
#undef GLIMMER_IN_TURN
GLIMMER_KERNEL(glimmer_commit, 256, 10)(const unsigned char* records, unsigned char* sliding, unsigned char* sliding_scales, unsigned char* global, unsigned char* global_scales,
    const glimmer::Kept* kept, glimmer::CommitPush pc) { glimmer::commit(records, sliding, sliding_scales, global, global_scales, kept, pc); }
GLIMMER_KERNEL(glimmer_check, 256, 10)(const unsigned char* a, unsigned* bad, glimmer::CheckPush pc) { glimmer::check(a, bad, pc); }
GLIMMER_KERNEL(glimmer_repack, 128, 10)(const unsigned char* a, const unsigned char* b, unsigned char* out, glimmer::RepackPush pc) { glimmer::repack(a, b, out, pc); }
GLIMMER_KERNEL(glimmer_quantize, 256, 10)(const unsigned short* a, unsigned char* out, unsigned groups) { glimmer::quantize(a, out, groups); }
GLIMMER_KERNEL(glimmer_clear, 256, 10)(unsigned char* out, unsigned long long bytes) { glimmer::clear(out, bytes); }
GLIMMER_KERNEL(glimmer_move, 256, 10)(unsigned char* cache, unsigned char* scales, unsigned char* far, glimmer::MovePush pc) { glimmer::move(cache, scales, far, pc); }
#undef GLIMMER_KERNEL
// The shim's own queue copies with it (rocm_direct.h); kernels.cu has the same.
struct CopyPush { unsigned N, src_offset, dst_offset; };
extern "C" __global__ void copy_f32(const float* src, float* dst, CopyPush pc) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < pc.N) dst[(size_t)pc.dst_offset + i] = src[(size_t)pc.src_offset + i];
}
#endif
