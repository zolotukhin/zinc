// Qwen4's layers for two to eight rows, a request's verify or a pass over request
// slots, as a chain of launches that have one block each on every processor (ROCm, for
// cards with 32 processors or more; compiled in one module after qwen4_rows.cu and
// qwen4_wide_rows.cu, whose helpers these kernels use).
//
// - The host starts each launch early, beside the one whose output it needs. Its 32
//   blocks read their weights into registers while the launch before still computes,
//   and wait for it (zinc_chain_wait) only then.
// - Two blocks fill a processor: one of the launch at work and one of the next. The
//   launch after that takes the places of the first. For this, every block reserves
//   most of half a processor's shared memory (reserve), and stays until the next
//   launch's blocks are all there (arrive, leave). Without either, two blocks of a
//   launch meet on one processor, and so do those of all the launches after it, which
//   costs 40 to 60 us a layer.
// - A processor's two blocks share 32 KB of instruction cache, and each has 9 to 25 KB
//   of code: the one that arrives pushes out what the other still has to run. So a
//   block asks for the code behind a wait again shortly before that wait ends (go).
//   That takes 10 to 15 us off a layer.
//
// Each role has a kernel for up to four rows and one for up to eight. A token past the
// last one repeats that one's work, of which nothing is stored.
//
// Shared memory holds the values of every second token as y, x, w, z (or a row's
// weights are kept so), because two of a chain's products can then be one instruction:
// its two halves must take their factors from different register banks.
//
// Every kernel has the words of the launches that qwen4_rows.cu's kernel of the same
// role names (tools/validate_rocm_qwen4_rows.c compares them).
#if defined(ZINC_ROCM) && !defined(ZINC_INTEL)
namespace qwen4_rows {
namespace wide {
namespace resident {

// In a push's flags: no launch of these follows at once, so nobody waits for its blocks.
enum { kLast = 1 };
typedef float F4 __attribute__((ext_vector_type(4)));
typedef float F8 __attribute__((ext_vector_type(8)));
typedef float F16v __attribute__((ext_vector_type(16)));
typedef float F32v __attribute__((ext_vector_type(32)));
typedef unsigned U4 __attribute__((ext_vector_type(4)));
typedef unsigned U16 __attribute__((ext_vector_type(16)));

// ---- Loads ------------------------------------------------------------------------
// `base`, the same in every lane, plus a lane's 32-bit byte offset. The asm hides the
// base from the compiler, which would else add up the lanes' addresses first and keep
// them, two registers each.
template<typename V> __device__ __forceinline__ V& at(V* base, unsigned byte_offset) {
    unsigned long long u = (unsigned long long)base;
    asm volatile("" : "+s"(u));
    return *(V*)((__attribute__((address_space(1))) char*)u + byte_offset);
}
// Memory that nothing writes during the launch: its uniform loads are scalar ones.
template<typename V> __device__ __forceinline__ const __attribute__((address_space(4))) V* constant(const void* p) {
    return (const __attribute__((address_space(4))) V*)(unsigned long long)p;
}
// For the loads of a block that waits: they share the processor's path to memory with
// those of the block at work, which come back behind them, in order. So a wave has only
// one group of them on its way.
__device__ __forceinline__ void gently() { asm volatile("s_wait_loadcnt 0" ::: "memory"); }

// ---- A block's place in the chain ----------------------------------------------------
enum { kBlocks = 32, kCome = 4, kStep = 16 }; // chain's words: [4] counts the blocks that have come, [16] on are the recurrent step's
// Shared memory up to ALL bytes, of which the kernel uses the first USED: all that is
// left of a half processor, or 48 KB beside a block that needs its whole half.
enum { kHalf = 64 << 10, kSmall = 48 << 10 };
template<unsigned USED, unsigned ALL = kHalf> __device__ __forceinline__ void reserve() {
    if constexpr (USED + 16u < ALL) {
        __shared__ __align__(4) char pad[(ALL - 16u - USED) & ~3u];
        asm volatile("" : : "s"(&pad[0]));
    }
}
// The count at which the next launch's blocks are all there.
__device__ __forceinline__ unsigned arrive(unsigned* chain) {
    unsigned until = 0u;
    if (threadIdx.x == 0u) until = (atomicAdd(chain + kCome, 1u) / (unsigned)kBlocks + 2u) * (unsigned)kBlocks;
    return (unsigned)__builtin_amdgcn_readfirstlane((int)until); // in a scalar register: of use in wave 0
}
// Stays until then, or for about 30 us: the host may record no launch after this one.
__device__ __forceinline__ void leave(unsigned* chain, unsigned until) {
    if (threadIdx.x < 32u)
#pragma nounroll
        for (unsigned polls = 0; polls < 150u; ++polls) {
            if ((int)((unsigned)__builtin_amdgcn_readfirstlane((int)zinc_chain_load(chain + kCome)) - until) >= 0) break;
            __builtin_amdgcn_s_sleep(1);
        }
    __syncthreads();
}
// zinc_chain_wait, with the next KB kilobytes of code on their way when all but 24 of
// the blocks before are done.
template<int KB> __device__ __forceinline__ void go(unsigned* chain, unsigned target, unsigned early = 24u) {
    if (threadIdx.x == 0u) {
        unsigned spins = 0u;
#pragma nounroll
        while ((int)(zinc_chain_load(chain) - (target - early)) < 0 && ++spins < (1u << 22)) __builtin_amdgcn_s_sleep(1);
        prefetch_code<KB>();
    }
    zinc_chain_wait(chain, target);
}

// ---- Products and sums ---------------------------------------------------------------
// Two rows' weights a and b times an even token's value and an odd one's.
__device__ __forceinline__ void begin(float (&p)[4], float a, float b, float even, float odd) {
    p[0] = __fmul_rn(a, even); p[1] = __fmul_rn(a, odd); p[2] = __fmul_rn(b, even); p[3] = __fmul_rn(b, odd);
    __builtin_amdgcn_sched_barrier(0); // the four stay together, in two instructions
}
__device__ __forceinline__ void go_on(float (&p)[4], float a, float b, float even, float odd) {
    p[0] = __fmaf_rn(a, even, p[0]); p[1] = __fmaf_rn(a, odd, p[1]); p[2] = __fmaf_rn(b, even, p[2]); p[3] = __fmaf_rn(b, odd, p[3]);
    __builtin_amdgcn_sched_barrier(0);
}
// dot4 of two rows with an even token's four values and an odd one's (y, x, w, z).
__device__ __forceinline__ void dots4(float (&p)[4], const float (&q)[2][4], float4 even, float4 odd) {
    begin(p, q[0][1], q[1][1], even.y, odd.x);
    go_on(p, q[0][0], q[1][0], even.x, odd.y);
    go_on(p, q[0][2], q[1][2], even.z, odd.w);
    go_on(p, q[0][3], q[1][3], even.w, odd.z);
}
// The sums of T tokens in rows r and r + 1: p scaled by the rows' d, or as it is.
template<int T> __device__ __forceinline__ void add_scaled(float* sum, const float* d, const float (&p)[4], int r, int t) {
#pragma unroll
    for (int i = 0; i < 4; ++i) sum[(r + i / 2) * T + t + i % 2] = __fmaf_rn(d[i / 2], p[i], sum[(r + i / 2) * T + t + i % 2]);
    __builtin_amdgcn_sched_barrier(0);
}
template<int T> __device__ __forceinline__ void add_plain(float* sum, const float (&p)[4], int r, int t) {
#pragma unroll
    for (int i = 0; i < 4; ++i) sum[(r + i / 2) * T + t + i % 2] = sum[(r + i / 2) * T + t + i % 2] + p[i];
    __builtin_amdgcn_sched_barrier(0);
}
__device__ __forceinline__ void int8x4(float (&q)[4], unsigned u) {
    q[0] = int8(u, 0u); q[1] = int8(u, 1u); q[2] = int8(u, 2u); q[3] = (float)((int)u >> 24);
}
// A block's scale, converted on its own: the conversion inside the sums' instructions
// would keep those from pairing.
__device__ __forceinline__ float scale_of(unsigned bits) {
    float d = zinc_half_to_float((unsigned short)bits);
    asm volatile("" : "+v"(d));
    return d;
}

// ---- Q8_0 rows, four a wave --------------------------------------------------------------
// A lane's block of each of four rows, 34 bytes: word j of row r at 8 r + j.
struct Rows4 {
    Words32 q;
    unsigned scales[2]; // of rows 0 and 1, and of 2 and 3
    template<bool GENTLY>
    __device__ __forceinline__ void load(const unsigned char* rows, unsigned lane_bytes, unsigned row_bytes) {
        asm volatile("" : "+v"(lane_bytes)); // 32 bits here: the loads in a loop would else get 64-bit sums
#pragma unroll
        for (unsigned r = 0; r < 4u; ++r) {
            const unsigned char* block = &at(rows + r * row_bytes, lane_bytes);
            uint4 a, b;
            const unsigned h = *(const unsigned short*)block, n = 8u * r;
            scales[r >> 1] = (r & 1u) == 0u ? h : scales[r >> 1] | h << 16;
            __builtin_memcpy(&a, block + 2, 16);
            __builtin_memcpy(&b, block + 18, 16);
            q[n] = a.x; q[n + 1u] = a.y; q[n + 2u] = a.z; q[n + 3u] = a.w;
            q[n + 4u] = b.x; q[n + 5u] = b.y; q[n + 6u] = b.z; q[n + 7u] = b.w;
            if constexpr (GENTLY) gently();
        }
        zinc_res_sched_fence();
    }
    // Two halves of a BF16 row instead: eight of its values at lane + 32 half + 64 c for four c.
    __device__ __forceinline__ void load_bf16(const U4* row, unsigned lane_bytes) {
#pragma unroll
        for (unsigned c = 0; c < 8u; ++c) {
            const U4 u = at(row + 32u * c, lane_bytes);
            q[4u * c] = u.x; q[4u * c + 1u] = u.y; q[4u * c + 2u] = u.z; q[4u * c + 3u] = u.w;
        }
        zinc_res_sched_fence();
    }
    // The four rows' dots with the lane's blocks of tokens t0 to t0 + N - 1 of T.
    template<int N, int T>
    __device__ __forceinline__ void dots(float (&sum)[4 * N], const float4 (&xs)[T][2][8][32], unsigned part, unsigned t0) const {
        const unsigned lane = threadIdx.x & 31u;
        const float d[4] = {scale_of(scales[0] & 0xffffu), scale_of(scales[0] >> 16), scale_of(scales[1] & 0xffffu), scale_of(scales[1] >> 16)};
#pragma nounroll
        for (unsigned j = 0; j < 8u; ++j) {
            float4 v[N];
#pragma unroll
            for (unsigned t = 0; t < (unsigned)N; ++t) v[t] = xs[t0 + t][part][j][(lane + 2u * j) & 31u];
#pragma unroll
            for (int r = 0; r < 4; r += 2) {
                float w[2][4];
                int8x4(w[0], pinned(q[8u * (unsigned)r + j]));
                int8x4(w[1], pinned(q[8u * (unsigned)r + 8u + j]));
#pragma unroll
                for (int t = 0; t < N; t += 2) {
                    float p[4];
                    dots4(p, w, v[t], v[t + 1]);
                    add_scaled<N>(sum, d + r, p, r, t);
                }
            }
            settle(sum);
        }
    }
};
// A thread's float4 of T tokens on its way to shared memory, in plain floats: arrays
// would end up in scratch memory.
template<int T> struct Carry {
    Carry<T - 1> less;
    float a, b, c, d;
    __device__ __forceinline__ void load(const float* x, unsigned width, unsigned rows, unsigned lane_bytes) {
        less.load(x, width, rows, lane_bytes);
        const F4 v = at((const F4*)(x + (size_t)held((unsigned)T - 1u, rows) * width), lane_bytes);
        a = v.x; b = v.y; c = v.z; d = v.w;
    }
    template<typename Place> __device__ __forceinline__ void store(Place place) const {
        less.store(place);
        place((unsigned)T - 1u) = T % 2 == 1 ? make_float4(a, b, c, d) : make_float4(b, a, d, c);
    }
};
template<> struct Carry<0> {
    __device__ __forceinline__ void load(const float*, unsigned, unsigned, unsigned) {}
    template<typename Place> __device__ __forceinline__ void store(Place) const {}
};

// ---- The input projections of a recurrent block -------------------------------------------
// All of x is in shared memory. A wave takes units of four rows of the Q8_0 matrices, one
// after another: its first is there when x comes, and the next is asked for while it
// computes one. A unit's sums run over blocks 0 to 31 of the rows, then 32 to 63. The two
// BF16 matrices have 64 rows together: two for each block, a wave for each token.
template<int T>
__device__ __forceinline__ void projections(const unsigned char* w0, const unsigned char* w1, const unsigned char* w2, const unsigned char* w3, const float* x,
                                            float* y0, float* y1, float* y2, float* y3, unsigned* chain, const DmmvMultiPPush& pc) {
    constexpr int C = 4 * T;
    constexpr unsigned WAVES = 16u, ROW = 2176u;
    const unsigned until = arrive(chain);
    __shared__ __align__(16) float4 xs[T][2][8][32];
    reserve<sizeof xs>();
    const unsigned me = threadIdx.x, lane = me & 31u, wid = (unsigned)__builtin_amdgcn_readfirstlane((int)(me >> 5)), rows = pc.flags >> 8;
    const auto weights = [&](unsigned m) { return m == 0u ? w0 : m == 1u ? w1 : m == 2u ? w2 : w3; };
    const auto out = [&](unsigned m) { return m == 0u ? y0 : m == 1u ? y1 : m == 2u ? y2 : y3; };
    const auto rows_of = [&](unsigned m) { return m == 0u ? pc.p.rows[0] : m == 1u ? pc.p.rows[1] : m == 2u ? pc.p.rows[2] : pc.p.rows[3]; };
    // The Q8_0 matrices come first, and the BF16 ones last.
    unsigned units = 0u, bf = 4u, bf_row = 2u * blockIdx.x + (wid >> 3);
#pragma unroll
    for (unsigned m = 0; m < 4u; ++m) {
        if (pc.p.types[m] == 0u) units += pc.p.rows[m] / 4u;
        else if (bf == 4u) {
            if (bf_row < pc.p.rows[m]) bf = m;
            else bf_row -= pc.p.rows[m];
        }
    }
    constexpr unsigned ALL = (unsigned)kBlocks * WAVES;
    const unsigned first_unit = blockIdx.x * WAVES + wid, n = (units - first_unit + ALL - 1u) / ALL;
    const auto place = [&](unsigned s, unsigned& m, unsigned& row) { // of this wave's unit s
        unsigned u = first_unit + ALL * s;
        m = 0u;
#pragma unroll
        for (unsigned i = 0; i < 3u; ++i) {
            const unsigned have = pc.p.types[i] == 0u ? pc.p.rows[i] / 4u : 0u;
            if (m == i && u >= have) { u -= have; ++m; }
        }
        row = u * 4u;
    };
    const auto unit = [&](unsigned s) { unsigned m, row; place(s, m, row); return weights(m) + (size_t)row * ROW; };
    const unsigned lane_bytes = lane * 34u;
    Rows4 f[2];
#pragma unroll
    for (unsigned h = 0; h < 2u; ++h) f[h].template load<true>(unit(0u) + ROW / 2u * h, lane_bytes, ROW);
    const U4* const bf16_row = (const U4*)weights(bf < 4u ? bf : 0u) + (size_t)bf_row * 256u;
    go<12>(chain, pc.target);
    {
        Carry<T> v;
        v.load(x, 2048u, rows, me * 16u);
        zinc_res_sched_fence();
        const unsigned part = me & 255u, j = part & 7u, to = ((part >> 3) + 2u * j) & 31u;
        v.store([&](unsigned t) -> float4& { return xs[t][me >> 8][j][to]; });
    }
    shared_barrier();
    float first = 0.0f;
    const auto stage = [&](const Rows4& w, unsigned half, unsigned s) __attribute__((always_inline)) {
        float sum[C];
        clear(sum);
        w.template dots<T, T>(sum, xs, half, 0u);
        zinc_warp_sums<C>(sum, lane); // a lane keeps one sum
        if (half == 0u) { first = sum[0]; return; }
        unsigned my = threadIdx.x & 31u; // computed here every time: fewer registers
        asm volatile("" : "+v"(my));
        const unsigned c = zinc_warp_sums_base<C>(my), t = c % (unsigned)T;
        unsigned m, row;
        place(s, m, row);
        unsigned o = (t * rows_of(m) + c / (unsigned)T) * 4u;
        asm volatile("" : "+v"(o));
        if ((my & zinc_warp_sums_copies<C>()) == 0u && t < rows) at(out(m) + row, o) = first + sum[0];
    };
#pragma nounroll
    for (unsigned s = 0; s < n; ++s)
#pragma unroll
        for (unsigned h = 0; h < 2u; ++h) {
            stage(f[h], h, s);
            if (s + 1u < n) f[h].template load<false>(unit(s + 1u) + ROW / 2u * h, lane_bytes, ROW);
            else if (h == 0u && bf < 4u) f[0].load_bf16(bf16_row, lane * 16u);
        }
    if (bf < 4u) { // dmmv_bf16: a chain of dot8 for each half of the lane's values
        const unsigned t = wid & (unsigned)(T - 1), odd = t & 1u;
        float s[2] = {0.0f, 0.0f};
#pragma nounroll
        for (unsigned c = 0; c < 8u; ++c) {
            const unsigned block = (lane >> 2) + 8u * (c & 1u) + 16u * (c >> 1), j = 2u * (lane & 3u);
            const float *const a = (const float*)&xs[t][c >> 2][j][(block + 2u * j) & 31u], *const b = (const float*)&xs[t][c >> 2][j + 1u][(block + 2u * j + 2u) & 31u];
            const float dot = qwen4_rows::dot8(make_uint4(f[0].q[4u * c], f[0].q[4u * c + 1u], f[0].q[4u * c + 2u], f[0].q[4u * c + 3u]),
                                   make_float4(a[odd], a[1u ^ odd], a[2u + odd], a[3u ^ odd]), make_float4(b[odd], b[1u ^ odd], b[2u + odd], b[3u ^ odd]));
            if ((c & 1u) == 0u) s[0] = s[0] + dot; else s[1] = s[1] + dot;
        }
        zinc_warp_sums<2>(s, lane);
        const float y = s[0] + zinc_shfl_xor(s[0], 16);
        if (lane == 0u && (wid & 7u) < (unsigned)T && t < rows) out(bf)[(size_t)t * rows_of(bf) + bf_row] = y;
    }
    zinc_chain_signal(chain);
    leave(chain, until);
}

// ---- The projection out of a block, K = 4096 --------------------------------------------------
// A wave has all weights of its four rows in registers. Of the values, two quarters of the
// columns at a time are in shared memory: the plain kernel's halves are a chain through
// quarters 0 and 2, and one through 1 and 3.
template<int T>
__device__ __forceinline__ void out_projection(const unsigned char* a, const float* x, float* y, unsigned* chain, const DmmvPush& pc, unsigned target, unsigned rows) {
    const unsigned until = arrive(chain);
    __shared__ __align__(16) float4 xs[T][2][8][32];
    reserve<sizeof xs>();
    const unsigned me = threadIdx.x, lane = me & 31u, wid = (unsigned)__builtin_amdgcn_readfirstlane((int)(me >> 5)), row0 = (blockIdx.x * 16u + wid) * 4u;
    Rows4 f[4]; // [2 h + c]: quarter h + 2 c
#pragma unroll
    for (unsigned i = 0; i < 4u; ++i) f[i].template load<true>(a + (size_t)row0 * 4352u + 1088u * (i / 2u + 2u * (i % 2u)), lane * 34u, 4352u);
    go<12>(chain, target);
    const unsigned part = me & 255u, j0 = part & 7u, to = ((part >> 3) + 2u * j0) & 31u;
    float first[T / 4];
#pragma unroll
    for (unsigned h = 0; h < 2u; ++h) {
        {
            Carry<T> v;
            v.load(x + 1024u * h, 4096u, rows, (me >> 8) * 8192u + part * 16u);
            zinc_res_sched_fence();
            v.store([&](unsigned t) -> float4& { return xs[t][me >> 8][j0][to]; });
            shared_barrier();
        }
#pragma unroll
        for (unsigned g = 0; g < (unsigned)T / 4u; ++g) { // four tokens
            float sum[16];
            clear(sum);
#pragma unroll
            for (unsigned c = 0; c < 2u; ++c) f[2u * h + c].template dots<4, T>(sum, xs, c, 4u * g);
            zinc_warp_sums<16>(sum, lane);
            if (h == 0u) { first[g] = sum[0]; continue; }
            const unsigned n = zinc_warp_sums_base<16>(lane), t = 4u * g + n % 4u;
            if ((lane & zinc_warp_sums_copies<16>()) == 0u && t < rows) {
                float& to_y = at(y, (t * pc.M + row0 + n / 4u) * 4u);
                if (pc.acc_mode != 0u) to_y += first[g] + sum[0]; else to_y = first[g] + sum[0];
            }
        }
        if (h == 0u) shared_barrier();
    }
    zinc_chain_signal(chain);
    leave(chain, until);
}

// ---- The recurrent step ------------------------------------------------------------------------
// The words of ssm_decode_fused_pp_wait for a verify's tokens: a block for each of the 32
// heads, eight waves. A lane has half a row of its head's 128 x 128 state in registers.
typedef unsigned short HalfF4 __attribute__((ext_vector_type(4)));
// A lane's value v from lane `sel` of its half of the wave.
__device__ __forceinline__ float from_lane(float v, unsigned sel) {
    unsigned old;
    asm volatile("" : "=v"(old));
    return __uint_as_float(__builtin_amdgcn_permlane16(old, __float_as_uint(v), sel * 0x11111111u, sel * 0x11111111u, false, false));
}
template<int T>
__device__ __forceinline__ void step(const float* current_input, const unsigned char* conv_kernel, float* conv_state, const unsigned char* dt_bias, const float* alpha,
                                     const float* beta, const unsigned char* ssm_a, float* state, const float* z, const float* norm_weight, float* out,
                                     float* vec, unsigned* chain, const SsmPpWaitPush& px) {
    const unsigned until = arrive(chain);
    constexpr unsigned D = 128u, HALF = 64u, H = T / 2;
    __shared__ __align__(16) float4 qk[T][2][D / 4u]; // each token's normalized Q, then K
    __shared__ float vv[T][D], ob[T][D], ab[T][2];
    __shared__ __align__(16) float4 red[2][T];
    __shared__ unsigned last;
    reserve<sizeof qk + sizeof vv + sizeof ob + sizeof ab + sizeof red + 32u, kSmall>();
    const SsmDecodeFusedPush& pc = px.base;
    const unsigned me = threadIdx.x, lane = me & 31u, wid = (unsigned)__builtin_amdgcn_readfirstlane((int)(me >> 5));
    const unsigned G = pc.n_group, g = blockIdx.x % G, head = blockIdx.x, n = pc.n_tok, CC = pc.conv_channels;
    const unsigned qk_dim = D * G, stride = zinc_ssm_vec_stride(G), col = me >> 1, sub = me & 1u, i = me & 127u, kind = wid >> 2;
    // A thread's convolution channels: one of Q or K, and one of V, which two threads have.
    const unsigned from[2] = {kind * qk_dim + g * D, 2u * qk_dim + head * D}, ch[2] = {i, col};
    // The ring's rows, the oldest first.
    const unsigned so = pc.state_offset, ring[3] = {so * CC, (so == 2u ? 0u : so + 1u) * CC, (so == 0u ? 2u : so - 1u) * CC};
    float cw[2][4], w[2][3];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        if (pc.kernel_is_f16 != 0u) {
            const HalfF4 v = at((const HalfF4*)conv_kernel + from[c], ch[c] * 8u);
            cw[c][0] = zinc_half_to_float(v.x); cw[c][1] = zinc_half_to_float(v.y); cw[c][2] = zinc_half_to_float(v.z); cw[c][3] = zinc_half_to_float(v.w);
        } else {
            const F4 v = at((const F4*)conv_kernel + from[c], ch[c] * 16u);
            cw[c][0] = v.x; cw[c][1] = v.y; cw[c][2] = v.z; cw[c][3] = v.w;
        }
#pragma unroll
        for (unsigned k = 0; k < 3u; ++k) w[c][k] = at(conv_state + ring[k] + from[c], ch[c] * 4u);
    }
    const float bias = pc.dt_bias_is_f16 != 0u ? zinc_half_to_float(((const unsigned short*)dt_bias)[head]) : ((const float*)dt_bias)[head];
    const float slope = pc.ssm_a_is_f16 != 0u ? zinc_half_to_float(((const unsigned short*)ssm_a)[head]) : ((const float*)ssm_a)[head];
    const float nw = at(norm_weight + ((pc.gn_flags & 1u) != 0u ? head * D : 0u), i * 4u);
    // One address for a lane's 256 bytes, a line of the L2 cache: its stores must follow each other.
    const unsigned srow = (col * D + sub * HALF) * 4u, heads_state = head * D * D;
    float s[HALF];
    const F4* const now = (const F4*)&at(state + heads_state, srow);
#pragma unroll
    for (unsigned r = 0; r < HALF; r += 4u) {
        const F4 v4 = now[r / 4u];
        s[r] = v4.x; s[r + 1u] = v4.y; s[r + 2u] = v4.z; s[r + 3u] = v4.w;
        if (r % 8u == 4u) gently();
    }
    const auto put = [&](float* to) {
        F4* const line = (F4*)&at(to + heads_state, srow);
#pragma unroll
        for (unsigned r = 0; r < HALF; r += 4u) __builtin_nontemporal_store((F4){s[r], s[r + 1u], s[r + 2u], s[r + 3u]}, line + r / 4u);
    };
    if (px.n_replay != 0u) { // the tokens of the verify before that were kept (ssm_state_rollback)
#pragma nounroll
        for (unsigned tok = 0; tok < px.n_replay; ++tok) {
            const float* tv = vec + (size_t)tok * stride;
            const float d = at(tv + qk_dim + head * D, col * 4u), gg = tv[3u * qk_dim + head];
#pragma unroll
            for (unsigned r = 0; r < HALF; r += 4u) {
                const float4 k4 = at((const float4*)(tv + g * D + r), sub * HALF * 4u);
                s[r] = fmaf(gg, s[r], k4.x * d);
                s[r + 1u] = fmaf(gg, s[r + 1u], k4.y * d);
                s[r + 2u] = fmaf(gg, s[r + 2u], k4.z * d);
                s[r + 3u] = fmaf(gg, s[r + 3u], k4.w * d);
            }
        }
        put(state);
    }
    go<12>(chain, px.target);
    const auto inputs = [&](int c) {
        F8 v = {};
#pragma unroll
        for (unsigned t = 0; t < (unsigned)T; ++t) v[t] = at(current_input + (size_t)held(t, n) * CC + from[c], ch[c] * 4u);
        return v;
    };
    const F8 qk_in = inputs(0), v_in = inputs(1);
    float gate[H];
#pragma unroll
    for (unsigned k = 0; k < H; ++k) gate[k] = at(z + (size_t)held(kind * H + k, n) * pc.d_inner + head * D, i * 4u);
    float al = 0.0f, be = 0.0f;
    if (me < (unsigned)T) {
        al = alpha[(size_t)held(me, n) * pc.dt_rank + head];
        be = beta[(size_t)held(me, n) * pc.dt_rank + head];
    }
    zinc_res_sched_fence();
    // ssm_conv1d_prepare for every token: the convolution and SiLU, then Q's and K's sums of squares.
    F8 val = {};
#pragma nounroll
    for (unsigned t = 0; t < (unsigned)T; ++t) {
        const float in[2] = {qk_in[t], v_in[t]};
        float r[2];
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            float sum = fmaf(cw[c][0], w[c][0], 0.0f);
            sum = fmaf(cw[c][1], w[c][1], sum);
            sum = fmaf(cw[c][2], w[c][2], sum);
            sum = fmaf(cw[c][3], in[c], sum);
            r[c] = sum / (1.0f + expf(-sum));
            w[c][0] = w[c][1]; w[c][1] = w[c][2]; w[c][2] = in[c];
        }
        val[t] = r[0];
        if (sub == 0u) vv[t][col] = r[1];
    }
    // The first exchange of zinc_warp_sums<T>, but of values: lane l < 16 rounds its partner's
    // square alone and fuses its own with it.
    float p[H];
    const bool upper = (lane & 16u) != 0u;
#pragma unroll
    for (unsigned k = 0; k < H; ++k) {
        const float mine = upper ? val[H + k] : val[k], other = zinc_shfl_xor(upper ? val[k] : val[H + k], 16);
        const float a = upper ? other : mine, b = upper ? mine : other;
        float bb = __fmul_rn(b, b);
        asm volatile("" : "+v"(bb));
        p[k] = fmaf(a, a, bb);
        asm volatile("" : "+v"(p[k]));
    }
    zinc_warp_sums<(int)H, 8u>(p, lane);
    if ((lane & zinc_warp_sums_copies<T>()) == 0u) ((float*)&red[kind][zinc_warp_sums_base<T>(lane)])[wid & 3u] = p[0];
    if (me < (unsigned)T) {
        const float sp = logf(1.0f + expf(al + bias));
        ab[me][0] = expf(sp * slope);
        ab[me][1] = 1.0f / (1.0f + expf(-be));
        if (me + 1u < n) vec[(size_t)me * stride + 3u * qk_dim + head] = ab[me][0];
    }
#pragma unroll
    for (unsigned k = 0; k < H; ++k) gate[k] = zinc_ssm_gdn_gate(gate[k], pc.gn_flags);
    shared_barrier();
    {
        const float4 r = red[kind][lane & (unsigned)(T - 1)];
        float f = rsqrtf(fmaxf((r.x + r.z) + (r.y + r.w), 1e-12f));
        if (kind == 0u) f = f / sqrtf((float)pc.d_state);
#pragma unroll
        for (int t = 0; t < T; ++t) ((float*)qk[t][kind])[i] = val[t] * from_lane(f, (unsigned)t);
    }
    shared_barrier();
    // ssm_delta_net_regs2, token after token.
#pragma nounroll
    for (unsigned tok = 0; tok < n; ++tok) {
        const float v = vv[tok][col], gg = ab[tok][0], b = ab[tok][1];
        float4 k4[HALF / 4u];
        const float4 *kk = qk[tok][1] + 16u * sub, *qq = qk[tok][0] + 16u * sub;
#pragma unroll
        for (unsigned r = 0; r < HALF / 4u; ++r) k4[r] = kk[r];
        zinc_res_sched_fence();
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
        for (unsigned r = 0; r < HALF; r += 4u) {
            a0 = fmaf(s[r], k4[r / 4u].x, a0);
            a1 = fmaf(s[r + 1u], k4[r / 4u].y, a1);
            a2 = fmaf(s[r + 2u], k4[r / 4u].z, a2);
            a3 = fmaf(s[r + 3u], k4[r / 4u].w, a3);
        }
        float sk = (a0 + a1) + (a2 + a3);
        sk += zinc_shfl_xor(sk, 1);
        const float d = b * fmaf(-gg, sk, v);
        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
#pragma unroll
        for (unsigned r = 0; r < HALF; r += 4u) {
            if (r % 16u == 0u) asm volatile("" ::: "memory"); // the next four loads only now: fewer registers
            const float4 q4 = qq[r / 4u];
            s[r] = fmaf(gg, s[r], k4[r / 4u].x * d);
            s[r + 1u] = fmaf(gg, s[r + 1u], k4[r / 4u].y * d);
            s[r + 2u] = fmaf(gg, s[r + 2u], k4[r / 4u].z * d);
            s[r + 3u] = fmaf(gg, s[r + 3u], k4[r / 4u].w * d);
            c0 = fmaf(s[r], q4.x, c0);
            c1 = fmaf(s[r + 1u], q4.y, c1);
            c2 = fmaf(s[r + 2u], q4.z, c2);
            c3 = fmaf(s[r + 3u], q4.w, c3);
        }
        float o = (c0 + c1) + (c2 + c3);
        o += zinc_shfl_xor(o, 1);
        if (sub == 0u) {
            ob[tok][col] = o;
            if (tok + 1u < n) at(vec + (size_t)tok * stride + qk_dim + head * D, col * 4u) = d;
        }
    }
    shared_barrier();
    // ssm_gated_norm: a thread has value i of H tokens.
    float ov[H], q[H];
#pragma unroll
    for (unsigned k = 0; k < H; ++k) {
        ov[k] = ob[kind * H + k][i];
        q[k] = __fmul_rn(ov[k], ov[k]);
        asm volatile("" : "+v"(q[k]));
    }
    zinc_warp_sums<(int)H>(q, lane);
    if ((lane & zinc_warp_sums_copies<(int)H>()) == 0u) ((float*)&red[kind][zinc_warp_sums_base<(int)H>(lane)])[wid & 3u] = q[0];
    shared_barrier();
    {
        const float4 r = red[kind][lane & (H - 1u)];
        const float f = rsqrtf(((r.x + r.z) + (r.y + r.w)) / (float)pc.d_state + 1e-6f);
#pragma unroll
        for (unsigned k = 0; k < H; ++k) {
            float nv = __fmul_rn(ov[k], from_lane(f, k));
            nv = __fmul_rn(nv, nw);
            if (kind * H + k < n) at(out + (size_t)(kind * H + k) * pc.d_inner + head * D, i * 4u) = __fmul_rn(nv, gate[k]);
        }
    }
    zinc_chain_signal(chain);
    // What only later passes read. The other block with this group's Q and K may still have to
    // read their ring and the vectors of the verify before: the later of the two writes them.
    if (me == 0u) last = atomicAdd(chain + kStep + g, 1u) & 1u;
    shared_barrier();
    const bool both = last != 0u;
    // This part reads its pointers from the arguments again: kept from the start on, they would
    // push others out of the scalar registers.
    unsigned long long args = (unsigned long long)__builtin_amdgcn_kernarg_segment_ptr();
    asm volatile("" : "+s"(args));
    const auto arg = [&](unsigned k) { return (float*)*constant<unsigned long long>((const void*)(args + 8u * k)); };
    float *const ring_now = arg(2u), *const vectors = arg(12u); // conv_state and vec
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        if (c == 0 ? !both : sub != 0u) continue;
        const F8 v = inputs(c);
        float older = at(ring_now + ring[1] + from[c], ch[c] * 4u), newer = at(ring_now + ring[2] + from[c], ch[c] * 4u);
        asm volatile("s_wait_loadcnt 0" ::: "memory");
        unsigned r0 = ring[0], r1 = ring[1], r2 = ring[2];
#pragma nounroll
        for (unsigned t = 0; t < n; ++t) {
            float* const to = (t + 1u < n ? arg(13u + t) : ring_now) + from[c]; // conv_hist0 on, the last token's into the ring itself
            const float now = v[t];
            at(to + r1, ch[c] * 4u) = older;
            at(to + r2, ch[c] * 4u) = newer;
            at(to + r0, ch[c] * 4u) = now;
            older = newer; newer = now;
            const unsigned oldest = r0;
            r0 = r1; r1 = r2; r2 = oldest;
        }
    }
    if (both && kind == 1u)
#pragma nounroll
        for (unsigned t = 0; t + 1u < n; ++t) at(vectors + (size_t)t * stride + g * D, i * 4u) = ((const float*)qk[t][1])[i];
    put(arg(11u)); // state_out
    leave(chain, until);
}

// ---- The recurrent step of request slots ----------------------------------------------------------
// The words of ssm_decode_slot_rows, for each entry (a slot's tokens in this pass): a block
// of sixteen waves for the two heads with a group's Q and K. A lane has half a row of a
// head's state in registers. The host launches an even number of entries, so that every 32
// blocks take a processor each; the blocks of one without tokens only come and leave.
__device__ __forceinline__ void slot_step(const float* current_input, const unsigned char* conv_kernel, const float* conv_home, const unsigned char* dt_bias,
                                          const float* alpha, const float* beta, const unsigned char* ssm_a, float* state, const float* z, const float* norm_weight,
                                          float* out, float* conv_ring, float* vec_ring, unsigned* chain, const SsmSlotRowsPush& px) {
    const unsigned until = arrive(chain);
    constexpr unsigned D = 128u, HALF = 64u, T = 8u, H = T / 2u, BACK = ZINC_SSM_REPLAY_MAX;
    __shared__ __align__(16) float4 qk[T][2][D / 4u], old_k[BACK][D / 4u]; // each token's normalized Q, then K; the replayed tokens' K
    __shared__ float vo[T][2][D], old_d[BACK][2][D], ab[T][2][2], old_g[BACK][2]; // each head's V, then its outputs
    __shared__ __align__(16) float4 red[4][T];
    reserve<sizeof qk + sizeof old_k + sizeof vo + sizeof old_d + sizeof ab + sizeof old_g + sizeof red, kSmall>();
    const SsmDecodeFusedPush& pc = px.base;
    const unsigned e = blockIdx.y, flags = px.flags[e], n = flags & 255u;
    if (n == 0u) return leave(chain, until);
    const unsigned me = threadIdx.x, lane = me & 31u, wid = (unsigned)__builtin_amdgcn_readfirstlane((int)(me >> 5));
    const unsigned G = pc.n_group, CC = pc.conv_channels, g = blockIdx.x, slot = px.slot[e], row = px.row[e], pos = px.pos[e];
    const unsigned back = (flags >> 8) & 255u, home_taps = (flags >> 20) & 3u, home_first = (flags >> 24) & 3u;
    const unsigned qk_dim = D * G, stride = zinc_ssm_vec_stride(G), i = me & 127u, kind = wid >> 2, col = (me & 255u) >> 1, sub = me & 1u;
    const unsigned head = g + (wid >> 3) * G; // the head whose state this wave has
    // A thread's convolution channel: of Q, K or either head's V.
    const unsigned from = kind < 2u ? kind * qk_dim + g * D : 2u * qk_dim + (g + (kind - 2u) * G) * D;
    float *const taps = conv_ring + (size_t)slot * px.conv_rows * CC + from, *const vectors = vec_ring + (size_t)slot * px.vec_rows * stride;
    // The words of `pos` plus `more` in the rings, whose rows go round.
    const unsigned tap_row = pos % px.conv_rows, vector_row = pos % px.vec_rows;
    const auto tap_of = [&](unsigned more) { const unsigned r = tap_row + more; return (r < px.conv_rows ? r : r - px.conv_rows) * CC; };
    const auto vector_of = [&](unsigned more) { const unsigned r = vector_row + more; return (r < px.vec_rows ? r : r - px.vec_rows) * stride; };
    float cw[4], w[3];
    if (pc.kernel_is_f16 != 0u) {
        const HalfF4 v = at((const HalfF4*)conv_kernel + from, i * 8u);
        cw[0] = zinc_half_to_float(v.x); cw[1] = zinc_half_to_float(v.y); cw[2] = zinc_half_to_float(v.z); cw[3] = zinc_half_to_float(v.w);
    } else {
        const F4 v = at((const F4*)conv_kernel + from, i * 16u);
        cw[0] = v.x; cw[1] = v.y; cw[2] = v.z; cw[3] = v.w;
    }
#pragma unroll
    for (unsigned k = 0; k < 3u; ++k) // the three inputs before `pos`, the oldest first
        w[k] = at(k < home_taps ? conv_home + ((size_t)slot * 3u + (home_first + k) % 3u) * CC + from : taps + tap_of(px.conv_rows - 3u + k), i * 4u);
    float bias = 0.0f, slope = 0.0f;
    if (me < 2u * T) {
        const unsigned h = g + (me / T) * G;
        bias = pc.dt_bias_is_f16 != 0u ? zinc_half_to_float(((const unsigned short*)dt_bias)[h]) : ((const float*)dt_bias)[h];
        slope = pc.ssm_a_is_f16 != 0u ? zinc_half_to_float(((const unsigned short*)ssm_a)[h]) : ((const float*)ssm_a)[h];
    }
    const unsigned out_head = (g + (kind & 1u) * G) * D; // the outputs that this thread norms: of this head, value i of H tokens
    const float nw = at(norm_weight + ((pc.gn_flags & 1u) != 0u ? out_head : 0u), i * 4u);
    // The vectors of the tokens since the stored state go through shared memory: all lanes of a wave read the same K.
    if (me < 3u * D + 2u) {
        const unsigned word = me < D ? g * D + me : me < 3u * D ? qk_dim + (g + ((me - D) >> 7) * G) * D + (me & 127u) : 3u * qk_dim + g + (me & 1u) * G;
        float v[BACK];
#pragma unroll
        for (unsigned k = 0; k < BACK; ++k)
            if (k < back) v[k] = at(vectors, (vector_of(px.vec_rows - back + k) + word) * 4u);
#pragma unroll
        for (unsigned k = 0; k < BACK; ++k)
            if (k < back) *(me < D ? (float*)old_k[k] + me : me < 3u * D ? &old_d[k][0][me - D] : &old_g[k][me & 1u]) = v[k];
    }
    // One address for a lane's 256 bytes, a line of the L2 cache: its stores must follow each other.
    F4* const line = (F4*)&at(state + (size_t)slot * px.state_stride + head * D * D, (col * D + sub * HALF) * 4u);
    float s[HALF];
#pragma unroll
    for (unsigned r = 0; r < HALF; r += 4u) {
        const F4 v4 = line[r / 4u];
        s[r] = v4.x; s[r + 1u] = v4.y; s[r + 2u] = v4.z; s[r + 3u] = v4.w;
        if (r % 8u == 4u) gently();
    }
    if (back != 0u) {
        __syncthreads();
        const unsigned hh = wid >> 3;
#pragma nounroll
        for (unsigned k = 0; k < back; ++k) {
            const float d = old_d[k][hh][col], gg = old_g[k][hh];
#pragma unroll
            for (unsigned r = 0; r < HALF; r += 4u) {
                const float4 k4 = old_k[k][16u * sub + r / 4u];
                s[r] = fmaf(gg, s[r], k4.x * d);
                s[r + 1u] = fmaf(gg, s[r + 1u], k4.y * d);
                s[r + 2u] = fmaf(gg, s[r + 2u], k4.z * d);
                s[r + 3u] = fmaf(gg, s[r + 3u], k4.w * d);
            }
        }
        if (((flags >> 16) & 1u) != 0u)
#pragma unroll
            for (unsigned r = 0; r < HALF; r += 4u) __builtin_nontemporal_store((F4){s[r], s[r + 1u], s[r + 2u], s[r + 3u]}, line + r / 4u);
    }
    go<12>(chain, px.target);
    F8 in = {};
    F4 gate = {};
#pragma unroll
    for (unsigned t = 0; t < T; ++t) in[t] = at(current_input + (size_t)row * CC + from, (held(t, n) * CC + i) * 4u);
#pragma unroll
    for (unsigned k = 0; k < H; ++k) gate[k] = at(z + (size_t)row * pc.d_inner + out_head, (held((kind >> 1) * H + k, n) * pc.d_inner + i) * 4u);
    float al = 0.0f, be = 0.0f;
    if (me < 2u * T) {
        const size_t word = (size_t)(row + held(me % T, n)) * pc.dt_rank + g + (me / T) * G;
        al = alpha[word];
        be = beta[word];
    }
    zinc_res_sched_fence();
    // ssm_conv1d_prepare for every token: the convolution and SiLU, then Q's and K's sums of squares.
    F8 val = {};
#pragma nounroll
    for (unsigned t = 0; t < n; ++t) {
        const float now = in[t];
        float sum = fmaf(cw[0], w[0], 0.0f);
        sum = fmaf(cw[1], w[1], sum);
        sum = fmaf(cw[2], w[2], sum);
        sum = fmaf(cw[3], now, sum);
        w[0] = w[1]; w[1] = w[2]; w[2] = now;
        const float r = sum / (1.0f + expf(-sum));
        val[t] = r;
        if (kind >= 2u) vo[t][kind - 2u][i] = r;
        at(taps, (tap_of(t) + i) * 4u) = now;
    }
    if (kind < 2u) {
        // The first exchange of zinc_warp_sums<T>, but of values: lane l < 16 rounds its partner's
        // square alone and fuses its own with it.
        float p[H];
        const bool upper = (lane & 16u) != 0u;
#pragma unroll
        for (unsigned k = 0; k < H; ++k) {
            const float mine = upper ? val[H + k] : val[k], other = zinc_shfl_xor(upper ? val[k] : val[H + k], 16);
            const float a = upper ? other : mine, b = upper ? mine : other;
            float bb = __fmul_rn(b, b);
            asm volatile("" : "+v"(bb));
            p[k] = fmaf(a, a, bb);
            asm volatile("" : "+v"(p[k]));
        }
        zinc_warp_sums<(int)H, 8u>(p, lane);
        if ((lane & zinc_warp_sums_copies<(int)T>()) == 0u) ((float*)&red[kind][zinc_warp_sums_base<(int)T>(lane)])[wid & 3u] = p[0];
    }
    if (me < 2u * T) {
        const unsigned t = me % T, hh = me / T;
        const float sp = logf(1.0f + expf(al + bias)), gg = expf(sp * slope);
        ab[t][hh][0] = gg;
        ab[t][hh][1] = 1.0f / (1.0f + expf(-be));
        if (t < n) vectors[vector_of(t) + 3u * qk_dim + g + hh * G] = gg;
    }
#pragma nounroll
    for (unsigned k = 0; k < H; ++k) gate[k] = zinc_ssm_gdn_gate(gate[k], pc.gn_flags);
    asm volatile("" : "+v"(gate)); // now, not behind the tokens' steps
    shared_barrier();
    if (kind < 2u) {
        const float4 r = red[kind][lane & (T - 1u)];
        float f = rsqrtf(fmaxf((r.x + r.z) + (r.y + r.w), 1e-12f));
        if (kind == 0u) f = f / sqrtf((float)pc.d_state);
#pragma unroll
        for (unsigned t = 0; t < T; ++t) ((float*)qk[t][kind])[i] = val[t] * from_lane(f, t);
    }
    shared_barrier();
    // ssm_delta_net_regs2, token after token.
    const unsigned hh = wid >> 3;
#pragma nounroll
    for (unsigned tok = 0; tok < n; ++tok) {
        const float v = vo[tok][hh][col], gg = ab[tok][hh][0], b = ab[tok][hh][1];
        float4 k4[HALF / 4u];
        const float4 *kk = qk[tok][1] + 16u * sub, *qq = qk[tok][0] + 16u * sub;
#pragma unroll
        for (unsigned r = 0; r < HALF / 4u; ++r) k4[r] = kk[r];
        zinc_res_sched_fence();
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
        for (unsigned r = 0; r < HALF; r += 4u) {
            a0 = fmaf(s[r], k4[r / 4u].x, a0);
            a1 = fmaf(s[r + 1u], k4[r / 4u].y, a1);
            a2 = fmaf(s[r + 2u], k4[r / 4u].z, a2);
            a3 = fmaf(s[r + 3u], k4[r / 4u].w, a3);
        }
        float sk = (a0 + a1) + (a2 + a3);
        sk += zinc_shfl_xor(sk, 1);
        const float d = b * fmaf(-gg, sk, v);
        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
#pragma unroll
        for (unsigned r = 0; r < HALF; r += 4u) {
            if (r % 16u == 0u) asm volatile("" ::: "memory"); // the next four loads only now: fewer registers
            const float4 q4 = qq[r / 4u];
            s[r] = fmaf(gg, s[r], k4[r / 4u].x * d);
            s[r + 1u] = fmaf(gg, s[r + 1u], k4[r / 4u].y * d);
            s[r + 2u] = fmaf(gg, s[r + 2u], k4[r / 4u].z * d);
            s[r + 3u] = fmaf(gg, s[r + 3u], k4[r / 4u].w * d);
            c0 = fmaf(s[r], q4.x, c0);
            c1 = fmaf(s[r + 1u], q4.y, c1);
            c2 = fmaf(s[r + 2u], q4.z, c2);
            c3 = fmaf(s[r + 3u], q4.w, c3);
        }
        float o = (c0 + c1) + (c2 + c3);
        o += zinc_shfl_xor(o, 1);
        if (sub == 0u) {
            vo[tok][hh][col] = o;
            at(vectors, (vector_of(tok) + qk_dim + head * D + col) * 4u) = d;
        }
    }
    shared_barrier();
    // ssm_gated_norm.
    float ov[H], q[H];
#pragma unroll
    for (unsigned k = 0; k < H; ++k) {
        ov[k] = vo[(kind >> 1) * H + k][kind & 1u][i];
        q[k] = __fmul_rn(ov[k], ov[k]);
        asm volatile("" : "+v"(q[k]));
    }
    zinc_warp_sums<(int)H>(q, lane);
    if ((lane & zinc_warp_sums_copies<(int)H>()) == 0u) ((float*)&red[kind][zinc_warp_sums_base<(int)H>(lane)])[wid & 3u] = q[0];
    shared_barrier();
    {
        const float4 r = red[kind][lane & (H - 1u)];
        const float f = rsqrtf(((r.x + r.z) + (r.y + r.w)) / (float)pc.d_state + 1e-6f);
#pragma unroll
        for (unsigned k = 0; k < H; ++k) {
            const unsigned t = (kind >> 1) * H + k;
            float nv = __fmul_rn(ov[k], from_lane(f, k));
            nv = __fmul_rn(nv, nw);
            if (t < n) at(out + (size_t)row * pc.d_inner + out_head, (t * pc.d_inner + i) * 4u) = __fmul_rn(nv, gate[k]);
        }
    }
    zinc_chain_signal(chain);
    // What only the slot's next pass reads.
    if (kind == 1u)
#pragma nounroll
        for (unsigned t = 0; t < n; ++t) at(vectors, (vector_of(t) + g * D + i) * 4u) = ((const float*)qk[t][1])[i];
    leave(chain, until);
}

// ---- A mixer --------------------------------------------------------------------------------------
// 1. A block combines and norms one stream of one token.
// 2. The down projection. Eight blocks have the same 64 rows, each a kind of its own of an
//    eighth of the columns, so that these values of all tokens fit its shared memory; the
//    last of the eight adds up.
//      BF16: the plain kernel adds eight sums, over 256 columns of every stream each.
//      Q8_0: it adds two halves, a chain through the streams for each of 32 lanes. A kind
//      is every fourth lane of a half.
// 3. The up mix, 64 of the 2,048 outputs a block.
// 4. The first eight blocks go on to the four inject rows, which only later mixers read.
//    The last of them counts in chain[1].
// chain[0] counts 32, then 4, then 32. `parts` has the counts (words 36 on, or 52 for Q8_0:
// they never go back, eight divides what a launch adds), the inject rows' sums, and the others'.
enum { kGroupRows = 64, kKinds = 8, kGroupCounts = 36, kInjectParts = 64, kMixParts = 576 };
// Four BF16 rows a lane, eight weights of a kind of every stream: word i of stream s in row r
// at 16 (r % 2) + 4 s + i of pair[r / 2].
struct DownBf16 {
    Words32 pair[2];
    __device__ __forceinline__ void load(const unsigned char* a, unsigned kind, unsigned lane_bytes) {
#pragma unroll
        for (unsigned r = 0; r < 4u; ++r) {
#pragma unroll
            for (unsigned s = 0; s < 4u; ++s) {
                const U4 u = at((const U4*)a + r * 1024u + 256u * s + 32u * kind, lane_bytes);
                const unsigned n = 16u * (r & 1u) + 4u * s;
                Words32& to = pair[r >> 1];
                to[n] = u.x; to[n + 1u] = u.y; to[n + 2u] = u.z; to[n + 3u] = u.w;
            }
            gently();
        }
    }
};
// Two Q8_0 rows a lane, a block of every stream: word j of stream i's in row r at 8 i + j of q[r].
struct DownQ8 {
    Words32 q[2];
    Words8 scales;
    __device__ __forceinline__ void load(const unsigned char* a, unsigned lane_bytes) {
#pragma unroll
        for (unsigned i = 0; i < 4u; ++i)
#pragma unroll
            for (unsigned r = 0; r < 2u; ++r) {
                const unsigned char* const block = &at(a + r * 8704u + i * (64u * 34u), lane_bytes);
                uint4 lo, hi;
                scales[2u * i + r] = *(const unsigned short*)block;
                __builtin_memcpy(&lo, block + 2, 16);
                __builtin_memcpy(&hi, block + 18, 16);
                const unsigned n = 8u * i;
                q[r][n] = lo.x; q[r][n + 1u] = lo.y; q[r][n + 2u] = lo.z; q[r][n + 3u] = lo.w;
                q[r][n + 4u] = hi.x; q[r][n + 5u] = hi.y; q[r][n + 6u] = hi.z; q[r][n + 7u] = hi.w;
                gently();
            }
    }
};
// The sums of a block's kind, for its rows from row0 on and T tokens, in rows of `width`.
template<int T>
__device__ __forceinline__ void down_part(const float4 (&xs)[T][256], const DownBf16& w, float* out, unsigned width, unsigned row0, unsigned kind) {
    const unsigned lane = threadIdx.x & 31u, wid = threadIdx.x >> 5;
#pragma nounroll
    for (unsigned g = 0; g < (unsigned)T / 4u; ++g) {
        float sum[16];
        clear(sum);
#pragma nounroll
        for (unsigned s = 0; s < 4u; ++s) {
#pragma unroll
            for (int h = 0; h < 2; ++h) { // rows 2 h and 2 h + 1
                float q[2][8];
#pragma unroll
                for (unsigned r = 0; r < 2u; ++r)
#pragma unroll
                    for (unsigned i = 0; i < 4u; ++i) {
                        const unsigned u = pinned(w.pair[h][16u * r + 4u * s + i]);
                        q[r][2u * i] = bf16_lo(u); q[r][2u * i + 1u] = bf16_hi(u);
                    }
#pragma unroll
                for (int t = 0; t < 4; t += 2) {
                    const float4 *const even = &xs[4u * g + (unsigned)t][64u * s + lane], *const odd = even + 256;
                    const float4 a0 = even[0], a1 = even[32], b0 = odd[0], b1 = odd[32];
                    zinc_res_sched_fence();
                    float p[4]; // dot8
                    begin(p, q[0][1], q[1][1], a0.y, b0.x);
                    go_on(p, q[0][0], q[1][0], a0.x, b0.y);
                    go_on(p, q[0][2], q[1][2], a0.z, b0.w);
                    go_on(p, q[0][3], q[1][3], a0.w, b0.z);
                    go_on(p, q[0][4], q[1][4], a1.x, b1.y);
                    go_on(p, q[0][5], q[1][5], a1.y, b1.x);
                    go_on(p, q[0][6], q[1][6], a1.z, b1.w);
                    go_on(p, q[0][7], q[1][7], a1.w, b1.z);
                    add_plain<4>(sum, p, 2 * h, t);
                }
            }
            settle(sum);
        }
        zinc_warp_sums<16>(sum, lane);
        const unsigned n = zinc_warp_sums_base<16>(lane);
        if ((lane & zinc_warp_sums_copies<16>()) == 0u) out[(kind * (unsigned)T + 4u * g + n % 4u) * width + row0 + 4u * wid + n / 4u] = sum[0];
    }
}
template<int T>
__device__ __forceinline__ void down_part(const float4 (&xs)[T][256], const DownQ8& w, float* out, unsigned width, unsigned row0, unsigned kind) {
    constexpr int C = 2 * T, LEFT = zinc_warp_sums_left<C, 4u>();
    const unsigned lane = threadIdx.x & 31u, wid = threadIdx.x >> 5;
    float sum[C];
    clear(sum);
#pragma nounroll
    for (unsigned i = 0; i < 4u; ++i) {
        const float d[2] = {scale_of(w.scales[2u * i]), scale_of(w.scales[2u * i + 1u])};
#pragma unroll
        for (unsigned j = 0; j < 8u; ++j) {
            float q[2][4];
            int8x4(q[0], pinned(w.q[0][8u * i + j]));
            int8x4(q[1], pinned(w.q[1][8u * i + j]));
#pragma unroll
            for (int g = 0; g < T; g += 4) {
                const float4* const v = &xs[g][64u * i + 8u * j + (lane & 7u)];
                const float4 x[4] = {v[0], v[256], v[512], v[768]};
                zinc_res_sched_fence();
#pragma unroll
                for (int t = 0; t < 4; t += 2) {
                    float p[4];
                    dots4(p, q, x[t], x[t + 1]);
                    add_scaled<T>(sum, d, p, 0, g + t);
                }
            }
            settle(sum);
        }
    }
    // Lanes 8 r + m have rows 2 r and 2 r + 1; m stands for lane kind % 4 + 4 m of the plain kernel's wave.
    zinc_warp_sums<C, 4u>(sum, lane);
    const unsigned n = zinc_warp_sums_base<C, 4u>(lane);
#pragma unroll
    for (int f = 0; f < LEFT; ++f) {
        const unsigned c = n + (unsigned)f;
        out[(kind * (unsigned)T + c % (unsigned)T) * width + row0 + 8u * wid + 2u * (lane >> 3) + c / (unsigned)T] = sum[f];
    }
}
// `count` rows of all tokens, by the last block of their group: from the sums of its kinds.
template<bool Q8, int T>
__device__ __forceinline__ void add_up(const float* part, float* lo, unsigned width, unsigned row0, unsigned count, unsigned M, unsigned first, bool inject, unsigned rows) {
    const unsigned i = threadIdx.x, t = i / count, row = row0 + i % count;
    if (t >= rows || first + row >= M) return;
    float z[8], y;
#pragma unroll
    for (unsigned k = 0; k < 8u; ++k) z[k] = *(const float*)((const char*)part + ((k * (unsigned)T + t) * width + row) * 4u);
    if constexpr (Q8) y = (((z[0] + z[2]) + (z[1] + z[3])) + 0.0f) + (((z[4] + z[6]) + (z[5] + z[7])) + 0.0f);
    else {
#pragma unroll
        for (unsigned k = 0; k < 8u; ++k) z[k] = z[k] + 0.0f;
        y = ((z[0] + z[4]) + (z[2] + z[6])) + ((z[1] + z[5]) + (z[3] + z[7]));
    }
    lo[t * M + first + row] = inject ? y * 0.25f : y;
}
// Whether this block is the last of its group of N, all of whose sums it then sees.
template<int N>
__device__ __forceinline__ bool last_of(unsigned& shared, unsigned* count) {
    __syncthreads();
    if (threadIdx.x == 0u) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        shared = (atomicAdd(count, 1u) & (unsigned)(N - 1)) == (unsigned)(N - 1) ? 1u : 0u;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    __syncthreads();
    return shared != 0u;
}
// A thread's float4 of every second of T tokens from t0 on, to where `place` says.
template<int T, typename Place>
__device__ __forceinline__ void bring(const F4* from, unsigned lane_bytes, unsigned token_values, unsigned t0, unsigned rows, Place place) {
    F4 v[T / 2];
#pragma unroll
    for (unsigned c = 0; c < (unsigned)T / 2u; ++c) v[c] = *(const F4*)((const char*)from + (lane_bytes + held(t0 + 2u * c, rows) * token_values * 4u));
    zinc_res_sched_fence();
    const bool odd = (t0 & 1u) != 0u;
#pragma unroll
    for (unsigned c = 0; c < (unsigned)T / 2u; ++c) place(t0 + 2u * c) = make_float4(odd ? v[c].y : v[c].x, odd ? v[c].x : v[c].y, odd ? v[c].w : v[c].z, odd ? v[c].z : v[c].w);
}
template<bool Q8> struct DownWeights { typedef DownBf16 Type; };
template<> struct DownWeights<true> { typedef DownQ8 Type; };

template<bool Q8, int T>
__device__ __forceinline__ void mixer(float* res, const float* hid, float* lo, const float* wn, float* xn, const unsigned char* wd, const unsigned char* wu,
                                      float* mixed, float* acc, unsigned* chain, float* parts, const MixerPush& px) {
    const unsigned until = arrive(chain);
    const Qwen4NormDownUpPush& pc = px.p;
    constexpr bool BF16 = !Q8;
    __shared__ __align__(16) float4 xs[T][256];
    __shared__ __align__(16) float4 act[T][64];
    __shared__ float norm[32];
    __shared__ unsigned word;
    reserve<sizeof xs + sizeof act + sizeof norm + 16u, kSmall>();
    const unsigned rows = pc.signal >> 8, me = threadIdx.x, lane = me & 31u, wid = (unsigned)__builtin_amdgcn_readfirstlane((int)(me >> 5));
    const unsigned block = blockIdx.x, group = block / (unsigned)kKinds, kind = block % (unsigned)kKinds, M = pc.d.M;
    const unsigned token = block >> 2, stream = block & 3u, half = wid >> 3, k = me & 255u;
    // A thread's four values of a stream: k + 256 v and k + 256 (v + 4) for v = 2 half and 2 half + 1.
    float nw[2][2], r[2][2];
    const auto four = [&](float (&to)[2][2], const float* from) {
#pragma unroll
        for (unsigned v = 0; v < 2u; ++v)
#pragma unroll
            for (unsigned j = 0; j < 2u; ++j) to[v][j] = at(from + 512u * half + 256u * v + 1024u * j, k * 4u);
    };
    four(nw, wn + stream * 2048u);
    typename DownWeights<Q8>::Type down;
    const auto load_down = [&](unsigned row, unsigned pairs) { // Q8_0: of so many pairs of rows a wave
        if constexpr (BF16) down.load(wd + (size_t)row * 16384u, kind, lane * 16u);
        else if (half == 0u) down.load(wd + (size_t)row * 8704u + (32u * (kind >> 2) + (kind & 3u)) * 34u, (lane >> 3) % pairs * 17408u + (lane & 7u) * 136u);
    };
    load_down(group * (unsigned)kGroupRows + (BF16 ? 4u : 8u) * wid, 4u);
    // The up mix's weights, four outputs a wave. BF16: word i of stream s of output o at
    // 16 (o % 2) + 4 s + i of words[o / 2]. Q8_0: at 8 o + 2 s + i of words[0], the scale in
    // half o % 2 of scales[2 s + o / 2].
    const unsigned out0 = block * 64u + wid * 4u;
    Words32 words[BF16 ? 2 : 1];
    Words8 scales;
#pragma unroll
    for (unsigned o = 0; o < 4u; ++o) {
#pragma unroll
        for (unsigned s = 0; s < 4u; ++s) {
            const unsigned row = s * 2048u + out0 + o;
            if constexpr (BF16) {
                const U4 u = at((const U4*)(wu + (size_t)row * 512u), lane * 16u);
                const unsigned n = 16u * (o & 1u) + 4u * s;
                Words32& to = words[o >> 1];
                to[n] = u.x; to[n + 1u] = u.y; to[n + 2u] = u.z; to[n + 3u] = u.w;
            } else {
                const unsigned char* const from = wu + (size_t)row * 272u;
                const unsigned h = *(const unsigned short*)&at(from, (lane >> 2) * 34u), n = 2u * s + (o >> 1);
                scales[n] = (o & 1u) == 0u ? h : scales[n] | h << 16;
                uint2 u;
                __builtin_memcpy(&u, &at(from, (lane >> 2) * 34u + 2u + (lane & 3u) * 8u), 8);
                words[0][8u * o + 2u * s] = u.x; words[0][8u * o + 2u * s + 1u] = u.y;
            }
        }
        gently();
    }
    go<12>(chain, px.streams_target);
    float* const mine = res + (size_t)held(token, rows) * 8192u + stream * 2048u;
    four(r, mine);
    zinc_chain_wait(chain + 1, pc.ticket_base);
    const float inject = at(lo + held(token, rows) * pc.c.stride + 256u + stream, lane * 0u);
    zinc_chain_wait(chain, px.x_target);
    if (token < rows) {
        const float by = (1.0f / (1.0f + expf(-inject))) * 2.0f;
        float o[2][2], ss[2];
        four(o, hid + (size_t)token * 2048u);
#pragma unroll
        for (unsigned v = 0; v < 2u; ++v) {
            ss[v] = 0.0f;
#pragma unroll
            for (unsigned j = 0; j < 2u; ++j) {
                r[v][j] = __fmaf_rn(o[v][j], by, r[v][j]);
                ss[v] = __fmaf_rn(r[v][j], r[v][j], ss[v]);
            }
        }
#pragma unroll
        for (unsigned v = 0; v < 2u; ++v)
#pragma unroll
            for (unsigned j = 0; j < 2u; ++j) at(mine + 512u * half + 256u * v + 1024u * j, k * 4u) = r[v][j];
        zinc_warp_sums<2>(ss, lane);
        if ((lane & zinc_warp_sums_copies<2>()) == 0u) norm[(wid & 7u) + 8u * (2u * half + zinc_warp_sums_base<2>(lane))] = ss[0];
        shared_barrier();
        const float rinv = rsqrtf(zinc_warp_reduce_sum_full(norm[lane]) / 2048.0f + pc.c.eps);
        float* const to = xn + (size_t)token * 8192u + stream * 2048u + 512u * half;
#pragma unroll
        for (unsigned v = 0; v < 2u; ++v)
#pragma unroll
            for (unsigned j = 0; j < 2u; ++j) at(to + 256u * v + 1024u * j, k * 4u) = (r[v][j] * rinv) * nw[v][j];
    }
    zinc_chain_signal(chain);
    prefetch_code<8>();
    zinc_chain_wait(chain, pc.norm_target);
    {
        // BF16: values 4 i of the kind's 256 in stream s. Q8_0: values 4 (i / 8) of block kind % 4 + 4 (i % 8).
        const unsigned s = k >> 6, i = k & 63u;
        const unsigned from = BF16 ? s * 2048u + 256u * kind + 4u * i : s * 2048u + 1024u * (kind >> 2) + 32u * ((kind & 3u) + 4u * (i & 7u)) + 4u * (i >> 3);
        const unsigned to = BF16 ? 64u * s + (i >> 1) + 32u * (i & 1u) : k;
        bring<T>((const F4*)xn, from * 4u, 8192u, me >> 8, rows, [&](unsigned t) -> float4& { return xs[t][to]; });
    }
    shared_barrier();
    unsigned* const counts = (unsigned*)parts + (unsigned)kGroupCounts + (Q8 ? 16u : 0u);
    float* const sums = parts + (unsigned)kMixParts;
    if (BF16 || half == 0u) down_part<T>(xs, down, sums, 256u, group * (unsigned)kGroupRows, kind);
    if (last_of<kKinds>(word, counts + group)) {
        add_up<Q8, T>(sums, lo, 256u, group * (unsigned)kGroupRows, kGroupRows, M, 0u, false, rows);
        zinc_chain_signal(chain);
    }
    // The lane's stream values of the up mix, whose sums end with output n / T of token n % T in a lane.
    constexpr int C = 4 * T;
    unsigned my = lane; // else the compiler keeps a value of the down projection's loads in a register for this
    asm volatile("" : "+v"(my));
    const unsigned n = zinc_warp_sums_base<C>(my), up_token = n % (unsigned)T;
    float xv[4];
#pragma unroll
    for (unsigned s = 0; s < 4u; ++s) xv[s] = *(const float*)((const char*)(xn + s * 2048u) + (held(up_token, rows) * 8192u + out0 + n / (unsigned)T) * 4u);
    prefetch_code<8>();
    zinc_chain_wait(chain, pc.done_target);
    {
        const unsigned t0 = me >> 8;
        float la[T / 2];
#pragma unroll
        for (unsigned c = 0; c < (unsigned)T / 2u; ++c) la[c] = *(const float*)((const char*)lo + (held(t0 + 2u * c, rows) * pc.u.stride + k) * 4u);
        zinc_res_sched_fence();
        const unsigned f = k >> 2, to = ((f >> 1) + 32u * (f & 1u)) * 4u + ((k & 3u) ^ t0);
#pragma unroll
        for (unsigned c = 0; c < (unsigned)T / 2u; ++c) {
            const float z = la[c] * 0.25f;
            ((float*)act[t0 + 2u * c])[to] = z / (1.0f + expf(-z));
        }
    }
    shared_barrier();
    {
        float sum = 0.0f;
#pragma nounroll
        for (unsigned s = 0; s < 4u; ++s) {
            float dots[C]; // of the four outputs, T tokens each
            clear(dots);
#pragma unroll
            for (unsigned i = 0; i < 2u; ++i) { // four values
                float4 v[T];
#pragma unroll
                for (unsigned t = 0; t < (unsigned)T; ++t) v[t] = act[t][lane + 32u * i];
                zinc_res_sched_fence();
#pragma unroll
                for (int o = 0; o < 4; o += 2) {
                    float w4[2][4];
#pragma unroll
                    for (unsigned q = 0; q < 2u; ++q) {
                        if constexpr (BF16) {
                            const unsigned c = 16u * q + 4u * s + 2u * i, u0 = pinned(words[o >> 1][c]), u1 = pinned(words[o >> 1][c + 1u]);
                            w4[q][0] = bf16_lo(u0); w4[q][1] = bf16_hi(u0); w4[q][2] = bf16_lo(u1); w4[q][3] = bf16_hi(u1);
                        } else int8x4(w4[q], pinned(words[0][8u * ((unsigned)o + q) + 2u * s + i]));
                    }
#pragma unroll
                    for (int t = 0; t < T; t += 2) {
                        const float4 a = v[t], b = v[t + 1];
                        float p[4];
                        if constexpr (BF16) { // two sums of two products
                            begin(p, w4[0][1], w4[1][1], a.y, b.x);
                            go_on(p, w4[0][0], w4[1][0], a.x, b.y);
                            add_plain<T>(dots, p, o, t);
                            begin(p, w4[0][3], w4[1][3], a.w, b.z);
                            go_on(p, w4[0][2], w4[1][2], a.z, b.w);
                            add_plain<T>(dots, p, o, t);
                        } else { // one chain, scaled at its end
#pragma unroll
                            for (int c = 0; c < 4; ++c) p[c] = dots[(o + c / 2) * T + t + c % 2];
                            go_on(p, w4[0][0], w4[1][0], a.x, b.y);
                            go_on(p, w4[0][1], w4[1][1], a.y, b.x);
                            go_on(p, w4[0][2], w4[1][2], a.z, b.w);
                            go_on(p, w4[0][3], w4[1][3], a.w, b.z);
#pragma unroll
                            for (int c = 0; c < 4; ++c) dots[(o + c / 2) * T + t + c % 2] = p[c];
                        }
                    }
                }
                settle(dots);
            }
            if constexpr (Q8) {
#pragma unroll
                for (unsigned o = 0; o < 4u; ++o) {
                    const unsigned h = scales[2u * s + (o >> 1)];
                    const float d = zinc_half_to_float((unsigned short)((o & 1u) == 0u ? h & 0xffffu : h >> 16));
#pragma unroll
                    for (unsigned t = 0; t < (unsigned)T; ++t) dots[o * (unsigned)T + t] = __fmul_rn(dots[o * (unsigned)T + t], d);
                }
            }
            zinc_warp_sums<C>(dots, lane);
            const float xv_s = s < 2u ? (s == 0u ? xv[0] : xv[1]) : (s == 2u ? xv[2] : xv[3]);
            sum = __fmaf_rn(xv_s, 1.0f / (1.0f + expf(-dots[0])), sum);
            asm volatile("" : "+v"(sum));
        }
        my = threadIdx.x & 31u; // as above
        asm volatile("" : "+v"(my));
        const unsigned c = zinc_warp_sums_base<C>(my), t = c % (unsigned)T;
        if (t < rows && (my & zinc_warp_sums_copies<C>()) == 0u) {
            const unsigned to = (t * 2048u + out0 + c / (unsigned)T) * 4u;
            *(float*)((char*)mixed + to) = sum * 0.25f;
            *(float*)((char*)acc + to) = 0.0f;
        }
    }
    zinc_chain_signal(chain);
    if (group == 0u) {
        load_down(M > 256u && wid == 0u ? 256u : 0u, 2u);
        if (wid == 0u) down_part<T>(xs, down, parts + (unsigned)kInjectParts, 8u, 0u, kind);
        if (last_of<kKinds>(word, counts + 4u)) {
            add_up<Q8, T>(parts + (unsigned)kInjectParts, lo, 8u, 0u, 4u, M, 256u, true, rows);
            zinc_chain_signal(chain + 1);
        }
    }
    if ((pc.signal & kLast) == 0u) leave(chain, until);
}

// ---- The router --------------------------------------------------------------------------------------
// The words of moe_router_topk_bf16, the expert table too. An expert's row a wave, all of x in
// shared memory. The last block picks every token's experts and writes the table; only it counts.
template<int T>
__device__ __forceinline__ void router(const unsigned char* w, const float* x, float* logits, unsigned* out, unsigned* counter,
                                       unsigned* group, unsigned* chain, unsigned target, unsigned rows) {
    const unsigned until = arrive(chain);
    constexpr unsigned K = 2048u, E = 256u, NU = 8u;
    __shared__ __align__(16) float4 xs[T][K / 4u]; // later the table's words
    reserve<sizeof xs, (T > 4 ? kHalf : kSmall)>();
    unsigned* const words = (unsigned*)&xs[0][0]; // of an expert: which tokens use it, and in which of their eight places
    unsigned *const masks = words + E, &last = words[E + 8u];
    const unsigned me = threadIdx.x, lane = me & 31u, wid = (unsigned)__builtin_amdgcn_readfirstlane((int)(me >> 5)), e0 = blockIdx.x * 8u + wid;
    Words32 q;
#pragma unroll
    for (unsigned i = 0; i < 16u; ++i) {
        uint2 u;
        __builtin_memcpy(&u, &at(w + e0 * K * 2u + 256u * i, lane * 8u), 8);
        q[2u * i] = u.x; q[2u * i + 1u] = u.y;
        if ((i & 1u) == 1u) gently();
    }
    go<8>(chain, target);
    {
        F4 v[2 * T]; // a thread's float4 me and me + 256 of every token
#pragma unroll
        for (unsigned t = 0; t < (unsigned)T; ++t)
#pragma unroll
            for (unsigned c = 0; c < 2u; ++c) v[2u * t + c] = at((const F4*)(x + (size_t)held(t, rows) * K) + 256u * c, me * 16u);
        zinc_res_sched_fence();
#pragma unroll
        for (unsigned t = 0; t < (unsigned)T; ++t)
#pragma unroll
            for (unsigned c = 0; c < 2u; ++c) {
                const F4 u = v[2u * t + c];
                xs[t][me + 256u * c] = (t & 1u) == 0u ? make_float4(u.x, u.y, u.z, u.w) : make_float4(u.y, u.x, u.w, u.z);
            }
    }
    shared_barrier();
    float sum[T];
    clear(sum);
#pragma unroll
    for (unsigned i = 0; i < 16u; ++i) {
        float4 v[T];
#pragma unroll
        for (unsigned t = 0; t < (unsigned)T; ++t) v[t] = xs[t][lane + 32u * i];
        zinc_res_sched_fence();
        const unsigned u0 = pinned(q[2u * i]), u1 = pinned(q[2u * i + 1u]);
        const float f[4] = {bf16_lo(u0), bf16_hi(u0), bf16_lo(u1), bf16_hi(u1)};
        float p[T]; // dot4
#pragma unroll
        for (unsigned l = 0; l < 4u; ++l) {
#pragma unroll
            for (unsigned t = 0; t < (unsigned)T; ++t) {
                const unsigned n = l < 2u ? 1u - l : l, m = n ^ (t & 1u); // the second product first
                const float xv = m == 0u ? v[t].x : m == 1u ? v[t].y : m == 2u ? v[t].z : v[t].w;
                p[t] = l == 0u ? __fmul_rn(f[n], xv) : __fmaf_rn(f[n], xv, p[t]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (unsigned t = 0; t < (unsigned)T; ++t) sum[t] = sum[t] + p[t];
        settle(sum);
    }
    zinc_warp_sums<T>(sum, lane);
    if ((lane & zinc_warp_sums_copies<T>()) == 0u) {
#pragma unroll
        for (int f = 0; f < zinc_warp_sums_left<T>(); ++f) {
            const unsigned t = zinc_warp_sums_base<T>(lane) + (unsigned)f;
            if (t < rows) logits[t * E + e0] = sum[f];
        }
    }
    shared_barrier(); // all have read x
    words[me] = 0u;
    __syncthreads();
    if (me == 0u) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        last = atomicAdd(counter, 1u) == (unsigned)kBlocks - 1u;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    __syncthreads();
    if (last != 0u) {
        prefetch_code<8>();
        if (wid < rows) { // moe_router_topk's wave for a token
            const float* lg = logits + wid * E;
            unsigned* o = out + wid * 2u * NU;
            unsigned long long s[8];
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j) { const unsigned e = lane + 32u * j; s[j] = zinc_topk_key(lg[e], e); }
            zinc_top8_sort(s);
            unsigned long long mine = s[0];
#pragma unroll
            for (unsigned j = 1; j < 8u; ++j)
                if (lane == j) mine = s[j];
            const float picked = lane < NU ? zinc_topk_key_value(mine) : __int_as_float(0xff800000);
            if (lane < NU) { o[lane] = ~(unsigned)mine; atomicOr(words + ~(unsigned)mine, 1u << wid | lane << (8u + 3u * wid)); }
            // zinc_softmax_topk_wave's softmax
            const float maxl = zinc_shfl_uniform(picked, 0u);
            float wt = lane < NU ? expf(picked - maxl) : 0.0f;
            float wsum = wt;
#pragma unroll
            for (int b = 16; b > 0; b >>= 1) wsum += zinc_shfl_xor(wsum, b);
            const float inv = (wsum > 0.0f) ? 1.0f / wsum : 0.0f;
            if (lane < NU) o[NU + lane] = __float_as_uint(wt * inv);
        }
        if (me == 0u) *counter = 0u;
        shared_barrier();
        // Thread e has expert e: its pairs in the order of the tokens, and how many experts with a
        // smaller number have any.
        const unsigned mine = words[me], mask = (unsigned)__ballot(mine != 0u);
        if (lane == 0u) masks[wid] = mask;
        unsigned long long list = 0ull;
        unsigned n = 0u;
#pragma unroll
        for (unsigned t = 0; t < (unsigned)T; ++t)
            if ((mine >> t & 1u) != 0u) { list |= (unsigned long long)(t * NU + (mine >> (8u + 3u * t) & 7u)) << (8u * n); ++n; }
        shared_barrier();
        unsigned before = __popc(mask & ((1u << lane) - 1u)), all = 0u;
#pragma unroll
        for (unsigned v = 0; v < 8u; ++v) {
            const unsigned c = __popc(masks[v]);
            all += c;
            if (v < wid) before += c;
        }
        if (n != 0u) *(uint4*)(group + 4u + 4u * before) = make_uint4(me, n, (unsigned)list, (unsigned)(list >> 32));
        if (me == 0u) group[0] = all;
        zinc_chain_signal(chain);
    }
    leave(chain, until);
}

// ---- The experts ----------------------------------------------------------------------------------------
// A wave takes its row, or rows, of one expert after another in the order of the router's table,
// with the next AHEAD experts' weights on their way or there: two superblocks of a row a wave, a
// half-wave each, whose words are zinc_q4k_deq16_shared's 16 weights a lane.
struct GateUpPush { ExpertsGroupPush p; unsigned x_target, table_target, flags; };
struct DownPush { ExpertsGroupPush p; unsigned table_target, act_target, flags; };
// Where float4 f of 512 (or 128) lies in shared memory: the lanes of a wave load neighbours, 32
// for each of the four of a superblock's part.
__device__ __forceinline__ unsigned place_of(unsigned f) {
    return (f >> 7 & 3u) << 7 | (f >> 5 & 1u) << 6 | (f >> 3 & 1u) << 5 | (f >> 6 & 1u) << 4 | (f >> 4 & 1u) << 3 | (f & 1u) << 2 | (f >> 1 & 3u);
}
// A lane's place in the superblocks 2 row and 2 row + 1 of a matrix.
struct Q4Lane {
    unsigned header, words;
    ZincQ4kScaleLane scale;
    __device__ __forceinline__ explicit Q4Lane(unsigned block) : scale(zinc_q4k_scale_lane(threadIdx.x & 31u)) {
        const unsigned lane = threadIdx.x & 31u, itid = lane & 15u;
        header = (block + (lane >> 4)) * 144u;
        words = header + 16u + 32u * (itid >> 3) + 4u * (2u * (itid & 3u) + (itid >> 2 & 1u));
    }
};
// N rows' (or matrices') parts on their way.
template<unsigned N> struct Q4Rows {
    uint4 h[N];
    unsigned q0[N], q1[N];
    template<typename From>
    __device__ __forceinline__ void load(const Q4Lane& lane, From from) {
        unsigned header = lane.header, words = lane.words; // 32 bits here: the loads would else get 64-bit sums
        asm volatile("" : "+v"(header), "+v"(words));
#pragma unroll
        for (unsigned r = 0; r < N; ++r) {
            const char* const a = from(r);
            h[r] = at((const uint4*)a, header);
            q0[r] = at((const unsigned*)a, words);
            q1[r] = at((const unsigned*)(a + 64), words);
        }
        zinc_res_sched_fence();
    }
    // The weights of parts r and r + 1, k at w[k] and w[16 + (k ^ 1)]: in different banks.
    __device__ __forceinline__ void weights(F32v& w, unsigned r, const Q4Lane& lane) const {
        float o[2][16];
#pragma unroll
        for (unsigned m = 0; m < 2u; ++m)
            zinc_q4k_deq16_shared({0u, 0u, 0u, 0u, pinned(q0[r + m]), pinned(q1[r + m])},
                                  zinc_q4k_scale_value({h[r + m].x, h[r + m].y, h[r + m].z, h[r + m].w, 0u, 0u}, lane.scale), o[m]);
#pragma unroll
        for (unsigned k = 0; k < 16u; ++k) { w[k] = o[0][k]; w[16u + (k ^ 1u)] = o[1][k]; }
        asm volatile("" : "+v"(w));
    }
};
__device__ __forceinline__ float weight_of(const F32v& w, unsigned m, unsigned k) { return m == 0u ? w[k] : w[16u + (k ^ 1u)]; }
// `body(u, a)` for expert u = 0 .. used - 1, whose weights are in slot a of AHEAD.
template<unsigned AHEAD, typename Body>
__device__ __forceinline__ void each_expert(unsigned used, Body body) {
#pragma nounroll
    for (unsigned u = 0;; u += AHEAD) {
#pragma unroll
        for (unsigned a = 0; a < AHEAD; ++a) {
            body(u + a, a);
            if (u + a + 1u >= used) return;
        }
    }
}
// Pair j of a table entry {expert, pairs, their eight bytes}.
__device__ __forceinline__ unsigned pair_of(const U4& e, unsigned j) { return (j < 4u ? e.z >> (8u * j) : e.w >> (8u * (j - 4u))) & 255u; }

// The words of dmmv_q4k_experts_gu_grouped_v2. A wave has a row of the gate and of the up
// matrix: the shared expert's first, while the router works, then every expert's.
template<int T, unsigned AHEAD>
__device__ __forceinline__ void gate_up(const unsigned* a_gate, const unsigned* a_up, const float* x, float* act, const unsigned* group,
                                        const unsigned char* sh_gate, const unsigned char* sh_up, const float* sh_gi, float* gate_scalar,
                                        unsigned* chain, const GateUpPush& px) {
    const unsigned until = arrive(chain);
    constexpr unsigned NU = 8u, M = 512u, STRIDE = (NU + 1u) * M;
    constexpr int C = 2 * T;
    __shared__ __align__(16) float4 xs[T][512];
    reserve<sizeof xs>();
    const unsigned me = threadIdx.x, lane = me & 31u, wid = (unsigned)__builtin_amdgcn_readfirstlane((int)(me >> 5)), row = blockIdx.x * 16u + wid, rows = px.p.T;
    // The shared expert's: eight blocks of 32 values a round, four lanes each. Words 0 and 1 of round
    // s of matrix m at 4 s + 2 m, the scale at 2 s + m.
    Words32 sq;
    U16 sd;
    asm volatile("" : "=v"(sq), "=v"(sd));
    const unsigned block_at = (lane >> 2) * 34u, words_at = block_at + 2u + (lane & 3u) * 8u;
#pragma unroll
    for (unsigned s = 0; s < 8u; ++s) {
#pragma unroll
        for (unsigned m = 0; m < 2u; ++m) {
            const unsigned char* const from = (m == 0u ? sh_gate : sh_up) + (size_t)row * 2176u;
            uint2 u;
            __builtin_memcpy(&u, &at(from, words_at) + s * 272u, 8);
            sd[2u * s + m] = *(const unsigned short*)(&at(from, block_at) + s * 272u);
            sq[4u * s + 2u * m] = u.x; sq[4u * s + 2u * m + 1u] = u.y;
        }
        gently();
    }
    const bool scalar = blockIdx.x == 0u && wid < (unsigned)T; // of the shared expert's gate: a wave a token
    F4 gi[16];
#pragma unroll
    for (unsigned i = 0; i < 16u; ++i) gi[i] = F4(0.0f);
    if (scalar)
#pragma unroll
        for (unsigned i = 0; i < 16u; ++i) gi[i] = at((const F4*)sh_gi + 32u * i, lane * 16u);
    go<8>(chain, px.x_target);
    {
        F4 v[T];
#pragma unroll
        for (unsigned t = 0; t < (unsigned)T; ++t) v[t] = *(const F4*)((const char*)(x + (size_t)held(t, rows) * 2048u) + me * 16u);
        zinc_res_sched_fence();
        const unsigned to = place_of(me);
#pragma unroll
        for (unsigned t = 0; t < (unsigned)T; ++t) xs[t][to] = make_float4(v[t].x, v[t].y, v[t].z, v[t].w);
    }
    shared_barrier();
    {
        float sum[C];
        clear(sum);
        const unsigned x_at = place_of(2u * lane);
#pragma nounroll
        for (unsigned s = 0; s < 8u; ++s) {
            float q[2][8], d[2];
#pragma unroll
            for (unsigned m = 0; m < 2u; ++m) {
                d[m] = scale_of(sd[2u * s + m]);
                const unsigned u0 = pinned(sq[4u * s + 2u * m]), u1 = pinned(sq[4u * s + 2u * m + 1u]);
#pragma unroll
                for (unsigned k = 0; k < 8u; ++k) q[m][k] = int8(k < 4u ? u0 : u1, k & 3u);
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float4* const v = &xs[t][x_at] + (s >> 1) * 128u + (s & 1u) * 16u;
                const float4 a = v[0], b = v[4];
                const float vs[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                float p[2];
#pragma unroll
                for (unsigned i = 0; i < 8u; ++i) {
                    const unsigned k = i < 2u ? 1u - i : i; // the second product first
#pragma unroll
                    for (unsigned m = 0; m < 2u; ++m) p[m] = i == 0u ? __fmul_rn(q[m][k], vs[k]) : __fmaf_rn(q[m][k], vs[k], p[m]);
                }
#pragma unroll
                for (int m = 0; m < 2; ++m) sum[m * T + t] = __fmaf_rn(d[m], p[m], sum[m * T + t]);
                if (t % 2 == 1) zinc_res_sched_fence();
            }
            settle(sum);
        }
        zinc_warp_sums<C>(sum, lane); // a lane keeps one sum: gate's below 16, up's from there on
        const unsigned t = zinc_warp_sums_base<C>(lane) % (unsigned)T;
        const float up = zinc_shfl_xor(sum[0], 16), g = sum[0];
        if (lane < 16u && (lane & zinc_warp_sums_copies<C>()) == 0u && t < rows) act[t * STRIDE + NU * M + row] = (g / (1.0f + expf(-g))) * up;
    }
    if (scalar) {
        float sum = 0.0f;
#pragma unroll
        for (unsigned i = 0; i < 16u; ++i) {
            const float4 v = xs[wid][place_of(lane + 32u * i)];
            sum = sum + dot4(gi[i].x, gi[i].y, gi[i].z, gi[i].w, v);
        }
        sum = zinc_q4k_wave_sum(sum);
        if (lane == 0u && wid < rows) gate_scalar[wid] = sum;
    }
    go<14>(chain, px.table_target, 0u);
    asm volatile("s_dcache_inv\n\ts_wait_kmcnt 0" ::: "memory"); // the table is read by scalar loads
    const unsigned* const list = zinc_after_wait(group);
    const unsigned used = *constant<unsigned>(list);
    const auto* const table = constant<U4>(list + 4);
    const auto entry = [&](unsigned u) { return table[u < used ? u : used - 1u]; };
    const Q4Lane at_lane(row * 8u);
    Q4Rows<2> f[AHEAD][4]; // gate and up
    U4 e[AHEAD + 1u];
    const auto load = [&](Q4Rows<2>& to, unsigned expert, unsigned i) {
        to.load(at_lane, [&](unsigned m) { return (const char*)(m == 0u ? a_gate : a_up) + (size_t)expert * px.p.slice_a + 288u * i; });
    };
#pragma unroll
    for (unsigned a = 0; a < AHEAD; ++a) {
        e[a] = entry(a);
#pragma unroll
        for (unsigned i = 0; i < 4u; ++i) load(f[a][i], e[a].x, i);
    }
    e[AHEAD] = entry(AHEAD);
    each_expert<AHEAD>(used, [&](unsigned u, unsigned a) __attribute__((always_inline)) {
        const U4 now = e[a], next = e[AHEAD];
        e[a] = next;
        e[AHEAD] = entry(u + AHEAD + 1u);
        F16v sums; // of up to eight pairs' gate, then of their up
        asm volatile("" : "=v"(sums));
#pragma unroll
        for (unsigned i = 0; i < 4u; ++i) { // superblocks 2 i and 2 i + 1
            F32v w;
            f[a][i].weights(w, 0u, at_lane);
            load(f[a][i], next.x, i);
#pragma nounroll
            for (unsigned j = 0; j < now.y; ++j) {
                const float4* const v = &xs[pair_of(now, j) / NU][lane] + 128u * i;
                const float4 v0 = v[0], v1 = v[32], v2 = v[64], v3 = v[96];
                zinc_res_sched_fence();
                const float vs[16] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w};
                float p[4][2];
#pragma unroll
                for (unsigned l = 0; l < 4u; ++l) { // zinc_q4k_dot16<true>'s orders: y, x, z, w, but the last of the four x, y, z, w
#pragma unroll
                    for (unsigned c = 0; c < 4u; ++c) {
                        const unsigned k = 4u * c + (c < 3u && l < 2u ? 1u - l : l);
#pragma unroll
                        for (unsigned m = 0; m < 2u; ++m) p[c][m] = l == 0u ? __fmul_rn(weight_of(w, m, k), vs[k]) : __fmaf_rn(weight_of(w, m, k), vs[k], p[c][m]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
#pragma unroll
                for (unsigned c = 1; c < 4u; ++c)
#pragma unroll
                    for (unsigned m = 0; m < 2u; ++m) p[0][m] = p[0][m] + p[c][m];
                sums[j] = (i == 0u ? 0.0f : sums[j]) + p[0][0];
                sums[8u + j] = (i == 0u ? 0.0f : sums[8u + j]) + p[0][1];
            }
        }
        float s[16];
#pragma unroll
        for (unsigned k = 0; k < 16u; ++k) s[k] = sums[k];
        zinc_warp_sums<16>(s, lane);
        const unsigned j = lane >> 1 & 7u, pair = ((j < 4u ? now.z : now.w) >> (8u * (j & 3u))) & 255u;
        const float up = zinc_shfl_xor(s[0], 16), g = s[0];
        if (lane < 16u && (lane & 1u) == 0u && j < now.y) at(act + row, (pair / NU * STRIDE + pair % NU * M) * 4u) = (g / (1.0f + expf(-g))) * up;
    });
    __syncthreads();
    zinc_chain_signal(chain);
    leave(chain, until);
}

// The words of dmmv_q4k_experts_down_grouped_v2. A wave has four rows of every expert. The
// pairs' activations come through shared memory, eight pairs at a time with the next eight on
// their way; the shared expert's of all tokens first. Its sums wait there for each token's own
// order, in which the block then adds them up.
template<int T, unsigned AHEAD>
__device__ __forceinline__ void down(const unsigned* a_down, const float* act, float* y, const unsigned* routing, const unsigned char* sh_down,
                                     const float* gate_scalar, const unsigned* group, unsigned* chain, const DownPush& px) {
    const unsigned until = arrive(chain);
    constexpr unsigned NU = 8u, NP = (unsigned)T * NU, M = 2048u, K = 512u, WAVES = 16u, R = 4u;
    __shared__ __align__(16) float4 xs[2][8][K / 4u];
    __shared__ float dots[WAVES * R][NP + (unsigned)T];
    __shared__ unsigned list[NP + 8u]; // where in act each pair's values are: the shared expert's eight, then all in the order of the table
    reserve<sizeof xs + sizeof dots + sizeof list, kSmall + 8192u>();
    const unsigned me = threadIdx.x, lane = me & 31u, wid = (unsigned)__builtin_amdgcn_readfirstlane((int)(me >> 5));
    const unsigned rows = px.p.T, row0 = (blockIdx.x * WAVES + wid) * R;
    Words8 sd; // of row 2 h + m, block b: at 4 b + 2 h + m, its two words at twice that
    U16 sq;
    asm volatile("" : "=v"(sq), "=v"(sd));
#pragma unroll
    for (unsigned r = 0; r < R; ++r)
#pragma unroll
        for (unsigned b = 0; b < 2u; ++b) {
            const unsigned char* const from = sh_down + (size_t)(row0 + r) * 544u + 272u * b;
            uint2 u;
            __builtin_memcpy(&u, &at(from, (lane >> 2) * 34u + 2u + (lane & 3u) * 8u), 8);
            const unsigned n = 4u * b + r;
            sd[n] = *(const unsigned short*)&at(from, (lane >> 2) * 34u);
            sq[2u * n] = u.x; sq[2u * n + 1u] = u.y;
            gently();
        }
    prefetch_code<4>();
    zinc_chain_wait(chain, px.table_target);
    asm volatile("s_dcache_inv\n\ts_wait_kmcnt 0" ::: "memory");
    const unsigned* const table_at = zinc_after_wait(group);
    const unsigned used = *constant<unsigned>(table_at);
    const auto* const table = constant<U4>(table_at + 4);
    const auto entry = [&](unsigned u) { return table[u < used ? u : used - 1u]; };
    if (wid < 2u) { // thread u has expert u: how many pairs come before its own
        uint4 mine = make_uint4(0u, 0u, 0u, 0u);
        unsigned upto[2];
#pragma unroll
        for (unsigned c = 0; c < 2u; ++c) {
            const uint4 u = lane + 32u * c < used ? ((const uint4*)(table_at + 4u))[lane + 32u * c] : make_uint4(0u, 0u, 0u, 0u);
            if (c == wid) mine = u;
            upto[c] = u.y;
#pragma unroll
            for (unsigned o = 1u; o < 32u; o <<= 1) {
                const unsigned less = __shfl_up(upto[c], o);
                if (lane >= o) upto[c] += less;
            }
        }
        const unsigned start = (wid == 0u ? upto[0] : upto[1] + __shfl(upto[0], 31)) - mine.y;
#pragma unroll
        for (unsigned m = 0; m < 8u; ++m)
            if (m < mine.y) {
                const unsigned pair = ((m < 4u ? mine.z >> (8u * m) : mine.w >> (8u * (m - 4u))) & 255u);
                list[8u + start + m] = (pair / NU * (NU + 1u) + pair % NU) * (K * 4u);
            }
    } else if (wid == 2u && lane < 8u) list[lane] = (held(lane, rows) * (NU + 1u) + NU) * (K * 4u);
    const Q4Lane at_lane(row0 * 2u);
    Q4Rows<R> f[AHEAD];
    U4 e[AHEAD + 1u];
    const auto load = [&](unsigned a) { f[a].load(at_lane, [&](unsigned r) { return (const char*)a_down + (size_t)e[a].x * px.p.slice_a + 288u * r; }); };
#pragma unroll
    for (unsigned a = 0; a < AHEAD; ++a) { e[a] = entry(a); load(a); }
    e[AHEAD] = entry(AHEAD);
    go<16>(chain, px.act_target);
    // Two float4 of the pairs 8 s + wid / 4 and four after it, on their way to shared memory.
    F4 next[2];
    const unsigned to = place_of(me & 127u), first = wid >> 2;
    const auto fetch = [&](unsigned s) {
#pragma unroll
        for (unsigned c = 0; c < 2u; ++c) next[c] = *(const F4*)((const char*)act + (list[8u * s + first + 4u * c] + (me & 127u) * 16u));
        zinc_res_sched_fence();
    };
    const auto put = [&](unsigned s) {
#pragma unroll
        for (unsigned c = 0; c < 2u; ++c) xs[s & 1u][first + 4u * c][to] = make_float4(next[c].x, next[c].y, next[c].z, next[c].w);
        shared_barrier();
    };
    fetch(0u);
    put(0u);
    fetch(1u);
    { // the shared expert
        constexpr int C = (int)R * T;
        float sum[C];
        clear(sum);
        const float4* const v = &xs[0][0][place_of(2u * lane)];
#pragma nounroll
        for (unsigned bh = 0; bh < 4u; ++bh) { // block b of rows 2 h and 2 h + 1
            const unsigned b = bh >> 1, h = bh & 1u;
            float q[2][8], d[2];
#pragma unroll
            for (unsigned m = 0; m < 2u; ++m) {
                d[m] = scale_of(sd[2u * bh + m]);
                const unsigned u0 = pinned(sq[4u * bh + 2u * m]), u1 = pinned(sq[4u * bh + 2u * m + 1u]);
#pragma unroll
                for (unsigned i = 0; i < 8u; ++i) q[m][i] = int8(i < 4u ? u0 : u1, i & 3u);
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float4 v0 = v[128u * (unsigned)t + 16u * b], v1 = v[128u * (unsigned)t + 16u * b + 4u];
                const float vs[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                float p[2];
#pragma unroll
                for (unsigned l = 0; l < 8u; ++l) {
                    const unsigned i = l < 2u ? 1u - l : l; // the second product first
#pragma unroll
                    for (unsigned m = 0; m < 2u; ++m) p[m] = l == 0u ? __fmul_rn(q[m][i], vs[i]) : __fmaf_rn(q[m][i], vs[i], p[m]);
                }
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    float &low = sum[m * T + t], &high = sum[(2 + m) * T + t];
                    const float now = __fmaf_rn(d[m], p[m], h == 0u ? low : high);
                    if (h == 0u) low = now; else high = now;
                }
            }
            settle(sum);
        }
        zinc_warp_sums<C>(sum, lane);
        if ((lane & zinc_warp_sums_copies<C>()) == 0u) {
            const unsigned c = zinc_warp_sums_base<C>(lane);
            dots[wid * R + c / (unsigned)T][NP + c % (unsigned)T] = sum[0];
        }
    }
    unsigned k = 8u; // the pair's place in the list
    each_expert<AHEAD>(used, [&](unsigned u, unsigned a) __attribute__((always_inline)) {
        F32v w[R / 2u];
#pragma unroll
        for (unsigned h = 0; h < R / 2u; ++h) f[a].weights(w[h], 2u * h, at_lane);
        const U4 now = e[a];
        e[a] = e[AHEAD];
        e[AHEAD] = entry(u + AHEAD + 1u);
        load(a);
#pragma nounroll
        for (unsigned j = 0; j < now.y; ++j, ++k) {
            if ((k & 7u) == 0u) { put(k >> 3); fetch((k >> 3) < rows ? (k >> 3) + 1u : rows); }
            const float4* const v = &xs[(k >> 3) & 1u][k & 7u][lane];
            float s[R];
#pragma unroll
            for (unsigned part = 0; part < 2u; ++part) { // eight values at a time: fewer registers
                const float4 v0 = v[64u * part], v1 = v[64u * part + 32u];
                zinc_res_sched_fence();
                const float vs[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                for (unsigned h = 0; h < R / 2u; ++h) {
                    float p[2][2];
#pragma unroll
                    for (unsigned l = 0; l < 4u; ++l) { // zinc_q4k_dot16<false>'s order: y, x, z, w
#pragma unroll
                        for (unsigned c = 0; c < 2u; ++c) {
                            const unsigned i = 4u * c + (l < 2u ? 1u - l : l);
#pragma unroll
                            for (unsigned m = 0; m < 2u; ++m) p[c][m] = l == 0u ? __fmul_rn(weight_of(w[h], m, 8u * part + i), vs[i]) : __fmaf_rn(weight_of(w[h], m, 8u * part + i), vs[i], p[c][m]);
                        }
                        __builtin_amdgcn_sched_barrier(0);
                    }
#pragma unroll
                    for (unsigned m = 0; m < 2u; ++m) s[2u * h + m] = part == 0u ? p[0][m] + p[1][m] : 0.0f + ((s[2u * h + m] + p[0][m]) + p[1][m]);
                }
                settle(s);
            }
            zinc_warp_sums<(int)R>(s, lane);
            if ((lane & zinc_warp_sums_copies<(int)R>()) == 0u) dots[wid * R + zinc_warp_sums_base<(int)R>(lane)][pair_of(now, j)] = s[0];
        }
    });
    __syncthreads();
    const unsigned r = me / (unsigned)T, t = me % (unsigned)T;
    if (r < WAVES * R && t < rows) { // the routed experts by their weights, then the shared one by its gate
        const float4* rw = (const float4*)(routing + t * 2u * NU + NU);
        const float4 wa = rw[0], wb = rw[1];
        const float gs = gate_scalar[t], by[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
        float* const at_y = y + (size_t)t * M + blockIdx.x * WAVES * R + r;
        const float y0 = *at_y;
        float sum = 0.0f;
#pragma unroll
        for (unsigned i = 0; i < NU; ++i) sum = __fmaf_rn(by[i], dots[r][t * NU + i], sum);
        sum = __fmaf_rn(1.0f / (1.0f + expf(-gs)), dots[r][NP + t], sum);
        *at_y = y0 + sum;
    }
    zinc_chain_signal(chain);
    if ((px.flags & kLast) == 0u) leave(chain, until);
}
} // namespace resident
} // namespace wide
} // namespace qwen4_rows

// WAVES: waves a SIMD, which decides how many registers each may have (8: 192, 7: 216, 6: 256).
#define QWEN4_RESIDENT(NAME, THREADS, WAVES) extern "C" __global__ __launch_bounds__(THREADS) __attribute__((amdgpu_waves_per_eu(WAVES))) void NAME
#define QWEN4_RESIDENT_ROWS(T)                                                                                                                             \
    QWEN4_RESIDENT(qwen4_resident##T##_mixer_q8, 512, 8)(float* res, const float* hid, float* lo, const float* wn, float* xn, const unsigned char* wd,    \
        const unsigned char* wu, float* mixed, float* acc, unsigned* chain, float* parts, qwen4_rows::MixerPush pc) {                                     \
        qwen4_rows::wide::resident::mixer<true, T>(res, hid, lo, wn, xn, wd, wu, mixed, acc, chain, parts, pc); }                                         \
    QWEN4_RESIDENT(qwen4_resident##T##_mixer_bf16, 512, 8)(float* res, const float* hid, float* lo, const float* wn, float* xn, const unsigned char* wd,  \
        const unsigned char* wu, float* mixed, float* acc, unsigned* chain, float* parts, qwen4_rows::MixerPush pc) {                                     \
        qwen4_rows::wide::resident::mixer<false, T>(res, hid, lo, wn, xn, wd, wu, mixed, acc, chain, parts, pc); }                                        \
    QWEN4_RESIDENT(qwen4_resident##T##_in, 512, 8)(const unsigned char* w0, const unsigned char* w1, const unsigned char* w2, const unsigned char* w3,    \
        const float* x, float* y0, float* y1, float* y2, float* y3, unsigned* chain, DmmvMultiPPush pc) {                                                 \
        qwen4_rows::wide::resident::projections<T>(w0, w1, w2, w3, x, y0, y1, y2, y3, chain, pc); }                                                       \
    QWEN4_RESIDENT(qwen4_resident##T##_step, 256, 6)(const float* current_input, const unsigned char* conv_kernel, float* conv_state,                    \
        const unsigned char* dt_bias, const float* alpha, const float* beta, const unsigned char* ssm_a, float* state, const float* z,                    \
        const float* norm_weight, float* out, float* state_out, float* vec, float* conv_hist0, float* conv_hist1, float* conv_hist2, float* conv_hist3,   \
        float* conv_hist4, float* conv_hist5, float* conv_hist6, unsigned* chain, SsmPpWaitPush pc) {                                                     \
        qwen4_rows::wide::resident::step<T>(current_input, conv_kernel, conv_state, dt_bias, alpha, beta, ssm_a, state, z, norm_weight, out, vec, chain, pc); } \
    QWEN4_RESIDENT(qwen4_resident##T##_out, 512, 8)(const unsigned char* a, const float* x, float* y, unsigned* chain, DmmvChainPush pc) {                \
        qwen4_rows::wide::resident::out_projection<T>(a, x, y, chain, pc.p, pc.target, pc.flags >> 8); }                                                  \
    QWEN4_RESIDENT(qwen4_resident##T##_router, 256, 8)(const unsigned char* w, const float* x, float* logits, unsigned* out, unsigned* counter,           \
        unsigned* group, unsigned* chain, RouterTopkWaitPush pc) {                                                                                        \
        qwen4_rows::wide::resident::router<T>(w, x, logits, out, counter, group, chain, pc.target, pc.r.group_t); }                                       \
    QWEN4_RESIDENT(qwen4_resident##T##_gate_up, 512, 8)(const unsigned* a_gate, const unsigned* a_up, const float* x, float* act, const unsigned* group, \
        const unsigned char* sh_gate, const unsigned char* sh_up, const float* sh_gi, float* gate_scalar, unsigned* chain,                                \
        qwen4_rows::wide::resident::GateUpPush pc) {                                                                                                      \
        qwen4_rows::wide::resident::gate_up<T, 2>(a_gate, a_up, x, act, group, sh_gate, sh_up, sh_gi, gate_scalar, chain, pc); }                          \
    QWEN4_RESIDENT(qwen4_resident##T##_down, 512, 8)(const unsigned* a_down, const float* act, float* y, const unsigned* routing,                         \
        const unsigned char* sh_down, const float* gate_scalar, const unsigned* group, unsigned* chain, qwen4_rows::wide::resident::DownPush pc) {        \
        qwen4_rows::wide::resident::down<T, 3>(a_down, act, y, routing, sh_down, gate_scalar, group, chain, pc); }
QWEN4_RESIDENT_ROWS(4)
QWEN4_RESIDENT_ROWS(8)
// ssm_decode_slot_rows' arguments. grid = (n_group, entries, an even number)
QWEN4_RESIDENT(qwen4_resident_slot_step, 512, 8)(const float* current_input, const unsigned char* conv_kernel, const float* conv_home,
    const unsigned char* dt_bias, const float* alpha, const float* beta, const unsigned char* ssm_a, float* state, const float* z,
    const float* norm_weight, float* out, float* conv_ring, float* vec_ring, unsigned* chain, SsmSlotRowsPush pc) {
    qwen4_rows::wide::resident::slot_step(current_input, conv_kernel, conv_home, dt_bias, alpha, beta, ssm_a, state, z, norm_weight, out, conv_ring, vec_ring, chain, pc);
}
#endif
