// Qwen4's layers for five to eight rows at once (ROCm; compiled in one module
// after kernels.cu and qwen4_rows.cu, whose design and helpers these kernels share).
//
// One kernel a role serves all four row counts, and the push says how many rows
// there are. A token past the last repeats the last one's work, of which nothing is
// stored, so a pass of five rows takes about as long as one of eight. What differs
// from the kernels for two to four rows:
//
// - The input of eight rows does not fit a wave's registers beside whole rows of
//   weights. It goes through shared memory, 1,024 values of each token at a time,
//   with the next ones always on their way.
// - The code is small. A launch runs its code once, and a processor waits about
//   100 ns for every 128 bytes that it has not run before. A down projection
//   written out for eight tokens took 25 us from its input to its sums, the same
//   rounds as a loop 3. So the rounds are loops, and a kernel asks for the code
//   behind a wait before it waits.
// - A mixer's blocks take their roles by where they land (role_of).
//
// tools/validate_rocm_qwen4_rows.c compares every kernel with the launches whose
// words it writes.
#if defined(ZINC_ROCM) && !defined(ZINC_INTEL)
namespace qwen4_rows {
namespace wide {

enum { kTokens = 8 };
// The token that token t's registers and shared memory hold.
__device__ __forceinline__ unsigned held(unsigned t, unsigned rows) { return t < rows ? t : rows - 1u; }

// A word that the compiler must leave as it is until here. It would else turn all
// of a wave's weights to floats at once, for which there are no registers.
__device__ __forceinline__ unsigned pinned(unsigned u) { asm volatile("" : "+v"(u)); return u; }
// The end of a step: these sums are done before the next step loads anything.
template<int C> __device__ __forceinline__ void settle(float (&v)[C]) {
#pragma unroll
    for (int i = 0; i < C; ++i) asm volatile("" : "+v"(v[i]));
    asm volatile("" ::: "memory");
}
// Words in consecutive registers, from which a loop's round picks its own (v_movrels).
typedef unsigned Words32 __attribute__((ext_vector_type(32)));
typedef unsigned Words8 __attribute__((ext_vector_type(8)));

// ---- The input in shared memory ----------------------------------------------------
// 1,024 values of each token. Value 4 j of block b (32 values) is at [j][(b + 2 j) % 32]:
// neither the threads that store them, one after another in x, nor the lanes that
// load a block, or eight or four values, a lane meet themselves in a bank.
typedef float4 Stage[kTokens][8][32];
// A thread's four values of each token on their way there. They are plain floats of
// nested structs: arrays, or float4s, would end up in scratch memory.
template<int T> struct Quads {
    Quads<T - 1> less;
    float a, b, c, d;
    __device__ __forceinline__ void load(const float* x, unsigned width, unsigned rows) {
        less.load(x, width, rows);
        const float4 v = ((const float4*)(x + (size_t)held(T - 1, rows) * width))[threadIdx.x];
        a = v.x; b = v.y; c = v.z; d = v.w;
    }
    __device__ __forceinline__ void store(Stage& xs, unsigned j, unsigned at) const {
        less.store(xs, j, at);
        xs[T - 1][j][at] = make_float4(a, b, c, d);
    }
};
template<> struct Quads<0> {
    __device__ __forceinline__ void load(const float*, unsigned, unsigned) {}
    __device__ __forceinline__ void store(Stage&, unsigned, unsigned) const {}
};
// step(k) for k = 0 .. N - 1, each with the values 1024 order(k) .. of every token of
// x in `xs`. The next round's values are asked for before a round's step.
template<int N, typename Order, typename Step>
__device__ __forceinline__ void rounds(Stage& xs, const float* x, unsigned width, unsigned rows, Order order, Step step) {
    const unsigned j = threadIdx.x & 7u, at = ((threadIdx.x >> 3) + 2u * j) & 31u;
    Quads<kTokens> next;
    next.load(x + order(0u) * 1024u, width, rows);
#pragma nounroll
    for (unsigned k = 0; k < (unsigned)N; ++k) {
        shared_barrier();
        next.store(xs, j, at);
        shared_barrier();
        next.load(x + order(k + 1u < (unsigned)N ? k + 1u : (unsigned)N - 1u) * 1024u, width, rows);
        zinc_res_sched_fence();
        step(k);
    }
}

// R rows of a Q8_0 matrix with K = 2048 C, for the kernels that give block b of a
// row to thread b % 64: a lane has two chains of C blocks, lane + 64 c and
// lane + 32 + 64 c. put(row, token, first, second) gets the sums of both halves'
// trees. `before` runs once the weights are asked for.
template<int R, int C, typename Before, typename Put>
__device__ __forceinline__ void q8_rows(Stage& xs, const unsigned char* w, const float* x, unsigned* chain, unsigned target, unsigned rows, Before before, Put put) {
    constexpr int N = 2 * C, V = R * kTokens, F = zinc_warp_sums_left<V>();
    static_assert(N * R <= 8, "32 registers hold four words of each block");
    const unsigned lane = threadIdx.x & 31u;
    const auto order = [](unsigned k) { return k < (unsigned)C ? 2u * k : 2u * (k - (unsigned)C) + 1u; };
    Words8 scale;
    Words32 lo, hi; // words 0-3 and 4-7 of round k's block of row r at 4 (k R + r)
#pragma unroll
    for (unsigned k = 0; k < (unsigned)N; ++k)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const unsigned char* block = w + (size_t)(unsigned)r * (64u * C * 34u) + (32u * order(k) + lane) * 34u;
            const unsigned n = k * (unsigned)R + (unsigned)r;
            uint4 a, b;
            scale[n] = *(const unsigned short*)block;
            __builtin_memcpy(&a, block + 2, 16);
            __builtin_memcpy(&b, block + 18, 16);
            lo[4u * n] = a.x; lo[4u * n + 1u] = a.y; lo[4u * n + 2u] = a.z; lo[4u * n + 3u] = a.w;
            hi[4u * n] = b.x; hi[4u * n + 1u] = b.y; hi[4u * n + 2u] = b.z; hi[4u * n + 3u] = b.w;
            pace();
        }
    before();
    prefetch_code<8>();
    zinc_chain_wait(chain, target);
    float sum[V], first[F];
    clear(sum);
    clear(first);
    rounds<N>(xs, x, 2048u * (unsigned)C, rows, order, [&](unsigned k) __attribute__((always_inline)) {
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            float4 v[kTokens];
#pragma unroll
            for (int t = 0; t < kTokens; ++t) v[t] = xs[t][i][(lane + 2u * i) & 31u];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const unsigned n = k * (unsigned)R + (unsigned)r, u = pinned(i < 4u ? lo[4u * n + i] : hi[4u * n + i - 4u]);
                const float d = zinc_half_to_float((unsigned short)scale[n]);
                const float q0 = int8(u, 0u), q1 = int8(u, 1u), q2 = int8(u, 2u), q3 = (float)((int)u >> 24);
#pragma unroll
                for (int t = 0; t < kTokens; ++t) sum[r * kTokens + t] = __fmaf_rn(d, dot4(q0, q1, q2, q3, v[t]), sum[r * kTokens + t]);
            }
            settle(sum);
        }
        if (k % (unsigned)C != (unsigned)C - 1u) return;
        zinc_warp_sums<V>(sum, lane);
        if (k < (unsigned)C) {
#pragma unroll
            for (int f = 0; f < F; ++f) first[f] = sum[f];
            clear(sum);
        } else if ((lane & zinc_warp_sums_copies<V>()) == 0u) {
#pragma unroll
            for (int f = 0; f < F; ++f) {
                const unsigned i = zinc_warp_sums_base<V>(lane) + (unsigned)f, t = i % kTokens;
                if (t < rows) put(i / kTokens, t, first[f], sum[f]);
            }
        }
    });
}

// ---- A mixer ---------------------------------------------------------------------
// The words of qwen4_hc_norm_down_up_tok<T>_*, as qwen4_rows::mixer. grid = 96:
//   32      combine and norm a stream of a token each, then eight of the 256 rows
//           of the down projection each
//   64      up mix: 32 of the 2048 outputs each
// The first down block has the four inject rows after its own, scaled by 1/4. Only
// later mixers read those, so they do not count in chain[0] but in chain[1], and
// combines wait for `ticket_base` of them.
//
// A processor with two down blocks finishes them about 5 us after the others, and
// the up mix waits for all of them. So where a block lands decides its role: the
// first of its launch on a processor has a down role. A block that asks for
// kMixerShared bytes of shared memory also finds at most two others beside it, which
// spreads the up mix. The host asks for this (signal's bit 16) where the card has 32
// processors or more; elsewhere the roles go in the order in which blocks start,
// which cannot leave the down roles waiting for a processor that does not come.
enum { kDowns = 32, kUps = 64, kSeen = 64, kMixerShared = 33 << 10 };
// The processor (WGP) that this block runs on, below 256.
__device__ __forceinline__ unsigned processor() {
    unsigned id;
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_WAVE_HW_ID1)" : "=s"(id));
    return (id >> 10 & 15u) | (id >> 16 & 1u) << 4 | (id >> 18 & 7u) << 5; // its number, array and engine
}
// `drawn` counts a launch's blocks that were first on their processor in its upper
// half, the others in its lower half, and its last block clears it. `seen` holds the
// last launch that had a block on a processor. The firsts take the down roles and
// the others the up roles, each kind then what is left of the other's, from its end.
__device__ __forceinline__ unsigned role_of(unsigned& role, unsigned* drawn, unsigned* seen, unsigned launch, bool spread) {
    if (threadIdx.x == 0u) {
        const bool first = spread && atomicExch(seen + processor(), launch) != launch;
        const unsigned n = atomicAdd(drawn, first ? 1u << 16 : 1u), firsts = n >> 16, others = n & 0xffffu;
        if (firsts + others == kDowns + kUps - 1u) atomicExch(drawn, 0u);
        if (!spread) role = others;
        else if (first) role = firsts < kDowns ? firsts : 2u * kDowns + kUps - 1u - firsts;
        else role = others < kUps ? kDowns + others : kDowns + kUps - 1u - others;
    }
    __syncthreads();
    return role;
}
// combine_norm for a stream of a token.
struct Norm {
    float w0, w1, w2, w3, w4, w5, w6, w7, r0, r1, r2, r3, r4, r5, r6, r7;
    __device__ __forceinline__ void weights(const float* w) { w0 = w[0]; w1 = w[256]; w2 = w[512]; w3 = w[768]; w4 = w[1024]; w5 = w[1280]; w6 = w[1536]; w7 = w[1792]; }
    __device__ __forceinline__ void stream(const float* r) { r0 = r[0]; r1 = r[256]; r2 = r[512]; r3 = r[768]; r4 = r[1024]; r5 = r[1280]; r6 = r[1536]; r7 = r[1792]; }
    __device__ __forceinline__ void run(float (&parts)[32], unsigned wid, float* res, const float* out, float* xn, float inject, float eps) const {
        const unsigned lane = threadIdx.x & 31u;
        const float w[8] = {w0, w1, w2, w3, w4, w5, w6, w7}, scale = (1.0f / (1.0f + expf(-inject))) * 2.0f;
        float r[8] = {r0, r1, r2, r3, r4, r5, r6, r7}, o[8], ss[4];
#pragma unroll
        for (unsigned j = 0; j < 8u; ++j) o[j] = out[256u * j];
#pragma unroll
        for (unsigned v = 0; v < 4u; ++v) {
            ss[v] = 0.0f;
#pragma unroll
            for (unsigned j = v; j < 8u; j += 4u) {
                r[j] = __fmaf_rn(o[j], scale, r[j]);
                ss[v] = __fmaf_rn(r[j], r[j], ss[v]);
            }
        }
#pragma unroll
        for (unsigned j = 0; j < 8u; ++j) res[256u * j] = r[j];
        zinc_warp_sums<4>(ss, lane);
        if ((lane & zinc_warp_sums_copies<4>()) == 0u)
#pragma unroll
            for (int f = 0; f < zinc_warp_sums_left<4>(); ++f) parts[wid + 8u * (zinc_warp_sums_base<4>(lane) + (unsigned)f)] = ss[f];
        shared_barrier();
        const float rinv = rsqrtf(zinc_warp_reduce_sum_full(parts[lane]) / 2048.0f + eps);
#pragma unroll
        for (unsigned j = 0; j < 8u; ++j) xn[256u * j] = (r[j] * rinv) * w[j];
    }
};
// down_bf16 for eight rows of all 8,192 columns, a token at a time: the next token's
// values come into the registers of the one that the wave is done with.
template<typename Before>
__device__ __forceinline__ void down_bf16(float (&part)[8][8 * kTokens], const unsigned short* wd, const float* xn, float* lo, unsigned M, unsigned q, bool inject,
                                          unsigned* chain, unsigned target, unsigned rows, Before before) {
    constexpr int R = 8;
    const unsigned me = threadIdx.x, lane = me & 31u, wid = me >> 5, row0 = q * (unsigned)R;
    uint4 w[R][4];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const unsigned row = row0 + (unsigned)r;
        const uint4* p = (const uint4*)(wd + (size_t)(row < M ? row : 0u) * 8192u) + me;
#pragma unroll
        for (unsigned s = 0; s < 4u; ++s) w[r][s] = p[256u * s];
        pace();
    }
    before();
    prefetch_code<8>();
    zinc_chain_wait(chain, target);
    float4 x[4][2];
    const auto fetch = [&](unsigned s, unsigned t) {
        const float4* p = (const float4*)xn + (size_t)held(t, rows) * 2048u + s * 512u + 2u * me;
        x[s][0] = p[0]; x[s][1] = p[1];
    };
#pragma unroll
    for (unsigned s = 0; s < 4u; ++s) fetch(s, 0u);
    zinc_res_sched_fence();
#pragma nounroll
    for (unsigned t = 0; t < (unsigned)kTokens; ++t) {
        float sum[R];
        clear(sum);
#pragma unroll
        for (unsigned s = 0; s < 4u; ++s) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint4 u = make_uint4(pinned(w[r][s].x), pinned(w[r][s].y), pinned(w[r][s].z), pinned(w[r][s].w));
                sum[r] = sum[r] + dot8(u, x[s][0], x[s][1]);
            }
            settle(sum);
            fetch(s, t + 1u);
            zinc_res_sched_fence();
        }
        zinc_warp_sums<R>(sum, lane);
        if ((lane & zinc_warp_sums_copies<R>()) == 0u) part[wid][t * (unsigned)R + zinc_warp_sums_base<R>(lane)] = sum[0];
    }
    __syncthreads();
    const unsigned t = me / (unsigned)R, row = row0 + me % (unsigned)R;
    if (t >= rows || row >= M) return;
    float z[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) z[k] = part[k][me] + 0.0f;
    const float y = ((z[0] + z[4]) + (z[2] + z[6])) + ((z[1] + z[5]) + (z[3] + z[7]));
    lo[(size_t)t * M + row] = inject ? y * 0.25f : y;
}
// up_mix, four outputs a wave, for the first four tokens and then for the others.
template<bool BF16>
__device__ __forceinline__ void up_mix(float (&act)[kTokens][256], const unsigned char* w, const float* lo, const float* xn, float* mixed, float* acc,
                                       unsigned* chain, unsigned stride, unsigned q, unsigned target, unsigned rows) {
    constexpr int O = 4, H = kTokens / 2, C = O * H, F = zinc_warp_sums_left<C>();
    const unsigned lane = threadIdx.x & 31u, i0 = (q * 8u + (threadIdx.x >> 5)) * (unsigned)O, k0 = lane * 8u;
    uint4 wb[O][4];
    uint2 wq[O][4];
    unsigned wh[O][2];
#pragma unroll
    for (int o = 0; o < O; ++o) {
#pragma unroll
        for (unsigned s = 0; s < 4u; ++s) {
            const size_t row = (size_t)s * 2048u + i0 + (unsigned)o;
            if constexpr (BF16) wb[o][s] = *(const uint4*)(w + row * 512u + k0 * 2u);
            else {
                const unsigned char* block = w + row * (8u * 34u) + (k0 >> 5) * 34u;
                const unsigned h = *(const unsigned short*)block;
                wh[o][s >> 1] = (s & 1u) == 0u ? h : wh[o][s >> 1] | h << 16;
                __builtin_memcpy(&wq[o][s], block + 2u + (k0 & 31u), 8);
            }
        }
        pace();
    }
    prefetch_code<8>();
    zinc_chain_wait(chain, target);
    float la[kTokens];
#pragma unroll
    for (unsigned t = 0; t < (unsigned)kTokens; ++t) la[t] = lo[(size_t)held(t, rows) * stride + threadIdx.x];
#pragma unroll
    for (unsigned t = 0; t < (unsigned)kTokens; ++t) {
        const float z = la[t] * 0.25f;
        act[t][threadIdx.x] = z / (1.0f + expf(-z));
    }
    // This lane's sums of a half: output i / 4 of its token i % 4.
    const unsigned base = zinc_warp_sums_base<C>(lane);
    const auto output = [&](int f) { return (base + (unsigned)f) / (unsigned)H; };
    const auto token = [&](unsigned h, int f) { return h * (unsigned)H + (base + (unsigned)f) % (unsigned)H; };
    float xv[2][F][4];
#pragma unroll
    for (unsigned h = 0; h < 2u; ++h)
#pragma unroll
        for (int f = 0; f < F; ++f)
#pragma unroll
            for (unsigned s = 0; s < 4u; ++s) xv[h][f][s] = xn[(size_t)held(token(h, f), rows) * 8192u + s * 2048u + i0 + output(f)];
    shared_barrier();
#pragma nounroll
    for (unsigned h = 0; h < 2u; ++h) {
        float a[H][8], sum[F];
#pragma unroll
        for (int t = 0; t < H; ++t)
#pragma unroll
            for (unsigned k = 0; k < 8u; ++k) a[t][k] = act[h * (unsigned)H + (unsigned)t][k0 + k];
        clear(sum);
#pragma unroll
        for (unsigned s = 0; s < 4u; ++s) {
            float dots[C];
            clear(dots);
#pragma unroll
            for (int o = 0; o < O; ++o) {
                if constexpr (BF16) {
                    const unsigned u[4] = {pinned(wb[o][s].x), pinned(wb[o][s].y), pinned(wb[o][s].z), pinned(wb[o][s].w)};
#pragma unroll
                    for (int t = 0; t < H; ++t) {
                        float dot = 0.0f;
#pragma unroll
                        for (unsigned k = 0; k < 4u; ++k) dot = dot + __fmaf_rn(bf16_lo(u[k]), a[t][2u * k], __fmul_rn(bf16_hi(u[k]), a[t][2u * k + 1u]));
                        dots[o * H + t] = dot;
                    }
                } else {
                    const float d = zinc_half_to_float((unsigned short)((s & 1u) == 0u ? wh[o][s >> 1] & 0xffffu : wh[o][s >> 1] >> 16));
                    const unsigned u0 = pinned(wq[o][s].x), u1 = pinned(wq[o][s].y);
                    float qv[8];
#pragma unroll
                    for (unsigned k = 0; k < 8u; ++k) qv[k] = int8(k < 4u ? u0 : u1, k & 3u);
#pragma unroll
                    for (int t = 0; t < H; ++t) {
                        float dot = 0.0f;
#pragma unroll
                        for (unsigned k = 0; k < 8u; ++k) dot = __fmaf_rn(qv[k], a[t][k], dot);
                        dots[o * H + t] = __fmul_rn(dot, d);
                    }
                }
            }
            zinc_warp_sums<C>(dots, lane);
#pragma unroll
            for (int f = 0; f < F; ++f) sum[f] = __fmaf_rn(h == 0u ? xv[0][f][s] : xv[1][f][s], 1.0f / (1.0f + expf(-dots[f])), sum[f]);
            settle(sum);
        }
        if ((lane & zinc_warp_sums_copies<C>()) != 0u) continue;
#pragma unroll
        for (int f = 0; f < F; ++f) {
            const unsigned t = token(h, f);
            if (t >= rows) continue;
            const size_t to = (size_t)t * 2048u + i0 + output(f);
            mixed[to] = sum[f] * 0.25f;
            acc[to] = 0.0f;
        }
    }
}
template<bool Q8>
__device__ __forceinline__ void mixer(float* res, const float* hid, float* lo, const float* wn, float* xn, const unsigned char* wd,
                                      const unsigned char* wu, float* mixed, float* acc, unsigned* chain, const MixerPush& px) {
    const Qwen4NormDownUpPush& pc = px.p;
    // A block has one role at a time, so the roles share their shared memory.
    __shared__ __align__(16) union { unsigned role; float parts[32]; float act[kTokens][256]; float part[8][8 * kTokens]; char all[kMixerShared]; } mem;
    static_assert(sizeof(Stage) <= kMixerShared, "the down projection's input");
    const unsigned second = pc.signal >> 1 & 1u, rows = pc.signal >> 8 & 255u, me = threadIdx.x;
    const unsigned role = role_of(mem.role, chain + 8u + second, chain + kSeen + 256u * second, pc.norm_target, (pc.signal >> 16 & 1u) != 0u);
    if (role >= kDowns) {
        up_mix<!Q8>(mem.act, wu, lo, xn, mixed, acc, chain, pc.u.stride, role - kDowns, pc.done_target, rows);
        zinc_chain_signal(chain);
        return;
    }
    const unsigned t = role >> 2, s = role & 3u, at = held(t, rows) * 8192u + s * 2048u + me, M = pc.d.M;
    Norm n;
    n.weights(wn + s * 2048u + me);
    zinc_chain_wait(chain, px.streams_target);
    n.stream(res + at);
    const auto norm = [&] {
        prefetch_code<4>();
        zinc_chain_wait(chain + 1, pc.ticket_base);
        const float inject = lo[(size_t)held(t, rows) * pc.c.stride + 256u + s];
        zinc_chain_wait(chain, px.x_target);
        if (t < rows) n.run(mem.parts, me >> 5, res + at, hid + t * 2048u + me, xn + at, inject, pc.c.eps);
        zinc_chain_signal(chain);
    };
    const auto down = [&](unsigned q, bool inject, const auto& before) __attribute__((always_inline)) {
        if constexpr (Q8) {
            const unsigned row = q * 8u + (me >> 5);
            q8_rows<1, 4>(*(Stage*)mem.all, wd + (size_t)(row < M ? row : 0u) * (256u * 34u), xn, chain, pc.norm_target, rows, before,
                             [&](unsigned, unsigned token, float a, float b) {
                                 const float y = (a + 0.0f) + (b + 0.0f);
                                 if (row < M) lo[(size_t)token * M + row] = inject ? y * 0.25f : y;
                             });
        } else down_bf16(mem.part, (const unsigned short*)wd, xn, lo, M, q, inject, chain, pc.norm_target, rows, before);
    };
    down(role, false, norm);
    zinc_chain_signal(chain);
    if (role != 0u) return;
    down(kDowns, true, [] {});
    zinc_chain_signal(chain + 1);
}

// ---- The projections of a block -------------------------------------------------------
// The words of dmmv_multi4_btok<T>_tr, as qwen4_rows::projections: K = 2048, and a
// block has 32 rows of a Q8_0 matrix or 16 of a BF16 one.
__device__ __forceinline__ void projections(const unsigned char* w0, const unsigned char* w1, const unsigned char* w2, const unsigned char* w3,
                                            const float* x, float* y0, float* y1, float* y2, float* y3, unsigned* chain, const DmmvMultiPPush& pc) {
    __shared__ __align__(16) Stage xs;
    const unsigned lane = threadIdx.x & 31u, wid = threadIdx.x >> 5, rows = pc.flags >> 8;
    unsigned m = 0u, q0 = blockIdx.x;
#pragma unroll
    for (unsigned i = 0; i < 3u; ++i) {
        const unsigned n = pc.p.rows[m] / (pc.p.types[m] == 0u ? 32u : 16u);
        if (m == i && q0 >= n) { q0 -= n; ++m; }
    }
    const unsigned char* w = m == 0u ? w0 : m == 1u ? w1 : m == 2u ? w2 : w3;
    float* y = m == 0u ? y0 : m == 1u ? y1 : m == 2u ? y2 : y3;
    const unsigned M = pc.p.rows[m];
    if (pc.p.types[m] == 0u) {
        const unsigned row0 = (q0 * 8u + wid) * 4u;
        q8_rows<4, 1>(xs, w + (size_t)row0 * (64u * 34u), x, chain, pc.target, rows, [] {},
                         [&](unsigned r, unsigned t, float a, float b) { y[(size_t)t * M + row0 + r] = a + b; });
    } else {
        constexpr int V = 2 * kTokens; // two rows a wave
        const unsigned row0 = q0 * 16u + wid * 2u;
        Words32 q[2]; // a half's word i of chunk c of row r at 16 r + 4 c + i
#pragma unroll
        for (unsigned h = 0; h < 2u; ++h)
#pragma unroll
            for (unsigned r = 0; r < 2u; ++r) {
#pragma unroll
                for (unsigned c = 0; c < 4u; ++c) {
                    const uint4 u = ((const uint4*)w)[(size_t)(row0 + r) * 256u + lane + 32u * h + 64u * c];
                    const unsigned n = 16u * r + 4u * c;
                    q[h][n] = u.x; q[h][n + 1u] = u.y; q[h][n + 2u] = u.z; q[h][n + 3u] = u.w;
                }
                pace();
            }
        prefetch_code<8>();
        zinc_chain_wait(chain, pc.target);
        float sum[2][V];
        clear(sum[0]);
        clear(sum[1]);
        rounds<2>(xs, x, 2048u, rows, [](unsigned k) { return k; }, [&](unsigned k) __attribute__((always_inline)) {
#pragma unroll
            for (unsigned h = 0; h < 2u; ++h)
#pragma unroll
                for (unsigned c = 0; c < 2u; ++c) { // chunk lane + 32 h + 64 c of the round
                    const unsigned b = (lane >> 2) + 8u * h + 16u * c, j = 2u * (lane & 3u);
                    uint4 u[2];
#pragma unroll
                    for (unsigned r = 0; r < 2u; ++r) {
                        const unsigned n = 16u * r + 8u * k + 4u * c;
                        u[r] = make_uint4(pinned(q[h][n]), pinned(q[h][n + 1u]), pinned(q[h][n + 2u]), pinned(q[h][n + 3u]));
                    }
#pragma unroll
                    for (int t = 0; t < kTokens; ++t) {
                        const float4 v0 = xs[t][j][(b + 2u * j) & 31u], v1 = xs[t][j + 1u][(b + 2u * j + 2u) & 31u];
#pragma unroll
                        for (int r = 0; r < 2; ++r) sum[h][r * kTokens + t] = sum[h][r * kTokens + t] + dot8(u[r], v0, v1);
                    }
                    settle(sum[h]);
                }
        });
        two_halves<kTokens, V>(sum, [&](unsigned r, unsigned t, float v) { if (t < rows) y[(size_t)t * M + row0 + r] = v; });
    }
    if ((pc.flags & ZINC_CHAIN_SIGNAL) != 0u) zinc_chain_signal(chain);
}
// The words of dmmv_q8_0_btok<T>_r4_tr, as qwen4_rows::out_projection: K = 4096,
// R rows a wave. grid = M / (8 R).
template<int R>
__device__ __forceinline__ void out_projection(const unsigned char* a, const float* x, float* y, unsigned* chain, const DmmvPush& pc, unsigned target, unsigned rows) {
    __shared__ __align__(16) Stage xs;
    const unsigned row0 = (blockIdx.x * 8u + (threadIdx.x >> 5)) * (unsigned)R;
    q8_rows<R, 2>(xs, a + (size_t)row0 * (128u * 34u), x, chain, target, rows, [] {}, [&](unsigned r, unsigned t, float first, float second) {
        float* o = y + (size_t)t * pc.M + row0 + r;
        if (pc.acc_mode != 0u) *o += first + second; else *o = first + second;
    });
    zinc_chain_signal(chain);
}

// ---- The router -----------------------------------------------------------------------
// The words of moe_router_topk_bf16 for T = pc.r.group_t tokens, as qwen4_rows::router;
// the expert table has up to 64 pairs here, which takes two waves. R experts a wave.
template<int R>
__device__ __forceinline__ void router(const unsigned short* w, const float* x, float* logits, unsigned* out, unsigned* counter,
                                       unsigned* group, unsigned* chain, unsigned target, unsigned rows) {
    constexpr int C = R * kTokens;
    constexpr unsigned K = 2048u, E = 256u, NU = 8u, NB = E / (8u * (unsigned)R), NP = kTokens * NU;
    __shared__ __align__(16) Stage xs;
    __shared__ unsigned last;
    __shared__ __align__(16) unsigned ids[NP];
    __shared__ unsigned heads[2];
    const unsigned me = threadIdx.x, lane = me & 31u, wid = me >> 5, e0 = (blockIdx.x * 8u + wid) * (unsigned)R;
    Words32 q[R];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (unsigned i = 0; i < 16u; ++i) {
            const uint2 u = *(const uint2*)(w + (size_t)(e0 + (unsigned)r) * K + lane * 4u + 128u * i);
            q[r][2u * i] = u.x; q[r][2u * i + 1u] = u.y;
            if ((i & 7u) == 7u) pace();
        }
    prefetch_code<16>();
    zinc_chain_wait(chain, target);
    float sum[C];
    clear(sum);
    rounds<2>(xs, x, K, rows, [](unsigned k) { return k; }, [&](unsigned k) __attribute__((always_inline)) {
        const unsigned j = lane & 7u, b = (lane >> 3) + 2u * j;
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            float4 v[kTokens];
#pragma unroll
            for (int t = 0; t < kTokens; ++t) v[t] = xs[t][j][(b + 4u * i) & 31u];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const unsigned n = 16u * k + 2u * i, u0 = pinned(q[r][n]), u1 = pinned(q[r][n + 1u]);
#pragma unroll
                for (int t = 0; t < kTokens; ++t) sum[r * kTokens + t] = sum[r * kTokens + t] + dot4(bf16_lo(u0), bf16_hi(u0), bf16_lo(u1), bf16_hi(u1), v[t]);
            }
            if ((i & 1u) == 1u) settle(sum);
        }
    });
    zinc_warp_sums<C>(sum, lane);
    if ((lane & zinc_warp_sums_copies<C>()) == 0u) {
#pragma unroll
        for (int f = 0; f < zinc_warp_sums_left<C>(); ++f) {
            const unsigned i = zinc_warp_sums_base<C>(lane) + (unsigned)f, t = i % kTokens;
            if (t < rows) logits[t * E + e0 + i / kTokens] = sum[f];
        }
    }
    __syncthreads();
    if (me == 0u) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        last = atomicAdd(counter, 1u) == NB - 1u;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    __syncthreads();
    if (last == 0u) return;
    if (wid < rows) {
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
        if (lane < NU) { o[lane] = ~(unsigned)mine; ids[wid * NU + lane] = ~(unsigned)mine; }
        // zinc_softmax_topk_wave's softmax
        const float maxl = zinc_shfl_uniform(picked, 0u);
        float wt = lane < NU ? expf(picked - maxl) : 0.0f;
        float wsum = wt;
#pragma unroll
        for (int b = 16; b > 0; b >>= 1) wsum += zinc_shfl_xor(wsum, b);
        const float inv = (wsum > 0.0f) ? 1.0f / wsum : 0.0f;
        if (lane < NU) o[NU + lane] = __float_as_uint(wt * inv);
    } else if (lane < NU) ids[wid * NU + lane] = 0xffffffffu; // no expert
    if (me == 0u) *counter = 0u;
    __syncthreads(); // behind the stores to `out` too: the other waves end here
    if (me >= NP) return;
    // Thread p has pair p, slot p % 8 of token p / 8: the pairs with its expert in
    // order, whether it is their first, and how many experts have a smaller id.
    uint4 a[NP / 4u];
#pragma unroll
    for (unsigned j = 0; j < NP / 4u; ++j) a[j] = ((const uint4*)ids)[j];
    const auto at = [&](unsigned p) -> unsigned { const uint4 u = a[p >> 2]; return (p & 3u) == 0u ? u.x : (p & 3u) == 1u ? u.y : (p & 3u) == 2u ? u.z : u.w; };
    const unsigned id = ids[me];
    unsigned n = 0u, before = 0u;
    unsigned long long list = 0ull;
#pragma unroll
    for (unsigned p = 0; p < NP; ++p) {
        const bool eq = at(p) == id;
        if (eq) { list |= (unsigned long long)p << ((8u * n) & 63u); ++n; }
        if (p < me) before |= eq ? 1u : 0u;
    }
    const bool head = me < NU * rows && before == 0u;
    const unsigned mask = (unsigned)__ballot(head);
    if (lane == 0u) heads[wid] = mask;
    shared_barrier();
    const unsigned h[2] = {heads[0], heads[1]};
    unsigned rank = 0u;
#pragma unroll
    for (unsigned p = 0; p < NP; ++p) rank += ((h[p >> 5] >> (p & 31u)) & 1u) & (at(p) < id ? 1u : 0u);
    if (head) *(uint4*)(group + 4u + 4u * rank) = make_uint4(id, n, (unsigned)list, (unsigned)(list >> 32));
    if (me == 0u) group[0] = __popc(h[0]) + __popc(h[1]);
    zinc_chain_signal(chain); // no other block counts
}

// ---- The experts' down projection ---------------------------------------------------
// The words of dmmv_q4k_experts_down_grouped_v2, as qwen4_rows::experts_down, for
// T = pc.T tokens. A wave takes four pairs of an expert and a token at a time. Their
// activations go through shared memory, else each of a block's waves would read them
// all, and the next four pairs are on their way meanwhile. The shared expert comes
// last. grid = M / (8 R), block = 256.
__device__ __forceinline__ float dot8(unsigned u0, unsigned u1, float4 a, float4 b) {
    float p = dot4(int8(u0, 0u), int8(u0, 1u), int8(u0, 2u), int8(u0, 3u), a);
    p = __fmaf_rn(int8(u1, 0u), b.x, p);
    p = __fmaf_rn(int8(u1, 1u), b.y, p);
    p = __fmaf_rn(int8(u1, 2u), b.z, p);
    return __fmaf_rn(int8(u1, 3u), b.w, p);
}
template<int R>
struct Pairs { // four pairs: the weights of R rows, and two of the activations a thread
    uint4 h[4][R];
    unsigned q0[4][R], q1[4][R];
    float a[4], b[4];
};
template<int R, bool EARLY = false>
__device__ __forceinline__ void experts_down(const unsigned* a_down, const float* act, float* y, const unsigned* routing, const unsigned char* sh_down,
                                             const float* gate_scalar, const unsigned* group, unsigned* chain, const ExpertsGroupPush& pc,
                                             const unsigned* plan = nullptr, unsigned target = 0u, unsigned copiers = 0u) {
    constexpr unsigned NU = 8u, NP = kTokens * NU, K = 512u;
    constexpr int C = 4 * R;
    __shared__ __align__(16) float2 xs[kTokens][K / 2u];
    __shared__ float dots[8 * R][NP + kTokens];
    __shared__ __align__(16) unsigned ents[NP][4];
    __shared__ unsigned plist[NP];
    const unsigned me = threadIdx.x, lane = me & 31u, wid = me >> 5, row0 = (blockIdx.x * 8u + wid) * (unsigned)R;
    const unsigned rows = pc.T, pairs = rows * NU, stride = (NU + 1u) * K, sub = (lane & 3u) * 8u;
    if (EARLY) {
        prefetch_code<8>();
        zinc_chain_wait(chain, target);
        a_down = zinc_after_wait(a_down); act = zinc_after_wait(act); routing = zinc_after_wait(routing);
        gate_scalar = zinc_after_wait(gate_scalar); group = zinc_after_wait(group);
    }
    // The pairs in the order of their experts: expert (or its slot in the expert
    // cache) | pair << 16. EARLY: and 1 + its place in the plan << 24 for one on its way.
    if (me < NP) {
        uint4 e = me < group[0] ? ((const uint4*)(group + 4))[me] : make_uint4(0u, 0u, 0u, 0u);
        if (EARLY && me < group[0] && me >= group[2]) e.x |= (me - group[2] + 1u) << 24;
        *(uint4*)ents[me] = e;
    }
    shared_barrier();
    if (me < NP) {
        unsigned start = 0u;
#pragma unroll
        for (unsigned v = 0; v < NP - 1u; ++v) { const unsigned c = ents[v][1]; start += v < me ? c : 0u; }
        const uint4 e = *(const uint4*)ents[me];
#pragma unroll
        for (unsigned m = 0; m < (unsigned)kTokens; ++m)
            if (m < e.y) plist[start + m] = e.x | (((m < 4u ? e.z >> (8u * m) : e.w >> (8u * (m - 4u))) & 255u) << 16);
    }
    shared_barrier();
    const unsigned itid = lane & 15u, half = lane >> 4;
    const unsigned il = itid >> 2, ir = itid & 3u, v_im = il >> 1, v_in = il & 1u;
    const unsigned l0 = 4u * (2u * ir + v_in), q_off = 32u * v_im + l0, y_loc = 64u * v_im + l0, shift = v_im * 16u;
    const ZincQ4kScaleLane sc = zinc_q4k_scale_lane(lane);
    const char* const wbase = (const char*)a_down + (size_t)(row0 * 2u + half) * 144u;
    Pairs<R> next[2];
    const auto fetch = [&](Pairs<R>& f, unsigned k) {
        unsigned from[4];
#pragma unroll
        for (unsigned i = 0; i < 4u; ++i) {
            const unsigned info = __builtin_amdgcn_readfirstlane(plist[k + i < pairs ? k + i : pairs - 1u]), pair = EARLY ? info >> 16 & 255u : info >> 16;
            if (EARLY && info >> 24 != 0u) zinc_wave_wait(plan + plan_arrived_down + (info >> 24) - 1u, copiers, chain);
            from[i] = (pair / NU) * stride + (pair % NU) * K;
            const char* p = wbase + (size_t)(info & 0xffffu) * pc.slice_a;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                f.h[i][r] = *(const uint4*)(p + 288u * (unsigned)r);
                f.q0[i][r] = *(const unsigned*)(p + 288u * (unsigned)r + 16u + (q_off & ~3u));
                f.q1[i][r] = *(const unsigned*)(p + 288u * (unsigned)r + 80u + (q_off & ~3u));
            }
        }
#pragma unroll
        for (unsigned i = 0; i < 4u; ++i) {
            const float2 v = ((const float2*)(act + from[i]))[me];
            f.a[i] = v.x; f.b[i] = v.y;
        }
        zinc_res_sched_fence();
    };
    const auto use = [&](const Pairs<R>& f, Pairs<R>& other, unsigned k) { // pairs k .. k + 3
        if (k != 0u) shared_barrier();
#pragma unroll
        for (unsigned i = 0; i < 4u; ++i) xs[i][me] = make_float2(f.a[i], f.b[i]);
        fetch(other, k + 4u);
        shared_barrier();
        float v[C];
#pragma unroll
        for (unsigned i = 0; i < 4u; ++i) {
            const float4* p = (const float4*)xs[i] + 64u * half + (y_loc >> 2);
            const float4 x0 = p[0], x1 = p[8], x2 = p[32], x3 = p[40];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const ZincQ4kWords w = {pinned(f.h[i][r].x), pinned(f.h[i][r].y), pinned(f.h[i][r].z), pinned(f.h[i][r].w), pinned(f.q0[i][r]), pinned(f.q1[i][r])};
                float o[16];
                zinc_q4k_deq16_any(w, shift, sc, o);
                v[(int)i * R + r] = 0.0f + zinc_q4k_dot16<false>(o, x0, x1, x2, x3);
            }
        }
        settle(v);
        zinc_warp_sums<C>(v, lane);
        if ((lane & zinc_warp_sums_copies<C>()) != 0u) return;
#pragma unroll
        for (int q = 0; q < zinc_warp_sums_left<C>(); ++q) {
            const unsigned c = zinc_warp_sums_base<C>(lane) + (unsigned)q, i = c / (unsigned)R;
            if (k + i < pairs) dots[wid * R + c % (unsigned)R][EARLY ? plist[k + i] >> 16 & 255u : plist[k + i] >> 16] = v[q];
        }
    };
    fetch(next[0], 0u);
    for (unsigned k = 0; k < pairs; k += 8u) {
        use(next[0], next[1], k);
        if (k + 4u < pairs) use(next[1], next[0], k + 4u);
    }
    // The shared expert, four tokens and then the others.
    unsigned short sd[R][2];
    uint2 sq[R][2];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (unsigned b = 0; b < 2u; ++b) {
            const unsigned char* block = sh_down + (size_t)(row0 + (unsigned)r) * (16u * 34u) + ((lane >> 2) + 8u * b) * 34u;
            sd[r][b] = *(const unsigned short*)block;
            __builtin_memcpy(&sq[r][b], block + 2u + sub, 8);
        }
    float2 sx[kTokens];
#pragma unroll
    for (unsigned t = 0; t < (unsigned)kTokens; ++t) sx[t] = ((const float2*)(act + held(t, rows) * stride + NU * K))[me];
    shared_barrier();
#pragma unroll
    for (unsigned t = 0; t < (unsigned)kTokens; ++t) xs[t][me] = sx[t];
    shared_barrier();
#pragma nounroll
    for (unsigned h = 0; h < 2u; ++h) {
        constexpr int H = kTokens / 2, V = R * H;
        float sum[V];
        clear(sum);
#pragma unroll
        for (unsigned b = 0; b < 2u; ++b) {
            float4 v[H][2];
#pragma unroll
            for (unsigned t = 0; t < (unsigned)H; ++t) {
                const float4* p = (const float4*)xs[h * (unsigned)H + t] + ((lane >> 2) + 8u * b) * 8u + (sub >> 2);
                v[t][0] = p[0]; v[t][1] = p[1];
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float d = zinc_half_to_float(sd[r][b]);
                const unsigned u0 = pinned(sq[r][b].x), u1 = pinned(sq[r][b].y);
#pragma unroll
                for (int t = 0; t < H; ++t) sum[r * H + t] = __fmaf_rn(d, dot8(u0, u1, v[t][0], v[t][1]), sum[r * H + t]);
            }
        }
        settle(sum);
        zinc_warp_sums<V>(sum, lane);
        if ((lane & zinc_warp_sums_copies<V>()) != 0u) continue;
#pragma unroll
        for (int q = 0; q < zinc_warp_sums_left<V>(); ++q) {
            const unsigned c = zinc_warp_sums_base<V>(lane) + (unsigned)q;
            dots[wid * R + c / (unsigned)H][NP + h * (unsigned)H + c % (unsigned)H] = sum[q];
        }
    }
    __syncthreads();
    const unsigned r = me / (unsigned)kTokens, t = me % (unsigned)kTokens;
    if (r < 8u * R && t < rows) { // the routed experts by their weights, then the shared one by its gate
        const float4* rw = (const float4*)(routing + t * 2u * NU + NU);
        const float4 wa = rw[0], wb = rw[1];
        const float gs = gate_scalar[t], w[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
        float* o = y + (size_t)t * pc.M + blockIdx.x * 8u * R + r;
        const float y0 = *o;
        float sum = 0.0f;
#pragma unroll
        for (unsigned e = 0; e < NU; ++e) sum = __fmaf_rn(w[e], dots[r][t * NU + e], sum);
        sum = __fmaf_rn(1.0f / (1.0f + expf(-gs)), dots[r][NP + t], sum);
        *o = y0 + sum;
    }
    zinc_chain_signal(chain);
}

// Kernels, and the waves a SIMD that each leaves registers for.
ZINC_QWEN4_ROWS(qwen4_rows8_mixer_q8, 6)(float* res, const float* hid, float* lo, const float* wn, float* xn,
    const unsigned char* wd, const unsigned char* wu, float* mixed, float* acc, unsigned* chain, MixerPush pc) {
    mixer<true>(res, hid, lo, wn, xn, wd, wu, mixed, acc, chain, pc); }
ZINC_QWEN4_ROWS(qwen4_rows8_mixer_bf16, 6)(float* res, const float* hid, float* lo, const float* wn, float* xn,
    const unsigned char* wd, const unsigned char* wu, float* mixed, float* acc, unsigned* chain, MixerPush pc) {
    mixer<false>(res, hid, lo, wn, xn, wd, wu, mixed, acc, chain, pc); }
ZINC_QWEN4_ROWS(qwen4_rows8_in, 6)(const unsigned char* w0, const unsigned char* w1, const unsigned char* w2, const unsigned char* w3,
    const float* x, float* y0, float* y1, float* y2, float* y3, unsigned* chain, DmmvMultiPPush pc) {
    projections(w0, w1, w2, w3, x, y0, y1, y2, y3, chain, pc); }
ZINC_QWEN4_ROWS(qwen4_rows8_out, 8)(const unsigned char* a, const float* x, float* y, unsigned* chain, DmmvChainPush pc) {
    out_projection<2>(a, x, y, chain, pc.p, pc.target, pc.flags >> 8); }
ZINC_QWEN4_ROWS(qwen4_rows8_router, 8)(const unsigned short* w, const float* x, float* logits, unsigned* out, unsigned* counter,
    unsigned* group, unsigned* chain, RouterTopkWaitPush pc) { router<2>(w, x, logits, out, counter, group, chain, pc.target, pc.r.group_t); }
ZINC_QWEN4_ROWS(qwen4_rows8_down, 8)(const unsigned* a_down, const float* act, float* y, const unsigned* routing,
    const unsigned char* sh_down, const float* gate_scalar, const unsigned* group, unsigned* chain, ExpertsGroupPush pc) {
    experts_down<2>(a_down, act, y, routing, sh_down, gate_scalar, group, chain, pc); }
ZINC_QWEN4_ROWS(qwen4_rows8_down_wait, 8)(const unsigned* a_down, const float* act, float* y, const unsigned* routing,
    const unsigned char* sh_down, const float* gate_scalar, const unsigned* group, unsigned* chain, const unsigned* plan, DownWaitPush pc) {
    experts_down<2, true>(a_down, act, y, routing, sh_down, gate_scalar, group, chain, pc.p, plan, pc.target, pc.copiers); }

} // namespace wide
} // namespace qwen4_rows
#endif
