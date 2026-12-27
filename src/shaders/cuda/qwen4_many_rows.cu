// Qwen4's layers for nine to sixteen rows at once (ROCm; compiled in one module
// after qwen4_rows.cu and qwen4_wide_rows.cu, whose helpers these kernels share).
//
// Such a pass has the rows of several texts, some with drafts behind them. Its time
// is the weights that it reads: a layer's own, whatever the rows, and those of the
// experts that any of them uses, 75 of 256 for sixteen rows of eight texts. Two
// passes of eight rows would read the layer's own weights twice.
//
// tools/validate_rocm_qwen4_rows.c compares every kernel with the launches whose
// words it writes.
#if defined(ZINC_ROCM) && !defined(ZINC_INTEL)
namespace qwen4_rows {
namespace many {

enum { kRows = 16, kHalf = 8 }; // the most rows of a pass, and how many of them a wave takes at a time
using wide::held;
using wide::pinned;
using wide::settle;
using wide::Stage;
using wide::Words32;

// ---- Reading ahead --------------------------------------------------------------------
// What a layer's next launch reads is known, and the memory has little to do while a launch
// waits for the one before it. So a launch asks for the weights of the one after it, which
// then finds them in the last-level cache.
struct Ahead {
    const char *a, *b;       // two matrices
    unsigned pages_a, pages; // whole pages of 4 KB to ask for: of the first, and of both
    __device__ __forceinline__ void ready() const { asm volatile("s_setreg_imm32_b32 hwreg(HW_REG_MODE, 24, 1), 1"); } // or s_prefetch_data does nothing
    __device__ __forceinline__ void ask(unsigned page) const { // a wave for one page
        const unsigned long long at = (unsigned long long)(page < pages_a ? a + page * 4096ull : b + (page - pages_a) * 4096ull);
        const unsigned lo = __builtin_amdgcn_readfirstlane((unsigned)at), hi = __builtin_amdgcn_readfirstlane((unsigned)(at >> 32));
        asm volatile("s_wait_alu depctr_sa_sdst(0)\n\ts_prefetch_data %0, 0, null, 31" :: "s"((unsigned long long)hi << 32 | lo));
    }
};

// ---- The router and its table --------------------------------------------------------
// The table that the experts' kernels read:
//   word 0         the number of experts that the pass uses
//   4 + 4 u        expert u: its id, how many pairs of a token and a slot use it, and
//                  the place of the first of them in the list
//   kPairs + k     the list, by expert: id | pair << 16, a pair being 8 token + slot
enum { kExperts = 256, kUsed = 8, kPairs = 4 + 4 * kExperts };

// Every token's experts from its logits, and the table: by one block of 256 threads, with
// room for kExperts words in shared memory for each of the first three arrays, and 8 sums.
__device__ __forceinline__ void pick(const float* logits, unsigned* out, unsigned* group, unsigned rows, unsigned* ids, unsigned* count, unsigned* start, unsigned* sums) {
    const unsigned me = threadIdx.x, lane = me & 31u, wid = me >> 5;
    // Eight tokens at a time, a wave each.
#pragma nounroll
    for (unsigned t = wid; t < rows; t += 8u) {
        const float* lg = logits + t * kExperts;
        unsigned* o = out + t * 2u * kUsed;
        unsigned long long s[8];
#pragma unroll
        for (unsigned j = 0; j < 8u; ++j) { const unsigned e = lane + 32u * j; s[j] = zinc_topk_key(lg[e], e); }
        zinc_top8_sort(s);
        unsigned long long mine = s[0];
#pragma unroll
        for (unsigned j = 1; j < 8u; ++j)
            if (lane == j) mine = s[j];
        const float picked = lane < kUsed ? zinc_topk_key_value(mine) : __int_as_float(0xff800000);
        if (lane < kUsed) { o[lane] = ~(unsigned)mine; ids[t * kUsed + lane] = ~(unsigned)mine; }
        // zinc_softmax_topk_wave's softmax
        const float maxl = zinc_shfl_uniform(picked, 0u);
        float wt = lane < kUsed ? expf(picked - maxl) : 0.0f;
        float wsum = wt;
#pragma unroll
        for (int b = 16; b > 0; b >>= 1) wsum += zinc_shfl_xor(wsum, b);
        const float inv = (wsum > 0.0f) ? 1.0f / wsum : 0.0f;
        if (lane < kUsed) o[kUsed + lane] = __float_as_uint(wt * inv);
    }
    count[me] = 0u;
    shared_barrier();
    // Thread p has pair p: it counts itself with its expert and so gets its place among
    // that expert's pairs. Then thread e has expert e: the pairs before its own, and the
    // experts before it that have any, are sums over the threads before it.
    const bool have = me < rows * kUsed;
    const unsigned id = have ? ids[me] : 0u, at = have ? atomicAdd(&count[id], 1u) : 0u;
    shared_barrier();
    const unsigned n = count[me], own = n | (n != 0u ? 1u << 16 : 0u);
    unsigned upto = own;
#pragma unroll
    for (unsigned o = 1u; o < 32u; o <<= 1) {
        const unsigned less = __shfl_up(upto, o);
        if (lane >= o) upto += less;
    }
    if (lane == 31u) sums[wid] = upto;
    shared_barrier();
    unsigned all = 0u, before = upto - own;
#pragma unroll
    for (unsigned v = 0; v < 8u; ++v) {
        const unsigned s = sums[v];
        all += s;
        if (v < wid) before += s;
    }
    start[me] = before & 0xffffu;
    if (n != 0u) *(uint4*)(group + 4u + 4u * (before >> 16)) = make_uint4(me, n, before & 0xffffu, 0u);
    shared_barrier();
    if (have) group[kPairs + start[id] + at] = id | me << 16;
    if (me == 0u) group[0] = all >> 16;
}

// The words of moe_router_topk_bf16 for `rows` tokens, and the table. R experts a wave,
// a block for eight tokens. The last block of all to finish picks every token's experts.
// grid = 256 / (8 R) * ceil(rows / 8), block = 256.
template<int R>
__device__ __forceinline__ void router(const unsigned short* w, const float* x, float* logits, unsigned* out, unsigned* counter,
                                       unsigned* group, unsigned* chain, unsigned target, unsigned rows) {
    constexpr int C = R * kHalf;
    constexpr unsigned K = 2048u, NB = kExperts / (8u * (unsigned)R);
    __shared__ __align__(16) Stage xs;
    __shared__ unsigned last;
    __shared__ unsigned ids[kExperts], count[kExperts], start[kExperts], sums[8];
    const unsigned me = threadIdx.x, lane = me & 31u, wid = me >> 5, first = blockIdx.x / NB * (unsigned)kHalf;
    const unsigned e0 = (blockIdx.x % NB * 8u + wid) * (unsigned)R, here = rows - first < (unsigned)kHalf ? rows - first : (unsigned)kHalf;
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
    wide::rounds<2>(xs, x + (size_t)first * K, K, here, [](unsigned k) { return k; }, [&](unsigned k) __attribute__((always_inline)) {
        const unsigned j = lane & 7u, b = (lane >> 3) + 2u * j;
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            float4 v[kHalf];
#pragma unroll
            for (int t = 0; t < kHalf; ++t) v[t] = xs[t][j][(b + 4u * i) & 31u];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const unsigned n = 16u * k + 2u * i, u0 = pinned(q[r][n]), u1 = pinned(q[r][n + 1u]);
#pragma unroll
                for (int t = 0; t < kHalf; ++t) sum[r * kHalf + t] = sum[r * kHalf + t] + dot4(bf16_lo(u0), bf16_hi(u0), bf16_lo(u1), bf16_hi(u1), v[t]);
            }
            if ((i & 1u) == 1u) settle(sum);
        }
    });
    zinc_warp_sums<C>(sum, lane);
    if ((lane & zinc_warp_sums_copies<C>()) == 0u) {
#pragma unroll
        for (int f = 0; f < zinc_warp_sums_left<C>(); ++f) {
            const unsigned i = zinc_warp_sums_base<C>(lane) + (unsigned)f, t = i % kHalf;
            if (t < here) logits[(first + t) * kExperts + e0 + i / kHalf] = sum[f];
        }
    }
    __syncthreads();
    if (me == 0u) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        last = atomicAdd(counter, 1u) == gridDim.x - 1u;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    __syncthreads();
    if (last == 0u) return;
    if (me == 0u) *counter = 0u;
    pick(logits, out, group, rows, ids, count, start, sums);
    zinc_chain_signal(chain); // no other block counts
}

// ---- The experts' gate and up projections ----------------------------------------------
// The words of dmmv_q4k_experts_gu_grouped_v2, whose arithmetic this has, with the
// table above and up to kRows tokens. grid = (sh_rows / 8 + 1) * ceil(T / 8) blocks for
// the shared expert and the gate scalars, then a block for eight rows of an expert; blocks
// past the last expert exit. block = 256.
//
// EARLY: as dmmv_q4k_experts_gu_grouped_v2_wait. The kernel counts its blocks.
template<bool EARLY = false>
__device__ __forceinline__ void gate_up(const unsigned* a_gate, const unsigned* a_up, const float* x, float* act, const unsigned* group,
                                        const unsigned char* sh_gate, const unsigned char* sh_up, const float* sh_gi, float* gate_scalar, const ExpertsGroupPush& pc,
                                        const unsigned* arrived = nullptr, unsigned* chain = nullptr, unsigned x_target = 0u, unsigned table_target = 0u, unsigned copiers = 0u) {
    const unsigned lane = threadIdx.x & 31u, wid = threadIdx.x >> 5, T = pc.T, K = pc.K, M = pc.M;
    const unsigned stride = (kUsed + 1u) * M, groups = (T + 7u) >> 3, shared = (pc.sh_rows >> 3) * groups;
    unsigned b = blockIdx.x;
    if (EARLY) {
        zinc_chain_wait(chain, b < shared + groups ? x_target : table_target);
        x = zinc_after_wait(x); group = zinc_after_wait(group);
    }
    if (b < shared) { // a row of the shared expert for eight tokens
        const unsigned row = (b / groups) * 8u + wid, first = (b % groups) * 8u, here = T - first < 8u ? T - first : 8u;
        const unsigned nblk = K >> 5, sub = (lane & 3u) * 8u;
        const size_t off = (size_t)row * nblk * 34u;
        float sg[8], su[8];
        clear(sg);
        clear(su);
        for (unsigned k = lane >> 2; k < nblk; k += 8u) {
            const unsigned char *bg = sh_gate + off + (size_t)k * 34u, *bu = sh_up + off + (size_t)k * 34u;
            const float dg = zinc_half_to_float(*(const unsigned short*)bg), du = zinc_half_to_float(*(const unsigned short*)bu);
            uint2 g, u;
            __builtin_memcpy(&g, bg + 2u + sub, 8);
            __builtin_memcpy(&u, bu + 2u + sub, 8);
#pragma unroll
            for (unsigned t = 0; t < 8u; ++t) {
                if (t >= here) break;
                const float4* v = (const float4*)(x + (size_t)(first + t) * K + k * 32u + sub);
                const float4 x0 = v[0], x1 = v[1];
                sg[t] = __fmaf_rn(dg, wide::dot8(g.x, g.y, x0, x1), sg[t]);
                su[t] = __fmaf_rn(du, wide::dot8(u.x, u.y, x0, x1), su[t]);
            }
        }
#pragma unroll
        for (unsigned t = 0; t < 8u; ++t) {
            if (t >= here) break;
            const float g = zinc_q4k_wave_sum(sg[t]), u = zinc_q4k_wave_sum(su[t]);
            if (lane == 0u) act[(size_t)(first + t) * stride + kUsed * M + row] = (g / (1.0f + expf(-g))) * u;
        }
        return;
    }
    b -= shared;
    if (b < groups) { // a token's gate of the shared expert
        const unsigned t = b * 8u + wid;
        if (t >= T) return;
        const float* xt = x + (size_t)t * K;
        float s = 0.0f;
        for (unsigned k = lane * 4u; k < K; k += 128u) {
            const float4 w = *(const float4*)(sh_gi + k), v = *(const float4*)(xt + k);
            s += w.x * v.x + w.y * v.y + w.z * v.z + w.w * v.w;
        }
        s = zinc_q4k_wave_sum(s);
        if (lane == 0u) gate_scalar[t] = s;
        return;
    }
    const unsigned w = (b - groups) * 8u + wid, u = w / M, row = w - u * M;
    if (u >= group[0]) return;
    if (EARLY && u >= group[2]) { // on its way
        zinc_wave_wait(arrived + (u - group[2]), copiers, chain);
        a_gate = zinc_after_wait(a_gate); a_up = zinc_after_wait(a_up);
    }
    const uint4 entry = *(const uint4*)(group + 4u + 4u * u);
    const unsigned expert = entry.x, n = entry.y, bpr = K >> 8;
    const unsigned itid = lane & 15u, half = lane >> 4, il = itid >> 2, ir = itid & 3u, v_im = il >> 1, v_in = il & 1u;
    const unsigned l0 = 4u * (2u * ir + v_in), q_off = 32u * v_im + l0, y_loc = 64u * v_im + l0, shift = v_im * 16u;
    const ZincQ4kScaleLane sc = zinc_q4k_scale_lane(lane);
    const unsigned og = expert * pc.slice_a + (row * bpr + half) * 144u, ou = expert * pc.slice_b + (row * bpr + half) * 144u;
    const unsigned ox0 = (half * 256u + y_loc) * 4u;
#pragma nounroll
    for (unsigned k = 0; k < n; k += 4u) {
        const unsigned np = n - k < 4u ? n - k : 4u;
        uint4 info; // four pairs of a list, which starts at any word; past its last pair they are not used
        __builtin_memcpy(&info, group + kPairs + entry.z + k, sizeof info);
        constexpr unsigned most = EARLY ? 255u : 0xffffu; // EARLY: above it, that of an expert on its way
        const unsigned pair[4] = {info.x >> 16 & most, info.y >> 16 & most, info.z >> 16 & most, info.w >> 16 & most};
        unsigned ox[4];
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) ox[j] = ox0 + (pair[j] / kUsed) * K * 4u;
        float sg[4], su[4];
        clear(sg);
        clear(su);
        switch (np) {
        case 1u: zinc_q4k_gu_grouped_pass<1u>(a_gate, a_up, x, og, ou, ox, half, bpr, q_off >> 2, shift, sc, sg, su); break;
        case 2u: zinc_q4k_gu_grouped_pass<2u>(a_gate, a_up, x, og, ou, ox, half, bpr, q_off >> 2, shift, sc, sg, su); break;
        case 3u: zinc_q4k_gu_grouped_pass<3u>(a_gate, a_up, x, og, ou, ox, half, bpr, q_off >> 2, shift, sc, sg, su); break;
        default: zinc_q4k_gu_grouped_pass<4u>(a_gate, a_up, x, og, ou, ox, half, bpr, q_off >> 2, shift, sc, sg, su); break;
        }
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            if (j >= np) break;
            const float g = zinc_q4k_wave_sum(sg[j]), u2 = zinc_q4k_wave_sum(su[j]);
            if (lane == 0u) act[(size_t)(pair[j] / kUsed) * stride + (pair[j] % kUsed) * M + row] = (g / (1.0f + expf(-g))) * u2;
        }
    }
}

// ---- The experts' down projection --------------------------------------------------------
// The words of dmmv_q4k_experts_down_grouped_v2 for T = pc.T tokens, as wide::experts_down
// has them. The pairs come in the table's order, four at a time. Those of one expert are
// neighbours, so a wave turns an expert's weights into floats once. A block has twice as many
// waves as there, which halves the times that the pairs' activations are read. Last comes
// the shared expert, four tokens at a time. R rows a wave, grid = M / (16 R), block = 512.
template<int R>
struct Pairs { // four pairs: the weights of R rows, and one of the activations a thread
    uint4 h[4][R];
    unsigned q0[4][R], q1[4][R], expert[4];
    float a[4];
};
template<int R, bool EARLY = false>
__device__ __forceinline__ void experts_down(const unsigned* a_down, const float* act, float* y, const unsigned* routing, const unsigned char* sh_down,
                                             const float* gate_scalar, const unsigned* group, unsigned* chain, const ExpertsGroupPush& pc,
                                             const unsigned* plan = nullptr, unsigned target = 0u, unsigned copiers = 0u) {
    constexpr unsigned NU = kUsed, NP = kRows * NU, K = 512u, W = 16u;
    constexpr int C = 4 * R;
    __shared__ __align__(16) float xs[4][K];
    __shared__ float dots[W * R][NP + kRows];
    __shared__ unsigned list[NP];
    const unsigned me = threadIdx.x, lane = me & 31u, wid = me >> 5, row0 = (blockIdx.x * W + wid) * (unsigned)R;
    const unsigned rows = pc.T, pairs = rows * NU, stride = (NU + 1u) * K, sub = (lane & 3u) * 8u;
    if (EARLY) {
        prefetch_code<8>();
        zinc_chain_wait(chain, target);
        a_down = zinc_after_wait(a_down); act = zinc_after_wait(act); routing = zinc_after_wait(routing);
        gate_scalar = zinc_after_wait(gate_scalar); group = zinc_after_wait(group);
    }
    // EARLY: 1 + an expert's place in the plan << 24 for one on its way, which come last.
    if (me < NP) list[me] = group[kPairs + (me < pairs ? me : pairs - 1u)];
    shared_barrier();
    const unsigned itid = lane & 15u, half = lane >> 4;
    const unsigned il = itid >> 2, ir = itid & 3u, v_im = il >> 1, v_in = il & 1u;
    const unsigned l0 = 4u * (2u * ir + v_in), q_off = 32u * v_im + l0, y_loc = 64u * v_im + l0;
    const ZincQ4kScaleLane sc = zinc_q4k_scale_lane(lane);
    const char* const wbase = (const char*)a_down + (size_t)(row0 * 2u + half) * 144u;
    Pairs<R> next[2];
    const auto fetch = [&](Pairs<R>& f, unsigned k) {
        unsigned from[4];
#pragma unroll
        for (unsigned i = 0; i < 4u; ++i) {
            const unsigned info = __builtin_amdgcn_readfirstlane(list[k + i < pairs ? k + i : pairs - 1u]), pair = EARLY ? info >> 16 & 255u : info >> 16;
            if (EARLY && info >> 24 != 0u) zinc_wave_wait(plan + plan_arrived_down + (info >> 24) - 1u, copiers, chain);
            f.expert[i] = info & 0xffffu;
            from[i] = (pair / NU) * stride + (pair % NU) * K;
            const char* p = wbase + (size_t)f.expert[i] * pc.slice_a;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                f.h[i][r] = *(const uint4*)(p + 288u * (unsigned)r);
                f.q0[i][r] = *(const unsigned*)(p + 288u * (unsigned)r + 16u + (q_off & ~3u));
                f.q1[i][r] = *(const unsigned*)(p + 288u * (unsigned)r + 80u + (q_off & ~3u));
            }
        }
#pragma unroll
        for (unsigned i = 0; i < 4u; ++i) f.a[i] = act[from[i] + me];
        zinc_res_sched_fence();
    };
    float o[R][16];
    unsigned expert = ~0u; // whose weights `o` has
    const auto use = [&](const Pairs<R>& f, Pairs<R>& other, unsigned k) { // pairs k .. k + 3
        if (k != 0u) shared_barrier();
        // Of a superblock's four words of scales a lane needs one value, so this frees
        // registers for the next pairs.
        float scale[4][R];
        unsigned q0[4][R], q1[4][R];
#pragma unroll
        for (unsigned i = 0; i < 4u; ++i) {
            xs[i][me] = f.a[i];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                scale[i][r] = zinc_q4k_scale_value({f.h[i][r].x, f.h[i][r].y, f.h[i][r].z, f.h[i][r].w, 0u, 0u}, sc);
                q0[i][r] = f.q0[i][r]; q1[i][r] = f.q1[i][r];
                asm volatile("" : "+v"(scale[i][r]), "+v"(q0[i][r]), "+v"(q1[i][r]));
            }
        }
        const unsigned id[4] = {f.expert[0], f.expert[1], f.expert[2], f.expert[3]};
        fetch(other, k + 4u);
        shared_barrier();
        float v[C];
#pragma unroll
        for (unsigned i = 0; i < 4u; ++i) {
            if (id[i] != expert) {
                expert = id[i];
#pragma unroll
                for (int r = 0; r < R; ++r) zinc_q4k_deq16_shared({0u, 0u, 0u, 0u, pinned(q0[i][r]), pinned(q1[i][r])}, scale[i][r], o[r]);
            }
            const float4* p = (const float4*)xs[i] + 64u * half + (y_loc >> 2);
            const float4 x0 = p[0], x1 = p[8], x2 = p[32], x3 = p[40];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float& d = v[(int)i * R + r];
                d = 0.0f + zinc_q4k_dot16<false>(o[r], x0, x1, x2, x3);
                asm volatile("" : "+v"(d)); // before the next expert's weights become floats
            }
        }
        zinc_warp_sums<C>(v, lane);
        if ((lane & zinc_warp_sums_copies<C>()) != 0u) return;
#pragma unroll
        for (int q = 0; q < zinc_warp_sums_left<C>(); ++q) {
            const unsigned c = zinc_warp_sums_base<C>(lane) + (unsigned)q, i = c / (unsigned)R;
            if (k + i < pairs) dots[wid * R + c % (unsigned)R][EARLY ? list[k + i] >> 16 & 255u : list[k + i] >> 16] = v[q];
        }
    };
    fetch(next[0], 0u);
#pragma nounroll
    for (unsigned k = 0; k < pairs; k += 8u) {
        use(next[0], next[1], k);
        if (k + 4u < pairs) use(next[1], next[0], k + 4u);
    }
    // The shared expert.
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
    float sx[4];
    const auto ask = [&](unsigned t0) {
#pragma unroll
        for (unsigned i = 0; i < 4u; ++i) sx[i] = act[held(t0 + i, rows) * stride + NU * K + me];
        zinc_res_sched_fence();
    };
    ask(0u);
#pragma nounroll
    for (unsigned t0 = 0; t0 < rows; t0 += 4u) {
        constexpr int V = R * 4;
        shared_barrier();
#pragma unroll
        for (unsigned i = 0; i < 4u; ++i) xs[i][me] = sx[i];
        ask(t0 + 4u);
        shared_barrier();
        float sum[V];
        clear(sum);
#pragma unroll
        for (unsigned b = 0; b < 2u; ++b) {
            float4 v[4][2];
#pragma unroll
            for (unsigned t = 0; t < 4u; ++t) {
                const float4* p = (const float4*)xs[t] + ((lane >> 2) + 8u * b) * 8u + (sub >> 2);
                v[t][0] = p[0]; v[t][1] = p[1];
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float d = zinc_half_to_float(sd[r][b]);
                const unsigned u0 = pinned(sq[r][b].x), u1 = pinned(sq[r][b].y);
#pragma unroll
                for (int t = 0; t < 4; ++t) sum[r * 4 + t] = __fmaf_rn(d, wide::dot8(u0, u1, v[t][0], v[t][1]), sum[r * 4 + t]);
            }
        }
        settle(sum);
        zinc_warp_sums<V>(sum, lane);
        if ((lane & zinc_warp_sums_copies<V>()) != 0u) continue;
#pragma unroll
        for (int q = 0; q < zinc_warp_sums_left<V>(); ++q) {
            const unsigned c = zinc_warp_sums_base<V>(lane) + (unsigned)q, t = t0 + c % 4u;
            if (t < rows) dots[wid * R + c / 4u][NP + t] = sum[q];
        }
    }
    __syncthreads();
    // The routed experts by their weights, then the shared one by its gate.
    static_assert(W * R * kRows == 512, "a thread a row and token");
    const unsigned r = me / (unsigned)kRows, t = me % (unsigned)kRows;
    if (t < rows) {
        const float4* rw = (const float4*)(routing + t * 2u * NU + NU);
        const float4 wa = rw[0], wb = rw[1];
        const float gs = gate_scalar[t], w[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
        float* to = y + (size_t)t * pc.M + blockIdx.x * W * R + r;
        const float y0 = *to;
        float sum = 0.0f;
#pragma unroll
        for (unsigned e = 0; e < NU; ++e) sum = __fmaf_rn(w[e], dots[r][t * NU + e], sum);
        sum = __fmaf_rn(1.0f / (1.0f + expf(-gs)), dots[r][NP + t], sum);
        *to = y0 + sum;
    }
    zinc_chain_signal(chain);
}

// ---- The projections of a block -----------------------------------------------------------
// The words of dmmv_multi4_btok<T>_tr for up to kRows tokens, K = 2048. Their inputs take the
// shared memory of two blocks, which is all that a processor has. So a block holds one half
// of every token's values for the whole launch, and computes that half of the rows' sums,
// 64 rows a round, with the weights of the next round always on their way. Blocks 2 p and
// 2 p + 1 have the same rows. Neither waits for the other: each leaves its sums in `parts`
// and counts itself there, and the later one adds the two and signals the chain, so that a
// launch counts kTwins times. grid = 2 * kTwins, block = 512.
//   parts: counts of the blocks of every group (kTwins of them, then a mixer's), then a
//   mixer's sums of its inject rows, then kParts sums a thread of every block
enum { kTwins = 32, kRound = 64, kParts = 13, kMixerCounts = kTwins, kInjects = 64, kPartsHead = kInjects + 8 * 4 * kRows };
// One half's 1,024 values, as in Stage. Odd tokens have the values of a float4 as y, x, w, z:
// a wave's float4s lie in its registers one after another, and dual instructions take their
// operands from different banks of four.
typedef float4 HalfStage[kRows][8][32];

// A lane's block of four rows of a Q8_0 matrix: word j of row r at 8 r + j.
struct Rows4 {
    Words32 q;
    unsigned short scale[4];
    __device__ __forceinline__ void load(const unsigned char* at, unsigned row_bytes) {
#pragma unroll
        for (unsigned r = 0; r < 4u; ++r) {
            const unsigned char* block = at + (size_t)r * row_bytes;
            uint4 a, b;
            scale[r] = *(const unsigned short*)block;
            __builtin_memcpy(&a, block + 2, 16);
            __builtin_memcpy(&b, block + 18, 16);
            const unsigned n = 8u * r;
            q[n] = a.x; q[n + 1u] = a.y; q[n + 2u] = a.z; q[n + 3u] = a.w;
            q[n + 4u] = b.x; q[n + 5u] = b.y; q[n + 6u] = b.z; q[n + 7u] = b.w;
        }
    }
};
// An operation of four chains at a time, of two rows' weights and the same value of an even
// token and the odd one after it, so that neighbours become dual instructions.
__device__ __forceinline__ void begin(float (&p)[4], float a, float b, float even, float odd) {
    p[0] = __fmul_rn(a, even); p[1] = __fmul_rn(a, odd); p[2] = __fmul_rn(b, even); p[3] = __fmul_rn(b, odd);
    __builtin_amdgcn_sched_barrier(0);
}
__device__ __forceinline__ void go_on(float (&p)[4], float a, float b, float even, float odd) {
    p[0] = __fmaf_rn(a, even, p[0]); p[1] = __fmaf_rn(a, odd, p[1]); p[2] = __fmaf_rn(b, even, p[2]); p[3] = __fmaf_rn(b, odd, p[3]);
    __builtin_amdgcn_sched_barrier(0);
}
// dot4 of rows r and r + 1 with tokens t (even) and t + 1, each into its sum.
template<int R>
__device__ __forceinline__ void chains(float (&sum)[R * kHalf], const float (&d)[R], const float (&q)[R][4], const float4 (&v)[kHalf], int r, int t) {
    const float4 a = v[t], b = v[t + 1];
    float p[4];
    begin(p, q[r][1], q[r + 1][1], a.y, b.x);
    go_on(p, q[r][0], q[r + 1][0], a.x, b.y);
    go_on(p, q[r][2], q[r + 1][2], a.z, b.w);
    go_on(p, q[r][3], q[r + 1][3], a.w, b.z);
#pragma unroll
    for (int i = 0; i < 4; ++i) sum[(r + i / 2) * kHalf + t + i % 2] = __fmaf_rn(d[r + i / 2], p[i], sum[(r + i / 2) * kHalf + t + i % 2]);
    __builtin_amdgcn_sched_barrier(0);
}

// Whether this block is the last of its group of N, all of whose sums it then sees. The
// count needs no reset: N, a power of two, divides what every launch adds.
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

__device__ __forceinline__ void projections(const unsigned char* w0, const unsigned char* w1, const unsigned char* w2, const unsigned char* w3, const float* x,
                                            float* y0, float* y1, float* y2, float* y3, unsigned* chain, float* parts, const DmmvMultiPPush& pc) {
    constexpr unsigned K = 2048u, kBytes = 64u * 34u;
    __shared__ __align__(16) HalfStage xs;
    const unsigned me = threadIdx.x, lane = me & 31u, wid = me >> 5, half = blockIdx.x & 1u, twin = blockIdx.x >> 1, rows = pc.flags >> 8;
    const auto weights = [&](unsigned m) { return m == 0u ? w0 : m == 1u ? w1 : m == 2u ? w2 : w3; }; // an array would lie in scratch memory
    const auto out = [&](unsigned m) { return m == 0u ? y0 : m == 1u ? y1 : m == 2u ? y2 : y3; };
    const auto rows_of = [&](unsigned m) { return m == 0u ? pc.p.rows[0] : m == 1u ? pc.p.rows[1] : m == 2u ? pc.p.rows[2] : pc.p.rows[3]; };
    // The Q8_0 matrices have the rounds' rows one after another. The BF16 ones, which are
    // the last and have 2 kTwins rows together, have two rows a pair of blocks.
    unsigned chunks = 0u, bf = 4u, bf_row = 2u * twin;
#pragma unroll
    for (unsigned m = 0; m < 4u; ++m) {
        if (pc.p.types[m] == 0u) chunks += pc.p.rows[m] / (unsigned)kRound;
        else if (bf == 4u) {
            if (bf_row < pc.p.rows[m]) bf = m;
            else bf_row -= pc.p.rows[m];
        }
    }
    const unsigned n = (chunks - twin + (unsigned)kTwins - 1u) / (unsigned)kTwins;
    const auto place = [&](unsigned c, unsigned& m, unsigned& row) { // this wave's first row of round c
        unsigned chunk = twin + (unsigned)kTwins * c;
        m = 0u;
#pragma unroll
        for (unsigned i = 0; i < 3u; ++i) {
            const unsigned have = pc.p.types[i] == 0u ? pc.p.rows[i] / (unsigned)kRound : 0u;
            if (m == i && chunk >= have) { chunk -= have; ++m; }
        }
        row = chunk * (unsigned)kRound + 4u * wid;
    };
    const auto fetch = [&](Rows4& f, unsigned c) {
        unsigned m, row;
        place(c, m, row);
        f.load(weights(m) + (size_t)row * kBytes + (lane + 32u * half) * 34u, kBytes);
    };
    Rows4 now, next;
    fetch(now, 0u);
    pace();
    if (n > 1u) fetch(next, 1u);
    // A lane's words of the BF16 rows, whose halves are other values than the stage's: chunks
    // of eight at lane + 32 half + 64 c. Wave w takes token w.
    uint4 b[2][4];
    float4 bx[4][2];
    const unsigned chunk0 = lane + 32u * half;
    if (bf < 4u) {
#pragma unroll
        for (unsigned r = 0; r < 2u; ++r)
#pragma unroll
            for (unsigned c = 0; c < 4u; ++c) b[r][c] = ((const uint4*)weights(bf))[(size_t)(bf_row + r) * 256u + chunk0 + 64u * c];
    }
    prefetch_code<12>();
    zinc_chain_wait(chain, pc.target);
    float* const mine = parts + kPartsHead + (size_t)blockIdx.x * (512u * (unsigned)kParts);
    {
        const unsigned k = me & 255u, j = k & 7u, at = ((k >> 3) + 2u * j) & 31u, t0 = (me >> 8) * (unsigned)kHalf;
        float4 v[kHalf];
#pragma unroll
        for (unsigned t = 0; t < (unsigned)kHalf; ++t) v[t] = ((const float4*)(x + (size_t)held(t0 + t, rows) * K + half * 1024u))[k];
        if (bf < 4u) {
#pragma unroll
            for (unsigned c = 0; c < 4u; ++c) {
                const float4* from = (const float4*)(x + (size_t)held(wid, rows) * K) + 2u * (chunk0 + 64u * c);
                bx[c][0] = from[0]; bx[c][1] = from[1];
            }
        }
        zinc_res_sched_fence();
#pragma unroll
        for (unsigned t = 0; t < (unsigned)kHalf; ++t) xs[t0 + t][j][at] = (t & 1u) == 0u ? v[t] : make_float4(v[t].y, v[t].x, v[t].w, v[t].z);
    }
    if (bf < 4u) {
        float s[2] = {0.0f, 0.0f};
#pragma unroll
        for (unsigned c = 0; c < 4u; ++c)
#pragma unroll
            for (unsigned r = 0; r < 2u; ++r) s[r] = s[r] + dot8(b[r][c], bx[c][0], bx[c][1]);
        zinc_warp_sums<2>(s, lane);
        if ((lane & zinc_warp_sums_copies<2>()) == 0u) mine[12u * 512u + zinc_warp_sums_base<2>(lane) * (unsigned)kRows + wid] = s[0];
    }
    shared_barrier();
#pragma nounroll
    for (unsigned c = 0;;) {
#pragma nounroll
        for (unsigned g = 0; g < 2u; ++g) { // eight tokens at a time
            float sum[4 * kHalf], d[4];
            clear(sum);
#pragma unroll
            for (int r = 0; r < 4; ++r) d[r] = zinc_half_to_float(now.scale[r]);
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j) {
                float4 v[kHalf];
#pragma unroll
                for (unsigned t = 0; t < (unsigned)kHalf; ++t) v[t] = xs[g * (unsigned)kHalf + t][j][(lane + 2u * j) & 31u];
                float q[4][4];
#pragma unroll
                for (unsigned r = 0; r < 4u; ++r) {
                    const unsigned u = pinned(now.q[8u * r + j]);
                    q[r][0] = int8(u, 0u); q[r][1] = int8(u, 1u); q[r][2] = int8(u, 2u); q[r][3] = (float)((int)u >> 24);
                }
#pragma unroll
                for (int r = 0; r < 4; r += 2)
#pragma unroll
                    for (int t = 0; t < kHalf; t += 2) chains(sum, d, q, v, r, t);
                settle(sum);
            }
            zinc_warp_sums<4 * kHalf>(sum, lane); // lane l has row l / 8 and token l % 8
            mine[(2u * c + g) * 512u + me] = sum[0];
        }
        if (++c >= n) break;
        now = next;
        if (c + 1u < n) fetch(next, c + 1u);
    }
    // Both halves of a sum, in either order the same.
    if (!last_of<2>(*(unsigned*)xs, (unsigned*)parts + twin)) return;
    const float* const other = parts + kPartsHead + (size_t)(blockIdx.x ^ 1u) * (512u * (unsigned)kParts);
#pragma nounroll
    for (unsigned i = 0; i < 2u * n; ++i) {
        unsigned m, row;
        place(i >> 1, m, row);
        const unsigned t = (i & 1u) * (unsigned)kHalf + (lane & 7u);
        if (t < rows) out(m)[(size_t)t * rows_of(m) + row + (lane >> 3)] = mine[i * 512u + me] + other[i * 512u + me];
    }
    if (bf < 4u && me < 2u * (unsigned)kRows) {
        const unsigned t = me % (unsigned)kRows, r = bf_row + me / (unsigned)kRows;
        if (t < rows) out(bf)[(size_t)t * rows_of(bf) + r] = mine[12u * 512u + me] + other[12u * 512u + me];
    }
    zinc_chain_signal(chain);
}

// ---- Rounds of a Q8_0 matrix ----------------------------------------------------------------
// Two rows a wave, all in registers before the wait, and of each row a block a lane and round.
// Word j of round i's block of row r is at 8 i + j of q[r], its scale at 2 i + r.
struct TwoRows {
    Words32 q[2];
    wide::Words8 scale;
    template<typename Block>
    __device__ __forceinline__ void load(const unsigned char* a, unsigned row_bytes, Block block_of) {
#pragma unroll
        for (unsigned i = 0; i < 4u; ++i)
#pragma unroll
            for (unsigned r = 0; r < 2u; ++r) {
                const unsigned char* block = a + r * row_bytes + block_of(i) * 34u;
                uint4 lo, hi;
                scale[2u * i + r] = *(const unsigned short*)block;
                __builtin_memcpy(&lo, block + 2, 16);
                __builtin_memcpy(&hi, block + 18, 16);
                const unsigned n = 8u * i;
                q[r][n] = lo.x; q[r][n + 1u] = lo.y; q[r][n + 2u] = lo.z; q[r][n + 3u] = lo.w;
                q[r][n + 4u] = hi.x; q[r][n + 5u] = hi.y; q[r][n + 6u] = hi.z; q[r][n + 7u] = hi.w;
                pace();
            }
    }
};
// A thread's float4 of T tokens on their way to shared memory (see wide::Quads), at byte
// offsets of 32 bits, for which there are registers.
template<int T> struct Bring {
    Bring<T - 1> less;
    float a, b, c, d;
    __device__ __forceinline__ void load(const char* from, unsigned token_bytes, unsigned t0, unsigned rows) {
        less.load(from, token_bytes, t0, rows);
        const float4 v = *(const float4*)(from + held(t0 + (unsigned)T - 1u, rows) * token_bytes);
        a = v.x; b = v.y; c = v.z; d = v.w;
    }
    __device__ __forceinline__ void store(HalfStage& xs, unsigned t0, unsigned j, unsigned at) const {
        less.store(xs, t0, j, at);
        xs[t0 + (unsigned)T - 1u][j][at] = T % 2 == 1 ? make_float4(a, b, c, d) : make_float4(b, a, d, c);
    }
};
template<> struct Bring<0> {
    __device__ __forceinline__ void load(const char*, unsigned, unsigned, unsigned) {}
    __device__ __forceinline__ void store(HalfStage&, unsigned, unsigned, unsigned) const {}
};
// Four rounds of 1,024 values, from(i) on of x's `width`, against round i's blocks, for
// eight tokens and then for the others. A step's values fill one half of the shared memory
// while the waves may still be at the last step's in the other. sum has the tokens of the
// first row before those of the second. after(g, i) follows round i of tokens 8 g ... The
// block has 256 kHalf / T threads.
template<int T, typename From, typename After>
__device__ __forceinline__ void q8_rounds(HalfStage& xs, const float* x, unsigned width, unsigned rows, const TwoRows& w, float (&sum)[2 * kHalf], From from, After after) {
    const unsigned me = threadIdx.x, lane = me & 31u, part = me & 255u, j0 = part & 7u, at = ((part >> 3) + 2u * j0) & 31u, t0 = (me >> 8) * (unsigned)T;
    Bring<T> next;
    const auto fetch = [&](unsigned n) {
        next.load((const char*)(x + from(n & 3u)) + part * 16u, width * 4u, 2u * (n & 4u) + t0, rows);
        zinc_res_sched_fence();
    };
    fetch(0u);
#pragma nounroll
    for (unsigned n = 0; n < 8u; ++n) {
        const unsigned i = n & 3u, half = (n & 1u) * (unsigned)kHalf;
        next.store(xs, half + t0, j0, at);
        shared_barrier();
        if (n < 7u) fetch(n + 1u);
        float d[2];
#pragma unroll
        for (unsigned r = 0; r < 2u; ++r) {
            d[r] = zinc_half_to_float((unsigned short)w.scale[2u * i + r]);
            asm volatile("" : "+v"(d[r])); // a conversion in the sums' instructions keeps those from pairing
        }
#pragma unroll
        for (unsigned j = 0; j < 8u; ++j) {
            float q[2][4];
#pragma unroll
            for (unsigned r = 0; r < 2u; ++r) {
                const unsigned u = pinned(w.q[r][8u * i + j]);
                q[r][0] = int8(u, 0u); q[r][1] = int8(u, 1u); q[r][2] = int8(u, 2u); q[r][3] = (float)((int)u >> 24);
            }
            float4 v[kHalf];
#pragma unroll
            for (unsigned t = 0; t < (unsigned)kHalf; ++t) v[t] = xs[half + t][j][(lane + 2u * j) & 31u];
            zinc_res_sched_fence();
#pragma unroll
            for (int t = 0; t < kHalf; t += 2) chains(sum, d, q, v, 0, t);
            settle(sum);
        }
        after(n >> 2, i);
    }
}

// ---- The projection out of a recurrent or attention block ----------------------------------
// The words of dmmv_q8_0_btok<T>_r4_tr, as wide::out_projection, K = 4096, for up to kRows
// tokens. A row's first half has quarters 0 and 2 of the values, its second 1 and 3.
// grid = M / 64, block = 1024.
__device__ __forceinline__ void out_projection(const unsigned char* a, const float* x, float* y, unsigned* chain, const DmmvPush& pc, unsigned target, unsigned rows, const Ahead& ahead) {
    constexpr int C = 2 * kHalf;
    __shared__ __align__(16) HalfStage xs;
    const unsigned lane = threadIdx.x & 31u, row0 = (blockIdx.x * 32u + (threadIdx.x >> 5)) * 2u;
    const auto quarter = [](unsigned i) { return i < 2u ? 2u * i : 2u * i - 3u; };
    TwoRows w;
    w.load(a + (size_t)row0 * (128u * 34u), 128u * 34u, [&](unsigned i) { return 32u * quarter(i) + lane; });
    prefetch_code<12>();
    zinc_chain_wait(chain, target);
    float sum[C], first = 0.0f;
    clear(sum);
    const unsigned wid = threadIdx.x >> 5;
    if (wid < 8u) ahead.ready();
    q8_rounds<2>(xs, x, 4096u, rows, w, sum, [&](unsigned i) { return 1024u * quarter(i); }, [&](unsigned g, unsigned i) __attribute__((always_inline)) {
        const unsigned page = ((4u * g + i) * 8u + wid) * 32u + blockIdx.x; // 2,048 in all
        if (wid < 8u && page < ahead.pages) ahead.ask(page);
        if ((i & 1u) == 0u) return;
        zinc_warp_sums<C>(sum, lane); // a lane keeps one sum
        const unsigned n = zinc_warp_sums_base<C>(lane), t = g * (unsigned)kHalf + n % (unsigned)kHalf;
        if (i == 1u) first = sum[0];
        else if ((lane & zinc_warp_sums_copies<C>()) == 0u && t < rows) {
            float* o = (float*)((char*)y + (t * pc.M + row0 + n / (unsigned)kHalf) * 4u);
            if (pc.acc_mode != 0u) *o += first + sum[0]; else *o = first + sum[0];
        }
        clear(sum);
    });
    zinc_chain_signal(chain);
}

// ---- A mixer ------------------------------------------------------------------------------
// The words of qwen4_hc_norm_down_up_tok<T>_*, as wide::mixer, for up to kRows tokens.
// grid = kDowns + kUps, block = 512, a block of each kind for every processor:
//   kDowns  combine and norm two of the streams each, then rows of the down projection:
//             BF16: the plain kernel adds eight sums of 256 columns of every stream. A block
//                   has one of the eight for 64 rows, so that its values of all tokens fit
//                   its shared memory and are read once.
//             Q8_0: it adds two halves, each a chain through the four streams. A block has
//                   one half of 32 rows, and a stream's 1,024 values a round.
//           The last block of a group adds up its rows' sums and signals.
//   kUps    up mix: 64 of the 2,048 outputs each
// The first group goes on to the four inject rows, which only later mixers read, and
// signals chain[1].
enum { kDowns = 32, kUps = 32, kMixerSeen = 64 };
template<bool Q8> struct Groups; // blocks a group, rows a wave and a block, groups
struct FourRows;
template<> struct Groups<false> { typedef FourRows Weights; enum : unsigned { kBlocks = 8, kWave = 4, kRowsEach = 64, kCount = 4, kBytes = 16384 }; };
template<> struct Groups<true> { typedef TwoRows Weights; enum : unsigned { kBlocks = 2, kWave = 2, kRowsEach = 32, kCount = 8, kBytes = 256 * 34 }; };

// wide::role_of for two kinds of kDowns and kUps blocks.
__device__ __forceinline__ unsigned role_of(unsigned& role, unsigned* drawn, unsigned* seen, unsigned launch, bool spread) {
    if (threadIdx.x == 0u) {
        const bool first = spread && atomicExch(seen + wide::processor(), launch) != launch;
        const unsigned n = atomicAdd(drawn, first ? 1u << 16 : 1u), firsts = n >> 16, others = n & 0xffffu;
        if (firsts + others == kDowns + kUps - 1u) atomicExch(drawn, 0u);
        if (!spread) role = others;
        else if (first) role = firsts < kDowns ? firsts : 2u * kDowns + kUps - 1u - firsts;
        else role = others < kUps ? kDowns + others : kDowns + kUps - 1u - others;
    }
    __syncthreads();
    return role;
}

// Four rows a wave of a BF16 matrix, 256 columns of each of the four streams: word i of a
// lane's eight weights of stream s in row r is at 16 (r % 2) + 4 s + i of pair[r / 2].
struct FourRows {
    Words32 pair[2];
    __device__ __forceinline__ void load(const unsigned char* a, unsigned kind) {
#pragma unroll
        for (unsigned r = 0; r < 4u; ++r) {
#pragma unroll
            for (unsigned s = 0; s < 4u; ++s) {
                const uint4 u = ((const uint4*)a)[r * 1024u + 256u * s + 32u * kind + (threadIdx.x & 31u)];
                const unsigned n = 16u * (r & 1u) + 4u * s;
                Words32& to = pair[r >> 1];
                to[n] = u.x; to[n + 1u] = u.y; to[n + 2u] = u.z; to[n + 3u] = u.w;
            }
            pace();
        }
    }
};
// The sums of a group's block: out has `width` rows a token, kRows tokens a kind (or half).
__device__ __forceinline__ void down_part(HalfStage& xs, const FourRows& w, const float* xn, float* out, unsigned width, unsigned row0, unsigned kind, unsigned rows, unsigned waves) {
    const unsigned me = threadIdx.x, lane = me & 31u, wid = me >> 5;
    {
        const unsigned part = me & 255u, j = part & 7u, at = ((part >> 3) + 2u * j) & 31u, t0 = (me >> 8) * (unsigned)kHalf;
        Bring<kHalf> x;
        x.load((const char*)(xn + (part >> 6) * 2048u + 256u * kind + (part & 63u) * 4u), 32768u, t0, rows);
        zinc_res_sched_fence();
        x.store(xs, t0, j, at);
    }
    shared_barrier();
    if (wid >= waves) return;
#pragma nounroll
    for (unsigned g = 0; g < 2u; ++g) {
        float sum[4 * kHalf];
        clear(sum);
#pragma nounroll
        for (unsigned s = 0; s < 4u; ++s) {
            const unsigned block = 8u * s + (lane >> 2), j = 2u * (lane & 3u), at = (block + 2u * j) & 31u;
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
                for (int t = 0; t < kHalf; t += 2) {
                    const HalfStage& v = xs;
                    const unsigned t0 = g * (unsigned)kHalf + (unsigned)t;
                    const float4 a0 = v[t0][j][at], a1 = v[t0][j + 1u][(at + 2u) & 31u], b0 = v[t0 + 1u][j][at], b1 = v[t0 + 1u][j + 1u][(at + 2u) & 31u];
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
#pragma unroll
                    for (int i = 0; i < 4; ++i) sum[(2 * h + i / 2) * kHalf + t + i % 2] = sum[(2 * h + i / 2) * kHalf + t + i % 2] + p[i];
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
            settle(sum);
        }
        zinc_warp_sums<4 * kHalf>(sum, lane); // lane l has row l / 8 and token l % 8
        out[(kind * (unsigned)kRows + g * (unsigned)kHalf + (lane & 7u)) * width + row0 + 4u * wid + (lane >> 3)] = sum[0];
    }
}
__device__ __forceinline__ void down_part(HalfStage& xs, const TwoRows& w, const float* xn, float* out, unsigned width, unsigned row0, unsigned half, unsigned rows, unsigned waves) {
    constexpr int C = 2 * kHalf;
    const unsigned lane = threadIdx.x & 31u, wid = threadIdx.x >> 5, n = zinc_warp_sums_base<C>(lane);
    float sum[C];
    clear(sum);
    q8_rounds<4>(xs, xn, 8192u, rows, w, sum, [&](unsigned i) { return 2048u * i + 1024u * half; }, [&](unsigned g, unsigned i) __attribute__((always_inline)) {
        if (i < 3u) return;
        zinc_warp_sums<C>(sum, lane);
        if (wid < waves && (lane & zinc_warp_sums_copies<C>()) == 0u)
            out[(half * (unsigned)kRows + g * (unsigned)kHalf + n % (unsigned)kHalf) * width + row0 + 2u * wid + n / (unsigned)kHalf] = sum[0];
        clear(sum);
    });
}
// The group's last block adds up the parts of `count` rows from row0 on.
template<bool Q8>
__device__ __forceinline__ void add_up(const float* part, float* lo, unsigned width, unsigned row0, unsigned count, unsigned M, unsigned first, bool inject, unsigned rows) {
#pragma nounroll
    for (unsigned i = threadIdx.x; i < count * (unsigned)kRows; i += 512u) {
        const unsigned t = i / count, row = row0 + i % count;
        if (t >= rows || first + row >= M) continue;
        constexpr int N = Q8 ? 2 : 8;
        float z[N], y;
#pragma unroll
        for (unsigned k = 0; k < (unsigned)N; ++k) z[k] = part[(k * (unsigned)kRows + t) * width + row] + 0.0f;
        if constexpr (Q8) y = z[0] + z[1];
        else y = ((z[0] + z[4]) + (z[2] + z[6])) + ((z[1] + z[5]) + (z[3] + z[7]));
        lo[t * M + first + row] = inject ? y * 0.25f : y;
    }
}

template<bool BF16>
__device__ __forceinline__ void up_mix(float4 (&act)[kRows][64], const unsigned char* w, const float* lo, const float* xn, float* mixed, float* acc,
                                       unsigned* chain, unsigned stride, unsigned q, unsigned target, unsigned rows) {
    const unsigned me = threadIdx.x, lane = me & 31u, i0 = (q * 16u + (me >> 5)) * 4u, k0 = lane * 8u;
    // Four outputs a wave. BF16: word i of stream s of output o at 16 (o % 2) + 4 s + i of
    // words[o / 2]. Q8_0: at 8 o + 2 s + i of words[0], the scale in half o % 2 of scale[2 s + o / 2].
    Words32 words[2];
    wide::Words8 scale;
#pragma unroll
    for (unsigned o = 0; o < 4u; ++o) {
#pragma unroll
        for (unsigned s = 0; s < 4u; ++s) {
            const unsigned row = s * 2048u + i0 + o;
            if constexpr (BF16) {
                const uint4 u = *(const uint4*)(w + (size_t)row * 512u + k0 * 2u);
                const unsigned n = 16u * (o & 1u) + 4u * s;
                Words32& to = words[o >> 1];
                to[n] = u.x; to[n + 1u] = u.y; to[n + 2u] = u.z; to[n + 3u] = u.w;
            } else {
                const unsigned char* block = w + (size_t)row * (8u * 34u) + (k0 >> 5) * 34u;
                const unsigned h = *(const unsigned short*)block, n = 2u * s + (o >> 1);
                scale[n] = (o & 1u) == 0u ? h : scale[n] | h << 16;
                uint2 u;
                __builtin_memcpy(&u, block + 2u + (k0 & 31u), 8);
                words[0][8u * o + 2u * s] = u.x; words[0][8u * o + 2u * s + 1u] = u.y;
            }
        }
        pace();
    }
    prefetch_code<12>();
    zinc_chain_wait(chain, target);
    wide::Words8 xv; // stream s of the lane's token of half g at 4 g + s, as bits
#pragma unroll
    for (unsigned g = 0; g < 2u; ++g)
#pragma unroll
        for (unsigned s = 0; s < 4u; ++s) xv[4u * g + s] = ((const unsigned*)xn)[held(g * (unsigned)kHalf + (lane & 7u), rows) * 8192u + s * 2048u + i0 + (lane >> 3)];
    {
        const unsigned k = me & 255u, t0 = me >> 8;
        float la[8];
#pragma unroll
        for (unsigned c = 0; c < 8u; ++c) la[c] = lo[held(t0 + 2u * c, rows) * stride + k];
        zinc_res_sched_fence();
        // Lanes load float4s 2 l, or 2 l + 1, at once: each kind lies together. t0 says whether the token is odd.
        const unsigned f = k >> 2, at = ((f >> 1) + 32u * (f & 1u)) * 4u + ((k & 3u) ^ t0);
#pragma unroll
        for (unsigned c = 0; c < 8u; ++c) {
            const float z = la[c] * 0.25f;
            ((float*)act[t0 + 2u * c])[at] = z / (1.0f + expf(-z));
        }
    }
    shared_barrier();
#pragma nounroll
    for (unsigned g = 0; g < 2u; ++g) {
        float sum = 0.0f;
#pragma nounroll
        for (unsigned s = 0; s < 4u; ++s) {
            float dots[4 * kHalf]; // of the four outputs, eight tokens each
            clear(dots);
#pragma unroll
            for (unsigned i = 0; i < 2u; ++i) { // four values
                float4 v[kHalf];
#pragma unroll
                for (unsigned t = 0; t < (unsigned)kHalf; ++t) v[t] = act[g * (unsigned)kHalf + t][lane + 32u * i];
                zinc_res_sched_fence();
#pragma unroll
                for (int o = 0; o < 4; o += 2) {
                    float w4[2][4];
#pragma unroll
                    for (unsigned r = 0; r < 2u; ++r) {
                        if constexpr (BF16) {
                            const unsigned n = 16u * r + 4u * s + 2u * i, u0 = pinned(words[o >> 1][n]), u1 = pinned(words[o >> 1][n + 1u]);
                            w4[r][0] = bf16_lo(u0); w4[r][1] = bf16_hi(u0); w4[r][2] = bf16_lo(u1); w4[r][3] = bf16_hi(u1);
                        } else {
                            const unsigned u = pinned(words[0][8u * ((unsigned)o + r) + 2u * s + i]);
                            w4[r][0] = int8(u, 0u); w4[r][1] = int8(u, 1u); w4[r][2] = int8(u, 2u); w4[r][3] = (float)((int)u >> 24);
                        }
                    }
#pragma unroll
                    for (int t = 0; t < kHalf; t += 2) {
                        const float4 a = v[t], b = v[t + 1];
                        float p[4];
                        const auto each = [&](auto put) {
#pragma unroll
                            for (int c = 0; c < 4; ++c) put(dots[(o + c / 2) * kHalf + t + c % 2], p[c]);
                            __builtin_amdgcn_sched_barrier(0);
                        };
                        if constexpr (BF16) {
                            begin(p, w4[0][1], w4[1][1], a.y, b.x);
                            go_on(p, w4[0][0], w4[1][0], a.x, b.y);
                            each([](float& dot, float v) { dot = dot + v; });
                            begin(p, w4[0][3], w4[1][3], a.w, b.z);
                            go_on(p, w4[0][2], w4[1][2], a.z, b.w);
                            each([](float& dot, float v) { dot = dot + v; });
                        } else {
                            each([](float& dot, float& v) { v = dot; });
                            go_on(p, w4[0][0], w4[1][0], a.x, b.y);
                            go_on(p, w4[0][1], w4[1][1], a.y, b.x);
                            go_on(p, w4[0][2], w4[1][2], a.z, b.w);
                            go_on(p, w4[0][3], w4[1][3], a.w, b.z);
                            each([](float& dot, float v) { dot = v; });
                        }
                    }
                }
                settle(dots);
            }
            if constexpr (!BF16) {
#pragma unroll
                for (unsigned o = 0; o < 4u; ++o) {
                    const unsigned h = scale[2u * s + (o >> 1)];
                    const float d = zinc_half_to_float((unsigned short)((o & 1u) == 0u ? h & 0xffffu : h >> 16));
#pragma unroll
                    for (unsigned t = 0; t < (unsigned)kHalf; ++t) dots[o * (unsigned)kHalf + t] = __fmul_rn(dots[o * (unsigned)kHalf + t], d);
                }
            }
            zinc_warp_sums<4 * kHalf>(dots, lane); // lane l has output l / 8 and token l % 8
            sum = __fmaf_rn(__uint_as_float(xv[4u * g + s]), 1.0f / (1.0f + expf(-dots[0])), sum);
            asm volatile("" : "+v"(sum));
        }
        const unsigned t = g * (unsigned)kHalf + (lane & 7u);
        if (t >= rows) continue;
        const unsigned to = t * 2048u + i0 + (lane >> 3);
        mixed[to] = sum * 0.25f;
        acc[to] = 0.0f;
    }
}

template<bool Q8>
__device__ __forceinline__ void mixer(float* res, const float* hid, float* lo, const float* wn, float* xn, const unsigned char* wd,
                                      const unsigned char* wu, float* mixed, float* acc, unsigned* chain, float* parts, const MixerPush& px) {
    typedef Groups<Q8> G;
    const Qwen4NormDownUpPush& pc = px.p;
    __shared__ __align__(16) union { unsigned word; float norm[2][32]; float4 act[kRows][64]; HalfStage xs; } mem;
    const unsigned second = pc.signal >> 1 & 1u, rows = pc.signal >> 8 & 255u, me = threadIdx.x, wid = me >> 5;
    const unsigned role = role_of(mem.word, chain + 8u + second, chain + kMixerSeen + 256u * second, pc.norm_target, (pc.signal >> 16 & 1u) != 0u);
    if (role >= kDowns) {
        up_mix<!Q8>(mem.act, wu, lo, xn, mixed, acc, chain, pc.u.stride, role - kDowns, pc.done_target, rows);
        zinc_chain_signal(chain);
        return;
    }
    const unsigned M = pc.d.M, group = role / G::kBlocks, kind = role % G::kBlocks;
    typename G::Weights w;
    const auto load = [&](unsigned row) {
        const unsigned char* at = wd + (size_t)row * G::kBytes;
        if constexpr (Q8) w.load(at, G::kBytes, [&](unsigned i) { return 64u * i + 32u * kind + (me & 31u); });
        else w.load(at, kind);
    };
    // Two streams of a token, 256 threads each.
    const unsigned t = role >> 1, s = (2u * role + (me >> 8)) & 3u, k = me & 255u, at = held(t, rows) * 8192u + s * 2048u + k;
    wide::Norm n;
    n.weights(wn + s * 2048u + k);
    if (group < G::kCount) load(group * G::kRowsEach + wid * G::kWave);
    zinc_chain_wait(chain, px.streams_target);
    n.stream(res + at);
    prefetch_code<12>();
    zinc_chain_wait(chain + 1, pc.ticket_base);
    const float inject = lo[held(t, rows) * pc.c.stride + 256u + s];
    zinc_chain_wait(chain, px.x_target);
    if (t < rows) n.run(mem.norm[me >> 8], wid & 7u, res + at, hid + t * 2048u + k, xn + at, inject, pc.c.eps);
    zinc_chain_signal(chain);
    if (group >= G::kCount) return;
    zinc_chain_wait(chain, pc.norm_target);
    unsigned* const counts = (unsigned*)parts + kMixerCounts + (Q8 ? 16u : 0u);
    unsigned width = 256u, row0 = group * G::kRowsEach, count = G::kRowsEach;
#pragma nounroll
    for (bool inject = false;; inject = true) {
        const float* const out = parts + (inject ? kInjects : kPartsHead);
        down_part(mem.xs, w, xn, (float*)out, width, row0, kind, rows, inject ? 4u / G::kWave : 16u);
        if (last_of<G::kBlocks>(mem.word, counts + (inject ? 15u : group))) {
            add_up<Q8>(out, lo, width, row0, count, M, inject ? 256u : 0u, inject, rows);
            zinc_chain_signal(inject ? chain + 1 : chain);
        }
        if (inject || group != 0u) return;
        __syncthreads();
        load(M > 256u ? 256u + wid * G::kWave % 4u : 0u);
        width = 4u; row0 = 0u; count = 4u;
    }
}

// Kernels, and the waves a SIMD that each leaves registers for.
#define ZINC_QWEN4_MANY(NAME, BLOCK, W) extern "C" __global__ __launch_bounds__(BLOCK) __attribute__((amdgpu_waves_per_eu(W))) void NAME
ZINC_QWEN4_MANY(qwen4_rows16_router, 256, 8)(const unsigned short* w, const float* x, float* logits, unsigned* out, unsigned* counter,
    unsigned* group, unsigned* chain, RouterTopkWaitPush pc) { router<2>(w, x, logits, out, counter, group, chain, pc.target, pc.r.group_t); }
ZINC_QWEN4_MANY(qwen4_rows16_gate_up, 256, 9)(const unsigned* a_gate, const unsigned* a_up, const float* x, float* act, const unsigned* group,
    const unsigned char* sh_gate, const unsigned char* sh_up, const float* sh_gi, float* gate_scalar, ExpertsGroupPush pc) {
    gate_up(a_gate, a_up, x, act, group, sh_gate, sh_up, sh_gi, gate_scalar, pc); }
ZINC_QWEN4_MANY(qwen4_rows16_gate_up_wait, 256, 9)(const unsigned* a_gate, const unsigned* a_up, const float* x, float* act, const unsigned* group,
    const unsigned char* sh_gate, const unsigned char* sh_up, const float* sh_gi, float* gate_scalar, const unsigned* plan, unsigned* chain, ExpertsGroupWaitPush pc) {
    gate_up<true>(a_gate, a_up, x, act, group, sh_gate, sh_up, sh_gi, gate_scalar, pc.p, plan + plan_arrived, chain, pc.x_target, pc.table_target, pc.copiers);
    if (blockIdx.x < ((pc.p.sh_rows >> 3) + 1u) * ((pc.p.T + 7u) >> 3)) zinc_chain_wait(chain, pc.table_target); // the router and the plan count first
    zinc_chain_signal(chain); }
ZINC_QWEN4_MANY(qwen4_rows16_down, 512, 8)(const unsigned* a_down, const float* act, float* y, const unsigned* routing,
    const unsigned char* sh_down, const float* gate_scalar, const unsigned* group, unsigned* chain, ExpertsGroupPush pc) {
    experts_down<2>(a_down, act, y, routing, sh_down, gate_scalar, group, chain, pc); }
ZINC_QWEN4_MANY(qwen4_rows16_down_wait, 512, 8)(const unsigned* a_down, const float* act, float* y, const unsigned* routing,
    const unsigned char* sh_down, const float* gate_scalar, const unsigned* group, unsigned* chain, const unsigned* plan, DownWaitPush pc) {
    experts_down<2, true>(a_down, act, y, routing, sh_down, gate_scalar, group, chain, pc.p, plan, pc.target, pc.copiers); }
ZINC_QWEN4_MANY(qwen4_rows16_in, 512, 8)(const unsigned char* w0, const unsigned char* w1, const unsigned char* w2, const unsigned char* w3,
    const float* x, float* y0, float* y1, float* y2, float* y3, unsigned* chain, float* parts, DmmvMultiPPush pc) {
    projections(w0, w1, w2, w3, x, y0, y1, y2, y3, chain, parts, pc); }
struct OutAheadPush { DmmvChainPush p; unsigned pages_a, pages; };
ZINC_QWEN4_MANY(qwen4_rows16_out, 1024, 8)(const unsigned char* a, const float* x, float* y, unsigned* chain, const char* ahead_a, const char* ahead_b, OutAheadPush pc) {
    out_projection(a, x, y, chain, pc.p.p, pc.p.target, pc.p.flags >> 8, {ahead_a, ahead_b, pc.pages_a, pc.pages}); }
#define ZINC_QWEN4_MANY_MIXER(NAME, Q8) ZINC_QWEN4_MANY(NAME, 512, 8)(float* res, const float* hid, float* lo, const float* wn, float* xn, const unsigned char* wd, \
    const unsigned char* wu, float* mixed, float* acc, unsigned* chain, float* parts, MixerPush pc) { mixer<Q8>(res, hid, lo, wn, xn, wd, wu, mixed, acc, chain, parts, pc); }
ZINC_QWEN4_MANY_MIXER(qwen4_rows16_mixer_q8, true)
ZINC_QWEN4_MANY_MIXER(qwen4_rows16_mixer_bf16, false)
#undef ZINC_QWEN4_MANY_MIXER

} // namespace many
} // namespace qwen4_rows
#endif
