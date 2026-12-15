// ZINC CUDA kernels — ports of the Vulkan compute shaders. NVRTC-compiled at
// runtime for the running device's arch. Authored to the ZINC dispatch ABI:
// bound buffers come first (device pointers), then one by-value push struct.
//
// This is the start of the CUDA kernel library that forward_cuda.zig will
// orchestrate. Kernels here are correctness-first ports (clean parallelization);
// the fused/tiled perf variants come later (M3). Each kernel is validated
// numerically against an independent CPU reference (see src/cuda/kernels_test.c).

// Tensor-core (wmma) support for the fp16 prefill GEMMs (Effort 24 cycle 11).
// NVRTC resolves <mma.h> (and its cuda_fp16.h) from the toolkit include path
// passed in cuda_shim.c. Pulls in `half` / `__float2half`. Only used by the
// gemm_*_tc kernels below; the rest of the library is unaffected.
#if defined(ZINC_INTEL)
#include "zinc_intel_hip.h"
#elif defined(ZINC_ROCM)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocwmma/rocwmma.hpp>
namespace wmma = rocwmma;

// RDNA4 executes HIP kernels as wave32, matching the CUDA kernels' warp-level
// algorithms. HIP's *_sync masks are 64-bit on AMD, so use the maskless wave32
// forms and retain the CUDA call sites unchanged.
#define __shfl_down_sync(mask, value, offset) __shfl_down(value, offset)
#define __shfl_sync(mask, value, lane) __shfl(value, lane)
#define __shfl_xor_sync(mask, value, lane_mask) __shfl_xor(value, lane_mask)

// HIP does not expose CUDA's __dp4a spelling. RDNA4 provides the equivalent
// signed packed 4xint8 dot product through the sudot4 builtin.
__device__ __forceinline__ int zinc_hip_dp4a(int a, int b, int c) {
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}
#define __dp4a(a, b, c) zinc_hip_dp4a((a), (b), (c))
#else
#include <mma.h>
using namespace nvcuda;
#endif

// Dynamic shared memory. CUDA and HIP declare it as `extern __shared__`;
// SPIR-V has no such variable, so zinc_intel_hip.h turns it into a trailing
// local-memory kernel parameter. These defaults leave the CUDA and HIP
// kernels exactly as they were.
#ifndef ZINC_DYN_SMEM_PARAM
#define ZINC_DYN_SMEM_PARAM
#define ZINC_DYN_SMEM(T, name) extern __shared__ T name[]
#define ZINC_DYN_SMEM_HPARAM
#define ZINC_DYN_SMEM_HARG
#endif

// ---- shared device helpers --------------------------------------------------

// IEEE half -> float, no <cuda_fp16.h> dependency (keeps NVRTC self-contained).
__device__ __forceinline__ float zinc_half_to_float(unsigned short h) {
#ifdef ZINC_ROCM
    // HIP exposes a native bit-cast plus hardware half conversion. The portable
    // fallback below expands to a sizeable integer normalization sequence, which
    // is especially costly in the decode matvecs where every lane converts scale
    // metadata for every superblock.
    return __half2float(__ushort_as_half(h));
#else
    unsigned sign = (unsigned)(h >> 15) & 1u;
    unsigned exp = (unsigned)(h >> 10) & 0x1Fu;
    unsigned mant = (unsigned)h & 0x3FFu;
    unsigned f;
    if (exp == 0u) {
        if (mant == 0u) {
            f = sign << 31;
        } else {
            // subnormal: normalize
            int e = 1;
            while ((mant & 0x400u) == 0u) { mant <<= 1; e--; }
            mant &= 0x3FFu;
            f = (sign << 31) | ((unsigned)(127 - 15 + e) << 23) | (mant << 13);
        }
    } else if (exp == 0x1Fu) {
        f = (sign << 31) | (0xFFu << 23) | (mant << 13);
    } else {
        f = (sign << 31) | ((exp - 15u + 127u) << 23) | (mant << 13);
    }
    return __int_as_float((int)f);
#endif
}

__device__ __forceinline__ float zinc_float4_dot(float4 a, float4 b) {
    return (a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w);
}

// Float -> IEEE half bit pattern (no cuda_fp16.h dependency).
__device__ __forceinline__ unsigned short zinc_float_to_half(float x) {
#ifdef ZINC_ROCM
    return __half_as_ushort(__float2half_rn(x));
#else
    unsigned ux = __float_as_int(x);
    unsigned sign = (ux >> 16) & 0x8000u;
    unsigned abs = ux & 0x7FFFFFFFu;
    // Exponent + mantissa extraction
    unsigned exp = (abs >> 23) & 0xFFu;
    unsigned mant = abs & 0x7FFFFFu;
    if (exp >= 142u) {
        // Overflow or inf/nan → inf (or nan if mant!=0)
        return (unsigned short)(sign | 0x7C00u | (mant ? 0x200u : 0u));
    } else if (exp >= 113u) {
        // Normal range: exp bias 127→15
        unsigned new_exp = exp - 112u;
        unsigned h = sign | (new_exp << 10) | (mant >> 13);
        // Round-to-nearest-even
        unsigned lsb = (mant >> 12) & 1u;
        unsigned rem = mant & 0xFFFu;
        if (rem > 0x800u || (rem == 0x800u && lsb)) {
            h++;
            // Handle mantissa overflow into exponent
        }
        return (unsigned short)h;
    } else if (exp >= 103u) {
        // Subnormal: shift mantissa with implicit 1
        unsigned shift = 113u - exp;
        unsigned mant_full = (mant | 0x800000u) >> shift;
        unsigned h = sign | (mant_full >> 13);
        // Round-to-nearest-even
        unsigned lsb = (mant_full >> 12) & 1u;
        unsigned rem = mant_full & 0xFFFu;
        if (rem > 0x800u || (rem == 0x800u && lsb)) h++;
        return (unsigned short)h;
    } else {
        // Underflow → zero
        return (unsigned short)sign;
    }
#endif
}

// GGML Q4_K 6-bit scale/min unpack (j in 0..7), canonical the reference implementation form.
__device__ __forceinline__ void zinc_q4k_scale_min(int j, const unsigned char* q,
                                                    unsigned char* d, unsigned char* m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// v from lane (lane ^ O) of the warp. On RDNA (gfx10..12, wave32) this is
// DPP row_xmask for O < 16 and v_permlanex16 for O = 16, both in the VALU;
// HIP's __shfl_xor is a ds_bpermute through the LDS crossbar. The value is
// the same, so a reduction built on it adds the same operands in the same
// tree. All 32 lanes must be active, as __shfl_xor_sync's full mask requires.
// Built with -DZINC_DPP_CHECK (tools/validate_rocm_warp_dpp.c runs every DPP
// site that way), a lane exchange with any lane of the warp inactive traps
// instead of reading a wrong value. Off by default: no code is emitted.
#if defined(ZINC_ROCM) && defined(ZINC_DPP_CHECK)
#define ZINC_REQUIRE_FULL_WARP() do { if (__builtin_amdgcn_read_exec_lo() != 0xffffffffu) __builtin_trap(); } while (0)
#else
#define ZINC_REQUIRE_FULL_WARP() ((void)0)
#endif
#if defined(ZINC_ROCM) && (defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__))
#define ZINC_LANE_DPP 1
// o is 1, 2, 4, 8 or 16, a constant once the caller's loop unrolls, so the
// switch folds to one DPP move. row_xmask:o reads lane ^ o within each
// 16-lane row (o < 16). v_permlanex16 is the cross-row permute (v_permlane16
// is the within-row one): each lane reads the other row, at the position its
// select nibble names, so the identity selects 0x76543210 / 0xfedcba98 give
// lane x the value of lane x ^ 16.
__device__ __forceinline__ int zinc_dpp_xor(int x, int o) {
    ZINC_REQUIRE_FULL_WARP();
    switch (o) {
    case 1: return __builtin_amdgcn_update_dpp(x, x, 0x161, 0xF, 0xF, false); // row_xmask:1
    case 2: return __builtin_amdgcn_update_dpp(x, x, 0x162, 0xF, 0xF, false);
    case 4: return __builtin_amdgcn_update_dpp(x, x, 0x164, 0xF, 0xF, false);
    case 8: return __builtin_amdgcn_update_dpp(x, x, 0x168, 0xF, 0xF, false);
    case 16: return __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false);
    default: return __shfl_xor(x, o);
    }
}
#endif
// __shfl_xor_sync(0xffffffffu, v, o) for 4- and 8-byte values, through DPP
// on RDNA. Same value, so callers keep their arithmetic exactly, provided all
// 32 lanes are active: a DPP move from an inactive lane yields the reader's
// own value, where ds_bpermute differs. That is why this is called at chosen
// whole-warp sites rather than by redefining __shfl_xor_sync for every
// kernel, some of which may run partial warps: zinc_warp_xor_sum
// (qwen4_qsa_score, zinc_warp_reduce_sum_full), the router's
// zinc_softmax_top8_wave (warp 0 of moe_router_topk) and
// zinc_attention_split (whole 256-thread blocks), each covered by
// tools/validate_rocm_warp_dpp.c. CUDA compiles __shfl_xor_sync, unchanged.
template <typename T> __device__ __forceinline__ T zinc_shfl_xor(T v, int o) {
#ifdef ZINC_LANE_DPP
    if constexpr (sizeof(T) == 8) {
        const unsigned long long u = __builtin_bit_cast(unsigned long long, v);
        const unsigned lo = (unsigned)zinc_dpp_xor((int)(unsigned)u, o), hi = (unsigned)zinc_dpp_xor((int)(unsigned)(u >> 32), o);
        return __builtin_bit_cast(T, ((unsigned long long)hi << 32) | lo);
    } else {
        static_assert(sizeof(T) == 4, "zinc_shfl_xor takes 4- or 8-byte values");
        return __builtin_bit_cast(T, zinc_dpp_xor(__builtin_bit_cast(int, v), o));
    }
#else
    return __shfl_xor_sync(0xffffffffu, v, o);
#endif
}
template <int O> __device__ __forceinline__ float zinc_lane_xor(float v) { return zinc_shfl_xor(v, O); }
// __shfl_sync(0xffffffffu, v, src) when src is the same in every lane: one
// v_readlane on AMD instead of a ds_bpermute. The source lane must be active.
// (QSA selection's histogram leader measured 2-3% slower this way, so it
// keeps __shfl_sync.)
template <typename T> __device__ __forceinline__ T zinc_shfl_uniform(T v, unsigned src) {
#ifdef ZINC_ROCM
    static_assert(sizeof(T) == 4, "zinc_shfl_uniform takes 4-byte values");
    ZINC_REQUIRE_FULL_WARP();
    return __builtin_bit_cast(T, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), (int)src));
#else
    return __shfl_sync(0xffffffffu, v, src);
#endif
}

// The xor butterfly sum: every lane ends with the warp's total.
__device__ __forceinline__ float zinc_warp_xor_sum(float v) {
    v += zinc_lane_xor<16>(v);
    v += zinc_lane_xor<8>(v);
    v += zinc_lane_xor<4>(v);
    v += zinc_lane_xor<2>(v);
    v += zinc_lane_xor<1>(v);
    return v;
}

__device__ __forceinline__ float zinc_warp_reduce_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

// zinc_warp_reduce_sum for call sites where all 32 lanes of the warp are
// active and converged: the block is a multiple of 32 threads, no lane has
// returned early, and the call is not inside a branch that splits the warp.
// On RDNA it is the DPP xor butterfly (zinc_warp_xor_sum), which there
// would read an inactive partner as the lane's own value, so it is called
// only at sites checked to meet this (tools/validate_rocm_warp_dpp.c covers
// each against main). Use lane 0's result only, as with
// zinc_warp_reduce_sum: lane 0 adds the same operands in the same order on
// both paths, so it is bit-identical; the other lanes hold the total on RDNA
// and partial sums elsewhere. CUDA and pre-RDNA ROCm compile the same
// shfl_down tree as zinc_warp_reduce_sum, unchanged.
__device__ __forceinline__ float zinc_warp_reduce_sum_full(float v) {
#ifdef ZINC_LANE_DPP
    return zinc_warp_xor_sum(v);
#else
    return zinc_warp_reduce_sum(v);
#endif
}

// Warp reduce with broadcast — result valid in ALL lanes (no __syncthreads)
__device__ __forceinline__ float zinc_warp_reduce_sum_all(float v) {
    v = zinc_warp_reduce_sum(v);
    return __shfl_sync(0xffffffffu, v, 0);
}

// Block reduce — valid result in thread 0. blockDim must be a multiple of 32.
__device__ __forceinline__ float zinc_block_reduce_sum(float v) {
    __shared__ float sh[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = zinc_warp_reduce_sum(v);
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    int nwarps = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < nwarps) ? sh[lane] : 0.0f;
    if (wid == 0) v = zinc_warp_reduce_sum(v);
    return v;
}

// zinc_block_reduce_sum through zinc_warp_reduce_sum_full: the whole block
// must call it (no early return by some threads) with blockDim a multiple
// of 32. Valid result in thread 0, bit-identical to zinc_block_reduce_sum.
__device__ __forceinline__ float zinc_block_reduce_sum_full(float v) {
    __shared__ float sh[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = zinc_warp_reduce_sum_full(v);
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    int nwarps = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < nwarps) ? sh[lane] : 0.0f;
    if (wid == 0) v = zinc_warp_reduce_sum_full(v);
    return v;
}

// zinc_warp_reduce_sum for C values per lane at once (a B-token matvec ends
// with up to 32 sums per thread). Each sum takes zinc_warp_reduce_sum's lane-0
// tree, lane l adding lane l + O's partial at O = 16, 8, 4, 2, 1: the xor
// steps add the same two partials (a lane with bit O set adds them as b + a,
// the same float), so every sum is bit-identical to it. While C is even, a
// step keeps the low half of the values in lanes without bit O and the high
// half in lanes with it, so it exchanges C/2 values instead of C; an odd
// count exchanges them all. 32 values take 31 exchanges instead of 160.
// Afterwards a lane holds zinc_warp_sums_left<C>() of the sums, from index
// zinc_warp_sums_base<C>(lane); lanes that differ only in
// zinc_warp_sums_copies<C>() bits hold the same ones. All 32 lanes of the
// warp must be active (whole warps, outside divergent branches).
template<int C, unsigned O = 16u>
__device__ __forceinline__ void zinc_warp_sums(float* v, unsigned lane) {
    if constexpr (O != 0u) {
        if constexpr (C % 2 == 0) {
            constexpr int H = C / 2;
            const bool hi = (lane & O) != 0u;
            #pragma unroll
            for (int k = 0; k < H; k++) {
                const float send = hi ? v[k] : v[H + k];
                const float keep = hi ? v[H + k] : v[k];
                v[k] = keep + zinc_shfl_xor(send, (int)O);
            }
            zinc_warp_sums<H, O / 2u>(v, lane);
        } else {
            #pragma unroll
            for (int k = 0; k < C; k++) v[k] += zinc_shfl_xor(v[k], (int)O);
            zinc_warp_sums<C, O / 2u>(v, lane);
        }
    }
}
template<int C, unsigned O = 16u> __device__ __forceinline__ constexpr int zinc_warp_sums_left() {
    if constexpr (O == 0u) return C;
    else if constexpr (C % 2 == 0) return zinc_warp_sums_left<C / 2, O / 2u>();
    else return zinc_warp_sums_left<C, O / 2u>();
}
template<int C, unsigned O = 16u> __device__ __forceinline__ unsigned zinc_warp_sums_base(unsigned lane) {
    if constexpr (O == 0u) return 0u;
    else if constexpr (C % 2 == 0) return ((lane & O) != 0u ? (unsigned)(C / 2) : 0u) + zinc_warp_sums_base<C / 2, O / 2u>(lane);
    else return zinc_warp_sums_base<C, O / 2u>(lane);
}
template<int C, unsigned O = 16u> __device__ __forceinline__ constexpr unsigned zinc_warp_sums_copies() {
    if constexpr (O == 0u) return 0u;
    else if constexpr (C % 2 == 0) return zinc_warp_sums_copies<C / 2, O / 2u>();
    else return O | zinc_warp_sums_copies<C, O / 2u>();
}
// zinc_warp_sums, then out[i] = sum i, each written once.
template<int C>
__device__ __forceinline__ void zinc_warp_sums_store(float* v, float* out, unsigned lane) {
    zinc_warp_sums<C>(v, lane);
    if ((lane & zinc_warp_sums_copies<C>()) == 0u) {
        const unsigned base = zinc_warp_sums_base<C>(lane);
        #pragma unroll
        for (int f = 0; f < zinc_warp_sums_left<C>(); f++) out[base + (unsigned)f] = v[f];
    }
}
// zinc_block_reduce_sum for C values per thread behind one barrier instead
// of C: per value the same wave sums and wave 0's sum of them padded with
// zeros, so each result is bit-identical to it. Calls put(i, sum) once for
// each i < C, from wave 0. The whole block calls it, blockDim a multiple of
// 32; sh holds 32 rows of C floats.
template<int C, typename Put>
__device__ __forceinline__ void zinc_block_sums(float* v, float (*sh)[C], Put put) {
    const unsigned lane = threadIdx.x & 31u, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    zinc_warp_sums_store<C>(v, sh[wid], lane);
    __syncthreads();
    if (wid != 0u) return;
    #pragma unroll
    for (int i = 0; i < C; i++) v[i] = lane < nw ? sh[lane][i] : 0.0f;
    zinc_warp_sums<C>(v, lane);
    if ((lane & zinc_warp_sums_copies<C>()) != 0u) return;
    const unsigned base = zinc_warp_sums_base<C>(lane);
    #pragma unroll
    for (int f = 0; f < zinc_warp_sums_left<C>(); f++) put(base + (unsigned)f, v[f]);
}
// The B-token kernels' _tr entry points reduce B sums per row padded to
// zinc_btok_pad<B>() (zero sums, never stored): a power of two halves at
// every step.
template<int B> __device__ __forceinline__ constexpr int zinc_btok_pad() { return B <= 1 ? 1 : B <= 2 ? 2 : B <= 4 ? 4 : B <= 8 ? 8 : B <= 16 ? 16 : 32; }

// Reduce two independent values with one shared-memory rendezvous. Results are
// valid in thread 0, matching zinc_block_reduce_sum's contract. The per-value
// shuffle/add order is unchanged; only the redundant block barrier is removed.
__device__ __forceinline__ void zinc_block_reduce_sum_pair(float& a, float& b) {
    __shared__ float sha[32];
    __shared__ float shb[32];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    a = zinc_warp_reduce_sum(a);
    b = zinc_warp_reduce_sum(b);
    if (lane == 0) {
        sha[wid] = a;
        shb[wid] = b;
    }
    __syncthreads();
    const int nwarps = (blockDim.x + 31) >> 5;
    a = (threadIdx.x < nwarps) ? sha[lane] : 0.0f;
    b = (threadIdx.x < nwarps) ? shb[lane] : 0.0f;
    if (wid == 0) {
        a = zinc_warp_reduce_sum(a);
        b = zinc_warp_reduce_sum(b);
    }
}

// Reduce all token accumulators with one block rendezvous. Every accumulator
// keeps zinc_block_reduce_sum's warp/shuffle tree; only duplicate barriers are
// removed. The pair form covers twin projections such as gate/up and alpha/beta.
template <unsigned N>
__device__ __forceinline__ void zinc_block_reduce_sum_many(float (&v)[N]) {
    __shared__ float sh[N][32];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    #pragma unroll
    for (unsigned i = 0u; i < N; ++i) v[i] = zinc_warp_reduce_sum(v[i]);
    if (lane == 0) {
        #pragma unroll
        for (unsigned i = 0u; i < N; ++i) sh[i][wid] = v[i];
    }
    __syncthreads();
    const int nwarps = (blockDim.x + 31) >> 5;
    #pragma unroll
    for (unsigned i = 0u; i < N; ++i) {
        v[i] = (threadIdx.x < nwarps) ? sh[i][lane] : 0.0f;
        if (wid == 0) v[i] = zinc_warp_reduce_sum(v[i]);
    }
}

template <unsigned N>
__device__ __forceinline__ void zinc_block_reduce_sum_many_pair(float (&a)[N], float (&b)[N]) {
    __shared__ float sha[N][32];
    __shared__ float shb[N][32];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    #pragma unroll
    for (unsigned i = 0u; i < N; ++i) {
        a[i] = zinc_warp_reduce_sum(a[i]);
        b[i] = zinc_warp_reduce_sum(b[i]);
    }
    if (lane == 0) {
        #pragma unroll
        for (unsigned i = 0u; i < N; ++i) {
            sha[i][wid] = a[i];
            shb[i][wid] = b[i];
        }
    }
    __syncthreads();
    const int nwarps = (blockDim.x + 31) >> 5;
    #pragma unroll
    for (unsigned i = 0u; i < N; ++i) {
        a[i] = (threadIdx.x < nwarps) ? sha[i][lane] : 0.0f;
        b[i] = (threadIdx.x < nwarps) ? shb[i][lane] : 0.0f;
        if (wid == 0) {
            a[i] = zinc_warp_reduce_sum(a[i]);
            b[i] = zinc_warp_reduce_sum(b[i]);
        }
    }
}

__device__ __forceinline__ float zinc_warp_reduce_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float zinc_block_reduce_max(float v) {
    __shared__ float shm[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = zinc_warp_reduce_max(v);
    if (lane == 0) shm[wid] = v;
    __syncthreads();
    int nwarps = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < nwarps) ? shm[lane] : -3.4e38f;
    if (wid == 0) v = zinc_warp_reduce_max(v);
    return v;
}

// Block sum reduction with result broadcast to ALL threads (blockDim mult of 32).
__device__ __forceinline__ float zinc_block_reduce_sum_all(float v) {
    __shared__ float shs[32];
    __shared__ float bc;
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = zinc_warp_reduce_sum(v);
    if (lane == 0) shs[wid] = v;
    __syncthreads();
    int nwarps = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < nwarps) ? shs[lane] : 0.0f;
    if (wid == 0) v = zinc_warp_reduce_sum(v);
    if (threadIdx.x == 0) bc = v;
    __syncthreads();
    float r = bc;
    __syncthreads();
    return r;
}

// ---- rms_norm (port of rms_norm_mul.comp) -----------------------------------
// y = weight * (x / sqrt(mean(x^2) + eps)). One block per token.
struct RmsPush { unsigned N; float eps; };
struct RmsQ8Push { unsigned N; float eps; unsigned T; };

extern "C" __global__ void rms_norm(const float* x, const float* w, float* y, RmsPush pc) {
    unsigned token = blockIdx.x;
    const float* xt = x + (size_t)token * pc.N;
    float* yt = y + (size_t)token * pc.N;

    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x) {
        float v = xt[i];
        ss += v * v;
    }
    ss = zinc_block_reduce_sum(ss);

    __shared__ float rms_inv_sh;
    if (threadIdx.x == 0) rms_inv_sh = rsqrtf(ss / (float)pc.N + pc.eps);
    __syncthreads();
    float rinv = rms_inv_sh;

    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x) {
        yt[i] = w[i] * (xt[i] * rinv);
    }
}

// RMS norm + Q8_1 activation packing. The hot ROCm dense path used
// to write the normalized f32 row, then launch quantize_act_q8_0 to read it back
// and pack it. A wider RMS reduction feeds the same equation while each packed
// Q8 group keeps the quantizer's wave32 reduction order. Both views leave in
// one launch.
// Grid: one block per token (decode uses one; prefill launches all prompt rows).
extern "C" __global__ void rms_norm_quant_q8_0(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ y, unsigned char* __restrict__ out, RmsQ8Push pc)
{
    const unsigned token = blockIdx.x;
    const float* xt = x + (size_t)token * pc.N;
    float* yt = y + (size_t)token * pc.N;

    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x) {
        const float v = xt[i];
        ss += v * v;
    }
    ss = zinc_block_reduce_sum(ss);

    __shared__ float rms_inv_sh;
    if (threadIdx.x == 0u) rms_inv_sh = rsqrtf(ss / (float)pc.N + pc.eps);
    __syncthreads();
    const float rinv = rms_inv_sh;

    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned nwarps = blockDim.x >> 5;
    const unsigned groups = (pc.N + 31u) >> 5;
    for (unsigned c = warp; c < groups; c += nwarps) {
        const unsigned idx = c * 32u + lane;
        const float val = idx < pc.N ? w[idx] * (xt[idx] * rinv) : 0.0f;
        if (idx < pc.N) yt[idx] = val;

        float av = fabsf(val);
        float sv = val;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, o));
            sv += __shfl_xor_sync(0xffffffffu, sv, o);
        }
        const float d = av / 127.0f;
        const float scale = 127.0f / fmaxf(av, 1e-5f);
        const int q = max(-127, min(127, __float2int_rn(val * scale)));

#ifdef ZINC_ROCM
        // MMQ layout for T=1: four Q8_1 groups share one 144-byte tile.
        const unsigned h = c >> 2;
        const unsigned g = c & 3u;
        unsigned char* out_base = out + ((size_t)h * pc.T + token) * 144u;
        if (lane == 0u && idx < pc.N) {
            const unsigned short dh = zinc_float_to_half(d);
            const unsigned short sh = zinc_float_to_half(sv);
            out_base[g * 4u] = (unsigned char)(dh & 0xffu);
            out_base[g * 4u + 1u] = (unsigned char)(dh >> 8);
            out_base[g * 4u + 2u] = (unsigned char)(sh & 0xffu);
            out_base[g * 4u + 3u] = (unsigned char)(sh >> 8);
        }
        out_base[16u + g * 32u + lane] = (unsigned char)q;
#else
        unsigned char* out_base = out + (size_t)token * groups * 36u + (size_t)c * 36u;
        if (lane == 0u && idx < pc.N) {
            const unsigned short dh = zinc_float_to_half(d);
            const unsigned short sh = zinc_float_to_half(sv);
            out_base[0] = (unsigned char)(dh & 0xffu);
            out_base[1] = (unsigned char)(dh >> 8);
            out_base[2] = (unsigned char)(sh & 0xffu);
            out_base[3] = (unsigned char)(sh >> 8);
        }
        out_base[4u + lane] = (unsigned char)q;
#endif
    }
}

// ---- rms_norm_residual ------------------------------------------------------
// Fused gemma post-norm + residual add: hidden[i] += w[i] * (x[i] / rms(x)).
// Collapses the (rms_norm -> scale_accumulate) pair used after attention and
// the FFN in the gemma decode path (the residual scale is always 1.0 there)
// into one launch, also dropping a full n_embd write+read round-trip of the
// normalized vector. `hidden` is the read-write residual accumulator. One
// block per token (decode: token=1).
extern "C" __global__ void rms_norm_residual(const float* x, const float* w, float* hidden, RmsPush pc) {
    unsigned token = blockIdx.x;
    const float* xt = x + (size_t)token * pc.N;
    float* ht = hidden + (size_t)token * pc.N;

    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x) {
        float v = xt[i];
        ss += v * v;
    }
    ss = zinc_block_reduce_sum(ss);

    __shared__ float rms_inv_sh;
    if (threadIdx.x == 0) rms_inv_sh = rsqrtf(ss / (float)pc.N + pc.eps);
    __syncthreads();
    float rinv = rms_inv_sh;

    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x) {
        ht[i] += w[i] * (xt[i] * rinv);
    }
}

// Muse decode chains each post-norm residual directly into the following
// pre-norm + Q8 pack. Both operations own the same one-token residual row, so a
// block barrier is sufficient between them and removes a launch plus a complete
// hidden-row reload at every attention/FFN boundary.
struct RmsResidualQ8Push { unsigned N; float post_eps; float pre_eps; unsigned T; };
extern "C" __global__ void rms_norm_residual_norm_quant_q8_0(
    const float* __restrict__ x, const float* __restrict__ w_post,
    float* __restrict__ hidden, const float* __restrict__ w_pre,
    float* __restrict__ pre_out, unsigned char* __restrict__ out,
    RmsResidualQ8Push pc)
{
    const unsigned token = blockIdx.x;
    const float* xt = x + (size_t)token * pc.N;
    float* ht = hidden + (size_t)token * pc.N;
    float* pt = pre_out + (size_t)token * pc.N;

    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x) {
        const float value = xt[i];
        ss += value * value;
    }
    ss = zinc_block_reduce_sum(ss);
    __shared__ float post_inv, pre_inv;
    if (threadIdx.x == 0u) post_inv = rsqrtf(ss / (float)pc.N + pc.post_eps);
    __syncthreads();
    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x)
        ht[i] += w_post[i] * (xt[i] * post_inv);
    __syncthreads();

    float ss2 = 0.0f;
    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x) {
        const float value = ht[i];
        ss2 += value * value;
    }
    ss2 = zinc_block_reduce_sum(ss2);
    if (threadIdx.x == 0u) pre_inv = rsqrtf(ss2 / (float)pc.N + pc.pre_eps);
    __syncthreads();

    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned nwarps = blockDim.x >> 5;
    const unsigned groups = (pc.N + 31u) >> 5;
    for (unsigned c = warp; c < groups; c += nwarps) {
        const unsigned idx = c * 32u + lane;
        const float value = idx < pc.N ? w_pre[idx] * (ht[idx] * pre_inv) : 0.0f;
        if (idx < pc.N) pt[idx] = value;
        float av = fabsf(value);
        float sv = value;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, offset));
            sv += __shfl_xor_sync(0xffffffffu, sv, offset);
        }
        const float d = av / 127.0f;
        const float scale = 127.0f / fmaxf(av, 1e-5f);
        const int q = max(-127, min(127, __float2int_rn(value * scale)));
#ifdef ZINC_ROCM
        const unsigned h = c >> 2;
        const unsigned g = c & 3u;
        unsigned char* out_base = out + ((size_t)h * pc.T + token) * 144u;
        if (lane == 0u && idx < pc.N) {
            const unsigned short dh = zinc_float_to_half(d);
            const unsigned short sh = zinc_float_to_half(sv);
            out_base[g * 4u] = (unsigned char)(dh & 0xffu);
            out_base[g * 4u + 1u] = (unsigned char)(dh >> 8);
            out_base[g * 4u + 2u] = (unsigned char)(sh & 0xffu);
            out_base[g * 4u + 3u] = (unsigned char)(sh >> 8);
        }
        out_base[16u + g * 32u + lane] = (unsigned char)q;
#else
        unsigned char* out_base = out + (size_t)token * groups * 36u + (size_t)c * 36u;
        if (lane == 0u && idx < pc.N) {
            const unsigned short dh = zinc_float_to_half(d);
            const unsigned short sh = zinc_float_to_half(sv);
            out_base[0] = (unsigned char)(dh & 0xffu);
            out_base[1] = (unsigned char)(dh >> 8);
            out_base[2] = (unsigned char)(sh & 0xffu);
            out_base[3] = (unsigned char)(sh >> 8);
        }
        out_base[4u + lane] = (unsigned char)q;
#endif
    }
}

// ---- rms_norm_residual_scale ------------------------------------------------
// rms_norm_residual that also applies the gemma per-layer output scale s[0] to
// the whole residual stream: hidden[i] = s[0] * (hidden[i] + w[i]*x[i]/rms(x)).
// Folds the standalone scalar_mul (blk.N.layer_output_scale.weight) into the
// post-ffn norm+residual on the dense gemma path, removing one tiny launch + one
// command submission per layer. Bit-identical to the two-kernel path: the
// residual add is the same FMA producing the same f32 value scalar_mul would
// have re-loaded, then a plain multiply by s[0].
extern "C" __global__ void rms_norm_residual_scale(const float* x, const float* w, float* hidden, const float* s, RmsPush pc) {
    unsigned token = blockIdx.x;
    const float* xt = x + (size_t)token * pc.N;
    float* ht = hidden + (size_t)token * pc.N;

    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x) {
        float v = xt[i];
        ss += v * v;
    }
    ss = zinc_block_reduce_sum(ss);

    __shared__ float rms_inv_sh;
    if (threadIdx.x == 0) rms_inv_sh = rsqrtf(ss / (float)pc.N + pc.eps);
    __syncthreads();
    float rinv = rms_inv_sh;
    float scale = s[0];

    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x) {
        ht[i] = (ht[i] + w[i] * (xt[i] * rinv)) * scale;
    }
}

// ---- rms_norm_residual_norm / rms_norm_residual_scale_norm ------------------
// Fuse a block's INPUT rms_norm into the PRECEDING block's output norm+residual.
// On the dense gemma path each layer runs four single-block n_embd reductions:
//   pre-attn rms_norm -> ... -> post-attn rms_norm_residual (writes hidden) ->
//   pre-ffn  rms_norm -> ... -> post-ffn  rms_norm_residual_scale (writes hidden)
// A post-norm-residual's `hidden` is exactly the input the very next pre-norm
// reads, and both are ONE-block (grid {1,1,1}) reductions over the same n_embd
// vector — so the next pre-norm can run in the SAME launch, right after the
// residual add (a __syncthreads makes the just-written `hidden` visible to the
// phase-2 reduction). This removes one tiny launch per norm boundary:
//   post-attn-residual + pre-ffn-norm  (within the layer)
//   post-ffn-residual  + pre-attn-norm (across the layer boundary, into the
//                                        NEXT layer's `attn_norm.weight`)
// = ~2 launches/layer on the dense gemma-31b decode path (~119/token over 60
// layers; only layer 0's pre-attn norm and the last layer's post-ffn stay
// standalone). BIT-IDENTICAL to the two-kernel path: phase 1 is the exact
// rms_norm_residual[_scale] arithmetic (same FMA, same reduction), phase 2 is
// the exact rms_norm arithmetic re-reading `hidden` from global — the same
// values the standalone pre-norm would have read. The intervening __syncthreads
// barriers also make reusing zinc_block_reduce_sum's shared scratch race-free.
extern "C" __global__ void rms_norm_residual_norm(
    const float* x, const float* w_post, float* hidden,
    const float* w_pre, float* pre_out, RmsPush pc) {
    unsigned token = blockIdx.x;
    const float* xt = x + (size_t)token * pc.N;
    float* ht = hidden + (size_t)token * pc.N;
    float* pt = pre_out + (size_t)token * pc.N;

    // phase 1: post-norm + residual (identical to rms_norm_residual)
    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x) {
        float v = xt[i];
        ss += v * v;
    }
    ss = zinc_block_reduce_sum(ss);
    __shared__ float rms_inv_sh;
    if (threadIdx.x == 0) rms_inv_sh = rsqrtf(ss / (float)pc.N + pc.eps);
    __syncthreads();
    float rinv = rms_inv_sh;
    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x) {
        ht[i] += w_post[i] * (xt[i] * rinv);
    }
    __syncthreads(); // hidden fully written + visible before phase-2 reduction

    // phase 2: pre-norm of the updated residual (identical to rms_norm)
    float ss2 = 0.0f;
    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x) {
        float v = ht[i];
        ss2 += v * v;
    }
    ss2 = zinc_block_reduce_sum(ss2);
    __shared__ float rms_inv_sh2;
    if (threadIdx.x == 0) rms_inv_sh2 = rsqrtf(ss2 / (float)pc.N + pc.eps);
    __syncthreads();
    float rinv2 = rms_inv_sh2;
    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x) {
        pt[i] = w_pre[i] * (ht[i] * rinv2);
    }
}

extern "C" __global__ void rms_norm_residual_scale_norm(
    const float* x, const float* w_post, float* hidden, const float* s,
    const float* w_pre, float* pre_out, RmsPush pc) {
    unsigned token = blockIdx.x;
    const float* xt = x + (size_t)token * pc.N;
    float* ht = hidden + (size_t)token * pc.N;
    float* pt = pre_out + (size_t)token * pc.N;

    // phase 1: post-norm + residual + per-layer output scale (== rms_norm_residual_scale)
    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x) {
        float v = xt[i];
        ss += v * v;
    }
    ss = zinc_block_reduce_sum(ss);
    __shared__ float rms_inv_sh;
    if (threadIdx.x == 0) rms_inv_sh = rsqrtf(ss / (float)pc.N + pc.eps);
    __syncthreads();
    float rinv = rms_inv_sh;
    float scale = s[0];
    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x) {
        ht[i] = (ht[i] + w_post[i] * (xt[i] * rinv)) * scale;
    }
    __syncthreads(); // hidden fully written + visible before phase-2 reduction

    // phase 2: pre-norm of the updated residual (identical to rms_norm)
    float ss2 = 0.0f;
    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x) {
        float v = ht[i];
        ss2 += v * v;
    }
    ss2 = zinc_block_reduce_sum(ss2);
    __shared__ float rms_inv_sh2;
    if (threadIdx.x == 0) rms_inv_sh2 = rsqrtf(ss2 / (float)pc.N + pc.eps);
    __syncthreads();
    float rinv2 = rms_inv_sh2;
    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x) {
        pt[i] = w_pre[i] * (ht[i] * rinv2);
    }
}

// ---- rms_norm_residual_triple (gemma MoE: post-attn norm+residual + 3 pre-norms) -
// The MoE analogue of rms_norm_residual_norm. On the gemma-26b MoE decode path the
// attention block ends with rms_norm_residual (post-attn norm + residual → hidden,
// one launch) and the MoE block then opens with rms_norm_triple (the 3 pre-norms off
// the just-updated hidden, another launch) across a command boundary. Both are
// single-block (grid {1,1,1}) n_embd reductions over the SAME hidden vector, so the
// triple can run in the SAME launch right after the residual add (a __syncthreads
// makes the just-written hidden visible to the phase-2 reduction). Removes one tiny
// launch + the hidden store/reload round-trip per MoE layer (~30 launches/token on
// gemma-26b). BIT-IDENTICAL to the two-kernel path: phase 1 is the exact
// rms_norm_residual arithmetic (same FMA + reduction), phase 2 is the exact
// rms_norm_triple arithmetic re-reading hidden from global — the same values the
// standalone triple would have read. The intervening __syncthreads also make reusing
// zinc_block_reduce_sum's shared scratch race-free. Block-count PRESERVED (both
// originals were single-block — the C8/C11/C17 win-class).
extern "C" __global__ void rms_norm_residual_triple(
    const float* x, const float* w_post, float* hidden,
    const float* w1, const float* w3,
    float* y1, float* y2, float* y3, RmsPush pc) {
    unsigned token = blockIdx.x;
    const float* xt = x + (size_t)token * pc.N;
    float* ht = hidden + (size_t)token * pc.N;

    // phase 1: post-attn norm + residual (identical to rms_norm_residual)
    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x) {
        float v = xt[i];
        ss += v * v;
    }
    ss = zinc_block_reduce_sum(ss);
    __shared__ float rms_inv_sh;
    if (threadIdx.x == 0) rms_inv_sh = rsqrtf(ss / (float)pc.N + pc.eps);
    __syncthreads();
    float rinv = rms_inv_sh;
    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x) {
        ht[i] += w_post[i] * (xt[i] * rinv);
    }
    __syncthreads(); // hidden fully written + visible before phase-2 reduction

    // phase 2: 3 pre-norms off the updated residual (identical to rms_norm_triple)
    float ss2 = 0.0f;
    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x) {
        float v = ht[i];
        ss2 += v * v;
    }
    ss2 = zinc_block_reduce_sum(ss2);
    __shared__ float rms_inv_sh2;
    if (threadIdx.x == 0) rms_inv_sh2 = rsqrtf(ss2 / (float)pc.N + pc.eps);
    __syncthreads();
    float rinv2 = rms_inv_sh2;
    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x) {
        float xr = ht[i] * rinv2;
        y1[(size_t)token * pc.N + i] = w1[i] * xr;
        y2[(size_t)token * pc.N + i] = xr;
        y3[(size_t)token * pc.N + i] = w3[i] * xr;
    }
}

// ---- rms_norm_rope ----------------------------------------------------------
// Fused gemma per-head Q/K norm + RoPE: collapses the (per-head rms_norm ->
// rope) pair into ONE launch, dropping a full head_dim write+read round-trip of
// the normalized head. Bit-identical to the two-kernel path: same rms (weight
// shared across heads, applied per head_dim), then NEOX partial rope from the
// layer's inv_freq table with attn_scale=1.0 (the gemma q/k rope path always
// uses freq_base_bits==0 / attn_scale_bits==0). One block per head; the
// normalized head is staged in dynamic shared memory (head_dim floats) so the
// rope pair-reads see the post-norm values regardless of x/y aliasing.
// `dst_offset` lets the K head write its result straight into the KV cache at
// position*kv_dim (Q passes 0 and writes head-contiguously into its own buffer),
// folding away the K half of the separate kv_cache_write launch.
struct RmsRopePush { unsigned head_dim; float eps; unsigned rope_dim; unsigned position; unsigned dst_offset; };

extern "C" __global__ void rms_norm_rope(const float* x, const float* w, const float* inv_freq, float* y, RmsRopePush pc ZINC_DYN_SMEM_PARAM) {
    unsigned head = blockIdx.x;
    const float* xt = x + (size_t)head * pc.head_dim;
    float* yt = y + (size_t)pc.dst_offset + (size_t)head * pc.head_dim;
    ZINC_DYN_SMEM(float, sh); // pc.head_dim normalized values

    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < pc.head_dim; i += blockDim.x) {
        float v = xt[i];
        ss += v * v;
    }
    ss = zinc_block_reduce_sum(ss);

    __shared__ float rms_inv_sh;
    if (threadIdx.x == 0) rms_inv_sh = rsqrtf(ss / (float)pc.head_dim + pc.eps);
    __syncthreads();
    float rinv = rms_inv_sh;

    for (unsigned i = threadIdx.x; i < pc.head_dim; i += blockDim.x)
        sh[i] = w[i] * (xt[i] * rinv);
    __syncthreads();

    unsigned half_rot = pc.rope_dim >> 1;
    for (unsigned i = threadIdx.x; i < half_rot; i += blockDim.x) {
        float xi = sh[i];
        float xih = sh[i + half_rot];
        float theta = (float)pc.position * inv_freq[i];
        float ct = cosf(theta);
        float st = sinf(theta);
        yt[i] = xi * ct - xih * st;
        yt[i + half_rot] = xi * st + xih * ct;
    }
    for (unsigned i = pc.rope_dim + threadIdx.x; i < pc.head_dim; i += blockDim.x)
        yt[i] = sh[i];
}

// ---- dmmv_q4k (port of dmmv_q4k.comp) ---------------------------------------
// y[row] = sum_k dequant(W[row][k]) * x[k], W in Q4_K. One block per output row.
// Offsets are in BYTES (matching the Vulkan push constants); acc_mode 1 => y +=.
struct DmmvPush { unsigned M, K, a_offset, x_offset, y_offset, acc_mode; };

extern "C" __global__ void dmmv_q4k(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) {
    unsigned row = blockIdx.x;
    if (row >= pc.M) return;
    unsigned bpr = pc.K >> 8;                       // blocks per row (K / 256)
    const unsigned* arow = a_u32 + (pc.a_offset >> 2) + (size_t)row * bpr * 36u;
    const float* xrow = x + (pc.x_offset >> 2);

    float sum = 0.0f;
    for (unsigned e = threadIdx.x; e < pc.K; e += blockDim.x) {
        unsigned b = e >> 8;                          // which 256-elem block
        unsigned within = e & 255u;                  // 0..255 in block
        const unsigned* blk = arow + (size_t)b * 36u;
        unsigned d_dmin = blk[0];
        float d = zinc_half_to_float((unsigned short)(d_dmin & 0xFFFFu));
        float dmin = zinc_half_to_float((unsigned short)(d_dmin >> 16));
        const unsigned char* scales = (const unsigned char*)(blk + 1);   // 12 bytes
        const unsigned char* qs = (const unsigned char*)(blk + 4);       // 128 bytes

        unsigned chunk = within >> 6;                // 0..3 (64-elem chunk)
        unsigned wc = within & 63u;
        unsigned half = wc >> 5;                      // 0 low nibble, 1 high nibble
        unsigned l = wc & 31u;                        // 0..31
        unsigned char sc, mn;
        zinc_q4k_scale_min((int)(chunk * 2u + half), scales, &sc, &mn);
        unsigned char qb = qs[chunk * 32u + l];
        unsigned nib = (half == 0u) ? (qb & 0xFu) : (unsigned)(qb >> 4);
        float wv = d * (float)sc * (float)nib - dmin * (float)mn;
        sum += wv * xrow[e];
    }

    sum = zinc_block_reduce_sum(sum);
    if (threadIdx.x == 0) {
        unsigned yi = (pc.y_offset >> 2) + row;
        if (pc.acc_mode != 0u) y[yi] += sum; else y[yi] = sum;
    }
}

// ---- swiglu (port of swiglu.comp) -------------------------------------------
// y = silu(gate) * up, silu(x) = x / (1 + exp(-x)). One element per thread.
struct SwigluPush { unsigned N; };

extern "C" __global__ void swiglu(const float* gate, const float* up, float* y, SwigluPush pc) {
    unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pc.N) return;
    float g = gate[idx];
    float silu = g / (1.0f + expf(-g));
    y[idx] = silu * up[idx];
}
// The F32 value a kernel would have stored, rounded to F16 as f32_to_f16
// does. Without the barrier the compiler may fold a final multiply into the
// conversion (v_fma_mixlo_f16), rounding once instead of twice.
__device__ __forceinline__ half zinc_f32_stored_to_f16(float v) {
#if defined(ZINC_ROCM) && !defined(ZINC_INTEL)
    asm volatile("" : "+v"(v));
#endif
    return __float2half(v);
}

// swiglu, then f32_to_f16's conversion: the F16 input of a half GEMM.
extern "C" __global__ void swiglu_f16(const float* gate, const float* up, half* y, SwigluPush pc) {
    unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pc.N) return;
    float g = gate[idx];
    float silu = g / (1.0f + expf(-g));
    y[idx] = zinc_f32_stored_to_f16(silu * up[idx]);
}

// ---- scale_accumulate (port of scale_accumulate.comp) -----------------------
// a[i] += scale * b[i]  (residual add). a is read-write.
struct ScaleAccPush { unsigned N; float scale; };

extern "C" __global__ void scale_accumulate(float* a, const float* b, ScaleAccPush pc) {
    unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pc.N) return;
    a[idx] += pc.scale * b[idx];
}

// ---- moe_combine_tail (gemma4-MoE decode combine, 3 launches fused to 1) ----
// Fuses the per-token MoE combine tail: hidden += post_ffw_norm(shared + moe).
// Replaces scale_accumulate(shared += moe) + rms_norm(shared, w) + scale_accumulate
// (hidden += shared) — three tiny n_embd-sized launches in a strict dependency
// chain (all bubbles exposed). BYTE-IDENTITY: t = shared[i]+moe[i] is recomputed
// in both passes (never written back), so ss, rinv and w*(t*rinv) match the
// separate kernels' f32 values exactly; the only removed work is the intermediate
// f32 store/reload (an identity). One block (grid {1,1,1}), like rms_norm.
extern "C" __global__ void moe_combine_tail(float* hidden, const float* shared,
                                            const float* moe, const float* w, RmsPush pc) {
    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x) {
        float t = shared[i] + moe[i];
        ss += t * t;
    }
    ss = zinc_block_reduce_sum(ss);

    __shared__ float rms_inv_sh;
    if (threadIdx.x == 0) rms_inv_sh = rsqrtf(ss / (float)pc.N + pc.eps);
    __syncthreads();
    float rinv = rms_inv_sh;

    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x) {
        float t = shared[i] + moe[i];
        hidden[i] += w[i] * (t * rinv);
    }
}

// ---- moe_norm_combine_tail (gemma4-MoE decode: post_ffw_norm_2 + combine fused)
// Fuses the routed-experts post_ffw_norm_2 (rms_norm(moe, w_pn2)) with the combine
// tail (moe_combine_tail) — two ADJACENT single-block rms-style launches across a
// command boundary. The fused kernel reads `moe` RAW (the weighted-acc, NOT pre-
// normed): phase 1 norms it (== rms_norm(moe, w_pn2)) producing rinv1; phase 2
// forms t = shared + w_pn2*(moe*rinv1) and reduces ss2 (== moe_combine_tail's
// reduction over the post_ffw_norm_2 output); phase 3 writes hidden += w_post*
// (t*rinv2). BYTE-IDENTITY: the normed-moe value w_pn2[i]*(moe[i]*rinv1) is
// materialized in f32 shared memory, preserving the standalone kernel's store/load
// rounding boundary. The second norm and hidden update retain their original
// operation order. Removes one launch + the global moe_out_buf round trip. One
// block (grid {1,1,1}),
// block-count PRESERVED (both originals were single-block). Intervening
// __syncthreads make the zinc_block_reduce_sum scratch reuse race-free.
extern "C" __global__ void moe_norm_combine_tail(float* hidden, const float* shared,
                                                 const float* moe, const float* w_pn2,
                                                 const float* w_post, RmsPush pc ZINC_DYN_SMEM_PARAM) {
    // Materialize the first norm exactly once at f32 precision. The standalone
    // path writes this value to moe_out_buf before the combine kernel reads it;
    // shared memory preserves that rounding boundary without the global-memory
    // round trip or a second launch.
    ZINC_DYN_SMEM(float, normed_moe);
    // phase 1: post_ffw_norm_2 over the raw weighted-acc moe (== rms_norm(moe,w_pn2))
    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x) {
        float v = moe[i];
        ss += v * v;
    }
    ss = zinc_block_reduce_sum(ss);
    __shared__ float rms_inv_sh;
    if (threadIdx.x == 0) rms_inv_sh = rsqrtf(ss / (float)pc.N + pc.eps);
    __syncthreads();
    float rinv1 = rms_inv_sh;
    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x)
        normed_moe[i] = w_pn2[i] * (moe[i] * rinv1);
    __syncthreads();

    // phase 2: t = shared + post_ffw_norm_2(moe); reduce ss2 (== moe_combine_tail)
    float ss2 = 0.0f;
    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x) {
        float t = shared[i] + normed_moe[i];
        ss2 += t * t;
    }
    ss2 = zinc_block_reduce_sum(ss2);
    __shared__ float rms_inv_sh2;
    if (threadIdx.x == 0) rms_inv_sh2 = rsqrtf(ss2 / (float)pc.N + pc.eps);
    __syncthreads();
    float rinv2 = rms_inv_sh2;

    // phase 3: hidden += post_ffw_norm(t)
    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x) {
        float t = shared[i] + normed_moe[i];
        hidden[i] += w_post[i] * (t * rinv2);
    }
}

// ---- sigmoid_scale_acc (port of sigmoid_scale_acc.comp) ---------------------
// a[i] += sigmoid(c[0]) * b[i]  (MoE shared-expert sigmoid gating). a read-write.
struct SigmoidAccPush { unsigned N; };

extern "C" __global__ void sigmoid_scale_acc(float* a, const float* b, const float* c, SigmoidAccPush pc) {
    unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pc.N) return;
    float gate = 1.0f / (1.0f + expf(-c[0]));
    a[idx] += gate * b[idx];
}

// ---- dmmv_f32 (port of dmmv_f32.comp) ---------------------------------------
// y[row] = sum_k W[row][k] * x[k], W f32. One block per output row. (Router,
// SSM alpha/beta projections.) Reuses DmmvPush; offsets in BYTES.
extern "C" __global__ void dmmv_f32(const float* w, const float* x, float* y, DmmvPush pc) {
    unsigned row = blockIdx.x;
    if (row >= pc.M) return;
    const float* wrow = w + (pc.a_offset >> 2) + (size_t)row * pc.K;
    const float* xrow = x + (pc.x_offset >> 2);
    float sum = 0.0f;
    for (unsigned k = threadIdx.x; k < pc.K; k += blockDim.x) sum += wrow[k] * xrow[k];
    sum = zinc_block_reduce_sum(sum);
    if (threadIdx.x == 0) {
        unsigned yi = (pc.y_offset >> 2) + row;
        if (pc.acc_mode != 0u) y[yi] += sum; else y[yi] = sum;
    }
}

// SSM alpha and beta are two [dt_rank,K] f32 matrices over the same normalized
// activation. Sharing the x load and launch is particularly valuable for their
// tiny 48-row grids, which otherwise under-fill the device twice per SSM layer.
extern "C" __global__ void dmmv_f32_dual(
    const float* __restrict__ wa, const float* __restrict__ wb,
    const float* __restrict__ x, float* __restrict__ ya,
    float* __restrict__ yb, DmmvPush pc)
{
    const unsigned row = blockIdx.x;
    if (row >= pc.M) return;
    const float* arow = wa + (size_t)row * pc.K;
    const float* brow = wb + (size_t)row * pc.K;
    float sa = 0.0f, sb = 0.0f;
    for (unsigned k = threadIdx.x; k < pc.K; k += blockDim.x) {
        const float xv = x[k];
        sa += arow[k] * xv;
        sb += brow[k] * xv;
    }
    sa = zinc_block_reduce_sum(sa);
    __syncthreads();
    sb = zinc_block_reduce_sum(sb);
    if (threadIdx.x == 0u) {
        ya[row] = sa;
        yb[row] = sb;
    }
}

// Multi-token SSM alpha/beta projection. The two small f32 matrices and every
// token row share one launch; each weight value is loaded once and reused for
// all verifier rows while each accumulator keeps the ordinary reduction order.
template <unsigned B>
__device__ __forceinline__ void zinc_dmmv_f32_dual_btok(
    const float* __restrict__ wa, const float* __restrict__ wb,
    const float* __restrict__ x, float* __restrict__ ya,
    float* __restrict__ yb, DmmvPush pc)
{
    const unsigned row = blockIdx.x;
    if (row >= pc.M) return;
    const float* arow = wa + (size_t)row * pc.K;
    const float* brow = wb + (size_t)row * pc.K;
    float sa[B] = {};
    float sb[B] = {};
    #pragma unroll 4
    for (unsigned k = threadIdx.x; k < pc.K; k += blockDim.x) {
        const float av = arow[k];
        const float bv = brow[k];
        #pragma unroll
        for (unsigned tok = 0u; tok < B; ++tok) {
            const float xv = x[(size_t)tok * pc.K + k];
            sa[tok] += av * xv;
            sb[tok] += bv * xv;
        }
    }
    zinc_block_reduce_sum_many_pair<B>(sa, sb);
    if (threadIdx.x == 0u) {
        #pragma unroll
        for (unsigned tok = 0u; tok < B; ++tok) {
            ya[(size_t)tok * pc.M + row] = sa[tok];
            yb[(size_t)tok * pc.M + row] = sb[tok];
        }
    }
}

extern "C" __global__ void dmmv_f32_dual_btok2(
    const float* wa, const float* wb, const float* x,
    float* ya, float* yb, DmmvPush pc) {
    zinc_dmmv_f32_dual_btok<2u>(wa, wb, x, ya, yb, pc);
}
extern "C" __global__ void dmmv_f32_dual_btok3(
    const float* wa, const float* wb, const float* x,
    float* ya, float* yb, DmmvPush pc) {
    zinc_dmmv_f32_dual_btok<3u>(wa, wb, x, ya, yb, pc);
}
extern "C" __global__ void dmmv_f32_dual_btok4(
    const float* wa, const float* wb, const float* x,
    float* ya, float* yb, DmmvPush pc) {
    zinc_dmmv_f32_dual_btok<4u>(wa, wb, x, ya, yb, pc);
}

// ---- dmmv_q8_0 (port of dmmv_q8_0.comp) -------------------------------------
// y[row] = sum_k dequant(W[row][k]) * x[k], W in Q8_0 (34-byte blocks: f16 d +
// 32 int8). dequant: d * qs[i]. (SSM in/out proj, shared-expert weights.)
extern "C" __global__ void dmmv_q8_0(const unsigned char* a, const float* x, float* y, DmmvPush pc) {
    unsigned row = blockIdx.x;
    if (row >= pc.M) return;
    unsigned bpr = pc.K >> 5;                          // blocks per row (K / 32)
    const unsigned char* arow = a + pc.a_offset + (size_t)row * bpr * 34u;
    const float* xrow = x + (pc.x_offset >> 2);
    float sum = 0.0f;
    for (unsigned e = threadIdx.x; e < pc.K; e += blockDim.x) {
        unsigned blk = e >> 5;                          // which 32-elem block
        unsigned i = e & 31u;                           // 0..31 in block
        const unsigned char* blkp = arow + (size_t)blk * 34u;
        unsigned d_bits = (unsigned)blkp[0] | ((unsigned)blkp[1] << 8);
        float d = zinc_half_to_float((unsigned short)d_bits);
        signed char q = (signed char)blkp[2u + i];
        sum += (d * (float)q) * xrow[e];
    }
    sum = zinc_block_reduce_sum(sum);
    if (threadIdx.x == 0) {
        unsigned yi = (pc.y_offset >> 2) + row;
        if (pc.acc_mode != 0u) y[yi] += sum; else y[yi] = sum;
    }
}

// ---- dmmv_q5_1 (gemma4 MoE ffn_down_exps) -----------------------------------
// y[row] = sum_k dequant(W[row][k]) * x[k], W in Q5_1 (24-byte blocks of 32:
// f16 d, f16 m, 4-byte qh high-bits, 16-byte qs nibbles). 5-bit q = nibble |
// (qh_bit<<4); value = d*q + m. (UD-Q4_K_M ships ffn_down_exps as Q5_1.)
extern "C" __global__ void dmmv_q5_1(const unsigned char* a, const float* x, float* y, DmmvPush pc) {
    unsigned row = blockIdx.x;
    if (row >= pc.M) return;
    unsigned bpr = pc.K >> 5;                          // blocks per row (K / 32)
    const unsigned char* arow = a + pc.a_offset + (size_t)row * bpr * 24u;
    const float* xrow = x + (pc.x_offset >> 2);
    float sum = 0.0f;
    for (unsigned e = threadIdx.x; e < pc.K; e += blockDim.x) {
        unsigned blk = e >> 5;                          // which 32-elem block
        unsigned i = e & 31u;                           // 0..31 in block
        const unsigned char* blkp = arow + (size_t)blk * 24u;
        float d = zinc_half_to_float((unsigned short)((unsigned)blkp[0] | ((unsigned)blkp[1] << 8)));
        float m = zinc_half_to_float((unsigned short)((unsigned)blkp[2] | ((unsigned)blkp[3] << 8)));
        unsigned qh = (unsigned)blkp[4] | ((unsigned)blkp[5] << 8) | ((unsigned)blkp[6] << 16) | ((unsigned)blkp[7] << 24);
        const unsigned char* qs = blkp + 8;
        unsigned nib = (i < 16u) ? (unsigned)(qs[i] & 0xFu) : (unsigned)(qs[i - 16u] >> 4);
        unsigned bit = (qh >> i) & 1u;
        unsigned q5 = nib | (bit << 4);
        sum += (d * (float)q5 + m) * xrow[e];
    }
    sum = zinc_block_reduce_sum(sum);
    if (threadIdx.x == 0) {
        unsigned yi = (pc.y_offset >> 2) + row;
        if (pc.acc_mode != 0u) y[yi] += sum; else y[yi] = sum;
    }
}

// ---- dmmv_q5k (port of dmmv_q5k.comp) ---------------------------------------
// Q5_K block (256 elems, 176 bytes): [0..3] d+dmin(f16); [4..15] 6-bit scales;
// [16..47] qh (1 high bit/elem); [48..175] qs (4-bit low). 5-bit q = nibble +
// (qh_bit<<4); value = d*scale*q - dmin*min (same get_scale_min_k4 as Q4_K).
extern "C" __global__ void dmmv_q5k(const unsigned char* a, const float* x, float* y, DmmvPush pc) {
    unsigned row = blockIdx.x;
    if (row >= pc.M) return;
    unsigned bpr = pc.K >> 8;
    const unsigned char* arow = a + pc.a_offset + (size_t)row * bpr * 176u;
    const float* xrow = x + (pc.x_offset >> 2);
    float sum = 0.0f;
    for (unsigned e = threadIdx.x; e < pc.K; e += blockDim.x) {
        unsigned b = e >> 8, within = e & 255u;
        const unsigned char* blk = arow + (size_t)b * 176u;
        float d = zinc_half_to_float((unsigned short)((unsigned)blk[0] | ((unsigned)blk[1] << 8)));
        float dmin = zinc_half_to_float((unsigned short)((unsigned)blk[2] | ((unsigned)blk[3] << 8)));
        const unsigned char* scales = blk + 4;     // 12 bytes
        const unsigned char* qh = blk + 16;        // 32 bytes
        const unsigned char* qs = blk + 48;        // 128 bytes
        unsigned chunk = within >> 6;              // 0..3
        unsigned half = (within & 63u) >> 5;       // 0..1
        unsigned l = within & 31u;                 // 0..31
        unsigned char ql = qs[chunk * 32u + l];
        unsigned nib = (half == 0u) ? (ql & 0xFu) : (unsigned)(ql >> 4);
        unsigned bit = (qh[l] >> (2u * chunk + half)) & 1u;
        unsigned q5 = nib + (bit ? 16u : 0u);
        unsigned char sc, mn;
        zinc_q4k_scale_min((int)(chunk * 2u + half), scales, &sc, &mn);
        sum += (d * (float)sc * (float)q5 - dmin * (float)mn) * xrow[e];
    }
    sum = zinc_block_reduce_sum(sum);
    if (threadIdx.x == 0) {
        unsigned yi = (pc.y_offset >> 2) + row;
        if (pc.acc_mode != 0u) y[yi] += sum; else y[yi] = sum;
    }
}

// ---- dmmv_q6k (port of dmmv_q6k.comp) ---------------------------------------
// Q6_K block (256 elems, 210 bytes): [0..127] ql (low 4 bits); [128..191] qh
// (high 2 bits); [192..207] scales (16 int8); [208..209] d(f16). 6-bit q =
// (ql_nibble | qh_bits<<4); value = d * int8_scale * (q - 32).
extern "C" __global__ void dmmv_q6k(const unsigned char* a, const float* x, float* y, DmmvPush pc) {
    unsigned row = blockIdx.x;
    if (row >= pc.M) return;
    unsigned bpr = pc.K >> 8;
    const unsigned char* arow = a + pc.a_offset + (size_t)row * bpr * 210u;
    const float* xrow = x + (pc.x_offset >> 2);
    float sum = 0.0f;
    for (unsigned e = threadIdx.x; e < pc.K; e += blockDim.x) {
        unsigned b = e >> 8, within = e & 255u;
        const unsigned char* blk = arow + (size_t)b * 210u;
        float d = zinc_half_to_float((unsigned short)((unsigned)blk[208] | ((unsigned)blk[209] << 8)));
        unsigned half = within >> 7;               // 0..1 (128-elem half)
        unsigned wh = within & 127u;
        unsigned l = wh & 31u;                     // 0..31
        unsigned group = wh >> 5;                  // 0..3 (q1..q4)
        const unsigned char* ql = blk + (size_t)half * 64u;
        const unsigned char* qh = blk + 128u + (size_t)half * 32u;
        const signed char* sc = (const signed char*)(blk + 192u + (size_t)half * 8u);
        unsigned is = l >> 4;                       // 0 or 1
        unsigned qhb = qh[l];
        unsigned q; unsigned sci;
        if (group == 0u) { q = (ql[l] & 0xFu) | (((qhb >> 0) & 3u) << 4); sci = is + 0u; }
        else if (group == 1u) { q = (ql[l + 32u] & 0xFu) | (((qhb >> 2) & 3u) << 4); sci = is + 2u; }
        else if (group == 2u) { q = (ql[l] >> 4) | (((qhb >> 4) & 3u) << 4); sci = is + 4u; }
        else { q = (ql[l + 32u] >> 4) | (((qhb >> 6) & 3u) << 4); sci = is + 6u; }
        sum += (d * (float)sc[sci] * ((float)q - 32.0f)) * xrow[e];
    }
    sum = zinc_block_reduce_sum(sum);
    if (threadIdx.x == 0) {
        unsigned yi = (pc.y_offset >> 2) + row;
        if (pc.acc_mode != 0u) y[yi] += sum; else y[yi] = sum;
    }
}

// ---- softmax_topk (port of softmax_topk.comp) -------------------------------
// MoE router: pick top-k experts from logits, output [ids(k) | renorm-softmax
// weights(k)] (weights as float-bits). Single block of 64 threads, shared-mem
// winner select (no ballot). out[0..k-1]=ids, out[k..2k-1]=weight bits.
struct TopkPush { unsigned n_experts; unsigned k; };

extern "C" __global__ void softmax_topk(const float* logits, unsigned* out, TopkPush pc) {
    __shared__ float s_logits[256];
    __shared__ float s_val[64];
    __shared__ unsigned s_idx[64];
    const float NEG_INF = __int_as_float(0xff800000);
    unsigned tid = threadIdx.x;
    for (unsigned i = tid; i < pc.n_experts; i += 64) s_logits[i] = logits[i];
    __syncthreads();
    for (unsigned ki = 0; ki < pc.k; ki++) {
        float best = NEG_INF; unsigned bidx = 0;
        for (unsigned i = tid; i < pc.n_experts; i += 64)
            if (s_logits[i] > best) { best = s_logits[i]; bidx = i; }
        s_val[tid] = best; s_idx[tid] = bidx;
        __syncthreads();
        if (tid == 0) {
            float gb = NEG_INF; unsigned gi = 0;
            for (unsigned t = 0; t < 64; t++)
                if (s_val[t] > gb) { gb = s_val[t]; gi = s_idx[t]; }
            out[ki] = gi;
            out[pc.k + ki] = __float_as_uint(gb);
            s_logits[gi] = NEG_INF;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float maxl = NEG_INF;
        for (unsigned i = 0; i < pc.k; i++) maxl = fmaxf(maxl, __uint_as_float(out[pc.k + i]));
        float wsum = 0.0f;
        for (unsigned i = 0; i < pc.k; i++) {
            float w = expf(__uint_as_float(out[pc.k + i]) - maxl);
            out[pc.k + i] = __float_as_uint(w); wsum += w;
        }
        float inv = (wsum > 0.0f) ? 1.0f / wsum : 0.0f;
        for (unsigned i = 0; i < pc.k; i++)
            out[pc.k + i] = __float_as_uint(__uint_as_float(out[pc.k + i]) * inv);
    }
}

// softmax_topk in one 32-lane warp, without block barriers: each lane keeps
// up to eight logits (expert lane + 32 j) in registers, and every round is a
// shuffle argmax whose winner clears its slot. Exact ties go to the lower
// expert id. Same outputs as softmax_topk: ids in selection order, then the
// softmax of the selected logits. Requires n_experts <= 256 and k <= 32.
// block = 32.
// Top-k selection and softmax over the k picked logits for one 32-lane wave:
// out[0..k] = expert ids, out[k..2k] = weights. n_experts <= 256, k <= 32.
__device__ __forceinline__ void zinc_softmax_topk_wave(const float* logits, unsigned* out, unsigned n_experts, unsigned k, unsigned lane) {
    const float NEG_INF = __int_as_float(0xff800000);
    float v[8];
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) {
        const unsigned e = lane + 32u * j;
        v[j] = e < n_experts ? logits[e] : NEG_INF;
    }
    float picked = NEG_INF; // lane ki keeps the ki-th selected logit
    for (unsigned ki = 0; ki < k; ++ki) {
        float best = NEG_INF;
        unsigned bidx = 0xffffffffu;
#pragma unroll
        for (unsigned j = 0; j < 8u; ++j) {
            const unsigned e = lane + 32u * j;
            if (e < n_experts && (v[j] > best || bidx == 0xffffffffu)) { best = v[j]; bidx = e; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, o);
            const unsigned oi = __shfl_xor_sync(0xffffffffu, bidx, o);
            if (ob > best || (ob == best && oi < bidx)) { best = ob; bidx = oi; }
        }
        if ((bidx & 31u) == lane) {
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j)
                if (lane + 32u * j == bidx) v[j] = NEG_INF;
        }
        if (lane == ki) picked = best;
        if (lane == 0u) out[ki] = bidx;
    }
    // Softmax over the k selected logits; lane 0 holds the largest.
    const float maxl = __shfl_sync(0xffffffffu, picked, 0);
    float w = lane < k ? expf(picked - maxl) : 0.0f;
    float wsum = w;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) wsum += __shfl_xor_sync(0xffffffffu, wsum, o);
    const float inv = (wsum > 0.0f) ? 1.0f / wsum : 0.0f;
    if (lane < k) out[k + lane] = __float_as_uint(w * inv);
}

// zinc_softmax_topk_wave for k <= 8 and n_experts <= 256 with the same result:
// keys (orderable value bits << 32 | ~index) give a total order that matches
// its selection (largest value, ties to the lowest index, -0 equal to +0).
// Each lane sorts its eight keys, then five butterfly merges keep the top 8
// of each pair of lists: five dependent shuffle rounds instead of 5k.
__device__ __forceinline__ unsigned long long zinc_topk_key(float v, unsigned idx) {
    unsigned b = __float_as_uint(v + 0.0f);
    b = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    return ((unsigned long long)b << 32) | (unsigned long long)(~idx);
}
__device__ __forceinline__ float zinc_topk_key_value(unsigned long long key) {
    unsigned b = (unsigned)(key >> 32);
    b = (b & 0x80000000u) ? (b & 0x7fffffffu) : ~b;
    return __uint_as_float(b);
}
__device__ __forceinline__ void zinc_topk_ce(unsigned long long& a, unsigned long long& b) {
    const unsigned long long hi = a > b ? a : b, lo = a > b ? b : a;
    a = hi;
    b = lo;
}
// The top eight of a whole wave's keys, eight per lane: every lane ends with
// the same eight, largest first.
__device__ __forceinline__ void zinc_top8_sort(unsigned long long (&s)[8]) {
    // Batcher's odd-even merge sort of eight, descending.
    zinc_topk_ce(s[0], s[1]); zinc_topk_ce(s[2], s[3]); zinc_topk_ce(s[4], s[5]); zinc_topk_ce(s[6], s[7]);
    zinc_topk_ce(s[0], s[2]); zinc_topk_ce(s[1], s[3]); zinc_topk_ce(s[4], s[6]); zinc_topk_ce(s[5], s[7]);
    zinc_topk_ce(s[1], s[2]); zinc_topk_ce(s[5], s[6]);
    zinc_topk_ce(s[0], s[4]); zinc_topk_ce(s[1], s[5]); zinc_topk_ce(s[2], s[6]); zinc_topk_ce(s[3], s[7]);
    zinc_topk_ce(s[2], s[4]); zinc_topk_ce(s[3], s[5]);
    zinc_topk_ce(s[1], s[2]); zinc_topk_ce(s[3], s[4]); zinc_topk_ce(s[5], s[6]);
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        unsigned long long p[8];
#pragma unroll
        for (unsigned j = 0; j < 8u; ++j) p[j] = zinc_shfl_xor(s[j], o);
        // max(s[j], p[7 - j]) is the top eight of both lists, bitonic; three
        // half-cleaner stages sort it.
#pragma unroll
        for (unsigned j = 0; j < 8u; ++j) s[j] = s[j] > p[7u - j] ? s[j] : p[7u - j];
        zinc_topk_ce(s[0], s[4]); zinc_topk_ce(s[1], s[5]); zinc_topk_ce(s[2], s[6]); zinc_topk_ce(s[3], s[7]);
        zinc_topk_ce(s[0], s[2]); zinc_topk_ce(s[1], s[3]); zinc_topk_ce(s[4], s[6]); zinc_topk_ce(s[5], s[7]);
        zinc_topk_ce(s[0], s[1]); zinc_topk_ce(s[2], s[3]); zinc_topk_ce(s[4], s[5]); zinc_topk_ce(s[6], s[7]);
    }
}
__device__ __forceinline__ void zinc_softmax_top8_wave(const float* logits, unsigned* out, unsigned n_experts, unsigned k, unsigned lane) {
    unsigned long long s[8];
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) {
        const unsigned e = lane + 32u * j;
        s[j] = e < n_experts ? zinc_topk_key(logits[e], e) : 0ull;
    }
    zinc_top8_sort(s);
    // Every lane holds the same top eight; lane ki keeps the ki-th.
    unsigned long long mine = s[0];
#pragma unroll
    for (unsigned j = 1; j < 8u; ++j)
        if (lane == j) mine = s[j];
    const float picked = lane < k ? zinc_topk_key_value(mine) : __int_as_float(0xff800000);
    if (lane < k) out[lane] = ~(unsigned)mine;
    // The softmax of zinc_softmax_topk_wave, verbatim.
    const float maxl = zinc_shfl_uniform(picked, 0u);
    float w = lane < k ? expf(picked - maxl) : 0.0f;
    float wsum = w;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) wsum += zinc_shfl_xor(wsum, o);
    const float inv = (wsum > 0.0f) ? 1.0f / wsum : 0.0f;
    if (lane < k) out[k + lane] = __float_as_uint(w * inv);
}

extern "C" __global__ void softmax_topk_warp(const float* logits, unsigned* out, TopkPush pc) {
    zinc_softmax_topk_wave(logits, out, pc.n_experts, pc.k, threadIdx.x);
}

// Router logits and top-k in one launch (Qwen4 decode): each wave computes one
// expert's logit w[e] . x (F32, K % 128 == 0) into `logits`; the last block to
// finish, found with a counter that starts and ends at 0, loads all logits and
// runs zinc_softmax_topk_wave. grid = (ceil(n_experts / 4), tokens), block =
// 128; token t reads x[t*K ..] and owns logits, out (2k words) and counter[t].
//
// With group_t = tokens (2-8, k <= 8, n_experts <= 256), the last token to
// finish also writes the expert table of dmmv_q4k_experts_gu_grouped to
// `group`: group[0] = U, the number of distinct experts; for u < U, the four
// words at group[4 + 4u] are the u-th smallest expert id, the count of
// (token, slot) pairs routed to it, then up to eight pair indices t * k + s
// as bytes, in order. group[1] counts finished tokens (0 between launches).
struct RouterTopkPush { unsigned n_experts, K, k, group_t; };
extern "C" __global__ __launch_bounds__(128) void moe_router_topk(const float* w, const float* x, float* logits, unsigned* out,
                                                                   unsigned* counter, unsigned* group, RouterTopkPush pc) {
    __shared__ float lg[256];
    __shared__ unsigned last;
    __shared__ unsigned gids[64];
    __shared__ unsigned gbm[8];
    unsigned* const out_all = out;
    x += (size_t)blockIdx.y * pc.K;
    logits += (size_t)blockIdx.y * pc.n_experts;
    out += (size_t)blockIdx.y * 2u * pc.k;
    counter += blockIdx.y;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned e = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (e < pc.n_experts) {
        const float* wr = w + (size_t)e * pc.K;
        float sum = 0.0f;
#pragma unroll 8
        for (unsigned k = lane * 4u; k < pc.K; k += 128u) {
            const float4 a = *(const float4*)(wr + k), v = *(const float4*)(x + k);
            sum += a.x * v.x + a.y * v.y + a.z * v.z + a.w * v.w;
        }
        sum = zinc_warp_reduce_sum(sum);
        if (lane == 0u) logits[e] = sum;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(counter, 1u) == gridDim.x - 1u;
    __syncthreads();
    if (!last) return;
    __threadfence();
    const volatile float* vl = logits;
    for (unsigned i = threadIdx.x; i < pc.n_experts; i += blockDim.x) lg[i] = vl[i];
    __syncthreads();
    if (threadIdx.x < 32u) {
        // Warp 0 whole (128-thread block; `last` is shared, so the return above is block-wide): DPP inside.
        if (pc.k <= 8u && pc.n_experts <= 256u) zinc_softmax_top8_wave(lg, out, pc.n_experts, pc.k, threadIdx.x);
        else zinc_softmax_topk_wave(lg, out, pc.n_experts, pc.k, threadIdx.x);
    }
    if (threadIdx.x == 0) *counter = 0u;
    if (pc.group_t == 0u) return;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(group + 1, 1u) == pc.group_t - 1u;
    __syncthreads();
    if (!last) return;
    __threadfence();
    const unsigned P = pc.group_t * pc.k;
    if (threadIdx.x < 8u) gbm[threadIdx.x] = 0u;
    __syncthreads();
    if (threadIdx.x < P) {
        const unsigned t = threadIdx.x / pc.k, s = threadIdx.x - t * pc.k;
        const unsigned id = ((const volatile unsigned*)out_all)[t * 2u * pc.k + s] & 255u;
        gids[threadIdx.x] = id;
        atomicOr(&gbm[id >> 5], 1u << (id & 31u));
    }
    __syncthreads();
    for (unsigned e = threadIdx.x; e < 256u; e += blockDim.x) {
        const unsigned word = gbm[e >> 5];
        if (((word >> (e & 31u)) & 1u) == 0u) continue;
        unsigned rank = __popc(word & ((1u << (e & 31u)) - 1u));
        for (unsigned k = 0; k < (e >> 5); ++k) rank += __popc(gbm[k]);
        unsigned n = 0, p0 = 0, p1 = 0;
        for (unsigned pi = 0; pi < P; ++pi) {
            if (gids[pi] != e) continue;
            if (n < 4u) p0 |= pi << (8u * n);
            else p1 |= pi << (8u * (n - 4u));
            ++n;
        }
        unsigned* te = group + 4u + 4u * rank;
        te[0] = e; te[1] = n; te[2] = p0; te[3] = p1;
    }
    if (threadIdx.x == 0) {
        unsigned U = 0;
        for (unsigned k = 0; k < 8u; ++k) U += __popc(gbm[k]);
        group[0] = U;
        group[1] = 0u;
    }
}

// ---- softmax_topk_batched (gemma4-MoE prefill router over all T tokens) ------
// Verbatim twin of softmax_topk, batched over queries: block t (blockIdx.x) reads
// its own logits row [t*n_experts ..] and writes its own out row [t*2k ..]. The
// per-block winner-select / renorm-softmax math is byte-for-byte softmax_topk's,
// so per-token routing is identical to the per-token path — just one launch over
// all T tokens instead of T launches. Used by `routerBatched`.
extern "C" __global__ void softmax_topk_batched(const float* logits, unsigned* out, TopkPush pc) {
    __shared__ float s_logits[256];
    __shared__ float s_val[64];
    __shared__ unsigned s_idx[64];
    const float NEG_INF = __int_as_float(0xff800000);
    unsigned tid = threadIdx.x;
    const float* lt = logits + (size_t)blockIdx.x * pc.n_experts;
    unsigned* ot = out + (size_t)blockIdx.x * 2u * pc.k;
    for (unsigned i = tid; i < pc.n_experts; i += 64) s_logits[i] = lt[i];
    __syncthreads();
    for (unsigned ki = 0; ki < pc.k; ki++) {
        float best = NEG_INF; unsigned bidx = 0;
        for (unsigned i = tid; i < pc.n_experts; i += 64)
            if (s_logits[i] > best) { best = s_logits[i]; bidx = i; }
        s_val[tid] = best; s_idx[tid] = bidx;
        __syncthreads();
        if (tid == 0) {
            float gb = NEG_INF; unsigned gi = 0;
            for (unsigned t = 0; t < 64; t++)
                if (s_val[t] > gb) { gb = s_val[t]; gi = s_idx[t]; }
            ot[ki] = gi;
            ot[pc.k + ki] = __float_as_uint(gb);
            s_logits[gi] = NEG_INF;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float maxl = NEG_INF;
        for (unsigned i = 0; i < pc.k; i++) maxl = fmaxf(maxl, __uint_as_float(ot[pc.k + i]));
        float wsum = 0.0f;
        for (unsigned i = 0; i < pc.k; i++) {
            float w = expf(__uint_as_float(ot[pc.k + i]) - maxl);
            ot[pc.k + i] = __float_as_uint(w); wsum += w;
        }
        float inv = (wsum > 0.0f) ? 1.0f / wsum : 0.0f;
        for (unsigned i = 0; i < pc.k; i++)
            ot[pc.k + i] = __float_as_uint(__uint_as_float(ot[pc.k + i]) * inv);
    }
}

// softmax_topk_batched on one wave per token (k <= 8, n_experts <= 256) with
// the same result. Its winner is the largest logit; among equal ones (-0
// equal to +0) its 64 threads' scan prefers the lowest e % 64, then the
// lowest e / 64, so the keys order by value, then by that rank
// (e % 64) * 4 + e / 64, and zinc_top8_sort leaves every lane the same top
// eight in pick order. Each lane then runs thread 0's softmax, in its order,
// on the logits as read. That scan never picks NaN or -inf (strict > from
// -inf), so a token with either, or with fewer than k experts, takes a
// serial replica of it on lane 0 instead.
// grid = (ceil(T / 8)), block = 256.
struct TopkBatchPush { unsigned n_experts, k, T; };
extern "C" __global__ __launch_bounds__(256) void softmax_topk_batched_wave(const float* logits, unsigned* out, TopkBatchPush pc) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned t = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (t >= pc.T) return; // whole waves
    const float NEG_INF = __int_as_float(0xff800000);
    const float* lt = logits + (size_t)t * pc.n_experts;
    unsigned* ot = out + (size_t)t * 2u * pc.k;
    unsigned long long s[8];
    bool odd = false;
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) {
        const unsigned e = lane + 32u * j;
        s[j] = 0ull;
        if (e < pc.n_experts) {
            const float v = lt[e];
            odd |= !(v > NEG_INF);
            s[j] = zinc_topk_key(v, (e & 63u) * 4u + (e >> 6));
        }
    }
#ifdef ZINC_ROCM
    const bool any_odd = __ballot(odd) != 0ull;
#else
    const bool any_odd = __any_sync(0xffffffffu, odd);
#endif
    if (any_odd || pc.n_experts < pc.k) {
        if (lane != 0u) return;
        // softmax_topk_batched's two-level scan, one thread at a time.
        unsigned taken[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        float val[8];
        for (unsigned ki = 0; ki < pc.k; ki++) {
            float gb = NEG_INF; unsigned gi = 0;
            for (unsigned th = 0; th < 64u; th++) {
                float best = NEG_INF; unsigned bidx = 0;
                for (unsigned i = th; i < pc.n_experts; i += 64u) {
                    const float v = ((taken[i >> 5] >> (i & 31u)) & 1u) ? NEG_INF : lt[i];
                    if (v > best) { best = v; bidx = i; }
                }
                if (best > gb) { gb = best; gi = bidx; }
            }
            ot[ki] = gi;
            val[ki] = gb;
            taken[gi >> 5] |= 1u << (gi & 31u);
        }
        float maxl = NEG_INF;
        for (unsigned i = 0; i < pc.k; i++) maxl = fmaxf(maxl, val[i]);
        float wsum = 0.0f;
        for (unsigned i = 0; i < pc.k; i++) {
            val[i] = expf(val[i] - maxl);
            wsum += val[i];
        }
        float inv = (wsum > 0.0f) ? 1.0f / wsum : 0.0f;
        for (unsigned i = 0; i < pc.k; i++) ot[pc.k + i] = __float_as_uint(val[i] * inv);
        return;
    }
    zinc_top8_sort(s);
    float val[8];
    unsigned mine_e = 0u;
#pragma unroll
    for (unsigned i = 0; i < 8u; ++i) {
        const unsigned rank = ~(unsigned)s[i];
        const unsigned e = (rank >> 2) | ((rank & 3u) << 6);
        val[i] = i < pc.k ? lt[e] : 0.0f;
        if (lane == i) mine_e = e;
    }
    // Thread 0's softmax, in its order.
    float maxl = NEG_INF;
#pragma unroll
    for (unsigned i = 0; i < 8u; ++i) if (i < pc.k) maxl = fmaxf(maxl, val[i]);
    float wsum = 0.0f;
#pragma unroll
    for (unsigned i = 0; i < 8u; ++i) {
        if (i < pc.k) {
            val[i] = expf(val[i] - maxl);
            wsum += val[i];
        }
    }
    const float inv = (wsum > 0.0f) ? 1.0f / wsum : 0.0f;
    float mine_w = 0.0f;
#pragma unroll
    for (unsigned i = 0; i < 8u; ++i) if (lane == i) mine_w = val[i];
    if (lane < pc.k) {
        ot[lane] = mine_e;
        ot[pc.k + lane] = __float_as_uint(mine_w * inv);
    }
}

// ---- rope (port of rope_fused.comp) -----------------------------------------
// RoPE with partial rotation (IMRoPE): rotate first rope_dim dims/head in pairs,
// copy the rest. freq from inv_freq buffer when freq_base_bits==0, else computed.
// One block per head.
struct RopePush { unsigned stride, rope_dim, n_heads, position, freq_base_bits, attn_scale_bits; };

extern "C" __global__ void rope(const float* x, float* y, const float* inv_freq, RopePush pc) {
    unsigned tid = threadIdx.x;
    unsigned head = blockIdx.x;
    unsigned base = head * pc.stride;
    unsigned half_rot = pc.rope_dim >> 1;
    float freq_base = __uint_as_float(pc.freq_base_bits);
    float attn_scale = pc.attn_scale_bits != 0u ? __uint_as_float(pc.attn_scale_bits) : 1.0f;
    bool use_buf = (pc.freq_base_bits == 0u);
    for (unsigned i = tid; i < half_rot; i += blockDim.x) {
        float xi = x[base + i];
        float xih = x[base + i + half_rot];
        float freq_i = use_buf ? inv_freq[i]
                               : (1.0f / powf(freq_base, (float)(2u * i) / (float)pc.rope_dim));
        float theta = (float)pc.position * freq_i;
        float ct = cosf(theta) * attn_scale;
        float st = sinf(theta) * attn_scale;
        y[base + i] = xi * ct - xih * st;
        y[base + i + half_rot] = xi * st + xih * ct;
    }
    for (unsigned i = pc.rope_dim + tid; i < pc.stride; i += blockDim.x)
        y[base + i] = x[base + i];
}

// ---- argmax (port of argmax.comp) -------------------------------------------
// Greedy sample: token_id = argmax_i logits[i] (lowest index wins ties).
// Single-block reduction (the .comp's two-phase split is a perf detail for huge N).
struct ArgmaxPush { unsigned N; };

extern "C" __global__ void argmax(const float* logits, unsigned* token_id, ArgmaxPush pc) {
    __shared__ float s_val[32];
    __shared__ unsigned s_idx[32];
    unsigned tid = threadIdx.x;
    float best = -3.4e38f; unsigned bidx = 0u;
    for (unsigned i = tid; i < pc.N; i += blockDim.x) {
        float v = logits[i];
        if (v > best) { best = v; bidx = i; }
    }
    unsigned lane = tid & 31u, wid = tid >> 5;
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best, o);
        unsigned oi = __shfl_down_sync(0xffffffffu, bidx, o);
        if (ov > best || (ov == best && oi < bidx)) { best = ov; bidx = oi; }
    }
    if (lane == 0u) { s_val[wid] = best; s_idx[wid] = bidx; }
    __syncthreads();
    if (tid == 0u) {
        float gb = s_val[0]; unsigned gi = s_idx[0];
        unsigned nwarps = (blockDim.x + 31u) >> 5;
        for (unsigned w = 1u; w < nwarps; w++)
            if (s_val[w] > gb || (s_val[w] == gb && s_idx[w] < gi)) { gb = s_val[w]; gi = s_idx[w]; }
        *token_id = gi;
    }
}

struct ArgmaxV2Push { unsigned N, partials; };

extern "C" __global__ void argmax_partials(
    const float* __restrict__ logits, unsigned char* __restrict__ scratch,
    ArgmaxV2Push pc)
{
    __shared__ float s_val[32];
    __shared__ unsigned s_idx[32];
    const unsigned tid = threadIdx.x;
    const unsigned stride = pc.partials * blockDim.x;
    float best = -3.4e38f;
    unsigned bidx = 0u;
    for (unsigned i = blockIdx.x * blockDim.x + tid; i < pc.N; i += stride) {
        const float v = logits[i];
        if (v > best || (v == best && i < bidx)) {
            best = v;
            bidx = i;
        }
    }
    const unsigned lane = tid & 31u, wid = tid >> 5;
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best, o);
        const unsigned oi = __shfl_down_sync(0xffffffffu, bidx, o);
        if (ov > best || (ov == best && oi < bidx)) {
            best = ov;
            bidx = oi;
        }
    }
    if (lane == 0u) {
        s_val[wid] = best;
        s_idx[wid] = bidx;
    }
    __syncthreads();
    if (tid == 0u) {
        float gb = s_val[0];
        unsigned gi = s_idx[0];
        for (unsigned w = 1u; w < 8u; w++) {
            if (s_val[w] > gb || (s_val[w] == gb && s_idx[w] < gi)) {
                gb = s_val[w];
                gi = s_idx[w];
            }
        }
        float* values = (float*)scratch;
        unsigned* indices = (unsigned*)(values + pc.partials);
        values[blockIdx.x] = gb;
        indices[blockIdx.x] = gi;
    }
}

extern "C" __global__ void argmax_finalize(
    const unsigned char* __restrict__ scratch, unsigned* __restrict__ token_id,
    ArgmaxV2Push pc)
{
    __shared__ float s_val[4];
    __shared__ unsigned s_idx[4];
    const float* values = (const float*)scratch;
    const unsigned* indices = (const unsigned*)(values + pc.partials);
    const unsigned tid = threadIdx.x;
    float best = tid < pc.partials ? values[tid] : -3.4e38f;
    unsigned bidx = tid < pc.partials ? indices[tid] : 0u;
    const unsigned lane = tid & 31u, wid = tid >> 5;
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best, o);
        const unsigned oi = __shfl_down_sync(0xffffffffu, bidx, o);
        if (ov > best || (ov == best && oi < bidx)) {
            best = ov;
            bidx = oi;
        }
    }
    if (lane == 0u) {
        s_val[wid] = best;
        s_idx[wid] = bidx;
    }
    __syncthreads();
    if (tid == 0u) {
        float gb = s_val[0];
        unsigned gi = s_idx[0];
        for (unsigned w = 1u; w < 4u; w++) {
            if (s_val[w] > gb || (s_val[w] == gb && s_idx[w] < gi)) {
                gb = s_val[w];
                gi = s_idx[w];
            }
        }
        *token_id = gi;
    }
}

// ---- Exact greedy LM head through a 4-bit pre-pass ----------------------------
// The Q8_0 LM head is the largest single read of a decode step (0.54 GB for
// Qwen4's 248K x 2048 head). For greedy decoding only its argmax is needed, so
// lmq4_pass1 scores every row from a 4-bit copy of the head (318 MB) and
// lmq4_pass2 rescores, with dmmv_q8_0_fast's exact arithmetic, only the rows
// that could still win. Row r of the copy differs from the Q8_0 row by r_r, so
// for an input h
//   |L_r - A_r| <= c_r |h|_2 + e_r |h|_1,
// L_r the logit dmmv_q8_0_fast computes and A_r the pre-pass score: c_r bounds
// the weight difference (Cauchy-Schwarz, |r_r|_2) plus the float rounding of
// L_r, e_r the float rounding of A_r, both with a wide margin. With M the exact
// logit of the pre-pass winner, a row with A_r + bound < M scores strictly below
// that row, so it cannot be the argmax or tie with it; the exact argmax of the
// remaining rows (ties to the lower index, as argmax_partials breaks them) is the
// argmax of the full head. On Qwen4 a median of ~12 rows of 248K are rescored.
//
// The copy keeps rows in groups of 32, a lane per row, so a wave's loads are
// contiguous: entry (g * KB + b) * 32 + lane (KB = K / 32 blocks) holds row
// g * 32 + lane's K-block b as 32 nibbles (byte j of word w: weight 8w + j in
// the low nibble, 8w + 4 + j in the high one) and an f16 pair (d, m), weight =
// d * q + m. rowce[row] = (c_r, e_r).
struct LmQ4Push { unsigned V, K, T; };

// The logit dmmv_q8_0_fast writes for `row` with a 64-thread block, computed by
// one wave: lane l plays threads l and l + 32, and the two wave sums are added
// as zinc_block_reduce_sum adds them. Valid in lane 0.
__device__ __forceinline__ float zinc_lmq4_exact(const unsigned char* a, const float* x, unsigned row, unsigned K, unsigned lane) {
    const unsigned bpr = K >> 5;
    const unsigned char* arow = a + (size_t)row * bpr * 34u;
    float part[2];
#pragma unroll
    for (unsigned h = 0; h < 2u; ++h) {
        float sum = 0.0f;
        for (unsigned b = lane + 32u * h; b < bpr; b += 64u) {
            const unsigned char* blk = arow + (size_t)b * 34u;
            float d = zinc_half_to_float((unsigned short)((unsigned)blk[0] | ((unsigned)blk[1] << 8)));
            const signed char* qs = (const signed char*)(blk + 2);
            const float4* xb = (const float4*)(x + (size_t)b * 32u);
            #pragma unroll
            for (unsigned j = 0; j < 8u; j++) { float4 xx = xb[j]; sum += d * ((float)qs[j*4]*xx.x + (float)qs[j*4+1]*xx.y + (float)qs[j*4+2]*xx.z + (float)qs[j*4+3]*xx.w); }
        }
        part[h] = zinc_warp_reduce_sum(sum);
    }
    return part[0] + part[1];
}

// float -> unsigned with the same order, for a 64-bit (score, row) atomic max.
__device__ __forceinline__ unsigned long long zinc_lmq4_key(float v, unsigned row) {
    unsigned u = __float_as_uint(v);
    u = (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
    return ((unsigned long long)u << 32) | (unsigned long long)(0xFFFFFFFFu - row);
}

// One-time copy of a Q8_0 head [V, K] into the 4-bit layout. grid = ceil(V / 32),
// block = 32; the rows that pad the last group are written as zeros.
extern "C" __global__ void lmq4_quantize(const unsigned char* __restrict__ q8, uint4* __restrict__ nib, unsigned* __restrict__ sc,
                                         float2* __restrict__ rowce, LmQ4Push pc) {
    const unsigned g = blockIdx.x, lane = threadIdx.x, row = g * 32u + lane;
    const unsigned KB = pc.K >> 5;
    float rr = 0.0f, ww = 0.0f, smax = 0.0f;
    for (unsigned b = 0; b < KB; ++b) {
        float w[32];
        if (row < pc.V) {
            const unsigned char* blk = q8 + ((size_t)row * KB + b) * 34u;
            const float d = zinc_half_to_float((unsigned short)((unsigned)blk[0] | ((unsigned)blk[1] << 8)));
#pragma unroll
            for (unsigned k = 0; k < 32u; ++k) w[k] = d * (float)(signed char)blk[2u + k];
        } else {
#pragma unroll
            for (unsigned k = 0; k < 32u; ++k) w[k] = 0.0f;
        }
        float lo = w[0], hi = w[0];
#pragma unroll
        for (unsigned k = 1; k < 32u; ++k) { lo = fminf(lo, w[k]); hi = fmaxf(hi, w[k]); }
        const unsigned short dh = zinc_float_to_half((hi - lo) * (1.0f / 15.0f)), mh = zinc_float_to_half(lo);
        const float dd = zinc_half_to_float(dh), mm = zinc_half_to_float(mh);
        unsigned q[32];
#pragma unroll
        for (unsigned k = 0; k < 32u; ++k) {
            const int v = dd > 0.0f ? (int)rintf((w[k] - mm) / dd) : 0;
            q[k] = (unsigned)min(max(v, 0), 15);
            const float r = w[k] - fmaf(dd, (float)q[k], mm);
            rr = fmaf(r, r, rr);
            ww = fmaf(w[k], w[k], ww);
        }
        unsigned wd[4];
#pragma unroll
        for (unsigned i = 0; i < 4u; ++i) {
            unsigned v = 0;
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j) v |= (q[8u * i + j] | (q[8u * i + 4u + j] << 4)) << (8u * j);
            wd[i] = v;
        }
        const size_t e = ((size_t)g * KB + b) * 32u + lane;
        nib[e] = make_uint4(wd[0], wd[1], wd[2], wd[3]);
        sc[e] = (unsigned)dh | ((unsigned)mh << 16);
        smax = fmaxf(smax, 15.0f * fabsf(dd) + fabsf(mm));
    }
    // c: |r|_2, plus 1e-4 |w|_2 for the rounding of the Q8_0 logit (about 20
    // roundings deep, < 2e-6 |w|_2 |h|_2). e: 1e-4 of the largest |d| * 15 + |m|
    // for the rounding of the pre-pass score (~100 roundings deep, < 6e-6 of it
    // times |h|_1). Both padded by 0.1% for their own rounding.
    rowce[row] = make_float2((sqrtf(rr) + 1e-4f * sqrtf(ww)) * 1.001f, 1e-4f * smax * 1.001f);
}

// Pass 1: A[t * V + row] = the 4-bit score of `row` for token t (t < T <= TMAX),
// and a 64-bit atomic max of (score, row) per token in keys[t]. The block that
// finishes last rescores each token's winner exactly and writes thr[t * 4] = its
// logit M, thr[t * 4 + 1] = |h|_2 and thr[t * 4 + 2] = |h|_1 (both padded by
// 0.1%), then clears keys and the done counter for the next launch.
// grid = ceil(V / 256), block = 256: each wave scores a 32-row group. Every lane
// of a wave reads the same inputs, so they load as wave-uniform values rather
// than through LDS; only each 32-block's input sum is staged.
template <int TMAX>
__device__ __forceinline__ void lmq4_pass1_impl(const uint4* __restrict__ nib, const unsigned* __restrict__ sc,
                                                const float* __restrict__ x, const unsigned char* __restrict__ q8,
                                                float* __restrict__ A, unsigned long long* __restrict__ keys,
                                                unsigned* __restrict__ done, float* __restrict__ thr, LmQ4Push pc) {
    __shared__ float hs[TMAX][64];
    __shared__ float bv[8][TMAX];
    __shared__ unsigned bi[8][TMAX];
    __shared__ bool last;
    const unsigned tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    const unsigned g = blockIdx.x * 8u + wid, row = g * 32u + lane;
    const unsigned KB = pc.K >> 5, T = pc.T;
    const bool live = g * 32u < pc.V;
    for (unsigned i = tid; i < T * KB; i += 256u) {
        const unsigned t = i / KB, b = i % KB;
        const float4* xp = (const float4*)(x + (size_t)t * pc.K + b * 32u);
        float s = 0.0f;
#pragma unroll
        for (unsigned j = 0; j < 8u; ++j) { const float4 v = xp[j]; s += (v.x + v.y) + (v.z + v.w); }
        hs[t][b] = s;
    }
    __syncthreads();
    float acc[TMAX];
#pragma unroll
    for (int t = 0; t < TMAX; ++t) acc[t] = 0.0f;
    if (live) {
        const size_t e0 = (size_t)g * KB * 32u + lane;
        for (unsigned bb = 0; bb < KB; ++bb) {
            const uint4 w4 = nib[e0 + (size_t)bb * 32u];
            const unsigned s2 = sc[e0 + (size_t)bb * 32u];
            const float d = zinc_half_to_float((unsigned short)(s2 & 0xffffu)), m = zinc_half_to_float((unsigned short)(s2 >> 16));
            float q[32];
            const unsigned ws[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
            for (unsigned i = 0; i < 4u; ++i) {
                const unsigned lo = ws[i] & 0x0F0F0F0Fu, hi = (ws[i] >> 4) & 0x0F0F0F0Fu;
#pragma unroll
                for (unsigned j = 0; j < 4u; ++j) {
                    q[8u * i + j] = (float)((lo >> (8u * j)) & 0xffu);
                    q[8u * i + 4u + j] = (float)((hi >> (8u * j)) & 0xffu);
                }
            }
#pragma unroll
            for (int t = 0; t < TMAX; ++t) {
                if (t < (int)T) {
                    const float4* xv = (const float4*)(x + (size_t)t * pc.K + bb * 32u);
                    float s0 = 0.0f, s1 = 0.0f, s2f = 0.0f, s3 = 0.0f;
#pragma unroll
                    for (unsigned j = 0; j < 8u; ++j) {
                        const float4 xx = xv[j];
                        s0 = fmaf(q[4u * j], xx.x, s0);
                        s1 = fmaf(q[4u * j + 1u], xx.y, s1);
                        s2f = fmaf(q[4u * j + 2u], xx.z, s2f);
                        s3 = fmaf(q[4u * j + 3u], xx.w, s3);
                    }
                    acc[t] = fmaf(d, (s0 + s1) + (s2f + s3), fmaf(m, hs[t][bb], acc[t]));
                }
            }
        }
    }
    // Scores, and each token's best row in this block.
#pragma unroll
    for (int t = 0; t < TMAX; ++t) {
        if (t >= (int)T) break;
        float best = (live && row < pc.V) ? acc[t] : -3.4e38f;
        unsigned bidx = row;
        if (live && row < pc.V) A[(size_t)t * pc.V + row] = acc[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, o);
            const unsigned oi = __shfl_xor_sync(0xffffffffu, bidx, o);
            if (ov > best || (ov == best && oi < bidx)) { best = ov; bidx = oi; }
        }
        if (lane == 0u) { bv[wid][t] = best; bi[wid][t] = bidx; }
    }
    __syncthreads();
    if (tid < T) {
        float best = bv[0][tid];
        unsigned bidx = bi[0][tid];
        for (unsigned w = 1; w < 8u; ++w)
            if (bv[w][tid] > best || (bv[w][tid] == best && bi[w][tid] < bidx)) { best = bv[w][tid]; bidx = bi[w][tid]; }
        if (best > -3.4e38f) atomicMax(keys + tid, zinc_lmq4_key(best, bidx));
    }
    __threadfence();
    __syncthreads();
    if (tid == 0u) last = atomicAdd(done, 1u) == gridDim.x - 1u;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (wid < T) {
        const unsigned t = wid;
        const unsigned long long key = atomicMax(keys + t, 0ull);
        const unsigned win = 0xFFFFFFFFu - (unsigned)(key & 0xFFFFFFFFull);
        const float* xt = x + (size_t)t * pc.K;
        const float M = zinc_lmq4_exact(q8, xt, win < pc.V ? win : 0u, pc.K, lane);
        float ss = 0.0f, s1 = 0.0f;
        for (unsigned i = lane; i < pc.K; i += 32u) { const float v = xt[i]; ss = fmaf(v, v, ss); s1 += fabsf(v); }
        ss = zinc_warp_reduce_sum(ss);
        s1 = zinc_warp_reduce_sum(s1);
        if (lane == 0u) {
            thr[t * 4u] = M;
            thr[t * 4u + 1u] = sqrtf(ss) * 1.001f;
            thr[t * 4u + 2u] = s1 * 1.001f;
            keys[t] = 0ull;
        }
    }
    if (tid == 0u) *done = 0u;
}
#define ZINC_LMQ4_PASS1(NAME, TMAX)                                                                                        \
    extern "C" __global__ __launch_bounds__(256) void NAME(const uint4* nib, const unsigned* sc, const float* x,               \
                                                           const unsigned char* q8, float* A, unsigned long long* keys,         \
                                                           unsigned* done, float* thr, LmQ4Push pc) {                           \
        lmq4_pass1_impl<TMAX>(nib, sc, x, q8, A, keys, done, thr, pc);                                                        \
    }
ZINC_LMQ4_PASS1(lmq4_pass1_t1, 1)
ZINC_LMQ4_PASS1(lmq4_pass1_t4, 4)
ZINC_LMQ4_PASS1(lmq4_pass1_t8, 8)

// Pass 2: rows whose score plus bound reaches the token's M are rescored exactly;
// part[(t * gridDim.x + block) * 2] = (value, row) of the block's best (value
// -3.4e38, row ~0 when it has none). grid = ceil(V / 256), block = 256: wave w
// tests 32-row chunk blockIdx.x + gridDim.x * w, then the block's waves share
// the candidates.
extern "C" __global__ __launch_bounds__(256) void lmq4_pass2(const float* __restrict__ A, const float2* __restrict__ rowce,
                                                             const float* __restrict__ thr, const unsigned char* __restrict__ q8,
                                                             const float* __restrict__ x, float* __restrict__ part, LmQ4Push pc) {
    __shared__ unsigned list[8 * 32 * 8];
    __shared__ unsigned n_list;
    __shared__ float bv[8][8];
    __shared__ unsigned bi[8][8];
    const unsigned tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    if (tid == 0u) n_list = 0u;
    __syncthreads();
    const unsigned chunk = blockIdx.x + gridDim.x * wid, row = chunk * 32u + lane;
    if (row < pc.V) {
        const float2 ce = rowce[row];
        for (unsigned t = 0; t < pc.T; ++t) {
            const float a = A[(size_t)t * pc.V + row];
            const float B = fmaf(ce.x, thr[t * 4u + 1u], ce.y * thr[t * 4u + 2u]);
            const float hi = a + B * (1.0f + 0x1p-10f) + (fabsf(a) + B) * 0x1p-20f + 1e-30f;
            if (hi >= thr[t * 4u]) list[atomicAdd(&n_list, 1u)] = (t << 24) | row;
        }
    }
    __syncthreads();
    const unsigned n = n_list;
    float best[8];
    unsigned bidx[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) { best[t] = -3.4e38f; bidx[t] = 0xFFFFFFFFu; }
    for (unsigned i = wid; i < n; i += 8u) {
        const unsigned c = list[i], t = c >> 24, r = c & 0xFFFFFFu;
        const float v = zinc_lmq4_exact(q8, x + (size_t)t * pc.K, r, pc.K, lane);
#pragma unroll
        for (int u = 0; u < 8; ++u)
            if ((unsigned)u == t && (v > best[u] || (v == best[u] && r < bidx[u]))) { best[u] = v; bidx[u] = r; }
    }
    if (lane == 0u) {
#pragma unroll
        for (int t = 0; t < 8; ++t) { bv[wid][t] = best[t]; bi[wid][t] = bidx[t]; }
    }
    __syncthreads();
    if (tid < pc.T) {
        float b = bv[0][tid];
        unsigned bx = bi[0][tid];
        for (unsigned w = 1; w < 8u; ++w)
            if (bv[w][tid] > b || (bv[w][tid] == b && bi[w][tid] < bx)) { b = bv[w][tid]; bx = bi[w][tid]; }
        float* p = part + ((size_t)tid * gridDim.x + blockIdx.x) * 2u;
        p[0] = b;
        p[1] = __uint_as_float(bx);
    }
}

// The argmax of each token from pass 2's `nb` partials. grid = T, block = 256.
struct LmQ4FinalPush { unsigned nb; };
extern "C" __global__ __launch_bounds__(256) void lmq4_finalize(const float* __restrict__ part, unsigned* __restrict__ out, LmQ4FinalPush pc) {
    __shared__ float sv[8];
    __shared__ unsigned si[8];
    const unsigned t = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    float best = -3.4e38f;
    unsigned bidx = 0xFFFFFFFFu;
    for (unsigned i = tid; i < pc.nb; i += 256u) {
        const float* p = part + ((size_t)t * pc.nb + i) * 2u;
        const float v = p[0];
        const unsigned r = __float_as_uint(p[1]);
        if (v > best || (v == best && r < bidx)) { best = v; bidx = r; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, o);
        const unsigned oi = __shfl_xor_sync(0xffffffffu, bidx, o);
        if (ov > best || (ov == best && oi < bidx)) { best = ov; bidx = oi; }
    }
    if (lane == 0u) { sv[wid] = best; si[wid] = bidx; }
    __syncthreads();
    if (tid == 0u) {
        for (unsigned w = 1; w < 8u; ++w)
            if (sv[w] > best || (sv[w] == best && si[w] < bidx)) { best = sv[w]; bidx = si[w]; }
        // Only reached with no candidate at all (a non-finite logit); 0 as argmax_partials would.
        out[t] = bidx == 0xFFFFFFFFu ? 0u : bidx;
    }
}

// ---- Sampling through the 4-bit pre-pass --------------------------------------
// Sampling with temperature tau and top-k k (<= 128, then top-p) can only pick
// one of the exact top k rows, and a row `margin` = tau * 30 below the best is
// less than e^-30 as likely as it. With a repetition penalty and n tokens
// already generated, the host passes k + n as k and n + 1 as `anchor`: the
// penalty only lowers seen rows, so the penalized top k lies within the top
// k + n, and the penalized best is at least the (n + 1)-th logit. Without one,
// anchor is 1. Pass 1 runs unchanged and leaves the scores A, the norms
// behind each row's bound and M, the exact logit of the pre-pass winner.
// Then, for each token:
//   lmq4_sample_bound  the largest lower bound A_r - bound_r of each 256-row
//                      group (the bound is pass 2's, mirrored) and its row;
//   lmq4_sample_tau    sorts the groups by that bound and rescores exactly the
//                      best row of each of the first k groups. Those are k
//                      distinct rows, so the k-th largest logit is at least
//                      the least of their logits, e_k, and the anchor-th at
//                      least e_anchor, the least of the first anchor. The 4-bit
//                      error leaves these rows close to the true top k, which
//                      makes the bound nearly tight. The threshold is
//                      max(e_k, e_anchor - margin), with M for e_1;
//   lmq4_sample_cand   rescores, with pass 2's exact arithmetic, every row whose
//                      upper bound reaches the threshold and stores (logit, row).
//                      A row whose upper bound falls below it is neither in the
//                      top k nor within the margin of the anchor;
//   lmq4_sample_select finds the exact k-th and anchor-th largest of those
//                      logits and lists the rows at or above
//                      max(v_k, v_anchor - margin): about k rows, which the
//                      host samples from (src/compute/candidate_sampler.zig).
//                      A list past its capacity still counts every row, so the
//                      host can tell.
struct LmQ4SamplePush { unsigned V, K, T, k, cap; float margin; unsigned anchor; };

// grid = ceil(V / 256), block = 256. gmax[t * gridDim.x + group] and the row
// that holds it, garg[t * gridDim.x + group].
extern "C" __global__ __launch_bounds__(256) void lmq4_sample_bound(const float* __restrict__ A, const float2* __restrict__ rowce,
                                                                    const float* __restrict__ thr, float* __restrict__ gmax,
                                                                    unsigned* __restrict__ garg, LmQ4SamplePush pc) {
    __shared__ float wmax[8];
    __shared__ unsigned warg[8];
    const unsigned tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    const unsigned row = blockIdx.x * 256u + tid;
    const float2 ce = row < pc.V ? rowce[row] : make_float2(0.0f, 0.0f);
    for (unsigned t = 0; t < pc.T; ++t) {
        float lo = -3.4e38f;
        if (row < pc.V) {
            const float a = A[(size_t)t * pc.V + row];
            const float B = fmaf(ce.x, thr[t * 4u + 1u], ce.y * thr[t * 4u + 2u]);
            lo = a - (B * (1.0f + 0x1p-10f) + (fabsf(a) + B) * 0x1p-20f + 1e-30f);
        }
        unsigned at = row < pc.V ? row : blockIdx.x * 256u;
        for (unsigned off = 16u; off > 0u; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, lo, off);
            const unsigned oa = __shfl_xor_sync(0xffffffffu, at, off);
            if (ov > lo || (ov == lo && oa < at)) {
                lo = ov;
                at = oa;
            }
        }
        if (lane == 0u) {
            wmax[wid] = lo;
            warg[wid] = at;
        }
        __syncthreads();
        if (tid == 0u) {
            float m = wmax[0];
            unsigned r = warg[0];
            for (unsigned w = 1; w < 8u; ++w)
                if (wmax[w] > m || (wmax[w] == m && warg[w] < r)) {
                    m = wmax[w];
                    r = warg[w];
                }
            gmax[(size_t)t * gridDim.x + blockIdx.x] = m;
            garg[(size_t)t * gridDim.x + blockIdx.x] = r;
        }
        __syncthreads();
    }
}

// grid = T, block = 1024. Sorts up to 4,096 group maxima (V <= 1,048,576).
// A rank past the number of groups (or past 4,096 groups) gives that term no
// bound, which keeps more rows, never fewer. Also clears the token's counts.
extern "C" __global__ __launch_bounds__(1024) void lmq4_sample_tau(const float* __restrict__ gmax, const unsigned* __restrict__ garg,
                                                                   const float* __restrict__ thr, const unsigned char* __restrict__ q8,
                                                                   const float* __restrict__ x, float* __restrict__ tau,
                                                                   unsigned* __restrict__ count, unsigned* __restrict__ listed,
                                                                   LmQ4SamplePush pc) {
    __shared__ float s[4096];
    __shared__ unsigned g[4096];
    const unsigned t = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    const unsigned nb = (pc.V + 255u) / 256u;
    float vk = -3.4e38f, va = pc.anchor <= 1u ? thr[t * 4u] : -3.4e38f;
    const bool use_k = pc.k >= 1u && pc.k <= nb, use_anchor = pc.anchor > 1u && pc.anchor <= nb;
    if (nb <= 4096u && (use_k || use_anchor)) {
        for (unsigned i = tid; i < 4096u; i += 1024u) {
            s[i] = i < nb ? gmax[(size_t)t * nb + i] : -3.4e38f;
            g[i] = i;
        }
        __syncthreads();
        // Bitonic sort into descending order.
        for (unsigned size = 2u; size <= 4096u; size <<= 1) {
            for (unsigned stride = size >> 1; stride > 0u; stride >>= 1) {
                for (unsigned i = tid; i < 2048u; i += 1024u) {
                    const unsigned lo = 2u * i - (i & (stride - 1u)), hi = lo + stride;
                    const bool desc = (lo & size) == 0u;
                    const float a = s[lo], b = s[hi];
                    if (desc ? (a < b) : (a > b)) {
                        s[lo] = b;
                        s[hi] = a;
                        const unsigned ga = g[lo];
                        g[lo] = g[hi];
                        g[hi] = ga;
                    }
                }
                __syncthreads();
            }
        }
        // The exact logits of the best rows of the first k groups, in place.
        const unsigned kk = use_k ? pc.k : pc.anchor;
        for (unsigned i = wid; i < kk; i += 32u) {
            const float e = zinc_lmq4_exact(q8, x + (size_t)t * pc.K, garg[(size_t)t * nb + g[i]], pc.K, lane);
            if (lane == 0u) s[i] = e;
        }
        __syncthreads();
        if (tid == 0u) {
            float least = 3.4e38f;
            for (unsigned i = 0; i < kk; ++i) {
                least = fminf(least, s[i]);
                if (use_anchor && i + 1u == pc.anchor) va = least;
                if (use_k && i + 1u == pc.k) vk = least;
            }
        }
    }
    if (tid == 0u) {
        tau[t] = fmaxf(vk, va - pc.margin);
        count[t] = 0u;
        listed[t] = 0u;
    }
}

// grid = ceil(V / 256), block = 256, laid out as pass 2. all[(t * V + i) * 2]
// = (logit, row as bits) for i < count[t], the token's rescored rows.
extern "C" __global__ __launch_bounds__(256) void lmq4_sample_cand(const float* __restrict__ A, const float2* __restrict__ rowce,
                                                                   const float* __restrict__ thr, const float* __restrict__ tau,
                                                                   const unsigned char* __restrict__ q8, const float* __restrict__ x,
                                                                   float* __restrict__ all, unsigned* __restrict__ count,
                                                                   LmQ4SamplePush pc) {
    __shared__ unsigned list[8 * 32 * 8];
    __shared__ unsigned n_list;
    const unsigned tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    if (tid == 0u) n_list = 0u;
    __syncthreads();
    const unsigned chunk = blockIdx.x + gridDim.x * wid, row = chunk * 32u + lane;
    if (row < pc.V) {
        const float2 ce = rowce[row];
        for (unsigned t = 0; t < pc.T; ++t) {
            const float a = A[(size_t)t * pc.V + row];
            const float B = fmaf(ce.x, thr[t * 4u + 1u], ce.y * thr[t * 4u + 2u]);
            const float hi = a + B * (1.0f + 0x1p-10f) + (fabsf(a) + B) * 0x1p-20f + 1e-30f;
            if (hi >= tau[t]) list[atomicAdd(&n_list, 1u)] = (t << 24) | row;
        }
    }
    __syncthreads();
    const unsigned n = n_list;
    for (unsigned i = wid; i < n; i += 8u) {
        const unsigned c = list[i], t = c >> 24, r = c & 0xFFFFFFu;
        const float v = zinc_lmq4_exact(q8, x + (size_t)t * pc.K, r, pc.K, lane);
        if (lane == 0u) {
            const unsigned at = atomicAdd(count + t, 1u);
            float* p = all + ((size_t)t * pc.V + at) * 2u;
            p[0] = v;
            p[1] = __uint_as_float(r);
        }
    }
}

// Order-preserving key of a float: a larger float has a larger key, and NaN
// the smallest, so it never ranks.
__device__ __forceinline__ unsigned zinc_sample_key(float v) {
    const unsigned b = __float_as_uint(v);
    if (v != v) return 0u;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ float zinc_sample_unkey(unsigned k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k);
}

// grid = T, block = 1024. Radix-selects, a byte at a time from the top, the
// exact k-th and anchor-th largest of the token's count[t] rescored logits
// (ranks clamp to count[t]), then appends every rescored row at or above
// max(v_k, v_anchor - margin) to cand[(t * cap + i) * 2]. listed[t] counts
// every such row, past cap too.
extern "C" __global__ __launch_bounds__(1024) void lmq4_sample_select(const float* __restrict__ all,
                                                                      const unsigned* __restrict__ count,
                                                                      float* __restrict__ cand, unsigned* __restrict__ listed,
                                                                      LmQ4SamplePush pc) {
    __shared__ unsigned hist[2][256];
    __shared__ unsigned prefix[2], rank[2];
    __shared__ float floor_value;
    const unsigned t = blockIdx.x, tid = threadIdx.x;
    const unsigned n = min(count[t], pc.V);
    if (n == 0u) return;
    const float* src = all + (size_t)t * pc.V * 2u;
    if (tid < 2u) {
        prefix[tid] = 0u;
        rank[tid] = min(max(tid == 0u ? pc.k : pc.anchor, 1u), n);
    }
    unsigned mask = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (unsigned i = tid; i < 512u; i += 1024u) hist[i >> 8][i & 255u] = 0u;
        __syncthreads();
        const unsigned p0 = prefix[0], p1 = prefix[1];
        for (unsigned i = tid; i < n; i += 1024u) {
            const unsigned key = zinc_sample_key(src[2u * i]);
            const unsigned digit = (key >> shift) & 255u;
            if ((key & mask) == p0) atomicAdd(&hist[0][digit], 1u);
            if ((key & mask) == p1) atomicAdd(&hist[1][digit], 1u);
        }
        __syncthreads();
        if (tid < 2u) {
            unsigned seen = 0u;
            for (int d = 255; d >= 0; --d) {
                const unsigned h = hist[tid][d];
                if (seen + h >= rank[tid]) {
                    prefix[tid] |= (unsigned)d << shift;
                    rank[tid] -= seen;
                    break;
                }
                seen += h;
            }
        }
        mask |= 255u << shift;
        __syncthreads();
    }
    if (tid == 0u) floor_value = fmaxf(zinc_sample_unkey(prefix[0]), zinc_sample_unkey(prefix[1]) - pc.margin);
    __syncthreads();
    const float lo = floor_value;
    for (unsigned i = tid; i < n; i += 1024u) {
        const float v = src[2u * i];
        if (v >= lo) {
            const unsigned at = atomicAdd(listed + t, 1u);
            if (at < pc.cap) {
                float* p = cand + ((size_t)t * pc.cap + at) * 2u;
                p[0] = v;
                p[1] = src[2u * i + 1u];
            }
        }
    }
}

// ---- embed_lookup_q4k (Effort 25 cycle 5: GPU-side embedding dequant) -------
// Dequantize one Q4_K row of token_embd.weight (the row for token `tok[0]`) into
// out[0..K], replacing the per-token CPU dequant + full-row H2D with a GPU
// dispatch reading the token id from a tiny device buffer (so it captures as the
// decode graph's first node). Bit-identical math to the CPU `dequantRow` Q4_K
// path: 144-byte superblocks, d/dmin f16, 12 scale bytes, 128 quant bytes;
// per 256-block output order [g0_lo32, g0_hi32, g1_lo32, ...], value =
// (d*sc) * nibble - (dmin*m), scale sub-index = 2*group + half (low/high nibble).
// Grid: one block per superblock (K/256). Block: 256 threads, one output each.
struct EmbedPush { unsigned K; unsigned vocab; };

extern "C" __global__ void embed_lookup_q4k(const unsigned char* W,
                                            const unsigned* tok, float* out,
                                            EmbedPush pc) {
    // grid.y rows: row r embeds tok[r] into out[r * K ..] (decode uses one row).
    unsigned t = tok[blockIdx.y];
    out += (size_t)blockIdx.y * pc.K;
    unsigned vmax = pc.vocab ? pc.vocab - 1u : 0u;
    if (t > vmax) t = vmax;
    unsigned nsb = pc.K >> 8;          // superblocks per row (K / 256)
    unsigned sb = blockIdx.x;
    if (sb >= nsb) return;
    const unsigned char* blk = W + ((size_t)t * nsb + sb) * 144u;
    float d = zinc_half_to_float(*(const unsigned short*)(blk + 0));
    float dmin = zinc_half_to_float(*(const unsigned short*)(blk + 2));
    const unsigned char* scales = blk + 4;
    const unsigned char* qs = blk + 16;
    unsigned idx = threadIdx.x;        // 0..255 output element within the superblock
    if (idx >= 256u) return;
    unsigned g = idx >> 6;             // group 0..3 (each 64 outputs)
    unsigned h = (idx >> 5) & 1u;      // 0 = low nibble half, 1 = high nibble half
    unsigned l = idx & 31u;
    unsigned char sc, m;
    zinc_q4k_scale_min((int)(2u * g + h), scales, &sc, &m);
    unsigned char qb = qs[g * 32u + l];
    unsigned nib = (h == 0u) ? (qb & 0xFu) : (unsigned)(qb >> 4);
    out[sb * 256u + idx] = (d * (float)sc) * (float)nib - (dmin * (float)m);
}

// Dequantize Q8_0 rows of token_embd.weight: row r embeds tok[r] into
// out[r * K ..]. The CPU dequantRow math (int8 times the f16 block scale), so
// the rows are bit-identical. Grid (ceil(K / 256), rows), 256 threads.
extern "C" __global__ void embed_lookup_q8_0(const unsigned char* W,
                                             const unsigned* tok, float* out,
                                             EmbedPush pc) {
    unsigned t = tok[blockIdx.y];
    const unsigned vmax = pc.vocab ? pc.vocab - 1u : 0u;
    if (t > vmax) t = vmax;
    const unsigned i = blockIdx.x * 256u + threadIdx.x;
    if (i >= pc.K) return;
    const unsigned char* blk = W + ((size_t)t * (pc.K >> 5) + (i >> 5)) * 34u;
    const float d = zinc_half_to_float(*(const unsigned short*)blk);
    out[(size_t)blockIdx.y * pc.K + i] = (float)(signed char)blk[2u + (i & 31u)] * d;
}

// ---- moe_weighted_acc (port of moe_weighted_acc.comp) -----------------------
// a[i] += sum_j weight_j * b[j*src_stride + i]. Weights from the softmax_topk
// routing buffer (routing[n_used .. 2*n_used-1], as float bits).
struct MoeAccPush { unsigned N, n_used, src_stride; };

extern "C" __global__ void moe_weighted_acc(float* a, const float* b, const unsigned* routing, MoeAccPush pc) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pc.N) return;
    float sum = 0.0f;
    for (unsigned j = 0; j < pc.n_used; j++) {
        float w = __uint_as_float(routing[pc.n_used + j]);
        sum += w * b[(size_t)j * pc.src_stride + i];
    }
    a[i] += sum;
}

// ---- moe_weighted_acc_scaled (gemma4 batched MoE, GPU-side down scale) -------
// Same weighted combine as moe_weighted_acc, but folds the per-expert down scale
// (ffn_down_exps.scale[id]) into the weight GPU-side: w_j = weight_j * escale[id_j].
// id_j = routing[j], weight_j = routing[n_used+j]. This removes the per-layer host
// readback gemma previously used to fold the scale into the router weights, so the
// whole batched MoE block can run async on the stream (GPU stays at boost).
extern "C" __global__ void moe_weighted_acc_scaled(float* a, const float* b, const unsigned* routing, const float* escale, MoeAccPush pc) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pc.N) return;
    float sum = 0.0f;
    for (unsigned j = 0; j < pc.n_used; j++) {
        float w = __uint_as_float(routing[pc.n_used + j]) * escale[routing[j]];
        sum += w * b[(size_t)j * pc.src_stride + i];
    }
    a[i] += sum;
}

// ---- moe_weighted_acc_scaled_batched (gemma4-MoE prefill combine, all T) -----
// Token-batched twin of moe_weighted_acc_scaled (Effort 24 cycle 9): one launch
// (grid.y = T) does the routed-expert weighted combine for every prompt token.
// Block (blockIdx.x → output channel i, blockIdx.y → token t) reads token t's own
// accumulator slice a[t*a_tok_stride], down slice b[t*b_tok_stride], and routing
// row routing[t*routing_stride] — so the per-(t,i) math is byte-for-byte the
// single-token kernel's (same j-loop, same FMA order, same GPU-side down scale).
struct MoeAccBatchPush { unsigned N, n_used, src_stride, a_tok_stride, b_tok_stride, routing_stride; };
extern "C" __global__ void moe_weighted_acc_scaled_batched(float* a, const float* b, const unsigned* routing, const float* escale, MoeAccBatchPush pc) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pc.N) return;
    unsigned t = blockIdx.y;
    float* at = a + (size_t)t * pc.a_tok_stride;
    const float* bt = b + (size_t)t * pc.b_tok_stride;
    const unsigned* rt = routing + (size_t)t * pc.routing_stride;
    float sum = 0.0f;
    for (unsigned j = 0; j < pc.n_used; j++) {
        float w = __uint_as_float(rt[pc.n_used + j]) * escale[rt[j]];
        sum += w * bt[(size_t)j * pc.src_stride + i];
    }
    at[i] += sum;
}

// ---- ssm_conv1d (port of ssm_conv1d.comp) -----------------------------------
// Depthwise causal 1D conv (d_conv taps) + SiLU, via a circular state buffer.
// One thread per channel. Updates `state` in place (writes current_input into
// the state_offset slot). conv_kernel is f16 or f32 per kernel_is_f16.
struct ConvPush { unsigned conv_channels, d_conv, kernel_is_f16, state_offset; };

extern "C" __global__ void ssm_conv1d(const float* current_input, const unsigned char* conv_kernel,
                                      float* state, float* out_data, ConvPush pc) {
    unsigned ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= pc.conv_channels) return;
    unsigned d_conv_1 = pc.d_conv - 1u;
    float ci = current_input[ch];
    float sum = 0.0f;
    for (unsigned ki = 0; ki < pc.d_conv; ki++) {
        unsigned k_idx = ch * pc.d_conv + ki;
        float kw = (pc.kernel_is_f16 != 0u)
                       ? zinc_half_to_float(((const unsigned short*)conv_kernel)[k_idx])
                       : ((const float*)conv_kernel)[k_idx];
        float sv;
        if (ki < d_conv_1) {
            unsigned slot = pc.state_offset + ki;
            if (slot >= d_conv_1) slot -= d_conv_1;
            sv = state[(size_t)slot * pc.conv_channels + ch];
        } else {
            sv = ci;
        }
        sum += kw * sv;
    }
    out_data[ch] = sum / (1.0f + expf(-sum));            // SiLU
    state[(size_t)pc.state_offset * pc.conv_channels + ch] = ci;
}

// Decode fusion for the Qwen gated-delta-net path. The scan preparation needs
// every convolution result before it can normalize Q/K, but a single workgroup
// can produce one complete Q/K group, perform the identical reductions, and
// activate that group's alpha/beta scalars. The same grid also covers V. This
// preserves the standalone math while removing one launch and a Q/K round trip
// for every SSM layer.
struct ConvPreparePush {
    unsigned conv_channels, d_conv, kernel_is_f16, state_offset;
    unsigned dt_rank, d_inner, d_state, n_group;
    unsigned ssm_a_is_f16, dt_bias_is_f16;
};

__device__ __forceinline__ float zinc_ssm_conv_silu(
    unsigned ch, const float* current_input, const unsigned char* conv_kernel,
    float* state, ConvPreparePush pc)
{
    const unsigned d_conv_1 = pc.d_conv - 1u;
    const float ci = current_input[ch];
    float sum = 0.0f;
    #pragma unroll
    for (unsigned ki = 0u; ki < pc.d_conv; ++ki) {
        const unsigned k_idx = ch * pc.d_conv + ki;
        const float kw = pc.kernel_is_f16 != 0u
            ? zinc_half_to_float(((const unsigned short*)conv_kernel)[k_idx])
            : ((const float*)conv_kernel)[k_idx];
        float sv = ci;
        if (ki < d_conv_1) {
            unsigned slot = pc.state_offset + ki;
            if (slot >= d_conv_1) slot -= d_conv_1;
            sv = state[(size_t)slot * pc.conv_channels + ch];
        }
        sum += kw * sv;
    }
    state[(size_t)pc.state_offset * pc.conv_channels + ch] = ci;
    return sum / (1.0f + expf(-sum));
}

extern "C" __global__ void ssm_conv1d_prepare(
    const float* __restrict__ current_input,
    const unsigned char* __restrict__ conv_kernel,
    float* __restrict__ state, float* __restrict__ out_data,
    const unsigned char* __restrict__ dt_bias,
    float* __restrict__ alpha, float* __restrict__ beta,
    const unsigned char* __restrict__ ssm_a, ConvPreparePush pc)
{
    const unsigned group = blockIdx.x;
    const unsigned lane = threadIdx.x;
    const unsigned qk_dim = pc.d_state * pc.n_group;

    if (group < pc.n_group) {
        const unsigned q_ch = group * pc.d_state + lane;
        const unsigned k_ch = qk_dim + group * pc.d_state + lane;
        const float q_val = lane < pc.d_state
            ? zinc_ssm_conv_silu(q_ch, current_input, conv_kernel, state, pc)
            : 0.0f;
        const float k_val = lane < pc.d_state
            ? zinc_ssm_conv_silu(k_ch, current_input, conv_kernel, state, pc)
            : 0.0f;
        const float sumq = zinc_block_reduce_sum_all(q_val * q_val);
        const float sumk = zinc_block_reduce_sum_all(k_val * k_val);
        const float q_rinv = rsqrtf(fmaxf(sumq, 1e-12f)) / sqrtf((float)pc.d_state);
        const float k_rinv = rsqrtf(fmaxf(sumk, 1e-12f));
        if (lane < pc.d_state) {
            out_data[q_ch] = q_val * q_rinv;
            out_data[k_ch] = k_val * k_rinv;
        }

        if (lane == 0u) {
            for (unsigned h = group; h < pc.dt_rank; h += pc.n_group) {
                const float dt_bias_val = pc.dt_bias_is_f16 != 0u
                    ? zinc_half_to_float(((const unsigned short*)dt_bias)[h])
                    : ((const float*)dt_bias)[h];
                const float ssm_a_val = pc.ssm_a_is_f16 != 0u
                    ? zinc_half_to_float(((const unsigned short*)ssm_a)[h])
                    : ((const float*)ssm_a)[h];
                const float sp = logf(1.0f + expf(alpha[h] + dt_bias_val));
                alpha[h] = expf(sp * ssm_a_val);
                beta[h] = 1.0f / (1.0f + expf(-beta[h]));
            }
        }
    }

    const unsigned v = group * blockDim.x + lane;
    if (v < pc.d_inner) {
        const unsigned v_ch = 2u * qk_dim + v;
        out_data[v_ch] = zinc_ssm_conv_silu(v_ch, current_input, conv_kernel, state, pc);
    }
}

// Qwen4 SSM step for one to a few tokens in one launch: ssm_conv1d_prepare,
// the ssm_delta_net_regs2 scan and ssm_gated_norm for the two heads that share
// a Q/K group, token after token. Each launch boundary costs ~3 us on the
// R9700, more than any of those kernels' own work at decode sizes, and a
// block owning a whole group also owns every convolution channel it reads,
// so the ring-buffer update needs no cross-block ordering. Every value is
// computed with the arithmetic and reduction trees of the kernels it
// replaces, so the results are bit-identical; the intermediates (conv_out,
// transformed alpha/beta, the scan output) stay in LDS and the recurrent
// state stays in registers across the tokens. Token t reads its inputs at
// rows of conv_channels (qkv), dt_rank (alpha, beta) and d_inner (z, out),
// and convolves at ring slot (state_offset + t) % (d_conv - 1).
// grid = n_group, block = 512: threads 0-127 own the group's Q channels,
// 128-255 its K channels, 256-511 the V channels of heads g and g + n_group.
// Requires d_state == head_v_dim == 128 and dt_rank == 2 * n_group.
// ssm_decode_fused_history also keeps, after every token but the last, the
// convolution ring (conv_hist*) and the recurrent state (state_hist*) for a
// speculative verify to roll back to, as the *_history kernels do.
// ssm_decode_fused_pp keeps the rings too, but for the recurrent state only
// what each token's update used (`vec`, see ssm_state_rollback), and writes
// the final state to state_out, leaving the state before the launch in place.
struct SsmDecodeFusedPush {
    unsigned conv_channels, d_conv, kernel_is_f16, state_offset;
    unsigned dt_rank, d_inner, d_state, n_group;
    unsigned ssm_a_is_f16, dt_bias_is_f16, gn_flags, n_tok;
};

__device__ __forceinline__ float zinc_ssm_gdn_gate(float z, unsigned flags) {
    return (flags & 2u) != 0u ? 1.0f / (1.0f + expf(-z)) : z / (1.0f + expf(-z));
}

// MODE 0: decode. 1: keep the state after each token but the last in
// state_hist. 2: keep each such token's update vectors in vec (stride
// zinc_ssm_vec_stride) and write the final state to state_out.
// PF (d_conv == 4; gn_flags bit 2 in the kernels below): the scan issues its
// global loads ahead of the values' use, which the plain path waits on token
// after token: the next token's input during this one, alpha, beta and z at
// the token's start, the conv taps, dt bias, A and norm weight once. The
// thread's three conv ring values stay in registers (the ring in global
// memory still gets every write), so a token no longer reads back what the
// previous one stored. The arithmetic is unchanged, value for value.
__device__ __forceinline__ unsigned zinc_ssm_vec_stride(unsigned n_group) { return 3u * n_group * 128u + 2u * n_group; }

template <int MODE, bool PF = false, bool NT = false>
__device__ __forceinline__ void ssm_decode_fused_impl(
    const float* __restrict__ current_input, const unsigned char* __restrict__ conv_kernel,
    float* __restrict__ conv_state, const unsigned char* __restrict__ dt_bias,
    const float* __restrict__ alpha, const float* __restrict__ beta, const unsigned char* __restrict__ ssm_a,
    float* __restrict__ state, const float* __restrict__ z, const float* __restrict__ norm_weight,
    float* __restrict__ out, float* const* conv_hist, float* const* state_hist, SsmDecodeFusedPush pc,
    float* state_out = nullptr, float* __restrict__ vec = nullptr)
{
    constexpr unsigned D = 128u, RPL = 64u;
    __shared__ __align__(16) float qk[2u * D]; // normalized Q, then K
    __shared__ float vv[2u * D];
    __shared__ float ob[2u * D];
    __shared__ float red[16];
    __shared__ float tot[4];
    __shared__ float gb[4];
    const unsigned g = blockIdx.x, t = threadIdx.x, lane = t & 31u, wid = t >> 5;
    const unsigned qk_dim = D * pc.n_group;
    ConvPreparePush cp = {pc.conv_channels, pc.d_conv, pc.kernel_is_f16, pc.state_offset,
                          pc.dt_rank, pc.d_inner, pc.d_state, pc.n_group, pc.ssm_a_is_f16, pc.dt_bias_is_f16};
    const unsigned ch = t < 2u * D ? (t < D ? g * D + t : qk_dim + g * D + (t - D))
                                   : 2u * qk_dim + (t < 3u * D ? g * D + (t - 2u * D) : (g + pc.n_group) * D + (t - 3u * D));
    // This thread's slice of the recurrent state: two lanes per column.
    const unsigned hh = t >> 8, col = (t & 255u) >> 1, sub = t & 1u;
    float* srow = state + ((size_t)(g + hh * pc.n_group) * D + col) * D + sub * RPL;
    // PF: the conv taps and ring (oldest first), the first token's input, the
    // gate's per-head constants and the norm weight, ahead of the state load.
    float cw[4] = {0.f, 0.f, 0.f, 0.f}, ring0 = 0.f, ring1 = 0.f, ring2 = 0.f, ci_next = 0.f;
    float dt_bias_pf = 0.f, ssm_a_pf = 0.f, nw_pf = 0.f;
    const unsigned gh = g + (t == 0u ? 0u : pc.n_group);
    const unsigned g_oh = t >> 7, g_i = t & 127u, g_base = (g + g_oh * pc.n_group) * D;
    if constexpr (PF) {
#pragma unroll
        for (unsigned ki = 0; ki < 4u; ++ki) {
            const unsigned k_idx = ch * 4u + ki;
            cw[ki] = pc.kernel_is_f16 != 0u ? zinc_half_to_float(((const unsigned short*)conv_kernel)[k_idx])
                                            : ((const float*)conv_kernel)[k_idx];
        }
        const unsigned o0 = pc.state_offset, o1 = o0 + 1u >= 3u ? o0 - 2u : o0 + 1u, o2 = o0 + 2u >= 3u ? o0 - 1u : o0 + 2u;
        ring0 = conv_state[(size_t)o0 * pc.conv_channels + ch];
        ring1 = conv_state[(size_t)o1 * pc.conv_channels + ch];
        ring2 = conv_state[(size_t)o2 * pc.conv_channels + ch];
        ci_next = current_input[ch];
        if (t == 0u || t == 32u) {
            dt_bias_pf = pc.dt_bias_is_f16 != 0u ? zinc_half_to_float(((const unsigned short*)dt_bias)[gh])
                                                 : ((const float*)dt_bias)[gh];
            ssm_a_pf = pc.ssm_a_is_f16 != 0u ? zinc_half_to_float(((const unsigned short*)ssm_a)[gh])
                                             : ((const float*)ssm_a)[gh];
        }
        if (t < 2u * D) nw_pf = norm_weight[((pc.gn_flags & 1u) != 0u) ? (g_base + g_i) : (g_i % pc.d_state)];
    }
    float s[RPL];
#pragma unroll
    for (unsigned r = 0; r < RPL; r += 4u) {
        const float4 v4 = *(const float4*)(srow + r);
        s[r] = v4.x; s[r + 1u] = v4.y; s[r + 2u] = v4.z; s[r + 3u] = v4.w;
    }

    for (unsigned tok = 0; tok < pc.n_tok; ++tok) {
        // ssm_conv1d_prepare: convolution + SiLU of this thread's channel.
        float val;
        float alpha_pf = 0.f, beta_pf = 0.f, z_pf = 0.f;
        if constexpr (PF) {
            const float ci = ci_next;
            if (tok + 1u < pc.n_tok) ci_next = current_input[(size_t)(tok + 1u) * pc.conv_channels + ch];
            if (t == 0u || t == 32u) {
                alpha_pf = alpha[(size_t)tok * pc.dt_rank + gh];
                beta_pf = beta[(size_t)tok * pc.dt_rank + gh];
            }
            if (t < 2u * D) z_pf = z[(size_t)tok * pc.d_inner + g_base + g_i];
            // zinc_ssm_conv_silu's taps in its order, the ring from registers.
            float sum = 0.0f;
            sum += cw[0] * ring0;
            sum += cw[1] * ring1;
            sum += cw[2] * ring2;
            sum += cw[3] * ci;
            conv_state[(size_t)cp.state_offset * pc.conv_channels + ch] = ci;
            val = sum / (1.0f + expf(-sum));
            ring0 = ring1;
            ring1 = ring2;
            ring2 = ci;
        } else {
            val = zinc_ssm_conv_silu(ch, current_input + (size_t)tok * pc.conv_channels, conv_kernel, conv_state, cp);
        }
        cp.state_offset = cp.state_offset + 1u == pc.d_conv - 1u ? 0u : cp.state_offset + 1u;
        const bool keep = MODE != 0 && tok + 1u < pc.n_tok;
        float* const tv = MODE == 2 ? vec + (size_t)tok * zinc_ssm_vec_stride(pc.n_group) : nullptr;
        if (keep) {
            float* ring = conv_hist[tok];
            if constexpr (PF) {
                // The ring after this token, oldest first from the new offset.
                const unsigned o0 = cp.state_offset, o1 = o0 + 1u >= 3u ? o0 - 2u : o0 + 1u, o2 = o0 + 2u >= 3u ? o0 - 1u : o0 + 2u;
                ring[(size_t)o0 * pc.conv_channels + ch] = ring0;
                ring[(size_t)o1 * pc.conv_channels + ch] = ring1;
                ring[(size_t)o2 * pc.conv_channels + ch] = ring2;
            } else {
                for (unsigned slot = 0; slot + 1u < pc.d_conv; ++slot) {
                    const size_t i = (size_t)slot * pc.conv_channels + ch;
                    ring[i] = conv_state[i];
                }
            }
        }
        // Q and K sums of squares: zinc_block_reduce_sum_all over each 128-thread half.
        {
            const float w = zinc_warp_reduce_sum(val * val);
            if (lane == 0u) red[wid] = w;
        }
        if (t == 0u || t == 32u) {
            const unsigned h = gh;
            const size_t ab = (size_t)tok * pc.dt_rank + h;
            float dt_bias_val, ssm_a_val, alpha_v, beta_v;
            if constexpr (PF) {
                dt_bias_val = dt_bias_pf; ssm_a_val = ssm_a_pf; alpha_v = alpha_pf; beta_v = beta_pf;
            } else {
                dt_bias_val = pc.dt_bias_is_f16 != 0u ? zinc_half_to_float(((const unsigned short*)dt_bias)[h])
                                                      : ((const float*)dt_bias)[h];
                ssm_a_val = pc.ssm_a_is_f16 != 0u ? zinc_half_to_float(((const unsigned short*)ssm_a)[h])
                                                  : ((const float*)ssm_a)[h];
                alpha_v = alpha[ab];
                beta_v = beta[ab];
            }
            const float sp = logf(1.0f + expf(alpha_v + dt_bias_val));
            const unsigned o = t == 0u ? 0u : 2u;
            gb[o] = expf(sp * ssm_a_val);
            gb[o + 1u] = 1.0f / (1.0f + expf(-beta_v));
            if (MODE == 2 && keep) tv[3u * qk_dim + h] = gb[o];
        }
        __syncthreads();
        if (wid < 2u) {
            float v = lane < 4u ? red[wid * 4u + lane] : 0.0f;
            v = zinc_warp_reduce_sum(v);
            if (lane == 0u) tot[wid] = v;
        }
        __syncthreads();
        if (t < D) qk[t] = val * (rsqrtf(fmaxf(tot[0], 1e-12f)) / sqrtf((float)pc.d_state));
        else if (t < 2u * D) {
            qk[t] = val * rsqrtf(fmaxf(tot[1], 1e-12f));
            if (MODE == 2 && keep) tv[g * D + (t - D)] = qk[t];
        } else vv[t - 2u * D] = val;
        __syncthreads();

        // ssm_delta_net_regs2, one token.
        {
            const float v = vv[hh * D + col], gg = gb[2u * hh], b = gb[2u * hh + 1u];
            const float* kk = qk + D + sub * RPL;
            const float* qq = qk + sub * RPL;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
            for (unsigned r = 0; r < RPL; r += 4u) {
                const float4 k4 = *(const float4*)(kk + r);
                a0 = fmaf(s[r], k4.x, a0);
                a1 = fmaf(s[r + 1u], k4.y, a1);
                a2 = fmaf(s[r + 2u], k4.z, a2);
                a3 = fmaf(s[r + 3u], k4.w, a3);
            }
            float sk = (a0 + a1) + (a2 + a3);
            sk += __shfl_xor_sync(0xffffffffu, sk, 1);
            const float d = b * (v - gg * sk);
            float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
#pragma unroll
            for (unsigned r = 0; r < RPL; r += 4u) {
                const float4 k4 = *(const float4*)(kk + r);
                const float4 q4 = *(const float4*)(qq + r);
                s[r] = fmaf(gg, s[r], k4.x * d);
                s[r + 1u] = fmaf(gg, s[r + 1u], k4.y * d);
                s[r + 2u] = fmaf(gg, s[r + 2u], k4.z * d);
                s[r + 3u] = fmaf(gg, s[r + 3u], k4.w * d);
                c0 = fmaf(s[r], q4.x, c0);
                c1 = fmaf(s[r + 1u], q4.y, c1);
                c2 = fmaf(s[r + 2u], q4.z, c2);
                c3 = fmaf(s[r + 3u], q4.w, c3);
            }
            float o = (c0 + c1) + (c2 + c3);
            o += __shfl_xor_sync(0xffffffffu, o, 1);
            if (sub == 0u) ob[hh * D + col] = o;
            if (MODE == 2 && keep && sub == 0u) tv[qk_dim + (g + hh * pc.n_group) * D + col] = d;
            if (MODE == 1 && keep) {
                float* row = state_hist[tok] + (srow - state);
#pragma unroll
                for (unsigned r = 0; r < RPL; r += 4u)
                    *(float4*)(row + r) = make_float4(s[r], s[r + 1u], s[r + 2u], s[r + 3u]);
            }
        }
        __syncthreads();

        // ssm_gated_norm: threads 0-127 normalize head g, 128-255 head g + n_group.
        float ov = 0.0f;
        if (t < 2u * D) {
            ov = ob[t];
            // The square rounded on its own, as ssm_gated_norm's loop accumulator
            // leaves it: a bare product would fuse into the reduction's first add.
            float ss;
            {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                ss = ov * ov;
            }
            const float w = zinc_warp_reduce_sum(ss);
            if (lane == 0u) red[wid] = w;
        }
        __syncthreads();
        if (wid < 2u) {
            float v = lane < 4u ? red[wid * 4u + lane] : 0.0f;
            v = zinc_warp_reduce_sum(v);
            // A runtime divisor, as ssm_gated_norm's: a constant 128 would become
            // a multiply and fuse with the add.
            if (lane == 0u) tot[2u + wid] = rsqrtf(v / (float)pc.d_state + 1e-6f);
        }
        __syncthreads();
        if (t < 2u * D) {
            const unsigned oh = g_oh, i = g_i;
            const unsigned base = g_base;
            const size_t row = (size_t)tok * pc.d_inner;
            float nv = ov * tot[2u + oh];
            const unsigned norm_idx = ((pc.gn_flags & 1u) != 0u) ? (base + i) : (i % pc.d_state);
            nv *= PF ? nw_pf : norm_weight[norm_idx];
            out[row + base + i] = nv * zinc_ssm_gdn_gate(PF ? z_pf : z[row + base + i], pc.gn_flags);
        }
    }
    float* const sout = MODE == 2 ? state_out + (srow - state) : srow;
#if defined(ZINC_ROCM) && !defined(ZINC_INTEL)
    if constexpr (NT) {
        // Non-temporal: the state is next read a token later, long after the
        // caches have turned over, so its lines need not stay there dirty.
        // Scalar stores, which the compiler merges into the same sixteen
        // b128 stores (th:TH_STORE_NT) without a vector's extra registers.
        // NVRTC has no __builtin_nontemporal_store, and the Intel route keeps
        // the plain stores below.
#pragma unroll
        for (unsigned r = 0; r < RPL; ++r) __builtin_nontemporal_store(s[r], sout + r);
        return;
    }
#endif
#pragma unroll
    for (unsigned r = 0; r < RPL; r += 4u)
        *(float4*)(sout + r) = make_float4(s[r], s[r + 1u], s[r + 2u], s[r + 3u]);
}

extern "C" __global__ __launch_bounds__(512) void ssm_decode_fused(
    const float* __restrict__ current_input, const unsigned char* __restrict__ conv_kernel,
    float* __restrict__ conv_state, const unsigned char* __restrict__ dt_bias,
    const float* __restrict__ alpha, const float* __restrict__ beta, const unsigned char* __restrict__ ssm_a,
    float* __restrict__ state, const float* __restrict__ z, const float* __restrict__ norm_weight,
    float* __restrict__ out, SsmDecodeFusedPush pc)
{
    if ((pc.gn_flags & 4u) != 0u)
        ssm_decode_fused_impl<0, true>(current_input, conv_kernel, conv_state, dt_bias, alpha, beta, ssm_a, state, z,
                                       norm_weight, out, nullptr, nullptr, pc);
    else
        ssm_decode_fused_impl<0>(current_input, conv_kernel, conv_state, dt_bias, alpha, beta, ssm_a, state, z,
                                 norm_weight, out, nullptr, nullptr, pc);
}

// ssm_decode_fused writing the recurrent state with non-temporal stores; the
// same values. Each layer's 2 MiB state, written back from the caches a layer
// later, otherwise lands on the next layer's expert down projection, about
// 8 us of it. ZINC_SSM_NT=0 keeps ssm_decode_fused.
extern "C" __global__ __launch_bounds__(512) void ssm_decode_fused_nt(
    const float* __restrict__ current_input, const unsigned char* __restrict__ conv_kernel,
    float* __restrict__ conv_state, const unsigned char* __restrict__ dt_bias,
    const float* __restrict__ alpha, const float* __restrict__ beta, const unsigned char* __restrict__ ssm_a,
    float* __restrict__ state, const float* __restrict__ z, const float* __restrict__ norm_weight,
    float* __restrict__ out, SsmDecodeFusedPush pc)
{
    if ((pc.gn_flags & 4u) != 0u)
        ssm_decode_fused_impl<0, true, true>(current_input, conv_kernel, conv_state, dt_bias, alpha, beta, ssm_a, state, z,
                                             norm_weight, out, nullptr, nullptr, pc);
    else
        ssm_decode_fused_impl<0, false, true>(current_input, conv_kernel, conv_state, dt_bias, alpha, beta, ssm_a, state, z,
                                              norm_weight, out, nullptr, nullptr, pc);
}

// Qwen4 slot rows: ssm_decode_fused for every row of a multi-slot decode pass
// in one launch. Row r = blockIdx.y reads its projections at row r of the
// batch and steps its own slot's conv ring and recurrent state; each layer
// keeps its slots' regions in one buffer, conv_stride and state_stride floats
// apart. The rows' slots must differ. Each row runs ssm_decode_fused's code
// unchanged, on that row's pointers and conv offset.
#define ZINC_SSM_ROWS_MAX 8u
struct SsmDecodeRowsPush {
    SsmDecodeFusedPush base; // n_tok 1; state_offset is per row
    unsigned conv_stride, state_stride;
    unsigned slot[ZINC_SSM_ROWS_MAX], offset[ZINC_SSM_ROWS_MAX];
};

extern "C" __global__ __launch_bounds__(512) void ssm_decode_fused_rows(
    const float* __restrict__ current_input, const unsigned char* __restrict__ conv_kernel,
    float* __restrict__ conv_state, const unsigned char* __restrict__ dt_bias,
    const float* __restrict__ alpha, const float* __restrict__ beta, const unsigned char* __restrict__ ssm_a,
    float* __restrict__ state, const float* __restrict__ z, const float* __restrict__ norm_weight,
    float* __restrict__ out, SsmDecodeRowsPush pc)
{
    const unsigned r = blockIdx.y, slot = pc.slot[r];
    SsmDecodeFusedPush p = pc.base;
    p.state_offset = pc.offset[r];
    ssm_decode_fused_impl<0>(current_input + (size_t)r * p.conv_channels, conv_kernel,
                                 conv_state + (size_t)slot * pc.conv_stride, dt_bias,
                                 alpha + (size_t)r * p.dt_rank, beta + (size_t)r * p.dt_rank, ssm_a,
                                 state + (size_t)slot * pc.state_stride, z + (size_t)r * p.d_inner, norm_weight,
                                 out + (size_t)r * p.d_inner, nullptr, nullptr, p);
}

extern "C" __global__ __launch_bounds__(512) void ssm_decode_fused_history(
    const float* __restrict__ current_input, const unsigned char* __restrict__ conv_kernel,
    float* __restrict__ conv_state, const unsigned char* __restrict__ dt_bias,
    const float* __restrict__ alpha, const float* __restrict__ beta, const unsigned char* __restrict__ ssm_a,
    float* __restrict__ state, const float* __restrict__ z, const float* __restrict__ norm_weight,
    float* __restrict__ out,
    float* conv_hist0, float* conv_hist1, float* conv_hist2, float* conv_hist3, float* conv_hist4, float* conv_hist5, float* conv_hist6,
    float* state_hist0, float* state_hist1, float* state_hist2, float* state_hist3, float* state_hist4, float* state_hist5, float* state_hist6,
    SsmDecodeFusedPush pc)
{
    float* const conv_hist[7] = {conv_hist0, conv_hist1, conv_hist2, conv_hist3, conv_hist4, conv_hist5, conv_hist6};
    float* const state_hist[7] = {state_hist0, state_hist1, state_hist2, state_hist3, state_hist4, state_hist5, state_hist6};
    if ((pc.gn_flags & 4u) != 0u)
        ssm_decode_fused_impl<1, true>(current_input, conv_kernel, conv_state, dt_bias, alpha, beta, ssm_a, state, z,
                                       norm_weight, out, conv_hist, state_hist, pc);
    else
        ssm_decode_fused_impl<1>(current_input, conv_kernel, conv_state, dt_bias, alpha, beta, ssm_a, state, z,
                                 norm_weight, out, conv_hist, state_hist, pc);
}

extern "C" __global__ __launch_bounds__(512) void ssm_decode_fused_pp(
    const float* __restrict__ current_input, const unsigned char* __restrict__ conv_kernel,
    float* __restrict__ conv_state, const unsigned char* __restrict__ dt_bias,
    const float* __restrict__ alpha, const float* __restrict__ beta, const unsigned char* __restrict__ ssm_a,
    float* __restrict__ state, const float* __restrict__ z, const float* __restrict__ norm_weight,
    float* __restrict__ out, float* state_out, float* vec,
    float* conv_hist0, float* conv_hist1, float* conv_hist2, float* conv_hist3, float* conv_hist4, float* conv_hist5, float* conv_hist6,
    SsmDecodeFusedPush pc)
{
    float* const conv_hist[7] = {conv_hist0, conv_hist1, conv_hist2, conv_hist3, conv_hist4, conv_hist5, conv_hist6};
    if ((pc.gn_flags & 4u) != 0u)
        ssm_decode_fused_impl<2, true>(current_input, conv_kernel, conv_state, dt_bias, alpha, beta, ssm_a, state, z,
                                       norm_weight, out, conv_hist, nullptr, pc, state_out, vec);
    else
        ssm_decode_fused_impl<2>(current_input, conv_kernel, conv_state, dt_bias, alpha, beta, ssm_a, state, z,
                                 norm_weight, out, conv_hist, nullptr, pc, state_out, vec);
}

// The recurrent state after the first n_tok tokens of an ssm_decode_fused_pp
// launch, from the state before it (src) and the vectors it kept: token by
// token each value becomes fmaf(decay, value, k * d), the scan's own update,
// so dst gets the bits the scan had after those tokens. dst must not be src.
// grid = n_group, block = 512 (the scan's thread layout).
struct SsmRollbackPush { unsigned n_group, n_tok; };
extern "C" __global__ __launch_bounds__(512) void ssm_state_rollback(const float* __restrict__ src, float* __restrict__ dst,
                                                                      const float* __restrict__ vec, SsmRollbackPush pc) {
    constexpr unsigned D = 128u, RPL = 64u;
    const unsigned g = blockIdx.x, t = threadIdx.x;
    const unsigned hh = t >> 8, col = (t & 255u) >> 1, sub = t & 1u;
    const unsigned head = g + hh * pc.n_group, qk_dim = D * pc.n_group;
    const size_t off = ((size_t)head * D + col) * D + sub * RPL;
    float s[RPL];
#pragma unroll
    for (unsigned r = 0; r < RPL; r += 4u) {
        const float4 v4 = *(const float4*)(src + off + r);
        s[r] = v4.x; s[r + 1u] = v4.y; s[r + 2u] = v4.z; s[r + 3u] = v4.w;
    }
    for (unsigned tok = 0; tok < pc.n_tok; ++tok) {
        const float* tv = vec + (size_t)tok * zinc_ssm_vec_stride(pc.n_group);
        const float* kk = tv + g * D + sub * RPL;
        const float d = tv[qk_dim + head * D + col], gg = tv[3u * qk_dim + head];
#pragma unroll
        for (unsigned r = 0; r < RPL; r += 4u) {
            const float4 k4 = *(const float4*)(kk + r);
            s[r] = fmaf(gg, s[r], k4.x * d);
            s[r + 1u] = fmaf(gg, s[r + 1u], k4.y * d);
            s[r + 2u] = fmaf(gg, s[r + 2u], k4.z * d);
            s[r + 3u] = fmaf(gg, s[r + 3u], k4.w * d);
        }
    }
#pragma unroll
    for (unsigned r = 0; r < RPL; r += 4u)
        *(float4*)(dst + off + r) = make_float4(s[r], s[r + 1u], s[r + 2u], s[r + 3u]);
}

// ---- ssm_gated_norm (port of ssm_gated_norm.comp) ---------------------------
// Per head: out = (o / rms(o)) * norm_weight * silu(z). One block per head.
// flags: bit 0 = the norm weight spans every head (d_inner values) rather than
// one head (d_state values); bit 1 = Qwen4's sigmoid output gate instead of SiLU.
struct GatedNormPush { unsigned d_inner, dt_rank, head_v_dim, d_state, flags; };
__device__ __forceinline__ float zinc_gdn_gate(float z, unsigned flags) {
    return (flags & 2u) != 0u ? 1.0f / (1.0f + expf(-z)) : z / (1.0f + expf(-z));
}

extern "C" __global__ void ssm_gated_norm(const float* o, const float* z, const float* norm_weight,
                                          float* out, GatedNormPush pc) {
    unsigned h = blockIdx.x;
    unsigned base = h * pc.head_v_dim;
    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < pc.head_v_dim; i += blockDim.x) { float v = o[base + i]; ss += v * v; }
    ss = zinc_block_reduce_sum(ss);
    __shared__ float rms_inv_sh;
    if (threadIdx.x == 0) rms_inv_sh = rsqrtf(ss / (float)pc.head_v_dim + 1e-6f);
    __syncthreads();
    float rinv = rms_inv_sh;
    for (unsigned i = threadIdx.x; i < pc.head_v_dim; i += blockDim.x) {
        float nv = o[base + i] * rinv;
        unsigned norm_idx = ((pc.flags & 1u) != 0u) ? (base + i) : (i % pc.d_state);
        nv *= norm_weight[norm_idx];
        float zv = z[base + i];
        out[base + i] = nv * zinc_gdn_gate(zv, pc.flags);
    }
}

// Decode-only fused twin for a Q8-consuming SSM output projection. Qwen's
// 128-value SSM heads map exactly to four Q8_1 groups, so the normalization and
// gate result can be reduced and packed in the same block without a temporary
// f32 write followed by a separate quantizer launch.
extern "C" __global__ void ssm_gated_norm_quant_q8_0(
    const float* __restrict__ o, const float* __restrict__ z,
    const float* __restrict__ norm_weight, unsigned char* __restrict__ out,
    GatedNormPush pc)
{
    const unsigned h = blockIdx.x;
    const unsigned i = threadIdx.x;
    const unsigned base = h * pc.head_v_dim;
    float ss = 0.0f;
    if (i < pc.head_v_dim) {
        const float v = o[base + i];
        ss = v * v;
    }
    ss = zinc_block_reduce_sum(ss);
    __shared__ float rms_inv_sh;
    if (i == 0u) rms_inv_sh = rsqrtf(ss / (float)pc.head_v_dim + 1e-6f);
    __syncthreads();

    float val = 0.0f;
    if (i < pc.head_v_dim) {
        const unsigned norm_idx = (pc.flags & 1u) != 0u ? base + i : i % pc.d_state;
        float nv = o[base + i] * rms_inv_sh;
        nv *= norm_weight[norm_idx];
        const float zv = z[base + i];
        val = nv * zinc_gdn_gate(zv, pc.flags);
    }

    float av = fabsf(val), sv = val;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, off));
        sv += __shfl_xor_sync(0xffffffffu, sv, off);
    }
    const float d = av / 127.0f;
    const float scale = 127.0f / fmaxf(av, 1e-5f);
    const int q = max(-127, min(127, __float2int_rn(val * scale)));
    const unsigned lane = i & 31u;
    const unsigned c = (base + i) >> 5;
#ifdef ZINC_ROCM
    const unsigned tile = c >> 2;
    const unsigned group = c & 3u;
    unsigned char* out_base = out + (size_t)tile * 144u;
    if (lane == 0u) {
        const unsigned short dh = zinc_float_to_half(d);
        const unsigned short sh = zinc_float_to_half(sv);
        out_base[group * 4u] = (unsigned char)(dh & 0xffu);
        out_base[group * 4u + 1u] = (unsigned char)(dh >> 8);
        out_base[group * 4u + 2u] = (unsigned char)(sh & 0xffu);
        out_base[group * 4u + 3u] = (unsigned char)(sh >> 8);
    }
    out_base[16u + group * 32u + lane] = (unsigned char)q;
#else
    unsigned char* out_base = out + (size_t)c * 36u;
    if (lane == 0u) {
        const unsigned short dh = zinc_float_to_half(d);
        const unsigned short sh = zinc_float_to_half(sv);
        out_base[0] = (unsigned char)(dh & 0xffu);
        out_base[1] = (unsigned char)(dh >> 8);
        out_base[2] = (unsigned char)(sh & 0xffu);
        out_base[3] = (unsigned char)(sh >> 8);
    }
    out_base[4u + lane] = (unsigned char)q;
#endif
}

// ---- Effort 26 T0: BATCHED qwen prefill kernels ----------------------------
// These collapse the per-token prefill launches into one launch over all T
// tokens (token-major buffers). Each is a bit-identical twin of the single-token
// kernel above — same math, same circular-state evolution — so batched prefill
// equals per-token prefill output (the GEMMs ride the token-correctness gate).

// y[i] += x[i] over N elements. Used to fold a batched projection (cuBLAS / the
// matvec fallback both write a FRESH output) into the residual stream.
struct AddPush { unsigned N; };
extern "C" __global__ void add_inplace(float* y, const float* x, AddPush pc) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < pc.N) y[i] += x[i];
}

// Device-side copies keep speculative recurrent-state checkpoints on the GPU
// instead of staging hundreds of MiB through host memory.
struct CopyPush { unsigned N, src_offset, dst_offset; };
extern "C" __global__ void copy_f32(const float* src, float* dst, CopyPush pc) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < pc.N) dst[(size_t)pc.dst_offset + i] = src[(size_t)pc.src_offset + i];
}

// Concatenate token-major [T,N] rows into compact [T,2N] rows. Qwen3.8's
// NextN projection consumes [normalized token embedding | normalized trunk h].
struct ConcatRowsPush { unsigned N, T; };
extern "C" __global__ void concat_rows(const float* a, const float* b, float* out, ConcatRowsPush pc) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned total = pc.T * pc.N;
    if (i >= total) return;
    unsigned t = i / pc.N;
    unsigned col = i - t * pc.N;
    size_t dst = (size_t)t * (2u * pc.N) + col;
    out[dst] = a[i];
    out[dst + pc.N] = b[i];
}

// Batched ssm_conv1d: one block-row per channel, loop t = 0..n_tok internally
// so the circular conv-state advances exactly as the per-token launches did.
// input/out are token-major [n_tok, conv_channels]; state is the shared circular
// window. Collapses n_tok launches → 1 (recurrence preserved = bit-identical).
struct ConvBatchPush { unsigned conv_channels, d_conv, kernel_is_f16, n_tok, state_offset; };
extern "C" __global__ void ssm_conv1d_batched(const float* input, const unsigned char* conv_kernel,
                                              float* state, float* out_data, ConvBatchPush pc) {
    unsigned ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= pc.conv_channels) return;
    unsigned d_conv_1 = pc.d_conv - 1u;
    unsigned off = pc.state_offset;
    for (unsigned t = 0; t < pc.n_tok; t++) {
        float ci = input[(size_t)t * pc.conv_channels + ch];
        float sum = 0.0f;
        for (unsigned ki = 0; ki < pc.d_conv; ki++) {
            unsigned k_idx = ch * pc.d_conv + ki;
            float kw = (pc.kernel_is_f16 != 0u)
                           ? zinc_half_to_float(((const unsigned short*)conv_kernel)[k_idx])
                           : ((const float*)conv_kernel)[k_idx];
            float sv;
            if (ki < d_conv_1) {
                unsigned slot = off + ki;
                if (slot >= d_conv_1) slot -= d_conv_1;
                sv = state[(size_t)slot * pc.conv_channels + ch];
            } else {
                sv = ci;
            }
            sum += kw * sv;
        }
        out_data[(size_t)t * pc.conv_channels + ch] = sum / (1.0f + expf(-sum)); // SiLU
        state[(size_t)off * pc.conv_channels + ch] = ci;
        off += 1u;
        if (off >= d_conv_1) off -= d_conv_1;
    }
}

// Token-parallel ssm_conv1d_batched: one thread per (channel, token). Input s
// of the window is input[s] for s >= 0, else the ring slot that held it when the
// batch started, so every output equals the sequential kernel's bit for bit
// (same terms, same order). Leaves the ring untouched: ssm_conv1d_state_tail
// advances it afterwards. grid = (ceil(channels/256), n_tok).
extern "C" __global__ void ssm_conv1d_batched_par(const float* input, const unsigned char* conv_kernel,
                                                  const float* state, float* out_data, ConvBatchPush pc) {
    const unsigned ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= pc.conv_channels) return;
    const unsigned t = blockIdx.y;
    const unsigned d1 = pc.d_conv - 1u;
    float sum = 0.0f;
    for (unsigned ki = 0; ki < pc.d_conv; ki++) {
        const unsigned k_idx = ch * pc.d_conv + ki;
        const float kw = (pc.kernel_is_f16 != 0u)
                             ? zinc_half_to_float(((const unsigned short*)conv_kernel)[k_idx])
                             : ((const float*)conv_kernel)[k_idx];
        // Window position ki holds input t - d1 + ki.
        float sv;
        if (t + ki >= d1) {
            sv = input[(size_t)(t + ki - d1) * pc.conv_channels + ch];
        } else {
            unsigned slot = pc.state_offset + t + ki;
            while (slot >= d1) slot -= d1;
            sv = state[(size_t)slot * pc.conv_channels + ch];
        }
        sum += kw * sv;
    }
    out_data[(size_t)t * pc.conv_channels + ch] = sum / (1.0f + expf(-sum)); // SiLU
}

// ssm_conv1d_batched_par, then ssm_delta_net_prepare with a dt bias and an
// A (Qwen4's prepared scan), in one pass. Block x is a 128-channel group of
// the conv output (the Q groups, then the K groups, then V); block y is a
// run of 8 tokens, whose inputs a thread reads once into a sliding window.
// Each channel is computed as the par kernel computes it, and a Q or K group
// is reduced in zinc_block_reduce_sum_all's order (four 32-lane partials)
// with prepare's expressions, so both outputs are bit for bit those of the
// two kernels. Requires d_conv == 4, d_state == 128 and
// conv_channels == 2 * n_group * 128 + d_inner.
// grid = (conv_channels / 128, ceil(n_tok / 8)), block = 128.
struct ConvPrepareParPush {
    ConvBatchPush conv;
    unsigned dt_rank, d_state, n_group, ssm_a_is_f16, dt_bias_is_f16;
};
extern "C" __global__ __launch_bounds__(128) void ssm_conv1d_prepare_par(
    const float* input, const unsigned char* conv_kernel, const float* state, float* out_data,
    const unsigned char* dt_bias, float* alpha, float* beta, const unsigned char* ssm_a, ConvPrepareParPush pc) {
    constexpr unsigned TB = 8u, DC = 4u, D1 = DC - 1u;
    const unsigned grp = blockIdx.x;
    const unsigned ch = grp * 128u + threadIdx.x;
    const unsigned t0 = blockIdx.y * TB;
    const unsigned C = pc.conv.conv_channels;
    float kw[DC];
    #pragma unroll
    for (unsigned ki = 0; ki < DC; ki++) {
        const unsigned k_idx = ch * DC + ki;
        kw[ki] = (pc.conv.kernel_is_f16 != 0u) ? zinc_half_to_float(((const unsigned short*)conv_kernel)[k_idx])
                                               : ((const float*)conv_kernel)[k_idx];
    }
    // w[m] is the conv input at token t0 + m - D1 (the ring state before 0).
    float w[TB + D1];
    #pragma unroll
    for (unsigned m = 0; m < TB + D1; m++) {
        const unsigned tm = t0 + m;
        if (tm >= D1) {
            w[m] = (tm - D1 < pc.conv.n_tok) ? input[(size_t)(tm - D1) * C + ch] : 0.0f;
        } else {
            unsigned slot = pc.conv.state_offset + tm;
            while (slot >= D1) slot -= D1;
            w[m] = state[(size_t)slot * C + ch];
        }
    }
    float y[TB];
    #pragma unroll
    for (unsigned j = 0; j < TB; j++) {
        float sum = 0.0f;
        #pragma unroll
        for (unsigned ki = 0; ki < DC; ki++) sum += kw[ki] * w[j + ki];
        y[j] = sum / (1.0f + expf(-sum)); // SiLU
    }
    const bool qk = grp < 2u * pc.n_group;
    if (qk) { // block-uniform
        __shared__ float part[TB][4];
        const unsigned lane = threadIdx.x & 31u, wid = threadIdx.x >> 5;
        #pragma unroll
        for (unsigned j = 0; j < TB; j++) {
            const float v = zinc_warp_reduce_sum(y[j] * y[j]);
            if (lane == 0u) part[j][wid] = v;
        }
        __syncthreads();
        const bool is_q = grp < pc.n_group;
        #pragma unroll
        for (unsigned j = 0; j < TB; j++) {
            float v = lane < 4u ? part[j][lane] : 0.0f;
            v = __shfl_sync(0xffffffffu, zinc_warp_reduce_sum(v), 0);
            y[j] *= is_q ? (rsqrtf(fmaxf(v, 1e-12f)) / sqrtf((float)pc.d_state)) : rsqrtf(fmaxf(v, 1e-12f));
        }
    }
    #pragma unroll
    for (unsigned j = 0; j < TB; j++)
        if (t0 + j < pc.conv.n_tok) out_data[(size_t)(t0 + j) * C + ch] = y[j];
    if (grp < pc.n_group) {
        const unsigned hpg = (pc.dt_rank + pc.n_group - 1u) / pc.n_group;
        for (unsigned idx = threadIdx.x; idx < TB * hpg; idx += blockDim.x) {
            const unsigned t = t0 + idx / hpg;
            const unsigned h = grp + (idx % hpg) * pc.n_group;
            if (t >= pc.conv.n_tok || h >= pc.dt_rank) continue;
            const float dt_bias_val = pc.dt_bias_is_f16 ? zinc_half_to_float(((const unsigned short*)dt_bias)[h])
                                                        : ((const float*)dt_bias)[h];
            const float ssm_a_val = pc.ssm_a_is_f16 ? zinc_half_to_float(((const unsigned short*)ssm_a)[h])
                                                    : ((const float*)ssm_a)[h];
            const size_t ab = (size_t)t * pc.dt_rank + h;
            const float sp = logf(1.0f + expf(alpha[ab] + dt_bias_val));
            alpha[ab] = expf(sp * ssm_a_val);
            beta[ab] = 1.0f / (1.0f + expf(-beta[ab]));
        }
    }
}

// Ring update after ssm_conv1d_batched_par: input t lands in slot
// (state_offset + t) mod (d_conv - 1); only the last d_conv - 1 survive.
// grid = ceil(channels/256).
extern "C" __global__ void ssm_conv1d_state_tail(const float* input, float* state, ConvBatchPush pc) {
    const unsigned ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= pc.conv_channels) return;
    const unsigned d1 = pc.d_conv - 1u;
    const unsigned t0 = pc.n_tok > d1 ? pc.n_tok - d1 : 0u;
    for (unsigned t = t0; t < pc.n_tok; t++) {
        unsigned slot = pc.state_offset + t;
        slot %= d1;
        state[(size_t)slot * pc.conv_channels + ch] = input[(size_t)t * pc.conv_channels + ch];
    }
}

// Speculative verification keeps the recurrent state after every candidate
// row except the last (that one is the live state itself). Each row is its own
// buffer so the host can adopt a rejected cycle's boundary state by swapping
// buffers instead of copying it back.
#define ZINC_SPEC_HIST_PARAMS float *hist0, float *hist1, float *hist2, float *hist3, float *hist4, float *hist5, float *hist6
#define ZINC_SPEC_HIST_ARGS hist0, hist1, hist2, hist3, hist4, hist5, hist6
#define ZINC_SPEC_HIST_NONE nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr
__device__ __forceinline__ float* zinc_spec_history_row(ZINC_SPEC_HIST_PARAMS, unsigned t, unsigned n_tok) {
    if (t + 1u >= n_tok) return nullptr;
    switch (t) {
    case 0u: return hist0;
    case 1u: return hist1;
    case 2u: return hist2;
    case 3u: return hist3;
    case 4u: return hist4;
    case 5u: return hist5;
    default: return hist6;
    }
}

// Verification twin: in addition to advancing the live ring, retain its exact
// contents after each candidate row but the last (see zinc_spec_history_row).
extern "C" __global__ void ssm_conv1d_batched_history(
    const float* input, const unsigned char* conv_kernel, float* state,
    float* out_data, ZINC_SPEC_HIST_PARAMS, ConvBatchPush pc) {
    unsigned ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= pc.conv_channels) return;
    unsigned d_conv_1 = pc.d_conv - 1u;
    unsigned off = pc.state_offset;
    for (unsigned t = 0; t < pc.n_tok; t++) {
        float ci = input[(size_t)t * pc.conv_channels + ch];
        float sum = 0.0f;
        for (unsigned ki = 0; ki < pc.d_conv; ki++) {
            unsigned k_idx = ch * pc.d_conv + ki;
            float kw = (pc.kernel_is_f16 != 0u)
                           ? zinc_half_to_float(((const unsigned short*)conv_kernel)[k_idx])
                           : ((const float*)conv_kernel)[k_idx];
            float sv;
            if (ki < d_conv_1) {
                unsigned slot = off + ki;
                if (slot >= d_conv_1) slot -= d_conv_1;
                sv = state[(size_t)slot * pc.conv_channels + ch];
            } else {
                sv = ci;
            }
            sum += kw * sv;
        }
        out_data[(size_t)t * pc.conv_channels + ch] = sum / (1.0f + expf(-sum));
        state[(size_t)off * pc.conv_channels + ch] = ci;
        if (float* history = zinc_spec_history_row(ZINC_SPEC_HIST_ARGS, t, pc.n_tok)) {
            for (unsigned slot = 0; slot < d_conv_1; ++slot) {
                const size_t i = (size_t)slot * pc.conv_channels + ch;
                history[i] = state[i];
            }
        }
        off += 1u;
        if (off >= d_conv_1) off -= d_conv_1;
    }
}

// Batched ssm_gated_norm: grid (dt_rank heads, n_tok). Stateless per (head,token),
// so a plain grid.y over tokens. Token-major o/z/out [n_tok, d_inner]; the
// norm-weight index is the WITHIN-token feature index (no token offset).
// flags bit 2: out is F16 (the conversion f32_to_f16 would make).
struct GatedNormBatchPush { unsigned d_inner, dt_rank, head_v_dim, d_state, flags, n_tok; };
extern "C" __global__ void ssm_gated_norm_batched(const float* o, const float* z, const float* norm_weight,
                                                  float* out, GatedNormBatchPush pc) {
    unsigned h = blockIdx.x;
    unsigned t = blockIdx.y;
    unsigned base = (size_t)t * pc.d_inner + h * pc.head_v_dim;
    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < pc.head_v_dim; i += blockDim.x) { float v = o[base + i]; ss += v * v; }
    ss = zinc_block_reduce_sum(ss);
    __shared__ float rms_inv_sh;
    if (threadIdx.x == 0) rms_inv_sh = rsqrtf(ss / (float)pc.head_v_dim + 1e-6f);
    __syncthreads();
    float rinv = rms_inv_sh;
    for (unsigned i = threadIdx.x; i < pc.head_v_dim; i += blockDim.x) {
        float nv = o[base + i] * rinv;
        unsigned feat = h * pc.head_v_dim + i;
        unsigned norm_idx = ((pc.flags & 1u) != 0u) ? feat : (i % pc.d_state);
        nv *= norm_weight[norm_idx];
        float zv = z[base + i];
        const float v = nv * zinc_gdn_gate(zv, pc.flags);
        if ((pc.flags & 4u) != 0u) ((half*)out)[base + i] = zinc_f32_stored_to_f16(v);
        else out[base + i] = v;
    }
}

// ssm_gated_norm_batched for head_v_dim == 128, one wave per (head, token)
// instead of a 128-thread block. Lane l holds values l, l + 32, l + 64 and
// l + 96, as the block's four warps do. Each group's sum of squares is the
// lane-0 tree of zinc_warp_reduce_sum, and the four sums combine as the
// block reduction's second pass combines four warps, (s0 + s2) + (s1 + s3),
// so rinv and every output match the block kernel's bit for bit.
// grid = (ceil(dt_rank * n_tok / 8)), block = 256.
extern "C" __global__ __launch_bounds__(256) void ssm_gated_norm_batched_wave(const float* o, const float* z, const float* norm_weight,
                                                                              float* out, GatedNormBatchPush pc) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned item = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (item >= pc.dt_rank * pc.n_tok) return; // whole waves
    const unsigned h = item % pc.dt_rank, t = item / pc.dt_rank;
    const size_t base = (size_t)t * pc.d_inner + h * 128u;
    float v[4], s[4];
#pragma unroll
    for (unsigned w = 0; w < 4u; ++w) {
        v[w] = o[base + 32u * w + lane];
        // The block kernel rounds each square before the tree. Here the
        // product would contract into the tree's first add (a v_fmac), so
        // an empty asm statement keeps it a rounded F32 value.
        float sq = v[w] * v[w];
#ifdef ZINC_ROCM
        asm volatile("" : "+v"(sq));
#endif
        s[w] = zinc_warp_reduce_sum_full(sq);
    }
    const float ss = zinc_shfl_uniform((s[0] + s[2]) + (s[1] + s[3]), 0u);
    const float rinv = rsqrtf(ss / (float)pc.head_v_dim + 1e-6f);
#pragma unroll
    for (unsigned w = 0; w < 4u; ++w) {
        const unsigned i = 32u * w + lane;
        float nv = v[w] * rinv;
        unsigned feat = h * 128u + i;
        unsigned norm_idx = ((pc.flags & 1u) != 0u) ? feat : (i % pc.d_state);
        nv *= norm_weight[norm_idx];
        float zv = z[base + i];
        const float x = nv * zinc_gdn_gate(zv, pc.flags);
        if ((pc.flags & 4u) != 0u) ((half*)out)[base + i] = zinc_f32_stored_to_f16(x);
        else out[base + i] = x;
    }
}

// ---- kv_cache_write (port of kv_cache_write.comp) ---------------------------
// Append K and V vectors into their caches at dst_offset (= physical_token*kv_dim).
struct KvWritePush { unsigned kv_dim, dst_offset; };

// Cache-only block format: float scale + 32 signed values (36 bytes).
// This is independent of GGUF weight formats and never changes model tensors.
struct ZincKvQ8 { float scale; signed char values[32]; };
static_assert(sizeof(ZincKvQ8) == 36, "KV block ABI");
__device__ __forceinline__ float zinc_kv_read(const float* p, size_t i) { return p[i]; }
__device__ __forceinline__ float zinc_kv_read(const ZincKvQ8* p, size_t i) {
    const ZincKvQ8& b = p[i / 32u];
    return b.scale * (float)b.values[i % 32u];
}
__device__ __forceinline__ void zinc_kv_quantize(const float* src, ZincKvQ8* dst) {
    unsigned lane = threadIdx.x & 31u;
    float value = src[lane], m = fabsf(value);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, offset));
    float scale = m / 127.0f;
    if (lane == 0u) dst->scale = scale;
    float q = scale > 0.0f ? nearbyintf(value / scale) : 0.0f;
    dst->values[lane] = (signed char)fmaxf(-127.0f, fminf(127.0f, q));
}
// Four (two) consecutive cache values starting at element i, a multiple of 4 (2),
// so a load never crosses a 32-value Q8 block.
__device__ __forceinline__ float4 zinc_kv_load4(const float* p, size_t i) { return *(const float4*)(p + i); }
__device__ __forceinline__ float4 zinc_kv_load4(const ZincKvQ8* p, size_t i) {
    const ZincKvQ8& b = p[i / 32u];
    // One 32-bit load (values sit 4 bytes into each 36-byte block); the bytes
    // are taken as signed explicitly rather than through char4's element type.
    const int w = *(const int*)(b.values + (i % 32u));
    return make_float4(b.scale * (float)(signed char)w, b.scale * (float)(signed char)(w >> 8),
                       b.scale * (float)(signed char)(w >> 16), b.scale * (float)(w >> 24));
}
__device__ __forceinline__ float2 zinc_kv_load2(const float* p, size_t i) { return *(const float2*)(p + i); }
__device__ __forceinline__ float2 zinc_kv_load2(const ZincKvQ8* p, size_t i) {
    const ZincKvQ8& b = p[i / 32u];
    const short h = *(const short*)(b.values + (i % 32u));
    return make_float2(b.scale * (float)(signed char)h, b.scale * (float)(h >> 8));
}
extern "C" __global__ void kv_cache_write_q8(const float* k, ZincKvQ8* kd,
                                             const float* v, ZincKvQ8* vd, KvWritePush pc) {
    unsigned block = blockIdx.x * (blockDim.x / 32u) + threadIdx.x / 32u;
    if (block * 32u >= pc.kv_dim) return;
    zinc_kv_quantize(k + block * 32u, kd + pc.dst_offset / 32u + block);
    zinc_kv_quantize(v + block * 32u, vd + pc.dst_offset / 32u + block);
}

extern "C" __global__ void kv_cache_write(const float* k_src, float* k_dst, const float* v_src, float* v_dst, KvWritePush pc) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < pc.kv_dim) {
        k_dst[pc.dst_offset + i] = k_src[i];
        v_dst[pc.dst_offset + i] = v_src[i];
    }
}

// ---- naive_attention (decode: softmax(QK^T)V, GQA + attention sinks) --------
// Correctness-first decode attention (the flash/paged version is M3). One block
// per query head, contiguous KV cache [seq_len, n_kv_heads, head_dim]. Dynamic
// shared holds seq_len scores. Sink: sinks[sink_offset+head] (NaN = no sink).
struct AttnPush { unsigned head_dim, n_heads, n_kv_heads, seq_len, attn_scale_bits, sink_offset; };

// Long-context attention uses a fixed key tile and an online softmax. Each
// block owns one query/head and a stripe of output dimensions, so neither LDS
// nor temporary device allocations grow with the sequence length. All threads
// participate in the reductions even in a partial key/output tile.
template <typename Kv>
__device__ __forceinline__ void zinc_attention_tiled(
    const float* qh, const Kv* kh, const Kv* vh, float* oh,
    unsigned hd, size_t kv_stride, unsigned seq_len, float scale, float sink) {
    const unsigned tile = 1024u;
    __shared__ float scores[tile];
    __shared__ float running_max, running_sum, rescale;
    unsigned tid = threadIdx.x;
    unsigned lane = tid & 31u, warp = tid >> 5, nwarp = blockDim.x >> 5;
    unsigned d_out = blockIdx.z * blockDim.x + tid;
    float acc = 0.0f;
    if (tid == 0u) { running_max = -3.4e38f; running_sum = 0.0f; }
    __syncthreads();

    for (unsigned start = 0u; start < seq_len; start += tile) {
        unsigned count = seq_len - start < tile ? seq_len - start : tile;
        // A warp cooperates on each dot product, coalescing the K reads.
        for (unsigned i = warp; i < count; i += nwarp) {
            float dot = 0.0f;
            for (unsigned d = lane; d < hd; d += 32u)
                dot += qh[d] * zinc_kv_read(kh, (size_t)(start + i) * kv_stride + d);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1)
                dot += __shfl_down_sync(0xffffffffu, dot, o);
            if (lane == 0u) scores[i] = dot * scale;
        }
        __syncthreads();
        float m = -3.4e38f;
        for (unsigned i = tid; i < count; i += blockDim.x) m = fmaxf(m, scores[i]);
        m = zinc_block_reduce_max(m);
        if (tid == 0u) {
            float next_max = fmaxf(running_max, m);
            rescale = expf(running_max - next_max);
            running_max = next_max;
        }
        __syncthreads();
        float sum = 0.0f;
        for (unsigned i = tid; i < count; i += blockDim.x) {
            float e = expf(scores[i] - running_max);
            scores[i] = e;
            sum += e;
        }
        sum = zinc_block_reduce_sum(sum);
        if (tid == 0u) running_sum = running_sum * rescale + sum;
        __syncthreads();
        acc *= rescale;
        if (d_out < hd) {
            #pragma unroll 8
            for (unsigned i = 0u; i < count; ++i)
                acc += scores[i] * zinc_kv_read(vh, (size_t)(start + i) * kv_stride + d_out);
        }
        // Finish all V reads before the next tile overwrites scores.
        __syncthreads();
    }
    float inv = 0.0f, sink_rescale = 1.0f;
    float sum = running_sum;
    if (sink == sink) {
        float m = fmaxf(running_max, sink);
        sink_rescale = sum > 0.0f ? expf(running_max - m) : 0.0f;
        sum = sum * sink_rescale + expf(sink - m);
    }
    if (sum > 0.0f) inv = 1.0f / sum;
    if (d_out < hd) oh[d_out] = acc * sink_rescale * inv;
}

extern "C" __global__ void attention_tiled(const float* q, const float* k, const float* v,
                                           const float* sinks, float* out, AttnPush pc) {
    unsigned head = blockIdx.x;
    unsigned kv_head = head / (pc.n_heads / pc.n_kv_heads);
    size_t head_off = (size_t)kv_head * pc.head_dim;
    float scale = pc.attn_scale_bits ? __uint_as_float(pc.attn_scale_bits) : rsqrtf((float)pc.head_dim);
    zinc_attention_tiled(q + (size_t)head * pc.head_dim, k + head_off, v + head_off,
        out + (size_t)head * pc.head_dim, pc.head_dim, (size_t)pc.n_kv_heads * pc.head_dim,
        pc.seq_len, scale, sinks[pc.sink_offset + head]);
}

extern "C" __global__ void attention_tiled_q8(const float* q, const ZincKvQ8* k, const ZincKvQ8* v,
                                              const float* sinks, float* out, AttnPush pc) {
    unsigned head = blockIdx.x, kv_head = head / (pc.n_heads / pc.n_kv_heads);
    size_t head_block = (size_t)kv_head * pc.head_dim / 32u;
    float scale = pc.attn_scale_bits ? __uint_as_float(pc.attn_scale_bits) : rsqrtf((float)pc.head_dim);
    zinc_attention_tiled(q + (size_t)head * pc.head_dim, k + head_block, v + head_block,
        out + (size_t)head * pc.head_dim, pc.head_dim, (size_t)pc.n_kv_heads * pc.head_dim,
        pc.seq_len, scale, sinks[pc.sink_offset + head]);
}

// With List, key i is cache position keys[i] (Qwen4 QSA); the dynamic shared
// memory then holds seq_len scores followed by seq_len key positions.
template <bool List, typename Kv = float>
__device__ __forceinline__ void zinc_naive_attention(const float* q, const Kv* k, const Kv* v,
                                                     const float* sinks, float* out, AttnPush pc,
                                                     unsigned seq_len, const unsigned* keys ZINC_DYN_SMEM_HPARAM) {
    ZINC_DYN_SMEM(float, s_scores);           // size = seq_len floats (dynamic)
    __shared__ float s_m, s_rescale, s_inv;
    unsigned* s_keys = (unsigned*)(s_scores + seq_len);
    if (List) {
        for (unsigned i = threadIdx.x; i < seq_len; i += blockDim.x) s_keys[i] = keys[i];
        __syncthreads();
    }
    unsigned head = blockIdx.x;
    unsigned tid = threadIdx.x;
    unsigned hd = pc.head_dim;
    unsigned kv_head = head / (pc.n_heads / pc.n_kv_heads);
    const float* qh = q + (size_t)head * hd;
    float scale = pc.attn_scale_bits != 0u ? __uint_as_float(pc.attn_scale_bits) : rsqrtf((float)hd);

    // Pass 1: scores = scale * (q . k_i), track max.
    float lmax = -3.4e38f;
    for (unsigned i = tid; i < seq_len; i += blockDim.x) {
        const size_t ki = ((size_t)(List ? s_keys[i] : i) * pc.n_kv_heads + kv_head) * hd;
        float dot = 0.0f;
        if ((hd & 3u) == 0u) {
            const float4* q4 = (const float4*)qh;
            const unsigned nd4 = hd >> 2;
            float acc4[8] = {};
            unsigned d4 = 0u;
            for (; d4 + 8u <= nd4; d4 += 8u) {
                #pragma unroll
                for (unsigned j = 0u; j < 8u; ++j)
                    acc4[j] += zinc_float4_dot(q4[d4 + j], zinc_kv_load4(k, ki + 4u * (d4 + j)));
            }
            dot = ((acc4[0] + acc4[4]) + (acc4[2] + acc4[6]))
                + ((acc4[1] + acc4[5]) + (acc4[3] + acc4[7]));
            for (; d4 < nd4; ++d4) dot += zinc_float4_dot(q4[d4], zinc_kv_load4(k, ki + 4u * d4));
        } else {
            for (unsigned d = 0; d < hd; ++d) dot += qh[d] * zinc_kv_read(k, ki + d);
        }
        float score = dot * scale;
        s_scores[i] = score;
        lmax = fmaxf(lmax, score);
    }
    lmax = zinc_block_reduce_max(lmax);
    if (tid == 0) s_m = lmax;
    __syncthreads();
    float m = s_m;

    // Pass 2: e_i = exp(score_i - m), sum.
    float lsum = 0.0f;
    for (unsigned i = tid; i < seq_len; i += blockDim.x) {
        float e = expf(s_scores[i] - m);
        s_scores[i] = e;
        lsum += e;
    }
    lsum = zinc_block_reduce_sum(lsum);
    if (tid == 0) {
        float sum = lsum, rescale = 1.0f, final_sum = lsum;
        float sink_val = sinks[pc.sink_offset + head];
        if (sink_val == sink_val) {   // sink present (NaN == NaN is false)
            float sink_max = fmaxf(m, sink_val);
            rescale = (sum > 0.0f) ? expf(m - sink_max) : 0.0f;
            final_sum = sum * rescale + expf(sink_val - sink_max);
        }
        s_rescale = rescale;
        s_inv = (final_sum > 0.0f) ? 1.0f / final_sum : 0.0f;
    }
    __syncthreads();
    float rescale = s_rescale, inv = s_inv;

    // Pass 3: out[d] = (sum_i e_i * V[i,d]) * rescale * inv.
    for (unsigned d = tid; d < hd; d += blockDim.x) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
        const size_t vo = (size_t)kv_head * hd + d;
        const size_t kv_stride = (size_t)pc.n_kv_heads * hd;
        unsigned i = 0u;
#define ZINC_KEY(j) ((size_t)(List ? s_keys[j] : (j)))
        for (; i + 8u <= seq_len; i += 8u) {
            acc0 += s_scores[i] * zinc_kv_read(v, vo + ZINC_KEY(i) * kv_stride);
            acc1 += s_scores[i + 1u] * zinc_kv_read(v, vo + ZINC_KEY(i + 1u) * kv_stride);
            acc2 += s_scores[i + 2u] * zinc_kv_read(v, vo + ZINC_KEY(i + 2u) * kv_stride);
            acc3 += s_scores[i + 3u] * zinc_kv_read(v, vo + ZINC_KEY(i + 3u) * kv_stride);
            acc4 += s_scores[i + 4u] * zinc_kv_read(v, vo + ZINC_KEY(i + 4u) * kv_stride);
            acc5 += s_scores[i + 5u] * zinc_kv_read(v, vo + ZINC_KEY(i + 5u) * kv_stride);
            acc6 += s_scores[i + 6u] * zinc_kv_read(v, vo + ZINC_KEY(i + 6u) * kv_stride);
            acc7 += s_scores[i + 7u] * zinc_kv_read(v, vo + ZINC_KEY(i + 7u) * kv_stride);
        }
        float acc = ((acc0 + acc4) + (acc2 + acc6))
            + ((acc1 + acc5) + (acc3 + acc7));
        for (; i < seq_len; ++i)
            acc += s_scores[i] * zinc_kv_read(v, vo + ZINC_KEY(i) * kv_stride);
#undef ZINC_KEY
        out[(size_t)head * hd + d] = acc * rescale * inv;
    }
}

// blockIdx.y selects a row of consecutive queries (a speculative verify):
// row r attends to pc.seq_len + r keys, exactly as decode at that position.
// Dynamic shared memory: (pc.seq_len + rows - 1) floats.
extern "C" __global__ void naive_attention(const float* q, const float* k, const float* v,
                                           const float* sinks, float* out, AttnPush pc ZINC_DYN_SMEM_PARAM) {
    const size_t row = (size_t)blockIdx.y * pc.n_heads * pc.head_dim;
    zinc_naive_attention<false>(q + row, k, v, sinks, out + row, pc, pc.seq_len + blockIdx.y, nullptr ZINC_DYN_SMEM_HARG);
}

// Decode attention over the cache positions list[1 .. 1 + list[0]] (Qwen4
// QSA). Dynamic shared memory: 8 bytes per listed key.
extern "C" __global__ void naive_attention_list(const float* q, const float* k, const float* v,
                                                const float* sinks, float* out, const unsigned* list, AttnPush pc ZINC_DYN_SMEM_PARAM) {
    zinc_naive_attention<true>(q, k, v, sinks, out, pc, list[0], list + 1 ZINC_DYN_SMEM_HARG);
}

// Q8-cache twins of naive_attention and naive_attention_list (ZINC_KV_CACHE=q8).
extern "C" __global__ void naive_attention_q8kv(const float* q, const ZincKvQ8* k, const ZincKvQ8* v,
                                                const float* sinks, float* out, AttnPush pc ZINC_DYN_SMEM_PARAM) {
    const size_t row = (size_t)blockIdx.y * pc.n_heads * pc.head_dim;
    zinc_naive_attention<false, ZincKvQ8>(q + row, k, v, sinks, out + row, pc, pc.seq_len + blockIdx.y, nullptr ZINC_DYN_SMEM_HARG);
}
extern "C" __global__ void naive_attention_list_q8kv(const float* q, const ZincKvQ8* k, const ZincKvQ8* v,
                                                     const float* sinks, float* out, const unsigned* list, AttnPush pc ZINC_DYN_SMEM_PARAM) {
    zinc_naive_attention<true, ZincKvQ8>(q, k, v, sinks, out, pc, list[0], list + 1 ZINC_DYN_SMEM_HARG);
}

// Split-key decode attention (flash decoding) for grouped-query heads. Block
// (kv_head, split) attends to `chunk` consecutive keys of the sequence, or of
// the key list list[1 .. 1 + list[0]] (Qwen4 QSA), for all query heads of the
// KV head, so each K and V row is read once. It walks the chunk in tiles of 32
// keys with an online softmax and writes, per query head, an unnormalized
// partial: head_dim accumulators, then its max and sum. Block = 256 threads;
// head_dim <= 256 and a multiple of 4; at most 8 query heads per KV head.
// Rows of consecutive queries (a speculative verify, row_block_keys != 0):
// blockIdx.z (attention_split) or blockIdx.y (attention_split_combine) is the
// row, which attends to seq_len + row keys and splits them as decode would,
// min(row_max_splits, ceil(keys / row_block_keys)) ways; `splits` is then the
// partials' stride, the most any row uses. Without row_block_keys, every row
// splits `splits` ways in chunks of `chunk`, as decode does over a QSA key
// list; row r's list is then list[r * list_stride ..]. The launch's rows are
// row0, row0 + 1, ..., so one verify can take its rows' kernels in groups
// that share the partials' stride.
struct AttnSplitPush {
    unsigned head_dim, n_heads, n_kv_heads, seq_len, attn_scale_bits, sink_offset, chunk, splits;
    unsigned row_block_keys, row_max_splits, row0, list_stride;
};
__device__ __forceinline__ void zinc_attention_split_row(AttnSplitPush& pc, unsigned row, unsigned& used) {
    used = pc.splits;
    if (pc.row_block_keys == 0u) return;
    const unsigned n = pc.seq_len + row;
    used = min(pc.row_max_splits, (n + pc.row_block_keys - 1u) / pc.row_block_keys);
    pc.seq_len = n;
    pc.chunk = (n + used - 1u) / used;
}
template <bool List, typename Kv = float>
__device__ __forceinline__ void zinc_attention_split(const float* q, const Kv* k, const Kv* v,
                                                     const unsigned* list, float* part, AttnSplitPush pc,
                                                     const unsigned r) {
    __shared__ float4 qs[8 * 64];
    __shared__ float s_p[8][32];
    __shared__ unsigned s_key[32];
    __shared__ float s_max[8], s_sum[8], s_rescale[8];
    unsigned used;
    zinc_attention_split_row(pc, r, used);
    q += (size_t)r * pc.n_heads * pc.head_dim;
    part += (size_t)r * pc.n_heads * pc.splits * (pc.head_dim + 2u);
    if (List) list += (size_t)r * pc.list_stride;
    const unsigned kv_head = blockIdx.x, split = blockIdx.y, tid = threadIdx.x;
    const unsigned lane = tid & 31u, warp = tid >> 5;
    const unsigned hd = pc.head_dim, nd4 = hd >> 2, group = pc.n_heads / pc.n_kv_heads, h0 = kv_head * group;
    const unsigned n = List ? list[0] : pc.seq_len;
    const unsigned begin = min(n, split * pc.chunk), end = min(n, begin + pc.chunk);
    const size_t kv_stride = (size_t)pc.n_kv_heads * hd;
    const float scale = pc.attn_scale_bits ? __uint_as_float(pc.attn_scale_bits) : rsqrtf((float)hd);
    for (unsigned i = tid; i < group * nd4; i += blockDim.x) qs[i] = ((const float4*)(q + (size_t)h0 * hd))[i];
    if (tid < 8u) { s_max[tid] = -3.4e38f; s_sum[tid] = 0.0f; s_rescale[tid] = 0.0f; }
    float acc[8] = {};
    __syncthreads();
    for (unsigned t0 = begin; t0 < end; t0 += 32u) {
        const unsigned count = min(32u, end - t0);
        // A warp per key scores it against every query head of the group. The
        // loop bounds are per warp and the block is 256 threads with no early
        // return, so each lane exchange below runs with the whole warp (DPP).
        for (unsigned i = warp; i < count; i += 8u) {
            const unsigned key = List ? list[1u + t0 + i] : t0 + i;
            const size_t ko = (size_t)key * kv_stride + (size_t)kv_head * hd;
            float dot[8] = {};
            for (unsigned d4 = lane; d4 < nd4; d4 += 32u) {
                const float4 kk = zinc_kv_load4(k, ko + 4u * d4);
                #pragma unroll
                for (unsigned h = 0u; h < 8u; ++h)
                    if (h < group) dot[h] += zinc_float4_dot(qs[h * nd4 + d4], kk);
            }
            #pragma unroll
            for (unsigned h = 0u; h < 8u; ++h) {
                if (h >= group) break;
                float x = dot[h];
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) x += zinc_shfl_xor(x, o);
                if (lane == 0u) s_p[h][i] = x * scale;
            }
            if (lane == 0u) s_key[i] = key;
        }
        __syncthreads();
        // Online softmax: warp h owns query head h, lane j the tile's key j.
        if (warp < group) {
            const float prev = s_max[warp];
            const float x = lane < count ? s_p[warp][lane] : -3.4e38f;
            float m = x;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, zinc_shfl_xor(m, o));
            const float next = fmaxf(prev, m);
            const float e = lane < count ? expf(x - next) : 0.0f;
            float sum = e;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += zinc_shfl_xor(sum, o);
            s_p[warp][lane] = e;
            if (lane == 0u) {
                const float r = expf(prev - next);
                s_rescale[warp] = r;
                s_max[warp] = next;
                s_sum[warp] = s_sum[warp] * r + sum;
            }
        }
        __syncthreads();
        if (tid < hd) {
            const size_t vo = (size_t)kv_head * hd + tid;
            #pragma unroll
            for (unsigned h = 0u; h < 8u; ++h) acc[h] *= s_rescale[h];
            #pragma unroll 8
            for (unsigned i = 0u; i < count; ++i) {
                const float vv = zinc_kv_read(v, vo + (size_t)s_key[i] * kv_stride);
                #pragma unroll
                for (unsigned h = 0u; h < 8u; ++h)
                    if (h < group) acc[h] += s_p[h][i] * vv;
            }
        }
        // Finish the V reads before the next tile overwrites s_p and s_key.
        __syncthreads();
    }
    #pragma unroll
    for (unsigned h = 0u; h < 8u; ++h) {
        if (h >= group) break;
        float* out = part + ((size_t)(h0 + h) * pc.splits + split) * (hd + 2u);
        if (tid < hd) out[tid] = acc[h];
        if (tid == 0u) { out[hd] = s_max[h]; out[hd + 1u] = s_sum[h]; }
    }
}

extern "C" __global__ void attention_split(const float* q, const float* k, const float* v, float* part, AttnSplitPush pc) {
    zinc_attention_split<false>(q, k, v, nullptr, part, pc, pc.row0 + blockIdx.z);
}

extern "C" __global__ void attention_split_list(const float* q, const float* k, const float* v,
                                                const unsigned* list, float* part, AttnSplitPush pc) {
    zinc_attention_split<true>(q, k, v, list, part, pc, pc.row0 + blockIdx.z);
}

// Q8-cache twins of attention_split and attention_split_list.
extern "C" __global__ void attention_split_q8kv(const float* q, const ZincKvQ8* k, const ZincKvQ8* v, float* part, AttnSplitPush pc) {
    zinc_attention_split<false, ZincKvQ8>(q, k, v, nullptr, part, pc, pc.row0 + blockIdx.z);
}
extern "C" __global__ void attention_split_list_q8kv(const float* q, const ZincKvQ8* k, const ZincKvQ8* v,
                                                     const unsigned* list, float* part, AttnSplitPush pc) {
    zinc_attention_split<true, ZincKvQ8>(q, k, v, list, part, pc, pc.row0 + blockIdx.z);
}

// Merge the split partials of each query head (grid = n_heads, block = 256,
// splits <= 256) and apply the sink like naive_attention. Row r's partials
// and output; with `gate`, each output times sigmoid of row r's gate, as
// sigmoid_mul would multiply the stored value. With Ahead (a multiple of 4),
// each step loads Ahead partials before its first add, then adds them in the
// order of the 4-wide loop: accumulator j % 4 takes split s + j, so the
// floats are the same and only the loads overlap.
template <unsigned Ahead = 0u>
__device__ __forceinline__ void zinc_attention_split_combine(const float* part, const float* sinks, float* out,
                                                             AttnSplitPush pc, const unsigned r, const float* gate = nullptr) {
    __shared__ float s_w[256], s_l[256];
    unsigned used;
    zinc_attention_split_row(pc, r, used);
    part += (size_t)r * pc.n_heads * pc.splits * (pc.head_dim + 2u);
    out += (size_t)r * pc.n_heads * pc.head_dim;
    const unsigned stride = pc.splits;
    pc.splits = used;
    const unsigned head = blockIdx.x, tid = threadIdx.x, hd = pc.head_dim, row = hd + 2u;
    const float* ph = part + (size_t)head * stride * row;
    if (tid < pc.splits) s_w[tid] = ph[(size_t)tid * row + hd];
    __syncthreads();
    float m = -3.4e38f;
    for (unsigned s = 0; s < pc.splits; ++s) m = fmaxf(m, s_w[s]);
    __syncthreads();
    if (tid < pc.splits) {
        const float w = expf(s_w[tid] - m);
        s_l[tid] = ph[(size_t)tid * row + hd + 1u] * w;
        s_w[tid] = w;
    }
    __syncthreads();
    float sum = 0.0f;
    for (unsigned s = 0; s < pc.splits; ++s) sum += s_l[s];
    if (tid >= hd) return;
    float a[4] = {};
    unsigned s = 0;
    if constexpr (Ahead != 0u) {
        static_assert(Ahead % 4u == 0u, "the 4-wide loop continues at a multiple of 4");
        for (; s + Ahead <= pc.splits; s += Ahead) {
            float p[Ahead];
            #pragma unroll
            for (unsigned j = 0u; j < Ahead; ++j) p[j] = ph[(size_t)(s + j) * row + tid];
            #pragma unroll
            for (unsigned j = 0u; j < Ahead; ++j) a[j & 3u] += s_w[s + j] * p[j];
        }
    }
    for (; s + 4u <= pc.splits; s += 4u) {
        #pragma unroll
        for (unsigned j = 0u; j < 4u; ++j) a[j] += s_w[s + j] * ph[(size_t)(s + j) * row + tid];
    }
    for (; s < pc.splits; ++s) a[0] += s_w[s] * ph[(size_t)s * row + tid];
    const float acc = (a[0] + a[2]) + (a[1] + a[3]);
    float rescale = 1.0f, total = sum;
    const float sink = sinks[pc.sink_offset + head];
    if (sink == sink) {
        const float sm = fmaxf(m, sink);
        rescale = sum > 0.0f ? expf(m - sm) : 0.0f;
        total = sum * rescale + expf(sink - sm);
    }
    float y = total > 0.0f ? acc * rescale / total : 0.0f;
    if (gate) {
        const float g = gate[((size_t)r * pc.n_heads + head) * hd + tid];
        y = y * (1.0f / (1.0f + expf(-g)));
    }
    out[(size_t)head * hd + tid] = y;
}

extern "C" __global__ void attention_split_combine(const float* part, const float* sinks, float* out, AttnSplitPush pc) {
    zinc_attention_split_combine(part, sinks, out, pc, pc.row0 + blockIdx.y);
}
// attention_split_combine and then sigmoid_mul(out, gate) in one launch: each
// output is the combine's value times sigmoid_mul's 1 / (1 + exp(-g)) of its
// gate, the same floats, so it matches the two launches bit for bit. Qwen4
// decode gates its attention this way. Arguments: part, sinks, gate, out.
extern "C" __global__ void attention_split_combine_gate(const float* part, const float* sinks, const float* gate, float* out,
                                                        AttnSplitPush pc) {
    zinc_attention_split_combine(part, sinks, out, pc, pc.row0 + blockIdx.y, gate);
}
// attention_split_combine_gate with 32 partials loaded per step: the same
// adds in the same order, so the same output words. One block per head waits
// on one load at a time in the 4-wide loop; on the R9700 this takes the
// combine from 10.1 to 7.0 us at QSA's 129 splits (62 VGPRs against 19).
// ZINC_COMBINE_AHEAD=0 keeps attention_split_combine_gate.
extern "C" __global__ void attention_split_combine_gate_ahead(const float* part, const float* sinks, const float* gate, float* out,
                                                              AttnSplitPush pc) {
    zinc_attention_split_combine<32u>(part, sinks, out, pc, pc.row0 + blockIdx.y, gate);
}

// Qwen4's slot rows (S2/S3 of the launch plan): split attention over a QSA
// key list for several rows of one decode pass, each on its own slot's cache.
// Table entry i (blockIdx.z, or blockIdx.y in the combine) is pass row
// row[i], which reads its query, key list and partials at that row, as the
// row's own launch reads them at row 0, and its slot's K and V kv_stride
// bytes apart. Each entry runs attention_split_list's (or the combine's) body
// unchanged; the rows' slots may repeat, since nothing here writes the cache.
#define ZINC_SLOT_ROWS_MAX 8u
struct ZincSlotRows {
    unsigned n;
    unsigned row[ZINC_SLOT_ROWS_MAX], slot[ZINC_SLOT_ROWS_MAX], pos[ZINC_SLOT_ROWS_MAX];
};
struct AttnSplitRowsPush { AttnSplitPush a; unsigned kv_stride; ZincSlotRows t; };
template <typename Kv>
__device__ __forceinline__ void zinc_attention_split_list_rows(const float* q, const Kv* k, const Kv* v,
                                                               const unsigned* list, float* part, const AttnSplitRowsPush& pc) {
    const unsigned i = blockIdx.z;
    const size_t off = (size_t)pc.t.slot[i] * pc.kv_stride;
    zinc_attention_split<true, Kv>(q, (const Kv*)((const char*)k + off), (const Kv*)((const char*)v + off), list, part,
                                   pc.a, pc.t.row[i]);
}
extern "C" __global__ void attention_split_list_rows(const float* q, const float* k, const float* v,
                                                     const unsigned* list, float* part, AttnSplitRowsPush pc) {
    zinc_attention_split_list_rows<float>(q, k, v, list, part, pc);
}
extern "C" __global__ void attention_split_list_q8kv_rows(const float* q, const ZincKvQ8* k, const ZincKvQ8* v,
                                                          const unsigned* list, float* part, AttnSplitRowsPush pc) {
    zinc_attention_split_list_rows<ZincKvQ8>(q, k, v, list, part, pc);
}
extern "C" __global__ void attention_split_combine_rows(const float* part, const float* sinks, float* out, AttnSplitRowsPush pc) {
    zinc_attention_split_combine(part, sinks, out, pc.a, pc.t.row[blockIdx.y]);
}

// ---- ssm_delta_net (port of ssm_delta_net.comp) -----------------------------
// Gated delta-net autoregressive selective scan. One block per (head,row), one
// state column per thread (blockDim == head_v_dim, must be a multiple of 32).
// State [dt_rank][head_v_dim][head_v_dim] carries across the n_tok token loop:
// per token — L2-norm Q/K per group, gate=exp(softplus(alpha+dt_bias)*ssm_a),
// beta=sigmoid; decay state*=gate; sk=<state,k>; d=beta*(v-sk); state+=k*d;
// readout o=<state,q>. Unfused scalar form (perf/coopmat fusion is M3).
struct DeltaNetPush {
    unsigned d_inner, dt_rank, head_v_dim, d_state, n_group;
    unsigned ssm_a_is_f16, dt_bias_is_f16, has_dt_bias, has_ssm_a;
    unsigned n_tok, conv_stride_tok, ab_stride_tok, y_stride_tok;
    unsigned preprocessed;
};

#if !defined(ZINC_INTEL) // Intel IGC fails to compile this kernel; forward_cuda selects the warp variants there
extern "C" __global__ void ssm_delta_net(
    const float* conv_out, const unsigned char* dt_bias, const float* alpha,
    const float* beta, const unsigned char* ssm_a, float* state, float* out_data,
    DeltaNetPush pc) {
    // State stored transposed: state[h][col][row] — col-major for coalesced
    // warp access in ssm_delta_net_warp. Block kernel adapts by swapping
    // row/col roles: blockIdx.y = col, threadIdx.x = row.
    unsigned h = blockIdx.x;
    unsigned col = blockIdx.y;
    unsigned row = threadIdx.x;                  // 0..head_v_dim-1
    if (h >= pc.dt_rank || col >= pc.head_v_dim) return;
    unsigned hv = pc.head_v_dim;
    unsigned qk_dim = pc.d_state * pc.n_group;
    unsigned k_len = (hv < pc.d_state) ? hv : pc.d_state;
    size_t col_base = ((size_t)h * hv + col) * hv;
    float rs = state[col_base + row];            // state[h][col][row]

    float dt_bias_val = 0.0f;
    if (pc.has_dt_bias != 0u)
        dt_bias_val = pc.dt_bias_is_f16 ? zinc_half_to_float(((const unsigned short*)dt_bias)[h])
                                        : ((const float*)dt_bias)[h];
    float ssm_a_val = 0.0f;
    if (pc.has_ssm_a != 0u)
        ssm_a_val = pc.ssm_a_is_f16 ? zinc_half_to_float(((const unsigned short*)ssm_a)[h])
                                    : ((const float*)ssm_a)[h];
    unsigned k_hi = (pc.n_group == pc.dt_rank) ? h : (h % pc.n_group);

    __shared__ float s_g, s_b;

    for (unsigned t = 0; t < pc.n_tok; t++) {
        unsigned conv_base = t * pc.conv_stride_tok;
        unsigned q_off = conv_base + k_hi * pc.d_state;
        unsigned k_off = conv_base + qk_dim + k_hi * pc.d_state;
        unsigned v_off = conv_base + 2u * qk_dim + h * hv;

        float sq = (row < k_len) ? conv_out[q_off + row] : 0.0f;
        float skv = (row < k_len) ? conv_out[k_off + row] : 0.0f;
        if (pc.preprocessed == 0u) {
            float sumq = zinc_block_reduce_sum_all(sq * sq);
            float sumk = zinc_block_reduce_sum_all(skv * skv);
            sq *= rsqrtf(fmaxf(sumq, 1e-12f)) / sqrtf((float)pc.d_state);
            skv *= rsqrtf(fmaxf(sumk, 1e-12f));
        }

        float g, b;
        if (pc.preprocessed != 0u) {
            const size_t ab = (size_t)t * pc.ab_stride_tok + h;
            g = alpha[ab];
            b = beta[ab];
        } else {
            if (row == 0) {
                float a = alpha[t * pc.ab_stride_tok + h] + dt_bias_val;
                float sp = logf(1.0f + expf(a));               // softplus
                float gate_val = (pc.has_ssm_a != 0u) ? (sp * ssm_a_val) : (-sp);
                s_g = expf(gate_val);
                s_b = 1.0f / (1.0f + expf(-beta[t * pc.ab_stride_tok + h]));
            }
            __syncthreads();
            g = s_g;
            b = s_b;
        }

        float v_val = conv_out[v_off + col];
        rs *= g;                                            // decay
        float sk = zinc_block_reduce_sum_all((row < k_len) ? rs * skv : 0.0f);
        float d = b * (v_val - sk);
        if (row < k_len) rs += skv * d;                     // rank-1 update
        float o = zinc_block_reduce_sum_all((row < k_len) ? rs * sq : 0.0f);  // readout
        if (row == 0) out_data[t * pc.y_stride_tok + h * hv + col] = o;
        __syncthreads();
    }
    state[col_base + row] = rs;                             // write final state
}
#endif // !ZINC_INTEL

// ---- ssm_delta_net_warp (warp-level scan — no __syncthreads in hot loop) -----
// Gated delta-net approach: each WARP owns one column,
// state elements spread across lanes (rows_per_lane = head_v_dim/warp_size).
// ALL reductions use __shfl_down_sync (warp-level) — ZERO __syncthreads per
// token iteration. Eliminates the 2048 barriers that made the old kernel 60%
// of prefill time.
//
// KNOWN BUG (discovered 2026-06-30): This kernel computes S^T @ k (column-wise
// dot product) while the block kernel (ssm_delta_net) computes S @ k (row-wise
// dot product). These produce DIFFERENT states for n_tok > 1:
//
//   Block kernel: sk[row] = sum_col S[row][col] * k[col] → d[row], S += d ⊗ k
//   Warp kernel:  sk[col] = sum_row S[row][col] * k[row] → d[col], S += k ⊗ d
//
// For T=1 with S_0=0 they're identical (sk=0 → d=beta*v → same rank-1 update).
// For T>1 they diverge, compounding across layers. The 35B MoE model amplifies
// this divergence into garbage output.
//
// FIX: Block kernel is used for all T>1 prefill (see forward_cuda.zig).
// This warp kernel is ONLY safe for T=1 decode.
//
// Grid: (dt_rank, ceilDiv(head_v_dim, N_WARPS))
// Block: (32, N_WARPS) = 128 threads
// Each warp (threadIdx.y) owns column = blockIdx.y * N_WARPS + threadIdx.y.
struct DeltaNetWarpPush {
    unsigned dt_rank, head_v_dim, d_state, n_group;
    unsigned ssm_a_is_f16, dt_bias_is_f16, has_dt_bias, has_ssm_a;
    unsigned n_tok, conv_stride_tok, ab_stride_tok, y_stride_tok;
};

#define DN_WARP_SIZE 32
#define DN_N_WARPS 4
#define DN_MAX_ROWS_PER_LANE 4  // head_v_dim(128) / warp_size(32) = 4

// Normalize each Q/K group and activate each head's gate/beta exactly once per
// token. The recurrent scan previously repeated this invariant work for every
// state row (128 times per head on Qwen 3.8 27B). Q/K are rewritten in place;
// alpha and beta become the activated scalar values consumed by the scan.
struct DeltaNetPreparePush {
    unsigned dt_rank, d_state, n_group;
    unsigned ssm_a_is_f16, dt_bias_is_f16, has_dt_bias, has_ssm_a;
    unsigned n_tok, conv_stride_tok, ab_stride_tok;
};

extern "C" __global__ __launch_bounds__(128, 8) void ssm_delta_net_prepare(
    float* conv_out, const unsigned char* dt_bias, float* alpha, float* beta,
    const unsigned char* ssm_a, DeltaNetPreparePush pc)
{
    const unsigned group = blockIdx.x;
    const unsigned t = blockIdx.y;
    const unsigned lane = threadIdx.x;
    if (t >= pc.n_tok) return;

    if (group < pc.n_group) {
        const unsigned qk_dim = pc.d_state * pc.n_group;
        const unsigned conv_base = t * pc.conv_stride_tok;
        const unsigned q_off = conv_base + group * pc.d_state;
        const unsigned k_off = conv_base + qk_dim + group * pc.d_state;
        const float q_val = (lane < pc.d_state) ? conv_out[q_off + lane] : 0.0f;
        const float k_val = (lane < pc.d_state) ? conv_out[k_off + lane] : 0.0f;
        const float sumq = zinc_block_reduce_sum_all(q_val * q_val);
        const float sumk = zinc_block_reduce_sum_all(k_val * k_val);
        const float q_rinv = rsqrtf(fmaxf(sumq, 1e-12f)) / sqrtf((float)pc.d_state);
        const float k_rinv = rsqrtf(fmaxf(sumk, 1e-12f));
        if (lane < pc.d_state) {
            conv_out[q_off + lane] = q_val * q_rinv;
            conv_out[k_off + lane] = k_val * k_rinv;
        }
    }

    if (lane == 0) {
        for (unsigned h = group; h < pc.dt_rank; h += pc.n_group) {
            float dt_bias_val = 0.0f;
            if (pc.has_dt_bias != 0u)
                dt_bias_val = pc.dt_bias_is_f16 ? zinc_half_to_float(((const unsigned short*)dt_bias)[h])
                                                : ((const float*)dt_bias)[h];
            float ssm_a_val = 0.0f;
            if (pc.has_ssm_a != 0u)
                ssm_a_val = pc.ssm_a_is_f16 ? zinc_half_to_float(((const unsigned short*)ssm_a)[h])
                                            : ((const float*)ssm_a)[h];
            const size_t ab = (size_t)t * pc.ab_stride_tok + h;
            const float sp = logf(1.0f + expf(alpha[ab] + dt_bias_val));
            alpha[ab] = (pc.has_ssm_a != 0u) ? expf(sp * ssm_a_val) : expf(-sp);
            beta[ab] = 1.0f / (1.0f + expf(-beta[ab]));
        }
    }
}

// State-compatible wave32 scan. Each warp owns one state column, as in the
// block kernel, but each lane carries rows lane+{0,32,64,96}. Four independent
// wave reductions reproduce the block kernel's four first-stage partials; the
// lane-0 combine uses the same (r0+r2)+(r1+r3) order as its second stage.
struct DeltaNetColWarpPush {
    unsigned dt_rank, head_v_dim, d_state, n_group;
    unsigned n_tok, conv_stride_tok, ab_stride_tok, y_stride_tok, fast_reduce;
};

__device__ __forceinline__ float zinc_warp_reduce_128_exact(float v0, float v1, float v2, float v3) {
    const float r0 = zinc_warp_reduce_sum(v0);
    const float r1 = zinc_warp_reduce_sum(v1);
    const float r2 = zinc_warp_reduce_sum(v2);
    const float r3 = zinc_warp_reduce_sum(v3);
    float total = 0.0f;
    if (threadIdx.x == 0) total = (r0 + r2) + (r1 + r3);
    return __shfl_sync(0xffffffffu, total, 0);
}

template <bool SAVE_HISTORY>
__device__ __forceinline__ void ssm_delta_net_col_warp_impl(
    const float* conv_out, const float* gate, const float* beta,
    float* state, float* out_data, ZINC_SPEC_HIST_PARAMS, DeltaNetColWarpPush pc)
{
    const unsigned h = blockIdx.x;
    const unsigned col = blockIdx.y * 4u + threadIdx.y;
    const unsigned lane = threadIdx.x;
    if (h >= pc.dt_rank || col >= pc.head_v_dim) return;

    const unsigned hv = pc.head_v_dim;
    const unsigned qk_dim = pc.d_state * pc.n_group;
    const unsigned group = (pc.n_group == pc.dt_rank) ? h : (h % pc.n_group);
    float s0 = state[((size_t)h * hv + col) * hv + lane];
    float s1 = (lane + 32u < hv) ? state[((size_t)h * hv + col) * hv + lane + 32u] : 0.0f;
    float s2 = (lane + 64u < hv) ? state[((size_t)h * hv + col) * hv + lane + 64u] : 0.0f;
    float s3 = (lane + 96u < hv) ? state[((size_t)h * hv + col) * hv + lane + 96u] : 0.0f;

    for (unsigned t = 0; t < pc.n_tok; t++) {
        const unsigned conv_base = t * pc.conv_stride_tok;
        const unsigned q_off = conv_base + group * pc.d_state;
        const unsigned k_off = conv_base + qk_dim + group * pc.d_state;
        const unsigned v_off = conv_base + 2u * qk_dim + h * hv;
        const float q0 = conv_out[q_off + lane];
        const float k0 = conv_out[k_off + lane];
        const float q1 = (lane + 32u < hv) ? conv_out[q_off + lane + 32u] : 0.0f;
        const float k1 = (lane + 32u < hv) ? conv_out[k_off + lane + 32u] : 0.0f;
        const float q2 = (lane + 64u < hv) ? conv_out[q_off + lane + 64u] : 0.0f;
        const float k2 = (lane + 64u < hv) ? conv_out[k_off + lane + 64u] : 0.0f;
        const float q3 = (lane + 96u < hv) ? conv_out[q_off + lane + 96u] : 0.0f;
        const float k3 = (lane + 96u < hv) ? conv_out[k_off + lane + 96u] : 0.0f;
        const size_t ab = (size_t)t * pc.ab_stride_tok + h;
        const float g = gate[ab];
        const float b = beta[ab];

        s0 *= g;
        s1 *= g;
        s2 *= g;
        s3 *= g;
        const float sk = pc.fast_reduce
            ? zinc_warp_reduce_sum_all(((s0 * k0 + s1 * k1) + s2 * k2) + s3 * k3)
            : zinc_warp_reduce_128_exact(s0 * k0, s1 * k1, s2 * k2, s3 * k3);
        const float d = b * (conv_out[v_off + col] - sk);
        s0 += k0 * d;
        s1 += k1 * d;
        s2 += k2 * d;
        s3 += k3 * d;
        const float o = pc.fast_reduce
            ? zinc_warp_reduce_sum_all(((s0 * q0 + s1 * q1) + s2 * q2) + s3 * q3)
            : zinc_warp_reduce_128_exact(s0 * q0, s1 * q1, s2 * q2, s3 * q3);
        if (lane == 0) out_data[t * pc.y_stride_tok + h * hv + col] = o;
        float* history = SAVE_HISTORY ? zinc_spec_history_row(ZINC_SPEC_HIST_ARGS, t, pc.n_tok) : nullptr;
        if (history != nullptr) {
            const size_t state_base = ((size_t)h * hv + col) * hv;
            history[state_base + lane] = s0;
            if (lane + 32u < hv) history[state_base + lane + 32u] = s1;
            if (lane + 64u < hv) history[state_base + lane + 64u] = s2;
            if (lane + 96u < hv) history[state_base + lane + 96u] = s3;
        }
    }

    state[((size_t)h * hv + col) * hv + lane] = s0;
    if (lane + 32u < hv) state[((size_t)h * hv + col) * hv + lane + 32u] = s1;
    if (lane + 64u < hv) state[((size_t)h * hv + col) * hv + lane + 64u] = s2;
    if (lane + 96u < hv) state[((size_t)h * hv + col) * hv + lane + 96u] = s3;
}

extern "C" __global__ __launch_bounds__(128, 8) void ssm_delta_net_col_warp(
    const float* conv_out, const float* gate, const float* beta,
    float* state, float* out_data, DeltaNetColWarpPush pc)
{
    ssm_delta_net_col_warp_impl<false>(conv_out, gate, beta, state, out_data, ZINC_SPEC_HIST_NONE, pc);
}

extern "C" __global__ __launch_bounds__(128, 8) void ssm_delta_net_col_warp_history(
    const float* conv_out, const float* gate, const float* beta,
    float* state, float* out_data, ZINC_SPEC_HIST_PARAMS, DeltaNetColWarpPush pc)
{
    ssm_delta_net_col_warp_impl<true>(conv_out, gate, beta, state, out_data, ZINC_SPEC_HIST_ARGS, pc);
}

// Prefill delta-net scan over prepared inputs (see ssm_delta_net_prepare) with
// each state column held in registers: LPC adjacent lanes share one column of
// d_state = 128 rows, RPL = 128 / LPC rows each, so the k and q dot products
// need log2(LPC) shuffles rather than a full-warp reduction. q and k, shared
// by every column of the head, are staged per token in LDS, and the next
// token's inputs load while the current one computes. Per token:
//   d = beta * (v - g * (S . k));  S = g * S + k * d;  out = S . q
// One wave32 per block covering 32 / LPC columns of head blockIdx.x.
// grid = (dt_rank, 4 * LPC). Requires d_state == head_v_dim == 128.
// Sum of v over the LPC adjacent lanes of a column, in __shfl_xor's order
// (offset LPC/2 first). On ROCm the exchanges are DPP quad permutes rather
// than ds_bpermute round trips through LDS; the adds are the same.
template <unsigned LPC>
__device__ __forceinline__ float zinc_lane_group_sum(float v) {
    static_assert(LPC == 1u || LPC == 2u || LPC == 4u, "lanes per column");
#ifdef ZINC_ROCM
    if constexpr (LPC >= 4u) // quad_perm(2, 3, 0, 1): lane ^ 2
        v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4E, 0xF, 0xF, false));
    if constexpr (LPC >= 2u) // quad_perm(1, 0, 3, 2): lane ^ 1
        v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xB1, 0xF, 0xF, false));
#else
#pragma unroll
    for (unsigned o = LPC / 2u; o > 0u; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
#endif
    return v;
}

template <unsigned LPC>
__device__ __forceinline__ void ssm_delta_net_regs_impl(
    const float* __restrict__ conv_out, const float* __restrict__ gate, const float* __restrict__ beta,
    float* __restrict__ state, float* __restrict__ out_data, DeltaNetColWarpPush pc)
{
    constexpr unsigned D = 128u;
    constexpr unsigned RPL = D / LPC;
    constexpr unsigned COLS = 32u / LPC;
    __shared__ __align__(16) float qk[2u * D];
    const unsigned h = blockIdx.x;
    const unsigned lane = threadIdx.x;
    const unsigned sub = lane % LPC;
    const unsigned col = blockIdx.y * COLS + lane / LPC;
    const unsigned qk_dim = D * pc.n_group;
    const unsigned group = (pc.n_group == pc.dt_rank) ? h : (h % pc.n_group);
    float* srow = state + ((size_t)h * D + col) * D + sub * RPL;

    float s[RPL];
#pragma unroll
    for (unsigned r = 0; r < RPL; r += 4u) {
        const float4 v4 = *(const float4*)(srow + r);
        s[r] = v4.x; s[r + 1u] = v4.y; s[r + 2u] = v4.z; s[r + 3u] = v4.w;
    }

    float4 nq = make_float4(0.f, 0.f, 0.f, 0.f), nk = nq;
    float nv = 0.0f, ng = 0.0f, nb = 0.0f;
    if (pc.n_tok > 0u) {
        nq = ((const float4*)(conv_out + group * D))[lane];
        nk = ((const float4*)(conv_out + qk_dim + group * D))[lane];
        nv = conv_out[2u * qk_dim + h * D + col];
        ng = gate[h];
        nb = beta[h];
    }
    for (unsigned t = 0; t < pc.n_tok; ++t) {
        __syncthreads(); // the previous token's readers are done with qk
        ((float4*)qk)[lane] = nq;
        ((float4*)(qk + D))[lane] = nk;
        const float v = nv, g = ng, b = nb;
        __syncthreads();
        if (t + 1u < pc.n_tok) {
            const size_t base = (size_t)(t + 1u) * pc.conv_stride_tok;
            nq = ((const float4*)(conv_out + base + group * D))[lane];
            nk = ((const float4*)(conv_out + base + qk_dim + group * D))[lane];
            nv = conv_out[base + 2u * qk_dim + h * D + col];
            const size_t ab = (size_t)(t + 1u) * pc.ab_stride_tok + h;
            ng = gate[ab];
            nb = beta[ab];
        }
        const float* kk = qk + D + sub * RPL;
        const float* qq = qk + sub * RPL;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
        for (unsigned r = 0; r < RPL; r += 4u) {
            const float4 k4 = *(const float4*)(kk + r);
            a0 = fmaf(s[r], k4.x, a0);
            a1 = fmaf(s[r + 1u], k4.y, a1);
            a2 = fmaf(s[r + 2u], k4.z, a2);
            a3 = fmaf(s[r + 3u], k4.w, a3);
        }
        const float sk = zinc_lane_group_sum<LPC>((a0 + a1) + (a2 + a3));
        const float d = b * (v - g * sk);
        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
#pragma unroll
        for (unsigned r = 0; r < RPL; r += 4u) {
            const float4 k4 = *(const float4*)(kk + r);
            const float4 q4 = *(const float4*)(qq + r);
            s[r] = fmaf(g, s[r], k4.x * d);
            s[r + 1u] = fmaf(g, s[r + 1u], k4.y * d);
            s[r + 2u] = fmaf(g, s[r + 2u], k4.z * d);
            s[r + 3u] = fmaf(g, s[r + 3u], k4.w * d);
            c0 = fmaf(s[r], q4.x, c0);
            c1 = fmaf(s[r + 1u], q4.y, c1);
            c2 = fmaf(s[r + 2u], q4.z, c2);
            c3 = fmaf(s[r + 3u], q4.w, c3);
        }
        const float o = zinc_lane_group_sum<LPC>((c0 + c1) + (c2 + c3));
        if (sub == 0u) out_data[(size_t)t * pc.y_stride_tok + h * D + col] = o;
    }

#pragma unroll
    for (unsigned r = 0; r < RPL; r += 4u)
        *(float4*)(srow + r) = make_float4(s[r], s[r + 1u], s[r + 2u], s[r + 3u]);
}

// The scans run two waves per SIMD (256 blocks of one wave), so occupancy
// buys nothing; let the compiler spend registers on loads in flight.
#ifdef ZINC_ROCM
#define ZINC_LOW_OCCUPANCY __attribute__((amdgpu_waves_per_eu(1, 2)))
#else
#define ZINC_LOW_OCCUPANCY
#endif
#ifdef ZINC_ROCM
// Lane L of this lane's 16-lane row (DPP row_share).
template <int L>
__device__ __forceinline__ float zinc_row_share(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x150 + L, 0xF, 0xF, false));
}
// The same lane of the wave's other 16-lane row (lane ^ 16).
__device__ __forceinline__ float zinc_other_row(float v) {
    const int i = __builtin_bit_cast(int, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(i, i, 0x76543210, 0xfedcba98, false, false));
}

// ssm_delta_net_regs2's scan without LDS. Lanes c and c + 16 share column c
// of the block's 16 (rows 0-63 and 64-127). Each lane loads its own float4
// of the token's q and k (row 64 * half + 4 * c), and the 64 values a lane
// needs are DPP row_share broadcasts of its row's lanes, so the vectors are
// never staged through LDS, whose bandwidth bounded regs2. Every value is
// computed in regs2's order (each half's four accumulators, then the two
// halves summed), so the results are bit for bit those of regs2.
// grid = (dt_rank, 8), block = 32. Requires d_state == head_v_dim == 128.
#define ZINC_DN_DOT(L)                                                              \
    a0 = fmaf(s[4 * L], zinc_row_share<L>(k4.x), a0);                            \
    a1 = fmaf(s[4 * L + 1], zinc_row_share<L>(k4.y), a1);                        \
    a2 = fmaf(s[4 * L + 2], zinc_row_share<L>(k4.z), a2);                        \
    a3 = fmaf(s[4 * L + 3], zinc_row_share<L>(k4.w), a3);
#define ZINC_DN_UPD(L)                                                              \
    s[4 * L] = fmaf(g, s[4 * L], zinc_row_share<L>(k4.x) * d);                   \
    s[4 * L + 1] = fmaf(g, s[4 * L + 1], zinc_row_share<L>(k4.y) * d);           \
    s[4 * L + 2] = fmaf(g, s[4 * L + 2], zinc_row_share<L>(k4.z) * d);           \
    s[4 * L + 3] = fmaf(g, s[4 * L + 3], zinc_row_share<L>(k4.w) * d);           \
    c0 = fmaf(s[4 * L], zinc_row_share<L>(q4.x), c0);                            \
    c1 = fmaf(s[4 * L + 1], zinc_row_share<L>(q4.y), c1);                        \
    c2 = fmaf(s[4 * L + 2], zinc_row_share<L>(q4.z), c2);                        \
    c3 = fmaf(s[4 * L + 3], zinc_row_share<L>(q4.w), c3);
extern "C" __global__ __launch_bounds__(32) ZINC_LOW_OCCUPANCY void ssm_delta_net_dpp(
    const float* __restrict__ conv_out, const float* __restrict__ gate, const float* __restrict__ beta,
    float* __restrict__ state, float* __restrict__ out_data, DeltaNetColWarpPush pc)
{
    constexpr unsigned D = 128u, RPL = 64u;
    const unsigned h = blockIdx.x;
    const unsigned lane = threadIdx.x;
    const unsigned half = lane >> 4;
    const unsigned col = blockIdx.y * 16u + (lane & 15u);
    const unsigned qk_dim = D * pc.n_group;
    const unsigned group = (pc.n_group == pc.dt_rank) ? h : (h % pc.n_group);
    float* srow = state + ((size_t)h * D + col) * D + half * RPL;

    float s[RPL];
#pragma unroll
    for (unsigned r = 0; r < RPL; r += 4u) {
        const float4 v4 = *(const float4*)(srow + r);
        s[r] = v4.x; s[r + 1u] = v4.y; s[r + 2u] = v4.z; s[r + 3u] = v4.w;
    }
    float4 nq = make_float4(0.f, 0.f, 0.f, 0.f), nk = nq;
    float nv = 0.0f, ng = 0.0f, nb = 0.0f;
    if (pc.n_tok > 0u) {
        nq = ((const float4*)(conv_out + group * D))[lane];
        nk = ((const float4*)(conv_out + qk_dim + group * D))[lane];
        nv = conv_out[2u * qk_dim + h * D + col];
        ng = gate[h];
        nb = beta[h];
    }
    for (unsigned t = 0; t < pc.n_tok; ++t) {
        const float4 q4 = nq, k4 = nk;
        const float v = nv, g = ng, b = nb;
        if (t + 1u < pc.n_tok) {
            const size_t base = (size_t)(t + 1u) * pc.conv_stride_tok;
            nq = ((const float4*)(conv_out + base + group * D))[lane];
            nk = ((const float4*)(conv_out + base + qk_dim + group * D))[lane];
            nv = conv_out[base + 2u * qk_dim + h * D + col];
            const size_t ab = (size_t)(t + 1u) * pc.ab_stride_tok + h;
            ng = gate[ab];
            nb = beta[ab];
        }
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        ZINC_DN_DOT(0)
        ZINC_DN_DOT(1)
        ZINC_DN_DOT(2)
        ZINC_DN_DOT(3)
        ZINC_DN_DOT(4)
        ZINC_DN_DOT(5)
        ZINC_DN_DOT(6)
        ZINC_DN_DOT(7)
        ZINC_DN_DOT(8)
        ZINC_DN_DOT(9)
        ZINC_DN_DOT(10)
        ZINC_DN_DOT(11)
        ZINC_DN_DOT(12)
        ZINC_DN_DOT(13)
        ZINC_DN_DOT(14)
        ZINC_DN_DOT(15)
        float sk = (a0 + a1) + (a2 + a3);
        sk += zinc_other_row(sk);
        const float d = b * (v - g * sk);
        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
        ZINC_DN_UPD(0)
        ZINC_DN_UPD(1)
        ZINC_DN_UPD(2)
        ZINC_DN_UPD(3)
        ZINC_DN_UPD(4)
        ZINC_DN_UPD(5)
        ZINC_DN_UPD(6)
        ZINC_DN_UPD(7)
        ZINC_DN_UPD(8)
        ZINC_DN_UPD(9)
        ZINC_DN_UPD(10)
        ZINC_DN_UPD(11)
        ZINC_DN_UPD(12)
        ZINC_DN_UPD(13)
        ZINC_DN_UPD(14)
        ZINC_DN_UPD(15)
        float o = (c0 + c1) + (c2 + c3);
        o += zinc_other_row(o);
        if (half == 0u) out_data[(size_t)t * pc.y_stride_tok + h * D + col] = o;
    }
#pragma unroll
    for (unsigned r = 0; r < RPL; r += 4u)
        *(float4*)(srow + r) = make_float4(s[r], s[r + 1u], s[r + 2u], s[r + 3u]);
}
#undef ZINC_DN_DOT
#undef ZINC_DN_UPD
#else
extern "C" __global__ void ssm_delta_net_dpp() {}
#endif

extern "C" __global__ __launch_bounds__(32) void ssm_delta_net_regs1(
    const float* conv_out, const float* gate, const float* beta, float* state, float* out_data, DeltaNetColWarpPush pc)
{
    ssm_delta_net_regs_impl<1u>(conv_out, gate, beta, state, out_data, pc);
}
extern "C" __global__ __launch_bounds__(32) void ssm_delta_net_regs2(
    const float* conv_out, const float* gate, const float* beta, float* state, float* out_data, DeltaNetColWarpPush pc)
{
    ssm_delta_net_regs_impl<2u>(conv_out, gate, beta, state, out_data, pc);
}
extern "C" __global__ __launch_bounds__(32) void ssm_delta_net_regs4(
    const float* conv_out, const float* gate, const float* beta, float* state, float* out_data, DeltaNetColWarpPush pc)
{
    ssm_delta_net_regs_impl<4u>(conv_out, gate, beta, state, out_data, pc);
}

template <bool SAVE_HISTORY>
__device__ __forceinline__ void ssm_delta_net_warp_impl(
    const float* conv_out, const unsigned char* dt_bias, const float* alpha,
    const float* beta, const unsigned char* ssm_a, float* state, float* out_data,
    ZINC_SPEC_HIST_PARAMS, DeltaNetWarpPush pc ZINC_DYN_SMEM_HPARAM)
{
    const unsigned h = blockIdx.x;
    const unsigned row = blockIdx.y * DN_N_WARPS + threadIdx.y;
    const unsigned lane = threadIdx.x;
    if (h >= pc.dt_rank || row >= pc.head_v_dim) return;

    const unsigned hv = pc.head_v_dim;
    const unsigned qk_dim = pc.d_state * pc.n_group;
    const unsigned k_len = (hv < pc.d_state) ? hv : pc.d_state;
    const unsigned k_hi = (pc.n_group == pc.dt_rank) ? h : (h % pc.n_group);
    const unsigned cols_per_lane = hv / DN_WARP_SIZE;  // 128/32 = 4

    // State[h][row][col] — each lane owns cols lane, lane+32, lane+64, lane+96
    // FIXED: warp owns ROW (not column) → computes S@k (row-wise) like block kernel
    float s_shard[DN_MAX_ROWS_PER_LANE];
    #pragma unroll
    for (int r = 0; r < cols_per_lane; r++) {
        unsigned col_idx = r * DN_WARP_SIZE + lane;
        s_shard[r] = state[((size_t)h * hv + row) * hv + col_idx];
    }

    // Precompute dt_bias and ssm_a (same for all tokens — per-head constants)
    float dt_bias_val = 0.0f;
    if (pc.has_dt_bias != 0u)
        dt_bias_val = pc.dt_bias_is_f16 ? zinc_half_to_float(((const unsigned short*)dt_bias)[h])
                                        : ((const float*)dt_bias)[h];
    float ssm_a_val = 0.0f;
    if (pc.has_ssm_a != 0u)
        ssm_a_val = pc.ssm_a_is_f16 ? zinc_half_to_float(((const unsigned short*)ssm_a)[h])
                                    : ((const float*)ssm_a)[h];

    const float inv_sqrt_d_state = rsqrtf((float)pc.d_state);

    // Stage gate/beta in bounded tiles. The old 2*n_tok allocation exceeded
    // RDNA's 64 KiB LDS above 8192 tokens and silently skipped the scan.
    // Keep the same per-token math and recurrent order across tile boundaries.
    const unsigned gate_tile = pc.n_tok < 4096u ? pc.n_tok : 4096u;
    ZINC_DYN_SMEM(float, smem_gate_beta);  // [2 * min(n_tok, 4096)]
    float* sh_gate = smem_gate_beta;
    float* sh_beta = smem_gate_beta + gate_tile;
    // Use FULL thread index (threadIdx.y * 32 + threadIdx.x = 0..127), not just
    // lane (threadIdx.x = 0..31). Otherwise warps 1-3 duplicate warp 0's work
    // and tokens 32+ are never initialized → garbage gate/beta.
    const unsigned full_tid = threadIdx.y * DN_WARP_SIZE + threadIdx.x;
    for (unsigned tile_start = 0; tile_start < pc.n_tok; tile_start += gate_tile) {
        const unsigned tile_size = (pc.n_tok - tile_start < gate_tile) ? pc.n_tok - tile_start : gate_tile;
        for (unsigned local_t = full_tid; local_t < tile_size; local_t += DN_WARP_SIZE * DN_N_WARPS) {
            const unsigned t = tile_start + local_t;
            float a = alpha[t * pc.ab_stride_tok + h] + dt_bias_val;
            float sp = logf(1.0f + expf(a));
            sh_gate[local_t] = (pc.has_ssm_a != 0u) ? expf(sp * ssm_a_val) : expf(-sp);
            sh_beta[local_t] = 1.0f / (1.0f + expf(-beta[t * pc.ab_stride_tok + h]));
        }
        __syncthreads();  // stage this tile before scanning it

        for (unsigned local_t = 0; local_t < tile_size; local_t++) {
            const unsigned t = tile_start + local_t;
            const unsigned conv_base = t * pc.conv_stride_tok;
            const unsigned q_off = conv_base + k_hi * pc.d_state;
            const unsigned k_off = conv_base + qk_dim + k_hi * pc.d_state;
            const unsigned v_off = conv_base + 2u * qk_dim + h * hv;

            // Load Q, K for this token — indexed by COLUMN (lane's cols)
            float q_reg[DN_MAX_ROWS_PER_LANE], k_reg[DN_MAX_ROWS_PER_LANE];
            float sumq = 0.0f, sumk = 0.0f;
            #pragma unroll
            for (int r = 0; r < cols_per_lane; r++) {
                unsigned col_idx = r * DN_WARP_SIZE + lane;
                if (col_idx < k_len) {
                    q_reg[r] = conv_out[q_off + col_idx];
                    k_reg[r] = conv_out[k_off + col_idx];
                    sumq += q_reg[r] * q_reg[r];
                    sumk += k_reg[r] * k_reg[r];
                } else {
                    q_reg[r] = 0.0f;
                    k_reg[r] = 0.0f;
                }
            }

            sumq = zinc_warp_reduce_sum_all(sumq);
            sumk = zinc_warp_reduce_sum_all(sumk);
            float q_rinv = rsqrtf(fmaxf(sumq, 1e-12f)) * inv_sqrt_d_state;
            float k_rinv = rsqrtf(fmaxf(sumk, 1e-12f));
            #pragma unroll
            for (int r = 0; r < cols_per_lane; r++) {
                q_reg[r] *= q_rinv;
                k_reg[r] *= k_rinv;
            }

            // Gate and beta: read from shared memory (precomputed above)
            float gate = sh_gate[local_t];
            float b = sh_beta[local_t];

            // Load V for this row (indexed by ROW, not column)
            float v_val = conv_out[v_off + row];

            // State update: sk = (S @ k_norm)[row] — warp reduce across COLUMNS
            float sk_partial = 0.0f;
            #pragma unroll
            for (int r = 0; r < cols_per_lane; r++) {
                s_shard[r] *= gate;
                sk_partial += s_shard[r] * k_reg[r];
            }
            float sk = zinc_warp_reduce_sum_all(sk_partial);
            float d = b * (v_val - sk);

            // Readout: o = (S @ q_norm)[row] — warp reduce across COLUMNS
            float o_partial = 0.0f;
            #pragma unroll
            for (int r = 0; r < cols_per_lane; r++) {
                s_shard[r] += k_reg[r] * d;  // rank-1 update
                o_partial += s_shard[r] * q_reg[r];
            }
            float o = zinc_warp_reduce_sum_all(o_partial);

            // Write output (one value per warp — lane 0 writes)
            if (lane == 0)
                out_data[t * pc.y_stride_tok + h * hv + row] = o;
            float* history = SAVE_HISTORY ? zinc_spec_history_row(ZINC_SPEC_HIST_ARGS, t, pc.n_tok) : nullptr;
            if (history != nullptr) {
                #pragma unroll
                for (int r = 0; r < cols_per_lane; r++) {
                    const unsigned col_idx = r * DN_WARP_SIZE + lane;
                    history[((size_t)h * hv + row) * hv + col_idx] = s_shard[r];
                }
            }
        }

        __syncthreads(); // finish every warp's reads before replacing the tile
    }

    // Write final state
    #pragma unroll
    for (int r = 0; r < cols_per_lane; r++) {
        unsigned col_idx = r * DN_WARP_SIZE + lane;
        state[((size_t)h * hv + row) * hv + col_idx] = s_shard[r];
    }
}

extern "C" __global__ __launch_bounds__(128, 8) void ssm_delta_net_warp(
    const float* conv_out, const unsigned char* dt_bias, const float* alpha,
    const float* beta, const unsigned char* ssm_a, float* state, float* out_data,
    DeltaNetWarpPush pc ZINC_DYN_SMEM_PARAM)
{
    ssm_delta_net_warp_impl<false>(conv_out, dt_bias, alpha, beta, ssm_a, state, out_data, ZINC_SPEC_HIST_NONE, pc ZINC_DYN_SMEM_HARG);
}

extern "C" __global__ __launch_bounds__(128, 8) void ssm_delta_net_warp_history(
    const float* conv_out, const unsigned char* dt_bias, const float* alpha,
    const float* beta, const unsigned char* ssm_a, float* state, float* out_data,
    ZINC_SPEC_HIST_PARAMS, DeltaNetWarpPush pc ZINC_DYN_SMEM_PARAM)
{
    ssm_delta_net_warp_impl<true>(conv_out, dt_bias, alpha, beta, ssm_a, state, out_data, ZINC_SPEC_HIST_ARGS, pc ZINC_DYN_SMEM_HARG);
}

// ---- ssm_conv1d_seq (Effort 28 4c-2b: batched DECODE per-seq conv1d) ---------
// Batched twin of ssm_conv1d for DECODE: B sequences in ONE launch, each row b
// reading/writing its OWN slot conv ring at per-row state_offset = positions[b] %
// (d_conv-1). grid = (ceilDiv(conv_channels,64), B). Input/output token-major
// [B, conv_channels]; `state` the slot conv buffer [n_slots*conv_state_len], row
// b at base slots[b]*conv_state_len. Per-channel math copied verbatim from
// ssm_conv1d (state_offset derived from positions[b] instead of a push field).
struct ConvSeqPush { unsigned conv_channels, d_conv, kernel_is_f16, conv_state_len; };
extern "C" __global__ void ssm_conv1d_seq(const float* current_input, const unsigned char* conv_kernel,
                                          float* state, float* out_data,
                                          const unsigned* positions, const unsigned* slots, ConvSeqPush pc) {
    unsigned ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= pc.conv_channels) return;
    unsigned b = blockIdx.y;
    unsigned d_conv_1 = pc.d_conv - 1u;
    unsigned state_offset = positions[b] % d_conv_1;
    const float* in_row = current_input + (size_t)b * pc.conv_channels;
    float* out_row = out_data + (size_t)b * pc.conv_channels;
    float* st = state + (size_t)slots[b] * pc.conv_state_len;
    float ci = in_row[ch];
    float sum = 0.0f;
    for (unsigned ki = 0; ki < pc.d_conv; ki++) {
        unsigned k_idx = ch * pc.d_conv + ki;
        float kw = (pc.kernel_is_f16 != 0u)
                       ? zinc_half_to_float(((const unsigned short*)conv_kernel)[k_idx])
                       : ((const float*)conv_kernel)[k_idx];
        float sv;
        if (ki < d_conv_1) {
            unsigned slot = state_offset + ki;
            if (slot >= d_conv_1) slot -= d_conv_1;
            sv = st[(size_t)slot * pc.conv_channels + ch];
        } else {
            sv = ci;
        }
        sum += kw * sv;
    }
    out_row[ch] = sum / (1.0f + expf(-sum));            // SiLU
    st[(size_t)state_offset * pc.conv_channels + ch] = ci;
}

// ---- ssm_gated_norm_seq (Effort 28 4c-2b: batched DECODE gated norm) ---------
// Batched twin of ssm_gated_norm: grid = (dt_rank, B); block per (head h, row b).
// o/z/out token-major [B, d_inner], row b at b*d_inner; norm_weight is the shared
// layer weight (per-head index uses head_base only, NOT the row offset). Per-head
// math copied verbatim from ssm_gated_norm.
struct GatedNormSeqPush { unsigned d_inner, dt_rank, head_v_dim, d_state, flags; };
extern "C" __global__ void ssm_gated_norm_seq(const float* o, const float* z, const float* norm_weight,
                                              float* out, GatedNormSeqPush pc) {
    unsigned h = blockIdx.x;
    unsigned b = blockIdx.y;
    unsigned head_base = h * pc.head_v_dim;
    unsigned base = b * pc.d_inner + head_base;
    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < pc.head_v_dim; i += blockDim.x) { float v = o[base + i]; ss += v * v; }
    ss = zinc_block_reduce_sum(ss);
    __shared__ float rms_inv_sh;
    if (threadIdx.x == 0) rms_inv_sh = rsqrtf(ss / (float)pc.head_v_dim + 1e-6f);
    __syncthreads();
    float rinv = rms_inv_sh;
    for (unsigned i = threadIdx.x; i < pc.head_v_dim; i += blockDim.x) {
        float nv = o[base + i] * rinv;
        unsigned norm_idx = ((pc.flags & 1u) != 0u) ? (head_base + i) : (i % pc.d_state);
        nv *= norm_weight[norm_idx];
        float zv = z[base + i];
        out[base + i] = nv * zinc_gdn_gate(zv, pc.flags);
    }
}

// ---- ssm_delta_net_seq (Effort 28 4c-2b: batched DECODE delta-net scan) ------
// Batched twin of ssm_delta_net for single-token DECODE: grid = (dt_rank,
// head_v_dim, B); block per (head h, row, b). Each row b reads/writes its OWN
// slot recurrent state (base slots[b]*ssm_state_len) and its OWN token-major
// slices of conv_out/alpha/beta/out_data (b*{conv,ab,y}_stride_tok). One token
// per row (no n_tok loop). Per-(h,row,b) math copied verbatim from ssm_delta_net.
struct DeltaNetSeqPush {
    unsigned d_inner, dt_rank, head_v_dim, d_state, n_group;
    unsigned ssm_a_is_f16, dt_bias_is_f16, has_dt_bias, has_ssm_a;
    unsigned conv_stride_tok, ab_stride_tok, y_stride_tok, ssm_state_len;
};
extern "C" __global__ void ssm_delta_net_seq(
    const float* conv_out, const unsigned char* dt_bias, const float* alpha,
    const float* beta, const unsigned char* ssm_a, float* state, float* out_data,
    const unsigned* slots, DeltaNetSeqPush pc) {
    // Transposed state: state[slot][h][col][row] — col-major for coalesced
    // warp access in prefill kernels. blockIdx.y = col, threadIdx.x = row.
    unsigned h = blockIdx.x;
    unsigned col = blockIdx.y;
    unsigned b = blockIdx.z;
    unsigned row = threadIdx.x;                  // 0..head_v_dim-1
    if (h >= pc.dt_rank || col >= pc.head_v_dim) return;
    unsigned hv = pc.head_v_dim;
    unsigned qk_dim = pc.d_state * pc.n_group;
    unsigned k_len = (hv < pc.d_state) ? hv : pc.d_state;
    size_t state_base = (size_t)slots[b] * pc.ssm_state_len;
    size_t col_base = state_base + ((size_t)h * hv + col) * hv;
    float rs = state[col_base + row];            // state[slot][h][col][row]

    float dt_bias_val = 0.0f;
    if (pc.has_dt_bias != 0u)
        dt_bias_val = pc.dt_bias_is_f16 ? zinc_half_to_float(((const unsigned short*)dt_bias)[h])
                                        : ((const float*)dt_bias)[h];
    float ssm_a_val = 0.0f;
    if (pc.has_ssm_a != 0u)
        ssm_a_val = pc.ssm_a_is_f16 ? zinc_half_to_float(((const unsigned short*)ssm_a)[h])
                                    : ((const float*)ssm_a)[h];
    unsigned k_hi = (pc.n_group == pc.dt_rank) ? h : (h % pc.n_group);

    __shared__ float s_g, s_b;

    // Single decode token for row b: bases are b * per-token stride.
    unsigned conv_base = b * pc.conv_stride_tok;
    unsigned q_off = conv_base + k_hi * pc.d_state;
    unsigned k_off = conv_base + qk_dim + k_hi * pc.d_state;
    unsigned v_off = conv_base + 2u * qk_dim + h * hv;

    // L2-normalize Q/K per group (sum-sq reduced across rows), scale Q.
    float qi = (row < k_len) ? conv_out[q_off + row] : 0.0f;
    float ki = (row < k_len) ? conv_out[k_off + row] : 0.0f;
    float sumq = zinc_block_reduce_sum_all(qi * qi);
    float sumk = zinc_block_reduce_sum_all(ki * ki);
    float sq = qi * (rsqrtf(fmaxf(sumq, 1e-12f)) / sqrtf((float)pc.d_state));
    float skv = ki * rsqrtf(fmaxf(sumk, 1e-12f));

    if (row == 0) {
        float a = alpha[b * pc.ab_stride_tok + h] + dt_bias_val;
        float sp = logf(1.0f + expf(a));               // softplus
        float gate_val = (pc.has_ssm_a != 0u) ? (sp * ssm_a_val) : (-sp);
        s_g = expf(gate_val);
        s_b = 1.0f / (1.0f + expf(-beta[b * pc.ab_stride_tok + h]));
    }
    __syncthreads();
    float g = s_g, bcoef = s_b;

    float v_val = conv_out[v_off + col];
    rs *= g;                                            // decay
    float sk = zinc_block_reduce_sum_all((row < k_len) ? rs * skv : 0.0f);
    float delta = bcoef * (v_val - sk);
    if (row < k_len) rs += skv * delta;                 // rank-1 update
    float o = zinc_block_reduce_sum_all((row < k_len) ? rs * sq : 0.0f);  // readout
    if (row == 0) out_data[b * pc.y_stride_tok + h * hv + col] = o;
    state[col_base + row] = rs;                          // write final state
}

// ---- ssm_delta_net_chunked (parallel intra-chunk delta-net) ------------------
// v0: correct but suboptimal. Caches normalized K in shared memory,
// builds Gram matrix, forward substitution, output, state update.
// Same thread org as ssm_delta_net_warp: warp=column, lane=rows.

struct DeltaNetChunkedPush {
    unsigned dt_rank, head_v_dim, d_state, n_group;
    unsigned ssm_a_is_f16, dt_bias_is_f16, has_dt_bias, has_ssm_a;
    unsigned n_tok, conv_stride_tok, ab_stride_tok, y_stride_tok;
};

extern "C" __global__ __launch_bounds__(128, 4) void ssm_delta_net_chunked(
    const float* conv_out, const unsigned char* dt_bias,
    const float* alpha, const float* beta,
    const unsigned char* ssm_a, float* state, float* out_data,
    DeltaNetChunkedPush pc ZINC_DYN_SMEM_PARAM)
{
    const unsigned h = blockIdx.x;
    const unsigned col = blockIdx.y * 4 + threadIdx.y;
    const unsigned lane = threadIdx.x;
    if (h >= pc.dt_rank || col >= pc.head_v_dim) return;

    const unsigned hv = pc.head_v_dim;
    const unsigned T = pc.n_tok;
    const unsigned qk_dim = pc.d_state * pc.n_group;
    const unsigned k_len = (hv < pc.d_state) ? hv : pc.d_state;
    const unsigned k_hi = (pc.n_group == pc.dt_rank) ? h : (h % pc.n_group);
    const unsigned CS = 64;

    float dt_bias_val = pc.has_dt_bias ?
        (pc.dt_bias_is_f16 ? zinc_half_to_float(((const unsigned short*)dt_bias)[h])
                           : ((const float*)dt_bias)[h]) : 0.0f;
    float ssm_a_val = pc.has_ssm_a ?
        (pc.ssm_a_is_f16 ? zinc_half_to_float(((const unsigned short*)ssm_a)[h])
                         : ((const float*)ssm_a)[h]) : 0.0f;

    // Shared memory: k_norm[CS*hv](32KB) + M[CS*CS](16KB) + g_cs[CS] + beta[CS]
    ZINC_DYN_SMEM(float, smem);
    float* k_norm  = smem;                       // [CS * hv]
    float* M_mat   = k_norm + CS * hv;           // [CS * CS]
    float* g_cs_sh = M_mat + CS * CS;            // [CS]
    float* beta_sh = g_cs_sh + CS;               // [CS]

    // State: 4 rows per lane (registers)
    float s_shard[4];
    #pragma unroll
    for (int r = 0; r < 4; r++)
        s_shard[r] = state[((size_t)h * hv + (r * 32 + lane)) * hv + col];

    const unsigned n_chunks = (T + CS - 1) / CS;

    for (unsigned chunk = 0; chunk < n_chunks; chunk++) {
        const unsigned t0 = chunk * CS;
        const unsigned cs = (t0 + CS <= T) ? CS : (T - t0);

        // --- Gate cumsum + beta (warp 0, lane 0) ---
        if (threadIdx.y == 0 && lane == 0) {
            float gs = 0.0f;
            for (unsigned t = 0; t < cs; t++) {
                float a = alpha[(t0+t)*pc.ab_stride_tok + h] + dt_bias_val;
                float sp = logf(1.0f + expf(a));
                gs += (pc.has_ssm_a ? sp * ssm_a_val : -sp);
                g_cs_sh[t] = gs;
                beta_sh[t] = 1.0f / (1.0f + expf(-beta[(t0+t)*pc.ab_stride_tok + h]));
            }
        }
        __syncthreads();

        // --- Load + L2-normalize K vectors into shared memory ---
        // 4 warps load 4 K vectors at a time (each warp = 1 vector, 32 lanes × 4 elements)
        for (unsigned t_base = 0; t_base < cs; t_base += 4) {
            unsigned t = t_base + threadIdx.y;
            if (t < cs) {
                float kr[4]; float ss = 0.0f;
                unsigned base = (t0+t)*pc.conv_stride_tok + qk_dim + k_hi*pc.d_state;
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    unsigned d = r * 32 + lane;
                    kr[r] = (d < k_len) ? conv_out[base + d] : 0.0f;
                    ss += kr[r] * kr[r];
                }
                ss = zinc_warp_reduce_sum_all(ss);
                float rinv = rsqrtf(fmaxf(ss, 1e-12f));
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    unsigned d = r * 32 + lane;
                    k_norm[t * hv + d] = kr[r] * rinv;
                }
            }
        }
        __syncthreads();

        // --- Build Gram matrix M[i][j] = beta[i]*exp(g_cs[i]-g_cs[j])*<ki,kj> ---
        // Each warp computes rows of M. Dot products from shared k_norm.
        for (unsigned i_base = 0; i_base < cs; i_base += 4) {
            unsigned i = i_base + threadIdx.y;
            if (i < cs && i > 0) {
                float ki[4];
                #pragma unroll
                for (int r = 0; r < 4; r++)
                    ki[r] = k_norm[i * hv + r * 32 + lane];
                float gcs_i = g_cs_sh[i];  // g_cs[t] — includes gate[t]
                for (unsigned j = 0; j < i; j++) {
                    float dp = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < 4; r++)
                        dp += ki[r] * k_norm[j * hv + r * 32 + lane];
                    dp = zinc_warp_reduce_sum_all(dp);
                    if (lane == 0)
                        M_mat[i * CS + j] = beta_sh[i] * expf(gcs_i - g_cs_sh[j]) * dp;
                }
            }
        }
        __syncthreads();

        // --- Forward substitution: d[t] = a[t] - sum_{s<t} M[t][s]*d[s] ---
        float d_vals[64];
        for (unsigned t = 0; t < cs; t++) {
            // sk = <state, k_t> (warp reduce)
            float skp = 0.0f;
            #pragma unroll
            for (int r = 0; r < 4; r++)
                skp += s_shard[r] * k_norm[t * hv + r * 32 + lane];
            float sk = zinc_warp_reduce_sum_all(skp);

            // G(t,0) = exp(g_cs[t]) — includes gate[t], matching original kernel
            // where rs *= gate happens BEFORE sk = dot(rs, k)
            float g_state = expf(g_cs_sh[t]);
            unsigned v_off = (t0+t)*pc.conv_stride_tok + 2u*qk_dim + h*hv + col;
            float a_t = beta_sh[t] * (conv_out[v_off] - g_state * sk);

            float d_t = a_t;
            for (unsigned s = 0; s < t; s++)
                d_t -= M_mat[t * CS + s] * d_vals[s];
            d_vals[t] = d_t;  // broadcast: same across lanes in warp
        }

        // --- Output: o[t] = G(t,0)*sq + sum_{s<=t} G(s+1,t)*<ks,qt>*d[s] ---
        // Note: S^t = P(0,t)*S_init + sum_{s=0}^{t} P(s+1,t)*k[s]@d[s]^T
        // o[t] = P(0,t)*<S_init,qt> + sum_{s=0}^{t} P(s+1,t)*<ks,qt>*d[s]
        // P(0,t) = exp(g_cs[t]), P(s+1,t) = exp(g_cs[t]-g_cs[s])
        float inv_sq = rsqrtf((float)pc.d_state);
        for (unsigned t = 0; t < cs; t++) {
            // Load + normalize Q
            float qr[4]; float qss = 0.0f;
            unsigned qbase = (t0+t)*pc.conv_stride_tok + k_hi*pc.d_state;
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                unsigned d = r * 32 + lane;
                qr[r] = (d < k_len) ? conv_out[qbase + d] : 0.0f;
                qss += qr[r] * qr[r];
            }
            qss = zinc_warp_reduce_sum_all(qss);
            float qrinv = rsqrtf(fmaxf(qss, 1e-12f)) * inv_sq;
            #pragma unroll
            for (int r = 0; r < 4; r++) qr[r] *= qrinv;

            // sq = <state, q_norm>
            float sqp = 0.0f;
            #pragma unroll
            for (int r = 0; r < 4; r++) sqp += s_shard[r] * qr[r];
            float sq = zinc_warp_reduce_sum_all(sqp);

            float g_st = expf(g_cs_sh[t]);
            float o = g_st * sq;

            for (unsigned s = 0; s <= t; s++) {
                float kqp = 0.0f;
                #pragma unroll
                for (int r = 0; r < 4; r++)
                    kqp += k_norm[s * hv + r * 32 + lane] * qr[r];
                float kq = zinc_warp_reduce_sum_all(kqp);
                o += expf(g_cs_sh[t] - g_cs_sh[s]) * kq * d_vals[s];
            }
            if (lane == 0)
                out_data[(t0+t)*pc.y_stride_tok + h*hv + col] = o;
        }

        // --- State update: S = G_total*S + sum_s G_last*k_s*d[s] ---
        {
            float g_total = expf(g_cs_sh[cs - 1]);
            // Apply total gate decay first
            #pragma unroll
            for (int r = 0; r < 4; r++) s_shard[r] *= g_total;
            // Accumulate rank-1 updates
            for (unsigned s = 0; s < cs; s++) {
                float g_last = expf(g_cs_sh[cs - 1] - g_cs_sh[s]);
                float kd = g_last * d_vals[s];
                #pragma unroll
                for (int r = 0; r < 4; r++)
                    s_shard[r] += k_norm[s * hv + r * 32 + lane] * kd;
            }
        }
        __syncthreads();
    }

    // Write final state
    #pragma unroll
    for (int r = 0; r < 4; r++)
        state[((size_t)h * hv + (r * 32 + lane)) * hv + col] = s_shard[r];
}

// ---- dmmv_q4k_fast (perf research, 5090) — port of tuned Vulkan dmmv_q4k -----
// 16 threads per Q4_K superblock: header read once/thread (not 256x), qs read
// once total, x via float4. Block-reduce over the block = one output row.
// The per-row compute is factored into a __device__ helper so the fused dual
// kernel (dmmv_q4k_fast_dual) shares exactly this arithmetic path (bit-exact).
__device__ __forceinline__ float zinc_dmmv_q4k_fast_sum(const unsigned* a_u32, unsigned a_base, const float4* xv, unsigned bpr) {
    unsigned tid = threadIdx.x, itid = tid & 15u, grp = tid >> 4;
    unsigned il = itid >> 2, ir = itid & 3u, v_im = il >> 1, v_in = il & 1u;
    unsigned l0 = 4u * (2u * ir + v_in);
    unsigned q_off = 32u * v_im + l0, y_loc = 64u * v_im + l0, shift = v_im * 16u;
    unsigned ngrp = blockDim.x >> 4;
    float sum = 0.0f;
    for (unsigned i = grp; i < bpr; i += ngrp) {
        unsigned blk = a_base + i * 36u;
        unsigned dd = a_u32[blk];
        float d = zinc_half_to_float((unsigned short)(dd & 0xFFFF));
        float dm = zinc_half_to_float((unsigned short)(dd >> 16));
        unsigned sc0 = a_u32[blk + 1u], sc1 = a_u32[blk + 2u], sc2 = a_u32[blk + 3u];
        unsigned qs0 = a_u32[blk + 4u + (q_off >> 2)], qs1 = a_u32[blk + 4u + (q_off >> 2) + 16u];
        unsigned bidx = (i * 256u + y_loc) >> 2, bidx2 = (i * 256u + y_loc + 128u) >> 2;
        float4 by0 = xv[bidx], by1 = xv[bidx + 8u], by2 = xv[bidx2], by3 = xv[bidx2 + 8u];
        unsigned s0 = sc0 >> shift, s1 = sc1 >> shift, s2 = sc2 >> shift;
        float f0 = d * (float)(s0 & 0x3Fu), b0 = dm * (float)(s1 & 0x3Fu);
        float f1 = d * (float)((s0 >> 8) & 0x3Fu), b1 = dm * (float)((s1 >> 8) & 0x3Fu);
        float f2 = d * (float)((s2 & 0xFu) | ((s0 & 0xC0u) >> 2)), b2 = dm * (float)(((s2 & 0xF0u) >> 4) | ((s1 & 0xC0u) >> 2));
        float f3 = d * (float)(((s2 >> 8) & 0xFu) | (((s0 >> 8) & 0xC0u) >> 2)), b3 = dm * (float)((((s2 >> 8) & 0xF0u) >> 4) | (((s1 >> 8) & 0xC0u) >> 2));
        sum += (f0*(float)(qs0&0xFu)-b0)*by0.x + (f0*(float)((qs0>>8)&0xFu)-b0)*by0.y + (f0*(float)((qs0>>16)&0xFu)-b0)*by0.z + (f0*(float)((qs0>>24)&0xFu)-b0)*by0.w;
        sum += (f1*(float)((qs0>>4)&0xFu)-b1)*by1.x + (f1*(float)((qs0>>12)&0xFu)-b1)*by1.y + (f1*(float)((qs0>>20)&0xFu)-b1)*by1.z + (f1*(float)((qs0>>28)&0xFu)-b1)*by1.w;
        sum += (f2*(float)(qs1&0xFu)-b2)*by2.x + (f2*(float)((qs1>>8)&0xFu)-b2)*by2.y + (f2*(float)((qs1>>16)&0xFu)-b2)*by2.z + (f2*(float)((qs1>>24)&0xFu)-b2)*by2.w;
        sum += (f3*(float)((qs1>>4)&0xFu)-b3)*by3.x + (f3*(float)((qs1>>12)&0xFu)-b3)*by3.y + (f3*(float)((qs1>>20)&0xFu)-b3)*by3.z + (f3*(float)((qs1>>28)&0xFu)-b3)*by3.w;
    }
    return zinc_block_reduce_sum(sum);
}

extern "C" __global__ void dmmv_q4k_fast(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) {
    unsigned row = blockIdx.x;
    unsigned tok = blockIdx.y;
    if (row >= pc.M) return;
    unsigned bpr = pc.K >> 8;
    unsigned a_base = (pc.a_offset >> 2) + row * bpr * 36u;
    const float4* xv = (const float4*)(x + (pc.x_offset >> 2) + (size_t)tok * pc.K);
    float sum = zinc_dmmv_q4k_fast_sum(a_u32, a_base, xv, bpr);
    if (threadIdx.x == 0) { unsigned yi = (pc.y_offset >> 2) + (size_t)tok * pc.M + row; if (pc.acc_mode != 0u) y[yi] += sum; else y[yi] = sum; }
}

// ---- dmmv_q4k_gate_up_swiglu — fused dense-decode FFN input ---------------
// Gate and up use the same normalized activation and have identical Q4_K
// shapes. One block computes both rows, sharing the four activation vectors,
// then applies SwiGLU in thread 0. This removes two dependent launches and the
// gate/up intermediate writes without changing either matvec reduction order.
__device__ __forceinline__ float zinc_q4k_fast_block_dot(
    const unsigned* a, unsigned blk, unsigned q_off, unsigned shift,
    float4 by0, float4 by1, float4 by2, float4 by3)
{
    const unsigned dd = a[blk];
    const float d = zinc_half_to_float((unsigned short)(dd & 0xffffu));
    const float dm = zinc_half_to_float((unsigned short)(dd >> 16));
    const unsigned sc0 = a[blk + 1u], sc1 = a[blk + 2u], sc2 = a[blk + 3u];
    const unsigned qs0 = a[blk + 4u + (q_off >> 2)];
    const unsigned qs1 = a[blk + 4u + (q_off >> 2) + 16u];
    const unsigned s0 = sc0 >> shift, s1 = sc1 >> shift, s2 = sc2 >> shift;
    const float f0 = d * (float)(s0 & 0x3fu), b0 = dm * (float)(s1 & 0x3fu);
    const float f1 = d * (float)((s0 >> 8) & 0x3fu), b1 = dm * (float)((s1 >> 8) & 0x3fu);
    const float f2 = d * (float)((s2 & 0xfu) | ((s0 & 0xc0u) >> 2));
    const float b2 = dm * (float)(((s2 & 0xf0u) >> 4) | ((s1 & 0xc0u) >> 2));
    const float f3 = d * (float)(((s2 >> 8) & 0xfu) | (((s0 >> 8) & 0xc0u) >> 2));
    const float b3 = dm * (float)((((s2 >> 8) & 0xf0u) >> 4) | (((s1 >> 8) & 0xc0u) >> 2));
    float sum = 0.0f;
    sum += (f0*(float)(qs0&0xfu)-b0)*by0.x + (f0*(float)((qs0>>8)&0xfu)-b0)*by0.y + (f0*(float)((qs0>>16)&0xfu)-b0)*by0.z + (f0*(float)((qs0>>24)&0xfu)-b0)*by0.w;
    sum += (f1*(float)((qs0>>4)&0xfu)-b1)*by1.x + (f1*(float)((qs0>>12)&0xfu)-b1)*by1.y + (f1*(float)((qs0>>20)&0xfu)-b1)*by1.z + (f1*(float)((qs0>>28)&0xfu)-b1)*by1.w;
    sum += (f2*(float)(qs1&0xfu)-b2)*by2.x + (f2*(float)((qs1>>8)&0xfu)-b2)*by2.y + (f2*(float)((qs1>>16)&0xfu)-b2)*by2.z + (f2*(float)((qs1>>24)&0xfu)-b2)*by2.w;
    sum += (f3*(float)((qs1>>4)&0xfu)-b3)*by3.x + (f3*(float)((qs1>>12)&0xfu)-b3)*by3.y + (f3*(float)((qs1>>20)&0xfu)-b3)*by3.z + (f3*(float)((qs1>>28)&0xfu)-b3)*by3.w;
    return sum;
}

extern "C" __global__ void dmmv_q4k_gate_up_swiglu(
    const unsigned* __restrict__ gate,
    const unsigned* __restrict__ up,
    const float* __restrict__ x,
    float* __restrict__ y, DmmvPush pc)
{
    const unsigned row = blockIdx.x;
    if (row >= pc.M) return;
    const unsigned tid = threadIdx.x, itid = tid & 15u, grp = tid >> 4;
    const unsigned il = itid >> 2, ir = itid & 3u;
    const unsigned v_im = il >> 1, v_in = il & 1u;
    const unsigned l0 = 4u * (2u * ir + v_in);
    const unsigned q_off = 32u * v_im + l0;
    const unsigned y_loc = 64u * v_im + l0;
    const unsigned shift = v_im * 16u;
    const unsigned ngrp = blockDim.x >> 4;
    const unsigned bpr = pc.K >> 8;
    const unsigned row_base = row * bpr * 36u;
    const float4* xv = (const float4*)x;
    float sum_gate = 0.0f, sum_up = 0.0f;

    for (unsigned sb = grp; sb < bpr; sb += ngrp) {
        const unsigned bidx = (sb * 256u + y_loc) >> 2;
        const unsigned bidx2 = (sb * 256u + y_loc + 128u) >> 2;
        const float4 by0 = xv[bidx], by1 = xv[bidx + 8u];
        const float4 by2 = xv[bidx2], by3 = xv[bidx2 + 8u];
        const unsigned blk = row_base + sb * 36u;
        sum_gate += zinc_q4k_fast_block_dot(gate, blk, q_off, shift, by0, by1, by2, by3);
        sum_up += zinc_q4k_fast_block_dot(up, blk, q_off, shift, by0, by1, by2, by3);
    }

    if (pc.acc_mode != 0u) {
        zinc_block_reduce_sum_pair(sum_gate, sum_up);
    } else {
        sum_gate = zinc_block_reduce_sum(sum_gate);
        __syncthreads();
        sum_up = zinc_block_reduce_sum(sum_up);
    }
    if (tid == 0u) {
        const float silu = sum_gate / (1.0f + expf(-sum_gate));
        y[row] = silu * sum_up;
    }
}

// Q8_1-activation twin of the fused dense FFN input. The 16-thread Q4_K
// superblock mapping is identical to dmmv_q4k_gate_up_swiglu, but four packed
// int8 dots replace each group of 16 float FMAs. The quantizer's exact f16 sum
// supplies the asymmetric Q4_K minimum correction once per 32-value group.
#ifdef ZINC_ROCM
struct ExpertsQ8Push {
    unsigned M, K, T, slice, up_base, n_used, routing_stride, dst_tok_stride, fuse_activation;
};

__device__ __forceinline__ float zinc_q4k_q8_block_dot_meta(
    const unsigned* a, unsigned blk, unsigned q_off, unsigned shift,
    unsigned dd, unsigned sc0, unsigned sc1, unsigned sc2,
    int q0, int q1, int q2, int q3,
    float2 ds0, float2 ds1, float2 ds2, float2 ds3, bool min_lane)
{
    const float d = zinc_half_to_float((unsigned short)(dd & 0xffffu));
    const float dm = zinc_half_to_float((unsigned short)(dd >> 16));
    const unsigned qs0 = a[blk + 4u + (q_off >> 2)];
    const unsigned qs1 = a[blk + 4u + (q_off >> 2) + 16u];
    const unsigned s0 = sc0 >> shift, s1 = sc1 >> shift, s2 = sc2 >> shift;
    const float f0 = d * (float)(s0 & 0x3fu), b0 = dm * (float)(s1 & 0x3fu);
    const float f1 = d * (float)((s0 >> 8) & 0x3fu), b1 = dm * (float)((s1 >> 8) & 0x3fu);
    const float f2 = d * (float)((s2 & 0xfu) | ((s0 & 0xc0u) >> 2));
    const float b2 = dm * (float)(((s2 & 0xf0u) >> 4) | ((s1 & 0xc0u) >> 2));
    const float f3 = d * (float)(((s2 >> 8) & 0xfu) | (((s0 >> 8) & 0xc0u) >> 2));
    const float b3 = dm * (float)((((s2 >> 8) & 0xf0u) >> 4) | (((s1 >> 8) & 0xc0u) >> 2));
    float sum = f0 * ds0.x * (float)__dp4a((int)(qs0 & 0x0f0f0f0fu), q0, 0);
    sum += f1 * ds1.x * (float)__dp4a((int)((qs0 >> 4) & 0x0f0f0f0fu), q1, 0);
    sum += f2 * ds2.x * (float)__dp4a((int)(qs1 & 0x0f0f0f0fu), q2, 0);
    sum += f3 * ds3.x * (float)__dp4a((int)((qs1 >> 4) & 0x0f0f0f0fu), q3, 0);
    if (min_lane) sum -= b0 * ds0.y + b1 * ds1.y + b2 * ds2.y + b3 * ds3.y;
    return sum;
}

__device__ __forceinline__ float zinc_q4k_q8_block_dot(
    const unsigned* a, unsigned blk, unsigned q_off, unsigned shift,
    int q0, int q1, int q2, int q3,
    float2 ds0, float2 ds1, float2 ds2, float2 ds3, bool min_lane)
{
    return zinc_q4k_q8_block_dot_meta(a, blk, q_off, shift,
        a[blk], a[blk + 1u], a[blk + 2u], a[blk + 3u],
        q0, q1, q2, q3, ds0, ds1, ds2, ds3, min_lane);
}

__device__ __forceinline__ void zinc_q4k_q8_scale_factors(
    uint4 meta, unsigned shift,
    float& f0, float& f1, float& f2, float& f3,
    float& b0, float& b1, float& b2, float& b3)
{
    const float d = zinc_half_to_float((unsigned short)(meta.x & 0xffffu));
    const float dm = zinc_half_to_float((unsigned short)(meta.x >> 16));
    const unsigned s0 = meta.y >> shift;
    const unsigned s1 = meta.z >> shift;
    const unsigned s2 = meta.w >> shift;
    f0 = d * (float)(s0 & 0x3fu);
    b0 = dm * (float)(s1 & 0x3fu);
    f1 = d * (float)((s0 >> 8) & 0x3fu);
    b1 = dm * (float)((s1 >> 8) & 0x3fu);
    f2 = d * (float)((s2 & 0xfu) | ((s0 & 0xc0u) >> 2));
    b2 = dm * (float)(((s2 & 0xf0u) >> 4) | ((s1 & 0xc0u) >> 2));
    f3 = d * (float)(((s2 >> 8) & 0xfu) | (((s0 >> 8) & 0xc0u) >> 2));
    b3 = dm * (float)((((s2 >> 8) & 0xf0u) >> 4) | (((s1 >> 8) & 0xc0u) >> 2));
}

__device__ __forceinline__ float zinc_q4k_q8_block_dot_scaled(
    unsigned qs0, unsigned qs1,
    int q0, int q1, int q2, int q3,
    float2 ds0, float2 ds1, float2 ds2, float2 ds3, bool min_lane,
    float f0, float f1, float f2, float f3,
    float b0, float b1, float b2, float b3)
{
    float sum = f0 * ds0.x * (float)__dp4a((int)(qs0 & 0x0f0f0f0fu), q0, 0);
    sum += f1 * ds1.x * (float)__dp4a((int)((qs0 >> 4) & 0x0f0f0f0fu), q1, 0);
    sum += f2 * ds2.x * (float)__dp4a((int)(qs1 & 0x0f0f0f0fu), q2, 0);
    sum += f3 * ds3.x * (float)__dp4a((int)((qs1 >> 4) & 0x0f0f0f0fu), q3, 0);
    if (min_lane) sum -= b0 * ds0.y + b1 * ds1.y + b2 * ds2.y + b3 * ds3.y;
    return sum;
}

extern "C" __global__ void dmmv_q4k_q8_fast(
    const unsigned* __restrict__ a,
    const unsigned char* __restrict__ xq,
    float* __restrict__ y, DmmvPush pc)
{
    const unsigned row = blockIdx.x;
    if (row >= pc.M) return;
    const unsigned tid = threadIdx.x, itid = tid & 15u, grp = tid >> 4;
    const unsigned il = itid >> 2, ir = itid & 3u;
    const unsigned v_im = il >> 1, v_in = il & 1u;
    const unsigned l0 = 4u * (2u * ir + v_in);
    const unsigned q_off = 32u * v_im + l0;
    const unsigned shift = v_im * 16u;
    const unsigned ngrp = blockDim.x >> 4;
    const unsigned bpr = pc.K >> 8;
    const unsigned row_base = (pc.a_offset >> 2) + row * bpr * 36u;
    float sum = 0.0f;

    for (unsigned sb = grp; sb < bpr; sb += ngrp) {
        const unsigned char* h0 = xq + (size_t)(2u * sb) * 144u;
        const unsigned char* h1 = h0 + 144u;
        const unsigned g = 2u * v_im;
        const int q0 = *(const int*)(h0 + 16u + g * 32u + l0);
        const int q1 = *(const int*)(h0 + 16u + (g + 1u) * 32u + l0);
        const int q2 = *(const int*)(h1 + 16u + g * 32u + l0);
        const int q3 = *(const int*)(h1 + 16u + (g + 1u) * 32u + l0);
        const float2 ds0 = __half22float2(*(const half2*)(h0 + g * 4u));
        const float2 ds1 = __half22float2(*(const half2*)(h0 + (g + 1u) * 4u));
        const float2 ds2 = __half22float2(*(const half2*)(h1 + g * 4u));
        const float2 ds3 = __half22float2(*(const half2*)(h1 + (g + 1u) * 4u));
        const unsigned blk = row_base + sb * 36u;
        sum += zinc_q4k_q8_block_dot(a, blk, q_off, shift, q0, q1, q2, q3, ds0, ds1, ds2, ds3, l0 == 0u);
    }

    sum = zinc_block_reduce_sum(sum);
    if (tid == 0u) {
        const unsigned yi = (pc.y_offset >> 2) + row;
        if (pc.acc_mode != 0u) y[yi] += sum;
        else y[yi] = sum;
    }
}

// Two-token verification twin of the packed-Q8 decode matvec. The activation
// buffer uses the ROCm MMQ layout [K/128][T][144], so both independently
// quantized rows share each weight load while preserving the single-token
// accumulation and reduction order.
template <unsigned B>
__device__ __forceinline__ void zinc_dmmv_q4k_q8_btok(
    const unsigned* __restrict__ a,
    const unsigned char* __restrict__ xq,
    float* __restrict__ y, DmmvPush pc)
{
    const unsigned row = blockIdx.x;
    if (row >= pc.M) return;
    const unsigned tid = threadIdx.x, itid = tid & 15u, grp = tid >> 4;
    const unsigned il = itid >> 2, ir = itid & 3u;
    const unsigned v_im = il >> 1, v_in = il & 1u;
    const unsigned l0 = 4u * (2u * ir + v_in);
    const unsigned q_off = 32u * v_im + l0;
    const unsigned shift = v_im * 16u;
    const unsigned ngrp = blockDim.x >> 4;
    const unsigned bpr = pc.K >> 8;
    const unsigned row_base = (pc.a_offset >> 2) + row * bpr * 36u;
    float sum[B] = {};

    for (unsigned sb = grp; sb < bpr; sb += ngrp) {
        const unsigned blk = row_base + sb * 36u;
        const unsigned g = 2u * v_im;
        const unsigned q_word = 4u + (q_off >> 2);
        const unsigned qs0 = a[blk + q_word];
        const unsigned qs1 = a[blk + q_word + 16u];
        float f0, f1, f2, f3, b0, b1, b2, b3;
        zinc_q4k_q8_scale_factors(*(const uint4*)(a + blk), shift,
            f0, f1, f2, f3, b0, b1, b2, b3);
        #pragma unroll
        for (unsigned tok = 0u; tok < B; ++tok) {
            const unsigned char* h0 = xq + ((size_t)(2u * sb) * B + tok) * 144u;
            const unsigned char* h1 = xq + ((size_t)(2u * sb + 1u) * B + tok) * 144u;
            const int q0 = *(const int*)(h0 + 16u + g * 32u + l0);
            const int q1 = *(const int*)(h0 + 16u + (g + 1u) * 32u + l0);
            const int q2 = *(const int*)(h1 + 16u + g * 32u + l0);
            const int q3 = *(const int*)(h1 + 16u + (g + 1u) * 32u + l0);
            const float2 ds0 = __half22float2(*(const half2*)(h0 + g * 4u));
            const float2 ds1 = __half22float2(*(const half2*)(h0 + (g + 1u) * 4u));
            const float2 ds2 = __half22float2(*(const half2*)(h1 + g * 4u));
            const float2 ds3 = __half22float2(*(const half2*)(h1 + (g + 1u) * 4u));
            sum[tok] += zinc_q4k_q8_block_dot_scaled(qs0, qs1,
                q0, q1, q2, q3, ds0, ds1, ds2, ds3, l0 == 0u,
                f0, f1, f2, f3, b0, b1, b2, b3);
        }
    }

    zinc_block_reduce_sum_many<B>(sum);
    if (tid == 0u) {
        #pragma unroll
        for (unsigned tok = 0u; tok < B; ++tok) {
            const unsigned yi = (pc.y_offset >> 2) + tok * pc.M + row;
            if (pc.acc_mode != 0u) y[yi] += sum[tok];
            else y[yi] = sum[tok];
        }
    }
}

// Q4_K x packed-Q8 verifier, v2 work split: one wave per row, eight lanes per
// super-block, and each lane owns 16 contiguous weight bytes, i.e. 16 values
// of two adjacent 32-value sub-blocks (low and high nibbles). Per token a lane
// then needs two 16-byte activation loads and one 8-byte scale load for eight
// dp4a, where the v1 split spent eight scattered loads on four. The Q4_K
// verifiers were load-issue bound at ~510-550 GB/s versus ~600-630 for Q6_K.
struct ZincQ4kLaneScales { float f0, f1, b0, b1; };

__device__ __forceinline__ ZincQ4kLaneScales zinc_q4k_lane_scales(uint4 meta, unsigned i) {
    const float d = zinc_half_to_float((unsigned short)(meta.x & 0xffffu));
    const float dm = zinc_half_to_float((unsigned short)(meta.x >> 16));
    const unsigned sh = 16u * (i & 1u);
    const unsigned ys = meta.y >> sh, zs = meta.z >> sh, ws = meta.w >> sh;
    unsigned sc0, sc1, m0, m1;
    if (i < 2u) {
        sc0 = ys & 63u;
        sc1 = (ys >> 8) & 63u;
        m0 = zs & 63u;
        m1 = (zs >> 8) & 63u;
    } else {
        sc0 = (ws & 0xfu) | (((ys >> 6) & 3u) << 4);
        sc1 = ((ws >> 8) & 0xfu) | (((ys >> 14) & 3u) << 4);
        m0 = ((ws >> 4) & 0xfu) | (((zs >> 6) & 3u) << 4);
        m1 = ((ws >> 12) & 0xfu) | (((zs >> 14) & 3u) << 4);
    }
    return { d * (float)sc0, d * (float)sc1, dm * (float)m0, dm * (float)m1 };
}

__device__ __forceinline__ int zinc_dp4a16(uint4 w, unsigned nib_shift, int4 x) {
    int acc = __dp4a((int)((w.x >> nib_shift) & 0x0f0f0f0fu), x.x, 0);
    acc = __dp4a((int)((w.y >> nib_shift) & 0x0f0f0f0fu), x.y, acc);
    acc = __dp4a((int)((w.z >> nib_shift) & 0x0f0f0f0fu), x.z, acc);
    return __dp4a((int)((w.w >> nib_shift) & 0x0f0f0f0fu), x.w, acc);
}

struct ZincQ8LaneAct { int4 a0, a1; float2 ds0, ds1; };

__device__ __forceinline__ ZincQ8LaneAct zinc_q8_lane_act(const unsigned char* tile, unsigned g, unsigned h) {
    ZincQ8LaneAct r;
    r.a0 = *(const int4*)(tile + 16u + g * 32u + 16u * h);
    r.a1 = *(const int4*)(tile + 16u + (g + 1u) * 32u + 16u * h);
    const uint2 ds = *(const uint2*)(tile + g * 4u);
    r.ds0 = __half22float2(*reinterpret_cast<const half2*>(&ds.x));
    r.ds1 = __half22float2(*reinterpret_cast<const half2*>(&ds.y));
    return r;
}

__device__ __forceinline__ float zinc_q4k_lane_dot(uint4 w, const ZincQ4kLaneScales& s, const ZincQ8LaneAct& x, bool min_lane) {
    float r = s.f0 * x.ds0.x * (float)zinc_dp4a16(w, 0u, x.a0) + s.f1 * x.ds1.x * (float)zinc_dp4a16(w, 4u, x.a1);
    if (min_lane) r -= s.b0 * x.ds0.y + s.b1 * x.ds1.y;
    return r;
}

template <unsigned B>
__device__ __forceinline__ void zinc_dmmv_q4k_q8_btok_v2(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ xq,
    float* __restrict__ y, DmmvPush pc)
{
    const unsigned row = blockIdx.x;
    if (row >= pc.M) return;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned sbl = lane >> 3, i = (lane >> 1) & 3u, h = lane & 1u;
    const unsigned g = 2u * (i & 1u);
    const unsigned bpr = pc.K >> 8;
    const unsigned char* arow = a + pc.a_offset + (size_t)row * bpr * 144u;
    float sum[B] = {};

    // Software pipelining: the next super-block's weights are in flight while
    // this one is dotted, doubling the bytes each wave keeps outstanding.
    const unsigned w_off = 16u + 32u * i + 16u * h;
    uint4 meta = {}, w = {};
    if (sbl < bpr) {
        meta = *(const uint4*)(arow + (size_t)sbl * 144u);
        w = *(const uint4*)(arow + (size_t)sbl * 144u + w_off);
    }
    for (unsigned sb = sbl; sb < bpr; sb += 4u) {
        uint4 meta_n = {}, w_n = {};
        if (sb + 4u < bpr) {
            meta_n = *(const uint4*)(arow + (size_t)(sb + 4u) * 144u);
            w_n = *(const uint4*)(arow + (size_t)(sb + 4u) * 144u + w_off);
        }
        const ZincQ4kLaneScales s = zinc_q4k_lane_scales(meta, i);
        #pragma unroll
        for (unsigned tok = 0u; tok < B; ++tok) {
            const ZincQ8LaneAct x = zinc_q8_lane_act(xq + ((size_t)(2u * sb + (i >> 1)) * B + tok) * 144u, g, h);
            sum[tok] += zinc_q4k_lane_dot(w, s, x, h == 0u);
        }
        meta = meta_n;
        w = w_n;
    }

    #pragma unroll
    for (unsigned tok = 0u; tok < B; ++tok) sum[tok] = zinc_warp_reduce_sum(sum[tok]);
    if (lane == 0u) {
        #pragma unroll
        for (unsigned tok = 0u; tok < B; ++tok) {
            const unsigned yi = (pc.y_offset >> 2) + tok * pc.M + row;
            if (pc.acc_mode != 0u) y[yi] += sum[tok];
            else y[yi] = sum[tok];
        }
    }
}

template <unsigned B>
__device__ __forceinline__ void zinc_dmmv_q4k_gate_up_swiglu_q8_btok_v2(
    const unsigned char* __restrict__ gate,
    const unsigned char* __restrict__ up,
    const unsigned char* __restrict__ xq,
    float* __restrict__ y, DmmvPush pc)
{
    const unsigned row = blockIdx.x;
    if (row >= pc.M) return;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned sbl = lane >> 3, i = (lane >> 1) & 3u, h = lane & 1u;
    const unsigned g = 2u * (i & 1u);
    const unsigned bpr = pc.K >> 8;
    const size_t row_off = (size_t)row * bpr * 144u;
    float sum_gate[B] = {};
    float sum_up[B] = {};

    const unsigned w_off = 16u + 32u * i + 16u * h;
    const unsigned char* grow = gate + row_off;
    const unsigned char* urow = up + row_off;
    uint4 gm = {}, um = {}, gw = {}, uw = {};
    if (sbl < bpr) {
        gm = *(const uint4*)(grow + (size_t)sbl * 144u);
        um = *(const uint4*)(urow + (size_t)sbl * 144u);
        gw = *(const uint4*)(grow + (size_t)sbl * 144u + w_off);
        uw = *(const uint4*)(urow + (size_t)sbl * 144u + w_off);
    }
    for (unsigned sb = sbl; sb < bpr; sb += 4u) {
        uint4 gm_n = {}, um_n = {}, gw_n = {}, uw_n = {};
        if (sb + 4u < bpr) {
            const size_t nb = (size_t)(sb + 4u) * 144u;
            gm_n = *(const uint4*)(grow + nb);
            um_n = *(const uint4*)(urow + nb);
            gw_n = *(const uint4*)(grow + nb + w_off);
            uw_n = *(const uint4*)(urow + nb + w_off);
        }
        const ZincQ4kLaneScales gs = zinc_q4k_lane_scales(gm, i);
        const ZincQ4kLaneScales us = zinc_q4k_lane_scales(um, i);
        #pragma unroll
        for (unsigned tok = 0u; tok < B; ++tok) {
            const ZincQ8LaneAct x = zinc_q8_lane_act(xq + ((size_t)(2u * sb + (i >> 1)) * B + tok) * 144u, g, h);
            sum_gate[tok] += zinc_q4k_lane_dot(gw, gs, x, h == 0u);
            sum_up[tok] += zinc_q4k_lane_dot(uw, us, x, h == 0u);
        }
        gm = gm_n;
        um = um_n;
        gw = gw_n;
        uw = uw_n;
    }

    #pragma unroll
    for (unsigned tok = 0u; tok < B; ++tok) {
        sum_gate[tok] = zinc_warp_reduce_sum(sum_gate[tok]);
        sum_up[tok] = zinc_warp_reduce_sum(sum_up[tok]);
    }
    if (lane == 0u) {
        #pragma unroll
        for (unsigned tok = 0u; tok < B; ++tok) {
            const float silu = sum_gate[tok] / (1.0f + expf(-sum_gate[tok]));
            y[(size_t)tok * pc.M + row] = silu * sum_up[tok];
        }
    }
}

extern "C" __global__ void dmmv_q4k_q8_btok1_v2(const unsigned char* a, const unsigned char* xq, float* y, DmmvPush pc) { zinc_dmmv_q4k_q8_btok_v2<1u>(a, xq, y, pc); }
extern "C" __global__ void dmmv_q4k_q8_btok2_v2(const unsigned char* a, const unsigned char* xq, float* y, DmmvPush pc) { zinc_dmmv_q4k_q8_btok_v2<2u>(a, xq, y, pc); }
extern "C" __global__ void dmmv_q4k_q8_btok3_v2(const unsigned char* a, const unsigned char* xq, float* y, DmmvPush pc) { zinc_dmmv_q4k_q8_btok_v2<3u>(a, xq, y, pc); }
extern "C" __global__ void dmmv_q4k_q8_btok4_v2(const unsigned char* a, const unsigned char* xq, float* y, DmmvPush pc) { zinc_dmmv_q4k_q8_btok_v2<4u>(a, xq, y, pc); }
extern "C" __global__ void dmmv_q4k_gate_up_swiglu_q8_btok1_v2(const unsigned char* g, const unsigned char* u, const unsigned char* xq, float* y, DmmvPush pc) { zinc_dmmv_q4k_gate_up_swiglu_q8_btok_v2<1u>(g, u, xq, y, pc); }
extern "C" __global__ void dmmv_q4k_gate_up_swiglu_q8_btok2_v2(const unsigned char* g, const unsigned char* u, const unsigned char* xq, float* y, DmmvPush pc) { zinc_dmmv_q4k_gate_up_swiglu_q8_btok_v2<2u>(g, u, xq, y, pc); }
extern "C" __global__ void dmmv_q4k_gate_up_swiglu_q8_btok3_v2(const unsigned char* g, const unsigned char* u, const unsigned char* xq, float* y, DmmvPush pc) { zinc_dmmv_q4k_gate_up_swiglu_q8_btok_v2<3u>(g, u, xq, y, pc); }
extern "C" __global__ void dmmv_q4k_gate_up_swiglu_q8_btok4_v2(const unsigned char* g, const unsigned char* u, const unsigned char* xq, float* y, DmmvPush pc) { zinc_dmmv_q4k_gate_up_swiglu_q8_btok_v2<4u>(g, u, xq, y, pc); }

extern "C" __global__ void dmmv_q4k_q8_btok2(
    const unsigned* a, const unsigned char* xq, float* y, DmmvPush pc) {
    zinc_dmmv_q4k_q8_btok<2u>(a, xq, y, pc);
}
extern "C" __global__ void dmmv_q4k_q8_btok3(
    const unsigned* a, const unsigned char* xq, float* y, DmmvPush pc) {
    zinc_dmmv_q4k_q8_btok<3u>(a, xq, y, pc);
}
extern "C" __global__ void dmmv_q4k_q8_btok4(
    const unsigned* a, const unsigned char* xq, float* y, DmmvPush pc) {
    zinc_dmmv_q4k_q8_btok<4u>(a, xq, y, pc);
}

__device__ __forceinline__ float zinc_q5k_q8_block_dot(
    const unsigned* a, unsigned blk, unsigned q_off, unsigned l0, unsigned shift,
    int q0, int q1, int q2, int q3,
    float2 ds0, float2 ds1, float2 ds2, float2 ds3, bool min_lane)
{
    const unsigned dd = a[blk];
    const float d = zinc_half_to_float((unsigned short)(dd & 0xffffu));
    const float dm = zinc_half_to_float((unsigned short)(dd >> 16));
    const unsigned sc0 = a[blk + 1u], sc1 = a[blk + 2u], sc2 = a[blk + 3u];
    const unsigned qh = a[blk + 4u + (l0 >> 2)];
    const unsigned qs0 = a[blk + 12u + (q_off >> 2)];
    const unsigned qs1 = a[blk + 12u + (q_off >> 2) + 16u];
    const unsigned s0 = sc0 >> shift, s1 = sc1 >> shift, s2 = sc2 >> shift;
    const float f0 = d * (float)(s0 & 0x3fu), b0 = dm * (float)(s1 & 0x3fu);
    const float f1 = d * (float)((s0 >> 8) & 0x3fu), b1 = dm * (float)((s1 >> 8) & 0x3fu);
    const float f2 = d * (float)((s2 & 0xfu) | ((s0 & 0xc0u) >> 2));
    const float b2 = dm * (float)(((s2 & 0xf0u) >> 4) | ((s1 & 0xc0u) >> 2));
    const float f3 = d * (float)(((s2 >> 8) & 0xfu) | (((s0 >> 8) & 0xc0u) >> 2));
    const float b3 = dm * (float)((((s2 >> 8) & 0xf0u) >> 4) | (((s1 >> 8) & 0xc0u) >> 2));
    const unsigned hb = 2u * (shift >> 4);
    const int v0 = (int)((qs0 & 0x0f0f0f0fu) | (((qh >> hb) & 0x01010101u) << 4));
    const int v1 = (int)(((qs0 >> 4) & 0x0f0f0f0fu) | (((qh >> (hb + 1u)) & 0x01010101u) << 4));
    const int v2 = (int)((qs1 & 0x0f0f0f0fu) | (((qh >> (hb + 4u)) & 0x01010101u) << 4));
    const int v3 = (int)(((qs1 >> 4) & 0x0f0f0f0fu) | (((qh >> (hb + 5u)) & 0x01010101u) << 4));
    float sum = f0 * ds0.x * (float)__dp4a(v0, q0, 0);
    sum += f1 * ds1.x * (float)__dp4a(v1, q1, 0);
    sum += f2 * ds2.x * (float)__dp4a(v2, q2, 0);
    sum += f3 * ds3.x * (float)__dp4a(v3, q3, 0);
    if (min_lane) sum -= b0 * ds0.y + b1 * ds1.y + b2 * ds2.y + b3 * ds3.y;
    return sum;
}

extern "C" __global__ void dmmv_q5k_q8_fast(
    const unsigned* __restrict__ a,
    const unsigned char* __restrict__ xq,
    float* __restrict__ y, DmmvPush pc)
{
    const unsigned row = blockIdx.x;
    if (row >= pc.M) return;
    const unsigned tid = threadIdx.x, itid = tid & 15u, grp = tid >> 4;
    const unsigned il = itid >> 2, ir = itid & 3u;
    const unsigned v_im = il >> 1, v_in = il & 1u;
    const unsigned l0 = 4u * (2u * ir + v_in);
    const unsigned q_off = 32u * v_im + l0;
    const unsigned shift = v_im * 16u;
    const unsigned ngrp = blockDim.x >> 4;
    const unsigned bpr = pc.K >> 8;
    const unsigned row_base = (pc.a_offset >> 2) + row * bpr * 44u;
    float sum = 0.0f;

    for (unsigned sb = grp; sb < bpr; sb += ngrp) {
        const unsigned char* h0 = xq + (size_t)(2u * sb) * 144u;
        const unsigned char* h1 = h0 + 144u;
        const unsigned g = 2u * v_im;
        const int q0 = *(const int*)(h0 + 16u + g * 32u + l0);
        const int q1 = *(const int*)(h0 + 16u + (g + 1u) * 32u + l0);
        const int q2 = *(const int*)(h1 + 16u + g * 32u + l0);
        const int q3 = *(const int*)(h1 + 16u + (g + 1u) * 32u + l0);
        const float2 ds0 = __half22float2(*(const half2*)(h0 + g * 4u));
        const float2 ds1 = __half22float2(*(const half2*)(h0 + (g + 1u) * 4u));
        const float2 ds2 = __half22float2(*(const half2*)(h1 + g * 4u));
        const float2 ds3 = __half22float2(*(const half2*)(h1 + (g + 1u) * 4u));
        const unsigned blk = row_base + sb * 44u;
        sum += zinc_q5k_q8_block_dot(a, blk, q_off, l0, shift, q0, q1, q2, q3, ds0, ds1, ds2, ds3, l0 == 0u);
    }

    sum = zinc_block_reduce_sum(sum);
    if (tid == 0u) {
        const unsigned yi = (pc.y_offset >> 2) + row;
        if (pc.acc_mode != 0u) y[yi] += sum;
        else y[yi] = sum;
    }
}

// Multi-token verification twin of dmmv_q5k_q8_fast: each Q5_K super-block
// row slice is decoded once and dotted against B packed-Q8 activation rows
// (ROCm MMQ layout [K/128][B][144]). Per token the arithmetic, thread mapping
// and reduction tree match dmmv_q5k_q8_fast, so each row equals a single-token
// decode of it. The old f32-activation btok ran near 58% of DRAM bandwidth on
// Qwen 3.8 27B's ssm_out (5120 x 6144).
template <unsigned B>
__device__ __forceinline__ void zinc_dmmv_q5k_q8_btok(
    const unsigned* __restrict__ a,
    const unsigned char* __restrict__ xq,
    float* __restrict__ y, DmmvPush pc)
{
    const unsigned row = blockIdx.x;
    if (row >= pc.M) return;
    const unsigned tid = threadIdx.x, itid = tid & 15u, grp = tid >> 4;
    const unsigned il = itid >> 2, ir = itid & 3u;
    const unsigned v_im = il >> 1, v_in = il & 1u;
    const unsigned l0 = 4u * (2u * ir + v_in);
    const unsigned q_off = 32u * v_im + l0;
    const unsigned shift = v_im * 16u;
    const unsigned ngrp = blockDim.x >> 4;
    const unsigned bpr = pc.K >> 8;
    const unsigned row_base = (pc.a_offset >> 2) + row * bpr * 44u;
    float sum[B] = {};

    for (unsigned sb = grp; sb < bpr; sb += ngrp) {
        const unsigned blk = row_base + sb * 44u;
        const unsigned dd = a[blk];
        const float d = zinc_half_to_float((unsigned short)(dd & 0xffffu));
        const float dm = zinc_half_to_float((unsigned short)(dd >> 16));
        const unsigned sc0 = a[blk + 1u], sc1 = a[blk + 2u], sc2 = a[blk + 3u];
        const unsigned qh = a[blk + 4u + (l0 >> 2)];
        const unsigned qs0 = a[blk + 12u + (q_off >> 2)];
        const unsigned qs1 = a[blk + 12u + (q_off >> 2) + 16u];
        const unsigned s0 = sc0 >> shift, s1 = sc1 >> shift, s2 = sc2 >> shift;
        const float f0 = d * (float)(s0 & 0x3fu), b0 = dm * (float)(s1 & 0x3fu);
        const float f1 = d * (float)((s0 >> 8) & 0x3fu), b1 = dm * (float)((s1 >> 8) & 0x3fu);
        const float f2 = d * (float)((s2 & 0xfu) | ((s0 & 0xc0u) >> 2));
        const float b2 = dm * (float)(((s2 & 0xf0u) >> 4) | ((s1 & 0xc0u) >> 2));
        const float f3 = d * (float)(((s2 >> 8) & 0xfu) | (((s0 >> 8) & 0xc0u) >> 2));
        const float b3 = dm * (float)((((s2 >> 8) & 0xf0u) >> 4) | (((s1 >> 8) & 0xc0u) >> 2));
        const unsigned hb = 2u * (shift >> 4);
        const int v0 = (int)((qs0 & 0x0f0f0f0fu) | (((qh >> hb) & 0x01010101u) << 4));
        const int v1 = (int)(((qs0 >> 4) & 0x0f0f0f0fu) | (((qh >> (hb + 1u)) & 0x01010101u) << 4));
        const int v2 = (int)((qs1 & 0x0f0f0f0fu) | (((qh >> (hb + 4u)) & 0x01010101u) << 4));
        const int v3 = (int)(((qs1 >> 4) & 0x0f0f0f0fu) | (((qh >> (hb + 5u)) & 0x01010101u) << 4));
        const unsigned g = 2u * v_im;
        const bool min_lane = l0 == 0u;
        #pragma unroll
        for (unsigned tok = 0u; tok < B; ++tok) {
            const unsigned char* h0 = xq + ((size_t)(2u * sb) * B + tok) * 144u;
            const unsigned char* h1 = xq + ((size_t)(2u * sb + 1u) * B + tok) * 144u;
            const int q0 = *(const int*)(h0 + 16u + g * 32u + l0);
            const int q1 = *(const int*)(h0 + 16u + (g + 1u) * 32u + l0);
            const int q2 = *(const int*)(h1 + 16u + g * 32u + l0);
            const int q3 = *(const int*)(h1 + 16u + (g + 1u) * 32u + l0);
            const float2 ds0 = __half22float2(*(const half2*)(h0 + g * 4u));
            const float2 ds1 = __half22float2(*(const half2*)(h0 + (g + 1u) * 4u));
            const float2 ds2 = __half22float2(*(const half2*)(h1 + g * 4u));
            const float2 ds3 = __half22float2(*(const half2*)(h1 + (g + 1u) * 4u));
            float s = f0 * ds0.x * (float)__dp4a(v0, q0, 0);
            s += f1 * ds1.x * (float)__dp4a(v1, q1, 0);
            s += f2 * ds2.x * (float)__dp4a(v2, q2, 0);
            s += f3 * ds3.x * (float)__dp4a(v3, q3, 0);
            if (min_lane) s -= b0 * ds0.y + b1 * ds1.y + b2 * ds2.y + b3 * ds3.y;
            sum[tok] += s;
        }
    }

    zinc_block_reduce_sum_many<B>(sum);
    if (tid == 0u) {
        #pragma unroll
        for (unsigned tok = 0u; tok < B; ++tok) {
            const unsigned yi = (pc.y_offset >> 2) + tok * pc.M + row;
            if (pc.acc_mode != 0u) y[yi] += sum[tok];
            else y[yi] = sum[tok];
        }
    }
}

// Q5_K twin of zinc_dmmv_q4k_q8_btok_v2: same lane split and scale packing;
// the fifth bit of each value comes from the shared 32-byte qh plane (bit j
// of byte l belongs to sub-block j). Block: d,dmin | scales[12] | qh[32] | qs[128].
__device__ __forceinline__ uint4 zinc_q5_lane_values(uint4 w, uint4 qh, unsigned nib_shift, unsigned bit) {
    uint4 r;
    r.x = ((w.x >> nib_shift) & 0x0f0f0f0fu) | (((qh.x >> bit) & 0x01010101u) << 4);
    r.y = ((w.y >> nib_shift) & 0x0f0f0f0fu) | (((qh.y >> bit) & 0x01010101u) << 4);
    r.z = ((w.z >> nib_shift) & 0x0f0f0f0fu) | (((qh.z >> bit) & 0x01010101u) << 4);
    r.w = ((w.w >> nib_shift) & 0x0f0f0f0fu) | (((qh.w >> bit) & 0x01010101u) << 4);
    return r;
}

__device__ __forceinline__ int zinc_dp4a16_raw(uint4 v, int4 x) {
    int acc = __dp4a((int)v.x, x.x, 0);
    acc = __dp4a((int)v.y, x.y, acc);
    acc = __dp4a((int)v.z, x.z, acc);
    return __dp4a((int)v.w, x.w, acc);
}

template <unsigned B>
__device__ __forceinline__ void zinc_dmmv_q5k_q8_btok_v2(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ xq,
    float* __restrict__ y, DmmvPush pc)
{
    const unsigned row = blockIdx.x;
    if (row >= pc.M) return;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned sbl = lane >> 3, i = (lane >> 1) & 3u, h = lane & 1u;
    const unsigned g = 2u * (i & 1u);
    const unsigned bpr = pc.K >> 8;
    const unsigned char* arow = a + pc.a_offset + (size_t)row * bpr * 176u;
    const unsigned qh_off = 16u + 16u * h, qs_off = 48u + 32u * i + 16u * h;
    float sum[B] = {};

    uint4 meta = {}, qh = {}, w = {};
    if (sbl < bpr) {
        const unsigned char* bb = arow + (size_t)sbl * 176u;
        meta = *(const uint4*)bb;
        qh = *(const uint4*)(bb + qh_off);
        w = *(const uint4*)(bb + qs_off);
    }
    for (unsigned sb = sbl; sb < bpr; sb += 4u) {
        uint4 meta_n = {}, qh_n = {}, w_n = {};
        if (sb + 4u < bpr) {
            const unsigned char* bn = arow + (size_t)(sb + 4u) * 176u;
            meta_n = *(const uint4*)bn;
            qh_n = *(const uint4*)(bn + qh_off);
            w_n = *(const uint4*)(bn + qs_off);
        }
        const ZincQ4kLaneScales s = zinc_q4k_lane_scales(meta, i);
        const uint4 v0 = zinc_q5_lane_values(w, qh, 0u, 2u * i);
        const uint4 v1 = zinc_q5_lane_values(w, qh, 4u, 2u * i + 1u);
        #pragma unroll
        for (unsigned tok = 0u; tok < B; ++tok) {
            const ZincQ8LaneAct x = zinc_q8_lane_act(xq + ((size_t)(2u * sb + (i >> 1)) * B + tok) * 144u, g, h);
            float r = s.f0 * x.ds0.x * (float)zinc_dp4a16_raw(v0, x.a0) + s.f1 * x.ds1.x * (float)zinc_dp4a16_raw(v1, x.a1);
            if (h == 0u) r -= s.b0 * x.ds0.y + s.b1 * x.ds1.y;
            sum[tok] += r;
        }
        meta = meta_n;
        qh = qh_n;
        w = w_n;
    }

    #pragma unroll
    for (unsigned tok = 0u; tok < B; ++tok) sum[tok] = zinc_warp_reduce_sum(sum[tok]);
    if (lane == 0u) {
        #pragma unroll
        for (unsigned tok = 0u; tok < B; ++tok) {
            const unsigned yi = (pc.y_offset >> 2) + tok * pc.M + row;
            if (pc.acc_mode != 0u) y[yi] += sum[tok];
            else y[yi] = sum[tok];
        }
    }
}

extern "C" __global__ void dmmv_q5k_q8_btok1_v2(const unsigned char* a, const unsigned char* xq, float* y, DmmvPush pc) { zinc_dmmv_q5k_q8_btok_v2<1u>(a, xq, y, pc); }
extern "C" __global__ void dmmv_q5k_q8_btok2_v2(const unsigned char* a, const unsigned char* xq, float* y, DmmvPush pc) { zinc_dmmv_q5k_q8_btok_v2<2u>(a, xq, y, pc); }
extern "C" __global__ void dmmv_q5k_q8_btok3_v2(const unsigned char* a, const unsigned char* xq, float* y, DmmvPush pc) { zinc_dmmv_q5k_q8_btok_v2<3u>(a, xq, y, pc); }
extern "C" __global__ void dmmv_q5k_q8_btok4_v2(const unsigned char* a, const unsigned char* xq, float* y, DmmvPush pc) { zinc_dmmv_q5k_q8_btok_v2<4u>(a, xq, y, pc); }

extern "C" __global__ void dmmv_q5k_q8_btok2(const unsigned* a, const unsigned char* xq, float* y, DmmvPush pc) { zinc_dmmv_q5k_q8_btok<2u>(a, xq, y, pc); }
extern "C" __global__ void dmmv_q5k_q8_btok3(const unsigned* a, const unsigned char* xq, float* y, DmmvPush pc) { zinc_dmmv_q5k_q8_btok<3u>(a, xq, y, pc); }
extern "C" __global__ void dmmv_q5k_q8_btok4(const unsigned* a, const unsigned char* xq, float* y, DmmvPush pc) { zinc_dmmv_q5k_q8_btok<4u>(a, xq, y, pc); }

extern "C" __global__ void dmmv_q4k_gate_up_swiglu_q8(
    const unsigned* __restrict__ gate,
    const unsigned* __restrict__ up,
    const unsigned char* __restrict__ xq,
    float* __restrict__ y, DmmvPush pc)
{
    const unsigned row = blockIdx.x;
    if (row >= pc.M) return;
    const unsigned tid = threadIdx.x, itid = tid & 15u, grp = tid >> 4;
    const unsigned il = itid >> 2, ir = itid & 3u;
    const unsigned v_im = il >> 1, v_in = il & 1u;
    const unsigned l0 = 4u * (2u * ir + v_in);
    const unsigned q_off = 32u * v_im + l0;
    const unsigned shift = v_im * 16u;
    const unsigned ngrp = blockDim.x >> 4;
    const unsigned bpr = pc.K >> 8;
    const unsigned row_base = row * bpr * 36u;
    float sum_gate = 0.0f, sum_up = 0.0f;

    #pragma unroll 5
    for (unsigned sb = grp; sb < bpr; sb += ngrp) {
        const unsigned char* h0 = xq + (size_t)(2u * sb) * 144u;
        const unsigned char* h1 = h0 + 144u;
        const unsigned g = 2u * v_im;
        const int q0 = *(const int*)(h0 + 16u + g * 32u + l0);
        const int q1 = *(const int*)(h0 + 16u + (g + 1u) * 32u + l0);
        const int q2 = *(const int*)(h1 + 16u + g * 32u + l0);
        const int q3 = *(const int*)(h1 + 16u + (g + 1u) * 32u + l0);
        const float2 ds0 = __half22float2(*(const half2*)(h0 + g * 4u));
        const float2 ds1 = __half22float2(*(const half2*)(h0 + (g + 1u) * 4u));
        const float2 ds2 = __half22float2(*(const half2*)(h1 + g * 4u));
        const float2 ds3 = __half22float2(*(const half2*)(h1 + (g + 1u) * 4u));
        const bool min_lane = l0 == 0u;
        const unsigned blk = row_base + sb * 36u;
        const unsigned q_word = 4u + (q_off >> 2);
        const unsigned gate_qs0 = gate[blk + q_word];
        const unsigned gate_qs1 = gate[blk + q_word + 16u];
        const unsigned up_qs0 = up[blk + q_word];
        const unsigned up_qs1 = up[blk + q_word + 16u];
        uint4 scale_meta = {};
        const bool scale_lane = (itid & 3u) == 0u;
        const unsigned* scale_matrix = (itid & 4u) != 0u ? up : gate;
        if (scale_lane) scale_meta = *(const uint4*)(scale_matrix + blk);
        float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        if (scale_lane)
            zinc_q4k_q8_scale_factors(scale_meta, shift, f0, f1, f2, f3, b0, b1, b2, b3);
        const unsigned gate_scale_src = (grp & 1u) * 16u + v_im * 8u;
        const float gf0 = __shfl_sync(0xffffffffu, f0, gate_scale_src);
        const float gf1 = __shfl_sync(0xffffffffu, f1, gate_scale_src);
        const float gf2 = __shfl_sync(0xffffffffu, f2, gate_scale_src);
        const float gf3 = __shfl_sync(0xffffffffu, f3, gate_scale_src);
        const float gb0 = __shfl_sync(0xffffffffu, b0, gate_scale_src);
        const float gb1 = __shfl_sync(0xffffffffu, b1, gate_scale_src);
        const float gb2 = __shfl_sync(0xffffffffu, b2, gate_scale_src);
        const float gb3 = __shfl_sync(0xffffffffu, b3, gate_scale_src);
        sum_gate += zinc_q4k_q8_block_dot_scaled(gate_qs0, gate_qs1,
            q0, q1, q2, q3, ds0, ds1, ds2, ds3, min_lane,
            gf0, gf1, gf2, gf3, gb0, gb1, gb2, gb3);
        const unsigned up_scale_src = gate_scale_src + 4u;
        const float uf0 = __shfl_sync(0xffffffffu, f0, up_scale_src);
        const float uf1 = __shfl_sync(0xffffffffu, f1, up_scale_src);
        const float uf2 = __shfl_sync(0xffffffffu, f2, up_scale_src);
        const float uf3 = __shfl_sync(0xffffffffu, f3, up_scale_src);
        const float ub0 = __shfl_sync(0xffffffffu, b0, up_scale_src);
        const float ub1 = __shfl_sync(0xffffffffu, b1, up_scale_src);
        const float ub2 = __shfl_sync(0xffffffffu, b2, up_scale_src);
        const float ub3 = __shfl_sync(0xffffffffu, b3, up_scale_src);
        sum_up += zinc_q4k_q8_block_dot_scaled(up_qs0, up_qs1,
            q0, q1, q2, q3, ds0, ds1, ds2, ds3, min_lane,
            uf0, uf1, uf2, uf3, ub0, ub1, ub2, ub3);
    }

    zinc_block_reduce_sum_pair(sum_gate, sum_up);
    if (tid == 0u) {
        if (pc.acc_mode != 0u) {
            const float k = 0.7978845608028654f;
            const float gelu = 0.5f * sum_gate *
                (1.0f + tanhf(k * (sum_gate + 0.044715f * sum_gate * sum_gate * sum_gate)));
            y[row] = gelu * sum_up;
        } else {
            const float silu = sum_gate / (1.0f + expf(-sum_gate));
            y[row] = silu * sum_up;
        }
    }
}

// Two-token verifier variant of the fused dense FFN. Gate and up share each
// packed activation load, their reductions share one rendezvous, and SwiGLU is
// written directly so the verifier avoids two full intermediate tensors.
template <unsigned B>
__device__ __forceinline__ void zinc_dmmv_q4k_gate_up_swiglu_q8_btok(
    const unsigned* __restrict__ gate,
    const unsigned* __restrict__ up,
    const unsigned char* __restrict__ xq,
    float* __restrict__ y, DmmvPush pc)
{
    const unsigned row = blockIdx.x;
    if (row >= pc.M) return;
    const unsigned tid = threadIdx.x, itid = tid & 15u, grp = tid >> 4;
    const unsigned il = itid >> 2, ir = itid & 3u;
    const unsigned v_im = il >> 1, v_in = il & 1u;
    const unsigned l0 = 4u * (2u * ir + v_in);
    const unsigned q_off = 32u * v_im + l0;
    const unsigned shift = v_im * 16u;
    const unsigned ngrp = blockDim.x >> 4;
    const unsigned bpr = pc.K >> 8;
    const unsigned row_base = row * bpr * 36u;
    float sum_gate[B] = {};
    float sum_up[B] = {};

    #pragma unroll 5
    for (unsigned sb = grp; sb < bpr; sb += ngrp) {
        const unsigned blk = row_base + sb * 36u;
        const unsigned q_word = 4u + (q_off >> 2);
        const unsigned gate_qs0 = gate[blk + q_word];
        const unsigned gate_qs1 = gate[blk + q_word + 16u];
        const unsigned up_qs0 = up[blk + q_word];
        const unsigned up_qs1 = up[blk + q_word + 16u];
        uint4 scale_meta = {};
        const bool scale_lane = (itid & 3u) == 0u;
        const unsigned* scale_matrix = (itid & 4u) != 0u ? up : gate;
        if (scale_lane) scale_meta = *(const uint4*)(scale_matrix + blk);
        float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        if (scale_lane)
            zinc_q4k_q8_scale_factors(scale_meta, shift, f0, f1, f2, f3, b0, b1, b2, b3);
        const unsigned gate_scale_src = (grp & 1u) * 16u + v_im * 8u;
        const float gf0 = __shfl_sync(0xffffffffu, f0, gate_scale_src);
        const float gf1 = __shfl_sync(0xffffffffu, f1, gate_scale_src);
        const float gf2 = __shfl_sync(0xffffffffu, f2, gate_scale_src);
        const float gf3 = __shfl_sync(0xffffffffu, f3, gate_scale_src);
        const float gb0 = __shfl_sync(0xffffffffu, b0, gate_scale_src);
        const float gb1 = __shfl_sync(0xffffffffu, b1, gate_scale_src);
        const float gb2 = __shfl_sync(0xffffffffu, b2, gate_scale_src);
        const float gb3 = __shfl_sync(0xffffffffu, b3, gate_scale_src);
        const unsigned up_scale_src = gate_scale_src + 4u;
        const float uf0 = __shfl_sync(0xffffffffu, f0, up_scale_src);
        const float uf1 = __shfl_sync(0xffffffffu, f1, up_scale_src);
        const float uf2 = __shfl_sync(0xffffffffu, f2, up_scale_src);
        const float uf3 = __shfl_sync(0xffffffffu, f3, up_scale_src);
        const float ub0 = __shfl_sync(0xffffffffu, b0, up_scale_src);
        const float ub1 = __shfl_sync(0xffffffffu, b1, up_scale_src);
        const float ub2 = __shfl_sync(0xffffffffu, b2, up_scale_src);
        const float ub3 = __shfl_sync(0xffffffffu, b3, up_scale_src);
        const unsigned g = 2u * v_im;
        const bool min_lane = l0 == 0u;

        #pragma unroll
        for (unsigned tok = 0u; tok < B; ++tok) {
            const unsigned char* h0 = xq + ((size_t)(2u * sb) * B + tok) * 144u;
            const unsigned char* h1 = xq + ((size_t)(2u * sb + 1u) * B + tok) * 144u;
            const int q0 = *(const int*)(h0 + 16u + g * 32u + l0);
            const int q1 = *(const int*)(h0 + 16u + (g + 1u) * 32u + l0);
            const int q2 = *(const int*)(h1 + 16u + g * 32u + l0);
            const int q3 = *(const int*)(h1 + 16u + (g + 1u) * 32u + l0);
            const float2 ds0 = __half22float2(*(const half2*)(h0 + g * 4u));
            const float2 ds1 = __half22float2(*(const half2*)(h0 + (g + 1u) * 4u));
            const float2 ds2 = __half22float2(*(const half2*)(h1 + g * 4u));
            const float2 ds3 = __half22float2(*(const half2*)(h1 + (g + 1u) * 4u));
            sum_gate[tok] += zinc_q4k_q8_block_dot_scaled(gate_qs0, gate_qs1,
                q0, q1, q2, q3, ds0, ds1, ds2, ds3, min_lane,
                gf0, gf1, gf2, gf3, gb0, gb1, gb2, gb3);
            sum_up[tok] += zinc_q4k_q8_block_dot_scaled(up_qs0, up_qs1,
                q0, q1, q2, q3, ds0, ds1, ds2, ds3, min_lane,
                uf0, uf1, uf2, uf3, ub0, ub1, ub2, ub3);
        }
    }

    zinc_block_reduce_sum_many_pair<B>(sum_gate, sum_up);
    if (tid == 0u) {
        #pragma unroll
        for (unsigned tok = 0u; tok < B; ++tok) {
            const float silu = sum_gate[tok] / (1.0f + expf(-sum_gate[tok]));
            y[(size_t)tok * pc.M + row] = silu * sum_up[tok];
        }
    }
}

extern "C" __global__ void dmmv_q4k_gate_up_swiglu_q8_btok2(
    const unsigned* gate, const unsigned* up, const unsigned char* xq,
    float* y, DmmvPush pc) {
    zinc_dmmv_q4k_gate_up_swiglu_q8_btok<2u>(gate, up, xq, y, pc);
}
extern "C" __global__ void dmmv_q4k_gate_up_swiglu_q8_btok3(
    const unsigned* gate, const unsigned* up, const unsigned char* xq,
    float* y, DmmvPush pc) {
    zinc_dmmv_q4k_gate_up_swiglu_q8_btok<3u>(gate, up, xq, y, pc);
}
extern "C" __global__ void dmmv_q4k_gate_up_swiglu_q8_btok4(
    const unsigned* gate, const unsigned* up, const unsigned char* xq,
    float* y, DmmvPush pc) {
    zinc_dmmv_q4k_gate_up_swiglu_q8_btok<4u>(gate, up, xq, y, pc);
}

// Exact-route MoE twin of the Q8 gate/up matvec. Unlike padded grouped WMMA,
// grid.y contains only real routed rows; gate and up share activation loads.
extern "C" __global__ void dmmv_q4k_experts_grouped_q8_dual(
    const unsigned* __restrict__ a,
    const unsigned char* __restrict__ xq,
    float* __restrict__ gate,
    float* __restrict__ up,
    const unsigned* __restrict__ expert_ids,
    const unsigned* __restrict__ order,
    ExpertsQ8Push pc)
{
    const unsigned packed = order[blockIdx.y];
    const unsigned tok = packed >> 16;
    const unsigned slot = packed & 0xffffu;
    const unsigned expert = expert_ids[(size_t)tok * pc.routing_stride + slot];
    const unsigned tid = threadIdx.x;
    const unsigned row_group = tid >> 4;
    const unsigned itid = tid & 15u;
    const unsigned row = blockIdx.x * 16u + row_group;
    if (row >= pc.M) return;
    const unsigned il = itid >> 2, ir = itid & 3u;
    const unsigned v_im = il >> 1, v_in = il & 1u;
    const unsigned l0 = 4u * (2u * ir + v_in);
    const unsigned q_off = 32u * v_im + l0;
    const unsigned shift = v_im * 16u;
    const unsigned bpr = pc.K >> 8;
    const unsigned expert_base = (expert * pc.slice) >> 2;
    const unsigned gate_base = expert_base + row * bpr * 36u;
    const unsigned up_base = expert_base + (pc.up_base >> 2) + row * bpr * 36u;
    float sum_gate = 0.0f, sum_up = 0.0f;

    for (unsigned sb = 0u; sb < bpr; ++sb) {
        const unsigned g = 2u * v_im;
        const unsigned char* h0 = xq + ((size_t)(2u * sb) * pc.T + tok) * 144u;
        const unsigned char* h1 = xq + ((size_t)(2u * sb + 1u) * pc.T + tok) * 144u;
        const int q0 = *(const int*)(h0 + 16u + g * 32u + l0);
        const int q1 = *(const int*)(h0 + 16u + (g + 1u) * 32u + l0);
        const int q2 = *(const int*)(h1 + 16u + g * 32u + l0);
        const int q3 = *(const int*)(h1 + 16u + (g + 1u) * 32u + l0);
        const float2 ds0 = __half22float2(*(const half2*)(h0 + g * 4u));
        const float2 ds1 = __half22float2(*(const half2*)(h0 + (g + 1u) * 4u));
        const float2 ds2 = __half22float2(*(const half2*)(h1 + g * 4u));
        const float2 ds3 = __half22float2(*(const half2*)(h1 + (g + 1u) * 4u));
        const bool min_lane = l0 == 0u;
        sum_gate += zinc_q4k_q8_block_dot(a, gate_base + sb * 36u, q_off, shift,
            q0, q1, q2, q3, ds0, ds1, ds2, ds3, min_lane);
        sum_up += zinc_q4k_q8_block_dot(a, up_base + sb * 36u, q_off, shift,
            q0, q1, q2, q3, ds0, ds1, ds2, ds3, min_lane);
    }

    #pragma unroll
    for (unsigned off = 8u; off > 0u; off >>= 1) {
        sum_gate += __shfl_down_sync(0xffffffffu, sum_gate, off);
        sum_up += __shfl_down_sync(0xffffffffu, sum_up, off);
    }
    if (itid == 0u) {
        const size_t yi = (size_t)tok * pc.dst_tok_stride + (size_t)slot * pc.M + row;
        if (pc.fuse_activation != 0u) {
            const float k = 0.7978845608028654f;
            const float gelu = 0.5f * sum_gate *
                (1.0f + tanhf(k * (sum_gate + 0.044715f * sum_gate * sum_gate * sum_gate)));
            gate[yi] = gelu * sum_up;
        } else {
            gate[yi] = sum_gate;
            up[yi] = sum_up;
        }
    }
}

// Exact-route affine Q5_1 down matvec against routed Q8_1 activations. Eight
// threads consume one 32-value quant block via packed dp4a; no padded columns.
template <unsigned RM>
__device__ __forceinline__ void zinc_dmmv_q5_1_experts_grouped_q8(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ xq,
    float* __restrict__ y,
    const unsigned* __restrict__ expert_ids,
    const unsigned* __restrict__ order,
    ExpertsQ8Push pc)
{
    const unsigned packed = order[blockIdx.y];
    const unsigned tok = packed >> 16;
    const unsigned slot = packed & 0xffffu;
    const unsigned expert = expert_ids[(size_t)tok * pc.routing_stride + slot];
    const unsigned tid = threadIdx.x;
    const unsigned row_group = tid >> 3;
    const unsigned lane = tid & 7u;
    const unsigned row = blockIdx.x * RM + row_group;
    if (row >= pc.M) return;
    const unsigned bpr = pc.K >> 5;
    const unsigned src_row = tok * pc.n_used + slot;
    const unsigned char* const arow = a + (size_t)expert * pc.slice +
        (size_t)row * bpr * 24u;
    float sum = 0.0f;

    for (unsigned b = 0u; b < bpr; ++b) {
        const unsigned char* blk = arow + (size_t)b * 24u;
        const float2 dm = __half22float2(*(const half2*)blk);
        const unsigned qh = *(const unsigned*)(blk + 4u);
        const unsigned char* qs = blk + 8u;
        unsigned wq = 0u;
        #pragma unroll
        for (unsigned j = 0u; j < 4u; ++j) {
            const unsigned k = lane * 4u + j;
            const unsigned ql = k < 16u ? (unsigned)(qs[k] & 0xfu) : (unsigned)(qs[k - 16u] >> 4);
            const unsigned q = ql | (((qh >> k) & 1u) << 4);
            wq |= q << (j * 8u);
        }
        const unsigned h = b >> 2;
        const unsigned g = b & 3u;
        const unsigned char* xb = xq + ((size_t)h * pc.T + src_row) * 144u;
        const int xqi = *(const int*)(xb + 16u + g * 32u + lane * 4u);
        const float2 ds = __half22float2(*(const half2*)(xb + g * 4u));
        sum += dm.x * ds.x * (float)__dp4a((int)wq, xqi, 0);
        if (lane == 0u) sum += dm.y * ds.y;
    }

    #pragma unroll
    for (unsigned off = 4u; off > 0u; off >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (lane == 0u) {
        y[(size_t)tok * pc.dst_tok_stride + (size_t)slot * pc.M + row] = sum;
    }
}

extern "C" __global__ void dmmv_q5_1_experts_grouped_q8(
    const unsigned char* a, const unsigned char* xq, float* y,
    const unsigned* expert_ids, const unsigned* order, ExpertsQ8Push pc) {
    zinc_dmmv_q5_1_experts_grouped_q8<32u>(a, xq, y, expert_ids, order, pc);
}

extern "C" __global__ void dmmv_q5_1_experts_grouped_q8_m8(
    const unsigned char* a, const unsigned char* xq, float* y,
    const unsigned* expert_ids, const unsigned* order, ExpertsQ8Push pc) {
    zinc_dmmv_q5_1_experts_grouped_q8<8u>(a, xq, y, expert_ids, order, pc);
}

extern "C" __global__ void dmmv_q5_1_experts_grouped_q8_m16(
    const unsigned char* a, const unsigned char* xq, float* y,
    const unsigned* expert_ids, const unsigned* order, ExpertsQ8Push pc) {
    zinc_dmmv_q5_1_experts_grouped_q8<16u>(a, xq, y, expert_ids, order, pc);
}

extern "C" __global__ void dmmv_q5_1_experts_grouped_q8_m64(
    const unsigned char* a, const unsigned char* xq, float* y,
    const unsigned* expert_ids, const unsigned* order, ExpertsQ8Push pc) {
    zinc_dmmv_q5_1_experts_grouped_q8<64u>(a, xq, y, expert_ids, order, pc);
}

// Four-route Q5_1 down tile. Sorting routes into four-wide expert buckets lets
// every weight load feed up to four routed activations while limiting short-
// prompt padding to at most three rows per expert.
template <unsigned RT>
__device__ __forceinline__ void zinc_dmmv_q5_1_experts_grouped_q8_tiled(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ xq,
    float* __restrict__ y,
    const unsigned* __restrict__ order,
    const unsigned* __restrict__ tile_expert,
    ExpertsQ8Push pc)
{
    const unsigned INV = 0xffffffffu;
    const unsigned expert = tile_expert[blockIdx.y];
    if (expert == INV) return;
    const unsigned tid = threadIdx.x;
    const unsigned row_group = tid >> 3;
    const unsigned lane = tid & 7u;
    const unsigned row = blockIdx.x * 32u + row_group;
    if (row >= pc.M) return;
    const unsigned bpr = pc.K >> 5;
    const unsigned char* const arow = a + (size_t)expert * pc.slice +
        (size_t)row * bpr * 24u;
    const unsigned t0 = blockIdx.y * RT;
    unsigned packed[RT];
    float sum[RT] = {};
    #pragma unroll
    for (unsigned r = 0u; r < RT; ++r) packed[r] = order[t0 + r];

    for (unsigned b = 0u; b < bpr; ++b) {
        const unsigned char* blk = arow + (size_t)b * 24u;
        const float2 dm = __half22float2(*(const half2*)blk);
        const unsigned qh = *(const unsigned*)(blk + 4u);
        const unsigned char* qs = blk + 8u;
        unsigned wq = 0u;
        #pragma unroll
        for (unsigned j = 0u; j < 4u; ++j) {
            const unsigned k = lane * 4u + j;
            const unsigned ql = k < 16u ? (unsigned)(qs[k] & 0xfu) : (unsigned)(qs[k - 16u] >> 4);
            const unsigned q = ql | (((qh >> k) & 1u) << 4);
            wq |= q << (j * 8u);
        }
        const unsigned h = b >> 2;
        const unsigned g = b & 3u;
        #pragma unroll
        for (unsigned r = 0u; r < RT; ++r) {
            if (packed[r] != INV) {
                const unsigned tok = packed[r] >> 16;
                const unsigned slot = packed[r] & 0xffffu;
                const unsigned src_row = tok * pc.n_used + slot;
                const unsigned char* xb = xq + ((size_t)h * pc.T + src_row) * 144u;
                const int xqi = *(const int*)(xb + 16u + g * 32u + lane * 4u);
                const float2 ds = __half22float2(*(const half2*)(xb + g * 4u));
                sum[r] += dm.x * ds.x * (float)__dp4a((int)wq, xqi, 0);
                if (lane == 0u) sum[r] += dm.y * ds.y;
            }
        }
    }

    #pragma unroll
    for (unsigned off = 4u; off > 0u; off >>= 1) {
        #pragma unroll
        for (unsigned r = 0u; r < RT; ++r)
            sum[r] += __shfl_down_sync(0xffffffffu, sum[r], off);
    }
    if (lane == 0u) {
        #pragma unroll
        for (unsigned r = 0u; r < RT; ++r) {
            if (packed[r] != INV) {
                const unsigned tok = packed[r] >> 16;
                const unsigned slot = packed[r] & 0xffffu;
                y[(size_t)tok * pc.dst_tok_stride + (size_t)slot * pc.M + row] = sum[r];
            }
        }
    }
}

extern "C" __global__ void dmmv_q5_1_experts_grouped_q8_t4(
    const unsigned char* a, const unsigned char* xq, float* y,
    const unsigned* order, const unsigned* tile_expert, ExpertsQ8Push pc) {
    zinc_dmmv_q5_1_experts_grouped_q8_tiled<4u>(a, xq, y, order, tile_expert, pc);
}

extern "C" __global__ void dmmv_q5_1_experts_grouped_q8_t8(
    const unsigned char* a, const unsigned char* xq, float* y,
    const unsigned* order, const unsigned* tile_expert, ExpertsQ8Push pc) {
    zinc_dmmv_q5_1_experts_grouped_q8_tiled<8u>(a, xq, y, order, tile_expert, pc);
}

extern "C" __global__ void dmmv_q5_1_experts_grouped_q8_t16(
    const unsigned char* a, const unsigned char* xq, float* y,
    const unsigned* order, const unsigned* tile_expert, ExpertsQ8Push pc) {
    zinc_dmmv_q5_1_experts_grouped_q8_tiled<16u>(a, xq, y, order, tile_expert, pc);
}

// Q8_0 weight x Q8_1 activation decode matvec. Eight lanes consume one
// 32-value block with packed dot products; the remaining thread groups split
// the row's blocks and reduce once at the end.
extern "C" __global__ void dmmv_q8_0_q8_fast(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ xq,
    float* __restrict__ y, DmmvPush pc)
{
    const unsigned row = blockIdx.x;
    if (row >= pc.M) return;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 7u;
    const unsigned grp = tid >> 3;
    const unsigned ngrp = blockDim.x >> 3;
    const unsigned bpr = pc.K >> 5;
    const unsigned char* const arow = a + pc.a_offset + (size_t)row * bpr * 34u;
    float sum = 0.0f;
    for (unsigned b = grp; b < bpr; b += ngrp) {
        const unsigned char* wb = arow + (size_t)b * 34u;
        const float dw = __half2float(*(const half*)wb);
#ifdef ZINC_INTEL
        const int wq = (int)zinc_intel_load_u32_a2(wb + 2u + lane * 4u);
#else
        const int wq = *(const int*)(wb + 2u + lane * 4u);
#endif
        const unsigned h = b >> 2;
        const unsigned g = b & 3u;
        const unsigned char* xb = xq + (size_t)h * 144u;
        const float dx = __half2float(*(const half*)(xb + g * 4u));
        const int xqi = *(const int*)(xb + 16u + g * 32u + lane * 4u);
        sum += dw * dx * (float)__dp4a(wq, xqi, 0);
    }
    sum = zinc_block_reduce_sum(sum);
    if (tid == 0u) y[(pc.y_offset >> 2) + row] = sum;
}

#else
extern "C" __global__ void dmmv_q4k_q8_fast() {}
extern "C" __global__ void dmmv_q5k_q8_fast() {}
extern "C" __global__ void dmmv_q5k_q8_btok2() {}
extern "C" __global__ void dmmv_q5k_q8_btok3() {}
extern "C" __global__ void dmmv_q5k_q8_btok4() {}
extern "C" __global__ void dmmv_q4k_q8_btok2() {}
extern "C" __global__ void dmmv_q4k_q8_btok3() {}
extern "C" __global__ void dmmv_q4k_q8_btok4() {}
extern "C" __global__ void dmmv_q4k_gate_up_swiglu_q8() {}
extern "C" __global__ void dmmv_q4k_gate_up_swiglu_q8_btok2() {}
extern "C" __global__ void dmmv_q4k_gate_up_swiglu_q8_btok3() {}
extern "C" __global__ void dmmv_q4k_gate_up_swiglu_q8_btok4() {}
extern "C" __global__ void dmmv_q4k_q8_btok2_v2() {}
extern "C" __global__ void dmmv_q4k_q8_btok3_v2() {}
extern "C" __global__ void dmmv_q4k_q8_btok4_v2() {}
extern "C" __global__ void dmmv_q4k_gate_up_swiglu_q8_btok2_v2() {}
extern "C" __global__ void dmmv_q4k_gate_up_swiglu_q8_btok3_v2() {}
extern "C" __global__ void dmmv_q4k_gate_up_swiglu_q8_btok4_v2() {}
extern "C" __global__ void dmmv_q4k_pair_q8_btok2_v2() {}
extern "C" __global__ void dmmv_q4k_pair_q8_btok3_v2() {}
extern "C" __global__ void dmmv_q4k_pair_q8_btok4_v2() {}
extern "C" __global__ void dmmv_q5k_q8_btok2_v2() {}
extern "C" __global__ void dmmv_q5k_q8_btok3_v2() {}
extern "C" __global__ void dmmv_q5k_q8_btok4_v2() {}
extern "C" __global__ void dmmv_q4k_experts_grouped_q8_dual() {}
extern "C" __global__ void dmmv_q5_1_experts_grouped_q8() {}
extern "C" __global__ void dmmv_q5_1_experts_grouped_q8_m8() {}
extern "C" __global__ void dmmv_q5_1_experts_grouped_q8_m16() {}
extern "C" __global__ void dmmv_q5_1_experts_grouped_q8_m64() {}
extern "C" __global__ void dmmv_q5_1_experts_grouped_q8_t4() {}
extern "C" __global__ void dmmv_q5_1_experts_grouped_q8_t8() {}
extern "C" __global__ void dmmv_q5_1_experts_grouped_q8_t16() {}
extern "C" __global__ void dmmv_q8_0_q8_fast() {}
#endif

// ---- dmmv_multi4 — up to four same-input matvecs in one launch ---------------
// Block b computes row b of the concatenated outputs: segment s owns rows[s]
// rows of weight w_s, of type types[s] (0 = Q8_0, 1 = BF16 with K % 8 == 0 and
// 16-byte aligned rows), and writes y_s. Q8_0 rows use dmmv_q8_0_fast's
// arithmetic, so at 64 threads they match it bit for bit. Qwen4 decode runs an
// SSM layer's qkv, z, alpha and beta projections this way. grid = sum(rows),
// block = 64.
struct DmmvMultiPush { unsigned K; unsigned rows[4]; unsigned types[4]; };
extern "C" __global__ void dmmv_multi4(const unsigned char* w0, const unsigned char* w1, const unsigned char* w2, const unsigned char* w3,
                                       const float* x, float* y0, float* y1, float* y2, float* y3, DmmvMultiPush pc) {
    unsigned row = blockIdx.x, s = 0;
    while (s < 4u && row >= pc.rows[s]) { row -= pc.rows[s]; ++s; }
    if (s == 4u) return;
    const unsigned char* w = s == 0u ? w0 : s == 1u ? w1 : s == 2u ? w2 : w3;
    float* y = s == 0u ? y0 : s == 1u ? y1 : s == 2u ? y2 : y3;
    const unsigned tid = threadIdx.x;
    float sum = 0.0f;
    if (pc.types[s] == 0u) {
        const unsigned bpr = pc.K >> 5;
        const unsigned char* arow = w + (size_t)row * bpr * 34u;
        for (unsigned b = tid; b < bpr; b += blockDim.x) {
            const unsigned char* blk = arow + (size_t)b * 34u;
            float d = zinc_half_to_float((unsigned short)((unsigned)blk[0] | ((unsigned)blk[1] << 8)));
            const signed char* qs = (const signed char*)(blk + 2);
            const float4* xb = (const float4*)(x + (size_t)b * 32u);
            #pragma unroll
            for (unsigned j = 0; j < 8u; j++) { float4 xx = xb[j]; sum += d * ((float)qs[j*4]*xx.x + (float)qs[j*4+1]*xx.y + (float)qs[j*4+2]*xx.z + (float)qs[j*4+3]*xx.w); }
        }
    } else {
        const uint4* w8 = (const uint4*)(w + (size_t)row * pc.K * 2u);
        const float4* x4 = (const float4*)x;
        for (unsigned k = tid; k < (pc.K >> 3); k += blockDim.x) {
            const uint4 q = w8[k];
            const float4 a = x4[2u * k];
            const float4 b = x4[2u * k + 1u];
            sum += __uint_as_float(q.x << 16) * a.x + __uint_as_float(q.x & 0xffff0000u) * a.y +
                   __uint_as_float(q.y << 16) * a.z + __uint_as_float(q.y & 0xffff0000u) * a.w +
                   __uint_as_float(q.z << 16) * b.x + __uint_as_float(q.z & 0xffff0000u) * b.y +
                   __uint_as_float(q.w << 16) * b.z + __uint_as_float(q.w & 0xffff0000u) * b.w;
        }
    }
    sum = zinc_block_reduce_sum(sum);
    if (tid == 0) y[row] = sum;
}

// From ZINC_BTOK_JB tokens on, the Q8_0 activation loop of the B-token,
// four-row matvecs below is unrolled ZINC_BTOK_JU times instead of eight.
// Fully unrolled, gfx1201 keeps all 8 x B activation float4s live and from
// B = 7 spills past 256 VGPRs (80 at B = 8). On the R9700, 7 and 4 measured
// fastest: dmmv_multi4_btok7/8 take 1.43x/1.34x less time, and below 7
// tokens a full unroll is fastest. Each (row, token) sum still takes its
// eight steps in order, so the results do not change
// (tools/validate_rocm_btok_rows.c).
#ifndef ZINC_BTOK_JB
#define ZINC_BTOK_JB 7
#endif
#ifndef ZINC_BTOK_JU
#define ZINC_BTOK_JU 4
#endif

// dmmv_multi4 over B tokens, four rows per block: each weight row is read once
// for every token, and each (row, token) keeps dmmv_multi4's thread mapping,
// additions and reduction (two wave sums, added in thread 0), so at 64
// threads the results are bit-identical to it. Every segment's row count must
// be a multiple of 4. x is token-major [B, K]; y_s is token-major [B, rows[s]].
// Qwen4 verify batches run an SSM layer's qkv, z, alpha and beta projections
// this way. grid = sum(rows) / 4, block = 64. With TR the wave sums take
// zinc_warp_sums (the same trees, bit-identical) instead of one tree each.
template<int B, bool TR = false>
__device__ __forceinline__ void dmmv_multi4_btok_impl(const unsigned char* w0, const unsigned char* w1, const unsigned char* w2,
                                                      const unsigned char* w3, const float* x, float* y0, float* y1, float* y2,
                                                      float* y3, DmmvMultiPush pc) {
    constexpr int R = 4;
    unsigned row0 = blockIdx.x * (unsigned)R, s = 0;
    while (s < 4u && row0 >= pc.rows[s]) { row0 -= pc.rows[s]; ++s; }
    if (s == 4u) return;
    const unsigned char* w = s == 0u ? w0 : s == 1u ? w1 : s == 2u ? w2 : w3;
    float* y = s == 0u ? y0 : s == 1u ? y1 : s == 2u ? y2 : y3;
    const unsigned M = pc.rows[s], tid = threadIdx.x;
    float sum[R][B];
    #pragma unroll
    for (int r = 0; r < R; r++) {
        #pragma unroll
        for (int t = 0; t < B; t++) sum[r][t] = 0.0f;
    }
    if (pc.types[s] == 0u) {
        const unsigned bpr = pc.K >> 5;
        for (unsigned bi = tid; bi < bpr; bi += 64u) {
            float d[R];
            const signed char* qs[R];
            #pragma unroll
            for (int r = 0; r < R; r++) {
                const unsigned char* blk = w + ((size_t)(row0 + (unsigned)r) * bpr + bi) * 34u;
                d[r] = zinc_half_to_float((unsigned short)((unsigned)blk[0] | ((unsigned)blk[1] << 8)));
                qs[r] = (const signed char*)(blk + 2);
            }
            constexpr int kJ = B >= ZINC_BTOK_JB ? ZINC_BTOK_JU : 8;
            #pragma unroll kJ
            for (unsigned j = 0; j < 8u; j++) {
                float4 xx[B];
                #pragma unroll
                for (int t = 0; t < B; t++) xx[t] = ((const float4*)(x + (size_t)t * pc.K + (size_t)bi * 32u))[j];
                #pragma unroll
                for (int r = 0; r < R; r++) {
                    const float q0 = (float)qs[r][j*4], q1 = (float)qs[r][j*4+1], q2 = (float)qs[r][j*4+2], q3 = (float)qs[r][j*4+3];
                    #pragma unroll
                    for (int t = 0; t < B; t++) sum[r][t] += d[r] * (q0*xx[t].x + q1*xx[t].y + q2*xx[t].z + q3*xx[t].w);
                }
            }
        }
    } else {
        for (unsigned k = tid; k < (pc.K >> 3); k += 64u) {
            uint4 q[R];
            #pragma unroll
            for (int r = 0; r < R; r++) q[r] = ((const uint4*)(w + (size_t)(row0 + (unsigned)r) * pc.K * 2u))[k];
            #pragma unroll
            for (int t = 0; t < B; t++) {
                const float4* x4 = (const float4*)(x + (size_t)t * pc.K);
                const float4 a = x4[2u * k];
                const float4 b = x4[2u * k + 1u];
                #pragma unroll
                for (int r = 0; r < R; r++)
                    sum[r][t] += __uint_as_float(q[r].x << 16) * a.x + __uint_as_float(q[r].x & 0xffff0000u) * a.y +
                                 __uint_as_float(q[r].y << 16) * a.z + __uint_as_float(q[r].y & 0xffff0000u) * a.w +
                                 __uint_as_float(q[r].z << 16) * b.x + __uint_as_float(q[r].z & 0xffff0000u) * b.y +
                                 __uint_as_float(q[r].w << 16) * b.z + __uint_as_float(q[r].w & 0xffff0000u) * b.w;
            }
        }
    }
    __shared__ float sh[2][R * B];
    const unsigned lane = tid & 31u, wid = tid >> 5;
    if constexpr (TR) {
        zinc_warp_sums_store<R * B>(&sum[0][0], sh[wid], lane);
    } else {
        #pragma unroll
        for (int r = 0; r < R; r++) {
            #pragma unroll
            for (int t = 0; t < B; t++) {
                const float v = zinc_warp_reduce_sum(sum[r][t]);
                if (lane == 0) sh[wid][r * B + t] = v;
            }
        }
    }
    __syncthreads();
    if (tid < (unsigned)(R * B)) {
        const unsigned r = tid / (unsigned)B, t = tid % (unsigned)B;
        y[(size_t)t * M + row0 + r] = sh[0][tid] + sh[1][tid];
    }
}
#define ZINC_MULTI4_BTOK(B) \
    extern "C" __global__ void __launch_bounds__(64) dmmv_multi4_btok##B(const unsigned char* w0, const unsigned char* w1, \
        const unsigned char* w2, const unsigned char* w3, const float* x, float* y0, float* y1, float* y2, float* y3, \
        DmmvMultiPush pc) { dmmv_multi4_btok_impl<B>(w0, w1, w2, w3, x, y0, y1, y2, y3, pc); }
ZINC_MULTI4_BTOK(2)
ZINC_MULTI4_BTOK(3)
ZINC_MULTI4_BTOK(4)
ZINC_MULTI4_BTOK(5)
ZINC_MULTI4_BTOK(6)
ZINC_MULTI4_BTOK(7)
ZINC_MULTI4_BTOK(8)
#undef ZINC_MULTI4_BTOK
#define ZINC_MULTI4_BTOK_TR(B) \
    extern "C" __global__ void __launch_bounds__(64) dmmv_multi4_btok##B##_tr(const unsigned char* w0, const unsigned char* w1, \
        const unsigned char* w2, const unsigned char* w3, const float* x, float* y0, float* y1, float* y2, float* y3, \
        DmmvMultiPush pc) { dmmv_multi4_btok_impl<B, true>(w0, w1, w2, w3, x, y0, y1, y2, y3, pc); }
ZINC_MULTI4_BTOK_TR(2)
ZINC_MULTI4_BTOK_TR(3)
ZINC_MULTI4_BTOK_TR(4)
ZINC_MULTI4_BTOK_TR(5)
ZINC_MULTI4_BTOK_TR(6)
ZINC_MULTI4_BTOK_TR(7)
ZINC_MULTI4_BTOK_TR(8)
#undef ZINC_MULTI4_BTOK_TR

// ---- Eight tokens: four groups of four rows over activations in LDS ---------
// At eight tokens the four-row kernels above wait on their activation loads:
// each thread reads all eight tokens' activations from cache for every Q8_0
// block. These kernels give a block four 64-thread groups of four rows (16
// rows) and stage each 64-block span of the activations in LDS once, four
// tokens at a time with coalesced loads, for all 16 rows. Each thread keeps
// its blocks, their arithmetic and order (j = 0..7 within a block), and its
// group reduces its sums by zinc_warp_sums and adds the two waves, so every
// output is bit-identical to dmmv_q8_0_btok8_r4's and dmmv_multi4_btok8's.
// The R9700 measured them faster at eight tokens only.
constexpr int kZincBtokTileTokens = 4;
// Float4 j of block b at b*8 + (j ^ ((b >> 1) & 7)): a wave reading one j,
// one block per lane, touches 16 distinct 16-byte bank groups per half wave.
__device__ __forceinline__ unsigned zinc_btok_slot(unsigned blk, unsigned j) { return blk * 8u + (j ^ ((blk >> 1) & 7u)); }
// Stage tokens t0.. (those < B) of blocks base..base+63 (those < bpr): NT threads.
template<int B, int NT>
__device__ __forceinline__ void zinc_btok_stage(float4* tile, const float* x, unsigned K, unsigned bpr, unsigned base, int t0) {
    const unsigned n = min(bpr - base, 64u) * 8u;
    #pragma unroll
    for (int tt = 0; tt < kZincBtokTileTokens; tt++) {
        if (t0 + tt < B) {
            const float4* src = (const float4*)(x + (size_t)(t0 + tt) * K) + (size_t)base * 8u;
            for (unsigned i = threadIdx.x; i < n; i += (unsigned)NT) tile[tt * 512 + zinc_btok_slot(i >> 3, i & 7u)] = src[i];
        }
    }
}
// One thread's Q8_0 block of R rows against the staged tokens, in
// dmmv_q8_0_fast's per-block order.
template<int B, int R>
__device__ __forceinline__ void zinc_btok_q8_acc(float (&sum)[R][B], const float4* tile, const float (&d)[R],
                                                 const signed char* const (&qs)[R], unsigned blk, int t0) {
    #pragma unroll
    for (unsigned j = 0; j < 8u; j++) {
        float q[R][4];
        #pragma unroll
        for (int r = 0; r < R; r++) {
            q[r][0] = (float)qs[r][j * 4]; q[r][1] = (float)qs[r][j * 4 + 1];
            q[r][2] = (float)qs[r][j * 4 + 2]; q[r][3] = (float)qs[r][j * 4 + 3];
        }
        #pragma unroll
        for (int tt = 0; tt < kZincBtokTileTokens; tt++) {
            if (t0 + tt < B) {
                const float4 xx = tile[tt * 512 + zinc_btok_slot(blk, j)];
                #pragma unroll
                for (int r = 0; r < R; r++)
                    sum[r][t0 + tt] += d[r] * (q[r][0] * xx.x + q[r][1] * xx.y + q[r][2] * xx.z + q[r][3] * xx.w);
            }
        }
    }
}

// dmmv_q8_0_btok<B>_r4's job; grid = ceil(M / 16), block = 256.
template<int B>
__device__ __forceinline__ void dmmv_q8_0_btok_r4x4_impl(const unsigned char* a, const float* x, float* y, DmmvPush pc) {
    constexpr int R = 4, G = 4;
    __shared__ float4 tile[kZincBtokTileTokens * 512];
    const unsigned g = threadIdx.x >> 6, tid = threadIdx.x & 63u;
    const unsigned row0 = (blockIdx.x * (unsigned)G + g) * (unsigned)R;
    const unsigned bpr = pc.K >> 5;
    const float* xb = x + (pc.x_offset >> 2);
    const unsigned char* arow[R];
    #pragma unroll
    for (int r = 0; r < R; r++) arow[r] = a + pc.a_offset + (size_t)min(row0 + (unsigned)r, pc.M - 1u) * bpr * 34u;
    float sum[R][B];
    #pragma unroll
    for (int r = 0; r < R; r++) {
        #pragma unroll
        for (int t = 0; t < B; t++) sum[r][t] = 0.0f;
    }
    for (unsigned base = 0; base < bpr; base += 64u) {
        const unsigned bi = base + tid;
        float d[R];
        const signed char* qs[R];
        #pragma unroll
        for (int r = 0; r < R; r++) {
            const unsigned char* blk = arow[r] + (size_t)min(bi, bpr - 1u) * 34u;
            d[r] = zinc_half_to_float((unsigned short)((unsigned)blk[0] | ((unsigned)blk[1] << 8)));
            qs[r] = (const signed char*)(blk + 2);
        }
        #pragma unroll
        for (int t0 = 0; t0 < B; t0 += kZincBtokTileTokens) {
            if (base > 0u || t0 > 0) __syncthreads();
            zinc_btok_stage<B, 64 * G>(tile, xb, pc.K, bpr, base, t0);
            __syncthreads();
            if (bi < bpr) zinc_btok_q8_acc<B, R>(sum, tile, d, qs, tid, t0);
        }
    }
    __syncthreads();
    float (*sh)[2][R * B] = (float (*)[2][R * B])tile;
    zinc_warp_sums_store<R * B>(&sum[0][0], sh[g][tid >> 5], tid & 31u);
    __syncthreads();
    if (tid < (unsigned)(R * B)) {
        const unsigned r = tid / (unsigned)B, t = tid % (unsigned)B, row = row0 + r;
        if (row < pc.M) {
            const float v = sh[g][0][tid] + sh[g][1][tid];
            const unsigned yi = (pc.y_offset >> 2) + t * pc.M + row;
            if (pc.acc_mode != 0u) y[yi] += v; else y[yi] = v;
        }
    }
}
extern "C" __global__ void __launch_bounds__(256) dmmv_q8_0_btok8_r4x4(const unsigned char* a, const float* x, float* y, DmmvPush pc) {
    dmmv_q8_0_btok_r4x4_impl<8>(a, x, y, pc);
}

// dmmv_multi4_btok<B>'s job; each group finds its own segment, and BF16
// segments read x directly, as there. grid = ceil(sum(rows) / 16), block = 256.
template<int B>
__device__ __forceinline__ void dmmv_multi4_btok_x4_impl(const unsigned char* w0, const unsigned char* w1, const unsigned char* w2,
                                                         const unsigned char* w3, const float* x, float* y0, float* y1, float* y2,
                                                         float* y3, DmmvMultiPush pc) {
    constexpr int R = 4, G = 4;
    __shared__ float4 tile[kZincBtokTileTokens * 512];
    const unsigned g = threadIdx.x >> 6, tid = threadIdx.x & 63u;
    unsigned row0 = (blockIdx.x * (unsigned)G + g) * (unsigned)R, s = 0;
    while (s < 4u && row0 >= pc.rows[s]) { row0 -= pc.rows[s]; ++s; }
    // A group past the last segment still joins the block's barriers.
    const bool live = s < 4u;
    const unsigned sv = live ? s : 0u;
    const unsigned char* w = sv == 0u ? w0 : sv == 1u ? w1 : sv == 2u ? w2 : w3;
    float* y = sv == 0u ? y0 : sv == 1u ? y1 : sv == 2u ? y2 : y3;
    const unsigned M = pc.rows[sv];
    const bool q8 = live && pc.types[sv] == 0u;
    float sum[R][B];
    #pragma unroll
    for (int r = 0; r < R; r++) {
        #pragma unroll
        for (int t = 0; t < B; t++) sum[r][t] = 0.0f;
    }
    const unsigned bpr = pc.K >> 5;
    for (unsigned base = 0; base < bpr; base += 64u) {
        const unsigned bi = base + tid;
        const bool on = q8 && bi < bpr;
        float d[R];
        const signed char* qs[R];
        #pragma unroll
        for (int r = 0; r < R; r++) {
            const unsigned char* blk = w + ((size_t)(row0 + (unsigned)r) * bpr + bi) * 34u;
            d[r] = on ? zinc_half_to_float((unsigned short)((unsigned)blk[0] | ((unsigned)blk[1] << 8))) : 0.0f;
            qs[r] = (const signed char*)(blk + 2);
        }
        #pragma unroll
        for (int t0 = 0; t0 < B; t0 += kZincBtokTileTokens) {
            if (base > 0u || t0 > 0) __syncthreads();
            zinc_btok_stage<B, 64 * G>(tile, x, pc.K, bpr, base, t0);
            __syncthreads();
            if (on) zinc_btok_q8_acc<B, R>(sum, tile, d, qs, tid, t0);
        }
    }
    if (live && !q8) {
        for (unsigned k = tid; k < (pc.K >> 3); k += 64u) {
            uint4 q[R];
            #pragma unroll
            for (int r = 0; r < R; r++) q[r] = ((const uint4*)(w + (size_t)(row0 + (unsigned)r) * pc.K * 2u))[k];
            #pragma unroll
            for (int t = 0; t < B; t++) {
                const float4* x4 = (const float4*)(x + (size_t)t * pc.K);
                const float4 a = x4[2u * k];
                const float4 b = x4[2u * k + 1u];
                #pragma unroll
                for (int r = 0; r < R; r++)
                    sum[r][t] += __uint_as_float(q[r].x << 16) * a.x + __uint_as_float(q[r].x & 0xffff0000u) * a.y +
                                 __uint_as_float(q[r].y << 16) * a.z + __uint_as_float(q[r].y & 0xffff0000u) * a.w +
                                 __uint_as_float(q[r].z << 16) * b.x + __uint_as_float(q[r].z & 0xffff0000u) * b.y +
                                 __uint_as_float(q[r].w << 16) * b.z + __uint_as_float(q[r].w & 0xffff0000u) * b.w;
            }
        }
    }
    __syncthreads();
    float (*sh)[2][R * B] = (float (*)[2][R * B])tile;
    zinc_warp_sums_store<R * B>(&sum[0][0], sh[g][tid >> 5], tid & 31u);
    __syncthreads();
    if (live && tid < (unsigned)(R * B)) {
        const unsigned r = tid / (unsigned)B, t = tid % (unsigned)B;
        y[(size_t)t * M + row0 + r] = sh[g][0][tid] + sh[g][1][tid];
    }
}
extern "C" __global__ void __launch_bounds__(256) dmmv_multi4_btok8_x4(const unsigned char* w0, const unsigned char* w1,
    const unsigned char* w2, const unsigned char* w3, const float* x, float* y0, float* y1, float* y2, float* y3, DmmvMultiPush pc) {
    dmmv_multi4_btok_x4_impl<8>(w0, w1, w2, w3, x, y0, y1, y2, y3, pc);
}

// ---- dmmv_q4k_fast_dual — fuse two same-input Q4_K matvecs into ONE launch ----
// Both weights (a0,a1) share input x and inner dim K; outputs go to y0,y1. Grid
// is M0+M1 blocks: block bx<M0 computes row bx of a0→y0, else row bx-M0 of a1→y1.
// Used for the gemma FFN gate/up pair and the attention Q/K pair (both Q4_K, same
// norm input) to remove one kernel-launch boundary per layer. Each block's work
// is bit-identical to the standalone dmmv_q4k_fast with zero offsets (no acc).
struct Dmmv2Push { unsigned M0, M1, K, pair_reduce; };
struct Dmmv3Push { unsigned M0, M1, M2, K; };
extern "C" __global__ void dmmv_q4k_fast_dual(const unsigned* a0, const unsigned* a1, const float* x, float* y0, float* y1, Dmmv2Push pc) {
    unsigned bx = blockIdx.x;
    if (bx >= pc.M0 + pc.M1) return;
    unsigned bpr = pc.K >> 8;
    const unsigned* a; float* y; unsigned row;
    if (bx < pc.M0) { a = a0; y = y0; row = bx; }
    else { a = a1; y = y1; row = bx - pc.M0; }
    unsigned a_base = row * bpr * 36u;
    const float4* xv = (const float4*)x;
    float sum = zinc_dmmv_q4k_fast_sum(a, a_base, xv, bpr);
    if (threadIdx.x == 0) y[row] = sum;
}

// True same-row pair: M0 must be >= M1. Paired rows share activation loads and
// block scheduling; the M0 tail computes only the first projection.
extern "C" __global__ void dmmv_q4k_pair(
    const unsigned* __restrict__ a0, const unsigned* __restrict__ a1,
    const float* __restrict__ x, float* __restrict__ y0,
    float* __restrict__ y1, Dmmv2Push pc)
{
    const unsigned row = blockIdx.x;
    if (row >= pc.M0) return;
    const bool paired = row < pc.M1;
    const unsigned tid = threadIdx.x, itid = tid & 15u, grp = tid >> 4;
    const unsigned il = itid >> 2, ir = itid & 3u;
    const unsigned v_im = il >> 1, v_in = il & 1u;
    const unsigned l0 = 4u * (2u * ir + v_in);
    const unsigned q_off = 32u * v_im + l0;
    const unsigned y_loc = 64u * v_im + l0;
    const unsigned shift = v_im * 16u;
    const unsigned ngrp = blockDim.x >> 4;
    const unsigned bpr = pc.K >> 8;
    const unsigned row_base = row * bpr * 36u;
    const float4* xv = (const float4*)x;
    float sum0 = 0.0f, sum1 = 0.0f;

    for (unsigned sb = grp; sb < bpr; sb += ngrp) {
        const unsigned bidx = (sb * 256u + y_loc) >> 2;
        const unsigned bidx2 = (sb * 256u + y_loc + 128u) >> 2;
        const float4 by0 = xv[bidx], by1 = xv[bidx + 8u];
        const float4 by2 = xv[bidx2], by3 = xv[bidx2 + 8u];
        const unsigned blk = row_base + sb * 36u;
        sum0 += zinc_q4k_fast_block_dot(a0, blk, q_off, shift, by0, by1, by2, by3);
        if (paired)
            sum1 += zinc_q4k_fast_block_dot(a1, blk, q_off, shift, by0, by1, by2, by3);
    }

    if (paired && pc.pair_reduce != 0u) {
        zinc_block_reduce_sum_pair(sum0, sum1);
    } else {
        sum0 = zinc_block_reduce_sum(sum0);
        if (paired) {
            __syncthreads();
            sum1 = zinc_block_reduce_sum(sum1);
        }
    }
    if (tid == 0u) {
        y0[row] = sum0;
        if (paired) y1[row] = sum1;
    }
}

#ifdef ZINC_ROCM
extern "C" __global__ void dmmv_q4k_pair_q8(
    const unsigned* __restrict__ a0, const unsigned* __restrict__ a1,
    const unsigned char* __restrict__ xq, float* __restrict__ y0,
    float* __restrict__ y1, Dmmv2Push pc)
{
    const unsigned row = blockIdx.x;
    if (row >= pc.M0) return;
    const bool paired = row < pc.M1;
    const unsigned tid = threadIdx.x, itid = tid & 15u, grp = tid >> 4;
    const unsigned il = itid >> 2, ir = itid & 3u;
    const unsigned v_im = il >> 1, v_in = il & 1u;
    const unsigned l0 = 4u * (2u * ir + v_in);
    const unsigned q_off = 32u * v_im + l0;
    const unsigned shift = v_im * 16u;
    const unsigned ngrp = blockDim.x >> 4;
    const unsigned bpr = pc.K >> 8;
    const unsigned row_base = row * bpr * 36u;
    float sum0 = 0.0f, sum1 = 0.0f;

    for (unsigned sb = grp; sb < bpr; sb += ngrp) {
        const unsigned char* h0 = xq + (size_t)(2u * sb) * 144u;
        const unsigned char* h1 = h0 + 144u;
        const unsigned g = 2u * v_im;
        const int q0 = *(const int*)(h0 + 16u + g * 32u + l0);
        const int q1 = *(const int*)(h0 + 16u + (g + 1u) * 32u + l0);
        const int q2 = *(const int*)(h1 + 16u + g * 32u + l0);
        const int q3 = *(const int*)(h1 + 16u + (g + 1u) * 32u + l0);
        const float2 ds0 = __half22float2(*(const half2*)(h0 + g * 4u));
        const float2 ds1 = __half22float2(*(const half2*)(h0 + (g + 1u) * 4u));
        const float2 ds2 = __half22float2(*(const half2*)(h1 + g * 4u));
        const float2 ds3 = __half22float2(*(const half2*)(h1 + (g + 1u) * 4u));
        const unsigned blk = row_base + sb * 36u;
        const bool min_lane = l0 == 0u;
        sum0 += zinc_q4k_q8_block_dot(a0, blk, q_off, shift, q0, q1, q2, q3, ds0, ds1, ds2, ds3, min_lane);
        if (paired)
            sum1 += zinc_q4k_q8_block_dot(a1, blk, q_off, shift, q0, q1, q2, q3, ds0, ds1, ds2, ds3, min_lane);
    }

    if (paired && pc.pair_reduce != 0u) {
        zinc_block_reduce_sum_pair(sum0, sum1);
    } else {
        sum0 = zinc_block_reduce_sum(sum0);
        if (paired) {
            __syncthreads();
            sum1 = zinc_block_reduce_sum(sum1);
        }
    }
    if (tid == 0u) {
        y0[row] = sum0;
        if (paired) y1[row] = sum1;
    }
}

// Two-token verifier twin of the same-row projection pair. Both matrices share
// each packed activation load, while each matrix's scale metadata is decoded
// once per superblock and reused for both tokens.
template <unsigned B>
__device__ __forceinline__ void zinc_dmmv_q4k_pair_q8_btok(
    const unsigned* __restrict__ a0, const unsigned* __restrict__ a1,
    const unsigned char* __restrict__ xq, float* __restrict__ y0,
    float* __restrict__ y1, Dmmv2Push pc)
{
    const unsigned row = blockIdx.x;
    if (row >= pc.M0) return;
    const bool paired = row < pc.M1;
    const unsigned tid = threadIdx.x, itid = tid & 15u, grp = tid >> 4;
    const unsigned il = itid >> 2, ir = itid & 3u;
    const unsigned v_im = il >> 1, v_in = il & 1u;
    const unsigned l0 = 4u * (2u * ir + v_in);
    const unsigned q_off = 32u * v_im + l0;
    const unsigned shift = v_im * 16u;
    const unsigned ngrp = blockDim.x >> 4;
    const unsigned bpr = pc.K >> 8;
    const unsigned row_base = row * bpr * 36u;
    float sum0[B] = {};
    float sum1[B] = {};

    for (unsigned sb = grp; sb < bpr; sb += ngrp) {
        const unsigned blk = row_base + sb * 36u;
        const unsigned q_word = 4u + (q_off >> 2);
        const unsigned a0_qs0 = a0[blk + q_word];
        const unsigned a0_qs1 = a0[blk + q_word + 16u];
        const unsigned a1_qs0 = paired ? a1[blk + q_word] : 0u;
        const unsigned a1_qs1 = paired ? a1[blk + q_word + 16u] : 0u;
        uint4 scale_meta = {};
        const bool scale_lane = (itid & 3u) == 0u;
        const unsigned* scale_matrix = (itid & 4u) != 0u ? a1 : a0;
        if (scale_lane && (paired || scale_matrix == a0))
            scale_meta = *(const uint4*)(scale_matrix + blk);
        float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        if (scale_lane)
            zinc_q4k_q8_scale_factors(scale_meta, shift, f0, f1, f2, f3, b0, b1, b2, b3);
        const unsigned a0_scale_src = (grp & 1u) * 16u + v_im * 8u;
        const float a0f0 = __shfl_sync(0xffffffffu, f0, a0_scale_src);
        const float a0f1 = __shfl_sync(0xffffffffu, f1, a0_scale_src);
        const float a0f2 = __shfl_sync(0xffffffffu, f2, a0_scale_src);
        const float a0f3 = __shfl_sync(0xffffffffu, f3, a0_scale_src);
        const float a0b0 = __shfl_sync(0xffffffffu, b0, a0_scale_src);
        const float a0b1 = __shfl_sync(0xffffffffu, b1, a0_scale_src);
        const float a0b2 = __shfl_sync(0xffffffffu, b2, a0_scale_src);
        const float a0b3 = __shfl_sync(0xffffffffu, b3, a0_scale_src);
        const unsigned a1_scale_src = a0_scale_src + 4u;
        const float a1f0 = __shfl_sync(0xffffffffu, f0, a1_scale_src);
        const float a1f1 = __shfl_sync(0xffffffffu, f1, a1_scale_src);
        const float a1f2 = __shfl_sync(0xffffffffu, f2, a1_scale_src);
        const float a1f3 = __shfl_sync(0xffffffffu, f3, a1_scale_src);
        const float a1b0 = __shfl_sync(0xffffffffu, b0, a1_scale_src);
        const float a1b1 = __shfl_sync(0xffffffffu, b1, a1_scale_src);
        const float a1b2 = __shfl_sync(0xffffffffu, b2, a1_scale_src);
        const float a1b3 = __shfl_sync(0xffffffffu, b3, a1_scale_src);
        const unsigned g = 2u * v_im;
        const bool min_lane = l0 == 0u;

        #pragma unroll
        for (unsigned tok = 0u; tok < B; ++tok) {
            const unsigned char* h0 = xq + ((size_t)(2u * sb) * B + tok) * 144u;
            const unsigned char* h1 = xq + ((size_t)(2u * sb + 1u) * B + tok) * 144u;
            const int q0 = *(const int*)(h0 + 16u + g * 32u + l0);
            const int q1 = *(const int*)(h0 + 16u + (g + 1u) * 32u + l0);
            const int q2 = *(const int*)(h1 + 16u + g * 32u + l0);
            const int q3 = *(const int*)(h1 + 16u + (g + 1u) * 32u + l0);
            const float2 ds0 = __half22float2(*(const half2*)(h0 + g * 4u));
            const float2 ds1 = __half22float2(*(const half2*)(h0 + (g + 1u) * 4u));
            const float2 ds2 = __half22float2(*(const half2*)(h1 + g * 4u));
            const float2 ds3 = __half22float2(*(const half2*)(h1 + (g + 1u) * 4u));
            sum0[tok] += zinc_q4k_q8_block_dot_scaled(a0_qs0, a0_qs1,
                q0, q1, q2, q3, ds0, ds1, ds2, ds3, min_lane,
                a0f0, a0f1, a0f2, a0f3, a0b0, a0b1, a0b2, a0b3);
            if (paired)
                sum1[tok] += zinc_q4k_q8_block_dot_scaled(a1_qs0, a1_qs1,
                    q0, q1, q2, q3, ds0, ds1, ds2, ds3, min_lane,
                    a1f0, a1f1, a1f2, a1f3, a1b0, a1b1, a1b2, a1b3);
        }
    }

    if (paired && pc.pair_reduce != 0u) {
        zinc_block_reduce_sum_many_pair<B>(sum0, sum1);
    } else {
        zinc_block_reduce_sum_many<B>(sum0);
        if (paired) {
            __syncthreads();
            zinc_block_reduce_sum_many<B>(sum1);
        }
    }
    if (tid == 0u) {
        #pragma unroll
        for (unsigned tok = 0u; tok < B; ++tok) {
            y0[(size_t)tok * pc.M0 + row] = sum0[tok];
            if (paired) y1[(size_t)tok * pc.M1 + row] = sum1[tok];
        }
    }
}

// v2 work split of the projection pair (see zinc_dmmv_q4k_q8_btok_v2): one
// wave per row, a1 only for rows below M1, next super-block prefetched.
template <unsigned B>
__device__ __forceinline__ void zinc_dmmv_q4k_pair_q8_btok_v2(
    const unsigned char* __restrict__ a0, const unsigned char* __restrict__ a1,
    const unsigned char* __restrict__ xq, float* __restrict__ y0,
    float* __restrict__ y1, Dmmv2Push pc)
{
    const unsigned row = blockIdx.x;
    if (row >= pc.M0) return;
    const bool paired = row < pc.M1;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned sbl = lane >> 3, i = (lane >> 1) & 3u, h = lane & 1u;
    const unsigned g = 2u * (i & 1u);
    const unsigned bpr = pc.K >> 8;
    const unsigned w_off = 16u + 32u * i + 16u * h;
    const unsigned char* r0 = a0 + (size_t)row * bpr * 144u;
    const unsigned char* r1 = a1 + (size_t)row * bpr * 144u;
    float sum0[B] = {};
    float sum1[B] = {};

    uint4 m0 = {}, m1 = {}, w0 = {}, w1 = {};
    if (sbl < bpr) {
        m0 = *(const uint4*)(r0 + (size_t)sbl * 144u);
        w0 = *(const uint4*)(r0 + (size_t)sbl * 144u + w_off);
        if (paired) {
            m1 = *(const uint4*)(r1 + (size_t)sbl * 144u);
            w1 = *(const uint4*)(r1 + (size_t)sbl * 144u + w_off);
        }
    }
    for (unsigned sb = sbl; sb < bpr; sb += 4u) {
        uint4 m0_n = {}, m1_n = {}, w0_n = {}, w1_n = {};
        if (sb + 4u < bpr) {
            const size_t nb = (size_t)(sb + 4u) * 144u;
            m0_n = *(const uint4*)(r0 + nb);
            w0_n = *(const uint4*)(r0 + nb + w_off);
            if (paired) {
                m1_n = *(const uint4*)(r1 + nb);
                w1_n = *(const uint4*)(r1 + nb + w_off);
            }
        }
        const ZincQ4kLaneScales s0 = zinc_q4k_lane_scales(m0, i);
        const ZincQ4kLaneScales s1 = zinc_q4k_lane_scales(m1, i);
        #pragma unroll
        for (unsigned tok = 0u; tok < B; ++tok) {
            const ZincQ8LaneAct x = zinc_q8_lane_act(xq + ((size_t)(2u * sb + (i >> 1)) * B + tok) * 144u, g, h);
            sum0[tok] += zinc_q4k_lane_dot(w0, s0, x, h == 0u);
            if (paired) sum1[tok] += zinc_q4k_lane_dot(w1, s1, x, h == 0u);
        }
        m0 = m0_n; m1 = m1_n; w0 = w0_n; w1 = w1_n;
    }

    #pragma unroll
    for (unsigned tok = 0u; tok < B; ++tok) {
        sum0[tok] = zinc_warp_reduce_sum(sum0[tok]);
        sum1[tok] = zinc_warp_reduce_sum(sum1[tok]);
    }
    if (lane == 0u) {
        #pragma unroll
        for (unsigned tok = 0u; tok < B; ++tok) {
            y0[(size_t)tok * pc.M0 + row] = sum0[tok];
            if (paired) y1[(size_t)tok * pc.M1 + row] = sum1[tok];
        }
    }
}

extern "C" __global__ void dmmv_q4k_pair_q8_btok1_v2(const unsigned char* a0, const unsigned char* a1, const unsigned char* xq, float* y0, float* y1, Dmmv2Push pc) { zinc_dmmv_q4k_pair_q8_btok_v2<1u>(a0, a1, xq, y0, y1, pc); }
extern "C" __global__ void dmmv_q4k_pair_q8_btok2_v2(const unsigned char* a0, const unsigned char* a1, const unsigned char* xq, float* y0, float* y1, Dmmv2Push pc) { zinc_dmmv_q4k_pair_q8_btok_v2<2u>(a0, a1, xq, y0, y1, pc); }
extern "C" __global__ void dmmv_q4k_pair_q8_btok3_v2(const unsigned char* a0, const unsigned char* a1, const unsigned char* xq, float* y0, float* y1, Dmmv2Push pc) { zinc_dmmv_q4k_pair_q8_btok_v2<3u>(a0, a1, xq, y0, y1, pc); }
extern "C" __global__ void dmmv_q4k_pair_q8_btok4_v2(const unsigned char* a0, const unsigned char* a1, const unsigned char* xq, float* y0, float* y1, Dmmv2Push pc) { zinc_dmmv_q4k_pair_q8_btok_v2<4u>(a0, a1, xq, y0, y1, pc); }

extern "C" __global__ void dmmv_q4k_pair_q8_btok2(
    const unsigned* a0, const unsigned* a1, const unsigned char* xq,
    float* y0, float* y1, Dmmv2Push pc) {
    zinc_dmmv_q4k_pair_q8_btok<2u>(a0, a1, xq, y0, y1, pc);
}
extern "C" __global__ void dmmv_q4k_pair_q8_btok3(
    const unsigned* a0, const unsigned* a1, const unsigned char* xq,
    float* y0, float* y1, Dmmv2Push pc) {
    zinc_dmmv_q4k_pair_q8_btok<3u>(a0, a1, xq, y0, y1, pc);
}
extern "C" __global__ void dmmv_q4k_pair_q8_btok4(
    const unsigned* a0, const unsigned* a1, const unsigned char* xq,
    float* y0, float* y1, Dmmv2Push pc) {
    zinc_dmmv_q4k_pair_q8_btok<4u>(a0, a1, xq, y0, y1, pc);
}
#else
extern "C" __global__ void dmmv_q4k_pair_q8() {}
extern "C" __global__ void dmmv_q4k_pair_q8_btok2() {}
extern "C" __global__ void dmmv_q4k_pair_q8_btok3() {}
extern "C" __global__ void dmmv_q4k_pair_q8_btok4() {}
#endif

// ---- dmmv_q6k_fast (perf research) — port of tuned Vulkan dmmv_q6k -----------
extern "C" __global__ void dmmv_q6k_fast(const unsigned char* a, const float* x, float* y, DmmvPush pc) {
    unsigned row = blockIdx.x;
    unsigned tok = blockIdx.y;
    if (row >= pc.M) return;
    unsigned bpr = pc.K >> 8;
    const unsigned char* arow = a + pc.a_offset + (size_t)row * bpr * 210u;
    const float4* xv = (const float4*)(x + (pc.x_offset >> 2) + (size_t)tok * pc.K);
    unsigned tid = threadIdx.x, itid = tid & 15u, ix = tid >> 4;
    unsigned half_id = itid >> 3, local_id = itid & 7u, e_start = local_id * 4u, is = e_start >> 4;
    unsigned xvib = (half_id * 128u + e_start) >> 2, ngrp = blockDim.x >> 4;
    float sum = 0.0f;
    for (unsigned b = ix; b < bpr; b += ngrp) {
        const unsigned char* bb = arow + (size_t)b * 210u;
        float d = zinc_half_to_float((unsigned short)((unsigned)bb[208] | ((unsigned)bb[209] << 8)));
        const unsigned char* ql = bb + half_id * 64u;
        const unsigned char* qh = bb + 128u + half_id * 32u;
        const signed char* sc = (const signed char*)(bb + 192u + half_id * 8u);
        float ds0 = d * (float)sc[is], ds2 = d * (float)sc[is + 2], ds4 = d * (float)sc[is + 4], ds6 = d * (float)sc[is + 6];
        unsigned xb = (b * 256u) / 4u + xvib;
        float4 bx0 = xv[xb], bx32 = xv[xb + 8u], bx64 = xv[xb + 16u], bx96 = xv[xb + 24u];
        #pragma unroll
        for (unsigned li = 0; li < 4u; li++) {
            unsigned l = e_start + li, qllo = ql[l], qlhi = ql[l + 32u], qhv = qh[l];
            float q1 = (float)((qllo & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32.0f;
            float q2 = (float)((qlhi & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32.0f;
            float q3 = (float)((qllo >> 4) | (((qhv >> 4) & 3u) << 4)) - 32.0f;
            float q4 = (float)((qlhi >> 4) | (((qhv >> 6) & 3u) << 4)) - 32.0f;
            sum += ds0*q1*(&bx0.x)[li] + ds2*q2*(&bx32.x)[li] + ds4*q3*(&bx64.x)[li] + ds6*q4*(&bx96.x)[li];
        }
    }
    sum = zinc_block_reduce_sum(sum);
    if (tid == 0) { unsigned yi = (pc.y_offset >> 2) + (size_t)tok * pc.M + row; if (pc.acc_mode != 0u) y[yi] += sum; else y[yi] = sum; }
}

// Packed Q6_K x Q8_1 decode matvec. Each 16-thread group keeps the proven
// superblock/row mapping from dmmv_q6k_fast, but consumes four packed activation
// words and issues four int8 dot products instead of sixteen scalar float FMAs.
#ifdef ZINC_ROCM
__device__ __forceinline__ unsigned zinc_q6_decode_signed4(unsigned q) {
    q ^= 0x20202020u;
    const unsigned sign = q & 0x20202020u;
    return q | (sign << 1) | (sign << 2);
}

extern "C" __global__ void dmmv_q6k_q8_fast(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ xq,
    float* __restrict__ y, DmmvPush pc)
{
    const unsigned row = blockIdx.x;
    if (row >= pc.M) return;
    const unsigned bpr = pc.K >> 8;
    const unsigned char* arow = a + pc.a_offset + (size_t)row * bpr * 210u;
    const unsigned tid = threadIdx.x, itid = tid & 15u, grp = tid >> 4;
    const unsigned half_id = itid >> 3;
    const unsigned local_id = itid & 7u;
    const unsigned e_start = local_id * 4u;
    const unsigned is = e_start >> 4;
    const unsigned ngrp = blockDim.x >> 4;
    float sum = 0.0f;

    for (unsigned sb = grp; sb < bpr; sb += ngrp) {
        const unsigned char* bb = arow + (size_t)sb * 210u;
        const float d = zinc_half_to_float((unsigned short)((unsigned)bb[208] | ((unsigned)bb[209] << 8)));
#ifdef ZINC_INTEL
        const unsigned ql0 = zinc_intel_load_u32_a2(bb + half_id * 64u + e_start);
        const unsigned ql1 = zinc_intel_load_u32_a2(bb + half_id * 64u + 32u + e_start);
        const unsigned qh = zinc_intel_load_u32_a2(bb + 128u + half_id * 32u + e_start);
#else
        const unsigned ql0 = *(const unsigned*)(bb + half_id * 64u + e_start);
        const unsigned ql1 = *(const unsigned*)(bb + half_id * 64u + 32u + e_start);
        const unsigned qh = *(const unsigned*)(bb + 128u + half_id * 32u + e_start);
#endif
        const int v0 = (int)zinc_q6_decode_signed4((ql0 & 0x0f0f0f0fu) | ((qh << 4) & 0x30303030u));
        const int v1 = (int)zinc_q6_decode_signed4((ql1 & 0x0f0f0f0fu) | ((qh << 2) & 0x30303030u));
        const int v2 = (int)zinc_q6_decode_signed4(((ql0 >> 4) & 0x0f0f0f0fu) | (qh & 0x30303030u));
        const int v3 = (int)zinc_q6_decode_signed4(((ql1 >> 4) & 0x0f0f0f0fu) | ((qh >> 2) & 0x30303030u));
        const signed char* sc = (const signed char*)(bb + 192u + half_id * 8u);

        const unsigned char* xh = xq + (size_t)(2u * sb + half_id) * 144u;
        const int q0 = *(const int*)(xh + 16u + 0u * 32u + e_start);
        const int q1 = *(const int*)(xh + 16u + 1u * 32u + e_start);
        const int q2 = *(const int*)(xh + 16u + 2u * 32u + e_start);
        const int q3 = *(const int*)(xh + 16u + 3u * 32u + e_start);
        const float d0 = __half2float(*(const half*)(xh + 0u * 4u));
        const float d1 = __half2float(*(const half*)(xh + 1u * 4u));
        const float d2 = __half2float(*(const half*)(xh + 2u * 4u));
        const float d3 = __half2float(*(const half*)(xh + 3u * 4u));

        sum += d * (float)sc[is] * d0 * (float)__dp4a(v0, q0, 0);
        sum += d * (float)sc[is + 2u] * d1 * (float)__dp4a(v1, q1, 0);
        sum += d * (float)sc[is + 4u] * d2 * (float)__dp4a(v2, q2, 0);
        sum += d * (float)sc[is + 6u] * d3 * (float)__dp4a(v3, q3, 0);
    }

    // The dense FFN down projection is dispatched as one native wave. Avoid
    // the generic block reducer's shared-memory rendezvous and second shuffle
    // tree in that case; the larger LM-head dispatch still takes the old path.
    sum = blockDim.x == 32u ? zinc_warp_reduce_sum(sum) : zinc_block_reduce_sum(sum);
    if (tid == 0u) {
        const unsigned yi = pc.y_offset >> 2;
        if (pc.acc_mode != 0u) y[yi + row] += sum;
        else y[yi + row] = sum;
    }
}

template <unsigned B>
__device__ __forceinline__ void zinc_dmmv_q6k_q8_btok(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ xq,
    float* __restrict__ y, DmmvPush pc)
{
    const unsigned row = blockIdx.x;
    if (row >= pc.M) return;
    const unsigned bpr = pc.K >> 8;
    const unsigned char* arow = a + pc.a_offset + (size_t)row * bpr * 210u;
    const unsigned tid = threadIdx.x, itid = tid & 15u, grp = tid >> 4;
    const unsigned half_id = itid >> 3;
    const unsigned local_id = itid & 7u;
    const unsigned e_start = local_id * 4u;
    const unsigned is = e_start >> 4;
    const unsigned ngrp = blockDim.x >> 4;
    float sum[B] = {};

    for (unsigned sb = grp; sb < bpr; sb += ngrp) {
        const unsigned char* bb = arow + (size_t)sb * 210u;
        const float d = zinc_half_to_float((unsigned short)((unsigned)bb[208] | ((unsigned)bb[209] << 8)));
#ifdef ZINC_INTEL
        const unsigned ql0 = zinc_intel_load_u32_a2(bb + half_id * 64u + e_start);
        const unsigned ql1 = zinc_intel_load_u32_a2(bb + half_id * 64u + 32u + e_start);
        const unsigned qh = zinc_intel_load_u32_a2(bb + 128u + half_id * 32u + e_start);
#else
        const unsigned ql0 = *(const unsigned*)(bb + half_id * 64u + e_start);
        const unsigned ql1 = *(const unsigned*)(bb + half_id * 64u + 32u + e_start);
        const unsigned qh = *(const unsigned*)(bb + 128u + half_id * 32u + e_start);
#endif
        const int v0 = (int)zinc_q6_decode_signed4((ql0 & 0x0f0f0f0fu) | ((qh << 4) & 0x30303030u));
        const int v1 = (int)zinc_q6_decode_signed4((ql1 & 0x0f0f0f0fu) | ((qh << 2) & 0x30303030u));
        const int v2 = (int)zinc_q6_decode_signed4(((ql0 >> 4) & 0x0f0f0f0fu) | (qh & 0x30303030u));
        const int v3 = (int)zinc_q6_decode_signed4(((ql1 >> 4) & 0x0f0f0f0fu) | ((qh >> 2) & 0x30303030u));
        const signed char* sc = (const signed char*)(bb + 192u + half_id * 8u);

        #pragma unroll
        for (unsigned tok = 0u; tok < B; ++tok) {
            const unsigned char* xh = xq + ((size_t)(2u * sb + half_id) * B + tok) * 144u;
            const int q0 = *(const int*)(xh + 16u + 0u * 32u + e_start);
            const int q1 = *(const int*)(xh + 16u + 1u * 32u + e_start);
            const int q2 = *(const int*)(xh + 16u + 2u * 32u + e_start);
            const int q3 = *(const int*)(xh + 16u + 3u * 32u + e_start);
            const float d0 = __half2float(*(const half*)(xh + 0u * 4u));
            const float d1 = __half2float(*(const half*)(xh + 1u * 4u));
            const float d2 = __half2float(*(const half*)(xh + 2u * 4u));
            const float d3 = __half2float(*(const half*)(xh + 3u * 4u));
            sum[tok] += d * (float)sc[is] * d0 * (float)__dp4a(v0, q0, 0);
            sum[tok] += d * (float)sc[is + 2u] * d1 * (float)__dp4a(v1, q1, 0);
            sum[tok] += d * (float)sc[is + 4u] * d2 * (float)__dp4a(v2, q2, 0);
            sum[tok] += d * (float)sc[is + 6u] * d3 * (float)__dp4a(v3, q3, 0);
        }
    }

    if (blockDim.x == 32u) {
        #pragma unroll
        for (unsigned tok = 0u; tok < B; ++tok) sum[tok] = zinc_warp_reduce_sum(sum[tok]);
    } else {
        zinc_block_reduce_sum_many<B>(sum);
    }
    if (tid == 0u) {
        #pragma unroll
        for (unsigned tok = 0u; tok < B; ++tok) {
            const unsigned yi = (pc.y_offset >> 2) + tok * pc.M + row;
            if (pc.acc_mode != 0u) y[yi] += sum[tok];
            else y[yi] = sum[tok];
        }
    }
}

extern "C" __global__ void dmmv_q6k_q8_btok2(
    const unsigned char* a, const unsigned char* xq, float* y, DmmvPush pc) {
    zinc_dmmv_q6k_q8_btok<2u>(a, xq, y, pc);
}
extern "C" __global__ void dmmv_q6k_q8_btok3(
    const unsigned char* a, const unsigned char* xq, float* y, DmmvPush pc) {
    zinc_dmmv_q6k_q8_btok<3u>(a, xq, y, pc);
}
extern "C" __global__ void dmmv_q6k_q8_btok4(
    const unsigned char* a, const unsigned char* xq, float* y, DmmvPush pc) {
    zinc_dmmv_q6k_q8_btok<4u>(a, xq, y, pc);
}
#else
extern "C" __global__ void dmmv_q6k_q8_fast() {}
extern "C" __global__ void dmmv_q6k_q8_btok2() {}
extern "C" __global__ void dmmv_q6k_q8_btok3() {}
extern "C" __global__ void dmmv_q6k_q8_btok4() {}
#endif

// ---- dmmv_q5k_fast (perf research) — q4k_fast + Q5_K qh high-bit promote -----
extern "C" __global__ void dmmv_q5k_fast(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) {
    unsigned row = blockIdx.x; if (row >= pc.M) return;
    unsigned tok = blockIdx.y;
    unsigned bpr = pc.K >> 8;
    unsigned a_base = (pc.a_offset >> 2) + row * bpr * 44u;       // 176 bytes/block
    const float4* xv = (const float4*)(x + (pc.x_offset >> 2) + (size_t)tok * pc.K);
    unsigned tid = threadIdx.x, itid = tid & 15u, grp = tid >> 4;
    unsigned il = itid >> 2, ir = itid & 3u, v_im = il >> 1, v_in = il & 1u;
    unsigned l0 = 4u * (2u * ir + v_in);
    unsigned q_off = 32u * v_im + l0, y_loc = 64u * v_im + l0, shift = v_im * 16u, ngrp = blockDim.x >> 4;
    unsigned sba = 2u*v_im, sbb = 2u*v_im+1u, sbc = 2u*v_im+4u, sbd = 2u*v_im+5u;
    float sum = 0.0f;
    for (unsigned i = grp; i < bpr; i += ngrp) {
        unsigned blk = a_base + i * 44u, dd = a_u32[blk];
        float d = zinc_half_to_float((unsigned short)(dd & 0xFFFF)), dm = zinc_half_to_float((unsigned short)(dd >> 16));
        unsigned sc0 = a_u32[blk+1u], sc1 = a_u32[blk+2u], sc2 = a_u32[blk+3u];
        unsigned qh = a_u32[blk + 4u + (l0 >> 2)];
        unsigned qs0 = a_u32[blk + 12u + (q_off >> 2)], qs1 = a_u32[blk + 12u + (q_off >> 2) + 16u];
        unsigned bidx = (i*256u + y_loc) >> 2, bidx2 = (i*256u + y_loc + 128u) >> 2;
        float4 by0=xv[bidx], by1=xv[bidx+8u], by2=xv[bidx2], by3=xv[bidx2+8u];
        unsigned s0=sc0>>shift, s1=sc1>>shift, s2=sc2>>shift;
        float f0=d*(float)(s0&0x3Fu), b0=dm*(float)(s1&0x3Fu);
        float f1=d*(float)((s0>>8)&0x3Fu), b1=dm*(float)((s1>>8)&0x3Fu);
        float f2=d*(float)((s2&0xFu)|((s0&0xC0u)>>2)), b2=dm*(float)(((s2&0xF0u)>>4)|((s1&0xC0u)>>2));
        float f3=d*(float)(((s2>>8)&0xFu)|(((s0>>8)&0xC0u)>>2)), b3=dm*(float)((((s2>>8)&0xF0u)>>4)|(((s1>>8)&0xC0u)>>2));
        #define Q5(q,sh,sb,j) ((float)(((q)>>(sh))&0xFu) + 16.0f*(float)(((qh)>>((sb)+(j)*8u))&1u))
        sum += (f0*Q5(qs0,0,sba,0)-b0)*by0.x + (f0*Q5(qs0,8,sba,1)-b0)*by0.y + (f0*Q5(qs0,16,sba,2)-b0)*by0.z + (f0*Q5(qs0,24,sba,3)-b0)*by0.w;
        sum += (f1*Q5(qs0,4,sbb,0)-b1)*by1.x + (f1*Q5(qs0,12,sbb,1)-b1)*by1.y + (f1*Q5(qs0,20,sbb,2)-b1)*by1.z + (f1*Q5(qs0,28,sbb,3)-b1)*by1.w;
        sum += (f2*Q5(qs1,0,sbc,0)-b2)*by2.x + (f2*Q5(qs1,8,sbc,1)-b2)*by2.y + (f2*Q5(qs1,16,sbc,2)-b2)*by2.z + (f2*Q5(qs1,24,sbc,3)-b2)*by2.w;
        sum += (f3*Q5(qs1,4,sbd,0)-b3)*by3.x + (f3*Q5(qs1,12,sbd,1)-b3)*by3.y + (f3*Q5(qs1,20,sbd,2)-b3)*by3.z + (f3*Q5(qs1,28,sbd,3)-b3)*by3.w;
        #undef Q5
    }
    sum = zinc_block_reduce_sum(sum);
    if (tid == 0) { unsigned yi = (pc.y_offset >> 2) + (size_t)tok * pc.M + row; if (pc.acc_mode != 0u) y[yi] += sum; else y[yi] = sum; }
}
// ---- batched MoE expert matvecs ---------------------------------------------
// One launch over ALL n_used experts: block `g` handles (expert e=g/M, row=g%M).
// The chosen expert id is read GPU-side from `expert_ids` (router_out_buf), so
// there is NO host readback — the whole MoE block runs async and the GPU stays
// busy enough to leave its idle clock. Per-expert weight slice = id*slice; x is
// shared across experts for gate/up (x_stride=0) or per-expert for down
// (x_stride=K, i.e. swiglu[e*K..]). Output is slot-major: y[e*M + row].
struct ExpertsPush { unsigned M, K, slice, x_stride, n_used, base, fuse_activation; };

extern "C" __global__ void dmmv_q4k_experts(const unsigned* a_u32, const float* x, float* y, const unsigned* expert_ids, ExpertsPush pc) {
    unsigned g = blockIdx.x;
    unsigned e = g / pc.M;
    if (e >= pc.n_used) return;
    unsigned row = g - e * pc.M;
    unsigned bpr = pc.K >> 8;
    unsigned a_base = ((expert_ids[e] * pc.slice + pc.base) >> 2) + row * bpr * 36u;
    const float4* xv = (const float4*)(x + (size_t)e * pc.x_stride);
    unsigned tid = threadIdx.x, itid = tid & 15u, grp = tid >> 4;
    unsigned il = itid >> 2, ir = itid & 3u, v_im = il >> 1, v_in = il & 1u;
    unsigned l0 = 4u * (2u * ir + v_in);
    unsigned q_off = 32u * v_im + l0, y_loc = 64u * v_im + l0, shift = v_im * 16u;
    unsigned ngrp = blockDim.x >> 4;
    float sum = 0.0f;
    for (unsigned i = grp; i < bpr; i += ngrp) {
        unsigned blk = a_base + i * 36u;
        unsigned dd = a_u32[blk];
        float d = zinc_half_to_float((unsigned short)(dd & 0xFFFF));
        float dm = zinc_half_to_float((unsigned short)(dd >> 16));
        unsigned sc0 = a_u32[blk + 1u], sc1 = a_u32[blk + 2u], sc2 = a_u32[blk + 3u];
        unsigned qs0 = a_u32[blk + 4u + (q_off >> 2)], qs1 = a_u32[blk + 4u + (q_off >> 2) + 16u];
        unsigned bidx = (i * 256u + y_loc) >> 2, bidx2 = (i * 256u + y_loc + 128u) >> 2;
        float4 by0 = xv[bidx], by1 = xv[bidx + 8u], by2 = xv[bidx2], by3 = xv[bidx2 + 8u];
        unsigned s0 = sc0 >> shift, s1 = sc1 >> shift, s2 = sc2 >> shift;
        float f0 = d * (float)(s0 & 0x3Fu), b0 = dm * (float)(s1 & 0x3Fu);
        float f1 = d * (float)((s0 >> 8) & 0x3Fu), b1 = dm * (float)((s1 >> 8) & 0x3Fu);
        float f2 = d * (float)((s2 & 0xFu) | ((s0 & 0xC0u) >> 2)), b2 = dm * (float)(((s2 & 0xF0u) >> 4) | ((s1 & 0xC0u) >> 2));
        float f3 = d * (float)(((s2 >> 8) & 0xFu) | (((s0 >> 8) & 0xC0u) >> 2)), b3 = dm * (float)((((s2 >> 8) & 0xF0u) >> 4) | (((s1 >> 8) & 0xC0u) >> 2));
        sum += (f0*(float)(qs0&0xFu)-b0)*by0.x + (f0*(float)((qs0>>8)&0xFu)-b0)*by0.y + (f0*(float)((qs0>>16)&0xFu)-b0)*by0.z + (f0*(float)((qs0>>24)&0xFu)-b0)*by0.w;
        sum += (f1*(float)((qs0>>4)&0xFu)-b1)*by1.x + (f1*(float)((qs0>>12)&0xFu)-b1)*by1.y + (f1*(float)((qs0>>20)&0xFu)-b1)*by1.z + (f1*(float)((qs0>>28)&0xFu)-b1)*by1.w;
        sum += (f2*(float)(qs1&0xFu)-b2)*by2.x + (f2*(float)((qs1>>8)&0xFu)-b2)*by2.y + (f2*(float)((qs1>>16)&0xFu)-b2)*by2.z + (f2*(float)((qs1>>24)&0xFu)-b2)*by2.w;
        sum += (f3*(float)((qs1>>4)&0xFu)-b3)*by3.x + (f3*(float)((qs1>>12)&0xFu)-b3)*by3.y + (f3*(float)((qs1>>20)&0xFu)-b3)*by3.z + (f3*(float)((qs1>>28)&0xFu)-b3)*by3.w;
    }
    sum = zinc_block_reduce_sum(sum);
    if (tid == 0) y[(size_t)e * pc.M + row] = sum;
}

// ---- dmmv_q4k_experts_dual — fuse the routed gate + up matvecs (gemma MoE) ----
// The fused gate_up expert tensor stores gate (rows base 0) and up (rows base
// pc.base = gu_half) contiguously per expert; both are Q4_K and share the SAME
// input x (the pre-ffn norm, x_stride=0). This kernel computes BOTH for each
// (expert e, row) in ONE launch, reading x ONCE per superblock iteration (shared
// between the gate and up accumulators) instead of once per separate launch.
// Removes one kernel launch per MoE layer with no per-token overhead (vs the
// reverted C4 graph, whose per-token re-instantiate cost cancelled the bubble it
// removed). Each accumulator's dequant arithmetic is byte-for-byte that of
// dmmv_q4k_experts → bit-identical to the two-launch path. Output slot-major:
// y_gate[e*M+row], y_up[e*M+row].
extern "C" __global__ void dmmv_q4k_experts_dual(const unsigned* a_u32, const float* x, float* y_gate, float* y_up, const unsigned* expert_ids, ExpertsPush pc) {
    unsigned g = blockIdx.x;
    unsigned e = g / pc.M;
    if (e >= pc.n_used) return;
    unsigned row = g - e * pc.M;
    unsigned bpr = pc.K >> 8;
    unsigned base_e = (expert_ids[e] * pc.slice) >> 2;
    unsigned a_gate = base_e + row * bpr * 36u;
    unsigned a_up = base_e + (pc.base >> 2) + row * bpr * 36u;
    const float4* xv = (const float4*)(x + (size_t)e * pc.x_stride);
    unsigned tid = threadIdx.x, itid = tid & 15u, grp = tid >> 4;
    unsigned il = itid >> 2, ir = itid & 3u, v_im = il >> 1, v_in = il & 1u;
    unsigned l0 = 4u * (2u * ir + v_in);
    unsigned q_off = 32u * v_im + l0, y_loc = 64u * v_im + l0, shift = v_im * 16u;
    unsigned ngrp = blockDim.x >> 4;
    float sg = 0.0f, su = 0.0f;
    for (unsigned i = grp; i < bpr; i += ngrp) {
        unsigned bidx = (i * 256u + y_loc) >> 2, bidx2 = (i * 256u + y_loc + 128u) >> 2;
        float4 by0 = xv[bidx], by1 = xv[bidx + 8u], by2 = xv[bidx2], by3 = xv[bidx2 + 8u];
        // gate accumulator (weights at a_gate)
        {
            unsigned blk = a_gate + i * 36u;
            unsigned dd = a_u32[blk];
            float d = zinc_half_to_float((unsigned short)(dd & 0xFFFF));
            float dm = zinc_half_to_float((unsigned short)(dd >> 16));
            unsigned sc0 = a_u32[blk + 1u], sc1 = a_u32[blk + 2u], sc2 = a_u32[blk + 3u];
            unsigned qs0 = a_u32[blk + 4u + (q_off >> 2)], qs1 = a_u32[blk + 4u + (q_off >> 2) + 16u];
            unsigned s0 = sc0 >> shift, s1 = sc1 >> shift, s2 = sc2 >> shift;
            float f0 = d * (float)(s0 & 0x3Fu), b0 = dm * (float)(s1 & 0x3Fu);
            float f1 = d * (float)((s0 >> 8) & 0x3Fu), b1 = dm * (float)((s1 >> 8) & 0x3Fu);
            float f2 = d * (float)((s2 & 0xFu) | ((s0 & 0xC0u) >> 2)), b2 = dm * (float)(((s2 & 0xF0u) >> 4) | ((s1 & 0xC0u) >> 2));
            float f3 = d * (float)(((s2 >> 8) & 0xFu) | (((s0 >> 8) & 0xC0u) >> 2)), b3 = dm * (float)((((s2 >> 8) & 0xF0u) >> 4) | (((s1 >> 8) & 0xC0u) >> 2));
            sg += (f0*(float)(qs0&0xFu)-b0)*by0.x + (f0*(float)((qs0>>8)&0xFu)-b0)*by0.y + (f0*(float)((qs0>>16)&0xFu)-b0)*by0.z + (f0*(float)((qs0>>24)&0xFu)-b0)*by0.w;
            sg += (f1*(float)((qs0>>4)&0xFu)-b1)*by1.x + (f1*(float)((qs0>>12)&0xFu)-b1)*by1.y + (f1*(float)((qs0>>20)&0xFu)-b1)*by1.z + (f1*(float)((qs0>>28)&0xFu)-b1)*by1.w;
            sg += (f2*(float)(qs1&0xFu)-b2)*by2.x + (f2*(float)((qs1>>8)&0xFu)-b2)*by2.y + (f2*(float)((qs1>>16)&0xFu)-b2)*by2.z + (f2*(float)((qs1>>24)&0xFu)-b2)*by2.w;
            sg += (f3*(float)((qs1>>4)&0xFu)-b3)*by3.x + (f3*(float)((qs1>>12)&0xFu)-b3)*by3.y + (f3*(float)((qs1>>20)&0xFu)-b3)*by3.z + (f3*(float)((qs1>>28)&0xFu)-b3)*by3.w;
        }
        // up accumulator (weights at a_up)
        {
            unsigned blk = a_up + i * 36u;
            unsigned dd = a_u32[blk];
            float d = zinc_half_to_float((unsigned short)(dd & 0xFFFF));
            float dm = zinc_half_to_float((unsigned short)(dd >> 16));
            unsigned sc0 = a_u32[blk + 1u], sc1 = a_u32[blk + 2u], sc2 = a_u32[blk + 3u];
            unsigned qs0 = a_u32[blk + 4u + (q_off >> 2)], qs1 = a_u32[blk + 4u + (q_off >> 2) + 16u];
            unsigned s0 = sc0 >> shift, s1 = sc1 >> shift, s2 = sc2 >> shift;
            float f0 = d * (float)(s0 & 0x3Fu), b0 = dm * (float)(s1 & 0x3Fu);
            float f1 = d * (float)((s0 >> 8) & 0x3Fu), b1 = dm * (float)((s1 >> 8) & 0x3Fu);
            float f2 = d * (float)((s2 & 0xFu) | ((s0 & 0xC0u) >> 2)), b2 = dm * (float)(((s2 & 0xF0u) >> 4) | ((s1 & 0xC0u) >> 2));
            float f3 = d * (float)(((s2 >> 8) & 0xFu) | (((s0 >> 8) & 0xC0u) >> 2)), b3 = dm * (float)((((s2 >> 8) & 0xF0u) >> 4) | (((s1 >> 8) & 0xC0u) >> 2));
            su += (f0*(float)(qs0&0xFu)-b0)*by0.x + (f0*(float)((qs0>>8)&0xFu)-b0)*by0.y + (f0*(float)((qs0>>16)&0xFu)-b0)*by0.z + (f0*(float)((qs0>>24)&0xFu)-b0)*by0.w;
            su += (f1*(float)((qs0>>4)&0xFu)-b1)*by1.x + (f1*(float)((qs0>>12)&0xFu)-b1)*by1.y + (f1*(float)((qs0>>20)&0xFu)-b1)*by1.z + (f1*(float)((qs0>>28)&0xFu)-b1)*by1.w;
            su += (f2*(float)(qs1&0xFu)-b2)*by2.x + (f2*(float)((qs1>>8)&0xFu)-b2)*by2.y + (f2*(float)((qs1>>16)&0xFu)-b2)*by2.z + (f2*(float)((qs1>>24)&0xFu)-b2)*by2.w;
            su += (f3*(float)((qs1>>4)&0xFu)-b3)*by3.x + (f3*(float)((qs1>>12)&0xFu)-b3)*by3.y + (f3*(float)((qs1>>20)&0xFu)-b3)*by3.z + (f3*(float)((qs1>>28)&0xFu)-b3)*by3.w;
        }
    }
    sg = zinc_block_reduce_sum(sg);
    __syncthreads(); // sh[] reuse between the two reductions
    su = zinc_block_reduce_sum(su);
    if (tid == 0) {
        const unsigned o = (size_t)e * pc.M + row;
        if (pc.fuse_activation != 0u) {
            const float k = 0.7978845608028654f;
            const float gelu = 0.5f * sg *
                (1.0f + tanhf(k * (sg + 0.044715f * sg * sg * sg)));
            y_gate[o] = gelu * su;
        } else {
            y_gate[o] = sg;
            y_up[o] = su;
        }
    }
}

// The wave MoE kernels' Q4_K dots fix their rounding in source, so kernels
// that share the arithmetic produce the same bits however the compiler would
// contract it. Each weight is fma(f, q, -b); each four-term dot rounds one
// product alone and fuses the other three in order; the four dots add in
// order. ROCm compiled decode's gate/up (dmmv_q4k_experts_gu_wave) to round
// the last dot's x product alone and every other dot's y product, and the
// down kernels to round y everywhere. GateUp keeps those orders, so decode's
// results did not move when they were pinned, and a verify's grouped gate/up
// (dmmv_q4k_experts_gu_grouped) matches decode bit for bit.
__device__ __forceinline__ float zinc_dot4_y(float a, float b, float c, float d, float4 v) {
    float s = b * v.y;
    s = fmaf(a, v.x, s);
    s = fmaf(c, v.z, s);
    return fmaf(d, v.w, s);
}
__device__ __forceinline__ float zinc_dot4_x(float a, float b, float c, float d, float4 v) {
    float s = a * v.x;
    s = fmaf(b, v.y, s);
    s = fmaf(c, v.z, s);
    return fmaf(d, v.w, s);
}
template <bool GateUp>
__device__ __forceinline__ float zinc_q4k_dot16(const float* o, float4 by0, float4 by1, float4 by2, float4 by3) {
    float sum = zinc_dot4_y(o[0], o[1], o[2], o[3], by0);
    sum += zinc_dot4_y(o[4], o[5], o[6], o[7], by1);
    sum += zinc_dot4_y(o[8], o[9], o[10], o[11], by2);
    sum += GateUp ? zinc_dot4_x(o[12], o[13], o[14], o[15], by3) : zinc_dot4_y(o[12], o[13], o[14], o[15], by3);
    return sum;
}

// One 16-lane share of a Q4_K superblock dot, in the lane layout and
// arithmetic of dmmv_q4k_experts: `blk` is the superblock's u32 index, by0..by3
// the lane's activations, q_off and shift from its lane id.
template <bool GateUp>
__device__ __forceinline__ float zinc_q4k_part16(const unsigned* a_u32, unsigned blk, unsigned q_off, unsigned shift,
                                                 float4 by0, float4 by1, float4 by2, float4 by3) {
    unsigned dd = a_u32[blk];
    float d = zinc_half_to_float((unsigned short)(dd & 0xFFFF));
    float dm = zinc_half_to_float((unsigned short)(dd >> 16));
    unsigned sc0 = a_u32[blk + 1u], sc1 = a_u32[blk + 2u], sc2 = a_u32[blk + 3u];
    unsigned qs0 = a_u32[blk + 4u + (q_off >> 2)], qs1 = a_u32[blk + 4u + (q_off >> 2) + 16u];
    unsigned s0 = sc0 >> shift, s1 = sc1 >> shift, s2 = sc2 >> shift;
    float f0 = d * (float)(s0 & 0x3Fu), b0 = dm * (float)(s1 & 0x3Fu);
    float f1 = d * (float)((s0 >> 8) & 0x3Fu), b1 = dm * (float)((s1 >> 8) & 0x3Fu);
    float f2 = d * (float)((s2 & 0xFu) | ((s0 & 0xC0u) >> 2)), b2 = dm * (float)(((s2 & 0xF0u) >> 4) | ((s1 & 0xC0u) >> 2));
    float f3 = d * (float)(((s2 >> 8) & 0xFu) | (((s0 >> 8) & 0xC0u) >> 2)), b3 = dm * (float)((((s2 >> 8) & 0xF0u) >> 4) | (((s1 >> 8) & 0xC0u) >> 2));
    float o[16];
    o[0] = fmaf(f0, (float)(qs0&0xFu), -b0); o[1] = fmaf(f0, (float)((qs0>>8)&0xFu), -b0); o[2] = fmaf(f0, (float)((qs0>>16)&0xFu), -b0); o[3] = fmaf(f0, (float)((qs0>>24)&0xFu), -b0);
    o[4] = fmaf(f1, (float)((qs0>>4)&0xFu), -b1); o[5] = fmaf(f1, (float)((qs0>>12)&0xFu), -b1); o[6] = fmaf(f1, (float)((qs0>>20)&0xFu), -b1); o[7] = fmaf(f1, (float)((qs0>>28)&0xFu), -b1);
    o[8] = fmaf(f2, (float)(qs1&0xFu), -b2); o[9] = fmaf(f2, (float)((qs1>>8)&0xFu), -b2); o[10] = fmaf(f2, (float)((qs1>>16)&0xFu), -b2); o[11] = fmaf(f2, (float)((qs1>>24)&0xFu), -b2);
    o[12] = fmaf(f3, (float)((qs1>>4)&0xFu), -b3); o[13] = fmaf(f3, (float)((qs1>>12)&0xFu), -b3); o[14] = fmaf(f3, (float)((qs1>>20)&0xFu), -b3); o[15] = fmaf(f3, (float)((qs1>>28)&0xFu), -b3);
    return zinc_q4k_dot16<GateUp>(o, by0, by1, by2, by3);
}

// zinc_q4k_part16 split so several tokens can share one dequantization:
// the six words a lane reads of a superblock (`p` points at it, `qo` =
// q_off / 4), then the lane's 16 weights (f * q - b), for zinc_q4k_dot16.
// The arithmetic is zinc_q4k_part16's, so the result is too. Masking four
// nibbles at once lets ROCm convert each with one v_cvt_f32_ubyteN (the asm
// keeps the compiler from folding the mask back into per-nibble bit-field
// extracts); small integers convert exactly.
struct ZincQ4kWords { unsigned dd, sc0, sc1, sc2, qs0, qs1; };

#if defined(ZINC_ROCM) && !defined(ZINC_INTEL)
#define ZINC_OPAQUE_U32(v) asm("" : "+v"(v))
#else
#define ZINC_OPAQUE_U32(v) ((void)0)
#endif

__device__ __forceinline__ ZincQ4kWords zinc_q4k_load16(const unsigned* p, unsigned qo) {
    ZincQ4kWords w;
    w.dd = p[0];
    w.sc0 = p[1]; w.sc1 = p[2]; w.sc2 = p[3];
    const unsigned* q = p + 4u + qo;
    w.qs0 = q[0]; w.qs1 = q[16];
    return w;
}

__device__ __forceinline__ void zinc_q4k_deq16(ZincQ4kWords w, unsigned shift, float* o) {
    const float d = zinc_half_to_float((unsigned short)(w.dd & 0xFFFF));
    const float dm = zinc_half_to_float((unsigned short)(w.dd >> 16));
    const unsigned s0 = w.sc0 >> shift, s1 = w.sc1 >> shift, s2 = w.sc2 >> shift;
    const float f0 = d * (float)(s0 & 0x3Fu), b0 = dm * (float)(s1 & 0x3Fu);
    const float f1 = d * (float)((s0 >> 8) & 0x3Fu), b1 = dm * (float)((s1 >> 8) & 0x3Fu);
    const float f2 = d * (float)((s2 & 0xFu) | ((s0 & 0xC0u) >> 2)), b2 = dm * (float)(((s2 & 0xF0u) >> 4) | ((s1 & 0xC0u) >> 2));
    const float f3 = d * (float)(((s2 >> 8) & 0xFu) | (((s0 >> 8) & 0xC0u) >> 2)), b3 = dm * (float)((((s2 >> 8) & 0xF0u) >> 4) | (((s1 >> 8) & 0xC0u) >> 2));
    unsigned lo0 = w.qs0 & 0x0F0F0F0Fu, hi0 = (w.qs0 >> 4) & 0x0F0F0F0Fu;
    unsigned lo1 = w.qs1 & 0x0F0F0F0Fu, hi1 = (w.qs1 >> 4) & 0x0F0F0F0Fu;
    ZINC_OPAQUE_U32(lo0); ZINC_OPAQUE_U32(hi0); ZINC_OPAQUE_U32(lo1); ZINC_OPAQUE_U32(hi1);
    o[0] = fmaf(f0, (float)(lo0&0xFFu), -b0); o[1] = fmaf(f0, (float)((lo0>>8)&0xFFu), -b0); o[2] = fmaf(f0, (float)((lo0>>16)&0xFFu), -b0); o[3] = fmaf(f0, (float)(lo0>>24), -b0);
    o[4] = fmaf(f1, (float)(hi0&0xFFu), -b1); o[5] = fmaf(f1, (float)((hi0>>8)&0xFFu), -b1); o[6] = fmaf(f1, (float)((hi0>>16)&0xFFu), -b1); o[7] = fmaf(f1, (float)(hi0>>24), -b1);
    o[8] = fmaf(f2, (float)(lo1&0xFFu), -b2); o[9] = fmaf(f2, (float)((lo1>>8)&0xFFu), -b2); o[10] = fmaf(f2, (float)((lo1>>16)&0xFFu), -b2); o[11] = fmaf(f2, (float)(lo1>>24), -b2);
    o[12] = fmaf(f3, (float)(hi1&0xFFu), -b3); o[13] = fmaf(f3, (float)((hi1>>8)&0xFFu), -b3); o[14] = fmaf(f3, (float)((hi1>>16)&0xFFu), -b3); o[15] = fmaf(f3, (float)(hi1>>24), -b3);
}

// ---- wave-per-row MoE decode (Qwen4) ------------------------------------------
// The block-per-row kernels above spend a 64-thread block and a shared-memory
// reduction on each 1-2 KB row; K = 512 down rows leave half its lanes idle.
// Here one 32-lane wave owns a row (two 16-lane halves split its Q4_K
// superblocks) and reduces with shuffles; eight waves share a 256-thread block.
// The Q8_0 shared expert rides along as one more expert of the same width, so
// a MoE layer takes two launches after the router instead of ten.

// One lane's share of a Q8_0 dot over `nblk` 32-value blocks: four lanes per
// block, eight values each, eight blocks per pass. `row` must be 2-byte aligned.
__device__ __forceinline__ float zinc_q8_0_wave_part(const unsigned char* row, const float* x, unsigned nblk, unsigned lane) {
    const unsigned sub = (lane & 3u) * 8u;
    float sum = 0.0f;
    for (unsigned b = lane >> 2; b < nblk; b += 8u) {
        const unsigned char* blk = row + (size_t)b * 34u;
        const float d = zinc_half_to_float(*(const unsigned short*)blk);
        const unsigned short* q = (const unsigned short*)(blk + 2u + sub);
        const unsigned short h0 = q[0], h1 = q[1], h2 = q[2], h3 = q[3];
        const float4 x0 = *(const float4*)(x + b * 32u + sub), x1 = *(const float4*)(x + b * 32u + sub + 4u);
        const float p = (float)(signed char)(h0 & 0xffu) * x0.x + (float)(signed char)(h0 >> 8) * x0.y +
                        (float)(signed char)(h1 & 0xffu) * x0.z + (float)(signed char)(h1 >> 8) * x0.w +
                        (float)(signed char)(h2 & 0xffu) * x1.x + (float)(signed char)(h2 >> 8) * x1.y +
                        (float)(signed char)(h3 & 0xffu) * x1.z + (float)(signed char)(h3 >> 8) * x1.w;
        sum += d * p;
    }
    return sum;
}

// M rows per expert, K inputs; slice_a/slice_b are the per-expert byte strides
// of the two stacked weights; sh_rows is the shared expert's row count (0 for
// none). K % 256 == 0 and n_used <= 8.
struct ExpertsWavePush { unsigned M, K, slice_a, slice_b, n_used, sh_rows; };

// act[e*M + row] = silu(gate_e[row] . x) * (up_e[row] . x) for each routed slot
// e (expert ids[e], Q4_K). With sh_rows = M, also act[n_used*M + row] for the
// Q8_0 shared expert, and gate_scalar[0] = sh_gi . x (F32) from one extra wave.
// grid = (ceil((n_used * M + sh_rows + (sh_rows != 0)) / 8), tokens): token t
// has its own x, act, routing row (2 * n_used words) and gate scalar.
//
// With Warm (dmmv_q4k_experts_gu_wave_warm), wave routed + sh_rows + 1, which
// the grid must include, reads one word at the start and one at the end of
// each routed slot's down slice (a_down, slice_down bytes apart), so their
// address translations are cached before the down kernel runs. It writes
// nothing; every output is the kernel's without Warm.
template <bool Warm>
__device__ __forceinline__ void zinc_q4k_experts_gu_wave(
    const unsigned* a_gate, const unsigned* a_up, const float* x, float* act, const unsigned* expert_ids,
    const unsigned char* sh_gate, const unsigned char* sh_up, const float* sh_gi, float* gate_scalar, ExpertsWavePush pc,
    const unsigned* a_down, unsigned slice_down) {
    const unsigned tok = blockIdx.y;
    x += (size_t)tok * pc.K;
    act += (size_t)tok * (pc.n_used + (pc.sh_rows != 0u ? 1u : 0u)) * pc.M;
    expert_ids += tok * 2u * pc.n_used;
    gate_scalar += tok;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned g = blockIdx.x * 8u + (threadIdx.x >> 5);
    const unsigned routed = pc.n_used * pc.M;
    float sg = 0.0f, su = 0.0f;
    if (g < routed) {
        const unsigned e = g / pc.M, row = g - e * pc.M;
        const unsigned bpr = pc.K >> 8;
        const unsigned id = expert_ids[e];
        const unsigned ag = ((id * pc.slice_a) >> 2) + row * bpr * 36u;
        const unsigned au = ((id * pc.slice_b) >> 2) + row * bpr * 36u;
        const float4* xv = (const float4*)x;
        const unsigned itid = lane & 15u, grp = lane >> 4;
        const unsigned il = itid >> 2, ir = itid & 3u, v_im = il >> 1, v_in = il & 1u;
        const unsigned l0 = 4u * (2u * ir + v_in);
        const unsigned q_off = 32u * v_im + l0, y_loc = 64u * v_im + l0, shift = v_im * 16u;
#pragma unroll 2
        for (unsigned i = grp; i < bpr; i += 2u) {
            const unsigned bidx = (i * 256u + y_loc) >> 2, bidx2 = (i * 256u + y_loc + 128u) >> 2;
            const float4 by0 = xv[bidx], by1 = xv[bidx + 8u], by2 = xv[bidx2], by3 = xv[bidx2 + 8u];
            sg += zinc_q4k_part16<true>(a_gate, ag + i * 36u, q_off, shift, by0, by1, by2, by3);
            su += zinc_q4k_part16<true>(a_up, au + i * 36u, q_off, shift, by0, by1, by2, by3);
        }
    } else if (g < routed + pc.sh_rows) {
        const size_t off = (size_t)(g - routed) * (pc.K >> 5) * 34u;
        sg = zinc_q8_0_wave_part(sh_gate + off, x, pc.K >> 5, lane);
        su = zinc_q8_0_wave_part(sh_up + off, x, pc.K >> 5, lane);
    } else if (pc.sh_rows != 0u && g == routed + pc.sh_rows) {
        for (unsigned k = lane * 4u; k < pc.K; k += 128u) {
            const float4 w = *(const float4*)(sh_gi + k), v = *(const float4*)(x + k);
            sg += w.x * v.x + w.y * v.y + w.z * v.z + w.w * v.w;
        }
        sg = zinc_warp_reduce_sum(sg);
        if (lane == 0u) gate_scalar[0] = sg;
        return;
    } else {
        if (Warm && g == routed + pc.sh_rows + 1u && lane < 2u * pc.n_used) {
            const size_t base = ((size_t)expert_ids[lane >> 1] * slice_down) >> 2;
            (void)*(const volatile unsigned*)(a_down + base + ((lane & 1u) ? (slice_down >> 2) - 32u : 0u));
        }
        return;
    }
    sg = zinc_warp_reduce_sum(sg);
    su = zinc_warp_reduce_sum(su);
    if (lane == 0u) act[g] = (sg / (1.0f + expf(-sg))) * su;
}
extern "C" __global__ __launch_bounds__(256) void dmmv_q4k_experts_gu_wave(
    const unsigned* a_gate, const unsigned* a_up, const float* x, float* act, const unsigned* expert_ids,
    const unsigned char* sh_gate, const unsigned char* sh_up, const float* sh_gi, float* gate_scalar, ExpertsWavePush pc) {
    zinc_q4k_experts_gu_wave<false>(a_gate, a_up, x, act, expert_ids, sh_gate, sh_up, sh_gi, gate_scalar, pc, nullptr, 0u);
}
// ZINC_DOWN_WARM=0 keeps dmmv_q4k_experts_gu_wave. grid as there, plus one wave.
struct ExpertsWaveWarmPush { ExpertsWavePush p; unsigned slice_down; };
extern "C" __global__ __launch_bounds__(256) void dmmv_q4k_experts_gu_wave_warm(
    const unsigned* a_gate, const unsigned* a_up, const float* x, float* act, const unsigned* expert_ids,
    const unsigned char* sh_gate, const unsigned char* sh_up, const float* sh_gi, float* gate_scalar, const unsigned* a_down,
    ExpertsWaveWarmPush pc) {
    zinc_q4k_experts_gu_wave<true>(a_gate, a_up, x, act, expert_ids, sh_gate, sh_up, sh_gi, gate_scalar, pc.p, a_down, pc.slice_down);
}

// y[row] += sum_e w_e * (down_e[row] . act[e*K ...]) over the routed slots
// (expert ids[e], Q4_K, byte slice slice_a; w_e the routing weights after the
// ids), plus sigmoid(gate_scalar[0]) * (sh_down[row] . act[n_used*K ...]) when
// sh_rows != 0. Each wave owns one output row, so no atomics. grid =
// (ceil(M / 8), tokens), token t's y and act rows following each other.
extern "C" __global__ __launch_bounds__(256) void dmmv_q4k_experts_down_wave(
    const unsigned* a_down, const float* act, float* y, const unsigned* routing, const unsigned char* sh_down,
    const float* gate_scalar, ExpertsWavePush pc) {
    const unsigned tok = blockIdx.y;
    act += (size_t)tok * (pc.n_used + (pc.sh_rows != 0u ? 1u : 0u)) * pc.K;
    y += (size_t)tok * pc.M;
    routing += tok * 2u * pc.n_used;
    gate_scalar += tok;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned row = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (row >= pc.M) return;
    const unsigned bpr = pc.K >> 8;
    const unsigned itid = lane & 15u, grp = lane >> 4;
    const unsigned il = itid >> 2, ir = itid & 3u, v_im = il >> 1, v_in = il & 1u;
    const unsigned l0 = 4u * (2u * ir + v_in);
    const unsigned q_off = 32u * v_im + l0, y_loc = 64u * v_im + l0, shift = v_im * 16u;
    // Every slot's loads are issued before any reduction.
    float part[8];
#pragma unroll
    for (unsigned e = 0; e < 8u; ++e) {
        part[e] = 0.0f;
        if (e >= pc.n_used) continue;
        const unsigned base = ((routing[e] * pc.slice_a) >> 2) + row * bpr * 36u;
        const float4* xv = (const float4*)(act + (size_t)e * pc.K);
        for (unsigned i = grp; i < bpr; i += 2u) {
            const unsigned bidx = (i * 256u + y_loc) >> 2, bidx2 = (i * 256u + y_loc + 128u) >> 2;
            part[e] += zinc_q4k_part16<false>(a_down, base + i * 36u, q_off, shift, xv[bidx], xv[bidx + 8u], xv[bidx2], xv[bidx2 + 8u]);
        }
    }
    float sh = 0.0f;
    if (pc.sh_rows != 0u)
        sh = zinc_q8_0_wave_part(sh_down + (size_t)row * (pc.K >> 5) * 34u, act + (size_t)pc.n_used * pc.K, pc.K >> 5, lane);
    float sum = 0.0f;
#pragma unroll
    for (unsigned e = 0; e < 8u; ++e) {
        if (e >= pc.n_used) break;
        const float r = zinc_warp_reduce_sum(part[e]);
        sum += __uint_as_float(routing[pc.n_used + e]) * r;
    }
    if (pc.sh_rows != 0u) {
        sh = zinc_warp_reduce_sum(sh);
        sum += (1.0f / (1.0f + expf(-gate_scalar[0]))) * sh;
    }
    if (lane == 0u) y[row] += sum;
}

// dmmv_q4k_experts_gu_wave for the T tokens of a speculative verify, grouped
// by expert: a wave owns (distinct expert, row) and dequantizes each weight
// once for every token routed to that expert; the Q8_0 shared expert's rows
// serve all T tokens. The expert table comes from moe_router_topk (group_t =
// T). Per token the lane split, rounding order (zinc_q4k_dot16<true>),
// accumulation order and reductions are the per-token kernel's, so act and
// gate_scalar are bit-identical to it.
// sh_rows == M, M % 8 == 0, T <= 8, T * n_used <= 64.
// grid = (sh_rows / 8 + 1 + ceil(T * n_used * M / 8)): shared rows, then the
// gate scalars (one wave per token), then the routed waves; waves past U * M
// exit.
struct ExpertsGroupPush { unsigned M, K, slice_a, slice_b, n_used, sh_rows, T; };
extern "C" __global__ __launch_bounds__(256) void dmmv_q4k_experts_gu_grouped(
    const unsigned* a_gate, const unsigned* a_up, const float* x, float* act, const unsigned* group,
    const unsigned char* sh_gate, const unsigned char* sh_up, const float* sh_gi, float* gate_scalar, ExpertsGroupPush pc) {
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned NU = pc.n_used, T = pc.T;
    const unsigned stride = (NU + 1u) * pc.M;
    const unsigned sh_blocks = pc.sh_rows >> 3;
    if (blockIdx.x < sh_blocks) {
        // zinc_q8_0_wave_part for each token, gate and up interleaved.
        const unsigned row = blockIdx.x * 8u + warp;
        const unsigned nblk = pc.K >> 5;
        const size_t off = (size_t)row * nblk * 34u;
        const unsigned sub = (lane & 3u) * 8u;
        float sg[8], su[8];
#pragma unroll
        for (unsigned j = 0; j < 8u; ++j) { sg[j] = 0.0f; su[j] = 0.0f; }
        for (unsigned b = lane >> 2; b < nblk; b += 8u) {
            const unsigned char* bg = sh_gate + off + (size_t)b * 34u;
            const unsigned char* bu = sh_up + off + (size_t)b * 34u;
            const float dg = zinc_half_to_float(*(const unsigned short*)bg);
            const float du = zinc_half_to_float(*(const unsigned short*)bu);
            const unsigned short* qg = (const unsigned short*)(bg + 2u + sub);
            const unsigned short* qu = (const unsigned short*)(bu + 2u + sub);
            const unsigned short g0 = qg[0], g1 = qg[1], g2 = qg[2], g3 = qg[3];
            const unsigned short u0 = qu[0], u1 = qu[1], u2 = qu[2], u3 = qu[3];
            const float* xb = x + b * 32u + sub;
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j) {
                if (j >= T) break;
                const float4 x0 = *(const float4*)(xb + j * pc.K), x1 = *(const float4*)(xb + j * pc.K + 4u);
                const float pg = (float)(signed char)(g0 & 0xffu) * x0.x + (float)(signed char)(g0 >> 8) * x0.y +
                                 (float)(signed char)(g1 & 0xffu) * x0.z + (float)(signed char)(g1 >> 8) * x0.w +
                                 (float)(signed char)(g2 & 0xffu) * x1.x + (float)(signed char)(g2 >> 8) * x1.y +
                                 (float)(signed char)(g3 & 0xffu) * x1.z + (float)(signed char)(g3 >> 8) * x1.w;
                sg[j] += dg * pg;
                const float pu = (float)(signed char)(u0 & 0xffu) * x0.x + (float)(signed char)(u0 >> 8) * x0.y +
                                 (float)(signed char)(u1 & 0xffu) * x0.z + (float)(signed char)(u1 >> 8) * x0.w +
                                 (float)(signed char)(u2 & 0xffu) * x1.x + (float)(signed char)(u2 >> 8) * x1.y +
                                 (float)(signed char)(u3 & 0xffu) * x1.z + (float)(signed char)(u3 >> 8) * x1.w;
                su[j] += du * pu;
            }
        }
#pragma unroll
        for (unsigned j = 0; j < 8u; ++j) {
            if (j >= T) break;
            const float g = zinc_warp_reduce_sum(sg[j]);
            const float u = zinc_warp_reduce_sum(su[j]);
            if (lane == 0u) act[(size_t)j * stride + NU * pc.M + row] = (g / (1.0f + expf(-g))) * u;
        }
        return;
    }
    if (blockIdx.x == sh_blocks) {
        if (warp >= T) return;
        const float* xt = x + (size_t)warp * pc.K;
        float sg = 0.0f;
        for (unsigned k = lane * 4u; k < pc.K; k += 128u) {
            const float4 w = *(const float4*)(sh_gi + k), v = *(const float4*)(xt + k);
            sg += w.x * v.x + w.y * v.y + w.z * v.z + w.w * v.w;
        }
        sg = zinc_warp_reduce_sum(sg);
        if (lane == 0u) gate_scalar[warp] = sg;
        return;
    }
    const unsigned w = (blockIdx.x - sh_blocks - 1u) * 8u + warp;
    const unsigned u = w / pc.M, row = w - u * pc.M;
    if (u >= group[0]) return;
    const uint4 te = *(const uint4*)(group + 4u + 4u * u);
    const unsigned E = te.x, n = te.y;
    const unsigned bpr = pc.K >> 8;
    const unsigned itid = lane & 15u, grp = lane >> 4;
    const unsigned il = itid >> 2, ir = itid & 3u, v_im = il >> 1, v_in = il & 1u;
    const unsigned l0 = 4u * (2u * ir + v_in);
    const unsigned q_off = 32u * v_im + l0, y_loc = 64u * v_im + l0, shift = v_im * 16u;
    const unsigned* pg0 = a_gate + ((E * pc.slice_a) >> 2) + (row * bpr + grp) * 36u;
    const unsigned* pu0 = a_up + ((E * pc.slice_b) >> 2) + (row * bpr + grp) * 36u;
    const float* xb0 = x + grp * 256u + y_loc;
    // Four tokens per pass keep the registers of a wave in check; a fifth
    // token on one expert (rare) re-reads the weights.
    for (unsigned jc = 0; jc < n; jc += 4u) {
        const unsigned pk = jc == 0u ? te.z : te.w;  // this pass's pair indices, a byte each
        unsigned xo[4];
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) xo[j] = (((pk >> (8u * j)) & 255u) / NU) * pc.K;
        float sg[4], su[4];
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) { sg[j] = 0.0f; su[j] = 0.0f; }
        const unsigned* pg = pg0;
        const unsigned* pu = pu0;
        const float* xb = xb0;
        for (unsigned i = grp; i < bpr; i += 2u) {
            float4 a0[4], a1[4], a2[4], a3[4];
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j) {
                if (jc + j >= n) break;
                const float4* xv = (const float4*)(xb + xo[j]);
                a0[j] = xv[0]; a1[j] = xv[8]; a2[j] = xv[32]; a3[j] = xv[40];
            }
            float wq[16];
            zinc_q4k_deq16(zinc_q4k_load16(pg, q_off >> 2), shift, wq);
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j) {
                if (jc + j >= n) break;
                sg[j] += zinc_q4k_dot16<true>(wq, a0[j], a1[j], a2[j], a3[j]);
            }
            zinc_q4k_deq16(zinc_q4k_load16(pu, q_off >> 2), shift, wq);
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j) {
                if (jc + j >= n) break;
                su[j] += zinc_q4k_dot16<true>(wq, a0[j], a1[j], a2[j], a3[j]);
            }
            pg += 72u; pu += 72u; xb += 512u;
        }
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            if (jc + j >= n) break;
            const float g = zinc_warp_reduce_sum(sg[j]);
            const float u2 = zinc_warp_reduce_sum(su[j]);
            const unsigned pj = (pk >> (8u * j)) & 255u;
            const unsigned t = pj / NU, s = pj - t * NU;
            if (lane == 0u) act[(size_t)t * stride + s * pc.M + row] = (g / (1.0f + expf(-g))) * u2;
        }
    }
}

// dmmv_q4k_experts_down_wave for a verify's rows: the same grid, lane split
// and arithmetic (zinc_q4k_deq16 + zinc_q4k_dot16 = zinc_q4k_part16), so
// the same bits, with each slot's loads at immediate offsets from one pointer.
// On the R9700 this is 13% faster than the original at 4 tokens (43.6 -> 37.9
// us a layer, in place) but 20% slower in single-token decode (17.4 -> 20.8
// us), so decode keeps the original.
extern "C" __global__ __launch_bounds__(256) void dmmv_q4k_experts_down_wave_t(
    const unsigned* a_down, const float* act, float* y, const unsigned* routing, const unsigned char* sh_down,
    const float* gate_scalar, ExpertsWavePush pc) {
    const unsigned tok = blockIdx.y;
    act += (size_t)tok * (pc.n_used + (pc.sh_rows != 0u ? 1u : 0u)) * pc.K;
    y += (size_t)tok * pc.M;
    routing += tok * 2u * pc.n_used;
    gate_scalar += tok;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned row = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (row >= pc.M) return;
    const unsigned bpr = pc.K >> 8;
    const unsigned itid = lane & 15u, grp = lane >> 4;
    const unsigned il = itid >> 2, ir = itid & 3u, v_im = il >> 1, v_in = il & 1u;
    const unsigned l0 = 4u * (2u * ir + v_in);
    const unsigned q_off = 32u * v_im + l0, y_loc = 64u * v_im + l0, shift = v_im * 16u;
    float part[8];
#pragma unroll
    for (unsigned e = 0; e < 8u; ++e) {
        part[e] = 0.0f;
        if (e >= pc.n_used) continue;
        const unsigned* p = a_down + ((routing[e] * pc.slice_a) >> 2) + (row * bpr + grp) * 36u;
        const float4* xv = (const float4*)(act + (size_t)e * pc.K + grp * 256u + y_loc);
        for (unsigned i = grp; i < bpr; i += 2u) {
            float o[16];
            zinc_q4k_deq16(zinc_q4k_load16(p, q_off >> 2), shift, o);
            part[e] += zinc_q4k_dot16<false>(o, xv[0], xv[8], xv[32], xv[40]);
            p += 72u; xv += 128u;
        }
    }
    float sh = 0.0f;
    if (pc.sh_rows != 0u)
        sh = zinc_q8_0_wave_part(sh_down + (size_t)row * (pc.K >> 5) * 34u, act + (size_t)pc.n_used * pc.K, pc.K >> 5, lane);
    float sum = 0.0f;
#pragma unroll
    for (unsigned e = 0; e < 8u; ++e) {
        if (e >= pc.n_used) break;
        const float r = zinc_warp_reduce_sum(part[e]);
        sum += __uint_as_float(routing[pc.n_used + e]) * r;
    }
    if (pc.sh_rows != 0u) {
        sh = zinc_warp_reduce_sum(sh);
        sum += (1.0f / (1.0f + expf(-gate_scalar[0]))) * sh;
    }
    if (lane == 0u) y[row] += sum;
}

// dmmv_q4k_experts_down_wave_t for a verify's T rows, grouped by expert with
// the router's table (moe_router_topk, group_t = T): a wave owns one output
// row for every token and dequantizes each distinct expert's slice of it
// once for all the (token, slot) pairs routed there, rather than once per
// pair. Each pair's dot keeps the per-token kernel's lane split, rounding
// (zinc_q4k_deq16 + zinc_q4k_dot16) and reduction, lane 0 adds a token's
// slots in slot order with their routing weights and then the shared
// expert, so y gets the same bits. K == 512 (one Q4_K superblock per
// half-wave), sh_rows != 0, T <= 8, T * n_used <= 64. grid = ceil(M / 8),
// block = 256.
extern "C" __global__ __launch_bounds__(256) void dmmv_q4k_experts_down_grouped(
    const unsigned* a_down, const float* act, float* y, const unsigned* routing, const unsigned char* sh_down,
    const float* gate_scalar, const unsigned* group, ExpertsGroupPush pc) {
    __shared__ float dots[8][64];
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned row = blockIdx.x * 8u + warp;
    if (row >= pc.M) return;
    const unsigned NU = pc.n_used, T = pc.T;
    const size_t stride = (size_t)(NU + 1u) * pc.K;
    const unsigned itid = lane & 15u, grp = lane >> 4;
    const unsigned il = itid >> 2, ir = itid & 3u, v_im = il >> 1, v_in = il & 1u;
    const unsigned l0 = 4u * (2u * ir + v_in);
    const unsigned q_off = 32u * v_im + l0, y_loc = 64u * v_im + l0, shift = v_im * 16u;
    const unsigned U = group[0];
    // The next expert's words load while this one's pairs run: a wave's
    // experts are a chain of dependent loads otherwise.
    const unsigned* const wrow = a_down + (row * 2u + grp) * 36u;
    uint4 tn = make_uint4(0u, 0u, 0u, 0u);
    ZincQ4kWords wn = {};
    if (U > 0u) {
        tn = *(const uint4*)(group + 4u);
        wn = zinc_q4k_load16(wrow + ((tn.x * pc.slice_a) >> 2), q_off >> 2);
    }
    for (unsigned u = 0; u < U; ++u) {
        const uint4 te = tn;
        const ZincQ4kWords wc = wn;
        if (u + 1u < U) {
            tn = *(const uint4*)(group + 8u + 4u * u);
            wn = zinc_q4k_load16(wrow + ((tn.x * pc.slice_a) >> 2), q_off >> 2);
        }
        float o[16];
        zinc_q4k_deq16(wc, shift, o);
        for (unsigned j = 0; j < te.y; ++j) {
            const unsigned pj = ((j < 4u ? te.z : te.w) >> (8u * (j & 3u))) & 255u;
            const unsigned t = pj / NU, s = pj - t * NU;
            const float4* xv = (const float4*)(act + (size_t)t * stride + (size_t)s * pc.K + grp * 256u + y_loc);
            float part = 0.0f;
            part += zinc_q4k_dot16<false>(o, xv[0], xv[8], xv[32], xv[40]);
            const float r = zinc_warp_reduce_sum(part);
            if (lane == 0u) dots[warp][pj] = r;
        }
    }
    float shr[8];
#pragma unroll
    for (unsigned t = 0; t < 8u; ++t) {
        if (t >= T) break;
        shr[t] = zinc_warp_reduce_sum(zinc_q8_0_wave_part(sh_down + (size_t)row * (pc.K >> 5) * 34u, act + t * stride + (size_t)NU * pc.K, pc.K >> 5, lane));
    }
    if (lane != 0u) return;
#pragma unroll
    for (unsigned t = 0; t < 8u; ++t) {
        if (t >= T) break;
        const unsigned* rt = routing + t * 2u * NU;
        float sum = 0.0f;
        for (unsigned e = 0; e < NU; ++e) sum += __uint_as_float(rt[NU + e]) * dots[warp][t * NU + e];
        sum += (1.0f / (1.0f + expf(-gate_scalar[t]))) * shr[t];
        y[(size_t)t * pc.M + row] += sum;
    }
}

// dmmv_q4k_experts_gu_wave for Q8_0 routed experts (a NextN block's MoE):
// the same grid, routing rows, shared expert and gate scalar. slice_a and
// slice_b are byte strides; K % 256 == 0.
extern "C" __global__ __launch_bounds__(256) void dmmv_q8_0_experts_gu_wave(
    const unsigned char* a_gate, const unsigned char* a_up, const float* x, float* act, const unsigned* expert_ids,
    const unsigned char* sh_gate, const unsigned char* sh_up, const float* sh_gi, float* gate_scalar, ExpertsWavePush pc) {
    const unsigned tok = blockIdx.y;
    x += (size_t)tok * pc.K;
    act += (size_t)tok * (pc.n_used + (pc.sh_rows != 0u ? 1u : 0u)) * pc.M;
    expert_ids += tok * 2u * pc.n_used;
    gate_scalar += tok;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned g = blockIdx.x * 8u + (threadIdx.x >> 5);
    const unsigned routed = pc.n_used * pc.M;
    const unsigned nblk = pc.K >> 5;
    float sg = 0.0f, su = 0.0f;
    if (g < routed) {
        const unsigned e = g / pc.M, row = g - e * pc.M;
        const size_t id = expert_ids[e], rowb = (size_t)row * nblk * 34u;
        sg = zinc_q8_0_wave_part(a_gate + id * pc.slice_a + rowb, x, nblk, lane);
        su = zinc_q8_0_wave_part(a_up + id * pc.slice_b + rowb, x, nblk, lane);
    } else if (g < routed + pc.sh_rows) {
        const size_t off = (size_t)(g - routed) * nblk * 34u;
        sg = zinc_q8_0_wave_part(sh_gate + off, x, nblk, lane);
        su = zinc_q8_0_wave_part(sh_up + off, x, nblk, lane);
    } else if (pc.sh_rows != 0u && g == routed + pc.sh_rows) {
        for (unsigned k = lane * 4u; k < pc.K; k += 128u) {
            const float4 w = *(const float4*)(sh_gi + k), v = *(const float4*)(x + k);
            sg += w.x * v.x + w.y * v.y + w.z * v.z + w.w * v.w;
        }
        sg = zinc_warp_reduce_sum(sg);
        if (lane == 0u) gate_scalar[0] = sg;
        return;
    } else {
        return;
    }
    sg = zinc_warp_reduce_sum(sg);
    su = zinc_warp_reduce_sum(su);
    if (lane == 0u) act[g] = (sg / (1.0f + expf(-sg))) * su;
}

// dmmv_q4k_experts_down_wave for Q8_0 routed experts; slice_a is a byte stride.
extern "C" __global__ __launch_bounds__(256) void dmmv_q8_0_experts_down_wave(
    const unsigned char* a_down, const float* act, float* y, const unsigned* routing, const unsigned char* sh_down,
    const float* gate_scalar, ExpertsWavePush pc) {
    const unsigned tok = blockIdx.y;
    act += (size_t)tok * (pc.n_used + (pc.sh_rows != 0u ? 1u : 0u)) * pc.K;
    y += (size_t)tok * pc.M;
    routing += tok * 2u * pc.n_used;
    gate_scalar += tok;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned row = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (row >= pc.M) return;
    const unsigned nblk = pc.K >> 5;
    const size_t rowb = (size_t)row * nblk * 34u;
    float part[8];
#pragma unroll
    for (unsigned e = 0; e < 8u; ++e) {
        part[e] = 0.0f;
        if (e >= pc.n_used) continue;
        part[e] = zinc_q8_0_wave_part(a_down + (size_t)routing[e] * pc.slice_a + rowb, act + (size_t)e * pc.K, nblk, lane);
    }
    float sh = 0.0f;
    if (pc.sh_rows != 0u) sh = zinc_q8_0_wave_part(sh_down + rowb, act + (size_t)pc.n_used * pc.K, nblk, lane);
    float sum = 0.0f;
#pragma unroll
    for (unsigned e = 0; e < 8u; ++e) {
        if (e >= pc.n_used) break;
        const float r = zinc_warp_reduce_sum(part[e]);
        sum += __uint_as_float(routing[pc.n_used + e]) * r;
    }
    if (pc.sh_rows != 0u) {
        sh = zinc_warp_reduce_sum(sh);
        sum += (1.0f / (1.0f + expf(-gate_scalar[0]))) * sh;
    }
    if (lane == 0u) y[row] += sum;
}

extern "C" __global__ void dmmv_q5k_experts(const unsigned* a_u32, const float* x, float* y, const unsigned* expert_ids, ExpertsPush pc) {
    unsigned g = blockIdx.x;
    unsigned e = g / pc.M;
    if (e >= pc.n_used) return;
    unsigned row = g - e * pc.M;
    unsigned bpr = pc.K >> 8;
    unsigned a_base = (expert_ids[e] * pc.slice >> 2) + row * bpr * 44u;
    const float4* xv = (const float4*)(x + (size_t)e * pc.x_stride);
    unsigned tid = threadIdx.x, itid = tid & 15u, grp = tid >> 4;
    unsigned il = itid >> 2, ir = itid & 3u, v_im = il >> 1, v_in = il & 1u;
    unsigned l0 = 4u * (2u * ir + v_in);
    unsigned q_off = 32u * v_im + l0, y_loc = 64u * v_im + l0, shift = v_im * 16u, ngrp = blockDim.x >> 4;
    unsigned sba = 2u*v_im, sbb = 2u*v_im+1u, sbc = 2u*v_im+4u, sbd = 2u*v_im+5u;
    float sum = 0.0f;
    for (unsigned i = grp; i < bpr; i += ngrp) {
        unsigned blk = a_base + i * 44u, dd = a_u32[blk];
        float d = zinc_half_to_float((unsigned short)(dd & 0xFFFF)), dm = zinc_half_to_float((unsigned short)(dd >> 16));
        unsigned sc0 = a_u32[blk+1u], sc1 = a_u32[blk+2u], sc2 = a_u32[blk+3u];
        unsigned qh = a_u32[blk + 4u + (l0 >> 2)];
        unsigned qs0 = a_u32[blk + 12u + (q_off >> 2)], qs1 = a_u32[blk + 12u + (q_off >> 2) + 16u];
        unsigned bidx = (i*256u + y_loc) >> 2, bidx2 = (i*256u + y_loc + 128u) >> 2;
        float4 by0=xv[bidx], by1=xv[bidx+8u], by2=xv[bidx2], by3=xv[bidx2+8u];
        unsigned s0=sc0>>shift, s1=sc1>>shift, s2=sc2>>shift;
        float f0=d*(float)(s0&0x3Fu), b0=dm*(float)(s1&0x3Fu);
        float f1=d*(float)((s0>>8)&0x3Fu), b1=dm*(float)((s1>>8)&0x3Fu);
        float f2=d*(float)((s2&0xFu)|((s0&0xC0u)>>2)), b2=dm*(float)(((s2&0xF0u)>>4)|((s1&0xC0u)>>2));
        float f3=d*(float)(((s2>>8)&0xFu)|(((s0>>8)&0xC0u)>>2)), b3=dm*(float)((((s2>>8)&0xF0u)>>4)|(((s1>>8)&0xC0u)>>2));
        #define Q5E(q,sh,sb,j) ((float)(((q)>>(sh))&0xFu) + 16.0f*(float)(((qh)>>((sb)+(j)*8u))&1u))
        sum += (f0*Q5E(qs0,0,sba,0)-b0)*by0.x + (f0*Q5E(qs0,8,sba,1)-b0)*by0.y + (f0*Q5E(qs0,16,sba,2)-b0)*by0.z + (f0*Q5E(qs0,24,sba,3)-b0)*by0.w;
        sum += (f1*Q5E(qs0,4,sbb,0)-b1)*by1.x + (f1*Q5E(qs0,12,sbb,1)-b1)*by1.y + (f1*Q5E(qs0,20,sbb,2)-b1)*by1.z + (f1*Q5E(qs0,28,sbb,3)-b1)*by1.w;
        sum += (f2*Q5E(qs1,0,sbc,0)-b2)*by2.x + (f2*Q5E(qs1,8,sbc,1)-b2)*by2.y + (f2*Q5E(qs1,16,sbc,2)-b2)*by2.z + (f2*Q5E(qs1,24,sbc,3)-b2)*by2.w;
        sum += (f3*Q5E(qs1,4,sbd,0)-b3)*by3.x + (f3*Q5E(qs1,12,sbd,1)-b3)*by3.y + (f3*Q5E(qs1,20,sbd,2)-b3)*by3.z + (f3*Q5E(qs1,28,sbd,3)-b3)*by3.w;
        #undef Q5E
    }
    sum = zinc_block_reduce_sum(sum);
    if (tid == 0) y[(size_t)e * pc.M + row] = sum;
}

// Effort 28: Q6_K expert matvec — one launch over ALL n_used experts (block g
// handles expert e=g/M, row=g%M). Same per-element dequant + block reduction as
// dmmv_q6k_fast, but the expert id is read GPU-side from `expert_ids`
// (router_out_buf) so the mixed-quant Q6_K-expert layers run on the async
// (batched_experts) path with NO host readback → they ride the launch-collapse
// instead of the per-row host-gather sync. Per-expert weight slice = id*slice +
// base (bytes); x shared for gate/up (x_stride=0) or per-expert for down
// (x_stride=K). Output slot-major y[e*M + row]. Row b == dmmv_q6k_fast on x[b].
extern "C" __global__ void dmmv_q6k_experts(const unsigned char* a, const float* x, float* y, const unsigned* expert_ids, ExpertsPush pc) {
    unsigned g = blockIdx.x;
    unsigned e = g / pc.M;
    if (e >= pc.n_used) return;
    unsigned row = g - e * pc.M;
    unsigned bpr = pc.K >> 8;
    const unsigned char* arow = a + ((size_t)expert_ids[e] * pc.slice + pc.base) + (size_t)row * bpr * 210u;
    const float4* xv = (const float4*)(x + (size_t)e * pc.x_stride);
    unsigned tid = threadIdx.x, itid = tid & 15u, ix = tid >> 4;
    unsigned half_id = itid >> 3, local_id = itid & 7u, e_start = local_id * 4u, is = e_start >> 4;
    unsigned xvib = (half_id * 128u + e_start) >> 2, ngrp = blockDim.x >> 4;
    float sum = 0.0f;
    for (unsigned b = ix; b < bpr; b += ngrp) {
        const unsigned char* bb = arow + (size_t)b * 210u;
        float d = zinc_half_to_float((unsigned short)((unsigned)bb[208] | ((unsigned)bb[209] << 8)));
        const unsigned char* ql = bb + half_id * 64u;
        const unsigned char* qh = bb + 128u + half_id * 32u;
        const signed char* sc = (const signed char*)(bb + 192u + half_id * 8u);
        float ds0 = d * (float)sc[is], ds2 = d * (float)sc[is + 2], ds4 = d * (float)sc[is + 4], ds6 = d * (float)sc[is + 6];
        unsigned xb = (b * 256u) / 4u + xvib;
        float4 bx0 = xv[xb], bx32 = xv[xb + 8u], bx64 = xv[xb + 16u], bx96 = xv[xb + 24u];
        #pragma unroll
        for (unsigned li = 0; li < 4u; li++) {
            unsigned l = e_start + li, qllo = ql[l], qlhi = ql[l + 32u], qhv = qh[l];
            float q1 = (float)((qllo & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32.0f;
            float q2 = (float)((qlhi & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32.0f;
            float q3 = (float)((qllo >> 4) | (((qhv >> 4) & 3u) << 4)) - 32.0f;
            float q4 = (float)((qlhi >> 4) | (((qhv >> 6) & 3u) << 4)) - 32.0f;
            sum += ds0*q1*(&bx0.x)[li] + ds2*q2*(&bx32.x)[li] + ds4*q3*(&bx64.x)[li] + ds6*q4*(&bx96.x)[li];
        }
    }
    sum = zinc_block_reduce_sum(sum);
    if (tid == 0) y[(size_t)e * pc.M + row] = sum;
}

// Batched Q5_1 expert down-proj (gemma-26b MoE): one launch over all n_used
// experts, expert id read GPU-side. Same dequant as dmmv_q5_1; per-expert x is
// swiglu[e*x_stride..]; output slot-major y[e*M + row]. base unused (0).
extern "C" __global__ void dmmv_q5_1_experts(const unsigned char* a, const float* x, float* y, const unsigned* expert_ids, ExpertsPush pc) {
    unsigned g = blockIdx.x;
    unsigned e = g / pc.M;
    if (e >= pc.n_used) return;
    unsigned row = g - e * pc.M;
    unsigned bpr = pc.K >> 5;
    const unsigned char* arow = a + (size_t)expert_ids[e] * pc.slice + pc.base + (size_t)row * bpr * 24u;
    const float* xrow = x + (size_t)e * pc.x_stride;
    float sum = 0.0f;
    for (unsigned el = threadIdx.x; el < pc.K; el += blockDim.x) {
        unsigned blk = el >> 5, i = el & 31u;
        const unsigned char* blkp = arow + (size_t)blk * 24u;
        float d = zinc_half_to_float((unsigned short)((unsigned)blkp[0] | ((unsigned)blkp[1] << 8)));
        float m = zinc_half_to_float((unsigned short)((unsigned)blkp[2] | ((unsigned)blkp[3] << 8)));
        unsigned qh = (unsigned)blkp[4] | ((unsigned)blkp[5] << 8) | ((unsigned)blkp[6] << 16) | ((unsigned)blkp[7] << 24);
        const unsigned char* qs = blkp + 8;
        unsigned nib = (i < 16u) ? (unsigned)(qs[i] & 0xFu) : (unsigned)(qs[i - 16u] >> 4);
        unsigned q5 = nib | (((qh >> i) & 1u) << 4);
        sum += (d * (float)q5 + m) * xrow[el];
    }
    sum = zinc_block_reduce_sum(sum);
    if (threadIdx.x == 0) y[(size_t)e * pc.M + row] = sum;
}

// ---- FITQ routed experts (Qwen4: GGUF trunk + FITQ experts) -----------------
// A FITQ `packed` matrix stores W~ = R_out W R_in^-1 as 16x16 tiles of trellis
// code, so W x = R_out^-1(W~ R_in(x)) with R_b(v) = had_b(sigma ⊙ v) / sqrt(b)
// per b-block. These kernels take the format's A8 integer route (FITQ FORMAT
// §9.3): the rotated input is quantized once per vector to int8 with scale
// amax/127, each tile row reduces dot4(q u8, a s8), and the epilogue is
//   yt[r] = (256 acc - c256 suma) * amax/127 * unit * s_row[r] / 256.
// One device blob per layer holds every expert: FITQ_META_WORDS words of byte
// offsets and parameters per expert (src/model/fitq_experts.zig), then parts.
// Activation scales are float pairs: amax, then suma as int bits.
#define FITQ_META_WORDS 16u
#define FITQ_M_GU_STREAMS 0u
#define FITQ_M_GU_SROW 1u
#define FITQ_M_GU_OSIGN 2u
#define FITQ_M_GU_CODE 3u
#define FITQ_M_GU_UNIT 4u
#define FITQ_M_DN_STREAMS 5u
#define FITQ_M_DN_SROW 6u
#define FITQ_M_DN_OSIGN 7u
#define FITQ_M_DN_ISIGN 8u
#define FITQ_M_DN_CODE 9u
#define FITQ_M_DN_UNIT 10u
#define FITQ_NO_SIGNS 0xffffffffu

// FITQ experts load on ROCm only (loader_cuda.zig); the CUDA forms below keep
// this file compiling under NVRTC and are untested on NVIDIA hardware.
// RDNA's sudot4 takes the unsigned code bytes as they are. dp4a is
// signed x signed: bias the codes by -128 and add 128 * suma back per row.
#ifdef ZINC_ROCM
#define FITQ_U8_BIAS 0
__device__ __forceinline__ int zinc_fitq_dot4(unsigned q, int a, int acc) {
    return __builtin_amdgcn_sudot4(false, (int)q, true, a, acc, false);
}
#else
#define FITQ_U8_BIAS 128
__device__ __forceinline__ int zinc_fitq_dot4(unsigned q, int a, int acc) {
    return __dp4a((int)(q ^ 0x80808080u), a, acc);
}
#endif

// Sign i of a FITQ sign-bit part (little-endian u32 words: bit i of the stream).
__device__ __forceinline__ bool zinc_fitq_sign(const unsigned char* bits, unsigned i) {
    return (bits[i >> 3] >> (i & 7u)) & 1u;
}

// Word w of a sign part (bits 32w ... 32w + 31), or 0 for none. Lane l of a
// wave that holds values 32k + l tests bit l of word k: with a wave-uniform
// part these are scalar loads instead of a byte load per value.
__device__ __forceinline__ unsigned zinc_fitq_sign_word(const unsigned char* bits, unsigned w) {
    return bits ? ((const unsigned*)bits)[w] : 0u;
}
__device__ __forceinline__ float zinc_fitq_signed(float v, unsigned word, unsigned lane) {
    return ((word >> lane) & 1u) ? -v : v;
}

__device__ __forceinline__ unsigned zinc_fitq_k0(unsigned j) {
    return j == 0u ? 0xA4B0A0D3u : j == 1u ? 0x56A38BFBu : j == 2u ? 0x67BC822Du : 0xED744423u;
}
__device__ __forceinline__ unsigned zinc_fitq_k1(unsigned j) {
    return j == 0u ? 0xCA260199u : j == 1u ? 0xE0A3BAE7u : j == 2u ? 0x30541CA5u : 0x6764AA37u;
}

// The fine bits of step t (four values, one per byte) from a tile's fine words.
template <int FBITS>
__device__ __forceinline__ unsigned zinc_fitq_fine(const unsigned* wf, unsigned t) {
    if (FBITS == 2) return (wf[t >> 2] >> (2u * (t & 3u))) & 0x03030303u;
    if (FBITS == 4) {
        const unsigned u = wf[t >> 1];
        return (t & 1u) ? (u >> 4) & 0x0F0F0F0Fu : u & 0x0F0F0F0Fu;
    }
    const unsigned g = (t >> 3) * 3u;
    switch (t & 7u) {
        case 0: return wf[g] & 0x07070707u;
        case 1: return (wf[g] >> 3) & 0x07070707u;
        case 2: return wf[g + 1u] & 0x07070707u;
        case 3: return (wf[g + 1u] >> 3) & 0x07070707u;
        case 4: return wf[g + 2u] & 0x07070707u;
        case 5: return (wf[g + 2u] >> 3) & 0x07070707u;
        case 6: return ((wf[g] >> 6) & 0x03030303u) | ((wf[g + 1u] >> 4) & 0x04040404u);
        default: return ((wf[g + 1u] >> 7) & 0x01010101u) | ((wf[g + 2u] >> 5) & 0x06060606u);
    }
}

// The block's wave index as a wave-uniform value: the tile loops' control and
// tile addresses then stay scalar instead of costing 64-bit VALU math per load.
__device__ __forceinline__ unsigned zinc_fitq_wave() {
#ifdef ZINC_ROCM
    return __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
#else
    return threadIdx.x >> 5;
#endif
}

// Bits 32 - sh ... 63 - sh of the word pair (w0, w1), sh in {0, 8, 16, 24}:
// branch-free, so both words always load.
__device__ __forceinline__ unsigned zinc_fitq_window(unsigned w0, unsigned w1, unsigned sh) {
    return (unsigned)((((unsigned long long)w0 << 32) | w1) >> (32u - sh));
}

// Lane l decodes steps l and l + 32 of each tile: rows l/4 and 8 + l/4, the
// same four columns, so both share the K-multipliers and the activation word.
// Waves wv, wv + KS, ... of a block split the tile row's K tiles.
template <int FBITS, int SC, int DELTA, int W>
__device__ __forceinline__ void zinc_fitq_tiles(const unsigned* __restrict__ mat, unsigned tiles, const int* __restrict__ a4,
                                                unsigned wv, unsigned KS, unsigned l, int& acc0, int& acc1) {
    const unsigned s0 = l, s1 = l + 32u;
    const unsigned b0 = (s0 - 3u) & 63u, b1 = (s1 - 3u) & 63u;
    const unsigned a00 = b0 >> 2, a01 = (a00 + 1u) & 15u, a10 = b1 >> 2, a11 = (a10 + 1u) & 15u;
    const unsigned sh = (b0 & 3u) * 8u;
    const unsigned k0 = zinc_fitq_k0(l & 3u), k1 = zinc_fitq_k1(l & 3u);
    const int* ap = a4 + (l & 3u);
#pragma unroll 4
    for (unsigned j = wv; j < tiles; j += KS) {
        const unsigned* base = mat + (size_t)j * W;
        const unsigned w00 = base[a00], w01 = base[a01], w10 = base[a10], w11 = base[a11];
        const unsigned f0 = zinc_fitq_fine<FBITS>(base + 16, s0), f1 = zinc_fitq_fine<FBITS>(base + 16, s1);
        const unsigned x0 = zinc_fitq_window(w00, w01, sh);
        const unsigned x1 = zinc_fitq_window(w10, w11, sh);
        const unsigned m0 = x0 * k0, m1 = x1 * k0;
        const unsigned c0 = (m0 & 0x0F0F0F0Fu) + ((m0 >> 4) & 0x0F0F0F0Fu) + ((x0 * k1) & 0x0F0F0F0Fu);
        const unsigned c1 = (m1 & 0x0F0F0F0Fu) + ((m1 >> 4) & 0x0F0F0F0Fu) + ((x1 * k1) & 0x0F0F0F0Fu);
        const int av = ap[j * 4u];
        acc0 = zinc_fitq_dot4((unsigned)SC * c0 + (unsigned)DELTA * f0, av, acc0);
        acc1 = zinc_fitq_dot4((unsigned)SC * c1 + (unsigned)DELTA * f1, av, acc1);
    }
}

// One 256-thread block computes 8 / KS tile rows (16 rows each), tr0 onward,
// of one packed matrix (codes t4, t5, t6) against the int8 vector a (K values)
// with scale pair as, writing yt[tr*16 ... +15] in the rotated basis. KS waves
// split each tile row's K tiles; the integer sums are exact for any KS.
template <unsigned KS>
__device__ __forceinline__ void zinc_fitq_tile_rows(const unsigned char* layer, const unsigned* meta, unsigned streams_w, unsigned srow_w,
                                                    unsigned code_w, unsigned unit_w, unsigned tr0, unsigned K, const signed char* a,
                                                    const float* as, float* yt) {
    __shared__ int red[8][16];
    const unsigned l = threadIdx.x & 31u, wv = zinc_fitq_wave();
    const unsigned tiles = K >> 4, tr = tr0 + wv / KS, kw = wv % KS;
    const unsigned code = meta[code_w];
    const unsigned* mat = (const unsigned*)(layer + meta[streams_w]);
    const int* a4 = (const int*)a;
    int acc0 = 0, acc1 = 0, c256;
    if (code == 4u) {
        zinc_fitq_tiles<2, 1, 4, 32>(mat + (size_t)tr * tiles * 32u, tiles, a4, kw, KS, l, acc0, acc1);
        c256 = 7296;
    } else if (code == 5u) {
        zinc_fitq_tiles<3, 4, 7, 40>(mat + (size_t)tr * tiles * 40u, tiles, a4, kw, KS, l, acc0, acc1);
        c256 = 29312;
    } else {
        zinc_fitq_tiles<4, 4, 3, 48>(mat + (size_t)tr * tiles * 48u, tiles, a4, kw, KS, l, acc0, acc1);
        c256 = 28800;
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if ((l & 3u) == 0u) {
        red[wv][l >> 2] = acc0;
        red[wv][8u + (l >> 2)] = acc1;
    }
    __syncthreads();
    if (threadIdx.x < 16u * (8u / KS)) {
        const unsigned g = threadIdx.x >> 4, i = threadIdx.x & 15u;
        int acc = 0;
#pragma unroll
        for (unsigned w = 0; w < KS; ++w) acc += red[g * KS + w][i];
        const int suma = __float_as_int(as[1]);
        acc += FITQ_U8_BIAS * suma;
        const unsigned row = (tr0 + g) * 16u + i;
        const float s = zinc_half_to_float(((const unsigned short*)(layer + meta[srow_w]))[row]);
        yt[row] = (float)(256LL * acc - (long long)c256 * suma) * (as[0] / 127.f) * __uint_as_float(meta[unit_w]) * s * (1.f / 256.f);
    }
}

// In-place had_b over each b-block of s[0 .. n) (n, b powers of two; pairs
// (i, i + h) for h < b stay inside a block). Ends with a barrier.
__device__ __forceinline__ void zinc_fitq_fwht(float* s, unsigned n, unsigned b) {
    for (unsigned h = 1u; h < b; h <<= 1) {
        for (unsigned p = threadIdx.x; p < (n >> 1); p += blockDim.x) {
            const unsigned i0 = ((p & ~(h - 1u)) << 1) | (p & (h - 1u)), i1 = i0 + h;
            const float u = s[i0], v = s[i1];
            s[i0] = u + v;
            s[i1] = u - v;
        }
        __syncthreads();
    }
}

// had_b over NV values per lane, value lane + 32k in v[k], in blocks of b
// (b <= 32 * NV, unnormalized): stages h < 32 across lanes, then across k.
// The butterflies and their order match zinc_fitq_fwht, so results agree bit
// for bit.
// Lane ^ H's value: on ROCm a DPP row_xmask move within the 16-lane row, or
// permlanex16 across rows, instead of a ds_bpermute through LDS.
template <unsigned H>
__device__ __forceinline__ float zinc_fitq_xor(float v) {
#ifdef ZINC_ROCM
    if constexpr (H == 16u) return zinc_other_row(v);
    else return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x160 + H, 0xF, 0xF, false));
#else
    return __shfl_xor_sync(0xffffffffu, v, H);
#endif
}

template <unsigned H, unsigned NV>
__device__ __forceinline__ void zinc_fitq_had_lanes(float (&v)[NV], unsigned lane, unsigned b) {
    if (H < b) {
#pragma unroll
        for (unsigned k = 0; k < NV; ++k) {
            const float o = zinc_fitq_xor<H>(v[k]);
            v[k] = (lane & H) ? o - v[k] : v[k] + o;
        }
    }
}

template <unsigned NV>
__device__ __forceinline__ void zinc_fitq_wave_had(float (&v)[NV], unsigned lane, unsigned b) {
    zinc_fitq_had_lanes<1u>(v, lane, b);
    zinc_fitq_had_lanes<2u>(v, lane, b);
    zinc_fitq_had_lanes<4u>(v, lane, b);
    zinc_fitq_had_lanes<8u>(v, lane, b);
    zinc_fitq_had_lanes<16u>(v, lane, b);
#pragma unroll
    for (unsigned hk = 1u; hk < NV; hk <<= 1) {
        if (32u * hk < b) {
#pragma unroll
            for (unsigned k = 0; k < NV; ++k) {
                if ((k & hk) == 0u) {
                    const float a = v[k], c = v[k | hk];
                    v[k] = a + c;
                    v[k | hk] = a - c;
                }
            }
        }
    }
}

// Block-wide max and sum for 256 threads (8 waves); red holds 8 words.
__device__ __forceinline__ float zinc_fitq_block_max(float m, float* red) {
    for (unsigned o = 16u; o > 0u; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31u) == 0u) red[threadIdx.x >> 5] = m;
    __syncthreads();
    m = red[0];
#pragma unroll
    for (unsigned w = 1; w < 8u; ++w) m = fmaxf(m, red[w]);
    return m;
}

// Quantize s[0 .. n) (already rotated and scaled) to int8 with scale amax/127;
// writes a[0 .. n) and the scale pair. 256 threads.
__device__ __forceinline__ void zinc_fitq_quant(const float* s, unsigned n, signed char* a, float* as) {
    __shared__ float red_m[8];
    __shared__ int red_s[8];
    const unsigned tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    float m = 0.0f;
    for (unsigned i = tid; i < n; i += 256u) m = fmaxf(m, fabsf(s[i]));
    for (unsigned o = 16u; o > 0u; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0u) red_m[wid] = m;
    __syncthreads();
    m = red_m[0];
#pragma unroll
    for (unsigned w = 1; w < 8u; ++w) m = fmaxf(m, red_m[w]);
    const float amax = fmaxf(m, 1e-8f);
    const float sc = 127.0f / amax;
    int sum = 0;
    for (unsigned i = tid; i < n; i += 256u) {
        float v = rintf(s[i] * sc);
        v = fminf(fmaxf(v, -127.f), 127.f);
        a[i] = (signed char)v;
        sum += (int)v;
    }
    for (unsigned o = 16u; o > 0u; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0u) red_s[wid] = sum;
    __syncthreads();
    if (tid == 0u) {
        int t = 0;
#pragma unroll
        for (unsigned w = 0; w < 8u; ++w) t += red_s[w];
        as[0] = amax;
        as[1] = __int_as_float(t);
    }
}

// Inputs indexed by t0 + token (x, routing, y) belong to the caller's whole
// batch; the FITQ scratch (a, as, yt, sh_act, gate_scalar, sh_out) is local to
// the launch's tokens.
struct FitqRotPush { unsigned K, b, sign_off, t0; };

// R_in(x) quantized to int8, one vector per token: a[tok*K ...], as[tok*2 ...].
// sign_off is the byte offset of the sign bits in the layer blob, or
// FITQ_NO_SIGNS. K <= 4096. grid = (1, tokens), 256 threads.
extern "C" __global__ __launch_bounds__(256) void fitq_rot_quant(const float* x, const unsigned char* layer, signed char* a, float* as,
                                                                 FitqRotPush pc) {
    __shared__ float s[4096];
    const unsigned tok = blockIdx.y;
    x += (size_t)(pc.t0 + tok) * pc.K;
    const unsigned char* sg = pc.sign_off == FITQ_NO_SIGNS ? nullptr : layer + pc.sign_off;
    if (pc.K == 2048u) {
        // Registers: value lane + 32k + 256w of wave w in v[k] for the stages
        // h < 256; one transpose through LDS (lane + 32w + 256k) for the rest.
        __shared__ float red_m[8];
        __shared__ int red_s[8];
        const unsigned lane = threadIdx.x & 31u, wv = zinc_fitq_wave();
        float v[8];
#pragma unroll
        for (unsigned k = 0; k < 8u; ++k) v[k] = zinc_fitq_signed(x[lane + 32u * k + 256u * wv], zinc_fitq_sign_word(sg, k + 8u * wv), lane);
        zinc_fitq_wave_had<8>(v, lane, pc.b);
        bool tr = false;
        if (pc.b > 256u) {
#pragma unroll
            for (unsigned k = 0; k < 8u; ++k) s[lane + 32u * k + 256u * wv] = v[k];
            __syncthreads();
#pragma unroll
            for (unsigned k = 0; k < 8u; ++k) v[k] = s[lane + 32u * wv + 256u * k];
#pragma unroll
            for (unsigned hk = 1u; hk < 8u; hk <<= 1) {
                if (256u * hk < pc.b) {
#pragma unroll
                    for (unsigned k = 0; k < 8u; ++k) {
                        if ((k & hk) == 0u) {
                            const float a0 = v[k], c0 = v[k | hk];
                            v[k] = a0 + c0;
                            v[k | hk] = a0 - c0;
                        }
                    }
                }
            }
            tr = true;
        }
        const float inv = 1.0f / sqrtf((float)pc.b);
        float m = 0.0f;
#pragma unroll
        for (unsigned k = 0; k < 8u; ++k) {
            v[k] *= inv;
            m = fmaxf(m, fabsf(v[k]));
        }
        const float amax = fmaxf(zinc_fitq_block_max(m, red_m), 1e-8f);
        const float sc = 127.0f / amax;
        signed char* at = a + (size_t)tok * pc.K;
        int sum = 0;
#pragma unroll
        for (unsigned k = 0; k < 8u; ++k) {
            float q = rintf(v[k] * sc);
            q = fminf(fmaxf(q, -127.f), 127.f);
            at[tr ? lane + 32u * wv + 256u * k : lane + 32u * k + 256u * wv] = (signed char)q;
            sum += (int)q;
        }
        for (unsigned o = 16u; o > 0u; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if (lane == 0u) red_s[wv] = sum;
        __syncthreads();
        if (threadIdx.x == 0u) {
            int t = 0;
#pragma unroll
            for (unsigned w = 0; w < 8u; ++w) t += red_s[w];
            as[tok * 2u] = amax;
            as[tok * 2u + 1u] = __int_as_float(t);
        }
        return;
    }
    for (unsigned i = threadIdx.x; i < pc.K; i += 256u) s[i] = (sg && zinc_fitq_sign(sg, i)) ? -x[i] : x[i];
    __syncthreads();
    zinc_fitq_fwht(s, pc.K, pc.b);
    const float inv = 1.0f / sqrtf((float)pc.b);
    for (unsigned i = threadIdx.x; i < pc.K; i += 256u) s[i] *= inv;
    __syncthreads();
    zinc_fitq_quant(s, pc.K, a + (size_t)tok * pc.K, as + tok * 2u);
}

// N rows (gate then up) per routed expert, K inputs; sh_rows is the Q8_0
// shared expert's width (0 for none).
struct FitqGuPush { unsigned N, K, n_used, sh_rows, t0, ks; };

// Routed gate/up in the rotated basis: yt[(tok*n_used + e)*N + row] for slot e
// (expert routing[e]); blocks past the routed tiles compute the Q8_0 shared
// expert's SwiGLU into sh_act[tok*sh_rows ...] (one wave per row, f32 x) and,
// from one more wave, gate_scalar[tok] = sh_gi . x.
// grid = (n_used * N/16 * ks/8 + ceil((sh_rows + 1) / 8) if sh_rows else 0, tokens).
extern "C" __global__ __launch_bounds__(256) void fitq_experts_gu(const unsigned char* layer, const signed char* a, const float* as, float* yt,
                                                                  const unsigned* routing, const float* x, const unsigned char* sh_gate,
                                                                  const unsigned char* sh_up, const float* sh_gi, float* sh_act,
                                                                  float* gate_scalar, FitqGuPush pc) {
    const unsigned tok = blockIdx.y;
    // Routed blocks hold 8 / ks tile rows of one slot (ks = 2, 4 or 8).
    const unsigned tiles_n = pc.N >> 4, trb = 8u / pc.ks, routed = pc.n_used * tiles_n / trb;
    routing += (size_t)(pc.t0 + tok) * 2u * pc.n_used;
    if (blockIdx.x < routed) {
        const unsigned e = blockIdx.x * trb / tiles_n, tr0 = blockIdx.x * trb - e * tiles_n;
        const unsigned* meta = (const unsigned*)layer + (size_t)routing[e] * FITQ_META_WORDS;
        const signed char* av = a + (size_t)tok * pc.K;
        float* out = yt + ((size_t)tok * pc.n_used + e) * pc.N;
        if (pc.ks == 2u)
            zinc_fitq_tile_rows<2>(layer, meta, FITQ_M_GU_STREAMS, FITQ_M_GU_SROW, FITQ_M_GU_CODE, FITQ_M_GU_UNIT, tr0, pc.K, av, as + tok * 2u, out);
        else if (pc.ks == 4u)
            zinc_fitq_tile_rows<4>(layer, meta, FITQ_M_GU_STREAMS, FITQ_M_GU_SROW, FITQ_M_GU_CODE, FITQ_M_GU_UNIT, tr0, pc.K, av, as + tok * 2u, out);
        else
            zinc_fitq_tile_rows<8>(layer, meta, FITQ_M_GU_STREAMS, FITQ_M_GU_SROW, FITQ_M_GU_CODE, FITQ_M_GU_UNIT, tr0, pc.K, av, as + tok * 2u, out);
        return;
    }
    const unsigned lane = threadIdx.x & 31u;
    const unsigned g = (blockIdx.x - routed) * 8u + (threadIdx.x >> 5);
    x += (size_t)(pc.t0 + tok) * pc.K;
    if (g < pc.sh_rows) {
        const size_t off = (size_t)g * (pc.K >> 5) * 34u;
        float sg = zinc_q8_0_wave_part(sh_gate + off, x, pc.K >> 5, lane);
        float su = zinc_q8_0_wave_part(sh_up + off, x, pc.K >> 5, lane);
        sg = zinc_warp_reduce_sum(sg);
        su = zinc_warp_reduce_sum(su);
        if (lane == 0u) sh_act[(size_t)tok * pc.sh_rows + g] = (sg / (1.0f + expf(-sg))) * su;
    } else if (g == pc.sh_rows) {
        float sg = 0.0f;
        for (unsigned k = lane * 4u; k < pc.K; k += 128u) {
            const float4 w = *(const float4*)(sh_gi + k), v = *(const float4*)(x + k);
            sg += w.x * v.x + w.y * v.y + w.z * v.z + w.w * v.w;
        }
        sg = zinc_warp_reduce_sum(sg);
        if (lane == 0u) gate_scalar[tok] = sg;
    }
}

// N_gu = 2 * K_dn gate/up rows with output rotation b_out; the down input has
// K_dn values with rotation b_in. N_gu <= 2048.
struct FitqPrepPush { unsigned N_gu, K_dn, n_used, b_out, b_in, t0; };

// Per routed slot: y = R_out^-1(yt) of gate/up, act = silu(gate) * up, then
// R_in(act) of the slot's down matrix quantized to int8:
// da[(tok*n_used + e)*K_dn ...], ds[(tok*n_used + e)*2 ...].
// grid = (n_used, tokens), 256 threads.
extern "C" __global__ __launch_bounds__(256) void fitq_experts_down_prep(const unsigned char* layer, const float* yt, const unsigned* routing,
                                                                         signed char* da, float* ds, FitqPrepPush pc) {
    __shared__ float s[2048];
    __shared__ float act[1024];
    const unsigned tok = blockIdx.y, e = blockIdx.x;
    const unsigned slot = tok * pc.n_used + e;
    routing += (size_t)(pc.t0 + tok) * 2u * pc.n_used;
    const unsigned* meta = (const unsigned*)layer + (size_t)routing[e] * FITQ_META_WORDS;
    yt += (size_t)slot * pc.N_gu;
    for (unsigned i = threadIdx.x; i < pc.N_gu; i += 256u) s[i] = yt[i];
    __syncthreads();
    zinc_fitq_fwht(s, pc.N_gu, pc.b_out);
    const float inv_out = 1.0f / sqrtf((float)pc.b_out);
    const unsigned char* osg = meta[FITQ_M_GU_OSIGN] == FITQ_NO_SIGNS ? nullptr : layer + meta[FITQ_M_GU_OSIGN];
    const unsigned char* isg = meta[FITQ_M_DN_ISIGN] == FITQ_NO_SIGNS ? nullptr : layer + meta[FITQ_M_DN_ISIGN];
    for (unsigned j = threadIdx.x; j < pc.K_dn; j += 256u) {
        float gv = s[j] * inv_out, uv = s[pc.K_dn + j] * inv_out;
        if (osg && zinc_fitq_sign(osg, j)) gv = -gv;
        if (osg && zinc_fitq_sign(osg, pc.K_dn + j)) uv = -uv;
        const float v = (gv / (1.0f + expf(-gv))) * uv;
        act[j] = (isg && zinc_fitq_sign(isg, j)) ? -v : v;
    }
    __syncthreads();
    zinc_fitq_fwht(act, pc.K_dn, pc.b_in);
    const float inv_in = 1.0f / sqrtf((float)pc.b_in);
    for (unsigned j = threadIdx.x; j < pc.K_dn; j += 256u) act[j] *= inv_in;
    __syncthreads();
    zinc_fitq_quant(act, pc.K_dn, da + (size_t)slot * pc.K_dn, ds + slot * 2u);
}

// fitq_experts_down_prep with one wave per routed slot, for N_gu = 1024,
// K_dn = 512 and b_out, b_in <= 512: gate/up rows lane + 32k in g[k], u[k]
// and the activation in act[k], all in registers; same results bit for bit.
// grid = (ceil(n_used * 32 / threads), tokens): one-wave blocks put a decode
// token's slots on separate CUs.
extern "C" __global__ __launch_bounds__(256) void fitq_experts_down_prep_w(const unsigned char* layer, const float* yt, const unsigned* routing,
                                                                           signed char* da, float* ds, FitqPrepPush pc) {
    const unsigned lane = threadIdx.x & 31u, e = blockIdx.x * (blockDim.x >> 5) + zinc_fitq_wave();
    if (e >= pc.n_used) return;
    const unsigned tok = blockIdx.y, slot = tok * pc.n_used + e;
    routing += (size_t)(pc.t0 + tok) * 2u * pc.n_used;
    const unsigned* meta = (const unsigned*)layer + (size_t)routing[e] * FITQ_META_WORDS;
    yt += (size_t)slot * 1024u;
    float g[16], u[16];
#pragma unroll
    for (unsigned k = 0; k < 16u; ++k) {
        g[k] = yt[lane + 32u * k];
        u[k] = yt[512u + lane + 32u * k];
    }
    zinc_fitq_wave_had<16>(g, lane, pc.b_out);
    zinc_fitq_wave_had<16>(u, lane, pc.b_out);
    const float inv_out = 1.0f / sqrtf((float)pc.b_out);
    const unsigned char* osg = meta[FITQ_M_GU_OSIGN] == FITQ_NO_SIGNS ? nullptr : layer + meta[FITQ_M_GU_OSIGN];
    const unsigned char* isg = meta[FITQ_M_DN_ISIGN] == FITQ_NO_SIGNS ? nullptr : layer + meta[FITQ_M_DN_ISIGN];
    float act[16];
#pragma unroll
    for (unsigned k = 0; k < 16u; ++k) {
        const float gv = zinc_fitq_signed(g[k] * inv_out, zinc_fitq_sign_word(osg, k), lane);
        const float uv = zinc_fitq_signed(u[k] * inv_out, zinc_fitq_sign_word(osg, 16u + k), lane);
        act[k] = zinc_fitq_signed((gv / (1.0f + expf(-gv))) * uv, zinc_fitq_sign_word(isg, k), lane);
    }
    zinc_fitq_wave_had<16>(act, lane, pc.b_in);
    const float inv_in = 1.0f / sqrtf((float)pc.b_in);
    float m = 0.0f;
#pragma unroll
    for (unsigned k = 0; k < 16u; ++k) {
        act[k] *= inv_in;
        m = fmaxf(m, fabsf(act[k]));
    }
    for (unsigned o = 16u; o > 0u; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float amax = fmaxf(m, 1e-8f);
    const float sc = 127.0f / amax;
    signed char* at = da + (size_t)slot * 512u;
    int sum = 0;
#pragma unroll
    for (unsigned k = 0; k < 16u; ++k) {
        float q = rintf(act[k] * sc);
        q = fminf(fmaxf(q, -127.f), 127.f);
        at[lane + 32u * k] = (signed char)q;
        sum += (int)q;
    }
    for (unsigned o = 16u; o > 0u; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0u) {
        ds[slot * 2u] = amax;
        ds[slot * 2u + 1u] = __int_as_float(sum);
    }
}

// N output rows per routed expert, K inputs; sh_K is the Q8_0 shared down's
// width (0 for none).
struct FitqDownPush { unsigned N, K, n_used, sh_K, t0, ks; };

// Routed down in the rotated basis: yt[(tok*n_used + e)*N + row]. Blocks past
// the routed tiles compute sh_out[tok*N + row] =
// sigmoid(gate_scalar[tok]) * (sh_down[row] . sh_act[tok*sh_K ...]), one wave
// per row. grid = (n_used * N/16 * ks/8 + (sh_K ? N/8 : 0), tokens), 256 threads.
extern "C" __global__ __launch_bounds__(256) void fitq_experts_down(const unsigned char* layer, const signed char* da, const float* ds, float* yt,
                                                                    const unsigned* routing, const float* sh_act,
                                                                    const unsigned char* sh_down, const float* gate_scalar, float* sh_out,
                                                                    FitqDownPush pc) {
    const unsigned tok = blockIdx.y;
    const unsigned tiles_n = pc.N >> 4, trb = 8u / pc.ks, routed = pc.n_used * tiles_n / trb;
    if (blockIdx.x < routed) {
        routing += (size_t)(pc.t0 + tok) * 2u * pc.n_used;
        const unsigned e = blockIdx.x * trb / tiles_n, tr0 = blockIdx.x * trb - e * tiles_n;
        const unsigned slot = tok * pc.n_used + e;
        const unsigned* meta = (const unsigned*)layer + (size_t)routing[e] * FITQ_META_WORDS;
        const signed char* av = da + (size_t)slot * pc.K;
        float* out = yt + (size_t)slot * pc.N;
        if (pc.ks == 2u)
            zinc_fitq_tile_rows<2>(layer, meta, FITQ_M_DN_STREAMS, FITQ_M_DN_SROW, FITQ_M_DN_CODE, FITQ_M_DN_UNIT, tr0, pc.K, av, ds + slot * 2u, out);
        else if (pc.ks == 4u)
            zinc_fitq_tile_rows<4>(layer, meta, FITQ_M_DN_STREAMS, FITQ_M_DN_SROW, FITQ_M_DN_CODE, FITQ_M_DN_UNIT, tr0, pc.K, av, ds + slot * 2u, out);
        else
            zinc_fitq_tile_rows<8>(layer, meta, FITQ_M_DN_STREAMS, FITQ_M_DN_SROW, FITQ_M_DN_CODE, FITQ_M_DN_UNIT, tr0, pc.K, av, ds + slot * 2u, out);
        return;
    }
    const unsigned lane = threadIdx.x & 31u;
    const unsigned row = (blockIdx.x - routed) * 8u + (threadIdx.x >> 5);
    if (row >= pc.N) return;
    const unsigned nblk = pc.sh_K >> 5;
    float sh = zinc_q8_0_wave_part(sh_down + (size_t)row * nblk * 34u, sh_act + (size_t)tok * pc.sh_K, nblk, lane);
    sh = zinc_warp_reduce_sum(sh);
    if (lane == 0u) sh_out[(size_t)tok * pc.N + row] = (1.0f / (1.0f + expf(-gate_scalar[tok]))) * sh;
}

// N output rows with output rotation b (b <= 128, N % 128 == 0).
struct FitqSumPush { unsigned N, n_used, b, has_sh, t0; };

// y[t0 + tok][row] += sum_e w_e * R_out^-1(yt_e)[row] (+ sh_out[tok][row]),
// summed in slot order. Wave w applies the output rotation of slots w, w + 8,
// ... to one 128-row block in registers; the rotated slots meet in LDS.
// n_used <= 32. grid = (N / 128, tokens), 256 threads.
extern "C" __global__ __launch_bounds__(256) void fitq_experts_sum(const unsigned char* layer, const float* yt, const unsigned* routing,
                                                                   const float* sh_out, float* y, FitqSumPush pc) {
    __shared__ float part[32][128];
    const unsigned tok = blockIdx.y, lane = threadIdx.x & 31u, base = blockIdx.x * 128u;
    routing += (size_t)(pc.t0 + tok) * 2u * pc.n_used;
    const float inv = 1.0f / sqrtf((float)pc.b);
    for (unsigned e = zinc_fitq_wave(); e < pc.n_used; e += 8u) {
        const unsigned osg = ((const unsigned*)layer)[(size_t)routing[e] * FITQ_META_WORDS + FITQ_M_DN_OSIGN];
        const unsigned char* sg = osg == FITQ_NO_SIGNS ? nullptr : layer + osg;
        const float* src = yt + ((size_t)tok * pc.n_used + e) * pc.N + base;
        float v[4];
#pragma unroll
        for (unsigned k = 0; k < 4u; ++k) v[k] = src[lane + 32u * k];
        zinc_fitq_wave_had<4>(v, lane, pc.b);
#pragma unroll
        for (unsigned k = 0; k < 4u; ++k) part[e][lane + 32u * k] = zinc_fitq_signed(v[k] * inv, zinc_fitq_sign_word(sg, (base >> 5) + k), lane);
    }
    __syncthreads();
    if (threadIdx.x < 128u) {
        float acc = 0.0f;
        for (unsigned e = 0; e < pc.n_used; ++e) acc = fmaf(__uint_as_float(routing[pc.n_used + e]), part[e][threadIdx.x], acc);
        const unsigned row = base + threadIdx.x;
        if (pc.has_sh != 0u) acc += sh_out[(size_t)tok * pc.N + row];
        y[(size_t)(pc.t0 + tok) * pc.N + row] += acc;
    }
}

// Prefill: routed tiles grouped by expert. build_expert_order_padded_16 pads
// each expert's (token, slot) routes to 16 and tags every 16-route tile with
// its expert; one 256-thread block computes 16 weight rows (tile row
// blockIdx.x) for the 16 routes of tile blockIdx.y, so each weight tile is
// decoded once per 16 routes. Route activations come from a[v*K ...] with
// v = token (per_route == 0, the gate/up input) or token*n_used + slot (the
// down input); the output goes to yt[(token*n_used + slot)*N + row].
struct FitqGroupPush { unsigned N, K, n_used, per_route, down; };

#ifndef ZINC_ROCM
template <int FBITS, int SC, int DELTA, int W>
__device__ __forceinline__ void zinc_fitq_tiles16(const unsigned* __restrict__ mat, unsigned tiles, const int* sa, unsigned kw,
                                                  unsigned wv, unsigned l, int (&acc0)[16], int (&acc1)[16]) {
    const unsigned s0 = l, s1 = l + 32u;
    const unsigned b0 = (s0 - 3u) & 63u, b1 = (s1 - 3u) & 63u;
    const unsigned a00 = b0 >> 2, a01 = (a00 + 1u) & 15u, a10 = b1 >> 2, a11 = (a10 + 1u) & 15u;
    const unsigned sh = (b0 & 3u) * 8u;
    const unsigned k0 = zinc_fitq_k0(l & 3u), k1 = zinc_fitq_k1(l & 3u);
    const int* ap = sa + (l & 3u);
    for (unsigned j = wv; j < tiles; j += 8u) {
        const unsigned* base = mat + (size_t)j * W;
        const unsigned w00 = base[a00], w01 = base[a01], w10 = base[a10], w11 = base[a11];
        const unsigned f0 = zinc_fitq_fine<FBITS>(base + 16, s0), f1 = zinc_fitq_fine<FBITS>(base + 16, s1);
        const unsigned x0 = zinc_fitq_window(w00, w01, sh);
        const unsigned x1 = zinc_fitq_window(w10, w11, sh);
        const unsigned m0 = x0 * k0, m1 = x1 * k0;
        const unsigned q0 = (unsigned)SC * ((m0 & 0x0F0F0F0Fu) + ((m0 >> 4) & 0x0F0F0F0Fu) + ((x0 * k1) & 0x0F0F0F0Fu)) + (unsigned)DELTA * f0;
        const unsigned q1 = (unsigned)SC * ((m1 & 0x0F0F0F0Fu) + ((m1 >> 4) & 0x0F0F0F0Fu) + ((x1 * k1) & 0x0F0F0F0Fu)) + (unsigned)DELTA * f1;
#pragma unroll
        for (unsigned r = 0; r < 16u; ++r) {
            const int av = ap[r * kw + j * 4u];
            acc0[r] = zinc_fitq_dot4(q0, av, acc0[r]);
            acc1[r] = zinc_fitq_dot4(q1, av, acc1[r]);
        }
    }
}

// Tile rows blockIdx.x * 8 ... + 7 in turn. grid = (ceil(N / 128), max_tiles),
// 256 threads; K <= 2048.
extern "C" __global__ __launch_bounds__(256) void fitq_experts_grouped(const unsigned char* layer, const signed char* a, const float* as, float* yt,
                                                                       const unsigned* order, const unsigned* tile_expert, FitqGroupPush pc) {
    __shared__ int sa[16 * 512];
    __shared__ int red[8][16][17];
    __shared__ unsigned route[16];
    const unsigned E = tile_expert[blockIdx.y];
    if (E == 0xFFFFFFFFu) return;
    const unsigned tid = threadIdx.x, l = tid & 31u, wv = zinc_fitq_wave();
    const unsigned kw = pc.K >> 2;
    if (tid < 16u) route[tid] = order[blockIdx.y * 16u + tid];
    __syncthreads();
    for (unsigned i = tid; i < 16u * kw; i += 256u) {
        const unsigned r = i / kw, w = i - r * kw, p = route[r];
        int v = 0;
        if (p != 0xFFFFFFFFu) {
            const unsigned t = p >> 16, slot = p & 0xFFFFu;
            const unsigned vec = pc.per_route ? t * pc.n_used + slot : t;
            v = ((const int*)(a + (size_t)vec * pc.K))[w];
        }
        sa[i] = v;
    }
    __syncthreads();
    const unsigned* meta = (const unsigned*)layer + (size_t)E * FITQ_META_WORDS;
    const unsigned code = meta[pc.down ? FITQ_M_DN_CODE : FITQ_M_GU_CODE];
    const unsigned* mat = (const unsigned*)(layer + meta[pc.down ? FITQ_M_DN_STREAMS : FITQ_M_GU_STREAMS]);
    const unsigned tiles = pc.K >> 4;
    const unsigned tr_end = min(blockIdx.x * 8u + 8u, pc.N >> 4);
    for (unsigned tr = blockIdx.x * 8u; tr < tr_end; ++tr) {
        int acc0[16], acc1[16];
#pragma unroll
        for (unsigned r = 0; r < 16u; ++r) acc0[r] = acc1[r] = 0;
        int c256;
        if (code == 4u) {
            zinc_fitq_tiles16<2, 1, 4, 32>(mat + (size_t)tr * tiles * 32u, tiles, sa, kw, wv, l, acc0, acc1);
            c256 = 7296;
        } else if (code == 5u) {
            zinc_fitq_tiles16<3, 4, 7, 40>(mat + (size_t)tr * tiles * 40u, tiles, sa, kw, wv, l, acc0, acc1);
            c256 = 29312;
        } else {
            zinc_fitq_tiles16<4, 4, 3, 48>(mat + (size_t)tr * tiles * 48u, tiles, sa, kw, wv, l, acc0, acc1);
            c256 = 28800;
        }
#pragma unroll
        for (unsigned r = 0; r < 16u; ++r) {
            acc0[r] += __shfl_xor_sync(0xffffffffu, acc0[r], 1);
            acc0[r] += __shfl_xor_sync(0xffffffffu, acc0[r], 2);
            acc1[r] += __shfl_xor_sync(0xffffffffu, acc1[r], 1);
            acc1[r] += __shfl_xor_sync(0xffffffffu, acc1[r], 2);
            if ((l & 3u) == 0u) {
                red[wv][l >> 2][r] = acc0[r];
                red[wv][8u + (l >> 2)][r] = acc1[r];
            }
        }
        __syncthreads();
        const unsigned row = tid & 15u, r = tid >> 4, p = route[r];
        if (p != 0xFFFFFFFFu) {
            int acc = 0;
#pragma unroll
            for (unsigned w = 0; w < 8u; ++w) acc += red[w][row][r];
            const unsigned t = p >> 16, slot = p & 0xFFFFu, rt = t * pc.n_used + slot;
            const float* sc = as + (size_t)(pc.per_route ? rt : t) * 2u;
            const int suma = __float_as_int(sc[1]);
            acc += FITQ_U8_BIAS * suma;
            const unsigned orow = tr * 16u + row;
            const float s = zinc_half_to_float(((const unsigned short*)(layer + meta[pc.down ? FITQ_M_DN_SROW : FITQ_M_GU_SROW]))[orow]);
            const float unit = __uint_as_float(meta[pc.down ? FITQ_M_DN_UNIT : FITQ_M_GU_UNIT]);
            yt[(size_t)rt * pc.N + orow] = (float)(256LL * acc - (long long)c256 * suma) * (sc[0] / 127.f) * unit * s * (1.f / 256.f);
        }
        __syncthreads();
    }
}
#elif !defined(ZINC_INTEL) // rocWMMA fitq expert GEMM: not built for Intel
// gfx12: one v_wmma_i32_16x16x16_iu8 per tile. Step s of a tile is row s/4,
// activation word s%4, so lane L decodes steps 4*(L&15) + 2*(L>>4) and the
// next one: row L&15's words 2*(L>>4) and +1, its A fragment (unsigned
// codes). Its B fragment is route L&15's same two activation words (signed),
// and the accumulator holds route L&15, rows 8*(L>>4) ... +7. Integer sums are
// exact, so this matches the dot4 form bit for bit. The routes' activations
// sit in LDS as 8-byte pairs, pair-major (pair m of route r at m*16 + r): a
// wave's 32 fragment loads are 256 contiguous bytes.
typedef int zinc_fitq_i32x2 __attribute__((__vector_size__(2 * sizeof(int))));
typedef int zinc_fitq_i32x8 __attribute__((__vector_size__(8 * sizeof(int))));

template <int FBITS, int SC, int DELTA>
__device__ __forceinline__ unsigned zinc_fitq_step(const unsigned* base, unsigned s, unsigned a0, unsigned a1, unsigned sh, unsigned k0,
                                                   unsigned k1) {
    const unsigned w0 = base[a0], w1 = base[a1];
    const unsigned x = zinc_fitq_window(w0, w1, sh);
    const unsigned m = x * k0;
    const unsigned c = (m & 0x0F0F0F0Fu) + ((m >> 4) & 0x0F0F0F0Fu) + ((x * k1) & 0x0F0F0F0Fu);
    return (unsigned)SC * c + (unsigned)DELTA * zinc_fitq_fine<FBITS>(base + 16, s);
}

template <int FBITS, int SC, int DELTA, int W>
__device__ __forceinline__ void zinc_fitq_wmma_tiles(const unsigned* __restrict__ mat, unsigned tiles, const zinc_fitq_i32x2* sa2,
                                                     unsigned L, zinc_fitq_i32x8& c) {
    const unsigned R = L & 15u, h = L >> 4;
    const unsigned sA = 4u * R + 2u * h, sB = sA + 1u;
    const unsigned bA = (sA - 3u) & 63u, bB = (sB - 3u) & 63u;
    const unsigned aA0 = bA >> 2, aA1 = (aA0 + 1u) & 15u, aB0 = bB >> 2, aB1 = (aB0 + 1u) & 15u;
    const unsigned shA = (bA & 3u) * 8u, shB = (bB & 3u) * 8u;
    const unsigned kA0 = zinc_fitq_k0(sA & 3u), kA1 = zinc_fitq_k1(sA & 3u);
    const unsigned kB0 = zinc_fitq_k0(sB & 3u), kB1 = zinc_fitq_k1(sB & 3u);
#pragma unroll 4
    for (unsigned j = 0; j < tiles; ++j) {
        const unsigned* base = mat + (size_t)j * W;
        zinc_fitq_i32x2 A;
        A[0] = (int)zinc_fitq_step<FBITS, SC, DELTA>(base, sA, aA0, aA1, shA, kA0, kA1);
        A[1] = (int)zinc_fitq_step<FBITS, SC, DELTA>(base, sB, aB0, aB1, shB, kB0, kB1);
        const zinc_fitq_i32x2 B = sa2[(2u * j + h) * 16u + R];
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, A, true, B, c, false);
    }
}

// Wave w of a block takes tile row blockIdx.x * 8 + w across all K tiles, so
// the 16 routes' activations load once per 8 tile rows and no cross-wave sum
// is needed: lane L ends with route L&15's rows 8*(L>>4) ... +7.
// grid = (ceil(N / 128), max_tiles), 256 threads; K <= 2048.
extern "C" __global__ __launch_bounds__(256) void fitq_experts_grouped(const unsigned char* layer, const signed char* a, const float* as, float* yt,
                                                                       const unsigned* order, const unsigned* tile_expert, FitqGroupPush pc) {
    __shared__ __align__(16) zinc_fitq_i32x2 sa2[16u * 256u];
    const unsigned E = tile_expert[blockIdx.y];
    if (E == 0xFFFFFFFFu) return;
    const unsigned tid = threadIdx.x, L = tid & 31u;
    {
        // Thread tid copies 16-byte chunks tid >> 4, + 16, ... of route tid & 15.
        const unsigned r = tid & 15u, p = order[blockIdx.y * 16u + r];
        const int4* src = nullptr;
        if (p != 0xFFFFFFFFu) {
            const unsigned t = p >> 16, slot = p & 0xFFFFu;
            src = (const int4*)(a + (size_t)(pc.per_route ? t * pc.n_used + slot : t) * pc.K);
        }
        for (unsigned q = tid >> 4; q < (pc.K >> 4); q += 16u) {
            const int4 v = src ? src[q] : make_int4(0, 0, 0, 0);
            const zinc_fitq_i32x2 lo = {v.x, v.y}, hi = {v.z, v.w};
            sa2[(2u * q) * 16u + r] = lo;
            sa2[(2u * q + 1u) * 16u + r] = hi;
        }
    }
    __syncthreads();
    const unsigned tr = blockIdx.x * 8u + zinc_fitq_wave();
    if (tr >= (pc.N >> 4)) return;
    const unsigned* meta = (const unsigned*)layer + (size_t)E * FITQ_META_WORDS;
    const unsigned code = meta[pc.down ? FITQ_M_DN_CODE : FITQ_M_GU_CODE];
    const unsigned* mat = (const unsigned*)(layer + meta[pc.down ? FITQ_M_DN_STREAMS : FITQ_M_GU_STREAMS]);
    const unsigned tiles = pc.K >> 4;
    zinc_fitq_i32x8 c = {};
    int c256;
    if (code == 4u) {
        zinc_fitq_wmma_tiles<2, 1, 4, 32>(mat + (size_t)tr * tiles * 32u, tiles, sa2, L, c);
        c256 = 7296;
    } else if (code == 5u) {
        zinc_fitq_wmma_tiles<3, 4, 7, 40>(mat + (size_t)tr * tiles * 40u, tiles, sa2, L, c);
        c256 = 29312;
    } else {
        zinc_fitq_wmma_tiles<4, 4, 3, 48>(mat + (size_t)tr * tiles * 48u, tiles, sa2, L, c);
        c256 = 28800;
    }
    const unsigned p = order[blockIdx.y * 16u + (L & 15u)];
    if (p == 0xFFFFFFFFu) return;
    const unsigned t = p >> 16, slot = p & 0xFFFFu, rt = t * pc.n_used + slot;
    const float* sc = as + (size_t)(pc.per_route ? rt : t) * 2u;
    const int suma = __float_as_int(sc[1]);
    const float scale = sc[0] / 127.f, unit = __uint_as_float(meta[pc.down ? FITQ_M_DN_UNIT : FITQ_M_GU_UNIT]);
    const unsigned row0 = tr * 16u + 8u * (L >> 4);
    const unsigned short* srow = (const unsigned short*)(layer + meta[pc.down ? FITQ_M_DN_SROW : FITQ_M_GU_SROW]) + row0;
    float* out = yt + (size_t)rt * pc.N + row0;
#pragma unroll
    for (unsigned i = 0; i < 8u; ++i)
        out[i] = (float)(256LL * c[i] - (long long)c256 * suma) * scale * unit * zinc_half_to_float(srow[i]) * (1.f / 256.f);
}
#endif

// ---- token-batched routed-expert matvecs (gemma-26b MoE prefill) -------------
// Effort 24 cycle 8: process ALL T prompt tokens' routed experts in ONE launch
// (grid.y = T) instead of looping the single-token dmmv_*_experts kernels. Each
// (token t, expert-slot e, row) block reads token t's router row
// (expert_ids[t*routing_stride + e]), token t's input slice (x + t*x_tok_stride,
// per-expert e*x_stride) and writes token t's output slice (y + t*y_tok_stride,
// per-expert e*M). The per-block dequant + zinc_block_reduce_sum is byte-for-byte
// the single-token kernel's, so these are bit-identical to looping the per-token
// dmmv_q4k_experts/dmmv_q5_1_experts over t — only the launch is batched.
struct ExpertsBatchPush { unsigned M, K, slice, x_stride, n_used, base, routing_stride, x_tok_stride, y_tok_stride; };

extern "C" __global__ void dmmv_q4k_experts_batched(const unsigned* a_u32, const float* x, float* y, const unsigned* expert_ids, ExpertsBatchPush pc) {
    unsigned t = blockIdx.y;
    unsigned g = blockIdx.x;
    unsigned e = g / pc.M;
    if (e >= pc.n_used) return;
    unsigned row = g - e * pc.M;
    unsigned bpr = pc.K >> 8;
    unsigned a_base = ((expert_ids[(size_t)t * pc.routing_stride + e] * pc.slice + pc.base) >> 2) + row * bpr * 36u;
    const float4* xv = (const float4*)(x + (size_t)t * pc.x_tok_stride + (size_t)e * pc.x_stride);
    unsigned tid = threadIdx.x, itid = tid & 15u, grp = tid >> 4;
    unsigned il = itid >> 2, ir = itid & 3u, v_im = il >> 1, v_in = il & 1u;
    unsigned l0 = 4u * (2u * ir + v_in);
    unsigned q_off = 32u * v_im + l0, y_loc = 64u * v_im + l0, shift = v_im * 16u;
    unsigned ngrp = blockDim.x >> 4;
    float sum = 0.0f;
    for (unsigned i = grp; i < bpr; i += ngrp) {
        unsigned blk = a_base + i * 36u;
        unsigned dd = a_u32[blk];
        float d = zinc_half_to_float((unsigned short)(dd & 0xFFFF));
        float dm = zinc_half_to_float((unsigned short)(dd >> 16));
        unsigned sc0 = a_u32[blk + 1u], sc1 = a_u32[blk + 2u], sc2 = a_u32[blk + 3u];
        unsigned qs0 = a_u32[blk + 4u + (q_off >> 2)], qs1 = a_u32[blk + 4u + (q_off >> 2) + 16u];
        unsigned bidx = (i * 256u + y_loc) >> 2, bidx2 = (i * 256u + y_loc + 128u) >> 2;
        float4 by0 = xv[bidx], by1 = xv[bidx + 8u], by2 = xv[bidx2], by3 = xv[bidx2 + 8u];
        unsigned s0 = sc0 >> shift, s1 = sc1 >> shift, s2 = sc2 >> shift;
        float f0 = d * (float)(s0 & 0x3Fu), b0 = dm * (float)(s1 & 0x3Fu);
        float f1 = d * (float)((s0 >> 8) & 0x3Fu), b1 = dm * (float)((s1 >> 8) & 0x3Fu);
        float f2 = d * (float)((s2 & 0xFu) | ((s0 & 0xC0u) >> 2)), b2 = dm * (float)(((s2 & 0xF0u) >> 4) | ((s1 & 0xC0u) >> 2));
        float f3 = d * (float)(((s2 >> 8) & 0xFu) | (((s0 >> 8) & 0xC0u) >> 2)), b3 = dm * (float)((((s2 >> 8) & 0xF0u) >> 4) | (((s1 >> 8) & 0xC0u) >> 2));
        sum += (f0*(float)(qs0&0xFu)-b0)*by0.x + (f0*(float)((qs0>>8)&0xFu)-b0)*by0.y + (f0*(float)((qs0>>16)&0xFu)-b0)*by0.z + (f0*(float)((qs0>>24)&0xFu)-b0)*by0.w;
        sum += (f1*(float)((qs0>>4)&0xFu)-b1)*by1.x + (f1*(float)((qs0>>12)&0xFu)-b1)*by1.y + (f1*(float)((qs0>>20)&0xFu)-b1)*by1.z + (f1*(float)((qs0>>28)&0xFu)-b1)*by1.w;
        sum += (f2*(float)(qs1&0xFu)-b2)*by2.x + (f2*(float)((qs1>>8)&0xFu)-b2)*by2.y + (f2*(float)((qs1>>16)&0xFu)-b2)*by2.z + (f2*(float)((qs1>>24)&0xFu)-b2)*by2.w;
        sum += (f3*(float)((qs1>>4)&0xFu)-b3)*by3.x + (f3*(float)((qs1>>12)&0xFu)-b3)*by3.y + (f3*(float)((qs1>>20)&0xFu)-b3)*by3.z + (f3*(float)((qs1>>28)&0xFu)-b3)*by3.w;
    }
    sum = zinc_block_reduce_sum(sum);
    if (tid == 0) y[(size_t)t * pc.y_tok_stride + (size_t)e * pc.M + row] = sum;
}

extern "C" __global__ void dmmv_q5_1_experts_batched(const unsigned char* a, const float* x, float* y, const unsigned* expert_ids, ExpertsBatchPush pc) {
    unsigned t = blockIdx.y;
    unsigned g = blockIdx.x;
    unsigned e = g / pc.M;
    if (e >= pc.n_used) return;
    unsigned row = g - e * pc.M;
    unsigned bpr = pc.K >> 5;
    const unsigned char* arow = a + (size_t)expert_ids[(size_t)t * pc.routing_stride + e] * pc.slice + pc.base + (size_t)row * bpr * 24u;
    const float* xrow = x + (size_t)t * pc.x_tok_stride + (size_t)e * pc.x_stride;
    float sum = 0.0f;
    for (unsigned el = threadIdx.x; el < pc.K; el += blockDim.x) {
        unsigned blk = el >> 5, i = el & 31u;
        const unsigned char* blkp = arow + (size_t)blk * 24u;
        float d = zinc_half_to_float((unsigned short)((unsigned)blkp[0] | ((unsigned)blkp[1] << 8)));
        float m = zinc_half_to_float((unsigned short)((unsigned)blkp[2] | ((unsigned)blkp[3] << 8)));
        unsigned qh = (unsigned)blkp[4] | ((unsigned)blkp[5] << 8) | ((unsigned)blkp[6] << 16) | ((unsigned)blkp[7] << 24);
        const unsigned char* qs = blkp + 8;
        unsigned nib = (i < 16u) ? (unsigned)(qs[i] & 0xFu) : (unsigned)(qs[i - 16u] >> 4);
        unsigned q5 = nib | (((qh >> i) & 1u) << 4);
        sum += (d * (float)q5 + m) * xrow[el];
    }
    sum = zinc_block_reduce_sum(sum);
    if (threadIdx.x == 0) y[(size_t)t * pc.y_tok_stride + (size_t)e * pc.M + row] = sum;
}

// ---- token-batched qwen2-MoE routed-expert matvecs (qwen36 MoE prefill) -----
// Effort 29 T2: qwen36-35b-a3b prefill looped the WHOLE per-token MoE block over
// all T prompt tokens (router + 8 routed experts + shared expert ≈ 14 launches ×
// T tokens × 40 layers → heavily launch-bound; pp256 ~50 t/s). These are the
// token-batched (grid.y = T) twins of the single-token dmmv_q5k_experts /
// dmmv_q6k_experts / dmmv_f32 + moe_weighted_acc / sigmoid_scale_acc kernels:
// each (token t, expert-slot e, row) block reads token t's router row
// (expert_ids[t*routing_stride + e]), its input slice (x + t*x_tok_stride,
// per-expert e*x_stride) and writes its output slice (y + t*y_tok_stride,
// per-expert e*M). The per-block dequant + zinc_block_reduce_sum is byte-for-byte
// the single-token kernel's, so the result is bit-identical to looping the
// per-token kernels over t — only the launch is batched. ExpertsBatchPush is the
// gemma prefill struct (M,K,slice,x_stride,n_used,base,routing_stride,
// x_tok_stride,y_tok_stride); the qwen router_out_buf packs n_used ids then
// n_used weight-bits per token (routing_stride = 2*n_used), so expert_ids[...+e]
// reads slot e's chosen expert id exactly as the single-token kernel did.

extern "C" __global__ void dmmv_q5k_experts_batched(const unsigned* a_u32, const float* x, float* y, const unsigned* expert_ids, ExpertsBatchPush pc) {
    unsigned t = blockIdx.y;
    unsigned g = blockIdx.x;
    unsigned e = g / pc.M;
    if (e >= pc.n_used) return;
    unsigned row = g - e * pc.M;
    unsigned bpr = pc.K >> 8;
    unsigned a_base = (expert_ids[(size_t)t * pc.routing_stride + e] * pc.slice + pc.base >> 2) + row * bpr * 44u;
    const float4* xv = (const float4*)(x + (size_t)t * pc.x_tok_stride + (size_t)e * pc.x_stride);
    unsigned tid = threadIdx.x, itid = tid & 15u, grp = tid >> 4;
    unsigned il = itid >> 2, ir = itid & 3u, v_im = il >> 1, v_in = il & 1u;
    unsigned l0 = 4u * (2u * ir + v_in);
    unsigned q_off = 32u * v_im + l0, y_loc = 64u * v_im + l0, shift = v_im * 16u, ngrp = blockDim.x >> 4;
    unsigned sba = 2u*v_im, sbb = 2u*v_im+1u, sbc = 2u*v_im+4u, sbd = 2u*v_im+5u;
    float sum = 0.0f;
    for (unsigned i = grp; i < bpr; i += ngrp) {
        unsigned blk = a_base + i * 44u, dd = a_u32[blk];
        float d = zinc_half_to_float((unsigned short)(dd & 0xFFFF)), dm = zinc_half_to_float((unsigned short)(dd >> 16));
        unsigned sc0 = a_u32[blk+1u], sc1 = a_u32[blk+2u], sc2 = a_u32[blk+3u];
        unsigned qh = a_u32[blk + 4u + (l0 >> 2)];
        unsigned qs0 = a_u32[blk + 12u + (q_off >> 2)], qs1 = a_u32[blk + 12u + (q_off >> 2) + 16u];
        unsigned bidx = (i*256u + y_loc) >> 2, bidx2 = (i*256u + y_loc + 128u) >> 2;
        float4 by0=xv[bidx], by1=xv[bidx+8u], by2=xv[bidx2], by3=xv[bidx2+8u];
        unsigned s0=sc0>>shift, s1=sc1>>shift, s2=sc2>>shift;
        float f0=d*(float)(s0&0x3Fu), b0=dm*(float)(s1&0x3Fu);
        float f1=d*(float)((s0>>8)&0x3Fu), b1=dm*(float)((s1>>8)&0x3Fu);
        float f2=d*(float)((s2&0xFu)|((s0&0xC0u)>>2)), b2=dm*(float)(((s2&0xF0u)>>4)|((s1&0xC0u)>>2));
        float f3=d*(float)(((s2>>8)&0xFu)|(((s0>>8)&0xC0u)>>2)), b3=dm*(float)((((s2>>8)&0xF0u)>>4)|(((s1>>8)&0xC0u)>>2));
        #define Q5E(q,sh,sb,j) ((float)(((q)>>(sh))&0xFu) + 16.0f*(float)(((qh)>>((sb)+(j)*8u))&1u))
        sum += (f0*Q5E(qs0,0,sba,0)-b0)*by0.x + (f0*Q5E(qs0,8,sba,1)-b0)*by0.y + (f0*Q5E(qs0,16,sba,2)-b0)*by0.z + (f0*Q5E(qs0,24,sba,3)-b0)*by0.w;
        sum += (f1*Q5E(qs0,4,sbb,0)-b1)*by1.x + (f1*Q5E(qs0,12,sbb,1)-b1)*by1.y + (f1*Q5E(qs0,20,sbb,2)-b1)*by1.z + (f1*Q5E(qs0,28,sbb,3)-b1)*by1.w;
        sum += (f2*Q5E(qs1,0,sbc,0)-b2)*by2.x + (f2*Q5E(qs1,8,sbc,1)-b2)*by2.y + (f2*Q5E(qs1,16,sbc,2)-b2)*by2.z + (f2*Q5E(qs1,24,sbc,3)-b2)*by2.w;
        sum += (f3*Q5E(qs1,4,sbd,0)-b3)*by3.x + (f3*Q5E(qs1,12,sbd,1)-b3)*by3.y + (f3*Q5E(qs1,20,sbd,2)-b3)*by3.z + (f3*Q5E(qs1,28,sbd,3)-b3)*by3.w;
        #undef Q5E
    }
    sum = zinc_block_reduce_sum(sum);
    if (tid == 0) y[(size_t)t * pc.y_tok_stride + (size_t)e * pc.M + row] = sum;
}

extern "C" __global__ void dmmv_q6k_experts_batched(const unsigned char* a, const float* x, float* y, const unsigned* expert_ids, ExpertsBatchPush pc) {
    unsigned t = blockIdx.y;
    unsigned g = blockIdx.x;
    unsigned e = g / pc.M;
    if (e >= pc.n_used) return;
    unsigned row = g - e * pc.M;
    unsigned bpr = pc.K >> 8;
    const unsigned char* arow = a + ((size_t)expert_ids[(size_t)t * pc.routing_stride + e] * pc.slice + pc.base) + (size_t)row * bpr * 210u;
    const float4* xv = (const float4*)(x + (size_t)t * pc.x_tok_stride + (size_t)e * pc.x_stride);
    unsigned tid = threadIdx.x, itid = tid & 15u, ix = tid >> 4;
    unsigned half_id = itid >> 3, local_id = itid & 7u, e_start = local_id * 4u, is = e_start >> 4;
    unsigned xvib = (half_id * 128u + e_start) >> 2, ngrp = blockDim.x >> 4;
    float sum = 0.0f;
    for (unsigned b = ix; b < bpr; b += ngrp) {
        const unsigned char* bb = arow + (size_t)b * 210u;
        float d = zinc_half_to_float((unsigned short)((unsigned)bb[208] | ((unsigned)bb[209] << 8)));
        const unsigned char* ql = bb + half_id * 64u;
        const unsigned char* qh = bb + 128u + half_id * 32u;
        const signed char* sc = (const signed char*)(bb + 192u + half_id * 8u);
        float ds0 = d * (float)sc[is], ds2 = d * (float)sc[is + 2], ds4 = d * (float)sc[is + 4], ds6 = d * (float)sc[is + 6];
        unsigned xb = (b * 256u) / 4u + xvib;
        float4 bx0 = xv[xb], bx32 = xv[xb + 8u], bx64 = xv[xb + 16u], bx96 = xv[xb + 24u];
        #pragma unroll
        for (unsigned li = 0; li < 4u; li++) {
            unsigned l = e_start + li, qllo = ql[l], qlhi = ql[l + 32u], qhv = qh[l];
            float q1 = (float)((qllo & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32.0f;
            float q2 = (float)((qlhi & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32.0f;
            float q3 = (float)((qllo >> 4) | (((qhv >> 4) & 3u) << 4)) - 32.0f;
            float q4 = (float)((qlhi >> 4) | (((qhv >> 6) & 3u) << 4)) - 32.0f;
            sum += ds0*q1*(&bx0.x)[li] + ds2*q2*(&bx32.x)[li] + ds4*q3*(&bx64.x)[li] + ds6*q4*(&bx96.x)[li];
        }
    }
    sum = zinc_block_reduce_sum(sum);
    if (tid == 0) y[(size_t)t * pc.y_tok_stride + (size_t)e * pc.M + row] = sum;
}

// IQ4_XS (unsloth's dynamic quants route some Qwen4 experts through it): 136
// bytes per 256 values. An f16 d, then 6-bit scales for eight 32-value
// sub-blocks (low 4 bits in scales_l, high 2 in scales_h, stored + 32), then
// 4-bit indices into the IQ4_NL codebook. Sub-block ib keeps values 0-15 in
// the low nibbles of its 16 bytes and values 16-31 in the high nibbles.
// The codebook as four little-endian words of int8 values.
#define ZINC_IQ4NL_W0 0xBFAD9881u  // -127 -104  -83  -65
#define ZINC_IQ4NL_W1 0xF6EADDCFu  //  -49  -35  -22  -10
#define ZINC_IQ4NL_W2 0x26190D01u  //    1   13   25   38
#define ZINC_IQ4NL_W3 0x71594535u  //   53   69   89  113

__device__ __forceinline__ float zinc_iq4nl_value(unsigned q) {
    const unsigned w = q < 8u ? (q < 4u ? ZINC_IQ4NL_W0 : ZINC_IQ4NL_W1) : (q < 12u ? ZINC_IQ4NL_W2 : ZINC_IQ4NL_W3);
    return (float)(int)(signed char)(unsigned char)(w >> ((q & 3u) * 8u));
}

// One 16-thread share of an IQ4_XS superblock dot with an F32 row: thread
// `part` (0-15) takes 8 bytes of sub-block part/2, so 8 low-nibble and 8
// high-nibble values. `xv` is the activation row as float4, `b` the block.
__device__ __forceinline__ float zinc_iq4xs_part_dot(const unsigned char* bb, const float4* xv, unsigned b, unsigned part) {
    const unsigned ib = part >> 1, j0 = (part & 1u) * 8u;
    const unsigned hdr = (unsigned)bb[0] | ((unsigned)bb[1] << 8) | ((unsigned)bb[2] << 16) | ((unsigned)bb[3] << 24);
    const unsigned ls = ((bb[4u + (ib >> 1)] >> ((ib & 1u) * 4u)) & 15u) | (((hdr >> (16u + 2u * ib)) & 3u) << 4);
    const float dl = zinc_half_to_float((unsigned short)(hdr & 0xFFFFu)) * (float)((int)ls - 32);
    const unsigned char* qs = bb + 8u + ib * 16u + j0;
    const unsigned xb = b * 64u + (ib * 32u + j0) / 4u;
    const float4 xl0 = xv[xb], xl1 = xv[xb + 1u], xh0 = xv[xb + 4u], xh1 = xv[xb + 5u];
    const float* lo = &xl0.x;
    const float* lo1 = &xl1.x;
    const float* hi = &xh0.x;
    const float* hi1 = &xh1.x;
    float s = 0.0f;
    #pragma unroll
    for (unsigned k = 0; k < 4u; ++k) {
        const unsigned q0 = qs[k], q1 = qs[k + 4u];
        s += zinc_iq4nl_value(q0 & 15u) * lo[k] + zinc_iq4nl_value(q1 & 15u) * lo1[k];
        s += zinc_iq4nl_value(q0 >> 4) * hi[k] + zinc_iq4nl_value(q1 >> 4) * hi1[k];
    }
    return dl * s;
}

// IQ4_XS twin of dmmv_q6k_experts: block g is expert slot g/M, row g%M.
extern "C" __global__ void dmmv_iq4xs_experts(const unsigned char* a, const float* x, float* y, const unsigned* expert_ids, ExpertsPush pc) {
    const unsigned g = blockIdx.x;
    const unsigned e = g / pc.M;
    if (e >= pc.n_used) return;
    const unsigned row = g - e * pc.M;
    const unsigned bpr = pc.K >> 8;
    const unsigned char* arow = a + ((size_t)expert_ids[e] * pc.slice + pc.base) + (size_t)row * bpr * 136u;
    const float4* xv = (const float4*)(x + (size_t)e * pc.x_stride);
    const unsigned tid = threadIdx.x, ngrp = blockDim.x >> 4;
    float sum = 0.0f;
    for (unsigned b = tid >> 4; b < bpr; b += ngrp) sum += zinc_iq4xs_part_dot(arow + (size_t)b * 136u, xv, b, tid & 15u);
    sum = zinc_block_reduce_sum(sum);
    if (tid == 0) y[(size_t)e * pc.M + row] = sum;
}

// IQ4_XS twin of dmmv_q6k_experts_batched (grid.y = token).
extern "C" __global__ void dmmv_iq4xs_experts_batched(const unsigned char* a, const float* x, float* y, const unsigned* expert_ids, ExpertsBatchPush pc) {
    const unsigned t = blockIdx.y;
    const unsigned g = blockIdx.x;
    const unsigned e = g / pc.M;
    if (e >= pc.n_used) return;
    const unsigned row = g - e * pc.M;
    const unsigned bpr = pc.K >> 8;
    const unsigned char* arow = a + ((size_t)expert_ids[(size_t)t * pc.routing_stride + e] * pc.slice + pc.base) + (size_t)row * bpr * 136u;
    const float4* xv = (const float4*)(x + (size_t)t * pc.x_tok_stride + (size_t)e * pc.x_stride);
    const unsigned tid = threadIdx.x, ngrp = blockDim.x >> 4;
    float sum = 0.0f;
    for (unsigned b = tid >> 4; b < bpr; b += ngrp) sum += zinc_iq4xs_part_dot(arow + (size_t)b * 136u, xv, b, tid & 15u);
    sum = zinc_block_reduce_sum(sum);
    if (tid == 0) y[(size_t)t * pc.y_tok_stride + (size_t)e * pc.M + row] = sum;
}

// Token-batched f32 matvec (qwen36-MoE prefill router logits + shared-expert gate
// scalar): y[t, row] = sum_k W[row,k] * x[t,k]. grid (M rows, T tokens). Byte-for-
// byte the single-token dmmv_f32's reduction (256 threads, zinc_block_reduce_sum).
struct MatvecBatchPush { unsigned M, K, x_tok_stride, y_tok_stride; };
extern "C" __global__ void dmmv_f32_batched(const float* w, const float* x, float* y, MatvecBatchPush pc) {
    unsigned t = blockIdx.y;
    unsigned row = blockIdx.x;
    if (row >= pc.M) return;
    const float* wrow = w + (size_t)row * pc.K;
    const float* xrow = x + (size_t)t * pc.x_tok_stride;
    float sum = 0.0f;
    for (unsigned k = threadIdx.x; k < pc.K; k += blockDim.x) sum += wrow[k] * xrow[k];
    sum = zinc_block_reduce_sum(sum);
    if (threadIdx.x == 0) y[(size_t)t * pc.y_tok_stride + row] = sum;
}

// Token-batched twin of moe_weighted_acc (qwen36-MoE prefill routed combine; no
// per-expert down scale). a[t,i] += sum_j weight_j * b[t, j*src_stride + i].
extern "C" __global__ void moe_weighted_acc_batched(float* a, const float* b, const unsigned* routing, MoeAccBatchPush pc) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pc.N) return;
    unsigned t = blockIdx.y;
    float* at = a + (size_t)t * pc.a_tok_stride;
    const float* bt = b + (size_t)t * pc.b_tok_stride;
    const unsigned* rt = routing + (size_t)t * pc.routing_stride;
    float sum = 0.0f;
    for (unsigned j = 0; j < pc.n_used; j++) {
        float w = __uint_as_float(rt[pc.n_used + j]);
        sum += w * bt[(size_t)j * pc.src_stride + i];
    }
    at[i] += sum;
}

// moe_weighted_acc_batched, then sigmoid_scale_acc_batched with the shared
// expert's output s, in one pass over a (four columns per thread, N % 4 == 0):
//   a[t,i] = (a[t,i] + sum_j weight_j * b[t, j*src_stride + i]) + sigmoid(c[t]) * s[t,i]
// Each column's arithmetic is the two kernels' own, in their order (the slot
// sum, its add to a, then the gated add), so a ends bit for bit as they leave
// it; a is read and written once instead of twice. With a_zero, a is taken
// as the +0 the Qwen4 FFN up mix would have stored there and is not read:
// the adds are still made (+0 + x is not x when x is -0).
// grid = (ceil(N / 256), T), block = 64.
struct MoeCombinePush { unsigned N, n_used, src_stride, a_tok_stride, b_tok_stride, routing_stride, s_tok_stride, a_zero; };
extern "C" __global__ void moe_combine_shared_batched(float* a, const float* b, const unsigned* routing, const float* s,
                                                      const float* c, MoeCombinePush pc) {
    const unsigned i = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    if (i >= pc.N) return;
    const unsigned t = blockIdx.y;
    float* at = a + (size_t)t * pc.a_tok_stride + i;
    const float* bt = b + (size_t)t * pc.b_tok_stride + i;
    const unsigned* rt = routing + (size_t)t * pc.routing_stride;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (unsigned j = 0; j < pc.n_used; j++) {
        const float w = __uint_as_float(rt[pc.n_used + j]);
        const float4 x = *(const float4*)(bt + (size_t)j * pc.src_stride);
        s0 += w * x.x;
        s1 += w * x.y;
        s2 += w * x.z;
        s3 += w * x.w;
    }
    const float gate = 1.0f / (1.0f + expf(-c[t]));
    const float4 sv = *(const float4*)(s + (size_t)t * pc.s_tok_stride + i);
    float4 h = pc.a_zero != 0u ? make_float4(0.f, 0.f, 0.f, 0.f) : *(float4*)at;
    h.x += s0;
    h.y += s1;
    h.z += s2;
    h.w += s3;
    h.x += gate * sv.x;
    h.y += gate * sv.y;
    h.z += gate * sv.z;
    h.w += gate * sv.w;
    *(float4*)at = h;
}

// Token-batched twin of sigmoid_scale_acc (qwen36-MoE prefill shared-expert
// gating): a[t,i] += sigmoid(c[t]) * b[t,i]. c is the per-token gate logit.
extern "C" __global__ void sigmoid_scale_acc_batched(float* a, const float* b, const float* c, MoeAccBatchPush pc) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pc.N) return;
    unsigned t = blockIdx.y;
    float gate = 1.0f / (1.0f + expf(-c[t]));
    a[(size_t)t * pc.a_tok_stride + i] += gate * b[(size_t)t * pc.b_tok_stride + i];
}

// ---- token-GROUPED routed-expert matvecs (gemma-26b MoE prefill) ------------
// Effort 24 cycle 18: the cycle-8 token-batched kernels above launch grid.y =
// token, so blocks reading the SAME expert weight are scattered across grid.y
// (token t's slot e routes to a different expert than token t+1's slot e) — no
// cross-token L2 reuse of the expert weight. These GROUPED kernels instead take
// a precomputed `order[]` (built by build_expert_order below) that lists the
// T*n_used (token,slot) work-items SORTED BY EXPERT ID, so consecutive grid.y
// work-items share the same expert weight → it stays resident in L2 across all
// the tokens routed to it (a real memory-traffic win beyond launch batching).
// BYTE-IDENTITY: the per-block dequant + zinc_block_reduce_sum + the y write
// location (token t's slice, slot e, row) are byte-for-byte the cycle-8 kernel's
// — only WHICH block computes which (token,slot,row) changes, and every output
// element is still computed exactly once, so GEN_IDS are identical regardless of
// the order permutation. order packs (token<<16 | slot); prefill T < 65536.
// Reuses ExpertsBatchPush (n_used field unused here — slot comes from order).
extern "C" __global__ void dmmv_q4k_experts_grouped(const unsigned* a_u32, const float* x, float* y, const unsigned* expert_ids, const unsigned* order, ExpertsBatchPush pc) {
    unsigned packed = order[blockIdx.y];
    unsigned t = packed >> 16, e = packed & 0xFFFFu;
    unsigned row = blockIdx.x;
    unsigned bpr = pc.K >> 8;
    unsigned a_base = ((expert_ids[(size_t)t * pc.routing_stride + e] * pc.slice + pc.base) >> 2) + row * bpr * 36u;
    const float4* xv = (const float4*)(x + (size_t)t * pc.x_tok_stride + (size_t)e * pc.x_stride);
    unsigned tid = threadIdx.x, itid = tid & 15u, grp = tid >> 4;
    unsigned il = itid >> 2, ir = itid & 3u, v_im = il >> 1, v_in = il & 1u;
    unsigned l0 = 4u * (2u * ir + v_in);
    unsigned q_off = 32u * v_im + l0, y_loc = 64u * v_im + l0, shift = v_im * 16u;
    unsigned ngrp = blockDim.x >> 4;
    float sum = 0.0f;
    for (unsigned i = grp; i < bpr; i += ngrp) {
        unsigned blk = a_base + i * 36u;
        unsigned dd = a_u32[blk];
        float d = zinc_half_to_float((unsigned short)(dd & 0xFFFF));
        float dm = zinc_half_to_float((unsigned short)(dd >> 16));
        unsigned sc0 = a_u32[blk + 1u], sc1 = a_u32[blk + 2u], sc2 = a_u32[blk + 3u];
        unsigned qs0 = a_u32[blk + 4u + (q_off >> 2)], qs1 = a_u32[blk + 4u + (q_off >> 2) + 16u];
        unsigned bidx = (i * 256u + y_loc) >> 2, bidx2 = (i * 256u + y_loc + 128u) >> 2;
        float4 by0 = xv[bidx], by1 = xv[bidx + 8u], by2 = xv[bidx2], by3 = xv[bidx2 + 8u];
        unsigned s0 = sc0 >> shift, s1 = sc1 >> shift, s2 = sc2 >> shift;
        float f0 = d * (float)(s0 & 0x3Fu), b0 = dm * (float)(s1 & 0x3Fu);
        float f1 = d * (float)((s0 >> 8) & 0x3Fu), b1 = dm * (float)((s1 >> 8) & 0x3Fu);
        float f2 = d * (float)((s2 & 0xFu) | ((s0 & 0xC0u) >> 2)), b2 = dm * (float)(((s2 & 0xF0u) >> 4) | ((s1 & 0xC0u) >> 2));
        float f3 = d * (float)(((s2 >> 8) & 0xFu) | (((s0 >> 8) & 0xC0u) >> 2)), b3 = dm * (float)((((s2 >> 8) & 0xF0u) >> 4) | (((s1 >> 8) & 0xC0u) >> 2));
        sum += (f0*(float)(qs0&0xFu)-b0)*by0.x + (f0*(float)((qs0>>8)&0xFu)-b0)*by0.y + (f0*(float)((qs0>>16)&0xFu)-b0)*by0.z + (f0*(float)((qs0>>24)&0xFu)-b0)*by0.w;
        sum += (f1*(float)((qs0>>4)&0xFu)-b1)*by1.x + (f1*(float)((qs0>>12)&0xFu)-b1)*by1.y + (f1*(float)((qs0>>20)&0xFu)-b1)*by1.z + (f1*(float)((qs0>>28)&0xFu)-b1)*by1.w;
        sum += (f2*(float)(qs1&0xFu)-b2)*by2.x + (f2*(float)((qs1>>8)&0xFu)-b2)*by2.y + (f2*(float)((qs1>>16)&0xFu)-b2)*by2.z + (f2*(float)((qs1>>24)&0xFu)-b2)*by2.w;
        sum += (f3*(float)((qs1>>4)&0xFu)-b3)*by3.x + (f3*(float)((qs1>>12)&0xFu)-b3)*by3.y + (f3*(float)((qs1>>20)&0xFu)-b3)*by3.z + (f3*(float)((qs1>>28)&0xFu)-b3)*by3.w;
    }
    sum = zinc_block_reduce_sum(sum);
    if (tid == 0) y[(size_t)t * pc.y_tok_stride + (size_t)e * pc.M + row] = sum;
}

extern "C" __global__ void dmmv_q5_1_experts_grouped(const unsigned char* a, const float* x, float* y, const unsigned* expert_ids, const unsigned* order, ExpertsBatchPush pc) {
    unsigned packed = order[blockIdx.y];
    unsigned t = packed >> 16, e = packed & 0xFFFFu;
    unsigned row = blockIdx.x;
    unsigned bpr = pc.K >> 5;
    const unsigned char* arow = a + (size_t)expert_ids[(size_t)t * pc.routing_stride + e] * pc.slice + pc.base + (size_t)row * bpr * 24u;
    const float* xrow = x + (size_t)t * pc.x_tok_stride + (size_t)e * pc.x_stride;
    float sum = 0.0f;
    for (unsigned el = threadIdx.x; el < pc.K; el += blockDim.x) {
        unsigned blk = el >> 5, i = el & 31u;
        const unsigned char* blkp = arow + (size_t)blk * 24u;
        float d = zinc_half_to_float((unsigned short)((unsigned)blkp[0] | ((unsigned)blkp[1] << 8)));
        float m = zinc_half_to_float((unsigned short)((unsigned)blkp[2] | ((unsigned)blkp[3] << 8)));
        unsigned qh = (unsigned)blkp[4] | ((unsigned)blkp[5] << 8) | ((unsigned)blkp[6] << 16) | ((unsigned)blkp[7] << 24);
        const unsigned char* qs = blkp + 8;
        unsigned nib = (i < 16u) ? (unsigned)(qs[i] & 0xFu) : (unsigned)(qs[i - 16u] >> 4);
        unsigned q5 = nib | (((qh >> i) & 1u) << 4);
        sum += (d * (float)q5 + m) * xrow[el];
    }
    sum = zinc_block_reduce_sum(sum);
    if (threadIdx.x == 0) y[(size_t)t * pc.y_tok_stride + (size_t)e * pc.M + row] = sum;
}

// build_expert_order — single-block counting sort of the T*n_used (token,slot)
// routed-expert work-items by expert id, producing `order[]` (packed token<<16|slot)
// for the grouped kernels above. Phases: zero shared counts → histogram of expert
// ids (shared atomics) → exclusive prefix-sum into a shared cursor → scatter each
// work-item into its expert's contiguous run. Intra-bin order is race-dependent but
// irrelevant: each (token,slot) maps to a distinct, independently-computed output.
// n_experts <= 256 (gemma-26b = 128). Async on the shared stream (reads the router
// table written by routerBatched; the grouped matvecs read order after this).
struct BuildOrderPush { unsigned T, n_used, n_experts, routing_stride; };
extern "C" __global__ void build_expert_order(const unsigned* expert_ids, unsigned* order, BuildOrderPush pc) {
    __shared__ unsigned counts[256];
    __shared__ unsigned cursor[256];
    unsigned tid = threadIdx.x, nthr = blockDim.x;
    unsigned P = pc.T * pc.n_used;
    for (unsigned e = tid; e < pc.n_experts; e += nthr) counts[e] = 0u;
    __syncthreads();
    for (unsigned p = tid; p < P; p += nthr) {
        unsigned t = p / pc.n_used, slot = p - t * pc.n_used;
        atomicAdd(&counts[expert_ids[(size_t)t * pc.routing_stride + slot]], 1u);
    }
    __syncthreads();
    if (tid == 0) { unsigned acc = 0u; for (unsigned e = 0; e < pc.n_experts; e++) { cursor[e] = acc; acc += counts[e]; } }
    __syncthreads();
    for (unsigned p = tid; p < P; p += nthr) {
        unsigned t = p / pc.n_used, slot = p - t * pc.n_used;
        unsigned pos = atomicAdd(&cursor[expert_ids[(size_t)t * pc.routing_stride + slot]], 1u);
        order[pos] = (t << 16) | slot;
    }
}

// ---- T2 (grouped Tensor-core MoE-expert GEMM) primitives ---------------------
// The routed-expert FFN bottleneck is the scalar matvec compute (grouped matvec
// is dead on both GPUs — Effort-26 c7 / 2026-06-22 4090 A/B). T2 puts the gate/up
// experts on the Tensor cores by GATHERING each expert's tokens contiguously and
// running the existing `gemm_q4k_tc` per expert. These three kernels are the glue:
// an offsets-emitting counting sort + a gather + a scatter (the GEMM is reused).

// build_expert_order_off — build_expert_order + an exclusive prefix-sum `offsets`
// [n_experts+1] (offsets[e]..offsets[e+1] = expert e's contiguous run in order[]),
// so the host can launch one gemm_q4k_tc per expert over its token slice. order[]
// format is unchanged ((token<<16)|slot). Does not touch the existing
// build_expert_order used by the grouped matvecs.
extern "C" __global__ void build_expert_order_off(const unsigned* expert_ids, unsigned* order, unsigned* offsets, BuildOrderPush pc) {
    __shared__ unsigned counts[256];
    __shared__ unsigned cursor[256];
    unsigned tid = threadIdx.x, nthr = blockDim.x;
    unsigned P = pc.T * pc.n_used;
    for (unsigned e = tid; e < pc.n_experts; e += nthr) counts[e] = 0u;
    __syncthreads();
    for (unsigned p = tid; p < P; p += nthr) {
        unsigned t = p / pc.n_used, slot = p - t * pc.n_used;
        atomicAdd(&counts[expert_ids[(size_t)t * pc.routing_stride + slot]], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        unsigned acc = 0u;
        for (unsigned e = 0; e < pc.n_experts; e++) { offsets[e] = acc; cursor[e] = acc; acc += counts[e]; }
        offsets[pc.n_experts] = acc; // == P
    }
    __syncthreads();
    for (unsigned p = tid; p < P; p += nthr) {
        unsigned t = p / pc.n_used, slot = p - t * pc.n_used;
        unsigned pos = atomicAdd(&cursor[expert_ids[(size_t)t * pc.routing_stride + slot]], 1u);
        order[pos] = (t << 16) | slot;
    }
}

// gather_by_order — A_grouped[pos*K + k] = src[t*src_tok_stride + k] where
// (t,_) = order[pos]. The gate/up experts all read the same per-token input row
// (matvec x_stride=0), so gathering by token gives the [P,K] A for gemm_q4k_tc.
struct GatherOrderPush { unsigned P, K, src_tok_stride; };
extern "C" __global__ void gather_by_order(const float* src, const unsigned* order, float* dst, GatherOrderPush pc) {
    unsigned pos = blockIdx.y;
    if (pos >= pc.P) return;
    const float* s = src + (size_t)(order[pos] >> 16) * pc.src_tok_stride;
    float* dd = dst + (size_t)pos * pc.K;
    for (unsigned k = blockIdx.x * blockDim.x + threadIdx.x; k < pc.K; k += gridDim.x * blockDim.x) dd[k] = s[k];
}

// scatter_by_order — dst[t*dst_tok_stride + slot*M + row] = Yg[pos*M + row], the
// inverse of gather: writes each grouped GEMM output row back to its (token,slot).
struct ScatterOrderPush { unsigned P, M, dst_tok_stride; };
extern "C" __global__ void scatter_by_order(const float* yg, const unsigned* order, float* dst, ScatterOrderPush pc) {
    unsigned pos = blockIdx.y;
    if (pos >= pc.P) return;
    unsigned packed = order[pos];
    const float* s = yg + (size_t)pos * pc.M;
    float* dd = dst + (size_t)(packed >> 16) * pc.dst_tok_stride + (size_t)(packed & 0xFFFFu) * pc.M;
    for (unsigned m = blockIdx.x * blockDim.x + threadIdx.x; m < pc.M; m += gridDim.x * blockDim.x) dd[m] = s[m];
}

// ---- T2 v1: SINGLE-LAUNCH grouped Tensor-core MoE-expert GEMM ----------------
// v0 (per-expert gemm_q4k_tc + host readback) was token-correct but launch-bound
// (~10k launches + 40 syncs -> -27%). v1 collapses it to ONE launch per gate/up:
// build_expert_order_padded pads each expert's (token,slot) run up to the 64-token
// tile boundary and tags each tile with its expert id; gemm_q4k_experts_grouped_tc
// runs the gemm_q4k_tc dequant+wmma core, picking the weight per TILE's expert and
// gathering A / scattering Y via the padded order — NO per-expert launch, NO host
// readback. fp16 -> token-tolerance gate (not bit-identical to the matvec).
struct BuildOrderPadPush { unsigned T, n_used, n_experts, routing_stride, max_pos; };
// The two kernels differ only in R, the routes per tile (64, or 16 for the
// gfx12 short-prompt twin, which pads each expert run to 16 routes instead
// of 64: the integer-WMMA expert kernel consumes one 16-column fragment per
// tile, so this avoids executing 64 columns when an expert received only a
// few tokens). Scan (the _scan entries) finds each expert's first tile with
// a block scan over experts instead of thread 0's loop: the same poff and
// tile_expert values. Within a run, routes land in atomicAdd order either
// way; each route's row is computed alone, so its place does not matter.
// block = 256, n_experts <= 256.
template <unsigned R, bool Scan>
__device__ __forceinline__ void zinc_build_expert_order(const unsigned* expert_ids, unsigned* order, unsigned* tile_expert, BuildOrderPadPush pc) {
    __shared__ unsigned counts[256];
    __shared__ unsigned poff[256]; // padded start position per expert
    const unsigned INV = 0xFFFFFFFFu;
    unsigned tid = threadIdx.x, nthr = blockDim.x;
    unsigned P = pc.T * pc.n_used;
    unsigned maxtiles = pc.max_pos / R;
    for (unsigned p = tid; p < pc.max_pos; p += nthr) order[p] = INV;
    for (unsigned tl = tid; tl < maxtiles; tl += nthr) tile_expert[tl] = INV;
    for (unsigned e = tid; e < pc.n_experts; e += nthr) counts[e] = 0u;
    __syncthreads();
    for (unsigned p = tid; p < P; p += nthr) {
        unsigned t = p / pc.n_used, slot = p - t * pc.n_used;
        atomicAdd(&counts[expert_ids[(size_t)t * pc.routing_stride + slot]], 1u);
    }
    __syncthreads();
    if constexpr (Scan) {
        // Inclusive Hillis-Steele scan of the experts' tile counts.
        __shared__ unsigned tiles[256];
        const unsigned ntile = tid < pc.n_experts ? (counts[tid] + R - 1u) / R : 0u;
        tiles[tid] = ntile;
        __syncthreads();
        for (unsigned o = 1; o < 256u; o <<= 1) {
            const unsigned add = tid >= o ? tiles[tid - o] : 0u;
            __syncthreads();
            tiles[tid] += add;
            __syncthreads();
        }
        if (tid < pc.n_experts) {
            const unsigned first = tiles[tid] - ntile;
            poff[tid] = first * R;
            for (unsigned k = 0; k < ntile; k++) tile_expert[first + k] = tid;
        }
    } else if (tid == 0) {
        unsigned acc = 0u;
        for (unsigned e = 0; e < pc.n_experts; e++) {
            poff[e] = acc;
            unsigned ntile = (counts[e] + R - 1u) / R;
            for (unsigned k = 0; k < ntile; k++) tile_expert[acc / R + k] = e;
            acc += ntile * R;
        }
    }
    __syncthreads();
    for (unsigned e = tid; e < pc.n_experts; e += nthr) counts[e] = 0u; // reuse as cursor
    __syncthreads();
    for (unsigned p = tid; p < P; p += nthr) {
        unsigned t = p / pc.n_used, slot = p - t * pc.n_used;
        unsigned E = expert_ids[(size_t)t * pc.routing_stride + slot];
        unsigned within = atomicAdd(&counts[E], 1u);
        order[poff[E] + within] = (t << 16) | slot;
    }
}
extern "C" __global__ void build_expert_order_padded(const unsigned* expert_ids, unsigned* order, unsigned* tile_expert, BuildOrderPadPush pc) {
    zinc_build_expert_order<64, false>(expert_ids, order, tile_expert, pc);
}
extern "C" __global__ void build_expert_order_padded_scan(const unsigned* expert_ids, unsigned* order, unsigned* tile_expert, BuildOrderPadPush pc) {
    zinc_build_expert_order<64, true>(expert_ids, order, tile_expert, pc);
}
extern "C" __global__ void build_expert_order_padded_16(const unsigned* expert_ids, unsigned* order, unsigned* tile_expert, BuildOrderPadPush pc) {
    zinc_build_expert_order<16, false>(expert_ids, order, tile_expert, pc);
}
extern "C" __global__ void build_expert_order_padded_16_scan(const unsigned* expert_ids, unsigned* order, unsigned* tile_expert, BuildOrderPadPush pc) {
    zinc_build_expert_order<16, true>(expert_ids, order, tile_expert, pc);
}

// Four-route padded ordering for the ROCm exact-Q8 Q5_1 down projection.
extern "C" __global__ void build_expert_order_padded_4(const unsigned* expert_ids, unsigned* order, unsigned* tile_expert, BuildOrderPadPush pc) {
    __shared__ unsigned counts[256];
    __shared__ unsigned poff[256];
    const unsigned INV = 0xFFFFFFFFu;
    const unsigned tid = threadIdx.x, nthr = blockDim.x;
    const unsigned P = pc.T * pc.n_used;
    const unsigned maxtiles = pc.max_pos >> 2;
    for (unsigned p = tid; p < pc.max_pos; p += nthr) order[p] = INV;
    for (unsigned tl = tid; tl < maxtiles; tl += nthr) tile_expert[tl] = INV;
    for (unsigned e = tid; e < pc.n_experts; e += nthr) counts[e] = 0u;
    __syncthreads();
    for (unsigned p = tid; p < P; p += nthr) {
        const unsigned t = p / pc.n_used, slot = p - t * pc.n_used;
        atomicAdd(&counts[expert_ids[(size_t)t * pc.routing_stride + slot]], 1u);
    }
    __syncthreads();
    if (tid == 0u) {
        unsigned acc = 0u;
        for (unsigned e = 0u; e < pc.n_experts; ++e) {
            poff[e] = acc;
            const unsigned ntile = (counts[e] + 3u) >> 2;
            for (unsigned k = 0u; k < ntile; ++k) tile_expert[(acc >> 2) + k] = e;
            acc += ntile * 4u;
        }
    }
    __syncthreads();
    for (unsigned e = tid; e < pc.n_experts; e += nthr) counts[e] = 0u;
    __syncthreads();
    for (unsigned p = tid; p < P; p += nthr) {
        const unsigned t = p / pc.n_used, slot = p - t * pc.n_used;
        const unsigned e = expert_ids[(size_t)t * pc.routing_stride + slot];
        const unsigned within = atomicAdd(&counts[e], 1u);
        order[poff[e] + within] = (t << 16) | slot;
    }
}

// Eight-route ordering A/B for the Q5_1 down tile.
extern "C" __global__ void build_expert_order_padded_8(const unsigned* expert_ids, unsigned* order, unsigned* tile_expert, BuildOrderPadPush pc) {
    __shared__ unsigned counts[256];
    __shared__ unsigned poff[256];
    const unsigned INV = 0xFFFFFFFFu;
    const unsigned tid = threadIdx.x, nthr = blockDim.x;
    const unsigned P = pc.T * pc.n_used;
    const unsigned maxtiles = pc.max_pos >> 3;
    for (unsigned p = tid; p < pc.max_pos; p += nthr) order[p] = INV;
    for (unsigned tl = tid; tl < maxtiles; tl += nthr) tile_expert[tl] = INV;
    for (unsigned e = tid; e < pc.n_experts; e += nthr) counts[e] = 0u;
    __syncthreads();
    for (unsigned p = tid; p < P; p += nthr) {
        const unsigned t = p / pc.n_used, slot = p - t * pc.n_used;
        atomicAdd(&counts[expert_ids[(size_t)t * pc.routing_stride + slot]], 1u);
    }
    __syncthreads();
    if (tid == 0u) {
        unsigned acc = 0u;
        for (unsigned e = 0u; e < pc.n_experts; ++e) {
            poff[e] = acc;
            const unsigned ntile = (counts[e] + 7u) >> 3;
            for (unsigned k = 0u; k < ntile; ++k) tile_expert[(acc >> 3) + k] = e;
            acc += ntile * 8u;
        }
    }
    __syncthreads();
    for (unsigned e = tid; e < pc.n_experts; e += nthr) counts[e] = 0u;
    __syncthreads();
    for (unsigned p = tid; p < P; p += nthr) {
        const unsigned t = p / pc.n_used, slot = p - t * pc.n_used;
        const unsigned e = expert_ids[(size_t)t * pc.routing_stride + slot];
        const unsigned within = atomicAdd(&counts[e], 1u);
        order[poff[e] + within] = (t << 16) | slot;
    }
}

#ifndef ZINC_ROCM
struct GroupedTCPush { unsigned M, K, base, gu_full, dst_tok_stride; };
extern "C" __global__ void gemm_q4k_experts_grouped_tc(const unsigned* a_u32, const float* A, const unsigned* order, const unsigned* tile_expert, float* dst, GroupedTCPush pc) {
    const unsigned BM=64u, BT=64u, BK=32u, INV=0xFFFFFFFFu;
    __shared__ half Ws[BM*BK];
    __shared__ half As[BK*BT];
    __shared__ float Cs[BT*BM];
    unsigned expert = tile_expert[blockIdx.y];
    if (expert == INV) return; // unused padded tile
    unsigned m0 = blockIdx.x*BM, t0 = blockIdx.y*BT;
    unsigned bpr = pc.K >> 8;
    unsigned nchunk = pc.K >> 5;
    unsigned tid = threadIdx.x;
    unsigned a0 = (unsigned)(((size_t)expert * pc.gu_full + pc.base) >> 2);
    unsigned warp = tid >> 5, fm = warp >> 2, ft = warp & 3u;

    wmma::fragment<wmma::accumulator,16,16,16,float> c0, c1;
    wmma::fill_fragment(c0, 0.0f);
    wmma::fill_fragment(c1, 0.0f);

    for (unsigned c = 0; c < nchunk; c++) {
        unsigned sbk = c >> 3, sb8 = c & 7u;
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            unsigned idx = tid + (unsigned)u * 256u;
            unsigned r = idx >> 5, l = idx & 31u;
            unsigned row = m0 + r;
            float wv = 0.0f;
            if (row < pc.M) {
                unsigned blk = a0 + row * bpr * 36u + sbk * 36u;
                unsigned dd = a_u32[blk];
                float d = zinc_half_to_float((unsigned short)(dd & 0xFFFFu));
                float dmin = zinc_half_to_float((unsigned short)(dd >> 16));
                const unsigned char* scales = (const unsigned char*)(a_u32 + blk + 1u);
                const unsigned char* qs = (const unsigned char*)(a_u32 + blk + 4u);
                unsigned char sc, mn; zinc_q4k_scale_min((int)sb8, scales, &sc, &mn);
                unsigned char qb = qs[(sb8 >> 1) * 32u + l];
                unsigned nib = (sb8 & 1u) == 0u ? (qb & 0xFu) : (unsigned)(qb >> 4);
                wv = d * (float)sc * (float)nib - dmin * (float)mn;
            }
            Ws[r * BK + l] = __float2half(wv);
        }
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            unsigned idx = tid + (unsigned)u * 256u;
            unsigned t = idx >> 5, l = idx & 31u;
            unsigned packed = order[t0 + t];
            As[l * BT + t] = (packed != INV) ? __float2half(A[(size_t)(packed >> 16) * pc.K + c * 32u + l]) : __float2half(0.0f);
        }
        __syncthreads();
        #pragma unroll
        for (unsigned ks = 0; ks < 2; ks++) {
            wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a0f, a1f;
            wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> bf;
            wmma::load_matrix_sync(a0f, &Ws[(fm * 16u) * BK + ks * 16u], BK);
            wmma::load_matrix_sync(a1f, &Ws[((fm + 2u) * 16u) * BK + ks * 16u], BK);
            wmma::load_matrix_sync(bf, &As[(ks * 16u) * BT + ft * 16u], BT);
            wmma::mma_sync(c0, a0f, bf, c0);
            wmma::mma_sync(c1, a1f, bf, c1);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(&Cs[(ft * 16u) * BM + fm * 16u], c0, BM, wmma::mem_col_major);
    wmma::store_matrix_sync(&Cs[(ft * 16u) * BM + (fm + 2u) * 16u], c1, BM, wmma::mem_col_major);
    __syncthreads();
    #pragma unroll
    for (int u = 0; u < 16; u++) {
        unsigned idx = tid + (unsigned)u * 256u;
        unsigned t = idx >> 6, m = idx & 63u;
        unsigned row = m0 + m;
        if (row < pc.M) {
            unsigned packed = order[t0 + t];
            if (packed != INV) dst[(size_t)(packed >> 16) * pc.dst_tok_stride + (size_t)(packed & 0xFFFFu) * pc.M + row] = Cs[t * BM + m];
        }
    }
}

// ---- T2 v1 (down): SINGLE-LAUNCH grouped Tensor-core Q5_1 MoE-down GEMM -------
// Twin of gemm_q4k_experts_grouped_tc for the routed-expert DOWN projection,
// whose weight is Q5_1 (gemma ffn_down_exps). Reuses the SAME padded order +
// per-tile expert id (b.padded_order / b.tile_expert) the gate/up GEMM built, so
// no extra sort. Two differences from the Q4_K gate/up kernel:
//   (1) weight dequant is Q5_1 — each 32-wide GEMM K-chunk maps to exactly one
//       Q5_1 block (24 bytes: d|m halfs, 32-bit qh, 16 nibble bytes); value =
//       d*(nib | high-bit) + m, matching dmmv_q5_1_experts_batched bit-for-bit.
//   (2) A is the GeGLU output [P, ef] indexed by WORK-ITEM (token*n_used+slot),
//       not by token — so the A-gather row uses both halves of the packed order
//       entry (the gate/up A was the shared per-token moe_norm row, x_stride=0).
// dst scatter matches gate/up (dst_tok_stride = n_used*n_embd, per-slot *M).
// fp16 -> token-tolerance gate, not bit-identical to the matvec.
struct GroupedTCDownPush { unsigned M, K, slice, n_used, dst_tok_stride; };
extern "C" __global__ void gemm_q5_1_experts_grouped_tc(const unsigned char* a, const float* A, const unsigned* order, const unsigned* tile_expert, float* dst, GroupedTCDownPush pc) {
    const unsigned BM=64u, BT=64u, BK=32u, INV=0xFFFFFFFFu;
    __shared__ half Ws[BM*BK];
    __shared__ half As[BK*BT];
    __shared__ float Cs[BT*BM];
    unsigned expert = tile_expert[blockIdx.y];
    if (expert == INV) return; // unused padded tile
    unsigned m0 = blockIdx.x*BM, t0 = blockIdx.y*BT;
    unsigned bpr = pc.K >> 5;     // Q5_1 blocks per weight row (== nchunk)
    unsigned nchunk = pc.K >> 5;
    unsigned tid = threadIdx.x;
    const unsigned char* a_e = a + (size_t)expert * pc.slice; // this tile's expert weight
    unsigned warp = tid >> 5, fm = warp >> 2, ft = warp & 3u;

    wmma::fragment<wmma::accumulator,16,16,16,float> c0, c1;
    wmma::fill_fragment(c0, 0.0f);
    wmma::fill_fragment(c1, 0.0f);

    for (unsigned c = 0; c < nchunk; c++) {
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            unsigned idx = tid + (unsigned)u * 256u;
            unsigned r = idx >> 5, l = idx & 31u;
            unsigned row = m0 + r;
            float wv = 0.0f;
            if (row < pc.M) {
                const unsigned char* blkp = a_e + (size_t)row * bpr * 24u + (size_t)c * 24u;
                float d = zinc_half_to_float((unsigned short)((unsigned)blkp[0] | ((unsigned)blkp[1] << 8)));
                float m = zinc_half_to_float((unsigned short)((unsigned)blkp[2] | ((unsigned)blkp[3] << 8)));
                unsigned qh = (unsigned)blkp[4] | ((unsigned)blkp[5] << 8) | ((unsigned)blkp[6] << 16) | ((unsigned)blkp[7] << 24);
                const unsigned char* qs = blkp + 8;
                unsigned nib = (l < 16u) ? (unsigned)(qs[l] & 0xFu) : (unsigned)(qs[l - 16u] >> 4);
                unsigned q5 = nib | (((qh >> l) & 1u) << 4);
                wv = d * (float)q5 + m;
            }
            Ws[r * BK + l] = __float2half(wv);
        }
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            unsigned idx = tid + (unsigned)u * 256u;
            unsigned t = idx >> 5, l = idx & 31u;
            unsigned packed = order[t0 + t];
            // A row = work-item (token*n_used + slot) into the [P, K] GeGLU buffer.
            size_t arow = (size_t)(packed >> 16) * pc.n_used + (size_t)(packed & 0xFFFFu);
            As[l * BT + t] = (packed != INV) ? __float2half(A[arow * pc.K + c * 32u + l]) : __float2half(0.0f);
        }
        __syncthreads();
        #pragma unroll
        for (unsigned ks = 0; ks < 2; ks++) {
            wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a0f, a1f;
            wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> bf;
            wmma::load_matrix_sync(a0f, &Ws[(fm * 16u) * BK + ks * 16u], BK);
            wmma::load_matrix_sync(a1f, &Ws[((fm + 2u) * 16u) * BK + ks * 16u], BK);
            wmma::load_matrix_sync(bf, &As[(ks * 16u) * BT + ft * 16u], BT);
            wmma::mma_sync(c0, a0f, bf, c0);
            wmma::mma_sync(c1, a1f, bf, c1);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(&Cs[(ft * 16u) * BM + fm * 16u], c0, BM, wmma::mem_col_major);
    wmma::store_matrix_sync(&Cs[(ft * 16u) * BM + (fm + 2u) * 16u], c1, BM, wmma::mem_col_major);
    __syncthreads();
    #pragma unroll
    for (int u = 0; u < 16; u++) {
        unsigned idx = tid + (unsigned)u * 256u;
        unsigned t = idx >> 6, m = idx & 63u;
        unsigned row = m0 + m;
        if (row < pc.M) {
            unsigned packed = order[t0 + t];
            if (packed != INV) dst[(size_t)(packed >> 16) * pc.dst_tok_stride + (size_t)(packed & 0xFFFFu) * pc.M + row] = Cs[t * BM + m];
        }
    }
}

// ---- T2 qwen MoE-down: grouped TC Q5_K + Q6_K down kernels (harvested; reuse GroupedTCDownPush above) ----
extern "C" __global__ void gemm_q5k_experts_grouped_tc(const unsigned char* a, const float* A, const unsigned* order, const unsigned* tile_expert, float* dst, GroupedTCDownPush pc) {
    const unsigned BM=64u, BT=64u, BK=32u, INV=0xFFFFFFFFu;
    __shared__ half Ws[BM*BK];
    __shared__ half As[BK*BT];
    __shared__ float Cs[BT*BM];
    unsigned expert = tile_expert[blockIdx.y];
    if (expert == INV) return; // unused padded tile
    unsigned m0 = blockIdx.x*BM, t0 = blockIdx.y*BT;
    unsigned bpr = pc.K >> 8;     // Q5_K super-blocks per weight row
    unsigned nchunk = pc.K >> 5;  // 32-chunks per row (== 8 sub-blocks/super-block)
    unsigned tid = threadIdx.x;
    const unsigned char* a_e = a + (size_t)expert * pc.slice; // this tile's expert weight
    unsigned warp = tid >> 5, fm = warp >> 2, ft = warp & 3u;

    wmma::fragment<wmma::accumulator,16,16,16,float> c0, c1;
    wmma::fill_fragment(c0, 0.0f);
    wmma::fill_fragment(c1, 0.0f);

    for (unsigned c = 0; c < nchunk; c++) {
        unsigned sbk = c >> 3, sb8 = c & 7u; // super-block, sub-block (0..7)
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            unsigned idx = tid + (unsigned)u * 256u;
            unsigned r = idx >> 5, l = idx & 31u;
            unsigned row = m0 + r;
            float wv = 0.0f;
            if (row < pc.M) {
                const unsigned char* blk = a_e + (size_t)row * bpr * 176u + (size_t)sbk * 176u;
                float d = zinc_half_to_float((unsigned short)((unsigned)blk[0] | ((unsigned)blk[1] << 8)));
                float dmin = zinc_half_to_float((unsigned short)((unsigned)blk[2] | ((unsigned)blk[3] << 8)));
                const unsigned char* scales = blk + 4;  // 12 bytes (6-bit packed)
                const unsigned char* qh = blk + 16;     // 32 bytes (1 high bit/elem)
                const unsigned char* qs = blk + 48;     // 128 bytes (4-bit low)
                unsigned char sc, mn; zinc_q4k_scale_min((int)sb8, scales, &sc, &mn);
                unsigned char ql = qs[(sb8 >> 1) * 32u + l];
                unsigned nib = (sb8 & 1u) == 0u ? (ql & 0xFu) : (unsigned)(ql >> 4);
                unsigned bit = (qh[l] >> sb8) & 1u;
                unsigned q5 = nib + (bit ? 16u : 0u);
                wv = d * (float)sc * (float)q5 - dmin * (float)mn;
            }
            Ws[r * BK + l] = __float2half(wv);
        }
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            unsigned idx = tid + (unsigned)u * 256u;
            unsigned t = idx >> 5, l = idx & 31u;
            unsigned packed = order[t0 + t];
            // A row = work-item (token*n_used + slot) into the [P, K] SwiGLU buffer.
            size_t arow = (size_t)(packed >> 16) * pc.n_used + (size_t)(packed & 0xFFFFu);
            As[l * BT + t] = (packed != INV) ? __float2half(A[arow * pc.K + c * 32u + l]) : __float2half(0.0f);
        }
        __syncthreads();
        #pragma unroll
        for (unsigned ks = 0; ks < 2; ks++) {
            wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a0f, a1f;
            wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> bf;
            wmma::load_matrix_sync(a0f, &Ws[(fm * 16u) * BK + ks * 16u], BK);
            wmma::load_matrix_sync(a1f, &Ws[((fm + 2u) * 16u) * BK + ks * 16u], BK);
            wmma::load_matrix_sync(bf, &As[(ks * 16u) * BT + ft * 16u], BT);
            wmma::mma_sync(c0, a0f, bf, c0);
            wmma::mma_sync(c1, a1f, bf, c1);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(&Cs[(ft * 16u) * BM + fm * 16u], c0, BM, wmma::mem_col_major);
    wmma::store_matrix_sync(&Cs[(ft * 16u) * BM + (fm + 2u) * 16u], c1, BM, wmma::mem_col_major);
    __syncthreads();
    #pragma unroll
    for (int u = 0; u < 16; u++) {
        unsigned idx = tid + (unsigned)u * 256u;
        unsigned t = idx >> 6, m = idx & 63u;
        unsigned row = m0 + m;
        if (row < pc.M) {
            unsigned packed = order[t0 + t];
            if (packed != INV) dst[(size_t)(packed >> 16) * pc.dst_tok_stride + (size_t)(packed & 0xFFFFu) * pc.M + row] = Cs[t * BM + m];
        }
    }
}

// gemm_q6k_experts_grouped_tc — the DOWN twin of gemm_q5k_experts_grouped_tc for
// the 4/40 qwen36-35b-a3b down layers whose weight is Q6_K (the other 36 are
// Q5_K). Same padded order + tile_expert + wmma core + per-work-item A (the
// SwiGLU output indexed (token*n_used + slot)); ONLY the weight dequant differs.
// Q6_K super-block = 210 bytes / 256 elems: ql[0..127] low 4 bits, qh[128..191]
// high 2 bits, scales[192..207] (16 int8), d[208..209] (f16); value =
// d*int8_scale*(q-32), q = (ql_nibble | qh_bits<<4). The 32-element chunk c maps
// to (super-block c>>3, half (c&7)>>2, group (c&7)&3) — dequant copied from
// dmmv_q6k. fp16 → token-tolerance, not bit-identical to the matvec.
extern "C" __global__ void gemm_q6k_experts_grouped_tc(const unsigned char* a, const float* A, const unsigned* order, const unsigned* tile_expert, float* dst, GroupedTCDownPush pc) {
    const unsigned BM=64u, BT=64u, BK=32u, INV=0xFFFFFFFFu;
    __shared__ half Ws[BM*BK];
    __shared__ half As[BK*BT];
    __shared__ float Cs[BT*BM];
    unsigned expert = tile_expert[blockIdx.y];
    if (expert == INV) return; // unused padded tile
    unsigned m0 = blockIdx.x*BM, t0 = blockIdx.y*BT;
    unsigned bpr = pc.K >> 8;     // Q6_K super-blocks per weight row
    unsigned nchunk = pc.K >> 5;  // 32-chunks per row (8 chunks / super-block)
    unsigned tid = threadIdx.x;
    const unsigned char* a_e = a + (size_t)expert * pc.slice; // this tile's expert weight
    unsigned warp = tid >> 5, fm = warp >> 2, ft = warp & 3u;

    wmma::fragment<wmma::accumulator,16,16,16,float> c0, c1;
    wmma::fill_fragment(c0, 0.0f);
    wmma::fill_fragment(c1, 0.0f);

    for (unsigned c = 0; c < nchunk; c++) {
        unsigned sbk = c >> 3;       // super-block
        unsigned cw = c & 7u;        // chunk within super-block 0..7
        unsigned qhalf = cw >> 2;    // 0..1 (128-elem half; not the `half` type)
        unsigned group = cw & 3u;    // 0..3 (q1..q4)
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            unsigned idx = tid + (unsigned)u * 256u;
            unsigned r = idx >> 5, l = idx & 31u;
            unsigned row = m0 + r;
            float wv = 0.0f;
            if (row < pc.M) {
                const unsigned char* blk = a_e + (size_t)row * bpr * 210u + (size_t)sbk * 210u;
                float d = zinc_half_to_float((unsigned short)((unsigned)blk[208] | ((unsigned)blk[209] << 8)));
                const unsigned char* ql = blk + (size_t)qhalf * 64u;
                const unsigned char* qh = blk + 128u + (size_t)qhalf * 32u;
                const signed char* sc = (const signed char*)(blk + 192u + (size_t)qhalf * 8u);
                unsigned is = l >> 4;
                unsigned qhb = qh[l];
                unsigned q; unsigned sci;
                if (group == 0u) { q = (ql[l] & 0xFu) | (((qhb >> 0) & 3u) << 4); sci = is + 0u; }
                else if (group == 1u) { q = (ql[l + 32u] & 0xFu) | (((qhb >> 2) & 3u) << 4); sci = is + 2u; }
                else if (group == 2u) { q = (ql[l] >> 4) | (((qhb >> 4) & 3u) << 4); sci = is + 4u; }
                else { q = (ql[l + 32u] >> 4) | (((qhb >> 6) & 3u) << 4); sci = is + 6u; }
                wv = d * (float)sc[sci] * ((float)q - 32.0f);
            }
            Ws[r * BK + l] = __float2half(wv);
        }
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            unsigned idx = tid + (unsigned)u * 256u;
            unsigned t = idx >> 5, l = idx & 31u;
            unsigned packed = order[t0 + t];
            size_t arow = (size_t)(packed >> 16) * pc.n_used + (size_t)(packed & 0xFFFFu);
            As[l * BT + t] = (packed != INV) ? __float2half(A[arow * pc.K + c * 32u + l]) : __float2half(0.0f);
        }
        __syncthreads();
        #pragma unroll
        for (unsigned ks = 0; ks < 2; ks++) {
            wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a0f, a1f;
            wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> bf;
            wmma::load_matrix_sync(a0f, &Ws[(fm * 16u) * BK + ks * 16u], BK);
            wmma::load_matrix_sync(a1f, &Ws[((fm + 2u) * 16u) * BK + ks * 16u], BK);
            wmma::load_matrix_sync(bf, &As[(ks * 16u) * BT + ft * 16u], BT);
            wmma::mma_sync(c0, a0f, bf, c0);
            wmma::mma_sync(c1, a1f, bf, c1);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(&Cs[(ft * 16u) * BM + fm * 16u], c0, BM, wmma::mem_col_major);
    wmma::store_matrix_sync(&Cs[(ft * 16u) * BM + (fm + 2u) * 16u], c1, BM, wmma::mem_col_major);
    __syncthreads();
    #pragma unroll
    for (int u = 0; u < 16; u++) {
        unsigned idx = tid + (unsigned)u * 256u;
        unsigned t = idx >> 6, m = idx & 63u;
        unsigned row = m0 + m;
        if (row < pc.M) {
            unsigned packed = order[t0 + t];
            if (packed != INV) dst[(size_t)(packed >> 16) * pc.dst_tok_stride + (size_t)(packed & 0xFFFFu) * pc.M + row] = Cs[t * BM + m];
        }
    }
}


#endif // !ZINC_ROCM: NVIDIA WMMA grouped-expert kernels

// ---- dmmv_q8_0_fast — whole-block-per-thread, d once, float4 x --------------
extern "C" __global__ void dmmv_q8_0_fast(const unsigned char* a, const float* x, float* y, DmmvPush pc) {
    unsigned row = blockIdx.x; if (row >= pc.M) return;
    unsigned tok = blockIdx.y;
    unsigned bpr = pc.K >> 5;
    const unsigned char* arow = a + pc.a_offset + (size_t)row * bpr * 34u;
    unsigned xb0 = (pc.x_offset >> 2) + (size_t)tok * pc.K, tid = threadIdx.x;
    float sum = 0.0f;
    for (unsigned b = tid; b < bpr; b += blockDim.x) {
        const unsigned char* blk = arow + (size_t)b * 34u;
        float d = zinc_half_to_float((unsigned short)((unsigned)blk[0] | ((unsigned)blk[1] << 8)));
        const signed char* qs = (const signed char*)(blk + 2);
        const float4* xb = (const float4*)(x + xb0 + (size_t)b * 32u);
        #pragma unroll
        for (unsigned j = 0; j < 8u; j++) { float4 xx = xb[j]; sum += d * ((float)qs[j*4]*xx.x + (float)qs[j*4+1]*xx.y + (float)qs[j*4+2]*xx.z + (float)qs[j*4+3]*xx.w); }
    }
    sum = zinc_block_reduce_sum(sum);
    if (tid == 0) { unsigned yi = (pc.y_offset >> 2) + (size_t)tok * pc.M + row; if (pc.acc_mode != 0u) y[yi] += sum; else y[yi] = sum; }
}

// dmmv_q8_0_fast with each 34-byte block read as nine aligned dwords instead
// of 34 byte loads. The row must start on 4 bytes: the weight on 4 (the
// loader places every weight 256-byte aligned), K % 64 == 0 and a_offset %
// 4 == 0 (the caller checks both), so block b starts 2 * (b & 1) bytes into
// dword (17 * b) / 2, and an even block's ninth dword ends inside block b + 1
// of the same row. Each thread forms the same products of the same blocks
// in the same order, and the block reduce is the same, so every output word
// is dmmv_q8_0_fast's. ZINC_Q8_DW=0 keeps dmmv_q8_0_fast.
__device__ __forceinline__ float zinc_q8_dot_dw(const unsigned* arow, unsigned b, const float* xrow, float sum) {
    const unsigned* p = arow + ((17u * b) >> 1);
    unsigned w[9];
#pragma unroll
    for (unsigned i = 0u; i < 9u; ++i) w[i] = p[i];
    const bool odd = (b & 1u) != 0u;
    const float d = zinc_half_to_float((unsigned short)(odd ? (w[0] >> 16) : (w[0] & 0xffffu)));
    const float4* xb = (const float4*)(xrow + (size_t)b * 32u);
#pragma unroll
    for (unsigned j = 0; j < 8u; j++) {
        const unsigned q = odd ? w[j + 1u] : (w[j] >> 16) | (w[j + 1u] << 16);
        const float4 xx = xb[j];
        sum += d * ((float)(signed char)(q & 0xffu) * xx.x + (float)(signed char)((q >> 8) & 0xffu) * xx.y +
                    (float)(signed char)((q >> 16) & 0xffu) * xx.z + (float)(signed char)(q >> 24) * xx.w);
    }
    return sum;
}
extern "C" __global__ void dmmv_q8_0_dw(const unsigned char* a, const float* x, float* y, DmmvPush pc) {
    unsigned row = blockIdx.x; if (row >= pc.M) return;
    unsigned tok = blockIdx.y;
    unsigned bpr = pc.K >> 5;
    const unsigned* arow = (const unsigned*)(a + pc.a_offset + (size_t)row * bpr * 34u);
    const float* xrow = x + (pc.x_offset >> 2) + (size_t)tok * pc.K;
    unsigned tid = threadIdx.x;
    float sum = 0.0f;
    for (unsigned b = tid; b < bpr; b += blockDim.x) sum = zinc_q8_dot_dw(arow, b, xrow, sum);
    sum = zinc_block_reduce_sum(sum);
    if (tid == 0) { unsigned yi = (pc.y_offset >> 2) + (size_t)tok * pc.M + row; if (pc.acc_mode != 0u) y[yi] += sum; else y[yi] = sum; }
}

// Fuse two or three independent Q8_0 projections that consume the same input.
// The grid is only concatenated; every output row retains dmmv_q8_0_fast's
// thread mapping and accumulation order.
extern "C" __global__ void dmmv_q8_0_fast_multi(
    const unsigned char* a0, const unsigned char* a1, const unsigned char* a2,
    const float* x, float* y0, float* y1, float* y2, Dmmv3Push pc)
{
    const unsigned bx = blockIdx.x;
    if (bx >= pc.M0 + pc.M1 + pc.M2) return;
    const unsigned char* a;
    float* y;
    unsigned row;
    if (bx < pc.M0) {
        a = a0; y = y0; row = bx;
    } else if (bx < pc.M0 + pc.M1) {
        a = a1; y = y1; row = bx - pc.M0;
    } else {
        a = a2; y = y2; row = bx - pc.M0 - pc.M1;
    }
    const unsigned bpr = pc.K >> 5;
    const unsigned char* arow = a + (size_t)row * bpr * 34u;
    const unsigned tid = threadIdx.x;
    float sum = 0.0f;
    for (unsigned b = tid; b < bpr; b += blockDim.x) {
        const unsigned char* blk = arow + (size_t)b * 34u;
        const float d = zinc_half_to_float(*(const unsigned short*)blk);
        const signed char* qs = (const signed char*)(blk + 2u);
        const float4* xb = (const float4*)(x + (size_t)b * 32u);
        #pragma unroll
        for (unsigned j = 0; j < 8u; ++j) {
            const float4 xx = xb[j];
            sum += d * ((float)qs[j * 4u] * xx.x + (float)qs[j * 4u + 1u] * xx.y + (float)qs[j * 4u + 2u] * xx.z + (float)qs[j * 4u + 3u] * xx.w);
        }
    }
    sum = zinc_block_reduce_sum(sum);
    if (tid == 0u) y[row] = sum;
}

// Two adjacent Q8_0 output rows per block. Both rows reuse the same activation
// loads and share one reduction rendezvous; their per-row accumulation order is
// identical to dmmv_q8_0_fast.
extern "C" __global__ void dmmv_q8_0_mrow2(const unsigned char* a, const float* x, float* y, DmmvPush pc) {
    const unsigned row0 = blockIdx.x * 2u;
    if (row0 >= pc.M) return;
    const unsigned row1 = row0 + 1u;
    const unsigned bpr = pc.K >> 5;
    const unsigned char* arow0 = a + pc.a_offset + (size_t)row0 * bpr * 34u;
    const unsigned char* arow1 = a + pc.a_offset + (size_t)row1 * bpr * 34u;
    const unsigned xb0 = pc.x_offset >> 2;
    const unsigned tid = threadIdx.x;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (unsigned b = tid; b < bpr; b += blockDim.x) {
        const float4* xb = (const float4*)(x + xb0 + (size_t)b * 32u);
        const unsigned char* blk0 = arow0 + (size_t)b * 34u;
        const float d0 = zinc_half_to_float(*(const unsigned short*)blk0);
        const signed char* qs0 = (const signed char*)(blk0 + 2u);
        const bool have1 = row1 < pc.M;
        const unsigned char* blk1 = arow1 + (size_t)b * 34u;
        const float d1 = have1 ? zinc_half_to_float(*(const unsigned short*)blk1) : 0.0f;
        const signed char* qs1 = (const signed char*)(blk1 + 2u);
        #pragma unroll
        for (unsigned j = 0; j < 8u; ++j) {
            const float4 xx = xb[j];
            sum0 += d0 * ((float)qs0[j * 4u] * xx.x + (float)qs0[j * 4u + 1u] * xx.y + (float)qs0[j * 4u + 2u] * xx.z + (float)qs0[j * 4u + 3u] * xx.w);
            if (have1) sum1 += d1 * ((float)qs1[j * 4u] * xx.x + (float)qs1[j * 4u + 1u] * xx.y + (float)qs1[j * 4u + 2u] * xx.z + (float)qs1[j * 4u + 3u] * xx.w);
        }
    }
    zinc_block_reduce_sum_pair(sum0, sum1);
    if (tid == 0u) {
        const unsigned yi = pc.y_offset >> 2;
        if (pc.acc_mode != 0u) {
            y[yi + row0] += sum0;
            if (row1 < pc.M) y[yi + row1] += sum1;
        } else {
            y[yi + row0] = sum0;
            if (row1 < pc.M) y[yi + row1] = sum1;
        }
    }
}

// ---- dmmv_q4k multi-row (perf research, agenda 1: small/mid-M occupancy) -----
// One block computes R output rows, loading each shared x-superblock ONCE and
// reusing it across all R rows -> amortizes x-loads, block launches, and the
// per-thread index math over R rows. Targets M=4096 (proj) / M=12288 (FFN)
// which are launch/occupancy-bound at 15-65% peak in the single-row *_fast.
// Same Q4_K dequant math as dmmv_q4k_fast (validated 1.96e-5 vs naive).
template<int R>
__device__ __forceinline__ void dmmv_q4k_mrow_impl(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) {
    unsigned row0 = blockIdx.x * (unsigned)R;
    if (row0 >= pc.M) return;
    unsigned bpr = pc.K >> 8;
    const float4* xv = (const float4*)(x + (pc.x_offset >> 2));
    unsigned tid = threadIdx.x, itid = tid & 15u, grp = tid >> 4;
    unsigned il = itid >> 2, ir = itid & 3u, v_im = il >> 1, v_in = il & 1u;
    unsigned l0 = 4u * (2u * ir + v_in);
    unsigned q_off = 32u * v_im + l0, y_loc = 64u * v_im + l0, shift = v_im * 16u;
    unsigned ngrp = blockDim.x >> 4;
    unsigned a0 = (pc.a_offset >> 2);
    float sum[R];
    #pragma unroll
    for (int r = 0; r < R; r++) sum[r] = 0.0f;
    for (unsigned i = grp; i < bpr; i += ngrp) {
        unsigned bidx = (i * 256u + y_loc) >> 2, bidx2 = (i * 256u + y_loc + 128u) >> 2;
        float4 by0 = xv[bidx], by1 = xv[bidx + 8u], by2 = xv[bidx2], by3 = xv[bidx2 + 8u];
        #pragma unroll
        for (int r = 0; r < R; r++) {
            unsigned row = row0 + (unsigned)r;
            if (row >= pc.M) continue;
            unsigned blk = a0 + row * bpr * 36u + i * 36u;
            unsigned dd = a_u32[blk];
            float d = zinc_half_to_float((unsigned short)(dd & 0xFFFF));
            float dm = zinc_half_to_float((unsigned short)(dd >> 16));
            unsigned sc0 = a_u32[blk + 1u], sc1 = a_u32[blk + 2u], sc2 = a_u32[blk + 3u];
            unsigned qs0 = a_u32[blk + 4u + (q_off >> 2)], qs1 = a_u32[blk + 4u + (q_off >> 2) + 16u];
            unsigned s0 = sc0 >> shift, s1 = sc1 >> shift, s2 = sc2 >> shift;
            float f0 = d*(float)(s0&0x3Fu), b0 = dm*(float)(s1&0x3Fu);
            float f1 = d*(float)((s0>>8)&0x3Fu), b1 = dm*(float)((s1>>8)&0x3Fu);
            float f2 = d*(float)((s2&0xFu)|((s0&0xC0u)>>2)), b2 = dm*(float)(((s2&0xF0u)>>4)|((s1&0xC0u)>>2));
            float f3 = d*(float)(((s2>>8)&0xFu)|(((s0>>8)&0xC0u)>>2)), b3 = dm*(float)((((s2>>8)&0xF0u)>>4)|(((s1>>8)&0xC0u)>>2));
            float s = 0.0f;
            s += (f0*(float)(qs0&0xFu)-b0)*by0.x + (f0*(float)((qs0>>8)&0xFu)-b0)*by0.y + (f0*(float)((qs0>>16)&0xFu)-b0)*by0.z + (f0*(float)((qs0>>24)&0xFu)-b0)*by0.w;
            s += (f1*(float)((qs0>>4)&0xFu)-b1)*by1.x + (f1*(float)((qs0>>12)&0xFu)-b1)*by1.y + (f1*(float)((qs0>>20)&0xFu)-b1)*by1.z + (f1*(float)((qs0>>28)&0xFu)-b1)*by1.w;
            s += (f2*(float)(qs1&0xFu)-b2)*by2.x + (f2*(float)((qs1>>8)&0xFu)-b2)*by2.y + (f2*(float)((qs1>>16)&0xFu)-b2)*by2.z + (f2*(float)((qs1>>24)&0xFu)-b2)*by2.w;
            s += (f3*(float)((qs1>>4)&0xFu)-b3)*by3.x + (f3*(float)((qs1>>12)&0xFu)-b3)*by3.y + (f3*(float)((qs1>>20)&0xFu)-b3)*by3.z + (f3*(float)((qs1>>28)&0xFu)-b3)*by3.w;
            sum[r] += s;
        }
    }
    #pragma unroll
    for (int r = 0; r < R; r++) {
        float t = zinc_block_reduce_sum(sum[r]);
        if (tid == 0) {
            unsigned row = row0 + (unsigned)r;
            if (row < pc.M) { unsigned yi = (pc.y_offset >> 2) + row; if (pc.acc_mode != 0u) y[yi] += t; else y[yi] = t; }
        }
        __syncthreads();
    }
}
extern "C" __global__ void dmmv_q4k_mr2(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q4k_mrow_impl<2>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q4k_mr4(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q4k_mrow_impl<4>(a_u32, x, y, pc); }

// ---- dmmv_q4k_btok (Effort 28) — token-BATCH matvec: read ONE weight row once,
// reuse its dequant across B token x-vectors -> B outputs. The TRANSPOSE of
// dmmv_q4k_mrow (which reads one x across R weight rows). Targets batched DECODE
// at small B (2..8): the 64x64 gemm_q4k_tiled_v2 wastes 56-62/64 row-slots and
// goes COMPUTE-bound on tile padding (head-to-head: B=8 100% util, slow). This
// reads each Q4_K weight row ONCE (the dominant decode traffic) and amortizes the
// dequant across the B tokens -> bandwidth-bound, no tile waste. x token-major
// [B,K], y token-major [B,M]. Same Q4_K dequant arithmetic as dmmv_q4k_fast
// (bit-exact); per-token reduction matches dmmv_q4k_fast so btok at row b ==
// dmmv_q4k_fast on x[b] (the B==1 path) bit-for-bit -> ARGMAX-identical to gemm.
template<int B>
__device__ __forceinline__ void dmmv_q4k_btok_impl(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) {
    unsigned row = blockIdx.x;
    if (row >= pc.M) return;
    unsigned bpr = pc.K >> 8;
    unsigned tid = threadIdx.x, itid = tid & 15u, grp = tid >> 4;
    unsigned il = itid >> 2, ir = itid & 3u, v_im = il >> 1, v_in = il & 1u;
    unsigned l0 = 4u * (2u * ir + v_in);
    unsigned q_off = 32u * v_im + l0, y_loc = 64u * v_im + l0, shift = v_im * 16u;
    unsigned ngrp = blockDim.x >> 4;
    unsigned a0 = (pc.a_offset >> 2), xo = (pc.x_offset >> 2);
    float sum[B];
    #pragma unroll
    for (int b = 0; b < B; b++) sum[b] = 0.0f;
    for (unsigned i = grp; i < bpr; i += ngrp) {
        // weight superblock for `row` — read + dequant ONCE, reuse across B tokens.
        unsigned blk = a0 + row * bpr * 36u + i * 36u;
        unsigned dd = a_u32[blk];
        float d = zinc_half_to_float((unsigned short)(dd & 0xFFFF));
        float dm = zinc_half_to_float((unsigned short)(dd >> 16));
        unsigned sc0 = a_u32[blk + 1u], sc1 = a_u32[blk + 2u], sc2 = a_u32[blk + 3u];
        unsigned qs0 = a_u32[blk + 4u + (q_off >> 2)], qs1 = a_u32[blk + 4u + (q_off >> 2) + 16u];
        unsigned s0 = sc0 >> shift, s1 = sc1 >> shift, s2 = sc2 >> shift;
        float f0 = d*(float)(s0&0x3Fu), b0 = dm*(float)(s1&0x3Fu);
        float f1 = d*(float)((s0>>8)&0x3Fu), b1 = dm*(float)((s1>>8)&0x3Fu);
        float f2 = d*(float)((s2&0xFu)|((s0&0xC0u)>>2)), b2 = dm*(float)(((s2&0xF0u)>>4)|((s1&0xC0u)>>2));
        float f3 = d*(float)(((s2>>8)&0xFu)|(((s0>>8)&0xC0u)>>2)), b3 = dm*(float)((((s2>>8)&0xF0u)>>4)|(((s1>>8)&0xC0u)>>2));
        unsigned bidx = (i * 256u + y_loc) >> 2, bidx2 = (i * 256u + y_loc + 128u) >> 2;
        #pragma unroll
        for (int b = 0; b < B; b++) {
            const float4* xv = (const float4*)(x + (unsigned)b * pc.K + xo);
            float4 by0 = xv[bidx], by1 = xv[bidx + 8u], by2 = xv[bidx2], by3 = xv[bidx2 + 8u];
            float s = 0.0f;
            s += (f0*(float)(qs0&0xFu)-b0)*by0.x + (f0*(float)((qs0>>8)&0xFu)-b0)*by0.y + (f0*(float)((qs0>>16)&0xFu)-b0)*by0.z + (f0*(float)((qs0>>24)&0xFu)-b0)*by0.w;
            s += (f1*(float)((qs0>>4)&0xFu)-b1)*by1.x + (f1*(float)((qs0>>12)&0xFu)-b1)*by1.y + (f1*(float)((qs0>>20)&0xFu)-b1)*by1.z + (f1*(float)((qs0>>28)&0xFu)-b1)*by1.w;
            s += (f2*(float)(qs1&0xFu)-b2)*by2.x + (f2*(float)((qs1>>8)&0xFu)-b2)*by2.y + (f2*(float)((qs1>>16)&0xFu)-b2)*by2.z + (f2*(float)((qs1>>24)&0xFu)-b2)*by2.w;
            s += (f3*(float)((qs1>>4)&0xFu)-b3)*by3.x + (f3*(float)((qs1>>12)&0xFu)-b3)*by3.y + (f3*(float)((qs1>>20)&0xFu)-b3)*by3.z + (f3*(float)((qs1>>28)&0xFu)-b3)*by3.w;
            sum[b] += s;
        }
    }
    #pragma unroll
    for (int b = 0; b < B; b++) {
        float t = zinc_block_reduce_sum(sum[b]);
        if (tid == 0) {
            unsigned yi = (pc.y_offset >> 2) + (unsigned)b * pc.M + row;
            if (pc.acc_mode != 0u) y[yi] += t; else y[yi] = t;
        }
        __syncthreads();
    }
}
extern "C" __global__ void dmmv_q4k_btok2(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q4k_btok_impl<2>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q4k_btok3(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q4k_btok_impl<3>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q4k_btok4(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q4k_btok_impl<4>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q4k_btok5(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q4k_btok_impl<5>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q4k_btok6(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q4k_btok_impl<6>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q4k_btok7(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q4k_btok_impl<7>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q4k_btok8(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q4k_btok_impl<8>(a_u32, x, y, pc); }
// Effort 28: higher-B (9..16) — btok stays bandwidth-bound (one weight read
// amortized over B tokens) up to the Q4_K roofline crossover (~B≈27), so it
// keeps beating the 64×64 tile GEMM's padded compute in the B>8 serving regime.
extern "C" __global__ void dmmv_q4k_btok9(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q4k_btok_impl<9>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q4k_btok10(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q4k_btok_impl<10>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q4k_btok11(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q4k_btok_impl<11>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q4k_btok12(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q4k_btok_impl<12>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q4k_btok13(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q4k_btok_impl<13>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q4k_btok14(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q4k_btok_impl<14>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q4k_btok15(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q4k_btok_impl<15>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q4k_btok16(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q4k_btok_impl<16>(a_u32, x, y, pc); }
// Effort 28: B=17..24 — extend btok up to (just below) the ~B≈27 Q4_K roofline
// crossover so the B=17..24 serving regime keeps the bandwidth-bound matvec
// instead of falling back to the padded 64×64 tile GEMM.
extern "C" __global__ void dmmv_q4k_btok17(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q4k_btok_impl<17>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q4k_btok18(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q4k_btok_impl<18>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q4k_btok19(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q4k_btok_impl<19>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q4k_btok20(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q4k_btok_impl<20>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q4k_btok21(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q4k_btok_impl<21>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q4k_btok22(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q4k_btok_impl<22>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q4k_btok23(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q4k_btok_impl<23>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q4k_btok24(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q4k_btok_impl<24>(a_u32, x, y, pc); }
// Effort 28: B=25..27 — pin the upper edge of the ~B≈27 Q4_K roofline crossover
// empirically. `sum[B]` register pressure grows here, so whether btok still beats
// the 64×64 tile GEMM at B=25..27 is decided by a clean in-process BTOK_TIMING A/B.
extern "C" __global__ void dmmv_q4k_btok25(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q4k_btok_impl<25>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q4k_btok26(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q4k_btok_impl<26>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q4k_btok27(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q4k_btok_impl<27>(a_u32, x, y, pc); }

// ---- dmmv_q6k_btok (Effort 28) — Q6_K token-BATCH matvec ---------------------
// The Q6_K analog of dmmv_q4k_btok: read each Q6_K weight row's superblock + its
// dequant ONCE, reuse across B token x-vectors. Targets gemma-31b's ffn_down
// (Q6_K) decode GEMM, which otherwise hits the tile-padding gemm_q6k_tiled_v2 at
// small B. Same per-element Q6_K dequant as dmmv_q6k_fast; per-token local sum
// then sum[t] += s (the proven dmmv_q4k_btok reduction pattern) → token-identical
// to dmmv_q6k_fast on x[t]. x token-major [B,K], y token-major [B,M].
// Inkling verification carries each lane's running sum across blocks to
// match the single-token output head's accumulation order.
template<int B, bool scalar_order = false>
__device__ __forceinline__ void dmmv_q6k_btok_impl(const unsigned char* a, const float* x, float* y, DmmvPush pc) {
    unsigned row = blockIdx.x;
    if (row >= pc.M) return;
    unsigned bpr = pc.K >> 8;
    const unsigned char* arow = a + pc.a_offset + (size_t)row * bpr * 210u;
    unsigned tid = threadIdx.x, itid = tid & 15u, ix = tid >> 4;
    unsigned half_id = itid >> 3, local_id = itid & 7u, e_start = local_id * 4u, is = e_start >> 4;
    unsigned xvib = (half_id * 128u + e_start) >> 2, ngrp = blockDim.x >> 4;
    unsigned xo = (pc.x_offset >> 2);
    float sum[B];
    #pragma unroll
    for (int t = 0; t < B; t++) sum[t] = 0.0f;
    for (unsigned bi = ix; bi < bpr; bi += ngrp) {
        const unsigned char* bb = arow + (size_t)bi * 210u;
        float d = zinc_half_to_float((unsigned short)((unsigned)bb[208] | ((unsigned)bb[209] << 8)));
        const unsigned char* ql = bb + half_id * 64u;
        const unsigned char* qh = bb + 128u + half_id * 32u;
        const signed char* sc = (const signed char*)(bb + 192u + half_id * 8u);
        float ds0 = d * (float)sc[is], ds2 = d * (float)sc[is + 2], ds4 = d * (float)sc[is + 4], ds6 = d * (float)sc[is + 6];
        // dequant the 4 quads ONCE (weight-only) — reused across all B tokens.
        float q1[4], q2[4], q3[4], q4[4];
        #pragma unroll
        for (unsigned li = 0; li < 4u; li++) {
            unsigned l = e_start + li, qllo = ql[l], qlhi = ql[l + 32u], qhv = qh[l];
            q1[li] = (float)((qllo & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32.0f;
            q2[li] = (float)((qlhi & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32.0f;
            q3[li] = (float)((qllo >> 4) | (((qhv >> 4) & 3u) << 4)) - 32.0f;
            q4[li] = (float)((qlhi >> 4) | (((qhv >> 6) & 3u) << 4)) - 32.0f;
        }
        unsigned xb = (bi * 256u) / 4u + xvib;
        #pragma unroll
        for (int t = 0; t < B; t++) {
            const float4* xv = (const float4*)(x + (unsigned)t * pc.K + xo);
            float4 bx0 = xv[xb], bx32 = xv[xb + 8u], bx64 = xv[xb + 16u], bx96 = xv[xb + 24u];
            float s = scalar_order ? sum[t] : 0.0f;
            #pragma unroll
            for (unsigned li = 0; li < 4u; li++)
                s += ds0 * q1[li] * (&bx0.x)[li] + ds2 * q2[li] * (&bx32.x)[li] + ds4 * q3[li] * (&bx64.x)[li] + ds6 * q4[li] * (&bx96.x)[li];
            if constexpr (scalar_order) sum[t] = s;
            else sum[t] += s;
        }
    }
    #pragma unroll
    for (int t = 0; t < B; t++) {
        float r = zinc_block_reduce_sum(sum[t]);
        if (tid == 0) {
            unsigned yi = (pc.y_offset >> 2) + (unsigned)t * pc.M + row;
            if (pc.acc_mode != 0u) y[yi] += r; else y[yi] = r;
        }
        __syncthreads();
    }
}
extern "C" __global__ void dmmv_q6k_btok2(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q6k_btok_impl<2>(a, x, y, pc); }
extern "C" __global__ void dmmv_q6k_btok3(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q6k_btok_impl<3>(a, x, y, pc); }
extern "C" __global__ void dmmv_q6k_btok4(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q6k_btok_impl<4>(a, x, y, pc); }
extern "C" __global__ void dmmv_q6k_btok5(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q6k_btok_impl<5>(a, x, y, pc); }
extern "C" __global__ void dmmv_q6k_btok6(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q6k_btok_impl<6>(a, x, y, pc); }
extern "C" __global__ void dmmv_q6k_btok7(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q6k_btok_impl<7>(a, x, y, pc); }
extern "C" __global__ void dmmv_q6k_btok8(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q6k_btok_impl<8>(a, x, y, pc); }
extern "C" __global__ void dmmv_q6k_btok9(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q6k_btok_impl<9>(a, x, y, pc); }
extern "C" __global__ void dmmv_q6k_btok10(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q6k_btok_impl<10>(a, x, y, pc); }
extern "C" __global__ void dmmv_q6k_btok11(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q6k_btok_impl<11>(a, x, y, pc); }
extern "C" __global__ void dmmv_q6k_btok12(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q6k_btok_impl<12>(a, x, y, pc); }
extern "C" __global__ void dmmv_q6k_btok13(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q6k_btok_impl<13>(a, x, y, pc); }
extern "C" __global__ void dmmv_q6k_btok14(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q6k_btok_impl<14>(a, x, y, pc); }
extern "C" __global__ void dmmv_q6k_btok15(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q6k_btok_impl<15>(a, x, y, pc); }
extern "C" __global__ void dmmv_q6k_btok16(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q6k_btok_impl<16>(a, x, y, pc); }
extern "C" __global__ void dmmv_q6k_btok17(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q6k_btok_impl<17>(a, x, y, pc); }
extern "C" __global__ void dmmv_q6k_btok18(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q6k_btok_impl<18>(a, x, y, pc); }
extern "C" __global__ void dmmv_q6k_btok19(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q6k_btok_impl<19>(a, x, y, pc); }
extern "C" __global__ void dmmv_q6k_btok20(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q6k_btok_impl<20>(a, x, y, pc); }
extern "C" __global__ void dmmv_q6k_btok21(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q6k_btok_impl<21>(a, x, y, pc); }
extern "C" __global__ void dmmv_q6k_btok22(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q6k_btok_impl<22>(a, x, y, pc); }
extern "C" __global__ void dmmv_q6k_btok23(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q6k_btok_impl<23>(a, x, y, pc); }
extern "C" __global__ void dmmv_q6k_btok24(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q6k_btok_impl<24>(a, x, y, pc); }
extern "C" __global__ void dmmv_q6k_btok25(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q6k_btok_impl<25>(a, x, y, pc); }
extern "C" __global__ void dmmv_q6k_btok26(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q6k_btok_impl<26>(a, x, y, pc); }
extern "C" __global__ void dmmv_q6k_btok27(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q6k_btok_impl<27>(a, x, y, pc); }

// ---- dmmv_q5k_btok (Effort 28) — Q5_K token-BATCH matvec ---------------------
// The Q5_K analog: read each Q5_K weight row's superblock + dequant ONCE, reuse
// across B tokens. Same per-element Q5_K dequant (qh 5th-bit promote) as
// dmmv_q5k_fast; per-token local sum then sum[t] += s → token-identical to
// dmmv_q5k_fast on x[t]. x token-major [B,K], y token-major [B,M].
template<int B>
__device__ __forceinline__ void dmmv_q5k_btok_impl(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) {
    unsigned row = blockIdx.x;
    if (row >= pc.M) return;
    unsigned bpr = pc.K >> 8;
    unsigned a_base = (pc.a_offset >> 2) + row * bpr * 44u;
    unsigned tid = threadIdx.x, itid = tid & 15u, grp = tid >> 4;
    unsigned il = itid >> 2, ir = itid & 3u, v_im = il >> 1, v_in = il & 1u;
    unsigned l0 = 4u * (2u * ir + v_in);
    unsigned q_off = 32u * v_im + l0, y_loc = 64u * v_im + l0, shift = v_im * 16u, ngrp = blockDim.x >> 4;
    unsigned sba = 2u*v_im, sbb = 2u*v_im+1u, sbc = 2u*v_im+4u, sbd = 2u*v_im+5u;
    unsigned xo = (pc.x_offset >> 2);
    float sum[B];
    #pragma unroll
    for (int t = 0; t < B; t++) sum[t] = 0.0f;
    for (unsigned i = grp; i < bpr; i += ngrp) {
        unsigned blk = a_base + i * 44u, dd = a_u32[blk];
        float d = zinc_half_to_float((unsigned short)(dd & 0xFFFF)), dm = zinc_half_to_float((unsigned short)(dd >> 16));
        unsigned sc0 = a_u32[blk+1u], sc1 = a_u32[blk+2u], sc2 = a_u32[blk+3u];
        unsigned qh = a_u32[blk + 4u + (l0 >> 2)];
        unsigned qs0 = a_u32[blk + 12u + (q_off >> 2)], qs1 = a_u32[blk + 12u + (q_off >> 2) + 16u];
        unsigned s0=sc0>>shift, s1=sc1>>shift, s2=sc2>>shift;
        float f0=d*(float)(s0&0x3Fu), b0=dm*(float)(s1&0x3Fu);
        float f1=d*(float)((s0>>8)&0x3Fu), b1=dm*(float)((s1>>8)&0x3Fu);
        float f2=d*(float)((s2&0xFu)|((s0&0xC0u)>>2)), b2=dm*(float)(((s2&0xF0u)>>4)|((s1&0xC0u)>>2));
        float f3=d*(float)(((s2>>8)&0xFu)|(((s0>>8)&0xC0u)>>2)), b3=dm*(float)((((s2>>8)&0xF0u)>>4)|(((s1>>8)&0xC0u)>>2));
        // dequant the 16 nibbles ONCE (weight-only, qh 5th-bit promote) — reused
        // across all B tokens. v0[j] = group-0 quad lane j, etc. (matches the Q5
        // macro in dmmv_q5k_fast: nibble + 16*qh_bit).
        #define Q5B(q,sh,sb,j) ((float)(((q)>>(sh))&0xFu) + 16.0f*(float)(((qh)>>((sb)+(j)*8u))&1u))
        float v0[4] = { Q5B(qs0,0,sba,0), Q5B(qs0,8,sba,1), Q5B(qs0,16,sba,2), Q5B(qs0,24,sba,3) };
        float v1[4] = { Q5B(qs0,4,sbb,0), Q5B(qs0,12,sbb,1), Q5B(qs0,20,sbb,2), Q5B(qs0,28,sbb,3) };
        float v2[4] = { Q5B(qs1,0,sbc,0), Q5B(qs1,8,sbc,1), Q5B(qs1,16,sbc,2), Q5B(qs1,24,sbc,3) };
        float v3[4] = { Q5B(qs1,4,sbd,0), Q5B(qs1,12,sbd,1), Q5B(qs1,20,sbd,2), Q5B(qs1,28,sbd,3) };
        #undef Q5B
        unsigned bidx = (i*256u + y_loc) >> 2, bidx2 = (i*256u + y_loc + 128u) >> 2;
        #pragma unroll
        for (int t = 0; t < B; t++) {
            const float4* xv = (const float4*)(x + (unsigned)t * pc.K + xo);
            float4 by0=xv[bidx], by1=xv[bidx+8u], by2=xv[bidx2], by3=xv[bidx2+8u];
            float s = 0.0f;
            s += (f0*v0[0]-b0)*by0.x + (f0*v0[1]-b0)*by0.y + (f0*v0[2]-b0)*by0.z + (f0*v0[3]-b0)*by0.w;
            s += (f1*v1[0]-b1)*by1.x + (f1*v1[1]-b1)*by1.y + (f1*v1[2]-b1)*by1.z + (f1*v1[3]-b1)*by1.w;
            s += (f2*v2[0]-b2)*by2.x + (f2*v2[1]-b2)*by2.y + (f2*v2[2]-b2)*by2.z + (f2*v2[3]-b2)*by2.w;
            s += (f3*v3[0]-b3)*by3.x + (f3*v3[1]-b3)*by3.y + (f3*v3[2]-b3)*by3.z + (f3*v3[3]-b3)*by3.w;
            sum[t] += s;
        }
    }
    if constexpr (B <= 4) {
        zinc_block_reduce_sum_many<B>(sum);
        if (tid == 0) {
            #pragma unroll
            for (int t = 0; t < B; t++) {
                unsigned yi = (pc.y_offset >> 2) + (unsigned)t * pc.M + row;
                if (pc.acc_mode != 0u) y[yi] += sum[t]; else y[yi] = sum[t];
            }
        }
    } else {
        #pragma unroll
        for (int t = 0; t < B; t++) {
            float r = zinc_block_reduce_sum(sum[t]);
            if (tid == 0) {
                unsigned yi = (pc.y_offset >> 2) + (unsigned)t * pc.M + row;
                if (pc.acc_mode != 0u) y[yi] += r; else y[yi] = r;
            }
            __syncthreads();
        }
    }
}
extern "C" __global__ void dmmv_q5k_btok2(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q5k_btok_impl<2>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q5k_btok3(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q5k_btok_impl<3>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q5k_btok4(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q5k_btok_impl<4>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q5k_btok5(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q5k_btok_impl<5>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q5k_btok6(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q5k_btok_impl<6>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q5k_btok7(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q5k_btok_impl<7>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q5k_btok8(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q5k_btok_impl<8>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q5k_btok9(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q5k_btok_impl<9>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q5k_btok10(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q5k_btok_impl<10>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q5k_btok11(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q5k_btok_impl<11>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q5k_btok12(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q5k_btok_impl<12>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q5k_btok13(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q5k_btok_impl<13>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q5k_btok14(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q5k_btok_impl<14>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q5k_btok15(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q5k_btok_impl<15>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q5k_btok16(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q5k_btok_impl<16>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q5k_btok17(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q5k_btok_impl<17>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q5k_btok18(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q5k_btok_impl<18>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q5k_btok19(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q5k_btok_impl<19>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q5k_btok20(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q5k_btok_impl<20>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q5k_btok21(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q5k_btok_impl<21>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q5k_btok22(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q5k_btok_impl<22>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q5k_btok23(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q5k_btok_impl<23>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q5k_btok24(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q5k_btok_impl<24>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q5k_btok25(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q5k_btok_impl<25>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q5k_btok26(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q5k_btok_impl<26>(a_u32, x, y, pc); }
extern "C" __global__ void dmmv_q5k_btok27(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) { dmmv_q5k_btok_impl<27>(a_u32, x, y, pc); }

// ---- dmmv_q8_0_btok (Effort 28) — Q8_0 token-BATCH matvec --------------------
// The Q8_0 analog: read each Q8_0 block (d + 32 int8) ONCE, reuse across B tokens.
// Each token's sum takes dmmv_q8_0_fast's additions in its order, so at
// dmmv_q8_0_fast's block size it is token-identical to it. x/y token-major.
// With TR the B sums share one zinc_block_sums (bit-identical).
template<int B, bool TR = false>
__device__ __forceinline__ void dmmv_q8_0_btok_impl(const unsigned char* a, const float* x, float* y, DmmvPush pc) {
    unsigned row = blockIdx.x;
    if (row >= pc.M) return;
    unsigned bpr = pc.K >> 5;
    const unsigned char* arow = a + pc.a_offset + (size_t)row * bpr * 34u;
    unsigned xb0 = pc.x_offset >> 2, tid = threadIdx.x;
    float sum[B];
    #pragma unroll
    for (int t = 0; t < B; t++) sum[t] = 0.0f;
    for (unsigned bi = tid; bi < bpr; bi += blockDim.x) {
        const unsigned char* blk = arow + (size_t)bi * 34u;
        float d = zinc_half_to_float((unsigned short)((unsigned)blk[0] | ((unsigned)blk[1] << 8)));
        const signed char* qs = (const signed char*)(blk + 2);
        #pragma unroll
        for (int t = 0; t < B; t++) {
            const float4* xb = (const float4*)(x + (unsigned)t * pc.K + xb0 + (size_t)bi * 32u);
            #pragma unroll
            for (unsigned j = 0; j < 8u; j++) { float4 xx = xb[j]; sum[t] += d * ((float)qs[j*4]*xx.x + (float)qs[j*4+1]*xx.y + (float)qs[j*4+2]*xx.z + (float)qs[j*4+3]*xx.w); }
        }
    }
    if constexpr (TR) {
        constexpr int C = zinc_btok_pad<B>();
        __shared__ float sh[32][C];
        float v[C];
        #pragma unroll
        for (int t = 0; t < C; t++) v[t] = t < B ? sum[t] : 0.0f;
        zinc_block_sums<C>(v, sh, [&](unsigned t, float r) {
            if (t < (unsigned)B) {
                const unsigned yi = (pc.y_offset >> 2) + t * pc.M + row;
                if (pc.acc_mode != 0u) y[yi] += r; else y[yi] = r;
            }
        });
    } else {
        #pragma unroll
        for (int t = 0; t < B; t++) {
            float r = zinc_block_reduce_sum(sum[t]);
            if (tid == 0) {
                unsigned yi = (pc.y_offset >> 2) + (unsigned)t * pc.M + row;
                if (pc.acc_mode != 0u) y[yi] += r; else y[yi] = r;
            }
            __syncthreads();
        }
    }
}
extern "C" __global__ void dmmv_q8_0_btok2(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_impl<2>(a, x, y, pc); }
extern "C" __global__ void dmmv_q8_0_btok3(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_impl<3>(a, x, y, pc); }
extern "C" __global__ void dmmv_q8_0_btok4(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_impl<4>(a, x, y, pc); }
extern "C" __global__ void dmmv_q8_0_btok5(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_impl<5>(a, x, y, pc); }
extern "C" __global__ void dmmv_q8_0_btok6(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_impl<6>(a, x, y, pc); }
extern "C" __global__ void dmmv_q8_0_btok7(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_impl<7>(a, x, y, pc); }
extern "C" __global__ void dmmv_q8_0_btok8(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_impl<8>(a, x, y, pc); }
extern "C" __global__ void dmmv_q8_0_btok9(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_impl<9>(a, x, y, pc); }
extern "C" __global__ void dmmv_q8_0_btok10(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_impl<10>(a, x, y, pc); }
extern "C" __global__ void dmmv_q8_0_btok11(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_impl<11>(a, x, y, pc); }
extern "C" __global__ void dmmv_q8_0_btok12(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_impl<12>(a, x, y, pc); }
extern "C" __global__ void dmmv_q8_0_btok13(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_impl<13>(a, x, y, pc); }
extern "C" __global__ void dmmv_q8_0_btok14(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_impl<14>(a, x, y, pc); }
extern "C" __global__ void dmmv_q8_0_btok15(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_impl<15>(a, x, y, pc); }
extern "C" __global__ void dmmv_q8_0_btok16(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_impl<16>(a, x, y, pc); }
extern "C" __global__ void dmmv_q8_0_btok17(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_impl<17>(a, x, y, pc); }
extern "C" __global__ void dmmv_q8_0_btok18(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_impl<18>(a, x, y, pc); }
extern "C" __global__ void dmmv_q8_0_btok19(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_impl<19>(a, x, y, pc); }
extern "C" __global__ void dmmv_q8_0_btok20(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_impl<20>(a, x, y, pc); }
extern "C" __global__ void dmmv_q8_0_btok21(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_impl<21>(a, x, y, pc); }
extern "C" __global__ void dmmv_q8_0_btok22(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_impl<22>(a, x, y, pc); }
extern "C" __global__ void dmmv_q8_0_btok23(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_impl<23>(a, x, y, pc); }
extern "C" __global__ void dmmv_q8_0_btok24(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_impl<24>(a, x, y, pc); }
extern "C" __global__ void dmmv_q8_0_btok25(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_impl<25>(a, x, y, pc); }
extern "C" __global__ void dmmv_q8_0_btok26(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_impl<26>(a, x, y, pc); }
extern "C" __global__ void dmmv_q8_0_btok27(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_impl<27>(a, x, y, pc); }
#define ZINC_Q8_0_BTOK_TR(B) \
    extern "C" __global__ void dmmv_q8_0_btok##B##_tr(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_impl<B, true>(a, x, y, pc); } \
    extern "C" __global__ void __launch_bounds__(64) dmmv_q8_0_btok##B##_r4_tr(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_rows_impl<B, 4, true>(a, x, y, pc); }

// Several rows per block (R): each thread's activation loads serve all R rows,
// which divides by R the cache traffic that bounds dmmv_q8_0_btok_impl at a
// few tokens (it rereads B tokens of activations per row). Each (row, token)
// keeps dmmv_q8_0_fast's thread mapping, per-block arithmetic and reduction
// order (two wave sums, added in thread 0), so the results stay bit-identical
// to it. Block = 64 threads. With TR the wave sums take zinc_warp_sums.
template<int B, int R, bool TR = false>
__device__ __forceinline__ void dmmv_q8_0_btok_rows_impl(const unsigned char* a, const float* x, float* y, DmmvPush pc) {
    const unsigned row0 = blockIdx.x * (unsigned)R;
    if (row0 >= pc.M) return;
    const unsigned bpr = pc.K >> 5;
    const unsigned xb0 = pc.x_offset >> 2, tid = threadIdx.x;
    const unsigned char* arow[R];
    #pragma unroll
    for (int r = 0; r < R; r++) arow[r] = a + pc.a_offset + (size_t)min(row0 + (unsigned)r, pc.M - 1u) * bpr * 34u;
    float sum[R][B];
    #pragma unroll
    for (int r = 0; r < R; r++) {
        #pragma unroll
        for (int t = 0; t < B; t++) sum[r][t] = 0.0f;
    }
    for (unsigned bi = tid; bi < bpr; bi += 64u) {
        float d[R];
        const signed char* qs[R];
        #pragma unroll
        for (int r = 0; r < R; r++) {
            const unsigned char* blk = arow[r] + (size_t)bi * 34u;
            d[r] = zinc_half_to_float((unsigned short)((unsigned)blk[0] | ((unsigned)blk[1] << 8)));
            qs[r] = (const signed char*)(blk + 2);
        }
        constexpr int kJ = B >= ZINC_BTOK_JB ? ZINC_BTOK_JU : 8; // see ZINC_BTOK_JB
        #pragma unroll kJ
        for (unsigned j = 0; j < 8u; j++) {
            float4 xx[B];
            #pragma unroll
            for (int t = 0; t < B; t++) xx[t] = ((const float4*)(x + (unsigned)t * pc.K + xb0 + (size_t)bi * 32u))[j];
            #pragma unroll
            for (int r = 0; r < R; r++) {
                const float q0 = (float)qs[r][j*4], q1 = (float)qs[r][j*4+1], q2 = (float)qs[r][j*4+2], q3 = (float)qs[r][j*4+3];
                #pragma unroll
                for (int t = 0; t < B; t++) sum[r][t] += d[r] * (q0*xx[t].x + q1*xx[t].y + q2*xx[t].z + q3*xx[t].w);
            }
        }
    }
    __shared__ float sh[2][R * B];
    const unsigned lane = tid & 31u, wid = tid >> 5;
    if constexpr (TR) {
        zinc_warp_sums_store<R * B>(&sum[0][0], sh[wid], lane);
    } else {
        #pragma unroll
        for (int r = 0; r < R; r++) {
            #pragma unroll
            for (int t = 0; t < B; t++) {
                const float v = zinc_warp_reduce_sum(sum[r][t]);
                if (lane == 0) sh[wid][r * B + t] = v;
            }
        }
    }
    __syncthreads();
    if (tid < (unsigned)(R * B)) {
        const unsigned r = tid / (unsigned)B, t = tid % (unsigned)B, row = row0 + r;
        if (row < pc.M) {
            const float v = sh[0][tid] + sh[1][tid];
            const unsigned yi = (pc.y_offset >> 2) + t * pc.M + row;
            if (pc.acc_mode != 0u) y[yi] += v; else y[yi] = v;
        }
    }
}
extern "C" __global__ void __launch_bounds__(64) dmmv_q8_0_btok2_r4(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_rows_impl<2, 4>(a, x, y, pc); }
extern "C" __global__ void __launch_bounds__(64) dmmv_q8_0_btok3_r4(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_rows_impl<3, 4>(a, x, y, pc); }
extern "C" __global__ void __launch_bounds__(64) dmmv_q8_0_btok4_r4(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_rows_impl<4, 4>(a, x, y, pc); }
extern "C" __global__ void __launch_bounds__(64) dmmv_q8_0_btok5_r4(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_rows_impl<5, 4>(a, x, y, pc); }
extern "C" __global__ void __launch_bounds__(64) dmmv_q8_0_btok6_r4(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_rows_impl<6, 4>(a, x, y, pc); }
extern "C" __global__ void __launch_bounds__(64) dmmv_q8_0_btok7_r4(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_rows_impl<7, 4>(a, x, y, pc); }
extern "C" __global__ void __launch_bounds__(64) dmmv_q8_0_btok8_r4(const unsigned char* a, const float* x, float* y, DmmvPush pc) { dmmv_q8_0_btok_rows_impl<8, 4>(a, x, y, pc); }
ZINC_Q8_0_BTOK_TR(2)
ZINC_Q8_0_BTOK_TR(3)
ZINC_Q8_0_BTOK_TR(4)
ZINC_Q8_0_BTOK_TR(5)
ZINC_Q8_0_BTOK_TR(6)
ZINC_Q8_0_BTOK_TR(7)
ZINC_Q8_0_BTOK_TR(8)
#undef ZINC_Q8_0_BTOK_TR

// ---- dmmv_q5k multi-row (perf research, agenda 1: extend mr2 to Q5_K) --------
// One block computes R=2 output rows; each shared x-superblock loaded once and
// reused across both rows. Same Q5_K dequant as dmmv_q5k_fast (qh 5th-bit
// promote). Targets Q5_K mid-M matvecs (ffn_down / attn_v in Q4_K_M mixes),
// stuck ~65% peak at M=12288 in the single-row fast kernel.
template<int R>
__device__ __forceinline__ void dmmv_q5k_mrow_impl(const unsigned* a_u32, const float* x, float* y, DmmvPush pc) {
    unsigned row0 = blockIdx.x * (unsigned)R;
    if (row0 >= pc.M) return;
    unsigned bpr = pc.K >> 8;
    const float4* xv = (const float4*)(x + (pc.x_offset >> 2));
    unsigned tid = threadIdx.x, itid = tid & 15u, grp = tid >> 4;
    unsigned il = itid >> 2, ir = itid & 3u, v_im = il >> 1, v_in = il & 1u;
    unsigned l0 = 4u * (2u * ir + v_in);
    unsigned q_off = 32u * v_im + l0, y_loc = 64u * v_im + l0, shift = v_im * 16u, ngrp = blockDim.x >> 4;
    unsigned sba = 2u*v_im, sbb = 2u*v_im+1u, sbc = 2u*v_im+4u, sbd = 2u*v_im+5u;
    unsigned a0 = (pc.a_offset >> 2);
    float sum[R];
    #pragma unroll
    for (int r=0;r<R;r++) sum[r]=0.0f;
    for (unsigned i = grp; i < bpr; i += ngrp) {
        unsigned bidx = (i*256u + y_loc) >> 2, bidx2 = (i*256u + y_loc + 128u) >> 2;
        float4 by0=xv[bidx], by1=xv[bidx+8u], by2=xv[bidx2], by3=xv[bidx2+8u];
        #pragma unroll
        for (int r=0;r<R;r++){
            unsigned row = row0 + (unsigned)r;
            if (row >= pc.M) continue;
            unsigned blk = a0 + row * bpr * 44u + i * 44u, dd = a_u32[blk];
            float d = zinc_half_to_float((unsigned short)(dd & 0xFFFF)), dm = zinc_half_to_float((unsigned short)(dd >> 16));
            unsigned sc0 = a_u32[blk+1u], sc1 = a_u32[blk+2u], sc2 = a_u32[blk+3u];
            unsigned qh = a_u32[blk + 4u + (l0 >> 2)];
            unsigned qs0 = a_u32[blk + 12u + (q_off >> 2)], qs1 = a_u32[blk + 12u + (q_off >> 2) + 16u];
            unsigned s0=sc0>>shift, s1=sc1>>shift, s2=sc2>>shift;
            float f0=d*(float)(s0&0x3Fu), b0=dm*(float)(s1&0x3Fu);
            float f1=d*(float)((s0>>8)&0x3Fu), b1=dm*(float)((s1>>8)&0x3Fu);
            float f2=d*(float)((s2&0xFu)|((s0&0xC0u)>>2)), b2=dm*(float)(((s2&0xF0u)>>4)|((s1&0xC0u)>>2));
            float f3=d*(float)(((s2>>8)&0xFu)|(((s0>>8)&0xC0u)>>2)), b3=dm*(float)((((s2>>8)&0xF0u)>>4)|(((s1>>8)&0xC0u)>>2));
            #define Q5MR(q,sh,sb,j) ((float)(((q)>>(sh))&0xFu) + 16.0f*(float)(((qh)>>((sb)+(j)*8u))&1u))
            float s = 0.0f;
            s += (f0*Q5MR(qs0,0,sba,0)-b0)*by0.x + (f0*Q5MR(qs0,8,sba,1)-b0)*by0.y + (f0*Q5MR(qs0,16,sba,2)-b0)*by0.z + (f0*Q5MR(qs0,24,sba,3)-b0)*by0.w;
            s += (f1*Q5MR(qs0,4,sbb,0)-b1)*by1.x + (f1*Q5MR(qs0,12,sbb,1)-b1)*by1.y + (f1*Q5MR(qs0,20,sbb,2)-b1)*by1.z + (f1*Q5MR(qs0,28,sbb,3)-b1)*by1.w;
            s += (f2*Q5MR(qs1,0,sbc,0)-b2)*by2.x + (f2*Q5MR(qs1,8,sbc,1)-b2)*by2.y + (f2*Q5MR(qs1,16,sbc,2)-b2)*by2.z + (f2*Q5MR(qs1,24,sbc,3)-b2)*by2.w;
            s += (f3*Q5MR(qs1,4,sbd,0)-b3)*by3.x + (f3*Q5MR(qs1,12,sbd,1)-b3)*by3.y + (f3*Q5MR(qs1,20,sbd,2)-b3)*by3.z + (f3*Q5MR(qs1,28,sbd,3)-b3)*by3.w;
            #undef Q5MR
            sum[r] += s;
        }
    }
    #pragma unroll
    for (int r=0;r<R;r++){
        float t = zinc_block_reduce_sum(sum[r]);
        if (tid==0){ unsigned row=row0+(unsigned)r; if(row<pc.M){ unsigned yi=(pc.y_offset>>2)+row; if(pc.acc_mode!=0u) y[yi]+=t; else y[yi]=t; } }
        __syncthreads();
    }
}
extern "C" __global__ void dmmv_q5k_mr2(const unsigned* a_u32, const float* x, float* y, DmmvPush pc){ dmmv_q5k_mrow_impl<2>(a_u32,x,y,pc); }

// ---- gemm_q4k_tiled (perf research, agenda 5: PREFILL) -----------------------
// Y[T,M] = A[T,K] x W[M,K]^T, W = Q4_K, A = f32. Block computes an 8-row x
// 32-token output tile. Per K-superblock (256 elems): dequant the 8 W-rows and
// stage 32 A-rows into shared (transposed: [e][row] so warp-lane reads are
// bank-conflict-free), __syncthreads, then a 256-thread tile-multiply (each
// thread owns one Y[tok,row], mm=warp, tt=lane). W (dequant) reused 32x across
// tokens, A reused 8x across rows -> both operands served from shared memory.
// fp32 accumulate (correctness-first; tensor-core inner product is the next step).
struct GemmPush { unsigned M, K, T, a_offset, x_offset, y_offset, acc_mode, q8_stride; };
extern "C" __global__ void gemm_q4k_tiled(const unsigned* a_u32, const float* A, float* Y, GemmPush pc) {
    __shared__ float Ws[256 * 8];   // Ws[e*8 + mm]  (8 rows)
    __shared__ float As[256 * 32];  // As[e*32 + tt] (32 tokens)
    const unsigned BM = 8u, BT = 32u;
    unsigned m0 = blockIdx.x * BM;
    unsigned t0 = blockIdx.y * BT;
    unsigned bpr = pc.K >> 8;
    unsigned tid = threadIdx.x;                 // 0..255
    unsigned warp = tid >> 5, lane = tid & 31u; // 8 warps x 32 lanes
    unsigned a0 = (pc.a_offset >> 2);
    const float* Abase = A + (pc.x_offset >> 2);
    unsigned mm = warp, tt = lane;              // this thread's output (row mm, token tt)
    float acc = 0.0f;
    for (unsigned sb = 0; sb < bpr; sb++) {
        // --- dequant W: warp `warp` dequants row (m0+warp)'s superblock sb ---
        unsigned row = m0 + warp;
        if (row < pc.M) {
            unsigned blk = a0 + row * bpr * 36u + sb * 36u;
            unsigned dd = a_u32[blk];
            float d = zinc_half_to_float((unsigned short)(dd & 0xFFFFu));
            float dmin = zinc_half_to_float((unsigned short)(dd >> 16));
            const unsigned char* scales = (const unsigned char*)(a_u32 + blk + 1u);
            const unsigned char* qs = (const unsigned char*)(a_u32 + blk + 4u);
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                unsigned e = lane + (unsigned)j * 32u;
                unsigned chunk = e >> 6, half_ = (e & 63u) >> 5, l = e & 31u;
                unsigned char sc, mn; zinc_q4k_scale_min((int)(chunk * 2u + half_), scales, &sc, &mn);
                unsigned char qb = qs[chunk * 32u + l];
                unsigned nib = (half_ == 0u) ? (qb & 0xFu) : (unsigned)(qb >> 4);
                Ws[e * 8u + warp] = d * (float)sc * (float)nib - dmin * (float)mn;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; j++) Ws[(lane + (unsigned)j * 32u) * 8u + warp] = 0.0f;
        }
        // --- load A tile: As[e*32 + t], 256 threads x 32 = 8192 elems ---
        #pragma unroll
        for (int j = 0; j < 32; j++) {
            unsigned idx = tid + (unsigned)j * 256u;   // 0..8191
            unsigned t = idx >> 8, e = idx & 255u;     // token 0..31, elem 0..255
            unsigned tok = t0 + t;
            As[e * 32u + t] = (tok < pc.T) ? Abase[(size_t)tok * pc.K + sb * 256u + e] : 0.0f;
        }
        __syncthreads();
        // --- tile multiply: acc += sum_e Ws[mm] * As[tt] ---
        #pragma unroll 8
        for (int e = 0; e < 256; e++) acc += Ws[(unsigned)e * 8u + mm] * As[(unsigned)e * 32u + tt];
        __syncthreads();
    }
    unsigned tok = t0 + tt, row = m0 + mm;
    if (tok < pc.T && row < pc.M) {
        unsigned yi = (pc.y_offset >> 2) + (size_t)tok * pc.M + row;
        if (pc.acc_mode != 0u) Y[yi] += acc; else Y[yi] = acc;
    }
}

// ---- gemm_q4k_tiled_v2 — register-blocked prefill GEMM (perf research) -------
// 64-row x 64-token output tile, 256 threads (16x16) each computing a 4x4
// register micro-tile. BK=32 (one Q4_K sub-block) per chunk: dequant the 64
// W-rows' sub-block + stage 64 A-rows into shared, then a register-blocked
// multiply. W reused 64x, A reused 64x; 16 FMA per 8 shared loads (4x the
// arithmetic intensity of v1's 1-output-per-thread inner loop). fp32 accumulate.
extern "C" __global__ void gemm_q4k_tiled_v2(const unsigned* a_u32, const float* A, float* Y, GemmPush pc) {
    const unsigned BM=64u, BT=64u, BK=32u;
    __shared__ float Ws[BK * BM];   // Ws[kk*64 + r]
    __shared__ float As[BK * BT];   // As[kk*64 + t]
    unsigned m0 = blockIdx.x * BM, t0 = blockIdx.y * BT;
    unsigned bpr = pc.K >> 8;
    unsigned nchunk = pc.K >> 5;    // K/32 sub-blocks
    unsigned tid = threadIdx.x;
    unsigned tx = tid & 15u, ty = tid >> 4;   // 16x16 thread grid
    unsigned a0 = (pc.a_offset >> 2);
    const float* Abase = A + (pc.x_offset >> 2);
    float acc[4][4];
    #pragma unroll
    for (int i=0;i<4;i++) for (int j=0;j<4;j++) acc[i][j]=0.0f;
    for (unsigned c = 0; c < nchunk; c++) {
        unsigned sbk = c >> 3, sb8 = c & 7u;   // superblock, sub-block 0..7
        // dequant W tile: BM*BK = 2048 elems / 256 threads = 8 each
        // Optimized: each warp processes one row at a time. Lane 0 reads the
        // Q4_K block header and broadcasts d*scale and dmin*min via __shfl_sync.
        // This eliminates 31 redundant header reads + scale lookups per row.
        unsigned warp_id = tid >> 5;  // 0..7
        unsigned lane = tid & 31u;    // 0..31
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            unsigned r = warp_id + (unsigned)u * 8u;  // row (same for all lanes in warp)
            unsigned l = lane;                          // element within sub-block
            unsigned row = m0 + r;
            float wv = 0.0f;
            if (row < pc.M) {
                unsigned blk = a0 + row * bpr * 36u + sbk * 36u;
                float d_sc, dm_mn;
                if (lane == 0) {
                    unsigned dd = a_u32[blk];
                    float d = zinc_half_to_float((unsigned short)(dd & 0xFFFFu));
                    float dmin = zinc_half_to_float((unsigned short)(dd >> 16));
                    const unsigned char* scales = (const unsigned char*)(a_u32 + blk + 1u);
                    unsigned char sc, mn; zinc_q4k_scale_min((int)sb8, scales, &sc, &mn);
                    d_sc = d * (float)sc;
                    dm_mn = dmin * (float)mn;
                }
                d_sc = __shfl_sync(0xFFFFFFFFu, d_sc, 0);
                dm_mn = __shfl_sync(0xFFFFFFFFu, dm_mn, 0);
                const unsigned char* qs = (const unsigned char*)(a_u32 + blk + 4u);
                unsigned char qb = qs[(sb8 >> 1) * 32u + l];
                unsigned nib = (sb8 & 1u) == 0u ? (qb & 0xFu) : (unsigned)(qb >> 4);
                wv = d_sc * (float)nib - dm_mn;
            }
            Ws[l * BM + r] = wv;
        }
        // load A tile: BT*BK = 2048 / 256 = 8 each
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            unsigned idx = tid + (unsigned)u * 256u;
            unsigned t = idx >> 5, l = idx & 31u;
            unsigned tok = t0 + t;
            As[l * BT + t] = (tok < pc.T) ? Abase[(size_t)tok * pc.K + c * 32u + l] : 0.0f;
        }
        __syncthreads();
        // register-blocked multiply — vectorized float4 loads from shared memory
        #pragma unroll
        for (unsigned kk = 0; kk < BK; kk++) {
            float4 wr4 = *((const float4*)(Ws + kk * BM + ty*4u));
            float4 ar4 = *((const float4*)(As + kk * BT + tx*4u));
            #pragma unroll
            for (int i=0;i<4;i++)
                #pragma unroll
                for (int j=0;j<4;j++)
                    acc[i][j] += ((&wr4.x)[i]) * ((&ar4.x)[j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i=0;i<4;i++) {
        unsigned row = m0 + ty*4u + (unsigned)i;
        #pragma unroll
        for (int j=0;j<4;j++) {
            unsigned tok = t0 + tx*4u + (unsigned)j;
            if (row < pc.M && tok < pc.T) {
                unsigned yi = (pc.y_offset >> 2) + (size_t)tok * pc.M + row;
                if (pc.acc_mode != 0u) Y[yi] += acc[i][j]; else Y[yi] = acc[i][j];
            }
        }
    }
}

#if !defined(ZINC_INTEL) // rocWMMA/NVIDIA WMMA low-shared-memory GEMMs: not built for Intel
// ---- gemm_q8_0_tc_lowsmem — 16KB-shared TC Q8_0 GEMM with float input ------
// Same aliased-shared structure as gemm_q4k_tc_lowsmem but with Q8_0 dequant
// (trivial: d * int8). Used for the 35B's Q8_0 shared-expert weights.
extern "C" __global__ void gemm_q8_0_tc_lowsmem(const unsigned char* a, const float* A, float* Y, GemmPush pc) {
    const unsigned BM=64u, BT=64u, BK=32u;
    __shared__ float smem[BT*BM];
    half* Ws = (half*)smem;
    half* As = ((half*)smem) + (BM*BK);
    unsigned m0=blockIdx.x*BM, t0=blockIdx.y*BT;
    unsigned bpr=pc.K>>5; // Q8_0: 32 elements per block
    unsigned tid=threadIdx.x;
    unsigned warp=tid>>5, fm=warp>>2, ft=warp&3u;
    unsigned wid=tid>>5, lane=tid&31u;
    const float* Abase=A+(pc.x_offset>>2);

    wmma::fragment<wmma::accumulator,16,16,16,float> c0,c1;
    wmma::fill_fragment(c0,0.0f); wmma::fill_fragment(c1,0.0f);

    for (unsigned c=0u;c<bpr;c++){
        // Dequant Q8_0 W block: 32 elements per block, 34 bytes each (2B scale + 32B int8)
        #pragma unroll
        for(int u=0;u<8;u++){
            unsigned r=wid+(unsigned)u*8u, l=lane;
            unsigned row=m0+r, k=c*32u+l;
            float wv=0.0f;
            if(row<pc.M){
                const unsigned char* blkp = a + (size_t)row * bpr * 34u + (size_t)c * 34u;
                float d = zinc_half_to_float((unsigned short)((unsigned)blkp[0] | ((unsigned)blkp[1] << 8)));
                wv = d * (float)((signed char)blkp[2u + l]);
            }
            Ws[r*BK+l]=__float2half(wv);
        }
        // Float→half A load
        #pragma unroll
        for(int u=0;u<8;u++){
            unsigned idx=tid+(unsigned)u*256u;
            unsigned t=idx>>5,l=idx&31u,tok=t0+t;
            As[l*BT+t]=(tok<pc.T)?__float2half(Abase[(size_t)tok*pc.K+c*32u+l]):(half)0;
        }
        __syncthreads();
        #pragma unroll
        for(unsigned ks=0;ks<2;ks++){
            wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a0f,a1f;
            wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> bf;
            wmma::load_matrix_sync(a0f,&Ws[(fm*16u)*BK+ks*16u],BK);
            wmma::load_matrix_sync(a1f,&Ws[((fm+2u)*16u)*BK+ks*16u],BK);
            wmma::load_matrix_sync(bf,&As[(ks*16u)*BT+ft*16u],BT);
            wmma::mma_sync(c0,a0f,bf,c0);
            wmma::mma_sync(c1,a1f,bf,c1);
        }
        __syncthreads();
    }
    float* Cs=smem;
    wmma::store_matrix_sync(&Cs[(ft*16u)*BM+fm*16u],c0,BM,wmma::mem_col_major);
    wmma::store_matrix_sync(&Cs[(ft*16u)*BM+(fm+2u)*16u],c1,BM,wmma::mem_col_major);
    __syncthreads();
    #pragma unroll
    for(int u=0;u<16;u++){
        unsigned idx=tid+(unsigned)u*256u;
        unsigned r=idx%BM,t=idx/BM;
        unsigned row=m0+r, tok=t0+t;
        if(row<pc.M&&tok<pc.T){
            unsigned yi=(pc.y_offset>>2)+(size_t)tok*pc.M+row;
            if(pc.acc_mode!=0u) Y[yi]+=Cs[t*BM+r]; else Y[yi]=Cs[t*BM+r];
        }
    }
}

// ---- gemm_q6k_tc_lowsmem — 16KB-shared TC Q6_K GEMM with float input ------
extern "C" __global__ void gemm_q6k_tc_lowsmem(const unsigned char* a, const float* A, float* Y, GemmPush pc) {
    const unsigned BM=64u, BT=64u, BK=32u;
    __shared__ float smem[BT*BM];
    half* Ws = (half*)smem;
    half* As = ((half*)smem) + (BM*BK);
    unsigned m0=blockIdx.x*BM, t0=blockIdx.y*BT;
    unsigned bpr=pc.K>>8, nchunk=pc.K>>5;
    unsigned tid=threadIdx.x;
    unsigned warp=tid>>5, fm=warp>>2, ft=warp&3u;
    unsigned wid=tid>>5, lane=tid&31u;
    const float* Abase=A+(pc.x_offset>>2);
    wmma::fragment<wmma::accumulator,16,16,16,float> c0,c1;
    wmma::fill_fragment(c0,0.0f); wmma::fill_fragment(c1,0.0f);
    for (unsigned c=0u;c<nchunk;c++){
        #pragma unroll
        for(int u=0;u<8;u++){
            unsigned idx=tid+(unsigned)u*256u, r=idx>>5, l=idx&31u, row=m0+r;
            float wv=0.0f;
            if(row<pc.M){
                unsigned e=c*32u+l, within=e&255u, sb=e>>8;
                const unsigned char* blk=a+pc.a_offset+(size_t)row*bpr*210u+(size_t)sb*210u;
                float d=zinc_half_to_float((unsigned short)((unsigned)blk[208]|((unsigned)blk[209]<<8)));
                unsigned half_=within>>7, wh=within&127u, ll=wh&31u, group=wh>>5;
                const unsigned char* ql=blk+(size_t)half_*64u;
                const unsigned char* qh=blk+128u+(size_t)half_*32u;
                const signed char* sc=(const signed char*)(blk+192u+(size_t)half_*8u);
                unsigned is=ll>>4, qhb=qh[ll], q, sci;
                if(group==0u){ q=(ql[ll]&0xFu)|(((qhb>>0)&3u)<<4); sci=is+0u; }
                else if(group==1u){ q=(ql[ll+32u]&0xFu)|(((qhb>>2)&3u)<<4); sci=is+2u; }
                else if(group==2u){ q=(ql[ll]>>4)|(((qhb>>4)&3u)<<4); sci=is+4u; }
                else { q=(ql[ll+32u]>>4)|(((qhb>>6)&3u)<<4); sci=is+6u; }
                wv=d*(float)sc[sci]*((float)q-32.0f);
            }
            Ws[r*BK+l]=__float2half(wv);
        }
        #pragma unroll
        for(int u=0;u<8;u++){
            unsigned idx=tid+(unsigned)u*256u, t=idx>>5,l=idx&31u,tok=t0+t;
            As[l*BT+t]=(tok<pc.T)?__float2half(Abase[(size_t)tok*pc.K+c*32u+l]):(half)0;
        }
        __syncthreads();
        #pragma unroll
        for(unsigned ks=0;ks<2;ks++){
            wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a0f,a1f;
            wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> bf;
            wmma::load_matrix_sync(a0f,&Ws[(fm*16u)*BK+ks*16u],BK);
            wmma::load_matrix_sync(a1f,&Ws[((fm+2u)*16u)*BK+ks*16u],BK);
            wmma::load_matrix_sync(bf,&As[(ks*16u)*BT+ft*16u],BT);
            wmma::mma_sync(c0,a0f,bf,c0); wmma::mma_sync(c1,a1f,bf,c1);
        }
        __syncthreads();
    }
    float* Cs=smem;
    wmma::store_matrix_sync(&Cs[(ft*16u)*BM+fm*16u],c0,BM,wmma::mem_col_major);
    wmma::store_matrix_sync(&Cs[(ft*16u)*BM+(fm+2u)*16u],c1,BM,wmma::mem_col_major);
    __syncthreads();
    #pragma unroll
    for(int u=0;u<16;u++){
        unsigned idx=tid+(unsigned)u*256u, r=idx%BM,t=idx/BM, row=m0+r, tok=t0+t;
        if(row<pc.M&&tok<pc.T){
            unsigned yi=(pc.y_offset>>2)+(size_t)tok*pc.M+row;
            if(pc.acc_mode!=0u) Y[yi]+=Cs[t*BM+r]; else Y[yi]=Cs[t*BM+r];
        }
    }
}

// ---- gemm_q5k_tc_lowsmem — 16KB-shared TC Q5_K GEMM with float input ------
extern "C" __global__ void gemm_q5k_tc_lowsmem(const unsigned char* a, const float* A, float* Y, GemmPush pc) {
    const unsigned BM=64u, BT=64u, BK=32u;
    __shared__ float smem[BT*BM];
    half* Ws = (half*)smem;
    half* As = ((half*)smem) + (BM*BK);
    unsigned m0=blockIdx.x*BM, t0=blockIdx.y*BT;
    unsigned bpr=pc.K>>8, nchunk=pc.K>>5;
    unsigned tid=threadIdx.x;
    unsigned warp=tid>>5, fm=warp>>2, ft=warp&3u;
    unsigned wid=tid>>5, lane=tid&31u;
    const float* Abase=A+(pc.x_offset>>2);
    wmma::fragment<wmma::accumulator,16,16,16,float> c0,c1;
    wmma::fill_fragment(c0,0.0f); wmma::fill_fragment(c1,0.0f);
    for (unsigned c=0u;c<nchunk;c++){
        #pragma unroll
        for(int u=0;u<8;u++){
            unsigned idx=tid+(unsigned)u*256u, r=idx>>5, l=idx&31u, row=m0+r;
            float wv=0.0f;
            if(row<pc.M){
                unsigned e=c*32u+l, within=e&255u, sb=e>>8;
                const unsigned char* blk=a+pc.a_offset+(size_t)row*bpr*176u+(size_t)sb*176u;
                float d=zinc_half_to_float((unsigned short)((unsigned)blk[0]|((unsigned)blk[1]<<8)));
                float dmin=zinc_half_to_float((unsigned short)((unsigned)blk[2]|((unsigned)blk[3]<<8)));
                const unsigned char* scales=blk+4u; const unsigned char* qh=blk+16u; const unsigned char* qs=blk+48u;
                unsigned chunk=within>>6, half_=(within&63u)>>5, ll=within&31u;
                unsigned char qb=qs[chunk*32u+ll]; unsigned nib=half_==0u?(qb&0xFu):(unsigned)(qb>>4);
                unsigned bit=(qh[ll]>>(2u*chunk+half_))&1u; unsigned q5=nib+(bit?16u:0u);
                unsigned char sc,mn; zinc_q4k_scale_min((int)(chunk*2u+half_),scales,&sc,&mn);
                wv=d*(float)sc*(float)q5 - dmin*(float)mn;
            }
            Ws[r*BK+l]=__float2half(wv);
        }
        #pragma unroll
        for(int u=0;u<8;u++){
            unsigned idx=tid+(unsigned)u*256u, t=idx>>5,l=idx&31u,tok=t0+t;
            As[l*BT+t]=(tok<pc.T)?__float2half(Abase[(size_t)tok*pc.K+c*32u+l]):(half)0;
        }
        __syncthreads();
        #pragma unroll
        for(unsigned ks=0;ks<2;ks++){
            wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a0f,a1f;
            wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> bf;
            wmma::load_matrix_sync(a0f,&Ws[(fm*16u)*BK+ks*16u],BK);
            wmma::load_matrix_sync(a1f,&Ws[((fm+2u)*16u)*BK+ks*16u],BK);
            wmma::load_matrix_sync(bf,&As[(ks*16u)*BT+ft*16u],BT);
            wmma::mma_sync(c0,a0f,bf,c0); wmma::mma_sync(c1,a1f,bf,c1);
        }
        __syncthreads();
    }
    float* Cs=smem;
    wmma::store_matrix_sync(&Cs[(ft*16u)*BM+fm*16u],c0,BM,wmma::mem_col_major);
    wmma::store_matrix_sync(&Cs[(ft*16u)*BM+(fm+2u)*16u],c1,BM,wmma::mem_col_major);
    __syncthreads();
    #pragma unroll
    for(int u=0;u<16;u++){
        unsigned idx=tid+(unsigned)u*256u, r=idx%BM,t=idx/BM, row=m0+r, tok=t0+t;
        if(row<pc.M&&tok<pc.T){
            unsigned yi=(pc.y_offset>>2)+(size_t)tok*pc.M+row;
            if(pc.acc_mode!=0u) Y[yi]+=Cs[t*BM+r]; else Y[yi]=Cs[t*BM+r];
        }
    }
}
#endif // !ZINC_INTEL

// ---- quantize_act_q8_0 — pre-quantize float activations to Q8_1 format -----
// Grid: (ceilDiv(K, 256), T). Block: 256 threads. Each block quantizes 256 elements
// (8 blocks of 32 elements each). Output is [f16 d, f16 sum, 32xi8] so the
// asymmetric Q4_K minimum correction does not have to re-sum activations in
// every matrix multiplication.
struct QuantActPush { unsigned K, T; };
extern "C" __global__ void quantize_act_q8_0(const float* __restrict__ act,
    unsigned char* __restrict__ out, QuantActPush pc) {
    unsigned tok = blockIdx.y + blockIdx.z * gridDim.y;
    if (tok >= pc.T) return; // final folded grid plane can contain spare rows
    unsigned chunk_base = blockIdx.x * 256u;
    unsigned tid = threadIdx.x;
    unsigned k_idx = chunk_base + tid;
    const float* in = act + (size_t)tok * pc.K;
#ifdef ZINC_ROCM
    // MMQ layout: [K/128][T][4 scales + 4*32 quants]. Keeping one 128-value
    // activation tile contiguous lets the WMMA GEMM stage it with vector-like
    // coalesced copies instead of reconstructing a token-major layout.
    const unsigned wblk = tid >> 5;
    const unsigned wlane = tid & 31u;
    const unsigned c = (chunk_base >> 5) + wblk;
    const unsigned h = c >> 2;
    const unsigned g = c & 3u;
    // The final launch can contain a spare 128-value tile. Do not write past
    // the packed allocation; missing groups inside its last tile are zeroed.
    if (h >= (pc.K + 127u) / 128u) return;
    unsigned char* out_base = out + ((size_t)h * pc.T + tok) * 144u;
#else
    unsigned char* out_base = out + (size_t)tok * (pc.K / 32u) * 36u + (chunk_base / 32u) * 36u;

    // Each warp handles 32 elements → 1 Q8_1 block
    const unsigned wblk = tid >> 5;
    const unsigned wlane = tid & 31u;
#endif

    // The load itself stays masked for missing groups, including the final
    // token's row. Zeroing their packed headers must not read beyond K.
    float val = (k_idx < pc.K) ? in[k_idx] : 0.0f;

    // Warp-reduce max_abs and the original-value sum.
    float av = fabsf(val), sv = val;
    for (int o = 16; o > 0; o >>= 1) {
        av = fmaxf(av, __shfl_xor_sync(0xFFFFFFFFu, av, o));
        sv += __shfl_xor_sync(0xFFFFFFFFu, sv, o);
    }

    float d = av / 127.0f;
    float scale = 127.0f / fmaxf(av, 1e-5f);
    int q = max(-127, min(127, __float2int_rn(val * scale)));

    // Lane 0 writes the fp16 scale and sum.
#ifdef ZINC_ROCM
    if (wlane == 0) {
#else
    if (wlane == 0 && k_idx < pc.K) {
#endif
        unsigned short dh = zinc_float_to_half(d);
        unsigned short sh = zinc_float_to_half(sv);
#ifdef ZINC_ROCM
        out_base[g * 4u]     = (unsigned char)(dh & 0xFF);
        out_base[g * 4u + 1] = (unsigned char)(dh >> 8);
        out_base[g * 4u + 2] = (unsigned char)(sh & 0xFF);
        out_base[g * 4u + 3] = (unsigned char)(sh >> 8);
#else
        out_base[wblk * 36u]     = (unsigned char)(dh & 0xFF);
        out_base[wblk * 36u + 1] = (unsigned char)(dh >> 8);
        out_base[wblk * 36u + 2] = (unsigned char)(sh & 0xFF);
        out_base[wblk * 36u + 3] = (unsigned char)(sh >> 8);
#endif
    }
    // All threads write their int8 value
#ifdef ZINC_ROCM
    out_base[16u + g * 32u + wlane] = (unsigned char)q;
#else
    out_base[wblk * 36u + 4u + wlane] = (unsigned char)q;
#endif
}

// swiglu then quantize_act_q8_0 (ROCm layout) in one pass: the routed SwiGLU
// rows of a MoE layer go straight to the down projection's Q8 activations
// instead of through an F32 buffer. Each value is computed as swiglu computes
// it, so the packed output is bit for bit that of the two kernels.
// gate/up = [T][K]. Grid: (ceil(K / 256), T). Block: 256 threads.
extern "C" __global__ void swiglu_quantize_act_q8_0(const float* __restrict__ gate,
    const float* __restrict__ up, unsigned char* __restrict__ out, QuantActPush pc) {
#ifdef ZINC_ROCM
    const unsigned tok = blockIdx.y + blockIdx.z * gridDim.y;
    if (tok >= pc.T) return;
    const unsigned chunk_base = blockIdx.x * 256u;
    const unsigned tid = threadIdx.x;
    const unsigned k_idx = chunk_base + tid;
    const unsigned wblk = tid >> 5;
    const unsigned wlane = tid & 31u;
    const unsigned c = (chunk_base >> 5) + wblk;
    const unsigned h = c >> 2;
    const unsigned g = c & 3u;
    if (h >= (pc.K + 127u) / 128u) return;
    unsigned char* out_base = out + ((size_t)h * pc.T + tok) * 144u;
    float val = 0.0f;
    if (k_idx < pc.K) {
        const size_t i = (size_t)tok * pc.K + k_idx;
        const float gv = gate[i];
        const float silu = gv / (1.0f + expf(-gv));
        val = silu * up[i];
    }
    float av = fabsf(val), sv = val;
    for (int o = 16; o > 0; o >>= 1) {
        av = fmaxf(av, __shfl_xor_sync(0xFFFFFFFFu, av, o));
        sv += __shfl_xor_sync(0xFFFFFFFFu, sv, o);
    }
    const float d = av / 127.0f;
    const float scale = 127.0f / fmaxf(av, 1e-5f);
    const int q = max(-127, min(127, __float2int_rn(val * scale)));
    if (wlane == 0) {
        const unsigned short dh = zinc_float_to_half(d);
        const unsigned short sh = zinc_float_to_half(sv);
        out_base[g * 4u] = (unsigned char)(dh & 0xFF);
        out_base[g * 4u + 1] = (unsigned char)(dh >> 8);
        out_base[g * 4u + 2] = (unsigned char)(sh & 0xFF);
        out_base[g * 4u + 3] = (unsigned char)(sh >> 8);
    }
    out_base[16u + g * 32u + wlane] = (unsigned char)q;
#endif
}

// ---- gemm_q4k_wmma_i8 — gfx12 Q4_K x Q8_1 integer-WMMA GEMM ---------------
// One 256-thread block computes a 128-row x 112-token output tile. Each wave
// covers 16 weight rows and seven 16-token columns. Q4_K nibbles
// are expanded into the WMMA input layout once per 256-value superblock; four
// Q8_1 blocks (128 values) are staged at a time. Weight scale/min and activation
// scale/sum pairs remain packed as half2, minimizing shared-memory traffic and
// register pressure while f32 accumulators preserve output quality.
#if defined(ZINC_ROCM) && !defined(ZINC_INTEL) // gfx12 WMMA: not built for Intel
template <bool Q5, unsigned NFRAG>
__device__ __forceinline__ void zinc_gemm_q45k_wmma_i8(
    const unsigned* __restrict__ a_u32, const float* __restrict__ A_unused,
    const unsigned char* __restrict__ A_q8, float* __restrict__ Y, GemmPush pc) {
    (void)A_unused;
    const unsigned BM = 128u, BT = NFRAG * 16u;
    // Four trailing words make the row stride 4 mod 8, avoiding LDS bank
    // conflicts in adjacent WMMA fragment loads.
    const unsigned X_STRIDE = 76u; // 64 q words + 8 half2 pairs + 4 padding words
    const unsigned B_STRIDE = 36u; // 4 packed half2 scale/sum pairs + 32 q words
    const unsigned BLOCK_WORDS = Q5 ? 44u : 36u;
    __shared__ __align__(16) int Xtile[BM * X_STRIDE];
    __shared__ __align__(16) int Btile[((NFRAG * 16u * 36u + 255u) / 256u) * 256u];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned wid = tid >> 5;
    const unsigned m0 = blockIdx.x * BM;
    const unsigned token_base = pc.x_offset / (pc.K * sizeof(float));
    const unsigned t0 = token_base + blockIdx.y * BT;
    const unsigned bpr = pc.K >> 8;
    const unsigned nsuper = pc.K >> 8;

    float accum[NFRAG * 8u];
    #pragma unroll
    for (unsigned i = 0; i < NFRAG * 8u; ++i) accum[i] = 0.0f;

    using zinc_i32x2_t = __attribute__((__vector_size__(2 * sizeof(int)))) int;
    using zinc_i32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;
    half2* const Xdm = (half2*)(Xtile + 64u);
    half2* const Bds = (half2*)Btile;

    for (unsigned sb = 0; sb < nsuper; ++sb) {
        // Expand one packed Q4_K row per wave at a time. Each lane loads four
        // packed bytes and writes four low plus four high nibbles as byte lanes
        // in two int32 values. The resulting 64 words are directly consumable
        // by gfx12 WMMA without a transpose in the math loop.
        #pragma unroll
        for (unsigned r0 = 0u; r0 < BM; r0 += 8u) {
            const unsigned r = r0 + wid;
            const unsigned row = m0 + r;
            const unsigned blk = row * bpr * BLOCK_WORDS + sb * BLOCK_WORDS;
            if constexpr (!Q5) {
                const unsigned qs4 = a_u32[blk + 4u + lane];
                const unsigned xi = r * X_STRIDE + 16u * (lane >> 3) + (lane & 7u);
                Xtile[xi] = (int)(qs4 & 0x0F0F0F0Fu);
                Xtile[xi + 8u] = (int)((qs4 >> 4) & 0x0F0F0F0Fu);
            } else {
                const unsigned ql = a_u32[blk + 12u + lane];
                const unsigned qli0 = ql & 0x0F0F0F0Fu;
                const unsigned qli1 = (ql >> 4) & 0x0F0F0F0Fu;
                const unsigned qhi = a_u32[blk + 4u + (lane & 7u)];
                const unsigned qh0 = ((qhi >> (2u * (lane >> 3))) << 4) & 0x10101010u;
                const unsigned qh1 = ((qhi >> (2u * (lane >> 3) + 1u)) << 4) & 0x10101010u;
                const unsigned ky = 2u * lane;
                const unsigned kq0 = ky - (ky & 15u) + (lane & 7u);
                Xtile[r * X_STRIDE + kq0] = (int)(qli0 | qh0);
                Xtile[r * X_STRIDE + kq0 + 8u] = (int)(qli1 | qh1);
            }
        }

        // Two lanes per row unpack all eight 6-bit scale/min pairs. Store
        // (d*scale, -dmin*min) together as half2, matching each 32-value group.
        {
            const unsigned r = wid * 16u + (lane >> 1);
            const unsigned row = m0 + r;
            const unsigned ksc = lane & 1u;
            const unsigned blk = row * bpr * BLOCK_WORDS + sb * BLOCK_WORDS;
            const half2 dm = *(const half2*)(a_u32 + blk);
            const int* scales = (const int*)(a_u32 + blk + 1u);
            const int sc32 = ((scales[ksc + (ksc != 0u)] >> (4u * (ksc & (ksc / 2u)))) & 0x0F0F0F0F) |
                ((scales[ksc / 2u] >> (2u * (ksc & 1u))) & 0x30303030);
            const unsigned mksc = ksc + 2u;
            const int mn32 = ((scales[(mksc & 1u) + (mksc != 0u)] >> (4u * (mksc & (mksc / 2u)))) & 0x0F0F0F0F) |
                ((scales[mksc / 2u] >> (2u * (mksc & 1u))) & 0x30303030);
            const unsigned char* sc8 = (const unsigned char*)&sc32;
            const unsigned char* mn8 = (const unsigned char*)&mn32;
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                Xdm[r * X_STRIDE + 4u * ksc + (unsigned)l] = __hmul2(
                    dm, __floats2half2_rn((float)sc8[l], -(float)mn8[l]));
            }
        }

        // Stage four Q8_1 groups (128 K values) at a time. Xtile remains
        // resident while Btile is reused for both halves of the superblock.
        #pragma unroll
        for (int ah = 0; ah < 2; ++ah) {
            const int* by0 = (const int*)A_q8 +
                ((size_t)(sb * 2u + (unsigned)ah) * pc.T + t0) * B_STRIDE;
            #pragma unroll
            for (unsigned l0 = 0u; l0 < ((NFRAG * 16u * 36u + 255u) / 256u) * 256u; l0 += 256u) {
                const unsigned l = l0 + tid;
                Btile[l] = by0[l];
            }
            __syncthreads();

            const unsigned row_base = wid * 16u;
            // Keep the four K groups rolled. Fully unrolling this loop emits
            // 112 WMMA instructions in the kernel body (versus 28 when rolled)
            // and overflows the gfx12 instruction cache on the large Q4/Q5
            // projections. The token-fragment loop below remains unrolled.
            #pragma unroll 1
            for (int ag = 0; ag < 4; ++ag) {
                const unsigned g = (unsigned)ah * 4u + (unsigned)ag;
                const unsigned wr = row_base + (lane & 15u);
                const unsigned wk = (lane >> 4) * 4u;
                const zinc_i32x2_t* wp = (const zinc_i32x2_t*)(Xtile + wr * X_STRIDE + g * 8u + wk);
                const zinc_i32x2_t av0 = wp[0];
                const zinc_i32x2_t av1 = wp[1];

                #pragma unroll
                for (unsigned jt = 0; jt < NFRAG; ++jt) {
                    const unsigned at = jt * 16u + (lane & 15u);
                    const unsigned ak = (lane >> 4) * 4u;
                    const zinc_i32x2_t* bp = (const zinc_i32x2_t*)(Btile + at * B_STRIDE + 4u + (unsigned)ag * 8u + ak);
                    const zinc_i32x2_t bv0 = bp[0];
                    const zinc_i32x2_t bv1 = bp[1];
                    const float2 dsB = __half22float2(Bds[at * B_STRIDE + (unsigned)ag]);
                    zinc_i32x8_t ci = {};
                    ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, av0, true, bv0, ci, true);
                    ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, av1, true, bv1, ci, true);
                    const int* cv = (const int*)&ci;
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        const unsigned ri = row_base + (lane >> 4) * 8u + (unsigned)l;
                        const float2 dmA = __half22float2(Xdm[ri * X_STRIDE + g]);
                        // Keep the scale and minimum terms as separate
                        // accumulations. HIP can contract both statements to
                        // FMAs and dual-issue the scale products on gfx12;
                        // combining them into one expression inhibits that
                        // contraction and costs roughly one VALU multiply per
                        // output element.
                        accum[jt * 8u + (unsigned)l] +=
                            dmA.x * dsB.x * (float)cv[l];
                        accum[jt * 8u + (unsigned)l] +=
                            dmA.y * dsB.y;
                    }
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (unsigned frag = 0; frag < NFRAG; ++frag) {
        const unsigned tok = t0 + frag * 16u + (lane & 15u);
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const unsigned row = m0 + wid * 16u + (lane >> 4) * 8u + (unsigned)l;
            if (tok < pc.T) {
                const size_t yi = (size_t)tok * pc.M + row;
                Y[yi] = accum[frag * 8u + (unsigned)l];
            }
        }
    }
}

// Q4_K-only variant that feeds each wave's weight fragment directly from the
// packed matrix. Adjacent low/high 4-bit groups reuse the same global loads;
// only the row scale/min pairs and activation tile occupy LDS.
template <unsigned NFRAG>
__device__ __forceinline__ void zinc_gemm_q4k_wmma_i8_direct(
    const unsigned* __restrict__ a_u32, const float* __restrict__ A_unused,
    const unsigned char* __restrict__ A_q8, float* __restrict__ Y, GemmPush pc) {
    (void)A_unused;
    const unsigned BM = 128u, BT = NFRAG * 16u;
    const unsigned B_STRIDE = 36u;
    __shared__ __align__(16) int Btile[((NFRAG * 16u * 36u + 255u) / 256u) * 256u];
    __shared__ __align__(16) half2 Adm[BM * 8u];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned wid = tid >> 5;
    const unsigned m0 = blockIdx.x * BM;
    const unsigned token_base = pc.x_offset / (pc.K * sizeof(float));
    const unsigned t0 = token_base + blockIdx.y * BT;
    const unsigned bpr = pc.K >> 8;
    const unsigned nsuper = pc.K >> 8;
    const unsigned a0 = pc.a_offset >> 2;
    half2* const Bds = (half2*)Btile;

    float accum[NFRAG * 8u];
    #pragma unroll
    for (unsigned i = 0; i < NFRAG * 8u; ++i) accum[i] = 0.0f;

    using zinc_direct_i32x2_t = __attribute__((__vector_size__(2 * sizeof(int)))) int;
    using zinc_direct_i32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;

    const unsigned wr = wid * 16u + (lane & 15u);
    const unsigned row = m0 + wr;
    const unsigned wk = (lane >> 4) * 4u;

    for (unsigned sb = 0; sb < nsuper; ++sb) {
        // Two lanes per output row expand all eight (scale,-min) pairs. The
        // shared tile remaps them to gfx12 accumulator-row ownership.
        {
            const unsigned sr = wid * 16u + (lane >> 1);
            const unsigned scale_row = m0 + sr;
            const unsigned ksc = lane & 1u;
            if (scale_row < pc.M) {
                const unsigned sblk = a0 + scale_row * bpr * 36u + sb * 36u;
                const half2 dm = *(const half2*)(a_u32 + sblk);
                const int* scale_words = (const int*)(a_u32 + sblk + 1u);
                const int sc32 = ((scale_words[ksc + (ksc != 0u)] >>
                    (4u * (ksc & (ksc / 2u)))) & 0x0F0F0F0F) |
                    ((scale_words[ksc / 2u] >> (2u * (ksc & 1u))) & 0x30303030);
                const unsigned mksc = ksc + 2u;
                const int mn32 = ((scale_words[(mksc & 1u) + (mksc != 0u)] >>
                    (4u * (mksc & (mksc / 2u)))) & 0x0F0F0F0F) |
                    ((scale_words[mksc / 2u] >> (2u * (mksc & 1u))) & 0x30303030);
                const unsigned char* sc8 = (const unsigned char*)&sc32;
                const unsigned char* mn8 = (const unsigned char*)&mn32;
                #pragma unroll
                for (unsigned si = 0u; si < 4u; ++si) {
                    Adm[sr * 8u + ksc * 4u + si] = __hmul2(
                        dm, __floats2half2_rn((float)sc8[si], -(float)mn8[si]));
                }
            } else {
                #pragma unroll
                for (unsigned si = 0u; si < 4u; ++si)
                    Adm[sr * 8u + ksc * 4u + si] = __floats2half2_rn(0.0f, 0.0f);
            }
        }

        #pragma unroll
        for (unsigned ah = 0u; ah < 2u; ++ah) {
            const int* by0 = (const int*)A_q8 +
                ((size_t)(sb * 2u + ah) * pc.T + t0) * B_STRIDE;
            #pragma unroll
            for (unsigned l0 = 0u; l0 < ((NFRAG * 16u * 36u + 255u) / 256u) * 256u; l0 += 256u) {
                const unsigned l = l0 + tid;
                Btile[l] = by0[l];
            }
            __syncthreads();

            // Process low/high nibble groups together so the four packed Q4
            // words are fetched once for both groups.
            #pragma unroll 1
            for (unsigned gp = 0u; gp < 2u; ++gp) {
                const unsigned g0 = ah * 4u + gp * 2u;
                const unsigned g1 = g0 + 1u;
                const unsigned p = g0 * 8u + wk;
                const unsigned src_word = (p >> 4) * 8u + (p & 7u);
                unsigned q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
                if (row < pc.M) {
                    const unsigned blk = a0 + row * bpr * 36u + sb * 36u;
                    q0 = a_u32[blk + 4u + src_word];
                    q1 = a_u32[blk + 5u + src_word];
                    q2 = a_u32[blk + 6u + src_word];
                    q3 = a_u32[blk + 7u + src_word];
                }
                const zinc_direct_i32x2_t av00 = {
                    (int)(q0 & 0x0F0F0F0Fu), (int)(q1 & 0x0F0F0F0Fu)
                };
                const zinc_direct_i32x2_t av01 = {
                    (int)(q2 & 0x0F0F0F0Fu), (int)(q3 & 0x0F0F0F0Fu)
                };
                const zinc_direct_i32x2_t av10 = {
                    (int)((q0 >> 4) & 0x0F0F0F0Fu), (int)((q1 >> 4) & 0x0F0F0F0Fu)
                };
                const zinc_direct_i32x2_t av11 = {
                    (int)((q2 >> 4) & 0x0F0F0F0Fu), (int)((q3 >> 4) & 0x0F0F0F0Fu)
                };

                #pragma unroll
                for (unsigned jt = 0u; jt < NFRAG; ++jt) {
                    const unsigned at = jt * 16u + (lane & 15u);
                    const unsigned ak = (lane >> 4) * 4u;
                    const zinc_direct_i32x2_t* bp0 = (const zinc_direct_i32x2_t*)(
                        Btile + at * B_STRIDE + 4u + (g0 & 3u) * 8u + ak);
                    const zinc_direct_i32x2_t* bp1 = (const zinc_direct_i32x2_t*)(
                        Btile + at * B_STRIDE + 4u + (g1 & 3u) * 8u + ak);
                    zinc_direct_i32x8_t ci0 = {};
                    zinc_direct_i32x8_t ci1 = {};
                    ci0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, av00, true, bp0[0], ci0, true);
                    ci0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, av01, true, bp0[1], ci0, true);
                    ci1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, av10, true, bp1[0], ci1, true);
                    ci1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, av11, true, bp1[1], ci1, true);
                    const float2 ds0 = __half22float2(Bds[at * B_STRIDE + (g0 & 3u)]);
                    const float2 ds1 = __half22float2(Bds[at * B_STRIDE + (g1 & 3u)]);
                    const int* cv0 = (const int*)&ci0;
                    const int* cv1 = (const int*)&ci1;
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        const unsigned ri = wid * 16u + (lane >> 4) * 8u + (unsigned)l;
                        const float2 dm0 = __half22float2(Adm[ri * 8u + g0]);
                        const float2 dm1 = __half22float2(Adm[ri * 8u + g1]);
                        accum[jt * 8u + (unsigned)l] += dm0.x * ds0.x * (float)cv0[l];
                        accum[jt * 8u + (unsigned)l] += dm0.y * ds0.y;
                        accum[jt * 8u + (unsigned)l] += dm1.x * ds1.x * (float)cv1[l];
                        accum[jt * 8u + (unsigned)l] += dm1.y * ds1.y;
                    }
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (unsigned frag = 0u; frag < NFRAG; ++frag) {
        const unsigned tok = t0 + frag * 16u + (lane & 15u);
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const unsigned out_row = m0 + wid * 16u + (lane >> 4) * 8u + (unsigned)l;
            if (tok < pc.T && out_row < pc.M)
                Y[(size_t)tok * pc.M + out_row] = accum[frag * 8u + (unsigned)l];
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_q4k_wmma_i8(
    const unsigned* a, const float* x, const unsigned char* xq, float* y, GemmPush pc) {
    zinc_gemm_q45k_wmma_i8<false, 7u>(a, x, xq, y, pc);
}
extern "C" __global__ __launch_bounds__(256, 2) void gemm_q5k_wmma_i8(
    const unsigned* a, const float* x, const unsigned char* xq, float* y, GemmPush pc) {
    zinc_gemm_q45k_wmma_i8<true, 7u>(a, x, xq, y, pc);
}
extern "C" __global__ __launch_bounds__(256, 2) void gemm_q4k_wmma_i8_t48(
    const unsigned* a, const float* x, const unsigned char* xq, float* y, GemmPush pc) {
    zinc_gemm_q45k_wmma_i8<false, 3u>(a, x, xq, y, pc);
}
extern "C" __global__ __launch_bounds__(256, 2) void gemm_q4k_wmma_i8_t48_direct(
    const unsigned* a, const float* x, const unsigned char* xq, float* y, GemmPush pc) {
    zinc_gemm_q4k_wmma_i8_direct<3u>(a, x, xq, y, pc);
}
extern "C" __global__ __launch_bounds__(256, 2) void gemm_q5k_wmma_i8_t48(
    const unsigned* a, const float* x, const unsigned char* xq, float* y, GemmPush pc) {
    zinc_gemm_q45k_wmma_i8<true, 3u>(a, x, xq, y, pc);
}
extern "C" __global__ __launch_bounds__(256, 2) void gemm_q4k_wmma_i8_t64(
    const unsigned* a, const float* x, const unsigned char* xq, float* y, GemmPush pc) {
    zinc_gemm_q45k_wmma_i8<false, 4u>(a, x, xq, y, pc);
}
extern "C" __global__ __launch_bounds__(256, 2) void gemm_q5k_wmma_i8_t64(
    const unsigned* a, const float* x, const unsigned char* xq, float* y, GemmPush pc) {
    zinc_gemm_q45k_wmma_i8<true, 4u>(a, x, xq, y, pc);
}
extern "C" __global__ __launch_bounds__(256, 2) void gemm_q4k_wmma_i8_t80(
    const unsigned* a, const float* x, const unsigned char* xq, float* y, GemmPush pc) {
    zinc_gemm_q45k_wmma_i8<false, 5u>(a, x, xq, y, pc);
}
extern "C" __global__ __launch_bounds__(256, 2) void gemm_q5k_wmma_i8_t80(
    const unsigned* a, const float* x, const unsigned char* xq, float* y, GemmPush pc) {
    zinc_gemm_q45k_wmma_i8<true, 5u>(a, x, xq, y, pc);
}
extern "C" __global__ __launch_bounds__(256, 2) void gemm_q4k_wmma_i8_t16(
    const unsigned* a, const float* x, const unsigned char* xq, float* y, GemmPush pc) {
    zinc_gemm_q45k_wmma_i8<false, 1u>(a, x, xq, y, pc);
}
extern "C" __global__ __launch_bounds__(256, 2) void gemm_q5k_wmma_i8_t16(
    const unsigned* a, const float* x, const unsigned char* xq, float* y, GemmPush pc) {
    zinc_gemm_q45k_wmma_i8<true, 1u>(a, x, xq, y, pc);
}

// Q6_K uses a signed 6-bit value and one signed scale per 16 K values. The
// 16-wide gfx12 WMMA form keeps those scale boundaries exact (one instruction
// per scale), while retaining the same 128-row x 112-token output geometry.
__device__ __forceinline__ unsigned zinc_q6_sub32x4(unsigned q) {
    q ^= 0x20202020u;
    const unsigned sign = q & 0x20202020u;
    return q | (sign << 1) | (sign << 2);
}

template <unsigned NFRAG>
__device__ __forceinline__ void zinc_gemm_q6k_wmma_i8(
    const unsigned char* __restrict__ a, const float* __restrict__ A_unused,
    const unsigned char* __restrict__ A_q8, float* __restrict__ Y, GemmPush pc) {
    (void)A_unused;
    const unsigned BM = 128u, BT = NFRAG * 16u;
    const unsigned X_STRIDE = 76u; // 64 q words + d + 4 scale words + padding
    const unsigned B_STRIDE = 36u;
    __shared__ __align__(16) int Xtile[BM * X_STRIDE];
    __shared__ __align__(16) int Btile[((NFRAG * 16u * 36u + 255u) / 256u) * 256u];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned wid = tid >> 5;
    const unsigned m0 = blockIdx.x * BM;
    const unsigned token_base = pc.x_offset / (pc.K * sizeof(float));
    const unsigned t0 = token_base + blockIdx.y * BT;
    const unsigned bpr = pc.K >> 8;
    const unsigned nsuper = pc.K >> 8;
    float* const Xdf = (float*)(Xtile + 64u);
    int* const Xsc = (int*)(Xdf + 1u);
    half2* const Bds = (half2*)Btile;

    float accum[NFRAG * 8u];
    #pragma unroll
    for (unsigned i = 0; i < NFRAG * 8u; ++i) accum[i] = 0.0f;

    using zinc_i32x2_t = __attribute__((__vector_size__(2 * sizeof(int)))) int;
    using zinc_i32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;

    for (unsigned sb = 0; sb < nsuper; ++sb) {
        // Expand the 4-bit low and 2-bit high planes to signed int8 lanes.
        #pragma unroll
        for (unsigned r0 = 0u; r0 < BM; r0 += 8u) {
            const unsigned r = r0 + wid;
            const unsigned row = m0 + r;
            const unsigned char* blk = a + ((size_t)row * bpr + sb) * 210u;
            const unsigned short* ql16 = (const unsigned short*)blk;
            const unsigned ql = (unsigned)ql16[2u * lane] |
                ((unsigned)ql16[2u * lane + 1u] << 16);
            const unsigned qh_idx = 8u * (lane >> 4) + (lane & 7u);
            const unsigned short* qh16 = (const unsigned short*)(blk + 128u);
            const unsigned qh = (unsigned)qh16[2u * qh_idx] |
                ((unsigned)qh16[2u * qh_idx + 1u] << 16);
            const unsigned shift = (lane & 8u) >> 2;
            const unsigned qh0 = ((qh >> shift) << 4) & 0x30303030u;
            const unsigned qh1 = (qh >> shift) & 0x30303030u;
            const unsigned kq0 = 2u * lane - (lane & 15u);
            Xtile[r * X_STRIDE + kq0] = (int)zinc_q6_sub32x4((ql & 0x0F0F0F0Fu) | qh0);
            Xtile[r * X_STRIDE + kq0 + 16u] = (int)zinc_q6_sub32x4(((ql >> 4) & 0x0F0F0F0Fu) | qh1);
        }

        // Native half conversion for the superblock multiplier.
        if (tid < BM) {
            const unsigned row = m0 + tid;
            const unsigned char* blk = a + ((size_t)row * bpr + sb) * 210u;
            Xdf[tid * X_STRIDE] = __half2float(*(const half*)(blk + 208u));
        }

        // Four packed int32 values contain the sixteen signed group scales.
        #pragma unroll
        for (unsigned r0 = 0u; r0 < BM; r0 += 64u) {
            const unsigned r = r0 + wid * 8u + (lane >> 2);
            const unsigned row = m0 + r;
            const unsigned sk = lane & 3u;
            const unsigned char* blk = a + ((size_t)row * bpr + sb) * 210u;
            const unsigned short* sc16 = (const unsigned short*)(blk + 192u);
            Xsc[r * X_STRIDE + sk] = (int)((unsigned)sc16[2u * sk] |
                ((unsigned)sc16[2u * sk + 1u] << 16));
        }

        #pragma unroll
        for (int ah = 0; ah < 2; ++ah) {
            const int* by0 = (const int*)A_q8 +
                ((size_t)(sb * 2u + (unsigned)ah) * pc.T + t0) * B_STRIDE;
            #pragma unroll
            for (unsigned l0 = 0u; l0 < ((NFRAG * 16u * 36u + 255u) / 256u) * 256u; l0 += 256u)
                Btile[l0 + tid] = by0[l0 + tid];
            __syncthreads();

            const unsigned row_base = wid * 16u;
            // Rolling the Q6 K-group loop avoids register spills on gfx12
            // when the kernel keeps seven token fragments live.
            #pragma unroll 1
            for (int kg = 0; kg < 8; ++kg) {
                const unsigned g16 = (unsigned)ah * 8u + (unsigned)kg;
                const unsigned ag = (unsigned)kg >> 1;
                const unsigned khalf = (unsigned)kg & 1u;
                const unsigned wr = row_base + (lane & 15u);
                const unsigned wk = (lane >> 4) * 2u;
                const zinc_i32x2_t av = *(const zinc_i32x2_t*)(
                    Xtile + wr * X_STRIDE + g16 * 4u + wk);

                #pragma unroll
                for (unsigned jt = 0; jt < NFRAG; ++jt) {
                    const unsigned at = jt * 16u + (lane & 15u);
                    const unsigned ak = (lane >> 4) * 2u;
                    const zinc_i32x2_t bv = *(const zinc_i32x2_t*)(Btile +
                        at * B_STRIDE + 4u + ag * 8u + khalf * 4u + ak);
                    const float dB = __half2float(__low2half(Bds[at * B_STRIDE + ag]));
                    zinc_i32x8_t ci = {};
                    ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, av, true, bv, ci, false);
                    const int* cv = (const int*)&ci;
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        const unsigned ri = row_base + (lane >> 4) * 8u + (unsigned)l;
                        const signed char* scales = (const signed char*)(Xsc + ri * X_STRIDE);
                        accum[jt * 8u + (unsigned)l] +=
                            (float)cv[l] * (float)scales[g16] * Xdf[ri * X_STRIDE] * dB;
                    }
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (unsigned frag = 0; frag < NFRAG; ++frag) {
        const unsigned tok = t0 + frag * 16u + (lane & 15u);
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const unsigned row = m0 + wid * 16u + (lane >> 4) * 8u + (unsigned)l;
            if (tok < pc.T) Y[(size_t)tok * pc.M + row] = accum[frag * 8u + (unsigned)l];
        }
    }
}
extern "C" __global__ __launch_bounds__(256, 2) void gemm_q6k_wmma_i8(
    const unsigned char* a, const float* x, const unsigned char* xq, float* y, GemmPush pc) {
    zinc_gemm_q6k_wmma_i8<7u>(a, x, xq, y, pc);
}
extern "C" __global__ __launch_bounds__(256, 2) void gemm_q6k_wmma_i8_t48(
    const unsigned char* a, const float* x, const unsigned char* xq, float* y, GemmPush pc) {
    zinc_gemm_q6k_wmma_i8<3u>(a, x, xq, y, pc);
}
extern "C" __global__ __launch_bounds__(256, 2) void gemm_q6k_wmma_i8_t64(
    const unsigned char* a, const float* x, const unsigned char* xq, float* y, GemmPush pc) {
    zinc_gemm_q6k_wmma_i8<4u>(a, x, xq, y, pc);
}
extern "C" __global__ __launch_bounds__(256, 2) void gemm_q6k_wmma_i8_t80(
    const unsigned char* a, const float* x, const unsigned char* xq, float* y, GemmPush pc) {
    zinc_gemm_q6k_wmma_i8<5u>(a, x, xq, y, pc);
}
extern "C" __global__ __launch_bounds__(256, 2) void gemm_q6k_wmma_i8_t16(
    const unsigned char* a, const float* x, const unsigned char* xq, float* y, GemmPush pc) {
    zinc_gemm_q6k_wmma_i8<1u>(a, x, xq, y, pc);
}

// Q8_0 weights are already signed int8. Pair them directly with the Q8_1
// activation tile and keep only the per-32-value d multipliers around WMMA.
template <unsigned NFRAG, unsigned BM = 128u>
__device__ __forceinline__ void zinc_gemm_q8_0_wmma_i8(
    const unsigned char* __restrict__ a, const float* __restrict__ A_unused,
    const unsigned char* __restrict__ A_q8, float* __restrict__ Y, GemmPush pc) {
    (void)A_unused;
    const unsigned BT = NFRAG * 16u;
    const unsigned NWARP = BM / 16u;
    const unsigned X_STRIDE = 36u;
    const unsigned B_STRIDE = 36u;
    __shared__ __align__(16) int Xtile[BM * X_STRIDE];
    __shared__ __align__(16) int Btile[BT * B_STRIDE];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned wid = tid >> 5;
    const unsigned m0 = blockIdx.x * BM;
    const unsigned token_base = pc.x_offset / (pc.K * sizeof(float));
    const unsigned t0 = token_base + blockIdx.y * BT;
    const unsigned blocks_per_row = pc.K >> 5;
    // Q8_0 rows also permit a partial 128-value tile (for example K=2112).
    const unsigned nsuper = (pc.K + 127u) >> 7;
    const unsigned char* const a0 = a + pc.a_offset;
    float* const Xdf = (float*)(Xtile + 32u);
    half2* const Bds = (half2*)Btile;

    float accum[NFRAG * 8u];
    #pragma unroll
    for (unsigned i = 0; i < NFRAG * 8u; ++i) accum[i] = 0.0f;

    using zinc_q8_i32x2_t = __attribute__((__vector_size__(2 * sizeof(int)))) int;
    using zinc_q8_i32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;

    for (unsigned sb = 0; sb < nsuper; ++sb) {
        #pragma unroll
        for (unsigned r0 = 0u; r0 < BM; r0 += NWARP) {
            const unsigned r = r0 + wid;
            const unsigned row = m0 + r;
            if (lane < 8u) {
                #pragma unroll
                for (unsigned g = 0u; g < 4u; ++g) {
                    int q = 0;
                    if (row < pc.M && sb * 4u + g < blocks_per_row) {
                        const unsigned char* blk = a0 +
                            ((size_t)row * blocks_per_row + sb * 4u + g) * 34u;
                        q = *(const int*)(blk + 2u + lane * 4u);
                    }
                    Xtile[r * X_STRIDE + g * 8u + lane] = q;
                }
            }
        }

        #pragma unroll
        for (unsigned r0 = 0u; r0 < BM; r0 += NWARP * 8u) {
            const unsigned r = r0 + wid * 8u + (lane >> 2);
            const unsigned row = m0 + r;
            const unsigned g = lane & 3u;
            Xdf[r * X_STRIDE + g] = row < pc.M && sb * 4u + g < blocks_per_row
                ? __half2float(*(const half*)(a0 + ((size_t)row * blocks_per_row + sb * 4u + g) * 34u))
                : 0.0f;
        }

        #pragma unroll
        for (unsigned l0 = 0u; l0 < BT * B_STRIDE; l0 += blockDim.x) {
            const unsigned l = l0 + tid;
            if (l < BT * B_STRIDE) {
                const unsigned local_t = l / B_STRIDE;
                const unsigned word = l - local_t * B_STRIDE;
                const unsigned tok = t0 + local_t;
                if (tok < pc.T) {
                    const int* src = (const int*)A_q8 + ((size_t)sb * pc.T + tok) * B_STRIDE;
                    Btile[l] = src[word];
                } else {
                    Btile[l] = 0;
                }
            }
        }
        __syncthreads();

        const unsigned row_base = wid * 16u;
        #pragma unroll
        for (unsigned g = 0u; g < 4u; ++g) {
            if (sb * 4u + g >= blocks_per_row) continue;
            const unsigned wr = row_base + (lane & 15u);
            const unsigned wk = (lane >> 4) * 2u;
            #pragma unroll
            for (unsigned jt = 0; jt < NFRAG; ++jt) {
                const unsigned at = jt * 16u + (lane & 15u);
                const unsigned ak = (lane >> 4) * 2u;
                zinc_q8_i32x8_t ci = {};
                #pragma unroll
                for (unsigned kh = 0u; kh < 2u; ++kh) {
                    const zinc_q8_i32x2_t av = *(const zinc_q8_i32x2_t*)(
                        Xtile + wr * X_STRIDE + g * 8u + kh * 4u + wk);
                    const zinc_q8_i32x2_t bv = *(const zinc_q8_i32x2_t*)(
                        Btile + at * B_STRIDE + 4u + g * 8u + kh * 4u + ak);
                    ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, av, true, bv, ci, true);
                }
                const float dB = __half2float(__low2half(Bds[at * B_STRIDE + g]));
                const int* cv = (const int*)&ci;
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const unsigned ri = row_base + (lane >> 4) * 8u + (unsigned)l;
                    accum[jt * 8u + (unsigned)l] +=
                        (float)cv[l] * Xdf[ri * X_STRIDE + g] * dB;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (unsigned frag = 0; frag < NFRAG; ++frag) {
        const unsigned tok = t0 + frag * 16u + (lane & 15u);
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const unsigned row = m0 + wid * 16u + (lane >> 4) * 8u + (unsigned)l;
            if (tok < pc.T && row < pc.M)
                Y[(size_t)tok * pc.M + row] = accum[frag * 8u + (unsigned)l];
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_q8_0_wmma_i8(
    const unsigned char* a, const float* x, const unsigned char* xq, float* y, GemmPush pc) {
    zinc_gemm_q8_0_wmma_i8<7u>(a, x, xq, y, pc);
}
extern "C" __global__ __launch_bounds__(256, 2) void gemm_q8_0_wmma_i8_t48(
    const unsigned char* a, const float* x, const unsigned char* xq, float* y, GemmPush pc) {
    zinc_gemm_q8_0_wmma_i8<3u>(a, x, xq, y, pc);
}
extern "C" __global__ __launch_bounds__(256, 2) void gemm_q8_0_wmma_i8_t64(
    const unsigned char* a, const float* x, const unsigned char* xq, float* y, GemmPush pc) {
    zinc_gemm_q8_0_wmma_i8<4u>(a, x, xq, y, pc);
}
extern "C" __global__ __launch_bounds__(128, 4) void gemm_q8_0_wmma_i8_t64_m64(
    const unsigned char* a, const float* x, const unsigned char* xq, float* y, GemmPush pc) {
    zinc_gemm_q8_0_wmma_i8<4u, 64u>(a, x, xq, y, pc);
}
extern "C" __global__ __launch_bounds__(64, 8) void gemm_q8_0_wmma_i8_t64_m32(
    const unsigned char* a, const float* x, const unsigned char* xq, float* y, GemmPush pc) {
    zinc_gemm_q8_0_wmma_i8<4u, 32u>(a, x, xq, y, pc);
}
extern "C" __global__ __launch_bounds__(256, 2) void gemm_q8_0_wmma_i8_t80(
    const unsigned char* a, const float* x, const unsigned char* xq, float* y, GemmPush pc) {
    zinc_gemm_q8_0_wmma_i8<5u>(a, x, xq, y, pc);
}
extern "C" __global__ __launch_bounds__(256, 2) void gemm_q8_0_wmma_i8_t16(
    const unsigned char* a, const float* x, const unsigned char* xq, float* y, GemmPush pc) {
    zinc_gemm_q8_0_wmma_i8<1u>(a, x, xq, y, pc);
}
#elif !defined(ZINC_INTEL) // NVRTC builds no-argument stubs
extern "C" __global__ void gemm_q4k_wmma_i8() {}
extern "C" __global__ void gemm_q5k_wmma_i8() {}
extern "C" __global__ void gemm_q6k_wmma_i8() {}
extern "C" __global__ void gemm_q4k_wmma_i8_t48() {}
extern "C" __global__ void gemm_q4k_wmma_i8_t48_direct() {}
extern "C" __global__ void gemm_q5k_wmma_i8_t48() {}
extern "C" __global__ void gemm_q6k_wmma_i8_t48() {}
extern "C" __global__ void gemm_q4k_wmma_i8_t64() {}
extern "C" __global__ void gemm_q5k_wmma_i8_t64() {}
extern "C" __global__ void gemm_q6k_wmma_i8_t64() {}
extern "C" __global__ void gemm_q4k_wmma_i8_t80() {}
extern "C" __global__ void gemm_q5k_wmma_i8_t80() {}
extern "C" __global__ void gemm_q6k_wmma_i8_t80() {}
extern "C" __global__ void gemm_q4k_wmma_i8_t16() {}
extern "C" __global__ void gemm_q5k_wmma_i8_t16() {}
extern "C" __global__ void gemm_q6k_wmma_i8_t16() {}
extern "C" __global__ void gemm_q8_0_wmma_i8() {}
extern "C" __global__ void gemm_q8_0_wmma_i8_t48() {}
extern "C" __global__ void gemm_q8_0_wmma_i8_t64() {}
extern "C" __global__ void gemm_q8_0_wmma_i8_t64_m64() {}
extern "C" __global__ void gemm_q8_0_wmma_i8_t64_m32() {}
extern "C" __global__ void gemm_q8_0_wmma_i8_t80() {}
extern "C" __global__ void gemm_q8_0_wmma_i8_t16() {}
#endif

// ---- grouped gfx12 Q4_K/Q5_K x Q8_1 expert GEMM --------------------------
// One block handles a 128-row x 64-route tile for one expert selected by
// build_expert_order_padded. Activations are quantized once per source token;
// the padded order gathers them into LDS and scatters results back to the
// original (token, route-slot) layout. This is the ROCm counterpart of the
// CUDA grouped fp16-WMMA path above.
// route_stride=0 addresses one activation per source token (gate/up). A nonzero
// route_stride addresses one activation per routed (token,slot) row (down).
struct GroupedI8Push { unsigned M, K, T, base, expert_stride, dst_tok_stride, route_stride; };
#if defined(ZINC_ROCM) && !defined(ZINC_INTEL) // gfx12 WMMA: not built for Intel
template <bool Q5, unsigned NFRAG, unsigned BM = 128u>
__device__ __forceinline__ void zinc_gemm_q45k_experts_grouped_i8(
    const unsigned* __restrict__ a_u32,
    const unsigned char* __restrict__ A_q8,
    const unsigned* __restrict__ order,
    const unsigned* __restrict__ tile_expert,
    float* __restrict__ Y,
    GroupedI8Push pc) {
    const unsigned BT = NFRAG * 16u;
    const unsigned NWARP = BM / 16u;
    const unsigned X_STRIDE = 76u;
    const unsigned B_STRIDE = 36u;
    const unsigned BLOCK_WORDS = Q5 ? 44u : 36u;
    const unsigned INV = 0xFFFFFFFFu;
    __shared__ __align__(16) int Xtile[BM * X_STRIDE];
    __shared__ __align__(16) int Btile[BT * B_STRIDE];

    const unsigned expert = tile_expert[blockIdx.y];
    if (expert == INV) return;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned wid = tid >> 5;
    const unsigned m0 = blockIdx.x * BM;
    const unsigned t0 = blockIdx.y * BT;
    const unsigned bpr = pc.K >> 8;
    const unsigned nsuper = pc.K >> 8;
    const unsigned a0 = (unsigned)(((size_t)expert * pc.expert_stride + pc.base) >> 2);

    float accum[NFRAG * 8u];
    #pragma unroll
    for (unsigned i = 0; i < NFRAG * 8u; ++i) accum[i] = 0.0f;

    using zinc_group_i32x2_t = __attribute__((__vector_size__(2 * sizeof(int)))) int;
    using zinc_group_i32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;
    half2* const Xdm = (half2*)(Xtile + 64u);
    half2* const Bds = (half2*)Btile;

    for (unsigned sb = 0; sb < nsuper; ++sb) {
        #pragma unroll
        for (unsigned r0 = 0u; r0 < BM; r0 += NWARP) {
            const unsigned r = r0 + wid;
            const unsigned row = m0 + r;
            const unsigned xi = r * X_STRIDE + 16u * (lane >> 3) + (lane & 7u);
            if (row < pc.M) {
                const unsigned blk = a0 + row * bpr * BLOCK_WORDS + sb * BLOCK_WORDS;
                if constexpr (!Q5) {
                    const unsigned qs4 = a_u32[blk + 4u + lane];
                    Xtile[xi] = (int)(qs4 & 0x0F0F0F0Fu);
                    Xtile[xi + 8u] = (int)((qs4 >> 4) & 0x0F0F0F0Fu);
                } else {
                    const unsigned ql = a_u32[blk + 12u + lane];
                    const unsigned qli0 = ql & 0x0F0F0F0Fu;
                    const unsigned qli1 = (ql >> 4) & 0x0F0F0F0Fu;
                    const unsigned qhi = a_u32[blk + 4u + (lane & 7u)];
                    const unsigned qh0 = ((qhi >> (2u * (lane >> 3))) << 4) & 0x10101010u;
                    const unsigned qh1 = ((qhi >> (2u * (lane >> 3) + 1u)) << 4) & 0x10101010u;
                    const unsigned ky = 2u * lane;
                    const unsigned kq0 = ky - (ky & 15u) + (lane & 7u);
                    Xtile[r * X_STRIDE + kq0] = (int)(qli0 | qh0);
                    Xtile[r * X_STRIDE + kq0 + 8u] = (int)(qli1 | qh1);
                }
            } else {
                Xtile[xi] = 0;
                Xtile[xi + 8u] = 0;
            }
        }

        {
            const unsigned r = wid * 16u + (lane >> 1);
            const unsigned row = m0 + r;
            const unsigned ksc = lane & 1u;
            if (row < pc.M) {
                const unsigned blk = a0 + row * bpr * BLOCK_WORDS + sb * BLOCK_WORDS;
                const half2 dm = *(const half2*)(a_u32 + blk);
                const int* scales = (const int*)(a_u32 + blk + 1u);
                const int sc32 = ((scales[ksc + (ksc != 0u)] >> (4u * (ksc & (ksc / 2u)))) & 0x0F0F0F0F) |
                    ((scales[ksc / 2u] >> (2u * (ksc & 1u))) & 0x30303030);
                const unsigned mksc = ksc + 2u;
                const int mn32 = ((scales[(mksc & 1u) + (mksc != 0u)] >> (4u * (mksc & (mksc / 2u)))) & 0x0F0F0F0F) |
                    ((scales[mksc / 2u] >> (2u * (mksc & 1u))) & 0x30303030);
                const unsigned char* sc8 = (const unsigned char*)&sc32;
                const unsigned char* mn8 = (const unsigned char*)&mn32;
                #pragma unroll
                for (int l = 0; l < 4; ++l) {
                    Xdm[r * X_STRIDE + 4u * ksc + (unsigned)l] = __hmul2(
                        dm, __floats2half2_rn((float)sc8[l], -(float)mn8[l]));
                }
            } else {
                #pragma unroll
                for (int l = 0; l < 4; ++l) {
                    Xdm[r * X_STRIDE + 4u * ksc + (unsigned)l] = __floats2half2_rn(0.0f, 0.0f);
                }
            }
        }

        #pragma unroll
        for (int ah = 0; ah < 2; ++ah) {
            #pragma unroll
            for (unsigned l0 = 0u; l0 < BT * B_STRIDE; l0 += blockDim.x) {
                const unsigned l = l0 + tid;
                if (l < BT * B_STRIDE) {
                    const unsigned local_t = l / B_STRIDE;
                    const unsigned word = l - local_t * B_STRIDE;
                    const unsigned packed = order[t0 + local_t];
                    if (packed != INV) {
                        const unsigned tok = packed >> 16;
                        const unsigned slot = packed & 0xFFFFu;
                        const unsigned src_row = pc.route_stride != 0u ? tok * pc.route_stride + slot : tok;
                        const int* src = (const int*)A_q8 +
                            ((size_t)(sb * 2u + (unsigned)ah) * pc.T + src_row) * B_STRIDE;
                        Btile[l] = src[word];
                    } else {
                        Btile[l] = 0;
                    }
                }
            }
            __syncthreads();

            const unsigned row_base = wid * 16u;
            #pragma unroll 1
            for (int ag = 0; ag < 4; ++ag) {
                const unsigned g = (unsigned)ah * 4u + (unsigned)ag;
                const unsigned wr = row_base + (lane & 15u);
                const unsigned wk = (lane >> 4) * 4u;
                const zinc_group_i32x2_t* wp = (const zinc_group_i32x2_t*)(Xtile + wr * X_STRIDE + g * 8u + wk);
                const zinc_group_i32x2_t av0 = wp[0];
                const zinc_group_i32x2_t av1 = wp[1];

                #pragma unroll
                for (unsigned jt = 0; jt < NFRAG; ++jt) {
                    const unsigned at = jt * 16u + (lane & 15u);
                    const unsigned ak = (lane >> 4) * 4u;
                    const zinc_group_i32x2_t* bp = (const zinc_group_i32x2_t*)(Btile + at * B_STRIDE + 4u + (unsigned)ag * 8u + ak);
                    const zinc_group_i32x2_t bv0 = bp[0];
                    const zinc_group_i32x2_t bv1 = bp[1];
                    const float2 dsB = __half22float2(Bds[at * B_STRIDE + (unsigned)ag]);
                    zinc_group_i32x8_t ci = {};
                    ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, av0, true, bv0, ci, true);
                    ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, av1, true, bv1, ci, true);
                    const int* cv = (const int*)&ci;
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        const unsigned ri = row_base + (lane >> 4) * 8u + (unsigned)l;
                        const float2 dmA = __half22float2(Xdm[ri * X_STRIDE + g]);
                        accum[jt * 8u + (unsigned)l] += dmA.x * dsB.x * (float)cv[l];
                        accum[jt * 8u + (unsigned)l] += dmA.y * dsB.y;
                    }
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (unsigned frag = 0; frag < NFRAG; ++frag) {
        const unsigned local_t = frag * 16u + (lane & 15u);
        const unsigned packed = order[t0 + local_t];
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const unsigned row = m0 + wid * 16u + (lane >> 4) * 8u + (unsigned)l;
            if (packed != INV && row < pc.M) {
                const unsigned tok = packed >> 16;
                const unsigned slot = packed & 0xFFFFu;
                Y[(size_t)tok * pc.dst_tok_stride + (size_t)slot * pc.M + row] =
                    accum[frag * 8u + (unsigned)l];
            }
        }
    }
}

// Q4_K short-route variant that keeps the weight fragment in registers instead
// of staging the entire 128 x 76-word tile in LDS. The activation tile remains
// shared because every output-row warp consumes it; row scales stay in a small
// shared tile because WMMA accumulator lanes do not own their input-fragment row.
// On gfx12 this cuts LDS from about 41 KiB to 6.25 KiB.
// V2 cuts latency, the bound at Qwen4's ~47 routes per expert (Q4_K gate, up
// and down 292 -> 270 ms of a 1500-token prefill, about -8%):
// - a superblock's weight words load into registers at its start (two groups
//   share each 16 bytes, low and high nibbles), overlapping the scale setup
//   and the activation staging instead of stalling each group's WMMAs;
// - each thread's activation-staging sources resolve once per block, not
//   once per K plane;
// - the min term, the sum over groups of (-dmin * m)[row][g] * s[token][g],
//   is a product of F16 operands, so it runs as one F16 WMMA per 128 K
//   instead of an FMA per output and group;
// - an expert's routes fill a prefix of its last tile (build_expert_order_
//   padded), so 16-route fragments past the last route are skipped: about a
//   third of 64-route tiles are padding at Qwen4's 2048-token chunks.
// Block = 256 threads.
template <unsigned NFRAG, bool V2 = false>
__device__ __forceinline__ void zinc_gemm_q4k_experts_grouped_i8_direct(
    const unsigned* __restrict__ a_u32,
    const unsigned char* __restrict__ A_q8,
    const unsigned* __restrict__ order,
    const unsigned* __restrict__ tile_expert,
    float* __restrict__ Y,
    GroupedI8Push pc) {
    constexpr unsigned BM = 128u;
    const unsigned BT = NFRAG * 16u;
    const unsigned B_STRIDE = 36u;
    const unsigned INV = 0xFFFFFFFFu;
    __shared__ __align__(16) int Btile[BT * B_STRIDE];
    __shared__ __align__(16) half2 Adm[BM * 8u];
    // V2: the scale half of Adm as F32, group-major ([g][row]), so that a
    // lane's eight accumulator rows are two 16-byte loads, unconverted.
    __shared__ __align__(16) float AdX[V2 ? 8u * BM : 4u];

    const unsigned expert = tile_expert[blockIdx.y];
    if (expert == INV) return;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned wid = tid >> 5;
    const unsigned m0 = blockIdx.x * BM;
    const unsigned t0 = blockIdx.y * BT;
    const unsigned bpr = pc.K >> 8;
    const unsigned nsuper = pc.K >> 8;
    const unsigned a0 = (unsigned)(((size_t)expert * pc.expert_stride + pc.base) >> 2);
    half2* const Bds = (half2*)Btile;

    float accum[NFRAG * 8u];
    #pragma unroll
    for (unsigned i = 0; i < NFRAG * 8u; ++i) accum[i] = 0.0f;

    using zinc_direct_i32x2_t = __attribute__((__vector_size__(2 * sizeof(int)))) int;
    using zinc_direct_i32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;

    const unsigned wr = wid * 16u + (lane & 15u);
    const unsigned row = m0 + wr;
    const unsigned wk = (lane >> 4) * 4u;

    // Fragments holding at least one route (V2); the rest are skipped.
    unsigned nf = NFRAG;
    if constexpr (V2 && NFRAG > 1u) {
        nf = 1u;
        #pragma unroll
        for (unsigned j = 1u; j < NFRAG; ++j) nf += order[t0 + j * 16u] != INV ? 1u : 0u;
        nf = __builtin_amdgcn_readfirstlane(nf);
    }

    // V2: each thread's activation-staging sources, the same in every K
    // plane: 16-byte pieces of the 144-byte token rows (piece offset within
    // a plane, or INV for a padding route or past the tile).
    constexpr unsigned ROWU = B_STRIDE / 4u;
    constexpr unsigned NST = (NFRAG * 16u * ROWU + 255u) / 256u;
    unsigned soff[V2 ? NST : 1u];
    if constexpr (V2) {
        #pragma unroll
        for (unsigned i = 0; i < NST; ++i) {
            const unsigned l = i * 256u + tid;
            soff[i] = INV;
            if (l < BT * ROWU) {
                const unsigned local_t = l / ROWU;
                const unsigned unit = l - local_t * ROWU;
                const unsigned packed = order[t0 + local_t];
                if (packed != INV) {
                    const unsigned tok = packed >> 16;
                    const unsigned slot = packed & 0xFFFFu;
                    const unsigned src_row = pc.route_stride != 0u ? tok * pc.route_stride + slot : tok;
                    soff[i] = src_row * ROWU + unit;
                }
            }
        }
    }

    for (unsigned sb = 0; sb < nsuper; ++sb) {
        const unsigned blk = a0 + row * bpr * 36u + sb * 36u;
        uint4 qw[4];
        if constexpr (V2) {
            #pragma unroll
            for (unsigned j = 0; j < 4u; ++j) {
                qw[j] = make_uint4(0u, 0u, 0u, 0u);
                if (row < pc.M) qw[j] = *(const uint4*)(a_u32 + blk + 4u + j * 8u + wk);
            }
        }

        // Two lanes per output row expand the eight (scale,-min) pairs. These
        // are consumed according to accumulator-row ownership after WMMA.
        {
            const unsigned sr = wid * 16u + (lane >> 1);
            const unsigned scale_row = m0 + sr;
            const unsigned ksc = lane & 1u;
            if (scale_row < pc.M) {
                const unsigned sblk = a0 + scale_row * bpr * 36u + sb * 36u;
                const half2 dm = *(const half2*)(a_u32 + sblk);
                const int* scale_words = (const int*)(a_u32 + sblk + 1u);
                const int sc32 = ((scale_words[ksc + (ksc != 0u)] >>
                    (4u * (ksc & (ksc / 2u)))) & 0x0F0F0F0F) |
                    ((scale_words[ksc / 2u] >> (2u * (ksc & 1u))) & 0x30303030);
                const unsigned mksc = ksc + 2u;
                const int mn32 = ((scale_words[(mksc & 1u) + (mksc != 0u)] >>
                    (4u * (mksc & (mksc / 2u)))) & 0x0F0F0F0F) |
                    ((scale_words[mksc / 2u] >> (2u * (mksc & 1u))) & 0x30303030);
                const unsigned char* sc8 = (const unsigned char*)&sc32;
                const unsigned char* mn8 = (const unsigned char*)&mn32;
                #pragma unroll
                for (unsigned si = 0u; si < 4u; ++si) {
                    const half2 v = __hmul2(dm, __floats2half2_rn((float)sc8[si], -(float)mn8[si]));
                    Adm[sr * 8u + ksc * 4u + si] = v;
                    if constexpr (V2) AdX[(ksc * 4u + si) * BM + sr] = __low2float(v);
                }
            } else {
                #pragma unroll
                for (unsigned si = 0u; si < 4u; ++si) {
                    Adm[sr * 8u + ksc * 4u + si] = __floats2half2_rn(0.0f, 0.0f);
                    if constexpr (V2) AdX[(ksc * 4u + si) * BM + sr] = 0.0f;
                }
            }
        }

        #pragma unroll
        for (int ah = 0; ah < 2; ++ah) {
            if constexpr (V2) {
                // Every load is issued before the first store. Padding pieces
                // read the plane's first piece and store zeros.
                const uint4* plane = (const uint4*)A_q8 + (size_t)(sb * 2u + (unsigned)ah) * pc.T * ROWU;
                uint4 piece[NST];
                #pragma unroll
                for (unsigned i = 0; i < NST; ++i) piece[i] = plane[soff[i] != INV ? soff[i] : 0u];
                #pragma unroll
                for (unsigned i = 0; i < NST; ++i) {
                    const unsigned l = i * 256u + tid;
                    if (l < BT * ROWU) ((uint4*)Btile)[l] = soff[i] != INV ? piece[i] : make_uint4(0u, 0u, 0u, 0u);
                }
            } else
            #pragma unroll
            for (unsigned l0 = 0u; l0 < BT * B_STRIDE; l0 += blockDim.x) {
                const unsigned l = l0 + tid;
                if (l < BT * B_STRIDE) {
                    const unsigned local_t = l / B_STRIDE;
                    const unsigned word = l - local_t * B_STRIDE;
                    const unsigned packed = order[t0 + local_t];
                    if (packed != INV) {
                        const unsigned tok = packed >> 16;
                        const unsigned slot = packed & 0xFFFFu;
                        const unsigned src_row = pc.route_stride != 0u ? tok * pc.route_stride + slot : tok;
                        const int* src = (const int*)A_q8 +
                            ((size_t)(sb * 2u + (unsigned)ah) * pc.T + src_row) * B_STRIDE;
                        Btile[l] = src[word];
                    } else {
                        Btile[l] = 0;
                    }
                }
            }
            __syncthreads();

            #pragma unroll 1
            for (int ag = 0; ag < 4; ++ag) {
                const unsigned g = (unsigned)ah * 4u + (unsigned)ag;
                const unsigned p = g * 8u + wk;
                const unsigned src_word = (p >> 4) * 8u + (p & 7u);
                const bool high = (p & 8u) != 0u;
                unsigned q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
                if constexpr (V2) {
                    const uint4 q = (ag & 2) ? qw[(unsigned)ah * 2u + 1u] : qw[(unsigned)ah * 2u];
                    q0 = q.x; q1 = q.y; q2 = q.z; q3 = q.w;
                } else if (row < pc.M) {
                    q0 = a_u32[blk + 4u + src_word];
                    q1 = a_u32[blk + 5u + src_word];
                    q2 = a_u32[blk + 6u + src_word];
                    q3 = a_u32[blk + 7u + src_word];
                }
                if (high) {
                    q0 >>= 4; q1 >>= 4; q2 >>= 4; q3 >>= 4;
                }
                const zinc_direct_i32x2_t av0 = {
                    (int)(q0 & 0x0F0F0F0Fu), (int)(q1 & 0x0F0F0F0Fu)
                };
                const zinc_direct_i32x2_t av1 = {
                    (int)(q2 & 0x0F0F0F0Fu), (int)(q3 & 0x0F0F0F0Fu)
                };
                #pragma unroll
                for (unsigned jt = 0; jt < NFRAG; ++jt) {
                    if (jt >= nf) break;
                    const unsigned at = jt * 16u + (lane & 15u);
                    const unsigned ak = (lane >> 4) * 4u;
                    const zinc_direct_i32x2_t* bp = (const zinc_direct_i32x2_t*)(
                        Btile + at * B_STRIDE + 4u + (unsigned)ag * 8u + ak);
                    const zinc_direct_i32x2_t bv0 = bp[0];
                    const zinc_direct_i32x2_t bv1 = bp[1];
                    const float2 dsB = __half22float2(Bds[at * B_STRIDE + (unsigned)ag]);
                    // V2: the dot products start from the bits of 1.5 * 2^23, so each
                    // result reads as that float plus the product (|dot| <= 32 * 15 *
                    // 128 < 2^22), and an exact subtraction, which dual-issues, takes
                    // the place of the integer conversion.
                    constexpr int MAGIC = 0x4B400000;
                    zinc_direct_i32x8_t ci = {};
                    if constexpr (V2) ci = (zinc_direct_i32x8_t){ MAGIC, MAGIC, MAGIC, MAGIC, MAGIC, MAGIC, MAGIC, MAGIC };
                    ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, av0, true, bv0, ci, true);
                    ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, av1, true, bv1, ci, true);
                    const int* cv = (const int*)&ci;
                    float ax[8];
                    if constexpr (V2) {
                        const float4* axp = (const float4*)(AdX + g * BM + wid * 16u + (lane >> 4) * 8u);
                        const float4 x0 = axp[0], x1 = axp[1];
                        ax[0] = x0.x; ax[1] = x0.y; ax[2] = x0.z; ax[3] = x0.w;
                        ax[4] = x1.x; ax[5] = x1.y; ax[6] = x1.z; ax[7] = x1.w;
                    }
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        const unsigned ri = wid * 16u + (lane >> 4) * 8u + (unsigned)l;
                        const float2 dmA = V2 ? make_float2(ax[l], 0.0f) : __half22float2(Adm[ri * 8u + g]);
                        const float dot = V2 ? __int_as_float(cv[l]) - 12582912.0f : (float)cv[l];
                        accum[jt * 8u + (unsigned)l] += dmA.x * dsB.x * dot;
                        if constexpr (!V2) accum[jt * 8u + (unsigned)l] += dmA.y * dsB.y;
                    }
                }
            }
            if constexpr (V2) {
                // K = this half's four groups; lanes 16-31 hold K 8-15, all zero.
                typedef _Float16 zinc_v2_h8 __attribute__((ext_vector_type(8)));
                typedef float zinc_v2_f8 __attribute__((ext_vector_type(8)));
                zinc_v2_h8 am = {};
                if (lane < 16u) {
                    #pragma unroll
                    for (unsigned ag = 0; ag < 4u; ++ag)
                        am[ag] = (_Float16)__high2float(Adm[(wid * 16u + lane) * 8u + (unsigned)ah * 4u + ag]);
                }
                #pragma unroll
                for (unsigned jt = 0; jt < NFRAG; ++jt) {
                    if (jt >= nf) break;
                    zinc_v2_h8 bm = {};
                    if (lane < 16u) {
                        #pragma unroll
                        for (unsigned ag = 0; ag < 4u; ++ag)
                            bm[ag] = (_Float16)__high2float(Bds[(jt * 16u + lane) * B_STRIDE + ag]);
                    }
                    zinc_v2_f8 c;
                    #pragma unroll
                    for (unsigned l = 0; l < 8u; ++l) c[l] = accum[jt * 8u + l];
                    c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(am, bm, c);
                    #pragma unroll
                    for (unsigned l = 0; l < 8u; ++l) accum[jt * 8u + l] = c[l];
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (unsigned frag = 0; frag < NFRAG; ++frag) {
        const unsigned local_t = frag * 16u + (lane & 15u);
        const unsigned packed = order[t0 + local_t];
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const unsigned out_row = m0 + wid * 16u + (lane >> 4) * 8u + (unsigned)l;
            if (packed != INV && out_row < pc.M) {
                const unsigned tok = packed >> 16;
                const unsigned slot = packed & 0xFFFFu;
                Y[(size_t)tok * pc.dst_tok_stride + (size_t)slot * pc.M + out_row] =
                    accum[frag * 8u + (unsigned)l];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_q4k_experts_grouped_i8(
    const unsigned* a, const unsigned char* xq, const unsigned* order,
    const unsigned* tile_expert, float* y, GroupedI8Push pc) {
    zinc_gemm_q45k_experts_grouped_i8<false, 4u>(a, xq, order, tile_expert, y, pc);
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_q4k_experts_grouped_i8_direct(
    const unsigned* a, const unsigned char* xq, const unsigned* order,
    const unsigned* tile_expert, float* y, GroupedI8Push pc) {
    zinc_gemm_q4k_experts_grouped_i8_direct<4u>(a, xq, order, tile_expert, y, pc);
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_q4k_experts_grouped_i8_direct_v2(
    const unsigned* a, const unsigned char* xq, const unsigned* order,
    const unsigned* tile_expert, float* y, GroupedI8Push pc) {
    zinc_gemm_q4k_experts_grouped_i8_direct<4u, true>(a, xq, order, tile_expert, y, pc);
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_q4k_experts_grouped_i8_t16_direct_v2(
    const unsigned* a, const unsigned char* xq, const unsigned* order,
    const unsigned* tile_expert, float* y, GroupedI8Push pc) {
    zinc_gemm_q4k_experts_grouped_i8_direct<1u, true>(a, xq, order, tile_expert, y, pc);
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_q4k_experts_grouped_i8_t16(
    const unsigned* a, const unsigned char* xq, const unsigned* order,
    const unsigned* tile_expert, float* y, GroupedI8Push pc) {
    zinc_gemm_q45k_experts_grouped_i8<false, 1u>(a, xq, order, tile_expert, y, pc);
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_q4k_experts_grouped_i8_t16_direct(
    const unsigned* a, const unsigned char* xq, const unsigned* order,
    const unsigned* tile_expert, float* y, GroupedI8Push pc) {
    zinc_gemm_q4k_experts_grouped_i8_direct<1u>(a, xq, order, tile_expert, y, pc);
}

extern "C" __global__ __launch_bounds__(128, 4) void gemm_q4k_experts_grouped_i8_t16_m64(
    const unsigned* a, const unsigned char* xq, const unsigned* order,
    const unsigned* tile_expert, float* y, GroupedI8Push pc) {
    zinc_gemm_q45k_experts_grouped_i8<false, 1u, 64u>(a, xq, order, tile_expert, y, pc);
}

extern "C" __global__ __launch_bounds__(64, 8) void gemm_q4k_experts_grouped_i8_t16_m32(
    const unsigned* a, const unsigned char* xq, const unsigned* order,
    const unsigned* tile_expert, float* y, GroupedI8Push pc) {
    zinc_gemm_q45k_experts_grouped_i8<false, 1u, 32u>(a, xq, order, tile_expert, y, pc);
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_q5k_experts_grouped_i8(
    const unsigned* a, const unsigned char* xq, const unsigned* order,
    const unsigned* tile_expert, float* y, GroupedI8Push pc) {
    zinc_gemm_q45k_experts_grouped_i8<true, 4u>(a, xq, order, tile_expert, y, pc);
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_q5k_experts_grouped_i8_t16(
    const unsigned* a, const unsigned char* xq, const unsigned* order,
    const unsigned* tile_expert, float* y, GroupedI8Push pc) {
    zinc_gemm_q45k_experts_grouped_i8<true, 1u>(a, xq, order, tile_expert, y, pc);
}

extern "C" __global__ __launch_bounds__(64, 8) void gemm_q5k_experts_grouped_i8_t16_m32(
    const unsigned* a, const unsigned char* xq, const unsigned* order,
    const unsigned* tile_expert, float* y, GroupedI8Push pc) {
    zinc_gemm_q45k_experts_grouped_i8<true, 1u, 32u>(a, xq, order, tile_expert, y, pc);
}

template <unsigned NFRAG, unsigned BM = 128u>
__device__ __forceinline__ void zinc_gemm_q6k_experts_grouped_i8(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ A_q8,
    const unsigned* __restrict__ order,
    const unsigned* __restrict__ tile_expert,
    float* __restrict__ Y,
    GroupedI8Push pc) {
    const unsigned BT = NFRAG * 16u;
    const unsigned NWARP = BM / 16u;
    const unsigned X_STRIDE = 76u;
    const unsigned B_STRIDE = 36u;
    const unsigned INV = 0xFFFFFFFFu;
    __shared__ __align__(16) int Xtile[BM * X_STRIDE];
    __shared__ __align__(16) int Btile[BT * B_STRIDE];

    const unsigned expert = tile_expert[blockIdx.y];
    if (expert == INV) return;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned wid = tid >> 5;
    const unsigned m0 = blockIdx.x * BM;
    const unsigned t0 = blockIdx.y * BT;
    const unsigned bpr = pc.K >> 8;
    const unsigned nsuper = pc.K >> 8;
    const unsigned char* const a0 = a + (size_t)expert * pc.expert_stride + pc.base;
    float* const Xdf = (float*)(Xtile + 64u);
    int* const Xsc = (int*)(Xdf + 1u);
    half2* const Bds = (half2*)Btile;

    float accum[NFRAG * 8u];
    #pragma unroll
    for (unsigned i = 0; i < NFRAG * 8u; ++i) accum[i] = 0.0f;

    using zinc_group_q6_i32x2_t = __attribute__((__vector_size__(2 * sizeof(int)))) int;
    using zinc_group_q6_i32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;

    for (unsigned sb = 0; sb < nsuper; ++sb) {
        #pragma unroll
        for (unsigned r0 = 0u; r0 < BM; r0 += NWARP) {
            const unsigned r = r0 + wid;
            const unsigned row = m0 + r;
            const unsigned kq0 = 2u * lane - (lane & 15u);
            if (row < pc.M) {
                const unsigned char* blk = a0 + ((size_t)row * bpr + sb) * 210u;
                const unsigned short* ql16 = (const unsigned short*)blk;
                const unsigned ql = (unsigned)ql16[2u * lane] |
                    ((unsigned)ql16[2u * lane + 1u] << 16);
                const unsigned qh_idx = 8u * (lane >> 4) + (lane & 7u);
                const unsigned short* qh16 = (const unsigned short*)(blk + 128u);
                const unsigned qh = (unsigned)qh16[2u * qh_idx] |
                    ((unsigned)qh16[2u * qh_idx + 1u] << 16);
                const unsigned shift = (lane & 8u) >> 2;
                const unsigned qh0 = ((qh >> shift) << 4) & 0x30303030u;
                const unsigned qh1 = (qh >> shift) & 0x30303030u;
                Xtile[r * X_STRIDE + kq0] = (int)zinc_q6_sub32x4((ql & 0x0F0F0F0Fu) | qh0);
                Xtile[r * X_STRIDE + kq0 + 16u] = (int)zinc_q6_sub32x4(((ql >> 4) & 0x0F0F0F0Fu) | qh1);
            } else {
                Xtile[r * X_STRIDE + kq0] = 0;
                Xtile[r * X_STRIDE + kq0 + 16u] = 0;
            }
        }

        if (tid < BM) {
            const unsigned row = m0 + tid;
            Xdf[tid * X_STRIDE] = row < pc.M
                ? __half2float(*(const half*)(a0 + ((size_t)row * bpr + sb) * 210u + 208u))
                : 0.0f;
        }

        #pragma unroll
        for (unsigned r0 = 0u; r0 < BM; r0 += NWARP * 8u) {
            const unsigned r = r0 + wid * 8u + (lane >> 2);
            const unsigned row = m0 + r;
            const unsigned sk = lane & 3u;
            if (row < pc.M) {
                const unsigned char* blk = a0 + ((size_t)row * bpr + sb) * 210u;
                const unsigned short* sc16 = (const unsigned short*)(blk + 192u);
                Xsc[r * X_STRIDE + sk] = (int)((unsigned)sc16[2u * sk] |
                    ((unsigned)sc16[2u * sk + 1u] << 16));
            } else {
                Xsc[r * X_STRIDE + sk] = 0;
            }
        }

        #pragma unroll
        for (int ah = 0; ah < 2; ++ah) {
            #pragma unroll
            for (unsigned l0 = 0u; l0 < BT * B_STRIDE; l0 += blockDim.x) {
                const unsigned l = l0 + tid;
                if (l < BT * B_STRIDE) {
                    const unsigned local_t = l / B_STRIDE;
                    const unsigned word = l - local_t * B_STRIDE;
                    const unsigned packed = order[t0 + local_t];
                    if (packed != INV) {
                        const unsigned tok = packed >> 16;
                        const unsigned slot = packed & 0xFFFFu;
                        const unsigned src_row = pc.route_stride != 0u ? tok * pc.route_stride + slot : tok;
                        const int* src = (const int*)A_q8 +
                            ((size_t)(sb * 2u + (unsigned)ah) * pc.T + src_row) * B_STRIDE;
                        Btile[l] = src[word];
                    } else {
                        Btile[l] = 0;
                    }
                }
            }
            __syncthreads();

            const unsigned row_base = wid * 16u;
            #pragma unroll
            for (int kg = 0; kg < 8; ++kg) {
                const unsigned g16 = (unsigned)ah * 8u + (unsigned)kg;
                const unsigned ag = (unsigned)kg >> 1;
                const unsigned khalf = (unsigned)kg & 1u;
                const unsigned wr = row_base + (lane & 15u);
                const unsigned wk = (lane >> 4) * 2u;
                const zinc_group_q6_i32x2_t av = *(const zinc_group_q6_i32x2_t*)(
                    Xtile + wr * X_STRIDE + g16 * 4u + wk);

                #pragma unroll
                for (unsigned jt = 0; jt < NFRAG; ++jt) {
                    const unsigned at = jt * 16u + (lane & 15u);
                    const unsigned ak = (lane >> 4) * 2u;
                    const zinc_group_q6_i32x2_t bv = *(const zinc_group_q6_i32x2_t*)(Btile +
                        at * B_STRIDE + 4u + ag * 8u + khalf * 4u + ak);
                    const float dB = __half2float(__low2half(Bds[at * B_STRIDE + ag]));
                    zinc_group_q6_i32x8_t ci = {};
                    ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, av, true, bv, ci, false);
                    const int* cv = (const int*)&ci;
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        const unsigned ri = row_base + (lane >> 4) * 8u + (unsigned)l;
                        const signed char* scales = (const signed char*)(Xsc + ri * X_STRIDE);
                        accum[jt * 8u + (unsigned)l] +=
                            (float)cv[l] * (float)scales[g16] * Xdf[ri * X_STRIDE] * dB;
                    }
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (unsigned frag = 0; frag < NFRAG; ++frag) {
        const unsigned local_t = frag * 16u + (lane & 15u);
        const unsigned packed = order[t0 + local_t];
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const unsigned row = m0 + wid * 16u + (lane >> 4) * 8u + (unsigned)l;
            if (packed != INV && row < pc.M) {
                const unsigned tok = packed >> 16;
                const unsigned slot = packed & 0xFFFFu;
                Y[(size_t)tok * pc.dst_tok_stride + (size_t)slot * pc.M + row] =
                    accum[frag * 8u + (unsigned)l];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_q6k_experts_grouped_i8(
    const unsigned char* a, const unsigned char* xq, const unsigned* order,
    const unsigned* tile_expert, float* y, GroupedI8Push pc) {
    zinc_gemm_q6k_experts_grouped_i8<4u>(a, xq, order, tile_expert, y, pc);
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_q6k_experts_grouped_i8_t16(
    const unsigned char* a, const unsigned char* xq, const unsigned* order,
    const unsigned* tile_expert, float* y, GroupedI8Push pc) {
    zinc_gemm_q6k_experts_grouped_i8<1u>(a, xq, order, tile_expert, y, pc);
}

extern "C" __global__ __launch_bounds__(64, 8) void gemm_q6k_experts_grouped_i8_t16_m32(
    const unsigned char* a, const unsigned char* xq, const unsigned* order,
    const unsigned* tile_expert, float* y, GroupedI8Push pc) {
    zinc_gemm_q6k_experts_grouped_i8<1u, 32u>(a, xq, order, tile_expert, y, pc);
}

// Four IQ4_NL codebook lookups: each byte of `idx` (0-15) becomes its int8
// value. v_perm_b32 picks bytes 0-7 from the two halves of the table; bit 3
// of each index then selects the half.
__device__ __forceinline__ unsigned zinc_iq4nl_lut4(unsigned idx) {
    const unsigned low3 = idx & 0x07070707u;
    const unsigned lo = __builtin_amdgcn_perm(ZINC_IQ4NL_W1, ZINC_IQ4NL_W0, low3);
    const unsigned hi = __builtin_amdgcn_perm(ZINC_IQ4NL_W3, ZINC_IQ4NL_W2, low3);
    return __builtin_amdgcn_perm(hi, lo, 0x03020100u | ((idx & 0x08080808u) >> 1));
}

// Grouped IQ4_XS expert GEMM on the gfx12 integer matrix cores: the Q6_K
// kernel's tiling and Q8 activations, with the weight unpacked through the
// IQ4_NL codebook and one signed scale per 32 values. Qwen4 UD quants carry
// IQ4_XS gate/up experts in some layers.
template <unsigned NFRAG, unsigned BM = 128u>
__device__ __forceinline__ void zinc_gemm_iq4xs_experts_grouped_i8(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ A_q8,
    const unsigned* __restrict__ order,
    const unsigned* __restrict__ tile_expert,
    float* __restrict__ Y,
    GroupedI8Push pc) {
    const unsigned BT = NFRAG * 16u;
    const unsigned NWARP = BM / 16u;
    const unsigned X_STRIDE = 76u;
    const unsigned B_STRIDE = 36u;
    const unsigned INV = 0xFFFFFFFFu;
    __shared__ __align__(16) int Xtile[BM * X_STRIDE];
    __shared__ __align__(16) int Btile[BT * B_STRIDE];

    const unsigned expert = tile_expert[blockIdx.y];
    if (expert == INV) return;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned wid = tid >> 5;
    const unsigned m0 = blockIdx.x * BM;
    const unsigned t0 = blockIdx.y * BT;
    const unsigned bpr = pc.K >> 8;
    const unsigned char* const a0 = a + (size_t)expert * pc.expert_stride + pc.base;
    float* const Xdf = (float*)(Xtile + 64u);
    int* const Xsc = (int*)(Xdf + 1u);
    half2* const Bds = (half2*)Btile;

    float accum[NFRAG * 8u];
    #pragma unroll
    for (unsigned i = 0; i < NFRAG * 8u; ++i) accum[i] = 0.0f;

    using zinc_group_iq4_i32x2_t = __attribute__((__vector_size__(2 * sizeof(int)))) int;
    using zinc_group_iq4_i32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;

    for (unsigned sb = 0; sb < bpr; ++sb) {
        // Lane l unpacks the 4 index bytes at 4l: sub-block l/4, values
        // 4(l%4).. (low nibbles) and 16 + 4(l%4).. (high nibbles).
        #pragma unroll
        for (unsigned r0 = 0u; r0 < BM; r0 += NWARP) {
            const unsigned r = r0 + wid;
            const unsigned row = m0 + r;
            const unsigned w = 8u * (lane >> 2) + (lane & 3u);
            if (row < pc.M) {
                const unsigned char* blk = a0 + ((size_t)row * bpr + sb) * 136u;
                const unsigned q = *(const unsigned*)(blk + 8u + 4u * lane);
                Xtile[r * X_STRIDE + w] = (int)zinc_iq4nl_lut4(q & 0x0F0F0F0Fu);
                Xtile[r * X_STRIDE + w + 4u] = (int)zinc_iq4nl_lut4((q >> 4) & 0x0F0F0F0Fu);
            } else {
                Xtile[r * X_STRIDE + w] = 0;
                Xtile[r * X_STRIDE + w + 4u] = 0;
            }
        }

        // Per row: d, and the eight scales (ls - 32) as int8 in two words.
        if (tid < BM) {
            const unsigned row = m0 + tid;
            float df = 0.0f;
            unsigned s0 = 0u, s1 = 0u;
            if (row < pc.M) {
                const unsigned char* blk = a0 + ((size_t)row * bpr + sb) * 136u;
                const unsigned hdr = *(const unsigned*)blk;
                const unsigned sl = *(const unsigned*)(blk + 4u);
                df = zinc_half_to_float((unsigned short)(hdr & 0xFFFFu));
                #pragma unroll
                for (unsigned ib = 0; ib < 8u; ++ib) {
                    const unsigned ls = ((sl >> (4u * ib)) & 15u) | (((hdr >> (16u + 2u * ib)) & 3u) << 4);
                    const unsigned v = (ls - 32u) & 0xFFu;
                    if (ib < 4u) s0 |= v << (8u * ib);
                    else s1 |= v << (8u * (ib - 4u));
                }
            }
            Xdf[tid * X_STRIDE] = df;
            Xsc[tid * X_STRIDE] = (int)s0;
            Xsc[tid * X_STRIDE + 1u] = (int)s1;
        }

        #pragma unroll
        for (int ah = 0; ah < 2; ++ah) {
            #pragma unroll
            for (unsigned l0 = 0u; l0 < BT * B_STRIDE; l0 += blockDim.x) {
                const unsigned l = l0 + tid;
                if (l < BT * B_STRIDE) {
                    const unsigned local_t = l / B_STRIDE;
                    const unsigned word = l - local_t * B_STRIDE;
                    const unsigned packed = order[t0 + local_t];
                    if (packed != INV) {
                        const unsigned tok = packed >> 16;
                        const unsigned slot = packed & 0xFFFFu;
                        const unsigned src_row = pc.route_stride != 0u ? tok * pc.route_stride + slot : tok;
                        const int* src = (const int*)A_q8 +
                            ((size_t)(sb * 2u + (unsigned)ah) * pc.T + src_row) * B_STRIDE;
                        Btile[l] = src[word];
                    } else {
                        Btile[l] = 0;
                    }
                }
            }
            __syncthreads();

            const unsigned row_base = wid * 16u;
            #pragma unroll
            for (int kg = 0; kg < 8; ++kg) {
                const unsigned g16 = (unsigned)ah * 8u + (unsigned)kg;
                const unsigned ag = (unsigned)kg >> 1;
                const unsigned khalf = (unsigned)kg & 1u;
                const unsigned wr = row_base + (lane & 15u);
                const unsigned wk = (lane >> 4) * 2u;
                const zinc_group_iq4_i32x2_t av = *(const zinc_group_iq4_i32x2_t*)(
                    Xtile + wr * X_STRIDE + g16 * 4u + wk);

                #pragma unroll
                for (unsigned jt = 0; jt < NFRAG; ++jt) {
                    const unsigned at = jt * 16u + (lane & 15u);
                    const unsigned ak = (lane >> 4) * 2u;
                    const zinc_group_iq4_i32x2_t bv = *(const zinc_group_iq4_i32x2_t*)(Btile +
                        at * B_STRIDE + 4u + ag * 8u + khalf * 4u + ak);
                    const float dB = __half2float(__low2half(Bds[at * B_STRIDE + ag]));
                    zinc_group_iq4_i32x8_t ci = {};
                    ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, av, true, bv, ci, false);
                    const int* cv = (const int*)&ci;
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        const unsigned ri = row_base + (lane >> 4) * 8u + (unsigned)l;
                        const signed char* scales = (const signed char*)(Xsc + ri * X_STRIDE);
                        accum[jt * 8u + (unsigned)l] +=
                            (float)cv[l] * (float)scales[g16 >> 1] * Xdf[ri * X_STRIDE] * dB;
                    }
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (unsigned frag = 0; frag < NFRAG; ++frag) {
        const unsigned local_t = frag * 16u + (lane & 15u);
        const unsigned packed = order[t0 + local_t];
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const unsigned row = m0 + wid * 16u + (lane >> 4) * 8u + (unsigned)l;
            if (packed != INV && row < pc.M) {
                const unsigned tok = packed >> 16;
                const unsigned slot = packed & 0xFFFFu;
                Y[(size_t)tok * pc.dst_tok_stride + (size_t)slot * pc.M + row] =
                    accum[frag * 8u + (unsigned)l];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_iq4xs_experts_grouped_i8(
    const unsigned char* a, const unsigned char* xq, const unsigned* order,
    const unsigned* tile_expert, float* y, GroupedI8Push pc) {
    zinc_gemm_iq4xs_experts_grouped_i8<4u>(a, xq, order, tile_expert, y, pc);
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_iq4xs_experts_grouped_i8_t16(
    const unsigned char* a, const unsigned char* xq, const unsigned* order,
    const unsigned* tile_expert, float* y, GroupedI8Push pc) {
    zinc_gemm_iq4xs_experts_grouped_i8<1u>(a, xq, order, tile_expert, y, pc);
}

// Gemma's routed down weights use Q5_1 (32 values per block, affine d/m).
// Accumulate the unsigned 5-bit integer dot with gfx12 WMMA and apply the
// exact affine correction from Q8_1's stored activation sum once per block.
__device__ __forceinline__ unsigned zinc_q51_pack4(
    const unsigned char* __restrict__ blk, unsigned word) {
    const unsigned qh = *(const unsigned*)(blk + 4u);
    const unsigned char* qs = blk + 8u;
    unsigned packed = 0u;
    #pragma unroll
    for (unsigned j = 0u; j < 4u; ++j) {
        const unsigned k = word * 4u + j;
        const unsigned ql = k < 16u ? (unsigned)(qs[k] & 0xFu) : (unsigned)(qs[k - 16u] >> 4);
        packed |= (ql | (((qh >> k) & 1u) << 4)) << (j * 8u);
    }
    return packed;
}

template <unsigned NFRAG>
__device__ __forceinline__ void zinc_gemm_q5_1_experts_grouped_i8(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ A_q8,
    const unsigned* __restrict__ order,
    const unsigned* __restrict__ tile_expert,
    float* __restrict__ Y,
    GroupedI8Push pc) {
    const unsigned BM = 128u, BT = NFRAG * 16u;
    const unsigned X_STRIDE = 40u; // 32 q words + 4 d/m pairs + padding
    const unsigned B_STRIDE = 36u;
    const unsigned INV = 0xFFFFFFFFu;
    __shared__ __align__(16) int Xtile[BM * X_STRIDE];
    __shared__ __align__(16) int Btile[BT * B_STRIDE];

    const unsigned expert = tile_expert[blockIdx.y];
    if (expert == INV) return;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned wid = tid >> 5;
    const unsigned m0 = blockIdx.x * BM;
    const unsigned t0 = blockIdx.y * BT;
    const unsigned blocks_per_row = pc.K >> 5;
    // Q5_1 only requires 32-column alignment. Gemma's 704-wide expert has
    // two blocks in its final 128-column tile; flooring here dropped 64 values.
    const unsigned nsuper = (pc.K + 127u) >> 7;
    const unsigned char* const a0 = a + (size_t)expert * pc.expert_stride + pc.base;
    half2* const Xdm = (half2*)(Xtile + 32u);
    half2* const Bds = (half2*)Btile;

    float accum[NFRAG * 8u];
    #pragma unroll
    for (unsigned i = 0; i < NFRAG * 8u; ++i) accum[i] = 0.0f;

    using zinc_group_q51_i32x2_t = __attribute__((__vector_size__(2 * sizeof(int)))) int;
    using zinc_group_q51_i32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;

    for (unsigned sb = 0; sb < nsuper; ++sb) {
        #pragma unroll
        for (unsigned r0 = 0u; r0 < BM; r0 += 8u) {
            const unsigned r = r0 + wid;
            const unsigned row = m0 + r;
            #pragma unroll
            for (unsigned g = 0u; g < 4u; ++g) {
                if (lane < 8u) {
                    unsigned packed_q = 0u;
                    if (row < pc.M && sb * 4u + g < blocks_per_row) {
                        const unsigned char* blk = a0 +
                            ((size_t)row * blocks_per_row + sb * 4u + g) * 24u;
                        const unsigned qh = *(const unsigned*)(blk + 4u);
                        const unsigned char* qs = blk + 8u;
                        #pragma unroll
                        for (unsigned j = 0u; j < 4u; ++j) {
                            const unsigned k = lane * 4u + j;
                            const unsigned ql = k < 16u ? (unsigned)(qs[k] & 0xFu) : (unsigned)(qs[k - 16u] >> 4);
                            const unsigned q = ql | (((qh >> k) & 1u) << 4);
                            packed_q |= q << (j * 8u);
                        }
                    }
                    Xtile[r * X_STRIDE + g * 8u + lane] = (int)packed_q;
                }
            }
        }

        // One lane per row copies the four packed (d,m) half2 pairs.
        #pragma unroll
        for (unsigned r0 = 0u; r0 < BM; r0 += 64u) {
            const unsigned r = r0 + wid * 8u + (lane >> 2);
            const unsigned row = m0 + r;
            const unsigned g = lane & 3u;
            if (row < pc.M && sb * 4u + g < blocks_per_row) {
                const unsigned char* blk = a0 +
                    ((size_t)row * blocks_per_row + sb * 4u + g) * 24u;
                Xdm[r * X_STRIDE + g] = *(const half2*)blk;
            } else {
                Xdm[r * X_STRIDE + g] = __floats2half2_rn(0.0f, 0.0f);
            }
        }

        #pragma unroll
        for (unsigned l0 = 0u; l0 < BT * B_STRIDE; l0 += 256u) {
            const unsigned l = l0 + tid;
            if (l < BT * B_STRIDE) {
                const unsigned local_t = l / B_STRIDE;
                const unsigned word = l - local_t * B_STRIDE;
                const unsigned packed = order[t0 + local_t];
                if (packed != INV) {
                    const unsigned tok = packed >> 16;
                    const unsigned slot = packed & 0xFFFFu;
                    const unsigned src_row = pc.route_stride != 0u ? tok * pc.route_stride + slot : tok;
                    const int* src = (const int*)A_q8 +
                        ((size_t)sb * pc.T + src_row) * B_STRIDE;
                    Btile[l] = src[word];
                } else {
                    Btile[l] = 0;
                }
            }
        }
        __syncthreads();

        const unsigned row_base = wid * 16u;
        #pragma unroll
        for (unsigned g = 0u; g < 4u; ++g) {
            if (sb * 4u + g >= blocks_per_row) continue;
            const unsigned wr = row_base + (lane & 15u);
            const unsigned wk = (lane >> 4) * 2u;
            const unsigned at_base = lane & 15u;
            const unsigned ak = (lane >> 4) * 2u;
            #pragma unroll
            for (unsigned jt = 0; jt < NFRAG; ++jt) {
                const unsigned at = jt * 16u + at_base;
                zinc_group_q51_i32x8_t ci = {};
                #pragma unroll
                for (unsigned kh = 0u; kh < 2u; ++kh) {
                    const zinc_group_q51_i32x2_t av = *(const zinc_group_q51_i32x2_t*)(
                        Xtile + wr * X_STRIDE + g * 8u + kh * 4u + wk);
                    const zinc_group_q51_i32x2_t bv = *(const zinc_group_q51_i32x2_t*)(
                        Btile + at * B_STRIDE + 4u + g * 8u + kh * 4u + ak);
                    ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, av, true, bv, ci, true);
                }
                const float2 dsB = __half22float2(Bds[at * B_STRIDE + g]);
                const int* cv = (const int*)&ci;
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const unsigned ri = row_base + (lane >> 4) * 8u + (unsigned)l;
                    const float2 dmA = __half22float2(Xdm[ri * X_STRIDE + g]);
                    accum[jt * 8u + (unsigned)l] += dmA.x * dsB.x * (float)cv[l];
                    accum[jt * 8u + (unsigned)l] += dmA.y * dsB.y;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (unsigned frag = 0; frag < NFRAG; ++frag) {
        const unsigned local_t = frag * 16u + (lane & 15u);
        const unsigned packed = order[t0 + local_t];
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const unsigned row = m0 + wid * 16u + (lane >> 4) * 8u + (unsigned)l;
            if (packed != INV && row < pc.M) {
                const unsigned tok = packed >> 16;
                const unsigned slot = packed & 0xFFFFu;
                Y[(size_t)tok * pc.dst_tok_stride + (size_t)slot * pc.M + row] =
                    accum[frag * 8u + (unsigned)l];
            }
        }
    }
}

template <unsigned NFRAG>
__device__ __forceinline__ void zinc_gemm_q5_1_experts_grouped_i8_direct(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ A_q8,
    const unsigned* __restrict__ order,
    const unsigned* __restrict__ tile_expert,
    float* __restrict__ Y,
    GroupedI8Push pc) {
    constexpr unsigned BM = 128u;
    const unsigned BT = NFRAG * 16u;
    const unsigned B_STRIDE = 36u;
    const unsigned INV = 0xFFFFFFFFu;
    __shared__ __align__(16) int Btile[BT * B_STRIDE];
    __shared__ __align__(16) half2 Adm[BM * 4u];

    const unsigned expert = tile_expert[blockIdx.y];
    if (expert == INV) return;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned wid = tid >> 5;
    const unsigned m0 = blockIdx.x * BM;
    const unsigned t0 = blockIdx.y * BT;
    const unsigned blocks_per_row = pc.K >> 5;
    const unsigned nsuper = (pc.K + 127u) >> 7;
    const unsigned char* const a0 = a + (size_t)expert * pc.expert_stride + pc.base;
    half2* const Bds = (half2*)Btile;

    float accum[NFRAG * 8u];
    #pragma unroll
    for (unsigned i = 0u; i < NFRAG * 8u; ++i) accum[i] = 0.0f;

    using zinc_q51_direct_i32x2_t = __attribute__((__vector_size__(2 * sizeof(int)))) int;
    using zinc_q51_direct_i32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;

    const unsigned wr = wid * 16u + (lane & 15u);
    const unsigned row = m0 + wr;
    const unsigned wk = (lane >> 4) * 2u;

    for (unsigned sb = 0u; sb < nsuper; ++sb) {
        #pragma unroll
        for (unsigned i = tid; i < BM * 4u; i += blockDim.x) {
            const unsigned sr = i >> 2;
            const unsigned g = i & 3u;
            const unsigned scale_row = m0 + sr;
            Adm[i] = scale_row < pc.M && sb * 4u + g < blocks_per_row
                ? *(const half2*)(a0 + ((size_t)scale_row * blocks_per_row + sb * 4u + g) * 24u)
                : __floats2half2_rn(0.0f, 0.0f);
        }

        #pragma unroll
        for (unsigned l0 = 0u; l0 < BT * B_STRIDE; l0 += blockDim.x) {
            const unsigned l = l0 + tid;
            if (l < BT * B_STRIDE) {
                const unsigned local_t = l / B_STRIDE;
                const unsigned word = l - local_t * B_STRIDE;
                const unsigned packed = order[t0 + local_t];
                if (packed != INV) {
                    const unsigned tok = packed >> 16;
                    const unsigned slot = packed & 0xFFFFu;
                    const unsigned src_row = pc.route_stride != 0u ? tok * pc.route_stride + slot : tok;
                    const int* src = (const int*)A_q8 + ((size_t)sb * pc.T + src_row) * B_STRIDE;
                    Btile[l] = src[word];
                } else {
                    Btile[l] = 0;
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (unsigned g = 0u; g < 4u; ++g) {
            if (sb * 4u + g >= blocks_per_row) continue;
            zinc_q51_direct_i32x8_t ci_frag[NFRAG];
            #pragma unroll
            for (unsigned jt = 0u; jt < NFRAG; ++jt) ci_frag[jt] = zinc_q51_direct_i32x8_t{};

            #pragma unroll
            for (unsigned kh = 0u; kh < 2u; ++kh) {
                unsigned aq0 = 0u, aq1 = 0u;
                if (row < pc.M) {
                    const unsigned char* blk = a0 +
                        ((size_t)row * blocks_per_row + sb * 4u + g) * 24u;
                    const unsigned qword = kh * 4u + wk;
                    aq0 = zinc_q51_pack4(blk, qword);
                    aq1 = zinc_q51_pack4(blk, qword + 1u);
                }
                const zinc_q51_direct_i32x2_t av = { (int)aq0, (int)aq1 };
                #pragma unroll
                for (unsigned jt = 0u; jt < NFRAG; ++jt) {
                    const unsigned at = jt * 16u + (lane & 15u);
                    const unsigned ak = (lane >> 4) * 2u;
                    const zinc_q51_direct_i32x2_t bv = *(const zinc_q51_direct_i32x2_t*)(
                        Btile + at * B_STRIDE + 4u + g * 8u + kh * 4u + ak);
                    ci_frag[jt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, av, true, bv, ci_frag[jt], true);
                }
            }

            #pragma unroll
            for (unsigned jt = 0u; jt < NFRAG; ++jt) {
                const unsigned at = jt * 16u + (lane & 15u);
                const float2 dsB = __half22float2(Bds[at * B_STRIDE + g]);
                const int* cv = (const int*)&ci_frag[jt];
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const unsigned ri = wid * 16u + (lane >> 4) * 8u + (unsigned)l;
                    const float2 dmA = __half22float2(Adm[ri * 4u + g]);
                    accum[jt * 8u + (unsigned)l] += dmA.x * dsB.x * (float)cv[l];
                    accum[jt * 8u + (unsigned)l] += dmA.y * dsB.y;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (unsigned frag = 0u; frag < NFRAG; ++frag) {
        const unsigned packed = order[t0 + frag * 16u + (lane & 15u)];
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const unsigned out_row = m0 + wid * 16u + (lane >> 4) * 8u + (unsigned)l;
            if (packed != INV && out_row < pc.M) {
                const unsigned tok = packed >> 16;
                const unsigned slot = packed & 0xFFFFu;
                Y[(size_t)tok * pc.dst_tok_stride + (size_t)slot * pc.M + out_row] =
                    accum[frag * 8u + (unsigned)l];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_q5_1_experts_grouped_i8(
    const unsigned char* a, const unsigned char* xq, const unsigned* order,
    const unsigned* tile_expert, float* y, GroupedI8Push pc) {
    zinc_gemm_q5_1_experts_grouped_i8<4u>(a, xq, order, tile_expert, y, pc);
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_q5_1_experts_grouped_i8_t16(
    const unsigned char* a, const unsigned char* xq, const unsigned* order,
    const unsigned* tile_expert, float* y, GroupedI8Push pc) {
    zinc_gemm_q5_1_experts_grouped_i8<1u>(a, xq, order, tile_expert, y, pc);
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_q5_1_experts_grouped_i8_t16_direct(
    const unsigned char* a, const unsigned char* xq, const unsigned* order,
    const unsigned* tile_expert, float* y, GroupedI8Push pc) {
    zinc_gemm_q5_1_experts_grouped_i8_direct<1u>(a, xq, order, tile_expert, y, pc);
}

#elif !defined(ZINC_INTEL) // NVRTC builds no-argument stubs
extern "C" __global__ void gemm_q4k_experts_grouped_i8() {}
extern "C" __global__ void gemm_q4k_experts_grouped_i8_direct() {}
extern "C" __global__ void gemm_q4k_experts_grouped_i8_t16() {}
extern "C" __global__ void gemm_q4k_experts_grouped_i8_t16_direct() {}
extern "C" __global__ void gemm_q4k_experts_grouped_i8_direct_v2() {}
extern "C" __global__ void gemm_q4k_experts_grouped_i8_t16_direct_v2() {}
extern "C" __global__ void gemm_q4k_experts_grouped_i8_t16_m64() {}
extern "C" __global__ void gemm_q4k_experts_grouped_i8_t16_m32() {}
extern "C" __global__ void gemm_q5k_experts_grouped_i8() {}
extern "C" __global__ void gemm_q5k_experts_grouped_i8_t16() {}
extern "C" __global__ void gemm_q5k_experts_grouped_i8_t16_m32() {}
extern "C" __global__ void gemm_q6k_experts_grouped_i8() {}
extern "C" __global__ void gemm_q6k_experts_grouped_i8_t16() {}
extern "C" __global__ void gemm_q6k_experts_grouped_i8_t16_m32() {}
extern "C" __global__ void gemm_iq4xs_experts_grouped_i8() {}
extern "C" __global__ void gemm_iq4xs_experts_grouped_i8_t16() {}
extern "C" __global__ void gemm_q5_1_experts_grouped_i8() {}
extern "C" __global__ void gemm_q5_1_experts_grouped_i8_t16() {}
extern "C" __global__ void gemm_q5_1_experts_grouped_i8_t16_direct() {}
#endif

// ---- gemm_q4k_q8_dp4a — Q4_K weights × Q8_0 pre-quantized input, DP4a ------
// Reads pre-quantized Q8_0 activations (from quantize_act_q8_0) instead of
// quantizing float on-the-fly in the K-loop. Saves ~40% per-iteration cost.
struct GemmQ8Push { unsigned M, K, T, a_offset, x_q8_stride; };
extern "C" __global__ __launch_bounds__(256, 4) void gemm_q4k_q8_dp4a(
    const unsigned* __restrict__ a_u32,
    const unsigned char* __restrict__ x_q8,
    float* __restrict__ Y, GemmQ8Push pc)
{
    const unsigned BM=64u, BT=1u;  // One token per block (matvec-style for now)
    unsigned row = blockIdx.x * BM + (threadIdx.x >> 2);  // 64 rows, 4 threads per row
    unsigned t = blockIdx.y;
    unsigned grp = threadIdx.x & 3u;  // 0..3: which group of 4 within BK
    if (row >= pc.M) return;

    unsigned bpr = pc.K >> 8;
    const unsigned char* xq8 = x_q8 + (size_t)t * pc.x_q8_stride;
    float acc = 0.0f;

    // Iterate over K in chunks of 32 (one Q8_0 block per chunk)
    for (unsigned c = 0u; c < (pc.K >> 5); c++) {
        unsigned sbk = c >> 3, sb8 = c & 7u;

        // --- Weight Q4_K ---
        unsigned blk = (pc.a_offset >> 2) + row * bpr * 36u + sbk * 36u;
        unsigned dd = a_u32[blk];
        float d_w = zinc_half_to_float((unsigned short)(dd & 0xFFFFu));
        float dm_w = zinc_half_to_float((unsigned short)(dd >> 16));
        const unsigned char* sc = (const unsigned char*)(a_u32 + blk + 1u);
        unsigned char s, mn;
        zinc_q4k_scale_min((int)sb8, sc, &s, &mn);

        // Weight nibbles: 4 packed int8 (from 4-bit nibbles, 0-15)
        const unsigned char* qs = (const unsigned char*)(a_u32 + blk + 4u);
        unsigned q_off = (sb8 >> 1) * 32u + grp * 4u;
        unsigned w32 = *((const unsigned*)(qs + q_off));
        int w_pk = (sb8 & 1u) == 0u ? (int)(w32 & 0x0F0F0F0Fu)
                                     : (int)((w32 >> 4) & 0x0F0F0F0Fu);

        // --- Input Q8_0 (pre-quantized) ---
        const unsigned char* ab = xq8 + (size_t)c * 36u;
        float d_a = zinc_half_to_float((unsigned short)((unsigned)ab[0] | ((unsigned)ab[1] << 8)));
        const unsigned char* ap = ab + 4u + grp * 4u;
        int a_pk = (int)ap[0] | ((int)ap[1] << 8) | ((int)ap[2] << 16) | ((int)ap[3] << 24);

        // DP4a: sum of nibble[i] * int8[i]
        int dp = __dp4a(w_pk, a_pk, 0);

        // Accumulate scaled result
        acc += (float)dp * d_w * (float)s * d_a;
    }

    // Reduce 4 partial sums per row via shared memory
    __shared__ float s_row[BM];
    unsigned row_idx = threadIdx.x >> 2;
    unsigned slot = threadIdx.x & 3u;
    // Thread 0 of each group initializes
    if (slot == 0) s_row[row_idx] = 0.0f;
    __syncthreads();
    atomicAdd(&s_row[row_idx], acc);
    __syncthreads();

    if (slot == 0 && t < pc.T) {
        Y[(size_t)t * pc.M + row] = s_row[row_idx];
    }
}

// ---- gemm_q4k_dp4a — DP4a int8 dot product Q4_K GEMM ------------------------
// Key insight: Q4_K nibbles (0-15) are valid unsigned int8 values. Instead of
// dequanting to float (20+ instructions/element), just extract nibbles and pack
// 4 per int32 for __dp4a (1 instruction per 4 multiplies). Input activations
// are quantized to int8 with a fixed scale. Weight scale (d*scale, dmin*min)
// applied post-accumulation.
//
// Math: result = d_sc * sum(nib*in)/scale - dm_mn * sum(in)
//   DP4a computes sum(nib * in_int8) = scale * sum(nib * in)
//   So: result = d_sc * dp4a / scale - dm_mn * sum_input
extern "C" __global__ __launch_bounds__(256, 3) void gemm_q4k_dp4a(const unsigned* a_u32, const float* A,
    const unsigned char* Ab_q8, float* Y, GemmPush pc) {
    const unsigned BM=64u, BT=64u, BK=32u;
    __shared__ int Ws_pk[BK/4 * BM];       // [8][64] packed nibble int32
    __shared__ int As_pk[BK/4 * BT];       // [8][64] packed int8 input
    __shared__ float W_dsc[BM], W_dmn[BM]; // per-row weight scales
    __shared__ float A_inv[BT];            // per-token max_abs/127 (inverse scale)
    __shared__ float A_sum[BT];            // per-token sum(input)

    unsigned m0=blockIdx.x*BM, t0=blockIdx.y*BT, bpr=pc.K>>8, nchunk=pc.K>>5;
    unsigned tid=threadIdx.x, tx=tid&15u, ty=tid>>4;
    unsigned wid=tid>>5, lane=tid&31u;
    unsigned a0=(pc.a_offset>>2);
    const float* Ab=A+(pc.x_offset>>2);
    float acc[4][4]; memset(acc,0,sizeof(acc));

    for (unsigned c=0u; c<nchunk; c++) {
        unsigned sbk=c>>3, sb8=c&7u;
        // W: extract nibbles + store scales (same as before)
        #pragma unroll
        for (int u=0;u<8;u++){
            unsigned r=wid+(unsigned)u*8u, row=m0+r;
            if(row<pc.M){
                unsigned blk=a0+row*bpr*36u+sbk*36u;
                if(lane==0){
                    unsigned dd=a_u32[blk];
                    float d=zinc_half_to_float((unsigned short)(dd&0xFFFFu));
                    float dm=zinc_half_to_float((unsigned short)(dd>>16));
                    const unsigned char* sc=(const unsigned char*)(a_u32+blk+1u);
                    unsigned char s,mn; zinc_q4k_scale_min((int)sb8,sc,&s,&mn);
                    W_dsc[r]=d*(float)s; W_dmn[r]=dm*(float)mn;
                }
                if(lane<8u){
                    const unsigned char* qs=(const unsigned char*)(a_u32+blk+4u);
                    unsigned off=(sb8>>1)*32u+lane*4u;
                    unsigned q32=*((const unsigned*)(qs+off));
                    Ws_pk[lane*BM+r]=(sb8&1u)==0u ? (int)(q32&0x0F0F0F0Fu) : (int)((q32>>4)&0x0F0F0F0Fu);
                }
            } else {
                if(lane<8u) Ws_pk[lane*BM+r]=0;
                if(lane==0){W_dsc[r]=0;W_dmn[r]=0;}
            }
        }
        // A: dynamic per-token quantization with warp-reduce max_abs + sum
        // OR: read pre-quantized Q8_0 if pc.q8_stride > 0
        #pragma unroll
        for (int u=0;u<8;u++){
            unsigned t=wid+(unsigned)u*8u, tok=t0+t;
            if(tok<pc.T){
                if (pc.q8_stride != 0u) {
                    // Pre-quantized Q8_0 path: read scale + packed int8 directly
                    const unsigned char* ab = Ab_q8 + (size_t)tok * pc.q8_stride + (size_t)c * 36u;
                    float d = zinc_half_to_float((unsigned short)((unsigned)ab[0] | ((unsigned)ab[1] << 8)));
                    float sv = 0.0f;
                    if(lane<8u){
                        const unsigned char* p = ab + 4u + lane * 4u;
                        int pk = (int)p[0] | ((int)p[1] << 8) | ((int)p[2] << 16) | ((int)p[3] << 24);
                        As_pk[lane*BT+t] = pk;
                        // Sum of 32 int8 values (each lane sums 4)
                        sv = (float)((signed char)(pk & 0xFF)) + (float)((signed char)((pk >> 8) & 0xFF))
                           + (float)((signed char)((pk >> 16) & 0xFF)) + (float)((signed char)((pk >> 24) & 0xFF));
                    }
                    // Warp-reduce sum across 8 lanes
                    for(int o=4;o>0;o>>=1) sv += __shfl_xor_sync(0xFFFFFFFFu, sv, o);
                    if(lane==0){A_inv[t]=d; A_sum[t]=d*sv;}
                } else {
                    // Dynamic quantization from float input
                    float val=Ab[(size_t)tok*pc.K+c*32u+lane];
                    float av=fabsf(val), sv=val;
                    for(int o=16;o>0;o>>=1){
                        av=fmaxf(av,__shfl_xor_sync(0xFFFFFFFFu,av,o));
                        sv+=__shfl_xor_sync(0xFFFFFFFFu,sv,o);
                    }
                    float scale=127.0f/fmaxf(av,1e-5f);
                    float inv_sc=fmaxf(av,1e-5f)/127.0f;
                    if(lane==0){A_inv[t]=inv_sc; A_sum[t]=sv;}
                    if(lane<8u){
                        float v0=Ab[(size_t)tok*pc.K+c*32u+lane*4u];
                        float v1=Ab[(size_t)tok*pc.K+c*32u+lane*4u+1u];
                        float v2=Ab[(size_t)tok*pc.K+c*32u+lane*4u+2u];
                        float v3=Ab[(size_t)tok*pc.K+c*32u+lane*4u+3u];
                        int pk=0;
                        pk|=(max(-128,min(127,__float2int_rn(v0*scale)))&0xFF);
                        pk|=(max(-128,min(127,__float2int_rn(v1*scale)))&0xFF)<<8;
                        pk|=(max(-128,min(127,__float2int_rn(v2*scale)))&0xFF)<<16;
                        pk|=(max(-128,min(127,__float2int_rn(v3*scale)))&0xFF)<<24;
                        As_pk[lane*BT+t]=pk;
                    }
                }
            } else {
                if(lane<8u) As_pk[lane*BT+t]=0;
                if(lane==0){A_inv[t]=0;A_sum[t]=0;}
            }
        }
        __syncthreads();
        // DP4a multiply
        int ia[4][4]; memset(ia,0,sizeof(ia));
        #pragma unroll
        for(unsigned kk4=0u;kk4<BK/4;kk4++){
            int ar[4];
            #pragma unroll
            for(int j=0;j<4;j++) ar[j]=As_pk[kk4*BT+tx*4u+(unsigned)j];
            #pragma unroll
            for(int i=0;i<4;i++){
                int w=Ws_pk[kk4*BM+ty*4u+(unsigned)i];
                #pragma unroll
                for(int j=0;j<4;j++) ia[i][j]=__dp4a(w,ar[j],ia[i][j]);
            }
        }
        // Apply scales: acc += d_sc * dp4a * inv_sc - dmn * sum
        #pragma unroll
        for(int i=0;i<4;i++){
            float dsc=W_dsc[ty*4u+(unsigned)i], dmn=W_dmn[ty*4u+(unsigned)i];
            #pragma unroll
            for(int j=0;j<4;j++){
                unsigned ti=tx*4u+(unsigned)j;
                acc[i][j]+=dsc*(float)ia[i][j]*A_inv[ti] - dmn*A_sum[ti];
            }
        }
        __syncthreads();
    }
    // Write output
    #pragma unroll
    for(int i=0;i<4;i++){
        unsigned row=m0+ty*4u+(unsigned)i;
        #pragma unroll
        for(int j=0;j<4;j++){
            unsigned tok=t0+tx*4u+(unsigned)j;
            if(row<pc.M&&tok<pc.T){
                unsigned yi=(pc.y_offset>>2)+(size_t)tok*pc.M+row;
                if(pc.acc_mode!=0u) Y[yi]+=acc[i][j]; else Y[yi]=acc[i][j];
            }
        }
    }
}
// Mirror of gemm_q4k_tiled_v2 (64x64 tile, 256 threads, 4x4 register micro-tile,
// BK=32) with the Q6_K dequant in the stage-to-shared step. Q6_K block = 210
// bytes/256 elems: ql[0..127] low4, qh[128..191] high2, scales[192..207] int8,
// d[208..209] f16; q = (ql_nibble | (qh_bits<<4)) 6-bit; value = d*sc*(q-32).
// Q6_K is BYTE-addressed -> param `const unsigned char* a`, pc.a_offset is BYTES.
extern "C" __global__ void gemm_q6k_tiled_v2(const unsigned char* a, const float* A, float* Y, GemmPush pc) {
    const unsigned BM=64u, BT=64u, BK=32u;
    __shared__ float Ws[BK*BM]; __shared__ float As[BK*BT];
    unsigned m0=blockIdx.x*BM, t0=blockIdx.y*BT, bpr=pc.K>>8, nchunk=pc.K>>5;
    unsigned tid=threadIdx.x, tx=tid&15u, ty=tid>>4;
    const float* Abase=A+(pc.x_offset>>2);
    float acc[4][4];
    #pragma unroll
    for(int i=0;i<4;i++) for(int j=0;j<4;j++) acc[i][j]=0.0f;
    for(unsigned c=0;c<nchunk;c++){
        #pragma unroll
        for(int u=0;u<8;u++){ unsigned idx=tid+(unsigned)u*256u, r=idx>>5, l=idx&31u, row=m0+r; float wv=0.0f;
            if(row<pc.M){ unsigned e=c*32u+l, within=e&255u, sb=e>>8;
                const unsigned char* blk=a+pc.a_offset+(size_t)row*bpr*210u+(size_t)sb*210u;
                float d=zinc_half_to_float((unsigned short)((unsigned)blk[208]|((unsigned)blk[209]<<8)));
                unsigned half_=within>>7, wh=within&127u, ll=wh&31u, group=wh>>5;
                const unsigned char* ql=blk+(size_t)half_*64u;
                const unsigned char* qh=blk+128u+(size_t)half_*32u;
                const signed char* sc=(const signed char*)(blk+192u+(size_t)half_*8u);
                unsigned is=ll>>4, qhb=qh[ll], q, sci;
                if(group==0u){ q=(ql[ll]&0xFu)|(((qhb>>0)&3u)<<4); sci=is+0u; }
                else if(group==1u){ q=(ql[ll+32u]&0xFu)|(((qhb>>2)&3u)<<4); sci=is+2u; }
                else if(group==2u){ q=(ql[ll]>>4)|(((qhb>>4)&3u)<<4); sci=is+4u; }
                else { q=(ql[ll+32u]>>4)|(((qhb>>6)&3u)<<4); sci=is+6u; }
                wv=d*(float)sc[sci]*((float)q-32.0f); }
            Ws[l*BM+r]=wv; }
        #pragma unroll
        for(int u=0;u<8;u++){ unsigned idx=tid+(unsigned)u*256u, t=idx>>5, l=idx&31u, tok=t0+t;
            As[l*BT+t]=(tok<pc.T)?Abase[(size_t)tok*pc.K+c*32u+l]:0.0f; }
        __syncthreads();
        #pragma unroll
        for(unsigned kk=0;kk<BK;kk++){ float wr[4],ar[4];
            #pragma unroll
            for(int i=0;i<4;i++) wr[i]=Ws[kk*BM+ty*4u+(unsigned)i];
            #pragma unroll
            for(int j=0;j<4;j++) ar[j]=As[kk*BT+tx*4u+(unsigned)j];
            #pragma unroll
            for(int i=0;i<4;i++)
                #pragma unroll
                for(int j=0;j<4;j++) acc[i][j]+=wr[i]*ar[j]; }
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<4;i++){ unsigned row=m0+ty*4u+(unsigned)i;
        #pragma unroll
        for(int j=0;j<4;j++){ unsigned tok=t0+tx*4u+(unsigned)j;
            if(row<pc.M&&tok<pc.T){ unsigned yi=(pc.y_offset>>2)+(size_t)tok*pc.M+row; if(pc.acc_mode!=0u) Y[yi]+=acc[i][j]; else Y[yi]=acc[i][j]; } } }
}

// ---- gemm_q5k_tiled_v2 — register-blocked prefill GEMM for Q5_K weights ------
// Mirror of gemm_q4k_tiled_v2 with Q5_K dequant in the stage-to-shared step.
// Q5_K block = 176 B/256 elems: d,dmin f16 [0..3]; scales[4..15] (12B); qh[16..47]
// (32B 5th-bit); qs[48..175] (128B). q5 = nib + (qh_bit?16:0); value = d*sc*q5 - dmin*mn.
extern "C" __global__ void gemm_q5k_tiled_v2(const unsigned char* a, const float* A, float* Y, GemmPush pc) {
    const unsigned BM=64u, BT=64u, BK=32u;
    __shared__ float Ws[BK*BM]; __shared__ float As[BK*BT];
    unsigned m0=blockIdx.x*BM, t0=blockIdx.y*BT, bpr=pc.K>>8, nchunk=pc.K>>5;
    unsigned tid=threadIdx.x, tx=tid&15u, ty=tid>>4;
    const float* Abase=A+(pc.x_offset>>2);
    float acc[4][4];
    #pragma unroll
    for(int i=0;i<4;i++) for(int j=0;j<4;j++) acc[i][j]=0.0f;
    for(unsigned c=0;c<nchunk;c++){
        #pragma unroll
        for(int u=0;u<8;u++){ unsigned idx=tid+(unsigned)u*256u, r=idx>>5, l=idx&31u, row=m0+r; float wv=0.0f;
            if(row<pc.M){ unsigned e=c*32u+l, within=e&255u, sb=e>>8;
                const unsigned char* blk=a+pc.a_offset+(size_t)row*bpr*176u+(size_t)sb*176u;
                float d=zinc_half_to_float((unsigned short)((unsigned)blk[0]|((unsigned)blk[1]<<8)));
                float dmin=zinc_half_to_float((unsigned short)((unsigned)blk[2]|((unsigned)blk[3]<<8)));
                const unsigned char* scales=blk+4u; const unsigned char* qh=blk+16u; const unsigned char* qs=blk+48u;
                unsigned chunk=within>>6, half_=(within&63u)>>5, ll=within&31u;
                unsigned char qb=qs[chunk*32u+ll]; unsigned nib=half_==0u?(qb&0xFu):(unsigned)(qb>>4);
                unsigned bit=(qh[ll]>>(2u*chunk+half_))&1u; unsigned q5=nib+(bit?16u:0u);
                unsigned char sc,mn; zinc_q4k_scale_min((int)(chunk*2u+half_),scales,&sc,&mn);
                wv=d*(float)sc*(float)q5 - dmin*(float)mn; }
            Ws[l*BM+r]=wv; }
        #pragma unroll
        for(int u=0;u<8;u++){ unsigned idx=tid+(unsigned)u*256u, t=idx>>5, l=idx&31u, tok=t0+t;
            As[l*BT+t]=(tok<pc.T)?Abase[(size_t)tok*pc.K+c*32u+l]:0.0f; }
        __syncthreads();
        #pragma unroll
        for(unsigned kk=0;kk<BK;kk++){ float wr[4],ar[4];
            #pragma unroll
            for(int i=0;i<4;i++) wr[i]=Ws[kk*BM+ty*4u+(unsigned)i];
            #pragma unroll
            for(int j=0;j<4;j++) ar[j]=As[kk*BT+tx*4u+(unsigned)j];
            #pragma unroll
            for(int i=0;i<4;i++)
                #pragma unroll
                for(int j=0;j<4;j++) acc[i][j]+=wr[i]*ar[j]; }
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<4;i++){ unsigned row=m0+ty*4u+(unsigned)i;
        #pragma unroll
        for(int j=0;j<4;j++){ unsigned tok=t0+tx*4u+(unsigned)j;
            if(row<pc.M&&tok<pc.T){ unsigned yi=(pc.y_offset>>2)+(size_t)tok*pc.M+row; if(pc.acc_mode!=0u) Y[yi]+=acc[i][j]; else Y[yi]=acc[i][j]; } } }
}

// ---- gemm_q8_0_tiled_v2 — register-blocked prefill GEMM for Q8_0 weights -----
// Mirror of gemm_q4k_tiled_v2 (64x64 tile, 256 threads, 4x4 register micro-tile,
// BK=32) with Q8_0 dequant in the stage-to-shared step. Q8_0 block = 34 B/32
// elems: f16 d [0..1], 32 int8 qs [2..33]; value = d * q (matches dmmv_q8_0's
// d*(float)q so the batched gemma4-MoE shared-expert FFN stays output-identical
// to the per-token path). Byte-addressed -> param `const unsigned char* a`,
// pc.a_offset is BYTES. BK=32 == one Q8_0 block, so chunk c maps to block c.
extern "C" __global__ void gemm_q8_0_tiled_v2(const unsigned char* a, const float* A, float* Y, GemmPush pc) {
    const unsigned BM=64u, BT=64u, BK=32u;
    __shared__ float Ws[BK*BM]; __shared__ float As[BK*BT];
    unsigned m0=blockIdx.x*BM, t0=blockIdx.y*BT, bpr=pc.K>>5, nchunk=pc.K>>5;
    unsigned tid=threadIdx.x, tx=tid&15u, ty=tid>>4;
    const float* Abase=A+(pc.x_offset>>2);
    float acc[4][4];
    #pragma unroll
    for(int i=0;i<4;i++) for(int j=0;j<4;j++) acc[i][j]=0.0f;
    for(unsigned c=0;c<nchunk;c++){
        #pragma unroll
        for(int u=0;u<8;u++){ unsigned idx=tid+(unsigned)u*256u, r=idx>>5, l=idx&31u, row=m0+r; float wv=0.0f;
            if(row<pc.M){ const unsigned char* blk=a+pc.a_offset+(size_t)row*bpr*34u+(size_t)c*34u;
                float d=zinc_half_to_float((unsigned short)((unsigned)blk[0]|((unsigned)blk[1]<<8)));
                signed char q=(signed char)blk[2u+l];
                wv=d*(float)q; }
            Ws[l*BM+r]=wv; }
        #pragma unroll
        for(int u=0;u<8;u++){ unsigned idx=tid+(unsigned)u*256u, t=idx>>5, l=idx&31u, tok=t0+t;
            As[l*BT+t]=(tok<pc.T)?Abase[(size_t)tok*pc.K+c*32u+l]:0.0f; }
        __syncthreads();
        #pragma unroll
        for(unsigned kk=0;kk<BK;kk++){ float wr[4],ar[4];
            #pragma unroll
            for(int i=0;i<4;i++) wr[i]=Ws[kk*BM+ty*4u+(unsigned)i];
            #pragma unroll
            for(int j=0;j<4;j++) ar[j]=As[kk*BT+tx*4u+(unsigned)j];
            #pragma unroll
            for(int i=0;i<4;i++)
                #pragma unroll
                for(int j=0;j<4;j++) acc[i][j]+=wr[i]*ar[j]; }
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<4;i++){ unsigned row=m0+ty*4u+(unsigned)i;
        #pragma unroll
        for(int j=0;j<4;j++){ unsigned tok=t0+tx*4u+(unsigned)j;
            if(row<pc.M&&tok<pc.T){ unsigned yi=(pc.y_offset>>2)+(size_t)tok*pc.M+row; if(pc.acc_mode!=0u) Y[yi]+=acc[i][j]; else Y[yi]=acc[i][j]; } } }
}

// ---- gemm_f32_tiled_v2 — register-blocked prefill GEMM for plain f32 weights --
// Mirror of gemm_q4k_tiled_v2 (64x64 tile, 256 threads, 4x4 register micro-tile,
// BK=32) with NO dequant — the W tile is staged straight from a row-major f32
// weight [M, K] (W[row*K + k]). Same K-tile accumulation as the quant GEMMs, so
// Y[T,M] = A[T,K]·W[M,K]^T is the batched twin of looping dmmv_f32 per token
// (token-correct, not necessarily bit-identical — same class as the quant GEMMs).
// Used by the gemma4-MoE batched router (ffn_gate_inp.weight is f32). pc.a_offset
// is BYTES.
extern "C" __global__ void gemm_f32_tiled_v2(const float* W, const float* A, float* Y, GemmPush pc) {
    const unsigned BM=64u, BT=64u, BK=32u;
    __shared__ float Ws[BK*BM]; __shared__ float As[BK*BT];
    unsigned m0=blockIdx.x*BM, t0=blockIdx.y*BT, nchunk=(pc.K+31u)>>5;
    unsigned tid=threadIdx.x, tx=tid&15u, ty=tid>>4;
    const float* Wbase=W+(pc.a_offset>>2);
    const float* Abase=A+(pc.x_offset>>2);
    float acc[4][4];
    #pragma unroll
    for(int i=0;i<4;i++) for(int j=0;j<4;j++) acc[i][j]=0.0f;
    for(unsigned c=0;c<nchunk;c++){
        #pragma unroll
        for(int u=0;u<8;u++){ unsigned idx=tid+(unsigned)u*256u, r=idx>>5, l=idx&31u, row=m0+r, k=c*32u+l;
            Ws[l*BM+r]=(row<pc.M && k<pc.K)?Wbase[(size_t)row*pc.K+k]:0.0f; }
        #pragma unroll
        for(int u=0;u<8;u++){ unsigned idx=tid+(unsigned)u*256u, t=idx>>5, l=idx&31u, tok=t0+t, k=c*32u+l;
            As[l*BT+t]=(tok<pc.T && k<pc.K)?Abase[(size_t)tok*pc.K+k]:0.0f; }
        __syncthreads();
        #pragma unroll
        for(unsigned kk=0;kk<BK;kk++){ float wr[4],ar[4];
            #pragma unroll
            for(int i=0;i<4;i++) wr[i]=Ws[kk*BM+ty*4u+(unsigned)i];
            #pragma unroll
            for(int j=0;j<4;j++) ar[j]=As[kk*BT+tx*4u+(unsigned)j];
            #pragma unroll
            for(int i=0;i<4;i++)
                #pragma unroll
                for(int j=0;j<4;j++) acc[i][j]+=wr[i]*ar[j]; }
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<4;i++){ unsigned row=m0+ty*4u+(unsigned)i;
        #pragma unroll
        for(int j=0;j<4;j++){ unsigned tok=t0+tx*4u+(unsigned)j;
            if(row<pc.M&&tok<pc.T){ unsigned yi=(pc.y_offset>>2)+(size_t)tok*pc.M+row; if(pc.acc_mode!=0u) Y[yi]+=acc[i][j]; else Y[yi]=acc[i][j]; } } }
}

// Split-K twin of gemm_f32_tiled_v2 for narrow outputs (Qwen4's router,
// M = 256) where the 64x64 tiles leave most of the GPU idle. Block z sums K
// columns [z * kchunk, (z + 1) * kchunk) and writes its partial to
// P[z][tok][row]; splitk_reduce adds the parts in a fixed order, so the result
// is deterministic. kchunk is a multiple of 32. grid = (ceil(M/64), ceil(T/64), parts).
struct SplitKPush { unsigned M, K, T, kchunk; };
extern "C" __global__ void gemm_f32_tiled_splitk(const float* W, const float* A, float* P, SplitKPush pc) {
    const unsigned BM=64u, BT=64u, BK=32u;
    __shared__ float Ws[BK*BM]; __shared__ float As[BK*BT];
    unsigned m0=blockIdx.x*BM, t0=blockIdx.y*BT;
    const unsigned kbeg = blockIdx.z * pc.kchunk;
    const unsigned kend = min(pc.K, kbeg + pc.kchunk);
    unsigned tid=threadIdx.x, tx=tid&15u, ty=tid>>4;
    float acc[4][4];
    #pragma unroll
    for(int i=0;i<4;i++) for(int j=0;j<4;j++) acc[i][j]=0.0f;
    for(unsigned kb=kbeg;kb<kend;kb+=BK){
        #pragma unroll
        for(int u=0;u<8;u++){ unsigned idx=tid+(unsigned)u*256u, r=idx>>5, l=idx&31u, row=m0+r, k=kb+l;
            Ws[l*BM+r]=(row<pc.M && k<kend)?W[(size_t)row*pc.K+k]:0.0f; }
        #pragma unroll
        for(int u=0;u<8;u++){ unsigned idx=tid+(unsigned)u*256u, t=idx>>5, l=idx&31u, tok=t0+t, k=kb+l;
            As[l*BT+t]=(tok<pc.T && k<kend)?A[(size_t)tok*pc.K+k]:0.0f; }
        __syncthreads();
        #pragma unroll
        for(unsigned kk=0;kk<BK;kk++){ float wr[4],ar[4];
            #pragma unroll
            for(int i=0;i<4;i++) wr[i]=Ws[kk*BM+ty*4u+(unsigned)i];
            #pragma unroll
            for(int j=0;j<4;j++) ar[j]=As[kk*BT+tx*4u+(unsigned)j];
            #pragma unroll
            for(int i=0;i<4;i++)
                #pragma unroll
                for(int j=0;j<4;j++) acc[i][j]+=wr[i]*ar[j]; }
        __syncthreads();
    }
    float* Pz = P + (size_t)blockIdx.z * pc.T * pc.M;
    #pragma unroll
    for(int i=0;i<4;i++){ unsigned row=m0+ty*4u+(unsigned)i;
        #pragma unroll
        for(int j=0;j<4;j++){ unsigned tok=t0+tx*4u+(unsigned)j;
            if(row<pc.M&&tok<pc.T) Pz[(size_t)tok*pc.M+row]=acc[i][j]; } }
}

// Y[i] = sum over parts of P[z][i], in part order. grid = ceil(n/256).
struct SplitKReducePush { unsigned n, parts; };
extern "C" __global__ void splitk_reduce(const float* P, float* Y, SplitKReducePush pc) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pc.n) return;
    float sum = 0.0f;
    for (unsigned z = 0; z < pc.parts; ++z) sum += P[(size_t)z * pc.n + i];
    Y[i] = sum;
}

#ifndef ZINC_ROCM
// ---- gemm_f16_tc — tensor-core GEMM with PRE-DEQUANTED fp16 weights ---------
// Skip Q4_K dequant entirely — weight is already fp16. 10-30x faster than
// gemm_q4k_tc because the dequant (95% of kernel time) is eliminated.
// Requires pre-dequanted weights via ZINC_PRE_DEQUANT cache.
extern "C" __global__ void gemm_f16_tc(const unsigned short* W, const float* A, float* Y, GemmPush pc) {
    const unsigned BM=64u, BT=64u, BK=32u;
    __shared__ half Ws[BM*BK];
    __shared__ half As[BK*BT];
    __shared__ float Cs[BT*BM];
    unsigned m0=blockIdx.x*BM, t0=blockIdx.y*BT;
    unsigned nchunk=(pc.K+31u)>>5;
    unsigned tid=threadIdx.x;
    unsigned warp=tid>>5, fm=warp>>2, ft=warp&3u;
    const half* Wbase=(const half*)W + (pc.a_offset>>1);
    const float* Abase=A+(pc.x_offset>>2);

    wmma::fragment<wmma::accumulator,16,16,16,float> c0,c1;
    wmma::fill_fragment(c0,0.0f); wmma::fill_fragment(c1,0.0f);

    for (unsigned c=0u;c<nchunk;c++){
        // Weight: direct fp16 copy from global (NO DEQUANT)
        #pragma unroll
        for(int u=0;u<8;u++){
            unsigned idx=tid+(unsigned)u*256u;
            unsigned r=idx>>5,l=idx&31u,row=m0+r,k=c*32u+l;
            Ws[r*BK+l]=(row<pc.M&&k<pc.K)?Wbase[(size_t)row*pc.K+k]:(half)0;
        }
        // Input: f32→fp16
        #pragma unroll
        for(int u=0;u<8;u++){
            unsigned idx=tid+(unsigned)u*256u;
            unsigned t=idx>>5,l=idx&31u,tok=t0+t,k=c*32u+l;
            As[l*BT+t]=(tok<pc.T&&k<pc.K)?__float2half(Abase[(size_t)tok*pc.K+k]):(half)0;
        }
        __syncthreads();
        #pragma unroll
        for(unsigned ks=0;ks<2;ks++){
            wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a0f,a1f;
            wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> bf;
            wmma::load_matrix_sync(a0f,&Ws[(fm*16u)*BK+ks*16u],BK);
            wmma::load_matrix_sync(a1f,&Ws[((fm+2u)*16u)*BK+ks*16u],BK);
            wmma::load_matrix_sync(bf,&As[(ks*16u)*BT+ft*16u],BT);
            wmma::mma_sync(c0,a0f,bf,c0);
            wmma::mma_sync(c1,a1f,bf,c1);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(&Cs[(ft*16u)*BM+fm*16u],c0,BM,wmma::mem_col_major);
    wmma::store_matrix_sync(&Cs[(ft*16u)*BM+(fm+2u)*16u],c1,BM,wmma::mem_col_major);
    __syncthreads();
    #pragma unroll
    for(int u=0;u<16;u++){
        unsigned idx=tid+(unsigned)u*256u;
        unsigned r=idx%BM,t=idx/BM,row=m0+r,tok=t0+t;
        if(row<pc.M&&tok<pc.T){
            unsigned yi=(pc.y_offset>>2)+(size_t)tok*pc.M+row;
            if(pc.acc_mode!=0u) Y[yi]+=Cs[t*BM+r]; else Y[yi]=Cs[t*BM+r];
        }
    }
}

// ---- gemm_q4k_tc — tensor-core (wmma) prefill GEMM for Q4_K weights ----------
// Same Y[T,M] = A[T,K]·W[M,K]^T as gemm_q4k_tiled_v2, but the inner product runs
// on the fp16 tensor cores: the dequant'd W tile and the f32 activations are cast
// to __half in shared memory, then wmma 16x16x16 fragments accumulate in fp32.
// NOT bit-identical to the f32 tiled GEMM (fp16 input rounding) → gated by its own
// token-correctness tolerance gate (validate_catalog), NOT the byte-identical
// GEN_IDS gate. 64x64 output tile, 256 threads = 8 warps, BK=32 (one Q4_K
// sub-block = 2 wmma k-steps). Each warp owns two 16x16 accumulator fragments
// (M-blocks fm and fm+2 at the same T-block ft), so all 4x4 = 16 fragments of the
// tile are covered exactly once. The dequant + A staging mirror gemm_q4k_tiled_v2
// op-for-op (same Q4_K unpack); only the multiply switches to tensor cores.
extern "C" __global__ void gemm_q4k_tc(const unsigned* a_u32, const float* A, float* Y, GemmPush pc) {
    const unsigned BM=64u, BT=64u, BK=32u;
    __shared__ half Ws[BM*BK];   // m-major: Ws[r*BK + k]  (matrix_a row-major M×K)
    __shared__ half As[BK*BT];   // k-major: As[k*BT + t]  (matrix_b row-major K×N)
    __shared__ float Cs[BT*BM];  // token-major out tile: Cs[t*BM + m]
    unsigned m0 = blockIdx.x*BM, t0 = blockIdx.y*BT;
    unsigned bpr = pc.K >> 8;          // Q4_K superblocks per row (256 elems = 36 u32)
    unsigned nchunk = pc.K >> 5;       // K/32 sub-blocks
    unsigned tid = threadIdx.x;
    unsigned a0 = (pc.a_offset >> 2);
    const float* Abase = A + (pc.x_offset >> 2);
    unsigned warp = tid >> 5;          // 0..7
    unsigned fm = warp >> 2;           // 0..1  (M-block pair base: fm, fm+2)
    unsigned ft = warp & 3u;           // 0..3  (T-block)

    wmma::fragment<wmma::accumulator,16,16,16,float> c0, c1;
    wmma::fill_fragment(c0, 0.0f);
    wmma::fill_fragment(c1, 0.0f);

    for (unsigned c = 0; c < nchunk; c++) {
        unsigned sbk = c >> 3, sb8 = c & 7u;
        // dequant W sub-block (64 rows x 32 elems) into Ws (m-major)
        // Optimized: warp-broadcast header reads (same as gemm_q4k_tiled_v2)
        unsigned warp_id = tid >> 5;
        unsigned lane = tid & 31u;
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            unsigned r = warp_id + (unsigned)u * 8u;
            unsigned l = lane;
            unsigned row = m0 + r;
            float wv = 0.0f;
            if (row < pc.M) {
                unsigned blk = a0 + row * bpr * 36u + sbk * 36u;
                float d_sc, dm_mn;
                if (lane == 0) {
                    unsigned dd = a_u32[blk];
                    float d = zinc_half_to_float((unsigned short)(dd & 0xFFFFu));
                    float dmin = zinc_half_to_float((unsigned short)(dd >> 16));
                    const unsigned char* scales = (const unsigned char*)(a_u32 + blk + 1u);
                    unsigned char sc, mn; zinc_q4k_scale_min((int)sb8, scales, &sc, &mn);
                    d_sc = d * (float)sc;
                    dm_mn = dmin * (float)mn;
                }
                d_sc = __shfl_sync(0xFFFFFFFFu, d_sc, 0);
                dm_mn = __shfl_sync(0xFFFFFFFFu, dm_mn, 0);
                const unsigned char* qs = (const unsigned char*)(a_u32 + blk + 4u);
                unsigned char qb = qs[(sb8 >> 1) * 32u + l];
                unsigned nib = (sb8 & 1u) == 0u ? (qb & 0xFu) : (unsigned)(qb >> 4);
                wv = d_sc * (float)nib - dm_mn;
            }
            Ws[r * BK + l] = __float2half(wv);
        }
        // stage A sub-block (64 tokens x 32 elems) into As (k-major).
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            unsigned idx = tid + (unsigned)u * 256u;
            unsigned t = idx >> 5, l = idx & 31u;
            unsigned tok = t0 + t;
            As[l * BT + t] = (tok < pc.T) ? __float2half(Abase[(size_t)tok * pc.K + c * 32u + l]) : __float2half(0.0f);
        }
        __syncthreads();
        // two wmma k-steps over the 32-wide sub-block.
        #pragma unroll
        for (unsigned ks = 0; ks < 2; ks++) {
            wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a0f, a1f;
            wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> bf;
            wmma::load_matrix_sync(a0f, &Ws[(fm * 16u) * BK + ks * 16u], BK);
            wmma::load_matrix_sync(a1f, &Ws[((fm + 2u) * 16u) * BK + ks * 16u], BK);
            wmma::load_matrix_sync(bf, &As[(ks * 16u) * BT + ft * 16u], BT);
            wmma::mma_sync(c0, a0f, bf, c0);
            wmma::mma_sync(c1, a1f, bf, c1);
        }
        __syncthreads();
    }
    // store both fragments (out[m][t]) col-major into the token-major Cs tile.
    wmma::store_matrix_sync(&Cs[(ft * 16u) * BM + fm * 16u], c0, BM, wmma::mem_col_major);
    wmma::store_matrix_sync(&Cs[(ft * 16u) * BM + (fm + 2u) * 16u], c1, BM, wmma::mem_col_major);
    __syncthreads();
    // guarded copy Cs -> Y[T,M] (16 elems/thread over the 64x64 tile).
    #pragma unroll
    for (int u = 0; u < 16; u++) {
        unsigned idx = tid + (unsigned)u * 256u;   // 0..4095
        unsigned t = idx >> 6, m = idx & 63u;      // token 0..63, row 0..63
        unsigned tok = t0 + t, row = m0 + m;
        if (row < pc.M && tok < pc.T) {
            unsigned yi = (pc.y_offset >> 2) + (size_t)tok * pc.M + row;
            if (pc.acc_mode != 0u) Y[yi] += Cs[t * BM + m]; else Y[yi] = Cs[t * BM + m];
        }
    }
}

#endif // !ZINC_ROCM: NVIDIA WMMA dense kernels

// ---- f32_to_f16 — element-wise activation downcast (Effort 24 cycle 12) -------
// y[i] = __float2half(x[i]). Used to pre-convert a GEMM's f32 activation tile to
// fp16 ONCE before gemm_q4k_tc_f16a reads it. The TC GEMM otherwise re-reads the
// f32 activation from global once per output M-block (blockIdx.x) — for a 64x64
// tile that f32 activation traffic is ~7x the Q4_K weight traffic and dominates
// the memory-bound dense GEMM. Pre-converting halves it. Uses the SAME
// __float2half the TC kernel applies in shared, so the staged half bits are
// IDENTICAL → gemm_q4k_tc_f16a's output is byte-for-byte gemm_q4k_tc's.
struct F32ToF16Push { unsigned N; };
// Split each F32 value into its F16 rounding and the F16 rounding of the
// remainder; hi + lo keeps about 22 bits of the mantissa, so three F16 GEMMs
// (lo*hi + hi*lo + hi*hi) reproduce an F32 product on the matrix cores.
// lo is written at lo[lo_offset + i] so both halves can share one buffer.
struct SplitF16Push { unsigned N, lo_offset; };
extern "C" __global__ void f32_split_f16(const float* src, half* hi, half* lo, SplitF16Push pc) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pc.N) return;
    const float x = src[i];
    const half h = __float2half_rn(x);
    hi[i] = h;
    lo[pc.lo_offset + i] = __float2half_rn(x - __half2float(h));
}
extern "C" __global__ void f32_to_f16(const float* x, half* y, F32ToF16Push pc) {
    unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pc.N) return;
    y[idx] = __float2half(x[idx]);
}

// ---- dequant_q4k_to_f16 (Effort 26 cycle 9: full-weight Q4_K -> fp16) ---------
// Dequant a Q4_K weight W[M,K] (row-major, 256-elem superblocks = 36 u32/row-blk)
// to a dense fp16 buffer Wf16[M,K] (row-major), so the prefill GEMM can run on
// cuBLAS fp16 tensor cores. Same per-element unpack as gemm_q4k_tc's Ws stage
// (d*sc*nib - dmin*mn, then __float2half) → the cuBLAS path's fp16 W bits match
// the hand kernel's staged W bits exactly; only the multiply backend changes.
// One thread per (row,col) element. a_offset is in BYTES (matches GemmPush).
struct DequantQ4KPush { unsigned M, K, a_offset; };
extern "C" __global__ void dequant_q4k_to_f16(const unsigned* a_u32, half* Wf16, DequantQ4KPush pc) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)pc.M * pc.K;
    if (i >= total) return;
    unsigned row = (unsigned)(i / pc.K), k = (unsigned)(i % pc.K);
    unsigned a0 = pc.a_offset >> 2;
    unsigned bpr = pc.K >> 8;          // superblocks per row
    unsigned sb = k >> 8, within = k & 255u, sb8 = within >> 5, l = within & 31u;
    unsigned blk = a0 + row * bpr * 36u + sb * 36u;
    unsigned dd = a_u32[blk];
    float d = zinc_half_to_float((unsigned short)(dd & 0xFFFFu));
    float dmin = zinc_half_to_float((unsigned short)(dd >> 16));
    const unsigned char* scales = (const unsigned char*)(a_u32 + blk + 1u);
    const unsigned char* qs = (const unsigned char*)(a_u32 + blk + 4u);
    unsigned char sc, mn; zinc_q4k_scale_min((int)sb8, scales, &sc, &mn);
    unsigned char qb = qs[(sb8 >> 1) * 32u + l];
    unsigned nib = (sb8 & 1u) == 0u ? (qb & 0xFu) : (unsigned)(qb >> 4);
    Wf16[i] = __float2half(d * (float)sc * (float)nib - dmin * (float)mn);
}

// ---- dequant_q6k_to_f16 (Effort 26 cycle 10: full-weight Q6_K -> fp16) --------
// Q6_K analog of dequant_q4k_to_f16: dequant a Q6_K weight W[M,K] (row-major,
// 256-elem superblocks = 210 BYTES each) to a dense fp16 buffer Wf16[M,K] so the
// prefill GEMM can run on cuBLAS fp16 tensor cores (the gemma-31b ffn_down is
// Q6_K — ~1/7 of the dense GEMM that still ran on the hand TC kernel). Per-element
// unpack identical to gemm_q6k_tc_f16a / gemm_q6k_tiled_v2 (q = 6-bit, val =
// d*sc*(q-32)), then __float2half → the cuBLAS path's fp16 W bits match the TC
// kernel's staged W bits exactly. Q6_K is BYTE-addressed → `const unsigned char*
// a`, a_offset is BYTES. One thread per (row,col) element.
struct DequantQ6KPush { unsigned M, K, a_offset; };
extern "C" __global__ void dequant_q6k_to_f16(const unsigned char* a, half* Wf16, DequantQ6KPush pc) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)pc.M * pc.K;
    if (i >= total) return;
    unsigned row = (unsigned)(i / pc.K), e = (unsigned)(i % pc.K);
    unsigned bpr = pc.K >> 8;           // Q6_K superblocks per row
    unsigned within = e & 255u, sb = e >> 8;
    const unsigned char* blk = a + pc.a_offset + (size_t)row * bpr * 210u + (size_t)sb * 210u;
    float d = zinc_half_to_float((unsigned short)((unsigned)blk[208] | ((unsigned)blk[209] << 8)));
    unsigned half_ = within >> 7, wh = within & 127u, ll = wh & 31u, group = wh >> 5;
    const unsigned char* ql = blk + (size_t)half_ * 64u;
    const unsigned char* qh = blk + 128u + (size_t)half_ * 32u;
    const signed char* sc = (const signed char*)(blk + 192u + (size_t)half_ * 8u);
    unsigned is = ll >> 4, qhb = qh[ll], q, sci;
    if (group == 0u) { q = (ql[ll] & 0xFu) | (((qhb >> 0) & 3u) << 4); sci = is + 0u; }
    else if (group == 1u) { q = (ql[ll + 32u] & 0xFu) | (((qhb >> 2) & 3u) << 4); sci = is + 2u; }
    else if (group == 2u) { q = (ql[ll] >> 4) | (((qhb >> 4) & 3u) << 4); sci = is + 4u; }
    else { q = (ql[ll + 32u] >> 4) | (((qhb >> 6) & 3u) << 4); sci = is + 6u; }
    Wf16[i] = __float2half(d * (float)sc[sci] * ((float)q - 32.0f));
}

// ---- dequant_q8_0_to_f16 (Effort 29 cycle 5: full-weight Q8_0 -> fp16) --------
// Q8_0 analog of dequant_q4k/q6k_to_f16: dequant a Q8_0 weight W[M,K] (row-major,
// 32-elem blocks = 34 BYTES each: f16 d + 32 int8) to a dense fp16 buffer
// Wf16[M,K] so prefill GEMMs can run on cuBLAS fp16 tensor cores. The qwen36
// MoE's shared-expert gate/up/down are Q8_0 → gemmDispatchPrefill's cuBLAS path
// only fired for Q4_K/Q6_K, so they fell back to per-token matvec (~T launches
// each). Per-element unpack identical to dmmv_q8_0_fast (val = d*(float)qs[e]),
// then __float2half. One thread per (row,col) element. a_offset is BYTES.
struct DequantQ8_0Push { unsigned M, K, a_offset; };
extern "C" __global__ void dequant_q8_0_to_f16(const unsigned char* a, half* Wf16, DequantQ8_0Push pc) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)pc.M * pc.K;
    if (i >= total) return;
    unsigned row = (unsigned)(i / pc.K), k = (unsigned)(i % pc.K);
    unsigned bpr = pc.K >> 5;            // Q8_0 blocks per row
    unsigned bi = k >> 5, within = k & 31u;
    const unsigned char* blk = a + pc.a_offset + (size_t)row * bpr * 34u + (size_t)bi * 34u;
    float d = zinc_half_to_float((unsigned short)((unsigned)blk[0] | ((unsigned)blk[1] << 8)));
    const signed char* qs = (const signed char*)(blk + 2);
    Wf16[i] = __float2half(d * (float)qs[within]);
}

// ---- dequant_q5k_to_f16 (Effort 29 cycle 16: full-weight Q5_K -> fp16) --------
// Q5_K analog of dequant_q4k/q6k/q8_0_to_f16: dequant a Q5_K weight W[M,K]
// (row-major, 256-elem superblocks = 176 BYTES each) to a dense fp16 buffer
// Wf16[M,K] so prefill/serving GEMMs run on cuBLAS fp16 tensor cores. The
// dense-path qwen models store attn_qkv (qwen35-9b) and ssm_out (qwen35-9b /
// qwen36-27b) as Q5_K → gemmDispatchPrefill's cuBLAS path only fired for
// Q4_K/Q6_K/Q8_0, so those large dense GEMMs fell back to per-token matvec
// (~T launches each = a launch storm, same shape as the cycle-5 Q8_0 shared
// expert). Per-element unpack identical to dmmv_q5k (5-bit q = nibble +
// (qh_bit<<4); value = d*sc*q5 - dmin*mn, same get_scale_min_k4/zinc_q4k_scale_min
// as Q4_K), then __float2half → the cuBLAS path's fp16 W bits match the matvec's
// effective W exactly. Q5_K is BYTE-addressed → `const unsigned char* a`,
// a_offset is BYTES. One thread per (row,col) element.
struct DequantQ5KPush { unsigned M, K, a_offset; };
extern "C" __global__ void dequant_q5k_to_f16(const unsigned char* a, half* Wf16, DequantQ5KPush pc) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)pc.M * pc.K;
    if (i >= total) return;
    unsigned row = (unsigned)(i / pc.K), k = (unsigned)(i % pc.K);
    unsigned bpr = pc.K >> 8;            // Q5_K superblocks per row
    unsigned within = k & 255u, b = k >> 8;
    const unsigned char* blk = a + pc.a_offset + (size_t)row * bpr * 176u + (size_t)b * 176u;
    float d = zinc_half_to_float((unsigned short)((unsigned)blk[0] | ((unsigned)blk[1] << 8)));
    float dmin = zinc_half_to_float((unsigned short)((unsigned)blk[2] | ((unsigned)blk[3] << 8)));
    const unsigned char* scales = blk + 4;     // 12 bytes
    const unsigned char* qh = blk + 16;        // 32 bytes
    const unsigned char* qs = blk + 48;        // 128 bytes
    unsigned chunk = within >> 6;              // 0..3
    unsigned half_ = (within & 63u) >> 5;      // 0..1
    unsigned l = within & 31u;                 // 0..31
    unsigned char ql = qs[chunk * 32u + l];
    unsigned nib = (half_ == 0u) ? (ql & 0xFu) : (unsigned)(ql >> 4);
    unsigned bit = (qh[l] >> (2u * chunk + half_)) & 1u;
    unsigned q5 = nib + (bit ? 16u : 0u);
    unsigned char sc, mn;
    zinc_q4k_scale_min((int)(chunk * 2u + half_), scales, &sc, &mn);
    Wf16[i] = __float2half(d * (float)sc * (float)q5 - dmin * (float)mn);
}

// ---- rms_norm_f16 (Effort 24 cycle 21: emit the fp16 norm DIRECTLY for the TC path) ----
// Byte-for-byte f32_to_f16(rms_norm(x,w)): computes the SAME f32 normalized value
// w[i]*(x[i]*rinv) with the SAME reduction order as rms_norm, then __float2half-stores
// it into a half output. So the fp16-A tensor-core GEMMs (gemm_q4k/q6k_tc_f16a*) read
// the producer's act_f16 directly — the per-GEMM f32->f16 recast launch AND the f32
// b.norm round-trip are dropped on the TC path. One block per token (grid.x = T).
extern "C" __global__ void rms_norm_f16(const float* x, const float* w, half* y, RmsPush pc) {
    unsigned token = blockIdx.x;
    const float* xt = x + (size_t)token * pc.N;
    half* yt = y + (size_t)token * pc.N;

    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x) {
        float v = xt[i];
        ss += v * v;
    }
    ss = zinc_block_reduce_sum(ss);

    __shared__ float rms_inv_sh;
    if (threadIdx.x == 0) rms_inv_sh = rsqrtf(ss / (float)pc.N + pc.eps);
    __syncthreads();
    float rinv = rms_inv_sh;

    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x) {
        yt[i] = __float2half(w[i] * (xt[i] * rinv));
    }
}

// ---- geglu_f16 (Effort 24 cycle 21: emit the fp16 GeGLU DIRECTLY for the TC down GEMM) ----
// Byte-for-byte f32_to_f16(geglu(gate,up)): same gelu(gate)*up f32 value, __float2half-stored,
// so the ffn_down TC GEMM reads act_f16 with no separate recast launch.
extern "C" __global__ void geglu_f16(const float* gate, const float* up, half* y, SwigluPush pc) {
    unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pc.N) return;
    const float k = 0.7978845608028654f; // sqrt(2/pi)
    float g = gate[idx];
    float gelu = 0.5f * g * (1.0f + tanhf(k * (g + 0.044715f * g * g * g)));
    y[idx] = __float2half(gelu * up[idx]);
}

#ifndef ZINC_ROCM
// ---- gemm_q4k_tc_f16a — tensor-core Q4_K GEMM with a PRE-CONVERTED fp16 A -----
// Identical to gemm_q4k_tc in every respect (same Q4_K dequant, same wmma 16x16x16
// fragment schedule, same Cs store / guarded copy) EXCEPT the activation A arrives
// already in fp16 (from f32_to_f16) and is staged into shared with no per-load
// __float2half. The staged half bits match gemm_q4k_tc's (which casts the same f32
// with __float2half), so Y is byte-for-byte identical to gemm_q4k_tc — only the
// global activation read traffic is halved (and read once, not once per M-block).
extern "C" __global__ void gemm_q4k_tc_f16a(const unsigned* a_u32, const half* A, float* Y, GemmPush pc) {
    const unsigned BM=64u, BT=64u, BK=32u;
    __shared__ half Ws[BM*BK];   // m-major: Ws[r*BK + k]  (matrix_a row-major M×K)
    __shared__ half As[BK*BT];   // k-major: As[k*BT + t]  (matrix_b row-major K×N)
    __shared__ float Cs[BT*BM];  // token-major out tile: Cs[t*BM + m]
    unsigned m0 = blockIdx.x*BM, t0 = blockIdx.y*BT;
    unsigned bpr = pc.K >> 8;          // Q4_K superblocks per row (256 elems = 36 u32)
    unsigned nchunk = pc.K >> 5;       // K/32 sub-blocks
    unsigned tid = threadIdx.x;
    unsigned a0 = (pc.a_offset >> 2);
    const half* Abase = A + (pc.x_offset >> 1);   // x_offset in bytes → half elems
    unsigned warp = tid >> 5;          // 0..7
    unsigned fm = warp >> 2;           // 0..1  (M-block pair base: fm, fm+2)
    unsigned ft = warp & 3u;           // 0..3  (T-block)

    wmma::fragment<wmma::accumulator,16,16,16,float> c0, c1;
    wmma::fill_fragment(c0, 0.0f);
    wmma::fill_fragment(c1, 0.0f);

    for (unsigned c = 0; c < nchunk; c++) {
        unsigned sbk = c >> 3, sb8 = c & 7u;
        // dequant W sub-block (64 rows x 32 elems) into Ws (m-major) — identical
        // Q4_K unpack to gemm_q4k_tc, then cast to half.
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            unsigned idx = tid + (unsigned)u * 256u;   // 0..2047
            unsigned r = idx >> 5, l = idx & 31u;      // row 0..63, elem 0..31
            unsigned row = m0 + r;
            float wv = 0.0f;
            if (row < pc.M) {
                unsigned blk = a0 + row * bpr * 36u + sbk * 36u;
                unsigned dd = a_u32[blk];
                float d = zinc_half_to_float((unsigned short)(dd & 0xFFFFu));
                float dmin = zinc_half_to_float((unsigned short)(dd >> 16));
                const unsigned char* scales = (const unsigned char*)(a_u32 + blk + 1u);
                const unsigned char* qs = (const unsigned char*)(a_u32 + blk + 4u);
                unsigned char sc, mn; zinc_q4k_scale_min((int)sb8, scales, &sc, &mn);
                unsigned char qb = qs[(sb8 >> 1) * 32u + l];
                unsigned nib = (sb8 & 1u) == 0u ? (qb & 0xFu) : (unsigned)(qb >> 4);
                wv = d * (float)sc * (float)nib - dmin * (float)mn;
            }
            Ws[r * BK + l] = __float2half(wv);
        }
        // stage A sub-block (64 tokens x 32 elems) into As (k-major) — A is
        // already fp16, so no per-load __float2half (the only change vs gemm_q4k_tc).
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            unsigned idx = tid + (unsigned)u * 256u;
            unsigned t = idx >> 5, l = idx & 31u;
            unsigned tok = t0 + t;
            As[l * BT + t] = (tok < pc.T) ? Abase[(size_t)tok * pc.K + c * 32u + l] : __float2half(0.0f);
        }
        __syncthreads();
        // two wmma k-steps over the 32-wide sub-block.
        #pragma unroll
        for (unsigned ks = 0; ks < 2; ks++) {
            wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a0f, a1f;
            wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> bf;
            wmma::load_matrix_sync(a0f, &Ws[(fm * 16u) * BK + ks * 16u], BK);
            wmma::load_matrix_sync(a1f, &Ws[((fm + 2u) * 16u) * BK + ks * 16u], BK);
            wmma::load_matrix_sync(bf, &As[(ks * 16u) * BT + ft * 16u], BT);
            wmma::mma_sync(c0, a0f, bf, c0);
            wmma::mma_sync(c1, a1f, bf, c1);
        }
        __syncthreads();
    }
    // store both fragments (out[m][t]) col-major into the token-major Cs tile.
    wmma::store_matrix_sync(&Cs[(ft * 16u) * BM + fm * 16u], c0, BM, wmma::mem_col_major);
    wmma::store_matrix_sync(&Cs[(ft * 16u) * BM + (fm + 2u) * 16u], c1, BM, wmma::mem_col_major);
    __syncthreads();
    // guarded copy Cs -> Y[T,M] (16 elems/thread over the 64x64 tile).
    #pragma unroll
    for (int u = 0; u < 16; u++) {
        unsigned idx = tid + (unsigned)u * 256u;   // 0..4095
        unsigned t = idx >> 6, m = idx & 63u;      // token 0..63, row 0..63
        unsigned tok = t0 + t, row = m0 + m;
        if (row < pc.M && tok < pc.T) {
            unsigned yi = (pc.y_offset >> 2) + (size_t)tok * pc.M + row;
            if (pc.acc_mode != 0u) Y[yi] += Cs[t * BM + m]; else Y[yi] = Cs[t * BM + m];
        }
    }
}

// ---- gemm_q6k_tc_f16a — tensor-core Q6_K GEMM with a PRE-CONVERTED fp16 A -------
// Effort 24 cycle 13: the dense gemma-31b carries Q6_K weights (notably ffn_down) as
// well as Q4_K. Cycles 11/12 wired the fp16 tensor cores only for Q4_K (gemmDispatch
// idx 0), so the Q6_K GEMMs still fell back to the f32 register-tiled gemm_q6k_tiled_v2
// even with ZINC_BATCHED_TC on. This kernel extends the proven f16-A TC pattern to
// Q6_K: it is gemm_q4k_tc_f16a in every respect (same wmma 16x16x16 schedule, m-major
// Ws[r*BK+l] half weight tile, k-major fp16 As tile, fp32 accumulate, token-major Cs
// store + guarded copy) EXCEPT the weight sub-block is dequant'd with the Q6_K unpack
// from gemm_q6k_tiled_v2 (210 B/256 elems; q = (ql_nibble | (qh_bits<<4)) 6-bit;
// value = d*sc*(q-32)). Q6_K is BYTE-addressed → `const unsigned char* a`, pc.a_offset
// is BYTES (0 on the batched per-tensor buffer). A arrives fp16 (f32_to_f16, read once).
// NOT bit-identical to the f32 Q6_K path (fp16 rounding) → token-correctness gate, like
// the Q4_K TC kernels; opt-in behind ZINC_BATCHED_TC (toggle off → unchanged f32 path).
extern "C" __global__ void gemm_q6k_tc_f16a(const unsigned char* a, const half* A, float* Y, GemmPush pc) {
    const unsigned BM=64u, BT=64u, BK=32u;
    __shared__ half Ws[BM*BK];   // m-major: Ws[r*BK + k]  (matrix_a row-major M×K)
    __shared__ half As[BK*BT];   // k-major: As[k*BT + t]  (matrix_b row-major K×N)
    __shared__ float Cs[BT*BM];  // token-major out tile: Cs[t*BM + m]
    unsigned m0 = blockIdx.x*BM, t0 = blockIdx.y*BT;
    unsigned bpr = pc.K >> 8;          // Q6_K superblocks per row (256 elems = 210 bytes)
    unsigned nchunk = pc.K >> 5;       // K/32 sub-blocks
    unsigned tid = threadIdx.x;
    const half* Abase = A + (pc.x_offset >> 1);   // x_offset in bytes → half elems
    unsigned warp = tid >> 5;          // 0..7
    unsigned fm = warp >> 2;           // 0..1  (M-block pair base: fm, fm+2)
    unsigned ft = warp & 3u;           // 0..3  (T-block)

    wmma::fragment<wmma::accumulator,16,16,16,float> c0, c1;
    wmma::fill_fragment(c0, 0.0f);
    wmma::fill_fragment(c1, 0.0f);

    for (unsigned c = 0; c < nchunk; c++) {
        // dequant W sub-block (64 rows x 32 elems) into Ws (m-major) — Q6_K unpack
        // identical to gemm_q6k_tiled_v2, then cast to half.
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            unsigned idx = tid + (unsigned)u * 256u;   // 0..2047
            unsigned r = idx >> 5, l = idx & 31u;      // row 0..63, elem 0..31
            unsigned row = m0 + r;
            float wv = 0.0f;
            if (row < pc.M) {
                unsigned e = c*32u + l, within = e & 255u, sb = e >> 8;
                const unsigned char* blk = a + pc.a_offset + (size_t)row*bpr*210u + (size_t)sb*210u;
                float d = zinc_half_to_float((unsigned short)((unsigned)blk[208] | ((unsigned)blk[209]<<8)));
                unsigned half_ = within>>7, wh = within&127u, ll = wh&31u, group = wh>>5;
                const unsigned char* ql = blk + (size_t)half_*64u;
                const unsigned char* qh = blk + 128u + (size_t)half_*32u;
                const signed char* sc = (const signed char*)(blk + 192u + (size_t)half_*8u);
                unsigned is = ll>>4, qhb = qh[ll], q, sci;
                if (group==0u) { q=(ql[ll]&0xFu)|(((qhb>>0)&3u)<<4); sci=is+0u; }
                else if (group==1u) { q=(ql[ll+32u]&0xFu)|(((qhb>>2)&3u)<<4); sci=is+2u; }
                else if (group==2u) { q=(ql[ll]>>4)|(((qhb>>4)&3u)<<4); sci=is+4u; }
                else { q=(ql[ll+32u]>>4)|(((qhb>>6)&3u)<<4); sci=is+6u; }
                wv = d*(float)sc[sci]*((float)q-32.0f);
            }
            Ws[r * BK + l] = __float2half(wv);
        }
        // stage A sub-block (64 tokens x 32 elems) into As (k-major) — A already fp16.
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            unsigned idx = tid + (unsigned)u * 256u;
            unsigned t = idx >> 5, l = idx & 31u;
            unsigned tok = t0 + t;
            As[l * BT + t] = (tok < pc.T) ? Abase[(size_t)tok * pc.K + c * 32u + l] : __float2half(0.0f);
        }
        __syncthreads();
        // two wmma k-steps over the 32-wide sub-block.
        #pragma unroll
        for (unsigned ks = 0; ks < 2; ks++) {
            wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a0f, a1f;
            wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> bf;
            wmma::load_matrix_sync(a0f, &Ws[(fm * 16u) * BK + ks * 16u], BK);
            wmma::load_matrix_sync(a1f, &Ws[((fm + 2u) * 16u) * BK + ks * 16u], BK);
            wmma::load_matrix_sync(bf, &As[(ks * 16u) * BT + ft * 16u], BT);
            wmma::mma_sync(c0, a0f, bf, c0);
            wmma::mma_sync(c1, a1f, bf, c1);
        }
        __syncthreads();
    }
    // store both fragments (out[m][t]) col-major into the token-major Cs tile.
    wmma::store_matrix_sync(&Cs[(ft * 16u) * BM + fm * 16u], c0, BM, wmma::mem_col_major);
    wmma::store_matrix_sync(&Cs[(ft * 16u) * BM + (fm + 2u) * 16u], c1, BM, wmma::mem_col_major);
    __syncthreads();
    // guarded copy Cs -> Y[T,M] (16 elems/thread over the 64x64 tile).
    #pragma unroll
    for (int u = 0; u < 16; u++) {
        unsigned idx = tid + (unsigned)u * 256u;   // 0..4095
        unsigned t = idx >> 6, m = idx & 63u;      // token 0..63, row 0..63
        unsigned tok = t0 + t, row = m0 + m;
        if (row < pc.M && tok < pc.T) {
            unsigned yi = (pc.y_offset >> 2) + (size_t)tok * pc.M + row;
            if (pc.acc_mode != 0u) Y[yi] += Cs[t * BM + m]; else Y[yi] = Cs[t * BM + m];
        }
    }
}

// ---- gemm_q6k_tc_f16a_lowsmem — 8 KB-shared TC Q6_K GEMM (cycle 16) ------------
// gemm_q6k_tc_f16a in every respect (same Q6_K dequant from gemm_q6k_tiled_v2, same
// wmma 16x16x16 fp16 schedule, same fp32 accumulate, pre-converted fp16 A read once)
// EXCEPT it uses only 8 KB of static shared instead of 24 KB — the SAME two-phase-Cs
// occupancy trick cycle 15 applied to the Q4_K TC kernel (gemm_q4k_tc_f16a_lowsmem),
// here extended to the dense gemma-31b ffn_down Q6_K GEMM (idx 2). The 24 KB m64 Q6_K
// kernel's shared is dominated by the 16 KB float Cs output stage (BM*BT*4) → caps
// occupancy at 2 blocks/SM. Here the Cs stage REUSES the (now-dead) Ws+As shared region
// after the K-loop, and the 64x64 output is written to Y in TWO PHASES of 8 fragments
// (c0 = M-tile rows 0..31, c1 = rows 32..63), each phase needing only an 8 KB
// float[BT*32] tile → total static shared = max(Ws+As = 8 KB during K-loop, Cs = 8 KB
// after) = 8 KB → ~3x the m64 occupancy (thread-limited to 8 blocks/SM at 256 thr). The
// wmma math + Q6_K unpack are IDENTICAL to gemm_q6k_tc_f16a → output is byte-for-byte the
// same (each Y element written exactly once across the two phases; the phase split only
// reorders writes, not values; the syncs fence the smem reuse). Q6_K is BYTE-addressed →
// `const unsigned char* a`, pc.a_offset is BYTES. OPT-IN via ZINC_BATCHED_TC_Q6_LOWSMEM —
// perf-neutral (Q6_K is ~1/7 of the dense GEMM, below the boost floor); the proven 24 KB
// m64 kernel (gemm_q6k_tc_f16a) stays the default Q6_K TC path.
extern "C" __global__ void gemm_q6k_tc_f16a_lowsmem(const unsigned char* a, const half* A, float* Y, GemmPush pc) {
    const unsigned BM=64u, BT=64u, BK=32u;
    // 8 KB shared, aliased: half Ws[BM*BK] (4 KB) + half As[BK*BT] (4 KB) during the
    // K-loop, then float Cs[BT*32] (8 KB) reusing the SAME memory for the output.
    __shared__ float smem[BT*32u];               // 2048 floats = 8192 B
    half* Ws = (half*)smem;                       // bytes [0,4096)   m-major Ws[r*BK + k]
    half* As = ((half*)smem) + (BM*BK);           // bytes [4096,8192) k-major As[k*BT + t]
    unsigned m0 = blockIdx.x*BM, t0 = blockIdx.y*BT;
    unsigned bpr = pc.K >> 8;          // Q6_K superblocks per row (256 elems = 210 bytes)
    unsigned nchunk = pc.K >> 5;       // K/32 sub-blocks
    unsigned tid = threadIdx.x;
    const half* Abase = A + (pc.x_offset >> 1);   // x_offset in bytes → half elems
    unsigned warp = tid >> 5;          // 0..7
    unsigned fm = warp >> 2;           // 0..1  (M-block pair base: fm, fm+2)
    unsigned ft = warp & 3u;           // 0..3  (T-block)

    wmma::fragment<wmma::accumulator,16,16,16,float> c0, c1;
    wmma::fill_fragment(c0, 0.0f);
    wmma::fill_fragment(c1, 0.0f);

    for (unsigned c = 0; c < nchunk; c++) {
        // dequant W sub-block (64 rows x 32 elems) into Ws (m-major) — Q6_K unpack
        // identical to gemm_q6k_tc_f16a / gemm_q6k_tiled_v2, then cast to half.
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            unsigned idx = tid + (unsigned)u * 256u;   // 0..2047
            unsigned r = idx >> 5, l = idx & 31u;      // row 0..63, elem 0..31
            unsigned row = m0 + r;
            float wv = 0.0f;
            if (row < pc.M) {
                unsigned e = c*32u + l, within = e & 255u, sb = e >> 8;
                const unsigned char* blk = a + pc.a_offset + (size_t)row*bpr*210u + (size_t)sb*210u;
                float d = zinc_half_to_float((unsigned short)((unsigned)blk[208] | ((unsigned)blk[209]<<8)));
                unsigned half_ = within>>7, wh = within&127u, ll = wh&31u, group = wh>>5;
                const unsigned char* ql = blk + (size_t)half_*64u;
                const unsigned char* qh = blk + 128u + (size_t)half_*32u;
                const signed char* sc = (const signed char*)(blk + 192u + (size_t)half_*8u);
                unsigned is = ll>>4, qhb = qh[ll], q, sci;
                if (group==0u) { q=(ql[ll]&0xFu)|(((qhb>>0)&3u)<<4); sci=is+0u; }
                else if (group==1u) { q=(ql[ll+32u]&0xFu)|(((qhb>>2)&3u)<<4); sci=is+2u; }
                else if (group==2u) { q=(ql[ll]>>4)|(((qhb>>4)&3u)<<4); sci=is+4u; }
                else { q=(ql[ll+32u]>>4)|(((qhb>>6)&3u)<<4); sci=is+6u; }
                wv = d*(float)sc[sci]*((float)q-32.0f);
            }
            Ws[r * BK + l] = __float2half(wv);
        }
        // stage A sub-block (64 tokens x 32 elems) into As (k-major) — A already fp16.
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            unsigned idx = tid + (unsigned)u * 256u;
            unsigned t = idx >> 5, l = idx & 31u;
            unsigned tok = t0 + t;
            As[l * BT + t] = (tok < pc.T) ? Abase[(size_t)tok * pc.K + c * 32u + l] : __float2half(0.0f);
        }
        __syncthreads();
        #pragma unroll
        for (unsigned ks = 0; ks < 2; ks++) {
            wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a0f, a1f;
            wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> bf;
            wmma::load_matrix_sync(a0f, &Ws[(fm * 16u) * BK + ks * 16u], BK);
            wmma::load_matrix_sync(a1f, &Ws[((fm + 2u) * 16u) * BK + ks * 16u], BK);
            wmma::load_matrix_sync(bf, &As[(ks * 16u) * BT + ft * 16u], BT);
            wmma::mma_sync(c0, a0f, bf, c0);
            wmma::mma_sync(c1, a1f, bf, c1);
        }
        __syncthreads();   // also fences Ws/As reads before the output phases reuse smem
    }
    // Output in two phases reusing the 8 KB tile as float Cs[BT*32] (token-major, m in
    // [0,32) within each half). Phase 1 = c0 (rows 0..31), phase 2 = c1 (rows 32..63).
    // Each Y element written exactly once → byte-identical to gemm_q6k_tc_f16a.
    float* Cs = smem;   // [BT*32] = 2048 floats, m-half token-major: Cs[t*32 + m]
    // ---- phase 1: c0 (fm*16 ∈ {0,16} → rows 0..31) ----
    wmma::store_matrix_sync(&Cs[(ft * 16u) * 32u + fm * 16u], c0, 32u, wmma::mem_col_major);
    __syncthreads();
    #pragma unroll
    for (int u = 0; u < 8; u++) {
        unsigned idx = tid + (unsigned)u * 256u;   // 0..2047
        unsigned t = idx >> 5, m = idx & 31u;      // token 0..63, half-row 0..31
        unsigned tok = t0 + t, row = m0 + m;
        if (row < pc.M && tok < pc.T) {
            unsigned yi = (pc.y_offset >> 2) + (size_t)tok * pc.M + row;
            if (pc.acc_mode != 0u) Y[yi] += Cs[t * 32u + m]; else Y[yi] = Cs[t * 32u + m];
        }
    }
    __syncthreads();
    // ---- phase 2: c1 ((fm+2)*16 ∈ {32,48} → rows 32..63) ----
    wmma::store_matrix_sync(&Cs[(ft * 16u) * 32u + fm * 16u], c1, 32u, wmma::mem_col_major);
    __syncthreads();
    #pragma unroll
    for (int u = 0; u < 8; u++) {
        unsigned idx = tid + (unsigned)u * 256u;
        unsigned t = idx >> 5, m = idx & 31u;
        unsigned tok = t0 + t, row = m0 + 32u + m;
        if (row < pc.M && tok < pc.T) {
            unsigned yi = (pc.y_offset >> 2) + (size_t)tok * pc.M + row;
            if (pc.acc_mode != 0u) Y[yi] += Cs[t * 32u + m]; else Y[yi] = Cs[t * 32u + m];
        }
    }
}

// ---- gemm_q4k_tc_f16a_m128 — wider 128x64 M-tile TC Q4_K GEMM (cycle 14) -------
// gemm_q4k_tc_f16a in every respect (same Q4_K dequant, same wmma 16x16x16 fp16
// schedule, fp32 accumulate, token-major Cs store + guarded copy, pre-converted
// fp16 A read once) EXCEPT the output M-tile is 128 rows instead of 64, so a block
// covers twice as many output rows per pass. Why: cycle 12 found the f32/fp16 A
// activation re-read is the DOMINANT traffic of this memory-bound GEMM — A is read
// once per output M-block (grid.x = M/BM). Doubling BM to 128 HALVES grid.x → halves
// the dominant A traffic (weight bytes & dequant compute are unchanged: every row is
// still dequant'd grid.y = T/64 times). 256 threads = 8 warps; each warp owns ONE
// 16-token T-block (ft = warp&3) and FOUR 16-row M-blocks (fmbase = warp>>2 selects
// the even {0,2,4,6} or odd {1,3,5,7} M-blocks) → 8 warps x 4 frags = 32 = all
// 8x4 (m,t) 16x16 blocks of the 128x64 tile, covered once. Static shared = 8K Ws +
// 4K As + 32K Cs = 44 KB (< 48 KB). Output byte-for-byte gemm_q4k_tc_f16a's (same
// per-output dequant + wmma math, only the tiling/grid differ — verified identical
// GEN_IDS on a varied prompt). fp16 → token-correct gate, like the other TC kernels.
// NEGATIVE RESULT: the 44 KB static shared caps occupancy at 1 block/SM (vs m64's
// 24 KB → 2 blocks/SM), so the lost latency-hiding outweighs the halved A read on
// this memory-bound GEMM — measured -11.8% on gemma-31b (ABBA x2, 4090). So the TC
// path DEFAULTS to the 64x64 gemm_q4k_tc_f16a; this kernel is kept as a documented
// experiment, opt-in via ZINC_BATCHED_TC_M128.
extern "C" __global__ void gemm_q4k_tc_f16a_m128(const unsigned* a_u32, const half* A, float* Y, GemmPush pc) {
    const unsigned BM=128u, BT=64u, BK=32u;
    __shared__ half Ws[BM*BK];   // m-major: Ws[r*BK + k]  (128 rows x 32)
    __shared__ half As[BK*BT];   // k-major: As[k*BT + t]  (32 x 64 tokens)
    __shared__ float Cs[BT*BM];  // token-major out tile: Cs[t*BM + m]  (64 x 128)
    unsigned m0 = blockIdx.x*BM, t0 = blockIdx.y*BT;
    unsigned bpr = pc.K >> 8;          // Q4_K superblocks per row (256 elems = 36 u32)
    unsigned nchunk = pc.K >> 5;       // K/32 sub-blocks
    unsigned tid = threadIdx.x;
    unsigned a0 = (pc.a_offset >> 2);
    const half* Abase = A + (pc.x_offset >> 1);   // x_offset in bytes → half elems
    unsigned warp = tid >> 5;          // 0..7
    unsigned fmbase = warp >> 2;       // 0 → M-blocks {0,2,4,6}, 1 → {1,3,5,7}
    unsigned ft = warp & 3u;           // 0..3  (T-block)

    wmma::fragment<wmma::accumulator,16,16,16,float> c0, c1, c2, c3;
    wmma::fill_fragment(c0, 0.0f);
    wmma::fill_fragment(c1, 0.0f);
    wmma::fill_fragment(c2, 0.0f);
    wmma::fill_fragment(c3, 0.0f);

    for (unsigned c = 0; c < nchunk; c++) {
        unsigned sbk = c >> 3, sb8 = c & 7u;
        // dequant W sub-block (128 rows x 32 elems) into Ws (m-major) — identical
        // Q4_K unpack to gemm_q4k_tc_f16a, 16 elems/thread for the 128-row tile.
        #pragma unroll
        for (int u = 0; u < 16; u++) {
            unsigned idx = tid + (unsigned)u * 256u;   // 0..4095
            unsigned r = idx >> 5, l = idx & 31u;      // row 0..127, elem 0..31
            unsigned row = m0 + r;
            float wv = 0.0f;
            if (row < pc.M) {
                unsigned blk = a0 + row * bpr * 36u + sbk * 36u;
                unsigned dd = a_u32[blk];
                float d = zinc_half_to_float((unsigned short)(dd & 0xFFFFu));
                float dmin = zinc_half_to_float((unsigned short)(dd >> 16));
                const unsigned char* scales = (const unsigned char*)(a_u32 + blk + 1u);
                const unsigned char* qs = (const unsigned char*)(a_u32 + blk + 4u);
                unsigned char sc, mn; zinc_q4k_scale_min((int)sb8, scales, &sc, &mn);
                unsigned char qb = qs[(sb8 >> 1) * 32u + l];
                unsigned nib = (sb8 & 1u) == 0u ? (qb & 0xFu) : (unsigned)(qb >> 4);
                wv = d * (float)sc * (float)nib - dmin * (float)mn;
            }
            Ws[r * BK + l] = __float2half(wv);
        }
        // stage A sub-block (64 tokens x 32 elems) into As (k-major) — A already fp16.
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            unsigned idx = tid + (unsigned)u * 256u;
            unsigned t = idx >> 5, l = idx & 31u;
            unsigned tok = t0 + t;
            As[l * BT + t] = (tok < pc.T) ? Abase[(size_t)tok * pc.K + c * 32u + l] : __float2half(0.0f);
        }
        __syncthreads();
        // two wmma k-steps over the 32-wide sub-block; 4 M-blocks per warp.
        #pragma unroll
        for (unsigned ks = 0; ks < 2; ks++) {
            wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a0f, a1f, a2f, a3f;
            wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> bf;
            wmma::load_matrix_sync(a0f, &Ws[((fmbase + 0u) * 16u) * BK + ks * 16u], BK);
            wmma::load_matrix_sync(a1f, &Ws[((fmbase + 2u) * 16u) * BK + ks * 16u], BK);
            wmma::load_matrix_sync(a2f, &Ws[((fmbase + 4u) * 16u) * BK + ks * 16u], BK);
            wmma::load_matrix_sync(a3f, &Ws[((fmbase + 6u) * 16u) * BK + ks * 16u], BK);
            wmma::load_matrix_sync(bf, &As[(ks * 16u) * BT + ft * 16u], BT);
            wmma::mma_sync(c0, a0f, bf, c0);
            wmma::mma_sync(c1, a1f, bf, c1);
            wmma::mma_sync(c2, a2f, bf, c2);
            wmma::mma_sync(c3, a3f, bf, c3);
        }
        __syncthreads();
    }
    // store the 4 fragments (out[m][t]) col-major into the token-major Cs tile.
    wmma::store_matrix_sync(&Cs[(ft * 16u) * BM + (fmbase + 0u) * 16u], c0, BM, wmma::mem_col_major);
    wmma::store_matrix_sync(&Cs[(ft * 16u) * BM + (fmbase + 2u) * 16u], c1, BM, wmma::mem_col_major);
    wmma::store_matrix_sync(&Cs[(ft * 16u) * BM + (fmbase + 4u) * 16u], c2, BM, wmma::mem_col_major);
    wmma::store_matrix_sync(&Cs[(ft * 16u) * BM + (fmbase + 6u) * 16u], c3, BM, wmma::mem_col_major);
    __syncthreads();
    // guarded copy Cs -> Y[T,M] (32 elems/thread over the 64x128 tile).
    #pragma unroll
    for (int u = 0; u < 32; u++) {
        unsigned idx = tid + (unsigned)u * 256u;   // 0..8191
        unsigned t = idx >> 7, m = idx & 127u;     // token 0..63, row 0..127
        unsigned tok = t0 + t, row = m0 + m;
        if (row < pc.M && tok < pc.T) {
            unsigned yi = (pc.y_offset >> 2) + (size_t)tok * pc.M + row;
            if (pc.acc_mode != 0u) Y[yi] += Cs[t * BM + m]; else Y[yi] = Cs[t * BM + m];
        }
    }
}

// ---- gemm_q4k_tc_f16a_lowsmem — 8 KB-shared TC Q4_K GEMM (cycle 15) ------------
// gemm_q4k_tc_f16a in every respect (same Q4_K dequant, same wmma 16x16x16 fp16
// schedule, same fp32 accumulate, pre-converted fp16 A read once) EXCEPT it uses
// only 8 KB of static shared instead of 24 KB. Why: cycle 14's m128 result proved
// this GEMM is OCCUPANCY/latency-bound (44 KB → 1 block/SM lost 11.8%). The proven
// m64 kernel's 24 KB is dominated by the 16 KB float Cs output stage (BM*BT*4) →
// 2 blocks/SM. Here the Cs stage REUSES the (now-dead) Ws+As shared region after
// the K-loop, and the 64x64 output is written to Y in TWO PHASES of 8 fragments
// (c0 = M-tile rows 0..31, c1 = rows 32..63), each phase needing only an 8 KB
// float[BT*32] tile. So total static shared = max(Ws+As = 8 KB during K-loop,
// Cs = 8 KB after) = 8 KB → up to ~6 blocks/SM (thread-limited to 8 at 256 thr),
// ~3x the m64 occupancy → more latency hiding on this memory-bound GEMM. The wmma
// math and the Q4_K unpack are IDENTICAL to gemm_q4k_tc_f16a → output is byte-for-
// byte the same (each Y element is written exactly once across the two phases; the
// phase split only reorders writes, not values). MEASURED +11.6% / +8.9% (two ABBA
// x2 runs, gemma-31b 250-tok, 4090) over the m64 kernel → now the DEFAULT Q4_K TC
// path; ZINC_BATCHED_TC_M64 is the A/B kill-switch back to the 24 KB m64 kernel.
extern "C" __global__ void gemm_q4k_tc_f16a_lowsmem(const unsigned* a_u32, const half* A, float* Y, GemmPush pc) {
    const unsigned BM=64u, BT=64u, BK=32u;
    // 8 KB shared, aliased: half Ws[BM*BK] (4 KB) + half As[BK*BT] (4 KB) during the
    // K-loop, then float Cs[BT*32] (8 KB) reusing the SAME memory for the output.
    __shared__ float smem[BT*32u];               // 2048 floats = 8192 B
    half* Ws = (half*)smem;                       // bytes [0,4096)   m-major Ws[r*BK + k]
    half* As = ((half*)smem) + (BM*BK);           // bytes [4096,8192) k-major As[k*BT + t]
    unsigned m0 = blockIdx.x*BM, t0 = blockIdx.y*BT;
    unsigned bpr = pc.K >> 8;          // Q4_K superblocks per row (256 elems = 36 u32)
    unsigned nchunk = pc.K >> 5;       // K/32 sub-blocks
    unsigned tid = threadIdx.x;
    unsigned a0 = (pc.a_offset >> 2);
    const half* Abase = A + (pc.x_offset >> 1);   // x_offset in bytes → half elems
    unsigned warp = tid >> 5;          // 0..7
    unsigned fm = warp >> 2;           // 0..1  (M-block pair base: fm, fm+2)
    unsigned ft = warp & 3u;           // 0..3  (T-block)

    wmma::fragment<wmma::accumulator,16,16,16,float> c0, c1;
    wmma::fill_fragment(c0, 0.0f);
    wmma::fill_fragment(c1, 0.0f);

    for (unsigned c = 0; c < nchunk; c++) {
        unsigned sbk = c >> 3, sb8 = c & 7u;
        // dequant W sub-block (64 rows x 32 elems) into Ws — identical Q4_K unpack.
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            unsigned idx = tid + (unsigned)u * 256u;   // 0..2047
            unsigned r = idx >> 5, l = idx & 31u;      // row 0..63, elem 0..31
            unsigned row = m0 + r;
            float wv = 0.0f;
            if (row < pc.M) {
                unsigned blk = a0 + row * bpr * 36u + sbk * 36u;
                unsigned dd = a_u32[blk];
                float d = zinc_half_to_float((unsigned short)(dd & 0xFFFFu));
                float dmin = zinc_half_to_float((unsigned short)(dd >> 16));
                const unsigned char* scales = (const unsigned char*)(a_u32 + blk + 1u);
                const unsigned char* qs = (const unsigned char*)(a_u32 + blk + 4u);
                unsigned char sc, mn; zinc_q4k_scale_min((int)sb8, scales, &sc, &mn);
                unsigned char qb = qs[(sb8 >> 1) * 32u + l];
                unsigned nib = (sb8 & 1u) == 0u ? (qb & 0xFu) : (unsigned)(qb >> 4);
                wv = d * (float)sc * (float)nib - dmin * (float)mn;
            }
            Ws[r * BK + l] = __float2half(wv);
        }
        // stage A sub-block (64 tokens x 32 elems) into As (k-major) — A already fp16.
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            unsigned idx = tid + (unsigned)u * 256u;
            unsigned t = idx >> 5, l = idx & 31u;
            unsigned tok = t0 + t;
            As[l * BT + t] = (tok < pc.T) ? Abase[(size_t)tok * pc.K + c * 32u + l] : __float2half(0.0f);
        }
        __syncthreads();
        #pragma unroll
        for (unsigned ks = 0; ks < 2; ks++) {
            wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a0f, a1f;
            wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> bf;
            wmma::load_matrix_sync(a0f, &Ws[(fm * 16u) * BK + ks * 16u], BK);
            wmma::load_matrix_sync(a1f, &Ws[((fm + 2u) * 16u) * BK + ks * 16u], BK);
            wmma::load_matrix_sync(bf, &As[(ks * 16u) * BT + ft * 16u], BT);
            wmma::mma_sync(c0, a0f, bf, c0);
            wmma::mma_sync(c1, a1f, bf, c1);
        }
        __syncthreads();   // also fences Ws/As reads before the output phases reuse smem
    }
    // Output in two phases reusing the 8 KB tile as float Cs[BT*32] (token-major,
    // m in [0,32) within each half). Phase 1 = c0 (M-tile rows 0..31), phase 2 = c1
    // (rows 32..63). Each Y element written exactly once → byte-identical to m64.
    float* Cs = smem;   // [BT*32] = 2048 floats, m-half token-major: Cs[t*32 + m]
    // ---- phase 1: c0 (fm*16 ∈ {0,16} → rows 0..31) ----
    wmma::store_matrix_sync(&Cs[(ft * 16u) * 32u + fm * 16u], c0, 32u, wmma::mem_col_major);
    __syncthreads();
    #pragma unroll
    for (int u = 0; u < 8; u++) {
        unsigned idx = tid + (unsigned)u * 256u;   // 0..2047
        unsigned t = idx >> 5, m = idx & 31u;      // token 0..63, half-row 0..31
        unsigned tok = t0 + t, row = m0 + m;
        if (row < pc.M && tok < pc.T) {
            unsigned yi = (pc.y_offset >> 2) + (size_t)tok * pc.M + row;
            if (pc.acc_mode != 0u) Y[yi] += Cs[t * 32u + m]; else Y[yi] = Cs[t * 32u + m];
        }
    }
    __syncthreads();
    // ---- phase 2: c1 ((fm+2)*16 ∈ {32,48} → rows 32..63) ----
    wmma::store_matrix_sync(&Cs[(ft * 16u) * 32u + fm * 16u], c1, 32u, wmma::mem_col_major);
    __syncthreads();
    #pragma unroll
    for (int u = 0; u < 8; u++) {
        unsigned idx = tid + (unsigned)u * 256u;
        unsigned t = idx >> 5, m = idx & 31u;
        unsigned tok = t0 + t, row = m0 + 32u + m;
        if (row < pc.M && tok < pc.T) {
            unsigned yi = (pc.y_offset >> 2) + (size_t)tok * pc.M + row;
            if (pc.acc_mode != 0u) Y[yi] += Cs[t * 32u + m]; else Y[yi] = Cs[t * 32u + m];
        }
    }
}

#endif // !ZINC_ROCM: NVIDIA WMMA/inline-PTX kernels before q4k low-memory GEMM

#if !defined(ZINC_INTEL) // rocWMMA/NVIDIA WMMA low-shared-memory GEMMs: not built for Intel
// ---- gemm_q4k_tc_lowsmem — 16KB-shared TC Q4_K GEMM (50% better occupancy) ---
// Aliases Ws[4KB half] + As[4KB half] within a 16KB float smem that doubles as
// Cs[BT*BM] output buffer after the K-loop completes. 3 blocks/SM vs 2 for the
// 24KB gemm_q4k_tc. Output uses stride BM=64 (same as gemm_q4k_tc — no column
// overflow issues that plagued the 8KB two-phase attempt).
extern "C" __global__ void gemm_q4k_tc_lowsmem(const unsigned* a_u32, const float* A, float* Y, GemmPush pc) {
    const unsigned BM=64u, BT=64u, BK=32u;
    // 16KB shared: Ws+As occupy first 8KB during K-loop; full 16KB reused as Cs for output
    __shared__ float smem[BT*BM];                    // 4096 floats = 16384 B
    half* Ws = (half*)smem;                           // bytes [0, 4096)
    half* As = ((half*)smem) + (BM*BK);               // bytes [4096, 8192)
    unsigned m0=blockIdx.x*BM, t0=blockIdx.y*BT;
    unsigned bpr=pc.K>>8, nchunk=pc.K>>5;
    unsigned tid=threadIdx.x;
    unsigned warp=tid>>5, fm=warp>>2, ft=warp&3u;
    unsigned a0=(pc.a_offset>>2);
    const float* Abase=A+(pc.x_offset>>2);

    wmma::fragment<wmma::accumulator,16,16,16,float> c0,c1;
    wmma::fill_fragment(c0,0.0f); wmma::fill_fragment(c1,0.0f);

    for (unsigned c=0u;c<nchunk;c++){
        unsigned sbk=c>>3, sb8=c&7u;
        // Warp-broadcast dequant: lane 0 reads header, broadcasts d*scale + dmin*min
        unsigned wid=tid>>5, lane=tid&31u;
        #pragma unroll
        for(int u=0;u<8;u++){
            unsigned r=wid+(unsigned)u*8u, l=lane, row=m0+r;
            float wv=0.0f;
            if(row<pc.M){
                unsigned blk=a0+row*bpr*36u+sbk*36u;
                float d_sc,dm_mn;
                if(lane==0){
                    unsigned dd=a_u32[blk];
                    float d=zinc_half_to_float((unsigned short)(dd&0xFFFFu));
                    float dmin=zinc_half_to_float((unsigned short)(dd>>16));
                    const unsigned char* sc=(const unsigned char*)(a_u32+blk+1u);
                    unsigned char s,mn; zinc_q4k_scale_min((int)sb8,sc,&s,&mn);
                    d_sc=d*(float)s; dm_mn=dmin*(float)mn;
                }
                d_sc=__shfl_sync(0xFFFFFFFFu,d_sc,0);
                dm_mn=__shfl_sync(0xFFFFFFFFu,dm_mn,0);
                const unsigned char* qs=(const unsigned char*)(a_u32+blk+4u);
                unsigned char qb=qs[(sb8>>1)*32u+l];
                unsigned nib=(sb8&1u)==0u?(qb&0xFu):(unsigned)(qb>>4);
                wv=d_sc*(float)nib-dm_mn;
            }
            Ws[r*BK+l]=__float2half(wv);
        }
        // Float→half A load
        #pragma unroll
        for(int u=0;u<8;u++){
            unsigned idx=tid+(unsigned)u*256u;
            unsigned t=idx>>5,l=idx&31u,tok=t0+t;
            As[l*BT+t]=(tok<pc.T)?__float2half(Abase[(size_t)tok*pc.K+c*32u+l]):(half)0;
        }
        __syncthreads();
        #pragma unroll
        for(unsigned ks=0;ks<2;ks++){
            wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a0f,a1f;
            wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> bf;
            wmma::load_matrix_sync(a0f,&Ws[(fm*16u)*BK+ks*16u],BK);
            wmma::load_matrix_sync(a1f,&Ws[((fm+2u)*16u)*BK+ks*16u],BK);
            wmma::load_matrix_sync(bf,&As[(ks*16u)*BT+ft*16u],BT);
            wmma::mma_sync(c0,a0f,bf,c0);
            wmma::mma_sync(c1,a1f,bf,c1);
        }
        __syncthreads();
    }
    // Output: store to Cs (= smem) with stride BM=64, then copy to Y.
    // Same pattern as gemm_q4k_tc — single phase, all 64 rows at once.
    float* Cs = smem;
    wmma::store_matrix_sync(&Cs[(ft*16u)*BM+fm*16u], c0, BM, wmma::mem_col_major);
    wmma::store_matrix_sync(&Cs[(ft*16u)*BM+(fm+2u)*16u], c1, BM, wmma::mem_col_major);
    __syncthreads();
    #pragma unroll
    for(int u=0;u<16;u++){
        unsigned idx=tid+(unsigned)u*256u;
        unsigned r=idx%BM, t=idx/BM;
        unsigned row=m0+r, tok=t0+t;
        if(row<pc.M&&tok<pc.T){
            unsigned yi=(pc.y_offset>>2)+(size_t)tok*pc.M+row;
            if(pc.acc_mode!=0u) Y[yi]+=Cs[t*BM+r]; else Y[yi]=Cs[t*BM+r];
        }
    }
}
#endif // !ZINC_INTEL

#ifndef ZINC_ROCM
// ---- Inline PTX mma.sync.m16n8k16 helpers (bypass broken wmma fp32 path) -----
// NVRTC's wmma::mma_sync generates .f32.f32 (fp32) MMA instead of .f32.f16
// (fp16). This macro uses inline PTX to force the fp16 MMA instruction.
// Uses "+f" (read-write) constraints so D and C share registers (accumulate).
// MUST be a macro, not a function — nvcc generates wrong code when float&
// output aliases float input params in __forceinline__ functions.
#define mma_m16n8k16(d0,d1,d2,d3,a0,a1,a2,a3,b0,b1) \
    asm volatile( \
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 " \
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" \
        : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) \
        : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1))

// Load A[16,16] fp16 row-major fragment using ldmatrix.x4 (matches mma.sync layout).
// smem layout: Ws[row * stride + col]. Each thread provides one row address.
__device__ __forceinline__ void load_a_frag(
    unsigned& a0, unsigned& a1, unsigned& a2, unsigned& a3,
    const half* smem, unsigned base, unsigned stride) {
    const unsigned lane = threadIdx.x & 31u;
    // ldmatrix.x4: 4 matrices of 8×8. Threads 0-7: matrix0 rows, 8-15: matrix1, etc.
    // Matrix layout for [16,16] tile:
    //   mat0 = [0:8, 0:8], mat1 = [0:8, 8:16], mat2 = [8:16, 0:8], mat3 = [8:16, 8:16]
    unsigned row = lane % 8u;
    unsigned mat = lane / 8u;
    unsigned k_row = row + (mat / 2u) * 8u;  // 0-7 or 8-15
    unsigned k_col = (mat % 2u) * 8u;         // 0 or 8
    const half* ptr = smem + base + k_row * stride + k_col;
    unsigned addr = (unsigned)__cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr));
}

// Load B[16,8] fp16 fragment using ldmatrix.x2.trans (handles col-major transposition).
// smem layout: As[k * stride + n]. The .trans flag transposes row-major → col-major
// for the mma.sync .col B operand. Each thread provides one row address.
__device__ __forceinline__ void load_b_frag_ldm(
    unsigned& b0, unsigned& b1,
    const half* smem, unsigned base, unsigned stride) {
    const unsigned lane = threadIdx.x & 31u;
    // ldmatrix.x2.trans: threads 0-15 provide row addresses for 2 8×8 matrices.
    // Matrix 0 = K-rows 0-7, Matrix 1 = K-rows 8-15, both reading N-cols 0-7.
    const half* row_ptr = smem + base + (lane & 15u) * stride;
    unsigned addr = (unsigned)__cvta_generic_to_shared(row_ptr);
    asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(b0), "=r"(b1) : "r"(addr));
}

// ---- gemm_q4k_mma_lowsmem — inline-PTX fp16 MMA Q4_K GEMM (fixes wmma bug) ----
// Same structure as gemm_q4k_tc_lowsmem but uses mma.sync.m16n8k16.f32.f16.f16.f32
// via inline PTX instead of wmma::mma_sync (which generates fp32 MMA on NVRTC).
extern "C" __global__ void gemm_q4k_mma_lowsmem(const unsigned* a_u32, const float* A, float* Y, GemmPush pc) {
    const unsigned BM=64u, BT=64u, BK=32u;
    __shared__ float smem[BT*BM];
    half* Ws = (half*)smem;
    half* As = ((half*)smem) + (BM*BK);
    unsigned m0=blockIdx.x*BM, t0=blockIdx.y*BT;
    unsigned bpr=pc.K>>8, nchunk=pc.K>>5;
    unsigned tid=threadIdx.x;
    unsigned warp=tid>>5, fm=warp>>2, ft=warp&3u;
    unsigned a0_base=(pc.a_offset>>2);
    const float* Abase=A+(pc.x_offset>>2);
    const unsigned lane = tid & 31u;

    // Accumulators: 4 mma outputs per warp (2 M-halves × 2 N-halves)
    float cL0a=0,cL1a=0,cL2a=0,cL3a=0; // first M-half (rows fm*16), left N
    float cR0a=0,cR1a=0,cR2a=0,cR3a=0; // first M-half, right N
    float cL0b=0,cL1b=0,cL2b=0,cL3b=0; // second M-half (rows (fm+2)*16), left N
    float cR0b=0,cR1b=0,cR2b=0,cR3b=0; // second M-half, right N

    for (unsigned c=0u;c<nchunk;c++){
        unsigned sbk=c>>3, sb8=c&7u;
        // Warp-broadcast dequant (same as lowsmem)
        unsigned wid=tid>>5, wl=tid&31u;
        #pragma unroll
        for(int u=0;u<8;u++){
            unsigned r=wid+(unsigned)u*8u, l=wl, row=m0+r;
            float wv=0.0f;
            if(row<pc.M){
                unsigned blk=a0_base+row*bpr*36u+sbk*36u;
                float d_sc,dm_mn;
                if(l==0){
                    unsigned dd=a_u32[blk];
                    float d=zinc_half_to_float((unsigned short)(dd&0xFFFFu));
                    float dmin=zinc_half_to_float((unsigned short)(dd>>16));
                    const unsigned char* sc=(const unsigned char*)(a_u32+blk+1u);
                    unsigned char s,mn; zinc_q4k_scale_min((int)sb8,sc,&s,&mn);
                    d_sc=d*(float)s; dm_mn=dmin*(float)mn;
                }
                d_sc=__shfl_sync(0xFFFFFFFFu,d_sc,0);
                dm_mn=__shfl_sync(0xFFFFFFFFu,dm_mn,0);
                const unsigned char* qs=(const unsigned char*)(a_u32+blk+4u);
                unsigned char qb=qs[(sb8>>1)*32u+l];
                unsigned nib=(sb8&1u)==0u?(qb&0xFu):(unsigned)(qb>>4);
                wv=d_sc*(float)nib-dm_mn;
            }
            Ws[r*BK+l]=__float2half(wv);
        }
        #pragma unroll
        for(int u=0;u<8;u++){
            unsigned idx=tid+(unsigned)u*256u;
            unsigned t=idx>>5,l=idx&31u,tok=t0+t;
            As[l*BT+t]=(tok<pc.T)?__float2half(Abase[(size_t)tok*pc.K+c*32u+l]):(half)0;
        }
        __syncthreads();
        // MMA: 2 K-sub-blocks per BK=32 chunk. Each sub-block: 2 A loads + 2 B loads + 4 mma
        #pragma unroll
        for(unsigned ks=0;ks<2;ks++){
            unsigned a0r,a1r,a2r,a3r, b0r,b1r,b2r,b3r;
            load_a_frag(a0r,a1r,a2r,a3r, Ws,(fm*16u)*BK+ks*16u,BK);
            load_a_frag(b0r,b1r,b2r,b3r, Ws,((fm+2u)*16u)*BK+ks*16u,BK);
            unsigned bL0,bL1,bR0,bR1;
            load_b_frag_ldm(bL0,bL1,As,(ks*16u)*BT+ft*16u,BT);
            load_b_frag_ldm(bR0,bR1,As,(ks*16u)*BT+ft*16u+8u,BT);
            mma_m16n8k16(cL0a,cL1a,cL2a,cL3a,a0r,a1r,a2r,a3r,bL0,bL1);
            mma_m16n8k16(cR0a,cR1a,cR2a,cR3a,a0r,a1r,a2r,a3r,bR0,bR1);
            mma_m16n8k16(cL0b,cL1b,cL2b,cL3b,b0r,b1r,b2r,b3r,bL0,bL1);
            mma_m16n8k16(cR0b,cR1b,cR2b,cR3b,b0r,b1r,b2r,b3r,bR0,bR1);
        }
        __syncthreads();
    }
    // Store: each thread holds D[row][col], D[row][col+1], D[row+8][col], D[row+8][col+1]
    // for both M-halves and both N-halves.
    {
        // First M-half (rows fm*16..fm*16+15)
        unsigned row0 = m0 + fm*16u + (lane>>2);
        unsigned row1 = row0 + 8u;
        unsigned col0 = t0 + ft*16u + (lane&3u)*2u;
        unsigned col1 = col0 + 1u;
        if(row0<pc.M&&col0<pc.T) Y[(pc.y_offset>>2)+(size_t)col0*pc.M+row0]=cL0a;
        if(row0<pc.M&&col1<pc.T) Y[(pc.y_offset>>2)+(size_t)col1*pc.M+row0]=cL1a;
        if(row1<pc.M&&col0<pc.T) Y[(pc.y_offset>>2)+(size_t)col0*pc.M+row1]=cL2a;
        if(row1<pc.M&&col1<pc.T) Y[(pc.y_offset>>2)+(size_t)col1*pc.M+row1]=cL3a;
        col0 += 8u; col1 += 8u;
        if(row0<pc.M&&col0<pc.T) Y[(pc.y_offset>>2)+(size_t)col0*pc.M+row0]=cR0a;
        if(row0<pc.M&&col1<pc.T) Y[(pc.y_offset>>2)+(size_t)col1*pc.M+row0]=cR1a;
        if(row1<pc.M&&col0<pc.T) Y[(pc.y_offset>>2)+(size_t)col0*pc.M+row1]=cR2a;
        if(row1<pc.M&&col1<pc.T) Y[(pc.y_offset>>2)+(size_t)col1*pc.M+row1]=cR3a;
        // Second M-half (rows (fm+2)*16..(fm+2)*16+15)
        col0 -= 8u; col1 -= 8u;
        row0 = m0 + (fm+2u)*16u + (lane>>2);
        row1 = row0 + 8u;
        if(row0<pc.M&&col0<pc.T) Y[(pc.y_offset>>2)+(size_t)col0*pc.M+row0]=cL0b;
        if(row0<pc.M&&col1<pc.T) Y[(pc.y_offset>>2)+(size_t)col1*pc.M+row0]=cL1b;
        if(row1<pc.M&&col0<pc.T) Y[(pc.y_offset>>2)+(size_t)col0*pc.M+row1]=cL2b;
        if(row1<pc.M&&col1<pc.T) Y[(pc.y_offset>>2)+(size_t)col1*pc.M+row1]=cL3b;
        col0 += 8u; col1 += 8u;
        if(row0<pc.M&&col0<pc.T) Y[(pc.y_offset>>2)+(size_t)col0*pc.M+row0]=cR0b;
        if(row0<pc.M&&col1<pc.T) Y[(pc.y_offset>>2)+(size_t)col1*pc.M+row0]=cR1b;
        if(row1<pc.M&&col0<pc.T) Y[(pc.y_offset>>2)+(size_t)col0*pc.M+row1]=cR2b;
        if(row1<pc.M&&col1<pc.T) Y[(pc.y_offset>>2)+(size_t)col1*pc.M+row1]=cR3b;
    }
}

// ---- gemm_q4k_gate_up_swiglu_lowsmem — fused gate+up+SwiGLU TC Q4_K GEMM ------
// Reads the activation input ONCE, multiplies by both gate and up Q4_K weight
// matrices, applies SwiGLU (silu(gate)*up) inline. Eliminates 2 intermediate
// buffers and 2 kernel launches vs the unfused path. Same 16KB alias pattern as
// gemm_q4k_tc_lowsmem, but the K-loop uses 12KB (3 half-tiles: gate_Ws, up_Ws, As).
struct GateUpSwigluPush { unsigned M, K, T, gate_a_offset, up_a_offset, x_offset, y_offset; };
extern "C" __global__ __launch_bounds__(256, 2) void gemm_q4k_gate_up_swiglu_lowsmem(
    const unsigned* __restrict__ gate_u32,
    const unsigned* __restrict__ up_u32,
    const float* __restrict__ A,
    float* __restrict__ Y, GateUpSwigluPush pc)
{
    const unsigned BM=64u, BT=64u, BK=32u;
    __shared__ float smem[BT*BM];                    // 16 KB
    half* gate_Ws = (half*)smem;                      // [0, 4 KB)
    half* up_Ws   = ((half*)smem) + (BM*BK);          // [4, 8 KB)
    half* As      = ((half*)smem) + (2u*BM*BK);       // [8, 12 KB)
    unsigned m0=blockIdx.x*BM, t0=blockIdx.y*BT;
    unsigned bpr=pc.K>>8, nchunk=pc.K>>5;
    unsigned tid=threadIdx.x;
    unsigned warp=tid>>5, fm=warp>>2, ft=warp&3u;
    unsigned wid=tid>>5, lane=tid&31u;
    const float* Abase=A+(pc.x_offset>>2);
    unsigned gate_a0=(pc.gate_a_offset>>2);
    unsigned up_a0  =(pc.up_a_offset>>2);

    wmma::fragment<wmma::accumulator,16,16,16,float> cg0,cg1,cu0,cu1;
    wmma::fill_fragment(cg0,0.0f); wmma::fill_fragment(cg1,0.0f);
    wmma::fill_fragment(cu0,0.0f); wmma::fill_fragment(cu1,0.0f);

    for (unsigned c=0u;c<nchunk;c++){
        unsigned sbk=c>>3, sb8=c&7u;
        // Stage gate weights
        #pragma unroll
        for(int u=0;u<8;u++){
            unsigned r=wid+(unsigned)u*8u, l=lane, row=m0+r;
            float gv=0.0f, uv=0.0f;
            if(row<pc.M){
                // Gate
                unsigned gblk=gate_a0+row*bpr*36u+sbk*36u;
                float gd_sc,gdm_mn;
                if(lane==0){
                    unsigned dd=gate_u32[gblk];
                    float d=zinc_half_to_float((unsigned short)(dd&0xFFFFu));
                    float dmin=zinc_half_to_float((unsigned short)(dd>>16));
                    const unsigned char* sc=(const unsigned char*)(gate_u32+gblk+1u);
                    unsigned char s,mn; zinc_q4k_scale_min((int)sb8,sc,&s,&mn);
                    gd_sc=d*(float)s; gdm_mn=dmin*(float)mn;
                }
                gd_sc=__shfl_sync(0xFFFFFFFFu,gd_sc,0);
                gdm_mn=__shfl_sync(0xFFFFFFFFu,gdm_mn,0);
                const unsigned char* gqs=(const unsigned char*)(gate_u32+gblk+4u);
                unsigned gqb=gqs[(sb8>>1)*32u+l];
                unsigned gnib=(sb8&1u)==0u?(gqb&0xFu):(unsigned)(gqb>>4);
                gv=gd_sc*(float)gnib-gdm_mn;
                // Up
                unsigned ublk=up_a0+row*bpr*36u+sbk*36u;
                float ud_sc,udm_mn;
                if(lane==0){
                    unsigned dd=up_u32[ublk];
                    float d=zinc_half_to_float((unsigned short)(dd&0xFFFFu));
                    float dmin=zinc_half_to_float((unsigned short)(dd>>16));
                    const unsigned char* sc=(const unsigned char*)(up_u32+ublk+1u);
                    unsigned char s,mn; zinc_q4k_scale_min((int)sb8,sc,&s,&mn);
                    ud_sc=d*(float)s; udm_mn=dmin*(float)mn;
                }
                ud_sc=__shfl_sync(0xFFFFFFFFu,ud_sc,0);
                udm_mn=__shfl_sync(0xFFFFFFFFu,udm_mn,0);
                const unsigned char* uqs=(const unsigned char*)(up_u32+ublk+4u);
                unsigned uqb=uqs[(sb8>>1)*32u+l];
                unsigned unib=(sb8&1u)==0u?(uqb&0xFu):(unsigned)(uqb>>4);
                uv=ud_sc*(float)unib-udm_mn;
            }
            gate_Ws[r*BK+l]=__float2half(gv);
            up_Ws[r*BK+l]=__float2half(uv);
        }
        // Float->half A load (read input ONCE for both gate and up)
        #pragma unroll
        for(int u=0;u<8;u++){
            unsigned idx=tid+(unsigned)u*256u;
            unsigned t=idx>>5,l=idx&31u,tok=t0+t;
            As[l*BT+t]=(tok<pc.T)?__float2half(Abase[(size_t)tok*pc.K+c*32u+l]):(half)0;
        }
        __syncthreads();
        #pragma unroll
        for(unsigned ks=0;ks<2;ks++){
            wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> ag0,ag1,au0,au1;
            wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> bf;
            wmma::load_matrix_sync(ag0,&gate_Ws[(fm*16u)*BK+ks*16u],BK);
            wmma::load_matrix_sync(ag1,&gate_Ws[((fm+2u)*16u)*BK+ks*16u],BK);
            wmma::load_matrix_sync(au0,&up_Ws[(fm*16u)*BK+ks*16u],BK);
            wmma::load_matrix_sync(au1,&up_Ws[((fm+2u)*16u)*BK+ks*16u],BK);
            wmma::load_matrix_sync(bf,&As[(ks*16u)*BT+ft*16u],BT);
            wmma::mma_sync(cg0,ag0,bf,cg0);
            wmma::mma_sync(cg1,ag1,bf,cg1);
            wmma::mma_sync(cu0,au0,bf,cu0);
            wmma::mma_sync(cu1,au1,bf,cu1);
        }
        __syncthreads();
    }
    // Apply SwiGLU in fragment registers: result = silu(gate) * up
    #pragma unroll
    for(int i=0;i<cg0.num_elements;i++){
        float g=cg0.x[i], u=cu0.x[i];
        cg0.x[i]=g/(1.0f+expf(-g))*u;
    }
    #pragma unroll
    for(int i=0;i<cg1.num_elements;i++){
        float g=cg1.x[i], u=cu1.x[i];
        cg1.x[i]=g/(1.0f+expf(-g))*u;
    }
    // Store to smem, then copy to Y
    float* Cs = smem;
    wmma::store_matrix_sync(&Cs[(ft*16u)*BM+fm*16u], cg0, BM, wmma::mem_col_major);
    wmma::store_matrix_sync(&Cs[(ft*16u)*BM+(fm+2u)*16u], cg1, BM, wmma::mem_col_major);
    __syncthreads();
    #pragma unroll
    for(int u=0;u<16;u++){
        unsigned idx=tid+(unsigned)u*256u;
        unsigned r=idx%BM, t=idx/BM;
        unsigned row=m0+r, tok=t0+t;
        if(row<pc.M&&tok<pc.T){
            Y[(pc.y_offset>>2)+(size_t)tok*pc.M+row]=Cs[t*BM+r];
        }
    }
}

// ---- gemm_q4k_tc_f16a_m128_lowsmem — 12 KB-shared wider 128x64 M-tile TC Q4_K GEMM (cycle 17)
// The SYNTHESIS of cycle 14 (wider M-tile) and cycle 15 (low-shared two-phase Cs):
// it is gemm_q4k_tc_f16a_m128 in every wmma respect (same Q4_K dequant, same 16x16x16
// fp16 schedule, fp32 accumulate, BM=128 → grid.x = M/128 so the dominant f16-A read is
// HALVED vs the 64x64 default) EXCEPT the 128x64 output is NOT held in a 32 KB float
// Cs[BT*BM] tile. Instead the Cs stage REUSES the (now-dead) Ws+As shared region after
// the K-loop and the tile is written to Y in FOUR PHASES of two 16-row M-blocks each
// (phase p = rows 32p..32p+31 = even-group frag c_p ∪ odd-group frag c_p), each phase
// needing only an 8 KB float[BT*32] tile. So static shared = max(Ws 8 KB + As 4 KB
// during the K-loop, Cs 8 KB after) = 12 KB — vs the m128 kernel's 44 KB. Cycle 14
// proved m128 was -11.8% ONLY because its 44 KB capped occupancy at 1 block/SM; at 12 KB
// (256 thr) occupancy is thread/register-limited (~6 blocks/SM, the SAME as the m64
// lowsmem default), so the halved A read should now pay off instead of being eaten by
// lost latency hiding. Output is BYTE-FOR-BYTE the m128 / m64 / lowsmem kernels' (same
// per-output dequant + wmma math; the four phases only REORDER writes — each Y element
// is written exactly once; syncs fence the smem reuse). fp16 → token-correct gate, like
// the other TC kernels. Opt-in via ZINC_BATCHED_TC_M128_LOWSMEM until measured.
extern "C" __global__ void gemm_q4k_tc_f16a_m128_lowsmem(const unsigned* a_u32, const half* A, float* Y, GemmPush pc) {
    const unsigned BM=128u, BT=64u, BK=32u;
    // 12 KB shared (3072 floats), aliased: half Ws[BM*BK] (8 KB) + half As[BK*BT] (4 KB)
    // during the K-loop, then float Cs[BT*32] (8 KB) reusing the SAME memory after it.
    __shared__ float smem[BM*BK/2u + BK*BT/2u];   // 3072 floats = 12288 B
    half* Ws = (half*)smem;                        // bytes [0,8192)     m-major Ws[r*BK + k]
    half* As = ((half*)smem) + (BM*BK);            // bytes [8192,12288) k-major As[k*BT + t]
    unsigned m0 = blockIdx.x*BM, t0 = blockIdx.y*BT;
    unsigned bpr = pc.K >> 8;          // Q4_K superblocks per row (256 elems = 36 u32)
    unsigned nchunk = pc.K >> 5;       // K/32 sub-blocks
    unsigned tid = threadIdx.x;
    unsigned a0 = (pc.a_offset >> 2);
    const half* Abase = A + (pc.x_offset >> 1);   // x_offset in bytes → half elems
    unsigned warp = tid >> 5;          // 0..7
    unsigned fmbase = warp >> 2;       // 0 → M-blocks {0,2,4,6}, 1 → {1,3,5,7}
    unsigned ft = warp & 3u;           // 0..3  (T-block)

    wmma::fragment<wmma::accumulator,16,16,16,float> c0, c1, c2, c3;
    wmma::fill_fragment(c0, 0.0f);
    wmma::fill_fragment(c1, 0.0f);
    wmma::fill_fragment(c2, 0.0f);
    wmma::fill_fragment(c3, 0.0f);

    for (unsigned c = 0; c < nchunk; c++) {
        unsigned sbk = c >> 3, sb8 = c & 7u;
        // dequant W sub-block (128 rows x 32 elems) into Ws — identical Q4_K unpack.
        #pragma unroll
        for (int u = 0; u < 16; u++) {
            unsigned idx = tid + (unsigned)u * 256u;   // 0..4095
            unsigned r = idx >> 5, l = idx & 31u;      // row 0..127, elem 0..31
            unsigned row = m0 + r;
            float wv = 0.0f;
            if (row < pc.M) {
                unsigned blk = a0 + row * bpr * 36u + sbk * 36u;
                unsigned dd = a_u32[blk];
                float d = zinc_half_to_float((unsigned short)(dd & 0xFFFFu));
                float dmin = zinc_half_to_float((unsigned short)(dd >> 16));
                const unsigned char* scales = (const unsigned char*)(a_u32 + blk + 1u);
                const unsigned char* qs = (const unsigned char*)(a_u32 + blk + 4u);
                unsigned char sc, mn; zinc_q4k_scale_min((int)sb8, scales, &sc, &mn);
                unsigned char qb = qs[(sb8 >> 1) * 32u + l];
                unsigned nib = (sb8 & 1u) == 0u ? (qb & 0xFu) : (unsigned)(qb >> 4);
                wv = d * (float)sc * (float)nib - dmin * (float)mn;
            }
            Ws[r * BK + l] = __float2half(wv);
        }
        // stage A sub-block (64 tokens x 32 elems) into As (k-major) — A already fp16.
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            unsigned idx = tid + (unsigned)u * 256u;
            unsigned t = idx >> 5, l = idx & 31u;
            unsigned tok = t0 + t;
            As[l * BT + t] = (tok < pc.T) ? Abase[(size_t)tok * pc.K + c * 32u + l] : __float2half(0.0f);
        }
        __syncthreads();
        // two wmma k-steps over the 32-wide sub-block; 4 M-blocks per warp.
        #pragma unroll
        for (unsigned ks = 0; ks < 2; ks++) {
            wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a0f, a1f, a2f, a3f;
            wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> bf;
            wmma::load_matrix_sync(a0f, &Ws[((fmbase + 0u) * 16u) * BK + ks * 16u], BK);
            wmma::load_matrix_sync(a1f, &Ws[((fmbase + 2u) * 16u) * BK + ks * 16u], BK);
            wmma::load_matrix_sync(a2f, &Ws[((fmbase + 4u) * 16u) * BK + ks * 16u], BK);
            wmma::load_matrix_sync(a3f, &Ws[((fmbase + 6u) * 16u) * BK + ks * 16u], BK);
            wmma::load_matrix_sync(bf, &As[(ks * 16u) * BT + ft * 16u], BT);
            wmma::mma_sync(c0, a0f, bf, c0);
            wmma::mma_sync(c1, a1f, bf, c1);
            wmma::mma_sync(c2, a2f, bf, c2);
            wmma::mma_sync(c3, a3f, bf, c3);
        }
        __syncthreads();   // also fences Ws/As reads before the output phases reuse smem
    }
    // Output in FOUR phases reusing the 12 KB region as float Cs[BT*32] (8 KB). Phase p
    // stores fragment c_p of BOTH warp groups: the even group (fmbase=0) → Cs local rows
    // 0..31 of M-block 2p (global rows 32p..32p+15), the odd group (fmbase=1) → Cs local
    // rows 16..31 of M-block 2p+1 (global rows 32p+16..32p+31). Each Y element written
    // exactly once across the four phases → byte-identical to the m128/m64 kernels.
    float* Cs = smem;   // [BT*32] token-major: Cs[t*32 + m], m-half in [0,32)
    // ---- phase 0: c0 (M-blocks 0/1 → global rows 0..31) ----
    wmma::store_matrix_sync(&Cs[(ft * 16u) * 32u + fmbase * 16u], c0, 32u, wmma::mem_col_major);
    __syncthreads();
    #pragma unroll
    for (int u = 0; u < 8; u++) {
        unsigned idx = tid + (unsigned)u * 256u;   // 0..2047
        unsigned t = idx >> 5, m = idx & 31u;      // token 0..63, half-row 0..31
        unsigned tok = t0 + t, row = m0 + 0u + m;
        if (row < pc.M && tok < pc.T) {
            unsigned yi = (pc.y_offset >> 2) + (size_t)tok * pc.M + row;
            if (pc.acc_mode != 0u) Y[yi] += Cs[t * 32u + m]; else Y[yi] = Cs[t * 32u + m];
        }
    }
    __syncthreads();
    // ---- phase 1: c1 (M-blocks 2/3 → global rows 32..63) ----
    wmma::store_matrix_sync(&Cs[(ft * 16u) * 32u + fmbase * 16u], c1, 32u, wmma::mem_col_major);
    __syncthreads();
    #pragma unroll
    for (int u = 0; u < 8; u++) {
        unsigned idx = tid + (unsigned)u * 256u;
        unsigned t = idx >> 5, m = idx & 31u;
        unsigned tok = t0 + t, row = m0 + 32u + m;
        if (row < pc.M && tok < pc.T) {
            unsigned yi = (pc.y_offset >> 2) + (size_t)tok * pc.M + row;
            if (pc.acc_mode != 0u) Y[yi] += Cs[t * 32u + m]; else Y[yi] = Cs[t * 32u + m];
        }
    }
    __syncthreads();
    // ---- phase 2: c2 (M-blocks 4/5 → global rows 64..95) ----
    wmma::store_matrix_sync(&Cs[(ft * 16u) * 32u + fmbase * 16u], c2, 32u, wmma::mem_col_major);
    __syncthreads();
    #pragma unroll
    for (int u = 0; u < 8; u++) {
        unsigned idx = tid + (unsigned)u * 256u;
        unsigned t = idx >> 5, m = idx & 31u;
        unsigned tok = t0 + t, row = m0 + 64u + m;
        if (row < pc.M && tok < pc.T) {
            unsigned yi = (pc.y_offset >> 2) + (size_t)tok * pc.M + row;
            if (pc.acc_mode != 0u) Y[yi] += Cs[t * 32u + m]; else Y[yi] = Cs[t * 32u + m];
        }
    }
    __syncthreads();
    // ---- phase 3: c3 (M-blocks 6/7 → global rows 96..127) ----
    wmma::store_matrix_sync(&Cs[(ft * 16u) * 32u + fmbase * 16u], c3, 32u, wmma::mem_col_major);
    __syncthreads();
    #pragma unroll
    for (int u = 0; u < 8; u++) {
        unsigned idx = tid + (unsigned)u * 256u;
        unsigned t = idx >> 5, m = idx & 31u;
        unsigned tok = t0 + t, row = m0 + 96u + m;
        if (row < pc.M && tok < pc.T) {
            unsigned yi = (pc.y_offset >> 2) + (size_t)tok * pc.M + row;
            if (pc.acc_mode != 0u) Y[yi] += Cs[t * 32u + m]; else Y[yi] = Cs[t * 32u + m];
        }
    }
}

#endif // !ZINC_ROCM: NVIDIA WMMA/inline-PTX kernels

#ifdef ZINC_ROCM
// The ROCm correctness milestone runs the scalar/matvec path. Forward state
// still resolves every CUDA-era pipeline at initialization, so keep inert
// symbols for NVIDIA-only kernels until native gfx12 WMMA/MFMA ports replace
// them. Backend defaults guarantee these symbols are never dispatched.
#define ZINC_ROCM_PIPELINE_STUB(name) extern "C" __global__ void name() {}
ZINC_ROCM_PIPELINE_STUB(gemm_q4k_experts_grouped_tc)
ZINC_ROCM_PIPELINE_STUB(gemm_q5_1_experts_grouped_tc)
ZINC_ROCM_PIPELINE_STUB(gemm_q5k_experts_grouped_tc)
ZINC_ROCM_PIPELINE_STUB(gemm_q6k_experts_grouped_tc)
ZINC_ROCM_PIPELINE_STUB(gemm_f16_tc)
ZINC_ROCM_PIPELINE_STUB(gemm_q4k_tc)
ZINC_ROCM_PIPELINE_STUB(gemm_q4k_tc_f16a)
ZINC_ROCM_PIPELINE_STUB(gemm_q6k_tc_f16a)
ZINC_ROCM_PIPELINE_STUB(gemm_q6k_tc_f16a_lowsmem)
ZINC_ROCM_PIPELINE_STUB(gemm_q4k_tc_f16a_m128)
ZINC_ROCM_PIPELINE_STUB(gemm_q4k_tc_f16a_lowsmem)
ZINC_ROCM_PIPELINE_STUB(gemm_q4k_mma_lowsmem)
ZINC_ROCM_PIPELINE_STUB(gemm_q4k_gate_up_swiglu_lowsmem)
ZINC_ROCM_PIPELINE_STUB(gemm_q4k_tc_f16a_m128_lowsmem)
#undef ZINC_ROCM_PIPELINE_STUB
#endif

// ---- sigmoid_mul (qwen35 attention gate) — out[i] = a[i] * sigmoid(gate[i]) ---
// ABI: inputs first, output last (matches swiglu). In-place safe (out may alias a).
struct SigmoidMulPush { unsigned N; };
extern "C" __global__ void sigmoid_mul(const float* a, const float* gate, float* out, SigmoidMulPush pc) {
    unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pc.N) return;
    float g = gate[idx];
    out[idx] = a[idx] * (1.0f / (1.0f + expf(-g)));
}

// Attention gate + Q8_1 packing for the single-token ROCm O projection. The
// unfused path first overwrites the f32 attention row with a*sigmoid(gate), then
// reads the row again in quantize_act_q8_0. O only consumes the packed view, so
// compute the gated values in registers and write Q8_1 directly.
extern "C" __global__ void sigmoid_mul_quant_q8_0(
    const float* __restrict__ a, const float* __restrict__ gate,
    unsigned char* __restrict__ out, QuantActPush pc)
{
    const unsigned tok = blockIdx.y;
    const unsigned chunk_base = blockIdx.x * 256u;
    const unsigned tid = threadIdx.x;
    const unsigned k_idx = chunk_base + tid;
    const unsigned wblk = tid >> 5;
    const unsigned wlane = tid & 31u;
    const float* at = a + (size_t)tok * pc.K;
    const float* gt = gate + (size_t)tok * pc.K;
    float val = 0.0f;
    if (k_idx < pc.K) {
        const float g = gt[k_idx];
        val = at[k_idx] * (1.0f / (1.0f + expf(-g)));
    }

    float av = fabsf(val), sv = val;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, o));
        sv += __shfl_xor_sync(0xffffffffu, sv, o);
    }
    const float d = av / 127.0f;
    const float scale = 127.0f / fmaxf(av, 1e-5f);
    const int q = max(-127, min(127, __float2int_rn(val * scale)));

#ifdef ZINC_ROCM
    const unsigned c = (chunk_base >> 5) + wblk;
    const unsigned h = c >> 2;
    const unsigned g = c & 3u;
    unsigned char* out_base = out + ((size_t)h * pc.T + tok) * 144u;
    if (wlane == 0u && k_idx < pc.K) {
        const unsigned short dh = zinc_float_to_half(d);
        const unsigned short sh = zinc_float_to_half(sv);
        out_base[g * 4u] = (unsigned char)(dh & 0xffu);
        out_base[g * 4u + 1u] = (unsigned char)(dh >> 8);
        out_base[g * 4u + 2u] = (unsigned char)(sh & 0xffu);
        out_base[g * 4u + 3u] = (unsigned char)(sh >> 8);
    }
    out_base[16u + g * 32u + wlane] = (unsigned char)q;
#else
    unsigned char* out_base = out + (size_t)tok * (pc.K / 32u) * 36u +
        ((size_t)(chunk_base >> 5) + wblk) * 36u;
    if (wlane == 0u && k_idx < pc.K) {
        const unsigned short dh = zinc_float_to_half(d);
        const unsigned short sh = zinc_float_to_half(sv);
        out_base[0] = (unsigned char)(dh & 0xffu);
        out_base[1] = (unsigned char)(dh >> 8);
        out_base[2] = (unsigned char)(sh & 0xffu);
        out_base[3] = (unsigned char)(sh >> 8);
    }
    out_base[4u + wlane] = (unsigned char)q;
#endif
}

// ===========================================================================
// Gemma 4 kernels (additive — never used by the qwen35/qwen36 path).
// ===========================================================================

// ---- rms_norm_noweight (gemma V normalization) -----------------------------
// y = x / sqrt(mean(x^2) + eps). Pure RMS normalize with NO learnable weight
// (gemma4 applies ggml_rms_norm to V per head before the KV write). One block
// per row of pc.N elements (grid = n_kv_heads, N = head_dim).
extern "C" __global__ void rms_norm_noweight(const float* x, float* y, RmsPush pc) {
    unsigned token = blockIdx.x;
    const float* xt = x + (size_t)token * pc.N;
    float* yt = y + (size_t)token * pc.N;
    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x) {
        float v = xt[i];
        ss += v * v;
    }
    ss = zinc_block_reduce_sum(ss);
    __shared__ float rms_inv_sh;
    if (threadIdx.x == 0) rms_inv_sh = rsqrtf(ss / (float)pc.N + pc.eps);
    __syncthreads();
    float rinv = rms_inv_sh;
    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x)
        yt[i] = xt[i] * rinv;
}

// ---- rms_norm_triple (gemma MoE: 3 pre-norms off the SAME hidden → 1 launch) -
// In the gemma-26b MoE decode block, `self.hidden` is rms-normalized THREE times
// per layer over the identical Σhidden² reduction, only the trailing weight
// differs: ffn_norm (shared expert), no-weight (router), pre_ffw_norm_2 (routed
// experts). hidden is unchanged until the combine tail, so all three share one
// reduction. This fuses them: ONE block reduces Σx² once, then emits
//   y1[i] = w1[i]*(x[i]*rinv)   (== rms_norm(x, w1))
//   y2[i] =        x[i]*rinv    (== rms_norm_noweight(x))
//   y3[i] = w3[i]*(x[i]*rinv)   (== rms_norm(x, w3))
// Byte-identical to the three originals (same ss / rsqrtf(ss/N+eps) / left-to-
// right multiply); removes 2 launches AND 2 redundant full hidden reads +
// reductions per layer. Single block (grid {1,1,1}) like the originals — no
// in-flight block count is lost (the C8-class block-count-preserving fusion).
extern "C" __global__ void rms_norm_triple(const float* x, const float* w1, const float* w3,
                                           float* y1, float* y2, float* y3, RmsPush pc) {
    unsigned token = blockIdx.x;
    const float* xt = x + (size_t)token * pc.N;
    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x) {
        float v = xt[i];
        ss += v * v;
    }
    ss = zinc_block_reduce_sum(ss);
    __shared__ float rms_inv_sh;
    if (threadIdx.x == 0) rms_inv_sh = rsqrtf(ss / (float)pc.N + pc.eps);
    __syncthreads();
    float rinv = rms_inv_sh;
    for (unsigned i = threadIdx.x; i < pc.N; i += blockDim.x) {
        float xr = xt[i] * rinv;
        y1[(size_t)token * pc.N + i] = w1[i] * xr;
        y2[(size_t)token * pc.N + i] = xr;
        y3[(size_t)token * pc.N + i] = w3[i] * xr;
    }
}

// ---- Gemma/Muse sliding-window KV ring ------------------------------------
// A sliding layer may keep only a ring of positions (forward_cuda_gemma.zig
// `swa_ring`): with ring != 0, position i lives in row i % ring (and, when the
// ring is mirrored, also in row i % ring + ring, so any window is contiguous).
__device__ __forceinline__ unsigned zinc_ring_row(unsigned i, unsigned ring) { return ring != 0u ? i % ring : i; }
// The row after `row` in a ring (`ring` 0: no ring, rows never wrap).
// Calls f(i, row) for positions i in [start, end) in order, with row the ring
// row of i: one run of consecutive rows from start's row to the ring's end,
// then one from row 0 (a single run without a ring). Each run indexes rows
// affinely, so the compiler pipelines the loads as it does a plain loop.
template <typename F>
__device__ __forceinline__ void zinc_ring_runs(unsigned start, unsigned end, unsigned ring, F&& f) {
    const unsigned row0 = zinc_ring_row(start, ring);
    const unsigned split = ring != 0u ? min(end, start + (ring - row0)) : end;
    for (unsigned i = start; i < split; ++i) f(i, row0 + (i - start));
    for (unsigned i = split; i < end; ++i) f(i, i - split);
}

// ---- rms_norm_kvwrite (gemma: fuse per-head V rms_norm-noweight + V KV write) -
// One block per KV head. Plain-normalizes V over head_dim (no weight, like
// rms_norm_noweight) and writes the result STRAIGHT into the V cache at
// dst_offset (= position*kv_dim), per head at dst_offset + head*head_dim.
// Replaces the rms_norm_noweight(→v_buf) + the V half of kv_cache_write pair on
// the gemma attention path — bit-equivalent (identical normalization, identical
// destination layout), one launch instead of two, no v_buf round-trip.
struct RmsKvWritePush { unsigned head_dim; float eps; unsigned dst_offset; };
extern "C" __global__ void rms_norm_kvwrite(const float* v_src, float* v_dst, RmsKvWritePush pc) {
    unsigned head = blockIdx.x;
    unsigned hd = pc.head_dim;
    const float* vh = v_src + (size_t)head * hd;
    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < hd; i += blockDim.x) {
        float v = vh[i];
        ss += v * v;
    }
    ss = zinc_block_reduce_sum(ss);
    __shared__ float rms_inv_sh;
    if (threadIdx.x == 0) rms_inv_sh = rsqrtf(ss / (float)hd + pc.eps);
    __syncthreads();
    float rinv = rms_inv_sh;
    size_t base = (size_t)pc.dst_offset + (size_t)head * hd;
    for (unsigned i = threadIdx.x; i < hd; i += blockDim.x)
        v_dst[base + i] = vh[i] * rinv;
}

// ---- rms_norm_rope_batched (Effort 24: batched-prefill twin of rms_norm_rope) -
// Identical per-(head,token) math to rms_norm_rope, batched over T prompt
// queries: block=(head=blockIdx.x, t=blockIdx.y). Token t sits at sequence
// position base_position+t; src/dst token strides are explicit (q_dim for Q
// in-place, kv_dim for K writing straight into the KV cache). Replaces the T
// per-token rms_norm_rope launches with ONE launch (grid.y=T); per-block
// reduction order is unchanged, so the result is bit-identical.
struct RmsRopeBatchPush { unsigned head_dim; float eps; unsigned rope_dim; unsigned base_position; unsigned src_stride; unsigned dst_stride; };
extern "C" __global__ void rms_norm_rope_batched(const float* x, const float* w, const float* inv_freq, float* y, RmsRopeBatchPush pc ZINC_DYN_SMEM_PARAM) {
    unsigned head = blockIdx.x;
    unsigned t = blockIdx.y;
    const float* xt = x + (size_t)t * pc.src_stride + (size_t)head * pc.head_dim;
    float* yt = y + (size_t)t * pc.dst_stride + (size_t)head * pc.head_dim;
    ZINC_DYN_SMEM(float, sh); // pc.head_dim normalized values

    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < pc.head_dim; i += blockDim.x) {
        float v = xt[i];
        ss += v * v;
    }
    ss = zinc_block_reduce_sum(ss);

    __shared__ float rms_inv_sh;
    if (threadIdx.x == 0) rms_inv_sh = rsqrtf(ss / (float)pc.head_dim + pc.eps);
    __syncthreads();
    float rinv = rms_inv_sh;

    for (unsigned i = threadIdx.x; i < pc.head_dim; i += blockDim.x)
        sh[i] = w[i] * (xt[i] * rinv);
    __syncthreads();

    unsigned half_rot = pc.rope_dim >> 1;
    unsigned position = pc.base_position + t;
    for (unsigned i = threadIdx.x; i < half_rot; i += blockDim.x) {
        float xi = sh[i];
        float xih = sh[i + half_rot];
        float theta = (float)position * inv_freq[i];
        float ct = cosf(theta);
        float st = sinf(theta);
        yt[i] = xi * ct - xih * st;
        yt[i + half_rot] = xi * st + xih * ct;
    }
    for (unsigned i = pc.rope_dim + threadIdx.x; i < pc.head_dim; i += blockDim.x)
        yt[i] = sh[i];
}

// ---- rms_norm_kvwrite_batched (Effort 24: batched twin of rms_norm_kvwrite) ---
// Batched over T prompt tokens: block=(head=blockIdx.x, t=blockIdx.y). Per-token
// V source/dest strides are explicit (kv_dim both ways: token-major [T,kv_dim]
// source, position-major [seq,n_kv_head,head_dim] dest). One launch (grid.y=T)
// replaces the T per-token rms_norm_kvwrite launches; bit-identical math.
struct RmsKvWriteBatchPush { unsigned head_dim; float eps; unsigned src_stride; unsigned dst_stride; };
extern "C" __global__ void rms_norm_kvwrite_batched(const float* v_src, float* v_dst, RmsKvWriteBatchPush pc) {
    unsigned head = blockIdx.x;
    unsigned t = blockIdx.y;
    unsigned hd = pc.head_dim;
    const float* vh = v_src + (size_t)t * pc.src_stride + (size_t)head * hd;
    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < hd; i += blockDim.x) {
        float v = vh[i];
        ss += v * v;
    }
    ss = zinc_block_reduce_sum(ss);
    __shared__ float rms_inv_sh;
    if (threadIdx.x == 0) rms_inv_sh = rsqrtf(ss / (float)hd + pc.eps);
    __syncthreads();
    float rinv = rms_inv_sh;
    size_t base = (size_t)t * pc.dst_stride + (size_t)head * hd;
    for (unsigned i = threadIdx.x; i < hd; i += blockDim.x)
        v_dst[base + i] = vh[i] * rinv;
}

// ---- rms_norm_rope_qkv (gemma: fuse the per-head V/Q/K norm launches) -------
// Collapses the THREE per-head norm launches on the gemma attention path into
// ONE: the V plain-normalize+KV-write (rms_norm_kvwrite), the Q norm+rope, and
// the K norm+rope (both rms_norm_rope). Grid is n_head + 2*n_kv_head blocks:
//   block <  n_head                       -> Q head: weighted norm + rope -> q_out (offset 0)
//   block <  n_head + n_kv_head           -> K head: weighted norm + rope -> k_out at kv_offset
//   else                                  -> V head: plain norm (no weight, no rope) -> v_out at kv_offset
// Each branch's arithmetic is COPIED verbatim from the standalone kernels
// (Q/K from rms_norm_rope, V from rms_norm_kvwrite) so the fused result is
// bit-identical. No cross-block hazard: K writes kv_k (never k_in), V writes
// kv_v (never v_in), Q writes q_out in-place per head — no block reads a buffer
// another block writes. Removes 2 tiny launch boundaries/layer on the gemma
// attention path (dense + MoE).
// kv_offset2 != 0xFFFFFFFF also writes the K/V rows there: the mirror row of
// a sliding layer's ring (forward_cuda_gemma.zig `swa_mirror`).
struct RmsRopeQkvPush {
    unsigned head_dim; float eps; unsigned rope_dim; unsigned position;
    unsigned n_head; unsigned n_kv_head; unsigned kv_offset; unsigned kv_offset2;
};
extern "C" __global__ void rms_norm_rope_qkv(
    const float* q_in, const float* k_in, const float* v_in,
    const float* wq, const float* wk, const float* inv_freq,
    float* q_out, float* k_out, float* v_out, RmsRopeQkvPush pc ZINC_DYN_SMEM_PARAM)
{
    unsigned bx = blockIdx.x;
    unsigned hd = pc.head_dim;
    ZINC_DYN_SMEM(float, sh); // hd normalized values (Q/K rope staging)

    const float* xt;
    float* yt;
    float* yt2 = nullptr;                               // mirror row, K/V only
    const float* w;
    bool do_rope;
    if (bx < pc.n_head) {
        unsigned head = bx;
        xt = q_in + (size_t)head * hd;
        yt = q_out + (size_t)head * hd;                 // dst_offset 0
        w = wq; do_rope = true;
    } else if (bx < pc.n_head + pc.n_kv_head) {
        unsigned head = bx - pc.n_head;
        xt = k_in + (size_t)head * hd;
        yt = k_out + (size_t)pc.kv_offset + (size_t)head * hd;
        if (pc.kv_offset2 != 0xFFFFFFFFu) yt2 = k_out + (size_t)pc.kv_offset2 + (size_t)head * hd;
        w = wk; do_rope = true;
    } else {
        unsigned head = bx - pc.n_head - pc.n_kv_head;
        xt = v_in + (size_t)head * hd;
        yt = v_out + (size_t)pc.kv_offset + (size_t)head * hd;
        if (pc.kv_offset2 != 0xFFFFFFFFu) yt2 = v_out + (size_t)pc.kv_offset2 + (size_t)head * hd;
        w = nullptr; do_rope = false;
    }

    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < hd; i += blockDim.x) {
        float v = xt[i];
        ss += v * v;
    }
    ss = zinc_block_reduce_sum(ss);
    __shared__ float rms_inv_sh;
    if (threadIdx.x == 0) rms_inv_sh = rsqrtf(ss / (float)hd + pc.eps);
    __syncthreads();
    float rinv = rms_inv_sh;

    if (!do_rope) { // V: plain normalize, no weight (matches rms_norm_kvwrite)
        for (unsigned i = threadIdx.x; i < hd; i += blockDim.x) {
            const float y = xt[i] * rinv;
            yt[i] = y;
            if (yt2) yt2[i] = y;
        }
        return;
    }

    // Q/K: weighted norm into shared, then NEOX partial rope (matches rms_norm_rope)
    for (unsigned i = threadIdx.x; i < hd; i += blockDim.x)
        sh[i] = w[i] * (xt[i] * rinv);
    __syncthreads();

    unsigned half_rot = pc.rope_dim >> 1;
    for (unsigned i = threadIdx.x; i < half_rot; i += blockDim.x) {
        float xi = sh[i];
        float xih = sh[i + half_rot];
        float theta = (float)pc.position * inv_freq[i];
        float ct = cosf(theta);
        float st = sinf(theta);
        const float y0 = xi * ct - xih * st;
        const float y1 = xi * st + xih * ct;
        yt[i] = y0;
        yt[i + half_rot] = y1;
        if (yt2) { yt2[i] = y0; yt2[i + half_rot] = y1; }
    }
    for (unsigned i = pc.rope_dim + threadIdx.x; i < hd; i += blockDim.x) {
        yt[i] = sh[i];
        if (yt2) yt2[i] = sh[i];
    }
}

// ---- rms_norm_rope_qkv_seq (Effort 28 1c: batched DECODE per-seq norm/rope) --
// Batched twin of rms_norm_rope_qkv: collapses the per-row decode loop into ONE
// launch over B independent sequences. grid = (n_head + 2*n_kv_head, B). Row b is
// sequence b at its OWN position positions[b] writing its OWN KV slot slots[b].
//   q_in/k_in/v_in are token-major [B, q_dim] / [B, kv_dim] (this step's activations)
//   q_out is token-major [B, q_dim] (in place); k_out/v_out are the slot KV buffers
//   [n_slots*slot_ctx, kv_dim] — row b writes at (slot*slot_ctx + pos)*kv_dim.
// Per-(head,b) block arithmetic is COPIED verbatim from rms_norm_rope_qkv (with
// pc.position -> positions[b]), so it is bit-identical to the per-row launches.
// No cross-block hazard: K writes slot KV, V writes slot KV, Q writes q_out per
// (b,head) — disjoint regions; q_in==q_out is consumed into shared before write.
// slot_ctx is the rows one slot holds. A sliding layer's ring (ring != 0)
// writes position p to row p % ring, and also to row p % ring + ring when
// mirror != 0 (forward_cuda_gemma.zig `swa_ring`, `swa_mirror`).
struct RmsRopeQkvSeqPush {
    unsigned head_dim; float eps; unsigned rope_dim;
    unsigned n_head; unsigned n_kv_head; unsigned slot_ctx; unsigned ring; unsigned mirror;
};
extern "C" __global__ void rms_norm_rope_qkv_seq(
    const float* q_in, const float* k_in, const float* v_in,
    const float* wq, const float* wk, const float* inv_freq,
    float* q_out, float* k_out, float* v_out,
    const unsigned* positions, const unsigned* slots, RmsRopeQkvSeqPush pc ZINC_DYN_SMEM_PARAM)
{
    unsigned bx = blockIdx.x;
    unsigned b  = blockIdx.y;
    unsigned hd = pc.head_dim;
    unsigned q_dim  = pc.n_head * hd;
    unsigned kv_dim = pc.n_kv_head * hd;
    unsigned pos  = positions[b];
    unsigned slot = slots[b];
    size_t kv_base = ((size_t)slot * pc.slot_ctx + zinc_ring_row(pos, pc.ring)) * kv_dim;  // slot KV write row
    const bool mirrored = pc.ring != 0u && pc.mirror != 0u;
    ZINC_DYN_SMEM(float, sh); // hd normalized values (Q/K rope staging)

    const float* xt;
    float* yt;
    float* yt2 = nullptr;                               // mirror row, K/V only
    const float* w;
    bool do_rope;
    if (bx < pc.n_head) {
        unsigned head = bx;
        xt = q_in + (size_t)b * q_dim + (size_t)head * hd;
        yt = q_out + (size_t)b * q_dim + (size_t)head * hd;
        w = wq; do_rope = true;
    } else if (bx < pc.n_head + pc.n_kv_head) {
        unsigned head = bx - pc.n_head;
        xt = k_in + (size_t)b * kv_dim + (size_t)head * hd;
        yt = k_out + kv_base + (size_t)head * hd;
        if (mirrored) yt2 = yt + (size_t)pc.ring * kv_dim;
        w = wk; do_rope = true;
    } else {
        unsigned head = bx - pc.n_head - pc.n_kv_head;
        xt = v_in + (size_t)b * kv_dim + (size_t)head * hd;
        yt = v_out + kv_base + (size_t)head * hd;
        if (mirrored) yt2 = yt + (size_t)pc.ring * kv_dim;
        w = nullptr; do_rope = false;
    }

    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < hd; i += blockDim.x) {
        float v = xt[i];
        ss += v * v;
    }
    ss = zinc_block_reduce_sum(ss);
    __shared__ float rms_inv_sh;
    if (threadIdx.x == 0) rms_inv_sh = rsqrtf(ss / (float)hd + pc.eps);
    __syncthreads();
    float rinv = rms_inv_sh;

    if (!do_rope) { // V: plain normalize, no weight (matches rms_norm_kvwrite)
        for (unsigned i = threadIdx.x; i < hd; i += blockDim.x) {
            const float y = xt[i] * rinv;
            yt[i] = y;
            if (yt2) yt2[i] = y;
        }
        return;
    }

    for (unsigned i = threadIdx.x; i < hd; i += blockDim.x)
        sh[i] = w[i] * (xt[i] * rinv);
    __syncthreads();

    unsigned half_rot = pc.rope_dim >> 1;
    for (unsigned i = threadIdx.x; i < half_rot; i += blockDim.x) {
        float xi = sh[i];
        float xih = sh[i + half_rot];
        float theta = (float)pos * inv_freq[i];
        float ct = cosf(theta);
        float st = sinf(theta);
        const float y0 = xi * ct - xih * st;
        const float y1 = xi * st + xih * ct;
        yt[i] = y0;
        yt[i + half_rot] = y1;
        if (yt2) { yt2[i] = y0; yt2[i + half_rot] = y1; }
    }
    for (unsigned i = pc.rope_dim + threadIdx.x; i < hd; i += blockDim.x) {
        yt[i] = sh[i];
        if (yt2) yt2[i] = sh[i];
    }
}

// ---- Muse Glimmer QKV normalization / positional encoding -----------------
// Muse differs from Gemma in three important details: V is written to the KV
// cache without unit normalization, global-attention layers use NoPE, and every
// layer still applies learned per-head Q/K RMSNorm. Keep separate kernels so the
// established Gemma path and ABI remain unchanged.
// kv_offset2 != 0xFFFFFFFF also writes the K/V rows there (a ring's mirror row).
struct MuseQkvPush {
    unsigned head_dim; float eps; unsigned rope_dim; unsigned position;
    unsigned n_head; unsigned n_kv_head; unsigned kv_offset; unsigned use_rope; unsigned kv_offset2;
};
extern "C" __global__ void muse_norm_qkv(
    const float* q_in, const float* k_in, const float* v_in,
    const float* wq, const float* wk, const float* inv_freq,
    float* q_out, float* k_out, float* v_out, MuseQkvPush pc ZINC_DYN_SMEM_PARAM)
{
    unsigned bx = blockIdx.x;
    unsigned hd = pc.head_dim;
    ZINC_DYN_SMEM(float, sh);

    const float* xt;
    float* yt;
    float* yt2 = nullptr;                               // mirror row, K/V only
    const float* w;
    if (bx < pc.n_head) {
        unsigned head = bx;
        xt = q_in + (size_t)head * hd;
        yt = q_out + (size_t)head * hd;
        w = wq;
    } else if (bx < pc.n_head + pc.n_kv_head) {
        unsigned head = bx - pc.n_head;
        xt = k_in + (size_t)head * hd;
        yt = k_out + (size_t)pc.kv_offset + (size_t)head * hd;
        if (pc.kv_offset2 != 0xFFFFFFFFu) yt2 = k_out + (size_t)pc.kv_offset2 + (size_t)head * hd;
        w = wk;
    } else {
        unsigned head = bx - pc.n_head - pc.n_kv_head;
        xt = v_in + (size_t)head * hd;
        yt = v_out + (size_t)pc.kv_offset + (size_t)head * hd;
        if (pc.kv_offset2 != 0xFFFFFFFFu) yt2 = v_out + (size_t)pc.kv_offset2 + (size_t)head * hd;
        for (unsigned i = threadIdx.x; i < hd; i += blockDim.x) {
            yt[i] = xt[i];
            if (yt2) yt2[i] = xt[i];
        }
        return;
    }

    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < hd; i += blockDim.x) {
        float v = xt[i];
        ss += v * v;
    }
    ss = zinc_block_reduce_sum(ss);
    __shared__ float rms_inv_sh;
    if (threadIdx.x == 0) rms_inv_sh = rsqrtf(ss / (float)hd + pc.eps);
    __syncthreads();
    float rinv = rms_inv_sh;
    for (unsigned i = threadIdx.x; i < hd; i += blockDim.x)
        sh[i] = w[i] * (xt[i] * rinv);
    __syncthreads();

    if (pc.use_rope == 0u) {
        for (unsigned i = threadIdx.x; i < hd; i += blockDim.x) {
            yt[i] = sh[i];
            if (yt2) yt2[i] = sh[i];
        }
        return;
    }
    // Muse/Llama-4 uses normal RoPE: rotate consecutive pairs (2i, 2i+1),
    // unlike Gemma's NEOX half-split layout.
    unsigned pairs = pc.rope_dim >> 1;
    for (unsigned i = threadIdx.x; i < pairs; i += blockDim.x) {
        unsigned i0 = i << 1;
        unsigned i1 = i0 + 1;
        float x0 = sh[i0];
        float x1 = sh[i1];
        float theta = (float)pc.position * inv_freq[i];
        float ct = cosf(theta);
        float st = sinf(theta);
        const float y0 = x0 * ct - x1 * st;
        const float y1 = x0 * st + x1 * ct;
        yt[i0] = y0;
        yt[i1] = y1;
        if (yt2) { yt2[i0] = y0; yt2[i1] = y1; }
    }
    for (unsigned i = pc.rope_dim + threadIdx.x; i < hd; i += blockDim.x) {
        yt[i] = sh[i];
        if (yt2) yt2[i] = sh[i];
    }
}

struct MuseQkvBatchPush {
    unsigned head_dim; float eps; unsigned rope_dim; unsigned base_position;
    unsigned n_head; unsigned n_kv_head; unsigned use_rope;
};
extern "C" __global__ void muse_norm_qkv_batched(
    const float* q_in, const float* k_in, const float* v_in,
    const float* wq, const float* wk, const float* inv_freq,
    float* q_out, float* k_out, float* v_out, MuseQkvBatchPush pc ZINC_DYN_SMEM_PARAM)
{
    unsigned bx = blockIdx.x;
    unsigned t = blockIdx.y;
    unsigned hd = pc.head_dim;
    unsigned q_dim = pc.n_head * hd;
    unsigned kv_dim = pc.n_kv_head * hd;
    ZINC_DYN_SMEM(float, sh);

    const float* xt;
    float* yt;
    const float* w;
    if (bx < pc.n_head) {
        unsigned head = bx;
        xt = q_in + (size_t)t * q_dim + (size_t)head * hd;
        yt = q_out + (size_t)t * q_dim + (size_t)head * hd;
        w = wq;
    } else if (bx < pc.n_head + pc.n_kv_head) {
        unsigned head = bx - pc.n_head;
        xt = k_in + (size_t)t * kv_dim + (size_t)head * hd;
        yt = k_out + (size_t)t * kv_dim + (size_t)head * hd;
        w = wk;
    } else {
        unsigned head = bx - pc.n_head - pc.n_kv_head;
        xt = v_in + (size_t)t * kv_dim + (size_t)head * hd;
        yt = v_out + (size_t)t * kv_dim + (size_t)head * hd;
        for (unsigned i = threadIdx.x; i < hd; i += blockDim.x) yt[i] = xt[i];
        return;
    }

    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < hd; i += blockDim.x) {
        float v = xt[i];
        ss += v * v;
    }
    ss = zinc_block_reduce_sum(ss);
    __shared__ float rms_inv_sh;
    if (threadIdx.x == 0) rms_inv_sh = rsqrtf(ss / (float)hd + pc.eps);
    __syncthreads();
    float rinv = rms_inv_sh;
    for (unsigned i = threadIdx.x; i < hd; i += blockDim.x)
        sh[i] = w[i] * (xt[i] * rinv);
    __syncthreads();

    if (pc.use_rope == 0u) {
        for (unsigned i = threadIdx.x; i < hd; i += blockDim.x) yt[i] = sh[i];
        return;
    }
    unsigned position = pc.base_position + t;
    unsigned pairs = pc.rope_dim >> 1;
    for (unsigned i = threadIdx.x; i < pairs; i += blockDim.x) {
        unsigned i0 = i << 1;
        unsigned i1 = i0 + 1;
        float x0 = sh[i0];
        float x1 = sh[i1];
        float theta = (float)position * inv_freq[i];
        float ct = cosf(theta);
        float st = sinf(theta);
        yt[i0] = x0 * ct - x1 * st;
        yt[i1] = x0 * st + x1 * ct;
    }
    for (unsigned i = pc.rope_dim + threadIdx.x; i < hd; i += blockDim.x) yt[i] = sh[i];
}

// slot_ctx, ring and mirror as in RmsRopeQkvSeqPush; the half mirror uses
// the same rows.
struct MuseQkvSeqPush {
    unsigned head_dim; float eps; unsigned rope_dim;
    unsigned n_head; unsigned n_kv_head; unsigned slot_ctx; unsigned use_rope;
    unsigned write_f16; unsigned ring; unsigned mirror;
};
extern "C" __global__ void muse_norm_qkv_seq(
    const float* q_in, const float* k_in, const float* v_in,
    const float* wq, const float* wk, const float* inv_freq,
    float* q_out, float* k_out, float* v_out,
    half* q_f16, half* k_f16, half* v_f16,
    const unsigned* positions, const unsigned* slots, MuseQkvSeqPush pc ZINC_DYN_SMEM_PARAM)
{
    unsigned bx = blockIdx.x;
    unsigned b = blockIdx.y;
    unsigned hd = pc.head_dim;
    unsigned q_dim = pc.n_head * hd;
    unsigned kv_dim = pc.n_kv_head * hd;
    unsigned pos = positions[b];
    unsigned slot = slots[b];
    size_t kv_base = ((size_t)slot * pc.slot_ctx + zinc_ring_row(pos, pc.ring)) * kv_dim;
    // A mirrored ring writes each K/V row twice, `mirror_off` floats apart.
    const size_t mirror_off = (pc.ring != 0u && pc.mirror != 0u) ? (size_t)pc.ring * kv_dim : 0u;
    ZINC_DYN_SMEM(float, sh);

    const float* xt;
    float* yt;
    half* yt16;
    bool kv = true;
    const float* w;
    if (bx < pc.n_head) {
        unsigned head = bx;
        xt = q_in + (size_t)b * q_dim + (size_t)head * hd;
        yt = q_out + (size_t)b * q_dim + (size_t)head * hd;
        yt16 = q_f16 + (size_t)b * q_dim + (size_t)head * hd;
        kv = false;
        w = wq;
    } else if (bx < pc.n_head + pc.n_kv_head) {
        unsigned head = bx - pc.n_head;
        xt = k_in + (size_t)b * kv_dim + (size_t)head * hd;
        yt = k_out + kv_base + (size_t)head * hd;
        yt16 = k_f16 + kv_base + (size_t)head * hd;
        w = wk;
    } else {
        unsigned head = bx - pc.n_head - pc.n_kv_head;
        xt = v_in + (size_t)b * kv_dim + (size_t)head * hd;
        yt = v_out + kv_base + (size_t)head * hd;
        yt16 = v_f16 + kv_base + (size_t)head * hd;
        for (unsigned i = threadIdx.x; i < hd; i += blockDim.x) {
            const float value = xt[i];
            yt[i] = value;
            if (pc.write_f16 != 0u) yt16[i] = __float2half(value);
            if (mirror_off != 0u) {
                yt[mirror_off + i] = value;
                if (pc.write_f16 != 0u) yt16[mirror_off + i] = __float2half(value);
            }
        }
        return;
    }
    const size_t m_off = kv ? mirror_off : 0u;          // Q rows are never mirrored

    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < hd; i += blockDim.x) {
        float v = xt[i];
        ss += v * v;
    }
    ss = zinc_block_reduce_sum(ss);
    __shared__ float rms_inv_sh;
    if (threadIdx.x == 0) rms_inv_sh = rsqrtf(ss / (float)hd + pc.eps);
    __syncthreads();
    float rinv = rms_inv_sh;
    for (unsigned i = threadIdx.x; i < hd; i += blockDim.x)
        sh[i] = w[i] * (xt[i] * rinv);
    __syncthreads();

    if (pc.use_rope == 0u) {
        for (unsigned i = threadIdx.x; i < hd; i += blockDim.x) {
            const float value = sh[i];
            yt[i] = value;
            if (pc.write_f16 != 0u) yt16[i] = __float2half(value);
            if (m_off != 0u) {
                yt[m_off + i] = value;
                if (pc.write_f16 != 0u) yt16[m_off + i] = __float2half(value);
            }
        }
        return;
    }
    unsigned pairs = pc.rope_dim >> 1;
    for (unsigned i = threadIdx.x; i < pairs; i += blockDim.x) {
        unsigned i0 = i << 1;
        unsigned i1 = i0 + 1;
        float x0 = sh[i0];
        float x1 = sh[i1];
        float theta = (float)pos * inv_freq[i];
        float ct = cosf(theta);
        float st = sinf(theta);
        const float y0 = x0 * ct - x1 * st;
        const float y1 = x0 * st + x1 * ct;
        yt[i0] = y0;
        yt[i1] = y1;
        if (pc.write_f16 != 0u) {
            yt16[i0] = __float2half(y0);
            yt16[i1] = __float2half(y1);
        }
        if (m_off != 0u) {
            yt[m_off + i0] = y0;
            yt[m_off + i1] = y1;
            if (pc.write_f16 != 0u) {
                yt16[m_off + i0] = __float2half(y0);
                yt16[m_off + i1] = __float2half(y1);
            }
        }
    }
    for (unsigned i = pc.rope_dim + threadIdx.x; i < hd; i += blockDim.x) {
        const float value = sh[i];
        yt[i] = value;
        if (pc.write_f16 != 0u) yt16[i] = __float2half(value);
        if (m_off != 0u) {
            yt[m_off + i] = value;
            if (pc.write_f16 != 0u) yt16[m_off + i] = __float2half(value);
        }
    }
}

// Seed the persistent half KV mirror after batched prefill. Decode appends one
// row at a time directly in muse_norm_qkv_seq, so this O(prompt) conversion is
// paid once per request rather than once per generated token.
struct KvF16Push { unsigned N, offset; };
extern "C" __global__ void muse_kv_f32_to_f16(
    const float* k, const float* v, half* k16, half* v16, KvF16Push pc)
{
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pc.N) return;
    const size_t at = (size_t)pc.offset + idx;
    k16[at] = __float2half(k[at]);
    v16[at] = __float2half(v[at]);
}

// ---- Gemma/Muse long-context decode: split-key attention -------------------
// Flash decoding for a layer without a sliding window. Block (kv_head, split,
// b) attends to keys [split * chunk, split * chunk + chunk) of row b's
// sequence, for every query head of the KV head, so each K and V row is read
// once. Row b's sequence is n = seq_len keys in slot 0 (gemma_attention_split)
// or positions[b] + 1 keys in slot slots[b] of slot_ctx rows
// (gemma_attention_split_seq). The block walks its keys in tiles of 32 with an
// online softmax and writes, per query head, head_dim unnormalized
// accumulators, then the running max and sum (row stride head_dim + 2). Block
// = 256 threads; head_dim a multiple of 4 and at most 256 * DPT; at most MAXG
// query heads per KV head. Gemma's global layers: head_dim 512, 8 heads per KV
// head; Muse's: head_dim 128, 16.
struct GemmaSplitPush { unsigned head_dim, n_heads, n_kv_heads, seq_len, slot_ctx, scale_bits, chunk, splits; };
template <unsigned MAXG, unsigned DPT, bool Seq, typename Kv>
__device__ __forceinline__ void zinc_gemma_attention_split(const float* q, const Kv* k, const Kv* v, float* part,
                                                           const unsigned* positions, const unsigned* slots,
                                                           const GemmaSplitPush pc) {
    __shared__ float4 qs[MAXG * 64u * DPT];
    __shared__ float s_p[MAXG][32];
    __shared__ float s_max[MAXG], s_sum[MAXG], s_rescale[MAXG];
    const unsigned kv_head = blockIdx.x, split = blockIdx.y, b = blockIdx.z, tid = threadIdx.x;
    const unsigned lane = tid & 31u, warp = tid >> 5;
    const unsigned hd = pc.head_dim, nd4 = hd >> 2, group = pc.n_heads / pc.n_kv_heads, h0 = kv_head * group;
    const unsigned n = Seq ? positions[b] + 1u : pc.seq_len;
    const unsigned begin = min(n, split * pc.chunk), end = min(n, begin + pc.chunk);
    const size_t kv_stride = (size_t)pc.n_kv_heads * hd;
    const size_t slot_off = Seq ? (size_t)slots[b] * pc.slot_ctx * kv_stride : 0u;
    const float scale = pc.scale_bits != 0u ? __uint_as_float(pc.scale_bits) : rsqrtf((float)hd);
    q += (size_t)b * pc.n_heads * hd;
    part += (size_t)b * pc.n_heads * pc.splits * (hd + 2u);
    for (unsigned i = tid; i < group * nd4; i += blockDim.x) qs[i] = ((const float4*)(q + (size_t)h0 * hd))[i];
    for (unsigned h = tid; h < MAXG; h += blockDim.x) { s_max[h] = -3.4e38f; s_sum[h] = 0.0f; s_rescale[h] = 0.0f; }
    float acc[DPT][MAXG];
    #pragma unroll
    for (unsigned j = 0u; j < DPT; ++j)
        #pragma unroll
        for (unsigned h = 0u; h < MAXG; ++h) acc[j][h] = 0.0f;
    __syncthreads();
    for (unsigned t0 = begin; t0 < end; t0 += 32u) {
        const unsigned count = min(32u, end - t0);
        // A warp per key scores it against every query head of the group. The
        // loop bounds are per warp and the block has no early return, so each
        // lane exchange below runs with the whole warp.
        for (unsigned i = warp; i < count; i += 8u) {
            const size_t ko = slot_off + (size_t)(t0 + i) * kv_stride + (size_t)kv_head * hd;
            float dot[MAXG];
            #pragma unroll
            for (unsigned h = 0u; h < MAXG; ++h) dot[h] = 0.0f;
            for (unsigned d4 = lane; d4 < nd4; d4 += 32u) {
                const float4 kk = zinc_kv_load4(k, ko + 4u * d4);
                #pragma unroll
                for (unsigned h = 0u; h < MAXG; ++h)
                    if (h < group) dot[h] += zinc_float4_dot(qs[h * nd4 + d4], kk);
            }
            #pragma unroll
            for (unsigned h = 0u; h < MAXG; ++h) {
                if (h >= group) break;
                float x = dot[h];
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) x += zinc_shfl_xor(x, o);
                if (lane == 0u) s_p[h][i] = x * scale;
            }
        }
        __syncthreads();
        // Online softmax: warp w owns query heads w, w + 8, ...; lane j the tile's key j.
        for (unsigned h = warp; h < group; h += 8u) {
            const float prev = s_max[h];
            const float x = lane < count ? s_p[h][lane] : -3.4e38f;
            float m = x;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, zinc_shfl_xor(m, o));
            const float next = fmaxf(prev, m);
            const float e = lane < count ? expf(x - next) : 0.0f;
            float sum = e;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += zinc_shfl_xor(sum, o);
            s_p[h][lane] = e;
            if (lane == 0u) {
                const float r = expf(prev - next);
                s_rescale[h] = r;
                s_max[h] = next;
                s_sum[h] = s_sum[h] * r + sum;
            }
        }
        __syncthreads();
        #pragma unroll
        for (unsigned j = 0u; j < DPT; ++j) {
            const unsigned d = tid + 256u * j;
            if (d < hd) {
                const size_t vo = slot_off + (size_t)kv_head * hd + d;
                #pragma unroll
                for (unsigned h = 0u; h < MAXG; ++h) acc[j][h] *= s_rescale[h];
                #pragma unroll 4
                for (unsigned i = 0u; i < count; ++i) {
                    const float vv = zinc_kv_read(v, vo + (size_t)(t0 + i) * kv_stride);
                    #pragma unroll
                    for (unsigned h = 0u; h < MAXG; ++h)
                        if (h < group) acc[j][h] += s_p[h][i] * vv;
                }
            }
        }
        // Finish the V reads before the next tile overwrites s_p.
        __syncthreads();
    }
    #pragma unroll
    for (unsigned h = 0u; h < MAXG; ++h) {
        if (h >= group) break;
        float* out = part + ((size_t)(h0 + h) * pc.splits + split) * (hd + 2u);
        #pragma unroll
        for (unsigned j = 0u; j < DPT; ++j)
            if (tid + 256u * j < hd) out[tid + 256u * j] = acc[j][h];
        if (tid == 0u) { out[hd] = s_max[h]; out[hd + 1u] = s_sum[h]; }
    }
}
// Entry points per (heads per KV head <= 8 with head_dim <= 512) and (<= 16
// with head_dim <= 256), each for an F32 or a Q8 cache.
#define ZINC_GEMMA_SPLIT(name, G, DPT, Kv)                                                              \
    extern "C" __global__ void name(const float* q, const Kv* k, const Kv* v, float* part,             \
                                    GemmaSplitPush pc) {                                                \
        zinc_gemma_attention_split<G, DPT, false, Kv>(q, k, v, part, nullptr, nullptr, pc);            \
    }                                                                                                   \
    extern "C" __global__ void name##_seq(const float* q, const Kv* k, const Kv* v, float* part,       \
                                          const unsigned* positions, const unsigned* slots,             \
                                          GemmaSplitPush pc) {                                          \
        zinc_gemma_attention_split<G, DPT, true, Kv>(q, k, v, part, positions, slots, pc);             \
    }
ZINC_GEMMA_SPLIT(gemma_attention_split_g8, 8u, 2u, float)
ZINC_GEMMA_SPLIT(gemma_attention_split_g16, 16u, 1u, float)
ZINC_GEMMA_SPLIT(gemma_attention_split_g8_q8kv, 8u, 2u, ZincKvQ8)
ZINC_GEMMA_SPLIT(gemma_attention_split_g16_q8kv, 16u, 1u, ZincKvQ8)
#undef ZINC_GEMMA_SPLIT

// Merge row b's split partials for each query head: grid = (n_heads, rows),
// block = 256, splits <= 256. Row b uses ceil(n / chunk) of its `splits`
// partials, n as in zinc_gemma_attention_split.
template <bool Seq>
__device__ __forceinline__ void zinc_gemma_attention_split_combine(const float* part, float* out,
                                                                   const unsigned* positions, const GemmaSplitPush pc) {
    __shared__ float s_w[256], s_l[256];
    const unsigned head = blockIdx.x, b = blockIdx.y, tid = threadIdx.x, hd = pc.head_dim, row = hd + 2u;
    const unsigned n = Seq ? positions[b] + 1u : pc.seq_len;
    const unsigned used = min(pc.splits, (n + pc.chunk - 1u) / pc.chunk);
    const float* ph = part + ((size_t)b * pc.n_heads + head) * pc.splits * row;
    if (tid < used) s_w[tid] = ph[(size_t)tid * row + hd];
    __syncthreads();
    float m = -3.4e38f;
    for (unsigned s = 0; s < used; ++s) m = fmaxf(m, s_w[s]);
    __syncthreads();
    if (tid < used) {
        const float w = expf(s_w[tid] - m);
        s_l[tid] = ph[(size_t)tid * row + hd + 1u] * w;
        s_w[tid] = w;
    }
    __syncthreads();
    float sum = 0.0f;
    for (unsigned s = 0; s < used; ++s) sum += s_l[s];
    for (unsigned d = tid; d < hd; d += blockDim.x) {
        float a[4] = {};
        unsigned s = 0;
        for (; s + 4u <= used; s += 4u) {
            #pragma unroll
            for (unsigned j = 0u; j < 4u; ++j) a[j] += s_w[s + j] * ph[(size_t)(s + j) * row + d];
        }
        for (; s < used; ++s) a[0] += s_w[s] * ph[(size_t)s * row + d];
        const float acc = (a[0] + a[2]) + (a[1] + a[3]);
        out[((size_t)b * pc.n_heads + head) * hd + d] = sum > 0.0f ? acc / sum : 0.0f;
    }
}
extern "C" __global__ void gemma_attention_split_combine(const float* part, float* out, GemmaSplitPush pc) {
    zinc_gemma_attention_split_combine<false>(part, out, nullptr, pc);
}
extern "C" __global__ void gemma_attention_split_combine_seq(const float* part, float* out,
                                                             const unsigned* positions, GemmaSplitPush pc) {
    zinc_gemma_attention_split_combine<true>(part, out, positions, pc);
}

// Quantize each decode row's staged K and V into a Q8 cache (Gemma/Muse
// global layers past 131,072 positions): row b's values, staged in row
// slots[b] of k/v ([*, kv_dim] floats), go to row positions[b] of slot
// slots[b] (slot_ctx rows a slot). grid = (ceil(kv_dim / 256), rows), block =
// 256: a warp per 32-value block, as kv_cache_write_q8.
struct GemmaKvQ8RowsPush { unsigned kv_dim, slot_ctx; };
extern "C" __global__ void gemma_kv_q8_store_seq(const float* k, ZincKvQ8* kd, const float* v, ZincKvQ8* vd,
                                                 const unsigned* positions, const unsigned* slots,
                                                 GemmaKvQ8RowsPush pc) {
    const unsigned block = blockIdx.x * (blockDim.x / 32u) + threadIdx.x / 32u;
    const unsigned b = blockIdx.y;
    if (block * 32u >= pc.kv_dim) return;
    const size_t source = (size_t)slots[b] * pc.kv_dim + block * 32u;
    const size_t target = ((size_t)slots[b] * pc.slot_ctx + positions[b]) * (pc.kv_dim / 32u) + block;
    zinc_kv_quantize(k + source, kd + target);
    zinc_kv_quantize(v + source, vd + target);
}

// Store a prefill chunk's K/V rows, staged token-major ([rows, kv_dim]; row r
// is position first + r), into one slot of a sliding layer's ring: position p
// goes to row p % ring, and also to row p % ring + ring when the ring is
// mirrored. grid = (ceil(kv_dim / 256), rows), block = 256.
struct GemmaKvRingStorePush { unsigned kv_dim, rows, first, ring, mirror, slot_rows, slot; };
extern "C" __global__ void gemma_kv_ring_store(const float* k_stage, const float* v_stage,
                                               float* k_ring, float* v_ring, GemmaKvRingStorePush pc) {
    const unsigned r = blockIdx.y;
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= pc.rows || c >= pc.kv_dim) return;
    const size_t src = (size_t)r * pc.kv_dim + c;
    const size_t dst = ((size_t)pc.slot * pc.slot_rows + (pc.first + r) % pc.ring) * pc.kv_dim + c;
    const float kv_k = k_stage[src], kv_v = v_stage[src];
    k_ring[dst] = kv_k;
    v_ring[dst] = kv_v;
    if (pc.mirror != 0u) {
        const size_t m = dst + (size_t)pc.ring * pc.kv_dim;
        k_ring[m] = kv_k;
        v_ring[m] = kv_v;
    }
}

// ---- geglu (gemma FFN activation: gelu(gate) * up) -------------------------
// Matches ggml LLM_FFN_GELU (tanh approximation). gemma norm weights already
// carry the +1 offset (baked at GGUF conversion), so the surrounding norms use
// the standard rms_norm kernel.
extern "C" __global__ void geglu(const float* gate, const float* up, float* y, SwigluPush pc) {
    unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pc.N) return;
    const float k = 0.7978845608028654f; // sqrt(2/pi)
    float g = gate[idx];
    float gelu = 0.5f * g * (1.0f + tanhf(k * (g + 0.044715f * g * g * g)));
    y[idx] = gelu * up[idx];
}

// ---- scalar_mul (gemma per-layer output scale) ----------------------------
// a[i] *= s[0]. s is a device [1] buffer (blk.N.layer_output_scale.weight).
struct ScalarMulPush { unsigned N; };
extern "C" __global__ void scalar_mul(float* a, const float* s, ScalarMulPush pc) {
    unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pc.N) return;
    a[idx] *= s[0];
}

// ---- mul_vec_scaled (gemma4 MoE router pre-scale) --------------------------
// a[i] = a[i] * b[i] * scale. The gemma4 MoE router computes its logits from a
// plain-RMS-normed residual scaled by 1/sqrt(n_embd) and a per-channel weight
// (ffn_gate_inp.scale) before the gate projection.
struct MulVecPush { unsigned N; float scale; };
extern "C" __global__ void mul_vec_scaled(float* a, const float* b, MulVecPush pc) {
    unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pc.N) return;
    a[idx] = a[idx] * b[idx] * pc.scale;
}

// ---- mul_vec_scaled_batched (gemma4-MoE prefill router pre-scale, all T) ----
// a[t*row + i] = a[t*row + i] * b[i] * scale over all T token rows. The per-channel
// weight b (ffn_gate_inp.scale, length `row`=n_embd) is broadcast across tokens;
// element math is byte-for-byte mul_vec_scaled's (a*b*scale). Used by routerBatched.
struct MulVecBatchPush { unsigned row; unsigned total; float scale; };
extern "C" __global__ void mul_vec_scaled_batched(float* a, const float* b, MulVecBatchPush pc) {
    unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pc.total) return;
    a[idx] = a[idx] * b[idx % pc.row] * pc.scale;
}

// ---- zero_vec --------------------------------------------------------------
// a[i] = 0. Clears the MoE combine accumulator before moe_weighted_acc (which
// is a += kernel).
struct ZeroPush { unsigned N; };
extern "C" __global__ void zero_vec(float* a, ZeroPush pc) {
    unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pc.N) return;
    a[idx] = 0.0f;
}

// zero_vec over up to 16 buffers in one launch (a request's recurrent-state
// reset): buffer j = blockIdx.y < count holds n_even floats for even j and
// n_odd for odd j, both multiples of 4. grid = (blocks, count), block = 256.
struct ZeroManyPush { unsigned n_even, n_odd, count; };
extern "C" __global__ void zero_vec_many(float* a0, float* a1, float* a2, float* a3, float* a4, float* a5, float* a6, float* a7,
                                         float* a8, float* a9, float* a10, float* a11, float* a12, float* a13, float* a14, float* a15,
                                         ZeroManyPush pc) {
    const unsigned j = blockIdx.y;
    if (j >= pc.count) return;
    float* const ptrs[16] = { a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15 };
    float4* a = (float4*)ptrs[j];
    const unsigned n4 = ((j & 1u) ? pc.n_odd : pc.n_even) / 4u;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x)
        a[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

// ---- gemma_attention (decode: softmax(scale*QK^T)V, GQA, sliding window) ----
// One block per query head. Causal + optional sliding-window mask: with window
// W>0 only the last W keys are attended (gemma4 SWA layers, W=1024). window==0
// is full attention. No attention sink. kq_scale is gemma's f_attention_scale
// (1.0); scale_bits==0 falls back to 1/sqrt(head_dim). KV cache layout matches
// kv_cache_write: contiguous [seq_len, n_kv_heads, head_dim].
// Sliding layers may keep only a ring of positions (forward_cuda_gemma.zig
// `swa_ring`): with ring != 0, position i lives in row i % ring. Scores are
// stored relative to the window start, so shared memory holds at most the
// attended span; the reduction order is the same as with absolute indexing.
struct GemmaAttnPush { unsigned head_dim, n_heads, n_kv_heads, seq_len, scale_bits, window, ring; };
extern "C" __global__ void gemma_attention(const float* q, const float* k, const float* v,
                                           float* out, GemmaAttnPush pc ZINC_DYN_SMEM_PARAM) {
    ZINC_DYN_SMEM(float, s_scores);           // size = attended span (seq_len - start) floats
    __shared__ float s_m, s_inv;
    unsigned head = blockIdx.x;
    unsigned tid = threadIdx.x;
    unsigned hd = pc.head_dim;
    unsigned kv_head = head / (pc.n_heads / pc.n_kv_heads);
    const float* qh = q + (size_t)head * hd;
    float scale = pc.scale_bits != 0u ? __uint_as_float(pc.scale_bits) : rsqrtf((float)hd);

    // sliding-window start: decode query is the last position (seq_len-1).
    unsigned start = 0;
    if (pc.window != 0u && pc.seq_len > pc.window) start = pc.seq_len - pc.window;

    // Pass 1: scores = scale * (q . k_i), track max.
    float lmax = -3.4e38f;
    for (unsigned i = start + tid; i < pc.seq_len; i += blockDim.x) {
        const float* ki = k + ((size_t)zinc_ring_row(i, pc.ring) * pc.n_kv_heads + kv_head) * hd;
        float dot = 0.0f;
        for (unsigned d = 0; d < hd; d++) dot += qh[d] * ki[d];
        float score = dot * scale;
        s_scores[i - start] = score;
        lmax = fmaxf(lmax, score);
    }
    lmax = zinc_block_reduce_max(lmax);
    if (tid == 0) s_m = lmax;
    __syncthreads();
    float m = s_m;

    // Pass 2: e_i = exp(score_i - m), sum.
    float lsum = 0.0f;
    for (unsigned i = start + tid; i < pc.seq_len; i += blockDim.x) {
        float e = expf(s_scores[i - start] - m);
        s_scores[i - start] = e;
        lsum += e;
    }
    lsum = zinc_block_reduce_sum(lsum);
    if (tid == 0) s_inv = (lsum > 0.0f) ? 1.0f / lsum : 0.0f;
    __syncthreads();
    float inv = s_inv;

    // Pass 3: out[d] = (sum_i e_i * V[i,d]) * inv.
    for (unsigned d = tid; d < hd; d += blockDim.x) {
        float acc = 0.0f;
        zinc_ring_runs(start, pc.seq_len, pc.ring, [&](unsigned i, unsigned row) {
            acc += s_scores[i - start] * v[((size_t)row * pc.n_kv_heads + kv_head) * hd + d];
        });
        out[(size_t)head * hd + d] = acc * inv;
    }
}

extern "C" __global__ void gemma_attention_v2_decode(
    const float* q, const float* k, const float* v, float* out,
    GemmaAttnPush pc ZINC_DYN_SMEM_PARAM) {
    ZINC_DYN_SMEM(float, s_scores);
    __shared__ float s_q[512];
    __shared__ float s_m, s_inv;
    const unsigned head = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned hd = pc.head_dim;
    const unsigned kv_head = head / (pc.n_heads / pc.n_kv_heads);
    const size_t kv_dim = (size_t)pc.n_kv_heads * hd;
    const float* qh = q + (size_t)head * hd;
    const float scale = pc.scale_bits != 0u ? __uint_as_float(pc.scale_bits) : rsqrtf((float)hd);

    unsigned start = 0u;
    if (pc.window != 0u && pc.seq_len > pc.window) start = pc.seq_len - pc.window;
    for (unsigned d = tid; d < hd; d += blockDim.x) s_q[d] = qh[d];
    __syncthreads();

    for (unsigned i = start + warp; i < pc.seq_len; i += 8u) {
        const float* ki = k + (size_t)zinc_ring_row(i, pc.ring) * kv_dim + (size_t)kv_head * hd;
        float dot = 0.0f;
        for (unsigned d = lane; d < hd; d += 32u) dot += s_q[d] * ki[d];
        dot = zinc_warp_reduce_sum(dot);
        if (lane == 0u) s_scores[i - start] = dot * scale;
    }
    __syncthreads();

    float lmax = -3.4e38f;
    for (unsigned i = start + tid; i < pc.seq_len; i += blockDim.x)
        lmax = fmaxf(lmax, s_scores[i - start]);
    lmax = zinc_block_reduce_max(lmax);
    if (tid == 0u) s_m = lmax;
    __syncthreads();

    float lsum = 0.0f;
    for (unsigned i = start + tid; i < pc.seq_len; i += blockDim.x) {
        const float e = expf(s_scores[i - start] - s_m);
        s_scores[i - start] = e;
        lsum += e;
    }
    lsum = zinc_block_reduce_sum(lsum);
    if (tid == 0u) s_inv = lsum > 0.0f ? 1.0f / lsum : 0.0f;
    __syncthreads();

    for (unsigned d = tid; d < hd; d += blockDim.x) {
        float acc = 0.0f;
        zinc_ring_runs(start, pc.seq_len, pc.ring, [&](unsigned i, unsigned row) {
            acc += s_scores[i - start] * v[(size_t)row * kv_dim + (size_t)kv_head * hd + d];
        });
        out[(size_t)head * hd + d] = acc * s_inv;
    }
}

// Exact two-query-per-KV-head decode. Gemma 4 26B maps two adjacent query
// heads to each KV head; computing that pair in one workgroup halves K/V cache
// traffic while retaining each query head's serial dot and softmax reductions.
extern "C" __global__ void gemma_attention_gqa2(
    const float* q, const float* k, const float* v, float* out,
    GemmaAttnPush pc ZINC_DYN_SMEM_PARAM) {
    ZINC_DYN_SMEM(float, scores);              // 2 x attended span floats
    __shared__ float s_m0, s_m1, s_inv0, s_inv1;
    const unsigned kv_head = blockIdx.x;
    const unsigned head0 = kv_head * 2u;
    const unsigned head1 = head0 + 1u;
    const unsigned tid = threadIdx.x;
    const unsigned hd = pc.head_dim;
    const size_t kv_dim = (size_t)pc.n_kv_heads * hd;
    const float* q0 = q + (size_t)head0 * hd;
    const float* q1 = q + (size_t)head1 * hd;
    const float scale = pc.scale_bits != 0u ? __uint_as_float(pc.scale_bits) : rsqrtf((float)hd);

    unsigned start = 0u;
    if (pc.window != 0u && pc.seq_len > pc.window) start = pc.seq_len - pc.window;
    // Both heads' scores, relative to the window start.
    float* scores0 = scores;
    float* scores1 = scores + (pc.seq_len - start);

    float lmax0 = -3.4e38f;
    float lmax1 = -3.4e38f;
    for (unsigned i = start + tid; i < pc.seq_len; i += blockDim.x) {
        const float* ki = k + (size_t)zinc_ring_row(i, pc.ring) * kv_dim + (size_t)kv_head * hd;
        float dot0 = 0.0f;
        float dot1 = 0.0f;
        for (unsigned d = 0u; d < hd; ++d) {
            const float kval = ki[d];
            dot0 += q0[d] * kval;
            dot1 += q1[d] * kval;
        }
        const float score0 = dot0 * scale;
        const float score1 = dot1 * scale;
        scores0[i - start] = score0;
        scores1[i - start] = score1;
        lmax0 = fmaxf(lmax0, score0);
        lmax1 = fmaxf(lmax1, score1);
    }
    // Each reduction reuses one shared array: the barrier keeps the second
    // call's writes behind the first call's reads in warp 0.
    lmax0 = zinc_block_reduce_max(lmax0);
    __syncthreads();
    lmax1 = zinc_block_reduce_max(lmax1);
    if (tid == 0u) {
        s_m0 = lmax0;
        s_m1 = lmax1;
    }
    __syncthreads();

    float lsum0 = 0.0f;
    float lsum1 = 0.0f;
    for (unsigned i = start + tid; i < pc.seq_len; i += blockDim.x) {
        const float e0 = expf(scores0[i - start] - s_m0);
        const float e1 = expf(scores1[i - start] - s_m1);
        scores0[i - start] = e0;
        scores1[i - start] = e1;
        lsum0 += e0;
        lsum1 += e1;
    }
    lsum0 = zinc_block_reduce_sum(lsum0);
    __syncthreads();
    lsum1 = zinc_block_reduce_sum(lsum1);
    if (tid == 0u) {
        s_inv0 = lsum0 > 0.0f ? 1.0f / lsum0 : 0.0f;
        s_inv1 = lsum1 > 0.0f ? 1.0f / lsum1 : 0.0f;
    }
    __syncthreads();

    for (unsigned d = tid; d < hd; d += blockDim.x) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        zinc_ring_runs(start, pc.seq_len, pc.ring, [&](unsigned i, unsigned row) {
            const float vv = v[(size_t)row * kv_dim + (size_t)kv_head * hd + d];
            acc0 += scores0[i - start] * vv;
            acc1 += scores1[i - start] * vv;
        });
        out[(size_t)head0 * hd + d] = acc0 * s_inv0;
        out[(size_t)head1 * hd + d] = acc1 * s_inv1;
    }
}

// ---- gemma_attention_batched (Effort 24: batched prefill, gemma SWA/full) ----
// Batched twin of gemma_attention: prefill runs all T prompt queries at once.
// block (head=blockIdx.x, t=blockIdx.y) computes attention for query position t,
// head h, causally masked to keys [0..t] with the SAME optional sliding-window
// mask as gemma_attention (window>0 → last `window` keys). Q is token-major
// [T, n_heads, head_dim] (post norm+RoPE in b.q); K/V are the prompt region of the
// KV cache [T, n_kv_heads, head_dim] (positions 0..T-1, written per token). out is
// token-major [T, n_heads, head_dim]. No sink (gemma). Math/reduction order are
// byte-for-byte identical to gemma_attention with seq_len=t+1 → bit-identical out.
struct GemmaAttnBatchPush { unsigned head_dim, n_heads, n_kv_heads, T, scale_bits, window; };
extern "C" __global__ void gemma_attention_batched(const float* q, const float* k, const float* v,
                                                   float* out, GemmaAttnBatchPush pc ZINC_DYN_SMEM_PARAM) {
    ZINC_DYN_SMEM(float, s_scores);           // the longest attended span: min(T, window) floats (T without a window)
    __shared__ float s_m, s_inv;
    unsigned head = blockIdx.x;
    unsigned t = blockIdx.y;                       // query position
    if (t >= pc.T) return;
    unsigned seq_len = t + 1u;                     // causal: query t attends keys [0..t]
    unsigned tid = threadIdx.x;
    unsigned hd = pc.head_dim;
    unsigned kv_head = head / (pc.n_heads / pc.n_kv_heads);
    const float* qh = q + ((size_t)t * pc.n_heads + head) * hd;   // query t, head h
    float scale = pc.scale_bits != 0u ? __uint_as_float(pc.scale_bits) : rsqrtf((float)hd);

    // sliding-window start: identical to gemma_attention for this query's seq_len.
    unsigned start = 0;
    if (pc.window != 0u && seq_len > pc.window) start = seq_len - pc.window;

    // Pass 1: scores = scale * (q . k_i), track max.
    float lmax = -3.4e38f;
    for (unsigned i = start + tid; i < seq_len; i += blockDim.x) {
        const float* ki = k + ((size_t)i * pc.n_kv_heads + kv_head) * hd;
        float dot = 0.0f;
        for (unsigned d = 0; d < hd; d++) dot += qh[d] * ki[d];
        float score = dot * scale;
        s_scores[i - start] = score;
        lmax = fmaxf(lmax, score);
    }
    lmax = zinc_block_reduce_max(lmax);
    if (tid == 0) s_m = lmax;
    __syncthreads();
    float m = s_m;

    // Pass 2: e_i = exp(score_i - m), sum.
    float lsum = 0.0f;
    for (unsigned i = start + tid; i < seq_len; i += blockDim.x) {
        float e = expf(s_scores[i - start] - m);
        s_scores[i - start] = e;
        lsum += e;
    }
    lsum = zinc_block_reduce_sum(lsum);
    if (tid == 0) s_inv = (lsum > 0.0f) ? 1.0f / lsum : 0.0f;
    __syncthreads();
    float inv = s_inv;

    // Pass 3: out[t,head,d] = (sum_i e_i * V[i,d]) * inv.
    for (unsigned d = tid; d < hd; d += blockDim.x) {
        float acc = 0.0f;
        for (unsigned i = start; i < seq_len; i++)
            acc += s_scores[i - start] * v[((size_t)i * pc.n_kv_heads + kv_head) * hd + d];
        out[((size_t)t * pc.n_heads + head) * hd + d] = acc * inv;
    }
}

// ---- gemma_attention_batched_v2 — coalesced prefill attention ----------------
// Same 3-pass softmax math as gemma_attention_batched, but pass 1 (scores) is
// WARP-PER-KEY: the 32 lanes of a warp cooperate on ONE key's head_dim dot
// product, reading CONTIGUOUS ki[lane], ki[lane+32], ... (one coalesced 128B
// transaction) instead of the naive thread-per-key layout (256 threads reading
// 256 keys strided by kv_stride => 32 separate transactions per element). Query
// row staged once in shared. NOT bit-identical (warp-tree reduction reorders the
// FMA sum vs the naive serial dot) — token-tolerance gate. Pass 2/3 unchanged.
// Dynamic shared = (min(T, window) + head_dim) floats. Opt-in ZINC_ATTN_V2.
extern "C" __global__ void gemma_attention_batched_v2(const float* q, const float* k, const float* v,
                                                      float* out, GemmaAttnBatchPush pc ZINC_DYN_SMEM_PARAM) {
    ZINC_DYN_SMEM(float, smem);
    // Scores relative to the window start: the longest span is min(T, window).
    const unsigned span = (pc.window != 0u && pc.T > pc.window) ? pc.window : pc.T;
    float* s_scores = smem;               // [span]
    float* qsh = smem + span;             // [head_dim]
    __shared__ float s_m, s_inv;
    unsigned head = blockIdx.x;
    unsigned t = blockIdx.y;
    if (t >= pc.T) return;
    unsigned seq_len = t + 1u;
    unsigned tid = threadIdx.x, hd = pc.head_dim, nthr = blockDim.x;
    unsigned kv_head = head / (pc.n_heads / pc.n_kv_heads);
    const float* qh = q + ((size_t)t * pc.n_heads + head) * hd;
    float scale = pc.scale_bits != 0u ? __uint_as_float(pc.scale_bits) : rsqrtf((float)hd);
    unsigned start = 0;
    if (pc.window != 0u && seq_len > pc.window) start = seq_len - pc.window;

    for (unsigned d = tid; d < hd; d += nthr) qsh[d] = qh[d];
    __syncthreads();

    // Pass 1: warp-per-key coalesced dot -> s_scores[i - start].
    unsigned warp = tid >> 5, lane = tid & 31u, nwarp = nthr >> 5;
    for (unsigned i = start + warp; i < seq_len; i += nwarp) {
        const float* ki = k + ((size_t)i * pc.n_kv_heads + kv_head) * hd;
        float p = 0.0f;
        for (unsigned d = lane; d < hd; d += 32u) p += qsh[d] * ki[d];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) p += __shfl_down_sync(0xffffffffu, p, o);
        if (lane == 0u) s_scores[i - start] = p * scale;
    }
    __syncthreads();

    // Pass 1b: block max.
    float lmax = -3.4e38f;
    for (unsigned i = start + tid; i < seq_len; i += nthr) lmax = fmaxf(lmax, s_scores[i - start]);
    lmax = zinc_block_reduce_max(lmax);
    if (tid == 0) s_m = lmax;
    __syncthreads();
    float mval = s_m;

    // Pass 2: exp + sum.
    float lsum = 0.0f;
    for (unsigned i = start + tid; i < seq_len; i += nthr) {
        float e = expf(s_scores[i - start] - mval);
        s_scores[i - start] = e;
        lsum += e;
    }
    lsum = zinc_block_reduce_sum(lsum);
    if (tid == 0) s_inv = (lsum > 0.0f) ? 1.0f / lsum : 0.0f;
    __syncthreads();
    float inv = s_inv;

    // Pass 3: out[t,head,d] = (sum_i e_i * V[i,d]) * inv  (coalesced, unchanged).
    for (unsigned d = tid; d < hd; d += nthr) {
        float acc = 0.0f;
        for (unsigned i = start; i < seq_len; i++)
            acc += s_scores[i - start] * v[((size_t)i * pc.n_kv_heads + kv_head) * hd + d];
        out[((size_t)t * pc.n_heads + head) * hd + d] = acc * inv;
    }
}

// ---- gemma_attention_batched_seq (Effort 28 1c: batched request DECODE) ------
// Batched twin of gemma_attention for DECODE: B independent sequences, each at
// its OWN position over its OWN KV slot, in ONE launch. block (head=blockIdx.x,
// b=blockIdx.y) computes attention for sequence b's single decode query, head h,
// causally masked to its slot's keys [0..positions[b]] with the same optional
// sliding-window mask. Q is token-major [B, n_heads, head_dim] (b.q, post
// norm+RoPE). K/V are the slot KV buffers [n_slots*slot_ctx, n_kv_heads, head_dim];
// sequence b reads slot slots[b] at base (slot*slot_ctx)*kv_dim. out is token-major
// [B, n_heads, head_dim]. Math/reduction order are byte-for-byte identical to
// gemma_attention against an aliased slot with seq_len=positions[b]+1 → the
// batched output equals the per-row looped form bit-for-bit.
// slot_ctx is the rows one slot holds; with ring != 0 (a sliding layer's ring,
// see gemma_attention) position i is row i % ring. A chunked prefill passes
// the chunk's own K/V rows staged token-major: positions >= stage_base read
// row (i - stage_base) of k_stage/v_stage, earlier ones the cache (stage_base
// 0xFFFFFFFF: no staging). Shared memory holds the longest attended span.
struct GemmaAttnSlotPush { unsigned head_dim, n_heads, n_kv_heads, slot_ctx, scale_bits, window, ring, stage_base; };
extern "C" __global__ void gemma_attention_batched_seq(
    const float* q, const float* k, const float* v, float* out,
    const unsigned* positions, const unsigned* slots, const float* k_stage, const float* v_stage,
    GemmaAttnSlotPush pc ZINC_DYN_SMEM_PARAM) {
    ZINC_DYN_SMEM(float, s_scores);           // size = longest attended span floats
    __shared__ float s_m, s_inv;
    unsigned head = blockIdx.x;
    unsigned b = blockIdx.y;
    unsigned pos = positions[b];
    unsigned slot = slots[b];
    unsigned seq_len = pos + 1u;                   // causal: attend keys [0..pos]
    unsigned tid = threadIdx.x;
    unsigned hd = pc.head_dim;
    unsigned kv_head = head / (pc.n_heads / pc.n_kv_heads);
    size_t kv_dim = (size_t)pc.n_kv_heads * hd;
    size_t slot_off = (size_t)slot * pc.slot_ctx * kv_dim;
    const float* qh = q + ((size_t)b * pc.n_heads + head) * hd;   // seq b, head h
    const float* kbase = k + slot_off;
    const float* vbase = v + slot_off;
    float scale = pc.scale_bits != 0u ? __uint_as_float(pc.scale_bits) : rsqrtf((float)hd);

    unsigned start = 0;
    if (pc.window != 0u && seq_len > pc.window) start = seq_len - pc.window;

    // Pass 1: scores = scale * (q . k_i), track max.
    float lmax = -3.4e38f;
    for (unsigned i = start + tid; i < seq_len; i += blockDim.x) {
        const float* ki = (i >= pc.stage_base ? k_stage + (size_t)(i - pc.stage_base) * kv_dim
                                               : kbase + (size_t)zinc_ring_row(i, pc.ring) * kv_dim) + (size_t)kv_head * hd;
        float dot = 0.0f;
        for (unsigned d = 0; d < hd; d++) dot += qh[d] * ki[d];
        float score = dot * scale;
        s_scores[i - start] = score;
        lmax = fmaxf(lmax, score);
    }
    lmax = zinc_block_reduce_max(lmax);
    if (tid == 0) s_m = lmax;
    __syncthreads();
    float m = s_m;

    // Pass 2: e_i = exp(score_i - m), sum.
    float lsum = 0.0f;
    for (unsigned i = start + tid; i < seq_len; i += blockDim.x) {
        float e = expf(s_scores[i - start] - m);
        s_scores[i - start] = e;
        lsum += e;
    }
    lsum = zinc_block_reduce_sum(lsum);
    if (tid == 0) s_inv = (lsum > 0.0f) ? 1.0f / lsum : 0.0f;
    __syncthreads();
    float inv = s_inv;

    // Pass 3: out[b,head,d] = (sum_i e_i * V[i,d]) * inv.
    const unsigned staged = max(start, min(seq_len, pc.stage_base));  // first staged position
    for (unsigned d = tid; d < hd; d += blockDim.x) {
        float acc = 0.0f;
        zinc_ring_runs(start, staged, pc.ring, [&](unsigned i, unsigned row) {
            acc += s_scores[i - start] * vbase[(size_t)row * kv_dim + (size_t)kv_head * hd + d];
        });
        for (unsigned i = staged; i < seq_len; i++)
            acc += s_scores[i - start] * v_stage[(size_t)(i - pc.stage_base) * kv_dim + (size_t)kv_head * hd + d];
        out[((size_t)b * pc.n_heads + head) * hd + d] = acc * inv;
    }
}

// Coalesced decode attention. Eight wave32 warps cooperate on eight keys at a
// time, so head_dim=512 K rows are read in contiguous cache lines instead of
// the naive thread-per-key kernel's widely strided loads. The softmax and V
// accumulation retain the existing block reduction and output order.
extern "C" __global__ void gemma_attention_batched_seq_v2(
    const float* q, const float* k, const float* v, float* out,
    const unsigned* positions, const unsigned* slots, const float* k_stage, const float* v_stage,
    GemmaAttnSlotPush pc ZINC_DYN_SMEM_PARAM) {
    ZINC_DYN_SMEM(float, s_scores);
    __shared__ float s_q[512];
    __shared__ float s_m, s_inv;
    const unsigned head = blockIdx.x;
    const unsigned b = blockIdx.y;
    const unsigned pos = positions[b];
    const unsigned slot = slots[b];
    const unsigned seq_len = pos + 1u;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned hd = pc.head_dim;
    const unsigned kv_head = head / (pc.n_heads / pc.n_kv_heads);
    const size_t kv_dim = (size_t)pc.n_kv_heads * hd;
    const size_t slot_off = (size_t)slot * pc.slot_ctx * kv_dim;
    const float* qh = q + ((size_t)b * pc.n_heads + head) * hd;
    const float* kbase = k + slot_off;
    const float* vbase = v + slot_off;
    const float scale = pc.scale_bits != 0u ? __uint_as_float(pc.scale_bits) : rsqrtf((float)hd);

    unsigned start = 0u;
    if (pc.window != 0u && seq_len > pc.window) start = seq_len - pc.window;

    for (unsigned d = tid; d < hd; d += blockDim.x) s_q[d] = qh[d];
    __syncthreads();

    for (unsigned i = start + warp; i < seq_len; i += 8u) {
        const float* ki = (i >= pc.stage_base ? k_stage + (size_t)(i - pc.stage_base) * kv_dim
                                               : kbase + (size_t)zinc_ring_row(i, pc.ring) * kv_dim) + (size_t)kv_head * hd;
        float dot = 0.0f;
        for (unsigned d = lane; d < hd; d += 32u) dot += s_q[d] * ki[d];
        dot = zinc_warp_reduce_sum(dot);
        if (lane == 0u) s_scores[i - start] = dot * scale;
    }
    __syncthreads();

    float lmax = -3.4e38f;
    for (unsigned i = start + tid; i < seq_len; i += blockDim.x)
        lmax = fmaxf(lmax, s_scores[i - start]);
    lmax = zinc_block_reduce_max(lmax);
    if (tid == 0u) s_m = lmax;
    __syncthreads();

    float lsum = 0.0f;
    for (unsigned i = start + tid; i < seq_len; i += blockDim.x) {
        const float e = expf(s_scores[i - start] - s_m);
        s_scores[i - start] = e;
        lsum += e;
    }
    lsum = zinc_block_reduce_sum(lsum);
    if (tid == 0u) s_inv = lsum > 0.0f ? 1.0f / lsum : 0.0f;
    __syncthreads();

    const unsigned staged = max(start, min(seq_len, pc.stage_base));  // first staged position
    for (unsigned d = tid; d < hd; d += blockDim.x) {
        float acc = 0.0f;
        zinc_ring_runs(start, staged, pc.ring, [&](unsigned i, unsigned row) {
            acc += s_scores[i - start] * vbase[(size_t)row * kv_dim + (size_t)kv_head * hd + d];
        });
        for (unsigned i = staged; i < seq_len; ++i)
            acc += s_scores[i - start] * v_stage[(size_t)(i - pc.stage_base) * kv_dim + (size_t)kv_head * hd + d];
        out[((size_t)b * pc.n_heads + head) * hd + d] = acc * s_inv;
    }
}

// Softmax for the grouped-BLAS Muse decode path. hipBLAS writes one contiguous
// score row per query head; normalize and downcast those rows for the fp16
// probability GEMM. The score scale is applied here so both GEMMs stay plain.
struct MuseAttnSoftmaxPush { unsigned seq_len, stride, n_heads, scale_bits; };
extern "C" __global__ void muse_attention_softmax_inplace(float* scores, half* probs, MuseAttnSoftmaxPush pc) {
    const unsigned head = blockIdx.x;
    if (head >= pc.n_heads) return;
    const unsigned tid = threadIdx.x;
    float* row = scores + (size_t)head * pc.stride;
    const float scale = __uint_as_float(pc.scale_bits);

    float lmax = -3.4e38f;
    for (unsigned i = tid; i < pc.seq_len; i += blockDim.x)
        lmax = fmaxf(lmax, row[i] * scale);
    lmax = zinc_block_reduce_max(lmax);
    __shared__ float s_max, s_inv;
    if (tid == 0u) s_max = lmax;
    __syncthreads();

    float lsum = 0.0f;
    for (unsigned i = tid; i < pc.seq_len; i += blockDim.x) {
        const float e = expf(row[i] * scale - s_max);
        row[i] = e;
        lsum += e;
    }
    lsum = zinc_block_reduce_sum(lsum);
    if (tid == 0u) s_inv = lsum > 0.0f ? 1.0f / lsum : 0.0f;
    __syncthreads();
    half* out = probs + (size_t)head * pc.stride;
    for (unsigned i = tid; i < pc.seq_len; i += blockDim.x)
        out[i] = __float2half(row[i] * s_inv);
}

// fp32 twin for Gemma decode. Keeping this separate avoids an unused fp16
// probability write on Gemma and preserves Muse's lean fp16 attention path.
extern "C" __global__ void gemma_attention_softmax_f32_inplace(float* scores, MuseAttnSoftmaxPush pc) {
    const unsigned head = blockIdx.x;
    if (head >= pc.n_heads) return;
    const unsigned tid = threadIdx.x;
    float* row = scores + (size_t)head * pc.stride;
    const float scale = __uint_as_float(pc.scale_bits);

    float lmax = -3.4e38f;
    for (unsigned i = tid; i < pc.seq_len; i += blockDim.x)
        lmax = fmaxf(lmax, row[i] * scale);
    lmax = zinc_block_reduce_max(lmax);
    __shared__ float s_max, s_inv;
    if (tid == 0u) s_max = lmax;
    __syncthreads();

    float lsum = 0.0f;
    for (unsigned i = tid; i < pc.seq_len; i += blockDim.x) {
        const float e = expf(row[i] * scale - s_max);
        row[i] = e;
        lsum += e;
    }
    lsum = zinc_block_reduce_sum(lsum);
    if (tid == 0u) s_inv = lsum > 0.0f ? 1.0f / lsum : 0.0f;
    __syncthreads();
    for (unsigned i = tid; i < pc.seq_len; i += blockDim.x)
        row[i] *= s_inv;
}

// ---- gemma_attention_softmax_causal_f32 (ROCm BLAS prefill attention) -------
// Row-wise causal softmax over hipBLAS Q·K^T scores for a chunk of queries:
// block (head = blockIdx.x, r = blockIdx.y) owns query t = q_base + r, whose row
// is scores + (head * n_rows + r) * row_stride with row_stride >= t + 1 keys.
// Keys [start, t] (start from the optional sliding window) get
// softmax(score * scale); every other key in the row is zeroed so the following
// P·V GEMM can run over the full rectangle. Same scale/window/masking as
// gemma_attention_batched_v2; the per-row sums are reduced in a different order.
struct GemmaAttnSoftmaxCausalPush { unsigned head_dim, n_rows, row_stride, q_base, scale_bits, window; };
extern "C" __global__ void gemma_attention_softmax_causal_f32(float* scores, GemmaAttnSoftmaxCausalPush pc) {
    const unsigned head = blockIdx.x;
    const unsigned r = blockIdx.y;
    if (r >= pc.n_rows) return;
    const unsigned tid = threadIdx.x;
    const unsigned t = pc.q_base + r;
    const unsigned seq_len = t + 1u;
    const unsigned start = (pc.window != 0u && seq_len > pc.window) ? seq_len - pc.window : 0u;
    float* row = scores + ((size_t)head * pc.n_rows + r) * pc.row_stride;
    const float scale = pc.scale_bits != 0u ? __uint_as_float(pc.scale_bits) : rsqrtf((float)pc.head_dim);

    float lmax = -3.4e38f;
    for (unsigned i = start + tid; i < seq_len; i += blockDim.x) lmax = fmaxf(lmax, row[i] * scale);
    lmax = zinc_block_reduce_max(lmax);
    __shared__ float s_max, s_inv;
    if (tid == 0u) s_max = lmax;
    __syncthreads();

    float lsum = 0.0f;
    for (unsigned i = start + tid; i < seq_len; i += blockDim.x) {
        const float e = expf(row[i] * scale - s_max);
        row[i] = e;
        lsum += e;
    }
    lsum = zinc_block_reduce_sum(lsum);
    if (tid == 0u) s_inv = lsum > 0.0f ? 1.0f / lsum : 0.0f;
    __syncthreads();
    const float inv = s_inv;
    for (unsigned i = tid; i < pc.row_stride; i += blockDim.x) {
        row[i] = (i >= start && i < seq_len) ? row[i] * inv : 0.0f;
    }
}

// gemma_attention_softmax_causal_f32 that also writes the probabilities as
// f16 (same layout) for an f16 P·V GEMM on the matrix cores. The f32 row is
// left normalized as well.
extern "C" __global__ void gemma_attention_softmax_causal_f16out(float* scores, half* probs, GemmaAttnSoftmaxCausalPush pc) {
    const unsigned head = blockIdx.x;
    const unsigned r = blockIdx.y;
    if (r >= pc.n_rows) return;
    const unsigned tid = threadIdx.x;
    const unsigned t = pc.q_base + r;
    const unsigned seq_len = t + 1u;
    const unsigned start = (pc.window != 0u && seq_len > pc.window) ? seq_len - pc.window : 0u;
    const size_t row_base = ((size_t)head * pc.n_rows + r) * pc.row_stride;
    float* row = scores + row_base;
    half* prow = probs + row_base;
    const float scale = pc.scale_bits != 0u ? __uint_as_float(pc.scale_bits) : rsqrtf((float)pc.head_dim);

    float lmax = -3.4e38f;
    for (unsigned i = start + tid; i < seq_len; i += blockDim.x) lmax = fmaxf(lmax, row[i] * scale);
    lmax = zinc_block_reduce_max(lmax);
    __shared__ float s_max, s_inv;
    if (tid == 0u) s_max = lmax;
    __syncthreads();

    float lsum = 0.0f;
    for (unsigned i = start + tid; i < seq_len; i += blockDim.x) {
        const float e = expf(row[i] * scale - s_max);
        row[i] = e;
        lsum += e;
    }
    lsum = zinc_block_reduce_sum(lsum);
    if (tid == 0u) s_inv = lsum > 0.0f ? 1.0f / lsum : 0.0f;
    __syncthreads();
    const float inv = s_inv;
    for (unsigned i = tid; i < pc.row_stride; i += blockDim.x) {
        const float pv = (i >= start && i < seq_len) ? row[i] * inv : 0.0f;
        prow[i] = __float2half(pv);
    }
}

// Muse single-client decode specialization: fold the post-attention sigmoid
// gate and Q8_1 packing into attention's output pass. The following O projection
// consumes only Q8_1, so the intermediate f32 attention row and a full extra
// kernel launch are unnecessary. Grid/block/shared sizing matches
// gemma_attention_batched_seq; q8 uses quantize_act_q8_0's ROCm MMQ layout.
extern "C" __global__ void muse_attention_batched_seq_q8(
    const float* q, const float* k, const float* v, const float* gate,
    unsigned char* q8, const unsigned* positions, const unsigned* slots,
    GemmaAttnSlotPush pc ZINC_DYN_SMEM_PARAM)
{
    ZINC_DYN_SMEM(float, s_scores);
    __shared__ float s_m, s_inv;
    const unsigned head = blockIdx.x;
    const unsigned b = blockIdx.y;
    const unsigned pos = positions[b];
    const unsigned slot = slots[b];
    const unsigned seq_len = pos + 1u;
    const unsigned tid = threadIdx.x;
    const unsigned hd = pc.head_dim;
    const unsigned kv_head = head / (pc.n_heads / pc.n_kv_heads);
    const size_t kv_dim = (size_t)pc.n_kv_heads * hd;
    const size_t slot_off = (size_t)slot * pc.slot_ctx * kv_dim;
    const float* qh = q + ((size_t)b * pc.n_heads + head) * hd;
    const float* kbase = k + slot_off;
    const float* vbase = v + slot_off;
    const float scale = pc.scale_bits != 0u ? __uint_as_float(pc.scale_bits) : rsqrtf((float)hd);
    unsigned start = 0u;
    if (pc.window != 0u && seq_len > pc.window) start = seq_len - pc.window;

    float lmax = -3.4e38f;
    for (unsigned i = start + tid; i < seq_len; i += blockDim.x) {
        const float* ki = kbase + (size_t)zinc_ring_row(i, pc.ring) * kv_dim + (size_t)kv_head * hd;
        float dot = 0.0f;
        for (unsigned di = 0; di < hd; di++) dot += qh[di] * ki[di];
        const float score = dot * scale;
        s_scores[i - start] = score;
        lmax = fmaxf(lmax, score);
    }
    lmax = zinc_block_reduce_max(lmax);
    if (tid == 0u) s_m = lmax;
    __syncthreads();

    float lsum = 0.0f;
    for (unsigned i = start + tid; i < seq_len; i += blockDim.x) {
        const float e = expf(s_scores[i - start] - s_m);
        s_scores[i - start] = e;
        lsum += e;
    }
    lsum = zinc_block_reduce_sum(lsum);
    if (tid == 0u) s_inv = lsum > 0.0f ? 1.0f / lsum : 0.0f;
    __syncthreads();
    if (tid >= hd) return;

    float acc = 0.0f;
    zinc_ring_runs(start, seq_len, pc.ring, [&](unsigned i, unsigned row) {
        acc += s_scores[i - start] * vbase[(size_t)row * kv_dim + (size_t)kv_head * hd + tid];
    });
    const size_t out_idx = ((size_t)b * pc.n_heads + head) * hd + tid;
    const float gval = gate[out_idx];
    const float val = (acc * s_inv) * (1.0f / (1.0f + expf(-gval)));

    float av = fabsf(val), sv = val;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, o));
        sv += __shfl_xor_sync(0xffffffffu, sv, o);
    }
    const float d = av / 127.0f;
    const float qscale = 127.0f / fmaxf(av, 1e-5f);
    const int qv = max(-127, min(127, __float2int_rn(val * qscale)));
    const unsigned lane = tid & 31u;
    const unsigned c = (head * hd + tid) >> 5;
    const unsigned tile = c >> 2;
    const unsigned group = c & 3u;
    unsigned char* out = q8 + ((size_t)tile * gridDim.y + b) * 144u;
    if (lane == 0u) {
        const unsigned short dh = zinc_float_to_half(d);
        const unsigned short sh = zinc_float_to_half(sv);
        out[group * 4u] = (unsigned char)(dh & 0xffu);
        out[group * 4u + 1u] = (unsigned char)(dh >> 8);
        out[group * 4u + 2u] = (unsigned char)(sh & 0xffu);
        out[group * 4u + 3u] = (unsigned char)(sh >> 8);
    }
    out[16u + group * 32u + lane] = (unsigned char)qv;
}

// ---- deinterleave_qgate (qwen35 packed Q+gate projection) ----
// wq outputs [2*head_dim] per head, laid out as [Q(head_dim) | gate(head_dim)]
// interleaved across heads: [Q0,g0,Q1,g1,...]. Split into contiguous q_out and
// gate_out (each [n_head*head_dim]). One thread per (head,dim) element.
struct DeintPush { unsigned head_dim, n_head; };
extern "C" __global__ void deinterleave_qgate(const float* qfull, float* q_out, float* gate_out, DeintPush pc) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned total = pc.n_head * pc.head_dim;
    if (i >= total) return;
    unsigned h = i / pc.head_dim;
    unsigned d = i % pc.head_dim;
    unsigned src = h * 2u * pc.head_dim + d;
    q_out[i]    = qfull[src];
    gate_out[i] = qfull[src + pc.head_dim];
}

// ---- qwen_norm_rope_qkv (single-sequence DECODE attn front-end) ------------
// Fuses deinterleave_qgate + per-head Q/K RMS norm + Q/K RoPE + KV writes.
// The Q projection is packed [Q(hd)|gate(hd)] per head.  One block owns one
// Q, K, or V head, so all writes are disjoint and the norm reduction order
// matches the standalone rms_norm kernel (one 256-thread block per head).
// grid.y optionally spans consecutive tokens for speculative verification;
// ordinary decode uses one row. Each row writes its own absolute KV position.
struct QwenQkvPush {
    unsigned head_dim; float eps; unsigned rope_dim;
    unsigned n_head; unsigned n_kv_head; unsigned position; unsigned kv_offset;
};
// One token's heads, from that token's rows of qfull, k_in and v_in, into its
// rows of q_out and gate_out and the cache at kv_offset. sh: hd floats.
__device__ __forceinline__ void zinc_qwen_norm_rope_qkv(
    const float* qfull, const float* k_in, const float* v_in,
    const float* wq, const float* wk, const float* inv_freq,
    float* q_out, float* gate_out, float* k_out, float* v_out,
    const QwenQkvPush pc, float* sh)
{
    unsigned bx = blockIdx.x;
    unsigned hd = pc.head_dim;

    const float* xt;
    float* yt;
    const float* w;
    if (bx < pc.n_head) {
        unsigned head = bx;
        xt = qfull + (size_t)head * 2u * hd;
        yt = q_out + (size_t)head * hd;
        w = wq;
        float* gt = gate_out + (size_t)head * hd;
        for (unsigned i = threadIdx.x; i < hd; i += blockDim.x)
            gt[i] = xt[hd + i];
    } else if (bx < pc.n_head + pc.n_kv_head) {
        unsigned head = bx - pc.n_head;
        xt = k_in + (size_t)head * hd;
        yt = k_out + (size_t)pc.kv_offset + (size_t)head * hd;
        w = wk;
    } else {
        unsigned head = bx - pc.n_head - pc.n_kv_head;
        const float* vt = v_in + (size_t)head * hd;
        float* vo = v_out + (size_t)pc.kv_offset + (size_t)head * hd;
        for (unsigned i = threadIdx.x; i < hd; i += blockDim.x)
            vo[i] = vt[i];
        return;
    }

    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < hd; i += blockDim.x) {
        float v = xt[i];
        ss += v * v;
    }
    ss = zinc_block_reduce_sum(ss);
    __shared__ float rms_inv_sh;
    if (threadIdx.x == 0) rms_inv_sh = rsqrtf(ss / (float)hd + pc.eps);
    __syncthreads();
    float rinv = rms_inv_sh;

    for (unsigned i = threadIdx.x; i < hd; i += blockDim.x)
        sh[i] = w[i] * (xt[i] * rinv);
    __syncthreads();

    unsigned half_rot = pc.rope_dim >> 1;
    for (unsigned i = threadIdx.x; i < half_rot; i += blockDim.x) {
        float xi = sh[i];
        float xih = sh[i + half_rot];
        float theta = (float)pc.position * inv_freq[i];
        float ct = cosf(theta);
        float st = sinf(theta);
        yt[i] = xi * ct - xih * st;
        yt[i + half_rot] = xi * st + xih * ct;
    }
    for (unsigned i = pc.rope_dim + threadIdx.x; i < hd; i += blockDim.x)
        yt[i] = sh[i];
}
extern "C" __global__ void qwen_norm_rope_qkv(
    const float* qfull, const float* k_in, const float* v_in,
    const float* wq, const float* wk, const float* inv_freq,
    float* q_out, float* gate_out, float* k_out, float* v_out,
    QwenQkvPush pc ZINC_DYN_SMEM_PARAM)
{
    const unsigned token = blockIdx.y;
    const unsigned kv_dim = pc.n_kv_head * pc.head_dim;
    qfull += (size_t)token * 2u * pc.n_head * pc.head_dim;
    k_in += (size_t)token * kv_dim;
    v_in += (size_t)token * kv_dim;
    q_out += (size_t)token * pc.n_head * pc.head_dim;
    gate_out += (size_t)token * pc.n_head * pc.head_dim;
    pc.position += token;
    pc.kv_offset += token * kv_dim;
    ZINC_DYN_SMEM(float, sh); // hd normalized values (Q/K rope staging)
    zinc_qwen_norm_rope_qkv(qfull, k_in, v_in, wq, wk, inv_freq, q_out, gate_out, k_out, v_out, pc, sh);
}

// ---- qwen_norm_rope_qkv_q8 (decode and verify attn front-end, Q8 cache) -----
// qwen_norm_rope_qkv for the Q8 cache: one launch in place of deinterleave_qgate,
// two rms_norm, two rope and the Q8 KV write (kv_cache_write_q8 at decode,
// kv_cache_write_batched_q8 for verify's rows), bit for bit. A block owns one
// Q, K or V head of one token. The norm is rms_norm's (one 256-thread block
// per head, the same reduction); the rotation is rope's expression (its
// attn_scale is 1); K is left normed and rotated in k as those launches leave
// it, and each K and V head is quantized by zinc_kv_quantize on the same
// 32-value groups, from the same floats. grid = (n_head + 2 * n_kv_head, T),
// block 256, dynamic shared head_dim floats. Row t is position + t, read from
// row t of qfull, k and v. head_dim % 32 == 0 (as the Q8 cache requires).
struct QwenQkvQ8Push { unsigned head_dim; float eps; unsigned rope_dim; unsigned n_head; unsigned n_kv_head; unsigned position; };
// One token's heads at `position`, from that token's rows of qfull, k and v
// (`token` rows in), into its rows of q_out and gate_out and the caches kd and
// vd. sh: hd floats.
__device__ __forceinline__ void zinc_qwen_norm_rope_qkv_q8(
    const float* qfull, float* k, const float* v,
    const float* wq, const float* wk, const float* inv_freq,
    float* q_out, float* gate_out, ZincKvQ8* kd, ZincKvQ8* vd,
    const QwenQkvQ8Push pc, const unsigned token, const unsigned position, float* sh)
{
    const unsigned hd = pc.head_dim, kv_dim = pc.n_kv_head * hd;
    // This position's first Q8 block in either cache.
    const size_t cache_row = (size_t)position * (kv_dim / 32u);
    const unsigned warp = threadIdx.x / 32u, warps = blockDim.x / 32u;

    unsigned bx = blockIdx.x;
    const float* xt;
    float* yt;
    const float* w;
    bool is_k = false;
    if (bx < pc.n_head) {
        xt = qfull + ((size_t)token * pc.n_head + bx) * 2u * hd;
        yt = q_out + ((size_t)token * pc.n_head + bx) * hd;
        w = wq;
        float* gt = gate_out + ((size_t)token * pc.n_head + bx) * hd;
        for (unsigned i = threadIdx.x; i < hd; i += blockDim.x)
            gt[i] = xt[hd + i];
    } else if (bx < pc.n_head + pc.n_kv_head) {
        bx -= pc.n_head;
        yt = k + (size_t)token * kv_dim + (size_t)bx * hd;
        xt = yt;
        w = wk;
        is_k = true;
    } else {
        bx -= pc.n_head + pc.n_kv_head;
        const float* vt = v + (size_t)token * kv_dim + (size_t)bx * hd;
        ZincKvQ8* vo = vd + cache_row + (size_t)bx * (hd / 32u);
        for (unsigned g = warp; g < hd / 32u; g += warps)
            zinc_kv_quantize(vt + g * 32u, vo + g);
        return;
    }

    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < hd; i += blockDim.x) {
        float x = xt[i];
        ss += x * x;
    }
    ss = zinc_block_reduce_sum(ss);
    __shared__ float rms_inv_sh;
    if (threadIdx.x == 0) rms_inv_sh = rsqrtf(ss / (float)hd + pc.eps);
    __syncthreads();
    float rinv = rms_inv_sh;

    for (unsigned i = threadIdx.x; i < hd; i += blockDim.x)
        sh[i] = w[i] * (xt[i] * rinv);
    __syncthreads();

    // Each thread rotates its own pairs (i, i + half_rot), in shared memory too
    // for K's quantizer.
    unsigned half_rot = pc.rope_dim >> 1;
    for (unsigned i = threadIdx.x; i < half_rot; i += blockDim.x) {
        float xi = sh[i];
        float xih = sh[i + half_rot];
        float theta = (float)position * inv_freq[i];
        float ct = cosf(theta);
        float st = sinf(theta);
        const float y0 = xi * ct - xih * st, y1 = xi * st + xih * ct;
        yt[i] = y0;
        yt[i + half_rot] = y1;
        sh[i] = y0;
        sh[i + half_rot] = y1;
    }
    for (unsigned i = pc.rope_dim + threadIdx.x; i < hd; i += blockDim.x)
        yt[i] = sh[i];
    if (is_k) {
        __syncthreads();
        ZincKvQ8* ko = kd + cache_row + (size_t)bx * (hd / 32u);
        for (unsigned g = warp; g < hd / 32u; g += warps)
            zinc_kv_quantize(sh + g * 32u, ko + g);
    }
}
extern "C" __global__ __launch_bounds__(256) void qwen_norm_rope_qkv_q8(
    const float* qfull, float* k, const float* v,
    const float* wq, const float* wk, const float* inv_freq,
    float* q_out, float* gate_out, ZincKvQ8* kd, ZincKvQ8* vd,
    QwenQkvQ8Push pc ZINC_DYN_SMEM_PARAM)
{
    ZINC_DYN_SMEM(float, sh); // hd normalized, then rotated, values
    zinc_qwen_norm_rope_qkv_q8(qfull, k, v, wq, wk, inv_freq, q_out, gate_out, kd, vd, pc, blockIdx.y, pc.position + blockIdx.y, sh);
}

// ---- qwen_norm_rope_qkv_rows / _q8_rows (Qwen4 slot rows' front-end) ---------
// The front-end of a pass's rows, each at its own position on its own slot,
// in one launch. Entry i = blockIdx.y of the table is row t.row[i] of qfull,
// k(_in), v(_in), q_out and gate_out, at t.pos[i], writing the cache of slot
// t.slot[i], kv_stride bytes from the previous one. Each block runs its
// one-row kernel's body on that row, so a row computes what decode's launch
// for it does. grid = (n_head + 2 * n_kv_head, t.n), block 256, dynamic
// shared head_dim floats. The rows' positions within one slot differ, so
// every K and V write is disjoint.
struct QwenQkvRowsPush { QwenQkvPush pc; unsigned kv_stride; ZincSlotRows t; };
extern "C" __global__ void qwen_norm_rope_qkv_rows(
    const float* qfull, const float* k_in, const float* v_in,
    const float* wq, const float* wk, const float* inv_freq,
    float* q_out, float* gate_out, float* k_out, float* v_out,
    QwenQkvRowsPush p ZINC_DYN_SMEM_PARAM)
{
    const unsigned i = blockIdx.y, r = p.t.row[i];
    const unsigned q_dim = p.pc.n_head * p.pc.head_dim, kv_dim = p.pc.n_kv_head * p.pc.head_dim;
    const size_t slot_bytes = (size_t)p.t.slot[i] * p.kv_stride;
    QwenQkvPush pc = p.pc;
    pc.position = p.t.pos[i];
    pc.kv_offset = p.t.pos[i] * kv_dim;
    ZINC_DYN_SMEM(float, sh);
    zinc_qwen_norm_rope_qkv(qfull + (size_t)r * 2u * q_dim, k_in + (size_t)r * kv_dim, v_in + (size_t)r * kv_dim, wq, wk, inv_freq,
                            q_out + (size_t)r * q_dim, gate_out + (size_t)r * q_dim,
                            (float*)((char*)k_out + slot_bytes), (float*)((char*)v_out + slot_bytes), pc, sh);
}
struct QwenQkvQ8RowsPush { QwenQkvQ8Push pc; unsigned kv_stride; ZincSlotRows t; };
extern "C" __global__ __launch_bounds__(256) void qwen_norm_rope_qkv_q8_rows(
    const float* qfull, float* k, const float* v,
    const float* wq, const float* wk, const float* inv_freq,
    float* q_out, float* gate_out, ZincKvQ8* kd, ZincKvQ8* vd,
    QwenQkvQ8RowsPush p ZINC_DYN_SMEM_PARAM)
{
    const unsigned i = blockIdx.y;
    const size_t slot_bytes = (size_t)p.t.slot[i] * p.kv_stride;
    ZINC_DYN_SMEM(float, sh);
    zinc_qwen_norm_rope_qkv_q8(qfull, k, v, wq, wk, inv_freq, q_out, gate_out,
                               (ZincKvQ8*)((char*)kd + slot_bytes), (ZincKvQ8*)((char*)vd + slot_bytes), p.pc, p.t.row[i], p.t.pos[i], sh);
}

// ---- qwen_norm_rope_qkv_seq (Effort 28 4c-2: batched DECODE attn front-end) --
// Batched fused twin of the qwen per-row decode attention front-end
// (deinterleave_qgate + per-head q/k RMS-norm + RoPE + slot KV write + gate
// extract): collapses the per-row decode loop into ONE launch over B sequences.
// grid = (n_head + 2*n_kv_head, B). Row b is sequence b at its OWN position
// positions[b] writing its OWN KV slot slots[b].
//   qfull     token-major [B, 2*q_dim], q+gate INTERLEAVED per head (the
//             deinterleave_qgate source layout: [Q(hd)|gate(hd)] per head)
//   k_in/v_in token-major [B, kv_dim] (this step's K/V projections)
//   wq/wk     per-head q/k norm weights ([head_dim]); inv_freq the RoPE buffer
//   q_out     token-major [B, q_dim] (normed+roped Q)
//   gate_out  token-major [B, q_dim] (RAW gate half, consumed post-attn by sigmoid_mul)
//   k_out/v_out the slot KV buffers [n_slots*slot_ctx, kv_dim]; row b writes at
//             (slot*slot_ctx + pos)*kv_dim + head*head_dim. V is NOT normalized (qwen).
// Per-(head,b) arithmetic is COPIED from deinterleave_qgate + rms_norm(N=head_dim)
// + rope + kv_cache_write (with pc.position -> positions[b]) so it is bit-identical
// to the per-row launches. No cross-block hazard: each (b,head) writes disjoint
// regions (Q/gate per (b,head); K/V into the slot at this step's position).
struct QwenQkvSeqPush {
    unsigned head_dim; float eps; unsigned rope_dim;
    unsigned n_head; unsigned n_kv_head; unsigned slot_ctx;
};
extern "C" __global__ void qwen_norm_rope_qkv_seq(
    const float* qfull, const float* k_in, const float* v_in,
    const float* wq, const float* wk, const float* inv_freq,
    float* q_out, float* gate_out, float* k_out, float* v_out,
    const unsigned* positions, const unsigned* slots, QwenQkvSeqPush pc ZINC_DYN_SMEM_PARAM)
{
    unsigned bx = blockIdx.x;
    unsigned b  = blockIdx.y;
    unsigned hd = pc.head_dim;
    unsigned q_dim  = pc.n_head * hd;
    unsigned kv_dim = pc.n_kv_head * hd;
    unsigned pos  = positions[b];
    unsigned slot = slots[b];
    size_t kv_base = ((size_t)slot * pc.slot_ctx + pos) * kv_dim;  // slot KV write pos
    ZINC_DYN_SMEM(float, sh); // hd normalized values (Q/K rope staging)

    const float* xt;
    float* yt;
    const float* w;
    if (bx < pc.n_head) {
        unsigned head = bx;
        // Q is interleaved with gate: [Q(hd) | gate(hd)] per head in qfull.
        xt = qfull + (size_t)b * 2u * q_dim + (size_t)head * 2u * hd;
        yt = q_out + (size_t)b * q_dim + (size_t)head * hd;
        w  = wq;
        // Extract the RAW gate half (no norm) — matches deinterleave_qgate's gate_out.
        float* gt = gate_out + (size_t)b * q_dim + (size_t)head * hd;
        for (unsigned i = threadIdx.x; i < hd; i += blockDim.x)
            gt[i] = xt[hd + i];
    } else if (bx < pc.n_head + pc.n_kv_head) {
        unsigned head = bx - pc.n_head;
        xt = k_in + (size_t)b * kv_dim + (size_t)head * hd;
        yt = k_out + kv_base + (size_t)head * hd;
        w  = wk;
    } else {
        // V: NOT normalized for qwen — raw projection written straight to slot KV.
        unsigned head = bx - pc.n_head - pc.n_kv_head;
        const float* vt = v_in + (size_t)b * kv_dim + (size_t)head * hd;
        float* vo = v_out + kv_base + (size_t)head * hd;
        for (unsigned i = threadIdx.x; i < hd; i += blockDim.x)
            vo[i] = vt[i];
        return;
    }

    // RMS-norm over head_dim (matches rms_norm with N=head_dim, per head).
    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < hd; i += blockDim.x) {
        float v = xt[i];
        ss += v * v;
    }
    ss = zinc_block_reduce_sum(ss);
    __shared__ float rms_inv_sh;
    if (threadIdx.x == 0) rms_inv_sh = rsqrtf(ss / (float)hd + pc.eps);
    __syncthreads();
    float rinv = rms_inv_sh;

    for (unsigned i = threadIdx.x; i < hd; i += blockDim.x)
        sh[i] = w[i] * (xt[i] * rinv);
    __syncthreads();

    // RoPE [0..rope_dim) (attn_scale 1, inv_freq buffer), copy tail [rope_dim..hd).
    unsigned half_rot = pc.rope_dim >> 1;
    for (unsigned i = threadIdx.x; i < half_rot; i += blockDim.x) {
        float xi = sh[i];
        float xih = sh[i + half_rot];
        float theta = (float)pos * inv_freq[i];
        float ct = cosf(theta);
        float st = sinf(theta);
        yt[i] = xi * ct - xih * st;
        yt[i + half_rot] = xi * st + xih * ct;
    }
    for (unsigned i = pc.rope_dim + threadIdx.x; i < hd; i += blockDim.x)
        yt[i] = sh[i];
}

// ---- naive_attention_batched_seq (Effort 28 4c-2: batched request DECODE) ----
// Batched twin of naive_attention for DECODE: B independent sequences, each at
// its OWN position over its OWN KV slot, in ONE launch. block (head=blockIdx.x,
// b=blockIdx.y) computes sequence b's single decode query for head h, causally
// over its slot's keys [0..positions[b]], with the attention-sink rescale.
// Q is token-major [B, n_heads, head_dim] (b.q, post norm+RoPE); K/V are the slot
// KV buffers [n_slots*slot_ctx, n_kv_heads, head_dim] (seq b reads slot slots[b]
// at base (slot*slot_ctx)*kv_dim); out token-major [B, n_heads, head_dim]. Sink:
// sinks[sink_offset+head] (NaN = none). Math/reduction order are byte-for-byte
// naive_attention against an aliased slot with seq_len=positions[b]+1 → the
// batched output equals the per-row looped form bit-for-bit.
struct AttnSlotPush { unsigned head_dim, n_heads, n_kv_heads, slot_ctx, attn_scale_bits, sink_offset; };
extern "C" __global__ void attention_batched_seq_tiled(
    const float* q, const float* k, const float* v, const float* sinks, float* out,
    const unsigned* positions, const unsigned* slots, AttnSlotPush pc) {
    unsigned head = blockIdx.x, b = blockIdx.y;
    unsigned kv_head = head / (pc.n_heads / pc.n_kv_heads);
    size_t kv_dim = (size_t)pc.n_kv_heads * pc.head_dim;
    size_t kv_off = (size_t)slots[b] * pc.slot_ctx * kv_dim + (size_t)kv_head * pc.head_dim;
    size_t q_off = ((size_t)b * pc.n_heads + head) * pc.head_dim;
    float scale = pc.attn_scale_bits ? __uint_as_float(pc.attn_scale_bits) : rsqrtf((float)pc.head_dim);
    zinc_attention_tiled(q + q_off, k + kv_off, v + kv_off, out + q_off, pc.head_dim,
        kv_dim, positions[b] + 1u, scale, sinks[pc.sink_offset + head]);
}

extern "C" __global__ void naive_attention_batched_seq(
    const float* q, const float* k, const float* v, const float* sinks, float* out,
    const unsigned* positions, const unsigned* slots, AttnSlotPush pc ZINC_DYN_SMEM_PARAM) {
    ZINC_DYN_SMEM(float, s_scores);           // size = max(seq_len) floats
    __shared__ float s_m, s_rescale, s_inv;
    unsigned head = blockIdx.x;
    unsigned b = blockIdx.y;
    unsigned pos = positions[b];
    unsigned slot = slots[b];
    unsigned seq_len = pos + 1u;
    unsigned tid = threadIdx.x;
    unsigned hd = pc.head_dim;
    unsigned kv_head = head / (pc.n_heads / pc.n_kv_heads);
    size_t kv_dim = (size_t)pc.n_kv_heads * hd;
    size_t slot_off = (size_t)slot * pc.slot_ctx * kv_dim;
    const float* qh = q + ((size_t)b * pc.n_heads + head) * hd;
    const float* kbase = k + slot_off;
    const float* vbase = v + slot_off;
    float scale = pc.attn_scale_bits != 0u ? __uint_as_float(pc.attn_scale_bits) : rsqrtf((float)hd);

    // Pass 1: scores = scale * (q . k_i), track max.
    float lmax = -3.4e38f;
    for (unsigned i = tid; i < seq_len; i += blockDim.x) {
        const float* ki = kbase + (size_t)i * kv_dim + (size_t)kv_head * hd;
        float dot = 0.0f;
        for (unsigned d = 0; d < hd; d++) dot += qh[d] * ki[d];
        float score = dot * scale;
        s_scores[i] = score;
        lmax = fmaxf(lmax, score);
    }
    lmax = zinc_block_reduce_max(lmax);
    if (tid == 0) s_m = lmax;
    __syncthreads();
    float m = s_m;

    // Pass 2: e_i = exp(score_i - m), sum.
    float lsum = 0.0f;
    for (unsigned i = tid; i < seq_len; i += blockDim.x) {
        float e = expf(s_scores[i] - m);
        s_scores[i] = e;
        lsum += e;
    }
    lsum = zinc_block_reduce_sum(lsum);
    if (tid == 0) {
        float sum = lsum, rescale = 1.0f, final_sum = lsum;
        float sink_val = sinks[pc.sink_offset + head];
        if (sink_val == sink_val) {   // sink present (NaN == NaN is false)
            float sink_max = fmaxf(m, sink_val);
            rescale = (sum > 0.0f) ? expf(m - sink_max) : 0.0f;
            final_sum = sum * rescale + expf(sink_val - sink_max);
        }
        s_rescale = rescale;
        s_inv = (final_sum > 0.0f) ? 1.0f / final_sum : 0.0f;
    }
    __syncthreads();
    float rescale = s_rescale, inv = s_inv;

    // Pass 3: out[b,head,d] = (sum_i e_i * V[i,d]) * rescale * inv.
    for (unsigned d = tid; d < hd; d += blockDim.x) {
        float acc = 0.0f;
        for (unsigned i = 0; i < seq_len; i++)
            acc += s_scores[i] * vbase[(size_t)i * kv_dim + (size_t)kv_head * hd + d];
        out[((size_t)b * pc.n_heads + head) * hd + d] = acc * rescale * inv;
    }
}

// ---- attention_causal_batched (Effort 24: batched prefill attention) --------
// Prefill processes T prompt tokens at once. naive_attention is single-query
// (grid=n_heads, one query over [0..seq_len)). This batches all T queries: block
// (head=blockIdx.x, t=blockIdx.y) computes attention for query position t, head h,
// CAUSALLY masked to keys [0..base_position+t]. Same 3-pass softmax(QK^T)V +
// GQA + sink logic. base_position=0 is ordinary prompt prefill; a non-zero base
// lets speculative verification reuse the already-populated prefix KV cache.
// Q/K/V are [T, n_kv_heads-or-n_heads, head_dim]; out is [T, n_heads, head_dim].
struct AttnBatchPush { unsigned head_dim, n_heads, n_kv_heads, T, attn_scale_bits, sink_offset, base_position; };

// Bounded FP32 BLAS attention: only one key tile is expanded at a time.
struct Q8BlasPush { unsigned hd, heads, kv_heads, rows, scale, sink, base, start, keys; };
extern "C" __global__ void q8_attention_prepare_q_f16(const float* q, half* packed, float* acc,
                                                      float* state, Q8BlasPush pc) {
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    size_t n=(size_t)pc.heads*pc.rows*pc.hd;
    if(i>=n) return;
    unsigned d=i%pc.hd, row=(i/pc.hd)%pc.rows, head=i/((size_t)pc.rows*pc.hd);
    packed[i]=__float2half_rn(q[((size_t)row*pc.heads+head)*pc.hd+d]);acc[i]=0.0f;
    if(d==0) { state[2u*(i/pc.hd)]=-3.4e38f;state[2u*(i/pc.hd)+1u]=0.0f; }
}
extern "C" __global__ void q8_attention_prepare_kv_f16(const ZincKvQ8* k, const ZincKvQ8* v,
                                                       half* pk, half* pv, Q8BlasPush pc) {
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    size_t n=(size_t)pc.heads*pc.keys*pc.hd;
    if(i>=n) return;
    unsigned d=i%pc.hd, key=(i/pc.hd)%pc.keys, head=i/((size_t)pc.keys*pc.hd);
    unsigned kv_head=head/(pc.heads/pc.kv_heads);
    size_t source=(((size_t)pc.start+key)*pc.kv_heads+kv_head)*pc.hd+d;
    bool valid=pc.start+key<pc.base+pc.rows;
    pk[i]=__float2half_rn(valid?zinc_kv_read(k,source):0.0f);pv[i]=__float2half_rn(valid?zinc_kv_read(v,source):0.0f);
}
// F32-cache twin of q8_attention_prepare_kv_f16, one copy per KV head (the
// caller batches the GEMMs over KV heads, see f32BlasAttention). Four values
// per thread; requires hd % 4 == 0.
template <typename Kv>
__device__ __forceinline__ void zinc_attention_prepare_kv_f16(const Kv* k, const Kv* v,
                                                              half* pk, half* pv, Q8BlasPush pc) {
    size_t i=((size_t)blockIdx.x*blockDim.x+threadIdx.x)*4u;
    size_t n=(size_t)pc.kv_heads*pc.keys*pc.hd;
    if(i>=n) return;
    unsigned d=i%pc.hd, key=(i/pc.hd)%pc.keys, kv_head=i/((size_t)pc.keys*pc.hd);
    size_t source=(((size_t)pc.start+key)*pc.kv_heads+kv_head)*pc.hd+d;
    float4 kk=make_float4(0.f,0.f,0.f,0.f), vv=kk;
    if(pc.start+key<pc.base+pc.rows) { kk=zinc_kv_load4(k,source); vv=zinc_kv_load4(v,source); }
    pk[i]=__float2half_rn(kk.x);pk[i+1]=__float2half_rn(kk.y);pk[i+2]=__float2half_rn(kk.z);pk[i+3]=__float2half_rn(kk.w);
    pv[i]=__float2half_rn(vv.x);pv[i+1]=__float2half_rn(vv.y);pv[i+2]=__float2half_rn(vv.z);pv[i+3]=__float2half_rn(vv.w);
}
extern "C" __global__ void f32_attention_prepare_kv_f16(const float* k, const float* v,
                                                        half* pk, half* pv, Q8BlasPush pc) {
    zinc_attention_prepare_kv_f16(k, v, pk, pv, pc);
}
// Its Q8-cache twin: f32BlasAttention, the QSA-masked path included, over a Q8 cache.
extern "C" __global__ void f32_attention_prepare_kv_f16_q8kv(const ZincKvQ8* k, const ZincKvQ8* v,
                                                             half* pk, half* pv, Q8BlasPush pc) {
    zinc_attention_prepare_kv_f16(k, v, pk, pv, pc);
}
extern "C" __global__ void q8_attention_prepare_q(const float* q, float* packed, float* acc,
                                                  float* state, Q8BlasPush pc) {
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    size_t n=(size_t)pc.heads*pc.rows*pc.hd;
    if(i>=n) return;
    unsigned d=i%pc.hd, row=(i/pc.hd)%pc.rows, head=i/((size_t)pc.rows*pc.hd);
    packed[i]=q[((size_t)row*pc.heads+head)*pc.hd+d];acc[i]=0.0f;
    if(d==0) { state[2u*(i/pc.hd)]=-3.4e38f;state[2u*(i/pc.hd)+1u]=0.0f; }
}
extern "C" __global__ void q8_attention_prepare_kv(const ZincKvQ8* k, const ZincKvQ8* v,
                                                   float* pk, float* pv, Q8BlasPush pc) {
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    size_t n=(size_t)pc.heads*pc.keys*pc.hd;
    if(i>=n) return;
    unsigned d=i%pc.hd, key=(i/pc.hd)%pc.keys, head=i/((size_t)pc.keys*pc.hd);
    unsigned kv_head=head/(pc.heads/pc.kv_heads);
    size_t source=(((size_t)pc.start+key)*pc.kv_heads+kv_head)*pc.hd+d;
    bool valid=pc.start+key<pc.base+pc.rows;
    pk[i]=valid?zinc_kv_read(k,source):0.0f;pv[i]=valid?zinc_kv_read(v,source):0.0f;
}
// Qwen4 QSA: a token whose complete key blocks outnumber n_top sees only the
// blocks marked in its mask row (one bit per block of kpool keys) and its tail.
struct QsaMask { const unsigned* bits; unsigned words, kpool, n_top; };
__device__ __forceinline__ bool zinc_qsa_visible(const QsaMask& m, unsigned row, unsigned position, unsigned key) {
    if (m.bits == nullptr) return true;
    const unsigned nv = (position + 1u) / m.kpool;
    if (nv <= m.n_top || key >= nv * m.kpool) return true;
    const unsigned g = key / m.kpool;
    return (m.bits[(size_t)row * m.words + (g >> 5)] >> (g & 31u)) & 1u;
}
// Keys per thread a softmax row keeps in registers: a block of 256 covers the
// 1,024-key tiles f32BlasAttention and the Gemma engine's tiled prefill use.
#define ZINC_Q8_SOFTMAX_REGS 4u
template<typename Probability>
__device__ __forceinline__ void zinc_q8_attention_softmax(float* scores, float* acc, float* state,
                                                          Probability* probabilities,Q8BlasPush pc,
                                                          QsaMask qsa = QsaMask{nullptr, 0u, 1u, 0u}) {
    unsigned head=blockIdx.x,row=blockIdx.y,tid=threadIdx.x;
    size_t r=(size_t)head*pc.rows+row, offset=r*pc.keys;
    float scale=pc.scale?__uint_as_float(pc.scale):rsqrtf((float)pc.hd);
    // A row of at most ZINC_Q8_SOFTMAX_REGS * blockDim.x keys stays in
    // registers between the max and the exponentials instead of going back to
    // `scores` and being read again: the same keys per thread in the same
    // order, the same fmaxf and the same sum order, so the probabilities,
    // the state and acc are bit for bit those of the two-pass loop below,
    // with one read of the F32 scores in place of read, write and read.
    const bool in_regs=pc.keys<=ZINC_Q8_SOFTMAX_REGS*blockDim.x;
    float sv[ZINC_Q8_SOFTMAX_REGS];
    float m=-3.4e38f;
    if(in_regs) {
#pragma unroll
        for(unsigned i=0;i<ZINC_Q8_SOFTMAX_REGS;i++) {
            const unsigned j=tid+i*blockDim.x;
            float s=-3.4e38f;
            if(j<pc.keys) {
                const bool visible=pc.start+j<=pc.base+row && zinc_qsa_visible(qsa,row,pc.base+row,pc.start+j);
                s=visible?scores[offset+j]*scale:-3.4e38f;
                m=fmaxf(m,s);
            }
            sv[i]=s;
        }
    } else {
        for(unsigned j=tid;j<pc.keys;j+=blockDim.x) {
            const bool visible=pc.start+j<=pc.base+row && zinc_qsa_visible(qsa,row,pc.base+row,pc.start+j);
            float s=visible?scores[offset+j]*scale:-3.4e38f;
            scores[offset+j]=s;m=fmaxf(m,s);
        }
    }
    m=zinc_block_reduce_max(m);
    __shared__ float maximum,rescale;
    if(tid==0) { maximum=fmaxf(state[2*r],m);rescale=expf(state[2*r]-maximum);state[2*r]=maximum; }
    __syncthreads();
    float sum=0.0f;
    if(in_regs) {
#pragma unroll
        for(unsigned i=0;i<ZINC_Q8_SOFTMAX_REGS;i++) {
            const unsigned j=tid+i*blockDim.x;
            if(j<pc.keys) {
                float s=sv[i], p=s>-3.0e38f?expf(s-maximum):0.0f;
                probabilities[offset+j]=(Probability)p;sum+=p;
            }
        }
    } else for(unsigned j=tid;j<pc.keys;j+=blockDim.x) {
        // A row's first chunk can be fully masked under QSA; masked keys stay at zero.
        float s=scores[offset+j], p=s>-3.0e38f?expf(s-maximum):0.0f;
        probabilities[offset+j]=(Probability)p;sum+=p;
    }
    sum=zinc_block_reduce_sum(sum);
    if(tid==0) state[2*r+1]=state[2*r+1]*rescale+sum;
    // A tile that does not raise the row's maximum has rescale expf(0) = 1,
    // and x * 1.0f is x: skipping the accumulator's read and write then is
    // exact (a quarter of the kernel's traffic at head_dim 256). rescale is
    // one shared value, so the whole block takes the same branch.
    if(rescale!=1.0f) for(unsigned d=tid;d<pc.hd;d+=blockDim.x) acc[r*pc.hd+d]*=rescale;
}
extern "C" __global__ void q8_attention_softmax(float* scores, float* acc, float* state,Q8BlasPush pc) {
    zinc_q8_attention_softmax(scores,acc,state,scores,pc);
}
extern "C" __global__ void q8_attention_softmax_f16(float* scores, float* acc, float* state,half* probabilities,Q8BlasPush pc) {
    zinc_q8_attention_softmax(scores,acc,state,probabilities,pc);
}
struct QsaBlasPush { Q8BlasPush b; unsigned words, kpool, n_top; };
extern "C" __global__ void q8_attention_softmax_f16_qsa(float* scores, float* acc, float* state, half* probabilities,
                                                        const unsigned* mask, QsaBlasPush pc) {
    zinc_q8_attention_softmax(scores,acc,state,probabilities,pc.b,QsaMask{mask,pc.words,pc.kpool,pc.n_top});
}
extern "C" __global__ void q8_attention_finish(const float* acc, const float* state,
                                               const float* sinks, float* out, Q8BlasPush pc) {
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    size_t n=(size_t)pc.heads*pc.rows*pc.hd;
    if(i>=n) return;
    unsigned d=i%pc.hd,row=(i/pc.hd)%pc.rows,head=i/((size_t)pc.rows*pc.hd);
    size_t r=i/pc.hd;
    float maximum=state[2*r],sum=state[2*r+1],factor=1.0f,sink=sinks[pc.sink+head];
    if(sink==sink) { float m=fmaxf(maximum,sink);factor=sum>0.0f?expf(maximum-m):0.0f;sum=sum*factor+expf(sink-m); }
    factor=sum>0.0f?factor/sum:0.0f;
    out[((size_t)row*pc.heads+head)*pc.hd+d]=acc[i]*factor;
}

extern "C" __global__ void attention_causal_tiled_q8(const float* q, const ZincKvQ8* k, const ZincKvQ8* v,
                                                     const float* sinks, float* out, AttnBatchPush pc) {
    unsigned head = blockIdx.x, t = blockIdx.y;
    if (t >= pc.T) return;
    unsigned kv_head = head / (pc.n_heads / pc.n_kv_heads);
    size_t head_block = (size_t)kv_head * pc.head_dim / 32u;
    size_t q_off = ((size_t)t * pc.n_heads + head) * pc.head_dim;
    float scale = pc.attn_scale_bits ? __uint_as_float(pc.attn_scale_bits) : rsqrtf((float)pc.head_dim);
    zinc_attention_tiled(q + q_off, k + head_block, v + head_block, out + q_off, pc.head_dim,
        (size_t)pc.n_kv_heads * pc.head_dim, pc.base_position + t + 1u,
        scale, sinks[pc.sink_offset + head]);
}

// Eight causal queries share each K/V tile. One warp owns each query; K and V
// reuse the same shared array in separate phases. Qwen head dimensions <=256.
// Every warp participates in barriers, including inactive tail queries.
extern "C" __global__ void attention_causal_q8_prefill(const float* q, const ZincKvQ8* k, const ZincKvQ8* v,
                                                       const float* sinks, float* out, AttnBatchPush pc) {
    const unsigned lane=threadIdx.x&31u, warp=threadIdx.x>>5;
    const unsigned head=blockIdx.x, query=blockIdx.y*8u+warp, hd=pc.head_dim;
    const bool active=query<pc.T;
    const unsigned position=pc.base_position+query;
    const unsigned end=pc.base_position+((blockIdx.y*8u+8u<pc.T)?blockIdx.y*8u+8u:pc.T);
    const size_t stride=(size_t)pc.n_kv_heads*hd;
    const size_t head_off=(size_t)(head/(pc.n_heads/pc.n_kv_heads))*hd;
    const size_t qoff=((size_t)query*pc.n_heads+head)*hd;
    const float scale=pc.attn_scale_bits?__uint_as_float(pc.attn_scale_bits):rsqrtf((float)hd);
    __shared__ float kv[32*256];
    __shared__ float scores[8*32];
    float qr[8], acc[8];
    #pragma unroll
    for(unsigned d=0;d<8;d++) { qr[d]=active && lane+d*32u<hd?q[qoff+lane+d*32u]:0.0f;acc[d]=0.0f; }
    float maximum=-3.4e38f, denominator=0.0f;
    for(unsigned start=0;start<end;start+=32u) {
        const unsigned count=end-start<32u?end-start:32u;
        for(unsigned i=threadIdx.x;i<count*hd;i+=blockDim.x)
            kv[(i/hd)*256u+i%hd]=zinc_kv_read(k,((size_t)start+i/hd)*stride+head_off+i%hd);
        __syncthreads();
        for(unsigned j=0;j<count;j++) {
            float dot=0.0f;
            #pragma unroll
            for(unsigned d=0;d<8;d++) if(lane+d*32u<hd) dot+=qr[d]*kv[j*256u+lane+d*32u];
            #pragma unroll
            for(int offset=16;offset>0;offset>>=1) dot+=__shfl_down_sync(0xffffffffu,dot,offset);
            if(lane==0u) scores[warp*32u+j]=active && start+j<=position?dot*scale:-3.4e38f;
        }
        __syncthreads();
        // All K consumers have finished; use the same allocation for V.
        for(unsigned i=threadIdx.x;i<count*hd;i+=blockDim.x)
            kv[(i/hd)*256u+i%hd]=zinc_kv_read(v,((size_t)start+i/hd)*stride+head_off+i%hd);
        float m=lane<count?scores[warp*32u+lane]:-3.4e38f;
        #pragma unroll
        for(int offset=16;offset>0;offset>>=1) m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,offset));
        float next=fmaxf(maximum,m), rescale=expf(maximum-next);
        float weight=active && lane<count && start+lane<=position?expf(scores[warp*32u+lane]-next):0.0f;
        float sum=weight;
        #pragma unroll
        for(int offset=16;offset>0;offset>>=1) sum+=__shfl_xor_sync(0xffffffffu,sum,offset);
        scores[warp*32u+lane]=weight;
        denominator=denominator*rescale+sum;maximum=next;
        __syncthreads();
        #pragma unroll
        for(unsigned d=0;d<8;d++) {
            acc[d]*=rescale;
            if(lane+d*32u<hd) for(unsigned j=0;j<count;j++)
                acc[d]+=scores[warp*32u+j]*kv[j*256u+lane+d*32u];
        }
        __syncthreads();
    }
    float factor=1.0f;
    float sink=sinks[pc.sink_offset+head];
    if(sink==sink) {
        float m=fmaxf(maximum,sink);
        factor=denominator>0.0f?expf(maximum-m):0.0f;
        denominator=denominator*factor+expf(sink-m);
    }
    factor=denominator>0.0f?factor/denominator:0.0f;
    #pragma unroll
    for(unsigned d=0;d<8;d++) if(active && lane+d*32u<hd) out[qoff+lane+d*32u]=acc[d]*factor;
}

// The 256-dimensional Qwen path keeps the shared K/V tile compressed and
// reuses it across 32 queries. Four queries per warp also reuse dequantized
// K/V register values. This reduces both global reads and barrier frequency.
extern "C" __global__ void attention_causal_q8_prefill32(const float* q, const ZincKvQ8* k, const ZincKvQ8* v,
                                                         const float* sinks, float* out, AttnBatchPush pc) {
    const unsigned lane=threadIdx.x&31u, warp=threadIdx.x>>5;
    const unsigned first=blockIdx.y*32u, end=pc.base_position+(first+32u<pc.T?first+32u:pc.T);
    const unsigned head=blockIdx.x, kv_head=head/(pc.n_heads/pc.n_kv_heads);
    const size_t stride_words=(size_t)pc.n_kv_heads*72u;
    const float scale=pc.attn_scale_bits?__uint_as_float(pc.attn_scale_bits):rsqrtf(256.0f);
    // Compressed K/V and all 32 score rows are live together. CUDA limits
    // static shared memory to 48 KiB; three warp-sized key groups fit.
#ifdef ZINC_ROCM
    constexpr unsigned tile_keys = 128;
#else
    constexpr unsigned tile_keys = 96;
#endif
    __shared__ unsigned words[tile_keys*72];
    __shared__ float scores[32*tile_keys];
    const ZincKvQ8* tile=(const ZincKvQ8*)words;
    const unsigned* kw=(const unsigned*)k;
    const unsigned* vw=(const unsigned*)v;
    float qr[4][8], acc[4][8], maximum[4], denominator[4], rescale[4];
    #pragma unroll
    for(unsigned r=0;r<4;r++) {
        unsigned query=first+r*8u+warp;
        size_t off=((size_t)query*pc.n_heads+head)*256u;
        maximum[r]=-3.4e38f;denominator[r]=0.0f;
        #pragma unroll
        for(unsigned d=0;d<8;d++) { qr[r][d]=query<pc.T?q[off+lane+d*32u]:0.0f;acc[r][d]=0.0f; }
    }
    for(unsigned start=0;start<end;start+=tile_keys) {
        const unsigned count=end-start<tile_keys?end-start:tile_keys;
        for(unsigned i=threadIdx.x;i<count*72u;i+=blockDim.x)
            words[i]=kw[((size_t)start+i/72u)*stride_words+kv_head*72u+i%72u];
        __syncthreads();
        for(unsigned j=0;j<count;j++) {
            float dot[4]={0,0,0,0};
            #pragma unroll
            for(unsigned d=0;d<8;d++) {
                float key=zinc_kv_read(tile,j*256u+lane+d*32u);
                #pragma unroll
                for(unsigned r=0;r<4;r++) dot[r]+=qr[r][d]*key;
            }
            #pragma unroll
            for(unsigned r=0;r<4;r++) {
                #pragma unroll
                for(int offset=16;offset>0;offset>>=1) dot[r]+=__shfl_down_sync(0xffffffffu,dot[r],offset);
                unsigned query=first+r*8u+warp;
                if(lane==0) scores[(r*8u+warp)*tile_keys+j]=query<pc.T && start+j<=pc.base_position+query?dot[r]*scale:-3.4e38f;
            }
        }
        __syncthreads();
        for(unsigned i=threadIdx.x;i<count*72u;i+=blockDim.x)
            words[i]=vw[((size_t)start+i/72u)*stride_words+kv_head*72u+i%72u];
        #pragma unroll
        for(unsigned r=0;r<4;r++) {
            unsigned query=first+r*8u+warp;
            float m=-3.4e38f;
            for(unsigned j=lane;j<count;j+=32u) m=fmaxf(m,scores[(r*8u+warp)*tile_keys+j]);
            #pragma unroll
            for(int offset=16;offset>0;offset>>=1) m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,offset));
            float next=fmaxf(maximum[r],m),sum=0.0f;
            rescale[r]=expf(maximum[r]-next);maximum[r]=next;
            for(unsigned j=lane;j<count;j+=32u) {
                float weight=query<pc.T && start+j<=pc.base_position+query?expf(scores[(r*8u+warp)*tile_keys+j]-next):0.0f;
                scores[(r*8u+warp)*tile_keys+j]=weight;sum+=weight;
            }
            #pragma unroll
            for(int offset=16;offset>0;offset>>=1) sum+=__shfl_xor_sync(0xffffffffu,sum,offset);
            denominator[r]=denominator[r]*rescale[r]+sum;
        }
        __syncthreads();
        #pragma unroll
        for(unsigned d=0;d<8;d++) {
            #pragma unroll
            for(unsigned r=0;r<4;r++) acc[r][d]*=rescale[r];
            for(unsigned j=0;j<count;j++) {
                float value=zinc_kv_read(tile,j*256u+lane+d*32u);
                #pragma unroll
                for(unsigned r=0;r<4;r++) acc[r][d]+=scores[(r*8u+warp)*tile_keys+j]*value;
            }
        }
        __syncthreads();
    }
    float sink=sinks[pc.sink_offset+head];
    #pragma unroll
    for(unsigned r=0;r<4;r++) {
        unsigned query=first+r*8u+warp;
        float factor=1.0f;
        if(sink==sink) {
            float m=fmaxf(maximum[r],sink);
            factor=denominator[r]>0.0f?expf(maximum[r]-m):0.0f;
            denominator[r]=denominator[r]*factor+expf(sink-m);
        }
        factor=denominator[r]>0.0f?factor/denominator[r]:0.0f;
        size_t off=((size_t)query*pc.n_heads+head)*256u;
        #pragma unroll
        for(unsigned d=0;d<8;d++) if(query<pc.T) out[off+lane+d*32u]=acc[r][d]*factor;
    }
}

extern "C" __global__ void attention_causal_tiled(const float* q, const float* k, const float* v,
                                                  const float* sinks, float* out, AttnBatchPush pc) {
    unsigned head = blockIdx.x, t = blockIdx.y;
    if (t >= pc.T) return;
    unsigned kv_head = head / (pc.n_heads / pc.n_kv_heads);
    size_t kv_off = (size_t)kv_head * pc.head_dim;
    size_t q_off = ((size_t)t * pc.n_heads + head) * pc.head_dim;
    float scale = pc.attn_scale_bits ? __uint_as_float(pc.attn_scale_bits) : rsqrtf((float)pc.head_dim);
    zinc_attention_tiled(q + q_off, k + kv_off, v + kv_off, out + q_off, pc.head_dim,
        (size_t)pc.n_kv_heads * pc.head_dim, pc.base_position + t + 1u,
        scale, sinks[pc.sink_offset + head]);
}

extern "C" __global__ void attention_causal_batched(const float* q, const float* k, const float* v,
                                                    const float* sinks, float* out, AttnBatchPush pc ZINC_DYN_SMEM_PARAM) {
    ZINC_DYN_SMEM(float, s_scores);          // size = T floats (max causal length)
    __shared__ float s_m, s_rescale, s_inv;
    unsigned head = blockIdx.x;
    unsigned t = blockIdx.y;                      // query position
    if (t >= pc.T) return;
    unsigned seq_len = pc.base_position + t + 1u;
    unsigned tid = threadIdx.x;
    unsigned hd = pc.head_dim;
    unsigned kv_head = head / (pc.n_heads / pc.n_kv_heads);
    const float* qh = q + ((size_t)t * pc.n_heads + head) * hd;   // query t, head h
    float scale = pc.attn_scale_bits != 0u ? __uint_as_float(pc.attn_scale_bits) : rsqrtf((float)hd);

    // Pass 1: scores = scale*(q.k_i), track max.
    float lmax = -3.4e38f;
    for (unsigned i = tid; i < seq_len; i += blockDim.x) {
        const float* ki = k + ((size_t)i * pc.n_kv_heads + kv_head) * hd;
        float dot = 0.0f;
        for (unsigned d = 0; d < hd; d++) dot += qh[d] * ki[d];
        float score = dot * scale;
        s_scores[i] = score;
        lmax = fmaxf(lmax, score);
    }
    lmax = zinc_block_reduce_max(lmax);
    if (tid == 0) s_m = lmax;
    __syncthreads();
    float m = s_m;

    // Pass 2: e_i = exp(score_i - m), sum.
    float lsum = 0.0f;
    for (unsigned i = tid; i < seq_len; i += blockDim.x) {
        float e = expf(s_scores[i] - m);
        s_scores[i] = e;
        lsum += e;
    }
    lsum = zinc_block_reduce_sum(lsum);
    if (tid == 0) {
        float sum = lsum, rescale = 1.0f, final_sum = lsum;
        float sink_val = sinks[pc.sink_offset + head];
        if (sink_val == sink_val) {
            float sink_max = fmaxf(m, sink_val);
            rescale = (sum > 0.0f) ? expf(m - sink_max) : 0.0f;
            final_sum = sum * rescale + expf(sink_val - sink_max);
        }
        s_rescale = rescale;
        s_inv = (final_sum > 0.0f) ? 1.0f / final_sum : 0.0f;
    }
    __syncthreads();
    float rescale = s_rescale, inv = s_inv;

    // Pass 3: out[t,head,d] = (sum_i e_i V[i,d]) * rescale * inv.
    for (unsigned d = tid; d < hd; d += blockDim.x) {
        float acc = 0.0f;
        for (unsigned i = 0; i < seq_len; i++)
            acc += s_scores[i] * v[((size_t)i * pc.n_kv_heads + kv_head) * hd + d];
        out[((size_t)t * pc.n_heads + head) * hd + d] = acc * rescale * inv;
    }
}

// ---- attention_causal_batched_v2 — coalesced qwen prefill attention ----------
// Coalesced twin of attention_causal_batched: pass 1 is WARP-PER-KEY (32 lanes
// cooperate on one key's head_dim dot, contiguous ki reads + warp-shuffle reduce)
// instead of thread-per-key strided reads. Query row staged in shared. Pass 2
// (attention sinks / rescale) and pass 3 are byte-for-byte the naive kernel's.
// NOT bit-identical (pass-1 reduction reorder) -> token-tolerance. Opt via
// ZINC_ATTN_V2. Dynamic shared = (T + head_dim) floats.
extern "C" __global__ void attention_causal_batched_v2(const float* q, const float* k, const float* v,
                                                       const float* sinks, float* out, AttnBatchPush pc ZINC_DYN_SMEM_PARAM) {
    ZINC_DYN_SMEM(float, smem2);
    float* s_scores = smem2;              // [base_position + T]
    float* qsh = smem2 + pc.base_position + pc.T; // [head_dim]
    __shared__ float s_m, s_rescale, s_inv;
    unsigned head = blockIdx.x;
    unsigned t = blockIdx.y;
    if (t >= pc.T) return;
    unsigned seq_len = pc.base_position + t + 1u;
    unsigned tid = threadIdx.x, hd = pc.head_dim, nthr = blockDim.x;
    unsigned kv_head = head / (pc.n_heads / pc.n_kv_heads);
    const float* qh = q + ((size_t)t * pc.n_heads + head) * hd;
    float scale = pc.attn_scale_bits != 0u ? __uint_as_float(pc.attn_scale_bits) : rsqrtf((float)hd);

    for (unsigned d = tid; d < hd; d += nthr) qsh[d] = qh[d];
    __syncthreads();

    // Pass 1: warp-per-key coalesced dot -> s_scores[i].
    unsigned warp = tid >> 5, lane = tid & 31u, nwarp = nthr >> 5;
    for (unsigned i = warp; i < seq_len; i += nwarp) {
        const float* ki = k + ((size_t)i * pc.n_kv_heads + kv_head) * hd;
        float p = 0.0f;
        for (unsigned d = lane; d < hd; d += 32u) p += qsh[d] * ki[d];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) p += __shfl_down_sync(0xffffffffu, p, o);
        if (lane == 0u) s_scores[i] = p * scale;
    }
    __syncthreads();

    // Pass 1b: block max.
    float lmax = -3.4e38f;
    for (unsigned i = tid; i < seq_len; i += nthr) lmax = fmaxf(lmax, s_scores[i]);
    lmax = zinc_block_reduce_max(lmax);
    if (tid == 0) s_m = lmax;
    __syncthreads();
    float m = s_m;

    // Pass 2: exp + sum, with attention sinks (byte-for-byte the naive kernel).
    float lsum = 0.0f;
    for (unsigned i = tid; i < seq_len; i += nthr) {
        float e = expf(s_scores[i] - m);
        s_scores[i] = e;
        lsum += e;
    }
    lsum = zinc_block_reduce_sum(lsum);
    if (tid == 0) {
        float sum = lsum, rescale = 1.0f, final_sum = lsum;
        float sink_val = sinks[pc.sink_offset + head];
        if (sink_val == sink_val) {
            float sink_max = fmaxf(m, sink_val);
            rescale = (sum > 0.0f) ? expf(m - sink_max) : 0.0f;
            final_sum = sum * rescale + expf(sink_val - sink_max);
        }
        s_rescale = rescale;
        s_inv = (final_sum > 0.0f) ? 1.0f / final_sum : 0.0f;
    }
    __syncthreads();
    float rescale = s_rescale, inv = s_inv;

    // Pass 3: out[t,head,d] = (sum_i e_i V[i,d]) * rescale * inv (unchanged).
    // Unrolling keeps the serial add order but lets V loads run ahead.
    for (unsigned d = tid; d < hd; d += nthr) {
        float acc = 0.0f;
        #pragma unroll 8
        for (unsigned i = 0; i < seq_len; i++)
            acc += s_scores[i] * v[((size_t)i * pc.n_kv_heads + kv_head) * hd + d];
        out[((size_t)t * pc.n_heads + head) * hd + d] = acc * rescale * inv;
    }
}

// ---- deinterleave_qgate_batched (Effort 26 T0: batched-prefill twin) ---------
// Batched twin of deinterleave_qgate over T prompt tokens. qfull is token-major
// [T, 2*q_dim] (each token's row is [Q0,g0,Q1,g1,...] interleaved per head);
// split into contiguous token-major q_out / gate_out (each [T, q_dim]). Block
// (chunk=blockIdx.x, token=blockIdx.y); identical per-element math to the
// single-token kernel.
struct DeintBatchPush { unsigned head_dim, n_head, T; };
extern "C" __global__ void deinterleave_qgate_batched(const float* qfull, float* q_out, float* gate_out, DeintBatchPush pc) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned t = blockIdx.y;
    unsigned total = pc.n_head * pc.head_dim;        // = q_dim
    if (i >= total || t >= pc.T) return;
    unsigned h = i / pc.head_dim;
    unsigned d = i % pc.head_dim;
    unsigned src = t * 2u * total + h * 2u * pc.head_dim + d;
    q_out[(size_t)t * total + i]    = qfull[src];
    gate_out[(size_t)t * total + i] = qfull[src + pc.head_dim];
}

// ---- rope_batched (Effort 26 T0: batched-prefill twin of rope) --------------
// Batched twin of `rope` over T prompt tokens. x/y token-major [T, n_heads*stride];
// block (head=blockIdx.x, token=blockIdx.y) rotates head `head` of token `t` at
// sequence position base_position+t. Identical per-(head,position) math to `rope`.
struct RopeBatchPush { unsigned stride, rope_dim, n_heads, base_position, freq_base_bits, attn_scale_bits; };
extern "C" __global__ void rope_batched(const float* x, float* y, const float* inv_freq, RopeBatchPush pc) {
    unsigned tid = threadIdx.x;
    unsigned head = blockIdx.x;
    unsigned t = blockIdx.y;
    unsigned base = ((size_t)t * pc.n_heads + head) * pc.stride;
    unsigned position = pc.base_position + t;
    unsigned half_rot = pc.rope_dim >> 1;
    float freq_base = __uint_as_float(pc.freq_base_bits);
    float attn_scale = pc.attn_scale_bits != 0u ? __uint_as_float(pc.attn_scale_bits) : 1.0f;
    bool use_buf = (pc.freq_base_bits == 0u);
    for (unsigned i = tid; i < half_rot; i += blockDim.x) {
        float xi = x[base + i];
        float xih = x[base + i + half_rot];
        float freq_i = use_buf ? inv_freq[i]
                               : (1.0f / powf(freq_base, (float)(2u * i) / (float)pc.rope_dim));
        float theta = (float)position * freq_i;
        float ct = cosf(theta) * attn_scale;
        float st = sinf(theta) * attn_scale;
        y[base + i] = xi * ct - xih * st;
        y[base + i + half_rot] = xi * st + xih * ct;
    }
    for (unsigned i = pc.rope_dim + tid; i < pc.stride; i += blockDim.x)
        y[base + i] = x[base + i];
}

// ---- kv_cache_write_batched (Effort 26 T0: batched-prefill twin) ------------
// Batched twin of kv_cache_write over T prompt tokens. k_src/v_src token-major
// [T, kv_dim]; token t writes into the KV cache at physical position dst_base+t
// (= (dst_base+t)*kv_dim). Block (chunk=blockIdx.x, token=blockIdx.y).
struct KvWriteBatchPush { unsigned kv_dim, dst_base, T; };

extern "C" __global__ void kv_cache_write_batched_q8(const float* k, ZincKvQ8* kd,
                                                     const float* v, ZincKvQ8* vd, KvWriteBatchPush pc) {
    unsigned block = blockIdx.x * (blockDim.x / 32u) + threadIdx.x / 32u;
    unsigned t = blockIdx.y + blockIdx.z * gridDim.y;
    if (t >= pc.T || block * 32u >= pc.kv_dim) return;
    size_t source = (size_t)t * pc.kv_dim + block * 32u;
    size_t target = ((size_t)pc.dst_base + t) * (pc.kv_dim / 32u) + block;
    zinc_kv_quantize(k + source, kd + target);
    zinc_kv_quantize(v + source, vd + target);
}
extern "C" __global__ void kv_cache_write_batched(const float* k_src, float* k_dst, const float* v_src, float* v_dst, KvWriteBatchPush pc) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned t = blockIdx.y;
    if (i >= pc.kv_dim || t >= pc.T) return;
    size_t dst = (size_t)(pc.dst_base + t) * pc.kv_dim + i;
    size_t src = (size_t)t * pc.kv_dim + i;
    k_dst[dst] = k_src[src];
    v_dst[dst] = v_src[src];
}

// ============================================================================
// Qwen4 (GGUF qwen4exp): BF16 matvec, hyper-connection mixers, PLE embedding.
// The hyper-connection residual keeps hc streams per token, stream-major:
// res[t][s * n + i]. Each kernel mirrors the reference implementation's qwen4exp graph op order.
// ============================================================================

// y[row] (+)= sum_k bf16(W[row][k]) * x[k]. grid = (M, T); a_offset is in bytes.
// Row `row` of token `tok`, by one 256-thread block.
__device__ __forceinline__ void zinc_dmmv_bf16_row(const unsigned short* w, const float* x, float* y, const DmmvPush& pc,
                                                   const unsigned row, const unsigned tok) {
    if (row >= pc.M) return;
    const unsigned short* wr = w + (pc.a_offset >> 1) + (size_t)row * pc.K;
    const float* xr = x + (pc.x_offset >> 2) + (size_t)tok * pc.K;
    float sum = 0.0f;
    if (((pc.K & 7u) == 0u) && ((((size_t)wr) | ((size_t)xr)) & 15u) == 0u) {
        // Eight weights per 16-byte load.
        const uint4* w8 = (const uint4*)wr;
        const float4* x4 = (const float4*)xr;
        for (unsigned k = threadIdx.x; k < (pc.K >> 3); k += blockDim.x) {
            const uint4 q = w8[k];
            const float4 a = x4[2u * k];
            const float4 b = x4[2u * k + 1u];
            sum += __uint_as_float(q.x << 16) * a.x + __uint_as_float(q.x & 0xffff0000u) * a.y +
                   __uint_as_float(q.y << 16) * a.z + __uint_as_float(q.y & 0xffff0000u) * a.w +
                   __uint_as_float(q.z << 16) * b.x + __uint_as_float(q.z & 0xffff0000u) * b.y +
                   __uint_as_float(q.w << 16) * b.z + __uint_as_float(q.w & 0xffff0000u) * b.w;
        }
    } else {
        const unsigned* wrow = (const unsigned*)wr;
        const float2* xrow = (const float2*)xr;
        for (unsigned k = threadIdx.x; k < (pc.K >> 1); k += blockDim.x) {
            const unsigned pair = wrow[k];
            const float2 xv = xrow[k];
            sum += __uint_as_float(pair << 16) * xv.x + __uint_as_float(pair & 0xffff0000u) * xv.y;
        }
    }
    sum = zinc_block_reduce_sum_full(sum); // 256 threads; only whole blocks return early
    if (threadIdx.x == 0) {
        const size_t yi = (pc.y_offset >> 2) + (size_t)tok * pc.M + row;
        if (pc.acc_mode != 0u) y[yi] += sum; else y[yi] = sum;
    }
}
extern "C" __global__ void dmmv_bf16(const unsigned short* w, const float* x, float* y, DmmvPush pc) {
    zinc_dmmv_bf16_row(w, x, y, pc, blockIdx.x, blockIdx.y);
}
// Two BF16 matvecs of one input in one launch: blocks below a.M are dmmv_bf16's
// rows of w0 into y0, the rest its rows of w1 into y1, so each output matches
// that matrix's own dmmv_bf16 launch (256 threads) bit for bit. Qwen4 decode
// runs its QSA indexer's K and Q projections this way. grid = a.M + b.M.
struct DmmvBf16PairPush { DmmvPush a, b; };
extern "C" __global__ void dmmv_bf16_pair(const unsigned short* w0, const unsigned short* w1, const float* x, float* y0, float* y1,
                                          DmmvBf16PairPush pc) {
    if (blockIdx.x < pc.a.M) zinc_dmmv_bf16_row(w0, x, y0, pc.a, blockIdx.x, 0u);
    else zinc_dmmv_bf16_row(w1, x, y1, pc.b, blockIdx.x - pc.a.M, 0u);
}

// dmmv_bf16 over B tokens (a speculative verify): each weight load serves all
// B tokens. Per token the arithmetic, thread mapping and reduction are
// dmmv_bf16's, or, launched with 64 threads, dmmv_multi4's BF16 rows', so the
// results are bit-identical to decode's. grid = M. With TR the B sums share
// one zinc_block_sums (bit-identical).
template<int B, bool TR = false>
__device__ __forceinline__ void dmmv_bf16_btok_impl(const unsigned short* w, const float* x, float* y, DmmvPush pc) {
    const unsigned row = blockIdx.x;
    if (row >= pc.M) return;
    const unsigned short* wr = w + (pc.a_offset >> 1) + (size_t)row * pc.K;
    const float* xr = x + (pc.x_offset >> 2);
    float sum[B];
    #pragma unroll
    for (int t = 0; t < B; t++) sum[t] = 0.0f;
    if (((pc.K & 7u) == 0u) && ((((size_t)wr) | ((size_t)xr)) & 15u) == 0u) {
        const uint4* w8 = (const uint4*)wr;
        for (unsigned k = threadIdx.x; k < (pc.K >> 3); k += blockDim.x) {
            const uint4 q = w8[k];
            #pragma unroll
            for (int t = 0; t < B; t++) {
                const float4* x4 = (const float4*)(xr + (size_t)t * pc.K);
                const float4 a = x4[2u * k];
                const float4 b = x4[2u * k + 1u];
                sum[t] += __uint_as_float(q.x << 16) * a.x + __uint_as_float(q.x & 0xffff0000u) * a.y +
                          __uint_as_float(q.y << 16) * a.z + __uint_as_float(q.y & 0xffff0000u) * a.w +
                          __uint_as_float(q.z << 16) * b.x + __uint_as_float(q.z & 0xffff0000u) * b.y +
                          __uint_as_float(q.w << 16) * b.z + __uint_as_float(q.w & 0xffff0000u) * b.w;
            }
        }
    } else {
        const unsigned* wrow = (const unsigned*)wr;
        for (unsigned k = threadIdx.x; k < (pc.K >> 1); k += blockDim.x) {
            const unsigned pair = wrow[k];
            #pragma unroll
            for (int t = 0; t < B; t++) {
                const float2 xv = ((const float2*)(xr + (size_t)t * pc.K))[k];
                sum[t] += __uint_as_float(pair << 16) * xv.x + __uint_as_float(pair & 0xffff0000u) * xv.y;
            }
        }
    }
    if constexpr (TR) {
        constexpr int C = zinc_btok_pad<B>();
        __shared__ float sh[32][C];
        float v[C];
        #pragma unroll
        for (int t = 0; t < C; t++) v[t] = t < B ? sum[t] : 0.0f;
        zinc_block_sums<C>(v, sh, [&](unsigned t, float r) {
            if (t < (unsigned)B) {
                const size_t yi = (pc.y_offset >> 2) + (size_t)t * pc.M + row;
                if (pc.acc_mode != 0u) y[yi] += r; else y[yi] = r;
            }
        });
    } else {
        #pragma unroll
        for (int t = 0; t < B; t++) {
            const float r = zinc_block_reduce_sum(sum[t]);
            if (threadIdx.x == 0) {
                const size_t yi = (pc.y_offset >> 2) + (size_t)t * pc.M + row;
                if (pc.acc_mode != 0u) y[yi] += r; else y[yi] = r;
            }
            __syncthreads();
        }
    }
}
extern "C" __global__ void dmmv_bf16_btok2(const unsigned short* w, const float* x, float* y, DmmvPush pc) { dmmv_bf16_btok_impl<2>(w, x, y, pc); }
extern "C" __global__ void dmmv_bf16_btok3(const unsigned short* w, const float* x, float* y, DmmvPush pc) { dmmv_bf16_btok_impl<3>(w, x, y, pc); }
extern "C" __global__ void dmmv_bf16_btok4(const unsigned short* w, const float* x, float* y, DmmvPush pc) { dmmv_bf16_btok_impl<4>(w, x, y, pc); }
extern "C" __global__ void dmmv_bf16_btok5(const unsigned short* w, const float* x, float* y, DmmvPush pc) { dmmv_bf16_btok_impl<5>(w, x, y, pc); }
extern "C" __global__ void dmmv_bf16_btok6(const unsigned short* w, const float* x, float* y, DmmvPush pc) { dmmv_bf16_btok_impl<6>(w, x, y, pc); }
extern "C" __global__ void dmmv_bf16_btok7(const unsigned short* w, const float* x, float* y, DmmvPush pc) { dmmv_bf16_btok_impl<7>(w, x, y, pc); }
extern "C" __global__ void dmmv_bf16_btok8(const unsigned short* w, const float* x, float* y, DmmvPush pc) { dmmv_bf16_btok_impl<8>(w, x, y, pc); }
#define ZINC_BF16_BTOK_TR(B) \
    extern "C" __global__ void dmmv_bf16_btok##B##_tr(const unsigned short* w, const float* x, float* y, DmmvPush pc) { dmmv_bf16_btok_impl<B, true>(w, x, y, pc); }
ZINC_BF16_BTOK_TR(2)
ZINC_BF16_BTOK_TR(3)
ZINC_BF16_BTOK_TR(4)
ZINC_BF16_BTOK_TR(5)
ZINC_BF16_BTOK_TR(6)
ZINC_BF16_BTOK_TR(7)
ZINC_BF16_BTOK_TR(8)
#undef ZINC_BF16_BTOK_TR

struct Qwen4CountPush { unsigned n; };

// Widen BF16 to F32, so a BF16 projection over many tokens can run as an SGEMM.
// grid = ceil(n/256).
extern "C" __global__ void bf16_to_f32(const unsigned short* src, float* dst, Qwen4CountPush pc) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < pc.n) dst[i] = __uint_as_float((unsigned)src[i] << 16);
}

// BF16 to F16 for the prefill half-GEMM weight cache. Normal-range BF16 values
// convert exactly (F16 keeps more mantissa bits); magnitudes below 2^-14 lose
// precision and below 2^-24 flush to zero. grid = ceil(n/256).
extern "C" __global__ void bf16_to_f16(const unsigned short* src, half* dst, Qwen4CountPush pc) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < pc.n) dst[i] = __float2half(__uint_as_float((unsigned)src[i] << 16));
}

// f16_out: the grouped norms also write xn as F16 for the prefill half GEMM.
// f16_out bit 0: the grouped norms also write xn as F16 (xn16). Bit 1: they
// write no F32 xn, only each row's 1/rms to rinv[t * hc + s], from which
// qwen4_hc_up_mix_wmma recomputes xn bit for bit.
struct Qwen4HcPush { unsigned n, hc, rank, stride; float eps; unsigned f16_out; };

// The residual streams start as hc copies of the embedding. grid = (ceil(n/256), T).
extern "C" __global__ void qwen4_hc_init(const float* x, float* res, Qwen4HcPush pc) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pc.n) return;
    const unsigned t = blockIdx.y;
    const float v = x[(size_t)t * pc.n + i];
    float* r = res + (size_t)t * pc.hc * pc.n;
    for (unsigned s = 0; s < pc.hc; ++s) r[s * pc.n + i] = v;
}

// Grouped RMSNorm: each stream is normalized on its own and scaled by its own
// gamma slice (the converter already folded gamma to 1 + w). grid = (hc, T).
extern "C" __global__ void qwen4_hc_norm(const float* res, const float* w, float* xn, half* xn16, float* rinv_out, Qwen4HcPush pc) {
    const unsigned s = blockIdx.x;
    const size_t base = (size_t)blockIdx.y * pc.hc * pc.n + (size_t)s * pc.n;
    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < pc.n; i += blockDim.x) {
        const float v = res[base + i];
        ss += v * v;
    }
    ss = zinc_block_reduce_sum_all(ss);
    const float rinv = rsqrtf(ss / (float)pc.n + pc.eps);
    const bool f32_out = (pc.f16_out & 2u) == 0u;
    if (!f32_out && threadIdx.x == 0) rinv_out[(size_t)blockIdx.y * pc.hc + s] = rinv;
    for (unsigned i = threadIdx.x; i < pc.n; i += blockDim.x) {
        const float v = (res[base + i] * rinv) * w[s * pc.n + i];
        if (f32_out) xn[base + i] = v;
        if ((pc.f16_out & 1u) != 0u) xn16[base + i] = __float2half(v);
    }
}

// After the down(+inject) projection, each token row of `lo` holds `rank`
// low-rank values and then hc inject values (`stride` in all). Writes
// silu(lo / hc) packed `rank` per token to `act` for the up projection, and
// scales the inject values by 1 / hc in place. grid = (ceil(stride/256), T).
extern "C" __global__ void qwen4_hc_lo(float* lo, float* act, Qwen4HcPush pc) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= pc.stride) return;
    const size_t t = blockIdx.y;
    float* p = lo + t * pc.stride + j;
    const float v = *p * (1.0f / (float)pc.hc);
    if (j < pc.rank) act[t * pc.rank + j] = v / (1.0f + expf(-v));
    else *p = v;
}

// splitk_reduce of the hc down projection's K-slice partials (when parts > 0;
// otherwise lo already holds the sums), then qwen4_hc_lo, with the low-rank
// activations also written as F16 (f32_to_f16's conversion) for the up-mix
// GEMM. lo, act and act16 end bit for bit as the three kernels leave them.
// P = [parts][T * stride]. grid = (ceil(stride / 256), T), block = 256.
struct Qwen4HcLoF16Push { unsigned hc, rank, stride, parts, n_tot, act_off; };
extern "C" __global__ void qwen4_hc_lo_f16(const float* P, float* lo, float* act, half* act16, Qwen4HcLoF16Push pc) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= pc.stride) return;
    const size_t t = blockIdx.y;
    float* p = lo + t * pc.stride + j;
    float sum;
    if (pc.parts > 0u) {
        sum = 0.0f;
        for (unsigned z = 0; z < pc.parts; ++z) sum += P[(size_t)z * pc.n_tot + t * pc.stride + j];
    } else {
        sum = *p;
    }
    const float v = sum * (1.0f / (float)pc.hc);
    if (j < pc.rank) {
        const float a = v / (1.0f + expf(-v));
        act[t * pc.rank + j] = a;
        act16[pc.act_off + t * pc.rank + j] = zinc_f32_stored_to_f16(a);
        if (pc.parts > 0u) *p = sum;
    } else {
        *p = v;
    }
}

// mixed[t][i] = mean_s(xn[t][s*n+i] * sigmoid(gate[t][s*n+i])). Also clears the
// block accumulator that the following token mixer or FFN adds its output to.
// grid = (ceil(n/256), T).
extern "C" __global__ void qwen4_hc_mix(const float* xn, const float* gate, float* mixed, float* acc, Qwen4HcPush pc) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pc.n) return;
    const size_t t = blockIdx.y;
    const float* xr = xn + t * pc.hc * pc.n;
    const float* gr = gate + t * pc.hc * pc.n;
    float sum = 0.0f;
    for (unsigned s = 0; s < pc.hc; ++s) {
        const float g = gr[s * pc.n + i];
        sum += xr[s * pc.n + i] * (1.0f / (1.0f + expf(-g)));
    }
    mixed[t * pc.n + i] = sum * (1.0f / (float)pc.hc);
    if (acc) acc[t * pc.n + i] = 0.0f;
}

// res[t][s*n+i] += out[t][i] * 2 * sigmoid(inject[t][s]); inject lives at
// lo[t * stride + rank + s] (already scaled by 1 / hc). grid = (ceil(n/256), T).
extern "C" __global__ void qwen4_hc_combine(float* res, const float* out, const float* lo, Qwen4HcPush pc) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pc.n) return;
    const size_t t = blockIdx.y;
    const float o = out[t * pc.n + i];
    const float* inj = lo + t * pc.stride + pc.rank;
    float* r = res + t * pc.hc * pc.n;
    for (unsigned s = 0; s < pc.hc; ++s) {
        const float w = (1.0f / (1.0f + expf(-inj[s]))) * 2.0f;
        r[s * pc.n + i] += o * w;
    }
}

// Combine, then the next mixer's grouped norm, in one pass:
// res[t][s] += out[t] * 2 * sigmoid(inject[t][s]); xn[t][s] = rms_norm(res[t][s]) * w[s].
// The inject values belong to the mixer that fed the block (`stride`, `rank`);
// `w` is the next mixer's norm. Each block owns one (stream, token) row, so the
// second pass reads back only its own writes. The arithmetic is that of
// qwen4_hc_combine then qwen4_hc_norm, so at the same block size the result
// is bit for bit the same. grid = (hc, T).
extern "C" __global__ void qwen4_hc_combine_norm(float* res, const float* out, const float* lo, const float* w, float* xn,
                                                 half* xn16, float* rinv_out, Qwen4HcPush pc) {
    const unsigned s = blockIdx.x;
    const size_t t = blockIdx.y;
    const size_t base = t * pc.hc * pc.n + (size_t)s * pc.n;
    const float inj = lo[t * pc.stride + pc.rank + s];
    const float scale = (1.0f / (1.0f + expf(-inj))) * 2.0f;
    const float* o = out + t * pc.n;
    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < pc.n; i += blockDim.x) {
        const float r = res[base + i] + o[i] * scale;
        res[base + i] = r;
        ss += r * r;
    }
    ss = zinc_block_reduce_sum_all(ss);
    const float rinv = rsqrtf(ss / (float)pc.n + pc.eps);
    const bool f32_out = (pc.f16_out & 2u) == 0u;
    if (!f32_out && threadIdx.x == 0) rinv_out[t * pc.hc + s] = rinv;
    for (unsigned i = threadIdx.x; i < pc.n; i += blockDim.x) {
        const float v = (res[base + i] * rinv) * w[s * pc.n + i];
        if (f32_out) xn[base + i] = v;
        if ((pc.f16_out & 1u) != 0u) xn16[base + i] = __float2half(v);
    }
}

#if defined(ZINC_ROCM) && !defined(ZINC_INTEL) // gfx12 WMMA: not built for Intel
// Prefill twin of qwen4_hc_up_mix. The up projection runs on the matrix cores
// (F16 inputs, F32 accumulation, like the hipBLAS GEMM it replaces) and the
// mix follows in registers, so the hc x n gate values of a token never reach
// memory:
//   gate[t][s*n+i] = w16[s*n+i] . act16[t]
//   mixed[t][i] = mean_s(xn[t][s*n+i] * sigmoid(gate[t][s*n+i])); acc[t][i] = 0
// The acc store is made only with acc_zero: the host leaves it out when the
// block's next write to acc overwrites it or reads it as zero.
// w16 = [4*n, rank] F16, act16 = [T, rank] F16 (silu of the low-rank values).
// xn is not read but recomputed from the residual streams as the grouped norm
// computed it, (res * rinv[t * 4 + s]) * wn, so its F32 copy is never stored.
// A wave owns 16 values of i and 32 tokens for all four streams; eight waves
// share a block. hc == 4, n % 128 == 0, rank % 64 == 0.
// act16 is read from act_off halves in. x16_mode 1 also writes mixed as
// f32_to_f16 converts it, to x16[t * n + i]; 2 writes f32_split_f16's hi
// half there and its lo half x16_lo halves further: the block's projections
// then skip their conversion launch. x16 and act16 may share an allocation;
// the regions are disjoint.
// qwen4_hc_up_mix_wmma_q8 also stores mixed as quantize_act_q8_0 quantizes
// it on ROCm, into q8 (its MMQ layout, [n / 128][T][144 bytes]): a block's
// 128 columns are one 128-value tile, so the FFN's routed experts skip that
// launch. Each 32-value group goes through the quantizer's own steps on one
// wave's lanes, lane l holding value l, as in the quantizer.
// grid = (n / 128, ceil(T / 32)), block = 256.
struct HcUpMixWmmaPush { unsigned n, T, rank, act_off, x16_mode, x16_lo, acc_zero; };
template <bool Q8>
__device__ __forceinline__ void zinc_hc_up_mix_wmma(
    const half* __restrict__ w16, const half* __restrict__ act16, const float* __restrict__ res,
    const float* __restrict__ rinv, const float* __restrict__ wn, float* __restrict__ mixed, float* __restrict__ acc,
    half* x16, unsigned char* q8, HcUpMixWmmaPush pc) {
    constexpr unsigned QP = 132u; // floats per token row of the Q8 tile: 128 + 4 against bank conflicts
    __shared__ __attribute__((aligned(16))) float q8_tile[Q8 ? 32u * QP : 4u];
    typedef _Float16 zinc_h8 __attribute__((ext_vector_type(8)));
    typedef float zinc_f8 __attribute__((ext_vector_type(8)));
    const unsigned lane = threadIdx.x & 31u;
    const unsigned r = lane & 15u;
    // Any K order gives the same sum, so each lane takes 32 consecutive K of
    // every 64 (lanes 16-31 the second 32) and feeds them to four WMMAs:
    // whole cache lines per row instead of 16 bytes of one per step.
    const unsigned kh = (lane >> 4) * 32u;
    const unsigned i0 = blockIdx.x * 128u + (threadIdx.x >> 5) * 16u;
    const unsigned ta = blockIdx.y * 32u + r, tb = ta + 16u;
    const bool va = ta < pc.T, vb = tb < pc.T;
    const _Float16* wr = (const _Float16*)w16 + (size_t)(i0 + r) * pc.rank + kh;
    const size_t wstream = (size_t)pc.n * pc.rank;
    const _Float16* aa = (const _Float16*)act16 + pc.act_off + (size_t)(va ? ta : 0u) * pc.rank + kh;
    const _Float16* ab = (const _Float16*)act16 + pc.act_off + (size_t)(vb ? tb : 0u) * pc.rank + kh;
    zinc_f8 c[4][2];
#pragma unroll
    for (unsigned s = 0; s < 4u; ++s) { c[s][0] = (zinc_f8){}; c[s][1] = (zinc_f8){}; }
    const zinc_h8 zero8 = {};
    for (unsigned k = 0; k < pc.rank; k += 64u) {
        zinc_h8 b0[4], b1[4];
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            b0[j] = va ? *(const zinc_h8*)(aa + k + 8u * j) : zero8;
            b1[j] = vb ? *(const zinc_h8*)(ab + k + 8u * j) : zero8;
        }
#pragma unroll
        for (unsigned s = 0; s < 4u; ++s) {
            zinc_h8 a[4];
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j) a[j] = *(const zinc_h8*)(wr + s * wstream + k + 8u * j);
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j) {
                c[s][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a[j], b0[j], c[s][0]);
                c[s][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a[j], b1[j], c[s][1]);
            }
        }
    }
    // A lane holds token column r of each tile and rows (lane >> 4) * 8 + l.
    const unsigned ib = i0 + (lane >> 4) * 8u;
#pragma unroll
    for (unsigned f = 0; f < 2u; ++f) {
        const unsigned t = f == 0u ? ta : tb;
        if (t >= pc.T) continue;
        const float* rr = res + (size_t)t * 4u * pc.n + ib;
        float sum[8];
#pragma unroll
        for (unsigned l = 0; l < 8u; ++l) sum[l] = 0.0f;
#pragma unroll
        for (unsigned s = 0; s < 4u; ++s) {
            const float ri = rinv[(size_t)t * 4u + s];
            const float4 r0 = *(const float4*)(rr + s * pc.n), r1 = *(const float4*)(rr + s * pc.n + 4u);
            const float4 w0 = *(const float4*)(wn + s * pc.n + ib), w1 = *(const float4*)(wn + s * pc.n + ib + 4u);
            const float xv[8] = { (r0.x * ri) * w0.x, (r0.y * ri) * w0.y, (r0.z * ri) * w0.z, (r0.w * ri) * w0.w,
                                  (r1.x * ri) * w1.x, (r1.y * ri) * w1.y, (r1.z * ri) * w1.z, (r1.w * ri) * w1.w };
#pragma unroll
            for (unsigned l = 0; l < 8u; ++l) sum[l] += xv[l] * (1.0f / (1.0f + expf(-c[s][f][l])));
        }
        float* mo = mixed + (size_t)t * pc.n + ib;
        float v[8];
#pragma unroll
        for (unsigned l = 0; l < 8u; ++l) v[l] = sum[l] * 0.25f;
        *(float4*)mo = make_float4(v[0], v[1], v[2], v[3]);
        *(float4*)(mo + 4u) = make_float4(v[4], v[5], v[6], v[7]);
        if constexpr (Q8) {
            float* qr = q8_tile + (t - blockIdx.y * 32u) * QP + (ib - blockIdx.x * 128u);
            *(float4*)qr = make_float4(v[0], v[1], v[2], v[3]);
            *(float4*)(qr + 4u) = make_float4(v[4], v[5], v[6], v[7]);
        }
        if (pc.x16_mode != 0u) {
            // The stored F32 values, rounded as f32_to_f16 / f32_split_f16 round
            // them: f32_to_f16 stores __float2half(x), f32_split_f16
            // __float2half_rn(x) and __float2half_rn(x - hi), all round to
            // nearest even, so hi and lo are their halves bit for bit (prefill
            // logits match main's byte for byte). The empty
            // asm makes the conversion read x as stored: without it the compiler
            // may fuse the 0.25 multiply into it (v_fma_mix rounds once).
            typedef unsigned short zinc_u16x8 __attribute__((ext_vector_type(8)));
            zinc_u16x8 hi, lo;
#pragma unroll
            for (unsigned l = 0; l < 8u; ++l) {
                float x = v[l];
                asm volatile("" : "+v"(x));
                const half h = __float2half_rn(x);
                hi[l] = __half_as_ushort(h);
                lo[l] = __half_as_ushort(__float2half_rn(x - __half2float(h)));
            }
            const size_t o = (size_t)t * pc.n + ib;
            *(zinc_u16x8*)((unsigned short*)x16 + o) = hi;
            if (pc.x16_mode == 2u) *(zinc_u16x8*)((unsigned short*)x16 + pc.x16_lo + o) = lo;
        }
        if (pc.acc_zero != 0u) {
            float* ao = acc + (size_t)t * pc.n + ib;
            *(float4*)ao = make_float4(0.f, 0.f, 0.f, 0.f);
            *(float4*)(ao + 4u) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    if constexpr (Q8) {
        // quantize_act_q8_0's ROCm steps for the block's 32 tokens x 4 groups,
        // one group per wave at a time.
        __syncthreads();
        for (unsigned gi = threadIdx.x >> 5; gi < 128u; gi += 8u) {
            const unsigned tt = gi >> 2, g = gi & 3u, t = blockIdx.y * 32u + tt;
            if (t >= pc.T) continue; // the whole wave
            const float val = q8_tile[tt * QP + g * 32u + lane];
            float av = fabsf(val), sv = val;
            for (int o = 16; o > 0; o >>= 1) {
                av = fmaxf(av, __shfl_xor_sync(0xFFFFFFFFu, av, o));
                sv += __shfl_xor_sync(0xFFFFFFFFu, sv, o);
            }
            float d = av / 127.0f;
            const float scale = 127.0f / fmaxf(av, 1e-5f);
            const int q = max(-127, min(127, __float2int_rn(val * scale)));
            unsigned char* out_base = q8 + ((size_t)blockIdx.x * pc.T + t) * 144u;
            if (lane == 0u) {
                // Round the stored F32 values, as the quantizer's separate
                // conversions do (no fused v_fma_mix).
                asm volatile("" : "+v"(d), "+v"(sv));
                const unsigned short dh = zinc_float_to_half(d);
                const unsigned short sh = zinc_float_to_half(sv);
                out_base[g * 4u] = (unsigned char)(dh & 0xFF);
                out_base[g * 4u + 1] = (unsigned char)(dh >> 8);
                out_base[g * 4u + 2] = (unsigned char)(sh & 0xFF);
                out_base[g * 4u + 3] = (unsigned char)(sh >> 8);
            }
            out_base[16u + g * 32u + lane] = (unsigned char)q;
        }
    }
}
extern "C" __global__ __launch_bounds__(256) void qwen4_hc_up_mix_wmma(
    const half* __restrict__ w16, const half* __restrict__ act16, const float* __restrict__ res,
    const float* __restrict__ rinv, const float* __restrict__ wn, float* __restrict__ mixed, float* __restrict__ acc,
    half* x16, HcUpMixWmmaPush pc) {
    zinc_hc_up_mix_wmma<false>(w16, act16, res, rinv, wn, mixed, acc, x16, nullptr, pc);
}
extern "C" __global__ __launch_bounds__(256) void qwen4_hc_up_mix_wmma_q8(
    const half* __restrict__ w16, const half* __restrict__ act16, const float* __restrict__ res,
    const float* __restrict__ rinv, const float* __restrict__ wn, float* __restrict__ mixed, float* __restrict__ acc,
    half* x16, unsigned char* q8, HcUpMixWmmaPush pc) {
    zinc_hc_up_mix_wmma<true>(w16, act16, res, rinv, wn, mixed, acc, x16, q8, pc);
}
#elif !defined(ZINC_INTEL) // NVRTC builds no-argument stubs
extern "C" __global__ void qwen4_hc_up_mix_wmma() {}
extern "C" __global__ void qwen4_hc_up_mix_wmma_q8() {}
#endif

// Fused mixer tail for small token counts, replacing qwen4_hc_lo, the up
// projection and qwen4_hc_mix: act = silu(lo[0:rank] / hc); gate = W_up[s*n + i]
// . act for each stream s; mixed[i] = mean_s(xn[s*n+i] * sigmoid(gate));
// acc[i] = 0. Block 0 of each token also scales that token's inject values by
// 1 / hc in place, as qwen4_hc_lo does; no other block reads them. One 32-lane
// group per output i, eight columns per lane, so rank must be 256. W_up is
// Q8_0 (wtype 0) or BF16 (wtype 1). grid = (ceil(n/8), T), block = 256.
struct Qwen4UpMixPush { unsigned n, hc, rank, stride, wtype; };

// One lane's eight columns (from k0) of up-weight row `row`, loaded; and its
// part of that row's dot with act. qwen4_hc_up_mix loads four streams' rows
// before using any, the first four before it computes act, so a warp waits on
// memory about once instead of once per row; each row's arithmetic is the
// same. (qwen4_hc_up_mix_tok<B> keeps one row at a time: with B tokens'
// activations live, the same loads measured slower from B = 4.)
struct ZincUpMixRow { uint4 b; float d, q[8]; };
__device__ __forceinline__ ZincUpMixRow zinc_up_mix_load(const unsigned char* w, Qwen4UpMixPush pc, size_t row, unsigned k0) {
    ZincUpMixRow r;
    if (pc.wtype == 1u) {
        r.b = *(const uint4*)(w + row * pc.rank * 2u + k0 * 2u);
    } else {
        const unsigned char* blk = w + row * (pc.rank / 32u) * 34u + (k0 >> 5) * 34u;
        r.d = zinc_half_to_float(*(const unsigned short*)blk);
        const signed char* qs = (const signed char*)(blk + 2u + (k0 & 31u));
#pragma unroll
        for (unsigned k = 0; k < 8u; ++k) r.q[k] = (float)qs[k];
    }
    return r;
}
__device__ __forceinline__ float zinc_up_mix_dot(const ZincUpMixRow& r, unsigned wtype, const float* a) {
    float dot = 0.0f;
    if (wtype == 1u) {
        const unsigned u[4] = {r.b.x, r.b.y, r.b.z, r.b.w};
#pragma unroll
        for (unsigned k = 0; k < 4u; ++k)
            dot += __uint_as_float(u[k] << 16) * a[2u * k] + __uint_as_float(u[k] & 0xffff0000u) * a[2u * k + 1u];
    } else {
#pragma unroll
        for (unsigned k = 0; k < 8u; ++k) dot += r.q[k] * a[k];
        {
            // Unfused: hipRTC would otherwise fold the scale into the
            // reduction's first add.
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
            dot *= r.d;
        }
    }
    return dot;
}

extern "C" __global__ void qwen4_hc_up_mix(const unsigned char* w, float* lo, const float* xn, float* mixed, float* acc,
                                           Qwen4UpMixPush pc) {
    __shared__ float act[256];
    const size_t t = blockIdx.y;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const unsigned k0 = lane * 8u;
    const float* xr = xn + t * pc.hc * pc.n;
    // The first four streams' rows do not depend on act: they load while
    // act is computed.
    const bool early = i < pc.n && pc.hc >= 4u;
    ZincUpMixRow r[4];
    float x[4];
    if (early)
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            r[j] = zinc_up_mix_load(w, pc, (size_t)j * pc.n + i, k0);
            x[j] = xr[(size_t)j * pc.n + i];
        }
    for (unsigned j = threadIdx.x; j < pc.rank; j += blockDim.x) {
        const float v = lo[t * pc.stride + j] * (1.0f / (float)pc.hc);
        act[j] = v / (1.0f + expf(-v));
    }
    if (blockIdx.x == 0u)
        for (unsigned j = pc.rank + threadIdx.x; j < pc.stride; j += blockDim.x)
            lo[t * pc.stride + j] *= 1.0f / (float)pc.hc;
    __syncthreads();
    if (i >= pc.n) return;
    float a[8];
#pragma unroll
    for (unsigned k = 0; k < 8u; ++k) a[k] = act[k0 + k];
    float sum = 0.0f;
    unsigned s = 0u;
    for (; s + 4u <= pc.hc; s += 4u) {
        if (s > 0u)
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j) {
                r[j] = zinc_up_mix_load(w, pc, (size_t)(s + j) * pc.n + i, k0);
                x[j] = xr[(size_t)(s + j) * pc.n + i];
            }
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            const float dot = zinc_warp_reduce_sum(zinc_up_mix_dot(r[j], pc.wtype, a)); // valid in lane 0, the only writer
            sum += x[j] * (1.0f / (1.0f + expf(-dot)));
        }
    }
    for (; s < pc.hc; ++s) {
        const size_t row = (size_t)s * pc.n + i;
        const float dot = zinc_warp_reduce_sum(zinc_up_mix_dot(zinc_up_mix_load(w, pc, row, k0), pc.wtype, a));
        sum += xr[row] * (1.0f / (1.0f + expf(-dot)));
    }
    if (lane == 0u) {
        mixed[t * pc.n + i] = sum * (1.0f / (float)pc.hc);
        acc[t * pc.n + i] = 0.0f;
    }
}

// qwen4_hc_up_mix over B tokens in one block, each weight row read once for
// all of them. Per token the arithmetic and reductions are qwen4_hc_up_mix's,
// so the results are bit-identical. grid = ceil(n/8), block = 256. With TR
// a row's B token dots share one zinc_warp_sums (the same trees): each lane
// is left with the dots of its own tokens and adds their mixes, over the
// streams in the same order, and writes those tokens' outputs.
template<int B, bool TR = false>
__device__ __forceinline__ void qwen4_hc_up_mix_tok_impl(const unsigned char* w, float* lo, const float* xn, float* mixed,
                                                         float* acc, Qwen4UpMixPush pc) {
    __shared__ float act[B][256];
#pragma unroll
    for (int t = 0; t < B; ++t)
        for (unsigned j = threadIdx.x; j < pc.rank; j += blockDim.x) {
            const float v = lo[(size_t)t * pc.stride + j] * (1.0f / (float)pc.hc);
            act[t][j] = v / (1.0f + expf(-v));
        }
    if (blockIdx.x == 0u)
        for (int t = 0; t < B; ++t)
            for (unsigned j = pc.rank + threadIdx.x; j < pc.stride; j += blockDim.x)
                lo[(size_t)t * pc.stride + j] *= 1.0f / (float)pc.hc;
    __syncthreads();
    const unsigned lane = threadIdx.x & 31u;
    const unsigned i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (i >= pc.n) return;
    const unsigned k0 = lane * 8u;
    // TR: C dots per row (B, padded); lane keeps F sums, tokens base + f.
    constexpr int C = TR ? zinc_btok_pad<B>() : B;
    constexpr int F = TR ? zinc_warp_sums_left<C>() : B;
    const unsigned base = TR ? zinc_warp_sums_base<C>(lane) : 0u;
    float sum[F];
#pragma unroll
    for (int f = 0; f < F; ++f) sum[f] = 0.0f;
    for (unsigned s = 0; s < pc.hc; ++s) {
        const size_t row = (size_t)s * pc.n + i;
        float dots[C];
#pragma unroll
        for (int t = 0; t < C; ++t) dots[t] = 0.0f;
        if (pc.wtype == 1u) {
            const uint4 q = *(const uint4*)(w + row * pc.rank * 2u + k0 * 2u);
            const unsigned u[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int t = 0; t < B; ++t) {
                const float* a = act[t] + k0;
                float dot = 0.0f;
#pragma unroll
                for (unsigned k = 0; k < 4u; ++k)
                    dot += __uint_as_float(u[k] << 16) * a[2u * k] + __uint_as_float(u[k] & 0xffff0000u) * a[2u * k + 1u];
                if constexpr (TR) {
                    dots[t] = dot;
                } else {
                    dot = zinc_warp_reduce_sum(dot);
                    sum[t] += xn[((size_t)t * pc.hc) * pc.n + row] * (1.0f / (1.0f + expf(-dot)));
                }
            }
        } else {
            const unsigned char* blk = w + row * (pc.rank / 32u) * 34u + (k0 >> 5) * 34u;
            const float d = zinc_half_to_float(*(const unsigned short*)blk);
            const signed char* qs = (const signed char*)(blk + 2u + (k0 & 31u));
            float qv[8];
#pragma unroll
            for (unsigned k = 0; k < 8u; ++k) qv[k] = (float)qs[k];
#pragma unroll
            for (int t = 0; t < B; ++t) {
                const float* a = act[t] + k0;
                float dot = 0.0f;
#pragma unroll
                for (unsigned k = 0; k < 8u; ++k) dot += qv[k] * a[k];
                {
                    // Unfused, as qwen4_hc_up_mix compiles it (hipRTC would
                    // otherwise fold the scale into the reduction's first add).
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                    dot *= d;
                }
                if constexpr (TR) {
                    dots[t] = dot;
                } else {
                    dot = zinc_warp_reduce_sum(dot);
                    sum[t] += xn[((size_t)t * pc.hc) * pc.n + row] * (1.0f / (1.0f + expf(-dot)));
                }
            }
        }
        if constexpr (TR) {
            zinc_warp_sums<C>(dots, lane);
#pragma unroll
            for (int f = 0; f < F; ++f) {
                const unsigned t = base + (unsigned)f;
                if (t < (unsigned)B) sum[f] += xn[((size_t)t * pc.hc) * pc.n + row] * (1.0f / (1.0f + expf(-dots[f])));
            }
        }
    }
    if (TR ? (lane & zinc_warp_sums_copies<C>()) == 0u : lane == 0u)
#pragma unroll
        for (int f = 0; f < F; ++f) {
            const unsigned t = base + (unsigned)f;
            if (t < (unsigned)B) {
                mixed[(size_t)t * pc.n + i] = sum[f] * (1.0f / (float)pc.hc);
                acc[(size_t)t * pc.n + i] = 0.0f;
            }
        }
}
#define ZINC_HC_UP_MIX_TOK(B) \
    extern "C" __global__ void qwen4_hc_up_mix_tok##B(const unsigned char* w, float* lo, const float* xn, float* mixed, \
                                                      float* acc, Qwen4UpMixPush pc) { qwen4_hc_up_mix_tok_impl<B>(w, lo, xn, mixed, acc, pc); }
ZINC_HC_UP_MIX_TOK(2)
ZINC_HC_UP_MIX_TOK(3)
ZINC_HC_UP_MIX_TOK(4)
ZINC_HC_UP_MIX_TOK(5)
ZINC_HC_UP_MIX_TOK(6)
ZINC_HC_UP_MIX_TOK(7)
ZINC_HC_UP_MIX_TOK(8)
#undef ZINC_HC_UP_MIX_TOK
#define ZINC_HC_UP_MIX_TOK_TR(B) \
    extern "C" __global__ void qwen4_hc_up_mix_tok##B##_tr(const unsigned char* w, float* lo, const float* xn, float* mixed, \
                                                           float* acc, Qwen4UpMixPush pc) { qwen4_hc_up_mix_tok_impl<B, true>(w, lo, xn, mixed, acc, pc); }
ZINC_HC_UP_MIX_TOK_TR(2)
ZINC_HC_UP_MIX_TOK_TR(3)
ZINC_HC_UP_MIX_TOK_TR(4)
ZINC_HC_UP_MIX_TOK_TR(5)
ZINC_HC_UP_MIX_TOK_TR(6)
ZINC_HC_UP_MIX_TOK_TR(7)
ZINC_HC_UP_MIX_TOK_TR(8)
#undef ZINC_HC_UP_MIX_TOK_TR

struct Qwen4PlePush { unsigned n, hc, T, kern, dil; float eps; unsigned w_f16; };

// PLE gate: per stream, d = <rms(key_s) * wk_s, rms(res_s) * wq_s> / sqrt(n),
// gate = sigmoid(sign(d) * sqrt(max(|d|, 1e-6))). grid = (hc, T).
extern "C" __global__ void qwen4_ple_gate(const float* key, const float* res, const float* wk, const float* wq,
                                          float* gate, Qwen4PlePush pc) {
    const unsigned s = blockIdx.x;
    const size_t base = (size_t)blockIdx.y * pc.hc * pc.n + (size_t)s * pc.n;
    float kk = 0.0f, rr = 0.0f, kr = 0.0f;
    for (unsigned i = threadIdx.x; i < pc.n; i += blockDim.x) {
        const float kv = key[base + i], rv = res[base + i];
        kk += kv * kv;
        rr += rv * rv;
        kr += (kv * wk[s * pc.n + i]) * (rv * wq[s * pc.n + i]);
    }
    kk = zinc_block_reduce_sum_all(kk);
    rr = zinc_block_reduce_sum_all(rr);
    kr = zinc_block_reduce_sum_all(kr);
    if (threadIdx.x == 0) {
        const float kinv = rsqrtf(kk / (float)pc.n + pc.eps);
        const float rinv = rsqrtf(rr / (float)pc.n + pc.eps);
        const float d = kr * kinv * rinv * (1.0f / sqrtf((float)pc.n));
        const float sgn = (float)((d > 0.0f) - (d < 0.0f));
        const float g = sgn * sqrtf(fmaxf(fabsf(d), 1e-6f));
        gate[(size_t)blockIdx.y * pc.hc + s] = 1.0f / (1.0f + expf(-g));
    }
}

// normed[t][s*n+i] = rms_norm(value[t] * gate[t][s]) * wc[s*n+i]: the input of
// the PLE convolution. grid = (hc, T).
extern "C" __global__ void qwen4_ple_norm(const float* value, const float* gate, const float* wc, float* normed,
                                          Qwen4PlePush pc) {
    const unsigned s = blockIdx.x;
    const size_t t = blockIdx.y;
    const float g = gate[t * pc.hc + s];
    const float* v = value + t * pc.n;
    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < pc.n; i += blockDim.x) {
        const float x = v[i] * g;
        ss += x * x;
    }
    ss = zinc_block_reduce_sum_all(ss);
    const float rinv = rsqrtf(ss / (float)pc.n + pc.eps);
    float* out = normed + t * pc.hc * pc.n + (size_t)s * pc.n;
    for (unsigned i = threadIdx.x; i < pc.n; i += blockDim.x)
        out[i] = ((v[i] * g) * rinv) * wc[s * pc.n + i];
}

#define QWEN4_PLE_MAX_HIST 32u
#define QWEN4_PLE_MAX_KERN 8u
// Depthwise causal convolution over the normalized PLE input (kernel `kern`,
// dilation `dil`), then res += value * gate + silu(conv). Each thread owns one
// of the hc*n channels and walks the T tokens in order, carrying the last
// (kern-1)*dil inputs, which persist oldest-first in `state` between calls.
// w is BF16, or F16 when w_f16, [hc*n][kern]. grid = ceil(hc*n/256).
__device__ __forceinline__ void zinc_qwen4_ple_conv(const float* normed, const float* value, const float* gate,
                                                    const unsigned short* w, float* state, float* res, const Qwen4PlePush& pc) {
    const unsigned width = pc.hc * pc.n;
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    const unsigned s = c / pc.n, i = c % pc.n;
    const unsigned hist = (pc.kern - 1u) * pc.dil;
    float h[QWEN4_PLE_MAX_HIST];
    float wk[QWEN4_PLE_MAX_KERN];
    for (unsigned j = 0; j < hist; ++j) h[j] = state[(size_t)j * width + c];
    for (unsigned k = 0; k < pc.kern; ++k) {
        const unsigned short wb = w[(size_t)c * pc.kern + k];
        wk[k] = pc.w_f16 ? zinc_half_to_float(wb) : __uint_as_float((unsigned)wb << 16);
    }
    for (unsigned t = 0; t < pc.T; ++t) {
        const float x = normed[(size_t)t * width + c];
        float acc = 0.0f;
        for (unsigned k = 0; k + 1u < pc.kern; ++k) acc += wk[k] * h[hist - (pc.kern - 1u - k) * pc.dil];
        acc += wk[pc.kern - 1u] * x;
        for (unsigned j = 0; j + 1u < hist; ++j) h[j] = h[j + 1u];
        if (hist > 0u) h[hist - 1u] = x;
        const float gated = value[(size_t)t * pc.n + i] * gate[(size_t)t * pc.hc + s];
        const float conv = acc / (1.0f + expf(-acc));
        res[(size_t)t * width + c] += gated + conv;
    }
    for (unsigned j = 0; j < hist; ++j) state[(size_t)j * width + c] = h[j];
}
extern "C" __global__ void qwen4_ple_conv(const float* normed, const float* value, const float* gate,
                                          const unsigned short* w, float* state, float* res, Qwen4PlePush pc) {
    zinc_qwen4_ple_conv(normed, value, gate, w, state, res, pc);
}

// Qwen4's slot rows: qwen4_ple_conv for one token of each of several rows of a
// decode pass (pc.T is 1), each on its own slot's history, state_stride floats
// apart. grid = (ceil(hc*n/256), entries); entry i is pass row row[i]. The
// slots must differ.
struct Qwen4PleRowsPush { Qwen4PlePush pc; unsigned state_stride; ZincSlotRows t; };
extern "C" __global__ void qwen4_ple_conv_rows(const float* normed, const float* value, const float* gate,
                                               const unsigned short* w, float* state, float* res, Qwen4PleRowsPush pc) {
    const unsigned r = pc.t.row[blockIdx.y];
    const size_t width = (size_t)pc.pc.hc * pc.pc.n;
    zinc_qwen4_ple_conv(normed + r * width, value + (size_t)r * pc.pc.n, gate + (size_t)r * pc.pc.hc, w,
                        state + (size_t)pc.t.slot[blockIdx.y] * pc.state_stride, res + r * width, pc.pc);
}

// The convolution history after the first T tokens of a batch: the newest
// (kern-1)*dil of the history before it (`old`) followed by those tokens'
// inputs (`normed`). Undoes the rejected tail of a speculative batch.
// grid = ceil(hc*n/256).
extern "C" __global__ void qwen4_ple_rewind(const float* old, const float* normed, float* state, Qwen4PlePush pc) {
    const unsigned width = pc.hc * pc.n;
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    const unsigned hist = (pc.kern - 1u) * pc.dil;
    for (unsigned j = 0; j < hist; ++j) {
        const unsigned i = pc.T + j;  // index into old ++ normed
        state[(size_t)j * width + c] = i < hist ? old[(size_t)i * width + c] : normed[(size_t)(i - hist) * width + c];
    }
}

// The MTP block's eh_proj input for T tokens (the reference implementation's qwen4exp graph_mtp):
// row (t, s) is [enorm(emb_t) ; hnorm(h_t)_s], where hnorm is ONE RMS norm
// over all hc*n values of h_t, the target's residual streams before the
// token. h_t is row h0_row of `h0` for t = 0 and row h_row + t - 1 of `h`
// after it. grid = (T, parts), block = 256: every part of a token computes
// both sums the same way (the same bits) and writes its share of the hc*n
// output pairs. A draft has one token, so a single block used to walk all
// of them; the loads go out several at a time now (unrolled, restrict) and
// parts spread the writes.
struct Qwen4MtpInPush { unsigned n, hc, h0_row, h_row; float eps; };
extern "C" __global__ void qwen4_mtp_input(const float* __restrict__ emb, const float* __restrict__ h0, const float* __restrict__ h,
                                           const float* __restrict__ we, const float* __restrict__ wh,
                                           float* __restrict__ out, Qwen4MtpInPush pc) {
    const unsigned t = blockIdx.x;
    const unsigned hn = pc.hc * pc.n;
    const float* e = emb + (size_t)t * pc.n;
    const float* ht = t == 0 ? h0 + (size_t)pc.h0_row * hn : h + (size_t)(pc.h_row + t - 1u) * hn;
    float se = 0.0f, sh = 0.0f;
#pragma unroll 8
    for (unsigned i = threadIdx.x; i < pc.n; i += blockDim.x) se += e[i] * e[i];
#pragma unroll 8
    for (unsigned i = threadIdx.x; i < hn; i += blockDim.x) sh += ht[i] * ht[i];
    se = zinc_block_reduce_sum_all(se);
    sh = zinc_block_reduce_sum_all(sh);
    const float re = rsqrtf(se / (float)pc.n + pc.eps);
    const float rh = rsqrtf(sh / (float)hn + pc.eps);
    float* o = out + (size_t)t * hn * 2u;
    const unsigned share = (hn + gridDim.y - 1u) / gridDim.y;
    const unsigned end = min(hn, (blockIdx.y + 1u) * share);
#pragma unroll 4
    for (unsigned i = blockIdx.y * share + threadIdx.x; i < end; i += blockDim.x) {
        const unsigned s = i / pc.n, j = i - s * pc.n;
        float* row = o + (size_t)s * 2u * pc.n;
        row[j] = we[j] * (e[j] * re);
        row[pc.n + j] = wh[i] * (ht[i] * rh);
    }
}

// ---- Qwen4 QSA indexer ------------------------------------------------------
// Full-attention layers keep, per cache position, the raw indexer key and, per
// complete block of kpool positions, a pooled key: the mean of the block's raw
// keys, RMS-normed and rotated to the block's first position. A token sees the
// complete blocks that end at or before it; once there are more than n_top, it
// keeps the n_top blocks with the highest sum over indexer heads of
// relu(q_h . pooled), plus its own incomplete block (the reference implementation's qwen4exp).
struct QsaKeyPush { unsigned dim, base, T, g0, kpool, rope_half; float eps; };

// raw[base + t] = half(k[t]). grid = T, block = dim.
__device__ __forceinline__ void zinc_qsa_store_key(const float* k, half* raw, const unsigned t, const QsaKeyPush& pc) {
    const unsigned d = threadIdx.x;
    if (t < pc.T && d < pc.dim) raw[(size_t)(pc.base + t) * pc.dim + d] = __float2half_rn(k[(size_t)t * pc.dim + d]);
}
extern "C" __global__ void qwen4_qsa_store_keys(const float* k, half* raw, QsaKeyPush pc) {
    zinc_qsa_store_key(k, raw, blockIdx.x, pc);
}

// Indexer queries in place: RMS norm of each head with w, then NEOX RoPE at
// position base + t over the first 2 * rope_half values. grid = (heads, T),
// block = dim (a multiple of 32, at most 256).
struct QsaQPush { unsigned dim, base, rope_half; float eps; };
// One head qh of the token at `position`.
__device__ __forceinline__ void zinc_qsa_q_head(float* qh, const float* w, const float* inv_freq, const unsigned position,
                                                const QsaQPush& pc) {
    __shared__ float v[256];
    const unsigned d = threadIdx.x;
    const float x = d < pc.dim ? qh[d] : 0.0f;
    const float ss = zinc_block_reduce_sum_all(x * x);
    if (d < pc.dim) v[d] = x * rsqrtf(ss / (float)pc.dim + pc.eps) * w[d];
    __syncthreads();
    if (d >= pc.dim) return;
    float y = v[d];
    if (d < 2u * pc.rope_half) {
        const unsigned i = d < pc.rope_half ? d : d - pc.rope_half;
        const float theta = (float)position * inv_freq[i];
        const float ct = cosf(theta), st = sinf(theta);
        y = d < pc.rope_half ? v[d] * ct - v[d + pc.rope_half] * st : v[d - pc.rope_half] * st + v[d] * ct;
    }
    qh[d] = y;
}
extern "C" __global__ void qwen4_qsa_q(float* q, const float* w, const float* inv_freq, QsaQPush pc) {
    zinc_qsa_q_head(q + ((size_t)blockIdx.y * gridDim.x + blockIdx.x) * pc.dim, w, inv_freq, pc.base + blockIdx.y, pc);
}
// One decode token's query heads (qwen4_qsa_q's blocks) and, in block
// `heads`, its key's store (qwen4_qsa_store_keys's block): disjoint writes,
// one launch. grid = heads + 1, block = dim.
struct QsaQStorePush { QsaQPush q; QsaKeyPush key; unsigned heads; };
extern "C" __global__ void qwen4_qsa_q_store(float* q, const float* w, const float* inv_freq, const float* k, half* raw, QsaQStorePush pc) {
    if (blockIdx.x < pc.heads) zinc_qsa_q_head(q + (size_t)blockIdx.x * pc.q.dim, w, inv_freq, pc.q.base, pc.q);
    else zinc_qsa_store_key(k, raw, 0u, pc.key);
}

// Pool block g0 + blockIdx.x (NEOX RoPE over the first 2 * rope_half values).
// grid = blocks, block = dim (a multiple of 32, at most 256).
__device__ __forceinline__ void zinc_qsa_pool_block(const half* raw, half* pooled, const float* w, const float* inv_freq,
                                                    const unsigned g, const QsaKeyPush& pc) {
    __shared__ float v[256];
    const unsigned d = threadIdx.x;
    const size_t first = (size_t)g * pc.kpool;
    float x = 0.0f;
    if (d < pc.dim) {
        for (unsigned m = 0; m < pc.kpool; ++m) x += __half2float(raw[(first + m) * pc.dim + d]);
        x *= 1.0f / (float)pc.kpool;
    }
    const float ss = zinc_block_reduce_sum_all(d < pc.dim ? x * x : 0.0f);
    if (d < pc.dim) v[d] = x * rsqrtf(ss / (float)pc.dim + pc.eps) * w[d];
    __syncthreads();
    if (d >= pc.dim) return;
    float y = v[d];
    if (d < 2u * pc.rope_half) {
        const unsigned i = d < pc.rope_half ? d : d - pc.rope_half;
        const float theta = (float)first * inv_freq[i];
        const float ct = cosf(theta), st = sinf(theta);
        y = d < pc.rope_half ? v[d] * ct - v[d + pc.rope_half] * st : v[d - pc.rope_half] * st + v[d] * ct;
    }
    pooled[(size_t)g * pc.dim + d] = __float2half_rn(y);
}
extern "C" __global__ void qwen4_qsa_pool(const half* raw, half* pooled, const float* w, const float* inv_freq, QsaKeyPush pc) {
    zinc_qsa_pool_block(raw, pooled, w, inv_freq, pc.g0 + blockIdx.x, pc);
}

// scores[(t - t0) * stride + g] = scale * sum_h relu(q[t, h] . pooled[g]) for the
// complete blocks g < (base + t + 1) / kpool of tokens with more than n_top of them.
// q is token-major [T, heads, 128]. grid = (ceil(max blocks / 32), tokens), block 256:
// a warp scores four blocks, four values per lane.
struct QsaScorePush { unsigned t0, base, heads, stride, kpool, n_top; float scale; };
// The scores of the token at `position`, whose queries are qt, into srow.
__device__ __forceinline__ void zinc_qsa_score_row(const float* qt, const half* pooled, float* srow, const unsigned position,
                                                   const QsaScorePush& pc) {
    __shared__ float qs[512];
    const unsigned nv = (position + 1u) / pc.kpool;
    const unsigned g0 = blockIdx.x * 32u;
    if (nv <= pc.n_top || g0 >= nv) return;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    for (unsigned i = tid; i < pc.heads * 128u; i += blockDim.x) qs[i] = qt[i];
    __syncthreads();
    for (unsigned j = 0; j < 4u; ++j) {
        const unsigned g = g0 + warp * 4u + j;
        if (g >= nv) break;
        const half* kp = pooled + (size_t)g * 128u + lane * 4u;
        const float k0 = __half2float(kp[0]), k1 = __half2float(kp[1]), k2 = __half2float(kp[2]), k3 = __half2float(kp[3]);
        float sum = 0.0f;
        for (unsigned h = 0; h < pc.heads; ++h) {
            const float* qh = qs + h * 128u + lane * 4u;
            // Whole warp (DPP): the return above is per block and the break per warp.
            const float dot = zinc_warp_xor_sum(qh[0] * k0 + qh[1] * k1 + qh[2] * k2 + qh[3] * k3);
            sum += fmaxf(dot, 0.0f);
        }
        if (lane == 0u) srow[g] = sum * pc.scale;
    }
}
extern "C" __global__ void qwen4_qsa_score(const float* q, const half* pooled, float* scores, QsaScorePush pc) {
    const unsigned tl = blockIdx.y, t = pc.t0 + tl;
    zinc_qsa_score_row(q + (size_t)t * pc.heads * 128u, pooled, scores + (size_t)tl * pc.stride, pc.base + t, pc);
}

// qwen4_qsa_score for up to 16 tokens in one launch, one lane per pooled
// block: a lane reads its block's 128 keys once for all its tokens, where
// qwen4_qsa_score spends a warp per block and token and exchanges lanes to
// sum. Each lane forms the 32 four-value partial dot products of
// qwen4_qsa_score's 32 lanes, with the same expression, and adds them in the
// tree of its xor butterfly: lanes 16 apart first, then 8, 4, 2 and 1, which
// is a pairwise sum of the partials taken in bit-reversed lane order. So every
// score is bit-identical to qwen4_qsa_score's. Token tl (0 <= tl < rows) is
// position base + t0 + tl and scores the blocks before it, as there.
// grid = (ceil(blocks of the last token / 256), groups), block 256: grid row y
// scores tokens y, y + groups, ... (more groups spread a short context's
// tokens over more of the GPU; one group reads the keys once). heads <= 4,
// rows <= 16.
struct QsaScoreLanesPush { unsigned t0, base, heads, stride, kpool, n_top; float scale; unsigned rows; };

// Add leaf J of 32 (in order) to a pairwise sum held in s[0..4]; after leaf
// 31, s[5] is the balanced-tree total. Each completed subtree is added to
// the one before it, as the butterfly's lanes add their partners.
template <int J> __device__ __forceinline__ void zinc_tree32_push(float (&s)[6], float v) {
    if constexpr (!(J & 1)) s[0] = v;
    else if constexpr (!(J & 2)) s[1] = s[0] + v;
    else if constexpr (!(J & 4)) s[2] = s[1] + (s[0] + v);
    else if constexpr (!(J & 8)) s[3] = s[2] + (s[1] + (s[0] + v));
    else if constexpr (!(J & 16)) s[4] = s[3] + (s[2] + (s[1] + (s[0] + v)));
    else s[5] = s[4] + (s[3] + (s[2] + (s[1] + (s[0] + v))));
}

// The queries are the same for every lane: on ROCm read them as constants,
// with scalar loads, instead of staging them through shared memory. AMDGPU's
// constant address space (4) is global memory a launch does not write, and
// nothing writes q during this kernel. At 239K with 4 tokens, scalar loads
// took 44.6 us against 53.6 for q in shared memory; plain __restrict__ loads
// compile to vector loads and were slower than shared memory.
#ifdef ZINC_ROCM
typedef const __attribute__((address_space(4))) float* ZincQsaQ;
#else
typedef const float* ZincQsaQ;
#endif

// Leaves J .. 31 of one token's dot products with one block's keys kw; qt
// is the token's queries, heads x 128.
template <int J> struct ZincQsaLanesLeaf {
    static __device__ __forceinline__ void run(float (&s)[4][6], ZincQsaQ qt, const uint4 (&kw)[16], unsigned heads) {
        // Leaf J is qwen4_qsa_score's lane C: keys 4C .. 4C + 3.
        constexpr int C = ((J & 1) << 4) | ((J & 2) << 2) | (J & 4) | ((J & 8) >> 2) | ((J & 16) >> 4);
        const unsigned lo = (C & 1) ? kw[C >> 1].z : kw[C >> 1].x, hi = (C & 1) ? kw[C >> 1].w : kw[C >> 1].y;
        const float k0 = zinc_half_to_float((unsigned short)lo), k1 = zinc_half_to_float((unsigned short)(lo >> 16));
        const float k2 = zinc_half_to_float((unsigned short)hi), k3 = zinc_half_to_float((unsigned short)(hi >> 16));
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            if (h < (int)heads) {
                ZincQsaQ qh = qt + h * 128u + C * 4;
                zinc_tree32_push<J>(s[h], qh[0] * k0 + qh[1] * k1 + qh[2] * k2 + qh[3] * k3);
            }
        }
        ZincQsaLanesLeaf<J + 1>::run(s, qt, kw, heads);
    }
};
template <> struct ZincQsaLanesLeaf<32> {
    static __device__ __forceinline__ void run(float (&)[4][6], ZincQsaQ, const uint4 (&)[16], unsigned) {}
};

extern "C" __global__ __launch_bounds__(256) void qwen4_qsa_score_lanes(const float* __restrict__ q, const half* __restrict__ pooled, float* __restrict__ scores, QsaScoreLanesPush pc) {
    const unsigned groups = gridDim.y, y = blockIdx.y;
    const unsigned nv_last = (pc.base + pc.t0 + pc.rows) / pc.kpool;
    if (y >= pc.rows || nv_last <= pc.n_top || blockIdx.x * 256u >= nv_last) return;
    const unsigned qn = pc.heads * 128u, n = (pc.rows - y + groups - 1u) / groups;
    const ZincQsaQ qs = (ZincQsaQ)(q + (size_t)(pc.t0 + y) * qn);
    const unsigned g = blockIdx.x * 256u + threadIdx.x;
    if (g >= nv_last) return;
    const uint4* kp = (const uint4*)(pooled + (size_t)g * 128u);
    uint4 kw[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) kw[i] = kp[i];
    for (unsigned k = 0; k < n; ++k) {
        const unsigned tl = y + k * groups, nv = (pc.base + pc.t0 + tl + 1u) / pc.kpool;
        if (nv <= pc.n_top || g >= nv) continue;
        float s[4][6];
        ZincQsaLanesLeaf<0>::run(s, qs + k * groups * qn, kw, pc.heads);
        float sum = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h)
            if (h < (int)pc.heads) sum += fmaxf(s[h][5], 0.0f);
        scores[(size_t)tl * pc.stride + g] = sum * pc.scale;
    }
}

// qwen4_qsa_score with gfx12 F16 WMMA: a block scores 128 blocks (16 per wave)
// for 16 tokens. Each query value is split into F16 high and low halves, both
// multiplied with the F16 pooled keys and accumulated in F32, so a score keeps
// F32 accuracy (the selection must not drift from the scalar kernel's).
// heads <= 4. grid = (ceil(blocks of the last row / 128), ceil(rows / 16)), block 256;
// for the _k8 form, 1,024 blocks a workgroup: ceil(blocks / 1024).
struct QsaScoreWmmaPush { unsigned t0, base, heads, stride, kpool, n_top; float scale; unsigned rows; };
#if defined(ZINC_ROCM) && !defined(ZINC_INTEL) // gfx12 WMMA: not built for Intel
// KG = key groups per wave: a block scores 128 * KG blocks. With KG > 1 the
// query tile staged in LDS serves KG times as many keys; every (key, token,
// head) WMMA chain and the per-head relu sum are the KG = 1 kernel's, so the
// scores are bit for bit the same.
template <unsigned KG>
__device__ __forceinline__ void zinc_qsa_score_wmma(const float* __restrict__ q, const half* __restrict__ pooled, float* __restrict__ scores, const QsaScoreWmmaPush& pc) {
    typedef _Float16 h8 __attribute__((ext_vector_type(8)));
    typedef float f8 __attribute__((ext_vector_type(8)));
    constexpr unsigned QS = 136u; // halves per token row: 128 + 8 keeps b128 reads conflict-free
    __shared__ __attribute__((aligned(16))) _Float16 qs[2u * 4u * 16u * QS];
    const unsigned tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5, c = lane & 15u, hh = lane >> 4;
    const unsigned tl0 = blockIdx.y * 16u, tn = min(16u, pc.rows - tl0);
    const unsigned nv_last = (pc.base + pc.t0 + tl0 + tn) / pc.kpool;
    const unsigned gb = blockIdx.x * 128u * KG;
    if (nv_last <= pc.n_top || gb >= nv_last) return;
    const unsigned hd = pc.heads * 128u;
    if constexpr (KG == 1u) {
        for (unsigned i = tid; i < 16u * hd; i += 256u) {
            const unsigned tok = i / hd, rem = i - tok * hd, h = rem >> 7, d = rem & 127u;
            const float x = tok < tn ? q[(size_t)(pc.t0 + tl0 + tok) * hd + rem] : 0.0f;
            const _Float16 hi = (_Float16)x;
            qs[(h * 16u + tok) * QS + d] = hi;
            qs[((4u + h) * 16u + tok) * QS + d] = (_Float16)(x - (float)hi);
        }
    } else {
        // The same values without a division: thread tid stages dimension
        // tid & 127 of tile rows (tid >> 7) + 2 j, row tok * heads + h.
        const unsigned d = tid & 127u;
        unsigned tok = 0u, h = tid >> 7;
        while (h >= pc.heads) { h -= pc.heads; ++tok; }
        for (; tok < 16u;) {
            const float x = tok < tn ? q[(size_t)(pc.t0 + tl0 + tok) * hd + h * 128u + d] : 0.0f;
            const _Float16 hi = (_Float16)x;
            qs[(h * 16u + tok) * QS + d] = hi;
            qs[((4u + h) * 16u + tok) * QS + d] = (_Float16)(x - (float)hi);
            h += 2u;
            while (h >= pc.heads) { h -= pc.heads; ++tok; }
        }
    }
    __syncthreads();
#pragma unroll 1
    for (unsigned kg = 0u; kg < KG; ++kg) {
        const unsigned g0 = gb + (kg * 8u + wave) * 16u;
        if (g0 >= nv_last) return;
        h8 a[8];
        {
            const unsigned g = g0 + c;
            const _Float16* kp = (const _Float16*)pooled + (size_t)(g < nv_last ? g : 0u) * 128u + 8u * hh;
#pragma unroll
            for (unsigned s = 0; s < 8u; ++s) a[s] = g < nv_last ? *(const h8*)(kp + 16u * s) : (h8){};
        }
        f8 total = {};
        for (unsigned h = 0; h < pc.heads; ++h) {
            f8 acc = {};
            const _Float16* bh = qs + (h * 16u + c) * QS + 8u * hh;
            const _Float16* bl = qs + ((4u + h) * 16u + c) * QS + 8u * hh;
#pragma unroll
            for (unsigned s = 0; s < 8u; ++s) {
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a[s], *(const h8*)(bh + 16u * s), acc);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a[s], *(const h8*)(bl + 16u * s), acc);
            }
#pragma unroll
            for (unsigned e = 0; e < 8u; ++e) total[e] += fmaxf(acc[e], 0.0f);
        }
        // Lane (c, hh) holds token c's scores of blocks g0 + 8 hh + e. Every
        // lane stays for the next group's WMMAs, which need the whole wave.
        const unsigned tl = tl0 + c, nv = (pc.base + pc.t0 + tl + 1u) / pc.kpool;
        if (c < tn && nv > pc.n_top) {
            float* row = scores + (size_t)tl * pc.stride + g0 + 8u * hh;
#pragma unroll
            for (unsigned e = 0; e < 8u; ++e) if (g0 + 8u * hh + e < nv) row[e] = total[e] * pc.scale;
        }
    }
}
extern "C" __global__ __launch_bounds__(256) void qwen4_qsa_score_wmma(const float* __restrict__ q, const half* __restrict__ pooled, float* __restrict__ scores, QsaScoreWmmaPush pc) {
    zinc_qsa_score_wmma<1u>(q, pooled, scores, pc);
}
extern "C" __global__ __launch_bounds__(256) void qwen4_qsa_score_wmma_k8(const float* __restrict__ q, const half* __restrict__ pooled, float* __restrict__ scores, QsaScoreWmmaPush pc) {
    zinc_qsa_score_wmma<8u>(q, pooled, scores, pc);
}
#elif !defined(ZINC_INTEL) // NVRTC builds no-argument stubs
extern "C" __global__ void qwen4_qsa_score_wmma() {}
extern "C" __global__ void qwen4_qsa_score_wmma_k8() {}
#endif

// Exclusive prefix sum of one value per thread over a 256-thread block; also
// returns the total. Uses (and leaves synchronized) the 256-entry buffer.
__device__ __forceinline__ unsigned zinc_qsa_scan(unsigned v, unsigned* buf, unsigned& total) {
    const unsigned tid = threadIdx.x;
    buf[tid] = v;
    __syncthreads();
    for (unsigned off = 1u; off < 256u; off <<= 1) {
        const unsigned add = tid >= off ? buf[tid - off] : 0u;
        __syncthreads();
        buf[tid] += add;
        __syncthreads();
    }
    total = buf[255];
    const unsigned exclusive = buf[tid] - v;
    __syncthreads();
    return exclusive;
}

// The lanes of a wave32 whose predicate holds, as one word. RDNA4 runs HIP
// kernels as wave32 (see the shuffle macros at the top).
__device__ __forceinline__ unsigned zinc_ballot32(bool p) {
#ifdef ZINC_ROCM
    return (unsigned)__ballot(p);
#else
    return __ballot_sync(0xffffffffu, p);
#endif
}

// hist[b] += 1 for each lane of the warp whose `act` holds. Scores crowd into
// few bins, so a leader lane adds the warp's first two distinct bins in one
// atomic each; the remaining lanes add their own. The whole warp calls it.
__device__ __forceinline__ void zinc_qsa_hist_add(unsigned* hist, unsigned b, bool act) {
    const unsigned lane = threadIdx.x & 31u;
    unsigned pend = zinc_ballot32(act);
    for (unsigned it = 0u; it < 2u && pend != 0u; ++it) {
        const unsigned leader = (unsigned)__ffs((int)pend) - 1u;
        const unsigned lb = __shfl_sync(0xffffffffu, b, leader);
        const unsigned same = zinc_ballot32(act && b == lb);
        if (lane == leader) atomicAdd(&hist[lb], (unsigned)__popc(same));
        if (b == lb) act = false;
        pend &= ~same;
    }
    if (act) atomicAdd(&hist[b], 1u);
}

// Find the bin of hist[0 .. nb) (nb is 1024 or 2048) that holds the
// remaining-th highest value, counting down from the top bin: write it to
// *bucket and how many of that bin's values are still needed to *need. Thread
// i holds nb / 256 bins, highest first from nb - 1 - i * nb / 256; the scan
// counts the values in higher bins. The whole block calls it.
__device__ __forceinline__ void zinc_qsa_find_bucket(const unsigned* hist, unsigned nb, unsigned remaining, unsigned* scan, unsigned* bucket, unsigned* need) {
    const unsigned per = nb >> 8, top = nb - 1u - threadIdx.x * per;
    unsigned count = 0u;
    for (unsigned j = 0u; j < per; ++j) count += hist[top - j];
    unsigned total;
    const unsigned above = zinc_qsa_scan(count, scan, total);
    if (above < remaining && above + count >= remaining) {
        unsigned r = remaining - above;
        for (unsigned j = 0u; j < per; ++j) {
            const unsigned h = hist[top - j];
            if (r <= h) {
                *bucket = top - j;
                *need = r;
                break;
            }
            r -= h;
        }
    }
    __syncthreads();
}

// Mark each token's selected blocks in mask[t * words ..]: all of its complete
// blocks when there are at most n_top, else the n_top highest scores (ties go to
// the lower block). With `with_list` (decode, or a verify's few rows), also
// write token t's key list at list + t * list_stride: [0] = key count and
// [1 ..] = the selected cache positions in order, the selected blocks'
// members, then the incomplete tail. Scores are sums of relus, so >= 0, and
// their bit patterns order like the values. One 256-thread block per token.
//
// The n_top-th highest score is found exactly by a radix select over its
// bits, 11, 11 and 10 at a time. The mask is then built one 32-block word per
// warp from ballots, in segments of zinc_qsa_seg_words words, so every pass
// over the scores reads them coalesced. The segment's words reuse the
// histogram's shared memory: 9 KB a block. A decode row is one block on one
// compute unit, so each thread issues zinc_qsa_batch loads before it uses
// any: the passes wait on memory latency, not on bandwidth.
#define zinc_qsa_seg_words 1024u
#define zinc_qsa_batch 16u
struct QsaSelectPush { unsigned t0, base, kpool, n_top, stride, words, with_list, list_stride; };
// The selection of the token at `position` from its scores `row`, into its
// mask row and (with_list) its key list.
__device__ __forceinline__ void zinc_qsa_select_row(const float* row, unsigned* mrow, unsigned* list, const unsigned position,
                                                    const QsaSelectPush& pc) {
    __shared__ unsigned lds[2u * zinc_qsa_seg_words], scan[256];
    __shared__ unsigned s_bucket, s_remaining;
    unsigned* const hist = lds;
    unsigned* const s_gt = lds;
    unsigned* const s_eq = lds + zinc_qsa_seg_words;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u, warp = tid >> 5;
    const unsigned nv = (position + 1u) / pc.kpool;
    const bool all = nv <= pc.n_top;

    // Radix-select the n_top-th largest score: the threshold and how many of
    // the scores equal to it are kept.
    unsigned thr = 0u, need_eq = 0u;
    if (!all) {
        unsigned prefix = 0u, pmask = 0u, remaining = pc.n_top, shift = 32u;
        for (unsigned pass = 0u; pass < 3u; ++pass) {
            const unsigned width = pass < 2u ? 11u : 10u, nb = 1u << width;
            shift -= width;
            for (unsigned i = tid; i < nb; i += 256u) hist[i] = 0u;
            __syncthreads();
            for (unsigned g0 = 0u; g0 < nv; g0 += 256u * zinc_qsa_batch) {
                unsigned u[zinc_qsa_batch];
                #pragma unroll
                for (unsigned k = 0u; k < zinc_qsa_batch; ++k) {
                    const unsigned g = g0 + k * 256u + tid;
                    u[k] = g < nv ? __float_as_uint(row[g]) : 0u;
                }
                #pragma unroll
                for (unsigned k = 0u; k < zinc_qsa_batch; ++k) {
                    const unsigned g = g0 + k * 256u + tid;
                    zinc_qsa_hist_add(hist, (u[k] >> shift) & (nb - 1u), g < nv && (u[k] & pmask) == prefix);
                }
            }
            __syncthreads();
            zinc_qsa_find_bucket(hist, nb, remaining, scan, &s_bucket, &s_remaining);
            prefix |= s_bucket << shift;
            pmask |= (nb - 1u) << shift;
            remaining = s_remaining;
            __syncthreads();
        }
        thr = prefix;
        need_eq = remaining;
    }

    const unsigned words_used = (nv + 31u) >> 5;
    unsigned eq_carry = 0u, sel_carry = 0u;
    for (unsigned s0 = 0u; s0 < words_used; s0 += zinc_qsa_seg_words) {
        const unsigned sn = min(zinc_qsa_seg_words, words_used - s0);
        // A warp per word: its blocks above the threshold, and those at it.
        for (unsigned w0 = warp; w0 < sn; w0 += 8u * zinc_qsa_batch) {
            unsigned u[zinc_qsa_batch];
            #pragma unroll
            for (unsigned k = 0u; k < zinc_qsa_batch; ++k) {
                const unsigned g = (s0 + w0 + 8u * k) * 32u + lane;
                u[k] = w0 + 8u * k < sn && g < nv ? __float_as_uint(row[g]) : 0u;
            }
            #pragma unroll
            for (unsigned k = 0u; k < zinc_qsa_batch; ++k) {
                const unsigned w = w0 + 8u * k, g = (s0 + w) * 32u + lane;
                const bool in = w < sn && g < nv;
                const unsigned gt = zinc_ballot32(in && (all || u[k] > thr));
                const unsigned eq = zinc_ballot32(in && !all && u[k] == thr);
                if (lane == 0u && w < sn) {
                    s_gt[w] = gt;
                    s_eq[w] = eq;
                }
            }
        }
        __syncthreads();
        // Each thread owns a run of whole words; the first need_eq blocks at
        // the threshold, in block order, are kept.
        const unsigned per = (sn + 255u) >> 8, w0 = min(sn, tid * per), w1 = min(sn, w0 + per);
        unsigned eq_local = 0u;
        for (unsigned w = w0; w < w1; ++w) eq_local += __popc(s_eq[w]);
        unsigned eq_total;
        unsigned rank = eq_carry + zinc_qsa_scan(eq_local, scan, eq_total);
        unsigned sel_local = 0u;
        for (unsigned w = w0; w < w1; ++w) {
            unsigned eq = s_eq[w], bits = s_gt[w];
            while (eq != 0u && rank < need_eq) {
                const unsigned low = eq & (0u - eq);
                bits |= low;
                eq ^= low;
                ++rank;
            }
            rank += __popc(eq);
            s_gt[w] = bits;
            sel_local += __popc(bits);
        }
        eq_carry += eq_total;
        __syncthreads();
        for (unsigned w = tid; w < sn; w += 256u) mrow[s0 + w] = s_gt[w];
        if (pc.with_list) {
            unsigned sel_total;
            unsigned out = 1u + (sel_carry + zinc_qsa_scan(sel_local, scan, sel_total)) * pc.kpool;
            for (unsigned w = w0; w < w1; ++w) {
                const unsigned bits = s_gt[w];
                for (unsigned b = 0u; b < 32u; ++b) if ((bits >> b) & 1u) {
                    const unsigned g = (s0 + w) * 32u + b;
                    for (unsigned m = 0u; m < pc.kpool; ++m) list[out++] = g * pc.kpool + m;
                }
            }
            sel_carry += sel_total;
        }
        __syncthreads();
    }
    if (pc.with_list && tid == 0u) {
        unsigned n = 1u + sel_carry * pc.kpool;
        for (unsigned key = nv * pc.kpool; key <= position; ++key) list[n++] = key;
        list[0] = n - 1u;
    }
}
extern "C" __global__ __launch_bounds__(256) void qwen4_qsa_select(const float* scores, unsigned* mask, unsigned* list, QsaSelectPush pc) {
    const unsigned tl = blockIdx.x, t = pc.t0 + tl;
    zinc_qsa_select_row(scores + (size_t)tl * pc.stride, mask + (size_t)t * pc.words,
                        pc.with_list ? list + (size_t)t * pc.list_stride : list, pc.base + t, pc);
}

// A decode token's Q, K and V projections and its QSA selection in one launch.
// The selection runs beside the projections: it reads only the indexer's
// scores, and its one block waits on memory latency while they stream the
// weights. With `select`, block 0 runs qwen4_qsa_select's block for token t0
// unchanged. Every other block computes four Q8_0 rows of the segments
// (rows[s] rows of w_s into y_s), one row per 64-thread group, with
// dmmv_q8_0_fast's loop and zinc_block_reduce_sum at 64 threads: each row is
// bit-identical to dmmv_q8_0_fast's, and to dmmv_multi4's Q8_0 rows.
// K % 32 == 0. block = 256, grid = select + ceil(sum(rows) / 4).
struct QwenQkvSelectPush { unsigned K; unsigned rows[3]; unsigned select; QsaSelectPush sel; };
extern "C" __global__ __launch_bounds__(256) void qwen4_qkv_select(const unsigned char* w0, const unsigned char* w1, const unsigned char* w2,
                                                                  const float* x, float* y0, float* y1, float* y2, const float* scores,
                                                                  unsigned* mask, unsigned* list, QwenQkvSelectPush pc) {
    unsigned bi = blockIdx.x;
    if (pc.select) {
        if (bi == 0u) {
            const unsigned t = pc.sel.t0;
            zinc_qsa_select_row(scores, mask + (size_t)t * pc.sel.words,
                                pc.sel.with_list ? list + (size_t)t * pc.sel.list_stride : list, pc.sel.base + t, pc.sel);
            return;
        }
        --bi;
    }
    __shared__ float sh2[8];
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5, gt = tid & 63u;
    unsigned row = bi * 4u + (tid >> 6), s = 0u;
    while (s < 3u && row >= pc.rows[s]) { row -= pc.rows[s]; ++s; }
    const unsigned char* w = s == 0u ? w0 : s == 1u ? w1 : w2;
    float* y = s == 0u ? y0 : s == 1u ? y1 : y2;
    float sum = 0.0f;
    if (s < 3u) {
        const unsigned bpr = pc.K >> 5;
        const unsigned char* arow = w + (size_t)row * bpr * 34u;
        for (unsigned b = gt; b < bpr; b += 64u) {
            const unsigned char* blk = arow + (size_t)b * 34u;
            float d = zinc_half_to_float((unsigned short)((unsigned)blk[0] | ((unsigned)blk[1] << 8)));
            const signed char* qs = (const signed char*)(blk + 2);
            const float4* xb = (const float4*)(x + (size_t)b * 32u);
#pragma unroll
            for (unsigned j = 0; j < 8u; j++) { float4 xx = xb[j]; sum += d * ((float)qs[j*4]*xx.x + (float)qs[j*4+1]*xx.y + (float)qs[j*4+2]*xx.z + (float)qs[j*4+3]*xx.w); }
        }
    }
    // zinc_block_reduce_sum over each group's two warps: lanes 0 and 1 of the
    // group's first warp take the two warp sums, the other lanes 0.
    sum = zinc_warp_reduce_sum(sum);
    if (lane == 0u) sh2[warp] = sum;
    __syncthreads();
    if ((warp & 1u) == 0u) {
        float v = lane < 2u ? sh2[warp + lane] : 0.0f;
        v = zinc_warp_reduce_sum(v);
        if (lane == 0u && s < 3u) y[row] = v;
    }
}

// Qwen4's slot rows: the indexer of several rows of one decode pass, each at
// its own position on its own slot's raw and pooled keys (raw_stride and
// pooled_stride halves apart). Table entry i is pass row row[i]: it reads its
// key and queries, and writes its scores, mask and key list, at that row, as
// the row's own launches do at row 0. Each kernel runs the body of
// qwen4_qsa_store_keys, _pool, _q, _score or _select for one token, unchanged.
// The slots must differ: entries write their slots' keys.
struct QsaRowsPush {
    QsaKeyPush key;
    QsaQPush q;
    QsaScorePush score;
    QsaSelectPush sel;
    unsigned raw_stride, pooled_stride;
    ZincSlotRows t;
};
// grid = entries, block = dim.
extern "C" __global__ void qwen4_qsa_store_keys_rows(const float* k, half* raw, QsaRowsPush pc) {
    const unsigned i = blockIdx.x, d = threadIdx.x;
    if (d >= pc.key.dim) return;
    raw += (size_t)pc.t.slot[i] * pc.raw_stride;
    raw[(size_t)pc.t.pos[i] * pc.key.dim + d] = __float2half_rn(k[(size_t)pc.t.row[i] * pc.key.dim + d]);
}
// grid = entries, block = dim: the block an entry's key completes, if any.
extern "C" __global__ void qwen4_qsa_pool_rows(const half* raw, half* pooled, const float* w, const float* inv_freq, QsaRowsPush pc) {
    const unsigned i = blockIdx.x, pos = pc.t.pos[i];
    if ((pos + 1u) % pc.key.kpool != 0u) return;
    zinc_qsa_pool_block(raw + (size_t)pc.t.slot[i] * pc.raw_stride, pooled + (size_t)pc.t.slot[i] * pc.pooled_stride, w,
                        inv_freq, pos / pc.key.kpool, pc.key);
}
// grid = (heads, entries), block = dim.
extern "C" __global__ void qwen4_qsa_q_rows(float* q, const float* w, const float* inv_freq, QsaRowsPush pc) {
    const unsigned i = blockIdx.y;
    zinc_qsa_q_head(q + ((size_t)pc.t.row[i] * gridDim.x + blockIdx.x) * pc.q.dim, w, inv_freq, pc.t.pos[i], pc.q);
}
// grid = (ceil(most blocks / 32), entries), block 256.
extern "C" __global__ void qwen4_qsa_score_rows(const float* q, const half* pooled, float* scores, QsaRowsPush pc) {
    const unsigned i = blockIdx.y, r = pc.t.row[i];
    zinc_qsa_score_row(q + (size_t)r * pc.score.heads * 128u, pooled + (size_t)pc.t.slot[i] * pc.pooled_stride,
                       scores + (size_t)r * pc.score.stride, pc.t.pos[i], pc.score);
}
// grid = entries, block 256.
extern "C" __global__ __launch_bounds__(256) void qwen4_qsa_select_rows(const float* scores, unsigned* mask, unsigned* list, QsaRowsPush pc) {
    const unsigned r = pc.t.row[blockIdx.x];
    zinc_qsa_select_row(scores + (size_t)r * pc.sel.stride, mask + (size_t)r * pc.sel.words,
                        pc.sel.with_list ? list + (size_t)r * pc.sel.list_stride : list, pc.t.pos[blockIdx.x], pc.sel);
}

// The same selection for a few long rows (decode, or a verify's rows), split
// over gridDim.x blocks per row (grid = slices x rows): one block per row
// leaves a decode row's passes on one compute unit. qwen4_qsa_select_hist runs
// the radix passes (pass 0, 1, 2 in turn), each block counting its slice of
// slice_words * 32 blocks into the row's histogram in `ws`; then
// qwen4_qsa_select_mask writes the slices' mask words. In each launch the last
// block of a row to finish (a fenced atomic count, no waiting) does what needs
// the whole row: it finds the pass's bin, or resolves the ties at the threshold
// and writes the key list. It also clears what the next launch adds to and
// resets the count, so `ws`, zeroed once, is ready for the next call. The
// output matches qwen4_qsa_select word for word.
//
// ws holds ws_stride words per row: the three passes' histograms, then the
// state (prefix, its mask, values still needed, the finished-block count),
// then each mask word's blocks at the threshold.
#define zinc_qsa_ws_hist1 0u
#define zinc_qsa_ws_hist2 2048u
#define zinc_qsa_ws_hist3 4096u
#define zinc_qsa_ws_state 5120u
#define zinc_qsa_ws_eq 5124u
// Mask words a split row can have (contexts up to 4096 * 32 blocks); the
// last block keeps them in shared memory while it writes the list.
#define zinc_qsa_split_max_words 4096u
struct QsaSelectSplitPush { unsigned t0, base, kpool, n_top, words, list_stride, slice_words, ws_stride, stride, pass; };

// A word another block of this launch wrote, read past this compute unit's
// caches.
__device__ __forceinline__ unsigned zinc_load_coherent(unsigned* p) {
#ifdef ZINC_ROCM
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    return *(volatile unsigned*)p;
#endif
}

// Whether this block is the last of its row's gridDim.x to get here; its
// writes before the call are visible to that last block.
__device__ __forceinline__ bool zinc_qsa_last_block(unsigned* count, unsigned* flag) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0u) *flag = atomicAdd(count, 1u) == gridDim.x - 1u;
    __syncthreads();
    const bool last = *flag != 0u;
    if (last) __threadfence();
    return last;
}

extern "C" __global__ __launch_bounds__(256) void qwen4_qsa_select_hist(const float* scores, unsigned* ws, QsaSelectSplitPush pc) {
    __shared__ unsigned hist[2048], scan[256];
    __shared__ unsigned s_bucket, s_remaining, s_last;
    const unsigned tl = blockIdx.y, tid = threadIdx.x;
    const unsigned nv = (pc.base + pc.t0 + tl + 1u) / pc.kpool;
    if (nv <= pc.n_top) return;  // the row keeps every block; no pass runs
    unsigned* const w = ws + (size_t)tl * pc.ws_stride;
    unsigned* const state = w + zinc_qsa_ws_state;
    const unsigned pass = pc.pass, width = pass < 2u ? 11u : 10u, nb = 1u << width;
    const unsigned shift = pass == 0u ? 21u : pass == 1u ? 10u : 0u;
    unsigned* const ghist = w + (pass == 0u ? zinc_qsa_ws_hist1 : pass == 1u ? zinc_qsa_ws_hist2 : zinc_qsa_ws_hist3);
    const unsigned prefix = pass == 0u ? 0u : state[0], pmask = pass == 0u ? 0u : state[1];
    const unsigned remaining = pass == 0u ? pc.n_top : state[2];
    const float* row = scores + (size_t)tl * pc.stride;

    for (unsigned i = tid; i < nb; i += 256u) hist[i] = 0u;
    __syncthreads();
    const unsigned g_begin = blockIdx.x * pc.slice_words * 32u, g_end = min(nv, g_begin + pc.slice_words * 32u);
    for (unsigned g0 = g_begin; g0 < g_end; g0 += 256u * zinc_qsa_batch) {
        unsigned u[zinc_qsa_batch];
        #pragma unroll
        for (unsigned k = 0u; k < zinc_qsa_batch; ++k) {
            const unsigned g = g0 + k * 256u + tid;
            u[k] = g < g_end ? __float_as_uint(row[g]) : 0u;
        }
        #pragma unroll
        for (unsigned k = 0u; k < zinc_qsa_batch; ++k) {
            const unsigned g = g0 + k * 256u + tid;
            zinc_qsa_hist_add(hist, (u[k] >> shift) & (nb - 1u), g < g_end && (u[k] & pmask) == prefix);
        }
    }
    __syncthreads();
    for (unsigned i = tid; i < nb; i += 256u) if (hist[i] != 0u) atomicAdd(&ghist[i], hist[i]);
    if (!zinc_qsa_last_block(&state[3], &s_last)) return;

    // The row's last block: take the histogram, clear it for the next call,
    // and record the pass's bin for the next launch.
    for (unsigned i = tid; i < nb; i += 256u) {
        hist[i] = zinc_load_coherent(&ghist[i]);
        ghist[i] = 0u;
    }
    __syncthreads();
    zinc_qsa_find_bucket(hist, nb, remaining, scan, &s_bucket, &s_remaining);
    if (tid == 0u) {
        state[0] = prefix | s_bucket << shift;
        state[1] = pmask | (nb - 1u) << shift;
        state[2] = s_remaining;
        state[3] = 0u;
    }
}

extern "C" __global__ __launch_bounds__(256) void qwen4_qsa_select_mask(const float* scores, unsigned* mask, unsigned* list, unsigned* ws, QsaSelectSplitPush pc) {
    __shared__ unsigned scan[256], s_bits[zinc_qsa_split_max_words];
    __shared__ unsigned s_last;
    const unsigned tl = blockIdx.y, t = pc.t0 + tl, tid = threadIdx.x;
    const unsigned lane = tid & 31u, warp = tid >> 5;
    const unsigned position = pc.base + t, nv = (position + 1u) / pc.kpool;
    const bool all = nv <= pc.n_top;
    unsigned* const w = ws + (size_t)tl * pc.ws_stride;
    unsigned* const state = w + zinc_qsa_ws_state;
    unsigned* const eqw = w + zinc_qsa_ws_eq;
    const unsigned thr = all ? 0u : state[0], need_eq = all ? 0u : state[2];
    const float* row = scores + (size_t)tl * pc.stride;
    unsigned* const mrow = mask + (size_t)t * pc.words;
    const unsigned words_used = (nv + 31u) >> 5;

    // A warp per word of this block's slice: its blocks above the threshold,
    // and those at it.
    const unsigned w_begin = blockIdx.x * pc.slice_words, w_end = min(words_used, w_begin + pc.slice_words);
    for (unsigned w0 = w_begin + warp; w0 < w_end; w0 += 8u * zinc_qsa_batch) {
        unsigned u[zinc_qsa_batch];
        #pragma unroll
        for (unsigned k = 0u; k < zinc_qsa_batch; ++k) {
            const unsigned g = (w0 + 8u * k) * 32u + lane;
            u[k] = w0 + 8u * k < w_end && g < nv ? __float_as_uint(row[g]) : 0u;
        }
        #pragma unroll
        for (unsigned k = 0u; k < zinc_qsa_batch; ++k) {
            const unsigned wd = w0 + 8u * k, g = wd * 32u + lane;
            const bool in = wd < w_end && g < nv;
            const unsigned gt = zinc_ballot32(in && (all || u[k] > thr));
            const unsigned eq = zinc_ballot32(in && !all && u[k] == thr);
            if (lane == 0u && wd < w_end) {
                mrow[wd] = gt;
                eqw[wd] = eq;
            }
        }
    }
    if (!zinc_qsa_last_block(&state[3], &s_last)) return;

    // The row's last block: keep the first need_eq blocks at the threshold,
    // in block order, then write the key list. Each thread owns a run of
    // whole words.
    const unsigned per = (words_used + 255u) >> 8, a = min(words_used, tid * per), b = min(words_used, a + per);
    unsigned eq_local = 0u;
    for (unsigned wd = a; wd < b; ++wd) eq_local += __popc(zinc_load_coherent(&eqw[wd]));
    unsigned eq_total;
    unsigned rank = zinc_qsa_scan(eq_local, scan, eq_total);
    unsigned sel_local = 0u;
    for (unsigned wd = a; wd < b; ++wd) {
        unsigned eq = zinc_load_coherent(&eqw[wd]);
        const unsigned gt = zinc_load_coherent(&mrow[wd]);
        unsigned bits = gt;
        while (eq != 0u && rank < need_eq) {
            const unsigned low = eq & (0u - eq);
            bits |= low;
            eq ^= low;
            ++rank;
        }
        rank += __popc(eq);
        if (bits != gt) mrow[wd] = bits;
        s_bits[wd] = bits;
        sel_local += __popc(bits);
    }
    list += (size_t)t * pc.list_stride;
    unsigned sel_total;
    unsigned out = 1u + zinc_qsa_scan(sel_local, scan, sel_total) * pc.kpool;
    for (unsigned wd = a; wd < b; ++wd) {
        const unsigned bits = s_bits[wd];
        for (unsigned j = 0u; j < 32u; ++j) if ((bits >> j) & 1u) {
            const unsigned g = wd * 32u + j;
            for (unsigned m = 0u; m < pc.kpool; ++m) list[out++] = g * pc.kpool + m;
        }
    }
    if (tid == 0u) {
        unsigned n = 1u + sel_total * pc.kpool;
        for (unsigned key = nv * pc.kpool; key <= position; ++key) list[n++] = key;
        list[0] = n - 1u;
        state[3] = 0u;
    }
}

// Block-sparse causal attention for Qwen4 prefill. A tile of 16 consecutive
// tokens visits only the key blocks one of its tokens sees: the blocks the QSA
// indexer selected for it, every complete block while it has at most n_top
// (or every block without `use_mask`), and its incomplete tail.
//
// qwen4_qsa_tile_list writes, for tile i, list[i * stride ..] = block | bits << 16
// for each such block in order, bits marking the tile's tokens that see it, and
// counts[i] = their number. Blocks are kpool keys; the block index needs < 2^16.
// grid = (ceil(T / 16)), block = 256.
struct QsaTileListPush { unsigned T, base, kpool, n_top, words, stride, use_mask; };
extern "C" __global__ __launch_bounds__(256) void qwen4_qsa_tile_list(const unsigned* mask, unsigned* list, unsigned* counts, QsaTileListPush pc) {
    __shared__ unsigned scan[256];
    const unsigned tid = threadIdx.x, t0 = blockIdx.x * 16u;
    const unsigned tn = min(16u, pc.T - t0);
    const unsigned end = (pc.base + t0 + tn - 1u) / pc.kpool + 1u;
    unsigned* out = list + (size_t)blockIdx.x * pc.stride;
    unsigned running = 0u;
    for (unsigned g0 = 0u; g0 < end; g0 += 256u) {
        const unsigned g = g0 + tid;
        unsigned bits = 0u;
        if (g < end) {
            for (unsigned j = 0u; j < tn; ++j) {
                const unsigned position = pc.base + t0 + j;
                if (g * pc.kpool > position) continue;
                const unsigned nv = (position + 1u) / pc.kpool;
                bool sees = !pc.use_mask || nv <= pc.n_top || g >= nv;
                if (!sees) sees = (mask[(size_t)(t0 + j) * pc.words + (g >> 5)] >> (g & 31u)) & 1u;
                if (sees) bits |= 1u << j;
            }
        }
        unsigned total;
        const unsigned at = zinc_qsa_scan(bits != 0u ? 1u : 0u, scan, total);
        if (bits != 0u) out[running + at] = g | (bits << 16);
        running += total;
    }
    if (tid == 0u) counts[blockIdx.x] = running;
}

// F16 staging of a layer's F32 cache for qwen4_qsa_attention, blocks [0, blocks):
// k16 keeps the cache layout [positions, kv_heads * 256]; vb holds each block's
// values transposed, [blocks, kv_heads, 256 dims, 4 keys], so one 16-byte load
// brings two dimensions of a whole block. grid = (ceil(blocks * kv_heads * 128 / 256)), block 256.
struct QsaStagePush { unsigned blocks, kv_heads; };
template <typename Kv>
__device__ __forceinline__ void zinc_qsa_stage_kv(const Kv* __restrict__ k, const Kv* __restrict__ v,
                                                  half* __restrict__ k16, half* __restrict__ vb, QsaStagePush pc) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)pc.blocks * pc.kv_heads * 128u) return;
    const unsigned dp = (unsigned)(i & 127u), h = (unsigned)((i >> 7) % pc.kv_heads);
    const size_t b = (i >> 7) / pc.kv_heads;
    const size_t stride = (size_t)pc.kv_heads * 256u, col = (size_t)h * 256u + 2u * dp;
    unsigned short lo[4], hi[4];
#pragma unroll
    for (unsigned j = 0; j < 4u; ++j) {
        const size_t row = (b * 4u + j) * stride + col;
        const float2 kk = zinc_kv_load2(k, row), vv = zinc_kv_load2(v, row);
        *(half2*)(k16 + row) = __floats2half2_rn(kk.x, kk.y);
        lo[j] = __half_as_ushort(__float2half_rn(vv.x));
        hi[j] = __half_as_ushort(__float2half_rn(vv.y));
    }
    half* dst = vb + ((b * pc.kv_heads + h) * 256u + 2u * dp) * 4u;
    *(uint4*)dst = make_uint4(lo[0] | (unsigned)lo[1] << 16, lo[2] | (unsigned)lo[3] << 16,
                              hi[0] | (unsigned)hi[1] << 16, hi[2] | (unsigned)hi[3] << 16);
}
extern "C" __global__ void qwen4_qsa_stage_kv(const float* __restrict__ k, const float* __restrict__ v,
                                               half* __restrict__ k16, half* __restrict__ vb, QsaStagePush pc) {
    zinc_qsa_stage_kv(k, v, k16, vb, pc);
}
// Its Q8-cache twin (ZINC_KV_CACHE=q8).
extern "C" __global__ void qwen4_qsa_stage_kv_q8kv(const ZincKvQ8* __restrict__ k, const ZincKvQ8* __restrict__ v,
                                                    half* __restrict__ k16, half* __restrict__ vb, QsaStagePush pc) {
    zinc_qsa_stage_kv(k, v, k16, vb, pc);
}

// Attention over the blocks qwen4_qsa_tile_list chose, with gfx12 F16 WMMA and
// F32 accumulation (the precision of the hipBLAS path it replaces). One block
// owns a tile and a KV head; wave w is query head kv * 8 + w, its 16 tokens the
// columns of every WMMA: S^T = K Q^T, then O^T += V^T P^T, so a score tile is
// already laid out as the next WMMA's P^T operand and each lane's accumulators
// belong to one token. 32 keys (8 blocks of 4) per step through LDS: K as rows,
// V transposed into groups of 8 keys per dimension.
// q is [T, heads, 256]; k16 and vb come from qwen4_qsa_stage_kv; out is
// [T, heads, 256]. head_dim == 256, heads == 8 * kv_heads, kpool == 4.
// grid = (ceil(T / 16), kv_heads), block = 256.
struct QsaAttnPush { unsigned T, base, heads, kv_heads, stride, scale, sink; };
#if defined(ZINC_ROCM) && !defined(ZINC_INTEL) // gfx12 WMMA: not built for Intel
typedef _Float16 zinc_qsa_h8 __attribute__((ext_vector_type(8)));
// The attention's key and value pieces. Staged: the F16 copies
// qwen4_qsa_stage_kv made. Direct (ZincQsaDirect<Kv>): the layer's cache,
// converted to F16 here as the staging kernel converts it, so the same F16
// values reach the matrix cores: the F16 rounding of each cached value, for
// the Q8 cache of the F32 product scale * q, which both compile to one
// v_fma_mix (one rounding).
struct ZincQsaStaged {
    const half* k16; const half* vb;
    // Eight keys' values of key position kp, dimensions d0 .. d0 + 7 of KV head kvh.
    __device__ __forceinline__ zinc_qsa_h8 key8(size_t kp, size_t kv_stride, unsigned kvh, unsigned d0) const {
        return *(const zinc_qsa_h8*)((const _Float16*)k16 + kp * kv_stride + (size_t)kvh * 256u + d0);
    }
    // Block blk's four keys of dimension 2 dp (halves 0-3) and 2 dp + 1 (halves 4-7).
    __device__ __forceinline__ zinc_qsa_h8 value8(size_t blk, unsigned kv_heads, unsigned kvh, unsigned dp, size_t) const {
        return *(const zinc_qsa_h8*)((const _Float16*)vb + ((blk * kv_heads + kvh) * 256u + 2u * dp) * 4u);
    }
};
template <typename Kv> struct ZincQsaDirect {
    const Kv* k; const Kv* v;
    __device__ __forceinline__ zinc_qsa_h8 key8(size_t kp, size_t kv_stride, unsigned kvh, unsigned d0) const {
        const size_t row = kp * kv_stride + (size_t)kvh * 256u + d0;
        const float4 a = zinc_kv_load4(k, row), b = zinc_kv_load4(k, row + 4u);
        return (zinc_qsa_h8){ (_Float16)a.x, (_Float16)a.y, (_Float16)a.z, (_Float16)a.w,
                              (_Float16)b.x, (_Float16)b.y, (_Float16)b.z, (_Float16)b.w };
    }
    // The caller's lanes dp come in quads 4 q .. 4 q + 3 of one wave with one
    // blk, all active. Lane 4 q + j reads dimensions 8 q .. 8 q + 7 of key
    // 4 blk + j, a row piece (one 8-byte or 32-byte load rather than four
    // narrow ones per lane), and the quad transposes its 4 x 4 F16 pairs so
    // lane dp ends with dimensions 2 dp and 2 dp + 1 of all four keys.
    __device__ __forceinline__ zinc_qsa_h8 value8(size_t blk, unsigned, unsigned kvh, unsigned dp, size_t kv_stride) const {
        typedef _Float16 h2 __attribute__((ext_vector_type(2)));
        const unsigned j = dp & 3u;
        const size_t row = (blk * 4u + j) * kv_stride + (size_t)kvh * 256u + 8u * (dp >> 2);
        const float4 a = zinc_kv_load4(v, row), b = zinc_kv_load4(v, row + 4u);
        int w0 = __builtin_bit_cast(int, (h2){ (_Float16)a.x, (_Float16)a.y });
        int w1 = __builtin_bit_cast(int, (h2){ (_Float16)a.z, (_Float16)a.w });
        int w2 = __builtin_bit_cast(int, (h2){ (_Float16)b.x, (_Float16)b.y });
        int w3 = __builtin_bit_cast(int, (h2){ (_Float16)b.z, (_Float16)b.w });
        // Swap 2 x 2 blocks with the lane two away (quad_perm 2,3,0,1), then
        // single pairs with the neighbour (quad_perm 1,0,3,2).
        const bool hi = (j & 2u) != 0u, odd = (j & 1u) != 0u;
        int r0 = __builtin_amdgcn_mov_dpp(hi ? w0 : w2, 0x4E, 0xF, 0xF, false);
        int r1 = __builtin_amdgcn_mov_dpp(hi ? w1 : w3, 0x4E, 0xF, 0xF, false);
        if (hi) { w0 = r0; w1 = r1; } else { w2 = r0; w3 = r1; }
        r0 = __builtin_amdgcn_mov_dpp(odd ? w0 : w1, 0xB1, 0xF, 0xF, false);
        r1 = __builtin_amdgcn_mov_dpp(odd ? w2 : w3, 0xB1, 0xF, 0xF, false);
        if (odd) { w0 = r0; w2 = r1; } else { w1 = r0; w3 = r1; }
        const h2 k0 = __builtin_bit_cast(h2, w0), k1 = __builtin_bit_cast(h2, w1);
        const h2 k2 = __builtin_bit_cast(h2, w2), k3 = __builtin_bit_cast(h2, w3);
        return (zinc_qsa_h8){ k0.x, k1.x, k2.x, k3.x, k0.y, k1.y, k2.y, k3.y };
    }
};
template <typename Src>
__device__ __forceinline__ void zinc_qsa_attention(
    const float* __restrict__ q, const Src src,
    const unsigned* __restrict__ list, const unsigned* __restrict__ counts, const float* __restrict__ sinks,
    float* __restrict__ out, QsaAttnPush pc) {
    typedef zinc_qsa_h8 h8;
    typedef float f8 __attribute__((ext_vector_type(8)));
    constexpr unsigned KS = 264u; // halves per K row: 256 + 8 keeps b128 reads conflict-free
    __shared__ __attribute__((aligned(16))) _Float16 ks[32u * KS];
    __shared__ __attribute__((aligned(16))) _Float16 vt[4u * 256u * 8u];
    __shared__ unsigned entry[8];
    const unsigned tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
    const unsigned qc = lane & 15u, hh = lane >> 4;
    const unsigned kvh = blockIdx.y, head = kvh * 8u + wave;
    const unsigned t = blockIdx.x * 16u + qc;
    const bool tv = t < pc.T;
    const unsigned position = pc.base + t;
    const unsigned last = pc.base + min(pc.T, blockIdx.x * 16u + 16u) - 1u;
    const size_t kv_stride = (size_t)pc.kv_heads * 256u;
    const float scale = pc.scale ? __uint_as_float(pc.scale) : 0.0625f;

    h8 qf[16];
    {
        const float* qr = q + ((size_t)(tv ? t : 0u) * pc.heads + head) * 256u + 8u * hh;
#pragma unroll
        for (unsigned s = 0; s < 16u; ++s) {
            const float4 a = *(const float4*)(qr + 16u * s), b = *(const float4*)(qr + 16u * s + 4u);
            const h8 v = { (_Float16)a.x, (_Float16)a.y, (_Float16)a.z, (_Float16)a.w,
                           (_Float16)b.x, (_Float16)b.y, (_Float16)b.z, (_Float16)b.w };
            qf[s] = tv ? v : (h8){};
        }
    }
    f8 o[16];
#pragma unroll
    for (unsigned r = 0; r < 16u; ++r) o[r] = (f8){};
    float m = -3.4e38f, l = 0.0f;
    const unsigned count = counts[blockIdx.x];
    const unsigned* tl = list + (size_t)blockIdx.x * pc.stride;
    for (unsigned c = 0; c < count; c += 8u) {
        __syncthreads(); // the previous step's readers are done
        if (tid < 8u) entry[tid] = c + tid < count ? tl[c + tid] : 0u;
        __syncthreads();
        // K rows: 32 keys x 32 pieces of 8.
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            const unsigned i = tid + 256u * j, key = i >> 5, part = i & 31u;
            const unsigned e = entry[key >> 2];
            const unsigned kp = (e & 0xFFFFu) * 4u + (key & 3u);
            h8 x = {};
            if ((e >> 16) != 0u && kp <= last) x = src.key8(kp, kv_stride, kvh, part * 8u);
            *(h8*)&ks[key * KS + part * 8u] = x;
        }
        // V^T: a pair of blocks (one LDS group of 8 keys) and two dimensions per item.
        // g = i >> 7 is one value over 128 consecutive threads, so a wave reads
        // one entry and takes one side of the validity test below: the quads
        // ZincQsaDirect::value8 transposes across are always whole.
#pragma unroll
        for (unsigned j = 0; j < 2u; ++j) {
            const unsigned i = tid + 256u * j, g = i >> 7, dp = i & 127u;
            h8 x[2];
#pragma unroll
            for (unsigned s = 0; s < 2u; ++s) {
                const unsigned e = entry[2u * g + s], blk = e & 0xFFFFu;
                x[s] = (e >> 16) != 0u ? src.value8(blk, pc.kv_heads, kvh, dp, kv_stride) : (h8){};
#pragma unroll
                for (unsigned k = 0; k < 4u; ++k) if (blk * 4u + k > last) { x[s][k] = 0; x[s][4u + k] = 0; }
            }
            const h8 d0 = { x[0][0], x[0][1], x[0][2], x[0][3], x[1][0], x[1][1], x[1][2], x[1][3] };
            const h8 d1 = { x[0][4], x[0][5], x[0][6], x[0][7], x[1][4], x[1][5], x[1][6], x[1][7] };
            *(h8*)&vt[(g * 256u + 2u * dp) * 8u] = d0;
            *(h8*)&vt[(g * 256u + 2u * dp + 1u) * 8u] = d1;
        }
        __syncthreads();
        f8 s0 = {}, s1 = {};
#pragma unroll
        for (unsigned s = 0; s < 16u; ++s) {
            const h8 a0 = *(const h8*)&ks[qc * KS + 16u * s + 8u * hh];
            const h8 a1 = *(const h8*)&ks[(16u + qc) * KS + 16u * s + 8u * hh];
            s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, qf[s], s0);
            s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, qf[s], s1);
        }
        // Lane (qc, hh) holds keys 8 hh + k of each 16-key half: blocks 2 hh and 2 hh + 1.
        float x0[8], x1[8];
        float mx = -3.4e38f;
#pragma unroll
        for (unsigned k = 0; k < 8u; ++k) {
            const unsigned e0 = entry[2u * hh + (k >> 2)], e1 = entry[4u + 2u * hh + (k >> 2)];
            const unsigned p0 = (e0 & 0xFFFFu) * 4u + (k & 3u), p1 = (e1 & 0xFFFFu) * 4u + (k & 3u);
            const bool v0 = tv && ((e0 >> (16u + qc)) & 1u) && p0 <= position;
            const bool v1 = tv && ((e1 >> (16u + qc)) & 1u) && p1 <= position;
            x0[k] = v0 ? s0[k] * scale : -3.4e38f;
            x1[k] = v1 ? s1[k] * scale : -3.4e38f;
            mx = fmaxf(mx, fmaxf(x0[k], x1[k]));
        }
        mx = fmaxf(mx, __shfl_xor(mx, 16));
        const float mn = fmaxf(m, mx);
        const float r = __expf(m - mn);
        m = mn;
        l *= r;
        h8 p0, p1;
#pragma unroll
        for (unsigned k = 0; k < 8u; ++k) {
            const float a = x0[k] > -3.0e38f ? __expf(x0[k] - m) : 0.0f;
            const float b = x1[k] > -3.0e38f ? __expf(x1[k] - m) : 0.0f;
            l += a + b;
            p0[k] = (_Float16)a;
            p1[k] = (_Float16)b;
        }
#pragma unroll
        for (unsigned rr = 0; rr < 16u; ++rr) {
            o[rr] *= r;
            const h8 v0 = *(const h8*)&vt[(hh * 256u + rr * 16u + qc) * 8u];
            const h8 v1 = *(const h8*)&vt[((2u + hh) * 256u + rr * 16u + qc) * 8u];
            o[rr] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v0, p0, o[rr]);
            o[rr] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v1, p1, o[rr]);
        }
    }
    if (!tv) return;
    float sum = l + __shfl_xor(l, 16);
    float factor = 1.0f;
    const float sink = sinks[pc.sink + head];
    if (sink == sink) {
        const float mm = fmaxf(m, sink);
        factor = sum > 0.0f ? __expf(m - mm) : 0.0f;
        sum = sum * factor + __expf(sink - mm);
    }
    factor = sum > 0.0f ? factor / sum : 0.0f;
    float* dst = out + ((size_t)t * pc.heads + head) * 256u + 8u * hh;
#pragma unroll
    for (unsigned rr = 0; rr < 16u; ++rr) {
        *(float4*)(dst + 16u * rr) = make_float4(o[rr][0] * factor, o[rr][1] * factor, o[rr][2] * factor, o[rr][3] * factor);
        *(float4*)(dst + 16u * rr + 4u) = make_float4(o[rr][4] * factor, o[rr][5] * factor, o[rr][6] * factor, o[rr][7] * factor);
    }
}
extern "C" __global__ __launch_bounds__(256) void qwen4_qsa_attention(
    const float* __restrict__ q, const half* __restrict__ k16, const half* __restrict__ vb,
    const unsigned* __restrict__ list, const unsigned* __restrict__ counts, const float* __restrict__ sinks,
    float* __restrict__ out, QsaAttnPush pc) {
    zinc_qsa_attention(q, ZincQsaStaged{ k16, vb }, list, counts, sinks, out, pc);
}
// Direct twins: keys and values straight from the layer's F32 or Q8 cache,
// so sparse attention needs no staging copy of the whole context.
extern "C" __global__ __launch_bounds__(256) void qwen4_qsa_attention_f32kv(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const unsigned* __restrict__ list, const unsigned* __restrict__ counts, const float* __restrict__ sinks,
    float* __restrict__ out, QsaAttnPush pc) {
    zinc_qsa_attention(q, ZincQsaDirect<float>{ k, v }, list, counts, sinks, out, pc);
}
extern "C" __global__ __launch_bounds__(256) void qwen4_qsa_attention_q8kv(
    const float* __restrict__ q, const ZincKvQ8* __restrict__ k, const ZincKvQ8* __restrict__ v,
    const unsigned* __restrict__ list, const unsigned* __restrict__ counts, const float* __restrict__ sinks,
    float* __restrict__ out, QsaAttnPush pc) {
    zinc_qsa_attention(q, ZincQsaDirect<ZincKvQ8>{ k, v }, list, counts, sinks, out, pc);
}
#elif !defined(ZINC_INTEL) // NVRTC builds no-argument stubs
extern "C" __global__ void qwen4_qsa_attention() {}
extern "C" __global__ void qwen4_qsa_attention_f32kv() {}
extern "C" __global__ void qwen4_qsa_attention_q8kv() {}
#endif

#ifdef ZINC_INTEL
// ---- zinc_intel_hgemm / zinc_intel_sgemm — BLAS stand-ins for Level Zero ----
// The Intel backend has no vendor BLAS (oneMKL is outside ZINC's dependency
// set), so src/level_zero/level_zero_shim.c implements cuda_cublas_* and
// rocm_try_sgemm on these two kernels. cuBLAS semantics, column-major:
// C = op(A) * op(B) + beta * C with op(A) M x K, op(B) K x N, leading
// dimensions and per-batch element strides; alpha is always 1. Plain 64x64
// shared-memory tiles, 4x4 outputs per thread: correct for every shape and
// transpose forward_cuda passes, and each output sums K in the same order
// whatever the matrix width. Deliberately untuned: prefill speed is not a
// goal of the Level Zero bring-up, and DPAS GEMMs are the real replacement.
struct IntelGemmPush {
    unsigned M, N, K, trans_a, trans_b, lda, ldb, ldc;
    unsigned long long stride_a, stride_b, stride_c;
    float beta;
    unsigned pad;
};

template <typename T>
__device__ __forceinline__ void zinc_intel_gemm(const T* A, const T* B, float* C, const IntelGemmPush& pc) {
    __shared__ float As[16][64];
    __shared__ float Bs[16][64];
    const unsigned tid = threadIdx.x, tx = tid & 15u, ty = tid >> 4;
    const unsigned m0 = blockIdx.x * 64u, n0 = blockIdx.y * 64u;
    const size_t z = blockIdx.z;
    A += z * pc.stride_a;
    B += z * pc.stride_b;
    C += z * pc.stride_c;
    float acc[4][4];
#pragma unroll
    for (int a = 0; a < 4; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) acc[a][b] = 0.0f;
    for (unsigned k0 = 0; k0 < pc.K; k0 += 16u) {
#pragma unroll
        for (unsigned u = 0; u < 4u; ++u) {
            const unsigned e = tid + u * 256u, r = e & 63u, kk = e >> 6;
            const unsigned i = m0 + r, j = n0 + r, k = k0 + kk;
            float av = 0.0f, bv = 0.0f;
            if (i < pc.M && k < pc.K)
                av = (float)A[pc.trans_a ? (size_t)k + (size_t)i * pc.lda : (size_t)i + (size_t)k * pc.lda];
            if (j < pc.N && k < pc.K)
                bv = (float)B[pc.trans_b ? (size_t)j + (size_t)k * pc.ldb : (size_t)k + (size_t)j * pc.ldb];
            As[kk][r] = av;
            Bs[kk][r] = bv;
        }
        __syncthreads();
#pragma unroll
        for (unsigned kk = 0; kk < 16u; ++kk) {
            float av[4], bv[4];
#pragma unroll
            for (int a = 0; a < 4; ++a) av[a] = As[kk][tx + 16u * (unsigned)a];
#pragma unroll
            for (int b = 0; b < 4; ++b) bv[b] = Bs[kk][ty + 16u * (unsigned)b];
#pragma unroll
            for (int a = 0; a < 4; ++a)
#pragma unroll
                for (int b = 0; b < 4; ++b) acc[a][b] = fmaf(av[a], bv[b], acc[a][b]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int a = 0; a < 4; ++a) {
        const unsigned i = m0 + tx + 16u * (unsigned)a;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const unsigned j = n0 + ty + 16u * (unsigned)b;
            if (i < pc.M && j < pc.N) {
                float* c = C + (size_t)i + (size_t)j * pc.ldc;
                // beta == 0 must not read C: cuBLAS ignores its contents then.
                *c = pc.beta != 0.0f ? fmaf(pc.beta, *c, acc[a][b]) : acc[a][b];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void zinc_intel_hgemm(const half* A, const half* B, float* C, IntelGemmPush pc) {
    zinc_intel_gemm<half>(A, B, C, pc);
}

extern "C" __global__ __launch_bounds__(256) void zinc_intel_sgemm(const float* A, const float* B, float* C, IntelGemmPush pc) {
    zinc_intel_gemm<float>(A, B, C, pc);
}
#endif // ZINC_INTEL
