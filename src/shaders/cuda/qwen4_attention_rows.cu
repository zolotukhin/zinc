// Qwen4's attention for the rows of a pass, a request's verify or one over request slots,
// as one launch (ROCm; compiled in one module after qwen4_resident_rows.cu, whose helpers
// it uses).
//
// Each row reads the keys of its slot up to its own place, or those that the indexer chose
// for it: up to 2,051 of them, with eight query heads for each of the two K/V heads. The
// plain path takes two launches. attention_split has a block for every 16 keys of a row and
// K/V head, and writes the sum of their values for each query head, 258 floats.
// attention_split_combine_gate then weighs and adds those sums. Its blocks spend most of
// their time on their start and on waiting for one load after the other.
//
// Here a row's K/V head has two blocks, which meet once:
// - First each scores half of the splits (of 16 keys). A wave has the queries of all eight
//   heads in registers, a lane eight of the 256 columns, and takes four keys at a time. It
//   leaves in memory the keys' weights within their split, each split's greatest score and
//   the sum of its weights.
// - When both are done, each adds up the values of half of the columns. The combine's order
//   has four sums, over every fourth split. So four waves, one on each SIMD, take one of
//   them each, with the weights in scalar registers and the values of the next two splits on
//   their way. The other waves prepare what the last step needs.
//
// The two blocks of a pair stand next to each other in the launch, so when one waits for
// the other, that one is running or the next to start.
//
// The words of the output are those of the two launches: the same products in the same
// order (tools/validate_rocm_qwen4_attention_rows.c compares them). A sum over the lanes of
// a wave is a tree there; here some of its levels lie in other lanes.
#if defined(ZINC_ROCM) && !defined(ZINC_INTEL)
namespace qwen4_rows {
namespace attention {
using wide::resident::at;
using wide::resident::constant;
using wide::resident::reserve;
using wide::resident::F4;
using wide::resident::F8;
using wide::resident::F16v;
using wide::resident::F32v;
typedef unsigned U2 __attribute__((ext_vector_type(2)));
typedef unsigned U16 __attribute__((ext_vector_type(16)));
typedef unsigned Words16 __attribute__((ext_vector_type(16), aligned(4)));

enum { kThreads = 512, kWaves = 16, kHeads = 8, kOwn = 128, kKeys = 16, kSplits = 132, kChains = 4 };
enum { kKeyBytes = 576, kHeadBytes = 288, kHalfBytes = 144 }; // of a key in the cache, 36 for 32 values
// What a row's K/V head has in memory: for each split its keys' weights for each query head,
// where its keys' values are, and each head's greatest score and sum of weights; then each
// block's greatest scores, and the word that says it is done.
enum { kWeights = 0, kPlaces = kSplits * 512, kSums = kPlaces + kSplits * 128, kMost = kSums + kSplits * 64, kDone = kMost + 256, kScratch = 96 << 10 };
static_assert(kDone + 512 <= kScratch, "a row's place in memory");
constexpr float kNothing = -3.4e38f;

struct Push {
    unsigned sink_offset, list_stride, kv_stride;
    unsigned launch; // no other launch's
    unsigned attn_scale_bits;
    ZincSlotRows t; // shift[i]: 1 for a row that reads the keys in its list
};

// After vector instructions in an assembler text that read scalar registers: the compiler,
// which has not seen them, may write and read these again without the wait that the card
// needs in between (AMDGPUWaitSGPRHazards.cpp in LLVM). Four of these end its need.
#define ZINC_FORGET_SCALARS "ds_nop\nds_nop\nds_nop\nds_nop\n"

// The value of the lane whose number differs in bit 16, or in bit 8.
__device__ __forceinline__ float over16(float v) {
    return __uint_as_float(__builtin_amdgcn_permlanex16(0u, __float_as_uint(v), 0x76543210u, 0xfedcba98u, false, false));
}
__device__ __forceinline__ float over8(float v) {
    return __uint_as_float(__builtin_amdgcn_permlane16(0u, __float_as_uint(v), 0xfedcba98u, 0x76543210u, false, false));
}
// A lane's number, computed where it is used.
__device__ __forceinline__ unsigned lane_of() {
    unsigned lane;
    asm volatile("v_mbcnt_lo_u32_b32 %0, -1, 0" : "=v"(lane));
    return lane;
}

// ---- Four keys' scores -------------------------------------------------------------------
// A lane has columns 4 l .. and 128 + 4 l .. of the queries and keys. Registers:
//   v0 to v31     two keys' products for head g: 4 g + 0, 1 (x and y), + 2, 3 (z and w)
//   v32 to v63    the sums, four keys for head g: 32 + 4 g + key
//   v66 to v129   the queries: 66 + 8 g + 4 (half) + column
//   v131 to v146  two keys: 131 + 8 key + 4 (half) + column
//   v65, v130, v149, v150  their blocks' scales
// The two halves of a double instruction must read different banks (number % 4). It has the
// same query column for two keys, which gives one value and two sums to read, in three
// banks; the keys' columns, in the fourth, stay in the operand cache over the eight heads.
//
// Each score is a tree over the 64 parts of four columns. Its first level adds a lane's
// two, the next five the lanes that differ in bit 16, 8, 4, 2 and 1. Every exchange takes two
// sums and leaves one in each lane: 31 of them for the 32 sums. At the end lane l has the
// score of key l / 8 for query head l % 8.
#define ZINC_ATTENTION_SCORES \
    ".macro ZA_LOAD j\n" \
    "v_permlane16_b32 v65, v[%[w]+4*\\j], 0, %[eights]\n" \
    "v_permlane16_b32 v130, v[%[w]+4*\\j+2], 0, %[eights]\n" \
    "v_permlane16_b32 v149, v[%[w]+4*\\j+4], 0, %[eights]\n" \
    "v_permlane16_b32 v150, v[%[w]+4*\\j+6], 0, %[eights]\n" \
    "v_xor_b32_e32 v134, 0x80808080, v[%[w]+4*\\j+1]\n" \
    "v_xor_b32_e32 v138, 0x80808080, v[%[w]+4*\\j+3]\n" \
    "v_xor_b32_e32 v142, 0x80808080, v[%[w]+4*\\j+5]\n" \
    "v_xor_b32_e32 v146, 0x80808080, v[%[w]+4*\\j+7]\n" \
    ".irp r, 131,135,139,143\n" \
    "v_cvt_f32_ubyte0_e32 v[\\r], v[\\r+3]\n" \
    ".endr\n" \
    ".irp r, 131,135,139,143\n" \
    "v_cvt_f32_ubyte1_e32 v[\\r+1], v[\\r+3]\n" \
    ".endr\n" \
    ".irp r, 131,135,139,143\n" \
    "v_cvt_f32_ubyte2_e32 v[\\r+2], v[\\r+3]\n" \
    ".endr\n" \
    ".irp r, 131,135,139,143\n" \
    "v_cvt_f32_ubyte3_e32 v[\\r+3], v[\\r+3]\n" \
    ".endr\n" \
    ".irp r, 131,135,139,143,133,137,141,145\n" \
    "v_dual_add_f32 v[\\r], 0xc3000000, v[\\r] :: v_dual_add_f32 v[\\r+1], 0xc3000000, v[\\r+1]\n" \
    ".endr\n" \
    ".irp r, 131,133\n" \
    "v_dual_mul_f32 v[\\r], v65, v[\\r] :: v_dual_mul_f32 v[\\r+1], v65, v[\\r+1]\n" \
    "v_dual_mul_f32 v[\\r+4], v130, v[\\r+4] :: v_dual_mul_f32 v[\\r+5], v130, v[\\r+5]\n" \
    "v_dual_mul_f32 v[\\r+8], v149, v[\\r+8] :: v_dual_mul_f32 v[\\r+9], v149, v[\\r+9]\n" \
    "v_dual_mul_f32 v[\\r+12], v150, v[\\r+12] :: v_dual_mul_f32 v[\\r+13], v150, v[\\r+13]\n" \
    ".endr\n" \
    ".endm\n" \
    ".macro ZA_RUN op, to, c, p\n" \
    ".irp g, 0,1,2,3,4,5,6,7\n" \
    "v_dual_\\op\\()_f32 v[4*\\g+\\to], v[131+4*\\p+\\c], v[66+8*\\g+4*\\p+\\c] :: v_dual_\\op\\()_f32 v[4*\\g+\\to+1], v[66+8*\\g+4*\\p+\\c], v[139+4*\\p+\\c]\n" \
    ".endr\n" \
    ".endm\n" \
    ".macro ZA_DOT p\n" \
    "ZA_RUN mul, 0, 1, \\p\n" \
    "ZA_RUN mul, 2, 3, \\p\n" \
    "ZA_RUN fmac, 0, 0, \\p\n" \
    "ZA_RUN fmac, 2, 2, \\p\n" \
    ".endm\n" \
    ".macro ZA_KEYS j, k\n" /* keys j and j + 1; k = 2 - j */ \
    "ZA_LOAD \\j\n" \
    "ZA_DOT 0\n" \
    ".irp g, 0,1,2,3,4,5,6,7\n" \
    "v_dual_add_f32 v[32+4*\\g+\\j], v[4*\\g], v[4*\\g+2] :: v_dual_add_f32 v[33+4*\\g+\\j], v[4*\\g+1], v[4*\\g+3]\n" \
    ".endr\n" \
    "ZA_DOT 1\n" \
    ".irp g, 0,1,2,3,4,5,6,7\n" \
    "v_dual_add_f32 v[4*\\g+\\k], v[4*\\g], v[4*\\g+2] :: v_dual_add_f32 v[4*\\g+1+\\k], v[4*\\g+1], v[4*\\g+3]\n" \
    ".endr\n" \
    ".irp g, 0,1,2,3,4,5,6,7\n" \
    "v_dual_add_f32 v[32+4*\\g+\\j], v[32+4*\\g+\\j], v[4*\\g+\\k] :: v_dual_add_f32 v[33+4*\\g+\\j], v[33+4*\\g+\\j], v[4*\\g+1+\\k]\n" \
    ".endr\n" \
    ".endm\n" \
    ".macro ZA_LANES mask\n" /* those that keep the second of two sums */ \
    "s_mov_b32 vcc_lo, \\mask\n" \
    "s_wait_alu depctr_sa_sdst(0)\n" \
    ".endm\n" \
    ".macro ZA_PART at, a, b\n" /* what a lane keeps, and what it gives away */ \
    "v_dual_cndmask_b32 v[\\at], v[\\a], v[\\b] :: v_dual_cndmask_b32 v[\\at+1], v[\\b], v[\\a]\n" \
    ".endm\n" \
    ".macro ZA_MEET to, at\n" \
    "v_dual_add_f32 v[\\to], v[\\at], v[\\at+1] :: v_dual_add_f32 v[\\to+1], v[\\at+2], v[\\at+3]\n" \
    ".endm\n" \
    "ZA_KEYS 0, 2\n" \
    "ZA_KEYS 2, 0\n" \
    "ZA_LANES 0xffff0000\n" \
    ".irp g, 0,1,2,3,4,5,6,7\n" \
    "ZA_PART 4*\\g, 32+4*\\g, 34+4*\\g\n" \
    "ZA_PART 4*\\g+2, 33+4*\\g, 35+4*\\g\n" \
    ".endr\n" \
    ".irp g, 0,1,2,3,4,5,6,7\n" \
    "v_permlanex16_b32 v[4*\\g+1], v[4*\\g+1], %[id0], %[id1]\n" \
    "v_permlanex16_b32 v[4*\\g+3], v[4*\\g+3], %[id0], %[id1]\n" \
    ".endr\n" \
    ".irp g, 0,1,2,3,4,5,6,7\n" \
    "ZA_MEET 32+4*\\g, 4*\\g\n" \
    ".endr\n" \
    "ZA_LANES 0xff00ff00\n" \
    ".irp g, 0,1,2,3,4,5,6,7\n" \
    "ZA_PART 2*\\g, 32+4*\\g, 33+4*\\g\n" \
    ".endr\n" \
    ".irp g, 0,1,2,3,4,5,6,7\n" \
    "v_permlane16_b32 v[2*\\g+1], v[2*\\g+1], %[id1], %[id0]\n" \
    ".endr\n" \
    ".irp g, 0,2,4,6\n" \
    "ZA_MEET 32+\\g, 2*\\g\n" \
    ".endr\n" \
    "ZA_LANES 0xf0f0f0f0\n" \
    ".irp g, 0,1,2,3\n" \
    "ZA_PART 2*\\g, 32+2*\\g, 33+2*\\g\n" \
    ".endr\n" \
    ".irp g, 0,1,2,3\n" \
    "v_permlane16_b32 v[2*\\g+1], v[2*\\g+1], %[four0], %[four1]\n" \
    ".endr\n" \
    "ZA_MEET 32, 0\n" \
    "ZA_MEET 34, 4\n" \
    "ZA_LANES 0xcccccccc\n" \
    "ZA_PART 0, 32, 33\n" \
    "ZA_PART 2, 34, 35\n" \
    "v_permlane16_b32 v1, v1, %[two0], %[two1]\n" \
    "v_permlane16_b32 v3, v3, %[two0], %[two1]\n" \
    "ZA_MEET 32, 0\n" \
    "ZA_LANES 0xaaaaaaaa\n" \
    "ZA_PART 0, 32, 33\n" \
    "v_permlane16_b32 v1, v1, %[one0], %[one1]\n" \
    "v_add_f32_e32 %[x], v0, v1\n" \
    ".purgem ZA_LOAD\n" \
    ".purgem ZA_RUN\n" \
    ".purgem ZA_DOT\n" \
    ".purgem ZA_KEYS\n" \
    ".purgem ZA_LANES\n" \
    ".purgem ZA_PART\n" \
    ".purgem ZA_MEET\n"
#define ZINC_ATTENTION_SCORES_USES \
    "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", \
    "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40", "v41", "v42", "v43", "v44", \
    "v45", "v46", "v47", "v48", "v49", "v50", "v51", "v52", "v53", "v54", "v55", "v56", "v57", "v58", "v59", "v60", "v61", "v62", "v63", "v65", "v130", "v131", \
    "v132", "v133", "v134", "v135", "v136", "v137", "v138", "v139", "v140", "v141", "v142", "v143", "v144", "v145", "v146", "v149", "v150", "vcc"

// The queries of a K/V head's eight heads. Block g of eight has head 0, 4, 2, 6, 1, 5, 3, 7:
// the exchanges over bits 4, 2 and 1 then leave head l % 8 in lane l.
struct Queries {
    F32v a, b;
    __device__ __forceinline__ void load(const float* q) {
        const unsigned lane = lane_of();
#pragma unroll
        for (unsigned g = 0; g < 8u; ++g) {
            const unsigned head = (g & 1u) << 2 | (g & 2u) | g >> 2;
#pragma unroll
            for (unsigned p = 0; p < 2u; ++p) {
                const F4 w = at((const F4*)(q + 256u * head + 128u * p), lane * 16u);
#pragma unroll
                for (unsigned c = 0; c < 4u; ++c) (g < 4u ? a : b)[8u * (g & 3u) + 4u * p + c] = w[c];
            }
        }
    }
};
// A lane's words of four keys, for one of two places in the registers: for each half of the
// columns the word before its own, which for every eighth lane is its block's scale, and its
// own four values.
template<unsigned PLACE> struct FourKeys {
    F16v w;
    __device__ __forceinline__ void load(const unsigned char* head, unsigned a, unsigned b, unsigned c, unsigned d) {
        const unsigned lane = lane_of(), mine = 36u * (lane >> 3) + 4u * (lane & 7u);
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            unsigned long long key = (unsigned long long)head + (unsigned long long)(j == 0u ? a : j == 1u ? b : j == 2u ? c : d) * (unsigned)kKeyBytes;
            asm volatile("" : "+s"(key));
            const __attribute__((address_space(1))) char* const from = (const __attribute__((address_space(1))) char*)key + mine;
#pragma unroll
            for (unsigned p = 0; p < 2u; ++p) {
                const U2 x = *(const __attribute__((address_space(1))) U2*)(from + (unsigned)kHalfBytes * p);
                w[4u * j + 2u * p] = __uint_as_float(x.x);
                w[4u * j + 2u * p + 1u] = __uint_as_float(x.y);
            }
        }
    }
    __device__ __forceinline__ float scores(const Queries& q) const {
        float x;
        if constexpr (PLACE == 0u)
            asm volatile(ZINC_ATTENTION_SCORES : [x] "=v"(x)
                         : "{v[160:175]}"(w), "{v[66:97]}"(q.a), "{v[98:129]}"(q.b), [w] "n"(160), [eights] "s"(0x88888888u), [id0] "s"(0x76543210u), [id1] "s"(0xfedcba98u),
                           [four0] "s"(0x32107654u), [four1] "s"(0xba98fedcu), [two0] "s"(0x54761032u), [two1] "s"(0xdcfe98bau), [one0] "s"(0x67452301u), [one1] "s"(0xefcdab89u)
                         : ZINC_ATTENTION_SCORES_USES);
        else
            asm volatile(ZINC_ATTENTION_SCORES : [x] "=v"(x)
                         : "{v[176:191]}"(w), "{v[66:97]}"(q.a), "{v[98:129]}"(q.b), [w] "n"(176), [eights] "s"(0x88888888u), [id0] "s"(0x76543210u), [id1] "s"(0xfedcba98u),
                           [four0] "s"(0x32107654u), [four1] "s"(0xba98fedcu), [two0] "s"(0x54761032u), [two1] "s"(0xdcfe98bau), [one0] "s"(0x67452301u), [one1] "s"(0xefcdab89u)
                         : ZINC_ATTENTION_SCORES_USES);
        return x;
    }
};

// ---- One of the four sums ------------------------------------------------------------------
// For every fourth split: the values of its keys times their weights, added in turn, then
// times the split's weight into the sum. A lane has four of the block's 128 columns.
// Registers, i = 2 (head) + (column / 2):
//   v0 to v63     4 i + 0, 1: the sums; + 2, 3: the split's
//   v64 to v95    two pairs of keys' values, 0, 1, 4 and 5 of eight, and the scale at 2
//   v96 to v159   a lane's words of 32 keys, those of this split and the next in turn
//   v160 to v167  the split's weight for each head
//   s32 to s63    two pairs of keys' weights for each head
//   s64 to s79    where the next eight keys' values are
//   s80, s81      the keys' weights of this split, s82, s83 the first split's places, s84 to
//                 s87 those of the two splits after the next
//   s88 to s92    the split, one to compute with, the last split, how many are left, and
//                 whether the splits' weights are known to be there
// One wave has the SIMD nearly to itself, so nothing hides a wait: results are used five
// instructions later or more, and a step has the next pair's conversion between its products.
#define ZINC_ATTENTION_CHAIN \
    ".macro ZC_RUN op, x, c, first, count\n" /* key x of the pair, columns 2 c and 2 c + 1 */ \
    ".set zH, \\first\n" \
    ".rept \\count\n" \
    "v_dual_\\op\\()_f32 v[8*zH+4*\\c+2], s[zE+8*\\x+zH], v[zV+8*\\x+4*\\c] :: v_dual_\\op\\()_f32 v[8*zH+4*\\c+3], s[zE+8*\\x+zH], v[zV+8*\\x+4*\\c+1]\n" \
    ".set zH, zH+1\n" \
    ".endr\n" \
    ".endm\n" \
    ".macro ZC_RAW\n" \
    "v_permlane16_b32 v[zU+2], v[zR], 0, %[eights]\n" \
    "v_permlane16_b32 v[zU+10], v[zR+2], 0, %[eights]\n" \
    "v_xor_b32_e32 v[zU+5], 0x80808080, v[zR+1]\n" \
    "v_xor_b32_e32 v[zU+13], 0x80808080, v[zR+3]\n" \
    ".endm\n" \
    ".macro ZC_FLOAT\n" \
    ".irp x, 0,8\n" \
    "v_cvt_f32_ubyte0_e32 v[zU+\\x], v[zU+\\x+5]\n" \
    "v_cvt_f32_ubyte1_e32 v[zU+\\x+1], v[zU+\\x+5]\n" \
    "v_cvt_f32_ubyte2_e32 v[zU+\\x+4], v[zU+\\x+5]\n" \
    "v_cvt_f32_ubyte3_e32 v[zU+\\x+5], v[zU+\\x+5]\n" \
    ".endr\n" \
    ".endm\n" \
    ".macro ZC_SIGN\n" \
    ".irp x, 0,4,8,12\n" \
    "v_dual_add_f32 v[zU+\\x], 0xc3000000, v[zU+\\x] :: v_dual_add_f32 v[zU+\\x+1], 0xc3000000, v[zU+\\x+1]\n" \
    ".endr\n" \
    ".endm\n" \
    ".macro ZC_SCALE\n" \
    ".irp x, 0,8\n" \
    "v_dual_mul_f32 v[zU+\\x], v[zU+\\x+2], v[zU+\\x] :: v_dual_mul_f32 v[zU+\\x+1], v[zU+\\x+2], v[zU+\\x+1]\n" \
    "v_dual_mul_f32 v[zU+\\x+4], v[zU+\\x+2], v[zU+\\x+4] :: v_dual_mul_f32 v[zU+\\x+5], v[zU+\\x+2], v[zU+\\x+5]\n" \
    ".endr\n" \
    ".endm\n" \
    ".macro ZC_WHERE\n" /* the split after next and the one after it, or the last one */ \
    "s_add_co_u32 s88, s88, 2\n" \
    "s_min_u32 s89, s88, s90\n" \
    "s_lshl_b32 s89, s89, 9\n" \
    "s_add_co_u32 s84, s82, s89\n" \
    "s_add_co_ci_u32 s85, s83, 0\n" \
    "s_add_co_u32 s89, s88, 1\n" \
    "s_min_u32 s89, s89, s90\n" \
    "s_lshl_b32 s89, s89, 9\n" \
    "s_add_co_u32 s86, s82, s89\n" \
    "s_add_co_ci_u32 s87, s83, 0\n" \
    "s_wait_alu depctr_sa_sdst(0)\n" \
    "s_prefetch_data s[84:85], 0, null, 0\n" \
    "s_prefetch_data s[86:87], 0, null, 0\n" \
    ".endm\n" \
    ".macro ZC_STEP t\n" /* pair t % 8 of split t / 8 of two */ \
    ".set zN, (\\t)&1\n" \
    ".set zE, 32+16*zN\n" \
    ".set zF, 48-16*zN\n" \
    ".set zV, 64+16*zN\n" \
    ".set zU, 80-16*zN\n" \
    ".set zR, 96+4*(((\\t)+1)&15)\n" \
    ".set zO, 96+4*(\\t)\n" \
    ".set zD, 64+4*((\\t)&3)\n" \
    "s_wait_kmcnt 0\n" \
    ".if ((\\t)&7) == 7\n" \
    "s_load_b512 s[zF:zF+15], s[80:81], 2048*(((\\t)>>3)+1)\n" \
    ".else\n" \
    "s_load_b512 s[zF:zF+15], s[80:81], 2048*((\\t)>>3)+64*(((\\t)&7)+1)\n" \
    ".endif\n" \
    "global_load_b64 v[zO:zO+1], %[mine], s[zD:zD+1]\n" \
    "global_load_b64 v[zO+2:zO+3], %[mine], s[zD+2:zD+3]\n" \
    ".if (\\t) == 3\n" \
    "s_load_b512 s[64:79], s[84:85], 64\n" \
    ".elseif (\\t) == 7\n" \
    "s_load_b512 s[64:79], s[86:87], 0\n" \
    ".elseif (\\t) == 11\n" \
    "s_load_b512 s[64:79], s[86:87], 64\n" \
    ".elseif (\\t) == 12\n" \
    "ZC_WHERE\n" \
    ".elseif (\\t) == 15\n" \
    "s_load_b512 s[64:79], s[84:85], 0\n" \
    ".elseif ((\\t)&7) == 0\n" \
    "s_prefetch_data s[80:81], 2048*(((\\t)>>3)+1), null, 3\n" \
    ".elseif ((\\t)&7) == 5\n" \
    ".if (\\t) == 5\n" /* the other waves are done with the splits' weights */ \
    "s_cmp_eq_u32 s92, 0\n" \
    "s_cbranch_scc0 3f\n" \
    "s_barrier_wait -1\n" \
    "s_mov_b32 s92, 1\n" \
    "3:\n" \
    ".endif\n" \
    "ds_load_b128 v[160:163], %[weight] offset:128*((\\t)>>3)\n" \
    "ds_load_b128 v[164:167], %[weight] offset:128*((\\t)>>3)+16\n" \
    ".endif\n" \
    ".if ((\\t)&7) == 0\n" \
    "ZC_RUN mul, 0, 0, 0, 8\n" \
    ".else\n" \
    "ZC_RUN fmac, 0, 0, 0, 8\n" \
    ".endif\n" \
    "s_wait_loadcnt 30\n" \
    "ZC_RAW\n" \
    ".if ((\\t)&7) == 0\n" \
    "ZC_RUN mul, 0, 1, 0, 8\n" \
    ".else\n" \
    "ZC_RUN fmac, 0, 1, 0, 8\n" \
    ".endif\n" \
    "ZC_FLOAT\n" \
    "ZC_RUN fmac, 1, 0, 0, 8\n" \
    "ZC_SIGN\n" \
    "ZC_RUN fmac, 1, 1, 0, 4\n" \
    "ZC_SCALE\n" \
    "ZC_RUN fmac, 1, 1, 4, 4\n" \
    ".endm\n" \
    ".macro ZC_ADD\n" \
    "s_wait_dscnt 0\n" \
    ".irp h, 0,1,2,3,4,5,6,7\n" \
    "v_dual_fmac_f32 v[8*\\h], v[160+\\h], v[8*\\h+2] :: v_dual_fmac_f32 v[8*\\h+1], v[160+\\h], v[8*\\h+3]\n" \
    "v_dual_fmac_f32 v[8*\\h+4], v[160+\\h], v[8*\\h+6] :: v_dual_fmac_f32 v[8*\\h+5], v[160+\\h], v[8*\\h+7]\n" \
    ".endr\n" \
    "s_sub_co_u32 s91, s91, 1\n" \
    "s_cmp_eq_u32 s91, 0\n" \
    ".endm\n" \
    "s_setreg_imm32_b32 hwreg(HW_REG_MODE, 24, 1), 1\n" /* or s_prefetch_data does nothing */ \
    "s_barrier_signal -1\n" /* nobody waits for this wave; its own wait is in step 5 */ \
    "s_mov_b32 s92, 0\n" \
    "s_load_b512 s[32:47], s[82:83], 0\n" \
    "s_load_b512 s[48:63], s[82:83], 64\n" \
    "s_load_b512 s[64:79], s[82:83], 512\n" \
    "s_prefetch_data s[80:81], 0, null, 3\n" \
    "s_mov_b32 s88, 0\n" \
    "ZC_WHERE\n" \
    ".irp h, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15\n" \
    "v_dual_mov_b32 v[4*\\h], 0 :: v_dual_mov_b32 v[4*\\h+1], 0\n" \
    ".endr\n" \
    "s_wait_kmcnt 0\n" \
    ".irp y, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23\n" \
    "global_load_b64 v[96+2*\\y:97+2*\\y], %[mine], s[32+2*\\y:33+2*\\y]\n" \
    ".endr\n" \
    "s_load_b512 s[48:63], s[82:83], 576\n" \
    "s_load_b512 s[64:79], s[84:85], 0\n" \
    "s_load_b512 s[32:47], s[80:81], 0\n" \
    "s_wait_kmcnt 0\n" \
    ".irp y, 0,1,2,3,4,5,6,7\n" \
    "global_load_b64 v[144+2*\\y:145+2*\\y], %[mine], s[48+2*\\y:49+2*\\y]\n" \
    ".endr\n" \
    ".set zU, 64\n" \
    ".set zR, 96\n" \
    "s_wait_loadcnt 30\n" \
    "ZC_RAW\n" \
    "ZC_FLOAT\n" \
    "ZC_SIGN\n" \
    "ZC_SCALE\n" \
    "1:\n" \
    ".irp t, 0,1,2,3,4,5,6,7\n" \
    "ZC_STEP \\t\n" \
    ".endr\n" \
    "ZC_ADD\n" \
    "s_cbranch_scc1 2f\n" \
    ".irp t, 8,9,10,11,12,13,14,15\n" \
    "ZC_STEP \\t\n" \
    ".endr\n" \
    "ZC_ADD\n" \
    "s_cbranch_scc1 2f\n" \
    "s_add_co_u32 s80, s80, 4096\n" \
    "s_add_co_ci_u32 s81, s81, 0\n" \
    "v_add_nc_u32_e32 %[weight], 0x100, %[weight]\n" \
    "s_branch 1b\n" \
    "2:\n" \
    "s_wait_loadcnt 0\n" \
    "s_wait_kmcnt 0\n" \
    ZINC_FORGET_SCALARS \
    ".purgem ZC_RUN\n" \
    ".purgem ZC_RAW\n" \
    ".purgem ZC_FLOAT\n" \
    ".purgem ZC_SIGN\n" \
    ".purgem ZC_SCALE\n" \
    ".purgem ZC_WHERE\n" \
    ".purgem ZC_STEP\n" \
    ".purgem ZC_ADD\n"
#define ZINC_ATTENTION_CHAIN_USES \
    "v64", "v65", "v66", "v67", "v68", "v69", "v70", "v71", "v72", "v73", "v74", "v75", "v76", "v77", "v78", "v79", "v80", "v81", "v82", "v83", "v84", "v85", \
    "v86", "v87", "v88", "v89", "v90", "v91", "v92", "v93", "v94", "v95", "v96", "v97", "v98", "v99", "v100", "v101", "v102", "v103", "v104", "v105", "v106", \
    "v107", "v108", "v109", "v110", "v111", "v112", "v113", "v114", "v115", "v116", "v117", "v118", "v119", "v120", "v121", "v122", "v123", "v124", "v125", \
    "v126", "v127", "v128", "v129", "v130", "v131", "v132", "v133", "v134", "v135", "v136", "v137", "v138", "v139", "v140", "v141", "v142", "v143", "v144", \
    "v145", "v146", "v147", "v148", "v149", "v150", "v151", "v152", "v153", "v154", "v155", "v156", "v157", "v158", "v159", "v160", "v161", "v162", "v163", \
    "v164", "v165", "v166", "v167", "s32", "s33", "s34", "s35", "s36", "s37", "s38", "s39", "s40", "s41", "s42", "s43", "s44", "s45", "s46", "s47", "s48", \
    "s49", "s50", "s51", "s52", "s53", "s54", "s55", "s56", "s57", "s58", "s59", "s60", "s61", "s62", "s63", "s64", "s65", "s66", "s67", "s68", "s69", "s70", \
    "s71", "s72", "s73", "s74", "s75", "s76", "s77", "s78", "s79", "s84", "s85", "s86", "s87", "s88", "s89", "s92", "scc", "memory"

// The sum over splits j, j + 4, ..: `count` of them, at least one. `mine` is where a lane's columns lie in a
// key's values, `weight` split j's weights in shared memory. In place of a __syncthreads()
// after which the others have written those.
__device__ __forceinline__ void add_up(const unsigned char* from, unsigned j, unsigned count, unsigned mine, const float* weight, F32v& a, F32v& b) {
    unsigned long long weights = (unsigned long long)(from + kWeights + 512u * j);
    unsigned local = (unsigned)(unsigned long long)weight, more = count;
    asm volatile(ZINC_ATTENTION_CHAIN
                 : "=&{v[0:31]}"(a), "=&{v[32:63]}"(b), "+{s[80:81]}"(weights), "+{s91}"(more), [weight] "+&v"(local)
                 : "{s[82:83]}"((unsigned long long)(from + kPlaces + 128u * j)), "{s90}"(count - 1u), [mine] "v"(mine), [eights] "s"(0x88888888u)
                 : ZINC_ATTENTION_CHAIN_USES);
}

// ---- A block ---------------------------------------------------------------------------------
typedef unsigned U8 __attribute__((ext_vector_type(8)));
typedef unsigned Words8 __attribute__((ext_vector_type(8), aligned(4)));
typedef unsigned long long Places4 __attribute__((ext_vector_type(4)));
typedef float F2 __attribute__((ext_vector_type(2)));

// Where a row's keys are in the cache: in its list, or one after the other.
struct Keys {
    const unsigned* list; // after the count; null for a row that reads all of them
    unsigned n;
    // Eight of them from the first on; past the last one, that one again.
    __device__ __forceinline__ U8 eight(unsigned first) const {
        U8 k;
        if (list && first + 8u <= n) return *constant<Words8>(list + first);
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) k[i] = min(first + i, n - 1u);
        if (list)
#pragma unroll
            for (unsigned i = 0; i < 8u; ++i) k[i] = *constant<unsigned>(list + k[i]);
        return k;
    }
};
// Each lane below 8 gets one of eight scalar values.
__device__ __forceinline__ unsigned spread(const U8& k) {
    unsigned v;
    asm volatile("v_writelane_b32 %0, %1, 0\nv_writelane_b32 %0, %2, 1\nv_writelane_b32 %0, %3, 2\nv_writelane_b32 %0, %4, 3\n"
                 "v_writelane_b32 %0, %5, 4\nv_writelane_b32 %0, %6, 5\nv_writelane_b32 %0, %7, 6\nv_writelane_b32 %0, %8, 7\n" ZINC_FORGET_SCALARS
                 : "=&v"(v) : "s"(k[0]), "s"(k[1]), "s"(k[2]), "s"(k[3]), "s"(k[4]), "s"(k[5]), "s"(k[6]), "s"(k[7]));
    return v;
}

// The first half: the weights of every 32nd split from `first` on, into memory. Returns the
// greatest score of each head, for lanes 0 to 7.
__device__ __forceinline__ float score(const Queries& query, const unsigned char* k, const unsigned char* v, const Keys& keys, unsigned splits, unsigned first,
                                       float scale, unsigned char* to) {
    const unsigned lane = threadIdx.x & 31u, key = lane >> 3; // of four
    float most = kNothing, x0 = kNothing, x1 = kNothing;
    if (first >= splits) return most;
    FourKeys<0> even;
    FourKeys<1> odd;
    unsigned at_key = 16u * first;
    U8 now = keys.eight(at_key);
    even.load(k, now[0], now[1], now[2], now[3]);
#pragma nounroll
    for (;;) { // eight keys, half a split
        const unsigned second = at_key & 8u, split = at_key >> 4;
        const unsigned after = second ? at_key + 16u * 32u - 8u : at_key + 8u;
        odd.load(k, now[4], now[5], now[6], now[7]);
        const unsigned place = spread(now);
        if (lane < 8u) at((unsigned long long*)(to + kPlaces), 128u * split + 8u * second + 8u * lane) = (unsigned long long)v + (unsigned long long)place * (unsigned)kKeyBytes;
        now = keys.eight(min(after, keys.n - 1u));
        float x2 = kNothing, x3 = kNothing;
        if (at_key < keys.n) x2 = even.scores(query) * scale;
        even.load(k, now[0], now[1], now[2], now[3]);
        if (at_key + 4u < keys.n) x3 = odd.scores(query) * scale;
        // As values: they must not become part of a sum below.
        asm volatile("" : "+v"(x2), "+v"(x3));
        if (at_key + key >= keys.n) x2 = kNothing;
        if (at_key + 4u + key >= keys.n) x3 = kNothing;
        if (second) {
            float m = fmaxf(fmaxf(x0, x1), fmaxf(x2, x3));
            m = fmaxf(m, over16(m));
            m = fmaxf(m, over8(m));
            const unsigned from = at_key - 8u + key;
            const float e0 = from < keys.n ? expf(x0 - m) : 0.0f, e1 = from + 4u < keys.n ? expf(x1 - m) : 0.0f;
            const float e2 = from + 8u < keys.n ? expf(x2 - m) : 0.0f, e3 = from + 12u < keys.n ? expf(x3 - m) : 0.0f;
            float sum = (e0 + e2) + (e1 + e3);
            sum += over16(sum);
            sum += over8(sum);
            const unsigned there = 512u * split + 4u * lane;
            float* const weights = (float*)(to + kWeights);
            at(weights, there) = e0;
            at(weights, there + 128u) = e1;
            at(weights, there + 256u) = e2;
            at(weights, there + 384u) = e3;
            if (lane < 8u) at((F2*)(to + kSums), 64u * split + 8u * lane) = F2{m, sum};
            most = fmaxf(most, m);
            if (split + 32u >= splits) return most;
        }
        x0 = x2;
        x1 = x3;
        at_key = after;
    }
}

// Both blocks of a pair have written what the other one reads, and each knows the greatest
// scores of all splits: in most[0].
__device__ __forceinline__ void meet(unsigned char* place, unsigned half, unsigned launch, unsigned* chain, float (*most)[kHeads], unsigned wave, unsigned lane) {
    asm volatile(ZINC_FORGET_SCALARS);
    __syncthreads();
    if (wave == 0u) {
        unsigned* const done = (unsigned*)(place + kDone);
        float m = kNothing;
        if (lane < 8u) {
#pragma unroll
            for (unsigned w = 0; w < (unsigned)kWaves; ++w) m = fmaxf(m, most[w][lane]);
            at((float*)(place + kMost), 128u * half + 4u * lane) = m;
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        if (lane == 0u) {
            __hip_atomic_store(done + 64u * half, launch, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            unsigned polls = 0u;
#pragma nounroll
            while (zinc_chain_load(done + 64u * (half ^ 1u)) != launch) {
                __builtin_amdgcn_s_sleep(1);
                if (++polls == (1u << 22)) {
                    atomicOr(chain + 2, 1u); // as in zinc_chain_wait
                    break;
                }
            }
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        asm volatile("s_dcache_inv\ns_wait_kmcnt 0" ::: "memory");
        if (lane < 8u) most[0][lane] = fmaxf(m, at((const float*)(zinc_after_wait(place) + kMost), 128u * (half ^ 1u) + 4u * lane));
    }
    __syncthreads();
}

__device__ __forceinline__ void rows(const float* q, const unsigned char* k, const unsigned char* v, const unsigned* list, const float* sinks, const float* gate,
                                     float* out, unsigned char* scratch, unsigned* chain, const Push& pc) {
    __shared__ __align__(16) float weight[kSplits][kHeads];    // a split's weight among all splits
    __shared__ __align__(16) float share[kHeads][kSplits];     // that times the sum of its keys' weights
    __shared__ __align__(16) float sums[kChains][kHeads][kOwn];
    __shared__ __align__(16) float last[3][kHeads][kOwn];      // the values of the splits past the last whole four
    __shared__ __align__(16) float open[kHeads][kOwn];         // the gates
    __shared__ __align__(16) float most[kWaves][kHeads], ends[kHeads][2];
    reserve<sizeof(weight) + sizeof(share) + sizeof(sums) + sizeof(last) + sizeof(open) + sizeof(most) + sizeof(ends)>();
    const unsigned wave = (unsigned)__builtin_amdgcn_readfirstlane((int)(threadIdx.x >> 5)), lane = threadIdx.x & 31u;
    const unsigned entry = blockIdx.x >> 2, kv = (blockIdx.x >> 1) & 1u, half = blockIdx.x & 1u;
    if (wave == 0u) prefetch_code<16>();
    const unsigned row = pc.t.row[entry];
    const size_t cache = (size_t)pc.t.slot[entry] * pc.kv_stride + (unsigned)kHeadBytes * kv;
    Keys keys;
    keys.list = pc.t.shift[entry] != 0u ? list + (size_t)row * pc.list_stride : nullptr;
    keys.n = pc.t.pos[entry] + 1u;
    if (keys.list) keys.n = *constant<unsigned>(keys.list++);
    const unsigned splits = (keys.n + (unsigned)kKeys - 1u) / (unsigned)kKeys, whole = splits & ~3u;
    if (splits < 4u || splits > (unsigned)kSplits) return; // no caller's: nothing here fits it
    unsigned char* place = scratch + (size_t)(blockIdx.x >> 1) * (unsigned)kScratch;
    {
        Queries query;
        query.load(q + (size_t)row * 4096u + 2048u * kv);
        const float scale = pc.attn_scale_bits ? __uint_as_float(pc.attn_scale_bits) : rsqrtf(256.0f);
        const float m = score(query, k + cache, v + cache, keys, splits, 2u * wave + half, scale, place);
        if (lane < 8u) most[wave][lane] = m;
    }
    meet(place, half, pc.launch, chain, most, wave, lane);
    place = zinc_after_wait(place);

    const unsigned mine = 36u * (lane >> 3) + 4u * (lane & 7u) + (unsigned)kHalfBytes * half;
    if (wave < (unsigned)kChains) {
        F32v a, b;
        add_up(place, wave, splits >> 2, mine, weight[wave], a, b);
#pragma unroll
        for (unsigned h = 0; h < 8u; ++h) {
            const F32v& s = h < 4u ? a : b;
            const unsigned i = 8u * (h & 3u);
            *(float4*)&sums[wave][h][4u * lane] = make_float4(s[i], s[i + 1u], s[i + 4u], s[i + 5u]);
        }
    } else {
        const unsigned task = wave - (unsigned)kChains; // of 12
        const float m = most[0][lane & 7u];
#pragma unroll
        for (unsigned i = 0; i < 3u; ++i) {
            const unsigned e = 384u * i + 32u * task + lane, split = e >> 3, head = e & 7u;
            if (e < 8u * ((splits + 3u) & ~3u)) {
                F2 of = {kNothing, 0.0f};
                if (split < splits) of = at((const F2*)(place + kSums), 8u * e);
                const float w = expf(of.x - m);
                weight[split][head] = w;
                share[head][split] = split < splits ? of.y * w : 0.0f;
            }
        }
        __syncthreads();
        if (task == 0u) {
            if (lane < 8u) { // the end of the combine for each head
                float sum = 0.0f;
#pragma nounroll
                for (unsigned s = 0; s < splits; s += 4u) {
                    const float4 l = *(const float4*)&share[lane][s];
                    sum += l.x;
                    sum += l.y;
                    sum += l.z;
                    sum += l.w;
                }
                float rescale = 1.0f, total = sum;
                const float sink = sinks[pc.sink_offset + 8u * kv + lane];
                if (sink == sink) {
                    const float sm = fmaxf(m, sink);
                    rescale = sum > 0.0f ? expf(m - sm) : 0.0f;
                    total = sum * rescale + expf(sink - sm);
                }
                ends[lane][0] = rescale;
                ends[lane][1] = total;
            }
        } else if (task < 4u) { // a split past the last whole four
            const unsigned split = whole + task - 1u;
            if (split < splits) {
                float p[8][4] = {};
                const unsigned end = min(16u * split + 16u, keys.n);
#pragma nounroll
                for (unsigned i = 16u * split; i < end; i += 4u) {
                    const Places4 at_ = *constant<Places4>(place + kPlaces + 8u * i);
                    const F16v e0 = *constant<F16v>(place + kWeights + 32u * i), e1 = *constant<F16v>(place + kWeights + 32u * i + 64u);
                    U2 raw[4];
#pragma unroll
                    for (unsigned j = 0; j < 4u; ++j) raw[j] = *(const __attribute__((address_space(1))) U2*)((const __attribute__((address_space(1))) char*)at_[j] + mine);
#pragma unroll
                    for (unsigned j = 0; j < 4u; ++j) {
                        const float d = __uint_as_float(__builtin_amdgcn_permlane16(0u, raw[j].x, 0u, 0x88888888u, false, false));
#pragma unroll
                        for (unsigned c = 0; c < 4u; ++c) {
                            const float x = d * (float)(signed char)(raw[j].y >> (8u * c));
#pragma unroll
                            for (unsigned h = 0; h < 8u; ++h) p[h][c] = __fmaf_rn(x, (j < 2u ? e0 : e1)[8u * (j & 1u) + h], p[h][c]);
                        }
                    }
                }
#pragma unroll
                for (unsigned h = 0; h < 8u; ++h) *(float4*)&last[task - 1u][h][4u * lane] = make_float4(p[h][0], p[h][1], p[h][2], p[h][3]);
            }
        } else { // the gates
            const unsigned head = task - 4u;
            const float4 g = *(const float4*)(gate + (size_t)row * 4096u + 2048u * kv + 256u * head + (unsigned)kOwn * half + 4u * lane);
            *(float4*)&open[head][4u * lane] = make_float4(1.0f / (1.0f + expf(-g.x)), 1.0f / (1.0f + expf(-g.y)), 1.0f / (1.0f + expf(-g.z)), 1.0f / (1.0f + expf(-g.w)));
        }
    }
    __syncthreads();
    // Two outputs a thread.
    const unsigned head = threadIdx.x >> 6, column = 2u * (threadIdx.x & 63u);
    float2 a[4], o = *(const float2*)&open[head][column];
#pragma unroll
    for (unsigned j = 0; j < 4u; ++j) a[j] = *(const float2*)&sums[j][head][column];
#pragma unroll
    for (unsigned d = 0; d < 3u; ++d)
        if (whole + d < splits) {
            const float w = weight[whole + d][head];
            const float2 p = *(const float2*)&last[d][head][column];
            a[0].x += w * p.x;
            a[0].y += w * p.y;
        }
    const float rescale = ends[head][0], total = ends[head][1];
    const float x = (a[0].x + a[2].x) + (a[1].x + a[3].x), y = (a[0].y + a[2].y) + (a[1].y + a[3].y);
    float2 r;
    r.x = total > 0.0f ? x * rescale / total : 0.0f;
    r.y = total > 0.0f ? y * rescale / total : 0.0f;
    r.x = r.x * o.x;
    r.y = r.y * o.y;
    *(float2*)(out + (size_t)row * 4096u + 2048u * kv + 256u * head + (unsigned)kOwn * half + column) = r;
}
}
}

// Words of: attention_split(_list)_q8kv or its _rows form, then attention_split_combine_gate, for
// the rows in pc.t. Arguments: q, k, v, list, sinks, gate, out, scratch, chain. Grid = 4 rows' blocks.
extern "C" __global__ __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(8))) void qwen4_attention_rows_q8(
    const float* q, const unsigned char* k, const unsigned char* v, const unsigned* list, const float* sinks, const float* gate, float* out, unsigned char* scratch,
    unsigned* chain, qwen4_rows::attention::Push pc) {
    qwen4_rows::attention::rows(q, k, v, list, sinks, gate, out, scratch, chain, pc);
}
#endif
