// Survey for rocm_shim.c's tuned hipBLASLt table (src/rocm/rocm_lt_table.h).
// For Qwen4's prefill F16 GEMMs (y[N,M] = x[N,K] . w[M,K]^T, F32 out, beta 0),
// times every algorithm of the pool rocm_shim.c builds (the union of the
// heuristic's top POOLK, no workspace, at N in POOL_NS) at a grid of N, with
// weights rotated through >= 512 MiB of copies so each call reads them from
// memory as a prefill does. Each (algorithm, N) is checked against
// hipblasGemmEx's output and for bit-identical repeats. Needs a dedicated GPU.
//   hipcc -O2 -std=c++17 --offload-arch=gfx1201 tools/rocm_lt_gemm_survey.cpp
//     -lhipblas -lhipblaslt -o /tmp/rocm-lt-gemm-survey   (one command)
//   /tmp/rocm-lt-gemm-survey 8192,2048 4096,2048 2048,512 2048,4096 512,2048 32,2048 2048,2048 > survey.txt
//   python3 tools/rocm_lt_gemm_table.py survey.txt > src/rocm/rocm_lt_table.h
// Env: POOLK (64), REPS (5), NGRID ("16:512:16,576:4096:64"). Output lines:
//   LIB  hipblaslt_version V rev R arch A
//   POOL M K index index-read-from-algo.data ws=bytes kernel
//   DEF  M K N t_us                                (hipblasGemmEx)
//   ALG  M K N index t_us relerr det(1/0) status
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#define CK(x) do { auto e_ = (x); if (e_ != 0) { fprintf(stderr, "%s:%d %s -> %d\n", __FILE__, __LINE__, #x, (int)e_); exit(1); } } while (0)
static unsigned rng = 12345;
static float frand() { rng = rng * 1664525u + 1013904223u; return (rng >> 8) * (1.0f / 16777216.0f); }
static const int POOL_NS[] = {16, 32, 64, 128, 256, 512, 1024, 2048, 4096};

int main(int argc, char** argv) {
    const int poolk = getenv("POOLK") ? atoi(getenv("POOLK")) : 64;
    const int reps = getenv("REPS") ? atoi(getenv("REPS")) : 5;
    std::vector<int> grid;
    {
        std::string g = getenv("NGRID") ? getenv("NGRID") : "16:512:16,576:4096:64";
        size_t p = 0;
        while (p < g.size()) {
            size_t q = g.find(',', p); if (q == std::string::npos) q = g.size();
            int a, b, s; if (sscanf(g.substr(p, q - p).c_str(), "%d:%d:%d", &a, &b, &s) == 3) for (int n = a; n <= b; n += s) grid.push_back(n);
            p = q + 1;
        }
    }
    const int nmax = 4096;
    hipblasHandle_t hb; CK(hipblasCreate(&hb));
    hipblasLtHandle_t lt; CK(hipblasLtCreate(&lt));
    int ver = 0; CK(hipblasLtGetVersion(lt, &ver));
    char rev[128] = {0}; hipblasLtGetGitRevision(lt, rev);
    hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, 0));
    printf("LIB hipblaslt_version %d rev %s arch %s\n", ver, rev, prop.gcnArchName);
    hipStream_t st; CK(hipStreamCreate(&st)); CK(hipblasSetStream(hb, st));
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    const float alpha = 1.f, beta = 0.f;
    for (int ai = 1; ai < argc; ++ai) {
        int M, K; if (sscanf(argv[ai], "%d,%d", &M, &K) != 2) return 2;
        std::vector<_Float16> hw((size_t)M * K), hx((size_t)nmax * K);
        for (auto& v : hw) v = (_Float16)((frand() - 0.5f) * 0.1f);
        for (auto& v : hx) v = (_Float16)((frand() - 0.5f) * 4.0f);
        const size_t wbytes = hw.size() * 2;
        const int nw = (int)std::max<size_t>(2, (512u << 20) / wbytes + 1);
        std::vector<void*> wc(nw);
        for (auto& p : wc) { CK(hipMalloc(&p, wbytes)); CK(hipMemcpy(p, hw.data(), wbytes, hipMemcpyHostToDevice)); }
        int wi = 0; auto nextw = [&]() { wi = (wi + 1) % nw; return wc[wi]; };
        void* x; float *yr, *ya, *yb;
        CK(hipMalloc(&x, hx.size() * 2)); CK(hipMemcpy(x, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
        CK(hipMalloc(&yr, (size_t)M * nmax * 4)); CK(hipMalloc(&ya, (size_t)M * nmax * 4)); CK(hipMalloc(&yb, (size_t)M * nmax * 4));
        std::vector<float> hr((size_t)M * nmax), ha((size_t)M * nmax), hbv((size_t)M * nmax);
        hipblasLtMatmulDesc_t op; CK(hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIP_R_32F));
        hipblasOperation_t ta = HIPBLAS_OP_T, tb = HIPBLAS_OP_N;
        CK(hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
        CK(hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
        hipblasLtMatmulPreference_t pref; CK(hipblasLtMatmulPreferenceCreate(&pref));
        uint64_t wsl = 0; CK(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsl, sizeof(wsl)));
        hipblasLtMatrixLayout_t la; CK(hipblasLtMatrixLayoutCreate(&la, HIP_R_16F, K, M, K));
        // The pool, in first-seen order over POOL_NS.
        std::vector<hipblasLtMatmulAlgo_t> pool; std::vector<int> pidx;
        for (int pn : POOL_NS) {
            hipblasLtMatrixLayout_t lb, lc;
            CK(hipblasLtMatrixLayoutCreate(&lb, HIP_R_16F, K, pn, K)); CK(hipblasLtMatrixLayoutCreate(&lc, HIP_R_32F, M, pn, M));
            std::vector<hipblasLtMatmulHeuristicResult_t> h(poolk); int nh = 0;
            hipblasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, lc, pref, poolk, h.data(), &nh);
            for (int r = 0; r < nh; ++r) {
                if (h[r].state != HIPBLAS_STATUS_SUCCESS) continue;
                int idx = hipblaslt_ext::getIndexFromAlgo(h[r].algo);
                int pidx0; memcpy(&pidx0, h[r].algo.data, 4);
                if (std::find(pidx.begin(), pidx.end(), idx) != pidx.end()) continue;
                pool.push_back(h[r].algo); pidx.push_back(idx);
                std::string name = hipblaslt_ext::getKernelNameFromAlgo(lt, h[r].algo);
                printf("POOL %d %d %d %d ws=%zu %s\n", M, K, idx, pidx0, h[r].workspaceSize, name.c_str());
            }
            hipblasLtMatrixLayoutDestroy(lb); hipblasLtMatrixLayoutDestroy(lc);
        }
        fflush(stdout);
        for (int N : grid) {
            const size_t bytes = (size_t)M * N * 4;
            auto gemmex = [&](void* w, float* y) {
                CK(hipblasGemmEx(hb, HIPBLAS_OP_T, HIPBLAS_OP_N, M, N, K, &alpha, w, HIP_R_16F, K, x, HIP_R_16F, K,
                                 &beta, y, HIP_R_32F, M, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
            };
            auto time_it = [&](auto&& fn) {
                for (int i = 0; i < 2; ++i) fn();
                std::vector<float> t;
                for (int r = 0; r < 3; ++r) {
                    CK(hipEventRecord(e0, st));
                    for (int i = 0; i < reps; ++i) fn();
                    CK(hipEventRecord(e1, st)); CK(hipEventSynchronize(e1));
                    float ms; CK(hipEventElapsedTime(&ms, e0, e1)); t.push_back(ms * 1000.f / reps);
                }
                std::sort(t.begin(), t.end()); return t[1];
            };
            gemmex(wc[0], yr); CK(hipStreamSynchronize(st));
            CK(hipMemcpy(hr.data(), yr, bytes, hipMemcpyDeviceToHost));
            double rmax = 0; for (size_t i = 0; i < (size_t)M * N; ++i) rmax = std::max(rmax, (double)fabsf(hr[i]));
            printf("DEF %d %d %d %.2f\n", M, K, N, time_it([&] { gemmex(nextw(), yr); }));
            hipblasLtMatrixLayout_t lb, lc;
            CK(hipblasLtMatrixLayoutCreate(&lb, HIP_R_16F, K, N, K)); CK(hipblasLtMatrixLayoutCreate(&lc, HIP_R_32F, M, N, M));
            for (size_t a = 0; a < pool.size(); ++a) {
                auto run = [&](void* w, float* y) {
                    return hipblasLtMatmul(lt, op, &alpha, w, la, x, lb, &beta, y, lc, y, lc, &pool[a], nullptr, 0, st);
                };
                CK(hipMemsetAsync(ya, 0xff, bytes, st)); CK(hipMemsetAsync(yb, 0x7f, bytes, st));
                hipblasStatus_t s1 = run(wc[0], ya);
                hipblasStatus_t s2 = run(wc[1], yb);
                if (hipStreamSynchronize(st) != hipSuccess) { fprintf(stderr, "stream error after algo %d N %d\n", pidx[a], N); exit(3); }
                if (s1 != HIPBLAS_STATUS_SUCCESS || s2 != HIPBLAS_STATUS_SUCCESS) { printf("ALG %d %d %d %d - - - %d\n", M, K, N, pidx[a], (int)s1); continue; }
                CK(hipMemcpy(ha.data(), ya, bytes, hipMemcpyDeviceToHost));
                CK(hipMemcpy(hbv.data(), yb, bytes, hipMemcpyDeviceToHost));
                double err = 0; bool fin = true;
                for (size_t i = 0; i < (size_t)M * N; ++i) {
                    if (!std::isfinite(ha[i])) { fin = false; break; }
                    err = std::max(err, (double)fabsf(ha[i] - hr[i]));
                }
                const double rel = fin ? err / (rmax > 0 ? rmax : 1) : 1e30;
                const int det = memcmp(ha.data(), hbv.data(), bytes) == 0;
                const float t = time_it([&] { run(nextw(), ya); });
                printf("ALG %d %d %d %d %.2f %.3g %d 0\n", M, K, N, pidx[a], t, rel, det);
            }
            hipblasLtMatrixLayoutDestroy(lb); hipblasLtMatrixLayoutDestroy(lc);
            fflush(stdout);
        }
        hipblasLtMatrixLayoutDestroy(la); hipblasLtMatmulPreferenceDestroy(pref); hipblasLtMatmulDescDestroy(op);
        for (auto p : wc) hipFree(p);
        hipFree(x); hipFree(yr); hipFree(ya); hipFree(yb);
    }
    return 0;
}
