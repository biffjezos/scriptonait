// Tiled FP32 matrix multiply that copies the next tile from global to shared
// memory asynchronously (cp.async, sm_80 and newer) while the current one is
// multiplied. Same arithmetic, in the same order, as matmul_tiled.cuh.
#include "matmul_common.cuh"

__device__ __forceinline__ void llm_cp_async4(float* shared, const float* global) {
    unsigned address = (unsigned)__cvta_generic_to_shared(shared);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(address), "l"(global));
}
__device__ __forceinline__ void llm_cp_async_commit() { asm volatile("cp.async.commit_group;\n" :: : "memory"); }
__device__ __forceinline__ void llm_cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" :: : "memory"); }
__device__ __forceinline__ void llm_cp_async_wait_one() { asm volatile("cp.async.wait_group 1;\n" :: : "memory"); }

__device__ __forceinline__ void llm_load_stage(
    const float* a, int sam, int sak, const float* b, int sbk, int sbn,
    int M, int N, int K, int m0, int n0, int k0, int tid,
    float (*as)[LLM_BM], float (*bs)[LLM_BN]
) {
    for (int i = tid; i < LLM_BM * LLM_BK; i += LLM_THREADS) {
        int mm, kk;
        llm_a_index(i, sak, &mm, &kk);
        int m = m0 + mm, k = k0 + kk;
        if (m < M && k < K) llm_cp_async4(&as[kk][mm], &a[(long)m * sam + (long)k * sak]);
        else as[kk][mm] = 0.0f;
    }
    for (int i = tid; i < LLM_BK * LLM_BN; i += LLM_THREADS) {
        int kk, nn;
        llm_b_index(i, sbn, &kk, &nn);
        int k = k0 + kk, n = n0 + nn;
        if (k < K && n < N) llm_cp_async4(&bs[kk][nn], &b[(long)k * sbk + (long)n * sbn]);
        else bs[kk][nn] = 0.0f;
    }
    llm_cp_async_commit();
}

extern "C" __global__ void __launch_bounds__(LLM_THREADS) llm_gemm(
    const float* a, int sam, int sak,
    const float* b, int sbk, int sbn,
    float* c, int M, int N, int K, int accumulate
) {
    __shared__ float as[2][LLM_BK][LLM_BM];
    __shared__ float bs[2][LLM_BK][LLM_BN];
    int tid = threadIdx.x;
    int tr = tid / (LLM_BN / LLM_TN), tc = tid % (LLM_BN / LLM_TN);
    int m0 = blockIdx.y * LLM_BM, n0 = blockIdx.x * LLM_BN;
    float acc[LLM_TM][LLM_TN] = {};

    int stage = 0;
    if (K > 0) llm_load_stage(a, sam, sak, b, sbk, sbn, M, N, K, m0, n0, 0, tid, as[0], bs[0]);
    for (int k0 = 0; k0 < K; k0 += LLM_BK) {
        if (k0 + LLM_BK < K) {
            llm_load_stage(a, sam, sak, b, sbk, sbn, M, N, K, m0, n0, k0 + LLM_BK, tid, as[stage ^ 1], bs[stage ^ 1]);
            llm_cp_async_wait_one();
        } else {
            llm_cp_async_wait_all();
        }
        __syncthreads();
        llm_tile_product(as[stage], bs[stage], tr, tc, acc);
        __syncthreads();
        stage ^= 1;
    }
    llm_store_tile(c, m0, n0, tr, tc, M, N, accumulate, acc);
}
