// Tiled FP32 matrix multiply with plain shared-memory loads. For every class.
#include "matmul_common.cuh"

extern "C" __global__ void __launch_bounds__(LLM_THREADS) llm_gemm(
    const float* a, int sam, int sak,
    const float* b, int sbk, int sbn,
    float* c, int M, int N, int K, int accumulate
) {
    __shared__ float as[LLM_BK][LLM_BM];
    __shared__ float bs[LLM_BK][LLM_BN];
    int tid = threadIdx.x;
    int tr = tid / (LLM_BN / LLM_TN), tc = tid % (LLM_BN / LLM_TN);
    int m0 = blockIdx.y * LLM_BM, n0 = blockIdx.x * LLM_BN;
    float acc[LLM_TM][LLM_TN] = {};

    for (int k0 = 0; k0 < K; k0 += LLM_BK) {
        for (int i = tid; i < LLM_BM * LLM_BK; i += LLM_THREADS) {
            int mm, kk;
            llm_a_index(i, sak, &mm, &kk);
            int m = m0 + mm, k = k0 + kk;
            as[kk][mm] = (m < M && k < K) ? a[(long)m * sam + (long)k * sak] : 0.0f;
        }
        for (int i = tid; i < LLM_BK * LLM_BN; i += LLM_THREADS) {
            int kk, nn;
            llm_b_index(i, sbn, &kk, &nn);
            int k = k0 + kk, n = n0 + nn;
            bs[kk][nn] = (k < K && n < N) ? b[(long)k * sbk + (long)n * sbn] : 0.0f;
        }
        __syncthreads();
        llm_tile_product(as, bs, tr, tc, acc);
        __syncthreads();
    }
    llm_store_tile(c, m0, n0, tr, tc, M, N, accumulate, acc);
}
