// Shared pieces of the tiled FP32 matrix multiply.
//
// C[M, N] (+)= sum_k A(m, k) * B(k, n), with A and B addressed through
// strides so one kernel serves the forward pass and both gradients of a
// dense layer without transposing anything:
//   A(m, k) = A[m * sam + k * sak]      B(k, n) = B[k * sbk + n * sbn]
// C is row-major [M, N]. A block computes an LLM_BM x LLM_BN tile of C with
// LLM_THREADS threads, each owning an LLM_TM x LLM_TN patch in registers.
// The entry file defines LLM_BM, LLM_BN, LLM_BK, LLM_TM and LLM_TN.

#define LLM_THREADS ((LLM_BM / LLM_TM) * (LLM_BN / LLM_TN))

// Where tile element i of A lands in shared memory and which global element
// it is. The faster-moving index follows whichever of A's strides is 1, so
// neighbouring threads read neighbouring addresses.
__device__ __forceinline__ void llm_a_index(int i, int sak, int* mm, int* kk) {
    if (sak == 1) { *mm = i / LLM_BK; *kk = i % LLM_BK; }
    else          { *kk = i / LLM_BM; *mm = i % LLM_BM; }
}
__device__ __forceinline__ void llm_b_index(int i, int sbn, int* kk, int* nn) {
    if (sbn == 1) { *kk = i / LLM_BN; *nn = i % LLM_BN; }
    else          { *nn = i / LLM_BK; *kk = i % LLM_BK; }
}

// One BK-deep step of the register-tiled product.
__device__ __forceinline__ void llm_tile_product(
    const float (*as)[LLM_BM], const float (*bs)[LLM_BN],
    int tr, int tc, float acc[LLM_TM][LLM_TN]
) {
    #pragma unroll
    for (int kk = 0; kk < LLM_BK; ++kk) {
        float a[LLM_TM], b[LLM_TN];
        #pragma unroll
        for (int i = 0; i < LLM_TM; ++i) a[i] = as[kk][tr * LLM_TM + i];
        #pragma unroll
        for (int j = 0; j < LLM_TN; ++j) b[j] = bs[kk][tc * LLM_TN + j];
        #pragma unroll
        for (int i = 0; i < LLM_TM; ++i)
            #pragma unroll
            for (int j = 0; j < LLM_TN; ++j) acc[i][j] += a[i] * b[j];
    }
}

__device__ __forceinline__ void llm_store_tile(
    float* c, int m0, int n0, int tr, int tc, int M, int N, int accumulate,
    float acc[LLM_TM][LLM_TN]
) {
    #pragma unroll
    for (int i = 0; i < LLM_TM; ++i) {
        int m = m0 + tr * LLM_TM + i;
        if (m >= M) continue;
        #pragma unroll
        for (int j = 0; j < LLM_TN; ++j) {
            int n = n0 + tc * LLM_TN + j;
            if (n >= N) continue;
            long at = (long)m * N + n;
            c[at] = accumulate ? c[at] + acc[i][j] : acc[i][j];
        }
    }
}
