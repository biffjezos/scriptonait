// Grouped-query causal sliding-window attention.

// One warp per (query row, head): the lanes split the head dimension, so every
// key's row is read as one contiguous run, and a dot product is finished with
// a shuffle. No shared memory and no block barrier; only `__syncwarp`.
#define LLM_WARP 32
#define LLM_MAX_LANE_ELEMS 8  // LLM_MAX_HEAD_DIM / LLM_WARP

__device__ __forceinline__ float llm_warp_sum(float value) {
    for (int offset = LLM_WARP / 2; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    return value;
}

// Whole-sequence grouped-query causal sliding-window attention.
// probs layout: [heads, rows, band], entry j maps to key lo(row)+j.
// Launched with `rows * heads` warps (rows * heads * 32 threads).
extern "C" __global__ void llm_attention_forward(
    const float* q, const float* k, const float* v,
    float* output, float* probs,
    int rows, int heads, int kv_heads, int head_dim, int band
) {
    int task = (blockIdx.x * blockDim.x + threadIdx.x) / LLM_WARP;
    int lane = threadIdx.x % LLM_WARP;
    if (task >= rows * heads) return;
    int row = task / heads, head = task % heads;
    int group = heads / kv_heads, kv_head = head / group;
    int kv_dim = kv_heads * head_dim;
    int lo = row + 1 > band ? row + 1 - band : 0;
    int n = row - lo + 1;
    int prob_base = (head * rows + row) * band;
    int q_base = row * heads * head_dim + head * head_dim;
    float scale = rsqrtf((float)head_dim);
    float qv[LLM_MAX_LANE_ELEMS];
    for (int i = 0; i < LLM_MAX_LANE_ELEMS; ++i) {
        int d = lane + i * LLM_WARP;
        qv[i] = d < head_dim ? q[q_base + d] : 0.0f;
    }
    float max_score = -3.402823466e+38F;
    for (int j = 0; j < n; ++j) {
        int kv_base = (lo + j) * kv_dim + kv_head * head_dim;
        float partial = 0.0f;
        for (int i = 0; i < LLM_MAX_LANE_ELEMS; ++i) {
            int d = lane + i * LLM_WARP;
            if (d < head_dim) partial += qv[i] * k[kv_base + d];
        }
        float score = llm_warp_sum(partial) * scale;
        if (lane == 0) probs[prob_base + j] = score;
        max_score = fmaxf(max_score, score);
    }
    __syncwarp();
    float sum = 0.0f;
    for (int j = lane; j < n; j += LLM_WARP) {
        float e = expf(probs[prob_base + j] - max_score);
        probs[prob_base + j] = e;
        sum += e;
    }
    sum = llm_warp_sum(sum);
    for (int j = lane; j < band; j += LLM_WARP)
        probs[prob_base + j] = j < n ? probs[prob_base + j] / sum : 0.0f;
    __syncwarp();
    float acc[LLM_MAX_LANE_ELEMS];
    for (int i = 0; i < LLM_MAX_LANE_ELEMS; ++i) acc[i] = 0.0f;
    for (int j = 0; j < n; ++j) {
        int kv_base = (lo + j) * kv_dim + kv_head * head_dim;
        float p = probs[prob_base + j];
        for (int i = 0; i < LLM_MAX_LANE_ELEMS; ++i) {
            int d = lane + i * LLM_WARP;
            if (d < head_dim) acc[i] += p * v[kv_base + d];
        }
    }
    for (int i = 0; i < LLM_MAX_LANE_ELEMS; ++i) {
        int d = lane + i * LLM_WARP;
        if (d < head_dim) output[q_base + d] = acc[i];
    }
}

// Largest head dimension the attention kernels hold per lane; the host
// refuses a model past it rather than overrun the arrays.
#define LLM_MAX_HEAD_DIM 256

// Attention backward in two passes, neither of which needs an atomic.
//
// Rows pass, one warp per (query row, head): d_q, and delta = sum_j p_j dp_j
// for the row, where dp_j = grad_out . v_j. The probabilities of a row sum
// to one, so delta is the one number the softmax backward needs from the
// whole row.
//
// Keys pass, one warp per (key, kv head): the warp owns that key's d_k and
// d_v and walks every query row and grouped head that attends to it, so each
// of them is a sum in registers written once. dp is recomputed from the key's
// value row, which the warp holds, so no per-key buffer is stored between
// the passes. Keys near the start have the most rows; they get the lowest
// task numbers so the longest warps start first.
extern "C" __global__ void llm_attention_backward_rows(
    const float* grad_out, const float* q, const float* k, const float* v,
    const float* probs, float* grad_q, float* delta,
    int rows, int heads, int kv_heads, int head_dim, int band
) {
    int task = (blockIdx.x * blockDim.x + threadIdx.x) / LLM_WARP;
    int lane = threadIdx.x % LLM_WARP;
    if (task >= rows * heads) return;
    int row = task / heads, head = task % heads;
    int group = heads / kv_heads, kv_head = head / group;
    int kv_dim = kv_heads * head_dim;
    int lo = row + 1 > band ? row + 1 - band : 0;
    int n = row - lo + 1;
    int prob_base = (head * rows + row) * band;
    int q_base = row * heads * head_dim + head * head_dim;
    float scale = rsqrtf((float)head_dim);
    float go[LLM_MAX_LANE_ELEMS], dq[LLM_MAX_LANE_ELEMS];
    for (int i = 0; i < LLM_MAX_LANE_ELEMS; ++i) {
        int d = lane + i * LLM_WARP;
        go[i] = d < head_dim ? grad_out[q_base + d] : 0.0f;
        dq[i] = 0.0f;
    }
    float weighted_dp = 0.0f;
    for (int j = 0; j < n; ++j) {
        int kv_base = (lo + j) * kv_dim + kv_head * head_dim;
        float partial = 0.0f;
        for (int i = 0; i < LLM_MAX_LANE_ELEMS; ++i) {
            int d = lane + i * LLM_WARP;
            if (d < head_dim) partial += go[i] * v[kv_base + d];
        }
        weighted_dp += probs[prob_base + j] * llm_warp_sum(partial);
    }
    for (int j = 0; j < n; ++j) {
        int kv_base = (lo + j) * kv_dim + kv_head * head_dim;
        float partial = 0.0f;
        for (int i = 0; i < LLM_MAX_LANE_ELEMS; ++i) {
            int d = lane + i * LLM_WARP;
            if (d < head_dim) partial += go[i] * v[kv_base + d];
        }
        float ds = probs[prob_base + j] * (llm_warp_sum(partial) - weighted_dp);
        for (int i = 0; i < LLM_MAX_LANE_ELEMS; ++i) {
            int d = lane + i * LLM_WARP;
            if (d < head_dim) dq[i] += ds * k[kv_base + d] * scale;
        }
    }
    for (int i = 0; i < LLM_MAX_LANE_ELEMS; ++i) {
        int d = lane + i * LLM_WARP;
        if (d < head_dim) grad_q[q_base + d] = dq[i];
    }
    if (lane == 0) delta[head * rows + row] = weighted_dp;
}

// d_k and d_v are overwritten: every key is attended to by at least its own
// row, so every key is written.
extern "C" __global__ void llm_attention_backward_keys(
    const float* grad_out, const float* q, const float* v,
    const float* probs, const float* delta, float* grad_k, float* grad_v,
    int rows, int heads, int kv_heads, int head_dim, int band
) {
    int task = (blockIdx.x * blockDim.x + threadIdx.x) / LLM_WARP;
    int lane = threadIdx.x % LLM_WARP;
    if (task >= rows * kv_heads) return;
    int key = task / kv_heads, kv_head = task % kv_heads;
    int group = heads / kv_heads;
    int kv_dim = kv_heads * head_dim;
    int kv_base = key * kv_dim + kv_head * head_dim;
    int last = key + band - 1 < rows - 1 ? key + band - 1 : rows - 1;
    float scale = rsqrtf((float)head_dim);
    float vv[LLM_MAX_LANE_ELEMS], dk[LLM_MAX_LANE_ELEMS], dv[LLM_MAX_LANE_ELEMS];
    for (int i = 0; i < LLM_MAX_LANE_ELEMS; ++i) {
        int d = lane + i * LLM_WARP;
        vv[i] = d < head_dim ? v[kv_base + d] : 0.0f;
        dk[i] = 0.0f;
        dv[i] = 0.0f;
    }
    for (int g = 0; g < group; ++g) {
        int head = kv_head * group + g;
        for (int row = key; row <= last; ++row) {
            int lo = row + 1 > band ? row + 1 - band : 0;
            float p = probs[(head * rows + row) * band + (key - lo)];
            int q_base = row * heads * head_dim + head * head_dim;
            float partial = 0.0f;
            for (int i = 0; i < LLM_MAX_LANE_ELEMS; ++i) {
                int d = lane + i * LLM_WARP;
                if (d < head_dim) partial += grad_out[q_base + d] * vv[i];
            }
            float ds = p * (llm_warp_sum(partial) - delta[head * rows + row]) * scale;
            for (int i = 0; i < LLM_MAX_LANE_ELEMS; ++i) {
                int d = lane + i * LLM_WARP;
                if (d < head_dim) {
                    dv[i] += p * grad_out[q_base + d];
                    dk[i] += ds * q[q_base + d];
                }
            }
        }
    }
    for (int i = 0; i < LLM_MAX_LANE_ELEMS; ++i) {
        int d = lane + i * LLM_WARP;
        if (d < head_dim) {
            grad_k[kv_base + d] = dk[i];
            grad_v[kv_base + d] = dv[i];
        }
    }
}
