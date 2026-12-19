// Grouped-query causal sliding-window attention.

// Whole-sequence grouped-query causal sliding-window attention.
// probs layout: [heads, rows, band], entry j maps to key lo(row)+j.
extern "C" __global__ void llm_attention_forward(
    const float* q, const float* k, const float* v,
    float* output, float* probs,
    int rows, int heads, int kv_heads, int head_dim, int band
) {
    int task = blockIdx.x * blockDim.x + threadIdx.x;
    if (task >= rows * heads) return;
    int row = task / heads, head = task % heads;
    int group = heads / kv_heads, kv_head = head / group;
    int kv_dim = kv_heads * head_dim;
    int lo = row + 1 > band ? row + 1 - band : 0;
    int n = row - lo + 1;
    int prob_base = (head * rows + row) * band;
    float scale = rsqrtf((float)head_dim);
    float max_score = -3.402823466e+38F;
    for (int j = 0; j < n; ++j) {
        int key_row = lo + j;
        float score = 0.0f;
        for (int d = 0; d < head_dim; ++d)
            score += q[row * heads * head_dim + head * head_dim + d]
                   * k[key_row * kv_dim + kv_head * head_dim + d];
        score *= scale;
        probs[prob_base + j] = score;
        max_score = fmaxf(max_score, score);
    }
    float sum = 0.0f;
    for (int j = 0; j < n; ++j) {
        float e = expf(probs[prob_base + j] - max_score);
        probs[prob_base + j] = e;
        sum += e;
    }
    for (int j = 0; j < n; ++j) probs[prob_base + j] /= sum;
    for (int j = n; j < band; ++j) probs[prob_base + j] = 0.0f;
    for (int d = 0; d < head_dim; ++d) {
        float acc = 0.0f;
        for (int j = 0; j < n; ++j) {
            int key_row = lo + j;
            acc += probs[prob_base + j] * v[key_row * kv_dim + kv_head * head_dim + d];
        }
        output[row * heads * head_dim + head * head_dim + d] = acc;
    }
}

// Largest head dimension the backward pass holds per thread; the host
// refuses a model past it rather than overrun the array.
#define LLM_MAX_HEAD_DIM 256

// Attention backward. d_q is overwritten; d_k/d_v accumulate across query
// rows and grouped-query heads, so they must be zeroed once before dispatch.
// Each key's score gradient ds is computed once and applied across the head
// dimension, not recomputed for every output dimension.
extern "C" __global__ void llm_attention_backward(
    const float* grad_out, const float* q, const float* k, const float* v,
    const float* probs, float* grad_q, float* grad_k, float* grad_v,
    int rows, int heads, int kv_heads, int head_dim, int band
) {
    int task = blockIdx.x * blockDim.x + threadIdx.x;
    if (task >= rows * heads) return;
    int row = task / heads, head = task % heads;
    int group = heads / kv_heads, kv_head = head / group;
    int kv_dim = kv_heads * head_dim;
    int lo = row + 1 > band ? row + 1 - band : 0;
    int n = row - lo + 1;
    int prob_base = (head * rows + row) * band;
    int q_base = row * heads * head_dim + head * head_dim;
    float scale = rsqrtf((float)head_dim);
    float weighted_dp = 0.0f;
    for (int j = 0; j < n; ++j) {
        int key_row = lo + j;
        float dp = 0.0f;
        for (int d = 0; d < head_dim; ++d)
            dp += grad_out[q_base + d] * v[key_row * kv_dim + kv_head * head_dim + d];
        weighted_dp += probs[prob_base + j] * dp;
    }
    float dq[LLM_MAX_HEAD_DIM];
    for (int d = 0; d < head_dim; ++d) dq[d] = 0.0f;
    for (int j = 0; j < n; ++j) {
        int key_row = lo + j;
        int kv_base = key_row * kv_dim + kv_head * head_dim;
        float dp = 0.0f;
        for (int x = 0; x < head_dim; ++x) dp += grad_out[q_base + x] * v[kv_base + x];
        float p = probs[prob_base + j];
        float ds = p * (dp - weighted_dp);
        for (int d = 0; d < head_dim; ++d) {
            atomicAdd(&grad_k[kv_base + d], ds * q[q_base + d] * scale);
            atomicAdd(&grad_v[kv_base + d], p * grad_out[q_base + d]);
            dq[d] += ds * k[kv_base + d] * scale;
        }
    }
    for (int d = 0; d < head_dim; ++d) grad_q[q_base + d] = dq[d];
}
