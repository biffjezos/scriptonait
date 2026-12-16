// LLM-specific CUDA training primitives. Audio kernels stay in the
// audio model plugin; only device management is intended to be shared.

extern "C" __global__ void llm_zero(float* values, int count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) values[index] = 0.0f;
}

extern "C" __global__ void llm_add_inplace(
    float* destination,
    const float* source,
    int count
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) destination[index] += source[index];
}

extern "C" __global__ void llm_copy(
    const float* source,
    float* destination,
    int count
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) destination[index] = source[index];
}

// Decoupled weight decay AdamW update. Bias correction factors are passed
// precomputed by the host; all tensor arithmetic remains on the GPU.
extern "C" __global__ void llm_adamw(
    float* weights,
    const float* gradients,
    float* first_moment,
    float* second_moment,
    int count,
    float gradient_scale,
    float learning_rate,
    float beta1,
    float beta2,
    float epsilon,
    float weight_decay,
    float bias_correction1,
    float bias_correction2
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;

    float gradient = gradients[index] * gradient_scale;
    float m = beta1 * first_moment[index] + (1.0f - beta1) * gradient;
    float v = beta2 * second_moment[index] + (1.0f - beta2) * gradient * gradient;
    first_moment[index] = m;
    second_moment[index] = v;

    float m_hat = m / bias_correction1;
    float v_hat = v / bias_correction2;
    float update = m_hat / (sqrtf(v_hat) + epsilon);
    weights[index] -= learning_rate * (update + weight_decay * weights[index]);
}


// Row-major dense projection: input [rows, input_size], weights
// [output_size, input_size], output [rows, output_size].
extern "C" __global__ void llm_linear_forward(
    const float* input,
    const float* weights,
    float* output,
    int rows,
    int input_size,
    int output_size
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int count = rows * output_size;
    if (index >= count) return;
    int row = index / output_size;
    int out = index % output_size;
    float sum = 0.0f;
    for (int in = 0; in < input_size; ++in) {
        sum += input[row * input_size + in] * weights[out * input_size + in];
    }
    output[index] = sum;
}

// dW[out, in] = sum_row dY[row, out] * X[row, in].
extern "C" __global__ void llm_linear_backward_weights(
    const float* grad_output,
    const float* input,
    float* grad_weights,
    int rows,
    int input_size,
    int output_size
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int count = output_size * input_size;
    if (index >= count) return;
    int out = index / input_size;
    int in = index % input_size;
    float sum = 0.0f;
    for (int row = 0; row < rows; ++row) {
        sum += grad_output[row * output_size + out] * input[row * input_size + in];
    }
    grad_weights[index] += sum;
}

// dX[row, in] = sum_out dY[row, out] * W[out, in].
extern "C" __global__ void llm_linear_backward_input(
    const float* grad_output,
    const float* weights,
    float* grad_input,
    int rows,
    int input_size,
    int output_size
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int count = rows * input_size;
    if (index >= count) return;
    int row = index / input_size;
    int in = index % input_size;
    float sum = 0.0f;
    for (int out = 0; out < output_size; ++out) {
        sum += grad_output[row * output_size + out] * weights[out * input_size + in];
    }
    grad_input[index] = sum;
}


// Embedding lookup. ids are [rows], table is [vocab, hidden], output [rows, hidden].
extern "C" __global__ void llm_embedding_gather(
    const float* table, const unsigned int* ids, float* output,
    int rows, int vocab, int hidden
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int count = rows * hidden;
    if (i >= count) return;
    int row = i / hidden;
    unsigned int token = ids[row];
    if (token < (unsigned int)vocab) output[i] = table[(int)token * hidden + (i % hidden)];
    else output[i] = 0.0f;
}

// Atomic scatter is required because a token can occur more than once in a sequence.
extern "C" __global__ void llm_embedding_scatter_add(
    const unsigned int* ids, const float* grad_rows, float* grad_table,
    int rows, int vocab, int hidden
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int count = rows * hidden;
    if (i >= count) return;
    int row = i / hidden;
    unsigned int token = ids[row];
    if (token < (unsigned int)vocab) atomicAdd(&grad_table[(int)token * hidden + (i % hidden)], grad_rows[i]);
}

// RMSNorm forward. inv_rms is cached per row for backward.
extern "C" __global__ void llm_rmsnorm_forward(
    const float* x, const float* gain, float* y, float* inv_rms,
    int rows, int hidden, float epsilon
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float mean_sq = 0.0f;
    for (int i = 0; i < hidden; ++i) {
        float v = x[row * hidden + i];
        mean_sq += v * v;
    }
    mean_sq /= (float)hidden;
    float inv = rsqrtf(mean_sq + epsilon);
    inv_rms[row] = inv;
    for (int i = 0; i < hidden; ++i)
        y[row * hidden + i] = x[row * hidden + i] * inv * gain[i];
}

// Accumulate d_gain; caller zeros d_gain once before the whole batch.
extern "C" __global__ void llm_rmsnorm_backward_gain(
    const float* grad_y, const float* x, const float* inv_rms,
    float* grad_gain, int rows, int hidden
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * hidden) return;
    int row = i / hidden;
    int col = i % hidden;
    atomicAdd(&grad_gain[col], grad_y[i] * x[i] * inv_rms[row]);
}

// dX = inv * (dY*gain - X*inv^2*mean(dY*gain*X)).
extern "C" __global__ void llm_rmsnorm_backward_input(
    const float* grad_y, const float* x, const float* gain,
    const float* inv_rms, float* grad_x, int rows, int hidden
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float dot = 0.0f;
    for (int i = 0; i < hidden; ++i) {
        int at = row * hidden + i;
        dot += grad_y[at] * gain[i] * x[at];
    }
    float inv = inv_rms[row];
    float correction = dot * inv * inv / (float)hidden;
    for (int i = 0; i < hidden; ++i) {
        int at = row * hidden + i;
        grad_x[at] = inv * (grad_y[at] * gain[i] - x[at] * correction);
    }
}

// RoPE uses adjacent pairs (2k, 2k+1), the same convention as llm-core.
extern "C" __global__ void llm_rope(
    float* x, int rows, int heads, int head_dim,
    unsigned int position0, float theta, int inverse
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int pairs = rows * heads * (head_dim / 2);
    if (i >= pairs) return;
    int pairs_per_row = heads * (head_dim / 2);
    int row = i / pairs_per_row;
    int within = i % pairs_per_row;
    int head = within / (head_dim / 2);
    int pair = within % (head_dim / 2);
    int base = row * heads * head_dim + head * head_dim + 2 * pair;
    float exponent = 2.0f * (float)pair / (float)head_dim;
    float angle = (float)(position0 + (unsigned int)row) * powf(theta, -exponent);
    if (inverse) angle = -angle;
    float c = cosf(angle), s = sinf(angle);
    float a = x[base], b = x[base + 1];
    x[base] = a * c - b * s;
    x[base + 1] = a * s + b * c;
}

__device__ __forceinline__ float llm_silu(float x) {
    return x / (1.0f + expf(-x));
}
extern "C" __global__ void llm_swiglu_forward(
    const float* gate, const float* up, float* output, int count
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[i] = llm_silu(gate[i]) * up[i];
}
extern "C" __global__ void llm_swiglu_backward(
    const float* grad_output, const float* gate, const float* up,
    float* grad_gate, float* grad_up, int count
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float sigmoid = 1.0f / (1.0f + expf(-gate[i]));
    float silu = gate[i] * sigmoid;
    float derivative = sigmoid * (1.0f + gate[i] * (1.0f - sigmoid));
    grad_gate[i] = grad_output[i] * up[i] * derivative;
    grad_up[i] = grad_output[i] * silu;
}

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
    float max_score = -INFINITY;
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

// Attention backward. d_q is overwritten; d_k/d_v accumulate across query
// rows and grouped-query heads, so they must be zeroed once before dispatch.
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
    for (int d = 0; d < head_dim; ++d) {
        float dq = 0.0f;
        for (int j = 0; j < n; ++j) {
            int key_row = lo + j;
            float dp = 0.0f;
            for (int x = 0; x < head_dim; ++x)
                dp += grad_out[q_base + x] * v[key_row * kv_dim + kv_head * head_dim + x];
            float ds = probs[prob_base + j] * (dp - weighted_dp);
            atomicAdd(&grad_k[key_row * kv_dim + kv_head * head_dim + d],
                      ds * q[q_base + d] * scale);
            atomicAdd(&grad_v[key_row * kv_dim + kv_head * head_dim + d],
                      probs[prob_base + j] * grad_out[q_base + d]);
            int qrow_base = q_base;
            dq += ds * k[key_row * kv_dim + kv_head * head_dim + d] * scale;
            (void)qrow_base;
        }
        grad_q[q_base + d] = dq;
    }
}

// Stable per-row cross entropy and dlogits. dlogits is divided by rows,
// matching llm-core's mean-over-sequence gradient convention.
extern "C" __global__ void llm_cross_entropy(
    const float* logits, const unsigned int* targets,
    float* grad_logits, float* loss_rows, int rows, int vocab
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    int base = row * vocab;
    float maxv = -INFINITY;
    for (int i = 0; i < vocab; ++i) maxv = fmaxf(maxv, logits[base + i]);
    float sum = 0.0f;
    for (int i = 0; i < vocab; ++i) sum += expf(logits[base + i] - maxv);
    unsigned int target = targets[row];
    loss_rows[row] = logf(sum) + maxv - logits[base + (target < (unsigned int)vocab ? target : 0)];
    float inv_rows = 1.0f / (float)rows;
    for (int i = 0; i < vocab; ++i) {
        float p = expf(logits[base + i] - maxv) / sum;
        grad_logits[base + i] = (p - (i == (int)target ? 1.0f : 0.0f)) * inv_rows;
    }
}

// Atomic scalar reductions; output slots must be zeroed before use.
extern "C" __global__ void llm_reduce_sum(
    const float* input, float* output, int count
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) atomicAdd(output, input[i]);
}
extern "C" __global__ void llm_reduce_sumsq(
    const float* input, float* output, int count
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) atomicAdd(output, input[i] * input[i]);
}
