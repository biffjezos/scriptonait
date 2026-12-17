// Elementwise kernels, AdamW and scalar reductions.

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
