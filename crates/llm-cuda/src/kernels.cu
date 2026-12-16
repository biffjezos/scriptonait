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

// Decoupled weight decay AdamW update. Bias correction factors are passed
// precomputed by the host; all tensor arithmetic remains on the GPU.
extern "C" __global__ void llm_adamw(
    float* weights,
    const float* gradients,
    float* first_moment,
    float* second_moment,
    int count,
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

    float gradient = gradients[index];
    float m = beta1 * first_moment[index] + (1.0f - beta1) * gradient;
    float v = beta2 * second_moment[index] + (1.0f - beta2) * gradient * gradient;
    first_moment[index] = m;
    second_moment[index] = v;

    float m_hat = m / bias_correction1;
    float v_hat = v / bias_correction2;
    float update = m_hat / (sqrtf(v_hat) + epsilon);
    weights[index] -= learning_rate * (update + weight_decay * weights[index]);
}
