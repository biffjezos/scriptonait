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

// Feed-forward activations. `kind` is the Activation id order of
// hmmly-ml-llm-ops: 0 SwiGLU, 1 GeGLU, 2 squared ReLU (ungated: `up` and
// `grad_up` are never read or written and may be null). GELU is the tanh
// approximation, the same constants as the reference.
#define LLM_ACT_SWIGLU 0
#define LLM_ACT_GEGLU 1
#define LLM_ACT_SQUARED_RELU 2
#define LLM_GELU_SCALE 0.7978846f
#define LLM_GELU_CUBIC 0.044715f

__device__ __forceinline__ float llm_gate_fn(int kind, float x) {
    if (kind == LLM_ACT_SWIGLU) return x / (1.0f + expf(-x));
    float inner = LLM_GELU_SCALE * (x + LLM_GELU_CUBIC * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}
__device__ __forceinline__ float llm_gate_grad(int kind, float x) {
    if (kind == LLM_ACT_SWIGLU) {
        float s = 1.0f / (1.0f + expf(-x));
        return s + x * s * (1.0f - s);
    }
    float inner = LLM_GELU_SCALE * (x + LLM_GELU_CUBIC * x * x * x);
    float t = tanhf(inner);
    float d_inner = LLM_GELU_SCALE * (1.0f + 3.0f * LLM_GELU_CUBIC * x * x);
    return 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * d_inner;
}
extern "C" __global__ void llm_activation_forward(
    const float* gate, const float* up, float* output, int count, int kind
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    if (kind == LLM_ACT_SQUARED_RELU) {
        float r = fmaxf(gate[i], 0.0f);
        output[i] = r * r;
    } else {
        output[i] = llm_gate_fn(kind, gate[i]) * up[i];
    }
}
extern "C" __global__ void llm_activation_backward(
    const float* grad_output, const float* gate, const float* up,
    float* grad_gate, float* grad_up, int count, int kind
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    if (kind == LLM_ACT_SQUARED_RELU) {
        grad_gate[i] = grad_output[i] * 2.0f * fmaxf(gate[i], 0.0f);
    } else {
        grad_gate[i] = grad_output[i] * up[i] * llm_gate_grad(kind, gate[i]);
        grad_up[i] = grad_output[i] * llm_gate_fn(kind, gate[i]);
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
