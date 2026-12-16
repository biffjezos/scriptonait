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
    grad_weights[index] = sum;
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
