// RMSNorm forward and backward.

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
