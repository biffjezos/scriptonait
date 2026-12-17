// Cross-entropy loss and its gradient.

// Stable per-row cross entropy and dlogits. dlogits is divided by rows,
// matching llm-core's mean-over-sequence gradient convention.
extern "C" __global__ void llm_cross_entropy(
    const float* logits, const unsigned int* targets,
    float* grad_logits, float* loss_rows, int rows, int vocab
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    int base = row * vocab;
    float maxv = -3.402823466e+38F;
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
