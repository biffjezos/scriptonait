// Rotary position embedding.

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
