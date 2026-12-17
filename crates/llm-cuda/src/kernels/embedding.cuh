// Token embedding lookup and its gradient.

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
