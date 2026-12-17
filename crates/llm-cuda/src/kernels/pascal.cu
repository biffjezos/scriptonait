// Pascal (sm_60/61): FP32 only, 48 KB shared memory per block.
#define LLM_BM 64
#define LLM_BN 64
#define LLM_BK 8
#define LLM_TM 4
#define LLM_TN 4
#include "common.cuh"
#include "matmul_tiled.cuh"
