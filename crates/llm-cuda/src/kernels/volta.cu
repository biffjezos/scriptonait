// Volta (sm_70): wider register tiles than Pascal; FP32 path until mixed precision lands.
#define LLM_BM 128
#define LLM_BN 64
#define LLM_BK 8
#define LLM_TM 8
#define LLM_TN 4
#include "common.cuh"
#include "matmul_tiled.cuh"
