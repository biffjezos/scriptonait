// Hopper (sm_90): Ampere's path with large tiles; wgmma/TMA to follow.
#define LLM_BM 128
#define LLM_BN 128
#define LLM_BK 16
#define LLM_TM 8
#define LLM_TN 8
#include "common.cuh"
#include "matmul_async.cuh"
