// Turing (sm_75): half of Volta's resident threads per SM, so smaller tiles keep more blocks resident.
#define LLM_BM 64
#define LLM_BN 64
#define LLM_BK 8
#define LLM_TM 4
#define LLM_TN 4
#include "common.cuh"
#include "matmul_tiled.cuh"
