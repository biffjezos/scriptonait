// Ampere (sm_80/86/87): asynchronous global-to-shared copies, double buffered.
#define LLM_BM 128
#define LLM_BN 64
#define LLM_BK 8
#define LLM_TM 8
#define LLM_TN 4
#include "common.cuh"
#include "matmul_async.cuh"
