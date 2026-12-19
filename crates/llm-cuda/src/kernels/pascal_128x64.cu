// Pascal (sm_60/61) candidate: One block per 128x64 tile; 256 threads each owning 8x4. FP32 only; chosen by the Benchmark tab.
#define LLM_BM 128
#define LLM_BN 64
#define LLM_BK 8
#define LLM_TM 8
#define LLM_TN 4
#include "common.cuh"
#include "matmul_tiled.cuh"
