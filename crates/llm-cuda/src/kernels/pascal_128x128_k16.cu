// Pascal (sm_60/61) candidate: 128x128 tile with a 16-deep slab, half as many barriers per output. FP32 only; chosen by the Benchmark tab.
#define LLM_BM 128
#define LLM_BN 128
#define LLM_BK 16
#define LLM_TM 8
#define LLM_TN 8
#include "common.cuh"
#include "matmul_tiled.cuh"
