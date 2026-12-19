# Performance: sources and what they decide

Research behind the kernel, tokenizer, backend and notification work. Each
entry says what it was used for. Entries marked *preprint* are arXiv papers
that have not been peer reviewed; nothing here rests on a preprint alone.
Figures are the authors' own, on their hardware, not measurements of this app.
The measured numbers for this app come from the Benchmark tab (see
[Verification](#verification)).

## Target hardware

The Remote backend runs on vast.ai cards of the GTX 1070, GTX 1080 and
Titan Xp kind: Pascal, compute capability 6.1. Pascal has no tensor cores,
so the tensor-core papers below apply to the Volta and newer classes only
and are not what the Pascal class is tuned from. Pascal work is FP32
register-blocked GEMM and fused kernels. Whether FP16 helps on these cards
is a question for the Benchmark tab, not an assumption.

## Attention

| Source | Used for |
|---|---|
| Dao, Fu, Ermon, Rudra & Ré, *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, NeurIPS 2022 ([arXiv:2205.14135](https://arxiv.org/abs/2205.14135)) | Tiled attention that never stores the full score matrix. Basis of the CUDA attention kernel option. |
| Dao, *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*, 2023 ([arXiv:2307.08691](https://arxiv.org/abs/2307.08691)) | Work partitioning across blocks and warps. |
| Shah et al., *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*, 2024 ([arXiv:2407.08608](https://arxiv.org/abs/2407.08608)) | Hopper-only (TMA, wgmma). Applies to the Hopper class, not Pascal. |
| Jiang et al., *Mistral 7B*, 2023 ([arXiv:2310.06825](https://arxiv.org/abs/2310.06825)) | Sliding-window attention, already in the model. |

## GEMM and GPU architecture

| Source | Used for |
|---|---|
| Mei & Chu, *Dissecting GPU Memory Hierarchy through Microbenchmarking*, IEEE TPDS 28(1), 2017 ([arXiv:1509.02308](https://arxiv.org/abs/1509.02308)) | Method (pointer-chase) for the memory-latency probe in the Benchmark tab. |
| Jia, Maggioni, Staiger & Scarpazza, *Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking*, 2018 ([arXiv:1804.06826](https://arxiv.org/abs/1804.06826)) | Register-bank behaviour on Maxwell and Pascal (one value per bank per cycle, so operand mapping matters), and Volta tensor-core throughput. |
| Jia, Maggioni, Smith & Scarpazza, *Dissecting the NVidia Turing T4 GPU via Microbenchmarking*, 2019 ([arXiv:1903.07486](https://arxiv.org/abs/1903.07486)) | Pascal-to-Turing register-file change. |
| Raihan, Goli & Aamodt, *Modeling Deep Learning Accelerator Enabled GPUs*, ISPASS 2019 (IEEE) ([arXiv:1811.08309](https://arxiv.org/abs/1811.08309)) | Hand-written WMMA trails cuBLAS: tune, do not assume peak. |
| Sun et al., *Dissecting Tensor Cores via Microbenchmarks*, 2022 ([arXiv:2206.02874](https://arxiv.org/abs/2206.02874)); Abdelkhalik et al., *Demystifying the Nvidia Ampere Architecture*, 2022 ([arXiv:2208.11174](https://arxiv.org/abs/2208.11174)); Luo et al., *Dissecting the NVIDIA Hopper Architecture*, 2025 ([arXiv:2501.12084](https://arxiv.org/abs/2501.12084)) | Tile shapes for the Ampere, Hopper and newer classes. |
| Wu et al., *Anatomy of High-Performance GEMM with Online Fault Tolerance on GPUs*, ICS 2023 ([arXiv:2305.01024](https://arxiv.org/abs/2305.01024)) | 128-bit vector loads, prefetch and double buffering for SGEMM. The same line of work shows wider loads raise register use and can lower occupancy, so tile and load width are tuned per class by measurement. |

## Precision

| Source | Used for |
|---|---|
| Micikevicius et al., *Mixed Precision Training*, ICLR 2018 ([arXiv:1710.03740](https://arxiv.org/abs/1710.03740)) | FP32 master weights, loss scaling. Matches the consolidation plan's rule that tensor-core paths keep FP32 master weights. |
| Lee et al., *To FP8 and Back Again*, 2024 ([arXiv:2405.18710](https://arxiv.org/abs/2405.18710)) | BF16 is more stable than FP16 but not risk-free; FP8 is out of scope. |

## Fused kernels

| Source | Used for |
|---|---|
| Hsu et al., *Liger Kernel: Efficient Triton Kernels for LLM Training*, 2024 ([arXiv:2410.10989](https://arxiv.org/abs/2410.10989)) | Fused RMSNorm, RoPE, SwiGLU and fused output-projection cross-entropy. Reported on A100 fine-tuning at 512 tokens; the gain at this model size is measured, not assumed. |

## Tokenizer

| Source | Used for |
|---|---|
| Sennrich, Haddow & Birch, *Neural Machine Translation of Rare Words with Subword Units*, 2016 ([arXiv:1508.07909](https://arxiv.org/abs/1508.07909)) | The BPE algorithm itself. |
| *Theoretical Analysis of Byte-Pair Encoding*, 2024 ([arXiv:2411.08671](https://arxiv.org/abs/2411.08671)) | A careful implementation is linear in input length independent of merge count; the common heap approach is O(n log n). |
| *Incremental BPE Tokenization*, 2026 ([arXiv:2605.30813](https://arxiv.org/abs/2605.30813)), *preprint* | Reported up to about 3x over Hugging Face tokenizers. |
| *BlockBPE: Parallel BPE Tokenization*, 2025 ([arXiv:2507.11941](https://arxiv.org/abs/2507.11941)), *preprint* | GPU-parallel BPE. Not adopted: it drops regex pre-tokenization at some quality cost. |

## Implemented options

| Source | Option |
|---|---|
| Shazeer, *GLU Variants Improve Transformer*, 2020 ([arXiv:2002.05202](https://arxiv.org/abs/2002.05202)); Narang et al., *Do Transformer Modifications Transfer Across Implementations and Applications?*, 2021 ([arXiv:2102.11972](https://arxiv.org/abs/2102.11972)) | Feed-forward activation as a choice: SwiGLU, GeGLU (tanh GELU). |
| So et al., *Primer*, 2021 ([arXiv:2109.08668](https://arxiv.org/abs/2109.08668)) | Squared ReLU: no gate matrix, so the feed-forward block has two matrices. A 2026 study ([arXiv:2605.20798](https://arxiv.org/abs/2605.20798), *preprint*) finds its advantage shrinking with scale. |

The activation is a Model Shape setting and is stored in the checkpoint.
Its reference is `Activation` in hmmly-ml's `hmmly-ml-llm-ops`; the CPU
model, the CUDA kernels and the WGSL shaders are checked against it.

## Options considered next (not implemented)

| Source | Option it would add |
|---|---|
| Provilkov, Emelianenko & Voita, *BPE-Dropout*, ACL 2020 ([arXiv:1910.13267](https://arxiv.org/abs/1910.13267)) | Tokenizer option: randomly skip merges while encoding training text; plain BPE at generation. |
| Kudo, *Subword Regularization*, ACL 2018 ([arXiv:1804.10959](https://arxiv.org/abs/1804.10959)) | Tokenizer option: a unigram-language-model vocabulary instead of BPE. |

Each needs a CPU reference with its checks and a checkpoint field before it
can be offered. They are with hmmly-ml (`hmmly-ml-llm-tokenizer`).

## WebGPU and browser CPU

| Source | Used for |
|---|---|
| Ruan et al., *WebLLM: A High-Performance In-Browser LLM Inference Engine*, 2024 ([arXiv:2412.15803](https://arxiv.org/abs/2412.15803)) | In-browser WebGPU keeps roughly 71 to 80 percent of native decode speed on the authors' M3 Max. Target for the browser path. |
| *Characterizing WebGPU Dispatch Overhead for LLM Inference*, 2026 ([arXiv:2604.02344](https://arxiv.org/abs/2604.02344)), *preprint* | Per-dispatch cost differs widely by browser, so fewer, fused dispatches, and the browser is part of the capability report. |
| *Llamas on the Web*, 2026 ([arXiv:2605.20706](https://arxiv.org/abs/2605.20706)), *preprint* | Separate matrix-vector kernels for decode; tile sizes chosen per adapter; subgroup-matrix is native-only until browsers ship it. |
| Wang et al., *Anatomizing Deep Learning Inference in Web Browsers*, ACM TOSEM 2024 ([arXiv:2402.05981](https://arxiv.org/abs/2402.05981)) | Wasm SIMD cut latency about 49 to 51 percent; threads added 10 to 31 percent. Browser CPU stays on simd128; a fast CPU path is native. |

## Notifications and progress

| Source | Used for |
|---|---|
| *Novice Perceptions on Effective Elements of PostgreSQL Error Messages*, ACM 2025 ([doi:10.1145/3732790](https://dl.acm.org/doi/full/10.1145/3732790)) | An error states where it happened, what went wrong and how to fix it. |
| *The Impact of "Cosmetic" Changes on the Usability of Error Messages*, CHI EA 2019 ([doi:10.1145/3290607.3312978](https://dl.acm.org/doi/abs/10.1145/3290607.3312978)) | Presentation alone changes comprehension and recovery. |
| *Interactive Mediation Techniques for Error-Aware Gesture Input Systems*, ACM 2024 ([doi:10.1145/3670947.3670964](https://dl.acm.org/doi/fullHtml/10.1145/3670947.3670964)) | Undo shortens recovery. |
| *User's Perception of Delay: An Experiment Using Progress Indicators*, IEEE ([ieeexplore:9454844](https://ieeexplore.ieee.org/document/9454844/)) | Determinate indicators for waits over about ten seconds. |
| *Counting the Wait*, 2026 ([arXiv:2602.04138](https://arxiv.org/abs/2602.04138)), *preprint* | Elapsed time causes less frustration than a remaining-time estimate; no time at all is worst. |

## Verification

Kernel options are chosen by the measurement the Benchmark tab stores for the
device, per GPU class, once; nothing re-benchmarks by default. Every kernel
option is checked against the CPU reference in `llm-core` before it can be
selected.
