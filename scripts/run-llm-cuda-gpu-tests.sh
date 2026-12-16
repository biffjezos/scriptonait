#!/usr/bin/env bash
set -euo pipefail

echo "=== CUDA device ==="
command -v nvidia-smi >/dev/null 2>&1 || {
  echo "nvidia-smi is required; run this on a CUDA-enabled Vast.ai runner" >&2
  exit 1
}
nvidia-smi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

echo "=== Shared CUDA runtime smoke test ==="
cargo test --manifest-path crates/hmmly-compute-cuda/Cargo.toml -- --ignored --test-threads=1

echo "=== LLM CUDA primitive parity ==="
cargo test --manifest-path crates/llm-cuda/Cargo.toml -- --ignored --test-threads=1

echo "=== Full-model forward/backward/update/checkpoint parity ==="
cargo test --manifest-path crates/hmmly-ml-llm/Cargo.toml -- --ignored --test-threads=1

echo "CUDA GPU validation suite completed."
