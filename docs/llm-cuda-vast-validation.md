# LLM CUDA validation on Vast.ai

The normal GitHub-hosted CI runners compile the CUDA crates but do not load NVRTC modules or execute CUDA kernels. Full numerical parity therefore runs on a self-hosted GitHub Actions runner attached to a real NVIDIA GPU.

## Prepare a Vast.ai instance

1. Use a Linux image with an NVIDIA driver compatible with the CUDA 12.9 toolchain used by `llm-cuda`.
2. Verify `nvidia-smi` works inside the container and that the NVIDIA container runtime exposes the GPU.
3. Install Rust stable with the `rustfmt` and `clippy` components, plus the CUDA runtime and NVRTC shared libraries required by `cudarc`.
4. In the repository's GitHub Actions runner settings, add a self-hosted runner to this instance and include the labels `linux`, `x64`, and `cuda`.
5. Keep the runner process alive while the workflow is dispatched. Do not expose the runner to untrusted pull requests.

## Run the validation

From GitHub Actions, dispatch **Run native LLM CUDA GPU parity**. It checks the device, compiles/loads a minimal NVRTC module, then runs:

- CUDA primitive parity against `llm-core`.
- Full-model CUDA forward parity against `llm-core`.
- Batched backward/update parity, including consecutive AdamW updates.
- Recurrent-core sampled-depth parity.
- CUDA optimizer-state and checkpoint round-trip checks.

The same suite can be run manually from the repository root:

```bash
bash scripts/run-llm-cuda-gpu-tests.sh
```

A successful run is a required release gate, not a substitute for checking the actual server actor/session integration. The server must continue using wgpu by default until the CUDA backend is wired into the single-owner actor and end-to-end session save/resume is verified.
