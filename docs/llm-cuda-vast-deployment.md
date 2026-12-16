# Deploy the native CUDA training server on Vast.ai

This image runs the remote training API with the native CUDA LLM trainer. With CUDA selected, the server does not initialize Vulkan or wgpu.

## Build and publish

Build from the repository root and push the image to a registry:

    docker build -f Dockerfile.cuda -t YOUR_DOCKERHUB_USER/scriptonait-llm-cuda:latest .
    docker push YOUR_DOCKERHUB_USER/scriptonait-llm-cuda:latest

The image retains the CUDA 12.9 development runtime so NVRTC is available for compiling the kernels at startup. The NVIDIA Container Toolkit injects the host driver.

## Vast.ai setup

1. Choose a Linux instance with an NVIDIA GPU and a driver compatible with CUDA 12.9.
2. Select the published image and enable GPU access.
3. Expose TCP port 8420 and attach persistent storage at /data.
4. Set LLM_SERVER_TOKEN to a long random secret.
5. Optionally set LLM_CUDA_DEVICE=0 to choose the visible CUDA ordinal.

The image defaults to LLM_SERVER_BACKEND=cuda, LLM_SERVER_BIND=0.0.0.0, LLM_SERVER_PORT=8420, and LLM_SERVER_DATA_DIR=/data.

Example local run:

    docker run --rm --gpus all -p 8420:8420 -e LLM_SERVER_TOKEN="$(openssl rand -hex 32)" -v "$PWD/data:/data" YOUR_DOCKERHUB_USER/scriptonait-llm-cuda:latest

Check GET /health and confirm that the backend is CUDA. The existing remote-backend API can connect using the server URL and token.

## Runtime configuration

- LLM_SERVER_BACKEND=cuda|wgpu selects the backend. There is no automatic fallback.
- LLM_CUDA_DEVICE=0 selects the visible CUDA ordinal.
- LLM_SERVER_TOKEN is required for non-loopback binds.
- LLM_SERVER_DATA_DIR=/data stores session snapshots and corpus data.

CUDA startup fails if the driver, NVRTC, or kernel compilation is unavailable. The CUDA backend currently rejects PLE models. Parameters, gradients, and Adam state are f32; choose model width, context length, and batch size to fit available VRAM.

The standard remote checkpoint contract carries weights, tokenizer, and session step, but not Adam moments. Resuming a downloaded checkpoint as a new session therefore starts fresh optimizer moments. Optimizer-state persistence across an uninterrupted live session is retained in device memory; extending the browser checkpoint contract to carry CUDA optimizer state remains separate work.
