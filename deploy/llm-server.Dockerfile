# The remote training backend (crates/llm-server) as a container.
# The root Dockerfile serves the page; this one is the other half.
#
# Two runtime images, picked with --target:
#
#   (default) cpu  Mesa's software Vulkan driver (lavapipe), on CPU. This is
#                  what Railway builds: no GPU there, so it works at CPU speed.
#   gpu            An NVIDIA GPU (RunPod, vast.ai, any host with the NVIDIA
#                  container runtime). Build with:
#                    docker build --target gpu -f deploy/llm-server.Dockerfile -t llm-server-gpu .
#                  The host must hand the container the driver's graphics
#                  libraries, not only CUDA: that is what the
#                  NVIDIA_DRIVER_CAPABILITIES line below asks for. The server
#                  talks to the GPU through Vulkan (wgpu), not CUDA.
#
# Railway: set the service variable RAILWAY_DOCKERFILE_PATH to
# deploy/llm-server.Dockerfile, and LLM_SERVER_TOKEN to a secret.

FROM rust:1.97.0-slim-bookworm AS builder
WORKDIR /repo
COPY Cargo.toml ./
COPY crates ./crates
RUN cargo build --locked --release --manifest-path crates/llm-server/Cargo.toml

FROM nvidia/cuda:12.4.1-base-ubuntu22.04 AS gpu
RUN apt-get update && apt-get install -y --no-install-recommends \
      libvulkan1 ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
# An https page cannot call a plain-http server (the browser blocks it), and
# vast.ai publishes plain-http ports. LLM_SERVER_TUNNEL=1 starts a Cloudflare
# quick tunnel that gives the server an https address (see the start script).
RUN curl -fsSL -o /usr/local/bin/cloudflared \
      https://github.com/cloudflare/cloudflared/releases/download/2026.12.2/cloudflared-linux-amd64 \
    && chmod +x /usr/local/bin/cloudflared
# The NVIDIA runtime mounts the driver's Vulkan library (libGLX_nvidia) only
# when graphics is among the requested capabilities; the loader then needs an
# ICD file that points at it.
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics
RUN mkdir -p /etc/vulkan/icd.d \
    && echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3"}}' \
       > /etc/vulkan/icd.d/nvidia_icd.json
COPY --from=builder /repo/crates/llm-server/target/release/llm-server /usr/local/bin/llm-server
COPY deploy/llm-server-start.sh /usr/local/bin/llm-server-start
CMD ["llm-server-start"]

# Last, so it is what a build without --target produces.
FROM debian:bookworm-slim AS cpu
RUN apt-get update && apt-get install -y --no-install-recommends \
      mesa-vulkan-drivers libvulkan1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /repo/crates/llm-server/target/release/llm-server /usr/local/bin/llm-server
COPY deploy/llm-server-start.sh /usr/local/bin/llm-server-start
CMD ["llm-server-start"]
