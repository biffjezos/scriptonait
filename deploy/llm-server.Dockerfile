# The remote training backend (crates/llm-server) as a container.
# The root Dockerfile serves the page; this one is the other half.
#
# Railway has no GPU, so the server runs on Mesa's software Vulkan driver
# (lavapipe), on CPU. It works, at CPU speed.
#
# Railway: set the service variable RAILWAY_DOCKERFILE_PATH to
# deploy/llm-server.Dockerfile, and LLM_SERVER_TOKEN to a secret.

FROM rust:1-slim-bookworm AS builder
WORKDIR /repo
COPY Cargo.toml ./
COPY crates ./crates
RUN cargo build --release --manifest-path crates/llm-server/Cargo.toml

FROM debian:bookworm-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
      mesa-vulkan-drivers libvulkan1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /repo/crates/llm-server/target/release/llm-server /usr/local/bin/llm-server

# Railway assigns PORT at runtime. A server reachable from the internet
# must not start without its token.
CMD ["sh", "-c", "if [ -z \"$LLM_SERVER_TOKEN\" ]; then echo 'LLM_SERVER_TOKEN is not set' >&2; exit 1; fi; exec llm-server --bind 0.0.0.0 --port \"${PORT:-8420}\" --data-dir \"${LLM_SERVER_DATA_DIR:-/data}\""]
