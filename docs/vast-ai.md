# Run the Scriptonait GPU server on Vast.ai

This is the first deployment slice of the backend consolidation plan. It
ships the existing `llm-server` as a separate native Linux container. It
does not extract crates, change the session model, add remote inference,
or introduce CUDA/NVRTC. The current server executes its WGSL compute
kernels through native wgpu/Vulkan on the rented NVIDIA GPU.

## What this image contains

- The existing `llm-server` binary and its current HTTP API.
- Native wgpu with Vulkan on Linux.
- A persistent data directory at `/data` for the server's existing
  library/session snapshot files.
- No CPU training fallback: startup fails if wgpu selects a software/CPU
  adapter or cannot open a usable GPU device.

The root `Dockerfile` remains the frontend-only image. Use
`Dockerfile.vast` for this backend image.

## Build and publish

Build from the repository root so Cargo can see all local crates. The GitHub Actions workflow also publishes `latest` and a commit-SHA tag to GHCR whenever the deployment branch is pushed; pull requests only build and validate the image:

```sh
docker build -f Dockerfile.vast -t ghcr.io/<owner>/scriptonait-llm-server:latest .
docker push ghcr.io/<owner>/scriptonait-llm-server:latest
```

Use a private registry/package if you do not want the image to be public.
The Vast template needs registry credentials for a private image.

## Vast.ai template

Create a template with these settings:

- **Docker image:** `ghcr.io/<owner>/scriptonait-llm-server:latest` (or pin the commit-SHA tag for a reproducible deployment).
- **Launch mode:** **Entrypoint**. SSH/Jupyter modes replace the image
  entrypoint, which would bypass the server process.
- **TCP port:** expose container port `8420`.
- **Persistent volume:** mount it at `/data`. Store checkpoints and
  library data here; the container filesystem is disposable.
- **Environment variables:**
  - `LLM_SERVER_TOKEN`: a long, random secret (at least 32 random bytes).
  - `ALLOWED_ORIGINS`: comma-separated exact browser origins, including
    scheme, e.g. `https://your-frontend.example`.
  - Do not set `ALLOWED_ORIGINS=*`; leave it unset if no browser
    cross-origin access is needed.

The server binds to `0.0.0.0:8420` in this image. It refuses to start
without `LLM_SERVER_TOKEN`, because a non-loopback listener is reachable
outside the container. The existing `/health` endpoint remains public so
that availability and GPU-adapter information can be checked.

Vast maps the container port to an externally assigned host port. Use the
mapping shown in the instance's port information; do not assume the public
port is also 8420.

## Browser connectivity and TLS

A direct Vast port mapping is useful for a first network smoke test, but
it is plain HTTP. If the frontend is served over HTTPS, browsers will
block its requests to an insecure HTTP API as mixed content. For actual
browser use, put the API behind HTTPS (for example, an authenticated
reverse proxy/tunnel) and configure that HTTPS origin in
`ALLOWED_ORIGINS`. Do not send the bearer token over an untrusted
plain-HTTP public connection.

The browser's Remote Server setting must point to the HTTPS API URL and
use the same `LLM_SERVER_TOKEN` value configured on the instance.

## First boot checks

1. Confirm the container logs show `GPU ready.` and
   `Listening on http://0.0.0.0:8420`.
2. Request `/health`. It should report a hardware adapter, not a software
   renderer. The server now rejects wgpu's `Cpu` device type at startup.
3. Check that the reported backend is `Vulkan` and that the adapter name
   matches the rented NVIDIA GPU.
4. Configure the browser's remote server URL and token, then create a
   small test session and run a short training job.
5. Restart the instance/container and verify that files under `/data`
   remain present on the attached volume.

If startup fails with no adapter or a Vulkan loader/driver error, check
that the rented instance actually exposes its NVIDIA GPU and that the
container has the NVIDIA graphics driver capability. The container
includes the Vulkan loader, but the NVIDIA kernel driver and Vulkan ICD
come from the host/container runtime.

## Configuration reference

| Variable | Default in image | Purpose |
|---|---|---|
| `LLM_SERVER_TOKEN` | required | Existing bearer-token authentication |
| `ALLOWED_ORIGINS` | empty | Exact comma-separated CORS origins; empty means no cross-origin browser access |
| `LLM_SERVER_BIND` | `0.0.0.0` | Bind address |
| `LLM_SERVER_PORT` | `8420` | HTTP port |
| `LLM_SERVER_DATA_DIR` | `/data` | Persistent server data directory |

The binary also continues to accept `--bind`, `--port`, `--token`, and
`--data-dir` command-line options. Command-line values take precedence
over their corresponding environment variables.
