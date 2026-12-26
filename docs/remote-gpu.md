# Running the training server on a rented GPU (vast.ai, RunPod)

The server (`crates/llm-server`) talks to the GPU through Vulkan, so the card
needs NVIDIA's driver with its graphics libraries (the image asks for them).
Any NVIDIA card works, tensor cores or not: the engine does FP32 math.

## Image

`ghcr.io/biffjezos/scriptonait-llm-server:gpu`, built by
`.github/workflows/vast-server-image.yml` (`Dockerfile.vast`) from `dev`. Make the package public
in the repository's package settings, or give the host registry credentials.

## vast.ai

1. Pick an instance with at least 12 GB of VRAM.
2. Use the image above in Docker entrypoint mode (the image's own command).
3. Environment variables:
   - `LLM_SERVER_TOKEN`: a secret of your own, at least 32 characters without spaces (`openssl rand -hex 32` makes one). The server does not start without it.
   - `LLM_SERVER_TUNNEL=1`: opens an https address, because the page cannot call a plain-http port.
4. Mount a volume at `/data` to keep documents and snapshots.
5. The instance log prints `Server address: https://....trycloudflare.com`. Enter that and the token under Settings, remote server.
6. The page finds the running session by itself when the address and token are saved, and again whenever it is reloaded.

## RunPod

Expose port 8420 (RunPod gives an https proxy address, so `LLM_SERVER_TUNNEL` is not needed) and set `LLM_SERVER_TOKEN` as above.

## First check

`Test connection` shows the adapter name. A name containing `llvmpipe` means the driver is not reaching the GPU (the software fallback).


## Server-side model construction

When Training is set to Remote and no local model is loaded, the page sends
the selected architecture as a small JSON manifest. The server validates the
configuration and constructs the weights on its GPU actor; the browser does
not create a WASM model or allocate its attention cache. The server then
learns the vocabulary, benchmarks its own device, and returns backend errors
if it cannot run the requested shape. Existing local models continue to be
uploaded as checkpoints. A remotely constructed model remains server-side;
generate from it by setting Inference to Remote server (the server's CPU), or
bring the model back to a local device to generate there.
