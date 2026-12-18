#!/bin/sh
# Starts llm-server in a container. A server reachable from the internet
# must not start without its token. PORT is what the host assigns
# (Railway), 8420 otherwise; documents and snapshots go under
# LLM_SERVER_DATA_DIR, which should be a mounted volume.
# LLM_SERVER_TUNNEL=1 also opens an https address through a Cloudflare quick
# tunnel (GPU image only) and prints it as "Server address: https://...".
if [ -z "$LLM_SERVER_TOKEN" ]; then
  echo 'LLM_SERVER_TOKEN is not set' >&2
  exit 1
fi
PORT="${PORT:-${LLM_SERVER_PORT:-8420}}"
if [ "$LLM_SERVER_TUNNEL" = "1" ]; then
  if command -v cloudflared >/dev/null 2>&1; then
    (
      env -u LLM_SERVER_TOKEN cloudflared tunnel --no-autoupdate --url "http://127.0.0.1:$PORT" 2>&1 \
        | while IFS= read -r line; do
            case "$line" in
              *https://*trycloudflare.com*)
                address="$(echo "$line" | grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' | head -n 1)"
                if [ -n "$address" ] && [ "$address" != "$shown" ]; then
                  shown="$address"
                  echo "Server address: $address"
                fi ;;
            esac
          done
      echo 'The Cloudflare tunnel stopped' >&2
    ) &
  else
    echo 'LLM_SERVER_TUNNEL is set but this image has no cloudflared' >&2
  fi
fi
exec llm-server --bind 0.0.0.0 --port "$PORT" --data-dir "${LLM_SERVER_DATA_DIR:-/data}"
