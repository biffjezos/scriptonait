#!/bin/sh
# Starts llm-server in a container. A server reachable from the internet
# must not start without its token. PORT is what the host assigns
# (Railway), 8420 otherwise; documents and snapshots go under
# LLM_SERVER_DATA_DIR, which should be a mounted volume.
if [ -z "$LLM_SERVER_TOKEN" ]; then
  echo 'LLM_SERVER_TOKEN is not set' >&2
  exit 1
fi
exec llm-server --bind 0.0.0.0 --port "${PORT:-8420}" --data-dir "${LLM_SERVER_DATA_DIR:-/data}"
