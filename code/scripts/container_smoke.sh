#!/usr/bin/env bash
# Smoke test of a running package container (or any running server): waits for /health, then runs the server smoke
# test. Usage: code/scripts/container_smoke.sh [port] [timeout_s]
set -euo pipefail
PORT=${1:-20000} WAIT=${2:-900}
HERE=$(cd "$(dirname "$0")/.." && pwd)
for _ in $(seq "$WAIT"); do
  [ "$(curl -s -o /dev/null -w '%{http_code}' "localhost:$PORT/health" || true)" = 200 ] && break
  sleep 1
done
PYTHONPATH="$HERE:${PYTHONPATH:-}" python -m tt_qwen4.server.smoke_test --port "$PORT"
