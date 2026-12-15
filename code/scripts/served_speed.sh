#!/usr/bin/env bash
# Served speed: start the OpenAI-compatible server on the p150, wait for /health, send N warm chat requests, write
# per-request client wall time and the server's own timing fields as JSON. Run it under the card lock:
#   flock ~/.p150.lock code/scripts/served_speed.sh <weights dir> <tensor cache dir> <out.json> [N] [max_tokens]
set -euo pipefail
WEIGHTS=$1 CACHE=$2 OUT=$3 N=${4:-10} MAXTOK=${5:-64}
PORT=${PORT:-20431}
HERE=$(cd "$(dirname "$0")/.." && pwd)
LOG=$(mktemp)
QWEN4_WEIGHTS=$WEIGHTS QWEN4_CACHE=$CACHE PYTHONPATH="$HERE:${PYTHONPATH:-}" \
  python -m uvicorn --host 127.0.0.1 --port "$PORT" tt_qwen4.server.app:app > "$LOG" 2>&1 &
SRV=$!
trap 'rc=$?; kill $SRV 2>/dev/null; wait $SRV 2>/dev/null; cp "$LOG" "$OUT.server.log"; rm -f "$LOG"; exit $rc' EXIT
for _ in $(seq 600); do
  code=$(curl -s -o /dev/null -w "%{http_code}" "localhost:$PORT/health" || true)
  [ "$code" = 200 ] && break
  if [ "$code" = 503 ] && curl -s "localhost:$PORT/health" | grep -qv "still starting"; then
    curl -s "localhost:$PORT/health"; echo; exit 1
  fi
  kill -0 $SRV 2>/dev/null || { cat "$LOG"; exit 1; }
  sleep 1
done
python - "$PORT" "$N" "$MAXTOK" "$OUT" <<'EOF'
import json, sys, time, urllib.request
port, n, maxtok, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
def post(body):
    req = urllib.request.Request(f"http://localhost:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.perf_counter()
    r = json.load(urllib.request.urlopen(req, timeout=600))
    return r, time.perf_counter() - t
body = {"messages": [{"role": "user", "content": "Explain in two sentences why the sky is blue."}],
        "max_tokens": maxtok, "chat_template_kwargs": {"enable_thinking": False}}
first, first_s = post(body)
rows = []
for _ in range(n):
    r, wall = post(body)
    rows.append({"wall_s": wall, **r["timing"], **r["usage"]})
walls = sorted(x["wall_s"] for x in rows)
res = {"n": n, "max_tokens": maxtok, "first_request_s": first_s, "sample_text": first["choices"][0]["message"]["content"],
       "wall_p50_s": walls[len(walls) // 2], "wall_p90_s": walls[int(0.9 * (len(walls) - 1))],
       "completion_tokens": rows[0]["completion_tokens"], "prompt_tokens": rows[0]["prompt_tokens"],
       "server_ttft_p50_s": sorted(x["ttft_s"] for x in rows)[n // 2],
       "server_decode_tok_s_p50": sorted(x["decode_tokens_per_s"] for x in rows)[n // 2], "rows": rows}
open(out, "w").write(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "rows"}))
EOF
