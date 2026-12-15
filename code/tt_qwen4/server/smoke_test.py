"""Smoke test against a running server: /health, /v1/models, one completion, one chat, and two rejected requests.

    python -m tt_qwen4.server.smoke_test --port 20000
Exit code 0 when every check passes.
"""

import argparse
import json
import sys
import urllib.error
import urllib.request


def call(url, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    try:
        r = urllib.request.urlopen(req, timeout=600)
        return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=20000)
    ap.add_argument("--host", default="localhost")
    a = ap.parse_args()
    base = f"http://{a.host}:{a.port}"
    checks = []
    s, j = call(f"{base}/health")
    checks.append(("health 200", s == 200, j))
    s, j = call(f"{base}/v1/models")
    checks.append(("models lists the model", s == 200 and j["data"][0]["id"] == "qwen4-35b-a3b-p150", j))
    s, j = call(f"{base}/v1/completions", {"prompt": "The capital of France is", "max_tokens": 4})
    checks.append(("completion names Paris", s == 200 and "Paris" in j["choices"][0]["text"], j))
    s, j = call(f"{base}/v1/chat/completions", {"messages": [{"role": "user", "content": "What is 12 times 12?"}],
                                                "max_tokens": 32, "chat_template_kwargs": {"enable_thinking": False}})
    checks.append(("chat answers 144", s == 200 and "144" in j["choices"][0]["message"]["content"], j))
    s, j = call(f"{base}/v1/completions", {"prompt": "x", "temperature": 0.8})
    checks.append(("sampling rejected with 400", s == 400, j))
    s, j = call(f"{base}/v1/completions", {"prompt": "x", "max_tokens": 5000})
    checks.append(("over-long request rejected with 400", s == 400, j))
    for name, ok, j in checks:
        print(("ok  " if ok else "FAIL"), name, "" if ok else json.dumps(j)[:300])
    return 0 if all(ok for _, ok, _ in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
