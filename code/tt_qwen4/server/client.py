"""Minimal client for the OpenAI-compatible server (stdlib only).

    python -m tt_qwen4.server.client "Name three primary colours." --port 20000 --max-tokens 64
"""

import argparse
import json
import urllib.request


def chat(text, port=20000, host="localhost", max_tokens=128, enable_thinking=False, timeout=600):
    body = {"messages": [{"role": "user", "content": text}], "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": enable_thinking}}
    req = urllib.request.Request(f"http://{host}:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("--port", type=int, default=20000)
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--think", action="store_true")
    a = ap.parse_args()
    r = chat(a.text, a.port, a.host, a.max_tokens, a.think)
    print(r["choices"][0]["message"]["content"])
    print(json.dumps({"usage": r["usage"], "timing": r["timing"]}))


if __name__ == "__main__":
    main()
