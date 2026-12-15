"""Quickstart: one chat request to a running qwen4-35b-a3b-p150 server (stdlib only).

    python examples/quickstart.py --port 20000
"""

import argparse
import json
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=20000)
a = ap.parse_args()
body = {"messages": [{"role": "user", "content": "Name the three primary colours of light."}], "max_tokens": 64,
        "chat_template_kwargs": {"enable_thinking": False}}
req = urllib.request.Request(f"http://localhost:{a.port}/v1/chat/completions", json.dumps(body).encode(),
                             {"Content-Type": "application/json"})
r = json.load(urllib.request.urlopen(req, timeout=600))
print(r["choices"][0]["message"]["content"])
print(json.dumps(r["usage"]), json.dumps(r["timing"]))
