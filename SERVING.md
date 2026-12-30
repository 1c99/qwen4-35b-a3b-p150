# Serving

> **Releases v0.1.x.** The frozen gates, the fp32 reference outputs (`*.reference.json`) and the goldens are not in
> this release. The device accuracy tests need those files. The smoke test below does
> not read them: it checks a few fixed answers and two rejected requests.

Run these inside tt-metal's `python_env` at `18b718f8`, after installing the package there with `uv pip` and fetching
the weights ([PYTHON.md, "Install"](PYTHON.md#install)).

```bash
QWEN4_WEIGHTS=weights/qwen4 QWEN4_CACHE=tt_cache QWEN4_PROFILE=fast \
  python -m uvicorn --host 127.0.0.1 --port 20000 tt_qwen4.server.app:app
```

Run it from the repository root. `QWEN4_WEIGHTS` can also be a Hugging Face snapshot folder, if you used `hf download`.

- `GET /health`: 200 once the model is loaded, 503 with the reason while starting or after a failed start.
- `GET /v1/models`: one model, `qwen4-35b-a3b-p150`.
- `POST /v1/completions`: `{"prompt": str, "max_tokens": int}`.
- `POST /v1/chat/completions`: `{"messages": [{"role": "system"|"user"|"assistant", "content": str or text
  parts}], "max_tokens": int, "chat_template_kwargs": {"enable_thinking": bool}}`.
- Responses follow the OpenAI shapes (`choices`, `usage`) plus a `timing` object (`ttft_s`,
  `decode_tokens_per_s`, `request_s`).
- Greedy decoding only: a `temperature` other than 0, `stream`, `n` > 1, image or audio parts, unknown fields,
  and prompt plus `max_tokens` beyond 2048 tokens are rejected with 400.
- One request at a time: the server holds one p150 and serialises requests.

Environment: `QWEN4_WEIGHTS`, `QWEN4_CACHE`, `QWEN4_PROFILE` (`fast` | `accurate`, default `fast`),
`QWEN4_TRACE` (default 1), `QWEN4_BACKEND` (`tt`, the only backend).

Smoke test against a running server: `python -m tt_qwen4.server.smoke_test --port 20000`
(or `code/scripts/container_smoke.sh 20000`).
