"""OpenAI-compatible HTTP server (non-streaming, greedy) for Qwen4-35B-A3B text on one p150.

    QWEN4_WEIGHTS=<dir> QWEN4_CACHE=<dir> python -m uvicorn --host 0.0.0.0 --port 20000 tt_qwen4.server.app:app

Endpoints: GET /health, GET /v1/models, POST /v1/completions, POST /v1/chat/completions. Requests run one at a
time on the single card. Only greedy decoding (temperature 0 or absent) is served; anything else is a 400, not a
silent fallback. The model is text-only: image or audio content parts are rejected.

Environment (read by the lifespan only): QWEN4_WEIGHTS (a local snapshot of Qwen/Qwen4-35B-A3B; unset: the pinned
revision from the Hugging Face cache, TT_MODEL_WEIGHTS_REVISION or TT_WEIGHTS_REVISION overriding it), QWEN4_CACHE
(ttnn tensor cache directory, about 25 GB, filled on first start; default ~/.cache/tt_qwen4; one subdirectory per checkpoint revision), QWEN4_TRACE (1 = traced decode, default 1), QWEN4_PROFILE
(fast | accurate, see tt_qwen4.tt.profiles), QWEN4_BACKEND (tt, the only backend).
"""

import os
import threading
import time
import uuid
from contextlib import ExitStack, asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from fastapi import FastAPI, HTTPException, Request

MODEL_NAME = "qwen4-35b-a3b-p150"
COMPLETION_FIELDS = {"model", "prompt", "max_tokens", "temperature", "stream", "n", "user"}
CHAT_FIELDS = {"model", "messages", "max_tokens", "temperature", "stream", "n", "user", "chat_template_kwargs"}
ROLES = {"system", "user", "assistant"}


def parse_mesh_shape(value: Optional[str]) -> tuple:
    """TT_MESH_SHAPE as '1x1', '1,1' or '(1, 1)'; unset means (1, 1). Only one card is supported."""
    if not value:
        return (1, 1)
    parts = [p for p in value.strip("() ").replace("x", ",").split(",") if p.strip()]
    if len(parts) != 2 or not all(p.strip().isdigit() for p in parts):
        raise ValueError(f"TT_MESH_SHAPE={value!r}: expected rows x cols, for example 1x1")
    return tuple(int(p) for p in parts)


def config_from_env(env=None) -> dict:
    env = os.environ if env is None else env
    backend = env.get("QWEN4_BACKEND", "tt")
    if backend != "tt":
        raise ValueError(f"QWEN4_BACKEND={backend!r}: only 'tt' (the p150) is served")
    mesh = parse_mesh_shape(env.get("TT_MESH_SHAPE"))
    if mesh != (1, 1):
        raise ValueError(f"TT_MESH_SHAPE={mesh}: this package runs on one p150 (1x1)")
    revision = env.get("TT_MODEL_WEIGHTS_REVISION") or env.get("TT_WEIGHTS_REVISION")
    return {"weights": env.get("QWEN4_WEIGHTS"), "revision": revision, "cache": env.get("QWEN4_CACHE"),
            "trace": env.get("QWEN4_TRACE", "1") not in ("0", "false", "no"), "profile": env.get("QWEN4_PROFILE")}


def default_model_factory(cfg: dict, stack: ExitStack):
    from pathlib import Path

    from ..api import Qwen4, resolve_weights

    weights = resolve_weights(cfg["weights"], cfg["revision"])
    cache = cfg["cache"] or str(Path.home() / ".cache" / "tt_qwen4")
    return stack.enter_context(Qwen4.open(weights, cache, trace=cfg["trace"], profile=cfg["profile"]))


@dataclass
class State:
    model: Any = None
    error: Optional[str] = None
    lock: Any = field(default_factory=threading.Lock)  # one card, one request at a time


def _common(body: dict, allowed: set) -> int:
    if not isinstance(body, dict):
        raise HTTPException(400, "body must be a JSON object")
    extra = set(body) - allowed
    if extra:
        raise HTTPException(400, f"unsupported fields {sorted(extra)}; accepted: {sorted(allowed)}")
    if body.get("temperature") not in (None, 0, 0.0):
        raise HTTPException(400, "temperature: only 0 (greedy decoding) is supported")
    if body.get("stream"):
        raise HTTPException(400, "stream: streaming is not supported")
    if body.get("n") not in (None, 1):
        raise HTTPException(400, "n: only 1 is supported")
    mt = body.get("max_tokens", 128)
    if isinstance(mt, bool) or not isinstance(mt, int) or mt < 1:
        raise HTTPException(400, "max_tokens: expected a positive integer")
    return mt


def parse_completion(body) -> tuple[str, int]:
    mt = _common(body, COMPLETION_FIELDS)
    prompt = body.get("prompt")
    if not isinstance(prompt, str) or not prompt:
        raise HTTPException(400, "prompt: expected a non-empty string")
    return prompt, mt


def parse_chat(body) -> tuple[list, int, Optional[bool]]:
    mt = _common(body, CHAT_FIELDS)
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise HTTPException(400, "messages: expected a non-empty list")
    out = []
    for i, m in enumerate(msgs):
        if not isinstance(m, dict) or m.get("role") not in ROLES or "content" not in m:
            raise HTTPException(400, f"messages[{i}]: expected {{role: system|user|assistant, content}}")
        c = m["content"]
        if isinstance(c, list):
            parts = []
            for j, p in enumerate(c):
                if not isinstance(p, dict) or p.get("type") != "text" or not isinstance(p.get("text"), str):
                    raise HTTPException(400, f"messages[{i}].content[{j}]: only text parts are supported (text-only port)")
                parts.append(p["text"])
            c = "".join(parts)
        if not isinstance(c, str):
            raise HTTPException(400, f"messages[{i}].content: expected a string or a list of text parts")
        out.append({"role": m["role"], "content": c})
    kw = body.get("chat_template_kwargs") or {}
    if not isinstance(kw, dict) or set(kw) - {"enable_thinking"}:
        raise HTTPException(400, "chat_template_kwargs: only enable_thinking is accepted")
    think = kw.get("enable_thinking")
    if think is not None and not isinstance(think, bool):
        raise HTTPException(400, "chat_template_kwargs.enable_thinking: expected a boolean")
    return out, mt, think


def _usage(r):
    return {"prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
            "total_tokens": r["prompt_tokens"] + r["completion_tokens"]}


def _timing(r, t0):
    return {"ttft_s": round(r["ttft_s"], 4), "decode_tokens_per_s": round(r["decode_tok_s"], 3),
            "request_s": round(time.perf_counter() - t0, 4)}


def create_app(model_factory: Optional[Callable] = None) -> FastAPI:
    state = State()
    factory = model_factory or default_model_factory

    @asynccontextmanager
    async def lifespan(_app):
        with ExitStack() as stack:
            try:
                state.model = factory(config_from_env(), stack)
            except Exception as e:  # the server stays up and reports the failure on /health
                state.error = f"{type(e).__name__}: {e}"
            yield

    app = FastAPI(title=MODEL_NAME, lifespan=lifespan)

    def ready():
        if state.model is None:
            raise HTTPException(503, state.error or "model is still starting")
        return state.model

    def run(fn):
        with state.lock:
            try:
                return fn()
            except ValueError as e:
                raise HTTPException(400, str(e)) from None
            except Exception as e:
                raise HTTPException(500, f"inference failed: {type(e).__name__}: {e}") from None

    @app.get("/health")
    def health():
        if state.model is None:
            raise HTTPException(503, state.error or "model is still starting")
        return {"status": "ok", "model": MODEL_NAME}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": MODEL_NAME, "object": "model", "owned_by": "tt-qwen4"}]}

    @app.post("/v1/completions")
    async def completions(request: Request):
        prompt, mt = parse_completion(await request.json())
        m, t0 = ready(), time.perf_counter()
        r = run(lambda: m.complete(prompt, mt))
        return {"id": f"cmpl-{uuid.uuid4().hex}", "object": "text_completion", "created": int(time.time()),
                "model": MODEL_NAME, "choices": [{"index": 0, "text": r["text"], "finish_reason": r["finish_reason"]}],
                "usage": _usage(r), "timing": _timing(r, t0)}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        msgs, mt, think = parse_chat(await request.json())
        m, t0 = ready(), time.perf_counter()
        r = run(lambda: m.chat(msgs, mt, think))
        return {"id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion", "created": int(time.time()),
                "model": MODEL_NAME,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": r["text"]},
                             "finish_reason": r["finish_reason"]}],
                "usage": _usage(r), "timing": _timing(r, t0)}

    return app


app = create_app()
