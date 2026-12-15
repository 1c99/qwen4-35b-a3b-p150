"""Greedy text generation on the p150: one prefill, then single-token decode steps with on-device state
(DeltaNet recurrent and conv state, attention KV cache, PLE conv history)."""

import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

from .host.checkpoint import Checkpoint
from .host.ngram import NgramHasher, NgramSpec, NgramTable, PleInput


@dataclass
class Generation:
    prompt_ids: list
    tokens: list = field(default_factory=list)
    ttft_s: float = 0.0
    decode_s: list = field(default_factory=list)
    stop: str = "length"

    @property
    def decode_tok_s(self):
        return len(self.decode_s) / sum(self.decode_s) if self.decode_s else 0.0


class Generator:
    def __init__(self, model, ckpt: Checkpoint, trace=False, profile=None):
        from .tt.profiles import PROFILES, resolve

        self.model = model
        self.profile = resolve(profile)
        self.prefill_mode = PROFILES[self.profile]["prefill"]
        self.tracer = None
        if trace:
            from .tt.model import TracedDecode

            self.tracer = TracedDecode(model)
        tc = ckpt.text_config
        ple_layers = model.cfg.ple_layers
        self.ple = None
        if ple_layers:
            spec = NgramSpec.from_text_config(tc, ple_layer_index=0)
            self.ple = PleInput(NgramHasher(spec), NgramTable(ckpt.dir, ple_layers[0]))
        eos = tc["eos_token_id"]
        self.stop_ids = set(eos if isinstance(eos, list) else [eos])
        gen = ckpt.dir / "generation_config.json"
        if gen.exists():
            import json

            e = json.loads(gen.read_text()).get("eos_token_id", [])
            self.stop_ids |= set(e if isinstance(e, list) else [e])

    def reset(self):
        """Start a request: release the decode trace (see TracedDecode) and zero the per-sequence device state."""
        if self.tracer is not None:
            self.tracer.release()
        self.model.reset()
        if self.ple is not None:
            self.ple.reset()

    def step(self, ids, start):
        e = self.ple(ids) if self.ple is not None else None
        if self.tracer is not None and len(ids) == 1:
            return self.tracer.step(ids[0], start, e)
        return self.model.forward(ids, start, e)

    def prefill(self, prompt_ids):
        """Logits after the prompt: one multi-token call (fast) or one decode step per token (accurate)."""
        if self.prefill_mode == "chunk" or len(prompt_ids) == 1:
            return self.step(list(prompt_ids), 0) if len(prompt_ids) > 1 else self.step([prompt_ids[0]], 0)
        for pos, t in enumerate(prompt_ids):
            logits = self.step([t], pos)
        return logits

    def teacher_forced(self, ids, prompt_len=None):
        """Argmax after every prefix of `ids`, fed the way generate() feeds them: the first `prompt_len` tokens (all by
        default) the way this profile feeds a prompt, the rest as single-token decode steps."""
        ids = list(ids)
        n = len(ids) if prompt_len is None else prompt_len
        rows = []
        if self.prefill_mode == "chunk" and n > 1:
            e = self.ple(ids[:n]) if self.ple is not None else None
            rows.append(self.model.forward(ids[:n], 0, e, last_only=False).argmax(-1))
        else:
            n = 0
        rows += [self.step([t], pos)[-1].argmax().reshape(1) for pos, t in enumerate(ids[n:], n)]
        return torch.cat(rows)

    def generate(self, prompt_ids, max_new_tokens=32, on_token=None) -> Generation:
        from .tt.model import MAX_CONTEXT

        prompt_ids = list(prompt_ids)
        if len(prompt_ids) + max_new_tokens > MAX_CONTEXT:
            raise ValueError(f"prompt {len(prompt_ids)} + {max_new_tokens} new tokens > context {MAX_CONTEXT}")
        g = Generation(prompt_ids)
        self.reset()
        t0 = time.perf_counter()
        tok = int(self.prefill(prompt_ids)[-1].argmax())
        g.ttft_s = time.perf_counter() - t0
        pos = len(prompt_ids)
        while True:
            g.tokens.append(tok)
            if on_token:
                on_token(tok)
            if tok in self.stop_ids:
                g.stop = "stop"
                break
            if len(g.tokens) >= max_new_tokens:
                break
            t = time.perf_counter()
            tok = int(self.step([tok], pos)[-1].argmax())
            g.decode_s.append(time.perf_counter() - t)
            pos += 1
        return g


def load(weights_dir, mesh, cache_root=None, trace=False, profile=None, precision=None):
    from .tt import precision as prec
    from .tt.model import Qwen4Text

    ckpt = Checkpoint(Path(weights_dir))
    model = Qwen4Text(mesh, ckpt, cache_root)
    prec.apply(model, prec.SHIPPED if precision is None else precision)
    return Generator(model, ckpt, trace=trace, profile=profile)
