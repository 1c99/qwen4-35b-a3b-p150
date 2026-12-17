"""Qwen4 adapter of cleanroom_v2.py: the gate and held-out prompts of test_e2e_device.py, with its three metrics.

The prompts are rebuilt on the reference host from samples/prompts.json (gate: raw text) and samples/heldout_chat.json
(held-out: chat questions in the checkpoint's template, thinking off), as tt_qwen4/reference/make_seqs.py builds them.

ref_fp32 is the official Qwen4 text decoder (transformers at the commit of reference/REF_ENV.md, run in that
environment) in float32, layer-streamed as reference/stream_ref.py streams it (each decoder layer built from the
memory-mapped checkpoint just before it runs over every prompt; the hashed n-gram table read row by row), because the
checkpoint does not fit in host RAM. It decodes each prompt greedily for up to CONT tokens or a stop id, one full causal
pass per step; the last pass, over the prompt and the continuation without its last token, gives the teacher-forced
argmax after every prefix and the top 5 after the prompt. ref_bf16 is the same streamed model after
`model.to(torch.bfloat16)` (every layer, the n-gram rows it gathers, the embedding, the rotary buffers, the final mixer
and the LM head), one teacher-forced pass over the prompt and the ref_fp32 continuation. The device is the generator
of test_e2e_device.py, teacher-forced over the same tokens in each profile's feeding path.

Metrics, of each output against ref_fp32, as test_e2e_device.py `split_metrics` aggregates them over a split:
next_token_top1 (argmax after the prompt equals the ref_fp32 one), next_token_in_top5 (it is in the ref_fp32 top 5) and
tf_agreement (the share of continuation steps whose argmax equals the ref_fp32 argmax after the same prefix).
"""

from __future__ import annotations

import atexit
import json
import os
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch

from tt_qwen4._vendor.tt_med_common import gates_v2, refmanifest  # noqa: F401  (used by cleanroom_v2.py)

PORT = "qwen4-35b-a3b-p150"
PROFILES = ("accurate", "fast")
SPLITS = ("gate", "heldout")
METRICS = {s: ("next_token_top1", "next_token_in_top5", "tf_agreement") for s in SPLITS}
CONT = 32  # the continuation length of the v1 samples
TOPK = 16
ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DIR = ROOT / "code" / "tt_qwen4" / "samples"
CACHE = ROOT / "eval" / "cache" / "v2"


def weights() -> Path:
    w = os.environ.get("QWEN4_WEIGHTS")
    if not w:
        raise RuntimeError("set QWEN4_WEIGHTS to the Qwen/Qwen4-35B-A3B checkpoint directory")
    return Path(w)


@dataclass(frozen=True)
class Split:
    name: str
    prompts: tuple[tuple[int, ...], ...]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(f"{self.name}_{k + 1}" for k in range(len(self.prompts)))

    def describe(self) -> dict:
        return {"n": len(self.prompts), "max_continuation": CONT,
                "prompts": [{"name": n, "tokens": len(p), "ids_sha256": refmanifest.tensor_sha256(torch.tensor(p))}
                            for n, p in zip(self.names, self.prompts)]}


@lru_cache(maxsize=None)
def load_split(split: str) -> Split:
    """make_seqs.py's prompts without its seq0 (the layer-gate passage)."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(weights() / "tokenizer-compat" / "tokenizer.json"))
    if split == "gate":
        texts = json.loads((SAMPLE_DIR / "prompts.json").read_text())
    else:
        from tt_qwen4.api import _template

        tpl = _template((weights() / "tokenizer-compat" / "chat_template.jinja").read_text())
        texts = [tpl.render(messages=[{"role": "user", "content": q}], add_generation_prompt=True,
                            enable_thinking=False, tools=None)
                 for q in json.loads((SAMPLE_DIR / "heldout_chat.json").read_text())]
    return Split(split, tuple(tuple(tok.encode(t, add_special_tokens=False).ids) for t in texts))


@lru_cache(maxsize=1)
def stop_ids() -> frozenset[int]:
    """The generator's stop ids (runtime.Generator): the config's and generation_config's eos_token_id."""
    out = set()
    for name, key in (("config.json", "text_config"), ("generation_config.json", None)):
        p = weights() / name
        if p.is_file():
            cfg = json.loads(p.read_text())
            e = (cfg.get(key) or cfg).get("eos_token_id", []) if key else cfg.get("eos_token_id", [])
            out |= set(e if isinstance(e, list) else [e])
    return frozenset(out)


class _CastRows(torch.nn.Module):
    """The n-gram row gather of stream_ref.py, returning rows in the model's dtype (the table is bfloat16, so the cast
    of a float32 upcast is exact)."""

    def __init__(self, gather, dtype):
        super().__init__()
        self.gather, self.dtype = gather, dtype
        self.weight = gather.weight  # the upstream module reads the table's device from it

    def forward(self, ids):
        return self.gather(ids).to(self.dtype)


@torch.no_grad()
def streamed_pass(seqs: list[list[int]], dtype: torch.dtype) -> list[torch.Tensor]:
    """Logits [len, vocab] (float32) of every sequence, one causal pass with the layers streamed in `dtype`."""
    from tt_qwen4.reference import stream_ref as sr
    from transformers.masking_utils import create_compression_mask
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextGatedResidual,
        Qwen4MoeTextRotaryEmbedding,
    )

    cfg, ckpt = sr.text_config(weights()), sr.Checkpoint(weights())
    rotary = Qwen4MoeTextRotaryEmbedding(cfg).to(dtype)
    embed = ckpt.get(sr.PREFIX + "embed_tokens.weight", torch.bfloat16)
    states, aux = [], []
    for ids in seqs:
        x = torch.tensor([ids])
        emb = embed[x[0]].to(dtype).unsqueeze(0)
        pos = torch.arange(len(ids)).view(1, 1, -1).expand(3, 1, -1)
        mask = create_compression_mask(config=cfg, inputs_embeds=emb, attention_mask=None, cache=None)
        states.append(emb.repeat(1, 1, cfg.hc_count))
        aux.append((x, rotary(emb, pos), mask))
    del embed
    for i in range(cfg.num_hidden_layers):
        layer = sr.build_layer(cfg, ckpt, i)
        if dtype != torch.float32:
            layer.to(dtype)
            if layer.ple is not None:
                emb_mod = layer.ple.ple_embedding
                emb_mod.ngram_embedding = _CastRows(emb_mod.ngram_embedding, dtype)
        for s, (x, pe, mask) in enumerate(aux):
            states[s] = layer(states[s], position_embeddings=pe, attention_mask=mask, conv_mask=None, cache=None,
                              ple_input_ids=x)
        del layer
    with torch.device("meta"):
        mixer = Qwen4MoeTextGatedResidual(cfg, use_combine=False)
    mixer = sr.load_module(mixer, ckpt, sr.PREFIX + "hyper_connection_mixer.").to(dtype)
    lm_head = ckpt.get("lm_head.weight", dtype)
    return [(mixer(st)[0] @ lm_head.T).float().reshape(len(x[0]), -1) for st, (x, _, _) in zip(states, aux)]


def _record(logits: torch.Tensor, n: int, cont: list[int]) -> dict[str, torch.Tensor]:
    rows = logits[n - 1:n - 1 + len(cont)]
    return {"continuation": torch.tensor(cont, dtype=torch.float32), "tf_argmax": rows.argmax(-1).float(),
            "top5": logits[n - 1].topk(5).indices.float(), "tf_top_logits": rows.topk(TOPK, dim=-1).values}


def _fp32_all() -> dict[str, dict[str, torch.Tensor]]:
    """Greedy ref_fp32 continuations of every prompt of every split, one full streamed pass per step."""
    jobs = [(split, k, list(p)) for split in SPLITS for k, p in enumerate(load_split(split).prompts)]
    cont = {j[:2]: [] for j in jobs}
    out = {split: {} for split in SPLITS}
    active = list(jobs)
    while active:
        logits = streamed_pass([p + cont[(s, k)] for s, k, p in active], torch.float32)
        still = []
        for (s, k, p), lg in zip(active, logits):
            c = cont[(s, k)]
            c.append(int(lg[-1].argmax()))
            if c[-1] in stop_ids() or len(c) >= CONT:
                out[s] |= {f"{k}.{name}": t for name, t in _record(lg, len(p), c).items()}
            else:
                still.append((s, k, p))
        active = still
        print(f"greedy step {max(len(c) for c in cont.values())}: {len(active)} prompts still decoding", flush=True)
    return out


def _fp32(split: str) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    path = CACHE / f"{split}.fp32.safetensors"
    if not path.is_file():
        raise FileNotFoundError(f"{path}: ref_fp32 of {split} first (refs runs fp32 before bf16)")
    return load_file(str(path))


def reference(dtype: torch.dtype):
    done: dict[str, dict[str, torch.Tensor]] = {}

    def run(s: Split) -> dict[str, torch.Tensor]:
        if dtype == torch.float32:
            if not done:
                done.update(_fp32_all())
            return done[s.name]
        fp32 = _fp32(s.name)
        conts = [fp32[f"{k}.continuation"].long().tolist() for k in range(len(s.prompts))]
        logits = streamed_pass([list(p) + c[:-1] for p, c in zip(s.prompts, conts)], dtype)
        out = {}
        for k, (p, c, lg) in enumerate(zip(s.prompts, conts, logits)):
            out |= {f"{k}.{name}": t for name, t in _record(lg, len(p), c).items()}
        return out
    return run


_DEVICE: dict = {}


def _generator():
    """One open card and generator for every profile, as test_e2e_device.py keeps them (precision does not depend on
    the profile; only the prompt's feeding path does)."""
    if "gen" not in _DEVICE:
        from tt_qwen4 import runtime
        from tt_qwen4.tt.device import open_p150

        stack = ExitStack()
        atexit.register(stack.close)
        mesh = stack.enter_context(open_p150(trace_region_size=512 * 1024 * 1024))
        gen = runtime.load(str(weights()), mesh, os.environ.get("QWEN4_CACHE"), trace=True)
        stack.callback(gen.tracer.release)
        _DEVICE["gen"] = gen
    return _DEVICE["gen"]


@contextmanager
def device(profile: str):
    from tt_qwen4.tt.profiles import PROFILES as ROWS

    gen = _generator()
    gen.profile, gen.prefill_mode = profile, ROWS[profile]["prefill"]

    def run(s: Split) -> dict[str, torch.Tensor]:
        fp32, out = _fp32(s.name), {}
        for k, p in enumerate(s.prompts):
            cont = fp32[f"{k}.continuation"].long().tolist()
            gen.reset()
            rows = gen.teacher_forced(list(p) + cont[:-1], prompt_len=len(p))
            out[f"{k}.tf_argmax"] = rows[len(p) - 1:len(p) - 1 + len(cont)].float()
        return out
    yield run


def metrics(out: dict, ref: dict, s: Split) -> dict[str, float]:
    top1 = top5 = agree = steps = 0
    for k in range(len(s.prompts)):
        got, want = out[f"{k}.tf_argmax"].long().tolist(), ref[f"{k}.tf_argmax"].long().tolist()
        five = ref[f"{k}.top5"].long().tolist()
        top1 += got[0] == five[0]
        top5 += got[0] in five
        agree += sum(d == f for d, f in zip(got, want))
        steps += len(want)
    n = len(s.prompts)
    return {"next_token_top1": top1 / n, "next_token_in_top5": top5 / n, "tf_agreement": agree / steps}
