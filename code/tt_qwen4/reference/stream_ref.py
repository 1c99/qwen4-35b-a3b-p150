"""Layer-streaming fp32 CPU reference for the Qwen4-35B-A3B text decoder.

The bf16 checkpoint (about 114 GB) exceeds host RAM, so the model never sits in memory whole.
Each official `Qwen4MoeTextDecoderLayer` (transformers, pinned commit in REF_ENV.md) is built on the meta device,
filled from memory-mapped safetensors upcast to fp32, run over every sequence, and freed before the next layer.
The 20.5B-parameter hashed n-gram table of the PLE layer is never loaded: a gather module reads only the rows the
sequences hash to.

Each sequence runs as one causal prefill (no cache). Decode-step goldens are positions of a longer sequence: the
gated delta rule's chunked and recurrent forms are the same function, so position t of a prefill is the reference
for decode step t.

Run with the isolated reference venv:
  refenv/bin/python -m tt_qwen4.reference.stream_ref --weights <dir> --prompts <json> --out <dir>
"""

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

from transformers.masking_utils import create_compression_mask
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextDecoderLayer,
    Qwen4MoeTextGatedResidual,
    Qwen4MoeTextRotaryEmbedding,
)

PREFIX = "model.language_model."


class Checkpoint:
    def __init__(self, weights: Path):
        self.weights = weights
        self.index = json.loads((weights / "model.safetensors.index.json").read_text())["weight_map"]
        self._handles = {}

    def _file(self, name):
        fn = self.index[name]
        if fn not in self._handles:
            self._handles[fn] = safe_open(str(self.weights / fn), framework="pt")
        return self._handles[fn]

    def get(self, name, dtype=torch.float32):
        t = self._file(name).get_tensor(name)
        return t.to(dtype) if t.is_floating_point() else t

    def rows(self, name, idx):
        return self._file(name).get_slice(name)[idx]

    def with_prefix(self, prefix):
        return [k for k in self.index if k.startswith(prefix)]


class ShardedRowGather(nn.Module):
    """Stands in for the n-gram nn.Embedding: rows come from the 128 checkpoint shards on demand."""

    def __init__(self, ckpt: Checkpoint, prefix: str):
        super().__init__()
        names = sorted(ckpt.with_prefix(prefix + "shard_"), key=lambda k: int(k[len(prefix) + 6 :].split(".")[0]))
        self.ckpt, self.names = ckpt, names
        self.rows_per_shard = ckpt._file(names[0]).get_slice(names[0]).get_shape()[0]
        self.weight = torch.empty(0)

    def forward(self, ids):
        flat = ids.reshape(-1).tolist()
        out = torch.empty(len(flat), 128, dtype=torch.float32)
        by_shard = {}
        for pos, r in enumerate(flat):
            by_shard.setdefault(r // self.rows_per_shard, []).append((pos, r % self.rows_per_shard))
        for shard, items in by_shard.items():
            local = sorted({r for _, r in items})
            lo, hi = local[0], local[-1] + 1
            if hi - lo <= 4096:
                block = self.ckpt.rows(self.names[shard], slice(lo, hi)).float()
                for pos, r in items:
                    out[pos] = block[r - lo]
            else:
                for pos, r in items:
                    out[pos] = self.ckpt.rows(self.names[shard], slice(r, r + 1))[0].float()
        return out.reshape(*ids.shape, 128)


def text_config(weights: Path):
    cfg = Qwen4MoeConfig.from_pretrained(str(weights)).text_config
    cfg._attn_implementation = "eager"
    if hasattr(cfg, "_experts_implementation"):
        cfg._experts_implementation = "eager"
    cfg.dtype = torch.float32
    return cfg


def load_module(module: nn.Module, ckpt: Checkpoint, prefix: str, skip=()):
    sd = {}
    for k in ckpt.with_prefix(prefix):
        local = k[len(prefix) :]
        if any(local.startswith(s) for s in skip):
            continue
        sd[local] = ckpt.get(k)
    missing, unexpected = module.load_state_dict(sd, strict=False, assign=True)
    missing = [m for m in missing if not any(m.startswith(s) for s in skip)]
    assert not missing and not unexpected, (missing, unexpected)
    for name, buf in module.named_buffers():
        if buf.is_meta:
            raise RuntimeError(f"buffer {name} left on meta")
    return module


def build_layer(cfg, ckpt, i):
    with torch.device("meta"):
        layer = Qwen4MoeTextDecoderLayer(cfg, i)
    prefix = f"{PREFIX}layers.{i}."
    skip = ("ple.ple_embedding.ngram_embedding.",)
    if layer.ple is not None:
        layer.ple.ple_embedding.ngram_embedding = ShardedRowGather(ckpt, prefix + "ple.ple_embedding.ngram_embedding.")
    layer = load_module(layer, ckpt, prefix, skip)
    if layer.ple is not None:
        _check_ple_buffers(layer.ple.ple_embedding, cfg)
    return layer.float().eval()


def _check_ple_buffers(emb, cfg):
    """The checkpoint's hash constants must equal what the official code derives from the config."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import _build_layer_multipliers

    expect = _build_layer_multipliers(emb.unigram_vocab_size, emb.ngram_size, emb.ple_layer_index, emb.seed)
    assert torch.equal(emb.layer_multipliers, expect), "layer_multipliers differ from config-derived values"
    assert torch.equal(emb.ngram_heads_vocab_sizes, torch.tensor(emb.head_vocab_sizes)), "head vocab sizes differ"
    assert torch.equal(emb.ngram_heads_offsets, torch.tensor(emb.head_offsets)), "head offsets differ"


class Recorder:
    """Forward hooks that keep sub-stage tensors of chosen layers."""

    def __init__(self):
        self.store = {}
        self.handles = []

    def attach(self, layer, tag):
        def keep(name, which):
            def hook(_m, args, out):
                t = args[0] if which == "in" else (out[0] if isinstance(out, tuple) else out)
                self.store[f"{tag}.{name}.{which}"] = t.detach().clone()

            return hook

        mixer = layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
        for name, mod in [("mixer", mixer), ("mlp", layer.mlp), ("attn_hc", layer.attn_hyper_connection)]:
            self.handles.append(mod.register_forward_hook(keep(name, "out")))
        self.handles.append(mixer.register_forward_hook(keep("mixer", "in")))
        self.handles.append(layer.mlp.register_forward_hook(keep("mlp", "in")))
        self.handles.append(layer.mlp.gate.register_forward_hook(self._router_hook(tag)))
        if layer.ple is not None:
            self.handles.append(layer.ple.register_forward_hook(keep("ple", "out")))
            self.handles.append(layer.ple.ple_embedding.register_forward_hook(keep("ple_embedding", "out")))
            self.handles.append(layer.ple.ple_embedding.ngram_embedding.register_forward_hook(keep("ngram_ids", "in")))
            self.handles.append(layer.ple.register_forward_hook(keep("ple", "in")))

    def _router_hook(self, tag):
        def hook(_m, _args, out):
            logits, scores, idx = out
            self.store[f"{tag}.router.logits"] = logits.detach().clone()
            self.store[f"{tag}.router.topk_idx"] = idx.detach().clone()
            self.store[f"{tag}.router.topk_w"] = scores.detach().clone()

        return hook

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []


@torch.no_grad()
def run(weights: Path, seqs: list[list[int]], out: Path, stage_layers=(0, 1, 3), keep_layers=None, topk=10,
        full_logits_last=4, num_layers=None):
    cfg = text_config(weights)
    if num_layers is not None:
        cfg.num_hidden_layers = num_layers
    ckpt = Checkpoint(weights)
    out.mkdir(parents=True, exist_ok=True)
    keep_layers = range(cfg.num_hidden_layers) if keep_layers is None else keep_layers
    torch.manual_seed(0)

    rotary = Qwen4MoeTextRotaryEmbedding(cfg)
    embed = ckpt.get(PREFIX + "embed_tokens.weight", torch.bfloat16)
    states, aux = [], []
    for ids in seqs:
        x = torch.tensor([ids])
        emb = embed[x[0]].float().unsqueeze(0)
        pos = torch.arange(len(ids)).view(1, 1, -1).expand(3, 1, -1)
        pe = rotary(emb, pos)
        mask = create_compression_mask(config=cfg, inputs_embeds=emb, attention_mask=None, cache=None)
        states.append(emb.repeat(1, 1, cfg.hc_count))
        aux.append((x, pe, mask))
        torch.save({"input_ids": ids, "embed": emb[0]}, out / f"seq{len(states) - 1}.embed.pt")
    del embed

    timings = []
    for i in range(cfg.num_hidden_layers):
        t0 = time.time()
        layer = build_layer(cfg, ckpt, i)
        t1 = time.time()
        for s, (x, pe, mask) in enumerate(aux):
            rec = Recorder()
            if i in stage_layers:
                rec.attach(layer, f"L{i}")
            states[s] = layer(states[s], position_embeddings=pe, attention_mask=mask, conv_mask=None, cache=None,
                              ple_input_ids=x)
            rec.detach()
            if i in keep_layers:
                torch.save(states[s][0].clone(), out / f"seq{s}.layer{i:02d}.pt")
            if rec.store:
                torch.save({k: v.squeeze(0) if v.dim() > 2 and v.shape[0] == 1 else v for k, v in rec.store.items()},
                           out / f"seq{s}.stages.L{i:02d}.pt")
        del layer
        timings.append((i, round(t1 - t0, 1), round(time.time() - t1, 1)))
        print(f"layer {i:2d} load {t1 - t0:6.1f}s run {time.time() - t1:6.1f}s", flush=True)

    with torch.device("meta"):
        mixer = Qwen4MoeTextGatedResidual(cfg, use_combine=False)
    mixer = load_module(mixer, ckpt, PREFIX + "hyper_connection_mixer.").float()
    lm_head = ckpt.get("lm_head.weight")
    summary = {"layers": cfg.num_hidden_layers, "timings": timings, "seqs": []}
    for s, (x, _, _) in enumerate(aux):
        final = mixer(states[s])[0]
        logits = final @ lm_head.T
        top = logits.topk(topk, dim=-1)
        torch.save({"final": final, "topk_idx": top.indices, "topk_val": top.values,
                    "logits_last": logits[-full_logits_last:].clone()}, out / f"seq{s}.logits.pt")
        summary["seqs"].append({"len": x.shape[1], "argmax": logits.argmax(-1).tolist()})
    (out / "summary.json").write_text(json.dumps(summary))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--seqs", type=Path, required=True, help="json list of token-id lists")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stage-layers", default="0,1,3")
    ap.add_argument("--keep-layers", default="all")
    ap.add_argument("--num-layers", type=int, default=None, help="smoke runs: stop after this many layers")
    a = ap.parse_args()
    seqs = json.loads(a.seqs.read_text())
    keep = None if a.keep_layers == "all" else [int(v) for v in a.keep_layers.split(",") if v]
    torch.set_num_threads(22)
    run(a.weights, seqs, a.out, stage_layers=[int(v) for v in a.stage_layers.split(",") if v], keep_layers=keep,
        num_layers=a.num_layers)


if __name__ == "__main__":
    main()
