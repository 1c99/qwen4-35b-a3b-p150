"""Read-only access to the Qwen4 safetensors checkpoint, one tensor at a time (memory-mapped, no full load)."""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import torch
from safetensors import safe_open

TEXT = "model.language_model."


def cache_key(weights_dir) -> str:
    """The checkpoint's name in the ttnn tensor cache: the commit of a Hugging Face snapshot directory, else a hash of
    its config.json and safetensors index."""
    d = Path(weights_dir).resolve()
    if d.parent.name == "snapshots":
        return d.name
    h = hashlib.sha256()
    for name in ("config.json", "model.safetensors.index.json"):
        h.update((d / name).read_bytes())
    return "local-" + h.hexdigest()[:16]


class Checkpoint:
    def __init__(self, weights_dir):
        self.dir = Path(weights_dir)
        self.index = json.loads((self.dir / "model.safetensors.index.json").read_text())["weight_map"]
        self.config = json.loads((self.dir / "config.json").read_text())
        self.text_config = self.config["text_config"]
        self._open = {}

    def get(self, name) -> torch.Tensor:
        fn = self.index[name]
        if fn not in self._open:
            self._open[fn] = safe_open(str(self.dir / fn), framework="pt")
        return self._open[fn].get_tensor(name)

    def sub(self, prefix) -> "LazyState":
        return LazyState(self, prefix)


class LazyState(Mapping):
    """Mapping view of every tensor under `prefix`, keys relative to it, loaded on access."""

    def __init__(self, ckpt: Checkpoint, prefix: str):
        self.ckpt, self.prefix = ckpt, prefix
        self.keys_ = [k[len(prefix):] for k in ckpt.index if k.startswith(prefix)]

    def __getitem__(self, key):
        if key not in self.keys_:
            raise KeyError(key)
        return self.ckpt.get(self.prefix + key)

    def __iter__(self):
        return iter(self.keys_)

    def __len__(self):
        return len(self.keys_)


def gdn_state(layer: LazyState, cfg) -> dict:
    """HF linear_attn tensors -> the key layout tt-metal's qwen36 GDN loader expects (fused qkv, split conv)."""
    kd = cfg["linear_num_key_heads"] * cfg["linear_key_head_dim"]
    conv = layer["linear_attn.conv1d.weight"]
    out = {
        "qkv_proj.weight": layer["linear_attn.in_proj_qkv.weight"],
        "q_conv.weight": conv[:kd],
        "k_conv.weight": conv[kd:2 * kd],
        "v_conv.weight": conv[2 * kd:],
    }
    for k in ("in_proj_a.weight", "in_proj_b.weight", "in_proj_z.weight", "out_proj.weight", "A_log", "dt_bias",
              "norm.weight"):
        out[k] = layer["linear_attn." + k]
    return out
