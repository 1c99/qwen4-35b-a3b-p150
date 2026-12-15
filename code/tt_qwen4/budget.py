"""Parameter breakdown and one-card memory plan for Qwen4-35B-A3B, computed from the checkpoint's tensor shapes.

The manifest (`tensors.json`) holds the name, dtype and shape of every tensor in the 33 safetensors shards, read
from their headers. Every tensor falls into exactly one category; a tensor that matches none is an error, so the
breakdown always sums to the checkpoint total.

  python -m tt_qwen4.budget packaging/evidence/tensors.json
"""

import json
import math
import re
import sys
from dataclasses import dataclass

# (category, regex). First match wins, so the specific MTP and vision patterns come before the generic ones.
CATEGORIES = [
    ("mtp", r"^mtp\."),
    ("vision", r"^model\.visual\."),
    ("ngram_table", r"\.ple\.ple_embedding\.ngram_embedding\.shard_\d+\.weight$"),
    ("ple_other", r"\.ple\."),
    ("routed_experts", r"\.mlp\.experts\.(gate_up_proj|down_proj)$"),
    ("shared_expert", r"\.mlp\.shared_expert(_gate)?\."),
    ("router", r"\.mlp\.gate\.weight$"),
    ("gdn", r"\.linear_attn\."),
    ("attn_indexer", r"\.self_attn\.indexer\."),
    ("attn", r"\.self_attn\."),
    ("hyper_connections", r"(hyper_connection|hyper_connection_mixer)\."),
    ("embed_tokens", r"embed_tokens\.weight$"),
    ("lm_head", r"^lm_head\.weight$"),
]

# Bytes per parameter of each storage format. Block-float tiles are 32x32 values with one shared 8-bit exponent per
# 16 values: bfp8 = (1024 + 64) / 1024, bfp4 = (512 + 64) / 1024.
BYTES = {"bf16": 2.0, "bfp8": 1088 / 1024, "bfp4": 576 / 1024, "host": 0.0, "dropped": 0.0}

GIB = 1024**3


def numel(shape):
    return math.prod(shape)


def categorize(name):
    for cat, pat in CATEGORIES:
        if re.search(pat, name):
            return cat
    raise KeyError(f"no category for {name}")


def breakdown(manifest):
    """category -> parameter count, plus the per-expert-tensor split the device plan needs."""
    out = {cat: 0 for cat, _ in CATEGORIES}
    for name, meta in manifest.items():
        out[categorize(name)] += numel(meta["shape"])
    gate_up = sum(numel(m["shape"]) for n, m in manifest.items() if re.search(r"layers\.\d+\.mlp\.experts\.gate_up_proj$", n) and not n.startswith("mtp"))
    down = sum(numel(m["shape"]) for n, m in manifest.items() if re.search(r"layers\.\d+\.mlp\.experts\.down_proj$", n) and not n.startswith("mtp"))
    return out, {"experts_gate_up": gate_up, "experts_down": down}


@dataclass(frozen=True)
class Profile:
    name: str
    formats: dict  # category (or experts_gate_up / experts_down) -> key of BYTES


SMALL = ("ple_other", "shared_expert", "gdn", "attn", "hyper_connections")

PROFILES = [
    Profile("bfp4 gate/up, bfp8 down (tt-metal qwen36 default)",
            {"experts_gate_up": "bfp4", "experts_down": "bfp8", "router": "bf16", "lm_head": "bfp8",
             "embed_tokens": "host", "ngram_table": "host", "attn_indexer": "dropped", "mtp": "dropped",
             "vision": "dropped", **{c: "bfp8" for c in SMALL}}),
    Profile("bfp4 experts everywhere",
            {"experts_gate_up": "bfp4", "experts_down": "bfp4", "router": "bf16", "lm_head": "bfp8",
             "embed_tokens": "host", "ngram_table": "host", "attn_indexer": "dropped", "mtp": "dropped",
             "vision": "dropped", **{c: "bfp8" for c in SMALL}}),
    Profile("bfp8 experts everywhere",
            {"experts_gate_up": "bfp8", "experts_down": "bfp8", "router": "bf16", "lm_head": "bfp8",
             "embed_tokens": "host", "ngram_table": "host", "attn_indexer": "dropped", "mtp": "dropped",
             "vision": "dropped", **{c: "bfp8" for c in SMALL}}),
]


def runtime_bytes(cfg, context, kv_format="bf16"):
    """KV cache of the full-attention layers plus the fixed-size recurrent state of the GDN layers."""
    n_full = sum(t == "full_attention" for t in cfg["layer_types"])
    n_lin = len(cfg["layer_types"]) - n_full
    kv = n_full * 2 * cfg["num_key_value_heads"] * cfg["head_dim"] * context * BYTES[kv_format]
    rec = n_lin * cfg["linear_num_value_heads"] * cfg["linear_key_head_dim"] * cfg["linear_value_head_dim"] * 2
    conv_ch = 2 * cfg["linear_num_key_heads"] * cfg["linear_key_head_dim"] + cfg["linear_num_value_heads"] * cfg["linear_value_head_dim"]
    conv = n_lin * 32 * conv_ch * 2 + 32 * cfg["hc_count"] * cfg["hidden_size"] * 2
    return {"kv_cache": kv, "gdn_state": rec + conv}


def plan(manifest, profile, cfg, context, dram_bytes, reserve_bytes):
    cats, experts = breakdown(manifest)
    cats = {k: v for k, v in cats.items() if k != "routed_experts"} | experts
    weights = {k: cats[k] * BYTES[profile.formats[k]] for k in cats}
    run = runtime_bytes(cfg, context)
    total = sum(weights.values()) + sum(run.values()) + reserve_bytes
    return {"profile": profile.name, "context": context, "weights": weights, "runtime": run,
            "reserve": reserve_bytes, "total": total, "dram": dram_bytes, "fits": total <= dram_bytes,
            "headroom": dram_bytes - total}


def main(argv):
    manifest = json.load(open(argv[1]))
    cfg = json.load(open(argv[2]))["text_config"] if len(argv) > 2 else None
    cats, experts = breakdown(manifest)
    total = sum(cats.values())
    print(f"total parameters {total:,} ({total / 1e9:.3f}B)")
    for k, v in sorted(cats.items(), key=lambda kv: -kv[1]):
        print(f"  {k:18s} {v:>15,}  {v / 1e9:7.3f}B  {100 * v / total:5.1f}%")
    print(f"  routed experts = gate_up {experts['experts_gate_up']:,} + down {experts['experts_down']:,}")
    if cfg is None:
        return
    dram = int(argv[3]) if len(argv) > 3 else 32 * GIB
    reserve = int(argv[4]) if len(argv) > 4 else 1 * GIB
    for prof in PROFILES:
        for ctx in (2048, 8192, 32768):
            p = plan(manifest, prof, cfg, ctx, dram, reserve)
            print(f"{p['profile']:52s} ctx {ctx:6d}: weights {sum(p['weights'].values()) / GIB:6.2f} GiB, "
                  f"kv+state {sum(p['runtime'].values()) / GIB:5.2f} GiB, total {p['total'] / GIB:6.2f} GiB of "
                  f"{dram / GIB:.2f} -> {'FITS' if p['fits'] else 'DOES NOT FIT'} ({p['headroom'] / GIB:+.2f} GiB)")


if __name__ == "__main__":
    main(sys.argv)
