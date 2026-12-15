"""Count the device operations (graph nodes named *DeviceOperation) of one single-token decode step, per
decoder-layer kind, with ttnn graph capture, and extrapolate to the whole 40-layer step. Decode is bound by per-op cost, not by weight bandwidth (about
3 GB read per token), so the op count is the number to move.

  python code/scripts/profile_summary.py --weights W --cache C --out ops.json
"""

import argparse
import collections
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def top_level_ops(graph, ttnn):
    """Under fast runtime mode each top-level operation records one function_start node and no sub-graph."""
    names = [n.get("params", {}).get("name", "?") for n in graph if n.get("node_type") == "function_start"]
    return collections.Counter(names)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    import ttnn

    from tt_qwen4.host.checkpoint import Checkpoint, cache_key
    from tt_qwen4.tt.device import open_p150
    from tt_qwen4.tt.model import Ctx, DecoderLayer, TextConfig
    from models.demos.blackhole.qwen36.tt.rope import compute_rope_freqs

    ck = Checkpoint(a.weights)
    cfg = TextConfig.from_hf(ck.text_config)
    kinds = {}
    for i, t in enumerate(cfg.layer_types):
        kind = ("ple+" if i in cfg.ple_layers else "") + t
        kinds.setdefault(kind, []).append(i)
    res = {"layers_per_kind": {k: len(v) for k, v in kinds.items()}, "ops_per_kind": {}}
    with open_p150() as mesh:
        ctx = Ctx(mesh, cfg)
        cos, sin = compute_rope_freqs(cfg.rope_dim, 64, cfg.rope_theta)
        up = lambda t: ttnn.from_torch(t.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh)
        x = up(torch.randn(1, 1, 1, cfg.hc * cfg.hidden) * 0.05)
        e = up(torch.randn(1, 1, 1, 2048) * 0.05)
        c, s = up(cos[:1].unsqueeze(0)), up(sin[:1].unsqueeze(0))
        for kind, idx in kinds.items():
            layer = DecoderLayer(ctx, ck, idx[0], a.cache / cache_key(a.weights) if a.cache else None)
            layer.reset()
            layer(x, c, s, ple_e=e)  # compile outside the capture
            ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
            layer(x, c, s, ple_e=e)
            graph = ttnn.graph.end_graph_capture()
            ops = top_level_ops(graph, ttnn)
            dev = sum(c for name, c in ops.items() if name.endswith("DeviceOperation"))
            res["ops_per_kind"][kind] = {"device_ops": dev, "graph_nodes": sum(ops.values()), "by_op": dict(ops.most_common())}
            del layer
    res["device_ops_per_step_layers"] = sum(res["ops_per_kind"][k]["device_ops"] * n
                                            for k, n in res["layers_per_kind"].items())
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v["device_ops"] for k, v in res["ops_per_kind"].items()}), res["device_ops_per_step_layers"])


if __name__ == "__main__":
    main()
