"""Evidence for the DeltaNet softplus fix (`tt_qwen4.tt.model.qwen4_gdn_ops`).

1. ttnn.softplus (stock, and with the exp tail below SOFTPLUS_TAIL) against torch softplus on a grid of inputs (p150).
2. The decay inputs a + dt_bias of layer 0 (a = in_proj_a of the fp32 reference's mixer input), as a histogram.
3. exp(A_log), the decay rate, per DeltaNet layer.

  python code/scripts/softplus_probe.py --weights W --goldens G --out softplus_probe.json
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tt_qwen4.host.checkpoint import TEXT, Checkpoint  # noqa: E402

EDGES = [-12.0, -8.0, -7.0, -6.0, -5.5, -5.0, -4.0, -2.0, 0.0, 2.0, 4.0, 12.0]


def device_softplus(grid):
    import ttnn

    import tt_qwen4.tt.model as m
    from tt_qwen4.tt.device import open_p150

    with open_p150() as mesh:
        x = ttnn.from_torch(grid.reshape(1, 1, 1, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh)
        stock = ttnn.to_torch(ttnn.softplus(x)).float().reshape(-1)
        with m.qwen4_gdn_ops():
            tail = ttnn.to_torch(ttnn.softplus(x)).float().reshape(-1)
    return stock, tail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--goldens", type=Path, required=True)
    ap.add_argument("--seqs", type=int, default=9)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    grid = torch.arange(-10.0, 2.01, 0.25).to(torch.bfloat16).float()
    ref = F.softplus(grid)
    stock, tail = device_softplus(grid)
    zero = grid[stock == 0]
    out = {"softplus": {
        "x": grid.tolist(), "torch": [round(v, 6) for v in ref.tolist()],
        "ttnn_stock": [round(v, 6) for v in stock.tolist()], "ttnn_exp_tail": [round(v, 6) for v in tail.tolist()],
        "stock_zero_max_x": float(zero.max()) if len(zero) else None,
        "stock_nonzero_min_x": float(grid[stock != 0].min()),
        "exp_tail_max_rel_err_below_-5": float(((tail - ref).abs() / ref)[grid < -5].max()),
    }}

    ck = Checkpoint(a.weights)
    tc = ck.text_config
    pre = f"{TEXT}layers.0.linear_attn."
    w_a, dt_bias = ck.get(pre + "in_proj_a.weight").float(), ck.get(pre + "dt_bias").float()
    per_seq = []
    for s in range(a.seqs):
        st = torch.load(a.goldens / f"seq{s}.stages.L00.pt")
        per_seq.append(st["L0.attn_hc.out"].float() @ w_a.T + dt_bias)
    for name, x in [("seq0", per_seq[0]), (f"seqs0-{a.seqs - 1}", torch.cat(per_seq))]:
        x = x.reshape(-1)
        out[f"layer0_decay_input_{name}"] = {
            "values": x.numel(), "min": round(float(x.min()), 4), "max": round(float(x.max()), 4),
            "share_below": {str(t): round(float((x < t).float().mean()), 4) for t in (-8.0, -6.0, -5.5, -5.0)},
            "histogram": {"edges": EDGES, "counts": torch.histogram(x.clamp(EDGES[0], EDGES[-1]),
                                                                    torch.tensor(EDGES)).hist.int().tolist()},
        }
    rates = {}
    for i, t in enumerate(tc["layer_types"]):
        if t == "linear_attention":
            rates[i] = round(float(ck.get(f"{TEXT}layers.{i}.linear_attn.A_log").float().exp().max()), 3)
    out["max_exp_A_log"] = {"layer0": rates[0], "all_deltanet_layers": max(rates.values()), "per_layer": rates}
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out["softplus"].items() if k not in ("x", "torch", "ttnn_stock", "ttnn_exp_tail")}))
    print(json.dumps({k: v for k, v in out.items() if k != "softplus"})[:2000])


if __name__ == "__main__":
    main()
