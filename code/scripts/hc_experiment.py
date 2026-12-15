"""Experiment: the hyper-connection block (GatedResidual) with fewer ttnn ops. The per-stream RMSNorm and the
stream mean run on a [1, S, 4, 2048] view instead of four slices. Compares output, top-level op count and time
with the shipped version on layer 0's attention hyper-connection, for one decode token.

  python code/scripts/hc_experiment.py --weights W --cache C
"""

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--reps", type=int, default=200)
    a = ap.parse_args()

    import ttnn

    from tt_qwen4.host.checkpoint import TEXT, Checkpoint
    from tt_qwen4.metrics import pcc
    from tt_qwen4.tt.device import open_p150
    from tt_qwen4.tt.model import Ctx, GatedResidual, TextConfig

    ck = Checkpoint(a.weights)
    cfg = TextConfig.from_hf(ck.text_config)
    h, n = cfg.hidden, cfg.hc

    def fused_call(self, x):
        ctx = self.ctx
        S = x.shape[-2]
        v = ttnn.reshape(x, [1, S, n, h])
        normed = ttnn.multiply(ttnn.rms_norm(v, epsilon=cfg.eps, compute_kernel_config=ctx.ckc), self.norm_w4)
        flat = ttnn.reshape(normed, [1, 1, S, n * h])
        mix = ttnn.silu(ttnn.multiply(ctx.linear(flat, self.down), self.inv_n))
        mix = ttnn.sigmoid(ctx.linear(mix, self.up))
        prod = ttnn.multiply(ttnn.reshape(mix, [1, S, n, h]), normed)
        mixed = ttnn.reshape(ttnn.mean(prod, dim=-2, keepdim=True), [1, 1, S, h])
        inj = ttnn.multiply(ttnn.sigmoid(ttnn.multiply(ctx.linear(flat, self.inject), self.inv_n)), 2.0)
        return mixed, inj

    with open_p150() as mesh:
        ctx = Ctx(mesh, cfg)
        st = ck.sub(f"{TEXT}layers.0.")
        hc = GatedResidual(ctx, st, "attn_hyper_connection.")
        w = (1.0 + st["attn_hyper_connection.hc_norm.weight"].float()).reshape(1, 1, n, h)
        hc.norm_w4 = ttnn.from_torch(w.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh)
        x_t = torch.randn(1, 1, 1, n * h) * 0.05
        x = ttnn.from_torch(x_t.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh)
        res = {}
        for name, fn in (("shipped", GatedResidual.__call__), ("fused", fused_call)):
            out = fn(hc, x)
            ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
            fn(hc, x)
            g = ttnn.graph.end_graph_capture()
            ops = [nd for nd in g if nd.get("node_type") == "function_start"]
            ttnn.synchronize_device(mesh)
            t = time.perf_counter()
            for _ in range(a.reps):
                fn(hc, x)
            ttnn.synchronize_device(mesh)
            res[name] = (ttnn.to_torch(out[0]).float().flatten(), ttnn.to_torch(out[1]).float().flatten()[:n], len(ops),
                         (time.perf_counter() - t) / a.reps * 1e3)
        for name, (m, i, ops, ms) in res.items():
            print(f"{name:8s} ops {ops:3d}  eager {ms:.3f} ms/call")
        print("mixed pcc", pcc(res["fused"][0], res["shipped"][0]), "max abs", float((res["fused"][0] - res["shipped"][0]).abs().max()))
        print("inject equal", torch.equal(res["fused"][1], res["shipped"][1]))


if __name__ == "__main__":
    main()
