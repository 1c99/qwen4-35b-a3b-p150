"""Per-layer p150 gates against the layer-streaming fp32 reference, teacher-forced: layer i gets the reference's
input to layer i, so each number measures one layer. For every layer: a prefill over the first S - D tokens, then
D single-token decode steps through the recurrent / KV-cache / PLE-history paths, each compared with the reference
residual at that position.

  python code/scripts/layer_gates.py --weights W --goldens G --layers 0,1,3 --out result.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tt_qwen4.host.checkpoint import Checkpoint, cache_key  # noqa: E402
from tt_qwen4.metrics import nrmse, pcc  # noqa: E402
from tt_qwen4.host.ngram import NgramHasher, NgramSpec, NgramTable  # noqa: E402


def stats(test, ref):
    return {"pcc": round(pcc(test, ref), 6), "nrmse": round(nrmse(test, ref), 6)}


STAGES = {"mixer_in": "attn_hc.out", "mixer_out": "mixer.out", "mlp_in": "mlp.in", "mlp_out": "mlp.out"}


def stage_stats(rec, ref, tag, rows, x_in):
    import ttnn

    n = rows.stop - rows.start
    out = {k: stats(ttnn.to_torch(rec[k]).float().reshape(n, -1), ref[f"{tag}.{v}"][rows]) for k, v in STAGES.items()}
    if "ple" in rec:
        delta = ttnn.to_torch(rec["ple"]).float().reshape(n, -1) - x_in[rows].to(torch.bfloat16).float()
        out["ple_delta"] = stats(delta, ref[f"{tag}.ple.out"][rows])
    return out


def _ctl_silu_gate(m):
    import ttnn

    gdn_ops = m._gdn_ops

    @__import__("contextlib").contextmanager
    def silu_gate():
        with m_orig_ops():
            gdn_ops.rms_norm_gated_ttnn = lambda x, gate, weight, eps=1e-5, memory_config=None: ttnn.multiply(
                ttnn.rms_norm(x, weight=weight, epsilon=eps), ttnn.silu(gate))
            yield

    m_orig_ops = m.qwen4_gdn_ops
    m.qwen4_gdn_ops = silu_gate


def _ctl_stock_softplus(m):
    m.SOFTPLUS_TAIL = -1e30


def _ctl_no_inject(m):
    def combine(self, x, y, inj):
        import ttnn

        return ttnn.add(x, self.ctx.repeat_streams(y))

    m.GatedResidual.combine = combine


# name -> (patch applied to tt_qwen4.tt.model, per-run options)
CONTROLS = {
    "silu_gate": (_ctl_silu_gate, {}),
    "stock_softplus": (_ctl_stock_softplus, {}),
    "no_inject": (_ctl_no_inject, {}),
    "no_ple": (None, {"no_ple": True}),
    "ngram_shift": (None, {"ngram_shift": True}),
    "no_rope": (None, {"no_rope": True}),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--goldens", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--layers", default="0,1,3")
    ap.add_argument("--seq", type=int, default=0)
    ap.add_argument("--decode", type=int, default=4, help="trailing tokens run as single-token decode steps")
    ap.add_argument("--control", default=None, choices=sorted(CONTROLS), help="negative control: must fail a gate")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    import ttnn

    from tt_qwen4.tt.device import open_p150
    from tt_qwen4.tt.model import Ctx, DecoderLayer, TextConfig

    import tt_qwen4.tt.model as model_mod

    patch, opts = CONTROLS[a.control] if a.control else (None, {})
    if patch:
        patch(model_mod)
    ckpt = Checkpoint(a.weights)
    cfg = TextConfig.from_hf(ckpt.text_config)
    g = a.goldens
    ids = torch.load(g / f"seq{a.seq}.embed.pt")["input_ids"]
    S, D = len(ids), a.decode
    P = S - D
    embed = torch.load(g / f"seq{a.seq}.embed.pt")["embed"]
    from tt_qwen4.tt import precision

    results = {"seq": a.seq, "tokens": S, "prefill": P, "decode": D, "control": a.control,
               "precision": list(precision.SHIPPED), "layers": {}}

    hasher = NgramHasher(NgramSpec.from_text_config(ckpt.text_config))
    ple_rows = None
    if cfg.ple_layers:
        table = NgramTable(a.weights, cfg.ple_layers[0])
        ngram_ids = hasher.ids(ids)
        if opts.get("ngram_shift"):
            ngram_ids = hasher.ids([hasher.spec.eos] + list(ids[:-1]))
        ple_rows = table.gather(ngram_ids).flatten(-2)
        st = g / f"seq{a.seq}.stages.L{cfg.ple_layers[0]:02d}.pt"
        if st.exists():
            ref = torch.load(st)
            results["ngram_ids_equal"] = bool(torch.equal(ngram_ids, ref[f"L{cfg.ple_layers[0]}.ngram_ids.in"].reshape(ngram_ids.shape)))
            results["ple_rows"] = stats(ple_rows, ref[f"L{cfg.ple_layers[0]}.ple_embedding.out"])

    from tt_qwen4.tt.model import MAX_CONTEXT

    with open_p150() as mesh:
        ctx = Ctx(mesh, cfg)
        ctx.experts_hifi4 = "experts" in precision.SHIPPED
        from models.demos.blackhole.qwen36.tt.rope import compute_rope_freqs

        cos_all, sin_all = compute_rope_freqs(cfg.rope_dim, MAX_CONTEXT, cfg.rope_theta)

        def up(t):
            return ttnn.from_torch(t.to(torch.bfloat16).reshape(1, 1, *t.shape[-2:]), dtype=ttnn.bfloat16,
                                   layout=ttnn.TILE_LAYOUT, device=mesh)

        if opts.get("no_rope"):
            cos_all, sin_all = torch.ones_like(cos_all), torch.zeros_like(sin_all)

        def rope(s, n):
            mk = lambda t: ttnn.from_torch(t[s:s + n].unsqueeze(0).to(torch.bfloat16), dtype=ttnn.bfloat16,
                                           layout=ttnn.TILE_LAYOUT, device=mesh)
            return mk(cos_all), mk(sin_all)

        for i in [int(v) for v in a.layers.split(",")]:
            t0 = time.time()
            layer = DecoderLayer(ctx, ckpt, i, a.cache / cache_key(a.weights) if a.cache else None)
            precision.apply_layers([layer], precision.SHIPPED, {})  # as runtime.load sets the served model
            attn_pre = attn_dec = None
            if layer.kind != "linear_attention":  # the shipped paged-KV path, as in Qwen4Text
                from tt_qwen4.tt.model import BLOCK

                nb = MAX_CONTEXT // BLOCK
                shape = [nb, cfg.kv_heads, BLOCK, cfg.head_dim]
                layer.mixer.set_paged_kv_cache(*(ttnn.zeros(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                                             device=mesh) for _ in range(2)))
                rows = lambda t: ttnn.from_torch(t.to(torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                                 device=mesh)
                page_table = rows(torch.arange(nb).reshape(1, -1))
                attn_pre = {"page_table": page_table, "chunk_start_idx": 0,
                            "chunk_page_table": rows(torch.arange(-(-P // BLOCK)).reshape(1, -1))}
                attn_dec = lambda t: {"position_tensor": rows(torch.tensor([t])), "page_table": page_table}
            if opts.get("no_ple"):
                layer.ple = None
            load_s = time.time() - t0
            x_in = embed.repeat(1, cfg.hc) if i == 0 else torch.load(g / f"seq{a.seq}.layer{i - 1:02d}.pt")
            x_ref = torch.load(g / f"seq{a.seq}.layer{i:02d}.pt")
            e = ple_rows if (layer.ple is not None or opts.get("no_ple")) else None
            e = e if layer.ple is not None else None

            layer.reset()
            rec = {}
            cos, sin = rope(0, P)
            t1 = time.time()
            out = layer(up(x_in[:P]), cos, sin, ple_e=up(e[:P]) if e is not None else None, record=rec, attn=attn_pre)
            pre = ttnn.to_torch(out).float().reshape(P, -1)
            prefill_s = time.time() - t1
            r = {"load_s": round(load_s, 1), "prefill_s": round(prefill_s, 2), "prefill": stats(pre, x_ref[:P])}
            st_path = g / f"seq{a.seq}.stages.L{i:02d}.pt"
            ref = torch.load(st_path) if st_path.exists() else None
            if ref is not None:
                r["stages"] = stage_stats(rec, ref, f"L{i}", slice(0, P), x_in)
            steps = []
            for t in range(P, S):
                cos, sin = rope(t, 1)
                rec = {}
                o = layer(up(x_in[t:t + 1]), cos, sin, ple_e=up(e[t:t + 1]) if e is not None else None, record=rec,
                          attn=attn_dec(t) if attn_dec else None)
                step = {"out": stats(ttnn.to_torch(o).float().reshape(1, -1), x_ref[t:t + 1])}
                if ref is not None:
                    step.update(stage_stats(rec, ref, f"L{i}", slice(t, t + 1), x_in))
                steps.append(step)
            r["decode"] = steps
            results["layers"][i] = r
            print(i, json.dumps(r), flush=True)
            del layer

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
