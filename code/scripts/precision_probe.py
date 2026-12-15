"""Which precision knob moves the next-token logits toward fp32: one model load, every variant on the same prompts.

Each variant is a set of knobs from tt_qwen4.tt.precision.KNOBS. For every variant, profile and split the script
records the next-token top-1 / top-5 hits against the stored fp32 reference and the logits PCC at the last prompt
position, so a knob is judged by the gate metric and by a continuous one.

  python code/scripts/precision_probe.py --weights W --goldens G --cache C --variants base,head,all --out probe.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tt_qwen4.metrics import pcc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--goldens", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--variants", required=True, help="comma list; each is base or knobs joined by +")
    ap.add_argument("--profiles", default="accurate,fast")
    ap.add_argument("--splits", default="gate,heldout")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    from tt_qwen4 import runtime
    from tt_qwen4.tt import precision
    from tt_qwen4.tt.device import open_p150
    from tt_qwen4.tt.profiles import PROFILES

    splits = {s: json.loads(((a.goldens if s == "gate" else a.goldens.with_name(a.goldens.name + "-heldout"))
                             / "seqs.json").read_text()) for s in a.splits.split(",")}
    refs = {s: [torch.load((a.goldens if s == "gate" else a.goldens.with_name(a.goldens.name + "-heldout"))
                           / f"seq{i}.logits.pt") for i in range(len(seqs))] for s, seqs in splits.items()}
    res = {"variants": {}}
    with open_p150(trace_region_size=512 * 1024 * 1024) as mesh:
        gen = runtime.load(a.weights, mesh, a.cache, trace=True, precision=())
        for variant in a.variants.split(","):
            knobs = () if variant == "base" else tuple(variant.split("+"))
            precision.apply(gen.model, knobs)
            out = res["variants"][variant] = {}
            for profile in a.profiles.split(","):
                gen.profile, gen.prefill_mode = profile, PROFILES[profile]["prefill"]
                for split, seqs in splits.items():
                    t0 = time.time()
                    rows = []
                    for s, ids in enumerate(seqs):
                        gen.reset()
                        logits = gen.prefill(ids)[-1]
                        ref = refs[split][s]
                        top = ref["topk_idx"][-1].tolist()
                        am = int(logits.argmax())
                        rl = ref["logits_last"][-1]
                        rows.append({"seq": s, "device": am, "ref_top5": top[:5], "top1": am == top[0],
                                     "in_top5": am in top[:5], "logit_pcc": round(pcc(logits, rl), 6),
                                     "ref_margin": round(float(rl[top[0]] - rl[top[1]]), 4),
                                     "dev_margin": round(float(logits[top[0]] - logits[am]), 4)})
                    out[f"{profile}.{split}"] = {"top1": sum(r["top1"] for r in rows),
                                                 "in_top5": sum(r["in_top5"] for r in rows),
                                                 "mean_logit_pcc": round(sum(r["logit_pcc"] for r in rows) / len(rows), 6),
                                                 "s": round(time.time() - t0, 1), "rows": rows}
                    print(variant, profile, split, out[f"{profile}.{split}"]["top1"], "/", len(rows),
                          out[f"{profile}.{split}"]["mean_logit_pcc"], flush=True)
            a.out.write_text(json.dumps(res, indent=1))
        if gen.tracer is not None:
            gen.tracer.release()


if __name__ == "__main__":
    main()
