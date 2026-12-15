"""Full 40-layer model on the p150 against the layer-streaming fp32 reference.

1. Chained residual PCC after every layer for seq0 (device output feeds the next layer, no teacher forcing).
2. Next-token check on every golden sequence: device prefill logits at the last position vs the reference top-k.
3. Greedy generation of N tokens per prompt, with TTFT and decode tokens/s. The generated sequences are written out
   so the reference can score them (score_generations.py): agreement = share of steps where the device token is
   the reference argmax given the same prefix.

  python code/scripts/model_eval.py --weights W --goldens G --cache C --new-tokens 32 --out result.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tt_qwen4.metrics import nrmse, pcc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--goldens", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--new-tokens", type=int, default=32)
    ap.add_argument("--skip-chain", action="store_true")
    ap.add_argument("--profiles", default="accurate,fast")
    ap.add_argument("--splits", default="gate", help="comma list of gate,heldout (heldout reads <goldens>-heldout)")
    ap.add_argument("--trace", type=int, default=1)
    ap.add_argument("--trace-region", type=int, default=512 * 1024 * 1024)
    ap.add_argument("--out", type=Path, required=True, help="output stem: <out>.<profile>.<split>.json")
    a = ap.parse_args()

    from tt_qwen4 import runtime
    from tt_qwen4.tt.device import dram_report, open_p150

    with open_p150(trace_region_size=a.trace_region if a.trace else 0) as mesh:
        t0 = time.time()
        gen = runtime.load(a.weights, mesh, a.cache, trace=bool(a.trace))
        load_s = round(time.time() - t0, 1)
        print("loaded", load_s, dram_report(mesh), flush=True)
        for split in a.splits.split(","):
            goldens = a.goldens if split == "gate" else a.goldens.with_name(a.goldens.name + "-heldout")
            for profile in a.profiles.split(","):
                from tt_qwen4.tt.profiles import PROFILES

                gen.profile, gen.prefill_mode = profile, PROFILES[profile]["prefill"]
                res = {"split": split, "profile": profile, "trace": bool(a.trace), "load_s": load_s,
                       "precision": list(gen.model.precision), "dram": dram_report(mesh)}
                evaluate(gen, goldens, a, res, chain=not a.skip_chain and split == "gate" and profile == "fast")
                out = a.out.with_name(f"{a.out.name}.{profile}.{split}.json")
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(res, indent=1))
        if gen.tracer is not None:
            gen.tracer.release()


def evaluate(gen, goldens, a, res, chain):
    model = gen.model
    seqs = json.loads((goldens / "seqs.json").read_text())
    res["seqs"] = len(seqs)
    if chain:
        gen.reset()
        keep = []
        ids = seqs[0]
        e = gen.ple(ids) if gen.ple else None
        model.forward(ids, 0, e, upto=len(model.layers) - 1, keep=keep)
        chain = []
        for i, x in enumerate(keep):
            ref = torch.load(goldens / f"seq0.layer{i:02d}.pt")
            chain.append({"layer": i, "pcc": round(pcc(x, ref), 6), "nrmse": round(nrmse(x, ref), 6)})
        res["chain_seq0"] = chain
        print("chain last", chain[-1], flush=True)

    nxt = []
    for s, ids in enumerate(seqs):
        gen.reset()
        logits = gen.prefill(ids)[-1]
        ref = torch.load(goldens / f"seq{s}.logits.pt")
        top = ref["topk_idx"][-1].tolist()
        am = int(logits.argmax())
        nxt.append({"seq": s, "device": am, "ref_top5": top[:5], "top1": am == top[0], "in_top5": am in top[:5],
                    "logit_pcc": round(pcc(logits, ref["logits_last"][-1]), 6)})
    res["next_token"] = nxt
    print("next-token top1", sum(n["top1"] for n in nxt), "/", len(nxt), flush=True)

    gens = []
    for s, ids in enumerate(seqs[1:], start=1):
        g = gen.generate(ids, a.new_tokens)
        gens.append({"seq": s, "prompt": ids, "tokens": g.tokens, "ttft_s": round(g.ttft_s, 4),
                     "decode_tok_s": round(g.decode_tok_s, 3), "decode_steps": len(g.decode_s), "stop": g.stop})
        print(s, gens[-1]["ttft_s"], gens[-1]["decode_tok_s"], flush=True)
    res["generations"] = gens


if __name__ == "__main__":
    main()
