"""Score device greedy generations with the fp32 reference in one layer-streaming pass.

For each prompt + device continuation, the reference argmax at position p - 1 is the token an fp32 greedy decoder
would emit after the device's prefix. Agreement = share of generated tokens equal to it; the first mismatch is the
step where an fp32 decoder would have diverged.

  refenv/bin/python -m tt_qwen4.reference.score_generations --weights W --eval model_eval.json --out score.json
"""

import argparse
import json
from pathlib import Path

import torch


def score(gens, argmax_rows):
    out = []
    for g, am in zip(gens, argmax_rows):
        n = len(g["prompt"])
        ref_next = am[n - 1 : n - 1 + len(g["tokens"])]
        match = [int(a == b) for a, b in zip(g["tokens"], ref_next)]
        first = next((i for i, m in enumerate(match) if not m), None)
        out.append({"seq": g["seq"], "generated": len(match), "agree": sum(match), "first_mismatch": first})
    total = sum(o["generated"] for o in out)
    return {"per_prompt": out, "agreement": sum(o["agree"] for o in out) / total if total else None,
            "exact_prompts": sum(o["first_mismatch"] is None for o in out), "prompts": len(out)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    gens = json.loads(a.eval.read_text())["generations"]
    seqs = [g["prompt"] + g["tokens"] for g in gens]
    from .stream_ref import run

    torch.set_num_threads(22)
    summary = run(a.weights, seqs, a.work, stage_layers=(), keep_layers=[])
    result = score(gens, [s["argmax"] for s in summary["seqs"]])
    a.out.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "per_prompt"}))


if __name__ == "__main__":
    main()
