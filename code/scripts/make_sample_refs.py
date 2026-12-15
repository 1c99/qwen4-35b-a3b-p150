"""Write code/tt_qwen4/samples/<split>_<n>.reference.json from the fp32 reference runs.

Each file holds one prompt, the fp32 top-5 next tokens after it, a continuation (the device's greedy tokens from
the first green p150 run), and the fp32 argmax after every prefix of prompt + continuation. The e2e device test
checks the device against these without running the CPU reference.

  python code/scripts/make_sample_refs.py --goldens G --eval-stem runs/eval_v2 --score-root goldens --out code/tt_qwen4/samples
"""

import argparse
import json
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goldens", type=Path, required=True, help="gate goldens dir; held-out is <dir>-heldout")
    ap.add_argument("--eval-stem", type=Path, required=True)
    ap.add_argument("--score-root", type=Path, required=True, help="dir holding score_<eval>.<profile>.<split>/")
    ap.add_argument("--profile", default="accurate")
    ap.add_argument("--meta", type=Path, required=True, help="json with weights_revision and transformers_commit")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    meta = json.loads(a.meta.read_text())
    for split in ("gate", "heldout"):
        g = a.goldens if split == "gate" else a.goldens.with_name(a.goldens.name + "-heldout")
        ev = json.loads(a.eval_stem.with_name(f"{a.eval_stem.name}.{a.profile}.{split}.json").read_text())
        score_dir = a.score_root / f"score_{a.eval_stem.name}.{a.profile}.{split}"
        rows = json.loads((score_dir / "summary.json").read_text())["seqs"]
        for gen, row in zip(ev["generations"], rows):
            s = gen["seq"]
            ids, cont = gen["prompt"], gen["tokens"]
            top5 = torch.load(g / f"seq{s}.logits.pt")["topk_idx"][-1][:5].tolist()
            argmax = row["argmax"]
            assert len(argmax) == len(ids) + len(cont), (len(argmax), len(ids), len(cont))
            ref = {"split": split, "seq": s, "prompt_ids": ids, "fp32_top5_next": top5, "continuation": cont,
                   "fp32_argmax_after_prefix": argmax[len(ids) - 1: len(ids) - 1 + len(cont)],
                   "continuation_source": f"device greedy tokens, first green p150 run, profile {a.profile}",
                   **meta}
            (a.out / f"{split}_{s}.reference.json").write_text(json.dumps(ref) + "\n")
    print(sorted(p.name for p in a.out.glob("*.reference.json")))


if __name__ == "__main__":
    main()
