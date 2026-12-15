"""Chunked prefill against one-shot prefill on the p150: a 108-token prompt as one call and as chunks of 64
(2 chunks), then 300 and 1000-token prompts in 128-token chunks followed by 8 greedy decode steps. Prints logits PCC,
argmax agreement and timings.

  python code/scripts/chunk_check.py --weights W --cache C
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--goldens", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import tt_qwen4.tt.model as M
    from tt_qwen4 import runtime
    from tt_qwen4.metrics import pcc
    from tt_qwen4.tt.device import open_p150

    ids = json.loads((a.goldens / "seqs.json").read_text())[0]
    res = {}
    with open_p150(trace_region_size=512 * 1024 * 1024) as mesh:
        gen = runtime.load(a.weights, mesh, a.cache, trace=True, profile="fast")
        gen.reset()
        gen.teacher_forced(ids)
        gen.reset()
        e = gen.ple(ids)
        one = gen.model.forward(ids, 0, e, last_only=False)
        M.PREFILL_CHUNK = 64
        gen.reset()
        e = gen.ple(ids)
        two = gen.model.forward(ids, 0, e, last_only=False)
        M.PREFILL_CHUNK = 128
        ref = torch.load(a.goldens / "seq0.logits.pt")
        res["108_one_vs_two_chunks_logits_pcc"] = pcc(one, two)
        res["108_argmax_equal_share"] = float((one.argmax(-1) == two.argmax(-1)).float().mean())
        res["108_two_chunks_vs_fp32_last_logits_pcc"] = pcc(two[-1], ref["logits_last"][-1])
        res["108_one_chunk_vs_fp32_last_logits_pcc"] = pcc(one[-1], ref["logits_last"][-1])
        for n in (300, 1000):
            prompt = (ids * 20)[:n]
            gen.reset()
            t = time.perf_counter()
            tok = int(gen.prefill(prompt)[-1].argmax())
            ttft = time.perf_counter() - t
            toks = [tok]
            for k in range(8):
                toks.append(int(gen.step([toks[-1]], n + k)[-1].argmax()))
            res[f"{n}_tokens"] = {"ttft_s": ttft, "tokens": toks}
        gen.reset()
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
