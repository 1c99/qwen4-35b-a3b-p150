"""Traced decode vs eager decode on the p150: same prompts, same greedy tokens, logits compared bit for bit.
Also times both paths (warm: the first request of each run is excluded from the timing).

  python code/scripts/trace_check.py --weights W --goldens G --cache C --new-tokens 32 --out trace.json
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
    ap.add_argument("--goldens", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--new-tokens", type=int, default=32)
    ap.add_argument("--trace-region", type=int, default=512 * 1024 * 1024)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    from tt_qwen4 import runtime
    from tt_qwen4.tt.device import dram_report, open_p150

    seqs = json.loads((a.goldens / "seqs.json").read_text())[1:]
    res = {"new_tokens": a.new_tokens, "prompts": len(seqs)}
    with open_p150(trace_region_size=a.trace_region) as mesh:
        gen = runtime.load(a.weights, mesh, a.cache, trace=False)

        def run(label):
            logs, toks, times = [], [], []
            for ids in seqs:
                gen.reset()
                t0 = time.perf_counter()
                lg = [gen.step(ids, 0)[-1]]
                ttft = time.perf_counter() - t0
                tok, pos, steps = int(lg[-1].argmax()), len(ids), []
                seq = [tok]
                for _ in range(a.new_tokens - 1):
                    t = time.perf_counter()
                    lg.append(gen.step([tok], pos)[-1])
                    steps.append(time.perf_counter() - t)
                    tok, pos = int(lg[-1].argmax()), pos + 1
                    seq.append(tok)
                logs.append(torch.stack(lg))
                toks.append(seq)
                times.append({"ttft_s": ttft, "decode_s": steps})
            return logs, toks, times

        e_logs, e_toks, e_times = run("eager")
        from tt_qwen4.tt.model import TracedDecode

        gen.tracer = TracedDecode(gen.model)
        t_logs, t_toks, t_times = run("trace")
        res["dram"] = dram_report(mesh)
        gen.tracer.release()

    def rate(times, skip_first):
        steps = [s for t in times[1 if skip_first else 0:] for s in t["decode_s"]]
        return len(steps) / sum(steps), sorted(steps)[len(steps) // 2]

    res["tokens_equal"] = e_toks == t_toks
    res["logits_bitwise_equal_per_prompt"] = [bool(torch.equal(x, y)) for x, y in zip(e_logs, t_logs)]
    res["logits_max_abs_diff"] = max(float((x - y).abs().max()) for x, y in zip(e_logs, t_logs))
    res["eager_decode_tok_s"], res["eager_median_step_s"] = rate(e_times, True)
    res["trace_decode_tok_s"], res["trace_median_step_s"] = rate(t_times, True)
    res["ttft_s"] = [round(t["ttft_s"], 4) for t in t_times]
    res["prompt_tokens"] = [len(s) for s in seqs]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "dram"}))


if __name__ == "__main__":
    main()
