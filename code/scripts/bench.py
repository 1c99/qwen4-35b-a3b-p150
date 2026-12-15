"""Speed rows on the p150: traced and eager decode steps, time to first token by prompt length for both profiles.
Writes one JSON line per row (warm; p50 and p90 over N).

  python code/scripts/bench.py --weights W --cache C --out packaging/evidence/speed/p150_bench.jsonl
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--decode-steps", type=int, default=64)
    ap.add_argument("--ttft-reps", type=int, default=5)
    ap.add_argument("--fast-lengths", default="16,128,512,1024,1984")
    ap.add_argument("--accurate-lengths", default="16,128")
    ap.add_argument("--precision", default=None,
                    help="precision knobs joined by + (tt_qwen4.tt.precision.KNOBS), 'base' for none; default shipped")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    knobs = None if a.precision is None else () if a.precision == "base" else tuple(a.precision.split("+"))

    from tt_qwen4 import runtime
    from tt_qwen4.tt.device import open_p150
    from tt_qwen4.tt.profiles import PROFILES

    rows = []
    with open_p150(trace_region_size=512 * 1024 * 1024) as mesh:
        gen = runtime.load(a.weights, mesh, a.cache, trace=True, precision=knobs)
        base = list(range(1000, 1000 + 2048))

        def emit(**row):
            row["precision"] = list(gen.model.precision)
            rows.append(row)
            print(json.dumps(row), flush=True)

        def decode_rows(label, traced):
            tracer = gen.tracer
            if not traced:
                gen.tracer = None
            gen.profile, gen.prefill_mode = "fast", "chunk"
            gen.reset()
            tok, pos = int(gen.prefill(base[:16])[-1].argmax()), 16
            for _ in range(3):
                tok, pos = int(gen.step([tok], pos)[-1].argmax()), pos + 1
            times = []
            for _ in range(a.decode_steps):
                t = time.perf_counter()
                tok = int(gen.step([tok], pos)[-1].argmax())
                times.append(time.perf_counter() - t)
                pos += 1
            gen.tracer = tracer
            p50 = pct(times, 0.5)
            emit(path=label, p50_ms=round(1e3 * p50, 2), p90_ms=round(1e3 * pct(times, 0.9), 2),
                 tok_s=round(1 / p50, 2), n=len(times))

        decode_rows("decode step, traced (host inputs + execute_trace + logits readback + argmax)", True)
        gen.profile, gen.prefill_mode = "fast", "chunk"
        firsts = []
        for _ in range(a.ttft_reps):
            gen.reset()
            tok = int(gen.prefill(base[:16])[-1].argmax())
            t = time.perf_counter()
            gen.step([tok], 16)
            firsts.append(time.perf_counter() - t)
        emit(path="first decode step of a request (eager step + trace capture)", p50_ms=round(1e3 * pct(firsts, 0.5), 1),
             p90_ms=round(1e3 * pct(firsts, 0.9), 1), n=len(firsts))
        decode_rows("decode step, eager (same work, op by op)", False)
        for profile, lengths in (("fast", a.fast_lengths), ("accurate", a.accurate_lengths)):
            gen.profile, gen.prefill_mode = profile, PROFILES[profile]["prefill"]
            for n in [int(v) for v in lengths.split(",") if v]:
                times = []
                for r in range(a.ttft_reps + 1):
                    gen.reset()
                    t = time.perf_counter()
                    gen.prefill(base[:n])[-1].argmax()
                    if r:
                        times.append(time.perf_counter() - t)
                p50 = pct(times, 0.5)
                emit(path=f"time to first token, {profile} profile", prompt_tokens=n, p50_ms=round(1e3 * p50, 1),
                     p90_ms=round(1e3 * pct(times, 0.9), 1), prompt_tok_s=round(n / p50, 1), n=len(times))
        gen.reset()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    main()
