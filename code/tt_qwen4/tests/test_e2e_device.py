"""End-to-end device test: the full 40-layer model on one p150 against stored fp32 reference results.

For every sample (samples/<split>_<n>.reference.json) and profile:
  next_token_top1     device argmax after the prompt == fp32 argmax
  next_token_in_top5  device argmax after the prompt is in the fp32 top 5
  tf_agreement        prompt + stored continuation teacher-forced: share of steps where the device argmax equals the
                      fp32 argmax after the same prefix

Teacher forcing differs from generate(): the device reads the stored continuation (the first green run's greedy
tokens), not its own previous outputs, so one early miss does not change the later prefixes. The feeding path is the
one generate() uses: the prompt as this profile feeds it (one chunked prefill for fast, decode steps for accurate),
then the continuation as single-token traced decode steps, so both profiles exercise TracedDecode.
The split aggregates are checked against test_e2e_device.gates.json (frozen at the first green run, never loosened)
and written to e2e.<profile>.json at the repo root.

  QWEN4_WEIGHTS=<dir> QWEN4_CACHE=<dir> pytest -m device code/tt_qwen4/tests/test_e2e_device.py
"""

import json
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.device

HERE = Path(__file__).resolve().parent
SAMPLES = HERE.parent / "samples"
GATES = HERE / "test_e2e_device.gates.json"
ROOT = HERE.parents[2]


def split_metrics(gen, refs):
    out = {}
    for split in sorted({r["split"] for r in refs}):
        top1 = top5 = agree = steps = 0
        rs = [r for r in refs if r["split"] == split]
        for r in rs:
            ids, cont = r["prompt_ids"], r["continuation"]
            gen.reset()
            n = len(ids)
            rows = gen.teacher_forced(ids + cont[:-1], prompt_len=n)
            first = int(rows[n - 1])
            top1 += first == r["fp32_top5_next"][0]
            top5 += first in r["fp32_top5_next"]
            dev = [int(v) for v in rows[n - 1:n - 1 + len(cont)]]
            agree += sum(d == f for d, f in zip(dev, r["fp32_argmax_after_prefix"]))
            steps += len(cont)
        out[split] = {"next_token_top1": top1 / len(rs), "next_token_in_top5": top5 / len(rs),
                      "tf_agreement": agree / steps, "prompts": len(rs), "steps": steps}
    return out


@pytest.fixture(scope="module")
def generator():
    weights = os.environ.get("QWEN4_WEIGHTS")
    if not weights:
        pytest.skip("QWEN4_WEIGHTS not set")
    from tt_qwen4 import runtime
    from tt_qwen4.tt.device import open_p150

    with open_p150(trace_region_size=512 * 1024 * 1024) as mesh:
        gen = runtime.load(weights, mesh, os.environ.get("QWEN4_CACHE"), trace=True)
        yield gen
        gen.tracer.release()


@pytest.mark.parametrize("profile", ["accurate", "fast"])
def test_e2e_against_fp32(generator, profile):
    from tt_qwen4.tt.profiles import PROFILES

    generator.profile, generator.prefill_mode = profile, PROFILES[profile]["prefill"]
    refs = [json.loads(p.read_text()) for p in sorted(SAMPLES.glob("*.reference.json"))]
    assert refs, "no samples/*.reference.json"
    m = split_metrics(generator, refs)
    (ROOT / f"e2e.{profile}.json").write_text(json.dumps(m, indent=1))
    gates = json.loads(GATES.read_text())["gates"]
    fails = []
    for key, g in gates.items():
        split, metric = key.split(".", 1)
        v = m[split][metric]
        if (v < g["threshold"]) if g["direction"] == "min" else (v > g["threshold"]):
            fails.append(f"{key} {v:.4f} vs {g['direction']} {g['threshold']}")
    assert not fails, fails
