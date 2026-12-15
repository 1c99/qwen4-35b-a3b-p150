"""Freeze code/tt_qwen4/tests/test_e2e_device.gates.json from the first green run of test_e2e_device.py.

value_at_freeze is the worse of the two profiles. Thresholds sit one prompt below it for the next-token metrics
(1/8 with 8 prompts per split) and 0.03 below it for teacher-forced agreement. Refuses to overwrite an existing
gates file: frozen gates are never loosened.

  python packaging/freeze_e2e_gates.py packaging/evidence/p150/e2e.fast.json packaging/evidence/p150/e2e.accurate.json
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "code" / "tt_qwen4" / "tests" / "test_e2e_device.gates.json"
MARGIN = {"next_token_top1": None, "next_token_in_top5": None, "tf_agreement": 0.03}
SPLIT_KEY = {"gate": "gate", "heldout": "heldout"}


def _rel(p):
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else p.name


def main(paths, out=OUT):
    if out.exists():
        sys.exit(f"{out} exists; frozen gates are not rewritten")
    runs = {Path(p).name.split(".")[1]: (p, json.loads(Path(p).read_text())) for p in paths}
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    gates = {}
    for split in ("gate", "heldout"):
        for metric, margin in MARGIN.items():
            by = {prof: r[split][metric] for prof, (_, r) in runs.items()}
            worst = min(by.values())
            n = next(iter(runs.values()))[1][split]["prompts"]
            step = margin if margin is not None else 1.0 / n
            gates[f"{SPLIT_KEY[split]}.{metric}"] = {
                "threshold": round(max(0.0, worst - step), 4), "direction": "min", "metric": metric,
                "value_at_freeze": worst, "frozen_at": stamp, "by_profile": by,
                "source": {prof: _rel(p) for prof, (p, _) in runs.items()}}
    doc = {"version": 1,
           "note": ("Frozen at the first green p150a run of test_e2e_device.py (packaging/freeze_e2e_gates.py): the "
                    "worse of the two profiles, threshold one prompt below it for next-token metrics and 0.03 below "
                    "it for teacher-forced agreement. Never loosened."),
           "gates": gates}
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print(out)


if __name__ == "__main__":
    main(sys.argv[1:])
