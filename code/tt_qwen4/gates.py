"""Frozen accuracy gates (from the first green device run) and their evaluation.

Layer gates are teacher-forced: each decoder layer gets the fp32 reference's input to that layer, so a failure
names one layer. Model gates run the whole 40-layer stack. Missing evidence fails a gate: a layer run must hold
layers 0-39, each with a prefill and exactly DECODE_STEPS decode steps, and n-gram ids equal to the official hash; a
model run must hold the chained residual of all 40 layers, 9 next-token rows and the greedy agreement score.

  python -m tt_qwen4.gates layers <layer_gates.json>      # exit 1 on any failure
  python -m tt_qwen4.gates model <model_eval.json> <score.json>
  python -m tt_qwen4.gates control <layer_gates.json>      # exit 1 unless the control trips its target
"""

import json
import math
import sys

LAYERS = 40
DECODE_STEPS = 4
NEXT_TOKEN_ROWS = 9
ATTENTION_LAYERS = frozenset(range(3, LAYERS, 4))

# seq0: 108 tokens = 104 prefill + 4 decode steps.
LAYER = {"pcc_min": 0.995, "nrmse_max": 0.10}
# Scope: frozen from one run (gate split, the prompt as one chunked prefill, the fast profile's path), greedy
# agreement over 8 prompts x 32 tokens.
MODEL = {"next_token_top1_min": 7, "next_token_in_top5_min": 9, "chain_final_pcc_min": 0.97, "agreement_min": 0.85}

# Negative control -> (layers whose gates it must trip, whether the n-gram ids must differ). no_rope only changes
# the attention layers.
CONTROLS = {
    "silu_gate": ({0}, False),
    "stock_softplus": ({0}, False),
    "no_inject": ({0}, False),
    "no_ple": ({1}, False),
    "ngram_shift": ({1}, True),
    "no_rope": (ATTENTION_LAYERS, False),
}


def _bad(v, lo=None, hi=None):
    return v is None or (isinstance(v, float) and math.isnan(v)) or (lo is not None and v < lo) or (hi is not None and v > hi)


def _layer_fails(res):
    """[(layer, message)] for every gate a recorded layer misses."""
    fails = []
    for li, r in sorted(res["layers"].items(), key=lambda kv: int(kv[0])):
        runs = [("prefill", r["prefill"])] + [(f"decode{j}", s["out"]) for j, s in enumerate(r["decode"])]
        for name, st in runs:
            if _bad(st["pcc"], lo=LAYER["pcc_min"]):
                fails.append((int(li), f"layer {li} {name} pcc {st['pcc']} < {LAYER['pcc_min']}"))
            if _bad(st["nrmse"], hi=LAYER["nrmse_max"]):
                fails.append((int(li), f"layer {li} {name} nrmse {st['nrmse']} > {LAYER['nrmse_max']}"))
    return fails


def check_layers(res):
    fails = []
    if res.get("ngram_ids_equal") is not True:
        fails.append(f"n-gram ids not equal to the official hash ({res.get('ngram_ids_equal')})")
    layers = res.get("layers", {})
    missing = sorted(set(range(LAYERS)) - {int(k) for k in layers})
    if missing:
        fails.append(f"layers missing: {missing}")
    for li, r in layers.items():
        if "prefill" not in r:
            fails.append(f"layer {li} has no prefill")
        if len(r.get("decode", [])) != DECODE_STEPS:
            fails.append(f"layer {li} has {len(r.get('decode', []))} decode steps, not {DECODE_STEPS}")
    if fails:
        return fails
    return [m for _, m in _layer_fails(res)]


def check_control(res):
    """Problems with a negative-control run; empty when the control trips the gates it targets."""
    name = res.get("control")
    if name not in CONTROLS:
        return [f"unknown control {name!r}"]
    layers, ngram_differs = CONTROLS[name]
    problems = []
    if ngram_differs and res.get("ngram_ids_equal") is not False:
        problems.append(f"{name}: n-gram ids did not differ")
    if not any(li in layers for li, _ in _layer_fails(res)):
        problems.append(f"{name}: no gate tripped on its target layers {sorted(layers)}")
    return problems


def check_model(ev, score):
    fails = []
    nt = ev.get("next_token", [])
    if len(nt) != NEXT_TOKEN_ROWS:
        fails.append(f"{len(nt)} next-token rows, not {NEXT_TOKEN_ROWS}")
    top1, top5 = sum(n["top1"] for n in nt), sum(n["in_top5"] for n in nt)
    if top1 < MODEL["next_token_top1_min"]:
        fails.append(f"next-token top-1 {top1}/{len(nt)} < {MODEL['next_token_top1_min']}")
    if top5 < MODEL["next_token_in_top5_min"]:
        fails.append(f"next-token in top-5 {top5}/{len(nt)} < {MODEL['next_token_in_top5_min']}")
    chain = ev.get("chain_seq0") or []
    if len(chain) != LAYERS:
        fails.append(f"chain_seq0 holds {len(chain)} layers, not {LAYERS}")
    elif _bad(chain[-1]["pcc"], lo=MODEL["chain_final_pcc_min"]):
        fails.append(f"chained final-layer pcc {chain[-1]['pcc']} < {MODEL['chain_final_pcc_min']}")
    if score is None:
        fails.append("no greedy agreement score")
    elif _bad(score.get("agreement"), lo=MODEL["agreement_min"]):
        fails.append(f"greedy agreement {score.get('agreement')} < {MODEL['agreement_min']}")
    return fails


def main(argv):
    kind, path = argv[1], argv[2]
    res = json.load(open(path))
    if kind == "control":
        problems = check_control(res)
        for p in problems:
            print("CONTROL", p)
        print("CONTROL TRIPPED ITS TARGET" if not problems else "CONTROL DID NOT TRIP ITS TARGET", res.get("control"))
        return 1 if problems else 0
    if kind == "model":
        fails = check_model(res, json.load(open(argv[3])) if len(argv) > 3 else None)
    else:
        fails = check_layers(res)
    for f in fails:
        print("FAIL", f)
    print("PASS" if not fails else f"{len(fails)} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
