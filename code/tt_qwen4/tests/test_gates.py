import json
from pathlib import Path

import pytest

from tt_qwen4 import gates

EVIDENCE = Path(__file__).resolve().parents[3] / "packaging" / "evidence" / "p150"
WAVEFIVE = EVIDENCE / "wavefive-r7-9700x"


def earlier_run(name):
    """Evidence the gates were frozen from. The public release does not ship it."""
    path = EVIDENCE / name
    if not path.exists():
        pytest.skip(f"{name}: freeze evidence, not shipped in the public release")
    return json.loads(path.read_text())


def stat(pcc=0.999, nrmse=0.05):
    return {"pcc": pcc, "nrmse": nrmse}


def layer_result(pcc=0.999, nrmse=0.05, ngram=True, layers=range(40), decode=4):
    layer = {"prefill": stat(pcc, nrmse), "decode": [{"out": stat(pcc, nrmse)} for _ in range(decode)]}
    return {"ngram_ids_equal": ngram, "layers": {str(i): layer for i in layers}}


def test_layer_gates_pass_and_fail():
    assert gates.check_layers(layer_result()) == []
    assert gates.check_layers(layer_result(pcc=0.99))
    assert gates.check_layers(layer_result(nrmse=0.2))
    assert gates.check_layers(layer_result(ngram=False))


def test_nan_fails_instead_of_passing():
    assert gates.check_layers(layer_result(pcc=float("nan")))
    assert gates.check_layers(layer_result(nrmse=float("nan")))


def test_layer_gates_fail_on_missing_evidence():
    assert gates.check_layers(layer_result(layers=range(39)))
    assert gates.check_layers(layer_result(decode=3))
    assert gates.check_layers(layer_result(decode=5))
    assert gates.check_layers(layer_result(ngram=None))
    res = layer_result()
    del res["ngram_ids_equal"]
    assert gates.check_layers(res)
    res = layer_result()
    res["layers"]["7"] = {"decode": res["layers"]["7"]["decode"]}
    assert gates.check_layers(res)


def model_eval(top1=8, top5=9, chain=0.98):
    nt = [{"top1": i < top1, "in_top5": i < top5} for i in range(9)]
    return {"next_token": nt, "chain_seq0": [{"pcc": 0.99}] * 39 + [{"pcc": chain}]}


def test_model_gates():
    assert gates.check_model(model_eval(), {"agreement": 0.9}) == []
    assert gates.check_model(model_eval(), {"agreement": 0.8})
    assert gates.check_model(model_eval(chain=0.9), {"agreement": 0.9})
    assert gates.check_model(model_eval(top1=6), {"agreement": 0.9})
    assert gates.check_model(model_eval(top5=8), {"agreement": 0.9})


def test_model_gates_fail_on_missing_evidence():
    ev = model_eval()
    assert gates.check_model(ev, None)
    assert gates.check_model({"next_token": ev["next_token"]}, {"agreement": 0.9})
    assert gates.check_model({**ev, "chain_seq0": ev["chain_seq0"][:39]}, {"agreement": 0.9})
    assert gates.check_model({**ev, "next_token": ev["next_token"][:8]}, {"agreement": 0.9})


def test_model_main_requires_the_score_file(tmp_path):
    p = tmp_path / "ev.json"
    p.write_text(json.dumps(model_eval()))
    assert gates.main(["gates", "model", str(p)]) == 1


def control(name, failing_layer, ngram=True):
    res = layer_result(layers=[0, 1, 23], ngram=ngram)
    res["control"] = name
    res["layers"][str(failing_layer)] = {"prefill": stat(0.9, 0.5), "decode": [{"out": stat()}] * 4}
    return res


def test_control_must_trip_its_target():
    assert gates.check_control(control("silu_gate", 0)) == []
    assert gates.check_control(control("silu_gate", 23))
    assert gates.check_control(control("no_rope", 23)) == []
    assert gates.check_control(control("no_rope", 0))
    assert gates.check_control(control("ngram_shift", 1, ngram=False)) == []
    assert gates.check_control(control("ngram_shift", 1))
    assert gates.check_control({**control("silu_gate", 0), "control": "unknown"})


@pytest.mark.parametrize("name, ok", [
    ("control_silu_gate.json", True), ("control_stock_softplus.json", True), ("control_no_inject.json", True),
    ("control_no_ple.json", True), ("control_ngram_shift.json", True), ("control_no_rope_v2.json", True),
    ("control_no_rope_all.json", True), ("control_no_rope.json", False),
])
def test_committed_controls(name, ok):
    assert (gates.check_control(earlier_run(name)) == []) is ok


def test_committed_layer_gates_pass():
    assert gates.check_layers(earlier_run("gates_v2.json")) == []


def test_committed_model_gate_run_passes_and_heldout_accurate_misses_top1():
    ev = earlier_run
    assert gates.check_model(ev("eval_v1.json"), ev("score_v1.json")) == []
    assert gates.check_model(ev("eval_v3.fast.gate.json"), ev("score_eval_v3.fast.gate.json")) == []
    fails = gates.check_model(ev("eval_v3.accurate.heldout.json"), ev("score_eval_v3.accurate.heldout.json"))
    assert "next-token top-1 6/9 < 7" in fails


def wavefive(name):
    return json.loads((WAVEFIVE / name).read_text())


@pytest.mark.parametrize("name", ["silu_gate", "stock_softplus", "no_inject", "no_ple", "ngram_shift", "no_rope"])
def test_wavefive_controls_trip_their_target(name):
    assert gates.check_control(wavefive(f"control_{name}.json")) == []


def test_wavefive_layer_gates_pass():
    assert gates.check_layers(wavefive("gates.json")) == []


@pytest.mark.parametrize("profile, split", [("fast", "gate"), ("fast", "heldout"), ("accurate", "gate"),
                                            ("accurate", "heldout")])
def test_wavefive_model_gates_pass(profile, split):
    fails = gates.check_model(wavefive(f"eval.{profile}.{split}.json"), wavefive(f"score_eval.{profile}.{split}.json"))
    # The chained final-layer residual runs on the fast gate split only (card, performance section).
    expected = [] if (profile, split) == ("fast", "gate") else ["chain_seq0 holds 0 layers, not 40"]
    assert fails == expected
