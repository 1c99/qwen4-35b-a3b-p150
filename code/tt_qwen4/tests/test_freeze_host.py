import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


def load_freeze():
    spec = importlib.util.spec_from_file_location("freeze", ROOT / "packaging" / "freeze_e2e_gates.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_freeze_takes_the_worse_profile_and_never_overwrites(tmp_path):
    m = load_freeze()
    split = lambda t1, t5, tf: {"next_token_top1": t1, "next_token_in_top5": t5, "tf_agreement": tf, "prompts": 8}
    for prof, v in (("fast", 0.875), ("accurate", 0.75)):
        (tmp_path / f"e2e.{prof}.json").write_text(json.dumps({"gate": split(v, 1.0, 0.9), "heldout": split(v, 1.0, 0.8)}))
    out = tmp_path / "gates.json"
    m.main([str(tmp_path / "e2e.fast.json"), str(tmp_path / "e2e.accurate.json")], out=out)
    g = json.loads(out.read_text())["gates"]
    assert g["gate.next_token_top1"]["value_at_freeze"] == 0.75 and g["gate.next_token_top1"]["threshold"] == 0.625
    assert abs(g["heldout.tf_agreement"]["threshold"] - 0.77) < 1e-9
    assert all(v["value_at_freeze"] >= v["threshold"] for v in g.values())
    with pytest.raises(SystemExit):
        m.main([str(tmp_path / "e2e.fast.json")], out=out)
