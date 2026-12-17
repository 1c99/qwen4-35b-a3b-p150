"""The clean-room v2 adapter (code/scripts/cleanroom_v2_port.py): every row has a pre-registered v2 type, the rows are
those of test_e2e_device.py per profile, and an output scored against itself sits at distance 0."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code" / "scripts"))
port = pytest.importorskip("cleanroom_v2_port")
torch = pytest.importorskip("torch")


def test_every_gate_row_has_a_v2_type():
    for split in port.SPLITS:
        for metric in port.METRICS[split]:
            assert port.gates_v2.metric_type(metric) == "agreement"


def test_the_rows_are_those_of_test_e2e_device():
    gates = json.loads((ROOT / "code" / "tt_qwen4" / "tests" / "test_e2e_device.gates.json").read_text())["gates"]
    assert {f"{s}.{m}" for s in port.SPLITS for m in port.METRICS[s]} == set(gates)


def test_an_output_against_itself_is_at_distance_zero():
    s = port.Split("gate", ((1, 2, 3), (4, 5)))
    g = torch.Generator().manual_seed(0)
    ref = {}
    for k, p in enumerate(s.prompts):
        logits = torch.randn(len(p) + 4, 50, generator=g)
        ref |= {f"{k}.{n}": t for n, t in port._record(logits, len(p), [7, 8, 9, 10, 11]).items()}
    m = port.metrics(ref, ref, s)
    assert all(v == 1.0 for v in m.values()), m
