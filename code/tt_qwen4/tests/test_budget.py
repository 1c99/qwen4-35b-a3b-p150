import json
from pathlib import Path

import pytest

from tt_qwen4 import budget

EVIDENCE = Path(__file__).resolve().parents[3] / "packaging" / "evidence"


@pytest.fixture(scope="module")
def manifest():
    return json.loads((EVIDENCE / "tensors.json").read_text())


@pytest.fixture(scope="module")
def text_cfg():
    return json.loads((EVIDENCE / "config.json").read_text())["text_config"]


def test_breakdown_sums_to_the_checkpoint_total(manifest):
    cats, experts = budget.breakdown(manifest)
    assert sum(cats.values()) == 56_823_261_843
    assert cats["routed_experts"] == experts["experts_gate_up"] + experts["experts_down"] == 40 * 256 * 3 * 2048 * 512
    assert cats["ngram_table"] == 128 * 1_250_028 * 128


def test_unknown_tensor_is_an_error():
    with pytest.raises(KeyError):
        budget.categorize("model.language_model.layers.0.something_new.weight")


def test_mtp_experts_are_not_counted_as_decoder_experts(manifest):
    _, experts = budget.breakdown(manifest)
    assert experts["experts_gate_up"] == 40 * 256 * 1024 * 2048


@pytest.mark.parametrize("profile,fits", [(0, True), (1, True), (2, False)])
def test_one_card_verdicts(manifest, text_cfg, profile, fits):
    p = budget.plan(manifest, budget.PROFILES[profile], text_cfg, 32768, 32 * budget.GIB, budget.GIB)
    assert p["fits"] is fits


def test_kv_cache_counts_only_full_attention_layers(text_cfg):
    run = budget.runtime_bytes(text_cfg, 1000)
    assert run["kv_cache"] == 10 * 2 * 2 * 256 * 1000 * 2
