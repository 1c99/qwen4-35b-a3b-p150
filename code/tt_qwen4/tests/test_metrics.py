import math

import torch

from tt_qwen4.metrics import nrmse, pcc, topk_agreement


def test_pcc_and_nrmse_on_known_cases():
    a = torch.randn(1000, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    assert abs(pcc(a, a) - 1.0) < 1e-12 and nrmse(a, a) == 0.0
    assert abs(pcc(a, -a) + 1.0) < 1e-12
    assert abs(nrmse(a + 0.1 * a.std(), a) - 0.1) < 1e-9


def test_non_finite_is_nan_not_a_pass():
    a = torch.ones(4)
    b = torch.tensor([1.0, float("nan"), 2.0, 3.0])
    assert math.isnan(pcc(b, torch.arange(4.0))) and math.isnan(nrmse(b, torch.arange(4.0)))
    assert math.isnan(pcc(a, a))


def test_topk_agreement():
    logits = torch.tensor([[0.0, 5.0, 1.0], [3.0, 0.0, 1.0]])
    ref = torch.tensor([[1, 2], [2, 0]])
    assert topk_agreement(logits, ref, 1) == 0.5 and topk_agreement(logits, ref, 2) == 1.0
