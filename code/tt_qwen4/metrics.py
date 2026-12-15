"""Comparison metrics against the fp32 reference."""

import torch


def pcc(a, b) -> float:
    a, b = torch.as_tensor(a).double().flatten(), torch.as_tensor(b).double().flatten()
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        return float("nan")
    a, b = a - a.mean(), b - b.mean()
    den = a.norm() * b.norm()
    return float((a @ b) / den) if den > 0 else float("nan")


def nrmse(test, ref) -> float:
    """RMS error over the reference's standard deviation (NaN if either side is not finite)."""
    t, r = torch.as_tensor(test).double().flatten(), torch.as_tensor(ref).double().flatten()
    if not (torch.isfinite(t).all() and torch.isfinite(r).all()):
        return float("nan")
    sd = r.std()
    return float((t - r).pow(2).mean().sqrt() / sd) if sd > 0 else float("nan")


def topk_agreement(test_logits, ref_topk_idx, k=1) -> float:
    """Share of positions whose test argmax is among the reference's top-k ids."""
    am = torch.as_tensor(test_logits).argmax(-1)
    ref = torch.as_tensor(ref_topk_idx)[..., :k]
    return float((ref == am.unsqueeze(-1)).any(-1).double().mean())
