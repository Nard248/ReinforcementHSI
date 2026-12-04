"""Evaluation metric: information capture at k.

``pred`` / ``true`` are [B, E] distributions over evaluation cells and ``feasible`` is a bool [E] mask.
``info_capture_at_k`` is the true mass in the agent's top-k cells divided by the true mass in the true top-k cells
(at most 1).
"""
from __future__ import annotations

import torch

__all__ = ["info_capture_at_k"]


def info_capture_at_k(pred: torch.Tensor, true: torch.Tensor, feasible: torch.Tensor, k: int) -> torch.Tensor:
    """[B] true information mass inside the top-k cells of ``pred`` relative to the best possible top-k set.

    Only feasible cells compete. Ties in ``pred`` are broken by cell order (deterministic)."""
    feas = feasible.to(pred.device).bool()
    k = int(min(k, int(feas.sum())))
    if k <= 0:
        return torch.ones(pred.shape[0], device=pred.device)
    neg = torch.finfo(pred.dtype).min
    p = torch.where(feas[None], pred, torch.full_like(pred, neg))
    t = torch.where(feas[None], true, torch.full_like(true, neg))
    idx_p = p.sort(dim=1, descending=True, stable=True).indices[:, :k]      # stable: ties by cell order on any device
    got = torch.gather(true, 1, idx_p).sum(1)
    best = t.topk(k, dim=1).values.sum(1)
    return got / best.clamp(min=1e-12)

