"""Observation construction for the batched EEM environment.

Pure tensor functions (no state): measurement tokens, ROI statistics, thumbnails, global features and the shared
candidate features of a discrete profile. Everything is vectorised over the batch and device-agnostic.

Token layout (``D_TOKEN`` = 99)::

    [ex_norm, em_norm, log_exposure_norm, stats(8), thumbnail(8*11)]

* ``ex_norm = (ex - 250) / 300``, ``em_norm = (em - 350) / 450`` (``EX_NORM_RANGE`` / ``EM_NORM_RANGE``).
* ``log_exposure_norm = log(exposure / 0.05) / log(80)``: 0 at the shortest ladder exposure (0.05 s), 1 at 4 s.
* ``stats = [log1p(mean), log1p(std), log1p(p10), log1p(p50), log1p(p90), log1p(max), sat_frac, log1p(std / (mean+eps))]``
  of ``x = x_cal / X_SCALE``.
* ``thumbnail`` = 4x4 average pool of ``log1p(x)``  (32x44 -> 8x11 = 88 values).

``X_SCALE = 1000``: the calibrated rate image ``x_cal = ADU / (exposure * source_power)`` has a median pixel mean of
about 7e2 - 1e3 over random feasible cells of both profiles (5th-95th percentile of the image mean 1.3e2 - 1.4e4 on
``val_id``), so ``x = x_cal / 1000`` is O(1) and ``log1p(x)`` stays within roughly [0.1, 3.2].
"""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from ..interfaces import (D_CAND, D_GLOBAL, D_TOKEN, EM_NORM_RANGE, EX_NORM_RANGE, IMG_H, IMG_W, N_STATS,
                          THUMB_H, THUMB_W, InstrumentProfile)
from ..sim.profiles import cost_s, eval_grid, exposure_s

__all__ = ["X_SCALE", "EXPO_REF_S", "EXPO_SPAN", "norm_ex", "norm_em", "denorm_ex", "denorm_em", "log_exposure_norm",
           "roi_stats", "thumbnail", "make_tokens", "make_globals", "candidate_features", "nominal_cost_s"]

X_SCALE: float = 1000.0          # calibrated-rate normaliser (see module docstring)
EXPO_REF_S: float = 0.05         # shortest exposure of any ladder
EXPO_SPAN: float = 80.0          # 4.0 s / 0.05 s
_EPS = 1e-6
_PCTS = (0.10, 0.50, 0.90)


def norm_ex(ex: torch.Tensor) -> torch.Tensor:
    return (ex - EX_NORM_RANGE[0]) / (EX_NORM_RANGE[1] - EX_NORM_RANGE[0])


def norm_em(em: torch.Tensor) -> torch.Tensor:
    return (em - EM_NORM_RANGE[0]) / (EM_NORM_RANGE[1] - EM_NORM_RANGE[0])


def denorm_ex(x: torch.Tensor) -> torch.Tensor:
    return x * (EX_NORM_RANGE[1] - EX_NORM_RANGE[0]) + EX_NORM_RANGE[0]


def denorm_em(x: torch.Tensor) -> torch.Tensor:
    return x * (EM_NORM_RANGE[1] - EM_NORM_RANGE[0]) + EM_NORM_RANGE[0]


def log_exposure_norm(exposure: torch.Tensor) -> torch.Tensor:
    """log(exposure / 0.05 s) / log(80): 0 at 0.05 s, 1 at 4 s."""
    return torch.log(exposure.clamp(min=1e-6) / EXPO_REF_S) / math.log(EXPO_SPAN)


def roi_stats(x_cal: torch.Tensor, sat_frac: torch.Tensor) -> torch.Tensor:
    """[B, N_STATS] label-free statistics of the calibrated image ``x_cal`` [B,H,W] (see module docstring)."""
    B = x_cal.shape[0]
    x = x_cal.reshape(B, -1) / X_SCALE
    P = x.shape[1]
    mean = x.mean(1)
    std = x.std(1, unbiased=False)
    xs = x.sort(dim=1).values
    q = [xs[:, int(round(p * (P - 1)))] for p in _PCTS]
    mx = xs[:, -1]
    cv = std / (mean + _EPS)
    out = torch.stack([torch.log1p(mean), torch.log1p(std), torch.log1p(q[0]), torch.log1p(q[1]), torch.log1p(q[2]),
                       torch.log1p(mx), sat_frac.to(x.dtype), torch.log1p(cv)], dim=1)
    assert out.shape[1] == N_STATS
    return out


def thumbnail(x_cal: torch.Tensor) -> torch.Tensor:
    """[B, THUMB_H*THUMB_W]: 4x4 average pool of ``log1p(x_cal / X_SCALE)``."""
    img = torch.log1p(x_cal / X_SCALE).unsqueeze(1)
    return F.avg_pool2d(img, kernel_size=IMG_H // THUMB_H).reshape(x_cal.shape[0], THUMB_H * THUMB_W)


def make_tokens(ex: torch.Tensor, em: torch.Tensor, exposure: torch.Tensor, x_cal: torch.Tensor,
                sat_frac: torch.Tensor) -> torch.Tensor:
    """Measurement tokens [B, D_TOKEN] for one new measurement per episode."""
    head = torch.stack([norm_ex(ex), norm_em(em), log_exposure_norm(exposure)], dim=1)
    tok = torch.cat([head, roi_stats(x_cal, sat_frac), thumbnail(x_cal)], dim=1)
    assert tok.shape[1] == D_TOKEN
    return tok


def make_globals(budget_s: torch.Tensor, used_s: torch.Tensor, n_max: torch.Tensor, n_meas: torch.Tensor,
                 t_max: int, last_ex: torch.Tensor, last_em: torch.Tensor, continuous: bool) -> torch.Tensor:
    """[B, D_GLOBAL] = [frac_seconds_left, frac_count_left, step_frac, last_ex_norm, last_em_norm, is_continuous].

    ``last_*`` are NaN before the first measurement and are encoded as 0."""
    frac_s = ((budget_s - used_s) / budget_s).clamp(0.0, 1.0)
    frac_n = ((n_max - n_meas).float() / n_max.float().clamp(min=1.0)).clamp(0.0, 1.0)
    step = n_meas.float() / float(t_max)
    none = torch.isnan(last_ex)
    lx = torch.where(none, torch.zeros_like(last_ex), norm_ex(last_ex))
    le = torch.where(none, torch.zeros_like(last_em), norm_em(last_em))
    isc = torch.full_like(frac_s, 1.0 if continuous else 0.0)
    g = torch.stack([frac_s, frac_n, step, lx, le, isc], dim=1)
    assert g.shape[1] == D_GLOBAL
    return g


def nominal_cost_s(profile: InstrumentProfile, ex: torch.Tensor, em: torch.Tensor) -> torch.Tensor:
    """State-independent cost of measuring (ex, em) as a first measurement (both switches paid)."""
    return cost_s(profile, None, None, ex, em, exposure_s(profile, ex))


def candidate_features(profile: InstrumentProfile, device=None) -> torch.Tensor:
    """[N, D_CAND] shared candidate features of a DISCRETE profile:
    ``[ex_norm, em_norm, log_exposure_norm, cost_norm, scatter_proximity]``.

    ``cost_norm`` = log of the nominal cost (both switches) rescaled to [0, 1] over the cells;
    ``scatter_proximity`` = max(exp(-(em - ex - gap) / 30), exp(-(|em - 2 ex| - w) / 30)) clipped to [0, 1]: 1 at the
    legality edge of the Rayleigh / second-order scatter lines and decaying with the distance from them."""
    if profile.kind != "discrete":
        raise ValueError("candidate_features is defined for discrete profiles only")
    g = eval_grid(profile, device)
    ex, em = g[:, 0], g[:, 1]
    expo = exposure_s(profile, ex)
    c = nominal_cost_s(profile, ex, em)
    cn = torch.log(c / c.min()) / math.log((c.max() / c.min()).item())
    d1 = em - ex - profile.gap_nm
    d2 = (em - 2.0 * ex).abs() - profile.second_order_w_nm
    prox = torch.maximum(torch.exp(-d1 / 30.0), torch.exp(-d2 / 30.0)).clamp(0.0, 1.0)
    feats = torch.stack([norm_ex(ex), norm_em(em), log_exposure_norm(expo), cn, prox], dim=1)
    assert feats.shape[1] == D_CAND
    return feats.contiguous()
