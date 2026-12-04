"""Label-free report estimators shared by every baseline.

Everything here uses only what an agent can observe: the measurement tokens (ROI statistics of the calibrated images),
the measured (ex, em) positions and the instrument profile. No scene or ground-truth access.

Label-free contrast statistic ``y_info`` of a measurement (``stat="snr"``, default)::

    ADU image:      V = (std_x * expo * P)^2         (spatial variance of the raw ADU image)
                    mu = mean_x * expo * P            (mean ADU)
    noise variance: nv = mu + read^2                  (shot + read noise, per pixel)
    F_hat = max(V - nv, 0) / nv                       (noise-corrected contrast-to-noise, ~ the truth F up to the
                                                       within-region texture term)
    y_info = log1p(F_hat)

``stat="cv"`` is the plain spec statistic ``log1p(std/(mean+eps))`` (token field 10); it is biased upwards on dark
cells (pure shot noise has cv ~ 1/sqrt(counts)), hence the noise-corrected default. ``y_int = log1p(mean_x)`` (token
field 3) is the second statistic, used for the centre estimate.

Per-episode Gaussian-process interpolation over the evaluation grid (RBF in normalised (ex, em) units, batched torch;
the small [B,T,T] systems are inverted on the CPU in float64, which also sidesteps missing MPS linalg kernels).

* info map  = ``expm1(max(mu, 0))`` of the GP mean of ``y_info`` over feasible cells, normalised to sum 1 (uniform when
  nothing has been measured or no contrast was seen).
* centres   = local maxima (3x3 neighbourhood on the eval grid) of the GP mean of ``y_int``, top ``Q_SLOTS`` by height,
  ``exist_prob`` = relative height above the median of the feasible cells.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from ..env import observation as ob
from ..interfaces import Obs, Q_SLOTS, InstrumentProfile, Report
from ..sim.profiles import eval_axes, eval_feasible, eval_grid, exposure_s, source_power

__all__ = ["tokens_to_stats", "gp_predict", "GPState", "LabelFreeEstimator", "normalise_info", "contrast_to_info",
           "centres_from_surface", "Y_SCALE"]

Y_SCALE = 3.0            # typical range of log1p(F_hat); the GP works on y / Y_SCALE
_EPS = 1e-6
_MAX_ELEMS = 40_000_000  # chunk the batch so that B_chunk * E * T stays below this


# --------------------------------------------------------------------------- measurement statistics
def tokens_to_stats(obs: Obs, profile: InstrumentProfile, stat: str = "snr") -> dict[str, torch.Tensor]:
    """Per-measurement label-free quantities from the tokens: ``xy`` [B,T,2] normalised (ex, em), ``y_info`` [B,T],
    ``y_int`` [B,T], ``mask`` [B,T] bool. Padded slots hold arbitrary finite values (use ``mask``)."""
    tok = obs.tokens
    mask = obs.token_mask
    pos = obs.meas_ex_em
    ex, em = pos[..., 0], pos[..., 1]
    xy = torch.stack([ob.norm_ex(ex), ob.norm_em(em)], dim=-1)
    y_int = tok[..., 3]
    if stat == "cv":
        y_info = tok[..., 10]
    elif stat == "snr":
        expo = exposure_s(profile, ex)
        pw = source_power(profile, ex)
        scale = ob.X_SCALE * expo * pw                                   # x_cal/X_SCALE -> ADU
        mean_adu = torch.expm1(tok[..., 3]) * scale
        std_adu = torch.expm1(tok[..., 4]) * scale
        nv = mean_adu + profile.read_noise_adu ** 2
        f_hat = ((std_adu ** 2 - nv).clamp(min=0.0)) / nv.clamp(min=_EPS)
        y_info = torch.log1p(f_hat)
    else:
        raise ValueError(f"unknown stat {stat!r} (snr|cv)")
    return {"xy": xy, "y_info": torch.where(mask, y_info, torch.zeros_like(y_info)),
            "y_int": torch.where(mask, y_int, torch.zeros_like(y_int)), "mask": mask}


# --------------------------------------------------------------------------- batched GP
def _rbf(a: torch.Tensor, b: torch.Tensor, inv_ls: torch.Tensor, sf2: float) -> torch.Tensor:
    """a [...,n,2], b [...,m,2] -> [...,n,m] RBF kernel."""
    d = (a.unsqueeze(-2) - b.unsqueeze(-3)) * inv_ls
    return sf2 * torch.exp(-0.5 * (d * d).sum(-1))


@torch.no_grad()
def gp_predict(xy: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, query: torch.Tensor,
               ls: tuple[float, float] = (0.08, 0.08), noise: float = 0.05, sf2: float = 1.0,
               y_scale: float = Y_SCALE, want_var: bool = True,
               prior_mean: str = "zero") -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Per-episode GP regression. ``prior_mean="zero"`` (default): unmeasured regions revert to 0 (no evidence = no
    contrast, which ranks them below any measured contrast); ``"mean"``: the mean of the observed ``y``.

    ``xy`` [B,T,2], ``y`` [B,T], ``mask`` [B,T] bool, ``query`` [E,2] (normalised units). Returns ``(mean [B,E],
    sd [B,E])`` in the units of ``y`` (``sd`` is None if ``want_var`` is False). ``noise`` is the observation noise
    variance in standardised units (``y / y_scale``), ``sf2`` the prior variance."""
    B, T = y.shape
    E = query.shape[0]
    dev = y.device
    Tm = int(mask.sum(1).max().item()) if B > 0 else 0
    if Tm == 0:
        m0 = torch.zeros(B, 1, device=dev)
        mean = m0.expand(B, E).clone()
        sd = torch.full((B, E), (sf2 ** 0.5) * y_scale, device=dev) if want_var else None
        return mean, sd
    xy, y, mask = xy[:, :Tm], y[:, :Tm], mask[:, :Tm]
    inv_ls = torch.tensor([1.0 / ls[0], 1.0 / ls[1]], device=dev)
    chunk = max(1, _MAX_ELEMS // max(E * Tm, 1))
    means, sds = [], []
    for s in range(0, B, chunk):
        xs, ys, ms = xy[s:s + chunk], y[s:s + chunk], mask[s:s + chunk]
        mf = ms.float()
        n = mf.sum(1, keepdim=True)
        m0 = ((ys * mf).sum(1, keepdim=True) / n.clamp(min=1.0)) if prior_mean == "mean" else torch.zeros_like(n)
        z = (ys - m0) / y_scale * mf
        Kxx = _rbf(xs, xs, inv_ls, sf2)                                           # [b,T,T]
        outer = mf[:, :, None] * mf[:, None, :]
        eye = torch.eye(Tm, device=dev)[None]
        Kxx = Kxx * outer + eye * (noise * mf[:, :, None] + (1.0 - mf[:, :, None]))
        Kinv = torch.linalg.inv(Kxx.cpu().double()).to(dev, torch.float32)
        Ks = _rbf(query[None].expand(xs.shape[0], -1, -1), xs, inv_ls, sf2) * mf[:, None, :]   # [b,E,T]
        alpha = torch.einsum("bij,bj->bi", Kinv, z)
        mu = torch.einsum("bet,bt->be", Ks, alpha)
        means.append(mu * y_scale + m0)
        if want_var:
            tmp = torch.einsum("bet,btu->beu", Ks, Kinv)
            var = (sf2 - (tmp * Ks).sum(-1)).clamp(min=0.0)
            sds.append(var.sqrt() * y_scale)
    mean = torch.cat(means, 0)
    return mean, (torch.cat(sds, 0) if want_var else None)


# --------------------------------------------------------------------------- report construction
def normalise_info(w: torch.Tensor, feasible: torch.Tensor) -> torch.Tensor:
    """Non-negative weights [B,E] -> distribution over feasible cells (uniform where all weights vanish)."""
    f = feasible.to(w.device)
    wm = w.clamp(min=0.0) * f[None].to(w.dtype)
    tot = wm.sum(-1, keepdim=True)
    uni = f.to(w.dtype)[None] / f.sum().clamp(min=1)
    return torch.where(tot > 1e-12, wm / tot.clamp(min=1e-12), uni.expand_as(wm))


def contrast_to_info(mu_info: torch.Tensor, feasible: torch.Tensor) -> torch.Tensor:
    """GP mean of ``y_info`` = log1p(F_hat) -> info distribution ``F_hat / sum F_hat`` over feasible cells."""
    return normalise_info(torch.expm1(mu_info.clamp(min=0.0)), feasible)


def centres_from_surface(mu: torch.Tensor, feasible: torch.Tensor, n_ex: int, n_em: int, grid: torch.Tensor,
                         q: int = Q_SLOTS) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-``q`` local maxima (3x3 neighbourhood) of the surface ``mu`` [B,E] over feasible cells.

    Returns ``(centres [B,q,2] nm, exist_prob [B,q])``; ``exist_prob`` = (height - median) / (max - median) clipped to
    [0, 1] (0 for empty slots)."""
    B, E = mu.shape
    neg = torch.finfo(mu.dtype).min
    m = torch.where(feasible[None], mu, torch.full_like(mu, neg))
    g = m.reshape(B, 1, n_ex, n_em)
    pooled = F.max_pool2d(g, 3, stride=1, padding=1)
    peak = (g == pooled).reshape(B, E) & feasible[None]
    h = torch.where(peak, mu, torch.full_like(mu, neg))
    k = min(q, E)
    vals, idx = h.topk(k, dim=1)
    valid = vals > neg / 2
    n_f = int(feasible.sum())
    med = torch.where(feasible[None], mu, torch.full_like(mu, float("inf"))).sort(dim=1).values[:, (n_f - 1) // 2][:, None]
    top = vals[:, :1].clamp(min=neg / 2)
    rel = ((vals - med) / (top - med).clamp(min=1e-6)).clamp(0.0, 1.0) * valid.float()
    cen = grid[idx]                                                           # [B,k,2]
    if k < q:
        cen = torch.cat([cen, cen.new_zeros(B, q - k, 2)], 1)
        rel = torch.cat([rel, rel.new_zeros(B, q - k)], 1)
    return cen, rel


@dataclass
class GPState:
    """Cached GP surfaces for one observation."""
    mu_info: torch.Tensor      # [B,E]
    sd_info: torch.Tensor      # [B,E]
    mu_int: torch.Tensor       # [B,E]
    sd_int: torch.Tensor       # [B,E]
    n_meas: torch.Tensor       # [B]


class LabelFreeEstimator:
    """GP-based label-free report from measurements (see module docstring). One instance per (profile, device)."""

    def __init__(self, profile: InstrumentProfile, device="cpu", ls: tuple[float, float] = (0.08, 0.08),
                 noise: float = 0.05, stat: str = "snr", q: int = Q_SLOTS) -> None:
        self.profile = profile
        self.device = torch.device(device)
        self.ls, self.noise, self.stat, self.q = ls, noise, stat, q
        grid = eval_grid(profile, self.device)
        self.grid = grid
        self.feasible = eval_feasible(profile, self.device)
        ex_ax, em_ax = eval_axes(profile, self.device)
        self.n_ex, self.n_em = int(ex_ax.shape[0]), int(em_ax.shape[0])
        self.query = torch.stack([ob.norm_ex(grid[:, 0]), ob.norm_em(grid[:, 1])], dim=1)
        self._cache: Optional[tuple[torch.Tensor, GPState]] = None

    def posterior(self, obs: Obs, want_var: bool = True) -> GPState:
        """GP surfaces of ``y_info`` and ``y_int`` over the eval grid (cached per observation object)."""
        if self._cache is not None and self._cache[0] is obs.tokens and (want_var is False or self._cache[2]):
            return self._cache[1]
        s = tokens_to_stats(obs, self.profile, self.stat)
        mu_i, sd_i = gp_predict(s["xy"], s["y_info"], s["mask"], self.query, self.ls, self.noise, want_var=want_var)
        mu_n, sd_n = gp_predict(s["xy"], s["y_int"], s["mask"], self.query, self.ls, self.noise, want_var=want_var)
        z = torch.zeros_like(mu_i)
        st = GPState(mu_i, sd_i if sd_i is not None else z, mu_n, sd_n if sd_n is not None else z,
                     s["mask"].sum(1))
        self._cache = (obs.tokens, st, want_var)
        return st

    def info_map(self, obs: Obs) -> torch.Tensor:
        return contrast_to_info(self.posterior(obs).mu_info, self.feasible)

    def centres(self, obs: Obs) -> tuple[torch.Tensor, torch.Tensor]:
        st = self.posterior(obs)
        cen, ex = centres_from_surface(st.mu_int, self.feasible, self.n_ex, self.n_em, self.grid, self.q)
        return cen, ex * (st.n_meas > 0).float()[:, None]

    def report(self, obs: Obs) -> Report:
        cen, ex = self.centres(obs)
        return Report(info_map=self.info_map(obs), centres=cen, exist_prob=ex)
