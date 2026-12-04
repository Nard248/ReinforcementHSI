"""Instrument profiles: what can be measured, what is legal and what it costs.

Everything is torch and device-aware (pass tensors on the device you work on; grid helpers take ``device``).
Conventions: wavelengths in nm, times in seconds; discrete cell index ``c = i_ex * n_em + i_em``.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Optional

import torch

from ..interfaces import InstrumentProfile

__all__ = [
    "PROFILES", "get_profile", "n_cells", "eval_axes", "cell_grid", "eval_grid", "feasible", "eval_feasible",
    "exposure_s", "source_power", "cost_s", "cell_index", "cell_code", "LEGAL_EPS_NM",
]

LEGAL_EPS_NM = 1e-3          # tolerance for range / grid comparisons

# 8x31 reference ladder (also the source of the continuous-profile interpolation)
_BASE_EX = (310.0, 325.0, 340.0, 365.0, 385.0, 400.0, 415.0, 430.0)
_BASE_EXPO = (4.0, 2.0, 1.0, 0.25, 0.06, 0.05, 0.08, 0.08)
_BASE_POWER = (0.05, 0.1, 0.2, 0.5, 1.0, 1.0, 1.0, 1.0)
_EXPO_ABOVE = 0.05           # exposure above the last reference line (s)
_POWER_ABOVE = 1.0


# --------------------------------------------------------------------------- ladders (pure python + torch)
def _interp_log_py(x: float, xs: tuple[float, ...], ys: tuple[float, ...], below: float, above: float) -> float:
    if x < xs[0]:
        return below
    if x > xs[-1]:
        return above
    for i in range(1, len(xs)):
        if x <= xs[i]:
            t = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
            return math.exp(math.log(ys[i - 1]) + t * (math.log(ys[i]) - math.log(ys[i - 1])))
    return ys[-1]  # pragma: no cover


def _interp_log(x: torch.Tensor, xs: tuple[float, ...], ys: tuple[float, ...], below: float, above: float) -> torch.Tensor:
    """Log-linear interpolation of the (xs, ys) ladder; constant ``below`` / ``above`` outside [xs[0], xs[-1]]."""
    xt = torch.as_tensor(xs, dtype=torch.float32, device=x.device)
    ly = torch.log(torch.as_tensor(ys, dtype=torch.float32, device=x.device))
    i = torch.bucketize(x.contiguous(), xt).clamp(1, len(xs) - 1)
    x0, x1 = xt[i - 1], xt[i]
    t = ((x - x0) / (x1 - x0)).clamp(0.0, 1.0)
    out = torch.exp(ly[i - 1] + t * (ly[i] - ly[i - 1]))
    out = torch.where(x < xs[0], torch.full_like(out, below), out)
    return torch.where(x > xs[-1], torch.full_like(out, above), out)


def _make_profiles() -> dict[str, InstrumentProfile]:
    em_8 = tuple(float(v) for v in range(420, 721, 10))
    p8 = InstrumentProfile(
        name="led_lctf_8x31", kind="discrete", ex_range=(310.0, 430.0), em_range=(420.0, 720.0),
        ex_lines=_BASE_EX, em_bands=em_8, exposure_ladder_s=_BASE_EXPO, source_power=_BASE_POWER,
        source_fwhm_nm=15.0, lctf_fwhm_nm=15.0, gap_nm=40.0, second_order_w_nm=40.0, t_src_switch_s=0.05,
    )
    ex_12 = tuple(float(v) for v in range(310, 531, 20))
    em_36 = tuple(float(v) for v in range(420, 771, 10))
    expo_12 = tuple(_interp_log_py(e, _BASE_EX, _BASE_EXPO, _BASE_EXPO[0], _EXPO_ABOVE) for e in ex_12)
    pow_12 = tuple(_interp_log_py(e, _BASE_EX, _BASE_POWER, _BASE_POWER[0], _POWER_ABOVE) for e in ex_12)
    p12 = InstrumentProfile(
        name="led_vis_12x36", kind="discrete", ex_range=(310.0, 530.0), em_range=(420.0, 770.0),
        ex_lines=ex_12, em_bands=em_36, exposure_ladder_s=expo_12, source_power=pow_12,
        source_fwhm_nm=15.0, lctf_fwhm_nm=15.0, gap_nm=40.0, second_order_w_nm=40.0, t_src_switch_s=0.05,
    )
    pc = InstrumentProfile(
        name="tunable_continuous", kind="continuous", ex_range=(300.0, 520.0), em_range=(400.0, 780.0),
        source_fwhm_nm=10.0, lctf_fwhm_nm=15.0, gap_nm=40.0, second_order_w_nm=40.0,
        t_src_switch_s=0.02, t_src_per_nm_s=0.002, eval_step_nm=5.0,
    )
    return {p.name: p for p in (p8, p12, pc)}


PROFILES: dict[str, InstrumentProfile] = _make_profiles()


def get_profile(name: str) -> InstrumentProfile:
    if name not in PROFILES:
        raise KeyError(f"unknown profile {name!r}; available: {sorted(PROFILES)}")
    return PROFILES[name]


# --------------------------------------------------------------------------- grids
def _axes_py(p: InstrumentProfile) -> tuple[tuple[float, ...], tuple[float, ...]]:
    if p.kind == "discrete":
        return p.ex_lines, p.em_bands
    n_ex = int(round((p.ex_range[1] - p.ex_range[0]) / p.eval_step_nm)) + 1
    n_em = int(round((p.em_range[1] - p.em_range[0]) / p.eval_step_nm)) + 1
    return (tuple(p.ex_range[0] + i * p.eval_step_nm for i in range(n_ex)),
            tuple(p.em_range[0] + i * p.eval_step_nm for i in range(n_em)))


def _dev(device) -> torch.device:
    return torch.device("cpu") if device is None else torch.device(device)


def eval_axes(profile: InstrumentProfile, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """(ex_axis [n_ex], em_axis [n_em]); the eval grid is their ex-major product (discrete: the action cells)."""
    ex, em = _axes_py(profile)
    d = _dev(device)
    return (torch.tensor(ex, dtype=torch.float32, device=d), torch.tensor(em, dtype=torch.float32, device=d))


def n_cells(profile: InstrumentProfile) -> int:
    """Number of grid cells E (discrete: the action count N)."""
    ex, em = _axes_py(profile)
    return len(ex) * len(em)


@lru_cache(maxsize=32)
def _eval_grid_cached(profile: InstrumentProfile, dev_str: str) -> torch.Tensor:
    ex, em = eval_axes(profile, dev_str)
    return torch.stack(torch.meshgrid(ex, em, indexing="ij"), dim=-1).reshape(-1, 2).contiguous()


def eval_grid(profile: InstrumentProfile, device=None) -> torch.Tensor:
    """[E,2] (ex, em) in nm, ex-major (c = i_ex * n_em + i_em). Cached; do not modify in place."""
    return _eval_grid_cached(profile, str(_dev(device)))


def cell_grid(profile: InstrumentProfile, device=None) -> torch.Tensor:
    """[N,2] action cells of a DISCRETE profile (== eval_grid)."""
    if profile.kind != "discrete":
        raise ValueError("cell_grid is defined for discrete profiles only")
    return eval_grid(profile, device)


def feasible(profile: InstrumentProfile, ex: torch.Tensor, em: torch.Tensor) -> torch.Tensor:
    """Legal iff inside both ranges, ``em > ex + gap`` and ``|em - 2 ex| > w`` (elementwise, bool)."""
    e = LEGAL_EPS_NM
    ok = (ex >= profile.ex_range[0] - e) & (ex <= profile.ex_range[1] + e)
    ok = ok & (em >= profile.em_range[0] - e) & (em <= profile.em_range[1] + e)
    ok = ok & (em > ex + profile.gap_nm) & ((em - 2.0 * ex).abs() > profile.second_order_w_nm)
    return ok


@lru_cache(maxsize=32)
def _eval_feasible_cached(profile: InstrumentProfile, dev_str: str) -> torch.Tensor:
    g = eval_grid(profile, dev_str)
    return feasible(profile, g[:, 0], g[:, 1])


def eval_feasible(profile: InstrumentProfile, device=None) -> torch.Tensor:
    """bool [E]: legal eval cells. Cached; do not modify in place."""
    return _eval_feasible_cached(profile, str(_dev(device)))


# --------------------------------------------------------------------------- exposure / power / cost
def _nearest_line(profile: InstrumentProfile, ex: torch.Tensor) -> torch.Tensor:
    lines = torch.as_tensor(profile.ex_lines, dtype=torch.float32, device=ex.device)
    return (ex.unsqueeze(-1) - lines).abs().argmin(dim=-1)


def exposure_s(profile: InstrumentProfile, ex: torch.Tensor) -> torch.Tensor:
    """Auto-exposure (s) at excitation ``ex``. Discrete: ladder of the nearest LED line. Continuous: log-linear
    interpolation of the 8x31 ladder over 310..430 nm, 4.0 s below 310 nm, 0.05 s above 430 nm."""
    if profile.kind == "discrete":
        ladder = torch.as_tensor(profile.exposure_ladder_s, dtype=torch.float32, device=ex.device)
        return ladder[_nearest_line(profile, ex)]
    return _interp_log(ex, _BASE_EX, _BASE_EXPO, _BASE_EXPO[0], _EXPO_ABOVE)


def source_power(profile: InstrumentProfile, ex: torch.Tensor) -> torch.Tensor:
    """Relative source power at ``ex`` (discrete: per LED line; continuous: log-linear interpolation of the 8x31
    LED powers, 0.05 below 310 nm, 1.0 above 430 nm)."""
    if profile.kind == "discrete":
        pw = torch.as_tensor(profile.source_power, dtype=torch.float32, device=ex.device)
        return pw[_nearest_line(profile, ex)]
    return _interp_log(ex, _BASE_EX, _BASE_POWER, _BASE_POWER[0], _POWER_ABOVE)


def cost_s(profile: InstrumentProfile, prev_ex: Optional[torch.Tensor], prev_em: Optional[torch.Tensor],
           ex: torch.Tensor, em: torch.Tensor, exposure: torch.Tensor) -> torch.Tensor:
    """Seconds of one measurement: readout + exposure + (ex changed: t_src_switch + t_src_per_nm * |dex|)
    + (em changed: t_lctf). ``prev_*`` = NaN (or None) marks "no previous measurement": both switches are paid
    (the per-nm source term is not charged, there is no defined starting position)."""
    if prev_ex is None:
        prev_ex = torch.full_like(ex, float("nan"))
    if prev_em is None:
        prev_em = torch.full_like(em, float("nan"))
    first = torch.isnan(prev_ex) | torch.isnan(prev_em)
    dex = torch.where(first, torch.zeros_like(ex), (ex - prev_ex).abs())
    dem = torch.where(first, torch.zeros_like(em), (em - prev_em).abs())
    ex_changed = first | (dex > 0.5)
    em_changed = first | (dem > 0.5)
    t = profile.t_readout_s + exposure
    t = t + ex_changed.to(ex.dtype) * (profile.t_src_switch_s + profile.t_src_per_nm_s * dex)
    t = t + em_changed.to(ex.dtype) * profile.t_lctf_s
    return t


# --------------------------------------------------------------------------- cell identity
def cell_index(profile: InstrumentProfile, ex: torch.Tensor, em: torch.Tensor) -> torch.Tensor:
    """Discrete cell index of the nearest (LED line, LCTF band) pair: ``i_ex * n_em + i_em`` (int64)."""
    if profile.kind != "discrete":
        raise ValueError("cell_index is defined for discrete profiles only")
    bands = torch.as_tensor(profile.em_bands, dtype=torch.float32, device=em.device)
    i_em = (em.unsqueeze(-1) - bands).abs().argmin(dim=-1)
    return _nearest_line(profile, ex) * len(profile.em_bands) + i_em


def cell_code(profile: InstrumentProfile, ex: torch.Tensor, em: torch.Tensor) -> torch.Tensor:
    """RNG counter identifying a measured cell: discrete cell index, or ``round(ex*10)*100000 + round(em*10)``."""
    if profile.kind == "discrete":
        return cell_index(profile, ex, em)
    return torch.round(ex * 10.0).to(torch.int64) * 100000 + torch.round(em * 10.0).to(torch.int64)
