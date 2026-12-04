"""Batched forward model: scene parameters + (ex, em) cell -> photon-noise-limited image.

Noise-free rate for scene b at one cell (ex, em), pixel x::

    A_k(ex)   = (1-w2) G(ex; ex_peak, sqrt(ex_sigma^2 + s_src^2)) + w2 G(ex; ex2_peak, sqrt(ex2_sigma^2 + s_src^2))
    Ebar_k(em)= unit-area split-normal emission density convolved with the LCTF Gaussian (sigma_side' =
                sqrt(sigma_side^2 + s_lctf^2), renormalised) times s_lctf*sqrt(2 pi)  -> photons collected by the band;
                independent of how the em axis is discretised
    cut       = sigmoid((em - ex - 5) / 3)                         (no anti-Stokes emission)
    IFE(x)    = exp(-ife_strength * sum_k b_k A_k a_k(x) / max_scene)
    mu_fl     = P(ex) sum_k b_k A_k Ebar_k cut a_k(x) * IFE
    mu_sc     = P(ex) gain turb(x) [L(em; ex) + 0.1 G(em; 2 ex, s_lctf) + 0.05 G(em; em_raman(ex), s_lctf)]
    mu        = photon_scale * C0 * (mu_fl + mu_sc + 0.002)         (ADU per second)

``C0`` is fixed so that a K=1 VIOLET_BLUE-like scene (b=1, a=1, photon_scale=1) at its peak cell with exposure 0.06 s
gives ~2000 ADU. ``L`` is a Gaussian Rayleigh core plus a Lorentzian tail so cells just past the gap carry leakage.
Measurement: ``counts = mu * exposure``; ``ADU = clip(counts + sqrt(counts + read^2) N(0,1), 0, full_well)`` with
keyed noise (key = scene_key, counters = (cell_code, repeat)); ``x_cal = ADU / (exposure * P(ex))`` is the calibrated
rate image returned to the environment.

All functions are vectorised over the batch; the per-component weights are separable in (ex, em) so one batched
matrix product over K produces the images.
"""
from __future__ import annotations

import math
import time
from typing import Iterator

import torch

from ..interfaces import IMG_H, IMG_W, InstrumentProfile, SceneBatch
from ..devices import strict_fp32
from .profiles import cell_code, eval_grid, exposure_s, get_profile, source_power
from .rng import keyed_normal

__all__ = ["rate", "measure", "rate_grid", "iter_rate_grid", "ex_response", "em_density", "scatter_response",
           "max_scene", "C0", "FLOOR", "benchmark"]

FWHM_TO_SIGMA = 2.355
FLOOR = 0.002                    # dark / ambient floor (rate units, before photon_scale * C0)
LORENTZ_W = 0.03                 # weight of the Lorentzian tail of the Rayleigh line
LORENTZ_GAMMA = 12.0             # nm
RAMAN_SHIFT = 3.4e-4             # nm^-1 (3400 cm^-1 water O-H stretch)
_SQ2PI = math.sqrt(2.0 * math.pi)


def _calibrate_c0() -> float:
    """C0 such that a canonical K=1 VIOLET_BLUE scene at its peak cell with 0.06 s exposure gives ~2000 ADU."""
    s_l = 15.0 / FWHM_TO_SIGMA
    sig = 65.0 / FWHM_TO_SIGMA                      # canonical emission FWHM 65 nm, symmetric
    sp = math.sqrt(sig ** 2 + s_l ** 2)
    ebar = math.sqrt(2.0 / math.pi) / (2.0 * sp) * s_l * _SQ2PI      # density at the peak * band width
    cut = 1.0 / (1.0 + math.exp(-(480.0 - 400.0 - 5.0) / 3.0))
    return 2000.0 / (0.06 * (ebar * cut + FLOOR))


C0: float = _calibrate_c0()


def _gauss(x: torch.Tensor, mu: torch.Tensor, sigma) -> torch.Tensor:
    return torch.exp(-0.5 * ((x - mu) / sigma) ** 2)


def _bright(scenes: SceneBatch) -> torch.Tensor:
    return scenes.brightness * scenes.comp_mask.to(scenes.brightness.dtype)


def ex_response(scenes: SceneBatch, ex: torch.Tensor, s_src: float) -> torch.Tensor:
    """b_k * A_k(ex): [B,M,K] for ex [B,M] (brightness-weighted, peak-normalised excitation response)."""
    e = ex.unsqueeze(-1)
    w2 = scenes.ex2_weight[:, None, :]
    a1 = _gauss(e, scenes.ex_peak[:, None, :], torch.sqrt(scenes.ex_sigma[:, None, :] ** 2 + s_src ** 2))
    a2 = _gauss(e, scenes.ex2_peak[:, None, :], torch.sqrt(scenes.ex2_sigma[:, None, :] ** 2 + s_src ** 2))
    return _bright(scenes)[:, None, :] * ((1.0 - w2) * a1 + w2 * a2)


def em_density(scenes: SceneBatch, em: torch.Tensor, s_lctf: float) -> torch.Tensor:
    """Ebar_k(em): [B,M,K] photons collected by an LCTF band centred at em (grid-independent normalisation)."""
    e = em.unsqueeze(-1)
    sl = torch.sqrt(scenes.em_sigma_l[:, None, :] ** 2 + s_lctf ** 2)
    sr = torch.sqrt(scenes.em_sigma_r[:, None, :] ** 2 + s_lctf ** 2)
    mu = scenes.em_peak[:, None, :]
    side = torch.where(e < mu, sl, sr)
    dens = math.sqrt(2.0 / math.pi) / (sl + sr) * torch.exp(-0.5 * ((e - mu) / side) ** 2)
    return dens * (s_lctf * _SQ2PI)


def scatter_response(scenes: SceneBatch, ex: torch.Tensor, em: torch.Tensor, s_lctf: float) -> torch.Tensor:
    """Scatter spectral factor [B,M] (without P(ex) and turbidity): gain * [L + 0.1 G(2ex) + 0.05 G(raman)]."""
    d = em - ex
    lor = LORENTZ_W * LORENTZ_GAMMA ** 2 / (LORENTZ_GAMMA ** 2 + d ** 2)
    ray = torch.exp(-0.5 * (d / s_lctf) ** 2) + lor
    second = 0.1 * torch.exp(-0.5 * ((em - 2.0 * ex) / s_lctf) ** 2)
    raman = 1.0 / (1.0 / ex - RAMAN_SHIFT)
    ram = 0.05 * torch.exp(-0.5 * ((em - raman) / s_lctf) ** 2)
    return scenes.scatter_gain[:, None] * (ray + second + ram)


def max_scene(scenes: SceneBatch) -> torch.Tensor:
    """[B] normaliser of the inner-filter exponent: max over pixels of sum_k b_k a_k(x) (+ tiny epsilon)."""
    with strict_fp32():
        s = torch.einsum("bk,bkp->bp", _bright(scenes), scenes.abundance.flatten(2))
    return s.amax(dim=-1) + 1e-9


def _mu(scenes: SceneBatch, ex: torch.Tensor, em: torch.Tensor, profile: InstrumentProfile, mxs: torch.Tensor) -> torch.Tensor:
    """Noise-free rate [B,M,P] (ADU/s) for ex, em of shape [B,M]. Full fp32 matmuls (no TF32), see ``strict_fp32``."""
    with strict_fp32():
        return _mu_impl(scenes, ex, em, profile, mxs)


def _mu_impl(scenes: SceneBatch, ex: torch.Tensor, em: torch.Tensor, profile: InstrumentProfile, mxs: torch.Tensor) -> torch.Tensor:
    s_src = profile.source_fwhm_nm / FWHM_TO_SIGMA
    s_l = profile.lctf_fwhm_nm / FWHM_TO_SIGMA
    B, M = ex.shape
    P = source_power(profile, ex)                                         # [B,M]
    ife_w = ex_response(scenes, ex, s_src)                                # [B,M,K]
    fl_w = P.unsqueeze(-1) * ife_w * em_density(scenes, em, s_l) * torch.sigmoid((em - ex - 5.0) / 3.0).unsqueeze(-1)
    sc_w = P * scatter_response(scenes, ex, em, s_l)                      # [B,M]
    ab = scenes.abundance.flatten(2)                                      # [B,K,P]
    both = torch.bmm(torch.cat([ife_w, fl_w], dim=1), ab)                 # [B,2M,P]
    s_ife, s_fl = both[:, :M], both[:, M:]
    ife = torch.exp(-(scenes.ife_strength / mxs)[:, None, None] * s_ife)
    mu_sc = sc_w.unsqueeze(-1) * scenes.turbidity.flatten(1)[:, None, :]
    return (scenes.photon_scale * C0)[:, None, None] * (s_fl * ife + mu_sc + FLOOR)


def rate(scenes: SceneBatch, ex: torch.Tensor, em: torch.Tensor, profile: InstrumentProfile) -> torch.Tensor:
    """Noise-free rate image [B,H,W] (ADU per second, before exposure) for one cell (ex[B], em[B]) per scene."""
    mu = _mu(scenes, ex.reshape(-1, 1).float(), em.reshape(-1, 1).float(), profile, max_scene(scenes))
    return mu.reshape(-1, IMG_H, IMG_W)


def measure(scenes: SceneBatch, ex: torch.Tensor, em: torch.Tensor, profile: InstrumentProfile,
            repeat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Simulate one exposure per scene -> (x_cal [B,H,W], adu [B,H,W], sat_frac [B], exposure [B]).

    Noise is keyed on (scene_key, cell_code, repeat), so repeating the same (scene, cell, repeat) reproduces the
    image and a new ``repeat`` gives an independent noise draw."""
    ex, em = ex.float(), em.float()
    mu = rate(scenes, ex, em, profile)
    expo = exposure_s(profile, ex)
    counts = mu * expo[:, None, None]
    code = cell_code(profile, ex, em)
    z = keyed_normal(scenes.scene_key, code, repeat.to(torch.int64), shape=(IMG_H, IMG_W))
    adu = (counts + torch.sqrt(counts + profile.read_noise_adu ** 2) * z).clamp(0.0, profile.full_well_adu)
    sat = (adu >= profile.full_well_adu).to(adu.dtype).mean(dim=(1, 2))
    x_cal = adu / (expo * source_power(profile, ex)).clamp(min=1e-9)[:, None, None]
    return x_cal, adu, sat, expo


def iter_rate_grid(scenes: SceneBatch, grid: torch.Tensor, profile: InstrumentProfile,
                   chunk: int = 64) -> Iterator[tuple[slice, torch.Tensor]]:
    """Stream noise-free rates over grid cells: yields (slice into E, rate [B,chunk_e,H,W]). Bounds memory."""
    B = scenes.scene_key.shape[0]
    mxs = max_scene(scenes)
    for s in range(0, grid.shape[0], chunk):
        sl = slice(s, min(s + chunk, grid.shape[0]))
        ex = grid[sl, 0].unsqueeze(0).expand(B, -1)
        em = grid[sl, 1].unsqueeze(0).expand(B, -1)
        yield sl, _mu(scenes, ex, em, profile, mxs).reshape(B, -1, IMG_H, IMG_W)


def rate_grid(scenes: SceneBatch, grid: torch.Tensor, profile: InstrumentProfile, chunk: int = 64) -> torch.Tensor:
    """Noise-free rates for every scene at every grid cell: [B,E,H,W]. Materialises the full tensor (B*E*H*W
    floats: ~1.25 GB for B=64, E=3465); use ``iter_rate_grid`` to stream instead."""
    B, E = scenes.scene_key.shape[0], grid.shape[0]
    out = torch.empty(B, E, IMG_H, IMG_W, dtype=torch.float32, device=grid.device)
    for sl, r in iter_rate_grid(scenes, grid, profile, chunk):
        out[:, sl] = r
    return out


# --------------------------------------------------------------------------- benchmark
def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def benchmark(device="cpu", B: int = 1024, n_iter: int = 5, profile: str = "led_lctf_8x31") -> dict:
    """Throughput of scene sampling, ``measure`` and ``compute_truth`` on ``device`` (seconds / images per second)."""
    from ..interfaces import PriorConfig
    from .prior import sample_scenes
    from .truth import compute_truth

    dev = torch.device(device)
    prof = get_profile(profile)
    prior = PriorConfig()
    keys = torch.arange(B, dtype=torch.int64, device=dev) + 20_000_000
    sample_scenes(prior, keys[:8], dev)                                    # warm-up
    _sync(dev)
    t0 = time.perf_counter()
    scenes = sample_scenes(prior, keys, dev)
    _sync(dev)
    t_sample = time.perf_counter() - t0

    grid = eval_grid(prof, dev)
    g = torch.Generator(device="cpu").manual_seed(0)
    idx = torch.randint(0, grid.shape[0], (B,), generator=g).to(dev)
    ex, em = grid[idx, 0].contiguous(), grid[idx, 1].contiguous()
    rep = torch.zeros(B, dtype=torch.int64, device=dev)
    measure(scenes, ex, em, prof, rep)                                     # warm-up
    _sync(dev)
    t0 = time.perf_counter()
    for i in range(n_iter):
        measure(scenes, ex, em, prof, rep + i)
    _sync(dev)
    t_meas = (time.perf_counter() - t0) / n_iter

    nb = min(B, 256)
    sub_keys = keys[:nb]
    sub = sample_scenes(prior, sub_keys, dev)
    t0 = time.perf_counter()
    compute_truth(sub, prof, prior)
    _sync(dev)
    t_truth = time.perf_counter() - t0
    return {"device": str(dev), "profile": profile, "B": B, "n_iter": n_iter,
            "sample_scenes_s": t_sample, "scenes_per_s": B / t_sample,
            "measure_s_per_batch": t_meas, "measure_images_per_s": B / t_meas,
            "truth_B": nb, "truth_s": t_truth, "truth_scenes_per_s": nb / t_truth}
