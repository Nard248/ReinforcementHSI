"""Privileged ground truth: centres, reachability / detectability mask and the information map.

Information map. For an eval cell c with noise-free counts ``n_c(x) = mu_c(x) * exposure(c)``::

    F_c = sum_r p_r (m_rc - m_c)^2 / ( sum_r p_r v_rc + mean_x(n_c(x) + read^2) )

(r = regions, p_r = pixel fraction, m_rc / v_rc = region mean / variance of n_c, m_c = overall mean);
``info_map_c = F_c / sum_{feasible} F`` (0 on infeasible cells; uniform over feasible cells if every F is 0).

The rate is a sum of products of a per-cell coefficient and a per-(scene, ex) basis image
(``IFE(ex, x) a_k(x)``, turbidity, constant), so the region means and second moments of ``n_c`` reduce to
quadratic forms in the coefficients with per-ex region moments of the basis (``method="separable"``, default;
cost ~ n_ex * B * R * J^2 * HW instead of B * E * HW * R). ``method="brute"`` evaluates every cell image
explicitly and is used to validate the separable path.

Saturation: region means are clipped at the detector full well (``clip_means=True``) so two saturated regions carry
no contrast; the within-region variance is left unmodified (first-order approximation, identical to the plain
formula whenever no region mean exceeds the full well).
"""
from __future__ import annotations

import dataclasses

import torch

from ..devices import strict_fp32
from ..interfaces import IMG_H, IMG_W, TOL_NM, GroundTruthBatch, InstrumentProfile, PriorConfig, SceneBatch
from .forward import (C0, FLOOR, FWHM_TO_SIGMA, em_density, ex_response, iter_rate_grid, max_scene,
                      scatter_response)
from .prior import index_scenes
from .profiles import eval_axes, eval_feasible, eval_grid, exposure_s, source_power

__all__ = ["compute_truth"]


def _dominant_centres(scenes: SceneBatch) -> tuple[torch.Tensor, torch.Tensor]:
    """(ex_c, em_c) [B,K]: dominant band = second band iff its weight > 0.5."""
    second = scenes.ex2_weight > 0.5
    ex_c = torch.where(second, scenes.ex2_peak, scenes.ex_peak)
    return ex_c, scenes.em_peak


def _ambiguous(scenes: SceneBatch, prior: PriorConfig) -> torch.Tensor:
    """bool [B,K]: both excitation bands comparable, min(w2,1-w2)/max(w2,1-w2) > (1-t)/t with t = exclude_ambiguous_w2."""
    t = min(max(float(prior.exclude_ambiguous_w2), 0.5), 0.999)
    w2 = scenes.ex2_weight
    lo, hi = torch.minimum(w2, 1 - w2), torch.maximum(w2, 1 - w2)
    return lo / hi.clamp(min=1e-9) > (1.0 - t) / t


def _region_stats(scenes: SceneBatch):
    R = int(scenes.n_regions.max())
    P = IMG_H * IMG_W
    onehot = (scenes.region_map.flatten(1)[:, None, :] == torch.arange(R, device=scenes.region_map.device)[None, :, None]).float()
    cnt = onehot.sum(-1)
    return R, onehot, cnt / P, 1.0 / cnt.clamp(min=1.0)


def _info_from_moments(m: torch.Tensor, e2: torch.Tensor, p: torch.Tensor, read: float, full_well: float,
                       clip_means: bool) -> torch.Tensor:
    """F [B,e] from region means m [B,e,R], second moments e2 [B,e,R] and pixel fractions p [B,R]."""
    mc = m.clamp(max=full_well) if clip_means else m
    pr = p[:, None, :]
    m_all = (pr * mc).sum(-1)
    num = (pr * (mc - m_all[..., None]) ** 2).sum(-1)
    var = (e2 - m ** 2).clamp(min=0.0)
    den = (pr * var).sum(-1) + m_all + read ** 2
    return num / den


def _info_separable(scenes: SceneBatch, profile: InstrumentProfile, clip_means: bool, tol=TOL_NM):
    """Returns F [B,n_ex,n_em] and the per-component centre statistics (see compute_truth)."""
    dev = scenes.scene_key.device
    B, K = scenes.comp_mask.shape
    ex_ax, em_ax = eval_axes(profile, dev)
    n_ex, n_em = ex_ax.shape[0], em_ax.shape[0]
    feas2 = eval_feasible(profile, dev).reshape(n_ex, n_em)
    ab = scenes.abundance.flatten(2)                                    # [B,K,P]
    turb = scenes.turbidity.flatten(1)
    P = ab.shape[-1]
    R, onehot, p, inv = _region_stats(scenes)
    mxs = max_scene(scenes)
    s_src, s_l = profile.source_fwhm_nm / FWHM_TO_SIGMA, profile.lctf_fwhm_nm / FWHM_TO_SIGMA
    A = ex_response(scenes, ex_ax[None].expand(B, -1), s_src)           # [B,n_ex,K]
    Eb = em_density(scenes, em_ax[None].expand(B, -1), s_l)             # [B,n_em,K]
    grid = eval_grid(profile, dev)
    sc = scatter_response(scenes, grid[None, :, 0].expand(B, -1), grid[None, :, 1].expand(B, -1), s_l).reshape(B, n_ex, n_em)
    Pw, expo = source_power(profile, ex_ax), exposure_s(profile, ex_ax)
    cut = torch.sigmoid((em_ax[None, :] - ex_ax[:, None] - 5.0) / 3.0)  # [n_ex,n_em]
    ps_c0 = scenes.photon_scale * C0
    ex_c, em_c = _dominant_centres(scenes)
    J = K + 2
    ones = torch.ones(B, 1, P, device=dev)

    F = torch.zeros(B, n_ex, n_em, device=dev)
    best_app = torch.full((B, K), -1.0, device=dev)
    app_ex = torch.zeros(B, K, device=dev)
    app_em = torch.zeros(B, K, device=dev)
    best_snr = torch.full((B, K), -1.0, device=dev)
    reach_any = torch.zeros(B, K, dtype=torch.bool, device=dev)

    for i in range(n_ex):
        Ai = A[:, i, :]                                                  # [B,K]
        S = torch.bmm(Ai[:, None, :], ab)[:, 0]                          # [B,P]
        ife = torch.exp(-(scenes.ife_strength / mxs)[:, None] * S)
        abi = ab * ife[:, None, :]
        Z = torch.cat([abi, turb[:, None, :], ones], dim=1)              # [B,J,P]
        mb = torch.bmm(onehot, Z.transpose(1, 2)) * inv[..., None]       # [B,R,J]
        zz = (Z[:, :, None, :] * Z[:, None, :, :]).reshape(B, J * J, P)
        Mb = (torch.bmm(onehot, zz.transpose(1, 2)) * inv[..., None]).reshape(B, R, J, J)

        s_i = ps_c0 * expo[i]                                            # [B] counts scale
        sp = s_i * Pw[i]
        comp_term = Ai[:, None, :] * Eb * cut[i][None, :, None]          # [B,n_em,K] = b A Ebar cut
        coef = torch.cat([sp[:, None, None] * comp_term, (sp[:, None] * sc[:, i, :])[..., None],
                          (s_i * FLOOR)[:, None, None].expand(B, n_em, 1)], dim=-1)   # [B,n_em,J]
        m = torch.einsum("bej,brj->ber", coef, mb)
        tmp = torch.einsum("bel,brjl->berj", coef, Mb)
        e2 = (tmp * coef[:, :, None, :]).sum(-1)
        F[:, i, :] = _info_from_moments(m, e2, p, profile.read_noise_adu, profile.full_well_adu, clip_means)

        # ---- per-component apparent surface and detectability at reachable cells
        amax = abi.amax(dim=-1)                                          # [B,K] peak pixel of a_k * IFE
        brm = mb[:, :, :K].amax(dim=1)                                   # [B,K] best-region mean of a_k * IFE
        shape_k = comp_term.transpose(1, 2)                              # [B,K,n_em]
        frow = feas2[i][None, None, :]
        app = torch.where(frow, shape_k * amax[..., None], torch.full_like(shape_k, -1.0))
        v, j = app.max(dim=-1)
        upd = v > best_app
        best_app = torch.where(upd, v, best_app)
        app_ex = torch.where(upd, ex_ax[i].expand_as(app_ex), app_ex)
        app_em = torch.where(upd, em_ax[j], app_em)
        sig = sp[:, None, None] * shape_k * brm[..., None]               # [B,K,n_em] counts of component k alone
        snr = sig / torch.sqrt(sig + profile.read_noise_adu ** 2)
        reach = (frow & ((ex_ax[i] - ex_c).abs() <= tol[0])[..., None]
                 & ((em_ax[None, None, :] - em_c[..., None]).abs() <= tol[1]))
        reach_any |= reach.any(dim=-1)
        best_snr = torch.maximum(best_snr, torch.where(reach, snr, torch.full_like(snr, -1.0)).amax(dim=-1))
    return F, (app_ex, app_em), best_snr, reach_any


def _info_brute(scenes: SceneBatch, profile: InstrumentProfile, clip_means: bool, chunk: int = 32) -> torch.Tensor:
    """F [B,E] by explicit per-cell images (reference implementation)."""
    dev = scenes.scene_key.device
    grid = eval_grid(profile, dev)
    expo = exposure_s(profile, grid[:, 0])
    R, onehot, p, inv = _region_stats(scenes)
    out = torch.zeros(scenes.scene_key.shape[0], grid.shape[0], device=dev)
    for sl, r in iter_rate_grid(scenes, grid, profile, chunk):
        n = (r * expo[sl][None, :, None, None]).flatten(2)               # [B,e,P]
        m = torch.einsum("bep,brp->ber", n, onehot) * inv[:, None, :]
        e2 = torch.einsum("bep,brp->ber", n * n, onehot) * inv[:, None, :]
        out[:, sl] = _info_from_moments(m, e2, p, profile.read_noise_adu, profile.full_well_adu, clip_means)
    return out


def _normalise_info(F: torch.Tensor, feas: torch.Tensor) -> torch.Tensor:
    Fm = F * feas[None].to(F.dtype)
    tot = Fm.sum(-1, keepdim=True)
    uni = feas.to(F.dtype)[None] / feas.sum().clamp(min=1)
    return torch.where(tot > 0, Fm / tot.clamp(min=1e-30), uni.expand_as(Fm))


def _truth_chunk(scenes: SceneBatch, profile: InstrumentProfile, prior: PriorConfig, method: str,
                 clip_means: bool) -> GroundTruthBatch:
    dev = scenes.scene_key.device
    B, K = scenes.comp_mask.shape
    grid, feas = eval_grid(profile, dev), eval_feasible(profile, dev)
    ex_c, em_c = _dominant_centres(scenes)
    centres = torch.stack([ex_c, em_c], dim=-1) * scenes.comp_mask[..., None]
    F, (a_ex, a_em), best_snr, reach_any = _info_separable(scenes, profile, clip_means)
    if method == "brute":
        info = _normalise_info(_info_brute(scenes, profile, clip_means), feas)
    elif method == "separable":
        info = _normalise_info(F.reshape(B, -1), feas)
    else:
        raise ValueError(f"unknown method {method!r}")
    apparent = torch.stack([a_ex, a_em], dim=-1) * scenes.comp_mask[..., None]
    detectable = best_snr >= 3.0
    mask = scenes.comp_mask & reach_any & detectable & ~_ambiguous(scenes, prior)
    return GroundTruthBatch(centres=centres, centres_apparent=apparent, centre_mask=mask, info_map=info,
                            eval_grid=grid, eval_feasible=feas)


@torch.no_grad()
def compute_truth(scenes: SceneBatch, profile: InstrumentProfile, prior: PriorConfig, method: str = "separable",
                  chunk_b: int = 256, clip_means: bool = True) -> GroundTruthBatch:
    """Deterministic batched ground truth, chunked over the batch to bound memory (see module docstring).

    centres: (ex, em) of the dominant band (zeros for empty slots). centre_mask: component present AND reachable
    (a feasible eval cell within TOL_NM of the centre) AND detectable (noise-free component signal in its best
    region >= 3 noise SD at some reachable cell) AND not ambiguous (both excitation bands comparable).
    centres_apparent: argmax over feasible eval cells of the noise-free calibrated component EEM (IFE included)."""
    B = scenes.scene_key.shape[0]
    with strict_fp32():       # the quadratic forms cancel (e2 - m^2): TF32 would change the truth, keep fp32
        parts = [_truth_chunk(index_scenes(scenes, slice(s, min(s + chunk_b, B))), profile, prior, method, clip_means)
                 for s in range(0, B, chunk_b)]
    if len(parts) == 1:
        return parts[0]
    cat = {f.name: torch.cat([getattr(p, f.name) for p in parts], 0)
           for f in dataclasses.fields(GroundTruthBatch) if f.name not in ("eval_grid", "eval_feasible")}
    return GroundTruthBatch(eval_grid=parts[0].eval_grid, eval_feasible=parts[0].eval_feasible, **cat)
