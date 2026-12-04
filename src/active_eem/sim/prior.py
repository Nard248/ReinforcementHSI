"""Procedural "chemical composition" prior: families of fluorophores, spatial layouts, scene sampling.

``sample_scenes(prior, keys, device)`` is a pure function of the keys: scene ``b`` depends only on ``keys[b]``
(and the prior config), never on the batch it is sampled in.

Conventions
* ``SceneBatch.family`` holds the GLOBAL family index (position in ``FAMILY_NAMES``), -1 for empty slots, so
  indices are comparable across suites that use different ``PriorConfig.families`` subsets. Components drawn from
  the domain-randomisation family (``PriorConfig.random_family_prob > 0``) carry ``RANDOM_FAMILY_ID == len(FAMILIES)``
  (``family_label`` maps ids to names, "RANDOM" for that id).
* Band widths are FWHM / 2.355. ``em_sigma_l`` is the blue-side width, ``em_sigma_r = em_sigma_l * U(1, 1.6)``.
* The dominant excitation band is the second one iff ``ex2_weight > 0.5``; both bands share ``em_peak`` (Kasha).
* Empty component slots carry benign parameters (positive widths, brightness 0, abundance 0).
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import torch

from ..devices import strict_fp32
from ..interfaces import IMG_H, IMG_W, K_MAX, PriorConfig, SceneBatch
from .rng import keyed_uniform

__all__ = ["RANDOM_FAMILY_MODES", "FamilySpec", "FAMILIES", "FAMILY_NAMES", "RANDOM_FAMILY", "RANDOM_FAMILY_ID", "family_label", "LAYOUTS",
           "sample_scenes", "index_scenes", "FWHM_TO_SIGMA"]

FWHM_TO_SIGMA = 2.355


@dataclass(frozen=True)
class FamilySpec:
    """Parameter ranges (inclusive, nm) of one fluorophore family."""
    name: str
    ex_peak: tuple[float, float]
    stokes: tuple[float, float]               # em_peak - ex_peak
    em_fwhm: tuple[float, float]              # blue-side emission FWHM
    ex_fwhm: tuple[float, float]              # excitation band FWHM
    second_prob_mult: float = 1.0             # multiplies PriorConfig.second_band_prob (clipped to 1)
    ex2_offset: tuple[float, float] = (-150.0, -60.0)   # ex2_peak = ex_peak + U(offset)
    ex2_weight: tuple[float, float] = (0.1, 1.0)
    skew: tuple[float, float] = (1.0, 1.6)    # em_sigma_r / em_sigma_l


FAMILIES: dict[str, FamilySpec] = {f.name: f for f in (
    FamilySpec("UV_ENDOGENOUS", (270, 360), (60, 150), (50, 110), (40, 80)),
    FamilySpec("VIOLET_BLUE", (340, 460), (40, 120), (40, 90), (40, 80)),
    FamilySpec("VISIBLE_DYE", (420, 540), (15, 45), (25, 50), (25, 50), second_prob_mult=2.0),
    FamilySpec("HUMIC_LIKE", (240, 350), (80, 200), (70, 130), (60, 120), second_prob_mult=2.5),
    # held-out families: Soret band + weak red Q band; lichen mixtures with a chlorophyll-like component
    FamilySpec("PORPHYRIN_CHL", (390, 430), (200, 290), (15, 35), (15, 30), second_prob_mult=3.0,
               ex2_offset=(90.0, 150.0), ex2_weight=(0.05, 0.2)),
    FamilySpec("LICHEN_LIKE", (330, 420), (90, 160), (60, 120), (40, 80)),
)}
FAMILY_NAMES: tuple[str, ...] = tuple(FAMILIES)

# Domain-randomisation family (round-1): a broad procedural family that covers the named families' parameter support
# (including the held-out ones) without being any of them. NOT part of FAMILIES / FAMILY_NAMES, so suites, the
# held-out logic and ``PriorConfig.families`` are unchanged; used only when ``PriorConfig.random_family_prob > 0``,
# per component, with that probability.
RANDOM_FAMILY = FamilySpec("RANDOM", (240, 540), (15, 300), (15, 130), (15, 120), second_prob_mult=1.5,
                           ex2_offset=(-150.0, 150.0), ex2_weight=(0.05, 1.0), skew=(1.0, 1.6))
RANDOM_FAMILY_ID = len(FAMILIES)          # value of SceneBatch.family for randomised components


def family_label(idx: int) -> str:
    """Name of a ``SceneBatch.family`` id ("RANDOM" for ``RANDOM_FAMILY_ID``)."""
    return "RANDOM" if idx == RANDOM_FAMILY_ID else FAMILY_NAMES[idx]


LAYOUTS: tuple[str, ...] = ("blobs", "pieces_grid", "layers", "gradient", "voronoi")

# RNG purpose ids (first counter of keyed_uniform)
_P_K, _P_FAM, _P_COMP, _P_LAYOUT, _P_NREG = 1, 2, 3, 4, 5
_P_SUBSET, _P_DIRI, _P_FORCE, _P_SCALE, _P_TEX, _P_TURB, _P_GLOB = 6, 7, 8, 9, 10, 11, 12
_P_LAY0 = 20   # layout-specific streams: 20 + layout index
_P_RSEL, _P_RPAR = 40, 41   # domain randomisation (new streams: untouched when random_family_prob == 0)
_P_XFAM, _P_XFLIP = 42, 43  # crossover mode: per-(component, dimension) source family; ex2_offset sign flip
_P_XMIX = 44                # mixed mode: per-component crossover-vs-uniform choice
RANDOM_FAMILY_MODES = ("uniform", "crossover", "mixed")
RANDOM_WIDTH_DISTS = ("uniform", "loguniform")


def _lerp(lo: torch.Tensor, hi: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    return lo + (hi - lo) * u


def _spec_row(f: FamilySpec) -> list:
    return [f.ex_peak, f.stokes, f.em_fwhm, f.ex_fwhm, f.skew, f.ex2_offset, f.ex2_weight]


def _family_tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """(table [F,7,2] rows = ex_peak, stokes, em_fwhm, ex_fwhm, skew, ex2_offset, ex2_weight ; mult [F])."""
    rows, mult = [], []
    for f in FAMILIES.values():
        rows.append(_spec_row(f))
        mult.append(f.second_prob_mult)
    return (torch.tensor(rows, dtype=torch.float32, device=device),
            torch.tensor(mult, dtype=torch.float32, device=device))


def _crossover_table(prior: PriorConfig, keys: torch.Tensor, K: int):
    """Crossover domain randomisation -> (per-component range table [B,K,7,2], second_prob_mult scalar).

    For every component and each of the 7 parameter dimensions independently, one family of ``prior.families`` (the
    training families; held-out ones only if the prior itself names them) is chosen uniformly, its [lo, hi] range is
    stretched about its centre by ``crossover_stretch`` and clipped to the RANDOM_FAMILY range of that dimension.
    ex2_offset's interval is mirrored (lo, hi -> -hi, -lo) with probability 0.5 if ``crossover_flip_ex2``, which is
    distributionally the same as flipping the sign of the sampled offset. The second-band probability multiplier is
    the mean over ``prior.families`` (one scalar; documented choice, keeps the component's dimensions independent)."""
    dev = keys.device
    nf = len(prior.families)
    ftab = torch.tensor([_spec_row(FAMILIES[n]) for n in prior.families], dtype=torch.float32, device=dev)   # [F,7,2]
    fmult = torch.tensor([FAMILIES[n].second_prob_mult for n in prior.families], dtype=torch.float32, device=dev)
    pick = (keyed_uniform(keys, _P_XFAM, shape=(K, 7)) * nf).floor().long().clamp(max=nf - 1)                # [B,K,7]
    dim = torch.arange(7, device=dev)
    src = ftab[pick, dim]                                                                                    # [B,K,7,2]
    centre = src.mean(-1, keepdim=True)
    half = (src[..., 1:] - src[..., :1]) * 0.5 * float(prior.crossover_stretch)
    rtab = torch.tensor(_spec_row(RANDOM_FAMILY), dtype=torch.float32, device=dev)                           # [7,2]
    lo = torch.maximum(centre[..., 0] - half[..., 0], rtab[:, 0])
    hi = torch.minimum(centre[..., 0] + half[..., 0], rtab[:, 1])
    if prior.crossover_flip_ex2:
        flip = keyed_uniform(keys, _P_XFLIP, shape=(K,)) < 0.5                                               # [B,K]
        lo5, hi5 = lo[..., 5], hi[..., 5]
        lo = torch.cat([lo[..., :5], torch.where(flip, -hi5, lo5)[..., None], lo[..., 6:]], dim=-1)
        hi = torch.cat([hi[..., :5], torch.where(flip, -lo5, hi5)[..., None], hi[..., 6:]], dim=-1)
    return torch.stack([lo, hi], dim=-1), float(fmult.mean())


def index_scenes(scenes: SceneBatch, idx) -> SceneBatch:
    """Select scenes along the batch dimension (slice, index tensor or bool mask)."""
    return SceneBatch(**{f.name: getattr(scenes, f.name)[idx] for f in dataclasses.fields(SceneBatch)})


# --------------------------------------------------------------------------- layouts
def _coords(device: torch.device):
    yn = ((torch.arange(IMG_H, device=device, dtype=torch.float32) + 0.5) / IMG_H)[:, None]   # [H,1] in (0,1)
    xn = ((torch.arange(IMG_W, device=device, dtype=torch.float32) + 0.5) / IMG_W)[None, :]   # [1,W]
    return yn, xn


def _layout_blobs(keys, R, rmax):
    dev = keys.device
    nb = rmax - 1
    u = keyed_uniform(keys, _P_LAY0 + 0, shape=(nb, 4))                       # [b,nb,4]
    cy, cx = (u[..., 0] * IMG_H)[..., None, None], (u[..., 1] * IMG_W)[..., None, None]
    sy, sx = (3.0 + 6.0 * u[..., 2])[..., None, None], (3.0 + 6.0 * u[..., 3])[..., None, None]
    yy = (torch.arange(IMG_H, device=dev, dtype=torch.float32) + 0.5)[:, None]
    xx = (torch.arange(IMG_W, device=dev, dtype=torch.float32) + 0.5)[None, :]
    val = torch.exp(-0.5 * (((yy - cy) / sy) ** 2 + ((xx - cx) / sx) ** 2))     # [b,nb,H,W]
    valid = (torch.arange(nb, device=dev)[None] < (R - 1)[:, None])[..., None, None]
    val = val * valid
    mx, best = val.max(dim=1)
    return torch.where(mx > 0.35, best + 1, torch.zeros_like(best)), None


def _layout_pieces(keys, R, rmax):
    dev = keys.device
    n_cells = 4 * 7
    u = keyed_uniform(keys, _P_LAY0 + 1, shape=(2 + n_cells,))
    gr = (2 + (u[:, 0] * 3).floor().clamp(max=2)).long()[:, None, None]       # 2..4 rows
    gc = (3 + (u[:, 1] * 5).floor().clamp(max=4)).long()[:, None, None]       # 3..7 cols
    assign = u[:, 2:]
    yn, xn = _coords(dev)
    fy = yn[None] * gr                                                        # [b,H,1]
    fx = xn[None] * gc                                                        # [b,1,W]
    ci, cj = fy.floor().long(), fx.floor().long()
    cell = (ci * gc + cj).expand(-1, IMG_H, IMG_W)                            # [b,H,W]
    ly, lx = fy - ci, fx - cj
    inside = (ly > 0.12) & (ly < 0.88) & (lx > 0.12) & (lx < 0.88)
    ua = torch.gather(assign, 1, cell.reshape(keys.shape[0], -1)).reshape(cell.shape)
    rid = 1 + (ua * (R - 1).clamp(min=1)[:, None, None]).floor().long()
    rid = torch.minimum(rid, (R - 1).clamp(min=1)[:, None, None])
    return torch.where(inside, rid, torch.zeros_like(rid)), None


def _layout_layers(keys, R, rmax):
    dev = keys.device
    nb = rmax - 1
    u = keyed_uniform(keys, _P_LAY0 + 2, shape=(nb + 2,))
    valid = torch.arange(nb, device=dev)[None] < (R - 1)[:, None]
    cuts = torch.where(valid, u[:, :nb], torch.full_like(u[:, :nb], 2.0)).sort(dim=1).values
    tilt = (u[:, nb] * 0.6 - 0.3)[:, None, None]
    flip = (u[:, nb + 1] > 0.5)[:, None, None]
    yn, xn = _coords(dev)
    v = yn[None] + tilt * (xn[None] - 0.5)                                   # [b,H,W]
    band = (v[:, None] > cuts[:, :, None, None]).sum(dim=1)                  # [b,H,W] in 0..R-1
    return torch.where(flip, (R - 1)[:, None, None] - band, band), None


def _layout_gradient(keys, R, rmax):
    dev = keys.device
    u = keyed_uniform(keys, _P_LAY0 + 3, shape=(5,))
    yn, xn = _coords(dev)
    th = 2.0 * math.pi * u[:, 1]
    c, s = torch.cos(th)[:, None, None], torch.sin(th)[:, None, None]
    s_lin = 0.5 + ((xn[None] - 0.5) * c + (yn[None] - 0.5) * s) / (c.abs() + s.abs())
    cx, cy = u[:, 2][:, None, None], u[:, 3][:, None, None]
    dist = torch.sqrt((xn[None] - cx) ** 2 + (yn[None] - cy) ** 2)
    dmax = torch.sqrt(torch.maximum(cx, 1 - cx) ** 2 + torch.maximum(cy, 1 - cy) ** 2)
    s_rad = dist / dmax
    sfield = torch.where((u[:, 0] > 0.5)[:, None, None], s_rad, s_lin).clamp(0.0, 1.0)
    v = sfield * (R - 1).float()[:, None, None]                              # [b,H,W] in [0,R-1]
    r = torch.arange(rmax, device=dev, dtype=torch.float32)[None, :, None, None]
    w = (1.0 - (v[:, None] - r).abs()).clamp(min=0.0)                        # hat basis, sums to 1
    return torch.round(v).long(), w.flatten(2)


def _layout_voronoi(keys, R, rmax):
    dev = keys.device
    u = keyed_uniform(keys, _P_LAY0 + 4, shape=(rmax, 2))
    sy, sx = (u[..., 0] * IMG_H)[..., None, None], (u[..., 1] * IMG_W)[..., None, None]
    yy = (torch.arange(IMG_H, device=dev, dtype=torch.float32) + 0.5)[:, None]
    xx = (torch.arange(IMG_W, device=dev, dtype=torch.float32) + 0.5)[None, :]
    d2 = (yy - sy) ** 2 + (xx - sx) ** 2                                     # [b,rmax,H,W]
    valid = (torch.arange(rmax, device=dev)[None] < R[:, None])[..., None, None]
    d2 = torch.where(valid, d2, torch.full_like(d2, float("inf")))
    return d2.argmin(dim=1), None


_LAYOUT_FNS = {"blobs": _layout_blobs, "pieces_grid": _layout_pieces, "layers": _layout_layers,
               "gradient": _layout_gradient, "voronoi": _layout_voronoi}


def _region_weights(keys: torch.Tensor, prior: PriorConfig, layout_idx: torch.Tensor, R: torch.Tensor, rmax: int):
    """-> (region_map int64 [B,H,W], weights float [B,rmax,P]) of the per-scene layout."""
    B, dev = keys.shape[0], keys.device
    region = torch.zeros(B, IMG_H, IMG_W, dtype=torch.int64, device=dev)
    weights = torch.zeros(B, rmax, IMG_H * IMG_W, dtype=torch.float32, device=dev)
    for j, name in enumerate(prior.layouts):
        if name not in _LAYOUT_FNS:
            raise ValueError(f"unknown layout {name!r}; available {LAYOUTS}")
        sel = (layout_idx == j).nonzero(as_tuple=True)[0]
        if sel.numel() == 0:
            continue
        rm, w = _LAYOUT_FNS[name](keys[sel], R[sel], rmax)
        rm = rm.clamp(0, rmax - 1)
        if w is None:
            w = (rm.flatten(1)[:, None, :] == torch.arange(rmax, device=dev)[None, :, None]).float()
        region[sel] = rm
        weights[sel] = w
    return region, weights


# --------------------------------------------------------------------------- scene sampling
@torch.no_grad()
def sample_scenes(prior: PriorConfig, keys: torch.Tensor, device=None) -> SceneBatch:
    """Sample one scene per key (deterministic in the key, full fp32 matmuls so GPU == CPU up to rounding)."""
    with strict_fp32():
        return _sample_scenes(prior, keys, device)


def _sample_scenes(prior: PriorConfig, keys: torch.Tensor, device=None) -> SceneBatch:
    """Sample ``B = len(keys)`` scenes, deterministically in ``keys`` (int64 [B])."""
    if device is not None:
        keys = keys.to(device)
    keys = keys.to(torch.int64)
    dev = keys.device
    B, K, H, W = keys.shape[0], K_MAX, IMG_H, IMG_W
    P = H * W
    for n in prior.families:
        if n not in FAMILIES:
            raise ValueError(f"unknown family {n!r}; available {FAMILY_NAMES}")
    if len(prior.k_probs) > K + 1:
        raise ValueError(f"k_probs has {len(prior.k_probs)} entries but K_MAX={K}")
    p_rand = float(prior.random_family_prob)
    if not 0.0 <= p_rand <= 1.0:
        raise ValueError(f"random_family_prob must be in [0, 1], got {p_rand}")
    if prior.random_family_mode not in RANDOM_FAMILY_MODES:
        raise ValueError(f"random_family_mode must be one of {RANDOM_FAMILY_MODES}, got {prior.random_family_mode!r}")
    if not prior.crossover_stretch > 0.0:
        raise ValueError(f"crossover_stretch must be > 0, got {prior.crossover_stretch}")
    if prior.random_width_dist not in RANDOM_WIDTH_DISTS:
        raise ValueError(f"random_width_dist must be one of {RANDOM_WIDTH_DISTS}, got {prior.random_width_dist!r}")
    if not 0.0 <= float(prior.mixed_crossover_frac) <= 1.0:
        raise ValueError(f"mixed_crossover_frac must be in [0, 1], got {prior.mixed_crossover_frac}")

    # ---- number of components
    kp = torch.tensor(prior.k_probs, dtype=torch.float32, device=dev)
    cum = torch.cumsum(kp / kp.sum(), 0)
    ku = keyed_uniform(keys, _P_K)
    n_comp = (ku[:, None] > cum[None, :]).sum(1).clamp(max=len(prior.k_probs) - 1)       # [B]
    comp_mask = torch.arange(K, device=dev)[None, :] < n_comp[:, None]                    # [B,K]

    # ---- families and component parameters
    fam_ids = torch.tensor([FAMILY_NAMES.index(n) for n in prior.families], dtype=torch.int64, device=dev)
    loc = (keyed_uniform(keys, _P_FAM, shape=(K,)) * len(prior.families)).floor().long().clamp(max=len(prior.families) - 1)
    fam = fam_ids[loc]                                                                    # [B,K]
    table, mult = _family_tables(dev)
    tab = table[fam]                                                                      # [B,K,7,2]
    mult_k = mult[fam]                                                                    # [B,K]
    u = keyed_uniform(keys, _P_COMP, shape=(K, 9))                                        # [B,K,9]
    fam_out = fam
    logw = None
    if p_rand > 0.0:
        # domain randomisation: each component independently (new RNG streams, so every other quantity of the scene
        # is unchanged and p = 0 never reaches this branch) draws its spectral parameters from RANDOM_FAMILY
        rsel = keyed_uniform(keys, _P_RSEL, shape=(K,)) < p_rand                          # [B,K]
        utab = torch.tensor(_spec_row(RANDOM_FAMILY), dtype=torch.float32, device=dev)    # [7,2] uniform RANDOM box
        if prior.random_family_mode == "uniform":
            rtab, rmult = utab, RANDOM_FAMILY.second_prob_mult
            xsel = torch.zeros_like(rsel)
        else:
            xtab, xmult = _crossover_table(prior, keys, K)                                # [B,K,7,2], scalar
            if prior.random_family_mode == "crossover":
                rtab, rmult = xtab, xmult
                xsel = torch.ones_like(rsel)
            else:                                                                         # mixed: per-component choice
                xsel = keyed_uniform(keys, _P_XMIX, shape=(K,)) < float(prior.mixed_crossover_frac)
                rtab = torch.where(xsel[..., None, None], xtab, utab)
                rmult = None
        tab = torch.where(rsel[..., None, None], rtab, tab)
        if rmult is None:
            mult_k = torch.where(rsel, torch.where(xsel, torch.full_like(mult_k, xmult),
                                                   torch.full_like(mult_k, RANDOM_FAMILY.second_prob_mult)), mult_k)
        else:
            mult_k = torch.where(rsel, torch.full_like(mult_k, rmult), mult_k)
        logw = rsel & ~xsel if prior.random_width_dist == "loguniform" else None          # uniform-RANDOM components
        u = torch.where(rsel[..., None], keyed_uniform(keys, _P_RPAR, shape=(K, 9)), u)
        fam_out = torch.where(rsel, torch.full_like(fam, RANDOM_FAMILY_ID), fam)
    lo, hi = tab[..., 0], tab[..., 1]                                                     # [B,K,7]
    ex_peak = _lerp(lo[..., 0], hi[..., 0], u[..., 0])
    stokes = _lerp(lo[..., 1], hi[..., 1], u[..., 1])
    em_fwhm = _lerp(lo[..., 2], hi[..., 2], u[..., 2])
    ex_fwhm = _lerp(lo[..., 3], hi[..., 3], u[..., 3])
    if logw is not None:                       # log-uniform widths for uniform-RANDOM components (same u draws)
        em_fwhm = torch.where(logw, lo[..., 2] * (hi[..., 2] / lo[..., 2]) ** u[..., 2], em_fwhm)
        ex_fwhm = torch.where(logw, lo[..., 3] * (hi[..., 3] / lo[..., 3]) ** u[..., 3], ex_fwhm)
    skew = _lerp(lo[..., 4], hi[..., 4], u[..., 4])
    has2 = u[..., 5] < (prior.second_band_prob * mult_k).clamp(max=1.0)
    ex2_off = _lerp(lo[..., 5], hi[..., 5], u[..., 6])
    w2 = torch.where(has2, _lerp(lo[..., 6], hi[..., 6], u[..., 7]), torch.zeros_like(ex_peak))
    ex2_peak = torch.where(has2, (ex_peak + ex2_off).clamp(220.0, 600.0), ex_peak)
    ex2_fwhm = ex_fwhm * (0.8 + 0.4 * u[..., 8])
    em_peak = (ex_peak + stokes).clamp(max=800.0)
    sig_l = em_fwhm / FWHM_TO_SIGMA
    sig_r = sig_l * skew
    bu = keyed_uniform(keys, _P_COMP + 100, shape=(K,))
    brightness = 10.0 ** _lerp(torch.full_like(bu, prior.brightness_log10_range[0]),
                               torch.full_like(bu, prior.brightness_log10_range[1]), bu)

    def keep(x: torch.Tensor, benign: float) -> torch.Tensor:
        return torch.where(comp_mask, x, torch.full_like(x, benign))

    # ---- layout, regions, compositions
    rmax = int(prior.n_regions[1])
    r_lo, r_hi = int(prior.n_regions[0]), int(prior.n_regions[1])
    ru = keyed_uniform(keys, _P_NREG)
    R = (r_lo + (ru * (r_hi - r_lo + 1)).floor().long()).clamp(max=r_hi)                  # [B]
    lu = keyed_uniform(keys, _P_LAYOUT)
    layout_idx = (lu * len(prior.layouts)).floor().long().clamp(max=len(prior.layouts) - 1)
    region_map, wts = _region_weights(keys, prior, layout_idx, R, rmax)                   # [B,H,W], [B,rmax,P]

    sub = keyed_uniform(keys, _P_SUBSET, shape=(rmax, K)) < 0.5
    forced = (keyed_uniform(keys, _P_FORCE, shape=(rmax,)) * n_comp.clamp(min=1)[:, None]).floor().long().clamp(max=K - 1)
    sub = sub | (forced[..., None] == torch.arange(K, device=dev))
    sub = sub & comp_mask[:, None, :]
    dir_w = -torch.log(keyed_uniform(keys, _P_DIRI, shape=(rmax, K))) * sub              # Dirichlet(1) via exponentials
    comp = dir_w / dir_w.sum(-1, keepdim=True).clamp(min=1e-9)                            # [B,rmax,K]
    su = keyed_uniform(keys, _P_SCALE, shape=(rmax,))
    scale = torch.cat([0.08 * su[:, :1], 0.5 + su[:, 1:]], dim=1)                          # bg low, others U(.5,1.5)
    comp = comp * scale[..., None]
    tex = 1.0 + 0.1 * (2.0 * keyed_uniform(keys, _P_TEX, shape=(K, P)) - 1.0)
    abundance = torch.einsum("brk,brp->bkp", comp, wts) * tex * comp_mask[..., None]
    abundance = abundance.reshape(B, K, H, W).contiguous()

    # ---- turbidity (smooth field in [0.2, 1]) and global scalars
    tu = keyed_uniform(keys, _P_TURB, shape=(3, 3))
    yn, xn = _coords(dev)
    fx, fy, ph = tu[..., 0] * 3.0 - 1.5, tu[..., 1] * 3.0 - 1.5, tu[..., 2] * 2.0 * math.pi
    arg = 2.0 * math.pi * (fx[:, :, None, None] * xn[None, None] + fy[:, :, None, None] * yn[None, None]) + ph[:, :, None, None]
    turbidity = 0.6 + 0.4 * torch.cos(arg).mean(dim=1)                                   # [B,H,W]
    gu = keyed_uniform(keys, _P_GLOB, shape=(3,))

    def rng(lohi, x):
        return lohi[0] + (lohi[1] - lohi[0]) * x

    photon_scale = 10.0 ** rng(prior.snr_scale_log10_range, gu[:, 0])
    return SceneBatch(
        scene_key=keys, comp_mask=comp_mask, family=torch.where(comp_mask, fam_out, torch.full_like(fam, -1)),
        ex_peak=keep(ex_peak, 400.0), ex_sigma=keep(ex_fwhm / FWHM_TO_SIGMA, 20.0),
        ex2_peak=keep(ex2_peak, 400.0), ex2_sigma=keep(ex2_fwhm / FWHM_TO_SIGMA, 20.0),
        ex2_weight=keep(w2, 0.0), em_peak=keep(em_peak, 500.0),
        em_sigma_l=keep(sig_l, 20.0), em_sigma_r=keep(sig_r, 20.0), brightness=keep(brightness, 0.0),
        abundance=abundance, region_map=region_map, n_regions=R, turbidity=turbidity,
        scatter_gain=rng(prior.scatter_gain_range, gu[:, 1]), ife_strength=rng(prior.ife_strength_range, gu[:, 2]),
        photon_scale=photon_scale,
    )
