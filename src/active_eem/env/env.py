"""Batched active-EEM environment: B parallel episodes on one device, no Python loop over B.

An episode: a hidden simulated scene (``sim``); the agent repeatedly picks an (excitation, emission) cell, the
simulator returns one calibrated image, and the episode ends on STOP, ``n_max`` measurements, an exhausted seconds
budget (no affordable measurement left) or ``t_max`` measurements. Two action settings:

* discrete (``led_lctf_8x31``, ``led_vis_12x36``): ``int64 [B]``; ``c < N`` measures cell ``c = i_ex * n_em + i_em``,
  ``c == N`` is STOP. Illegal actions (infeasible, already measured, unaffordable) are treated as STOP, or raise when
  ``debug=True`` / env var ``ACTIVE_EEM_DEBUG=1``.
* continuous (``tunable_continuous``): ``float [B,3] = (ex_nm, em_nm, stop)``. ex / em are clamped to the ranges; an
  infeasible em is projected (``max(em, ex + gap + 5)``, then ``+ w + 5`` past the second-order band, then below the
  band at ``2 ex - w - 5``); if nothing is legal, or ``stop > 0.5``, or the cost exceeds the seconds left, the action is
  a STOP (the unaffordable / unprojectable case also sets ``StepInfo.projected`` False).

Conventions
-----------
* ``step`` returns ``done`` cumulatively: once an episode is done it stays done, later steps are no-ops with zero
  reward. ``env.was_active`` (bool [B]) tells which episodes were still running at the start of the last step.
* There is no auto-reset; call ``reset_done(mask)`` (default: all finished episodes) to re-sample those episodes.
* Returned ``Obs`` tensors are fresh copies (safe to store in a rollout buffer); ``cand_feats`` is shared and static.
* Measurement noise is keyed on ``(scene_key, cell_code, repeat)`` where ``repeat`` is the number of earlier
  measurements of the same cell in the episode (always 0 in discrete mode, where a cell is measured once). The first
  measurement of a cell in a scene therefore has the same noise whatever the agent or the order, so agents are
  compared on identical data; the same keys and actions reproduce the same observations and rewards.
* ``discovery_info`` is expressed in units of the reference discrete profile (``led_lctf_8x31``): the information map
  is scaled by ``n_feasible(profile) / n_feasible(reference)`` so that the cost / info trade-off of a given
  ``RewardConfig`` is comparable between the discrete and the continuous setting.
* Reward terms (``StepInfo.terms``): ``cost_s`` (seconds of the measurement, == ``sim.profiles.cost_s``), ``measured``,
  ``discovery_info`` and ``discovery_centre``; ``env_reward = w_discovery_info * discovery_info + w_discovery_centre *
  discovery_centre - w_cost_per_s * cost_s - w_step * measured``.
* The training key stream is ``TRAIN_KEY_BASE + key_offset + cursor`` (cursor advances by the number of re-sampled
  episodes); ``seed`` only sets ``key_offset = seed * 1e9`` so that different seeds see different scenes.
"""
from __future__ import annotations

import dataclasses
import os
import time
from typing import Optional

import torch

from ..interfaces import (EM_NORM_RANGE, EX_NORM_RANGE, IMG_H, IMG_W, K_MAX, TOL_NM, D_TOKEN, EnvConfig,
                          GroundTruthBatch, Obs, PriorConfig, SceneBatch, StepInfo)
from ..sim.forward import measure
from ..sim.prior import index_scenes, sample_scenes
from ..sim.profiles import (cell_code, cost_s, eval_axes, eval_feasible, eval_grid, exposure_s, feasible, get_profile)
from ..sim.rng import keyed_uniform
from ..sim.suites import TRAIN_KEY_BASE, suite_keys, suite_prior
from ..sim.truth import compute_truth
from . import observation as ob

__all__ = ["BatchedEEMEnv", "benchmark", "selftest", "PRIV_GRID", "NOVELTY_NM"]

PRIV_GRID = 16               # continuous privileged info map is pooled to PRIV_GRID x PRIV_GRID
NOVELTY_NM = 10.0            # continuous discovery gating window (both axes)
_BUDGET_CTR = 0xB0D6E7       # RNG counters for the per-episode budgets
_NMAX_CTR = 0xB0D6E8
_EPS_S = 1e-6


def _pool_matrix(n_in: int, n_out: int, device) -> torch.Tensor:
    """[n_out, n_in] adaptive-average-pooling weights (device-agnostic replacement for adaptive_avg_pool2d)."""
    m = torch.zeros(n_out, n_in)
    for i in range(n_out):
        lo = (i * n_in) // n_out
        hi = -((-(i + 1) * n_in) // n_out)
        m[i, lo:hi] = 1.0 / (hi - lo)
    return m.to(device)


class BatchedEEMEnv:
    """Batched active-EEM environment. See the module docstring for the conventions."""

    def __init__(self, cfg: EnvConfig, device="cpu", seed: int = 0, debug: Optional[bool] = None) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.profile = get_profile(cfg.profile)
        self.kind = self.profile.kind
        self.discrete = self.kind == "discrete"
        self.B = int(cfg.batch_size)
        self.t_max = int(cfg.t_max)
        self.debug = bool(int(os.environ.get("ACTIVE_EEM_DEBUG", "0"))) if debug is None else bool(debug)
        self._key_offset = int(seed) * 1_000_000_000
        self._cursor = 0
        self._pool = None
        self._pool_pos = 0
        self._pool_chunk = max(256, self.B // 4)
        self._prior: PriorConfig = cfg.prior

        dev = self.device
        self.eval_grid = eval_grid(self.profile, dev)                 # [E,2]
        self.eval_feasible = eval_feasible(self.profile, dev)         # bool [E]
        self.n_cells = int(self.eval_grid.shape[0])                   # N (discrete) / E (continuous)
        self.n_actions = self.n_cells if self.discrete else 0
        ex_ax, em_ax = eval_axes(self.profile, dev)
        self._ex_axis, self._em_axis = ex_ax, em_ax
        self._n_ex, self._n_em = int(ex_ax.shape[0]), int(em_ax.shape[0])
        self._step_ex = float(ex_ax[1] - ex_ax[0]) if self._n_ex > 1 else 1.0
        self._step_em = float(em_ax[1] - em_ax[0]) if self._n_em > 1 else 1.0
        self.eval_exposure = exposure_s(self.profile, self.eval_grid[:, 0])   # [E]
        self.n_feasible = int(self.eval_feasible.sum())
        self.info_scale = float(self.n_feasible) / float(_reference_n_feasible())   # discovery_info units, see docstring
        fi = torch.nonzero(self.eval_feasible).squeeze(1)
        self._default_ex = self.eval_grid[fi[0], 0].clone()
        self._default_em = self.eval_grid[fi[0], 1].clone()
        self.cand_feats: Optional[torch.Tensor] = ob.candidate_features(self.profile, dev) if self.discrete else None
        if not self.discrete:
            self._pool_ex = _pool_matrix(self._n_ex, PRIV_GRID, dev)
            self._pool_em = _pool_matrix(self._n_em, PRIV_GRID, dev)
        self.d_priv = (self.n_cells if self.discrete else PRIV_GRID * PRIV_GRID) + 3 * K_MAX
        self._ar = torch.arange(self.B, device=dev)
        self.scenes: Optional[SceneBatch] = None
        self.gt: Optional[GroundTruthBatch] = None

    # ------------------------------------------------------------------ state allocation
    def _alloc(self, B: int) -> None:
        dev, T = self.device, self.t_max
        self.B = B
        self._ar = torch.arange(B, device=dev)
        self.tokens = torch.zeros(B, T, D_TOKEN, device=dev)
        self.token_mask = torch.zeros(B, T, dtype=torch.bool, device=dev)
        self.meas_ex_em = torch.zeros(B, T, 2, device=dev)
        self.hist_info = torch.zeros(B, T, device=dev)
        self.images = torch.zeros(B, T, IMG_H, IMG_W, device=dev) if self.cfg.return_images else None
        self.seconds_used = torch.zeros(B, device=dev)
        self.n_measured = torch.zeros(B, dtype=torch.int64, device=dev)
        self.done = torch.zeros(B, dtype=torch.bool, device=dev)
        self.was_active = torch.ones(B, dtype=torch.bool, device=dev)
        self.last_ex = torch.full((B,), float("nan"), device=dev)
        self.last_em = torch.full((B,), float("nan"), device=dev)
        self.visited = torch.zeros(B, self.n_cells if self.discrete else 1, dtype=torch.bool, device=dev)
        self.hit = torch.zeros(B, K_MAX, dtype=torch.bool, device=dev)
        self.budget_s = torch.ones(B, device=dev)
        self.n_max = torch.ones(B, dtype=torch.int64, device=dev)
        self._mask: Optional[torch.Tensor] = None

    def _draw_budgets(self, keys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lo, hi = self.cfg.budget_s_range
        u1 = keyed_uniform(keys, _BUDGET_CTR)
        budget = torch.exp(torch.log(torch.tensor(lo, device=keys.device)) + u1 * (
            torch.log(torch.tensor(hi, device=keys.device)) - torch.log(torch.tensor(lo, device=keys.device))))
        nlo, nhi = self.cfg.n_max_range
        u2 = keyed_uniform(keys, _NMAX_CTR)
        n_max = (nlo + torch.floor(u2 * (nhi - nlo + 1)).long()).clamp(nlo, min(nhi, self.t_max))
        return budget, n_max

    def _next_train_keys(self, n: int) -> torch.Tensor:
        start = TRAIN_KEY_BASE + self._key_offset + self._cursor
        self._cursor += int(n)
        return torch.arange(n, dtype=torch.int64, device=self.device) + start

    def _take_pool(self, n: int):
        """``n`` fresh training scenes (+ truth + keys) from a pool that is sampled in fixed-size chunks.

        Partial resets request a different ``n`` almost every step; sampling in fixed chunk sizes keeps tensor shapes
        constant (no kernel / graph re-compilation on MPS, fewer launches on CUDA) and amortises ``compute_truth``.
        Keys come from the training stream in order, so the result is deterministic given the seed and call order."""
        parts = []
        need = n
        while need > 0:
            if self._pool is None or self._pool_pos >= self._pool[2].shape[0]:
                keys = self._next_train_keys(self._pool_chunk)
                sc = sample_scenes(self._prior, keys, self.device)
                self._pool = (sc, compute_truth(sc, self.profile, self._prior), keys)
                self._pool_pos = 0
            sc, gt, keys = self._pool
            k = min(need, keys.shape[0] - self._pool_pos)
            sl = slice(self._pool_pos, self._pool_pos + k)
            parts.append((index_scenes(sc, sl), gt, keys[sl], sl))
            self._pool_pos += k
            need -= k
        scs = [p[0] for p in parts]
        keys_o = torch.cat([p[2] for p in parts])
        sc_o = scs[0] if len(scs) == 1 else SceneBatch(**{f.name: torch.cat([getattr(x, f.name) for x in scs])
                                                         for f in dataclasses.fields(SceneBatch)})
        gt_fields = {f.name: torch.cat([getattr(p[1], f.name)[p[3]] for p in parts])
                     for f in dataclasses.fields(GroundTruthBatch) if f.name not in ("eval_grid", "eval_feasible")}
        gt_o = GroundTruthBatch(eval_grid=self.eval_grid, eval_feasible=self.eval_feasible, **gt_fields)
        return sc_o, gt_o, keys_o

    # ------------------------------------------------------------------ reset
    @torch.no_grad()
    def reset(self, keys: Optional[torch.Tensor] = None, suite: Optional[str] = None,
              scenes: Optional[SceneBatch] = None, gt: Optional[GroundTruthBatch] = None) -> Obs:
        """Sample a fresh batch. ``keys`` default to the next training keys (or the first ``B`` keys of ``suite``);
        ``suite`` also selects that suite's prior. The batch size follows ``keys`` if given. ``scenes`` + ``gt``
        (both, matching ``keys``, on the env device) replace sampling with stored scenes (``datasets.load_suite``)."""
        self._prior = suite_prior(suite, self.cfg.prior) if suite is not None else self.cfg.prior
        self._pool = None
        if keys is None:
            keys = suite_keys(suite, self.B, self.device) if suite is not None else self._next_train_keys(self.B)
        keys = keys.to(self.device, torch.int64).reshape(-1)
        self._alloc(int(keys.shape[0]))
        if scenes is not None and gt is not None:
            if not torch.equal(scenes.scene_key.to(self.device), keys):
                raise ValueError("stored scenes do not match the requested keys")
            self.scenes, self.gt = scenes, gt
        else:
            self.scenes = sample_scenes(self._prior, keys, self.device)
            self.gt = compute_truth(self.scenes, self.profile, self._prior)
        self.budget_s, self.n_max = self._draw_budgets(keys)
        self._refresh_done()
        return self._obs()

    @torch.no_grad()
    def reset_done(self, done_mask: Optional[torch.Tensor] = None, keys: Optional[torch.Tensor] = None) -> Obs:
        """Re-sample only the episodes in ``done_mask`` (default: ``self.done``) with new training keys (or ``keys``)
        and return the full observation of the whole batch. Unfinished episodes are untouched."""
        m = (self.done if done_mask is None else done_mask.to(self.device)).bool()
        idx = torch.nonzero(m).squeeze(1)
        n = int(idx.numel())
        if n == 0:
            return self._obs()
        if keys is None:
            sc, gt, new_keys = self._take_pool(n)
        else:
            new_keys = keys.to(self.device, torch.int64).reshape(-1)
            if new_keys.shape[0] != n:
                raise ValueError(f"need {n} keys, got {new_keys.shape[0]}")
            sc = sample_scenes(self._prior, new_keys, self.device)
            gt = compute_truth(sc, self.profile, self._prior)
        for f in dataclasses.fields(SceneBatch):
            getattr(self.scenes, f.name)[idx] = getattr(sc, f.name)
        for f in dataclasses.fields(GroundTruthBatch):
            if f.name not in ("eval_grid", "eval_feasible"):
                getattr(self.gt, f.name)[idx] = getattr(gt, f.name)
        budget, n_max = self._draw_budgets(new_keys)
        self.budget_s[idx] = budget
        self.n_max[idx] = n_max
        for buf in (self.tokens, self.meas_ex_em, self.hist_info, self.seconds_used):
            buf[idx] = 0.0
        if self.images is not None:
            self.images[idx] = 0.0
        self.token_mask[idx] = False
        self.n_measured[idx] = 0
        self.done[idx] = False
        self.was_active[idx] = True
        self.last_ex[idx] = float("nan")
        self.last_em[idx] = float("nan")
        self.visited[idx] = False
        self.hit[idx] = False
        self._refresh_done()
        return self._obs()

    # ------------------------------------------------------------------ costs, masks, termination
    def action_costs(self) -> torch.Tensor:
        """[B,E] seconds of measuring each eval cell next, from the current instrument state
        (``sim.profiles.cost_s``; first measurement pays both switches). Discrete: the cost of each action."""
        g = self.eval_grid
        return cost_s(self.profile, self.last_ex[:, None], self.last_em[:, None], g[None, :, 0], g[None, :, 1],
                      self.eval_exposure[None])

    def seconds_left(self) -> torch.Tensor:
        return self.budget_s - self.seconds_used

    def _legal_cells(self) -> torch.Tensor:
        """bool [B,N] feasible AND not yet measured AND affordable (discrete; ignores ``done``)."""
        left = self.seconds_left()
        return self.eval_feasible[None] & ~self.visited & (self.action_costs() <= left[:, None] + _EPS_S)

    def _cheapest_next_cost(self) -> torch.Tensor:
        """[B] lower bound on the cost of any next measurement of a continuous episode (em unchanged)."""
        B = self.B
        started = self.n_measured > 0
        lx = torch.where(started, self.last_ex, self._ex_axis[0].expand(B))
        le = torch.where(started, self.last_em, self._em_axis[0].expand(B))
        cand = torch.cat([self._ex_axis[None].expand(B, -1), lx[:, None]], dim=1)
        c = cost_s(self.profile, lx[:, None], le[:, None], cand, le[:, None].expand_as(cand),
                   exposure_s(self.profile, cand))
        return c.amin(dim=1)

    def _refresh_done(self) -> None:
        """Update ``done`` from n_max / t_max / unaffordable next measurement and cache the discrete action mask."""
        over = (self.n_measured >= self.n_max) | (self.n_measured >= self.t_max)
        if self.discrete:
            legal = self._legal_cells()
            cant = ~legal.any(dim=1)
        else:
            legal = None
            cant = (self.n_measured > 0) & (self._cheapest_next_cost() > self.seconds_left() + _EPS_S)
        self.done = self.done | over | cant
        if self.discrete:
            legal = legal & ~self.done[:, None]
            self._mask = torch.cat([legal, torch.ones(self.B, 1, dtype=torch.bool, device=self.device)], dim=1)

    # ------------------------------------------------------------------ observation
    def _obs(self) -> Obs:
        g = ob.make_globals(self.budget_s, self.seconds_used, self.n_max, self.n_measured, self.t_max,
                            self.last_ex, self.last_em, not self.discrete)
        return Obs(tokens=self.tokens.clone(), token_mask=self.token_mask.clone(), globals=g,
                   action_mask=self._mask.clone() if self.discrete else None, cand_feats=self.cand_feats,
                   images=self.images.clone() if self.images is not None else None,
                   meas_ex_em=self.meas_ex_em.clone())

    def obs(self) -> Obs:
        """Current observation (a fresh copy)."""
        return self._obs()

    def privileged_features(self) -> torch.Tensor:
        """[B, d_priv] critic-only features (never given to the actor). Discrete: info map over the N cells + centres
        (normalised, zero where not in the target set) + centre_mask. Continuous: info map average-pooled to a
        16x16 grid + the same centre features. Scaling: discrete info = info_map * n_feasible (mean 1 over feasible
        cells); continuous info is renormalised to sum to 256 (mean 1 per pooled bin)."""
        gt = self.gt
        B = self.B
        info = gt.info_map * float(self.n_feasible)
        if not self.discrete:
            m = info.reshape(B, self._n_ex, self._n_em)
            info = torch.einsum("pi,bij,qj->bpq", self._pool_ex, m, self._pool_em).reshape(B, -1)
            info = info / info.sum(1, keepdim=True).clamp(min=1e-12) * float(PRIV_GRID * PRIV_GRID)
        cm = gt.centre_mask
        cen = torch.stack([ob.norm_ex(gt.centres[..., 0]), ob.norm_em(gt.centres[..., 1])], dim=-1)
        cen = (cen * cm[..., None].float()).reshape(B, -1)
        return torch.cat([info, cen, cm.float()], dim=1)

    # ------------------------------------------------------------------ helpers for the step
    def _repeat_count(self, ex: torch.Tensor, em: torch.Tensor, meas: torch.Tensor) -> torch.Tensor:
        """int64 [B]: how many earlier measurements of the same cell this episode already holds (noise counter)."""
        if self.discrete:
            return torch.zeros(self.B, dtype=torch.int64, device=self.device)
        prof = self.profile
        code = cell_code(prof, ex, em)                                              # [B]
        hist = cell_code(prof, self.meas_ex_em[..., 0], self.meas_ex_em[..., 1])    # [B,T]
        valid = torch.arange(self.t_max, device=self.device)[None] < self.n_measured[:, None]
        return ((hist == code[:, None]) & valid).sum(dim=1).to(torch.int64)

    def _interp_info(self, ex: torch.Tensor, em: torch.Tensor) -> torch.Tensor:
        """Bilinear interpolation of the info map [B,E] at (ex, em) on the (ex-major) eval grid."""
        B = ex.shape[0]
        n_ex, n_em = self._n_ex, self._n_em
        fi = ((ex - self._ex_axis[0]) / self._step_ex).clamp(0.0, n_ex - 1.0)
        fj = ((em - self._em_axis[0]) / self._step_em).clamp(0.0, n_em - 1.0)
        i0 = fi.floor().long().clamp(max=max(n_ex - 2, 0))
        j0 = fj.floor().long().clamp(max=max(n_em - 2, 0))
        i1, j1 = (i0 + 1).clamp(max=n_ex - 1), (j0 + 1).clamp(max=n_em - 1)
        wi, wj = (fi - i0.float()), (fj - j0.float())
        m = self.gt.info_map

        def g(i: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
            return m.gather(1, (i * n_em + j)[:, None]).squeeze(1)

        return ((1 - wi) * (1 - wj) * g(i0, j0) + (1 - wi) * wj * g(i0, j1)
                + wi * (1 - wj) * g(i1, j0) + wi * wj * g(i1, j1))

    def _project(self, act: torch.Tensor):
        """Continuous action [B,3] -> (ex, em, ok bool [B], projected bool [B], stop_req bool [B])."""
        p = self.profile
        ex = act[:, 0].clamp(p.ex_range[0], p.ex_range[1])
        em0 = act[:, 1].clamp(p.em_range[0], p.em_range[1])
        stop_req = act[:, 2] > 0.5
        ok0 = feasible(p, ex, em0)
        c1 = torch.where(ok0, em0, torch.maximum(em0, ex + p.gap_nm + 5.0))
        c2 = c1 + p.second_order_w_nm + 5.0
        c3 = 2.0 * ex - p.second_order_w_nm - 5.0
        ok1, ok2, ok3 = feasible(p, ex, c1), feasible(p, ex, c2), feasible(p, ex, c3)
        em = torch.where(ok1, c1, torch.where(ok2, c2, torch.where(ok3, c3, em0)))
        ok = ok1 | ok2 | ok3
        return ex, em, ok, ok & ~ok0, stop_req

    @staticmethod
    def _write(buf: torch.Tensor, ar: torch.Tensor, pos: torch.Tensor, new: torch.Tensor, sel: torch.Tensor) -> None:
        cur = buf[ar, pos]
        s = sel.reshape(-1, *([1] * (cur.dim() - 1)))
        buf[ar, pos] = torch.where(s, new.to(cur.dtype), cur)

    # ------------------------------------------------------------------ step
    @torch.no_grad()
    def step(self, action: torch.Tensor):
        """One environment step for all episodes. Returns ``(obs, env_reward [B], done [B], StepInfo)``."""
        prof, dev, B = self.profile, self.device, self.B
        active = ~self.done
        self.was_active = active.clone()
        projected = None
        if self.discrete:
            N = self.n_cells
            a = action.to(dev).long().reshape(B)
            in_range = (a >= 0) & (a <= N)
            legal = self._mask.gather(1, a.clamp(0, N)[:, None]).squeeze(1) & in_range
            is_stop = a == N
            illegal = active & ~is_stop & ~legal
            if self.debug and bool(illegal.any()):
                raise ValueError(f"{int(illegal.sum())} illegal discrete action(s): {a[illegal][:8].tolist()}")
            cell = a.clamp(0, N - 1)
            ex_p, em_p = self.eval_grid[cell, 0], self.eval_grid[cell, 1]
            want = active & ~is_stop & legal
        else:
            act = action.to(dev).float().reshape(B, 3)
            ex_p, em_p, ok, proj, stop_req = self._project(act)
            want = active & ok & ~stop_req
            projected = want & proj
        expo_p = exposure_s(prof, ex_p)
        cost_p = cost_s(prof, self.last_ex, self.last_em, ex_p, em_p, expo_p)
        meas = want & (cost_p <= self.seconds_left() + _EPS_S)
        if projected is not None:
            projected = projected & meas
        ex = torch.where(meas, ex_p, self._default_ex.expand(B))
        em = torch.where(meas, em_p, self._default_em.expand(B))
        x_cal, _adu, sat, expo = measure(self.scenes, ex, em, prof, self._repeat_count(ex, em, meas))
        cost = torch.where(meas, cost_p, torch.zeros_like(cost_p))

        # ---- reward terms
        if self.discrete:
            info_here = self.gt.info_map.gather(1, cell[:, None]).squeeze(1)
            gated = info_here
        else:
            info_here = self._interp_info(ex, em)
            valid = torch.arange(self.t_max, device=dev)[None] < self.n_measured[:, None]
            near = (valid & ((self.meas_ex_em[..., 0] - ex[:, None]).abs() <= NOVELTY_NM)
                    & ((self.meas_ex_em[..., 1] - em[:, None]).abs() <= NOVELTY_NM))
            prev = (self.hist_info * near.float()).amax(dim=1)
            gated = (info_here - prev).clamp(min=0.0)
        zero = torch.zeros(B, device=dev)
        d_info = torch.where(meas, gated * self.info_scale, zero)
        cx, cy = self.gt.centres[..., 0], self.gt.centres[..., 1]
        close = (((cx - ex[:, None]).abs() <= TOL_NM[0]) & ((cy - em[:, None]).abs() <= TOL_NM[1]))
        new_hit = self.gt.centre_mask & ~self.hit & close & meas[:, None]
        d_centre = new_hit.sum(dim=1).float()
        r = self.cfg.reward
        reward = (r.w_discovery_info * d_info + r.w_discovery_centre * d_centre
                  - r.w_cost_per_s * cost - r.w_step * meas.float())

        # ---- state update
        tok = ob.make_tokens(ex, em, expo, x_cal, sat)
        pos = self.n_measured.clamp(max=self.t_max - 1)
        ar = self._ar
        self._write(self.tokens, ar, pos, tok, meas)
        self._write(self.meas_ex_em, ar, pos, torch.stack([ex, em], dim=1), meas)
        self._write(self.hist_info, ar, pos, info_here, meas)
        self._write(self.token_mask, ar, pos, torch.ones(B, dtype=torch.bool, device=dev), meas)
        if self.images is not None:
            self._write(self.images, ar, pos, x_cal, meas)
        if self.discrete:
            cur = self.visited[ar, cell]
            self.visited[ar, cell] = cur | meas
        self.hit = self.hit | new_hit
        self.last_ex = torch.where(meas, ex, self.last_ex)
        self.last_em = torch.where(meas, em, self.last_em)
        self.seconds_used = self.seconds_used + cost
        self.n_measured = self.n_measured + meas.long()
        self.done = self.done | (active & ~meas)          # STOP / illegal / unprojectable / unaffordable
        self._refresh_done()

        terms = {"cost_s": cost, "measured": meas.float(), "discovery_info": d_info, "discovery_centre": d_centre}
        info = StepInfo(terms=terms, seconds_used=self.seconds_used.clone(), n_measured=self.n_measured.clone(),
                        projected=projected)
        return self._obs(), reward, self.done.clone(), info


_REF_PROFILE = "led_lctf_8x31"


def _reference_n_feasible() -> int:
    """Number of feasible eval cells of the reference discrete profile (cached)."""
    global _REF_N
    if _REF_N is None:
        _REF_N = int(eval_feasible(get_profile(_REF_PROFILE), torch.device("cpu")).sum())
    return _REF_N


_REF_N: Optional[int] = None


# --------------------------------------------------------------------------- benchmark / selftest
def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _random_action(env: BatchedEEMEnv, obs: Obs, gen: torch.Generator) -> torch.Tensor:
    B, dev = env.B, env.device
    if env.discrete:
        w = obs.action_mask.float().clone()
        w[:, -1] = 1e-6
        return torch.multinomial(w.cpu(), 1, generator=gen).squeeze(1).to(dev)
    p = env.profile
    u = torch.rand(B, 2, generator=gen).to(dev)
    return torch.stack([p.ex_range[0] + u[:, 0] * (p.ex_range[1] - p.ex_range[0]),
                        p.em_range[0] + u[:, 1] * (p.em_range[1] - p.em_range[0]),
                        torch.zeros(B, device=dev)], dim=1)


@torch.no_grad()
def benchmark(device="cpu", B: int = 1024, n_iter: int = 20) -> dict:
    """Env throughput with uniformly random legal actions (including action sampling and ``reset_done``), per
    profile: ``<profile>_env_steps_per_s`` = B * n_iter / wall time, plus the first ``reset`` time."""
    dev = torch.device(device)
    out: dict = {"device": str(dev), "B": B, "n_iter": n_iter}
    gen = torch.Generator().manual_seed(0)
    for name in ("led_lctf_8x31", "tunable_continuous"):
        env = BatchedEEMEnv(EnvConfig(profile=name, batch_size=B), dev)
        t0 = time.perf_counter()
        obs = env.reset()
        _sync(dev)
        out[f"{name}_reset_s"] = time.perf_counter() - t0
        for _ in range(2):                                   # warm-up
            obs, _, done, _ = env.step(_random_action(env, obs, gen))
            obs = env.reset_done(done)
        _sync(dev)
        t0 = time.perf_counter()
        for _ in range(n_iter):
            obs, _, done, _ = env.step(_random_action(env, obs, gen))
            obs = env.reset_done(done)
        _sync(dev)
        dt = time.perf_counter() - t0
        out[f"{name}_env_steps_per_s"] = B * n_iter / dt
        out[f"{name}_s_per_step"] = dt / n_iter
    return out


@torch.no_grad()
def selftest(device="cpu") -> None:
    """Tiny episode per profile: shapes, finiteness, budget termination, determinism. Raises on failure."""
    dev = torch.device(device)
    for name in ("led_lctf_8x31", "tunable_continuous"):
        cfg = EnvConfig(profile=name, batch_size=8, budget_s_range=(2.0, 6.0), n_max_range=(3, 6))
        keys = torch.arange(8, dtype=torch.int64, device=dev) + TRAIN_KEY_BASE
        runs = []
        for _ in range(2):
            env = BatchedEEMEnv(cfg, dev, debug=True)
            obs = env.reset(keys)
            gen = torch.Generator().manual_seed(1)
            rewards = []
            for _ in range(cfg.t_max):
                obs, rew, done, info = env.step(_random_action(env, obs, gen))
                assert torch.isfinite(rew).all() and torch.isfinite(obs.tokens).all(), f"{name}: non-finite"
                rewards.append(rew)
                if bool(done.all()):
                    break
            assert bool(done.all()), f"{name}: episodes did not terminate"
            assert bool((info.seconds_used <= env.budget_s + 1e-4).all()), f"{name}: budget exceeded"
            assert env.privileged_features().shape == (8, env.d_priv), f"{name}: d_priv"
            runs.append((obs.tokens, torch.stack(rewards)))
        assert torch.equal(runs[0][0], runs[1][0]) and torch.equal(runs[0][1], runs[1][1]), f"{name}: not deterministic"


if __name__ == "__main__":  # pragma: no cover
    selftest()
    print(benchmark("cpu", 256, 5))
