#!/usr/bin/env python
"""Measurement-spread diagnostic: do PPO / SAC / TD3 cluster their measurements?

    OMP_NUM_THREADS=1 python scripts/measurement_spread.py --runs runs/main \
        --suite test_id --episodes 200 --device cpu --out runs/main/measurement_spread.csv

For every ``<runs>/<algo>_s<seed>/model.zip`` the deterministic policy is run on the same fixed first ``--episodes``
scenes of ``--suite`` (same loop as ``active_eem.gym_env.evaluate_fixed``, but the measured positions and the
ground-truth centres are read from the env afterwards) plus the ``random_nostop`` baseline of ``eval_models.py``.

Coordinates: all spreads and distances are in NORMALISED coordinates, each axis mapped to [0, 1] by the profile's
ex_range (300-520 nm) / em_range (400-780 nm). Distinct cells: measured (ex, em) rounded to the evaluation grid
(``eval_step_nm``, 5 nm); the continuous env does not snap measurements, so this is a rounding.
Ground-truth centres (``env.gt.centres`` [nm], restricted to ``env.gt.centre_mask``) are available per scene; the
privileged ground truth is used for this analysis only.

Per-episode CSV columns: runs, agent, seed, suite, episode, return, final_capture, n_measured, mean_pairwise,
n_cells, n_centres, centre_min_dist, centre_hit_frac. ``centre_hit_frac`` = fraction of true centres with a
measurement within ``--radius`` (default 0.05, Euclidean in normalised coords). Stdout: mean +- std over seeds per
(runs, agent).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

STATS = ("return", "final_capture", "n_measured", "mean_pairwise", "n_cells", "centre_min_dist", "centre_hit_frac")
COLUMNS = ("runs", "agent", "seed", "suite", "episode", *STATS[:5], "n_centres", *STATS[5:])


# ----------------------------------------------------------------------------- pure functions
def normalise(points_nm: np.ndarray, ex_range: Sequence[float], em_range: Sequence[float]) -> np.ndarray:
    """[N,2] (ex, em) in nm -> [N,2] in [0,1] per axis."""
    p = np.asarray(points_nm, dtype=float).reshape(-1, 2)
    lo = np.array([ex_range[0], em_range[0]], dtype=float)
    hi = np.array([ex_range[1], em_range[1]], dtype=float)
    return (p - lo) / (hi - lo)


def mean_pairwise_distance(pts: np.ndarray) -> float:
    """Mean Euclidean distance over all unordered pairs of [N,2] points; nan if N == 0, 0 if N == 1."""
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    n = len(pts)
    if n == 0:
        return float("nan")
    if n == 1:
        return 0.0
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    return float(d[np.triu_indices(n, 1)].mean())


def n_distinct_cells(points_nm: np.ndarray, step_nm: float) -> int:
    """Number of distinct cells of the grid with spacing ``step_nm`` (nm points rounded to the nearest node)."""
    p = np.asarray(points_nm, dtype=float).reshape(-1, 2)
    if len(p) == 0:
        return 0
    return len({(int(i), int(j)) for i, j in np.rint(p / step_nm)})


def centre_distances(pts: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """[K] distance from every true centre to its nearest measurement (inf if there are no measurements)."""
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    centres = np.asarray(centres, dtype=float).reshape(-1, 2)
    if len(centres) == 0:
        return np.zeros(0)
    if len(pts) == 0:
        return np.full(len(centres), np.inf)
    return np.linalg.norm(centres[:, None, :] - pts[None, :, :], axis=-1).min(axis=1)


def centre_hit_fraction(pts: np.ndarray, centres: np.ndarray, radius: float) -> float:
    """Fraction of centres with at least one measurement within ``radius`` (nan if there are no centres)."""
    d = centre_distances(pts, centres)
    return float("nan") if len(d) == 0 else float((d <= radius).mean())


def episode_stats(pts_nm: np.ndarray, centres_nm: np.ndarray, ex_range, em_range, step_nm: float,
                  radius: float) -> dict:
    p, c = normalise(pts_nm, ex_range, em_range), normalise(centres_nm, ex_range, em_range)
    d = centre_distances(p, c)
    return {"n_measured": len(p), "mean_pairwise": mean_pairwise_distance(p),
            "n_cells": n_distinct_cells(pts_nm, step_nm), "n_centres": len(c),
            "centre_min_dist": float(d.mean()) if len(d) else float("nan"),
            "centre_hit_frac": centre_hit_fraction(p, c, radius)}


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Per-episode rows -> mean over episodes per seed -> mean +- std over seeds per (runs, agent)."""
    per_seed = df.groupby(["runs", "agent", "seed"], sort=False)[list(STATS)].mean().reset_index()
    g = per_seed.groupby(["runs", "agent"], sort=False)
    out = g.size().rename("n_seeds").to_frame()
    for m in STATS:
        out[m] = [f"{a:.3f} +- {0.0 if np.isnan(s) else s:.3f}" for a, s in zip(g[m].mean(), g[m].std())]
    return out.reset_index()


# ----------------------------------------------------------------------------- environment side
def run_policy(predict, n_episodes: int, suite: str, device: str, radius: float) -> list[dict]:
    """Same loop as ``evaluate_fixed``; returns one stats dict per episode (incl. return and final_capture)."""
    from active_eem.gym_env import DEFAULT_CONFIG, EEMVecEnv
    import torch

    venv = EEMVecEnv(n_episodes, device, 0, DEFAULT_CONFIG, None, suite=suite, auto_reset=False)
    env = venv.env
    with torch.no_grad():
        obs = venv.reset()
        rets, caps = np.full(n_episodes, np.nan), np.full(n_episodes, np.nan)
        for _ in range(env.t_max + 2):
            if bool(env.done.all()):
                break
            obs, _r, _d, infos = venv.step(predict(obs))
            for i, inf in enumerate(infos):
                if "episode" in inf:
                    rets[i], caps[i] = inf["episode"]["r"], inf.get("final_capture", np.nan)
    meas = env.meas_ex_em.cpu().numpy()
    mask = env.token_mask.cpu().numpy()
    cen = env.gt.centres.cpu().numpy()
    cmask = env.gt.centre_mask.cpu().numpy()
    step = float(venv.profile.eval_step_nm)
    rows = []
    for i in range(n_episodes):
        s = episode_stats(meas[i][mask[i]], cen[i][cmask[i]], venv.profile.ex_range, venv.profile.em_range,
                          step, radius)
        rows.append({"episode": i, "return": float(rets[i]), "final_capture": float(caps[i]), **s})
    return rows


def main(argv: Optional[Sequence[str]] = None) -> pd.DataFrame:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", "--models-dir", dest="runs", nargs="+", required=True, help="dirs holding <algo>_s<seed>/model.zip")
    ap.add_argument("--suite", default="test_id")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--radius", type=float, default=0.05, help="centre-hit radius, normalised coords")
    ap.add_argument("--out", required=True, help="per-episode CSV path")
    ap.add_argument("--baselines", action=argparse.BooleanOptionalAction, default=True,
                    help="add random_nostop (run once, listed under runs='baseline')")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import eval_models as em

    rows = []

    def add(runs, agent, seed, factory):
        for r in run_policy(factory(), a.episodes, a.suite, a.device, a.radius):
            rows.append({"runs": runs, "agent": agent, "seed": seed, "suite": a.suite, **r})
        sub = [r for r in rows if r["runs"] == runs and r["agent"] == agent and r["seed"] == seed]
        print(f"{runs} {agent} s{seed}: return {np.mean([r['return'] for r in sub]):.3f} capture "
              f"{np.mean([r['final_capture'] for r in sub]):.3f} pairwise "
              f"{np.nanmean([r['mean_pairwise'] for r in sub]):.3f}", flush=True)

    for d in a.runs:
        for agent, seed, factory in em.agents(Path(d), False):
            add(d, agent, seed, factory)
    if a.baselines:
        add("baseline", "random_nostop", -1, lambda: em.random_policy(0, em.NEVER_STOP))
    if not rows:
        raise SystemExit("no <algo>_s<seed>/model.zip found under the given --runs")
    df = pd.DataFrame(rows, columns=list(COLUMNS))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summarize(df).to_string(index=False))
    print(out)
    return df


if __name__ == "__main__":
    main()
