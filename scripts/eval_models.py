#!/usr/bin/env python
"""Score trained SB3 models and reference policies on the fixed scenes of several test suites.

    python scripts/eval_models.py --runs runs/main --episodes 200 --device cpu

For every ``<runs>/<algo>_s<seed>/model.zip`` (algo in ppo/sac/td3) the deterministic policy is run on the first
``--episodes`` scenes of each suite (identical for every policy, see ``active_eem.gym_env.evaluate_fixed``). Baselines:
``random_nostop`` (uniform ex/em, stop action fixed to -1 so the episode runs until the budget ends) and ``random``
(all three action dims uniform), both seeded with numpy seed 0. Writes a CSV (agent, seed, suite, return,
final_capture, n_measured, seconds) and prints mean +- std over seeds per (agent, suite). Each suite holds 1e6 scenes,
so ``--episodes`` is not clamped.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from active_eem.gym_env import evaluate_fixed

NEVER_STOP = -1.0          # stop = (a2 + 1) / 2 and the simulator stops when a2 > 0
SUITES = ("val_id", "test_id", "test_ood_family", "test_ood_k", "test_lowsnr")
METRICS = ("return", "final_capture", "n_measured", "seconds")


def _classes():
    from stable_baselines3 import PPO, SAC, TD3
    return {"ppo": PPO, "sac": SAC, "td3": TD3}


def random_policy(seed: int = 0, stop: Optional[float] = None):
    rng = np.random.default_rng(seed)

    def predict(obs: np.ndarray) -> np.ndarray:
        a = rng.uniform(-1.0, 1.0, (len(obs), 3)).astype(np.float32)
        if stop is not None:
            a[:, 2] = stop
        return a
    return predict


def agents(runs: Path, baselines: bool):
    """Yield (agent, seed, predict_factory); the factory is called once per suite so baselines restart their RNG."""
    cls = _classes()
    for zp in sorted(runs.glob("*_s*/model.zip")):
        algo, seed = zp.parent.name.rsplit("_s", 1)
        if algo not in cls:
            continue
        model = cls[algo].load(str(zp), device="cpu")
        yield algo, int(seed), (lambda m=model: (lambda obs: m.predict(obs, deterministic=True)[0]))
    if baselines:
        yield "random_nostop", None, lambda: random_policy(0, NEVER_STOP)
        yield "random", None, lambda: random_policy(0)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["agent", "suite"], sort=False)
    out = g.size().rename("n_seeds").to_frame()
    for m in METRICS[:3]:
        out[m] = [f"{a:.3f} +- {0.0 if np.isnan(s) else s:.3f}" for a, s in zip(g[m].mean(), g[m].std())]
    return out.reset_index()


def main(argv: Optional[Sequence[str]] = None) -> pd.DataFrame:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", "--models-dir", dest="runs", default="runs/main",
                    help="directory with <algo>_s<seed>/model.zip")
    ap.add_argument("--suites", nargs="+", default=list(SUITES))
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None, help="CSV path (default <runs>/eval_models.csv)")
    ap.add_argument("--baselines", action=argparse.BooleanOptionalAction, default=True)
    a = ap.parse_args(argv)
    runs = Path(a.runs)
    rows = []
    for agent, seed, factory in agents(runs, a.baselines):
        for suite in a.suites:
            t0 = time.time()
            r = evaluate_fixed(factory(), a.episodes, suite, a.device)
            rows.append({"agent": agent, "seed": "" if seed is None else seed, "suite": suite, **r})
            print(f"{agent} s{rows[-1]['seed']} {suite}: return {r['return']:.3f} capture {r['final_capture']:.3f} "
                  f"({time.time() - t0:.1f}s)", flush=True)
    if not rows:
        raise SystemExit(f"no <algo>_s<seed>/model.zip under {a.runs} and baselines disabled")
    df = pd.DataFrame(rows, columns=["agent", "seed", "suite", *METRICS])
    out = Path(a.out) if a.out else runs / "eval_models.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summarize(df).to_string(index=False))
    print(out)
    return df


if __name__ == "__main__":
    main()
