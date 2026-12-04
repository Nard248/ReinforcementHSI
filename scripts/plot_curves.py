#!/usr/bin/env python
"""Plot learning curves (mean +- std over seeds) from the CSVs written by train_sb3.py.

    python scripts/plot_curves.py --runs results/rl_course --out figures/plots

Writes ``reward_vs_timestep.png`` (left: training episode return, right: fixed-scene evaluation return) and
``final_capture_vs_timestep.png`` (same layout, info-capture@5 of the label-free report).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COLORS = {"ppo": "#1f77b4", "sac": "#d62728", "td3": "#2ca02c"}


def load_runs(root: Path) -> dict[str, list[pd.DataFrame]]:
    runs: dict[str, list[pd.DataFrame]] = {}
    for csv in sorted(Path(root).glob("*_s*/progress.csv")):
        algo = csv.parent.name.rsplit("_s", 1)[0]
        runs.setdefault(algo, []).append(pd.read_csv(csv))
    return runs


def _curve(dfs: list[pd.DataFrame], col: str, smooth: int, grid_n: int = 200):
    """Interpolate every seed's (non-NaN) ``col`` onto a common timestep grid; returns grid, mean, std, n_seeds."""
    series = []
    for d in dfs:
        d = d.dropna(subset=[col])
        if len(d) < 2:
            continue
        y = d[col].rolling(smooth, min_periods=1).mean().to_numpy() if smooth > 1 else d[col].to_numpy()
        series.append((d["timesteps"].to_numpy(float), y))
    if not series:
        return None
    hi = min(s[0][-1] for s in series)
    lo = max(s[0][0] for s in series)
    g = np.linspace(lo, hi, grid_n)
    ys = np.stack([np.interp(g, t, y) for t, y in series])
    return g, ys.mean(0), ys.std(0), len(series)


def plot(runs: dict[str, list[pd.DataFrame]], what: str, out: Path, smooth: int = 5) -> Path:
    cols = {"reward": ("train_return", "eval_return", "Episode return"),
            "final_capture": ("train_final_capture", "eval_final_capture", "Final information capture@5")}[what]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    for ax, col, title in ((axes[0], cols[0], f"Training (rolling mean of {smooth} rows)"),
                           (axes[1], cols[1], "Evaluation (fixed validation scenes, deterministic)")):
        for algo, dfs in sorted(runs.items()):
            c = _curve(dfs, col, smooth if col.startswith("train") else 1)
            if c is None:
                continue
            g, m, s, n = c
            ax.plot(g, m, color=COLORS.get(algo), label=f"{algo.upper()} (n={n} seeds)")
            ax.fill_between(g, m - s, m + s, color=COLORS.get(algo), alpha=0.2)
        ax.set_xlabel("Environment timesteps")
        ax.set_ylabel(cols[2])
        ax.set_title(title)
        ax.grid(alpha=0.3)
        if ax.has_data():
            ax.legend()
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main(argv: Optional[Sequence[str]] = None) -> list[Path]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="results/rl_course")
    ap.add_argument("--out", default=None, help="output directory (default figures/plots)")
    ap.add_argument("--smooth", type=int, default=5)
    a = ap.parse_args(argv)
    runs = load_runs(Path(a.runs))
    if not runs:
        raise SystemExit(f"no <algo>_s<seed>/progress.csv found under {a.runs}")
    out = Path(a.out) if a.out else Path("figures/plots")
    paths = [plot(runs, "reward", out / "reward_vs_timestep.png", a.smooth),
             plot(runs, "final_capture", out / "final_capture_vs_timestep.png", a.smooth)]
    for p in paths:
        print(p)
    return paths


if __name__ == "__main__":
    main()
