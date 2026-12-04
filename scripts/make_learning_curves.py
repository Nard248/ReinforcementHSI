#!/usr/bin/env python
"""Learning-curve figures of the report: return vs steps (11) and capture@5 vs steps (12).

    python scripts/make_learning_curves.py [--results results/rl_course] [--out figures]

Reads <results>/{ppo,sac,td3}_s{0,1,2}/progress.csv and <results>/eval_models.csv. Writes PNG (200 dpi) + PDF.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS = Path("results/rl_course")   # directory with the per-run progress.csv and eval_models.csv
OUT = Path("figures")

C = {"ppo": "#1f77b4", "sac": "#d62728", "td3": "#2ca02c", "rand": "#7f7f7f"}
NAME = {"ppo": "PPO", "sac": "SAC", "td3": "TD3"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 14,
                     "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12, "figure.facecolor": "white",
                     "savefig.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False})


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=200)
    fig.savefig(OUT / f"{stem}.pdf")
    plt.close(fig)
    print("wrote", OUT / f"{stem}.png")


def _steps_figure(stem, title_txt, ylab, tcol, ecol, rcol, legend_loc="lower right", legend_ncol=1):
    runs = {a: [pd.read_csv(MODELS / f"{a}_s{s}" / "progress.csv") for s in range(3)] for a in ("ppo", "sac", "td3")}
    ev = pd.read_csv(MODELS / "eval_models.csv")
    rv = ev[(ev.agent == "random_nostop") & (ev.suite == "val_id")][rcol].values[0]
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 5.0), sharey=True)
    finals = {}
    for ax, col, ttl, smooth in [(axes[0], tcol, "Training episodes (moving average)", 5),
                                 (axes[1], ecol, "Evaluation on 64 fixed validation scenes", 1)]:
        for a, dfs in runs.items():
            series = []
            for d in dfs:
                d = d.dropna(subset=[col])
                y = d[col].rolling(smooth, min_periods=1).mean().to_numpy() if smooth > 1 else d[col].to_numpy()
                series.append((d["timesteps"].to_numpy(float), y))
            g = np.linspace(max(t[0] for t, _ in series), min(t[-1] for t, _ in series), 200)
            ys = np.stack([np.interp(g, t, y) for t, y in series])
            m, sd = ys.mean(0), ys.std(0)
            ax.plot(g / 1e3, m, color=C[a], lw=2.8, label=f"{NAME[a]} (3 seeds)")
            ax.fill_between(g / 1e3, m - sd, m + sd, color=C[a], alpha=0.18)
            if col == ecol:
                finals[a] = (m[-1], float(np.mean([y[-1] for _, y in series])))
        if col == ecol:
            ax.axhline(rv, color=C["rand"], ls="--", lw=2.4, label="random measurement")
        ax.set_xlabel("environment steps (thousands)", fontsize=14)
        ax.set_title(ttl, fontsize=15, fontweight="bold"); ax.grid(alpha=0.3); ax.set_xlim(0, 300)
    axes[0].set_ylabel(ylab, fontsize=14)
    axes[1].tick_params(labelleft=True)
    axes[1].legend(loc=legend_loc, fontsize=12, ncol=legend_ncol)
    fig.suptitle(title_txt, fontsize=17, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, stem)
    print(stem, "eval final mean at end of grid (mean-of-seed-lasts):", {a: tuple(round(float(x), 4) for x in v) for a, v in finals.items()}, "random", round(float(rv), 4))


def fig_reward_steps():
    _steps_figure("11_reward_vs_steps", "Episode return vs. environment steps", "episode return",
                  "train_return", "eval_return", "return", legend_loc="lower right", legend_ncol=2)


def fig_capture_steps():
    _steps_figure("12_capture_vs_steps", "Capture@5 vs. environment steps", "capture@5 (higher is better)",
                  "train_final_capture", "eval_final_capture", "final_capture")


def fig_reward_steps():
    _steps_figure("11_reward_vs_steps", "Episode return vs. environment steps", "episode return",
                  "train_return", "eval_return", "return", legend_loc="lower right", legend_ncol=2)


def fig_capture_steps():
    _steps_figure("12_capture_vs_steps", "Capture@5 vs. environment steps", "capture@5 (higher is better)",
                  "train_final_capture", "eval_final_capture", "final_capture")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(MODELS))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    MODELS, OUT = Path(a.results), Path(a.out)
    OUT.mkdir(parents=True, exist_ok=True)
    fig_reward_steps()
    fig_capture_steps()
