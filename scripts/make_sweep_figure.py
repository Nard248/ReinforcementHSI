#!/usr/bin/env python
"""Hyperparameter-study figure (report Figure 7): final capture@5 per variant on two test sets.

    python scripts/make_sweep_figure.py [--results results] [--out figures]

Reads <results>/rl_course/eval_models.csv (defaults, 3 seeds) and <results>/rl_course_sweep/<variant>/eval_models.csv
(variants, 2 seeds). Writes 13_hyperparameter_study.png (200 dpi) and .pdf.
"""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

VARIANTS = [  # (label, run key, agent)
    ("SAC\ndefault", "default", "sac"), ("SAC\nlr $10^{-4}$", "sac_lr1e-4", "sac"),
    ("SAC\nlr $10^{-3}$", "sac_lr1e-3", "sac"), ("SAC\ntarget\nentropy −1", "sac_tent-1", "sac"),
    ("TD3\ndefault", "default", "td3"), ("TD3\n$\\sigma$ 0.05", "td3_sig0.05", "td3"),
    ("TD3\n$\\sigma$ 0.3", "td3_sig0.3", "td3"),
    ("PPO\ndefault", "default", "ppo"), ("PPO\nentropy\ncoef. 0.01", "ppo_ent0.01", "ppo"),
]
SUITES = [("test_id", "in distribution", "#1f77b4"), ("test_ood_family", "held-out families", "#d62728")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    root = Path(a.results)
    base = pd.read_csv(root / "rl_course" / "eval_models.csv")
    runs = {"default": base}
    for p in glob.glob(str(root / "rl_course_sweep" / "*" / "eval_models.csv")):
        runs[os.path.basename(os.path.dirname(p))] = pd.read_csv(p)

    fig, ax = plt.subplots(figsize=(8, 4.0))
    w = 0.38
    for j, (suite, name, col) in enumerate(SUITES):
        for i, (lab, key, ag) in enumerate(VARIANTS):
            d = runs[key]
            v = d[(d.agent == ag) & (d.suite == suite)].final_capture.values
            x = i + (j - 0.5) * w
            ax.bar(x, v.mean(), w, color=col, alpha=0.8, label=name if i == 0 else None)
            ax.errorbar(x, v.mean(), yerr=v.std(ddof=1), color="k", capsize=3, lw=1)
            ax.scatter([x] * len(v), v, s=10, color="k", zorder=3)
        rnd = base[(base.agent == "random_nostop") & (base.suite == suite)].final_capture.iloc[0]
        ax.axhline(rnd, color=col, ls="--", lw=1.2, label=f"random measurement ({name})")
    ax.set_xticks(range(len(VARIANTS)))
    ax.set_xticklabels([v[0] for v in VARIANTS], fontsize=10)
    ax.set_ylabel("capture@5 (higher is better)", fontsize=12)
    ax.set_ylim(0, 0.85)
    ax.tick_params(axis="y", labelsize=11)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9.5, ncol=2, loc="upper right")
    fig.tight_layout()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "13_hyperparameter_study.pdf")
    fig.savefig(out / "13_hyperparameter_study.png", dpi=200)
    print("wrote", out / "13_hyperparameter_study.png")


if __name__ == "__main__":
    main()
