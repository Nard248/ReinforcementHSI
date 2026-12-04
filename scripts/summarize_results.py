#!/usr/bin/env python
"""Report Tables 3 and 4 from the saved results.

    python scripts/summarize_results.py [--results results/rl_course]

Table 3 (training summary, validation scenes): per run, the final value is the mean of the last 3 evaluation rows of
progress.csv; the table shows mean and standard deviation (ddof=1) over seeds. "Steps to 90%" is the first evaluation
step at which capture@5 reaches 90% of the run's final value, averaged over seeds and rounded to the nearest 1000.
Table 4 (final models on the test sets) comes from eval_models.csv (mean and std over seeds, random = random_nostop).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ALGOS = ("ppo", "sac", "td3")


def _last(d: pd.DataFrame, col: str, n: int = 3) -> float:
    return float(d[col].dropna().iloc[-n:].mean())


def table3(root: Path) -> pd.DataFrame:
    rows = {}
    for a in ALGOS:
        cap, ret, meas, t90, hours = [], [], [], [], []
        for p in sorted(root.glob(f"{a}_s*/progress.csv")):
            d = pd.read_csv(p)
            e = d.dropna(subset=["eval_final_capture"])
            f = _last(d, "eval_final_capture")
            cap.append(f)
            ret.append(_last(d, "eval_return"))
            meas.append(_last(d, "eval_n_measured"))
            t90.append(float(e.timesteps[e.eval_final_capture >= 0.9 * f].iloc[0]))
            hours.append(float(d.time_s.iloc[-1]) / 3600.0)
        pm = lambda v, k=3: f"{np.mean(v):.{k}f} ± {np.std(v, ddof=1):.{k}f}"
        rows[a.upper()] = {
            "capture@5 (validation)": pm(cap),
            "capture@5 per seed": " / ".join(f"{x:.3f}" for x in cap),
            "Evaluation return": pm(ret),
            "Measurements per episode": f"{np.mean(meas):.1f}",
            "Steps to 90% of final capture@5": f"{round(np.mean(t90), -3):,.0f}",
            "Wall-clock time per run (h)": f"{np.mean(hours):.2f}",
        }
    return pd.DataFrame(rows)


def table4(root: Path) -> pd.DataFrame:
    ev = pd.read_csv(root / "eval_models.csv")
    names = {"test_id": "In distribution", "test_ood_family": "Held-out families",
             "test_ood_k": "More components", "test_lowsnr": "Low signal"}
    out = {}
    for suite, label in names.items():
        if suite not in set(ev.suite):
            continue
        row = {}
        for a in ALGOS:
            v = ev[(ev.agent == a) & (ev.suite == suite)].final_capture
            row[a.upper()] = f"{v.mean():.3f} ± {v.std(ddof=1):.3f}"
        row["Random"] = f"{ev[(ev.agent == 'random_nostop') & (ev.suite == suite)].final_capture.iloc[0]:.3f}"
        out[label] = row
    for metric, label, fmt in (("n_measured", "Measurements (in distribution)", ".1f"),
                               ("return", "Return (in distribution)", ".3f")):
        row = {}
        for a in (*ALGOS, "random_nostop"):
            v = ev[(ev.agent == a) & (ev.suite == "test_id")][metric]
            row["Random" if a == "random_nostop" else a.upper()] = format(v.mean(), fmt)
        out[label] = row
    return pd.DataFrame(out).T


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results/rl_course")
    a = ap.parse_args()
    root = Path(a.results)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("Table 3. Training summary at 300 000 steps (validation scenes)")
        print(table3(root).to_string())
        print("\nTable 4. Final models on the test sets (capture@5, 200 scenes each)")
        print(table4(root).to_string())


if __name__ == "__main__":
    main()
