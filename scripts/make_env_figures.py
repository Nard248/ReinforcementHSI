#!/usr/bin/env python
"""Report figures that explain the environment: observation (14), action (15), substance families (16).

    python scripts/make_env_figures.py [--models-dir models/rl_course_sb3] [--out figures] [14 15 16]

Writes PNG (200 dpi) + PDF and obs_example.json, action_examples.json, families_numbers.json to --out.
CPU only. Needs <models-dir>/{ppo,sac,td3}_s0/model.zip. Plot convention: x = emission, y = excitation.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import PowerNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
MODELS = Path("models/rl_course_sb3")
OUT = Path("figures")

C = {"ppo": "#1f77b4", "sac": "#d62728", "td3": "#2ca02c", "rand": "#7f7f7f"}
NAME = {"ppo": "PPO", "sac": "SAC", "td3": "TD3"}
INK = "#222222"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.titlesize": 14, "axes.labelsize": 14,
                     "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12, "figure.facecolor": "white",
                     "savefig.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False})

STAT_NAMES = ["log1p mean", "log1p std", "log1p p10", "log1p p50", "log1p p90", "log1p max", "saturated frac.",
              "log1p std/mean"]
GLOBAL_NAMES = ["fraction of seconds left", "fraction of measurements left", "measured / 32", "last excitation (norm.)",
                "last emission (norm.)", "continuous mode (=1)"]
G_COL = {"where": "#1f77b4", "expo": "#ff7f0e", "stats": "#2ca02c", "thumb": "#9467bd"}
SCENE = 9


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=200)
    fig.savefig(OUT / f"{stem}.pdf")
    plt.close(fig)
    print("wrote", stem)


def _imports():
    import gymnasium  # noqa: F401
    sys.path.insert(0, str(HERE))
    import eval_models as EM
    from active_eem.gym_env import EEMVecEnv, default_env_config, map_action
    torch.set_num_threads(4)
    return EM, EEMVecEnv, default_env_config, map_action


def load_models(EM, algos=("ppo", "sac", "td3")):
    CLS = EM._classes()
    return {a: CLS[a].load(str(MODELS / f"{a}_s0" / "model.zip"), device="cpu") for a in algos}


# ------------------------------------------------------------------------------------------------ 14 observation
def _draw_tall(tokens, imgs, thumbs, meas, expo, mask, glob):
    fig = plt.figure(figsize=(16, 15))
    gs = fig.add_gridspec(3, 1, height_ratios=[0.8, 1.05, 1.6], hspace=0.95, left=0.06, right=0.985, top=0.92, bottom=0.05)
    top = gs[0].subgridspec(1, 6, wspace=0.12)
    vmax_i, vmax_t = imgs.max(), thumbs.max()
    axs_a, axs_b = [], []
    for s in range(3):
        ax = fig.add_subplot(top[0, s]); axs_a.append(ax)
        ax.imshow(imgs[s], cmap="magma", vmin=0, vmax=vmax_i, aspect="equal")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{s+1}: ex {meas[s,0]:.0f} / em {meas[s,1]:.0f} nm\nexposure {expo[s]:.2f} s", fontsize=13)
        for sp in ax.spines.values(): sp.set_visible(True)
        if s == 0: ax.set_ylabel("32 rows", fontsize=13)
        ax.set_xlabel("44 columns", fontsize=13)
        ax2 = fig.add_subplot(top[0, 3 + s]); axs_b.append(ax2)
        ax2.imshow(thumbs[s], cmap="magma", vmin=0, vmax=vmax_t, aspect="equal")
        ax2.set_xticks([]); ax2.set_yticks([])
        ax2.set_title(f"slot {s+1}\n(8 x 11 values)", fontsize=13)
        ax2.set_xlabel("11 columns", fontsize=13)
        for sp in ax2.spines.values(): sp.set_visible(True)
        if s == 0: ax2.set_ylabel("8 rows", fontsize=13)
    yt = axs_a[0].get_position().y1 + 0.075
    fig.text(axs_a[0].get_position().x0, yt, "(a) the images measured: log(1 + x/1000)", fontsize=14, fontweight="bold", va="center")
    fig.text(axs_b[0].get_position().x0 - 0.02, yt, "(b) their 4 x 4 averages (what the agent gets)", fontsize=14,
             fontweight="bold", va="center")

    # (c) 99 numbers of slot 1
    t0 = tokens[0]
    gc = gs[1].subgridspec(1, 2, width_ratios=[11, 28], wspace=0.04)
    axL = fig.add_subplot(gc[0, 0]); axR = fig.add_subplot(gc[0, 1], sharey=axL)
    colors = [G_COL["where"]] * 2 + [G_COL["expo"]] + [G_COL["stats"]] * 8
    axL.bar(range(11), t0[:11], color=colors, width=0.8)
    axL.set_xticks(range(11))
    axL.set_xticklabels(["ex (norm.)", "em (norm.)", "log exposure"] + STAT_NAMES, rotation=50, ha="right", fontsize=12)
    axR.bar(range(88), t0[11:], color=G_COL["thumb"], width=0.9)
    tk = [0, 10, 21, 32, 43, 54, 65, 76, 87]
    axR.set_xlim(-1, 88); axR.set_xticks(tk); axR.set_xticklabels([str(v + 1) for v in tk], fontsize=12)
    axR.set_xlabel("thumbnail pixel number (row by row, 1 to 88)", fontsize=13)
    axR.tick_params(labelleft=False, axis="y", length=0); axR.spines["left"].set_visible(False)
    axL.set_ylabel("value", fontsize=13)
    axL.set_xlim(-0.7, 10.7)
    axL.text(2, 0.02, "0.05 s = 0", rotation=90, ha="center", va="bottom", fontsize=11, color=G_COL["expo"])
    hs = [plt.Rectangle((0, 0), 1, 1, fc=G_COL[k]) for k in ("where", "expo", "stats", "thumb")]
    pos = axL.get_position()
    fig.legend(hs, ["where (ex, em): 2 numbers", "exposure: 1 number", "8 image statistics: 8 numbers",
                    "8 x 11 thumbnail: 88 numbers"], ncol=4, loc="center left", fontsize=12, frameon=False,
               bbox_to_anchor=(0.06, pos.y1 + 0.02), columnspacing=1.6, handlelength=1.3)
    fig.text(0.06, pos.y1 + 0.055, f"(c) the 99 numbers of slot 1 (measurement 1: ex {meas[0,0]:.0f} / em {meas[0,1]:.0f} nm)",
             fontsize=14, fontweight="bold", va="center")

    # (d) whole vector
    gd = gs[2].subgridspec(1, 3, width_ratios=[10, 0.55, 4.2], wspace=0.12)
    axH = fig.add_subplot(gd[0, 0]); axM = fig.add_subplot(gd[0, 1]); axG = fig.add_subplot(gd[0, 2])
    axH.imshow(tokens, aspect="auto", cmap="magma", vmin=0, vmax=max(1.0, float(tokens.max())), interpolation="nearest")
    axH.axvline(10.5, color="white", lw=1.2)
    axH.set_xticks([5, 55]); axH.set_xticklabels(["head + stats (11)", "thumbnail (88)"], fontsize=12)
    axH.set_yticks([0, 2, 31]); axH.set_yticklabels(["1", "3", "32"], fontsize=12)
    axH.set_ylabel("slot (measurement number)", fontsize=13)
    axH.text(55, 17, "empty slots 4 to 32 (all zeros)", color="white", fontsize=14, ha="center", va="center",
             fontweight="bold")
    axH.set_title("tokens: 32 slots x 99 numbers = 3168", fontsize=13, pad=6)
    for sp in axH.spines.values(): sp.set_visible(True)
    axM.imshow(mask[:, None], aspect="auto", cmap="Greys", vmin=0, vmax=1.4, interpolation="nearest")
    axM.set_xticks([]); axM.set_yticks([])
    axM.set_title("mask: 32", fontsize=13, pad=6)
    axM.text(0, 1, "1", color="white", ha="center", va="center", fontsize=12, fontweight="bold")
    axM.text(0, 17, "0", color="#333333", ha="center", va="center", fontsize=13)
    for sp in axM.spines.values(): sp.set_visible(True)
    ys = np.arange(6)[::-1].astype(float)
    axG.barh(ys, glob, color="#8c564b", height=0.38)
    axG.set_yticks([]); axG.set_xlim(0, 1.3); axG.set_ylim(-0.6, 5.7)
    axG.spines["left"].set_visible(False)
    for y, v, nm in zip(ys, glob, GLOBAL_NAMES):
        axG.text(0.0, y + 0.42, nm, va="bottom", fontsize=12)
        axG.text(v + 0.03, y, f"{v:.3f}", va="center", fontsize=12)
    axG.set_title("6 global numbers", fontsize=13, pad=6)
    fig.text(0.06, axH.get_position().y1 + 0.04, "(d) the complete observation vector: 3168 + 32 + 6 = 3206 numbers",
             fontsize=14, fontweight="bold", va="center")
    save(fig, "14b_observation_explained_tall")


def _draw_compact(tokens, imgs, thumbs, meas, expo, mask, glob):
    FS = 14
    fig = plt.figure(figsize=(16, 8.5))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.95, 1.6], hspace=0.42, left=0.055, right=0.985, top=0.92, bottom=0.16)
    top = gs[0].subgridspec(1, 6, wspace=0.10)
    vmax_i, vmax_t = imgs.max(), thumbs.max()
    A, B = [], []
    for s in range(3):
        ax = fig.add_subplot(top[0, s]); A.append(ax)
        ax.imshow(imgs[s], cmap="magma", vmin=0, vmax=vmax_i, aspect="equal")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{s+1}: ex {meas[s,0]:.0f} / em {meas[s,1]:.0f} nm\n{expo[s]:.2f} s exposure", fontsize=13)
        for sp in ax.spines.values(): sp.set_visible(True)
        ax2 = fig.add_subplot(top[0, 3 + s]); B.append(ax2)
        ax2.imshow(thumbs[s], cmap="magma", vmin=0, vmax=vmax_t, aspect="equal")
        ax2.set_xticks([]); ax2.set_yticks([])
        ax2.set_title(f"slot {s+1}", fontsize=13)
        for sp in ax2.spines.values(): sp.set_visible(True)
    A[0].set_xlabel("32 x 44 pixels", fontsize=13, loc="left"); B[0].set_xlabel("8 x 11 values", fontsize=13, loc="left")
    yt = A[0].get_position().y1 + 0.085
    fig.text(A[0].get_position().x0, yt, "(a) measured images", fontsize=FS + 1, fontweight="bold", va="center")
    fig.text(B[0].get_position().x0, yt, "(b) thumbnails stored in the observation", fontsize=FS + 1, fontweight="bold", va="center")

    bot = gs[1].subgridspec(1, 2, width_ratios=[0.40, 0.60], wspace=0.14)
    c = bot[0, 0].subgridspec(1, 2, width_ratios=[11, 5.5], wspace=0.10)
    t0 = tokens[0]
    axL = fig.add_subplot(c[0, 0]); axR = fig.add_subplot(c[0, 1], sharey=axL)
    colors = [G_COL["where"]] * 2 + [G_COL["expo"]] + [G_COL["stats"]] * 8
    axL.bar(range(11), t0[:11], color=colors, width=0.8)
    axL.set_xticks(range(11))
    axL.set_xticklabels(["ex", "em", "exposure"] + ["mean", "std", "p10", "p50", "p90", "max", "saturated", "std/mean"],
                        rotation=55, ha="right", fontsize=13)
    axL.set_xlim(-0.7, 10.7); axL.set_ylim(0, 1.75); axL.set_ylabel("value", fontsize=FS)
    axL.text(2, 0.02, "0", ha="center", va="bottom", fontsize=12, color=G_COL["expo"])
    axR.bar(range(88), t0[11:], color=G_COL["thumb"], width=0.9)
    axR.set_xlim(-1, 88); axR.set_xticks([0, 87]); axR.set_xticklabels(["1", "88"], fontsize=13)
    axR.tick_params(labelleft=False, axis="y", length=0); axR.spines["left"].set_visible(False)
    axR.set_xlabel("thumbnail value", fontsize=13)
    hs = [plt.Rectangle((0, 0), 1, 1, fc=G_COL[k]) for k in ("where", "expo", "stats", "thumb")]
    axL.legend(hs, ["where (ex, em): 2", "exposure: 1", "8 image statistics: 8", "8 x 11 thumbnail: 88"], loc="upper left",
               fontsize=12, frameon=False, bbox_to_anchor=(0.0, 1.03), handlelength=1.2, borderaxespad=0.1,
               labelspacing=0.25)
    axL.set_title(f"(c) the 99 numbers of slot 1", loc="left", fontsize=FS + 1, fontweight="bold", pad=10)

    d = bot[0, 1].subgridspec(1, 3, width_ratios=[8, 0.7, 4.0], wspace=0.12)
    axH = fig.add_subplot(d[0, 0]); axM = fig.add_subplot(d[0, 1]); axG = fig.add_subplot(d[0, 2])
    axH.imshow(tokens, aspect="auto", cmap="magma", vmin=0, vmax=max(1.0, float(tokens.max())), interpolation="nearest")
    axH.axvline(10.5, color="white", lw=1.2)
    axH.set_xticks([5, 55]); axH.set_xticklabels(["head+stats", "88 thumbnail values"], fontsize=13)
    axH.set_yticks([0, 2, 31]); axH.set_yticklabels(["1", "3", "32"], fontsize=13)
    axH.set_ylabel("slot", fontsize=FS, labelpad=-4)
    axH.text(55, 17, "slots 4 to 32: all zeros", color="white", fontsize=14, ha="center", va="center", fontweight="bold")
    axH.set_title("(d) all 3206 numbers: 32 x 99 tokens", loc="left", fontsize=FS + 1, fontweight="bold", pad=10)
    for sp in axH.spines.values(): sp.set_visible(True)
    axM.imshow(mask[:, None], aspect="auto", cmap="Greys", vmin=0, vmax=1.4, interpolation="nearest")
    axM.set_xticks([]); axM.set_yticks([])
    axM.set_title("mask", fontsize=13, pad=4)
    axM.text(0, 1, "1", color="white", ha="center", va="center", fontsize=13, fontweight="bold")
    axM.text(0, 17, "0", color="#333333", ha="center", va="center", fontsize=13)
    for sp in axM.spines.values(): sp.set_visible(True)
    names = ["seconds left (fraction)", "count left (fraction)", "measured / 32", "last ex (norm.)", "last em (norm.)",
             "continuous (=1)"]
    ys = np.arange(6)[::-1].astype(float)
    axG.barh(ys, glob, color="#8c564b", height=0.36)
    axG.set_yticks([]); axG.set_xlim(0, 1.45); axG.set_ylim(-0.6, 5.75)
    axG.spines["left"].set_visible(False)
    axG.set_xticks([0, 0.5, 1.0]); axG.tick_params(labelsize=13)
    for y, v, nm in zip(ys, glob, names):
        axG.text(0.0, y + 0.40, nm, va="bottom", fontsize=13)
        axG.text(v + 0.03, y, f"{v:.2f}", va="center", fontsize=13)
    axG.set_title("6 globals", fontsize=13, pad=4)
    save(fig, "14_observation_explained")


def fig_observation():
    EM, EEMVecEnv, default_env_config, _ = _imports()
    model = load_models(EM, ("sac",))["sac"]
    cfg = default_env_config()
    cfg.return_images = True                      # env then stores the exact noisy calibrated image of every measurement
    venv = EEMVecEnv(SCENE + 1, "cpu", 0, env_cfg=cfg, suite="test_id", auto_reset=False)
    e, i = venv.env, SCENE
    obs = venv.reset()
    with torch.no_grad():
        while int(e.n_measured[i]) < 3 and not bool(e.done[i]):
            a = np.asarray(model.predict(obs, deterministic=True)[0], dtype=np.float32)
            obs, _, _, _ = venv.step(a)
    n = int(e.n_measured[i])
    assert n == 3, n
    vec = obs[i].copy()
    tokens = vec[:3168].reshape(32, 99)
    mask = vec[3168:3200]
    glob = vec[3200:]
    imgs = np.log1p(e.images[i, :3].numpy() / 1000.0)                         # [3,32,44]
    thumbs = tokens[:3, 11:].reshape(3, 8, 11)
    pool = imgs.reshape(3, 8, 4, 11, 4).mean((2, 4))
    assert np.allclose(pool, thumbs, atol=1e-4), np.abs(pool - thumbs).max()   # image really is the one behind the obs
    meas = e.meas_ex_em[i, :3].numpy()
    expo = np.exp(tokens[:3, 2] * np.log(80.0)) * 0.05

    # ---- json
    slots = []
    for s in range(3):
        slots.append({"slot": s + 1, "ex_nm": float(meas[s, 0]), "em_nm": float(meas[s, 1]), "exposure_s": float(expo[s]),
                      "head_values": {"ex_norm": float(tokens[s, 0]), "em_norm": float(tokens[s, 1]),
                                      "log_exposure_norm": float(tokens[s, 2])},
                      "stats": {k: float(v) for k, v in zip(STAT_NAMES, tokens[s, 3:11])}})
    gl = {k: float(v) for k, v in zip(GLOBAL_NAMES, glob)}
    used = float(e.seconds_used[i]); budget = float(e.budget_s[i])
    (OUT / "obs_example.json").write_text(json.dumps(
        {"scene": SCENE, "suite": "test_id", "agent": "SAC seed 0 (deterministic)", "n_measured": n,
         "slots": slots, "globals": gl, "time_used_s": used, "time_budget_s": budget,
         "max_measurements": int(e.n_max[i])}, indent=2))

    _draw_tall(tokens, imgs, thumbs, meas, expo, mask, glob)
    _draw_compact(tokens, imgs, thumbs, meas, expo, mask, glob)
    return {"slots": slots, "globals": gl, "time_used_s": used}


# ------------------------------------------------------------------------------------------------ 15 action
def fig_action():
    from active_eem.env.env import BatchedEEMEnv
    from active_eem.env.observation import nominal_cost_s
    from active_eem.gym_env import map_action
    from active_eem.sim.profiles import eval_feasible, exposure_s, feasible, get_profile
    P = get_profile("tunable_continuous")
    holder = SimpleNamespace(profile=P)

    def to_a(ex, em):
        return [2 * (ex - 300) / 220 - 1, 2 * (em - 400) / 380 - 1, -1.0]

    examples = [("A", [0.0, 0.0, -1.0]), ("B", [0.6, -0.6, -1.0]), ("C", to_a(330.0, 660.0)), ("D", [0.0, 0.0, 0.2])]
    rows, js = {}, []
    for lab, a in examples:
        at = torch.tensor([a], dtype=torch.float32)
        req = map_action(at, P)[0]
        ex, em, ok, proj, stop = holder_project(BatchedEEMEnv, holder, req)
        legal_req = bool(feasible(P, req[0:1], req[1:2])[0])
        expo = float(exposure_s(P, ex)[0]); cost = float(nominal_cost_s(P, ex, em)[0])
        d = {"label": lab, "a": [round(float(x), 4) for x in a], "requested_ex_nm": round(float(req[0]), 2),
             "requested_em_nm": round(float(req[1]), 2), "requested_legal": legal_req,
             "stop": bool(stop[0]), "executed_ex_nm": round(float(ex[0]), 2), "executed_em_nm": round(float(em[0]), 2),
             "legal_after_projection": bool(ok[0]), "moved_by_projection": bool(proj[0]),
             "exposure_s": round(expo, 4), "cost_s_first_measurement": round(cost, 4)}
        if lab == "D":
            d["note"] = "a3 > 0 means stop: nothing is measured"
        js.append(d); rows[lab] = d
    (OUT / "action_examples.json").write_text(json.dumps(js, indent=2))

    fig = plt.figure(figsize=(16, 7.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.35, 1.15], wspace=0.30, left=0.035, right=0.985, top=0.90, bottom=0.22)
    # (a) number lines
    axa = fig.add_subplot(gs[0]); axa.axis("off"); axa.set_xlim(0, 10); axa.set_ylim(0, 10)
    axa.set_title("(a) three numbers a1, a2, a3 in [-1, 1]", loc="left", fontsize=14, fontweight="bold")
    specs = [("a1", "excitation", 300, 520, "#1f77b4", 8.3), ("a2", "emission", 400, 780, "#d62728", 5.0),
             ("a3", "stop?", None, None, "#555555", 1.7)]
    x0, x1 = 0.6, 9.4
    for nm, what, lo, hi, col, y in specs:
        axa.plot([x0, x1], [y, y], color=col, lw=3)
        for v, t in [(-1, "-1"), (0, "0"), (1, "+1")]:
            xx = x0 + (v + 1) / 2 * (x1 - x0)
            axa.plot([xx, xx], [y - 0.15, y + 0.15], color=col, lw=2.5)
            axa.text(xx, y + 0.45, t, ha="center", va="bottom", fontsize=13, color=col)
        axa.text(x0, y + 1.25, f"{nm}: {what}", fontsize=14, fontweight="bold", color=col, ha="left")
        if lo is not None:
            for v in (-1, 0, 1):
                xx = x0 + (v + 1) / 2 * (x1 - x0)
                axa.text(xx, y - 0.55, f"{lo + (v+1)/2*(hi-lo):.0f} nm", ha="center", va="top", fontsize=13, color=INK)
        else:
            axa.plot([x0 + 0.5 * (x1 - x0)] * 2, [y - 0.3, y + 0.3], color="k", lw=0)
            axa.text(x0 + 0.25 * (x1 - x0), y - 0.55, "keep\nmeasuring", ha="center", va="top", fontsize=13)
            axa.text(x0 + 0.75 * (x1 - x0), y - 0.55, "STOP", ha="center", va="top", fontsize=13, fontweight="bold")
    axa.text(5.0, 9.9, "", fontsize=1)
    # (b) plane
    axb = fig.add_subplot(gs[1])
    em_g = np.linspace(400, 780, 761); ex_g = np.linspace(300, 520, 441)
    EMg, EXg = np.meshgrid(em_g, ex_g)
    leg = feasible(P, torch.tensor(EXg), torch.tensor(EMg)).numpy()
    close = EMg <= EXg + P.gap_nm
    second = (np.abs(EMg - 2 * EXg) <= P.second_order_w_nm) & ~close
    img = np.zeros(EXg.shape + (3,))
    img[leg] = (0.80, 0.93, 0.78)
    img[close] = (0.96, 0.62, 0.62)
    img[second] = (0.99, 0.80, 0.50)
    axb.imshow(img, origin="lower", extent=[400, 780, 300, 520], aspect="auto", interpolation="nearest")
    axb.set_xlim(400, 780); axb.set_ylim(300, 520)
    axb.set_xlabel("emission (nm)"); axb.set_ylabel("excitation (nm)")
    axb.set_title("(b) legal and illegal choices", loc="left", fontsize=14, fontweight="bold")
    axb.text(470, 345, "legal", fontsize=14, color="#2d6a2d", fontweight="bold", ha="center")
    axb.text(405, 516, "too close (scattered\nlight): em <= ex + 40", fontsize=11, color="#8b1a1a", ha="left", va="top")
    axb.text(715, 508, "second-order band\n|em - 2 ex| <= 40", fontsize=12, color="#9a5a00", ha="center", va="top",
             bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))
    mk = {"A": "#1f77b4", "B": "#9467bd", "C": "#000000"}
    off = {"A": (10, -22), "B": (-6, 14), "C": (-4, 14)}
    for lab in "ABC":
        d = rows[lab]
        rq = (d["requested_em_nm"], d["requested_ex_nm"]); xq = (d["executed_em_nm"], d["executed_ex_nm"])
        axb.scatter(*rq, s=150, facecolors="none", edgecolors=mk[lab], linewidths=2.5, zorder=4)
        axb.scatter(*xq, s=110, color=mk[lab], zorder=5)
        if abs(rq[0] - xq[0]) > 0.5:
            axb.annotate("", xy=xq, xytext=rq, arrowprops=dict(arrowstyle="-|>", color=mk[lab], lw=2.2,
                                                              shrinkA=7, shrinkB=5), zorder=4)
        axb.annotate(lab, xq, xytext=off[lab], textcoords="offset points", fontsize=15, fontweight="bold", color=mk[lab])
    axb.text(0.015, 0.02, "hollow = requested\nfilled = executed", transform=axb.transAxes, ha="left", va="bottom",
             fontsize=12, bbox=dict(fc="white", ec="#999999", alpha=0.9, pad=2))
    # worked text under figure
    def ln(lab):
        d = rows[lab]
        if lab == "D":
            return "D: a3 = +0.2 > 0: STOP, nothing is measured"
        a = d["a"]
        mv = "legal, executed as asked" if not d["moved_by_projection"] else \
            f"illegal, moved to em {d['executed_em_nm']:.0f} nm"
        return f"{lab}: a = ({a[0]:.2f}, {a[1]:.2f}, {a[2]:.0f}) -> ex {d['requested_ex_nm']:.0f}, em {d['requested_em_nm']:.0f}: {mv}"
    fig.text(0.31, 0.035, "   |   ".join(ln(l) for l in "ABC") , fontsize=11, ha="left", va="center") if False else None
    for k, lab in enumerate("ABCD"):
        fig.text(0.355, 0.075 - 0.0 * k, "", fontsize=1)
    fig.text(0.035, 0.05, "A: a = (0, 0, -1): ex 410, em 590, legal.   B: a = (0.6, -0.6, -1): ex 476, em 476, moved up to em 521.\n"
                          f"C: a = ({rows['C']['a'][0]:.2f}, {rows['C']['a'][1]:.2f}, -1): ex 330, em 660, moved past the second-order band to em 705.   "
                          "D: a3 = +0.2: stop.", fontsize=11, ha="left", va="center", linespacing=1.4)
    # (c) exposure and cost
    axc = fig.add_subplot(gs[2])
    ex_l = torch.linspace(300, 520, 441)
    expo_c = exposure_s(P, ex_l).numpy()
    cost_c = nominal_cost_s(P, ex_l, torch.full_like(ex_l, 600.0)).numpy()
    axc.semilogy(ex_l.numpy(), expo_c, color="#ff7f0e", lw=3, label="exposure")
    axc.semilogy(ex_l.numpy(), cost_c, color="#1f77b4", lw=3, label="total time of the measurement")
    axc.set_xlabel("excitation (nm)"); axc.set_ylabel("seconds (log scale)")
    axc.set_title("(c) time of a first measurement", loc="left", fontsize=14, fontweight="bold")
    axc.axvspan(300, 340, color="#f2e3c9", alpha=0.7, lw=0)
    axc.set_xlim(300, 520); axc.set_ylim(0.03, 10)
    axc.text(304, 0.04, "UV (< 340 nm):\nseconds\nper image", ha="left", va="bottom", fontsize=12)
    axc.text(450, 0.1, "visible: exposure < 0.1 s,\ntotal about 0.3 s", ha="center", va="bottom", fontsize=12)
    for lab in "ABC":
        d = rows[lab]
        axc.scatter(d["executed_ex_nm"], d["cost_s_first_measurement"], color=mk[lab], zorder=5, s=70)
        axc.annotate(lab, (d["executed_ex_nm"], d["cost_s_first_measurement"]), xytext=(5, 7), textcoords="offset points",
                     fontsize=14, fontweight="bold", color=mk[lab])
    axc.legend(loc="upper right", fontsize=12, frameon=True)
    save(fig, "15_action_explained")
    return js


def holder_project(BatchedEEMEnv, holder, req):
    """Run the environment's own ``_project`` on a requested (ex, em, stop-in-[0,1]) triple."""
    act = req.reshape(1, 3).float()
    return BatchedEEMEnv._project(holder, act)


# ------------------------------------------------------------------------------------------------ 16 families
def run_suite(EM, EEMVecEnv, models, suite, n=200):
    out = {}
    venv = None
    res = {"meas": {}}
    for algo, m in models.items():
        venv = EEMVecEnv(n, "cpu", 0, suite=suite, auto_reset=False, compute_capture=False)
        e = venv.env
        obs = venv.reset()
        with torch.no_grad():
            for _ in range(e.t_max + 3):
                if bool(e.done.all()):
                    break
                obs, _, _, _ = venv.step(np.asarray(m.predict(obs, deterministic=True)[0], dtype=np.float32))
        nm = e.n_measured.numpy()
        mm = e.meas_ex_em.numpy()
        res["meas"][algo] = np.concatenate([mm[b, :nm[b]] for b in range(n)], 0)
        res["n_meas"] = res.get("n_meas", {}); res["n_meas"][algo] = float(nm.mean())
    gt = venv.env.gt
    res["mean_info"] = gt.info_map.mean(0).numpy()
    res["feas"] = gt.eval_feasible.numpy()
    res["grid"] = venv.env.eval_grid.numpy()
    res["ex_ax"] = venv.env._ex_axis.numpy(); res["em_ax"] = venv.env._em_axis.numpy()
    res["n_comp"] = float(venv.env.scenes.comp_mask.sum(1).float().mean())
    return res


def fig_families():
    from active_eem.sim.prior import FAMILIES
    from active_eem.sim.profiles import cost_s, eval_feasible, eval_grid, exposure_s, get_profile
    EM, EEMVecEnv, _, _ = _imports()
    models = load_models(EM)
    P = get_profile("tunable_continuous")
    suites = {"test_id": run_suite(EM, EEMVecEnv, models, "test_id"),
              "test_ood_family": run_suite(EM, EEMVecEnv, models, "test_ood_family")}
    nums = {}
    for s, r in suites.items():
        g, f, info = r["grid"], r["feas"], np.where(r["feas"], r["mean_info"], 0.0)
        tot = info.sum()
        d = {"suite": s, "n_scenes": 200,
             "frac_true_info_em_gt_600": float(info[g[:, 1] > 600].sum() / tot),
             "frac_true_info_ex_lt_340": float(info[g[:, 0] < 340].sum() / tot),
             "mean_components_per_scene": r["n_comp"]}
        for a, m in r["meas"].items():
            d[f"frac_{a}_measurements_em_gt_600"] = float((m[:, 1] > 600).mean())
            d[f"frac_{a}_measurements_ex_lt_340"] = float((m[:, 0] < 340).mean())
            d[f"mean_{a}_measurements_per_episode"] = r["n_meas"][a]
        nums[s] = d
    grid = eval_grid(P); leg = eval_feasible(P)
    cells = grid[leg]
    prev = torch.cat([torch.full((1, 2), float("nan")), cells[:-1]], 0)
    t = cost_s(P, prev[:, 0], prev[:, 1], cells[:, 0], cells[:, 1], exposure_s(P, cells[:, 0]))
    nums["full_scan_seconds"] = float(t.sum())
    nums["full_scan_legal_cells"] = int(leg.sum())
    nums["full_scan_note"] = "every legal 5-nm eval cell once, ex-major order, cost_s with previous cell (first pays both switches)"
    (OUT / "families_numbers.json").write_text(json.dumps(nums, indent=2))

    fig = plt.figure(figsize=(16, 6.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1, 1], wspace=0.22, left=0.055, right=0.90, top=0.86, bottom=0.13)
    axa = fig.add_subplot(gs[0])
    style = {"UV_ENDOGENOUS": ("UV (protein-like)", "#c9b3e6", "#54278f", None),
             "VIOLET_BLUE": ("violet-blue", "#74c476", "#006d2c", None),
             "VISIBLE_DYE": ("visible dye", "#41b6c4", "#0c6f7a", None),
             "HUMIC_LIKE": ("humic-like", "#8fb4e8", "#1f4fa8", None),
             "PORPHYRIN_CHL": ("porphyrin / chlorophyll-like", "#fcae91", "#cb181d", "//"),
             "LICHEN_LIKE": ("lichen-like", "#fdd0a2", "#e6550d", "\\\\")}
    handles = []
    for k, (lab, fc, ec, hatch) in style.items():
        f = FAMILIES[k]
        (x0, x1), (s0, s1) = f.ex_peak, f.stokes
        poly = [(x0 + s0, x0), (x0 + s1, x0), (x1 + s1, x1), (x1 + s0, x1)]      # (em, ex)
        axa.add_patch(Polygon(poly, closed=True, fc=fc, ec=ec, lw=2.4 if hatch is None else 2.2, alpha=0.45,
                              hatch=hatch, zorder=2 if hatch else 1))
        axa.add_patch(Polygon(poly, closed=True, fc="none", ec=ec, lw=2.2, zorder=3))
        handles.append(Polygon([(0, 0)], fc=fc, ec=ec, hatch=hatch, label=lab, alpha=0.6, lw=2))
    axa.add_patch(Rectangle((400, 300), 380, 220, fc="none", ec=INK, ls="--", lw=2.2, zorder=4))
    axa.text(770, 506, "dashed box:\naction range", fontsize=12, ha="right", va="top", linespacing=1.2)
    axa.set_xlim(300, 960); axa.set_ylim(230, 625)
    axa.set_xlabel("emission peak (nm)"); axa.set_ylabel("excitation peak (nm)")
    axa.set_title("(a) where the peaks of each family lie", loc="left", fontsize=14, fontweight="bold")
    from matplotlib.patches import Patch
    hs = [Patch(fc=style[k][1], ec=style[k][2], hatch=style[k][3], lw=2, alpha=0.8, label=style[k][0]) for k in style]
    leg1 = axa.legend(handles=hs[:4], title="training families", loc="upper right", fontsize=11, title_fontsize=12,
                      frameon=True)
    axa.add_artist(leg1)
    axa.legend(handles=hs[4:], title="held-out (test only)", loc="lower right", fontsize=11, title_fontsize=12,
               frameon=True)
    # (b), (c)
    vmax = max(np.where(r["feas"], r["mean_info"], 0).max() for r in suites.values())
    im = None
    for k, (s, ttl, lt) in enumerate([("test_id", "in distribution\n(training families)", "(b)"),
                                      ("test_ood_family", "held-out families\n(test only)", "(c)")]):
        ax = fig.add_subplot(gs[k + 1])
        r = suites[s]
        Z = np.where(r["feas"], r["mean_info"], np.nan).reshape(len(r["ex_ax"]), len(r["em_ax"]))
        im = ax.imshow(Z, origin="lower", aspect="auto", cmap="viridis", norm=PowerNorm(0.5, vmin=0, vmax=vmax),
                       extent=[r["em_ax"][0], r["em_ax"][-1], r["ex_ax"][0], r["ex_ax"][-1]])
        m = r["meas"]["sac"]
        ax.scatter(m[:, 1], m[:, 0], s=7, c="red", alpha=0.18, linewidths=0, rasterized=True)
        ax.set_xlabel("emission (nm)")
        if k == 0: ax.set_ylabel("excitation (nm)")
        else: ax.tick_params(labelleft=False)
        ax.set_title(f"{lt} {ttl}", loc="left", fontsize=14, fontweight="bold")
        d = nums[s]
        ax.text(0.97, 0.04, f"SAC: {100*d['frac_sac_measurements_em_gt_600']:.0f}% of dots at em > 600 nm\n"
                            f"true info at em > 600 nm: {100*d['frac_true_info_em_gt_600']:.0f}%",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=11,
                bbox=dict(fc="white", ec="#888888", alpha=0.9, pad=2))
        ax.axvline(600, color="white", lw=1, ls=":")
    cax = fig.add_axes([0.915, 0.13, 0.013, 0.73])
    cb = fig.colorbar(im, cax=cax); cb.set_label("mean true information (sqrt scale)", fontsize=13); cb.ax.tick_params(labelsize=12)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color="red", alpha=0.6, ms=7,
                               label="SAC seed 0 measurements, 200 scenes")], loc="lower center", ncol=1, fontsize=12,
               bbox_to_anchor=(0.69, 0.0), frameon=False)
    save(fig, "16_families")
    return nums


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models-dir", default=str(MODELS))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("which", nargs="*", help="figures to draw (default: all)")
    a = ap.parse_args()
    MODELS, OUT = Path(a.models_dir), Path(a.out)
    OUT.mkdir(parents=True, exist_ok=True)
    want = set(a.which) or {"14", "15", "16"}
    if "14" in want:
        r = fig_observation(); print(json.dumps(r, indent=1)[:1500])
    if "15" in want:
        fig_action()
    if "16" in want:
        print(json.dumps(fig_families(), indent=1))
