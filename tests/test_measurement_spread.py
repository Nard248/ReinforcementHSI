"""Pure-function tests of scripts/measurement_spread.py (no model, no env)."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd

_P = Path(__file__).resolve().parents[1] / "scripts" / "measurement_spread.py"
_spec = importlib.util.spec_from_file_location("measurement_spread", _P)
ms = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ms)


def test_normalise():
    p = ms.normalise(np.array([[300.0, 400.0], [520.0, 780.0], [410.0, 590.0]]), (300, 520), (400, 780))
    assert np.allclose(p, [[0, 0], [1, 1], [0.5, 0.5]])


def test_mean_pairwise():
    assert math.isnan(ms.mean_pairwise_distance(np.zeros((0, 2))))
    assert ms.mean_pairwise_distance(np.array([[0.3, 0.3]])) == 0.0
    # right triangle 3-4-5: pairs 3, 4, 5 -> mean 4
    assert np.isclose(ms.mean_pairwise_distance(np.array([[0, 0], [3, 0], [0, 4]])), 4.0)
    assert ms.mean_pairwise_distance(np.array([[0.2, 0.2]] * 4)) == 0.0   # fully clustered


def test_distinct_cells():
    pts = np.array([[300.0, 400.0], [301.0, 402.0], [305.0, 400.0], [305.0, 400.2], [320.0, 450.0]])
    assert ms.n_distinct_cells(pts, 5.0) == 3
    assert ms.n_distinct_cells(np.zeros((0, 2)), 5.0) == 0


def test_centre_hit():
    pts = np.array([[0.1, 0.1], [0.8, 0.8]])
    cen = np.array([[0.12, 0.1], [0.5, 0.5], [0.8, 0.85]])
    d = ms.centre_distances(pts, cen)
    assert np.allclose(d[[0, 2]], [0.02, 0.05]) and d[1] > 0.3
    assert np.isclose(ms.centre_hit_fraction(pts, cen, 0.051), 2 / 3)
    assert ms.centre_hit_fraction(pts, cen, 0.01) == 0.0
    assert math.isnan(ms.centre_hit_fraction(pts, np.zeros((0, 2)), 0.05))
    assert ms.centre_hit_fraction(np.zeros((0, 2)), cen, 0.05) == 0.0


def test_episode_stats_and_summary():
    s = ms.episode_stats(np.array([[300.0, 400.0], [520.0, 780.0]]), np.array([[300.0, 400.0]]),
                         (300, 520), (400, 780), 5.0, 0.05)
    assert s["n_measured"] == 2 and s["n_cells"] == 2 and s["n_centres"] == 1
    assert np.isclose(s["mean_pairwise"], math.sqrt(2)) and s["centre_hit_frac"] == 1.0
    rows = [{"runs": "r", "agent": "ppo", "seed": sd, "suite": "t", "episode": e, **s, "return": 1.0,
             "final_capture": 0.5} for sd in (0, 1) for e in range(2)]
    out = ms.summarize(pd.DataFrame(rows))
    assert out.loc[0, "n_seeds"] == 2 and out.loc[0, "n_measured"] == "2.000 +- 0.000"
