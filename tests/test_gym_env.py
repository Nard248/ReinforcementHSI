"""Gymnasium / SB3 front end of the continuous active-EEM env (active_eem.gym_env)."""
from __future__ import annotations

import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gymnasium")
pytest.importorskip("stable_baselines3")

import torch  # noqa: E402

from active_eem.gym_env import (ENV_ID, OBS_DIM, EEMVecEnv, evaluate_fixed, make_eem_gym_env,  # noqa: E402
                                map_action)
from active_eem.sim.profiles import get_profile  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_obs_dim_and_spaces():
    v = EEMVecEnv(3)
    assert OBS_DIM == 32 * 99 + 32 + 6 == 3206
    assert v.observation_space.shape == (OBS_DIM,) and v.action_space.shape == (3,)
    assert v.reset().shape == (3, OBS_DIM)


def test_gymnasium_check_env():
    from gymnasium.utils.env_checker import check_env
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check_env(make_eem_gym_env(seed=1))


def test_sb3_check_env():
    from stable_baselines3.common.env_checker import check_env
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check_env(make_eem_gym_env(seed=2))


def test_registered_id():
    import gymnasium as gym
    env = gym.make(ENV_ID)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (OBS_DIM,) and obs.dtype == np.float32


def test_seed_changes_scenes_and_is_reproducible():
    a = EEMVecEnv(2, seed=0)
    b = EEMVecEnv(2, seed=0)
    c = EEMVecEnv(2, seed=1)
    act = np.zeros((2, 3), np.float32)
    act[:, 2] = -1.0
    ra, rb, rc = [e.reset() for e in (a, b, c)]
    oa, ob_, oc = [e.step(act)[0] for e in (a, b, c)]
    assert np.array_equal(oa, ob_)
    assert not np.array_equal(oa, oc)


def test_action_mapping_hits_profile_bounds():
    p = get_profile("tunable_continuous")
    a = torch.tensor([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [5.0, -5.0, 0.0]])
    m = map_action(a, p)
    assert torch.allclose(m[0], torch.tensor([p.ex_range[0], p.em_range[0], 0.0]))
    assert torch.allclose(m[1], torch.tensor([p.ex_range[1], p.em_range[1], 1.0]))
    assert torch.allclose(m[2], torch.tensor([(p.ex_range[0] + p.ex_range[1]) / 2,
                                              (p.em_range[0] + p.em_range[1]) / 2, 0.5]))
    assert m[3, 0] == pytest.approx(p.ex_range[1]) and m[3, 1] == pytest.approx(p.em_range[0])   # clipped


def test_vec_shapes_autoreset_and_terminal_obs():
    n = 6
    v = EEMVecEnv(n, seed=3)
    v.reset()
    rng = np.random.default_rng(0)
    episodes = []
    for _ in range(40):
        a = rng.uniform(-1, 1, (n, 3)).astype(np.float32)
        obs, rew, done, infos = v.step(a)
        assert obs.shape == (n, OBS_DIM) and obs.dtype == np.float32
        assert rew.shape == (n,) and done.shape == (n,) and done.dtype == bool and len(infos) == n
        assert np.isfinite(obs).all() and np.isfinite(rew).all()
        for i in range(n):
            if done[i]:
                inf = infos[i]
                assert inf["terminal_observation"].shape == (OBS_DIM,)
                assert set(inf["episode"]) == {"r", "l"} and inf["episode"]["l"] >= 1
                assert 0.0 <= inf["final_capture"] <= 1.0 + 1e-6
                # the returned obs is the fresh episode: empty token mask, full budget
                assert obs[i, 32 * 99:32 * 99 + 32].sum() == 0 and obs[i, -6] == pytest.approx(1.0)
                # the terminal obs is the finished episode (it measured, or stopped before the first measurement)
                episodes.append(inf["episode"])
            else:
                assert "episode" not in infos[i]
    assert episodes, "no episode finished in 40 steps"


def test_episode_return_equals_sum_of_rewards():
    v = EEMVecEnv(1, seed=5)
    v.reset()
    rng = np.random.default_rng(1)
    total, n = 0.0, 0
    for _ in range(200):
        a = rng.uniform(-1, 1, (1, 3)).astype(np.float32)
        a[0, 2] = -1.0 if n < 4 else 1.0
        _, r, d, inf = v.step(a)
        total += float(r[0])
        n += 1
        if d[0]:
            assert inf[0]["episode"]["r"] == pytest.approx(total, abs=1e-5) and inf[0]["episode"]["l"] == n
            return
    pytest.fail("episode never ended")


def test_evaluate_fixed_is_deterministic_and_paired():
    pol = lambda o: np.full((o.shape[0], 3), [0.2, -0.3, -1.0], np.float32)   # noqa: E731
    r1 = evaluate_fixed(pol, 8)
    r2 = evaluate_fixed(pol, 8)
    assert r1 == r2 and 0.0 <= r1["final_capture"] <= 1.0


def test_discrete_profile_rejected():
    from active_eem.gym_env import default_env_config
    with pytest.raises(ValueError):
        EEMVecEnv(2, env_cfg=default_env_config(["base", "env_discrete", "reward_info"]))


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("algo", ["ppo", "sac", "td3"])
def test_train_sb3_smoke(algo, tmp_path):
    ts = _load_script("train_sb3")
    run = ts.main(["--algo", algo, "--steps", "2000", "--n-envs", "8", "--out", str(tmp_path), "--seed", "0",
                   "--eval-every", "1000", "--eval-episodes", "8", "--learning-starts", "500"])
    csv = run / "progress.csv"
    assert csv.is_file() and (run / "model.zip").is_file()
    lines = csv.read_text().strip().splitlines()
    assert len(lines) >= 3 and lines[0].startswith("timesteps")
    assert list((tmp_path / "tb" / f"{algo}_s0").glob("events.out.tfevents.*"))


def test_plot_curves(tmp_path):
    import pandas as pd
    for algo in ("ppo", "sac"):
        for s in (0, 1):
            d = tmp_path / f"{algo}_s{s}"
            d.mkdir()
            pd.DataFrame({"timesteps": [0, 100, 200], "train_return": [0.0, 0.1 + s, 0.2], "train_final_capture": [.1, .2, .3],
                          "train_episodes": 5, "train_ep_len": 3.0, "eval_return": [0.0, 0.1, 0.2],
                          "eval_final_capture": [.1, .2, .3], "eval_n_measured": 3.0,
                          "time_s": 1.0}).to_csv(d / "progress.csv", index=False)
    pc = _load_script("plot_curves")
    paths = pc.main(["--runs", str(tmp_path), "--out", str(tmp_path / "plots")])
    assert all(p.is_file() and p.stat().st_size > 1000 for p in paths)
