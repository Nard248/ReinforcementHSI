"""Hyperparameter-override flags of scripts/train_sb3.py."""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("gymnasium")
pytest.importorskip("stable_baselines3")

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("train_sb3", ROOT / "scripts" / "train_sb3.py")
ts = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ts)


def test_defaults_unchanged_and_no_mutation():
    before = copy.deepcopy(ts.HPARAMS)
    for a in ("ppo", "sac", "td3"):
        assert ts.effective_hparams(a) == ts.HPARAMS["common"] | ts.HPARAMS[a]
    ts.effective_hparams("sac", 1e-4, "0.2", "-1.5")
    assert ts.HPARAMS == before


def test_overrides_applied():
    assert ts.effective_hparams("sac", lr=1e-4)["learning_rate"] == 1e-4
    assert ts.effective_hparams("ppo", ent_coef="0.01")["ent_coef"] == 0.01
    assert ts.effective_hparams("sac", ent_coef="auto_0.1")["ent_coef"] == "auto_0.1"
    assert ts.effective_hparams("sac", ent_coef="0.05")["ent_coef"] == 0.05
    assert ts.effective_hparams("sac", target_entropy="-1.5")["target_entropy"] == -1.5
    assert ts.effective_hparams("sac", target_entropy="auto")["target_entropy"] == "auto"
    assert ts.effective_hparams("td3", noise_sigma=0.3)["action_noise_sigma"] == 0.3


def test_invalid_combos_raise():
    with pytest.raises(ValueError):
        ts.effective_hparams("td3", ent_coef="0.1")
    for a in ("ppo", "td3"):
        with pytest.raises(ValueError):
            ts.effective_hparams(a, target_entropy="-1")
    for a in ("ppo", "sac"):
        with pytest.raises(ValueError):
            ts.effective_hparams(a, noise_sigma=0.3)


@pytest.mark.parametrize("algo,kw", [("ppo", dict(lr=1e-4, ent_coef="0.01")),
                                     ("sac", dict(lr=1e-4, target_entropy="-1.5")),
                                     ("td3", dict(noise_sigma=0.3))])
def test_build_model_with_overrides(algo, kw):
    from active_eem.gym_env import EEMVecEnv
    v = EEMVecEnv(1)
    m = ts.build_model(algo, v, 0, "cpu", 100, 1, hparams=ts.effective_hparams(algo, **kw))
    if "lr" in kw:
        assert m.learning_rate == 1e-4
    if algo == "ppo":
        assert m.ent_coef == 0.01
    if algo == "sac":
        assert m.target_entropy == -1.5
    if algo == "td3":
        assert float(m.action_noise._sigma[0]) == 0.3
