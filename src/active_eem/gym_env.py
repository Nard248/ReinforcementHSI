"""Gymnasium / Stable-Baselines3 front end of the continuous active-EEM environment.

``BatchedEEMEnv`` (profile ``tunable_continuous``) is wrapped as

* :class:`EEMVecEnv` - an SB3 ``VecEnv`` with ``n_envs`` parallel episodes on one torch device (one batched
  simulator, no Python loop over episodes); finished episodes are re-sampled automatically.
* :func:`make_eem_gym_env` - a single-episode ``gymnasium.Env`` (B = 1), registered as ``ActiveEEM-Continuous-v0``.

Observation (float32 Box, size ``OBS_DIM`` = 32 * 99 + 32 + 6 = 3206)::

    [ tokens.reshape(T_MAX * D_TOKEN)   # 3168: measurement history, zero rows where unused
      token_mask (T_MAX)                #   32: 1.0 where the token row holds a real measurement
      globals (D_GLOBAL) ]              #    6: frac_seconds_left, frac_count_left, step_frac, last_ex_norm,
                                        #       last_em_norm, is_continuous (constant 1)

with the token layout of ``env/observation.py`` (``[ex_norm, em_norm, log_exposure_norm, 8 stats, 8x11 thumbnail]``).
No privileged ground truth is exposed.

Action: ``Box(-1, 1, (3,))``; ``a`` is mapped affinely to ``ex = ex_lo + (a0 + 1) / 2 * (ex_hi - ex_lo)``,
``em = em_lo + (a1 + 1) / 2 * (em_hi - em_lo)`` (ranges of the profile: 300-520 / 400-780 nm) and
``stop = (a2 + 1) / 2`` in [0, 1]. The simulator stops the episode when ``stop > 0.5`` (``a2 > 0``); infeasible
(ex, em) pairs are projected into the legal set by the simulator.

Episode / reward conventions: reward is the simulator's ``env_reward`` for the composed config (default
``[base, env_continuous, reward_info]``: novelty-gated information of the measured cell minus 0.0025 per second). Every
episode end (STOP, n_max, t_max or budget exhausted) is reported as ``terminated`` (the observation carries the
remaining budget, so these are not time-limit truncations). ``infos[i]["episode"] = {"r", "l"}`` (return, number of
env steps including a final STOP step) and ``infos[i]["final_capture"]`` (info-capture@5 of the label-free GP report
built from the episode's measurements, ``baselines.estimators.LabelFreeEstimator``) are set on the last step of an episode.

Seeding: ``seed`` sets the simulator's key offset (``seed * 1e9``), so different seeds draw different scenes.
"""
from __future__ import annotations

import warnings
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch

try:  # optional extra: pip install -e ".[rl-course]"
    import gymnasium as gym
    from gymnasium import spaces
    from stable_baselines3.common.vec_env.base_vec_env import VecEnv
except ImportError as _e:  # pragma: no cover
    raise ImportError("active_eem.gym_env needs gymnasium and stable-baselines3 "
                      "(pip install -r requirements.txt)") from _e

from .baselines.estimators import LabelFreeEstimator
from .config import load_run_config
from .env.env import BatchedEEMEnv
from .interfaces import D_GLOBAL, D_TOKEN, T_MAX, EnvConfig, Obs
from .metrics import info_capture_at_k

__all__ = ["EEMVecEnv", "EEMGymEnv", "make_eem_gym_env", "default_env_config", "map_action", "flatten_obs",
           "evaluate_fixed", "OBS_DIM", "ENV_ID", "DEFAULT_CONFIG"]

ENV_ID = "ActiveEEM-Continuous-v0"
DEFAULT_CONFIG = ("base", "env_continuous", "reward_info")
CAPTURE_K = 5
OBS_BOUND = 1.0e3          # all observation entries are O(1) (log-stats, normalised coordinates); loose finite bound


def default_env_config(config: Sequence[str] = DEFAULT_CONFIG, overrides: Optional[Sequence[str]] = None,
                       batch_size: int = 1) -> EnvConfig:
    """``EnvConfig`` of the composed YAML files (default ``[base, env_continuous, reward_info]``)."""
    env = load_run_config(list(config), overrides).env
    env.batch_size = int(batch_size)
    return env


def _obs_dim(t_max: int) -> int:
    return t_max * D_TOKEN + t_max + D_GLOBAL


OBS_DIM = _obs_dim(T_MAX)


def flatten_obs(obs: Obs) -> torch.Tensor:
    """``Obs`` -> float32 [B, t_max*D_TOKEN + t_max + D_GLOBAL] (layout in the module docstring)."""
    B = obs.tokens.shape[0]
    return torch.cat([obs.tokens.reshape(B, -1), obs.token_mask.float(), obs.globals], dim=1).float()


def map_action(a: torch.Tensor, profile) -> torch.Tensor:
    """[B,3] in [-1, 1] -> (ex_nm, em_nm, stop in [0,1]) of the profile (values outside [-1, 1] are clipped)."""
    u = (a.float().clamp(-1.0, 1.0) + 1.0) * 0.5
    ex = profile.ex_range[0] + u[:, 0] * (profile.ex_range[1] - profile.ex_range[0])
    em = profile.em_range[0] + u[:, 1] * (profile.em_range[1] - profile.em_range[0])
    return torch.stack([ex, em, u[:, 2]], dim=1)


class EEMVecEnv(VecEnv):
    """SB3 ``VecEnv`` over one ``BatchedEEMEnv`` (continuous profile only). See the module docstring.

    ``suite``: evaluate on the fixed scenes of a named suite (``reset`` draws its first ``n_envs`` keys) instead of
    the training stream. ``auto_reset=False`` leaves finished episodes finished (their later steps are no-ops with
    zero reward and no new info), used for fixed-scene evaluation."""

    def __init__(self, n_envs: int = 16, device: str | torch.device = "cpu", seed: int = 0,
                 config: Sequence[str] = DEFAULT_CONFIG, overrides: Optional[Sequence[str]] = None,
                 env_cfg: Optional[EnvConfig] = None, suite: Optional[str] = None, auto_reset: bool = True,
                 compute_capture: bool = True) -> None:
        cfg = env_cfg if env_cfg is not None else default_env_config(config, overrides)
        cfg.batch_size = int(n_envs)
        self.env = BatchedEEMEnv(cfg, device, seed=seed)
        if self.env.discrete:
            raise ValueError("EEMVecEnv supports the continuous profile only (use env_continuous)")
        self.profile = self.env.profile
        self.device = self.env.device
        self.suite = suite
        self.auto_reset = bool(auto_reset)
        self.compute_capture = bool(compute_capture)
        self._est = LabelFreeEstimator(self.profile, self.device) if compute_capture else None
        obs_dim = _obs_dim(self.env.t_max)
        super().__init__(n_envs, spaces.Box(-OBS_BOUND, OBS_BOUND, (obs_dim,), np.float32),
                         spaces.Box(-1.0, 1.0, (3,), np.float32))
        self._actions: Optional[np.ndarray] = None
        self._ret = torch.zeros(n_envs, device=self.device)
        self._len = torch.zeros(n_envs, dtype=torch.int64, device=self.device)
        self._obs: Optional[Obs] = None

    # ------------------------------------------------------------------ helpers
    def _np(self, x: torch.Tensor) -> np.ndarray:
        return x.detach().cpu().numpy()

    def _final_capture(self, obs: Obs, idx: torch.Tensor) -> np.ndarray:
        """info-capture@5 of the label-free GP report for the episodes ``idx`` (their terminal observations)."""
        sub = Obs(tokens=obs.tokens[idx], token_mask=obs.token_mask[idx], globals=obs.globals[idx],
                  action_mask=None, cand_feats=None, meas_ex_em=obs.meas_ex_em[idx])
        pred = self._est.info_map(sub)
        gt = self.env.gt
        return self._np(info_capture_at_k(pred, gt.info_map[idx], gt.eval_feasible, CAPTURE_K))

    # ------------------------------------------------------------------ VecEnv API
    def seed(self, seed: Optional[int] = None):
        out = super().seed(seed)
        self._seeds = list(out)
        return out

    def reset(self):
        s = self._seeds[0]
        if s is not None:                                  # new seed -> new scene stream
            self.env._key_offset = int(s) * 1_000_000_000
            self.env._cursor = 0
            self.env._pool = None
            self._seeds = [None] * self.num_envs
        obs = self.env.reset(suite=self.suite) if self.suite is not None else self.env.reset()
        self._obs = obs
        self._ret.zero_()
        self._len.zero_()
        self.reset_infos = [{} for _ in range(self.num_envs)]
        return self._np(flatten_obs(obs))

    def step_async(self, actions: np.ndarray) -> None:
        self._actions = np.asarray(actions, dtype=np.float32).reshape(self.num_envs, 3)

    def step_wait(self):
        env = self.env
        a = map_action(torch.as_tensor(self._actions, device=self.device), self.profile)
        active = ~env.done
        obs, rew, done, _info = env.step(a)
        self._ret += rew * active.float()
        self._len += active.long()
        newly = active & done
        flat = flatten_obs(obs)
        infos: list[dict[str, Any]] = [{} for _ in range(self.num_envs)]
        idx = torch.nonzero(newly).squeeze(1)
        if idx.numel() > 0:
            cap = self._final_capture(obs, idx) if self.compute_capture else None
            term = self._np(flat[idx])
            ret, ln = self._np(self._ret[idx]), self._np(self._len[idx])
            for j, i in enumerate(idx.tolist()):
                infos[i]["terminal_observation"] = term[j]
                infos[i]["episode"] = {"r": float(ret[j]), "l": int(ln[j])}
                infos[i]["TimeLimit.truncated"] = False
                if cap is not None:
                    infos[i]["final_capture"] = float(cap[j])
            if self.auto_reset:
                obs = env.reset_done(newly)
                flat = flatten_obs(obs)
                self._ret[idx] = 0.0
                self._len[idx] = 0
        self._obs = obs
        dones = self._np(newly if self.auto_reset else done)
        return self._np(flat), self._np(rew).astype(np.float32), dones.astype(bool), infos

    def close(self) -> None:
        pass

    # attribute / method plumbing (single in-process object)
    def _idx(self, indices):
        if indices is None:
            return list(range(self.num_envs))
        return [indices] if isinstance(indices, int) else list(indices)

    def get_attr(self, attr_name: str, indices=None) -> list[Any]:
        if attr_name == "render_mode":
            return [None] * len(self._idx(indices))
        for obj in (self, self.env):
            if hasattr(obj, attr_name):
                return [getattr(obj, attr_name)] * len(self._idx(indices))
        raise AttributeError(attr_name)

    def set_attr(self, attr_name: str, value: Any, indices=None) -> None:
        setattr(self, attr_name, value)

    def env_method(self, method_name: str, *args, indices=None, **kwargs) -> list[Any]:
        fn = getattr(self, method_name, None) or getattr(self.env, method_name)
        return [fn(*args, **kwargs)] * len(self._idx(indices))

    def env_is_wrapped(self, wrapper_class, indices=None) -> list[bool]:
        return [False] * len(self._idx(indices))

    def get_images(self) -> Sequence[Optional[np.ndarray]]:
        return [None] * self.num_envs


# --------------------------------------------------------------------------- single-episode gymnasium env
class EEMGymEnv(gym.Env):
    """``gymnasium.Env`` with one episode (B = 1); same spaces and semantics as :class:`EEMVecEnv`."""
    metadata = {"render_modes": []}

    def __init__(self, device: str = "cpu", seed: int = 0, config: Sequence[str] = DEFAULT_CONFIG,
                 overrides: Optional[Sequence[str]] = None, env_cfg: Optional[EnvConfig] = None,
                 suite: Optional[str] = None, compute_capture: bool = True) -> None:
        self._vec = EEMVecEnv(1, device, seed, config, overrides, env_cfg, suite, True, compute_capture)
        self._seed0 = int(seed)
        self.observation_space = self._vec.observation_space
        self.action_space = self._vec.action_space
        self._started = False

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if seed is not None:
            self._vec.seed(seed)
        elif not self._started:
            self._vec.seed(self._seed0)
        self._started = True
        obs = self._vec.reset()
        return obs[0], {}

    def step(self, action):
        if not self._started:
            raise RuntimeError("call reset() before step()")
        obs, rew, done, infos = self._vec.step(np.asarray(action, dtype=np.float32)[None])
        info = dict(infos[0])
        if done[0]:
            info.pop("TimeLimit.truncated", None)
            term_obs = info.pop("terminal_observation")
            # no auto-reset in the single env: return the terminal observation itself
            return term_obs, float(rew[0]), True, False, info
        return obs[0], float(rew[0]), False, False, info


def make_eem_gym_env(seed: int = 0, device: str = "cpu", config: Sequence[str] = DEFAULT_CONFIG,
                     overrides: Optional[Sequence[str]] = None, suite: Optional[str] = None,
                     compute_capture: bool = True) -> gym.Env:
    """Single-episode ``gymnasium.Env`` (also registered as ``ActiveEEM-Continuous-v0``)."""
    return EEMGymEnv(device=device, seed=seed, config=config, overrides=overrides, suite=suite,
                     compute_capture=compute_capture)


if ENV_ID not in gym.registry:
    gym.register(id=ENV_ID, entry_point="active_eem.gym_env:EEMGymEnv")


# --------------------------------------------------------------------------- fixed-scene evaluation
@torch.no_grad()
def evaluate_fixed(predict: Callable[[np.ndarray], np.ndarray], n_episodes: int = 64, suite: str = "val_id",
                   device: str | torch.device = "cpu", config: Sequence[str] = DEFAULT_CONFIG,
                   overrides: Optional[Sequence[str]] = None) -> dict[str, float]:
    """Run ``n_episodes`` episodes on the FIXED first ``n_episodes`` scenes of ``suite`` (identical for every
    policy / seed) with ``predict(obs [n, OBS_DIM]) -> action [n, 3]`` (e.g. a deterministic SB3 policy) and return
    ``{"return": mean, "final_capture": mean, "n_measured": mean, "seconds": mean}``."""
    venv = EEMVecEnv(n_episodes, device, 0, config, overrides, suite=suite, auto_reset=False)
    obs = venv.reset()
    rets, caps = np.full(n_episodes, np.nan), np.full(n_episodes, np.nan)
    for _ in range(venv.env.t_max + 2):
        if bool(venv.env.done.all()):
            break
        obs, _r, _d, infos = venv.step(predict(obs))
        for i, inf in enumerate(infos):
            if "episode" in inf:
                rets[i], caps[i] = inf["episode"]["r"], inf.get("final_capture", np.nan)
    if np.isnan(rets).any():  # pragma: no cover
        warnings.warn("some evaluation episodes did not finish")
    return {"return": float(np.nanmean(rets)), "final_capture": float(np.nanmean(caps)),
            "n_measured": float(venv.env.n_measured.float().mean()), "seconds": float(venv.env.seconds_used.mean())}
