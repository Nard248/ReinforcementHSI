#!/usr/bin/env python
"""Train Stable-Baselines3 PPO / SAC / TD3 on the continuous active-EEM Gymnasium environment.

    python scripts/train_sb3.py --algo sac --steps 300000 --seed 0 --n-envs 16 --device cpu

Outputs (``--out``, default ``runs/main``):
    tb/<algo>_s<seed>/             TensorBoard event files (SB3 train/* + rollout/* plus curves/*)
    <algo>_s<seed>/progress.csv    timesteps, train return / final capture (episodes finished since the last row),
                                   and, every --eval-every steps, the fixed-scene deterministic evaluation
    <algo>_s<seed>/model.zip       final model;   <algo>_s<seed>/hparams.json   all hyperparameters used

``final_capture`` = info-capture@5 of the label-free GP report built from the episode's measurements (see
``active_eem.gym_env``). The evaluation uses the same ``--eval-episodes`` scenes of suite ``val_id`` for every
algorithm and seed (deterministic policy), so curves are comparable.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

# Hyperparameters reported in the course write-up. n_envs-dependent values are filled in by ``build_model``.
HPARAMS = {
    "common": {"net_arch": [256, 256], "gamma": 0.99, "learning_rate": 3e-4},
    "ppo": {"n_steps_x_n_envs": 4096, "batch_size": 256, "n_epochs": 10, "gae_lambda": 0.95, "clip_range": 0.2,
            "ent_coef": 0.0, "vf_coef": 0.5, "max_grad_norm": 0.5},
    "sac": {"buffer_size": 1_000_000, "learning_starts": 10_000, "batch_size": 256, "tau": 0.005, "train_freq": 1,
            "gradient_steps": "n_envs (update-to-data ratio 1)", "ent_coef": "auto"},
    "td3": {"buffer_size": 1_000_000, "learning_starts": 10_000, "batch_size": 256, "tau": 0.005, "train_freq": 1,
            "gradient_steps": "n_envs (update-to-data ratio 1)", "policy_delay": 2, "action_noise_sigma": 0.1,
            "target_policy_noise": 0.2, "target_noise_clip": 0.5},
}
CSV_FIELDS = ["timesteps", "train_return", "train_final_capture", "train_episodes", "train_ep_len",
              "eval_return", "eval_final_capture", "eval_n_measured", "time_s"]


def _callback_cls():
    from stable_baselines3.common.callbacks import BaseCallback

    class CurveCallback(BaseCallback):
        """Every ``log_every`` timesteps: mean return / final capture of the episodes finished since the last row;
        every ``eval_every``: deterministic evaluation on the fixed validation scenes. Writes TB scalars + CSV."""

        def __init__(self, csv_path: Path, device: str, log_every: int, eval_every: int, eval_episodes: int,
                     suite: str = "val_id") -> None:
            super().__init__()
            self.csv_path, self.device, self.suite = Path(csv_path), device, suite
            self.log_every, self.eval_every, self.eval_episodes = int(log_every), int(eval_every), int(eval_episodes)
            self._ret, self._cap, self._len = [], [], []
            self._next_log = self.log_every
            self._next_eval = self.eval_every
            self._t0 = time.time()

        def _on_training_start(self) -> None:
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.csv_path, "w", newline="") as f:
                csv.writer(f).writerow(CSV_FIELDS)
            self._t0 = time.time()
            self._write(force_eval=True, step=0)   # t = 0 anchor of the learning curve

        def _on_step(self) -> bool:
            for inf in self.locals.get("infos", []):
                if "episode" in inf:
                    self._ret.append(inf["episode"]["r"])
                    self._len.append(inf["episode"]["l"])
                    self._cap.append(inf.get("final_capture", float("nan")))
            if self.num_timesteps >= self._next_log:
                self._next_log += self.log_every
                self._write(force_eval=self.num_timesteps >= self._next_eval, step=self.num_timesteps)
            return True

        def _on_training_end(self) -> None:
            self._write(force_eval=True, step=self.num_timesteps)

        def _write(self, force_eval: bool, step: int) -> None:
            from active_eem.gym_env import evaluate_fixed
            nan = float("nan")
            n = len(self._ret)
            row = {"timesteps": step,
                   "train_return": float(np.mean(self._ret)) if n else nan,
                   "train_final_capture": float(np.nanmean(self._cap)) if n else nan,
                   "train_episodes": n, "train_ep_len": float(np.mean(self._len)) if n else nan,
                   "eval_return": nan, "eval_final_capture": nan, "eval_n_measured": nan}
            self._ret, self._cap, self._len = [], [], []
            if force_eval:
                while self._next_eval <= step:
                    self._next_eval += self.eval_every
                ev = evaluate_fixed(lambda o: self.model.predict(o, deterministic=True)[0], self.eval_episodes,
                                    self.suite, self.device)
                row.update(eval_return=ev["return"], eval_final_capture=ev["final_capture"],
                           eval_n_measured=ev["n_measured"])
            row["time_s"] = round(time.time() - self._t0, 1)
            if self.logger is not None:
                for k in ("train_return", "train_final_capture", "eval_return", "eval_final_capture",
                          "eval_n_measured"):
                    if not math.isnan(row[k]):
                        self.logger.record(f"curves/{k}", row[k])
                self.logger.dump(step)
            with open(self.csv_path, "a", newline="") as f:
                csv.DictWriter(f, CSV_FIELDS).writerow(row)

    return CurveCallback


def effective_hparams(algo: str, lr: Optional[float] = None, ent_coef: Optional[str] = None,
                      target_entropy: Optional[str] = None, noise_sigma: Optional[float] = None) -> dict:
    """Copy of HPARAMS common|algo with the CLI overrides applied (None = keep). Does not mutate HPARAMS.
    ent_coef: PPO float; SAC float / "auto" / "auto_<init>". target_entropy: SAC "auto" or float. noise_sigma: TD3."""
    if algo not in ("ppo", "sac", "td3"):
        raise ValueError(f"unknown algo {algo!r}")
    h = copy.deepcopy(HPARAMS["common"] | HPARAMS[algo])
    if lr is not None:
        h["learning_rate"] = float(lr)
    if ent_coef is not None:
        if algo == "td3":
            raise ValueError("--ent-coef is not valid for td3")
        e = str(ent_coef)
        h["ent_coef"] = e if algo == "sac" and e.startswith("auto") else float(e)
    if target_entropy is not None:
        if algo != "sac":
            raise ValueError("--target-entropy is only valid for sac")
        t = str(target_entropy)
        h["target_entropy"] = t if t == "auto" else float(t)
    if noise_sigma is not None:
        if algo != "td3":
            raise ValueError("--noise-sigma is only valid for td3")
        h["action_noise_sigma"] = float(noise_sigma)
    return h


def build_model(algo: str, venv, seed: int, device: str, steps: int, n_envs: int,
                gradient_steps: Optional[int] = None, learning_starts: Optional[int] = None,
                hparams: Optional[dict] = None):
    """SB3 model for ``algo`` with the HPARAMS above (or the effective dict ``hparams``)."""
    from stable_baselines3 import PPO, SAC, TD3
    from stable_baselines3.common.noise import NormalActionNoise

    h = c = hparams if hparams is not None else effective_hparams(algo)
    base = dict(policy="MlpPolicy", env=venv, learning_rate=c["learning_rate"], gamma=c["gamma"], seed=seed,
                device=device, policy_kwargs={"net_arch": list(c["net_arch"])}, verbose=0)
    if algo == "ppo":
        return PPO(n_steps=max(1, h["n_steps_x_n_envs"] // n_envs), batch_size=h["batch_size"], n_epochs=h["n_epochs"],
                   gae_lambda=h["gae_lambda"], clip_range=h["clip_range"], ent_coef=h["ent_coef"],
                   vf_coef=h["vf_coef"], max_grad_norm=h["max_grad_norm"], **base)
    # off-policy: obs are 3206 floats, so the buffer is capped at the run length and stores next_obs implicitly
    # (optimize_memory_usage; valid because every episode end is a true termination, no timeout bootstrapping)
    buf = int(min(h["buffer_size"], max(steps, 10 * n_envs)))
    off = dict(buffer_size=buf, learning_starts=learning_starts if learning_starts is not None else h["learning_starts"], batch_size=h["batch_size"], tau=h["tau"],
               train_freq=h["train_freq"], gradient_steps=gradient_steps or n_envs, optimize_memory_usage=True,
               replay_buffer_kwargs={"handle_timeout_termination": False}, **base)
    if algo == "sac":
        te = {"target_entropy": h["target_entropy"]} if "target_entropy" in h else {}
        return SAC(ent_coef=h["ent_coef"], **te, **off)
    if algo == "td3":
        noise = NormalActionNoise(mean=np.zeros(3), sigma=h["action_noise_sigma"] * np.ones(3))
        return TD3(action_noise=noise, policy_delay=h["policy_delay"], target_policy_noise=h["target_policy_noise"],
                   target_noise_clip=h["target_noise_clip"], **off)
    raise ValueError(f"unknown algo {algo!r}")


def train(algo: str, steps: int, seed: int = 0, n_envs: int = 16, device: str = "cpu", out: str = "runs/main",
          log_every: int = 2048, eval_every: int = 10_000, eval_episodes: int = 64,
          gradient_steps: Optional[int] = None, verbose: bool = False,
          learning_starts: Optional[int] = None, lr: Optional[float] = None, ent_coef: Optional[str] = None,
          target_entropy: Optional[str] = None, noise_sigma: Optional[float] = None) -> Path:
    """Train one (algo, seed); returns the run directory."""
    from stable_baselines3.common.logger import configure

    from active_eem.devices import pick_device
    from active_eem.gym_env import EEMVecEnv

    hp = effective_hparams(algo, lr, ent_coef, target_entropy, noise_sigma)   # validates flag/algo combos first
    dev = str(pick_device(device))
    run = Path(out) / f"{algo}_s{seed}"
    run.mkdir(parents=True, exist_ok=True)
    venv = EEMVecEnv(n_envs, dev, seed)
    venv.seed(seed)
    model = build_model(algo, venv, seed, dev, steps, n_envs, gradient_steps, learning_starts, hp)
    model.set_logger(configure(str(Path(out) / "tb" / f"{algo}_s{seed}"),
                               ["stdout", "tensorboard"] if verbose else ["tensorboard"]))
    (run / "hparams.json").write_text(json.dumps(
        {"algo": algo, "steps": steps, "seed": seed, "n_envs": n_envs, "device": dev, "eval_every": eval_every,
         "eval_episodes": eval_episodes, "gradient_steps": gradient_steps, "hparams": hp},
        indent=2))
    cb = _callback_cls()(run / "progress.csv", dev, log_every, eval_every, eval_episodes)
    model.learn(total_timesteps=steps, callback=cb, reset_num_timesteps=True, progress_bar=False)
    model.save(str(run / "model"))
    return run


def main(argv: Optional[Sequence[str]] = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", choices=["ppo", "sac", "td3"], required=True)
    ap.add_argument("--steps", type=int, default=300_000, help="total environment steps (all envs together)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-envs", type=int, default=16)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps", "auto"])
    ap.add_argument("--out", default="runs/main")
    ap.add_argument("--log-every", type=int, default=2048, help="CSV/TB row interval (steps)")
    ap.add_argument("--eval-every", type=int, default=10_000, help="fixed-scene evaluation interval (steps)")
    ap.add_argument("--eval-episodes", type=int, default=64)
    ap.add_argument("--gradient-steps", type=int, default=None,
                    help="SAC/TD3 gradient steps per env step (default n_envs)")
    ap.add_argument("--learning-starts", type=int, default=None, help="SAC/TD3 warm-up steps (default 10000)")
    ap.add_argument("--lr", type=float, default=None, help="learning rate (all algos; default 3e-4)")
    ap.add_argument("--ent-coef", default=None,
                    help='PPO: float. SAC: float, "auto" or "auto_<init>". Not valid for td3')
    ap.add_argument("--target-entropy", default=None, help='SAC only: "auto" or a float (e.g. -1.5)')
    ap.add_argument("--noise-sigma", type=float, default=None, help="TD3 only: exploration noise sigma (default 0.1)")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    run = train(a.algo, a.steps, a.seed, a.n_envs, a.device, a.out, a.log_every, a.eval_every, a.eval_episodes,
                a.gradient_steps, a.verbose, a.learning_starts, a.lr, a.ent_coef, a.target_entropy,
                a.noise_sigma)
    print(f"done: {run}")
    return run


if __name__ == "__main__":
    main()
