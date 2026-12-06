# ReinforcementHSI

Author: Narek Meloyan. Reinforcement Learning course, Fall 2026, American University of Armenia.

A fluorescence sample is measured with a tunable light source and filter. Each measurement is one (excitation, emission) wavelength pair and costs time. An agent has a time budget and has to decide which pairs to measure and when to stop, so that the few measurements it makes capture the most information about the sample. The sample comes from a simulator (a batched PyTorch re-implementation of the SpectralForge physical model). The code provides this task as a Gymnasium environment and trains PPO, SAC and TD3 from Stable-Baselines3 on it (300 000 steps, seeds 0, 1, 2). Trained agents are evaluated on four test sets and compared with random measurement. The report is in [docs/](docs/) (`docs/final_report.pdf`).

## Repository layout

```
src/active_eem/         Python package
  gym_env.py            Gymnasium env ActiveEEM-Continuous-v0, vectorised SB3 env (EEMVecEnv), evaluate_fixed
  env/                  batched simulator environment: observation, action projection, reward
  sim/                  scene prior (substance families), forward model, instrument profiles, ground truth
  baselines/estimators.py   label-free report estimator used to compute capture@5
  config.py, interfaces.py, metrics.py, devices.py   config loading, shared constants and types, capture@5, device choice
configs/active_eem/     YAML configs read by the environment (base, env_continuous, reward_info, env_discrete)
scripts/
  train_sb3.py          train one PPO / SAC / TD3 run
  sweep.sh              hyperparameter study (6 variants x 2 seeds)
  eval_models.py        evaluate trained models and random baselines on the test sets
  measurement_spread.py where the agents place their measurements (report Table 5)
  summarize_results.py  report Tables 3 and 4 from the saved results
  plot_curves.py        simple learning-curve plot (not used in the report)
  make_learning_curves.py   report Figures 4 and 5
  make_env_figures.py   report Figures 1, 2 and 3
  make_sweep_figure.py  report Figure 7
tests/                  pytest tests (environment, training flags, measurement spread)
results/                saved results of the report runs (progress.csv, TensorBoard events, eval CSVs)
  rl_course/            9 default runs, eval_models.csv, spread/
  rl_course_sweep/      hyperparameter study runs and their eval_models.csv
notebooks/              walkthrough notebook (agent_walkthrough.ipynb) and its README
figures/                report figures (PNG)
docs/                   final report
```

## Installation

Tested with Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pip install jupyterlab      # optional, only to run the notebook
```

`requirements.txt` pins the versions used for the report. Training and evaluation run on the CPU. No dataset is needed.

## Quick check

```bash
pytest -q                                   # 25 tests, about 1.5 minutes on a laptop CPU
python scripts/train_sb3.py --algo ppo --steps 2000 --n-envs 4 --eval-every 1000 --eval-episodes 8 --out runs/smoke
ls runs/smoke/ppo_s0 runs/smoke/tb/ppo_s0   # progress.csv, model.zip, hparams.json, TensorBoard events
```

## Reproduce the report

Training scripts write to `runs/`. Rows marked "(results)" run on the saved `results/` without any training. The other rows need runs in `runs/` or the downloaded models.

Full training: 9 runs (PPO, SAC, TD3 x seeds 0, 1, 2) of 300 000 steps with 16 parallel environments, 3 threads per run, all 9 in parallel. Approximate time per run on an Intel i9-14900K CPU: PPO 0.65 h, SAC 8.9 h, TD3 7.4 h.

```bash
for algo in ppo sac td3; do for seed in 0 1 2; do
  OMP_NUM_THREADS=3 python scripts/train_sb3.py --algo $algo --steps 300000 --seed $seed --n-envs 16 --out runs/main &
done; done; wait
```

| Report item | Command | Output |
|---|---|---|
| Training runs (Table 3, Figs. 4-6 data) | loop above | `runs/main/<algo>_s<seed>/{progress.csv,model.zip,hparams.json}`, `runs/main/tb/` |
| Tables 3 and 4 from the saved results (results) | `python scripts/summarize_results.py --results results/rl_course` | stdout |
| Table 4, test sets | `python scripts/eval_models.py --models-dir runs/main --episodes 200 --out runs/main/eval_models.csv`, then `python scripts/summarize_results.py --results runs/main` | `runs/main/eval_models.csv` |
| Table 5, measurement placement | `python scripts/measurement_spread.py --models-dir runs/main --suite test_id --episodes 200 --out runs/main/measurement_spread_test_id.csv` | CSV and `.txt` summary next to it |
| Fig. 1, 2, 3 (families, observation, action) | `python scripts/make_env_figures.py --models-dir runs/main --out figures` | `figures/16_families.png`, `14_observation_explained.png`, `15_action_explained.png` |
| Fig. 4, 5 (learning curves) (results) | `python scripts/make_learning_curves.py --results results/rl_course --out figures` | `figures/11_reward_vs_steps.png`, `12_capture_vs_steps.png` |
| Fig. 6 (TensorBoard) | `tensorboard --logdir results/rl_course` and a screenshot | `figures/17_tensorboard.png` (screenshot, committed) |
| Hyperparameter runs (Fig. 7 data) | `bash scripts/sweep.sh 300000 2` | `runs/sweep/<variant>/<algo>_s<seed>/` |
| Hyperparameter evaluation | `for d in runs/sweep/*/; do python scripts/eval_models.py --models-dir $d --suites test_id test_ood_family --out $d/eval_models.csv; done` | `runs/sweep/<variant>/eval_models.csv` |
| Fig. 7 (results) | `python scripts/make_sweep_figure.py --results results --out figures` | `figures/13_hyperparameter_study.png` |

The test sets are `test_id` (in distribution), `test_ood_family` (held-out families), `test_ood_k` (more components) and `test_lowsnr` (low signal). Evaluation scenes are fixed, so every method sees the same samples. The sweep starts 12 runs at once (6 variants x 2 seeds) with 2 threads each.

## Environment summary

- Each episode draws a hidden 32 x 44 pixel sample with 0 to 4 fluorescent substances, each from one of four spectral families, a time budget of 2-120 s and a limit of 4-32 measurements.
- Observation: 3206 numbers = 32 measurement slots x 99 numbers (position, exposure, 8 image statistics, 8 x 11 thumbnail) + a mask of 32 + 6 global numbers (time left, measurements left, measurements made, last excitation and emission, constant flag). Empty slots are zero.
- Action: 3 numbers in [-1, 1]. They map linearly to an excitation of 300-520 nm and an emission of 400-780 nm. The episode stops if the third number is above 0. Pairs with emission less than 40 nm above the excitation, or within 40 nm of twice the excitation, are moved to the nearest legal emission.
- Reward per measurement: the true information at the measured pair that no earlier measurement within 10 nm collected, minus 0.0025 per second of measurement time.
- capture@5: a fixed Gaussian-process estimator builds an information map from the measurements and picks its five best pairs. capture@5 is the true information in those five pairs divided by the true information in the best five pairs (1 is best). Random measurement scores 0.43 on the in-distribution test set.

## Trained models

The trained models (`model.zip` of the 9 default runs, 300 MB) are not in git. They are attached to the GitHub release `v1.0-models` as `rl_course_sb3_models.zip`.

```bash
mkdir -p models && cd models
curl -L -O https://github.com/Nard248/ReinforcementHSI/releases/download/v1.0-models/rl_course_sb3_models.zip
unzip rl_course_sb3_models.zip        # creates rl_course_sb3/{ppo,sac,td3}_s{0,1,2}/model.zip
cd ..
python scripts/eval_models.py --models-dir models/rl_course_sb3 --episodes 200 --out runs/eval_models.csv
python scripts/make_env_figures.py --models-dir models/rl_course_sb3 --out figures
```

The release contains the default runs only. The hyperparameter-study runs are in `results/rl_course_sweep/` as logs and evaluation CSVs; their model files were not kept.

## Walkthrough notebook

`notebooks/agent_walkthrough.ipynb` runs one episode step by step, compares the agents with a random policy and evaluates all models on 64 test scenes. It needs the downloaded models. See [notebooks/README.md](notebooks/README.md).

## TensorBoard

```bash
tensorboard --logdir results/rl_course      # saved runs
tensorboard --logdir runs/main/tb           # your own runs
```

TensorBoard 2.19 imports `pkg_resources`, which setuptools 81 and newer removed. `requirements.txt` pins `setuptools<81` for this reason. If TensorBoard fails with `No module named 'pkg_resources'`, run `pip install "setuptools<81"`.

## Citation and references

- N. Meloyan, N. Sarvazyan. SpectralForge: A Physics-Based Simulator for Fluorescence Hyperspectral Imaging. 16th IEEE Workshop on Hyperspectral Imaging and Signal Processing (WHISPERS), Glasgow, 2026.
- N. Meloyan, N. Sarvazyan. Unsupervised deep learning for wavelength selection in multi-excitation fluorescence imaging. Scientific Reports, 2026. https://doi.org/10.1038/s41598-026-81023-w
- Algorithms: Stable-Baselines3 (PPO, SAC, TD3) and Gymnasium; see the report for the full reference list.

## License

MIT, copyright 2026 Narek Meloyan. See [LICENSE](LICENSE).
