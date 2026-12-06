# Walkthrough notebook

`agent_walkthrough.ipynb` shows how the trained agents choose measurements. Outputs are saved in the file, so it can be read without running.

Sections:

1. Setup: imports, repository paths, check that the model files exist.
2. The environment: observation, action, reward and the capture@5 score. A fixed rule picks one demo scene of `test_id`.
3. The three trained agents (PPO, SAC, TD3, seed 0): policy networks and parameter counts.
4. One episode of SAC, step by step: raw action, requested and measured wavelengths, reward, time left.
5. A map of the true information with the measured pairs, the true best-5 cells and the report's top-5 cells.
6. The same scene for PPO, SAC, TD3 and a random policy.
7. Evaluation on 64 fixed `test_id` scenes for all 9 models and 2 random baselines, next to the stored 200-scene results.
8. Training curves of the 9 runs from `results/rl_course/`.
9. Short summary and how to try another scene or model.

## Prerequisites

- Install the package as in the main README (`pip install -r requirements.txt`, `pip install -e .`), plus `pip install jupyterlab` to open the notebook.
- Download the trained models to `models/rl_course_sb3` (main README, section "Trained models"). The notebook also reads `results/rl_course/`, which is in git.

## Run

```bash
jupyter lab notebooks/agent_walkthrough.ipynb
# or run all cells from the command line
jupyter nbconvert --to notebook --execute --inplace notebooks/agent_walkthrough.ipynb --ExecutePreprocessor.timeout=1800
```

Runtime: about 30 seconds on a laptop CPU. No data files are needed.
