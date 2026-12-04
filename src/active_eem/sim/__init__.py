"""Batched EEM simulator: profiles, RNG, prior, forward model, ground truth, suites (light import: torch only)."""
from .forward import benchmark, measure, rate, rate_grid
from .prior import FAMILIES, FAMILY_NAMES, LAYOUTS, RANDOM_FAMILY, RANDOM_FAMILY_ID, sample_scenes
from .profiles import PROFILES, cell_grid, cost_s, eval_grid, exposure_s, feasible, get_profile, source_power
from .rng import keyed_normal, keyed_uniform
from .suites import SUITES, suite_keys, suite_prior, train_keys
from .truth import compute_truth

__all__ = [
    "PROFILES", "get_profile", "cell_grid", "eval_grid", "feasible", "exposure_s", "source_power", "cost_s",
    "keyed_uniform", "keyed_normal", "FAMILIES", "FAMILY_NAMES", "RANDOM_FAMILY", "RANDOM_FAMILY_ID", "LAYOUTS",
    "sample_scenes",
    "rate", "measure", "rate_grid", "benchmark", "compute_truth",
    "SUITES", "suite_keys", "suite_prior", "train_keys",
]
