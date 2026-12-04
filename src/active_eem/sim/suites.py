"""Named evaluation suites and training key streams.

Scene identity is the int64 key, so a suite is a disjoint key range plus a prior override. Training keys start at
``TRAIN_KEY_BASE`` and never overlap any suite range (each suite owns 1,000,000 consecutive keys).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Optional

import torch

from ..interfaces import PriorConfig

__all__ = ["SuiteSpec", "SUITES", "TRAIN_KEY_BASE", "suite_keys", "suite_prior", "train_keys", "SUITE_SPAN"]

TRAIN_KEY_BASE = 10_000_000
SUITE_SPAN = 1_000_000


@dataclass(frozen=True)
class SuiteSpec:
    name: str
    key_lo: int                                          # first key (inclusive)
    key_hi: int                                          # one past the last key
    prior_override: dict = field(default_factory=dict)   # PriorConfig field -> value

    @property
    def key_range(self) -> tuple[int, int]:
        return (self.key_lo, self.key_hi)


def _spec(name: str, lo: int, **override) -> SuiteSpec:
    return SuiteSpec(name, lo, lo + SUITE_SPAN, dict(override))


SUITES: dict[str, SuiteSpec] = {s.name: s for s in (
    _spec("val_id", 1_000_000),
    _spec("test_id", 2_000_000),
    _spec("test_ood_family", 3_000_000, families=("PORPHYRIN_CHL", "LICHEN_LIKE")),
    _spec("test_ood_k", 4_000_000, k_probs=(0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5)),
    _spec("test_lowsnr", 5_000_000, snr_scale_log10_range=(-1.0, -0.5)),
)}


def _check(name: str) -> SuiteSpec:
    if name not in SUITES:
        raise KeyError(f"unknown suite {name!r}; available: {sorted(SUITES)}")
    return SUITES[name]


def suite_keys(name: str, n: int, device=None) -> torch.Tensor:
    """First ``n`` keys of suite ``name`` (int64 [n]); deterministic, identical for every agent (paired eval)."""
    s = _check(name)
    if n > s.key_hi - s.key_lo:
        raise ValueError(f"suite {name!r} holds at most {s.key_hi - s.key_lo} scenes")
    return torch.arange(n, dtype=torch.int64, device=device) + s.key_lo


def suite_prior(name: str, base: Optional[PriorConfig] = None) -> PriorConfig:
    """Prior of suite ``name``: ``base`` (default PriorConfig()) with the suite's overrides applied.

    Domain randomisation and the family list are *training* devices: ``random_family_prob`` is reset to 0.0 and
    ``families`` to the default ``PriorConfig().families`` for every suite (unless the suite's own override sets
    them). Suites define their own scene distribution, so all training arms (including ones trained on the held-out
    families or on all six) are evaluated on the same scenes, the held-out families of ``test_ood_family`` stay
    held out and the frozen datasets (built from ``suite_prior(suite)``) remain valid. Other ``base`` fields carry over."""
    s = _check(name)
    default = PriorConfig()
    over = {"random_family_prob": 0.0, "families": default.families, "random_family_mode": default.random_family_mode,
            "crossover_stretch": default.crossover_stretch, "crossover_flip_ex2": default.crossover_flip_ex2,
            "mixed_crossover_frac": default.mixed_crossover_frac, "random_width_dist": default.random_width_dist,
            **s.prior_override}
    return dataclasses.replace(base if base is not None else default, **over)


def train_keys(update: int, B: int, offset: int = 0, device=None) -> torch.Tensor:
    """Fresh training keys for PPO update ``update`` (int64 [B]); ``offset`` separates seeds / workers."""
    start = TRAIN_KEY_BASE + int(offset) + int(update) * int(B)
    return torch.arange(B, dtype=torch.int64, device=device) + start
