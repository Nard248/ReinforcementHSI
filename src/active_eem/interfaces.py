"""Shared contracts for the active-EEM sensing package.

All modules use these names, shapes and units. Conventions:

* Wavelengths are in nm (float32). Times are in seconds. All batched tensors live on one device.
* ``B`` = batch of parallel episodes, ``K`` = K_MAX component slots, ``T`` = T_MAX measurement slots,
  ``N`` = number of action cells of a DISCRETE profile (n_ex * n_em), ``E`` = number of evaluation-grid cells
  (discrete: E == N, the action cells themselves; continuous: a fine 5 nm grid), ``Q`` = Q_SLOTS report slots.
* Discrete cell index: ``c = i_ex * n_em + i_em``; the STOP action index is ``N``.
* Continuous action: float tensor [B, 3] = (ex_nm, em_nm, stop) with stop in {0., 1.}.
* This module imports only torch, dataclasses and typing (light import, no spectraforge / spectral_select).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, Protocol

import torch

# --------------------------------------------------------------------------- global constants
K_MAX: int = 6            # component slots per scene (train K in 0..4; OOD suites use 5..6)
Q_SLOTS: int = 8          # centre-report slots
T_MAX: int = 32           # max measurements per episode (token slots)
IMG_H: int = 32           # simulated image height (pixels)
IMG_W: int = 44           # simulated image width
THUMB_H: int = 8          # thumbnail = 4x average-pool of the image
THUMB_W: int = 11
N_STATS: int = 8          # ROI summary statistics per measurement
EX_NORM_RANGE: tuple[float, float] = (250.0, 550.0)   # global normalisation range for ex (nm)
EM_NORM_RANGE: tuple[float, float] = (350.0, 800.0)   # global normalisation range for em (nm)
# token = [ex_norm, em_norm, log_exposure_norm, stats(N_STATS), thumbnail(THUMB_H*THUMB_W)]
D_TOKEN: int = 3 + N_STATS + THUMB_H * THUMB_W        # = 99
# globals = [frac_seconds_left, frac_count_left, step_frac, last_ex_norm, last_em_norm, is_continuous]
D_GLOBAL: int = 6
# candidate features (discrete) = [ex_norm, em_norm, log_exposure_norm, cost_norm, scatter_proximity]
D_CAND: int = 5
TOL_NM: tuple[float, float] = (15.0, 10.0)            # centre-hit tolerance (ex, em)

ProfileKind = Literal["discrete", "continuous"]
TargetKind = Literal["info_map", "centres", "centres_apparent", "mixed"]


# --------------------------------------------------------------------------- instrument
@dataclass(frozen=True)
class InstrumentProfile:
    """Hardware-faithful description of what can be measured and what it costs. Pure data."""
    name: str
    kind: ProfileKind
    ex_range: tuple[float, float]               # nm, inclusive
    em_range: tuple[float, float]               # nm, inclusive
    ex_lines: tuple[float, ...] = ()            # discrete: LED centre wavelengths (nm); continuous: ()
    em_bands: tuple[float, ...] = ()            # discrete: LCTF band centres (nm); continuous: ()
    exposure_ladder_s: tuple[float, ...] = ()   # discrete: auto-exposure per LED line (s); continuous: () -> interp
    source_power: tuple[float, ...] = ()        # discrete: relative LED power per line; continuous: () -> interp
    source_fwhm_nm: float = 15.0                # LED (discrete) or tunable source (continuous) spectral FWHM
    lctf_fwhm_nm: float = 15.0                  # emission passband FWHM
    gap_nm: float = 40.0                        # legal iff em > ex + gap_nm
    second_order_w_nm: float = 40.0             # legal iff |em - 2*ex| > second_order_w_nm
    t_lctf_s: float = 0.085                     # emission retune (any jump)
    t_src_switch_s: float = 0.05                # discrete: LED switch; continuous: base switch time
    t_src_per_nm_s: float = 0.0                 # continuous: extra seconds per nm of excitation move
    t_readout_s: float = 0.15                   # per frame
    eval_step_nm: float = 5.0                   # continuous: evaluation / ground-truth grid step
    full_well_adu: float = 4095.0               # 12-bit ceiling
    read_noise_adu: float = 3.0


# --------------------------------------------------------------------------- configs (YAML-loadable)
@dataclass
class PriorConfig:
    """Procedural "chemical composition" prior."""
    families: tuple[str, ...] = ("UV_ENDOGENOUS", "VIOLET_BLUE", "VISIBLE_DYE", "HUMIC_LIKE")
    k_probs: tuple[float, ...] = (0.05, 0.30, 0.30, 0.20, 0.15)   # P(K = 0..len-1)
    n_regions: tuple[int, int] = (2, 5)                            # inclusive range (incl. background)
    layouts: tuple[str, ...] = ("blobs", "pieces_grid", "layers", "gradient", "voronoi")
    brightness_log10_range: tuple[float, float] = (-1.0, 1.0)      # per-component dynamic range
    snr_scale_log10_range: tuple[float, float] = (-0.5, 0.5)       # global photon budget scale
    scatter_gain_range: tuple[float, float] = (0.0, 2.0)
    ife_strength_range: tuple[float, float] = (0.0, 0.5)
    second_band_prob: float = 0.3
    exclude_ambiguous_w2: float = 0.7          # components with second-band weight > this leave the centre target set
    # domain randomisation (round-1 improvement): with this probability a component's spectral parameters are drawn
    # from the broad procedural ``RANDOM`` family (sim.prior.RANDOM_FAMILY) instead of one of ``families``.
    # 0.0 reproduces the v1 prior exactly (same RNG streams, same frozen datasets).
    random_family_prob: float = 0.0
    # how randomised components are drawn: "uniform" = every parameter uniform over the one broad RANDOM_FAMILY box;
    # "crossover" = per parameter dimension, take the range of a randomly chosen family of ``families`` (training
    # families only), stretch it about its centre by ``crossover_stretch``, clip to the RANDOM box, sample inside
    # (puts mass on joint corners such as long Stokes shift AND narrow bands). Only read when random_family_prob > 0.
    random_family_mode: str = "uniform"
    crossover_stretch: float = 1.5
    crossover_flip_ex2: bool = True            # crossover: flip the sign of ex2_offset with probability 0.5
    # "mixed" mode: each randomised component is crossover with this probability, else uniform RANDOM.
    mixed_crossover_frac: float = 0.5
    # em_fwhm / ex_fwhm of uniform-RANDOM components: "uniform" (lerp) or "loguniform" (lo*(hi/lo)**u, same draws).
    # Crossover components and named families are unaffected.
    random_width_dist: str = "uniform"


@dataclass
class RewardConfig:
    """Structured reward = sum_i weight_i * term_i. Units: per step."""
    target: TargetKind = "info_map"
    w_discovery_info: float = 1.0      # env term: novelty-gated GT information of the measured cell
    w_discovery_centre: float = 0.0    # env term: number of GT centres newly hit this step
    w_report_info: float = 1.0         # trainer term: info-capture score of the report head (potential or terminal)
    w_report_centre: float = 0.0       # trainer term: -OSPA/c0 of the centre report (potential or terminal)
    w_cost_per_s: float = 0.0025       # env term: seconds of the action (penalty)
    w_step: float = 0.0                # env term: constant per measurement (penalty)
    shaping: Literal["potential", "terminal"] = "potential"
    capture_k: int = 5                 # k for info-capture@k
    ospa_c0: float = 2.0               # OSPA cutoff in tolerance units
    centre_thresh: float = 0.5         # existence threshold for emitting a predicted centre (metrics, report score)
    centre_score: str = "ospa"         # report-score centre term: ospa (-OSPA/c0 at centre_thresh) | soft (prob-weighted F1)
    # round-3 (H6): annealed exploration bonus beta(tau) * (V_{t-1} - V_t) / V_0, V = label-free GP posterior variance
    # (gp_features GP) summed over feasible cells; training only (the evaluation never sees it). 0 = off.
    w_epi: float = 0.0
    epi_anneal_frac: float = 0.75      # beta decays linearly from w_epi to 0 over this fraction of total_env_steps


@dataclass
class EnvConfig:
    profile: str = "led_lctf_8x31"     # name in sim.profiles.PROFILES
    batch_size: int = 1024
    t_max: int = T_MAX
    budget_s_range: tuple[float, float] = (2.0, 120.0)   # log-uniform seconds budget per episode
    n_max_range: tuple[int, int] = (4, T_MAX)            # uniform max-measurement budget per episode
    return_images: bool = False        # fill Obs.images (needed by image-based baselines)
    prior: PriorConfig = field(default_factory=PriorConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)


@dataclass
class ModelConfig:
    name: str = "settf_ppo"            # registry key: pointer_ppo | settf_ppo | gru_ppo | np_posterior
    d_model: int = 128
    n_layers: int = 3
    n_heads: int = 4
    dropout: float = 0.0
    asymmetric_critic: bool = True     # critic also sees env.privileged_features()
    # round-1 improvements (defaults reproduce v1)
    centre_head: str = "detr"          # detr (Q-slot set prediction) | heatmap (per-cell centre heatmap + peak picking)
    exist_loss: str = "bce"            # detr existence loss: bce | focal (with base-rate bias init)
    cont_action: str = "gaussian"      # continuous profile: gaussian (tanh-squashed) | grid (pointer over eval-grid cells)
    # round-2 (H5b): feed the label-free GP posterior (per-cell info mean / std) to the report head as extra inputs
    gp_features: bool = False
    # round-5 (H13): also feed the per-cell GP posterior (mean, sd; same values / normalisation as gp_features) to the
    # POLICY's per-candidate (discrete pointer) or per-cell (grid) inputs. Gaussian continuous action: unsupported.
    policy_gp_features: bool = False
    # round-5 (H14): heatmap centre head gets the per-cell GP posterior (mean, sd) as extra input channels (the
    # embedding delta of gp_features plus a direct zero-init per-cell logit term). Works without gp_features.
    centre_gp_features: bool = False


@dataclass
class TrainConfig:
    algo: Literal["ppo", "supervised"] = "ppo"
    total_env_steps: int = 20_000_000
    rollout_len: int = 32              # steps per env per update (an episode is <= T_MAX steps)
    lr: float = 3e-4
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    minibatch: int = 4096
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    aux_report_coef: float = 1.0       # supervised report-head loss weight during PPO
    max_grad_norm: float = 0.5
    pretrained_report: Optional[str] = None   # checkpoint of an np_posterior to initialise / freeze the report head
    freeze_report: bool = False
    # round-2 (H5a): behaviour-history mixture for supervised report pretraining. "prior" = the v1 random/static-prior
    # alpha mixture (default, reproduces v1); "oracle" = privileged sampling ~ (GT info / cost)^alpha; "gp_ucb" =
    # the label-free GP-UCB baseline policy; "mixed" = prior + oracle + gp_ucb episodes in equal shares.
    pretrain_behaviour: str = "prior"
    eval_every: int = 50               # updates
    ckpt_every: int = 50
    seed: int = 0


@dataclass
class RunConfig:
    name: str
    out_dir: str = "runs/active_eem"
    device: str = "auto"               # auto -> cuda > mps > cpu
    env: EnvConfig = field(default_factory=EnvConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval_suites: tuple[str, ...] = ("val_id",)
    eval_episodes: int = 400


# --------------------------------------------------------------------------- batched data
@dataclass
class SceneBatch:
    """Hidden scene parameters for B episodes. All tensors on one device."""
    scene_key: torch.Tensor        # int64 [B]   deterministic key (RNG + identity)
    comp_mask: torch.Tensor        # bool  [B,K] slot holds a real component
    family: torch.Tensor           # int64 [B,K] index into prior family list (-1 empty)
    ex_peak: torch.Tensor          # [B,K] nm, dominant excitation band
    ex_sigma: torch.Tensor         # [B,K] nm
    ex2_peak: torch.Tensor         # [B,K] nm, second excitation band
    ex2_sigma: torch.Tensor        # [B,K]
    ex2_weight: torch.Tensor       # [B,K] in [0,1] (0 = no second band)
    em_peak: torch.Tensor          # [B,K] nm
    em_sigma_l: torch.Tensor       # [B,K] nm, blue-side width
    em_sigma_r: torch.Tensor       # [B,K] nm, red-side width (skew)
    brightness: torch.Tensor       # [B,K] eps*QY (relative)
    abundance: torch.Tensor        # [B,K,H,W] >= 0
    region_map: torch.Tensor       # int64 [B,H,W] region id 0..R-1 (0 = background)
    n_regions: torch.Tensor        # int64 [B]
    turbidity: torch.Tensor        # [B,H,W] scatter strength map
    scatter_gain: torch.Tensor     # [B]
    ife_strength: torch.Tensor     # [B]
    photon_scale: torch.Tensor     # [B] global photon-budget multiplier


@dataclass
class GroundTruthBatch:
    """Privileged targets (training rewards, critic, metrics). Never given to the actor."""
    centres: torch.Tensor           # [B,K,2] intrinsic (ex, em) of the dominant band, nm
    centres_apparent: torch.Tensor  # [B,K,2] argmax of the noise-free observable component EEM on the eval grid
    centre_mask: torch.Tensor       # bool [B,K] comp present AND reachable AND detectable AND not ambiguous
    info_map: torch.Tensor          # [B,E] information distribution over eval cells (sums to 1 over feasible; 0 elsewhere)
    eval_grid: torch.Tensor         # [E,2] (ex, em) nm of eval cells (shared)
    eval_feasible: torch.Tensor     # bool [E] legal by gap / second-order / range


@dataclass
class Obs:
    tokens: torch.Tensor                     # [B,T,D_TOKEN] measurement history, zero-padded
    token_mask: torch.Tensor                 # bool [B,T] True = valid measurement
    globals: torch.Tensor                    # [B,D_GLOBAL]
    action_mask: Optional[torch.Tensor]      # bool [B,N+1] (discrete; last = STOP always legal); None if continuous
    cand_feats: Optional[torch.Tensor]       # [N,D_CAND] (discrete, shared); None if continuous
    images: Optional[torch.Tensor] = None    # [B,T,H,W] calibrated images if EnvConfig.return_images
    meas_ex_em: Optional[torch.Tensor] = None  # [B,T,2] nm of each measurement (always filled; zeros when padded)


@dataclass
class Report:
    """What an agent reports at STOP / budget end (and may report at any step for curves)."""
    info_map: torch.Tensor        # [B,E] non-negative, sums to 1 over feasible eval cells
    centres: torch.Tensor         # [B,Q,2] nm
    exist_prob: torch.Tensor      # [B,Q] in [0,1]


@dataclass
class StepInfo:
    terms: dict[str, torch.Tensor]   # per-step env reward terms, each [B]: cost_s, discovery_info, discovery_centre, measured
    seconds_used: torch.Tensor       # [B] cumulative
    n_measured: torch.Tensor         # [B] cumulative
    projected: Optional[torch.Tensor] = None  # bool [B] continuous: action was projected into the legal set


class Agent(Protocol):
    """Uniform interface for baselines and wrapped learned models (eval harness drives these)."""
    name: str

    def reset(self, env: "object") -> None: ...          # called after env.reset(); may read env.profile / eval grid
    def act(self, obs: Obs) -> torch.Tensor: ...         # discrete: int64 [B]; continuous: float [B,3]
    def report(self, obs: Obs) -> Report: ...
