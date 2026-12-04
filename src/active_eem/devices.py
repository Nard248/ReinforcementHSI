"""Device selection, seeding and runtime settings (cuda > mps > cpu).

Import-light: only ``os``/``random`` at import time; torch and numpy are imported inside the functions.
"""
from __future__ import annotations

import contextlib
import os
import random
from typing import Any, Iterator

#: Environment variable that overrides ``"auto"`` (e.g. ``ACTIVE_EEM_DEVICE=cpu`` to force CPU on a GPU box).
ENV_DEVICE = "ACTIVE_EEM_DEVICE"
#: Environment variable with the number of CPU threads torch should use.
ENV_THREADS = "ACTIVE_EEM_THREADS"


def pick_device(spec: str = "auto") -> "Any":
    """Return a ``torch.device``.

    ``"auto"`` -> cuda if available, else mps, else cpu (unless ``ACTIVE_EEM_DEVICE`` says otherwise).
    Explicit specs (``"cpu"``, ``"cuda"``, ``"cuda:1"``, ``"mps"``) are validated; an unavailable explicit
    device raises ``ValueError`` instead of silently falling back, so a mistyped run does not train on CPU.
    """
    import torch

    spec = (spec or "auto").strip().lower()
    if spec == "auto":
        spec = os.environ.get(ENV_DEVICE, "auto").strip().lower() or "auto"
    if spec == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if _mps_available(torch):
            return torch.device("mps")
        return torch.device("cpu")
    dev = torch.device(spec)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"device {spec!r} requested but CUDA is not available")
    if dev.type == "cuda" and dev.index is not None and dev.index >= torch.cuda.device_count():
        raise ValueError(f"device {spec!r} requested but only {torch.cuda.device_count()} CUDA device(s) exist")
    if dev.type == "mps" and not _mps_available(torch):
        raise ValueError("device 'mps' requested but MPS is not available")
    return dev


def _mps_available(torch: Any) -> bool:
    backend = getattr(torch.backends, "mps", None)
    return bool(backend is not None and backend.is_available() and backend.is_built())


def seed_everything(seed: int) -> None:
    """Seed python, numpy and torch (CPU and all CUDA devices)."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_runtime(device: "Any", threads: int | None = None) -> dict[str, Any]:
    """Apply per-device performance settings and return a small description dict.

    * CUDA: cudnn autotune (inputs have fixed shapes). TF32 is ON for the networks (2-3x faster PPO updates on
      Ampere/Ada) but the simulator, scene sampler and ground-truth information map always run inside
      ``strict_fp32()`` (their quadratic forms ``e2 - m^2`` over 1408 pixels cancel; TF32 would perturb the truth by
      ~0.06 L1). So data and rewards are bit-comparable across devices; only network numerics use TF32.
      Set ``ACTIVE_EEM_STRICT_FP32=1`` to keep full fp32 everywhere.
    * MPS: allow CPU fallback for unsupported ops (set before use via ``PYTORCH_ENABLE_MPS_FALLBACK``).
    * CPU: ``threads`` (or ``ACTIVE_EEM_THREADS``) sets ``torch.set_num_threads``.
    """
    import torch

    if threads is None and os.environ.get(ENV_THREADS):
        threads = int(os.environ[ENV_THREADS])
    if threads:
        torch.set_num_threads(int(threads))
    if device.type == "cuda":
        strict = os.environ.get("ACTIVE_EEM_STRICT_FP32", "0") == "1"
        torch.backends.cuda.matmul.allow_tf32 = not strict
        torch.backends.cudnn.allow_tf32 = not strict
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("highest" if strict else "high")
    elif device.type == "mps":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    return describe_device(device)


@contextlib.contextmanager
def strict_fp32() -> Iterator[None]:
    """Run the enclosed torch ops with TF32 disabled and 'highest' fp32 matmul precision, then restore the flags.

    Used around the simulator forward model and the ground-truth computation so that their results do not depend
    on global performance flags (TF32 on Ampere+ GPUs would perturb the truth). Cheap on every backend."""
    import torch

    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    prev_prec = torch.get_float32_matmul_precision()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cudnn
        torch.set_float32_matmul_precision(prev_prec)


def describe_device(device: "Any") -> dict[str, Any]:
    """Human-readable facts about the selected device (for logs and ``info``)."""
    import torch

    info: dict[str, Any] = {"device": str(device), "torch": torch.__version__, "threads": torch.get_num_threads()}
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        info.update(
            name=props.name,
            memory_gb=round(props.total_memory / 2**30, 1),
            capability=f"{props.major}.{props.minor}",
            cuda=torch.version.cuda,
        )
    elif device.type == "mps":
        info["name"] = "Apple MPS"
    else:
        info["name"] = "CPU"
    return info


def synchronize(device: "Any") -> None:
    """Block until queued work on ``device`` finished (for honest timing)."""
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
