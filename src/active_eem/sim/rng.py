"""Counter-based, batch-composition-independent random numbers.

``keyed_uniform(key, *counters, shape)`` and ``keyed_normal(...)`` return numbers that are a pure function of
``(key[b], counters[b], element index)``: the value of scene ``b`` does not depend on the batch size, on the
position of the scene in the batch, or on the device.

Implementation: a 32-bit integer hash evaluated in int64 with ``& 0xFFFFFFFF`` after every step. All multipliers
are < 2**31 / 2**29 so that no product can overflow int64 (operands are < 2**32). Integer arithmetic is exact, so
CPU, CUDA and MPS produce identical hashes; the only cross-device difference is the float32 rounding of
``log`` / ``cos`` / ``sin`` in the Box-Muller transform (a few ulp). If a device cannot run the int64 bit
operations, the numbers are generated on the CPU and moved (probed once per device type).
"""
from __future__ import annotations

import math
from typing import Union

import torch

_M = 0xFFFFFFFF
_MUL = 0x045D9F3B          # Thomas Mueller's integer hash multiplier (< 2**27)
_IDX_MUL = 0x1E3779B1      # odd, < 2**29: element-index stride
_TWO24 = 16777216.0

Counter = Union[int, torch.Tensor]

_DEVICE_OK: dict[str, bool] = {}


def _mix(x: torch.Tensor) -> torch.Tensor:
    """32-bit avalanche hash of an int64 tensor holding values in [0, 2**32)."""
    x = (((x >> 16) ^ x) * _MUL) & _M
    x = (((x >> 16) ^ x) * _MUL) & _M
    return ((x >> 16) ^ x) & _M


def _as_counter(c: Counter, like: torch.Tensor) -> torch.Tensor:
    if isinstance(c, torch.Tensor):
        c = c.to(device=like.device, dtype=torch.int64)
        return c.expand_as(like) if c.dim() == 0 else c
    return torch.full_like(like, int(c))


def _base_hash(key: torch.Tensor, counters: tuple[Counter, ...]) -> torch.Tensor:
    """Hash (key, counters...) -> int64 [B] in [0, 2**32)."""
    k = key.to(torch.int64)
    h = _mix((k & _M) ^ 0x243F6A88)
    h = _mix(h ^ ((k >> 32) & _M) ^ 0x85A308D3)
    for i, c in enumerate(counters):
        c = _as_counter(c, k)
        lo = c & _M
        hi = (((c >> 32) & _M) * 0x05BD1E99) & _M
        salt = (0x9E3779B9 + 0x7F4A7C15 * (i + 1)) & _M
        h = _mix(h ^ _mix(lo ^ hi ^ salt))
    return h


def _device_supported(device: torch.device) -> bool:
    """True if int64 bit operations on ``device`` reproduce the CPU result (probed once per device type)."""
    t = device.type
    if t == "cpu":
        return True
    if t not in _DEVICE_OK:
        try:
            probe = torch.arange(8, dtype=torch.int64) * 2654435761
            ref = _mix(probe & _M)
            got = _mix(probe.to(device) & _M).cpu()
            _DEVICE_OK[t] = bool(torch.equal(ref, got))
        except Exception:  # pragma: no cover - backend without int64 support
            _DEVICE_OK[t] = False
    return _DEVICE_OK[t]


def _u24(h: torch.Tensor) -> torch.Tensor:
    """Top 24 bits of a 32-bit hash -> float32 uniform in the open interval (0, 1)."""
    return ((h >> 8).to(torch.float32) + 0.5) / _TWO24


def _prod(shape: tuple[int, ...]) -> int:
    n = 1
    for s in shape:
        n *= int(s)
    return n


def _uniform_impl(key, counters, shape):
    n = _prod(shape)
    h = _base_hash(key, counters)                                   # [B]
    idx = torch.arange(n, device=key.device, dtype=torch.int64)
    x = (h[:, None] + idx[None, :] * _IDX_MUL) & _M
    return _u24(_mix(x)).reshape(key.shape[0], *shape)


def _normal_impl(key, counters, shape):
    n = _prod(shape)
    npair = (n + 1) // 2
    h = _base_hash(key, counters)
    idx = torch.arange(npair, device=key.device, dtype=torch.int64)
    x = (h[:, None] + idx[None, :] * _IDX_MUL) & _M
    h1 = _mix(x)
    h2 = _mix(x ^ 0xB5297A4D)
    u1, u2 = _u24(h1), _u24(h2)
    r = torch.sqrt(-2.0 * torch.log(u1))
    th = (2.0 * math.pi) * u2
    z = torch.cat([r * torch.cos(th), r * torch.sin(th)], dim=1)[:, :n]
    return z.reshape(key.shape[0], *shape)


def _run(impl, key: torch.Tensor, counters: tuple[Counter, ...], shape: tuple[int, ...]) -> torch.Tensor:
    if key.dim() != 1:
        raise ValueError("key must be a 1-D int64 tensor [B]")
    shape = tuple(int(s) for s in shape)
    dev = key.device
    if _device_supported(dev):
        return impl(key, counters, shape)
    cc = tuple(c.cpu() if isinstance(c, torch.Tensor) else c for c in counters)
    return impl(key.cpu(), cc, shape).to(dev)


def keyed_uniform(key: torch.Tensor, *counters: Counter, shape: tuple[int, ...] = ()) -> torch.Tensor:
    """Uniform(0, 1) float32 numbers, shape ``[B, *shape]``; a pure function of (key[b], counters[b], element)."""
    return _run(_uniform_impl, key, counters, shape)


def keyed_normal(key: torch.Tensor, *counters: Counter, shape: tuple[int, ...] = ()) -> torch.Tensor:
    """Standard-normal float32 numbers (Box-Muller), shape ``[B, *shape]``; same keying as ``keyed_uniform``."""
    return _run(_normal_impl, key, counters, shape)
