"""YAML -> nested dataclass configuration with dotted overrides and a stable hash.

* ``load_run_config(path, overrides)`` builds a :class:`~active_eem.interfaces.RunConfig` from one YAML file or a
  list of files (deep-merged in order, later wins). A file may contain ``include: [other.yaml, ...]`` (paths relative
  to that file); the file's own keys win over its includes.
* Overrides are ``"a.b.c=value"`` strings; the value is parsed as YAML (``1e-4`` and ``2e7`` also work), applied to the
  raw dict and validated against the dataclass types, so typos and wrong types fail with the offending dotted path.
* ``config_hash(cfg)`` is a SHA-256 prefix over the canonical JSON of the config, excluding ``device`` and
  ``out_dir`` by default (the same experiment on another machine hashes identically).
* Config files live in ``configs/active_eem`` at the repo root; set ``ACTIVE_EEM_CONFIGS`` to point elsewhere.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import re
import types
import typing
from pathlib import Path
from typing import Any, Mapping, Sequence, Union

import yaml

from .interfaces import RunConfig

ENV_CONFIGS = "ACTIVE_EEM_CONFIGS"
_NUM_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)$")


# --------------------------------------------------------------------------- paths
def configs_dir() -> Path:
    """Directory with the shipped YAML configs (``$ACTIVE_EEM_CONFIGS``, else repo ``configs/active_eem``)."""
    env = os.environ.get(ENV_CONFIGS)
    if env:
        return Path(env).expanduser().resolve()
    repo = Path(__file__).resolve().parents[2] / "configs" / "active_eem"
    if repo.is_dir():
        return repo
    return Path.cwd() / "configs" / "active_eem"


def repo_root() -> Path:
    """Repo root when running from a checkout (parent of ``src``), else the current directory."""
    root = Path(__file__).resolve().parents[2]
    return root if (root / "pyproject.toml").exists() else Path.cwd()


def resolve_config_path(path: str | Path, base: Path | None = None) -> Path:
    """Find a config file: as given, relative to ``base``, or inside :func:`configs_dir`; ``.yaml`` is optional."""
    p = Path(path).expanduser()
    names = [p] if p.suffix in (".yaml", ".yml") else [p, p.with_suffix(".yaml")]
    roots: list[Path | None] = [None]
    if base is not None:
        roots.append(base)
    roots.append(configs_dir())
    for root in roots:
        for n in names:
            cand = n if root is None or n.is_absolute() else root / n
            if cand.is_file():
                return cand.resolve()
    raise FileNotFoundError(f"config not found: {path} (searched cwd, {base}, {configs_dir()})")


# --------------------------------------------------------------------------- raw YAML
def _deep_merge(a: dict, b: Mapping) -> dict:
    out = dict(a)
    for k, v in b.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_raw(path: str | Path, _depth: int = 0, _base: Path | None = None) -> dict:
    """Load one YAML file into a plain dict, expanding ``include``."""
    if _depth > 8:
        raise ValueError(f"config include depth exceeded at {path}")
    p = resolve_config_path(path, _base)
    data = yaml.safe_load(p.read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{p}: top level must be a mapping")
    includes = data.pop("include", [])
    if isinstance(includes, str):
        includes = [includes]
    merged: dict = {}
    for inc in includes:
        merged = _deep_merge(merged, load_raw(inc, _depth + 1, p.parent))
    return _deep_merge(merged, data)


# --------------------------------------------------------------------------- overrides
def parse_value(text: str) -> Any:
    """Parse an override value: YAML scalar/flow list; ``1e-4`` style floats (which YAML 1.1 reads as str) too."""
    try:
        val = yaml.safe_load(text)
    except yaml.YAMLError:
        return text
    if isinstance(val, str) and _NUM_RE.match(val.strip()):
        return float(val)
    return val


def apply_overrides(raw: dict, overrides: Sequence[str] | None) -> dict:
    """Return a copy of ``raw`` with ``"a.b=value"`` overrides applied (later overrides win)."""
    out = copy.deepcopy(raw)
    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"override {ov!r} must look like dotted.key=value")
        key, text = ov.split("=", 1)
        parts = key.strip().split(".")
        if not all(parts):
            raise ValueError(f"bad override key {key!r}")
        node = out
        for part in parts[:-1]:
            nxt = node.get(part)
            if nxt is None:
                nxt = node[part] = {}
            if not isinstance(nxt, dict):
                raise ValueError(f"override {ov!r}: {part!r} is not a mapping")
            node = nxt
        node[parts[-1]] = parse_value(text)
    return out


# --------------------------------------------------------------------------- dict -> dataclass
def _convert(tp: Any, val: Any, path: str) -> Any:
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if tp is Any:
        return val
    if dataclasses.is_dataclass(tp):
        return _build_dc(tp, val, path)
    if origin is Union or origin is types.UnionType:
        if val is None and type(None) in args:
            return None
        errs = []
        for a in args:
            if a is type(None):
                continue
            try:
                return _convert(a, val, path)
            except (TypeError, ValueError) as e:
                errs.append(str(e))
        raise ValueError(f"{path}: {val!r} matches none of {args} ({'; '.join(errs)})")
    if origin is typing.Literal:
        if val not in args:
            raise ValueError(f"{path}: {val!r} not in {list(args)}")
        return val
    if origin is tuple:
        if not isinstance(val, (list, tuple)):
            raise TypeError(f"{path}: expected a list, got {val!r}")
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_convert(args[0], v, f"{path}[{i}]") for i, v in enumerate(val))
        if len(args) != len(val):
            raise ValueError(f"{path}: expected {len(args)} items, got {len(val)}")
        return tuple(_convert(a, v, f"{path}[{i}]") for i, (a, v) in enumerate(zip(args, val)))
    if origin is list:
        if not isinstance(val, (list, tuple)):
            raise TypeError(f"{path}: expected a list, got {val!r}")
        return [_convert(args[0], v, f"{path}[{i}]") for i, v in enumerate(val)]
    if origin is dict:
        if not isinstance(val, Mapping):
            raise TypeError(f"{path}: expected a mapping, got {val!r}")
        return {str(k): _convert(args[1], v, f"{path}.{k}") for k, v in val.items()}
    if tp is bool:
        if isinstance(val, bool):
            return val
        raise TypeError(f"{path}: expected bool, got {val!r}")
    if tp is int:
        if isinstance(val, bool):
            raise TypeError(f"{path}: expected int, got {val!r}")
        if isinstance(val, int):
            return val
        num = float(val) if isinstance(val, (float, str)) else None
        if num is not None and num == int(num):
            return int(num)
        raise TypeError(f"{path}: expected int, got {val!r}")
    if tp is float:
        if isinstance(val, bool):
            raise TypeError(f"{path}: expected float, got {val!r}")
        if isinstance(val, (int, float)):
            return float(val)
        if isinstance(val, str):
            return float(val)
        raise TypeError(f"{path}: expected float, got {val!r}")
    if tp is str:
        if isinstance(val, str):
            return val
        raise TypeError(f"{path}: expected str, got {val!r}")
    raise TypeError(f"{path}: unsupported annotation {tp!r}")


def _build_dc(cls: type, data: Any, path: str) -> Any:
    if not isinstance(data, Mapping):
        raise TypeError(f"{path or cls.__name__}: expected a mapping, got {data!r}")
    hints = typing.get_type_hints(cls)
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - set(fields))
    if unknown:
        raise KeyError(f"{path or cls.__name__}: unknown key(s) {unknown}; valid: {sorted(fields)}")
    kwargs = {}
    for name, val in data.items():
        kwargs[name] = _convert(hints[name], val, f"{path}.{name}" if path else name)
    return cls(**kwargs)


def from_dict(data: Mapping, cls: type = RunConfig) -> Any:
    """Build ``cls`` (default :class:`RunConfig`) from a nested dict, validating keys and types."""
    return _build_dc(cls, data, "")


def to_dict(cfg: Any) -> Any:
    """Dataclass tree -> plain dict/list/scalars (tuples become lists), YAML/JSON friendly."""
    if dataclasses.is_dataclass(cfg) and not isinstance(cfg, type):
        return {f.name: to_dict(getattr(cfg, f.name)) for f in dataclasses.fields(cfg)}
    if isinstance(cfg, (list, tuple)):
        return [to_dict(v) for v in cfg]
    if isinstance(cfg, dict):
        return {str(k): to_dict(v) for k, v in cfg.items()}
    return cfg


# --------------------------------------------------------------------------- public API
def load_run_config(
    path: str | Path | Sequence[str | Path],
    overrides: Sequence[str] | None = None,
    name: str | None = None,
) -> RunConfig:
    """Load YAML file(s) (deep-merged in order), apply dotted ``overrides`` and return a validated ``RunConfig``.

    ``name`` is the default run name when the YAML does not set one (else the first file's stem).
    """
    paths = [path] if isinstance(path, (str, Path)) else list(path)
    if not paths:
        raise ValueError("no config path given")
    raw: dict = {}
    for p in paths:
        raw = _deep_merge(raw, load_raw(p))
    raw = apply_overrides(raw, overrides)
    if "name" not in raw:
        raw["name"] = name or Path(str(paths[0])).stem
    return from_dict(raw)


def config_hash(cfg: Any, exclude: Sequence[str] = ("device", "out_dir")) -> str:
    """Stable 16-hex-digit hash of a config (top-level fields in ``exclude`` are ignored)."""
    d = to_dict(cfg)
    for k in exclude:
        d.pop(k, None)
    blob = json.dumps(d, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def dump(cfg: Any, path: str | Path) -> Path:
    """Write the config as YAML (loadable again with :func:`load_run_config`)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(to_dict(cfg), sort_keys=False))
    return p
