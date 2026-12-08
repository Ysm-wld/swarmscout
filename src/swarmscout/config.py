"""Scenario configuration: frozen dataclasses, strict YAML loading, dotted overrides, hashing."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

Rect = tuple[float, float, float, float]  # (x, y, width, height)


class ConfigError(ValueError):
    """Raised for invalid user configuration (message names the offending field)."""


@dataclass(frozen=True)
class ArenaCfg:
    width: float = 1000.0
    height: float = 650.0
    obstacles: tuple[Rect, ...] = ()


@dataclass(frozen=True)
class TargetCfg:
    v0: tuple[float, float] = (2.2, 1.8)
    wall_margin: float = 50.0
    relocation_interval: int = 120
    reloc_margin: float = 120.0
    reloc_speed: float = 3.0  # new velocity ~ U(-reloc_speed, reloc_speed) per axis ...
    reloc_scale: float = 0.85  # ... times reloc_scale (v3 rule)
    speed_scale: float = 1.0


@dataclass(frozen=True)
class FailureCfg:
    at_step: int = 200
    fraction: float = 0.0


@dataclass(frozen=True)
class SwarmCfg:
    n_agents: int = 22
    v_max: float = 5.5
    speed_clip: str = "axis"  # "axis" (v3) or "norm"
    radius: float = 5.0
    init_margin: float = 80.0
    failure: FailureCfg | None = None


@dataclass(frozen=True)
class SensingCfg:
    radius: float = 120.0
    p_detect: float = 0.9
    noise_std: float = 8.0
    occlusion: bool = True


@dataclass(frozen=True)
class CommsCfg:
    radius: float = 200.0
    occlusion: bool = True
    p_loss: float = 0.0


@dataclass(frozen=True)
class ControllerCfg:
    name: str = "local_pso"
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RunCfg:
    steps: int = 600
    capture_radius: float = 50.0
    k_observers: tuple[int, ...] = (1, 3)
    log_trajectory: bool = False


@dataclass(frozen=True)
class ScenarioCfg:
    name: str = "unnamed"
    arena: ArenaCfg = field(default_factory=ArenaCfg)
    target: TargetCfg = field(default_factory=TargetCfg)
    swarm: SwarmCfg = field(default_factory=SwarmCfg)
    sensing: SensingCfg = field(default_factory=SensingCfg)
    comms: CommsCfg = field(default_factory=CommsCfg)
    controller: ControllerCfg = field(default_factory=ControllerCfg)
    run: RunCfg = field(default_factory=RunCfg)


_SECTIONS: dict[str, type] = {
    "arena": ArenaCfg,
    "target": TargetCfg,
    "swarm": SwarmCfg,
    "sensing": SensingCfg,
    "comms": CommsCfg,
    "controller": ControllerCfg,
    "run": RunCfg,
}


# ---------------------------------------------------------------- dict <-> dataclass
def _build(cls: type, data: Mapping[str, Any] | None, where: str):
    if data is None:
        return cls()
    if not isinstance(data, Mapping):
        raise ConfigError(f"{where}: expected a mapping, got {type(data).__name__}")
    known = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {sorted(unknown)}; allowed: {sorted(known)}")
    kwargs: dict[str, Any] = {}
    for name, value in data.items():
        if cls is SwarmCfg and name == "failure":
            kwargs[name] = None if value is None else _build(FailureCfg, value, f"{where}.failure")
        elif cls is ArenaCfg and name == "obstacles":
            kwargs[name] = tuple(tuple(float(v) for v in r) for r in (value or ()))
        elif cls is ControllerCfg and name == "params":
            kwargs[name] = dict(value or {})
        elif isinstance(value, list):
            kwargs[name] = tuple(value)
        else:
            kwargs[name] = value
    return cls(**kwargs)


def scenario_from_dict(data: Mapping[str, Any]) -> ScenarioCfg:
    if not isinstance(data, Mapping):
        raise ConfigError("scenario: expected a mapping at top level")
    allowed = {"name", *_SECTIONS}
    unknown = set(data) - allowed
    if unknown:
        raise ConfigError(
            f"scenario: unknown section(s) {sorted(unknown)}; allowed: {sorted(allowed)}"
        )
    kwargs: dict[str, Any] = {"name": str(data.get("name", "unnamed"))}
    for sec, cls in _SECTIONS.items():
        kwargs[sec] = _build(cls, data.get(sec), sec)
    cfg = ScenarioCfg(**kwargs)
    validate(cfg)
    return cfg


def scenario_to_dict(cfg: ScenarioCfg) -> dict[str, Any]:
    def conv(x):
        if is_dataclass(x):
            return {k: conv(v) for k, v in asdict(x).items()}
        if isinstance(x, Mapping):
            return {k: conv(v) for k, v in x.items()}
        if isinstance(x, tuple | list):
            return [conv(v) for v in x]
        return x

    return conv(cfg)


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return data


def load_scenario(path: str | Path, overrides: Mapping[str, Any] | None = None) -> ScenarioCfg:
    data = load_yaml(path)
    data.setdefault("name", Path(path).stem)
    return scenario_from_dict(apply_overrides(data, overrides or {}))


def apply_overrides(data: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """Apply dotted-key overrides, e.g. {"comms.radius": 0, "controller.params.w": 0.5}."""
    out = copy.deepcopy(dict(data))
    for dotted, value in overrides.items():
        keys = dotted.split(".")
        node = out
        for k in keys[:-1]:
            if node.get(k) is None:
                node[k] = {}
            if not isinstance(node[k], dict):
                raise ConfigError(f"override {dotted!r}: {k!r} is not a section")
            node = node[k]
        node[keys[-1]] = value
    return out


def config_hash(cfg: ScenarioCfg) -> str:
    payload = json.dumps(scenario_to_dict(cfg), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


# ---------------------------------------------------------------- validation
def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise ConfigError(msg)


def max_step(swarm: SwarmCfg) -> float:
    """Largest displacement an agent can make in one step."""
    return swarm.v_max * (math.sqrt(2.0) if swarm.speed_clip == "axis" else 1.0)


def validate(cfg: ScenarioCfg) -> None:
    a, t, s, se, c, r = cfg.arena, cfg.target, cfg.swarm, cfg.sensing, cfg.comms, cfg.run
    _req(a.width > 0 and a.height > 0, "arena.width/height must be > 0")
    for i, rect in enumerate(a.obstacles):
        _req(len(rect) == 4, f"arena.obstacles[{i}] must be [x, y, w, h]")
        x, y, w, h = rect
        _req(w > 0 and h > 0, f"arena.obstacles[{i}]: width and height must be > 0")
        _req(
            x >= 0 and y >= 0 and x + w <= a.width and y + h <= a.height,
            f"arena.obstacles[{i}] lies outside the arena",
        )
    _req(len(t.v0) == 2, "target.v0 must have 2 components")
    _req(t.relocation_interval >= 1, "target.relocation_interval must be >= 1")
    _req(0 <= t.wall_margin < min(a.width, a.height) / 2, "target.wall_margin out of range")
    _req(0 <= t.reloc_margin < min(a.width, a.height) / 2, "target.reloc_margin out of range")
    _req(
        t.speed_scale > 0 and t.reloc_speed >= 0 and t.reloc_scale >= 0,
        "target speeds must be non-negative (speed_scale > 0)",
    )
    _req(s.n_agents >= 1, "swarm.n_agents must be >= 1")
    _req(s.v_max > 0, "swarm.v_max must be > 0")
    _req(s.speed_clip in ("axis", "norm"), "swarm.speed_clip must be 'axis' or 'norm'")
    _req(s.radius >= 0, "swarm.radius must be >= 0")
    _req(0 <= s.init_margin < min(a.width, a.height) / 2, "swarm.init_margin out of range")
    if s.failure is not None:
        _req(0.0 <= s.failure.fraction <= 1.0, "swarm.failure.fraction must be in [0, 1]")
        _req(s.failure.at_step >= 0, "swarm.failure.at_step must be >= 0")
    _req(se.radius >= 0, "sensing.radius must be >= 0")
    _req(0.0 <= se.p_detect <= 1.0, "sensing.p_detect must be in [0, 1]")
    _req(se.noise_std >= 0, "sensing.noise_std must be >= 0")
    _req(c.radius >= 0, "comms.radius must be >= 0")
    _req(0.0 <= c.p_loss <= 1.0, "comms.p_loss must be in [0, 1]")
    _req(r.steps >= 1, "run.steps must be >= 1")
    _req(r.capture_radius > 0, "run.capture_radius must be > 0")
    _req(
        len(r.k_observers) >= 1 and all(int(k) >= 1 for k in r.k_observers),
        "run.k_observers must be a non-empty list of integers >= 1",
    )
    if a.obstacles:
        min_side = min(min(w, h) for _, _, w, h in a.obstacles)
        tgt_step = (
            max(math.hypot(*t.v0), t.reloc_speed * t.reloc_scale * math.sqrt(2)) * t.speed_scale
        )
        _req(
            max_step(s) < min_side,
            f"swarm.v_max too large: a step of {max_step(s):.2f} could "
            f"tunnel through the smallest obstacle side ({min_side})",
        )
        _req(tgt_step < min_side, f"target speed {tgt_step:.2f} could tunnel through obstacles")
