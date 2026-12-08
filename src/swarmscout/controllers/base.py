"""Controller protocol, the immutable per-step Observation, and the controller registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from ..config import ConfigError, ControllerCfg, ScenarioCfg
from ..information import InfoState
from ..world.arena import Arena


@dataclass(frozen=True)
class Observation:
    t: int
    pos: np.ndarray  # (N,2)
    vel: np.ndarray  # (N,2)
    alive: np.ndarray  # (N,) bool
    info: InfoState  # sensing + gossip results (read-only by convention)
    adjacency: np.ndarray  # (N,N) bool current comm graph
    detected: np.ndarray  # (N,) bool detections this step
    oracle_target: np.ndarray | None  # true target position ONLY for requires_oracle controllers


class Controller(ABC):
    """Maps an Observation to desired velocities (N,2); speed limits are applied by the swarm."""

    name: ClassVar[str] = "base"
    requires_oracle: ClassVar[bool] = False
    defaults: ClassVar[dict[str, Any]] = {}

    def __init__(self, params: Mapping[str, Any] | None = None):
        params = dict(params or {})
        unknown = set(params) - set(self.defaults)
        if unknown:
            raise ConfigError(
                f"controller.params: unknown parameter(s) {sorted(unknown)} for {self.name!r}; "
                f"allowed: {sorted(self.defaults)}"
            )
        self.p: dict[str, Any] = {**self.defaults, **params}
        self.validate()

    def validate(self) -> None:  # override for range checks
        return None

    @abstractmethod
    def reset(self, scenario: ScenarioCfg, arena: Arena, rng: np.random.Generator) -> None: ...

    @abstractmethod
    def act(self, obs: Observation) -> np.ndarray: ...

    def diagnostics(self) -> dict[str, np.ndarray]:
        """Optional per-agent internals for observability (e.g. role per agent)."""
        return {}


REGISTRY: dict[str, Callable[[Mapping[str, Any]], Controller]] = {}


def register(cls: type[Controller]) -> type[Controller]:
    REGISTRY[cls.name] = cls
    return cls


def make_controller(cfg: ControllerCfg) -> Controller:
    if cfg.name not in REGISTRY:
        raise ConfigError(
            f"controller.name: unknown controller {cfg.name!r}; known: {sorted(REGISTRY)}"
        )
    return REGISTRY[cfg.name](cfg.params)
