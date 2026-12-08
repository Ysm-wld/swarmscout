"""Controllers. Importing this package registers all of them in ``REGISTRY``."""

from . import legacy, oracle, pso  # noqa: F401  (registration side effect)
from .base import REGISTRY, Controller, Observation, make_controller

__all__ = ["REGISTRY", "Controller", "Observation", "make_controller"]
