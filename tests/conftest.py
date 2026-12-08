from pathlib import Path

import pytest

from swarmscout.config import load_scenario

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ROOT / "configs" / "scenarios"
V2_OBSTACLES = (
    (80, 80, 120, 280),
    (800, 170, 140, 140),
    (180, 450, 180, 120),
    (400, 130, 120, 80),
    (620, 390, 160, 100),
)


@pytest.fixture
def open_cfg():
    return load_scenario(SCENARIOS / "open.yaml")


@pytest.fixture
def obstacles_cfg():
    return load_scenario(SCENARIOS / "obstacles.yaml")
