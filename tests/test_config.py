import math

import pytest

from swarmscout.config import (
    ConfigError,
    apply_overrides,
    config_hash,
    load_scenario,
    scenario_from_dict,
    scenario_to_dict,
)

from .conftest import SCENARIOS, V2_OBSTACLES


def test_scenarios_load(open_cfg, obstacles_cfg):
    assert open_cfg.arena.obstacles == ()
    assert obstacles_cfg.arena.obstacles == tuple(tuple(float(v) for v in r) for r in V2_OBSTACLES)
    assert obstacles_cfg.comms.occlusion and obstacles_cfg.sensing.occlusion


def test_round_trip_and_hash_stable(open_cfg):
    d = scenario_to_dict(open_cfg)
    again = scenario_from_dict(d)
    assert again == open_cfg
    assert config_hash(again) == config_hash(open_cfg)
    reordered = dict(reversed(list(d.items())))
    assert config_hash(scenario_from_dict(reordered)) == config_hash(open_cfg)


def test_hash_changes_with_values(open_cfg):
    d = apply_overrides(scenario_to_dict(open_cfg), {"comms.radius": 0})
    assert config_hash(scenario_from_dict(d)) != config_hash(open_cfg)


def test_overrides_dotted_keys():
    cfg = load_scenario(
        SCENARIOS / "open.yaml",
        {"comms.radius": math.inf, "controller.params.w": 0.5, "sensing.radius": 60},
    )
    assert cfg.comms.radius == math.inf
    assert cfg.controller.params["w"] == 0.5
    assert cfg.sensing.radius == 60


@pytest.mark.parametrize(
    "override, field",
    [
        ({"sensing.radius": -1}, "sensing.radius"),
        ({"sensing.p_detect": 1.5}, "sensing.p_detect"),
        ({"swarm.n_agents": 0}, "swarm.n_agents"),
        ({"swarm.speed_clip": "diag"}, "swarm.speed_clip"),
        ({"run.k_observers": []}, "run.k_observers"),
        ({"swarm.v_max": 100.0}, "swarm.v_max"),  # tunnelling guard (obstacle side 80)
        ({"arena.obstacles": [[990, 10, 50, 50]]}, "arena.obstacles[0]"),
    ],
)
def test_invalid_values_name_the_field(override, field):
    with pytest.raises(ConfigError, match=field.split("[")[0].replace(".", r"\.")):
        load_scenario(SCENARIOS / "obstacles.yaml", override)


def test_unknown_keys_rejected(open_cfg):
    d = scenario_to_dict(open_cfg)
    d["sensing"]["range"] = 3
    with pytest.raises(ConfigError, match="unknown key"):
        scenario_from_dict(d)
    d = scenario_to_dict(open_cfg)
    d["extra"] = {}
    with pytest.raises(ConfigError, match="unknown section"):
        scenario_from_dict(d)
