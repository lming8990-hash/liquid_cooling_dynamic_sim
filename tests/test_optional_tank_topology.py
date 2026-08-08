import json

import numpy as np
import pytest
from pydantic import ValidationError

from liquid_cooling_sim.config import ScenarioId, SimulationConfig, default_config
from liquid_cooling_sim.engine import (
    ScenarioSpec,
    SimulationEngine,
    build_effective_config,
)
from liquid_cooling_sim.scenarios import build_scenario_specs


def test_legacy_json_defaults_to_mixed_tank_topology() -> None:
    payload = default_config().model_dump()
    payload["tank"].pop("in_loop")
    payload["tank"].pop("direct_loop_volume_m3")

    restored = SimulationConfig.model_validate_json(json.dumps(payload))

    assert restored.tank.in_loop is True
    assert restored.tank.direct_loop_volume_m3 == pytest.approx(0.002)
    assert restored.tank.active_volume_m3 == pytest.approx(
        restored.tank.volume_m3
    )
    assert restored.tank.active_ambient_ua_w_k == pytest.approx(
        restored.tank.ambient_ua_w_k
    )


def test_direct_loop_requires_positive_finite_liquid_inventory() -> None:
    for invalid in (0.0, -0.001, float("nan"), float("inf")):
        payload = default_config().model_dump()
        payload["tank"]["in_loop"] = False
        payload["tank"]["direct_loop_volume_m3"] = invalid

        with pytest.raises(ValidationError):
            SimulationConfig.model_validate(payload)


def test_tank_sweep_scales_only_the_active_topology_volume() -> None:
    scenario = ScenarioSpec(
        id=ScenarioId.TANK_SWEEP,
        tank_volume_multiplier=2.0,
    )

    tank_config = default_config()
    tank_effective = build_effective_config(tank_config, scenario)
    assert tank_effective.tank.volume_m3 == pytest.approx(0.040)
    assert tank_effective.tank.direct_loop_volume_m3 == pytest.approx(0.002)

    direct_config = default_config()
    direct_config.tank.in_loop = False
    direct_effective = build_effective_config(direct_config, scenario)
    assert direct_effective.tank.volume_m3 == pytest.approx(0.020)
    assert direct_effective.tank.direct_loop_volume_m3 == pytest.approx(0.004)
    assert [
        spec.label
        for spec in build_scenario_specs(direct_config, ScenarioId.TANK_SWEEP)
    ] == [
        "0.5×直通回路等效容积",
        "1×直通回路等效容积",
        "2×直通回路等效容积",
        "4×直通回路等效容积",
    ]


def test_direct_loop_uses_finite_inventory_and_excludes_tank_ambient_ua() -> None:
    config = default_config()
    config.tank.in_loop = False
    config.tank.direct_loop_volume_m3 = 0.0025
    config.tank.ambient_ua_w_k = 40.0
    config.ambient_temperature_k = config.tank.initial_temperature_k + 10.0
    config.solver.duration_s = 2.0
    config.solver.output_period_s = 1.0
    config.solver.max_step_s = 1.0

    result = SimulationEngine().run(
        config,
        ScenarioSpec(
            id=ScenarioId.STARTUP_COOLDOWN,
            duration_s=2.0,
            label="direct-loop regression",
        ),
    )

    assert result.diagnostics.success, result.diagnostics.message
    frame = result.time_series
    assert not frame.empty
    assert (frame["tank_in_loop"] == False).all()  # noqa: E712
    assert np.allclose(frame["active_coolant_volume_m3"], 0.0025)
    assert np.allclose(frame["active_coolant_ambient_ua_w_k"], 0.0)
    assert np.allclose(frame["ambient_tank_heat_w"], 0.0)
    assert np.isfinite(frame["tank_temperature_k"]).all()
    assert frame["tank_temperature_k"].nunique() > 1
