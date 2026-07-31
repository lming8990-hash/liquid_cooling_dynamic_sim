"""Cross-scenario smoke coverage for system-equivalent cycle architectures.

The advanced architectures are intentionally not topology-resolved, but they
must still execute every public liquid-side/control scenario without leaking
reference-envelope refrigerant points into the selected-cycle namespace.
"""

from __future__ import annotations

import numpy as np
import pytest

from liquid_cooling_sim.config import (
    RefrigerationCycleMode,
    ScenarioId,
    default_config,
)
from liquid_cooling_sim.engine import ScenarioSpec, SimulationEngine
from liquid_cooling_sim.cycle_runtime import build_cycle_runtime_projection


ADVANCED_MODES = (
    RefrigerationCycleMode.PARALLEL_DUAL_CIRCUIT,
    RefrigerationCycleMode.ECONOMIZED_VAPOR_INJECTION,
    RefrigerationCycleMode.CASCADE,
    RefrigerationCycleMode.AUTO_CASCADE,
    RefrigerationCycleMode.TRANSCRITICAL_CO2,
)


def _short_scenario(scenario_id: ScenarioId) -> ScenarioSpec:
    common: dict[str, object] = {
        "id": scenario_id,
        "duration_s": 2.0,
        "event_time_s": 1.0,
        "label": f"matrix-{scenario_id.value}",
    }
    if scenario_id == ScenarioId.TANK_SWEEP:
        common["tank_volume_multiplier"] = 2.0
    elif scenario_id == ScenarioId.COMPRESSOR_LOCKOUT:
        common["minimum_time_multiplier"] = 0.5
    elif scenario_id == ScenarioId.PID_COMPARE:
        common.update(kp_multiplier=1.15, ki_multiplier=1.10, kd_multiplier=0.90)
    elif scenario_id == ScenarioId.LOW_FLOW_FREEZE:
        common.update(low_flow_ratio=0.80, protection_enabled=True)
    return ScenarioSpec(**common)


@pytest.mark.parametrize("mode", ADVANCED_MODES)
@pytest.mark.parametrize("scenario_id", tuple(ScenarioId))
def test_advanced_cycle_runs_every_public_scenario(
    mode: RefrigerationCycleMode,
    scenario_id: ScenarioId,
) -> None:
    config = default_config()
    config.cycle.mode = mode
    config.cycle.transcritical_co2.ejector_enabled = False

    result = SimulationEngine().run(config, _short_scenario(scenario_id))

    assert result.diagnostics.success, result.diagnostics.message
    assert not result.time_series.empty
    assert result.time_series["time_s"].iloc[-1] == pytest.approx(2.0)
    assert result.time_series["cycle_mode"].eq(mode.value).all()
    assert result.time_series["cycle_transient_support_level"].eq(
        "system_equivalent"
    ).all()
    assert result.summary["cycle_mode"] == mode.value
    assert result.summary["support_level"] == "system_equivalent"

    for column in (
        "tank_temperature_k",
        "load_temperature_k",
        "flow_m3_s",
        "compressor_power_w",
        "evaporator_heat_w",
    ):
        assert np.isfinite(result.time_series[column].astype(float)).all(), column

    # The internal reference envelope is available for audit only.  It must not
    # be re-labelled as a real pressure solution for the selected architecture.
    assert result.time_series["low_pressure_pa"].isna().all()
    assert result.time_series["high_pressure_pa"].isna().all()
    assert result.time_series["reference_low_pressure_pa"].notna().any()
    assert result.time_series["reference_high_pressure_pa"].notna().any()


def test_r744_reference_separates_condenser_sink_from_liquid_ambient() -> None:
    config = default_config()
    config.cycle.mode = RefrigerationCycleMode.TRANSCRITICAL_CO2
    config.ambient_temperature_k = 303.15

    projection = build_cycle_runtime_projection(config)
    reference = projection.reference_config

    assert reference.ambient_temperature_k == pytest.approx(303.15)
    assert reference.effective_condenser_sink_temperature_k == pytest.approx(
        283.15
    )
    assert projection.reference_sink_temperature_k == pytest.approx(283.15)
    assert "liquid-side tank retains the user ambient" in (
        projection.assumptions_text
    )

    result = SimulationEngine().run(
        config,
        _short_scenario(ScenarioId.LOAD_STEP),
    )

    assert result.diagnostics.success, result.diagnostics.message
    frame = result.time_series
    assert frame["r744_reference_heat_sink_temperature_k"].eq(283.15).all()
    assert frame["r744_user_ambient_temperature_k"].eq(303.15).all()
    assert frame["r744_reference_sink_separate_from_user_ambient"].eq(True).all()
    # At the running setpoint, the public liquid-side tank still receives the
    # configured 4 W/K * 10 K = 40 W ambient heat gain.  The internal 10 C
    # condenser anchor must not erase or reverse that liquid-side boundary.
    assert frame["ambient_tank_heat_w"].iloc[0] == pytest.approx(40.0, abs=0.1)
    assert frame["high_pressure_pa"].isna().all()
    assert frame["reference_high_pressure_pa"].notna().any()
