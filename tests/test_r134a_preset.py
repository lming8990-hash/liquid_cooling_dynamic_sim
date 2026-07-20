import pytest

from liquid_cooling_sim.config import ScenarioId, default_config
from liquid_cooling_sim.engine import ScenarioSpec, SimulationEngine
from liquid_cooling_sim.reporting import (
    assess_cycle_physical_plausibility,
    assess_result,
)


def test_zero_condenser_approach_remains_a_nonnegative_steady_constraint() -> None:
    config = default_config()
    config.refrigerant.minimum_condenser_outlet_approach_k = 0.0
    config.solver.output_period_s = 1.0
    result = SimulationEngine().run(
        config,
        ScenarioSpec(
            id=ScenarioId.LOAD_STEP,
            duration_s=2.0,
            event_time_s=1.0,
            load_start_fraction=0.5,
            load_end_fraction=0.5,
        ),
    )

    assert result.diagnostics.success, result.diagnostics.message
    initial = result.time_series.iloc[0]
    assert float(initial["condenser_air_heat_w"]) > 0.0
    assert (
        float(initial["condenser_outlet_temperature_k"])
        >= config.ambient_temperature_k - 5.0e-5
    )


@pytest.mark.parametrize(
    ("scenario_id", "event_time_s"),
    (
        (ScenarioId.STARTUP_COOLDOWN, None),
        (ScenarioId.LOAD_STEP, 90.0),
    ),
)
def test_default_r134a_real_180_second_runs_pass_numerical_and_physical_gates(
    scenario_id: ScenarioId,
    event_time_s: float | None,
) -> None:
    config = default_config()
    result = SimulationEngine().run(
        config,
        ScenarioSpec(
            id=scenario_id,
            duration_s=180.0,
            event_time_s=event_time_s,
        ),
    )

    assert result.diagnostics.success, result.diagnostics.message
    assert result.summary["completed"] is True
    assert float(result.time_series.iloc[-1]["time_s"]) == pytest.approx(180.0)
    assert result.diagnostics.maximum_pre_projection_mass_error_fraction <= 2.0e-4
    assert result.diagnostics.maximum_pre_projection_energy_error_fraction <= 2.0e-3
    assert result.diagnostics.maximum_projection_correction_norm <= 1.0e-2

    run_assessment = assess_result(
        result,
        config,
        scenario_id,
        event_time_s=event_time_s,
    )
    physical = assess_cycle_physical_plausibility(
        result.time_series,
        config,
        events=result.events,
        summary=result.summary,
    )
    assert run_assessment.numerical_quality_passed is True
    assert physical.passed is True, physical.status
    assert (
        physical.sustained_minimum_condenser_approach_k
        >= config.refrigerant.minimum_condenser_outlet_approach_k - 5.0e-2
    )
    assert (
        physical.sustained_minimum_superheat_k
        >= config.controller.eev_superheat.low_superheat_close_k - 5.0e-2
    )
    assert not {
        "low_pressure_trip",
        "high_pressure_trip",
        "safety_trip",
        "evaporator_superheat_model_limit",
        "condenser_subcool_model_limit",
    } & {event.code for event in result.events}

    if scenario_id == ScenarioId.STARTUP_COOLDOWN:
        assert physical.transient_excursion_recovered is True
        assert float(result.time_series.iloc[-1]["tank_temperature_k"]) < float(
            result.time_series.iloc[0]["tank_temperature_k"]
        )
    else:
        assert result.summary["steady_state_initialization_used"] is True
        assert result.summary["scenario_event_compressor_running"] is True
        assert result.summary["scenario_event_compressor_mass_flow_kg_s"] > 0.0
