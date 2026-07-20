import pytest

from liquid_cooling_sim import (
    PresetId,
    ScenarioId,
    ScenarioSpec,
    SimulationEngine,
    load_preset,
)
from liquid_cooling_sim.presets import preset_info
from liquid_cooling_sim.properties import CoolPropRefrigerantBackend
from liquid_cooling_sim.reporting import (
    assess_cycle_physical_plausibility,
    assess_result,
)


@pytest.mark.parametrize(
    "preset_id",
    (
        PresetId.R32_MEG40_PROPERTY_ONLY_V1,
        PresetId.R290_MEG40_PROPERTY_ONLY_V1,
        PresetId.R454C_MEG40_FIXED_COMPOSITION_PROPERTY_ONLY_V1,
        "r744_meg40_subcritical_property_only_v1",
    ),
)
def test_new_preset_pressure_envelopes_are_inside_property_domains(
    preset_id: PresetId,
) -> None:
    config = load_preset(preset_id)
    backend = CoolPropRefrigerantBackend(config.refrigerant.name)

    assert (
        config.refrigerant.high_pressure_trip_pa
        < backend.maximum_saturation_pressure_pa
    )
    assert (
        config.refrigerant.low_pressure_trip_pa
        < config.refrigerant.running_initial_low_pressure_pa
        < config.refrigerant.running_initial_high_pressure_pa
        < config.refrigerant.high_pressure_trip_pa
    )
    low_dew = backend.state_pq(
        config.refrigerant.running_initial_low_pressure_pa,
        1.0,
    )
    high_bubble = backend.state_pq(
        config.refrigerant.running_initial_high_pressure_pa,
        0.0,
    )
    assert low_dew.temperature_k < high_bubble.temperature_k


@pytest.mark.parametrize(
    "preset_id",
    (
        PresetId.R32_MEG40_PROPERTY_ONLY_V1,
        PresetId.R290_MEG40_PROPERTY_ONLY_V1,
    ),
)
@pytest.mark.parametrize(
    ("scenario_id", "event_time_s"),
    (
        (ScenarioId.STARTUP_COOLDOWN, None),
        (ScenarioId.LOAD_STEP, 90.0),
    ),
)
def test_r32_and_r290_candidates_complete_real_180_second_runs(
    preset_id: PresetId,
    scenario_id: ScenarioId,
    event_time_s: float | None,
) -> None:
    config = load_preset(preset_id)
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
    assert abs(result.diagnostics.mass_drift_fraction) <= 1.0e-4
    assert abs(result.diagnostics.energy_residual_fraction) <= 2.0e-3
    assert result.diagnostics.maximum_pre_projection_mass_error_fraction <= 2.0e-4
    assert result.diagnostics.maximum_pre_projection_energy_error_fraction <= 2.0e-3
    assert result.diagnostics.maximum_projection_correction_norm <= 1.0e-2
    assert not {
        "low_pressure_trip",
        "high_pressure_trip",
        "safety_trip",
        "evaporator_superheat_model_limit",
        "condenser_subcool_model_limit",
    } & {event.code for event in result.events}
    physical = assess_cycle_physical_plausibility(
        result.time_series,
        config,
        events=result.events,
        summary=result.summary,
    )
    assert physical.passed is True, physical.status

    assessment = assess_result(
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
    assert assessment.numerical_quality_passed is True
    assert physical.passed is True, physical.status
    if scenario_id == ScenarioId.LOAD_STEP:
        assert result.summary["steady_state_initialization_used"] is True
        assert result.summary["scenario_event_compressor_running"] is True
        assert result.summary["scenario_event_compressor_mass_flow_kg_s"] > 0.0


def test_r744_candidate_is_explicitly_limited_to_subcritical_scope() -> None:
    preset_id = "r744_meg40_subcritical_property_only_v1"
    config = load_preset(preset_id)
    info = preset_info(preset_id)
    backend = CoolPropRefrigerantBackend(config.refrigerant.name)
    result = SimulationEngine().run(
        config,
        ScenarioSpec(id=ScenarioId.STARTUP_COOLDOWN, duration_s=180.0),
    )

    assert info.calibration_kind == "property_only"
    assert config.refrigerant.name == "R744"
    assert info.safety_class == "A1"
    assert "亚临界" in info.model_limitations
    assert "跨临界" in info.model_limitations
    assert config.refrigerant.low_pressure_trip_pa > 517_964.34
    assert config.refrigerant.running_initial_high_pressure_pa < backend.critical_pressure_pa
    assert config.refrigerant.high_pressure_trip_pa < backend.maximum_saturation_pressure_pa
    assert result.diagnostics.success, result.diagnostics.message
    assert result.summary["completed"] is True
    assert float(result.time_series.iloc[-1]["time_s"]) == pytest.approx(180.0)
    assert abs(result.diagnostics.mass_drift_fraction) <= 1.0e-4
    assert abs(result.diagnostics.energy_residual_fraction) <= 2.0e-3
    physical = assess_cycle_physical_plausibility(
        result.time_series,
        config,
        events=result.events,
        summary=result.summary,
    )
    assert physical.passed is True, physical.status


def test_r744_subcritical_candidate_completes_180_second_load_step() -> None:
    config = load_preset("r744_meg40_subcritical_property_only_v1")
    result = SimulationEngine().run(
        config,
        ScenarioSpec(
            id=ScenarioId.LOAD_STEP,
            duration_s=180.0,
            event_time_s=90.0,
        ),
    )

    assert result.diagnostics.success, result.diagnostics.message
    assert result.summary["completed"] is True
    assert result.summary["steady_state_initialization_used"] is True
    assert result.summary["scenario_event_compressor_running"] is True
    assert float(result.time_series.iloc[-1]["time_s"]) == pytest.approx(180.0)
    assert abs(result.diagnostics.mass_drift_fraction) <= 1.0e-4
    assert abs(result.diagnostics.energy_residual_fraction) <= 2.0e-3
    assert result.diagnostics.maximum_pre_projection_mass_error_fraction <= 2.0e-4
    assert result.diagnostics.maximum_pre_projection_energy_error_fraction <= 2.0e-3
    assert result.diagnostics.maximum_projection_correction_norm <= 1.0e-2
    assert not {
        "low_pressure_trip",
        "high_pressure_trip",
        "safety_trip",
        "evaporator_superheat_model_limit",
        "condenser_subcool_model_limit",
    } & {event.code for event in result.events}
    physical = assess_cycle_physical_plausibility(
        result.time_series,
        config,
        events=result.events,
        summary=result.summary,
    )
    assert physical.passed is True, physical.status


def test_r744_transcritical_pressure_request_is_structurally_rejected() -> None:
    config = load_preset("r744_meg40_subcritical_property_only_v1")
    config.refrigerant.high_pressure_trip_pa = 8_000_000.0
    result = SimulationEngine().run(
        config,
        ScenarioSpec(id=ScenarioId.STARTUP_COOLDOWN, duration_s=10.0),
    )

    assert result.diagnostics.success is False
    assert result.time_series.empty
    assert "saturation-pressure ceiling" in result.diagnostics.message
    assert any(event.code == "solver_failure" for event in result.events)


def test_r454c_fixed_composition_candidate_completes_180_second_load_step() -> None:
    config = load_preset(
        PresetId.R454C_MEG40_FIXED_COMPOSITION_PROPERTY_ONLY_V1
    )
    info = preset_info(
        PresetId.R454C_MEG40_FIXED_COMPOSITION_PROPERTY_ONLY_V1
    )
    result = SimulationEngine().run(
        config,
        ScenarioSpec(
            id=ScenarioId.LOAD_STEP,
            duration_s=180.0,
            event_time_s=90.0,
        ),
    )

    assert info.calibration_kind == "property_only"
    assert config.refrigerant.name == "R454C"
    assert config.refrigerant.charge_kg == pytest.approx(1.25)
    assert config.condenser.ua_single_phase_w_k == pytest.approx(346.5)
    assert config.condenser.ua_two_phase_w_k == pytest.approx(742.5)
    assert result.diagnostics.success, result.diagnostics.message
    assert result.summary["completed"] is True
    assert float(result.time_series.iloc[-1]["time_s"]) == pytest.approx(180.0)
    assert abs(result.diagnostics.mass_drift_fraction) <= 1.0e-4
    assert abs(result.diagnostics.energy_residual_fraction) <= 2.0e-3
    assert result.diagnostics.maximum_pre_projection_mass_error_fraction <= 2.0e-4
    assert result.diagnostics.maximum_pre_projection_energy_error_fraction <= 2.0e-3
    assert result.diagnostics.maximum_projection_correction_norm <= 1.0e-2
    assert not {
        "low_pressure_trip",
        "high_pressure_trip",
        "safety_trip",
        "evaporator_superheat_model_limit",
        "condenser_subcool_model_limit",
    } & {event.code for event in result.events}
    physical = assess_cycle_physical_plausibility(
        result.time_series,
        config,
        events=result.events,
        summary=result.summary,
    )
    assert physical.passed is True, physical.status
