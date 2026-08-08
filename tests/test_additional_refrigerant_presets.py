import pytest

from liquid_cooling_sim import (
    PresetId,
    RefrigerationCycleMode,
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


def test_r744_two_stage_startup_completes_with_independent_condenser_sink() -> None:
    config = load_preset("r744_meg40_subcritical_property_only_v1")
    config.cycle.mode = RefrigerationCycleMode.TWO_STAGE_COMPRESSION

    assert config.ambient_temperature_k == pytest.approx(293.15)
    assert config.condenser_sink_temperature_k == pytest.approx(283.15)
    assert config.effective_condenser_sink_temperature_k == pytest.approx(283.15)
    # Reproduce the warm-machine boundary from the UI report while retaining
    # the independent 10 degC condenser heat sink.
    config.ambient_temperature_k = 303.15

    result = SimulationEngine().run(
        config,
        ScenarioSpec(id=ScenarioId.STARTUP_COOLDOWN, duration_s=180.0),
    )

    assert result.diagnostics.success, result.diagnostics.message
    assert result.summary["completed"] is True
    assert float(result.time_series.iloc[-1]["time_s"]) == pytest.approx(180.0)
    assert float(result.time_series["high_pressure_pa"].max()) < 7.0e6
    assert abs(result.diagnostics.mass_drift_fraction) <= 1.0e-4
    assert abs(result.diagnostics.energy_residual_fraction) <= 2.0e-3
    assert (
        result.diagnostics.maximum_pre_projection_mass_error_fraction
        <= 2.0e-4
    )
    assert (
        result.diagnostics.maximum_pre_projection_energy_error_fraction
        <= 2.0e-3
    )
    assert result.diagnostics.maximum_projection_correction_norm <= 1.0e-2
    assert not {
        "high_pressure_trip",
        "safety_trip",
        "solver_failure",
    } & {event.code for event in result.events}
    assert result.time_series["intermediate_refrigerant_mass_kg"].notna().all()
    assert (
        result.time_series["intermediate_refrigerant_mass_kg"] > 0.0
    ).all()
    assert (
        result.time_series["intermediate_pressure_pa"]
        - result.time_series["low_pressure_pa"]
    ).min() > 100.0
    assert (
        result.time_series["high_pressure_pa"]
        - result.time_series["intermediate_pressure_pa"]
    ).min() > 100.0
    active = result.time_series.loc[
        result.time_series["compressor_path_active"].astype(bool)
    ]
    assert not active.empty
    assert (
        active.iloc[0]["high_stage_compressor_speed_fraction"]
        > active.iloc[0]["low_stage_compressor_speed_fraction"]
    )


def test_r744_two_stage_load_step_uses_a_converged_running_initial_state() -> None:
    config = load_preset("r744_meg40_subcritical_property_only_v1")
    config.cycle.mode = RefrigerationCycleMode.TWO_STAGE_COMPRESSION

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
    assert (
        result.diagnostics.maximum_pre_projection_mass_error_fraction
        <= 2.0e-4
    )
    assert (
        result.diagnostics.maximum_pre_projection_energy_error_fraction
        <= 2.0e-3
    )
    assert result.diagnostics.maximum_projection_correction_norm <= 1.0e-2


def test_energy_residual_normalization_uses_throughput_when_signed_power_cancels() -> None:
    stored_change_j = -1_326.893
    signed_boundary_energy_j = -1_304.023
    resolved_boundary_throughput_j = 250_000.0

    residual = SimulationEngine._normalized_energy_residual(
        stored_change_j,
        signed_boundary_energy_j,
        resolved_boundary_throughput_j,
    )

    assert residual == pytest.approx(
        (stored_change_j - signed_boundary_energy_j)
        / resolved_boundary_throughput_j
    )


def test_r744_two_stage_off_cycle_projection_stays_local_near_equalization() -> None:
    config = load_preset("r744_meg40_subcritical_property_only_v1")
    config.cycle.mode = RefrigerationCycleMode.TWO_STAGE_COMPRESSION

    result = SimulationEngine().run(
        config,
        ScenarioSpec(
            id=ScenarioId.COMPRESSOR_LOCKOUT,
            duration_s=135.0,
            event_time_s=90.0,
            minimum_time_multiplier=0.5,
            load_start_fraction=1.20,
            load_end_fraction=0.05,
        ),
    )

    assert result.diagnostics.success, result.diagnostics.message
    assert result.summary["completed"] is True
    assert (
        result.diagnostics.maximum_pre_projection_mass_error_fraction
        <= 2.0e-4
    )
    assert (
        result.diagnostics.maximum_pre_projection_energy_error_fraction
        <= 2.0e-3
    )
    assert result.diagnostics.maximum_projection_correction_norm <= 1.0e-2
    pressure_order_remaps = [
        event
        for event in result.events
        if event.code == "two_stage_pressure_order_remap"
    ]
    assert pressure_order_remaps == []
    assert result.summary["two_stage_pressure_order_remap_count"] == 0
    assert (
        result.summary["maximum_pressure_order_remap_mass_error_fraction"]
        <= 1.0e-8
    )
    assert (
        result.summary["maximum_pressure_order_remap_energy_error_fraction"]
        <= 1.0e-8
    )


@pytest.mark.parametrize(
    "scenario",
    (
        ScenarioSpec(
            id=ScenarioId.COMPRESSOR_LOCKOUT,
            duration_s=180.0,
            minimum_time_multiplier=0.5,
            load_start_fraction=1.20,
            load_end_fraction=0.05,
        ),
        ScenarioSpec(
            id=ScenarioId.LOW_FLOW_FREEZE,
            duration_s=180.0,
            event_time_s=60.0,
            low_flow_ratio=0.40,
            protection_enabled=True,
            load_start_fraction=0.25,
        ),
    ),
    ids=("compressor-lockout", "low-flow-protection-trip"),
)
def test_r744_two_stage_off_cycle_scenarios_preserve_charge_to_completion(
    scenario: ScenarioSpec,
) -> None:
    config = load_preset("r744_meg40_subcritical_property_only_v1")
    config.cycle.mode = RefrigerationCycleMode.TWO_STAGE_COMPRESSION

    result = SimulationEngine().run(config, scenario)

    assert result.diagnostics.success, result.diagnostics.message
    assert result.summary["completed"] is True
    assert float(result.time_series.iloc[-1]["time_s"]) == pytest.approx(180.0)
    assert abs(result.diagnostics.mass_drift_fraction) <= 1.0e-4
    assert abs(result.diagnostics.energy_residual_fraction) <= 2.0e-3
    assert (
        result.diagnostics.maximum_pre_projection_mass_error_fraction
        <= 2.0e-4
    )
    assert (
        result.diagnostics.maximum_pre_projection_energy_error_fraction
        <= 2.0e-3
    )
    assert result.diagnostics.maximum_projection_correction_norm <= 1.0e-2
    restart_remaps = [
        event
        for event in result.events
        if event.code == "two_stage_restart_inventory_remap"
    ]
    if scenario.id == ScenarioId.COMPRESSOR_LOCKOUT:
        assert len(restart_remaps) == 1
        assert restart_remaps[0].time_s == pytest.approx(160.0)
        assert result.summary["two_stage_restart_remap_count"] == 1
        assert (
            result.summary["maximum_restart_remap_mass_error_fraction"]
            < 1.0e-8
        )
        assert (
            result.summary["maximum_restart_remap_energy_error_fraction"]
            < 1.0e-8
        )
        # Re-establishing a running low/intermediate/high topology from three
        # crossed, communicating off-cycle pressure labels is a discrete mode
        # remap rather than an ordinary endpoint projection.  Keep it separate
        # from the strict 0.01 local-projection gate and bound it explicitly.
        assert result.summary["maximum_restart_remap_correction_norm"] <= 0.60
        assert "Remap residuals" in restart_remaps[0].message
        pressure_order_remaps = [
            event
            for event in result.events
            if event.code == "two_stage_pressure_order_remap"
        ]
        assert len(pressure_order_remaps) <= 1
        assert result.summary["two_stage_pressure_order_remap_count"] == len(
            pressure_order_remaps
        )
        pressure_order_trips = [
            event
            for event in result.events
            if event.code == "two_stage_pressure_order_trip"
        ]
        if pressure_order_remaps:
            assert pressure_order_remaps[0].time_s >= restart_remaps[0].time_s
            assert len(pressure_order_trips) == 1
            assert pressure_order_trips[0].time_s == pytest.approx(
                pressure_order_remaps[0].time_s
            )
            assert bool(result.time_series.iloc[-1]["compressor_running"]) is False
            assert result.summary["model_state_limit_active"] is True
            assert "model-state limits" in result.diagnostics.message
            assert "low/high-stage mass flow=" in pressure_order_trips[0].message
        else:
            assert pressure_order_trips == []
        assert (
            result.summary["maximum_pressure_order_remap_mass_error_fraction"]
            <= 1.0e-8
        )
        assert (
            result.summary["maximum_pressure_order_remap_energy_error_fraction"]
            <= 1.0e-8
        )
        zone_simplex_remaps = [
            event
            for event in result.events
            if event.code == "two_stage_condenser_zone_simplex_remap"
        ]
        assert result.summary["two_stage_zone_simplex_remap_count"] == len(
            zone_simplex_remaps
        )
        assert (
            result.summary["maximum_zone_simplex_remap_mass_error_fraction"]
            <= 1.0e-8
        )
        assert (
            result.summary["maximum_zone_simplex_remap_energy_error_fraction"]
            <= 1.0e-8
        )
    else:
        assert restart_remaps == []
        assert result.summary["two_stage_restart_remap_count"] == 0
    assert not any(event.code == "solver_failure" for event in result.events)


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
