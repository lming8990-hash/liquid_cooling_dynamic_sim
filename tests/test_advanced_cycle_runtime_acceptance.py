"""Acceptance contract for runnable system-equivalent advanced cycles.

These tests deliberately distinguish a useful system-level transient from a
topology-resolved refrigerant calculation.  Advanced architectures must run
the liquid/control model, disclose their reference solve, and never publish
reference pressure or cycle-point values as if they belonged to the requested
architecture.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from liquid_cooling_sim import (
    RefrigerationCycleMode,
    ScenarioId,
    ScenarioSpec,
    SimulationConfig,
    SimulationEngine,
    SimulationResult,
    default_config,
)
from liquid_cooling_sim.cycle_runtime import build_cycle_runtime_projection
from liquid_cooling_sim.engine import EventRecord


SYSTEM_EQUIVALENT_MODES = (
    RefrigerationCycleMode.PARALLEL_DUAL_CIRCUIT,
    RefrigerationCycleMode.ECONOMIZED_VAPOR_INJECTION,
    RefrigerationCycleMode.CASCADE,
    RefrigerationCycleMode.AUTO_CASCADE,
    RefrigerationCycleMode.TRANSCRITICAL_CO2,
)


@dataclass(frozen=True)
class EquivalentRun:
    config: SimulationConfig
    result: SimulationResult


class _ReferenceResultStubEngine(SimulationEngine):
    """Use a prepared reference result while exercising the public projection path."""

    def __init__(self, reference_result: SimulationResult) -> None:
        super().__init__()
        self._reference_result = reference_result
        self._projecting = False

    def run(
        self,
        config: SimulationConfig,
        scenario: ScenarioSpec,
    ) -> SimulationResult:
        if self._projecting:
            return self._reference_result
        self._projecting = True
        try:
            return super().run(config, scenario)
        finally:
            self._projecting = False


@pytest.fixture(scope="module")
def equivalent_runs() -> dict[RefrigerationCycleMode, EquivalentRun]:
    runs: dict[RefrigerationCycleMode, EquivalentRun] = {}
    scenario = ScenarioSpec(
        id=ScenarioId.STARTUP_COOLDOWN,
        duration_s=0.05,
        label="advanced-cycle system-equivalent acceptance",
    )
    for mode in SYSTEM_EQUIVALENT_MODES:
        config = default_config()
        config.cycle.mode = mode
        config.solver.output_period_s = 0.05
        config.solver.max_step_s = 0.05
        config.protection.enabled = False
        result = SimulationEngine().run(config, scenario)
        runs[mode] = EquivalentRun(config=config, result=result)
    return runs


@pytest.mark.parametrize("mode", SYSTEM_EQUIVALENT_MODES)
def test_advanced_cycle_short_startup_is_an_explicit_equivalent_run(
    equivalent_runs: dict[RefrigerationCycleMode, EquivalentRun],
    mode: RefrigerationCycleMode,
) -> None:
    run = equivalent_runs[mode]
    config = run.config
    result = run.result
    frame = result.time_series

    assert config.cycle.can_run_transient is True
    assert config.cycle.transient_support_level == "system_equivalent"
    assert result.diagnostics.success, result.diagnostics.message
    assert result.summary["completed"] is True
    assert not frame.empty

    # The requested architecture identity must survive the internal reference
    # projection on all public result surfaces.
    assert result.summary["cycle_mode"] == mode.value
    assert result.summary["cycle_transient_support_level"] == "system_equivalent"
    assert result.summary["support_level"] == "system_equivalent"
    assert result.diagnostics.cycle_mode == mode.value
    assert result.diagnostics.support_level == "system_equivalent"
    assert frame.columns.is_unique
    assert set(frame["cycle_mode"].astype(str)) == {mode.value}
    assert set(frame["cycle_transient_support_level"].astype(str)) == {
        "system_equivalent"
    }
    assert set(frame["support_level"].astype(str)) == {"system_equivalent"}

    # The system-level liquid/control response remains usable.
    for column in (
        "tank_temperature_k",
        "load_temperature_k",
        "flow_m3_s",
        "load_to_coolant_heat_w",
        "coolant_to_evaporator_heat_w",
        "evaporator_heat_w",
        "compressor_power_w",
    ):
        assert column in frame
        assert np.isfinite(frame[column].astype(float)).all(), column

    boundary_events = [
        event for event in result.events if event.code == "equivalent_model_boundary"
    ]
    assert len(boundary_events) == 1
    assert boundary_events[0].time_s == pytest.approx(0.0)
    assert boundary_events[0].severity == "warning"
    assert "system-equivalent" in boundary_events[0].message
    assert result.diagnostics.warnings
    assert any("system-equivalent" in item for item in result.diagnostics.warnings)
    assert result.diagnostics.reference_solver_mode in {
        "single_stage",
        "two_stage_compression",
    }
    assert result.diagnostics.property_fluid
    assert result.diagnostics.assumptions


def test_reference_cycle_safety_events_are_namespaced_before_projection() -> None:
    scenario = ScenarioSpec(
        id=ScenarioId.STARTUP_COOLDOWN,
        duration_s=0.05,
        label="reference-event namespace",
    )
    config = default_config()
    config.cycle.mode = RefrigerationCycleMode.CASCADE
    config.solver.output_period_s = 0.05
    config.solver.max_step_s = 0.05
    projection = build_cycle_runtime_projection(config)
    reference_result = SimulationEngine().run(projection.reference_config, scenario)
    reference_result.events.extend(
        (
            EventRecord(0.01, "high_pressure_trip", "warning", "参考高压保护动作"),
            EventRecord(0.01, "protection_latched", "warning", "参考保护锁存"),
            EventRecord(0.01, "safety_trip", "trip", "参考保护停机"),
        )
    )
    reference_result.time_series.loc[
        reference_result.time_series.index[-1],
        "alarms",
    ] = "high_pressure_trip,protection_latched"

    result = _ReferenceResultStubEngine(reference_result).run(config, scenario)
    event_codes = {event.code for event in result.events}

    assert "reference_high_pressure_trip" in event_codes
    assert "reference_protection_latched" in event_codes
    assert "reference_safety_trip" in event_codes
    assert "high_pressure_trip" not in event_codes
    assert "protection_latched" not in event_codes
    assert "safety_trip" not in event_codes
    assert all(
        event.message.startswith("参考求解器：")
        for event in result.events
        if event.code.startswith("reference_")
    )
    assert (
        result.time_series["alarms"].iloc[-1]
        == "reference_high_pressure_trip,reference_protection_latched"
    )


@pytest.mark.parametrize("mode", SYSTEM_EQUIVALENT_MODES)
def test_reference_refrigerant_states_are_not_published_as_physical_results(
    equivalent_runs: dict[RefrigerationCycleMode, EquivalentRun],
    mode: RefrigerationCycleMode,
) -> None:
    result = equivalent_runs[mode].result
    frame = result.time_series

    point_prefixes = (
        "compressor_suction_",
        "compressor_discharge_",
        "condenser_inlet_",
        "condenser_outlet_",
        "evaporator_inlet_",
        "evaporator_outlet_",
        "eev_inlet_",
        "eev_outlet_",
        "low_stage_suction_",
        "low_stage_discharge_",
        "intercooler_inlet_",
        "intercooler_outlet_",
        "high_stage_suction_",
        "high_stage_discharge_",
    )
    explicitly_reference_only = {
        "low_pressure_pa",
        "high_pressure_pa",
        "intermediate_pressure_pa",
        "superheat_k",
        "subcool_k",
        "calculated_superheat_k",
        "calculated_subcool_k",
        "model_evaporator_superheat_k",
        "model_condenser_subcool_k",
        "compressor_refrigerant_mass_flow_kg_s",
        "eev_refrigerant_mass_flow_kg_s",
        "refrigerant_mass_kg",
        "mass_drift_fraction",
        "eev_outlet_vapor_quality",
    }
    public_reference_fields = sorted(
        column
        for column in frame.columns
        if column in explicitly_reference_only
        or column.startswith(point_prefixes)
    )

    assert public_reference_fields
    for column in public_reference_fields:
        assert frame[column].isna().all(), column
        assert f"reference_{column}" in frame.columns, column

    # The reference solve remains available under an unmistakable namespace,
    # so diagnostics can be reproduced without masquerading as selected-cycle
    # point data.
    for column in (
        "reference_low_pressure_pa",
        "reference_high_pressure_pa",
        "reference_compressor_suction_temperature_k",
    ):
        assert column in frame
        assert np.isfinite(frame[column].astype(float)).any(), column

    assert np.isnan(float(result.summary["maximum_high_pressure_pa"]))
    assert np.isfinite(float(result.summary["reference_maximum_high_pressure_pa"]))
    assert result.diagnostics.reference_mass_drift_fraction is not None
    assert result.diagnostics.reference_energy_residual_fraction is not None
    assert result.diagnostics.reference_configured_charge_error_fraction is not None


def test_parallel_and_cascade_charge_accounting_closes(
    equivalent_runs: dict[RefrigerationCycleMode, EquivalentRun],
) -> None:
    parallel = equivalent_runs[
        RefrigerationCycleMode.PARALLEL_DUAL_CIRCUIT
    ].result.time_series
    assert np.allclose(
        parallel["parallel_total_charge_kg"],
        parallel["parallel_circuit_a_charge_kg"]
        + parallel["parallel_circuit_b_charge_kg"],
    )
    assert np.allclose(parallel["parallel_charge_closure_kg"], 0.0)

    cascade = equivalent_runs[
        RefrigerationCycleMode.CASCADE
    ].result.time_series
    assert np.allclose(
        cascade["cascade_total_charge_kg"],
        cascade["cascade_low_stage_charge_kg"]
        + cascade["cascade_high_stage_charge_kg"],
    )
    assert np.allclose(cascade["cascade_charge_closure_kg"], 0.0)


def test_auto_cascade_component_accounting_closes_without_claiming_local_flash(
    equivalent_runs: dict[RefrigerationCycleMode, EquivalentRun],
) -> None:
    frame = equivalent_runs[
        RefrigerationCycleMode.AUTO_CASCADE
    ].result.time_series

    assert set(frame["auto_cascade_component_1_name"].astype(str)) == {"R134a"}
    assert set(frame["auto_cascade_component_2_name"].astype(str)) == {"R23"}
    assert np.allclose(
        frame["auto_cascade_component_mass_sum_kg"],
        frame["auto_cascade_component_1_mass_kg"]
        + frame["auto_cascade_component_2_mass_kg"],
    )
    assert np.allclose(
        frame["auto_cascade_component_mass_sum_kg"],
        frame["auto_cascade_total_charge_kg"],
    )
    assert np.allclose(frame["auto_cascade_total_mass_closure_kg"], 0.0)
    assert np.allclose(
        frame["auto_cascade_component_mass_drift_fraction"],
        0.0,
    )
    assert frame["assumptions"].str.contains(
        "phase separation, local composition drift"
    ).all()


def test_evi_algebraic_mass_flow_split_closes(
    equivalent_runs: dict[RefrigerationCycleMode, EquivalentRun],
) -> None:
    run = equivalent_runs[
        RefrigerationCycleMode.ECONOMIZED_VAPOR_INJECTION
    ]
    frame = run.result.time_series
    valid = frame.dropna(
        subset=[
            "evi_evaporator_mass_flow_kg_s",
            "evi_injection_mass_flow_kg_s",
            "evi_high_stage_mass_flow_kg_s",
        ]
    )

    assert not valid.empty
    assert np.allclose(
        valid["evi_high_stage_mass_flow_kg_s"],
        valid["evi_evaporator_mass_flow_kg_s"]
        + valid["evi_injection_mass_flow_kg_s"],
    )
    assert np.allclose(valid["evi_mass_flow_closure_kg_s"], 0.0)
    assert np.allclose(
        valid["evi_injection_mass_flow_kg_s"],
        valid["evi_evaporator_mass_flow_kg_s"]
        * valid["evi_nominal_injection_fraction"],
    )
    assert isinstance(
        run.result.summary["evi_high_stage_mass_flow_kg_s"],
        (int, float, np.integer, np.floating),
    )


def test_r744_run_is_disclosed_as_subcritical_property_reference_only(
    equivalent_runs: dict[RefrigerationCycleMode, EquivalentRun],
) -> None:
    result = equivalent_runs[RefrigerationCycleMode.TRANSCRITICAL_CO2].result
    frame = result.time_series

    assert result.diagnostics.property_fluid == "R744"
    assert frame["r744_reference_subcritical"].eq(True).all()
    assert frame["r744_transcritical_pressure_solved"].eq(False).all()
    assert frame["r744_ejector_solved"].eq(False).all()
    assert "subcritical R744 preset" in frame["assumptions"].iloc[0]
    assert "not a transcritical gas-cooler" in frame["assumptions"].iloc[0]
    assert frame["high_pressure_pa"].isna().all()
    assert frame["reference_high_pressure_pa"].notna().any()


def test_parallel_equivalent_capacity_and_power_allocations_close(
    equivalent_runs: dict[RefrigerationCycleMode, EquivalentRun],
) -> None:
    result = equivalent_runs[
        RefrigerationCycleMode.PARALLEL_DUAL_CIRCUIT
    ].result
    frame = result.time_series

    assert frame["equivalent_aggregate_states_topology_resolved"].eq(False).all()
    assert frame["parallel_symmetric_nominal_split"].eq(True).all()
    assert np.allclose(
        frame["parallel_circuit_a_equivalent_allocation_fraction"],
        0.5,
    )
    assert np.allclose(
        frame["parallel_equivalent_total_capacity_w"],
        frame["parallel_circuit_a_equivalent_capacity_w"]
        + frame["parallel_circuit_b_equivalent_capacity_w"],
    )
    assert np.allclose(frame["parallel_equivalent_capacity_closure_w"], 0.0)
    assert np.allclose(
        frame["parallel_equivalent_total_compressor_power_w"],
        frame["parallel_circuit_a_equivalent_compressor_power_w"]
        + frame["parallel_circuit_b_equivalent_compressor_power_w"],
    )
    assert np.allclose(
        frame["parallel_equivalent_compressor_power_closure_w"],
        0.0,
    )
    assert result.summary["parallel_equivalent_capacity_closure_w"] == pytest.approx(
        0.0,
        abs=1.0e-9,
    )


def test_evi_equivalent_stage_power_and_nominal_injection_close(
    equivalent_runs: dict[RefrigerationCycleMode, EquivalentRun],
) -> None:
    result = equivalent_runs[
        RefrigerationCycleMode.ECONOMIZED_VAPOR_INJECTION
    ].result
    frame = result.time_series

    assert frame["evi_mass_flow_split_topology_resolved"].eq(False).all()
    assert np.allclose(
        frame["evi_equivalent_total_compressor_power_w"],
        frame["evi_equivalent_low_stage_compressor_power_w"]
        + frame["evi_equivalent_high_stage_compressor_power_w"],
    )
    assert np.allclose(frame["evi_equivalent_stage_power_closure_w"], 0.0)
    assert np.allclose(frame["evi_mass_flow_closure_kg_s"], 0.0)
    assert result.summary["evi_equivalent_stage_power_closure_w"] == pytest.approx(
        0.0,
        abs=1.0e-9,
    )


def test_cascade_exposes_only_identifiable_totals_and_energy_closure(
    equivalent_runs: dict[RefrigerationCycleMode, EquivalentRun],
) -> None:
    result = equivalent_runs[RefrigerationCycleMode.CASCADE].result
    frame = result.time_series

    assert frame["cascade_lt_ht_stage_power_resolved"].eq(False).all()
    assert frame["cascade_interface_heat_resolved"].eq(False).all()
    assert frame["cascade_lt_equivalent_compressor_power_w"].isna().all()
    assert frame["cascade_ht_equivalent_compressor_power_w"].isna().all()
    assert frame["cascade_equivalent_interface_heat_w"].isna().all()
    assert frame["cascade_ht_equivalent_evaporator_load_w"].isna().all()
    for column in (
        "cascade_equivalent_system_evaporator_heat_w",
        "cascade_equivalent_total_compressor_power_w",
        "cascade_equivalent_heat_sink_rejection_w",
        "cascade_equivalent_thermal_storage_power_w",
    ):
        assert np.isfinite(frame[column].astype(float)).all(), column
    assert np.allclose(
        frame["cascade_equivalent_energy_closure_w"],
        0.0,
        atol=1.0e-9,
    )
    assert np.allclose(
        frame["cascade_equivalent_unsteady_heat_balance_w"],
        -frame["cascade_equivalent_thermal_storage_power_w"],
        atol=1.0e-9,
    )


def test_auto_cascade_nominal_inventory_and_aggregate_energy_close(
    equivalent_runs: dict[RefrigerationCycleMode, EquivalentRun],
) -> None:
    result = equivalent_runs[RefrigerationCycleMode.AUTO_CASCADE].result
    frame = result.time_series

    assert frame["auto_cascade_local_composition_solved"].eq(False).all()
    assert frame["auto_cascade_internal_cascade_heat_solved"].eq(False).all()
    assert np.allclose(
        frame["auto_cascade_nominal_inventory_sum_kg"],
        frame["auto_cascade_component_1_nominal_inventory_kg"]
        + frame["auto_cascade_component_2_nominal_inventory_kg"],
    )
    assert np.allclose(
        frame["auto_cascade_nominal_inventory_closure_kg"],
        0.0,
        atol=1.0e-12,
    )
    assert np.allclose(
        frame["auto_cascade_equivalent_energy_closure_w"],
        0.0,
        atol=1.0e-9,
    )
    assert frame["high_pressure_pa"].isna().all()
    assert frame["reference_high_pressure_pa"].notna().all()


def test_r744_equivalent_gas_cooler_balance_keeps_high_side_reference_only(
    equivalent_runs: dict[RefrigerationCycleMode, EquivalentRun],
) -> None:
    result = equivalent_runs[RefrigerationCycleMode.TRANSCRITICAL_CO2].result
    frame = result.time_series

    assert frame["r744_high_side_pressure_reference_only"].eq(True).all()
    assert frame["r744_high_side_pressure_setpoint_applied"].eq(False).all()
    assert frame["r744_gas_cooler_state_topology_resolved"].eq(False).all()
    assert frame["high_pressure_pa"].isna().all()
    assert frame["reference_high_pressure_pa"].notna().all()
    assert np.isfinite(
        frame["r744_equivalent_gas_cooler_heat_rejection_w"]
    ).all()
    assert np.allclose(
        frame["r744_equivalent_energy_closure_w"],
        0.0,
        atol=1.0e-9,
    )
    assert result.summary[
        "r744_equivalent_energy_closure_w"
    ] == pytest.approx(0.0, abs=1.0e-9)


def test_r744_ejector_submode_is_explicitly_refused_without_running_solver() -> None:
    config = default_config()
    config.cycle.mode = RefrigerationCycleMode.TRANSCRITICAL_CO2
    config.cycle.transcritical_co2.ejector_enabled = True

    assert config.cycle.can_run_transient is False
    assert config.cycle.transient_support_level == "architecture_only"

    result = SimulationEngine().run(
        config,
        ScenarioSpec(id=ScenarioId.STARTUP_COOLDOWN, duration_s=0.05),
    )

    assert result.diagnostics.success is False
    assert result.diagnostics.method == "none"
    assert result.diagnostics.function_evaluations == 0
    assert result.diagnostics.cycle_mode == "transcritical_co2"
    assert result.diagnostics.support_level == "architecture_only"
    assert result.time_series.empty
    assert result.summary["completed"] is False
    assert result.summary["cycle_mode"] == "transcritical_co2"
    assert result.summary["cycle_transient_support_level"] == "architecture_only"
    assert len(result.events) == 1
    assert result.events[0].code == "solver_failure"
    assert result.events[0].severity == "error"
    assert "ejector operation is not runnable" in result.diagnostics.message
    assert "two-phase ejector" in result.diagnostics.message
