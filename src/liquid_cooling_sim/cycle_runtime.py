"""Runtime projection for cycle architectures without topology-level states.

The moving-boundary solver currently owns one low-side and one high-side
refrigerant inventory.  The architectures in :data:`SYSTEM_EQUIVALENT_MODES`
therefore run against a documented single- or two-stage *reference envelope*.
This module keeps that useful system-level thermal response while preventing
reference pressures, refrigerant states, and charge from being presented as
topology-resolved predictions for the selected architecture.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .config import RefrigerationCycleMode, SimulationConfig
from .presets import PresetId, load_preset


SYSTEM_EQUIVALENT_MODES: frozenset[RefrigerationCycleMode] = frozenset(
    {
        RefrigerationCycleMode.PARALLEL_DUAL_CIRCUIT,
        RefrigerationCycleMode.ECONOMIZED_VAPOR_INJECTION,
        RefrigerationCycleMode.CASCADE,
        RefrigerationCycleMode.AUTO_CASCADE,
        RefrigerationCycleMode.TRANSCRITICAL_CO2,
    }
)


@dataclass(frozen=True)
class CycleRuntimeProjection:
    """Immutable disclosure and reference configuration for one run."""

    requested_mode: RefrigerationCycleMode
    reference_config: SimulationConfig
    reference_solver_mode: RefrigerationCycleMode
    property_fluid: str
    reference_sink_temperature_k: float
    assumptions: tuple[str, ...]

    @property
    def assumptions_text(self) -> str:
        return "; ".join(self.assumptions)


_COMMON_ASSUMPTIONS = (
    "system-level energy-conserving equivalent projected onto an existing reference envelope",
    "not a topology-resolved refrigerant inventory, pressure, or cycle-point solution",
    "reference pressure, superheat, subcooling, refrigerant-flow, and point data are exposed only with a reference_ prefix",
)


def uses_system_equivalent_runtime(config: SimulationConfig) -> bool:
    """Return whether the selected architecture needs a reference projection."""

    return config.cycle.mode in SYSTEM_EQUIVALENT_MODES


def build_cycle_runtime_projection(
    config: SimulationConfig,
) -> CycleRuntimeProjection:
    """Build the internal reference solve without mutating user configuration."""

    mode = config.cycle.mode
    if mode not in SYSTEM_EQUIVALENT_MODES:
        raise ValueError(f"cycle mode {mode.value!r} does not use system-equivalent runtime")
    if (
        mode == RefrigerationCycleMode.TRANSCRITICAL_CO2
        and config.cycle.transcritical_co2.ejector_enabled
    ):
        raise ValueError(
            "R744 ejector operation is not runnable: a two-phase ejector, receiver "
            "inventory, entrainment relation, and high-side pressure controller are "
            "not represented by the system-equivalent reference solver"
        )

    reference = config.model_copy(deep=True)
    reference_mode = RefrigerationCycleMode.SINGLE_STAGE
    assumptions = list(_COMMON_ASSUMPTIONS)

    if mode == RefrigerationCycleMode.PARALLEL_DUAL_CIRCUIT:
        assumptions.extend(
            (
                "two configured circuit charges are held constant as aggregate accounting fields",
                "lead-lag rotation and independent circuit pressures, compressors, valves, and shared heat-exchanger coupling are not resolved",
            )
        )
    elif mode == RefrigerationCycleMode.ECONOMIZED_VAPOR_INJECTION:
        reference_mode = RefrigerationCycleMode.TWO_STAGE_COMPRESSION
        reference.cycle.two_stage.intermediate_pressure_ratio = (
            config.cycle.economized_vapor_injection.intermediate_pressure_ratio
        )
        assumptions.extend(
            (
                "the existing equivalent two-stage compressor supplies the reference thermal envelope",
                "injection flow is an algebraic nominal split; flash-tank inventory and injection-port enthalpy dynamics are not resolved",
            )
        )
    elif mode == RefrigerationCycleMode.CASCADE:
        assumptions.extend(
            (
                "LT and HT configured charges are held constant as separate aggregate accounting fields",
                "the reference fluid does not represent either independent LT/HT pressure loop or finite-capacity cascade heat exchanger dynamics",
            )
        )
    elif mode == RefrigerationCycleMode.AUTO_CASCADE:
        assumptions.extend(
            (
                "configured total and binary component masses are held constant for conservation closure",
                "phase separation, local composition drift, fractionation, and internal cascade branches are not resolved",
                "the optional fixed-composition candidate is comparison metadata only and does not replace the top-level equivalent reference fluid",
            )
        )
    elif mode == RefrigerationCycleMode.TRANSCRITICAL_CO2:
        r744_reference = load_preset(
            PresetId.R744_MEG40_SUBCRITICAL_PROPERTY_ONLY_V1
        )
        # The whole refrigerant boundary is a locked, known-solvable
        # subcritical property envelope.  User compressor/valve/HX/liquid/control
        # parameters remain in the system-level study.
        reference.refrigerant = r744_reference.refrigerant.model_copy(deep=True)
        # A subcritical CO2 condenser cannot honestly reject heat against an
        # arbitrary user ambient near/above the 304.13 K critical temperature.
        # Keep the user's ambient for the liquid-loop tank balance, but anchor
        # only the internal reference condenser to the calibrated preset sink.
        reference._runtime_condenser_sink_temperature_k = (
            r744_reference.effective_condenser_sink_temperature_k
        )
        assumptions.extend(
            (
                "R744 properties and refrigerant boundary values come from the "
                "packaged subcritical R744 preset",
                "the internal subcritical reference condenser uses the packaged "
                "283.15 K heat-sink anchor while the liquid-side tank retains the "
                "user ambient boundary",
                "this is not a transcritical gas-cooler or optimized high-side-pressure solution",
            )
        )

    reference.cycle.mode = reference_mode
    return CycleRuntimeProjection(
        requested_mode=mode,
        reference_config=reference,
        reference_solver_mode=reference_mode,
        property_fluid=reference.refrigerant.name,
        reference_sink_temperature_k=(
            reference.effective_condenser_sink_temperature_k
        ),
        assumptions=tuple(assumptions),
    )


_CYCLE_POINT_PREFIXES = (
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

_REFERENCE_ONLY_FIELDS = frozenset(
    {
        "low_pressure_pa",
        "high_pressure_pa",
        "intermediate_pressure_pa",
        "superheat_k",
        "subcool_k",
        "calculated_superheat_k",
        "calculated_subcool_k",
        "model_evaporator_superheat_k",
        "model_condenser_subcool_k",
        "evaporator_two_phase_fraction",
        "condenser_superheat_fraction",
        "condenser_two_phase_fraction",
        "compressor_refrigerant_mass_flow_kg_s",
        "eev_refrigerant_mass_flow_kg_s",
        "hot_gas_bypass_mass_flow_kg_s",
        "pressure_equalization_mass_flow_kg_s",
        "refrigerant_inventory_mass_rate_kg_s",
        "low_stage_refrigerant_mass_flow_kg_s",
        "high_stage_refrigerant_mass_flow_kg_s",
        "evaporating_saturation_temperature_k",
        "condensing_saturation_temperature_k",
        "eev_outlet_vapor_quality",
        "evaporator_inlet_vapor_quality",
        "refrigerant_mass_kg",
        "mass_drift_fraction",
        "mass_balance_residual_kg_s",
        "refrigerant_energy_j",
        "target_refrigerant_energy_j",
        "pre_projection_mass_error_fraction",
        "pre_projection_energy_error_fraction",
        "projection_correction_norm",
        "low_stage_compressor_power_w",
        "high_stage_compressor_power_w",
        "intercooler_heat_rejection_w",
    }
)


def _is_reference_only_field(column: str) -> bool:
    return column in _REFERENCE_ONLY_FIELDS or column.startswith(
        _CYCLE_POINT_PREFIXES
    )


def _add_common_metadata(
    target: pd.DataFrame | dict[str, Any],
    projection: CycleRuntimeProjection,
) -> None:
    target["cycle_mode"] = projection.requested_mode.value
    target["cycle_transient_support_level"] = "system_equivalent"
    target["support_level"] = "system_equivalent"
    target["reference_solver_mode"] = projection.reference_solver_mode.value
    target["property_fluid"] = projection.property_fluid
    target["assumptions"] = projection.assumptions_text
    target["equivalent_aggregate_states_topology_resolved"] = False
    target["equivalent_aggregate_state_basis"] = (
        "algebraic allocation of the reference-envelope system energy flow"
    )


def _reference_signal(
    reference_frame: pd.DataFrame | None,
    column: str,
    *,
    frame_values: bool,
) -> Any:
    """Return one reference signal as a series or final scalar.

    Aggregate fields deliberately read the unmasked internal reference frame.
    They never restore a pressure, cycle point, superheat, or subcooling value
    to the public selected-architecture namespace.
    """

    if (
        reference_frame is None
        or reference_frame.empty
        or column not in reference_frame.columns
    ):
        return float("nan")
    values = reference_frame[column].astype(float)
    return values if frame_values else float(values.iloc[-1])


def _add_equivalent_heat_sink_balance(
    target: pd.DataFrame | dict[str, Any],
    reference_frame: pd.DataFrame | None,
    *,
    prefix: str,
    frame_values: bool,
) -> None:
    """Add a storage-corrected reference-envelope heat-sink balance.

    The identity follows the existing dynamic state accounting:

    ``Q_evap + W_ref - dU_ref/dt - dU_sink_wall/dt - Q_sink_air = 0``.

    It is an aggregate energy balance, not a topology-specific gas-cooler or
    internal-cascade state reconstruction.
    """

    evaporator = _reference_signal(
        reference_frame,
        "evaporator_heat_w",
        frame_values=frame_values,
    )
    refrigerant_work = _reference_signal(
        reference_frame,
        "compressor_refrigerant_power_w",
        frame_values=frame_values,
    )
    refrigerant_storage = _reference_signal(
        reference_frame,
        "refrigerant_storage_power_w",
        frame_values=frame_values,
    )
    sink_wall_storage = _reference_signal(
        reference_frame,
        "condenser_wall_storage_power_w",
        frame_values=frame_values,
    )
    sink_rejection = _reference_signal(
        reference_frame,
        "condenser_air_heat_w",
        frame_values=frame_values,
    )
    storage = refrigerant_storage + sink_wall_storage
    target[f"{prefix}_equivalent_evaporator_capacity_w"] = evaporator
    target[f"{prefix}_equivalent_refrigerant_compression_power_w"] = (
        refrigerant_work
    )
    target[f"{prefix}_equivalent_thermal_storage_power_w"] = storage
    target[f"{prefix}_equivalent_heat_sink_rejection_w"] = sink_rejection
    target[f"{prefix}_equivalent_energy_closure_w"] = (
        evaporator + refrigerant_work - storage - sink_rejection
    )


def _add_mode_specific_fields(
    target: pd.DataFrame | dict[str, Any],
    projection: CycleRuntimeProjection,
    config: SimulationConfig,
    reference_frame: pd.DataFrame | None,
    *,
    frame_values: bool = False,
) -> None:
    mode = projection.requested_mode
    if mode == RefrigerationCycleMode.PARALLEL_DUAL_CIRCUIT:
        parallel = config.cycle.parallel_dual_circuit
        charge = float(parallel.per_circuit_charge_kg)
        target["parallel_circuit_a_charge_kg"] = charge
        target["parallel_circuit_b_charge_kg"] = charge
        target["parallel_total_charge_kg"] = 2.0 * charge
        target["parallel_charge_closure_kg"] = 0.0
        # Schema v1 defines two identical circuits with one shared per-circuit
        # charge.  A 50/50 *nominal* split is therefore the only identifiable
        # algebraic allocation.  It is not a lead/lag or staging prediction.
        fraction_a = 0.5
        fraction_b = 0.5
        total_capacity = _reference_signal(
            reference_frame,
            "evaporator_heat_w",
            frame_values=frame_values,
        )
        total_power = _reference_signal(
            reference_frame,
            "compressor_power_w",
            frame_values=frame_values,
        )
        capacity_a = total_capacity * fraction_a
        capacity_b = total_capacity - capacity_a
        power_a = total_power * fraction_a
        power_b = total_power - power_a
        target["parallel_equivalent_allocation_basis"] = (
            "symmetric nominal 50/50 split; independent staging not solved"
        )
        target["parallel_symmetric_nominal_split"] = True
        target["parallel_circuit_a_equivalent_allocation_fraction"] = fraction_a
        target["parallel_circuit_b_equivalent_allocation_fraction"] = fraction_b
        target["parallel_equivalent_total_capacity_w"] = total_capacity
        target["parallel_circuit_a_equivalent_capacity_w"] = capacity_a
        target["parallel_circuit_b_equivalent_capacity_w"] = capacity_b
        target["parallel_equivalent_capacity_closure_w"] = (
            total_capacity - capacity_a - capacity_b
        )
        target["parallel_equivalent_total_compressor_power_w"] = total_power
        target["parallel_circuit_a_equivalent_compressor_power_w"] = power_a
        target["parallel_circuit_b_equivalent_compressor_power_w"] = power_b
        target["parallel_equivalent_compressor_power_closure_w"] = (
            total_power - power_a - power_b
        )
    elif mode == RefrigerationCycleMode.CASCADE:
        cascade = config.cycle.cascade
        low = float(cascade.low_stage_charge_kg)
        high = float(cascade.high_stage_charge_kg)
        target["cascade_low_stage_charge_kg"] = low
        target["cascade_high_stage_charge_kg"] = high
        target["cascade_total_charge_kg"] = low + high
        target["cascade_charge_closure_kg"] = 0.0
        total_power = _reference_signal(
            reference_frame,
            "compressor_power_w",
            frame_values=frame_values,
        )
        evaporator_heat = _reference_signal(
            reference_frame,
            "evaporator_heat_w",
            frame_values=frame_values,
        )
        target["cascade_equivalent_partition_basis"] = (
            "system totals only; LT/HT split is not identifiable from the reference envelope"
        )
        target["cascade_equivalent_total_compressor_power_w"] = total_power
        target["cascade_equivalent_system_evaporator_heat_w"] = evaporator_heat
        target["cascade_lt_ht_stage_power_resolved"] = False
        target["cascade_interface_heat_resolved"] = False
        target["cascade_lt_equivalent_compressor_power_w"] = float("nan")
        target["cascade_ht_equivalent_compressor_power_w"] = float("nan")
        target["cascade_equivalent_interface_heat_w"] = float("nan")
        target["cascade_ht_equivalent_evaporator_load_w"] = float("nan")
        _add_equivalent_heat_sink_balance(
            target,
            reference_frame,
            prefix="cascade",
            frame_values=frame_values,
        )
        # This raw first-law residual includes the two represented storage
        # rates.  The storage-corrected closure above must be approximately 0.
        target["cascade_equivalent_unsteady_heat_balance_w"] = (
            target["cascade_equivalent_heat_sink_rejection_w"]
            - target["cascade_equivalent_evaporator_capacity_w"]
            - target["cascade_equivalent_refrigerant_compression_power_w"]
        )
    elif mode == RefrigerationCycleMode.AUTO_CASCADE:
        auto = config.cycle.auto_cascade
        total = float(auto.total_charge_kg)
        component_masses = tuple(
            total * float(fraction)
            for fraction in auto.mixture.overall_mass_fractions
        )
        target["auto_cascade_total_charge_kg"] = total
        for index, (name, fraction, mass) in enumerate(
            zip(
                auto.mixture.components,
                auto.mixture.overall_mass_fractions,
                component_masses,
                strict=True,
            ),
            start=1,
        ):
            target[f"auto_cascade_component_{index}_name"] = name
            target[f"auto_cascade_component_{index}_mass_fraction"] = float(
                fraction
            )
            target[f"auto_cascade_component_{index}_mass_kg"] = mass
            target[
                f"auto_cascade_component_{index}_nominal_inventory_kg"
            ] = mass
        mass_sum = float(sum(component_masses))
        target["auto_cascade_component_mass_sum_kg"] = mass_sum
        target["auto_cascade_total_mass_closure_kg"] = mass_sum - total
        target["auto_cascade_component_mass_drift_fraction"] = 0.0
        target["auto_cascade_nominal_inventory_sum_kg"] = mass_sum
        target["auto_cascade_nominal_inventory_closure_kg"] = mass_sum - total
        target["auto_cascade_local_composition_solved"] = False
        target["auto_cascade_internal_cascade_heat_solved"] = False
        target["auto_cascade_equivalent_compressor_power_w"] = _reference_signal(
            reference_frame,
            "compressor_power_w",
            frame_values=frame_values,
        )
        _add_equivalent_heat_sink_balance(
            target,
            reference_frame,
            prefix="auto_cascade",
            frame_values=frame_values,
        )
    elif mode == RefrigerationCycleMode.ECONOMIZED_VAPOR_INJECTION:
        fraction = float(
            config.cycle.economized_vapor_injection.nominal_injection_fraction
        )
        evaporator_flow = _reference_signal(
            reference_frame,
            "compressor_refrigerant_mass_flow_kg_s",
            frame_values=frame_values,
        )
        injection_flow = evaporator_flow * fraction
        high_flow = evaporator_flow + injection_flow
        target["evi_evaporator_mass_flow_kg_s"] = evaporator_flow
        target["evi_injection_mass_flow_kg_s"] = injection_flow
        target["evi_high_stage_mass_flow_kg_s"] = high_flow
        target["evi_mass_flow_closure_kg_s"] = (
            high_flow - evaporator_flow - injection_flow
        )
        target["evi_nominal_injection_fraction"] = fraction
        target["evi_mass_flow_split_topology_resolved"] = False
        low_power = _reference_signal(
            reference_frame,
            "low_stage_compressor_power_w",
            frame_values=frame_values,
        )
        high_power = _reference_signal(
            reference_frame,
            "high_stage_compressor_power_w",
            frame_values=frame_values,
        )
        total_power = _reference_signal(
            reference_frame,
            "compressor_power_w",
            frame_values=frame_values,
        )
        target["evi_equivalent_low_stage_compressor_power_w"] = low_power
        target["evi_equivalent_high_stage_compressor_power_w"] = high_power
        target["evi_equivalent_total_compressor_power_w"] = total_power
        target["evi_equivalent_stage_power_closure_w"] = (
            total_power - low_power - high_power
        )
        target["evi_equivalent_intercooler_heat_rejection_w"] = (
            _reference_signal(
                reference_frame,
                "intercooler_heat_rejection_w",
                frame_values=frame_values,
            )
        )
        target["evi_equivalent_evaporator_capacity_w"] = _reference_signal(
            reference_frame,
            "evaporator_heat_w",
            frame_values=frame_values,
        )
    elif mode == RefrigerationCycleMode.TRANSCRITICAL_CO2:
        target["r744_reference_subcritical"] = True
        target["r744_reference_heat_sink_temperature_k"] = float(
            projection.reference_sink_temperature_k
        )
        target["r744_user_ambient_temperature_k"] = float(
            config.ambient_temperature_k
        )
        target["r744_reference_sink_separate_from_user_ambient"] = bool(
            abs(
                projection.reference_sink_temperature_k
                - config.ambient_temperature_k
            )
            > 1.0e-9
        )
        target["r744_transcritical_pressure_solved"] = False
        target["r744_ejector_solved"] = False
        target["r744_high_side_pressure_reference_only"] = True
        target["r744_configured_high_side_pressure_setpoint_pa"] = float(
            config.cycle.transcritical_co2.high_side_pressure_setpoint_pa
        )
        target["r744_high_side_pressure_setpoint_applied"] = False
        target["r744_gas_cooler_state_topology_resolved"] = False
        target["r744_equivalent_heat_rejection_basis"] = (
            "subcritical reference-condenser air side; not a solved transcritical gas cooler"
        )
        target["r744_equivalent_compressor_power_w"] = _reference_signal(
            reference_frame,
            "compressor_power_w",
            frame_values=frame_values,
        )
        _add_equivalent_heat_sink_balance(
            target,
            reference_frame,
            prefix="r744_gas_cooler",
            frame_values=frame_values,
        )
        target["r744_equivalent_gas_cooler_heat_rejection_w"] = target[
            "r744_gas_cooler_equivalent_heat_sink_rejection_w"
        ]
        target["r744_equivalent_energy_closure_w"] = target[
            "r744_gas_cooler_equivalent_energy_closure_w"
        ]


def transform_reference_time_series(
    frame: pd.DataFrame,
    projection: CycleRuntimeProjection,
    config: SimulationConfig,
) -> pd.DataFrame:
    """Relabel reference states and retain only system-level public outputs."""

    transformed = frame.copy()
    reference_columns: dict[str, pd.Series] = {}
    if not transformed.empty:
        for column in tuple(transformed.columns):
            if not _is_reference_only_field(str(column)):
                continue
            reference_columns[f"reference_{column}"] = transformed[column].copy()
        transformed.loc[:, list(column.removeprefix("reference_") for column in reference_columns)] = np.nan

    metadata: dict[str, Any] = {}
    _add_common_metadata(metadata, projection)
    _add_mode_specific_fields(
        metadata,
        projection,
        config,
        frame,
        frame_values=True,
    )
    metadata_collisions = [
        column for column in metadata if column in transformed.columns
    ]
    if metadata_collisions:
        transformed = transformed.drop(columns=metadata_collisions)
    metadata_frame = pd.DataFrame(metadata, index=transformed.index)
    reference_frame = pd.DataFrame(reference_columns, index=transformed.index)
    return pd.concat(
        (transformed, reference_frame, metadata_frame),
        axis=1,
    ).copy()


def transform_reference_summary(
    summary: dict[str, Any],
    projection: CycleRuntimeProjection,
    config: SimulationConfig,
    reference_frame: pd.DataFrame,
) -> dict[str, Any]:
    """Restore the selected mode and disclose reference-only KPI values."""

    transformed = dict(summary)
    _add_common_metadata(transformed, projection)
    if "maximum_high_pressure_pa" in transformed:
        transformed["reference_maximum_high_pressure_pa"] = transformed[
            "maximum_high_pressure_pa"
        ]
        transformed["maximum_high_pressure_pa"] = float("nan")
    for key in (
        "scenario_input_refrigerant_charge_kg",
        "scenario_effective_refrigerant_charge_kg",
        "scenario_charge_override_applied",
    ):
        if key in transformed:
            transformed[f"reference_{key}"] = transformed[key]
    if "scenario_input_refrigerant_charge_kg" in transformed:
        transformed["scenario_input_refrigerant_charge_kg"] = float("nan")
    if "scenario_effective_refrigerant_charge_kg" in transformed:
        transformed["scenario_effective_refrigerant_charge_kg"] = float("nan")
    if "scenario_charge_override_applied" in transformed:
        transformed["scenario_charge_override_applied"] = None
    _add_mode_specific_fields(
        transformed,
        projection,
        config,
        reference_frame,
    )
    return transformed


def equivalent_model_boundary_message(
    projection: CycleRuntimeProjection,
) -> str:
    """Return the mandatory user-facing model-boundary event text."""

    return (
        f"{projection.requested_mode.value} uses a system-equivalent "
        f"{projection.reference_solver_mode.value} reference solve with "
        f"property fluid {projection.property_fluid}; it is not a "
        "topology-resolved advanced-cycle pressure or cycle-point prediction. "
        f"Assumptions: {projection.assumptions_text}."
    )
