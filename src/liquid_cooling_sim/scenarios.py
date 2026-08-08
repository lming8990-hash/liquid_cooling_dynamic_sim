"""Six scenario definitions, batch execution, and common KPI calculations."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import nan
from typing import Callable

import numpy as np
import pandas as pd

from .config import ScenarioId, SimulationConfig
from .engine import (
    PRE_PROJECTION_ENERGY_LIMIT_FRACTION,
    PRE_PROJECTION_MASS_LIMIT_FRACTION,
    PROJECTION_CORRECTION_NORM_LIMIT,
    ScenarioSpec,
    SimulationEngine,
    SimulationResult,
    build_effective_config,
    event_window_recovery_time_s,
    event_window_samples,
    saved_sample_stable_time_s,
)


@dataclass(frozen=True)
class ScenarioBatchResult:
    scenario_id: ScenarioId
    runs: dict[str, SimulationResult]
    comparison: pd.DataFrame
    specs: dict[str, ScenarioSpec] = field(default_factory=dict)


COMPLETED_RUN_KPI_KEYS = (
    "first_band_time_s",
    "stable_time_s",
    "peak_absolute_error_k",
    "iae_k_s",
    "minimum_freeze_margin_k",
    "maximum_high_pressure_pa",
    "valve_travel",
    "recovery_time_s",
)


# Load-step acceptance is intentionally stricter than a generic completed-run
# check.  The response KPIs are only meaningful when the disturbance is applied
# to a settled, operating refrigeration loop and the raw (pre-projection)
# conservation errors are already small.
LOAD_STEP_BASELINE_WINDOW_S = 30.0
LOAD_STEP_CONTROL_BAND_K = 0.2
LOAD_STEP_BASELINE_MIN_BAND_FRACTION = 0.95
LOAD_STEP_BASELINE_MAX_SLOPE_K_S = 1.0e-3
LOAD_STEP_BASELINE_MAX_SPAN_K = 0.10
LOAD_STEP_BASELINE_MIN_COMPRESSOR_ON_FRACTION = 0.95
LOAD_STEP_MIN_REFRIGERANT_FLOW_KG_S = 1.0e-4
LOAD_STEP_RESPONSE_WINDOW_S = 60.0
LOAD_STEP_MIN_PID_RISE = 0.05
LOAD_STEP_MIN_CAPACITY_RISE_W = 100.0
LOAD_STEP_MIN_CAPACITY_RISE_FRACTION = 0.05
LOAD_STEP_MIN_MASS_FLOW_RISE_KG_S = 5.0e-4
LOAD_STEP_MIN_MASS_FLOW_RISE_FRACTION = 0.05
LOAD_STEP_RECOVERY_DWELL_S = 60.0
LOAD_STEP_IDENTIFIABLE_IN_BAND_PEAK_K = 0.01
LOAD_STEP_STEADY_WINDOW_S = 60.0
LOAD_STEP_STEADY_MIN_POST_EVENT_S = 30.0
LOAD_STEP_STEADY_MIN_SAMPLES = 6
LOAD_STEP_STEADY_MAX_TEMPERATURE_SLOPE_K_S = 3.3e-4
LOAD_STEP_STEADY_MAX_TEMPERATURE_SPAN_K = 0.05
LOAD_STEP_STEADY_CAPACITY_RATIO_MIN = 0.95
LOAD_STEP_STEADY_CAPACITY_RATIO_MAX = 1.05
LOAD_STEP_STEADY_MAX_STORAGE_FRACTION = 0.05
LOAD_STEP_STEADY_MAX_STORAGE_SUM_FRACTION = 0.10
LOAD_STEP_STEADY_MAX_CONTROL_SLOPE_PER_S = 5.0e-4
LOAD_STEP_STEADY_MAX_CONTROL_SPAN = 0.05
LOAD_STEP_STEADY_MAX_RELATIVE_PRESSURE_SLOPE_PER_S = 1.0e-4
LOAD_STEP_STEADY_MAX_MASS_IMBALANCE_MEDIAN = 0.02
LOAD_STEP_STEADY_MAX_MASS_IMBALANCE_P95 = 0.05
LOAD_STEP_STEADY_MIN_VALID_CYCLE_FRACTION = 0.95

MASS_DRIFT_LIMIT_FRACTION = 1.0e-4
ENERGY_RESIDUAL_LIMIT_FRACTION = 2.0e-3
CHARGE_ERROR_LIMIT_FRACTION = 2.0e-4


# These are deliberately scenario-local low-temperature demonstrations, not
# whole-machine calibrations.  The fixed-dimension v1 refrigerant inventory
# model has no receiver and cannot, in general, continue one configured charge
# from the nominal-temperature branch down to the freeze-risk branch.
_LOW_FLOW_LOW_TEMPERATURE_PRESETS: dict[str, tuple[str, float, float]] = {
    # refrigerant: (stable preset id, charge kg, setpoint K)
    "R134A": ("low_flow_r134a_low_temperature_v1", 0.8, 251.15),
    "R410A": ("low_flow_r410a_low_temperature_v1", 0.8, 251.65),
}


def _canonical_refrigerant_name(name: str) -> str:
    normalized = name.strip().upper()
    if normalized.startswith("HEOS::"):
        normalized = normalized.removeprefix("HEOS::")
    return normalized


@dataclass(frozen=True, slots=True)
class LoadStepTrialAssessment:
    """Eligibility, dynamic response and recovery are separate conclusions."""

    trial_valid: bool
    invalid_reasons: tuple[str, ...]
    baseline_passed: bool
    baseline_duration_s: float
    baseline_band_fraction: float
    baseline_temperature_slope_k_s: float
    baseline_temperature_span_k: float
    baseline_compressor_on_fraction: float
    event_compressor_online_passed: bool
    event_compressor_running: bool
    event_compressor_requested: bool
    event_compressor_request_blocked: bool
    event_compressor_mass_flow_kg_s: float
    numerical_quality_passed: bool
    model_limits_clear: bool
    protection_clear: bool
    response_passed: bool | None
    pid_output_rise: float
    evaporator_capacity_rise_w: float
    evaporator_capacity_rise_fraction: float
    compressor_mass_flow_rise_kg_s: float
    compressor_mass_flow_rise_fraction: float
    excursion_detected: bool | None
    peak_detected: bool | None
    recovery_status: str
    recovery_time_s: float
    iae_eligible: bool
    eev_conclusion_eligible: bool
    new_steady_state_passed: bool | None
    new_steady_state_status: str
    terminal_window_duration_s: float
    terminal_tank_temperature_slope_k_s: float
    terminal_load_temperature_slope_k_s: float
    terminal_tank_temperature_span_k: float
    terminal_load_temperature_span_k: float
    terminal_evaporator_capacity_ratio: float
    terminal_load_storage_fraction: float
    terminal_cold_side_storage_fraction: float
    terminal_storage_sum_fraction: float
    terminal_pid_slope_per_s: float
    terminal_compressor_speed_slope_per_s: float
    terminal_eev_slope_per_s: float
    terminal_refrigerant_mass_imbalance_median_fraction: float
    terminal_refrigerant_mass_imbalance_p95_fraction: float

    def summary_fields(self) -> dict[str, float | str | bool | None]:
        return {
            "load_step_trial_valid": self.trial_valid,
            "load_step_invalid_reasons": "；".join(self.invalid_reasons),
            "load_step_baseline_passed": self.baseline_passed,
            "load_step_baseline_duration_s": self.baseline_duration_s,
            "load_step_baseline_band_fraction": self.baseline_band_fraction,
            "load_step_baseline_temperature_slope_k_s": (
                self.baseline_temperature_slope_k_s
            ),
            "load_step_baseline_temperature_span_k": (
                self.baseline_temperature_span_k
            ),
            "load_step_baseline_compressor_on_fraction": (
                self.baseline_compressor_on_fraction
            ),
            "load_step_event_compressor_online_passed": (
                self.event_compressor_online_passed
            ),
            "load_step_event_compressor_running": self.event_compressor_running,
            "load_step_event_compressor_requested": self.event_compressor_requested,
            "load_step_event_compressor_request_blocked": (
                self.event_compressor_request_blocked
            ),
            "load_step_event_compressor_mass_flow_kg_s": (
                self.event_compressor_mass_flow_kg_s
            ),
            "load_step_numerical_quality_passed": self.numerical_quality_passed,
            "load_step_model_limits_clear": self.model_limits_clear,
            "load_step_protection_clear": self.protection_clear,
            "load_step_response_passed": self.response_passed,
            "load_step_pid_output_rise": self.pid_output_rise,
            "load_step_evaporator_capacity_rise_w": self.evaporator_capacity_rise_w,
            "load_step_evaporator_capacity_rise_fraction": (
                self.evaporator_capacity_rise_fraction
            ),
            "load_step_compressor_mass_flow_rise_kg_s": (
                self.compressor_mass_flow_rise_kg_s
            ),
            "load_step_compressor_mass_flow_rise_fraction": (
                self.compressor_mass_flow_rise_fraction
            ),
            "load_step_excursion_detected": self.excursion_detected,
            "load_step_peak_detected": self.peak_detected,
            "load_step_recovery_status": self.recovery_status,
            "load_step_recovery_time_s": self.recovery_time_s,
            "load_step_iae_eligible": self.iae_eligible,
            "load_step_eev_conclusion_eligible": self.eev_conclusion_eligible,
            "load_step_new_steady_state_passed": self.new_steady_state_passed,
            "load_step_new_steady_state_status": self.new_steady_state_status,
            "load_step_terminal_window_duration_s": self.terminal_window_duration_s,
            "load_step_terminal_tank_temperature_slope_k_s": (
                self.terminal_tank_temperature_slope_k_s
            ),
            "load_step_terminal_load_temperature_slope_k_s": (
                self.terminal_load_temperature_slope_k_s
            ),
            "load_step_terminal_tank_temperature_span_k": (
                self.terminal_tank_temperature_span_k
            ),
            "load_step_terminal_load_temperature_span_k": (
                self.terminal_load_temperature_span_k
            ),
            "load_step_terminal_evaporator_capacity_ratio": (
                self.terminal_evaporator_capacity_ratio
            ),
            "load_step_terminal_load_storage_fraction": (
                self.terminal_load_storage_fraction
            ),
            "load_step_terminal_cold_side_storage_fraction": (
                self.terminal_cold_side_storage_fraction
            ),
            "load_step_terminal_storage_sum_fraction": (
                self.terminal_storage_sum_fraction
            ),
            "load_step_terminal_pid_slope_per_s": self.terminal_pid_slope_per_s,
            "load_step_terminal_compressor_speed_slope_per_s": (
                self.terminal_compressor_speed_slope_per_s
            ),
            "load_step_terminal_eev_slope_per_s": self.terminal_eev_slope_per_s,
            "load_step_terminal_refrigerant_mass_imbalance_median_fraction": (
                self.terminal_refrigerant_mass_imbalance_median_fraction
            ),
            "load_step_terminal_refrigerant_mass_imbalance_p95_fraction": (
                self.terminal_refrigerant_mass_imbalance_p95_fraction
            ),
        }


def result_is_incomplete(result: SimulationResult) -> bool:
    """Treat explicit failed/incomplete results as partial diagnostics."""

    return (
        not result.diagnostics.success
        or result.summary.get("completed") is not True
    )


def resolved_result_event_time_s(
    result: SimulationResult,
    spec: ScenarioSpec,
) -> float | None:
    """Use engine-resolved event metadata, retaining explicit ``None`` honestly."""

    if "resolved_event_time_s" in result.summary:
        value = result.summary["resolved_event_time_s"]
        return None if value is None else float(value)
    return spec.event_time_s


def build_scenario_specs(config: SimulationConfig, scenario_id: ScenarioId) -> list[ScenarioSpec]:
    duration = config.solver.duration_s
    event_time = duration * 0.5
    if scenario_id == ScenarioId.STARTUP_COOLDOWN:
        return [ScenarioSpec(id=scenario_id, duration_s=duration, label="启动降温")]
    if scenario_id == ScenarioId.LOAD_STEP:
        return [
            ScenarioSpec(
                id=scenario_id,
                duration_s=duration,
                event_time_s=min(event_time, 90.0),
                load_start_fraction=0.5,
                load_end_fraction=1.0,
                label="50%→100%负载",
            )
        ]
    if scenario_id == ScenarioId.TANK_SWEEP:
        volume_name = "水箱" if config.tank.in_loop else "直通回路等效容积"
        return [
            ScenarioSpec(
                id=scenario_id,
                duration_s=duration,
                event_time_s=event_time,
                tank_volume_multiplier=multiplier,
                label=f"{multiplier:g}×{volume_name}",
            )
            for multiplier in (0.5, 1.0, 2.0, 4.0)
        ]
    if scenario_id == ScenarioId.COMPRESSOR_LOCKOUT:
        return [
            ScenarioSpec(
                id=scenario_id,
                duration_s=duration,
                minimum_time_multiplier=multiplier,
                load_start_fraction=1.20,
                load_end_fraction=0.05,
                label=f"{multiplier:g}×最小开停时间",
            )
            for multiplier in (0.5, 1.0, 2.0)
        ]
    if scenario_id == ScenarioId.PID_COMPARE:
        return [
            ScenarioSpec(
                id=scenario_id,
                duration_s=duration,
                event_time_s=event_time,
                kp_multiplier=0.6,
                ki_multiplier=0.5,
                kd_multiplier=0.5,
                label="保守",
            ),
            ScenarioSpec(
                id=scenario_id,
                duration_s=duration,
                event_time_s=event_time,
                label="基准",
            ),
            ScenarioSpec(
                id=scenario_id,
                duration_s=duration,
                event_time_s=event_time,
                kp_multiplier=1.5,
                ki_multiplier=2.0,
                kd_multiplier=0.7,
                label="激进",
            ),
        ]
    if scenario_id == ScenarioId.LOW_FLOW_FREEZE:
        refrigerant_key = _canonical_refrigerant_name(config.refrigerant.name)
        # An independent R134a/R410A low-temperature preset represents a
        # single reference circuit.  Applying it to a cascade, parallel,
        # auto-cascade, EVI or transcritical architecture would silently replace
        # the requested topology and its configured inventories.  Keep those
        # modes on their own system-equivalent configuration instead.
        if config.cycle.transient_support_level == "system_equivalent":
            low_temperature_preset = None
        else:
            low_temperature_preset = _LOW_FLOW_LOW_TEMPERATURE_PRESETS.get(
                refrigerant_key
            )
        if low_temperature_preset is None:
            preset_id = None
            charge_override_kg = None
            setpoint_k = config.tank.setpoint_k
            scope_label = "当前配置（未套用独立低温预设）"
        else:
            preset_id, charge_override_kg, setpoint_k = low_temperature_preset
            scope_label = (
                f"{refrigerant_key} 独立低温分析预设（非当前整机同充注量延拓）"
            )
        return [
            ScenarioSpec(
                id=scenario_id,
                duration_s=duration,
                event_time_s=duration / 3.0,
                low_flow_ratio=0.40,
                protection_enabled=True,
                setpoint_k=setpoint_k,
                refrigerant_charge_override_kg=charge_override_kg,
                independent_low_temperature_preset_id=preset_id,
                load_start_fraction=0.25,
                label=f"保护启用｜{scope_label}",
            ),
            ScenarioSpec(
                id=scenario_id,
                duration_s=duration,
                event_time_s=duration / 3.0,
                low_flow_ratio=0.40,
                protection_enabled=False,
                setpoint_k=setpoint_k,
                refrigerant_charge_override_kg=charge_override_kg,
                independent_low_temperature_preset_id=preset_id,
                load_start_fraction=0.25,
                label=f"保护禁用（仅仿真分析）｜{scope_label}",
            ),
        ]
    raise ValueError(f"unsupported scenario id: {scenario_id}")


def _time_weighted_fraction(times: np.ndarray, mask: np.ndarray) -> float:
    return _time_weighted_average(times, mask.astype(float))


def _time_weighted_average(times: np.ndarray, values: np.ndarray) -> float:
    if times.size < 2 or float(times[-1] - times[0]) <= 0.0:
        return nan
    return float(
        np.trapezoid(values.astype(float), times) / float(times[-1] - times[0])
    )


def _relative_rise(rise: float, reference: float) -> float:
    if not np.isfinite(rise) or not np.isfinite(reference):
        return nan
    return float(rise / max(abs(reference), 1.0e-12))


def _load_step_recovery(
    frame: pd.DataFrame,
    setpoint_k: float,
    event_time_s: float,
    *,
    band_k: float = LOAD_STEP_CONTROL_BAND_K,
    dwell_s: float = LOAD_STEP_RECOVERY_DWELL_S,
) -> tuple[bool, bool, str, float]:
    """Require an actual band excursion, a subsequent peak and a dwell return."""

    ordered = frame.sort_values("time_s")
    response_direction = 1.0
    if "load_power_w" in ordered:
        before_load = ordered.loc[
            ordered["time_s"] < event_time_s, "load_power_w"
        ].dropna()
        after_load = ordered.loc[
            ordered["time_s"] >= event_time_s, "load_power_w"
        ].dropna()
        if not before_load.empty and not after_load.empty:
            load_delta_w = float(after_load.iloc[0] - before_load.iloc[-1])
            if abs(load_delta_w) > 1.0e-9:
                response_direction = float(np.sign(load_delta_w))

    post = (
        ordered.loc[ordered["time_s"] >= event_time_s]
        .drop_duplicates(subset="time_s", keep="last")
    )
    if post.empty:
        return False, False, "post_event_data_missing", nan
    raw_times = post["time_s"].to_numpy(dtype=float)
    raw_errors = (
        post["tank_temperature_k"].to_numpy(dtype=float) - float(setpoint_k)
    )
    finite_time = np.isfinite(raw_times)
    raw_times = raw_times[finite_time]
    raw_errors = raw_errors[finite_time]
    finite_error = np.isfinite(raw_errors)
    data_incomplete = bool(not np.all(finite_error))
    times = raw_times[finite_error]
    errors = raw_errors[finite_error]
    absolute_error = np.abs(errors)
    if times.size < 2:
        return False, False, "post_event_data_insufficient", nan

    directed_response = response_direction * (errors - errors[0])

    excursion_indices = np.flatnonzero(absolute_error > band_k + 1.0e-9)
    if not excursion_indices.size:
        in_band_peak_index = int(np.argmax(directed_response))
        in_band_peak_delta = float(directed_response[in_band_peak_index])
        later_delta = directed_response[in_band_peak_index + 1 :]
        in_band_peak_detected = bool(
            in_band_peak_delta >= LOAD_STEP_IDENTIFIABLE_IN_BAND_PEAK_K
            and later_delta.size
            and np.any(
                later_delta
                < in_band_peak_delta
                - max(1.0e-6, 0.01 * in_band_peak_delta)
            )
        )
        if data_incomplete:
            return False, in_band_peak_detected, "post_event_data_incomplete", nan
        if in_band_peak_detected:
            return (
                False,
                True,
                "contained_within_control_band_after_peak",
                nan,
            )
        return False, False, "no_identifiable_excursion", nan
    first_excursion = int(excursion_indices[0])
    peak_index = first_excursion + int(
        np.argmax(directed_response[first_excursion:])
    )
    peak_response = float(directed_response[peak_index])
    later = directed_response[peak_index + 1 :]
    peak_detected = bool(
        peak_response >= LOAD_STEP_IDENTIFIABLE_IN_BAND_PEAK_K
        and later.size
        and np.any(
            later
            < peak_response - max(1.0e-6, 0.01 * abs(peak_response))
        )
    )
    if not peak_detected:
        if data_incomplete:
            return True, False, "post_event_data_incomplete", nan
        return True, False, "peak_not_yet_observed", nan

    if data_incomplete:
        return True, True, "post_event_data_incomplete", nan

    for candidate in range(peak_index + 1, times.size):
        if absolute_error[candidate] > band_k:
            continue
        candidate_time = float(times[candidate])
        dwell_end = float(candidate_time + dwell_s)
        end_index = int(np.searchsorted(raw_times, dwell_end, side="left"))
        if end_index >= raw_times.size:
            continue
        start_index = int(np.searchsorted(raw_times, candidate_time, side="left"))
        dwell_times = raw_times[start_index : end_index + 1]
        dwell_errors = raw_errors[start_index : end_index + 1]
        positive_steps = np.diff(raw_times)
        positive_steps = positive_steps[positive_steps > 1.0e-9]
        nominal_step_s = (
            float(np.median(positive_steps)) if positive_steps.size else nan
        )
        dwell_gaps = np.diff(dwell_times)
        sampling_continuous = bool(
            dwell_times.size >= 3
            and np.isfinite(nominal_step_s)
            and np.all(dwell_gaps <= 1.5 * nominal_step_s + 1.0e-9)
        )
        if (
            sampling_continuous
            and np.all(np.isfinite(dwell_errors))
            and np.all(np.abs(dwell_errors) <= band_k + 1.0e-9)
        ):
            return (
                True,
                True,
                "recovered_with_continuous_dwell",
                float(candidate_time - event_time_s),
            )
    if np.any(absolute_error[peak_index + 1 :] <= band_k):
        return True, True, "returned_to_band_without_required_dwell", nan
    return True, True, "not_recovered_within_window", nan


def _terminal_load_step_steady_state(
    frame: pd.DataFrame,
    config: SimulationConfig,
    event_time_s: float,
) -> dict[str, float | str | bool | None]:
    """Evaluate a terminal window without confusing buffer containment with balance."""

    result: dict[str, float | str | bool | None] = {
        "passed": None,
        "status": "terminal_window_insufficient",
        "duration_s": nan,
        "tank_slope": nan,
        "load_slope": nan,
        "tank_span": nan,
        "load_span": nan,
        "capacity_ratio": nan,
        "load_storage_fraction": nan,
        "cold_storage_fraction": nan,
        "storage_sum_fraction": nan,
        "pid_slope": nan,
        "speed_slope": nan,
        "eev_slope": nan,
        "mass_median_fraction": nan,
        "mass_p95_fraction": nan,
        "compressor_flow_fraction": nan,
        "eev_flow_fraction": nan,
        "two_phase_quality_fraction": nan,
        "condenser_rejection_positive_fraction": nan,
    }
    required = {
        "time_s",
        "tank_temperature_k",
        "load_temperature_k",
        "load_power_w",
        "heater_output_w",
        "ambient_tank_heat_w",
        "evaporator_heat_w",
        "load_storage_power_w",
        "tank_storage_power_w",
        "evaporator_wall_storage_power_w",
        "refrigerant_storage_power_w",
        "condenser_wall_storage_power_w",
        "cold_side_storage_power_w",
        "pid_output",
        "compressor_speed_fraction",
        "eev_opening",
        "low_pressure_pa",
        "high_pressure_pa",
        "condenser_outlet_temperature_k",
        "superheat_k",
        "compressor_refrigerant_mass_flow_kg_s",
        "eev_refrigerant_mass_flow_kg_s",
        "eev_outlet_vapor_quality",
        "condenser_air_heat_w",
        "refrigerant_inventory_mass_rate_kg_s",
    }
    if not required.issubset(frame.columns) or frame.empty:
        result["status"] = "steady_state_fields_missing"
        return result

    ordered = (
        frame.sort_values("time_s")
        .drop_duplicates(subset="time_s", keep="last")
        .reset_index(drop=True)
    )
    source_times = ordered["time_s"].to_numpy(dtype=float)
    finite_times = np.isfinite(source_times)
    ordered = ordered.loc[finite_times].reset_index(drop=True)
    source_times = ordered["time_s"].to_numpy(dtype=float)
    if source_times.size < 2:
        return result
    end_s = float(source_times[-1])
    start_s = end_s - LOAD_STEP_STEADY_WINDOW_S
    if (
        start_s < event_time_s + LOAD_STEP_STEADY_MIN_POST_EVENT_S - 1.0e-9
        or source_times[0] > start_s + 1.0e-9
    ):
        return result

    interior = source_times[
        (source_times > start_s + 1.0e-9)
        & (source_times < end_s - 1.0e-9)
    ]
    window_times = np.unique(np.concatenate(([start_s], interior, [end_s])))
    result["duration_s"] = float(window_times[-1] - window_times[0])
    if window_times.size < LOAD_STEP_STEADY_MIN_SAMPLES:
        return result

    window: dict[str, np.ndarray] = {"time_s": window_times}
    for column in required - {"time_s"}:
        source = ordered[column].to_numpy(dtype=float)
        covering = (
            (source_times >= start_s - 1.0e-9)
            & (source_times <= end_s + 1.0e-9)
        )
        if not np.all(np.isfinite(source[covering])):
            result["status"] = "steady_state_fields_missing"
            return result
        window[column] = np.interp(window_times, source_times, source)

    def slope_span(column: str) -> tuple[float, float]:
        values = window[column]
        slope = float(np.polyfit(window_times, values, 1)[0])
        span = float(np.max(values) - np.min(values))
        return slope, span

    tank_slope, tank_span = slope_span("tank_temperature_k")
    load_slope, load_span = slope_span("load_temperature_k")
    pid_slope, pid_span = slope_span("pid_output")
    speed_slope, speed_span = slope_span("compressor_speed_fraction")
    eev_slope, eev_span = slope_span("eev_opening")
    low_pressure_slope, _ = slope_span("low_pressure_pa")
    high_pressure_slope, _ = slope_span("high_pressure_pa")

    q_thermal = (
        window["load_power_w"]
        + window["heater_output_w"]
        + window["ambient_tank_heat_w"]
    )
    q_thermal_median = float(np.median(q_thermal))
    q_ref = max(
        abs(q_thermal_median),
        0.1 * config.load.rated_power_w,
        100.0,
    )
    capacity_ratio = float(
        np.median(window["evaporator_heat_w"]) / q_ref
    )
    load_storage_fraction = float(
        np.median(np.abs(window["load_storage_power_w"])) / q_ref
    )
    cold_storage_fraction = float(
        np.median(np.abs(window["cold_side_storage_power_w"])) / q_ref
    )
    storage_columns = (
        "load_storage_power_w",
        "tank_storage_power_w",
        "evaporator_wall_storage_power_w",
        "refrigerant_storage_power_w",
        "condenser_wall_storage_power_w",
    )
    component_storage_fractions = [
        float(np.median(np.abs(window[column])) / q_ref)
        for column in storage_columns
    ]
    storage_sum_fraction = float(sum(component_storage_fractions))

    compressor_flow = np.maximum(
        np.abs(window["compressor_refrigerant_mass_flow_kg_s"]),
        LOAD_STEP_MIN_REFRIGERANT_FLOW_KG_S,
    )
    mass_imbalance_fraction = (
        np.abs(window["refrigerant_inventory_mass_rate_kg_s"])
        / compressor_flow
    )
    mass_median_fraction = float(np.median(mass_imbalance_fraction))
    mass_p95_fraction = float(np.percentile(mass_imbalance_fraction, 95.0))
    low_relative_slope = abs(low_pressure_slope) / max(
        abs(float(np.median(window["low_pressure_pa"]))),
        1.0,
    )
    high_relative_slope = abs(high_pressure_slope) / max(
        abs(float(np.median(window["high_pressure_pa"]))),
        1.0,
    )
    condenser_outlet_margin_k = float(
        np.min(
            window["condenser_outlet_temperature_k"]
            - config.effective_condenser_sink_temperature_k
        )
    )
    minimum_superheat_k = float(np.min(window["superheat_k"]))
    compressor_flowing = (
        window["compressor_refrigerant_mass_flow_kg_s"]
        > LOAD_STEP_MIN_REFRIGERANT_FLOW_KG_S
    )
    eev_flowing = (
        window["eev_refrigerant_mass_flow_kg_s"]
        > LOAD_STEP_MIN_REFRIGERANT_FLOW_KG_S
    )
    eev_quality = window["eev_outlet_vapor_quality"]
    two_phase_quality = (
        compressor_flowing
        & eev_flowing
        & (eev_quality > 0.0)
        & (eev_quality < 1.0)
    )
    positive_condenser_rejection = window["condenser_air_heat_w"] > 0.0
    compressor_flow_fraction = float(np.mean(compressor_flowing))
    eev_flow_fraction = float(np.mean(eev_flowing))
    quality_fraction = float(np.mean(two_phase_quality))
    condenser_rejection_fraction = float(
        np.mean(positive_condenser_rejection)
    )
    physical_cycle_passed = bool(
        condenser_outlet_margin_k
        >= config.refrigerant.minimum_condenser_outlet_approach_k - 0.05
        and compressor_flow_fraction
        >= LOAD_STEP_STEADY_MIN_VALID_CYCLE_FRACTION
        and eev_flow_fraction >= LOAD_STEP_STEADY_MIN_VALID_CYCLE_FRACTION
        and quality_fraction >= LOAD_STEP_STEADY_MIN_VALID_CYCLE_FRACTION
        and condenser_rejection_fraction
        >= LOAD_STEP_STEADY_MIN_VALID_CYCLE_FRACTION
        and (
            not config.controller.eev_superheat.enabled
            or minimum_superheat_k
            >= config.controller.eev_superheat.low_superheat_close_k
        )
    )

    result.update(
        {
            "tank_slope": tank_slope,
            "load_slope": load_slope,
            "tank_span": tank_span,
            "load_span": load_span,
            "capacity_ratio": capacity_ratio,
            "load_storage_fraction": load_storage_fraction,
            "cold_storage_fraction": cold_storage_fraction,
            "storage_sum_fraction": storage_sum_fraction,
            "pid_slope": pid_slope,
            "speed_slope": speed_slope,
            "eev_slope": eev_slope,
            "mass_median_fraction": mass_median_fraction,
            "mass_p95_fraction": mass_p95_fraction,
            "compressor_flow_fraction": compressor_flow_fraction,
            "eev_flow_fraction": eev_flow_fraction,
            "two_phase_quality_fraction": quality_fraction,
            "condenser_rejection_positive_fraction": (
                condenser_rejection_fraction
            ),
        }
    )
    passed = bool(
        abs(tank_slope) <= LOAD_STEP_STEADY_MAX_TEMPERATURE_SLOPE_K_S
        and abs(load_slope) <= LOAD_STEP_STEADY_MAX_TEMPERATURE_SLOPE_K_S
        and tank_span <= LOAD_STEP_STEADY_MAX_TEMPERATURE_SPAN_K
        and load_span <= LOAD_STEP_STEADY_MAX_TEMPERATURE_SPAN_K
        and LOAD_STEP_STEADY_CAPACITY_RATIO_MIN
        <= capacity_ratio
        <= LOAD_STEP_STEADY_CAPACITY_RATIO_MAX
        and load_storage_fraction <= LOAD_STEP_STEADY_MAX_STORAGE_FRACTION
        and cold_storage_fraction <= LOAD_STEP_STEADY_MAX_STORAGE_FRACTION
        and max(component_storage_fractions)
        <= LOAD_STEP_STEADY_MAX_STORAGE_FRACTION
        and storage_sum_fraction <= LOAD_STEP_STEADY_MAX_STORAGE_SUM_FRACTION
        and abs(pid_slope) <= LOAD_STEP_STEADY_MAX_CONTROL_SLOPE_PER_S
        and abs(speed_slope) <= LOAD_STEP_STEADY_MAX_CONTROL_SLOPE_PER_S
        and abs(eev_slope) <= LOAD_STEP_STEADY_MAX_CONTROL_SLOPE_PER_S
        and pid_span <= LOAD_STEP_STEADY_MAX_CONTROL_SPAN
        and speed_span <= LOAD_STEP_STEADY_MAX_CONTROL_SPAN
        and eev_span <= LOAD_STEP_STEADY_MAX_CONTROL_SPAN
        and low_relative_slope
        <= LOAD_STEP_STEADY_MAX_RELATIVE_PRESSURE_SLOPE_PER_S
        and high_relative_slope
        <= LOAD_STEP_STEADY_MAX_RELATIVE_PRESSURE_SLOPE_PER_S
        and mass_median_fraction
        <= LOAD_STEP_STEADY_MAX_MASS_IMBALANCE_MEDIAN
        and mass_p95_fraction <= LOAD_STEP_STEADY_MAX_MASS_IMBALANCE_P95
        and physical_cycle_passed
    )
    saturated = bool(
        np.median(window["pid_output"]) >= 0.98
        or np.median(window["compressor_speed_fraction"]) >= 0.98
        or np.median(window["eev_opening"]) >= 0.98
    )
    thermal_gap = bool(
        not (
            LOAD_STEP_STEADY_CAPACITY_RATIO_MIN
            <= capacity_ratio
            <= LOAD_STEP_STEADY_CAPACITY_RATIO_MAX
        )
        or load_storage_fraction > LOAD_STEP_STEADY_MAX_STORAGE_FRACTION
        or cold_storage_fraction > LOAD_STEP_STEADY_MAX_STORAGE_FRACTION
    )
    result["passed"] = passed
    result["status"] = (
        "new_steady_state_reached"
        if passed
        else (
            "cycle_state_not_physical"
            if not physical_cycle_passed
            else (
                "capacity_limited_within_model"
                if saturated and thermal_gap
                else "thermal_unsettled"
            )
        )
    )
    return result


def assess_load_step_trial(
    result: SimulationResult,
    config: SimulationConfig,
    event_time_s: float | None,
) -> LoadStepTrialAssessment:
    """Apply the load-step qualification gate before publishing response KPIs."""

    frame = result.time_series
    reasons: list[str] = []
    baseline_passed = False
    baseline_duration_s = nan
    baseline_band_fraction = nan
    baseline_slope = nan
    baseline_span = nan
    baseline_compressor_on_fraction = nan
    event_online_passed = False
    event_running = False
    event_requested = False
    event_blocked = False
    event_mass_flow = nan

    if result_is_incomplete(result):
        reasons.append("轨迹未完整到达请求终点")
    if event_time_s is None or not np.isfinite(float(event_time_s)):
        reasons.append("缺少有效的负载阶跃时刻")
    elif frame.empty:
        reasons.append("没有可用于阶跃判定的时序数据")
    else:
        event_time_s = float(event_time_s)
        required_columns = {
            "time_s",
            "tank_temperature_k",
            "compressor_running",
            "compressor_request",
            "compressor_request_blocked",
            "compressor_refrigerant_mass_flow_kg_s",
        }
        missing = sorted(required_columns - set(frame.columns))
        if missing:
            reasons.append("缺少试验判定字段：" + "、".join(missing))
        else:
            ordered = (
                frame.loc[np.isfinite(frame["time_s"].to_numpy(dtype=float))]
                .sort_values("time_s")
                .drop_duplicates(subset="time_s", keep="last")
            )
            times = ordered["time_s"].to_numpy(dtype=float)
            baseline_start_s = event_time_s - LOAD_STEP_BASELINE_WINDOW_S
            baseline_temperature_source = ordered[
                "tank_temperature_k"
            ].to_numpy(dtype=float)
            baseline_mass_flow_source = ordered[
                "compressor_refrigerant_mass_flow_kg_s"
            ].to_numpy(dtype=float)
            baseline_source_finite = (
                np.isfinite(times)
                & np.isfinite(baseline_temperature_source)
                & np.isfinite(baseline_mass_flow_source)
            )
            source_times = times[baseline_source_finite]
            if (
                source_times.size < 2
                or source_times[0] > baseline_start_s + 1.0e-9
                or source_times[-1] < event_time_s - 1.0e-9
            ):
                reasons.append("阶跃前没有闭环基线样本")
            else:
                interior_times = source_times[
                    (source_times > baseline_start_s + 1.0e-9)
                    & (source_times < event_time_s - 1.0e-9)
                ]
                baseline_times = np.unique(
                    np.concatenate(
                        (
                            [baseline_start_s],
                            interior_times,
                            [event_time_s],
                        )
                    )
                )
                source_temperature = baseline_temperature_source[
                    baseline_source_finite
                ]
                source_online = (
                    ordered["compressor_running"].to_numpy(dtype=bool)[
                        baseline_source_finite
                    ]
                    & (
                        baseline_mass_flow_source[baseline_source_finite]
                        > LOAD_STEP_MIN_REFRIGERANT_FLOW_KG_S
                    )
                )
                baseline_temperature = np.interp(
                    baseline_times,
                    source_times,
                    source_temperature,
                )
                baseline_online = np.interp(
                    baseline_times,
                    source_times,
                    source_online.astype(float),
                )
                baseline_duration_s = float(
                    baseline_times[-1] - baseline_times[0]
                )
                baseline_error = baseline_temperature - config.tank.setpoint_k
                baseline_band_fraction = _time_weighted_fraction(
                    baseline_times,
                    np.abs(baseline_error) <= LOAD_STEP_CONTROL_BAND_K,
                )
                baseline_span = float(
                    np.nanmax(baseline_temperature)
                    - np.nanmin(baseline_temperature)
                )
                if baseline_times.size >= 2 and np.ptp(baseline_times) > 0.0:
                    baseline_slope = float(
                        np.polyfit(baseline_times, baseline_temperature, 1)[0]
                    )
                baseline_compressor_on_fraction = _time_weighted_average(
                    baseline_times,
                    baseline_online,
                )
                baseline_passed = bool(
                    baseline_duration_s >= LOAD_STEP_BASELINE_WINDOW_S - 1.0e-6
                    and baseline_band_fraction
                    >= LOAD_STEP_BASELINE_MIN_BAND_FRACTION
                    and abs(baseline_slope) <= LOAD_STEP_BASELINE_MAX_SLOPE_K_S
                    and baseline_span <= LOAD_STEP_BASELINE_MAX_SPAN_K
                    and baseline_compressor_on_fraction
                    >= LOAD_STEP_BASELINE_MIN_COMPRESSOR_ON_FRACTION
                )
                if not baseline_passed:
                    reasons.append(
                        "阶跃前未形成连续 30 s 的稳定闭环运行基线"
                    )

            exact_event = np.flatnonzero(
                np.isclose(times, event_time_s, rtol=0.0, atol=1.0e-6)
            )
            event_state_available = False
            if not exact_event.size:
                event_snapshot_keys = {
                    "scenario_event_compressor_running",
                    "scenario_event_compressor_request",
                    "scenario_event_compressor_request_blocked",
                    "scenario_event_compressor_mass_flow_kg_s",
                }
                if event_snapshot_keys.issubset(result.summary):
                    event_running = bool(
                        result.summary["scenario_event_compressor_running"]
                    )
                    event_requested = bool(
                        result.summary["scenario_event_compressor_request"]
                    )
                    event_blocked = bool(
                        result.summary[
                            "scenario_event_compressor_request_blocked"
                        ]
                    )
                    event_mass_flow = float(
                        result.summary[
                            "scenario_event_compressor_mass_flow_kg_s"
                        ]
                    )
                    event_state_available = True
                else:
                    reasons.append(
                        "缺少阶跃时刻的精确状态样本或事件状态快照"
                    )
            else:
                event_row = ordered.iloc[int(exact_event[-1])]
                event_running = bool(event_row["compressor_running"])
                event_requested = bool(event_row["compressor_request"])
                event_blocked = bool(event_row["compressor_request_blocked"])
                event_mass_flow = float(
                    event_row["compressor_refrigerant_mass_flow_kg_s"]
                )
                event_state_available = True

            if event_state_available:
                event_online_passed = bool(
                    event_running
                    and event_requested
                    and not event_blocked
                    and np.isfinite(event_mass_flow)
                    and event_mass_flow > LOAD_STEP_MIN_REFRIGERANT_FLOW_KG_S
                )
                if not event_online_passed:
                    reasons.append(
                        "阶跃时压缩机未同时满足运行、已请求、未锁定和有效冷媒流量"
                    )

    diagnostics = result.diagnostics
    diagnostic_values = (
        float(diagnostics.mass_drift_fraction),
        float(diagnostics.energy_residual_fraction),
        float(diagnostics.configured_charge_error_fraction),
        float(diagnostics.maximum_pre_projection_mass_error_fraction),
        float(diagnostics.maximum_pre_projection_energy_error_fraction),
        float(diagnostics.maximum_projection_correction_norm),
    )
    numerical_quality_passed = bool(
        all(np.isfinite(value) for value in diagnostic_values)
        and abs(diagnostic_values[0]) <= MASS_DRIFT_LIMIT_FRACTION
        and abs(diagnostic_values[1]) <= ENERGY_RESIDUAL_LIMIT_FRACTION
        and abs(diagnostic_values[2]) <= CHARGE_ERROR_LIMIT_FRACTION
        and abs(diagnostic_values[3]) <= PRE_PROJECTION_MASS_LIMIT_FRACTION
        and abs(diagnostic_values[4]) <= PRE_PROJECTION_ENERGY_LIMIT_FRACTION
        and abs(diagnostic_values[5]) <= PROJECTION_CORRECTION_NORM_LIMIT
    )
    if not numerical_quality_passed:
        reasons.append("投影前守恒误差或其他数值质量指标超过验收限值")

    model_limit_codes = {
        "evaporator_superheat_model_limit",
        "condenser_subcool_model_limit",
    }
    event_codes = {event.code for event in result.events}
    model_limits_clear = not bool(event_codes & model_limit_codes) and not bool(
        result.summary.get("model_state_limit_active", False)
    )
    if not model_limits_clear:
        reasons.append("轨迹触发冷媒模型状态限幅")

    protection_trip_codes = {
        "sensor_fault",
        "low_flow_trip",
        "freeze_trip",
        "low_pressure_trip",
        "high_pressure_trip",
        "safety_trip",
        "protection_latched",
    }
    protection_clear = bool(
        config.protection.enabled
        and not (event_codes & protection_trip_codes)
    )
    if not config.protection.enabled:
        reasons.append("最终保护否决已关闭，负载阶跃性能试验资格无效")
    elif not protection_clear:
        reasons.append("轨迹发生保护跳机或保护锁存，响应 KPI 不可归因于正常闭环")

    trial_valid = bool(
        not reasons
        and baseline_passed
        and event_online_passed
        and numerical_quality_passed
        and model_limits_clear
        and protection_clear
    )

    pid_rise = nan
    capacity_rise_w = nan
    capacity_rise_fraction = nan
    mass_flow_rise = nan
    mass_flow_rise_fraction = nan
    response_passed: bool | None = None
    excursion_detected: bool | None = None
    peak_detected: bool | None = None
    recovery_status = "not_evaluated_invalid_trial"
    recovery_time_s = nan

    response_columns = {
        "time_s",
        "pid_output",
        "evaporator_heat_w",
        "compressor_refrigerant_mass_flow_kg_s",
    }
    if trial_valid and event_time_s is not None:
        if not response_columns.issubset(frame.columns):
            response_passed = False
            recovery_status = "response_fields_missing"
        else:
            pre = frame.loc[
                (frame["time_s"] >= event_time_s - LOAD_STEP_BASELINE_WINDOW_S)
                & (frame["time_s"] < event_time_s)
            ]
            post = frame.loc[
                (frame["time_s"] > event_time_s)
                & (
                    frame["time_s"]
                    <= event_time_s + LOAD_STEP_RESPONSE_WINDOW_S + 1.0e-9
                )
            ]
            if pre.empty or post.empty:
                response_passed = False
                recovery_status = "response_window_incomplete"
            else:
                baseline_pid = float(pre["pid_output"].median())
                baseline_capacity = float(pre["evaporator_heat_w"].median())
                baseline_mass_flow = float(
                    pre["compressor_refrigerant_mass_flow_kg_s"].median()
                )
                pid_rise = float(post["pid_output"].max() - baseline_pid)
                capacity_rise_w = float(
                    post["evaporator_heat_w"].max() - baseline_capacity
                )
                mass_flow_rise = float(
                    post["compressor_refrigerant_mass_flow_kg_s"].max()
                    - baseline_mass_flow
                )
                capacity_rise_fraction = _relative_rise(
                    capacity_rise_w,
                    baseline_capacity,
                )
                mass_flow_rise_fraction = _relative_rise(
                    mass_flow_rise,
                    baseline_mass_flow,
                )
                response_passed = bool(
                    pid_rise >= LOAD_STEP_MIN_PID_RISE
                    and capacity_rise_w >= LOAD_STEP_MIN_CAPACITY_RISE_W
                    and capacity_rise_fraction
                    >= LOAD_STEP_MIN_CAPACITY_RISE_FRACTION
                    and mass_flow_rise >= LOAD_STEP_MIN_MASS_FLOW_RISE_KG_S
                    and mass_flow_rise_fraction
                    >= LOAD_STEP_MIN_MASS_FLOW_RISE_FRACTION
                )
                (
                    excursion_detected,
                    peak_detected,
                    recovery_status,
                    recovery_time_s,
                ) = _load_step_recovery(
                    frame,
                    config.tank.setpoint_k,
                    event_time_s,
                )

    steady: dict[str, float | str | bool | None] = {
        "passed": None,
        "status": "not_evaluated_invalid_trial",
        "duration_s": nan,
        "tank_slope": nan,
        "load_slope": nan,
        "tank_span": nan,
        "load_span": nan,
        "capacity_ratio": nan,
        "load_storage_fraction": nan,
        "cold_storage_fraction": nan,
        "storage_sum_fraction": nan,
        "pid_slope": nan,
        "speed_slope": nan,
        "eev_slope": nan,
        "mass_median_fraction": nan,
        "mass_p95_fraction": nan,
    }
    if trial_valid and event_time_s is not None:
        steady = _terminal_load_step_steady_state(
            frame,
            config,
            float(event_time_s),
        )
        if steady["passed"] is False and steady["status"] == "thermal_unsettled":
            if recovery_status in {
                "contained_within_control_band_after_peak",
                "no_identifiable_excursion",
            }:
                steady["status"] = "short_term_buffered_containment"
            elif recovery_status in {
                "recovered_with_continuous_dwell",
                "returned_to_band_without_required_dwell",
            }:
                steady["status"] = "temperature_recovered_thermal_unsettled"

    iae_eligible = trial_valid
    eev_conclusion_eligible = bool(
        trial_valid
        and response_passed
        and steady["passed"] is True
    )
    return LoadStepTrialAssessment(
        trial_valid=trial_valid,
        invalid_reasons=tuple(reasons),
        baseline_passed=baseline_passed,
        baseline_duration_s=baseline_duration_s,
        baseline_band_fraction=baseline_band_fraction,
        baseline_temperature_slope_k_s=baseline_slope,
        baseline_temperature_span_k=baseline_span,
        baseline_compressor_on_fraction=baseline_compressor_on_fraction,
        event_compressor_online_passed=event_online_passed,
        event_compressor_running=event_running,
        event_compressor_requested=event_requested,
        event_compressor_request_blocked=event_blocked,
        event_compressor_mass_flow_kg_s=event_mass_flow,
        numerical_quality_passed=numerical_quality_passed,
        model_limits_clear=model_limits_clear,
        protection_clear=protection_clear,
        response_passed=response_passed,
        pid_output_rise=pid_rise,
        evaporator_capacity_rise_w=capacity_rise_w,
        evaporator_capacity_rise_fraction=capacity_rise_fraction,
        compressor_mass_flow_rise_kg_s=mass_flow_rise,
        compressor_mass_flow_rise_fraction=mass_flow_rise_fraction,
        excursion_detected=excursion_detected,
        peak_detected=peak_detected,
        recovery_status=recovery_status,
        recovery_time_s=recovery_time_s,
        iae_eligible=iae_eligible,
        eev_conclusion_eligible=eev_conclusion_eligible,
        new_steady_state_passed=steady["passed"],
        new_steady_state_status=str(steady["status"]),
        terminal_window_duration_s=float(steady["duration_s"]),
        terminal_tank_temperature_slope_k_s=float(steady["tank_slope"]),
        terminal_load_temperature_slope_k_s=float(steady["load_slope"]),
        terminal_tank_temperature_span_k=float(steady["tank_span"]),
        terminal_load_temperature_span_k=float(steady["load_span"]),
        terminal_evaporator_capacity_ratio=float(steady["capacity_ratio"]),
        terminal_load_storage_fraction=float(steady["load_storage_fraction"]),
        terminal_cold_side_storage_fraction=float(steady["cold_storage_fraction"]),
        terminal_storage_sum_fraction=float(steady["storage_sum_fraction"]),
        terminal_pid_slope_per_s=float(steady["pid_slope"]),
        terminal_compressor_speed_slope_per_s=float(steady["speed_slope"]),
        terminal_eev_slope_per_s=float(steady["eev_slope"]),
        terminal_refrigerant_mass_imbalance_median_fraction=float(
            steady["mass_median_fraction"]
        ),
        terminal_refrigerant_mass_imbalance_p95_fraction=float(
            steady["mass_p95_fraction"]
        ),
    )


def calculate_kpis(
    frame: pd.DataFrame,
    setpoint_k: float,
    band_k: float = 0.2,
    dwell_s: float = 300.0,
    event_time_s: float | None = None,
) -> dict[str, float]:
    if frame.empty:
        return {
            "first_band_time_s": nan,
            "stable_time_s": nan,
            "peak_absolute_error_k": nan,
            "iae_k_s": nan,
            "minimum_freeze_margin_k": nan,
            "maximum_high_pressure_pa": nan,
            "valve_travel": nan,
            "recovery_time_s": nan,
        }
    times = frame["time_s"].to_numpy(dtype=float)
    error = frame["tank_temperature_k"].to_numpy(dtype=float) - setpoint_k
    in_band = np.abs(error) <= band_k
    first_indices = np.flatnonzero(in_band)
    first_band = float(times[first_indices[0]]) if first_indices.size else nan
    stable = saved_sample_stable_time_s(times, in_band, dwell_s)
    metric_times, metric_error = event_window_samples(times, error, event_time_s)
    recovery = event_window_recovery_time_s(
        metric_times,
        metric_error,
        event_time_s,
        band_k,
    )
    eev = frame["eev_opening"].to_numpy(dtype=float)
    hot_gas = frame["hot_gas_opening"].to_numpy(dtype=float)
    valve_travel = float(np.abs(np.diff(eev)).sum() + np.abs(np.diff(hot_gas)).sum())
    return {
        "first_band_time_s": first_band,
        "stable_time_s": stable,
        "peak_absolute_error_k": (
            float(np.max(np.abs(metric_error))) if metric_error.size else nan
        ),
        "iae_k_s": (
            float(np.trapezoid(np.abs(metric_error), metric_times))
            if metric_error.size
            else nan
        ),
        "minimum_freeze_margin_k": float(frame["freeze_margin_k"].min()),
        "maximum_high_pressure_pa": float(frame["high_pressure_pa"].max()),
        "valve_travel": valve_travel,
        "recovery_time_s": recovery,
    }


class ScenarioRunner:
    def __init__(self, engine: SimulationEngine | None = None) -> None:
        self.engine = engine or SimulationEngine()

    def run(
        self,
        config: SimulationConfig,
        scenario_id: ScenarioId,
        progress: Callable[[int, int, str], None] | None = None,
    ) -> ScenarioBatchResult:
        # Local import avoids a module-level reporting/scenario dependency cycle.
        from .reporting import assess_cycle_physical_plausibility, assess_result

        specs = build_scenario_specs(config, scenario_id)
        runs: dict[str, SimulationResult] = {}
        specs_by_label: dict[str, ScenarioSpec] = {}
        comparison_rows: list[dict[str, float | str | bool]] = []
        for index, spec in enumerate(specs, start=1):
            if progress is not None:
                progress(index - 1, len(specs), spec.label)
            result = self.engine.run(config, spec)
            label = spec.label or spec.id.value
            runs[label] = result
            specs_by_label[label] = spec
            effective_config = build_effective_config(config, spec)
            event_time_s = resolved_result_event_time_s(result, spec)
            kpis = calculate_kpis(
                result.time_series,
                effective_config.tank.setpoint_k,
                event_time_s=event_time_s,
            )
            cycle_physical = assess_cycle_physical_plausibility(
                result.time_series,
                effective_config,
                events=result.events,
                summary=result.summary,
            )
            run_assessment = assess_result(
                result,
                effective_config,
                scenario_id,
                event_time_s=event_time_s,
            )
            incomplete = result_is_incomplete(result)
            physical_plausibility_passed = (
                None if incomplete else cycle_physical.passed
            )
            physical_plausibility_status = (
                "不可判定：轨迹不完整"
                if incomplete
                else cycle_physical.status
            )
            model_state_limited = bool(
                result.summary.get("model_state_limit_active", False)
            )
            load_step_assessment: LoadStepTrialAssessment | None = None
            if scenario_id == ScenarioId.LOAD_STEP:
                load_step_assessment = assess_load_step_trial(
                    result,
                    effective_config,
                    event_time_s,
                )
                result.summary.update(load_step_assessment.summary_fields())
                kpis["recovery_time_s"] = (
                    load_step_assessment.recovery_time_s
                    if load_step_assessment.trial_valid
                    else nan
                )
                result.summary["recovery_time_s"] = kpis["recovery_time_s"]
                if not load_step_assessment.iae_eligible:
                    # Peak temperature remains a transparent trajectory
                    # observation. Integrated error and recovery are withheld
                    # because they would imply a qualified test.
                    kpis["iae_k_s"] = nan
                    kpis["recovery_time_s"] = nan
                    result.summary["iae_k_s"] = nan
                if not load_step_assessment.eev_conclusion_eligible:
                    # EEV travel is only interpretable after the closed-loop
                    # refrigeration response itself clears its amplitude gate.
                    kpis["valve_travel"] = nan
            if incomplete:
                kpis = {key: nan for key in COMPLETED_RUN_KPI_KEYS}
            end_time_s = (
                float(result.time_series["time_s"].iloc[-1])
                if not result.time_series.empty
                else nan
            )
            if incomplete:
                run_status = "incomplete_partial_diagnostic"
            elif load_step_assessment is not None and not load_step_assessment.trial_valid:
                run_status = "invalid_load_step_trial"
            elif run_assessment.numerical_quality_passed is False:
                run_status = "completed_numerical_quality_failed"
            elif physical_plausibility_passed is False:
                run_status = "completed_physical_plausibility_failed"
            elif model_state_limited:
                run_status = "completed_model_limited_qualitative"
            elif (
                load_step_assessment is not None
                and load_step_assessment.response_passed is not True
            ):
                run_status = "completed_response_below_threshold"
            elif load_step_assessment is not None:
                run_status = load_step_assessment.new_steady_state_status
            else:
                run_status = "completed"
            comparison_rows.append(
                {
                    "case": label,
                    "success": result.diagnostics.success,
                    "completed": not incomplete,
                    "model_state_limit_active": model_state_limited,
                    "numerical_quality_passed": (
                        run_assessment.numerical_quality_passed
                    ),
                    "numerical_quality_status": (
                        run_assessment.numerical_quality_status
                    ),
                    "numerical_quality_level": (
                        run_assessment.numerical_quality_level
                    ),
                    "physical_plausibility_passed": (
                        physical_plausibility_passed
                    ),
                    "physical_plausibility_status": (
                        physical_plausibility_status
                    ),
                    "scenario_goal_level": run_assessment.goal_level,
                    "scenario_goal_status": run_assessment.goal_status,
                    "status": run_status,
                    "end_time_s": end_time_s,
                    "requested_duration_s": effective_config.solver.duration_s,
                    "resolved_event_time_s": event_time_s,
                    "independent_low_temperature_analysis_preset": bool(
                        spec.independent_low_temperature_preset_id is not None
                    ),
                    "independent_low_temperature_preset_id": (
                        spec.independent_low_temperature_preset_id
                    ),
                    "input_refrigerant_charge_kg": float(
                        config.refrigerant.charge_kg
                    ),
                    "effective_refrigerant_charge_kg": float(
                        effective_config.refrigerant.charge_kg
                    ),
                    "charge_override_applied": bool(
                        spec.refrigerant_charge_override_kg is not None
                    ),
                    "analysis_scope": (
                        "independent_low_temperature_not_same_machine_charge"
                        if spec.independent_low_temperature_preset_id is not None
                        else "current_configuration"
                    ),
                    "solver_message": result.diagnostics.message,
                    "solver_method": result.diagnostics.method,
                    **kpis,
                    "mass_drift_fraction": result.diagnostics.mass_drift_fraction,
                    "energy_residual_fraction": result.diagnostics.energy_residual_fraction,
                    "runtime_s": result.diagnostics.runtime_s,
                    **(
                        load_step_assessment.summary_fields()
                        if load_step_assessment is not None
                        else {}
                    ),
                }
            )
        if progress is not None:
            progress(len(specs), len(specs), "完成")
        return ScenarioBatchResult(
            scenario_id,
            runs,
            pd.DataFrame(comparison_rows),
            specs_by_label,
        )
