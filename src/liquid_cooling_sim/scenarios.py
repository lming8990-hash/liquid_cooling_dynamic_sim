"""Six scenario definitions, batch execution, and common KPI calculations."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import nan
from typing import Callable

import numpy as np
import pandas as pd

from .config import ScenarioId, SimulationConfig
from .engine import (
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


def result_is_incomplete(result: SimulationResult) -> bool:
    """Treat explicit failed/incomplete results as partial diagnostics."""

    return (
        not result.diagnostics.success
        or result.summary.get("completed") is False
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
                event_time_s=event_time,
                load_start_fraction=0.5,
                load_end_fraction=1.0,
                label="50%→100%负载",
            )
        ]
    if scenario_id == ScenarioId.TANK_SWEEP:
        return [
            ScenarioSpec(
                id=scenario_id,
                duration_s=duration,
                event_time_s=event_time,
                tank_volume_multiplier=multiplier,
                label=f"{multiplier:g}×水箱",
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
        return [
            ScenarioSpec(
                id=scenario_id,
                duration_s=duration,
                event_time_s=duration / 3.0,
                low_flow_ratio=0.40,
                protection_enabled=True,
                setpoint_k=251.15,
                load_start_fraction=0.25,
                label="保护启用",
            ),
            ScenarioSpec(
                id=scenario_id,
                duration_s=duration,
                event_time_s=duration / 3.0,
                low_flow_ratio=0.40,
                protection_enabled=False,
                setpoint_k=251.15,
                load_start_fraction=0.25,
                label="保护禁用（仅仿真分析）",
            ),
        ]
    raise ValueError(f"unsupported scenario id: {scenario_id}")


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
            incomplete = result_is_incomplete(result)
            model_state_limited = bool(
                result.summary.get("model_state_limit_active", False)
            )
            if incomplete:
                kpis = {key: nan for key in COMPLETED_RUN_KPI_KEYS}
            end_time_s = (
                float(result.time_series["time_s"].iloc[-1])
                if not result.time_series.empty
                else nan
            )
            comparison_rows.append(
                {
                    "case": label,
                    "success": result.diagnostics.success,
                    "completed": not incomplete,
                    "model_state_limit_active": model_state_limited,
                    "status": (
                        "incomplete_partial_diagnostic"
                        if incomplete
                        else (
                            "completed_model_limited_qualitative"
                            if model_state_limited
                            else "completed"
                        )
                    ),
                    "end_time_s": end_time_s,
                    "requested_duration_s": effective_config.solver.duration_s,
                    "resolved_event_time_s": event_time_s,
                    "solver_message": result.diagnostics.message,
                    "solver_method": result.diagnostics.method,
                    **kpis,
                    "mass_drift_fraction": result.diagnostics.mass_drift_fraction,
                    "energy_residual_fraction": result.diagnostics.energy_residual_fraction,
                    "runtime_s": result.diagnostics.runtime_s,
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
