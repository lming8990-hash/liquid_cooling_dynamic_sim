"""Run a reproducible long-duration R410A acceptance simulation.

This command intentionally uses the public ``SimulationEngine.run`` interface
and the packaged whole-system preset.  The startup case is selected because it
does not use the analytic pre-event steady-state hold that comparison scenarios
may use.  Conservation, scenario goal, protection, and wall-time verdicts are
reported separately so a timeout is never misreported as a physics failure.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any
import warnings

import numpy as np

from liquid_cooling_sim import (
    PresetId,
    ScenarioId,
    ScenarioSpec,
    SimulationEngine,
    load_preset,
)
from liquid_cooling_sim.reporting import assess_result


PRECISION_SETTINGS = {
    "standard": (1.0e-5, 1.0e-7, 2.0),
    "high": (3.0e-7, 3.0e-9, 1.0),
}

BAD_EVENT_CODES = {
    "solver_failure",
    "evaporator_superheat_model_limit",
    "condenser_subcool_model_limit",
    "low_pressure_trip",
    "high_pressure_trip",
    "low_flow_trip",
    "freeze_trip",
    "safety_trip",
}

CORE_COLUMNS = (
    "time_s",
    "tank_temperature_k",
    "load_temperature_k",
    "flow_m3_s",
    "low_pressure_pa",
    "high_pressure_pa",
    "refrigerant_mass_kg",
    "stored_energy_j",
    "cumulative_boundary_energy_j",
    "evaporator_two_phase_fraction",
    "condenser_superheat_fraction",
    "condenser_two_phase_fraction",
)


def _finite_or_none(value: Any) -> float | int | bool | str | None:
    """Return JSON-safe scalar values without disguising NaN as valid data."""

    if isinstance(value, (bool, str)) or value is None:
        return value
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return str(value)
    return converted if math.isfinite(converted) else None


def evaluate_result(
    result,
    config,
    *,
    requested_duration_s: float,
    wall_s: float,
    wall_limit_s: float | None,
    require_goal: bool,
) -> dict[str, Any]:
    """Build independent numerical, goal, protection and performance verdicts."""

    diagnostics = result.diagnostics
    frame = result.time_series
    event_codes = sorted({event.code for event in result.events})
    event_code_set = set(event_codes)

    required_columns_present = set(CORE_COLUMNS).issubset(frame.columns)
    core_finite = bool(
        not frame.empty
        and required_columns_present
        and np.isfinite(frame[list(CORE_COLUMNS)].to_numpy(dtype=float)).all()
    )

    end_time_s = float(frame["time_s"].iloc[-1]) if not frame.empty else math.nan
    endpoint_complete = bool(
        math.isfinite(end_time_s)
        and math.isclose(end_time_s, requested_duration_s, rel_tol=0.0, abs_tol=1.0e-9)
    )

    if core_finite:
        low_pressure = frame["low_pressure_pa"].to_numpy(dtype=float)
        high_pressure = frame["high_pressure_pa"].to_numpy(dtype=float)
        refrigerant_mass = frame["refrigerant_mass_kg"].to_numpy(dtype=float)
        positive_ordered_states = bool(
            np.all(low_pressure > 0.0)
            and np.all(high_pressure > low_pressure)
            and np.all(refrigerant_mass > 0.0)
        )
        evaporator_two_phase = frame[
            "evaporator_two_phase_fraction"
        ].to_numpy(dtype=float)
        condenser_superheat = frame[
            "condenser_superheat_fraction"
        ].to_numpy(dtype=float)
        condenser_two_phase = frame[
            "condenser_two_phase_fraction"
        ].to_numpy(dtype=float)
        condenser_subcool = 1.0 - condenser_superheat - condenser_two_phase
        zone_fractions_valid = bool(
            np.all((0.0 <= evaporator_two_phase) & (evaporator_two_phase <= 1.0))
            and np.all((0.0 <= condenser_superheat) & (condenser_superheat <= 1.0))
            and np.all((0.0 <= condenser_two_phase) & (condenser_two_phase <= 1.0))
            and np.all((0.0 <= condenser_subcool) & (condenser_subcool <= 1.0))
        )
    else:
        positive_ordered_states = False
        zone_fractions_valid = False

    if not frame.empty and "mass_drift_fraction" in frame:
        saved_mass_drift = frame["mass_drift_fraction"].to_numpy(dtype=float)
        maximum_saved_mass_drift = (
            float(np.max(np.abs(saved_mass_drift)))
            if np.isfinite(saved_mass_drift).all()
            else math.inf
        )
    else:
        maximum_saved_mass_drift = math.inf

    assessment = assess_result(
        result,
        config,
        ScenarioId.STARTUP_COOLDOWN,
        event_time_s=None,
    )

    numerical_checks = {
        "solver_success": bool(diagnostics.success),
        "summary_completed": bool(result.summary.get("completed")),
        "requested_endpoint_reached": endpoint_complete,
        "real_stiff_integration_used": bool(
            diagnostics.function_evaluations > 0
            and any(name in diagnostics.method for name in ("BDF", "Radau"))
        ),
        "no_steady_initializer_or_analytic_hold": bool(
            not result.summary.get("steady_state_initialization_used", False)
            and not result.summary.get("analytic_steady_hold_used", False)
        ),
        "core_fields_finite": core_finite,
        "positive_ordered_states": positive_ordered_states,
        "zone_fractions_valid": zone_fractions_valid,
        "no_trip_or_model_limit": not bool(event_code_set & BAD_EVENT_CODES),
        "final_mass_drift_le_0_01_percent": (
            abs(diagnostics.mass_drift_fraction) <= 1.0e-4
        ),
        "maximum_saved_mass_drift_le_0_01_percent": (
            maximum_saved_mass_drift <= 1.0e-4
        ),
        "energy_residual_le_0_2_percent": (
            abs(diagnostics.energy_residual_fraction) <= 2.0e-3
        ),
        "configured_charge_error_le_0_02_percent": (
            abs(diagnostics.configured_charge_error_fraction) <= 2.0e-4
        ),
        "preprojection_mass_error_le_0_02_percent": (
            abs(diagnostics.maximum_pre_projection_mass_error_fraction) <= 2.0e-4
        ),
        "preprojection_energy_error_le_0_2_percent": (
            abs(diagnostics.maximum_pre_projection_energy_error_fraction) <= 2.0e-3
        ),
        "projection_correction_norm_le_0_01": (
            abs(diagnostics.maximum_projection_correction_norm) <= 1.0e-2
        ),
        "report_numerical_quality_passed": (
            assessment.numerical_quality_passed is True
        ),
    }
    scenario_checks = {
        "startup_goal_reached": assessment.goal_level == "within",
        "protection_observation_passed": assessment.protection_level == "within",
    }
    physical_required = requested_duration_s >= 10.0
    physical_checks = {
        "sustained_cycle_plausibility": (
            assessment.physical_plausibility_passed
        ),
    }
    performance_checks = {
        "wall_time_limit_applied": wall_limit_s is not None,
        "wall_time_within_limit": (
            None if wall_limit_s is None else wall_s <= wall_limit_s
        ),
    }

    numerical_passed = all(numerical_checks.values())
    scenario_goal_passed = scenario_checks["startup_goal_reached"]
    protection_passed = scenario_checks["protection_observation_passed"]
    physical_plausibility_passed = assessment.physical_plausibility_passed
    physical_gate_satisfied = bool(
        not physical_required or physical_plausibility_passed is True
    )
    performance_passed = performance_checks["wall_time_within_limit"]
    performance_gate_satisfied = bool(
        wall_limit_s is None or performance_passed is True
    )
    overall_passed = bool(
        numerical_passed
        and protection_passed
        and physical_gate_satisfied
        and performance_gate_satisfied
        and (scenario_goal_passed or not require_goal)
    )

    kpi_keys = (
        "first_band_time_s",
        "stable_time_s",
        "peak_absolute_error_k",
        "minimum_freeze_margin_k",
        "maximum_high_pressure_pa",
    )
    return {
        "schema_version": 1,
        "overall_passed": overall_passed,
        "numerical_conservation_passed": numerical_passed,
        "startup_goal_required": require_goal,
        "startup_goal_passed": scenario_goal_passed,
        "protection_passed": protection_passed,
        "physical_plausibility_passed": physical_plausibility_passed,
        "physical_plausibility_required": physical_required,
        "performance_passed": performance_passed,
        "checks": {
            "numerical_and_physical": numerical_checks,
            "scenario": scenario_checks,
            "physical_plausibility": physical_checks,
            "performance": performance_checks,
        },
        "run": {
            "preset_id": PresetId.R410A_MEG40_SYNTHETIC_V1.value,
            "scenario_id": ScenarioId.STARTUP_COOLDOWN.value,
            "requested_duration_s": requested_duration_s,
            "end_time_s": _finite_or_none(end_time_s),
            "wall_s": wall_s,
            "wall_limit_s": wall_limit_s,
            "method": diagnostics.method,
            "fallback_used": diagnostics.fallback_used,
            "function_evaluations": diagnostics.function_evaluations,
            "diagnostic_message": diagnostics.message,
            "event_codes": event_codes,
        },
        "diagnostics": {
            "mass_drift_fraction": _finite_or_none(
                diagnostics.mass_drift_fraction
            ),
            "maximum_saved_mass_drift_fraction": _finite_or_none(
                maximum_saved_mass_drift
            ),
            "energy_residual_fraction": _finite_or_none(
                diagnostics.energy_residual_fraction
            ),
            "configured_charge_error_fraction": _finite_or_none(
                diagnostics.configured_charge_error_fraction
            ),
            "maximum_pre_projection_mass_error_fraction": _finite_or_none(
                diagnostics.maximum_pre_projection_mass_error_fraction
            ),
            "maximum_pre_projection_energy_error_fraction": _finite_or_none(
                diagnostics.maximum_pre_projection_energy_error_fraction
            ),
            "maximum_projection_correction_norm": _finite_or_none(
                diagnostics.maximum_projection_correction_norm
            ),
        },
        "kpis": {
            key: _finite_or_none(result.summary.get(key)) for key in kpi_keys
        },
        "assessment": {
            "trajectory_level": assessment.trajectory_level,
            "goal_level": assessment.goal_level,
            "protection_level": assessment.protection_level,
            "numerical_quality_level": assessment.numerical_quality_level,
            "physical_plausibility_level": (
                assessment.physical_plausibility_level
            ),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="运行 R410A 启动场景的长时守恒与性能验收。"
    )
    parser.add_argument("--duration-s", type=float, default=3600.0)
    parser.add_argument("--output-period-s", type=float, default=2.0)
    parser.add_argument(
        "--precision",
        choices=tuple(PRECISION_SETTINGS),
        default="standard",
    )
    parser.add_argument(
        "--wall-limit-s",
        type=float,
        default=None,
        help="只判定性能，不会中止进程；硬超时由 PowerShell 包装脚本实施。",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument(
        "--allow-unmet-goal",
        action="store_true",
        help="仅用于数值诊断；仍报告启动目标失败，但不让其决定退出码。",
    )
    args = parser.parse_args()
    if args.duration_s <= 0.0:
        parser.error("--duration-s must be positive")
    if args.output_period_s <= 0.0:
        parser.error("--output-period-s must be positive")
    if args.wall_limit_s is not None and args.wall_limit_s <= 0.0:
        parser.error("--wall-limit-s must be positive")
    return args


def main() -> int:
    args = parse_args()
    config = load_preset(PresetId.R410A_MEG40_SYNTHETIC_V1)
    rtol, atol, max_step_s = PRECISION_SETTINGS[args.precision]
    config.solver.duration_s = args.duration_s
    config.solver.output_period_s = args.output_period_s
    config.solver.rtol = rtol
    config.solver.atol = atol
    config.solver.max_step_s = max_step_s

    started = perf_counter()
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always", RuntimeWarning)
        result = SimulationEngine().run(
            config,
            ScenarioSpec(
                id=ScenarioId.STARTUP_COOLDOWN,
                duration_s=args.duration_s,
                label=f"R410A V1 {args.duration_s:g} s {args.precision} acceptance",
            ),
        )
    wall_s = perf_counter() - started
    payload = evaluate_result(
        result,
        config,
        requested_duration_s=args.duration_s,
        wall_s=wall_s,
        wall_limit_s=args.wall_limit_s,
        require_goal=not args.allow_unmet_goal,
    )
    payload["run"]["precision"] = args.precision
    payload["run"]["rtol"] = rtol
    payload["run"]["atol"] = atol
    payload["run"]["max_step_s"] = max_step_s
    payload["run"]["runtime_warnings"] = [
        f"{item.category.__name__}: {item.message}" for item in caught_warnings
    ]

    rendered = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    print(rendered)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n", encoding="utf-8")
    return 0 if payload["overall_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
