"""Adversarial gates added by the first-principles review campaign."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from pydantic import ValidationError

import liquid_cooling_sim.engine as engine_module
from liquid_cooling_sim import (
    PresetId,
    ScenarioId,
    ScenarioSpec,
    SimulationEngine,
    default_config,
    load_preset,
)
from liquid_cooling_sim.config import ControllerConfig, RefrigerantConfig


def test_round_11_running_pressure_anchors_must_be_inside_trip_envelope() -> None:
    with pytest.raises(ValidationError, match="protection envelope"):
        RefrigerantConfig(running_initial_low_pressure_pa=70_000.0)


def test_round_12_compressor_hysteresis_must_be_outside_deadband() -> None:
    with pytest.raises(ValidationError, match="outside the temperature deadband"):
        ControllerConfig(deadband_k=0.2, compressor_start_error_k=0.2)
    with pytest.raises(ValidationError, match="outside the temperature deadband"):
        ControllerConfig(deadband_k=0.2, compressor_stop_error_k=-0.1)


def test_round_13_default_duration_is_the_verified_180_second_demo() -> None:
    assert default_config().solver.duration_s == 180.0


def test_round_14_success_without_reaching_endpoint_retries_radau() -> None:
    calls: list[str] = []

    def fake_solve(fun, t_span, y0, *, method, **kwargs):
        calls.append(method)
        end = float(t_span[1])
        reported = float(t_span[0]) if method == "BDF" else end
        return SimpleNamespace(
            success=True,
            y=np.asarray(y0, dtype=float)[:, None],
            nfev=1,
            message="synthetic success",
            t=np.asarray([reported]),
        )

    config = default_config()
    with patch.object(engine_module, "solve_ivp", side_effect=fake_solve):
        result = SimulationEngine().run(
            config,
            ScenarioSpec(id=ScenarioId.STARTUP_COOLDOWN, duration_s=1.0),
        )

    assert result.diagnostics.success
    assert result.diagnostics.fallback_used
    assert calls == ["BDF", "Radau"]


@pytest.mark.parametrize(
    "malformation",
    ("nonfinite", "wrong_state_rows", "column_mismatch"),
)
def test_round_15_nonfinite_solver_state_is_not_accepted_as_success(
    malformation: str,
) -> None:
    def fake_solve(fun, t_span, y0, **kwargs):
        invalid = np.asarray(y0, dtype=float).copy()
        times = np.asarray([float(t_span[1])])
        states = invalid[:, None]
        if malformation == "nonfinite":
            states[0, 0] = np.nan
        elif malformation == "wrong_state_rows":
            states = states[:-1, :]
        else:
            states = np.column_stack((invalid, invalid))
        return SimpleNamespace(
            success=True,
            y=states,
            nfev=1,
            message="synthetic success",
            t=times,
        )

    with patch.object(engine_module, "solve_ivp", side_effect=fake_solve):
        result = SimulationEngine().run(
            default_config(),
            ScenarioSpec(id=ScenarioId.STARTUP_COOLDOWN, duration_s=1.0),
        )

    assert not result.diagnostics.success
    assert result.diagnostics.method == "BDF+Radau"
    assert "non-finite or malformed" in result.diagnostics.message


def test_round_16_rhs_failure_reports_last_evaluated_time() -> None:
    def fake_solve(fun, t_span, y0, **kwargs):
        failure_time = float(t_span[0]) + 0.6 * (float(t_span[1]) - float(t_span[0]))
        fun(failure_time, np.asarray(y0, dtype=float))
        raise RuntimeError("forced failure after RHS evaluation")

    with patch.object(engine_module, "solve_ivp", side_effect=fake_solve):
        result = SimulationEngine().run(
            default_config(),
            ScenarioSpec(id=ScenarioId.STARTUP_COOLDOWN, duration_s=1.0),
        )

    assert not result.diagnostics.success
    failure = next(event for event in result.events if event.code == "solver_failure")
    assert failure.time_s == pytest.approx(0.6)


def test_round_17_output_period_creates_the_requested_grid() -> None:
    config = default_config()
    config.controller.control_period_s = 0.05
    config.solver.output_period_s = 0.01
    config.solver.max_step_s = 0.01
    config.protection.enabled = False

    result = SimulationEngine().run(
        config,
        ScenarioSpec(id=ScenarioId.STARTUP_COOLDOWN, duration_s=0.1),
    )

    assert result.diagnostics.success, result.diagnostics.message
    assert result.time_series["time_s"].to_numpy() == pytest.approx(
        np.linspace(0.0, 0.1, 11)
    )


def test_round_18_successful_coolprop_path_does_not_use_fallback_rho_or_cp() -> None:
    results = []
    for density, cp in ((500.0, 1000.0), (2000.0, 8000.0)):
        config = default_config()
        config.coolant.fallback_density_kg_m3 = density
        config.coolant.fallback_cp_j_kg_k = cp
        config.solver.output_period_s = 0.05
        config.solver.max_step_s = 0.05
        config.protection.enabled = False
        results.append(
            SimulationEngine().run(
                config,
                ScenarioSpec(id=ScenarioId.STARTUP_COOLDOWN, duration_s=0.05),
            ).time_series
        )

    np.testing.assert_allclose(
        results[0].select_dtypes(include=[np.number]).to_numpy(),
        results[1].select_dtypes(include=[np.number]).to_numpy(),
        rtol=1.0e-10,
        atol=1.0e-10,
    )


def test_round_19_evaporator_heat_respects_direction_and_capacity() -> None:
    assert SimulationEngine._bounded_evaporator_zone_heats(
        -800.0,
        -200.0,
        5000.0,
        6000.0,
    ) == (-800.0, -200.0)
    bounded = SimulationEngine._bounded_evaporator_zone_heats(
        4000.0,
        2000.0,
        3000.0,
        5000.0,
    )
    assert sum(bounded) == pytest.approx(3000.0)
    assert bounded[0] / bounded[1] == pytest.approx(2.0)
    stopped_bounded = SimulationEngine._bounded_evaporator_zone_heats(
        40_000.0,
        4_000.0,
        0.0,
        6_000.0,
    )
    assert sum(stopped_bounded) == pytest.approx(6_000.0)
    assert stopped_bounded[0] / stopped_bounded[1] == pytest.approx(10.0)


def test_round_20_condenser_external_flow_parameter_changes_rejection() -> None:
    values = []
    for ratio in (0.5, 1.5):
        config = default_config()
        config.condenser.external_flow_ratio = ratio
        config.solver.output_period_s = 0.01
        config.solver.max_step_s = 0.01
        result = SimulationEngine().run(
            config,
            ScenarioSpec(id=ScenarioId.STARTUP_COOLDOWN, duration_s=0.01),
        )
        assert result.diagnostics.success, result.diagnostics.message
        values.append(float(result.time_series.iloc[0]["condenser_air_heat_w"]))
    assert values[1] > values[0]


def test_round_21_fixed_speed_load_step_uses_running_steady_initialization() -> None:
    config = default_config()
    config.compressor.minimum_speed_fraction = 1.0
    config.solver.output_period_s = 1.0
    result = SimulationEngine().run(
        config,
        ScenarioSpec(id=ScenarioId.LOAD_STEP, duration_s=2.0, event_time_s=1.0),
    )

    assert result.diagnostics.success, result.diagnostics.message
    event_codes = {event.code for event in result.events}
    assert "running_steady_state_initialized" in event_codes
    assert "initialization_not_steady" not in event_codes
    assert result.summary["steady_state_initialization_used"] is True
    assert result.summary["initialization_steady"] is True
    assert result.summary["scenario_event_compressor_running"] is True
    assert result.summary["scenario_event_compressor_mass_flow_kg_s"] > 0.0
    assert float(result.time_series.iloc[0]["compressor_speed_fraction"]) == pytest.approx(
        1.0,
        abs=2.0e-6,
    )
    assert result.diagnostics.maximum_pre_projection_mass_error_fraction >= 0.0
    assert result.diagnostics.maximum_pre_projection_energy_error_fraction >= 0.0
    assert result.diagnostics.maximum_projection_correction_norm >= 0.0
    assert {
        "pre_projection_mass_error_fraction",
        "pre_projection_energy_error_fraction",
        "projection_correction_norm",
        "state_derivative_scaled_inf_norm",
    }.issubset(result.time_series.columns)


def test_round_22_analytic_hold_cannot_skip_low_flow_trip_delay() -> None:
    config = load_preset(PresetId.R410A_MEG40_SYNTHETIC_V1)
    config.pump.system_resistance_pa_s2_m6 *= 4.0
    config.solver.output_period_s = 1.0
    event_time_s = 10.0

    result = SimulationEngine().run(
        config,
        ScenarioSpec(
            id=ScenarioId.LOAD_STEP,
            duration_s=11.0,
            event_time_s=event_time_s,
        ),
    )

    assert result.diagnostics.success, result.diagnostics.message
    assert result.summary["steady_state_initialization_used"] is True
    assert result.summary["analytic_steady_hold_used"] is False
    initial_flow_ratio = (
        float(result.time_series.iloc[0]["flow_m3_s"])
        / config.pump.nominal_flow_m3_s
    )
    assert initial_flow_ratio < config.protection.flow_trip_ratio

    low_flow_trips = [
        event for event in result.events if event.code == "low_flow_trip"
    ]
    safety_trips = [
        event for event in result.events if event.code == "safety_trip"
    ]
    assert len(low_flow_trips) == 1
    assert len(safety_trips) == 1
    assert low_flow_trips[0].time_s == pytest.approx(
        config.protection.flow_trip_delay_s
    )
    assert safety_trips[0].time_s == pytest.approx(
        config.protection.flow_trip_delay_s
    )
    assert safety_trips[0].time_s < event_time_s


@pytest.mark.parametrize(
    ("event_index", "event_code", "state_index", "result_column", "threshold"),
    (
        (0, "high_pressure_trip", 9, "high_pressure_pa", "high_pressure"),
        (1, "low_pressure_trip", 8, "low_pressure_pa", "low_pressure"),
        (
            2,
            "freeze_trip",
            2,
            "evaporator_wall_min_k",
            "freeze_temperature",
        ),
    ),
)
def test_round_23_subsample_zero_delay_safety_pulse_trips_at_solver_root(
    event_index: int,
    event_code: str,
    state_index: int,
    result_column: str,
    threshold: str,
) -> None:
    """A zero-delay excursion that clears by the next sample is not missable."""

    config = default_config()
    config.controller.control_period_s = 10.0
    config.controller.min_off_s = 0.0
    config.controller.min_on_s = 180.0
    config.solver.duration_s = 10.0
    config.solver.output_period_s = 10.0
    trip_time_s = 5.0
    calls: list[tuple[float, float]] = []
    threshold_value = {
        "high_pressure": config.refrigerant.high_pressure_trip_pa,
        "low_pressure": config.refrigerant.low_pressure_trip_pa,
        "freeze_temperature": config.coolant.freeze_point_k,
    }[threshold]

    def fake_solve(fun, t_span, y0, **kwargs):
        start, end = (float(value) for value in t_span)
        calls.append((start, end))
        initial = np.asarray(y0, dtype=float)
        solver_events = tuple(kwargs.get("events") or ())

        # Without continuous root functions this synthetic pulse has already
        # recovered by the 10 s control sample, reproducing the original miss.
        if start < trip_time_s < end and solver_events:
            root = initial.copy()
            root[state_index] = threshold_value
            assert solver_events[event_index](trip_time_s, root) == pytest.approx(0.0)
            t_events = [np.asarray([]) for _ in solver_events]
            y_events = [np.empty((0, initial.size)) for _ in solver_events]
            t_events[event_index] = np.asarray([trip_time_s])
            y_events[event_index] = root[None, :]
            return SimpleNamespace(
                success=True,
                status=1,
                y=np.empty((initial.size, 0)),
                y_events=y_events,
                t_events=t_events,
                nfev=3,
                message="A termination event occurred.",
                t=np.asarray([], dtype=float),
            )

        return SimpleNamespace(
            success=True,
            status=0,
            y=initial[:, None],
            y_events=[np.empty((0, initial.size)) for _ in solver_events],
            t_events=[np.asarray([]) for _ in solver_events],
            nfev=2,
            message="completed",
            t=np.asarray([end]),
        )

    with patch.object(engine_module, "solve_ivp", side_effect=fake_solve):
        result = SimulationEngine().run(
            config,
            ScenarioSpec(id=ScenarioId.STARTUP_COOLDOWN, duration_s=10.0),
        )

    assert result.diagnostics.success, result.diagnostics.message
    assert result.summary["completed"] is True
    assert calls == [(0.0, 10.0), (trip_time_s, 10.0)]
    assert not any(event.code == "solver_failure" for event in result.events)

    boundary_trip = next(event for event in result.events if event.code == event_code)
    safety_trip = next(event for event in result.events if event.code == "safety_trip")
    assert boundary_trip.time_s == pytest.approx(trip_time_s)
    assert safety_trip.time_s == pytest.approx(trip_time_s)

    root_row = result.time_series.loc[
        np.isclose(result.time_series["time_s"], trip_time_s)
    ].iloc[-1]
    assert bool(root_row["compressor_running"]) is False
    assert float(root_row[result_column]) == pytest.approx(threshold_value)
    assert float(result.time_series.iloc[-1]["time_s"]) == pytest.approx(10.0)
    assert bool(result.time_series.iloc[-1]["compressor_running"]) is False


def test_safety_root_at_interval_start_latches_once_without_zero_time_loop() -> None:
    config = default_config()
    config.controller.control_period_s = 1.0
    config.controller.min_off_s = 0.0
    config.solver.duration_s = 1.0
    config.solver.output_period_s = 1.0
    calls: list[tuple[float, float, bool]] = []

    def fake_solve(fun, t_span, y0, **kwargs):
        del fun
        start, end = (float(value) for value in t_span)
        initial = np.asarray(y0, dtype=float)
        solver_events = tuple(kwargs.get("events") or ())
        calls.append((start, end, bool(solver_events)))
        if solver_events:
            root = initial.copy()
            root[9] = config.refrigerant.high_pressure_trip_pa
            return SimpleNamespace(
                success=True,
                status=1,
                y=np.empty((initial.size, 0)),
                y_events=[
                    root[None, :],
                    np.empty((0, initial.size)),
                    np.empty((0, initial.size)),
                ],
                t_events=[np.asarray([start]), np.asarray([]), np.asarray([])],
                nfev=1,
                message="root at interval start",
                t=np.asarray([], dtype=float),
            )
        return SimpleNamespace(
            success=True,
            status=0,
            y=initial[:, None],
            y_events=[],
            t_events=[],
            nfev=1,
            message="completed",
            t=np.asarray([end]),
        )

    with patch.object(engine_module, "solve_ivp", side_effect=fake_solve):
        result = SimulationEngine().run(
            config,
            ScenarioSpec(id=ScenarioId.STARTUP_COOLDOWN, duration_s=1.0),
        )

    assert result.diagnostics.success, result.diagnostics.message
    assert result.summary["completed"] is True
    assert calls == [(0.0, 1.0, True), (0.0, 1.0, False)]
    assert len([event for event in result.events if event.code == "safety_trip"]) == 1
    assert len(
        [event for event in result.events if event.code == "high_pressure_trip"]
    ) == 1
    assert float(result.time_series.iloc[-1]["time_s"]) == pytest.approx(1.0)
    assert bool(result.time_series.iloc[-1]["compressor_running"]) is False
