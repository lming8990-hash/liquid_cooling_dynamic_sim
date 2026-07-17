"""Adversarial gates added by the first-principles review campaign."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from pydantic import ValidationError

import liquid_cooling_sim.engine as engine_module
from liquid_cooling_sim import (
    ScenarioId,
    ScenarioSpec,
    SimulationEngine,
    default_config,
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


def test_round_21_projection_and_initialization_are_independently_observable() -> None:
    config = default_config()
    config.solver.output_period_s = 1.0
    result = SimulationEngine().run(
        config,
        ScenarioSpec(id=ScenarioId.LOAD_STEP, duration_s=2.0, event_time_s=1.0),
    )

    assert result.diagnostics.success, result.diagnostics.message
    assert "initialization_not_steady" in {event.code for event in result.events}
    assert result.summary["initialization_steady"] is False
    assert result.diagnostics.maximum_pre_projection_mass_error_fraction >= 0.0
    assert result.diagnostics.maximum_pre_projection_energy_error_fraction >= 0.0
    assert result.diagnostics.maximum_projection_correction_norm >= 0.0
    assert {
        "pre_projection_mass_error_fraction",
        "pre_projection_energy_error_fraction",
        "projection_correction_norm",
        "state_derivative_scaled_inf_norm",
    }.issubset(result.time_series.columns)
