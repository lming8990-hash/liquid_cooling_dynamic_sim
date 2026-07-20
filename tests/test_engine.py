import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from pydantic import ValidationError

import liquid_cooling_sim.engine as engine_module
from liquid_cooling_sim.components import CompressorModel, PumpModel, ValveModel
from liquid_cooling_sim.config import ScenarioId, default_config
from liquid_cooling_sim.engine import ScenarioSpec, SimulationEngine, SimulationResult
from liquid_cooling_sim.moving_boundary import MovingBoundaryModel
from liquid_cooling_sim.properties import (
    CoolantPropertyBackend,
    CoolPropRefrigerantBackend,
    PropertyError,
)


class _InitialStatePropertyFailureBackend:
    def saturation_temperature(self, pressure_pa: float, quality: float) -> float:
        raise PropertyError("initial-state property evaluation failed")

    def state_pq(self, pressure_pa: float, quality: float):
        raise PropertyError("initial-state property evaluation failed")

    def state_pt(self, pressure_pa: float, temperature_k: float):
        raise PropertyError("initial-state property evaluation failed")


class _PreRowStatePsFailureBackend:
    def __init__(self) -> None:
        self._delegate = CoolPropRefrigerantBackend("R134a")

    def __getattr__(self, name: str):
        return getattr(self._delegate, name)

    def state_ps(self, pressure_pa: float, entropy_j_kg_k: float):
        raise PropertyError("pre-row state_ps evaluation failed")


class EngineTests(unittest.TestCase):
    def test_signed_cycle_temperature_differences_preserve_negative_values(self) -> None:
        calculator = getattr(
            engine_module,
            "_signed_cycle_temperature_differences_k",
            None,
        )
        self.assertIsNotNone(
            calculator,
            "engine._signed_cycle_temperature_differences_k is missing",
        )

        superheat_k, subcool_k = calculator(
            suction_temperature_k=270.0,
            evaporating_dew_temperature_k=274.0,
            condenser_outlet_temperature_k=313.0,
            condensing_bubble_temperature_k=310.0,
        )

        self.assertEqual(superheat_k, -4.0)
        self.assertEqual(subcool_k, -3.0)

    @staticmethod
    def _successful_fake_solution(initial, nfev: int = 1, end: float = 1.0):
        values = np.asarray(initial, dtype=float)
        return SimpleNamespace(
            success=True,
            y=values[:, None],
            nfev=nfev,
            message="completed",
            t=np.asarray([end]),
        )

    def test_condenser_approach_monitor_ignores_off_cycle_and_deduplicates_events(self) -> None:
        monitor = engine_module._CondenserApproachMonitor(300.0, 1.0)

        self.assertIsNone(
            monitor.observe(
                0.0,
                compressor_running=False,
                compressor_mass_flow_kg_s=0.0,
                condenser_outlet_temperature_k=250.0,
            )
        )
        violation = monitor.observe(
            1.0,
            compressor_running=True,
            compressor_mass_flow_kg_s=0.01,
            condenser_outlet_temperature_k=300.5,
        )
        self.assertEqual(violation.code, "condenser_approach_violation")
        self.assertIsNone(
            monitor.observe(
                2.0,
                compressor_running=True,
                compressor_mass_flow_kg_s=0.01,
                condenser_outlet_temperature_k=300.4,
            )
        )
        recovery = monitor.observe(
            3.0,
            compressor_running=True,
            compressor_mass_flow_kg_s=0.01,
            condenser_outlet_temperature_k=302.0,
        )
        self.assertEqual(recovery.code, "condenser_approach_recovered")
        self.assertIsNone(
            monitor.observe(
                4.0,
                compressor_running=True,
                compressor_mass_flow_kg_s=0.01,
                condenser_outlet_temperature_k=302.0,
            )
        )

        summary = monitor.summary()
        self.assertAlmostEqual(
            float(summary["control_event_minimum_condenser_approach_k"]),
            0.4,
        )
        self.assertTrue(summary["condenser_approach_violation_recovered"])
        self.assertFalse(summary["condenser_approach_violation_active"])

    def assert_structured_initialization_failure(
        self,
        result: SimulationResult,
        expected_message: str,
    ) -> None:
        self.assertFalse(result.diagnostics.success)
        self.assertIn(expected_message, result.diagnostics.message)
        self.assertTrue(result.time_series.empty)
        self.assertIsInstance(result.summary, dict)
        self.assertEqual(result.summary.get("completed"), False)
        self.assertEqual(result.summary.get("rows"), 0.0)
        self.assertIs(result.summary.get("steady_state_initialization_used"), False)
        self.assertIs(result.summary.get("analytic_steady_hold_used"), False)
        self.assertEqual(result.summary.get("analytic_steady_hold_duration_s"), 0.0)
        self.assertEqual(len(result.events), 1)
        self.assertEqual(result.events[0].code, "solver_failure")
        self.assertEqual(result.events[0].severity, "error")
        self.assertIn(expected_message, result.events[0].message)
        self.assertEqual(result.diagnostics.method, "none")
        self.assertFalse(result.diagnostics.fallback_used)
        self.assertEqual(result.diagnostics.function_evaluations, 0)
        self.assertGreaterEqual(result.diagnostics.runtime_s, 0.0)
        self.assertEqual(result.diagnostics.mass_drift_fraction, 0.0)
        self.assertEqual(result.diagnostics.energy_residual_fraction, 0.0)
        self.assertIsInstance(
            result.diagnostics.configured_charge_error_fraction,
            float,
        )

    def test_invalid_refrigerant_returns_structured_failure_result(self) -> None:
        config = default_config()
        config.refrigerant.name = "NOT_A_REFRIGERANT"

        result = SimulationEngine().run(
            config,
            ScenarioSpec(id=ScenarioId.STARTUP_COOLDOWN, duration_s=1.0),
        )

        self.assert_structured_initialization_failure(
            result,
            "cannot initialize refrigerant 'NOT_A_REFRIGERANT'",
        )

    def test_invalid_coolant_returns_structured_failure_result(self) -> None:
        config = default_config()
        config.coolant.name = "NOT_A_COOLANT"

        result = SimulationEngine().run(
            config,
            ScenarioSpec(id=ScenarioId.STARTUP_COOLDOWN, duration_s=1.0),
        )

        self.assert_structured_initialization_failure(
            result,
            "cannot initialize coolant 'NOT_A_COOLANT'",
        )

    def test_effective_config_value_error_returns_structured_failure(self) -> None:
        with patch(
            "liquid_cooling_sim.engine.build_effective_config",
            side_effect=ValueError("invalid effective configuration"),
        ):
            result = SimulationEngine().run(
                default_config(),
                ScenarioSpec(id=ScenarioId.STARTUP_COOLDOWN, duration_s=1.0),
            )

        self.assert_structured_initialization_failure(
            result,
            "invalid effective configuration",
        )

    def test_unexpected_backend_constructor_value_error_propagates(self) -> None:
        for backend_name in (
            "CoolPropRefrigerantBackend",
            "CoolantPropertyBackend",
        ):
            with self.subTest(backend=backend_name):
                with patch(
                    f"liquid_cooling_sim.engine.{backend_name}",
                    side_effect=ValueError("unexpected constructor bug"),
                ):
                    with self.assertRaisesRegex(
                        ValueError,
                        "unexpected constructor bug",
                    ):
                        SimulationEngine().run(
                            default_config(),
                            ScenarioSpec(
                                id=ScenarioId.STARTUP_COOLDOWN,
                                duration_s=1.0,
                            ),
                        )

    def test_feasible_custom_charges_match_equalized_startup_inventory(self) -> None:
        for charge_kg in (0.8, 2.0):
            with self.subTest(charge_kg=charge_kg):
                config = default_config()
                config.refrigerant.charge_kg = charge_kg
                config.refrigerant.maximum_condenser_subcool_k = 100.0
                config.solver.output_period_s = 0.05
                config.solver.max_step_s = 0.05
                config.protection.enabled = False

                result = SimulationEngine().run(
                    config,
                    ScenarioSpec(id=ScenarioId.STARTUP_COOLDOWN, duration_s=0.05),
                )

                self.assertTrue(result.diagnostics.success, result.diagnostics.message)
                initial = result.time_series.iloc[0]
                relative_error = (
                    float(initial["refrigerant_mass_kg"]) - charge_kg
                ) / charge_kg
                self.assertLess(abs(relative_error), 2.0e-4)
                self.assertLess(
                    (
                        float(initial["high_pressure_pa"])
                        - float(initial["low_pressure_pa"])
                    )
                    / float(initial["low_pressure_pa"]),
                    0.01,
                )
                self.assertFalse(bool(initial["compressor_running"]))
                self.assertEqual(float(initial["compressor_speed_fraction"]), 0.0)
                self.assertTrue(bool(result.time_series.iloc[-1]["compressor_running"]))
                self.assertFalse(
                    any(event.code == "minimum_off_time" for event in result.events)
                )
                self.assertLess(
                    abs(
                        float(result.time_series.iloc[-1]["refrigerant_mass_kg"])
                        - float(initial["refrigerant_mass_kg"])
                    )
                    / charge_kg,
                    1.0e-6,
                )

    def test_custom_charges_without_running_equilibrium_fail_honestly(self) -> None:
        for charge_kg in (0.8, 2.0):
            with self.subTest(charge_kg=charge_kg):
                config = default_config()
                config.refrigerant.charge_kg = charge_kg
                config.solver.output_period_s = 0.05
                config.solver.max_step_s = 0.05
                config.protection.enabled = False

                result = SimulationEngine().run(
                    config,
                    ScenarioSpec(
                        id=ScenarioId.COMPRESSOR_LOCKOUT,
                        duration_s=0.05,
                        event_time_s=0.025,
                    ),
                )

                self.assertFalse(result.diagnostics.success)
                self.assertFalse(bool(result.summary["completed"]))
                self.assertIn(
                    "closed-loop running steady-state initialization did not converge",
                    result.diagnostics.message,
                )

    def test_infeasible_initial_charge_returns_structured_failure(self) -> None:
        config = default_config()
        config.refrigerant.charge_kg = 100.0

        result = SimulationEngine().run(
            config,
            ScenarioSpec(id=ScenarioId.STARTUP_COOLDOWN, duration_s=0.05),
        )

        self.assert_structured_initialization_failure(result, "requested charge 100 kg")
        self.assertIn("initial inventory is infeasible", result.diagnostics.message)

    def test_non_finite_charge_is_rejected_before_engine(self) -> None:
        config = default_config()
        with self.assertRaises(ValidationError):
            config.refrigerant.charge_kg = float("inf")

    def test_feasible_low_startup_charge_matches_sanitized_domain(self) -> None:
        config = default_config()
        config.refrigerant.charge_kg = 0.6
        config.solver.output_period_s = 0.01
        config.solver.max_step_s = 0.01
        config.protection.enabled = False

        result = SimulationEngine().run(
            config,
            ScenarioSpec(
                id=ScenarioId.STARTUP_COOLDOWN,
                duration_s=0.01,
                event_time_s=0.005,
            ),
        )

        self.assertTrue(result.diagnostics.success, result.diagnostics.message)
        self.assertEqual(len(result.time_series), 2)
        for mass_kg in result.time_series["refrigerant_mass_kg"]:
            self.assertLess(abs(float(mass_kg) - 0.6) / 0.6, 2.0e-4)
        initial = result.time_series.iloc[0]
        self.assertGreater(
            float(initial["high_pressure_pa"]),
            float(initial["low_pressure_pa"]),
        )
        self.assertLessEqual(
            float(initial["condenser_superheat_fraction"])
            + float(initial["condenser_two_phase_fraction"]),
            0.9998,
        )

    def test_feasible_high_charge_is_conserved_after_first_projection(self) -> None:
        config = default_config()
        config.refrigerant.charge_kg = 4.0
        config.refrigerant.maximum_condenser_subcool_k = 100.0
        config.solver.output_period_s = 0.01
        config.solver.max_step_s = 0.01
        config.protection.enabled = False

        result = SimulationEngine().run(
            config,
            ScenarioSpec(
                id=ScenarioId.STARTUP_COOLDOWN,
                duration_s=0.01,
                event_time_s=0.005,
            ),
        )

        self.assertTrue(result.diagnostics.success, result.diagnostics.message)
        self.assertEqual(len(result.time_series), 2)
        for mass_kg in result.time_series["refrigerant_mass_kg"]:
            self.assertLess(abs(float(mass_kg) - 4.0) / 4.0, 2.0e-4)
        self.assertLess(abs(result.diagnostics.mass_drift_fraction), 2.0e-4)
        self.assertLess(abs(result.diagnostics.energy_residual_fraction), 2.0e-3)

    def test_unmet_charge_projection_stops_without_completed_summary(self) -> None:
        config = default_config()
        config.refrigerant.charge_kg = 4.0
        config.refrigerant.maximum_condenser_subcool_k = 100.0
        config.solver.output_period_s = 0.1
        config.solver.max_step_s = 0.01
        config.protection.enabled = False

        with patch.object(
            SimulationEngine,
            "_project_charge",
            side_effect=lambda state, *args, **kwargs: state,
        ):
            result = SimulationEngine().run(
                config,
                ScenarioSpec(
                    id=ScenarioId.STARTUP_COOLDOWN,
                    duration_s=0.1,
                    event_time_s=0.05,
                ),
            )

        self.assertFalse(result.diagnostics.success)
        self.assertFalse(bool(result.summary["completed"]))
        self.assertIn("charge projection failed", result.diagnostics.message)
        self.assertTrue(any(event.code == "solver_failure" for event in result.events))

    def test_initial_state_property_error_returns_structured_failure(self) -> None:
        with patch.object(
            engine_module,
            "CoolPropRefrigerantBackend",
            return_value=_InitialStatePropertyFailureBackend(),
        ):
            try:
                result = SimulationEngine().run(
                    default_config(),
                    ScenarioSpec(id=ScenarioId.STARTUP_COOLDOWN, duration_s=0.05),
                )
            except PropertyError as exc:  # pragma: no cover - desired RED is an assertion
                self.fail(f"PropertyError escaped initialization: {exc}")

        self.assert_structured_initialization_failure(
            result,
            "initial-state property evaluation failed",
        )

    def test_pre_row_state_ps_error_has_no_future_scenario_event(self) -> None:
        with patch.object(
            engine_module,
            "CoolPropRefrigerantBackend",
            return_value=_PreRowStatePsFailureBackend(),
        ):
            result = SimulationEngine().run(
                default_config(),
                ScenarioSpec(
                    id=ScenarioId.LOAD_STEP,
                    duration_s=0.05,
                    event_time_s=0.025,
                ),
            )

        self.assert_structured_initialization_failure(
            result,
            "pre-row state_ps evaluation failed",
        )

    def test_short_run_uses_configured_charge_as_mass_invariant(self) -> None:
        config = default_config()
        config.solver.output_period_s = 0.25
        config.solver.max_step_s = 0.1
        config.protection.enabled = False

        result = SimulationEngine().run(
            config,
            ScenarioSpec(id=ScenarioId.LOAD_STEP, duration_s=1.0, event_time_s=0.5),
        )

        self.assertTrue(result.diagnostics.success, result.diagnostics.message)
        charge_kg = config.refrigerant.charge_kg
        initial_mass_kg = float(result.time_series.iloc[0]["refrigerant_mass_kg"])
        configured_error = (initial_mass_kg - charge_kg) / charge_kg
        self.assertLess(abs(configured_error), 2.0e-4)
        self.assertAlmostEqual(
            result.diagnostics.configured_charge_error_fraction,
            configured_error,
            delta=1.0e-12,
        )
        for _, row in result.time_series.iterrows():
            expected_drift = (float(row["refrigerant_mass_kg"]) - charge_kg) / charge_kg
            self.assertAlmostEqual(
                float(row["mass_drift_fraction"]),
                expected_drift,
                delta=1.0e-12,
            )
        self.assertLess(abs(result.diagnostics.mass_drift_fraction), 1.0e-4)
        self.assertLess(abs(result.diagnostics.energy_residual_fraction), 2.0e-3)
        self.assertLess(
            abs(float(result.time_series.iloc[1]["refrigerant_mass_kg"]) - initial_mass_kg)
            / charge_kg,
            1.0e-8,
        )

    def test_default_startup_and_running_initialization_regressions(self) -> None:
        scenarios = (
            ScenarioSpec(id=ScenarioId.STARTUP_COOLDOWN, duration_s=0.05),
            ScenarioSpec(id=ScenarioId.LOAD_STEP, duration_s=0.05, event_time_s=0.025),
        )
        for scenario in scenarios:
            with self.subTest(scenario=scenario.id):
                config = default_config()
                config.solver.output_period_s = 0.05
                config.solver.max_step_s = 0.05
                config.protection.enabled = False

                result = SimulationEngine().run(config, scenario)

                self.assertTrue(result.diagnostics.success, result.diagnostics.message)
                self.assertLess(
                    abs(result.diagnostics.configured_charge_error_fraction),
                    2.0e-4,
                )

    def test_saved_refrigerant_cycle_points_obey_connection_contract(self) -> None:
        config = default_config()
        config.solver.output_period_s = 0.1
        config.solver.max_step_s = 0.1
        config.protection.enabled = False

        result = SimulationEngine().run(
            config,
            ScenarioSpec(
                id=ScenarioId.LOAD_STEP,
                duration_s=0.2,
                event_time_s=0.1,
            ),
        )

        self.assertTrue(result.diagnostics.success, result.diagnostics.message)
        frame = result.time_series
        prefixes = (
            "compressor_suction",
            "compressor_discharge",
            "condenser_inlet",
            "condenser_outlet",
            "evaporator_inlet",
            "evaporator_outlet",
            "eev_inlet",
            "eev_outlet",
        )
        suffixes = (
            "temperature_k",
            "pressure_pa",
            "enthalpy_j_kg",
            "density_kg_m3",
        )
        point_columns = {
            f"{prefix}_{suffix}" for prefix in prefixes for suffix in suffixes
        }
        expected = point_columns | {
            "compressor_refrigerant_mass_flow_kg_s",
            "eev_refrigerant_mass_flow_kg_s",
            "compressor_path_active",
            "compressor_speed_target_fraction",
            "eev_outlet_vapor_quality",
        }
        self.assertTrue(expected.issubset(frame.columns))
        self.assertTrue(
            np.isfinite(frame[list(point_columns)].to_numpy(dtype=float)).all()
        )
        self.assertTrue(
            np.isfinite(
                frame[
                    [
                        "compressor_refrigerant_mass_flow_kg_s",
                        "eev_refrigerant_mass_flow_kg_s",
                    ]
                ].to_numpy(dtype=float)
            ).all()
        )
        quality = frame["eev_outlet_vapor_quality"].to_numpy(dtype=float)
        self.assertTrue((np.isfinite(quality) | np.isnan(quality)).all())
        for left, right in (
            ("compressor_suction", "evaporator_outlet"),
            ("compressor_discharge", "condenser_inlet"),
            ("condenser_outlet", "eev_inlet"),
            ("eev_outlet", "evaporator_inlet"),
        ):
            for suffix in suffixes:
                np.testing.assert_allclose(
                    frame[f"{left}_{suffix}"],
                    frame[f"{right}_{suffix}"],
                    rtol=0.0,
                    atol=0.0,
                )
        np.testing.assert_allclose(
            frame["eev_inlet_enthalpy_j_kg"],
            frame["eev_outlet_enthalpy_j_kg"],
            rtol=0.0,
            atol=1.0e-8,
        )
        self.assertTrue(
            (frame["eev_inlet_pressure_pa"] > frame["eev_outlet_pressure_pa"]).all()
        )
        self.assertTrue((frame["compressor_suction_density_kg_m3"] > 0.0).all())
        self.assertTrue((frame["compressor_discharge_density_kg_m3"] > 0.0).all())
        np.testing.assert_allclose(
            frame["superheat_k"],
            frame["compressor_suction_temperature_k"]
            - frame["evaporating_saturation_temperature_k"],
            rtol=0.0,
            atol=1.0e-12,
        )
        np.testing.assert_allclose(
            frame["subcool_k"],
            frame["condensing_saturation_temperature_k"]
            - frame["condenser_outlet_temperature_k"],
            rtol=0.0,
            atol=1.0e-12,
        )

    def test_summary_peak_and_iae_use_event_and_after_window(self) -> None:
        frame = pd.DataFrame(
            {
                "time_s": [0.0, 5.0, 10.0, 15.0, 20.0],
                "tank_temperature_k": [393.15, 393.15, 295.15, 294.15, 293.15],
                "freeze_margin_k": [20.0] * 5,
                "high_pressure_pa": [1_000_000.0] * 5,
            }
        )

        summary = SimulationEngine._summary(
            frame,
            [],
            default_config(),
            event_time_s=10.0,
        )

        self.assertEqual(summary["peak_absolute_error_k"], 2.0)
        self.assertEqual(summary["iae_k_s"], 10.0)

    def test_summary_event_window_interpolates_boundary_between_samples(self) -> None:
        frame = pd.DataFrame(
            {
                "time_s": [0.0, 10.0],
                "tank_temperature_k": [303.15, 293.15],
                "freeze_margin_k": [20.0, 20.0],
                "high_pressure_pa": [1_000_000.0, 1_000_000.0],
            }
        )

        summary = SimulationEngine._summary(
            frame,
            [],
            default_config(),
            event_time_s=5.0,
        )

        self.assertAlmostEqual(summary["peak_absolute_error_k"], 5.0)
        self.assertAlmostEqual(summary["iae_k_s"], 12.5)

    def test_summary_event_after_last_sample_returns_nan(self) -> None:
        frame = pd.DataFrame(
            {
                "time_s": [0.0, 10.0],
                "tank_temperature_k": [303.15, 293.15],
                "freeze_margin_k": [20.0, 20.0],
                "high_pressure_pa": [1_000_000.0, 1_000_000.0],
            }
        )

        summary = SimulationEngine._summary(
            frame,
            [],
            default_config(),
            event_time_s=11.0,
        )

        self.assertTrue(pd.isna(summary["peak_absolute_error_k"]))
        self.assertTrue(pd.isna(summary["iae_k_s"]))

    def test_effective_config_applies_low_flow_overrides_without_mutating_base(self) -> None:
        config = default_config()
        config.solver.duration_s = 600.0
        original_setpoint_k = config.tank.setpoint_k
        original_protection_enabled = config.protection.enabled
        original_duration_s = config.solver.duration_s
        scenario = ScenarioSpec(
            id=ScenarioId.LOW_FLOW_FREEZE,
            duration_s=17.0,
            setpoint_k=251.15,
            protection_enabled=False,
        )

        helper = getattr(engine_module, "build_effective_config", None)
        self.assertIsNotNone(helper, "engine.build_effective_config is missing")
        effective = helper(config, scenario)

        self.assertIsNot(effective, config)
        self.assertIsNot(effective.tank, config.tank)
        self.assertEqual(effective.solver.duration_s, 17.0)
        self.assertEqual(effective.tank.setpoint_k, 251.15)
        self.assertFalse(effective.protection.enabled)
        self.assertEqual(config.solver.duration_s, original_duration_s)
        self.assertEqual(config.tank.setpoint_k, original_setpoint_k)
        self.assertEqual(config.protection.enabled, original_protection_enabled)

    def test_public_run_interface_returns_reproducible_result(self) -> None:
        config = default_config()
        config.solver.duration_s = 20.0
        config.solver.output_period_s = 2.0
        config.solver.max_step_s = 1.0
        config.controller.min_off_s = 0.0
        config.controller.min_on_s = 0.0
        config.protection.enabled = False

        result = SimulationEngine().run(
            config,
            ScenarioSpec(id=ScenarioId.STARTUP_COOLDOWN, duration_s=20.0),
        )

        self.assertIsInstance(result, SimulationResult)
        self.assertTrue(result.diagnostics.success, result.diagnostics.message)
        self.assertAlmostEqual(result.time_series["time_s"].iloc[-1], 20.0)
        self.assertTrue(
            {
                "tank_temperature_k",
                "load_temperature_k",
                "flow_m3_s",
                "low_pressure_pa",
                "high_pressure_pa",
                "compressor_running",
                "compressor_request",
                "compressor_request_blocked",
                "compressor_lockout_remaining_s",
                "refrigerant_mass_kg",
                "mass_drift_fraction",
            }.issubset(result.time_series.columns)
        )
        self.assertLess(abs(result.diagnostics.mass_drift_fraction), 1.0e-4)
        self.assertLess(abs(result.diagnostics.energy_residual_fraction), 2.0e-3)
        self.assertEqual(result.diagnostics.method, "BDF")
        initial = result.time_series.iloc[0]
        self.assertLess(
            (initial["high_pressure_pa"] - initial["low_pressure_pa"])
            / initial["low_pressure_pa"],
            0.01,
        )
        self.assertLess(abs(result.diagnostics.configured_charge_error_fraction), 2.0e-3)

    def test_engine_uses_combined_moving_boundary_evaluation(self) -> None:
        config = default_config()
        config.solver.output_period_s = 1.0
        config.solver.max_step_s = 1.0
        config.controller.min_off_s = 0.0
        config.controller.min_on_s = 0.0
        config.protection.enabled = False
        evaluate = getattr(MovingBoundaryModel, "evaluate", None)
        self.assertIsNotNone(evaluate, "MovingBoundaryModel.evaluate is missing")
        evaluate_calls = 0

        def counted_evaluate(model, *args, **kwargs):
            nonlocal evaluate_calls
            evaluate_calls += 1
            return evaluate(model, *args, **kwargs)

        with (
            patch.object(MovingBoundaryModel, "evaluate", new=counted_evaluate),
            patch.object(
                MovingBoundaryModel,
                "derivative",
                side_effect=AssertionError("legacy derivative path used by engine"),
            ),
            patch.object(
                MovingBoundaryModel,
                "balance_residuals",
                side_effect=AssertionError("legacy residual path used by engine"),
            ),
        ):
            result = SimulationEngine().run(
                config,
                ScenarioSpec(id=ScenarioId.STARTUP_COOLDOWN, duration_s=1.0),
            )

        self.assertGreater(evaluate_calls, 0)
        self.assertTrue(result.diagnostics.success, result.diagnostics.message)
        self.assertLess(abs(result.diagnostics.mass_drift_fraction), 1.0e-4)
        self.assertLess(abs(result.diagnostics.energy_residual_fraction), 2.0e-3)

    def test_non_startup_scenario_uses_running_topology_initialization(self) -> None:
        config = default_config()
        config.solver.output_period_s = 1.0
        config.controller.min_on_s = 0.0
        config.controller.min_off_s = 0.0
        config.protection.enabled = False

        result = SimulationEngine().run(
            config,
            ScenarioSpec(id=ScenarioId.LOAD_STEP, duration_s=1.0, event_time_s=0.5),
        )

        initial = result.time_series.iloc[0]
        self.assertAlmostEqual(initial["tank_temperature_k"], config.tank.setpoint_k, places=6)
        self.assertTrue(bool(initial["compressor_running"]))
        self.assertGreaterEqual(
            initial["compressor_speed_fraction"],
            config.compressor.minimum_speed_fraction,
        )
        self.assertLess(initial["compressor_speed_fraction"], 1.0)

    def test_stopped_cycle_equalization_conductance_reduces_pressure_gap(self) -> None:
        def pressure_gap_rate(conductance: float) -> float:
            config = default_config()
            config.refrigerant.equalization_conductance_kg_s_pa = conductance
            config.valves.eev_flow_coefficient = 1.0e-12
            config.valves.hot_gas_flow_coefficient = 0.0
            engine = SimulationEngine()
            refrigerant = CoolPropRefrigerantBackend(config.refrigerant.name)
            coolant = CoolantPropertyBackend(config.coolant.name)
            moving = MovingBoundaryModel(config, refrigerant)
            state = engine._initial_state(
                config,
                moving,
                running=False,
                coolant=coolant,
            )
            state = replace(
                state,
                low_pressure_pa=300_000.0,
                high_pressure_pa=1_100_000.0,
            )
            coolant_mass_kg = (
                coolant.state_tp(
                    state.tank_temperature_k,
                    config.coolant.reference_pressure_pa,
                ).density_kg_m3
                * config.tank.volume_m3
            )
            observed = engine._physics(
                0.0,
                state.as_array(),
                engine_module._RuntimeCommand(
                    engine_module.ActuatorTargets(
                        state.eev_opening,
                        0.0,
                        0.0,
                        False,
                        0.0,
                    ),
                    False,
                    0.0,
                    (),
                ),
                config,
                ScenarioSpec(
                    id=ScenarioId.STARTUP_COOLDOWN,
                    duration_s=1.0,
                ),
                1.0,
                moving,
                coolant,
                refrigerant,
                PumpModel(config.pump),
                CompressorModel(config.compressor),
                ValveModel(
                    config.valves.eev_flow_coefficient,
                    config.valves.leakage_fraction,
                ),
                ValveModel(config.valves.hot_gas_flow_coefficient, 0.0),
                coolant_mass_kg,
            )
            self.assertAlmostEqual(
                observed.pressure_equalization_mass_flow_kg_s,
                min(conductance * 800_000.0, 0.05),
            )
            return float(observed.derivative[9] - observed.derivative[8])

        without_equalization = pressure_gap_rate(0.0)
        with_equalization = pressure_gap_rate(2.0e-9)

        self.assertLess(with_equalization, without_equalization)

    def test_load_step_scenarios_apply_and_record_load_excitation(self) -> None:
        for scenario_id in (
            ScenarioId.LOAD_STEP,
            ScenarioId.TANK_SWEEP,
            ScenarioId.PID_COMPARE,
        ):
            config = default_config()
            config.solver.output_period_s = 1.0
            result = SimulationEngine().run(
                config,
                ScenarioSpec(id=scenario_id, duration_s=3.0, event_time_s=2.0),
            )

            before = result.time_series.loc[
                result.time_series["time_s"] < 2.0,
                "load_power_w",
            ]
            after = result.time_series.loc[
                result.time_series["time_s"] >= 2.0,
                "load_power_w",
            ]
            self.assertTrue((before == 2000.0).all())
            self.assertTrue((after == 4000.0).all())
            excitation_events = [
                event for event in result.events if event.code == "load_step"
            ]
            self.assertEqual(len(excitation_events), 1)
            self.assertEqual(excitation_events[0].time_s, 2.0)
            self.assertEqual(excitation_events[0].severity, "info")

    def test_disturbance_scenarios_start_from_running_closed_loop_equilibrium(self) -> None:
        for scenario_id in (
            ScenarioId.LOAD_STEP,
            ScenarioId.TANK_SWEEP,
            ScenarioId.COMPRESSOR_LOCKOUT,
            ScenarioId.PID_COMPARE,
            ScenarioId.LOW_FLOW_FREEZE,
        ):
            with self.subTest(scenario=scenario_id):
                config = default_config()
                config.solver.output_period_s = 1.0
                result = SimulationEngine().run(
                    config,
                    ScenarioSpec(
                        id=scenario_id,
                        duration_s=2.0,
                        event_time_s=1.0,
                    ),
                )

                self.assertTrue(result.diagnostics.success, result.diagnostics.message)
                self.assertTrue(result.summary["steady_state_initialization_used"])
                self.assertTrue(result.summary["initialization_steady"])
                if scenario_id == ScenarioId.COMPRESSOR_LOCKOUT:
                    self.assertTrue(
                        bool(result.time_series.iloc[0]["compressor_running"])
                    )
                    self.assertGreater(
                        float(
                            result.time_series.iloc[0][
                                "compressor_refrigerant_mass_flow_kg_s"
                            ]
                        ),
                        0.0,
                    )
                    self.assertTrue(
                        {
                            "compressor_request",
                            "compressor_running",
                            "compressor_lockout_remaining_s",
                        }.issubset(result.time_series.columns)
                    )
                else:
                    self.assertTrue(result.summary["scenario_event_compressor_running"])
                    self.assertGreater(
                        float(
                            result.summary[
                                "scenario_event_compressor_mass_flow_kg_s"
                            ]
                        ),
                        0.0,
                    )
                self.assertNotIn(
                    "initialization_not_steady",
                    {event.code for event in result.events},
                )
                baseline = result.time_series[
                    result.time_series["time_s"] < 1.0
                ]
                self.assertTrue(bool(baseline["compressor_running"].all()))
                self.assertLess(
                    float(
                        (
                            baseline["tank_temperature_k"]
                            - config.tank.setpoint_k
                        ).abs().max()
                    ),
                    2.0e-2,
                )

    def test_startup_keeps_warm_equalized_nonsteady_initialization(self) -> None:
        config = default_config()
        result = SimulationEngine().run(
            config,
            ScenarioSpec(
                id=ScenarioId.STARTUP_COOLDOWN,
                duration_s=0.1,
                event_time_s=0.05,
            ),
        )

        self.assertTrue(result.diagnostics.success, result.diagnostics.message)
        self.assertFalse(result.summary["steady_state_initialization_used"])

    def test_lockout_injected_request_exercises_minimum_times_for_all_multipliers(self) -> None:
        request_traces: list[tuple[bool, ...]] = []
        running_traces: list[tuple[bool, ...]] = []
        for multiplier in (0.5, 1.0, 2.0):
            with self.subTest(multiplier=multiplier):
                config = default_config()
                config.solver.output_period_s = 1.0
                config.controller.min_on_s = 8.0
                config.controller.min_off_s = 3.0
                result = SimulationEngine().run(
                    config,
                    ScenarioSpec(
                        id=ScenarioId.COMPRESSOR_LOCKOUT,
                        duration_s=18.0,
                        event_time_s=9.0,
                        minimum_time_multiplier=multiplier,
                    ),
                )

                self.assertTrue(result.diagnostics.success, result.diagnostics.message)
                self.assertTrue(result.summary["compressor_lockout_request_injected"])
                self.assertEqual(
                    len(
                        [
                            event
                            for event in result.events
                            if event.code
                            == "compressor_lockout_request_schedule"
                        ]
                    ),
                    1,
                )
                request_trace = tuple(
                    bool(value)
                    for value in result.time_series["compressor_request"]
                )
                running_trace = tuple(
                    bool(value)
                    for value in result.time_series["compressor_running"]
                )
                request_traces.append(request_trace)
                running_traces.append(running_trace)
                blocked = bool(
                    result.time_series["compressor_request_blocked"].any()
                )
                maximum_lock_s = float(
                    result.time_series[
                        "compressor_lockout_remaining_s"
                    ].max()
                )
                if multiplier >= 1.0:
                    self.assertTrue(blocked)
                    self.assertGreater(maximum_lock_s, 0.0)

                changes = [
                    event
                    for event in result.events
                    if event.code in {"normal_start", "normal_stop"}
                ]
                for previous, current in zip(changes, changes[1:]):
                    elapsed_s = current.time_s - previous.time_s
                    required_s = (
                        config.controller.min_off_s * multiplier
                        if previous.code == "normal_stop"
                        else config.controller.min_on_s * multiplier
                    )
                    self.assertGreaterEqual(elapsed_s + 1.0e-9, required_s)

        self.assertTrue(all(trace == request_traces[0] for trace in request_traces))
        self.assertGreater(len(set(running_traces)), 1)

    def test_one_time_steps_split_with_one_control_advance_and_final_safety_probe(self) -> None:
        for scenario_id in (ScenarioId.LOAD_STEP, ScenarioId.LOW_FLOW_FREEZE):
            with self.subTest(scenario=scenario_id):
                config = default_config()
                config.compressor.minimum_speed_fraction = 0.1
                config.controller.control_period_s = 1.0
                config.solver.output_period_s = 1.0
                spans: list[tuple[float, float]] = []
                endpoint_rhs: list[tuple[np.ndarray, np.ndarray]] = []
                protection_updates = 0
                protection_dts: list[float] = []
                original_protection_update = engine_module.ProtectionMonitor.update

                def fake_solve(fun, t_span, y0, **kwargs):
                    spans.append(tuple(float(value) for value in t_span))
                    endpoint_rhs.append(
                        (
                            fun(float(t_span[0]), np.asarray(y0, dtype=float)),
                            fun(float(t_span[1]), np.asarray(y0, dtype=float)),
                        )
                    )
                    return self._successful_fake_solution(y0, end=float(t_span[1]))

                def counted_protection_update(monitor, *args, **kwargs):
                    nonlocal protection_updates
                    protection_updates += 1
                    protection_dts.append(float(kwargs.get("dt_s", args[-1])))
                    return original_protection_update(monitor, *args, **kwargs)

                with (
                    patch.object(engine_module, "solve_ivp", side_effect=fake_solve),
                    patch.object(
                        engine_module.ProtectionMonitor,
                        "update",
                        new=counted_protection_update,
                    ),
                ):
                    result = SimulationEngine().run(
                        config,
                        ScenarioSpec(
                            id=scenario_id,
                            duration_s=1.0,
                            event_time_s=0.35,
                        ),
                    )

                self.assertTrue(result.diagnostics.success, result.diagnostics.message)
                self.assertEqual(spans, [(0.0, 0.35), (0.35, 1.0)])
                self.assertTrue(all(start < end for start, end in spans))
                self.assertEqual(protection_updates, 2)
                self.assertEqual(protection_dts, [0.0, 1.0])
                event_code = (
                    "flow_resistance_step"
                    if scenario_id == ScenarioId.LOW_FLOW_FREEZE
                    else "load_step"
                )
                excitation = [event for event in result.events if event.code == event_code]
                self.assertEqual(len(excitation), 1)
                self.assertEqual(excitation[0].time_s, 0.35)
                self.assertFalse(
                    np.isclose(
                        result.time_series["time_s"].to_numpy(dtype=float),
                        0.35,
                        rtol=0.0,
                        atol=1.0e-12,
                    ).any()
                )
                if scenario_id == ScenarioId.LOAD_STEP:
                    self.assertIn(
                        "scenario_event_compressor_running", result.summary
                    )
                    self.assertIn(
                        "scenario_event_compressor_mass_flow_kg_s", result.summary
                    )
                    pre_event_endpoint = endpoint_rhs[0][1]
                    post_event_start = endpoint_rhs[1][0]
                    self.assertAlmostEqual(
                        float(post_event_start[-2] - pre_event_endpoint[-2]),
                        config.load.rated_power_w
                        * (1.0 - ScenarioSpec(id=scenario_id).load_start_fraction),
                    )
                else:
                    pre_event_endpoint = endpoint_rhs[0][1]
                    post_event_start = endpoint_rhs[1][0]
                    self.assertNotEqual(
                        float(pre_event_endpoint[7]),
                        float(post_event_start[7]),
                    )

    def test_control_endpoint_event_is_saved_when_output_grid_does_not_align(self) -> None:
        config = default_config()
        config.compressor.minimum_speed_fraction = 0.1
        config.controller.control_period_s = 1.0
        config.solver.output_period_s = 0.7
        config.solver.max_step_s = 0.2
        config.protection.enabled = False

        result = SimulationEngine().run(
            config,
            ScenarioSpec(
                id=ScenarioId.LOAD_STEP,
                duration_s=2.0,
                event_time_s=1.0,
            ),
        )

        self.assertTrue(result.diagnostics.success, result.diagnostics.message)
        event_rows = np.isclose(
            result.time_series["time_s"].to_numpy(dtype=float),
            1.0,
            rtol=0.0,
            atol=1.0e-12,
        )
        self.assertEqual(int(event_rows.sum()), 1)

    def test_mid_control_event_on_output_grid_is_kept_out_of_time_series(self) -> None:
        config = default_config()
        config.compressor.minimum_speed_fraction = 0.1
        config.controller.control_period_s = 1.0
        config.solver.output_period_s = 0.5
        config.solver.max_step_s = 0.2
        config.protection.enabled = False

        result = SimulationEngine().run(
            config,
            ScenarioSpec(
                id=ScenarioId.LOAD_STEP,
                duration_s=1.0,
                event_time_s=0.5,
            ),
        )

        self.assertTrue(result.diagnostics.success, result.diagnostics.message)
        event_rows = np.isclose(
            result.time_series["time_s"].to_numpy(dtype=float),
            0.5,
            rtol=0.0,
            atol=1.0e-12,
        )
        self.assertFalse(event_rows.any())
        self.assertIn("scenario_event_compressor_running", result.summary)
        self.assertIn("scenario_event_compressor_mass_flow_kg_s", result.summary)

    def test_bdf_failure_then_radau_success_preserves_both_attempts(self) -> None:
        config = default_config()
        config.compressor.minimum_speed_fraction = 0.1
        config.controller.control_period_s = 1.0
        config.solver.output_period_s = 1.0
        calls: list[str] = []

        def fake_solve(fun, t_span, y0, *, method, **kwargs):
            calls.append(method)
            if method == "BDF":
                return SimpleNamespace(
                    success=False,
                    y=np.empty((len(y0), 0)),
                    nfev=3,
                    message="BDF rejected the step",
                    t=np.asarray([], dtype=float),
                )
            return self._successful_fake_solution(y0, nfev=5)

        with patch.object(engine_module, "solve_ivp", side_effect=fake_solve):
            result = SimulationEngine().run(
                config,
                ScenarioSpec(id=ScenarioId.STARTUP_COOLDOWN, duration_s=1.0),
            )

        self.assertTrue(result.diagnostics.success, result.diagnostics.message)
        self.assertEqual(calls, ["BDF", "Radau"])
        self.assertTrue(result.diagnostics.fallback_used)
        self.assertEqual(result.diagnostics.method, "BDF+Radau")
        self.assertEqual(result.diagnostics.function_evaluations, 8)

    def test_missing_solve_ivp_is_structured_failure_without_third_integrator(self) -> None:
        config = default_config()
        config.controller.control_period_s = 1.0
        config.solver.output_period_s = 1.0

        with patch.object(engine_module, "solve_ivp", None):
            result = SimulationEngine().run(
                config,
                ScenarioSpec(id=ScenarioId.STARTUP_COOLDOWN, duration_s=1.0),
            )

        self.assertFalse(result.diagnostics.success)
        self.assertFalse(bool(result.summary["completed"]))
        self.assertEqual(result.diagnostics.method, "none")
        self.assertFalse(result.diagnostics.fallback_used)
        self.assertEqual(result.diagnostics.function_evaluations, 0)
        self.assertNotIn("RK4", result.diagnostics.message)
        self.assertIn("solve_ivp is unavailable", result.diagnostics.message)
        failures = [event for event in result.events if event.code == "solver_failure"]
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0].time_s, 0.0)

    def test_double_solver_failure_before_future_event_is_incomplete_and_honest(self) -> None:
        config = default_config()
        config.compressor.minimum_speed_fraction = 0.1
        config.controller.control_period_s = 1.0
        config.solver.output_period_s = 1.0
        calls: list[tuple[str, tuple[float, float]]] = []

        def fake_solve(fun, t_span, y0, *, method, **kwargs):
            calls.append((method, tuple(float(value) for value in t_span)))
            return SimpleNamespace(
                success=False,
                y=np.empty((len(y0), 0)),
                nfev=4 if method == "BDF" else 6,
                message=f"{method} deliberate failure",
                t=np.asarray([0.2]),
            )

        with patch.object(engine_module, "solve_ivp", side_effect=fake_solve):
            result = SimulationEngine().run(
                config,
                ScenarioSpec(
                    id=ScenarioId.LOAD_STEP,
                    duration_s=1.0,
                    event_time_s=0.8,
                ),
            )

        self.assertEqual(
            calls,
            [("BDF", (0.0, 0.8)), ("Radau", (0.0, 0.8))],
        )
        self.assertFalse(result.diagnostics.success)
        self.assertFalse(bool(result.summary["completed"]))
        self.assertTrue(result.diagnostics.fallback_used)
        self.assertEqual(result.diagnostics.method, "BDF+Radau")
        self.assertEqual(result.diagnostics.function_evaluations, 10)
        self.assertIn("BDF deliberate failure", result.diagnostics.message)
        self.assertIn("Radau deliberate failure", result.diagnostics.message)
        failures = [event for event in result.events if event.code == "solver_failure"]
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0].time_s, 0.2)
        self.assertFalse(any(event.code == "load_step" for event in result.events))

    def test_event_reached_before_post_event_double_failure_is_retained(self) -> None:
        config = default_config()
        config.compressor.minimum_speed_fraction = 0.1
        config.controller.control_period_s = 1.0
        config.solver.output_period_s = 1.0
        calls: list[tuple[str, tuple[float, float]]] = []

        def fake_solve(fun, t_span, y0, *, method, **kwargs):
            span = tuple(float(value) for value in t_span)
            calls.append((method, span))
            if span == (0.0, 0.35):
                return self._successful_fake_solution(
                    y0,
                    nfev=2,
                    end=float(t_span[1]),
                )
            return SimpleNamespace(
                success=False,
                y=np.empty((len(y0), 0)),
                nfev=3,
                message=f"{method} post-event failure",
                t=np.asarray([0.35]),
            )

        with patch.object(engine_module, "solve_ivp", side_effect=fake_solve):
            result = SimulationEngine().run(
                config,
                ScenarioSpec(
                    id=ScenarioId.LOAD_STEP,
                    duration_s=1.0,
                    event_time_s=0.35,
                ),
            )

        self.assertEqual(
            calls,
            [
                ("BDF", (0.0, 0.35)),
                ("BDF", (0.35, 1.0)),
                ("Radau", (0.35, 1.0)),
            ],
        )
        self.assertFalse(result.diagnostics.success)
        self.assertFalse(bool(result.summary["completed"]))
        self.assertEqual(len([event for event in result.events if event.code == "load_step"]), 1)
        self.assertEqual(
            len([event for event in result.events if event.code == "solver_failure"]),
            1,
        )

    def test_event_edge_times_have_no_duplicate_or_zero_length_solver_calls(self) -> None:
        cases = ((0.0, 1), (1.0, 1), (2.0, 1), (3.0, 0))
        for event_time_s, expected_events in cases:
            with self.subTest(event_time_s=event_time_s):
                config = default_config()
                config.compressor.minimum_speed_fraction = 0.1
                config.controller.control_period_s = 1.0
                config.solver.output_period_s = 1.0
                spans: list[tuple[float, float]] = []

                def fake_solve(fun, t_span, y0, **kwargs):
                    spans.append(tuple(float(value) for value in t_span))
                    return self._successful_fake_solution(y0, end=float(t_span[1]))

                with patch.object(engine_module, "solve_ivp", side_effect=fake_solve):
                    result = SimulationEngine().run(
                        config,
                        ScenarioSpec(
                            id=ScenarioId.LOAD_STEP,
                            duration_s=2.0,
                            event_time_s=event_time_s,
                        ),
                    )

                self.assertTrue(result.diagnostics.success, result.diagnostics.message)
                self.assertEqual(spans, [(0.0, 1.0), (1.0, 2.0)])
                self.assertTrue(all(start < end for start, end in spans))
                self.assertEqual(
                    len([event for event in result.events if event.code == "load_step"]),
                    expected_events,
                )

    def test_event_just_beyond_duration_is_strictly_not_recorded(self) -> None:
        config = default_config()
        config.controller.control_period_s = 1.0
        config.solver.output_period_s = 1.0
        spans: list[tuple[float, float]] = []

        def fake_solve(fun, t_span, y0, **kwargs):
            spans.append(tuple(float(value) for value in t_span))
            return self._successful_fake_solution(y0, end=float(t_span[1]))

        with patch.object(engine_module, "solve_ivp", side_effect=fake_solve):
            result = SimulationEngine().run(
                config,
                ScenarioSpec(
                    id=ScenarioId.LOAD_STEP,
                    duration_s=1.0,
                    event_time_s=1.0 + 5.0e-13,
                ),
            )

        self.assertTrue(result.diagnostics.success, result.diagnostics.message)
        self.assertTrue(bool(result.summary["completed"]))
        self.assertEqual(spans, [(0.0, 1.0)])
        self.assertFalse(any(event.code == "load_step" for event in result.events))

    def test_event_near_accumulated_control_boundary_has_no_near_zero_span(self) -> None:
        config = default_config()
        config.compressor.minimum_speed_fraction = 0.1
        config.controller.control_period_s = 0.1
        config.solver.output_period_s = 0.1
        spans: list[tuple[float, float]] = []

        def fake_solve(fun, t_span, y0, **kwargs):
            spans.append(tuple(float(value) for value in t_span))
            return self._successful_fake_solution(y0, end=float(t_span[1]))

        with patch.object(engine_module, "solve_ivp", side_effect=fake_solve):
            result = SimulationEngine().run(
                config,
                ScenarioSpec(
                    id=ScenarioId.LOAD_STEP,
                    duration_s=0.5,
                    event_time_s=0.3,
                ),
            )

        self.assertTrue(result.diagnostics.success, result.diagnostics.message)
        self.assertEqual(len(spans), 5)
        self.assertTrue(all(end - start > 1.0e-9 for start, end in spans))
        self.assertAlmostEqual(spans[0][0], 0.0)
        self.assertAlmostEqual(spans[-1][1], 0.5)
        self.assertEqual(
            len([event for event in result.events if event.code == "load_step"]),
            1,
        )

    def test_larger_tank_reduces_short_term_temperature_slew(self) -> None:
        def slew(multiplier: float) -> float:
            config = default_config()
            config.solver.output_period_s = 0.1
            config.solver.max_step_s = 0.01
            config.protection.enabled = False
            result = SimulationEngine().run(
                config,
                ScenarioSpec(
                    id=ScenarioId.STARTUP_COOLDOWN,
                    duration_s=0.1,
                    tank_volume_multiplier=multiplier,
                ),
            )
            self.assertTrue(result.diagnostics.success, result.diagnostics.message)
            return abs(
                float(result.time_series.iloc[-1]["tank_temperature_k"])
                - float(result.time_series.iloc[0]["tank_temperature_k"])
            )

        self.assertLess(slew(4.0), slew(0.5))

    def test_key_kpis_are_stable_when_solver_tolerances_are_tightened(self) -> None:
        config = default_config()
        config.solver.output_period_s = 1.0
        baseline = SimulationEngine().run(
            config,
            ScenarioSpec(id=ScenarioId.LOAD_STEP, duration_s=8.0, event_time_s=4.0),
        )
        strict = config.model_copy(deep=True)
        strict.solver.rtol = config.solver.rtol / 10.0
        strict.solver.atol = config.solver.atol / 10.0
        strict.solver.max_step_s = config.solver.max_step_s / 2.0
        refined = SimulationEngine().run(
            strict,
            ScenarioSpec(id=ScenarioId.LOAD_STEP, duration_s=8.0, event_time_s=4.0),
        )

        pairs = (
            (
                baseline.summary["peak_absolute_error_k"],
                refined.summary["peak_absolute_error_k"],
            ),
            (
                baseline.summary["maximum_high_pressure_pa"],
                refined.summary["maximum_high_pressure_pa"],
            ),
            (
                baseline.summary["minimum_freeze_margin_k"],
                refined.summary["minimum_freeze_margin_k"],
            ),
        )
        for coarse, fine in pairs:
            relative_difference = abs(float(coarse) - float(fine)) / max(abs(float(fine)), 1.0)
            self.assertLess(relative_difference, 5.0e-3)

    def test_r410a_startup_crosses_former_failure_time_inside_property_domain(self) -> None:
        config = default_config()
        config.refrigerant.name = "R410A"
        config.solver.output_period_s = 2.0
        result = SimulationEngine().run(
            config,
            ScenarioSpec(id=ScenarioId.STARTUP_COOLDOWN, duration_s=20.0),
        )

        self.assertTrue(result.diagnostics.success, result.diagnostics.message)
        self.assertTrue(bool(result.summary["completed"]))
        self.assertNotIn("below Tmin", result.diagnostics.message)
        self.assertLess(abs(result.diagnostics.mass_drift_fraction), 2.0e-4)
        self.assertLess(abs(result.diagnostics.energy_residual_fraction), 2.0e-3)
        backend = CoolPropRefrigerantBackend("R410A")
        for _, row in result.time_series.iterrows():
            liquid_temperature_k = (
                backend.saturation_temperature(float(row["high_pressure_pa"]), 0.0)
                - float(row["subcool_k"])
            )
            self.assertGreaterEqual(
                liquid_temperature_k + 1.0e-8,
                backend.minimum_temperature_k
                + config.refrigerant.property_temperature_margin_k,
            )

    def test_invalid_scenario_duration_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ScenarioSpec(id=ScenarioId.LOAD_STEP, duration_s=0.0)


if __name__ == "__main__":
    unittest.main()
