import math
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pydantic import ValidationError

import liquid_cooling_sim.engine as engine_module
from liquid_cooling_sim.config import ScenarioId, SimulationConfig, default_config
from liquid_cooling_sim.controls import (
    CompressorRuntimeState,
    PIDState,
    ProtectionMonitor,
    ProtectionState,
    advance_control_sample,
)
from liquid_cooling_sim.engine import ScenarioSpec, SimulationEngine
from liquid_cooling_sim.moving_boundary import (
    InventoryFlows,
    MovingBoundaryModel,
    MovingBoundaryState,
    MovingBoundaryTargets,
)
from liquid_cooling_sim.properties import CoolPropRefrigerantBackend


class CoreHardeningTests(unittest.TestCase):
    @staticmethod
    def _moving_and_initial(config, *, running: bool):
        moving = MovingBoundaryModel(
            config,
            CoolPropRefrigerantBackend(config.refrigerant.name),
        )
        initial = SimulationEngine._initial_state(
            config,
            moving,
            running=running,
            load_fraction=0.5,
        )
        return moving, initial

    @staticmethod
    def _inventory_totals(moving, state) -> tuple[float, float]:
        inventory = moving.inventory(state.moving_boundary())
        return (
            inventory.low_mass_kg + inventory.high_mass_kg,
            inventory.low_energy_j + inventory.high_energy_j,
        )

    def test_config_rejects_non_finite_values_during_validation_and_assignment(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                payload = default_config().model_dump()
                payload["refrigerant"]["charge_kg"] = value
                with self.assertRaises(ValidationError):
                    SimulationConfig.model_validate(payload)

                config = default_config()
                original = config.refrigerant.charge_kg
                with self.assertRaises(ValidationError):
                    config.refrigerant.charge_kg = value
                self.assertEqual(config.refrigerant.charge_kg, original)

    def test_json_rejects_non_finite_tokens_and_numeric_overflow(self) -> None:
        for encoded in (
            '{"solver":{"duration_s":Infinity}}',
            '{"solver":{"duration_s":-Infinity}}',
            '{"solver":{"duration_s":NaN}}',
            '{"solver":{"duration_s":1e999}}',
        ):
            with self.subTest(encoded=encoded):
                with self.assertRaises(ValidationError):
                    SimulationConfig.model_validate_json(encoded)

    def test_solver_methods_are_exact_literals_during_validation_and_assignment(self) -> None:
        invalid_fields = (
            ("method", "bdf"),
            ("method", "RK45"),
            ("retry_method", "radau"),
            ("retry_method", "BDF"),
        )
        for field, value in invalid_fields:
            with self.subTest(field=field, value=value):
                with self.assertRaises(ValidationError):
                    SimulationConfig.model_validate({"solver": {field: value}})

                config = default_config()
                original = getattr(config.solver, field)
                with self.assertRaises(ValidationError):
                    setattr(config.solver, field, value)
                self.assertEqual(getattr(config.solver, field), original)

    def test_scenario_rejects_non_finite_values_and_json_overflow(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValidationError):
                    ScenarioSpec(id=ScenarioId.LOAD_STEP, event_time_s=value)

        scenario = ScenarioSpec(id=ScenarioId.LOAD_STEP)
        with self.assertRaises(ValidationError):
            scenario.duration_s = float("inf")
        self.assertIsNone(scenario.duration_s)

        with self.assertRaises(ValidationError):
            ScenarioSpec.model_validate_json(
                '{"id":"load_step","duration_s":1e999}'
            )

    def test_zero_delay_low_flow_requires_current_trip_condition(self) -> None:
        config = default_config()
        config.protection.flow_trip_delay_s = 0.0
        monitor = ProtectionMonitor(config)

        healthy = monitor.update(
            ProtectionState(),
            flow_ratio=1.0,
            evaporator_wall_k=280.0,
            low_pressure_pa=250_000.0,
            high_pressure_pa=1_000_000.0,
            dt_s=0.0,
        )
        unsafe = monitor.update(
            ProtectionState(),
            flow_ratio=0.30,
            evaporator_wall_k=280.0,
            low_pressure_pa=250_000.0,
            high_pressure_pa=1_000_000.0,
            dt_s=0.0,
        )

        self.assertFalse(healthy.trip)
        self.assertNotIn("low_flow_trip", healthy.alarms)
        self.assertTrue(unsafe.trip)
        self.assertIn("low_flow_trip", unsafe.alarms)

    def test_zero_delay_freeze_requires_current_trip_condition(self) -> None:
        config = default_config()
        config.protection.freeze_trip_delay_s = 0.0
        monitor = ProtectionMonitor(config)

        healthy = monitor.update(
            ProtectionState(),
            flow_ratio=1.0,
            evaporator_wall_k=280.0,
            low_pressure_pa=250_000.0,
            high_pressure_pa=1_000_000.0,
            dt_s=0.0,
        )
        unsafe = monitor.update(
            ProtectionState(),
            flow_ratio=1.0,
            evaporator_wall_k=(
                config.coolant.freeze_point_k
                + 0.5 * config.protection.freeze_trip_margin_k
            ),
            low_pressure_pa=250_000.0,
            high_pressure_pa=1_000_000.0,
            dt_s=0.0,
        )

        self.assertFalse(healthy.trip)
        self.assertNotIn("freeze_trip", healthy.alarms)
        self.assertTrue(unsafe.trip)
        self.assertIn("freeze_trip", unsafe.alarms)

    def test_real_protection_trip_overrides_minimum_on_and_holds_integral(self) -> None:
        config = default_config()
        config.controller.min_on_s = 600.0
        pid_state = PIDState(
            integral=25.0,
            previous_measurement_k=config.tank.setpoint_k,
        )

        sample = advance_control_sample(
            config,
            pid_state=pid_state,
            compressor_state=CompressorRuntimeState(True, 1.0),
            protection_state=ProtectionState(),
            tank_temperature_k=config.tank.setpoint_k + 5.0,
            flow_ratio=1.0,
            evaporator_wall_k=280.0,
            low_pressure_pa=250_000.0,
            high_pressure_pa=config.refrigerant.high_pressure_trip_pa * 1.01,
            eev_opening=0.5,
            hot_gas_opening=0.0,
            heater_output_w=0.0,
            compressor_speed_fraction=1.0,
            dt_s=1.0,
            evaporator_superheat_k=config.controller.eev_superheat.setpoint_k,
        )

        self.assertTrue(sample.protection.trip)
        self.assertIn("high_pressure_trip", sample.protection.alarms)
        self.assertFalse(sample.compressor.state.running)
        self.assertEqual(sample.compressor.reason, "safety_trip")
        self.assertTrue(sample.integral_held)
        self.assertEqual(sample.pid.state.integral, pid_state.integral)
        self.assertFalse(sample.actuators.compressor_request)

    def test_sanitizer_orders_extreme_pressures_after_final_high_bound(self) -> None:
        config = default_config()
        _, initial = self._moving_and_initial(config, running=True)
        raw = replace(
            initial,
            low_pressure_pa=5_000_000.0,
            high_pressure_pa=5_100_000.0,
        )

        sanitized = SimulationEngine._sanitize(raw, config)

        self.assertTrue(math.isfinite(sanitized.low_pressure_pa))
        self.assertTrue(math.isfinite(sanitized.high_pressure_pa))
        self.assertGreater(sanitized.low_pressure_pa, 0.0)
        self.assertGreater(
            sanitized.high_pressure_pa,
            config.refrigerant.high_pressure_trip_pa,
        )
        self.assertGreaterEqual(
            sanitized.high_pressure_pa,
            1.001 * sanitized.low_pressure_pa,
        )

    def test_sanitized_state_above_trip_trips_real_monitor(self) -> None:
        config = default_config()
        _, initial = self._moving_and_initial(config, running=True)
        sanitized = SimulationEngine._sanitize(
            replace(
                initial,
                high_pressure_pa=config.refrigerant.high_pressure_trip_pa * 1.05,
            ),
            config,
        )

        decision = ProtectionMonitor(config).update(
            ProtectionState(),
            flow_ratio=1.0,
            evaporator_wall_k=280.0,
            low_pressure_pa=sanitized.low_pressure_pa,
            high_pressure_pa=sanitized.high_pressure_pa,
            dt_s=0.0,
        )

        self.assertGreater(
            sanitized.high_pressure_pa,
            config.refrigerant.high_pressure_trip_pa,
        )
        self.assertTrue(decision.trip)
        self.assertIn("high_pressure_trip", decision.alarms)

    def test_initial_states_remain_inside_configured_pressure_trips(self) -> None:
        config = default_config()
        for running in (False, True):
            with self.subTest(running=running):
                _, initial = self._moving_and_initial(config, running=running)
                self.assertGreater(
                    initial.low_pressure_pa,
                    config.refrigerant.low_pressure_trip_pa,
                )
                self.assertLess(
                    initial.high_pressure_pa,
                    config.refrigerant.high_pressure_trip_pa,
                )

    def test_engine_high_pressure_crossing_survives_projection_and_trips_next_sample(self) -> None:
        config = default_config()
        config.controller.control_period_s = 1.0
        config.controller.min_on_s = 600.0
        config.solver.output_period_s = 1.0
        moving, initial = self._moving_and_initial(config, running=False)
        initial_mass, initial_energy = self._inventory_totals(moving, initial)
        crossed_high_pressure_pa = config.refrigerant.high_pressure_trip_pa * 1.05

        def mass_error(low_pressure_pa: float) -> float:
            candidate = replace(
                initial,
                low_pressure_pa=low_pressure_pa,
                high_pressure_pa=crossed_high_pressure_pa,
            )
            mass, _ = self._inventory_totals(moving, candidate)
            return mass - initial_mass

        left = 50_000.0
        right = crossed_high_pressure_pa / 1.001
        left_error = mass_error(left)
        self.assertLess(left_error, 0.0)
        self.assertGreater(mass_error(right), 0.0)
        for _ in range(80):
            midpoint = 0.5 * (left + right)
            midpoint_error = mass_error(midpoint)
            if left_error * midpoint_error <= 0.0:
                right = midpoint
            else:
                left = midpoint
                left_error = midpoint_error
        crossed = replace(
            initial,
            low_pressure_pa=0.5 * (left + right),
            high_pressure_pa=crossed_high_pressure_pa,
        )
        crossed_mass, crossed_energy = self._inventory_totals(moving, crossed)
        self.assertLess(abs(crossed_mass - initial_mass) / initial_mass, 1.0e-10)
        refrigerant_energy_delta = crossed_energy - initial_energy
        solve_calls = 0

        def fake_solve(fun, t_span, y0, **kwargs):
            del fun, kwargs
            nonlocal solve_calls
            solve_calls += 1
            final = np.asarray(y0, dtype=float).copy()
            if solve_calls == 1:
                final[:-2] = crossed.as_array()[: final.size - 2]
                final[-2] = refrigerant_energy_delta
                final[-1] = refrigerant_energy_delta
            return SimpleNamespace(
                success=True,
                y=final[:, None],
                nfev=1,
                message="forced pressure crossing",
                t=np.asarray([float(t_span[1])]),
            )

        with patch.object(engine_module, "solve_ivp", side_effect=fake_solve):
            result = SimulationEngine().run(
                config,
                ScenarioSpec(id=ScenarioId.STARTUP_COOLDOWN, duration_s=2.0),
            )

        self.assertTrue(result.diagnostics.success, result.diagnostics.message)
        self.assertEqual(solve_calls, 2)
        crossing_row = result.time_series.loc[
            result.time_series["time_s"] == 1.0
        ].iloc[0]
        self.assertAlmostEqual(
            float(crossing_row["high_pressure_pa"]),
            crossed_high_pressure_pa,
            delta=1.0e-3,
        )
        self.assertGreater(
            float(crossing_row["high_pressure_pa"]),
            config.refrigerant.high_pressure_trip_pa,
        )
        self.assertLess(
            abs(float(crossing_row["refrigerant_mass_kg"]) - initial_mass)
            / initial_mass,
            2.0e-4,
        )
        self.assertLess(
            abs(
                float(crossing_row["refrigerant_energy_j"])
                - float(crossing_row["target_refrigerant_energy_j"])
            )
            / max(abs(float(crossing_row["target_refrigerant_energy_j"])), 1.0),
            1.0e-8,
        )
        self.assertLess(abs(result.diagnostics.mass_drift_fraction), 2.0e-4)
        self.assertLess(abs(result.diagnostics.energy_residual_fraction), 1.0e-8)
        high_trip_events = [
            event for event in result.events if event.code == "high_pressure_trip"
        ]
        safety_events = [event for event in result.events if event.code == "safety_trip"]
        self.assertEqual([event.time_s for event in high_trip_events], [1.0])
        self.assertEqual([event.time_s for event in safety_events], [1.0])
        self.assertFalse(bool(result.time_series.iloc[-1]["compressor_running"]))
        self.assertIsNone(result.summary["resolved_event_time_s"])

    def test_implicit_midpoint_event_drives_physics_summary_and_metadata(self) -> None:
        config = default_config()
        config.controller.control_period_s = 1.0
        config.solver.output_period_s = 1.0
        _, initial = self._moving_and_initial(config, running=True)
        hot_initial = replace(
            initial,
            tank_temperature_k=config.tank.setpoint_k + 20.0,
        )
        # This test exercises the implicit mid-interval load event and its KPI
        # window, not the pre-scenario equilibrium solver.  Keep the supplied
        # synthetic state and report a deliberately non-machine-precision
        # initializer so the analytic steady hold cannot skip the first
        # integration interval.
        synthetic_steady = engine_module._SteadyInitialization(
            state=hot_initial,
            pid_output=0.20,
            scaled_derivative_inf_norm=1.0e-5,
            mass_error_fraction=0.0,
            function_evaluations=0,
        )
        solve_calls = 0

        def fake_solve(fun, t_span, y0, **kwargs):
            del fun, kwargs
            nonlocal solve_calls
            solve_calls += 1
            final = np.asarray(y0, dtype=float).copy()
            final[0] = config.tank.setpoint_k + (2.0 if solve_calls == 1 else 1.0)
            return SimpleNamespace(
                success=True,
                y=final[:, None],
                nfev=1,
                message="controlled temperature trace",
                t=np.asarray([float(t_span[1])]),
            )

        with (
            patch.object(SimulationEngine, "_initial_state", return_value=hot_initial),
            patch.object(
                SimulationEngine,
                "_solve_running_steady_state",
                return_value=synthetic_steady,
            ),
            patch.object(engine_module, "solve_ivp", side_effect=fake_solve),
        ):
            result = SimulationEngine().run(
                config,
                ScenarioSpec(id=ScenarioId.LOAD_STEP, duration_s=2.0),
            )

        self.assertTrue(result.diagnostics.success, result.diagnostics.message)
        load_events = [event for event in result.events if event.code == "load_step"]
        self.assertEqual([event.time_s for event in load_events], [1.0])
        self.assertEqual(result.summary["resolved_event_time_s"], 1.0)
        self.assertEqual(result.summary["peak_absolute_error_k"], 2.0)
        self.assertAlmostEqual(result.summary["iae_k_s"], 1.5)

    def test_moving_boundary_uses_independent_exchanger_minimum_fractions(self) -> None:
        targets = MovingBoundaryTargets(0.0, 0.0, 0.0)
        cases = (
            (0.02, 1.0e-4),
            (1.0e-4, 0.02),
        )
        for evaporator_minimum, condenser_minimum in cases:
            with self.subTest(
                evaporator_minimum=evaporator_minimum,
                condenser_minimum=condenser_minimum,
            ):
                config = default_config()
                config.evaporator.minimum_zone_fraction = evaporator_minimum
                config.condenser.minimum_zone_fraction = condenser_minimum
                model = MovingBoundaryModel(config, CoolPropRefrigerantBackend("R134a"))
                state = MovingBoundaryState.synthetic_default()

                derivative = model.derivative(
                    state,
                    InventoryFlows.zero(),
                    targets,
                    evaporator_heat_w=0.0,
                    condenser_heat_w=0.0,
                )

                self.assertAlmostEqual(
                    derivative.evaporator_two_phase_fraction,
                    (
                        evaporator_minimum
                        - state.evaporator_two_phase_fraction
                    )
                    / model.zone_time_constant_s,
                )
                self.assertAlmostEqual(
                    derivative.condenser_superheat_fraction,
                    (
                        condenser_minimum
                        - state.condenser_superheat_fraction
                    )
                    / model.zone_time_constant_s,
                )
                self.assertAlmostEqual(
                    derivative.condenser_two_phase_fraction,
                    (
                        condenser_minimum
                        - state.condenser_two_phase_fraction
                    )
                    / model.zone_time_constant_s,
                )


if __name__ == "__main__":
    unittest.main()
