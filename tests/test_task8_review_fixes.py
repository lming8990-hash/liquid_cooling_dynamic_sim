import math
import inspect
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from pydantic import ValidationError

import liquid_cooling_sim.engine as engine_module
from liquid_cooling_sim.config import (
    ProtectionConfig,
    RefrigerantConfig,
    ScenarioId,
    default_config,
)
from liquid_cooling_sim.controls import (
    CompressorRuntimeState,
    PIDState,
    ProtectionState,
)
from liquid_cooling_sim.engine import ScenarioSpec, SimulationEngine
from liquid_cooling_sim.moving_boundary import (
    MovingBoundaryModel,
    MovingBoundaryState,
    MovingBoundaryTargets,
)
from liquid_cooling_sim.properties import CoolPropRefrigerantBackend
from liquid_cooling_sim.scenarios import calculate_kpis


class _SyntheticRefrigerantWithoutPressureCeiling:
    """Complete refrigerant protocol wrapper without optional ceiling metadata."""

    def __init__(self) -> None:
        self._delegate = CoolPropRefrigerantBackend("R134a")

    def saturation_temperature(self, pressure_pa: float, quality: float) -> float:
        return self._delegate.saturation_temperature(pressure_pa, quality)

    def state_pq(self, pressure_pa: float, quality: float):
        return self._delegate.state_pq(pressure_pa, quality)

    def state_pt(self, pressure_pa: float, temperature_k: float):
        return self._delegate.state_pt(pressure_pa, temperature_k)

    def state_ps(self, pressure_pa: float, entropy_j_kg_k: float):
        return self._delegate.state_ps(pressure_pa, entropy_j_kg_k)

    def state_ph(self, pressure_pa: float, enthalpy_j_kg: float):
        return self._delegate.state_ph(pressure_pa, enthalpy_j_kg)


class Task8ReviewFixTests(unittest.TestCase):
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

    def _mass_conserving_crossed_state(self, config, high_pressure_pa: float):
        moving, initial = self._moving_and_initial(config, running=False)
        initial_mass, initial_energy = self._inventory_totals(moving, initial)

        def mass_error(low_pressure_pa: float) -> float:
            candidate = replace(
                initial,
                low_pressure_pa=low_pressure_pa,
                high_pressure_pa=high_pressure_pa,
            )
            mass, _ = self._inventory_totals(moving, candidate)
            return mass - initial_mass

        left = 50_000.0
        right = high_pressure_pa / 1.001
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
            high_pressure_pa=high_pressure_pa,
        )
        crossed_mass, crossed_energy = self._inventory_totals(moving, crossed)
        self.assertLess(abs(crossed_mass - initial_mass) / initial_mass, 1.0e-10)
        return crossed, initial_mass, initial_energy, crossed_energy

    def test_refrigerant_exposes_conservative_saturation_pressure_ceiling(self) -> None:
        backend = CoolPropRefrigerantBackend("R134a")

        self.assertTrue(math.isfinite(backend.critical_pressure_pa))
        self.assertTrue(math.isfinite(backend.maximum_saturation_pressure_pa))
        self.assertGreater(backend.maximum_saturation_pressure_pa, 3_500_000.0)
        self.assertLess(
            backend.maximum_saturation_pressure_pa,
            backend.critical_pressure_pa,
        )

    def test_property_aware_ceiling_keeps_high_trip_reachable_and_inventory_evaluable(self) -> None:
        config = default_config()
        config.refrigerant.high_pressure_trip_pa = 3_500_000.0
        backend = CoolPropRefrigerantBackend("R134a")
        moving = MovingBoundaryModel(config, backend)
        initial = SimulationEngine._initial_state(config, moving, running=True)
        property_ceiling = engine_module._runtime_high_pressure_ceiling_pa(
            config,
            backend.maximum_saturation_pressure_pa,
        )

        sanitized = SimulationEngine._sanitize(
            replace(
                initial,
                low_pressure_pa=5_000_000.0,
                high_pressure_pa=5_100_000.0,
            ),
            config,
            property_ceiling,
        )
        mass, energy = self._inventory_totals(moving, sanitized)
        projected = SimulationEngine._project_charge(
            sanitized,
            moving,
            mass,
            config,
            target_energy_j=energy,
            reference_state=initial,
            high_pressure_ceiling_pa=property_ceiling,
        )
        projected = SimulationEngine._sanitize(
            projected,
            config,
            property_ceiling,
        )
        projected_mass, projected_energy = self._inventory_totals(moving, projected)

        self.assertGreater(
            sanitized.high_pressure_pa,
            config.refrigerant.high_pressure_trip_pa,
        )
        self.assertLessEqual(
            sanitized.high_pressure_pa,
            backend.maximum_saturation_pressure_pa,
        )
        self.assertLess(sanitized.high_pressure_pa, backend.critical_pressure_pa)
        self.assertAlmostEqual(projected_mass, mass, delta=mass * 1.0e-8)
        self.assertAlmostEqual(projected_energy, energy, delta=max(abs(energy), 1.0) * 1.0e-8)

    def test_trip_without_property_headroom_returns_clear_structured_failure(self) -> None:
        backend = CoolPropRefrigerantBackend("R134a")
        config = default_config()
        config.refrigerant.high_pressure_trip_pa = (
            backend.maximum_saturation_pressure_pa
        )

        result = SimulationEngine().run(
            config,
            ScenarioSpec(id=ScenarioId.STARTUP_COOLDOWN, duration_s=0.01),
        )

        self.assertFalse(result.diagnostics.success)
        self.assertTrue(result.time_series.empty)
        self.assertIn("high-pressure trip", result.diagnostics.message)
        self.assertIn("supported saturation-pressure ceiling", result.diagnostics.message)
        self.assertEqual(result.events[0].code, "solver_failure")

    def test_synthetic_refrigerant_without_pressure_ceiling_completes(self) -> None:
        backend = _SyntheticRefrigerantWithoutPressureCeiling()
        self.assertFalse(hasattr(backend, "maximum_saturation_pressure_pa"))
        config = default_config()
        config.solver.output_period_s = 0.01
        config.solver.max_step_s = 0.01

        with patch.object(
            engine_module,
            "CoolPropRefrigerantBackend",
            return_value=backend,
        ):
            result = SimulationEngine().run(
                config,
                ScenarioSpec(id=ScenarioId.STARTUP_COOLDOWN, duration_s=0.01),
            )

        self.assertTrue(result.diagnostics.success, result.diagnostics.message)
        self.assertTrue(result.summary["completed"])
        self.assertEqual(float(result.time_series.iloc[-1]["time_s"]), 0.01)

    def test_final_control_node_samples_projected_high_pressure_hazard(self) -> None:
        config = default_config()
        config.controller.control_period_s = 1.0
        config.controller.min_on_s = 600.0
        config.solver.output_period_s = 1.0
        crossed_high_pressure_pa = config.refrigerant.high_pressure_trip_pa * 1.05
        crossed, initial_mass, initial_energy, crossed_energy = (
            self._mass_conserving_crossed_state(config, crossed_high_pressure_pa)
        )
        refrigerant_energy_delta = crossed_energy - initial_energy
        solve_calls = 0

        def fake_solve(fun, t_span, y0, **kwargs):
            del fun, kwargs
            nonlocal solve_calls
            solve_calls += 1
            final = np.asarray(y0, dtype=float).copy()
            final[:-2] = crossed.as_array()[: final.size - 2]
            final[-2] = refrigerant_energy_delta
            final[-1] = refrigerant_energy_delta
            return SimpleNamespace(
                success=True,
                y=final[:, None],
                nfev=1,
                message="forced final-node pressure crossing",
                t=np.asarray([float(t_span[1])]),
            )

        with patch.object(engine_module, "solve_ivp", side_effect=fake_solve):
            result = SimulationEngine().run(
                config,
                ScenarioSpec(id=ScenarioId.STARTUP_COOLDOWN, duration_s=1.0),
            )

        self.assertTrue(result.diagnostics.success, result.diagnostics.message)
        self.assertTrue(result.summary["completed"])
        self.assertEqual(solve_calls, 1)
        final = result.time_series.iloc[-1]
        self.assertAlmostEqual(
            float(final["high_pressure_pa"]),
            crossed_high_pressure_pa,
            delta=1.0e-3,
        )
        self.assertLess(
            abs(float(final["refrigerant_mass_kg"]) - initial_mass) / initial_mass,
            2.0e-4,
        )
        self.assertFalse(bool(final["compressor_running"]))
        self.assertFalse(bool(final["compressor_request"]))
        self.assertIn("high_pressure_trip", str(final["alarms"]))
        self.assertEqual(
            [event.time_s for event in result.events if event.code == "high_pressure_trip"],
            [1.0],
        )
        self.assertEqual(
            [event.time_s for event in result.events if event.code == "safety_trip"],
            [1.0],
        )
        self.assertEqual(
            sum(event.code == "normal_start" for event in result.events),
            1,
        )

    def test_healthy_final_probe_discards_all_candidate_control_state(self) -> None:
        config = default_config()
        config.controller.control_period_s = 1.0
        config.solver.output_period_s = 1.0
        original_advance = engine_module.advance_control_sample
        original_summary = SimulationEngine._summary
        expected_states = {}
        observed_states = {}
        endpoint_probe_count = 0
        advance_call_count = 0

        sentinel_pid_state = PIDState(
            integral=98_765.0,
            previous_measurement_k=123.0,
            filtered_derivative=-456.0,
        )
        sentinel_compressor_state = CompressorRuntimeState(
            running=False,
            elapsed_in_state_s=98_765.0,
        )
        sentinel_protection_state = ProtectionState(
            low_flow_elapsed_s=98_765.0,
            freeze_elapsed_s=98_765.0,
            clear_elapsed_s=98_765.0,
            latched=False,
        )

        def controlled_advance(*args, **kwargs):
            nonlocal endpoint_probe_count, advance_call_count
            advance_call_count += 1
            sample = original_advance(*args, **kwargs)
            if advance_call_count == 1:
                expected_states["pid_state"] = sample.pid.state
                expected_states["compressor_state"] = sample.compressor.state
                expected_states["protection_state"] = sample.protection.state
                expected_states["pid_output"] = sample.pid.output
                return sample

            endpoint_probe_count += 1
            self.assertFalse(sample.protection.trip)
            return replace(
                sample,
                pid=replace(
                    sample.pid,
                    output=-0.87654321,
                    state=sentinel_pid_state,
                ),
                compressor=replace(
                    sample.compressor,
                    state=sentinel_compressor_state,
                    changed=True,
                    blocked=False,
                    reason="candidate_endpoint_normal_stop",
                ),
                protection=replace(
                    sample.protection,
                    state=sentinel_protection_state,
                    trip=False,
                    alarms=(),
                ),
            )

        def inspecting_summary(frame, events, effective_config, event_time_s=None):
            caller = inspect.currentframe().f_back
            self.assertIsNotNone(caller)
            observed_states["pid_state"] = caller.f_locals["pid_state"]
            observed_states["compressor_state"] = caller.f_locals["compressor_state"]
            observed_states["protection_state"] = caller.f_locals["protection_state"]
            return original_summary(frame, events, effective_config, event_time_s)

        with (
            patch.object(
                engine_module,
                "advance_control_sample",
                new=controlled_advance,
            ),
            patch.object(
                SimulationEngine,
                "_summary",
                new=staticmethod(inspecting_summary),
            ),
        ):
            result = SimulationEngine().run(
                config,
                ScenarioSpec(id=ScenarioId.STARTUP_COOLDOWN, duration_s=1.0),
            )

        self.assertTrue(result.diagnostics.success, result.diagnostics.message)
        self.assertEqual(advance_call_count, 2)
        self.assertEqual(endpoint_probe_count, 1)
        self.assertEqual(observed_states, {
            "pid_state": expected_states["pid_state"],
            "compressor_state": expected_states["compressor_state"],
            "protection_state": expected_states["protection_state"],
        })
        final = result.time_series.iloc[-1]
        self.assertAlmostEqual(
            float(final["pid_output"]),
            float(expected_states["pid_output"]),
        )
        self.assertEqual(
            bool(final["compressor_running"]),
            expected_states["compressor_state"].running,
        )
        self.assertFalse(
            any(
                event.code == "candidate_endpoint_normal_stop"
                for event in result.events
            )
        )

    @staticmethod
    def _recovery_frame() -> pd.DataFrame:
        setpoint = 293.15
        errors = np.asarray([10.0, 0.0, 4.0, 0.0])
        return pd.DataFrame(
            {
                "time_s": [0.0, 10.0, 20.0, 30.0],
                "tank_temperature_k": setpoint + errors,
                "freeze_margin_k": [20.0] * 4,
                "high_pressure_pa": [1_000_000.0] * 4,
                "eev_opening": [0.2] * 4,
                "hot_gas_opening": [0.0] * 4,
            }
        )

    def test_recovery_uses_interpolated_event_window_in_summary_and_common_kpis(self) -> None:
        frame = self._recovery_frame()

        summary = SimulationEngine._summary(
            frame,
            [],
            default_config(),
            event_time_s=5.0,
        )
        kpis = calculate_kpis(
            frame,
            setpoint_k=293.15,
            event_time_s=5.0,
        )

        self.assertEqual(summary["peak_absolute_error_k"], 5.0)
        self.assertEqual(kpis["peak_absolute_error_k"], 5.0)
        self.assertEqual(summary["recovery_time_s"], 5.0)
        self.assertEqual(kpis["recovery_time_s"], 5.0)

    def test_recovery_is_nan_without_event_or_when_event_is_beyond_run(self) -> None:
        frame = self._recovery_frame()
        config = default_config()
        for event_time_s in (None, 31.0):
            with self.subTest(event_time_s=event_time_s):
                summary = SimulationEngine._summary(
                    frame,
                    [],
                    config,
                    event_time_s=event_time_s,
                )
                kpis = calculate_kpis(
                    frame,
                    setpoint_k=config.tank.setpoint_k,
                    event_time_s=event_time_s,
                )
                self.assertTrue(math.isnan(float(summary["recovery_time_s"])))
                self.assertTrue(math.isnan(float(kpis["recovery_time_s"])))

    def test_refrigerant_pressure_order_validation_is_atomic(self) -> None:
        with self.assertRaises(ValidationError):
            RefrigerantConfig(
                low_pressure_trip_pa=3_000_000.0,
                high_pressure_trip_pa=2_000_000.0,
            )
        with self.assertRaises(ValidationError):
            RefrigerantConfig.model_validate_json(
                '{"low_pressure_trip_pa":3000000,"high_pressure_trip_pa":2000000}'
            )

        cases = (
            ("low_pressure_trip_pa", 3_000_000.0),
            ("high_pressure_trip_pa", 70_000.0),
        )
        for field, value in cases:
            with self.subTest(field=field):
                config = RefrigerantConfig()
                original = getattr(config, field)
                with self.assertRaises(ValidationError):
                    setattr(config, field, value)
                self.assertEqual(getattr(config, field), original)
                self.assertLess(
                    config.low_pressure_trip_pa,
                    config.high_pressure_trip_pa,
                )

    def test_protection_flow_threshold_validation_is_atomic(self) -> None:
        with self.assertRaises(ValidationError):
            ProtectionConfig(flow_trip_ratio=0.8, flow_warning_ratio=0.7)
        with self.assertRaises(ValidationError):
            ProtectionConfig.model_validate_json(
                '{"flow_trip_ratio":0.8,"flow_warning_ratio":0.7}'
            )

        cases = (
            ("flow_trip_ratio", 0.8),
            ("flow_warning_ratio", 0.5),
        )
        for field, value in cases:
            with self.subTest(field=field):
                config = ProtectionConfig()
                original = getattr(config, field)
                with self.assertRaises(ValidationError):
                    setattr(config, field, value)
                self.assertEqual(getattr(config, field), original)
                self.assertLess(config.flow_trip_ratio, config.flow_warning_ratio)

    def test_minimum_zone_floors_use_independent_hand_computed_oracles(self) -> None:
        raw_targets = MovingBoundaryTargets(0.0, 0.0, 0.0)
        raw_state = MovingBoundaryState(
            low_pressure_pa=260_000.0,
            high_pressure_pa=1_050_000.0,
            evaporator_two_phase_fraction=0.0,
            evaporator_superheat_k=8.0,
            condenser_superheat_fraction=0.0,
            condenser_two_phase_fraction=0.0,
            condenser_subcool_k=5.0,
        )
        for evaporator_floor, condenser_floor in (
            (0.02, 1.0e-4),
            (1.0e-4, 0.02),
        ):
            with self.subTest(
                evaporator_floor=evaporator_floor,
                condenser_floor=condenser_floor,
            ):
                config = default_config()
                config.evaporator.minimum_zone_fraction = evaporator_floor
                config.condenser.minimum_zone_fraction = condenser_floor
                model = MovingBoundaryModel(
                    config,
                    CoolPropRefrigerantBackend("R134a"),
                )

                normalized = raw_targets.normalized(
                    evaporator_floor,
                    condenser_floor,
                )
                inventory = model.inventory(raw_state)

                self.assertAlmostEqual(
                    normalized.evaporator_two_phase_fraction,
                    evaporator_floor,
                )
                self.assertAlmostEqual(
                    normalized.condenser_superheat_fraction,
                    condenser_floor,
                )
                self.assertAlmostEqual(
                    normalized.condenser_two_phase_fraction,
                    condenser_floor,
                )
                self.assertEqual(
                    inventory.evaporator_fractions,
                    (evaporator_floor, 1.0 - evaporator_floor),
                )
                self.assertEqual(
                    inventory.condenser_fractions,
                    (
                        condenser_floor,
                        condenser_floor,
                        1.0 - 2.0 * condenser_floor,
                    ),
                )
                self.assertEqual(
                    model.mode_signature(raw_state),
                    "evap:sh|cond:sc",
                )


if __name__ == "__main__":
    unittest.main()
