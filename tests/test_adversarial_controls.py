import math
import unittest

from liquid_cooling_sim.config import default_config
from liquid_cooling_sim.controls import (
    ActuatorTargets,
    CompressorDecision,
    CompressorRuntimeState,
    CompressorStateMachine,
    PIDController,
    PIDState,
    ProtectionMonitor,
    ProtectionState,
    advance_control_sample,
    downstream_constraint_blocks_integral,
    map_temperature_demand,
)


class AdversarialPIDTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = default_config()
        self.config.controller.kp_per_k = 0.0
        self.config.controller.ki_per_k_s = 0.0
        self.config.controller.kd_s_per_k = 1.0
        self.config.controller.derivative_filter_s = 1.0e-3

    def test_rising_temperature_derivative_increases_cooling_demand(self) -> None:
        result = PIDController(self.config.controller).update(
            error_k=1.0,
            measurement_k=301.0,
            state=PIDState(previous_measurement_k=300.0),
            dt_s=1.0,
        )
        targets = map_temperature_demand(
            result.output,
            temperature_error_k=1.0,
            compressor_running=True,
            config=self.config,
        )

        self.assertGreater(result.derivative, 0.0)
        self.assertGreater(result.output, 0.0)
        self.assertGreater(targets.eev_target, 0.12)
        self.assertEqual(targets.hot_gas_target, 0.0)

    def test_setpoint_step_has_no_derivative_kick_when_measurement_is_unchanged(self) -> None:
        result = PIDController(self.config.controller).update(
            error_k=5.0,
            measurement_k=300.0,
            state=PIDState(previous_measurement_k=300.0),
            dt_s=1.0,
        )

        self.assertEqual(result.derivative, 0.0)
        self.assertEqual(result.output, 0.0)


class FiniteInputContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = default_config()

    def test_nonfinite_inputs_fail_fast_across_control_entry_points(self) -> None:
        controller = PIDController(self.config.controller)
        machine = CompressorStateMachine(self.config.controller)
        running = CompressorDecision(
            CompressorRuntimeState(True, 30.0),
            changed=False,
            blocked=False,
            reason="steady",
        )

        cases = {
            "pid_error": lambda: controller.update(
                math.nan,
                300.0,
                PIDState(previous_measurement_k=300.0),
                1.0,
            ),
            "pid_state": lambda: controller.update(
                1.0,
                300.0,
                PIDState(integral=math.inf, previous_measurement_k=300.0),
                1.0,
            ),
            "compressor_dt": lambda: machine.update(
                CompressorRuntimeState(False, 0.0),
                request_on=True,
                safety_trip=False,
                dt_s=math.inf,
            ),
            "demand": lambda: map_temperature_demand(
                math.nan,
                1.0,
                True,
                self.config,
            ),
            "antiwindup_actuator": lambda: downstream_constraint_blocks_integral(
                error_k=1.0,
                pid_output=0.5,
                targets=ActuatorTargets(math.nan, 0.0, 0.0, True),
                compressor_decision=running,
                eev_opening=0.5,
                hot_gas_opening=0.0,
                heater_output_w=0.0,
                compressor_speed_fraction=1.0,
                config=self.config,
            ),
            "sample_tank_temperature": lambda: advance_control_sample(
                self.config,
                pid_state=PIDState(),
                compressor_state=CompressorRuntimeState(),
                protection_state=ProtectionState(),
                tank_temperature_k=math.nan,
                flow_ratio=1.0,
                evaporator_wall_k=280.0,
                low_pressure_pa=250_000.0,
                high_pressure_pa=1_000_000.0,
                eev_opening=0.12,
                hot_gas_opening=0.0,
                heater_output_w=0.0,
                compressor_speed_fraction=0.0,
                dt_s=1.0,
            ),
        }

        for name, operation in cases.items():
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "finite"):
                operation()

    def test_protection_nonfinite_sensors_trip_even_when_normal_protection_is_disabled(self) -> None:
        self.config.protection.enabled = False
        monitor = ProtectionMonitor(self.config)
        healthy = {
            "flow_ratio": 1.0,
            "evaporator_wall_k": 280.0,
            "low_pressure_pa": 250_000.0,
            "high_pressure_pa": 1_000_000.0,
        }

        for sensor_name in healthy:
            values = dict(healthy)
            values[sensor_name] = math.nan
            with self.subTest(sensor=sensor_name):
                decision = monitor.update(
                    ProtectionState(),
                    dt_s=1.0,
                    **values,
                )
                self.assertTrue(decision.trip)
                self.assertTrue(decision.state.latched)
                self.assertIn("sensor_fault", decision.alarms)
                self.assertIn("protection_latched", decision.alarms)

    def test_protection_nonfinite_dt_and_state_fail_fast(self) -> None:
        monitor = ProtectionMonitor(self.config)
        healthy = dict(
            flow_ratio=1.0,
            evaporator_wall_k=280.0,
            low_pressure_pa=250_000.0,
            high_pressure_pa=1_000_000.0,
        )
        with self.assertRaisesRegex(ValueError, "dt_s must be finite"):
            monitor.update(ProtectionState(), dt_s=math.inf, **healthy)
        with self.assertRaisesRegex(ValueError, "low_flow_elapsed_s must be finite"):
            monitor.update(
                ProtectionState(low_flow_elapsed_s=math.nan),
                dt_s=1.0,
                **healthy,
            )


class ProtectionPersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = default_config()
        self.monitor = ProtectionMonitor(self.config)
        self.safe_pressure = {
            "low_pressure_pa": 250_000.0,
            "high_pressure_pa": 1_000_000.0,
        }

    def test_low_flow_warning_band_breaks_continuous_trip_dwell(self) -> None:
        self.config.protection.flow_trip_delay_s = 5.0
        first = self.monitor.update(
            ProtectionState(),
            flow_ratio=0.54,
            evaporator_wall_k=280.0,
            dt_s=3.0,
            **self.safe_pressure,
        )
        warning_band = self.monitor.update(
            first.state,
            flow_ratio=0.60,
            evaporator_wall_k=280.0,
            dt_s=100.0,
            **self.safe_pressure,
        )
        second_excursion = self.monitor.update(
            warning_band.state,
            flow_ratio=0.54,
            evaporator_wall_k=280.0,
            dt_s=2.0,
            **self.safe_pressure,
        )

        self.assertEqual(warning_band.state.low_flow_elapsed_s, 0.0)
        self.assertIn("low_flow_warning", warning_band.alarms)
        self.assertEqual(second_excursion.state.low_flow_elapsed_s, 2.0)
        self.assertFalse(second_excursion.trip)
        self.assertNotIn("low_flow_trip", second_excursion.alarms)

        tripped = self.monitor.update(
            second_excursion.state,
            flow_ratio=0.54,
            evaporator_wall_k=280.0,
            dt_s=3.0,
            **self.safe_pressure,
        )
        self.assertTrue(tripped.trip)
        self.assertIn("low_flow_trip", tripped.alarms)

    def test_freeze_warning_band_breaks_continuous_trip_dwell(self) -> None:
        self.config.protection.freeze_trip_delay_s = 5.0
        freeze_point = self.config.coolant.freeze_point_k
        first = self.monitor.update(
            ProtectionState(),
            flow_ratio=1.0,
            evaporator_wall_k=freeze_point + 0.5,
            dt_s=3.0,
            **self.safe_pressure,
        )
        warning_band = self.monitor.update(
            first.state,
            flow_ratio=1.0,
            evaporator_wall_k=freeze_point + 2.0,
            dt_s=100.0,
            **self.safe_pressure,
        )
        second_excursion = self.monitor.update(
            warning_band.state,
            flow_ratio=1.0,
            evaporator_wall_k=freeze_point + 0.5,
            dt_s=2.0,
            **self.safe_pressure,
        )

        self.assertEqual(warning_band.state.freeze_elapsed_s, 0.0)
        self.assertIn("freeze_warning", warning_band.alarms)
        self.assertEqual(second_excursion.state.freeze_elapsed_s, 2.0)
        self.assertFalse(second_excursion.trip)
        self.assertNotIn("freeze_trip", second_excursion.alarms)

        tripped = self.monitor.update(
            second_excursion.state,
            flow_ratio=1.0,
            evaporator_wall_k=freeze_point + 0.5,
            dt_s=3.0,
            **self.safe_pressure,
        )
        self.assertTrue(tripped.trip)
        self.assertIn("freeze_trip", tripped.alarms)

    def test_latched_alarm_remains_visible_after_raw_alarm_clears(self) -> None:
        tripped = self.monitor.update(
            ProtectionState(),
            flow_ratio=1.0,
            evaporator_wall_k=280.0,
            low_pressure_pa=250_000.0,
            high_pressure_pa=self.config.refrigerant.high_pressure_trip_pa + 1.0,
            dt_s=0.0,
        )
        clearing = self.monitor.update(
            tripped.state,
            flow_ratio=1.0,
            evaporator_wall_k=280.0,
            dt_s=1.0,
            **self.safe_pressure,
        )

        self.assertTrue(clearing.trip)
        self.assertNotIn("high_pressure_trip", clearing.alarms)
        self.assertIn("protection_latched", clearing.alarms)

        cleared = self.monitor.update(
            clearing.state,
            flow_ratio=1.0,
            evaporator_wall_k=280.0,
            dt_s=self.config.protection.restart_clear_delay_s - 1.0,
            **self.safe_pressure,
        )
        self.assertFalse(cleared.trip)
        self.assertNotIn("protection_latched", cleared.alarms)


class AdversarialAntiwindupTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = default_config()
        # This class exercises the legacy main-temperature-to-EEV actuator
        # saturation path.  The calibrated default now uses an independent
        # superheat loop, where main-PID EEV position must not freeze its
        # integral.
        self.config.controller.eev_superheat.enabled = False
        self.running = CompressorDecision(
            CompressorRuntimeState(True, 30.0),
            changed=False,
            blocked=False,
            reason="steady",
        )

    def blocked(
        self,
        *,
        error_k: float,
        pid_output: float,
        targets: ActuatorTargets,
        decision: CompressorDecision | None = None,
        eev_opening: float = 0.5,
        hot_gas_opening: float = 0.0,
        heater_output_w: float = 0.0,
        compressor_speed_fraction: float = 1.0,
    ) -> bool:
        return downstream_constraint_blocks_integral(
            error_k=error_k,
            pid_output=pid_output,
            targets=targets,
            compressor_decision=decision or self.running,
            eev_opening=eev_opening,
            hot_gas_opening=hot_gas_opening,
            heater_output_w=heater_output_w,
            compressor_speed_fraction=compressor_speed_fraction,
            config=self.config,
        )

    def test_normal_first_order_following_does_not_freeze_integral(self) -> None:
        self.assertFalse(
            self.blocked(
                error_k=1.0,
                pid_output=0.4,
                targets=ActuatorTargets(0.51, 0.0, 0.0, True),
                eev_opening=0.50,
                compressor_speed_fraction=0.25,
            )
        )
        stopped = CompressorDecision(
            CompressorRuntimeState(False, 30.0),
            changed=False,
            blocked=False,
            reason="steady",
        )
        self.assertFalse(
            self.blocked(
                error_k=-1.0,
                pid_output=-0.5,
                targets=ActuatorTargets(0.08, 0.0, 600.0, False),
                decision=stopped,
                eev_opening=0.08,
                heater_output_w=0.0,
                compressor_speed_fraction=0.25,
            )
        )

    def test_true_rate_saturation_hard_saturation_and_lockout_freeze_integral(self) -> None:
        self.assertTrue(
            self.blocked(
                error_k=1.0,
                pid_output=0.8,
                targets=ActuatorTargets(0.90, 0.0, 0.0, True),
                eev_opening=0.10,
            )
        )
        self.assertTrue(
            self.blocked(
                error_k=1.0,
                pid_output=1.0,
                targets=ActuatorTargets(1.0, 0.0, 0.0, True),
                eev_opening=1.0,
            )
        )
        lockout = CompressorDecision(
            CompressorRuntimeState(False, 1.0),
            changed=False,
            blocked=True,
            reason="minimum_off_time",
        )
        self.assertTrue(
            self.blocked(
                error_k=1.0,
                pid_output=0.5,
                targets=ActuatorTargets(0.56, 0.0, 0.0, True),
                decision=lockout,
                eev_opening=0.56,
                compressor_speed_fraction=0.0,
            )
        )


if __name__ == "__main__":
    unittest.main()
