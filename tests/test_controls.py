import unittest

from liquid_cooling_sim.config import default_config
from liquid_cooling_sim.controls import (
    ActuatorTargets,
    CompressorDecision,
    CompressorRuntimeState,
    CompressorStateMachine,
    EEVSuperheatController,
    EEVSuperheatState,
    PIDController,
    PIDState,
    ProtectionMonitor,
    ProtectionState,
    advance_control_sample,
    downstream_constraint_blocks_integral,
    map_temperature_demand,
)


class ControlTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = default_config()
        # Most tests in this class isolate the legacy main-loop mapping.  Tests
        # of the independent superheat loop enable it explicitly below.
        self.config.controller.eev_superheat.enabled = False

    def test_pid_freezes_integral_when_positive_output_is_saturated(self) -> None:
        controller = PIDController(self.config.controller)
        state = PIDState(integral=10.0, previous_measurement_k=300.0, filtered_derivative=0.0)

        result = controller.update(
            error_k=5.0,
            measurement_k=300.0,
            state=state,
            dt_s=1.0,
            output_min=-1.0,
            output_max=1.0,
        )

        self.assertEqual(result.output, 1.0)
        self.assertEqual(result.state.integral, 10.0)

    def test_compressor_obeys_minimum_times_but_safety_stops_immediately(self) -> None:
        machine = CompressorStateMachine(self.config.controller)
        state = CompressorRuntimeState(running=False, elapsed_in_state_s=0.0)

        first = machine.update(state, request_on=True, safety_trip=False, dt_s=299.0)
        self.assertFalse(first.state.running)
        self.assertTrue(first.blocked)
        started = machine.update(first.state, request_on=True, safety_trip=False, dt_s=2.0)
        self.assertTrue(started.state.running)

        locked = machine.update(started.state, request_on=False, safety_trip=False, dt_s=100.0)
        self.assertTrue(locked.state.running)
        tripped = machine.update(locked.state, request_on=True, safety_trip=True, dt_s=0.1)
        self.assertFalse(tripped.state.running)
        self.assertEqual(tripped.reason, "safety_trip")

    def test_low_flow_trip_uses_delay(self) -> None:
        monitor = ProtectionMonitor(self.config)
        state = ProtectionState()

        first = monitor.update(
            state,
            flow_ratio=0.30,
            evaporator_wall_k=280.0,
            low_pressure_pa=250_000.0,
            high_pressure_pa=1_000_000.0,
            dt_s=4.0,
        )
        self.assertFalse(first.trip)
        second = monitor.update(
            first.state,
            flow_ratio=0.30,
            evaporator_wall_k=280.0,
            low_pressure_pa=250_000.0,
            high_pressure_pa=1_000_000.0,
            dt_s=2.0,
        )
        self.assertTrue(second.trip)
        self.assertIn("low_flow_trip", second.alarms)

        clearing = monitor.update(
            second.state,
            flow_ratio=1.0,
            evaporator_wall_k=280.0,
            low_pressure_pa=250_000.0,
            high_pressure_pa=1_000_000.0,
            dt_s=29.0,
        )
        self.assertTrue(clearing.trip)
        cleared = monitor.update(
            clearing.state,
            flow_ratio=1.0,
            evaporator_wall_k=280.0,
            low_pressure_pa=250_000.0,
            high_pressure_pa=1_000_000.0,
            dt_s=2.0,
        )
        self.assertFalse(cleared.trip)

    def test_safety_layer_maps_cooling_demand_without_heating_conflict(self) -> None:
        self.config.compressor.minimum_speed_fraction = 0.15
        outputs = map_temperature_demand(
            normalized_demand=0.8,
            temperature_error_k=2.0,
            compressor_running=True,
            config=self.config,
        )

        self.assertGreater(outputs.eev_target, 0.5)
        self.assertEqual(outputs.hot_gas_target, 0.0)
        self.assertEqual(outputs.heater_target_w, 0.0)
        self.assertTrue(outputs.compressor_request)
        self.assertAlmostEqual(outputs.compressor_speed_target, 0.83)

    def _constraint_hold(
        self,
        *,
        error_k: float,
        pid_output: float,
        targets: ActuatorTargets,
        decision: CompressorDecision,
        eev_opening: float,
        hot_gas_opening: float,
        heater_output_w: float,
        compressor_speed_fraction: float,
    ) -> bool:
        return downstream_constraint_blocks_integral(
            error_k=error_k,
            pid_output=pid_output,
            targets=targets,
            compressor_decision=decision,
            eev_opening=eev_opening,
            hot_gas_opening=hot_gas_opening,
            heater_output_w=heater_output_w,
            compressor_speed_fraction=compressor_speed_fraction,
            config=self.config,
        )

    def test_downstream_hold_covers_minimum_off_positive_cooling_request(self) -> None:
        decision = CompressorDecision(
            CompressorRuntimeState(False, 1.0),
            changed=False,
            blocked=True,
            reason="minimum_off_time",
        )

        self.assertTrue(
            self._constraint_hold(
                error_k=1.0,
                pid_output=0.5,
                targets=ActuatorTargets(0.56, 0.0, 0.0, True),
                decision=decision,
                eev_opening=0.56,
                hot_gas_opening=0.0,
                heater_output_w=0.0,
                compressor_speed_fraction=0.0,
            )
        )

    def test_downstream_hold_covers_minimum_on_negative_stop_request(self) -> None:
        decision = CompressorDecision(
            CompressorRuntimeState(True, 1.0),
            changed=False,
            blocked=True,
            reason="minimum_on_time",
        )

        self.assertTrue(
            self._constraint_hold(
                error_k=-1.0,
                pid_output=-0.5,
                targets=ActuatorTargets(0.08, 0.5, 0.0, False),
                decision=decision,
                eev_opening=0.08,
                hot_gas_opening=0.5,
                heater_output_w=0.0,
                compressor_speed_fraction=1.0,
            )
        )

    def test_downstream_hold_does_not_block_opposite_direction_unwinding(self) -> None:
        decision = CompressorDecision(
            CompressorRuntimeState(False, 1.0),
            changed=False,
            blocked=True,
            reason="minimum_off_time",
        )

        self.assertFalse(
            self._constraint_hold(
                error_k=1.0,
                pid_output=-0.5,
                targets=ActuatorTargets(0.08, 0.0, 600.0, True),
                decision=decision,
                eev_opening=0.08,
                hot_gas_opening=0.0,
                heater_output_w=0.0,
                compressor_speed_fraction=0.0,
            )
        )

    def test_downstream_hold_covers_eev_and_heater_slew_limits(self) -> None:
        running = CompressorDecision(
            CompressorRuntimeState(True, 30.0),
            changed=False,
            blocked=False,
            reason="steady",
        )
        stopped = CompressorDecision(
            CompressorRuntimeState(False, 30.0),
            changed=False,
            blocked=False,
            reason="steady",
        )

        self.assertTrue(
            self._constraint_hold(
                error_k=2.0,
                pid_output=0.8,
                targets=ActuatorTargets(0.824, 0.0, 0.0, True),
                decision=running,
                eev_opening=0.10,
                hot_gas_opening=0.0,
                heater_output_w=0.0,
                compressor_speed_fraction=1.0,
            )
        )
        self.assertTrue(
            self._constraint_hold(
                error_k=-2.0,
                pid_output=-1.0,
                targets=ActuatorTargets(0.08, 0.0, self.config.controller.heater_max_w, False),
                decision=stopped,
                eev_opening=0.08,
                hot_gas_opening=0.0,
                heater_output_w=0.0,
                compressor_speed_fraction=0.0,
            )
        )

    def test_downstream_hold_allows_unconstrained_motion(self) -> None:
        decision = CompressorDecision(
            CompressorRuntimeState(True, 30.0),
            changed=False,
            blocked=False,
            reason="steady",
        )

        self.assertFalse(
            self._constraint_hold(
                error_k=1.0,
                pid_output=0.5,
                targets=ActuatorTargets(0.56, 0.0, 0.0, True),
                decision=decision,
                eev_opening=0.56,
                hot_gas_opening=0.0,
                heater_output_w=0.0,
                compressor_speed_fraction=1.0,
            )
        )

    def test_control_sample_commits_pid_protection_and_compressor_time_once(self) -> None:
        self.config.controller.min_off_s = 100.0
        self.config.protection.flow_trip_delay_s = 20.0
        pid_state = PIDState(
            integral=2.0,
            previous_measurement_k=self.config.tank.setpoint_k,
            filtered_derivative=0.25,
        )
        compressor_state = CompressorRuntimeState(False, 10.0)
        protection_state = ProtectionState(low_flow_elapsed_s=2.0)
        measurement_k = self.config.tank.setpoint_k + 1.0

        sample = advance_control_sample(
            self.config,
            pid_state=pid_state,
            compressor_state=compressor_state,
            protection_state=protection_state,
            tank_temperature_k=measurement_k,
            flow_ratio=0.30,
            evaporator_wall_k=280.0,
            low_pressure_pa=250_000.0,
            high_pressure_pa=1_000_000.0,
            eev_opening=0.12,
            hot_gas_opening=0.0,
            heater_output_w=0.0,
            compressor_speed_fraction=0.0,
            dt_s=1.0,
        )
        expected_pid = PIDController(self.config.controller).update(
            error_k=1.0,
            measurement_k=measurement_k,
            state=pid_state,
            dt_s=1.0,
            freeze_integral=True,
        )

        self.assertTrue(sample.integral_held)
        self.assertEqual(sample.pid.state, expected_pid.state)
        self.assertEqual(sample.pid.state.integral, pid_state.integral)
        self.assertEqual(sample.protection.state.low_flow_elapsed_s, 3.0)
        self.assertEqual(sample.compressor.state.elapsed_in_state_s, 11.0)
        self.assertTrue(sample.compressor.blocked)

    def test_injected_compressor_request_cannot_override_safety_trip(self) -> None:
        sample = advance_control_sample(
            self.config,
            pid_state=PIDState(
                previous_measurement_k=self.config.tank.setpoint_k
            ),
            compressor_state=CompressorRuntimeState(True, 0.0),
            protection_state=ProtectionState(),
            tank_temperature_k=self.config.tank.setpoint_k + 1.0,
            flow_ratio=1.0,
            evaporator_wall_k=280.0,
            low_pressure_pa=300_000.0,
            high_pressure_pa=self.config.refrigerant.high_pressure_trip_pa,
            eev_opening=0.5,
            hot_gas_opening=0.0,
            heater_output_w=0.0,
            compressor_speed_fraction=1.0,
            dt_s=0.0,
            compressor_request_override=True,
        )

        self.assertTrue(sample.protection.trip)
        self.assertFalse(sample.compressor.state.running)
        self.assertEqual(sample.compressor.reason, "safety_trip")
        self.assertFalse(sample.actuators.compressor_request)

    def test_independent_eev_opens_for_high_superheat_and_closes_for_low(self) -> None:
        config = self.config.controller.eev_superheat
        config.enabled = True
        controller = EEVSuperheatController(config)
        state = EEVSuperheatState(
            pid=PIDState(previous_measurement_k=config.setpoint_k),
            running_elapsed_s=config.startup_hold_s + 1.0,
        )

        high = controller.update(
            10.0,
            state,
            1.0,
            compressor_running=True,
            safety_trip=False,
        )
        self.assertGreater(high.target_opening, config.minimum_opening)
        self.assertEqual(high.mode, "superheat_pid")

        low = controller.update(
            config.low_superheat_close_k,
            high.state,
            1.0,
            compressor_running=True,
            safety_trip=False,
        )
        self.assertEqual(low.target_opening, 0.0)
        self.assertTrue(low.low_superheat_override_active)
        self.assertTrue(low.integral_held)
        self.assertEqual(low.mode, "low_superheat_override")

    def test_low_superheat_hysteresis_and_stop_have_final_authority(self) -> None:
        config = self.config.controller.eev_superheat
        config.enabled = True
        controller = EEVSuperheatController(config)
        initial = EEVSuperheatState(
            pid=PIDState(previous_measurement_k=config.setpoint_k),
            running_elapsed_s=config.startup_hold_s + 1.0,
        )
        latched = controller.update(
            config.low_superheat_close_k - 0.1,
            initial,
            1.0,
            compressor_running=True,
            safety_trip=False,
        )
        inside_hysteresis = controller.update(
            0.5 * (
                config.low_superheat_close_k + config.low_superheat_reopen_k
            ),
            latched.state,
            1.0,
            compressor_running=True,
            safety_trip=False,
        )
        self.assertTrue(inside_hysteresis.low_superheat_override_active)
        self.assertEqual(inside_hysteresis.target_opening, 0.0)

        reopened = controller.update(
            config.low_superheat_reopen_k + 0.1,
            inside_hysteresis.state,
            1.0,
            compressor_running=True,
            safety_trip=False,
        )
        self.assertFalse(reopened.low_superheat_override_active)
        self.assertGreaterEqual(reopened.target_opening, config.minimum_opening)

        stopped = controller.update(
            20.0,
            reopened.state,
            1.0,
            compressor_running=False,
            safety_trip=False,
        )
        self.assertEqual(stopped.target_opening, 0.0)
        self.assertEqual(stopped.mode, "compressor_stopped")

    def test_independent_eev_rate_limit_does_not_hold_water_pid(self) -> None:
        self.config.controller.eev_superheat.enabled = True
        decision = CompressorDecision(
            CompressorRuntimeState(True, 30.0),
            changed=False,
            blocked=False,
            reason="steady",
        )
        self.assertFalse(
            self._constraint_hold(
                error_k=2.0,
                pid_output=0.8,
                targets=ActuatorTargets(0.95, 0.0, 0.0, True),
                decision=decision,
                eev_opening=0.10,
                hot_gas_opening=0.0,
                heater_output_w=0.0,
                compressor_speed_fraction=0.8,
            )
        )


if __name__ == "__main__":
    unittest.main()
