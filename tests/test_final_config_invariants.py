import json
import math
import unittest

from pydantic import ValidationError

from liquid_cooling_sim.config import (
    ProtectionConfig,
    PumpConfig,
    SimulationConfig,
    default_config,
)
from liquid_cooling_sim.controls import ProtectionMonitor, ProtectionState


class FinalConfigInvariantTests(unittest.TestCase):
    def test_protection_rejects_equal_or_reversed_freeze_thresholds(self) -> None:
        for trip_margin_k, warning_margin_k in ((3.0, 3.0), (4.0, 3.0)):
            with self.subTest(
                trip_margin_k=trip_margin_k,
                warning_margin_k=warning_margin_k,
            ):
                with self.assertRaises(ValidationError):
                    ProtectionConfig(
                        freeze_trip_margin_k=trip_margin_k,
                        freeze_warning_margin_k=warning_margin_k,
                    )

    def test_public_json_rejects_invalid_freeze_threshold_order(self) -> None:
        payload = default_config().model_dump()
        payload["protection"]["freeze_trip_margin_k"] = 3.0
        payload["protection"]["freeze_warning_margin_k"] = 3.0

        with self.assertRaises(ValidationError):
            SimulationConfig.model_validate_json(
                json.dumps(payload)
            )

    def test_protection_freeze_threshold_assignment_is_atomic(self) -> None:
        cases = (
            ("freeze_trip_margin_k", 3.0),
            ("freeze_warning_margin_k", 1.0),
        )
        for field, value in cases:
            with self.subTest(field=field):
                protection = ProtectionConfig()
                original = protection.model_dump()

                with self.assertRaises(ValidationError):
                    setattr(protection, field, value)

                self.assertEqual(protection.model_dump(), original)
                self.assertLess(
                    protection.freeze_trip_margin_k,
                    protection.freeze_warning_margin_k,
                )

    def test_protection_monitor_warns_before_freeze_trip_boundary(self) -> None:
        config = default_config()
        config.protection.freeze_trip_delay_s = 0.0
        monitor = ProtectionMonitor(config)
        common = {
            "state": ProtectionState(),
            "flow_ratio": 1.0,
            "low_pressure_pa": 250_000.0,
            "high_pressure_pa": 1_000_000.0,
            "dt_s": 0.0,
        }
        freeze_point_k = config.coolant.freeze_point_k
        warning_limit_k = (
            freeze_point_k + config.protection.freeze_warning_margin_k
        )
        trip_limit_k = freeze_point_k + config.protection.freeze_trip_margin_k

        above_warning = monitor.update(
            evaporator_wall_k=math.nextafter(warning_limit_k, math.inf),
            **common,
        )
        at_warning = monitor.update(
            evaporator_wall_k=warning_limit_k,
            **common,
        )
        at_trip = monitor.update(
            evaporator_wall_k=trip_limit_k,
            **common,
        )

        self.assertNotIn("freeze_warning", above_warning.alarms)
        self.assertFalse(above_warning.trip)
        self.assertIn("freeze_warning", at_warning.alarms)
        self.assertNotIn("freeze_trip", at_warning.alarms)
        self.assertFalse(at_warning.trip)
        self.assertIn("freeze_warning", at_trip.alarms)
        self.assertIn("freeze_trip", at_trip.alarms)
        self.assertTrue(at_trip.trip)

    def test_pump_rejects_nominal_flow_at_or_above_speed_limited_free_flow(self) -> None:
        for nominal_flow_m3_s in (0.0005, 0.0006):
            with self.subTest(nominal_flow_m3_s=nominal_flow_m3_s):
                with self.assertRaises(ValidationError):
                    PumpConfig(
                        free_flow_m3_s=0.001,
                        speed_ratio=0.5,
                        nominal_flow_m3_s=nominal_flow_m3_s,
                    )

    def test_public_json_rejects_invalid_pump_operating_point(self) -> None:
        config = default_config()
        payload = config.model_dump()
        payload["pump"]["nominal_flow_m3_s"] = (
            payload["pump"]["speed_ratio"] * payload["pump"]["free_flow_m3_s"]
        )

        with self.assertRaises(ValidationError):
            SimulationConfig.model_validate_json(
                json.dumps(payload)
            )

    def test_pump_operating_point_assignment_is_atomic(self) -> None:
        pump = PumpConfig()
        cases = (
            (
                "nominal_flow_m3_s",
                pump.speed_ratio * pump.free_flow_m3_s,
            ),
            (
                "free_flow_m3_s",
                pump.nominal_flow_m3_s / pump.speed_ratio,
            ),
            (
                "speed_ratio",
                pump.nominal_flow_m3_s / pump.free_flow_m3_s,
            ),
        )
        for field, value in cases:
            with self.subTest(field=field):
                candidate = PumpConfig()
                original = candidate.model_dump()

                with self.assertRaises(ValidationError):
                    setattr(candidate, field, value)

                self.assertEqual(candidate.model_dump(), original)
                self.assertLess(
                    candidate.nominal_flow_m3_s,
                    candidate.speed_ratio * candidate.free_flow_m3_s,
                )

    def test_default_config_remains_valid_through_public_json_interface(self) -> None:
        original = default_config()

        self.assertEqual(
            SimulationConfig.model_validate_json(original.model_dump_json()),
            original,
        )


if __name__ == "__main__":
    unittest.main()
