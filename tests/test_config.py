import json
from pathlib import Path
import unittest

from pydantic import ValidationError

from liquid_cooling_sim.config import ScenarioId, SimulationConfig, default_config


class SimulationConfigTests(unittest.TestCase):
    def test_default_config_matches_public_defaults(self) -> None:
        config = default_config()

        self.assertEqual(config.schema_version, 1)
        self.assertEqual(config.refrigerant.name, "R134a")
        self.assertEqual(config.coolant.name, "INCOMP::MEG[0.40]")
        self.assertAlmostEqual(config.load.rated_power_w, 4000.0)
        self.assertAlmostEqual(config.tank.volume_m3, 0.020)
        self.assertAlmostEqual(config.pump.nominal_flow_m3_s * 60000.0, 10.0)
        self.assertEqual(config.controller.min_on_s, 180.0)
        self.assertEqual(config.controller.min_off_s, 300.0)

    def test_json_round_trip_preserves_values(self) -> None:
        original = default_config()
        encoded = original.model_dump_json()
        restored = SimulationConfig.model_validate_json(encoded)

        self.assertEqual(restored, original)
        self.assertEqual(json.loads(encoded)["schema_version"], 1)

    def test_rejects_non_positive_physical_parameters(self) -> None:
        payload = default_config().model_dump()
        payload["tank"]["volume_m3"] = 0.0

        with self.assertRaises(ValidationError):
            SimulationConfig.model_validate(payload)

    def test_scenario_ids_are_stable(self) -> None:
        self.assertEqual(
            {item.value for item in ScenarioId},
            {
                "startup_cooldown",
                "load_step",
                "tank_sweep",
                "compressor_lockout",
                "pid_compare",
                "low_flow_freeze",
            },
        )

    def test_checked_in_default_preset_matches_code_default(self) -> None:
        preset = Path("presets/default_r134a_meg40.json").read_text(encoding="utf-8")

        self.assertEqual(SimulationConfig.model_validate_json(preset), default_config())


if __name__ == "__main__":
    unittest.main()
