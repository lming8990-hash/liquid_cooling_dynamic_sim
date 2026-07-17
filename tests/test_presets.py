import json
from pathlib import Path
import unittest

from pydantic import ValidationError

from liquid_cooling_sim.config import SimulationConfig, default_config
from liquid_cooling_sim.presets import (
    PresetId,
    available_presets,
    load_preset,
    match_preset,
    preset_change_rows,
)


class WholeSystemPresetTests(unittest.TestCase):
    def test_registry_ids_are_unique_and_stable(self) -> None:
        infos = available_presets()

        self.assertEqual(
            [item.id.value for item in infos],
            [
                "default_r134a_meg40",
                "r410a_meg40_synthetic_v1",
            ],
        )
        self.assertEqual(len({item.id for item in infos}), len(infos))

    def test_default_public_config_remains_r134a(self) -> None:
        config = default_config()

        self.assertEqual(config.refrigerant.name, "R134a")
        self.assertEqual(
            config,
            load_preset(PresetId.DEFAULT_R134A_MEG40),
        )

    def test_r410a_is_a_distinct_complete_configuration(self) -> None:
        r134a = load_preset(PresetId.DEFAULT_R134A_MEG40)
        r410a = load_preset(PresetId.R410A_MEG40_SYNTHETIC_V1)

        self.assertEqual(r410a.refrigerant.name, "R410A")
        self.assertNotEqual(r410a.refrigerant.charge_kg, r134a.refrigerant.charge_kg)
        self.assertNotEqual(
            r410a.refrigerant.high_pressure_trip_pa,
            r134a.refrigerant.high_pressure_trip_pa,
        )
        self.assertNotEqual(
            r410a.valves.eev_flow_coefficient,
            r134a.valves.eev_flow_coefficient,
        )
        changed = {row["参数"] for row in preset_change_rows(r134a, r410a)}
        self.assertTrue(
            {"冷媒", "冷媒充注量", "低压保护阈值", "高压保护阈值", "EEV 流量系数"}
            <= changed
        )

    def test_each_load_returns_an_independent_validated_copy(self) -> None:
        first = load_preset(PresetId.R410A_MEG40_SYNTHETIC_V1)
        second = load_preset(PresetId.R410A_MEG40_SYNTHETIC_V1)
        first.refrigerant.charge_kg = 1.6

        self.assertEqual(second.refrigerant.charge_kg, 1.5)
        self.assertIsNot(first, second)

    def test_exact_matching_does_not_hide_user_edits(self) -> None:
        config = load_preset(PresetId.R410A_MEG40_SYNTHETIC_V1)

        self.assertEqual(match_preset(config).id, PresetId.R410A_MEG40_SYNTHETIC_V1)
        config.controller.kp_per_k += 1.0e-9
        self.assertIsNone(match_preset(config))

    def test_unknown_id_and_schema_metadata_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown preset"):
            load_preset("not_a_preset")

        payload = default_config().model_dump(mode="python")
        payload["preset_id"] = "default_r134a_meg40"
        with self.assertRaises(ValidationError):
            SimulationConfig.model_validate(payload)

    def test_public_and_packaged_json_are_complete_and_identical(self) -> None:
        mapping = {
            PresetId.DEFAULT_R134A_MEG40: "default_r134a_meg40.json",
            PresetId.R410A_MEG40_SYNTHETIC_V1: "r410a_meg40_synthetic_v1.json",
        }
        for preset_id, filename in mapping.items():
            with self.subTest(preset=preset_id):
                public_payload = json.loads(
                    Path("presets", filename).read_text(encoding="utf-8")
                )
                loaded = load_preset(preset_id)
                self.assertEqual(public_payload, loaded.model_dump(mode="json"))
                restored = SimulationConfig.model_validate_json(
                    json.dumps(public_payload, ensure_ascii=False)
                )
                self.assertEqual(restored, loaded)


if __name__ == "__main__":
    unittest.main()
