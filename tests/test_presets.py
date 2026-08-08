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
                "r32_meg40_property_only_v1",
                "r290_meg40_property_only_v1",
                "r454c_meg40_fixed_composition_property_only_v1",
                "r744_meg40_subcritical_property_only_v1",
            ],
        )
        self.assertEqual(len({item.id for item in infos}), len(infos))
        self.assertEqual(len({item.label for item in infos}), len(infos))
        self.assertEqual(len({item.filename for item in infos}), len(infos))
        self.assertFalse(any("R77" in item.id.value for item in infos))

    def test_default_public_config_remains_r134a(self) -> None:
        config = default_config()

        self.assertEqual(config.refrigerant.name, "R134a")
        self.assertAlmostEqual(config.refrigerant.charge_kg, 1.2)
        self.assertAlmostEqual(
            config.refrigerant.minimum_condenser_outlet_approach_k,
            0.5,
        )
        self.assertAlmostEqual(config.refrigerant.maximum_condenser_subcool_k, 20.0)
        self.assertAlmostEqual(config.compressor.displacement_m3_rev, 42.0e-6)
        self.assertAlmostEqual(config.compressor.minimum_speed_fraction, 0.15)
        self.assertAlmostEqual(config.valves.eev_flow_coefficient, 2.0e-6)
        self.assertTrue(config.controller.eev_superheat.enabled)
        self.assertAlmostEqual(config.controller.eev_superheat.kp_per_k, 0.039)
        self.assertAlmostEqual(config.controller.eev_superheat.ki_per_k_s, 0.0013)
        self.assertAlmostEqual(config.controller.kp_per_k, 1.0)
        self.assertAlmostEqual(config.controller.ki_per_k_s, 0.015)
        self.assertAlmostEqual(config.controller.kd_s_per_k, 0.5)
        self.assertEqual(
            config,
            load_preset(PresetId.DEFAULT_R134A_MEG40),
        )

    def test_r410a_is_a_distinct_complete_configuration(self) -> None:
        r134a = load_preset(PresetId.DEFAULT_R134A_MEG40)
        r410a = load_preset(PresetId.R410A_MEG40_SYNTHETIC_V1)

        self.assertEqual(r410a.refrigerant.name, "R410A")
        self.assertAlmostEqual(r410a.refrigerant.charge_kg, 1.4)
        self.assertNotEqual(r410a.refrigerant.charge_kg, r134a.refrigerant.charge_kg)
        self.assertNotEqual(
            r410a.refrigerant.high_pressure_trip_pa,
            r134a.refrigerant.high_pressure_trip_pa,
        )
        self.assertNotEqual(
            r410a.valves.eev_flow_coefficient,
            r134a.valves.eev_flow_coefficient,
        )
        self.assertEqual(r134a.compressor.minimum_speed_fraction, 0.15)
        self.assertEqual(r410a.compressor.minimum_speed_fraction, 0.15)
        self.assertTrue(r134a.controller.eev_superheat.enabled)
        self.assertTrue(r410a.controller.eev_superheat.enabled)
        self.assertAlmostEqual(r410a.controller.eev_superheat.setpoint_k, 5.0)
        self.assertAlmostEqual(
            r410a.refrigerant.minimum_condenser_outlet_approach_k,
            0.5,
        )
        self.assertAlmostEqual(r410a.refrigerant.maximum_condenser_subcool_k, 20.0)
        self.assertAlmostEqual(
            r410a.refrigerant.running_initial_high_pressure_pa,
            3_400_000.0,
        )
        self.assertAlmostEqual(r410a.evaporator.external_flow_ratio, 0.1)
        self.assertAlmostEqual(r410a.condenser.external_flow_ratio, 0.15)
        self.assertAlmostEqual(r410a.valves.eev_flow_coefficient, 1.2e-6)
        self.assertAlmostEqual(r410a.solver.rtol, 1.0e-5)
        self.assertAlmostEqual(r410a.solver.atol, 1.0e-7)
        self.assertAlmostEqual(r410a.solver.max_step_s, 2.0)
        changed = {row["参数"] for row in preset_change_rows(r134a, r410a)}
        self.assertTrue(
            {
                "冷媒",
                "冷媒充注量",
                "低压保护阈值",
                "高压保护阈值",
                "压缩机排量",
                "EEV 流量系数",
                "EEV 过热度 Kp",
            }
            <= changed
        )

    def test_each_load_returns_an_independent_validated_copy(self) -> None:
        for info in available_presets():
            with self.subTest(preset=info.id):
                first = load_preset(info.id)
                second = load_preset(info.id)
                original_charge = second.refrigerant.charge_kg
                first.refrigerant.charge_kg = original_charge * 1.01

                self.assertEqual(second.refrigerant.charge_kg, original_charge)
                self.assertIsNot(first, second)

    def test_new_refrigerant_presets_are_explicit_property_only_candidates(self) -> None:
        expected = {
            PresetId.R32_MEG40_PROPERTY_ONLY_V1: ("R32", "A2L"),
            PresetId.R290_MEG40_PROPERTY_ONLY_V1: ("R290", "A3"),
            PresetId.R454C_MEG40_FIXED_COMPOSITION_PROPERTY_ONLY_V1: (
                "R454C",
                "A2L",
            ),
            PresetId.R744_MEG40_SUBCRITICAL_PROPERTY_ONLY_V1: ("R744", "A1"),
        }

        for preset_id, (refrigerant_name, safety_class) in expected.items():
            with self.subTest(preset=preset_id):
                info = next(item for item in available_presets() if item.id == preset_id)
                config = load_preset(preset_id)
                self.assertEqual(config.refrigerant.name, refrigerant_name)
                self.assertNotEqual(config.refrigerant.name, "R77")
                self.assertEqual(info.calibration_kind, "property_only")
                self.assertEqual(info.safety_class, safety_class)
                self.assertTrue(info.hazard_notice)
                self.assertEqual(match_preset(config), info)
                if refrigerant_name == "R744":
                    self.assertIn("亚临界", info.model_limitations)
                    self.assertIn("跨临界", info.model_limitations)

    def test_change_rows_include_physical_approach_and_all_eev_loop_controls(self) -> None:
        after = load_preset(PresetId.R410A_MEG40_SYNTHETIC_V1)
        before = after.model_copy(deep=True)
        before.refrigerant.minimum_condenser_outlet_approach_k = 0.0
        before.controller.eev_superheat.enabled = False
        before.controller.eev_superheat.setpoint_k = 6.0
        before.controller.eev_superheat.kp_per_k = 0.07
        before.controller.eev_superheat.ki_per_k_s = 0.003
        before.controller.eev_superheat.low_superheat_close_k = 2.5
        before.controller.eev_superheat.low_superheat_reopen_k = 4.5
        before.controller.eev_superheat.minimum_opening = 0.03
        before.controller.eev_superheat.maximum_opening = 0.95
        before.controller.eev_superheat.startup_opening = 0.25
        before.controller.eev_superheat.startup_hold_s = 8.0

        rows = {row["参数"]: row for row in preset_change_rows(before, after)}

        expected = {
            "冷凝器出口最低环境温差",
            "独立 EEV 过热度控制",
            "EEV 过热度设定",
            "EEV 过热度 Kp",
            "EEV 过热度 Ki",
            "低过热关阀阈值",
            "低过热恢复阈值",
            "EEV 最小运行开度",
            "EEV 最大运行开度",
            "EEV 启动预置开度",
            "EEV 启动预置保持",
        }
        self.assertTrue(expected.issubset(rows))
        self.assertEqual(rows["独立 EEV 过热度控制"]["应用后"], "启用")
        self.assertEqual(rows["冷凝器出口最低环境温差"]["单位"], "℃")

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
        for info in available_presets():
            with self.subTest(preset=info.id):
                public_payload = json.loads(
                    Path("presets", info.filename).read_text(encoding="utf-8")
                )
                loaded = load_preset(info.id)
                self.assertEqual(public_payload, loaded.model_dump(mode="json"))
                restored = SimulationConfig.model_validate_json(
                    json.dumps(public_payload, ensure_ascii=False)
                )
                self.assertEqual(restored, loaded)


if __name__ == "__main__":
    unittest.main()
