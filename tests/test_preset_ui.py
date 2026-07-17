import unittest

from streamlit.testing.v1 import AppTest

from liquid_cooling_sim.config import SimulationConfig, default_config
from liquid_cooling_sim.presets import PresetId, load_preset


def by_label(elements, label):
    return next(item for item in elements if item.label == label)


class WholeSystemPresetAppTests(unittest.TestCase):
    def test_r410a_button_atomically_loads_hidden_calibration_fields(self) -> None:
        app = AppTest.from_file("app.py", default_timeout=30).run()
        app.session_state["last_batch"] = "synthetic-old-batch"
        selector = by_label(app.selectbox, "选择整机参数预设")
        selector.set_value(PresetId.R410A_MEG40_SYNTHETIC_V1.value)

        by_label(app.button, "加载完整预设").click().run()

        self.assertEqual(app.exception, [])
        stored = SimulationConfig.model_validate_json(app.session_state["config_json"])
        expected = load_preset(PresetId.R410A_MEG40_SYNTHETIC_V1)
        self.assertEqual(stored, expected)
        self.assertTrue(any("已原子加载" in item.value for item in app.success))
        self.assertTrue(any("已有仿真结果仍基于" in item.value for item in app.warning))
        self.assertEqual(app.session_state["last_batch"], "synthetic-old-batch")
        feedback = app.session_state["_parameter_apply_feedback"]
        self.assertTrue(feedback["batch_stale"])
        changed = {row["参数"] for row in feedback["rows"]}
        self.assertTrue(
            {"冷媒充注量", "高压保护阈值", "EEV 流量系数"} <= changed
        )

    def test_reloading_same_preset_is_an_explicit_noop(self) -> None:
        app = AppTest.from_file("app.py", default_timeout=30)
        app.session_state["config_json"] = load_preset(
            PresetId.R410A_MEG40_SYNTHETIC_V1
        ).model_dump_json()
        app.run()
        by_label(app.selectbox, "选择整机参数预设").set_value(
            PresetId.R410A_MEG40_SYNTHETIC_V1.value
        )

        by_label(app.button, "加载完整预设").click().run()

        self.assertEqual(app.exception, [])
        self.assertTrue(any("没有参数发生变化" in item.value for item in app.info))

    def test_manual_refrigerant_rename_never_silently_loads_preset(self) -> None:
        original = default_config()
        app = AppTest.from_file("app.py", default_timeout=30).run()
        by_label(app.text_input, "冷媒（CoolProp 名称）").set_value("R410A")

        by_label(app.button, "应用并校验参数").click().run()

        self.assertEqual(app.exception, [])
        stored = SimulationConfig.model_validate_json(app.session_state["config_json"])
        self.assertEqual(stored.refrigerant.name, "R410A")
        self.assertEqual(stored.refrigerant.charge_kg, original.refrigerant.charge_kg)
        self.assertEqual(
            stored.valves.eev_flow_coefficient,
            original.valves.eev_flow_coefficient,
        )
        self.assertNotEqual(
            stored,
            load_preset(PresetId.R410A_MEG40_SYNTHETIC_V1),
        )

    def test_r410a_advanced_controls_show_calibrated_engineering_values(self) -> None:
        app = AppTest.from_file("app.py", default_timeout=30)
        app.session_state["config_json"] = load_preset(
            PresetId.R410A_MEG40_SYNTHETIC_V1
        ).model_dump_json()

        app.run()

        self.assertEqual(app.exception, [])
        self.assertAlmostEqual(by_label(app.number_input, "冷媒充注量 / kg").value, 1.5)
        self.assertAlmostEqual(
            by_label(app.number_input, "低压保护阈值 / bar(a)").value,
            2.5,
        )
        self.assertAlmostEqual(
            by_label(app.number_input, "高压保护阈值 / bar(a)").value,
            42.0,
        )
        self.assertAlmostEqual(
            by_label(app.number_input, "EEV 等效流量系数 / 10⁻⁶ m²").value,
            0.8,
        )
        self.assertAlmostEqual(
            by_label(app.number_input, "压缩机排量 / cm³·rev⁻¹").value,
            18.0,
        )
        self.assertAlmostEqual(
            by_label(app.number_input, "蒸发器两相区 UA / W·K⁻¹").value,
            1050.0,
        )
        self.assertAlmostEqual(
            by_label(app.number_input, "冷凝器两相区 UA / W·K⁻¹").value,
            1350.0,
        )

    def test_advanced_controls_apply_atomically_and_mark_preset_custom(self) -> None:
        app = AppTest.from_file("app.py", default_timeout=30)
        app.session_state["config_json"] = load_preset(
            PresetId.R410A_MEG40_SYNTHETIC_V1
        ).model_dump_json()
        app.run()
        by_label(app.number_input, "冷媒充注量 / kg").set_value(1.6)
        by_label(app.number_input, "低压保护阈值 / bar(a)").set_value(3.0)
        by_label(app.number_input, "EEV 等效流量系数 / 10⁻⁶ m²").set_value(0.85)
        by_label(app.number_input, "压缩机排量 / cm³·rev⁻¹").set_value(20.0)
        by_label(app.number_input, "蒸发器两相区 UA / W·K⁻¹").set_value(1100.0)
        by_label(app.number_input, "冷凝器两相区 UA / W·K⁻¹").set_value(1400.0)

        by_label(app.button, "应用并校验参数").click().run()

        self.assertEqual(app.exception, [])
        stored = SimulationConfig.model_validate_json(app.session_state["config_json"])
        self.assertAlmostEqual(stored.refrigerant.charge_kg, 1.6)
        self.assertAlmostEqual(stored.refrigerant.low_pressure_trip_pa, 300_000.0)
        self.assertAlmostEqual(stored.valves.eev_flow_coefficient, 0.85e-6)
        self.assertAlmostEqual(stored.compressor.displacement_m3_rev, 20.0e-6)
        self.assertAlmostEqual(stored.evaporator.ua_two_phase_w_k, 1100.0)
        self.assertAlmostEqual(stored.condenser.ua_two_phase_w_k, 1400.0)
        self.assertTrue(any("自定义或已修改" in item.value for item in app.warning))

    def test_invalid_advanced_pressure_order_keeps_previous_config(self) -> None:
        original = load_preset(PresetId.R410A_MEG40_SYNTHETIC_V1)
        app = AppTest.from_file("app.py", default_timeout=30)
        app.session_state["config_json"] = original.model_dump_json()
        app.run()
        by_label(app.number_input, "低压保护阈值 / bar(a)").set_value(12.0)
        by_label(app.number_input, "运行低压锚点 / bar(a)").set_value(10.0)

        by_label(app.button, "应用并校验参数").click().run()

        self.assertEqual(app.exception, [])
        stored = SimulationConfig.model_validate_json(app.session_state["config_json"])
        self.assertEqual(stored, original)
        self.assertTrue(any("参数校验失败" in item.value for item in app.error))


if __name__ == "__main__":
    unittest.main()
