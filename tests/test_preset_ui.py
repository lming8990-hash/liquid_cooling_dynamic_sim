import unittest

from streamlit.testing.v1 import AppTest

from liquid_cooling_sim.config import SimulationConfig, default_config
from liquid_cooling_sim.presets import PresetId, available_presets, load_preset


def by_label(elements, label):
    return next(item for item in elements if item.label == label)


class WholeSystemPresetAppTests(unittest.TestCase):
    def test_selector_lists_all_supported_refrigerant_presets_without_r77(self) -> None:
        app = AppTest.from_file("app.py", default_timeout=30).run()
        selector = by_label(app.selectbox, "选择整机参数预设")

        self.assertEqual(
            selector.options,
            [item.label for item in available_presets()],
        )
        self.assertFalse(any(option.upper().startswith("R77 /") for option in selector.options))
        self.assertTrue(any(option.startswith("R744") for option in selector.options))
        self.assertFalse(any(option.startswith("R717") for option in selector.options))

    def test_new_presets_show_refrigerant_specific_safety_boundaries(self) -> None:
        cases = (
            (PresetId.R32_MEG40_PROPERTY_ONLY_V1, ("A2L", "可燃")),
            (PresetId.R290_MEG40_PROPERTY_ONLY_V1, ("A3", "高度可燃")),
            (
                PresetId.R454C_MEG40_FIXED_COMPOSITION_PROPERTY_ONLY_V1,
                ("A2L", "非共沸"),
            ),
            (
                PresetId.R744_MEG40_SUBCRITICAL_PROPERTY_ONLY_V1,
                ("A1", "高压", "跨临界"),
            ),
        )
        app = AppTest.from_file("app.py", default_timeout=30).run()
        selector = by_label(app.selectbox, "选择整机参数预设")

        for preset_id, keywords in cases:
            with self.subTest(preset=preset_id):
                selector.set_value(preset_id.value).run()
                messages = [item.value for item in (*app.warning, *app.error, *app.info)]
                for keyword in keywords:
                    self.assertTrue(
                        any(keyword in message for message in messages),
                        (preset_id, keyword, messages),
                    )
                selector = by_label(app.selectbox, "选择整机参数预设")

    def test_r744_general_boundary_copy_does_not_claim_system_equivalent_mode(self) -> None:
        app = AppTest.from_file("app.py", default_timeout=30).run()
        by_label(app.selectbox, "选择整机参数预设").set_value(
            PresetId.R744_MEG40_SUBCRITICAL_PROPERTY_ONLY_V1.value
        )
        by_label(app.button, "加载完整预设").click().run()

        warnings = [item.value for item in app.warning]
        self.assertTrue(
            any(
                "当前 R744 配置仅使用亚临界冷凝参考包络，不支持跨临界压力解。"
                in message
                for message in warnings
            )
        )
        self.assertFalse(
            any(
                "当前系统级等效仅使用亚临界冷凝参考包络"
                in message
                for message in warnings
            )
        )

    def test_r744_button_loads_carbon_dioxide_subcritical_candidate(self) -> None:
        app = AppTest.from_file("app.py", default_timeout=30).run()
        by_label(app.selectbox, "选择整机参数预设").set_value(
            PresetId.R744_MEG40_SUBCRITICAL_PROPERTY_ONLY_V1.value
        )

        by_label(app.button, "加载完整预设").click().run()

        self.assertEqual(app.exception, [])
        stored = SimulationConfig.model_validate_json(app.session_state["config_json"])
        self.assertEqual(
            stored,
            load_preset(PresetId.R744_MEG40_SUBCRITICAL_PROPERTY_ONLY_V1),
        )
        self.assertEqual(stored.refrigerant.name, "R744")

    def test_customized_r744_keeps_source_preset_when_widget_state_is_cleaned(self) -> None:
        app = AppTest.from_file("app.py", default_timeout=30).run()
        preset_id = PresetId.R744_MEG40_SUBCRITICAL_PROPERTY_ONLY_V1
        by_label(app.selectbox, "选择整机参数预设").set_value(preset_id.value)
        by_label(app.button, "加载完整预设").click().run()

        customized = SimulationConfig.model_validate_json(
            app.session_state["config_json"]
        )
        customized.ambient_temperature_k += 1.0
        app.session_state["config_json"] = customized.model_dump_json()
        by_label(app.button, "时序曲线").click().run()
        self.assertFalse(
            any(item.label == "选择整机参数预设" for item in app.selectbox)
        )
        by_label(app.button, "整机参数").click().run()

        self.assertEqual(app.exception, [])
        self.assertEqual(
            app.session_state["_whole_system_preset_selector"],
            preset_id.value,
        )
        self.assertTrue(any("自定义或已修改" in item.value for item in app.warning))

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
            {
                "冷媒充注量",
                "高压保护阈值",
                "EEV 流量系数",
                "压缩机排量",
            }
            <= changed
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

    def test_manual_r77_input_is_rejected_without_mutating_config(self) -> None:
        original = default_config()
        app = AppTest.from_file("app.py", default_timeout=30).run()
        by_label(app.text_input, "冷媒（CoolProp 名称）").set_value("R77")

        by_label(app.button, "应用并校验参数").click().run()

        self.assertEqual(app.exception, [])
        stored = SimulationConfig.model_validate_json(app.session_state["config_json"])
        self.assertEqual(stored, original)
        self.assertTrue(
            any("R77" in item.value and "R744" in item.value for item in app.error)
        )

    def test_r410a_advanced_controls_show_calibrated_engineering_values(self) -> None:
        app = AppTest.from_file("app.py", default_timeout=30)
        app.session_state["config_json"] = load_preset(
            PresetId.R410A_MEG40_SYNTHETIC_V1
        ).model_dump_json()

        app.run()

        self.assertEqual(app.exception, [])
        self.assertAlmostEqual(by_label(app.number_input, "冷媒充注量 / kg").value, 1.4)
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
            1.2,
        )
        self.assertAlmostEqual(
            by_label(app.number_input, "冷凝器最大过冷度 / ℃").value,
            20.0,
        )
        self.assertAlmostEqual(
            by_label(app.number_input, "冷凝器出口最低环境温差 / ℃").value,
            0.5,
        )
        self.assertTrue(
            by_label(
                app.checkbox,
                "启用独立 EEV 过热度控制与低过热关阀否决",
            ).value
        )
        self.assertAlmostEqual(
            by_label(app.number_input, "过热度设定 / ℃").value,
            5.0,
        )
        self.assertAlmostEqual(
            by_label(app.number_input, "低过热关阀阈值 / ℃").value,
            2.0,
        )
        self.assertAlmostEqual(
            by_label(app.number_input, "低过热恢复阈值 / ℃").value,
            4.0,
        )
        self.assertAlmostEqual(
            by_label(app.number_input, "压缩机排量 / cm³·rev⁻¹").value,
            18.0,
        )
        self.assertAlmostEqual(
            by_label(app.number_input, "压缩机最低转速比例 / %").value,
            15.0,
        )
        self.assertAlmostEqual(by_label(app.number_input, "PID Kp / K⁻¹").value, 3.0)
        self.assertAlmostEqual(
            by_label(app.number_input, "PID Ki / (K·s)⁻¹").value,
            0.05,
        )
        self.assertAlmostEqual(
            by_label(app.number_input, "PID Kd / (s/K)").value,
            0.2,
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
        by_label(app.number_input, "冷凝器出口最低环境温差 / ℃").set_value(0.8)
        by_label(app.number_input, "EEV 等效流量系数 / 10⁻⁶ m²").set_value(0.85)
        by_label(app.number_input, "过热度设定 / ℃").set_value(6.0)
        by_label(app.number_input, "压缩机排量 / cm³·rev⁻¹").set_value(20.0)
        by_label(app.number_input, "蒸发器两相区 UA / W·K⁻¹").set_value(1100.0)
        by_label(app.number_input, "冷凝器两相区 UA / W·K⁻¹").set_value(1400.0)

        by_label(app.button, "应用并校验参数").click().run()

        self.assertEqual(app.exception, [])
        stored = SimulationConfig.model_validate_json(app.session_state["config_json"])
        self.assertAlmostEqual(stored.refrigerant.charge_kg, 1.6)
        self.assertAlmostEqual(stored.refrigerant.low_pressure_trip_pa, 300_000.0)
        self.assertAlmostEqual(
            stored.refrigerant.minimum_condenser_outlet_approach_k,
            0.8,
        )
        self.assertAlmostEqual(stored.valves.eev_flow_coefficient, 0.85e-6)
        self.assertTrue(stored.controller.eev_superheat.enabled)
        self.assertAlmostEqual(stored.controller.eev_superheat.setpoint_k, 6.0)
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
