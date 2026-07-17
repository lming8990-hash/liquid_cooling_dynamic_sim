import math
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from liquid_cooling_sim.components import PumpModel
from liquid_cooling_sim.config import SimulationConfig, default_config
from liquid_cooling_sim.ui import apply_engineering_inputs


COOLANT_METADATA = {
    "coolant_freeze_point_c": -2.0,
    "coolant_reference_pressure_bar": 1.5,
    "coolant_fallback_density_kg_m3": 998.2,
    "coolant_fallback_cp_j_kg_k": 4182.0,
}


def _element_by_label(elements, label):
    return next(item for item in elements if item.label == label)


class PumpBoundaryReviewFixTests(unittest.TestCase):
    def test_engineering_round_trip_rejects_exact_and_near_free_flow_limit(self) -> None:
        for speed_ratio in (0.63, 0.8):
            with self.subTest(speed_ratio=speed_ratio):
                source = default_config()
                source.pump.speed_ratio = speed_ratio
                limit_l_min = (
                    speed_ratio * source.pump.free_flow_m3_s * 60_000.0
                )
                near_limit_l_min = limit_l_min * (1.0 - 5.0e-13)

                for requested_l_min in (
                    limit_l_min,
                    near_limit_l_min,
                    math.nextafter(limit_l_min, math.inf),
                ):
                    with self.subTest(requested_l_min=requested_l_min):
                        with self.assertRaisesRegex(ValueError, "自由流量上限"):
                            apply_engineering_inputs(
                                source,
                                {"flow_l_min": requested_l_min},
                            )

    def test_meaningfully_lower_flow_keeps_exact_hq_intersection(self) -> None:
        for speed_ratio in (0.63, 0.8):
            with self.subTest(speed_ratio=speed_ratio):
                source = default_config()
                source.pump.speed_ratio = speed_ratio
                limit_l_min = (
                    speed_ratio * source.pump.free_flow_m3_s * 60_000.0
                )
                requested_l_min = limit_l_min * (1.0 - 1.0e-6)

                updated = apply_engineering_inputs(
                    source,
                    {"flow_l_min": requested_l_min},
                )

                point = PumpModel(updated.pump).operating_point(
                    updated.coolant.fallback_density_kg_m3
                )
                self.assertAlmostEqual(
                    point.flow_m3_s,
                    requested_l_min / 60_000.0,
                    places=14,
                )


class CoolantMetadataReviewFixTests(unittest.TestCase):
    def test_confirmed_name_change_requires_all_four_metadata_keys_atomically(self) -> None:
        required_keys = tuple(COOLANT_METADATA)
        source = default_config()
        original_json = source.model_dump_json()

        missing_all = {
            "coolant": "Water",
            "coolant_metadata_confirmed": True,
        }
        with self.assertRaises(ValueError) as caught:
            apply_engineering_inputs(source, missing_all)
        for key in required_keys:
            self.assertIn(key, str(caught.exception))

        for missing_key in required_keys:
            with self.subTest(missing_key=missing_key):
                values = {
                    "coolant": "Water",
                    "coolant_metadata_confirmed": True,
                    **COOLANT_METADATA,
                }
                del values[missing_key]
                with self.assertRaisesRegex(ValueError, missing_key):
                    apply_engineering_inputs(source, values)

        self.assertEqual(source.model_dump_json(), original_json)

    def test_complete_confirmed_metadata_and_flow_remain_atomic(self) -> None:
        source = default_config()
        updated = apply_engineering_inputs(
            source,
            {
                "coolant": "Water",
                "coolant_metadata_confirmed": True,
                **COOLANT_METADATA,
                "flow_l_min": 24.0,
            },
        )

        self.assertEqual(updated.coolant.name, "Water")
        self.assertEqual(updated.coolant.fallback_density_kg_m3, 998.2)
        point = PumpModel(updated.pump).operating_point(998.2)
        self.assertAlmostEqual(point.flow_m3_s, 24.0 / 60_000.0, places=14)
        self.assertEqual(source.coolant.name, "INCOMP::MEG[0.40]")


class CoolantConfirmationAppReviewFixTests(unittest.TestCase):
    CONFIRM_LABEL = "若更改冷却液名称，我已核对并确认上述工程元数据"

    def test_each_successful_coolant_rename_requires_fresh_confirmation(self) -> None:
        app = AppTest.from_file("app.py", default_timeout=20).run()
        coolant = _element_by_label(app.text_input, "冷却液（CoolProp 名称）")
        confirmation = _element_by_label(app.checkbox, self.CONFIRM_LABEL)
        coolant.set_value("Water")
        confirmation.check()
        _element_by_label(app.button, "应用并校验参数").click().run()

        self.assertEqual(app.exception, [])
        saved = SimulationConfig.model_validate_json(app.session_state["config_json"])
        self.assertEqual(saved.coolant.name, "Water")
        self.assertFalse(_element_by_label(app.checkbox, self.CONFIRM_LABEL).value)

        _element_by_label(
            app.text_input,
            "冷却液（CoolProp 名称）",
        ).set_value("INCOMP::MPG[0.30]")
        _element_by_label(app.button, "应用并校验参数").click().run()

        self.assertEqual(app.exception, [])
        self.assertTrue(any("必须明确确认" in item.value for item in app.error))
        saved_after_rejection = SimulationConfig.model_validate_json(
            app.session_state["config_json"]
        )
        self.assertEqual(saved_after_rejection.coolant.name, "Water")
        self.assertEqual(
            _element_by_label(app.text_input, "冷却液（CoolProp 名称）").value,
            "INCOMP::MPG[0.30]",
        )

    def test_validation_failure_preserves_checked_confirmation_and_corrections(self) -> None:
        app = AppTest.from_file("app.py", default_timeout=20).run()
        _element_by_label(app.text_input, "冷却液（CoolProp 名称）").set_value("Water")
        _element_by_label(app.checkbox, self.CONFIRM_LABEL).check()
        _element_by_label(
            app.number_input,
            "冷却液后备密度 / kg·m⁻³",
        ).set_value(-1.0)
        _element_by_label(app.button, "应用并校验参数").click().run()

        self.assertEqual(app.exception, [])
        self.assertTrue(any("参数校验失败" in item.value for item in app.error))
        self.assertTrue(_element_by_label(app.checkbox, self.CONFIRM_LABEL).value)
        self.assertEqual(
            _element_by_label(app.text_input, "冷却液（CoolProp 名称）").value,
            "Water",
        )
        stored = SimulationConfig.model_validate_json(app.session_state["config_json"])
        self.assertEqual(stored.coolant.name, "INCOMP::MEG[0.40]")


class ReadmeDwellReviewFixTests(unittest.TestCase):
    def test_startup_dwell_is_explicitly_a_saved_sample_assessment(self) -> None:
        readme = Path("README.md").read_text(encoding="utf-8")
        startup_row = next(line for line in readme.splitlines() if "`startup_cooldown`" in line)

        self.assertIn("保存样本", startup_row)
        self.assertNotIn("连续 300 s 稳定时间", startup_row)


if __name__ == "__main__":
    unittest.main()
