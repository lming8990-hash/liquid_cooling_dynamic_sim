import json
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from liquid_cooling_sim.config import ScenarioId, default_config
from liquid_cooling_sim.engine import (
    SimulationResult,
    SolverDiagnostics,
    build_effective_config,
)
from liquid_cooling_sim.scenarios import ScenarioBatchResult


class StreamlitAppTests(unittest.TestCase):
    EXPECTED_TITLE = "液冷系统控制导向动态仿真原型"
    EXPECTED_DISCLAIMER = (
        "未经实测标定，仅用于趋势与控制研究；"
        "不作为厂家选型、性能承诺或安全认证依据。"
    )

    def test_results_navigation_switches_to_distinct_content_views(self) -> None:
        app = AppTest.from_file("app.py", default_timeout=20).run()

        for route in ("时序曲线", "云图总览", "点位数据", "事件日志", "诊断信息"):
            with self.subTest(route=route):
                navigation_button = next(
                    item for item in app.button if item.label == route
                )
                navigation_button.click().run()

                self.assertEqual(app.exception, [])
                self.assertEqual(app.session_state["dashboard_route"], route)
                self.assertIn(route, {item.value for item in app.header})

    def test_batch_comparison_kpis_use_effective_config_helper_setpoint(self) -> None:
        batch_config = default_config()
        batch_config.tank.setpoint_k = 292.65
        batch_config.solver.duration_s = 12.0
        batch_config.solver.output_period_s = 12.0
        batch_config.solver.max_step_s = 12.0
        batch_config.controller.control_period_s = 12.0
        # Keep this helper-contract test on the calibrated R134a operating
        # branch.  A far-off 7 °C target now correctly fails closed-loop
        # initialization and would turn this into an unrelated low-temperature
        # calibration test.
        effective_setpoint_k = 293.15

        def effective_with_distinct_setpoint(config, scenario):
            effective = build_effective_config(config, scenario)
            effective.tank.setpoint_k = effective_setpoint_k
            return effective

        with patch(
            "liquid_cooling_sim.engine.build_effective_config",
            side_effect=effective_with_distinct_setpoint,
        ):
            app = AppTest.from_file("app.py", default_timeout=30)
            app.session_state["config_json"] = batch_config.model_dump_json()
            app.run()
            app.radio[0].set_value(app.radio[0].options[1]).run()
            app.selectbox[0].set_value(ScenarioId.LOAD_STEP).run()
            app.button[0].click().run(timeout=30)

        self.assertEqual(app.exception, [])
        batch = app.session_state["last_batch"]
        result = next(iter(batch.runs.values()))
        expected_peak_error_k = float(
            (result.time_series["tank_temperature_k"] - effective_setpoint_k).abs().max()
        )
        self.assertAlmostEqual(
            batch.comparison["峰值温差/K"].iloc[0],
            expected_peak_error_k,
        )

    def test_legacy_batch_without_reproducibility_metadata_prompts_for_rerun(self) -> None:
        diagnostics = SolverDiagnostics(
            success=True,
            message="completed",
            method="BDF",
            fallback_used=False,
            function_evaluations=1,
            runtime_s=0.1,
            mass_drift_fraction=0.0,
            energy_residual_fraction=0.0,
            configured_charge_error_fraction=0.0,
        )
        result = SimulationResult(pd.DataFrame(), {}, [], diagnostics)
        legacy_batch = ScenarioBatchResult(
            ScenarioId.LOW_FLOW_FREEZE,
            {"legacy": result},
            pd.DataFrame({"case": ["legacy"]}),
        )
        app = AppTest.from_file("app.py", default_timeout=20)
        app.session_state["last_batch"] = legacy_batch

        app.run()
        app.radio[0].set_value(app.radio[0].options[1]).run()

        self.assertEqual(app.exception, [])
        self.assertTrue(any("重新运行" in item.value for item in app.error))

        app.radio[0].set_value(app.radio[0].options[2]).run()

        self.assertEqual(app.exception, [])
        self.assertTrue(any("重新运行" in item.value for item in app.error))
        self.assertEqual(len(app.download_button), 1)

    def test_low_flow_batch_keeps_specs_and_uses_archived_effective_config_for_chart(self) -> None:
        batch_config = default_config()
        batch_config.solver.duration_s = 10.0
        batch_config.solver.output_period_s = 10.0
        batch_config.solver.max_step_s = 10.0
        batch_config.controller.control_period_s = 10.0
        app = AppTest.from_file("app.py", default_timeout=30)
        app.session_state["config_json"] = batch_config.model_dump_json()

        app.run()
        app.radio[0].set_value(app.radio[0].options[1]).run()
        app.selectbox[0].set_value(ScenarioId.LOW_FLOW_FREEZE).run()
        app.button[0].click().run(timeout=30)

        self.assertEqual(app.exception, [])
        batch = app.session_state["last_batch"]
        self.assertEqual(set(batch.specs), set(batch.runs))

        current_config = batch_config.model_copy(deep=True)
        current_config.tank.setpoint_k = 303.15
        current_config.coolant.freeze_point_k = 260.15
        app.session_state["config_json"] = current_config.model_dump_json()
        app.run()

        charts = [
            json.loads(element.proto.spec)
            for element in app.get("plotly_chart")
        ]
        charts_by_title = {
            chart["layout"]["title"]["text"]: chart
            for chart in charts
        }
        self.assertIn("温度状态云图（离散、非空间场）", charts_by_title)
        self.assertIn("高/低压状态云图（绝对压力）", charts_by_title)
        self.assertEqual(
            charts_by_title["温度状态云图（离散、非空间场）"]["data"][0]["type"],
            "heatmap",
        )
        self.assertEqual(
            charts_by_title["高/低压状态云图（绝对压力）"]["data"][0]["type"],
            "heatmap",
        )
        chart = charts_by_title["温度响应"]
        setpoint_line = next(
            shape for shape in chart["layout"]["shapes"] if shape["line"]["dash"] == "dash"
        )
        freeze_line = next(
            shape for shape in chart["layout"]["shapes"] if shape["line"]["dash"] == "dot"
        )
        self.assertAlmostEqual(setpoint_line["y0"] + 273.15, 251.15)
        self.assertAlmostEqual(freeze_line["y0"] + 273.15, 249.15)

    def test_app_opens_on_parameter_page_without_exception(self) -> None:
        app = AppTest.from_file("app.py", default_timeout=20).run()

        self.assertEqual(app.exception, [])
        self.assertEqual([item.value for item in app.title], [self.EXPECTED_TITLE])
        warnings = [item.value for item in app.warning]
        self.assertIn(self.EXPECTED_DISCLAIMER, warnings)
        self.assertTrue(any("冷却液名称不会推断" in item for item in warnings))
        self.assertEqual(app.radio[0].value, "基础参数")

        app.radio[0].set_value("六场景动态仿真").run()
        self.assertEqual(app.exception, [])
        self.assertEqual(len(app.selectbox[0].options), 6)

        app.radio[0].set_value("求解诊断").run()
        self.assertEqual(app.exception, [])
        self.assertTrue(any("请先" in item.value for item in app.info))


if __name__ == "__main__":
    unittest.main()
