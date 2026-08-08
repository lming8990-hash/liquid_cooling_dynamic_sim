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
        next(
            item
            for item in app.checkbox
            if item.label == "我确认本次运行仅用于保护禁用风险分析"
        ).set_value(True).run()
        next(
            item for item in app.button if item.label == "运行所选场景"
        ).click().run(timeout=30)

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

    def test_system_equivalent_modes_expose_the_reference_solver_controls(self) -> None:
        app = AppTest.from_file("app.py", default_timeout=30).run()
        capability = next(
            item.value
            for item in app.dataframe
            if "求解状态" in item.value.columns
        )
        equivalent_rows = capability[
            capability["循环模式"].isin(
                (
                    "双独立回路并联",
                    "经济器喷气增焓",
                    "复叠式双回路",
                    "自复叠（组分分离）",
                    "R744 跨临界",
                )
            )
        ]
        self.assertEqual(len(equivalent_rows), 5)
        self.assertEqual(
            set(equivalent_rows["求解状态"]),
            {"可运行（系统级等效）"},
        )
        two_stage_row = capability.loc[
            capability["循环模式"] == "双级压缩（中间冷却）"
        ].iloc[0]
        self.assertEqual(two_stage_row["求解状态"], "可运行（集总双级动态）")
        self.assertIn("有限中间库存", two_stage_row["模型边界"])
        self.assertIn("两级独立调速", two_stage_row["模型边界"])
        cycle_selector = next(
            item for item in app.selectbox if item.label == "循环模式"
        )

        cycle_selector.set_value("auto_cascade").run()

        self.assertEqual(app.exception, [])
        self.assertIn(
            "等效基准冷媒（CoolProp 名称）",
            [item.label for item in app.text_input],
        )
        self.assertIn(
            "等效基准部件参数（实际参与系统级等效求解）",
            [item.label for item in app.expander],
        )
        property_reference = next(
            item
            for item in app.selectbox
            if item.label == "载入固定组成物性参考候选"
        )
        self.assertTrue(any("R441A" in option for option in property_reference.options))
        self.assertTrue(any("R445A" in option for option in property_reference.options))
        self.assertTrue(
            any("实际参与" in item.value and "真实压力" in item.value for item in app.info)
        )

        cycle_selector = next(
            item for item in app.selectbox if item.label == "循环模式"
        )
        cycle_selector.set_value("parallel_dual_circuit").run()

        self.assertEqual(app.exception, [])
        self.assertNotIn(
            "独立制冷回路数量",
            [item.label for item in app.number_input],
        )
        fixed_count = next(
            item
            for item in app.metric
            if item.label == "独立制冷回路数量（固定）"
        )
        self.assertEqual(fixed_count.value, "2")

    def test_r744_ejector_is_an_explicit_run_block(self) -> None:
        app = AppTest.from_file("app.py", default_timeout=30).run()
        cycle_selector = next(
            item for item in app.selectbox if item.label == "循环模式"
        )
        cycle_selector.set_value("transcritical_co2").run()

        reference_name = next(
            item
            for item in app.text_input
            if item.label == "等效基准冷媒（由 R744 参考预设接管）"
        )
        self.assertEqual(reference_name.value, "R744")
        self.assertTrue(reference_name.disabled)
        charge = next(
            item for item in app.number_input if item.label == "冷媒充注量 / kg"
        )
        self.assertTrue(charge.disabled)

        ejector = next(
            item for item in app.checkbox if item.label == "架构包含喷射器"
        )
        ejector.set_value(True).run()
        self.assertTrue(any("条件不支持：喷射器开启" in item.value for item in app.error))

        submit = next(
            item for item in app.button if item.label == "应用并校验参数"
        )
        submit.click().run()
        self.assertEqual(app.exception, [])
        run_button = next(
            item for item in app.button if item.label == "运行仿真"
        )
        self.assertTrue(run_button.disabled)
        self.assertIn("喷射器开启条件暂不支持", run_button.help)


if __name__ == "__main__":
    unittest.main()
