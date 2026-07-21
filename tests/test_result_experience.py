import json
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from liquid_cooling_sim.config import ScenarioId, SimulationConfig, default_config
from liquid_cooling_sim.engine import EventRecord, SimulationResult, SolverDiagnostics


def by_label(elements, label):
    return next(item for item in elements if item.label == label)


def synthetic_result(
    *,
    model_limit: bool = False,
    completed: bool = True,
) -> SimulationResult:
    count = 3
    frame = pd.DataFrame(
        {
            "time_s": [0.0, 1.0, 2.0],
            "tank_temperature_k": [303.15, 302.65, 302.15],
            "load_temperature_k": [304.15, 304.0, 303.8],
            "evaporator_wall_min_k": [280.15, 281.15, 282.15],
            "condenser_wall_mean_k": [313.15, 314.15, 315.15],
            "freeze_margin_k": [31.0, 32.0, 33.0],
            "low_pressure_pa": [300_000.0, 310_000.0, 320_000.0],
            "high_pressure_pa": [1_100_000.0, 1_200_000.0, 1_300_000.0],
            "flow_m3_s": [10.0 / 60_000.0] * count,
            "flow_l_min": [10.0] * count,
            "eev_opening": [0.3, 0.4, 0.5],
            "hot_gas_opening": [0.0, 0.1, 0.0],
            "compressor_speed_fraction": [0.6, 0.7, 0.8],
            "compressor_speed_target_fraction": [0.65, 0.75, 0.85],
            "pid_output": [0.3, 0.4, 0.5],
            "load_power_w": [2000.0, 3000.0, 4000.0],
            "evaporator_heat_w": [2100.0, 2600.0, 3200.0],
            "compressor_request": [True] * count,
            "compressor_running": [True] * count,
            "compressor_request_blocked": [False, True, False],
            "compressor_lockout_remaining_s": [0.0, 10.0, 0.0],
            "evaporator_two_phase_fraction": [0.7, 0.65, 0.6],
            "condenser_superheat_fraction": [0.2, 0.25, 0.3],
            "condenser_two_phase_fraction": [0.6, 0.55, 0.5],
            "refrigerant_mass_kg": [1.1498] * count,
            "superheat_k": [5.0, 5.5, 6.0],
            "subcool_k": [3.0, 3.2, 3.4],
            "alarms": [""] * count,
            "compressor_path_active": [True] * count,
            "compressor_refrigerant_mass_flow_kg_s": [0.020, 0.021, 0.022],
            "eev_refrigerant_mass_flow_kg_s": [0.019, 0.020, 0.021],
            "eev_outlet_vapor_quality": [0.20, 0.22, 0.24],
        }
    )
    states = {
        "compressor_suction": ([278.15, 279.15, 280.15], 300_000.0, 400_000.0, 14.0),
        "compressor_discharge": ([340.15, 341.15, 342.15], 1_200_000.0, 440_000.0, 42.0),
        "condenser_inlet": ([340.15, 341.15, 342.15], 1_200_000.0, 440_000.0, 42.0),
        "condenser_outlet": ([310.15, 309.15, 308.15], 1_200_000.0, 250_000.0, 1100.0),
        "evaporator_inlet": ([270.15, 270.65, 271.15], 300_000.0, 250_000.0, 55.0),
        "evaporator_outlet": ([278.15, 279.15, 280.15], 300_000.0, 400_000.0, 14.0),
        "eev_inlet": ([310.15, 309.15, 308.15], 1_200_000.0, 250_000.0, 1100.0),
        "eev_outlet": ([270.15, 270.65, 271.15], 300_000.0, 250_000.0, 55.0),
    }
    for prefix, (temperatures, pressure, enthalpy, density) in states.items():
        frame[f"{prefix}_temperature_k"] = temperatures
        frame[f"{prefix}_pressure_pa"] = [pressure] * count
        frame[f"{prefix}_enthalpy_j_kg"] = [enthalpy] * count
        frame[f"{prefix}_density_kg_m3"] = [density] * count
    diagnostics = SolverDiagnostics(
        success=completed,
        message="completed" if completed else "synthetic failure after model limit",
        method="BDF",
        fallback_used=False,
        function_evaluations=10,
        runtime_s=0.2,
        mass_drift_fraction=0.0,
        energy_residual_fraction=0.0,
        configured_charge_error_fraction=0.0,
    )
    return SimulationResult(
        frame,
        {
            "completed": completed,
            "resolved_event_time_s": None,
            "model_state_limit_active": model_limit,
        },
        (
            [
                EventRecord(
                    1.0,
                    "condenser_subcool_model_limit",
                    "warning",
                    "冷凝器过冷度触发模型状态限幅。",
                )
            ]
            if model_limit
            else []
        ),
        diagnostics,
    )


class ParameterFeedbackTests(unittest.TestCase):
    def test_changed_submit_shows_verdict_and_before_after_rows(self) -> None:
        app = AppTest.from_file("app.py", default_timeout=20).run()
        by_label(app.number_input, "名义热负载输入 / kW").set_value(5.0)

        by_label(app.button, "应用并校验参数").click().run()

        self.assertEqual(app.exception, [])
        self.assertTrue(any("校验通过并已应用" in item.value for item in app.success))
        feedback = app.session_state["_parameter_apply_feedback"]
        changed = {row["参数"]: row for row in feedback["rows"]}
        self.assertEqual(changed["名义热负载输入"]["应用前"], "4")
        self.assertEqual(changed["名义热负载输入"]["应用后"], "5")
        saved = SimulationConfig.model_validate_json(app.session_state["config_json"])
        self.assertEqual(saved.load.rated_power_w, 5000.0)

    def test_unchanged_and_failed_submits_have_explicit_atomic_verdicts(self) -> None:
        unchanged = AppTest.from_file("app.py", default_timeout=20).run()
        original_json = unchanged.session_state["config_json"]

        by_label(unchanged.button, "应用并校验参数").click().run()

        self.assertTrue(any("没有参数发生变化" in item.value for item in unchanged.info))
        self.assertEqual(unchanged.session_state["config_json"], original_json)

        failed = AppTest.from_file("app.py", default_timeout=20).run()
        failed_json = failed.session_state["config_json"]
        by_label(failed.number_input, "缓冲水箱 / L").set_value(0.0)
        by_label(failed.button, "应用并校验参数").click().run()

        self.assertTrue(any("未应用任何修改" in item.value for item in failed.error))
        self.assertEqual(failed.session_state["config_json"], failed_json)


class ResultUnitsAndReportPageTests(unittest.TestCase):
    def test_sidebar_result_routes_render_only_the_selected_content_view(self) -> None:
        config = default_config()
        config.solver.duration_s = 2.0
        config.solver.output_period_s = 1.0
        with patch(
            "liquid_cooling_sim.engine.SimulationEngine.run",
            return_value=synthetic_result(model_limit=True),
        ):
            app = AppTest.from_file("app.py", default_timeout=30)
            app.session_state["config_json"] = config.model_dump_json()
            app.run()
            by_label(app.radio, "页面").set_value("六场景动态仿真").run()
            by_label(app.button, "运行所选场景").click().run()

        expected_chart_by_route = {
            "时序曲线": "温度响应",
            "云图总览": "温度状态云图（离散、非空间场）",
            "点位数据": "整机制冷循环连接点温度",
        }
        excluded_titles = {
            "时序曲线": {
                "温度状态云图（离散、非空间场）",
                "整机制冷循环连接点温度",
            },
            "云图总览": {"温度响应", "整机制冷循环连接点温度"},
            "点位数据": {"温度响应", "温度状态云图（离散、非空间场）"},
        }
        original_batch = app.session_state["last_batch"]
        for route, expected_title in expected_chart_by_route.items():
            with self.subTest(route=route):
                by_label(app.button, route).click().run()
                chart_titles = {
                    json.loads(item.proto.spec)["layout"]["title"]["text"]
                    for item in app.get("plotly_chart")
                }
                self.assertEqual(app.exception, [])
                self.assertIn(route, {item.value for item in app.header})
                self.assertIn(expected_title, chart_titles)
                self.assertTrue(excluded_titles[route].isdisjoint(chart_titles))
                self.assertIs(app.session_state["last_batch"], original_batch)

        self.assertIn("冷媒质量流量与节流后干度", chart_titles)
        self.assertEqual(by_label(app.selectbox, "图表参数").value, "temperature")

        by_label(app.button, "事件日志").click().run()
        event_subheaders = {item.value for item in app.subheader}
        self.assertIn("事件日志", {item.value for item in app.header})
        self.assertIn("离散事件时间线", event_subheaders)
        self.assertNotIn("求解器与守恒诊断", event_subheaders)
        self.assertIs(app.session_state["last_batch"], original_batch)

        by_label(app.button, "诊断信息").click().run()
        diagnostic_subheaders = {item.value for item in app.subheader}
        self.assertIn("诊断信息", {item.value for item in app.header})
        self.assertIn("求解器与守恒诊断", diagnostic_subheaders)
        self.assertNotIn("离散事件时间线", diagnostic_subheaders)
        self.assertIs(app.session_state["last_batch"], original_batch)

    def test_load_step_comparison_masks_kpis_when_trial_is_invalid(self) -> None:
        config = default_config()
        config.solver.duration_s = 2.0
        with patch(
            "liquid_cooling_sim.engine.SimulationEngine.run",
            return_value=synthetic_result(),
        ):
            app = AppTest.from_file("app.py", default_timeout=30)
            app.session_state["config_json"] = config.model_dump_json()
            app.run()
            by_label(app.radio, "页面").set_value("六场景动态仿真").run()
            by_label(app.selectbox, "选择场景").set_value(
                ScenarioId.LOAD_STEP
            ).run()
            by_label(app.button, "运行所选场景").click().run()

        self.assertEqual(app.exception, [])
        comparison = app.session_state["last_batch"].comparison.iloc[0]
        self.assertEqual(comparison["状态"], "试验无效（不是性能不合格）")
        self.assertFalse(bool(comparison["负载阶跃试验有效"]))
        self.assertTrue(pd.isna(comparison["IAE/(K·s)"]))
        self.assertTrue(pd.isna(comparison["恢复时间/s"]))
        self.assertTrue(pd.isna(comparison["阀门行程"]))

    def test_incomplete_model_limited_result_does_not_claim_endpoint_reached(self) -> None:
        config = default_config()
        config.solver.duration_s = 2.0
        config.load.rated_power_w = 4050.0
        with patch(
            "liquid_cooling_sim.engine.SimulationEngine.run",
            return_value=synthetic_result(model_limit=True, completed=False),
        ):
            app = AppTest.from_file("app.py", default_timeout=30)
            app.session_state["config_json"] = config.model_dump_json()
            app.run()
            by_label(app.radio, "页面").set_value("六场景动态仿真").run()
            by_label(app.button, "运行所选场景").click().run()

        self.assertEqual(app.exception, [])
        self.assertTrue(any("未完成" in item.value for item in app.error))
        limit_messages = [
            item.value for item in app.warning if "模型或物性域限幅" in item.value
        ]
        self.assertTrue(limit_messages)
        self.assertTrue(any("未到达请求终点" in item for item in limit_messages))
        self.assertFalse(any("已到达请求终点，但" in item for item in limit_messages))

    def test_completed_model_limited_result_is_visibly_qualified(self) -> None:
        config = default_config()
        config.solver.duration_s = 2.0
        config.load.rated_power_w = 4100.0
        with patch(
            "liquid_cooling_sim.engine.SimulationEngine.run",
            return_value=synthetic_result(model_limit=True),
        ):
            app = AppTest.from_file("app.py", default_timeout=30)
            app.session_state["config_json"] = config.model_dump_json()
            app.run()
            by_label(app.radio, "页面").set_value("六场景动态仿真").run()
            by_label(app.button, "运行所选场景").click().run()

        self.assertEqual(app.exception, [])
        self.assertTrue(
            any("只可用于定性趋势" in item.value for item in app.warning)
        )
        comparison = app.session_state["last_batch"].comparison.iloc[0]
        self.assertTrue(comparison["模型状态限幅"])
        self.assertEqual(comparison["状态"], "完成（触发模型限幅，仅定性）")

    def test_report_threshold_warning_uses_warning_surface(self) -> None:
        config = default_config()
        config.solver.duration_s = 2.0
        config.load.rated_power_w = 4200.0
        warning_result = synthetic_result()
        warning_result.time_series["flow_m3_s"] = 6.0 / 60_000.0
        warning_result.time_series["flow_l_min"] = 6.0

        with patch("liquid_cooling_sim.engine.SimulationEngine.run", return_value=warning_result):
            app = AppTest.from_file("app.py", default_timeout=30)
            app.session_state["config_json"] = config.model_dump_json()
            app.run()
            by_label(app.radio, "页面").set_value("六场景动态仿真").run()
            by_label(app.button, "运行所选场景").click().run()
            by_label(app.radio, "页面").set_value("解读报告").run()

        self.assertEqual(app.exception, [])
        self.assertTrue(any("预警" in item.value for item in app.warning))

    def test_load_step_report_renders_closed_loop_evidence(self) -> None:
        config = default_config()
        config.solver.duration_s = 2.0
        config.solver.output_period_s = 1.0
        with patch(
            "liquid_cooling_sim.engine.SimulationEngine.run",
            return_value=synthetic_result(),
        ):
            app = AppTest.from_file("app.py", default_timeout=30)
            app.session_state["config_json"] = config.model_dump_json()
            app.run()
            by_label(app.radio, "页面").set_value("六场景动态仿真").run()
            by_label(app.selectbox, "选择场景").set_value(
                ScenarioId.LOAD_STEP
            ).run()
            by_label(app.button, "运行所选场景").click().run()
            by_label(app.radio, "页面").set_value("解读报告").run()

        self.assertEqual(app.exception, [])
        report_chart_specs = [
            json.loads(item.proto.spec) for item in app.get("plotly_chart")
        ]
        report_chart_titles = {
            item["layout"]["title"]["text"] for item in report_chart_specs
        }
        self.assertIn("负载阶跃闭环响应证据", report_chart_titles)

    def test_units_more_clouds_and_report_page_are_integrated(self) -> None:
        config = default_config()
        config.solver.duration_s = 2.0
        config.solver.output_period_s = 1.0
        with patch("liquid_cooling_sim.engine.SimulationEngine.run", return_value=synthetic_result()):
            app = AppTest.from_file("app.py", default_timeout=30)
            app.session_state["config_json"] = config.model_dump_json()
            app.run()
            by_label(app.radio, "页面").set_value("六场景动态仿真").run()
            by_label(app.selectbox, "温度显示单位").set_value("°F").run()
            by_label(app.selectbox, "压力显示单位").set_value("psi(a)").run()
            by_label(app.selectbox, "流量显示单位").set_value("m³/h").run()
            by_label(app.selectbox, "时间显示单位").set_value("min").run()
            by_label(app.selectbox, "比焓显示单位").set_value("Btu/lb").run()
            by_label(app.selectbox, "冷媒密度显示单位").set_value("lb/ft³").run()
            by_label(app.selectbox, "冷媒质量流量显示单位").set_value("kg/h").run()
            by_label(app.button, "运行所选场景").click().run()

        chart_specs = [json.loads(item.proto.spec) for item in app.get("plotly_chart")]
        chart_titles = {item["layout"]["title"]["text"]: item for item in chart_specs}
        self.assertIn("控制与执行器云图（0–100%）", chart_titles)
        self.assertIn("经验固定区段云图（非几何）", chart_titles)
        self.assertEqual(chart_titles["温度响应"]["layout"]["yaxis"]["title"]["text"], "温度 / °F")
        self.assertEqual(chart_titles["制冷剂压力"]["layout"]["yaxis"]["title"]["text"], "压力 / psi(a)")
        self.assertEqual(chart_titles["流量与执行器"]["layout"]["yaxis"]["title"]["text"], "流量 / m³·h⁻¹")
        self.assertIn("整机制冷循环连接点温度", chart_titles)
        self.assertIn("冷媒质量流量与节流后干度", chart_titles)
        cycle_temperature = chart_titles["整机制冷循环连接点温度"]
        primary_temperature = [
            trace
            for trace in cycle_temperature["data"]
            if trace.get("yaxis", "y") == "y"
        ]
        temperature_deltas = [
            trace
            for trace in cycle_temperature["data"]
            if trace.get("yaxis") == "y2"
        ]
        self.assertEqual(len(primary_temperature), 4)
        self.assertEqual(
            [trace["name"] for trace in temperature_deltas],
            ["蒸发器出口过热度", "冷凝器出口过冷度"],
        )
        self.assertEqual(
            cycle_temperature["layout"]["yaxis"]["title"]["text"],
            "温度 / °F",
        )
        self.assertEqual(
            cycle_temperature["layout"]["yaxis2"]["title"]["text"],
            "温差 / ℃",
        )
        self.assertEqual(cycle_temperature["layout"]["yaxis2"]["overlaying"], "y")
        self.assertEqual(cycle_temperature["layout"]["yaxis2"]["side"], "right")
        self.assertEqual(
            chart_titles["冷媒质量流量与节流后干度"]["layout"]["yaxis"]["title"]["text"],
            "冷媒质量流量 / kg·h⁻¹",
        )
        captions = "\n".join(item.value for item in app.caption)
        self.assertIn("重合曲线表示同一零容积连接点", captions)
        self.assertIn("整机模块按 P1–P4 独立热力状态去重", captions)
        self.assertIn("有符号温差，允许为负", captions)

        by_label(app.selectbox, "图表参数").set_value("pressure").run()
        pressure_specs = [json.loads(item.proto.spec) for item in app.get("plotly_chart")]
        pressure_titles = {item["layout"]["title"]["text"]: item for item in pressure_specs}
        self.assertIn("整机制冷循环连接点绝对压力", pressure_titles)
        self.assertEqual(len(pressure_titles["整机制冷循环连接点绝对压力"]["data"]), 2)
        self.assertEqual(
            pressure_titles["整机制冷循环连接点绝对压力"]["layout"]["yaxis"]["title"]["text"],
            "压力 / psi(a)",
        )
        self.assertNotIn(
            "yaxis2",
            pressure_titles["整机制冷循环连接点绝对压力"]["layout"],
        )
        self.assertIn("冷媒质量流量与节流后干度", pressure_titles)

        by_label(app.radio, "查看模块").set_value("component").run()
        by_label(app.selectbox, "单一部件").set_value("eev").run()
        by_label(app.selectbox, "图表参数").set_value("density").run()
        component_specs = [json.loads(item.proto.spec) for item in app.get("plotly_chart")]
        component_titles = {
            item["layout"]["title"]["text"]: item for item in component_specs
        }
        self.assertIn("电子膨胀阀密度时序", component_titles)
        self.assertEqual(len(component_titles["电子膨胀阀密度时序"]["data"]), 2)
        self.assertEqual(
            component_titles["电子膨胀阀密度时序"]["layout"]["yaxis"]["title"]["text"],
            "密度 / lb·ft⁻³",
        )
        self.assertEqual(
            [trace["name"] for trace in component_titles["电子膨胀阀密度时序"]["data"]],
            ["电子膨胀阀阀前", "电子膨胀阀阀后"],
        )
        self.assertIn("冷媒质量流量与节流后干度", component_titles)

        by_label(app.radio, "页面").set_value("解读报告").run()

        self.assertEqual(app.exception, [])
        report_chart_specs = [
            json.loads(item.proto.spec) for item in app.get("plotly_chart")
        ]
        report_chart_titles = {
            item["layout"]["title"]["text"] for item in report_chart_specs
        }
        self.assertIn("整机制冷循环连接点温度", report_chart_titles)
        self.assertIn("整机制冷循环连接点比焓", report_chart_titles)
        self.assertNotIn("制冷循环各点温度", report_chart_titles)
        self.assertNotIn("制冷循环各点比焓", report_chart_titles)
        report_charts_by_title = {
            item["layout"]["title"]["text"]: item for item in report_chart_specs
        }
        report_temperature = report_charts_by_title["整机制冷循环连接点温度"]
        self.assertEqual(
            [
                trace["name"]
                for trace in report_temperature["data"]
                if trace.get("yaxis") == "y2"
            ],
            ["蒸发器出口过热度", "冷凝器出口过冷度"],
        )
        self.assertEqual(
            report_temperature["layout"]["yaxis2"]["title"]["text"],
            "温差 / ℃",
        )
        self.assertNotIn(
            "yaxis2",
            report_charts_by_title["整机制冷循环连接点比焓"]["layout"],
        )
        subheaders = [item.value for item in app.subheader]
        self.assertIn("技术摘要", subheaders)
        self.assertIn("关键发现与证据", subheaders)
        self.assertIn("范围、数据与指标定义", subheaders)
        self.assertIn("限制、不确定性与稳健性", subheaders)
        self.assertTrue(any("Markdown" in item.label for item in app.download_button))
        report_text = "\n".join(item.value for item in app.markdown)
        self.assertIn("Δ°F", report_text)
        self.assertIn("psi(a)", report_text)
        self.assertIn("制冷循环点位状态", report_text)

    def test_result_display_choices_survive_page_navigation(self) -> None:
        config = default_config()
        config.solver.duration_s = 2.0

        with patch("liquid_cooling_sim.engine.SimulationEngine.run", return_value=synthetic_result()):
            app = AppTest.from_file("app.py", default_timeout=30)
            app.session_state["config_json"] = config.model_dump_json()
            app.run()
            by_label(app.radio, "页面").set_value("六场景动态仿真").run()
            by_label(app.selectbox, "选择场景").set_value(ScenarioId.LOAD_STEP).run()
            by_label(app.selectbox, "温度显示单位").set_value("°F").run()
            by_label(app.button, "运行所选场景").click().run()
            by_label(app.radio, "查看模块").set_value("component").run()
            by_label(app.selectbox, "图表参数").set_value("density").run()
            by_label(app.selectbox, "单一部件").set_value("eev").run()

            by_label(app.radio, "页面").set_value("基础参数").run()
            by_label(app.radio, "页面").set_value("六场景动态仿真").run()

        self.assertEqual(app.exception, [])
        self.assertEqual(by_label(app.selectbox, "选择场景").value, ScenarioId.LOAD_STEP)
        self.assertEqual(by_label(app.selectbox, "温度显示单位").value, "°F")
        self.assertEqual(by_label(app.radio, "查看模块").value, "component")
        self.assertEqual(by_label(app.selectbox, "图表参数").value, "density")
        self.assertEqual(by_label(app.selectbox, "单一部件").value, "eev")
        persisted_specs = [json.loads(item.proto.spec) for item in app.get("plotly_chart")]
        persisted_titles = {
            item["layout"]["title"]["text"] for item in persisted_specs
        }
        self.assertIn("电子膨胀阀密度时序", persisted_titles)
        self.assertIn("冷媒质量流量与节流后干度", persisted_titles)

    def test_report_page_without_batch_prompts_to_run(self) -> None:
        app = AppTest.from_file("app.py", default_timeout=20).run()

        by_label(app.radio, "页面").set_value("解读报告").run()

        self.assertEqual(app.exception, [])
        self.assertTrue(any("请先" in item.value for item in app.info))


if __name__ == "__main__":
    unittest.main()
