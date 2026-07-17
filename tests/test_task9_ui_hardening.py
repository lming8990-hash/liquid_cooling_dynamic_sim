import math
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

import liquid_cooling_sim.ui as ui_module
from liquid_cooling_sim.charts import zone_inventory_figure
from liquid_cooling_sim.components import PumpModel
from liquid_cooling_sim.config import ScenarioId, SimulationConfig, default_config
from liquid_cooling_sim.engine import (
    ScenarioSpec,
    SimulationEngine,
    SimulationResult,
    SolverDiagnostics,
)
from liquid_cooling_sim.scenarios import ScenarioRunner, calculate_kpis


CUSTOM_PRECISION_OPTION = "自定义（保留当前值）"
COMPLETED_KPI_COLUMNS_ZH = (
    "首次进带/s",
    "稳定时间/s",
    "峰值温差/K",
    "恢复时间/s",
    "IAE/(K·s)",
    "最小冻结裕量/K",
    "最高高压/bar",
    "阀门行程",
)
COMPLETED_KPI_COLUMNS = (
    "first_band_time_s",
    "stable_time_s",
    "peak_absolute_error_k",
    "recovery_time_s",
    "iae_k_s",
    "minimum_freeze_margin_k",
    "maximum_high_pressure_pa",
    "valve_travel",
)


def _element_by_label(elements, label):
    return next(item for item in elements if item.label == label)


def _diagnostics(*, success: bool, message: str) -> SolverDiagnostics:
    return SolverDiagnostics(
        success=success,
        message=message,
        method="BDF",
        fallback_used=False,
        function_evaluations=7,
        runtime_s=0.25,
        mass_drift_fraction=0.001,
        energy_residual_fraction=0.002,
        configured_charge_error_fraction=0.0,
    )


def _result_frame(
    times=(0.0, 1.0),
    tank_temperatures=(303.15, 302.15),
) -> pd.DataFrame:
    count = len(times)
    return pd.DataFrame(
        {
            "time_s": list(times),
            "tank_temperature_k": list(tank_temperatures),
            "load_temperature_k": [304.15] * count,
            "evaporator_wall_min_k": [280.15] * count,
            "condenser_wall_mean_k": [313.15] * count,
            "freeze_margin_k": [31.0] * count,
            "low_pressure_pa": [300_000.0] * count,
            "high_pressure_pa": [1_100_000.0] * count,
            "flow_l_min": [10.0] * count,
            "eev_opening": [0.4] * count,
            "hot_gas_opening": [0.0] * count,
            "compressor_speed_fraction": [0.7] * count,
            "evaporator_two_phase_fraction": [0.7] * count,
            "condenser_superheat_fraction": [0.2] * count,
            "condenser_two_phase_fraction": [0.6] * count,
            "refrigerant_mass_kg": [1.1498] * count,
            "superheat_k": [5.0] * count,
            "subcool_k": [3.0] * count,
            "compressor_request": [True] * count,
            "compressor_running": [True] * count,
            "compressor_request_blocked": [False] * count,
            "compressor_lockout_remaining_s": [0.0] * count,
            "alarms": [""] * count,
        }
    )


class EngineeringInputIntegrityTests(unittest.TestCase):
    def test_changed_nominal_flow_recalibrates_resistance_at_configured_speed(self) -> None:
        source = default_config()
        source.pump.speed_ratio = 0.8
        source.pump.system_resistance_pa_s2_m6 = 8.7654321e12
        requested_l_min = 36.0

        updated = ui_module.apply_engineering_inputs(
            source,
            {"flow_l_min": requested_l_min},
        )

        point = PumpModel(updated.pump).operating_point(
            updated.coolant.fallback_density_kg_m3
        )
        self.assertAlmostEqual(point.flow_m3_s, requested_l_min / 60_000.0, places=14)
        self.assertNotEqual(
            updated.pump.system_resistance_pa_s2_m6,
            source.pump.system_resistance_pa_s2_m6,
        )
        self.assertEqual(source.pump.system_resistance_pa_s2_m6, 8.7654321e12)

    def test_flow_at_speed_scaled_free_flow_limit_is_rejected_clearly(self) -> None:
        source = default_config()
        source.pump.speed_ratio = 0.75
        limit_l_min = source.pump.speed_ratio * source.pump.free_flow_m3_s * 60_000.0

        with self.assertRaisesRegex(ValueError, "自由流量上限"):
            ui_module.apply_engineering_inputs(
                source,
                {"flow_l_min": limit_l_min},
            )

    def test_unchanged_flow_preserves_imported_custom_resistance_verbatim(self) -> None:
        source = default_config()
        source.pump.system_resistance_pa_s2_m6 = 9.87654321e12
        source_flow_l_min = source.pump.nominal_flow_m3_s * 60_000.0

        updated = ui_module.apply_engineering_inputs(
            source,
            {"flow_l_min": source_flow_l_min, "load_kw": 7.5},
        )

        self.assertEqual(
            updated.pump.system_resistance_pa_s2_m6,
            source.pump.system_resistance_pa_s2_m6,
        )
        self.assertEqual(updated.pump.nominal_flow_m3_s, source.pump.nominal_flow_m3_s)

    def test_coolant_name_change_requires_confirmation_and_updates_all_metadata(self) -> None:
        source = default_config()
        with self.assertRaisesRegex(ValueError, "确认"):
            ui_module.apply_engineering_inputs(
                source,
                {"coolant": "Water"},
            )

        updated = ui_module.apply_engineering_inputs(
            source,
            {
                "coolant": "Water",
                "coolant_metadata_confirmed": True,
                "coolant_freeze_point_c": -2.0,
                "coolant_reference_pressure_bar": 1.5,
                "coolant_fallback_density_kg_m3": 998.2,
                "coolant_fallback_cp_j_kg_k": 4182.0,
                "flow_l_min": 24.0,
            },
        )

        self.assertEqual(updated.coolant.name, "Water")
        self.assertAlmostEqual(updated.coolant.freeze_point_k, 271.15)
        self.assertEqual(updated.coolant.reference_pressure_pa, 150_000.0)
        self.assertEqual(updated.coolant.fallback_density_kg_m3, 998.2)
        self.assertEqual(updated.coolant.fallback_cp_j_kg_k, 4182.0)
        self.assertEqual(source.coolant.name, "INCOMP::MEG[0.40]")
        point = PumpModel(updated.pump).operating_point(998.2)
        self.assertAlmostEqual(point.flow_m3_s, 24.0 / 60_000.0, places=14)

    def test_precision_profiles_are_centralized_and_custom_is_detected(self) -> None:
        expected = {
            "快速": (1.0e-5, 1.0e-7, 5.0),
            "标准": (1.0e-7, 1.0e-9, 2.0),
            "高精度": (1.0e-8, 1.0e-10, 1.0),
        }
        self.assertEqual(ui_module.PRECISION_PROFILES, expected)
        for name, triple in expected.items():
            with self.subTest(name=name):
                config = default_config()
                config.solver.rtol, config.solver.atol, config.solver.max_step_s = triple
                self.assertEqual(ui_module.precision_option_for(config), name)

        custom = default_config()
        custom.solver.rtol = 3.0e-6
        custom.solver.atol = 4.0e-8
        custom.solver.max_step_s = 7.25
        self.assertEqual(ui_module.precision_option_for(custom), CUSTOM_PRECISION_OPTION)


class StreamlitParameterHardeningTests(unittest.TestCase):
    def test_schema_valid_import_outside_old_widget_ranges_renders(self) -> None:
        config = default_config()
        config.load.rated_power_w = 200_000.0
        config.solver.duration_s = 20_000.0
        config.tank.setpoint_k = 200.0
        config.protection.flow_trip_ratio = 0.03
        config.protection.flow_warning_ratio = 0.04

        app = AppTest.from_file("app.py", default_timeout=20)
        app.session_state["config_json"] = config.model_dump_json()
        app.run()

        self.assertEqual(app.exception, [])
        self.assertEqual(
            _element_by_label(app.number_input, "名义热负载输入 / kW").value,
            200.0,
        )
        self.assertEqual(
            _element_by_label(app.number_input, "仿真时长 / s").value,
            20_000.0,
        )
        self.assertAlmostEqual(
            _element_by_label(app.number_input, "温度设定值 / °C").value,
            -73.15,
        )

    def test_form_exposes_coolant_metadata_confirmation_and_honest_cadence_text(self) -> None:
        app = AppTest.from_file("app.py", default_timeout=20).run()

        labels = {item.label for item in app.number_input}
        self.assertTrue(
            {
                "冷却液冻结点 / °C",
                "冷却液参考压力 / bar(a)",
                "冷却液后备密度 / kg·m⁻³",
                "冷却液后备比热 / J·kg⁻¹·K⁻¹",
                "低流量警告比",
                "低流量跳机比",
                "保存记录筛选间隔 / s",
            }.issubset(labels)
        )
        self.assertTrue(any("不会推断" in item.value for item in app.warning))
        self.assertTrue(any("确认" in item.label for item in app.checkbox))
        self.assertTrue(
            any(
                "控制/事件/终点节点" in item.value and "不创建更密" in item.value
                for item in app.caption
            )
        )

        app.radio[0].set_value("六场景动态仿真").run()
        self.assertTrue(any("保存样本" in item.value and "300 s" in item.value for item in app.info))

    def test_custom_precision_renders_and_survives_unrelated_submit_exactly(self) -> None:
        config = default_config()
        original = (3.0e-6, 4.0e-8, 7.25)
        config.solver.rtol, config.solver.atol, config.solver.max_step_s = original
        app = AppTest.from_file("app.py", default_timeout=20)
        app.session_state["config_json"] = config.model_dump_json()
        app.run()

        selector = _element_by_label(app.selectbox, "积分精度")
        self.assertEqual(selector.value, CUSTOM_PRECISION_OPTION)
        _element_by_label(app.number_input, "名义热负载输入 / kW").set_value(4.5)
        _element_by_label(app.button, "应用并校验参数").click().run()

        self.assertEqual(app.exception, [])
        saved = SimulationConfig.model_validate_json(app.session_state["config_json"])
        self.assertEqual(
            (saved.solver.rtol, saved.solver.atol, saved.solver.max_step_s),
            original,
        )


class IncompleteResultHonestyTests(unittest.TestCase):
    def test_app_marks_partial_failure_and_replaces_completed_kpis_with_nan(self) -> None:
        config = default_config()
        config.solver.duration_s = 17.0
        frame = _result_frame()
        result = SimulationResult(
            frame,
            {"completed": False, "resolved_event_time_s": None},
            [],
            _diagnostics(success=False, message="synthetic solver failure"),
        )
        with patch("liquid_cooling_sim.engine.SimulationEngine.run", return_value=result):
            app = AppTest.from_file("app.py", default_timeout=20)
            app.session_state["config_json"] = config.model_dump_json()
            app.run()
            app.radio[0].set_value("六场景动态仿真").run()
            _element_by_label(app.button, "运行所选场景").click().run()

        self.assertEqual(app.exception, [])
        self.assertTrue(any("未完成（仅部分轨迹诊断）" in item.value for item in app.error))
        self.assertTrue(any("1.000" in item.value and "17.000" in item.value for item in app.error))
        self.assertTrue(any("synthetic solver failure" in item.value for item in app.error))
        self.assertEqual(len(app.metric), 0)
        self.assertTrue(any("部分轨迹诊断" in item.value for item in app.subheader))
        comparison = app.session_state["last_batch"].comparison.iloc[0]
        for column in COMPLETED_KPI_COLUMNS_ZH:
            self.assertTrue(pd.isna(comparison[column]), column)
        self.assertFalse(comparison["成功"])
        self.assertFalse(comparison["完成"])
        self.assertEqual(comparison["状态"], "未完成（仅部分轨迹诊断）")
        self.assertEqual(comparison["末次记录/s"], 1.0)
        self.assertEqual(comparison["求解器消息"], "synthetic solver failure")

    def test_scenario_runner_keeps_failure_diagnostics_but_nan_completed_kpis(self) -> None:
        result = SimulationResult(
            _result_frame(),
            {"completed": False, "resolved_event_time_s": None},
            [],
            _diagnostics(success=True, message="stopped before requested end"),
        )

        class FixedEngine:
            def run(self, config, scenario):
                return result

        config = default_config()
        config.solver.duration_s = 9.0
        batch = ScenarioRunner(engine=FixedEngine()).run(config, ScenarioId.STARTUP_COOLDOWN)
        row = batch.comparison.iloc[0]
        for column in COMPLETED_KPI_COLUMNS:
            self.assertTrue(pd.isna(row[column]), column)
        self.assertTrue(row["success"])
        self.assertFalse(row["completed"])
        self.assertEqual(row["status"], "incomplete_partial_diagnostic")
        self.assertEqual(row["end_time_s"], 1.0)
        self.assertEqual(row["requested_duration_s"], 9.0)
        self.assertEqual(row["solver_message"], "stopped before requested end")
        self.assertEqual(row["solver_method"], "BDF")
        self.assertEqual(row["mass_drift_fraction"], 0.001)
        self.assertEqual(row["energy_residual_fraction"], 0.002)


class EventAndDwellSemanticsTests(unittest.TestCase):
    def test_runner_prefers_resolved_implicit_midpoint_and_honors_explicit_none(self) -> None:
        frame = _result_frame(
            times=(0.0, 5.0, 10.0),
            tank_temperatures=(303.15, 298.15, 293.15),
        )
        spec = ScenarioSpec(
            id=ScenarioId.LOAD_STEP,
            duration_s=10.0,
            event_time_s=None,
            label="implicit midpoint",
        )

        for resolved, expected_peak in ((5.0, 5.0), (None, 10.0)):
            with self.subTest(resolved=resolved):
                result = SimulationResult(
                    frame,
                    {"completed": True, "resolved_event_time_s": resolved},
                    [],
                    _diagnostics(success=True, message="completed"),
                )

                class FixedEngine:
                    def run(self, config, scenario):
                        return result

                with patch(
                    "liquid_cooling_sim.scenarios.build_scenario_specs",
                    return_value=[spec],
                ):
                    batch = ScenarioRunner(engine=FixedEngine()).run(
                        default_config(),
                        ScenarioId.LOAD_STEP,
                    )
                self.assertEqual(
                    batch.comparison["peak_absolute_error_k"].iloc[0],
                    expected_peak,
                )

    def test_app_comparison_uses_resolved_implicit_midpoint(self) -> None:
        config = default_config()
        config.solver.duration_s = 10.0
        frame = _result_frame(
            times=(0.0, 5.0, 10.0),
            tank_temperatures=(303.15, 298.15, 293.15),
        )
        result = SimulationResult(
            frame,
            {"completed": True, "resolved_event_time_s": 5.0},
            [],
            _diagnostics(success=True, message="completed"),
        )
        spec = ScenarioSpec(
            id=ScenarioId.LOAD_STEP,
            duration_s=10.0,
            event_time_s=None,
            label="implicit midpoint app",
        )
        with (
            patch(
                "liquid_cooling_sim.scenarios.build_scenario_specs",
                return_value=[spec],
            ),
            patch("liquid_cooling_sim.engine.SimulationEngine.run", return_value=result),
        ):
            app = AppTest.from_file("app.py", default_timeout=20)
            app.session_state["config_json"] = config.model_dump_json()
            app.run()
            app.radio[0].set_value("六场景动态仿真").run()
            app.selectbox[0].set_value(ScenarioId.LOAD_STEP).run()
            _element_by_label(app.button, "运行所选场景").click().run()

        self.assertEqual(app.exception, [])
        comparison = app.session_state["last_batch"].comparison
        self.assertEqual(comparison["峰值温差/K"].iloc[0], 5.0)

    def test_first_saved_sample_after_dwell_horizon_is_included_in_both_kpis(self) -> None:
        config = default_config()
        setpoint = config.tank.setpoint_k
        frame = _result_frame(
            times=(0.0, 100.0, 299.0, 301.0),
            tank_temperatures=(setpoint, setpoint, setpoint, setpoint + 1.0),
        )

        summary = SimulationEngine._summary(frame, [], config)
        kpis = calculate_kpis(frame, setpoint)

        self.assertTrue(math.isnan(float(summary["stable_time_s"])))
        self.assertTrue(math.isnan(float(kpis["stable_time_s"])))


class HonestTerminologyTests(unittest.TestCase):
    def test_zone_chart_uses_empirical_fixed_zone_wording(self) -> None:
        figure = zone_inventory_figure(_result_frame())

        self.assertIn("经验固定区段比例", figure.layout.title.text)
        self.assertIn("经验固定区段比例", figure.layout.yaxis.title.text)
        self.assertNotIn("移动区", figure.layout.title.text)

    def test_zone_mode_event_message_does_not_claim_moving_topology(self) -> None:
        engine_source = Path("src/liquid_cooling_sim/engine.py").read_text(encoding="utf-8")

        self.assertIn("经验固定分区状态", engine_source)
        self.assertNotIn("移动区模式", engine_source)


if __name__ == "__main__":
    unittest.main()
