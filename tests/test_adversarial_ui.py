import io
import json
import unittest
import zipfile

import pandas as pd
from streamlit.testing.v1 import AppTest

from liquid_cooling_sim.config import (
    RefrigerationCycleMode,
    ScenarioId,
    default_config,
)
from liquid_cooling_sim.engine import ScenarioSpec, SimulationResult, SolverDiagnostics
from liquid_cooling_sim.export import build_result_archive
from liquid_cooling_sim.reporting import assess_result, build_technical_report
from liquid_cooling_sim.scenarios import ScenarioBatchResult


def by_label(elements, label):
    return next(item for item in elements if item.label == label)


def synthetic_result(
    *,
    mass_drift: float = 0.0,
    energy_residual: float = 0.0,
    charge_error: float = 0.0,
    pre_projection_mass_error: float = 0.0,
    pre_projection_energy_error: float = 0.0,
    projection_correction_norm: float = 0.0,
) -> SimulationResult:
    frame = pd.DataFrame(
        {
            "time_s": [0.0, 2.0, 4.0],
            "tank_temperature_k": [303.15, 303.10, 303.03],
            "load_temperature_k": [304.15, 304.10, 304.05],
            "evaporator_wall_min_k": [285.15, 285.30, 285.50],
            "condenser_wall_mean_k": [313.15, 313.30, 313.50],
            "freeze_margin_k": [36.0, 36.15, 36.35],
            "low_pressure_pa": [300_000.0, 310_000.0, 320_000.0],
            "high_pressure_pa": [1_100_000.0, 1_150_000.0, 1_200_000.0],
            "flow_m3_s": [10.0 / 60_000.0] * 3,
            "flow_l_min": [10.0] * 3,
            "eev_opening": [0.3, 0.4, 0.5],
            "hot_gas_opening": [0.0, 0.0, 0.0],
            "compressor_speed_fraction": [0.5, 0.7, 0.8],
            "compressor_request": [True, True, True],
            "compressor_running": [True, True, True],
            "compressor_request_blocked": [False, False, False],
            "compressor_lockout_remaining_s": [0.0, 0.0, 0.0],
            "evaporator_two_phase_fraction": [0.7, 0.65, 0.6],
            "condenser_superheat_fraction": [0.2, 0.25, 0.3],
            "condenser_two_phase_fraction": [0.6, 0.55, 0.5],
            "refrigerant_mass_kg": [1.1498, 1.1498, 1.1498],
            "superheat_k": [5.0, 5.5, 6.0],
            "subcool_k": [3.0, 3.2, 3.4],
            "alarms": ["", "", ""],
        }
    )
    diagnostics = SolverDiagnostics(
        success=True,
        message="completed",
        method="BDF",
        fallback_used=False,
        function_evaluations=10,
        runtime_s=0.2,
        mass_drift_fraction=mass_drift,
        energy_residual_fraction=energy_residual,
        configured_charge_error_fraction=charge_error,
        maximum_pre_projection_mass_error_fraction=pre_projection_mass_error,
        maximum_pre_projection_energy_error_fraction=pre_projection_energy_error,
        maximum_projection_correction_norm=projection_correction_norm,
    )
    return SimulationResult(
        frame,
        {
            "completed": True,
            "resolved_event_time_s": None,
            "model_state_limit_active": False,
        },
        [],
        diagnostics,
    )


def startup_batch(result: SimulationResult | None = None):
    config = default_config()
    config.solver.duration_s = 4.0
    result = result or synthetic_result()
    spec = ScenarioSpec(
        id=ScenarioId.STARTUP_COOLDOWN,
        duration_s=4.0,
        label="启动降温",
    )
    batch = ScenarioBatchResult(
        ScenarioId.STARTUP_COOLDOWN,
        {"启动降温": result},
        pd.DataFrame({"工况": ["启动降温"], "状态": ["完成"]}),
        {"启动降温": spec},
    )
    return config, batch


class IndependentAssessmentTests(unittest.TestCase):
    def test_startup_goal_is_not_conflated_with_trajectory_completion(self) -> None:
        config, batch = startup_batch()
        result = batch.runs["启动降温"]

        assessment = assess_result(result, config, ScenarioId.STARTUP_COOLDOWN)
        report = build_technical_report(batch, config, "启动降温")

        self.assertEqual(assessment.trajectory_level, "within")
        self.assertIn("轨迹完整", assessment.trajectory_status)
        self.assertEqual(assessment.goal_level, "attention")
        self.assertIn("目标未达成", assessment.goal_status)
        self.assertIn("场景目标未达成", report.verdict)
        self.assertIn("保存轨迹未见配置保护阈值越界", report.verdict)
        self.assertIn("判定矩阵", report.to_markdown())

    def test_numerical_quality_failure_downgrades_report(self) -> None:
        cases = {
            "终态守恒": {
                "mass_drift": 2.0e-4,
                "energy_residual": 3.0e-3,
                "charge_error": 3.0e-4,
            },
            "投影前质量": {"pre_projection_mass_error": 1.1e-2},
            "投影前能量": {"pre_projection_energy_error": 1.1e-2},
            "投影修正量": {"projection_correction_norm": 5.1e-1},
        }
        for name, values in cases.items():
            with self.subTest(gate=name):
                config, batch = startup_batch(synthetic_result(**values))
                report = build_technical_report(batch, config, "启动降温")

                self.assertFalse(report.assessment.numerical_quality_passed)
                self.assertEqual(report.assessment.numerical_quality_level, "risk")
                self.assertIn("数值质量不合格", report.verdict)
                self.assertIn("工程判定不可用", report.verdict)

    def test_nonfinite_projection_diagnostic_is_not_accepted_as_passing(self) -> None:
        config, batch = startup_batch(
            synthetic_result(pre_projection_mass_error=float("nan"))
        )

        assessment = assess_result(
            batch.runs["启动降温"],
            config,
            ScenarioId.STARTUP_COOLDOWN,
        )

        self.assertIsNone(assessment.numerical_quality_passed)
        self.assertEqual(assessment.numerical_quality_level, "incomplete")
        self.assertIn("非有限", assessment.numerical_quality_status)


class ProtectionAndArchiveTests(unittest.TestCase):
    def test_global_protection_disable_is_visible_on_every_page_and_requires_confirmation(self) -> None:
        config = default_config()
        config.protection.enabled = False
        app = AppTest.from_file("app.py", default_timeout=30)
        app.session_state["config_json"] = config.model_dump_json()
        app.run()

        for page in ("基础参数", "六场景动态仿真", "求解诊断", "解读报告"):
            with self.subTest(page=page):
                app.radio[0].set_value(page).run()
                self.assertTrue(
                    any("最终保护否决已禁用" in item.value for item in app.error)
                )

        app.radio[0].set_value("六场景动态仿真").run()
        run_button = by_label(app.button, "运行所选场景")
        self.assertTrue(run_button.disabled)
        confirmation = by_label(
            app.checkbox,
            "我确认本次运行仅用于保护禁用风险分析",
        )
        confirmation.set_value(True).run()
        self.assertFalse(by_label(app.button, "运行所选场景").disabled)

    def test_manifest_records_disabled_protection_and_batch_identity(self) -> None:
        config, batch = startup_batch()
        config.protection.enabled = False

        archive = build_result_archive(
            config,
            batch,
            batch_metadata={
                "run_id": "run-fixed-001",
                "created_at_utc": "2026-07-17T00:00:00Z",
            },
        )

        with zipfile.ZipFile(io.BytesIO(archive)) as package:
            manifest = json.loads(package.read("manifest.json"))
        self.assertTrue(manifest["protection_disabled"])
        self.assertEqual(manifest["protection_disabled_runs"], ["启动降温"])
        self.assertEqual(manifest["run_id"], "run-fixed-001")
        self.assertEqual(
            manifest["batch_created_at_utc"],
            "2026-07-17T00:00:00Z",
        )


class ResultIdentityAndStaleBatchTests(unittest.TestCase):
    def _seeded_app(self, result: SimulationResult | None = None) -> AppTest:
        config, batch = startup_batch(result)
        app = AppTest.from_file("app.py", default_timeout=30)
        app.session_state["config_json"] = config.model_dump_json()
        app.session_state["last_batch_config_json"] = config.model_dump_json()
        app.session_state["last_batch"] = batch
        app.session_state["last_batch_metadata"] = {
            "run_id": "run-visible-123",
            "created_at_utc": "2026-07-17T01:02:03Z",
        }
        app.run()
        app.radio[0].set_value("六场景动态仿真").run()
        return app

    def test_result_page_shows_identity_and_four_independent_statuses(self) -> None:
        app = self._seeded_app()

        self.assertEqual(app.exception, [])
        self.assertTrue(
            any(
                "结果批次身份" in item.value
                and "run-visible-123" in item.value
                and "配置短哈希" in item.value
                for item in app.info
            )
        )
        subheaders = {item.value for item in app.subheader}
        self.assertIn("结果判定矩阵", subheaders)
        self.assertTrue(any("目标未达成" in item.value for item in app.warning))
        self.assertTrue(any("数值质量通过" in item.value for item in app.success))

    def test_scenario_switch_hides_old_batch_until_explicitly_confirmed(self) -> None:
        app = self._seeded_app()
        by_label(app.selectbox, "选择场景").set_value(ScenarioId.LOAD_STEP).run()

        self.assertTrue(any("旧批次默认隐藏" in item.value for item in app.warning))
        self.assertNotIn("KPI 对比", {item.value for item in app.subheader})
        self.assertEqual(len(app.get("plotly_chart")), 0)

        by_label(app.checkbox, "明确查看旧批次：启动降温").set_value(True).run()

        self.assertIn("KPI 对比", {item.value for item in app.subheader})
        self.assertGreater(len(app.get("plotly_chart")), 0)

    def test_overview_uses_current_topology_but_keeps_archived_evidence_after_edits(
        self,
    ) -> None:
        archived_config, batch = startup_batch()
        archived_config.tank.in_loop = False
        archived_config.tank.direct_loop_volume_m3 = 0.003
        archived_config.controller.control_period_s = 2.0

        app = AppTest.from_file("app.py", default_timeout=30)
        app.session_state["config_json"] = archived_config.model_dump_json()
        app.session_state["last_batch_config_json"] = archived_config.model_dump_json()
        app.session_state["last_batch"] = batch
        app.session_state["last_batch_metadata"] = {
            "run_id": "run-archived-config-001",
            "created_at_utc": "2026-07-21T00:00:00Z",
        }
        app.run()

        current_config = archived_config.model_copy(deep=True)
        current_config.tank.in_loop = True
        current_config.controller.control_period_s = 7.0
        app.session_state["config_json"] = current_config.model_dump_json()
        app.run()

        self.assertEqual(app.exception, [])
        self.assertTrue(
            any(
                "结构图按已保存的新配置显示" in item.value
                and "KPI 仍来自最近一次仿真批次" in item.value
                for item in app.warning
            )
        )

        chart_specs = [
            json.loads(element.proto.spec) for element in app.get("plotly_chart")
        ]
        architecture = next(
            chart
            for chart in chart_specs
            if any(
                "液体回路 ·" in str(annotation.get("text", ""))
                for annotation in chart.get("layout", {}).get("annotations", [])
            )
        )
        architecture_text = " ".join(
            str(annotation.get("text", ""))
            for annotation in architecture["layout"]["annotations"]
        )
        self.assertIn("液体回路 · 水箱参与", architecture_text)
        self.assertIn("混合水箱", architecture_text)
        self.assertNotIn("直通回路<br>等效库存 3 L", architecture_text)

        status_rows = [
            item.value
            for item in app.markdown
            if "lc-sidebar-row" in item.value
        ]
        control_period_row = next(
            item for item in status_rows if "控制周期" in item
        )
        self.assertIn("<strong>2 s</strong>", control_period_row)
        self.assertNotIn("<strong>7 s</strong>", control_period_row)

    def test_system_equivalent_edit_uses_current_topology_but_keeps_saved_evidence(
        self,
    ) -> None:
        archived_config, batch = startup_batch()
        app = AppTest.from_file("app.py", default_timeout=30)
        app.session_state["config_json"] = archived_config.model_dump_json()
        app.session_state["last_batch_config_json"] = (
            archived_config.model_dump_json()
        )
        app.session_state["last_batch"] = batch
        app.session_state["last_batch_metadata"] = {
            "run_id": "run-before-auto-cascade-preview",
            "created_at_utc": "2026-07-22T00:00:00Z",
        }
        app.run()

        preview_config = archived_config.model_copy(deep=True)
        preview_config.cycle.mode = RefrigerationCycleMode.AUTO_CASCADE
        preview_config.cycle.auto_cascade.total_charge_kg = 1.6
        app.session_state["config_json"] = preview_config.model_dump_json()
        app.run()

        self.assertEqual(app.exception, [])
        self.assertTrue(
            any(
                "结构图按已保存的新配置显示" in item.value
                and "KPI 仍来自最近一次仿真批次" in item.value
                for item in app.warning
            )
        )
        summary_html = next(
            item.value
            for item in app.markdown
            if item.value.startswith("<div class='lc-overview-grid'>")
        )
        self.assertIn("R134a 55% + R23 45%", summary_html)
        self.assertIn("1.600", summary_html)

        chart_specs = [
            json.loads(element.proto.spec) for element in app.get("plotly_chart")
        ]
        architecture = next(
            chart
            for chart in chart_specs
            if any(
                "自复叠单一总充注" in str(annotation.get("text", ""))
                for annotation in chart.get("layout", {}).get("annotations", [])
            )
        )
        architecture_text = " ".join(
            str(annotation.get("text", ""))
            for annotation in architecture["layout"]["annotations"]
        )
        self.assertIn("高压相分离器", architecture_text)
        self.assertNotIn("单级完整瞬态", architecture_text)

        key_status = next(
            item.value
            for item in app.dataframe
            if list(item.value.columns) == ["参数", "当前值", "最近趋势"]
        )
        self.assertNotEqual(key_status.loc[0, "当前值"], "--")

    def test_numerical_quality_failure_is_red_on_result_page(self) -> None:
        app = self._seeded_app(
            synthetic_result(
                mass_drift=2.0e-4,
                energy_residual=3.0e-3,
                charge_error=3.0e-4,
            )
        )

        self.assertTrue(any("数值质量不合格" in item.value for item in app.error))


if __name__ == "__main__":
    unittest.main()
