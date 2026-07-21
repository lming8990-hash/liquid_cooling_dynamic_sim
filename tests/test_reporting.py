import unittest

import pandas as pd

from liquid_cooling_sim.config import ScenarioId, default_config
from liquid_cooling_sim.display_units import DisplayUnits
from liquid_cooling_sim.engine import EventRecord, ScenarioSpec, SimulationResult, SolverDiagnostics
from liquid_cooling_sim.reporting import build_technical_report
from liquid_cooling_sim.scenarios import ScenarioBatchResult


def diagnostics(
    *,
    success: bool = True,
    pre_projection_energy_error: float = 0.0,
) -> SolverDiagnostics:
    return SolverDiagnostics(
        success=success,
        message="completed" if success else "synthetic failure",
        method="BDF",
        fallback_used=False,
        function_evaluations=10,
        runtime_s=0.2,
        mass_drift_fraction=1.0e-6,
        energy_residual_fraction=2.0e-4,
        configured_charge_error_fraction=0.0,
        maximum_pre_projection_energy_error_fraction=(
            pre_projection_energy_error
        ),
    )


def report_batch(
    *,
    flow_ratio: float = 1.0,
    freeze_margin_k: float = 20.0,
    completed: bool = True,
    protection_enabled: bool = True,
    model_limit: bool = False,
    cycle_points: bool = False,
) -> tuple[ScenarioBatchResult, object]:
    config = default_config()
    config.solver.duration_s = 2.0
    flow_m3_s = config.pump.nominal_flow_m3_s * flow_ratio
    frame = pd.DataFrame(
        {
            "time_s": [0.0, 1.0, 2.0],
            "tank_temperature_k": [294.15, 293.65, 293.25],
            "freeze_margin_k": [freeze_margin_k] * 3,
            "low_pressure_pa": [300_000.0] * 3,
            "high_pressure_pa": [1_100_000.0] * 3,
            "flow_m3_s": [flow_m3_s] * 3,
            "eev_opening": [0.3, 0.4, 0.5],
            "hot_gas_opening": [0.0, 0.0, 0.0],
        }
    )
    if cycle_points:
        frame["compressor_path_active"] = [False, True, True]
        frame["compressor_suction_temperature_k"] = [278.15, 279.15, 280.15]
        frame["compressor_discharge_temperature_k"] = [340.15, 341.15, 342.15]
        frame["condenser_outlet_temperature_k"] = [310.15, 309.15, 308.15]
        frame["eev_inlet_temperature_k"] = [310.15, 309.15, 308.15]
        frame["eev_outlet_temperature_k"] = [270.15, 270.65, 271.15]
        frame["eev_inlet_enthalpy_j_kg"] = [250_000.0] * 3
        frame["eev_outlet_enthalpy_j_kg"] = [250_000.0] * 3
    result = SimulationResult(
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
        diagnostics(success=completed),
    )
    spec = ScenarioSpec(
        id=ScenarioId.STARTUP_COOLDOWN,
        duration_s=2.0,
        label="测试工况",
        protection_enabled=protection_enabled,
    )
    batch = ScenarioBatchResult(
        ScenarioId.STARTUP_COOLDOWN,
        {"测试工况": result},
        pd.DataFrame(),
        {"测试工况": spec},
    )
    return batch, config


def physical_report_batch(
    *,
    completed: bool = True,
    events: list[EventRecord] | None = None,
) -> tuple[ScenarioBatchResult, object]:
    config = default_config()
    config.solver.duration_s = 120.0
    config.controller.eev_superheat.enabled = True
    times = list(range(0, 121, 10))
    count = len(times)
    condenser_outlet_k = config.ambient_temperature_k + 5.0
    frame = pd.DataFrame(
        {
            "time_s": times,
            "tank_temperature_k": [config.tank.setpoint_k] * count,
            "freeze_margin_k": [20.0] * count,
            "low_pressure_pa": [300_000.0] * count,
            "high_pressure_pa": [1_100_000.0] * count,
            "flow_m3_s": [config.pump.nominal_flow_m3_s] * count,
            "eev_opening": [0.4] * count,
            "hot_gas_opening": [0.0] * count,
            "compressor_path_active": [True] * count,
            "compressor_suction_temperature_k": [280.15] * count,
            "compressor_discharge_temperature_k": [340.15] * count,
            "condenser_outlet_temperature_k": [condenser_outlet_k] * count,
            "eev_inlet_temperature_k": [condenser_outlet_k] * count,
            "eev_outlet_temperature_k": [278.15] * count,
            "eev_inlet_enthalpy_j_kg": [250_000.0] * count,
            "eev_outlet_enthalpy_j_kg": [250_000.0] * count,
            "eev_outlet_vapor_quality": [0.2] * count,
            "eev_refrigerant_mass_flow_kg_s": [0.01] * count,
            "superheat_k": [5.0] * count,
            "subcool_k": [3.0] * count,
            "condenser_air_heat_w": [4000.0] * count,
        }
    )
    result = SimulationResult(
        frame,
        {"completed": completed, "resolved_event_time_s": None},
        events or [],
        diagnostics(success=completed),
    )
    spec = ScenarioSpec(
        id=ScenarioId.STARTUP_COOLDOWN,
        duration_s=120.0,
        label="物理报告工况",
    )
    batch = ScenarioBatchResult(
        ScenarioId.STARTUP_COOLDOWN,
        {"物理报告工况": result},
        pd.DataFrame(),
        {"物理报告工况": spec},
    )
    return batch, config


class TechnicalReportTests(unittest.TestCase):
    def test_invalid_load_step_is_not_reported_as_performance_failure(self) -> None:
        config = default_config()
        config.solver.duration_s = 120.0
        times = [0.0, 30.0, 60.0, 90.0, 100.0, 110.0, 120.0]
        count = len(times)
        frame = pd.DataFrame(
            {
                "time_s": times,
                "tank_temperature_k": [config.tank.setpoint_k] * count,
                "freeze_margin_k": [20.0] * count,
                "low_pressure_pa": [300_000.0] * count,
                "high_pressure_pa": [1_100_000.0] * count,
                "flow_m3_s": [config.pump.nominal_flow_m3_s] * count,
                "eev_opening": [0.3] * count,
                "hot_gas_opening": [0.0] * count,
                "compressor_running": [True, True, True, False, True, True, True],
                "compressor_request": [True] * count,
                "compressor_request_blocked": [False] * count,
                "compressor_refrigerant_mass_flow_kg_s": [0.008] * count,
                "pid_output": [0.2, 0.2, 0.2, 0.2, 0.3, 0.3, 0.3],
                "evaporator_heat_w": [2000.0, 2000.0, 2000.0, 2000.0, 2200.0, 2200.0, 2200.0],
            }
        )
        result = SimulationResult(
            frame,
            {
                "completed": True,
                "resolved_event_time_s": 90.0,
                "initialization_steady": True,
            },
            [],
            diagnostics(pre_projection_energy_error=0.01),
        )
        spec = ScenarioSpec(
            id=ScenarioId.LOAD_STEP,
            duration_s=120.0,
            event_time_s=90.0,
            label="测试阶跃",
        )
        batch = ScenarioBatchResult(
            ScenarioId.LOAD_STEP,
            {"测试阶跃": result},
            pd.DataFrame(),
            {"测试阶跃": spec},
        )

        report = build_technical_report(batch, config, "测试阶跃")
        metrics = dict(report.metrics)
        text = report.to_markdown()

        self.assertIn("试验无效（不是性能不合格）", report.verdict)
        self.assertIn("负载阶跃试验有效性与动态响应", text)
        self.assertEqual(metrics["IAE"], "不发布（试验无效）")
        self.assertEqual(metrics["恢复时间"], "不发布（试验无效）")
        self.assertEqual(metrics["EEV 开度结论"], "不发布（试验无效）")
        self.assertIn("投影前质量/能量误差", text)

    def test_complete_safe_run_is_worded_as_threshold_observation_not_acceptance(self) -> None:
        batch, config = report_batch()

        report = build_technical_report(batch, config, "测试工况")
        markdown = report.to_markdown()

        self.assertIn("未见配置保护阈值越界", report.verdict)
        self.assertIn("技术摘要", markdown)
        self.assertIn("限制、不确定性与稳健性", markdown)
        self.assertNotIn("设备合格", markdown)
        self.assertNotIn("选型通过", markdown)

    def test_direct_loop_report_discloses_topology_inventory_and_limit(self) -> None:
        batch, config = report_batch()
        config.tank.in_loop = False
        config.tank.direct_loop_volume_m3 = 0.0025

        report = build_technical_report(batch, config, "测试工况")
        markdown = report.to_markdown()

        self.assertIn("水箱旁通直通循环", markdown)
        self.assertIn("有效等效液体库存 2.5 L", markdown)
        self.assertIn("回路供液温度由", markdown)
        self.assertNotIn("水箱温度由", markdown)
        self.assertIn("不包含管路分布温差、输运延迟或局部热漏", markdown)

    def test_warning_and_trip_thresholds_receive_distinct_verdicts(self) -> None:
        warning_batch, config = report_batch(flow_ratio=0.60)
        risk_batch, _ = report_batch(flow_ratio=0.40)

        warning = build_technical_report(warning_batch, config, "测试工况")
        risk = build_technical_report(risk_batch, config, "测试工况")

        self.assertIn("预警", warning.verdict)
        self.assertIn("风险", risk.verdict)

    def test_model_state_limit_is_an_attention_verdict_with_calibration_warning(self) -> None:
        batch, config = report_batch(model_limit=True)

        report = build_technical_report(batch, config, "测试工况")
        text = report.to_markdown()

        self.assertIn("模型状态限幅", report.verdict)
        self.assertIn("重新标定充注量", text)
        self.assertIn("不等于 R410A 等替代冷媒已经完成参数标定", text)

    def test_incomplete_run_does_not_claim_complete_recovery_kpi(self) -> None:
        batch, config = report_batch(completed=False)

        report = build_technical_report(batch, config, "测试工况")
        metrics = dict(report.metrics)

        self.assertIn("不完整", report.verdict)
        self.assertEqual(metrics["恢复时间"], "不可判定")
        self.assertTrue(any("轨迹不完整" in item for item in report.limitations))

    def test_incomplete_cycle_never_claims_physical_gate_passed(self) -> None:
        batch, config = physical_report_batch(completed=False)

        report = build_technical_report(batch, config, "物理报告工况")
        cycle_finding = next(
            finding
            for finding in report.findings
            if finding.title == "制冷循环点位状态"
        )

        self.assertIsNone(report.assessment.physical_plausibility_passed)
        self.assertEqual(report.assessment.physical_plausibility_level, "incomplete")
        self.assertIn("不可判定：轨迹不完整", cycle_finding.evidence)
        self.assertNotIn("持续运行物理门槛通过", cycle_finding.evidence)

    def test_missing_completion_contract_never_claims_physical_gate_passed(self) -> None:
        batch, config = physical_report_batch(completed=True)
        result = batch.runs["物理报告工况"]
        result.summary.pop("completed")

        report = build_technical_report(batch, config, "物理报告工况")

        self.assertIsNone(report.assessment.physical_plausibility_passed)
        self.assertEqual(report.assessment.trajectory_level, "incomplete")
        self.assertIn("不完整", report.verdict)

    def test_recovered_physical_attention_propagates_to_overall_verdict(self) -> None:
        events = [
            EventRecord(
                1.0,
                "eev_low_superheat_override",
                "warning",
                "低过热度关阀。",
            ),
            EventRecord(
                6.0,
                "eev_low_superheat_recovered",
                "info",
                "低过热度恢复。",
            ),
        ]
        batch, config = physical_report_batch(events=events)

        report = build_technical_report(batch, config, "物理报告工况")

        self.assertEqual(report.assessment.physical_plausibility_level, "attention")
        self.assertIn("已恢复的制冷循环瞬态越界", report.verdict)
        self.assertNotIn("未见配置保护阈值越界", report.verdict)

    def test_report_labels_point_one_k_superheat_as_model_boundary(self) -> None:
        batch, config = physical_report_batch()
        result = batch.runs["物理报告工况"]
        frame = result.time_series.copy()
        frame.loc[0, "superheat_k"] = 0.1
        batch.runs["物理报告工况"] = SimulationResult(
            frame,
            result.summary,
            result.events,
            result.diagnostics,
        )

        report = build_technical_report(batch, config, "物理报告工况")
        cycle_finding = next(
            finding
            for finding in report.findings
            if finding.title == "制冷循环点位状态"
        )

        self.assertIn("模型下边界", cycle_finding.evidence)
        self.assertIn("不作为精确物理预测", cycle_finding.evidence)

    def test_report_preserves_and_interprets_negative_signed_cycle_margins(self) -> None:
        batch, config = physical_report_batch()
        result = batch.runs["物理报告工况"]
        frame = result.time_series.copy()
        frame["superheat_k"] = -0.75
        frame["subcool_k"] = -1.50
        batch.runs["物理报告工况"] = SimulationResult(
            frame,
            result.summary,
            result.events,
            result.diagnostics,
        )

        report = build_technical_report(batch, config, "物理报告工况")
        cycle_finding = next(
            finding
            for finding in report.findings
            if finding.title == "制冷循环点位状态"
        )

        self.assertEqual(cycle_finding.level, "risk")
        self.assertIn("-0.75 K", cycle_finding.evidence)
        self.assertIn("-1.50 K", cycle_finding.evidence)
        self.assertIn("负过热", cycle_finding.evidence)
        self.assertIn("负过冷", cycle_finding.evidence)
        self.assertNotIn("模型下边界", cycle_finding.evidence)

    def test_sustained_negative_subcool_is_a_physical_risk_not_zero_margin(self) -> None:
        batch, config = physical_report_batch()
        result = batch.runs["物理报告工况"]
        frame = result.time_series.copy()
        frame["subcool_k"] = -1.50
        batch.runs["物理报告工况"] = SimulationResult(
            frame,
            result.summary,
            result.events,
            result.diagnostics,
        )

        report = build_technical_report(batch, config, "物理报告工况")
        cycle_finding = next(
            finding
            for finding in report.findings
            if finding.title == "制冷循环点位状态"
        )

        self.assertFalse(report.assessment.physical_plausibility_passed)
        self.assertIn("持续运行过冷度", cycle_finding.evidence)
        self.assertIn("-1.50 K", cycle_finding.evidence)
        self.assertIn("负过冷", cycle_finding.evidence)

    def test_disabled_protection_and_selected_units_are_explicit(self) -> None:
        batch, config = report_batch(flow_ratio=0.40, protection_enabled=False)

        report = build_technical_report(
            batch,
            config,
            "测试工况",
            DisplayUnits(temperature="°F", pressure="psi(a)", time="min"),
        )
        text = report.to_markdown()

        self.assertIn("关闭了最终保护否决", text)
        self.assertIn("仅用于仿真分析", text)
        self.assertIn("Δ°F", text)
        self.assertIn("psi(a)", text)

    def test_cycle_point_evidence_and_zero_dimensional_limit_enter_markdown(self) -> None:
        batch, config = report_batch(cycle_points=True)

        report = build_technical_report(
            batch,
            config,
            "测试工况",
            DisplayUnits(temperature="°F", enthalpy="Btu/lb"),
        )
        text = report.to_markdown()

        self.assertIn("制冷循环点位状态", text)
        self.assertIn("排气最高温度", text)
        self.assertIn("Btu·lb⁻¹", text)
        self.assertIn("P-H 等焓重建", text)
        self.assertIn("零容积连接", text)
        self.assertIn("无冷媒流量时", text)


    def test_missing_superheat_is_reported_without_breaking_legacy_cycle_frames(
        self,
    ) -> None:
        batch, config = report_batch(cycle_points=True)

        report = build_technical_report(batch, config, next(iter(batch.runs)))

        cycle_finding = next(
            finding
            for finding in report.findings
            if "superheat_k" in finding.evidence
        )
        self.assertIn("superheat_k", cycle_finding.evidence)

    def test_missing_superheat_is_attention_when_independent_eev_control_is_enabled(
        self,
    ) -> None:
        batch, config = report_batch(cycle_points=True)
        config.controller.eev_superheat.enabled = True

        report = build_technical_report(batch, config, next(iter(batch.runs)))

        cycle_finding = next(
            finding
            for finding in report.findings
            if "superheat_k" in finding.evidence
        )
        self.assertEqual(cycle_finding.level, "attention")


if __name__ == "__main__":
    unittest.main()
