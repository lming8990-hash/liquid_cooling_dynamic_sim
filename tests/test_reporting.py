import unittest
from unittest.mock import patch

import pandas as pd

from liquid_cooling_sim.config import (
    RefrigerationCycleMode,
    ScenarioId,
    default_config,
)
from liquid_cooling_sim.display_units import DisplayUnits
from liquid_cooling_sim.engine import EventRecord, ScenarioSpec, SimulationResult, SolverDiagnostics
from liquid_cooling_sim.reporting import (
    assess_cycle_physical_plausibility,
    build_technical_report,
)
from liquid_cooling_sim.scenarios import LoadStepTrialAssessment, ScenarioBatchResult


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


def valid_load_step_assessment_without_new_steady_state() -> LoadStepTrialAssessment:
    return LoadStepTrialAssessment(
        trial_valid=True,
        invalid_reasons=(),
        baseline_passed=True,
        baseline_duration_s=30.0,
        baseline_band_fraction=1.0,
        baseline_temperature_slope_k_s=0.0,
        baseline_temperature_span_k=0.0,
        baseline_compressor_on_fraction=1.0,
        event_compressor_online_passed=True,
        event_compressor_running=True,
        event_compressor_requested=True,
        event_compressor_request_blocked=False,
        event_compressor_mass_flow_kg_s=0.01,
        numerical_quality_passed=True,
        model_limits_clear=True,
        protection_clear=True,
        response_passed=True,
        pid_output_rise=0.1,
        evaporator_capacity_rise_w=500.0,
        evaporator_capacity_rise_fraction=0.2,
        compressor_mass_flow_rise_kg_s=0.002,
        compressor_mass_flow_rise_fraction=0.2,
        excursion_detected=True,
        peak_detected=True,
        recovery_status="returned_to_band_without_required_dwell",
        recovery_time_s=float("nan"),
        iae_eligible=True,
        eev_conclusion_eligible=False,
        new_steady_state_passed=False,
        new_steady_state_status="short_term_buffered_containment",
        terminal_window_duration_s=60.0,
        terminal_tank_temperature_slope_k_s=0.001,
        terminal_load_temperature_slope_k_s=0.001,
        terminal_tank_temperature_span_k=0.1,
        terminal_load_temperature_span_k=0.1,
        terminal_evaporator_capacity_ratio=0.9,
        terminal_load_storage_fraction=0.1,
        terminal_cold_side_storage_fraction=0.1,
        terminal_storage_sum_fraction=0.2,
        terminal_pid_slope_per_s=0.001,
        terminal_compressor_speed_slope_per_s=0.001,
        terminal_eev_slope_per_s=0.001,
        terminal_refrigerant_mass_imbalance_median_fraction=0.01,
        terminal_refrigerant_mass_imbalance_p95_fraction=0.02,
    )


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
        temperature_finding = next(
            finding
            for finding in report.findings
            if finding.title == "温控响应与误差"
        )
        self.assertIn("IAE 与恢复时间已屏蔽", temperature_finding.evidence)
        self.assertNotIn("IAE 为 nan", temperature_finding.evidence)

    def test_valid_load_step_without_new_steady_state_adds_limitation(self) -> None:
        source_batch, config = report_batch()
        result = source_batch.runs["测试工况"]
        spec = ScenarioSpec(
            id=ScenarioId.LOAD_STEP,
            duration_s=config.solver.duration_s,
            event_time_s=1.0,
            label="测试阶跃",
        )
        batch = ScenarioBatchResult(
            ScenarioId.LOAD_STEP,
            {"测试阶跃": result},
            pd.DataFrame(),
            {"测试阶跃": spec},
        )
        trial = valid_load_step_assessment_without_new_steady_state()

        with patch(
            "liquid_cooling_sim.reporting.assess_load_step_trial",
            return_value=trial,
        ):
            report = build_technical_report(batch, config, "测试阶跃")

        self.assertTrue(
            any("尚未通过末端新热平衡门槛" in item for item in report.limitations)
        )
        temperature_finding = next(
            finding
            for finding in report.findings
            if finding.title == "温控响应与误差"
        )
        self.assertIn("末端新热平衡门槛尚未通过", temperature_finding.evidence)
        self.assertIn("不能单独证明持续制冷能力", temperature_finding.implication)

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

    def test_incomplete_run_only_reports_local_numerical_closure(self) -> None:
        batch, config = report_batch(completed=False)

        report = build_technical_report(batch, config, "测试工况")
        metrics = dict(report.metrics)
        pressure_finding = next(
            finding
            for finding in report.findings
            if finding.title == "流量、冻结与压力裕量"
        )

        self.assertIsNone(report.assessment.numerical_quality_passed)
        self.assertEqual(report.assessment.numerical_quality_level, "incomplete")
        self.assertIn(
            "部分轨迹数值闭合在已保存窗口内未超限",
            report.assessment.numerical_quality_status,
        )
        self.assertNotIn("数值质量通过", report.assessment.numerical_quality_status)
        self.assertNotIn("部分轨迹真实最高高压", metrics)
        self.assertIn("失败前保存样本已观测", pressure_finding.evidence)
        self.assertIn("完整工况压力 KPI 不可判定", pressure_finding.evidence)

    def test_incomplete_run_with_excessive_error_remains_a_numerical_failure(self) -> None:
        batch, config = report_batch(completed=False)
        source = batch.runs["测试工况"]
        batch.runs["测试工况"] = SimulationResult(
            source.time_series,
            source.summary,
            source.events,
            diagnostics(
                success=False,
                pre_projection_energy_error=0.01,
            ),
        )

        report = build_technical_report(batch, config, "测试工况")

        self.assertFalse(report.assessment.numerical_quality_passed)
        self.assertEqual(report.assessment.numerical_quality_level, "risk")
        self.assertIn("投影前能量误差", report.assessment.numerical_quality_status)
        self.assertIn("数值质量门禁", report.verdict)
        self.assertIn("完整 KPI 不可判定", report.verdict)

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

    def test_two_stage_report_uses_last_active_path_instead_of_shutdown_zero(self) -> None:
        batch, config = report_batch()
        config.cycle.mode = RefrigerationCycleMode.TWO_STAGE_COMPRESSION
        frame = batch.runs["测试工况"].time_series
        frame["compressor_path_active"] = [False, True, False]
        frame["low_stage_compressor_power_w"] = [0.0, 800.0, 0.0]
        frame["high_stage_compressor_power_w"] = [0.0, 600.0, 0.0]
        frame["intercooler_heat_rejection_w"] = [0.0, 100.0, 0.0]
        frame["intermediate_pressure_pa"] = [500_000.0, 600_000.0, 700_000.0]
        frame["low_stage_refrigerant_mass_flow_kg_s"] = [0.0, 0.01, 0.0]
        frame["high_stage_refrigerant_mass_flow_kg_s"] = [0.0, 0.01, 0.0]

        report = build_technical_report(batch, config, "测试工况")
        finding = next(
            item
            for item in report.findings
            if item.title == "双级压缩架构与证据等级"
        )

        self.assertIn("末次有效压缩路径样本（t=1.000 s）", finding.evidence)
        self.assertIn("0.800/0.600 kW", finding.evidence)
        self.assertNotIn("0.000/0.000 kW", finding.evidence)
        self.assertIn("p_i、h_i 为连续状态", finding.implication)
        self.assertIn("M_i、U_i", finding.implication)
        self.assertIn("两级质量流与转速惯性分别求解", finding.implication)
        self.assertIn("停机按高压→中压→低压路径均压", finding.implication)
        self.assertNotIn("零容积代数代理", report.to_markdown())
        self.assertTrue(
            any(
                "有限集总中间库存" in limitation
                and "厂家压缩机地图" in limitation
                for limitation in report.limitations
            )
        )

    def test_two_stage_report_without_active_path_is_explicitly_unavailable(self) -> None:
        batch, config = report_batch()
        config.cycle.mode = RefrigerationCycleMode.TWO_STAGE_COMPRESSION

        report = build_technical_report(batch, config, "测试工况")
        finding = next(
            item
            for item in report.findings
            if item.title == "双级压缩架构与证据等级"
        )

        self.assertEqual(finding.level, "incomplete")
        self.assertIn("分级运行证据不可判定", finding.evidence)
        self.assertNotIn("0.000/0.000 kW", finding.evidence)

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

    def test_recovered_condenser_approach_uses_a_complete_final_window(self) -> None:
        batch, config = physical_report_batch()
        result = batch.runs["物理报告工况"]
        frame = result.time_series.copy()
        sink_k = config.effective_condenser_sink_temperature_k
        frame["condenser_outlet_temperature_k"] = [
            sink_k + (0.40 if time_s < 100.0 else 0.60)
            for time_s in frame["time_s"]
        ]
        summary = {
            **result.summary,
            "condenser_approach_violation_seen": True,
            "condenser_approach_violation_recovered": True,
            "condenser_approach_violation_active": False,
            "first_condenser_approach_recovery_time_s": 100.0,
            "control_event_minimum_condenser_approach_k": 0.40,
            "control_event_sustained_minimum_condenser_approach_k": 0.40,
        }

        assessment = assess_cycle_physical_plausibility(
            frame,
            config,
            events=(
                EventRecord(
                    0.0,
                    "condenser_approach_violation",
                    "warning",
                    "synthetic approach excursion",
                ),
                EventRecord(
                    100.0,
                    "condenser_approach_recovered",
                    "info",
                    "synthetic approach recovery",
                ),
            ),
            summary=summary,
        )

        self.assertTrue(assessment.passed)
        self.assertTrue(assessment.transient_excursion_recovered)
        self.assertEqual(assessment.window_start_s, 100.0)
        self.assertGreaterEqual(
            assessment.sustained_minimum_condenser_approach_k,
            config.refrigerant.minimum_condenser_outlet_approach_k,
        )

    def test_two_stage_report_explains_recovered_startup_excursion_before_uncalibrated_scope(
        self,
    ) -> None:
        batch, config = physical_report_batch()
        config.cycle.mode = RefrigerationCycleMode.TWO_STAGE_COMPRESSION
        result = batch.runs["物理报告工况"]
        frame = result.time_series.copy()
        sink_k = config.effective_condenser_sink_temperature_k
        frame["condenser_outlet_temperature_k"] = [
            sink_k + (0.40 if time_s < 100.0 else 0.60)
            for time_s in frame["time_s"]
        ]
        summary = {
            **result.summary,
            "condenser_approach_violation_seen": True,
            "condenser_approach_violation_recovered": True,
            "condenser_approach_violation_active": False,
            "first_condenser_approach_recovery_time_s": 100.0,
            "control_event_minimum_condenser_approach_k": 0.40,
            "control_event_sustained_minimum_condenser_approach_k": 0.40,
        }
        events = (
            EventRecord(
                0.0,
                "condenser_approach_violation",
                "warning",
                "synthetic approach excursion",
            ),
            EventRecord(
                100.0,
                "condenser_approach_recovered",
                "info",
                "synthetic approach recovery",
            ),
        )
        batch.runs["物理报告工况"] = SimulationResult(
            frame,
            summary,
            events,
            result.diagnostics,
        )

        report = build_technical_report(batch, config, "物理报告工况")
        cycle_finding = next(
            finding
            for finding in report.findings
            if finding.title == "制冷循环点位状态"
        )

        self.assertIsNone(report.assessment.physical_plausibility_passed)
        self.assertIn(
            "完整机组物理一致性不可判定",
            report.assessment.physical_plausibility_status,
        )
        self.assertIn("启动瞬态", cycle_finding.implication)
        self.assertIn("持续运行窗口已经恢复", cycle_finding.implication)
        self.assertIn("实机一致性仍因未标定而不可判定", cycle_finding.implication)
        self.assertNotIn("字段或连续运行窗口不足", cycle_finding.implication)

    def test_system_equivalent_cycle_never_publishes_proxy_points_as_physical(self) -> None:
        batch, config = physical_report_batch()
        config.cycle.mode = RefrigerationCycleMode.CASCADE

        report = build_technical_report(batch, config, "物理报告工况")
        text = report.to_markdown()

        self.assertIsNone(report.assessment.physical_plausibility_passed)
        self.assertEqual(report.assessment.physical_plausibility_level, "attention")
        self.assertIn("系统级等效", report.assessment.physical_plausibility_status)
        self.assertIn("高级循环系统级等效运行边界", text)
        self.assertIn("真实高低压", text)
        self.assertFalse(
            any(item.title == "制冷循环点位状态" for item in report.findings)
        )

    def test_all_system_equivalent_modes_publish_scope_metrics_and_calibration_data(self) -> None:
        expectations = {
            RefrigerationCycleMode.PARALLEL_DUAL_CIRCUIT: (
                "A 回路名义充注记账",
                "A/B 回路各自同步",
            ),
            RefrigerationCycleMode.ECONOMIZED_VAPOR_INJECTION: (
                "名义喷气质量比例（代数输入）",
                "喷气口与中间压力节点",
            ),
            RefrigerationCycleMode.CASCADE: (
                "低温级名义充注记账",
                "低温级和高温级各自",
            ),
            RefrigerationCycleMode.AUTO_CASCADE: (
                "配置总组成（总质量分数）",
                "分离器及各支路",
            ),
            RefrigerationCycleMode.TRANSCRITICAL_CO2: (
                "真实跨临界压力已求解",
                "气体冷却器进出口",
            ),
        }
        for mode, (metric_label, calibration_phrase) in expectations.items():
            with self.subTest(mode=mode.value):
                batch, config = physical_report_batch()
                config.cycle.mode = mode
                result = batch.runs["物理报告工况"]
                result.time_series["evaporator_heat_w"] = 3200.0
                result.time_series["compressor_power_w"] = 1100.0
                result.summary.update(
                    {
                        "cycle_mode": mode.value,
                        "support_level": "system_equivalent",
                        "reference_solver_mode": "single_stage",
                        "property_fluid": "R744" if mode == RefrigerationCycleMode.TRANSCRITICAL_CO2 else "R134a",
                        "assumptions": "system-level energy-conserving equivalent",
                        "evi_injection_mass_flow_kg_s": 0.0015,
                        "evi_high_stage_mass_flow_kg_s": 0.0115,
                        "evi_mass_flow_closure_kg_s": 0.0,
                    }
                )

                report = build_technical_report(batch, config, "物理报告工况")
                text = report.to_markdown()
                metric_names = {name for name, _ in report.cycle_equivalent_metrics}

                self.assertIn(metric_label, metric_names)
                self.assertIn("可用结论", dict(report.cycle_scope))
                self.assertIn("不可用结论", dict(report.cycle_scope))
                self.assertIn(
                    calibration_phrase,
                    "；".join(report.calibration_data_requirements),
                )
                self.assertIn("模式专属等效聚合指标", text)
                self.assertIn("升级为真实机组模型所需标定数据", text)
                self.assertIn("不是该高级拓扑的真实冷媒点位", text)
                self.assertIsNone(report.assessment.physical_plausibility_passed)
                self.assertNotIn("物理一致性通过", text)
                self.assertNotIn("完整循环点位已验证", report.verdict)
                self.assertEqual(
                    dict(report.metrics)["真实最高高压"],
                    "不发布（系统级等效未求解真实压力）",
                )

    def test_present_mode_aggregate_fields_are_reported_without_reference_points(self) -> None:
        cases = {
            RefrigerationCycleMode.PARALLEL_DUAL_CIRCUIT: (
                "parallel_equivalent_total_capacity_w",
                "双回路等效总制冷能力（末端）",
            ),
            RefrigerationCycleMode.ECONOMIZED_VAPOR_INJECTION: (
                "evi_equivalent_low_stage_compressor_power_w",
                "等效低段压缩机功率（末端）",
            ),
            RefrigerationCycleMode.CASCADE: (
                "cascade_equivalent_heat_sink_rejection_w",
                "等效热沉排热（末端）",
            ),
            RefrigerationCycleMode.AUTO_CASCADE: (
                "auto_cascade_equivalent_compressor_power_w",
                "等效压缩机功率（末端）",
            ),
            RefrigerationCycleMode.TRANSCRITICAL_CO2: (
                "r744_equivalent_gas_cooler_heat_rejection_w",
                "等效气体冷却器排热（末端）",
            ),
        }
        for mode, (field, label) in cases.items():
            with self.subTest(mode=mode.value):
                batch, config = physical_report_batch()
                config.cycle.mode = mode
                result = batch.runs["物理报告工况"]
                result.summary.update(
                    {
                        field: 3456.0,
                        "equivalent_aggregate_states_topology_resolved": False,
                        "equivalent_aggregate_state_basis": "reference-envelope allocation",
                        "reference_high_pressure_pa": 9_999_999.0,
                    }
                )

                report = build_technical_report(batch, config, "物理报告工况")
                equivalent_metrics = dict(report.cycle_equivalent_metrics)

                self.assertEqual(equivalent_metrics[label], "3.456 kW")
                self.assertEqual(
                    equivalent_metrics["等效聚合状态已按真实拓扑求解"],
                    "否",
                )
                self.assertNotIn("参考高压", equivalent_metrics)
                self.assertNotIn("9.999", report.to_markdown())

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
