import unittest

import pandas as pd

from liquid_cooling_sim.config import ScenarioId, default_config
from liquid_cooling_sim.display_units import DisplayUnits
from liquid_cooling_sim.engine import EventRecord, ScenarioSpec, SimulationResult, SolverDiagnostics
from liquid_cooling_sim.reporting import build_technical_report
from liquid_cooling_sim.scenarios import ScenarioBatchResult


def diagnostics(*, success: bool = True) -> SolverDiagnostics:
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


class TechnicalReportTests(unittest.TestCase):
    def test_complete_safe_run_is_worded_as_threshold_observation_not_acceptance(self) -> None:
        batch, config = report_batch()

        report = build_technical_report(batch, config, "测试工况")
        markdown = report.to_markdown()

        self.assertIn("未见配置保护阈值越界", report.verdict)
        self.assertIn("技术摘要", markdown)
        self.assertIn("限制、不确定性与稳健性", markdown)
        self.assertNotIn("设备合格", markdown)
        self.assertNotIn("选型通过", markdown)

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


if __name__ == "__main__":
    unittest.main()
