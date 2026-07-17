"""Evidence-backed technical interpretation of a saved simulation batch."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np

from .config import ScenarioId, SimulationConfig
from .display_units import DisplayUnits
from .engine import SimulationResult, build_effective_config
from .scenarios import (
    ScenarioBatchResult,
    calculate_kpis,
    resolved_result_event_time_s,
    result_is_incomplete,
)
from .ui import scenario_display_name


MASS_DRIFT_LIMIT_FRACTION = 1.0e-4
ENERGY_RESIDUAL_LIMIT_FRACTION = 2.0e-3
CHARGE_ERROR_LIMIT_FRACTION = 2.0e-4
PRE_PROJECTION_MASS_LIMIT_FRACTION = 1.0e-2
PRE_PROJECTION_ENERGY_LIMIT_FRACTION = 1.0e-2
PROJECTION_CORRECTION_NORM_LIMIT = 5.0e-1


@dataclass(frozen=True, slots=True)
class ReportFinding:
    level: str
    title: str
    evidence: str
    implication: str


@dataclass(frozen=True, slots=True)
class RunAssessment:
    """Four independent result-status dimensions used by both UI and reports."""

    trajectory_status: str
    trajectory_level: str
    goal_status: str
    goal_level: str
    protection_status: str
    protection_level: str
    numerical_quality_status: str
    numerical_quality_level: str
    numerical_quality_passed: bool | None


@dataclass(frozen=True, slots=True)
class TechnicalInterpretationReport:
    title: str
    verdict: str
    selected_label: str
    technical_summary: tuple[str, ...]
    findings: tuple[ReportFinding, ...]
    metric_definitions: tuple[dict[str, str], ...]
    methods: tuple[str, ...]
    limitations: tuple[str, ...]
    recommendations: tuple[str, ...]
    open_questions: tuple[str, ...]
    metrics: tuple[tuple[str, str], ...]
    assessment: RunAssessment

    def to_markdown(self) -> str:
        lines = [
            f"# {self.title}",
            "",
            "## 判定矩阵",
            "",
            "| 维度 | 状态 |",
            "|---|---|",
            f"| 数值轨迹完整性 | {self.assessment.trajectory_status} |",
            f"| 场景目标达成度 | {self.assessment.goal_status} |",
            f"| 保护观察 | {self.assessment.protection_status} |",
            f"| 数值质量 | {self.assessment.numerical_quality_status} |",
            "",
            "## 技术摘要",
            "",
        ]
        lines.extend(f"- {item}" for item in self.technical_summary)
        lines.extend(["", "## 关键发现与证据", ""])
        for finding in self.findings:
            lines.extend(
                [
                    f"### {finding.title}",
                    "",
                    finding.evidence,
                    "",
                    f"**工程含义：** {finding.implication}",
                    "",
                ]
            )
        lines.extend(
            [
                "## 范围、数据与指标定义",
                "",
                "| 指标 | 定义与口径 |",
                "|---|---|",
            ]
        )
        lines.extend(
            f"| {row['指标']} | {row['定义与口径']} |"
            for row in self.metric_definitions
        )
        lines.extend(["", "## 模型与求解方法", ""])
        lines.extend(f"- {item}" for item in self.methods)
        lines.extend(["", "## 限制、不确定性与稳健性", ""])
        lines.extend(f"- {item}" for item in self.limitations)
        lines.extend(["", "## 建议的下一步", ""])
        lines.extend(f"- {item}" for item in self.recommendations)
        lines.extend(["", "## 待回答问题", ""])
        lines.extend(f"- {item}" for item in self.open_questions)
        lines.extend(
            [
                "",
                "> 未经实测标定，仅用于趋势与控制研究；不作为厂家选型、性能承诺或安全认证依据。",
            ]
        )
        return "\n".join(lines)


def _format_number(value: float, unit: str, digits: int = 2) -> str:
    if not isfinite(value):
        return "不可用"
    return f"{value:.{digits}f} {unit}".strip()


def _flow_ratio(frame, config: SimulationConfig) -> np.ndarray:
    if "flow_m3_s" in frame:
        flow_m3_s = frame["flow_m3_s"].to_numpy(dtype=float)
    else:
        flow_m3_s = frame["flow_l_min"].to_numpy(dtype=float) / 60_000.0
    return flow_m3_s / config.pump.nominal_flow_m3_s


def assess_result(
    result: SimulationResult,
    config: SimulationConfig,
    scenario_id: ScenarioId,
    *,
    event_time_s: float | None = None,
) -> RunAssessment:
    """Assess result integrity, scenario success, protection and numerical quality separately."""

    frame = result.time_series
    incomplete = result_is_incomplete(result)
    event_codes = {event.code for event in result.events}
    model_state_limited = bool(
        event_codes
        & {
            "evaporator_superheat_model_limit",
            "condenser_subcool_model_limit",
        }
    ) or bool(result.summary.get("model_state_limit_active", False))

    if frame.empty:
        trajectory_status = "不可判定：没有有效时序数据"
        trajectory_level = "incomplete"
    elif incomplete:
        trajectory_status = "轨迹不完整：仅部分轨迹诊断"
        trajectory_level = "incomplete"
    elif model_state_limited:
        trajectory_status = "轨迹完整，但模型状态限幅后仅可定性分析"
        trajectory_level = "attention"
    else:
        trajectory_status = "轨迹完整：已到达请求终点"
        trajectory_level = "within"

    if frame.empty or incomplete:
        goal_status = "不可判定：轨迹不完整"
        goal_level = "incomplete"
    else:
        kpis = calculate_kpis(
            frame,
            config.tank.setpoint_k,
            event_time_s=event_time_s,
        )
        initialization_steady = result.summary.get("initialization_steady")
        if scenario_id != ScenarioId.STARTUP_COOLDOWN and initialization_steady is False:
            goal_status = "对比前提未满足：初态不是闭环稳态，轨迹包含初始化松弛"
            goal_level = "attention"
        elif scenario_id == ScenarioId.STARTUP_COOLDOWN:
            if not isfinite(float(kpis["first_band_time_s"])):
                goal_status = "目标未达成：请求窗口内未进入温控带"
                goal_level = "attention"
            elif not isfinite(float(kpis["stable_time_s"])):
                goal_status = "目标未达成：未连续保持温控带 300 s"
                goal_level = "attention"
            else:
                goal_status = "目标达成：已进入温控带并连续保持 300 s"
                goal_level = "within"
        elif scenario_id == ScenarioId.LOAD_STEP:
            if isfinite(float(kpis["recovery_time_s"])):
                goal_status = "目标达成：负载阶跃后已恢复温控带"
                goal_level = "within"
            else:
                goal_status = "目标未达成：请求窗口内未观察到恢复"
                goal_level = "attention"
        else:
            goal_status = "工况轨迹已生成：目标结论需结合批次对比与事件"
            goal_level = "informational"

    if frame.empty:
        protection_status = "不可判定：没有保护观察轨迹"
        protection_level = "incomplete"
    else:
        flow_ratio = _flow_ratio(frame, config)
        minimum_flow_ratio = float(np.nanmin(flow_ratio))
        minimum_freeze_margin_k = float(frame["freeze_margin_k"].min())
        minimum_low_pressure_pa = float(frame["low_pressure_pa"].min())
        maximum_high_pressure_pa = float(frame["high_pressure_pa"].max())
        trip_event = bool(
            event_codes
            & {
                "low_flow_trip",
                "freeze_trip",
                "low_pressure_trip",
                "high_pressure_trip",
                "safety_trip",
            }
        )
        threshold_risk = bool(
            minimum_flow_ratio <= config.protection.flow_trip_ratio
            or minimum_freeze_margin_k <= config.protection.freeze_trip_margin_k
            or minimum_low_pressure_pa <= config.refrigerant.low_pressure_trip_pa
            or maximum_high_pressure_pa >= config.refrigerant.high_pressure_trip_pa
        )
        warning_signal = bool(
            minimum_flow_ratio <= config.protection.flow_warning_ratio
            or minimum_freeze_margin_k <= config.protection.freeze_warning_margin_k
            or event_codes & {"low_flow_warning", "freeze_warning"}
        )
        if not config.protection.enabled:
            protection_status = "保护已禁用：仅仿真分析，不能用于真实机组运行"
            protection_level = "risk"
        elif trip_event or threshold_risk:
            protection_status = "检测到配置阈值风险或保护事件"
            protection_level = "risk"
        elif warning_signal:
            protection_status = "保存轨迹存在配置预警信号"
            protection_level = "attention"
        else:
            protection_status = "保存轨迹未见配置保护阈值越界"
            protection_level = "within"

    diagnostic_values = (
        float(result.diagnostics.mass_drift_fraction),
        float(result.diagnostics.energy_residual_fraction),
        float(result.diagnostics.configured_charge_error_fraction),
        float(result.diagnostics.maximum_pre_projection_mass_error_fraction),
        float(result.diagnostics.maximum_pre_projection_energy_error_fraction),
        float(result.diagnostics.maximum_projection_correction_norm),
    )
    if frame.empty or not all(isfinite(value) for value in diagnostic_values):
        numerical_quality_status = "不可判定：数值诊断缺失或非有限"
        numerical_quality_level = "incomplete"
        numerical_quality_passed = None
    else:
        failures: list[str] = []
        (
            mass_drift,
            energy_residual,
            charge_error,
            pre_projection_mass_error,
            pre_projection_energy_error,
            projection_correction_norm,
        ) = diagnostic_values
        if abs(mass_drift) > MASS_DRIFT_LIMIT_FRACTION:
            failures.append("质量漂移")
        if abs(energy_residual) > ENERGY_RESIDUAL_LIMIT_FRACTION:
            failures.append("能量残差")
        if abs(charge_error) > CHARGE_ERROR_LIMIT_FRACTION:
            failures.append("充注量误差")
        if (
            abs(pre_projection_mass_error) > PRE_PROJECTION_MASS_LIMIT_FRACTION
        ):
            failures.append("投影前质量误差")
        if (
            abs(pre_projection_energy_error) > PRE_PROJECTION_ENERGY_LIMIT_FRACTION
        ):
            failures.append("投影前能量误差")
        if (
            abs(projection_correction_norm) > PROJECTION_CORRECTION_NORM_LIMIT
        ):
            failures.append("守恒投影修正量")
        if failures:
            numerical_quality_status = (
                "数值质量不合格：" + "、".join(failures) + "超过验收限值"
            )
            numerical_quality_level = "risk"
            numerical_quality_passed = False
        else:
            numerical_quality_status = (
                "数值质量通过：终态守恒、投影前误差与投影修正量均在限值内"
            )
            numerical_quality_level = "within"
            numerical_quality_passed = True

    return RunAssessment(
        trajectory_status=trajectory_status,
        trajectory_level=trajectory_level,
        goal_status=goal_status,
        goal_level=goal_level,
        protection_status=protection_status,
        protection_level=protection_level,
        numerical_quality_status=numerical_quality_status,
        numerical_quality_level=numerical_quality_level,
        numerical_quality_passed=numerical_quality_passed,
    )


def build_technical_report(
    batch: ScenarioBatchResult,
    base_config: SimulationConfig,
    selected_label: str,
    units: DisplayUnits | None = None,
) -> TechnicalInterpretationReport:
    """Interpret one saved run using its archived effective configuration."""

    units = units or DisplayUnits()
    if selected_label not in batch.runs or selected_label not in batch.specs:
        raise ValueError(f"批次中不存在可复现工况：{selected_label}")
    result = batch.runs[selected_label]
    spec = batch.specs[selected_label]
    config = build_effective_config(base_config, spec)
    frame = result.time_series
    event_time_s = resolved_result_event_time_s(result, spec)
    assessment = assess_result(
        result,
        config,
        batch.scenario_id,
        event_time_s=event_time_s,
    )
    scenario_name = scenario_display_name(batch.scenario_id)
    if selected_label == scenario_name:
        title = f"{scenario_name}工况｜仿真解读报告"
    else:
        title = f"{scenario_name}｜{selected_label} 仿真解读报告"

    if frame.empty:
        return TechnicalInterpretationReport(
            title=title,
            verdict="轨迹不可判定：没有有效时序数据",
            selected_label=selected_label,
            technical_summary=(
                "本工况没有生成有效时序，不能形成温控、压力或保护裕量结论。",
                f"求解器诊断：{result.diagnostics.message}",
                "先处理物性或求解失败，再重新运行并生成报告。",
            ),
            findings=(
                ReportFinding(
                    "incomplete",
                    "没有可用于解读的保存轨迹",
                    "时序表为空，所有完整 KPI 均不可判定。",
                    "当前报告只能记录失败事实，不能用于工况比较。",
                ),
            ),
            metric_definitions=(
                {"指标": "完整性", "定义与口径": "必须到达请求终点且求解诊断成功。"},
            ),
            methods=("分段刚性积分未生成可用输出。",),
            limitations=("没有有效样本，无法检查趋势、极值或阈值。",),
            recommendations=("查看求解诊断与物性报错后重新运行。",),
            open_questions=("失败由输入范围、物性边界还是数值收敛导致？",),
            metrics=(),
            assessment=assessment,
        )

    incomplete = result_is_incomplete(result)
    kpis = calculate_kpis(
        frame,
        config.tank.setpoint_k,
        event_time_s=event_time_s,
    )
    flow_ratio = _flow_ratio(frame, config)
    minimum_flow_ratio = float(np.nanmin(flow_ratio))
    minimum_freeze_margin_k = float(frame["freeze_margin_k"].min())
    minimum_low_pressure_pa = float(frame["low_pressure_pa"].min())
    maximum_high_pressure_pa = float(frame["high_pressure_pa"].max())
    start_tank_k = float(frame["tank_temperature_k"].iloc[0])
    end_tank_k = float(frame["tank_temperature_k"].iloc[-1])
    end_time_s = float(frame["time_s"].iloc[-1])
    event_codes = {event.code for event in result.events}
    model_limit_codes = {
        "evaporator_superheat_model_limit",
        "condenser_subcool_model_limit",
    }
    model_state_limited = bool(event_codes & model_limit_codes)
    trip_event = bool(
        event_codes
        & {
            "low_flow_trip",
            "freeze_trip",
            "low_pressure_trip",
            "high_pressure_trip",
            "safety_trip",
        }
    )
    threshold_risk = bool(
        minimum_flow_ratio <= config.protection.flow_trip_ratio
        or minimum_freeze_margin_k <= config.protection.freeze_trip_margin_k
        or minimum_low_pressure_pa <= config.refrigerant.low_pressure_trip_pa
        or maximum_high_pressure_pa >= config.refrigerant.high_pressure_trip_pa
    )
    warning_signal = bool(
        minimum_flow_ratio <= config.protection.flow_warning_ratio
        or minimum_freeze_margin_k <= config.protection.freeze_warning_margin_k
        or event_codes & {"low_flow_warning", "freeze_warning"}
        or model_state_limited
    )
    if incomplete:
        verdict = "轨迹不完整：完整 KPI 不可判定"
        verdict_level = "incomplete"
    elif assessment.numerical_quality_passed is False:
        verdict = "数值质量不合格：工程判定不可用"
        verdict_level = "risk"
    elif assessment.numerical_quality_passed is None:
        verdict = "数值质量不可判定：工程结论降级"
        verdict_level = "incomplete"
    elif trip_event or threshold_risk:
        verdict = "检测到配置阈值风险"
        verdict_level = "risk"
    elif not config.protection.enabled:
        verdict = "轨迹完成，但保护已关闭（仅仿真分析）"
        verdict_level = "attention"
    elif model_state_limited:
        verdict = "轨迹完成，但触发冷媒模型状态限幅"
        verdict_level = "attention"
    elif warning_signal:
        verdict = "轨迹完成，但存在配置预警信号"
        verdict_level = "attention"
    elif assessment.goal_level == "attention":
        verdict = (
            "轨迹完成，但场景目标未达成；"
            "本次保存轨迹未见配置保护阈值越界"
        )
        verdict_level = "attention"
    else:
        verdict = "轨迹完成，本次保存轨迹未见配置保护阈值越界"
        verdict_level = "within"

    prefix = "部分轨迹观察值" if incomplete else "完整轨迹"
    start_temperature = float(units.temperature_from_k(start_tank_k))
    end_temperature = float(units.temperature_from_k(end_tank_k))
    peak_error = float(units.temperature_delta_from_k(kpis["peak_absolute_error_k"]))
    freeze_margin = float(units.temperature_delta_from_k(minimum_freeze_margin_k))
    maximum_pressure = float(units.pressure_from_pa(maximum_high_pressure_pa))
    minimum_pressure = float(units.pressure_from_pa(minimum_low_pressure_pa))
    displayed_end_time = float(units.time_from_s(end_time_s))
    displayed_request_time = float(units.time_from_s(config.solver.duration_s))
    recovery_time = float(units.time_from_s(kpis["recovery_time_s"]))
    iae = float(units.iae_from_k_s(kpis["iae_k_s"]))
    protection_note = (
        "该工况关闭了最终保护否决，仅用于仿真分析；风险信号不代表保护已执行。"
        if not config.protection.enabled
        else "保护动作以事件记录及配置延时逻辑为准，阈值进入不等同于已经跳机。"
    )
    technical_summary = (
        f"仿真内阈值判定：{verdict}。",
        f"数值轨迹完整性：{assessment.trajectory_status}。",
        f"场景目标达成度：{assessment.goal_status}。",
        f"保护观察：{assessment.protection_status}。",
        f"数值质量：{assessment.numerical_quality_status}。",
        (
            f"{prefix}覆盖 0–{displayed_end_time:.2f} {units.time}，请求时长 "
            f"{displayed_request_time:.2f} {units.time}，保存 {len(frame)} 个状态样本。"
        ),
        (
            f"水箱温度由 {start_temperature:.2f} {units.temperature} 变化到 "
            f"{end_temperature:.2f} {units.temperature}；峰值温差 "
            f"{peak_error:.2f} {units.temperature_delta_label}。"
        ),
        (
            f"最低冻结裕量 {freeze_margin:.2f} {units.temperature_delta_label}，"
            f"最低流量比 {minimum_flow_ratio:.1%}，高压峰值 "
            f"{maximum_pressure:.3f} {units.pressure}。{protection_note}"
        ),
    )
    if model_state_limited:
        technical_summary += (
            "冷媒过热/过冷状态曾超出当前缩减模型或物性有效域并被守恒重映射；"
            "相关阶段只可用于定性趋势，换冷媒后必须重新标定充注量、阀、压缩机和换热参数。",
        )
    technical_summary += (
        "报告结论只描述该缩减模型与当前配置，不构成工程验收、厂家选型或安全认证依据。",
    )

    cycle_point_columns = {
        "compressor_suction_temperature_k",
        "compressor_discharge_temperature_k",
        "condenser_outlet_temperature_k",
        "eev_inlet_temperature_k",
        "eev_outlet_temperature_k",
        "eev_inlet_enthalpy_j_kg",
        "eev_outlet_enthalpy_j_kg",
        "compressor_path_active",
    }
    cycle_point_available = cycle_point_columns.issubset(frame.columns)

    findings: list[ReportFinding] = [
        ReportFinding(
            verdict_level,
            "温控响应与误差",
            (
                f"水箱从 {start_temperature:.2f} 变化到 {end_temperature:.2f} "
                f"{units.temperature}；峰值温差为 {peak_error:.2f} "
                f"{units.temperature_delta_label}，IAE 为 {iae:.2f} {units.iae_label}。"
            ),
            (
                "完整轨迹可用于比较控制参数和缓冲容积趋势。"
                if not incomplete
                else "轨迹提前终止，峰值、恢复时间和 IAE 不能作为完整工况 KPI。"
            ),
        ),
        ReportFinding(
            "risk" if threshold_risk or trip_event else ("attention" if warning_signal else "within"),
            "流量、冻结与压力裕量",
            (
                f"最低流量比 {minimum_flow_ratio:.1%}（警告/跳机比 "
                f"{config.protection.flow_warning_ratio:.0%}/{config.protection.flow_trip_ratio:.0%}）；"
                f"最低冻结裕量 {freeze_margin:.2f} {units.temperature_delta_label}；"
                f"低压最低 {minimum_pressure:.3f}、高压最高 {maximum_pressure:.3f} "
                f"{units.pressure}。"
            ),
            protection_note,
        ),
        ReportFinding(
            (
                "incomplete"
                if incomplete or assessment.numerical_quality_passed is None
                else ("risk" if assessment.numerical_quality_passed is False else "within")
            ),
            "求解完整性与数值诊断",
            (
                f"求解器 {result.diagnostics.method}；质量漂移 "
                f"{100.0 * result.diagnostics.mass_drift_fraction:.4f}%，能量残差 "
                f"{100.0 * result.diagnostics.energy_residual_fraction:.3f}%，"
                f"诊断消息：{result.diagnostics.message}。"
            ),
            (
                "数值质量超限，本工况不能用于工程判定；请先处理守恒或充注量闭合问题。"
                if assessment.numerical_quality_passed is False
                else "这些是本次短时数值闭合指标，不替代一小时守恒、网格/容差收敛或实测验证。"
            ),
        ),
    ]
    if cycle_point_available:
        active = frame["compressor_path_active"].to_numpy(dtype=bool)
        suction_k = frame["compressor_suction_temperature_k"].to_numpy(dtype=float)
        discharge_k = frame["compressor_discharge_temperature_k"].to_numpy(dtype=float)
        active_suction_k = suction_k[active]
        active_discharge_k = discharge_k[active]
        condenser_outlet_k = frame["condenser_outlet_temperature_k"].to_numpy(
            dtype=float
        )
        valve_drop_k = (
            frame["eev_inlet_temperature_k"].to_numpy(dtype=float)
            - frame["eev_outlet_temperature_k"].to_numpy(dtype=float)
        )
        isenthalpic_error_j_kg = np.abs(
            frame["eev_inlet_enthalpy_j_kg"].to_numpy(dtype=float)
            - frame["eev_outlet_enthalpy_j_kg"].to_numpy(dtype=float)
        )
        suction_range = (
            f"{float(units.temperature_from_k(np.nanmin(active_suction_k))):.2f}–"
            f"{float(units.temperature_from_k(np.nanmax(active_suction_k))):.2f} "
            f"{units.temperature}"
            if active_suction_k.size
            else "无压缩机流量样本"
        )
        discharge_peak = (
            f"{float(units.temperature_from_k(np.nanmax(active_discharge_k))):.2f} "
            f"{units.temperature}"
            if active_discharge_k.size
            else "不可用"
        )
        condenser_outlet_range = (
            f"{float(units.temperature_from_k(np.nanmin(condenser_outlet_k))):.2f}–"
            f"{float(units.temperature_from_k(np.nanmax(condenser_outlet_k))):.2f} "
            f"{units.temperature}"
        )
        maximum_valve_drop = float(
            units.temperature_delta_from_k(np.nanmax(valve_drop_k))
        )
        maximum_isenthalpic_error = float(
            units.enthalpy_from_j_kg(np.nanmax(isenthalpic_error_j_kg))
        )
        findings.append(
            ReportFinding(
                "within",
                "制冷循环点位状态",
                (
                    f"有冷媒流量时吸气温度范围 {suction_range}，排气最高温度 "
                    f"{discharge_peak}；冷凝器出口温度范围 {condenser_outlet_range}；"
                    f"EEV 阀前后最大温降 {maximum_valve_drop:.2f} "
                    f"{units.temperature_delta_label}。节流前后最大比焓差 "
                    f"{maximum_isenthalpic_error:.6g} {units.enthalpy_axis_label}。"
                ),
                (
                    "这些点位用于核对循环方向、节流等焓关系和控制瞬态；"
                    "它们是零维集总状态重建，不是现场传感器、管壁温度或厂家性能曲线。"
                ),
            )
        )
    if model_state_limited:
        limited_events = [
            event.message
            for event in result.events
            if event.code in model_limit_codes
        ]
        findings.append(
            ReportFinding(
                "attention",
                "冷媒模型状态限幅",
                "；".join(limited_events),
                "这避免了 CoolProp 域外外推，但不等于 R410A 等替代冷媒已经完成参数标定。",
            )
        )

    comparable_runs: list[tuple[str, float, float]] = []
    if len(batch.runs) > 1:
        for label, compared_result in batch.runs.items():
            compared_spec = batch.specs.get(label)
            if compared_spec is None or result_is_incomplete(compared_result):
                continue
            compared_config = build_effective_config(base_config, compared_spec)
            compared_event = resolved_result_event_time_s(compared_result, compared_spec)
            compared_kpis = calculate_kpis(
                compared_result.time_series,
                compared_config.tank.setpoint_k,
                event_time_s=compared_event,
            )
            comparable_runs.append(
                (
                    label,
                    float(compared_kpis["peak_absolute_error_k"]),
                    float(compared_kpis["minimum_freeze_margin_k"]),
                )
            )
    if comparable_runs:
        best_error = min(comparable_runs, key=lambda item: item[1])
        tightest_freeze = min(comparable_runs, key=lambda item: item[2])
        findings.append(
            ReportFinding(
                "within",
                "批次内工况对比",
                (
                    f"完整工况中，峰值温差最小的是“{best_error[0]}”"
                    f"（{float(units.temperature_delta_from_k(best_error[1])):.2f} "
                    f"{units.temperature_delta_label}）；冻结裕量最小的是“{tightest_freeze[0]}”"
                    f"（{float(units.temperature_delta_from_k(tightest_freeze[2])):.2f} "
                    f"{units.temperature_delta_label}）。"
                ),
                "批次比较只适用于本次相同基础配置和场景定义，不应跨不同自动色标凭颜色判断。",
            )
        )

    metric_definitions = (
        {
            "指标": "峰值温差",
            "定义与口径": "事件窗口内水箱温度相对设定值的最大绝对偏差。",
        },
        {
            "指标": "IAE",
            "定义与口径": "事件窗口内绝对温差对保存时间样本的梯形积分。",
        },
        {
            "指标": "冻结裕量",
            "定义与口径": "蒸发器经验分区最低壁温减去配置冷却液冻结点。",
        },
        {
            "指标": "流量比",
            "定义与口径": "瞬时循环流量除以该工况有效配置的标称流量。",
        },
        {
            "指标": "完整性",
            "定义与口径": "求解成功且保存轨迹到达该工况请求终点；否则完整 KPI 不判定。",
        },
    )
    methods = (
        "液体回路、换热器壁面、冷媒库存与执行器状态共享同一连续时间轴。",
        "SciPy BDF 按控制采样周期分段积分；BDF 失败时只尝试一次 Radau。",
        "PID、最小开停锁定和保护在离散控制采样点决策，已知负载/流量阶跃会切开积分段。",
        "图表和报告来自已保存状态样本；显示单位转换不会修改 SI 原始结果或重新求解。",
        "EEV 阀后/蒸发器入口状态在保存节点按低压与阀前比焓进行 P-H 等焓重建。",
    )
    limitations = [
        "模型参数为合成示例，尚未用真实机组数据完成容量、压力或动态响应标定。",
        "蒸发器/冷凝器区段是固定维经验比例，不是真实拓扑切换、几何长度或 CFD 空间场。",
        "保护在控制采样点判断，不是连续事件根定位；保存样本也可能晚于实际阈值进入时刻。",
        "当前没有一小时守恒、系统容差收敛或双锚点容量标定验收。",
        "制冷循环点位采用零容积连接，不含吸排气管热漏或换热器分布式压降；相邻接口重合属于模型定义。",
        "压缩机无冷媒流量时的吸排气状态不代表实际流动测点，页面曲线会主动断开。",
    ]
    if incomplete:
        limitations.insert(0, "本工况轨迹不完整，所有完整 KPI 与批次排名均不可用于最终比较。")
    if not config.protection.enabled:
        limitations.insert(0, "本工况明确关闭保护，仅用于仿真分析，不能据此建议绕过真实保护。")
    if model_state_limited:
        limitations.insert(
            0,
            "本工况触发冷媒模型状态限幅；限幅后的阶段不能作为定量容量、压力或效率结论。",
        )
    if assessment.numerical_quality_passed is False:
        limitations.insert(
            0,
            "本工况数值质量超过验收限值，温控、压力和保护结论均降级为不可用于工程判定。",
        )

    recommendations: list[str] = []
    if incomplete:
        recommendations.append("先查看求解器消息、物性有效范围和失败时刻，再重新运行工况。")
    if model_state_limited:
        recommendations.append(
            "为当前冷媒建立独立预设并重新标定充注量、EEV/压缩机参数、压力阈值与换热器 UA。"
        )
    if assessment.numerical_quality_passed is False:
        recommendations.append("先检查质量/能量守恒与充注量闭合，再重新运行并生成报告。")
    if minimum_freeze_margin_k <= config.protection.freeze_warning_margin_k:
        recommendations.append("核对实际冷却液浓度、冻结点、流量测量与防冻阈值；不要通过关闭保护消除告警。")
    if minimum_flow_ratio <= config.protection.flow_warning_ratio:
        recommendations.append("核对泵 H-Q 曲线、系统阻力和低流量延时，并用低流量场景检查保护先后顺序。")
    if (
        minimum_low_pressure_pa <= config.refrigerant.low_pressure_trip_pa
        or maximum_high_pressure_pa >= config.refrigerant.high_pressure_trip_pa
    ):
        recommendations.append("核对充注量、换热器 UA、环境边界和厂家压力限值，不要简单抬高保护阈值。")
    if not isfinite(kpis["recovery_time_s"]):
        recommendations.append("当前窗口内未观察到恢复；延长合理仿真时长，并比较水箱、PID 和负载敏感性。")
    if not recommendations:
        recommendations.append("保持当前配置作为趋势基线，并用水箱、PID、负载阶跃和低流量场景做交叉敏感性检查。")
    recommendations.append("用实测温度、流量、压力和压缩机状态数据标定后，再讨论工程接受标准。")

    open_questions = (
        "真实负载谱、环境边界和控制采样周期是否与当前场景一致？",
        "泵曲线、系统阻力、换热器 UA、冷媒充注量和冷却液冻结点是否已有实测依据？",
        "厂家高低压、防冻和最小开停阈值与当前合成配置是否一致？",
        "在更长时长和更严容差下，主要 KPI 是否保持收敛？",
    )
    if incomplete:
        metrics = (
            ("仿真内判定", verdict),
            ("部分轨迹最大温差", _format_number(peak_error, units.temperature_delta_label)),
            ("部分轨迹最低冻结裕量", _format_number(freeze_margin, units.temperature_delta_label)),
            ("部分轨迹最高高压", _format_number(maximum_pressure, units.pressure, 3)),
            ("部分轨迹最低流量比", f"{minimum_flow_ratio:.1%}"),
            ("恢复时间", "不可判定"),
        )
    else:
        metrics = (
            ("仿真内判定", verdict),
            ("峰值温差", _format_number(peak_error, units.temperature_delta_label)),
            ("最低冻结裕量", _format_number(freeze_margin, units.temperature_delta_label)),
            ("最高高压", _format_number(maximum_pressure, units.pressure, 3)),
            ("最低流量比", f"{minimum_flow_ratio:.1%}"),
            ("恢复时间", _format_number(recovery_time, units.time)),
        )
    return TechnicalInterpretationReport(
        title=title,
        verdict=verdict,
        selected_label=selected_label,
        technical_summary=technical_summary,
        findings=tuple(findings),
        metric_definitions=metric_definitions,
        methods=methods,
        limitations=tuple(limitations),
        recommendations=tuple(recommendations),
        open_questions=open_questions,
        metrics=metrics,
        assessment=assessment,
    )
