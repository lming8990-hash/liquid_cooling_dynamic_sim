"""Evidence-backed technical interpretation of a saved simulation batch."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from math import isfinite

import numpy as np

from .config import RefrigerationCycleMode, ScenarioId, SimulationConfig
from .display_units import DisplayUnits
from .engine import EventRecord, SimulationResult, build_effective_config
from .scenarios import (
    CHARGE_ERROR_LIMIT_FRACTION,
    ENERGY_RESIDUAL_LIMIT_FRACTION,
    MASS_DRIFT_LIMIT_FRACTION,
    PRE_PROJECTION_ENERGY_LIMIT_FRACTION,
    PRE_PROJECTION_MASS_LIMIT_FRACTION,
    PROJECTION_CORRECTION_NORM_LIMIT,
    LoadStepTrialAssessment,
    ScenarioBatchResult,
    assess_load_step_trial,
    calculate_kpis,
    resolved_result_event_time_s,
    result_is_incomplete,
)
from .ui import scenario_display_name


@dataclass(frozen=True, slots=True)
class ReportFinding:
    level: str
    title: str
    evidence: str
    implication: str


@dataclass(frozen=True, slots=True)
class RunAssessment:
    """Independent result-status dimensions used by both UI and reports."""

    trajectory_status: str
    trajectory_level: str
    goal_status: str
    goal_level: str
    protection_status: str
    protection_level: str
    numerical_quality_status: str
    numerical_quality_level: str
    numerical_quality_passed: bool | None
    physical_plausibility_status: str
    physical_plausibility_level: str
    physical_plausibility_passed: bool | None


@dataclass(frozen=True, slots=True)
class CyclePhysicalAssessment:
    """First-principles checks over the latest continuous refrigerant-flow window."""

    status: str
    level: str
    passed: bool | None
    window_start_s: float
    window_end_s: float
    window_duration_s: float
    transient_minimum_condenser_approach_k: float
    sustained_minimum_condenser_approach_k: float
    transient_minimum_superheat_k: float
    sustained_minimum_superheat_k: float
    sustained_two_phase_quality_fraction: float
    sustained_condenser_rejection_w: float
    transient_excursion_recovered: bool


@dataclass(frozen=True, slots=True)
class TechnicalInterpretationReport:
    title: str
    verdict: str
    selected_label: str
    technical_summary: tuple[str, ...]
    cycle_scope: tuple[tuple[str, str], ...]
    cycle_equivalent_metrics: tuple[tuple[str, str], ...]
    calibration_data_requirements: tuple[str, ...]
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
            f"| 物理一致性 | {self.assessment.physical_plausibility_status} |",
            "",
            "## 技术摘要",
            "",
        ]
        lines.extend(f"- {item}" for item in self.technical_summary)
        if self.cycle_scope:
            lines.extend(
                [
                    "",
                    "## 高级循环结论适用范围",
                    "",
                    "| 项目 | 报告口径 |",
                    "|---|---|",
                ]
            )
            lines.extend(
                f"| {name} | {value} |" for name, value in self.cycle_scope
            )
        if self.cycle_equivalent_metrics:
            lines.extend(
                [
                    "",
                    "## 模式专属等效聚合指标",
                    "",
                    "| 指标 | 数值/状态 |",
                    "|---|---|",
                ]
            )
            lines.extend(
                f"| {name} | {value} |"
                for name, value in self.cycle_equivalent_metrics
            )
            lines.extend(
                [
                    "",
                    "> 上述项目是系统级等效量、配置输入或名义守恒记账，不是该高级拓扑的真实冷媒点位、局部库存或部件性能证明。",
                ]
            )
        if self.calibration_data_requirements:
            lines.extend(["", "## 升级为真实机组模型所需标定数据", ""])
            lines.extend(
                f"- {item}" for item in self.calibration_data_requirements
            )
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


def _load_step_recovery_label(status: str) -> str:
    return {
        "not_evaluated_invalid_trial": "试验无效，未评价",
        "response_fields_missing": "响应字段缺失",
        "response_window_incomplete": "响应观察窗口不足",
        "post_event_data_missing": "缺少阶跃后数据",
        "post_event_data_insufficient": "阶跃后数据不足",
        "post_event_data_incomplete": "阶跃后温度数据存在缺测，不能判定连续回带",
        "no_identifiable_excursion": "水温未越出控制带，恢复时间不适用",
        "contained_within_control_band_after_peak": (
            "形成可辨识带内峰值后回落，全程未越带，传统恢复时间不适用"
        ),
        "peak_not_yet_observed": "尚未观察到温度峰值",
        "returned_to_band_without_required_dwell": "已回带但连续保持不足 60 s",
        "not_recovered_within_window": "观察窗口内未回到控制带",
        "recovered_with_continuous_dwell": "峰后回带并连续保持 60 s",
    }.get(status, status)


def _flow_ratio(frame, config: SimulationConfig) -> np.ndarray:
    if "flow_m3_s" in frame:
        flow_m3_s = frame["flow_m3_s"].to_numpy(dtype=float)
    elif "flow_l_min" in frame:
        flow_m3_s = frame["flow_l_min"].to_numpy(dtype=float) / 60_000.0
    else:
        return np.full(len(frame), np.nan, dtype=float)
    return flow_m3_s / config.pump.nominal_flow_m3_s


_CYCLE_PHYSICAL_WINDOW_S = 60.0
_CYCLE_PHYSICAL_MIN_DURATION_S = 10.0
_CYCLE_PHYSICAL_MIN_SAMPLES = 3
_CYCLE_PHYSICAL_MIN_EVIDENCE_COVERAGE = 0.95
_REFRIGERANT_FLOW_EPS_KG_S = 1.0e-9
_SUPERHEAT_MODEL_BOUNDARY_K = 0.101
_SAFETY_INTERVENTION_CODES = frozenset(
    {
        "sensor_fault",
        "low_flow_trip",
        "freeze_trip",
        "low_pressure_trip",
        "high_pressure_trip",
        "safety_trip",
        "protection_latched",
    }
)
_LOW_FLOW_MEANINGFUL_MARGIN_DROP_K = 0.2
_SYSTEM_EQUIVALENT_SUPPORT_LEVEL = "system_equivalent"


def _uses_system_equivalent_cycle(config: SimulationConfig) -> bool:
    """Return whether only the system-level thermal/control scope is solved.

    Advanced cycle architectures currently reuse a calibrated reference-cycle
    envelope to close the liquid-side energy balance.  They deliberately do not
    publish that reference envelope as topology-resolved pressure or state-point
    evidence.
    """

    return (
        config.cycle.transient_support_level
        == _SYSTEM_EQUIVALENT_SUPPORT_LEVEL
    )


def _system_equivalent_cycle_status(config: SimulationConfig) -> str:
    return (
        "系统级等效模型边界：可评价液体侧温度、流量、控制/保护及等效制冷量和功率趋势；"
        f"{config.cycle.mode.value} 的独立冷媒库存、真实高低压、过热度、过冷度和循环点位尚未求解"
    )


_SYSTEM_EQUIVALENT_MODE_NAMES = {
    RefrigerationCycleMode.PARALLEL_DUAL_CIRCUIT: "双独立回路并联",
    RefrigerationCycleMode.ECONOMIZED_VAPOR_INJECTION: "经济器喷气增焓",
    RefrigerationCycleMode.CASCADE: "复叠式双回路",
    RefrigerationCycleMode.AUTO_CASCADE: "自复叠（组分分离）",
    RefrigerationCycleMode.TRANSCRITICAL_CO2: "R744 跨临界",
}

_SYSTEM_EQUIVALENT_MODE_SCOPE = {
    RefrigerationCycleMode.PARALLEL_DUAL_CIRCUIT: (
        "整机液体侧温度、流量、控制/保护、聚合制冷量与总功率趋势，以及 A/B 两回路名义充注量记账。",
        "A/B 回路各自的真实压力、质量流量、点位、过热/过冷、独立启停与故障降级能力。",
    ),
    RefrigerationCycleMode.ECONOMIZED_VAPOR_INJECTION: (
        "整机液体侧响应、控制/保护、等效制冷量与功率趋势，以及名义喷气分流的代数闭合。",
        "真实喷气口 P/T/h、闪蒸罐动态库存/液位、第二节流阀状态、真实喷气增焓和压缩机地图增益。",
    ),
    RefrigerationCycleMode.CASCADE: (
        "整机液体侧响应、控制/保护、聚合制冷量与功率趋势，以及低温级/高温级名义充注量记账。",
        "两套独立冷媒回路的四压力层级、真实点位、质量流量、级间换热动态和容量匹配。",
    ),
    RefrigerationCycleMode.AUTO_CASCADE: (
        "整机液体侧响应、控制/保护、聚合制冷量与功率趋势，以及总组成和逐组分名义质量闭合。",
        "分离器局部气液 x/y 组成、逐组分 EOS、支路库存/流量、真实分馏效果和组分迁移。",
    ),
    RefrigerationCycleMode.TRANSCRITICAL_CO2: (
        "整机液体侧响应、控制/保护及系统级等效制冷量与功率趋势；配置高侧设定仅作为代理输入。",
        "真实跨临界高侧压力、最优压力、气体冷却器 P/T/h 点位、接收器库存，以及喷射器引射过程。",
    ),
}

_COMMON_SYSTEM_EQUIVALENT_CALIBRATION_DATA = (
    "统一时间基准下的液体侧进/出口温度、体积流量、负载功率、环境边界和蒸发器壁温，用于闭合 Q=ρV̇cpΔT 与储热项。",
    "控制器设定值、PID 输出、压缩机请求/实际转速、EEV/旁通阀命令与反馈、保护阈值和事件时间戳。",
    "至少覆盖启动、稳定基线、负载阶跃和停机均压的多工况数据；同时记录电功率，不能只用单一温度曲线标定。",
)

_SYSTEM_EQUIVALENT_MODE_CALIBRATION_DATA = {
    RefrigerationCycleMode.PARALLEL_DUAL_CIRCUIT: (
        "A/B 回路各自同步的吸排气 P/T、冷媒质量流量、压缩机转速/电流/功率、EEV 开度与吸气过热度。",
        "每回路实际充注量、共享蒸发器/冷凝器的分回路流量和 UA、主从轮换及单回路故障隔离记录。",
    ),
    RefrigerationCycleMode.ECONOMIZED_VAPOR_INJECTION: (
        "蒸发支路、喷气支路及压缩机高段的质量流量；喷气口与中间压力节点的 P/T/h。",
        "闪蒸罐压力、温度、液位/库存，主阀与第二阀开度，经济器两侧进出口温度/流量，以及带喷气压缩机性能地图。",
    ),
    RefrigerationCycleMode.CASCADE: (
        "低温级和高温级各自的吸排气 P/T、冷媒质量流量、压缩机转速/功率、EEV 开度、过热/过冷和实际充注量。",
        "复叠换热器两侧进出口 P/T/流量、壁温、端差与换热量，外部热沉边界及两级启停协调记录。",
    ),
    RefrigerationCycleMode.AUTO_CASCADE: (
        "总充注量与逐组分初始质量；分离器及各支路随时间变化的气相 y、液相 x、P/T、液位和夹带率。",
        "富轻/富重支路质量流量与 P/T/h、内部换热器两侧温度/流量/壁温，以及再混合点组成和状态。",
    ),
    RefrigerationCycleMode.TRANSCRITICAL_CO2: (
        "压缩机吸排气与气体冷却器进出口的 P/T/h、R744 质量流量、压缩机转速/电功率及高侧压力控制命令。",
        "气体冷却器空气/水侧流量和进出口温度、接收器压力/温度/液位；若启用喷射器，还需几何、引射比和效率数据。",
    ),
}


def _system_equivalent_scope_rows(
    config: SimulationConfig,
) -> tuple[tuple[str, str], ...]:
    mode = config.cycle.mode
    mode_name = _SYSTEM_EQUIVALENT_MODE_NAMES.get(mode, mode.value)
    available, unavailable = _SYSTEM_EQUIVALENT_MODE_SCOPE[mode]
    return (
        ("所选模式", f"{mode_name}（{mode.value}）"),
        ("支持级别", "system_equivalent：系统级能量守恒等效，不是拓扑专属冷媒瞬态"),
        ("可用结论", available),
        ("不可用结论", unavailable),
        ("物理判定", "未评价；不得写成物理通过、完整循环点位已验证或真实机组性能合格"),
    )


def _system_equivalent_calibration_requirements(
    config: SimulationConfig,
) -> tuple[str, ...]:
    return (
        *_COMMON_SYSTEM_EQUIVALENT_CALIBRATION_DATA,
        *_SYSTEM_EQUIVALENT_MODE_CALIBRATION_DATA[config.cycle.mode],
    )


def _finite_frame_value(frame, column: str, *, peak: bool = False) -> float:
    if column not in frame:
        return float("nan")
    try:
        values = frame[column].to_numpy(dtype=float)
    except (TypeError, ValueError):
        return float("nan")
    finite_values = values[np.isfinite(values)]
    if finite_values.size == 0:
        return float("nan")
    if peak:
        return float(np.max(finite_values))
    return float(finite_values[-1])


def _finite_frame_minimum(frame, column: str) -> float:
    if column not in frame:
        return float("nan")
    try:
        values = frame[column].to_numpy(dtype=float)
    except (TypeError, ValueError):
        return float("nan")
    finite_values = values[np.isfinite(values)]
    return (
        float(np.min(finite_values))
        if finite_values.size
        else float("nan")
    )


def _summary_or_frame_number(
    summary: Mapping[str, object],
    frame,
    key: str,
    *,
    fallback: float = float("nan"),
    peak: bool = False,
) -> float:
    raw = summary.get(key)
    try:
        value = float(raw) if raw is not None else float("nan")
    except (TypeError, ValueError):
        value = float("nan")
    if isfinite(value):
        return value
    frame_value = _finite_frame_value(frame, key, peak=peak)
    return frame_value if isfinite(frame_value) else float(fallback)


def _summary_or_frame_text(
    summary: Mapping[str, object],
    frame,
    key: str,
    *,
    fallback: str,
) -> str:
    raw = summary.get(key)
    if raw is None and key in frame and not frame.empty:
        raw = frame[key].iloc[-1]
    text = str(raw).strip() if raw is not None else ""
    return text or fallback


def _result_field_exists(
    summary: Mapping[str, object],
    frame,
    key: str,
) -> bool:
    return key in summary or key in frame


def _summary_or_frame_flag(
    summary: Mapping[str, object],
    frame,
    key: str,
) -> str:
    raw = summary.get(key)
    if raw is None and key in frame and not frame.empty:
        raw = frame[key].iloc[-1]
    return "是" if bool(raw) else "否"


def _append_power_metric_if_available(
    rows: list[tuple[str, str]],
    summary: Mapping[str, object],
    frame,
    label: str,
    key: str,
) -> None:
    value = _summary_or_frame_number(summary, frame, key)
    if isfinite(value):
        rows.append((label, f"{value / 1000.0:.3f} kW"))


def _format_equivalent_power(value_w: float) -> str:
    return "不可用（未保存等效功率轨迹）" if not isfinite(value_w) else f"{value_w / 1000.0:.3f} kW"


def _format_accounting_mass(value_kg: float) -> str:
    return "不可用" if not isfinite(value_kg) else f"{value_kg:.4f} kg"


def _format_accounting_flow(value_kg_s: float) -> str:
    return "不可用" if not isfinite(value_kg_s) else f"{value_kg_s:.6f} kg/s"


def _system_equivalent_metric_rows(
    config: SimulationConfig,
    frame,
    summary: Mapping[str, object],
) -> tuple[tuple[str, str], ...]:
    """Return only auditable aggregate/input metrics for an advanced cycle.

    No pressure, point-state, superheat, subcooling or COP value is admitted here.
    Fields originating from the reference solve are intentionally ignored.
    """

    rows: list[tuple[str, str]] = [
        (
            "参考求解模式",
            _summary_or_frame_text(
                summary,
                frame,
                "reference_solver_mode",
                fallback="未记录",
            ),
        ),
        (
            "参考物性工质",
            _summary_or_frame_text(
                summary,
                frame,
                "property_fluid",
                fallback="未记录",
            ),
        ),
        (
            "系统等效制冷量峰值",
            _format_equivalent_power(
                _finite_frame_value(frame, "evaporator_heat_w", peak=True)
            ),
        ),
        (
            "系统等效压缩机功率峰值",
            _format_equivalent_power(
                _finite_frame_value(frame, "compressor_power_w", peak=True)
            ),
        ),
    ]
    if _result_field_exists(
        summary,
        frame,
        "equivalent_aggregate_states_topology_resolved",
    ):
        rows.append(
            (
                "等效聚合状态已按真实拓扑求解",
                _summary_or_frame_flag(
                    summary,
                    frame,
                    "equivalent_aggregate_states_topology_resolved",
                ),
            )
        )
    if _result_field_exists(
        summary,
        frame,
        "equivalent_aggregate_state_basis",
    ):
        rows.append(
            (
                "等效聚合量依据",
                _summary_or_frame_text(
                    summary,
                    frame,
                    "equivalent_aggregate_state_basis",
                    fallback="未记录",
                ),
            )
        )
    mode = config.cycle.mode
    if mode == RefrigerationCycleMode.PARALLEL_DUAL_CIRCUIT:
        parallel = config.cycle.parallel_dual_circuit
        circuit_a = _summary_or_frame_number(
            summary,
            frame,
            "parallel_circuit_a_charge_kg",
            fallback=parallel.per_circuit_charge_kg,
        )
        circuit_b = _summary_or_frame_number(
            summary,
            frame,
            "parallel_circuit_b_charge_kg",
            fallback=parallel.per_circuit_charge_kg,
        )
        closure = _summary_or_frame_number(
            summary,
            frame,
            "parallel_charge_closure_kg",
            fallback=0.0,
        )
        rows.extend(
            (
                ("A 回路名义充注记账", _format_accounting_mass(circuit_a)),
                ("B 回路名义充注记账", _format_accounting_mass(circuit_b)),
                ("双回路名义充注闭合差", _format_accounting_mass(closure)),
            )
        )
        _append_power_metric_if_available(
            rows,
            summary,
            frame,
            "双回路等效总制冷能力（末端）",
            "parallel_equivalent_total_capacity_w",
        )
        _append_power_metric_if_available(
            rows,
            summary,
            frame,
            "A/B 等效制冷能力（末端）A",
            "parallel_circuit_a_equivalent_capacity_w",
        )
        _append_power_metric_if_available(
            rows,
            summary,
            frame,
            "A/B 等效制冷能力（末端）B",
            "parallel_circuit_b_equivalent_capacity_w",
        )
        _append_power_metric_if_available(
            rows,
            summary,
            frame,
            "双回路等效总压缩机功率（末端）",
            "parallel_equivalent_total_compressor_power_w",
        )
        _append_power_metric_if_available(
            rows,
            summary,
            frame,
            "A 回路等效压缩机功率（末端）",
            "parallel_circuit_a_equivalent_compressor_power_w",
        )
        _append_power_metric_if_available(
            rows,
            summary,
            frame,
            "B 回路等效压缩机功率（末端）",
            "parallel_circuit_b_equivalent_compressor_power_w",
        )
        _append_power_metric_if_available(
            rows,
            summary,
            frame,
            "能力分配代数闭合差",
            "parallel_equivalent_capacity_closure_w",
        )
        _append_power_metric_if_available(
            rows,
            summary,
            frame,
            "功率分配代数闭合差",
            "parallel_equivalent_compressor_power_closure_w",
        )
        if _result_field_exists(
            summary,
            frame,
            "parallel_equivalent_allocation_basis",
        ):
            rows.append(
                (
                    "A/B 等效分配依据",
                    _summary_or_frame_text(
                        summary,
                        frame,
                        "parallel_equivalent_allocation_basis",
                        fallback="未记录",
                    ),
                )
            )
    elif mode == RefrigerationCycleMode.ECONOMIZED_VAPOR_INJECTION:
        evi = config.cycle.economized_vapor_injection
        fraction = _summary_or_frame_number(
            summary,
            frame,
            "evi_nominal_injection_fraction",
            fallback=evi.nominal_injection_fraction,
        )
        injection_flow = _summary_or_frame_number(
            summary,
            frame,
            "evi_injection_mass_flow_kg_s",
        )
        high_flow = _summary_or_frame_number(
            summary,
            frame,
            "evi_high_stage_mass_flow_kg_s",
        )
        closure = _summary_or_frame_number(
            summary,
            frame,
            "evi_mass_flow_closure_kg_s",
        )
        rows.extend(
            (
                ("名义喷气质量比例（代数输入）", f"{fraction:.1%}"),
                ("末端等效喷气分流", _format_accounting_flow(injection_flow)),
                ("末端等效高段合流", _format_accounting_flow(high_flow)),
                ("名义分流代数闭合差", _format_accounting_flow(closure)),
            )
        )
        for label, key in (
            ("等效低段压缩机功率（末端）", "evi_equivalent_low_stage_compressor_power_w"),
            ("等效高段压缩机功率（末端）", "evi_equivalent_high_stage_compressor_power_w"),
            ("等效总压缩机功率（末端）", "evi_equivalent_total_compressor_power_w"),
            ("等效分段功率闭合差", "evi_equivalent_stage_power_closure_w"),
            ("等效中冷排热（末端）", "evi_equivalent_intercooler_heat_rejection_w"),
            ("等效蒸发器能力（末端）", "evi_equivalent_evaporator_capacity_w"),
        ):
            _append_power_metric_if_available(
                rows,
                summary,
                frame,
                label,
                key,
            )
        if _result_field_exists(
            summary,
            frame,
            "evi_mass_flow_split_topology_resolved",
        ):
            rows.append(
                (
                    "喷气分流已按真实拓扑求解",
                    _summary_or_frame_flag(
                        summary,
                        frame,
                        "evi_mass_flow_split_topology_resolved",
                    ),
                )
            )
    elif mode == RefrigerationCycleMode.CASCADE:
        cascade = config.cycle.cascade
        low_charge = _summary_or_frame_number(
            summary,
            frame,
            "cascade_low_stage_charge_kg",
            fallback=cascade.low_stage_charge_kg,
        )
        high_charge = _summary_or_frame_number(
            summary,
            frame,
            "cascade_high_stage_charge_kg",
            fallback=cascade.high_stage_charge_kg,
        )
        closure = _summary_or_frame_number(
            summary,
            frame,
            "cascade_charge_closure_kg",
            fallback=0.0,
        )
        rows.extend(
            (
                (
                    "低温级/高温级配置工质",
                    f"{cascade.low_stage_refrigerant_name} / {cascade.high_stage_refrigerant_name}",
                ),
                ("低温级名义充注记账", _format_accounting_mass(low_charge)),
                ("高温级名义充注记账", _format_accounting_mass(high_charge)),
                ("双库存名义充注闭合差", _format_accounting_mass(closure)),
                (
                    "配置复叠界面温度/最小端差（代理输入）",
                    f"{cascade.cascade_interface_temperature_k - 273.15:.2f} °C / {cascade.cascade_approach_k:.2f} K",
                ),
            )
        )
        for label, key in (
            ("系统等效蒸发器吸热（末端）", "cascade_equivalent_system_evaporator_heat_w"),
            ("系统等效总压缩机功率（末端）", "cascade_equivalent_total_compressor_power_w"),
            ("热沉等效蒸发器能力（末端）", "cascade_equivalent_evaporator_capacity_w"),
            ("等效冷媒压缩功（末端）", "cascade_equivalent_refrigerant_compression_power_w"),
            ("等效储热功率（末端）", "cascade_equivalent_thermal_storage_power_w"),
            ("等效热沉排热（末端）", "cascade_equivalent_heat_sink_rejection_w"),
            ("等效热沉能量闭合差", "cascade_equivalent_energy_closure_w"),
        ):
            _append_power_metric_if_available(
                rows,
                summary,
                frame,
                label,
                key,
            )
        for label, key in (
            ("LT/HT 分级功率已解析", "cascade_lt_ht_stage_power_resolved"),
            ("复叠界面换热已解析", "cascade_interface_heat_resolved"),
        ):
            if _result_field_exists(summary, frame, key):
                rows.append(
                    (label, _summary_or_frame_flag(summary, frame, key))
                )
    elif mode == RefrigerationCycleMode.AUTO_CASCADE:
        auto = config.cycle.auto_cascade
        total = _summary_or_frame_number(
            summary,
            frame,
            "auto_cascade_total_charge_kg",
            fallback=auto.total_charge_kg,
        )
        closure = _summary_or_frame_number(
            summary,
            frame,
            "auto_cascade_total_mass_closure_kg",
            fallback=0.0,
        )
        composition = " / ".join(
            f"{name} {fraction:.1%}"
            for name, fraction in zip(
                auto.mixture.components,
                auto.mixture.overall_mass_fractions,
                strict=True,
            )
        )
        rows.extend(
            (
                ("配置总组成（总质量分数）", composition),
                ("总充注名义记账", _format_accounting_mass(total)),
                ("逐组分名义质量闭合差", _format_accounting_mass(closure)),
                (
                    "配置分离效率/内部换热 UA（代理输入）",
                    f"{auto.phase_separator_efficiency:.1%} / {auto.internal_hx_ua_w_k:.1f} W/K",
                ),
            )
        )
        for index, name in enumerate(auto.mixture.components, start=1):
            inventory = _summary_or_frame_number(
                summary,
                frame,
                f"auto_cascade_component_{index}_nominal_inventory_kg",
            )
            if isfinite(inventory):
                rows.append(
                    (
                        f"{name} 名义组分库存",
                        _format_accounting_mass(inventory),
                    )
                )
        nominal_closure = _summary_or_frame_number(
            summary,
            frame,
            "auto_cascade_nominal_inventory_closure_kg",
        )
        if isfinite(nominal_closure):
            rows.append(
                (
                    "名义组分库存闭合差",
                    _format_accounting_mass(nominal_closure),
                )
            )
        for label, key in (
            ("等效压缩机功率（末端）", "auto_cascade_equivalent_compressor_power_w"),
            ("等效蒸发器能力（末端）", "auto_cascade_equivalent_evaporator_capacity_w"),
            ("等效冷媒压缩功（末端）", "auto_cascade_equivalent_refrigerant_compression_power_w"),
            ("等效储热功率（末端）", "auto_cascade_equivalent_thermal_storage_power_w"),
            ("等效热沉排热（末端）", "auto_cascade_equivalent_heat_sink_rejection_w"),
            ("等效热沉能量闭合差", "auto_cascade_equivalent_energy_closure_w"),
        ):
            _append_power_metric_if_available(
                rows,
                summary,
                frame,
                label,
                key,
            )
        for label, key in (
            ("局部气液组成已求解", "auto_cascade_local_composition_solved"),
            ("内部复叠换热已求解", "auto_cascade_internal_cascade_heat_solved"),
        ):
            if _result_field_exists(summary, frame, key):
                rows.append(
                    (label, _summary_or_frame_flag(summary, frame, key))
                )
    elif mode == RefrigerationCycleMode.TRANSCRITICAL_CO2:
        co2 = config.cycle.transcritical_co2
        pressure_solved = bool(
            summary.get("r744_transcritical_pressure_solved", False)
        )
        ejector_solved = bool(summary.get("r744_ejector_solved", False))
        rows.extend(
            (
                (
                    "配置高侧压力代理（非求解压力）",
                    f"{co2.high_side_pressure_setpoint_pa / 1.0e6:.3f} MPa(a)",
                ),
                (
                    "配置气体冷却器出口端差（代理输入）",
                    f"{co2.gas_cooler_outlet_approach_k:.2f} K",
                ),
                ("真实跨临界压力已求解", "是" if pressure_solved else "否"),
                ("喷射器已求解", "是" if ejector_solved else "否"),
            )
        )
        for label, key in (
            ("等效压缩机功率（末端）", "r744_equivalent_compressor_power_w"),
            ("等效气体冷却器排热（末端）", "r744_equivalent_gas_cooler_heat_rejection_w"),
            ("等效气冷器能量闭合差", "r744_equivalent_energy_closure_w"),
        ):
            _append_power_metric_if_available(
                rows,
                summary,
                frame,
                label,
                key,
            )
        for label, key in (
            ("高侧压力只作参考输入", "r744_high_side_pressure_reference_only"),
            ("配置高侧设定已施加到真实高侧求解", "r744_high_side_pressure_setpoint_applied"),
            ("气体冷却器状态已按真实拓扑求解", "r744_gas_cooler_state_topology_resolved"),
        ):
            if _result_field_exists(summary, frame, key):
                rows.append(
                    (label, _summary_or_frame_flag(summary, frame, key))
                )
    return tuple(rows)


def _nan_cycle_physical_assessment(
    status: str,
    level: str,
) -> CyclePhysicalAssessment:
    return CyclePhysicalAssessment(
        status=status,
        level=level,
        passed=None,
        window_start_s=float("nan"),
        window_end_s=float("nan"),
        window_duration_s=float("nan"),
        transient_minimum_condenser_approach_k=float("nan"),
        sustained_minimum_condenser_approach_k=float("nan"),
        transient_minimum_superheat_k=float("nan"),
        sustained_minimum_superheat_k=float("nan"),
        sustained_two_phase_quality_fraction=float("nan"),
        sustained_condenser_rejection_w=float("nan"),
        transient_excursion_recovered=False,
    )


def assess_cycle_physical_plausibility(
    frame,
    config: SimulationConfig,
    events: Sequence[EventRecord] | None = None,
    summary: Mapping[str, object] | None = None,
) -> CyclePhysicalAssessment:
    """Separate recoverable startup excursions from sustained cycle contradictions.

    A cold initial refrigerant inventory may temporarily put the condenser outlet
    below the external heat sink, and the EEV may briefly drive superheat below its
    control threshold.  Neither transient alone proves that the established cycle
    is impossible.  The acceptance gate therefore uses the final continuous
    compressor-flow segment, capped to its last 60 seconds, while preserving the
    saved full-run extrema as explicit transient evidence.  Low-superheat control
    events supplement sparse saved output, and valve-outlet quality is evaluated
    only while the EEV has positive refrigerant flow.
    """

    if _uses_system_equivalent_cycle(config):
        return _nan_cycle_physical_assessment(
            _system_equivalent_cycle_status(config),
            "attention",
        )

    if frame.empty:
        return _nan_cycle_physical_assessment(
            "不可判定：没有循环时序数据",
            "incomplete",
        )

    required = {
        "time_s",
        "compressor_path_active",
        "condenser_outlet_temperature_k",
        "eev_outlet_vapor_quality",
        "eev_refrigerant_mass_flow_kg_s",
        "condenser_air_heat_w",
    }
    if config.controller.eev_superheat.enabled:
        required.add("superheat_k")
    available_cycle_columns = {
        "compressor_path_active",
        "condenser_outlet_temperature_k",
        "eev_outlet_vapor_quality",
        "eev_refrigerant_mass_flow_kg_s",
        "condenser_air_heat_w",
    } & set(frame.columns)
    missing = sorted(required - set(frame.columns))
    if missing:
        if not available_cycle_columns:
            return _nan_cycle_physical_assessment(
                "未提供制冷循环点位，物理一致性未评估",
                "informational",
            )
        return _nan_cycle_physical_assessment(
            "不可判定：缺少循环物理字段 " + "、".join(missing),
            "attention",
        )

    times = frame["time_s"].to_numpy(dtype=float)
    raw_active = frame["compressor_path_active"].to_numpy(copy=True)
    if np.issubdtype(raw_active.dtype, np.bool_):
        active = raw_active.astype(bool, copy=False)
    else:
        try:
            numeric_active = raw_active.astype(float)
        except (TypeError, ValueError):
            return _nan_cycle_physical_assessment(
                "不可判定：compressor_path_active 含非二元值",
                "attention",
            )
        valid_activity = np.isfinite(numeric_active) & (
            np.isclose(numeric_active, 0.0, rtol=0.0, atol=0.0)
            | np.isclose(numeric_active, 1.0, rtol=0.0, atol=0.0)
        )
        if not bool(np.all(valid_activity)):
            return _nan_cycle_physical_assessment(
                "不可判定：compressor_path_active 含缺失或非二元值",
                "attention",
            )
        active = numeric_active == 1.0
    active &= np.isfinite(times)
    active_indices = np.flatnonzero(active)
    if active_indices.size == 0:
        return _nan_cycle_physical_assessment(
            "无冷媒流动样本，运行循环物理一致性不适用",
            "informational",
        )

    last_index = int(active_indices[-1])
    first_index = last_index
    while first_index > 0 and bool(active[first_index - 1]):
        first_index -= 1
    continuous_indices = np.arange(first_index, last_index + 1, dtype=int)
    continuous_times = times[continuous_indices]
    window_end_s = float(continuous_times[-1])
    window_start_s = max(
        float(continuous_times[0]),
        window_end_s - _CYCLE_PHYSICAL_WINDOW_S,
    )
    sustained_indices = continuous_indices[
        continuous_times >= window_start_s - 1.0e-9
    ]
    monitor_summary = summary or {}

    # A load step can temporarily pull the condenser outlet below its configured
    # heat-sink approach and then recover.  Treating the minimum over the whole
    # preceding 60 s as a *sustained* contradiction made a recovered transient
    # fail forever.  Use the final post-recovery segment only when it contains a
    # complete evidence window; otherwise retain the conservative 60 s window.
    # This changes the observation window, not the configured physical limit.
    recovery_time_s = float("nan")
    try:
        recovery_time_s = float(
            monitor_summary.get(
                "first_condenser_approach_recovery_time_s",
                float("nan"),
            )
        )
    except (TypeError, ValueError):
        recovery_time_s = float("nan")
    approach_recovered = bool(
        monitor_summary.get("condenser_approach_violation_recovered", False)
    ) and not bool(
        monitor_summary.get("condenser_approach_violation_active", False)
    )
    if approach_recovered and np.isfinite(recovery_time_s):
        recovered_window_start_s = max(
            recovery_time_s,
            window_end_s - _CYCLE_PHYSICAL_WINDOW_S,
        )
        recovered_indices = continuous_indices[
            continuous_times >= recovered_window_start_s - 1.0e-9
        ]
        if (
            recovered_indices.size >= _CYCLE_PHYSICAL_MIN_SAMPLES
            and float(times[recovered_indices[-1]] - times[recovered_indices[0]])
            >= _CYCLE_PHYSICAL_MIN_DURATION_S
        ):
            sustained_indices = recovered_indices
            window_start_s = float(times[recovered_indices[0]])
            post_recovery_window_used = True
        else:
            post_recovery_window_used = False
    else:
        post_recovery_window_used = False
    window_duration_s = float(times[sustained_indices[-1]] - times[sustained_indices[0]])

    condenser_outlet_k = frame["condenser_outlet_temperature_k"].to_numpy(
        dtype=float
    )
    condenser_sink_temperature_k = config.effective_condenser_sink_temperature_k
    all_active_approach = (
        condenser_outlet_k[active_indices] - condenser_sink_temperature_k
    )
    sustained_approach = (
        condenser_outlet_k[sustained_indices] - condenser_sink_temperature_k
    )

    transient_minimum_superheat_k = float("nan")
    sustained_minimum_superheat_k = float("nan")
    transient_minimum_subcool_k = float("nan")
    sustained_minimum_subcool_k = float("nan")
    if "superheat_k" in frame:
        superheat = frame["superheat_k"].to_numpy(dtype=float)
        active_superheat = superheat[active_indices]
        sustained_superheat = superheat[sustained_indices]
        finite_active_superheat = active_superheat[np.isfinite(active_superheat)]
        finite_sustained_superheat = sustained_superheat[
            np.isfinite(sustained_superheat)
        ]
        if finite_active_superheat.size:
            transient_minimum_superheat_k = float(np.min(finite_active_superheat))
        if finite_sustained_superheat.size:
            sustained_minimum_superheat_k = float(np.min(finite_sustained_superheat))
    if "subcool_k" in frame:
        subcool = frame["subcool_k"].to_numpy(dtype=float)
        finite_active_subcool = subcool[active_indices][
            np.isfinite(subcool[active_indices])
        ]
        finite_sustained_subcool = subcool[sustained_indices][
            np.isfinite(subcool[sustained_indices])
        ]
        if finite_active_subcool.size:
            transient_minimum_subcool_k = float(np.min(finite_active_subcool))
        if finite_sustained_subcool.size:
            sustained_minimum_subcool_k = float(np.min(finite_sustained_subcool))

    quality = frame["eev_outlet_vapor_quality"].to_numpy(dtype=float)
    eev_mass_flow = frame["eev_refrigerant_mass_flow_kg_s"].to_numpy(dtype=float)
    sustained_eev_flow = eev_mass_flow[sustained_indices]
    positive_eev_flow = (
        np.isfinite(sustained_eev_flow)
        & (sustained_eev_flow > _REFRIGERANT_FLOW_EPS_KG_S)
    )
    flowing_quality = quality[sustained_indices][positive_eev_flow]
    sustained_quality_fraction = (
        float(
            np.mean(
                np.isfinite(flowing_quality)
                & (flowing_quality > 1.0e-6)
                & (flowing_quality < 1.0 - 1.0e-6)
            )
        )
        if flowing_quality.size
        else float("nan")
    )
    sustained_condenser_rejection_w = float("nan")
    sustained_condenser_rejection_finite_fraction = 0.0
    sustained_condenser_rejection_positive_fraction = float("nan")
    rejection = frame["condenser_air_heat_w"].to_numpy(dtype=float)[
        sustained_indices
    ]
    finite_rejection_mask = np.isfinite(rejection)
    if rejection.size:
        # Coverage and heat-flow direction are both measured against every
        # expected active sample in the sustained window.  Dropping NaNs before
        # calculating the positive fraction would let one surviving positive
        # sample stand in for an otherwise missing heat-rejection trace.
        sustained_condenser_rejection_finite_fraction = float(
            np.mean(finite_rejection_mask)
        )
        sustained_condenser_rejection_positive_fraction = float(
            np.mean(finite_rejection_mask & (rejection > 0.0))
        )
        finite_rejection = rejection[finite_rejection_mask]
        if finite_rejection.size:
            sustained_condenser_rejection_w = float(np.median(finite_rejection))

    transient_minimum_condenser_approach_k = float(np.nanmin(all_active_approach))
    sustained_minimum_condenser_approach_k = float(np.nanmin(sustained_approach))

    def finite_summary_value(key: str) -> float:
        try:
            value = float(monitor_summary.get(key, float("nan")))
        except (TypeError, ValueError):
            return float("nan")
        return value if np.isfinite(value) else float("nan")

    monitored_transient_approach_k = finite_summary_value(
        "control_event_minimum_condenser_approach_k"
    )
    if np.isfinite(monitored_transient_approach_k):
        transient_minimum_condenser_approach_k = min(
            transient_minimum_condenser_approach_k,
            monitored_transient_approach_k,
        )
    monitored_sustained_approach_k = finite_summary_value(
        "control_event_sustained_minimum_condenser_approach_k"
    )
    if (
        np.isfinite(monitored_sustained_approach_k)
        and not post_recovery_window_used
    ):
        sustained_minimum_condenser_approach_k = min(
            sustained_minimum_condenser_approach_k,
            monitored_sustained_approach_k,
        )
    monitored_window_duration_s = finite_summary_value(
        "control_event_condenser_approach_window_duration_s"
    )
    monitored_sustained_probe_count = finite_summary_value(
        "control_event_condenser_approach_sustained_probe_count"
    )
    base = CyclePhysicalAssessment(
        status="",
        level="incomplete",
        passed=None,
        window_start_s=window_start_s,
        window_end_s=window_end_s,
        window_duration_s=window_duration_s,
        transient_minimum_condenser_approach_k=(
            transient_minimum_condenser_approach_k
        ),
        sustained_minimum_condenser_approach_k=(
            sustained_minimum_condenser_approach_k
        ),
        transient_minimum_superheat_k=transient_minimum_superheat_k,
        sustained_minimum_superheat_k=sustained_minimum_superheat_k,
        sustained_two_phase_quality_fraction=sustained_quality_fraction,
        sustained_condenser_rejection_w=sustained_condenser_rejection_w,
        transient_excursion_recovered=False,
    )

    saved_window_is_sufficient = bool(
        sustained_indices.size >= _CYCLE_PHYSICAL_MIN_SAMPLES
        and window_duration_s >= _CYCLE_PHYSICAL_MIN_DURATION_S
    )
    if not saved_window_is_sufficient:
        return replace(
            base,
            status=(
                "不可判定：虽有控制端点冷凝端差监测，但过热度、阀后状态和"
                "排热方向的保存样本不足；最新连续冷媒流动窗口需至少 "
                f"{_CYCLE_PHYSICAL_MIN_DURATION_S:.0f} s / "
                f"{_CYCLE_PHYSICAL_MIN_SAMPLES} 点"
            ),
        )

    all_low_superheat_events = sorted(
        (
            (float(event.time_s), event.code)
            for event in events or ()
            if event.code
            in {"eev_low_superheat_override", "eev_low_superheat_recovered"}
            and np.isfinite(float(event.time_s))
            and float(event.time_s) <= window_end_s + 1.0e-9
        ),
        key=lambda item: item[0],
    )
    latest_segment_start_s = float(continuous_times[0])
    low_superheat_events = [
        item
        for item in all_low_superheat_events
        if item[0] >= latest_segment_start_s - 1.0e-9
    ]
    low_superheat_override_active = False
    low_superheat_override_seen = False
    low_superheat_recovery_seen = False
    low_superheat_override_in_sustained_window = False
    for event_time_s, event_code in low_superheat_events:
        if event_code == "eev_low_superheat_override":
            low_superheat_override_active = True
            low_superheat_override_seen = True
            low_superheat_override_in_sustained_window |= (
                event_time_s >= window_start_s - 1.0e-9
            )
        elif low_superheat_override_active:
            low_superheat_override_active = False
            low_superheat_recovery_seen = True

    all_low_superheat_active = False
    all_low_superheat_seen = False
    all_low_superheat_recovered = False
    for _, event_code in all_low_superheat_events:
        if event_code == "eev_low_superheat_override":
            all_low_superheat_active = True
            all_low_superheat_seen = True
        elif all_low_superheat_active:
            all_low_superheat_active = False
            all_low_superheat_recovered = True
    event_recovered_low_superheat_excursion = bool(
        all_low_superheat_seen
        and all_low_superheat_recovered
        and not all_low_superheat_active
    )
    if "eev_low_superheat_override_active" in frame:
        raw_override = frame["eev_low_superheat_override_active"].to_numpy()
        sustained_override_active = bool(
            any(value is True or value == 1 for value in raw_override[sustained_indices])
        )
    else:
        sustained_override_active = False
    all_condenser_approach_events = sorted(
        (
            (float(event.time_s), event.code)
            for event in events or ()
            if event.code
            in {
                "condenser_approach_violation",
                "condenser_approach_recovered",
            }
            and np.isfinite(float(event.time_s))
            and float(event.time_s) <= window_end_s + 1.0e-9
        ),
        key=lambda item: item[0],
    )
    condenser_approach_events = [
        item
        for item in all_condenser_approach_events
        if item[0] >= latest_segment_start_s - 1.0e-9
    ]
    event_condenser_violation_seen = False
    event_condenser_recovery_seen = False
    event_condenser_violation_active = False
    for _, event_code in condenser_approach_events:
        if event_code == "condenser_approach_violation":
            event_condenser_violation_seen = True
            event_condenser_violation_active = True
        elif event_condenser_violation_active:
            event_condenser_recovery_seen = True
            event_condenser_violation_active = False
    summary_has_active_state = "condenser_approach_violation_active" in monitor_summary
    condenser_violation_seen = bool(
        monitor_summary.get("condenser_approach_violation_seen", False)
    ) or event_condenser_violation_seen
    condenser_violation_active = (
        bool(monitor_summary["condenser_approach_violation_active"])
        if summary_has_active_state
        else event_condenser_violation_active
    )
    condenser_violation_recovered = bool(
        monitor_summary.get("condenser_approach_violation_recovered", False)
    ) or bool(
        event_condenser_violation_seen
        and event_condenser_recovery_seen
        and not event_condenser_violation_active
    )
    negative_superheat_seen = bool(
        np.isfinite(transient_minimum_superheat_k)
        and transient_minimum_superheat_k < 0.0
    )
    superheat_model_boundary_hit = bool(
        np.isfinite(transient_minimum_superheat_k)
        and 0.0 <= transient_minimum_superheat_k <= _SUPERHEAT_MODEL_BOUNDARY_K
    )
    boundary_note = (
        (
            f"；最低有符号过热度为 {transient_minimum_superheat_k:.2f} K，"
            "吸气点低于露点，提示湿吸气、测点配对或相态模型失配风险"
        )
        if negative_superheat_seen
        else (
            "；最低过热度触及约 0.1 K 的模型下边界（不作为精确物理预测）"
            if superheat_model_boundary_hit
            else ""
        )
    )

    failures: list[str] = []
    required_approach_k = config.refrigerant.minimum_condenser_outlet_approach_k
    if (
        not np.isfinite(sustained_minimum_condenser_approach_k)
        or sustained_minimum_condenser_approach_k < required_approach_k - 0.05
        or condenser_violation_active
    ):
        failures.append("冷凝出口—热沉温差")
    if (
        not np.isfinite(sustained_quality_fraction)
        or sustained_quality_fraction < 0.95
    ):
        failures.append("阀后两相状态覆盖率")
    if config.controller.eev_superheat.enabled and (
        not np.isfinite(sustained_minimum_superheat_k)
        or sustained_minimum_superheat_k
        < config.controller.eev_superheat.low_superheat_close_k
        or low_superheat_override_in_sustained_window
        or low_superheat_override_active
        or sustained_override_active
    ):
        failures.append("持续运行过热度")
    if (
        np.isfinite(sustained_minimum_subcool_k)
        and sustained_minimum_subcool_k < 0.0
    ):
        failures.append("持续运行过冷度")
    if (
        not np.isfinite(sustained_condenser_rejection_w)
        or sustained_condenser_rejection_w <= 0.0
        or sustained_condenser_rejection_finite_fraction
        < _CYCLE_PHYSICAL_MIN_EVIDENCE_COVERAGE
        or sustained_condenser_rejection_positive_fraction
        < _CYCLE_PHYSICAL_MIN_EVIDENCE_COVERAGE
    ):
        failures.append("冷凝器对外排热方向")

    transient_excursion_recovered = bool(
        not failures
        and (
            transient_minimum_condenser_approach_k < required_approach_k - 0.05
            or (
                condenser_violation_seen
                and condenser_violation_recovered
                and not condenser_violation_active
            )
            or (
                config.controller.eev_superheat.enabled
                and np.isfinite(transient_minimum_superheat_k)
                and transient_minimum_superheat_k
                < config.controller.eev_superheat.low_superheat_close_k
            )
            or event_recovered_low_superheat_excursion
            or (
                np.isfinite(transient_minimum_subcool_k)
                and transient_minimum_subcool_k < 0.0
                and (
                    not np.isfinite(sustained_minimum_subcool_k)
                    or sustained_minimum_subcool_k >= 0.0
                )
            )
        )
    )
    if failures:
        return replace(
            base,
            status=(
                "持续运行物理门槛未通过：" + "、".join(failures) + boundary_note
            ),
            level="risk",
            passed=False,
            transient_excursion_recovered=transient_excursion_recovered,
        )
    if transient_excursion_recovered:
        return replace(
            base,
            status=(
                "持续运行物理门槛通过；启动瞬态曾越界并已恢复"
                + (
                    "（冷凝端差越界/恢复事件已记录）"
                    if condenser_violation_seen and condenser_violation_recovered
                    else ""
                )
                + (
                    "（低过热度否决/恢复事件已记录）"
                    if event_recovered_low_superheat_excursion
                    else ""
                )
                + boundary_note
            ),
            level="attention",
            passed=True,
            transient_excursion_recovered=True,
        )
    return replace(
        base,
        status="持续运行物理门槛通过" + boundary_note,
        level="within",
        passed=True,
    )


def _binary_trace(frame, column: str) -> np.ndarray | None:
    """Return a strict Boolean trace, rejecting missing and non-binary evidence."""

    raw = frame[column].to_numpy(copy=True)
    if np.issubdtype(raw.dtype, np.bool_):
        return raw.astype(bool, copy=False)
    try:
        numeric = raw.astype(float)
    except (TypeError, ValueError):
        return None
    valid = np.isfinite(numeric) & (
        np.isclose(numeric, 0.0, rtol=0.0, atol=0.0)
        | np.isclose(numeric, 1.0, rtol=0.0, atol=0.0)
    )
    if not bool(np.all(valid)):
        return None
    return numeric == 1.0


def _compressor_lockout_goal_assessment(
    result: SimulationResult,
    config: SimulationConfig,
) -> tuple[str, str]:
    """Verify that the injected request exercised and respected both lockouts."""

    event_codes = {event.code for event in result.events}
    if not config.protection.enabled:
        return (
            "不可判定：最终保护已关闭，不能验证正常最小开停时间逻辑",
            "incomplete",
        )
    safety_codes = sorted(event_codes & _SAFETY_INTERVENTION_CODES)
    if safety_codes:
        return (
            "不可判定：试验期间安全保护介入，状态切换不能归因于正常开停锁定（"
            + "、".join(safety_codes)
            + "）",
            "incomplete",
        )
    if result.summary.get("compressor_lockout_request_injected") is not True:
        return (
            "不可判定：结果未声明已注入压缩机开停锁定请求",
            "incomplete",
        )
    if "compressor_lockout_request_schedule" not in event_codes:
        return (
            "不可判定：缺少压缩机锁定请求日程事件，无法确认激励来源",
            "incomplete",
        )

    required = {
        "time_s",
        "compressor_request",
        "compressor_running",
        "compressor_request_blocked",
        "compressor_lockout_remaining_s",
    }
    missing = sorted(required - set(result.time_series.columns))
    if missing:
        return (
            "不可判定：缺少开停锁定证据字段 " + "、".join(missing),
            "incomplete",
        )

    ordered = result.time_series.sort_values("time_s", kind="stable")
    try:
        times = ordered["time_s"].to_numpy(dtype=float)
        remaining_s = ordered["compressor_lockout_remaining_s"].to_numpy(
            dtype=float
        )
    except (TypeError, ValueError):
        return (
            "不可判定：开停锁定时序含非数值时间或剩余锁定时间",
            "incomplete",
        )
    request = _binary_trace(ordered, "compressor_request")
    running = _binary_trace(ordered, "compressor_running")
    blocked = _binary_trace(ordered, "compressor_request_blocked")
    if (
        request is None
        or running is None
        or blocked is None
        or times.size < 2
        or not bool(np.all(np.isfinite(times)))
        or not bool(np.all(np.diff(times) > 0.0))
        or not bool(np.all(np.isfinite(remaining_s)))
        or bool(np.any(remaining_s < -1.0e-9))
    ):
        return (
            "不可判定：开停锁定时序含缺失、非二元或非单调证据",
            "incomplete",
        )

    blocked_mismatch = blocked & (request != running)
    positive_lockout = remaining_s > 1.0e-9
    if not bool(np.any(blocked_mismatch & positive_lockout)):
        return (
            "试验未被有效激励：未观察到请求与实际状态不一致且剩余锁定时间为正的区间",
            "attention",
        )

    changes = sorted(
        (
            event
            for event in result.events
            if event.code in {"normal_start", "normal_stop"}
        ),
        key=lambda event: float(event.time_s),
    )
    if any(not isfinite(float(event.time_s)) for event in changes):
        return (
            "不可判定：正常启停事件含非有限时间",
            "incomplete",
        )
    if len(changes) < 2:
        return (
            "部分验证：已观察到请求被锁定且剩余锁定时间为正，但当前观察窗口内没有完整的"
            "相邻正常启停事件；截至终点未发现提前释放，仍不能证明锁定到期后的切换行为",
            "attention",
        )

    observed_on_interval = False
    observed_off_interval = False
    violations: list[str] = []
    for previous, current in zip(changes, changes[1:]):
        if previous.code == current.code:
            return (
                "不可判定：正常启停事件序列不交替，证据自相矛盾",
                "incomplete",
            )
        elapsed_s = float(current.time_s) - float(previous.time_s)
        if elapsed_s < -1.0e-9:
            return (
                "不可判定：正常启停事件时间倒序",
                "incomplete",
            )
        if previous.code == "normal_start":
            required_s = float(config.controller.min_on_s)
            observed_on_interval = True
            interval_name = "最小运行"
        else:
            required_s = float(config.controller.min_off_s)
            observed_off_interval = True
            interval_name = "最小停机"
        if elapsed_s + 1.0e-9 < required_s:
            violations.append(
                f"{interval_name}实测 {elapsed_s:.3f} s < 配置 {required_s:.3f} s"
            )

    if violations:
        return (
            "目标未达成：正常开停违反有效最小时间；" + "；".join(violations),
            "attention",
        )
    if not (observed_on_interval and observed_off_interval):
        missing_interval = "最小运行" if not observed_on_interval else "最小停机"
        return (
            f"部分验证：已观察锁定且已有事件间隔未违反配置，但缺少完整的{missing_interval}"
            "事件区间；截至终点未发现违规，不能宣称两类锁定都已完整验收",
            "attention",
        )
    return (
        "目标达成：注入请求已形成实际锁定，且所有正常开停间隔均满足有效配置"
        f"（最小运行 {config.controller.min_on_s:.3f} s，"
        f"最小停机 {config.controller.min_off_s:.3f} s）",
        "within",
    )


def _low_flow_goal_assessment(
    result: SimulationResult,
    config: SimulationConfig,
) -> tuple[str, str]:
    """Assess protected and analysis-only low-flow runs without overstating freeze."""

    step_events = sorted(
        (
            event
            for event in result.events
            if event.code == "flow_resistance_step"
            and isfinite(float(event.time_s))
        ),
        key=lambda event: float(event.time_s),
    )
    if len(step_events) != 1:
        return (
            "不可判定：缺少唯一的系统阻力阶跃事件",
            "incomplete",
        )
    required = {"time_s", "freeze_margin_k"}
    if "flow_m3_s" not in result.time_series and "flow_l_min" not in result.time_series:
        required.add("flow_m3_s 或 flow_l_min")
    missing = sorted(
        column
        for column in required
        if column not in result.time_series.columns
        and column != "flow_m3_s 或 flow_l_min"
    )
    if "flow_m3_s 或 flow_l_min" in required:
        missing.append("flow_m3_s 或 flow_l_min")
    if missing:
        return (
            "不可判定：缺少低流量/冻结证据字段 " + "、".join(missing),
            "incomplete",
        )

    ordered = result.time_series.sort_values("time_s", kind="stable")
    try:
        times = ordered["time_s"].to_numpy(dtype=float)
        margins_k = ordered["freeze_margin_k"].to_numpy(dtype=float)
        flow_ratio = _flow_ratio(ordered, config)
    except (TypeError, ValueError, KeyError):
        return (
            "不可判定：低流量/冻结时序含非数值证据",
            "incomplete",
        )
    if (
        times.size < 2
        or not bool(np.all(np.isfinite(times)))
        or not bool(np.all(np.diff(times) > 0.0))
        or not bool(np.all(np.isfinite(margins_k)))
        or not bool(np.all(np.isfinite(flow_ratio)))
    ):
        return (
            "不可判定：低流量/冻结时序含缺失或非单调证据",
            "incomplete",
        )

    step_time_s = float(step_events[0].time_s)
    before = times < step_time_s - 1.0e-9
    after = times >= step_time_s - 1.0e-9
    if not bool(np.any(before)) or not bool(np.any(after)):
        return (
            "不可判定：阻力阶跃前后没有完整观察样本",
            "incomplete",
        )
    baseline_margin_k = float(margins_k[np.flatnonzero(before)[-1]])
    post_minimum_margin_k = float(np.min(margins_k[after]))
    baseline_flow_ratio = float(flow_ratio[np.flatnonzero(before)[-1]])
    post_minimum_flow_ratio = float(np.min(flow_ratio[after]))
    flow_excited = bool(
        post_minimum_flow_ratio <= config.protection.flow_warning_ratio + 1.0e-9
        and post_minimum_flow_ratio < baseline_flow_ratio - 1.0e-6
    )
    if not flow_excited:
        return (
            "试验未被有效激励：阻力阶跃后未形成低于预警阈值的流量下降",
            "attention",
        )

    intervention_events = sorted(
        (
            event
            for event in result.events
            if event.code in _SAFETY_INTERVENTION_CODES
            and isfinite(float(event.time_s))
        ),
        key=lambda event: float(event.time_s),
    )
    if not config.protection.enabled:
        actual_safety_actions = [
            event
            for event in intervention_events
            if event.code in {"safety_trip", "protection_latched"}
            or event.severity == "trip"
        ]
        if actual_safety_actions:
            return (
                "不可判定：标记为保护禁用的分析工况仍出现安全保护事件",
                "incomplete",
            )
        margin_drop_k = baseline_margin_k - post_minimum_margin_k
        if post_minimum_margin_k <= 0.0:
            return (
                "分析证据已形成（仅仿真分析）：阻力阶跃后最低冻结裕量 "
                f"{post_minimum_margin_k:.3f} K，已越过零裕量冻结边界",
                "within",
            )
        if (
            post_minimum_margin_k <= config.protection.freeze_warning_margin_k
            or margin_drop_k >= _LOW_FLOW_MEANINGFUL_MARGIN_DROP_K - 1.0e-9
        ):
            return (
                "分析证据已形成（仅仿真分析）：阻力阶跃后冻结裕量下降 "
                f"{margin_drop_k:.3f} K，最低仍为正值 {post_minimum_margin_k:.3f} K；"
                "这表示风险上升，不能表述为已经冻结",
                "within",
            )
        return (
            "试验未形成显著冻结风险证据：低流量已出现，但冻结裕量仍为正且下降不足 "
            f"{_LOW_FLOW_MEANINGFUL_MARGIN_DROP_K:.1f} K",
            "attention",
        )

    pre_step_interventions = [
        event for event in intervention_events if float(event.time_s) < step_time_s - 1.0e-9
    ]
    if pre_step_interventions:
        return (
            "不可判定：阻力阶跃前已有安全保护介入，无法归因低流量试验",
            "incomplete",
        )
    low_flow_trips = [
        event
        for event in intervention_events
        if event.code == "low_flow_trip"
        and float(event.time_s) >= step_time_s - 1.0e-9
    ]
    if not low_flow_trips:
        if post_minimum_flow_ratio <= config.protection.flow_trip_ratio + 1.0e-9:
            return (
                "目标未达成：流量已进入跳机区，但观察窗口内未记录低流量保护动作",
                "attention",
            )
        return (
            "试验未被有效激励：阻力阶跃后未进入低流量跳机区",
            "attention",
        )

    trip_time_s = float(low_flow_trips[0].time_s)
    prior_competing = [
        event
        for event in intervention_events
        if event.code not in {"low_flow_trip", "safety_trip", "protection_latched"}
        and float(event.time_s) <= trip_time_s + 1.0e-9
    ]
    if prior_competing:
        return (
            "目标未达成：低流量保护前已有其他安全保护介入（"
            + "、".join(event.code for event in prior_competing)
            + "）",
            "attention",
        )
    safety_stops = [
        event
        for event in intervention_events
        if event.code == "safety_trip"
        and float(event.time_s) >= trip_time_s - 1.0e-9
    ]
    if not safety_stops:
        return (
            "不可判定：已记录低流量跳机条件，但缺少最终安全停机事件",
            "incomplete",
        )
    before_trip = after & (times <= trip_time_s + 1.0e-9)
    if bool(np.any(margins_k[before_trip] <= 0.0)):
        return (
            "目标未达成：低流量安全停机前冻结裕量已经降至零或以下",
            "attention",
        )
    return (
        "目标达成：阻力阶跃后低流量保护已触发安全停机，且动作前冻结裕量始终为正",
        "within",
    )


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
    cycle_physical = (
        _nan_cycle_physical_assessment(
            "不可判定：轨迹不完整",
            "incomplete",
        )
        if incomplete
        else assess_cycle_physical_plausibility(
            frame,
            config,
            events=result.events,
            summary=result.summary,
        )
    )
    if (
        not incomplete
        and config.cycle.mode.value == "two_stage_compression"
        and cycle_physical.passed is True
    ):
        cycle_physical = replace(
            cycle_physical,
            status=(
                "集总双级模型内部物理门槛已检查；有限中间库存及两级动态已纳入，"
                "但未经实测标定的完整机组物理一致性不可判定"
            ),
            level="attention",
            passed=None,
        )
    event_codes = {event.code for event in result.events}
    model_state_limited = bool(
        event_codes
        & {
            "evaporator_superheat_model_limit",
            "condenser_subcool_model_limit",
        }
    ) or bool(result.summary.get("model_state_limit_active", False))
    load_step_assessment = (
        assess_load_step_trial(result, config, event_time_s)
        if scenario_id == ScenarioId.LOAD_STEP
        else None
    )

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
        if (
            scenario_id not in {ScenarioId.STARTUP_COOLDOWN, ScenarioId.LOAD_STEP}
            and initialization_steady is False
        ):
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
            assert load_step_assessment is not None
            if not load_step_assessment.trial_valid:
                goal_status = (
                    "试验无效（不是性能不合格）："
                    + "；".join(load_step_assessment.invalid_reasons)
                )
                goal_level = "incomplete"
            elif load_step_assessment.response_passed is not True:
                goal_status = (
                    "试验有效，但阶跃后 PID、制冷能力和压缩机冷媒流量"
                    "未同时出现规定幅度的上升"
                )
                goal_level = "attention"
            elif cycle_physical.passed is not True:
                goal_status = (
                    "试验有效且控制响应方向正确，但持续制冷循环的排热、"
                    "过热度或两相流证据未通过；不能宣称负载后达到新稳态"
                )
                goal_level = (
                    "incomplete"
                    if cycle_physical.level == "incomplete"
                    else "attention"
                )
            elif load_step_assessment.new_steady_state_passed is True:
                goal_status = (
                    "目标达成：温度响应有效，且末端 60 s 热量、储能、"
                    "执行器和冷媒循环均达到新稳态"
                )
                goal_level = "within"
            elif load_step_assessment.new_steady_state_passed is None:
                goal_status = (
                    "试验有效且动态响应方向正确，但末端稳态观察窗口或字段不足；"
                    "尚不能证明持续负载能力"
                )
                goal_level = "attention"
            elif (
                load_step_assessment.new_steady_state_status
                == "short_term_buffered_containment"
            ):
                goal_status = (
                    "水温短时保持在控制带内，但负载/系统仍在储热；"
                    "仅证明热容缓冲下的短时抑制，未证明持续负载能力"
                )
                goal_level = "attention"
            else:
                goal_status = (
                    "试验有效且控制已有响应，但温度、热量、执行器或冷媒循环"
                    "尚未形成新的热平衡"
                )
                goal_level = "attention"
        elif scenario_id == ScenarioId.COMPRESSOR_LOCKOUT:
            goal_status, goal_level = _compressor_lockout_goal_assessment(
                result,
                config,
            )
        elif scenario_id == ScenarioId.LOW_FLOW_FREEZE:
            goal_status, goal_level = _low_flow_goal_assessment(
                result,
                config,
            )
        else:
            goal_status = "工况轨迹已生成：目标结论需结合批次对比与事件"
            goal_level = "informational"

    if frame.empty:
        protection_status = "不可判定：没有保护观察轨迹"
        protection_level = "incomplete"
    else:
        protection_fields_missing = sorted(
            {
                "freeze_margin_k",
                "low_pressure_pa",
                "high_pressure_pa",
            }
            - set(frame.columns)
        )
        if "flow_m3_s" not in frame and "flow_l_min" not in frame:
            protection_fields_missing.append("flow_m3_s 或 flow_l_min")
        if protection_fields_missing:
            protection_status = (
                "不可判定：缺少保护证据字段 "
                + "、".join(protection_fields_missing)
            )
            protection_level = "incomplete"
        elif not config.protection.enabled:
            protection_status = "保护已禁用：仅仿真分析，不能用于真实机组运行"
            protection_level = "risk"
        else:
            flow_ratio = _flow_ratio(frame, config)
            finite_flow = flow_ratio[np.isfinite(flow_ratio)]
            if not finite_flow.size:
                protection_status = "不可判定：流量保护证据均为缺失或非有限值"
                protection_level = "incomplete"
            else:
                minimum_flow_ratio = float(np.min(finite_flow))
                minimum_freeze_margin_k = float(frame["freeze_margin_k"].min())
                minimum_low_pressure_pa = float(frame["low_pressure_pa"].min())
                maximum_high_pressure_pa = float(frame["high_pressure_pa"].max())
                finite_thresholds = all(
                    isfinite(value)
                    for value in (
                        minimum_freeze_margin_k,
                        minimum_low_pressure_pa,
                        maximum_high_pressure_pa,
                    )
                )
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
                if not finite_thresholds:
                    protection_status = "不可判定：保护阈值证据含缺失或非有限值"
                    protection_level = "incomplete"
                else:
                    threshold_risk = bool(
                        minimum_flow_ratio <= config.protection.flow_trip_ratio
                        or minimum_freeze_margin_k
                        <= config.protection.freeze_trip_margin_k
                        or minimum_low_pressure_pa
                        <= config.refrigerant.low_pressure_trip_pa
                        or maximum_high_pressure_pa
                        >= config.refrigerant.high_pressure_trip_pa
                    )
                    warning_signal = bool(
                        minimum_flow_ratio
                        <= config.protection.flow_warning_ratio
                        or minimum_freeze_margin_k
                        <= config.protection.freeze_warning_margin_k
                        or event_codes & {"low_flow_warning", "freeze_warning"}
                    )
                    if trip_event or threshold_risk:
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
        elif incomplete:
            numerical_quality_status = (
                "部分轨迹数值闭合在已保存窗口内未超限；"
                "完整工况数值质量不可判定"
            )
            numerical_quality_level = "incomplete"
            numerical_quality_passed = None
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
        physical_plausibility_status=cycle_physical.status,
        physical_plausibility_level=cycle_physical.level,
        physical_plausibility_passed=cycle_physical.passed,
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
    control_node_name = "水箱" if config.tank.in_loop else "回路供液"
    control_temperature_name = f"{control_node_name}温度"
    frame = result.time_series
    system_equivalent_cycle = _uses_system_equivalent_cycle(config)
    cycle_scope = (
        _system_equivalent_scope_rows(config)
        if system_equivalent_cycle
        else ()
    )
    cycle_equivalent_metrics = (
        _system_equivalent_metric_rows(config, frame, result.summary)
        if system_equivalent_cycle
        else ()
    )
    calibration_data_requirements = (
        _system_equivalent_calibration_requirements(config)
        if system_equivalent_cycle
        else ()
    )
    incomplete = result_is_incomplete(result)
    event_time_s = resolved_result_event_time_s(result, spec)
    assessment = assess_result(
        result,
        config,
        batch.scenario_id,
        event_time_s=event_time_s,
    )
    cycle_physical = (
        _nan_cycle_physical_assessment(
            "不可判定：轨迹不完整",
            "incomplete",
        )
        if incomplete
        else assess_cycle_physical_plausibility(
            frame,
            config,
            events=result.events,
            summary=result.summary,
        )
    )
    if (
        not incomplete
        and config.cycle.mode.value == "two_stage_compression"
        and cycle_physical.passed is True
    ):
        cycle_physical = replace(
            cycle_physical,
            status=(
                "集总双级模型内部物理门槛已检查；有限中间库存及两级动态已纳入，"
                "但未经实测标定的完整机组物理一致性不可判定"
            ),
            level="attention",
            passed=None,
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
            cycle_scope=cycle_scope,
            cycle_equivalent_metrics=cycle_equivalent_metrics,
            calibration_data_requirements=calibration_data_requirements,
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

    kpis = calculate_kpis(
        frame,
        config.tank.setpoint_k,
        event_time_s=event_time_s,
    )
    load_step_assessment: LoadStepTrialAssessment | None = None
    if batch.scenario_id == ScenarioId.LOAD_STEP:
        load_step_assessment = assess_load_step_trial(
            result,
            config,
            event_time_s,
        )
        kpis["recovery_time_s"] = (
            load_step_assessment.recovery_time_s
            if load_step_assessment.trial_valid
            else float("nan")
        )
        if not load_step_assessment.iae_eligible:
            kpis["iae_k_s"] = float("nan")
        if not load_step_assessment.eev_conclusion_eligible:
            kpis["valve_travel"] = float("nan")
    flow_ratio = _flow_ratio(frame, config)
    minimum_flow_ratio = float(np.nanmin(flow_ratio))
    minimum_freeze_margin_k = float(frame["freeze_margin_k"].min())
    minimum_low_pressure_pa = _finite_frame_minimum(frame, "low_pressure_pa")
    maximum_high_pressure_pa = _finite_frame_value(
        frame,
        "high_pressure_pa",
        peak=True,
    )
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
    if incomplete and assessment.numerical_quality_passed is False:
        verdict = (
            "数值质量门禁停止：仅保留门禁前部分轨迹；"
            "完整 KPI 不可判定"
        )
        verdict_level = "risk"
    elif incomplete:
        verdict = "轨迹不完整：完整 KPI 不可判定"
        verdict_level = "incomplete"
    elif load_step_assessment is not None and not load_step_assessment.trial_valid:
        verdict = "负载阶跃试验无效（不是性能不合格）：响应 KPI 不予发布"
        verdict_level = "incomplete"
    elif assessment.numerical_quality_passed is False:
        verdict = "数值质量不合格：工程判定不可用"
        verdict_level = "risk"
    elif assessment.numerical_quality_passed is None:
        verdict = "数值质量不可判定：工程结论降级"
        verdict_level = "incomplete"
    elif assessment.physical_plausibility_passed is False:
        verdict = "持续运行制冷循环物理门槛未通过：工程判定不可用"
        verdict_level = "risk"
    elif trip_event or threshold_risk:
        verdict = "检测到配置阈值风险"
        verdict_level = "risk"
    elif assessment.goal_level == "incomplete":
        verdict = "轨迹完成，但场景目标证据不完整：目标不可判定"
        verdict_level = "incomplete"
    elif assessment.physical_plausibility_level == "attention":
        if assessment.physical_plausibility_passed is True:
            physical_reason = (
                "持续运行物理门槛通过，但曾出现已恢复的制冷循环瞬态越界"
            )
        else:
            physical_reason = "制冷循环物理一致性不可判定"
        attention_reasons = [physical_reason]
        if not config.protection.enabled:
            attention_reasons.append("保护已关闭（仅仿真分析）")
        if model_state_limited:
            attention_reasons.append("触发冷媒模型状态限幅")
        elif warning_signal:
            attention_reasons.append("存在配置预警信号")
        if assessment.goal_level == "attention":
            attention_reasons.append("场景目标未达成")
        verdict = "轨迹完成；" + "；".join(attention_reasons)
        verdict_level = "attention"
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
    if config.tank.in_loop:
        topology_summary = (
            "液体回路拓扑：混合水箱参与循环；有效液体库存 "
            f"{config.tank.active_volume_m3 * 1000.0:g} L；水箱环境 UA "
            f"{config.tank.active_ambient_ua_w_k:g} W/K。"
        )
    else:
        topology_summary = (
            "液体回路拓扑：水箱旁通直通循环；有效等效液体库存 "
            f"{config.tank.active_volume_m3 * 1000.0:g} L；"
            "已旁通水箱的环境 UA 不参与能量边界。"
        )
    condenser_sink_summary = (
        "冷凝器外部热汇："
        f"{float(units.temperature_from_k(config.effective_condenser_sink_temperature_k)):.2f} "
        f"{units.temperature}；"
        + (
            "独立于水箱环境温度，属于本次设备边界条件。"
            if config.condenser_sink_temperature_k is not None
            else "跟随系统环境温度。"
        )
    )
    pressure_summary = (
        "该高级循环仅作系统级等效求解，真实制冷剂高低压与循环点位不发布。"
        if system_equivalent_cycle
        else (
            (
                f"失败前保存样本已观测低压最低 {minimum_pressure:.3f}、"
                f"高压峰值 {maximum_pressure:.3f} {units.pressure}；"
                "这不是完整工况压力 KPI。"
            )
            if incomplete
            else (
                f"低压最低 {minimum_pressure:.3f}、高压最高 {maximum_pressure:.3f} "
                f"{units.pressure}。"
            )
        )
    )
    technical_summary = (
        f"仿真内阈值判定：{verdict}。",
        topology_summary,
        condenser_sink_summary,
        f"数值轨迹完整性：{assessment.trajectory_status}。",
        f"场景目标达成度：{assessment.goal_status}。",
        f"保护观察：{assessment.protection_status}。",
        f"数值质量：{assessment.numerical_quality_status}。",
        f"物理一致性：{assessment.physical_plausibility_status}。",
        (
            f"{prefix}覆盖 0–{displayed_end_time:.2f} {units.time}，请求时长 "
            f"{displayed_request_time:.2f} {units.time}，保存 {len(frame)} 个状态样本。"
        ),
        (
            f"{control_temperature_name}由 {start_temperature:.2f} {units.temperature} 变化到 "
            f"{end_temperature:.2f} {units.temperature}；峰值温差 "
            f"{peak_error:.2f} {units.temperature_delta_label}。"
        ),
        (
            f"最低冻结裕量 {freeze_margin:.2f} {units.temperature_delta_label}，"
            f"最低流量比 {minimum_flow_ratio:.1%}；{pressure_summary}{protection_note}"
        ),
    )
    if system_equivalent_cycle:
        technical_summary += (
            _system_equivalent_cycle_status(config) + "。",
        )
    if load_step_assessment is not None:
        if load_step_assessment.trial_valid:
            response_text = (
                "通过"
                if load_step_assessment.response_passed is True
                else "未通过"
            )
            technical_summary += (
                "负载阶跃有效性门槛通过：阶跃前 30 s 闭环基线稳定，"
                "阶跃时压缩机在线且未被锁定，投影前守恒误差通过；"
                f"阶跃响应判定{response_text}，恢复状态为 "
                f"{_load_step_recovery_label(load_step_assessment.recovery_status)}；"
                f"新稳态状态为 {load_step_assessment.new_steady_state_status}。",
            )
        else:
            technical_summary += (
                "本次负载阶跃属于试验无效（不是性能不合格）："
                + "；".join(load_step_assessment.invalid_reasons)
                + "。IAE、恢复时间和 EEV 开度/选型结论均不发布。",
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
    cycle_point_available = (
        not system_equivalent_cycle
        and cycle_point_columns.issubset(frame.columns)
    )

    load_step_new_steady_limit = bool(
        load_step_assessment is not None
        and load_step_assessment.trial_valid
        and load_step_assessment.new_steady_state_passed is not True
    )
    if incomplete:
        temperature_evidence = (
            f"失败前保存窗口观察到的温差峰值为 {peak_error:.2f} "
            f"{units.temperature_delta_label}；完整工况峰值、IAE 与恢复时间均不可判定。"
        )
        temperature_implication = (
            "轨迹提前终止，这些数值只用于定位失败前状态，不能作为完整工况 KPI。"
        )
    elif load_step_assessment is not None and not load_step_assessment.trial_valid:
        temperature_evidence = (
            f"轨迹观察到的峰值温差为 {peak_error:.2f} "
            f"{units.temperature_delta_label}；由于负载阶跃试验无效，IAE 与恢复时间已屏蔽。"
        )
        temperature_implication = (
            "这是试验条件诊断，不是机组负载响应性能不合格；"
            "不得据此评价 PID、恢复时间或 EEV 选型。"
        )
    elif load_step_new_steady_limit:
        temperature_evidence = (
            f"{control_node_name}从 {start_temperature:.2f} 变化到 {end_temperature:.2f} "
            f"{units.temperature}；峰值温差为 {peak_error:.2f} "
            f"{units.temperature_delta_label}，IAE 为 {iae:.2f} {units.iae_label}；"
            "末端新热平衡门槛尚未通过。"
        )
        temperature_implication = (
            "短时响应与 IAE 可描述当前观察窗口，但不能单独证明持续制冷能力，"
            "也不能发布稳态 EEV 选型结论。"
        )
    else:
        temperature_evidence = (
            f"{control_node_name}从 {start_temperature:.2f} 变化到 {end_temperature:.2f} "
            f"{units.temperature}；峰值温差为 {peak_error:.2f} "
            f"{units.temperature_delta_label}，IAE 为 {iae:.2f} {units.iae_label}。"
        )
        temperature_implication = (
            "完整且有效的轨迹可用于比较控制参数和有效液体容积趋势。"
            if not incomplete
            else "轨迹提前终止，峰值、恢复时间和 IAE 不能作为完整工况 KPI。"
        )

    findings: list[ReportFinding] = [
        ReportFinding(
            verdict_level,
            "温控响应与误差",
            temperature_evidence,
            temperature_implication,
        ),
        ReportFinding(
            "risk" if threshold_risk or trip_event else ("attention" if warning_signal else "within"),
            (
                "流量与冻结裕量（制冷剂压力未判定）"
                if system_equivalent_cycle
                else "流量、冻结与压力裕量"
            ),
            (
                f"最低流量比 {minimum_flow_ratio:.1%}（警告/跳机比 "
                f"{config.protection.flow_warning_ratio:.0%}/{config.protection.flow_trip_ratio:.0%}）；"
                f"最低冻结裕量 {freeze_margin:.2f} {units.temperature_delta_label}；"
                + (
                    "高级循环的真实高低压未由当前系统级等效模型求解。"
                    if system_equivalent_cycle
                    else (
                        (
                            f"失败前保存样本已观测低压最低 {minimum_pressure:.3f}、"
                            f"高压峰值 {maximum_pressure:.3f} {units.pressure}；"
                            "完整工况压力 KPI 不可判定。"
                        )
                        if incomplete
                        else (
                            f"低压最低 {minimum_pressure:.3f}、高压最高 {maximum_pressure:.3f} "
                            f"{units.pressure}。"
                        )
                    )
                )
            ),
            protection_note,
        ),
        ReportFinding(
            (
                "incomplete"
                if incomplete or assessment.numerical_quality_passed is None
                else ("risk" if assessment.numerical_quality_passed is False else "within")
            ),
            (
                "参考包络与系统能量的数值诊断"
                if system_equivalent_cycle
                else "求解完整性与数值诊断"
            ),
            (
                f"求解器 {result.diagnostics.method}；"
                + (
                    "下列质量漂移属于内部参考包络，不是所选高级拓扑的独立冷媒库存守恒验收；"
                    if system_equivalent_cycle
                    else ""
                )
                + "质量漂移 "
                f"{100.0 * result.diagnostics.mass_drift_fraction:.4f}%，能量残差 "
                f"{100.0 * result.diagnostics.energy_residual_fraction:.3f}%；"
                f"投影前最大质量/能量误差 "
                f"{100.0 * result.diagnostics.maximum_pre_projection_mass_error_fraction:.4f}%/"
                f"{100.0 * result.diagnostics.maximum_pre_projection_energy_error_fraction:.4f}%，"
                f"最大投影修正范数 "
                f"{result.diagnostics.maximum_projection_correction_norm:.6g}；"
                f"初态缩放导数范数 "
                f"{float(result.summary.get('initialization_derivative_scaled_inf_norm', float('nan'))):.3e} s⁻¹。"
                f"诊断消息：{result.diagnostics.message}。"
            ),
            (
                "数值质量超限，本工况不能用于工程判定；请先处理守恒或充注量闭合问题。"
                if assessment.numerical_quality_passed is False
                else (
                    "已保存的失败前窗口内未发现数值验收项超限；"
                    "由于轨迹未到达请求终点，完整工况数值质量仍不可判定。"
                    if incomplete
                    else (
                        "这些只证明参考包络与系统级等效能量计算的本次短时数值闭合；"
                        "不证明所选高级拓扑的冷媒质量守恒、物理一致性或完整循环点位。"
                        if system_equivalent_cycle
                        else "这些是本次短时数值闭合指标，不替代一小时守恒、网格/容差收敛或实测验证。"
                    )
                )
            ),
        ),
    ]
    if system_equivalent_cycle:
        scope_values = dict(cycle_scope)
        metric_evidence = "；".join(
            f"{name}：{value}" for name, value in cycle_equivalent_metrics
        )
        findings[0:0] = [
            ReportFinding(
                "attention",
                "高级循环系统级等效运行边界与结论适用范围",
                (
                    f"模式：{scope_values['所选模式']}；支持级别：{scope_values['支持级别']}。"
                    f"可用结论：{scope_values['可用结论']}"
                ),
                (
                    f"不可用结论：{scope_values['不可用结论']}"
                    f"物理判定：{scope_values['物理判定']}。"
                ),
            ),
            ReportFinding(
                "informational",
                "模式专属等效聚合指标",
                metric_evidence,
                (
                    "这些字段只用于系统趋势、配置追溯或名义守恒记账；"
                    "reference_* 压力/点位和内部参考质量流不得改名为真实高级循环测点。"
                ),
            ),
            ReportFinding(
                "attention",
                "升级为真实机组模型所需标定数据",
                "；".join(calibration_data_requirements),
                (
                    "只有在拓扑专属状态方程、独立库存和这些同步实测数据同时具备后，"
                    "才可评价真实压力、COP、充注量分配、部件选型与保护定值。"
                ),
            ),
        ]
    if config.cycle.mode.value == "two_stage_compression":
        stage_columns = (
            "time_s",
            "compressor_path_active",
            "low_stage_compressor_power_w",
            "high_stage_compressor_power_w",
            "intercooler_heat_rejection_w",
            "intermediate_pressure_pa",
            "low_stage_refrigerant_mass_flow_kg_s",
            "high_stage_refrigerant_mass_flow_kg_s",
        )
        valid_stage_indices = np.asarray([], dtype=int)
        if all(column in frame for column in stage_columns):
            try:
                active_values = frame["compressor_path_active"].to_numpy(dtype=float)
                stage_values = {
                    column: frame[column].to_numpy(dtype=float)
                    for column in stage_columns
                    if column != "compressor_path_active"
                }
            except (TypeError, ValueError):
                active_values = np.full(len(frame), np.nan, dtype=float)
                stage_values = {}
            if stage_values:
                valid_stage_sample = np.isfinite(active_values) & np.isclose(
                    active_values,
                    1.0,
                    rtol=0.0,
                    atol=0.0,
                )
                for values in stage_values.values():
                    valid_stage_sample &= np.isfinite(values)
                valid_stage_sample &= (
                    stage_values["low_stage_compressor_power_w"] > 0.0
                )
                valid_stage_sample &= (
                    stage_values["high_stage_compressor_power_w"] > 0.0
                )
                valid_stage_sample &= (
                    stage_values["low_stage_refrigerant_mass_flow_kg_s"]
                    > _REFRIGERANT_FLOW_EPS_KG_S
                )
                valid_stage_sample &= (
                    stage_values["high_stage_refrigerant_mass_flow_kg_s"]
                    > _REFRIGERANT_FLOW_EPS_KG_S
                )
                valid_stage_indices = np.flatnonzero(valid_stage_sample)

        if valid_stage_indices.size:
            stage_index = int(valid_stage_indices[-1])
            stage_row = frame.iloc[stage_index]
            stage_time = float(units.time_from_s(float(stage_row["time_s"])))
            low_stage_power_kw = (
                float(stage_row["low_stage_compressor_power_w"]) / 1000.0
            )
            high_stage_power_kw = (
                float(stage_row["high_stage_compressor_power_w"]) / 1000.0
            )
            intercooler_heat_kw = (
                float(stage_row["intercooler_heat_rejection_w"]) / 1000.0
            )
            intermediate_pressure_display = float(
                units.pressure_from_pa(float(stage_row["intermediate_pressure_pa"]))
            )
            stage_sample_label = (
                "失败前末次有效压缩路径样本"
                if incomplete
                else "末次有效压缩路径样本"
            )
            stage_evidence = (
                f"{stage_sample_label}（t={stage_time:.3f} {units.time}）的一级/二级压缩功分别为 "
                f"{low_stage_power_kw:.3f}/{high_stage_power_kw:.3f} kW，中冷器排热 "
                f"{intercooler_heat_kw:.3f} kW，中间压力 "
                f"{intermediate_pressure_display:.3f} {units.pressure}。"
            )
            stage_level = "incomplete" if incomplete else "attention"
        else:
            stage_evidence = (
                "保存轨迹中没有同时具备有效冷媒流量、正的两级压缩功、"
                "中冷排热和中间压力的双级压缩路径样本；分级运行证据不可判定。"
            )
            stage_level = "incomplete"
        findings.insert(
            0,
            ReportFinding(
                stage_level,
                "双级压缩架构与证据等级",
                stage_evidence,
                (
                    "这些量来自有限中间控制体的质量/能量守恒：p_i、h_i 为连续状态，"
                    "M_i、U_i 由状态与配置容积计算；两级质量流与转速惯性分别求解，"
                    "停机按高压→中压→低压路径均压。它仍是集总缩减模型，不能证明真实"
                    "容器几何、闪蒸罐/EVI、级间管路压降或厂家压缩机地图性能。"
                ),
            ),
        )
    if load_step_assessment is not None:
        trial = load_step_assessment
        baseline_evidence = (
            f"基线时长 {trial.baseline_duration_s:.1f} s、带内占比 "
            f"{trial.baseline_band_fraction:.1%}、温度斜率 "
            f"{trial.baseline_temperature_slope_k_s:.6f} K/s、温度跨度 "
            f"{trial.baseline_temperature_span_k:.4f} K、压缩机在线占比 "
            f"{trial.baseline_compressor_on_fraction:.1%}。阶跃时运行/请求/锁定="
            f"{trial.event_compressor_running}/{trial.event_compressor_requested}/"
            f"{trial.event_compressor_request_blocked}，压缩机冷媒流量 "
            f"{trial.event_compressor_mass_flow_kg_s:.6f} kg/s。"
        )
        if trial.trial_valid:
            response_evidence = (
                f"阶跃后 60 s 内 PID 增量 {trial.pid_output_rise:.4f}，"
                f"蒸发器能力增量 {trial.evaporator_capacity_rise_w:.1f} W "
                f"({trial.evaporator_capacity_rise_fraction:.1%})，"
                f"压缩机冷媒质量流量增量 "
                f"{trial.compressor_mass_flow_rise_kg_s:.6f} kg/s "
                f"({trial.compressor_mass_flow_rise_fraction:.1%})；"
                f"恢复状态：{_load_step_recovery_label(trial.recovery_status)}。"
            )
            trial_level = "within" if trial.response_passed else "attention"
            if trial.response_passed:
                if trial.new_steady_state_passed is True:
                    trial_implication = (
                        "试验条件、动态响应和末端新稳态门槛均通过；IAE、温度回带"
                        "和稳态 EEV 趋势可以在本模型范围内联合评价。"
                    )
                elif (
                    trial.recovery_status
                    == "contained_within_control_band_after_peak"
                ):
                    trial_implication = (
                        "试验条件有效；可以评价 IAE，水温未越出控制带，因此传统恢复时间不适用；"
                        "但在新热平衡门槛通过前，不发布持续负载能力或稳态 EEV 选型结论。"
                    )
                elif trial.recovery_status == "recovered_with_continuous_dwell":
                    trial_implication = (
                        "试验条件有效；可以评价 IAE 和峰后持续回带时间；"
                        "温度回带不等于热平衡，稳态 EEV 结论仍需通过末端门槛。"
                    )
                else:
                    trial_implication = (
                        "试验条件有效且动态响应判定通过；可以评价 IAE，但当前轨迹尚未证实完整恢复目标；"
                        "不发布持续负载能力或稳态 EEV 选型结论。"
                    )
            else:
                trial_implication = (
                    "试验条件有效，但动态制冷响应未达到规定幅度；这是性能/控制结果，"
                    "不是试验无效。IAE 可保留，EEV 开度/行程结论已屏蔽。"
                )
        else:
            response_evidence = "无效原因：" + "；".join(trial.invalid_reasons) + "。"
            trial_level = "incomplete"
            trial_implication = (
                "试验无效（不是性能不合格）；先修复基线、压缩机在线条件或投影前守恒误差，"
                "再评价恢复时间、IAE 和 EEV 开度。"
            )
        findings.insert(
            0,
            ReportFinding(
                trial_level,
                "负载阶跃试验有效性与动态响应",
                baseline_evidence + response_evidence,
                trial_implication,
            ),
        )
        if trial.new_steady_state_passed is None:
            steady_level = "incomplete"
            steady_evidence = (
                f"末端窗口状态：{trial.new_steady_state_status}；可用窗口 "
                f"{trial.terminal_window_duration_s:.1f} s，尚不足以完成 60 s 新稳态判定。"
            )
            steady_implication = (
                "这是观察不足，不是性能失败；延长阶跃后时长并保留完整热量和执行器字段后再判定。"
            )
        else:
            steady_level = (
                "within" if trial.new_steady_state_passed else "attention"
            )
            steady_evidence = (
                f"末端 {trial.terminal_window_duration_s:.1f} s：{control_node_name}/负载温度斜率 "
                f"{trial.terminal_tank_temperature_slope_k_s * 60.0:.4f}/"
                f"{trial.terminal_load_temperature_slope_k_s * 60.0:.4f} K/min；"
                f"蒸发器能力/热输入比 {trial.terminal_evaporator_capacity_ratio:.1%}；"
                f"负载储热 {trial.terminal_load_storage_fraction:.1%}，"
                f"冷侧总储热 {trial.terminal_cold_side_storage_fraction:.1%}；"
                f"PID/转速/EEV 斜率 "
                f"{trial.terminal_pid_slope_per_s:.3e}/"
                f"{trial.terminal_compressor_speed_slope_per_s:.3e}/"
                f"{trial.terminal_eev_slope_per_s:.3e} s⁻¹；"
                f"冷媒库存流量不平衡中位/P95 "
                f"{trial.terminal_refrigerant_mass_imbalance_median_fraction:.1%}/"
                f"{trial.terminal_refrigerant_mass_imbalance_p95_fraction:.1%}。"
            )
            steady_implication = (
                "末端热平衡和控制收敛均通过，可在本模型范围内称为达到新稳态。"
                if trial.new_steady_state_passed
                else (
                    f"{control_temperature_name}带内或已回带只代表短时温控表现；负载实体、储热、执行器或冷媒循环"
                    "仍未收敛，不能证明额定持续制冷能力。"
                )
            )
        findings.insert(
            1,
            ReportFinding(
                steady_level,
                "热量去向与负载后新稳态",
                steady_evidence,
                steady_implication,
            ),
        )
    if cycle_point_available:
        active = frame["compressor_path_active"].to_numpy(dtype=bool)
        suction_k = frame["compressor_suction_temperature_k"].to_numpy(dtype=float)
        discharge_k = frame["compressor_discharge_temperature_k"].to_numpy(dtype=float)
        active_suction_k = suction_k[active]
        active_discharge_k = discharge_k[active]
        condenser_outlet_k = frame["condenser_outlet_temperature_k"].to_numpy(
            dtype=float
        )
        signed_superheat_k = (
            frame["superheat_k"].to_numpy(dtype=float)[active]
            if "superheat_k" in frame
            else np.asarray([], dtype=float)
        )
        signed_subcool_k = (
            frame["subcool_k"].to_numpy(dtype=float)[active]
            if "subcool_k" in frame
            else np.asarray([], dtype=float)
        )
        finite_signed_superheat_k = signed_superheat_k[
            np.isfinite(signed_superheat_k)
        ]
        finite_signed_subcool_k = signed_subcool_k[
            np.isfinite(signed_subcool_k)
        ]
        minimum_signed_superheat_k = (
            float(np.min(finite_signed_superheat_k))
            if finite_signed_superheat_k.size
            else float("nan")
        )
        minimum_signed_subcool_k = (
            float(np.min(finite_signed_subcool_k))
            if finite_signed_subcool_k.size
            else float("nan")
        )
        negative_superheat_risk = bool(
            np.isfinite(minimum_signed_superheat_k)
            and minimum_signed_superheat_k < 0.0
        )
        negative_subcool_risk = bool(
            np.isfinite(minimum_signed_subcool_k)
            and minimum_signed_subcool_k < 0.0
        )
        signed_phase_margin_risk = negative_superheat_risk or negative_subcool_risk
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
        transient_approach = (
            f"{cycle_physical.transient_minimum_condenser_approach_k:.2f} K"
            if np.isfinite(
                cycle_physical.transient_minimum_condenser_approach_k
            )
            else "不可判定"
        )
        sustained_approach = (
            f"{cycle_physical.sustained_minimum_condenser_approach_k:.2f} K"
            if np.isfinite(
                cycle_physical.sustained_minimum_condenser_approach_k
            )
            else "不可判定"
        )
        if (
            np.isfinite(cycle_physical.transient_minimum_superheat_k)
            and cycle_physical.transient_minimum_superheat_k < 0.0
        ):
            transient_superheat = (
                f"{cycle_physical.transient_minimum_superheat_k:.2f} K"
                "（负过热：吸气点低于露点）"
            )
        elif (
            np.isfinite(cycle_physical.transient_minimum_superheat_k)
            and cycle_physical.transient_minimum_superheat_k
            <= _SUPERHEAT_MODEL_BOUNDARY_K
        ):
            transient_superheat = (
                "触及约 0.1 K 的模型下边界"
                f"（保存值 {cycle_physical.transient_minimum_superheat_k:.3f} K，"
                "不作为精确物理预测）"
            )
        elif np.isfinite(cycle_physical.transient_minimum_superheat_k):
            transient_superheat = (
                f"{cycle_physical.transient_minimum_superheat_k:.2f} K"
            )
        else:
            transient_superheat = "不可判定（时序缺少有效 superheat_k 样本）"
        sustained_superheat = (
            f"{cycle_physical.sustained_minimum_superheat_k:.2f} K"
            if np.isfinite(cycle_physical.sustained_minimum_superheat_k)
            else "不可判定"
        )
        minimum_subcool = (
            f"{minimum_signed_subcool_k:.2f} K"
            + (
                "（负过冷：冷凝器出口未形成过冷液体）"
                if negative_subcool_risk
                else ""
            )
            if np.isfinite(minimum_signed_subcool_k)
            else "不可判定"
        )
        quality_evidence = (
            f"{cycle_physical.sustained_two_phase_quality_fraction:.1%}"
            if np.isfinite(
                cycle_physical.sustained_two_phase_quality_fraction
            )
            else "不可判定"
        )
        window_evidence = (
            f"{cycle_physical.window_start_s:.2f}–"
            f"{cycle_physical.window_end_s:.2f} s"
            if np.isfinite(cycle_physical.window_start_s)
            else "不可判定"
        )
        findings.append(
            ReportFinding(
                "risk" if signed_phase_margin_risk else cycle_physical.level,
                "制冷循环点位状态",
                (
                    f"有冷媒流量时吸气温度范围 {suction_range}，排气最高温度 "
                    f"{discharge_peak}；冷凝器出口温度范围 {condenser_outlet_range}；"
                    f"EEV 阀前后最大温降 {maximum_valve_drop:.2f} "
                    f"{units.temperature_delta_label}。节流前后最大比焓差 "
                    f"{maximum_isenthalpic_error:.6g} {units.enthalpy_axis_label}；"
                    f"全过程冷凝出口相对外部热汇最低温差 {transient_approach}，"
                    f"全过程最低过热度 {transient_superheat}，"
                    f"有冷媒流量时最低过冷度 {minimum_subcool}。持续运行评估窗口 "
                    f"{window_evidence}：冷凝出口最低温差 {sustained_approach}，"
                    f"最低过热度 {sustained_superheat}，阀后两相干度有效样本占比 "
                    f"{quality_evidence}。物理判定：{cycle_physical.status}。"
                ),
                (
                    (
                        "负过热表示吸气点低于露点，负过冷表示冷凝器出口高于泡点；"
                        "应按湿吸气/阀前未保证液相或点位模型失配处理，不能截成 0 K。"
                    )
                    if signed_phase_margin_risk
                    else (
                        "持续运行窗口仍违反热沉温差、阀后两相、过热度或排热方向门槛；"
                        "在重新标定充注量/冷凝器/EEV 前，不把该循环解释为工程可实现状态。"
                    )
                    if cycle_physical.passed is False
                    else (
                        "启动瞬态端差曾越界，但持续运行窗口已经恢复；"
                        "该瞬态保留为控制与模型证据，完整机组的实机一致性仍因未标定而不可判定。"
                        if cycle_physical.transient_excursion_recovered
                        else (
                            "循环物理字段或连续运行窗口不足，不能用启动极值替代稳定循环判定。"
                            if cycle_physical.passed is None
                            else (
                                "持续运行点位满足当前环境温差、阀后闪蒸和过热度门槛；"
                                "它们仍是零维集总状态重建，不是现场传感器或厂家性能曲线。"
                            )
                        )
                    )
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
            if batch.scenario_id == ScenarioId.LOAD_STEP:
                compared_assessment = assess_load_step_trial(
                    compared_result,
                    compared_config,
                    compared_event,
                )
                if not compared_assessment.trial_valid:
                    continue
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
            "定义与口径": f"事件窗口内{control_temperature_name}相对设定值的最大绝对偏差。",
        },
        {
            "指标": "IAE",
            "定义与口径": "有效试验的事件窗口内，绝对温差对保存时间样本的梯形积分；无效负载阶跃不发布。",
        },
        {
            "指标": "负载阶跃有效性",
            "定义与口径": "要求阶跃前连续 30 s 稳定闭环基线、阶跃时压缩机已请求且在线未锁定、数值质量通过且无冷媒模型限幅。",
        },
        {
            "指标": "恢复时间",
            "定义与口径": f"这是{control_temperature_name}回带时间：有效负载阶跃必须先发生温控带外可识别偏移、随后出现峰值，并在峰后连续回到控制带 60 s；全程未越带时不定义。它不等于系统达到热平衡。",
        },
        {
            "指标": "负载后新稳态",
            "定义与口径": f"末端连续 60 s 同时检查{control_node_name}/负载实体温度斜率与跨度、蒸发器能力/热输入、各储热功率、PID/转速/EEV 收敛、压力斜率和冷媒库存流量差；任一未通过都不能证明持续负载能力。",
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
    if config.cycle.mode.value == "two_stage_compression":
        methods += (
            "双级模式设置有限、均匀混合的中间冷媒控制体：以 p_i/h_i 为积分坐标，"
            "由质量和内能守恒得到 M_i/U_i；两级质量流及转速惯性分别求解。"
            "几何平均压力乘配置倍率只作为两级转速协调目标，停机按高压→中压→低压路径均压。",
        )
    if system_equivalent_cycle:
        methods += (
            "高级循环采用系统级能量守恒等效运行：参考循环只提供制冷能力/功率包络，"
            "原始循环模式身份、控制和保护参数保留；参考压力与点位仅保存在 reference_* 字段。",
        )
    limitations = [
        "模型参数为合成示例，尚未用真实机组数据完成容量、压力或动态响应标定。",
        "蒸发器/冷凝器区段是固定维经验比例，不是真实拓扑切换、几何长度或 CFD 空间场。",
        "保护在控制采样点判断，不是连续事件根定位；保存样本也可能晚于实际阈值进入时刻。",
        "当前没有一小时守恒、系统容差收敛或双锚点容量标定验收。",
        "制冷循环点位采用零容积连接，不含吸排气管热漏或换热器分布式压降；相邻接口重合属于模型定义。",
        "压缩机无冷媒流量时的吸排气状态不代表实际流动测点，页面曲线会主动断开。",
    ]
    if config.cycle.mode.value == "two_stage_compression":
        limitations.insert(
            0,
            "双级模式虽已包含有限集总中间库存、两级独立质量流/转速惯性及高→中→低停机均压，"
            "但不含真实中间容器或中冷器几何、闪蒸罐/EVI、级间管路压降、逐级独立启停/保护、"
            "厂家压缩机地图或实测标定；不得据此完成真实机组选型与稳定性验收。",
        )
    if system_equivalent_cycle:
        limitations.insert(
            0,
            "当前高级循环只完成系统级等效动态，不含拓扑专属冷媒状态方程；真实高低压、循环点位、过热度、过冷度、充注量分配与部件选型均不可判定。",
        )
    if not config.tank.in_loop:
        limitations.insert(
            0,
            "直通回路使用单一集总等效液体节点，不包含管路分布温差、输运延迟或局部热漏。",
        )
    if incomplete:
        limitations.insert(0, "本工况轨迹不完整，所有完整 KPI 与批次排名均不可用于最终比较。")
    if load_step_assessment is not None and not load_step_assessment.trial_valid:
        limitations.insert(
            0,
            "本次负载阶跃未通过试验有效性门槛；IAE、恢复时间与 EEV 开度/选型结论均已屏蔽，这不代表机组性能不合格。",
        )
    if load_step_new_steady_limit:
        limitations.insert(
            0,
            f"本次负载阶跃尚未通过末端新热平衡门槛；{control_temperature_name}短时带内、峰值回落或 IAE 较小均不能单独证明持续制冷能力，也不能发布稳态 EEV 选型结论。",
        )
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
    if system_equivalent_cycle:
        recommendations.append(
            "若要评价该高级拓扑的压力、状态点、COP 或部件选型，应补建独立冷媒库存、拓扑专属换热/节流状态，并用实机数据标定后再计算。"
        )
    if incomplete:
        recommendations.append("先查看求解器消息、物性有效范围和失败时刻，再重新运行工况。")
    if load_step_assessment is not None and not load_step_assessment.trial_valid:
        if not load_step_assessment.baseline_passed:
            recommendations.append(
                "先让闭环在设定带内稳定运行至少 30 s，并确认温度斜率、跨度和压缩机在线占比通过，再施加负载阶跃。"
            )
        if not load_step_assessment.event_compressor_online_passed:
            recommendations.append(
                "确保阶跃时压缩机已运行、制冷请求有效、最小停机锁定已解除且压缩机冷媒流量大于零。"
            )
        if not load_step_assessment.numerical_quality_passed:
            recommendations.append(
                "先把投影前质量/能量误差和投影修正量降到验收限值内，再评价恢复时间、IAE 与 EEV 开度。"
            )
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
    if load_step_assessment is not None and load_step_assessment.trial_valid:
        if load_step_assessment.new_steady_state_passed is False:
            recommendations.append(
                "延长阶跃后观察时间，直到负载实体温度、蒸发器能力/热输入、各储热功率、PID、压缩机转速、EEV 和冷媒库存流量差同时收敛；若执行器接近上限且热差仍大，应重新标定压缩机能力、换热器 UA 和冷媒充注量。"
            )
        elif load_step_assessment.new_steady_state_passed is None:
            recommendations.append(
                "当前末端 60 s 新稳态证据不足；延长仿真并用当前版本重新生成完整热量去向字段。"
            )
        if (
            load_step_assessment.recovery_status
            == "contained_within_control_band_after_peak"
        ):
            recommendations.append(
                "本次有效阶跃已形成可辨识带内峰值并回落，且全过程未越出控制带；"
                "保留该工况作为控制基线，不发布传统越带恢复时间。"
            )
        elif load_step_assessment.recovery_status == "no_identifiable_excursion":
            recommendations.append(
                "本次有效阶跃中水温始终处于控制带内，因此恢复时间不适用；如需辨识峰值动态，应在不越过安全边界的前提下调整阶跃幅度或观察窗口。"
            )
        elif not isfinite(kpis["recovery_time_s"]):
            recommendations.append(
                "当前窗口内尚未完成峰后连续回带 60 s；延长合理仿真时长，并比较有效液体容积、PID 和负载敏感性。"
            )
    elif load_step_assessment is None and not isfinite(kpis["recovery_time_s"]):
        recommendations.append("当前窗口内未观察到恢复；延长合理仿真时长，并比较有效液体容积、PID 和负载敏感性。")
    if not recommendations:
        recommendations.append("保持当前配置作为趋势基线，并用有效液体容积、PID、负载阶跃和低流量场景做交叉敏感性检查。")
    recommendations.append("用实测温度、流量、压力和压缩机状态数据标定后，再讨论工程接受标准。")

    open_questions = (
        "真实负载谱、环境边界和控制采样周期是否与当前场景一致？",
        "泵曲线、系统阻力、换热器 UA、冷媒充注量和冷却液冻结点是否已有实测依据？",
        "厂家高低压、防冻和最小开停阈值与当前合成配置是否一致？",
        "在更长时长和更严容差下，主要 KPI 是否保持收敛？",
    )
    pressure_metric_value = (
        "不发布（系统级等效未求解真实压力）"
        if system_equivalent_cycle
        else _format_number(maximum_pressure, units.pressure, 3)
    )
    if incomplete:
        metrics = (
            ("仿真内判定", verdict),
            ("部分轨迹最大温差", _format_number(peak_error, units.temperature_delta_label)),
            ("部分轨迹最低冻结裕量", _format_number(freeze_margin, units.temperature_delta_label)),
            ("部分轨迹最低流量比", f"{minimum_flow_ratio:.1%}"),
            ("恢复时间", "不可判定"),
        )
    elif load_step_assessment is not None and not load_step_assessment.trial_valid:
        metrics = (
            ("仿真内判定", verdict),
            ("轨迹观察峰值温差", _format_number(peak_error, units.temperature_delta_label)),
            ("IAE", "不发布（试验无效）"),
            ("恢复时间", "不发布（试验无效）"),
            ("EEV 开度结论", "不发布（试验无效）"),
            ("真实最高高压", pressure_metric_value),
        )
    else:
        metrics = (
            ("仿真内判定", verdict),
            ("峰值温差", _format_number(peak_error, units.temperature_delta_label)),
            ("IAE", _format_number(iae, units.iae_label)),
            *(
                (
                    (
                        "负载后新热平衡",
                        (
                            "通过"
                            if load_step_assessment.new_steady_state_passed is True
                            else (
                                "未通过（"
                                + load_step_assessment.new_steady_state_status
                                + "）"
                                if load_step_assessment.new_steady_state_passed is False
                                else "观察不足"
                            )
                        ),
                    ),
                )
                if load_step_assessment is not None
                else ()
            ),
            ("最低冻结裕量", _format_number(freeze_margin, units.temperature_delta_label)),
            ("真实最高高压", pressure_metric_value),
            ("最低流量比", f"{minimum_flow_ratio:.1%}"),
            (
                "恢复时间",
                "不适用（水温未越出控制带）"
                if load_step_assessment is not None
                and load_step_assessment.recovery_status
                in {
                    "no_identifiable_excursion",
                    "contained_within_control_band_after_peak",
                }
                else _format_number(recovery_time, units.time),
            ),
        )
    return TechnicalInterpretationReport(
        title=title,
        verdict=verdict,
        selected_label=selected_label,
        technical_summary=technical_summary,
        cycle_scope=cycle_scope,
        cycle_equivalent_metrics=cycle_equivalent_metrics,
        calibration_data_requirements=calibration_data_requirements,
        findings=tuple(findings),
        metric_definitions=metric_definitions,
        methods=methods,
        limitations=tuple(limitations),
        recommendations=tuple(recommendations),
        open_questions=open_questions,
        metrics=metrics,
        assessment=assessment,
    )
