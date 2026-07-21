"""Pure overview-dashboard view models built from saved simulation evidence.

This module deliberately contains no Streamlit code.  It converts a validated
configuration and an optional saved scenario batch into immutable, display-ready
data.  Missing evidence stays missing: an unrun dashboard never invents normal
protection states, live measurements, or KPI values.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Literal

import pandas as pd

from .config import ScenarioId, SimulationConfig
from .display_units import DisplayUnits
from .engine import SimulationResult, build_effective_config
from .presets import match_preset
from .reporting import RunAssessment, assess_result
from .scenarios import (
    LOAD_STEP_CONTROL_BAND_K,
    ScenarioBatchResult,
    resolved_result_event_time_s,
    result_is_incomplete,
)
from .ui import precision_option_for, scenario_display_name


EvidenceLevel = Literal[
    "unassessed",
    "within",
    "attention",
    "risk",
    "incomplete",
]
RunState = Literal["not_run", "complete", "partial", "failed"]


@dataclass(frozen=True, slots=True)
class OverviewField:
    """One of the seven configuration facts shown across the overview header."""

    key: str
    label: str
    display_value: str
    unit: str = ""
    detail: str = ""
    raw_value: float | str | None = None


@dataclass(frozen=True, slots=True)
class KeyStatus:
    """Latest saved value and its recent saved-sample trend."""

    key: str
    label: str
    display_value: str
    unit: str
    raw_value: float | str | bool | None
    trend: tuple[float, ...]
    level: EvidenceLevel


@dataclass(frozen=True, slots=True)
class ProtectionStatus:
    """Evidence-backed status for one protection or compressor lockout rule."""

    key: str
    label: str
    status: str
    level: EvidenceLevel
    detail: str = ""


@dataclass(frozen=True, slots=True)
class KpiStatus:
    """One headline KPI; unavailable values are represented by ``None``/``--``."""

    key: str
    label: str
    display_value: str
    unit: str
    raw_value: float | None
    level: EvidenceLevel


@dataclass(frozen=True, slots=True)
class OverviewRunStatus:
    """Whether the displayed evidence is absent, complete, partial, or failed."""

    state: RunState
    label: str
    level: EvidenceLevel
    conclusion: str
    solver: str
    latest_time_s: float | None
    requested_duration_s: float
    result_label: str | None


@dataclass(frozen=True, slots=True)
class OverviewSnapshot:
    """Complete data contract consumed by the overview page renderer."""

    fields: tuple[OverviewField, ...]
    key_statuses: tuple[KeyStatus, ...]
    protections: tuple[ProtectionStatus, ...]
    kpis: tuple[KpiStatus, ...]
    run_status: OverviewRunStatus
    assessment: RunAssessment | None
    scenario_id: ScenarioId | None
    scenario_name: str
    result_label: str | None
    has_result: bool
    empty_message: str | None


_NOT_EVALUATED = "未评估"
_MISSING = "--"
_TREND_POINTS = 30


def _resolved_display_units(
    display_units: DisplayUnits | None,
) -> tuple[DisplayUnits, bool]:
    """Return presentation units and whether legacy dashboard defaults apply.

    The overview predates the shared result-unit selector and historically used
    MPa(a), L/min, seconds and degrees Celsius.  Keeping a separate legacy flag
    lets callers that omit ``display_units`` retain that exact public contract,
    while explicit callers receive the shared :class:`DisplayUnits` semantics.
    """

    if display_units is None:
        return DisplayUnits(pressure="MPa(a)"), True
    return display_units, False


def _temperature_delta_unit(units: DisplayUnits, *, legacy: bool) -> str:
    # The legacy overview labelled signed SH/SC values as degrees Celsius.
    # Explicit unit selection follows the shared unit module (K or Δ°F).
    return "°C" if legacy else units.temperature_delta_label


def _finite_float(value: object) -> float | None:
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return None
    return converted if isfinite(converted) else None


def _format_number(value: float | None, digits: int) -> str:
    if value is None:
        return _MISSING
    return f"{value:.{digits}f}"


def _latest(frame: pd.DataFrame, column: str, scale: float = 1.0, offset: float = 0.0) -> float | None:
    if frame.empty or column not in frame:
        return None
    value = _finite_float(frame[column].iloc[-1])
    return None if value is None else value * scale + offset


def _trend(
    frame: pd.DataFrame,
    column: str,
    *,
    scale: float = 1.0,
    offset: float = 0.0,
    points: int = _TREND_POINTS,
) -> tuple[float, ...]:
    if frame.empty or column not in frame:
        return ()
    numeric = pd.to_numeric(frame[column], errors="coerce")
    finite = numeric[numeric.map(lambda value: _finite_float(value) is not None)]
    if finite.empty:
        return ()
    return tuple(float(value) * scale + offset for value in finite.tail(points))


def _scenario_from_batch_or_selection(
    batch: ScenarioBatchResult | None,
    selected_scenario_id: ScenarioId | None,
) -> ScenarioId | None:
    return batch.scenario_id if batch is not None else selected_scenario_id


def _overview_fields(
    config: SimulationConfig,
    scenario_id: ScenarioId | None,
) -> tuple[OverviewField, ...]:
    matched = match_preset(config)
    coolant_name = config.coolant.name.upper()
    coolant_short = (
        "MEG40"
        if "MEG[0.40]" in coolant_name
        else config.coolant.name.removeprefix("INCOMP::")
    )
    if matched is None:
        refrigerant_value = f"{config.refrigerant.name} / {coolant_short}"
        refrigerant_detail = "自定义/已修改配置"
    else:
        refrigerant_value = (
            f"{config.refrigerant.name} / {coolant_short} V{matched.revision}"
        )
        refrigerant_detail = (
            "物性候选" if matched.calibration_kind == "property_only" else "合成约束预设"
        )
    scenario_name = scenario_display_name(scenario_id) if scenario_id is not None else "未选择"
    scenario_key = scenario_id.value if scenario_id is not None else _MISSING
    setpoint_c = config.tank.setpoint_k - 273.15
    precision = precision_option_for(config)
    return (
        OverviewField("scenario", "场景", scenario_name, detail=scenario_key, raw_value=scenario_key),
        OverviewField(
            "duration",
            "仿真时长",
            f"{config.solver.duration_s:g}",
            "s",
            detail=f"{config.solver.duration_s / 60.0:g} min",
            raw_value=config.solver.duration_s,
        ),
        OverviewField(
            "control_period",
            "时间步长",
            f"{config.controller.control_period_s:g}",
            "s",
            detail="离散控制周期",
            raw_value=config.controller.control_period_s,
        ),
        OverviewField(
            "refrigerant",
            "冷媒/整机预设",
            refrigerant_value,
            detail=refrigerant_detail,
            raw_value=config.refrigerant.name,
        ),
        OverviewField(
            "charge",
            "总充注量",
            f"{config.refrigerant.charge_kg:.3f}",
            "kg",
            detail="配置一致性约束",
            raw_value=config.refrigerant.charge_kg,
        ),
        OverviewField(
            "setpoint",
            "设定温度",
            f"{setpoint_c:.1f}",
            "°C",
            detail=(
                "混合水箱目标温度"
                if config.tank.in_loop
                else "直通回路供液目标温度"
            ),
            raw_value=setpoint_c,
        ),
        OverviewField(
            "precision",
            "精度档",
            precision,
            detail=f"rtol={config.solver.rtol:g}, atol={config.solver.atol:g}",
            raw_value=precision,
        ),
    )


def _unassessed_key_statuses(
    units: DisplayUnits,
    *,
    legacy_units: bool,
    tank_in_loop: bool,
) -> tuple[KeyStatus, ...]:
    delta_unit = _temperature_delta_unit(units, legacy=legacy_units)
    definitions = (
        (
            "tank_temperature",
            "水箱温度" if tank_in_loop else "回路供液温度",
            units.temperature,
        ),
        ("load_temperature", "负载实体温度", units.temperature),
        ("flow", "流量", units.flow),
        ("low_pressure", "低压", units.pressure),
        ("high_pressure", "高压", units.pressure),
        ("compressor_speed", "压缩机转速比例", "%"),
        ("eev_opening", "EEV 开度", "%"),
        ("superheat", "过热度（SH_calc）", delta_unit),
        ("subcool", "过冷度（SC_calc）", delta_unit),
        ("low_flow_warning", "低流量预警", ""),
    )
    return tuple(
        KeyStatus(key, label, _MISSING, unit, None, (), "unassessed")
        for key, label, unit in definitions
    )


def _key_statuses(
    frame: pd.DataFrame,
    *,
    completed: bool,
    units: DisplayUnits,
    legacy_units: bool,
    tank_in_loop: bool,
) -> tuple[KeyStatus, ...]:
    if frame.empty:
        return _unassessed_key_statuses(
            units,
            legacy_units=legacy_units,
            tank_in_loop=tank_in_loop,
        )

    delta_unit = _temperature_delta_unit(units, legacy=legacy_units)
    specifications = (
        (
            "tank_temperature",
            "水箱温度" if tank_in_loop else "回路供液温度",
            "tank_temperature_k",
            units.temperature_from_k,
            units.temperature,
            2,
        ),
        (
            "load_temperature",
            "负载实体温度",
            "load_temperature_k",
            units.temperature_from_k,
            units.temperature,
            2,
        ),
        ("flow", "流量", "flow_m3_s", units.flow_from_m3_s, units.flow, 2),
        (
            "low_pressure",
            "低压",
            "low_pressure_pa",
            units.pressure_from_pa,
            units.pressure,
            3,
        ),
        (
            "high_pressure",
            "高压",
            "high_pressure_pa",
            units.pressure_from_pa,
            units.pressure,
            3,
        ),
        (
            "compressor_speed",
            "压缩机转速比例",
            "compressor_speed_fraction",
            lambda value: float(value) * 100.0,
            "%",
            1,
        ),
        (
            "eev_opening",
            "EEV 开度",
            "eev_opening",
            lambda value: float(value) * 100.0,
            "%",
            1,
        ),
        # Signed public outputs are intentionally not clipped.  Negative values
        # are physically meaningful diagnostic evidence and must remain visible.
        (
            "superheat",
            "过热度（SH_calc）",
            "superheat_k",
            units.temperature_delta_from_k,
            delta_unit,
            2,
        ),
        (
            "subcool",
            "过冷度（SC_calc）",
            "subcool_k",
            units.temperature_delta_from_k,
            delta_unit,
            2,
        ),
    )
    level: EvidenceLevel = "within" if completed else "incomplete"
    statuses: list[KeyStatus] = []
    for key, label, column, converter, unit, digits in specifications:
        raw_value = _latest(frame, column)
        value = (
            None
            if raw_value is None
            else _finite_float(converter(raw_value))
        )
        trend_values = tuple(
            converted
            for sample in _trend(frame, column)
            if (converted := _finite_float(converter(sample))) is not None
        )
        statuses.append(
            KeyStatus(
                key,
                label,
                _format_number(value, digits),
                unit,
                value,
                trend_values,
                level if value is not None else "unassessed",
            )
        )

    active_alarms = _active_alarms(frame)
    if "low_flow_trip" in active_alarms:
        warning_value, warning_level = "已跳机", "risk"
    elif "low_flow_warning" in active_alarms:
        warning_value, warning_level = "预警", "attention"
    elif completed:
        warning_value, warning_level = "未触发", "within"
    else:
        warning_value, warning_level = "不可判定", "incomplete"
    flow_trend = statuses[2].trend
    statuses.append(
        KeyStatus(
            "low_flow_warning",
            "低流量预警",
            warning_value,
            "",
            warning_value,
            flow_trend,
            warning_level,
        )
    )
    return tuple(statuses)


def _active_alarms(frame: pd.DataFrame) -> set[str]:
    if frame.empty or "alarms" not in frame:
        return set()
    value = frame["alarms"].iloc[-1]
    if not isinstance(value, str):
        return set()
    return {item.strip() for item in value.split(",") if item.strip()}


def _protection_statuses(
    config: SimulationConfig,
    result: SimulationResult | None,
    *,
    completed: bool,
) -> tuple[ProtectionStatus, ...]:
    definitions = (
        ("high_pressure", "高压保护", ("high_pressure_trip",)),
        ("low_pressure", "低压保护", ("low_pressure_trip",)),
        ("low_flow", "低流量保护", ("low_flow_warning", "low_flow_trip")),
        ("freeze", "防冻保护", ("freeze_warning", "freeze_trip")),
        ("sensor_fault", "传感器故障", ("sensor_fault",)),
    )
    if result is None:
        basic = [
            ProtectionStatus(key, label, _NOT_EVALUATED, "unassessed")
            for key, label, _ in definitions
        ]
        basic.extend(
            (
                ProtectionStatus("minimum_on", "压缩机最小运行时间", _NOT_EVALUATED, "unassessed"),
                ProtectionStatus("minimum_off", "压缩机最小停机时间", _NOT_EVALUATED, "unassessed"),
            )
        )
        return _ordered_protections(basic)

    if not config.protection.enabled:
        basic = [
            ProtectionStatus(
                key,
                label,
                "保护禁用",
                "risk",
                "仅允许仿真风险分析；不得据此绕过真实机组保护。",
            )
            for key, label, _ in definitions
        ]
    else:
        event_codes = {event.code for event in result.events}
        active_alarms = _active_alarms(result.time_series)
        basic = []
        for key, label, codes in definitions:
            active = tuple(code for code in codes if code in active_alarms)
            historical = tuple(code for code in codes if code in event_codes)
            history_detail = (
                f"本次运行曾触发：{'、'.join(historical)}" if historical else ""
            )
            if active:
                trip = any(code.endswith("_trip") or code == "sensor_fault" for code in active)
                detail_parts = [f"当前：{'、'.join(active)}"]
                if history_detail:
                    detail_parts.append(history_detail)
                basic.append(
                    ProtectionStatus(
                        key,
                        label,
                        "已触发" if trip else "出现预警",
                        "risk" if trip else "attention",
                        "；".join(detail_parts),
                    )
                )
            elif completed:
                basic.append(
                    ProtectionStatus(
                        key,
                        label,
                        "未触发",
                        "within",
                        history_detail,
                    )
                )
            else:
                basic.append(
                    ProtectionStatus(
                        key,
                        label,
                        "不可判定",
                        "incomplete",
                        history_detail,
                    )
                )

    event_codes = {event.code for event in result.events}
    blocked = bool(_latest(result.time_series, "compressor_request_blocked") or False)
    remaining_s = _latest(result.time_series, "compressor_lockout_remaining_s")
    lockout_specs = (
        ("minimum_on", "压缩机最小运行时间", "minimum_on_time"),
        ("minimum_off", "压缩机最小停机时间", "minimum_off_time"),
    )
    current_lockout_code: str | None = None
    if blocked:
        lockout_events = [
            event
            for event in result.events
            if event.code in {"minimum_on_time", "minimum_off_time"}
        ]
        if lockout_events:
            current_lockout_code = max(
                lockout_events,
                key=lambda event: event.time_s,
            ).code
    for key, label, event_code in lockout_specs:
        history_detail = (
            f"本次运行曾触发：{event_code}" if event_code in event_codes else ""
        )
        if blocked and event_code == current_lockout_code:
            detail_parts = [
                f"剩余 {remaining_s:.1f} s"
                if remaining_s is not None
                else "请求被锁定"
            ]
            if history_detail:
                detail_parts.append(history_detail)
            basic.append(
                ProtectionStatus(
                    key,
                    label,
                    "锁定中",
                    "attention",
                    "；".join(detail_parts),
                )
            )
        elif completed:
            basic.append(
                ProtectionStatus(
                    key,
                    label,
                    "未触发锁定",
                    "within",
                    history_detail,
                )
            )
        else:
            basic.append(
                ProtectionStatus(
                    key,
                    label,
                    "不可判定",
                    "incomplete",
                    history_detail,
                )
            )
    return _ordered_protections(basic)


def _ordered_protections(items: list[ProtectionStatus]) -> tuple[ProtectionStatus, ...]:
    """Keep the safety chain in the same order users scan it on the dashboard."""

    order = {
        "high_pressure": 0,
        "low_pressure": 1,
        "low_flow": 2,
        "freeze": 3,
        "minimum_on": 4,
        "minimum_off": 5,
        "sensor_fault": 6,
    }
    return tuple(sorted(items, key=lambda item: order[item.key]))


def _compressor_energy_kwh(frame: pd.DataFrame) -> float | None:
    if frame.empty or "time_s" not in frame or "compressor_power_w" not in frame:
        return None
    data = frame[["time_s", "compressor_power_w"]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(data) < 2:
        return None
    times = data["time_s"].to_numpy(dtype=float)
    powers = data["compressor_power_w"].to_numpy(dtype=float)
    if not all(isfinite(value) for value in (*times, *powers)):
        return None
    # pandas/numpy are already runtime dependencies; importing numpy here would
    # add no capability, so use the trapezoidal sum directly.
    energy_j = sum(
        0.5 * (powers[index - 1] + powers[index]) * (times[index] - times[index - 1])
        for index in range(1, len(times))
        if times[index] >= times[index - 1]
    )
    return float(energy_j / 3.6e6)


def _recovery_band_k(
    result: SimulationResult | None,
    config: SimulationConfig,
    scenario_id: ScenarioId | None,
) -> float | None:
    """Resolve the actual band that defines the reported recovery KPI."""

    if result is not None:
        for key in (
            "recovery_band_k",
            "control_band_k",
            "temperature_band_k",
            "kpi_band_k",
        ):
            value = _finite_float(result.summary.get(key))
            if value is not None and value >= 0.0:
                return value

    # This optional attribute keeps the overview forward-compatible with a
    # configuration model that explicitly discloses its KPI recovery band.
    # ``deadband_k`` is intentionally not substituted: it controls compressor
    # hysteresis and need not equal the recovery criterion.
    configured = _finite_float(getattr(config.controller, "recovery_band_k", None))
    if configured is not None and configured >= 0.0:
        return configured
    if scenario_id == ScenarioId.LOAD_STEP:
        return LOAD_STEP_CONTROL_BAND_K
    return None


def _recovery_label(
    result: SimulationResult | None,
    config: SimulationConfig,
    scenario_id: ScenarioId | None,
    units: DisplayUnits,
    *,
    legacy_units: bool,
) -> str:
    band_k = _recovery_band_k(result, config, scenario_id)
    if band_k is None:
        return "恢复时间"
    displayed_band = _finite_float(units.temperature_delta_from_k(band_k))
    if displayed_band is None:
        return "恢复时间"
    delta_unit = _temperature_delta_unit(units, legacy=legacy_units)
    return f"恢复时间（±{displayed_band:g} {delta_unit}）"


def _kpis(
    result: SimulationResult | None,
    *,
    completed: bool,
    config: SimulationConfig,
    scenario_id: ScenarioId | None,
    units: DisplayUnits,
    legacy_units: bool,
) -> tuple[KpiStatus, ...]:
    delta_unit = _temperature_delta_unit(units, legacy=legacy_units)
    definitions = (
        (
            "peak_error",
            "峰值温差",
            "peak_absolute_error_k",
            delta_unit,
            2,
            units.temperature_delta_from_k,
        ),
        (
            "recovery_time",
            _recovery_label(
                result,
                config,
                scenario_id,
                units,
                legacy_units=legacy_units,
            ),
            "recovery_time_s",
            units.time,
            1,
            units.time_from_s,
        ),
        (
            "iae",
            "IAE",
            "iae_k_s",
            "°C·s" if legacy_units else units.iae_label,
            2,
            units.iae_from_k_s,
        ),
        (
            "high_pressure_peak",
            "压力峰值（高压）",
            "maximum_high_pressure_pa",
            units.pressure,
            3,
            units.pressure_from_pa,
        ),
    )
    if result is None:
        return tuple(
            KpiStatus(key, label, _MISSING, unit, None, "unassessed")
            for key, label, _, unit, _, _ in definitions
        ) + (KpiStatus("energy", "压缩机能耗估计", _MISSING, "kWh", None, "unassessed"),)

    level: EvidenceLevel = "within" if completed else "incomplete"
    items: list[KpiStatus] = []
    for key, label, summary_key, unit, digits, converter in definitions:
        raw = _finite_float(result.summary.get(summary_key))
        value = None if raw is None else _finite_float(converter(raw))
        items.append(
            KpiStatus(
                key,
                label,
                _format_number(value, digits),
                unit,
                value,
                level if value is not None else "unassessed",
            )
        )
    energy = _compressor_energy_kwh(result.time_series)
    items.append(
        KpiStatus(
            "energy",
            "压缩机能耗估计",
            _format_number(energy, 3),
            "kWh",
            energy,
            level if energy is not None else "unassessed",
        )
    )
    return tuple(items)


def _assessment_conclusion(assessment: RunAssessment | None, completed: bool) -> tuple[str, EvidenceLevel]:
    if assessment is None:
        return ("结果证据不足", "incomplete")
    levels = {
        assessment.trajectory_level,
        assessment.goal_level,
        assessment.protection_level,
        assessment.numerical_quality_level,
        assessment.physical_plausibility_level,
    }
    if "risk" in levels:
        return ("存在风险项", "risk")
    if not completed or "incomplete" in levels:
        return ("仅部分轨迹", "incomplete")
    if "attention" in levels:
        return ("需要关注", "attention")
    return ("仿真内判定通过", "within")


def build_overview_snapshot(
    config: SimulationConfig,
    batch: ScenarioBatchResult | None = None,
    *,
    selected_label: str | None = None,
    selected_scenario_id: ScenarioId | None = None,
    display_units: DisplayUnits | None = None,
) -> OverviewSnapshot:
    """Build a dashboard snapshot without mutating config, batch, or results.

    ``selected_scenario_id`` is only a pre-run navigation hint.  If a saved
    batch exists, its actual scenario always wins.  ``selected_label`` chooses
    a run within that batch; otherwise the first saved run is used.
    """

    units, legacy_units = _resolved_display_units(display_units)
    scenario_id = _scenario_from_batch_or_selection(batch, selected_scenario_id)
    fields = _overview_fields(config, scenario_id)
    if batch is None or not batch.runs:
        return OverviewSnapshot(
            fields=fields,
            key_statuses=_unassessed_key_statuses(
                units,
                legacy_units=legacy_units,
                tank_in_loop=config.tank.in_loop,
            ),
            protections=_protection_statuses(config, None, completed=False),
            kpis=_kpis(
                None,
                completed=False,
                config=config,
                scenario_id=scenario_id,
                units=units,
                legacy_units=legacy_units,
            ),
            run_status=OverviewRunStatus(
                state="not_run",
                label="未运行",
                level="unassessed",
                conclusion=_NOT_EVALUATED,
                solver=_MISSING,
                latest_time_s=None,
                requested_duration_s=config.solver.duration_s,
                result_label=None,
            ),
            assessment=None,
            scenario_id=scenario_id,
            scenario_name=(
                scenario_display_name(scenario_id) if scenario_id is not None else "未选择"
            ),
            result_label=None,
            has_result=False,
            empty_message="尚无仿真结果；运行场景后才会显示状态、保护判定和 KPI。",
        )

    if selected_label is not None and selected_label not in batch.runs:
        raise ValueError(f"selected result label is not present in batch: {selected_label}")
    result_label = selected_label or next(iter(batch.runs))
    result = batch.runs[result_label]
    spec = batch.specs.get(result_label)
    effective_config = build_effective_config(config, spec) if spec is not None else config
    completed = not result_is_incomplete(result)
    event_time_s = (
        resolved_result_event_time_s(result, spec)
        if spec is not None
        else _finite_float(result.summary.get("resolved_event_time_s"))
    )
    assessment: RunAssessment | None
    try:
        assessment = assess_result(
            result,
            effective_config,
            batch.scenario_id,
            event_time_s=event_time_s,
        )
    except (IndexError, KeyError, TypeError, ValueError):
        # A dashboard must fail closed when a legacy/partial frame lacks fields.
        # It must not replace missing evidence with a passing assessment.
        assessment = None

    frame = result.time_series
    latest_time_s = _latest(frame, "time_s")
    conclusion, conclusion_level = _assessment_conclusion(assessment, completed)
    if completed:
        state: RunState = "complete"
        run_label = "已完成"
    elif frame.empty:
        state = "failed"
        run_label = "运行失败"
    else:
        state = "partial"
        run_label = "部分轨迹"
    return OverviewSnapshot(
        fields=fields,
        key_statuses=_key_statuses(
            frame,
            completed=completed,
            units=units,
            legacy_units=legacy_units,
            tank_in_loop=effective_config.tank.in_loop,
        ),
        protections=_protection_statuses(effective_config, result, completed=completed),
        kpis=_kpis(
            result,
            completed=completed,
            config=effective_config,
            scenario_id=batch.scenario_id,
            units=units,
            legacy_units=legacy_units,
        ),
        run_status=OverviewRunStatus(
            state=state,
            label=run_label,
            level=conclusion_level,
            conclusion=conclusion,
            solver=result.diagnostics.method or _MISSING,
            latest_time_s=latest_time_s,
            requested_duration_s=effective_config.solver.duration_s,
            result_label=result_label,
        ),
        assessment=assessment,
        scenario_id=batch.scenario_id,
        scenario_name=scenario_display_name(batch.scenario_id),
        result_label=result_label,
        has_result=True,
        empty_message=None,
    )


__all__ = [
    "EvidenceLevel",
    "KeyStatus",
    "KpiStatus",
    "OverviewField",
    "OverviewRunStatus",
    "OverviewSnapshot",
    "ProtectionStatus",
    "RunState",
    "build_overview_snapshot",
]
