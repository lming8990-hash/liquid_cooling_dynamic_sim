"""Packaged, versioned whole-system configuration presets."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from importlib.resources import files
from typing import Literal

from .config import SimulationConfig


class PresetId(StrEnum):
    """Stable identifiers for complete plant-model parameter snapshots."""

    DEFAULT_R134A_MEG40 = "default_r134a_meg40"
    R410A_MEG40_SYNTHETIC_V1 = "r410a_meg40_synthetic_v1"
    R32_MEG40_PROPERTY_ONLY_V1 = "r32_meg40_property_only_v1"
    R290_MEG40_PROPERTY_ONLY_V1 = "r290_meg40_property_only_v1"
    R454C_MEG40_FIXED_COMPOSITION_PROPERTY_ONLY_V1 = (
        "r454c_meg40_fixed_composition_property_only_v1"
    )
    R744_MEG40_SUBCRITICAL_PROPERTY_ONLY_V1 = (
        "r744_meg40_subcritical_property_only_v1"
    )


@dataclass(frozen=True)
class PresetInfo:
    id: PresetId
    label: str
    filename: str
    calibration_kind: Literal["synthetic_constrained", "property_only"]
    revision: int
    description: str
    safety_class: str
    hazard_level: Literal["info", "warning", "danger"]
    hazard_notice: str
    model_limitations: str = ""


_PRESETS: tuple[PresetInfo, ...] = (
    PresetInfo(
        id=PresetId.DEFAULT_R134A_MEG40,
        label="R134a / MEG40 默认合成基准",
        filename="default_r134a_meg40.json",
        calibration_kind="synthetic_constrained",
        revision=1,
        description="原始 4 kW、20 L、10 L/min 合成示例基准。",
        safety_class="A1",
        hazard_level="info",
        hazard_notice="",
    ),
    PresetInfo(
        id=PresetId.R410A_MEG40_SYNTHETIC_V1,
        label="R410A / MEG40 独立受约束合成标定 V1",
        filename="r410a_meg40_synthetic_v1.json",
        calibration_kind="synthetic_constrained",
        revision=1,
        description=(
            "独立锁定 R410A 充注量、压力保护、EEV、压缩机与换热参数；"
            "未经实测，不代表厂家机组性能。"
        ),
        safety_class="A1",
        hazard_level="info",
        hazard_notice="",
    ),
    PresetInfo(
        id=PresetId.R32_MEG40_PROPERTY_ONLY_V1,
        label="R32 / MEG40 物性兼容候选 V1",
        filename="r32_meg40_property_only_v1.json",
        calibration_kind="property_only",
        revision=1,
        description=(
            "独立锁定 R32 的候选充注量、压力、EEV、压缩机与换热参数；"
            "仅完成数值/趋势兼容验证，未经机组实测标定。"
        ),
        safety_class="A2L",
        hazard_level="warning",
        hazard_notice=(
            "R32 为 A2L 可燃冷媒。本模型不计算泄漏、可燃浓度、点火、"
            "通风、探测或法规充注限值，不能据此判定真实设备安全。"
        ),
        model_limitations="未包含厂家压缩机包络及排气温度保护标定。",
    ),
    PresetInfo(
        id=PresetId.R290_MEG40_PROPERTY_ONLY_V1,
        label="R290（丙烷）/ MEG40 物性兼容候选 V1",
        filename="r290_meg40_property_only_v1.json",
        calibration_kind="property_only",
        revision=1,
        description=(
            "独立锁定 R290 的候选充注量、压力、EEV、压缩机与换热参数；"
            "仅用于动态趋势研究，未经机组实测标定。"
        ),
        safety_class="A3",
        hazard_level="danger",
        hazard_notice=(
            "R290 为 A3 高度可燃冷媒，仅允许作仿真分析。本模型不覆盖泄漏、"
            "点火、通风、防爆设计或场所相关充注限值。"
        ),
        model_limitations=(
            "180 s 启动末段过热度约 22.9 K，虽通过低过热/排热方向门禁，"
            "仍提示候选硬件参数未标定；不得据此给出真实充注量或合规结论。"
        ),
    ),
    PresetInfo(
        id=PresetId.R454C_MEG40_FIXED_COMPOSITION_PROPERTY_ONLY_V1,
        label="R454C / MEG40 固定组分物性兼容候选 V1",
        filename="r454c_meg40_fixed_composition_property_only_v1.json",
        calibration_kind="property_only",
        revision=1,
        description=(
            "R32/R1234yf=21.5/78.5 质量比的固定组分候选；泡点、露点和"
            "温度滑移分别处理，未经机组实测标定。"
        ),
        safety_class="A2L",
        hazard_level="warning",
        hazard_notice=(
            "R454C 为 A2L 可燃非共沸混合冷媒。本模型不计算泄漏、点火、"
            "通风或法规充注限值。"
        ),
        model_limitations=(
            "采用固定组分 CoolProp HEOS，不模拟泄漏或相变造成的组分分馏；"
            "180 s 负载阶跃通过数值/持续物理门禁，但未建立 4 kW 新稳态，"
            "启动烟测出现可恢复性尚未证明的端差/低过热瞬态且计算较慢，其他场景未标定。"
        ),
    ),
    PresetInfo(
        id=PresetId.R744_MEG40_SUBCRITICAL_PROPERTY_ONLY_V1,
        label="R744（二氧化碳）/ MEG40 亚临界物性兼容候选 V1",
        filename="r744_meg40_subcritical_property_only_v1.json",
        calibration_kind="property_only",
        revision=1,
        description=(
            "R744/CO₂ 亚临界候选参数；高压侧保持在临界点以下，"
            "仅用于检验当前两相移动边界模型内的动态趋势。"
        ),
        safety_class="A1",
        hazard_level="warning",
        hazard_notice=(
            "R744（二氧化碳）虽为 A1，但系统压力高且泄漏可造成缺氧风险。"
            "本模型不覆盖承压设计、泄漏扩散、通风探测、泄压或法规要求。"
        ),
        model_limitations=(
            "当前冷凝器仍是过热/两相/过冷移动边界，只支持亚临界冷凝；"
            "不支持跨临界气体冷却器、最优高压控制或临界区换热关联式。"
        ),
    ),
)


def available_presets() -> tuple[PresetInfo, ...]:
    """Return immutable metadata for all built-in presets."""

    return _PRESETS


def preset_info(preset_id: PresetId | str) -> PresetInfo:
    """Resolve a preset identifier or raise a user-facing value error."""

    try:
        resolved = PresetId(preset_id)
    except ValueError as exc:
        known = ", ".join(item.id.value for item in _PRESETS)
        raise ValueError(f"unknown preset {preset_id!r}; expected one of: {known}") from exc
    return next(item for item in _PRESETS if item.id == resolved)


def load_preset(preset_id: PresetId | str) -> SimulationConfig:
    """Load and validate a fresh configuration from packaged JSON data."""

    info = preset_info(preset_id)
    resource = files("liquid_cooling_sim").joinpath("preset_data", info.filename)
    try:
        data = resource.read_text(encoding="utf-8")
    except (FileNotFoundError, OSError) as exc:
        raise ValueError(f"preset data is unavailable for {info.id.value}") from exc
    return SimulationConfig.model_validate_json(data)


def match_preset(config: SimulationConfig) -> PresetInfo | None:
    """Return an exact whole-configuration match, never a fuzzy calibration claim."""

    for info in _PRESETS:
        if config == load_preset(info.id):
            return info
    return None


@dataclass(frozen=True)
class _ComparisonField:
    label: str
    path: str
    unit: str = ""
    scale: float = 1.0


_PRESET_COMPARISON_FIELDS: tuple[_ComparisonField, ...] = (
    _ComparisonField("制冷循环架构", "cycle.mode"),
    _ComparisonField("冷媒", "refrigerant.name"),
    _ComparisonField("冷媒充注量", "refrigerant.charge_kg", "kg"),
    _ComparisonField("低压侧管路容积", "refrigerant.low_line_volume_m3", "L", 1000.0),
    _ComparisonField("高压侧管路容积", "refrigerant.high_line_volume_m3", "L", 1000.0),
    _ComparisonField("低压保护阈值", "refrigerant.low_pressure_trip_pa", "bar(a)", 1.0e-5),
    _ComparisonField("高压保护阈值", "refrigerant.high_pressure_trip_pa", "bar(a)", 1.0e-5),
    _ComparisonField("停机均压导通系数", "refrigerant.equalization_conductance_kg_s_pa", "kg/(s·Pa)"),
    _ComparisonField("运行初值低压锚点", "refrigerant.running_initial_low_pressure_pa", "bar(a)", 1.0e-5),
    _ComparisonField("运行初值高压锚点", "refrigerant.running_initial_high_pressure_pa", "bar(a)", 1.0e-5),
    _ComparisonField("蒸发器过热度模型上限", "refrigerant.maximum_evaporator_superheat_k", "K"),
    _ComparisonField("冷凝器过冷度模型上限", "refrigerant.maximum_condenser_subcool_k", "K"),
    _ComparisonField(
        "冷凝器出口最低环境温差",
        "refrigerant.minimum_condenser_outlet_approach_k",
        "℃",
    ),
    _ComparisonField("冷媒物性温度裕量", "refrigerant.property_temperature_margin_k", "K"),
    _ComparisonField("蒸发器冷媒容积", "evaporator.refrigerant_volume_m3", "L", 1000.0),
    _ComparisonField("蒸发器壁热容", "evaporator.wall_capacity_j_k", "kJ/K", 0.001),
    _ComparisonField("蒸发器单相区 UA", "evaporator.ua_single_phase_w_k", "W/K"),
    _ComparisonField("蒸发器两相区 UA", "evaporator.ua_two_phase_w_k", "W/K"),
    _ComparisonField("冷凝器冷媒容积", "condenser.refrigerant_volume_m3", "L", 1000.0),
    _ComparisonField("冷凝器壁热容", "condenser.wall_capacity_j_k", "kJ/K", 0.001),
    _ComparisonField("冷凝器单相区 UA", "condenser.ua_single_phase_w_k", "W/K"),
    _ComparisonField("冷凝器两相区 UA", "condenser.ua_two_phase_w_k", "W/K"),
    _ComparisonField("压缩机排量", "compressor.displacement_m3_rev", "cm³/rev", 1.0e6),
    _ComparisonField("压缩机转速", "compressor.speed_rev_s", "rev/s"),
    _ComparisonField("压缩机容积效率", "compressor.volumetric_efficiency", "%", 100.0),
    _ComparisonField("压缩机等熵效率", "compressor.isentropic_efficiency", "%", 100.0),
    _ComparisonField("压缩机机械效率", "compressor.mechanical_efficiency", "%", 100.0),
    _ComparisonField("压缩机最低转速比例", "compressor.minimum_speed_fraction", "%", 100.0),
    _ComparisonField("EEV 流量系数", "valves.eev_flow_coefficient"),
    _ComparisonField("热气旁通流量系数", "valves.hot_gas_flow_coefficient"),
    _ComparisonField("EEV 泄漏比例", "valves.leakage_fraction", "%", 100.0),
    _ComparisonField("阀执行器时间常数", "valves.actuator_time_constant_s", "s"),
    _ComparisonField("阀最大变化率", "valves.maximum_rate_per_s", "s⁻¹"),
    _ComparisonField("独立 EEV 过热度控制", "controller.eev_superheat.enabled"),
    _ComparisonField("EEV 过热度设定", "controller.eev_superheat.setpoint_k", "℃"),
    _ComparisonField("EEV 过热度 Kp", "controller.eev_superheat.kp_per_k", "℃⁻¹"),
    _ComparisonField(
        "EEV 过热度 Ki",
        "controller.eev_superheat.ki_per_k_s",
        "(℃·s)⁻¹",
    ),
    _ComparisonField("EEV 过热度 Kd", "controller.eev_superheat.kd_s_per_k", "s/℃"),
    _ComparisonField(
        "EEV 过热度微分滤波",
        "controller.eev_superheat.derivative_filter_s",
        "s",
    ),
    _ComparisonField(
        "低过热关阀阈值",
        "controller.eev_superheat.low_superheat_close_k",
        "℃",
    ),
    _ComparisonField(
        "低过热恢复阈值",
        "controller.eev_superheat.low_superheat_reopen_k",
        "℃",
    ),
    _ComparisonField(
        "EEV 最小运行开度",
        "controller.eev_superheat.minimum_opening",
        "%",
        100.0,
    ),
    _ComparisonField(
        "EEV 最大运行开度",
        "controller.eev_superheat.maximum_opening",
        "%",
        100.0,
    ),
    _ComparisonField(
        "EEV 启动预置开度",
        "controller.eev_superheat.startup_opening",
        "%",
        100.0,
    ),
    _ComparisonField(
        "EEV 启动预置保持",
        "controller.eev_superheat.startup_hold_s",
        "s",
    ),
    _ComparisonField("额定热负载", "load.rated_power_w", "kW", 0.001),
    _ComparisonField("混合水箱参与循环", "tank.in_loop"),
    _ComparisonField("缓冲水箱容积", "tank.volume_m3", "L", 1000.0),
    _ComparisonField(
        "直通回路等效液体容积",
        "tank.direct_loop_volume_m3",
        "L",
        1000.0,
    ),
    _ComparisonField("标称循环流量", "pump.nominal_flow_m3_s", "L/min", 60000.0),
    _ComparisonField("PID Kp", "controller.kp_per_k", "K⁻¹"),
    _ComparisonField("PID Ki", "controller.ki_per_k_s", "(K·s)⁻¹"),
    _ComparisonField("PID Kd", "controller.kd_s_per_k", "s/K"),
)


def _path_value(config: SimulationConfig, path: str) -> object:
    value: object = config
    for component in path.split("."):
        value = getattr(value, component)
    return value


def _format_value(value: object) -> str:
    if isinstance(value, bool):
        return "启用" if value else "禁用"
    if isinstance(value, float):
        return f"{value:.8g}"
    return str(value)


def preset_change_rows(
    before: SimulationConfig,
    after: SimulationConfig,
) -> list[dict[str, str]]:
    """Describe calibration-relevant changes made by a full preset load."""

    rows: list[dict[str, str]] = []
    for field in _PRESET_COMPARISON_FIELDS:
        old_raw = _path_value(before, field.path)
        new_raw = _path_value(after, field.path)
        if old_raw == new_raw:
            continue
        if isinstance(old_raw, (int, float)) and not isinstance(old_raw, bool):
            old_value = float(old_raw) * field.scale
            new_value = float(new_raw) * field.scale
            change = f"{new_value - old_value:+.8g}"
        else:
            old_value = old_raw
            new_value = new_raw
            change = "已更改"
        rows.append(
            {
                "参数": field.label,
                "应用前": _format_value(old_value),
                "应用后": _format_value(new_value),
                "变化": change,
                "单位": field.unit or "—",
            }
        )
    return rows
