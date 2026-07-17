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


@dataclass(frozen=True)
class PresetInfo:
    id: PresetId
    label: str
    filename: str
    calibration_kind: Literal["synthetic_constrained"]
    revision: int
    description: str


_PRESETS: tuple[PresetInfo, ...] = (
    PresetInfo(
        id=PresetId.DEFAULT_R134A_MEG40,
        label="R134a / MEG40 默认合成基准",
        filename="default_r134a_meg40.json",
        calibration_kind="synthetic_constrained",
        revision=1,
        description="原始 4 kW、20 L、10 L/min 合成示例基准。",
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
    _ComparisonField("EEV 流量系数", "valves.eev_flow_coefficient"),
    _ComparisonField("热气旁通流量系数", "valves.hot_gas_flow_coefficient"),
    _ComparisonField("EEV 泄漏比例", "valves.leakage_fraction", "%", 100.0),
    _ComparisonField("阀执行器时间常数", "valves.actuator_time_constant_s", "s"),
    _ComparisonField("阀最大变化率", "valves.maximum_rate_per_s", "s⁻¹"),
    _ComparisonField("额定热负载", "load.rated_power_w", "kW", 0.001),
    _ComparisonField("缓冲水箱", "tank.volume_m3", "L", 1000.0),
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
