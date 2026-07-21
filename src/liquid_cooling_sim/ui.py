"""Presentation helpers kept independent from Streamlit for testability."""

from __future__ import annotations

from collections.abc import Mapping
from math import isclose
from typing import Any

from .components import GRAVITY_M_S2
from .config import ScenarioId, SimulationConfig


SCENARIO_NAMES: dict[ScenarioId, str] = {
    ScenarioId.STARTUP_COOLDOWN: "启动降温",
    ScenarioId.LOAD_STEP: "负载突变",
    ScenarioId.TANK_SWEEP: "有效液体容积扫描",
    ScenarioId.COMPRESSOR_LOCKOUT: "压缩机最小开停时间",
    ScenarioId.PID_COMPARE: "PID 参数对比",
    ScenarioId.LOW_FLOW_FREEZE: "低流量冻结",
}

PRECISION_PROFILES: dict[str, tuple[float, float, float]] = {
    "快速": (3.0e-5, 3.0e-7, 5.0),
    "标准": (1.0e-5, 1.0e-7, 2.0),
    "高精度": (3.0e-7, 3.0e-9, 1.0),
}
CUSTOM_PRECISION_OPTION = "自定义（保留当前值）"
COOLANT_METADATA_KEYS = (
    "coolant_freeze_point_c",
    "coolant_reference_pressure_bar",
    "coolant_fallback_density_kg_m3",
    "coolant_fallback_cp_j_kg_k",
)

_FLOW_LIMIT_REL_TOL = 1.0e-12
_FLOW_LIMIT_ABS_TOL_M3_S = 1.0e-15


def scenario_display_name(scenario_id: ScenarioId) -> str:
    return SCENARIO_NAMES[scenario_id]


def precision_option_for(config: SimulationConfig) -> str:
    """Return the named precision profile, or the keep-current custom option."""

    current = (
        config.solver.rtol,
        config.solver.atol,
        config.solver.max_step_s,
    )
    for name, values in PRECISION_PROFILES.items():
        if current == values:
            return name
    return CUSTOM_PRECISION_OPTION


def _engineering_config_fields(
    config: SimulationConfig,
) -> tuple[tuple[str, object, str], ...]:
    """Return user-facing configuration values in the parameter-form units."""

    return (
        ("名义热负载输入", config.load.rated_power_w / 1000.0, "kW"),
        (
            "液体回路拓扑",
            "混合水箱参与循环" if config.tank.in_loop else "水箱旁通直通循环",
            "",
        ),
        ("混合水箱容积", config.tank.volume_m3 * 1000.0, "L"),
        (
            "直通回路等效液体容积",
            config.tank.direct_loop_volume_m3 * 1000.0,
            "L",
        ),
        ("标称循环流量", config.pump.nominal_flow_m3_s * 60_000.0, "L/min"),
        ("泵系统阻力系数（自动重算）", config.pump.system_resistance_pa_s2_m6, "Pa·s²·m⁻⁶"),
        ("温度设定值", config.tank.setpoint_k - 273.15, "°C"),
        ("启动初温", config.tank.initial_temperature_k - 273.15, "°C"),
        ("环境温度", config.ambient_temperature_k - 273.15, "°C"),
        ("冷媒", config.refrigerant.name, ""),
        ("冷却液", config.coolant.name, ""),
        ("仿真时长", config.solver.duration_s, "s"),
        ("冷却液冻结点", config.coolant.freeze_point_k - 273.15, "°C"),
        ("冷却液参考压力", config.coolant.reference_pressure_pa / 100_000.0, "bar(a)"),
        ("冷却液后备密度", config.coolant.fallback_density_kg_m3, "kg·m⁻³"),
        ("冷却液后备比热", config.coolant.fallback_cp_j_kg_k, "J·kg⁻¹·K⁻¹"),
        ("冷媒充注量", config.refrigerant.charge_kg, "kg"),
        ("低压侧管路容积", config.refrigerant.low_line_volume_m3 * 1000.0, "L"),
        ("高压侧管路容积", config.refrigerant.high_line_volume_m3 * 1000.0, "L"),
        ("低压保护阈值", config.refrigerant.low_pressure_trip_pa / 100_000.0, "bar(a)"),
        ("高压保护阈值", config.refrigerant.high_pressure_trip_pa / 100_000.0, "bar(a)"),
        ("运行低压锚点", config.refrigerant.running_initial_low_pressure_pa / 100_000.0, "bar(a)"),
        ("运行高压锚点", config.refrigerant.running_initial_high_pressure_pa / 100_000.0, "bar(a)"),
        ("冷凝器最大过冷度", config.refrigerant.maximum_condenser_subcool_k, "℃"),
        (
            "冷凝器出口最低环境温差",
            config.refrigerant.minimum_condenser_outlet_approach_k,
            "℃",
        ),
        ("EEV 等效流量系数", config.valves.eev_flow_coefficient * 1.0e6, "10⁻⁶ m²"),
        ("EEV 泄漏比例", config.valves.leakage_fraction * 100.0, "%"),
        ("阀执行器时间常数", config.valves.actuator_time_constant_s, "s"),
        ("阀最大开度变化率", config.valves.maximum_rate_per_s * 100.0, "%·s⁻¹"),
        ("独立 EEV 过热度控制", config.controller.eev_superheat.enabled, ""),
        ("EEV 过热度设定", config.controller.eev_superheat.setpoint_k, "℃"),
        ("EEV 过热度 Kp", config.controller.eev_superheat.kp_per_k, "℃⁻¹"),
        ("EEV 过热度 Ki", config.controller.eev_superheat.ki_per_k_s, "(℃·s)⁻¹"),
        (
            "低过热关阀阈值",
            config.controller.eev_superheat.low_superheat_close_k,
            "℃",
        ),
        (
            "低过热恢复阈值",
            config.controller.eev_superheat.low_superheat_reopen_k,
            "℃",
        ),
        (
            "EEV 最小运行开度",
            config.controller.eev_superheat.minimum_opening * 100.0,
            "%",
        ),
        (
            "EEV 最大运行开度",
            config.controller.eev_superheat.maximum_opening * 100.0,
            "%",
        ),
        (
            "EEV 启动预置开度",
            config.controller.eev_superheat.startup_opening * 100.0,
            "%",
        ),
        ("EEV 启动预置保持", config.controller.eev_superheat.startup_hold_s, "s"),
        ("压缩机排量", config.compressor.displacement_m3_rev * 1.0e6, "cm³/rev"),
        ("压缩机额定转速", config.compressor.speed_rev_s * 60.0, "r/min"),
        ("压缩机容积效率", config.compressor.volumetric_efficiency * 100.0, "%"),
        ("压缩机等熵效率", config.compressor.isentropic_efficiency * 100.0, "%"),
        ("压缩机机械效率", config.compressor.mechanical_efficiency * 100.0, "%"),
        ("压缩机升速时间", config.compressor.speed_ramp_s, "s"),
        ("压缩机最低转速比例", config.compressor.minimum_speed_fraction * 100.0, "%"),
        (
            "压缩机蒸发能力上限倍率",
            config.compressor.maximum_evaporator_capacity_multiplier,
            "×额定负载",
        ),
        ("蒸发器冷媒容积", config.evaporator.refrigerant_volume_m3 * 1000.0, "L"),
        ("蒸发器壁热容", config.evaporator.wall_capacity_j_k / 1000.0, "kJ/K"),
        ("蒸发器单相区 UA", config.evaporator.ua_single_phase_w_k, "W/K"),
        ("蒸发器两相区 UA", config.evaporator.ua_two_phase_w_k, "W/K"),
        ("蒸发器流量指数", config.evaporator.flow_exponent, ""),
        ("冷凝器冷媒容积", config.condenser.refrigerant_volume_m3 * 1000.0, "L"),
        ("冷凝器壁热容", config.condenser.wall_capacity_j_k / 1000.0, "kJ/K"),
        ("冷凝器单相区 UA", config.condenser.ua_single_phase_w_k, "W/K"),
        ("冷凝器两相区 UA", config.condenser.ua_two_phase_w_k, "W/K"),
        ("冷凝器流量指数", config.condenser.flow_exponent, ""),
        ("冷凝器外部流量比", config.condenser.external_flow_ratio, ""),
        ("PID Kp", config.controller.kp_per_k, "K⁻¹"),
        ("PID Ki", config.controller.ki_per_k_s, "(K·s)⁻¹"),
        ("PID Kd", config.controller.kd_s_per_k, "s/K"),
        ("最小运行时间", config.controller.min_on_s, "s"),
        ("最小停机时间", config.controller.min_off_s, "s"),
        ("最终保护否决", config.protection.enabled, ""),
        ("低流量警告比", config.protection.flow_warning_ratio, ""),
        ("低流量跳机比", config.protection.flow_trip_ratio, ""),
        ("防冻跳机裕量", config.protection.freeze_trip_margin_k, "K"),
        ("积分精度档", precision_option_for(config), ""),
        ("相对容差 rtol", config.solver.rtol, ""),
        ("绝对容差 atol", config.solver.atol, ""),
        ("最大积分步长", config.solver.max_step_s, "s"),
        ("保存记录筛选间隔", config.solver.output_period_s, "s"),
    )


def _format_engineering_value(value: object) -> str:
    if isinstance(value, bool):
        return "启用" if value else "禁用"
    if isinstance(value, float):
        return f"{value:.8g}"
    return str(value)


def engineering_config_change_rows(
    before: SimulationConfig,
    after: SimulationConfig,
) -> list[dict[str, str]]:
    """Describe changed form parameters without exposing raw SI-only fields."""

    previous = {name: (value, unit) for name, value, unit in _engineering_config_fields(before)}
    current = {name: (value, unit) for name, value, unit in _engineering_config_fields(after)}
    rows: list[dict[str, str]] = []
    for name, (old_value, unit) in previous.items():
        new_value, new_unit = current[name]
        if unit != new_unit:
            raise ValueError(f"engineering comparison unit changed unexpectedly: {name}")
        if isinstance(old_value, (int, float)) and not isinstance(old_value, bool):
            changed = not isclose(
                float(old_value),
                float(new_value),
                rel_tol=1.0e-12,
                abs_tol=1.0e-12,
            )
            delta = float(new_value) - float(old_value)
            change_text = f"{delta:+.8g}"
        else:
            changed = old_value != new_value
            change_text = "已更改"
        if changed:
            rows.append(
                {
                    "参数": name,
                    "应用前": _format_engineering_value(old_value),
                    "应用后": _format_engineering_value(new_value),
                    "变化": change_text,
                    "单位": unit or "—",
                }
            )
    return rows


def apply_engineering_inputs(
    source: SimulationConfig,
    values: Mapping[str, Any],
) -> SimulationConfig:
    """Copy a config and apply web-form values expressed in engineering units."""

    payload = source.model_dump(mode="python")
    if "load_kw" in values:
        payload["load"]["rated_power_w"] = float(values["load_kw"]) * 1000.0
    if "tank_l" in values:
        payload["tank"]["volume_m3"] = float(values["tank_l"]) / 1000.0
    if "tank_in_loop" in values:
        payload["tank"]["in_loop"] = bool(values["tank_in_loop"])
    if "direct_loop_volume_l" in values:
        payload["tank"]["direct_loop_volume_m3"] = (
            float(values["direct_loop_volume_l"]) / 1000.0
        )
    if "setpoint_c" in values:
        payload["tank"]["setpoint_k"] = float(values["setpoint_c"]) + 273.15
    if "initial_c" in values:
        payload["tank"]["initial_temperature_k"] = float(values["initial_c"]) + 273.15
    if "ambient_c" in values:
        payload["ambient_temperature_k"] = float(values["ambient_c"]) + 273.15
    if "duration_s" in values:
        payload["solver"]["duration_s"] = float(values["duration_s"])
    if "output_period_s" in values:
        payload["solver"]["output_period_s"] = float(values["output_period_s"])
    if "min_on_s" in values:
        payload["controller"]["min_on_s"] = float(values["min_on_s"])
    if "min_off_s" in values:
        payload["controller"]["min_off_s"] = float(values["min_off_s"])
    if "kp" in values:
        payload["controller"]["kp_per_k"] = float(values["kp"])
    if "ki" in values:
        payload["controller"]["ki_per_k_s"] = float(values["ki"])
    if "kd" in values:
        payload["controller"]["kd_s_per_k"] = float(values["kd"])
    if "protection_enabled" in values:
        payload["protection"]["enabled"] = bool(values["protection_enabled"])
    if "flow_warning_ratio" in values:
        payload["protection"]["flow_warning_ratio"] = float(
            values["flow_warning_ratio"]
        )
    if "flow_trip_ratio" in values:
        payload["protection"]["flow_trip_ratio"] = float(values["flow_trip_ratio"])
    if "freeze_trip_margin_k" in values:
        payload["protection"]["freeze_trip_margin_k"] = float(
            values["freeze_trip_margin_k"]
        )
    if "rtol" in values:
        payload["solver"]["rtol"] = float(values["rtol"])
    if "atol" in values:
        payload["solver"]["atol"] = float(values["atol"])
    if "max_step_s" in values:
        payload["solver"]["max_step_s"] = float(values["max_step_s"])
    if "refrigerant" in values:
        refrigerant_name = str(values["refrigerant"]).strip()
        if refrigerant_name.upper() == "R77":
            raise ValueError(
                "R77 不是本模型/CoolProp 可识别的制冷剂编号；"
                "若你指的是二氧化碳，请明确输入或加载 R744（CO2）预设。"
            )
        payload["refrigerant"]["name"] = refrigerant_name
    if "eev_superheat_enabled" in values:
        payload["controller"]["eev_superheat"]["enabled"] = bool(
            values["eev_superheat_enabled"]
        )

    scaled_updates = (
        ("refrigerant_charge_kg", "refrigerant", "charge_kg", 1.0),
        ("low_line_volume_l", "refrigerant", "low_line_volume_m3", 1.0e-3),
        ("high_line_volume_l", "refrigerant", "high_line_volume_m3", 1.0e-3),
        ("low_pressure_trip_bar", "refrigerant", "low_pressure_trip_pa", 100_000.0),
        ("high_pressure_trip_bar", "refrigerant", "high_pressure_trip_pa", 100_000.0),
        (
            "running_low_pressure_bar",
            "refrigerant",
            "running_initial_low_pressure_pa",
            100_000.0,
        ),
        (
            "running_high_pressure_bar",
            "refrigerant",
            "running_initial_high_pressure_pa",
            100_000.0,
        ),
        (
            "maximum_condenser_subcool_k",
            "refrigerant",
            "maximum_condenser_subcool_k",
            1.0,
        ),
        (
            "minimum_condenser_outlet_approach_k",
            "refrigerant",
            "minimum_condenser_outlet_approach_k",
            1.0,
        ),
        ("eev_flow_coefficient_micro_m2", "valves", "eev_flow_coefficient", 1.0e-6),
        ("eev_leakage_percent", "valves", "leakage_fraction", 0.01),
        ("valve_time_constant_s", "valves", "actuator_time_constant_s", 1.0),
        ("valve_max_rate_percent_s", "valves", "maximum_rate_per_s", 0.01),
        (
            "compressor_displacement_cm3_rev",
            "compressor",
            "displacement_m3_rev",
            1.0e-6,
        ),
        ("compressor_speed_rpm", "compressor", "speed_rev_s", 1.0 / 60.0),
        (
            "compressor_volumetric_efficiency_percent",
            "compressor",
            "volumetric_efficiency",
            0.01,
        ),
        (
            "compressor_isentropic_efficiency_percent",
            "compressor",
            "isentropic_efficiency",
            0.01,
        ),
        (
            "compressor_mechanical_efficiency_percent",
            "compressor",
            "mechanical_efficiency",
            0.01,
        ),
        ("compressor_speed_ramp_s", "compressor", "speed_ramp_s", 1.0),
        (
            "compressor_minimum_speed_percent",
            "compressor",
            "minimum_speed_fraction",
            0.01,
        ),
        (
            "compressor_capacity_multiplier",
            "compressor",
            "maximum_evaporator_capacity_multiplier",
            1.0,
        ),
        (
            "evaporator_refrigerant_volume_l",
            "evaporator",
            "refrigerant_volume_m3",
            1.0e-3,
        ),
        ("evaporator_wall_capacity_kj_k", "evaporator", "wall_capacity_j_k", 1000.0),
        ("evaporator_ua_single_phase_w_k", "evaporator", "ua_single_phase_w_k", 1.0),
        ("evaporator_ua_two_phase_w_k", "evaporator", "ua_two_phase_w_k", 1.0),
        ("evaporator_flow_exponent", "evaporator", "flow_exponent", 1.0),
        (
            "condenser_refrigerant_volume_l",
            "condenser",
            "refrigerant_volume_m3",
            1.0e-3,
        ),
        ("condenser_wall_capacity_kj_k", "condenser", "wall_capacity_j_k", 1000.0),
        ("condenser_ua_single_phase_w_k", "condenser", "ua_single_phase_w_k", 1.0),
        ("condenser_ua_two_phase_w_k", "condenser", "ua_two_phase_w_k", 1.0),
        ("condenser_flow_exponent", "condenser", "flow_exponent", 1.0),
        ("condenser_external_flow_ratio", "condenser", "external_flow_ratio", 1.0),
    )
    for input_key, section, field, scale in scaled_updates:
        if input_key in values:
            payload[section][field] = float(values[input_key]) * scale

    eev_superheat_updates = (
        ("eev_superheat_setpoint_k", "setpoint_k", 1.0),
        ("eev_superheat_kp", "kp_per_k", 1.0),
        ("eev_superheat_ki", "ki_per_k_s", 1.0),
        ("eev_low_superheat_close_k", "low_superheat_close_k", 1.0),
        ("eev_low_superheat_reopen_k", "low_superheat_reopen_k", 1.0),
        ("eev_minimum_opening_percent", "minimum_opening", 0.01),
        ("eev_maximum_opening_percent", "maximum_opening", 0.01),
        ("eev_startup_opening_percent", "startup_opening", 0.01),
        ("eev_startup_hold_s", "startup_hold_s", 1.0),
    )
    for input_key, field, scale in eev_superheat_updates:
        if input_key in values:
            payload["controller"]["eev_superheat"][field] = (
                float(values[input_key]) * scale
            )

    requested_coolant_name = str(values.get("coolant", source.coolant.name))
    coolant_name_changed = requested_coolant_name != source.coolant.name
    if coolant_name_changed:
        if not bool(values.get("coolant_metadata_confirmed", False)):
            raise ValueError(
                "更改 CoolProp 冷却液名称时，必须明确确认冻结点、参考压力及后备物性元数据"
            )
        missing_metadata = [key for key in COOLANT_METADATA_KEYS if key not in values]
        if missing_metadata:
            raise ValueError(
                "更改 CoolProp 冷却液名称时缺少工程元数据："
                + ", ".join(missing_metadata)
            )
    if "coolant" in values:
        payload["coolant"]["name"] = requested_coolant_name
    if "coolant_freeze_point_c" in values:
        payload["coolant"]["freeze_point_k"] = (
            float(values["coolant_freeze_point_c"]) + 273.15
        )
    if "coolant_reference_pressure_bar" in values:
        payload["coolant"]["reference_pressure_pa"] = (
            float(values["coolant_reference_pressure_bar"]) * 100_000.0
        )
    if "coolant_fallback_density_kg_m3" in values:
        payload["coolant"]["fallback_density_kg_m3"] = float(
            values["coolant_fallback_density_kg_m3"]
        )
    if "coolant_fallback_cp_j_kg_k" in values:
        payload["coolant"]["fallback_cp_j_kg_k"] = float(
            values["coolant_fallback_cp_j_kg_k"]
        )

    if "flow_l_min" in values:
        requested_flow_m3_s = float(values["flow_l_min"]) / 60_000.0
        if not isclose(
            requested_flow_m3_s,
            source.pump.nominal_flow_m3_s,
            rel_tol=1.0e-12,
            abs_tol=1.0e-15,
        ):
            pump = payload["pump"]
            free_flow_m3_s = float(pump["free_flow_m3_s"])
            speed_ratio = float(pump["speed_ratio"])
            flow_limit_m3_s = speed_ratio * free_flow_m3_s
            at_or_near_limit = requested_flow_m3_s >= flow_limit_m3_s or isclose(
                requested_flow_m3_s,
                flow_limit_m3_s,
                rel_tol=_FLOW_LIMIT_REL_TOL,
                abs_tol=_FLOW_LIMIT_ABS_TOL_M3_S,
            )
            if requested_flow_m3_s <= 0.0 or at_or_near_limit:
                raise ValueError(
                    "标称循环流量必须大于 0 且小于当前泵速下的自由流量上限 "
                    f"{flow_limit_m3_s * 60_000.0:g} L/min"
                )
            density_kg_m3 = float(payload["coolant"]["fallback_density_kg_m3"])
            pressure_scale = (
                density_kg_m3
                * GRAVITY_M_S2
                * float(pump["shutoff_head_m"])
            )
            pump["nominal_flow_m3_s"] = requested_flow_m3_s
            pump["system_resistance_pa_s2_m6"] = pressure_scale * (
                speed_ratio**2 / requested_flow_m3_s**2
                - 1.0 / free_flow_m3_s**2
            )

    return SimulationConfig.model_validate(payload)
