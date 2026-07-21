"""Streamlit entry point for the liquid-cooling transient simulator."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from html import escape
from importlib import metadata
import platform
from uuid import uuid4

import pandas as pd
import streamlit as st
from pydantic import ValidationError

from liquid_cooling_sim.charts import (
    CYCLE_POINT_COMPONENT_LABELS,
    CYCLE_POINT_PARAMETER_LABELS,
    actuator_state_cloud_figure,
    cycle_point_detail_figure,
    empirical_zone_cloud_figure,
    flow_actuator_figure,
    has_cycle_point_data,
    has_load_step_response_data,
    load_step_response_figure,
    pressure_figure,
    refrigerant_flow_quality_figure,
    refrigerant_pressure_cloud_figure,
    temperature_figure,
    thermal_state_cloud_figure,
    zone_inventory_figure,
)
from liquid_cooling_sim.config import ScenarioId, SimulationConfig, default_config
from liquid_cooling_sim.dashboard import OverviewSnapshot, build_overview_snapshot
from liquid_cooling_sim.dashboard_charts import (
    overview_key_curve_figure,
    refrigerant_loop_snapshot_figure,
    system_architecture_figure,
)
from liquid_cooling_sim.display_units import (
    DENSITY_UNIT_OPTIONS,
    ENTHALPY_UNIT_OPTIONS,
    FLOW_UNIT_OPTIONS,
    MASS_FLOW_UNIT_OPTIONS,
    PRESSURE_UNIT_OPTIONS,
    TEMPERATURE_UNIT_OPTIONS,
    TIME_UNIT_OPTIONS,
    DisplayUnits,
    display_comparison_table,
)
from liquid_cooling_sim.engine import (
    ScenarioSpec,
    SimulationEngine,
    SimulationResult,
    build_effective_config,
)
from liquid_cooling_sim.export import build_result_archive
from liquid_cooling_sim.reporting import RunAssessment, assess_result, build_technical_report
from liquid_cooling_sim.presets import (
    PresetId,
    available_presets,
    load_preset,
    match_preset,
    preset_change_rows,
    preset_info,
)
from liquid_cooling_sim.scenarios import (
    COMPLETED_RUN_KPI_KEYS,
    ScenarioBatchResult,
    assess_load_step_trial,
    build_scenario_specs,
    calculate_kpis,
    resolved_result_event_time_s,
    result_is_incomplete,
)
from liquid_cooling_sim.ui import (
    CUSTOM_PRECISION_OPTION,
    PRECISION_PROFILES,
    SCENARIO_NAMES,
    apply_engineering_inputs,
    engineering_config_change_rows,
    precision_option_for,
    scenario_display_name,
)
from liquid_cooling_sim.web_theme import COMPATIBILITY_RADIO_KEY, DASHBOARD_CSS


DISCLAIMER = "未经实测标定，仅用于趋势与控制研究；不作为厂家选型、性能承诺或安全认证依据。"
_COOLANT_CONFIRMATION_KEY = "coolant_metadata_confirmed"
_COOLANT_CONFIRMATION_RESET_KEY = "_reset_coolant_metadata_confirmed"
_PARAMETER_APPLY_FEEDBACK_KEY = "_parameter_apply_feedback"
_IMPORT_CONFIG_FEEDBACK_KEY = "_import_config_feedback"
_PRESET_SELECTOR_KEY = "_whole_system_preset_selector"

_DISPLAY_UNIT_DEFAULTS = {
    "display_temperature_unit": "°C",
    "display_pressure_unit": "bar(a)",
    "display_flow_unit": "L/min",
    "display_time_unit": "s",
    "display_enthalpy_unit": "kJ/kg",
    "display_density_unit": "kg/m³",
    "display_mass_flow_unit": "kg/s",
}

_DASHBOARD_ROUTE_KEY = "dashboard_route"
_OVERVIEW_ROUTE = "概览"
_LEGACY_PAGE_OPTIONS = ["基础参数", "六场景动态仿真", "求解诊断", "解读报告"]
_SCENARIO_RESULT_ROUTES = {"六场景动态仿真", "时序曲线", "云图总览", "点位数据"}
_DIAGNOSTIC_ROUTES = {"求解诊断", "事件日志", "诊断信息"}


def _package_version(distribution: str, fallback: str = "unknown") -> str:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return fallback


def _set_dashboard_route(route: str) -> None:
    st.session_state[_DASHBOARD_ROUTE_KEY] = route


def _sync_compatibility_route() -> None:
    st.session_state[_DASHBOARD_ROUTE_KEY] = st.session_state[COMPATIBILITY_RADIO_KEY]


def _selected_scenario_id() -> ScenarioId:
    value = st.session_state.get("selected_scenario_id", ScenarioId.STARTUP_COOLDOWN)
    try:
        return ScenarioId(value)
    except (TypeError, ValueError):
        return ScenarioId.STARTUP_COOLDOWN


st.set_page_config(
    page_title="液冷系统控制导向动态仿真原型",
    page_icon=":material/ac_unit:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(DASHBOARD_CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner=False, max_entries=48)
def _run_case_cached(config_json: str, scenario_json: str) -> SimulationResult:
    config = SimulationConfig.model_validate_json(config_json)
    scenario = ScenarioSpec.model_validate_json(scenario_json)
    return SimulationEngine().run(config, scenario)


def _current_config() -> SimulationConfig:
    if "config_json" not in st.session_state:
        st.session_state.config_json = default_config().model_dump_json()
    return SimulationConfig.model_validate_json(st.session_state.config_json)


def _store_config(config: SimulationConfig) -> None:
    st.session_state.config_json = config.model_dump_json()


def _prepare_persistent_widget(
    *,
    state_key: str,
    widget_key: str,
    default,
) -> None:
    """Restore a widget from a non-widget key that survives conditional pages."""

    if state_key not in st.session_state:
        st.session_state[state_key] = default
    st.session_state[widget_key] = st.session_state[state_key]


def _store_persistent_widget(*, state_key: str, widget_key: str) -> None:
    st.session_state[state_key] = st.session_state[widget_key]


def _config_short_hash(config: SimulationConfig) -> str:
    return sha256(config.model_dump_json().encode("utf-8")).hexdigest()[:10]


def _record_batch_identity(config: SimulationConfig, scenario_id: ScenarioId) -> None:
    st.session_state.last_batch_metadata = {
        "run_id": uuid4().hex[:12],
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "scenario_id": scenario_id.value,
        "config_short_hash": _config_short_hash(config),
    }


def _render_batch_identity(batch: ScenarioBatchResult, config: SimulationConfig) -> None:
    metadata = st.session_state.get("last_batch_metadata", {})
    matched = match_preset(config)
    preset_label = matched.label if matched is not None else "自定义配置"
    run_id = metadata.get("run_id", "未记录（请重新运行）")
    created_at = metadata.get("created_at_utc", "未记录（请重新运行）")
    st.info(
        "结果批次身份｜"
        f"运行场景：{SCENARIO_NAMES[batch.scenario_id]}｜"
        f"预设：{preset_label}｜"
        f"配置短哈希：{_config_short_hash(config)}｜"
        f"运行 ID：{run_id}｜生成时间（UTC）：{created_at}"
    )


def _render_status_surface(container, title: str, status: str, level: str) -> None:
    container.markdown(f"**{title}**")
    if level == "risk":
        container.error(status)
    elif level in {"attention", "incomplete"}:
        container.warning(status)
    elif level == "within":
        container.success(status)
    else:
        container.info(status)


def _render_run_assessment(assessment: RunAssessment) -> None:
    st.subheader("结果判定矩阵")
    columns = st.columns(5)
    _render_status_surface(
        columns[0],
        "数值轨迹完整性",
        assessment.trajectory_status,
        assessment.trajectory_level,
    )
    _render_status_surface(
        columns[1],
        "场景目标达成度",
        assessment.goal_status,
        assessment.goal_level,
    )
    _render_status_surface(
        columns[2],
        "保护观察",
        assessment.protection_status,
        assessment.protection_level,
    )
    _render_status_surface(
        columns[3],
        "数值质量",
        assessment.numerical_quality_status,
        assessment.numerical_quality_level,
    )
    _render_status_surface(
        columns[4],
        "物理一致性",
        assessment.physical_plausibility_status,
        assessment.physical_plausibility_level,
    )


def _session_display_units() -> DisplayUnits:
    return DisplayUnits(
        temperature=st.session_state.get(
            "display_temperature_unit",
            _DISPLAY_UNIT_DEFAULTS["display_temperature_unit"],
        ),
        pressure=st.session_state.get(
            "display_pressure_unit",
            _DISPLAY_UNIT_DEFAULTS["display_pressure_unit"],
        ),
        flow=st.session_state.get(
            "display_flow_unit",
            _DISPLAY_UNIT_DEFAULTS["display_flow_unit"],
        ),
        time=st.session_state.get(
            "display_time_unit",
            _DISPLAY_UNIT_DEFAULTS["display_time_unit"],
        ),
        enthalpy=st.session_state.get(
            "display_enthalpy_unit",
            _DISPLAY_UNIT_DEFAULTS["display_enthalpy_unit"],
        ),
        density=st.session_state.get(
            "display_density_unit",
            _DISPLAY_UNIT_DEFAULTS["display_density_unit"],
        ),
        mass_flow=st.session_state.get(
            "display_mass_flow_unit",
            _DISPLAY_UNIT_DEFAULTS["display_mass_flow_unit"],
        ),
    )


def _result_unit_controls() -> DisplayUnits:
    for state_key, default in _DISPLAY_UNIT_DEFAULTS.items():
        _prepare_persistent_widget(
            state_key=state_key,
            widget_key=f"_{state_key}_widget",
            default=default,
        )
    with st.expander("结果显示单位", expanded=True):
        st.caption("只改变页面显示与解读报告，不修改内部 SI 数据，也不会重新运行求解器。")
        c1, c2, c3, c4 = st.columns(4)
        c1.selectbox(
            "温度显示单位",
            TEMPERATURE_UNIT_OPTIONS,
            key="_display_temperature_unit_widget",
            on_change=_store_persistent_widget,
            kwargs={
                "state_key": "display_temperature_unit",
                "widget_key": "_display_temperature_unit_widget",
            },
        )
        c2.selectbox(
            "压力显示单位",
            PRESSURE_UNIT_OPTIONS,
            key="_display_pressure_unit_widget",
            on_change=_store_persistent_widget,
            kwargs={
                "state_key": "display_pressure_unit",
                "widget_key": "_display_pressure_unit_widget",
            },
        )
        c3.selectbox(
            "流量显示单位",
            FLOW_UNIT_OPTIONS,
            key="_display_flow_unit_widget",
            on_change=_store_persistent_widget,
            kwargs={
                "state_key": "display_flow_unit",
                "widget_key": "_display_flow_unit_widget",
            },
        )
        c4.selectbox(
            "时间显示单位",
            TIME_UNIT_OPTIONS,
            key="_display_time_unit_widget",
            on_change=_store_persistent_widget,
            kwargs={
                "state_key": "display_time_unit",
                "widget_key": "_display_time_unit_widget",
            },
        )
        c5, c6, c7 = st.columns(3)
        c5.selectbox(
            "比焓显示单位",
            ENTHALPY_UNIT_OPTIONS,
            key="_display_enthalpy_unit_widget",
            on_change=_store_persistent_widget,
            kwargs={
                "state_key": "display_enthalpy_unit",
                "widget_key": "_display_enthalpy_unit_widget",
            },
        )
        c6.selectbox(
            "冷媒密度显示单位",
            DENSITY_UNIT_OPTIONS,
            key="_display_density_unit_widget",
            on_change=_store_persistent_widget,
            kwargs={
                "state_key": "display_density_unit",
                "widget_key": "_display_density_unit_widget",
            },
        )
        c7.selectbox(
            "冷媒质量流量显示单位",
            MASS_FLOW_UNIT_OPTIONS,
            key="_display_mass_flow_unit_widget",
            on_change=_store_persistent_widget,
            kwargs={
                "state_key": "display_mass_flow_unit",
                "widget_key": "_display_mass_flow_unit_widget",
            },
        )
        st.caption("温差在 °C/K 制式下显示为 K；选择 °F 时显示为 Δ°F。压力均为绝对压力。")
    return _session_display_units()


def _batch_uses_older_config(config: SimulationConfig) -> bool:
    config_json = st.session_state.get("last_batch_config_json")
    if config_json is None:
        return False
    try:
        batch_config = SimulationConfig.model_validate_json(config_json)
    except (ValidationError, ValueError):
        return True
    return batch_config.model_dump(mode="python") != config.model_dump(mode="python")


def _render_parameter_apply_feedback() -> None:
    feedback = st.session_state.get(_PARAMETER_APPLY_FEEDBACK_KEY)
    if not feedback:
        return
    status = feedback["status"]
    message = feedback["message"]
    if status == "changed":
        st.success(message)
    elif status == "unchanged":
        st.info(message)
    else:
        st.error(message)
    rows = feedback.get("rows", [])
    if rows:
        st.markdown("**本次参数前后对比（仅列出变化项）**")
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    if feedback.get("batch_stale", False):
        st.warning("已有仿真结果仍基于上一次运行配置，不会自动重算；请重新运行相应场景。")


def _whole_system_preset_controls(config: SimulationConfig) -> None:
    """Render atomic whole-system preset selection above manual parameters."""

    infos = available_presets()
    by_id = {item.id.value: item for item in infos}
    matched = match_preset(config)
    if _PRESET_SELECTOR_KEY not in st.session_state:
        st.session_state[_PRESET_SELECTOR_KEY] = (
            matched.id.value if matched is not None else PresetId.DEFAULT_R134A_MEG40.value
        )
    elif st.session_state[_PRESET_SELECTOR_KEY] not in by_id:
        st.session_state[_PRESET_SELECTOR_KEY] = PresetId.DEFAULT_R134A_MEG40.value

    st.subheader("整机参数预设")
    if matched is None:
        st.warning(
            "当前配置为自定义或已修改状态；只有与内置完整 JSON 完全一致时才标记为某个标定预设。"
        )
    else:
        st.success(f"当前完整匹配：{matched.label}")

    selected_id = st.selectbox(
        "选择整机参数预设",
        options=[item.id.value for item in infos],
        format_func=lambda value: by_id[value].label,
        key=_PRESET_SELECTOR_KEY,
    )
    selected = preset_info(selected_id)
    st.caption(selected.description)
    # Streamlit can hot-reload this file while retaining an older imported
    # ``PresetInfo`` class in ``sys.modules``.  Treat newly added metadata as
    # optional so a metadata schema update never takes down the whole page;
    # a process restart will then expose the complete new preset registry.
    hazard_notice = getattr(selected, "hazard_notice", "")
    safety_class = getattr(selected, "safety_class", "未声明")
    hazard_level = getattr(selected, "hazard_level", "warning")
    model_limitations = getattr(selected, "model_limitations", "")
    calibration_kind = getattr(selected, "calibration_kind", "synthetic_constrained")
    if hazard_notice:
        safety_message = (
            f"安全分类 {safety_class}：{hazard_notice}"
        )
        if hazard_level == "danger":
            st.error(safety_message)
        else:
            st.warning(safety_message)
    if model_limitations:
        st.info(f"模型边界：{model_limitations}")
    if calibration_kind == "property_only":
        st.warning(
            "该项为物性兼容候选，不是厂家性能标定；必须用目标机组实测数据"
            "重新校准充注量、压缩机、EEV、换热器和保护阈值。"
        )
    st.caption(
        "加载完整预设会原子覆盖充注量、压力保护、EEV、压缩机、换热器 UA、"
        "控制参数及求解配置，不只是更改冷媒名称。"
    )

    if st.button("加载完整预设"):
        candidate = load_preset(selected.id)
        calibration_rows = preset_change_rows(config, candidate)
        visible_rows = engineering_config_change_rows(config, candidate)
        existing_labels = {row["参数"] for row in calibration_rows}
        rows = calibration_rows + [
            row for row in visible_rows if row["参数"] not in existing_labels
        ]
        if candidate == config:
            st.session_state[_PARAMETER_APPLY_FEEDBACK_KEY] = {
                "status": "unchanged",
                "message": f"判定：当前配置已完整匹配 {selected.label}，没有参数发生变化。",
                "rows": [],
                "batch_stale": False,
            }
        else:
            _store_config(candidate)
            st.session_state[_COOLANT_CONFIRMATION_RESET_KEY] = True
            st.session_state[_PARAMETER_APPLY_FEEDBACK_KEY] = {
                "status": "changed",
                "message": (
                    f"判定：已原子加载 {selected.label}，共显示 {len(rows)} 个变化项。"
                ),
                "rows": rows,
                "batch_stale": st.session_state.get("last_batch") is not None,
            }
            st.rerun()


def _batch_base_config(batch: ScenarioBatchResult) -> SimulationConfig | None:
    config_json = st.session_state.get("last_batch_config_json")
    specs = getattr(batch, "specs", {})
    if config_json is None or set(specs) != set(batch.runs):
        return None
    try:
        return SimulationConfig.model_validate_json(config_json)
    except (ValidationError, ValueError):
        return None


def _comparison_row(
    label: str,
    spec: ScenarioSpec,
    result: SimulationResult,
    config: SimulationConfig,
) -> dict[str, float | str | bool]:
    effective_config = build_effective_config(config, spec)
    event_time_s = resolved_result_event_time_s(result, spec)
    kpis = calculate_kpis(
        result.time_series,
        effective_config.tank.setpoint_k,
        event_time_s=event_time_s,
    )
    run_assessment = assess_result(
        result,
        effective_config,
        spec.id,
        event_time_s=event_time_s,
    )
    incomplete = result_is_incomplete(result)
    model_state_limited = bool(result.summary.get("model_state_limit_active", False))
    load_step_assessment = None
    if spec.id == ScenarioId.LOAD_STEP:
        load_step_assessment = assess_load_step_trial(
            result,
            effective_config,
            event_time_s,
        )
        result.summary.update(load_step_assessment.summary_fields())
        kpis["recovery_time_s"] = (
            load_step_assessment.recovery_time_s
            if load_step_assessment.trial_valid
            else float("nan")
        )
        result.summary["recovery_time_s"] = kpis["recovery_time_s"]
        if not load_step_assessment.iae_eligible:
            kpis["iae_k_s"] = float("nan")
            kpis["recovery_time_s"] = float("nan")
            result.summary["iae_k_s"] = float("nan")
        if not load_step_assessment.eev_conclusion_eligible:
            kpis["valve_travel"] = float("nan")
    if incomplete:
        kpis = {key: float("nan") for key in COMPLETED_RUN_KPI_KEYS}
    end_time_s = (
        float(result.time_series["time_s"].iloc[-1])
        if not result.time_series.empty
        else float("nan")
    )
    if incomplete:
        display_status = "未完成（仅部分轨迹诊断）"
    elif load_step_assessment is not None and not load_step_assessment.trial_valid:
        display_status = "试验无效（不是性能不合格）"
    elif run_assessment.physical_plausibility_passed is False:
        display_status = "完成（持续运行物理门槛未通过）"
    elif model_state_limited:
        display_status = "完成（触发模型限幅，仅定性）"
    elif (
        load_step_assessment is not None
        and load_step_assessment.response_passed is not True
    ):
        display_status = "完成（有效试验，动态响应未达门槛）"
    elif load_step_assessment is not None:
        display_status = {
            "new_steady_state_reached": "完成（已达到负载后新热平衡）",
            "short_term_buffered_containment": "完成（仅短时带内抑制，未到新稳态）",
            "temperature_recovered_thermal_unsettled": "完成（水温已回带，热平衡未收敛）",
            "capacity_limited_within_model": "完成（当前模型内容量受限）",
            "cycle_state_not_physical": "完成（循环状态物理门槛未通过）",
            "terminal_window_insufficient": "完成（新稳态观察窗口不足）",
            "steady_state_fields_missing": "完成（缺少新稳态判定字段）",
        }.get(
            load_step_assessment.new_steady_state_status,
            "完成（尚未达到负载后新稳态）",
        )
    elif run_assessment.goal_level == "incomplete":
        display_status = "完成（场景目标证据不足，不可判定）"
    elif run_assessment.goal_level == "attention":
        display_status = "完成（场景目标未完全达成）"
    elif run_assessment.goal_level == "within":
        display_status = "完成（场景目标已验证）"
    else:
        display_status = "完成"
    return {
        "工况": label,
        "成功": result.diagnostics.success,
        "完成": not incomplete,
        "模型状态限幅": model_state_limited,
        "物理一致性通过": run_assessment.physical_plausibility_passed,
        "物理一致性状态": run_assessment.physical_plausibility_status,
        "场景目标级别": run_assessment.goal_level,
        "场景目标判定": run_assessment.goal_status,
        "状态": display_status,
        "末次记录/s": end_time_s,
        "请求时长/s": effective_config.solver.duration_s,
        "事件时间/s": event_time_s if event_time_s is not None else float("nan"),
        "独立低温分析预设": bool(
            spec.independent_low_temperature_preset_id is not None
        ),
        "低温分析预设ID": spec.independent_low_temperature_preset_id,
        "输入配置充注量/kg": float(config.refrigerant.charge_kg),
        "本工况有效充注量/kg": float(effective_config.refrigerant.charge_kg),
        "工况边界说明": (
            "独立低温分析；非当前整机同充注量延拓"
            if spec.independent_low_temperature_preset_id is not None
            else "当前配置"
        ),
        "求解器消息": result.diagnostics.message,
        "求解器": result.diagnostics.method,
        "首次进带/s": kpis["first_band_time_s"],
        "稳定时间/s": kpis["stable_time_s"],
        "峰值温差/K": kpis["peak_absolute_error_k"],
        "恢复时间/s": kpis["recovery_time_s"],
        "IAE/(K·s)": kpis["iae_k_s"],
        "最小冻结裕量/K": kpis["minimum_freeze_margin_k"],
        "最高高压/bar": kpis["maximum_high_pressure_pa"] / 100_000.0,
        "阀门行程": kpis["valve_travel"],
        "质量漂移/%": 100.0 * result.diagnostics.mass_drift_fraction,
        "能量残差/%": 100.0 * result.diagnostics.energy_residual_fraction,
        "计算时间/s": result.diagnostics.runtime_s,
        **(
            {
                "负载阶跃试验有效": load_step_assessment.trial_valid,
                "阶跃前基线通过": load_step_assessment.baseline_passed,
                "阶跃时压缩机在线": (
                    load_step_assessment.event_compressor_online_passed
                ),
                "投影前数值质量通过": (
                    load_step_assessment.numerical_quality_passed
                ),
                "动态制冷响应通过": load_step_assessment.response_passed,
                "PID需求增量": load_step_assessment.pid_output_rise,
                "蒸发能力增量/W": (
                    load_step_assessment.evaporator_capacity_rise_w
                ),
                "压缩机冷媒流量增量/(kg/s)": (
                    load_step_assessment.compressor_mass_flow_rise_kg_s
                ),
                "峰值/回带状态": load_step_assessment.recovery_status,
                "负载后新稳态通过": (
                    load_step_assessment.new_steady_state_passed
                ),
                "负载后新稳态状态": (
                    load_step_assessment.new_steady_state_status
                ),
                "末窗负载温升/(K/min)": (
                    load_step_assessment.terminal_load_temperature_slope_k_s
                    * 60.0
                ),
                "末窗蒸发能力/热输入": (
                    load_step_assessment.terminal_evaporator_capacity_ratio
                ),
                "末窗负载储热占比": (
                    load_step_assessment.terminal_load_storage_fraction
                ),
            }
            if load_step_assessment is not None
            else {}
        ),
    }


def _run_batch(config: SimulationConfig, scenario_id: ScenarioId) -> ScenarioBatchResult:
    specs = build_scenario_specs(config, scenario_id)
    progress = st.progress(0.0, text="准备仿真")
    runs: dict[str, SimulationResult] = {}
    specs_by_label: dict[str, ScenarioSpec] = {}
    rows: list[dict[str, float | str | bool]] = []
    for index, spec in enumerate(specs, start=1):
        progress.progress(
            (index - 1) / len(specs),
            text=f"运行 {index}/{len(specs)}：{spec.label}",
        )
        result = _run_case_cached(config.model_dump_json(), spec.model_dump_json())
        label = spec.label or scenario_display_name(spec.id)
        runs[label] = result
        specs_by_label[label] = spec
        rows.append(_comparison_row(label, spec, result, config))
        progress.progress(index / len(specs), text=f"已完成 {index}/{len(specs)}")
    return ScenarioBatchResult(scenario_id, runs, pd.DataFrame(rows), specs_by_label)


def _render_cloud_result_section(
    frame: pd.DataFrame,
    units: DisplayUnits,
    config: SimulationConfig,
    *,
    incomplete: bool,
) -> None:
    cloud_figures = [
        thermal_state_cloud_figure(frame, units, config),
        refrigerant_pressure_cloud_figure(frame, units),
        actuator_state_cloud_figure(frame, units),
        empirical_zone_cloud_figure(frame, units),
    ]
    if incomplete:
        for figure in cloud_figures:
            figure.update_layout(title=f"部分轨迹诊断：{figure.layout.title.text}")
    st.subheader("数据云图")
    st.caption(
        "云图基于集总动态模型的已保存离散测点；"
        "纵向不是几何空间坐标，不代表 CFD 连续温度场。"
        "温度与压力按当前工况自动缩放；执行器与经验区段固定为 0–100%。"
        "请求、运行和锁定行用 0/100 表示二值状态，不代表占空比。"
        "经验区段不是换热器真实几何长度，也不代表方程拓扑切换。"
    )
    cloud_left, cloud_right = st.columns(2)
    cloud_left.plotly_chart(cloud_figures[0], width="stretch")
    cloud_right.plotly_chart(cloud_figures[1], width="stretch")
    cloud_left.plotly_chart(cloud_figures[2], width="stretch")
    cloud_right.plotly_chart(cloud_figures[3], width="stretch")


def _render_timeseries_result_section(
    frame: pd.DataFrame,
    config: SimulationConfig,
    units: DisplayUnits,
    scenario_id: ScenarioId,
    event_time_s: float | None,
    *,
    incomplete: bool,
) -> None:
    figures = [
        temperature_figure(frame, config, units),
        pressure_figure(frame, units),
        flow_actuator_figure(frame, units),
        zone_inventory_figure(frame, units),
    ]
    if incomplete:
        for figure in figures:
            figure.update_layout(title=f"部分轨迹诊断：{figure.layout.title.text}")
    st.subheader("详细时序曲线")
    left, right = st.columns(2)
    left.plotly_chart(figures[0], width="stretch")
    right.plotly_chart(figures[1], width="stretch")
    left.plotly_chart(figures[2], width="stretch")
    right.plotly_chart(figures[3], width="stretch")
    if scenario_id == ScenarioId.LOAD_STEP:
        st.markdown("#### 负载阶跃闭环响应证据")
        st.caption(
            "同一时间轴核对热负载、主水温 PID、独立 EEV 过热度目标、压缩机能力/转速、"
            "冷媒质量流量及热量去向。"
            "只有阶跃前基线、阶跃时压缩机在线以及投影前守恒门禁全部通过后，"
            "这些增量才可用于 IAE 和温度回带评价；持续负载能力与稳态 EEV 结论还必须通过末端新热平衡门槛。"
        )
        if has_load_step_response_data(frame):
            st.plotly_chart(
                load_step_response_figure(frame, units, event_time_s),
                width="stretch",
                key="result_load_step_response_chart",
            )
        else:
            st.info("该结果缺少闭环响应证据字段；请用当前版本重新运行负载突变场景。")


def _render_cycle_point_result_section(
    frame: pd.DataFrame,
    units: DisplayUnits,
    *,
    incomplete: bool,
) -> None:
    st.markdown("#### 制冷循环点位分析")
    st.caption(
        "以下为冷媒集总状态点，不是管壁温度、传感器实测值或 CFD 空间场。"
        "本版未建模连接管路的压降和热漏，因此蒸发器出口=压缩机吸气、压缩机排气=冷凝器进口、"
        "冷凝器出口=EEV 阀前、EEV 阀后=蒸发器进口；重合曲线表示同一零容积连接点，不是漏画。"
        "压缩机无冷媒流量时，吸排气及冷凝器进口曲线主动断开，避免把停机虚拟代数状态解释为实测流动状态。"
    )
    if has_cycle_point_data(frame):
        for state_key, default in (
            ("result_cycle_view", "whole_system"),
            ("result_cycle_parameter", "temperature"),
            ("result_cycle_component", "compressor"),
        ):
            _prepare_persistent_widget(
                state_key=state_key,
                widget_key=f"_{state_key}_widget",
                default=default,
            )
        view_column, parameter_column, component_column = st.columns(3)
        cycle_view = view_column.radio(
            "查看模块",
            ("whole_system", "component"),
            format_func={
                "whole_system": "整机",
                "component": "单一部件",
            }.get,
            horizontal=True,
            key="_result_cycle_view_widget",
            on_change=_store_persistent_widget,
            kwargs={
                "state_key": "result_cycle_view",
                "widget_key": "_result_cycle_view_widget",
            },
        )
        cycle_parameter = parameter_column.selectbox(
            "图表参数",
            tuple(CYCLE_POINT_PARAMETER_LABELS),
            format_func=CYCLE_POINT_PARAMETER_LABELS.get,
            key="_result_cycle_parameter_widget",
            on_change=_store_persistent_widget,
            kwargs={
                "state_key": "result_cycle_parameter",
                "widget_key": "_result_cycle_parameter_widget",
            },
        )
        cycle_component = component_column.selectbox(
            "单一部件",
            tuple(CYCLE_POINT_COMPONENT_LABELS),
            format_func=CYCLE_POINT_COMPONENT_LABELS.get,
            disabled=cycle_view != "component",
            key="_result_cycle_component_widget",
            on_change=_store_persistent_widget,
            kwargs={
                "state_key": "result_cycle_component",
                "widget_key": "_result_cycle_component_widget",
            },
        )
        st.caption(
            "整机模块按 P1–P4 独立热力状态去重；压力按高低压侧合并，"
            "EEV 比焓按等焓节流合并。单一部件模块只显示所选部件的有效进出口状态。"
            "选择温度时，蒸发器出口过热度和冷凝器出口过冷度使用右轴叠加，"
            "两者均按实际点位温度相对露点/泡点计算为有符号温差，允许为负；"
            "温差单位固定为 ℃，不按绝对温标做偏置换算。"
        )
        cycle_figure = cycle_point_detail_figure(
            frame,
            units,
            view=cycle_view,
            parameter=cycle_parameter,
            component=cycle_component,
        )
        flow_quality_figure = refrigerant_flow_quality_figure(frame, units)
        if incomplete:
            cycle_figure.update_layout(
                title=f"部分轨迹诊断：{cycle_figure.layout.title.text}"
            )
            flow_quality_figure.update_layout(
                title=f"部分轨迹诊断：{flow_quality_figure.layout.title.text}"
            )
        st.plotly_chart(
            cycle_figure,
            width="stretch",
            key="result_cycle_point_chart",
        )
        st.plotly_chart(
            flow_quality_figure,
            width="stretch",
            key="result_cycle_flow_quality_chart",
        )
        st.caption(
            "EEV 阀后/蒸发器进口按低压与阀前比焓进行 P-H 等焓重建；"
            "干度只在重建状态处于两相区时显示，单相阶段留空。"
            "完整 SI 字段会随原始 time_series.csv 一并导出。"
        )
    else:
        st.info("该结果生成于制冷循环点位字段升级前，请重新运行该工况以生成点位曲线。")
    with st.expander("过热度、过冷度与锁定状态"):
        detail_columns = [
            "time_s",
            "superheat_k",
            "subcool_k",
            *(
                [
                    "eev_superheat_setpoint_k",
                    "eev_target_opening",
                    "eev_opening",
                    "eev_low_superheat_override_active",
                    "eev_control_mode",
                ]
                if "eev_control_mode" in frame
                else []
            ),
            "compressor_request",
            "compressor_running",
            "compressor_request_blocked",
            "compressor_lockout_remaining_s",
            "alarms",
        ]
        table = frame[detail_columns].copy()
        table["time_s"] = units.time_from_s(table["time_s"])
        table["superheat_k"] = units.temperature_delta_from_k(table["superheat_k"])
        table["subcool_k"] = units.temperature_delta_from_k(table["subcool_k"])
        if "eev_superheat_setpoint_k" in table:
            table["eev_superheat_setpoint_k"] = units.temperature_delta_from_k(
                table["eev_superheat_setpoint_k"]
            )
            table["eev_target_opening"] *= 100.0
            table["eev_opening"] *= 100.0
        table["compressor_lockout_remaining_s"] = units.time_from_s(
            table["compressor_lockout_remaining_s"]
        )
        table = table.rename(
            columns={
                "time_s": f"时间/{units.time}",
                "superheat_k": f"计算过热度（有符号）/{units.temperature_delta_label}",
                "subcool_k": f"计算过冷度（有符号）/{units.temperature_delta_label}",
                "eev_superheat_setpoint_k": f"过热度设定/{units.temperature_delta_label}",
                "eev_target_opening": "EEV 目标开度/%",
                "eev_opening": "EEV 实际开度/%",
                "eev_low_superheat_override_active": "低过热否决",
                "eev_control_mode": "EEV 控制模式",
                "compressor_request": "压缩机请求",
                "compressor_running": "压缩机运行",
                "compressor_request_blocked": "请求被锁定",
                "compressor_lockout_remaining_s": f"锁定剩余/{units.time}",
                "alarms": "报警",
            }
        )
        st.dataframe(table, width="stretch", hide_index=True)


def _show_run(
    label: str,
    result: SimulationResult,
    config: SimulationConfig,
    units: DisplayUnits,
    scenario_id: ScenarioId,
    event_time_s: float | None,
    *,
    view: str = "all",
) -> None:
    if view not in {"all", "timeseries", "cloud", "points"}:
        raise ValueError(f"unknown result view: {view}")
    frame = result.time_series
    assessment = assess_result(
        result,
        config,
        scenario_id,
        event_time_s=event_time_s,
    )
    _render_run_assessment(assessment)
    if frame.empty:
        st.error(f"{label} 未生成有效时序：{result.diagnostics.message}")
        return
    incomplete = result_is_incomplete(result)
    if incomplete:
        end_time_s = float(frame["time_s"].iloc[-1])
        displayed_end_time = float(units.time_from_s(end_time_s))
        displayed_request_time = float(units.time_from_s(config.solver.duration_s))
        st.error(
            f"{label}：未完成（仅部分轨迹诊断）。最后记录 "
            f"{displayed_end_time:.3f} {units.time} / 请求 "
            f"{displayed_request_time:.3f} {units.time}。"
            f"诊断：{result.diagnostics.message}"
        )
        st.subheader("部分轨迹诊断图（非完整结果）")
    else:
        metrics = st.columns(5)
        freeze_margin = float(
            units.temperature_delta_from_k(frame["freeze_margin_k"].min())
        )
        high_pressure = float(units.pressure_from_pa(frame["high_pressure_pa"].max()))
        metrics[0].metric(
            "最低冻结裕量",
            f"{freeze_margin:.2f} {units.temperature_delta_label}",
        )
        metrics[1].metric("最高高压", f"{high_pressure:.3f} {units.pressure}")
        metrics[2].metric(
            "质量漂移",
            f"{100*result.diagnostics.mass_drift_fraction:.4f} %",
        )
        metrics[3].metric(
            "能量残差",
            f"{100*result.diagnostics.energy_residual_fraction:.3f} %",
        )
        metrics[4].metric("求解器", result.diagnostics.method)
    if bool(result.summary.get("model_state_limit_active", False)):
        completion_text = "已到达请求终点，但" if not incomplete else "未到达请求终点，且"
        st.warning(
            f"{label} {completion_text}冷媒过热/过冷状态触发了缩减模型或物性域限幅。"
            "限幅后的阶段只可用于定性趋势；请在事件和解读报告中查看触发值，并为当前冷媒"
            "重新标定充注量、EEV、压缩机、压力阈值与换热器 UA。"
        )
    if view in {"all", "cloud"}:
        _render_cloud_result_section(frame, units, config, incomplete=incomplete)
    if view in {"all", "timeseries"}:
        _render_timeseries_result_section(
            frame,
            config,
            units,
            scenario_id,
            event_time_s,
            incomplete=incomplete,
        )
    if view in {"all", "points"}:
        _render_cycle_point_result_section(frame, units, incomplete=incomplete)


def _parameter_page(config: SimulationConfig) -> None:
    if st.session_state.get(_COOLANT_CONFIRMATION_RESET_KEY, False):
        st.session_state[_COOLANT_CONFIRMATION_KEY] = False
        del st.session_state[_COOLANT_CONFIRMATION_RESET_KEY]
    st.header("基础参数")
    st.caption(
        "表单使用工程单位；提交后自动转换为 SI 单位并通过 Pydantic 校验。"
        "4 kW 与 20 °C 是名义输入，不是已验收的容量标定点。"
    )
    _whole_system_preset_controls(config)
    with st.form("parameters"):
        st.markdown("##### 液体回路拓扑")
        topology_col, tank_col, direct_col = st.columns(3)
        topology_options = ("混合水箱参与循环", "水箱旁通直通循环")
        topology = topology_col.selectbox(
            "循环结构",
            topology_options,
            index=0 if config.tank.in_loop else 1,
            help=(
                "参与循环时，混合水箱容积和水箱—环境 UA 进入能量平衡；"
                "旁通时，改用管路、冷板和蒸发器液侧的等效液体容积。"
            ),
        )
        tank_in_loop = topology == topology_options[0]
        tank_l = tank_col.number_input(
            "缓冲水箱 / L",
            value=config.tank.volume_m3 * 1000.0,
            help="仅在“混合水箱参与循环”状态下作为有效液体热容。",
        )
        direct_loop_volume_l = direct_col.number_input(
            "直通回路等效液体容积 / L",
            value=config.tank.direct_loop_volume_m3 * 1000.0,
            help=(
                "水箱旁通后仍留在管路、冷板和蒸发器液侧内的总液体库存；"
                "它必须大于零，不能用零容积代替。"
            ),
        )
        if tank_in_loop:
            st.caption(
                f"已保存配置：混合水箱 {tank_l:g} L；提交后直通等效容积不参与计算。"
            )
        else:
            st.caption(
                f"已保存配置：水箱旁通，直通回路等效液体容积 {direct_loop_volume_l:g} L；"
                "提交后水箱环境换热不参与计算。"
            )

        c1, c2, c3 = st.columns(3)
        load_kw = c1.number_input(
            "名义热负载输入 / kW",
            value=config.load.rated_power_w / 1000.0,
        )
        flow_l_min = c1.number_input(
            "标称循环流量 / L/min",
            value=config.pump.nominal_flow_m3_s * 60_000.0,
        )
        setpoint_c = c2.number_input(
            "温度设定值 / °C",
            value=config.tank.setpoint_k - 273.15,
        )
        initial_c = c2.number_input(
            "启动初温 / °C",
            value=config.tank.initial_temperature_k - 273.15,
        )
        ambient_c = c2.number_input(
            "环境温度 / °C",
            value=config.ambient_temperature_k - 273.15,
        )
        refrigerant = c3.text_input("冷媒（CoolProp 名称）", config.refrigerant.name)
        coolant = c3.text_input("冷却液（CoolProp 名称）", config.coolant.name)
        duration_s = c3.number_input("仿真时长 / s", value=config.solver.duration_s)

        normalized_refrigerant = refrigerant.strip().upper()
        if normalized_refrigerant == "R77":
            st.error("R77 不是有效冷媒编号；若你指二氧化碳，请明确选择 R744（CO₂）。")
        elif normalized_refrigerant in {"R32", "R454C", "R454C.MIX"}:
            st.warning(
                f"{normalized_refrigerant} 为 A2L 可燃冷媒；本模型不覆盖泄漏、"
                "点火、通风、探测或法规充注限值。"
            )
        elif normalized_refrigerant in {"R290", "PROPANE"}:
            st.error(
                "R290 为 A3 高度可燃冷媒，仅用于仿真分析；不得据此判定真实设备安全或充注限值。"
            )
        elif normalized_refrigerant in {"R744", "CO2", "CARBONDIOXIDE"}:
            st.warning(
                "R744（二氧化碳）为 A1，但具有高系统压力和泄漏缺氧风险。"
                "当前整机模型只支持临界点以下的亚临界冷凝，不支持跨临界气体冷却器循环。"
            )
        elif normalized_refrigerant in {"R717", "NH3", "AMMONIA"}:
            st.error(
                "R717（氨）为 B2L，具有较高毒性并具有可燃性；本模型不覆盖泄漏暴露、"
                "通风探测、紧急泄压或材料兼容。"
            )

        st.warning(
            "更改 CoolProp 冷媒名称只会切换物性后端，不会自动重标定充注量、压力阈值、"
            "EEV、压缩机或换热器 UA。需要内置冷媒时请优先加载上方对应的完整预设；"
            "若出现冷媒模型状态限幅，限幅后的阶段仅可做定性趋势分析。"
        )
        st.info(
            "内置新增冷媒：R32、R290、R454C 和 R744（CO₂）。R77 不是有效的"
            "CoolProp/ASHRAE 冷媒编号；若你指二氧化碳，请明确选择 R744，程序不会自动替换。"
        )
        st.warning(
            "更改 CoolProp 冷却液名称不会推断冻结点、参考压力或后备密度/比热；"
            "请按当前工程介质逐项核对。"
        )
        m1, m2, m3, m4 = st.columns(4)
        coolant_freeze_point_c = m1.number_input(
            "冷却液冻结点 / °C",
            value=config.coolant.freeze_point_k - 273.15,
        )
        coolant_reference_pressure_bar = m2.number_input(
            "冷却液参考压力 / bar(a)",
            value=config.coolant.reference_pressure_pa / 100_000.0,
        )
        coolant_fallback_density_kg_m3 = m3.number_input(
            "冷却液后备密度 / kg·m⁻³",
            value=config.coolant.fallback_density_kg_m3,
        )
        coolant_fallback_cp_j_kg_k = m4.number_input(
            "冷却液后备比热 / J·kg⁻¹·K⁻¹",
            value=config.coolant.fallback_cp_j_kg_k,
        )
        coolant_metadata_confirmed = st.checkbox(
            "若更改冷却液名称，我已核对并确认上述工程元数据",
            key=_COOLANT_CONFIRMATION_KEY,
        )

        with st.expander(
            "制冷回路高级自定义（充注量、压力、EEV、压缩机与换热器）",
            expanded=False,
        ):
            st.warning(
                "建议先加载匹配冷媒的完整整机预设，再进行小幅敏感性修改。"
                "这些参数通过格式与范围校验不代表已经完成实测标定；修改任一项后，"
                "配置会标记为“自定义/已修改”，并需要重新运行仿真。"
            )
            (
                refrigerant_tab,
                eev_tab,
                compressor_tab,
                evaporator_tab,
                condenser_tab,
            ) = st.tabs(
                ["充注与压力", "EEV", "压缩机", "蒸发器", "冷凝器"]
            )

            with refrigerant_tab:
                p1, p2, p3 = st.columns(3)
                refrigerant_charge_kg = p1.number_input(
                    "冷媒充注量 / kg",
                    value=config.refrigerant.charge_kg,
                    step=0.01,
                    format="%.4f",
                )
                low_line_volume_l = p1.number_input(
                    "低压侧管路容积 / L",
                    value=config.refrigerant.low_line_volume_m3 * 1000.0,
                    step=0.1,
                )
                high_line_volume_l = p1.number_input(
                    "高压侧管路容积 / L",
                    value=config.refrigerant.high_line_volume_m3 * 1000.0,
                    step=0.1,
                )
                maximum_condenser_subcool_k = p1.number_input(
                    "冷凝器最大过冷度 / ℃",
                    value=config.refrigerant.maximum_condenser_subcool_k,
                    step=0.5,
                )
                low_pressure_trip_bar = p2.number_input(
                    "低压保护阈值 / bar(a)",
                    value=config.refrigerant.low_pressure_trip_pa / 100_000.0,
                    step=0.1,
                )
                running_low_pressure_bar = p2.number_input(
                    "运行低压锚点 / bar(a)",
                    value=(
                        config.refrigerant.running_initial_low_pressure_pa
                        / 100_000.0
                    ),
                    step=0.1,
                )
                high_pressure_trip_bar = p3.number_input(
                    "高压保护阈值 / bar(a)",
                    value=config.refrigerant.high_pressure_trip_pa / 100_000.0,
                    step=0.1,
                )
                running_high_pressure_bar = p3.number_input(
                    "运行高压锚点 / bar(a)",
                    value=(
                        config.refrigerant.running_initial_high_pressure_pa
                        / 100_000.0
                    ),
                    step=0.1,
                )
                minimum_condenser_outlet_approach_k = p3.number_input(
                    "冷凝器出口最低环境温差 / ℃",
                    value=(
                        config.refrigerant.minimum_condenser_outlet_approach_k
                    ),
                    step=0.1,
                )
                st.caption(
                    "压力必须满足：低压保护 < 运行低压锚点 < 运行高压锚点 < 高压保护。"
                    "压力保护值是仿真跳机边界，不是厂家允许值。"
                )

            with eev_tab:
                e1, e2 = st.columns(2)
                eev_flow_coefficient_micro_m2 = e1.number_input(
                    "EEV 等效流量系数 / 10⁻⁶ m²",
                    value=config.valves.eev_flow_coefficient * 1.0e6,
                    step=0.01,
                    format="%.6f",
                )
                eev_leakage_percent = e1.number_input(
                    "EEV 泄漏比例 / %",
                    value=config.valves.leakage_fraction * 100.0,
                    step=0.01,
                )
                valve_time_constant_s = e2.number_input(
                    "阀执行器时间常数 / s",
                    value=config.valves.actuator_time_constant_s,
                    step=0.1,
                )
                valve_max_rate_percent_s = e2.number_input(
                    "阀最大开度变化率 / %·s⁻¹",
                    value=config.valves.maximum_rate_per_s * 100.0,
                    step=0.1,
                )
                sh_control = config.controller.eev_superheat
                eev_superheat_enabled = st.checkbox(
                    "启用独立 EEV 过热度控制与低过热关阀否决",
                    value=sh_control.enabled,
                )
                sh1, sh2, sh3 = st.columns(3)
                eev_superheat_setpoint_k = sh1.number_input(
                    "过热度设定 / ℃",
                    value=sh_control.setpoint_k,
                    step=0.1,
                )
                eev_superheat_kp = sh1.number_input(
                    "EEV 过热度 Kp / ℃⁻¹",
                    value=sh_control.kp_per_k,
                    step=0.005,
                    format="%.5f",
                )
                eev_superheat_ki = sh1.number_input(
                    "EEV 过热度 Ki / (℃·s)⁻¹",
                    value=sh_control.ki_per_k_s,
                    step=0.0005,
                    format="%.6f",
                )
                eev_low_superheat_close_k = sh2.number_input(
                    "低过热关阀阈值 / ℃",
                    value=sh_control.low_superheat_close_k,
                    step=0.1,
                )
                eev_low_superheat_reopen_k = sh2.number_input(
                    "低过热恢复阈值 / ℃",
                    value=sh_control.low_superheat_reopen_k,
                    step=0.1,
                )
                eev_startup_opening_percent = sh2.number_input(
                    "启动预置开度 / %",
                    value=sh_control.startup_opening * 100.0,
                    step=1.0,
                )
                eev_minimum_opening_percent = sh3.number_input(
                    "EEV 最小运行开度 / %",
                    value=sh_control.minimum_opening * 100.0,
                    step=1.0,
                )
                eev_maximum_opening_percent = sh3.number_input(
                    "EEV 最大运行开度 / %",
                    value=sh_control.maximum_opening * 100.0,
                    step=1.0,
                )
                eev_startup_hold_s = sh3.number_input(
                    "EEV 启动预置保持 / s",
                    value=sh_control.startup_hold_s,
                    step=1.0,
                )
                if eev_superheat_enabled:
                    st.success(
                        "EEV 已与水温 PID 解耦：水温 PID 调压缩机能力，EEV 独立维持过热度；"
                        "低过热度关阀否决和安全保护拥有最终权限。"
                    )
                else:
                    st.warning(
                        "独立过热度控制已禁用，EEV 仍由主温度 PID 映射；该模式仅保留旧预设兼容性。"
                    )
                st.caption(
                    "这里的流量系数是集总阀模型的等效面积系数，不等同于厂家目录 Cv/Kv。"
                )

            with compressor_tab:
                c1_advanced, c2_advanced = st.columns(2)
                compressor_displacement_cm3_rev = c1_advanced.number_input(
                    "压缩机排量 / cm³·rev⁻¹",
                    value=config.compressor.displacement_m3_rev * 1.0e6,
                    step=0.1,
                )
                compressor_speed_rpm = c1_advanced.number_input(
                    "压缩机额定转速 / r·min⁻¹",
                    value=config.compressor.speed_rev_s * 60.0,
                    step=10.0,
                )
                compressor_speed_ramp_s = c1_advanced.number_input(
                    "压缩机升速时间 / s",
                    value=config.compressor.speed_ramp_s,
                    step=0.1,
                )
                compressor_minimum_speed_percent = c1_advanced.number_input(
                    "压缩机最低转速比例 / %",
                    min_value=1.0,
                    max_value=100.0,
                    value=config.compressor.minimum_speed_fraction * 100.0,
                    step=1.0,
                    help=(
                        "仅表示本简化变速容量模型的最低稳定转速。"
                        "各整机快照会独立锁定该值；它不是压缩机厂家允许的最低频率。"
                    ),
                )
                compressor_volumetric_efficiency_percent = (
                    c2_advanced.number_input(
                        "压缩机容积效率 / %",
                        value=config.compressor.volumetric_efficiency * 100.0,
                        step=0.1,
                    )
                )
                compressor_isentropic_efficiency_percent = (
                    c2_advanced.number_input(
                        "压缩机等熵效率 / %",
                        value=config.compressor.isentropic_efficiency * 100.0,
                        step=0.1,
                    )
                )
                compressor_mechanical_efficiency_percent = (
                    c2_advanced.number_input(
                        "压缩机机械效率 / %",
                        value=config.compressor.mechanical_efficiency * 100.0,
                        step=0.1,
                    )
                )
                compressor_capacity_multiplier = c2_advanced.number_input(
                    "压缩机蒸发能力上限倍率 / ×额定负载",
                    value=config.compressor.maximum_evaporator_capacity_multiplier,
                    step=0.1,
                )

            with evaporator_tab:
                ev1, ev2 = st.columns(2)
                evaporator_refrigerant_volume_l = ev1.number_input(
                    "蒸发器冷媒容积 / L",
                    value=config.evaporator.refrigerant_volume_m3 * 1000.0,
                    step=0.1,
                )
                evaporator_wall_capacity_kj_k = ev1.number_input(
                    "蒸发器壁热容 / kJ·K⁻¹",
                    value=config.evaporator.wall_capacity_j_k / 1000.0,
                    step=0.1,
                )
                evaporator_flow_exponent = ev1.number_input(
                    "蒸发器流量指数",
                    value=config.evaporator.flow_exponent,
                    step=0.05,
                )
                evaporator_ua_single_phase_w_k = ev2.number_input(
                    "蒸发器单相区 UA / W·K⁻¹",
                    value=config.evaporator.ua_single_phase_w_k,
                    step=10.0,
                )
                evaporator_ua_two_phase_w_k = ev2.number_input(
                    "蒸发器两相区 UA / W·K⁻¹",
                    value=config.evaporator.ua_two_phase_w_k,
                    step=10.0,
                )

            with condenser_tab:
                cd1, cd2 = st.columns(2)
                condenser_refrigerant_volume_l = cd1.number_input(
                    "冷凝器冷媒容积 / L",
                    value=config.condenser.refrigerant_volume_m3 * 1000.0,
                    step=0.1,
                )
                condenser_wall_capacity_kj_k = cd1.number_input(
                    "冷凝器壁热容 / kJ·K⁻¹",
                    value=config.condenser.wall_capacity_j_k / 1000.0,
                    step=0.1,
                )
                condenser_flow_exponent = cd1.number_input(
                    "冷凝器流量指数",
                    value=config.condenser.flow_exponent,
                    step=0.05,
                )
                condenser_external_flow_ratio = cd1.number_input(
                    "冷凝器外部流量比",
                    value=config.condenser.external_flow_ratio,
                    step=0.05,
                )
                condenser_ua_single_phase_w_k = cd2.number_input(
                    "冷凝器单相区 UA / W·K⁻¹",
                    value=config.condenser.ua_single_phase_w_k,
                    step=10.0,
                )
                condenser_ua_two_phase_w_k = cd2.number_input(
                    "冷凝器两相区 UA / W·K⁻¹",
                    value=config.condenser.ua_two_phase_w_k,
                    step=10.0,
                )
                st.caption(
                    "UA、容积和壁热容均为集总标定参数，不对应某一具体板换或翅片管几何。"
                )

        st.subheader("控制、保护与求解")
        c1, c2, c3, c4 = st.columns(4)
        kp = c1.number_input(
            "PID Kp / K⁻¹",
            value=config.controller.kp_per_k,
            format="%.5f",
        )
        ki = c1.number_input(
            "PID Ki / (K·s)⁻¹",
            value=config.controller.ki_per_k_s,
            format="%.6f",
        )
        kd = c1.number_input("PID Kd / (s/K)", value=config.controller.kd_s_per_k)
        min_on_s = c2.number_input(
            "最小运行时间 / s",
            value=config.controller.min_on_s,
        )
        min_off_s = c2.number_input(
            "最小停机时间 / s",
            value=config.controller.min_off_s,
        )
        protection_enabled = c3.checkbox("启用最终保护否决", config.protection.enabled)
        flow_warning_ratio = c3.number_input(
            "低流量警告比",
            value=config.protection.flow_warning_ratio,
        )
        flow_trip_ratio = c3.number_input(
            "低流量跳机比",
            value=config.protection.flow_trip_ratio,
        )
        freeze_trip_margin_k = c3.number_input(
            "防冻跳机裕量 / K",
            value=config.protection.freeze_trip_margin_k,
        )
        precision_options = [*PRECISION_PROFILES, CUSTOM_PRECISION_OPTION]
        initial_precision = precision_option_for(config)
        precision = c4.selectbox(
            "积分精度",
            precision_options,
            index=precision_options.index(initial_precision),
        )
        c4.caption("“高精度”只收紧积分容差，不提高模型保真度。")
        if initial_precision == CUSTOM_PRECISION_OPTION:
            c4.caption(
                "当前自定义值："
                f"rtol={config.solver.rtol:g}，atol={config.solver.atol:g}，"
                f"max_step={config.solver.max_step_s:g} s；保留当前值不会改写。"
            )
        output_period_s = c4.number_input(
            "保存记录筛选间隔 / s",
            value=config.solver.output_period_s,
        )
        c4.caption(
            "仅从已有控制/事件/终点节点筛选保存行；不创建更密的积分输出网格。"
        )
        submitted = st.form_submit_button("应用并校验参数", type="primary")

    if submitted:
        values = {
            "load_kw": load_kw,
            "tank_in_loop": tank_in_loop,
            "tank_l": tank_l,
            "direct_loop_volume_l": direct_loop_volume_l,
            "flow_l_min": flow_l_min,
            "setpoint_c": setpoint_c,
            "initial_c": initial_c,
            "ambient_c": ambient_c,
            "duration_s": duration_s,
            "output_period_s": output_period_s,
            "min_on_s": min_on_s,
            "min_off_s": min_off_s,
            "kp": kp,
            "ki": ki,
            "kd": kd,
            "protection_enabled": protection_enabled,
            "flow_warning_ratio": flow_warning_ratio,
            "flow_trip_ratio": flow_trip_ratio,
            "freeze_trip_margin_k": freeze_trip_margin_k,
            "refrigerant": refrigerant,
            "coolant": coolant,
            "coolant_freeze_point_c": coolant_freeze_point_c,
            "coolant_reference_pressure_bar": coolant_reference_pressure_bar,
            "coolant_fallback_density_kg_m3": coolant_fallback_density_kg_m3,
            "coolant_fallback_cp_j_kg_k": coolant_fallback_cp_j_kg_k,
            "coolant_metadata_confirmed": coolant_metadata_confirmed,
            "refrigerant_charge_kg": refrigerant_charge_kg,
            "low_line_volume_l": low_line_volume_l,
            "high_line_volume_l": high_line_volume_l,
            "low_pressure_trip_bar": low_pressure_trip_bar,
            "high_pressure_trip_bar": high_pressure_trip_bar,
            "running_low_pressure_bar": running_low_pressure_bar,
            "running_high_pressure_bar": running_high_pressure_bar,
            "maximum_condenser_subcool_k": maximum_condenser_subcool_k,
            "minimum_condenser_outlet_approach_k": (
                minimum_condenser_outlet_approach_k
            ),
            "eev_flow_coefficient_micro_m2": eev_flow_coefficient_micro_m2,
            "eev_leakage_percent": eev_leakage_percent,
            "valve_time_constant_s": valve_time_constant_s,
            "valve_max_rate_percent_s": valve_max_rate_percent_s,
            "eev_superheat_enabled": eev_superheat_enabled,
            "eev_superheat_setpoint_k": eev_superheat_setpoint_k,
            "eev_superheat_kp": eev_superheat_kp,
            "eev_superheat_ki": eev_superheat_ki,
            "eev_low_superheat_close_k": eev_low_superheat_close_k,
            "eev_low_superheat_reopen_k": eev_low_superheat_reopen_k,
            "eev_startup_opening_percent": eev_startup_opening_percent,
            "eev_minimum_opening_percent": eev_minimum_opening_percent,
            "eev_maximum_opening_percent": eev_maximum_opening_percent,
            "eev_startup_hold_s": eev_startup_hold_s,
            "compressor_displacement_cm3_rev": compressor_displacement_cm3_rev,
            "compressor_speed_rpm": compressor_speed_rpm,
            "compressor_volumetric_efficiency_percent": (
                compressor_volumetric_efficiency_percent
            ),
            "compressor_isentropic_efficiency_percent": (
                compressor_isentropic_efficiency_percent
            ),
            "compressor_mechanical_efficiency_percent": (
                compressor_mechanical_efficiency_percent
            ),
            "compressor_speed_ramp_s": compressor_speed_ramp_s,
            "compressor_minimum_speed_percent": compressor_minimum_speed_percent,
            "compressor_capacity_multiplier": compressor_capacity_multiplier,
            "evaporator_refrigerant_volume_l": evaporator_refrigerant_volume_l,
            "evaporator_wall_capacity_kj_k": evaporator_wall_capacity_kj_k,
            "evaporator_ua_single_phase_w_k": evaporator_ua_single_phase_w_k,
            "evaporator_ua_two_phase_w_k": evaporator_ua_two_phase_w_k,
            "evaporator_flow_exponent": evaporator_flow_exponent,
            "condenser_refrigerant_volume_l": condenser_refrigerant_volume_l,
            "condenser_wall_capacity_kj_k": condenser_wall_capacity_kj_k,
            "condenser_ua_single_phase_w_k": condenser_ua_single_phase_w_k,
            "condenser_ua_two_phase_w_k": condenser_ua_two_phase_w_k,
            "condenser_flow_exponent": condenser_flow_exponent,
            "condenser_external_flow_ratio": condenser_external_flow_ratio,
        }
        precision_values = PRECISION_PROFILES.get(precision)
        if precision_values is not None:
            values.update(
                {
                    "rtol": precision_values[0],
                    "atol": precision_values[1],
                    "max_step_s": precision_values[2],
                }
            )
        try:
            updated = apply_engineering_inputs(config, values)
        except (ValidationError, ValueError) as exc:
            st.session_state[_PARAMETER_APPLY_FEEDBACK_KEY] = {
                "status": "failed",
                "message": (
                    f"判定：参数校验失败，未应用任何修改；当前已保存配置保持不变。详情：{exc}"
                ),
                "rows": [],
                "batch_stale": False,
            }
        else:
            change_rows = engineering_config_change_rows(config, updated)
            # Form values make an engineering-unit round trip.  Treat changes
            # below the comparison tolerance as a true no-op so values such as
            # 1.8 L do not rewrite 0.0018 m³ as 0.0018000000000000002 m³.
            # _engineering_config_fields covers every field exposed by this
            # form, including automatically recomputed pump resistance.
            if not change_rows:
                st.session_state[_PARAMETER_APPLY_FEEDBACK_KEY] = {
                    "status": "unchanged",
                    "message": "判定：参数校验通过；提交值与当前配置一致，没有参数发生变化。",
                    "rows": [],
                    "batch_stale": False,
                }
            else:
                _store_config(updated)
                st.session_state[_COOLANT_CONFIRMATION_RESET_KEY] = True
                st.session_state[_PARAMETER_APPLY_FEEDBACK_KEY] = {
                    "status": "changed",
                    "message": (
                        f"判定：参数校验通过并已应用，共 {len(change_rows)} 个显示项发生变化。"
                    ),
                    "rows": change_rows,
                    "batch_stale": st.session_state.get("last_batch") is not None,
                }
                st.rerun()

    _render_parameter_apply_feedback()

    with st.expander("当前配置 JSON"):
        st.code(config.model_dump_json(indent=2), language="json")


def _scenario_page(config: SimulationConfig) -> None:
    st.header("六场景动态仿真")
    _prepare_persistent_widget(
        state_key="selected_scenario_id",
        widget_key="_selected_scenario_id_widget",
        default=ScenarioId.STARTUP_COOLDOWN,
    )
    scenario_id = st.selectbox(
        "选择场景",
        options=list(ScenarioId),
        format_func=scenario_display_name,
        key="_selected_scenario_id_widget",
        on_change=_store_persistent_widget,
        kwargs={
            "state_key": "selected_scenario_id",
            "widget_key": "_selected_scenario_id_widget",
        },
    )
    descriptions = {
        ScenarioId.STARTUP_COOLDOWN: "暖机停机状态启动；首次进带及连续 300 s 停留均按保存样本评估。",
        ScenarioId.LOAD_STEP: (
            "默认施加 50% → 100% 名义热负载阶跃；仿真时长达到 180 s 时固定在 90 s，"
            "短工况使用中点。报告先验证 30 s 闭环基线和阶跃时压缩机在线状态，再用末端 60 s "
            "检查负载温升、热量去向、储热、执行器和冷媒库存是否真正达到新稳态。"
        ),
        ScenarioId.TANK_SWEEP: (
            "比较标称水箱容积的 0.5×、1×、2×、4×。"
            if config.tank.in_loop
            else "水箱已旁通：比较直通回路等效液体容积的 0.5×、1×、2×、4×。"
        ),
        ScenarioId.COMPRESSOR_LOCKOUT: (
            "比较最小开停时间的 0.5×、1×、2×。本场景为隔离验证锁定逻辑，向同一状态机注入明确标记的方波启停请求；"
            "温度 PID 仍计算热力执行器，安全保护仍拥有最终否决权。请对照请求、实际状态与锁定剩余时间，"
            "不要把该人工请求波形解释为真实机组自然负载循环。"
        ),
        ScenarioId.PID_COMPARE: "比较保守、基准与激进三组 PID 倍率。",
        ScenarioId.LOW_FLOW_FREEZE: (
            "系统阻力阶跃使流量约降至 40%，对比保护启用和仅仿真分析的保护禁用。"
            "仅对 R134a/R410A，本场景会显式加载可导出的独立低温风险演示标定；它不是当前整机"
            "在同一充注量下向低温工况的延拓。R32、R290、R454C、R744 及其他冷媒均不套用该覆盖值。"
        ),
    }
    st.info(descriptions[scenario_id])
    if scenario_id == ScenarioId.LOW_FLOW_FREEZE:
        st.error(
            "保护禁用结果仅用于分析模型风险，不代表允许绕过真实机组保护。"
            "冻结裕量仍为正时只能表述为风险上升，不能表述为已经冻结。"
        )
    units = _result_unit_controls()
    protection_run_confirmed = True
    if not config.protection.enabled:
        st.error(
            "当前全局最终保护否决已关闭；所有结果仅用于风险分析，禁止据此绕过真实机组保护。"
        )
        protection_run_confirmed = st.checkbox(
            "我确认本次运行仅用于保护禁用风险分析",
            key=(
                f"_protection_run_confirmed_{_config_short_hash(config)}_"
                f"{scenario_id.value}"
            ),
        )
    if st.button(
        "运行所选场景",
        type="primary",
        disabled=not protection_run_confirmed,
    ):
        with st.spinner("正在执行分段刚性积分与离散控制……"):
            batch = _run_batch(config, scenario_id)
        st.session_state.last_batch = batch
        st.session_state.last_batch_config_json = config.model_dump_json()
        _record_batch_identity(config, scenario_id)

    batch = st.session_state.get("last_batch")
    if batch is None:
        st.caption("尚无结果。相同配置与场景会复用缓存。")
        return
    batch_config = _batch_base_config(batch)
    if batch_config is None:
        st.error("该批次缺少可复现配置或场景元数据，请重新运行所选场景。")
        return
    _render_batch_identity(batch, batch_config)
    if batch.scenario_id != scenario_id:
        st.warning(
            f"当前选择的是“{SCENARIO_NAMES[scenario_id]}”，最近批次实际为"
            f"“{SCENARIO_NAMES[batch.scenario_id]}”。旧批次默认隐藏，避免场景错配。"
        )
        show_old_batch = st.checkbox(
            f"明确查看旧批次：{SCENARIO_NAMES[batch.scenario_id]}",
            key=(
                f"_show_old_batch_"
                f"{st.session_state.get('last_batch_metadata', {}).get('run_id', _config_short_hash(batch_config))}_"
                f"{batch.scenario_id.value}_while_"
                f"{scenario_id.value}"
            ),
        )
        if not show_old_batch:
            st.info("请运行当前所选场景，或明确勾选查看旧批次。")
            return
    if _batch_uses_older_config(config):
        st.warning("当前表单参数已修改；以下结果仍基于最近一次仿真批次，不会自动重算。")
    st.subheader("KPI 对比")
    st.dataframe(
        display_comparison_table(batch.comparison, units),
        width="stretch",
        hide_index=True,
    )
    labels = list(batch.runs)
    preferred_label = st.session_state.get("last_selected_case")
    default_index = labels.index(preferred_label) if preferred_label in labels else 0
    label = st.selectbox(
        "查看单个工况（云图与时序曲线）",
        labels,
        index=default_index,
        key="result_case",
    )
    st.session_state.last_selected_case = label
    spec = batch.specs[label]
    result = batch.runs[label]
    effective_config = build_effective_config(batch_config, spec)
    _show_run(
        label,
        result,
        effective_config,
        units,
        batch.scenario_id,
        resolved_result_event_time_s(result, spec),
    )


def _result_view_page(config: SimulationConfig, route: str) -> None:
    view_by_route = {
        "时序曲线": "timeseries",
        "云图总览": "cloud",
        "点位数据": "points",
    }
    descriptions = {
        "时序曲线": "查看温度、压力、流量、执行器与冷媒库存随时间的动态响应。",
        "云图总览": "集中查看温度、压力、执行器与经验区段的离散时间—变量云图。",
        "点位数据": "查看 P1–P4 制冷循环状态、部件进出口、冷媒质量流量与节流后干度。",
    }
    try:
        view = view_by_route[route]
    except KeyError as exc:
        raise ValueError(f"unknown result route: {route}") from exc

    st.header(route)
    st.caption(descriptions[route])
    units = _result_unit_controls()
    batch = st.session_state.get("last_batch")
    if batch is None:
        st.info("尚无仿真结果。请先在“场景选择”中运行一个场景。")
        return
    batch_config = _batch_base_config(batch)
    if batch_config is None:
        st.error("该批次缺少可复现配置或场景元数据，请重新运行所选场景。")
        return
    _render_batch_identity(batch, batch_config)
    if _batch_uses_older_config(config):
        st.warning("当前表单参数已修改；以下结果仍基于最近一次仿真批次，不会自动重算。")
    st.subheader("KPI 对比")
    st.dataframe(
        display_comparison_table(batch.comparison, units),
        width="stretch",
        hide_index=True,
    )
    labels = list(batch.runs)
    preferred_label = st.session_state.get("last_selected_case")
    default_index = labels.index(preferred_label) if preferred_label in labels else 0
    label = st.selectbox(
        "查看工况",
        labels,
        index=default_index,
        key="result_case",
    )
    st.session_state.last_selected_case = label
    spec = batch.specs[label]
    result = batch.runs[label]
    effective_config = build_effective_config(batch_config, spec)
    _show_run(
        label,
        result,
        effective_config,
        units,
        batch.scenario_id,
        resolved_result_event_time_s(result, spec),
        view=view,
    )


def _diagnostics_page(
    config: SimulationConfig,
    units: DisplayUnits,
    *,
    view: str = "all",
    heading: str = "求解诊断与导出",
) -> None:
    if view not in {"all", "events", "diagnostics"}:
        raise ValueError(f"unknown diagnostic view: {view}")
    st.header(heading)
    batch = st.session_state.get("last_batch")
    if batch is None:
        st.info("请先在“场景选择”中运行一个场景。")
        return
    archive_config = _batch_base_config(batch)
    if archive_config is None:
        st.error("该批次缺少可复现配置或场景元数据，请重新运行所选场景后再导出。")
        return
    _render_batch_identity(batch, archive_config)
    if view in {"all", "diagnostics"}:
        st.subheader("求解器与守恒诊断")
        rows = []
        for label, result in batch.runs.items():
            diagnostics = asdict(result.diagnostics)
            diagnostics[f"runtime/{units.time}"] = float(
                units.time_from_s(diagnostics.pop("runtime_s"))
            )
            rows.append({"工况": label, **diagnostics})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    if view in {"all", "events"}:
        st.subheader("离散事件时间线")
        labels = list(batch.runs)
        preferred_label = st.session_state.get("last_selected_case")
        default_index = labels.index(preferred_label) if preferred_label in labels else 0
        label = st.selectbox(
            "事件时间线工况",
            labels,
            index=default_index,
            key="result_case",
        )
        st.session_state.last_selected_case = label
        result = batch.runs[label]
        events = pd.DataFrame([asdict(item) for item in result.events])
        if events.empty:
            st.caption("该工况没有离散事件。")
        else:
            events["time_s"] = units.time_from_s(events["time_s"])
            events = events.rename(columns={"time_s": f"time/{units.time}"})
            st.dataframe(events, width="stretch", hide_index=True)
    if view in {"all", "diagnostics"}:
        archive = build_result_archive(
            archive_config,
            batch,
            batch_metadata=st.session_state.get("last_batch_metadata"),
        )
        st.download_button(
            "下载完整结果 ZIP",
            data=archive,
            file_name=f"liquid_cooling_{batch.scenario_id.value}.zip",
            mime="application/zip",
            type="primary",
        )
        st.caption(
            "ZIP 包含配置 JSON、原始时序 CSV、KPI 对比、事件和求解诊断；"
            "导出保持原始数据口径，不受页面显示单位切换影响。"
        )


def _report_page(config: SimulationConfig) -> None:
    st.header("仿真结果解读报告")
    batch = st.session_state.get("last_batch")
    if batch is None:
        st.info("请先在“六场景动态仿真”页面运行一个场景，再生成解读报告。")
        return
    batch_config = _batch_base_config(batch)
    if batch_config is None:
        st.error("该批次缺少可复现配置或场景元数据，请重新运行所选场景。")
        return
    _render_batch_identity(batch, batch_config)
    labels = list(batch.runs)
    preferred_label = st.session_state.get("last_selected_case")
    default_index = labels.index(preferred_label) if preferred_label in labels else 0
    label = st.selectbox(
        "报告工况",
        labels,
        index=default_index,
        key="report_case",
    )
    st.session_state.last_selected_case = label
    units = _result_unit_controls()
    if _batch_uses_older_config(config):
        st.warning("当前表单参数已修改；本报告仍基于最近一次仿真批次，不会自动重算。")

    report = build_technical_report(batch, batch_config, label, units)
    result = batch.runs[label]
    spec = batch.specs[label]
    effective_config = build_effective_config(batch_config, spec)
    event_time_s = resolved_result_event_time_s(result, spec)

    st.header(report.title)
    _render_run_assessment(report.assessment)
    st.subheader("技术摘要")
    if (
        report.assessment.protection_level == "risk"
        or report.assessment.numerical_quality_level == "risk"
        or report.assessment.physical_plausibility_level == "risk"
    ):
        st.error(f"仿真内阈值判定：{report.verdict}")
    elif any(
        level in {"attention", "incomplete"}
        for level in (
            report.assessment.trajectory_level,
            report.assessment.goal_level,
            report.assessment.protection_level,
            report.assessment.numerical_quality_level,
            report.assessment.physical_plausibility_level,
        )
    ):
        st.warning(f"仿真内阈值判定：{report.verdict}")
    else:
        st.info(f"仿真内阈值判定：{report.verdict}")
    st.markdown("\n".join(f"- {item}" for item in report.technical_summary))

    if report.metrics:
        metrics = st.columns(min(5, len(report.metrics) - 1))
        for column, (name, value) in zip(metrics, report.metrics[1:6], strict=False):
            column.metric(name, value)

    st.subheader("关键发现与证据")
    for finding in report.findings:
        st.markdown(f"#### {finding.title}")
        st.write(finding.evidence)
        implication = f"工程含义：{finding.implication}"
        if finding.level == "risk":
            st.error(implication)
        elif finding.level in {"attention", "incomplete"}:
            st.warning(implication)
        else:
            st.info(implication)

    if not result.time_series.empty:
        report_control_node = (
            "水箱" if effective_config.tank.in_loop else "回路供液控制节点"
        )
        st.markdown(
            f"**温度证据。** 下图用于核对{report_control_node}、负载与蒸发器经验分区壁温的时间响应；"
            "设定值和冻结点来自该批次保存的有效配置。"
        )
        st.plotly_chart(
            temperature_figure(result.time_series, effective_config, units),
            width="stretch",
        )
        st.caption("图形说明：温度曲线来自保存样本；蒸发器最低壁温不是 CFD 局部冷点坐标。")
        st.markdown(
            "**压力证据。** 下图显示高低压绝对压力随时间的变化，用于定位峰值和控制瞬态；"
            "是否保护动作仍以事件记录和离散控制判定为准。"
        )
        st.plotly_chart(pressure_figure(result.time_series, units), width="stretch")
        if batch.scenario_id == ScenarioId.LOAD_STEP:
            st.markdown(
                "**闭环响应证据。** 下图把负载、蒸发器制冷能力、PID、压缩机转速和冷媒流量"
                "放在同一事件时间轴上，用于核对报告中的阶跃响应判定。"
            )
            if has_load_step_response_data(result.time_series):
                st.plotly_chart(
                    load_step_response_figure(
                        result.time_series,
                        units,
                        event_time_s,
                    ),
                    width="stretch",
                    key="report_load_step_response_chart",
                )
            else:
                st.info("该结果缺少闭环响应证据字段；请用当前版本重新运行负载突变场景。")
        st.caption("图形说明：压力均为绝对压力；当前模型未经过厂家压力曲线标定。")
        if has_cycle_point_data(result.time_series):
            st.markdown(
                "**制冷循环点位证据。** 下图按压缩机、冷凝器、蒸发器和 EEV 分组显示冷媒状态；"
                "连接管路压降与热漏未建模，所以相邻设备接口的重合属于模型定义。"
            )
            cycle_report_left, cycle_report_right = st.columns(2)
            cycle_report_left.plotly_chart(
                cycle_point_detail_figure(
                    result.time_series,
                    units,
                    view="whole_system",
                    parameter="temperature",
                ),
                width="stretch",
            )
            cycle_report_right.plotly_chart(
                cycle_point_detail_figure(
                    result.time_series,
                    units,
                    view="whole_system",
                    parameter="enthalpy",
                ),
                width="stretch",
            )
            st.plotly_chart(
                refrigerant_flow_quality_figure(result.time_series, units),
                width="stretch",
            )
            st.caption(
                "点位为集总模型与 CoolProp 重建结果；压缩机无流量阶段的吸排气曲线留空，"
                "不能作为现场传感器读数或厂家性能曲线。"
            )

    if len(batch.runs) > 1:
        st.markdown("#### 批次内工况对比明细")
        st.dataframe(
            display_comparison_table(batch.comparison, units),
            width="stretch",
            hide_index=True,
        )

    if result.events:
        with st.expander("事件证据"):
            events = pd.DataFrame([asdict(item) for item in result.events])
            events["time_s"] = units.time_from_s(events["time_s"])
            events = events.rename(columns={"time_s": f"时间/{units.time}"})
            st.dataframe(events, width="stretch", hide_index=True)

    st.subheader("范围、数据与指标定义")
    st.caption(
        f"数据来源：最近一次 {SCENARIO_NAMES[batch.scenario_id]} 仿真批次，工况“{label}”；"
        "所有报告数值由保存的时序、事件和诊断重新计算。"
    )
    st.dataframe(
        pd.DataFrame(report.metric_definitions),
        width="stretch",
        hide_index=True,
    )

    st.subheader("模型与求解方法")
    st.markdown("\n".join(f"- {item}" for item in report.methods))
    st.subheader("限制、不确定性与稳健性")
    st.markdown("\n".join(f"- {item}" for item in report.limitations))
    st.subheader("建议的下一步")
    st.markdown("\n".join(f"- {item}" for item in report.recommendations))
    st.subheader("待回答问题")
    st.markdown("\n".join(f"- {item}" for item in report.open_questions))
    st.download_button(
        "下载本工况解读报告（Markdown）",
        data=report.to_markdown().encode("utf-8"),
        file_name=f"liquid_cooling_report_{batch.scenario_id.value}.md",
        mime="text/markdown",
        type="primary",
    )
    st.caption(DISCLAIMER)


_LEVEL_BADGE = {
    "within": ("green", ":material/check_circle:"),
    "attention": ("orange", ":material/warning:"),
    "risk": ("red", ":material/error:"),
    "incomplete": ("yellow", ":material/pending:"),
    "unassessed": ("gray", ":material/help:"),
}


def _dashboard_snapshot(config: SimulationConfig) -> tuple[OverviewSnapshot, SimulationConfig]:
    stored_batch = st.session_state.get("last_batch")
    batch = stored_batch if isinstance(stored_batch, ScenarioBatchResult) else None
    snapshot_config = config
    if batch is not None:
        archived = _batch_base_config(batch)
        if archived is not None:
            snapshot_config = archived
    selected_label = st.session_state.get("last_selected_case")
    if batch is None or selected_label not in batch.runs:
        selected_label = None
    snapshot = build_overview_snapshot(
        snapshot_config,
        batch,
        selected_label=selected_label,
        selected_scenario_id=_selected_scenario_id(),
        display_units=_session_display_units(),
    )
    return snapshot, snapshot_config


def _run_from_toolbar(config: SimulationConfig) -> None:
    scenario_id = _selected_scenario_id()
    with st.spinner("正在执行分段刚性积分与离散控制……"):
        batch = _run_batch(config, scenario_id)
    st.session_state.last_batch = batch
    st.session_state.last_batch_config_json = config.model_dump_json()
    _record_batch_identity(config, scenario_id)
    st.rerun()


def _render_topbar(config: SimulationConfig) -> None:
    batch = st.session_state.get("last_batch")
    metadata_record = st.session_state.get("last_batch_metadata", {})
    batch_id = metadata_record.get("run_id", "未运行")
    version = _package_version("liquid-cooling-dynamic-sim", "0.1.0")
    with st.container(key="dashboard_topbar"):
        version_col, spacer, batch_col, export_col, run_col, settings_col = st.columns(
            [1.15, 4.3, 1.75, 1.35, 1.2, 0.45],
            vertical_alignment="center",
        )
        with version_col:
            st.badge(f"研发版  v{version}", color="gray")
        with spacer:
            st.caption("控制导向 · 混合动态模型")
        with batch_col:
            st.markdown(f"<span class='lc-batch-id'>批次ID：{escape(str(batch_id))}</span>", unsafe_allow_html=True)
        with export_col:
            with st.popover(
                "导出报告",
                icon=":material/file_export:",
                width="stretch",
            ):
                matched = match_preset(config)
                stem = matched.id.value if matched is not None else "custom"
                st.download_button(
                    "导出配置 JSON",
                    data=config.model_dump_json(indent=2).encode("utf-8"),
                    file_name=f"liquid_cooling_{stem}_config_v1.json",
                    mime="application/json",
                    width="stretch",
                )
                if batch is None:
                    st.caption("运行后可导出完整结果 ZIP。")
                else:
                    archive_config = _batch_base_config(batch)
                    if archive_config is None:
                        st.warning("最近批次缺少复现配置，请重新运行后导出。")
                    else:
                        archive = build_result_archive(
                            archive_config,
                            batch,
                            batch_metadata=metadata_record,
                        )
                        st.download_button(
                            "完整结果 ZIP",
                            data=archive,
                            file_name=f"liquid_cooling_{batch.scenario_id.value}.zip",
                            mime="application/zip",
                            width="stretch",
                        )
                st.caption("解读报告可在左侧“报告与导出”页面生成。")
        with run_col:
            if st.button(
                "运行仿真",
                key="toolbar_run_simulation",
                type="primary",
                icon=":material/play_circle:",
                disabled=not config.protection.enabled,
                width="stretch",
                help=(
                    "保护禁用时请到场景页明确确认风险后运行。"
                    if not config.protection.enabled
                    else "运行当前选中的场景"
                ),
            ):
                _run_from_toolbar(config)
        with settings_col:
            st.button(
                "设置",
                key="toolbar_settings",
                icon=":material/settings:",
                on_click=_set_dashboard_route,
                args=("基础参数",),
                width="stretch",
                help="打开系统配置",
            )


def _sidebar_nav_button(label: str, route: str, icon: str, current_route: str) -> None:
    st.button(
        label,
        key=f"nav_{route}",
        icon=icon,
        type="primary" if current_route == route else "tertiary",
        on_click=_set_dashboard_route,
        args=(route,),
        width="stretch",
    )


def _render_config_transfer(config: SimulationConfig) -> None:
    uploaded = st.file_uploader("导入配置 JSON", type=["json"])
    if uploaded is not None and st.button("应用导入配置", width="stretch"):
        try:
            imported = SimulationConfig.model_validate_json(
                uploaded.getvalue().decode("utf-8")
            )
        except (UnicodeDecodeError, ValidationError, ValueError) as exc:
            st.error(f"导入失败：{exc}")
        else:
            imported_preset = match_preset(imported)
            if imported_preset is not None:
                st.session_state[_PRESET_SELECTOR_KEY] = imported_preset.id.value
            st.session_state.pop(_PARAMETER_APPLY_FEEDBACK_KEY, None)
            st.session_state[_IMPORT_CONFIG_FEEDBACK_KEY] = (
                "判定：配置校验通过并已导入。"
                + (
                    f"完整匹配 {imported_preset.label}。"
                    if imported_preset is not None
                    else "当前识别为自定义配置。"
                )
            )
            _store_config(imported)
            st.rerun()
    import_feedback = st.session_state.pop(_IMPORT_CONFIG_FEEDBACK_KEY, None)
    if import_feedback:
        st.success(import_feedback)


def _render_sidebar(
    config: SimulationConfig,
    snapshot: OverviewSnapshot,
    current_route: str,
    *,
    status_config: SimulationConfig | None = None,
) -> None:
    # Navigation and configuration transfer follow the editable form config,
    # while every value labelled as a run status must follow the archived
    # configuration that produced the displayed batch.
    status_config = status_config or config
    with st.sidebar.container(key="sidebar_brand"):
        st.markdown("## :material/ac_unit: 液冷系统动态仿真网页工具")
    with st.sidebar.container(key="dashboard_nav"):
        _sidebar_nav_button("概览", _OVERVIEW_ROUTE, ":material/dashboard:", current_route)
        with st.expander(
            "系统配置",
            expanded=current_route in {"基础参数", "控制参数"},
            icon=":material/account_tree:",
        ):
            _sidebar_nav_button(
                "整机参数", "基础参数", ":material/tune:", current_route
            )
            with st.expander("配置导入/导出", icon=":material/upload_file:"):
                _render_config_transfer(config)
        _sidebar_nav_button(
            "控制参数", "控制参数", ":material/speed:", current_route
        )
        _sidebar_nav_button(
            "场景选择",
            "六场景动态仿真",
            ":material/science:",
            current_route,
        )
        with st.expander(
            "运行与结果",
            expanded=(
                current_route == _OVERVIEW_ROUTE
                or current_route in _SCENARIO_RESULT_ROUTES
                or current_route in _DIAGNOSTIC_ROUTES
            ),
            icon=":material/monitoring:",
        ):
            for label, icon in (
                ("时序曲线", ":material/show_chart:"),
                ("云图总览", ":material/grid_view:"),
                ("点位数据", ":material/data_object:"),
                ("事件日志", ":material/event_note:"),
                ("诊断信息", ":material/troubleshoot:"),
            ):
                _sidebar_nav_button(label, label, icon, current_route)
        _sidebar_nav_button(
            "报告与导出",
            "解读报告",
            ":material/description:",
            current_route,
        )

    with st.sidebar.container(border=True, key="sidebar_run_status"):
        st.markdown("##### 运行状态")
        color, icon = _LEVEL_BADGE[snapshot.run_status.level]
        st.badge(snapshot.run_status.label, color=color, icon=icon)
        status_rows = (
            ("求解器", snapshot.run_status.solver),
            ("精度档", snapshot.fields[-1].display_value),
            ("仿真时长", f"{snapshot.run_status.requested_duration_s:g} s"),
            ("控制周期", f"{status_config.controller.control_period_s:g} s"),
            (
                "当前时间",
                (
                    f"{snapshot.run_status.latest_time_s:g} s"
                    if snapshot.run_status.latest_time_s is not None
                    else "--"
                ),
            ),
        )
        for label, value in status_rows:
            st.markdown(
                "<div class='lc-sidebar-row'>"
                f"<span>{escape(label)}</span><strong>{escape(str(value))}</strong>"
                "</div>",
                unsafe_allow_html=True,
            )

    with st.sidebar.container(border=True, key="sidebar_protection_status"):
        st.markdown("##### :material/shield: 保护状态")
        if status_config.protection.enabled:
            st.success("全部保护已启用", icon=":material/verified_user:")
        else:
            st.error("最终保护否决已禁用", icon=":material/gpp_bad:")


def _overview_summary_html(snapshot: OverviewSnapshot) -> str:
    items = []
    for field in snapshot.fields:
        unit = f" <small>{escape(field.unit)}</small>" if field.unit else ""
        items.append(
            f"<section class='lc-overview-item' aria-label='{escape(field.label)}'>"
            f"<div class='lc-overview-label'>{escape(field.label)}</div>"
            f"<div class='lc-overview-value' title='{escape(str(field.raw_value))}'>"
            f"{escape(field.display_value)}{unit}</div>"
            f"<div class='lc-overview-detail'>{escape(field.detail)}</div>"
            "</section>"
        )
    return "<div class='lc-overview-grid'>" + "".join(items) + "</div>"


def _render_protection_card(snapshot: OverviewSnapshot) -> None:
    st.markdown("#### 保护状态")
    for item in snapshot.protections:
        with st.container(
            key=f"protection_row_{item.key}",
            horizontal=True,
            horizontal_alignment="distribute",
            vertical_alignment="center",
        ):
            st.caption(item.label)
            color, icon = _LEVEL_BADGE[item.level]
            st.badge(item.status, color=color, icon=icon, help=item.detail or None)
    st.divider()
    st.caption("最终结论")
    color, icon = _LEVEL_BADGE[snapshot.run_status.level]
    st.badge(
        snapshot.run_status.conclusion,
        color=color,
        icon=icon,
        help="仅为当前仿真证据判定，不是安全认证。",
    )


def _render_overview_page(
    config: SimulationConfig,
    snapshot: OverviewSnapshot,
    snapshot_config: SimulationConfig,
) -> None:
    with st.container(key="overview_heading"):
        st.header("概览")
    st.markdown(_overview_summary_html(snapshot), unsafe_allow_html=True)
    if _batch_uses_older_config(config):
        st.warning("当前表单参数已修改；概览中的结果仍来自最近一次仿真批次，不会自动重算。")

    batch = st.session_state.get("last_batch")
    result = (
        batch.runs.get(snapshot.result_label)
        if batch is not None and snapshot.result_label is not None
        else None
    )
    effective_config = snapshot_config
    if batch is not None and snapshot.result_label is not None:
        spec = batch.specs.get(snapshot.result_label)
        if spec is not None:
            effective_config = build_effective_config(snapshot_config, spec)

    middle = st.container(key="overview_middle").columns(
        [1.58, 1.0, 0.94], gap="small", vertical_alignment="top"
    )
    with middle[0]:
        with st.container(border=True, key="overview_architecture"):
            st.markdown("#### 系统结构与控制层级")
            architecture = system_architecture_figure(effective_config)
            architecture.update_layout(height=300)
            st.plotly_chart(
                architecture,
                config={"displayModeBar": False, "responsive": True},
                width="stretch",
            )
    with middle[1]:
        with st.container(border=True, key="overview_key_status"):
            st.markdown("#### 关键状态（最近保存样本）")
            status_frame = pd.DataFrame(
                {
                    "参数": [item.label for item in snapshot.key_statuses],
                    "当前值": [
                        (
                            f"{item.display_value} {item.unit}".strip()
                            if item.display_value != "--"
                            else "--"
                        )
                        for item in snapshot.key_statuses
                    ],
                    "最近趋势": [list(item.trend) for item in snapshot.key_statuses],
                }
            )
            st.dataframe(
                status_frame,
                hide_index=True,
                width="stretch",
                height=286,
                row_height=24,
                column_config={
                    "参数": st.column_config.TextColumn(width=126),
                    "当前值": st.column_config.TextColumn(width=78),
                    "最近趋势": st.column_config.LineChartColumn(
                        width=92, color="#1769e0"
                    ),
                },
            )
    with middle[2]:
        with st.container(border=True, key="overview_protection"):
            _render_protection_card(snapshot)

    bottom = st.container(key="overview_bottom").columns(
        [2.5, 1.0, 2.07], gap="small", vertical_alignment="top"
    )
    with bottom[0]:
        with st.container(border=True, key="overview_key_curve"):
            st.markdown("#### 关键曲线（主要变量）")
            frame = result.time_series if result is not None else pd.DataFrame()
            key_curve = overview_key_curve_figure(
                frame,
                effective_config,
                _session_display_units(),
            )
            key_curve.update_layout(height=282)
            st.plotly_chart(
                key_curve,
                config={
                    "displayModeBar": True,
                    "displaylogo": False,
                    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
                    "responsive": True,
                },
                width="stretch",
            )
            if not snapshot.has_result:
                st.caption(snapshot.empty_message)
    with bottom[1]:
        with st.container(border=True, key="overview_kpi"):
            st.markdown("#### 五维 KPI")
            for item in snapshot.kpis:
                with st.container(border=True, key=f"overview_kpi_{item.key}"):
                    st.metric(
                        item.label,
                        (
                            f"{item.display_value} {item.unit}".strip()
                            if item.display_value != "--"
                            else "--"
                        ),
                    )
    with bottom[2]:
        with st.container(border=True, key="overview_refrigerant_loop"):
            header_col, selector_col = st.columns([1.8, 1.0], vertical_alignment="center")
            with header_col:
                st.markdown("#### 冷媒回路云图（当前）")
            with selector_col:
                variable = st.selectbox(
                    "显示变量",
                    options=("pressure", "temperature"),
                    format_func=lambda value: {
                        "pressure": "压力",
                        "temperature": "温度",
                    }[value],
                    key="overview_loop_variable",
                    label_visibility="collapsed",
                )
            if result is None:
                st.info("尚无结果：运行仿真后显示实际末端点位状态。")
            else:
                try:
                    figure = refrigerant_loop_snapshot_figure(
                        result.time_series,
                        _session_display_units(),
                        variable=variable,
                    )
                except ValueError as exc:
                    st.warning(str(exc))
                else:
                    # The builder reserves separate title, point-label and
                    # color-scale bands.  Do not compress it back to the old
                    # 300 px card height or those regions overlap again.
                    figure.update_layout(height=410)
                    st.plotly_chart(
                        figure,
                        config={"displayModeBar": False, "responsive": True},
                        width="stretch",
                    )


def _render_footer() -> None:
    app_version = _package_version("liquid-cooling-dynamic-sim", "0.1.0")
    streamlit_version = _package_version("streamlit")
    python_version = platform.python_version()
    st.markdown(
        "<footer class='lc-footer'>"
        "<span>"
        f"软件版本：{escape(app_version)} &nbsp;|&nbsp; 说明书版本：Rev 1.0 "
        f"&nbsp;|&nbsp; Python {escape(python_version)} &nbsp;|&nbsp; Streamlit {escape(streamlit_version)}"
        "</span>"
        f"<span>{escape(DISCLAIMER)}</span>"
        "</footer>",
        unsafe_allow_html=True,
    )


# Keep the historic automation contract available to AppTest and keyboard users.
# The visible desktop navigation uses real buttons and writes ``dashboard_route``.
with st.container(key="legacy_app_contract"):
    st.title("液冷系统控制导向动态仿真原型")
    st.warning(DISCLAIMER)

config = _current_config()
st.sidebar.radio(
    "页面",
    _LEGACY_PAGE_OPTIONS,
    key=COMPATIBILITY_RADIO_KEY,
    on_change=_sync_compatibility_route,
)
page = st.session_state.get(_DASHBOARD_ROUTE_KEY, _OVERVIEW_ROUTE)

_render_topbar(config)
snapshot, snapshot_config = _dashboard_snapshot(config)
_render_sidebar(config, snapshot, page, status_config=snapshot_config)

if not config.protection.enabled:
    st.error(
        "全局安全状态：最终保护否决已禁用。所有页面与导出结果仅用于仿真风险分析，"
        "不得据此绕过真实机组的流量、防冻或高低压保护。"
    )

if page == _OVERVIEW_ROUTE:
    _render_overview_page(config, snapshot, snapshot_config)
    # Transitional compatibility: older automated configuration checks still
    # exercise the original form on the default route.  It remains functional
    # but is visually clipped; the visible form is reached from 系统配置.
    with st.container(key="overview_compat_parameter_page"):
        _parameter_page(config)
elif page in {"基础参数", "控制参数"}:
    _parameter_page(config)
elif page == "六场景动态仿真":
    _scenario_page(config)
elif page in {"时序曲线", "云图总览", "点位数据"}:
    _result_view_page(config, page)
elif page == "求解诊断":
    _diagnostics_page(config, _session_display_units())
elif page == "事件日志":
    _diagnostics_page(
        config,
        _session_display_units(),
        view="events",
        heading=page,
    )
elif page == "诊断信息":
    _diagnostics_page(
        config,
        _session_display_units(),
        view="diagnostics",
        heading=page,
    )
elif page == "解读报告":
    _report_page(config)
else:
    st.session_state[_DASHBOARD_ROUTE_KEY] = _OVERVIEW_ROUTE
    _render_overview_page(config, snapshot, snapshot_config)

_render_footer()
