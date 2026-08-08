"""Streamlit entry point for the liquid-cooling transient simulator."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from html import escape
from importlib import metadata
from math import isfinite
import platform
from uuid import uuid4

import pandas as pd
import streamlit as st
from pydantic import ValidationError

from liquid_cooling_sim.analysis_charts import (
    COMPARISON_METRIC_LABELS,
    batch_case_comparison_figure,
    cycle_ph_figure,
    instantaneous_energy_flow_figure,
    protection_margin_heatmap_figure,
)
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
    two_stage_compression_figure,
    zone_inventory_figure,
)
from liquid_cooling_sim.config import (
    RefrigerationCycleMode,
    ScenarioId,
    SimulationConfig,
    default_config,
)
from liquid_cooling_sim.dashboard import (
    OverviewSnapshot,
    build_equivalent_cycle_status,
    build_overview_snapshot,
    is_system_equivalent_cycle_frame,
)
from liquid_cooling_sim.dashboard_charts import (
    overview_key_curve_figure,
    refrigerant_loop_snapshot_figure,
    system_equivalent_cycle_state_figure,
    system_equivalent_energy_cloud_figure,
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
from liquid_cooling_sim.refrigerant_catalog import (
    CASCADE_PAIR_TEMPLATES,
    RefrigerantRole,
    refrigerant_candidate,
    refrigerant_candidates,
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
SOFTWARE_NAME = "霜衡液冷系统瞬态仿真与控制分析软件"
SOFTWARE_VERSION = "V1.0"
_COOLANT_CONFIRMATION_KEY = "coolant_metadata_confirmed"
_COOLANT_CONFIRMATION_RESET_KEY = "_reset_coolant_metadata_confirmed"
_PARAMETER_APPLY_FEEDBACK_KEY = "_parameter_apply_feedback"
_IMPORT_CONFIG_FEEDBACK_KEY = "_import_config_feedback"
_PRESET_SELECTOR_KEY = "_whole_system_preset_selector"
_LAST_LOADED_PRESET_KEY = "_last_loaded_whole_system_preset"

_CYCLE_MODE_LABELS = {
    RefrigerationCycleMode.SINGLE_STAGE: "单级压缩",
    RefrigerationCycleMode.PARALLEL_DUAL_CIRCUIT: "双独立回路并联",
    RefrigerationCycleMode.TWO_STAGE_COMPRESSION: "双级压缩（中间冷却）",
    RefrigerationCycleMode.ECONOMIZED_VAPOR_INJECTION: "经济器喷气增焓",
    RefrigerationCycleMode.CASCADE: "复叠式双回路",
    RefrigerationCycleMode.AUTO_CASCADE: "自复叠（组分分离）",
    RefrigerationCycleMode.TRANSCRITICAL_CO2: "R744 跨临界",
}

_CYCLE_MODE_CAPABILITY = {
    RefrigerationCycleMode.SINGLE_STAGE: ("可运行（完整集总）", "完整集总瞬态"),
    RefrigerationCycleMode.PARALLEL_DUAL_CIRCUIT: (
        "可运行（系统级等效）",
        "液侧/控制/保护/热量趋势；各回路冷媒状态不是真实解",
    ),
    RefrigerationCycleMode.TWO_STAGE_COMPRESSION: (
        "可运行（集总双级动态）",
        "集总双级；有限中间库存与两级独立调速",
    ),
    RefrigerationCycleMode.ECONOMIZED_VAPOR_INJECTION: (
        "可运行（系统级等效）",
        "液侧/控制/保护/热量趋势；喷气支路冷媒状态不是真实解",
    ),
    RefrigerationCycleMode.CASCADE: (
        "可运行（系统级等效）",
        "液侧/控制/保护/热量趋势；LT/HT 冷媒状态不是真实解",
    ),
    RefrigerationCycleMode.AUTO_CASCADE: (
        "可运行（系统级等效）",
        "液侧/控制/保护/热量趋势；局部组成与冷媒点位不是真实解",
    ),
    RefrigerationCycleMode.TRANSCRITICAL_CO2: (
        "可运行（系统级等效）",
        "R744 亚临界参考包络；喷射器开启时条件不支持",
    ),
}

_SYSTEM_EQUIVALENT_CYCLE_MODES = {
    RefrigerationCycleMode.PARALLEL_DUAL_CIRCUIT,
    RefrigerationCycleMode.ECONOMIZED_VAPOR_INJECTION,
    RefrigerationCycleMode.CASCADE,
    RefrigerationCycleMode.AUTO_CASCADE,
    RefrigerationCycleMode.TRANSCRITICAL_CO2,
}


def _cycle_run_block_reason(config: SimulationConfig) -> str | None:
    """Return the explicit UI gate for a cycle that cannot be run as configured."""

    if (
        config.cycle.mode == RefrigerationCycleMode.TRANSCRITICAL_CO2
        and config.cycle.transcritical_co2.ejector_enabled
    ):
        return (
            "R744 喷射器开启条件暂不支持：当前系统级等效层不包含喷射器引射、"
            "混合与分离守恒。请关闭喷射器后运行。"
        )
    if not config.cycle.can_run_transient:
        return "当前循环模式尚未接入可运行的瞬态求解层。"
    return None


def _scenario_specs_require_risk_confirmation(
    config: SimulationConfig,
    specs: list[ScenarioSpec],
) -> bool:
    return (not config.protection.enabled) or any(
        spec.protection_enabled is False for spec in specs
    )


def _resolve_preset_selector_id(
    *,
    matched_id: str | None,
    last_loaded_id: object,
    available_ids: set[str],
) -> str:
    """Choose a selector value after Streamlit cleaned the widget state."""

    if matched_id in available_ids:
        return matched_id
    if isinstance(last_loaded_id, str) and last_loaded_id in available_ids:
        return last_loaded_id
    return PresetId.DEFAULT_R134A_MEG40.value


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
_CYCLE_MODE_DRAFT_KEY = "cycle_mode_draft"
_CYCLE_MODE_DRAFT_RESET_KEY = "cycle_mode_draft_reset"
_BATCH_CHECKPOINT_KEY = "_batch_checkpoint"
_PREVIOUS_BATCH_ARCHIVE_KEY = "_previous_batch_archive"
_OVERVIEW_ROUTE = "概览"
_LEGACY_PAGE_OPTIONS = ["基础参数", "六场景动态仿真", "求解诊断", "解读报告"]
_SCENARIO_RESULT_ROUTES = {
    "六场景动态仿真",
    "时序曲线",
    "云图总览",
    "点位数据",
    "分析工作台",
}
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
    page_title=SOFTWARE_NAME,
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
    # The cycle selector lives outside the parameter form so its specialized
    # fields can update immediately.  A committed/imported preset must reset
    # that draft to the newly stored value on the next render.
    st.session_state[_CYCLE_MODE_DRAFT_RESET_KEY] = True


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


def _record_batch_identity(
    config: SimulationConfig,
    batch: ScenarioBatchResult,
) -> None:
    st.session_state.last_batch_metadata = {
        "run_id": uuid4().hex[:12],
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "scenario_id": batch.scenario_id.value,
        "config_short_hash": _config_short_hash(config),
    }


def _last_batch_metadata_record() -> dict:
    metadata_record = st.session_state.get("last_batch_metadata")
    return metadata_record if isinstance(metadata_record, dict) else {}


def _render_batch_identity(batch: ScenarioBatchResult, config: SimulationConfig) -> None:
    metadata = _last_batch_metadata_record()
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
        with st.container(key="result_unit_controls"):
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
    matched_id = matched.id.value if matched is not None else None
    resolved_id = _resolve_preset_selector_id(
        matched_id=matched_id,
        last_loaded_id=st.session_state.get(_LAST_LOADED_PRESET_KEY),
        available_ids=set(by_id),
    )
    if matched_id is not None:
        st.session_state[_LAST_LOADED_PRESET_KEY] = matched_id
    elif st.session_state.get(_LAST_LOADED_PRESET_KEY) not in by_id:
        st.session_state[_LAST_LOADED_PRESET_KEY] = resolved_id
    if (
        _PRESET_SELECTOR_KEY not in st.session_state
        or st.session_state[_PRESET_SELECTOR_KEY] not in by_id
    ):
        st.session_state[_PRESET_SELECTOR_KEY] = resolved_id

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
        st.session_state[_LAST_LOADED_PRESET_KEY] = selected.id.value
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
        config = SimulationConfig.model_validate_json(config_json)
    except (ValidationError, ValueError):
        return None
    expected_specs = build_scenario_specs(config, batch.scenario_id)
    candidate = {
        "batch": batch,
        "completed_cases": len(batch.runs),
        "total_cases": len(expected_specs),
    }
    if (
        len(batch.runs) != len(expected_specs)
        or not _checkpoint_is_structurally_valid(candidate, batch.scenario_id)
        or not _checkpoint_matches_current_specs(candidate, expected_specs)
    ):
        return None
    return config


def _checkpoint_is_structurally_valid(
    checkpoint: object,
    scenario_id: ScenarioId,
) -> bool:
    if not isinstance(checkpoint, dict):
        return False
    batch = checkpoint.get("batch")
    completed_cases = checkpoint.get("completed_cases")
    total_cases = checkpoint.get("total_cases")
    return not (
        not isinstance(batch, ScenarioBatchResult)
        or not isinstance(completed_cases, int)
        or not isinstance(total_cases, int)
        or completed_cases < 0
        or total_cases <= 0
        or completed_cases > total_cases
        or batch.scenario_id != scenario_id
        or len(batch.runs) != completed_cases
        or len(batch.specs) != completed_cases
        or len(batch.comparison) != completed_cases
        or set(batch.runs) != set(batch.specs)
    )


def _matching_batch_checkpoint(
    config: SimulationConfig,
    scenario_id: ScenarioId,
) -> dict | None:
    checkpoint = st.session_state.get(_BATCH_CHECKPOINT_KEY)
    if not isinstance(checkpoint, dict):
        return None
    if checkpoint.get("scenario_id") != scenario_id.value:
        return None
    if checkpoint.get("config_json") != config.model_dump_json():
        return None
    if not _checkpoint_is_structurally_valid(checkpoint, scenario_id):
        return None
    return checkpoint


def _checkpoint_matches_current_specs(
    checkpoint: dict,
    specs: list[ScenarioSpec],
) -> bool:
    batch = checkpoint["batch"]
    completed_cases = checkpoint["completed_cases"]
    labels = [spec.label or scenario_display_name(spec.id) for spec in specs]
    if (
        not specs
        or checkpoint["total_cases"] != len(specs)
        or completed_cases > len(specs)
        or list(batch.runs) != labels[:completed_cases]
    ):
        return False
    for label, current_spec in zip(
        labels[:completed_cases],
        specs[:completed_cases],
        strict=True,
    ):
        archived_spec = batch.specs.get(label)
        if (
            archived_spec is None
            or archived_spec.model_dump(mode="json")
            != current_spec.model_dump(mode="json")
        ):
            return False
    return True


def _validated_checkpoint_context(
    checkpoint: object,
) -> tuple[SimulationConfig, ScenarioId] | None:
    if not isinstance(checkpoint, dict):
        return None
    config_json = checkpoint.get("config_json")
    try:
        scenario_id = ScenarioId(checkpoint.get("scenario_id"))
        checkpoint_config = SimulationConfig.model_validate_json(config_json)
    except (TypeError, ValidationError, ValueError):
        return None
    if not _checkpoint_is_structurally_valid(checkpoint, scenario_id):
        return None
    specs = build_scenario_specs(checkpoint_config, scenario_id)
    if not _checkpoint_matches_current_specs(checkpoint, specs):
        return None
    return checkpoint_config, scenario_id


def _validated_previous_batch_archive(
    archive: object,
) -> tuple[ScenarioBatchResult, str, dict] | None:
    if not isinstance(archive, dict):
        return None
    batch = archive.get("batch")
    config_json = archive.get("config_json")
    metadata_record = archive.get("metadata")
    if (
        not isinstance(batch, ScenarioBatchResult)
        or not isinstance(config_json, str)
        or not isinstance(metadata_record, dict)
    ):
        return None
    try:
        archive_config = SimulationConfig.model_validate_json(config_json)
    except (ValidationError, ValueError):
        return None
    specs = build_scenario_specs(archive_config, batch.scenario_id)
    candidate = {
        "batch": batch,
        "completed_cases": len(batch.runs),
        "total_cases": len(specs),
    }
    if (
        not _checkpoint_is_structurally_valid(candidate, batch.scenario_id)
        or len(batch.runs) != len(specs)
        or not _checkpoint_matches_current_specs(candidate, specs)
    ):
        return None
    metadata_scenario = metadata_record.get("scenario_id")
    metadata_hash = metadata_record.get("config_short_hash")
    if (
        metadata_scenario is not None
        and metadata_scenario != batch.scenario_id.value
    ) or (
        metadata_hash is not None
        and metadata_hash != _config_short_hash(archive_config)
    ):
        return None
    return batch, config_json, dict(metadata_record)


def _load_checkpoint_context(config_json: str, scenario_value: str) -> None:
    try:
        checkpoint_config = SimulationConfig.model_validate_json(config_json)
        scenario_id = ScenarioId(scenario_value)
    except (ValidationError, ValueError):
        return
    if isinstance(st.session_state.get("last_batch"), ScenarioBatchResult):
        _archive_current_batch_before_run()
    _store_config(checkpoint_config)
    st.session_state.selected_scenario_id = scenario_id
    st.session_state["_selected_scenario_id_widget"] = scenario_id
    st.session_state.pop("_previous_batch_display_active", None)


def _discard_batch_checkpoint() -> None:
    st.session_state.pop(_BATCH_CHECKPOINT_KEY, None)
    st.session_state.pop("_previous_batch_display_active", None)


def _discard_previous_batch_archive() -> None:
    st.session_state.pop(_PREVIOUS_BATCH_ARCHIVE_KEY, None)


def _store_batch_checkpoint(
    config: SimulationConfig,
    scenario_id: ScenarioId,
    batch: ScenarioBatchResult,
    *,
    total_cases: int,
) -> None:
    st.session_state[_BATCH_CHECKPOINT_KEY] = {
        "scenario_id": scenario_id.value,
        "config_json": config.model_dump_json(),
        "completed_cases": len(batch.runs),
        "total_cases": total_cases,
        "batch": batch,
    }


def _archive_current_batch_before_run() -> None:
    batch = st.session_state.get("last_batch")
    if isinstance(batch, ScenarioBatchResult):
        st.session_state[_PREVIOUS_BATCH_ARCHIVE_KEY] = {
            "batch": batch,
            "config_json": st.session_state.get("last_batch_config_json"),
            "metadata": dict(_last_batch_metadata_record()),
        }
    st.session_state.last_batch = None
    st.session_state.pop("last_batch_config_json", None)
    st.session_state.last_batch_metadata = {}
    st.session_state.pop("last_selected_case", None)


def _commit_completed_batch(
    config: SimulationConfig,
    scenario_id: ScenarioId,
    batch: ScenarioBatchResult,
) -> None:
    specs = build_scenario_specs(config, scenario_id)
    candidate = {
        "batch": batch,
        "completed_cases": len(batch.runs),
        "total_cases": len(specs),
    }
    if (
        batch.scenario_id != scenario_id
        or not _checkpoint_is_structurally_valid(candidate, scenario_id)
        or len(batch.runs) != len(specs)
        or not _checkpoint_matches_current_specs(candidate, specs)
    ):
        raise ValueError(
            "拒绝提交批次：结果工况、场景归属或当前场景矩阵不一致。"
        )
    st.session_state.last_batch = batch
    st.session_state.last_batch_config_json = config.model_dump_json()
    st.session_state.pop(_BATCH_CHECKPOINT_KEY, None)
    st.session_state.pop(_PREVIOUS_BATCH_ARCHIVE_KEY, None)
    st.session_state.pop("_previous_batch_display_active", None)
    _record_batch_identity(config, batch)


def _restore_previous_batch() -> bool:
    archive = st.session_state.get(_PREVIOUS_BATCH_ARCHIVE_KEY)
    validated = _validated_previous_batch_archive(archive)
    if validated is None:
        return False
    batch, config_json, metadata_record = validated
    archive_config = SimulationConfig.model_validate_json(config_json)
    _store_config(archive_config)
    st.session_state.selected_scenario_id = batch.scenario_id
    st.session_state["_selected_scenario_id_widget"] = batch.scenario_id
    st.session_state.last_batch = batch
    st.session_state.last_batch_config_json = config_json
    st.session_state.last_batch_metadata = dict(metadata_record)
    st.session_state.pop(_PREVIOUS_BATCH_ARCHIVE_KEY, None)
    st.session_state["_previous_batch_display_active"] = True
    return True


def _promote_complete_batch_checkpoint(config: SimulationConfig) -> bool:
    raw_checkpoint = st.session_state.get(_BATCH_CHECKPOINT_KEY)
    if not isinstance(raw_checkpoint, dict):
        return False
    try:
        scenario_id = ScenarioId(raw_checkpoint.get("scenario_id"))
    except (TypeError, ValueError):
        return False
    checkpoint = _matching_batch_checkpoint(config, scenario_id)
    specs = build_scenario_specs(config, scenario_id)
    if (
        checkpoint is None
        or checkpoint["completed_cases"] != checkpoint["total_cases"]
        or not _checkpoint_matches_current_specs(checkpoint, specs)
    ):
        return False
    _commit_completed_batch(config, scenario_id, checkpoint["batch"])
    return True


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
    if not specs:
        st.session_state.pop(_BATCH_CHECKPOINT_KEY, None)
        raise ValueError(
            f"场景 {scenario_id.value} 未生成任何工况，无法启动批量仿真。"
        )
    labels = [spec.label or scenario_display_name(spec.id) for spec in specs]
    checkpoint = _matching_batch_checkpoint(config, scenario_id)
    checkpoint_batch = checkpoint["batch"] if checkpoint is not None else None
    reusable_results: dict[str, SimulationResult] = {}
    if (
        checkpoint is not None
        and _checkpoint_matches_current_specs(checkpoint, specs)
    ):
        reusable_results = dict(checkpoint_batch.runs)
    else:
        empty_batch = ScenarioBatchResult(
            scenario_id,
            {},
            pd.DataFrame(),
            {},
        )
        _store_batch_checkpoint(
            config,
            scenario_id,
            empty_batch,
            total_cases=len(specs),
        )

    progress = st.progress(
        len(reusable_results) / len(specs),
        text=(
            f"恢复检查点 {len(reusable_results)}/{len(specs)}"
            if reusable_results
            else "准备仿真"
        ),
    )
    runs: dict[str, SimulationResult] = {}
    specs_by_label: dict[str, ScenarioSpec] = {}
    rows: list[dict[str, float | str | bool]] = []
    for index, spec in enumerate(specs, start=1):
        label = spec.label or scenario_display_name(spec.id)
        progress.progress(
            (index - 1) / len(specs),
            text=(
                f"恢复 {index}/{len(specs)}：{label}"
                if label in reusable_results
                else f"运行 {index}/{len(specs)}：{label}"
            ),
        )
        result = reusable_results.get(label)
        if result is None:
            result = _run_case_cached(
                config.model_dump_json(),
                spec.model_dump_json(),
            )
        runs[label] = result
        specs_by_label[label] = spec
        rows.append(_comparison_row(label, spec, result, config))
        checkpoint_batch = ScenarioBatchResult(
            scenario_id,
            dict(runs),
            pd.DataFrame(rows),
            dict(specs_by_label),
        )
        _store_batch_checkpoint(
            config,
            scenario_id,
            checkpoint_batch,
            total_cases=len(specs),
        )
        progress.progress(index / len(specs), text=f"已完成 {index}/{len(specs)}")
    return ScenarioBatchResult(scenario_id, runs, pd.DataFrame(rows), specs_by_label)


def _render_cloud_result_section(
    frame: pd.DataFrame,
    units: DisplayUnits,
    config: SimulationConfig,
    *,
    incomplete: bool,
) -> None:
    system_equivalent = is_system_equivalent_cycle_frame(frame)
    if system_equivalent:
        cloud_figures = [
            thermal_state_cloud_figure(frame, units, config),
            system_equivalent_energy_cloud_figure(frame, units),
            actuator_state_cloud_figure(frame, units),
            system_equivalent_cycle_state_figure(frame, units),
        ]
    else:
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
    if system_equivalent:
        st.info(
            "当前是系统级等效高级循环：云图显示液体侧、执行器和整机能量总量；"
            "该架构真实压力点位、过热/过冷、经验冷媒区段与局部库存未求解，"
            "因此不会绘制为空白压力云图，也不会使用 reference_* 诊断值代替。"
        )
    cloud_left, cloud_right = st.columns(2)
    cloud_left.plotly_chart(
        cloud_figures[0],
        width="stretch",
        key="result_cloud_thermal_state_chart",
    )
    cloud_right.plotly_chart(
        cloud_figures[1],
        width="stretch",
        key="result_cloud_secondary_state_chart",
    )
    cloud_left.plotly_chart(
        cloud_figures[2],
        width="stretch",
        key="result_cloud_actuator_state_chart",
    )
    cloud_right.plotly_chart(
        cloud_figures[3],
        width="stretch",
        key="result_cloud_cycle_state_chart",
    )


def _render_timeseries_result_section(
    frame: pd.DataFrame,
    config: SimulationConfig,
    units: DisplayUnits,
    scenario_id: ScenarioId,
    event_time_s: float | None,
    *,
    incomplete: bool,
) -> None:
    system_equivalent = is_system_equivalent_cycle_frame(frame)
    if system_equivalent:
        figures = [
            temperature_figure(frame, config, units),
            system_equivalent_energy_cloud_figure(frame, units),
            flow_actuator_figure(frame, units),
            system_equivalent_cycle_state_figure(frame, units),
        ]
    else:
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
    left.plotly_chart(
        figures[0],
        width="stretch",
        key="result_timeseries_temperature_chart",
    )
    right.plotly_chart(
        figures[1],
        width="stretch",
        key="result_timeseries_secondary_chart",
    )
    left.plotly_chart(
        figures[2],
        width="stretch",
        key="result_timeseries_flow_actuator_chart",
    )
    right.plotly_chart(
        figures[3],
        width="stretch",
        key="result_timeseries_cycle_state_chart",
    )
    if scenario_id == ScenarioId.LOAD_STEP:
        st.markdown("#### 负载阶跃闭环响应证据")
        st.caption(
            "同一时间轴核对热负载、主水温 PID、独立 EEV 过热度目标、压缩机能力/转速、"
            "冷媒质量流量及热量去向。"
            "只有阶跃前基线、阶跃时压缩机在线以及投影前守恒门禁全部通过后，"
            "这些增量才可用于 IAE 和温度回带评价；持续负载能力与稳态 EEV 结论还必须通过末端新热平衡门槛。"
        )
        if system_equivalent:
            st.info(
                "高级循环系统级等效结果不发布真实冷媒质量流量；"
                "请用上方等效能量流云图和液体侧温度响应评价整机负载跟随，"
                "不要把 reference_* 冷媒流量用于所选架构的 EEV 或压缩机选型。"
            )
        elif has_load_step_response_data(frame):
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
    equivalent_status = build_equivalent_cycle_status(frame, units)
    if equivalent_status is not None:
        st.info(
            f"{equivalent_status.mode_label} 当前采用“{equivalent_status.support_label}”。"
            f"{equivalent_status.solved_scope}；{equivalent_status.unresolved_scope}。"
            "这是当前模型边界，不是求解器失败。"
        )
        st.plotly_chart(
            system_equivalent_cycle_state_figure(frame, units),
            width="stretch",
            key="result_equivalent_cycle_state_chart",
        )
        st.caption(
            "下方仅列出公开的系统级总量和架构记账量。"
            "reference_* 字段只用于复现内部参考包络诊断，不是所选高级循环的真实点位。"
        )
        quantity_rows = [
            {
                "类别": "系统已求解" if item in equivalent_status.system_quantities else "架构记账",
                "参数": item.label,
                "当前值": (
                    f"{item.display_value} {item.unit}".strip()
                    if item.display_value != "--"
                    else "--"
                ),
                "解释": item.detail,
            }
            for item in (
                *equivalent_status.system_quantities,
                *equivalent_status.architecture_quantities,
            )
        ]
        st.dataframe(pd.DataFrame(quantity_rows), width="stretch", hide_index=True)
        return
    st.caption(
        "以下为冷媒集总状态点，不是管壁温度、传感器实测值或 CFD 空间场。"
        "本版未建模连接管路的压降和热漏，因此蒸发器出口=压缩机吸气、压缩机排气=冷凝器进口、"
        "冷凝器出口=EEV 阀前、EEV 阀后=蒸发器进口；重合曲线表示同一零容积连接点，不是漏画。"
        "压缩机无冷媒流量时，吸排气及冷凝器进口曲线主动断开，避免把停机虚拟代数状态解释为实测流动状态。"
    )
    if has_cycle_point_data(frame):
        two_stage_frame = bool(
            "cycle_mode" in frame
            and frame["cycle_mode"].astype(str).eq(
                RefrigerationCycleMode.TWO_STAGE_COMPRESSION.value
            ).any()
        )
        component_options = (
            tuple(CYCLE_POINT_COMPONENT_LABELS)
            if two_stage_frame
            else ("compressor", "condenser", "evaporator", "eev")
        )
        if st.session_state.get("result_cycle_component") not in component_options:
            st.session_state["result_cycle_component"] = "compressor"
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
            component_options,
            format_func=CYCLE_POINT_COMPONENT_LABELS.get,
            disabled=cycle_view != "component",
            key="_result_cycle_component_widget",
            on_change=_store_persistent_widget,
            kwargs={
                "state_key": "result_cycle_component",
                "widget_key": "_result_cycle_component_widget",
            },
        )
        point_contract = (
            "双级模式按 P1–P6 显示一级吸排气、中冷出口/二级吸气、二级排气、冷凝出口和阀后状态；"
            "中间状态来自有限容积的动态压力/焓库存。"
            if two_stage_frame
            else "整机模块按 P1–P4 独立热力状态去重；压力按高低压侧合并，EEV 比焓按等焓节流合并。"
        )
        st.caption(
            point_contract
            + "单一部件模块只显示所选部件的有效进出口状态。"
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
        if two_stage_frame:
            st.plotly_chart(
                two_stage_compression_figure(frame, units),
                width="stretch",
                key="result_two_stage_compression_chart",
            )
            st.caption(
                "双级专属图中的中间压力由有限中间控制体的质量、能量守恒动态求得；"
                "√(P低·P高) 乘配置倍率仅作为两级转速协调目标。"
                "图中数值仍是集总模型状态，不是实际中间管路或容器传感器测量值。"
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
        system_equivalent = is_system_equivalent_cycle_frame(frame)
        freeze_margin = float(
            units.temperature_delta_from_k(frame["freeze_margin_k"].min())
        )
        metrics[0].metric(
            "最低冻结裕量",
            f"{freeze_margin:.2f} {units.temperature_delta_label}",
        )
        if system_equivalent:
            metrics[1].metric("真实最高高压", "未求解")
            metrics[2].metric("架构冷媒质量漂移", "未求解")
        else:
            high_pressure = float(
                units.pressure_from_pa(frame["high_pressure_pa"].max())
            )
            metrics[1].metric(
                "最高高压",
                f"{high_pressure:.3f} {units.pressure}",
            )
            metrics[2].metric(
                "质量漂移",
                f"{100*result.diagnostics.mass_drift_fraction:.4f} %",
            )
        metrics[3].metric(
            "系统能量残差" if system_equivalent else "能量残差",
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
    if st.session_state.pop(_CYCLE_MODE_DRAFT_RESET_KEY, False):
        st.session_state[_CYCLE_MODE_DRAFT_KEY] = config.cycle.mode.value
    if _CYCLE_MODE_DRAFT_KEY not in st.session_state:
        st.session_state[_CYCLE_MODE_DRAFT_KEY] = config.cycle.mode.value
    cycle_mode = RefrigerationCycleMode(
        st.selectbox(
            "循环模式",
            options=[mode.value for mode in RefrigerationCycleMode],
            format_func=lambda value: _CYCLE_MODE_LABELS[
                RefrigerationCycleMode(value)
            ],
            help="选择后立即展开对应参数；点击“应用并校验参数”后才写入正式配置。",
            key=_CYCLE_MODE_DRAFT_KEY,
        )
    )
    system_equivalent_mode = cycle_mode in _SYSTEM_EQUIVALENT_CYCLE_MODES
    r744_reference_taken_over = (
        cycle_mode == RefrigerationCycleMode.TRANSCRITICAL_CO2
    )
    reference_refrigerant_config = (
        load_preset(PresetId.R744_MEG40_SUBCRITICAL_PROPERTY_ONLY_V1).refrigerant
        if r744_reference_taken_over
        else config.refrigerant
    )
    st.caption(
        f"已保存：{_CYCLE_MODE_LABELS[config.cycle.mode]}；"
        "当前选择为表单草稿，提交并通过校验后生效。"
    )
    with st.expander("查看 7 种循环模型与当前求解能力"):
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "循环模式": _CYCLE_MODE_LABELS[mode],
                        "求解状态": _CYCLE_MODE_CAPABILITY[mode][0],
                        "模型边界": _CYCLE_MODE_CAPABILITY[mode][1],
                    }
                    for mode in RefrigerationCycleMode
                ]
            ),
            hide_index=True,
            width="stretch",
        )
    with st.form("parameters"):
        st.markdown("##### 制冷循环结构")
        two_stage = config.cycle.two_stage
        two_stage_intermediate_pressure_ratio = (
            two_stage.intermediate_pressure_ratio
        )
        two_stage_intercooler_effectiveness_percent = (
            two_stage.intercooler_effectiveness * 100.0
        )
        two_stage_intercooler_approach_k = two_stage.intercooler_approach_k
        two_stage_high_stage_displacement_ratio = (
            two_stage.high_stage_displacement_ratio
        )
        two_stage_low_stage_efficiency_multiplier = (
            two_stage.low_stage_efficiency_multiplier
        )
        two_stage_high_stage_efficiency_multiplier = (
            two_stage.high_stage_efficiency_multiplier
        )
        cascade = config.cycle.cascade
        cascade_low_stage_refrigerant = cascade.low_stage_refrigerant_name
        cascade_high_stage_refrigerant = cascade.high_stage_refrigerant_name
        cascade_interface_temperature_c = (
            cascade.cascade_interface_temperature_k - 273.15
        )
        cascade_approach_k = cascade.cascade_approach_k
        cascade_low_stage_charge_kg = cascade.low_stage_charge_kg
        cascade_high_stage_charge_kg = cascade.high_stage_charge_kg
        auto_cascade = config.cycle.auto_cascade
        auto_cascade_components = auto_cascade.mixture.components
        auto_cascade_mass_fractions = auto_cascade.mixture.overall_mass_fractions
        auto_cascade_fixed_composition_reference = (
            auto_cascade.fixed_composition_reference_name
        )
        auto_cascade_total_charge_kg = auto_cascade.total_charge_kg
        auto_cascade_separator_volume_l = (
            auto_cascade.phase_separator_volume_m3 * 1000.0
        )
        auto_cascade_separator_efficiency_percent = (
            auto_cascade.phase_separator_efficiency * 100.0
        )
        auto_cascade_internal_hx_ua_w_k = auto_cascade.internal_hx_ua_w_k
        auto_cascade_internal_hx_wall_capacity_kj_k = (
            auto_cascade.internal_hx_wall_capacity_j_k / 1000.0
        )
        evi = config.cycle.economized_vapor_injection
        evi_intermediate_pressure_ratio = evi.intermediate_pressure_ratio
        evi_nominal_injection_percent = evi.nominal_injection_fraction * 100.0
        evi_flash_tank_volume_l = evi.flash_tank_volume_m3 * 1000.0
        evi_economizer_ua_w_k = evi.economizer_ua_w_k
        parallel = config.cycle.parallel_dual_circuit
        parallel_circuit_count = parallel.circuit_count
        parallel_lead_lag_rotation_s = parallel.lead_lag_rotation_s
        parallel_per_circuit_charge_kg = parallel.per_circuit_charge_kg
        co2_cycle = config.cycle.transcritical_co2
        co2_high_side_pressure_mpa = (
            co2_cycle.high_side_pressure_setpoint_pa / 1.0e6
        )
        co2_gas_cooler_approach_k = co2_cycle.gas_cooler_outlet_approach_k
        co2_receiver_volume_l = co2_cycle.receiver_volume_m3 * 1000.0
        co2_ejector_enabled = co2_cycle.ejector_enabled
        if cycle_mode == RefrigerationCycleMode.SINGLE_STAGE:
            st.success(
                "完整瞬态：单冷媒、低/高压两侧库存、移动边界换热器、单台压缩机与单只 EEV。"
            )
        elif cycle_mode == RefrigerationCycleMode.TWO_STAGE_COMPRESSION:
            st.warning(
                "集总双级瞬态：有限中间控制体按质量与能量守恒积分压力/焓及库存，"
                "两级质量流和转速惯性分别计算，停机按高压→中压→低压路径均压。"
                "该模型仍不包含真实中间容器几何、闪蒸罐、喷气增焓或级间管路压降。"
            )
            ts1, ts2, ts3, ts4 = st.columns(4)
            two_stage_intermediate_pressure_ratio = ts1.number_input(
                "中间压力倍率 / ×√(P低·P高)",
                value=two_stage.intermediate_pressure_ratio,
                min_value=0.60,
                max_value=1.60,
                step=0.01,
            )
            two_stage_intercooler_effectiveness_percent = ts2.number_input(
                "中冷器有效度 / %",
                value=two_stage.intercooler_effectiveness * 100.0,
                min_value=0.0,
                max_value=100.0,
                step=1.0,
            )
            two_stage_intercooler_approach_k = ts3.number_input(
                "中冷出口过热 / ℃",
                value=two_stage.intercooler_approach_k,
                min_value=0.1,
                max_value=60.0,
                step=0.5,
            )
            two_stage_high_stage_displacement_ratio = ts4.number_input(
                "高段/低段排量比",
                value=two_stage.high_stage_displacement_ratio,
                min_value=0.05,
                max_value=3.0,
                step=0.01,
            )
            te1, te2 = st.columns(2)
            two_stage_low_stage_efficiency_multiplier = te1.number_input(
                "一级等熵效率倍率 / ×基准压缩机",
                value=two_stage.low_stage_efficiency_multiplier,
                min_value=0.50,
                max_value=1.30,
                step=0.01,
            )
            two_stage_high_stage_efficiency_multiplier = te2.number_input(
                "二级等熵效率倍率 / ×基准压缩机",
                value=two_stage.high_stage_efficiency_multiplier,
                min_value=0.50,
                max_value=1.30,
                step=0.01,
            )
        elif cycle_mode == RefrigerationCycleMode.CASCADE:
            st.warning(
                "系统级等效可运行：低温级与高温级专属参数用于架构与名义容量披露；"
                "求解器以本页下方“等效基准部件参数”计算液侧、控制、保护与热量趋势。"
                "LT/HT 独立库存、压力和点位不是本次等效求解的真实解。"
            )
            high_candidates = refrigerant_candidates(
                RefrigerantRole.CASCADE_HIGH_STAGE
            )
            low_candidates = refrigerant_candidates(
                RefrigerantRole.CASCADE_LOW_STAGE
            )
            high_labels = {item.designation: item.label for item in high_candidates}
            low_labels = {item.designation: item.label for item in low_candidates}
            high_options = [item.designation for item in high_candidates]
            low_options = [item.designation for item in low_candidates]
            if cascade.high_stage_refrigerant_name not in high_options:
                high_options.append(cascade.high_stage_refrigerant_name)
                high_labels[cascade.high_stage_refrigerant_name] = (
                    f"{cascade.high_stage_refrigerant_name}（自定义）"
                )
            if cascade.low_stage_refrigerant_name not in low_options:
                low_options.append(cascade.low_stage_refrigerant_name)
                low_labels[cascade.low_stage_refrigerant_name] = (
                    f"{cascade.low_stage_refrigerant_name}（自定义）"
                )
            cs1, cs2, cs3, cs4 = st.columns(4)
            cascade_high_stage_refrigerant = cs1.selectbox(
                "高温级冷媒候选",
                options=high_options,
                index=high_options.index(cascade.high_stage_refrigerant_name),
                format_func=lambda value: high_labels[value],
            )
            cascade_low_stage_refrigerant = cs2.selectbox(
                "低温级冷媒候选",
                options=low_options,
                index=low_options.index(cascade.low_stage_refrigerant_name),
                format_func=lambda value: low_labels[value],
            )
            cascade_interface_temperature_c = cs3.number_input(
                "复叠界面名义温度 / °C",
                value=cascade.cascade_interface_temperature_k - 273.15,
            )
            cascade_approach_k = cs4.number_input(
                "复叠换热最小端差 / ℃",
                value=cascade.cascade_approach_k,
                min_value=0.1,
                max_value=40.0,
                step=0.5,
            )
            charge1, charge2 = st.columns(2)
            cascade_high_stage_charge_kg = charge1.number_input(
                "高温级名义充注量 / kg",
                value=cascade.high_stage_charge_kg,
                min_value=0.001,
                step=0.01,
            )
            cascade_low_stage_charge_kg = charge2.number_input(
                "低温级名义充注量 / kg",
                value=cascade.low_stage_charge_kg,
                min_value=0.001,
                step=0.01,
            )
            selected_high = refrigerant_candidate(cascade_high_stage_refrigerant)
            selected_low = refrigerant_candidate(cascade_low_stage_refrigerant)
            for stage_name, selected_candidate in (
                ("高温级", selected_high),
                ("低温级", selected_low),
            ):
                if selected_candidate is not None:
                    st.caption(
                        f"{stage_name} {selected_candidate.designation} · "
                        f"{selected_candidate.kind} · 安全分类 {selected_candidate.safety_class}："
                        f"{selected_candidate.note}"
                    )
            st.info(
                "内置复叠候选模板："
                + "；".join(template.label for template in CASCADE_PAIR_TEMPLATES)
                + "。这些只是物性与架构候选，不是机组选型结论。"
            )
        elif cycle_mode == RefrigerationCycleMode.AUTO_CASCADE:
            st.warning(
                "系统级等效可运行：当前 schema_version=1 保存二元总充注组成与分离架构，"
                "并用下方等效基准回路计算液侧、控制、保护与热量趋势。真实分离器的局部液相/气相"
                "组成、逐组分库存和支路点位不是本次等效求解的真实解。"
            )
            property_candidates = refrigerant_candidates(
                RefrigerantRole.AUTO_CASCADE_PROPERTY_STUDY
            )
            property_candidate_labels = {
                candidate.designation: candidate.label
                for candidate in property_candidates
            }
            property_candidate_options: list[str | None] = [
                None,
                *(candidate.designation for candidate in property_candidates),
            ]
            saved_reference = auto_cascade.fixed_composition_reference_name
            if (
                saved_reference is not None
                and saved_reference not in property_candidate_options
            ):
                property_candidate_options.append(saved_reference)
                property_candidate_labels[saved_reference] = (
                    f"{saved_reference}（外部配置参考）"
                )
            auto_cascade_fixed_composition_reference = st.selectbox(
                "载入固定组成物性参考候选",
                options=property_candidate_options,
                index=property_candidate_options.index(saved_reference),
                format_func=lambda value: (
                    "不载入（仅保存下方二元逐组分配置）"
                    if value is None
                    else property_candidate_labels[value]
                ),
                help=(
                    "候选来自内置冷媒目录，仅保存为泡点、露点和温滑对照名称；"
                    "不会把预定义混合物错误拆成当前 schema v1 的二元组分。"
                ),
            )
            selected_property_candidate = (
                refrigerant_candidate(auto_cascade_fixed_composition_reference)
                if auto_cascade_fixed_composition_reference is not None
                else None
            )
            if selected_property_candidate is not None:
                st.caption(
                    f"已载入参考：{selected_property_candidate.label} · "
                    f"安全分类 {selected_property_candidate.safety_class}。"
                    f"{selected_property_candidate.note}"
                )
            component1, component2, fraction_col = st.columns(3)
            component_names = list(auto_cascade.mixture.components)
            while len(component_names) < 2:
                component_names.append("R23")
            first_component = component1.text_input(
                "高沸点组分",
                value=component_names[0],
            )
            second_component = component2.text_input(
                "低沸点组分",
                value=component_names[1],
            )
            first_fraction_percent = fraction_col.number_input(
                "二元总充注：高沸点组分质量分数 / %",
                value=auto_cascade.mixture.overall_mass_fractions[0] * 100.0,
                min_value=1.0,
                max_value=99.0,
                step=1.0,
            )
            auto_cascade_components = (first_component, second_component)
            auto_cascade_mass_fractions = (
                first_fraction_percent / 100.0,
                1.0 - first_fraction_percent / 100.0,
            )
            ac1, ac2, ac3, ac4 = st.columns(4)
            auto_cascade_total_charge_kg = ac1.number_input(
                "自复叠总充注量 / kg",
                value=auto_cascade.total_charge_kg,
                min_value=0.001,
            )
            auto_cascade_separator_volume_l = ac2.number_input(
                "高压分离器容积 / L",
                value=auto_cascade.phase_separator_volume_m3 * 1000.0,
                min_value=0.001,
            )
            auto_cascade_separator_efficiency_percent = ac3.number_input(
                "名义分离效率 / %",
                value=auto_cascade.phase_separator_efficiency * 100.0,
                min_value=0.0,
                max_value=100.0,
            )
            auto_cascade_internal_hx_ua_w_k = ac4.number_input(
                "内部复叠换热器 UA / W·K⁻¹",
                value=auto_cascade.internal_hx_ua_w_k,
                min_value=0.001,
            )
            auto_cascade_internal_hx_wall_capacity_kj_k = st.number_input(
                "内部复叠换热器壁面热容 / kJ·K⁻¹",
                value=auto_cascade.internal_hx_wall_capacity_j_k / 1000.0,
                min_value=0.001,
            )
            st.warning(
                "R441A/R445A 的固定总组成物性可用于泡点、露点和温滑研究，但不等于自复叠分馏仿真。"
                "自复叠仍需局部 x/y 组成、分离器液位及二元逐组分质量守恒；"
                "局部支路的安全风险也不能由总组成分类代替。"
            )
        elif cycle_mode == RefrigerationCycleMode.ECONOMIZED_VAPOR_INJECTION:
            st.warning(
                "系统级等效可运行：液侧、控制、保护与热量趋势由下方等效基准回路求解；"
                "闪蒸罐库存、第二节流阀、喷气质量/焓混合及局部冷媒点位不是本次等效求解的真实解。"
            )
            ev1, ev2, ev3, ev4 = st.columns(4)
            evi_intermediate_pressure_ratio = ev1.number_input(
                "经济器中间压力倍率",
                value=evi.intermediate_pressure_ratio,
                min_value=0.60,
                max_value=1.60,
            )
            evi_nominal_injection_percent = ev2.number_input(
                "名义喷气质量比例 / %",
                value=evi.nominal_injection_fraction * 100.0,
                min_value=0.0,
                max_value=60.0,
            )
            evi_flash_tank_volume_l = ev3.number_input(
                "闪蒸罐容积 / L",
                value=evi.flash_tank_volume_m3 * 1000.0,
                min_value=0.001,
            )
            evi_economizer_ua_w_k = ev4.number_input(
                "经济器 UA / W·K⁻¹",
                value=evi.economizer_ua_w_k,
                min_value=0.001,
            )
        elif cycle_mode == RefrigerationCycleMode.PARALLEL_DUAL_CIRCUIT:
            st.warning(
                "系统级等效可运行：共享液侧、控制、保护与总热量趋势由下方等效基准回路求解；"
                "两回路独立充注、压力库存、压缩机/EEV 分配及故障隔离状态不是本次等效求解的真实解。"
            )
            pc1, pc2, pc3 = st.columns(3)
            parallel_circuit_count = 2
            pc1.metric("独立制冷回路数量（固定）", "2")
            pc1.caption(
                "该模式语义固定为双回路；3–4 回路必须使用未来的多回路架构，"
                "旧 JSON 不会在这里被静默接受。"
            )
            parallel_lead_lag_rotation_s = pc2.number_input(
                "主从轮换周期 / s",
                value=parallel.lead_lag_rotation_s,
                min_value=0.0,
            )
            parallel_per_circuit_charge_kg = pc3.number_input(
                "单回路名义充注量 / kg",
                value=parallel.per_circuit_charge_kg,
                min_value=0.001,
            )
        else:
            st.warning(
                "系统级等效仅使用 R744 亚临界参考预设计算液侧、控制、保护与热量趋势；"
                "它不是跨临界气体冷却器、高侧压力优化或接收器库存的真实解。"
                "充注与压力/冷媒边界由参考预设接管，EEV、压缩机和换热器参数仍取本页配置。"
            )
            tc1, tc2, tc3, tc4 = st.columns(4)
            co2_high_side_pressure_mpa = tc1.number_input(
                "高侧压力设定 / MPa(a)",
                value=co2_cycle.high_side_pressure_setpoint_pa / 1.0e6,
                min_value=7.378,
                max_value=15.0,
            )
            co2_gas_cooler_approach_k = tc2.number_input(
                "气体冷却器出口环境温差 / ℃",
                value=co2_cycle.gas_cooler_outlet_approach_k,
                min_value=0.1,
            )
            co2_receiver_volume_l = tc3.number_input(
                "低压接收器容积 / L",
                value=co2_cycle.receiver_volume_m3 * 1000.0,
                min_value=0.001,
            )
            co2_ejector_enabled = tc4.checkbox(
                "架构包含喷射器",
                value=co2_cycle.ejector_enabled,
            )
            if co2_ejector_enabled:
                st.error(
                    "条件不支持：喷射器开启。当前等效层未建立引射、混合与分离守恒；"
                    "提交后运行按钮将禁用。请关闭喷射器后运行系统级等效。"
                )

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
        independent_condenser_sink = c2.checkbox(
            "冷凝器使用独立外部热汇",
            value=config.condenser_sink_temperature_k is not None,
            help=(
                "关闭时冷凝器热汇跟随系统环境温度；开启后可单独设置冷却水、"
                "室外空气或受约束亚临界参考边界。该温度只进入冷凝器能量平衡，"
                "不会改变水箱环境得热。"
            ),
        )
        condenser_sink_c = c2.number_input(
            "冷凝器外部热汇温度 / °C",
            value=(
                config.effective_condenser_sink_temperature_k - 273.15
            ),
            disabled=not independent_condenser_sink,
            help=(
                "R744 亚临界三区冷凝模型必须保留距临界点的物性余量；"
                "不能通过抬高压力上限伪装跨临界运行。"
            ),
        )
        if r744_reference_taken_over:
            refrigerant = c3.text_input(
                "等效基准冷媒（由 R744 参考预设接管）",
                reference_refrigerant_config.name,
                disabled=True,
                help=(
                    "运行时固定使用 R744 亚临界物性参考包络；该字段不代表已经建立"
                    "跨临界气体冷却器与高侧压力优化模型。"
                ),
            )
        elif system_equivalent_mode:
            refrigerant = c3.text_input(
                "等效基准冷媒（CoolProp 名称）",
                config.refrigerant.name,
                help=(
                    "该顶层冷媒实际参与统一参考回路的物性计算；模式专属冷媒/组成"
                    "仍只用于架构和名义参数披露。"
                ),
            )
        else:
            refrigerant = c3.text_input(
                "冷媒（CoolProp 名称）",
                config.refrigerant.name,
                help="用于单级完整集总瞬态或双级有限中间库存的集总动态。",
            )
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
                "当前 R744 配置仅使用亚临界冷凝参考包络，不支持跨临界压力解。"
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

        advanced_parameter_title = (
            "等效基准部件参数（实际参与系统级等效求解）"
            if system_equivalent_mode
            else "制冷回路高级自定义（充注量、压力、EEV、压缩机与换热器）"
        )
        with st.expander(
            advanced_parameter_title,
            expanded=False,
        ):
            if system_equivalent_mode:
                st.info(
                    "本区顶层冷媒参考、EEV、压缩机、蒸发器和冷凝器参数实际参与"
                    "统一参考回路求解。它们用于液侧、控制、保护与热量趋势，不代表"
                    "独立回路/级/支路的真实压力、点位或局部组成。模式专属充注与组成"
                    "是聚合披露，不等同于本参考回路的冷媒库存。"
                )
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
                if r744_reference_taken_over:
                    st.warning(
                        "R744 模式运行时，整个“充注与压力”冷媒边界由内置亚临界"
                        "R744 参考预设接管，因此下列值只读；EEV、压缩机、蒸发器和"
                        "冷凝器仍按后续页签中的可编辑值参与系统级等效。"
                    )
                p1, p2, p3 = st.columns(3)
                refrigerant_charge_kg = p1.number_input(
                    "冷媒充注量 / kg",
                    value=reference_refrigerant_config.charge_kg,
                    step=0.01,
                    format="%.4f",
                    disabled=r744_reference_taken_over,
                )
                low_line_volume_l = p1.number_input(
                    "低压侧管路容积 / L",
                    value=reference_refrigerant_config.low_line_volume_m3 * 1000.0,
                    step=0.1,
                    disabled=r744_reference_taken_over,
                )
                high_line_volume_l = p1.number_input(
                    "高压侧管路容积 / L",
                    value=reference_refrigerant_config.high_line_volume_m3 * 1000.0,
                    step=0.1,
                    disabled=r744_reference_taken_over,
                )
                maximum_condenser_subcool_k = p1.number_input(
                    "冷凝器最大过冷度 / ℃",
                    value=reference_refrigerant_config.maximum_condenser_subcool_k,
                    step=0.5,
                    disabled=r744_reference_taken_over,
                )
                low_pressure_trip_bar = p2.number_input(
                    "低压保护阈值 / bar(a)",
                    value=(
                        reference_refrigerant_config.low_pressure_trip_pa
                        / 100_000.0
                    ),
                    step=0.1,
                    disabled=r744_reference_taken_over,
                )
                running_low_pressure_bar = p2.number_input(
                    "运行低压锚点 / bar(a)",
                    value=(
                        reference_refrigerant_config.running_initial_low_pressure_pa
                        / 100_000.0
                    ),
                    step=0.1,
                    disabled=r744_reference_taken_over,
                )
                high_pressure_trip_bar = p3.number_input(
                    "高压保护阈值 / bar(a)",
                    value=(
                        reference_refrigerant_config.high_pressure_trip_pa
                        / 100_000.0
                    ),
                    step=0.1,
                    disabled=r744_reference_taken_over,
                )
                running_high_pressure_bar = p3.number_input(
                    "运行高压锚点 / bar(a)",
                    value=(
                        reference_refrigerant_config.running_initial_high_pressure_pa
                        / 100_000.0
                    ),
                    step=0.1,
                    disabled=r744_reference_taken_over,
                )
                minimum_condenser_outlet_approach_k = p3.number_input(
                    "冷凝器出口最低环境温差 / ℃",
                    value=(
                        reference_refrigerant_config.minimum_condenser_outlet_approach_k
                    ),
                    step=0.1,
                    disabled=r744_reference_taken_over,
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
            "cycle_mode": cycle_mode.value,
            "two_stage_intermediate_pressure_ratio": (
                two_stage_intermediate_pressure_ratio
            ),
            "two_stage_intercooler_effectiveness_percent": (
                two_stage_intercooler_effectiveness_percent
            ),
            "two_stage_intercooler_approach_k": (
                two_stage_intercooler_approach_k
            ),
            "two_stage_high_stage_displacement_ratio": (
                two_stage_high_stage_displacement_ratio
            ),
            "two_stage_low_stage_efficiency_multiplier": (
                two_stage_low_stage_efficiency_multiplier
            ),
            "two_stage_high_stage_efficiency_multiplier": (
                two_stage_high_stage_efficiency_multiplier
            ),
            "cascade_high_stage_refrigerant": (
                cascade_high_stage_refrigerant
            ),
            "cascade_low_stage_refrigerant": cascade_low_stage_refrigerant,
            "cascade_interface_temperature_c": (
                cascade_interface_temperature_c
            ),
            "cascade_approach_k": cascade_approach_k,
            "cascade_low_stage_charge_kg": cascade_low_stage_charge_kg,
            "cascade_high_stage_charge_kg": cascade_high_stage_charge_kg,
            "auto_cascade_components": auto_cascade_components,
            "auto_cascade_mass_fractions": auto_cascade_mass_fractions,
            "auto_cascade_fixed_composition_reference": (
                auto_cascade_fixed_composition_reference
            ),
            "auto_cascade_total_charge_kg": auto_cascade_total_charge_kg,
            "auto_cascade_separator_volume_l": auto_cascade_separator_volume_l,
            "auto_cascade_separator_efficiency_percent": (
                auto_cascade_separator_efficiency_percent
            ),
            "auto_cascade_internal_hx_ua_w_k": (
                auto_cascade_internal_hx_ua_w_k
            ),
            "auto_cascade_internal_hx_wall_capacity_kj_k": (
                auto_cascade_internal_hx_wall_capacity_kj_k
            ),
            "evi_intermediate_pressure_ratio": evi_intermediate_pressure_ratio,
            "evi_nominal_injection_percent": evi_nominal_injection_percent,
            "evi_flash_tank_volume_l": evi_flash_tank_volume_l,
            "evi_economizer_ua_w_k": evi_economizer_ua_w_k,
            "parallel_circuit_count": parallel_circuit_count,
            "parallel_lead_lag_rotation_s": parallel_lead_lag_rotation_s,
            "parallel_per_circuit_charge_kg": parallel_per_circuit_charge_kg,
            "co2_high_side_pressure_mpa": co2_high_side_pressure_mpa,
            "co2_gas_cooler_approach_k": co2_gas_cooler_approach_k,
            "co2_receiver_volume_l": co2_receiver_volume_l,
            "co2_ejector_enabled": co2_ejector_enabled,
            "load_kw": load_kw,
            "tank_in_loop": tank_in_loop,
            "tank_l": tank_l,
            "direct_loop_volume_l": direct_loop_volume_l,
            "flow_l_min": flow_l_min,
            "setpoint_c": setpoint_c,
            "initial_c": initial_c,
            "ambient_c": ambient_c,
            "independent_condenser_sink": independent_condenser_sink,
            "condenser_sink_c": condenser_sink_c,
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
    toolbar_feedback = st.session_state.pop("_toolbar_run_gate_feedback", None)
    if isinstance(toolbar_feedback, str):
        st.warning(toolbar_feedback)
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
    current_specs = build_scenario_specs(config, scenario_id)
    risk_confirmation_required = _scenario_specs_require_risk_confirmation(
        config,
        current_specs,
    )
    protection_run_confirmed = True
    confirmation_generation_key = (
        f"_protection_confirmation_generation_{_config_short_hash(config)}_"
        f"{scenario_id.value}"
    )
    confirmation_generation_value = st.session_state.get(
        confirmation_generation_key,
        0,
    )
    confirmation_generation = (
        confirmation_generation_value
        if isinstance(confirmation_generation_value, int)
        else 0
    )
    if risk_confirmation_required:
        st.error(
            "本次批次包含保护禁用条件；相关结果仅用于风险分析，"
            "禁止据此绕过真实机组保护。每次启动批次都必须重新确认。"
        )
        protection_run_confirmed = st.checkbox(
            "我确认本次运行仅用于保护禁用风险分析",
            key=(
                f"_protection_run_confirmed_{_config_short_hash(config)}_"
                f"{scenario_id.value}_{confirmation_generation}"
            ),
        )
    cycle_run_block_reason = _cycle_run_block_reason(config)
    cycle_run_supported = cycle_run_block_reason is None
    if cycle_run_block_reason is not None:
        st.error(cycle_run_block_reason)
    elif config.cycle.mode in _SYSTEM_EQUIVALENT_CYCLE_MODES:
        st.warning(
            "本模式按系统级等效运行：可评价液侧、控制、保护与热量趋势；"
            "冷媒压力、循环点位和局部组成不属于真实专属架构解。"
        )
    raw_checkpoint = st.session_state.get(_BATCH_CHECKPOINT_KEY)
    checkpoint = _matching_batch_checkpoint(config, scenario_id)
    if (
        checkpoint is not None
        and not _checkpoint_matches_current_specs(checkpoint, current_specs)
    ):
        checkpoint = None
    checkpoint_context = _validated_checkpoint_context(raw_checkpoint)
    checkpoint_conflict = raw_checkpoint is not None and checkpoint is None
    if checkpoint_conflict:
        if checkpoint_context is None:
            st.error(
                "检测到损坏或已过期的未完成批次检查点。"
                "为防止覆盖其他结果，必须先明确丢弃该检查点。"
            )
            st.button(
                "丢弃损坏的未完成检查点",
                key="_discard_corrupt_batch_checkpoint",
                on_click=_discard_batch_checkpoint,
            )
        else:
            checkpoint_config, checkpoint_scenario_id = checkpoint_context
            st.warning(
                "检测到另一配置或场景的未完成批次。当前页面不会覆盖它；"
                "请先载入该检查点继续，或明确放弃它。"
            )
            recovery_cols = st.columns(2)
            recovery_cols[0].button(
                "载入未完成批次配置",
                key="_load_mismatched_batch_checkpoint",
                on_click=_load_checkpoint_context,
                args=(
                    checkpoint_config.model_dump_json(),
                    checkpoint_scenario_id.value,
                ),
                width="stretch",
            )
            recovery_cols[1].button(
                "放弃此未完成批次",
                key="_discard_mismatched_batch_checkpoint",
                on_click=_discard_batch_checkpoint,
                width="stretch",
            )
    if checkpoint is not None:
        st.warning(
            "上一次批量运行未完成；"
            f"已保存 {checkpoint['completed_cases']}/{checkpoint['total_cases']} 个工况。"
            "继续运行时会直接复用检查点中的已完成工况，不依赖缓存，"
            "也不会把部分批次标记为完整结果。"
        )
    previous_archive = st.session_state.get(_PREVIOUS_BATCH_ARCHIVE_KEY)
    if previous_archive is not None:
        if _validated_previous_batch_archive(previous_archive) is None:
            st.error(
                "旧完整结果归档损坏，已停止恢复操作；"
                "当前未完成检查点仍会原样保留。"
            )
            st.button(
                "丢弃损坏的旧结果归档",
                key="_discard_corrupt_previous_batch_archive",
                on_click=_discard_previous_batch_archive,
            )
        else:
            st.caption("上一次完整批次已隔离保存，不参与当前 KPI 与报告判定。")
            st.button(
                "恢复上一次完整结果（保留未完成检查点）",
                key="_restore_previous_batch",
                on_click=_restore_previous_batch,
            )
    run_button_label = (
        "继续未完成批次"
        if checkpoint is not None
        else "运行所选场景"
    )
    if st.button(
        run_button_label,
        type="primary",
        disabled=(
            not protection_run_confirmed
            or not cycle_run_supported
            or checkpoint_conflict
        ),
    ):
        if risk_confirmation_required:
            st.session_state[confirmation_generation_key] = (
                confirmation_generation + 1
            )
        _archive_current_batch_before_run()
        with st.spinner("正在执行分段刚性积分与离散控制……"):
            batch = _run_batch(config, scenario_id)
        _commit_completed_batch(config, scenario_id, batch)
        st.rerun()

    batch = st.session_state.get("last_batch")
    if batch is None:
        st.caption("尚无结果。相同配置与场景会复用缓存。")
        return
    if st.session_state.get("_previous_batch_display_active") is True:
        st.info(
            "当前明确显示的是上一次完整批次；未完成检查点仍单独保留，"
            "不属于下方 KPI 与报告结果。"
        )
    batch_config = _batch_base_config(batch)
    if batch_config is None:
        st.error(
            "该批次不完整，或缺少可复现配置/场景元数据；"
            "为避免把部分工况当成完整结论，请重新运行所选场景。"
        )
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
                f"{_last_batch_metadata_record().get('run_id', _config_short_hash(batch_config))}_"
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
        st.error(
            "该批次不完整，或缺少可复现配置/场景元数据；"
            "为避免把部分工况当成完整结论，请重新运行所选场景。"
        )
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


def _analysis_workbench_page(config: SimulationConfig) -> None:
    st.header("分析工作台")
    st.caption(
        "在同一归档批次内比较工况，并从已保存样本检查 P-h 循环、保护边界和能量去向。"
        "图中不补造求解器未保存的中间点，也不把集总状态解释为空间 CFD 场。"
    )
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
        st.warning("当前表单参数已修改；分析工作台仍使用产生该批次的归档配置。")

    frames: dict[str, pd.DataFrame] = {}
    effective_configs: dict[str, SimulationConfig] = {}
    event_times: dict[str, float | None] = {}
    for label, result in batch.runs.items():
        spec = batch.specs.get(label)
        if spec is None:
            continue
        frames[label] = result.time_series
        effective_configs[label] = build_effective_config(batch_config, spec)
        event_times[label] = resolved_result_event_time_s(result, spec)

    if not frames:
        st.info("该批次没有可分析的工况记录。")
        return
    metadata = _last_batch_metadata_record()
    run_id = str(metadata.get("run_id", _config_short_hash(batch_config)))
    comparison_controls = st.columns([1.15, 0.85], vertical_alignment="bottom")
    metric = comparison_controls[0].selectbox(
        "批次对比变量",
        tuple(COMPARISON_METRIC_LABELS),
        format_func=COMPARISON_METRIC_LABELS.get,
        key="analysis_comparison_metric",
    )
    alignment_available = all(
        event_times.get(label) is not None for label in frames
    )
    align_to_event = comparison_controls[1].checkbox(
        "以场景事件时刻为 0 对齐",
        value=alignment_available,
        disabled=not alignment_available,
        key=f"analysis_align_{run_id}",
        help=(
            "只移动横轴，不插值或改变保存值。启动场景没有一次性事件，因此不可用。"
        ),
    )
    st.plotly_chart(
        batch_case_comparison_figure(
            frames,
            effective_configs,
            event_times,
            metric,
            units,
            align_to_event=align_to_event,
        ),
        width="stretch",
        key="analysis_batch_comparison_chart",
    )

    st.markdown("#### 单工况状态空间与能量路径")
    labels = list(frames)
    preferred_label = st.session_state.get("last_selected_case")
    default_index = labels.index(preferred_label) if preferred_label in labels else 0
    label = st.selectbox(
        "分析工况",
        labels,
        index=default_index,
        key=f"analysis_case_{run_id}",
    )
    st.session_state.last_selected_case = label
    frame = frames[label]
    result = batch.runs[label]
    effective_config = effective_configs[label]
    if frame.empty:
        st.error(f"{label} 没有有效时序记录：{result.diagnostics.message}")
        return
    if result_is_incomplete(result):
        st.warning("该工况仅有部分轨迹；以下图只用于失败前状态诊断。")

    if "time_s" not in frame:
        st.error("该工况缺少 time_s 保存字段，无法选择样本或生成状态空间视图。")
        return
    sample_times = pd.to_numeric(frame["time_s"], errors="coerce")
    valid_sample_indices = [
        index
        for index, value in enumerate(sample_times)
        if pd.notna(value) and isfinite(float(value))
    ]
    if not valid_sample_indices:
        st.error("该工况的 time_s 全部为缺测值，无法选择有效保存样本。")
        return

    sample_key_suffix = sha256(f"{run_id}:{label}".encode("utf-8")).hexdigest()[:10]
    sample_position = st.slider(
        "分析样本序号",
        min_value=0,
        max_value=len(valid_sample_indices) - 1,
        value=len(valid_sample_indices) - 1,
        step=1,
        key=f"analysis_sample_{sample_key_suffix}",
        help="选择求解器已经保存的离散样本；不会在两个样本之间平滑插值。",
    )
    sample_index = valid_sample_indices[sample_position]
    sample_time_s = float(sample_times.iloc[sample_index])
    sample_time = float(units.time_from_s(sample_time_s))
    st.caption(
        f"当前选择：第 {sample_index + 1}/{len(frame)} 个保存样本，"
        f"时间 {sample_time:.4g} {units.time}。"
    )
    with st.container(key="analysis_two_panel"):
        state_space, energy_flow = st.columns(2, gap="small")
        with state_space:
            st.plotly_chart(
                cycle_ph_figure(frame, sample_index, units),
                width="stretch",
                key="analysis_cycle_ph_chart",
            )
            st.caption(
                "彩色虚线是 P1–P4 历史运行轨迹，深色闭合线是当前连接顺序；压力轴为对数轴，"
                "未叠加饱和穹顶或厂家性能地图。"
                "停机或路径状态缺失时不显示当前状态环，也不会把高侧露点代理误写成排气点。"
            )
        with energy_flow:
            st.plotly_chart(
                instantaneous_energy_flow_figure(frame, sample_index, units),
                width="stretch",
                key="analysis_energy_flow_chart",
            )
            st.caption(
                "流线宽度来自选定保存样本的热功率/储能项；“功率差未闭合”会暴露局部记录不一致，"
                "但不能替代求解诊断中的总能量残差。“压缩机对冷媒做功”也不是整机输入电功率。"
            )

    st.markdown("#### 保护边界总览")
    if not effective_config.protection.enabled:
        st.error(
            "该归档工况禁用了最终保护否决；热图只能表示越过配置阈值，不能表示保护已实际跳机。"
        )
    st.plotly_chart(
        protection_margin_heatmap_figure(frame, effective_config, units),
        width="stretch",
        key="analysis_protection_margin_chart",
    )
    st.caption(
        "归一化裕量 0 表示到达当前配置的跳机边界，负值表示越界；1 是各通道的参考安全点，"
        "黑色 × 同时标出已到达或越过边界的保存样本，风险判断不只依赖红绿色。"
        "不是统一概率或认证安全等级。低流量和防冻延时仍以离散控制与事件日志为准。"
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
        st.error(
            "该批次不完整，或缺少可复现配置/场景元数据；"
            "为避免导出部分工况，请重新运行所选场景后再导出。"
        )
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
            batch_metadata=_last_batch_metadata_record(),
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
        st.error(
            "该批次不完整，或缺少可复现配置/场景元数据；"
            "为避免把部分工况当成完整结论，请重新运行所选场景。"
        )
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
        cycle_summary_config=(config if _batch_uses_older_config(config) else None),
    )
    return snapshot, snapshot_config


def _toolbar_run_block_reason(config: SimulationConfig) -> str | None:
    cycle_reason = _cycle_run_block_reason(config)
    if cycle_reason is not None:
        return cycle_reason
    if not config.protection.enabled:
        return "最终保护否决已禁用；请到场景页明确确认风险后运行。"
    scenario_id = _selected_scenario_id()
    specs = build_scenario_specs(config, scenario_id)
    if not specs:
        return "当前场景未生成任何工况，无法从工具栏运行。"
    if _scenario_specs_require_risk_confirmation(config, specs):
        return (
            "当前场景包含“保护禁用”的分析性工况；"
            "工具栏禁止绕过风险确认，请到场景页明确确认后运行。"
        )
    raw_checkpoint = st.session_state.get(_BATCH_CHECKPOINT_KEY)
    if raw_checkpoint is not None:
        checkpoint = _matching_batch_checkpoint(config, scenario_id)
        if (
            checkpoint is None
            or not _checkpoint_matches_current_specs(checkpoint, specs)
        ):
            return (
                "存在另一配置、场景或版本的未完成检查点；"
                "请到场景页明确恢复或放弃后再运行。"
            )
    return None


def _run_from_toolbar(config: SimulationConfig) -> None:
    run_block_reason = _toolbar_run_block_reason(config)
    if run_block_reason is not None:
        st.session_state[_DASHBOARD_ROUTE_KEY] = "六场景动态仿真"
        st.session_state["_toolbar_run_gate_feedback"] = run_block_reason
        st.rerun()
        return
    scenario_id = _selected_scenario_id()
    _archive_current_batch_before_run()
    with st.spinner("正在执行分段刚性积分与离散控制……"):
        batch = _run_batch(config, scenario_id)
    _commit_completed_batch(config, scenario_id, batch)
    st.rerun()


def _render_topbar(config: SimulationConfig) -> None:
    batch = st.session_state.get("last_batch")
    metadata_record = _last_batch_metadata_record()
    batch_id = metadata_record.get("run_id", "未运行")
    version = SOFTWARE_VERSION
    with st.container(key="dashboard_topbar"):
        version_col, spacer, batch_col, export_col, run_col, settings_col = st.columns(
            [1.15, 4.3, 1.75, 1.35, 1.2, 0.45],
            vertical_alignment="center",
        )
        with version_col:
            st.badge(f"研发版  {version}", color="gray")
        with spacer:
            st.caption(
                f"控制导向 · 混合动态模型 · {_CYCLE_MODE_LABELS[config.cycle.mode]}"
            )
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
                        st.warning(
                            "最近批次不完整，或缺少复现配置/场景元数据；"
                            "请重新运行后再导出完整结果。"
                        )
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
            run_block_reason = _toolbar_run_block_reason(config)
            if st.button(
                "运行仿真",
                key="toolbar_run_simulation",
                type="primary",
                icon=":material/play_circle:",
                disabled=run_block_reason is not None,
                width="stretch",
                help=(
                    run_block_reason
                    if run_block_reason is not None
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
                st.session_state[_LAST_LOADED_PRESET_KEY] = imported_preset.id.value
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
        st.markdown(f"## :material/ac_unit: {SOFTWARE_NAME}")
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
                ("分析工作台", ":material/insights:"),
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
    batch_is_stale = _batch_uses_older_config(config)
    if batch_is_stale:
        st.warning(
            "当前冷媒/充注摘要与结构图按已保存的新配置显示；关键状态、保护和 KPI "
            "仍来自最近一次仿真批次，不会把旧结果冒充为当前配置的计算结果。"
        )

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
    architecture_config = config if batch_is_stale else effective_config

    middle = st.container(key="overview_middle").columns(
        [1.58, 1.0, 0.94], gap="small", vertical_alignment="top"
    )
    with middle[0]:
        with st.container(border=True, key="overview_architecture"):
            st.markdown("#### 系统结构与控制层级")
            if batch_is_stale and snapshot.has_result:
                st.caption("当前配置拓扑；右侧状态与下方 KPI 属于最近保存批次。")
            architecture = system_architecture_figure(architecture_config)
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
            system_equivalent_loop = bool(
                result is not None
                and is_system_equivalent_cycle_frame(result.time_series)
            )
            header_col, selector_col = st.columns([1.8, 1.0], vertical_alignment="center")
            with header_col:
                st.markdown(
                    "#### 高级循环等效状态（当前）"
                    if system_equivalent_loop
                    else "#### 冷媒回路云图（当前）"
                )
            with selector_col:
                if system_equivalent_loop:
                    st.caption("系统总量 / 架构记账")
                    variable = "pressure"
                else:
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
    app_version = SOFTWARE_VERSION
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
    st.title(SOFTWARE_NAME)
    st.warning(DISCLAIMER)

config = _current_config()
_promote_complete_batch_checkpoint(config)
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
elif page == "分析工作台":
    _analysis_workbench_page(config)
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
