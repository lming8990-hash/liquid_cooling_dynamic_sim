"""Plotly chart builders with engineering-unit-aware axes and compact legends."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .config import SimulationConfig
from .display_units import DisplayUnits


_COLORS = {
    "blue": "#0969da",
    "light_blue": "#73bdf2",
    "red": "#ef2b2d",
    "pink": "#ff9b9b",
    "green": "#16a34a",
    "purple": "#8250df",
    "orange": "#d97706",
}


CYCLE_POINT_COMPONENTS = (
    (
        "压缩机",
        ("compressor_suction", "吸气", _COLORS["blue"]),
        ("compressor_discharge", "排气", _COLORS["red"]),
    ),
    (
        "冷凝器",
        ("condenser_inlet", "进口", _COLORS["blue"]),
        ("condenser_outlet", "出口", _COLORS["red"]),
    ),
    (
        "蒸发器",
        ("evaporator_inlet", "进口", _COLORS["blue"]),
        ("evaporator_outlet", "出口", _COLORS["red"]),
    ),
    (
        "电子膨胀阀",
        ("eev_inlet", "阀前", _COLORS["blue"]),
        ("eev_outlet", "阀后", _COLORS["red"]),
    ),
)

CYCLE_POINT_COMPONENT_LABELS = {
    "compressor": "压缩机",
    "low_stage_compressor": "一级压缩机",
    "intercooler": "中间冷却器",
    "high_stage_compressor": "二级压缩机",
    "condenser": "冷凝器",
    "evaporator": "蒸发器",
    "eev": "电子膨胀阀",
}

CYCLE_POINT_PARAMETER_LABELS = {
    "temperature": "温度",
    "pressure": "绝对压力",
    "enthalpy": "比焓",
    "density": "密度",
}

LOAD_STEP_RESPONSE_REQUIRED_COLUMNS = (
    "time_s",
    "load_power_w",
    "evaporator_heat_w",
    "pid_output",
    "eev_opening",
    "compressor_speed_fraction",
    "compressor_refrigerant_mass_flow_kg_s",
    "eev_refrigerant_mass_flow_kg_s",
)

_CYCLE_COMPONENT_BY_KEY = {
    "compressor": CYCLE_POINT_COMPONENTS[0],
    "low_stage_compressor": (
        "一级压缩机",
        ("low_stage_suction", "吸气", _COLORS["blue"]),
        ("low_stage_discharge", "排气", _COLORS["red"]),
    ),
    "intercooler": (
        "中间冷却器",
        ("intercooler_inlet", "进口", _COLORS["red"]),
        ("intercooler_outlet", "出口", _COLORS["green"]),
    ),
    "high_stage_compressor": (
        "二级压缩机",
        ("high_stage_suction", "吸气", _COLORS["green"]),
        ("high_stage_discharge", "排气", _COLORS["purple"]),
    ),
    "condenser": CYCLE_POINT_COMPONENTS[1],
    "evaporator": CYCLE_POINT_COMPONENTS[2],
    "eev": CYCLE_POINT_COMPONENTS[3],
}

# The current zero-volume connections collapse the eight equipment-side aliases
# into four physically independent refrigerant states.  The whole-system view
# deliberately plots those four states once so overlapping aliases do not look
# like duplicated measurements.
_CYCLE_WHOLE_SYSTEM_POINTS = (
    (
        "evaporator_outlet",
        "P1 蒸发器出口 / 压缩机吸气",
        _COLORS["blue"],
    ),
    (
        "compressor_discharge",
        "P2 压缩机排气 / 冷凝器进口",
        _COLORS["red"],
    ),
    (
        "condenser_outlet",
        "P3 冷凝器出口 / EEV 阀前",
        _COLORS["green"],
    ),
    (
        "eev_outlet",
        "P4 EEV 阀后 / 蒸发器进口",
        _COLORS["purple"],
    ),
)

_TWO_STAGE_WHOLE_SYSTEM_POINTS = (
    (
        "low_stage_suction",
        "P1 一级吸气 / 蒸发器出口",
        _COLORS["blue"],
    ),
    ("low_stage_discharge", "P2 一级排气", _COLORS["red"]),
    ("intercooler_outlet", "P3 中间库存出口 / 二级吸气", _COLORS["green"]),
    ("high_stage_discharge", "P4 二级排气", _COLORS["purple"]),
    ("condenser_outlet", "P5 冷凝器出口 / EEV 阀前", _COLORS["orange"]),
    ("eev_outlet", "P6 EEV 阀后 / 蒸发器进口", _COLORS["light_blue"]),
)

_CYCLE_POINT_COLOR_BY_PREFIX = {
    "compressor_suction": _COLORS["blue"],
    "evaporator_outlet": _COLORS["blue"],
    "compressor_discharge": _COLORS["red"],
    "condenser_inlet": _COLORS["red"],
    "condenser_outlet": _COLORS["green"],
    "eev_inlet": _COLORS["green"],
    "eev_outlet": _COLORS["purple"],
    "evaporator_inlet": _COLORS["purple"],
    "low_stage_suction": _COLORS["blue"],
    "low_stage_discharge": _COLORS["red"],
    "intercooler_inlet": _COLORS["red"],
    "intercooler_outlet": _COLORS["green"],
    "high_stage_suction": _COLORS["green"],
    "high_stage_discharge": _COLORS["purple"],
}

CYCLE_POINT_PROPERTY_SUFFIXES = (
    "temperature_k",
    "pressure_pa",
    "enthalpy_j_kg",
    "density_kg_m3",
)

CYCLE_POINT_REQUIRED_COLUMNS = (
    "time_s",
    *tuple(
        f"{prefix}_{suffix}"
        for _, inlet, outlet in CYCLE_POINT_COMPONENTS
        for prefix, _, _ in (inlet, outlet)
        for suffix in CYCLE_POINT_PROPERTY_SUFFIXES
    ),
    "compressor_refrigerant_mass_flow_kg_s",
    "compressor_path_active",
    "eev_refrigerant_mass_flow_kg_s",
    "eev_outlet_vapor_quality",
)


def _display_units(units: DisplayUnits | None) -> DisplayUnits:
    return units if units is not None else DisplayUnits()


def _compact_layout(
    figure: go.Figure,
    *,
    right_margin: int = 24,
    bottom_margin: int = 50,
    left_margin: int = 64,
    height: int = 370,
) -> None:
    figure.update_layout(
        template="plotly_white",
        height=height,
        margin={"l": left_margin, "r": right_margin, "t": 92, "b": bottom_margin},
        hovermode="x unified",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0.0,
            "font": {"size": 11},
            "traceorder": "normal",
        },
        hoverlabel={"namelength": -1},
    )


def _validate_cloud_frame(
    frame: pd.DataFrame,
    *,
    required_columns: tuple[str, ...],
    chart_name: str,
) -> None:
    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        raise ValueError(
            f"{chart_name}缺少必需时序列: {', '.join(missing)}"
        )
    if frame.empty:
        raise ValueError(f"{chart_name}无法绘制：时序数据为空")


def _add_value_sorted_hover_traces(
    figure: go.Figure,
    *,
    time_values: np.ndarray,
    series: tuple[tuple[np.ndarray, str, str], ...],
    row: int,
    col: int,
    group: str,
    quantity_label: str,
    unit: str,
    decimals: int,
) -> None:
    """Add invisible hover carriers sorted by the value at every sample.

    Plotly's unified hover normally follows trace insertion order.  Each rank
    carrier below instead follows the largest, second-largest, ... finite value
    at the current timestamp.  The visible engineering traces keep their
    original order, colours, lines and legend entries.  A rank whose value is
    NaN remains NaN, so Plotly omits it from the hover box.
    """

    values = np.vstack(
        [np.asarray(series_values, dtype=float) for series_values, _, _ in series]
    )
    if values.shape[1] != len(time_values):
        raise ValueError("排序悬浮数据与时间轴长度不一致")

    labels = np.asarray([label for _, label, _ in series], dtype=object)
    colors = np.asarray([color for _, _, color in series], dtype=object)
    sortable = np.where(np.isfinite(values), values, -np.inf)
    order = np.argsort(-sortable, axis=0, kind="stable")
    sorted_values = np.take_along_axis(values, order, axis=0)
    sorted_labels = labels[order]
    sorted_colors = colors[order]

    for rank in range(values.shape[0]):
        figure.add_trace(
            go.Scatter(
                x=time_values,
                y=sorted_values[rank],
                name=f"{group}排序悬浮",
                mode="markers",
                marker={
                    "size": 0.1,
                    "opacity": 0.0,
                    "color": sorted_colors[rank],
                },
                customdata=sorted_labels[rank].reshape(-1, 1),
                connectgaps=False,
                showlegend=False,
                meta={
                    "role": "value_sorted_hover",
                    "group": group,
                    "rank": rank,
                },
                hovertemplate=(
                    f"%{{customdata[0]}}<br>{quantity_label}="
                    f"%{{y:.{decimals}f}} {unit}<extra></extra>"
                ),
            ),
            row=row,
            col=col,
        )


def thermal_state_cloud_figure(
    frame: pd.DataFrame,
    units: DisplayUnits | None = None,
    config: SimulationConfig | None = None,
) -> go.Figure:
    """Build a temperature heatmap from saved, discrete model measurements.

    The vertical axis is categorical rather than a spatial coordinate.  No
    interpolation between rows is performed or implied, so this plot must not
    be interpreted as a CFD temperature field.
    """

    columns = (
        "time_s",
        "load_temperature_k",
        "tank_temperature_k",
        "evaporator_wall_min_k",
        "condenser_wall_mean_k",
    )
    _validate_cloud_frame(
        frame,
        required_columns=columns,
        chart_name="离散测点热力云图",
    )
    units = _display_units(units)
    control_node_label = (
        "水箱"
        if config is None or config.tank.in_loop
        else "回路供液"
    )
    measurements = (
        ("负载实体", "load_temperature_k"),
        (control_node_label, "tank_temperature_k"),
        ("蒸发器最低壁温", "evaporator_wall_min_k"),
        ("冷凝器平均壁温", "condenser_wall_mean_k"),
    )
    z_temperature = np.vstack(
        [units.temperature_from_k(frame[column]) for _, column in measurements]
    )
    figure = go.Figure(
        go.Heatmap(
            x=units.time_from_s(frame["time_s"]),
            y=[label for label, _ in measurements],
            z=z_temperature,
            zsmooth=False,
            connectgaps=False,
            colorscale="RdYlBu_r",
            colorbar={"title": {"text": units.temperature}},
            hovertemplate=(
                f"测点=%{{y}}<br>时间=%{{x:.2f}} {units.time}<br>"
                f"温度=%{{z:.2f}} {units.temperature}<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        title="温度状态云图（离散、非空间场）",
        xaxis_title=f"时间 / {units.time}",
        yaxis_title="状态点",
    )
    figure.update_yaxes(autorange="reversed")
    _compact_layout(figure, right_margin=72, left_margin=104)
    figure.update_layout(hovermode="closest")
    return figure


def refrigerant_pressure_cloud_figure(
    frame: pd.DataFrame,
    units: DisplayUnits | None = None,
) -> go.Figure:
    """Build a heatmap containing only comparable absolute pressures."""

    columns = ("time_s", "low_pressure_pa", "high_pressure_pa")
    _validate_cloud_frame(
        frame,
        required_columns=columns,
        chart_name="制冷剂压力状态云图",
    )
    units = _display_units(units)
    pressure_rows = (
        ("低压侧", "low_pressure_pa"),
        ("高压侧", "high_pressure_pa"),
    )
    z_pressure = np.vstack(
        [units.pressure_from_pa(frame[column]) for _, column in pressure_rows]
    )
    figure = go.Figure(
        go.Heatmap(
            x=units.time_from_s(frame["time_s"]),
            y=[label for label, _ in pressure_rows],
            z=z_pressure,
            zsmooth=False,
            connectgaps=False,
            colorscale="Viridis",
            colorbar={"title": {"text": units.pressure}},
            hovertemplate=(
                f"压力测点=%{{y}}<br>时间=%{{x:.2f}} {units.time}<br>"
                f"绝对压力=%{{z:.3f}} {units.pressure}<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        title="高/低压状态云图（绝对压力）",
        xaxis_title=f"时间 / {units.time}",
        yaxis_title="压力侧",
    )
    figure.update_yaxes(autorange="reversed")
    _compact_layout(figure, right_margin=80, left_margin=78)
    figure.update_layout(hovermode="closest")
    return figure


def actuator_state_cloud_figure(
    frame: pd.DataFrame,
    units: DisplayUnits | None = None,
) -> go.Figure:
    """Build a normalized actuator and binary control-state heatmap."""

    columns = (
        "time_s",
        "eev_opening",
        "hot_gas_opening",
        "compressor_speed_fraction",
        "compressor_request",
        "compressor_running",
        "compressor_request_blocked",
    )
    _validate_cloud_frame(
        frame,
        required_columns=columns,
        chart_name="控制与执行器状态云图",
    )
    units = _display_units(units)
    rows = (
        ("EEV 开度", frame["eev_opening"].to_numpy(dtype=float) * 100.0),
        ("热气旁通开度", frame["hot_gas_opening"].to_numpy(dtype=float) * 100.0),
        ("压缩机转速比例", frame["compressor_speed_fraction"].to_numpy(dtype=float) * 100.0),
        ("压缩机请求（0/100）", frame["compressor_request"].to_numpy(dtype=float) * 100.0),
        ("压缩机运行（0/100）", frame["compressor_running"].to_numpy(dtype=float) * 100.0),
        ("请求被锁定（0/100）", frame["compressor_request_blocked"].to_numpy(dtype=float) * 100.0),
    )
    figure = go.Figure(
        go.Heatmap(
            x=units.time_from_s(frame["time_s"]),
            y=[label for label, _ in rows],
            z=np.vstack([values for _, values in rows]),
            zmin=0.0,
            zmax=100.0,
            zsmooth=False,
            connectgaps=False,
            colorscale="Blues",
            colorbar={"title": {"text": "%"}},
            hovertemplate=(
                f"状态=%{{y}}<br>时间=%{{x:.2f}} {units.time}<br>"
                "数值=%{z:.1f} %<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        title="控制与执行器云图（0–100%）",
        xaxis_title=f"时间 / {units.time}",
        yaxis_title="",
    )
    figure.update_yaxes(autorange="reversed")
    _compact_layout(figure, right_margin=72, left_margin=148, height=430)
    figure.update_layout(hovermode="closest")
    return figure


def empirical_zone_cloud_figure(
    frame: pd.DataFrame,
    units: DisplayUnits | None = None,
) -> go.Figure:
    """Build empirical heat-exchanger zone shares without geometric claims."""

    columns = (
        "time_s",
        "evaporator_two_phase_fraction",
        "condenser_superheat_fraction",
        "condenser_two_phase_fraction",
    )
    _validate_cloud_frame(
        frame,
        required_columns=columns,
        chart_name="经验固定区段比例云图",
    )
    units = _display_units(units)
    evaporator_two_phase = frame["evaporator_two_phase_fraction"].to_numpy(dtype=float)
    condenser_superheat = frame["condenser_superheat_fraction"].to_numpy(dtype=float)
    condenser_two_phase = frame["condenser_two_phase_fraction"].to_numpy(dtype=float)
    rows = (
        ("蒸发器两相经验区", evaporator_two_phase),
        ("蒸发器过热经验区", 1.0 - evaporator_two_phase),
        ("冷凝器过热经验区", condenser_superheat),
        ("冷凝器两相经验区", condenser_two_phase),
        ("冷凝器过冷经验区", 1.0 - condenser_superheat - condenser_two_phase),
    )
    figure = go.Figure(
        go.Heatmap(
            x=units.time_from_s(frame["time_s"]),
            y=[label for label, _ in rows],
            z=np.vstack([values for _, values in rows]) * 100.0,
            zmin=0.0,
            zmax=100.0,
            zsmooth=False,
            connectgaps=False,
            colorscale="Cividis",
            colorbar={"title": {"text": "%"}},
            hovertemplate=(
                f"经验区段=%{{y}}<br>时间=%{{x:.2f}} {units.time}<br>"
                "比例=%{z:.1f} %<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        title="经验固定区段云图（非几何）",
        xaxis_title=f"时间 / {units.time}",
        yaxis_title="",
    )
    figure.update_yaxes(autorange="reversed")
    _compact_layout(figure, right_margin=72, left_margin=142, height=430)
    figure.update_layout(hovermode="closest")
    return figure


def temperature_figure(
    frame: pd.DataFrame,
    config: SimulationConfig,
    units: DisplayUnits | None = None,
) -> go.Figure:
    units = _display_units(units)
    time_values = units.time_from_s(frame["time_s"])
    figure = go.Figure()
    control_temperature_label = (
        "水箱温度" if config.tank.in_loop else "回路供液温度"
    )
    series = (
        (control_temperature_label, units.temperature_from_k(frame["tank_temperature_k"]), _COLORS["blue"]),
        ("负载实体温度", units.temperature_from_k(frame["load_temperature_k"]), _COLORS["light_blue"]),
        ("蒸发器最低壁温", units.temperature_from_k(frame["evaporator_wall_min_k"]), _COLORS["red"]),
    )
    for name, values, color in series:
        figure.add_trace(
            go.Scatter(
                x=time_values,
                y=values,
                name=name,
                mode="lines+markers",
                line={"color": color, "width": 2},
                marker={"size": 5},
            )
        )

    setpoint_temperature = float(units.temperature_from_k(config.tank.setpoint_k))
    freeze_temperature = float(units.temperature_from_k(config.coolant.freeze_point_k))
    plotted_values_k = np.concatenate(
        [
            frame["tank_temperature_k"].to_numpy(dtype=float),
            frame["load_temperature_k"].to_numpy(dtype=float),
            frame["evaporator_wall_min_k"].to_numpy(dtype=float),
            np.asarray([config.tank.setpoint_k]),
        ]
    )
    data_min_k = float(np.nanmin(plotted_values_k))
    data_max_k = float(np.nanmax(plotted_values_k))
    span_k = max(data_max_k - data_min_k, 1.0)
    padding_k = max(1.0, 0.15 * span_k)
    include_freeze = config.coolant.freeze_point_k >= data_min_k - max(5.0, 0.5 * span_k)
    lower_k = (
        min(data_min_k, config.coolant.freeze_point_k) - padding_k
        if include_freeze
        else data_min_k - padding_k
    )
    upper_k = data_max_k + padding_k
    lower = float(units.temperature_from_k(lower_k))
    upper = float(units.temperature_from_k(upper_k))

    figure.add_hline(
        y=setpoint_temperature,
        line_dash="dash",
        line_color=_COLORS["green"],
        annotation_text="设定值",
        annotation_position="top right",
    )
    if include_freeze:
        figure.add_hline(
            y=freeze_temperature,
            line_dash="dot",
            line_color=_COLORS["red"],
            annotation_text="冻结点",
            annotation_position="top right",
        )
    else:
        minimum_margin = float(
            units.temperature_delta_from_k(
                frame["evaporator_wall_min_k"].min() - config.coolant.freeze_point_k
            )
        )
        figure.add_annotation(
            x=0.0,
            y=-0.23,
            xref="paper",
            yref="paper",
            xanchor="left",
            yanchor="top",
            text=(
                f"冻结点 {freeze_temperature:.1f} {units.temperature}（视窗外）｜"
                f"最低裕量 {minimum_margin:.1f} {units.temperature_delta_label}"
            ),
            showarrow=False,
            font={"size": 11, "color": "#b91c1c"},
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="rgba(239,43,45,0.35)",
            borderpad=4,
        )

    figure.update_layout(
        title="温度响应",
        xaxis_title=f"时间 / {units.time}",
        yaxis_title=f"温度 / {units.temperature}",
    )
    figure.update_yaxes(range=[lower, upper])
    _compact_layout(figure, bottom_margin=80 if not include_freeze else 50)
    return figure


def pressure_figure(
    frame: pd.DataFrame,
    units: DisplayUnits | None = None,
) -> go.Figure:
    units = _display_units(units)
    figure = go.Figure()
    for column, name, color in (
        ("low_pressure_pa", "低压", _COLORS["blue"]),
        ("high_pressure_pa", "高压", _COLORS["light_blue"]),
    ):
        figure.add_trace(
            go.Scatter(
                x=units.time_from_s(frame["time_s"]),
                y=units.pressure_from_pa(frame[column]),
                name=name,
                mode="lines+markers",
                line={"color": color, "width": 2},
                marker={"size": 5},
            )
        )
    figure.update_layout(
        title="制冷剂压力",
        xaxis_title=f"时间 / {units.time}",
        yaxis_title=f"压力 / {units.pressure}",
    )
    _compact_layout(figure)
    return figure


def flow_actuator_figure(
    frame: pd.DataFrame,
    units: DisplayUnits | None = None,
) -> go.Figure:
    units = _display_units(units)
    flow_values = (
        units.flow_from_m3_s(frame["flow_m3_s"])
        if "flow_m3_s" in frame
        else units.flow_from_l_min(frame["flow_l_min"])
    )
    figure = make_subplots(specs=[[{"secondary_y": True}]])
    figure.add_trace(
        go.Scatter(
            x=units.time_from_s(frame["time_s"]),
            y=flow_values,
            name="流量",
            mode="lines+markers",
            line={"color": _COLORS["blue"], "width": 2},
            marker={"size": 5},
        ),
        secondary_y=False,
    )
    for column, name, color in (
        ("eev_opening", "EEV 开度", _COLORS["light_blue"]),
        ("hot_gas_opening", "热气旁通", _COLORS["red"]),
        ("compressor_speed_fraction", "压缩机转速", _COLORS["pink"]),
    ):
        figure.add_trace(
            go.Scatter(
                x=units.time_from_s(frame["time_s"]),
                y=frame[column],
                name=name,
                mode="lines+markers",
                line={"color": color, "width": 2},
                marker={"size": 5},
            ),
            secondary_y=True,
        )
    figure.update_layout(title="流量与执行器", xaxis_title=f"时间 / {units.time}")
    figure.update_yaxes(
        title_text=f"流量 / {units.flow_axis_label}",
        secondary_y=False,
    )
    figure.update_yaxes(title_text="执行器 / 0–1", range=[0.0, 1.05], secondary_y=True)
    _compact_layout(figure, right_margin=72)
    return figure


def zone_inventory_figure(
    frame: pd.DataFrame,
    units: DisplayUnits | None = None,
) -> go.Figure:
    units = _display_units(units)
    figure = make_subplots(specs=[[{"secondary_y": True}]])
    for column, name, color in (
        ("evaporator_two_phase_fraction", "蒸发器两相区", _COLORS["blue"]),
        ("condenser_superheat_fraction", "冷凝器过热区", _COLORS["light_blue"]),
        ("condenser_two_phase_fraction", "冷凝器两相区", _COLORS["red"]),
    ):
        figure.add_trace(
            go.Scatter(
                x=units.time_from_s(frame["time_s"]),
                y=frame[column],
                name=name,
                mode="lines+markers",
                line={"color": color, "width": 2},
                marker={"size": 5},
            ),
            secondary_y=False,
        )
    figure.add_trace(
        go.Scatter(
            x=units.time_from_s(frame["time_s"]),
            y=frame["refrigerant_mass_kg"],
            name="冷媒库存",
            mode="lines+markers",
            line={"color": _COLORS["pink"], "width": 2, "dash": "dot"},
            marker={"size": 5},
        ),
        secondary_y=True,
    )
    figure.update_layout(
        title="经验固定区段比例与冷媒库存",
        xaxis_title=f"时间 / {units.time}",
    )
    figure.update_yaxes(
        title_text="经验固定区段比例 / 0–1",
        range=[0.0, 1.05],
        secondary_y=False,
    )
    inventory = np.asarray(frame["refrigerant_mass_kg"], dtype=float)
    inventory_min = float(np.nanmin(inventory))
    inventory_max = float(np.nanmax(inventory))
    inventory_center = 0.5 * (inventory_min + inventory_max)
    inventory_span = inventory_max - inventory_min
    minimum_half_span = max(0.01, 0.01 * abs(inventory_center))
    if inventory_span < 2.0 * minimum_half_span:
        inventory_range = (
            max(0.0, inventory_center - minimum_half_span),
            inventory_center + minimum_half_span,
        )
    else:
        padding = max(0.01, 0.10 * inventory_span)
        inventory_range = (
            max(0.0, inventory_min - padding),
            inventory_max + padding,
        )
    figure.update_yaxes(
        title_text="冷媒库存 / kg",
        range=inventory_range,
        tickformat=".3f",
        secondary_y=True,
    )
    _compact_layout(figure, right_margin=72)
    return figure


def has_cycle_point_data(frame: pd.DataFrame) -> bool:
    """Return whether a result contains the complete cycle-point data contract."""

    return not frame.empty and all(
        column in frame.columns for column in CYCLE_POINT_REQUIRED_COLUMNS
    )


def has_load_step_response_data(frame: pd.DataFrame) -> bool:
    """Return whether a result can render the closed-loop step evidence chart."""

    return not frame.empty and all(
        column in frame.columns for column in LOAD_STEP_RESPONSE_REQUIRED_COLUMNS
    )


def _cycle_point_property_spec(
    parameter: str,
    units: DisplayUnits,
) -> tuple[str, str, str, object]:
    specs = {
        "temperature": (
            "temperature_k",
            "温度",
            f"温度 / {units.temperature}",
            units.temperature_from_k,
        ),
        "pressure": (
            "pressure_pa",
            "绝对压力",
            f"压力 / {units.pressure}",
            units.pressure_from_pa,
        ),
        "enthalpy": (
            "enthalpy_j_kg",
            "比焓",
            f"比焓 / {units.enthalpy_axis_label}",
            units.enthalpy_from_j_kg,
        ),
        "density": (
            "density_kg_m3",
            "密度",
            f"密度 / {units.density_axis_label}",
            units.density_from_kg_m3,
        ),
    }
    try:
        return specs[parameter]
    except KeyError as exc:
        supported = ", ".join(specs)
        raise ValueError(
            f"unsupported cycle-point parameter {parameter!r}; expected one of {supported}"
        ) from exc


def _cycle_point_values(
    frame: pd.DataFrame,
    *,
    prefix: str,
    suffix: str,
    transform,
) -> np.ndarray:
    values = np.asarray(transform(frame[f"{prefix}_{suffix}"]), dtype=float)
    if prefix in {
        "compressor_suction",
        "compressor_discharge",
        "condenser_inlet",
        "low_stage_suction",
        "low_stage_discharge",
        "intercooler_inlet",
        "intercooler_outlet",
        "high_stage_suction",
        "high_stage_discharge",
    }:
        values = np.where(
            frame["compressor_path_active"].to_numpy(dtype=bool),
            values,
            np.nan,
        )
    return values


def cycle_point_detail_figure(
    frame: pd.DataFrame,
    units: DisplayUnits | None = None,
    *,
    view: str = "whole_system",
    parameter: str = "temperature",
    component: str = "compressor",
) -> go.Figure:
    """Plot one selectable cycle-point property for the whole unit or one component."""

    units = _display_units(units)
    suffix, parameter_label, y_axis_title, transform = _cycle_point_property_spec(
        parameter,
        units,
    )
    two_stage_frame = bool(
        "cycle_mode" in frame
        and frame["cycle_mode"].astype(str).eq("two_stage_compression").any()
    )
    if view == "whole_system":
        if two_stage_frame:
            points = _TWO_STAGE_WHOLE_SYSTEM_POINTS
        elif parameter == "pressure":
            points = (
                (
                    "evaporator_outlet",
                    "低压侧 P4→P1（蒸发器侧）",
                    _COLORS["blue"],
                ),
                (
                    "condenser_outlet",
                    "高压侧 P2→P3（冷凝器侧）",
                    _COLORS["red"],
                ),
            )
        elif parameter == "enthalpy":
            points = (
                _CYCLE_WHOLE_SYSTEM_POINTS[0],
                _CYCLE_WHOLE_SYSTEM_POINTS[1],
                (
                    "condenser_outlet",
                    "P3=P4 节流前后共同比焓",
                    _COLORS["green"],
                ),
            )
        else:
            points = _CYCLE_WHOLE_SYSTEM_POINTS
        title = f"整机制冷循环连接点{parameter_label}"
    elif view == "component":
        try:
            component_label, inlet, outlet = _CYCLE_COMPONENT_BY_KEY[component]
        except KeyError as exc:
            supported = ", ".join(_CYCLE_COMPONENT_BY_KEY)
            raise ValueError(
                f"unsupported cycle-point component {component!r}; expected one of {supported}"
            ) from exc
        if parameter == "pressure" and component == "condenser":
            points = (
                (
                    "condenser_outlet",
                    "冷凝压力（进出口共用）",
                    _COLORS["green"],
                ),
            )
        elif parameter == "pressure" and component == "evaporator":
            points = (
                (
                    "evaporator_outlet",
                    "蒸发压力（进出口共用）",
                    _COLORS["blue"],
                ),
            )
        elif parameter == "enthalpy" and component == "eev":
            points = (
                (
                    "eev_inlet",
                    "节流前后共同比焓 P3=P4",
                    _COLORS["green"],
                ),
            )
        else:
            points = (
                (
                    inlet[0],
                    f"{component_label}{inlet[1]}",
                    _CYCLE_POINT_COLOR_BY_PREFIX[inlet[0]],
                ),
                (
                    outlet[0],
                    f"{component_label}{outlet[1]}",
                    _CYCLE_POINT_COLOR_BY_PREFIX[outlet[0]],
                ),
            )
        title = f"{component_label}{parameter_label}时序"
    else:
        raise ValueError(
            f"unsupported cycle-point view {view!r}; expected 'whole_system' or 'component'"
        )

    temperature_differences: tuple[tuple[str, str, str], ...] = ()
    if parameter == "temperature":
        if view == "whole_system":
            temperature_differences = (
                ("superheat_k", "蒸发器出口过热度", _COLORS["orange"]),
                ("subcool_k", "冷凝器出口过冷度", _COLORS["light_blue"]),
            )
        elif component == "evaporator":
            temperature_differences = (
                ("superheat_k", "蒸发器出口过热度", _COLORS["orange"]),
            )
        elif component == "condenser":
            temperature_differences = (
                ("subcool_k", "冷凝器出口过冷度", _COLORS["light_blue"]),
            )
        if (
            (view == "whole_system" or component == "evaporator")
            and "eev_superheat_setpoint_k" in frame
        ):
            temperature_differences += (
                ("eev_superheat_setpoint_k", "EEV 过热度设定", _COLORS["purple"]),
                ("eev_low_superheat_close_k", "低过热关阀线", _COLORS["red"]),
                ("eev_low_superheat_reopen_k", "低过热恢复线", _COLORS["green"]),
            )

    required_columns = (
        "time_s",
        "compressor_path_active",
        *tuple(f"{prefix}_{suffix}" for prefix, _, _ in points),
        *tuple(column for column, _, _ in temperature_differences),
    )
    _validate_cloud_frame(
        frame,
        required_columns=required_columns,
        chart_name=title,
    )

    has_temperature_difference_axis = bool(temperature_differences)
    figure = (
        make_subplots(specs=[[{"secondary_y": True}]])
        if has_temperature_difference_axis
        else go.Figure()
    )
    time_values = units.time_from_s(frame["time_s"])
    quantity_name, quantity_unit = y_axis_title.split(" / ", maxsplit=1)
    for prefix, trace_name, color in points:
        trace = go.Scatter(
            x=time_values,
            y=_cycle_point_values(
                frame,
                prefix=prefix,
                suffix=suffix,
                transform=transform,
            ),
            name=trace_name,
            mode="lines",
            line={"color": color, "width": 2},
            connectgaps=False,
            hovertemplate=(
                f"{trace_name}<br>时间=%{{x:.3f}} {units.time}<br>"
                f"{quantity_name}=%{{y:.3f}} {quantity_unit}<extra></extra>"
            ),
        )
        if has_temperature_difference_axis:
            figure.add_trace(trace, secondary_y=False)
        else:
            figure.add_trace(trace)
    for column, trace_name, color in temperature_differences:
        figure.add_trace(
            go.Scatter(
                x=time_values,
                y=np.asarray(frame[column], dtype=float),
                name=trace_name,
                mode="lines",
                line={"color": color, "width": 2, "dash": "dash"},
                connectgaps=False,
                hovertemplate=(
                    f"{trace_name}<br>时间=%{{x:.3f}} {units.time}<br>"
                    "温差=%{y:.3f} ℃<extra></extra>"
                ),
            ),
            secondary_y=True,
        )
    figure.update_layout(
        title=title,
        xaxis_title=f"时间 / {units.time}",
        yaxis_title=y_axis_title,
    )
    if has_temperature_difference_axis:
        figure.update_yaxes(title_text=y_axis_title, secondary_y=False)
        figure.update_yaxes(
            title_text="温差 / ℃",
            secondary_y=True,
            showgrid=False,
        )
    _compact_layout(
        figure,
        height=500 if has_temperature_difference_axis else 470,
        right_margin=84 if has_temperature_difference_axis else 36,
        left_margin=78,
    )
    figure.update_layout(
        margin={
            "l": 78,
            "r": 84 if has_temperature_difference_axis else 36,
            "t": 136 if has_temperature_difference_axis else 116,
            "b": 58,
        },
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0.0,
            "font": {"size": 11},
        },
    )
    return figure


def _cycle_point_small_multiples(
    frame: pd.DataFrame,
    *,
    suffix: str,
    title: str,
    y_axis_title: str,
    transform,
    units: DisplayUnits,
) -> go.Figure:
    required_columns = (
        "time_s",
        "compressor_path_active",
        *tuple(
            f"{prefix}_{suffix}"
            for _, inlet, outlet in CYCLE_POINT_COMPONENTS
            for prefix, _, _ in (inlet, outlet)
        ),
    )
    _validate_cloud_frame(
        frame,
        required_columns=required_columns,
        chart_name=title,
    )
    figure = make_subplots(
        rows=2,
        cols=2,
        shared_xaxes=True,
        subplot_titles=[item[0] for item in CYCLE_POINT_COMPONENTS],
        horizontal_spacing=0.10,
        vertical_spacing=0.16,
    )
    time_values = units.time_from_s(frame["time_s"])
    for index, (component, inlet, outlet) in enumerate(CYCLE_POINT_COMPONENTS):
        row = index // 2 + 1
        column = index % 2 + 1
        for prefix, endpoint, color in (inlet, outlet):
            plotted_values = _cycle_point_values(
                frame,
                prefix=prefix,
                suffix=suffix,
                transform=transform,
            )
            figure.add_trace(
                go.Scatter(
                    x=time_values,
                    y=plotted_values,
                    name=f"{component}{endpoint}",
                    mode="lines",
                    line={"color": color, "width": 2},
                    connectgaps=False,
                    hovertemplate=(
                        f"{component}{endpoint}<br>时间=%{{x:.3f}} {units.time}<br>"
                        f"{y_axis_title.split(' / ')[0]}=%{{y:.3f}}"
                        f" {y_axis_title.split(' / ')[1]}<extra></extra>"
                    ),
                ),
                row=row,
                col=column,
            )
        figure.update_yaxes(title_text=y_axis_title, row=row, col=column)
        if row == 2:
            figure.update_xaxes(
                title_text=f"时间 / {units.time}",
                row=row,
                col=column,
            )
    figure.update_layout(title=title)
    _compact_layout(figure, height=680, right_margin=36, left_margin=76)
    figure.update_layout(
        margin={"l": 76, "r": 36, "t": 150, "b": 64},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.08,
            "xanchor": "left",
            "x": 0.0,
            "font": {"size": 11},
            "traceorder": "normal",
        },
    )
    return figure


def cycle_point_temperature_figure(
    frame: pd.DataFrame,
    units: DisplayUnits | None = None,
) -> go.Figure:
    """Plot compressor, heat-exchanger and EEV temperatures as small multiples."""

    units = _display_units(units)
    return _cycle_point_small_multiples(
        frame,
        suffix="temperature_k",
        title="制冷循环各点温度",
        y_axis_title=f"温度 / {units.temperature}",
        transform=units.temperature_from_k,
        units=units,
    )


def cycle_point_pressure_figure(
    frame: pd.DataFrame,
    units: DisplayUnits | None = None,
) -> go.Figure:
    """Plot absolute pressure at every named cycle connection."""

    units = _display_units(units)
    return _cycle_point_small_multiples(
        frame,
        suffix="pressure_pa",
        title="制冷循环各点绝对压力",
        y_axis_title=f"压力 / {units.pressure}",
        transform=units.pressure_from_pa,
        units=units,
    )


def cycle_point_enthalpy_figure(
    frame: pd.DataFrame,
    units: DisplayUnits | None = None,
) -> go.Figure:
    """Plot specific enthalpy at every named cycle connection."""

    units = _display_units(units)
    return _cycle_point_small_multiples(
        frame,
        suffix="enthalpy_j_kg",
        title="制冷循环各点比焓",
        y_axis_title=f"比焓 / {units.enthalpy_axis_label}",
        transform=units.enthalpy_from_j_kg,
        units=units,
    )


def cycle_point_density_figure(
    frame: pd.DataFrame,
    units: DisplayUnits | None = None,
) -> go.Figure:
    """Plot refrigerant density at every named cycle connection."""

    units = _display_units(units)
    return _cycle_point_small_multiples(
        frame,
        suffix="density_kg_m3",
        title="制冷循环各点密度",
        y_axis_title=f"密度 / {units.density_axis_label}",
        transform=units.density_from_kg_m3,
        units=units,
    )


def refrigerant_flow_quality_figure(
    frame: pd.DataFrame,
    units: DisplayUnits | None = None,
) -> go.Figure:
    """Plot compressor/EEV mass flow and the two-phase valve-outlet quality."""

    required_columns = (
        "time_s",
        "compressor_refrigerant_mass_flow_kg_s",
        "eev_refrigerant_mass_flow_kg_s",
        "eev_outlet_vapor_quality",
    )
    _validate_cloud_frame(
        frame,
        required_columns=required_columns,
        chart_name="冷媒质量流量与节流后干度",
    )
    units = _display_units(units)
    figure = make_subplots(specs=[[{"secondary_y": True}]])
    time_values = units.time_from_s(frame["time_s"])
    for column, name, color in (
        (
            "compressor_refrigerant_mass_flow_kg_s",
            "压缩机冷媒流量",
            _COLORS["blue"],
        ),
        ("eev_refrigerant_mass_flow_kg_s", "EEV 冷媒流量", _COLORS["red"]),
    ):
        figure.add_trace(
            go.Scatter(
                x=time_values,
                y=units.mass_flow_from_kg_s(frame[column]),
                name=name,
                mode="lines",
                line={"color": color, "width": 2},
                connectgaps=False,
            ),
            secondary_y=False,
        )
    figure.add_trace(
        go.Scatter(
            x=time_values,
            y=frame["eev_outlet_vapor_quality"],
            name="EEV 阀后干度（两相时）",
            mode="lines",
            line={"color": _COLORS["green"], "width": 2, "dash": "dot"},
            connectgaps=False,
        ),
        secondary_y=True,
    )
    figure.update_layout(
        title="冷媒质量流量与节流后干度",
        xaxis_title=f"时间 / {units.time}",
    )
    figure.update_yaxes(
        title_text=f"冷媒质量流量 / {units.mass_flow_axis_label}",
        rangemode="tozero",
        secondary_y=False,
    )
    figure.update_yaxes(
        title_text="干度 / 0–1",
        range=[0.0, 1.05],
        secondary_y=True,
    )
    _compact_layout(figure, right_margin=78)
    return figure


def two_stage_compression_figure(
    frame: pd.DataFrame,
    units: DisplayUnits | None = None,
) -> go.Figure:
    """Show the evidence unique to the equivalent two-stage compression path."""

    required_columns = (
        "time_s",
        "low_pressure_pa",
        "intermediate_pressure_pa",
        "high_pressure_pa",
        "low_stage_compressor_power_w",
        "high_stage_compressor_power_w",
        "intercooler_heat_rejection_w",
        "low_stage_discharge_temperature_k",
        "high_stage_discharge_temperature_k",
        "low_stage_refrigerant_mass_flow_kg_s",
        "high_stage_refrigerant_mass_flow_kg_s",
    )
    _validate_cloud_frame(
        frame,
        required_columns=required_columns,
        chart_name="双级压缩专属状态",
    )
    units = _display_units(units)
    time_values = units.time_from_s(frame["time_s"])
    figure = make_subplots(
        rows=2,
        cols=2,
        shared_xaxes=True,
        subplot_titles=(
            "两段压缩功与级间排热",
            "低 / 中 / 高压力级（中间动态库存）",
            "一级与二级排气温度",
            "两级独立质量流",
        ),
        horizontal_spacing=0.12,
        vertical_spacing=0.20,
    )
    power_series: list[tuple[np.ndarray, str, str]] = []
    for column, name, color, dash in (
        ("low_stage_compressor_power_w", "一级压缩功", _COLORS["blue"], "solid"),
        ("high_stage_compressor_power_w", "二级压缩功", _COLORS["purple"], "solid"),
        ("intercooler_heat_rejection_w", "中冷器排热", _COLORS["orange"], "dash"),
    ):
        values = np.asarray(frame[column], dtype=float) / 1000.0
        power_series.append((values, name, color))
        figure.add_trace(
            go.Scatter(
                x=time_values,
                y=values,
                name=name,
                mode="lines",
                line={"color": color, "width": 2, "dash": dash},
                connectgaps=False,
                hoverinfo="skip",
                hovertemplate=(
                    f"{name}<br>时间=%{{x:.3f}} {units.time}<br>功率=%{{y:.3f}} kW<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )
    _add_value_sorted_hover_traces(
        figure,
        time_values=np.asarray(time_values, dtype=float),
        series=tuple(power_series),
        row=1,
        col=1,
        group="power",
        quantity_label="功率",
        unit="kW",
        decimals=3,
    )

    pressure_series: list[tuple[np.ndarray, str, str]] = []
    for column, name, color in (
        ("low_pressure_pa", "低压", _COLORS["blue"]),
        ("intermediate_pressure_pa", "中间压力（动态）", _COLORS["orange"]),
        ("high_pressure_pa", "高压", _COLORS["red"]),
    ):
        values = np.asarray(units.pressure_from_pa(frame[column]), dtype=float)
        pressure_series.append((values, name, color))
        figure.add_trace(
            go.Scatter(
                x=time_values,
                y=values,
                name=name,
                mode="lines",
                line={"color": color, "width": 2},
                connectgaps=False,
                hoverinfo="skip",
                hovertemplate=(
                    f"{name}<br>时间=%{{x:.3f}} {units.time}<br>"
                    f"压力=%{{y:.3f}} {units.pressure}<extra></extra>"
                ),
            ),
            row=1,
            col=2,
        )
    _add_value_sorted_hover_traces(
        figure,
        time_values=np.asarray(time_values, dtype=float),
        series=tuple(pressure_series),
        row=1,
        col=2,
        group="pressure",
        quantity_label="压力",
        unit=units.pressure,
        decimals=3,
    )

    temperature_series: list[tuple[np.ndarray, str, str]] = []
    for column, name, color in (
        ("low_stage_discharge_temperature_k", "一级排气", _COLORS["orange"]),
        ("high_stage_discharge_temperature_k", "二级排气", _COLORS["red"]),
    ):
        values = np.asarray(units.temperature_from_k(frame[column]), dtype=float)
        temperature_series.append((values, name, color))
        figure.add_trace(
            go.Scatter(
                x=time_values,
                y=values,
                name=name,
                mode="lines",
                line={"color": color, "width": 2},
                connectgaps=False,
                hoverinfo="skip",
                hovertemplate=(
                    f"{name}<br>时间=%{{x:.3f}} {units.time}<br>"
                    f"温度=%{{y:.3f}} {units.temperature}<extra></extra>"
                ),
            ),
            row=2,
            col=1,
        )
    _add_value_sorted_hover_traces(
        figure,
        time_values=np.asarray(time_values, dtype=float),
        series=tuple(temperature_series),
        row=2,
        col=1,
        group="temperature",
        quantity_label="温度",
        unit=units.temperature,
        decimals=3,
    )

    mass_flow_series: list[tuple[np.ndarray, str, str]] = []
    for column, name, color, dash in (
        ("low_stage_refrigerant_mass_flow_kg_s", "一级质量流", _COLORS["blue"], "solid"),
        ("high_stage_refrigerant_mass_flow_kg_s", "二级质量流", _COLORS["green"], "dash"),
    ):
        values = np.asarray(units.mass_flow_from_kg_s(frame[column]), dtype=float)
        mass_flow_series.append((values, name, color))
        figure.add_trace(
            go.Scatter(
                x=time_values,
                y=values,
                name=name,
                mode="lines",
                line={"color": color, "width": 2, "dash": dash},
                connectgaps=False,
                hoverinfo="skip",
                hovertemplate=(
                    f"{name}<br>时间=%{{x:.3f}} {units.time}<br>"
                    f"质量流量=%{{y:.4f}} {units.mass_flow}<extra></extra>"
                ),
            ),
            row=2,
            col=2,
        )
    _add_value_sorted_hover_traces(
        figure,
        time_values=np.asarray(time_values, dtype=float),
        series=tuple(mass_flow_series),
        row=2,
        col=2,
        group="mass_flow",
        quantity_label="质量流量",
        unit=units.mass_flow,
        decimals=4,
    )
    figure.update_yaxes(title_text="功率 / kW", row=1, col=1)
    figure.update_yaxes(title_text=f"压力 / {units.pressure}", row=1, col=2)
    figure.update_yaxes(title_text=f"温度 / {units.temperature}", row=2, col=1)
    figure.update_yaxes(title_text=f"质量流量 / {units.mass_flow}", row=2, col=2)
    figure.update_xaxes(title_text=f"时间 / {units.time}", row=2, col=1)
    figure.update_xaxes(title_text=f"时间 / {units.time}", row=2, col=2)
    figure.update_layout(title="双级压缩集总动态状态（有限中间库存）")
    _compact_layout(figure, height=680, left_margin=78, right_margin=40)
    figure.update_layout(
        margin={"l": 78, "r": 40, "t": 145, "b": 64},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.07,
            "xanchor": "left",
            "x": 0.0,
            "font": {"size": 10.5},
        },
    )
    return figure


def load_step_response_figure(
    frame: pd.DataFrame,
    units: DisplayUnits | None = None,
    event_time_s: float | None = None,
) -> go.Figure:
    """Show response direction plus the heat-storage evidence for true settling."""

    _validate_cloud_frame(
        frame,
        required_columns=LOAD_STEP_RESPONSE_REQUIRED_COLUMNS,
        chart_name="负载阶跃响应证据图",
    )
    units = _display_units(units)
    time = units.time_from_s(frame["time_s"])
    heat_path_columns = {
        "load_to_coolant_heat_w",
        "coolant_to_evaporator_heat_w",
        "load_storage_power_w",
        "cold_side_storage_power_w",
    }
    has_heat_path = heat_path_columns.issubset(frame.columns)
    row_count = 4 if has_heat_path else 3
    titles = ["热负载与制冷能力", "PID 与执行器", "冷媒质量流量"]
    if has_heat_path:
        titles.append("热量去向与储热功率")
    figure = make_subplots(
        rows=row_count,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=tuple(titles),
    )

    def add_trace(row: int, y, name: str, color: str, *, dash: str = "solid") -> None:
        figure.add_trace(
            go.Scatter(
                x=time,
                y=y,
                name=name,
                mode="lines",
                line={"color": color, "width": 2, "dash": dash},
                connectgaps=False,
            ),
            row=row,
            col=1,
        )

    add_trace(1, frame["load_power_w"] / 1000.0, "热负载", _COLORS["orange"])
    add_trace(1, frame["evaporator_heat_w"] / 1000.0, "蒸发器制冷能力", _COLORS["blue"])
    add_trace(2, frame["pid_output"] * 100.0, "PID 制冷需求", _COLORS["purple"])
    add_trace(2, frame["eev_opening"] * 100.0, "EEV 实际开度", _COLORS["light_blue"])
    if "eev_target_opening" in frame:
        add_trace(
            2,
            frame["eev_target_opening"] * 100.0,
            "EEV 过热度目标开度",
            _COLORS["green"],
            dash="dot",
        )
    add_trace(
        2,
        frame["compressor_speed_fraction"] * 100.0,
        "压缩机实际转速比例",
        _COLORS["pink"],
    )
    if "compressor_speed_target_fraction" in frame:
        add_trace(
            2,
            frame["compressor_speed_target_fraction"] * 100.0,
            "压缩机目标转速比例",
            _COLORS["red"],
            dash="dot",
        )
    add_trace(
        3,
        units.mass_flow_from_kg_s(
            frame["compressor_refrigerant_mass_flow_kg_s"]
        ),
        "压缩机冷媒流量",
        _COLORS["blue"],
    )
    add_trace(
        3,
        units.mass_flow_from_kg_s(frame["eev_refrigerant_mass_flow_kg_s"]),
        "EEV 冷媒流量",
        _COLORS["red"],
    )
    if has_heat_path:
        add_trace(
            4,
            frame["load_to_coolant_heat_w"] / 1000.0,
            "负载→冷却液",
            _COLORS["orange"],
        )
        add_trace(
            4,
            frame["coolant_to_evaporator_heat_w"] / 1000.0,
            "冷却液→蒸发器",
            _COLORS["blue"],
        )
        add_trace(
            4,
            frame["load_storage_power_w"] / 1000.0,
            "负载实体储热",
            _COLORS["red"],
            dash="dot",
        )
        add_trace(
            4,
            frame["cold_side_storage_power_w"] / 1000.0,
            "冷侧总储热",
            _COLORS["purple"],
            dash="dot",
        )
    if event_time_s is not None and np.isfinite(float(event_time_s)):
        event_x = float(units.time_from_s(event_time_s))
        figure.add_vline(
            x=event_x,
            line_dash="dash",
            line_color="#57606a",
            line_width=1.5,
        )
        figure.add_annotation(
            x=event_x,
            y=1.0,
            xref="x",
            yref="paper",
            text="负载阶跃",
            showarrow=False,
            xanchor="left",
            yanchor="bottom",
            font={"color": "#57606a"},
        )
    figure.update_yaxes(title_text="功率 / kW", row=1, col=1)
    figure.update_yaxes(title_text="需求或比例 / %", range=[0.0, 105.0], row=2, col=1)
    figure.update_yaxes(
        title_text=f"冷媒质量流量 / {units.mass_flow_axis_label}",
        row=3,
        col=1,
    )
    if has_heat_path:
        figure.update_yaxes(title_text="功率 / kW", row=4, col=1)
    figure.update_xaxes(
        title_text=f"时间 / {units.time}",
        row=row_count,
        col=1,
    )
    figure.update_layout(
        title="负载阶跃闭环响应证据",
        template="plotly_white",
        height=900 if has_heat_path else 720,
        margin={"l": 78, "r": 30, "t": 100, "b": 60},
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.08, "x": 0.0},
        hoverlabel={"namelength": -1},
    )
    return figure
