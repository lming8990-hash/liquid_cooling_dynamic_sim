"""Compact Plotly figures used by the desktop-style overview dashboard.

The builders in this module deliberately have no Streamlit dependency.  They
consume only the public simulation frame, configuration and display-unit
objects, so the dashboard remains a presentation layer over recorded results.
"""

from __future__ import annotations

from math import isfinite
from typing import Any, Callable

import pandas as pd
import plotly.graph_objects as go
from plotly.colors import sample_colorscale
from plotly.subplots import make_subplots

from .config import SimulationConfig
from .display_units import DisplayUnits


_BLUE = "#0968F0"
_LIGHT_BLUE = "#73BDF2"
_GREEN = "#22C55E"
_DARK_GREEN = "#16803B"
_ORANGE = "#F97316"
_DARK_ORANGE = "#D97706"
_PURPLE = "#7C3AED"
_RED = "#EF4444"
_DARK_RED = "#DC2626"
_TEXT = "#0F172A"
_MUTED = "#64748B"
_BORDER = "#DCE3EC"
_GRID = "#E7EDF4"

_LOOP_COLORSCALE: list[list[Any]] = [
    [0.00, "#0B4BE8"],
    [0.20, "#1D82F7"],
    [0.40, "#27C8B0"],
    [0.60, "#D6E637"],
    [0.78, "#F59E0B"],
    [1.00, "#DC2626"],
]


def _display_units(units: DisplayUnits | None) -> DisplayUnits:
    return units if units is not None else DisplayUnits()


def _base_layout(figure: go.Figure, *, height: int) -> None:
    figure.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={
            "family": 'Inter, "Segoe UI", "Microsoft YaHei UI", sans-serif',
            "color": _TEXT,
            "size": 12,
        },
        hoverlabel={"namelength": -1},
    )


def _add_box(
    figure: go.Figure,
    *,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    text: str,
    color: str,
    fill: str,
    font_size: float = 11,
) -> None:
    figure.add_shape(
        type="rect",
        x0=x0,
        x1=x1,
        y0=y0,
        y1=y1,
        line={"color": color, "width": 1.4},
        fillcolor=fill,
        layer="below",
    )
    figure.add_annotation(
        x=(x0 + x1) / 2.0,
        y=(y0 + y1) / 2.0,
        text=text,
        showarrow=False,
        align="center",
        font={"size": font_size, "color": _TEXT},
    )


def _add_arrow(
    figure: go.Figure,
    *,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str,
    width: float = 1.8,
) -> None:
    figure.add_annotation(
        x=x1,
        y=y1,
        ax=x0,
        ay=y0,
        xref="x",
        yref="y",
        axref="x",
        ayref="y",
        text="",
        showarrow=True,
        arrowhead=2,
        arrowsize=1.0,
        arrowwidth=width,
        arrowcolor=color,
    )


def system_architecture_figure(
    config: SimulationConfig | None = None,
) -> go.Figure:
    """Return the active liquid/refrigerant/control/protection architecture.

    The first liquid-side node follows the configured topology.  A bypassed
    tank is never drawn as an active mixed vessel: the diagram instead shows
    the finite equivalent liquid inventory retained by the direct loop.
    """

    figure = go.Figure()

    tank_in_loop = True if config is None else config.tank.in_loop
    if tank_in_loop:
        liquid_inventory_text = "混合水箱"
        liquid_loop_title = "液体回路 · 水箱参与"
        if config is not None:
            liquid_inventory_text += f"<br>{config.tank.volume_m3 * 1000.0:g} L"
    else:
        direct_volume_l = config.tank.direct_loop_volume_m3 * 1000.0
        liquid_inventory_text = f"直通回路<br>等效库存 {direct_volume_l:g} L"
        liquid_loop_title = "液体回路 · 水箱旁通"

    liquid_boxes = (
        (0.35, 1.80, liquid_inventory_text),
        (2.05, 3.50, "循环泵<br>H-Q · 惯性"),
        (3.75, 5.20, "热负载"),
        (5.45, 7.25, "蒸发器<br>液侧"),
    )
    refrigerant_boxes = (
        (0.35, 1.80, "压缩机"),
        (2.05, 3.50, "冷凝器<br>三分区"),
        (3.75, 5.20, "EEV<br>过热控制"),
        (5.45, 7.25, "蒸发器<br>两相 / 过热"),
    )
    for x0, x1, text in liquid_boxes:
        _add_box(
            figure,
            x0=x0,
            x1=x1,
            y0=4.25,
            y1=5.07,
            text=text,
            color=_BLUE,
            fill="#F5F9FF",
        )
    for x0, x1, text in refrigerant_boxes:
        _add_box(
            figure,
            x0=x0,
            x1=x1,
            y0=1.75,
            y1=2.57,
            text=text,
            color=_DARK_ORANGE,
            fill="#FFFAEF",
        )
    _add_box(
        figure,
        x0=7.85,
        x1=9.70,
        y0=4.10,
        y1=5.22,
        text=(
            "水箱温度 PID<br>启停逻辑"
            if tank_in_loop
            else "供液温度 PID<br>启停逻辑"
        ),
        color=_DARK_GREEN,
        fill="#F1FBF4",
    )
    _add_box(
        figure,
        x0=7.85,
        x1=9.70,
        y0=1.52,
        y1=2.82,
        text="低流量 · 防冻<br>高 / 低压保护<br><b>最终否决</b>",
        color=_DARK_RED,
        fill="#FFF5F5",
        font_size=10.5,
    )

    for row_y, color in ((4.66, _BLUE), (2.16, _DARK_ORANGE)):
        for x0, x1 in ((1.80, 2.05), (3.50, 3.75), (5.20, 5.45)):
            _add_arrow(
                figure,
                x0=x0,
                y0=row_y,
                x1=x1,
                y1=row_y,
                color=color,
            )

    # Recorded return paths: these are connectors only, not simulated data.
    figure.add_shape(
        type="line",
        x0=5.55,
        x1=5.55,
        y0=4.25,
        y1=3.48,
        line={"color": _BLUE, "width": 1.8},
    )
    figure.add_shape(
        type="line",
        x0=5.55,
        x1=1.08,
        y0=3.48,
        y1=3.48,
        line={"color": _BLUE, "width": 1.8},
    )
    _add_arrow(
        figure,
        x0=1.08,
        y0=3.48,
        x1=1.08,
        y1=4.25,
        color=_BLUE,
    )
    figure.add_shape(
        type="line",
        x0=6.10,
        x1=6.10,
        y0=1.75,
        y1=1.08,
        line={"color": _DARK_ORANGE, "width": 1.8},
    )
    figure.add_shape(
        type="line",
        x0=6.10,
        x1=1.08,
        y0=1.08,
        y1=1.08,
        line={"color": _DARK_ORANGE, "width": 1.8},
    )
    _add_arrow(
        figure,
        x0=1.08,
        y0=1.08,
        x1=1.08,
        y1=1.75,
        color=_DARK_ORANGE,
    )

    # The evaporator wall is an explicit shared thermal-storage node.  During
    # a transient, the liquid-to-wall and wall-to-refrigerant heat rates need
    # not match: Q_lw - Q_wr = C_wall * dT_wall/dt.  Both connectors are heat
    # flows only and remain distinct from the blue/orange mass-flow paths.
    _add_box(
        figure,
        x0=5.72,
        x1=6.98,
        y0=3.10,
        y1=3.64,
        text="蒸发器壁<br>C_wall",
        color=_PURPLE,
        fill="#F7F2FF",
        font_size=10,
    )
    _add_arrow(
        figure,
        x0=6.35,
        y0=4.22,
        x1=6.35,
        y1=3.67,
        color=_PURPLE,
        width=2.2,
    )
    _add_arrow(
        figure,
        x0=6.35,
        y0=3.07,
        x1=6.35,
        y1=2.60,
        color=_PURPLE,
        width=2.2,
    )
    figure.add_annotation(
        x=6.48,
        y=3.93,
        text="<b>Q_lw</b>",
        showarrow=False,
        xanchor="left",
        font={"size": 10, "color": _PURPLE},
    )
    figure.add_annotation(
        x=6.48,
        y=2.84,
        text="<b>Q_wr</b>",
        showarrow=False,
        xanchor="left",
        font={"size": 10, "color": _PURPLE},
    )

    _add_arrow(
        figure,
        x0=7.25,
        y0=4.66,
        x1=7.85,
        y1=4.66,
        color=_DARK_GREEN,
    )
    _add_arrow(
        figure,
        x0=8.78,
        y0=4.10,
        x1=8.78,
        y1=2.82,
        color=_DARK_GREEN,
    )
    _add_arrow(
        figure,
        x0=7.85,
        y0=2.17,
        x1=7.25,
        y1=2.17,
        color=_DARK_RED,
        width=2.0,
    )

    figure.add_annotation(
        x=0.35,
        y=5.40,
        text=f"<b>{liquid_loop_title}</b>",
        showarrow=False,
        xanchor="left",
        font={"size": 11.5, "color": _BLUE},
    )
    figure.add_annotation(
        x=0.35,
        y=2.94,
        text="<b>制冷剂回路</b>",
        showarrow=False,
        xanchor="left",
        font={"size": 11.5, "color": _DARK_ORANGE},
    )
    figure.add_annotation(
        x=5.0,
        y=0.42,
        text=(
            "壁面储热：Q_lw − Q_wr = C_wall · dT_wall/dt"
            "<br>两回路仅换热、质量不相通；保护拥有最终否决权"
        ),
        showarrow=False,
        xanchor="center",
        align="center",
        font={"size": 9.5, "color": _MUTED},
        bgcolor="#F8FAFC",
        bordercolor=_BORDER,
        borderwidth=1,
        borderpad=5,
    )

    figure.update_xaxes(range=[0.0, 10.0], visible=False, fixedrange=True)
    figure.update_yaxes(range=[0.0, 5.75], visible=False, fixedrange=True)
    _base_layout(figure, height=330)
    figure.update_layout(
        margin={"l": 8, "r": 8, "t": 4, "b": 4},
        showlegend=False,
        dragmode=False,
    )
    return figure


def _numeric_series(frame: pd.DataFrame, column: str) -> pd.Series | None:
    if column not in frame.columns:
        return None
    values = pd.to_numeric(frame[column], errors="coerce")
    if values.notna().sum() == 0:
        return None
    return values


def _converted_series(
    values: pd.Series,
    converter: Callable[[Any], Any],
) -> pd.Series:
    return pd.Series(converter(values), index=values.index, dtype=float)


def overview_key_curve_figure(
    frame: pd.DataFrame,
    config: SimulationConfig,
    units: DisplayUnits | None = None,
) -> go.Figure:
    """Plot only available recorded dashboard variables on two y axes.

    Missing result columns are skipped.  In particular, this function never
    substitutes nominal flow or actuator commands for absent measured states.
    The setpoint is the effective configuration value and is drawn only over
    time samples that actually exist in ``frame``.
    """

    units = _display_units(units)
    figure = make_subplots(specs=[[{"secondary_y": True}]])
    time_s = _numeric_series(frame, "time_s")
    if frame.empty or time_s is None:
        figure.add_annotation(
            text="无可用时序数据：需要实际 time_s 记录",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font={"color": _MUTED, "size": 13},
        )
    else:
        time_values = _converted_series(time_s, units.time_from_s)

        tank_k = _numeric_series(frame, "tank_temperature_k")
        if tank_k is not None:
            control_temperature_label = (
                "水箱温度" if config.tank.in_loop else "回路供液温度"
            )
            figure.add_trace(
                go.Scatter(
                    x=time_values,
                    y=_converted_series(tank_k, units.temperature_from_k),
                    name=control_temperature_label,
                    mode="lines",
                    line={"color": _BLUE, "width": 2.0},
                    connectgaps=False,
                    hovertemplate=(
                        f"{control_temperature_label}=%{{y:.3f}} "
                        f"{units.temperature}<extra></extra>"
                    ),
                ),
                secondary_y=False,
            )
        setpoint = float(units.temperature_from_k(config.tank.setpoint_k))
        figure.add_trace(
            go.Scatter(
                x=time_values,
                y=pd.Series(setpoint, index=time_values.index, dtype=float),
                name="设定温度",
                mode="lines",
                line={"color": _GREEN, "width": 1.7, "dash": "dash"},
                hovertemplate=(
                    f"设定温度=%{{y:.3f}} {units.temperature}<extra></extra>"
                ),
            ),
            secondary_y=False,
        )

        flow_m3_s = _numeric_series(frame, "flow_m3_s")
        flow_l_min = _numeric_series(frame, "flow_l_min")
        if flow_m3_s is not None:
            flow_values = _converted_series(flow_m3_s, units.flow_from_m3_s)
        elif flow_l_min is not None:
            flow_values = _converted_series(flow_l_min, units.flow_from_l_min)
        else:
            flow_values = None
        if flow_values is not None:
            figure.add_trace(
                go.Scatter(
                    x=time_values,
                    y=flow_values,
                    name="流量",
                    mode="lines",
                    line={"color": _ORANGE, "width": 1.8},
                    connectgaps=False,
                    hovertemplate=(
                        f"流量=%{{y:.3f}} {units.flow}<extra></extra>"
                    ),
                ),
                secondary_y=True,
            )

        compressor_fraction = _numeric_series(frame, "compressor_speed_fraction")
        compressor_percent = _numeric_series(frame, "compressor_speed_percent")
        if compressor_fraction is not None:
            compressor_values = compressor_fraction * 100.0
        else:
            compressor_values = compressor_percent
        if compressor_values is not None:
            figure.add_trace(
                go.Scatter(
                    x=time_values,
                    y=compressor_values,
                    name="压缩机转速",
                    mode="lines",
                    line={"color": _PURPLE, "width": 1.8},
                    connectgaps=False,
                    hovertemplate="压缩机转速=%{y:.2f} %<extra></extra>",
                ),
                secondary_y=False,
            )

        eev_fraction = _numeric_series(frame, "eev_opening")
        eev_percent = _numeric_series(frame, "eev_opening_percent")
        if eev_fraction is not None:
            eev_values = eev_fraction * 100.0
        else:
            eev_values = eev_percent
        if eev_values is not None:
            figure.add_trace(
                go.Scatter(
                    x=time_values,
                    y=eev_values,
                    name="EEV 开度",
                    mode="lines",
                    line={"color": _RED, "width": 1.8},
                    connectgaps=False,
                    hovertemplate="EEV 开度=%{y:.2f} %<extra></extra>",
                ),
                secondary_y=False,
            )

    _base_layout(figure, height=330)
    figure.update_layout(
        margin={"l": 52, "r": 50, "t": 50, "b": 44},
        hovermode="x unified",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.04,
            "xanchor": "left",
            "x": 0.0,
            "font": {"size": 11},
        },
    )
    figure.update_xaxes(
        title_text=f"时间 / {units.time}",
        gridcolor=_GRID,
        zeroline=False,
    )
    figure.update_yaxes(
        title_text=f"温度 / {units.temperature}；执行器 / %",
        gridcolor=_GRID,
        zeroline=False,
        secondary_y=False,
    )
    figure.update_yaxes(
        title_text=f"流量 / {units.flow}",
        showgrid=False,
        zeroline=False,
        secondary_y=True,
    )
    return figure


_CYCLE_POINTS = (
    ("P1 蒸发器出口 / 压缩机吸气", "evaporator_outlet", 0.18, 0.20),
    ("P2 压缩机排气 / 冷凝器入口", "compressor_discharge", 0.18, 0.80),
    ("P3 冷凝器出口 / EEV 阀前", "condenser_outlet", 0.82, 0.80),
    ("P4 EEV 阀后 / 蒸发器入口", "eev_outlet", 0.82, 0.20),
)


def _loop_variable_definition(
    variable: str,
    units: DisplayUnits,
) -> tuple[str, str, Callable[[Any], Any]]:
    if variable == "pressure":
        return "pressure_pa", f"绝对压力 / {units.pressure}", units.pressure_from_pa
    if variable == "temperature":
        return "temperature_k", f"温度 / {units.temperature}", units.temperature_from_k
    raise ValueError("variable 必须为 'pressure' 或 'temperature'")


def _terminal_cycle_values(
    frame: pd.DataFrame,
    *,
    suffix: str,
    converter: Callable[[Any], Any],
) -> tuple[list[str], list[float]]:
    if frame.empty:
        raise ValueError("冷媒回路末端状态无法绘制：时序数据为空")
    columns = [f"{prefix}_{suffix}" for _, prefix, _, _ in _CYCLE_POINTS]
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(
            "冷媒回路末端状态缺少关键点位列: " + ", ".join(missing)
        )
    terminal = frame.iloc[-1]
    raw_values: list[float] = []
    for column in columns:
        try:
            value = float(terminal[column])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"末端点位 {column} 不是有效数值") from exc
        if not isfinite(value):
            raise ValueError(f"末端点位 {column} 不是有限数值")
        raw_values.append(value)
    displayed = converter(pd.Series(raw_values, dtype=float))
    return columns, [float(value) for value in displayed]


def _scale_color(value: float, minimum: float, maximum: float) -> str:
    if maximum <= minimum:
        position = 0.5
    else:
        position = min(max((value - minimum) / (maximum - minimum), 0.0), 1.0)
    return str(sample_colorscale(_LOOP_COLORSCALE, [position])[0])


def refrigerant_loop_snapshot_figure(
    frame: pd.DataFrame,
    units: DisplayUnits | None = None,
    variable: str = "pressure",
) -> go.Figure:
    """Draw the recorded terminal four-point refrigeration loop.

    This is a topology/status diagram.  It is intentionally not presented as
    a thermodynamic P-h chart or a spatial CFD field.
    """

    units = _display_units(units)
    suffix, colorbar_title, converter = _loop_variable_definition(variable, units)
    _, values = _terminal_cycle_values(frame, suffix=suffix, converter=converter)
    labels = [item[0] for item in _CYCLE_POINTS]
    xs = [item[2] for item in _CYCLE_POINTS]
    ys = [item[3] for item in _CYCLE_POINTS]
    minimum = min(values)
    maximum = max(values)

    terminal_note = "末端记录"
    if "time_s" in frame.columns:
        try:
            terminal_time = float(frame.iloc[-1]["time_s"])
        except (TypeError, ValueError):
            terminal_time = float("nan")
        if isfinite(terminal_time):
            display_time = float(units.time_from_s(terminal_time))
            terminal_note = f"末端记录：{display_time:.3f} {units.time}"

    figure = go.Figure()
    segments = (
        (0, 1, "压缩机"),
        (1, 2, "冷凝器"),
        (2, 3, "EEV"),
        (3, 0, "蒸发器"),
    )
    # Plotly line traces do not support a continuous colorscale.  Split each
    # component into short, linearly interpolated pieces so the recorded end
    # states produce a readable cloud-style gradient without inventing an
    # unrecorded spatial field.  Point markers remain the authoritative values.
    gradient_steps = 18
    for start, end, name in segments:
        for step in range(gradient_steps):
            t0 = step / gradient_steps
            t1 = (step + 1) / gradient_steps
            tm = (t0 + t1) / 2.0
            segment_value = values[start] + (values[end] - values[start]) * tm
            figure.add_trace(
                go.Scatter(
                    x=[
                        xs[start] + (xs[end] - xs[start]) * t0,
                        xs[start] + (xs[end] - xs[start]) * t1,
                    ],
                    y=[
                        ys[start] + (ys[end] - ys[start]) * t0,
                        ys[start] + (ys[end] - ys[start]) * t1,
                    ],
                    mode="lines",
                    name=name,
                    line={
                        "color": _scale_color(segment_value, minimum, maximum),
                        "width": 9,
                    },
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

    figure.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="markers",
            name="末端循环点位",
            customdata=list(zip(labels, values, strict=True)),
            marker={
                "size": 12,
                "color": values,
                "colorscale": _LOOP_COLORSCALE,
                "cmin": minimum,
                "cmax": maximum,
                "line": {"color": "#FFFFFF", "width": 1.5},
                "showscale": True,
                "colorbar": {
                    # Keep the scale in its own footer band.  In particular,
                    # do not let its title sit beside P1/P4 on narrow cards.
                    "title": {"text": colorbar_title, "side": "top"},
                    "orientation": "h",
                    "x": 0.5,
                    "xanchor": "center",
                    "y": -0.24,
                    "yanchor": "middle",
                    "len": 0.52,
                    "thickness": 12,
                    "outlinewidth": 0,
                },
            },
            hovertemplate=(
                "%{customdata[0]}<br>"
                + colorbar_title.split(" / ")[0]
                + "=%{customdata[1]:.3f} "
                + colorbar_title.split(" / ")[1]
                + "<extra></extra>"
            ),
            showlegend=False,
        )
    )

    value_unit = colorbar_title.split(" / ")[1]
    annotation_offsets = ((-48, 28), (-48, -28), (48, -28), (48, 28))
    for (label, _, x, y), value, (ax, ay) in zip(
        _CYCLE_POINTS,
        values,
        annotation_offsets,
        strict=True,
    ):
        figure.add_annotation(
            x=x,
            y=y,
            text=f"<b>{label.split(' ')[0]}</b><br>{value:.3f} {value_unit}",
            showarrow=True,
            ax=ax,
            ay=ay,
            arrowhead=0,
            arrowwidth=1,
            arrowcolor=_BORDER,
            bgcolor="#FFFFFF",
            bordercolor=_BORDER,
            borderwidth=1,
            borderpad=5,
            font={"size": 11, "color": _TEXT},
        )

    for x, y, text in (
        (0.08, 0.50, "压缩机"),
        (0.50, 0.91, "冷凝器"),
        (0.92, 0.50, "EEV"),
        (0.50, 0.09, "蒸发器"),
    ):
        figure.add_annotation(
            x=x,
            y=y,
            text=f"<b>{text}</b>",
            showarrow=False,
            bgcolor="rgba(255,255,255,.92)",
            bordercolor=_BORDER,
            borderwidth=1,
            borderpad=4,
            font={"size": 12, "color": _TEXT},
        )

    for x0, y0, x1, y1 in (
        (0.18, 0.47, 0.18, 0.58),
        (0.47, 0.80, 0.58, 0.80),
        (0.82, 0.53, 0.82, 0.42),
        (0.53, 0.20, 0.42, 0.20),
    ):
        _add_arrow(
            figure,
            x0=x0,
            y0=y0,
            x1=x1,
            y1=y1,
            color="#3B82F6",
            width=1.5,
        )

    figure.update_xaxes(range=[-0.02, 1.02], visible=False, fixedrange=True)
    figure.update_yaxes(range=[-0.02, 1.02], visible=False, fixedrange=True)
    _base_layout(figure, height=410)
    figure.update_layout(
        title={
            "text": (
                "当前末端状态示意（非P-h图/非CFD）"
                f"<br><span style='font-size:11px;color:{_MUTED}'>"
                f"端点间线性插值 · {terminal_note}</span>"
            ),
            "x": 0.02,
            "xanchor": "left",
            "font": {"size": 15},
            "pad": {"b": 10},
        },
        # Point labels remain inside the side margins; the two-line title and
        # horizontal color scale each get a dedicated vertical band.
        margin={"l": 72, "r": 72, "t": 84, "b": 112},
        showlegend=False,
        dragmode=False,
    )
    return figure
