"""Compact Plotly figures used by the desktop-style overview dashboard.

The builders in this module deliberately have no Streamlit dependency.  They
consume only the public simulation frame, configuration and display-unit
objects, so the dashboard remains a presentation layer over recorded results.
"""

from __future__ import annotations

from html import escape
from math import isfinite
from typing import Any, Callable

import pandas as pd
import plotly.graph_objects as go
from plotly.colors import sample_colorscale
from plotly.subplots import make_subplots

from .config import RefrigerationCycleMode, SimulationConfig
from .dashboard import (
    build_equivalent_cycle_status,
    is_system_equivalent_cycle_frame,
)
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


def _add_horizontal_box_chain(
    figure: go.Figure,
    boxes: tuple[tuple[float, float, str], ...],
    *,
    y0: float,
    y1: float,
    color: str,
    fill: str,
    font_size: float = 9.5,
) -> None:
    for x0, x1, label in boxes:
        _add_box(
            figure,
            x0=x0,
            x1=x1,
            y0=y0,
            y1=y1,
            text=label,
            color=color,
            fill=fill,
            font_size=font_size,
        )
    center_y = (y0 + y1) / 2.0
    for left, right in zip(boxes[:-1], boxes[1:], strict=True):
        _add_arrow(
            figure,
            x0=left[1],
            y0=center_y,
            x1=right[0],
            y1=center_y,
            color=color,
        )


def _safe_diagram_label(value: object, *, max_chars: int = 22) -> str:
    """Return a compact annotation label without allowing Plotly HTML input.

    Refrigerant names can come from imported JSON.  Plotly annotations accept
    a small HTML subset, so clipping is deliberately performed *before*
    escaping.  This keeps both the visible box width and the annotation markup
    bounded even for an adversarial/custom fluid identifier.
    """

    normalized = " ".join(str(value).split()) or "未命名"
    if len(normalized) > max_chars:
        normalized = f"{normalized[: max_chars - 1]}…"
    return escape(normalized, quote=True)


def _liquid_inventory_label(config: SimulationConfig) -> str:
    if config.tank.in_loop:
        return f"混合水箱<br>{config.tank.volume_m3 * 1000.0:g} L"
    return (
        "直通回路<br>"
        f"等效库存 {config.tank.direct_loop_volume_m3 * 1000.0:g} L"
    )


def _add_liquid_loop_and_evaporator_wall(
    figure: go.Figure,
    config: SimulationConfig,
    *,
    y0: float,
    y1: float,
    evaporator_x0: float,
    evaporator_x1: float,
    wall_y0: float,
    wall_y1: float,
    refrigerant_y: float,
    title_y: float,
    heat_label_x: float | None = None,
) -> None:
    """Draw the shared liquid loop and an explicit finite evaporator wall."""

    liquid_boxes = (
        (0.20, 1.50, _liquid_inventory_label(config)),
        (1.75, 3.05, "循环泵<br>H-Q · 惯性"),
        (3.30, 4.60, "热负载"),
        (evaporator_x0, evaporator_x1, "主蒸发器<br>液侧"),
    )
    _add_horizontal_box_chain(
        figure,
        liquid_boxes,
        y0=y0,
        y1=y1,
        color=_BLUE,
        fill="#F5F9FF",
        font_size=9.0,
    )

    evaporator_center = (evaporator_x0 + evaporator_x1) / 2.0
    inventory_center = (liquid_boxes[0][0] + liquid_boxes[0][1]) / 2.0
    return_y = y0 - 0.34
    figure.add_shape(
        type="line",
        x0=evaporator_center,
        x1=evaporator_center,
        y0=y0,
        y1=return_y,
        line={"color": _BLUE, "width": 1.7},
    )
    figure.add_shape(
        type="line",
        x0=evaporator_center,
        x1=inventory_center,
        y0=return_y,
        y1=return_y,
        line={"color": _BLUE, "width": 1.7},
    )
    _add_arrow(
        figure,
        x0=inventory_center,
        y0=return_y,
        x1=inventory_center,
        y1=y0,
        color=_BLUE,
    )

    wall_x0 = evaporator_center - 0.58
    wall_x1 = evaporator_center + 0.58
    _add_box(
        figure,
        x0=wall_x0,
        x1=wall_x1,
        y0=wall_y0,
        y1=wall_y1,
        text="蒸发器壁面<br>C_wall",
        color=_PURPLE,
        fill="#F7F2FF",
        font_size=8.8,
    )
    _add_arrow(
        figure,
        x0=evaporator_center,
        y0=y0,
        x1=evaporator_center,
        y1=wall_y1 + 0.02,
        color=_PURPLE,
        width=2.3,
    )
    _add_arrow(
        figure,
        x0=evaporator_center,
        y0=wall_y0 - 0.02,
        x1=evaporator_center,
        y1=refrigerant_y,
        color=_PURPLE,
        width=2.3,
    )
    label_x = heat_label_x if heat_label_x is not None else wall_x0 - 0.08
    figure.add_annotation(
        x=label_x,
        y=(y0 + wall_y1) / 2.0,
        text="<b>Q_lw</b>",
        showarrow=False,
        xanchor="right",
        font={"size": 8.7, "color": _PURPLE},
    )
    figure.add_annotation(
        x=label_x,
        y=(wall_y0 + refrigerant_y) / 2.0,
        text="<b>Q_wr</b>",
        showarrow=False,
        xanchor="right",
        font={"size": 8.7, "color": _PURPLE},
    )
    figure.add_annotation(
        x=0.20,
        y=title_y,
        text="<b>液体回路 · 仅经蒸发器壁面与冷媒换热</b>",
        showarrow=False,
        xanchor="left",
        font={"size": 10.5, "color": _BLUE},
    )


def _two_stage_architecture_figure(config: SimulationConfig) -> go.Figure:
    figure = go.Figure()
    inventory = (
        f"混合水箱<br>{config.tank.volume_m3 * 1000.0:g} L"
        if config.tank.in_loop
        else f"直通回路<br>等效库存 {config.tank.direct_loop_volume_m3 * 1000.0:g} L"
    )
    liquid_boxes = (
        (0.20, 1.50, inventory),
        (1.75, 3.05, "循环泵<br>H-Q · 惯性"),
        (3.30, 4.60, "热负载"),
        (6.20, 7.55, "主蒸发器<br>液侧"),
    )
    refrigerant_boxes = (
        (0.20, 1.25, "一级压缩"),
        (1.42, 2.55, "中间库存<br>+ 中冷"),
        (2.72, 3.77, "二级压缩"),
        (3.94, 4.99, "冷凝器"),
        (5.16, 6.21, "EEV"),
        (6.38, 7.58, "主蒸发器"),
    )
    _add_horizontal_box_chain(
        figure,
        liquid_boxes,
        y0=4.85,
        y1=5.65,
        color=_BLUE,
        fill="#F5F9FF",
    )
    _add_horizontal_box_chain(
        figure,
        refrigerant_boxes,
        y0=1.80,
        y1=2.58,
        color=_DARK_ORANGE,
        fill="#FFFAEF",
        font_size=9.2,
    )
    # Liquid and refrigerant return paths remain distinct mass paths.
    for x_right, x_left, y, color, target_y in (
        (6.88, 0.85, 4.15, _BLUE, 4.85),
        (6.98, 0.73, 1.12, _DARK_ORANGE, 1.80),
    ):
        figure.add_shape(
            type="line",
            x0=x_right,
            x1=x_right,
            y0=target_y,
            y1=y,
            line={"color": color, "width": 1.8},
        )
        figure.add_shape(
            type="line",
            x0=x_right,
            x1=x_left,
            y0=y,
            y1=y,
            line={"color": color, "width": 1.8},
        )
        _add_arrow(
            figure,
            x0=x_left,
            y0=y,
            x1=x_left,
            y1=target_y,
            color=color,
        )
    _add_box(
        figure,
        x0=6.32,
        x1=7.45,
        y0=3.22,
        y1=3.78,
        text="蒸发器壁<br>C_wall",
        color=_PURPLE,
        fill="#F7F2FF",
        font_size=9.5,
    )
    _add_arrow(figure, x0=6.88, y0=4.82, x1=6.88, y1=3.80, color=_PURPLE)
    _add_arrow(figure, x0=6.88, y0=3.20, x1=6.88, y1=2.60, color=_PURPLE)
    _add_box(
        figure,
        x0=8.02,
        x1=9.75,
        y0=4.70,
        y1=5.72,
        text="供液温度 PID<br>联动两级容量",
        color=_DARK_GREEN,
        fill="#F1FBF4",
        font_size=9.5,
    )
    _add_box(
        figure,
        x0=8.02,
        x1=9.75,
        y0=1.68,
        y1=2.72,
        text="流量 / 防冻 / 压力<br><b>最终否决</b>",
        color=_DARK_RED,
        fill="#FFF5F5",
        font_size=9.5,
    )
    _add_arrow(figure, x0=7.55, y0=5.25, x1=8.02, y1=5.25, color=_DARK_GREEN)
    _add_arrow(figure, x0=8.88, y0=4.68, x1=8.88, y1=2.74, color=_DARK_GREEN)
    _add_arrow(figure, x0=8.02, y0=2.20, x1=7.60, y1=2.20, color=_DARK_RED)
    figure.add_annotation(
        x=0.20,
        y=5.95,
        text="<b>液体回路 · 仅与主蒸发器换热</b>",
        showarrow=False,
        xanchor="left",
        font={"size": 11, "color": _BLUE},
    )
    figure.add_annotation(
        x=0.20,
        y=2.92,
        text="<b>双级压缩 · 单一冷媒闭环</b>",
        showarrow=False,
        xanchor="left",
        font={"size": 11, "color": _DARK_ORANGE},
    )
    figure.add_annotation(
        x=5.0,
        y=0.42,
        text=(
            "有限中间控制体守恒 M_i/U_i，并动态积分 p_i/h_i；两级质量流与转速惯性分别计算"
            "<br>停机按高→中→低均压；仍不代表真实容器几何、闪蒸罐、喷气增焓或级间管压降"
        ),
        showarrow=False,
        xanchor="center",
        align="center",
        font={"size": 9.2, "color": _MUTED},
        bgcolor="#F8FAFC",
        bordercolor=_BORDER,
        borderwidth=1,
        borderpad=5,
    )
    figure.update_xaxes(range=[0.0, 10.0], visible=False, fixedrange=True)
    figure.update_yaxes(range=[0.0, 6.2], visible=False, fixedrange=True)
    _base_layout(figure, height=350)
    figure.update_layout(
        margin={"l": 8, "r": 8, "t": 4, "b": 4},
        showlegend=False,
        dragmode=False,
    )
    return figure


def _cascade_architecture_figure(config: SimulationConfig) -> go.Figure:
    figure = go.Figure()
    inventory = _liquid_inventory_label(config)
    low_stage_name = _safe_diagram_label(
        config.cycle.cascade.low_stage_refrigerant_name,
        max_chars=16,
    )
    high_stage_name = _safe_diagram_label(
        config.cycle.cascade.high_stage_refrigerant_name,
        max_chars=16,
    )
    _add_horizontal_box_chain(
        figure,
        (
            (0.20, 1.55, inventory),
            (1.82, 3.17, "循环泵"),
            (3.44, 4.79, "热负载"),
            (6.08, 7.55, "主蒸发器<br>液侧"),
        ),
        y0=6.10,
        y1=6.88,
        color=_BLUE,
        fill="#F5F9FF",
    )
    lt_boxes = (
        (0.20, 1.70, "低温级压缩机"),
        (2.00, 3.55, "复叠冷凝侧"),
        (3.85, 5.35, "低温级 EEV"),
        (
            5.65,
            7.55,
            f"主蒸发器<br>{low_stage_name}",
        ),
    )
    ht_boxes = (
        (2.00, 3.55, "复叠蒸发侧"),
        (3.85, 5.35, "高温级压缩机"),
        (5.65, 7.55, "环境冷凝器"),
        (7.82, 9.45, "高温级 EEV"),
    )
    _add_horizontal_box_chain(
        figure,
        lt_boxes,
        y0=3.72,
        y1=4.48,
        color=_DARK_ORANGE,
        fill="#FFFAEF",
        font_size=9.2,
    )
    _add_horizontal_box_chain(
        figure,
        ht_boxes,
        y0=1.22,
        y1=1.98,
        color=_DARK_GREEN,
        fill="#F1FBF4",
        font_size=9.2,
    )
    # Shared cascade heat transfer: aligned exchanger sides, no mass connector.
    _add_arrow(
        figure,
        x0=2.78,
        y0=3.68,
        x1=2.78,
        y1=2.02,
        color=_PURPLE,
        width=2.5,
    )
    figure.add_annotation(
        x=2.94,
        y=2.84,
        text="<b>Q_cascade</b><br>仅换热",
        showarrow=False,
        xanchor="left",
        font={"size": 9.5, "color": _PURPLE},
    )
    # Compact return paths emphasize two closed, mass-isolated loops.
    figure.add_shape(type="line", x0=6.60, x1=6.60, y0=3.72, y1=3.15, line={"color": _DARK_ORANGE, "width": 1.7})
    figure.add_shape(type="line", x0=6.60, x1=0.95, y0=3.15, y1=3.15, line={"color": _DARK_ORANGE, "width": 1.7})
    _add_arrow(figure, x0=0.95, y0=3.15, x1=0.95, y1=3.72, color=_DARK_ORANGE)
    figure.add_shape(type="line", x0=8.64, x1=8.64, y0=1.22, y1=0.70, line={"color": _DARK_GREEN, "width": 1.7})
    figure.add_shape(type="line", x0=8.64, x1=2.78, y0=0.70, y1=0.70, line={"color": _DARK_GREEN, "width": 1.7})
    _add_arrow(figure, x0=2.78, y0=0.70, x1=2.78, y1=1.22, color=_DARK_GREEN)
    _add_box(
        figure,
        x0=8.02,
        x1=9.72,
        y0=5.72,
        y1=6.98,
        text="双回路联锁<br>HT 就绪后允许 LT<br><b>任一故障双停</b>",
        color=_DARK_RED,
        fill="#FFF5F5",
        font_size=9.0,
    )
    figure.add_annotation(x=0.20, y=7.18, text="<b>液体回路 · 只连接低温级主蒸发器</b>", showarrow=False, xanchor="left", font={"size": 11, "color": _BLUE})
    figure.add_annotation(
        x=0.20,
        y=4.78,
        text=(
            f"<b>LT 低温级闭环 · {low_stage_name} · "
            f"独立充注 {config.cycle.cascade.low_stage_charge_kg:g} kg</b>"
        ),
        showarrow=False,
        xanchor="left",
        font={"size": 11, "color": _DARK_ORANGE},
    )
    figure.add_annotation(
        x=0.20,
        y=2.28,
        text=(
            f"<b>HT 高温级闭环 · {high_stage_name} · "
            f"独立充注 {config.cycle.cascade.high_stage_charge_kg:g} kg</b>"
        ),
        showarrow=False,
        xanchor="left",
        font={"size": 11, "color": _DARK_GREEN},
    )
    figure.add_annotation(
        x=5.0,
        y=0.18,
        text=(
            "系统级等效可运行：仅求液侧、控制、保护与热量趋势"
            "<br>LT/HT 双库存、压力与点位未独立求解，不是真实复叠冷媒状态"
        ),
        showarrow=False,
        xanchor="center",
        font={"size": 9.1, "color": _DARK_ORANGE},
        bgcolor="#FFFAEF",
        bordercolor="#F59E0B",
        borderwidth=1,
        borderpad=5,
    )
    figure.update_xaxes(range=[0.0, 10.0], visible=False, fixedrange=True)
    figure.update_yaxes(range=[0.0, 7.45], visible=False, fixedrange=True)
    _base_layout(figure, height=420)
    figure.update_layout(margin={"l": 8, "r": 8, "t": 4, "b": 4}, showlegend=False, dragmode=False)
    return figure


def _auto_cascade_architecture_figure(config: SimulationConfig) -> go.Figure:
    """Show one charged loop that separates and later remixes components."""

    figure = go.Figure()
    mixture = config.cycle.auto_cascade.mixture
    component_text = " / ".join(
        f"{_safe_diagram_label(name, max_chars=16)} {fraction * 100.0:.0f}%"
        for name, fraction in zip(
            mixture.components,
            mixture.overall_mass_fractions,
            strict=True,
        )
    )
    _add_liquid_loop_and_evaporator_wall(
        figure,
        config,
        y0=7.38,
        y1=8.12,
        evaporator_x0=8.33,
        evaporator_x1=9.72,
        wall_y0=6.47,
        wall_y1=6.98,
        refrigerant_y=4.87,
        title_y=8.42,
    )
    _add_horizontal_box_chain(
        figure,
        (
            (0.20, 1.42, "压缩机"),
            (1.70, 3.00, "环境冷凝器"),
            (3.28, 4.72, "高压相分离器<br>M/U/M·z"),
        ),
        y0=5.55,
        y1=6.35,
        color=_DARK_ORANGE,
        fill="#FFFAEF",
        font_size=9.2,
    )
    _add_horizontal_box_chain(
        figure,
        (
            (5.10, 6.55, "轻组分富集<br>内部冷凝侧"),
            (6.83, 8.05, "低温支路 EEV"),
            (8.33, 9.72, "主蒸发器<br>对液体回路制冷"),
        ),
        y0=4.05,
        y1=4.85,
        color=_BLUE,
        fill="#F5F9FF",
        font_size=8.9,
    )
    _add_horizontal_box_chain(
        figure,
        (
            (5.10, 6.55, "重组分富集<br>支路 EEV"),
            (6.83, 8.05, "内部蒸发侧"),
            (8.33, 9.72, "吸气混合库存"),
        ),
        y0=1.75,
        y1=2.55,
        color=_DARK_GREEN,
        fill="#F1FBF4",
        font_size=8.9,
    )
    # Separator outlets feed different local compositions.
    _add_arrow(figure, x0=4.72, y0=6.05, x1=5.10, y1=4.45, color=_BLUE)
    _add_arrow(figure, x0=4.72, y0=5.82, x1=5.10, y1=2.15, color=_DARK_GREEN)
    # The low-temperature branch and the heavy-rich refrigerating branch mix
    # only after their separate inventories and valves.
    _add_arrow(figure, x0=9.02, y0=4.03, x1=9.02, y1=2.57, color=_BLUE)
    figure.add_shape(
        type="line",
        x0=9.72,
        x1=9.92,
        y0=2.15,
        y1=2.15,
        line={"color": _DARK_GREEN, "width": 1.8},
    )
    figure.add_shape(
        type="line",
        x0=9.92,
        x1=9.92,
        y0=2.15,
        y1=0.95,
        line={"color": _DARK_ORANGE, "width": 1.8},
    )
    figure.add_shape(
        type="line",
        x0=9.92,
        x1=0.82,
        y0=0.95,
        y1=0.95,
        line={"color": _DARK_ORANGE, "width": 1.8},
    )
    _add_arrow(figure, x0=0.82, y0=0.95, x1=0.82, y1=5.55, color=_DARK_ORANGE)
    # Internal cascade exchanger transfers heat but does not merge branch mass.
    _add_arrow(
        figure,
        x0=7.44,
        y0=4.02,
        x1=7.44,
        y1=2.58,
        color=_PURPLE,
        width=2.4,
    )
    figure.add_annotation(
        x=7.58,
        y=3.30,
        text="<b>Q_internal</b><br>壁面储热",
        showarrow=False,
        xanchor="left",
        font={"size": 9.0, "color": _PURPLE},
    )
    figure.add_annotation(
        x=0.20,
        y=6.72,
        text=(
            f"<b>自复叠单一总充注 · 总组成 {component_text}</b><br>"
            "分离器出口采用局部气相 y / 液相 x 组成"
        ),
        showarrow=False,
        xanchor="left",
        align="left",
        font={"size": 10.2, "color": _DARK_ORANGE},
    )
    figure.add_annotation(
        x=5.0,
        y=0.22,
        text=(
            "系统级等效可运行：仅求液侧、控制、保护与热量趋势"
            "<br>局部 x/y 组成、分离库存与支路点位未求解，不是真实自复叠冷媒状态"
        ),
        showarrow=False,
        xanchor="center",
        align="center",
        font={"size": 9.0, "color": _DARK_ORANGE},
        bgcolor="#FFFAEF",
        bordercolor="#F59E0B",
        borderwidth=1,
        borderpad=5,
    )
    figure.update_xaxes(range=[0.0, 10.1], visible=False, fixedrange=True)
    figure.update_yaxes(range=[0.0, 8.68], visible=False, fixedrange=True)
    _base_layout(figure, height=525)
    figure.update_layout(
        margin={"l": 8, "r": 8, "t": 4, "b": 4},
        showlegend=False,
        dragmode=False,
    )
    return figure


def _economized_vapor_injection_architecture_figure(
    config: SimulationConfig,
) -> go.Figure:
    figure = go.Figure()
    evi = config.cycle.economized_vapor_injection
    _add_liquid_loop_and_evaporator_wall(
        figure,
        config,
        y0=7.05,
        y1=7.80,
        evaporator_x0=8.55,
        evaporator_x1=9.80,
        wall_y0=5.88,
        wall_y1=6.40,
        refrigerant_y=4.47,
        title_y=8.10,
    )
    _add_horizontal_box_chain(
        figure,
        (
            (0.20, 1.60, "带喷气口压缩机"),
            (1.92, 3.32, "冷凝器"),
            (3.64, 5.04, "一级节流"),
            (
                5.36,
                6.76,
                f"方案 A · 闪蒸罐<br>M/U/液位 · {evi.flash_tank_volume_m3 * 1000.0:g} L",
            ),
            (7.08, 8.48, "主 EEV"),
            (8.80, 9.80, "主蒸发器<br>冷媒侧"),
        ),
        y0=3.55,
        y1=4.45,
        color=_DARK_ORANGE,
        fill="#FFFAEF",
        font_size=8.4,
    )
    figure.add_shape(
        type="line",
        x0=6.06,
        x1=6.06,
        y0=4.47,
        y1=5.35,
        line={"color": _PURPLE, "width": 2.0},
    )
    figure.add_shape(
        type="line",
        x0=6.06,
        x1=0.92,
        y0=5.35,
        y1=5.35,
        line={"color": _PURPLE, "width": 2.0},
    )
    _add_arrow(figure, x0=0.92, y0=5.35, x1=0.92, y1=4.47, color=_PURPLE)
    figure.add_annotation(
        x=3.40,
        y=5.63,
        text="喷气支路：ṁ_inj · h_inj",
        showarrow=False,
        font={"size": 9.3, "color": _PURPLE},
    )
    figure.add_shape(type="line", x0=9.30, x1=9.30, y0=3.55, y1=2.35, line={"color": _DARK_ORANGE, "width": 1.8})
    figure.add_shape(type="line", x0=9.30, x1=0.92, y0=2.35, y1=2.35, line={"color": _DARK_ORANGE, "width": 1.8})
    _add_arrow(figure, x0=0.92, y0=2.35, x1=0.92, y1=3.55, color=_DARK_ORANGE)
    _add_box(
        figure,
        x0=3.72,
        x1=6.28,
        y0=1.12,
        y1=1.82,
        text=(
            "方案 B · 经济器板换子结构<br>"
            f"液侧 ↔ 喷气蒸发侧 · UA {evi.economizer_ua_w_k:g} W/K"
        ),
        color=_PURPLE,
        fill="#F7F2FF",
        font_size=8.7,
    )
    figure.add_annotation(
        x=6.52,
        y=1.47,
        text="A / B 为中间压方案选择<br>不是两个部件同时串联",
        showarrow=False,
        xanchor="left",
        align="left",
        font={"size": 8.5, "color": _MUTED},
    )
    figure.add_annotation(
        x=5.0,
        y=0.35,
        text=(
            "系统级等效可运行：仅求液侧、控制、保护与热量趋势"
            f"<br>第二阀、喷气混合焓与支路库存未求解；名义喷气比例 {evi.nominal_injection_fraction * 100.0:.1f}%"
        ),
        showarrow=False,
        align="center",
        font={"size": 9.1, "color": _DARK_ORANGE},
        bgcolor="#FFFAEF",
        bordercolor="#F59E0B",
        borderwidth=1,
        borderpad=5,
    )
    figure.update_xaxes(range=[0.0, 10.0], visible=False, fixedrange=True)
    figure.update_yaxes(range=[0.0, 8.38], visible=False, fixedrange=True)
    _base_layout(figure, height=505)
    figure.update_layout(margin={"l": 8, "r": 8, "t": 4, "b": 4}, showlegend=False, dragmode=False)
    return figure


def _parallel_dual_circuit_architecture_figure(config: SimulationConfig) -> go.Figure:
    figure = go.Figure()
    circuit_count = config.cycle.parallel_dual_circuit.circuit_count
    _add_liquid_loop_and_evaporator_wall(
        figure,
        config,
        y0=6.82,
        y1=7.57,
        evaporator_x0=8.20,
        evaporator_x1=9.70,
        wall_y0=5.78,
        wall_y1=6.30,
        refrigerant_y=5.42,
        title_y=7.87,
    )
    for row, color, y0 in (("A", _DARK_ORANGE, 4.10), ("B", _DARK_GREEN, 2.15)):
        _add_horizontal_box_chain(
            figure,
            (
                (0.40, 1.85, f"回路 {row} 压缩机"),
                (2.15, 3.60, f"回路 {row} 冷凝器"),
                (3.90, 5.35, f"回路 {row} EEV"),
                (5.65, 7.35, f"蒸发器 {row}<br>冷媒侧分区"),
            ),
            y0=y0,
            y1=y0 + 0.78,
            color=color,
            fill="#FFFAEF" if row == "A" else "#F1FBF4",
            font_size=9.0,
        )
    # One liquid-side exchanger can contain two mass-isolated refrigerant
    # circuits.  Q_A and Q_B are separate wall-to-refrigerant heat paths.
    branch_x = 8.95
    figure.add_shape(
        type="line",
        x0=branch_x,
        x1=7.78,
        y0=5.42,
        y1=5.42,
        line={"color": _PURPLE, "width": 2.2},
    )
    _add_arrow(
        figure,
        x0=7.78,
        y0=5.42,
        x1=6.50,
        y1=4.90,
        color=_PURPLE,
        width=2.2,
    )
    _add_arrow(
        figure,
        x0=7.78,
        y0=5.42,
        x1=6.50,
        y1=2.95,
        color=_PURPLE,
        width=2.2,
    )
    figure.add_annotation(
        x=7.17,
        y=5.10,
        text="<b>Q_A</b>",
        showarrow=False,
        font={"size": 8.7, "color": _PURPLE},
    )
    figure.add_annotation(
        x=7.20,
        y=3.47,
        text="<b>Q_B</b>",
        showarrow=False,
        font={"size": 8.7, "color": _PURPLE},
    )
    for y0, y_return, color in (
        (4.10, 3.55, _DARK_ORANGE),
        (2.15, 1.62, _DARK_GREEN),
    ):
        figure.add_shape(
            type="line",
            x0=6.50,
            x1=6.50,
            y0=y0,
            y1=y_return,
            line={"color": color, "width": 1.7},
        )
        figure.add_shape(
            type="line",
            x0=6.50,
            x1=1.12,
            y0=y_return,
            y1=y_return,
            line={"color": color, "width": 1.7},
        )
        _add_arrow(
            figure,
            x0=1.12,
            y0=y_return,
            x1=1.12,
            y1=y0,
            color=color,
        )
    figure.add_annotation(
        x=5.0,
        y=0.42,
        text=(
            f"系统级等效可运行：液体侧共用，按统一参考回路求控制、保护与总热量趋势"
            f"<br>{circuit_count} 个冷媒回路的独立压力、点位、执行器分配与故障隔离未求解"
        ),
        showarrow=False,
        align="center",
        font={"size": 9.1, "color": _DARK_ORANGE},
        bgcolor="#FFFAEF",
        bordercolor="#F59E0B",
        borderwidth=1,
        borderpad=5,
    )
    figure.update_xaxes(range=[0.0, 10.0], visible=False, fixedrange=True)
    figure.update_yaxes(range=[0.0, 8.15], visible=False, fixedrange=True)
    _base_layout(figure, height=500)
    figure.update_layout(margin={"l": 8, "r": 8, "t": 4, "b": 4}, showlegend=False, dragmode=False)
    return figure


def _transcritical_co2_architecture_figure(config: SimulationConfig) -> go.Figure:
    figure = go.Figure()
    co2 = config.cycle.transcritical_co2
    ejector_enabled = co2.ejector_enabled
    high_pressure_device = (
        "两相喷射器<br>高压动力喷嘴"
        if ejector_enabled
        else "高压调节阀<br>等焓节流"
    )
    receiver_text = (
        "气液分离 / 接收器<br>喷射器出口库存"
        if ejector_enabled
        else "低压接收器<br>M/U/液位"
    )
    _add_liquid_loop_and_evaporator_wall(
        figure,
        config,
        y0=6.72,
        y1=7.47,
        evaporator_x0=8.90,
        evaporator_x1=9.82,
        wall_y0=5.60,
        wall_y1=6.14,
        refrigerant_y=4.07,
        title_y=7.77,
    )
    _add_horizontal_box_chain(
        figure,
        (
            (0.25, 1.65, "R744 压缩机"),
            (1.95, 3.50, "气体冷却器<br>无冷凝泡点"),
            (3.80, 5.35, high_pressure_device),
            (5.65, 7.20, receiver_text),
            (7.50, 8.70, "主 EEV"),
            (9.00, 9.82, "主蒸发器<br>冷媒侧"),
        ),
        y0=3.10,
        y1=4.05,
        color=_DARK_ORANGE,
        fill="#FFFAEF",
        font_size=8.3,
    )
    evaporator_center = 9.41
    compressor_center = 0.95
    receiver_center = 6.425
    hp_device_center = 4.575
    if ejector_enabled:
        # The evaporator outlet is the ejector secondary stream.  Separator
        # vapor, rather than evaporator vapor directly, feeds the compressor.
        figure.add_shape(
            type="line",
            x0=evaporator_center,
            x1=evaporator_center,
            y0=3.10,
            y1=2.18,
            line={"color": _PURPLE, "width": 1.9},
        )
        figure.add_shape(
            type="line",
            x0=evaporator_center,
            x1=hp_device_center,
            y0=2.18,
            y1=2.18,
            line={"color": _PURPLE, "width": 1.9},
        )
        _add_arrow(
            figure,
            x0=hp_device_center,
            y0=2.18,
            x1=hp_device_center,
            y1=3.10,
            color=_PURPLE,
        )
        figure.add_annotation(
            x=7.10,
            y=2.42,
            text="蒸发器回气 · 喷射器二次流",
            showarrow=False,
            font={"size": 8.7, "color": _PURPLE},
        )
        suction_y = 1.46
        figure.add_shape(
            type="line",
            x0=receiver_center,
            x1=receiver_center,
            y0=3.10,
            y1=suction_y,
            line={"color": _DARK_GREEN, "width": 1.8},
        )
        figure.add_shape(
            type="line",
            x0=receiver_center,
            x1=compressor_center,
            y0=suction_y,
            y1=suction_y,
            line={"color": _DARK_GREEN, "width": 1.8},
        )
        _add_arrow(
            figure,
            x0=compressor_center,
            y0=suction_y,
            x1=compressor_center,
            y1=3.10,
            color=_DARK_GREEN,
        )
        figure.add_annotation(
            x=3.45,
            y=1.70,
            text="分离器气相 → 压缩机吸气",
            showarrow=False,
            font={"size": 8.7, "color": _DARK_GREEN},
        )
        topology_text = "喷射器拓扑：高压动力流 + 蒸发器二次流 → 分离接收器"
    else:
        return_y = 2.18
        figure.add_shape(
            type="line",
            x0=evaporator_center,
            x1=evaporator_center,
            y0=3.10,
            y1=return_y,
            line={"color": _DARK_ORANGE, "width": 1.8},
        )
        figure.add_shape(
            type="line",
            x0=evaporator_center,
            x1=compressor_center,
            y0=return_y,
            y1=return_y,
            line={"color": _DARK_ORANGE, "width": 1.8},
        )
        _add_arrow(
            figure,
            x0=compressor_center,
            y0=return_y,
            x1=compressor_center,
            y1=3.10,
            color=_DARK_ORANGE,
        )
        figure.add_annotation(
            x=5.25,
            y=2.42,
            text="蒸发器回气 → 压缩机吸气",
            showarrow=False,
            font={"size": 8.7, "color": _DARK_ORANGE},
        )
        topology_text = "高压阀拓扑：气冷器出口等焓节流 → 低压接收器"
    figure.add_annotation(
        x=0.20,
        y=4.43,
        text=f"<b>{topology_text}</b>",
        showarrow=False,
        xanchor="left",
        font={"size": 9.4, "color": _DARK_ORANGE},
    )
    figure.add_annotation(
        x=5.0,
        y=0.46,
        text=(
            (
                "条件不支持：喷射器已开启；当前等效层未建立引射、混合与分离守恒"
                "<br>关闭喷射器后方可运行 R744 系统级等效"
            )
            if ejector_enabled
            else (
                "系统级等效可运行：使用 R744 亚临界参考包络求液侧、控制、保护与热量趋势"
                "<br>气体冷却器、高侧优化压力与冷媒点位不是跨临界真实解；"
                f"架构高侧设定仅披露为 {co2.high_side_pressure_setpoint_pa / 1.0e6:.2f} MPa(a)"
            )
        ),
        showarrow=False,
        align="center",
        font={
            "size": 9.1,
            "color": _DARK_RED if ejector_enabled else _DARK_ORANGE,
        },
        bgcolor="#FFF5F5" if ejector_enabled else "#FFFAEF",
        bordercolor="#FCA5A5" if ejector_enabled else "#F59E0B",
        borderwidth=1,
        borderpad=5,
    )
    figure.update_xaxes(range=[0.0, 10.0], visible=False, fixedrange=True)
    figure.update_yaxes(range=[0.0, 8.05], visible=False, fixedrange=True)
    _base_layout(figure, height=500)
    figure.update_layout(margin={"l": 8, "r": 8, "t": 4, "b": 4}, showlegend=False, dragmode=False)
    return figure


def system_architecture_figure(
    config: SimulationConfig | None = None,
) -> go.Figure:
    """Return the active liquid/refrigerant/control/protection architecture.

    The first liquid-side node follows the configured topology.  A bypassed
    tank is never drawn as an active mixed vessel: the diagram instead shows
    the finite equivalent liquid inventory retained by the direct loop.
    """

    if config is not None:
        if config.cycle.mode == RefrigerationCycleMode.TWO_STAGE_COMPRESSION:
            return _two_stage_architecture_figure(config)
        if config.cycle.mode == RefrigerationCycleMode.CASCADE:
            return _cascade_architecture_figure(config)
        if config.cycle.mode == RefrigerationCycleMode.AUTO_CASCADE:
            return _auto_cascade_architecture_figure(config)
        if config.cycle.mode == RefrigerationCycleMode.ECONOMIZED_VAPOR_INJECTION:
            return _economized_vapor_injection_architecture_figure(config)
        if config.cycle.mode == RefrigerationCycleMode.PARALLEL_DUAL_CIRCUIT:
            return _parallel_dual_circuit_architecture_figure(config)
        if config.cycle.mode == RefrigerationCycleMode.TRANSCRITICAL_CO2:
            return _transcritical_co2_architecture_figure(config)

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

_TWO_STAGE_CYCLE_POINTS = (
    ("P1 一级吸气", "low_stage_suction", 0.12, 0.20),
    ("P2 一级排气", "low_stage_discharge", 0.12, 0.65),
    ("P3 中间库存出口 / 二级吸气", "intercooler_outlet", 0.34, 0.82),
    ("P4 二级排气", "high_stage_discharge", 0.60, 0.82),
    ("P5 冷凝器出口", "condenser_outlet", 0.86, 0.65),
    ("P6 EEV 阀后", "eev_outlet", 0.86, 0.20),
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
    points: tuple[tuple[str, str, float, float], ...] = _CYCLE_POINTS,
) -> tuple[list[str], list[float]]:
    if frame.empty:
        raise ValueError("冷媒回路末端状态无法绘制：时序数据为空")
    columns = [f"{prefix}_{suffix}" for _, prefix, _, _ in points]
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


def system_equivalent_cycle_state_figure(
    frame: pd.DataFrame,
    units: DisplayUnits | None = None,
) -> go.Figure:
    """Draw a neutral status card for an advanced equivalent-cycle result.

    Only public system totals and architecture-accounting fields are used.
    In particular, namespaced ``reference_*`` pressure and point fields never
    enter this figure.
    """

    units = _display_units(units)
    status = build_equivalent_cycle_status(frame, units)
    if status is None:
        raise ValueError("该结果不是 system_equivalent 支持级别")

    figure = go.Figure()
    figure.add_shape(
        type="rect",
        x0=0.02,
        x1=0.49,
        y0=0.27,
        y1=0.87,
        line={"color": "#BFDBFE", "width": 1.2},
        fillcolor="#F8FBFF",
        layer="below",
    )
    figure.add_shape(
        type="rect",
        x0=0.51,
        x1=0.98,
        y0=0.27,
        y1=0.87,
        line={"color": "#C7D2FE", "width": 1.2},
        fillcolor="#FAFAFF",
        layer="below",
    )
    figure.add_annotation(
        x=0.045,
        y=0.82,
        text="<b>已求解的系统状态</b>",
        showarrow=False,
        xanchor="left",
        font={"size": 13, "color": _DARK_GREEN},
    )
    figure.add_annotation(
        x=0.535,
        y=0.82,
        text="<b>架构专属总量 / 记账量</b>",
        showarrow=False,
        xanchor="left",
        font={"size": 13, "color": _PURPLE},
    )

    def quantity_lines(quantities) -> str:
        lines: list[str] = []
        for item in quantities:
            value = escape(item.display_value)
            unit = f" {escape(item.unit)}" if item.unit else ""
            detail = (
                f" <span style='color:{_MUTED};font-size:10px'>· {escape(item.detail)}</span>"
                if item.detail
                else ""
            )
            lines.append(
                f"<b>{escape(item.label)}</b>：{value}{unit}{detail}"
            )
        return "<br>".join(lines)

    figure.add_annotation(
        x=0.045,
        y=0.73,
        text=quantity_lines(status.system_quantities),
        showarrow=False,
        xanchor="left",
        yanchor="top",
        align="left",
        font={"size": 11, "color": _TEXT},
    )
    architecture_candidates = list(status.architecture_quantities)
    unresolved_quantity = next(
        (
            item
            for item in architecture_candidates
            if item.display_value == "未求解"
        ),
        None,
    )
    architecture_quantities = architecture_candidates[:5]
    if (
        unresolved_quantity is not None
        and unresolved_quantity not in architecture_quantities
    ):
        architecture_quantities = [
            *architecture_candidates[:4],
            unresolved_quantity,
        ]
    figure.add_annotation(
        x=0.535,
        y=0.73,
        text=quantity_lines(architecture_quantities),
        showarrow=False,
        xanchor="left",
        yanchor="top",
        align="left",
        font={"size": 11, "color": _TEXT},
    )
    figure.add_annotation(
        x=0.02,
        y=0.19,
        text=(
            f"<b>边界说明：</b>{escape(status.unresolved_scope)}。"
            "这是模型范围说明，不是计算故障；不会用 reference_* 数值冒充真实点位。"
        ),
        showarrow=False,
        xanchor="left",
        align="left",
        bgcolor="#EFF6FF",
        bordercolor="#BFDBFE",
        borderwidth=1,
        borderpad=7,
        font={"size": 11, "color": "#1E3A8A"},
    )
    figure.add_annotation(
        x=0.02,
        y=0.08,
        text=(
            f"参考求解器：{escape(status.reference_solver_mode)} · "
            f"物性工质：{escape(status.property_fluid)} · "
            f"{escape(status.solved_scope)}"
        ),
        showarrow=False,
        xanchor="left",
        font={"size": 10, "color": _MUTED},
    )
    figure.update_xaxes(range=[0.0, 1.0], visible=False, fixedrange=True)
    figure.update_yaxes(range=[0.0, 1.0], visible=False, fixedrange=True)
    _base_layout(figure, height=410)
    figure.update_layout(
        title={
            "text": (
                f"{escape(status.mode_label)} · {escape(status.support_label)}"
                f"<br><span style='font-size:11px;color:{_MUTED}'>"
                "高级循环系统总量视图（非 P-h 图 / 非真实压力点位）</span>"
            ),
            "x": 0.02,
            "xanchor": "left",
            "font": {"size": 15},
        },
        margin={"l": 18, "r": 18, "t": 72, "b": 18},
        showlegend=False,
        dragmode=False,
    )
    return figure


def system_equivalent_energy_cloud_figure(
    frame: pd.DataFrame,
    units: DisplayUnits | None = None,
) -> go.Figure:
    """Heatmap of solved whole-system energy rates for equivalent modes."""

    if not is_system_equivalent_cycle_frame(frame):
        raise ValueError("该结果不是 system_equivalent 支持级别")
    if frame.empty or "time_s" not in frame:
        raise ValueError("系统级等效能量云图无法绘制：时序数据为空或缺少 time_s")
    units = _display_units(units)
    candidates = (
        ("负载传入冷却液", "load_to_coolant_heat_w"),
        ("冷却液传入蒸发器壁", "coolant_to_evaporator_heat_w"),
        ("蒸发器等效吸热", "evaporator_heat_w"),
        ("压缩机等效功率", "compressor_power_w"),
        ("冷凝器等效排热", "condenser_heat_w"),
        ("并联双回路等效总能力", "parallel_equivalent_total_capacity_w"),
        (
            "并联双回路等效总压缩功率",
            "parallel_equivalent_total_compressor_power_w",
        ),
        ("EVI 蒸发器等效能力", "evi_equivalent_evaporator_capacity_w"),
        ("EVI 两段等效总压缩功率", "evi_equivalent_total_compressor_power_w"),
        ("EVI 等效中冷排热", "evi_equivalent_intercooler_heat_rejection_w"),
        ("复叠系统等效制冷能力", "cascade_equivalent_evaporator_capacity_w"),
        ("复叠等效热沉排热", "cascade_equivalent_heat_sink_rejection_w"),
        ("复叠等效热库存变化率", "cascade_equivalent_thermal_storage_power_w"),
        (
            "复叠高低温级等效总压缩功率",
            "cascade_equivalent_total_compressor_power_w",
        ),
        ("自复叠等效制冷能力", "auto_cascade_equivalent_evaporator_capacity_w"),
        ("自复叠等效热沉排热", "auto_cascade_equivalent_heat_sink_rejection_w"),
        ("R744 等效制冷能力", "r744_gas_cooler_equivalent_evaporator_capacity_w"),
        ("R744 气冷器边界等效排热", "r744_equivalent_gas_cooler_heat_rejection_w"),
    )
    rows: list[tuple[str, pd.Series]] = []
    for label, column in candidates:
        if column not in frame:
            continue
        numeric = pd.to_numeric(frame[column], errors="coerce") / 1000.0
        if numeric.notna().any():
            rows.append((label, numeric))
    if not rows:
        raise ValueError("系统级等效结果缺少可显示的能量总量字段")
    figure = go.Figure(
        go.Heatmap(
            x=units.time_from_s(frame["time_s"]),
            y=[label for label, _ in rows],
            z=pd.DataFrame({label: values for label, values in rows}).T.to_numpy(),
            zsmooth=False,
            connectgaps=False,
            colorscale="YlGnBu",
            colorbar={"title": {"text": "kW"}},
            hovertemplate=(
                f"系统总量=%{{y}}<br>时间=%{{x:.2f}} {units.time}<br>"
                "功率=%{z:.3f} kW<extra></extra>"
            ),
        )
    )
    _base_layout(figure, height=430)
    figure.update_layout(
        title=(
            "系统级等效能量流云图（已求解总量）"
            f"<br><span style='font-size:11px;color:{_MUTED}'>"
            "不包含真实冷媒压力、点位或局部库存</span>"
        ),
        xaxis_title=f"时间 / {units.time}",
        yaxis_title="",
        margin={"l": 142, "r": 72, "t": 78, "b": 50},
        hovermode="closest",
    )
    figure.update_yaxes(autorange="reversed")
    return figure


def refrigerant_loop_snapshot_figure(
    frame: pd.DataFrame,
    units: DisplayUnits | None = None,
    variable: str = "pressure",
) -> go.Figure:
    """Draw the recorded terminal four- or six-point refrigeration loop.

    This is a topology/status diagram.  It is intentionally not presented as
    a thermodynamic P-h chart or a spatial CFD field.
    """

    units = _display_units(units)
    if is_system_equivalent_cycle_frame(frame):
        return system_equivalent_cycle_state_figure(frame, units)
    suffix, colorbar_title, converter = _loop_variable_definition(variable, units)
    two_stage_frame = bool(
        "cycle_mode" in frame
        and frame["cycle_mode"].astype(str).eq("two_stage_compression").any()
    )
    points = _TWO_STAGE_CYCLE_POINTS if two_stage_frame else _CYCLE_POINTS
    _, values = _terminal_cycle_values(
        frame,
        suffix=suffix,
        converter=converter,
        points=points,
    )
    labels = [item[0] for item in points]
    xs = [item[2] for item in points]
    ys = [item[3] for item in points]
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
        (
            (
                (0, 1, "一级压缩"),
                (1, 2, "中间冷却"),
                (2, 3, "二级压缩"),
                (3, 4, "冷凝器"),
                (4, 5, "EEV"),
                (5, 0, "蒸发器"),
            )
            if two_stage_frame
            else (
                (0, 1, "压缩机"),
                (1, 2, "冷凝器"),
                (2, 3, "EEV"),
                (3, 0, "蒸发器"),
            )
        )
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
    annotation_offsets = (
        ((-46, 28), (-46, -22), (-18, -34), (18, -34), (46, -22), (46, 28))
        if two_stage_frame
        else ((-48, 28), (-48, -28), (48, -28), (48, 28))
    )
    for (label, _, x, y), value, (ax, ay) in zip(
        points,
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

    component_annotations = (
        (
            (0.05, 0.43, "一级压缩"),
            (0.24, 0.91, "中冷"),
            (0.47, 0.91, "二级压缩"),
            (0.77, 0.80, "冷凝器"),
            (0.94, 0.43, "EEV"),
            (0.50, 0.09, "蒸发器"),
        )
        if two_stage_frame
        else (
            (0.08, 0.50, "压缩机"),
            (0.50, 0.91, "冷凝器"),
            (0.92, 0.50, "EEV"),
            (0.50, 0.09, "蒸发器"),
        )
    )
    for x, y, text in component_annotations:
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

    arrow_segments = (
        (
            (0.12, 0.38, 0.12, 0.48),
            (0.22, 0.73, 0.28, 0.78),
            (0.44, 0.82, 0.51, 0.82),
            (0.72, 0.77, 0.78, 0.72),
            (0.86, 0.48, 0.86, 0.38),
            (0.62, 0.20, 0.52, 0.20),
        )
        if two_stage_frame
        else (
            (0.18, 0.47, 0.18, 0.58),
            (0.47, 0.80, 0.58, 0.80),
            (0.82, 0.53, 0.82, 0.42),
            (0.53, 0.20, 0.42, 0.20),
        )
    )
    for x0, y0, x1, y1 in arrow_segments:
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
                + (" · 双级集总动态" if two_stage_frame else "")
                + f"<br><span style='font-size:11px;color:{_MUTED}'>"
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
