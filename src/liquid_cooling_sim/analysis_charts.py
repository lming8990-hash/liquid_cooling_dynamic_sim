"""Advanced, result-backed charts for the analysis workbench.

The builders in this module never solve or smooth the model.  They use only
saved time-series samples and the archived configuration that produced them.
"""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .config import SimulationConfig
from .display_units import DisplayUnits


COMPARISON_METRIC_LABELS = {
    "control_temperature": "控制节点温度",
    "load_temperature": "负载实体温度",
    "temperature_error": "控制温度偏差",
    "high_pressure": "高压",
    "low_pressure": "低压",
    "flow": "冷却液流量",
    "superheat": "实际过热度",
    "subcool": "实际过冷度",
    "eev_opening": "EEV 开度",
    "compressor_speed": "压缩机转速比例",
    "pid_output": "主温度 PID 标准化需求（正制冷/负加热）",
    "refrigerant_mass_flow": "压缩机冷媒质量流量",
    "freeze_margin": "冻结裕量",
    "load_power": "热负载输入",
    "evaporator_heat": "蒸发器冷媒侧吸热",
}

_SERIES_COLORS = (
    "#0969DA",
    "#D97706",
    "#16A34A",
    "#8250DF",
    "#EF2B2D",
    "#0891B2",
)

_POINTS = (
    ("evaporator_outlet", "P1 蒸发器出口 / 压缩机吸气", "#0969DA"),
    ("compressor_discharge", "P2 压缩机排气 / 冷凝器进口", "#EF2B2D"),
    ("condenser_outlet", "P3 冷凝器出口 / EEV 阀前", "#16A34A"),
    ("eev_outlet", "P4 EEV 阀后 / 蒸发器进口", "#8250DF"),
)

_TWO_STAGE_POINTS = (
    ("low_stage_suction", "P1 一级吸气 / 蒸发器出口", "#0969DA"),
    ("low_stage_discharge", "P2 一级排气", "#EF2B2D"),
    ("intercooler_outlet", "P3 中间库存出口 / 二级吸气", "#16A34A"),
    ("high_stage_discharge", "P4 二级排气", "#8250DF"),
    ("condenser_outlet", "P5 冷凝器出口 / EEV 阀前", "#D97706"),
    ("eev_outlet", "P6 EEV 阀后 / 蒸发器进口", "#0891B2"),
)


def _base_layout(figure: go.Figure, *, height: int, title: str) -> None:
    figure.update_layout(
        title=title,
        template="plotly_white",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={
            "family": 'Inter, "Segoe UI", "Microsoft YaHei UI", sans-serif',
            "color": "#0F172A",
            "size": 12,
        },
        hoverlabel={"namelength": -1},
        margin={"l": 72, "r": 38, "t": 82, "b": 62},
    )


def _empty_figure(title: str, message: str, *, height: int = 420) -> go.Figure:
    figure = go.Figure()
    _base_layout(figure, height=height, title=title)
    figure.add_annotation(
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        text=message,
        showarrow=False,
        font={"color": "#64748B"},
    )
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False)
    return figure


def _numeric(frame: pd.DataFrame, column: str) -> np.ndarray | None:
    if column not in frame:
        return None
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
    return values


def _comparison_values(
    frame: pd.DataFrame,
    metric: str,
    units: DisplayUnits,
    config: SimulationConfig,
) -> tuple[np.ndarray | None, str]:
    if metric == "control_temperature":
        raw = _numeric(frame, "tank_temperature_k")
        return (
            None if raw is None else np.asarray(units.temperature_from_k(raw)),
            units.temperature,
        )
    if metric == "load_temperature":
        raw = _numeric(frame, "load_temperature_k")
        return (
            None if raw is None else np.asarray(units.temperature_from_k(raw)),
            units.temperature,
        )
    if metric == "temperature_error":
        raw = _numeric(frame, "tank_temperature_k")
        if raw is None:
            return None, units.temperature_delta_label
        delta = raw - config.tank.setpoint_k
        return (
            np.asarray(units.temperature_delta_from_k(delta)),
            units.temperature_delta_label,
        )
    if metric in {"high_pressure", "low_pressure"}:
        raw = _numeric(frame, f"{metric}_pa")
        return (
            None if raw is None else np.asarray(units.pressure_from_pa(raw)),
            units.pressure,
        )
    if metric == "flow":
        raw = _numeric(frame, "flow_m3_s")
        if raw is None:
            flow_l_min = _numeric(frame, "flow_l_min")
            if flow_l_min is None:
                return None, units.flow
            return np.asarray(units.flow_from_l_min(flow_l_min)), units.flow
        return np.asarray(units.flow_from_m3_s(raw)), units.flow
    if metric in {"superheat", "subcool"}:
        raw = _numeric(frame, f"{metric}_k")
        return (
            None if raw is None else np.asarray(units.temperature_delta_from_k(raw)),
            units.temperature_delta_label,
        )
    if metric in {"eev_opening", "compressor_speed", "pid_output"}:
        column = (
            "eev_opening"
            if metric == "eev_opening"
            else (
                "compressor_speed_fraction"
                if metric == "compressor_speed"
                else "pid_output"
            )
        )
        raw = _numeric(frame, column)
        return (None if raw is None else 100.0 * raw), "%"
    if metric == "refrigerant_mass_flow":
        raw = _numeric(frame, "compressor_refrigerant_mass_flow_kg_s")
        return (
            None if raw is None else np.asarray(units.mass_flow_from_kg_s(raw)),
            units.mass_flow,
        )
    if metric == "freeze_margin":
        raw = _numeric(frame, "freeze_margin_k")
        return (
            None if raw is None else np.asarray(units.temperature_delta_from_k(raw)),
            units.temperature_delta_label,
        )
    if metric in {"load_power", "evaporator_heat"}:
        column = "load_power_w" if metric == "load_power" else "evaporator_heat_w"
        raw = _numeric(frame, column)
        return (None if raw is None else raw / 1000.0), "kW"
    raise ValueError(f"unknown comparison metric: {metric}")


def batch_case_comparison_figure(
    frames: Mapping[str, pd.DataFrame],
    configs: Mapping[str, SimulationConfig],
    event_times_s: Mapping[str, float | None],
    metric: str,
    units: DisplayUnits | None = None,
    *,
    align_to_event: bool = False,
) -> go.Figure:
    """Overlay one recorded variable for every case in a scenario batch."""

    if metric not in COMPARISON_METRIC_LABELS:
        raise ValueError(f"unknown comparison metric: {metric}")
    display = units or DisplayUnits()
    figure = go.Figure()
    plotted = 0
    axis_unit = ""
    for index, (label, frame) in enumerate(frames.items()):
        if label not in configs:
            continue
        time_s = _numeric(frame, "time_s")
        values, axis_unit = _comparison_values(
            frame,
            metric,
            display,
            configs[label],
        )
        if time_s is None or values is None:
            continue
        if align_to_event:
            event_time = event_times_s.get(label)
            if event_time is None or not isfinite(float(event_time)):
                continue
            time_s = time_s - float(event_time)
        x = np.asarray(display.time_from_s(time_s), dtype=float)
        values = np.asarray(values, dtype=float)
        valid = np.isfinite(x) & np.isfinite(values)
        if not np.any(valid):
            continue
        figure.add_trace(
            go.Scatter(
                x=x[valid].tolist(),
                y=values[valid].tolist(),
                mode="lines",
                name=label,
                line={"width": 2, "color": _SERIES_COLORS[index % len(_SERIES_COLORS)]},
                connectgaps=False,
                hovertemplate=(
                    f"{label}<br>时间=%{{x:.3g}} {display.time}<br>"
                    f"{COMPARISON_METRIC_LABELS[metric]}=%{{y:.4g}} {axis_unit}"
                    "<extra></extra>"
                ),
            )
        )
        plotted += 1

    title = f"批次工况对比 · {COMPARISON_METRIC_LABELS[metric]}"
    if not plotted:
        return _empty_figure(title, "当前批次缺少该变量的可比较记录。", height=440)
    _base_layout(figure, height=440, title=title)
    if align_to_event:
        figure.add_vline(
            x=0.0,
            line_dash="dot",
            line_color="#64748B",
            annotation_text="事件",
        )
    figure.update_xaxes(
        title=("相对事件时间" if align_to_event else "时间") + f" / {display.time}",
        showgrid=True,
        gridcolor="#E7EDF4",
        zeroline=False,
    )
    figure.update_yaxes(
        title=f"{COMPARISON_METRIC_LABELS[metric]} / {axis_unit}",
        showgrid=True,
        gridcolor="#E7EDF4",
        zeroline=(metric == "temperature_error"),
        zerolinecolor="#64748B",
    )
    figure.update_layout(
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
    )
    return figure


def cycle_ph_figure(
    frame: pd.DataFrame,
    sample_index: int,
    units: DisplayUnits | None = None,
) -> go.Figure:
    """Show recorded single-stage P1-P4 or lumped dynamic two-stage P1-P6 motion."""

    display = units or DisplayUnits()
    two_stage_frame = bool(
        "cycle_mode" in frame
        and frame["cycle_mode"].astype(str).eq("two_stage_compression").any()
    )
    points = _TWO_STAGE_POINTS if two_stage_frame else _POINTS
    required = [
        "time_s",
        *(
            item
            for prefix, _, _ in points
            for item in (
                f"{prefix}_pressure_pa",
                f"{prefix}_enthalpy_j_kg",
            )
        ),
    ]
    if frame.empty or any(column not in frame for column in required):
        return _empty_figure(
            "制冷循环 P-h 轨迹",
            (
                "当前结果缺少 P1–P6 压力或比焓字段，请重新运行该双级工况。"
                if two_stage_frame
                else "当前结果缺少 P1–P4 压力或比焓字段，请重新运行该工况。"
            ),
            height=470,
        )
    index = int(np.clip(sample_index, 0, len(frame) - 1))
    time_s = float(pd.to_numeric(frame["time_s"], errors="coerce").iloc[index])
    if not isfinite(time_s):
        return _empty_figure(
            "制冷循环 P-h 轨迹",
            "选定样本缺少有限的时间记录，未绘制当前循环。",
            height=470,
        )
    selected_h: list[float] = []
    selected_p: list[float] = []
    selected_labels: list[str] = []
    selected_colors: list[str] = []
    selected_temperature: list[float] = []
    figure = go.Figure()
    path_state_available = "compressor_path_active" in frame
    active_history = (
        frame["compressor_path_active"].eq(True).to_numpy()  # noqa: E712
        if path_state_available
        else np.zeros(len(frame), dtype=bool)
    )
    for prefix, label, color in points:
        h_raw = _numeric(frame, f"{prefix}_enthalpy_j_kg")
        p_raw = _numeric(frame, f"{prefix}_pressure_pa")
        if h_raw is None or p_raw is None:
            continue
        h = np.asarray(display.enthalpy_from_j_kg(h_raw), dtype=float)
        p = np.asarray(display.pressure_from_pa(p_raw), dtype=float)
        valid = np.isfinite(h) & np.isfinite(p) & (p > 0.0)
        valid &= active_history
        if np.any(valid):
            figure.add_trace(
                go.Scatter(
                    x=h[valid],
                    y=p[valid],
                    mode="lines",
                    name=f"{label} 历史轨迹",
                    line={"color": color, "width": 1, "dash": "dot"},
                    opacity=0.45,
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
        selected_h.append(float(h[index]))
        selected_p.append(float(p[index]))
        selected_labels.append(label)
        selected_colors.append(color)
        temperature = _numeric(frame, f"{prefix}_temperature_k")
        selected_temperature.append(
            float(display.temperature_from_k(temperature[index]))
            if temperature is not None and np.isfinite(temperature[index])
            else float("nan")
        )

    compressor_path_active = path_state_available and bool(active_history[index])
    if compressor_path_active:
        finite_selected = all(
            np.isfinite(selected_h)
            & np.isfinite(selected_p)
            & (np.asarray(selected_p) > 0.0)
        )
        if len(selected_h) != len(points) or not finite_selected:
            return _empty_figure(
                "制冷循环 P-h 轨迹",
                (
                    "选定运行样本的 P1–P6 状态不完整，无法构成双级集总动态循环。"
                    if two_stage_frame
                    else "选定运行样本的 P1–P4 状态不完整，无法构成循环。"
                ),
                height=470,
            )
        closed_h = [*selected_h, selected_h[0]]
        closed_p = [*selected_p, selected_p[0]]
        figure.add_trace(
            go.Scatter(
                x=closed_h,
                y=closed_p,
                mode="lines",
                line={"color": "#334155", "width": 2.5},
                name="选定时刻循环",
                hoverinfo="skip",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=selected_h,
                y=selected_p,
                mode="markers+text",
                text=[f"P{point_index}" for point_index in range(1, len(points) + 1)],
                textposition=(
                    [
                        "bottom left",
                        "top left",
                        "middle left",
                        "top right",
                        "middle right",
                        "bottom right",
                    ]
                    if two_stage_frame
                    else ["bottom left", "top left", "top right", "bottom right"]
                ),
                marker={
                    "size": 12,
                    "color": selected_colors,
                    "line": {"color": "#FFFFFF", "width": 1.5},
                },
                name="当前状态点",
                customdata=[
                    [label, temperature]
                    for label, temperature in zip(
                        selected_labels,
                        selected_temperature,
                        strict=True,
                    )
                ],
                hovertemplate=(
                    "%{customdata[0]}<br>比焓=%{x:.4g} "
                    f"{display.enthalpy}<br>压力=%{{y:.4g}} {display.pressure}<br>"
                    f"温度=%{{customdata[1]:.3g}} {display.temperature}<extra></extra>"
                ),
            )
        )
    displayed_time = float(display.time_from_s(time_s))
    _base_layout(
        figure,
        height=470,
        title=(
            (
                "双级集总动态 P-h 轨迹（中间点来自有限库存）"
                if two_stage_frame
                else "制冷循环 P-h 轨迹"
            )
            + f" · {displayed_time:.3g} {display.time}"
            + (
                "（停机/路径状态不可用，未绘制当前循环）"
                if not compressor_path_active
                else ""
            )
        ),
    )
    if not compressor_path_active:
        figure.add_annotation(
            x=0.5,
            y=1.02,
            xref="paper",
            yref="paper",
            text=(
                "压缩机路径无有效流量或路径状态缺失：不把高压露点代理误标为排气点，"
                "仅保留历史运行轨迹。"
            ),
            showarrow=False,
            font={"color": "#B45309"},
        )
    figure.update_xaxes(
        title=f"比焓 / {display.enthalpy_axis_label}",
        showgrid=True,
        gridcolor="#E7EDF4",
    )
    figure.update_yaxes(
        title=f"绝对压力 / {display.pressure}",
        type="log",
        showgrid=True,
        gridcolor="#E7EDF4",
    )
    figure.update_layout(showlegend=False)
    return figure


def protection_margin_heatmap_figure(
    frame: pd.DataFrame,
    config: SimulationConfig,
    units: DisplayUnits | None = None,
) -> go.Figure:
    """Plot normalized distance from each configured instantaneous trip edge."""

    display = units or DisplayUnits()
    time_s = _numeric(frame, "time_s")
    if time_s is None or frame.empty:
        return _empty_figure(
            "保护跳机边界裕量",
            "当前结果没有可用时间记录。",
            height=390,
        )
    finite_time = np.isfinite(time_s)
    if not np.any(finite_time):
        return _empty_figure(
            "保护跳机边界裕量",
            "当前结果没有有限的时间记录。",
            height=390,
        )
    time_s = time_s[finite_time]
    rows: list[np.ndarray] = []
    labels: list[str] = []
    actual: list[list[str]] = []

    high = _numeric(frame, "high_pressure_pa")
    if high is not None:
        high = high[finite_time]
        trip = config.refrigerant.high_pressure_trip_pa
        reference = config.refrigerant.running_initial_high_pressure_pa
        denominator = trip - reference
        if denominator > 0.0:
            rows.append((trip - high) / denominator)
            labels.append("高压")
            shown = np.asarray(display.pressure_from_pa(high), dtype=float)
            trip_shown = float(display.pressure_from_pa(trip))
            actual.append(
                [
                    f"{value:.4g} {display.pressure}；跳机 {trip_shown:.4g}"
                    for value in shown
                ]
            )

    low = _numeric(frame, "low_pressure_pa")
    if low is not None:
        low = low[finite_time]
        trip = config.refrigerant.low_pressure_trip_pa
        reference = config.refrigerant.running_initial_low_pressure_pa
        denominator = reference - trip
        if denominator > 0.0:
            rows.append((low - trip) / denominator)
            labels.append("低压")
            shown = np.asarray(display.pressure_from_pa(low), dtype=float)
            trip_shown = float(display.pressure_from_pa(trip))
            actual.append(
                [
                    f"{value:.4g} {display.pressure}；跳机 {trip_shown:.4g}"
                    for value in shown
                ]
            )

    flow = _numeric(frame, "flow_m3_s")
    if flow is None:
        flow_l_min = _numeric(frame, "flow_l_min")
        flow = None if flow_l_min is None else flow_l_min / 60_000.0
    if flow is not None:
        flow = flow[finite_time]
        ratio = flow / config.pump.nominal_flow_m3_s
        trip = config.protection.flow_trip_ratio
        rows.append((ratio - trip) / max(1.0 - trip, 1.0e-9))
        labels.append("低流量")
        shown = np.asarray(display.flow_from_m3_s(flow), dtype=float)
        trip_shown = float(
            display.flow_from_m3_s(
                config.pump.nominal_flow_m3_s * config.protection.flow_trip_ratio
            )
        )
        actual.append(
            [f"{value:.4g} {display.flow}；跳机比对应 {trip_shown:.4g}" for value in shown]
        )

    freeze = _numeric(frame, "freeze_margin_k")
    if freeze is not None:
        freeze = freeze[finite_time]
        trip = config.protection.freeze_trip_margin_k
        warning = config.protection.freeze_warning_margin_k
        rows.append((freeze - trip) / max(warning - trip, 1.0e-9))
        labels.append("防冻")
        shown = np.asarray(display.temperature_delta_from_k(freeze), dtype=float)
        trip_shown = float(display.temperature_delta_from_k(trip))
        actual.append(
            [
                f"{value:.4g} {display.temperature_delta_label}；跳机 {trip_shown:.4g}"
                for value in shown
            ]
        )

    if not rows:
        return _empty_figure(
            "保护跳机边界裕量",
            "当前结果缺少压力、流量和冻结裕量字段。",
            height=390,
        )
    z = np.vstack(rows)
    x = np.asarray(display.time_from_s(time_s), dtype=float)
    figure = go.Figure(
        go.Heatmap(
            x=x.tolist(),
            y=labels,
            z=z.tolist(),
            customdata=actual,
            zmin=-1.0,
            zmax=2.0,
            colorscale=[
                [0.00, "#B91C1C"],
                [0.30, "#EF4444"],
                [0.3333, "#F59E0B"],
                [0.56, "#FACC15"],
                [0.67, "#22C55E"],
                [1.00, "#15803D"],
            ],
            colorbar={
                "title": "归一化裕量",
                "tickvals": [-1.0, 0.0, 1.0, 2.0],
                "ticktext": ["≤−1", "0 跳机边界", "1 参考安全", "≥2"],
            },
            hovertemplate=(
                "%{y}<br>时间=%{x:.3g} "
                f"{display.time}<br>归一化裕量=%{{z:.3f}}<br>"
                "实际值=%{customdata}<extra></extra>"
            ),
            xgap=0,
            ygap=2,
        )
    )
    risk_rows, risk_columns = np.where(np.isfinite(z) & (z <= 0.0))
    if len(risk_rows):
        figure.add_trace(
            go.Scatter(
                x=[x[column] for column in risk_columns],
                y=[labels[row] for row in risk_rows],
                mode="markers",
                name="× 达到/越过跳机边界",
                marker={
                    "symbol": "x",
                    "size": 10,
                    "color": "#111827",
                    "line": {"width": 1.5, "color": "#FFFFFF"},
                },
                hovertemplate=(
                    "%{y}<br>时间=%{x:.3g} "
                    f"{display.time}<br>已达到或越过配置跳机边界<extra></extra>"
                ),
            )
        )
    _base_layout(figure, height=390, title="保护跳机边界裕量")
    figure.update_xaxes(title=f"时间 / {display.time}")
    figure.update_yaxes(title="保护通道", autorange="reversed")
    figure.update_layout(margin={"l": 72, "r": 116, "t": 72, "b": 58})
    return figure


def instantaneous_energy_flow_figure(
    frame: pd.DataFrame,
    sample_index: int,
    units: DisplayUnits | None = None,
) -> go.Figure:
    """Build a signed Sankey balance at one saved model sample."""

    display = units or DisplayUnits()
    required = (
        "time_s",
        "load_power_w",
        "load_to_coolant_heat_w",
        "coolant_to_evaporator_heat_w",
        "evaporator_heat_w",
        "compressor_refrigerant_power_w",
        "condenser_refrigerant_heat_w",
        "condenser_air_heat_w",
    )
    if frame.empty or any(column not in frame for column in required):
        return _empty_figure(
            "选定时刻能量流与储热",
            "当前结果缺少分级换热或压缩机冷媒功字段，请重新运行该工况。",
            height=470,
        )
    index = int(np.clip(sample_index, 0, len(frame) - 1))
    row = frame.iloc[index]
    required_values = pd.to_numeric(
        row[list(required)],
        errors="coerce",
    ).to_numpy(dtype=float)
    if not np.all(np.isfinite(required_values)):
        return _empty_figure(
            "选定时刻能量流与储热",
            "选定样本的必需能量字段含缺测值，未生成看似完整的能量流。",
            height=470,
        )

    def value(column: str, fallback: float = 0.0) -> float:
        raw = row.get(column, fallback)
        try:
            converted = float(raw)
        except (TypeError, ValueError):
            return fallback
        return converted if isfinite(converted) else fallback

    load_power = value("load_power_w")
    load_to_coolant = value("load_to_coolant_heat_w")
    coolant_to_evaporator = value("coolant_to_evaporator_heat_w")
    evaporator_heat = value("evaporator_heat_w")
    compressor_refrigerant_power = value("compressor_refrigerant_power_w")
    cycle_mode = str(row.get("cycle_mode", "single_stage"))
    intercooler_heat = (
        value("intercooler_heat_rejection_w")
        if cycle_mode == "two_stage_compression"
        else 0.0
    )
    # ``compressor_refrigerant_power_w`` is the net refrigerant-path boundary
    # after heat rejection from the finite interstage control volume.  A
    # two-stage Sankey restores that heat before labelling compressor work.
    compressor_work_to_refrigerant = compressor_refrigerant_power + intercooler_heat
    condenser_refrigerant_heat = value("condenser_refrigerant_heat_w")
    condenser_air_heat = value("condenser_air_heat_w")
    heater = value("heater_output_w")
    ambient_tank = value("ambient_tank_heat_w")

    expected_storage_values = (
        load_power - load_to_coolant,
        load_to_coolant - coolant_to_evaporator + heater + ambient_tank,
        coolant_to_evaporator - evaporator_heat,
        evaporator_heat
        + compressor_refrigerant_power
        - condenser_refrigerant_heat,
        condenser_refrigerant_heat - condenser_air_heat,
    )
    storage_values = (
        value("load_storage_power_w", load_power - load_to_coolant),
        value(
            "tank_storage_power_w",
            load_to_coolant - coolant_to_evaporator + heater + ambient_tank,
        ),
        value(
            "evaporator_wall_storage_power_w",
            coolant_to_evaporator - evaporator_heat,
        ),
        value(
            "refrigerant_storage_power_w",
            evaporator_heat
            + compressor_refrigerant_power
            - condenser_refrigerant_heat,
        ),
        value(
            "condenser_wall_storage_power_w",
            condenser_refrigerant_heat - condenser_air_heat,
        ),
    )
    node_labels = [
        "热负载输入",
        "负载实体",
        "冷却液",
        "蒸发器壁面",
        "冷媒控制体",
        "冷凝器壁面",
        "环境",
        (
            "两级压缩对冷媒做功"
            if cycle_mode == "two_stage_compression"
            else "压缩机对冷媒做功"
        ),
        "加热器",
        "负载储热",
        "液体储热",
        "蒸发器壁储热",
        "冷媒储能",
        "冷凝器壁储热",
    ]
    node_colors = [
        "#F59E0B",
        "#FB923C",
        "#38BDF8",
        "#60A5FA",
        "#8B5CF6",
        "#F87171",
        "#22C55E",
        "#A855F7",
        "#EAB308",
        "#CBD5E1",
        "#CBD5E1",
        "#CBD5E1",
        "#CBD5E1",
        "#CBD5E1",
    ]
    sources: list[int] = []
    targets: list[int] = []
    values_kw: list[float] = []
    link_labels: list[str] = []
    link_colors: list[str] = []

    def add_signed(
        source: int,
        target: int,
        power_w: float,
        label: str,
        color: str,
    ) -> None:
        if not isfinite(power_w) or abs(power_w) < 1.0e-6:
            return
        if power_w < 0.0:
            source, target = target, source
        sources.append(source)
        targets.append(target)
        values_kw.append(abs(power_w) / 1000.0)
        link_labels.append(label + ("（反向）" if power_w < 0.0 else ""))
        link_colors.append(color)

    add_signed(0, 1, load_power, "热负载输入", "rgba(245,158,11,0.48)")
    add_signed(1, 2, load_to_coolant, "负载→冷却液", "rgba(251,146,60,0.48)")
    add_signed(2, 3, coolant_to_evaporator, "冷却液→蒸发器壁面", "rgba(56,189,248,0.48)")
    add_signed(3, 4, evaporator_heat, "蒸发器壁面→冷媒", "rgba(96,165,250,0.48)")
    add_signed(
        7,
        4,
        compressor_work_to_refrigerant,
        (
            "两级压缩对冷媒做功"
            if cycle_mode == "two_stage_compression"
            else "压缩机对冷媒做功"
        ),
        "rgba(168,85,247,0.48)",
    )
    if cycle_mode == "two_stage_compression":
        add_signed(
            4,
            6,
            intercooler_heat,
            "级间中冷排热",
            "rgba(16,185,129,0.46)",
        )
    add_signed(4, 5, condenser_refrigerant_heat, "冷媒→冷凝器壁面", "rgba(139,92,246,0.48)")
    add_signed(5, 6, condenser_air_heat, "冷凝器壁面→环境", "rgba(248,113,113,0.48)")
    add_signed(6, 2, ambient_tank, "环境↔液体", "rgba(34,197,94,0.42)")
    add_signed(8, 2, heater, "加热器→液体", "rgba(234,179,8,0.46)")
    for component, storage, storage_power, label in zip(
        (1, 2, 3, 4, 5),
        (9, 10, 11, 12, 13),
        storage_values,
        ("负载储热", "液体储热", "蒸发器壁储热", "冷媒储能", "冷凝器壁储热"),
        strict=True,
    ):
        add_signed(
            component,
            storage,
            storage_power,
            label,
            "rgba(148,163,184,0.44)",
        )

    residuals = tuple(
        expected - recorded
        for expected, recorded in zip(
            expected_storage_values,
            storage_values,
            strict=True,
        )
    )
    residual_labels = (
        "负载功率差未闭合",
        "液体功率差未闭合",
        "蒸发器壁功率差未闭合",
        "冷媒功率差未闭合",
        "冷凝器壁功率差未闭合",
    )
    residual_tolerances = tuple(
        max(1.0e-3, 1.0e-9 * max(abs(expected), abs(recorded), 1.0))
        for expected, recorded in zip(
            expected_storage_values,
            storage_values,
            strict=True,
        )
    )
    if any(
        abs(residual) > tolerance
        for residual, tolerance in zip(residuals, residual_tolerances, strict=True)
    ):
        residual_node = len(node_labels)
        node_labels.append("功率差未闭合")
        node_colors.append("#DC2626")
        for component, residual, tolerance, label in zip(
            (1, 2, 3, 4, 5),
            residuals,
            residual_tolerances,
            residual_labels,
            strict=True,
        ):
            if abs(residual) <= tolerance:
                continue
            add_signed(
                component,
                residual_node,
                residual,
                label,
                "rgba(220,38,38,0.58)",
            )

    if not values_kw:
        return _empty_figure(
            "选定时刻能量流与储热",
            "选定样本没有有限的能量流记录。",
            height=470,
        )
    time_s = value("time_s")
    displayed_time = float(display.time_from_s(time_s))
    figure = go.Figure(
        go.Sankey(
            arrangement="snap",
            valueformat=".3f",
            valuesuffix=" kW",
            node={
                "label": node_labels,
                "color": node_colors,
                "pad": 15,
                "thickness": 16,
                "line": {"color": "#FFFFFF", "width": 0.8},
                "hovertemplate": "%{label}<extra></extra>",
            },
            link={
                "source": sources,
                "target": targets,
                "value": values_kw,
                "label": link_labels,
                "color": link_colors,
                "hovertemplate": "%{label}<br>%{value:.3f} kW<extra></extra>",
            },
        )
    )
    _base_layout(
        figure,
        height=470,
        title=f"选定时刻能量流与储热 · {displayed_time:.3g} {display.time}",
    )
    figure.update_layout(margin={"l": 20, "r": 20, "t": 82, "b": 30})
    return figure
