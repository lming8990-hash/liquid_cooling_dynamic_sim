import pandas as pd
import pytest

from liquid_cooling_sim.config import RefrigerationCycleMode, default_config
from liquid_cooling_sim.dashboard_charts import (
    overview_key_curve_figure,
    refrigerant_loop_snapshot_figure,
    system_equivalent_cycle_state_figure,
    system_equivalent_energy_cloud_figure,
    system_architecture_figure,
)
from liquid_cooling_sim.display_units import DisplayUnits


def _overview_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "time_s": [0.0, 60.0, 120.0],
            "tank_temperature_k": [303.15, 298.15, 293.15],
            "flow_m3_s": [10.0 / 60_000.0, 9.0 / 60_000.0, 8.0 / 60_000.0],
            "compressor_speed_fraction": [0.0, 0.6, 1.0],
            "eev_opening": [0.2, 0.5, 0.8],
        }
    )


def _cycle_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "time_s": [0.0, 180.0],
            "evaporator_outlet_pressure_pa": [700_000.0, 800_000.0],
            "compressor_discharge_pressure_pa": [1_800_000.0, 2_200_000.0],
            "condenser_outlet_pressure_pa": [1_700_000.0, 2_000_000.0],
            "eev_outlet_pressure_pa": [710_000.0, 820_000.0],
            "evaporator_outlet_temperature_k": [281.15, 283.15],
            "compressor_discharge_temperature_k": [335.15, 343.15],
            "condenser_outlet_temperature_k": [306.15, 308.15],
            "eev_outlet_temperature_k": [276.15, 278.15],
        }
    )


def _equivalent_cycle_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "time_s": [0.0, 180.0],
            "cycle_mode": [
                RefrigerationCycleMode.CASCADE.value,
                RefrigerationCycleMode.CASCADE.value,
            ],
            "cycle_transient_support_level": [
                "system_equivalent",
                "system_equivalent",
            ],
            "support_level": ["system_equivalent", "system_equivalent"],
            "reference_solver_mode": ["single_stage", "single_stage"],
            "property_fluid": ["R134a", "R134a"],
            "tank_temperature_k": [303.15, 293.15],
            "flow_m3_s": [10.0 / 60_000.0, 8.0 / 60_000.0],
            "load_to_coolant_heat_w": [3000.0, 4000.0],
            "coolant_to_evaporator_heat_w": [2800.0, 3900.0],
            "evaporator_heat_w": [2700.0, 3800.0],
            "compressor_power_w": [1000.0, 1500.0],
            "cascade_low_stage_charge_kg": [0.7, 0.7],
            "cascade_high_stage_charge_kg": [1.3, 1.3],
            "cascade_total_charge_kg": [2.0, 2.0],
            "cascade_charge_closure_kg": [0.0, 0.0],
            "cascade_equivalent_system_evaporator_heat_w": [2700.0, 3800.0],
            "cascade_equivalent_evaporator_capacity_w": [2700.0, 3800.0],
            "cascade_equivalent_thermal_storage_power_w": [100.0, 200.0],
            "cascade_equivalent_heat_sink_rejection_w": [3600.0, 5100.0],
            "cascade_equivalent_energy_closure_w": [0.0, 0.0],
            "cascade_equivalent_total_compressor_power_w": [1000.0, 1500.0],
            # Reference point values exist only for diagnostics and must not be plotted.
            "reference_evaporator_outlet_pressure_pa": [700_000.0, 800_000.0],
            "reference_compressor_discharge_pressure_pa": [
                1_800_000.0,
                2_200_000.0,
            ],
            "evaporator_outlet_pressure_pa": [float("nan"), float("nan")],
            "compressor_discharge_pressure_pa": [float("nan"), float("nan")],
        }
    )


def test_system_architecture_uses_real_plotly_shapes_and_colored_layers() -> None:
    figure = system_architecture_figure()

    assert len(figure.layout.shapes) >= 12
    assert len(figure.layout.annotations) >= 20
    annotation_text = " ".join(str(item.text) for item in figure.layout.annotations)
    assert "液体回路" in annotation_text
    assert "制冷剂回路" in annotation_text
    assert "蒸发器<br>液侧" in annotation_text
    assert "蒸发器<br>两相 / 过热" in annotation_text
    assert "蒸发器壁" in annotation_text
    assert "C_wall" in annotation_text
    assert "Q_lw" in annotation_text
    assert "Q_wr" in annotation_text
    assert "Q_lw − Q_wr = C_wall · dT_wall/dt" in annotation_text
    assert "仅换热" in annotation_text
    assert "质量不相通" in annotation_text
    assert "水箱温度 PID" in annotation_text
    assert "最终否决" in annotation_text
    shape_colors = {shape.line.color for shape in figure.layout.shapes}
    assert "#0968F0" in shape_colors
    assert "#D97706" in shape_colors
    assert "#16803B" in shape_colors
    assert "#DC2626" in shape_colors

    heat_flows = [
        item
        for item in figure.layout.annotations
        if item.arrowcolor == "#7C3AED"
    ]
    assert len(heat_flows) == 2
    assert all(item.arrowside in (None, "end") for item in heat_flows)
    assert all(item.startarrowhead in (None, 0) for item in heat_flows)
    assert all(item.x == pytest.approx(item.ax) for item in heat_flows)
    assert all(item.y < item.ay for item in heat_flows)

    wall_shapes = [
        shape
        for shape in figure.layout.shapes
        if shape.type == "rect" and shape.line.color == "#7C3AED"
    ]
    assert len(wall_shapes) == 1
    assert wall_shapes[0].x1 <= 7.0
    compact_labels = {
        "循环泵<br>H-Q · 惯性",
        "EEV<br>过热控制",
        "蒸发器<br>液侧",
        "蒸发器<br>两相 / 过热",
    }
    assert compact_labels.issubset(
        {str(item.text) for item in figure.layout.annotations}
    )


def test_system_architecture_replaces_mixed_tank_when_direct_loop_is_active() -> None:
    config = default_config()
    config.tank.in_loop = False
    config.tank.direct_loop_volume_m3 = 0.003

    figure = system_architecture_figure(config)

    annotation_text = " ".join(str(item.text) for item in figure.layout.annotations)
    assert "液体回路 · 水箱旁通" in annotation_text
    assert "直通回路<br>等效库存 3 L" in annotation_text
    assert "供液温度 PID" in annotation_text
    assert "混合水箱" not in annotation_text


def test_overview_key_curve_uses_recorded_values_and_display_units() -> None:
    config = default_config()
    config.tank.setpoint_k = 293.15
    figure = overview_key_curve_figure(
        _overview_frame(),
        config,
        DisplayUnits(temperature="°C", flow="m³/h", time="min"),
    )

    traces = {trace.name: trace for trace in figure.data}
    assert set(traces) == {
        "水箱温度",
        "设定温度",
        "流量",
        "压缩机转速",
        "EEV 开度",
    }
    assert list(traces["水箱温度"].y) == pytest.approx([30.0, 25.0, 20.0])
    assert list(traces["设定温度"].y) == pytest.approx([20.0, 20.0, 20.0])
    assert list(traces["流量"].y) == pytest.approx([0.6, 0.54, 0.48])
    assert list(traces["压缩机转速"].y) == pytest.approx([0.0, 60.0, 100.0])
    assert list(traces["EEV 开度"].y) == pytest.approx([20.0, 50.0, 80.0])
    assert list(traces["水箱温度"].x) == pytest.approx([0.0, 1.0, 2.0])
    assert traces["流量"].yaxis == "y2"
    assert figure.layout.hovermode == "x unified"


def test_overview_key_curve_names_control_node_as_supply_in_direct_loop() -> None:
    config = default_config()
    config.tank.in_loop = False

    figure = overview_key_curve_figure(_overview_frame(), config, DisplayUnits())

    names = [trace.name for trace in figure.data]
    assert "回路供液温度" in names
    assert "水箱温度" not in names


def test_overview_key_curve_skips_missing_columns_without_inventing_traces() -> None:
    frame = pd.DataFrame(
        {
            "time_s": [0.0, 1.0],
            "tank_temperature_k": [293.15, 292.15],
        }
    )
    figure = overview_key_curve_figure(frame, default_config(), DisplayUnits())

    assert [trace.name for trace in figure.data] == ["水箱温度", "设定温度"]


def test_overview_key_curve_without_recorded_time_is_explicitly_empty() -> None:
    frame = pd.DataFrame({"tank_temperature_k": [293.15, 292.15]})
    figure = overview_key_curve_figure(frame, default_config(), DisplayUnits())

    assert len(figure.data) == 0
    assert "time_s" in figure.layout.annotations[0].text


def test_overview_key_curve_can_show_configured_setpoint_without_tank_column() -> None:
    frame = pd.DataFrame({"time_s": [0.0, 1.0]})
    figure = overview_key_curve_figure(frame, default_config(), DisplayUnits())

    assert [trace.name for trace in figure.data] == ["设定温度"]


def test_pressure_snapshot_uses_terminal_cycle_values_and_pressure_units() -> None:
    figure = refrigerant_loop_snapshot_figure(
        _cycle_frame(),
        DisplayUnits(pressure="MPa(a)"),
        variable="pressure",
    )

    point_trace = next(trace for trace in figure.data if trace.name == "末端循环点位")
    assert list(point_trace.marker.color) == pytest.approx([0.8, 2.2, 2.0, 0.82])
    assert point_trace.marker.colorbar.title.text == "绝对压力 / MPa(a)"
    line_traces = [trace for trace in figure.data if trace.mode == "lines"]
    assert len(line_traces) >= 4 * 12
    assert len({trace.line.color for trace in line_traces}) > 8
    assert "当前末端状态示意（非P-h图/非CFD）" in figure.layout.title.text
    assert "180.000 s" in figure.layout.title.text
    assert point_trace.marker.colorbar.title.side == "top"
    assert point_trace.marker.colorbar.y <= -0.2
    assert figure.layout.margin.t >= 80
    assert figure.layout.margin.b >= 100


def test_temperature_snapshot_uses_terminal_cycle_values() -> None:
    figure = refrigerant_loop_snapshot_figure(
        _cycle_frame(),
        DisplayUnits(temperature="°C"),
        variable="temperature",
    )

    point_trace = next(trace for trace in figure.data if trace.name == "末端循环点位")
    assert list(point_trace.marker.color) == pytest.approx([10.0, 70.0, 35.0, 5.0])
    assert point_trace.marker.colorbar.title.text == "温度 / °C"


def test_system_equivalent_snapshot_switches_to_neutral_status_card() -> None:
    frame = _equivalent_cycle_frame()

    direct = system_equivalent_cycle_state_figure(frame, DisplayUnits())
    via_loop = refrigerant_loop_snapshot_figure(
        frame,
        DisplayUnits(pressure="MPa(a)"),
        variable="pressure",
    )

    for figure in (direct, via_loop):
        annotation_text = " ".join(
            str(annotation.text) for annotation in figure.layout.annotations
        )
        assert "复叠式双回路" in str(figure.layout.title.text)
        assert "系统级等效可运行" in str(figure.layout.title.text)
        assert "架构专属总量" in annotation_text
        assert "等效总压缩功率" in annotation_text
        assert "真实高低压" in annotation_text
        assert "不是计算故障" in annotation_text
        assert "reference_*" in annotation_text
        assert not any(trace.name == "末端循环点位" for trace in figure.data)


def test_system_equivalent_energy_cloud_uses_only_public_system_totals() -> None:
    figure = system_equivalent_energy_cloud_figure(
        _equivalent_cycle_frame(),
        DisplayUnits(time="min"),
    )

    heatmap = figure.data[0]
    labels = list(heatmap.y)
    assert "负载传入冷却液" in labels
    assert "复叠系统等效制冷能力" in labels
    assert all("reference" not in label.lower() for label in labels)
    assert list(heatmap.x) == pytest.approx([0.0, 3.0])
    assert "真实冷媒压力" in str(figure.layout.title.text)


@pytest.mark.parametrize(
    ("mode", "fields", "expected_text"),
    (
        (
            RefrigerationCycleMode.PARALLEL_DUAL_CIRCUIT,
            {
                "parallel_circuit_a_charge_kg": 0.6,
                "parallel_circuit_b_charge_kg": 0.6,
                "parallel_total_charge_kg": 1.2,
                "parallel_charge_closure_kg": 0.0,
                "parallel_circuit_a_equivalent_capacity_w": 1900.0,
                "parallel_circuit_b_equivalent_capacity_w": 1900.0,
                "parallel_equivalent_total_capacity_w": 3800.0,
                "parallel_equivalent_total_compressor_power_w": 1500.0,
            },
            "双回路等效总能力",
        ),
        (
            RefrigerationCycleMode.ECONOMIZED_VAPOR_INJECTION,
            {
                "evi_evaporator_mass_flow_kg_s": 0.025,
                "evi_injection_mass_flow_kg_s": 0.005,
                "evi_high_stage_mass_flow_kg_s": 0.030,
                "evi_mass_flow_closure_kg_s": 0.0,
                "evi_equivalent_evaporator_capacity_w": 3800.0,
                "evi_equivalent_low_stage_compressor_power_w": 600.0,
                "evi_equivalent_high_stage_compressor_power_w": 900.0,
                "evi_equivalent_total_compressor_power_w": 1500.0,
            },
            "两段等效总压缩功率",
        ),
        (
            RefrigerationCycleMode.AUTO_CASCADE,
            {
                "auto_cascade_total_charge_kg": 1.7,
                "auto_cascade_component_1_name": "R134a",
                "auto_cascade_component_1_mass_fraction": 0.6,
                "auto_cascade_component_1_mass_kg": 1.02,
                "auto_cascade_component_2_name": "R23",
                "auto_cascade_component_2_mass_fraction": 0.4,
                "auto_cascade_component_2_mass_kg": 0.68,
                "auto_cascade_total_mass_closure_kg": 0.0,
                "auto_cascade_equivalent_evaporator_capacity_w": 3800.0,
                "auto_cascade_equivalent_compressor_power_w": 1500.0,
                "auto_cascade_equivalent_heat_sink_rejection_w": 5200.0,
            },
            "自复叠等效制冷能力",
        ),
        (
            RefrigerationCycleMode.TRANSCRITICAL_CO2,
            {
                "property_fluid": "R744",
                "r744_gas_cooler_equivalent_evaporator_capacity_w": 3800.0,
                "r744_equivalent_compressor_power_w": 1500.0,
                "r744_equivalent_gas_cooler_heat_rejection_w": 5200.0,
                "r744_equivalent_energy_closure_w": 0.0,
                "r744_transcritical_pressure_solved": False,
                "r744_ejector_solved": False,
            },
            "气冷器边界等效排热",
        ),
    ),
)
def test_equivalent_status_card_covers_every_advanced_architecture(
    mode: RefrigerationCycleMode,
    fields: dict[str, object],
    expected_text: str,
) -> None:
    frame = _equivalent_cycle_frame().copy()
    frame["cycle_mode"] = mode.value
    for key, value in fields.items():
        frame[key] = value

    figure = system_equivalent_cycle_state_figure(frame)
    annotation_text = " ".join(
        str(annotation.text) for annotation in figure.layout.annotations
    )

    assert expected_text in annotation_text
    assert "真实" in annotation_text and "未求解" in annotation_text
    assert not any(
        "reference_evaporator_outlet_pressure_pa" in str(annotation.text)
        for annotation in figure.layout.annotations
    )


@pytest.mark.parametrize(
    ("frame", "message"),
    [
        (pd.DataFrame(), "时序数据为空"),
        (
            _cycle_frame().drop(columns=["eev_outlet_pressure_pa"]),
            "eev_outlet_pressure_pa",
        ),
    ],
)
def test_snapshot_rejects_empty_or_missing_key_data(
    frame: pd.DataFrame,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        refrigerant_loop_snapshot_figure(frame, DisplayUnits(), variable="pressure")


def test_snapshot_rejects_unknown_variable() -> None:
    with pytest.raises(ValueError, match="pressure.*temperature"):
        refrigerant_loop_snapshot_figure(
            _cycle_frame(),
            DisplayUnits(),
            variable="enthalpy",
        )
