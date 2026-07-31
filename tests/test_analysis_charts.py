from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from liquid_cooling_sim.analysis_charts import (
    batch_case_comparison_figure,
    cycle_ph_figure,
    instantaneous_energy_flow_figure,
    protection_margin_heatmap_figure,
)
from liquid_cooling_sim.config import default_config
from liquid_cooling_sim.display_units import DisplayUnits


def _cycle_frame() -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "time_s": [0.0, 10.0],
            "compressor_path_active": [True, True],
        }
    )
    values = {
        "evaporator_outlet": ([280_000.0, 300_000.0], [390_000.0, 400_000.0], [280.0, 281.0]),
        "compressor_discharge": ([1_100_000.0, 1_200_000.0], [440_000.0, 450_000.0], [340.0, 342.0]),
        "condenser_outlet": ([1_100_000.0, 1_200_000.0], [250_000.0, 255_000.0], [305.0, 304.0]),
        "eev_outlet": ([280_000.0, 300_000.0], [250_000.0, 255_000.0], [270.0, 271.0]),
    }
    for prefix, (pressures, enthalpies, temperatures) in values.items():
        frame[f"{prefix}_pressure_pa"] = pressures
        frame[f"{prefix}_enthalpy_j_kg"] = enthalpies
        frame[f"{prefix}_temperature_k"] = temperatures
    return frame


def test_batch_comparison_uses_each_case_setpoint_and_event_alignment() -> None:
    first = default_config()
    second = default_config()
    first.tank.setpoint_k = 293.15
    second.tank.setpoint_k = 295.15
    frames = {
        "基准": pd.DataFrame(
            {"time_s": [0.0, 10.0, 20.0], "tank_temperature_k": [294.15, 293.15, 292.15]}
        ),
        "高设定": pd.DataFrame(
            {"time_s": [0.0, 10.0, 20.0], "tank_temperature_k": [296.15, 295.15, 294.15]}
        ),
    }
    units = DisplayUnits(time="min", temperature="°F")

    figure = batch_case_comparison_figure(
        frames,
        {"基准": first, "高设定": second},
        {"基准": 10.0, "高设定": 10.0},
        "temperature_error",
        units,
        align_to_event=True,
    )

    assert len(figure.data) == 2
    np.testing.assert_allclose(figure.data[0].x, [-1.0 / 6.0, 0.0, 1.0 / 6.0])
    np.testing.assert_allclose(figure.data[0].y, [1.8, 0.0, -1.8])
    np.testing.assert_allclose(figure.data[1].y, [1.8, 0.0, -1.8])
    assert figure.layout.xaxis.title.text == "相对事件时间 / min"
    assert figure.layout.yaxis.title.text.endswith("Δ°F")
    assert len(figure.layout.shapes) == 1


def test_batch_comparison_rejects_unknown_metric_and_degrades_missing_column() -> None:
    config = default_config()
    with pytest.raises(ValueError, match="unknown comparison metric"):
        batch_case_comparison_figure(
            {"基准": pd.DataFrame({"time_s": [0.0]})},
            {"基准": config},
            {"基准": None},
            "invented",
        )

    empty = batch_case_comparison_figure(
        {"基准": pd.DataFrame({"time_s": [0.0]})},
        {"基准": config},
        {"基准": None},
        "high_pressure",
    )
    assert len(empty.data) == 0
    assert "缺少该变量" in empty.layout.annotations[0].text


def test_batch_comparison_converts_refrigerant_mass_flow_units() -> None:
    config = default_config()
    figure = batch_case_comparison_figure(
        {
            "基准": pd.DataFrame(
                {
                    "time_s": [0.0, 1.0],
                    "compressor_refrigerant_mass_flow_kg_s": [0.01, 0.02],
                }
            )
        },
        {"基准": config},
        {"基准": None},
        "refrigerant_mass_flow",
        DisplayUnits(mass_flow="kg/h"),
    )

    np.testing.assert_allclose(figure.data[0].y, [36.0, 72.0])
    assert figure.layout.yaxis.title.text.endswith("kg/h")


def test_cycle_ph_uses_log_pressure_selected_sample_and_engineering_units() -> None:
    units = DisplayUnits(pressure="MPa(a)", enthalpy="kJ/kg", temperature="°C")
    figure = cycle_ph_figure(_cycle_frame(), 1, units)

    assert figure.layout.yaxis.type == "log"
    assert figure.layout.xaxis.title.text.endswith("kJ·kg⁻¹")
    assert figure.layout.yaxis.title.text.endswith("MPa(a)")
    selected = next(trace for trace in figure.data if trace.name == "当前状态点")
    np.testing.assert_allclose(selected.x, [400.0, 450.0, 255.0, 255.0])
    np.testing.assert_allclose(selected.y, [0.3, 1.2, 1.2, 0.3])
    assert list(selected.text) == ["P1", "P2", "P3", "P4"]
    assert "10 s" in figure.layout.title.text


def test_two_stage_cycle_ph_labels_finite_intermediate_inventory() -> None:
    frame = _cycle_frame()
    frame["cycle_mode"] = "two_stage_compression"
    source_prefixes = {
        "low_stage_suction": "evaporator_outlet",
        "low_stage_discharge": "compressor_discharge",
        "intercooler_outlet": "evaporator_outlet",
        "high_stage_discharge": "compressor_discharge",
    }
    for target, source in source_prefixes.items():
        for suffix in ("pressure_pa", "enthalpy_j_kg", "temperature_k"):
            frame[f"{target}_{suffix}"] = frame[f"{source}_{suffix}"]

    figure = cycle_ph_figure(frame, 1)

    self_title = str(figure.layout.title.text)
    assert "双级集总动态 P-h 轨迹" in self_title
    assert "中间点来自有限库存" in self_title
    assert "代数代理" not in self_title
    selected_points = next(trace for trace in figure.data if trace.name == "当前状态点")
    assert "P3 中间库存出口 / 二级吸气" in {
        str(item[0]) for item in selected_points.customdata
    }


def test_cycle_ph_does_not_connect_a_stopped_compressor_path() -> None:
    frame = _cycle_frame()
    frame.loc[1, "compressor_path_active"] = False

    figure = cycle_ph_figure(frame, 1)

    assert not any(trace.name == "选定时刻循环" for trace in figure.data)
    assert not any(trace.name == "当前状态点" for trace in figure.data)
    assert "未绘制当前循环" in figure.layout.title.text
    assert "高压露点代理" in figure.layout.annotations[0].text


def test_cycle_ph_treats_missing_path_flag_as_inactive_not_truthy_nan() -> None:
    frame = _cycle_frame()
    frame["compressor_path_active"] = [True, np.nan]

    figure = cycle_ph_figure(frame, 1)

    assert not any(trace.name == "选定时刻循环" for trace in figure.data)
    assert not any(trace.name == "当前状态点" for trace in figure.data)
    history = [trace for trace in figure.data if trace.name.endswith("历史轨迹")]
    assert all(len(trace.x) == 1 for trace in history)


def test_cycle_ph_missing_path_column_never_invents_an_active_cycle() -> None:
    frame = _cycle_frame().drop(columns="compressor_path_active")

    figure = cycle_ph_figure(frame, 1)

    assert not any(trace.name == "选定时刻循环" for trace in figure.data)
    assert not any(trace.name == "当前状态点" for trace in figure.data)
    assert not any(trace.name.endswith("历史轨迹") for trace in figure.data)
    assert "路径状态不可用" in figure.layout.title.text


def test_cycle_ph_rejects_a_nonfinite_selected_time() -> None:
    frame = _cycle_frame()
    frame.loc[1, "time_s"] = np.nan

    figure = cycle_ph_figure(frame, 1)

    assert len(figure.data) == 0
    assert "有限的时间记录" in figure.layout.annotations[0].text


def test_protection_heatmap_places_reference_and_trip_at_one_and_zero() -> None:
    config = default_config()
    frame = pd.DataFrame(
        {
            "time_s": [0.0, 60.0],
            "high_pressure_pa": [
                config.refrigerant.running_initial_high_pressure_pa,
                config.refrigerant.high_pressure_trip_pa,
            ],
            "low_pressure_pa": [
                config.refrigerant.running_initial_low_pressure_pa,
                config.refrigerant.low_pressure_trip_pa,
            ],
            "flow_m3_s": [
                config.pump.nominal_flow_m3_s,
                config.pump.nominal_flow_m3_s * config.protection.flow_trip_ratio,
            ],
            "freeze_margin_k": [
                config.protection.freeze_warning_margin_k,
                config.protection.freeze_trip_margin_k,
            ],
        }
    )

    figure = protection_margin_heatmap_figure(
        frame,
        config,
        DisplayUnits(time="min", pressure="MPa(a)"),
    )

    heatmap = figure.data[0]
    assert list(heatmap.y) == ["高压", "低压", "低流量", "防冻"]
    np.testing.assert_allclose(np.asarray(heatmap.z)[:, 0], np.ones(4))
    np.testing.assert_allclose(np.asarray(heatmap.z)[:, 1], np.zeros(4), atol=1.0e-12)
    np.testing.assert_allclose(heatmap.x, [0.0, 1.0])
    assert heatmap.zmid is None
    assert "0 跳机边界" in list(heatmap.colorbar.ticktext)
    boundary_markers = figure.data[1]
    assert boundary_markers.name == "× 达到/越过跳机边界"
    assert list(boundary_markers.x) == [1.0, 1.0, 1.0, 1.0]
    assert list(boundary_markers.y) == ["高压", "低压", "低流量", "防冻"]


def test_protection_heatmap_keeps_close_pressure_anchors_at_one() -> None:
    config = default_config()
    config.refrigerant.running_initial_low_pressure_pa = (
        config.refrigerant.low_pressure_trip_pa + 1.0
    )
    config.refrigerant.running_initial_high_pressure_pa = (
        config.refrigerant.high_pressure_trip_pa - 1.0
    )
    frame = pd.DataFrame(
        {
            "time_s": [0.0, 1.0],
            "high_pressure_pa": [
                config.refrigerant.running_initial_high_pressure_pa,
                config.refrigerant.high_pressure_trip_pa,
            ],
            "low_pressure_pa": [
                config.refrigerant.running_initial_low_pressure_pa,
                config.refrigerant.low_pressure_trip_pa,
            ],
        }
    )

    figure = protection_margin_heatmap_figure(frame, config)

    np.testing.assert_allclose(
        np.asarray(figure.data[0].z),
        [[1.0, 0.0], [1.0, 0.0]],
        atol=1.0e-12,
    )


def test_energy_flow_preserves_negative_storage_direction() -> None:
    frame = pd.DataFrame(
        {
            "time_s": [30.0],
            "load_power_w": [4000.0],
            "load_to_coolant_heat_w": [3500.0],
            "coolant_to_evaporator_heat_w": [3200.0],
            "evaporator_heat_w": [3000.0],
            "compressor_refrigerant_power_w": [1000.0],
            "condenser_refrigerant_heat_w": [4100.0],
            "condenser_air_heat_w": [4000.0],
            "ambient_tank_heat_w": [0.0],
            "heater_output_w": [0.0],
            "load_storage_power_w": [500.0],
            "tank_storage_power_w": [300.0],
            "evaporator_wall_storage_power_w": [200.0],
            "refrigerant_storage_power_w": [-100.0],
            "condenser_wall_storage_power_w": [100.0],
        }
    )

    figure = instantaneous_energy_flow_figure(frame, 0)

    sankey = figure.data[0]
    labels = list(sankey.link.label)
    reverse_index = labels.index("冷媒储能（反向）")
    assert sankey.link.value[reverse_index] == pytest.approx(0.1)
    assert sankey.node.label[sankey.link.source[reverse_index]] == "冷媒储能"
    assert sankey.node.label[sankey.link.target[reverse_index]] == "冷媒控制体"
    assert "30 s" in figure.layout.title.text


def test_two_stage_energy_flow_separates_intercooler_heat_from_compressor_work() -> None:
    frame = pd.DataFrame(
        {
            "time_s": [30.0],
            "cycle_mode": ["two_stage_compression"],
            "load_power_w": [4000.0],
            "load_to_coolant_heat_w": [3500.0],
            "coolant_to_evaporator_heat_w": [3200.0],
            "evaporator_heat_w": [3000.0],
            # Net compression-path boundary after 300 W is removed by the
            # finite-inventory intercooler energy sink.
            "compressor_refrigerant_power_w": [600.0],
            "intercooler_heat_rejection_w": [300.0],
            "condenser_refrigerant_heat_w": [3500.0],
            "condenser_air_heat_w": [3400.0],
        }
    )

    figure = instantaneous_energy_flow_figure(frame, 0)

    sankey = figure.data[0]
    labels = list(sankey.link.label)
    work_index = labels.index("两级压缩对冷媒做功")
    intercooler_index = labels.index("级间中冷排热")
    assert sankey.link.value[work_index] == pytest.approx(0.9)
    assert sankey.link.value[intercooler_index] == pytest.approx(0.3)
    assert sankey.node.label[sankey.link.target[intercooler_index]] == "环境"


def test_energy_flow_exposes_saved_storage_mismatch_as_unclosed_power() -> None:
    frame = pd.DataFrame(
        {
            "time_s": [30.0],
            "load_power_w": [4000.0],
            "load_to_coolant_heat_w": [3500.0],
            "coolant_to_evaporator_heat_w": [3200.0],
            "evaporator_heat_w": [3000.0],
            "compressor_refrigerant_power_w": [1000.0],
            "condenser_refrigerant_heat_w": [4100.0],
            "condenser_air_heat_w": [4000.0],
            "load_storage_power_w": [9999.0],
        }
    )

    figure = instantaneous_energy_flow_figure(frame, 0)

    sankey = figure.data[0]
    labels = list(sankey.link.label)
    mismatch_index = labels.index("负载功率差未闭合（反向）")
    assert "功率差未闭合" in list(sankey.node.label)
    assert sankey.link.value[mismatch_index] == pytest.approx(9.499)
    assert sankey.node.label[sankey.link.source[mismatch_index]] == "功率差未闭合"
    assert sankey.node.label[sankey.link.target[mismatch_index]] == "负载实体"


def test_energy_flow_missing_fields_is_explicit() -> None:
    figure = instantaneous_energy_flow_figure(pd.DataFrame({"time_s": [0.0]}), 0)
    assert len(figure.data) == 0
    assert "缺少分级换热" in figure.layout.annotations[0].text


def test_energy_flow_does_not_turn_a_required_nan_into_zero() -> None:
    frame = pd.DataFrame(
        {
            "time_s": [0.0],
            "load_power_w": [4000.0],
            "load_to_coolant_heat_w": [3500.0],
            "coolant_to_evaporator_heat_w": [3200.0],
            "evaporator_heat_w": [3000.0],
            "compressor_refrigerant_power_w": [np.nan],
            "condenser_refrigerant_heat_w": [4100.0],
            "condenser_air_heat_w": [4000.0],
        }
    )

    figure = instantaneous_energy_flow_figure(frame, 0)

    assert len(figure.data) == 0
    assert "必需能量字段含缺测值" in figure.layout.annotations[0].text
