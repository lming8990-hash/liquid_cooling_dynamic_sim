import unittest
from math import isnan

import pandas as pd

import liquid_cooling_sim.engine as engine_module

from liquid_cooling_sim.charts import (
    cycle_point_detail_figure,
    cycle_point_density_figure,
    cycle_point_enthalpy_figure,
    cycle_point_pressure_figure,
    cycle_point_temperature_figure,
    flow_actuator_figure,
    load_step_response_figure,
    refrigerant_flow_quality_figure,
    temperature_figure,
    zone_inventory_figure,
)
from liquid_cooling_sim.config import ScenarioId, default_config
from liquid_cooling_sim.display_units import DisplayUnits
from liquid_cooling_sim.engine import ScenarioSpec


def sample_frame() -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "time_s": [0.0, 2.0, 4.0],
            "tank_temperature_k": [293.15, 293.20, 293.25],
            "load_temperature_k": [297.15, 297.10, 297.05],
            "evaporator_wall_min_k": [294.15, 294.0, 293.9],
            "flow_l_min": [10.0, 9.8, 9.6],
            "eev_opening": [0.40, 0.45, 0.50],
            "eev_target_opening": [0.42, 0.47, 0.52],
            "hot_gas_opening": [0.0, 0.05, 0.10],
            "compressor_speed_fraction": [1.0, 0.9, 0.8],
            "compressor_speed_target_fraction": [1.0, 0.95, 0.85],
            "pid_output": [0.3, 0.4, 0.5],
            "load_power_w": [2000.0, 4000.0, 4000.0],
            "evaporator_heat_w": [2100.0, 2500.0, 3000.0],
            "load_to_coolant_heat_w": [1800.0, 2400.0, 2800.0],
            "coolant_to_evaporator_heat_w": [1700.0, 2300.0, 2750.0],
            "load_storage_power_w": [200.0, 1600.0, 1200.0],
            "cold_side_storage_power_w": [100.0, 100.0, 50.0],
            "evaporator_two_phase_fraction": [0.78, 0.75, 0.72],
            "condenser_superheat_fraction": [0.22, 0.23, 0.24],
            "condenser_two_phase_fraction": [0.58, 0.59, 0.60],
            "refrigerant_mass_kg": [1.1498, 1.1498, 1.1498],
            "superheat_k": [5.0, 5.5, 6.0],
            "subcool_k": [3.0, 3.2, 3.4],
            "compressor_path_active": [True, True, True],
            "compressor_refrigerant_mass_flow_kg_s": [0.020, 0.021, 0.022],
            "eev_refrigerant_mass_flow_kg_s": [0.019, 0.020, 0.021],
            "eev_outlet_vapor_quality": [0.20, 0.22, 0.24],
        }
    )
    states = {
        "compressor_suction": ([278.15, 279.15, 280.15], 300_000.0, 400_000.0, 14.0),
        "compressor_discharge": ([340.15, 341.15, 342.15], 1_200_000.0, 440_000.0, 42.0),
        "condenser_inlet": ([340.15, 341.15, 342.15], 1_200_000.0, 440_000.0, 42.0),
        "condenser_outlet": ([310.15, 309.15, 308.15], 1_200_000.0, 250_000.0, 1100.0),
        "evaporator_inlet": ([270.15, 270.65, 271.15], 300_000.0, 250_000.0, 55.0),
        "evaporator_outlet": ([278.15, 279.15, 280.15], 300_000.0, 400_000.0, 14.0),
        "eev_inlet": ([310.15, 309.15, 308.15], 1_200_000.0, 250_000.0, 1100.0),
        "eev_outlet": ([270.15, 270.65, 271.15], 300_000.0, 250_000.0, 55.0),
    }
    for prefix, (temperatures, pressure, enthalpy, density) in states.items():
        frame[f"{prefix}_temperature_k"] = temperatures
        frame[f"{prefix}_pressure_pa"] = [pressure] * 3
        frame[f"{prefix}_enthalpy_j_kg"] = [enthalpy] * 3
        frame[f"{prefix}_density_kg_m3"] = [density] * 3
    return frame


class ChartLayoutTests(unittest.TestCase):
    def test_load_step_response_chart_keeps_heat_path_evidence_and_event(self) -> None:
        figure = load_step_response_figure(
            sample_frame(),
            DisplayUnits(mass_flow="kg/h"),
            event_time_s=2.0,
        )

        names = {trace.name for trace in figure.data}
        self.assertTrue(
            {
                "热负载",
                "蒸发器制冷能力",
                "PID 制冷需求",
                "EEV 过热度目标开度",
                "压缩机实际转速比例",
                "压缩机冷媒流量",
                "负载→冷却液",
                "冷却液→蒸发器",
                "负载实体储热",
                "冷侧总储热",
            }
            <= names
        )
        self.assertEqual(len(figure.layout.shapes), 4)
        self.assertTrue(all(shape.x0 == 2.0 for shape in figure.layout.shapes))
        self.assertEqual(figure.layout.height, 900)
        self.assertEqual(figure.layout.yaxis4.title.text, "功率 / kW")

    def test_low_flow_effective_config_places_setpoint_at_251_15_k(self) -> None:
        helper = getattr(engine_module, "build_effective_config", None)
        self.assertIsNotNone(helper, "engine.build_effective_config is missing")
        effective = helper(
            default_config(),
            ScenarioSpec(
                id=ScenarioId.LOW_FLOW_FREEZE,
                setpoint_k=251.15,
                protection_enabled=True,
            ),
        )

        figure = temperature_figure(sample_frame(), effective)

        setpoint_line = next(
            shape for shape in figure.layout.shapes if shape.line.dash == "dash"
        )
        self.assertAlmostEqual(setpoint_line.y0 + 273.15, 251.15)
        self.assertAlmostEqual(setpoint_line.y1 + 273.15, 251.15)

    def test_temperature_autorange_does_not_flatten_data_for_distant_freeze_point(self) -> None:
        figure = temperature_figure(sample_frame(), default_config())

        lower, upper = figure.layout.yaxis.range
        self.assertGreater(lower, 15.0)
        self.assertLess(upper, 30.0)
        freeze_note = next(
            annotation
            for annotation in figure.layout.annotations
            if "冻结点" in annotation.text and "视窗外" in annotation.text
        )
        self.assertLess(freeze_note.y, 0.0)
        self.assertGreaterEqual(figure.layout.margin.b, 75)

    def test_temperature_chart_uses_supply_label_when_tank_is_bypassed(self) -> None:
        config = default_config()
        config.tank.in_loop = False

        figure = temperature_figure(sample_frame(), config)

        names = [trace.name for trace in figure.data]
        self.assertIn("回路供液温度", names)
        self.assertNotIn("水箱温度", names)

    def test_legends_are_anchored_above_plot_instead_of_below_chart(self) -> None:
        figures = (
            temperature_figure(sample_frame(), default_config()),
            flow_actuator_figure(sample_frame()),
            zone_inventory_figure(sample_frame()),
        )

        for figure in figures:
            self.assertEqual(figure.layout.legend.orientation, "h")
            self.assertGreaterEqual(figure.layout.legend.y, 1.0)
            self.assertGreaterEqual(figure.layout.margin.t, 80)
            self.assertLessEqual(figure.layout.margin.b, 90)

    def test_flow_and_actuator_chart_uses_real_values_on_separate_axes(self) -> None:
        figure = flow_actuator_figure(sample_frame())

        self.assertEqual(list(figure.data[1].y), [0.40, 0.45, 0.50])
        self.assertTrue(all(trace.yaxis == "y2" for trace in figure.data[1:]))
        self.assertEqual(figure.layout.yaxis.title.text, "流量 / L·min⁻¹")
        self.assertEqual(figure.layout.yaxis2.title.text, "执行器 / 0–1")
        self.assertEqual(tuple(figure.layout.yaxis2.range), (0.0, 1.05))

    def test_zone_fractions_and_refrigerant_inventory_use_separate_axes(self) -> None:
        figure = zone_inventory_figure(sample_frame())

        self.assertTrue(all(trace.yaxis in (None, "y") for trace in figure.data[:3]))
        self.assertEqual(figure.data[3].yaxis, "y2")
        self.assertEqual(figure.layout.yaxis.title.text, "经验固定区段比例 / 0–1")
        self.assertEqual(figure.layout.yaxis2.title.text, "冷媒库存 / kg")

    def test_nearly_constant_inventory_uses_engineering_scale_not_numerical_noise(self) -> None:
        frame = sample_frame()
        frame["refrigerant_mass_kg"] = [1.14980000000, 1.14980000003, 1.14979999998]

        figure = zone_inventory_figure(frame)

        lower, upper = figure.layout.yaxis2.range
        self.assertGreaterEqual(upper - lower, 0.02)
        self.assertLess(lower, frame["refrigerant_mass_kg"].min())
        self.assertGreater(upper, frame["refrigerant_mass_kg"].max())
        self.assertEqual(figure.layout.yaxis2.tickformat, ".3f")

    def test_cycle_point_small_multiples_cover_all_named_interfaces_and_units(self) -> None:
        source = sample_frame()
        source_copy = source.copy(deep=True)
        units = DisplayUnits(
            temperature="°F",
            pressure="psi(a)",
            time="min",
            enthalpy="Btu/lb",
            density="lb/ft³",
            mass_flow="kg/h",
        )
        figures = (
            cycle_point_temperature_figure(source, units),
            cycle_point_pressure_figure(source, units),
            cycle_point_enthalpy_figure(source, units),
            cycle_point_density_figure(source, units),
        )
        expected_names = {
            "压缩机吸气",
            "压缩机排气",
            "冷凝器进口",
            "冷凝器出口",
            "蒸发器进口",
            "蒸发器出口",
            "电子膨胀阀阀前",
            "电子膨胀阀阀后",
        }
        for figure in figures:
            self.assertEqual({trace.name for trace in figure.data}, expected_names)
            self.assertEqual(len(figure.data), 8)
            self.assertEqual(figure.layout.hovermode, "x unified")
        temperature = figures[0]
        self.assertEqual(float(temperature.data[0].x[1]), 2.0 / 60.0)
        self.assertAlmostEqual(float(temperature.data[0].y[0]), 41.0)
        self.assertEqual(temperature.layout.yaxis.title.text, "温度 / °F")
        self.assertEqual(figures[1].layout.yaxis.title.text, "压力 / psi(a)")
        self.assertEqual(figures[2].layout.yaxis.title.text, "比焓 / Btu·lb⁻¹")
        self.assertEqual(figures[3].layout.yaxis.title.text, "密度 / lb·ft⁻³")
        pd.testing.assert_frame_equal(source, source_copy)

    def test_cycle_point_detail_whole_system_deduplicates_physical_states(self) -> None:
        source = sample_frame()
        source_copy = source.copy(deep=True)
        units = DisplayUnits(
            temperature="°F",
            pressure="psi(a)",
            time="min",
            enthalpy="Btu/lb",
            density="lb/ft³",
        )

        temperature = cycle_point_detail_figure(
            source,
            units,
            view="whole_system",
            parameter="temperature",
        )
        pressure = cycle_point_detail_figure(
            source,
            units,
            view="whole_system",
            parameter="pressure",
        )
        enthalpy = cycle_point_detail_figure(
            source,
            units,
            view="whole_system",
            parameter="enthalpy",
        )
        density = cycle_point_detail_figure(
            source,
            units,
            view="whole_system",
            parameter="density",
        )

        primary_temperature = [
            trace for trace in temperature.data if trace.yaxis in (None, "y")
        ]
        temperature_deltas = [
            trace for trace in temperature.data if trace.yaxis == "y2"
        ]
        self.assertEqual(len(primary_temperature), 4)
        self.assertEqual(
            [trace.name for trace in primary_temperature],
            [
                "P1 蒸发器出口 / 压缩机吸气",
                "P2 压缩机排气 / 冷凝器进口",
                "P3 冷凝器出口 / EEV 阀前",
                "P4 EEV 阀后 / 蒸发器进口",
            ],
        )
        self.assertEqual(
            [trace.name for trace in temperature_deltas],
            ["蒸发器出口过热度", "冷凝器出口过冷度"],
        )
        self.assertEqual(list(temperature_deltas[0].y), [5.0, 5.5, 6.0])
        self.assertEqual(list(temperature_deltas[1].y), [3.0, 3.2, 3.4])
        self.assertTrue(all(trace.connectgaps is False for trace in temperature_deltas))
        self.assertEqual(len(pressure.data), 2)
        self.assertEqual(len(enthalpy.data), 3)
        self.assertEqual(len(density.data), 4)
        self.assertEqual(temperature.layout.title.text, "整机制冷循环连接点温度")
        self.assertEqual(temperature.layout.yaxis.title.text, "温度 / °F")
        self.assertEqual(temperature.layout.yaxis2.title.text, "温差 / ℃")
        self.assertEqual(temperature.layout.yaxis2.overlaying, "y")
        self.assertEqual(temperature.layout.yaxis2.side, "right")
        self.assertEqual(pressure.layout.yaxis.title.text, "压力 / psi(a)")
        self.assertEqual(enthalpy.layout.yaxis.title.text, "比焓 / Btu·lb⁻¹")
        self.assertEqual(density.layout.yaxis.title.text, "密度 / lb·ft⁻³")
        self.assertAlmostEqual(float(primary_temperature[0].x[1]), 2.0 / 60.0)
        self.assertAlmostEqual(float(primary_temperature[0].y[0]), 41.0)
        self.assertEqual(
            [trace.name for trace in pressure.data],
            ["低压侧 P4→P1（蒸发器侧）", "高压侧 P2→P3（冷凝器侧）"],
        )
        self.assertEqual(enthalpy.data[-1].name, "P3=P4 节流前后共同比焓")
        for non_temperature in (pressure, enthalpy, density):
            self.assertFalse(any(trace.yaxis == "y2" for trace in non_temperature.data))
            self.assertNotIn("yaxis2", non_temperature.layout.to_plotly_json())
        pd.testing.assert_frame_equal(source, source_copy)

    def test_cycle_point_temperature_chart_preserves_negative_signed_differences(self) -> None:
        frame = sample_frame()
        frame["superheat_k"] = [-2.0, 0.0, 3.0]
        frame["subcool_k"] = [4.0, 0.0, -1.5]

        figure = cycle_point_detail_figure(
            frame,
            view="whole_system",
            parameter="temperature",
        )
        by_name = {trace.name: trace for trace in figure.data}

        self.assertEqual(
            list(by_name["蒸发器出口过热度"].y),
            [-2.0, 0.0, 3.0],
        )
        self.assertEqual(
            list(by_name["冷凝器出口过冷度"].y),
            [4.0, 0.0, -1.5],
        )

    def test_cycle_point_detail_component_selection_and_overlap_rules(self) -> None:
        frame = sample_frame()

        condenser_temperature = cycle_point_detail_figure(
            frame,
            view="component",
            component="condenser",
            parameter="temperature",
        )
        evaporator_temperature = cycle_point_detail_figure(
            frame,
            view="component",
            component="evaporator",
            parameter="temperature",
        )
        compressor_temperature = cycle_point_detail_figure(
            frame,
            view="component",
            component="compressor",
            parameter="temperature",
        )
        eev_temperature = cycle_point_detail_figure(
            frame,
            view="component",
            component="eev",
            parameter="temperature",
        )
        condenser_pressure = cycle_point_detail_figure(
            frame,
            view="component",
            component="condenser",
            parameter="pressure",
        )
        evaporator_pressure = cycle_point_detail_figure(
            frame,
            view="component",
            component="evaporator",
            parameter="pressure",
        )
        eev_enthalpy = cycle_point_detail_figure(
            frame,
            view="component",
            component="eev",
            parameter="enthalpy",
        )

        self.assertEqual(
            [trace.name for trace in condenser_temperature.data],
            ["冷凝器进口", "冷凝器出口", "冷凝器出口过冷度"],
        )
        self.assertEqual(
            [trace.name for trace in evaporator_temperature.data],
            ["蒸发器进口", "蒸发器出口", "蒸发器出口过热度"],
        )
        self.assertEqual(
            [trace.name for trace in compressor_temperature.data],
            ["压缩机吸气", "压缩机排气"],
        )
        self.assertEqual(
            [trace.name for trace in eev_temperature.data],
            ["电子膨胀阀阀前", "电子膨胀阀阀后"],
        )
        self.assertEqual(condenser_temperature.data[-1].yaxis, "y2")
        self.assertEqual(evaporator_temperature.data[-1].yaxis, "y2")
        self.assertEqual(list(condenser_temperature.data[-1].y), [3.0, 3.2, 3.4])
        self.assertEqual(list(evaporator_temperature.data[-1].y), [5.0, 5.5, 6.0])
        self.assertEqual(condenser_temperature.layout.yaxis2.title.text, "温差 / ℃")
        self.assertEqual(evaporator_temperature.layout.yaxis2.title.text, "温差 / ℃")
        for unrelated_temperature in (compressor_temperature, eev_temperature):
            self.assertFalse(
                any(trace.yaxis == "y2" for trace in unrelated_temperature.data)
            )
            self.assertNotIn(
                "yaxis2",
                unrelated_temperature.layout.to_plotly_json(),
            )
        self.assertEqual(len(condenser_pressure.data), 1)
        self.assertEqual(condenser_pressure.data[0].name, "冷凝压力（进出口共用）")
        self.assertEqual(len(evaporator_pressure.data), 1)
        self.assertEqual(evaporator_pressure.data[0].name, "蒸发压力（进出口共用）")
        self.assertEqual(len(eev_enthalpy.data), 1)
        self.assertEqual(eev_enthalpy.data[0].name, "节流前后共同比焓 P3=P4")
        for non_temperature in (
            condenser_pressure,
            evaporator_pressure,
            eev_enthalpy,
        ):
            self.assertFalse(any(trace.yaxis == "y2" for trace in non_temperature.data))
            self.assertNotIn("yaxis2", non_temperature.layout.to_plotly_json())

    def test_cycle_point_detail_masks_only_nonflowing_compressor_states(self) -> None:
        frame = sample_frame()
        frame.loc[1, "compressor_path_active"] = False

        whole = cycle_point_detail_figure(frame, parameter="temperature")
        compressor = cycle_point_detail_figure(
            frame,
            view="component",
            component="compressor",
            parameter="temperature",
        )

        whole_by_name = {trace.name: trace for trace in whole.data}
        compressor_by_name = {trace.name: trace for trace in compressor.data}
        self.assertFalse(
            isnan(float(whole_by_name["P1 蒸发器出口 / 压缩机吸气"].y[1]))
        )
        self.assertTrue(
            isnan(float(whole_by_name["P2 压缩机排气 / 冷凝器进口"].y[1]))
        )
        self.assertFalse(
            isnan(float(whole_by_name["P3 冷凝器出口 / EEV 阀前"].y[1]))
        )
        self.assertFalse(
            isnan(float(whole_by_name["P4 EEV 阀后 / 蒸发器进口"].y[1]))
        )
        self.assertTrue(isnan(float(compressor_by_name["压缩机吸气"].y[1])))
        self.assertTrue(isnan(float(compressor_by_name["压缩机排气"].y[1])))
        self.assertTrue(all(trace.connectgaps is False for trace in compressor.data))

    def test_cycle_point_detail_rejects_unknown_choices(self) -> None:
        frame = sample_frame()

        with self.assertRaisesRegex(ValueError, "unsupported cycle-point parameter"):
            cycle_point_detail_figure(frame, parameter="entropy")
        with self.assertRaisesRegex(ValueError, "unsupported cycle-point view"):
            cycle_point_detail_figure(frame, view="all")
        with self.assertRaisesRegex(ValueError, "unsupported cycle-point component"):
            cycle_point_detail_figure(frame, view="component", component="receiver")

    def test_refrigerant_flow_chart_uses_selected_mass_flow_unit_and_quality_axis(self) -> None:
        figure = refrigerant_flow_quality_figure(
            sample_frame(),
            DisplayUnits(mass_flow="kg/h", time="min"),
        )

        self.assertEqual(len(figure.data), 3)
        self.assertAlmostEqual(float(figure.data[0].y[0]), 72.0)
        self.assertEqual(figure.layout.yaxis.title.text, "冷媒质量流量 / kg·h⁻¹")
        self.assertEqual(figure.layout.yaxis2.title.text, "干度 / 0–1")


if __name__ == "__main__":
    unittest.main()
