import unittest

import numpy as np
import pandas as pd

from liquid_cooling_sim.charts import (
    actuator_state_cloud_figure,
    empirical_zone_cloud_figure,
    refrigerant_pressure_cloud_figure,
    thermal_state_cloud_figure,
)
from liquid_cooling_sim.config import default_config
from liquid_cooling_sim.display_units import DisplayUnits


def cloud_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "time_s": [0.0, 2.0, 4.0],
            "tank_temperature_k": [293.15, 294.15, 295.15],
            "load_temperature_k": [303.15, 302.15, 301.15],
            "evaporator_wall_min_k": [283.15, 284.15, 285.15],
            "condenser_wall_mean_k": [313.15, 314.15, 315.15],
            "low_pressure_pa": [250_000.0, 260_000.0, 270_000.0],
            "high_pressure_pa": [1_100_000.0, 1_200_000.0, 1_300_000.0],
            "eev_opening": [0.2, 0.4, 0.6],
            "hot_gas_opening": [0.1, 0.0, 0.3],
            "compressor_speed_fraction": [0.5, 0.7, 0.9],
            "compressor_request": [False, True, True],
            "compressor_running": [False, False, True],
            "compressor_request_blocked": [False, True, False],
            "evaporator_two_phase_fraction": [0.7, 0.6, 0.5],
            "condenser_superheat_fraction": [0.2, 0.25, 0.3],
            "condenser_two_phase_fraction": [0.6, 0.55, 0.5],
        }
    )


class ThermalStateCloudFigureTests(unittest.TestCase):
    def test_uses_only_saved_discrete_temperature_measurements(self) -> None:
        figure = thermal_state_cloud_figure(cloud_frame())

        self.assertEqual(len(figure.data), 1)
        trace = figure.data[0]
        self.assertEqual(trace.type, "heatmap")
        self.assertEqual(list(trace.x), [0.0, 2.0, 4.0])
        self.assertEqual(
            list(trace.y),
            ["负载实体", "水箱", "蒸发器最低壁温", "冷凝器平均壁温"],
        )
        np.testing.assert_allclose(
            np.asarray(trace.z, dtype=float),
            np.asarray(
                [
                    [30.0, 29.0, 28.0],
                    [20.0, 21.0, 22.0],
                    [10.0, 11.0, 12.0],
                    [40.0, 41.0, 42.0],
                ]
            ),
        )
        self.assertFalse(trace.zsmooth)

    def test_labels_make_discrete_non_cfd_meaning_and_units_explicit(self) -> None:
        figure = thermal_state_cloud_figure(cloud_frame())
        trace = figure.data[0]

        self.assertIn("离散", figure.layout.title.text)
        self.assertIn("非空间场", figure.layout.title.text)
        self.assertEqual(figure.layout.xaxis.title.text, "时间 / s")
        self.assertEqual(figure.layout.yaxis.title.text, "状态点")
        self.assertEqual(trace.colorbar.title.text, "°C")
        self.assertIn("温度=%{z:.2f} °C", trace.hovertemplate)
        self.assertIn("测点=%{y}", trace.hovertemplate)
        self.assertIsNotNone(trace.colorscale)

    def test_direct_loop_uses_supply_temperature_label(self) -> None:
        config = default_config()
        config.tank.in_loop = False

        figure = thermal_state_cloud_figure(cloud_frame(), config=config)

        self.assertEqual(
            list(figure.data[0].y),
            ["负载实体", "回路供液", "蒸发器最低壁温", "冷凝器平均壁温"],
        )


class RefrigerantPressureCloudFigureTests(unittest.TestCase):
    def test_contains_only_comparable_absolute_pressure_rows(self) -> None:
        figure = refrigerant_pressure_cloud_figure(cloud_frame())

        self.assertEqual(len(figure.data), 1)
        trace = figure.data[0]
        self.assertEqual(trace.type, "heatmap")
        self.assertEqual(list(trace.y), ["低压侧", "高压侧"])
        np.testing.assert_allclose(
            np.asarray(trace.z, dtype=float),
            np.asarray([[2.5, 2.6, 2.7], [11.0, 12.0, 13.0]]),
        )
        self.assertEqual(trace.colorbar.title.text, "bar(a)")
        self.assertIn("绝对压力=%{z:.3f} bar(a)", trace.hovertemplate)

    def test_has_engineering_axis_labels_and_state_cloud_title(self) -> None:
        figure = refrigerant_pressure_cloud_figure(cloud_frame())

        self.assertIn("高/低压状态云图", figure.layout.title.text)
        self.assertEqual(figure.layout.xaxis.title.text, "时间 / s")
        self.assertEqual(figure.layout.yaxis.title.text, "压力侧")
        self.assertEqual(figure.layout.yaxis.autorange, "reversed")


class AdditionalCloudFigureTests(unittest.TestCase):
    def test_actuator_cloud_uses_one_percent_scale_and_binary_rows(self) -> None:
        figure = actuator_state_cloud_figure(cloud_frame())
        trace = figure.data[0]

        self.assertEqual(trace.type, "heatmap")
        self.assertEqual(trace.zmin, 0.0)
        self.assertEqual(trace.zmax, 100.0)
        self.assertFalse(trace.zsmooth)
        self.assertFalse(trace.connectgaps)
        np.testing.assert_allclose(np.asarray(trace.z)[0], [20.0, 40.0, 60.0])
        np.testing.assert_allclose(np.asarray(trace.z)[3], [0.0, 100.0, 100.0])
        np.testing.assert_allclose(np.asarray(trace.z)[5], [0.0, 100.0, 0.0])
        self.assertIn("0–100%", figure.layout.title.text)
        self.assertIn("0/100", list(trace.y)[3])

    def test_empirical_zone_cloud_derives_complements_without_geometric_claim(self) -> None:
        figure = empirical_zone_cloud_figure(cloud_frame())
        trace = figure.data[0]
        values = np.asarray(trace.z, dtype=float)

        np.testing.assert_allclose(values[0] + values[1], 100.0)
        np.testing.assert_allclose(values[2] + values[3] + values[4], 100.0)
        self.assertEqual(trace.zmin, 0.0)
        self.assertEqual(trace.zmax, 100.0)
        self.assertFalse(trace.zsmooth)
        self.assertFalse(trace.connectgaps)
        self.assertIn("非几何", figure.layout.title.text)

    def test_selected_units_change_values_labels_and_time_only(self) -> None:
        units = DisplayUnits(temperature="°F", pressure="psi(a)", time="min")
        temperature = thermal_state_cloud_figure(cloud_frame(), units)
        pressure = refrigerant_pressure_cloud_figure(cloud_frame(), units)

        np.testing.assert_allclose(np.asarray(temperature.data[0].x), [0.0, 2 / 60, 4 / 60])
        np.testing.assert_allclose(np.asarray(temperature.data[0].z)[0], [86.0, 84.2, 82.4])
        self.assertEqual(temperature.data[0].colorbar.title.text, "°F")
        self.assertEqual(temperature.layout.xaxis.title.text, "时间 / min")
        self.assertEqual(pressure.data[0].colorbar.title.text, "psi(a)")
        self.assertIn("psi(a)", pressure.data[0].hovertemplate)


class CloudFigureValidationTests(unittest.TestCase):
    def test_empty_frame_is_rejected_by_both_cloud_figures(self) -> None:
        empty = cloud_frame().iloc[0:0]

        for builder in (
            thermal_state_cloud_figure,
            refrigerant_pressure_cloud_figure,
        ):
            with self.subTest(builder=builder.__name__):
                with self.assertRaisesRegex(ValueError, "时序数据为空"):
                    builder(empty)

    def test_missing_columns_are_reported_by_name(self) -> None:
        frame = cloud_frame().drop(
            columns=["condenser_wall_mean_k", "high_pressure_pa"]
        )

        with self.assertRaisesRegex(ValueError, "condenser_wall_mean_k"):
            thermal_state_cloud_figure(frame)
        with self.assertRaisesRegex(ValueError, "high_pressure_pa"):
            refrigerant_pressure_cloud_figure(frame)


if __name__ == "__main__":
    unittest.main()
