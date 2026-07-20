import unittest

import numpy as np
import pandas as pd

from liquid_cooling_sim.display_units import DisplayUnits, display_comparison_table


class DisplayUnitsTests(unittest.TestCase):
    def test_absolute_and_delta_conversions_are_distinct(self) -> None:
        self.assertAlmostEqual(DisplayUnits(temperature="°C").temperature_from_k(273.15), 0.0)
        self.assertAlmostEqual(DisplayUnits(temperature="K").temperature_from_k(273.15), 273.15)
        fahrenheit = DisplayUnits(temperature="°F")
        self.assertAlmostEqual(fahrenheit.temperature_from_k(273.15), 32.0)
        self.assertAlmostEqual(fahrenheit.temperature_delta_from_k(10.0), 18.0)
        self.assertEqual(fahrenheit.temperature_delta_label, "Δ°F")

    def test_pressure_flow_time_and_iae_conversions(self) -> None:
        self.assertAlmostEqual(DisplayUnits(pressure="bar(a)").pressure_from_pa(100_000.0), 1.0)
        self.assertAlmostEqual(DisplayUnits(pressure="MPa(a)").pressure_from_pa(100_000.0), 0.1)
        self.assertAlmostEqual(DisplayUnits(pressure="kPa(a)").pressure_from_pa(100_000.0), 100.0)
        self.assertAlmostEqual(
            DisplayUnits(pressure="psi(a)").pressure_from_pa(100_000.0),
            14.5037738,
            places=6,
        )
        self.assertAlmostEqual(DisplayUnits(flow="L/min").flow_from_m3_s(0.001), 60.0)
        self.assertAlmostEqual(DisplayUnits(flow="m³/h").flow_from_m3_s(0.001), 3.6)
        self.assertAlmostEqual(DisplayUnits(time="min").time_from_s(120.0), 2.0)
        units = DisplayUnits(temperature="°F", time="min")
        self.assertAlmostEqual(units.iae_from_k_s(600.0), 18.0)
        self.assertEqual(units.iae_label, "Δ°F·min")

    def test_cycle_property_unit_conversions(self) -> None:
        self.assertAlmostEqual(
            DisplayUnits(enthalpy="kJ/kg").enthalpy_from_j_kg(250_000.0),
            250.0,
        )
        self.assertAlmostEqual(
            DisplayUnits(enthalpy="Btu/lb").enthalpy_from_j_kg(250_000.0),
            107.4806535,
            places=6,
        )
        self.assertAlmostEqual(
            DisplayUnits(density="lb/ft³").density_from_kg_m3(1000.0),
            62.4279606,
        )
        self.assertAlmostEqual(
            DisplayUnits(mass_flow="kg/h").mass_flow_from_kg_s(0.02),
            72.0,
        )
        self.assertEqual(
            DisplayUnits(enthalpy="Btu/lb").enthalpy_axis_label,
            "Btu·lb⁻¹",
        )

    def test_comparison_conversion_preserves_order_nan_and_source(self) -> None:
        source = pd.DataFrame(
            {
                "工况": ["A"],
                "末次记录/s": [120.0],
                "峰值温差/K": [10.0],
                "IAE/(K·s)": [600.0],
                "最小冻结裕量/K": [np.nan],
                "最高高压/bar": [1.0],
                "压缩机冷媒流量增量/(kg/s)": [0.02],
            }
        )
        original = source.copy(deep=True)

        displayed = display_comparison_table(
            source,
            DisplayUnits(
                temperature="°F",
                pressure="psi(a)",
                time="min",
                mass_flow="kg/h",
            ),
        )

        self.assertEqual(
            list(displayed.columns),
            [
                "工况",
                "末次记录/min",
                "峰值温差/Δ°F",
                "IAE/(Δ°F·min)",
                "最小冻结裕量/Δ°F",
                "最高高压/psi(a)",
                "压缩机冷媒流量增量/(kg·h⁻¹)",
            ],
        )
        self.assertAlmostEqual(displayed["末次记录/min"].iloc[0], 2.0)
        self.assertAlmostEqual(displayed["峰值温差/Δ°F"].iloc[0], 18.0)
        self.assertAlmostEqual(displayed["IAE/(Δ°F·min)"].iloc[0], 18.0)
        self.assertTrue(pd.isna(displayed["最小冻结裕量/Δ°F"].iloc[0]))
        self.assertAlmostEqual(
            displayed["压缩机冷媒流量增量/(kg·h⁻¹)"].iloc[0],
            72.0,
        )
        pd.testing.assert_frame_equal(source, original)


if __name__ == "__main__":
    unittest.main()
