import math
import unittest

from liquid_cooling_sim.components import (
    CompressorModel,
    PumpModel,
    ThermoState,
    ValveModel,
    normalize_zone_fractions,
)
from liquid_cooling_sim.config import default_config


class FakeRefrigerantBackend:
    def __init__(self) -> None:
        self.state_ph_calls: list[tuple[float, float]] = []

    def saturation_temperature(self, pressure_pa: float, quality: float) -> float:
        return 260.0 + pressure_pa / 100_000.0

    def state_pt(self, pressure_pa: float, temperature_k: float) -> ThermoState:
        return ThermoState(
            pressure_pa=pressure_pa,
            temperature_k=temperature_k,
            enthalpy_j_kg=400_000.0 + 1000.0 * (temperature_k - 270.0),
            entropy_j_kg_k=1700.0,
            density_kg_m3=10.0,
            internal_energy_j_kg=380_000.0,
            cp_j_kg_k=1000.0,
        )

    def state_ps(self, pressure_pa: float, entropy_j_kg_k: float) -> ThermoState:
        return ThermoState(
            pressure_pa=pressure_pa,
            temperature_k=320.0,
            enthalpy_j_kg=430_000.0,
            entropy_j_kg_k=entropy_j_kg_k,
            density_kg_m3=25.0,
            internal_energy_j_kg=410_000.0,
            cp_j_kg_k=1100.0,
        )

    def state_ph(self, pressure_pa: float, enthalpy_j_kg: float) -> ThermoState:
        self.state_ph_calls.append((pressure_pa, enthalpy_j_kg))
        return ThermoState(
            pressure_pa=pressure_pa,
            temperature_k=345.0,
            enthalpy_j_kg=enthalpy_j_kg,
            entropy_j_kg_k=1785.0,
            density_kg_m3=18.0,
            internal_energy_j_kg=enthalpy_j_kg - 42_000.0,
            cp_j_kg_k=1300.0,
        )


class ComponentTests(unittest.TestCase):
    def test_pump_operating_point_falls_as_resistance_rises(self) -> None:
        config = default_config().pump
        pump = PumpModel(config)

        low_resistance = pump.operating_point(1050.0, system_resistance_multiplier=0.5)
        high_resistance = pump.operating_point(1050.0, system_resistance_multiplier=2.0)

        self.assertGreater(low_resistance.flow_m3_s, high_resistance.flow_m3_s)
        self.assertGreater(high_resistance.flow_m3_s, 0.0)
        self.assertAlmostEqual(high_resistance.pump_pressure_pa, high_resistance.system_pressure_pa, places=6)

    def test_default_pump_curve_intersection_matches_ten_litres_per_minute(self) -> None:
        config = default_config().pump

        point = PumpModel(config).operating_point(1050.0)

        self.assertAlmostEqual(point.flow_m3_s * 60_000.0, 10.0, delta=0.1)

    def test_compressor_returns_positive_flow_and_power(self) -> None:
        config = default_config().compressor
        compressor = CompressorModel(config)

        result = compressor.evaluate(
            suction_pressure_pa=300_000.0,
            discharge_pressure_pa=1_000_000.0,
            superheat_k=8.0,
            speed_fraction=1.0,
            properties=FakeRefrigerantBackend(),
        )

        expected_flow = (
            config.displacement_m3_rev
            * config.speed_rev_s
            * config.volumetric_efficiency
            * 10.0
        )
        self.assertAlmostEqual(result.mass_flow_kg_s, expected_flow)
        self.assertGreater(result.power_w, 0.0)
        self.assertGreater(result.discharge.enthalpy_j_kg, result.suction.enthalpy_j_kg)

    def test_compressor_reconstructs_complete_discharge_from_actual_ph_state(self) -> None:
        config = default_config().compressor
        backend = FakeRefrigerantBackend()

        result = CompressorModel(config).evaluate(
            suction_pressure_pa=300_000.0,
            discharge_pressure_pa=1_000_000.0,
            superheat_k=8.0,
            speed_fraction=1.0,
            properties=backend,
        )

        expected_actual_h = result.suction.enthalpy_j_kg + (
            430_000.0 - result.suction.enthalpy_j_kg
        ) / config.isentropic_efficiency
        expected_discharge = ThermoState(
            pressure_pa=1_000_000.0,
            temperature_k=345.0,
            enthalpy_j_kg=expected_actual_h,
            entropy_j_kg_k=1785.0,
            density_kg_m3=18.0,
            internal_energy_j_kg=expected_actual_h - 42_000.0,
            cp_j_kg_k=1300.0,
        )
        self.assertEqual(
            (backend.state_ph_calls, result.discharge),
            ([(1_000_000.0, expected_actual_h)], expected_discharge),
        )

    def test_valve_never_flows_against_pressure_gradient(self) -> None:
        valve = ValveModel(flow_coefficient=1.0e-7, leakage_fraction=0.002)
        upstream = ThermoState(
            pressure_pa=1_000_000.0,
            temperature_k=300.0,
            enthalpy_j_kg=250_000.0,
            entropy_j_kg_k=1200.0,
            density_kg_m3=1100.0,
            internal_energy_j_kg=249_000.0,
            cp_j_kg_k=1400.0,
        )

        self.assertGreater(valve.mass_flow(upstream, 300_000.0, opening=0.5), 0.0)
        self.assertEqual(valve.mass_flow(upstream, 1_100_000.0, opening=1.0), 0.0)
        self.assertGreater(valve.mass_flow(upstream, 300_000.0, opening=0.0), 0.0)

    def test_zone_normalization_preserves_sum_and_minimum(self) -> None:
        normalized = normalize_zone_fractions([0.9, 0.2, -0.1], minimum=1.0e-4)

        self.assertTrue(math.isclose(sum(normalized), 1.0, rel_tol=0.0, abs_tol=1.0e-12))
        self.assertTrue(all(value >= 1.0e-4 for value in normalized))


if __name__ == "__main__":
    unittest.main()
