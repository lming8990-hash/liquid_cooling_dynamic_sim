import math
import unittest

import numpy as np

from liquid_cooling_sim.components import (
    CompressorModel,
    PumpModel,
    ThermoState,
    ValveModel,
    normalize_zone_fractions,
)
from liquid_cooling_sim.config import default_config
from liquid_cooling_sim.moving_boundary import (
    InventoryFlows,
    MovingBoundaryModel,
    MovingBoundaryState,
    MovingBoundaryTargets,
)


class _FiniteCompressorBackend:
    @staticmethod
    def _state(pressure_pa: float, temperature_k: float, enthalpy_j_kg: float) -> ThermoState:
        return ThermoState(
            pressure_pa=pressure_pa,
            temperature_k=temperature_k,
            enthalpy_j_kg=enthalpy_j_kg,
            entropy_j_kg_k=1700.0,
            density_kg_m3=10.0,
            internal_energy_j_kg=enthalpy_j_kg - 20_000.0,
            cp_j_kg_k=1000.0,
        )

    def saturation_temperature(self, pressure_pa: float, quality: float) -> float:
        del pressure_pa, quality
        return 270.0

    def state_pt(self, pressure_pa: float, temperature_k: float) -> ThermoState:
        return self._state(pressure_pa, temperature_k, 400_000.0)

    def state_ps(self, pressure_pa: float, entropy_j_kg_k: float) -> ThermoState:
        del entropy_j_kg_k
        return self._state(pressure_pa, 320.0, 430_000.0)

    def state_ph(self, pressure_pa: float, enthalpy_j_kg: float) -> ThermoState:
        return self._state(pressure_pa, 340.0, enthalpy_j_kg)


class AdversarialComponentTests(unittest.TestCase):
    @staticmethod
    def _upstream() -> ThermoState:
        return ThermoState(
            pressure_pa=1_000_000.0,
            temperature_k=300.0,
            enthalpy_j_kg=250_000.0,
            entropy_j_kg_k=1200.0,
            density_kg_m3=1000.0,
            internal_energy_j_kg=249_000.0,
            cp_j_kg_k=1400.0,
        )

    def test_valve_leakage_interpolates_to_but_never_above_full_cv(self) -> None:
        coefficient = 2.0e-7
        leakage = 0.02
        valve = ValveModel(coefficient, leakage)
        upstream = self._upstream()
        downstream_pressure_pa = 400_000.0
        full_cv_flow = coefficient * math.sqrt(
            upstream.density_kg_m3
            * (upstream.pressure_pa - downstream_pressure_pa)
        )

        self.assertAlmostEqual(
            valve.mass_flow(upstream, downstream_pressure_pa, opening=0.0),
            leakage * full_cv_flow,
        )
        self.assertAlmostEqual(
            valve.mass_flow(upstream, downstream_pressure_pa, opening=0.5),
            (leakage + (1.0 - leakage) * 0.5) * full_cv_flow,
        )
        self.assertAlmostEqual(
            valve.mass_flow(upstream, downstream_pressure_pa, opening=1.0),
            full_cv_flow,
        )
        self.assertAlmostEqual(
            valve.mass_flow(upstream, downstream_pressure_pa, opening=2.0),
            full_cv_flow,
        )

    def test_compressor_clamps_speed_fraction_to_closed_unit_interval(self) -> None:
        compressor = CompressorModel(default_config().compressor)
        backend = _FiniteCompressorBackend()
        stopped = compressor.evaluate(300_000.0, 1_000_000.0, 8.0, -2.0, backend)
        rated = compressor.evaluate(300_000.0, 1_000_000.0, 8.0, 1.0, backend)
        overdriven = compressor.evaluate(300_000.0, 1_000_000.0, 8.0, 2.0, backend)

        self.assertEqual(stopped.mass_flow_kg_s, 0.0)
        self.assertEqual(stopped.power_w, 0.0)
        self.assertAlmostEqual(overdriven.mass_flow_kg_s, rated.mass_flow_kg_s)
        self.assertAlmostEqual(overdriven.power_w, rated.power_w)

    def test_compressor_rejects_non_finite_inputs_and_non_positive_pressure_ratio(self) -> None:
        compressor = CompressorModel(default_config().compressor)
        backend = _FiniteCompressorBackend()
        invalid_cases = (
            (math.nan, 1_000_000.0, 8.0, 1.0),
            (300_000.0, math.inf, 8.0, 1.0),
            (300_000.0, 1_000_000.0, math.nan, 1.0),
            (300_000.0, 1_000_000.0, 8.0, math.nan),
            (300_000.0, 300_000.0, 8.0, 1.0),
            (400_000.0, 300_000.0, 8.0, 1.0),
        )
        for case in invalid_cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                compressor.evaluate(*case, properties=backend)

    def test_pump_rejects_invalid_density_resistance_and_speed(self) -> None:
        pump = PumpModel(default_config().pump)
        for density in (0.0, -1.0, math.nan, math.inf):
            with self.subTest(density=density), self.assertRaisesRegex(
                ValueError, "density"
            ):
                pump.operating_point(density)
        for multiplier in (-0.1, math.nan, math.inf):
            with self.subTest(multiplier=multiplier), self.assertRaisesRegex(
                ValueError, "resistance"
            ):
                pump.operating_point(1050.0, system_resistance_multiplier=multiplier)
        for speed in (-0.1, math.nan, math.inf):
            with self.subTest(speed=speed), self.assertRaisesRegex(ValueError, "speed"):
                pump.operating_point(1050.0, speed_ratio=speed)

        stopped = pump.operating_point(1050.0, speed_ratio=0.0)
        self.assertEqual(stopped.flow_m3_s, 0.0)
        self.assertEqual(stopped.pump_pressure_pa, 0.0)
        self.assertEqual(stopped.system_pressure_pa, 0.0)

    def test_zone_normalization_rejects_non_finite_values_and_minimum(self) -> None:
        for bad_value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=bad_value), self.assertRaisesRegex(
                ValueError, "fractions must be finite"
            ):
                normalize_zone_fractions([0.5, bad_value], minimum=1.0e-4)
        for bad_minimum in (math.nan, math.inf, -math.inf):
            with self.subTest(minimum=bad_minimum), self.assertRaisesRegex(
                ValueError, "minimum moving-zone fraction must be finite"
            ):
                normalize_zone_fractions([0.5, 0.5], minimum=bad_minimum)


class AdversarialMovingBoundaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = MovingBoundaryModel(default_config(), object())
        self.state = MovingBoundaryState.synthetic_default()
        self.targets = MovingBoundaryTargets(
            self.state.evaporator_two_phase_fraction,
            self.state.condenser_superheat_fraction,
            self.state.condenser_two_phase_fraction,
        )

    @staticmethod
    def _embedded_jacobian(matrix: np.ndarray) -> np.ndarray:
        jacobian = np.zeros((4, 7), dtype=float)
        jacobian[:, MovingBoundaryModel._SOLVED_INDICES] = matrix
        return jacobian

    def test_dimensionless_scaled_solve_handles_large_unit_disparity(self) -> None:
        matrix = np.diag([1.0e-7, 2.0e2, 3.0e-9, 4.0e3])
        jacobian = self._embedded_jacobian(matrix)
        flows = InventoryFlows(
            compressor_kg_s=0.012,
            compressor_in_h_j_kg=400_000.0,
            compressor_out_h_j_kg=445_000.0,
            valve_kg_s=0.010,
            valve_h_j_kg=250_000.0,
            hot_gas_kg_s=0.0005,
            hot_gas_h_j_kg=445_000.0,
        )

        derivative = self.model._solve_derivative(
            self.state,
            flows,
            self.targets,
            evaporator_heat_w=3500.0,
            condenser_heat_w=4300.0,
            jacobian=jacobian,
        )
        residuals = self.model._residuals_from_jacobian(
            derivative,
            flows,
            evaporator_heat_w=3500.0,
            condenser_heat_w=4300.0,
            jacobian=jacobian,
        )

        self.assertTrue(np.all(np.isfinite(derivative.as_array())))
        self.assertLess(abs(residuals.low_mass_kg_s), 1.0e-9)
        self.assertLess(abs(residuals.low_energy_w), 1.0e-3)
        self.assertLess(abs(residuals.high_mass_kg_s), 1.0e-9)
        self.assertLess(abs(residuals.high_energy_w), 1.0e-3)

    def test_rank_deficient_mass_matrix_fails_structurally(self) -> None:
        matrix = np.eye(4)
        matrix[:, 1] = matrix[:, 0]
        with self.assertRaisesRegex(ValueError, "rank deficient"):
            self.model._solve_derivative(
                self.state,
                InventoryFlows.zero(),
                self.targets,
                0.0,
                0.0,
                self._embedded_jacobian(matrix),
            )

    def test_nearly_singular_mass_matrix_fails_condition_gate(self) -> None:
        matrix = np.asarray(
            [
                [1.0, 1.0, 0.0, 0.0],
                [1.0, 1.0 + 1.0e-11, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        with self.assertRaisesRegex(ValueError, "ill-conditioned"):
            self.model._solve_derivative(
                self.state,
                InventoryFlows.zero(),
                self.targets,
                0.0,
                0.0,
                self._embedded_jacobian(matrix),
            )

    def test_non_finite_and_excessive_reported_residuals_fail(self) -> None:
        zero_derivative = MovingBoundaryState.from_array(np.zeros(7))
        jacobian = self._embedded_jacobian(np.eye(4))
        non_finite_jacobian = jacobian.copy()
        non_finite_jacobian[0, 0] = math.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.model._residuals_from_jacobian(
                zero_derivative,
                InventoryFlows.zero(),
                0.0,
                0.0,
                non_finite_jacobian,
            )

        with self.assertRaisesRegex(ValueError, "residual exceeds"):
            self.model._residuals_from_jacobian(
                zero_derivative,
                InventoryFlows(
                    compressor_kg_s=0.0,
                    compressor_in_h_j_kg=0.0,
                    compressor_out_h_j_kg=0.0,
                    valve_kg_s=0.01,
                    valve_h_j_kg=250_000.0,
                    hot_gas_kg_s=0.0,
                    hot_gas_h_j_kg=0.0,
                ),
                0.0,
                0.0,
                jacobian,
            )


if __name__ == "__main__":
    unittest.main()
