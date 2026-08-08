import math
import unittest
from dataclasses import FrozenInstanceError
from unittest.mock import patch

import numpy as np

from liquid_cooling_sim.components import ThermoState
from liquid_cooling_sim.config import default_config
from liquid_cooling_sim.moving_boundary import (
    InventoryFlows,
    MovingBoundaryModel,
    MovingBoundaryState,
    MovingBoundaryTargets,
)
from liquid_cooling_sim.properties import CoolPropRefrigerantBackend, PropertyRangeError


class SmoothBackend:
    def saturation_temperature(self, pressure_pa: float, quality: float) -> float:
        return 250.0 + 18.0 * math.log(pressure_pa / 100_000.0)

    def state_pq(self, pressure_pa: float, quality: float) -> ThermoState:
        temperature = self.saturation_temperature(pressure_pa, quality)
        rho_l = 1100.0 - 0.5 * (temperature - 250.0)
        rho_v = pressure_pa / (80.0 * temperature)
        density = 1.0 / ((1.0 - quality) / rho_l + quality / rho_v)
        h_l = 180_000.0 + 1300.0 * (temperature - 250.0)
        h_v = 390_000.0 + 900.0 * (temperature - 250.0)
        enthalpy = h_l * (1.0 - quality) + h_v * quality
        return ThermoState(
            pressure_pa,
            temperature,
            enthalpy,
            1000.0 + quality * 700.0,
            density,
            enthalpy - pressure_pa / density,
            1300.0 - quality * 300.0,
        )

    def state_pt(self, pressure_pa: float, temperature_k: float) -> ThermoState:
        saturation = self.saturation_temperature(pressure_pa, 1.0)
        if temperature_k >= saturation:
            base = self.state_pq(pressure_pa, 1.0)
            cp = 1000.0
            density = pressure_pa / (80.0 * temperature_k)
        else:
            base = self.state_pq(pressure_pa, 0.0)
            cp = 1400.0
            density = 1100.0
        enthalpy = base.enthalpy_j_kg + cp * (temperature_k - saturation)
        return ThermoState(
            pressure_pa,
            temperature_k,
            enthalpy,
            base.entropy_j_kg_k,
            density,
            enthalpy - pressure_pa / density,
            cp,
        )


class TemperatureBoundedBackend(SmoothBackend):
    minimum_temperature_k = 200.0
    maximum_temperature_k = 300.0


class NoSubcoolHeadroomBackend(TemperatureBoundedBackend):
    def saturation_temperature(self, pressure_pa: float, quality: float) -> float:
        return 200.55 if quality == 0.0 else 250.0


class MovingBoundaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = MovingBoundaryModel(default_config(), SmoothBackend())
        self.state = MovingBoundaryState.synthetic_default()

    def test_inventories_are_positive_and_zones_sum_to_one(self) -> None:
        inventory = self.model.inventory(self.state)

        self.assertGreater(inventory.low_mass_kg, 0.0)
        self.assertGreater(inventory.high_mass_kg, 0.0)
        self.assertGreater(inventory.low_energy_j, 0.0)
        self.assertGreater(inventory.high_energy_j, 0.0)
        self.assertAlmostEqual(sum(inventory.evaporator_fractions), 1.0)
        self.assertAlmostEqual(sum(inventory.condenser_fractions), 1.0)

    def test_subcool_cap_respects_backend_temperature_domain(self) -> None:
        config = default_config()
        # Isolate the backend-domain cap from the calibrated 20 K engineering
        # cap used by the default R134a preset.
        config.refrigerant.maximum_condenser_subcool_k = 100.0
        model = MovingBoundaryModel(config, TemperatureBoundedBackend())
        pressure_pa = 1_000_000.0
        saturation_k = model.properties.saturation_temperature(pressure_pa, 0.0)

        maximum = model.maximum_subcool_k(pressure_pa)

        self.assertAlmostEqual(
            maximum,
            saturation_k
            - model.properties.minimum_temperature_k
            - config.refrigerant.property_temperature_margin_k,
        )
        self.assertLess(maximum, config.refrigerant.maximum_condenser_subcool_k)

    def test_superheat_cap_respects_backend_temperature_domain(self) -> None:
        config = default_config()
        model = MovingBoundaryModel(config, TemperatureBoundedBackend())
        pressure_pa = 1_000_000.0
        saturation_k = model.properties.saturation_temperature(pressure_pa, 1.0)

        maximum = model.maximum_superheat_k(pressure_pa)

        self.assertAlmostEqual(
            maximum,
            model.properties.maximum_temperature_k
            - config.refrigerant.property_temperature_margin_k
            - saturation_k,
        )
        self.assertLess(maximum, config.refrigerant.maximum_evaporator_superheat_k)

    def test_r410a_subcool_cap_keeps_multiple_pressures_inside_pt_domain(self) -> None:
        config = default_config()
        config.refrigerant.name = "R410A"
        backend = CoolPropRefrigerantBackend("R410A")
        model = MovingBoundaryModel(config, backend)

        for pressure_pa in (1_000_000.0, 1_373_000.0, 2_000_000.0):
            with self.subTest(pressure_pa=pressure_pa):
                maximum = model.maximum_subcool_k(pressure_pa)
                liquid_temperature_k = (
                    backend.saturation_temperature(pressure_pa, 0.0) - maximum
                )
                self.assertGreaterEqual(
                    liquid_temperature_k + 1.0e-9,
                    backend.minimum_temperature_k
                    + config.refrigerant.property_temperature_margin_k,
                )

    def test_subcool_cap_rejects_pressure_with_no_property_headroom(self) -> None:
        model = MovingBoundaryModel(default_config(), NoSubcoolHeadroomBackend())

        with self.assertRaisesRegex(PropertyRangeError, "no valid subcooled PT state"):
            model.maximum_subcool_k(1_000_000.0)

    def test_mass_matrix_rhs_closes_mass_and_energy_balances(self) -> None:
        flows = InventoryFlows(
            compressor_kg_s=0.012,
            compressor_in_h_j_kg=405_000.0,
            compressor_out_h_j_kg=445_000.0,
            valve_kg_s=0.010,
            valve_h_j_kg=245_000.0,
            hot_gas_kg_s=0.0005,
            hot_gas_h_j_kg=445_000.0,
        )
        targets = MovingBoundaryTargets(
            evaporator_two_phase_fraction=0.82,
            condenser_superheat_fraction=0.18,
            condenser_two_phase_fraction=0.62,
        )

        derivative = self.model.derivative(
            self.state,
            flows,
            targets,
            evaporator_heat_w=3500.0,
            condenser_heat_w=4300.0,
        )
        residuals = self.model.balance_residuals(
            self.state,
            derivative,
            flows,
            evaporator_heat_w=3500.0,
            condenser_heat_w=4300.0,
        )

        self.assertLess(abs(residuals.low_mass_kg_s), 1.0e-8)
        self.assertLess(abs(residuals.high_mass_kg_s), 1.0e-8)
        self.assertLess(abs(residuals.low_energy_w), 1.0e-3)
        self.assertLess(abs(residuals.high_energy_w), 1.0e-3)

    def test_evaluate_reuses_one_jacobian_and_matches_separate_apis(self) -> None:
        flows = InventoryFlows(
            compressor_kg_s=0.012,
            compressor_in_h_j_kg=405_000.0,
            compressor_out_h_j_kg=445_000.0,
            valve_kg_s=0.010,
            valve_h_j_kg=245_000.0,
            hot_gas_kg_s=0.0005,
            hot_gas_h_j_kg=445_000.0,
        )
        targets = MovingBoundaryTargets(0.82, 0.18, 0.62)
        expected_inventory = self.model.inventory(self.state)
        expected_derivative = self.model.derivative(
            self.state,
            flows,
            targets,
            evaporator_heat_w=3500.0,
            condenser_heat_w=4300.0,
        )
        expected_residuals = self.model.balance_residuals(
            self.state,
            expected_derivative,
            flows,
            evaporator_heat_w=3500.0,
            condenser_heat_w=4300.0,
        )

        evaluate = getattr(self.model, "evaluate", None)
        self.assertIsNotNone(evaluate, "MovingBoundaryModel.evaluate is missing")
        with patch.object(self.model, "_jacobian", wraps=self.model._jacobian) as jacobian:
            evaluation = evaluate(
                self.state,
                flows,
                targets,
                evaporator_heat_w=3500.0,
                condenser_heat_w=4300.0,
            )

        self.assertEqual(jacobian.call_count, 1)
        self.assertEqual(evaluation.inventory, expected_inventory)
        np.testing.assert_allclose(
            evaluation.derivative.as_array(),
            expected_derivative.as_array(),
            rtol=0.0,
            atol=1.0e-12,
        )
        np.testing.assert_allclose(
            np.asarray(
                [
                    evaluation.residuals.low_mass_kg_s,
                    evaluation.residuals.low_energy_w,
                    evaluation.residuals.high_mass_kg_s,
                    evaluation.residuals.high_energy_w,
                ]
            ),
            np.asarray(
                [
                    expected_residuals.low_mass_kg_s,
                    expected_residuals.low_energy_w,
                    expected_residuals.high_mass_kg_s,
                    expected_residuals.high_energy_w,
                ]
            ),
            rtol=0.0,
            atol=1.0e-12,
        )
        self.assertLess(abs(evaluation.residuals.low_mass_kg_s), 1.0e-8)
        self.assertLess(abs(evaluation.residuals.high_mass_kg_s), 1.0e-8)
        self.assertLess(abs(evaluation.residuals.low_energy_w), 1.0e-3)
        self.assertLess(abs(evaluation.residuals.high_energy_w), 1.0e-3)
        with self.assertRaises(FrozenInstanceError):
            evaluation.inventory = expected_inventory

    def test_side_split_jacobian_matches_full_inventory_central_difference(self) -> None:
        states = (
            self.state,
            MovingBoundaryState(
                low_pressure_pa=self.state.low_pressure_pa,
                high_pressure_pa=self.state.high_pressure_pa,
                evaporator_two_phase_fraction=0.021,
                evaporator_superheat_k=self.state.evaporator_superheat_k,
                condenser_superheat_fraction=0.021,
                condenser_two_phase_fraction=0.70,
                condenser_subcool_k=self.state.condenser_subcool_k,
            ),
        )
        for state in states:
            with self.subTest(state=state):
                base = state.as_array()
                legacy = np.empty((4, base.size), dtype=float)
                for index, value in enumerate(base):
                    if index in (0, 1):
                        step = max(abs(value) * 1.0e-5, 10.0)
                    elif index in (2, 4, 5):
                        step = 1.0e-6
                    else:
                        step = 1.0e-4
                    upper = base.copy()
                    lower = base.copy()
                    upper[index] += step
                    lower[index] -= step
                    legacy[:, index] = (
                        self.model.inventory(
                            MovingBoundaryState.from_array(upper)
                        ).conserved_array()
                        - self.model.inventory(
                            MovingBoundaryState.from_array(lower)
                        ).conserved_array()
                    ) / (2.0 * step)

                np.testing.assert_array_equal(self.model._jacobian(state), legacy)

    def test_derivative_drives_zone_fractions_toward_targets(self) -> None:
        targets = MovingBoundaryTargets(0.90, 0.10, 0.75)
        derivative = self.model.derivative(
            self.state,
            InventoryFlows.zero(),
            targets,
            evaporator_heat_w=0.0,
            condenser_heat_w=0.0,
        )

        self.assertGreater(derivative.evaporator_two_phase_fraction, 0.0)
        self.assertLess(derivative.condenser_superheat_fraction, 0.0)
        self.assertGreater(derivative.condenser_two_phase_fraction, 0.0)

    def test_mode_signature_marks_disappeared_and_recreated_zones(self) -> None:
        disappeared = MovingBoundaryState(
            self.state.low_pressure_pa,
            self.state.high_pressure_pa,
            0.0,
            self.state.evaporator_superheat_k,
            0.0,
            0.9999,
            self.state.condenser_subcool_k,
        )

        self.assertEqual(
            self.model.mode_signature(disappeared),
            "evap:sh|cond:tp",
        )
        self.assertEqual(
            self.model.mode_signature(self.state),
            "evap:tp+sh|cond:sh+tp+sc",
        )

        zero_magnitude = MovingBoundaryState(
            self.state.low_pressure_pa,
            self.state.high_pressure_pa,
            self.state.evaporator_two_phase_fraction,
            0.1,
            self.state.condenser_superheat_fraction,
            self.state.condenser_two_phase_fraction,
            0.1,
        )
        self.assertEqual(
            self.model.mode_signature(zero_magnitude),
            "evap:tp|cond:sh+tp",
        )

    def test_lower_bound_modes_release_for_inward_derivatives(self) -> None:
        state = MovingBoundaryState(
            self.state.low_pressure_pa,
            self.state.high_pressure_pa,
            self.state.evaporator_two_phase_fraction,
            self.state.evaporator_superheat_k,
            self.state.condenser_superheat_fraction,
            0.000102,
            0.101,
        )
        flows = InventoryFlows(
            compressor_kg_s=0.012,
            compressor_in_h_j_kg=405_000.0,
            compressor_out_h_j_kg=445_000.0,
            valve_kg_s=0.010,
            valve_h_j_kg=245_000.0,
            hot_gas_kg_s=0.0005,
            hot_gas_h_j_kg=445_000.0,
        )
        derivative = self.model.derivative(
            state,
            flows,
            MovingBoundaryTargets(0.82, 0.18, 0.62),
            evaporator_heat_w=3500.0,
            condenser_heat_w=4300.0,
        )

        self.assertGreater(derivative.condenser_subcool_k, 0.0)
        self.assertGreater(derivative.condenser_two_phase_fraction, 0.0)
        residuals = self.model.balance_residuals(
            state,
            derivative,
            flows,
            evaporator_heat_w=3500.0,
            condenser_heat_w=4300.0,
        )
        self.assertLess(abs(residuals.low_mass_kg_s), 1.0e-8)
        self.assertLess(abs(residuals.high_mass_kg_s), 1.0e-8)


if __name__ == "__main__":
    unittest.main()
