import math
import unittest
from unittest.mock import patch

import liquid_cooling_sim.properties as properties_module

from liquid_cooling_sim.properties import (
    CoolPropRefrigerantBackend,
    CoolantPropertyBackend,
    PropertyRangeError,
)


class PropertyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.refrigerant = CoolPropRefrigerantBackend("R134a")
        cls.coolant = CoolantPropertyBackend("INCOMP::MEG[0.40]")

    def test_r134a_saturation_states_have_expected_phase_order(self) -> None:
        liquid = self.refrigerant.state_pq(300_000.0, 0.0)
        vapor = self.refrigerant.state_pq(300_000.0, 1.0)

        self.assertGreater(vapor.enthalpy_j_kg, liquid.enthalpy_j_kg)
        self.assertLess(vapor.density_kg_m3, liquid.density_kg_m3)
        self.assertAlmostEqual(vapor.temperature_k, liquid.temperature_k, places=3)

    def test_r410a_exposes_temperature_domain_and_rejects_pt_below_tmin(self) -> None:
        backend = CoolPropRefrigerantBackend("R410A")

        self.assertAlmostEqual(backend.minimum_temperature_k, 200.0, places=3)
        self.assertGreater(backend.maximum_temperature_k, 400.0)
        with self.assertRaisesRegex(PropertyRangeError, "outside"):
            backend.state_pt(1_373_000.0, backend.minimum_temperature_k - 0.01)

    def test_ethylene_glycol_properties_are_physical(self) -> None:
        state = self.coolant.state_tp(293.15, 200_000.0)

        self.assertGreater(state.density_kg_m3, 1000.0)
        self.assertLess(state.density_kg_m3, 1200.0)
        self.assertGreater(state.cp_j_kg_k, 3000.0)
        self.assertLess(state.cp_j_kg_k, 4500.0)
        self.assertGreater(state.viscosity_pa_s, 0.0)

    def test_coolant_rejects_temperature_outside_property_fit(self) -> None:
        with self.assertRaises(PropertyRangeError):
            self.coolant.state_tp(180.0, 200_000.0)

    def test_refrigerant_state_caches_use_exact_float_keys(self) -> None:
        reference = CoolPropRefrigerantBackend("R134a").state_pt(300_000.0, 300.0)
        cases = (
            ("state_pq", (300_000.0, 0.5)),
            ("state_pt", (300_000.0, 300.0)),
            ("state_ps", (300_000.0, reference.entropy_j_kg_k)),
            ("state_ph", (300_000.0, reference.enthalpy_j_kg)),
        )

        for method_name, inputs in cases:
            with self.subTest(method=method_name):
                backend = CoolPropRefrigerantBackend("R134a")
                method = getattr(backend, method_name)
                with patch.object(backend, "_update", wraps=backend._update) as update:
                    first = method(*inputs)
                    second = method(*inputs)
                    changed = method(math.nextafter(inputs[0], math.inf), inputs[1])

                self.assertEqual(first, second)
                self.assertIsInstance(changed, type(first))
                self.assertEqual(update.call_count, 2)

    def test_refrigerant_backend_instances_do_not_share_cached_values(self) -> None:
        first_backend = CoolPropRefrigerantBackend("R134a")
        second_backend = CoolPropRefrigerantBackend("R134a")

        with (
            patch.object(first_backend, "_update", wraps=first_backend._update) as first_update,
            patch.object(second_backend, "_update", wraps=second_backend._update) as second_update,
        ):
            first_backend.state_pq(310_000.0, 0.5)
            first_backend.state_pq(310_000.0, 0.5)
            second_backend.state_pq(310_000.0, 0.5)

        self.assertEqual(first_update.call_count, 1)
        self.assertEqual(second_update.call_count, 1)

    def test_refrigerant_state_cache_is_bounded_to_512_entries(self) -> None:
        backend = CoolPropRefrigerantBackend("R134a")
        cached_state = CoolPropRefrigerantBackend("R134a").state_pt(300_000.0, 300.0)

        with patch.object(backend, "_update", return_value=cached_state) as update:
            for offset in range(512):
                backend.state_pt(300_000.0 + offset, 300.0)
            backend.state_pt(300_511.0, 300.0)
            self.assertEqual(update.call_count, 512)

            backend.state_pt(300_512.0, 300.0)
            backend.state_pt(300_000.0, 300.0)

        self.assertEqual(update.call_count, 514)

    def test_failed_refrigerant_evaluation_is_not_cached(self) -> None:
        backend = CoolPropRefrigerantBackend("R134a")
        recovered = CoolPropRefrigerantBackend("R134a").state_pt(300_000.0, 300.0)

        with patch.object(
            backend,
            "_update",
            side_effect=(PropertyRangeError("invalid state"), recovered),
        ) as update:
            with self.assertRaisesRegex(PropertyRangeError, "invalid state"):
                backend.state_pt(325_000.0, 300.0)
            self.assertEqual(backend.state_pt(325_000.0, 300.0), recovered)

        self.assertEqual(update.call_count, 2)

    def test_coolant_state_cache_uses_exact_float_keys(self) -> None:
        backend = CoolantPropertyBackend("INCOMP::MEG[0.40]")
        original_props_si = properties_module.CP.PropsSI

        with patch.object(
            properties_module.CP,
            "PropsSI",
            wraps=original_props_si,
        ) as props_si:
            first = backend.state_tp(294.321, 200_000.0)
            calls_after_first = props_si.call_count
            second = backend.state_tp(294.321, 200_000.0)
            calls_after_repeat = props_si.call_count
            changed = backend.state_tp(math.nextafter(294.321, math.inf), 200_000.0)

        self.assertEqual(first, second)
        self.assertIsInstance(changed, type(first))
        self.assertGreater(calls_after_first, 0)
        self.assertEqual(calls_after_repeat, calls_after_first)
        self.assertGreater(props_si.call_count, calls_after_repeat)


if __name__ == "__main__":
    unittest.main()
