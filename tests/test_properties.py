import math
import unittest
from unittest.mock import patch

import liquid_cooling_sim.properties as properties_module

from liquid_cooling_sim.properties import (
    CoolPropRefrigerantBackend,
    CoolantPropertyBackend,
    PropertyError,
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

    def test_added_pure_refrigerants_support_cycle_property_pairs(self) -> None:
        for name, pressure_pa in (("R32", 900_000.0), ("R290", 450_000.0), ("R744", 4_000_000.0)):
            with self.subTest(refrigerant=name):
                backend = CoolPropRefrigerantBackend(name)
                liquid = backend.state_pq(pressure_pa, 0.0)
                vapor = backend.state_pq(pressure_pa, 1.0)
                superheated = backend.state_pt(
                    pressure_pa,
                    vapor.temperature_k + 8.0,
                )
                isentropic = backend.state_ps(
                    pressure_pa * 1.5,
                    superheated.entropy_j_kg_k,
                )
                throttled = backend.state_ph(
                    pressure_pa * 0.8,
                    liquid.enthalpy_j_kg,
                )

                self.assertGreater(vapor.enthalpy_j_kg, liquid.enthalpy_j_kg)
                self.assertLess(vapor.density_kg_m3, liquid.density_kg_m3)
                self.assertTrue(math.isfinite(isentropic.enthalpy_j_kg))
                self.assertTrue(math.isfinite(throttled.temperature_k))
                self.assertGreater(backend.critical_pressure_pa, pressure_pa)

    def test_r454c_exact_backend_preserves_bubble_dew_glide(self) -> None:
        backend = CoolPropRefrigerantBackend("R454C")
        bubble = backend.state_pq(700_000.0, 0.0)
        dew = backend.state_pq(700_000.0, 1.0)

        self.assertEqual(backend.backend_name, "HEOS")
        self.assertEqual(backend.backend_fluid_name.lower(), "r454c.mix")
        self.assertTrue(backend.uses_r454c_heos_fast_flash)
        self.assertIn("phase-envelope", backend.model_description)
        mass_fractions = backend._state.get_mass_fractions()
        self.assertAlmostEqual(mass_fractions[0], 0.215, places=6)
        self.assertAlmostEqual(mass_fractions[1], 0.785, places=6)
        self.assertGreater(dew.temperature_k, bubble.temperature_k)
        self.assertGreater(dew.temperature_k - bubble.temperature_k, 5.0)

    def test_r454c_phase_envelope_supports_high_pressure_mid_quality(self) -> None:
        backend = CoolPropRefrigerantBackend("R454C")

        two_phase = backend.state_pq(3_000_000.0, 0.5)

        self.assertTrue(math.isfinite(two_phase.temperature_k))
        self.assertTrue(math.isfinite(two_phase.enthalpy_j_kg))
        self.assertGreater(two_phase.density_kg_m3, 0.0)

    def test_explicit_r454c_mix_name_uses_the_same_exact_fast_backend(self) -> None:
        backend = CoolPropRefrigerantBackend("HEOS::R454C.mix")

        self.assertEqual(backend.backend_name, "HEOS")
        self.assertEqual(backend.backend_fluid_name, "R454C.mix")
        self.assertTrue(backend.uses_r454c_heos_fast_flash)

    def test_r454c_fast_ps_and_ph_match_direct_heos(self) -> None:
        backend = CoolPropRefrigerantBackend("R454C")
        direct = properties_module.AbstractState("HEOS", "R454C.mix")
        low_pressure_pa = 500_000.0
        high_pressure_pa = 1_900_000.0

        direct.update(properties_module.CP.PQ_INPUTS, low_pressure_pa, 1.0)
        suction_temperature_k = direct.T() + 5.0
        direct.update(
            properties_module.CP.PT_INPUTS,
            low_pressure_pa,
            suction_temperature_k,
        )
        suction_enthalpy_j_kg = direct.hmass()
        suction_entropy_j_kg_k = direct.smass()

        direct.update(
            properties_module.CP.PSmass_INPUTS,
            high_pressure_pa,
            suction_entropy_j_kg_k,
        )
        isentropic_reference = (
            direct.T(),
            direct.hmass(),
            direct.smass(),
            direct.rhomass(),
        )
        isentropic = backend.state_ps(
            high_pressure_pa,
            suction_entropy_j_kg_k,
        )
        self.assertAlmostEqual(
            isentropic.temperature_k,
            isentropic_reference[0],
            delta=1.0e-5,
        )
        self.assertAlmostEqual(
            isentropic.enthalpy_j_kg,
            isentropic_reference[1],
            delta=1.0e-2,
        )
        self.assertAlmostEqual(
            isentropic.entropy_j_kg_k,
            isentropic_reference[2],
            delta=1.0e-5,
        )
        self.assertAlmostEqual(
            isentropic.density_kg_m3,
            isentropic_reference[3],
            delta=1.0e-5,
        )

        discharge_enthalpy_j_kg = suction_enthalpy_j_kg + (
            isentropic_reference[1] - suction_enthalpy_j_kg
        ) / 0.62
        direct.update(
            properties_module.CP.HmassP_INPUTS,
            discharge_enthalpy_j_kg,
            high_pressure_pa,
        )
        discharge_reference = (direct.T(), direct.rhomass())
        discharge = backend.state_ph(
            high_pressure_pa,
            discharge_enthalpy_j_kg,
        )
        self.assertAlmostEqual(
            discharge.temperature_k,
            discharge_reference[0],
            delta=1.0e-5,
        )
        self.assertAlmostEqual(
            discharge.density_kg_m3,
            discharge_reference[1],
            delta=1.0e-5,
        )

        direct.update(properties_module.CP.PQ_INPUTS, high_pressure_pa, 0.0)
        condenser_bubble_temperature_k = direct.T()
        direct.update(
            properties_module.CP.PT_INPUTS,
            high_pressure_pa,
            condenser_bubble_temperature_k - 3.5,
        )
        valve_inlet_enthalpy_j_kg = direct.hmass()
        direct.update(
            properties_module.CP.HmassP_INPUTS,
            valve_inlet_enthalpy_j_kg,
            low_pressure_pa,
        )
        valve_outlet_reference = (direct.T(), direct.rhomass())
        valve_outlet = backend.state_ph(
            low_pressure_pa,
            valve_inlet_enthalpy_j_kg,
        )
        self.assertAlmostEqual(
            valve_outlet.temperature_k,
            valve_outlet_reference[0],
            delta=1.0e-5,
        )
        self.assertAlmostEqual(
            valve_outlet.density_kg_m3,
            valve_outlet_reference[1],
            delta=1.0e-5,
        )

    def test_r454c_fast_pt_matches_direct_heos_on_both_single_phase_sides(self) -> None:
        backend = CoolPropRefrigerantBackend("R454C")
        direct = properties_module.AbstractState("HEOS", "R454C.mix")
        direct.build_phase_envelope("")

        cases: list[tuple[float, float]] = []
        for pressure_pa in (500_000.0, 1_900_000.0, 3_200_000.0):
            direct.update(properties_module.CP.PQ_INPUTS, pressure_pa, 0.0)
            bubble_temperature_k = direct.T()
            direct.update(properties_module.CP.PQ_INPUTS, pressure_pa, 1.0)
            dew_temperature_k = direct.T()
            cases.extend(
                (
                    (pressure_pa, dew_temperature_k + 0.05),
                    (pressure_pa, dew_temperature_k + 20.0),
                    (pressure_pa, bubble_temperature_k - 0.05),
                    (pressure_pa, bubble_temperature_k - 20.0),
                )
            )

        for pressure_pa, temperature_k in cases:
            with self.subTest(pressure_pa=pressure_pa, temperature_k=temperature_k):
                direct.update(
                    properties_module.CP.PT_INPUTS,
                    pressure_pa,
                    temperature_k,
                )
                reference = (
                    direct.T(),
                    direct.p(),
                    direct.hmass(),
                    direct.smass(),
                    direct.rhomass(),
                    direct.umass(),
                    direct.cpmass(),
                )
                actual = backend.state_pt(pressure_pa, temperature_k)

                self.assertAlmostEqual(actual.temperature_k, reference[0], delta=1.0e-9)
                self.assertAlmostEqual(actual.pressure_pa, reference[1], delta=2.0e-2)
                self.assertAlmostEqual(actual.enthalpy_j_kg, reference[2], delta=1.0e-2)
                self.assertAlmostEqual(actual.entropy_j_kg_k, reference[3], delta=1.0e-4)
                self.assertAlmostEqual(actual.density_kg_m3, reference[4], delta=1.0e-5)
                self.assertAlmostEqual(
                    actual.internal_energy_j_kg,
                    reference[5],
                    delta=1.0e-2,
                )
                self.assertAlmostEqual(actual.cp_j_kg_k, reference[6], delta=1.0e-2)

    def test_r454c_pt_inside_phase_envelope_uses_general_heos_flash(self) -> None:
        backend = CoolPropRefrigerantBackend("R454C")
        pressure_pa = 700_000.0
        bubble = backend.state_pq(pressure_pa, 0.0)
        dew = backend.state_pq(pressure_pa, 1.0)
        two_phase_temperature_k = 0.5 * (
            bubble.temperature_k + dew.temperature_k
        )

        with patch.object(backend, "_update", wraps=backend._update) as general_flash:
            state = backend.state_pt(pressure_pa, two_phase_temperature_k)

        self.assertEqual(general_flash.call_count, 1)
        self.assertAlmostEqual(state.temperature_k, two_phase_temperature_k, delta=1.0e-6)
        self.assertGreater(state.density_kg_m3, 0.0)

    def test_r454c_fast_flash_state_is_owned_per_backend_instance(self) -> None:
        first = CoolPropRefrigerantBackend("R454C")
        second = CoolPropRefrigerantBackend("R454C")

        self.assertIsNot(first._state, second._state)
        self.assertIsNot(first._direct_flash_state, second._direct_flash_state)
        self.assertIsNot(first._state_lock, second._state_lock)

    def test_r454c_dynamic_approximation_is_explicit_and_bounded(self) -> None:
        backend = CoolPropRefrigerantBackend("R454C-PR-APPROX")
        bubble = backend.state_pq(1_500_000.0, 0.0)
        dew = backend.state_pq(1_500_000.0, 1.0)

        self.assertEqual(backend.backend_name, "PR")
        self.assertIn("trend approximation", backend.model_description)
        self.assertEqual(
            backend.component_mole_fractions,
            (0.375149546574766, 0.6248504534252339),
        )
        self.assertGreater(dew.temperature_k, bubble.temperature_k)
        self.assertAlmostEqual(backend.maximum_saturation_pressure_pa, 3_800_000.0)

    def test_r744_uses_carbon_dioxide_eos_and_exposes_critical_boundary(self) -> None:
        backend = CoolPropRefrigerantBackend("R744")

        self.assertEqual(backend.backend_fluid_name, "CarbonDioxide")
        self.assertAlmostEqual(backend.critical_temperature_k, 304.1282, places=3)
        self.assertAlmostEqual(backend.critical_pressure_pa, 7_377_298.37, delta=10.0)
        supercritical = backend.state_pt(9_000_000.0, 313.15)
        self.assertTrue(math.isfinite(supercritical.enthalpy_j_kg))
        with self.assertRaisesRegex(PropertyRangeError, "saturation-pressure ceiling"):
            backend.state_pq(7_500_000.0, 0.0)

    def test_r77_is_rejected_without_silent_r744_mapping(self) -> None:
        with self.assertRaisesRegex(PropertyError, "R77.*R744"):
            CoolPropRefrigerantBackend("R77")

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

    def test_coolant_abstract_state_matches_high_level_api(self) -> None:
        backend = CoolantPropertyBackend("INCOMP::MEG[0.40]")
        state = backend.state_tp(294.321, 200_000.0)
        args = ("T", 294.321, "P", 200_000.0, "INCOMP::MEG[0.40]")

        self.assertAlmostEqual(state.density_kg_m3, properties_module.CP.PropsSI("Dmass", *args))
        self.assertAlmostEqual(state.cp_j_kg_k, properties_module.CP.PropsSI("Cpmass", *args))
        self.assertAlmostEqual(state.viscosity_pa_s, properties_module.CP.PropsSI("V", *args))
        self.assertAlmostEqual(
            state.conductivity_w_m_k,
            properties_module.CP.PropsSI("L", *args),
        )
        self.assertAlmostEqual(state.enthalpy_j_kg, properties_module.CP.PropsSI("Hmass", *args))

    def test_coolant_state_cache_uses_exact_float_keys(self) -> None:
        backend = CoolantPropertyBackend("INCOMP::MEG[0.40]")
        self.assertIsNotNone(backend._state)

        first = backend.state_tp(294.321, 200_000.0)
        cache_after_first = backend._state_tp_cached.cache_info()
        second = backend.state_tp(294.321, 200_000.0)
        cache_after_repeat = backend._state_tp_cached.cache_info()
        changed = backend.state_tp(math.nextafter(294.321, math.inf), 200_000.0)
        cache_after_changed = backend._state_tp_cached.cache_info()

        self.assertEqual(first, second)
        self.assertIsInstance(changed, type(first))
        self.assertEqual(cache_after_first.misses, 1)
        self.assertEqual(cache_after_repeat.hits, cache_after_first.hits + 1)
        self.assertEqual(cache_after_repeat.misses, cache_after_first.misses)
        self.assertEqual(cache_after_changed.misses, cache_after_repeat.misses + 1)


if __name__ == "__main__":
    unittest.main()
