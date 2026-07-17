import unittest

import numpy as np

from liquid_cooling_sim import (
    PresetId,
    ScenarioId,
    ScenarioSpec,
    SimulationEngine,
    load_preset,
)


def standard_r410a_config():
    """Return the unmodified checked-in standard-tolerance preset."""

    return load_preset(PresetId.R410A_MEG40_SYNTHETIC_V1)


class R410AWholeSystemPresetAcceptanceTests(unittest.TestCase):
    def assert_no_unintended_refrigerant_limit_or_trip(self, result) -> None:
        codes = {event.code for event in result.events}
        self.assertFalse(
            {
                "evaporator_superheat_model_limit",
                "condenser_subcool_model_limit",
                "low_pressure_trip",
                "high_pressure_trip",
                "safety_trip",
            }
            & codes
        )
        self.assertFalse(bool(result.summary["model_state_limit_active"]))
        self.assertNotIn("below Tmin", result.diagnostics.message)

    def assert_cycle_point_contract(self, result) -> None:
        frame = result.time_series
        point_columns = [
            f"{prefix}_{suffix}"
            for prefix in (
                "compressor_suction",
                "compressor_discharge",
                "condenser_inlet",
                "condenser_outlet",
                "evaporator_inlet",
                "evaporator_outlet",
                "eev_inlet",
                "eev_outlet",
            )
            for suffix in (
                "temperature_k",
                "pressure_pa",
                "enthalpy_j_kg",
                "density_kg_m3",
            )
        ]
        self.assertTrue(set(point_columns).issubset(frame.columns))
        self.assertTrue(np.isfinite(frame[point_columns].to_numpy(dtype=float)).all())
        for left, right in (
            ("compressor_suction", "evaporator_outlet"),
            ("compressor_discharge", "condenser_inlet"),
            ("condenser_outlet", "eev_inlet"),
            ("eev_outlet", "evaporator_inlet"),
        ):
            for suffix in (
                "temperature_k",
                "pressure_pa",
                "enthalpy_j_kg",
                "density_kg_m3",
            ):
                np.testing.assert_allclose(
                    frame[f"{left}_{suffix}"],
                    frame[f"{right}_{suffix}"],
                    rtol=0.0,
                    atol=0.0,
                )
        np.testing.assert_allclose(
            frame["eev_inlet_enthalpy_j_kg"],
            frame["eev_outlet_enthalpy_j_kg"],
            rtol=0.0,
            atol=1.0e-8,
        )

    def test_startup_reaches_180_seconds_without_limit_or_pressure_trip(self) -> None:
        config = standard_r410a_config()
        result = SimulationEngine().run(
            config,
            ScenarioSpec(id=ScenarioId.STARTUP_COOLDOWN, duration_s=180.0),
        )
        frame = result.time_series

        self.assertTrue(result.diagnostics.success, result.diagnostics.message)
        self.assertTrue(bool(result.summary["completed"]))
        self.assertAlmostEqual(float(frame.iloc[-1]["time_s"]), 180.0)
        self.assert_no_unintended_refrigerant_limit_or_trip(result)
        self.assert_cycle_point_contract(result)
        self.assertLess(
            float(frame.iloc[-1]["tank_temperature_k"]),
            float(frame.iloc[0]["tank_temperature_k"]),
        )
        self.assertGreater(
            float(frame["low_pressure_pa"].min()),
            config.refrigerant.low_pressure_trip_pa,
        )
        self.assertLess(
            float(frame["high_pressure_pa"].max()),
            config.refrigerant.high_pressure_trip_pa,
        )
        self.assertLess(abs(result.diagnostics.mass_drift_fraction), 1.0e-4)
        self.assertLess(abs(result.diagnostics.energy_residual_fraction), 2.0e-3)

    def test_running_initial_anchor_prevents_false_load_step_trip(self) -> None:
        config = standard_r410a_config()
        result = SimulationEngine().run(
            config,
            ScenarioSpec(
                id=ScenarioId.LOAD_STEP,
                duration_s=180.0,
                event_time_s=90.0,
            ),
        )

        self.assertTrue(result.diagnostics.success, result.diagnostics.message)
        self.assertTrue(bool(result.summary["completed"]))
        self.assert_no_unintended_refrigerant_limit_or_trip(result)
        self.assert_cycle_point_contract(result)
        self.assertEqual(float(result.time_series.iloc[-1]["time_s"]), 180.0)
        self.assertLess(abs(result.diagnostics.mass_drift_fraction), 1.0e-4)
        self.assertLess(abs(result.diagnostics.energy_residual_fraction), 2.0e-3)


if __name__ == "__main__":
    unittest.main()
