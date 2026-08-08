import unittest

import numpy as np

from liquid_cooling_sim import (
    PresetId,
    ScenarioId,
    ScenarioSpec,
    SimulationEngine,
    load_preset,
)
from liquid_cooling_sim.scenarios import assess_load_step_trial


def standard_r410a_config():
    """Return the unmodified checked-in standard-tolerance preset."""

    return load_preset(PresetId.R410A_MEG40_SYNTHETIC_V1)


class R410AWholeSystemPresetAcceptanceTests(unittest.TestCase):
    def test_preset_locks_physical_branch_and_independent_eev_controls(self) -> None:
        config = standard_r410a_config()

        self.assertAlmostEqual(config.refrigerant.charge_kg, 1.4)
        self.assertAlmostEqual(
            config.refrigerant.running_initial_high_pressure_pa,
            3_400_000.0,
        )
        self.assertAlmostEqual(config.refrigerant.maximum_condenser_subcool_k, 20.0)
        self.assertAlmostEqual(
            config.refrigerant.minimum_condenser_outlet_approach_k,
            0.5,
        )
        self.assertAlmostEqual(config.evaporator.external_flow_ratio, 0.1)
        self.assertAlmostEqual(config.condenser.external_flow_ratio, 0.15)
        self.assertAlmostEqual(config.valves.eev_flow_coefficient, 1.2e-6)
        self.assertAlmostEqual(config.solver.rtol, 1.0e-5)
        self.assertAlmostEqual(config.solver.atol, 1.0e-7)
        self.assertAlmostEqual(config.solver.max_step_s, 2.0)
        self.assertTrue(config.controller.eev_superheat.enabled)
        self.assertAlmostEqual(config.controller.eev_superheat.setpoint_k, 5.0)
        self.assertAlmostEqual(
            config.controller.eev_superheat.low_superheat_close_k,
            2.0,
        )
        self.assertAlmostEqual(
            config.controller.eev_superheat.low_superheat_reopen_k,
            4.0,
        )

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

    def assert_independent_eev_observability(self, result) -> None:
        frame = result.time_series
        required = {
            "eev_superheat_control_enabled",
            "eev_superheat_setpoint_k",
            "eev_superheat_error_k",
            "eev_target_opening",
            "eev_opening",
            "eev_low_superheat_override_active",
            "eev_control_mode",
        }
        self.assertTrue(required.issubset(frame.columns))
        self.assertTrue(frame["eev_superheat_control_enabled"].astype(bool).all())
        np.testing.assert_allclose(
            frame["eev_superheat_setpoint_k"],
            5.0,
            rtol=0.0,
            atol=0.0,
        )
        self.assertTrue(
            np.isfinite(
                frame[
                    [
                        "eev_superheat_error_k",
                        "eev_target_opening",
                        "eev_opening",
                    ]
                ].to_numpy(dtype=float)
            ).all()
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
        self.assert_independent_eev_observability(result)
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
        self.assert_independent_eev_observability(result)
        self.assertEqual(float(result.time_series.iloc[-1]["time_s"]), 180.0)
        self.assertLess(abs(result.diagnostics.mass_drift_fraction), 1.0e-4)
        self.assertLess(abs(result.diagnostics.energy_residual_fraction), 2.0e-3)
        self.assertTrue(bool(result.summary["steady_state_initialization_used"]))
        self.assertTrue(bool(result.summary["analytic_steady_hold_used"]))
        self.assertEqual(float(result.summary["analytic_steady_hold_duration_s"]), 90.0)
        self.assertLessEqual(
            float(result.summary["initialization_derivative_scaled_inf_norm"]),
            2.0e-2,
        )
        baseline = result.time_series.loc[result.time_series["time_s"] < 90.0]
        self.assertGreater(len(baseline), 1)
        self.assertLess(
            float(baseline["tank_temperature_k"].max())
            - float(baseline["tank_temperature_k"].min()),
            1.0e-6,
        )
        self.assertLess(
            float(baseline["load_temperature_k"].max())
            - float(baseline["load_temperature_k"].min()),
            1.0e-6,
        )
        event_row = result.time_series.loc[result.time_series["time_s"] == 90.0].iloc[-1]
        self.assertAlmostEqual(
            float(event_row["load_power_w"]),
            4000.0,
            delta=1.0e-9,
        )
        self.assertTrue(bool(event_row["compressor_running"]))
        self.assertTrue(bool(event_row["compressor_request"]))
        self.assertFalse(bool(event_row["compressor_request_blocked"]))
        self.assertGreater(
            float(event_row["compressor_refrigerant_mass_flow_kg_s"]),
            1.0e-4,
        )
        self.assertLessEqual(
            result.diagnostics.maximum_pre_projection_mass_error_fraction,
            2.0e-4,
        )
        self.assertLessEqual(
            result.diagnostics.maximum_pre_projection_energy_error_fraction,
            2.0e-3,
        )
        self.assertLessEqual(
            result.diagnostics.maximum_projection_correction_norm,
            1.0e-2,
        )
        assessment = assess_load_step_trial(result, config, 90.0)
        self.assertTrue(assessment.trial_valid)
        self.assertTrue(assessment.response_passed)
        self.assertTrue(assessment.peak_detected)
        self.assertEqual(
            assessment.recovery_status,
            "contained_within_control_band_after_peak",
        )
        self.assertFalse(assessment.new_steady_state_passed)
        self.assertEqual(
            assessment.new_steady_state_status,
            "short_term_buffered_containment",
        )
        self.assertFalse(assessment.eev_conclusion_eligible)

        terminal = result.time_series.loc[result.time_series["time_s"] >= 120.0]
        self.assertGreaterEqual(
            float(
                (
                    terminal["condenser_outlet_temperature_k"]
                    - config.ambient_temperature_k
                ).min()
            ),
            config.refrigerant.minimum_condenser_outlet_approach_k - 0.05,
        )
        self.assertGreaterEqual(
            float(np.isfinite(terminal["eev_outlet_vapor_quality"]).mean()),
            0.95,
        )
        self.assertGreaterEqual(
            float(terminal["superheat_k"].min()),
            config.controller.eev_superheat.low_superheat_close_k,
        )
        heat_columns = [
            "load_to_coolant_heat_w",
            "coolant_to_evaporator_heat_w",
            "load_storage_power_w",
            "cold_side_storage_power_w",
            "refrigerant_inventory_mass_rate_kg_s",
        ]
        self.assertTrue(set(heat_columns).issubset(result.time_series.columns))
        self.assertTrue(
            np.isfinite(result.time_series[heat_columns].to_numpy(dtype=float)).all()
        )


if __name__ == "__main__":
    unittest.main()
