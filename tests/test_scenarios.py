import unittest
from unittest.mock import patch

import pandas as pd

from liquid_cooling_sim.config import ScenarioId, default_config
from liquid_cooling_sim.engine import SimulationResult, SolverDiagnostics
from liquid_cooling_sim.scenarios import ScenarioRunner, build_scenario_specs, calculate_kpis


class ScenarioTests(unittest.TestCase):
    def test_runner_marks_completed_model_limited_case_as_qualitative(self) -> None:
        frame = pd.DataFrame(
            {
                "time_s": [0.0, 1.0],
                "tank_temperature_k": [303.15, 302.15],
                "freeze_margin_k": [20.0, 20.0],
                "high_pressure_pa": [1_000_000.0, 1_100_000.0],
                "pid_output": [0.0, 0.1],
                "eev_opening": [0.1, 0.2],
                "hot_gas_opening": [0.0, 0.0],
            }
        )
        result = SimulationResult(
            frame,
            {"completed": True, "model_state_limit_active": True},
            [],
            SolverDiagnostics(
                success=True,
                message="completed with model-state limits",
                method="BDF",
                fallback_used=False,
                function_evaluations=1,
                runtime_s=0.1,
                mass_drift_fraction=0.0,
                energy_residual_fraction=0.0,
                configured_charge_error_fraction=0.0,
            ),
        )

        class FixedEngine:
            def run(self, config, scenario):
                return result

        config = default_config()
        config.solver.duration_s = 1.0
        batch = ScenarioRunner(engine=FixedEngine()).run(
            config,
            ScenarioId.STARTUP_COOLDOWN,
        )
        row = batch.comparison.iloc[0]

        self.assertTrue(row["completed"])
        self.assertTrue(row["model_state_limit_active"])
        self.assertEqual(row["status"], "completed_model_limited_qualitative")

    def test_runner_kpis_use_setpoint_from_effective_config_helper(self) -> None:
        frame = pd.DataFrame(
            {
                "time_s": [0.0, 1.0],
                "tank_temperature_k": [280.0, 281.0],
                "freeze_margin_k": [20.0, 20.0],
                "high_pressure_pa": [1_000_000.0, 1_000_000.0],
                "pid_output": [0.0, 0.0],
                "eev_opening": [0.0, 0.0],
                "hot_gas_opening": [0.0, 0.0],
            }
        )
        diagnostics = SolverDiagnostics(
            success=True,
            message="completed",
            method="BDF",
            fallback_used=False,
            function_evaluations=1,
            runtime_s=0.1,
            mass_drift_fraction=0.0,
            energy_residual_fraction=0.0,
            configured_charge_error_fraction=0.0,
        )
        result = SimulationResult(frame, {}, [], diagnostics)

        class FixedEngine:
            def run(self, config, scenario):
                return result

        def effective_with_distinct_setpoint(config, scenario):
            effective = config.model_copy(deep=True)
            effective.tank.setpoint_k = 280.0
            return effective

        config = default_config()
        config.solver.duration_s = 2.0
        with patch(
            "liquid_cooling_sim.scenarios.build_effective_config",
            create=True,
            side_effect=effective_with_distinct_setpoint,
        ) as helper:
            batch = ScenarioRunner(engine=FixedEngine()).run(
                config,
                ScenarioId.LOAD_STEP,
            )

        self.assertEqual(helper.call_count, 1)
        self.assertEqual(batch.comparison["peak_absolute_error_k"].iloc[0], 1.0)

    def test_runner_preserves_each_label_to_exact_scenario_spec_mapping(self) -> None:
        config = default_config()
        config.solver.duration_s = 1.0
        config.solver.output_period_s = 1.0

        batch = ScenarioRunner().run(config, ScenarioId.LOW_FLOW_FREEZE)

        self.assertTrue(hasattr(batch, "specs"), "batch does not retain scenario specs")
        self.assertEqual(set(batch.specs), set(batch.runs))
        for label, spec in batch.specs.items():
            self.assertEqual(spec.label, label)
            self.assertEqual(spec.id, ScenarioId.LOW_FLOW_FREEZE)
            self.assertEqual(spec.setpoint_k, 251.15)
        self.assertEqual(
            [spec.protection_enabled for spec in batch.specs.values()],
            [True, False],
        )

    def test_tank_sweep_uses_required_volume_multipliers(self) -> None:
        specs = build_scenario_specs(default_config(), ScenarioId.TANK_SWEEP)

        self.assertEqual([item.tank_volume_multiplier for item in specs], [0.5, 1.0, 2.0, 4.0])

    def test_pid_compare_has_named_conservative_base_and_aggressive_cases(self) -> None:
        specs = build_scenario_specs(default_config(), ScenarioId.PID_COMPARE)

        self.assertEqual([item.label for item in specs], ["保守", "基准", "激进"])
        self.assertLess(specs[0].kp_multiplier, 1.0)
        self.assertGreater(specs[-1].ki_multiplier, 1.0)

    def test_every_pid_compare_spec_stores_the_midpoint_event_time(self) -> None:
        config = default_config()
        config.solver.duration_s = 18.0

        specs = build_scenario_specs(config, ScenarioId.PID_COMPARE)

        self.assertEqual([item.event_time_s for item in specs], [9.0, 9.0, 9.0])

    def test_low_flow_scenario_compares_protected_and_analysis_only_cases(self) -> None:
        specs = build_scenario_specs(default_config(), ScenarioId.LOW_FLOW_FREEZE)

        self.assertEqual([item.protection_enabled for item in specs], [True, False])
        self.assertIn("仅仿真分析", specs[1].label)

    def test_kpis_report_first_band_and_dwell_stability(self) -> None:
        frame = pd.DataFrame(
            {
                "time_s": [0.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0],
                "tank_temperature_k": [295.0, 293.5, 293.25, 293.10, 293.12, 293.14, 293.13],
                "freeze_margin_k": [20.0] * 7,
                "high_pressure_pa": [1_000_000.0] * 7,
                "pid_output": [1.0, 0.8, 0.4, 0.1, 0.0, 0.0, 0.0],
                "eev_opening": [0.1, 0.2, 0.3, 0.4, 0.4, 0.4, 0.4],
                "hot_gas_opening": [0.0] * 7,
            }
        )

        kpis = calculate_kpis(frame, setpoint_k=293.15, band_k=0.2, dwell_s=300.0)

        self.assertEqual(kpis["first_band_time_s"], 200.0)
        self.assertEqual(kpis["stable_time_s"], 200.0)
        self.assertGreater(kpis["iae_k_s"], 0.0)

    def test_event_kpis_ignore_large_pre_event_error_for_peak_and_iae(self) -> None:
        frame = pd.DataFrame(
            {
                "time_s": [0.0, 5.0, 10.0, 15.0, 20.0],
                "tank_temperature_k": [393.15, 393.15, 295.15, 294.15, 293.15],
                "freeze_margin_k": [20.0] * 5,
                "high_pressure_pa": [1_000_000.0] * 5,
                "eev_opening": [0.2] * 5,
                "hot_gas_opening": [0.0] * 5,
            }
        )

        kpis = calculate_kpis(frame, setpoint_k=293.15, event_time_s=10.0)

        self.assertEqual(kpis["peak_absolute_error_k"], 2.0)
        self.assertEqual(kpis["iae_k_s"], 10.0)

    def test_event_kpis_interpolate_boundary_between_samples(self) -> None:
        frame = pd.DataFrame(
            {
                "time_s": [0.0, 10.0],
                "tank_temperature_k": [303.15, 293.15],
                "freeze_margin_k": [20.0, 20.0],
                "high_pressure_pa": [1_000_000.0, 1_000_000.0],
                "eev_opening": [0.2, 0.2],
                "hot_gas_opening": [0.0, 0.0],
            }
        )

        kpis = calculate_kpis(frame, setpoint_k=293.15, event_time_s=5.0)

        self.assertAlmostEqual(kpis["peak_absolute_error_k"], 5.0)
        self.assertAlmostEqual(kpis["iae_k_s"], 12.5)

    def test_event_kpis_after_last_sample_return_nan(self) -> None:
        frame = pd.DataFrame(
            {
                "time_s": [0.0, 10.0],
                "tank_temperature_k": [303.15, 293.15],
                "freeze_margin_k": [20.0, 20.0],
                "high_pressure_pa": [1_000_000.0, 1_000_000.0],
                "eev_opening": [0.2, 0.2],
                "hot_gas_opening": [0.0, 0.0],
            }
        )

        kpis = calculate_kpis(frame, setpoint_k=293.15, event_time_s=11.0)

        self.assertTrue(pd.isna(kpis["peak_absolute_error_k"]))
        self.assertTrue(pd.isna(kpis["iae_k_s"]))

    def test_low_flow_protection_trips_before_unprotected_case_crosses_freeze_point(self) -> None:
        config = default_config()
        config.solver.duration_s = 22.0
        config.solver.output_period_s = 1.0

        batch = ScenarioRunner().run(config, ScenarioId.LOW_FLOW_FREEZE)
        protected, unprotected = list(batch.runs.values())
        protected_spec = next(iter(batch.specs.values()))

        trip_events = [event for event in protected.events if event.code == "safety_trip"]
        self.assertTrue(trip_events)
        excitation_events = [
            event for event in protected.events if event.code == "flow_resistance_step"
        ]
        self.assertEqual(len(excitation_events), 1)
        self.assertEqual(excitation_events[0].time_s, protected_spec.event_time_s)
        self.assertEqual(excitation_events[0].severity, "info")
        self.assertLess(excitation_events[0].time_s, trip_events[0].time_s)
        self.assertIn(
            "low_flow_trip",
            [event.code for event in protected.events if event.time_s <= trip_events[0].time_s],
        )
        event_time_s = float(protected_spec.event_time_s)
        protected_post = protected.time_series.loc[
            protected.time_series["time_s"] >= event_time_s,
            "freeze_margin_k",
        ]
        unprotected_post = unprotected.time_series.loc[
            unprotected.time_series["time_s"] >= event_time_s,
            "freeze_margin_k",
        ]
        self.assertLess(
            float(unprotected_post.min()),
            float(protected_post.min()) - 0.2,
        )


if __name__ == "__main__":
    unittest.main()
