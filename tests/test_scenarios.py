import unittest
from unittest.mock import patch

import pandas as pd

from liquid_cooling_sim.config import (
    RefrigerationCycleMode,
    ScenarioId,
    default_config,
)
from liquid_cooling_sim.engine import EventRecord, SimulationResult, SolverDiagnostics
from liquid_cooling_sim.scenarios import (
    ScenarioRunner,
    _terminal_load_step_steady_state,
    assess_load_step_trial,
    build_scenario_specs,
    calculate_kpis,
)


class ScenarioTests(unittest.TestCase):
    @staticmethod
    def _balanced_terminal_cycle_frame() -> pd.DataFrame:
        times = list(range(0, 201, 10))
        count = len(times)
        return pd.DataFrame(
            {
                "time_s": times,
                "tank_temperature_k": [293.15] * count,
                "load_temperature_k": [294.15] * count,
                "load_power_w": [4000.0] * count,
                "heater_output_w": [0.0] * count,
                "ambient_tank_heat_w": [0.0] * count,
                "evaporator_heat_w": [4000.0] * count,
                "load_storage_power_w": [0.0] * count,
                "tank_storage_power_w": [0.0] * count,
                "evaporator_wall_storage_power_w": [0.0] * count,
                "refrigerant_storage_power_w": [0.0] * count,
                "condenser_wall_storage_power_w": [0.0] * count,
                "cold_side_storage_power_w": [0.0] * count,
                "pid_output": [0.50] * count,
                "compressor_speed_fraction": [0.50] * count,
                "eev_opening": [0.50] * count,
                "low_pressure_pa": [500_000.0] * count,
                "high_pressure_pa": [2_000_000.0] * count,
                "condenser_outlet_temperature_k": [308.15] * count,
                "superheat_k": [5.0] * count,
                "compressor_refrigerant_mass_flow_kg_s": [0.02] * count,
                "eev_refrigerant_mass_flow_kg_s": [0.02] * count,
                "eev_outlet_vapor_quality": [0.20] * count,
                "condenser_air_heat_w": [5000.0] * count,
                "refrigerant_inventory_mass_rate_kg_s": [0.0] * count,
            }
        )

    def test_terminal_new_steady_requires_a_flowing_two_phase_rejecting_cycle(
        self,
    ) -> None:
        config = default_config()
        frame = self._balanced_terminal_cycle_frame()

        baseline = _terminal_load_step_steady_state(frame, config, 90.0)
        self.assertTrue(baseline["passed"])

        contradictions = (
            ("eev_outlet_vapor_quality", 1.0),
            ("eev_refrigerant_mass_flow_kg_s", 0.0),
            ("compressor_refrigerant_mass_flow_kg_s", 0.0),
            ("condenser_air_heat_w", -100.0),
        )
        for column, value in contradictions:
            with self.subTest(column=column):
                contradicted = frame.copy()
                contradicted.loc[contradicted["time_s"] >= 140.0, column] = value
                assessment = _terminal_load_step_steady_state(
                    contradicted,
                    config,
                    90.0,
                )
                self.assertFalse(assessment["passed"])
                self.assertEqual(
                    assessment["status"],
                    "cycle_state_not_physical",
                )

    @staticmethod
    def _qualified_load_step_result(
        *,
        event_running: bool = True,
        pre_projection_energy_error: float = 1.0e-6,
        excursion: bool = True,
    ) -> SimulationResult:
        setpoint = 293.15
        times = list(range(0, 201, 10))
        temperature = [setpoint] * len(times)
        if excursion:
            post_errors = {
                100: 0.15,
                110: 0.25,
                120: 0.40,
                130: 0.15,
                140: 0.10,
                150: 0.08,
                160: 0.06,
                170: 0.05,
                180: 0.04,
                190: 0.03,
                200: 0.02,
            }
        else:
            post_errors = {time_s: 0.10 for time_s in range(100, 201, 10)}
        for index, time_s in enumerate(times):
            temperature[index] += post_errors.get(time_s, 0.0)

        post = [time_s > 90 for time_s in times]
        running = [True] * len(times)
        running[times.index(90)] = event_running
        frame = pd.DataFrame(
            {
                "time_s": times,
                "tank_temperature_k": temperature,
                "freeze_margin_k": [20.0] * len(times),
                "high_pressure_pa": [1_100_000.0] * len(times),
                "compressor_running": running,
                "compressor_request": [True] * len(times),
                "compressor_request_blocked": [False] * len(times),
                "compressor_refrigerant_mass_flow_kg_s": [
                    0.009 if is_post else 0.008 for is_post in post
                ],
                "pid_output": [0.30 if is_post else 0.20 for is_post in post],
                "evaporator_heat_w": [2200.0 if is_post else 2000.0 for is_post in post],
                "eev_opening": [0.3] * len(times),
                "hot_gas_opening": [0.0] * len(times),
            }
        )
        return SimulationResult(
            frame,
            {"completed": True, "initialization_steady": True},
            [],
            SolverDiagnostics(
                success=True,
                message="completed",
                method="BDF",
                fallback_used=False,
                function_evaluations=1,
                runtime_s=0.1,
                mass_drift_fraction=1.0e-8,
                energy_residual_fraction=1.0e-6,
                configured_charge_error_fraction=1.0e-8,
                maximum_pre_projection_mass_error_fraction=1.0e-8,
                maximum_pre_projection_energy_error_fraction=(
                    pre_projection_energy_error
                ),
                maximum_projection_correction_norm=1.0e-8,
            ),
        )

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

    def test_runner_prioritizes_completed_numerical_quality_failure(self) -> None:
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
                message="completed with a conservative mode switch",
                method="BDF",
                fallback_used=False,
                function_evaluations=1,
                runtime_s=0.1,
                mass_drift_fraction=0.0,
                energy_residual_fraction=0.0,
                configured_charge_error_fraction=0.0,
                maximum_pre_projection_mass_error_fraction=0.025,
                maximum_pre_projection_energy_error_fraction=0.015,
                maximum_projection_correction_norm=0.20,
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
        self.assertFalse(row["numerical_quality_passed"])
        self.assertEqual(
            row["status"],
            "completed_numerical_quality_failed",
        )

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
        result = SimulationResult(frame, {"completed": True}, [], diagnostics)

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
            self.assertEqual(spec.refrigerant_charge_override_kg, 0.8)
            self.assertEqual(
                spec.independent_low_temperature_preset_id,
                "low_flow_r134a_low_temperature_v1",
            )
        self.assertEqual(
            [spec.protection_enabled for spec in batch.specs.values()],
            [True, False],
        )

    def test_advanced_cycle_low_flow_keeps_requested_architecture_configuration(self) -> None:
        config = default_config()
        config.cycle.mode = RefrigerationCycleMode.CASCADE

        specs = build_scenario_specs(config, ScenarioId.LOW_FLOW_FREEZE)

        self.assertEqual(len(specs), 2)
        self.assertTrue(
            all(spec.independent_low_temperature_preset_id is None for spec in specs)
        )
        self.assertTrue(
            all(spec.refrigerant_charge_override_kg is None for spec in specs)
        )
        self.assertTrue(all(spec.setpoint_k == config.tank.setpoint_k for spec in specs))
        self.assertTrue(all("当前配置" in spec.label for spec in specs))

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

    def test_load_step_preserves_90_second_event_when_observation_is_extended(self) -> None:
        config = default_config()
        config.solver.duration_s = 360.0

        extended = build_scenario_specs(config, ScenarioId.LOAD_STEP)[0]
        config.solver.duration_s = 100.0
        short = build_scenario_specs(config, ScenarioId.LOAD_STEP)[0]

        self.assertEqual(extended.event_time_s, 90.0)
        self.assertEqual(short.event_time_s, 50.0)

    def test_valid_load_step_requires_response_and_peak_then_sixty_second_dwell(self) -> None:
        config = default_config()
        result = self._qualified_load_step_result()

        assessment = assess_load_step_trial(result, config, 90.0)

        self.assertTrue(assessment.trial_valid)
        self.assertTrue(assessment.baseline_passed)
        self.assertTrue(assessment.event_compressor_online_passed)
        self.assertTrue(assessment.response_passed)
        self.assertTrue(assessment.excursion_detected)
        self.assertTrue(assessment.peak_detected)
        self.assertEqual(
            assessment.recovery_status,
            "recovered_with_continuous_dwell",
        )
        self.assertEqual(assessment.recovery_time_s, 40.0)

    def test_load_step_inside_band_has_no_fabricated_zero_recovery_time(self) -> None:
        config = default_config()
        result = self._qualified_load_step_result(excursion=False)

        assessment = assess_load_step_trial(result, config, 90.0)

        self.assertTrue(assessment.trial_valid)
        self.assertEqual(assessment.recovery_status, "no_identifiable_excursion")
        self.assertTrue(pd.isna(assessment.recovery_time_s))

    def test_load_step_identifies_peak_that_is_contained_inside_control_band(self) -> None:
        config = default_config()
        result = self._qualified_load_step_result(excursion=False)
        for time_s, error_k in {
            100: 0.01,
            110: 0.03,
            120: 0.02,
            130: 0.015,
            140: 0.01,
            150: 0.008,
            160: 0.007,
            170: 0.006,
            180: 0.005,
            190: 0.005,
            200: 0.005,
        }.items():
            result.time_series.loc[
                result.time_series["time_s"] == time_s,
                "tank_temperature_k",
            ] = config.tank.setpoint_k + error_k
        assessment = assess_load_step_trial(result, config, 90.0)

        self.assertTrue(assessment.trial_valid)
        self.assertFalse(assessment.excursion_detected)
        self.assertTrue(assessment.peak_detected)
        self.assertEqual(
            assessment.recovery_status,
            "contained_within_control_band_after_peak",
        )
        self.assertTrue(pd.isna(assessment.recovery_time_s))

    def test_load_step_missing_temperature_cannot_prove_continuous_recovery(self) -> None:
        config = default_config()
        result = self._qualified_load_step_result()
        result.time_series.loc[
            result.time_series["time_s"].between(130, 170),
            "tank_temperature_k",
        ] = float("nan")

        assessment = assess_load_step_trial(result, config, 90.0)

        self.assertTrue(assessment.trial_valid)
        self.assertTrue(assessment.excursion_detected)
        self.assertTrue(assessment.peak_detected)
        self.assertEqual(
            assessment.recovery_status,
            "post_event_data_incomplete",
        )
        self.assertTrue(pd.isna(assessment.recovery_time_s))

    def test_load_step_does_not_call_wrong_direction_valley_a_peak(self) -> None:
        config = default_config()
        result = self._qualified_load_step_result(excursion=False)
        for time_s, error_k in {
            100: -0.01,
            110: -0.04,
            120: -0.02,
            130: -0.01,
        }.items():
            result.time_series.loc[
                result.time_series["time_s"] == time_s,
                "tank_temperature_k",
            ] = config.tank.setpoint_k + error_k

        assessment = assess_load_step_trial(result, config, 90.0)

        self.assertTrue(assessment.trial_valid)
        self.assertFalse(assessment.peak_detected)
        self.assertEqual(assessment.recovery_status, "no_identifiable_excursion")

    def test_load_step_baseline_interpolates_missing_window_boundary(self) -> None:
        config = default_config()
        result = self._qualified_load_step_result()
        result.time_series.drop(
            result.time_series.index[result.time_series["time_s"] == 60],
            inplace=True,
        )
        result.time_series.reset_index(drop=True, inplace=True)

        assessment = assess_load_step_trial(result, config, 90.0)

        self.assertTrue(assessment.trial_valid)
        self.assertTrue(assessment.baseline_passed)
        self.assertEqual(assessment.baseline_duration_s, 30.0)

    def test_load_step_protection_trip_invalidates_performance_kpis(self) -> None:
        config = default_config()
        result = self._qualified_load_step_result()
        result.events.append(
            EventRecord(
                120.0,
                "low_flow_trip",
                "warning",
                "test-only low-flow trip",
            )
        )

        assessment = assess_load_step_trial(result, config, 90.0)

        self.assertFalse(assessment.trial_valid)
        self.assertFalse(assessment.protection_clear)
        self.assertFalse(assessment.iae_eligible)
        self.assertFalse(assessment.eev_conclusion_eligible)
        self.assertIn("保护跳机", "；".join(assessment.invalid_reasons))

    def test_invalid_load_step_suppresses_integrated_and_eev_kpis(self) -> None:
        result = self._qualified_load_step_result(
            event_running=False,
            pre_projection_energy_error=0.01,
        )

        class FixedEngine:
            def run(self, config, scenario):
                return result

        config = default_config()
        config.solver.duration_s = 200.0
        batch = ScenarioRunner(engine=FixedEngine()).run(config, ScenarioId.LOAD_STEP)
        row = batch.comparison.iloc[0]

        self.assertFalse(row["load_step_trial_valid"])
        self.assertEqual(row["status"], "invalid_load_step_trial")
        self.assertTrue(pd.isna(row["iae_k_s"]))
        self.assertTrue(pd.isna(row["recovery_time_s"]))
        self.assertTrue(pd.isna(row["valve_travel"]))
        self.assertFalse(row["load_step_eev_conclusion_eligible"])
        self.assertIn("阶跃时压缩机", row["load_step_invalid_reasons"])
        self.assertIn("投影前守恒误差", row["load_step_invalid_reasons"])

    def test_response_below_threshold_suppresses_only_eev_travel(self) -> None:
        result = self._qualified_load_step_result()
        post = result.time_series["time_s"] > 90.0
        result.time_series.loc[post, "pid_output"] = 0.20
        result.time_series.loc[post, "evaporator_heat_w"] = 2000.0
        result.time_series.loc[
            post, "compressor_refrigerant_mass_flow_kg_s"
        ] = 0.008
        result.time_series.loc[post, "eev_opening"] = 0.6

        class FixedEngine:
            def run(self, config, scenario):
                return result

        config = default_config()
        config.solver.duration_s = 200.0
        batch = ScenarioRunner(engine=FixedEngine()).run(config, ScenarioId.LOAD_STEP)
        row = batch.comparison.iloc[0]

        self.assertTrue(row["load_step_trial_valid"])
        self.assertFalse(row["load_step_response_passed"])
        self.assertFalse(row["load_step_eev_conclusion_eligible"])
        self.assertTrue(pd.isna(row["valve_travel"]))
        self.assertTrue(pd.notna(row["iae_k_s"]))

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

    def test_event_kpis_do_not_fabricate_recovery_when_always_inside_band(self) -> None:
        frame = pd.DataFrame(
            {
                "time_s": [0.0, 10.0, 20.0],
                "tank_temperature_k": [293.15, 293.25, 293.20],
                "freeze_margin_k": [20.0] * 3,
                "high_pressure_pa": [1_000_000.0] * 3,
                "eev_opening": [0.2] * 3,
                "hot_gas_opening": [0.0] * 3,
            }
        )

        kpis = calculate_kpis(frame, setpoint_k=293.15, event_time_s=0.0)

        self.assertTrue(pd.isna(kpis["recovery_time_s"]))

    def test_low_flow_protection_trips_before_unprotected_case_erodes_freeze_margin(self) -> None:
        config = default_config()
        config.solver.duration_s = 22.0
        config.solver.output_period_s = 1.0

        batch = ScenarioRunner().run(config, ScenarioId.LOW_FLOW_FREEZE)
        protected, unprotected = list(batch.runs.values())
        protected_spec = next(iter(batch.specs.values()))

        self.assertFalse(protected.diagnostics.success)
        self.assertTrue(unprotected.diagnostics.success)
        self.assertFalse(protected.summary["completed"])
        self.assertTrue(unprotected.summary["completed"])
        self.assertTrue(protected.summary["steady_state_initialization_used"])
        self.assertTrue(unprotected.summary["steady_state_initialization_used"])

        trip_events = [event for event in protected.events if event.code == "safety_trip"]
        self.assertTrue(trip_events)
        quality_gate_events = [
            event
            for event in protected.events
            if event.code == "numerical_quality_gate_stop"
        ]
        self.assertEqual(len(quality_gate_events), 1)
        self.assertLess(trip_events[0].time_s, quality_gate_events[0].time_s)
        self.assertAlmostEqual(
            float(protected.time_series["time_s"].iloc[-1]),
            quality_gate_events[0].time_s,
        )
        self.assertNotIn("solver_failure", {event.code for event in protected.events})
        self.assertTrue(
            protected.diagnostics.maximum_pre_projection_mass_error_fraction > 2.0e-4
            or protected.diagnostics.maximum_pre_projection_energy_error_fraction > 2.0e-3
            or protected.diagnostics.maximum_projection_correction_norm > 1.0e-2
        )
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
        protected_comparison = batch.comparison.loc[
            batch.comparison["case"] == protected_spec.label
        ].iloc[0]
        self.assertEqual(
            protected_comparison["status"],
            "incomplete_partial_diagnostic",
        )
        self.assertFalse(bool(protected_comparison["numerical_quality_passed"]))
        for key in (
            "peak_absolute_error_k",
            "iae_k_s",
            "minimum_freeze_margin_k",
            "maximum_high_pressure_pa",
            "recovery_time_s",
        ):
            self.assertTrue(pd.isna(protected_comparison[key]), key)


if __name__ == "__main__":
    unittest.main()
