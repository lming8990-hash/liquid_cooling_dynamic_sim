import math
import unittest

import numpy as np
import pandas as pd

from liquid_cooling_sim.components import (
    CompressorModel,
    PumpModel,
    ThermoState,
    ValveModel,
    normalize_zone_fractions,
)
from liquid_cooling_sim.config import default_config
from liquid_cooling_sim.engine import EventRecord
from liquid_cooling_sim.moving_boundary import (
    InventoryFlows,
    MovingBoundaryModel,
    MovingBoundaryState,
    MovingBoundaryTargets,
)
from liquid_cooling_sim.reporting import assess_cycle_physical_plausibility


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


class AdversarialCycleInterpretationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = default_config()
        self.config.controller.eev_superheat.enabled = True
        self.config.controller.eev_superheat.low_superheat_close_k = 2.0

    def _frame(self, *, sustained_bad: bool = False) -> pd.DataFrame:
        times = np.arange(0.0, 121.0, 10.0)
        condenser_outlet = np.full(times.size, self.config.ambient_temperature_k + 5.0)
        superheat = np.full(times.size, 5.0)
        condenser_outlet[0] = self.config.ambient_temperature_k - 10.0
        superheat[0] = 0.1
        if sustained_bad:
            condenser_outlet[times >= 60.0] = self.config.ambient_temperature_k - 1.0
            superheat[times >= 60.0] = 1.0
        return pd.DataFrame(
            {
                "time_s": times,
                "compressor_path_active": np.ones(times.size, dtype=bool),
                "condenser_outlet_temperature_k": condenser_outlet,
                "superheat_k": superheat,
                "eev_outlet_vapor_quality": np.full(times.size, 0.2),
                "eev_refrigerant_mass_flow_kg_s": np.full(times.size, 0.01),
                "condenser_air_heat_w": np.full(times.size, 4000.0),
            }
        )

    def test_recovered_startup_excursion_does_not_invalidate_sustained_cycle(self) -> None:
        assessment = assess_cycle_physical_plausibility(
            self._frame(),
            self.config,
        )

        self.assertTrue(assessment.passed)
        self.assertEqual(assessment.level, "attention")
        self.assertTrue(assessment.transient_excursion_recovered)
        self.assertLess(assessment.transient_minimum_condenser_approach_k, 0.0)
        self.assertGreater(assessment.sustained_minimum_condenser_approach_k, 0.0)
        self.assertLess(assessment.transient_minimum_superheat_k, 2.0)
        self.assertGreater(assessment.sustained_minimum_superheat_k, 2.0)
        self.assertIn("模型下边界", assessment.status)
        self.assertIn("不作为精确物理预测", assessment.status)

    def test_condenser_approach_uses_independent_heat_sink_not_tank_ambient(self) -> None:
        self.config.ambient_temperature_k = 303.15
        self.config.condenser_sink_temperature_k = 283.15
        frame = self._frame()
        frame["condenser_outlet_temperature_k"] = 288.15
        frame["superheat_k"] = 5.0

        assessment = assess_cycle_physical_plausibility(frame, self.config)

        self.assertTrue(assessment.passed, assessment.status)
        self.assertAlmostEqual(
            assessment.sustained_minimum_condenser_approach_k,
            5.0,
        )

    def test_recovered_low_superheat_events_survive_sparse_saved_grid(self) -> None:
        frame = self._frame()
        frame["condenser_outlet_temperature_k"] = (
            self.config.ambient_temperature_k + 5.0
        )
        frame["superheat_k"] = 5.0
        events = [
            EventRecord(
                1.0,
                "eev_low_superheat_override",
                "warning",
                "低过热度关阀。",
            ),
            EventRecord(
                6.0,
                "eev_low_superheat_recovered",
                "info",
                "低过热度恢复。",
            ),
        ]

        assessment = assess_cycle_physical_plausibility(
            frame,
            self.config,
            events=events,
        )

        self.assertTrue(assessment.passed)
        self.assertEqual(assessment.level, "attention")
        self.assertTrue(assessment.transient_excursion_recovered)
        self.assertGreater(assessment.transient_minimum_superheat_k, 2.0)
        self.assertIn("低过热度否决/恢复事件已记录", assessment.status)

    def test_condenser_monitor_summary_survives_sparse_saved_grid(self) -> None:
        frame = self._frame()
        frame["condenser_outlet_temperature_k"] = (
            self.config.ambient_temperature_k + 5.0
        )
        summary = {
            "control_event_minimum_condenser_approach_k": -3.0,
            "control_event_sustained_minimum_condenser_approach_k": 5.0,
            "control_event_condenser_approach_window_duration_s": 60.0,
            "control_event_condenser_approach_sustained_probe_count": 61.0,
            "condenser_approach_violation_seen": True,
            "condenser_approach_violation_recovered": True,
            "condenser_approach_violation_active": False,
        }
        events = [
            EventRecord(4.0, "condenser_approach_violation", "warning", "越界"),
            EventRecord(12.0, "condenser_approach_recovered", "info", "恢复"),
        ]

        assessment = assess_cycle_physical_plausibility(
            frame,
            self.config,
            events=events,
            summary=summary,
        )

        self.assertTrue(assessment.passed)
        self.assertEqual(assessment.level, "attention")
        self.assertEqual(assessment.transient_minimum_condenser_approach_k, -3.0)
        self.assertIn("冷凝端差越界/恢复事件已记录", assessment.status)

    def test_unrecovered_condenser_monitor_violation_is_risk(self) -> None:
        frame = self._frame()
        frame["condenser_outlet_temperature_k"] = (
            self.config.ambient_temperature_k + 5.0
        )
        assessment = assess_cycle_physical_plausibility(
            frame,
            self.config,
            events=[
                EventRecord(
                    110.0,
                    "condenser_approach_violation",
                    "warning",
                    "越界",
                )
            ],
            summary={
                "control_event_minimum_condenser_approach_k": -1.0,
                "control_event_sustained_minimum_condenser_approach_k": -1.0,
                "control_event_condenser_approach_window_duration_s": 60.0,
                "control_event_condenser_approach_sustained_probe_count": 61.0,
                "condenser_approach_violation_seen": True,
                "condenser_approach_violation_recovered": False,
                "condenser_approach_violation_active": True,
            },
        )

        self.assertFalse(assessment.passed)
        self.assertEqual(assessment.level, "risk")
        self.assertIn("冷凝出口—热沉温差", assessment.status)

    def test_condenser_monitor_cannot_replace_sparse_saved_cycle_evidence(self) -> None:
        frame = self._frame().iloc[[0, -1]].copy()
        frame["condenser_outlet_temperature_k"] = (
            self.config.ambient_temperature_k + 5.0
        )

        assessment = assess_cycle_physical_plausibility(
            frame,
            self.config,
            summary={
                "control_event_minimum_condenser_approach_k": 5.0,
                "control_event_sustained_minimum_condenser_approach_k": 5.0,
                "control_event_condenser_approach_window_duration_s": 60.0,
                "control_event_condenser_approach_sustained_probe_count": 61.0,
                "condenser_approach_violation_active": False,
            },
        )

        self.assertIsNone(assessment.passed)
        self.assertEqual(assessment.level, "incomplete")
        self.assertIn("保存样本不足", assessment.status)

    def test_missing_activity_mask_cannot_be_cast_to_running_and_pass(self) -> None:
        frame = self._frame()
        frame["compressor_path_active"] = frame[
            "compressor_path_active"
        ].astype(float)
        frame.loc[3, "compressor_path_active"] = np.nan

        assessment = assess_cycle_physical_plausibility(frame, self.config)

        self.assertIsNone(assessment.passed)
        self.assertEqual(assessment.level, "attention")
        self.assertIn("缺失或非二元值", assessment.status)

    def test_prior_segment_low_superheat_event_does_not_poison_latest_segment(self) -> None:
        frame = self._frame()
        frame["compressor_path_active"] = frame["time_s"] >= 30.0
        frame["condenser_outlet_temperature_k"] = (
            self.config.ambient_temperature_k + 5.0
        )
        frame["superheat_k"] = 5.0

        assessment = assess_cycle_physical_plausibility(
            frame,
            self.config,
            events=[
                EventRecord(
                    5.0,
                    "eev_low_superheat_override",
                    "warning",
                    "旧运行段低过热度",
                )
            ],
        )

        self.assertTrue(assessment.passed)
        self.assertNotEqual(assessment.level, "risk")

    def test_saturated_liquid_or_vapor_is_not_counted_as_two_phase_coverage(self) -> None:
        for quality in (0.0, 1.0):
            with self.subTest(quality=quality):
                frame = self._frame()
                frame["eev_outlet_vapor_quality"] = quality

                assessment = assess_cycle_physical_plausibility(
                    frame,
                    self.config,
                )

                self.assertFalse(assessment.passed)
                self.assertIn("阀后两相状态覆盖率", assessment.status)

    def test_median_positive_rejection_cannot_hide_repeated_reverse_heat(self) -> None:
        frame = self._frame()
        sustained = frame["time_s"] >= 60.0
        sustained_indices = frame.index[sustained]
        frame.loc[sustained_indices, "condenser_air_heat_w"] = 4000.0
        frame.loc[sustained_indices[:2], "condenser_air_heat_w"] = -100.0

        assessment = assess_cycle_physical_plausibility(frame, self.config)

        self.assertGreater(assessment.sustained_condenser_rejection_w, 0.0)
        self.assertFalse(assessment.passed)
        self.assertIn("冷凝器对外排热方向", assessment.status)

    def test_missing_rejection_column_cannot_pass_physical_gate(self) -> None:
        frame = self._frame().drop(columns=["condenser_air_heat_w"])

        assessment = assess_cycle_physical_plausibility(frame, self.config)

        self.assertIsNone(assessment.passed)
        self.assertEqual(assessment.level, "attention")
        self.assertIn("condenser_air_heat_w", assessment.status)

    def test_missing_rejection_samples_count_against_sustained_coverage(self) -> None:
        frame = self._frame()
        sustained_indices = frame.index[frame["time_s"] >= 60.0]
        cases = {
            "all_nan": sustained_indices,
            "one_nan_below_95_percent": sustained_indices[:1],
            "only_one_finite": sustained_indices[:-1],
        }
        for label, missing_indices in cases.items():
            with self.subTest(label=label):
                candidate = frame.copy()
                candidate.loc[missing_indices, "condenser_air_heat_w"] = np.nan

                assessment = assess_cycle_physical_plausibility(
                    candidate,
                    self.config,
                )

                self.assertFalse(assessment.passed)
                self.assertEqual(assessment.level, "risk")
                self.assertIn("冷凝器对外排热方向", assessment.status)

    def test_quality_coverage_ignores_samples_without_positive_eev_flow(self) -> None:
        frame = self._frame()
        sustained = frame["time_s"] >= 60.0
        positive_flow = sustained & ((frame.index % 2) == 0)
        frame.loc[sustained, "eev_refrigerant_mass_flow_kg_s"] = 0.0
        frame.loc[positive_flow, "eev_refrigerant_mass_flow_kg_s"] = 0.01
        frame.loc[sustained, "eev_outlet_vapor_quality"] = np.nan
        frame.loc[positive_flow, "eev_outlet_vapor_quality"] = 0.2

        assessment = assess_cycle_physical_plausibility(frame, self.config)

        self.assertTrue(assessment.passed)
        self.assertAlmostEqual(
            assessment.sustained_two_phase_quality_fraction,
            1.0,
        )

    def test_sustained_heat_direction_and_superheat_contradiction_is_rejected(self) -> None:
        assessment = assess_cycle_physical_plausibility(
            self._frame(sustained_bad=True),
            self.config,
        )

        self.assertFalse(assessment.passed)
        self.assertEqual(assessment.level, "risk")
        self.assertIn("冷凝出口—热沉温差", assessment.status)
        self.assertIn("持续运行过热度", assessment.status)

if __name__ == "__main__":
    unittest.main()
