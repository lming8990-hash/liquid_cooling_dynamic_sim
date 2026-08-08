import unittest
from unittest.mock import patch

import pandas as pd

from liquid_cooling_sim.config import (
    RefrigerationCycleMode,
    ScenarioId,
    default_config,
)
from liquid_cooling_sim.dashboard import (
    build_equivalent_cycle_status,
    build_overview_snapshot,
    is_system_equivalent_cycle_frame,
)
from liquid_cooling_sim.display_units import DisplayUnits
from liquid_cooling_sim.engine import EventRecord, SimulationResult, SolverDiagnostics
from liquid_cooling_sim.reporting import RunAssessment
from liquid_cooling_sim.scenarios import ScenarioBatchResult


def _assessment(level: str = "within") -> RunAssessment:
    return RunAssessment(
        trajectory_status="完整",
        trajectory_level=level,
        goal_status="达到",
        goal_level=level,
        protection_status="未触发",
        protection_level=level,
        numerical_quality_status="通过",
        numerical_quality_level=level,
        numerical_quality_passed=True,
        physical_plausibility_status="通过",
        physical_plausibility_level=level,
        physical_plausibility_passed=True,
    )


def _result(*, completed: bool = True, protection_disabled: bool = False) -> SimulationResult:
    frame = pd.DataFrame(
        {
            "time_s": [0.0, 1.0, 2.0],
            "tank_temperature_k": [303.15, 302.15, 301.15],
            "load_temperature_k": [304.15, 303.15, 302.15],
            "flow_m3_s": [10.0 / 60_000.0, 9.0 / 60_000.0, 8.0 / 60_000.0],
            "low_pressure_pa": [800_000.0, 810_000.0, 820_000.0],
            "high_pressure_pa": [2_000_000.0, 2_050_000.0, 2_100_000.0],
            "compressor_speed_fraction": [0.2, 0.4, 0.6],
            "eev_opening": [0.1, 0.2, 0.3],
            "superheat_k": [1.0, -0.2, -1.5],
            "subcool_k": [2.0, -0.4, -2.5],
            "compressor_power_w": [0.0, 1000.0, 1000.0],
            "compressor_request_blocked": [False, False, False],
            "compressor_lockout_remaining_s": [0.0, 0.0, 0.0],
            "alarms": ["", "", ""],
        }
    )
    diagnostics = SolverDiagnostics(
        success=completed,
        message="completed" if completed else "stopped",
        method="BDF",
        fallback_used=False,
        function_evaluations=12,
        runtime_s=0.1,
        mass_drift_fraction=0.0,
        energy_residual_fraction=0.0,
        configured_charge_error_fraction=0.0,
    )
    summary = {
        "completed": completed,
        "resolved_event_time_s": None,
        "peak_absolute_error_k": 10.0,
        "recovery_time_s": 12.0,
        "iae_k_s": 20.0,
        "maximum_high_pressure_pa": 2_100_000.0,
    }
    return SimulationResult(frame, summary, [], diagnostics)


class DashboardSnapshotTests(unittest.TestCase):
    def test_completed_model_limited_result_uses_nonpassing_run_label(self) -> None:
        config = default_config()
        result = _result()
        result.summary["model_state_limit_active"] = True
        batch = ScenarioBatchResult(
            ScenarioId.COMPRESSOR_LOCKOUT,
            {"0.5×最小开停时间": result},
            pd.DataFrame(),
        )

        with patch(
            "liquid_cooling_sim.dashboard.assess_result",
            return_value=_assessment("attention"),
        ):
            snapshot = build_overview_snapshot(config, batch)

        self.assertEqual(snapshot.run_status.state, "complete")
        self.assertEqual(snapshot.run_status.label, "模型受限")
        self.assertEqual(snapshot.run_status.level, "attention")

    def test_completed_model_limit_event_without_summary_flag_uses_nonpassing_run_label(
        self,
    ) -> None:
        config = default_config()
        result = _result()
        result.events.append(
            EventRecord(
                1.0,
                "evaporator_superheat_model_limit",
                "warning",
                "蒸发器过热状态达到模型限幅",
            )
        )
        batch = ScenarioBatchResult(
            ScenarioId.COMPRESSOR_LOCKOUT,
            {"0.5×最小开停时间": result},
            pd.DataFrame(),
        )

        with patch(
            "liquid_cooling_sim.dashboard.assess_result",
            return_value=_assessment("attention"),
        ):
            snapshot = build_overview_snapshot(config, batch)

        self.assertNotIn("model_state_limit_active", result.summary)
        self.assertEqual(snapshot.run_status.state, "complete")
        self.assertEqual(snapshot.run_status.label, "模型受限")
        self.assertEqual(snapshot.run_status.level, "attention")

    def test_cycle_modes_have_mode_specific_refrigerant_and_charge_summaries(
        self,
    ) -> None:
        cascade = default_config()
        cascade.cycle.mode = RefrigerationCycleMode.CASCADE
        cascade.cycle.cascade.high_stage_refrigerant_name = "R448A"
        cascade.cycle.cascade.low_stage_refrigerant_name = "R508B"
        cascade.cycle.cascade.high_stage_charge_kg = 1.3
        cascade.cycle.cascade.low_stage_charge_kg = 0.7

        auto_cascade = default_config()
        auto_cascade.cycle.mode = RefrigerationCycleMode.AUTO_CASCADE
        auto_cascade.cycle.auto_cascade.mixture.components = ("R441A", "R23")
        auto_cascade.cycle.auto_cascade.mixture.overall_mass_fractions = (
            0.62,
            0.38,
        )
        auto_cascade.cycle.auto_cascade.total_charge_kg = 1.7

        parallel = default_config()
        parallel.cycle.mode = RefrigerationCycleMode.PARALLEL_DUAL_CIRCUIT
        parallel.refrigerant.name = "R410A"
        parallel.cycle.parallel_dual_circuit.circuit_count = 2
        parallel.cycle.parallel_dual_circuit.per_circuit_charge_kg = 0.6

        co2 = default_config()
        co2.cycle.mode = RefrigerationCycleMode.TRANSCRITICAL_CO2
        co2.refrigerant.name = "R134a"
        co2.refrigerant.charge_kg = 1.45

        cases = (
            (
                "cascade",
                cascade,
                ("HT R448A", "LT R508B"),
                2.0,
                "HT 1.300 kg + LT 0.700 kg",
            ),
            (
                "auto_cascade",
                auto_cascade,
                ("R441A 62%", "R23 38%"),
                1.7,
                "局部气/液组成未求解",
            ),
            (
                "parallel",
                parallel,
                ("R410A ×2",),
                1.2,
                "每回路 0.600 kg × 2",
            ),
            (
                "transcritical_co2",
                co2,
                ("R744 (CO₂)",),
                2.0,
                "R744 亚临界参考预设库存",
            ),
        )

        for name, config, refrigerant_fragments, charge, charge_detail in cases:
            with self.subTest(mode=name):
                snapshot = build_overview_snapshot(
                    config,
                    selected_scenario_id=ScenarioId.STARTUP_COOLDOWN,
                )
                fields = {item.key: item for item in snapshot.fields}
                for fragment in refrigerant_fragments:
                    self.assertIn(fragment, fields["refrigerant"].display_value)
                self.assertIn("系统级等效可运行", fields["refrigerant"].detail)
                self.assertAlmostEqual(float(fields["charge"].raw_value), charge)
                self.assertIn(charge_detail, fields["charge"].detail)

        co2_fields = {
            item.key: item
            for item in build_overview_snapshot(co2).fields
        }
        self.assertNotIn("R134a", co2_fields["refrigerant"].display_value)

    def test_cycle_summary_override_does_not_reassess_saved_result_as_current_edit(
        self,
    ) -> None:
        archived = default_config()
        preview = archived.model_copy(deep=True)
        preview.cycle.mode = RefrigerationCycleMode.AUTO_CASCADE
        preview.cycle.auto_cascade.total_charge_kg = 1.6
        result = _result()
        batch = ScenarioBatchResult(
            ScenarioId.STARTUP_COOLDOWN,
            {"启动降温": result},
            pd.DataFrame(),
        )

        with patch(
            "liquid_cooling_sim.dashboard.assess_result",
            return_value=_assessment(),
        ) as assessor:
            snapshot = build_overview_snapshot(
                archived,
                batch,
                cycle_summary_config=preview,
            )

        fields = {item.key: item for item in snapshot.fields}
        self.assertIn("R134a 55%", fields["refrigerant"].display_value)
        self.assertEqual(fields["charge"].raw_value, 1.6)
        self.assertTrue(snapshot.has_result)
        self.assertEqual(snapshot.run_status.state, "complete")
        assessed_config = assessor.call_args.args[1]
        self.assertEqual(
            assessed_config.cycle.mode,
            RefrigerationCycleMode.SINGLE_STAGE,
        )

    def test_unrun_snapshot_never_invents_result_or_protection_values(self) -> None:
        config = default_config()

        snapshot = build_overview_snapshot(
            config,
            selected_scenario_id=ScenarioId.STARTUP_COOLDOWN,
        )

        self.assertFalse(snapshot.has_result)
        self.assertEqual(snapshot.run_status.state, "not_run")
        self.assertEqual(snapshot.run_status.conclusion, "未评估")
        self.assertEqual(len(snapshot.fields), 7)
        self.assertEqual(len(snapshot.key_statuses), 10)
        self.assertEqual(len(snapshot.kpis), 5)
        self.assertEqual(len(snapshot.protections), 7)
        self.assertTrue(all(item.display_value == "--" for item in snapshot.key_statuses))
        self.assertTrue(all(item.level == "unassessed" for item in snapshot.key_statuses))
        self.assertTrue(all(item.status == "未评估" for item in snapshot.protections))
        self.assertTrue(all(item.display_value == "--" for item in snapshot.kpis))
        self.assertIn("尚无仿真结果", snapshot.empty_message or "")

    def test_direct_loop_renames_control_node_without_changing_public_key(self) -> None:
        config = default_config()
        config.tank.in_loop = False

        snapshot = build_overview_snapshot(
            config,
            selected_scenario_id=ScenarioId.STARTUP_COOLDOWN,
        )

        statuses = {item.key: item for item in snapshot.key_statuses}
        self.assertEqual(statuses["tank_temperature"].label, "回路供液温度")
        setpoint = next(item for item in snapshot.fields if item.key == "setpoint")
        self.assertEqual(setpoint.detail, "直通回路供液目标温度")

    def test_complete_snapshot_keeps_signed_superheat_and_subcool_and_recent_trends(self) -> None:
        config = default_config()
        result = _result()
        batch = ScenarioBatchResult(
            ScenarioId.STARTUP_COOLDOWN,
            {"启动降温": result},
            pd.DataFrame(),
        )

        with patch("liquid_cooling_sim.dashboard.assess_result", return_value=_assessment()) as assessor:
            snapshot = build_overview_snapshot(config, batch)

        self.assertTrue(snapshot.has_result)
        self.assertEqual(snapshot.run_status.state, "complete")
        self.assertEqual(snapshot.run_status.solver, "BDF")
        statuses = {item.key: item for item in snapshot.key_statuses}
        self.assertEqual(statuses["superheat"].raw_value, -1.5)
        self.assertEqual(statuses["superheat"].display_value, "-1.50")
        self.assertEqual(statuses["superheat"].trend, (1.0, -0.2, -1.5))
        self.assertEqual(statuses["subcool"].raw_value, -2.5)
        self.assertEqual(statuses["subcool"].display_value, "-2.50")
        self.assertEqual(statuses["flow"].raw_value, 8.0)
        self.assertEqual(statuses["tank_temperature"].raw_value, 28.0)
        assessor.assert_called_once()

    def test_system_equivalent_snapshot_marks_true_cycle_points_unresolved(self) -> None:
        config = default_config()
        config.cycle.mode = RefrigerationCycleMode.CASCADE
        result = _result()
        result.events.extend(
            (
                EventRecord(
                    1.0,
                    "reference_high_pressure_trip",
                    "warning",
                    "参考求解器高压保护动作",
                ),
                EventRecord(
                    1.0,
                    "reference_safety_trip",
                    "trip",
                    "参考求解器保护停机",
                ),
            )
        )
        frame = result.time_series
        frame["cycle_mode"] = RefrigerationCycleMode.CASCADE.value
        frame["cycle_transient_support_level"] = "system_equivalent"
        frame["support_level"] = "system_equivalent"
        frame["reference_solver_mode"] = "single_stage"
        frame["property_fluid"] = "R134a"
        frame[["low_pressure_pa", "high_pressure_pa", "superheat_k", "subcool_k"]] = float(
            "nan"
        )
        frame["cascade_low_stage_charge_kg"] = 0.7
        frame["cascade_high_stage_charge_kg"] = 1.3
        frame["cascade_total_charge_kg"] = 2.0
        frame["cascade_charge_closure_kg"] = 0.0
        frame["cascade_equivalent_system_evaporator_heat_w"] = 4000.0
        frame["cascade_equivalent_evaporator_capacity_w"] = 4000.0
        frame["cascade_equivalent_thermal_storage_power_w"] = 100.0
        frame["cascade_equivalent_heat_sink_rejection_w"] = 5400.0
        frame["cascade_equivalent_energy_closure_w"] = 0.0
        frame["cascade_equivalent_total_compressor_power_w"] = 1500.0
        frame["coolant_to_evaporator_heat_w"] = 3900.0
        result.summary["maximum_high_pressure_pa"] = float("nan")
        batch = ScenarioBatchResult(
            ScenarioId.STARTUP_COOLDOWN,
            {"复叠": result},
            pd.DataFrame(),
        )

        with patch(
            "liquid_cooling_sim.dashboard.assess_result",
            return_value=_assessment("attention"),
        ):
            snapshot = build_overview_snapshot(config, batch)

        self.assertTrue(is_system_equivalent_cycle_frame(frame))
        statuses = {item.key: item for item in snapshot.key_statuses}
        for key in ("low_pressure", "high_pressure", "superheat", "subcool"):
            self.assertEqual(statuses[key].display_value, "未求解")
            self.assertEqual(statuses[key].level, "unassessed")
            self.assertEqual(statuses[key].trend, ())
        kpis = {item.key: item for item in snapshot.kpis}
        self.assertEqual(kpis["high_pressure_peak"].display_value, "未求解")
        self.assertEqual(kpis["high_pressure_peak"].label, "真实压力峰值（高压）")
        protections = {item.key: item for item in snapshot.protections}
        for key in ("low_pressure", "high_pressure"):
            self.assertEqual(protections[key].status, "不可判定")
            self.assertEqual(protections[key].level, "unassessed")
            self.assertIn("真实压力未求解", protections[key].detail)

        equivalent = build_equivalent_cycle_status(frame, DisplayUnits())
        self.assertIsNotNone(equivalent)
        assert equivalent is not None
        self.assertEqual(equivalent.mode_label, "复叠式双回路")
        self.assertIn("真实高低压", equivalent.unresolved_scope)
        quantities = {item.key: item for item in equivalent.architecture_quantities}
        self.assertEqual(
            quantities["cascade_equivalent_heat_sink_rejection_w"].display_value,
            "5.400",
        )
        self.assertEqual(quantities["cascade_total_charge_kg"].raw_value, 2.0)

    def test_completed_kpis_use_summary_and_integrated_compressor_energy(self) -> None:
        config = default_config()
        result = _result()
        batch = ScenarioBatchResult(
            ScenarioId.STARTUP_COOLDOWN,
            {"启动降温": result},
            pd.DataFrame(),
        )

        with patch("liquid_cooling_sim.dashboard.assess_result", return_value=_assessment()):
            snapshot = build_overview_snapshot(config, batch)

        kpis = {item.key: item for item in snapshot.kpis}
        self.assertEqual(kpis["peak_error"].raw_value, 10.0)
        self.assertEqual(kpis["high_pressure_peak"].raw_value, 2.1)
        self.assertAlmostEqual(kpis["energy"].raw_value or 0.0, 1500.0 / 3.6e6)
        self.assertTrue(all(item.level == "within" for item in snapshot.kpis))

    def test_partial_result_is_not_presented_as_complete_or_normal(self) -> None:
        config = default_config()
        result = _result(completed=False)
        batch = ScenarioBatchResult(
            ScenarioId.STARTUP_COOLDOWN,
            {"部分": result},
            pd.DataFrame(),
        )

        with patch("liquid_cooling_sim.dashboard.assess_result", return_value=_assessment("incomplete")):
            snapshot = build_overview_snapshot(config, batch)

        self.assertEqual(snapshot.run_status.state, "partial")
        self.assertEqual(snapshot.run_status.level, "incomplete")
        self.assertTrue(
            all(item.level != "within" for item in snapshot.protections)
        )
        self.assertTrue(all(item.level in {"incomplete", "unassessed"} for item in snapshot.kpis))

    def test_disabled_protection_is_explicit_risk_not_a_normal_status(self) -> None:
        config = default_config()
        config.protection.enabled = False
        result = _result(protection_disabled=True)
        batch = ScenarioBatchResult(
            ScenarioId.STARTUP_COOLDOWN,
            {"保护禁用": result},
            pd.DataFrame(),
        )

        with patch("liquid_cooling_sim.dashboard.assess_result", return_value=_assessment("risk")):
            snapshot = build_overview_snapshot(config, batch)

        safety_items = tuple(
            item
            for item in snapshot.protections
            if item.key
            in {"high_pressure", "low_pressure", "low_flow", "freeze", "sensor_fault"}
        )
        self.assertTrue(all(item.status == "保护禁用" for item in safety_items))
        self.assertTrue(all(item.level == "risk" for item in safety_items))
        self.assertEqual(snapshot.run_status.level, "risk")

    def test_active_alarm_and_lockout_are_reported_from_saved_evidence(self) -> None:
        config = default_config()
        result = _result()
        result.time_series.loc[result.time_series.index[-1], "alarms"] = "low_flow_warning"
        result.time_series.loc[result.time_series.index[-1], "compressor_request_blocked"] = True
        result.time_series.loc[result.time_series.index[-1], "compressor_lockout_remaining_s"] = 17.0
        result.events.extend(
            (
                EventRecord(1.0, "low_flow_warning", "warning", "低流量"),
                EventRecord(2.0, "minimum_off_time", "info", "锁定"),
            )
        )
        batch = ScenarioBatchResult(
            ScenarioId.COMPRESSOR_LOCKOUT,
            {"锁定": result},
            pd.DataFrame(),
        )

        with patch("liquid_cooling_sim.dashboard.assess_result", return_value=_assessment("attention")):
            snapshot = build_overview_snapshot(config, batch)

        protections = {item.key: item for item in snapshot.protections}
        self.assertEqual(protections["low_flow"].status, "出现预警")
        self.assertEqual(protections["low_flow"].level, "attention")
        self.assertEqual(protections["minimum_off"].status, "锁定中")
        self.assertIn("17.0 s", protections["minimum_off"].detail)

    def test_selected_result_label_is_respected_and_unknown_label_is_rejected(self) -> None:
        config = default_config()
        batch = ScenarioBatchResult(
            ScenarioId.PID_COMPARE,
            {"保守": _result(), "激进": _result()},
            pd.DataFrame(),
        )

        with patch("liquid_cooling_sim.dashboard.assess_result", return_value=_assessment()):
            snapshot = build_overview_snapshot(config, batch, selected_label="激进")

        self.assertEqual(snapshot.result_label, "激进")
        with self.assertRaisesRegex(ValueError, "not present"):
            build_overview_snapshot(config, batch, selected_label="不存在")

    def test_explicit_display_units_convert_statuses_trends_and_kpis(self) -> None:
        config = default_config()
        result = _result()
        batch = ScenarioBatchResult(
            ScenarioId.STARTUP_COOLDOWN,
            {"启动降温": result},
            pd.DataFrame(),
        )
        units = DisplayUnits(
            temperature="°F",
            pressure="psi(a)",
            flow="m³/h",
            time="min",
        )

        with patch("liquid_cooling_sim.dashboard.assess_result", return_value=_assessment()):
            snapshot = build_overview_snapshot(config, batch, display_units=units)

        statuses = {item.key: item for item in snapshot.key_statuses}
        self.assertEqual(statuses["tank_temperature"].unit, "°F")
        self.assertAlmostEqual(statuses["tank_temperature"].raw_value or 0.0, 82.4)
        self.assertEqual(statuses["flow"].unit, "m³/h")
        self.assertAlmostEqual(statuses["flow"].raw_value or 0.0, 0.48)
        self.assertEqual(statuses["high_pressure"].unit, "psi(a)")
        self.assertAlmostEqual(
            statuses["high_pressure"].raw_value or 0.0,
            2_100_000.0 / 6_894.757293168,
        )
        self.assertEqual(statuses["superheat"].unit, "Δ°F")
        self.assertAlmostEqual(statuses["superheat"].raw_value or 0.0, -2.7)
        for observed, expected in zip(
            statuses["superheat"].trend,
            (1.8, -0.36, -2.7),
            strict=True,
        ):
            self.assertAlmostEqual(observed, expected)
        self.assertAlmostEqual(statuses["subcool"].raw_value or 0.0, -4.5)

        kpis = {item.key: item for item in snapshot.kpis}
        self.assertEqual(kpis["peak_error"].unit, "Δ°F")
        self.assertAlmostEqual(kpis["peak_error"].raw_value or 0.0, 18.0)
        self.assertEqual(kpis["recovery_time"].label, "恢复时间")
        self.assertEqual(kpis["recovery_time"].unit, "min")
        self.assertAlmostEqual(kpis["recovery_time"].raw_value or 0.0, 0.2)
        self.assertEqual(kpis["iae"].unit, "Δ°F·min")
        self.assertAlmostEqual(kpis["iae"].raw_value or 0.0, 0.6)
        self.assertEqual(kpis["high_pressure_peak"].unit, "psi(a)")

    def test_recovery_label_uses_disclosed_or_scenario_band_without_guessing(self) -> None:
        config = default_config()
        result = _result()
        result.summary["recovery_band_k"] = 0.3
        startup = ScenarioBatchResult(
            ScenarioId.STARTUP_COOLDOWN,
            {"启动降温": result},
            pd.DataFrame(),
        )
        units = DisplayUnits(temperature="°F")

        with patch("liquid_cooling_sim.dashboard.assess_result", return_value=_assessment()):
            disclosed = build_overview_snapshot(
                config,
                startup,
                display_units=units,
            )
        disclosed_kpis = {item.key: item for item in disclosed.kpis}
        self.assertEqual(
            disclosed_kpis["recovery_time"].label,
            "恢复时间（±0.54 Δ°F）",
        )

        load_step_result = _result()
        load_step = ScenarioBatchResult(
            ScenarioId.LOAD_STEP,
            {"负载阶跃": load_step_result},
            pd.DataFrame(),
        )
        with patch("liquid_cooling_sim.dashboard.assess_result", return_value=_assessment()):
            scenario_derived = build_overview_snapshot(
                config,
                load_step,
                display_units=DisplayUnits(),
            )
        scenario_kpis = {item.key: item for item in scenario_derived.kpis}
        self.assertEqual(
            scenario_kpis["recovery_time"].label,
            "恢复时间（±0.2 K）",
        )

    def test_cleared_historical_trip_is_not_mislabeled_as_never_triggered(self) -> None:
        config = default_config()
        result = _result()
        result.events.extend(
            (
                EventRecord(0.5, "low_flow_trip", "trip", "历史低流量跳机"),
                EventRecord(1.0, "minimum_off_time", "info", "历史停机锁定"),
            )
        )
        batch = ScenarioBatchResult(
            ScenarioId.COMPRESSOR_LOCKOUT,
            {"历史事件已解除": result},
            pd.DataFrame(),
        )

        with patch("liquid_cooling_sim.dashboard.assess_result", return_value=_assessment()):
            snapshot = build_overview_snapshot(config, batch)

        protections = {item.key: item for item in snapshot.protections}
        self.assertEqual(protections["low_flow"].status, "曾触发（已解除）")
        self.assertEqual(protections["low_flow"].level, "attention")
        self.assertIn("本次运行曾触发：low_flow_trip", protections["low_flow"].detail)
        self.assertEqual(protections["minimum_off"].status, "未触发锁定")
        self.assertEqual(protections["minimum_off"].level, "within")
        self.assertIn(
            "本次运行曾触发：minimum_off_time",
            protections["minimum_off"].detail,
        )


if __name__ == "__main__":
    unittest.main()
