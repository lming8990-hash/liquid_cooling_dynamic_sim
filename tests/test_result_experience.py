import json
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from liquid_cooling_sim.config import ScenarioId, SimulationConfig, default_config
from liquid_cooling_sim.engine import EventRecord, SimulationResult, SolverDiagnostics
from liquid_cooling_sim.scenarios import ScenarioBatchResult, build_scenario_specs


def by_label(elements, label):
    return next(item for item in elements if item.label == label)


def synthetic_result(
    *,
    model_limit: bool = False,
    completed: bool = True,
) -> SimulationResult:
    count = 3
    frame = pd.DataFrame(
        {
            "time_s": [0.0, 1.0, 2.0],
            "tank_temperature_k": [303.15, 302.65, 302.15],
            "load_temperature_k": [304.15, 304.0, 303.8],
            "evaporator_wall_min_k": [280.15, 281.15, 282.15],
            "condenser_wall_mean_k": [313.15, 314.15, 315.15],
            "freeze_margin_k": [31.0, 32.0, 33.0],
            "low_pressure_pa": [300_000.0, 310_000.0, 320_000.0],
            "high_pressure_pa": [1_100_000.0, 1_200_000.0, 1_300_000.0],
            "flow_m3_s": [10.0 / 60_000.0] * count,
            "flow_l_min": [10.0] * count,
            "eev_opening": [0.3, 0.4, 0.5],
            "hot_gas_opening": [0.0, 0.1, 0.0],
            "compressor_speed_fraction": [0.6, 0.7, 0.8],
            "compressor_speed_target_fraction": [0.65, 0.75, 0.85],
            "pid_output": [0.3, 0.4, 0.5],
            "load_power_w": [2000.0, 3000.0, 4000.0],
            "load_to_coolant_heat_w": [1800.0, 2700.0, 3600.0],
            "coolant_to_evaporator_heat_w": [1900.0, 2800.0, 3500.0],
            "evaporator_heat_w": [2100.0, 2600.0, 3200.0],
            "compressor_refrigerant_power_w": [500.0, 600.0, 700.0],
            "condenser_refrigerant_heat_w": [2500.0, 3150.0, 3900.0],
            "condenser_air_heat_w": [2400.0, 3050.0, 3800.0],
            "ambient_tank_heat_w": [10.0, 10.0, 10.0],
            "heater_output_w": [0.0, 0.0, 0.0],
            "load_storage_power_w": [200.0, 300.0, 400.0],
            "tank_storage_power_w": [-90.0, -90.0, 110.0],
            "evaporator_wall_storage_power_w": [-200.0, 200.0, 300.0],
            "refrigerant_storage_power_w": [100.0, 50.0, 0.0],
            "condenser_wall_storage_power_w": [100.0, 100.0, 100.0],
            "compressor_request": [True] * count,
            "compressor_running": [True] * count,
            "compressor_request_blocked": [False, True, False],
            "compressor_lockout_remaining_s": [0.0, 10.0, 0.0],
            "evaporator_two_phase_fraction": [0.7, 0.65, 0.6],
            "condenser_superheat_fraction": [0.2, 0.25, 0.3],
            "condenser_two_phase_fraction": [0.6, 0.55, 0.5],
            "refrigerant_mass_kg": [1.1498] * count,
            "superheat_k": [5.0, 5.5, 6.0],
            "subcool_k": [3.0, 3.2, 3.4],
            "alarms": [""] * count,
            "compressor_path_active": [True] * count,
            "compressor_refrigerant_mass_flow_kg_s": [0.020, 0.021, 0.022],
            "eev_refrigerant_mass_flow_kg_s": [0.019, 0.020, 0.021],
            "eev_outlet_vapor_quality": [0.20, 0.22, 0.24],
        }
    )
    states = {
        "compressor_suction": ([278.15, 279.15, 280.15], 300_000.0, 400_000.0, 14.0),
        "compressor_discharge": ([340.15, 341.15, 342.15], 1_200_000.0, 440_000.0, 42.0),
        "condenser_inlet": ([340.15, 341.15, 342.15], 1_200_000.0, 440_000.0, 42.0),
        "condenser_outlet": ([310.15, 309.15, 308.15], 1_200_000.0, 250_000.0, 1100.0),
        "evaporator_inlet": ([270.15, 270.65, 271.15], 300_000.0, 250_000.0, 55.0),
        "evaporator_outlet": ([278.15, 279.15, 280.15], 300_000.0, 400_000.0, 14.0),
        "eev_inlet": ([310.15, 309.15, 308.15], 1_200_000.0, 250_000.0, 1100.0),
        "eev_outlet": ([270.15, 270.65, 271.15], 300_000.0, 250_000.0, 55.0),
    }
    for prefix, (temperatures, pressure, enthalpy, density) in states.items():
        frame[f"{prefix}_temperature_k"] = temperatures
        frame[f"{prefix}_pressure_pa"] = [pressure] * count
        frame[f"{prefix}_enthalpy_j_kg"] = [enthalpy] * count
        frame[f"{prefix}_density_kg_m3"] = [density] * count
    diagnostics = SolverDiagnostics(
        success=completed,
        message="completed" if completed else "synthetic failure after model limit",
        method="BDF",
        fallback_used=False,
        function_evaluations=10,
        runtime_s=0.2,
        mass_drift_fraction=0.0,
        energy_residual_fraction=0.0,
        configured_charge_error_fraction=0.0,
    )
    return SimulationResult(
        frame,
        {
            "completed": completed,
            "resolved_event_time_s": None,
            "model_state_limit_active": model_limit,
        },
        (
            [
                EventRecord(
                    1.0,
                    "condenser_subcool_model_limit",
                    "warning",
                    "冷凝器过冷度触发模型状态限幅。",
                )
            ]
            if model_limit
            else []
        ),
        diagnostics,
    )


class ParameterFeedbackTests(unittest.TestCase):
    def test_changed_submit_shows_verdict_and_before_after_rows(self) -> None:
        app = AppTest.from_file("app.py", default_timeout=20).run()
        by_label(app.number_input, "名义热负载输入 / kW").set_value(5.0)

        by_label(app.button, "应用并校验参数").click().run()

        self.assertEqual(app.exception, [])
        self.assertTrue(any("校验通过并已应用" in item.value for item in app.success))
        feedback = app.session_state["_parameter_apply_feedback"]
        changed = {row["参数"]: row for row in feedback["rows"]}
        self.assertEqual(changed["名义热负载输入"]["应用前"], "4")
        self.assertEqual(changed["名义热负载输入"]["应用后"], "5")
        saved = SimulationConfig.model_validate_json(app.session_state["config_json"])
        self.assertEqual(saved.load.rated_power_w, 5000.0)

    def test_unchanged_and_failed_submits_have_explicit_atomic_verdicts(self) -> None:
        unchanged = AppTest.from_file("app.py", default_timeout=20).run()
        original_json = unchanged.session_state["config_json"]

        by_label(unchanged.button, "应用并校验参数").click().run()

        self.assertTrue(any("没有参数发生变化" in item.value for item in unchanged.info))
        self.assertEqual(unchanged.session_state["config_json"], original_json)

        failed = AppTest.from_file("app.py", default_timeout=20).run()
        failed_json = failed.session_state["config_json"]
        by_label(failed.number_input, "缓冲水箱 / L").set_value(0.0)
        by_label(failed.button, "应用并校验参数").click().run()

        self.assertTrue(any("未应用任何修改" in item.value for item in failed.error))
        self.assertEqual(failed.session_state["config_json"], failed_json)


class ResultUnitsAndReportPageTests(unittest.TestCase):
    def test_legacy_partial_last_batch_is_quarantined_from_complete_results(
        self,
    ) -> None:
        config = default_config()
        specs = build_scenario_specs(config, ScenarioId.COMPRESSOR_LOCKOUT)
        first_spec = specs[0]
        self.assertIsNotNone(first_spec.label)
        label = first_spec.label
        partial_batch = ScenarioBatchResult(
            ScenarioId.COMPRESSOR_LOCKOUT,
            {label: synthetic_result()},
            pd.DataFrame({"case": [label], "success": [True]}),
            {label: first_spec},
        )

        app = AppTest.from_file("app.py", default_timeout=30)
        app.session_state["config_json"] = config.model_dump_json()
        app.session_state["last_batch"] = partial_batch
        app.session_state["last_batch_config_json"] = config.model_dump_json()
        app.session_state["last_batch_metadata"] = {}
        app.run()

        self.assertEqual(app.exception, [])
        self.assertNotIn(
            "完整结果 ZIP",
            {item.label for item in app.download_button},
        )

        by_label(app.button, "时序曲线").click().run()

        self.assertEqual(app.exception, [])
        self.assertNotIn("KPI 对比", {item.value for item in app.subheader})
        self.assertTrue(
            any("批次不完整" in item.value for item in app.error)
        )

        by_label(app.radio, "页面").set_value("解读报告").run()

        self.assertEqual(app.exception, [])
        self.assertFalse(
            any("Markdown" in item.label for item in app.download_button)
        )
        self.assertTrue(
            any("批次不完整" in item.value for item in app.error)
        )

    def test_interrupted_multi_case_run_checkpoints_completed_cases(self) -> None:
        config = default_config()
        config.solver.duration_s = 3.14159
        config.solver.output_period_s = 1.0

        with patch(
            "liquid_cooling_sim.engine.SimulationEngine.run",
            side_effect=[
                synthetic_result(),
                RuntimeError("synthetic interruption after first case"),
            ],
        ):
            app = AppTest.from_file("app.py", default_timeout=30)
            app.session_state["config_json"] = config.model_dump_json()
            app.run()
            by_label(app.radio, "页面").set_value("六场景动态仿真").run()
            by_label(app.selectbox, "选择场景").set_value(
                ScenarioId.COMPRESSOR_LOCKOUT
            ).run()
            by_label(app.button, "运行所选场景").click().run()

        self.assertTrue(
            any(
                "synthetic interruption after first case" in str(item.value)
                for item in app.exception
            )
        )
        checkpoint = app.session_state["_batch_checkpoint"]
        self.assertEqual(
            checkpoint["scenario_id"],
            ScenarioId.COMPRESSOR_LOCKOUT.value,
        )
        self.assertEqual(checkpoint["completed_cases"], 1)
        self.assertEqual(checkpoint["total_cases"], 3)
        self.assertEqual(len(checkpoint["batch"].runs), 1)

        app.run()

        self.assertEqual(app.exception, [])
        self.assertTrue(
            any("已保存 1/3" in item.value for item in app.warning)
        )
        self.assertIn(
            "继续未完成批次",
            {item.label for item in app.button},
        )

    def test_interruption_before_first_case_records_zero_case_checkpoint(
        self,
    ) -> None:
        config = default_config()
        config.solver.duration_s = 3.14150
        config.solver.output_period_s = 1.0

        with patch(
            "liquid_cooling_sim.engine.SimulationEngine.run",
            side_effect=RuntimeError("synthetic interruption before first case"),
        ):
            app = AppTest.from_file("app.py", default_timeout=30)
            app.session_state["config_json"] = config.model_dump_json()
            app.run()
            by_label(app.radio, "页面").set_value("六场景动态仿真").run()
            by_label(app.selectbox, "选择场景").set_value(
                ScenarioId.COMPRESSOR_LOCKOUT
            ).run()
            by_label(app.button, "运行所选场景").click().run()

        app.run()

        self.assertEqual(app.exception, [])
        checkpoint = app.session_state["_batch_checkpoint"]
        self.assertEqual(checkpoint["completed_cases"], 0)
        self.assertEqual(checkpoint["total_cases"], 3)
        self.assertEqual(len(checkpoint["batch"].runs), 0)
        self.assertIsNone(app.session_state["last_batch"])
        self.assertTrue(
            any("已保存 0/3" in item.value for item in app.warning)
        )
        self.assertIn(
            "继续未完成批次",
            {item.label for item in app.button},
        )

    def test_interrupted_rerun_hides_old_kpis_and_resumes_from_saved_cases(
        self,
    ) -> None:
        original_config = default_config()
        original_config.solver.duration_s = 3.14151
        original_config.solver.output_period_s = 1.0

        with patch(
            "liquid_cooling_sim.engine.SimulationEngine.run",
            return_value=synthetic_result(),
        ):
            app = AppTest.from_file("app.py", default_timeout=30)
            app.session_state["config_json"] = original_config.model_dump_json()
            app.run()
            by_label(app.radio, "页面").set_value("六场景动态仿真").run()
            by_label(app.selectbox, "选择场景").set_value(
                ScenarioId.COMPRESSOR_LOCKOUT
            ).run()
            by_label(app.button, "运行所选场景").click().run()

        old_batch = app.session_state["last_batch"]
        old_run_id = app.session_state["last_batch_metadata"]["run_id"]

        rerun_config = original_config.model_copy(deep=True)
        rerun_config.solver.duration_s = 3.14152
        app.session_state["config_json"] = rerun_config.model_dump_json()
        app.run()
        with patch(
            "liquid_cooling_sim.engine.SimulationEngine.run",
            side_effect=[
                synthetic_result(),
                RuntimeError("synthetic interrupted replacement batch"),
            ],
        ):
            by_label(app.button, "运行所选场景").click().run()

        app.run()

        self.assertEqual(app.exception, [])
        self.assertIsNone(app.session_state["last_batch"])
        self.assertNotIn("KPI 对比", {item.value for item in app.subheader})
        checkpoint = app.session_state["_batch_checkpoint"]
        self.assertEqual(checkpoint["completed_cases"], 1)
        self.assertIs(
            app.session_state["_previous_batch_archive"]["batch"],
            old_batch,
        )
        self.assertIn(
            "恢复上一次完整结果（保留未完成检查点）",
            {item.label for item in app.button},
        )

        with patch(
            "liquid_cooling_sim.engine.SimulationEngine.run",
            side_effect=[synthetic_result(), synthetic_result()],
        ) as resumed_run:
            by_label(app.button, "继续未完成批次").click().run()

        self.assertEqual(app.exception, [])
        self.assertEqual(resumed_run.call_count, 2)
        self.assertEqual(len(app.session_state["last_batch"].runs), 3)
        self.assertNotEqual(
            app.session_state["last_batch_metadata"]["run_id"],
            old_run_id,
        )
        self.assertNotIn(
            "_batch_checkpoint",
            app.session_state.filtered_state,
        )
        self.assertNotIn(
            "_previous_batch_archive",
            app.session_state.filtered_state,
        )

    def test_complete_checkpoint_is_promoted_without_recomputing(self) -> None:
        config = default_config()
        config.solver.duration_s = 3.14153
        config.solver.output_period_s = 1.0

        with patch(
            "liquid_cooling_sim.engine.SimulationEngine.run",
            return_value=synthetic_result(),
        ):
            app = AppTest.from_file("app.py", default_timeout=30)
            app.session_state["config_json"] = config.model_dump_json()
            app.run()
            by_label(app.radio, "页面").set_value("六场景动态仿真").run()
            by_label(app.button, "运行所选场景").click().run()

        completed_batch = app.session_state["last_batch"]
        old_run_id = app.session_state["last_batch_metadata"]["run_id"]
        app.session_state["_batch_checkpoint"] = {
            "scenario_id": ScenarioId.STARTUP_COOLDOWN.value,
            "config_json": config.model_dump_json(),
            "completed_cases": 1,
            "total_cases": 1,
            "batch": completed_batch,
        }
        app.session_state["last_batch"] = None
        app.session_state["last_batch_config_json"] = None
        app.session_state["last_batch_metadata"] = {}

        with patch(
            "liquid_cooling_sim.engine.SimulationEngine.run",
        ) as unexpected_run:
            app.run()

        self.assertEqual(app.exception, [])
        self.assertIs(app.session_state["last_batch"], completed_batch)
        self.assertEqual(unexpected_run.call_count, 0)
        self.assertNotEqual(
            app.session_state["last_batch_metadata"]["run_id"],
            old_run_id,
        )
        self.assertNotIn(
            "_batch_checkpoint",
            app.session_state.filtered_state,
        )

    def test_complete_checkpoint_must_match_the_current_scenario_matrix(
        self,
    ) -> None:
        config = default_config()
        config.solver.duration_s = 3.14154
        config.solver.output_period_s = 1.0

        with patch(
            "liquid_cooling_sim.engine.SimulationEngine.run",
            return_value=synthetic_result(),
        ):
            app = AppTest.from_file("app.py", default_timeout=30)
            app.session_state["config_json"] = config.model_dump_json()
            app.run()
            by_label(app.radio, "页面").set_value("六场景动态仿真").run()
            by_label(app.selectbox, "选择场景").set_value(
                ScenarioId.COMPRESSOR_LOCKOUT
            ).run()
            by_label(app.button, "运行所选场景").click().run()

        full_batch = app.session_state["last_batch"]
        first_label = next(iter(full_batch.runs))
        undersized_batch = ScenarioBatchResult(
            ScenarioId.COMPRESSOR_LOCKOUT,
            {first_label: full_batch.runs[first_label]},
            full_batch.comparison.iloc[:1].copy(),
            {first_label: full_batch.specs[first_label]},
        )
        app.session_state["_batch_checkpoint"] = {
            "scenario_id": ScenarioId.COMPRESSOR_LOCKOUT.value,
            "config_json": config.model_dump_json(),
            "completed_cases": 1,
            "total_cases": 1,
            "batch": undersized_batch,
        }
        app.session_state["last_batch"] = None
        app.session_state["last_batch_config_json"] = None
        app.session_state["last_batch_metadata"] = {}

        with patch(
            "liquid_cooling_sim.engine.SimulationEngine.run",
        ) as unexpected_run:
            app.run()

        self.assertEqual(app.exception, [])
        self.assertIsNone(app.session_state["last_batch"])
        self.assertEqual(unexpected_run.call_count, 0)
        self.assertIn(
            "_batch_checkpoint",
            app.session_state.filtered_state,
        )

    def test_invalid_batch_metadata_cannot_crash_the_dashboard(self) -> None:
        config = default_config()
        config.solver.duration_s = 3.14155
        config.solver.output_period_s = 1.0

        with patch(
            "liquid_cooling_sim.engine.SimulationEngine.run",
            return_value=synthetic_result(),
        ):
            app = AppTest.from_file("app.py", default_timeout=30)
            app.session_state["config_json"] = config.model_dump_json()
            app.run()
            by_label(app.radio, "页面").set_value("六场景动态仿真").run()
            by_label(app.button, "运行所选场景").click().run()

        app.session_state["last_batch_metadata"] = None
        app.run()

        self.assertEqual(app.exception, [])
        self.assertIsNotNone(app.session_state["last_batch"])

    def test_toolbar_cannot_bypass_low_flow_protection_disable_confirmation(
        self,
    ) -> None:
        app = AppTest.from_file("app.py", default_timeout=30).run()
        by_label(app.radio, "页面").set_value("六场景动态仿真").run()
        by_label(app.selectbox, "选择场景").set_value(
            ScenarioId.LOW_FLOW_FREEZE
        ).run()

        toolbar_run = by_label(app.button, "运行仿真")
        risk_confirmation = by_label(
            app.checkbox,
            "我确认本次运行仅用于保护禁用风险分析",
        )

        self.assertEqual(app.exception, [])
        self.assertTrue(toolbar_run.disabled)
        self.assertTrue(by_label(app.button, "运行所选场景").disabled)

        risk_confirmation.set_value(True).run()

        self.assertFalse(by_label(app.button, "运行所选场景").disabled)
        self.assertTrue(by_label(app.button, "运行仿真").disabled)

    def test_risk_confirmation_is_consumed_after_each_batch_start(self) -> None:
        config = default_config()
        config.solver.duration_s = 3.14159
        config.solver.output_period_s = 1.0
        with patch(
            "liquid_cooling_sim.engine.SimulationEngine.run",
            return_value=synthetic_result(),
        ):
            app = AppTest.from_file("app.py", default_timeout=30)
            app.session_state["config_json"] = config.model_dump_json()
            app.run()
            by_label(app.radio, "页面").set_value("六场景动态仿真").run()
            by_label(app.selectbox, "选择场景").set_value(
                ScenarioId.LOW_FLOW_FREEZE
            ).run()
            by_label(
                app.checkbox,
                "我确认本次运行仅用于保护禁用风险分析",
            ).set_value(True).run()
            by_label(app.button, "运行所选场景").click().run()

        self.assertEqual(app.exception, [])
        self.assertFalse(
            by_label(
                app.checkbox,
                "我确认本次运行仅用于保护禁用风险分析",
            ).value
        )
        self.assertTrue(by_label(app.button, "运行所选场景").disabled)

    def test_mismatched_checkpoint_requires_an_explicit_recovery_choice(
        self,
    ) -> None:
        archived_config = default_config()
        archived_config.solver.duration_s = 3.14156
        archived_config.solver.output_period_s = 1.0

        with patch(
            "liquid_cooling_sim.engine.SimulationEngine.run",
            return_value=synthetic_result(),
        ):
            app = AppTest.from_file("app.py", default_timeout=30)
            app.session_state["config_json"] = archived_config.model_dump_json()
            app.run()
            by_label(app.radio, "页面").set_value("六场景动态仿真").run()
            by_label(app.selectbox, "选择场景").set_value(
                ScenarioId.COMPRESSOR_LOCKOUT
            ).run()
            by_label(app.button, "运行所选场景").click().run()

        archived_batch = app.session_state["last_batch"]
        archived_metadata = dict(app.session_state["last_batch_metadata"])
        first_label = next(iter(archived_batch.runs))
        partial_batch = ScenarioBatchResult(
            ScenarioId.COMPRESSOR_LOCKOUT,
            {first_label: archived_batch.runs[first_label]},
            archived_batch.comparison.iloc[:1].copy(),
            {first_label: archived_batch.specs[first_label]},
        )
        app.session_state["_batch_checkpoint"] = {
            "scenario_id": ScenarioId.COMPRESSOR_LOCKOUT.value,
            "config_json": archived_config.model_dump_json(),
            "completed_cases": 1,
            "total_cases": 3,
            "batch": partial_batch,
        }
        app.session_state["_previous_batch_archive"] = {
            "batch": archived_batch,
            "config_json": archived_config.model_dump_json(),
            "metadata": archived_metadata,
        }
        app.session_state["last_batch"] = None
        app.session_state["last_batch_config_json"] = None
        app.session_state["last_batch_metadata"] = {}

        changed_config = archived_config.model_copy(deep=True)
        changed_config.solver.duration_s = 3.14157
        app.session_state["config_json"] = changed_config.model_dump_json()
        app.run()

        button_labels = {item.label for item in app.button}
        self.assertEqual(app.exception, [])
        self.assertTrue(
            any("另一配置或场景" in item.value for item in app.warning)
        )
        self.assertIn("载入未完成批次配置", button_labels)
        self.assertIn("放弃此未完成批次", button_labels)
        self.assertIn(
            "恢复上一次完整结果（保留未完成检查点）",
            button_labels,
        )
        self.assertTrue(by_label(app.button, "运行所选场景").disabled)
        self.assertIn(
            "_batch_checkpoint",
            app.session_state.filtered_state,
        )

        by_label(
            app.button,
            "恢复上一次完整结果（保留未完成检查点）",
        ).click().run()

        self.assertIs(app.session_state["last_batch"], archived_batch)
        self.assertIn(
            "_batch_checkpoint",
            app.session_state.filtered_state,
        )

    def test_corrupt_previous_archive_is_not_restored_over_a_partial_checkpoint(
        self,
    ) -> None:
        config = default_config()
        config.solver.duration_s = 3.14158
        app = AppTest.from_file("app.py", default_timeout=30)
        app.session_state["config_json"] = config.model_dump_json()
        app.session_state["_batch_checkpoint"] = {
            "scenario_id": ScenarioId.STARTUP_COOLDOWN.value,
            "config_json": config.model_dump_json(),
            "completed_cases": 0,
            "total_cases": 1,
            "batch": ScenarioBatchResult(
                ScenarioId.STARTUP_COOLDOWN,
                {},
                pd.DataFrame(),
                {},
            ),
        }
        app.session_state["_previous_batch_archive"] = {
            "batch": ScenarioBatchResult(
                ScenarioId.STARTUP_COOLDOWN,
                {},
                pd.DataFrame(),
                {},
            ),
            "config_json": "{not-valid-json",
            "metadata": {},
        }
        app.session_state["last_batch"] = None
        app.session_state["last_batch_metadata"] = {}
        app.run()
        by_label(app.radio, "页面").set_value("六场景动态仿真").run()

        self.assertEqual(app.exception, [])
        self.assertTrue(
            any("旧完整结果归档损坏" in item.value for item in app.error)
        )
        self.assertNotIn(
            "恢复上一次完整结果（保留未完成检查点）",
            {item.label for item in app.button},
        )
        self.assertIn(
            "_batch_checkpoint",
            app.session_state.filtered_state,
        )
        self.assertIsNone(app.session_state["last_batch"])

    def test_sidebar_result_routes_render_only_the_selected_content_view(self) -> None:
        config = default_config()
        config.solver.duration_s = 2.0
        config.solver.output_period_s = 1.0
        with patch(
            "liquid_cooling_sim.engine.SimulationEngine.run",
            return_value=synthetic_result(model_limit=True),
        ):
            app = AppTest.from_file("app.py", default_timeout=30)
            app.session_state["config_json"] = config.model_dump_json()
            app.run()
            by_label(app.radio, "页面").set_value("六场景动态仿真").run()
            by_label(app.button, "运行所选场景").click().run()

        expected_chart_by_route = {
            "时序曲线": "温度响应",
            "云图总览": "温度状态云图（离散、非空间场）",
            "点位数据": "整机制冷循环连接点温度",
        }
        excluded_titles = {
            "时序曲线": {
                "温度状态云图（离散、非空间场）",
                "整机制冷循环连接点温度",
            },
            "云图总览": {"温度响应", "整机制冷循环连接点温度"},
            "点位数据": {"温度响应", "温度状态云图（离散、非空间场）"},
        }
        original_batch = app.session_state["last_batch"]
        for route, expected_title in expected_chart_by_route.items():
            with self.subTest(route=route):
                by_label(app.button, route).click().run()
                chart_titles = {
                    json.loads(item.proto.spec)["layout"]["title"]["text"]
                    for item in app.get("plotly_chart")
                }
                self.assertEqual(app.exception, [])
                self.assertIn(route, {item.value for item in app.header})
                self.assertIn(expected_title, chart_titles)
                self.assertTrue(excluded_titles[route].isdisjoint(chart_titles))
                self.assertIs(app.session_state["last_batch"], original_batch)

        self.assertIn("冷媒质量流量与节流后干度", chart_titles)
        self.assertEqual(by_label(app.selectbox, "图表参数").value, "temperature")

        by_label(app.button, "事件日志").click().run()
        event_subheaders = {item.value for item in app.subheader}
        self.assertIn("事件日志", {item.value for item in app.header})
        self.assertIn("离散事件时间线", event_subheaders)
        self.assertNotIn("求解器与守恒诊断", event_subheaders)
        self.assertIs(app.session_state["last_batch"], original_batch)

        by_label(app.button, "诊断信息").click().run()
        diagnostic_subheaders = {item.value for item in app.subheader}
        self.assertIn("诊断信息", {item.value for item in app.header})
        self.assertIn("求解器与守恒诊断", diagnostic_subheaders)
        self.assertNotIn("离散事件时间线", diagnostic_subheaders)
        self.assertIs(app.session_state["last_batch"], original_batch)

    def test_analysis_workbench_integrates_comparison_ph_energy_and_protection_views(
        self,
    ) -> None:
        config = default_config()
        config.solver.duration_s = 2.0
        config.solver.output_period_s = 1.0
        with patch(
            "liquid_cooling_sim.engine.SimulationEngine.run",
            return_value=synthetic_result(),
        ):
            app = AppTest.from_file("app.py", default_timeout=30)
            app.session_state["config_json"] = config.model_dump_json()
            app.run()
            by_label(app.radio, "页面").set_value("六场景动态仿真").run()
            by_label(app.selectbox, "选择场景").set_value(
                ScenarioId.PID_COMPARE
            ).run()
            by_label(app.button, "运行所选场景").click().run()
            by_label(app.button, "分析工作台").click().run()

        self.assertEqual(app.exception, [])
        self.assertIn("分析工作台", {item.value for item in app.header})
        specs = [json.loads(item.proto.spec) for item in app.get("plotly_chart")]
        titles = [item["layout"]["title"]["text"] for item in specs]
        self.assertIn("批次工况对比 · 控制节点温度", titles)
        self.assertTrue(any(title.startswith("制冷循环 P-h 轨迹") for title in titles))
        energy_title = next(
            title for title in titles if title.startswith("选定时刻能量流与储热")
        )
        self.assertIn("保护跳机边界裕量", titles)
        self.assertEqual(by_label(app.selectbox, "批次对比变量").value, "control_temperature")
        self.assertEqual(by_label(app.slider, "分析样本序号").value, 2)
        comparison = next(
            item
            for item in specs
            if item["layout"]["title"]["text"] == "批次工况对比 · 控制节点温度"
        )
        self.assertEqual(len(comparison["data"]), 3)
        ph_initial = next(
            item
            for item in specs
            if item["layout"]["title"]["text"].startswith("制冷循环 P-h 轨迹")
        )
        self.assertTrue(any(trace.get("name") == "当前状态点" for trace in ph_initial["data"]))
        energy = next(
            item
            for item in specs
            if item["layout"]["title"]["text"] == energy_title
        )
        self.assertEqual(energy["data"][0]["type"], "sankey")
        self.assertGreater(len(energy["data"][0]["link"]["value"]), 0)
        protection = next(
            item
            for item in specs
            if item["layout"]["title"]["text"] == "保护跳机边界裕量"
        )
        self.assertEqual(protection["data"][0]["type"], "heatmap")

        by_label(app.selectbox, "压力显示单位").set_value("MPa(a)").run()
        by_label(app.selectbox, "比焓显示单位").set_value("Btu/lb").run()
        by_label(app.slider, "分析样本序号").set_value(1).run()

        self.assertEqual(app.exception, [])
        converted = [
            json.loads(item.proto.spec) for item in app.get("plotly_chart")
        ]
        ph = next(
            item
            for item in converted
            if item["layout"]["title"]["text"].startswith("制冷循环 P-h 轨迹")
        )
        self.assertEqual(ph["layout"]["xaxis"]["title"]["text"], "比焓 / Btu·lb⁻¹")
        self.assertEqual(ph["layout"]["yaxis"]["title"]["text"], "绝对压力 / MPa(a)")
        self.assertIn("1 s", ph["layout"]["title"]["text"])

    def test_analysis_workbench_without_a_batch_is_explicit(self) -> None:
        app = AppTest.from_file("app.py", default_timeout=20).run()

        by_label(app.button, "分析工作台").click().run()

        self.assertEqual(app.exception, [])
        self.assertIn("分析工作台", {item.value for item in app.header})
        self.assertTrue(any("尚无仿真结果" in item.value for item in app.info))

    def test_analysis_workbench_degrades_missing_panels_independently(self) -> None:
        complete = synthetic_result()
        config = default_config()
        config.solver.duration_s = 2.0
        config.solver.output_period_s = 1.0
        config.load.rated_power_w = 4234.0
        with patch(
            "liquid_cooling_sim.engine.SimulationEngine.run",
            return_value=complete,
        ):
            app = AppTest.from_file("app.py", default_timeout=30)
            app.session_state["config_json"] = config.model_dump_json()
            app.run()
            by_label(app.radio, "页面").set_value("六场景动态仿真").run()
            by_label(app.button, "运行所选场景").click().run()
        stored_batch = app.session_state["last_batch"]
        stored_result = next(iter(stored_batch.runs.values()))
        stored_result.time_series.drop(
            columns=[
                "compressor_discharge_enthalpy_j_kg",
                "condenser_air_heat_w",
                "freeze_margin_k",
            ],
            inplace=True,
        )
        by_label(app.button, "分析工作台").click().run()

        self.assertEqual(app.exception, [])
        specs = [json.loads(item.proto.spec) for item in app.get("plotly_chart")]
        comparison = next(
            item
            for item in specs
            if item["layout"]["title"]["text"] == "批次工况对比 · 控制节点温度"
        )
        self.assertGreater(len(comparison["data"]), 0)
        ph = next(
            item
            for item in specs
            if item["layout"]["title"]["text"] == "制冷循环 P-h 轨迹"
        )
        self.assertEqual(ph["data"], [])
        self.assertIn("缺少 P1–P4", ph["layout"]["annotations"][0]["text"])
        energy = next(
            item
            for item in specs
            if item["layout"]["title"]["text"] == "选定时刻能量流与储热"
        )
        self.assertEqual(energy["data"], [])
        self.assertIn("缺少分级换热", energy["layout"]["annotations"][0]["text"])
        protection = next(
            item
            for item in specs
            if item["layout"]["title"]["text"] == "保护跳机边界裕量"
        )
        self.assertEqual(protection["data"][0]["type"], "heatmap")
        self.assertEqual(
            protection["data"][0]["y"],
            ["高压", "低压", "低流量"],
        )

    def test_analysis_workbench_missing_time_field_is_an_explicit_error(self) -> None:
        config = default_config()
        config.solver.duration_s = 2.0
        config.solver.output_period_s = 1.0
        config.load.rated_power_w = 4242.0
        with patch(
            "liquid_cooling_sim.engine.SimulationEngine.run",
            return_value=synthetic_result(),
        ):
            app = AppTest.from_file("app.py", default_timeout=30)
            app.session_state["config_json"] = config.model_dump_json()
            app.run()
            by_label(app.radio, "页面").set_value("六场景动态仿真").run()
            by_label(app.button, "运行所选场景").click().run()

        stored_batch = app.session_state["last_batch"]
        stored_result = next(iter(stored_batch.runs.values()))
        stored_result.time_series.drop(columns="time_s", inplace=True)
        by_label(app.button, "分析工作台").click().run()

        self.assertEqual(app.exception, [])
        self.assertTrue(
            any("缺少 time_s 保存字段" in item.value for item in app.error)
        )
        self.assertEqual(app.slider, [])

    def test_analysis_workbench_uses_archived_config_after_form_edits(self) -> None:
        archived = default_config()
        archived.solver.duration_s = 2.0
        archived.solver.output_period_s = 1.0
        archived.load.rated_power_w = 4321.0
        archived.tank.setpoint_k = 293.15
        archived.refrigerant.high_pressure_trip_pa = 2_200_000.0
        result = synthetic_result()
        result.time_series["tank_temperature_k"] = [294.15, 293.15, 292.15]
        result.time_series["high_pressure_pa"] = [2_100_000.0, 2_200_000.0, 2_300_000.0]
        with patch(
            "liquid_cooling_sim.engine.SimulationEngine.run",
            return_value=result,
        ):
            app = AppTest.from_file("app.py", default_timeout=30)
            app.session_state["config_json"] = archived.model_dump_json()
            app.run()
            by_label(app.radio, "页面").set_value("六场景动态仿真").run()
            by_label(app.button, "运行所选场景").click().run()

        current = archived.model_copy(deep=True)
        current.tank.setpoint_k = 300.15
        current.refrigerant.high_pressure_trip_pa = 3_000_000.0
        app.session_state["config_json"] = current.model_dump_json()
        app.run()
        by_label(app.button, "分析工作台").click().run()
        by_label(app.selectbox, "批次对比变量").set_value(
            "temperature_error"
        ).run()

        self.assertEqual(app.exception, [])
        self.assertTrue(any("归档配置" in item.value for item in app.warning))
        specs = [json.loads(item.proto.spec) for item in app.get("plotly_chart")]
        comparison = next(
            item
            for item in specs
            if item["layout"]["title"]["text"] == "批次工况对比 · 控制温度偏差"
        )
        self.assertEqual(comparison["data"][0]["y"], [1.0, 0.0, -1.0])
        protection = next(
            item
            for item in specs
            if item["layout"]["title"]["text"] == "保护跳机边界裕量"
        )
        high_pressure_margin = protection["data"][0]["z"][0]
        self.assertLess(high_pressure_margin[-1], 0.0)

    def test_load_step_comparison_masks_kpis_when_trial_is_invalid(self) -> None:
        config = default_config()
        config.solver.duration_s = 2.0
        with patch(
            "liquid_cooling_sim.engine.SimulationEngine.run",
            return_value=synthetic_result(),
        ):
            app = AppTest.from_file("app.py", default_timeout=30)
            app.session_state["config_json"] = config.model_dump_json()
            app.run()
            by_label(app.radio, "页面").set_value("六场景动态仿真").run()
            by_label(app.selectbox, "选择场景").set_value(
                ScenarioId.LOAD_STEP
            ).run()
            by_label(app.button, "运行所选场景").click().run()

        self.assertEqual(app.exception, [])
        comparison = app.session_state["last_batch"].comparison.iloc[0]
        self.assertEqual(comparison["状态"], "试验无效（不是性能不合格）")
        self.assertFalse(bool(comparison["负载阶跃试验有效"]))
        self.assertTrue(pd.isna(comparison["IAE/(K·s)"]))
        self.assertTrue(pd.isna(comparison["恢复时间/s"]))
        self.assertTrue(pd.isna(comparison["阀门行程"]))

    def test_incomplete_model_limited_result_does_not_claim_endpoint_reached(self) -> None:
        config = default_config()
        config.solver.duration_s = 2.0
        config.load.rated_power_w = 4050.0
        with patch(
            "liquid_cooling_sim.engine.SimulationEngine.run",
            return_value=synthetic_result(model_limit=True, completed=False),
        ):
            app = AppTest.from_file("app.py", default_timeout=30)
            app.session_state["config_json"] = config.model_dump_json()
            app.run()
            by_label(app.radio, "页面").set_value("六场景动态仿真").run()
            by_label(app.button, "运行所选场景").click().run()

        self.assertEqual(app.exception, [])
        self.assertTrue(any("未完成" in item.value for item in app.error))
        limit_messages = [
            item.value for item in app.warning if "模型或物性域限幅" in item.value
        ]
        self.assertTrue(limit_messages)
        self.assertTrue(any("未到达请求终点" in item for item in limit_messages))
        self.assertFalse(any("已到达请求终点，但" in item for item in limit_messages))

    def test_completed_model_limited_result_is_visibly_qualified(self) -> None:
        config = default_config()
        config.solver.duration_s = 2.0
        config.load.rated_power_w = 4100.0
        with patch(
            "liquid_cooling_sim.engine.SimulationEngine.run",
            return_value=synthetic_result(model_limit=True),
        ):
            app = AppTest.from_file("app.py", default_timeout=30)
            app.session_state["config_json"] = config.model_dump_json()
            app.run()
            by_label(app.radio, "页面").set_value("六场景动态仿真").run()
            by_label(app.button, "运行所选场景").click().run()

        self.assertEqual(app.exception, [])
        self.assertTrue(
            any("只可用于定性趋势" in item.value for item in app.warning)
        )
        comparison = app.session_state["last_batch"].comparison.iloc[0]
        self.assertTrue(comparison["模型状态限幅"])
        self.assertEqual(comparison["状态"], "完成（触发模型限幅，仅定性）")

    def test_report_threshold_warning_uses_warning_surface(self) -> None:
        config = default_config()
        config.solver.duration_s = 2.0
        config.load.rated_power_w = 4200.0
        warning_result = synthetic_result()
        warning_result.time_series["flow_m3_s"] = 6.0 / 60_000.0
        warning_result.time_series["flow_l_min"] = 6.0

        with patch("liquid_cooling_sim.engine.SimulationEngine.run", return_value=warning_result):
            app = AppTest.from_file("app.py", default_timeout=30)
            app.session_state["config_json"] = config.model_dump_json()
            app.run()
            by_label(app.radio, "页面").set_value("六场景动态仿真").run()
            by_label(app.button, "运行所选场景").click().run()
            by_label(app.radio, "页面").set_value("解读报告").run()

        self.assertEqual(app.exception, [])
        self.assertTrue(any("预警" in item.value for item in app.warning))

    def test_load_step_report_renders_closed_loop_evidence(self) -> None:
        config = default_config()
        config.solver.duration_s = 2.0
        config.solver.output_period_s = 1.0
        with patch(
            "liquid_cooling_sim.engine.SimulationEngine.run",
            return_value=synthetic_result(),
        ):
            app = AppTest.from_file("app.py", default_timeout=30)
            app.session_state["config_json"] = config.model_dump_json()
            app.run()
            by_label(app.radio, "页面").set_value("六场景动态仿真").run()
            by_label(app.selectbox, "选择场景").set_value(
                ScenarioId.LOAD_STEP
            ).run()
            by_label(app.button, "运行所选场景").click().run()
            by_label(app.radio, "页面").set_value("解读报告").run()

        self.assertEqual(app.exception, [])
        report_chart_specs = [
            json.loads(item.proto.spec) for item in app.get("plotly_chart")
        ]
        report_chart_titles = {
            item["layout"]["title"]["text"] for item in report_chart_specs
        }
        self.assertIn("负载阶跃闭环响应证据", report_chart_titles)

    def test_units_more_clouds_and_report_page_are_integrated(self) -> None:
        config = default_config()
        config.solver.duration_s = 2.0
        config.solver.output_period_s = 1.0
        with patch("liquid_cooling_sim.engine.SimulationEngine.run", return_value=synthetic_result()):
            app = AppTest.from_file("app.py", default_timeout=30)
            app.session_state["config_json"] = config.model_dump_json()
            app.run()
            by_label(app.radio, "页面").set_value("六场景动态仿真").run()
            by_label(app.selectbox, "温度显示单位").set_value("°F").run()
            by_label(app.selectbox, "压力显示单位").set_value("psi(a)").run()
            by_label(app.selectbox, "流量显示单位").set_value("m³/h").run()
            by_label(app.selectbox, "时间显示单位").set_value("min").run()
            by_label(app.selectbox, "比焓显示单位").set_value("Btu/lb").run()
            by_label(app.selectbox, "冷媒密度显示单位").set_value("lb/ft³").run()
            by_label(app.selectbox, "冷媒质量流量显示单位").set_value("kg/h").run()
            by_label(app.button, "运行所选场景").click().run()

        chart_specs = [json.loads(item.proto.spec) for item in app.get("plotly_chart")]
        chart_titles = {item["layout"]["title"]["text"]: item for item in chart_specs}
        self.assertIn("控制与执行器云图（0–100%）", chart_titles)
        self.assertIn("经验固定区段云图（非几何）", chart_titles)
        self.assertEqual(chart_titles["温度响应"]["layout"]["yaxis"]["title"]["text"], "温度 / °F")
        self.assertEqual(chart_titles["制冷剂压力"]["layout"]["yaxis"]["title"]["text"], "压力 / psi(a)")
        self.assertEqual(chart_titles["流量与执行器"]["layout"]["yaxis"]["title"]["text"], "流量 / m³·h⁻¹")
        self.assertIn("整机制冷循环连接点温度", chart_titles)
        self.assertIn("冷媒质量流量与节流后干度", chart_titles)
        cycle_temperature = chart_titles["整机制冷循环连接点温度"]
        primary_temperature = [
            trace
            for trace in cycle_temperature["data"]
            if trace.get("yaxis", "y") == "y"
        ]
        temperature_deltas = [
            trace
            for trace in cycle_temperature["data"]
            if trace.get("yaxis") == "y2"
        ]
        self.assertEqual(len(primary_temperature), 4)
        self.assertEqual(
            [trace["name"] for trace in temperature_deltas],
            ["蒸发器出口过热度", "冷凝器出口过冷度"],
        )
        self.assertEqual(
            cycle_temperature["layout"]["yaxis"]["title"]["text"],
            "温度 / °F",
        )
        self.assertEqual(
            cycle_temperature["layout"]["yaxis2"]["title"]["text"],
            "温差 / ℃",
        )
        self.assertEqual(cycle_temperature["layout"]["yaxis2"]["overlaying"], "y")
        self.assertEqual(cycle_temperature["layout"]["yaxis2"]["side"], "right")
        self.assertEqual(
            chart_titles["冷媒质量流量与节流后干度"]["layout"]["yaxis"]["title"]["text"],
            "冷媒质量流量 / kg·h⁻¹",
        )
        captions = "\n".join(item.value for item in app.caption)
        self.assertIn("重合曲线表示同一零容积连接点", captions)
        self.assertIn("整机模块按 P1–P4 独立热力状态去重", captions)
        self.assertIn("有符号温差，允许为负", captions)

        by_label(app.selectbox, "图表参数").set_value("pressure").run()
        pressure_specs = [json.loads(item.proto.spec) for item in app.get("plotly_chart")]
        pressure_titles = {item["layout"]["title"]["text"]: item for item in pressure_specs}
        self.assertIn("整机制冷循环连接点绝对压力", pressure_titles)
        self.assertEqual(len(pressure_titles["整机制冷循环连接点绝对压力"]["data"]), 2)
        self.assertEqual(
            pressure_titles["整机制冷循环连接点绝对压力"]["layout"]["yaxis"]["title"]["text"],
            "压力 / psi(a)",
        )
        self.assertNotIn(
            "yaxis2",
            pressure_titles["整机制冷循环连接点绝对压力"]["layout"],
        )
        self.assertIn("冷媒质量流量与节流后干度", pressure_titles)

        by_label(app.radio, "查看模块").set_value("component").run()
        by_label(app.selectbox, "单一部件").set_value("eev").run()
        by_label(app.selectbox, "图表参数").set_value("density").run()
        component_specs = [json.loads(item.proto.spec) for item in app.get("plotly_chart")]
        component_titles = {
            item["layout"]["title"]["text"]: item for item in component_specs
        }
        self.assertIn("电子膨胀阀密度时序", component_titles)
        self.assertEqual(len(component_titles["电子膨胀阀密度时序"]["data"]), 2)
        self.assertEqual(
            component_titles["电子膨胀阀密度时序"]["layout"]["yaxis"]["title"]["text"],
            "密度 / lb·ft⁻³",
        )
        self.assertEqual(
            [trace["name"] for trace in component_titles["电子膨胀阀密度时序"]["data"]],
            ["电子膨胀阀阀前", "电子膨胀阀阀后"],
        )
        self.assertIn("冷媒质量流量与节流后干度", component_titles)

        by_label(app.radio, "页面").set_value("解读报告").run()

        self.assertEqual(app.exception, [])
        report_chart_specs = [
            json.loads(item.proto.spec) for item in app.get("plotly_chart")
        ]
        report_chart_titles = {
            item["layout"]["title"]["text"] for item in report_chart_specs
        }
        self.assertIn("整机制冷循环连接点温度", report_chart_titles)
        self.assertIn("整机制冷循环连接点比焓", report_chart_titles)
        self.assertNotIn("制冷循环各点温度", report_chart_titles)
        self.assertNotIn("制冷循环各点比焓", report_chart_titles)
        report_charts_by_title = {
            item["layout"]["title"]["text"]: item for item in report_chart_specs
        }
        report_temperature = report_charts_by_title["整机制冷循环连接点温度"]
        self.assertEqual(
            [
                trace["name"]
                for trace in report_temperature["data"]
                if trace.get("yaxis") == "y2"
            ],
            ["蒸发器出口过热度", "冷凝器出口过冷度"],
        )
        self.assertEqual(
            report_temperature["layout"]["yaxis2"]["title"]["text"],
            "温差 / ℃",
        )
        self.assertNotIn(
            "yaxis2",
            report_charts_by_title["整机制冷循环连接点比焓"]["layout"],
        )
        subheaders = [item.value for item in app.subheader]
        self.assertIn("技术摘要", subheaders)
        self.assertIn("关键发现与证据", subheaders)
        self.assertIn("范围、数据与指标定义", subheaders)
        self.assertIn("限制、不确定性与稳健性", subheaders)
        self.assertTrue(any("Markdown" in item.label for item in app.download_button))
        report_text = "\n".join(item.value for item in app.markdown)
        self.assertIn("Δ°F", report_text)
        self.assertIn("psi(a)", report_text)
        self.assertIn("制冷循环点位状态", report_text)

    def test_result_display_choices_survive_page_navigation(self) -> None:
        config = default_config()
        config.solver.duration_s = 2.0

        with patch("liquid_cooling_sim.engine.SimulationEngine.run", return_value=synthetic_result()):
            app = AppTest.from_file("app.py", default_timeout=30)
            app.session_state["config_json"] = config.model_dump_json()
            app.run()
            by_label(app.radio, "页面").set_value("六场景动态仿真").run()
            by_label(app.selectbox, "选择场景").set_value(ScenarioId.LOAD_STEP).run()
            by_label(app.selectbox, "温度显示单位").set_value("°F").run()
            by_label(app.button, "运行所选场景").click().run()
            by_label(app.radio, "查看模块").set_value("component").run()
            by_label(app.selectbox, "图表参数").set_value("density").run()
            by_label(app.selectbox, "单一部件").set_value("eev").run()

            by_label(app.radio, "页面").set_value("基础参数").run()
            by_label(app.radio, "页面").set_value("六场景动态仿真").run()

        self.assertEqual(app.exception, [])
        self.assertEqual(by_label(app.selectbox, "选择场景").value, ScenarioId.LOAD_STEP)
        self.assertEqual(by_label(app.selectbox, "温度显示单位").value, "°F")
        self.assertEqual(by_label(app.radio, "查看模块").value, "component")
        self.assertEqual(by_label(app.selectbox, "图表参数").value, "density")
        self.assertEqual(by_label(app.selectbox, "单一部件").value, "eev")
        persisted_specs = [json.loads(item.proto.spec) for item in app.get("plotly_chart")]
        persisted_titles = {
            item["layout"]["title"]["text"] for item in persisted_specs
        }
        self.assertIn("电子膨胀阀密度时序", persisted_titles)
        self.assertIn("冷媒质量流量与节流后干度", persisted_titles)

    def test_report_page_without_batch_prompts_to_run(self) -> None:
        app = AppTest.from_file("app.py", default_timeout=20).run()

        by_label(app.radio, "页面").set_value("解读报告").run()

        self.assertEqual(app.exception, [])
        self.assertTrue(any("请先" in item.value for item in app.info))


if __name__ == "__main__":
    unittest.main()
