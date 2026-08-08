import unittest

from pydantic import ValidationError

from liquid_cooling_sim.config import ScenarioId, default_config
from liquid_cooling_sim.engine import ScenarioSpec, build_effective_config
from liquid_cooling_sim.presets import PresetId, load_preset
from liquid_cooling_sim.scenarios import ScenarioRunner, build_scenario_specs


class LowFlowLowTemperaturePresetTests(unittest.TestCase):
    def test_known_presets_are_explicit_exportable_charge_overrides(self) -> None:
        cases = (
            (
                PresetId.DEFAULT_R134A_MEG40,
                "low_flow_r134a_low_temperature_v1",
                251.15,
            ),
            (
                PresetId.R410A_MEG40_SYNTHETIC_V1,
                "low_flow_r410a_low_temperature_v1",
                251.65,
            ),
        )
        for preset_id, expected_analysis_id, expected_setpoint_k in cases:
            with self.subTest(preset_id=preset_id):
                config = load_preset(preset_id)
                spec = build_scenario_specs(
                    config,
                    ScenarioId.LOW_FLOW_FREEZE,
                )[0]

                self.assertEqual(spec.refrigerant_charge_override_kg, 0.8)
                self.assertEqual(
                    spec.independent_low_temperature_preset_id,
                    expected_analysis_id,
                )
                self.assertEqual(spec.setpoint_k, expected_setpoint_k)
                self.assertIn("独立低温分析预设", spec.label)
                self.assertIn("非当前整机", spec.label)

                exported = spec.model_dump_json()
                restored = ScenarioSpec.model_validate_json(exported)
                self.assertEqual(restored, spec)

                effective = build_effective_config(config, restored)
                self.assertEqual(effective.refrigerant.charge_kg, 0.8)
                self.assertEqual(effective.tank.setpoint_k, expected_setpoint_k)

    def test_unknown_refrigerant_uses_current_configuration_without_bogus_override(
        self,
    ) -> None:
        config = default_config()
        config.refrigerant.name = "R32"
        config.refrigerant.charge_kg = 0.73
        config.tank.setpoint_k = 281.15

        specs = build_scenario_specs(config, ScenarioId.LOW_FLOW_FREEZE)

        for spec in specs:
            self.assertIsNone(spec.refrigerant_charge_override_kg)
            self.assertIsNone(spec.independent_low_temperature_preset_id)
            self.assertEqual(spec.setpoint_k, config.tank.setpoint_k)
            self.assertIn("当前配置", spec.label)
            effective = build_effective_config(config, spec)
            self.assertEqual(effective.refrigerant.charge_kg, 0.73)

    def test_charge_override_cannot_be_hidden_or_misapplied(self) -> None:
        with self.assertRaises(ValidationError):
            ScenarioSpec(
                id=ScenarioId.LOW_FLOW_FREEZE,
                refrigerant_charge_override_kg=0.8,
            )
        with self.assertRaises(ValidationError):
            ScenarioSpec(
                id=ScenarioId.LOAD_STEP,
                refrigerant_charge_override_kg=0.8,
                independent_low_temperature_preset_id="not_allowed_here",
            )

    def test_r410a_demo_trips_on_low_flow_before_margin_erodes_further(self) -> None:
        config = load_preset(PresetId.R410A_MEG40_SYNTHETIC_V1)
        config.solver.duration_s = 22.0
        config.solver.output_period_s = 1.0

        batch = ScenarioRunner().run(config, ScenarioId.LOW_FLOW_FREEZE)
        protected_label = next(
            label
            for label, spec in batch.specs.items()
            if spec.protection_enabled is True
        )
        unprotected_label = next(
            label
            for label, spec in batch.specs.items()
            if spec.protection_enabled is False
        )
        protected = batch.runs[protected_label]
        unprotected = batch.runs[unprotected_label]

        self.assertTrue(protected.diagnostics.success)
        self.assertTrue(unprotected.diagnostics.success)
        self.assertNotIn(
            "numerical_quality_gate_stop",
            {event.code for result in (protected, unprotected) for event in result.events},
        )
        flow_step_time = next(
            event.time_s
            for event in protected.events
            if event.code == "flow_resistance_step"
        )
        low_flow_trip_time = next(
            event.time_s
            for event in protected.events
            if event.code == "low_flow_trip"
        )
        safety_trip_time = next(
            event.time_s
            for event in protected.events
            if event.code == "safety_trip"
        )
        self.assertLess(flow_step_time, low_flow_trip_time)
        self.assertEqual(low_flow_trip_time, safety_trip_time)
        self.assertFalse(
            any(
                event.code == "freeze_trip" and event.time_s <= safety_trip_time
                for event in protected.events
            )
        )

        protected_margin_k = float(protected.time_series["freeze_margin_k"].min())
        unprotected_margin_k = float(
            unprotected.time_series["freeze_margin_k"].min()
        )
        self.assertGreater(protected_margin_k, 0.0)
        self.assertGreater(unprotected_margin_k, 0.0)
        self.assertLess(unprotected_margin_k, protected_margin_k - 0.2)

        for result in (protected, unprotected):
            self.assertTrue(
                result.summary["independent_low_temperature_analysis_preset"]
            )
            self.assertEqual(
                result.summary["independent_low_temperature_preset_id"],
                "low_flow_r410a_low_temperature_v1",
            )
            self.assertEqual(
                result.summary["scenario_input_refrigerant_charge_kg"],
                1.4,
            )
            self.assertEqual(
                result.summary["scenario_effective_refrigerant_charge_kg"],
                0.8,
            )
            self.assertIn(
                "不是当前整机充注量",
                result.summary[
                    "independent_low_temperature_analysis_disclosure"
                ],
            )
            self.assertIn(
                "independent_low_temperature_analysis_preset_applied",
                [event.code for event in result.events],
            )

        self.assertTrue(
            batch.comparison["independent_low_temperature_analysis_preset"].all()
        )
        self.assertTrue(batch.comparison["charge_override_applied"].all())
        self.assertTrue(
            (
                batch.comparison["analysis_scope"]
                == "independent_low_temperature_not_same_machine_charge"
            ).all()
        )
        self.assertTrue(
            (batch.comparison["scenario_goal_level"] == "within").all()
        )
        self.assertTrue(
            batch.comparison["scenario_goal_status"].str.len().gt(0).all()
        )


if __name__ == "__main__":
    unittest.main()
