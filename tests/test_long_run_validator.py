from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import unittest

from liquid_cooling_sim import (
    EventRecord,
    PresetId,
    ScenarioId,
    ScenarioSpec,
    SimulationEngine,
    load_preset,
)
from scripts.validate_long_run import PRECISION_SETTINGS, evaluate_result


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class LongRunValidatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_preset(PresetId.R410A_MEG40_SYNTHETIC_V1)
        cls.config.solver.duration_s = 5.0
        cls.config.solver.output_period_s = 1.0
        cls.result = SimulationEngine().run(
            cls.config,
            ScenarioSpec(
                id=ScenarioId.STARTUP_COOLDOWN,
                duration_s=5.0,
                label="validator unit fixture",
            ),
        )
        if not cls.result.diagnostics.success:
            raise AssertionError(cls.result.diagnostics.message)

    def evaluate(self, **overrides):
        values = {
            "requested_duration_s": 5.0,
            "wall_s": 1.0,
            "wall_limit_s": None,
            "require_goal": True,
        }
        values.update(overrides)
        return evaluate_result(self.result, self.config, **values)

    def test_unmet_startup_goal_does_not_disguise_numerical_pass(self) -> None:
        strict = self.evaluate()
        diagnostic_only = self.evaluate(require_goal=False)

        self.assertFalse(self.result.summary["analytic_steady_hold_used"])
        self.assertEqual(self.result.summary["analytic_steady_hold_duration_s"], 0.0)
        self.assertTrue(strict["numerical_conservation_passed"])
        self.assertFalse(strict["startup_goal_passed"])
        self.assertIsNone(strict["performance_passed"])
        self.assertFalse(strict["overall_passed"])
        self.assertTrue(diagnostic_only["overall_passed"])
        json.dumps(diagnostic_only, allow_nan=False)

    def test_wall_time_gate_is_independent_from_conservation(self) -> None:
        payload = self.evaluate(wall_limit_s=0.5, require_goal=False)

        self.assertTrue(payload["numerical_conservation_passed"])
        self.assertFalse(payload["performance_passed"])
        self.assertFalse(payload["overall_passed"])

    def test_trip_or_model_limit_invalidates_numerical_acceptance(self) -> None:
        limited = replace(
            self.result,
            events=[
                *self.result.events,
                EventRecord(
                    4.0,
                    "condenser_subcool_model_limit",
                    "warning",
                    "test-only injected model limit",
                ),
            ],
        )

        payload = evaluate_result(
            limited,
            self.config,
            requested_duration_s=5.0,
            wall_s=1.0,
            wall_limit_s=None,
            require_goal=False,
        )

        self.assertFalse(
            payload["checks"]["numerical_and_physical"][
                "no_trip_or_model_limit"
            ]
        )
        self.assertFalse(payload["numerical_conservation_passed"])

    def test_sustained_cycle_contradiction_is_an_independent_acceptance_gate(self) -> None:
        frame = self.result.time_series.copy()
        frame["time_s"] = frame["time_s"] * 3.0
        active = frame["compressor_path_active"].astype(bool)
        frame.loc[active, "condenser_outlet_temperature_k"] = (
            self.config.ambient_temperature_k - 1.0
        )
        frame.loc[active, "superheat_k"] = 1.0
        contradictory = replace(self.result, time_series=frame)

        payload = evaluate_result(
            contradictory,
            self.config,
            requested_duration_s=15.0,
            wall_s=1.0,
            wall_limit_s=None,
            require_goal=False,
        )

        self.assertTrue(payload["physical_plausibility_required"])
        self.assertFalse(payload["physical_plausibility_passed"])
        self.assertFalse(
            payload["checks"]["physical_plausibility"]
            ["sustained_cycle_plausibility"]
        )
        self.assertFalse(payload["overall_passed"])

    def test_precision_profiles_match_the_application_contract(self) -> None:
        self.assertEqual(PRECISION_SETTINGS["standard"], (1.0e-5, 1.0e-7, 2.0))
        self.assertEqual(PRECISION_SETTINGS["high"], (3.0e-7, 3.0e-9, 1.0))

    def test_windows_powershell_wrapper_is_ascii_compatible(self) -> None:
        raw = (PROJECT_ROOT / "run_long_run_acceptance.ps1").read_bytes()
        decoded = raw.decode("ascii")
        self.assertIn("Start-Job", decoded)
        self.assertIn("hard_timeout", decoded)
        self.assertIn("[System.IO.Path]::IsPathRooted", decoded)
        self.assertIn('elseif ($TimeoutSeconds -gt 0)', decoded)


if __name__ == "__main__":
    unittest.main()
