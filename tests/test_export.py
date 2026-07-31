import hashlib
import io
import json
import platform
from pathlib import PurePosixPath
import unittest
import unicodedata
import zipfile
from dataclasses import replace
from datetime import datetime, timezone
from importlib import metadata
from unittest.mock import patch

import pandas as pd

from liquid_cooling_sim.config import (
    RefrigerationCycleMode,
    ScenarioId,
    default_config,
)
from liquid_cooling_sim.engine import (
    EventRecord,
    ScenarioSpec,
    SimulationResult,
    SolverDiagnostics,
)
from liquid_cooling_sim.export import _run_directory, build_result_archive
from liquid_cooling_sim.scenarios import ScenarioBatchResult, build_scenario_specs
from liquid_cooling_sim.presets import PresetId, load_preset


DEPENDENCY_DISTRIBUTIONS = (
    "numpy",
    "pandas",
    "scipy",
    "CoolProp",
    "pydantic",
    "streamlit",
    "plotly",
)


class ExportTests(unittest.TestCase):
    def _sample_batch(self, *labels: str) -> tuple[ScenarioBatchResult, SimulationResult]:
        diagnostics = SolverDiagnostics(
            success=True,
            message="completed",
            method="BDF",
            fallback_used=False,
            function_evaluations=10,
            runtime_s=0.5,
            mass_drift_fraction=1.0e-6,
            energy_residual_fraction=1.0e-4,
            configured_charge_error_fraction=0.0,
        )
        result = SimulationResult(
            time_series=pd.DataFrame({"time_s": [0.0, 1.0], "tank_temperature_k": [300.0, 299.0]}),
            summary={"first_band_time_s": 1.0, "resolved_event_time_s": 61.5},
            events=[EventRecord(0.0, "normal_start", "info", "start")],
            diagnostics=diagnostics,
        )
        specs = {
            label: ScenarioSpec(
                id=ScenarioId.LOW_FLOW_FREEZE,
                duration_s=123.0,
                setpoint_k=251.15,
                protection_enabled=False,
                label=label,
            )
            for label in labels
        }
        batch = ScenarioBatchResult(
            ScenarioId.LOW_FLOW_FREEZE,
            {label: result for label in labels},
            pd.DataFrame(
                {
                    "case": pd.Series(list(labels), dtype=object),
                    "success": pd.Series([True] * len(labels), dtype=bool),
                }
            ),
            specs,
        )
        return batch, result

    def test_archive_contains_reproducible_config_data_events_and_diagnostics(self) -> None:
        batch, _ = self._sample_batch("保护禁用")
        scenario = batch.specs["保护禁用"]

        archive = build_result_archive(default_config(), batch)

        with zipfile.ZipFile(io.BytesIO(archive)) as package:
            names = set(package.namelist())
            manifest = json.loads(package.read("manifest.json"))
            run_directory = manifest["run_directories"][scenario.label]
            self.assertIn("config.json", names)
            self.assertIn("comparison.csv", names)
            self.assertIn(f"{run_directory}/time_series.csv", names)
            self.assertIn(f"{run_directory}/events.csv", names)
            self.assertIn(f"{run_directory}/diagnostics.json", names)
            self.assertIn(f"{run_directory}/scenario.json", names)
            self.assertIn(f"{run_directory}/effective_config.json", names)
            self.assertIn(f"{run_directory}/summary.json", names)
            config = json.loads(package.read("config.json"))
            self.assertEqual(config["schema_version"], 1)
            self.assertEqual(manifest["preset_id"], "default_r134a_meg40")
            self.assertTrue(manifest["liquid_topology"]["tank_in_loop"])
            self.assertAlmostEqual(
                manifest["liquid_topology"]["active_coolant_volume_m3"],
                0.020,
            )
            archived_scenario = json.loads(package.read(f"{run_directory}/scenario.json"))
            self.assertEqual(archived_scenario, scenario.model_dump(mode="json"))
            self.assertIsNone(archived_scenario["event_time_s"])
            effective = json.loads(package.read(f"{run_directory}/effective_config.json"))
            self.assertEqual(effective["solver"]["duration_s"], 123.0)
            self.assertEqual(effective["tank"]["setpoint_k"], 251.15)
            self.assertFalse(effective["protection"]["enabled"])
            self.assertEqual(
                manifest["resolved_event_times_s"][scenario.label],
                61.5,
            )
            self.assertEqual(
                manifest["disclaimer"],
                "未经实测标定，仅用于趋势与控制研究；不作为厂家选型、性能承诺或安全认证依据。",
            )

    def test_manifest_marks_a_partial_scenario_matrix_as_incomplete(self) -> None:
        config = default_config()
        expected_specs = build_scenario_specs(
            config,
            ScenarioId.COMPRESSOR_LOCKOUT,
        )
        first_spec = expected_specs[0]
        self.assertIsNotNone(first_spec.label)
        label = first_spec.label
        _, result = self._sample_batch("sample")
        partial_batch = ScenarioBatchResult(
            ScenarioId.COMPRESSOR_LOCKOUT,
            {label: result},
            pd.DataFrame({"case": [label], "success": [True]}),
            {label: first_spec},
        )

        archive = build_result_archive(config, partial_batch)

        with zipfile.ZipFile(io.BytesIO(archive)) as package:
            manifest = json.loads(package.read("manifest.json"))

        expected_labels = [spec.label for spec in expected_specs]
        self.assertEqual(manifest["expected_runs"], expected_labels)
        self.assertEqual(manifest["completed_runs"], [label])
        self.assertFalse(manifest["batch_complete"])

    def test_manifest_exposes_direct_loop_topology_and_effective_volume(self) -> None:
        config = default_config()
        config.tank.in_loop = False
        config.tank.direct_loop_volume_m3 = 0.002
        batch, _ = self._sample_batch("direct")
        batch.specs["direct"] = batch.specs["direct"].model_copy(
            update={"tank_volume_multiplier": 2.0}
        )

        archive = build_result_archive(config, batch)

        with zipfile.ZipFile(io.BytesIO(archive)) as package:
            manifest = json.loads(package.read("manifest.json"))

        self.assertFalse(manifest["liquid_topology"]["tank_in_loop"])
        self.assertAlmostEqual(
            manifest["liquid_topology"]["active_coolant_volume_m3"],
            0.002,
        )
        effective = manifest["effective_liquid_topologies"]["direct"]
        self.assertFalse(effective["tank_in_loop"])
        self.assertAlmostEqual(effective["active_coolant_volume_m3"], 0.004)
        self.assertEqual(effective["active_coolant_ambient_ua_w_k"], 0.0)

    def test_manifest_preserves_advanced_cycle_system_equivalent_scope(self) -> None:
        config = default_config()
        config.cycle.mode = RefrigerationCycleMode.CASCADE
        batch, result = self._sample_batch("cascade")
        result.summary.update(
            {
                "reference_solver_mode": "single_stage",
                "property_fluid": "R134a",
                "assumptions": "system-level energy-conserving equivalent",
                "equivalent_aggregate_states_topology_resolved": False,
                "equivalent_aggregate_state_basis": "reference-envelope allocation",
                "cascade_equivalent_total_compressor_power_w": 1200.0,
            }
        )

        archive = build_result_archive(config, batch)

        with zipfile.ZipFile(io.BytesIO(archive)) as package:
            manifest = json.loads(package.read("manifest.json"))

        self.assertEqual(manifest["cycle_architecture"], "cascade")
        self.assertEqual(
            manifest["cycle_transient_support_level"],
            "system_equivalent",
        )
        self.assertEqual(
            manifest["effective_cycle_support_levels"]["cascade"],
            "system_equivalent",
        )
        self.assertIn("系统级能量守恒等效", manifest["cycle_model_boundary"])
        self.assertIn(
            "真实压力",
            manifest["effective_cycle_model_boundaries"]["cascade"],
        )
        effective = manifest["effective_cycle_models"]["cascade"]
        self.assertEqual(
            effective,
            {
                "mode": "cascade",
                "support_level": "system_equivalent",
                "boundary": manifest["cycle_model_boundary"],
                "reference_solver_mode": "single_stage",
                "property_fluid": "R134a",
                "assumptions": "system-level energy-conserving equivalent",
                "aggregate_states_topology_resolved": False,
                "aggregate_state_basis": "reference-envelope allocation",
                "equivalent_aggregate_metric_fields": [
                    "cascade_equivalent_total_compressor_power_w",
                    "equivalent_aggregate_state_basis",
                    "equivalent_aggregate_states_topology_resolved",
                ],
            },
        )

    def test_manifest_describes_current_finite_inventory_two_stage_boundary(self) -> None:
        config = default_config()
        config.cycle.mode = RefrigerationCycleMode.TWO_STAGE_COMPRESSION
        batch, _ = self._sample_batch("two-stage")

        archive = build_result_archive(config, batch)

        with zipfile.ZipFile(io.BytesIO(archive)) as package:
            manifest = json.loads(package.read("manifest.json"))

        boundary = manifest["cycle_model_boundary"]
        self.assertEqual(manifest["cycle_transient_support_level"], "equivalent")
        self.assertIn("有限中间控制体", boundary)
        self.assertIn("质量/能量", boundary)
        self.assertIn("两级质量流与转速惯性分别计算", boundary)
        self.assertIn("高压→中压→低压", boundary)
        self.assertIn("厂家压缩机地图", boundary)
        self.assertNotIn("零容积代数代理", boundary)

    def test_manifest_records_export_environment_and_installed_versions(self) -> None:
        batch, _ = self._sample_batch("metadata")

        archive = build_result_archive(default_config(), batch)

        with zipfile.ZipFile(io.BytesIO(archive)) as package:
            manifest = json.loads(package.read("manifest.json"))

        self.assertEqual(manifest["schema_version"], 2)
        created_at = datetime.fromisoformat(manifest["created_at_utc"].replace("Z", "+00:00"))
        self.assertEqual(created_at.utcoffset(), timezone.utc.utcoffset(created_at))
        self.assertEqual(
            manifest["application"],
            {
                "distribution": "liquid-cooling-dynamic-sim",
                "version": metadata.version("liquid-cooling-dynamic-sim"),
                "metadata_source": "installed_distribution",
            },
        )
        self.assertEqual(
            manifest["python"],
            {
                "implementation": platform.python_implementation(),
                "version": platform.python_version(),
                "platform": platform.platform(),
            },
        )
        self.assertEqual(
            manifest["dependencies"],
            {name: metadata.version(name) for name in DEPENDENCY_DISTRIBUTIONS},
        )

    def test_time_series_export_keeps_cycle_points_in_raw_si_units(self) -> None:
        batch, result = self._sample_batch("cycle-points")
        frame = result.time_series.copy()
        states = {
            "compressor_suction": (278.15, 300_000.0, 400_000.0, 14.0),
            "compressor_discharge": (340.15, 1_200_000.0, 440_000.0, 42.0),
            "condenser_inlet": (340.15, 1_200_000.0, 440_000.0, 42.0),
            "condenser_outlet": (310.15, 1_200_000.0, 250_000.0, 1100.0),
            "evaporator_inlet": (270.15, 300_000.0, 250_000.0, 55.0),
            "evaporator_outlet": (278.15, 300_000.0, 400_000.0, 14.0),
            "eev_inlet": (310.15, 1_200_000.0, 250_000.0, 1100.0),
            "eev_outlet": (270.15, 300_000.0, 250_000.0, 55.0),
        }
        for prefix, (temperature, pressure, enthalpy, density) in states.items():
            frame[f"{prefix}_temperature_k"] = [temperature, temperature + 1.0]
            frame[f"{prefix}_pressure_pa"] = [pressure, pressure + 1000.0]
            frame[f"{prefix}_enthalpy_j_kg"] = [enthalpy, enthalpy + 100.0]
            frame[f"{prefix}_density_kg_m3"] = [density, density + 0.1]
        cycle_result = replace(result, time_series=frame)
        batch = replace(batch, runs={"cycle-points": cycle_result})

        archive = build_result_archive(default_config(), batch)

        with zipfile.ZipFile(io.BytesIO(archive)) as package:
            manifest = json.loads(package.read("manifest.json"))
            directory = manifest["run_directories"]["cycle-points"]
            exported = pd.read_csv(
                io.BytesIO(package.read(f"{directory}/time_series.csv")),
                encoding="utf-8-sig",
            )
        cycle_columns = [
            f"{prefix}_{suffix}"
            for prefix in states
            for suffix in (
                "temperature_k",
                "pressure_pa",
                "enthalpy_j_kg",
                "density_kg_m3",
            )
        ]
        self.assertTrue(set(cycle_columns).issubset(exported.columns))
        pd.testing.assert_frame_equal(
            exported[cycle_columns],
            frame[cycle_columns],
            check_dtype=False,
        )
        self.assertFalse(any("°C" in column or "°F" in column for column in exported))

    def test_manifest_identifies_exact_r410a_preset(self) -> None:
        batch, _ = self._sample_batch("r410a")

        archive = build_result_archive(
            load_preset(PresetId.R410A_MEG40_SYNTHETIC_V1),
            batch,
        )

        with zipfile.ZipFile(io.BytesIO(archive)) as package:
            manifest = json.loads(package.read("manifest.json"))
        self.assertEqual(manifest["preset_id"], "r410a_meg40_synthetic_v1")

    def test_manifest_hashes_exact_bytes_of_every_non_manifest_artifact(self) -> None:
        batch, _ = self._sample_batch("hash-check")

        archive = build_result_archive(default_config(), batch)

        with zipfile.ZipFile(io.BytesIO(archive)) as package:
            manifest = json.loads(package.read("manifest.json"))
            artifact_names = [name for name in package.namelist() if name != "manifest.json"]
            self.assertEqual(len(package.namelist()), len(set(package.namelist())))
            self.assertEqual(set(manifest["artifact_sha256"]), set(artifact_names))
            for name in artifact_names:
                self.assertEqual(
                    manifest["artifact_sha256"][name],
                    hashlib.sha256(package.read(name)).hexdigest(),
                )

    def test_unsafe_unicode_and_sanitization_collisions_get_safe_unique_directories(self) -> None:
        labels = (
            "case/a",
            "case:a",
            "del\u007fname",
            "c1\u0085name",
            "bidi\u202ename",
            "../../..\\escape",
            'punctuation/:*?"<>|name',
            "超长可读标签" * 30,
        )
        batch, _ = self._sample_batch(*labels)

        first_archive = build_result_archive(default_config(), batch)
        second_archive = build_result_archive(default_config(), batch)

        with zipfile.ZipFile(io.BytesIO(first_archive)) as first_package:
            first_manifest = json.loads(first_package.read("manifest.json"))
            names = first_package.namelist()
        with zipfile.ZipFile(io.BytesIO(second_archive)) as second_package:
            second_manifest = json.loads(second_package.read("manifest.json"))

        self.assertEqual(first_manifest["runs"], list(labels))
        self.assertEqual(set(first_manifest["run_directories"]), set(labels))
        directories = [first_manifest["run_directories"][label] for label in labels]
        self.assertEqual(len(directories), len(set(directories)))
        self.assertEqual(first_manifest["run_directories"], second_manifest["run_directories"])
        self.assertEqual(len(names), len(set(names)))
        artifact_names = [name for name in names if name != "manifest.json"]
        self.assertEqual(set(first_manifest["artifact_sha256"]), set(artifact_names))
        with zipfile.ZipFile(io.BytesIO(first_archive)) as package:
            for name in artifact_names:
                self.assertEqual(
                    first_manifest["artifact_sha256"][name],
                    hashlib.sha256(package.read(name)).hexdigest(),
                )
        for label, directory in first_manifest["run_directories"].items():
            path = PurePosixPath(directory)
            self.assertFalse(path.is_absolute())
            self.assertEqual(path.parts[0], "runs")
            self.assertEqual(len(path.parts), 2)
            self.assertNotIn("..", path.parts)
            self.assertFalse(
                any(unicodedata.category(character).startswith("C") for part in path.parts for character in part)
            )
            self.assertFalse(any(character in '\\:*?"<>|' for character in path.name))
            self.assertLessEqual(len(path.name), 95)
            self.assertIn(hashlib.sha256(label.encode("utf-8")).hexdigest()[:10], path.name)
            self.assertTrue(any(name.startswith(f"{directory}/") for name in names))

    def test_surrogate_label_round_trips_in_standard_utf8_and_has_unambiguous_hash(self) -> None:
        surrogate_label = "surrogate-\ud800"
        literal_escape_label = r"surrogate-\ud800"
        labels = (
            surrogate_label,
            literal_escape_label,
            "control-\u007f",
            "format-\u202e",
            "private-use-\ue000",
            "unassigned-\u0378",
        )
        self.assertEqual(
            [unicodedata.category(label[-1]) for label in labels[2:]],
            ["Cc", "Cf", "Co", "Cn"],
        )
        batch, _ = self._sample_batch(*labels)

        archive = build_result_archive(default_config(), batch)

        with zipfile.ZipFile(io.BytesIO(archive)) as package:
            names = package.namelist()
            manifest_bytes = package.read("manifest.json")
            manifest = json.loads(manifest_bytes.decode("utf-8"))
            artifact_names = [name for name in names if name != "manifest.json"]

            self.assertEqual(manifest["runs"], list(labels))
            self.assertEqual(set(manifest["run_directories"]), set(labels))
            self.assertNotEqual(
                manifest["run_directories"][surrogate_label],
                manifest["run_directories"][literal_escape_label],
            )
            surrogate_digest = hashlib.sha256(
                surrogate_label.encode("utf-8", errors="surrogatepass")
            ).hexdigest()[:10]
            literal_digest = hashlib.sha256(
                literal_escape_label.encode("utf-8", errors="surrogatepass")
            ).hexdigest()[:10]
            self.assertNotEqual(surrogate_digest, literal_digest)
            self.assertIn(surrogate_digest, manifest["run_directories"][surrogate_label])
            self.assertIn(literal_digest, manifest["run_directories"][literal_escape_label])

            self.assertEqual(len(names), len(set(names)))
            self.assertEqual(set(manifest["artifact_sha256"]), set(artifact_names))
            for name in artifact_names:
                self.assertEqual(
                    manifest["artifact_sha256"][name],
                    hashlib.sha256(package.read(name)).hexdigest(),
                )
            for name in names:
                path = PurePosixPath(name)
                self.assertFalse(path.is_absolute())
                self.assertNotIn("..", path.parts)
                self.assertFalse(
                    any(
                        unicodedata.category(character).startswith("C")
                        for part in path.parts
                        for character in part
                    )
                )
                if name.endswith(".json"):
                    json.loads(package.read(name).decode("utf-8"))

            for label, directory in manifest["run_directories"].items():
                scenario = json.loads(package.read(f"{directory}/scenario.json").decode("utf-8"))
                self.assertEqual(scenario["label"], label)
            comparison_text = package.read("comparison.csv").decode("utf-8-sig")
            self.assertEqual(len(comparison_text.splitlines()), len(labels) + 1)

    def test_surrogate_label_directory_hash_differs_from_literal_escape_text(self) -> None:
        surrogate_label = "surrogate-\ud800"
        literal_escape_label = r"surrogate-\ud800"

        surrogate_directory = _run_directory(1, surrogate_label)
        literal_directory = _run_directory(1, literal_escape_label)

        self.assertNotEqual(surrogate_directory, literal_directory)
        self.assertIn(
            hashlib.sha256(surrogate_label.encode("utf-8", errors="surrogatepass")).hexdigest()[:10],
            surrogate_directory,
        )
        self.assertIn(
            hashlib.sha256(literal_escape_label.encode("utf-8", errors="surrogatepass")).hexdigest()[:10],
            literal_directory,
        )

    def test_isolated_surrogate_in_event_message_exports_as_strict_utf8_csv(self) -> None:
        batch, result = self._sample_batch("event-surrogate")
        result = replace(
            result,
            events=[EventRecord(0.0, "diagnostic", "warning", "isolated-\ud800-message")],
        )
        batch = replace(batch, runs={"event-surrogate": result})

        archive = build_result_archive(default_config(), batch)

        with zipfile.ZipFile(io.BytesIO(archive)) as package:
            manifest = json.loads(package.read("manifest.json").decode("utf-8"))
            directory = manifest["run_directories"]["event-surrogate"]
            event_bytes = package.read(f"{directory}/events.csv")
            event_text = event_bytes.decode("utf-8-sig", errors="strict")
            self.assertIn(r"isolated-\ud800-message", event_text)
            self.assertNotIn(b"\xed\xa0\x80", event_bytes)

    def test_adjacent_utf16_surrogate_pair_label_is_rejected_before_zip_creation(self) -> None:
        paired_surrogate_label = "emoji-\ud83d\ude00"
        batch, _ = self._sample_batch(paired_surrogate_label)

        with patch("liquid_cooling_sim.export.ZipFile") as zip_file:
            with self.assertRaisesRegex(
                ValueError,
                "adjacent UTF-16 surrogate pair.*Unicode scalar",
            ):
                build_result_archive(default_config(), batch)

        zip_file.assert_not_called()

    def test_paired_surrogate_and_corresponding_scalar_labels_are_explicitly_rejected(self) -> None:
        paired_surrogate_label = "emoji-\ud83d\ude00"
        scalar_label = "emoji-\U0001f600"
        self.assertNotEqual(paired_surrogate_label, scalar_label)
        batch, _ = self._sample_batch(paired_surrogate_label, scalar_label)

        with self.assertRaisesRegex(
            ValueError,
            "adjacent UTF-16 surrogate pair.*Unicode scalar",
        ):
            build_result_archive(default_config(), batch)


if __name__ == "__main__":
    unittest.main()
