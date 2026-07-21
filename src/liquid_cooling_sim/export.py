"""Reproducible ZIP export for scenario batches."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from hashlib import sha256
from importlib import metadata
from io import BytesIO
import json
from math import isfinite
import platform
from typing import Any
import unicodedata
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from .config import SimulationConfig
from .engine import build_effective_config
from .presets import match_preset
from .scenarios import ScenarioBatchResult


DISCLAIMER = "未经实测标定，仅用于趋势与控制研究；不作为厂家选型、性能承诺或安全认证依据。"
APPLICATION_DISTRIBUTION = "liquid-cooling-dynamic-sim"
DEPENDENCY_DISTRIBUTIONS = (
    "numpy",
    "pandas",
    "scipy",
    "CoolProp",
    "pydantic",
    "streamlit",
    "plotly",
)
WINDOWS_UNSAFE_FILENAME_CHARACTERS = frozenset('\\/:*?"<>|')


def _json_safe(value: Any) -> Any:
    if is_dataclass(value):
        return _json_safe(asdict(value))
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not isfinite(value):
        return None
    return value


def _json_bytes(value: Any) -> bytes:
    text = json.dumps(
        _json_safe(value),
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )
    return _standard_utf8_bytes(text)


def _standard_utf8_bytes(text: str, *, with_bom: bool = False) -> bytes:
    """Encode standard UTF-8 while spelling surrogate code units as ASCII escapes."""
    surrogate_safe_text = "".join(
        f"\\u{ord(character):04x}" if unicodedata.category(character) == "Cs" else character
        for character in text
    )
    return surrogate_safe_text.encode("utf-8-sig" if with_bom else "utf-8")


def _contains_adjacent_utf16_surrogate_pair(text: str) -> bool:
    return any(
        0xD800 <= ord(high_surrogate) <= 0xDBFF
        and 0xDC00 <= ord(low_surrogate) <= 0xDFFF
        for high_surrogate, low_surrogate in zip(text, text[1:])
    )


def _validate_label_scalar_semantics(batch: ScenarioBatchResult) -> None:
    labels = [
        *(("run label", label) for label in batch.runs),
        *(("spec key", label) for label in batch.specs),
        *(("scenario label", spec.label) for spec in batch.specs.values()),
    ]
    for label_kind, label in labels:
        if _contains_adjacent_utf16_surrogate_pair(label):
            raise ValueError(
                f"{label_kind} contains an adjacent UTF-16 surrogate pair; "
                "use the corresponding Unicode scalar instead"
            )


def _safe_name(label: str) -> str:
    cleaned = "".join(
        "_"
        if character in WINDOWS_UNSAFE_FILENAME_CHARACTERS
        or unicodedata.category(character).startswith("C")
        else character
        for character in label
    ).strip(" .")
    cleaned = cleaned[:80].rstrip(" .")
    return cleaned or "run"


def _run_directory(ordinal: int, label: str) -> str:
    label_identity = label.encode("utf-8", errors="surrogatepass")
    label_digest = sha256(label_identity).hexdigest()[:10]
    return f"runs/{ordinal:03d}-{_safe_name(label)}-{label_digest}"


def _application_metadata() -> dict[str, str]:
    try:
        version = metadata.version(APPLICATION_DISTRIBUTION)
    except metadata.PackageNotFoundError:
        return {
            "distribution": APPLICATION_DISTRIBUTION,
            "version": "unknown",
            "metadata_source": "source_tree",
        }
    return {
        "distribution": APPLICATION_DISTRIBUTION,
        "version": version,
        "metadata_source": "installed_distribution",
    }


def _dependency_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for distribution in DEPENDENCY_DISTRIBUTIONS:
        try:
            versions[distribution] = metadata.version(distribution)
        except metadata.PackageNotFoundError:
            versions[distribution] = "not-installed"
    return versions


def build_result_archive(
    config: SimulationConfig,
    batch: ScenarioBatchResult,
    *,
    batch_metadata: dict[str, str] | None = None,
) -> bytes:
    _validate_label_scalar_semantics(batch)
    artifacts: dict[str, bytes] = {
        "config.json": _json_bytes(config.model_dump(mode="json")),
        "comparison.csv": _standard_utf8_bytes(batch.comparison.to_csv(index=False), with_bom=True),
    }
    run_directories: dict[str, str] = {}
    effective_liquid_topologies: dict[str, dict[str, float | bool]] = {}
    protection_disabled_runs: list[str] = []
    for ordinal, (label, result) in enumerate(batch.runs.items(), start=1):
        prefix = _run_directory(ordinal, label)
        run_directories[label] = prefix
        scenario = batch.specs[label]
        effective_config = build_effective_config(config, scenario)
        effective_liquid_topologies[label] = {
            "tank_in_loop": effective_config.tank.in_loop,
            "active_coolant_volume_m3": effective_config.tank.active_volume_m3,
            "active_coolant_ambient_ua_w_k": (
                effective_config.tank.active_ambient_ua_w_k
            ),
        }
        if not effective_config.protection.enabled:
            protection_disabled_runs.append(label)
        artifacts[f"{prefix}/scenario.json"] = _json_bytes(scenario.model_dump(mode="json"))
        artifacts[f"{prefix}/effective_config.json"] = _json_bytes(effective_config.model_dump(mode="json"))
        artifacts[f"{prefix}/time_series.csv"] = _standard_utf8_bytes(
            result.time_series.to_csv(index=False), with_bom=True
        )
        events = pd.DataFrame([asdict(event) for event in result.events], dtype=object)
        artifacts[f"{prefix}/events.csv"] = _standard_utf8_bytes(events.to_csv(index=False), with_bom=True)
        artifacts[f"{prefix}/summary.json"] = _json_bytes(result.summary)
        artifacts[f"{prefix}/diagnostics.json"] = _json_bytes(result.diagnostics)

    matched_preset = match_preset(config)
    metadata_payload = dict(batch_metadata or {})
    manifest = {
        "schema_version": 2,
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "application": _application_metadata(),
        "python": {
            "implementation": platform.python_implementation(),
            "version": platform.python_version(),
            "platform": platform.platform(),
        },
        "dependencies": _dependency_versions(),
        "scenario_id": batch.scenario_id.value,
        "preset_id": matched_preset.id.value if matched_preset is not None else None,
        "liquid_topology": {
            "tank_in_loop": config.tank.in_loop,
            "active_coolant_volume_m3": config.tank.active_volume_m3,
            "active_coolant_ambient_ua_w_k": config.tank.active_ambient_ua_w_k,
        },
        "effective_liquid_topologies": effective_liquid_topologies,
        "config_sha256": sha256(artifacts["config.json"]).hexdigest(),
        "run_id": metadata_payload.get("run_id"),
        "batch_created_at_utc": metadata_payload.get("created_at_utc"),
        "protection_disabled": bool(protection_disabled_runs),
        "protection_disabled_runs": protection_disabled_runs,
        "runs": list(batch.runs),
        "run_directories": run_directories,
        "resolved_event_times_s": {
            label: result.summary.get("resolved_event_time_s") for label, result in batch.runs.items()
        },
        "disclaimer": DISCLAIMER,
        "artifact_sha256": {name: sha256(payload).hexdigest() for name, payload in artifacts.items()},
    }
    manifest_bytes = _json_bytes(manifest)

    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        for name, payload in artifacts.items():
            archive.writestr(name, payload)
        archive.writestr("manifest.json", manifest_bytes)
    return buffer.getvalue()
