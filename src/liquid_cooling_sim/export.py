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

from .config import RefrigerationCycleMode, SimulationConfig
from .engine import build_effective_config
from .presets import match_preset
from .scenarios import ScenarioBatchResult, build_scenario_specs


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


def _cycle_model_boundary(config: SimulationConfig) -> str:
    """Return the interpretation boundary paired with mode/support in exports."""

    support_level = config.cycle.transient_support_level
    if support_level == "full":
        return (
            "完整接入当前集总瞬态求解器；仍不代表真实几何移动边界、"
            "实测容量/COP 标定或安全认证。"
        )
    if support_level == "equivalent":
        return (
            "集总双级瞬态：有限中间控制体守恒质量/能量并积分压力/焓库存，"
            "两级质量流与转速惯性分别计算，停机按高压→中压→低压路径均压；"
            "仍不代表真实中间容器几何、闪蒸罐/EVI、级间管路压降、厂家压缩机地图"
            "或经实测标定的完整双级机组。"
        )
    if support_level == "system_equivalent":
        return (
            "系统级能量守恒等效：液体侧温度/流量、控制/保护及等效 Q/P 趋势可用；"
            "拓扑专属真实压力、循环点位、过热/过冷、局部组分、冷媒库存动态、"
            "真实 COP 与部件选型不可用。"
        )
    if (
        config.cycle.mode == RefrigerationCycleMode.TRANSCRITICAL_CO2
        and config.cycle.transcritical_co2.ejector_enabled
    ):
        return (
            "仅保存 R744 喷射器架构配置；喷射器、接收器库存、引射关系与高侧压力控制"
            "尚未求解，不能生成运行结论。"
        )
    return "仅架构配置；当前无可发布的瞬态运行结论。"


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
    expected_specs = build_scenario_specs(config, batch.scenario_id)
    expected_runs = [spec.label for spec in expected_specs]
    completed_runs = list(batch.runs)
    batch_complete = (
        completed_runs == expected_runs
        and len(batch.comparison) == len(expected_specs)
        and set(batch.specs) == set(completed_runs)
        and all(
            batch.specs[label].model_dump(mode="json")
            == expected_spec.model_dump(mode="json")
            for label, expected_spec in zip(
                completed_runs,
                expected_specs,
                strict=True,
            )
        )
    )
    artifacts: dict[str, bytes] = {
        "config.json": _json_bytes(config.model_dump(mode="json")),
        "comparison.csv": _standard_utf8_bytes(batch.comparison.to_csv(index=False), with_bom=True),
    }
    run_directories: dict[str, str] = {}
    effective_liquid_topologies: dict[str, dict[str, float | bool]] = {}
    effective_cycle_architectures: dict[str, str] = {}
    effective_cycle_support_levels: dict[str, str] = {}
    effective_cycle_model_boundaries: dict[str, str] = {}
    effective_cycle_models: dict[str, dict[str, Any]] = {}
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
        effective_cycle_architectures[label] = effective_config.cycle.mode.value
        effective_cycle_support_levels[label] = (
            effective_config.cycle.transient_support_level
        )
        cycle_boundary = _cycle_model_boundary(effective_config)
        effective_cycle_model_boundaries[label] = cycle_boundary
        cycle_field_prefix = {
            RefrigerationCycleMode.PARALLEL_DUAL_CIRCUIT: "parallel_",
            RefrigerationCycleMode.ECONOMIZED_VAPOR_INJECTION: "evi_",
            RefrigerationCycleMode.CASCADE: "cascade_",
            RefrigerationCycleMode.AUTO_CASCADE: "auto_cascade_",
            RefrigerationCycleMode.TRANSCRITICAL_CO2: "r744_",
        }.get(effective_config.cycle.mode)
        available_result_fields = {
            *(str(key) for key in result.summary),
            *(str(column) for column in result.time_series.columns),
        }
        equivalent_aggregate_metric_fields = sorted(
            field
            for field in available_result_fields
            if not field.startswith("reference_")
            and (
                field
                in {
                    "equivalent_aggregate_states_topology_resolved",
                    "equivalent_aggregate_state_basis",
                }
                or (
                    cycle_field_prefix is not None
                    and field.startswith(cycle_field_prefix)
                    and any(
                        token in field
                        for token in (
                            "equivalent_",
                            "nominal_inventory",
                            "mass_flow_kg_s",
                            "mass_flow_closure",
                        )
                    )
                )
            )
        )
        effective_cycle_models[label] = {
            "mode": effective_config.cycle.mode.value,
            "support_level": effective_config.cycle.transient_support_level,
            "boundary": cycle_boundary,
            "reference_solver_mode": result.summary.get("reference_solver_mode"),
            "property_fluid": result.summary.get("property_fluid"),
            "assumptions": result.summary.get("assumptions"),
            "aggregate_states_topology_resolved": result.summary.get(
                "equivalent_aggregate_states_topology_resolved"
            ),
            "aggregate_state_basis": result.summary.get(
                "equivalent_aggregate_state_basis"
            ),
            "equivalent_aggregate_metric_fields": (
                equivalent_aggregate_metric_fields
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
        "cycle_architecture": config.cycle.mode.value,
        "cycle_transient_support_level": config.cycle.transient_support_level,
        "cycle_model_boundary": _cycle_model_boundary(config),
        "liquid_topology": {
            "tank_in_loop": config.tank.in_loop,
            "active_coolant_volume_m3": config.tank.active_volume_m3,
            "active_coolant_ambient_ua_w_k": config.tank.active_ambient_ua_w_k,
        },
        "effective_liquid_topologies": effective_liquid_topologies,
        "effective_cycle_architectures": effective_cycle_architectures,
        "effective_cycle_support_levels": effective_cycle_support_levels,
        "effective_cycle_model_boundaries": effective_cycle_model_boundaries,
        "effective_cycle_models": effective_cycle_models,
        "config_sha256": sha256(artifacts["config.json"]).hexdigest(),
        "run_id": metadata_payload.get("run_id"),
        "batch_created_at_utc": metadata_payload.get("created_at_utc"),
        "protection_disabled": bool(protection_disabled_runs),
        "protection_disabled_runs": protection_disabled_runs,
        "runs": list(batch.runs),
        "expected_runs": expected_runs,
        "completed_runs": completed_runs,
        "batch_complete": batch_complete,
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
