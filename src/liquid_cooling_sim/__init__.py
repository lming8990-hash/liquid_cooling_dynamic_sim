"""Public interfaces for the transient liquid-cooling simulator."""

from .config import ScenarioId, SimulationConfig, default_config
from .engine import (
    EventRecord,
    ScenarioSpec,
    SimulationEngine,
    SimulationResult,
    SolverDiagnostics,
)
from .presets import (
    PresetId,
    PresetInfo,
    available_presets,
    load_preset,
    match_preset,
)

__all__ = [
    "EventRecord",
    "PresetId",
    "PresetInfo",
    "ScenarioId",
    "ScenarioSpec",
    "SimulationConfig",
    "SimulationEngine",
    "SimulationResult",
    "SolverDiagnostics",
    "available_presets",
    "default_config",
    "load_preset",
    "match_preset",
]
