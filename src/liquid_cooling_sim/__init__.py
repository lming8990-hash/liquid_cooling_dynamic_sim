"""Public interfaces for the transient liquid-cooling simulator."""

from .config import (
    AutoCascadeCycleConfig,
    CascadeCycleConfig,
    EconomizedVaporInjectionConfig,
    MixtureDefinition,
    ParallelDualCircuitConfig,
    RefrigerationCycleConfig,
    RefrigerationCycleMode,
    ScenarioId,
    SimulationConfig,
    TranscriticalCO2CycleConfig,
    TwoStageCompressionConfig,
    default_config,
)
from .engine import (
    EventRecord,
    ScenarioSpec,
    SimulationEngine,
    SimulationResult,
    SolverDiagnostics,
)
from .cycle_runtime import (
    CycleRuntimeProjection,
    SYSTEM_EQUIVALENT_MODES,
    build_cycle_runtime_projection,
    uses_system_equivalent_runtime,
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
    "CycleRuntimeProjection",
    "AutoCascadeCycleConfig",
    "PresetId",
    "PresetInfo",
    "CascadeCycleConfig",
    "EconomizedVaporInjectionConfig",
    "MixtureDefinition",
    "ParallelDualCircuitConfig",
    "RefrigerationCycleConfig",
    "RefrigerationCycleMode",
    "ScenarioId",
    "ScenarioSpec",
    "SimulationConfig",
    "SimulationEngine",
    "SimulationResult",
    "SolverDiagnostics",
    "SYSTEM_EQUIVALENT_MODES",
    "TranscriticalCO2CycleConfig",
    "TwoStageCompressionConfig",
    "available_presets",
    "build_cycle_runtime_projection",
    "default_config",
    "load_preset",
    "match_preset",
    "uses_system_equivalent_runtime",
]
