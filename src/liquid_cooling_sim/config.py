"""Validated configuration models. Internal units are SI."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        allow_inf_nan=False,
    )


class ScenarioId(StrEnum):
    STARTUP_COOLDOWN = "startup_cooldown"
    LOAD_STEP = "load_step"
    TANK_SWEEP = "tank_sweep"
    COMPRESSOR_LOCKOUT = "compressor_lockout"
    PID_COMPARE = "pid_compare"
    LOW_FLOW_FREEZE = "low_flow_freeze"


class RefrigerationCycleMode(StrEnum):
    """Supported refrigeration-cycle architectures.

    ``single_stage`` is the original fully coupled moving-boundary model.
    ``two_stage_compression`` adds a finite conserved interstage inventory to
    the low/high-side inventories and resolves separate stage flows and speed
    inertia.  The five additional architectures use an explicitly labelled
    system-level equivalent reference solve; their topology-specific refrigerant
    inventories, pressures, and cycle points are not resolved.
    """

    SINGLE_STAGE = "single_stage"
    PARALLEL_DUAL_CIRCUIT = "parallel_dual_circuit"
    TWO_STAGE_COMPRESSION = "two_stage_compression"
    ECONOMIZED_VAPOR_INJECTION = "economized_vapor_injection"
    CASCADE = "cascade"
    AUTO_CASCADE = "auto_cascade"
    TRANSCRITICAL_CO2 = "transcritical_co2"


class TwoStageCompressionConfig(StrictModel):
    """Lumped two-stage compression and finite interstage inventory parameters."""

    intermediate_pressure_ratio: float = Field(default=1.0, ge=0.60, le=1.60)
    intercooler_effectiveness: float = Field(default=0.85, ge=0.0, le=1.0)
    intercooler_approach_k: float = Field(default=5.0, gt=0.1, le=60.0)
    high_stage_displacement_ratio: float = Field(default=0.65, gt=0.05, le=3.0)
    low_stage_efficiency_multiplier: float = Field(default=1.0, gt=0.50, le=1.30)
    high_stage_efficiency_multiplier: float = Field(default=1.0, gt=0.50, le=1.30)
    intermediate_volume_m3: float = Field(default=5.0e-4, gt=1.0e-6, le=0.05)
    high_to_intermediate_equalization_conductance_kg_s_pa: float = Field(
        default=4.0e-9,
        ge=0.0,
        le=1.0e-5,
    )
    intermediate_to_low_equalization_conductance_kg_s_pa: float = Field(
        default=4.0e-9,
        ge=0.0,
        le=1.0e-5,
    )
    intermediate_pressure_control_gain: float = Field(
        default=0.35,
        ge=0.0,
        le=5.0,
    )
    low_stage_speed_ramp_s: float = Field(default=8.0, gt=0.0, le=300.0)
    high_stage_speed_ramp_s: float = Field(default=8.0, gt=0.0, le=300.0)


class CascadeCycleConfig(StrictModel):
    """Inputs and aggregate charges for system-equivalent cascade operation.

    The current runtime does not solve independent LT/HT refrigerant states or
    a finite-capacity cascade heat-exchanger wall.
    """

    low_stage_refrigerant_name: str = Field(default="R23", min_length=1)
    high_stage_refrigerant_name: str = Field(default="R134a", min_length=1)
    cascade_interface_temperature_k: float = Field(
        default=273.15,
        gt=180.0,
        lt=360.0,
    )
    cascade_approach_k: float = Field(default=5.0, gt=0.1, le=40.0)
    low_stage_charge_kg: float = Field(default=1.0, gt=0.0)
    high_stage_charge_kg: float = Field(default=1.0, gt=0.0)

    @model_validator(mode="after")
    def normalized_refrigerant_name(self) -> "CascadeCycleConfig":
        if not self.low_stage_refrigerant_name.strip():
            raise ValueError("cascade low-stage refrigerant name must not be blank")
        if not self.high_stage_refrigerant_name.strip():
            raise ValueError("cascade high-stage refrigerant name must not be blank")
        return self


class MixtureDefinition(StrictModel):
    """Overall feed composition for system-equivalent auto-cascade accounting.

    Fractions are mass based and remain aggregate conservation data only.  They
    are not applied as a fixed composition to every local inventory because a
    real phase separator creates different local compositions.
    """

    components: tuple[str, ...] = ("R134a", "R23")
    overall_mass_fractions: tuple[float, ...] = (0.55, 0.45)
    basis: Literal["mass"] = "mass"
    model: Literal["compositional"] = "compositional"

    @model_validator(mode="after")
    def validate_composition(self) -> "MixtureDefinition":
        if len(self.components) != 2:
            raise ValueError(
                "self-cascade schema v1 requires exactly two components"
            )
        normalized = tuple(component.strip() for component in self.components)
        if any(not component for component in normalized):
            raise ValueError("self-cascade component names must not be blank")
        if len({component.upper() for component in normalized}) != len(normalized):
            raise ValueError("self-cascade component names must be unique")
        if len(self.overall_mass_fractions) != len(normalized):
            raise ValueError("self-cascade components and mass fractions must align")
        if any(fraction <= 0.0 or fraction >= 1.0 for fraction in self.overall_mass_fractions):
            raise ValueError("self-cascade mass fractions must lie strictly between 0 and 1")
        if abs(sum(self.overall_mass_fractions) - 1.0) > 1.0e-9:
            raise ValueError("self-cascade mass fractions must sum to 1")
        object.__setattr__(self, "components", normalized)
        return self


class AutoCascadeCycleConfig(StrictModel):
    """Inputs for system-equivalent auto-cascade aggregate accounting.

    Local phase compositions, separator inventory, and internal branches remain
    outside the current solver state vector.
    """

    mixture: MixtureDefinition = Field(default_factory=MixtureDefinition)
    fixed_composition_reference_name: str | None = None
    total_charge_kg: float = Field(default=1.2, gt=0.0)
    phase_separator_volume_m3: float = Field(default=0.002, gt=0.0)
    phase_separator_efficiency: float = Field(default=0.90, ge=0.0, le=1.0)
    internal_hx_ua_w_k: float = Field(default=800.0, gt=0.0)
    internal_hx_wall_capacity_j_k: float = Field(default=12_000.0, gt=0.0)

    @model_validator(mode="after")
    def normalize_reference_name(self) -> "AutoCascadeCycleConfig":
        if self.fixed_composition_reference_name is None:
            return self
        normalized = self.fixed_composition_reference_name.strip().upper()
        if not normalized:
            raise ValueError(
                "self-cascade fixed-composition reference name must not be blank"
            )
        object.__setattr__(self, "fixed_composition_reference_name", normalized)
        return self


class EconomizedVaporInjectionConfig(StrictModel):
    """Inputs for system-equivalent vapor-injection mass-flow accounting.

    The nominal injection split is algebraic; flash-tank inventory and
    injection-port enthalpy dynamics are not topology-resolved.
    """

    intermediate_pressure_ratio: float = Field(default=1.0, ge=0.60, le=1.60)
    nominal_injection_fraction: float = Field(default=0.15, ge=0.0, le=0.60)
    flash_tank_volume_m3: float = Field(default=0.0015, gt=0.0)
    economizer_ua_w_k: float = Field(default=500.0, gt=0.0)


class ParallelDualCircuitConfig(StrictModel):
    """Inputs and constant charges for system-equivalent parallel circuits.

    Independent pressure inventories and shared heat-exchanger coupling are not
    topology-resolved by the current runtime.
    """

    circuit_count: Literal[2] = 2
    lead_lag_rotation_s: float = Field(default=3600.0, ge=0.0)
    per_circuit_charge_kg: float = Field(default=0.8, gt=0.0)

    @model_validator(mode="before")
    @classmethod
    def require_exactly_two_circuits(cls, data: Any) -> Any:
        if isinstance(data, dict):
            circuit_count = data.get("circuit_count", 2)
            if circuit_count not in (2, "2"):
                raise ValueError(
                    "parallel_dual_circuit is explicitly a two-circuit "
                    "architecture; schema_version=1 requires circuit_count=2. "
                    "Legacy JSON values 3 or 4 must be migrated to a future "
                    "multi-circuit architecture instead of being loaded here."
                )
        return data


class TranscriticalCO2CycleConfig(StrictModel):
    """R744 study inputs around a subcritical system-equivalent reference.

    The current runtime does not solve a transcritical gas cooler or optimized
    high-side pressure.  Enabling the ejector still requires a dedicated solver
    and is explicitly refused.
    """

    high_side_pressure_setpoint_pa: float = Field(
        default=9_000_000.0,
        gt=7_377_300.0,
        le=15_000_000.0,
    )
    gas_cooler_outlet_approach_k: float = Field(default=5.0, gt=0.1, le=40.0)
    receiver_volume_m3: float = Field(default=0.002, gt=0.0)
    ejector_enabled: bool = False


class RefrigerationCycleConfig(StrictModel):
    """Select the refrigeration architecture without changing the public API."""

    mode: RefrigerationCycleMode = RefrigerationCycleMode.SINGLE_STAGE
    two_stage: TwoStageCompressionConfig = Field(
        default_factory=TwoStageCompressionConfig
    )
    cascade: CascadeCycleConfig = Field(default_factory=CascadeCycleConfig)
    auto_cascade: AutoCascadeCycleConfig = Field(
        default_factory=AutoCascadeCycleConfig
    )
    economized_vapor_injection: EconomizedVaporInjectionConfig = Field(
        default_factory=EconomizedVaporInjectionConfig
    )
    parallel_dual_circuit: ParallelDualCircuitConfig = Field(
        default_factory=ParallelDualCircuitConfig
    )
    transcritical_co2: TranscriticalCO2CycleConfig = Field(
        default_factory=TranscriticalCO2CycleConfig
    )

    @property
    def transient_support_level(self) -> str:
        if self.mode == RefrigerationCycleMode.SINGLE_STAGE:
            return "full"
        if self.mode == RefrigerationCycleMode.TWO_STAGE_COMPRESSION:
            return "equivalent"
        if (
            self.mode == RefrigerationCycleMode.TRANSCRITICAL_CO2
            and self.transcritical_co2.ejector_enabled
        ):
            return "architecture_only"
        return "system_equivalent"

    @property
    def can_run_transient(self) -> bool:
        return not (
            self.mode == RefrigerationCycleMode.TRANSCRITICAL_CO2
            and self.transcritical_co2.ejector_enabled
        )


class CoolantConfig(StrictModel):
    name: str = "INCOMP::MEG[0.40]"
    freeze_point_k: float = Field(default=249.15, gt=150.0, lt=350.0)
    reference_pressure_pa: float = Field(default=200_000.0, gt=0.0)
    fallback_density_kg_m3: float = Field(default=1050.0, gt=0.0)
    fallback_cp_j_kg_k: float = Field(default=3600.0, gt=0.0)


class RefrigerantConfig(StrictModel):
    name: str = "R134a"
    charge_kg: float = Field(default=1.2, gt=0.0)
    low_line_volume_m3: float = Field(default=0.0010, gt=0.0)
    high_line_volume_m3: float = Field(default=0.0004, gt=0.0)
    low_pressure_trip_pa: float = Field(default=80_000.0, gt=0.0)
    high_pressure_trip_pa: float = Field(default=2_200_000.0, gt=0.0)
    equalization_conductance_kg_s_pa: float = Field(default=2.0e-9, ge=0.0)
    running_initial_low_pressure_pa: float = Field(default=260_000.0, gt=0.0)
    running_initial_high_pressure_pa: float = Field(default=1_050_000.0, gt=0.0)
    maximum_evaporator_superheat_k: float = Field(default=150.0, gt=0.1, le=150.0)
    maximum_condenser_subcool_k: float = Field(default=20.0, gt=0.1, le=100.0)
    minimum_condenser_outlet_approach_k: float = Field(
        default=0.5,
        ge=0.0,
        le=30.0,
    )
    property_temperature_margin_k: float = Field(default=0.5, gt=0.0, le=10.0)

    @model_validator(mode="before")
    @classmethod
    def pressure_order(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        low = data.get(
            "low_pressure_trip_pa",
            cls.model_fields["low_pressure_trip_pa"].default,
        )
        high = data.get(
            "high_pressure_trip_pa",
            cls.model_fields["high_pressure_trip_pa"].default,
        )
        try:
            invalid_order = float(low) >= float(high)
        except (TypeError, ValueError):
            return data
        if invalid_order:
            raise ValueError("low-pressure trip must be below high-pressure trip")
        running_low = data.get(
            "running_initial_low_pressure_pa",
            cls.model_fields["running_initial_low_pressure_pa"].default,
        )
        running_high = data.get(
            "running_initial_high_pressure_pa",
            cls.model_fields["running_initial_high_pressure_pa"].default,
        )
        try:
            invalid_running_order = float(running_low) >= float(running_high)
        except (TypeError, ValueError):
            return data
        if invalid_running_order:
            raise ValueError(
                "running initial low pressure must be below running initial high pressure"
            )
        try:
            anchors_outside_protection = not (
                float(low) < float(running_low) < float(running_high) < float(high)
            )
        except (TypeError, ValueError):
            return data
        if anchors_outside_protection:
            raise ValueError(
                "running pressure anchors must lie strictly inside the configured "
                "low/high-pressure protection envelope"
            )
        return data


class TankConfig(StrictModel):
    """Liquid-side thermal inventory and optional mixed-tank topology.

    ``tank_temperature_k`` remains the public control-node state in both
    topologies.  With the tank in the loop it is the perfectly mixed tank
    temperature.  With the tank bypassed it represents the loop supply/pump
    inlet temperature and ``direct_loop_volume_m3`` supplies the finite liquid
    inventory retained in pipes, cold plates and the evaporator liquid side.
    """

    in_loop: bool = True
    volume_m3: float = Field(default=0.020, gt=0.0)
    direct_loop_volume_m3: float = Field(default=0.002, gt=0.0)
    ambient_ua_w_k: float = Field(default=4.0, ge=0.0)
    initial_temperature_k: float = Field(default=303.15, gt=150.0, lt=450.0)
    setpoint_k: float = Field(default=293.15, gt=150.0, lt=450.0)

    @property
    def active_volume_m3(self) -> float:
        """Return the liquid inventory participating in the energy balance."""

        return self.volume_m3 if self.in_loop else self.direct_loop_volume_m3

    @property
    def active_ambient_ua_w_k(self) -> float:
        """Return active tank-to-ambient conductance for the selected topology."""

        return self.ambient_ua_w_k if self.in_loop else 0.0


class LoadConfig(StrictModel):
    rated_power_w: float = Field(default=4000.0, gt=0.0)
    thermal_capacity_j_k: float = Field(default=180_000.0, gt=0.0)
    coolant_ua_w_k: float = Field(default=1600.0, gt=0.0)


class PumpConfig(StrictModel):
    shutoff_head_m: float = Field(default=80.0, gt=0.0)
    free_flow_m3_s: float = Field(default=90.0 / 60_000.0, gt=0.0)
    nominal_flow_m3_s: float = Field(default=10.0 / 60_000.0, gt=0.0)
    speed_ratio: float = Field(default=1.0, gt=0.0, le=1.2)
    system_resistance_pa_s2_m6: float = Field(default=2.929e13, gt=0.0)
    flow_time_constant_s: float = Field(default=2.0, gt=0.0)
    viscosity_resistance_exponent: float = Field(default=0.25, ge=0.0, le=1.5)

    @model_validator(mode="before")
    @classmethod
    def nominal_flow_below_speed_limited_free_flow(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        nominal_flow = data.get(
            "nominal_flow_m3_s",
            cls.model_fields["nominal_flow_m3_s"].default,
        )
        free_flow = data.get(
            "free_flow_m3_s",
            cls.model_fields["free_flow_m3_s"].default,
        )
        speed_ratio = data.get(
            "speed_ratio",
            cls.model_fields["speed_ratio"].default,
        )
        try:
            invalid_operating_point = float(nominal_flow) >= (
                float(speed_ratio) * float(free_flow)
            )
        except (TypeError, ValueError):
            return data
        if invalid_operating_point:
            raise ValueError(
                "nominal flow must be below speed-ratio-limited free flow"
            )
        return data


class HeatExchangerConfig(StrictModel):
    refrigerant_volume_m3: float = Field(gt=0.0)
    wall_capacity_j_k: float = Field(gt=0.0)
    ua_single_phase_w_k: float = Field(gt=0.0)
    ua_two_phase_w_k: float = Field(gt=0.0)
    flow_exponent: float = Field(default=0.8, ge=0.0, le=1.5)
    external_flow_ratio: float = Field(default=1.0, gt=0.0, le=2.0)
    minimum_zone_fraction: float = Field(default=1.0e-4, gt=0.0, lt=0.1)


class CompressorConfig(StrictModel):
    displacement_m3_rev: float = Field(default=42.0e-6, gt=0.0)
    speed_rev_s: float = Field(default=50.0, gt=0.0)
    volumetric_efficiency: float = Field(default=0.76, gt=0.0, le=1.0)
    isentropic_efficiency: float = Field(default=0.68, gt=0.0, le=1.0)
    mechanical_efficiency: float = Field(default=0.92, gt=0.0, le=1.0)
    speed_ramp_s: float = Field(default=8.0, gt=0.0)
    minimum_speed_fraction: float = Field(default=0.15, gt=0.0, le=1.0)
    maximum_evaporator_capacity_multiplier: float = Field(
        default=1.5,
        gt=0.0,
        le=10.0,
    )


class ValveConfig(StrictModel):
    eev_flow_coefficient: float = Field(default=2.0e-6, gt=0.0)
    hot_gas_flow_coefficient: float = Field(default=4.0e-8, ge=0.0)
    leakage_fraction: float = Field(default=0.002, ge=0.0, le=0.1)
    actuator_time_constant_s: float = Field(default=4.0, gt=0.0)
    maximum_rate_per_s: float = Field(default=0.08, gt=0.0)


class EEVSuperheatControlConfig(StrictModel):
    """Independent EEV superheat loop and low-superheat final override."""

    enabled: bool = True
    setpoint_k: float = Field(default=5.0, gt=0.1, le=50.0)
    kp_per_k: float = Field(default=0.039, ge=0.0, le=2.0)
    ki_per_k_s: float = Field(default=0.0013, ge=0.0, le=1.0)
    kd_s_per_k: float = Field(default=0.0, ge=0.0, le=10.0)
    derivative_filter_s: float = Field(default=5.0, gt=0.0, le=300.0)
    low_superheat_close_k: float = Field(default=2.0, ge=0.1, le=30.0)
    low_superheat_reopen_k: float = Field(default=4.0, gt=0.1, le=40.0)
    minimum_opening: float = Field(default=0.02, ge=0.0, lt=1.0)
    maximum_opening: float = Field(default=1.0, gt=0.0, le=1.0)
    startup_opening: float = Field(default=0.20, ge=0.0, le=1.0)
    startup_hold_s: float = Field(default=5.0, ge=0.0, le=300.0)

    @model_validator(mode="after")
    def ordered_thresholds_and_openings(self) -> "EEVSuperheatControlConfig":
        if self.low_superheat_reopen_k <= self.low_superheat_close_k:
            raise ValueError(
                "EEV low-superheat reopen threshold must exceed the close threshold"
            )
        if self.setpoint_k < self.low_superheat_reopen_k:
            raise ValueError(
                "EEV superheat setpoint must not be below the low-superheat reopen threshold"
            )
        if self.minimum_opening >= self.maximum_opening:
            raise ValueError("EEV minimum opening must be below maximum opening")
        if not self.minimum_opening <= self.startup_opening <= self.maximum_opening:
            raise ValueError(
                "EEV startup opening must lie inside the configured opening range"
            )
        return self


class ControllerConfig(StrictModel):
    kp_per_k: float = Field(default=1.0, ge=0.0)
    ki_per_k_s: float = Field(default=0.015, ge=0.0)
    kd_s_per_k: float = Field(default=0.5, ge=0.0)
    derivative_filter_s: float = Field(default=8.0, gt=0.0)
    deadband_k: float = Field(default=0.10, ge=0.0)
    compressor_start_error_k: float = Field(default=0.35, ge=0.0)
    compressor_stop_error_k: float = Field(default=-0.15, le=0.0)
    min_on_s: float = Field(default=180.0, ge=0.0)
    min_off_s: float = Field(default=300.0, ge=0.0)
    control_period_s: float = Field(default=1.0, gt=0.0)
    heater_max_w: float = Field(default=1200.0, ge=0.0)
    eev_superheat: EEVSuperheatControlConfig = Field(
        default_factory=EEVSuperheatControlConfig
    )

    @model_validator(mode="before")
    @classmethod
    def hysteresis_outside_deadband(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        deadband = data.get("deadband_k", cls.model_fields["deadband_k"].default)
        start = data.get(
            "compressor_start_error_k",
            cls.model_fields["compressor_start_error_k"].default,
        )
        stop = data.get(
            "compressor_stop_error_k",
            cls.model_fields["compressor_stop_error_k"].default,
        )
        try:
            invalid = float(start) <= float(deadband) or float(stop) >= -float(deadband)
        except (TypeError, ValueError):
            return data
        if invalid:
            raise ValueError(
                "compressor start/stop thresholds must lie strictly outside the "
                "temperature deadband"
            )
        return data


class ProtectionConfig(StrictModel):
    enabled: bool = True
    flow_warning_ratio: float = Field(default=0.70, gt=0.0, le=1.0)
    flow_trip_ratio: float = Field(default=0.55, gt=0.0, le=1.0)
    flow_trip_delay_s: float = Field(default=5.0, ge=0.0)
    freeze_warning_margin_k: float = Field(default=3.0, ge=0.0)
    freeze_trip_margin_k: float = Field(default=1.0, ge=0.0)
    freeze_trip_delay_s: float = Field(default=10.0, ge=0.0)
    restart_clear_delay_s: float = Field(default=30.0, ge=0.0)

    @model_validator(mode="before")
    @classmethod
    def flow_threshold_order(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        trip = data.get(
            "flow_trip_ratio",
            cls.model_fields["flow_trip_ratio"].default,
        )
        warning = data.get(
            "flow_warning_ratio",
            cls.model_fields["flow_warning_ratio"].default,
        )
        try:
            invalid_order = float(trip) >= float(warning)
        except (TypeError, ValueError):
            return data
        if invalid_order:
            raise ValueError("flow trip ratio must be below warning ratio")
        return data

    @model_validator(mode="before")
    @classmethod
    def freeze_threshold_order(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        trip = data.get(
            "freeze_trip_margin_k",
            cls.model_fields["freeze_trip_margin_k"].default,
        )
        warning = data.get(
            "freeze_warning_margin_k",
            cls.model_fields["freeze_warning_margin_k"].default,
        )
        try:
            invalid_order = float(trip) >= float(warning)
        except (TypeError, ValueError):
            return data
        if invalid_order:
            raise ValueError(
                "freeze trip margin must be below freeze warning margin"
            )
        return data


class SolverConfig(StrictModel):
    duration_s: float = Field(default=180.0, gt=0.0)
    output_period_s: float = Field(default=2.0, gt=0.0)
    rtol: float = Field(default=1.0e-5, gt=0.0, lt=0.1)
    atol: float = Field(default=1.0e-7, gt=0.0, lt=0.1)
    max_step_s: float = Field(default=2.0, gt=0.0)
    method: Literal["BDF"] = "BDF"
    retry_method: Literal["Radau"] = "Radau"


class SimulationConfig(StrictModel):
    # Runtime-only separation between the liquid-system ambient and the
    # condenser external heat sink.  It is deliberately a private attribute:
    # schema_version=1 JSON continues to describe the public, user-configured
    # ambient boundary, while a documented system-equivalent projection may
    # constrain only its internal reference condenser to a calibrated sink.
    _runtime_condenser_sink_temperature_k: float | None = PrivateAttr(
        default=None
    )

    schema_version: int = Field(default=1, ge=1, le=1)
    cycle: RefrigerationCycleConfig = Field(default_factory=RefrigerationCycleConfig)
    refrigerant: RefrigerantConfig = Field(default_factory=RefrigerantConfig)
    coolant: CoolantConfig = Field(default_factory=CoolantConfig)
    tank: TankConfig = Field(default_factory=TankConfig)
    load: LoadConfig = Field(default_factory=LoadConfig)
    pump: PumpConfig = Field(default_factory=PumpConfig)
    evaporator: HeatExchangerConfig = Field(
        default_factory=lambda: HeatExchangerConfig(
            refrigerant_volume_m3=0.0060,
            wall_capacity_j_k=14_000.0,
            ua_single_phase_w_k=360.0,
            ua_two_phase_w_k=1050.0,
        )
    )
    condenser: HeatExchangerConfig = Field(
        default_factory=lambda: HeatExchangerConfig(
            refrigerant_volume_m3=0.0018,
            wall_capacity_j_k=22_000.0,
            ua_single_phase_w_k=420.0,
            ua_two_phase_w_k=900.0,
        )
    )
    compressor: CompressorConfig = Field(default_factory=CompressorConfig)
    valves: ValveConfig = Field(default_factory=ValveConfig)
    controller: ControllerConfig = Field(default_factory=ControllerConfig)
    protection: ProtectionConfig = Field(default_factory=ProtectionConfig)
    solver: SolverConfig = Field(default_factory=SolverConfig)
    ambient_temperature_k: float = Field(default=303.15, gt=150.0, lt=450.0)
    condenser_sink_temperature_k: float | None = Field(
        default=None,
        gt=150.0,
        lt=450.0,
    )

    @property
    def effective_condenser_sink_temperature_k(self) -> float:
        """Return the external sink used by the condenser energy balance.

        Normal public configurations may leave ``condenser_sink_temperature_k``
        unset so the condenser follows ``ambient_temperature_k``.  Water-cooled
        condensers and constrained subcritical references can instead configure
        an independent external sink without changing the liquid-side tank
        ambient.  A runtime projection remains the highest-priority override.
        """

        override = self._runtime_condenser_sink_temperature_k
        if override is not None:
            return float(override)
        configured_sink = self.condenser_sink_temperature_k
        if configured_sink is not None:
            return float(configured_sink)
        return float(self.ambient_temperature_k)


def default_config() -> SimulationConfig:
    """Return a fresh validated synthetic R134a/40% MEG preset."""

    return SimulationConfig()
