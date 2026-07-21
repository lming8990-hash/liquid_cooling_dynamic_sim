"""Validated configuration models. Internal units are SI."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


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
    schema_version: int = Field(default=1, ge=1, le=1)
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


def default_config() -> SimulationConfig:
    """Return a fresh validated synthetic R134a/40% MEG preset."""

    return SimulationConfig()
