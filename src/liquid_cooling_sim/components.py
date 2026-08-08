"""Reusable pump, compressor, valve, and moving-zone primitives."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt
from typing import Protocol, Sequence

from .config import CompressorConfig, PumpConfig, TwoStageCompressionConfig

GRAVITY_M_S2 = 9.80665


@dataclass(frozen=True)
class ThermoState:
    pressure_pa: float
    temperature_k: float
    enthalpy_j_kg: float
    entropy_j_kg_k: float
    density_kg_m3: float
    internal_energy_j_kg: float
    cp_j_kg_k: float


class RefrigerantBackend(Protocol):
    def saturation_temperature(self, pressure_pa: float, quality: float) -> float: ...

    def state_pt(self, pressure_pa: float, temperature_k: float) -> ThermoState: ...

    def state_ps(self, pressure_pa: float, entropy_j_kg_k: float) -> ThermoState: ...

    def state_ph(self, pressure_pa: float, enthalpy_j_kg: float) -> ThermoState: ...


@dataclass(frozen=True)
class PumpOperatingPoint:
    flow_m3_s: float
    pump_pressure_pa: float
    system_pressure_pa: float


class PumpModel:
    def __init__(self, config: PumpConfig) -> None:
        self.config = config

    def operating_point(
        self,
        density_kg_m3: float,
        system_resistance_multiplier: float = 1.0,
        speed_ratio: float | None = None,
    ) -> PumpOperatingPoint:
        try:
            density = float(density_kg_m3)
            resistance_multiplier = float(system_resistance_multiplier)
            speed = float(self.config.speed_ratio if speed_ratio is None else speed_ratio)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("pump operating-point inputs must be real numbers") from exc
        if not isfinite(density) or density <= 0.0:
            raise ValueError("pump density must be finite and positive")
        if not isfinite(resistance_multiplier) or resistance_multiplier < 0.0:
            raise ValueError(
                "pump system-resistance multiplier must be finite and non-negative"
            )
        if not isfinite(speed) or speed < 0.0:
            raise ValueError("pump speed ratio must be finite and non-negative")

        resistance = self.config.system_resistance_pa_s2_m6 * resistance_multiplier
        pressure_scale = density * GRAVITY_M_S2 * self.config.shutoff_head_m
        speed_squared = speed * speed
        if not all(isfinite(value) for value in (resistance, pressure_scale, speed_squared)):
            raise ValueError("pump derived curve coefficients must be finite")
        denominator = resistance + pressure_scale / self.config.free_flow_m3_s**2
        if not isfinite(denominator) or denominator <= 0.0:
            raise ValueError("pump curve intersection denominator must be finite and positive")
        flow_squared = pressure_scale * speed_squared / denominator
        if not isfinite(flow_squared) or flow_squared < 0.0:
            raise ValueError("pump curve intersection must produce a finite non-negative flow")
        flow = sqrt(flow_squared)
        pump_pressure = pressure_scale * max(
            speed_squared - (flow / self.config.free_flow_m3_s) ** 2,
            0.0,
        )
        system_pressure = resistance * flow**2
        if not all(isfinite(value) for value in (flow, pump_pressure, system_pressure)):
            raise ValueError("pump operating point must be finite")
        return PumpOperatingPoint(flow, pump_pressure, system_pressure)


@dataclass(frozen=True)
class CompressorResult:
    mass_flow_kg_s: float
    power_w: float
    suction: ThermoState
    discharge: ThermoState
    intermediate_pressure_pa: float | None = None
    low_stage_discharge: ThermoState | None = None
    intercooler_outlet: ThermoState | None = None
    low_stage_power_w: float = 0.0
    high_stage_power_w: float = 0.0
    intercooler_heat_w: float = 0.0
    low_stage_mass_flow_kg_s: float | None = None
    high_stage_mass_flow_kg_s: float | None = None
    refrigerant_compression_power_w: float | None = None


class CompressorModel:
    def __init__(self, config: CompressorConfig) -> None:
        self.config = config

    def evaluate(
        self,
        suction_pressure_pa: float,
        discharge_pressure_pa: float,
        superheat_k: float,
        speed_fraction: float,
        properties: RefrigerantBackend,
    ) -> CompressorResult:
        try:
            suction_pressure = float(suction_pressure_pa)
            discharge_pressure = float(discharge_pressure_pa)
            superheat = float(superheat_k)
            requested_speed = float(speed_fraction)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("compressor inputs must be real numbers") from exc
        if not all(
            isfinite(value)
            for value in (
                suction_pressure,
                discharge_pressure,
                superheat,
                requested_speed,
            )
        ):
            raise ValueError("compressor inputs must be finite")
        if suction_pressure <= 0.0 or discharge_pressure <= 0.0:
            raise ValueError("compressor pressures must be positive")
        if discharge_pressure <= suction_pressure:
            raise ValueError(
                "compressor discharge pressure must exceed suction pressure"
            )
        speed = min(max(requested_speed, 0.0), 1.0)

        saturation_k = properties.saturation_temperature(suction_pressure, quality=1.0)
        suction = properties.state_pt(suction_pressure, saturation_k + max(superheat, 0.1))
        isentropic = properties.state_ps(discharge_pressure, suction.entropy_j_kg_k)
        actual_h = suction.enthalpy_j_kg + (
            isentropic.enthalpy_j_kg - suction.enthalpy_j_kg
        ) / self.config.isentropic_efficiency
        discharge = properties.state_ph(discharge_pressure, actual_h)
        mass_flow = (
            self.config.displacement_m3_rev
            * self.config.speed_rev_s
            * speed
            * self.config.volumetric_efficiency
            * suction.density_kg_m3
        )
        power = mass_flow * max(actual_h - suction.enthalpy_j_kg, 0.0) / self.config.mechanical_efficiency
        return CompressorResult(
            mass_flow,
            power,
            suction,
            discharge,
            low_stage_power_w=power,
        )


class TwoStageCompressorModel:
    """Two-stage compressor calculations for algebraic and dynamic callers.

    :meth:`evaluate` is the legacy algebraic helper used by isolated component
    tests and callers that do not own an interstage state.  The runtime uses
    :meth:`evaluate_dynamic`: its intermediate pressure/enthalpy come from the
    finite conserved inventory in the engine, and the two stage flows and speed
    states are allowed to differ during transients.
    """

    def __init__(
        self,
        compressor_config: CompressorConfig,
        two_stage_config: TwoStageCompressionConfig,
    ) -> None:
        self.config = compressor_config
        self.two_stage_config = two_stage_config

    def evaluate(
        self,
        suction_pressure_pa: float,
        discharge_pressure_pa: float,
        superheat_k: float,
        speed_fraction: float,
        properties: RefrigerantBackend,
    ) -> CompressorResult:
        """Evaluate the legacy zero-inventory, common-flow component helper.

        This method reconstructs the intermediate state algebraically and must
        not be interpreted as the current engine runtime boundary.  Use
        :meth:`evaluate_dynamic` with a conserved interstage control volume for
        transient simulation.
        """
        try:
            suction_pressure = float(suction_pressure_pa)
            discharge_pressure = float(discharge_pressure_pa)
            superheat = float(superheat_k)
            requested_speed = float(speed_fraction)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("two-stage compressor inputs must be real numbers") from exc
        if not all(
            isfinite(value)
            for value in (
                suction_pressure,
                discharge_pressure,
                superheat,
                requested_speed,
            )
        ):
            raise ValueError("two-stage compressor inputs must be finite")
        if suction_pressure <= 0.0 or discharge_pressure <= 0.0:
            raise ValueError("two-stage compressor pressures must be positive")
        if discharge_pressure <= suction_pressure:
            raise ValueError(
                "two-stage compressor discharge pressure must exceed suction pressure"
            )

        speed = min(max(requested_speed, 0.0), 1.0)
        pressure_ratio = self.two_stage_config.intermediate_pressure_ratio
        intermediate_pressure = sqrt(suction_pressure * discharge_pressure) * pressure_ratio
        pressure_margin = max(1.0, 1.0e-6 * discharge_pressure)
        intermediate_pressure = min(
            max(intermediate_pressure, suction_pressure + pressure_margin),
            discharge_pressure - pressure_margin,
        )
        if not suction_pressure < intermediate_pressure < discharge_pressure:
            raise ValueError(
                "two-stage intermediate pressure must lie between suction and discharge"
            )

        suction_saturation_k = properties.saturation_temperature(
            suction_pressure,
            quality=1.0,
        )
        suction = properties.state_pt(
            suction_pressure,
            suction_saturation_k + max(superheat, 0.1),
        )
        low_stage_isentropic = properties.state_ps(
            intermediate_pressure,
            suction.entropy_j_kg_k,
        )
        low_efficiency = min(
            self.config.isentropic_efficiency
            * self.two_stage_config.low_stage_efficiency_multiplier,
            0.99,
        )
        low_stage_discharge_h = suction.enthalpy_j_kg + max(
            low_stage_isentropic.enthalpy_j_kg - suction.enthalpy_j_kg,
            0.0,
        ) / low_efficiency
        low_stage_discharge = properties.state_ph(
            intermediate_pressure,
            low_stage_discharge_h,
        )

        intermediate_dew_k = properties.saturation_temperature(
            intermediate_pressure,
            quality=1.0,
        )
        ideal_intercooler_outlet = properties.state_pt(
            intermediate_pressure,
            intermediate_dew_k + self.two_stage_config.intercooler_approach_k,
        )
        removable_enthalpy = max(
            low_stage_discharge.enthalpy_j_kg
            - ideal_intercooler_outlet.enthalpy_j_kg,
            0.0,
        )
        intercooler_outlet_h = (
            low_stage_discharge.enthalpy_j_kg
            - self.two_stage_config.intercooler_effectiveness * removable_enthalpy
        )
        intercooler_outlet = properties.state_ph(
            intermediate_pressure,
            intercooler_outlet_h,
        )

        high_stage_isentropic = properties.state_ps(
            discharge_pressure,
            intercooler_outlet.entropy_j_kg_k,
        )
        high_efficiency = min(
            self.config.isentropic_efficiency
            * self.two_stage_config.high_stage_efficiency_multiplier,
            0.99,
        )
        final_discharge_h = intercooler_outlet.enthalpy_j_kg + max(
            high_stage_isentropic.enthalpy_j_kg
            - intercooler_outlet.enthalpy_j_kg,
            0.0,
        ) / high_efficiency
        final_discharge = properties.state_ph(
            discharge_pressure,
            final_discharge_h,
        )

        low_stage_capacity = (
            self.config.displacement_m3_rev
            * self.config.speed_rev_s
            * speed
            * self.config.volumetric_efficiency
            * suction.density_kg_m3
        )
        high_stage_capacity = (
            self.config.displacement_m3_rev
            * self.two_stage_config.high_stage_displacement_ratio
            * self.config.speed_rev_s
            * speed
            * self.config.volumetric_efficiency
            * intercooler_outlet.density_kg_m3
        )
        mass_flow = min(low_stage_capacity, high_stage_capacity)
        mechanical_efficiency = self.config.mechanical_efficiency
        low_stage_power = mass_flow * max(
            low_stage_discharge.enthalpy_j_kg - suction.enthalpy_j_kg,
            0.0,
        ) / mechanical_efficiency
        high_stage_power = mass_flow * max(
            final_discharge.enthalpy_j_kg - intercooler_outlet.enthalpy_j_kg,
            0.0,
        ) / mechanical_efficiency
        intercooler_heat = mass_flow * max(
            low_stage_discharge.enthalpy_j_kg - intercooler_outlet.enthalpy_j_kg,
            0.0,
        )
        return CompressorResult(
            mass_flow_kg_s=mass_flow,
            power_w=low_stage_power + high_stage_power,
            suction=suction,
            discharge=final_discharge,
            intermediate_pressure_pa=intermediate_pressure,
            low_stage_discharge=low_stage_discharge,
            intercooler_outlet=intercooler_outlet,
            low_stage_power_w=low_stage_power,
            high_stage_power_w=high_stage_power,
            intercooler_heat_w=intercooler_heat,
            low_stage_mass_flow_kg_s=mass_flow,
            high_stage_mass_flow_kg_s=mass_flow,
            refrigerant_compression_power_w=(
                mass_flow
                * (
                    low_stage_discharge.enthalpy_j_kg
                    - suction.enthalpy_j_kg
                    + final_discharge.enthalpy_j_kg
                    - intercooler_outlet.enthalpy_j_kg
                )
            ),
        )

    def evaluate_dynamic(
        self,
        suction_pressure_pa: float,
        intermediate_pressure_pa: float,
        intermediate_enthalpy_j_kg: float,
        discharge_pressure_pa: float,
        superheat_k: float,
        low_stage_speed_fraction: float,
        high_stage_speed_fraction: float,
        properties: RefrigerantBackend,
    ) -> CompressorResult:
        """Resolve two independent compressor flows around a finite interstage node.

        Unlike :meth:`evaluate`, the intermediate pressure and enthalpy are supplied
        by conserved inventory states.  The two displacement flows are therefore
        deliberately *not* collapsed with ``min``; their mismatch changes the
        interstage mass and energy inventory in the engine model.
        """

        suction_pressure = float(suction_pressure_pa)
        intermediate_pressure = float(intermediate_pressure_pa)
        discharge_pressure = float(discharge_pressure_pa)
        intermediate_enthalpy = float(intermediate_enthalpy_j_kg)
        low_speed = min(max(float(low_stage_speed_fraction), 0.0), 1.0)
        high_speed = min(max(float(high_stage_speed_fraction), 0.0), 1.0)
        if not all(
            isfinite(value)
            for value in (
                suction_pressure,
                intermediate_pressure,
                discharge_pressure,
                intermediate_enthalpy,
                superheat_k,
                low_speed,
                high_speed,
            )
        ):
            raise ValueError("dynamic two-stage compressor inputs must be finite")
        if not 0.0 < suction_pressure < intermediate_pressure < discharge_pressure:
            raise ValueError(
                "dynamic two-stage pressures must satisfy suction < intermediate < discharge"
            )

        suction_dew_k = properties.saturation_temperature(suction_pressure, quality=1.0)
        suction = properties.state_pt(
            suction_pressure,
            suction_dew_k + max(float(superheat_k), 0.1),
        )
        intermediate_suction = properties.state_ph(
            intermediate_pressure,
            intermediate_enthalpy,
        )
        intermediate_dew_k = properties.saturation_temperature(
            intermediate_pressure,
            quality=1.0,
        )
        if intermediate_suction.temperature_k < intermediate_dew_k + 0.05:
            raise ValueError(
                "dynamic two-stage intermediate suction must remain superheated"
            )

        low_stage_isentropic = properties.state_ps(
            intermediate_pressure,
            suction.entropy_j_kg_k,
        )
        low_efficiency = min(
            self.config.isentropic_efficiency
            * self.two_stage_config.low_stage_efficiency_multiplier,
            0.99,
        )
        low_stage_discharge_h = suction.enthalpy_j_kg + max(
            low_stage_isentropic.enthalpy_j_kg - suction.enthalpy_j_kg,
            0.0,
        ) / low_efficiency
        low_stage_discharge = properties.state_ph(
            intermediate_pressure,
            low_stage_discharge_h,
        )

        high_stage_isentropic = properties.state_ps(
            discharge_pressure,
            intermediate_suction.entropy_j_kg_k,
        )
        high_efficiency = min(
            self.config.isentropic_efficiency
            * self.two_stage_config.high_stage_efficiency_multiplier,
            0.99,
        )
        final_discharge_h = intermediate_suction.enthalpy_j_kg + max(
            high_stage_isentropic.enthalpy_j_kg
            - intermediate_suction.enthalpy_j_kg,
            0.0,
        ) / high_efficiency
        final_discharge = properties.state_ph(discharge_pressure, final_discharge_h)

        low_stage_mass_flow = (
            self.config.displacement_m3_rev
            * self.config.speed_rev_s
            * low_speed
            * self.config.volumetric_efficiency
            * suction.density_kg_m3
        )
        high_stage_mass_flow = (
            self.config.displacement_m3_rev
            * self.two_stage_config.high_stage_displacement_ratio
            * self.config.speed_rev_s
            * high_speed
            * self.config.volumetric_efficiency
            * intermediate_suction.density_kg_m3
        )
        target_intermediate = properties.state_pt(
            intermediate_pressure,
            intermediate_dew_k + self.two_stage_config.intercooler_approach_k,
        )
        removable_enthalpy = max(
            low_stage_discharge.enthalpy_j_kg
            - target_intermediate.enthalpy_j_kg,
            0.0,
        )
        intercooler_heat = (
            low_stage_mass_flow
            * self.two_stage_config.intercooler_effectiveness
            * removable_enthalpy
        )
        mechanical_efficiency = self.config.mechanical_efficiency
        low_stage_refrigerant_power = low_stage_mass_flow * max(
            low_stage_discharge.enthalpy_j_kg - suction.enthalpy_j_kg,
            0.0,
        )
        high_stage_refrigerant_power = high_stage_mass_flow * max(
            final_discharge.enthalpy_j_kg
            - intermediate_suction.enthalpy_j_kg,
            0.0,
        )
        return CompressorResult(
            mass_flow_kg_s=low_stage_mass_flow,
            power_w=(
                low_stage_refrigerant_power + high_stage_refrigerant_power
            )
            / mechanical_efficiency,
            suction=suction,
            discharge=final_discharge,
            intermediate_pressure_pa=intermediate_pressure,
            low_stage_discharge=low_stage_discharge,
            intercooler_outlet=intermediate_suction,
            low_stage_power_w=low_stage_refrigerant_power / mechanical_efficiency,
            high_stage_power_w=high_stage_refrigerant_power / mechanical_efficiency,
            intercooler_heat_w=intercooler_heat,
            low_stage_mass_flow_kg_s=low_stage_mass_flow,
            high_stage_mass_flow_kg_s=high_stage_mass_flow,
            refrigerant_compression_power_w=(
                low_stage_refrigerant_power + high_stage_refrigerant_power
            ),
        )


class ValveModel:
    def __init__(self, flow_coefficient: float, leakage_fraction: float = 0.0) -> None:
        self.flow_coefficient = max(flow_coefficient, 0.0)
        self.leakage_fraction = max(leakage_fraction, 0.0)

    def mass_flow(self, upstream: ThermoState, downstream_pressure_pa: float, opening: float) -> float:
        pressure_drop = upstream.pressure_pa - downstream_pressure_pa
        if pressure_drop <= 0.0:
            return 0.0
        bounded_opening = max(min(opening, 1.0), 0.0)
        effective_opening = self.leakage_fraction + (
            1.0 - self.leakage_fraction
        ) * bounded_opening
        return self.flow_coefficient * effective_opening * sqrt(
            max(upstream.density_kg_m3 * pressure_drop, 0.0)
        )


def normalize_zone_fractions(values: Sequence[float], minimum: float) -> tuple[float, ...]:
    """Clamp moving-zone fractions and return an exactly normalized tuple."""

    if not values:
        raise ValueError("at least one moving-zone fraction is required")
    try:
        minimum_value = float(minimum)
        finite_values = [float(value) for value in values]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("moving-zone fractions and minimum must be real numbers") from exc
    if not isfinite(minimum_value):
        raise ValueError("minimum moving-zone fraction must be finite")
    if not all(isfinite(value) for value in finite_values):
        raise ValueError("moving-zone fractions must be finite")
    if minimum_value <= 0.0 or minimum_value * len(finite_values) >= 1.0:
        raise ValueError("minimum zone fraction is incompatible with zone count")
    clamped = [max(value, minimum_value) for value in finite_values]
    total = sum(clamped)
    if not isfinite(total) or total <= 0.0:
        raise ValueError("normalized moving-zone fraction total must be finite and positive")
    normalized = [value / total for value in clamped]
    for _ in range(2):
        deficit_indices = [
            index for index, value in enumerate(normalized) if value < minimum_value
        ]
        if not deficit_indices:
            break
        fixed = minimum_value * len(deficit_indices)
        free_indices = [index for index in range(len(normalized)) if index not in deficit_indices]
        free_total = sum(normalized[index] for index in free_indices)
        for index in deficit_indices:
            normalized[index] = minimum_value
        for index in free_indices:
            normalized[index] = normalized[index] / free_total * (1.0 - fixed)
    normalized[-1] += 1.0 - sum(normalized)
    return tuple(normalized)
