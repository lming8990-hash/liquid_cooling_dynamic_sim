"""Temperature PID, actuator mapping, compressor lockout, and protection logic."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite

from .config import (
    ControllerConfig,
    EEVSuperheatControlConfig,
    SimulationConfig,
)


def _require_finite(**values: float) -> None:
    """Reject invalid numeric control inputs before they enter state logic."""

    for name, value in values.items():
        try:
            finite = isfinite(float(value))
        except (TypeError, ValueError):
            finite = False
        if not finite:
            raise ValueError(f"{name} must be finite")


def _nonfinite_names(**values: float) -> tuple[str, ...]:
    invalid: list[str] = []
    for name, value in values.items():
        try:
            finite = isfinite(float(value))
        except (TypeError, ValueError):
            finite = False
        if not finite:
            invalid.append(name)
    return tuple(invalid)


@dataclass(frozen=True)
class PIDState:
    integral: float = 0.0
    previous_measurement_k: float | None = None
    filtered_derivative: float = 0.0


@dataclass(frozen=True)
class PIDResult:
    output: float
    proportional: float
    integral_term: float
    derivative: float
    saturated: bool
    state: PIDState


class PIDController:
    def __init__(
        self,
        config: ControllerConfig | EEVSuperheatControlConfig,
    ) -> None:
        self.config = config

    def update(
        self,
        error_k: float,
        measurement_k: float,
        state: PIDState,
        dt_s: float,
        output_min: float = -1.0,
        output_max: float = 1.0,
        freeze_integral: bool = False,
    ) -> PIDResult:
        _require_finite(
            error_k=error_k,
            measurement_k=measurement_k,
            integral=state.integral,
            filtered_derivative=state.filtered_derivative,
            dt_s=dt_s,
            output_min=output_min,
            output_max=output_max,
        )
        if state.previous_measurement_k is not None:
            _require_finite(previous_measurement_k=state.previous_measurement_k)
        if output_min > output_max:
            raise ValueError("output_min must not exceed output_max")
        dt = max(dt_s, 1.0e-9)
        if state.previous_measurement_k is None:
            derivative_raw = 0.0
        else:
            # Positive controller output means more cooling, while the process
            # error is measurement - setpoint.  Derivative-on-measurement must
            # therefore have the same sign as a rising measured temperature.
            # It remains independent of setpoint changes and avoids derivative
            # kick when only the setpoint moves.
            derivative_raw = (measurement_k - state.previous_measurement_k) / dt
        alpha = dt / (self.config.derivative_filter_s + dt)
        filtered_derivative = state.filtered_derivative + alpha * (
            derivative_raw - state.filtered_derivative
        )
        proportional = self.config.kp_per_k * error_k
        derivative_term = self.config.kd_s_per_k * filtered_derivative

        candidate_integral = state.integral
        if not freeze_integral:
            candidate_integral += error_k * dt
        candidate_raw = (
            proportional + self.config.ki_per_k_s * candidate_integral + derivative_term
        )
        candidate_output = min(max(candidate_raw, output_min), output_max)
        saturated_same_direction = (
            candidate_raw > output_max and error_k > 0.0
        ) or (candidate_raw < output_min and error_k < 0.0)
        if freeze_integral or saturated_same_direction:
            integral = state.integral
        else:
            integral = candidate_integral
        raw = proportional + self.config.ki_per_k_s * integral + derivative_term
        output = min(max(raw, output_min), output_max)
        new_state = PIDState(integral, measurement_k, filtered_derivative)
        return PIDResult(
            output=output,
            proportional=proportional,
            integral_term=self.config.ki_per_k_s * integral,
            derivative=derivative_term,
            saturated=raw != output,
            state=new_state,
        )


@dataclass(frozen=True)
class EEVSuperheatState:
    pid: PIDState = PIDState()
    low_superheat_latched: bool = False
    running_elapsed_s: float = 0.0


@dataclass(frozen=True)
class EEVSuperheatResult:
    state: EEVSuperheatState
    target_opening: float
    unconstrained_target_opening: float
    error_k: float
    pid: PIDResult
    integral_held: bool
    low_superheat_override_active: bool
    mode: str


class EEVSuperheatController:
    """Discrete EEV PI/PID with low-superheat hysteresis and tracking."""

    def __init__(self, config: EEVSuperheatControlConfig) -> None:
        self.config = config
        self.pid = PIDController(config)

    def _tracked_pid(
        self,
        result: PIDResult,
        tracked_opening: float,
    ) -> PIDResult:
        cfg = self.config
        tracked = min(max(tracked_opening, cfg.minimum_opening), cfg.maximum_opening)
        if cfg.ki_per_k_s > 0.0:
            integral = (
                tracked - result.proportional - result.derivative
            ) / cfg.ki_per_k_s
        else:
            integral = result.state.integral
        state = PIDState(
            integral=integral,
            previous_measurement_k=result.state.previous_measurement_k,
            filtered_derivative=result.state.filtered_derivative,
        )
        return PIDResult(
            output=tracked,
            proportional=result.proportional,
            integral_term=cfg.ki_per_k_s * integral,
            derivative=result.derivative,
            saturated=False,
            state=state,
        )

    def update(
        self,
        measured_superheat_k: float,
        state: EEVSuperheatState,
        dt_s: float,
        *,
        compressor_running: bool,
        safety_trip: bool,
    ) -> EEVSuperheatResult:
        _require_finite(
            measured_superheat_k=measured_superheat_k,
            running_elapsed_s=state.running_elapsed_s,
            dt_s=dt_s,
        )
        cfg = self.config
        dt = max(float(dt_s), 0.0)
        running_elapsed_s = state.running_elapsed_s + dt if compressor_running else 0.0
        latched = state.low_superheat_latched
        if measured_superheat_k <= cfg.low_superheat_close_k:
            latched = True
        elif measured_superheat_k >= cfg.low_superheat_reopen_k:
            latched = False

        error_k = measured_superheat_k - cfg.setpoint_k
        freeze_integral = bool(safety_trip or not compressor_running or latched)
        pid_result = self.pid.update(
            error_k,
            measured_superheat_k,
            state.pid,
            dt,
            output_min=cfg.minimum_opening,
            output_max=cfg.maximum_opening,
            freeze_integral=freeze_integral,
        )
        unconstrained_target = pid_result.output
        target = pid_result.output
        mode = "superheat_pid"
        integral_held = freeze_integral
        tracking_opening: float | None = None

        if safety_trip:
            target = 0.0
            tracking_opening = cfg.minimum_opening
            mode = "safety_trip"
        elif not compressor_running:
            target = 0.0
            tracking_opening = cfg.minimum_opening
            mode = "compressor_stopped"
        elif latched:
            target = 0.0
            tracking_opening = cfg.minimum_opening
            mode = "low_superheat_override"
        elif running_elapsed_s <= cfg.startup_hold_s + 1.0e-12:
            target = cfg.startup_opening
            tracking_opening = cfg.startup_opening
            integral_held = True
            mode = "startup_preposition"

        if tracking_opening is not None:
            pid_result = self._tracked_pid(pid_result, tracking_opening)

        return EEVSuperheatResult(
            state=EEVSuperheatState(
                pid=pid_result.state,
                low_superheat_latched=latched,
                running_elapsed_s=running_elapsed_s,
            ),
            target_opening=float(target),
            unconstrained_target_opening=float(unconstrained_target),
            error_k=float(error_k),
            pid=pid_result,
            integral_held=integral_held,
            low_superheat_override_active=latched,
            mode=mode,
        )


@dataclass(frozen=True)
class CompressorRuntimeState:
    running: bool = False
    elapsed_in_state_s: float = 0.0


@dataclass(frozen=True)
class CompressorDecision:
    state: CompressorRuntimeState
    changed: bool
    blocked: bool
    reason: str


class CompressorStateMachine:
    def __init__(self, config: ControllerConfig) -> None:
        self.config = config

    def update(
        self,
        state: CompressorRuntimeState,
        request_on: bool,
        safety_trip: bool,
        dt_s: float,
    ) -> CompressorDecision:
        _require_finite(
            elapsed_in_state_s=state.elapsed_in_state_s,
            dt_s=dt_s,
        )
        elapsed = state.elapsed_in_state_s + max(dt_s, 0.0)
        if state.running and safety_trip:
            return CompressorDecision(
                CompressorRuntimeState(False, 0.0), True, False, "safety_trip"
            )
        if state.running and not request_on:
            if elapsed >= self.config.min_on_s:
                return CompressorDecision(
                    CompressorRuntimeState(False, 0.0), True, False, "normal_stop"
                )
            return CompressorDecision(
                CompressorRuntimeState(True, elapsed), False, True, "minimum_on_time"
            )
        if not state.running and request_on and not safety_trip:
            if elapsed >= self.config.min_off_s:
                return CompressorDecision(
                    CompressorRuntimeState(True, 0.0), True, False, "normal_start"
                )
            return CompressorDecision(
                CompressorRuntimeState(False, elapsed), False, True, "minimum_off_time"
            )
        return CompressorDecision(
            CompressorRuntimeState(state.running, elapsed), False, False, "steady"
        )


@dataclass(frozen=True)
class ProtectionState:
    low_flow_elapsed_s: float = 0.0
    freeze_elapsed_s: float = 0.0
    clear_elapsed_s: float = 0.0
    latched: bool = False


@dataclass(frozen=True)
class ProtectionDecision:
    state: ProtectionState
    trip: bool
    alarms: tuple[str, ...]


class ProtectionMonitor:
    def __init__(self, config: SimulationConfig) -> None:
        self.config = config

    def update(
        self,
        state: ProtectionState,
        flow_ratio: float,
        evaporator_wall_k: float,
        low_pressure_pa: float,
        high_pressure_pa: float,
        dt_s: float,
    ) -> ProtectionDecision:
        protection = self.config.protection
        _require_finite(
            low_flow_elapsed_s=state.low_flow_elapsed_s,
            freeze_elapsed_s=state.freeze_elapsed_s,
            clear_elapsed_s=state.clear_elapsed_s,
            dt_s=dt_s,
        )
        invalid_sensors = _nonfinite_names(
            flow_ratio=flow_ratio,
            evaporator_wall_k=evaporator_wall_k,
            low_pressure_pa=low_pressure_pa,
            high_pressure_pa=high_pressure_pa,
        )
        if invalid_sensors:
            # A missing/non-finite safety sensor is itself a non-bypassable
            # protection fault, including in analysis-only protection-off runs.
            return ProtectionDecision(
                ProtectionState(
                    state.low_flow_elapsed_s,
                    state.freeze_elapsed_s,
                    0.0,
                    True,
                ),
                True,
                ("sensor_fault", "protection_latched"),
            )

        alarms: list[str] = []
        dt = max(dt_s, 0.0)
        low_flow_condition = flow_ratio < protection.flow_trip_ratio
        low_flow_warning = flow_ratio < protection.flow_warning_ratio
        if low_flow_condition:
            low_flow_elapsed = state.low_flow_elapsed_s + dt
        else:
            # Trip delay means continuous time below the trip threshold.
            # Remaining inside the wider warning band is not continuous trip
            # exposure and must break the dwell interval.
            low_flow_elapsed = 0.0

        freeze_limit = self.config.coolant.freeze_point_k + protection.freeze_trip_margin_k
        freeze_warning_limit = (
            self.config.coolant.freeze_point_k + protection.freeze_warning_margin_k
        )
        freeze_delay_condition = evaporator_wall_k <= freeze_limit
        freeze_warning = evaporator_wall_k <= freeze_warning_limit
        if freeze_delay_condition:
            freeze_elapsed = state.freeze_elapsed_s + dt
        else:
            # As with low flow, the warning band may remain alarmed but does
            # not preserve elapsed time at the stricter delayed-trip limit.
            freeze_elapsed = 0.0

        if low_flow_warning:
            alarms.append("low_flow_warning")
        if freeze_warning:
            alarms.append("freeze_warning")

        low_flow_trip = (
            low_flow_condition
            and low_flow_elapsed >= protection.flow_trip_delay_s
        )
        freeze_trip = (
            evaporator_wall_k <= self.config.coolant.freeze_point_k
            or (
                freeze_delay_condition
                and freeze_elapsed >= protection.freeze_trip_delay_s
            )
        )
        low_pressure_trip = low_pressure_pa <= self.config.refrigerant.low_pressure_trip_pa
        high_pressure_trip = high_pressure_pa >= self.config.refrigerant.high_pressure_trip_pa
        if low_flow_trip:
            alarms.append("low_flow_trip")
        if freeze_trip:
            alarms.append("freeze_trip")
        if low_pressure_trip:
            alarms.append("low_pressure_trip")
        if high_pressure_trip:
            alarms.append("high_pressure_trip")
        raw_trip = any(
            (low_flow_trip, freeze_trip, low_pressure_trip, high_pressure_trip)
        )
        if not protection.enabled:
            latched = False
            clear_elapsed = 0.0
        elif raw_trip:
            latched = True
            clear_elapsed = 0.0
        elif state.latched:
            clear_elapsed = 0.0 if alarms else state.clear_elapsed_s + dt
            latched = clear_elapsed < protection.restart_clear_delay_s
        else:
            latched = False
            clear_elapsed = 0.0 if alarms else state.clear_elapsed_s + dt
        trip = protection.enabled and latched
        if latched:
            alarms.append("protection_latched")
        return ProtectionDecision(
            ProtectionState(low_flow_elapsed, freeze_elapsed, clear_elapsed, latched),
            trip,
            tuple(dict.fromkeys(alarms)),
        )


@dataclass(frozen=True)
class ActuatorTargets:
    eev_target: float
    hot_gas_target: float
    heater_target_w: float
    compressor_request: bool
    compressor_speed_target: float = 1.0


@dataclass(frozen=True)
class RuntimeControlSample:
    pid: PIDResult
    actuators: ActuatorTargets
    compressor: CompressorDecision
    protection: ProtectionDecision
    integral_held: bool
    eev_superheat: EEVSuperheatResult | None = None


def map_temperature_demand(
    normalized_demand: float,
    temperature_error_k: float,
    compressor_running: bool,
    config: SimulationConfig,
) -> ActuatorTargets:
    _require_finite(
        normalized_demand=normalized_demand,
        temperature_error_k=temperature_error_k,
    )
    demand = min(max(normalized_demand, -1.0), 1.0)
    deadband = config.controller.deadband_k
    if demand > 0.0:
        eev = 0.12 + 0.88 * demand
        hot_gas = 0.0
        heater = 0.0
    elif demand < 0.0:
        eev = 0.08
        hot_gas = min(-demand, 1.0) if compressor_running else 0.0
        heater = 0.0 if compressor_running else min(-demand, 1.0) * config.controller.heater_max_w
    else:
        eev = 0.12
        hot_gas = 0.0
        heater = 0.0
    if temperature_error_k >= config.controller.compressor_start_error_k:
        request = True
    elif temperature_error_k <= config.controller.compressor_stop_error_k:
        request = False
    else:
        request = compressor_running
    if abs(temperature_error_k) <= deadband and demand < 0.0:
        heater = min(heater, 0.15 * config.controller.heater_max_w)
    speed_target = (
        config.compressor.minimum_speed_fraction
        + (1.0 - config.compressor.minimum_speed_fraction) * max(demand, 0.0)
    )
    return ActuatorTargets(eev, hot_gas, heater, request, speed_target)


def downstream_constraint_blocks_integral(
    *,
    error_k: float,
    pid_output: float,
    targets: ActuatorTargets,
    compressor_decision: CompressorDecision,
    eev_opening: float,
    hot_gas_opening: float,
    heater_output_w: float,
    compressor_speed_fraction: float,
    config: SimulationConfig,
) -> bool:
    """Return whether downstream limits block the error-driven command direction."""

    _require_finite(
        error_k=error_k,
        pid_output=pid_output,
        eev_target=targets.eev_target,
        hot_gas_target=targets.hot_gas_target,
        heater_target_w=targets.heater_target_w,
        compressor_elapsed_in_state_s=compressor_decision.state.elapsed_in_state_s,
        eev_opening=eev_opening,
        hot_gas_opening=hot_gas_opening,
        heater_output_w=heater_output_w,
        compressor_speed_fraction=compressor_speed_fraction,
    )
    tolerance = 1.0e-12
    if error_k * pid_output <= tolerance:
        return False

    cooling_demand = error_k > 0.0
    if compressor_decision.blocked:
        if (
            cooling_demand
            and targets.compressor_request
            and compressor_decision.reason == "minimum_off_time"
        ):
            return True
        if (
            not cooling_demand
            and not targets.compressor_request
            and compressor_decision.reason == "minimum_on_time"
        ):
            return True

    actuator_time_constant_s = config.valves.actuator_time_constant_s
    maximum_rate_per_s = config.valves.maximum_rate_per_s

    def rate_limited(target: float, current: float) -> bool:
        requested_rate = abs(target - current) / actuator_time_constant_s
        return (
            abs(target - current) > tolerance
            and requested_rate >= maximum_rate_per_s - tolerance
        )

    independent_eev = config.controller.eev_superheat.enabled
    if cooling_demand:
        actuator_rate_blocked = any(
            (
                (
                    not independent_eev
                    and targets.eev_target > eev_opening + tolerance
                    and rate_limited(targets.eev_target, eev_opening)
                ),
                targets.hot_gas_target < hot_gas_opening - tolerance
                and rate_limited(targets.hot_gas_target, hot_gas_opening),
            )
        )
        magnitude_blocked = pid_output >= 1.0 - tolerance
    else:
        actuator_rate_blocked = any(
            (
                (
                    not independent_eev
                    and targets.eev_target < eev_opening - tolerance
                    and rate_limited(targets.eev_target, eev_opening)
                ),
                targets.hot_gas_target > hot_gas_opening + tolerance
                and rate_limited(targets.hot_gas_target, hot_gas_opening),
            )
        )
        magnitude_blocked = pid_output <= -1.0 + tolerance
    return actuator_rate_blocked or magnitude_blocked


def advance_control_sample(
    config: SimulationConfig,
    *,
    pid_state: PIDState,
    compressor_state: CompressorRuntimeState,
    protection_state: ProtectionState,
    tank_temperature_k: float,
    flow_ratio: float,
    evaporator_wall_k: float,
    low_pressure_pa: float,
    high_pressure_pa: float,
    eev_opening: float,
    hot_gas_opening: float,
    heater_output_w: float,
    compressor_speed_fraction: float,
    dt_s: float,
    pid_controller: PIDController | None = None,
    compressor_machine: CompressorStateMachine | None = None,
    protection_monitor: ProtectionMonitor | None = None,
    eev_superheat_state: EEVSuperheatState | None = None,
    evaporator_superheat_k: float | None = None,
    eev_superheat_controller: EEVSuperheatController | None = None,
    compressor_request_override: bool | None = None,
) -> RuntimeControlSample:
    """Evaluate one sample from immutable pre-sample states and commit one result."""

    _require_finite(
        tank_temperature_k=tank_temperature_k,
        eev_opening=eev_opening,
        hot_gas_opening=hot_gas_opening,
        heater_output_w=heater_output_w,
        compressor_speed_fraction=compressor_speed_fraction,
        dt_s=dt_s,
    )
    pid = pid_controller or PIDController(config.controller)
    machine = compressor_machine or CompressorStateMachine(config.controller)
    protection = protection_monitor or ProtectionMonitor(config)
    protection_result = protection.update(
        protection_state,
        flow_ratio,
        evaporator_wall_k,
        low_pressure_pa,
        high_pressure_pa,
        dt_s,
    )
    error_k = tank_temperature_k - config.tank.setpoint_k

    pid_result = pid.update(
        error_k,
        tank_temperature_k,
        pid_state,
        dt_s,
        freeze_integral=protection_result.trip,
    )
    mapped = map_temperature_demand(
        pid_result.output,
        error_k,
        compressor_state.running,
        config,
    )
    thermostat_request = mapped.compressor_request
    if compressor_request_override is not None:
        mapped = replace(
            mapped,
            compressor_request=bool(compressor_request_override),
        )
    compressor_decision = machine.update(
        compressor_state,
        mapped.compressor_request,
        protection_result.trip,
        dt_s,
    )
    integral_held = protection_result.trip

    request_override_blocks_integral = bool(
        compressor_request_override is not None
        and bool(compressor_request_override) != thermostat_request
    )
    if not integral_held and (
        request_override_blocks_integral
        or downstream_constraint_blocks_integral(
            error_k=error_k,
            pid_output=pid_result.output,
            targets=mapped,
            compressor_decision=compressor_decision,
            eev_opening=eev_opening,
            hot_gas_opening=hot_gas_opening,
            heater_output_w=heater_output_w,
            compressor_speed_fraction=compressor_speed_fraction,
            config=config,
        )
    ):
        pid_result = pid.update(
            error_k,
            tank_temperature_k,
            pid_state,
            dt_s,
            freeze_integral=True,
        )
        mapped = map_temperature_demand(
            pid_result.output,
            error_k,
            compressor_state.running,
            config,
        )
        if compressor_request_override is not None:
            mapped = replace(
                mapped,
                compressor_request=bool(compressor_request_override),
            )
        compressor_decision = machine.update(
            compressor_state,
            mapped.compressor_request,
            protection_result.trip,
            dt_s,
        )
        integral_held = True

    if protection_result.trip:
        mapped = ActuatorTargets(
            eev_target=0.0,
            hot_gas_target=1.0 if compressor_decision.state.running else 0.0,
            heater_target_w=(
                config.controller.heater_max_w
                if "freeze_trip" in protection_result.alarms
                else 0.0
            ),
            compressor_request=False,
            compressor_speed_target=0.0,
        )

    eev_superheat_result: EEVSuperheatResult | None = None
    if config.controller.eev_superheat.enabled:
        if evaporator_superheat_k is None:
            raise ValueError(
                "evaporator_superheat_k is required when independent EEV control is enabled"
            )
        eev_state = eev_superheat_state or EEVSuperheatState()
        eev_controller = eev_superheat_controller or EEVSuperheatController(
            config.controller.eev_superheat
        )
        eev_superheat_result = eev_controller.update(
            evaporator_superheat_k,
            eev_state,
            dt_s,
            compressor_running=compressor_decision.state.running,
            safety_trip=protection_result.trip,
        )
        mapped = replace(
            mapped,
            eev_target=eev_superheat_result.target_opening,
        )

    return RuntimeControlSample(
        pid=pid_result,
        actuators=mapped,
        compressor=compressor_decision,
        protection=protection_result,
        integral_held=integral_held,
        eev_superheat=eev_superheat_result,
    )
