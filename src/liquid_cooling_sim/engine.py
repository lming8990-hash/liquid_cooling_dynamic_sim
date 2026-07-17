"""Hybrid transient simulation engine and public result types."""

from __future__ import annotations

from dataclasses import dataclass, fields
from math import exp, isfinite
from time import perf_counter
from typing import Callable

import numpy as np
import pandas as pd
from pydantic import Field

from .components import CompressorModel, PumpModel, ThermoState, ValveModel
from .config import ScenarioId, SimulationConfig, StrictModel
from .controls import (
    ActuatorTargets,
    CompressorRuntimeState,
    CompressorStateMachine,
    PIDController,
    PIDState,
    ProtectionMonitor,
    ProtectionState,
    advance_control_sample,
)
from .moving_boundary import (
    InventoryFlows,
    MovingBoundaryModel,
    MovingBoundaryState,
    MovingBoundaryTargets,
)
from .properties import CoolPropRefrigerantBackend, CoolantPropertyBackend, PropertyError

try:  # SciPy supplies the supported integrators and nonlinear projection routine.
    from scipy.integrate import solve_ivp
    from scipy.optimize import least_squares
except ImportError:  # pragma: no cover - exercised only during incomplete installations
    solve_ivp = None
    least_squares = None


_MINIMUM_LOW_PRESSURE_PA = 50_000.0
_MINIMUM_PRESSURE_RATIO = 1.001
_MINIMUM_HIGH_PRESSURE_HEADROOM_PA = 500_000.0


def _runtime_high_pressure_ceiling_pa(
    config: SimulationConfig,
    maximum_saturation_pressure_pa: float | None = None,
) -> float:
    """Return a finite numerical ceiling with room above the sampled safety trip.

    Runtime states retain at least 0.5 MPa or 25% headroom above the configured
    trip.  This bound protects property/solver calls without masking the trip.
    """

    trip_pa = config.refrigerant.high_pressure_trip_pa
    headroom_pa = max(_MINIMUM_HIGH_PRESSURE_HEADROOM_PA, 0.25 * trip_pa)
    maximum = float(np.finfo(float).max)
    ceiling_pa = (
        trip_pa + headroom_pa
        if trip_pa <= maximum - headroom_pa
        else maximum
    )
    if maximum_saturation_pressure_pa is not None:
        if (
            not isfinite(maximum_saturation_pressure_pa)
            or maximum_saturation_pressure_pa <= trip_pa
        ):
            raise ValueError(
                f"configured high-pressure trip {trip_pa:g} Pa is outside "
                f"refrigerant {config.refrigerant.name!r} model's supported "
                "saturation-pressure ceiling "
                f"{maximum_saturation_pressure_pa:g} Pa"
            )
        ceiling_pa = min(ceiling_pa, maximum_saturation_pressure_pa)
    if not isfinite(ceiling_pa) or ceiling_pa <= trip_pa:
        raise ValueError("high-pressure trip leaves no finite numerical headroom")
    return ceiling_pa


class ScenarioSpec(StrictModel):
    id: ScenarioId
    duration_s: float | None = Field(default=None, gt=0.0)
    event_time_s: float | None = Field(default=None, ge=0.0)
    load_start_fraction: float = Field(default=0.50, ge=0.0, le=2.0)
    load_end_fraction: float = Field(default=1.00, ge=0.0, le=2.0)
    tank_volume_multiplier: float = Field(default=1.0, gt=0.0)
    minimum_time_multiplier: float = Field(default=1.0, ge=0.0)
    kp_multiplier: float = Field(default=1.0, ge=0.0)
    ki_multiplier: float = Field(default=1.0, ge=0.0)
    kd_multiplier: float = Field(default=1.0, ge=0.0)
    low_flow_ratio: float = Field(default=0.40, gt=0.0, le=1.0)
    protection_enabled: bool | None = None
    setpoint_k: float | None = Field(default=None, gt=150.0, lt=450.0)
    label: str = ""


def event_window_samples(
    times: np.ndarray,
    values: np.ndarray,
    event_time_s: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice samples at an event, interpolating a missing boundary sample."""

    if event_time_s is None or not times.size:
        return times, values
    first_after = int(np.searchsorted(times, event_time_s, side="left"))
    if first_after >= times.size:
        return times[:0], values[:0]
    if first_after == 0 or times[first_after] == event_time_s:
        return times[first_after:], values[first_after:]
    before = first_after - 1
    fraction = (event_time_s - times[before]) / (times[first_after] - times[before])
    boundary_value = values[before] + fraction * (values[first_after] - values[before])
    return (
        np.concatenate(([event_time_s], times[first_after:])),
        np.concatenate(([boundary_value], values[first_after:])),
    )


def event_window_recovery_time_s(
    metric_times: np.ndarray,
    metric_error: np.ndarray,
    event_time_s: float | None,
    band_k: float,
) -> float:
    """Return recovery from the same resolved/interpolated event window as KPIs."""

    if event_time_s is None or not metric_times.size or not metric_error.size:
        return float("nan")
    peak_index = int(np.argmax(np.abs(metric_error)))
    recovered = np.flatnonzero(
        (np.arange(metric_times.size) >= peak_index)
        & (np.abs(metric_error) <= band_k)
    )
    if not recovered.size:
        return float("nan")
    return float(metric_times[recovered[0]] - event_time_s)


def saved_sample_stable_time_s(
    times: np.ndarray,
    in_band: np.ndarray,
    dwell_s: float,
) -> float:
    """Return sampled dwell start, including the first sample at/after its horizon."""

    for index in np.flatnonzero(in_band):
        horizon_index = int(
            np.searchsorted(times, times[index] + dwell_s, side="left")
        )
        if horizon_index >= times.size:
            continue
        if bool(np.all(in_band[index : horizon_index + 1])):
            return float(times[index])
    return float("nan")


def build_effective_config(
    config: SimulationConfig,
    scenario: ScenarioSpec,
) -> SimulationConfig:
    """Return a deep-copied configuration with scenario overrides applied."""

    effective = config.model_copy(deep=True)
    if scenario.duration_s is not None:
        effective.solver.duration_s = scenario.duration_s
    effective.tank.volume_m3 *= scenario.tank_volume_multiplier
    effective.controller.min_on_s *= scenario.minimum_time_multiplier
    effective.controller.min_off_s *= scenario.minimum_time_multiplier
    effective.controller.kp_per_k *= scenario.kp_multiplier
    effective.controller.ki_per_k_s *= scenario.ki_multiplier
    effective.controller.kd_s_per_k *= scenario.kd_multiplier
    if scenario.protection_enabled is not None:
        effective.protection.enabled = scenario.protection_enabled
    if scenario.setpoint_k is not None:
        effective.tank.setpoint_k = scenario.setpoint_k
    return effective


@dataclass(frozen=True)
class EventRecord:
    time_s: float
    code: str
    severity: str
    message: str


@dataclass(frozen=True)
class SolverDiagnostics:
    success: bool
    message: str
    method: str
    fallback_used: bool
    function_evaluations: int
    runtime_s: float
    mass_drift_fraction: float
    energy_residual_fraction: float
    configured_charge_error_fraction: float
    warnings: tuple[str, ...] = ()
    maximum_pre_projection_mass_error_fraction: float = 0.0
    maximum_pre_projection_energy_error_fraction: float = 0.0
    maximum_projection_correction_norm: float = 0.0


@dataclass(frozen=True)
class SimulationResult:
    time_series: pd.DataFrame
    summary: dict[str, float | str | bool | None]
    events: list[EventRecord]
    diagnostics: SolverDiagnostics


@dataclass(frozen=True)
class _ContinuousState:
    tank_temperature_k: float
    load_temperature_k: float
    evaporator_wall_two_phase_k: float
    evaporator_wall_superheat_k: float
    condenser_wall_superheat_k: float
    condenser_wall_two_phase_k: float
    condenser_wall_subcool_k: float
    flow_m3_s: float
    low_pressure_pa: float
    high_pressure_pa: float
    evaporator_two_phase_fraction: float
    evaporator_superheat_k: float
    condenser_superheat_fraction: float
    condenser_two_phase_fraction: float
    condenser_subcool_k: float
    eev_opening: float
    hot_gas_opening: float
    heater_output_w: float
    compressor_speed_fraction: float

    def as_array(self) -> np.ndarray:
        return np.asarray([getattr(self, item.name) for item in fields(self)], dtype=float)

    @classmethod
    def from_array(cls, values: np.ndarray) -> "_ContinuousState":
        return cls(*(float(value) for value in values))

    def moving_boundary(self) -> MovingBoundaryState:
        return MovingBoundaryState(
            self.low_pressure_pa,
            self.high_pressure_pa,
            self.evaporator_two_phase_fraction,
            self.evaporator_superheat_k,
            self.condenser_superheat_fraction,
            self.condenser_two_phase_fraction,
            self.condenser_subcool_k,
        )


@dataclass(frozen=True)
class _RuntimeCommand:
    actuators: ActuatorTargets
    compressor_running: bool
    pid_output: float
    alarms: tuple[str, ...]
    compressor_request_blocked: bool = False
    compressor_lockout_remaining_s: float = 0.0


@dataclass(frozen=True)
class _Physics:
    derivative: np.ndarray
    compressor_power_w: float
    compressor_refrigerant_power_w: float
    load_power_w: float
    evaporator_heat_w: float
    condenser_refrigerant_heat_w: float
    condenser_air_heat_w: float
    ambient_tank_heat_w: float
    refrigerant_mass_kg: float
    refrigerant_energy_j: float
    coolant_density_kg_m3: float
    coolant_cp_j_kg_k: float
    coolant_enthalpy_j_kg: float
    mass_balance_residual_kg_s: float
    energy_balance_residual_w: float
    compressor_suction_state: ThermoState
    compressor_discharge_state: ThermoState
    condenser_outlet_state: ThermoState
    compressor_refrigerant_mass_flow_kg_s: float
    eev_refrigerant_mass_flow_kg_s: float
    hot_gas_bypass_mass_flow_kg_s: float
    pressure_equalization_mass_flow_kg_s: float
    evaporating_saturation_temperature_k: float
    condensing_saturation_temperature_k: float


class _IntegrationFailure(RuntimeError):
    def __init__(
        self,
        messages: tuple[str, ...],
        attempted_methods: tuple[str, ...],
        function_evaluations: int,
        failure_time_s: float,
    ) -> None:
        super().__init__("; ".join(messages))
        self.messages = messages
        self.attempted_methods = attempted_methods
        self.function_evaluations = function_evaluations
        self.failure_time_s = failure_time_s
        self.fallback_used = len(attempted_methods) > 1


class SimulationEngine:
    """Run a validated configuration and scenario into a reproducible result."""

    def run(self, config: SimulationConfig, scenario: ScenarioSpec) -> SimulationResult:
        started = perf_counter()
        try:
            run_config = build_effective_config(config, scenario)
        except ValueError as exc:
            return self._initialization_failure_result(started, exc)
        duration = run_config.solver.duration_s
        event_time = (
            scenario.event_time_s
            if scenario.event_time_s is not None
            else duration * 0.5
        )
        time_tolerance_s = 1.0e-12
        if scenario.id in {
            ScenarioId.LOAD_STEP,
            ScenarioId.TANK_SWEEP,
            ScenarioId.PID_COMPARE,
        }:
            one_time_event_code = "load_step"
            one_time_event_message = "scenario load changed to its post-event level"
        elif scenario.id == ScenarioId.LOW_FLOW_FREEZE:
            one_time_event_code = "flow_resistance_step"
            one_time_event_message = (
                "scenario flow resistance changed to its post-event level"
            )
        else:
            one_time_event_code = None
            one_time_event_message = ""
        resolved_event_time_s = (
            float(event_time) if one_time_event_code is not None else None
        )
        one_time_event_in_run = (
            one_time_event_code is not None
            and event_time <= duration
        )
        scenario_event_occurred = bool(
            one_time_event_in_run and event_time == 0.0
        )
        scenario_event_recorded = False
        try:
            refrigerant = CoolPropRefrigerantBackend(run_config.refrigerant.name)
            coolant = CoolantPropertyBackend(run_config.coolant.name)
        except PropertyError as exc:
            return self._initialization_failure_result(
                started,
                exc,
                resolved_event_time_s,
            )
        try:
            high_pressure_ceiling_pa = _runtime_high_pressure_ceiling_pa(
                run_config,
                getattr(refrigerant, "maximum_saturation_pressure_pa", None),
            )
        except ValueError as exc:
            return self._initialization_failure_result(
                started,
                exc,
                resolved_event_time_s,
            )
        moving = MovingBoundaryModel(run_config, refrigerant)
        pump = PumpModel(run_config.pump)
        compressor = CompressorModel(run_config.compressor)
        eev = ValveModel(
            run_config.valves.eev_flow_coefficient,
            run_config.valves.leakage_fraction,
        )
        hot_gas = ValveModel(run_config.valves.hot_gas_flow_coefficient, 0.0)

        initially_running = scenario.id != ScenarioId.STARTUP_COOLDOWN
        try:
            configured_charge = run_config.refrigerant.charge_kg
            if not isfinite(configured_charge) or configured_charge <= 0.0:
                raise ValueError(
                    f"requested charge {configured_charge:g} kg: initial inventory is "
                    "infeasible because charge must be finite and positive"
                )
            state = self._initial_state(
                run_config,
                moving,
                initially_running,
                scenario.load_start_fraction,
                high_pressure_ceiling_pa,
                coolant,
            )
            initial_inventory = moving.inventory(state.moving_boundary())
            actual_initial_mass = (
                initial_inventory.low_mass_kg + initial_inventory.high_mass_kg
            )
            configured_charge_error = (
                actual_initial_mass - configured_charge
            ) / configured_charge
            if abs(configured_charge_error) > 2.0e-4:
                raise ValueError(
                    f"requested charge {configured_charge:g} kg: initial inventory is "
                    "infeasible within model/configuration bounds"
                )
            target_refrigerant_energy = (
                initial_inventory.low_energy_j + initial_inventory.high_energy_j
            )
            initial_coolant_state = coolant.state_tp(
                state.tank_temperature_k,
                run_config.coolant.reference_pressure_pa,
            )
            coolant_mass_kg = (
                initial_coolant_state.density_kg_m3
                * run_config.tank.volume_m3
            )
        except (PropertyError, FloatingPointError, ValueError) as exc:
            return self._initialization_failure_result(
                started,
                exc,
                resolved_event_time_s,
            )

        initial_mass = configured_charge

        pid = PIDController(run_config.controller)
        initial_pid_output = 0.35 if initially_running else 0.0
        pid_state = PIDState(
            integral=(
                initial_pid_output / run_config.controller.ki_per_k_s
                if run_config.controller.ki_per_k_s > 0.0
                else 0.0
            ),
            previous_measurement_k=state.tank_temperature_k,
        )
        compressor_machine = CompressorStateMachine(run_config.controller)
        compressor_state = CompressorRuntimeState(
            running=initially_running,
            elapsed_in_state_s=(
                run_config.controller.min_on_s
                if initially_running
                else run_config.controller.min_off_s
            ),
        )
        protection = ProtectionMonitor(run_config)
        protection_state = ProtectionState()
        command = _RuntimeCommand(
            ActuatorTargets(
                state.eev_opening,
                0.0,
                0.0,
                initially_running,
            ),
            initially_running,
            initial_pid_output,
            (),
        )

        events: list[EventRecord] = []
        rows: list[dict[str, float | bool | str]] = []
        warnings: list[str] = []
        function_evaluations = 0
        fallback_used = False
        methods_used: list[str] = []
        success = True
        message = "completed"
        t = 0.0
        next_output = 0.0
        cumulative_boundary_energy_j = 0.0
        last_alarm_set: set[str] = set()
        last_lockout_reason = ""
        previous_zone_mode = moving.mode_signature(state.moving_boundary())
        model_limit_events_recorded: set[str] = set()
        maximum_pre_projection_mass_error_fraction = 0.0
        maximum_pre_projection_energy_error_fraction = 0.0
        maximum_projection_correction_norm = 0.0
        latest_pre_projection_mass_error_fraction = 0.0
        latest_pre_projection_energy_error_fraction = 0.0
        latest_projection_correction_norm = 0.0
        last_control_sample_time_s = 0.0

        def record_scenario_event() -> None:
            nonlocal scenario_event_occurred, scenario_event_recorded
            if not one_time_event_in_run or scenario_event_recorded:
                return
            events.append(
                EventRecord(
                    event_time,
                    one_time_event_code or "",
                    "info",
                    one_time_event_message,
                )
            )
            scenario_event_occurred = True
            scenario_event_recorded = True

        def record_model_state_limit(
            code: str,
            label: str,
            requested_k: float,
            applied_k: float,
            sample_time_s: float,
        ) -> None:
            if code in model_limit_events_recorded:
                return
            model_limit_events_recorded.add(code)
            detail = (
                f"{label}请求值 {requested_k:.3f} K 超出当前冷媒/缩减模型状态域，"
                f"已按 {applied_k:.3f} K 守恒重映射；冷媒为 "
                f"{run_config.refrigerant.name}。该段仅用于趋势诊断，需重新标定"
                "充注量、阀、压缩机和换热参数。"
            )
            warnings.append(detail)
            events.append(EventRecord(sample_time_s, code, "warning", detail))

        def physics(time_s: float, values: np.ndarray) -> _Physics:
            return self._physics(
                time_s,
                values,
                command,
                run_config,
                scenario,
                event_time,
                moving,
                coolant,
                refrigerant,
                pump,
                compressor,
                eev,
                hot_gas,
                coolant_mass_kg,
                scenario_event_occurred=scenario_event_occurred,
                high_pressure_ceiling_pa=high_pressure_ceiling_pa,
            )

        def commit_control_sample(control_sample, sample_time_s: float) -> None:
            nonlocal protection_state, last_alarm_set
            nonlocal pid_state, compressor_state, last_lockout_reason, command

            protection_result = control_sample.protection
            protection_state = protection_result.state
            current_alarm_set = set(protection_result.alarms)
            for alarm in sorted(current_alarm_set - last_alarm_set):
                events.append(
                    EventRecord(
                        sample_time_s,
                        alarm,
                        "warning",
                        self._alarm_message(alarm),
                    )
                )
            last_alarm_set = current_alarm_set

            pid_result = control_sample.pid
            pid_state = pid_result.state
            mapped = control_sample.actuators
            decision = control_sample.compressor
            compressor_state = decision.state
            lockout_remaining_s = 0.0
            if decision.blocked:
                lockout_limit_s = (
                    run_config.controller.min_on_s
                    if compressor_state.running
                    else run_config.controller.min_off_s
                )
                lockout_remaining_s = max(
                    lockout_limit_s - compressor_state.elapsed_in_state_s,
                    0.0,
                )
                if decision.reason != last_lockout_reason:
                    events.append(
                        EventRecord(
                            sample_time_s,
                            decision.reason,
                            "info",
                            f"压缩机请求被锁定，剩余 {lockout_remaining_s:.1f} s",
                        )
                    )
                last_lockout_reason = decision.reason
            else:
                last_lockout_reason = ""
            if decision.changed:
                events.append(
                    EventRecord(
                        sample_time_s,
                        decision.reason,
                        "trip" if decision.reason == "safety_trip" else "info",
                        (
                            "压缩机保护停机"
                            if decision.reason == "safety_trip"
                            else "压缩机状态切换"
                        ),
                    )
                )
            command = _RuntimeCommand(
                mapped,
                compressor_state.running,
                pid_result.output,
                protection_result.alarms,
                decision.blocked,
                lockout_remaining_s,
            )

        try:
            initial_physics = physics(0.0, state.as_array())
            initialization_derivative_norm = self._scaled_derivative_norm(
                initial_physics.derivative,
                run_config,
            )
            initialization_steady = bool(
                scenario.id == ScenarioId.STARTUP_COOLDOWN
                or initialization_derivative_norm <= 2.0e-2
            )
            if scenario.id != ScenarioId.STARTUP_COOLDOWN and not initialization_steady:
                detail = (
                    "非启动工况初态未满足闭环零导数条件：缩放导数无穷范数 "
                    f"{initialization_derivative_norm:.3e} s⁻¹。结果包含初始化松弛，"
                    "阶跃前窗口不得解释为已验证稳态。"
                )
                warnings.append(detail)
                events.append(
                    EventRecord(
                        0.0,
                        "initialization_not_steady",
                        "warning",
                        detail,
                    )
                )
            rows.append(
                self._row(
                    0.0,
                    state,
                    command,
                    initial_physics,
                    moving,
                    initial_mass,
                    run_config,
                    cumulative_boundary_energy_j,
                    target_refrigerant_energy,
                    coolant_mass_kg,
                )
            )
            if scenario_event_occurred:
                record_scenario_event()
            next_output = run_config.solver.output_period_s

            while t < duration - 1.0e-12:
                interval = min(run_config.controller.control_period_s, duration - t)
                if (
                    one_time_event_in_run
                    and not scenario_event_recorded
                    and t + time_tolerance_s >= event_time
                ):
                    record_scenario_event()
                flow_ratio = state.flow_m3_s / run_config.pump.nominal_flow_m3_s
                control_dt_s = max(t - last_control_sample_time_s, 0.0)
                control_sample = advance_control_sample(
                    run_config,
                    pid_state=pid_state,
                    compressor_state=compressor_state,
                    protection_state=protection_state,
                    tank_temperature_k=state.tank_temperature_k,
                    flow_ratio=flow_ratio,
                    evaporator_wall_k=min(
                        state.evaporator_wall_two_phase_k,
                        state.evaporator_wall_superheat_k,
                    ),
                    low_pressure_pa=state.low_pressure_pa,
                    high_pressure_pa=state.high_pressure_pa,
                    eev_opening=state.eev_opening,
                    hot_gas_opening=state.hot_gas_opening,
                    heater_output_w=state.heater_output_w,
                    compressor_speed_fraction=state.compressor_speed_fraction,
                    dt_s=control_dt_s,
                    pid_controller=pid,
                    compressor_machine=compressor_machine,
                    protection_monitor=protection,
                )
                commit_control_sample(control_sample, t)
                last_control_sample_time_s = t

                control_start_time = t
                target_time = control_start_time + interval
                projection_reference = state
                segment_ends = [target_time]
                if (
                    one_time_event_in_run
                    and not scenario_event_recorded
                    and control_start_time + time_tolerance_s < event_time
                    and event_time < target_time - time_tolerance_s
                ):
                    segment_ends = [event_time, target_time]
                values = state.as_array()
                interval_boundary_energy_j = 0.0
                interval_refrigerant_energy_j = 0.0
                for segment_end in segment_ends:
                    requested_output_times: list[float] = []
                    candidate_output = next_output
                    include_segment_endpoint = segment_end < target_time - time_tolerance_s
                    while candidate_output < segment_end - time_tolerance_s or (
                        include_segment_endpoint
                        and candidate_output <= segment_end + time_tolerance_s
                    ):
                        if candidate_output > t + time_tolerance_s:
                            requested_output_times.append(float(candidate_output))
                        candidate_output += run_config.solver.output_period_s
                    (
                        values,
                        attempted_methods,
                        retried,
                        evaluations,
                        segment_boundary_energy_j,
                        segment_refrigerant_energy_j,
                        saved_points,
                    ) = self._integrate_interval(
                        physics,
                        t,
                        segment_end,
                        values,
                        run_config,
                        requested_output_times,
                    )
                    for (
                        sample_time_s,
                        sample_values,
                        sample_boundary_energy_j,
                        sample_refrigerant_energy_j,
                    ) in saved_points:
                        sample_state = self._sanitize(
                            _ContinuousState.from_array(sample_values),
                            run_config,
                            high_pressure_ceiling_pa,
                            moving,
                        )
                        sample_physics = physics(sample_time_s, sample_state.as_array())
                        sample_inventory = moving.inventory(sample_state.moving_boundary())
                        sample_mass_error = (
                            sample_inventory.low_mass_kg
                            + sample_inventory.high_mass_kg
                            - initial_mass
                        ) / initial_mass
                        sample_energy_error = (
                            sample_inventory.low_energy_j
                            + sample_inventory.high_energy_j
                            - (
                                target_refrigerant_energy
                                + interval_refrigerant_energy_j
                                + sample_refrigerant_energy_j
                            )
                        ) / max(
                            abs(
                                target_refrigerant_energy
                                + interval_refrigerant_energy_j
                                + sample_refrigerant_energy_j
                            ),
                            1.0,
                        )
                        rows.append(
                            self._row(
                                sample_time_s,
                                sample_state,
                                command,
                                sample_physics,
                                moving,
                                initial_mass,
                                run_config,
                                cumulative_boundary_energy_j
                                + interval_boundary_energy_j
                                + sample_boundary_energy_j,
                                target_refrigerant_energy
                                + interval_refrigerant_energy_j
                                + sample_refrigerant_energy_j,
                                coolant_mass_kg,
                                sample_mass_error,
                                sample_energy_error,
                                0.0,
                            )
                        )
                        while next_output <= sample_time_s + time_tolerance_s:
                            next_output += run_config.solver.output_period_s
                    function_evaluations += evaluations
                    fallback_used = fallback_used or retried
                    methods_used.extend(attempted_methods)
                    interval_boundary_energy_j += segment_boundary_energy_j
                    interval_refrigerant_energy_j += segment_refrigerant_energy_j
                    t = segment_end
                    if (
                        one_time_event_in_run
                        and not scenario_event_recorded
                        and t + time_tolerance_s >= event_time
                    ):
                        record_scenario_event()
                unprojected_state = _ContinuousState.from_array(values)
                state = self._sanitize(
                    unprojected_state,
                    run_config,
                    high_pressure_ceiling_pa,
                    moving,
                )
                if (
                    unprojected_state.evaporator_superheat_k
                    > state.evaporator_superheat_k + 1.0e-7
                ):
                    record_model_state_limit(
                        "evaporator_superheat_model_limit",
                        "蒸发器过热度",
                        unprojected_state.evaporator_superheat_k,
                        state.evaporator_superheat_k,
                        t,
                    )
                if (
                    unprojected_state.condenser_subcool_k
                    > state.condenser_subcool_k + 1.0e-7
                ):
                    record_model_state_limit(
                        "condenser_subcool_model_limit",
                        "冷凝器过冷度",
                        unprojected_state.condenser_subcool_k,
                        state.condenser_subcool_k,
                        t,
                    )
                target_refrigerant_energy += interval_refrigerant_energy_j
                cumulative_boundary_energy_j += interval_boundary_energy_j
                pre_projection_state = state
                pre_projection_inventory = moving.inventory(
                    pre_projection_state.moving_boundary()
                )
                latest_pre_projection_mass_error_fraction = (
                    pre_projection_inventory.low_mass_kg
                    + pre_projection_inventory.high_mass_kg
                    - initial_mass
                ) / initial_mass
                latest_pre_projection_energy_error_fraction = (
                    pre_projection_inventory.low_energy_j
                    + pre_projection_inventory.high_energy_j
                    - target_refrigerant_energy
                ) / max(abs(target_refrigerant_energy), 1.0)
                state = self._sanitize(
                    self._project_charge(
                        state,
                        moving,
                        initial_mass,
                        run_config,
                        target_refrigerant_energy,
                        projection_reference,
                        high_pressure_ceiling_pa,
                    ),
                    run_config,
                    high_pressure_ceiling_pa,
                    moving,
                )
                correction_scale = np.asarray(
                    [1.0e6, 1.0e6, 1.0, 10.0, 1.0, 1.0, 10.0],
                    dtype=float,
                )
                latest_projection_correction_norm = float(
                    np.linalg.norm(
                        (
                            state.moving_boundary().as_array()
                            - pre_projection_state.moving_boundary().as_array()
                        )
                        / correction_scale
                    )
                )
                maximum_pre_projection_mass_error_fraction = max(
                    maximum_pre_projection_mass_error_fraction,
                    abs(latest_pre_projection_mass_error_fraction),
                )
                maximum_pre_projection_energy_error_fraction = max(
                    maximum_pre_projection_energy_error_fraction,
                    abs(latest_pre_projection_energy_error_fraction),
                )
                maximum_projection_correction_norm = max(
                    maximum_projection_correction_norm,
                    latest_projection_correction_norm,
                )
                projected_inventory = moving.inventory(state.moving_boundary())
                projected_mass = (
                    projected_inventory.low_mass_kg + projected_inventory.high_mass_kg
                )
                projected_error = (projected_mass - initial_mass) / initial_mass
                if not isfinite(projected_error) or abs(projected_error) > 2.0e-4:
                    raise RuntimeError(
                        f"requested charge {initial_mass:g} kg: charge projection failed "
                        f"with relative mass error {projected_error:.6g}"
                    )
                if t + time_tolerance_s >= duration and not protection_state.latched:
                    endpoint_sample = advance_control_sample(
                        run_config,
                        pid_state=pid_state,
                        compressor_state=compressor_state,
                        protection_state=protection_state,
                        tank_temperature_k=state.tank_temperature_k,
                        flow_ratio=(
                            state.flow_m3_s / run_config.pump.nominal_flow_m3_s
                        ),
                        evaporator_wall_k=min(
                            state.evaporator_wall_two_phase_k,
                            state.evaporator_wall_superheat_k,
                        ),
                        low_pressure_pa=state.low_pressure_pa,
                        high_pressure_pa=state.high_pressure_pa,
                        eev_opening=state.eev_opening,
                        hot_gas_opening=state.hot_gas_opening,
                        heater_output_w=state.heater_output_w,
                        compressor_speed_fraction=state.compressor_speed_fraction,
                        dt_s=max(t - last_control_sample_time_s, 0.0),
                        pid_controller=pid,
                        compressor_machine=compressor_machine,
                        protection_monitor=protection,
                    )
                    if endpoint_sample.protection.trip:
                        commit_control_sample(endpoint_sample, t)
                current_zone_mode = moving.mode_signature(state.moving_boundary())
                if current_zone_mode != previous_zone_mode:
                    events.append(
                        EventRecord(
                            target_time,
                            "zone_mode_switch",
                            "info",
                            f"经验固定分区状态 {previous_zone_mode} → {current_zone_mode}",
                        )
                    )
                    previous_zone_mode = current_zone_mode
                if t + 1.0e-9 >= next_output or t + 1.0e-9 >= duration:
                    observed = physics(t, state.as_array())
                    rows.append(
                        self._row(
                            t,
                            state,
                            command,
                            observed,
                            moving,
                            initial_mass,
                            run_config,
                            cumulative_boundary_energy_j,
                            target_refrigerant_energy,
                            coolant_mass_kg,
                            latest_pre_projection_mass_error_fraction,
                            latest_pre_projection_energy_error_fraction,
                            latest_projection_correction_norm,
                        )
                    )
                    while next_output <= t + 1.0e-9:
                        next_output += run_config.solver.output_period_s
        except _IntegrationFailure as exc:
            success = False
            function_evaluations += exc.function_evaluations
            fallback_used = fallback_used or exc.fallback_used
            methods_used.extend(exc.attempted_methods)
            t = exc.failure_time_s
            message = f"simulation stopped at {t:.12g} s: {exc}"
            events.append(EventRecord(t, "solver_failure", "error", message))
        except (PropertyError, FloatingPointError, ValueError, RuntimeError) as exc:
            success = False
            message = f"simulation stopped: {exc}"
            events.append(EventRecord(t, "solver_failure", "error", message))

        events.sort(key=lambda event: event.time_s)
        if success and model_limit_events_recorded:
            message = "completed with model-state limits; see warnings and events"
        frame = pd.DataFrame(rows)
        mass_drift = 0.0
        energy_residual = 0.0
        if not frame.empty:
            mass_drift = float(frame["mass_drift_fraction"].iloc[-1])
            if len(frame) > 1:
                time_values = frame["time_s"].to_numpy(dtype=float)
                boundary_energy = float(frame["cumulative_boundary_energy_j"].iloc[-1])
                stored_change = float(
                    frame["stored_energy_j"].iloc[-1] - frame["stored_energy_j"].iloc[0]
                )
                energy_residual = (stored_change - boundary_energy) / max(
                    abs(boundary_energy), abs(stored_change), 1.0
                )
        runtime = perf_counter() - started
        method_label = "+".join(dict.fromkeys(methods_used)) if methods_used else "none"
        diagnostics = SolverDiagnostics(
            success=success,
            message=message,
            method=method_label,
            fallback_used=fallback_used,
            function_evaluations=function_evaluations,
            runtime_s=runtime,
            mass_drift_fraction=mass_drift,
            energy_residual_fraction=energy_residual,
            configured_charge_error_fraction=configured_charge_error,
            warnings=tuple(dict.fromkeys(warnings)),
            maximum_pre_projection_mass_error_fraction=(
                maximum_pre_projection_mass_error_fraction
            ),
            maximum_pre_projection_energy_error_fraction=(
                maximum_pre_projection_energy_error_fraction
            ),
            maximum_projection_correction_norm=maximum_projection_correction_norm,
        )
        summary = self._summary(frame, events, run_config, resolved_event_time_s)
        summary["model_state_limit_active"] = bool(model_limit_events_recorded)
        summary["maximum_pre_projection_mass_error_fraction"] = (
            maximum_pre_projection_mass_error_fraction
        )
        summary["maximum_pre_projection_energy_error_fraction"] = (
            maximum_pre_projection_energy_error_fraction
        )
        summary["maximum_projection_correction_norm"] = (
            maximum_projection_correction_norm
        )
        summary["initialization_derivative_scaled_inf_norm"] = (
            initialization_derivative_norm if "initialization_derivative_norm" in locals() else None
        )
        summary["initialization_steady"] = (
            initialization_steady if "initialization_steady" in locals() else False
        )
        summary["completed"] = bool(
            success and t + time_tolerance_s >= duration
        )
        return SimulationResult(frame, summary, events, diagnostics)

    @staticmethod
    def _initialization_failure_result(
        started: float,
        error: PropertyError | FloatingPointError | ValueError,
        resolved_event_time_s: float | None = None,
    ) -> SimulationResult:
        message = f"simulation stopped: {error}"
        events = [EventRecord(0.0, "solver_failure", "error", message)]
        diagnostics = SolverDiagnostics(
            success=False,
            message=message,
            method="none",
            fallback_used=False,
            function_evaluations=0,
            runtime_s=perf_counter() - started,
            mass_drift_fraction=0.0,
            energy_residual_fraction=0.0,
            configured_charge_error_fraction=float("nan"),
        )
        return SimulationResult(
            pd.DataFrame(),
            {
                "completed": False,
                "rows": 0.0,
                "resolved_event_time_s": resolved_event_time_s,
            },
            events,
            diagnostics,
        )

    @staticmethod
    def _initial_state(
        config: SimulationConfig,
        moving: MovingBoundaryModel,
        running: bool = False,
        load_fraction: float = 0.5,
        high_pressure_ceiling_pa: float | None = None,
        coolant: CoolantPropertyBackend | None = None,
    ) -> _ContinuousState:
        refrigerant_state = SimulationEngine._matched_initial_refrigerant_state(
            config,
            moving,
            running,
        )
        tank_temperature_k = (
            config.tank.setpoint_k if running else config.tank.initial_temperature_k
        )
        load_power_w = config.load.rated_power_w * load_fraction
        if coolant is None:
            coolant_density_kg_m3 = config.coolant.fallback_density_kg_m3
            coolant_cp_j_kg_k = config.coolant.fallback_cp_j_kg_k
        else:
            initial_coolant = coolant.state_tp(
                tank_temperature_k,
                config.coolant.reference_pressure_pa,
            )
            coolant_density_kg_m3 = initial_coolant.density_kg_m3
            coolant_cp_j_kg_k = initial_coolant.cp_j_kg_k
        capacity_rate_w_k = max(
            coolant_density_kg_m3
            * config.pump.nominal_flow_m3_s
            * coolant_cp_j_kg_k,
            1.0,
        )
        load_effectiveness = 1.0 - exp(
            -config.load.coolant_ua_w_k / capacity_rate_w_k
        )
        load_temperature_k = tank_temperature_k + (
            load_power_w / max(capacity_rate_w_k * load_effectiveness, 1.0)
            if running
            else 2.0
        )
        return_temperature_k = tank_temperature_k + (
            load_power_w / capacity_rate_w_k if running else 0.0
        )
        evaporator_ua_w_k = (
            config.evaporator.ua_two_phase_w_k
            * refrigerant_state.evaporator_two_phase_fraction
            + config.evaporator.ua_single_phase_w_k
            * (1.0 - refrigerant_state.evaporator_two_phase_fraction)
        )
        evaporator_wall_k = return_temperature_k - (
            load_power_w / max(evaporator_ua_w_k, 1.0) if running else 3.0
        )
        condenser_wall_rise_k = (
            1.25 * load_power_w
            / max(1.35 * config.condenser.ua_two_phase_w_k, 1.0)
            if running
            else 5.0
        )
        state = _ContinuousState(
            tank_temperature_k=tank_temperature_k,
            load_temperature_k=load_temperature_k,
            evaporator_wall_two_phase_k=evaporator_wall_k,
            evaporator_wall_superheat_k=evaporator_wall_k + (1.0 if running else 2.0),
            condenser_wall_superheat_k=config.ambient_temperature_k + condenser_wall_rise_k + 2.0,
            condenser_wall_two_phase_k=config.ambient_temperature_k + condenser_wall_rise_k,
            condenser_wall_subcool_k=config.ambient_temperature_k + 0.7 * condenser_wall_rise_k,
            flow_m3_s=config.pump.nominal_flow_m3_s,
            low_pressure_pa=refrigerant_state.low_pressure_pa,
            high_pressure_pa=refrigerant_state.high_pressure_pa,
            evaporator_two_phase_fraction=refrigerant_state.evaporator_two_phase_fraction,
            evaporator_superheat_k=refrigerant_state.evaporator_superheat_k,
            condenser_superheat_fraction=refrigerant_state.condenser_superheat_fraction,
            condenser_two_phase_fraction=refrigerant_state.condenser_two_phase_fraction,
            condenser_subcool_k=refrigerant_state.condenser_subcool_k,
            eev_opening=0.43 if running else 0.12,
            hot_gas_opening=0.0,
            heater_output_w=0.0,
            compressor_speed_fraction=1.0 if running else 0.0,
        )
        return SimulationEngine._sanitize(
            state,
            config,
            high_pressure_ceiling_pa,
            moving,
        )

    @staticmethod
    def _matched_initial_refrigerant_state(
        config: SimulationConfig,
        moving: MovingBoundaryModel,
        running: bool,
    ) -> MovingBoundaryState:
        """Match configured charge inside the existing physical state bounds."""

        target_mass_kg = config.refrigerant.charge_kg
        low_pressure_min = max(
            config.refrigerant.low_pressure_trip_pa * 1.001,
            50_000.0,
        )
        high_pressure_max = config.refrigerant.high_pressure_trip_pa * 0.99
        equalized_pressure_ratio = 1.002
        if low_pressure_min * equalized_pressure_ratio >= high_pressure_max:
            raise ValueError(
                f"requested charge {target_mass_kg:g} kg: initial inventory is "
                "infeasible within model/configuration bounds"
            )

        evaporator_min = max(config.evaporator.minimum_zone_fraction, 1.0e-4)
        condenser_min = max(config.condenser.minimum_zone_fraction, 1.0e-4)
        condenser_superheat_max = min(0.90, 1.0 - 2.0 * condenser_min)

        def total_mass(state: MovingBoundaryState) -> float:
            inventory = moving.inventory(state)
            mass = inventory.low_mass_kg + inventory.high_mass_kg
            if not isfinite(mass) or mass <= 0.0:
                raise ValueError(
                    "initial refrigerant inventory is not finite and positive"
                )
            return mass

        def interpolate(
            left: MovingBoundaryState,
            right: MovingBoundaryState,
            fraction: float,
        ) -> MovingBoundaryState:
            return MovingBoundaryState.from_array(
                left.as_array() + fraction * (right.as_array() - left.as_array())
            )

        def matched_between(
            left: MovingBoundaryState,
            right: MovingBoundaryState,
        ) -> MovingBoundaryState | None:
            f_left = total_mass(left) - target_mass_kg
            if abs(f_left) <= target_mass_kg * 1.0e-10:
                return left
            f_right = total_mass(right) - target_mass_kg
            if abs(f_right) <= target_mass_kg * 1.0e-10:
                return right
            if f_left * f_right > 0.0:
                return None
            lower = 0.0
            upper = 1.0
            midpoint_state = left
            for _ in range(60):
                midpoint = 0.5 * (lower + upper)
                midpoint_state = interpolate(left, right, midpoint)
                f_midpoint = total_mass(midpoint_state) - target_mass_kg
                if abs(f_midpoint) <= target_mass_kg * 1.0e-10:
                    return midpoint_state
                if f_left * f_midpoint <= 0.0:
                    upper = midpoint
                else:
                    lower = midpoint
                    f_left = f_midpoint
            return midpoint_state

        def infeasible() -> ValueError:
            return ValueError(
                f"requested charge {target_mass_kg:g} kg: initial inventory is "
                "infeasible within model/configuration bounds"
            )

        low_anchor = MovingBoundaryState(
            low_pressure_min,
            low_pressure_min * equalized_pressure_ratio,
            evaporator_min,
            config.refrigerant.maximum_evaporator_superheat_k,
            condenser_superheat_max,
            min(
                0.9998 - condenser_superheat_max,
                1.0 - condenser_superheat_max - condenser_min,
            ),
            0.1,
        )
        high_anchor = MovingBoundaryState(
            high_pressure_max / equalized_pressure_ratio,
            high_pressure_max,
            1.0 - evaporator_min,
            0.1,
            condenser_min,
            condenser_min,
            config.refrigerant.maximum_condenser_subcool_k,
        )

        if running:
            synthetic_base = MovingBoundaryState.synthetic_default()
            base = MovingBoundaryState(
                config.refrigerant.running_initial_low_pressure_pa,
                config.refrigerant.running_initial_high_pressure_pa,
                synthetic_base.evaporator_two_phase_fraction,
                synthetic_base.evaporator_superheat_k,
                synthetic_base.condenser_superheat_fraction,
                synthetic_base.condenser_two_phase_fraction,
                synthetic_base.condenser_subcool_k,
            )
            base_low_pressure = min(
                max(base.low_pressure_pa, low_pressure_min),
                high_pressure_max / 1.001,
            )
            base_high_pressure = min(
                max(base.high_pressure_pa, base_low_pressure * 1.001),
                high_pressure_max,
            )
            base = MovingBoundaryState(
                base_low_pressure,
                base_high_pressure,
                base.evaporator_two_phase_fraction,
                base.evaporator_superheat_k,
                base.condenser_superheat_fraction,
                base.condenser_two_phase_fraction,
                base.condenser_subcool_k,
            )
            base_mass = total_mass(base)
            if abs(base_mass - target_mass_kg) <= target_mass_kg * 1.0e-10:
                return base
            local_low_anchor = MovingBoundaryState(
                base.low_pressure_pa,
                base.high_pressure_pa,
                low_anchor.evaporator_two_phase_fraction,
                low_anchor.evaporator_superheat_k,
                low_anchor.condenser_superheat_fraction,
                low_anchor.condenser_two_phase_fraction,
                low_anchor.condenser_subcool_k,
            )
            local_high_anchor = MovingBoundaryState(
                base.low_pressure_pa,
                base.high_pressure_pa,
                high_anchor.evaporator_two_phase_fraction,
                high_anchor.evaporator_superheat_k,
                high_anchor.condenser_superheat_fraction,
                high_anchor.condenser_two_phase_fraction,
                high_anchor.condenser_subcool_k,
            )
            if target_mass_kg < base_mass:
                evaporator_adjusted = MovingBoundaryState(
                    base.low_pressure_pa,
                    base.high_pressure_pa,
                    evaporator_min,
                    base.evaporator_superheat_k,
                    base.condenser_superheat_fraction,
                    base.condenser_two_phase_fraction,
                    base.condenser_subcool_k,
                )
                matched = matched_between(evaporator_adjusted, base)
                if matched is None:
                    matched = matched_between(local_low_anchor, evaporator_adjusted)
                if matched is None:
                    matched = matched_between(low_anchor, local_low_anchor)
            else:
                evaporator_adjusted = MovingBoundaryState(
                    base.low_pressure_pa,
                    base.high_pressure_pa,
                    1.0 - evaporator_min,
                    base.evaporator_superheat_k,
                    base.condenser_superheat_fraction,
                    base.condenser_two_phase_fraction,
                    base.condenser_subcool_k,
                )
                matched = matched_between(base, evaporator_adjusted)
                if matched is None:
                    matched = matched_between(evaporator_adjusted, local_high_anchor)
                if matched is None:
                    matched = matched_between(local_high_anchor, high_anchor)
            if matched is None:
                raise infeasible()
            return matched

        def stopped_state(pressure_pa: float) -> MovingBoundaryState:
            return MovingBoundaryState(
                pressure_pa,
                pressure_pa * equalized_pressure_ratio,
                0.78,
                8.0,
                0.22,
                0.58,
                5.0,
            )

        default_low = stopped_state(low_pressure_min)
        default_high = stopped_state(high_pressure_max / equalized_pressure_ratio)
        default_low_mass = total_mass(default_low)
        default_high_mass = total_mass(default_high)
        if default_low_mass <= target_mass_kg <= default_high_mass:
            matched = matched_between(default_low, default_high)
        elif target_mass_kg < default_low_mass:
            matched = matched_between(low_anchor, default_low)
        else:
            matched = matched_between(default_high, high_anchor)
        if matched is None:
            raise infeasible()
        return matched

    @staticmethod
    def _scenario_load_fraction(
        t: float,
        scenario: ScenarioSpec,
        event_time: float,
        scenario_event_occurred: bool | None = None,
    ) -> float:
        if scenario.id == ScenarioId.COMPRESSOR_LOCKOUT:
            segment_s = max(min(event_time / 3.0, 120.0), 5.0)
            return (
                scenario.load_start_fraction
                if int(t // segment_s) % 2 == 0
                else scenario.load_end_fraction
            )
        is_one_time_step = scenario.id in {
            ScenarioId.LOAD_STEP,
            ScenarioId.TANK_SWEEP,
            ScenarioId.PID_COMPARE,
        }
        after_event = (
            t >= event_time
            if scenario_event_occurred is None
            else scenario_event_occurred
        )
        if is_one_time_step and after_event:
            return scenario.load_end_fraction
        return scenario.load_start_fraction

    @staticmethod
    def _resistance_multiplier(
        t: float,
        scenario: ScenarioSpec,
        event_time: float,
        scenario_event_occurred: bool | None = None,
    ) -> float:
        after_event = (
            t >= event_time
            if scenario_event_occurred is None
            else scenario_event_occurred
        )
        if scenario.id == ScenarioId.LOW_FLOW_FREEZE and after_event:
            return 1.0 / max(scenario.low_flow_ratio**2, 1.0e-6)
        return 1.0

    def _physics(
        self,
        t: float,
        values: np.ndarray,
        command: _RuntimeCommand,
        config: SimulationConfig,
        scenario: ScenarioSpec,
        event_time: float,
        moving: MovingBoundaryModel,
        coolant: CoolantPropertyBackend,
        refrigerant: CoolPropRefrigerantBackend,
        pump: PumpModel,
        compressor: CompressorModel,
        eev: ValveModel,
        hot_gas: ValveModel,
        coolant_mass_kg: float,
        scenario_event_occurred: bool | None = None,
        high_pressure_ceiling_pa: float | None = None,
    ) -> _Physics:
        state = self._sanitize(
            _ContinuousState.from_array(values),
            config,
            high_pressure_ceiling_pa,
            moving,
        )
        coolant_state = coolant.state_tp(
            state.tank_temperature_k,
            config.coolant.reference_pressure_pa,
        )
        coolant_reference_state = coolant.state_tp(
            config.tank.setpoint_k,
            config.coolant.reference_pressure_pa,
        )
        density = coolant_state.density_kg_m3
        cp = coolant_state.cp_j_kg_k
        resistance = self._resistance_multiplier(
            t,
            scenario,
            event_time,
            scenario_event_occurred,
        )
        hydraulic_property_multiplier = (
            density / coolant_reference_state.density_kg_m3
        ) * (
            coolant_state.viscosity_pa_s
            / coolant_reference_state.viscosity_pa_s
        ) ** config.pump.viscosity_resistance_exponent
        pump_point = pump.operating_point(
            density,
            resistance * hydraulic_property_multiplier,
        )
        flow_derivative = (
            pump_point.flow_m3_s - state.flow_m3_s
        ) / config.pump.flow_time_constant_s

        mass_flow_coolant = max(density * state.flow_m3_s, 1.0e-6)
        heat_capacity_rate = max(mass_flow_coolant * cp, 1.0)
        load_fraction = self._scenario_load_fraction(
            t,
            scenario,
            event_time,
            scenario_event_occurred,
        )
        load_power = config.load.rated_power_w * load_fraction
        load_effectiveness = 1.0 - exp(-config.load.coolant_ua_w_k / heat_capacity_rate)
        load_to_coolant = heat_capacity_rate * load_effectiveness * (
            state.load_temperature_k - state.tank_temperature_k
        )
        load_derivative = (load_power - load_to_coolant) / config.load.thermal_capacity_j_k
        return_temperature = state.tank_temperature_k + load_to_coolant / heat_capacity_rate

        evap_fraction = min(max(state.evaporator_two_phase_fraction, 1.0e-4), 0.9999)
        flow_scale = max(
            state.flow_m3_s / config.pump.nominal_flow_m3_s,
            1.0e-4,
        ) ** config.evaporator.flow_exponent
        coolant_to_evaporator_tp = (
            flow_scale
            * config.evaporator.ua_two_phase_w_k
            * evap_fraction
            * (return_temperature - state.evaporator_wall_two_phase_k)
        )
        coolant_to_evaporator_sh = (
            flow_scale
            * config.evaporator.ua_single_phase_w_k
            * (1.0 - evap_fraction)
            * (return_temperature - state.evaporator_wall_superheat_k)
        )
        coolant_to_evaporator = (
            coolant_to_evaporator_tp + coolant_to_evaporator_sh
        )
        low_sat_k = refrigerant.saturation_temperature(state.low_pressure_pa, 1.0)
        evap_ref_tp = (
            config.evaporator.ua_two_phase_w_k
            * evap_fraction
            * (state.evaporator_wall_two_phase_k - low_sat_k)
        )
        evap_ref_sh = (
            config.evaporator.ua_single_phase_w_k
            * (1.0 - evap_fraction)
            * (
                state.evaporator_wall_superheat_k
                - (low_sat_k + 0.5 * state.evaporator_superheat_k)
            )
        )
        evaporator_heat = evap_ref_tp + evap_ref_sh
        evaporator_tp_capacity_j_k = 0.5 * config.evaporator.wall_capacity_j_k
        evaporator_sh_capacity_j_k = 0.5 * config.evaporator.wall_capacity_j_k

        condenser_fractions = np.asarray(
            [
                state.condenser_superheat_fraction,
                state.condenser_two_phase_fraction,
                1.0 - state.condenser_superheat_fraction - state.condenser_two_phase_fraction,
            ]
        )
        condenser_fractions = np.maximum(condenser_fractions, 1.0e-4)
        condenser_fractions /= condenser_fractions.sum()
        high_sat_k = refrigerant.saturation_temperature(state.high_pressure_pa, 0.0)
        high_liquid = refrigerant.state_pt(
            state.high_pressure_pa,
            high_sat_k - max(state.condenser_subcool_k, 0.1),
        )

        speed_target = 1.0 if command.compressor_running else 0.0
        speed_derivative = (
            speed_target - state.compressor_speed_fraction
        ) / config.compressor.speed_ramp_s
        if command.compressor_running and state.compressor_speed_fraction > 1.0e-4:
            compressor_result = compressor.evaluate(
                state.low_pressure_pa,
                state.high_pressure_pa,
                state.evaporator_superheat_k,
                state.compressor_speed_fraction,
                refrigerant,
            )
        else:
            suction = refrigerant.state_pt(
                state.low_pressure_pa,
                low_sat_k + max(state.evaporator_superheat_k, 0.1),
            )
            compressor_result = type("OffCompressor", (), {})()
            compressor_result.mass_flow_kg_s = 0.0
            compressor_result.power_w = 0.0
            compressor_result.suction = suction
            compressor_result.discharge = refrigerant.state_ps(
                state.high_pressure_pa,
                suction.entropy_j_kg_k,
            )

        valve_flow = eev.mass_flow(high_liquid, state.low_pressure_pa, state.eev_opening)
        hot_gas_flow = hot_gas.mass_flow(
            compressor_result.discharge,
            state.low_pressure_pa,
            state.hot_gas_opening,
        )
        equalization_flow = 0.0
        if not command.compressor_running:
            equalization_flow = min(
                config.refrigerant.equalization_conductance_kg_s_pa
                * max(state.high_pressure_pa - state.low_pressure_pa, 0.0),
                0.05,
            )
        bypass_flow = hot_gas_flow + equalization_flow
        bypass_enthalpy = (
            (
                hot_gas_flow * compressor_result.discharge.enthalpy_j_kg
                + equalization_flow * high_liquid.enthalpy_j_kg
            )
            / bypass_flow
            if bypass_flow > 0.0
            else high_liquid.enthalpy_j_kg
        )
        cycle_evaporator_heat = compressor_result.mass_flow_kg_s * max(
            compressor_result.suction.enthalpy_j_kg - high_liquid.enthalpy_j_kg,
            0.0,
        )
        evap_ref_tp, evap_ref_sh = self._bounded_evaporator_zone_heats(
            evap_ref_tp,
            evap_ref_sh,
            cycle_evaporator_heat,
            config.compressor.maximum_evaporator_capacity_multiplier
            * config.load.rated_power_w,
        )
        evaporator_heat = evap_ref_tp + evap_ref_sh
        evap_wall_tp_derivative = (
            coolant_to_evaporator_tp - evap_ref_tp
        ) / evaporator_tp_capacity_j_k
        evap_wall_sh_derivative = (
            coolant_to_evaporator_sh - evap_ref_sh
        ) / evaporator_sh_capacity_j_k

        refrigerant_zone_temperatures = np.asarray(
            [compressor_result.discharge.temperature_k, high_sat_k, high_sat_k - 0.5 * state.condenser_subcool_k]
        )
        wall_temperatures = np.asarray(
            [
                state.condenser_wall_superheat_k,
                state.condenser_wall_two_phase_k,
                state.condenser_wall_subcool_k,
            ]
        )
        zone_uas = np.asarray(
            [
                config.condenser.ua_single_phase_w_k,
                config.condenser.ua_two_phase_w_k,
                config.condenser.ua_single_phase_w_k,
            ]
        )
        refrigerant_to_wall = zone_uas * condenser_fractions * (
            refrigerant_zone_temperatures - wall_temperatures
        )
        condenser_external_scale = (
            config.condenser.external_flow_ratio
            ** config.condenser.flow_exponent
        )
        wall_to_air = 1.35 * condenser_external_scale * zone_uas * condenser_fractions * (
            wall_temperatures - config.ambient_temperature_k
        )
        condenser_zone_capacities = np.full(
            3,
            config.condenser.wall_capacity_j_k / 3.0,
            dtype=float,
        )
        wall_derivatives = (
            refrigerant_to_wall - wall_to_air
        ) / condenser_zone_capacities
        condenser_refrigerant_heat = float(refrigerant_to_wall.sum())
        condenser_air_heat = float(wall_to_air.sum())

        zone_target = MovingBoundaryTargets(
            evaporator_two_phase_fraction=min(
                max(0.48 + 0.46 * state.eev_opening - 0.012 * (state.evaporator_superheat_k - 8.0), 0.08),
                0.95,
            ),
            condenser_superheat_fraction=min(
                max(0.12 + 0.003 * (compressor_result.discharge.temperature_k - high_sat_k), 0.05),
                0.35,
            ),
            condenser_two_phase_fraction=0.62,
        )
        inventory_flows = InventoryFlows(
            compressor_kg_s=compressor_result.mass_flow_kg_s,
            compressor_in_h_j_kg=compressor_result.suction.enthalpy_j_kg,
            compressor_out_h_j_kg=compressor_result.discharge.enthalpy_j_kg,
            valve_kg_s=valve_flow,
            valve_h_j_kg=high_liquid.enthalpy_j_kg,
            hot_gas_kg_s=bypass_flow,
            hot_gas_h_j_kg=bypass_enthalpy,
        )
        moving_evaluation = moving.evaluate(
            state.moving_boundary(),
            inventory_flows,
            zone_target,
            evaporator_heat,
            condenser_refrigerant_heat,
        )
        moving_derivative = moving_evaluation.derivative
        residuals = moving_evaluation.residuals

        ambient_tank_heat = config.tank.ambient_ua_w_k * (
            config.ambient_temperature_k - state.tank_temperature_k
        )
        tank_capacity = coolant_mass_kg * cp
        tank_derivative = (
            load_to_coolant
            - coolant_to_evaporator
            + state.heater_output_w
            + ambient_tank_heat
        ) / tank_capacity

        eev_derivative = self._actuator_derivative(
            state.eev_opening,
            command.actuators.eev_target,
            config,
        )
        hot_gas_derivative = self._actuator_derivative(
            state.hot_gas_opening,
            command.actuators.hot_gas_target,
            config,
        )
        heater_derivative = (
            command.actuators.heater_target_w - state.heater_output_w
        ) / config.valves.actuator_time_constant_s

        derivative = _ContinuousState(
            tank_derivative,
            load_derivative,
            evap_wall_tp_derivative,
            evap_wall_sh_derivative,
            float(wall_derivatives[0]),
            float(wall_derivatives[1]),
            float(wall_derivatives[2]),
            flow_derivative,
            moving_derivative.low_pressure_pa,
            moving_derivative.high_pressure_pa,
            moving_derivative.evaporator_two_phase_fraction,
            moving_derivative.evaporator_superheat_k,
            moving_derivative.condenser_superheat_fraction,
            moving_derivative.condenser_two_phase_fraction,
            moving_derivative.condenser_subcool_k,
            eev_derivative,
            hot_gas_derivative,
            heater_derivative,
            speed_derivative,
        ).as_array()
        inventory = moving_evaluation.inventory
        return _Physics(
            derivative=derivative,
            compressor_power_w=float(compressor_result.power_w),
            compressor_refrigerant_power_w=(
                compressor_result.mass_flow_kg_s
                * (
                    compressor_result.discharge.enthalpy_j_kg
                    - compressor_result.suction.enthalpy_j_kg
                )
            ),
            load_power_w=load_power,
            evaporator_heat_w=evaporator_heat,
            condenser_refrigerant_heat_w=condenser_refrigerant_heat,
            condenser_air_heat_w=condenser_air_heat,
            ambient_tank_heat_w=ambient_tank_heat,
            refrigerant_mass_kg=inventory.low_mass_kg + inventory.high_mass_kg,
            refrigerant_energy_j=inventory.low_energy_j + inventory.high_energy_j,
            coolant_density_kg_m3=density,
            coolant_cp_j_kg_k=cp,
            coolant_enthalpy_j_kg=coolant_state.enthalpy_j_kg,
            mass_balance_residual_kg_s=max(
                abs(residuals.low_mass_kg_s), abs(residuals.high_mass_kg_s)
            ),
            energy_balance_residual_w=max(
                abs(residuals.low_energy_w), abs(residuals.high_energy_w)
            ),
            compressor_suction_state=compressor_result.suction,
            compressor_discharge_state=compressor_result.discharge,
            condenser_outlet_state=high_liquid,
            compressor_refrigerant_mass_flow_kg_s=float(
                compressor_result.mass_flow_kg_s
            ),
            eev_refrigerant_mass_flow_kg_s=float(valve_flow),
            hot_gas_bypass_mass_flow_kg_s=float(hot_gas_flow),
            pressure_equalization_mass_flow_kg_s=float(equalization_flow),
            evaporating_saturation_temperature_k=float(low_sat_k),
            condensing_saturation_temperature_k=float(high_sat_k),
        )

    @staticmethod
    def _bounded_evaporator_zone_heats(
        two_phase_heat_w: float,
        superheat_heat_w: float,
        cycle_capacity_w: float,
        configured_capacity_w: float,
    ) -> tuple[float, float]:
        """Respect UA heat direction while bounding positive cycle capacity."""

        zone_heats = np.asarray(
            [two_phase_heat_w, superheat_heat_w],
            dtype=float,
        )
        if not np.all(np.isfinite(zone_heats)):
            raise FloatingPointError("evaporator zone heat is not finite")
        total_heat_w = float(zone_heats.sum())
        if total_heat_w <= 0.0 or cycle_capacity_w <= 0.0:
            return float(zone_heats[0]), float(zone_heats[1])
        positive_limit_w = min(cycle_capacity_w, configured_capacity_w)
        if not isfinite(positive_limit_w) or positive_limit_w < 0.0:
            raise FloatingPointError("evaporator capacity limit is invalid")
        if total_heat_w <= positive_limit_w:
            return float(zone_heats[0]), float(zone_heats[1])
        allocation = positive_limit_w / total_heat_w
        return (
            float(zone_heats[0] * allocation),
            float(zone_heats[1] * allocation),
        )

    @staticmethod
    def _actuator_derivative(current: float, target: float, config: SimulationConfig) -> float:
        unconstrained = (target - current) / config.valves.actuator_time_constant_s
        limit = config.valves.maximum_rate_per_s
        return min(max(unconstrained, -limit), limit)

    def _integrate_interval(
        self,
        physics: Callable[[float, np.ndarray], _Physics],
        start: float,
        end: float,
        initial: np.ndarray,
        config: SimulationConfig,
        requested_output_times: list[float] | tuple[float, ...] = (),
    ) -> tuple[
        np.ndarray,
        tuple[str, ...],
        bool,
        int,
        float,
        float,
        tuple[tuple[float, np.ndarray, float, float], ...],
    ]:
        last_rhs_time_s = start

        def rhs(time_s: float, augmented: np.ndarray) -> np.ndarray:
            nonlocal last_rhs_time_s
            last_rhs_time_s = float(time_s)
            values = augmented[:-2]
            observed = physics(time_s, values)
            derivative = observed.derivative
            if not np.all(np.isfinite(derivative)):
                raise FloatingPointError("non-finite state derivative")
            continuous_state = _ContinuousState.from_array(values)
            boundary_power = self._total_boundary_power(
                observed,
                continuous_state,
                config,
            )
            refrigerant_boundary_power = (
                observed.evaporator_heat_w
                + observed.compressor_refrigerant_power_w
                - observed.condenser_refrigerant_heat_w
            )
            return np.concatenate(
                (derivative, [boundary_power, refrigerant_boundary_power])
            )

        augmented_initial = np.concatenate((initial, [0.0, 0.0]))

        if solve_ivp is None:
            raise _IntegrationFailure(
                ("solve_ivp is unavailable; no configured solver can be attempted",),
                (),
                0,
                start,
            )

        if solve_ivp is not None:
            errors: list[str] = []
            attempted_methods: list[str] = []
            total_evaluations = 0
            failure_time_s = start
            methods = (config.solver.method, config.solver.retry_method)
            for attempt, method in enumerate(methods):
                attempted_methods.append(method)
                last_rhs_time_s = start
                requested = sorted(
                    {
                        float(value)
                        for value in requested_output_times
                        if start < float(value) <= end
                    }
                )
                evaluation_times = sorted({*requested, float(end)})
                try:
                    solution = solve_ivp(
                        rhs,
                        (start, end),
                        augmented_initial,
                        method=method,
                        rtol=config.solver.rtol,
                        atol=config.solver.atol,
                        max_step=config.solver.max_step_s,
                        t_eval=np.asarray(evaluation_times, dtype=float),
                    )
                except Exception as exc:
                    errors.append(f"{method}: {exc}")
                    if isfinite(last_rhs_time_s):
                        failure_time_s = max(
                            failure_time_s,
                            min(max(last_rhs_time_s, start), end),
                        )
                    continue
                total_evaluations += int(getattr(solution, "nfev", 0))
                solution_times = np.asarray(getattr(solution, "t", ()), dtype=float)
                solution_states = np.asarray(
                    getattr(solution, "y", ()),
                    dtype=float,
                )
                terminal_reached = bool(
                    solution_times.ndim == 1
                    and solution_times.size
                    and np.all(np.isfinite(solution_times))
                    and isfinite(float(solution_times[-1]))
                    and abs(float(solution_times[-1]) - end)
                    <= max(1.0e-10, 1.0e-9 * max(abs(end), 1.0))
                )
                finite_solution = bool(
                    solution_states.ndim == 2
                    and solution_states.shape[0] == augmented_initial.size
                    and solution_states.shape[1] == solution_times.size
                    and solution_times.size == len(evaluation_times)
                    and np.all(np.isfinite(solution_states))
                    and np.allclose(
                        solution_times,
                        np.asarray(evaluation_times, dtype=float),
                        rtol=0.0,
                        atol=max(1.0e-10, 1.0e-9 * max(abs(end), 1.0)),
                    )
                )
                if solution.success and terminal_reached and finite_solution:
                    final = solution_states[:, -1]
                    point_by_time = {
                        round(float(time_s), 12): solution_states[:, index]
                        for index, time_s in enumerate(solution_times)
                    }
                    saved_points: list[tuple[float, np.ndarray, float, float]] = []
                    for requested_time_s in requested:
                        point = point_by_time.get(round(requested_time_s, 12))
                        if point is None:
                            continue
                        saved_points.append(
                            (
                                requested_time_s,
                                np.asarray(point[:-2], dtype=float),
                                float(point[-2]),
                                float(point[-1]),
                            )
                        )
                    return (
                        final[:-2],
                        tuple(attempted_methods),
                        attempt > 0,
                        total_evaluations,
                        float(final[-2]),
                        float(final[-1]),
                        tuple(saved_points),
                    )
                reasons: list[str] = []
                if not solution.success:
                    reasons.append(str(solution.message))
                if not terminal_reached:
                    reported = (
                        f"{float(solution_times[-1]):.12g} s"
                        if solution_times.size and isfinite(float(solution_times[-1]))
                        else "no finite time"
                    )
                    reasons.append(
                        f"reported success without reaching interval end {end:.12g} s "
                        f"(last={reported})"
                    )
                if not finite_solution:
                    reasons.append("returned a non-finite or malformed state array")
                errors.append(f"{method}: {'; '.join(reasons) or 'invalid solver result'}")
                if solution_times.size:
                    reported_time = float(solution_times[-1])
                    if isfinite(reported_time):
                        failure_time_s = max(
                            failure_time_s,
                            min(max(reported_time, start), end),
                        )
            raise _IntegrationFailure(
                tuple(errors),
                tuple(attempted_methods),
                total_evaluations,
                failure_time_s,
            )

    @staticmethod
    def _sanitize(
        state: _ContinuousState,
        config: SimulationConfig,
        high_pressure_ceiling_pa: float | None = None,
        moving: MovingBoundaryModel | None = None,
    ) -> _ContinuousState:
        values = state.as_array()
        if not np.all(np.isfinite(values)):
            raise FloatingPointError("continuous state contains NaN or infinity")
        high_pressure_ceiling = (
            _runtime_high_pressure_ceiling_pa(config)
            if high_pressure_ceiling_pa is None
            else high_pressure_ceiling_pa
        )
        if (
            not isfinite(high_pressure_ceiling)
            or high_pressure_ceiling <= config.refrigerant.high_pressure_trip_pa
        ):
            raise ValueError("high-pressure ceiling must be finite and above the trip")
        minimum_high_pressure = float(
            np.nextafter(
                _MINIMUM_LOW_PRESSURE_PA * _MINIMUM_PRESSURE_RATIO,
                np.inf,
            )
        )
        high_pressure = min(
            max(state.high_pressure_pa, minimum_high_pressure),
            high_pressure_ceiling,
        )
        low_pressure_upper = float(
            np.nextafter(
                high_pressure / _MINIMUM_PRESSURE_RATIO,
                0.0,
            )
        )
        low_pressure = min(
            max(state.low_pressure_pa, _MINIMUM_LOW_PRESSURE_PA),
            low_pressure_upper,
        )
        evaporator_fraction = min(max(state.evaporator_two_phase_fraction, 1.0e-4), 0.9999)
        condenser_superheat = min(max(state.condenser_superheat_fraction, 1.0e-4), 0.90)
        condenser_two_phase = min(
            max(state.condenser_two_phase_fraction, 1.0e-4),
            0.9998 - condenser_superheat,
        )
        maximum_subcool_k = config.refrigerant.maximum_condenser_subcool_k
        maximum_superheat_k = config.refrigerant.maximum_evaporator_superheat_k
        if moving is not None:
            maximum_subcool_k = moving.maximum_subcool_k(high_pressure)
            maximum_superheat_k = moving.maximum_superheat_k(low_pressure)
        return _ContinuousState(
            tank_temperature_k=min(max(state.tank_temperature_k, 220.0), 380.0),
            load_temperature_k=min(max(state.load_temperature_k, 220.0), 450.0),
            evaporator_wall_two_phase_k=min(max(state.evaporator_wall_two_phase_k, 180.0), 400.0),
            evaporator_wall_superheat_k=min(max(state.evaporator_wall_superheat_k, 180.0), 400.0),
            condenser_wall_superheat_k=min(max(state.condenser_wall_superheat_k, 200.0), 450.0),
            condenser_wall_two_phase_k=min(max(state.condenser_wall_two_phase_k, 200.0), 450.0),
            condenser_wall_subcool_k=min(max(state.condenser_wall_subcool_k, 200.0), 450.0),
            flow_m3_s=max(state.flow_m3_s, 1.0e-8),
            low_pressure_pa=low_pressure,
            high_pressure_pa=high_pressure,
            evaporator_two_phase_fraction=evaporator_fraction,
            evaporator_superheat_k=min(
                max(state.evaporator_superheat_k, 0.1),
                maximum_superheat_k,
            ),
            condenser_superheat_fraction=condenser_superheat,
            condenser_two_phase_fraction=condenser_two_phase,
            condenser_subcool_k=min(
                max(state.condenser_subcool_k, 0.1),
                maximum_subcool_k,
            ),
            eev_opening=min(max(state.eev_opening, 0.0), 1.0),
            hot_gas_opening=min(max(state.hot_gas_opening, 0.0), 1.0),
            heater_output_w=min(max(state.heater_output_w, 0.0), config.controller.heater_max_w),
            compressor_speed_fraction=min(max(state.compressor_speed_fraction, 0.0), 1.0),
        )

    @staticmethod
    def _project_charge(
        state: _ContinuousState,
        moving: MovingBoundaryModel,
        target_mass_kg: float,
        config: SimulationConfig,
        target_energy_j: float | None = None,
        reference_state: _ContinuousState | None = None,
        high_pressure_ceiling_pa: float | None = None,
    ) -> _ContinuousState:
        """Conservatively remap pressure after bounded state/mode projection."""

        def inventory_with(
            high_pressure_pa: float | None = None,
            low_pressure_pa: float | None = None,
            subcool_k: float | None = None,
            evaporator_two_phase_fraction: float | None = None,
            evaporator_superheat_k: float | None = None,
            condenser_superheat_fraction: float | None = None,
            condenser_two_phase_fraction: float | None = None,
        ) -> tuple[float, float]:
            candidate = _ContinuousState(
                **{
                    **{item.name: getattr(state, item.name) for item in fields(state)},
                    "high_pressure_pa": (
                        state.high_pressure_pa if high_pressure_pa is None else high_pressure_pa
                    ),
                    "low_pressure_pa": (
                        state.low_pressure_pa if low_pressure_pa is None else low_pressure_pa
                    ),
                    "condenser_subcool_k": (
                        state.condenser_subcool_k if subcool_k is None else subcool_k
                    ),
                    "evaporator_two_phase_fraction": (
                        state.evaporator_two_phase_fraction
                        if evaporator_two_phase_fraction is None
                        else evaporator_two_phase_fraction
                    ),
                    "evaporator_superheat_k": (
                        state.evaporator_superheat_k
                        if evaporator_superheat_k is None
                        else evaporator_superheat_k
                    ),
                    "condenser_superheat_fraction": (
                        state.condenser_superheat_fraction
                        if condenser_superheat_fraction is None
                        else condenser_superheat_fraction
                    ),
                    "condenser_two_phase_fraction": (
                        state.condenser_two_phase_fraction
                        if condenser_two_phase_fraction is None
                        else condenser_two_phase_fraction
                    ),
                }
            )
            inventory = moving.inventory(candidate.moving_boundary())
            return (
                inventory.low_mass_kg + inventory.high_mass_kg,
                inventory.low_energy_j + inventory.high_energy_j,
            )

        def mass_with(high_pressure_pa: float | None = None, low_pressure_pa: float | None = None) -> float:
            return inventory_with(high_pressure_pa, low_pressure_pa)[0]

        if target_energy_j is not None:
            def scaled_from(source: _ContinuousState) -> np.ndarray:
                return np.asarray(
                    [
                        source.low_pressure_pa / 1.0e6,
                        source.high_pressure_pa / 1.0e6,
                        source.evaporator_two_phase_fraction,
                        source.evaporator_superheat_k / 10.0,
                        source.condenser_superheat_fraction,
                        source.condenser_two_phase_fraction,
                        source.condenser_subcool_k / 10.0,
                    ],
                    dtype=float,
                )

            scaled = scaled_from(state)
            low_min = _MINIMUM_LOW_PRESSURE_PA
            high_max = (
                _runtime_high_pressure_ceiling_pa(config)
                if high_pressure_ceiling_pa is None
                else high_pressure_ceiling_pa
            )
            energy_scale = max(abs(target_energy_j), 1.0e6)

            def residual(vector: np.ndarray) -> np.ndarray:
                low_pressure_pa = float(vector[0] * 1.0e6)
                high_pressure_pa = float(vector[1] * 1.0e6)
                evaporator_two_phase_fraction = float(vector[2])
                evaporator_superheat_k = float(vector[3] * 10.0)
                condenser_superheat_fraction = float(vector[4])
                condenser_two_phase_fraction = float(vector[5])
                subcool_k = float(vector[6] * 10.0)
                mass, energy = inventory_with(
                    high_pressure_pa=high_pressure_pa,
                    low_pressure_pa=low_pressure_pa,
                    subcool_k=subcool_k,
                    evaporator_two_phase_fraction=evaporator_two_phase_fraction,
                    evaporator_superheat_k=evaporator_superheat_k,
                    condenser_superheat_fraction=condenser_superheat_fraction,
                    condenser_two_phase_fraction=condenser_two_phase_fraction,
                )
                return np.asarray(
                    [
                        (mass - target_mass_kg) / target_mass_kg,
                        (energy - target_energy_j) / energy_scale,
                    ],
                    dtype=float,
                )

            def projected_state(vector: np.ndarray) -> _ContinuousState:
                return _ContinuousState(
                    **{
                        **{item.name: getattr(state, item.name) for item in fields(state)},
                        "low_pressure_pa": float(vector[0] * 1.0e6),
                        "high_pressure_pa": float(vector[1] * 1.0e6),
                        "evaporator_two_phase_fraction": float(vector[2]),
                        "evaporator_superheat_k": float(vector[3] * 10.0),
                        "condenser_superheat_fraction": float(vector[4]),
                        "condenser_two_phase_fraction": float(vector[5]),
                        "condenser_subcool_k": float(vector[6] * 10.0),
                    }
                )

            if least_squares is not None:
                high_max_scaled = high_max / 1.0e6

                def constrained_residual(vector: np.ndarray) -> np.ndarray:
                    conservation = residual(vector)
                    pressure_order = max(vector[0] * 1.001 - vector[1], 0.0)
                    zone_sum = max(vector[4] + vector[5] - 0.9998, 0.0)
                    return np.concatenate(
                        (conservation, [10.0 * pressure_order, 10.0 * zone_sum])
                    )

                lower = np.asarray(
                    [
                        low_min / 1.0e6,
                        low_min * _MINIMUM_PRESSURE_RATIO / 1.0e6,
                        1.0e-4,
                        0.01,
                        1.0e-4,
                        1.0e-4,
                        0.01,
                    ]
                )
                upper = np.asarray(
                    [
                        high_max_scaled / _MINIMUM_PRESSURE_RATIO,
                        high_max_scaled,
                        0.9999,
                        config.refrigerant.maximum_evaporator_superheat_k / 10.0,
                        0.90,
                        0.9997,
                        config.refrigerant.maximum_condenser_subcool_k / 10.0,
                    ]
                )
                # Preserve the established projection branch for ordinary
                # operating points.  A previous-state seed is valuable for
                # unusually high inventories, but trying it before the
                # deterministic Newton refinement can select a different
                # valid conservation solution and materially change the
                # scenario trajectory.
                seeds = [scaled]
                best_norm = float(np.linalg.norm(residual(scaled)))
                for seed in seeds:
                    try:
                        solution = least_squares(
                            constrained_residual,
                            np.minimum(np.maximum(seed, lower), upper),
                            bounds=(lower, upper),
                            xtol=1.0e-12,
                            ftol=1.0e-12,
                            gtol=1.0e-12,
                            max_nfev=250,
                        )
                    except (ValueError, PropertyError):
                        continue
                    candidate = solution.x
                    conservation = residual(candidate)
                    if (
                        float(np.max(np.abs(conservation))) < 1.0e-8
                        and candidate[1] >= candidate[0] * 1.001 - 1.0e-10
                        and candidate[4] + candidate[5] <= 0.9998 + 1.0e-10
                    ):
                        return projected_state(candidate)
                    candidate_norm = float(np.linalg.norm(conservation))
                    if candidate_norm < best_norm:
                        scaled = candidate
                        best_norm = candidate_norm

            for _ in range(25):
                base_residual = residual(scaled)
                if float(np.max(np.abs(base_residual))) < 1.0e-9:
                    return projected_state(scaled)
                jacobian_columns = []
                for index in range(7):
                    step = max(abs(scaled[index]) * 1.0e-5, 1.0e-6)
                    shifted = scaled.copy()
                    shifted[index] += step
                    jacobian_columns.append((residual(shifted) - base_residual) / step)
                jacobian = np.column_stack(jacobian_columns)
                try:
                    delta = np.linalg.lstsq(jacobian, -base_residual, rcond=1.0e-12)[0]
                except np.linalg.LinAlgError:
                    break
                improved = False
                for scale in (1.0, 0.5, 0.25, 0.1, 0.05):
                    candidate = scaled + scale * delta
                    candidate[0] = min(
                        max(candidate[0], low_min / 1.0e6),
                        high_max / _MINIMUM_PRESSURE_RATIO / 1.0e6,
                    )
                    candidate[1] = min(
                        max(candidate[1], candidate[0] * _MINIMUM_PRESSURE_RATIO),
                        high_max / 1.0e6,
                    )
                    candidate[2] = min(max(candidate[2], 1.0e-4), 0.9999)
                    candidate[3] = min(
                        max(candidate[3], 0.01),
                        config.refrigerant.maximum_evaporator_superheat_k / 10.0,
                    )
                    candidate[4] = min(max(candidate[4], 1.0e-4), 0.90)
                    candidate[5] = min(
                        max(candidate[5], 1.0e-4),
                        0.9998 - candidate[4],
                    )
                    candidate[6] = min(
                        max(candidate[6], 0.01),
                        config.refrigerant.maximum_condenser_subcool_k / 10.0,
                    )
                    candidate_residual = residual(candidate)
                    if np.linalg.norm(candidate_residual) < np.linalg.norm(base_residual):
                        scaled = candidate
                        improved = True
                        break
                if not improved:
                    break

            if least_squares is not None and reference_state is not None:
                try:
                    solution = least_squares(
                        constrained_residual,
                        np.minimum(
                            np.maximum(scaled_from(reference_state), lower),
                            upper,
                        ),
                        bounds=(lower, upper),
                        xtol=1.0e-12,
                        ftol=1.0e-12,
                        gtol=1.0e-12,
                        max_nfev=250,
                    )
                except (ValueError, PropertyError):
                    solution = None
                if solution is not None:
                    candidate = solution.x
                    conservation = residual(candidate)
                    if (
                        float(np.max(np.abs(conservation))) < 1.0e-8
                        and candidate[1] >= candidate[0] * 1.001 - 1.0e-10
                        and candidate[4] + candidate[5] <= 0.9998 + 1.0e-10
                    ):
                        return projected_state(candidate)
                    if float(np.linalg.norm(conservation)) < float(
                        np.linalg.norm(residual(scaled))
                    ):
                        scaled = candidate

            final_residual = residual(scaled)
            raise RuntimeError(
                f"requested charge {target_mass_kg:g} kg: charge projection failed "
                f"with relative mass error {final_residual[0]:.6g} and normalized "
                f"energy error {final_residual[1]:.6g}"
            )

        def find_root(values: np.ndarray, evaluator: Callable[[float], float]) -> float | None:
            samples: list[tuple[float, float]] = []
            for value in values:
                try:
                    samples.append((float(value), evaluator(float(value)) - target_mass_kg))
                except PropertyError:
                    continue
            brackets: list[tuple[float, float, float]] = []
            for (left, f_left), (right, f_right) in zip(samples, samples[1:]):
                if f_left == 0.0:
                    return left
                if f_left * f_right <= 0.0:
                    midpoint_distance = abs(0.5 * (left + right) - state.high_pressure_pa)
                    brackets.append((midpoint_distance, left, right))
            if not brackets:
                return None
            _, left, right = min(brackets)
            f_left = evaluator(left) - target_mass_kg
            for _ in range(50):
                midpoint = 0.5 * (left + right)
                f_mid = evaluator(midpoint) - target_mass_kg
                if abs(f_mid) <= max(target_mass_kg * 1.0e-10, 1.0e-12):
                    return midpoint
                if f_left * f_mid <= 0.0:
                    right = midpoint
                else:
                    left = midpoint
                    f_left = f_mid
            return 0.5 * (left + right)

        high_min = max(
            state.low_pressure_pa * _MINIMUM_PRESSURE_RATIO,
            100_000.0,
        )
        high_max = (
            _runtime_high_pressure_ceiling_pa(config)
            if high_pressure_ceiling_pa is None
            else high_pressure_ceiling_pa
        )
        high_grid = np.linspace(high_min, high_max, 80)
        projected_high = find_root(high_grid, lambda value: mass_with(high_pressure_pa=value))
        if projected_high is not None:
            return _ContinuousState(
                **{
                    **{item.name: getattr(state, item.name) for item in fields(state)},
                    "high_pressure_pa": projected_high,
                }
            )

        low_grid = np.linspace(
            _MINIMUM_LOW_PRESSURE_PA,
            state.high_pressure_pa / _MINIMUM_PRESSURE_RATIO,
            80,
        )
        projected_low = find_root(low_grid, lambda value: mass_with(low_pressure_pa=value))
        if projected_low is not None:
            return _ContinuousState(
                **{
                    **{item.name: getattr(state, item.name) for item in fields(state)},
                    "low_pressure_pa": projected_low,
                }
            )
        return state

    @staticmethod
    def _scaled_derivative_norm(
        derivative: np.ndarray,
        config: SimulationConfig,
    ) -> float:
        scales = np.asarray(
            [
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                max(config.pump.nominal_flow_m3_s, 1.0e-12),
                1.0e6,
                1.0e6,
                1.0,
                10.0,
                1.0,
                1.0,
                10.0,
                1.0,
                1.0,
                max(config.controller.heater_max_w, 1.0),
                1.0,
            ],
            dtype=float,
        )
        values = np.asarray(derivative, dtype=float)
        if values.shape != scales.shape or not np.all(np.isfinite(values)):
            return float("inf")
        return float(np.max(np.abs(values) / scales))

    @staticmethod
    def _row(
        time_s: float,
        state: _ContinuousState,
        command: _RuntimeCommand,
        physics: _Physics,
        moving: MovingBoundaryModel,
        initial_mass: float,
        config: SimulationConfig,
        cumulative_boundary_energy_j: float,
        target_refrigerant_energy_j: float,
        coolant_mass_kg: float,
        pre_projection_mass_error_fraction: float = 0.0,
        pre_projection_energy_error_fraction: float = 0.0,
        projection_correction_norm: float = 0.0,
    ) -> dict[str, float | bool | str]:
        inventory = moving.inventory(state.moving_boundary())
        mass = inventory.low_mass_kg + inventory.high_mass_kg
        eev_outlet_state = moving.properties.state_ph(
            state.low_pressure_pa,
            physics.condenser_outlet_state.enthalpy_j_kg,
        )
        low_saturated_liquid = moving.properties.state_pq(
            state.low_pressure_pa,
            0.0,
        )
        low_saturated_vapor = moving.properties.state_pq(
            state.low_pressure_pa,
            1.0,
        )
        latent_enthalpy_j_kg = (
            low_saturated_vapor.enthalpy_j_kg
            - low_saturated_liquid.enthalpy_j_kg
        )
        raw_eev_outlet_quality = (
            (
                physics.condenser_outlet_state.enthalpy_j_kg
                - low_saturated_liquid.enthalpy_j_kg
            )
            / latent_enthalpy_j_kg
            if latent_enthalpy_j_kg > 0.0
            else float("nan")
        )
        eev_outlet_quality = (
            min(max(raw_eev_outlet_quality, 0.0), 1.0)
            if isfinite(raw_eev_outlet_quality)
            and -1.0e-9 <= raw_eev_outlet_quality <= 1.0 + 1.0e-9
            else float("nan")
        )

        def state_columns(prefix: str, thermo: ThermoState) -> dict[str, float]:
            return {
                f"{prefix}_temperature_k": thermo.temperature_k,
                f"{prefix}_pressure_pa": thermo.pressure_pa,
                f"{prefix}_enthalpy_j_kg": thermo.enthalpy_j_kg,
                f"{prefix}_density_kg_m3": thermo.density_kg_m3,
            }

        cycle_point_columns: dict[str, float] = {}
        for prefix, thermo in (
            ("compressor_suction", physics.compressor_suction_state),
            ("compressor_discharge", physics.compressor_discharge_state),
            ("condenser_inlet", physics.compressor_discharge_state),
            ("condenser_outlet", physics.condenser_outlet_state),
            ("evaporator_inlet", eev_outlet_state),
            ("evaporator_outlet", physics.compressor_suction_state),
            ("eev_inlet", physics.condenser_outlet_state),
            ("eev_outlet", eev_outlet_state),
        ):
            cycle_point_columns.update(state_columns(prefix, thermo))
        # CoolProp may return a tiny H(P, H) round-trip residual for mixtures.
        # The valve model itself is exactly isenthalpic, so preserve the input
        # enthalpy as the public output contract while retaining the PH-derived
        # outlet temperature and density.
        isenthalpic_outlet_h_j_kg = physics.condenser_outlet_state.enthalpy_j_kg
        cycle_point_columns["eev_outlet_enthalpy_j_kg"] = isenthalpic_outlet_h_j_kg
        cycle_point_columns["evaporator_inlet_enthalpy_j_kg"] = (
            isenthalpic_outlet_h_j_kg
        )
        coolant_energy = coolant_mass_kg * physics.coolant_enthalpy_j_kg
        wall_energy = 0.5 * config.evaporator.wall_capacity_j_k * (
            state.evaporator_wall_two_phase_k + state.evaporator_wall_superheat_k
        ) + (config.condenser.wall_capacity_j_k / 3.0) * (
            state.condenser_wall_superheat_k
            + state.condenser_wall_two_phase_k
            + state.condenser_wall_subcool_k
        )
        stored = (
            coolant_energy
            + config.load.thermal_capacity_j_k * state.load_temperature_k
            + wall_energy
            + physics.refrigerant_energy_j
        )
        boundary_power = SimulationEngine._total_boundary_power(physics, state, config)
        return {
            "time_s": time_s,
            "tank_temperature_k": state.tank_temperature_k,
            "load_temperature_k": state.load_temperature_k,
            "evaporator_wall_min_k": min(
                state.evaporator_wall_two_phase_k,
                state.evaporator_wall_superheat_k,
            ),
            "condenser_wall_mean_k": (
                state.condenser_wall_superheat_k
                + state.condenser_wall_two_phase_k
                + state.condenser_wall_subcool_k
            )
            / 3.0,
            "flow_m3_s": state.flow_m3_s,
            "flow_l_min": state.flow_m3_s * 60_000.0,
            "low_pressure_pa": state.low_pressure_pa,
            "high_pressure_pa": state.high_pressure_pa,
            "evaporator_two_phase_fraction": state.evaporator_two_phase_fraction,
            "condenser_superheat_fraction": state.condenser_superheat_fraction,
            "condenser_two_phase_fraction": state.condenser_two_phase_fraction,
            "superheat_k": state.evaporator_superheat_k,
            "subcool_k": state.condenser_subcool_k,
            "eev_opening": state.eev_opening,
            "hot_gas_opening": state.hot_gas_opening,
            "heater_output_w": state.heater_output_w,
            "compressor_speed_fraction": state.compressor_speed_fraction,
            "compressor_running": command.compressor_running,
            "compressor_request": command.actuators.compressor_request,
            "compressor_request_blocked": command.compressor_request_blocked,
            "compressor_lockout_remaining_s": command.compressor_lockout_remaining_s,
            "pid_output": command.pid_output,
            "load_power_w": physics.load_power_w,
            "compressor_power_w": physics.compressor_power_w,
            "evaporator_heat_w": physics.evaporator_heat_w,
            "condenser_air_heat_w": physics.condenser_air_heat_w,
            "refrigerant_mass_kg": mass,
            "mass_drift_fraction": (mass - initial_mass) / initial_mass,
            "mass_balance_residual_kg_s": physics.mass_balance_residual_kg_s,
            "energy_balance_residual_w": physics.energy_balance_residual_w,
            "freeze_margin_k": min(
                state.evaporator_wall_two_phase_k,
                state.evaporator_wall_superheat_k,
            )
            - config.coolant.freeze_point_k,
            "alarms": ",".join(command.alarms),
            "stored_energy_j": stored,
            "coolant_energy_j": coolant_energy,
            "load_stored_energy_j": (
                config.load.thermal_capacity_j_k * state.load_temperature_k
            ),
            "wall_stored_energy_j": wall_energy,
            "refrigerant_energy_j": physics.refrigerant_energy_j,
            "target_refrigerant_energy_j": target_refrigerant_energy_j,
            "pre_projection_mass_error_fraction": (
                pre_projection_mass_error_fraction
            ),
            "pre_projection_energy_error_fraction": (
                pre_projection_energy_error_fraction
            ),
            "projection_correction_norm": projection_correction_norm,
            "state_derivative_scaled_inf_norm": (
                SimulationEngine._scaled_derivative_norm(physics.derivative, config)
            ),
            "boundary_power_w": boundary_power,
            "cumulative_boundary_energy_j": cumulative_boundary_energy_j,
            "compressor_refrigerant_mass_flow_kg_s": (
                physics.compressor_refrigerant_mass_flow_kg_s
            ),
            "compressor_path_active": (
                command.compressor_running
                and physics.compressor_refrigerant_mass_flow_kg_s > 1.0e-9
            ),
            "eev_refrigerant_mass_flow_kg_s": (
                physics.eev_refrigerant_mass_flow_kg_s
            ),
            "hot_gas_bypass_mass_flow_kg_s": (
                physics.hot_gas_bypass_mass_flow_kg_s
            ),
            "pressure_equalization_mass_flow_kg_s": (
                physics.pressure_equalization_mass_flow_kg_s
            ),
            "evaporating_saturation_temperature_k": (
                physics.evaporating_saturation_temperature_k
            ),
            "condensing_saturation_temperature_k": (
                physics.condensing_saturation_temperature_k
            ),
            "eev_outlet_vapor_quality": eev_outlet_quality,
            "evaporator_inlet_vapor_quality": eev_outlet_quality,
            **cycle_point_columns,
        }

    @staticmethod
    def _total_boundary_power(
        physics: _Physics,
        state: _ContinuousState,
        config: SimulationConfig,
    ) -> float:
        del config
        return (
            physics.load_power_w
            + physics.compressor_refrigerant_power_w
            + state.heater_output_w
            + physics.ambient_tank_heat_w
            - physics.condenser_air_heat_w
        )

    @staticmethod
    def _summary(
        frame: pd.DataFrame,
        events: list[EventRecord],
        config: SimulationConfig,
        event_time_s: float | None = None,
    ) -> dict[str, float | str | bool | None]:
        if frame.empty:
            return {
                "completed": False,
                "rows": 0.0,
                "resolved_event_time_s": event_time_s,
            }
        error = frame["tank_temperature_k"] - config.tank.setpoint_k
        band = error.abs() <= 0.2
        first_band = float(frame.loc[band, "time_s"].iloc[0]) if band.any() else float("nan")
        times = frame["time_s"].to_numpy(dtype=float)
        metric_times, metric_error = event_window_samples(
            times,
            error.to_numpy(dtype=float),
            event_time_s,
        )
        in_band = band.to_numpy(dtype=bool)
        recovery_time = event_window_recovery_time_s(
            metric_times,
            metric_error,
            event_time_s,
            band_k=0.2,
        )
        stable_time = saved_sample_stable_time_s(times, in_band, 300.0)
        return {
            "completed": True,
            "rows": float(len(frame)),
            "resolved_event_time_s": event_time_s,
            "first_band_time_s": first_band,
            "stable_time_s": stable_time,
            "recovery_time_s": recovery_time,
            "peak_absolute_error_k": (
                float(np.max(np.abs(metric_error))) if metric_error.size else float("nan")
            ),
            "minimum_freeze_margin_k": float(frame["freeze_margin_k"].min()),
            "maximum_high_pressure_pa": float(frame["high_pressure_pa"].max()),
            "compressor_start_count": float(sum(event.code == "normal_start" for event in events)),
            "safety_trip_count": float(sum(event.code == "safety_trip" for event in events)),
            "zone_mode_switch_count": float(
                sum(event.code == "zone_mode_switch" for event in events)
            ),
            "iae_k_s": (
                float(np.trapezoid(np.abs(metric_error), metric_times))
                if metric_error.size
                else float("nan")
            ),
        }

    @staticmethod
    def _alarm_message(code: str) -> str:
        return {
            "low_flow_warning": "循环流量低于预警阈值",
            "low_flow_trip": "低流量延时达到跳机阈值",
            "freeze_warning": "蒸发器壁温接近冷却液冻结点",
            "freeze_trip": "蒸发器冻结保护动作",
            "low_pressure_trip": "低压保护动作",
            "high_pressure_trip": "高压保护动作",
            "sensor_fault": "保护输入出现非有限传感器值，执行失效安全停机",
            "protection_latched": "保护锁存仍在清除延时内",
        }.get(code, code)
