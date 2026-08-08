"""Control-oriented switched moving-boundary refrigerant inventory model.

The heat exchangers are reduced to moving phase-zone fractions. Pressure and
outlet superheat/subcool derivatives are obtained from a numerical mass matrix
so the two refrigerant sides close their instantaneous mass and energy balances.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from math import isfinite
from typing import Protocol

import numpy as np

from .components import ThermoState, normalize_zone_fractions
from .config import SimulationConfig
from .properties import PropertyRangeError


class MovingBoundaryBackend(Protocol):
    def saturation_temperature(self, pressure_pa: float, quality: float) -> float: ...

    def state_pq(self, pressure_pa: float, quality: float) -> ThermoState: ...

    def state_pt(self, pressure_pa: float, temperature_k: float) -> ThermoState: ...

    def state_ph(self, pressure_pa: float, enthalpy_j_kg: float) -> ThermoState: ...


@dataclass(frozen=True)
class MovingBoundaryState:
    low_pressure_pa: float
    high_pressure_pa: float
    evaporator_two_phase_fraction: float
    evaporator_superheat_k: float
    condenser_superheat_fraction: float
    condenser_two_phase_fraction: float
    condenser_subcool_k: float

    @classmethod
    def synthetic_default(cls) -> "MovingBoundaryState":
        return cls(260_000.0, 1_050_000.0, 0.78, 8.0, 0.22, 0.58, 5.0)

    def as_array(self) -> np.ndarray:
        return np.asarray([getattr(self, item.name) for item in fields(self)], dtype=float)

    @classmethod
    def from_array(cls, values: np.ndarray) -> "MovingBoundaryState":
        return cls(*(float(value) for value in values))


@dataclass(frozen=True)
class Inventory:
    low_mass_kg: float
    low_energy_j: float
    high_mass_kg: float
    high_energy_j: float
    evaporator_fractions: tuple[float, float]
    condenser_fractions: tuple[float, float, float]

    def conserved_array(self) -> np.ndarray:
        return np.asarray(
            [self.low_mass_kg, self.low_energy_j, self.high_mass_kg, self.high_energy_j],
            dtype=float,
        )


@dataclass(frozen=True)
class InventoryFlows:
    compressor_kg_s: float
    compressor_in_h_j_kg: float
    compressor_out_h_j_kg: float
    valve_kg_s: float
    valve_h_j_kg: float
    hot_gas_kg_s: float
    hot_gas_h_j_kg: float
    high_stage_compressor_kg_s: float | None = None
    intermediate_to_low_kg_s: float = 0.0
    intermediate_to_low_energy_w: float = 0.0
    high_to_intermediate_kg_s: float = 0.0
    high_to_intermediate_energy_w: float = 0.0

    @classmethod
    def zero(cls) -> "InventoryFlows":
        return cls(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class IntermediateInventory:
    mass_kg: float
    energy_j: float
    thermo: ThermoState


@dataclass(frozen=True)
class IntermediateDerivative:
    pressure_pa_s: float
    enthalpy_j_kg_s: float
    mass_residual_kg_s: float
    energy_residual_w: float


class IntermediateInventoryModel:
    """Finite, well-mixed interstage refrigerant control volume.

    Pressure and specific enthalpy are integration coordinates.  A numerical
    two-by-two mass matrix maps their derivatives to the conserved mass and
    internal-energy rates of the fixed volume.
    """

    def __init__(self, config: SimulationConfig, properties: MovingBoundaryBackend) -> None:
        self.volume_m3 = config.cycle.two_stage.intermediate_volume_m3
        self.properties = properties

    def inventory(self, pressure_pa: float, enthalpy_j_kg: float) -> IntermediateInventory:
        thermo = self.properties.state_ph(float(pressure_pa), float(enthalpy_j_kg))
        mass = self.volume_m3 * max(thermo.density_kg_m3, 1.0e-12)
        return IntermediateInventory(
            mass_kg=mass,
            energy_j=mass * thermo.internal_energy_j_kg,
            thermo=thermo,
        )

    def _jacobian(self, pressure_pa: float, enthalpy_j_kg: float) -> np.ndarray:
        base = np.asarray([pressure_pa, enthalpy_j_kg], dtype=float)
        steps = np.asarray(
            [max(abs(pressure_pa) * 1.0e-5, 10.0), max(abs(enthalpy_j_kg) * 1.0e-6, 1.0)],
            dtype=float,
        )
        jacobian = np.empty((2, 2), dtype=float)
        for index, step in enumerate(steps):
            upper = base.copy()
            lower = base.copy()
            upper[index] += step
            lower[index] -= step
            upper_inventory = self.inventory(float(upper[0]), float(upper[1]))
            lower_inventory = self.inventory(float(lower[0]), float(lower[1]))
            jacobian[:, index] = (
                np.asarray(
                    [upper_inventory.mass_kg, upper_inventory.energy_j],
                    dtype=float,
                )
                - np.asarray(
                    [lower_inventory.mass_kg, lower_inventory.energy_j],
                    dtype=float,
                )
            ) / (2.0 * step)
        if not np.all(np.isfinite(jacobian)):
            raise ValueError("intermediate inventory Jacobian is not finite")
        return jacobian

    def derivative(
        self,
        pressure_pa: float,
        enthalpy_j_kg: float,
        mass_rate_kg_s: float,
        energy_rate_w: float,
    ) -> IntermediateDerivative:
        matrix = self._jacobian(pressure_pa, enthalpy_j_kg)
        rhs = np.asarray([mass_rate_kg_s, energy_rate_w], dtype=float)
        row_scale = np.maximum(np.max(np.abs(matrix), axis=1), np.abs(rhs))
        row_scale = np.maximum(row_scale, np.asarray([1.0e-12, 1.0e-6]))
        scaled_matrix = matrix / row_scale[:, None]
        scaled_rhs = rhs / row_scale
        column_scale = np.maximum(np.max(np.abs(scaled_matrix), axis=0), 1.0e-12)
        solution = np.linalg.solve(
            scaled_matrix / column_scale[None, :],
            scaled_rhs,
        ) / column_scale
        if not np.all(np.isfinite(solution)):
            raise ValueError("intermediate inventory derivative is not finite")
        residual = matrix @ solution - rhs
        return IntermediateDerivative(
            pressure_pa_s=float(solution[0]),
            enthalpy_j_kg_s=float(solution[1]),
            mass_residual_kg_s=float(residual[0]),
            energy_residual_w=float(residual[1]),
        )


@dataclass(frozen=True)
class MovingBoundaryTargets:
    evaporator_two_phase_fraction: float
    condenser_superheat_fraction: float
    condenser_two_phase_fraction: float

    def normalized(
        self,
        evaporator_minimum: float,
        condenser_minimum: float | None = None,
    ) -> "MovingBoundaryTargets":
        """Normalize each exchanger with its own configured zone floor.

        The optional second argument preserves the former one-floor call contract.
        """

        if condenser_minimum is None:
            condenser_minimum = evaporator_minimum
        evaporator = normalize_zone_fractions(
            [self.evaporator_two_phase_fraction, 1.0 - self.evaporator_two_phase_fraction],
            evaporator_minimum,
        )
        condenser = normalize_zone_fractions(
            [
                self.condenser_superheat_fraction,
                self.condenser_two_phase_fraction,
                1.0 - self.condenser_superheat_fraction - self.condenser_two_phase_fraction,
            ],
            condenser_minimum,
        )
        return MovingBoundaryTargets(evaporator[0], condenser[0], condenser[1])


@dataclass(frozen=True)
class BalanceResiduals:
    low_mass_kg_s: float
    low_energy_w: float
    high_mass_kg_s: float
    high_energy_w: float


@dataclass(frozen=True)
class _MovingBoundaryEvaluation:
    inventory: Inventory
    derivative: MovingBoundaryState
    residuals: BalanceResiduals


class MovingBoundaryModel:
    _SOLVED_INDICES = (0, 1, 3, 6)
    _ZONE_INDICES = (2, 4, 5)
    _MATRIX_SIZE = 4
    _MAXIMUM_SCALED_CONDITION_NUMBER = 1.0e10
    _RESIDUAL_RELATIVE_TOLERANCE = 1.0e-8
    _RESIDUAL_ABSOLUTE_TOLERANCES = np.asarray(
        [1.0e-9, 1.0e-3, 1.0e-9, 1.0e-3],
        dtype=float,
    )

    def __init__(self, config: SimulationConfig, properties: MovingBoundaryBackend) -> None:
        self.config = config
        self.properties = properties
        self.zone_time_constant_s = 45.0

    def mode_signature(self, state: MovingBoundaryState) -> str:
        """Return the active phase-zone topology used for switch/event logging."""

        inventory = self.inventory(state)
        evaporator_threshold = 1.05 * self.config.evaporator.minimum_zone_fraction
        condenser_threshold = 1.05 * self.config.condenser.minimum_zone_fraction
        evaporator_names = ("tp", "sh")
        condenser_names = ("sh", "tp", "sc")
        evaporator_active = []
        for name, fraction in zip(
            evaporator_names,
            inventory.evaporator_fractions,
        ):
            if fraction <= evaporator_threshold:
                continue
            if name == "sh" and state.evaporator_superheat_k <= 0.101:
                continue
            evaporator_active.append(name)
        condenser_active = []
        for name, fraction in zip(
            condenser_names,
            inventory.condenser_fractions,
        ):
            if fraction <= condenser_threshold:
                continue
            if name == "sc" and state.condenser_subcool_k <= 0.101:
                continue
            condenser_active.append(name)
        return (
            f"evap:{'+'.join(evaporator_active) or 'none'}"
            f"|cond:{'+'.join(condenser_active) or 'none'}"
        )

    def maximum_subcool_k(self, high_pressure_pa: float) -> float:
        """Return the configured subcool cap reduced to the fluid PT domain.

        This is a model-state boundary, not an extrapolation of the property
        backend.  Backends without temperature metadata retain the configured
        cap for compatibility with synthetic component tests.
        """

        maximum = self.config.refrigerant.maximum_condenser_subcool_k
        saturation_k: float | None = None
        minimum_temperature_k = getattr(
            self.properties,
            "minimum_temperature_k",
            None,
        )
        if minimum_temperature_k is None or not isfinite(float(minimum_temperature_k)):
            return maximum
        if saturation_k is None:
            saturation_k = self.properties.saturation_temperature(
                high_pressure_pa,
                0.0,
            )
        domain_maximum = (
            saturation_k
            - float(minimum_temperature_k)
            - self.config.refrigerant.property_temperature_margin_k
        )
        if domain_maximum <= 0.1:
            raise PropertyRangeError(
                f"{self.config.refrigerant.name} has no valid subcooled PT state at "
                f"P={high_pressure_pa:.3f} Pa with the configured property margin"
            )
        return min(maximum, domain_maximum)

    def maximum_superheat_k(self, low_pressure_pa: float) -> float:
        """Return the configured superheat cap reduced to the fluid PT domain."""

        maximum = self.config.refrigerant.maximum_evaporator_superheat_k
        maximum_temperature_k = getattr(
            self.properties,
            "maximum_temperature_k",
            None,
        )
        if maximum_temperature_k is None or not isfinite(float(maximum_temperature_k)):
            return maximum
        saturation_k = self.properties.saturation_temperature(low_pressure_pa, 1.0)
        domain_maximum = (
            float(maximum_temperature_k)
            - self.config.refrigerant.property_temperature_margin_k
            - saturation_k
        )
        if domain_maximum <= 0.1:
            raise PropertyRangeError(
                f"{self.config.refrigerant.name} has no valid superheated PT state at "
                f"P={low_pressure_pa:.3f} Pa with the configured property margin"
            )
        return min(maximum, domain_maximum)

    def _low_side_inventory(
        self,
        state: MovingBoundaryState,
    ) -> tuple[float, float, tuple[float, float]]:
        evap_min = self.config.evaporator.minimum_zone_fraction
        evap = normalize_zone_fractions(
            [state.evaporator_two_phase_fraction, 1.0 - state.evaporator_two_phase_fraction],
            evap_min,
        )

        low_sat_k = self.properties.saturation_temperature(state.low_pressure_pa, 1.0)
        low_two_phase = self.properties.state_pq(state.low_pressure_pa, 0.5)
        evaporator_superheat_k = min(
            max(state.evaporator_superheat_k, 0.05),
            self.maximum_superheat_k(state.low_pressure_pa),
        )
        low_superheat = self.properties.state_pt(
            state.low_pressure_pa,
            low_sat_k + evaporator_superheat_k,
        )
        low_line = self.properties.state_pt(
            state.low_pressure_pa,
            low_sat_k + max(0.5 * evaporator_superheat_k, 0.05),
        )

        evaporator_volume = self.config.evaporator.refrigerant_volume_m3
        low_mass, low_energy = self._volume_inventory(evaporator_volume * evap[0], low_two_phase)
        mass, energy = self._volume_inventory(evaporator_volume * evap[1], low_superheat)
        low_mass += mass
        low_energy += energy
        mass, energy = self._volume_inventory(self.config.refrigerant.low_line_volume_m3, low_line)
        low_mass += mass
        low_energy += energy
        return low_mass, low_energy, evap

    def _high_side_inventory(
        self,
        state: MovingBoundaryState,
    ) -> tuple[float, float, tuple[float, float, float]]:
        cond_min = self.config.condenser.minimum_zone_fraction
        condenser = normalize_zone_fractions(
            [
                state.condenser_superheat_fraction,
                state.condenser_two_phase_fraction,
                1.0 - state.condenser_superheat_fraction - state.condenser_two_phase_fraction,
            ],
            cond_min,
        )

        high_sat_k = self.properties.saturation_temperature(state.high_pressure_pa, 0.0)
        high_superheat = self.properties.state_pt(state.high_pressure_pa, high_sat_k + 20.0)
        high_two_phase = self.properties.state_pq(state.high_pressure_pa, 0.5)
        condenser_subcool_k = min(
            max(state.condenser_subcool_k, 0.05),
            self.maximum_subcool_k(state.high_pressure_pa),
        )
        high_subcool = self.properties.state_pt(
            state.high_pressure_pa,
            high_sat_k - condenser_subcool_k,
        )
        high_line = self.properties.state_pt(
            state.high_pressure_pa,
            high_sat_k - max(0.5 * condenser_subcool_k, 0.05),
        )

        condenser_volume = self.config.condenser.refrigerant_volume_m3
        high_mass = 0.0
        high_energy = 0.0
        for fraction, thermo in zip(condenser, (high_superheat, high_two_phase, high_subcool)):
            mass, energy = self._volume_inventory(condenser_volume * fraction, thermo)
            high_mass += mass
            high_energy += energy
        mass, energy = self._volume_inventory(self.config.refrigerant.high_line_volume_m3, high_line)
        high_mass += mass
        high_energy += energy
        return high_mass, high_energy, condenser

    def inventory(self, state: MovingBoundaryState) -> Inventory:
        low_mass, low_energy, evap = self._low_side_inventory(state)
        high_mass, high_energy, condenser = self._high_side_inventory(state)

        return Inventory(low_mass, low_energy, high_mass, high_energy, evap, condenser)

    @staticmethod
    def _volume_inventory(volume_m3: float, state: ThermoState) -> tuple[float, float]:
        mass = max(volume_m3, 0.0) * max(state.density_kg_m3, 1.0e-12)
        return mass, mass * state.internal_energy_j_kg

    def _jacobian(self, state: MovingBoundaryState) -> np.ndarray:
        base = state.as_array()
        jacobian = np.empty((4, base.size), dtype=float)
        for index, value in enumerate(base):
            if index in (0, 1):
                step = max(abs(value) * 1.0e-5, 10.0)
            elif index in (2, 4, 5):
                step = 1.0e-6
            else:
                step = 1.0e-4
            upper = base.copy()
            lower = base.copy()
            upper[index] += step
            lower[index] -= step
            upper_state = MovingBoundaryState.from_array(upper)
            lower_state = MovingBoundaryState.from_array(lower)
            if index in (0, 2, 3):
                upper_value = np.asarray(self._low_side_inventory(upper_state)[:2])
                lower_value = np.asarray(self._low_side_inventory(lower_state)[:2])
                jacobian[:2, index] = (upper_value - lower_value) / (2.0 * step)
                jacobian[2:, index] = 0.0
            else:
                upper_value = np.asarray(self._high_side_inventory(upper_state)[:2])
                lower_value = np.asarray(self._high_side_inventory(lower_state)[:2])
                jacobian[:2, index] = 0.0
                jacobian[2:, index] = (upper_value - lower_value) / (2.0 * step)
        return jacobian

    @staticmethod
    def _balance_vector(
        flows: InventoryFlows,
        evaporator_heat_w: float,
        condenser_heat_w: float,
    ) -> np.ndarray:
        low_mass = (
            flows.valve_kg_s
            + flows.hot_gas_kg_s
            + flows.intermediate_to_low_kg_s
            - flows.compressor_kg_s
        )
        low_energy = (
            flows.valve_kg_s * flows.valve_h_j_kg
            + flows.hot_gas_kg_s * flows.hot_gas_h_j_kg
            + flows.intermediate_to_low_energy_w
            - flows.compressor_kg_s * flows.compressor_in_h_j_kg
            + evaporator_heat_w
        )
        high_stage_flow = (
            flows.compressor_kg_s
            if flows.high_stage_compressor_kg_s is None
            else flows.high_stage_compressor_kg_s
        )
        high_mass = (
            high_stage_flow
            - flows.valve_kg_s
            - flows.hot_gas_kg_s
            - flows.high_to_intermediate_kg_s
        )
        high_energy = (
            high_stage_flow * flows.compressor_out_h_j_kg
            - flows.valve_kg_s * flows.valve_h_j_kg
            - flows.hot_gas_kg_s * flows.hot_gas_h_j_kg
            - flows.high_to_intermediate_energy_w
            - condenser_heat_w
        )
        return np.asarray([low_mass, low_energy, high_mass, high_energy], dtype=float)

    @classmethod
    def _validated_balance_residual(
        cls,
        actual: np.ndarray,
        expected: np.ndarray,
        *,
        context: str,
    ) -> np.ndarray:
        actual_values = np.asarray(actual, dtype=float)
        expected_values = np.asarray(expected, dtype=float)
        expected_shape = (cls._MATRIX_SIZE,)
        if actual_values.shape != expected_shape or expected_values.shape != expected_shape:
            raise ValueError(
                f"{context} requires four low/high-side mass and energy balances"
            )
        if not np.all(np.isfinite(actual_values)) or not np.all(
            np.isfinite(expected_values)
        ):
            raise ValueError(f"{context} contains a non-finite balance or residual")

        residual = actual_values - expected_values
        limits = cls._RESIDUAL_ABSOLUTE_TOLERANCES + (
            cls._RESIDUAL_RELATIVE_TOLERANCE
            * np.maximum(np.abs(actual_values), np.abs(expected_values))
        )
        residual_ratios = np.abs(residual) / limits
        if not np.all(np.isfinite(residual_ratios)):
            raise ValueError(f"{context} contains a non-finite normalized residual")
        maximum_ratio = float(np.max(residual_ratios))
        if maximum_ratio > 1.0:
            raise ValueError(
                f"{context} residual exceeds the explicit mass/energy tolerance "
                f"(maximum normalized residual={maximum_ratio:.6g})"
            )
        return residual

    @classmethod
    def _solve_scaled_mass_matrix(
        cls,
        matrix: np.ndarray,
        rhs: np.ndarray,
    ) -> np.ndarray:
        coefficient_matrix = np.asarray(matrix, dtype=float)
        right_hand_side = np.asarray(rhs, dtype=float)
        expected_matrix_shape = (cls._MATRIX_SIZE, cls._MATRIX_SIZE)
        if coefficient_matrix.shape != expected_matrix_shape:
            raise ValueError(
                "moving-boundary mass matrix must be a 4x4 low/high-side balance matrix"
            )
        if right_hand_side.shape != (cls._MATRIX_SIZE,):
            raise ValueError("moving-boundary balance right-hand side must have four entries")
        if not np.all(np.isfinite(coefficient_matrix)) or not np.all(
            np.isfinite(right_hand_side)
        ):
            raise ValueError("moving-boundary mass matrix and balance vector must be finite")

        row_scales = np.max(np.abs(coefficient_matrix), axis=1)
        if np.any(row_scales <= 0.0) or not np.all(np.isfinite(row_scales)):
            raise ValueError(
                "moving-boundary mass matrix is rank deficient before row scaling"
            )
        row_scaled = coefficient_matrix / row_scales[:, None]
        column_scales = np.max(np.abs(row_scaled), axis=0)
        if np.any(column_scales <= 0.0) or not np.all(np.isfinite(column_scales)):
            raise ValueError(
                "moving-boundary mass matrix is rank deficient before column scaling"
            )

        scaled_matrix = row_scaled / column_scales[None, :]
        scaled_rhs = right_hand_side / row_scales
        try:
            singular_values = np.linalg.svd(scaled_matrix, compute_uv=False)
        except np.linalg.LinAlgError as exc:
            raise ValueError(
                "moving-boundary scaled mass-matrix singular-value decomposition failed"
            ) from exc
        if not np.all(np.isfinite(singular_values)) or singular_values.size != cls._MATRIX_SIZE:
            raise ValueError(
                "moving-boundary scaled mass matrix has non-finite singular values"
            )
        rank_tolerance = (
            cls._MATRIX_SIZE
            * np.finfo(float).eps
            * max(float(singular_values[0]), 1.0)
        )
        rank = int(np.count_nonzero(singular_values > rank_tolerance))
        if rank < cls._MATRIX_SIZE:
            raise ValueError(
                f"moving-boundary scaled mass matrix is rank deficient "
                f"(rank={rank}/{cls._MATRIX_SIZE})"
            )
        condition_number = float(singular_values[0] / singular_values[-1])
        if (
            not isfinite(condition_number)
            or condition_number > cls._MAXIMUM_SCALED_CONDITION_NUMBER
        ):
            raise ValueError(
                "moving-boundary scaled mass matrix is ill-conditioned "
                f"(condition={condition_number:.6g}, "
                f"limit={cls._MAXIMUM_SCALED_CONDITION_NUMBER:.6g})"
            )

        try:
            scaled_solution = np.linalg.solve(scaled_matrix, scaled_rhs)
        except np.linalg.LinAlgError as exc:
            raise ValueError("moving-boundary scaled 4x4 mass-matrix solve failed") from exc
        solution = scaled_solution / column_scales
        if not np.all(np.isfinite(solution)):
            raise ValueError("moving-boundary mass-matrix solve produced non-finite derivatives")
        cls._validated_balance_residual(
            coefficient_matrix @ solution,
            right_hand_side,
            context="moving-boundary mass-matrix solve",
        )
        return solution

    def derivative(
        self,
        state: MovingBoundaryState,
        flows: InventoryFlows,
        targets: MovingBoundaryTargets,
        evaporator_heat_w: float,
        condenser_heat_w: float,
    ) -> MovingBoundaryState:
        return self._solve_derivative(
            state,
            flows,
            targets,
            evaporator_heat_w,
            condenser_heat_w,
            self._jacobian(state),
        )

    def _solve_derivative(
        self,
        state: MovingBoundaryState,
        flows: InventoryFlows,
        targets: MovingBoundaryTargets,
        evaporator_heat_w: float,
        condenser_heat_w: float,
        jacobian: np.ndarray,
    ) -> MovingBoundaryState:
        target = targets.normalized(
            self.config.evaporator.minimum_zone_fraction,
            self.config.condenser.minimum_zone_fraction,
        )
        derivative = np.zeros(7, dtype=float)
        derivative[2] = (
            target.evaporator_two_phase_fraction - state.evaporator_two_phase_fraction
        ) / self.zone_time_constant_s
        derivative[4] = (
            target.condenser_superheat_fraction - state.condenser_superheat_fraction
        ) / self.zone_time_constant_s
        derivative[5] = (
            target.condenser_two_phase_fraction - state.condenser_two_phase_fraction
        ) / self.zone_time_constant_s

        # Fixed zone targets must also respect their active topology bounds.
        # The remaining solved thermodynamic states then absorb the balance,
        # preserving mass and energy rather than clipping a derivative after
        # the 4x4 solve.
        zone_bounds = {
            2: (
                max(self.config.evaporator.minimum_zone_fraction, 1.0e-4),
                0.9999,
                state.evaporator_two_phase_fraction,
            ),
            4: (
                max(self.config.condenser.minimum_zone_fraction, 1.0e-4),
                0.9997,
                state.condenser_superheat_fraction,
            ),
            5: (
                max(self.config.condenser.minimum_zone_fraction, 1.0e-4),
                0.9998 - state.condenser_superheat_fraction,
                state.condenser_two_phase_fraction,
            ),
        }
        for index, (lower, upper, value) in zone_bounds.items():
            tolerance = 1.0e-6
            if (value <= lower + tolerance and derivative[index] < 0.0) or (
                value >= upper - tolerance and derivative[index] > 0.0
            ):
                derivative[index] = 0.0

        condenser_minimum = max(
            self.config.condenser.minimum_zone_fraction,
            1.0e-4,
        )
        condenser_subcool_fraction = (
            1.0
            - state.condenser_superheat_fraction
            - state.condenser_two_phase_fraction
        )
        if (
            condenser_subcool_fraction <= 2.0 * condenser_minimum + 1.0e-6
            and derivative[4] + derivative[5] > 0.0
        ):
            # The three condenser fractions form one simplex.  At the
            # disappearing subcool-zone face, motion must be tangent to that
            # face (d f_sh + d f_tp = 0); clipping the sum after integration
            # would create a finite inventory jump.
            tangent_two_phase_rate = -derivative[4]
            if (
                state.condenser_two_phase_fraction
                <= condenser_minimum + 1.0e-6
                and tangent_two_phase_rate < 0.0
            ):
                derivative[4] = 0.0
                derivative[5] = 0.0
            else:
                derivative[5] = tangent_two_phase_rate

        balance = self._balance_vector(flows, evaporator_heat_w, condenser_heat_w)
        fixed_contribution = jacobian[:, self._ZONE_INDICES] @ derivative[list(self._ZONE_INDICES)]
        matrix = jacobian[:, self._SOLVED_INDICES]
        rhs = balance - fixed_contribution
        solved = self._solve_scaled_mass_matrix(matrix, rhs)
        derivative[list(self._SOLVED_INDICES)] = solved

        # When superheat or subcool magnitude vanishes, continuing to solve its
        # outward derivative makes the hidden integrator state diverge while
        # property calls see a clipped value.  Switch the fourth balance
        # coordinate to the corresponding moving phase boundary.  This is the
        # reduced-model active topology used until the magnitude can recover.
        maximum_superheat_k = self.maximum_superheat_k(state.low_pressure_pa)
        maximum_subcool_k = self.maximum_subcool_k(state.high_pressure_pa)
        constrain_superheat = bool(
            (
                state.evaporator_superheat_k <= 0.1005
                and derivative[3] < 0.0
            )
            or (
                state.evaporator_superheat_k >= maximum_superheat_k - 1.0e-3
                and derivative[3] > 0.0
            )
        )
        constrain_subcool = bool(
            (
                state.condenser_subcool_k <= 0.101
                and derivative[6] < -1.0e-5
            )
            or (
                state.condenser_subcool_k >= maximum_subcool_k - 1.0e-3
                and derivative[6] > 0.0
            )
        )
        if constrain_superheat or constrain_subcool:
            matrix_columns = [jacobian[:, 0], jacobian[:, 1]]
            fixed_derivative = np.zeros(7, dtype=float)
            if constrain_superheat:
                derivative[3] = 0.0
                matrix_columns.append(jacobian[:, 2])
            else:
                fixed_derivative[2] = derivative[2]
                matrix_columns.append(jacobian[:, 3])
            if constrain_subcool:
                derivative[6] = 0.0
                # With no independent subcool magnitude, the condenser has
                # two active thermodynamic zones.  Solve their internal
                # boundary motion while keeping their combined fraction
                # constant: d(f_sh) = -d(f_tp).  The corresponding conserved
                # inventory column is J_sh - J_tp.
                matrix_columns.append(jacobian[:, 4] - jacobian[:, 5])
            else:
                fixed_derivative[4] = derivative[4]
                fixed_derivative[5] = derivative[5]
                matrix_columns.append(jacobian[:, 6])
            fixed_contribution = jacobian @ fixed_derivative
            solved = self._solve_scaled_mass_matrix(
                np.column_stack(matrix_columns),
                balance - fixed_contribution,
            )
            high_coordinate = "subcool"
            if constrain_subcool:
                high_coordinate = "distribution"
                candidate_superheat_rate = float(solved[3])
                candidate_two_phase_rate = -candidate_superheat_rate
                condenser_minimum = max(
                    self.config.condenser.minimum_zone_fraction,
                    1.0e-4,
                )
                condenser_superheat_upper = 0.9997
                condenser_two_phase_upper = (
                    0.9998 - state.condenser_superheat_fraction
                )
                two_phase_outward = bool(
                    (
                        state.condenser_two_phase_fraction
                        <= condenser_minimum
                        + max(5.0e-6, 0.05 * condenser_minimum)
                        and candidate_two_phase_rate < -1.0e-7
                    )
                    or (
                        state.condenser_two_phase_fraction
                        >= condenser_two_phase_upper - 1.0e-6
                        and candidate_two_phase_rate > 0.0
                    )
                )
                superheat_outward = bool(
                    (
                        state.condenser_superheat_fraction
                        <= condenser_minimum + 1.0e-6
                        and candidate_superheat_rate < 0.0
                    )
                    or (
                        state.condenser_superheat_fraction
                        >= condenser_superheat_upper - 1.0e-6
                        and candidate_superheat_rate > 0.0
                    )
                )
                if two_phase_outward or superheat_outward:
                    # At a second active zone boundary, solve the remaining
                    # feasible condenser fraction directly.  The absent
                    # fraction and subcool magnitude both stay fixed.
                    high_coordinate = (
                        "superheat_fraction"
                        if two_phase_outward
                        else "two_phase_fraction"
                    )
                    matrix_columns[-1] = (
                        jacobian[:, 4]
                        if high_coordinate == "superheat_fraction"
                        else jacobian[:, 5]
                    )
                    solved = self._solve_scaled_mass_matrix(
                        np.column_stack(matrix_columns),
                        balance - fixed_contribution,
                    )
            derivative[0] = solved[0]
            derivative[1] = solved[1]
            if constrain_superheat:
                derivative[2] = solved[2]
            else:
                derivative[3] = solved[2]
            if constrain_subcool:
                if high_coordinate == "distribution":
                    derivative[4] = solved[3]
                    derivative[5] = -solved[3]
                elif high_coordinate == "superheat_fraction":
                    derivative[4] = solved[3]
                    derivative[5] = 0.0
                else:
                    derivative[4] = 0.0
                    derivative[5] = solved[3]
            else:
                derivative[6] = solved[3]
        return MovingBoundaryState.from_array(derivative)

    def balance_residuals(
        self,
        state: MovingBoundaryState,
        derivative: MovingBoundaryState,
        flows: InventoryFlows,
        evaporator_heat_w: float,
        condenser_heat_w: float,
    ) -> BalanceResiduals:
        return self._residuals_from_jacobian(
            derivative,
            flows,
            evaporator_heat_w,
            condenser_heat_w,
            self._jacobian(state),
        )

    def _residuals_from_jacobian(
        self,
        derivative: MovingBoundaryState,
        flows: InventoryFlows,
        evaporator_heat_w: float,
        condenser_heat_w: float,
        jacobian: np.ndarray,
    ) -> BalanceResiduals:
        actual = jacobian @ derivative.as_array()
        expected = self._balance_vector(flows, evaporator_heat_w, condenser_heat_w)
        residual = self._validated_balance_residual(
            actual,
            expected,
            context="moving-boundary reported balance",
        )
        return BalanceResiduals(
            low_mass_kg_s=float(residual[0]),
            low_energy_w=float(residual[1]),
            high_mass_kg_s=float(residual[2]),
            high_energy_w=float(residual[3]),
        )

    def evaluate(
        self,
        state: MovingBoundaryState,
        flows: InventoryFlows,
        targets: MovingBoundaryTargets,
        evaporator_heat_w: float,
        condenser_heat_w: float,
    ) -> _MovingBoundaryEvaluation:
        jacobian = self._jacobian(state)
        derivative = self._solve_derivative(
            state,
            flows,
            targets,
            evaporator_heat_w,
            condenser_heat_w,
            jacobian,
        )
        residuals = self._residuals_from_jacobian(
            derivative,
            flows,
            evaporator_heat_w,
            condenser_heat_w,
            jacobian,
        )
        return _MovingBoundaryEvaluation(self.inventory(state), derivative, residuals)
