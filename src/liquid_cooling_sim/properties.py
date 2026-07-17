"""CoolProp wrappers with explicit range errors and SI-only outputs."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import isfinite, nan, nextafter

import CoolProp.CoolProp as CP
from CoolProp import AbstractState

from .components import ThermoState


class PropertyError(RuntimeError):
    """Base property evaluation error."""


class PropertyRangeError(PropertyError):
    """Requested state is outside the selected fluid model's range."""


_MAXIMUM_SATURATION_PRESSURE_CRITICAL_FRACTION = 0.99


class CoolPropRefrigerantBackend:
    def __init__(self, fluid_name: str) -> None:
        self.fluid_name = fluid_name
        try:
            self._state = AbstractState("HEOS", fluid_name)
        except Exception as exc:  # pragma: no cover - CoolProp message varies by platform
            raise PropertyError(f"cannot initialize refrigerant {fluid_name!r}: {exc}") from exc
        try:
            self.critical_pressure_pa = float(self._state.p_critical())
        except Exception as exc:  # pragma: no cover - CoolProp message varies by platform
            raise PropertyError(
                f"cannot determine refrigerant {fluid_name!r} critical pressure: {exc}"
            ) from exc
        if not isfinite(self.critical_pressure_pa) or self.critical_pressure_pa <= 0.0:
            raise PropertyError(
                f"refrigerant {fluid_name!r} critical pressure is not finite and positive"
            )
        try:
            self.minimum_temperature_k = float(self._state.Tmin())
            self.maximum_temperature_k = float(self._state.Tmax())
        except Exception as exc:  # pragma: no cover - CoolProp message varies by platform
            raise PropertyError(
                f"cannot determine refrigerant {fluid_name!r} temperature range: {exc}"
            ) from exc
        if (
            not isfinite(self.minimum_temperature_k)
            or not isfinite(self.maximum_temperature_k)
            or self.minimum_temperature_k >= self.maximum_temperature_k
        ):
            raise PropertyError(
                f"refrigerant {fluid_name!r} temperature range is invalid"
            )
        # PQ updates become singular at the critical point.  Keep all runtime
        # saturation states at least one percent below the backend-derived value.
        self.maximum_saturation_pressure_pa = nextafter(
            _MAXIMUM_SATURATION_PRESSURE_CRITICAL_FRACTION
            * self.critical_pressure_pa,
            0.0,
        )
        self._state_pq_cached = lru_cache(maxsize=512)(self._state_pq_uncached)
        self._state_pt_cached = lru_cache(maxsize=512)(self._state_pt_uncached)
        self._state_ps_cached = lru_cache(maxsize=512)(self._state_ps_uncached)
        self._state_ph_cached = lru_cache(maxsize=512)(self._state_ph_uncached)

    def _capture(self) -> ThermoState:
        try:
            cp = self._state.cpmass()
        except Exception:
            cp = nan
        return ThermoState(
            pressure_pa=float(self._state.p()),
            temperature_k=float(self._state.T()),
            enthalpy_j_kg=float(self._state.hmass()),
            entropy_j_kg_k=float(self._state.smass()),
            density_kg_m3=float(self._state.rhomass()),
            internal_energy_j_kg=float(self._state.umass()),
            cp_j_kg_k=float(cp),
        )

    def _update(self, input_pair: int, first: float, second: float, label: str) -> ThermoState:
        try:
            self._state.update(input_pair, first, second)
            return self._capture()
        except Exception as exc:
            raise PropertyRangeError(
                f"{self.fluid_name} property state {label} is invalid: {exc}"
            ) from exc

    def state_pq(self, pressure_pa: float, quality: float) -> ThermoState:
        if not 0.0 <= quality <= 1.0:
            raise PropertyRangeError("vapor quality must lie in [0, 1]")
        return self._state_pq_cached(pressure_pa, quality)

    def _state_pq_uncached(self, pressure_pa: float, quality: float) -> ThermoState:
        return self._update(CP.PQ_INPUTS, pressure_pa, quality, f"P={pressure_pa}, Q={quality}")

    def state_pt(self, pressure_pa: float, temperature_k: float) -> ThermoState:
        if not self.minimum_temperature_k <= temperature_k <= self.maximum_temperature_k:
            raise PropertyRangeError(
                f"{self.fluid_name} temperature {temperature_k:.3f} K is outside "
                f"[{self.minimum_temperature_k:.3f}, {self.maximum_temperature_k:.3f}] K "
                f"at P={pressure_pa:.3f} Pa"
            )
        return self._state_pt_cached(pressure_pa, temperature_k)

    def _state_pt_uncached(self, pressure_pa: float, temperature_k: float) -> ThermoState:
        return self._update(
            CP.PT_INPUTS,
            pressure_pa,
            temperature_k,
            f"P={pressure_pa}, T={temperature_k}",
        )

    def state_ps(self, pressure_pa: float, entropy_j_kg_k: float) -> ThermoState:
        return self._state_ps_cached(pressure_pa, entropy_j_kg_k)

    def _state_ps_uncached(self, pressure_pa: float, entropy_j_kg_k: float) -> ThermoState:
        return self._update(
            CP.PSmass_INPUTS,
            pressure_pa,
            entropy_j_kg_k,
            f"P={pressure_pa}, S={entropy_j_kg_k}",
        )

    def state_ph(self, pressure_pa: float, enthalpy_j_kg: float) -> ThermoState:
        return self._state_ph_cached(pressure_pa, enthalpy_j_kg)

    def _state_ph_uncached(self, pressure_pa: float, enthalpy_j_kg: float) -> ThermoState:
        return self._update(
            CP.HmassP_INPUTS,
            enthalpy_j_kg,
            pressure_pa,
            f"P={pressure_pa}, H={enthalpy_j_kg}",
        )

    def saturation_temperature(self, pressure_pa: float, quality: float) -> float:
        return self.state_pq(pressure_pa, quality).temperature_k


@dataclass(frozen=True)
class CoolantState:
    temperature_k: float
    pressure_pa: float
    density_kg_m3: float
    cp_j_kg_k: float
    viscosity_pa_s: float
    conductivity_w_m_k: float
    enthalpy_j_kg: float


class CoolantPropertyBackend:
    def __init__(self, fluid_name: str) -> None:
        self.fluid_name = fluid_name
        try:
            self.minimum_temperature_k = float(
                CP.PropsSI("Tmin", "T", 0.0, "P", 0.0, fluid_name)
            )
            self.maximum_temperature_k = float(
                CP.PropsSI("Tmax", "T", 0.0, "P", 0.0, fluid_name)
            )
        except Exception as exc:
            raise PropertyError(f"cannot initialize coolant {fluid_name!r}: {exc}") from exc
        self._state_tp_cached = lru_cache(maxsize=512)(self._state_tp_uncached)

    def state_tp(self, temperature_k: float, pressure_pa: float) -> CoolantState:
        if not self.minimum_temperature_k <= temperature_k <= self.maximum_temperature_k:
            raise PropertyRangeError(
                f"{self.fluid_name} temperature {temperature_k:.3f} K is outside "
                f"[{self.minimum_temperature_k:.3f}, {self.maximum_temperature_k:.3f}] K"
            )
        return self._state_tp_cached(temperature_k, pressure_pa)

    def _state_tp_uncached(self, temperature_k: float, pressure_pa: float) -> CoolantState:
        try:
            args = ("T", temperature_k, "P", pressure_pa, self.fluid_name)
            return CoolantState(
                temperature_k=temperature_k,
                pressure_pa=pressure_pa,
                density_kg_m3=float(CP.PropsSI("Dmass", *args)),
                cp_j_kg_k=float(CP.PropsSI("Cpmass", *args)),
                viscosity_pa_s=float(CP.PropsSI("V", *args)),
                conductivity_w_m_k=float(CP.PropsSI("L", *args)),
                enthalpy_j_kg=float(CP.PropsSI("Hmass", *args)),
            )
        except Exception as exc:
            raise PropertyRangeError(
                f"{self.fluid_name} coolant state T={temperature_k}, P={pressure_pa} is invalid: {exc}"
            ) from exc
