"""CoolProp wrappers with explicit range errors and SI-only outputs."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import isfinite, nan, nextafter
from threading import RLock

import CoolProp.CoolProp as CP
from CoolProp import AbstractState
from scipy.optimize import brentq

from .components import ThermoState


class PropertyError(RuntimeError):
    """Base property evaluation error."""


class PropertyRangeError(PropertyError):
    """Requested state is outside the selected fluid model's range."""


_MAXIMUM_SATURATION_PRESSURE_CRITICAL_FRACTION = 0.99
_R454C_NEWTON_MAXIMUM_ITERATIONS = 12
_R454C_DENSITY_NEWTON_MAXIMUM_ITERATIONS = 20
_R454C_TEMPERATURE_BOUND_EPSILON_K = 1.0e-6


@dataclass(frozen=True, slots=True)
class _RefrigerantBackendSpec:
    backend_fluid_name: str
    backend: str = "HEOS"
    mass_fractions: tuple[float, ...] | None = None
    mole_fractions: tuple[float, ...] | None = None
    critical_pressure_pa: float | None = None
    minimum_temperature_k: float | None = None
    maximum_temperature_k: float | None = None
    maximum_saturation_pressure_pa: float | None = None
    model_description: str = "CoolProp HEOS"
    use_r454c_heos_fast_flash: bool = False


def _refrigerant_backend_spec(fluid_name: str) -> _RefrigerantBackendSpec:
    """Map public engineering designations to explicit CoolProp models."""

    normalized = fluid_name.strip()
    if normalized.upper().startswith("HEOS::"):
        normalized = normalized[6:]
    aliases = {
        "R290": _RefrigerantBackendSpec("Propane"),
        "PROPANE": _RefrigerantBackendSpec("Propane"),
        "R717": _RefrigerantBackendSpec("Ammonia"),
        "AMMONIA": _RefrigerantBackendSpec("Ammonia"),
        "NH3": _RefrigerantBackendSpec("Ammonia"),
        "R744": _RefrigerantBackendSpec(
            "CarbonDioxide",
            model_description="CoolProp HEOS R744/CO2",
        ),
        "CO2": _RefrigerantBackendSpec(
            "CarbonDioxide",
            model_description="CoolProp HEOS R744/CO2",
        ),
        "CARBONDIOXIDE": _RefrigerantBackendSpec(
            "CarbonDioxide",
            model_description="CoolProp HEOS R744/CO2",
        ),
        "R404A": _RefrigerantBackendSpec(
            "R404A.mix",
            model_description="CoolProp HEOS predefined fixed-composition R404A blend",
        ),
        "R407C": _RefrigerantBackendSpec(
            "R407C.mix",
            model_description="CoolProp HEOS predefined fixed-composition R407C blend",
        ),
        "R448A": _RefrigerantBackendSpec(
            "R448A.mix",
            model_description="CoolProp HEOS predefined fixed-composition R448A blend",
        ),
        "R449A": _RefrigerantBackendSpec(
            "R449A.mix",
            model_description="CoolProp HEOS predefined fixed-composition R449A blend",
        ),
        "R507A": _RefrigerantBackendSpec(
            "R507A.mix",
            model_description="CoolProp HEOS predefined fixed-composition R507A blend",
        ),
        "R508B": _RefrigerantBackendSpec(
            "R508B.mix",
            model_description="CoolProp HEOS predefined fixed-composition R508B blend",
        ),
        "R513A": _RefrigerantBackendSpec(
            "R513A.mix",
            model_description="CoolProp HEOS predefined fixed-composition R513A blend",
        ),
        "R441A": _RefrigerantBackendSpec(
            "R441A.mix",
            model_description="CoolProp HEOS predefined fixed-composition R441A blend",
        ),
        "R445A": _RefrigerantBackendSpec(
            "R445A.mix",
            model_description="CoolProp HEOS predefined fixed-composition R445A blend",
        ),
        # ASHRAE composition is 21.5/78.5 mass-% R32/R1234yf. CoolProp 8.0
        # exposes it as a predefined mixture with the required .mix suffix.
        "R454C": _RefrigerantBackendSpec(
            "R454C.mix",
            model_description=(
                "CoolProp HEOS fixed-composition R454C with phase-envelope fast flashes"
            ),
            use_r454c_heos_fast_flash=True,
        ),
        # The full HEOS R454C mixture is the default and is used by the built-in
        # preset.  The explicitly named approximation below exists only for
        # deliberate manual experiments; its name cannot be confused with the
        # exact preset.  Fixed mole fractions correspond to the CoolProp
        # predefined 21.5/78.5 mass-% R32/R1234yf composition.
        "R454C-PR-APPROX": _RefrigerantBackendSpec(
            "R32&R1234yf",
            backend="PR",
            mole_fractions=(0.375149546574766, 0.6248504534252339),
            critical_pressure_pa=4_370_459.600637634,
            minimum_temperature_k=127.12970431651205,
            maximum_temperature_k=419.3787386643691,
            # CoolProp's cubic phase envelope becomes non-physical close to
            # the mixture critical locus.  Keep the dynamic model on the
            # monotonic portion verified for both bubble and dew flashes.
            maximum_saturation_pressure_pa=3_800_000.0,
            model_description=(
                "CoolProp Peng-Robinson fixed-composition R454C trend approximation"
            ),
        ),
    }
    aliases["R454C.MIX"] = aliases["R454C"]
    for designation in (
        "R404A",
        "R407C",
        "R448A",
        "R449A",
        "R507A",
        "R508B",
        "R513A",
        "R441A",
        "R445A",
    ):
        aliases[f"{designation}.MIX"] = aliases[designation]
    if normalized.upper() == "R77":
        raise PropertyError(
            "R77 is not a CoolProp/ASHRAE refrigerant designation in this model; "
            "if carbon dioxide was intended, use R744 (CO2) explicitly"
        )
    return aliases.get(
        normalized.upper(),
        _RefrigerantBackendSpec(normalized),
    )


class CoolPropRefrigerantBackend:
    def __init__(self, fluid_name: str) -> None:
        self.fluid_name = fluid_name
        specification = _refrigerant_backend_spec(fluid_name)
        self.backend_fluid_name = specification.backend_fluid_name
        self.backend_name = specification.backend
        self.component_mass_fractions = specification.mass_fractions
        self.component_mole_fractions = specification.mole_fractions
        self.model_description = specification.model_description
        self.uses_r454c_heos_fast_flash = specification.use_r454c_heos_fast_flash
        # CoolProp AbstractState is mutable.  Caches are intentionally owned by
        # each backend instance and this lock prevents concurrent cache misses
        # from interleaving updates on either of the two per-instance states.
        self._state_lock = RLock()
        try:
            self._state = AbstractState(self.backend_name, self.backend_fluid_name)
            if self.component_mass_fractions is not None:
                self._state.set_mass_fractions(self.component_mass_fractions)
            if self.component_mole_fractions is not None:
                self._state.set_mole_fractions(self.component_mole_fractions)
            self._direct_flash_state: AbstractState | None = None
            if self.uses_r454c_heos_fast_flash:
                # Mixture P-Q flashes in CoolProp 8 are not reliably branch
                # selected until the phase envelope has been built.  Keep a
                # second, raw HEOS state because native P-H flashes can fail on
                # a phase-envelope-enabled state for otherwise valid inputs.
                self._state.build_phase_envelope("")
                self._direct_flash_state = AbstractState(
                    self.backend_name,
                    self.backend_fluid_name,
                )
                if self.component_mass_fractions is not None:
                    self._direct_flash_state.set_mass_fractions(
                        self.component_mass_fractions
                    )
                if self.component_mole_fractions is not None:
                    self._direct_flash_state.set_mole_fractions(
                        self.component_mole_fractions
                    )
        except Exception as exc:  # pragma: no cover - CoolProp message varies by platform
            raise PropertyError(f"cannot initialize refrigerant {fluid_name!r}: {exc}") from exc
        mixture_critical_point = None
        if specification.critical_pressure_pa is None:
            try:
                self.critical_pressure_pa = float(self._state.p_critical())
            except Exception as scalar_critical_error:
                # Several predefined blends expose multiple critical loci in
                # CoolProp 8.  Select the stable positive point with the
                # highest pressure instead of rejecting an otherwise usable
                # fixed-composition property model.
                try:
                    stable_points = [
                        point
                        for point in self._state.all_critical_points()
                        if bool(point.stable)
                        and isfinite(float(point.p))
                        and float(point.p) > 0.0
                        and isfinite(float(point.T))
                        and float(point.T) > 0.0
                    ]
                    if not stable_points:
                        raise ValueError("no stable positive critical point")
                    mixture_critical_point = max(
                        stable_points,
                        key=lambda point: float(point.p),
                    )
                    self.critical_pressure_pa = float(mixture_critical_point.p)
                except Exception as critical_locus_error:  # pragma: no cover
                    raise PropertyError(
                        f"cannot determine refrigerant {fluid_name!r} critical pressure: "
                        f"{scalar_critical_error}; critical-locus fallback: "
                        f"{critical_locus_error}"
                    ) from critical_locus_error
        else:
            self.critical_pressure_pa = specification.critical_pressure_pa
        if not isfinite(self.critical_pressure_pa) or self.critical_pressure_pa <= 0.0:
            raise PropertyError(
                f"refrigerant {fluid_name!r} critical pressure is not finite and positive"
            )
        try:
            self.critical_temperature_k = (
                float(mixture_critical_point.T)
                if mixture_critical_point is not None
                else float(self._state.T_critical())
            )
        except Exception:
            # Some mixture backends expose several critical loci and therefore
            # have no single scalar critical temperature.  Pure-fluid R744
            # does, while the dynamic pressure ceiling remains authoritative
            # for every backend.
            self.critical_temperature_k = None
        if self.critical_temperature_k is not None and (
            not isfinite(self.critical_temperature_k)
            or self.critical_temperature_k <= 0.0
        ):
            raise PropertyError(
                f"refrigerant {fluid_name!r} critical temperature is not finite and positive"
            )
        try:
            backend_minimum_temperature_k = float(self._state.Tmin())
            backend_maximum_temperature_k = float(self._state.Tmax())
        except Exception as exc:  # pragma: no cover - CoolProp message varies by platform
            raise PropertyError(
                f"cannot determine refrigerant {fluid_name!r} temperature range: {exc}"
            ) from exc
        self.minimum_temperature_k = (
            specification.minimum_temperature_k
            if specification.minimum_temperature_k is not None
            else backend_minimum_temperature_k
        )
        self.maximum_temperature_k = (
            specification.maximum_temperature_k
            if specification.maximum_temperature_k is not None
            else backend_maximum_temperature_k
        )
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
        saturation_ceiling_pa = specification.maximum_saturation_pressure_pa
        if saturation_ceiling_pa is None:
            saturation_ceiling_pa = (
                _MAXIMUM_SATURATION_PRESSURE_CRITICAL_FRACTION
                * self.critical_pressure_pa
            )
        self.maximum_saturation_pressure_pa = nextafter(saturation_ceiling_pa, 0.0)
        self._state_pq_cached = lru_cache(maxsize=512)(self._state_pq_uncached)
        self._state_pt_cached = lru_cache(maxsize=512)(self._state_pt_uncached)
        self._state_ps_cached = lru_cache(maxsize=512)(self._state_ps_uncached)
        self._state_ph_cached = lru_cache(maxsize=512)(self._state_ph_uncached)

    @staticmethod
    def _capture_state(state: AbstractState) -> ThermoState:
        try:
            cp = state.cpmass()
        except Exception:
            cp = nan
        return ThermoState(
            pressure_pa=float(state.p()),
            temperature_k=float(state.T()),
            enthalpy_j_kg=float(state.hmass()),
            entropy_j_kg_k=float(state.smass()),
            density_kg_m3=float(state.rhomass()),
            internal_energy_j_kg=float(state.umass()),
            cp_j_kg_k=float(cp),
        )

    def _capture(self) -> ThermoState:
        return self._capture_state(self._state)

    def _update(self, input_pair: int, first: float, second: float, label: str) -> ThermoState:
        try:
            with self._state_lock:
                self._state.update(input_pair, first, second)
                return self._capture()
        except Exception as exc:
            raise PropertyRangeError(
                f"{self.fluid_name} property state {label} is invalid: {exc}"
            ) from exc

    def _direct_flash(
        self,
        input_pair: int,
        first: float,
        second: float,
        label: str,
    ) -> ThermoState:
        state = self._direct_flash_state
        if state is None:  # pragma: no cover - guarded by the R454C fast-path flag
            return self._update(input_pair, first, second, label)
        try:
            state.update(input_pair, first, second)
            return self._capture_state(state)
        except Exception as exc:
            raise PropertyRangeError(
                f"{self.fluid_name} property state {label} is invalid: {exc}"
            ) from exc

    def state_pq(self, pressure_pa: float, quality: float) -> ThermoState:
        if not 0.0 <= quality <= 1.0:
            raise PropertyRangeError("vapor quality must lie in [0, 1]")
        if not isfinite(pressure_pa) or pressure_pa <= 0.0:
            raise PropertyRangeError("saturation pressure must be finite and positive")
        if pressure_pa >= self.maximum_saturation_pressure_pa:
            raise PropertyRangeError(
                f"{self.fluid_name} saturation pressure {pressure_pa:.3f} Pa reaches or "
                "exceeds the supported saturation-pressure ceiling "
                f"{self.maximum_saturation_pressure_pa:.3f} Pa below the critical point"
            )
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
        if self.uses_r454c_heos_fast_flash:
            with self._state_lock:
                try:
                    return self._r454c_pt_fast(pressure_pa, temperature_k)
                except Exception:
                    # Supercritical and in-envelope P-T inputs remain the
                    # responsibility of CoolProp's general HEOS flash.
                    pass
        return self._update(
            CP.PT_INPUTS,
            pressure_pa,
            temperature_k,
            f"P={pressure_pa}, T={temperature_k}",
        )

    def _r454c_pt_density_newton(
        self,
        pressure_pa: float,
        temperature_k: float,
        *,
        saturation_temperature_k: float,
        saturation_density_kg_m3: float,
        vapor_side: bool,
    ) -> ThermoState:
        """Solve an unambiguous single-phase P-T state on the exact HEOS EOS.

        CoolProp's generic mixture P-T flash repeatedly performs phase
        stability work close to the bubble/dew boundary.  The caller has
        already classified the requested temperature against the exact phase
        envelope, so density is the only unknown.  Dmass-T updates plus the
        exact HEOS derivative ``dp/drho|T`` retain the same thermodynamic model
        while avoiding that redundant phase search.
        """

        if vapor_side:
            lower_density_kg_m3 = max(
                1.0e-12,
                saturation_density_kg_m3 * 1.0e-6,
            )
            upper_density_kg_m3 = saturation_density_kg_m3
            density_kg_m3 = saturation_density_kg_m3 * (
                saturation_temperature_k / temperature_k
            )
            imposed_phase = CP.iphase_gas
        else:
            lower_density_kg_m3 = saturation_density_kg_m3
            upper_density_kg_m3 = saturation_density_kg_m3 * 2.0
            imposed_phase = CP.iphase_liquid
            # A thermal-expansion estimate is only an initial guess; every
            # returned state satisfies the full HEOS pressure residual below.
            density_kg_m3 = saturation_density_kg_m3 * (
                1.0
                + 8.0e-4
                * max(saturation_temperature_k - temperature_k, 0.0)
            )
        density_kg_m3 = min(
            nextafter(upper_density_kg_m3, lower_density_kg_m3),
            max(
                nextafter(lower_density_kg_m3, upper_density_kg_m3),
                density_kg_m3,
            ),
        )

        self._state.specify_phase(imposed_phase)
        try:
            pressure_tolerance_pa = max(1.0e-2, abs(pressure_pa) * 1.0e-10)
            for _ in range(_R454C_DENSITY_NEWTON_MAXIMUM_ITERATIONS):
                self._state.update(
                    CP.DmassT_INPUTS,
                    density_kg_m3,
                    temperature_k,
                )
                pressure_residual_pa = float(self._state.p()) - pressure_pa
                if abs(pressure_residual_pa) <= pressure_tolerance_pa:
                    return self._capture()
                pressure_density_derivative = float(
                    self._state.first_partial_deriv(
                        CP.iP,
                        CP.iDmass,
                        CP.iT,
                    )
                )
                if (
                    not isfinite(pressure_density_derivative)
                    or pressure_density_derivative <= 0.0
                ):
                    raise ValueError("HEOS dp/drho|T is not positive")

                if pressure_residual_pa > 0.0:
                    upper_density_kg_m3 = density_kg_m3
                else:
                    lower_density_kg_m3 = density_kg_m3
                candidate_density_kg_m3 = (
                    density_kg_m3
                    - pressure_residual_pa / pressure_density_derivative
                )
                if not (
                    lower_density_kg_m3
                    < candidate_density_kg_m3
                    < upper_density_kg_m3
                ):
                    candidate_density_kg_m3 = 0.5 * (
                        lower_density_kg_m3 + upper_density_kg_m3
                    )
                density_kg_m3 = candidate_density_kg_m3
        finally:
            self._state.unspecify_phase()
        raise ValueError(
            "R454C density Newton P-T flash did not converge in "
            f"{_R454C_DENSITY_NEWTON_MAXIMUM_ITERATIONS} iterations"
        )

    def _r454c_pt_fast(
        self,
        pressure_pa: float,
        temperature_k: float,
    ) -> ThermoState:
        self._state.update(CP.PQ_INPUTS, pressure_pa, 1.0)
        dew_temperature_k = float(self._state.T())
        dew_density_kg_m3 = float(self._state.rhomass())
        if temperature_k > dew_temperature_k:
            return self._r454c_pt_density_newton(
                pressure_pa,
                temperature_k,
                saturation_temperature_k=dew_temperature_k,
                saturation_density_kg_m3=dew_density_kg_m3,
                vapor_side=True,
            )

        self._state.update(CP.PQ_INPUTS, pressure_pa, 0.0)
        bubble_temperature_k = float(self._state.T())
        bubble_density_kg_m3 = float(self._state.rhomass())
        if temperature_k < bubble_temperature_k:
            return self._r454c_pt_density_newton(
                pressure_pa,
                temperature_k,
                saturation_temperature_k=bubble_temperature_k,
                saturation_density_kg_m3=bubble_density_kg_m3,
                vapor_side=False,
            )
        raise ValueError("R454C P-T state lies inside the two-phase envelope")

    def state_ps(self, pressure_pa: float, entropy_j_kg_k: float) -> ThermoState:
        return self._state_ps_cached(pressure_pa, entropy_j_kg_k)

    def _r454c_newton_pt_flash(
        self,
        pressure_pa: float,
        target: float,
        *,
        property_name: str,
        vapor_side: bool,
    ) -> ThermoState:
        """Invert a single-phase HEOS state with exact thermodynamic derivatives.

        The compressor only requests a superheated P-S state.  P-H is requested
        for both compressor discharge and the expansion-valve outlet; the
        two-phase P-H branch is handled separately below.  At constant pressure,
        ``dh/dT = cp`` and ``ds/dT = cp/T``, so a safeguarded Newton iteration
        avoids CoolProp's much more expensive generic mixture flash without
        changing the underlying HEOS equation of state.
        """

        quality = 1.0 if vapor_side else 0.0
        self._state.update(CP.PQ_INPUTS, pressure_pa, quality)
        saturation_temperature_k = float(self._state.T())
        saturation_density_kg_m3 = float(self._state.rhomass())
        if property_name == "enthalpy":
            saturation_value = float(self._state.hmass())
            saturation_derivative = float(self._state.cpmass())
            tolerance = max(1.0e-4, abs(target) * 1.0e-10)
        elif property_name == "entropy":
            saturation_value = float(self._state.smass())
            saturation_derivative = (
                float(self._state.cpmass()) / saturation_temperature_k
            )
            tolerance = max(1.0e-7, abs(target) * 1.0e-10)
        else:  # pragma: no cover - private method has two fixed callers
            raise ValueError(f"unsupported Newton property {property_name!r}")
        if not isfinite(saturation_derivative) or saturation_derivative <= 0.0:
            raise ValueError("saturation property derivative is not positive")
        if abs(saturation_value - target) <= tolerance:
            return self._capture()
        if vapor_side and target < saturation_value:
            raise ValueError("target lies below the saturated-vapor boundary")
        if not vapor_side and target > saturation_value:
            raise ValueError("target lies above the saturated-liquid boundary")

        lower_temperature_k = nextafter(self.minimum_temperature_k, float("inf"))
        upper_temperature_k = nextafter(self.maximum_temperature_k, 0.0)
        if vapor_side:
            lower_temperature_k = max(
                lower_temperature_k,
                saturation_temperature_k
                + _R454C_TEMPERATURE_BOUND_EPSILON_K,
            )
        else:
            upper_temperature_k = min(
                upper_temperature_k,
                saturation_temperature_k
                - _R454C_TEMPERATURE_BOUND_EPSILON_K,
            )
        if lower_temperature_k >= upper_temperature_k:
            raise ValueError("single-phase temperature bracket is empty")
        temperature_k = saturation_temperature_k + (
            target - saturation_value
        ) / saturation_derivative
        temperature_k = min(
            nextafter(upper_temperature_k, lower_temperature_k),
            max(
                nextafter(lower_temperature_k, upper_temperature_k),
                temperature_k,
            ),
        )

        for _ in range(_R454C_NEWTON_MAXIMUM_ITERATIONS):
            self._r454c_pt_density_newton(
                pressure_pa,
                temperature_k,
                saturation_temperature_k=saturation_temperature_k,
                saturation_density_kg_m3=saturation_density_kg_m3,
                vapor_side=vapor_side,
            )
            if property_name == "enthalpy":
                value = float(self._state.hmass())
                derivative = float(self._state.cpmass())
            else:
                value = float(self._state.smass())
                derivative = float(self._state.cpmass()) / temperature_k
            residual = value - target
            if abs(residual) <= tolerance:
                return self._capture()
            if not isfinite(derivative) or derivative <= 0.0:
                raise ValueError("single-phase property derivative is not positive")

            # Both h(T)|p and s(T)|p are monotonic in a stable single phase.
            if residual > 0.0:
                upper_temperature_k = temperature_k
            else:
                lower_temperature_k = temperature_k
            candidate_temperature_k = temperature_k - residual / derivative
            if not (
                lower_temperature_k
                < candidate_temperature_k
                < upper_temperature_k
            ):
                candidate_temperature_k = 0.5 * (
                    lower_temperature_k + upper_temperature_k
                )
            temperature_k = candidate_temperature_k
        raise ValueError(
            f"R454C {property_name} Newton flash did not converge in "
            f"{_R454C_NEWTON_MAXIMUM_ITERATIONS} iterations"
        )

    def _r454c_ph_fast(
        self,
        pressure_pa: float,
        enthalpy_j_kg: float,
    ) -> ThermoState:
        self._state.update(CP.PQ_INPUTS, pressure_pa, 0.0)
        saturated_liquid_enthalpy_j_kg = float(self._state.hmass())
        self._state.update(CP.PQ_INPUTS, pressure_pa, 1.0)
        saturated_vapor_enthalpy_j_kg = float(self._state.hmass())
        if saturated_vapor_enthalpy_j_kg <= saturated_liquid_enthalpy_j_kg:
            raise ValueError("R454C saturation enthalpy interval is not positive")

        if (
            saturated_liquid_enthalpy_j_kg
            <= enthalpy_j_kg
            <= saturated_vapor_enthalpy_j_kg
        ):
            def enthalpy_residual(quality: float) -> float:
                self._state.update(CP.PQ_INPUTS, pressure_pa, quality)
                return float(self._state.hmass()) - enthalpy_j_kg

            quality = brentq(
                enthalpy_residual,
                0.0,
                1.0,
                xtol=1.0e-10,
                maxiter=50,
            )
            self._state.update(CP.PQ_INPUTS, pressure_pa, quality)
            return self._capture()

        return self._r454c_newton_pt_flash(
            pressure_pa,
            enthalpy_j_kg,
            property_name="enthalpy",
            vapor_side=enthalpy_j_kg > saturated_vapor_enthalpy_j_kg,
        )

    def _state_ps_uncached(self, pressure_pa: float, entropy_j_kg_k: float) -> ThermoState:
        if self.uses_r454c_heos_fast_flash:
            label = f"P={pressure_pa}, S={entropy_j_kg_k}"
            with self._state_lock:
                try:
                    return self._r454c_newton_pt_flash(
                        pressure_pa,
                        entropy_j_kg_k,
                        property_name="entropy",
                        vapor_side=True,
                    )
                except Exception:
                    # The generic raw HEOS flash is slower but covers unusual
                    # liquid/two-phase inputs outside the compressor contract.
                    return self._direct_flash(
                        CP.PSmass_INPUTS,
                        pressure_pa,
                        entropy_j_kg_k,
                        label,
                    )
        return self._update(
            CP.PSmass_INPUTS,
            pressure_pa,
            entropy_j_kg_k,
            f"P={pressure_pa}, S={entropy_j_kg_k}",
        )

    def state_ph(self, pressure_pa: float, enthalpy_j_kg: float) -> ThermoState:
        return self._state_ph_cached(pressure_pa, enthalpy_j_kg)

    def _state_ph_uncached(self, pressure_pa: float, enthalpy_j_kg: float) -> ThermoState:
        if self.uses_r454c_heos_fast_flash:
            label = f"P={pressure_pa}, H={enthalpy_j_kg}"
            with self._state_lock:
                try:
                    return self._r454c_ph_fast(pressure_pa, enthalpy_j_kg)
                except Exception:
                    return self._direct_flash(
                        CP.HmassP_INPUTS,
                        enthalpy_j_kg,
                        pressure_pa,
                        label,
                    )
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
        self._state: AbstractState | None = None
        abstract_state_error: Exception | None = None
        try:
            self._state = self._build_abstract_state(fluid_name)
            self.minimum_temperature_k = float(self._state.Tmin())
            self.maximum_temperature_k = float(self._state.Tmax())
        except Exception as exc:
            # Keep the former high-level path as a compatibility fallback for
            # incompressible identifiers that a particular CoolProp release
            # accepts through PropsSI but not through AbstractState.
            abstract_state_error = exc
            self._state = None
            try:
                self.minimum_temperature_k = float(
                    CP.PropsSI("Tmin", "T", 0.0, "P", 0.0, fluid_name)
                )
                self.maximum_temperature_k = float(
                    CP.PropsSI("Tmax", "T", 0.0, "P", 0.0, fluid_name)
                )
            except Exception as fallback_exc:
                raise PropertyError(
                    f"cannot initialize coolant {fluid_name!r}: {fallback_exc}; "
                    f"AbstractState also failed: {abstract_state_error}"
                ) from fallback_exc
        self._state_tp_cached = lru_cache(maxsize=512)(self._state_tp_uncached)

    @staticmethod
    def _build_abstract_state(fluid_name: str) -> AbstractState:
        prefix = "INCOMP::"
        if not fluid_name.startswith(prefix):
            raise ValueError(
                f"coolant {fluid_name!r} is not an INCOMP fluid identifier"
            )
        specification = fluid_name[len(prefix) :]
        concentration: float | None = None
        base_name = specification
        if "[" in specification and specification.endswith("]"):
            base_name, raw_concentration = specification[:-1].split("[", maxsplit=1)
            concentration = float(raw_concentration)
            if not 0.0 <= concentration <= 1.0:
                raise ValueError("incompressible mass fraction must lie in [0, 1]")
        state = AbstractState("INCOMP", base_name)
        if concentration is not None:
            state.set_mass_fractions([concentration])
        return state

    def state_tp(self, temperature_k: float, pressure_pa: float) -> CoolantState:
        if not self.minimum_temperature_k <= temperature_k <= self.maximum_temperature_k:
            raise PropertyRangeError(
                f"{self.fluid_name} temperature {temperature_k:.3f} K is outside "
                f"[{self.minimum_temperature_k:.3f}, {self.maximum_temperature_k:.3f}] K"
            )
        return self._state_tp_cached(temperature_k, pressure_pa)

    def _state_tp_uncached(self, temperature_k: float, pressure_pa: float) -> CoolantState:
        try:
            if self._state is not None:
                self._state.update(CP.PT_INPUTS, pressure_pa, temperature_k)
                return CoolantState(
                    temperature_k=temperature_k,
                    pressure_pa=pressure_pa,
                    density_kg_m3=float(self._state.rhomass()),
                    cp_j_kg_k=float(self._state.cpmass()),
                    viscosity_pa_s=float(self._state.viscosity()),
                    conductivity_w_m_k=float(self._state.conductivity()),
                    enthalpy_j_kg=float(self._state.hmass()),
                )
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
