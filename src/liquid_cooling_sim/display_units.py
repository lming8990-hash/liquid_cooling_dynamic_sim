"""Result-display unit conversions while keeping the simulation in SI units."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


TEMPERATURE_UNIT_OPTIONS = ("°C", "K", "°F")
PRESSURE_UNIT_OPTIONS = ("bar(a)", "MPa(a)", "kPa(a)", "psi(a)")
FLOW_UNIT_OPTIONS = ("L/min", "m³/h")
TIME_UNIT_OPTIONS = ("s", "min")
ENTHALPY_UNIT_OPTIONS = ("kJ/kg", "J/kg", "Btu/lb")
DENSITY_UNIT_OPTIONS = ("kg/m³", "lb/ft³")
MASS_FLOW_UNIT_OPTIONS = ("kg/s", "kg/h", "lb/h")


def _as_numeric(value: Any) -> tuple[np.ndarray, bool]:
    return np.asarray(value, dtype=float), bool(np.isscalar(value))


def _restore(value: np.ndarray, scalar: bool) -> np.ndarray | float:
    return float(value) if scalar else value


@dataclass(frozen=True, slots=True)
class DisplayUnits:
    """Engineering units used only for presentation and report rendering."""

    temperature: str = "°C"
    pressure: str = "bar(a)"
    flow: str = "L/min"
    time: str = "s"
    enthalpy: str = "kJ/kg"
    density: str = "kg/m³"
    mass_flow: str = "kg/s"

    def __post_init__(self) -> None:
        choices = (
            ("temperature", self.temperature, TEMPERATURE_UNIT_OPTIONS),
            ("pressure", self.pressure, PRESSURE_UNIT_OPTIONS),
            ("flow", self.flow, FLOW_UNIT_OPTIONS),
            ("time", self.time, TIME_UNIT_OPTIONS),
            ("enthalpy", self.enthalpy, ENTHALPY_UNIT_OPTIONS),
            ("density", self.density, DENSITY_UNIT_OPTIONS),
            ("mass_flow", self.mass_flow, MASS_FLOW_UNIT_OPTIONS),
        )
        for name, value, options in choices:
            if value not in options:
                raise ValueError(f"unsupported display {name} unit: {value}")

    @property
    def temperature_delta_label(self) -> str:
        return "Δ°F" if self.temperature == "°F" else "K"

    @property
    def iae_label(self) -> str:
        return f"{self.temperature_delta_label}·{self.time}"

    @property
    def flow_axis_label(self) -> str:
        return "L·min⁻¹" if self.flow == "L/min" else "m³·h⁻¹"

    @property
    def enthalpy_axis_label(self) -> str:
        return {
            "kJ/kg": "kJ·kg⁻¹",
            "J/kg": "J·kg⁻¹",
            "Btu/lb": "Btu·lb⁻¹",
        }[self.enthalpy]

    @property
    def density_axis_label(self) -> str:
        return "kg·m⁻³" if self.density == "kg/m³" else "lb·ft⁻³"

    @property
    def mass_flow_axis_label(self) -> str:
        return {
            "kg/s": "kg·s⁻¹",
            "kg/h": "kg·h⁻¹",
            "lb/h": "lb·h⁻¹",
        }[self.mass_flow]

    def temperature_from_k(self, value: Any) -> np.ndarray | float:
        array, scalar = _as_numeric(value)
        if self.temperature == "°C":
            converted = array - 273.15
        elif self.temperature == "°F":
            converted = (array - 273.15) * 9.0 / 5.0 + 32.0
        else:
            converted = array
        return _restore(converted, scalar)

    def temperature_delta_from_k(self, value: Any) -> np.ndarray | float:
        array, scalar = _as_numeric(value)
        converted = array * (9.0 / 5.0 if self.temperature == "°F" else 1.0)
        return _restore(converted, scalar)

    def pressure_from_pa(self, value: Any) -> np.ndarray | float:
        array, scalar = _as_numeric(value)
        factors = {
            "bar(a)": 1.0 / 100_000.0,
            "MPa(a)": 1.0 / 1_000_000.0,
            "kPa(a)": 1.0 / 1_000.0,
            "psi(a)": 1.0 / 6_894.757293168,
        }
        return _restore(array * factors[self.pressure], scalar)

    def flow_from_l_min(self, value: Any) -> np.ndarray | float:
        array, scalar = _as_numeric(value)
        converted = array if self.flow == "L/min" else array * 0.06
        return _restore(converted, scalar)

    def flow_from_m3_s(self, value: Any) -> np.ndarray | float:
        array, scalar = _as_numeric(value)
        converted = array * (60_000.0 if self.flow == "L/min" else 3_600.0)
        return _restore(converted, scalar)

    def time_from_s(self, value: Any) -> np.ndarray | float:
        array, scalar = _as_numeric(value)
        converted = array if self.time == "s" else array / 60.0
        return _restore(converted, scalar)

    def enthalpy_from_j_kg(self, value: Any) -> np.ndarray | float:
        array, scalar = _as_numeric(value)
        factors = {
            "kJ/kg": 1.0e-3,
            "J/kg": 1.0,
            "Btu/lb": 0.000429922614,
        }
        return _restore(array * factors[self.enthalpy], scalar)

    def density_from_kg_m3(self, value: Any) -> np.ndarray | float:
        array, scalar = _as_numeric(value)
        factor = 1.0 if self.density == "kg/m³" else 0.0624279606
        return _restore(array * factor, scalar)

    def mass_flow_from_kg_s(self, value: Any) -> np.ndarray | float:
        array, scalar = _as_numeric(value)
        factors = {
            "kg/s": 1.0,
            "kg/h": 3600.0,
            "lb/h": 7936.64144,
        }
        return _restore(array * factors[self.mass_flow], scalar)

    def iae_from_k_s(self, value: Any) -> np.ndarray | float:
        array, scalar = _as_numeric(value)
        factor = 9.0 / 5.0 if self.temperature == "°F" else 1.0
        if self.time == "min":
            factor /= 60.0
        return _restore(array * factor, scalar)


def display_comparison_table(
    comparison: pd.DataFrame,
    units: DisplayUnits,
) -> pd.DataFrame:
    """Convert the fixed-SI-derived comparison table for on-screen display only."""

    displayed = comparison.copy()
    rename_map: dict[str, str] = {}
    time_columns = (
        "末次记录/s",
        "请求时长/s",
        "事件时间/s",
        "首次进带/s",
        "稳定时间/s",
        "恢复时间/s",
        "计算时间/s",
    )
    for source in time_columns:
        if source not in displayed:
            continue
        target = f"{source.removesuffix('/s')}/{units.time}"
        displayed[source] = units.time_from_s(displayed[source])
        rename_map[source] = target

    for source, stem in (
        ("峰值温差/K", "峰值温差"),
        ("最小冻结裕量/K", "最小冻结裕量"),
    ):
        if source in displayed:
            displayed[source] = units.temperature_delta_from_k(displayed[source])
            rename_map[source] = f"{stem}/{units.temperature_delta_label}"

    if "IAE/(K·s)" in displayed:
        displayed["IAE/(K·s)"] = units.iae_from_k_s(displayed["IAE/(K·s)"])
        rename_map["IAE/(K·s)"] = f"IAE/({units.iae_label})"
    if "最高高压/bar" in displayed:
        displayed["最高高压/bar"] = units.pressure_from_pa(
            displayed["最高高压/bar"] * 100_000.0
        )
        rename_map["最高高压/bar"] = f"最高高压/{units.pressure}"
    if "压缩机冷媒流量增量/(kg/s)" in displayed:
        displayed["压缩机冷媒流量增量/(kg/s)"] = units.mass_flow_from_kg_s(
            displayed["压缩机冷媒流量增量/(kg/s)"]
        )
        rename_map["压缩机冷媒流量增量/(kg/s)"] = (
            f"压缩机冷媒流量增量/({units.mass_flow_axis_label})"
        )
    return displayed.rename(columns=rename_map)
