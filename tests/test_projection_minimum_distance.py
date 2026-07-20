from __future__ import annotations

from dataclasses import replace
from unittest.mock import patch

import numpy as np

from liquid_cooling_sim.engine import (
    SimulationEngine,
    _runtime_high_pressure_ceiling_pa,
)
from liquid_cooling_sim.moving_boundary import MovingBoundaryModel
from liquid_cooling_sim.presets import load_preset
from liquid_cooling_sim.properties import CoolPropRefrigerantBackend


_PROJECTION_SCALE = np.asarray(
    [1.0e6, 1.0e6, 1.0, 10.0, 1.0, 1.0, 10.0],
    dtype=float,
)


def _adversarial_projection_case():
    config = load_preset("r410a_meg40_synthetic_v1")
    properties = CoolPropRefrigerantBackend(config.refrigerant.name)
    moving = MovingBoundaryModel(config, properties)
    reference = SimulationEngine._initial_state(config, moving, running=True)
    inventory = moving.inventory(reference.moving_boundary())
    target_mass_kg = inventory.low_mass_kg + inventory.high_mass_kg
    target_energy_j = inventory.low_energy_j + inventory.high_energy_j

    # This valid pre-projection state is deliberately chosen from a region in
    # which residual-only least_squares converges to a remote conservation
    # branch.  The reference state is itself a known feasible upper bound on
    # the distance of a true nearest-point projection.
    pre_scaled = np.asarray(
        [
            1.20622,
            3.27718,
            0.77938,
            0.84848,
            0.32005,
            0.39039,
            0.75265,
        ],
        dtype=float,
    )
    pre_projection = replace(
        reference,
        low_pressure_pa=pre_scaled[0] * 1.0e6,
        high_pressure_pa=pre_scaled[1] * 1.0e6,
        evaporator_two_phase_fraction=pre_scaled[2],
        evaporator_superheat_k=pre_scaled[3] * 10.0,
        condenser_superheat_fraction=pre_scaled[4],
        condenser_two_phase_fraction=pre_scaled[5],
        condenser_subcool_k=pre_scaled[6] * 10.0,
    )
    high_pressure_ceiling_pa = _runtime_high_pressure_ceiling_pa(
        config,
        properties.maximum_saturation_pressure_pa,
    )
    return (
        config,
        moving,
        reference,
        pre_projection,
        target_mass_kg,
        target_energy_j,
        high_pressure_ceiling_pa,
    )


def _inventory_residuals(moving, state, target_mass_kg, target_energy_j):
    inventory = moving.inventory(state.moving_boundary())
    return np.asarray(
        [
            (
                inventory.low_mass_kg
                + inventory.high_mass_kg
                - target_mass_kg
            )
            / target_mass_kg,
            (
                inventory.low_energy_j
                + inventory.high_energy_j
                - target_energy_j
            )
            / max(abs(target_energy_j), 1.0e6),
        ],
        dtype=float,
    )


def test_projection_selects_a_non_worse_nearest_conservative_branch() -> None:
    (
        config,
        moving,
        reference,
        pre_projection,
        target_mass_kg,
        target_energy_j,
        high_pressure_ceiling_pa,
    ) = _adversarial_projection_case()

    projected = SimulationEngine._project_charge(
        pre_projection,
        moving,
        target_mass_kg,
        config,
        target_energy_j=target_energy_j,
        reference_state=reference,
        high_pressure_ceiling_pa=high_pressure_ceiling_pa,
    )

    pre_scaled = pre_projection.moving_boundary().as_array() / _PROJECTION_SCALE
    projected_scaled = projected.moving_boundary().as_array() / _PROJECTION_SCALE
    known_feasible_scaled = reference.moving_boundary().as_array() / _PROJECTION_SCALE
    correction = float(np.linalg.norm(projected_scaled - pre_scaled))
    known_feasible_distance = float(
        np.linalg.norm(known_feasible_scaled - pre_scaled)
    )
    residuals = _inventory_residuals(
        moving,
        projected,
        target_mass_kg,
        target_energy_j,
    )

    assert correction <= known_feasible_distance + 1.0e-9
    assert float(np.max(np.abs(residuals))) < 1.0e-8
    assert projected.high_pressure_pa >= 1.001 * projected.low_pressure_pa - 1.0e-4
    assert (
        projected.condenser_superheat_fraction
        + projected.condenser_two_phase_fraction
        <= 0.9998 + 1.0e-10
    )


def test_projection_optimizer_failure_safely_retains_old_feasible_branch() -> None:
    (
        config,
        moving,
        reference,
        pre_projection,
        target_mass_kg,
        target_energy_j,
        high_pressure_ceiling_pa,
    ) = _adversarial_projection_case()

    with patch("liquid_cooling_sim.engine.minimize", None):
        established = SimulationEngine._project_charge(
            pre_projection,
            moving,
            target_mass_kg,
            config,
            target_energy_j=target_energy_j,
            reference_state=reference,
            high_pressure_ceiling_pa=high_pressure_ceiling_pa,
        )
    with patch(
        "liquid_cooling_sim.engine.minimize",
        side_effect=ValueError("synthetic constrained optimizer failure"),
    ):
        fallback = SimulationEngine._project_charge(
            pre_projection,
            moving,
            target_mass_kg,
            config,
            target_energy_j=target_energy_j,
            reference_state=reference,
            high_pressure_ceiling_pa=high_pressure_ceiling_pa,
        )

    np.testing.assert_allclose(
        fallback.moving_boundary().as_array(),
        established.moving_boundary().as_array(),
        rtol=0.0,
        atol=1.0e-9,
    )
    residuals = _inventory_residuals(
        moving,
        fallback,
        target_mass_kg,
        target_energy_j,
    )
    assert float(np.max(np.abs(residuals))) < 1.0e-8
