"""Regression checks for compressor-off refrigerant-side causality."""

from dataclasses import replace
import unittest

import liquid_cooling_sim.engine as engine_module
from liquid_cooling_sim.components import CompressorModel, PumpModel, ValveModel
from liquid_cooling_sim.config import ScenarioId
from liquid_cooling_sim.engine import ScenarioSpec, SimulationEngine
from liquid_cooling_sim.moving_boundary import MovingBoundaryModel
from liquid_cooling_sim.presets import PresetId, load_preset
from liquid_cooling_sim.properties import CoolantPropertyBackend, CoolPropRefrigerantBackend


class OffCyclePhysicsTests(unittest.TestCase):
    def test_stopped_condenser_heat_does_not_depend_on_low_side_superheat(self) -> None:
        config = load_preset(PresetId.R410A_MEG40_SYNTHETIC_V1)
        engine = SimulationEngine()
        refrigerant = CoolPropRefrigerantBackend(config.refrigerant.name)
        coolant = CoolantPropertyBackend(config.coolant.name)
        moving = MovingBoundaryModel(config, refrigerant)
        pump = PumpModel(config.pump)
        compressor = CompressorModel(config.compressor)
        eev = ValveModel(
            config.valves.eev_flow_coefficient,
            config.valves.leakage_fraction,
        )
        hot_gas = ValveModel(config.valves.hot_gas_flow_coefficient, 0.0)
        state = engine._initial_state(
            config,
            moving,
            running=False,
            coolant=coolant,
        )
        coolant_mass_kg = (
            coolant.state_tp(
                state.tank_temperature_k,
                config.coolant.reference_pressure_pa,
            ).density_kg_m3
            * config.tank.volume_m3
        )
        command = engine_module._RuntimeCommand(
            actuators=engine_module.ActuatorTargets(
                eev_target=state.eev_opening,
                hot_gas_target=0.0,
                heater_target_w=0.0,
                compressor_request=False,
                compressor_speed_target=0.0,
            ),
            compressor_running=False,
            pid_output=0.0,
            alarms=(),
        )
        scenario = ScenarioSpec(
            id=ScenarioId.STARTUP_COOLDOWN,
            duration_s=1.0,
        )

        def stopped_physics(superheat_k: float):
            candidate = replace(state, evaporator_superheat_k=superheat_k)
            return engine._physics(
                0.0,
                candidate.as_array(),
                command,
                config,
                scenario,
                1.0,
                moving,
                coolant,
                refrigerant,
                pump,
                compressor,
                eev,
                hot_gas,
                coolant_mass_kg,
            )

        low_superheat = stopped_physics(0.1)
        high_superheat = stopped_physics(50.0)

        self.assertEqual(low_superheat.compressor_refrigerant_mass_flow_kg_s, 0.0)
        self.assertEqual(high_superheat.compressor_refrigerant_mass_flow_kg_s, 0.0)
        self.assertAlmostEqual(
            low_superheat.compressor_discharge_state.temperature_k,
            high_superheat.compressor_discharge_state.temperature_k,
            places=12,
        )
        self.assertAlmostEqual(
            low_superheat.condenser_refrigerant_heat_w,
            high_superheat.condenser_refrigerant_heat_w,
            places=9,
        )


if __name__ == "__main__":
    unittest.main()
