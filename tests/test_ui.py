import unittest

from liquid_cooling_sim.config import ScenarioId, default_config
from liquid_cooling_sim.ui import (
    apply_engineering_inputs,
    engineering_config_change_rows,
    scenario_display_name,
)


class UiTests(unittest.TestCase):
    def test_engineering_inputs_are_converted_to_si_without_mutating_source(self) -> None:
        source = default_config()

        updated = apply_engineering_inputs(
            source,
            {
                "load_kw": 5.5,
                "tank_l": 30.0,
                "flow_l_min": 12.0,
                "setpoint_c": 18.0,
                "initial_c": 29.0,
                "ambient_c": 31.0,
                "duration_s": 900.0,
            },
        )

        self.assertEqual(source.load.rated_power_w, 4000.0)
        self.assertAlmostEqual(updated.load.rated_power_w, 5500.0)
        self.assertAlmostEqual(updated.tank.volume_m3, 0.030)
        self.assertAlmostEqual(updated.pump.nominal_flow_m3_s, 12.0 / 60_000.0)
        self.assertAlmostEqual(updated.tank.setpoint_k, 291.15)
        self.assertAlmostEqual(updated.tank.initial_temperature_k, 302.15)
        self.assertAlmostEqual(updated.ambient_temperature_k, 304.15)
        self.assertEqual(updated.solver.duration_s, 900.0)

    def test_liquid_topology_inputs_are_applied_atomically(self) -> None:
        source = default_config()

        updated = apply_engineering_inputs(
            source,
            {
                "tank_in_loop": False,
                "tank_l": 25.0,
                "direct_loop_volume_l": 3.5,
            },
        )

        self.assertTrue(source.tank.in_loop)
        self.assertFalse(updated.tank.in_loop)
        self.assertAlmostEqual(updated.tank.volume_m3, 0.025)
        self.assertAlmostEqual(updated.tank.direct_loop_volume_m3, 0.0035)
        rows = {
            row["参数"]: row
            for row in engineering_config_change_rows(source, updated)
        }
        self.assertEqual(rows["液体回路拓扑"]["应用后"], "水箱旁通直通循环")
        self.assertEqual(rows["直通回路等效液体容积"]["应用后"], "3.5")

    def test_refrigeration_component_engineering_inputs_are_converted_to_si(self) -> None:
        source = default_config()
        source_snapshot = source.model_dump(mode="python")

        updated = apply_engineering_inputs(
            source,
            {
                "refrigerant_charge_kg": 1.8,
                "low_line_volume_l": 1.5,
                "high_line_volume_l": 0.75,
                "low_pressure_trip_bar": 3.0,
                "high_pressure_trip_bar": 40.0,
                "running_low_pressure_bar": 8.0,
                "running_high_pressure_bar": 25.0,
                "maximum_condenser_subcool_k": 18.0,
                "minimum_condenser_outlet_approach_k": 0.7,
                "eev_flow_coefficient_micro_m2": 1.25,
                "eev_leakage_percent": 1.5,
                "valve_time_constant_s": 6.0,
                "valve_max_rate_percent_s": 15.0,
                "eev_superheat_enabled": True,
                "eev_superheat_setpoint_k": 6.0,
                "eev_superheat_kp": 0.08,
                "eev_superheat_ki": 0.003,
                "eev_low_superheat_close_k": 2.5,
                "eev_low_superheat_reopen_k": 4.5,
                "eev_minimum_opening_percent": 3.0,
                "eev_maximum_opening_percent": 90.0,
                "eev_startup_opening_percent": 25.0,
                "eev_startup_hold_s": 8.0,
                "compressor_displacement_cm3_rev": 22.0,
                "compressor_speed_rpm": 3600.0,
                "compressor_volumetric_efficiency_percent": 82.0,
                "compressor_isentropic_efficiency_percent": 73.0,
                "compressor_mechanical_efficiency_percent": 95.0,
                "compressor_speed_ramp_s": 12.0,
                "compressor_minimum_speed_percent": 25.0,
                "compressor_capacity_multiplier": 2.2,
                "evaporator_refrigerant_volume_l": 7.5,
                "evaporator_wall_capacity_kj_k": 20.0,
                "evaporator_ua_single_phase_w_k": 480.0,
                "evaporator_ua_two_phase_w_k": 1200.0,
                "evaporator_flow_exponent": 0.7,
                "condenser_refrigerant_volume_l": 2.4,
                "condenser_wall_capacity_kj_k": 28.0,
                "condenser_ua_single_phase_w_k": 720.0,
                "condenser_ua_two_phase_w_k": 1500.0,
                "condenser_flow_exponent": 0.9,
                "condenser_external_flow_ratio": 1.25,
            },
        )

        self.assertEqual(source.model_dump(mode="python"), source_snapshot)
        self.assertAlmostEqual(updated.refrigerant.charge_kg, 1.8)
        self.assertAlmostEqual(updated.refrigerant.low_line_volume_m3, 1.5e-3)
        self.assertAlmostEqual(updated.refrigerant.high_line_volume_m3, 0.75e-3)
        self.assertAlmostEqual(updated.refrigerant.low_pressure_trip_pa, 300_000.0)
        self.assertAlmostEqual(updated.refrigerant.high_pressure_trip_pa, 4_000_000.0)
        self.assertAlmostEqual(
            updated.refrigerant.running_initial_low_pressure_pa,
            800_000.0,
        )
        self.assertAlmostEqual(
            updated.refrigerant.running_initial_high_pressure_pa,
            2_500_000.0,
        )
        self.assertAlmostEqual(updated.refrigerant.maximum_condenser_subcool_k, 18.0)
        self.assertAlmostEqual(
            updated.refrigerant.minimum_condenser_outlet_approach_k,
            0.7,
        )
        self.assertAlmostEqual(updated.valves.eev_flow_coefficient, 1.25e-6)
        self.assertAlmostEqual(updated.valves.leakage_fraction, 0.015)
        self.assertAlmostEqual(updated.valves.actuator_time_constant_s, 6.0)
        self.assertAlmostEqual(updated.valves.maximum_rate_per_s, 0.15)
        self.assertTrue(updated.controller.eev_superheat.enabled)
        self.assertAlmostEqual(updated.controller.eev_superheat.setpoint_k, 6.0)
        self.assertAlmostEqual(updated.controller.eev_superheat.kp_per_k, 0.08)
        self.assertAlmostEqual(updated.controller.eev_superheat.ki_per_k_s, 0.003)
        self.assertAlmostEqual(
            updated.controller.eev_superheat.low_superheat_close_k,
            2.5,
        )
        self.assertAlmostEqual(
            updated.controller.eev_superheat.low_superheat_reopen_k,
            4.5,
        )
        self.assertAlmostEqual(updated.controller.eev_superheat.minimum_opening, 0.03)
        self.assertAlmostEqual(updated.controller.eev_superheat.maximum_opening, 0.90)
        self.assertAlmostEqual(updated.controller.eev_superheat.startup_opening, 0.25)
        self.assertAlmostEqual(updated.controller.eev_superheat.startup_hold_s, 8.0)
        self.assertAlmostEqual(updated.compressor.displacement_m3_rev, 22.0e-6)
        self.assertAlmostEqual(updated.compressor.speed_rev_s, 60.0)
        self.assertAlmostEqual(updated.compressor.volumetric_efficiency, 0.82)
        self.assertAlmostEqual(updated.compressor.isentropic_efficiency, 0.73)
        self.assertAlmostEqual(updated.compressor.mechanical_efficiency, 0.95)
        self.assertAlmostEqual(updated.compressor.speed_ramp_s, 12.0)
        self.assertAlmostEqual(updated.compressor.minimum_speed_fraction, 0.25)
        self.assertAlmostEqual(
            updated.compressor.maximum_evaporator_capacity_multiplier,
            2.2,
        )
        self.assertAlmostEqual(updated.evaporator.refrigerant_volume_m3, 7.5e-3)
        self.assertAlmostEqual(updated.evaporator.wall_capacity_j_k, 20_000.0)
        self.assertAlmostEqual(updated.evaporator.ua_single_phase_w_k, 480.0)
        self.assertAlmostEqual(updated.evaporator.ua_two_phase_w_k, 1200.0)
        self.assertAlmostEqual(updated.evaporator.flow_exponent, 0.7)
        self.assertAlmostEqual(updated.condenser.refrigerant_volume_m3, 2.4e-3)
        self.assertAlmostEqual(updated.condenser.wall_capacity_j_k, 28_000.0)
        self.assertAlmostEqual(updated.condenser.ua_single_phase_w_k, 720.0)
        self.assertAlmostEqual(updated.condenser.ua_two_phase_w_k, 1500.0)
        self.assertAlmostEqual(updated.condenser.flow_exponent, 0.9)
        self.assertAlmostEqual(updated.condenser.external_flow_ratio, 1.25)

    def test_pressure_envelope_updates_are_validated_atomically(self) -> None:
        source = default_config()
        source_snapshot = source.model_dump(mode="python")

        # 5 bar would be outside the source config's 2.6 bar running-low anchor.
        # Applying the complete envelope as one payload must nevertheless succeed.
        updated = apply_engineering_inputs(
            source,
            {
                "low_pressure_trip_bar": 5.0,
                "running_low_pressure_bar": 6.0,
                "running_high_pressure_bar": 18.0,
                "high_pressure_trip_bar": 30.0,
            },
        )

        self.assertEqual(source.model_dump(mode="python"), source_snapshot)
        self.assertEqual(updated.refrigerant.low_pressure_trip_pa, 500_000.0)
        self.assertEqual(
            updated.refrigerant.running_initial_low_pressure_pa,
            600_000.0,
        )
        self.assertEqual(
            updated.refrigerant.running_initial_high_pressure_pa,
            1_800_000.0,
        )
        self.assertEqual(updated.refrigerant.high_pressure_trip_pa, 3_000_000.0)

    def test_invalid_pressure_envelope_rejects_all_changes_without_mutating_source(self) -> None:
        source = default_config()
        source_snapshot = source.model_dump(mode="python")

        with self.assertRaises(ValueError):
            apply_engineering_inputs(
                source,
                {
                    "refrigerant_charge_kg": 2.5,
                    "low_pressure_trip_bar": 7.0,
                    "running_low_pressure_bar": 6.0,
                    "running_high_pressure_bar": 18.0,
                    "high_pressure_trip_bar": 30.0,
                },
            )

        self.assertEqual(source.model_dump(mode="python"), source_snapshot)

    def test_r77_is_rejected_atomically_and_points_to_r744(self) -> None:
        source = default_config()
        source_snapshot = source.model_dump(mode="python")

        with self.assertRaisesRegex(ValueError, "R77.*R744"):
            apply_engineering_inputs(
                source,
                {"refrigerant": "R77", "refrigerant_charge_kg": 0.4},
            )

        self.assertEqual(source.model_dump(mode="python"), source_snapshot)

    def test_invalid_eev_hysteresis_rejects_all_changes_atomically(self) -> None:
        source = default_config()
        source_snapshot = source.model_dump(mode="python")

        with self.assertRaises(ValueError):
            apply_engineering_inputs(
                source,
                {
                    "load_kw": 5.0,
                    "eev_superheat_enabled": True,
                    "eev_superheat_setpoint_k": 6.0,
                    "eev_low_superheat_close_k": 5.0,
                    "eev_low_superheat_reopen_k": 4.0,
                },
            )

        self.assertEqual(source.model_dump(mode="python"), source_snapshot)

    def test_all_scenarios_have_chinese_display_names(self) -> None:
        labels = [scenario_display_name(item) for item in ScenarioId]

        self.assertEqual(len(labels), 6)
        self.assertEqual(len(set(labels)), 6)
        self.assertIn("启动降温", labels)
        self.assertIn("低流量冻结", labels)

    def test_engineering_change_rows_show_before_after_and_derived_pump_change(self) -> None:
        before = default_config()
        after = apply_engineering_inputs(
            before,
            {"load_kw": 5.0, "setpoint_c": 18.0, "flow_l_min": 12.0},
        )

        rows = engineering_config_change_rows(before, after)
        by_name = {row["参数"]: row for row in rows}

        self.assertEqual(by_name["名义热负载输入"]["应用前"], "4")
        self.assertEqual(by_name["名义热负载输入"]["应用后"], "5")
        self.assertEqual(by_name["名义热负载输入"]["单位"], "kW")
        self.assertEqual(by_name["温度设定值"]["应用后"], "18")
        self.assertIn("泵系统阻力系数（自动重算）", by_name)
        self.assertEqual(before.load.rated_power_w, 4000.0)

    def test_engineering_change_rows_are_empty_for_identical_config(self) -> None:
        config = default_config()

        self.assertEqual(
            engineering_config_change_rows(config, config.model_copy(deep=True)),
            [],
        )

    def test_component_change_rows_use_the_same_engineering_units_as_the_form(self) -> None:
        before = default_config()
        after = apply_engineering_inputs(
            before,
            {
                "refrigerant_charge_kg": 1.8,
                "low_pressure_trip_bar": 1.0,
                "minimum_condenser_outlet_approach_k": 0.7,
                "eev_flow_coefficient_micro_m2": 1.25,
                "eev_superheat_enabled": False,
                "eev_superheat_setpoint_k": 6.0,
                "compressor_displacement_cm3_rev": 22.0,
                "compressor_speed_rpm": 3600.0,
                "evaporator_refrigerant_volume_l": 7.5,
                "evaporator_wall_capacity_kj_k": 20.0,
                "evaporator_ua_two_phase_w_k": 1200.0,
                "condenser_refrigerant_volume_l": 2.4,
                "condenser_wall_capacity_kj_k": 28.0,
                "condenser_ua_single_phase_w_k": 720.0,
            },
        )

        by_name = {
            row["参数"]: row for row in engineering_config_change_rows(before, after)
        }
        expected = {
            "冷媒充注量": ("1.8", "kg"),
            "低压保护阈值": ("1", "bar(a)"),
            "冷凝器出口最低环境温差": ("0.7", "℃"),
            "EEV 等效流量系数": ("1.25", "10⁻⁶ m²"),
            "独立 EEV 过热度控制": ("禁用", "—"),
            "EEV 过热度设定": ("6", "℃"),
            "压缩机排量": ("22", "cm³/rev"),
            "压缩机额定转速": ("3600", "r/min"),
            "蒸发器冷媒容积": ("7.5", "L"),
            "蒸发器壁热容": ("20", "kJ/K"),
            "蒸发器两相区 UA": ("1200", "W/K"),
            "冷凝器冷媒容积": ("2.4", "L"),
            "冷凝器壁热容": ("28", "kJ/K"),
            "冷凝器单相区 UA": ("720", "W/K"),
        }
        for name, (after_value, unit) in expected.items():
            with self.subTest(name=name):
                self.assertEqual(by_name[name]["应用后"], after_value)
                self.assertEqual(by_name[name]["单位"], unit)


if __name__ == "__main__":
    unittest.main()
