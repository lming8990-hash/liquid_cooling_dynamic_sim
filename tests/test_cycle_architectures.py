from __future__ import annotations

from io import BytesIO
import json
from math import sqrt
from zipfile import ZipFile

import pandas as pd
import pytest
from pydantic import ValidationError

from liquid_cooling_sim.charts import (
    cycle_point_detail_figure,
    two_stage_compression_figure,
)
from liquid_cooling_sim.components import TwoStageCompressorModel
from liquid_cooling_sim.config import (
    RefrigerationCycleMode,
    ScenarioId,
    SimulationConfig,
    default_config,
)
from liquid_cooling_sim.dashboard_charts import (
    refrigerant_loop_snapshot_figure,
    system_architecture_figure,
)
from liquid_cooling_sim.engine import ScenarioSpec, SimulationEngine, SimulationResult
from liquid_cooling_sim.export import build_result_archive
from liquid_cooling_sim.properties import CoolPropRefrigerantBackend
from liquid_cooling_sim.refrigerant_catalog import (
    CASCADE_PAIR_TEMPLATES,
    RefrigerantRole,
    refrigerant_candidates,
)
from liquid_cooling_sim.reporting import (
    assess_cycle_physical_plausibility,
    assess_result,
    build_technical_report,
)
from liquid_cooling_sim.scenarios import ScenarioBatchResult


@pytest.fixture(scope="module")
def two_stage_run():
    config = default_config()
    config.cycle.mode = RefrigerationCycleMode.TWO_STAGE_COMPRESSION
    config.solver.output_period_s = 0.05
    config.solver.max_step_s = 0.05
    config.protection.enabled = False
    scenario = ScenarioSpec(
        id=ScenarioId.STARTUP_COOLDOWN,
        # The two independent speed states need a finite ramp interval before
        # both compressor paths carry flow; 0.05 s only captures the high-stage
        # lead-in from the pressure-coordination controller.
        duration_s=0.5,
        label="双级短时验证",
    )

    result = SimulationEngine().run(config, scenario)

    assert result.diagnostics.success, result.diagnostics.message
    assert not result.time_series.empty
    return config, scenario, result


def test_cycle_config_defaults_to_backward_compatible_single_stage() -> None:
    config = default_config()

    assert config.cycle.mode == RefrigerationCycleMode.SINGLE_STAGE
    assert config.cycle.transient_support_level == "full"
    assert config.cycle.two_stage.intermediate_pressure_ratio == pytest.approx(1.0)
    assert config.cycle.cascade.high_stage_refrigerant_name == "R134a"
    assert config.cycle.cascade.low_stage_refrigerant_name == "R23"
    assert config.cycle.auto_cascade.mixture.components == ("R134a", "R23")
    assert config.cycle.can_run_transient is True


def test_schema_v1_json_without_cycle_block_loads_with_safe_defaults() -> None:
    legacy_payload = default_config().model_dump(mode="json")
    legacy_payload.pop("cycle")

    parsed = SimulationConfig.model_validate_json(
        json.dumps(legacy_payload, ensure_ascii=False)
    )

    assert parsed.schema_version == 1
    assert parsed.cycle.mode == RefrigerationCycleMode.SINGLE_STAGE
    assert parsed.cycle.transient_support_level == "full"
    assert parsed.model_dump(mode="json")["cycle"]["mode"] == "single_stage"


@pytest.mark.parametrize(
    ("cycle_payload", "message"),
    (
        (
            {"two_stage": {"intermediate_pressure_ratio": 0.59}},
            "intermediate_pressure_ratio",
        ),
        (
            {"two_stage": {"intercooler_effectiveness": 1.01}},
            "intercooler_effectiveness",
        ),
        (
            {"cascade": {"high_stage_refrigerant_name": "   "}},
            "high-stage refrigerant name must not be blank",
        ),
    ),
)
def test_cycle_specific_parameters_are_strictly_validated(
    cycle_payload: dict[str, object],
    message: str,
) -> None:
    payload = default_config().model_dump(mode="json")
    for section, values in cycle_payload.items():
        payload["cycle"][section].update(values)

    with pytest.raises(ValidationError, match=message):
        SimulationConfig.model_validate(payload)


@pytest.mark.parametrize(
    "mode",
    (
        RefrigerationCycleMode.PARALLEL_DUAL_CIRCUIT,
        RefrigerationCycleMode.ECONOMIZED_VAPOR_INJECTION,
        RefrigerationCycleMode.CASCADE,
        RefrigerationCycleMode.AUTO_CASCADE,
        RefrigerationCycleMode.TRANSCRITICAL_CO2,
    ),
)
def test_advanced_cycle_modes_are_system_equivalent_runnable(mode) -> None:
    config = default_config()
    config.cycle.mode = mode
    assert config.cycle.transient_support_level == "system_equivalent"
    assert config.cycle.can_run_transient is True


def test_parallel_dual_circuit_rejects_legacy_three_or_four_circuit_json() -> None:
    payload = default_config().model_dump(mode="json")
    payload["cycle"]["parallel_dual_circuit"]["circuit_count"] = 3

    with pytest.raises(
        ValidationError,
        match=r"two-circuit architecture.*circuit_count=2.*Legacy JSON",
    ):
        SimulationConfig.model_validate(payload)


def test_auto_cascade_fixed_composition_reference_is_optional_and_normalized() -> None:
    payload = default_config().model_dump(mode="json")
    payload["cycle"]["auto_cascade"][
        "fixed_composition_reference_name"
    ] = " r445a "

    parsed = SimulationConfig.model_validate(payload)

    assert parsed.cycle.auto_cascade.fixed_composition_reference_name == "R445A"


def test_auto_cascade_comparison_candidate_does_not_replace_runtime_fluid() -> None:
    config = default_config()
    config.cycle.mode = RefrigerationCycleMode.AUTO_CASCADE
    config.refrigerant.name = "R134a"
    config.cycle.auto_cascade.fixed_composition_reference_name = "R441A"
    config.protection.enabled = False
    config.solver.output_period_s = 0.05
    config.solver.max_step_s = 0.05

    result = SimulationEngine().run(
        config,
        ScenarioSpec(id=ScenarioId.STARTUP_COOLDOWN, duration_s=0.05),
    )

    assert result.diagnostics.success, result.diagnostics.message
    assert result.diagnostics.property_fluid == "R134a"
    assert set(result.time_series["property_fluid"].astype(str)) == {"R134a"}
    assert "comparison metadata only" in result.summary["assumptions"]


@pytest.mark.parametrize(
    "mixture_patch",
    (
        {"components": ["R134a"], "overall_mass_fractions": [1.0]},
        {
            "components": ["R134a", "R134a"],
            "overall_mass_fractions": [0.5, 0.5],
        },
        {
            "components": ["R134a", "R23"],
            "overall_mass_fractions": [0.6, 0.5],
        },
    ),
)
def test_auto_cascade_composition_is_strictly_validated(mixture_patch) -> None:
    payload = default_config().model_dump(mode="json")
    payload["cycle"]["auto_cascade"]["mixture"].update(mixture_patch)
    with pytest.raises(ValidationError, match="self-cascade"):
        SimulationConfig.model_validate(payload)


def test_two_stage_compressor_resolves_work_intercooling_and_pressure_order() -> None:
    config = default_config()
    backend = CoolPropRefrigerantBackend("R134a")
    model = TwoStageCompressorModel(config.compressor, config.cycle.two_stage)

    result = model.evaluate(
        suction_pressure_pa=300_000.0,
        discharge_pressure_pa=1_200_000.0,
        superheat_k=8.0,
        speed_fraction=0.8,
        properties=backend,
    )

    assert result.intermediate_pressure_pa == pytest.approx(
        sqrt(300_000.0 * 1_200_000.0)
    )
    assert 300_000.0 < result.intermediate_pressure_pa < 1_200_000.0
    assert result.low_stage_discharge is not None
    assert result.intercooler_outlet is not None
    assert result.mass_flow_kg_s > 0.0
    assert result.low_stage_power_w > 0.0
    assert result.high_stage_power_w > 0.0
    assert result.intercooler_heat_w >= 0.0
    assert result.power_w == pytest.approx(
        result.low_stage_power_w + result.high_stage_power_w
    )
    assert (
        result.low_stage_discharge.enthalpy_j_kg
        > result.intercooler_outlet.enthalpy_j_kg
    )
    assert (
        result.discharge.enthalpy_j_kg
        > result.intercooler_outlet.enthalpy_j_kg
    )

    refrigerant_enthalpy_rise_w = result.mass_flow_kg_s * (
        result.discharge.enthalpy_j_kg - result.suction.enthalpy_j_kg
    )
    shaft_to_refrigerant_work_w = (
        result.power_w * config.compressor.mechanical_efficiency
    )
    assert refrigerant_enthalpy_rise_w == pytest.approx(
        shaft_to_refrigerant_work_w - result.intercooler_heat_w,
        rel=1.0e-9,
        abs=1.0e-6,
    )


def test_two_stage_short_engine_run_records_stage_evidence_and_ordering(
    two_stage_run,
) -> None:
    _, _, result = two_stage_run
    frame = result.time_series
    expected_columns = {
        "cycle_mode",
        "cycle_transient_support_level",
        "intermediate_pressure_pa",
        "low_stage_compressor_power_w",
        "high_stage_compressor_power_w",
        "intercooler_heat_rejection_w",
        "low_stage_refrigerant_mass_flow_kg_s",
        "high_stage_refrigerant_mass_flow_kg_s",
        "intermediate_refrigerant_mass_kg",
        "intermediate_refrigerant_energy_j",
        "low_stage_compressor_speed_fraction",
        "high_stage_compressor_speed_fraction",
        "low_stage_discharge_temperature_k",
        "intercooler_outlet_temperature_k",
        "high_stage_discharge_temperature_k",
    }
    assert expected_columns.issubset(frame.columns)
    assert set(frame["cycle_mode"].astype(str)) == {"two_stage_compression"}
    assert set(frame["cycle_transient_support_level"].astype(str)) == {
        "equivalent"
    }

    active = frame.loc[
        frame["compressor_path_active"].astype(bool)
        & frame["intermediate_pressure_pa"].notna()
    ]
    assert not active.empty
    assert (active["low_pressure_pa"] < active["intermediate_pressure_pa"]).all()
    assert (active["intermediate_pressure_pa"] < active["high_pressure_pa"]).all()
    # The finite intermediate inventory deliberately decouples the two stage
    # flows during transients; their difference is the inventory mass rate.
    assert active["intermediate_refrigerant_mass_kg"].gt(0.0).all()
    assert active["intermediate_refrigerant_energy_j"].gt(0.0).all()
    assert (
        active["low_stage_refrigerant_mass_flow_kg_s"]
        - active["high_stage_refrigerant_mass_flow_kg_s"]
    ).abs().gt(1.0e-10).any()
    assert active["low_stage_compressor_power_w"].gt(0.0).all()
    assert active["high_stage_compressor_power_w"].gt(0.0).all()
    assert active["intercooler_heat_rejection_w"].ge(0.0).all()
    assert active["compressor_power_w"].to_numpy() == pytest.approx(
        (
            active["low_stage_compressor_power_w"]
            + active["high_stage_compressor_power_w"]
        ).to_numpy()
    )


@pytest.mark.parametrize(
    "mode",
    (
        RefrigerationCycleMode.PARALLEL_DUAL_CIRCUIT,
        RefrigerationCycleMode.ECONOMIZED_VAPOR_INJECTION,
        RefrigerationCycleMode.CASCADE,
        RefrigerationCycleMode.AUTO_CASCADE,
        RefrigerationCycleMode.TRANSCRITICAL_CO2,
    ),
)
def test_advanced_cycle_modes_run_with_explicit_reference_boundary(mode) -> None:
    config = default_config()
    config.cycle.mode = mode
    config.protection.enabled = False
    config.solver.output_period_s = 0.05
    config.solver.max_step_s = 0.05
    scenario = ScenarioSpec(id=ScenarioId.STARTUP_COOLDOWN, duration_s=0.05)

    result = SimulationEngine().run(config, scenario)

    assert result.diagnostics.success, result.diagnostics.message
    assert not result.time_series.empty
    assert result.summary["cycle_mode"] == mode.value
    assert result.summary["support_level"] == "system_equivalent"
    assert result.diagnostics.cycle_mode == mode.value
    assert result.diagnostics.support_level == "system_equivalent"
    assert result.diagnostics.reference_solver_mode in {
        "single_stage",
        "two_stage_compression",
    }
    assert result.diagnostics.property_fluid
    assert result.diagnostics.assumptions
    assert any(
        event.code == "equivalent_model_boundary" for event in result.events
    )
    frame = result.time_series
    assert set(frame["cycle_mode"].astype(str)) == {mode.value}
    assert set(frame["support_level"].astype(str)) == {"system_equivalent"}
    assert frame["high_pressure_pa"].isna().all()
    assert frame["superheat_k"].isna().all()
    assert frame["compressor_discharge_temperature_k"].isna().all()
    assert frame["reference_high_pressure_pa"].notna().all()
    assert frame["reference_superheat_k"].notna().all()
    assert frame["reference_compressor_discharge_temperature_k"].notna().all()
    assert frame["tank_temperature_k"].notna().all()
    assert frame["flow_m3_s"].notna().all()
    assert frame["evaporator_heat_w"].notna().all()
    if mode == RefrigerationCycleMode.PARALLEL_DUAL_CIRCUIT:
        assert frame["parallel_charge_closure_kg"].eq(0.0).all()
        assert frame["parallel_total_charge_kg"].eq(
            2.0 * config.cycle.parallel_dual_circuit.per_circuit_charge_kg
        ).all()
    elif mode == RefrigerationCycleMode.ECONOMIZED_VAPOR_INJECTION:
        assert frame["evi_mass_flow_closure_kg_s"].abs().max() < 1.0e-12
        assert (
            frame["evi_high_stage_mass_flow_kg_s"]
            == frame["evi_evaporator_mass_flow_kg_s"]
            + frame["evi_injection_mass_flow_kg_s"]
        ).all()
    elif mode == RefrigerationCycleMode.CASCADE:
        assert frame["cascade_charge_closure_kg"].eq(0.0).all()
        assert frame["cascade_total_charge_kg"].eq(
            config.cycle.cascade.low_stage_charge_kg
            + config.cycle.cascade.high_stage_charge_kg
        ).all()
    elif mode == RefrigerationCycleMode.AUTO_CASCADE:
        assert frame["auto_cascade_total_mass_closure_kg"].abs().max() < 1.0e-12
        assert frame["auto_cascade_component_mass_drift_fraction"].eq(0.0).all()
    elif mode == RefrigerationCycleMode.TRANSCRITICAL_CO2:
        assert set(frame["property_fluid"].astype(str)) == {"R744"}
        assert frame["r744_reference_subcritical"].all()
        assert not frame["r744_transcritical_pressure_solved"].any()


def test_r744_ejector_remains_explicitly_refused() -> None:
    config = default_config()
    config.cycle.mode = RefrigerationCycleMode.TRANSCRITICAL_CO2
    config.cycle.transcritical_co2.ejector_enabled = True

    result = SimulationEngine().run(
        config,
        ScenarioSpec(id=ScenarioId.STARTUP_COOLDOWN, duration_s=0.05),
    )

    assert config.cycle.can_run_transient is False
    assert config.cycle.transient_support_level == "architecture_only"
    assert result.diagnostics.success is False
    assert result.time_series.empty
    assert "R744 ejector operation is not runnable" in result.diagnostics.message


def test_architecture_diagrams_disclose_two_stage_and_cascade_boundaries() -> None:
    two_stage_config = default_config()
    two_stage_config.cycle.mode = RefrigerationCycleMode.TWO_STAGE_COMPRESSION
    two_stage_figure = system_architecture_figure(two_stage_config)
    two_stage_text = " ".join(
        str(annotation.text) for annotation in two_stage_figure.layout.annotations
    )

    assert "双级压缩 · 单一冷媒闭环" in two_stage_text
    assert "一级压缩" in two_stage_text
    assert "中间库存<br>+ 中冷" in two_stage_text
    assert "二级压缩" in two_stage_text
    assert "有限中间控制体守恒 M_i/U_i" in two_stage_text
    assert "动态积分 p_i/h_i" in two_stage_text
    assert "两级质量流与转速惯性分别计算" in two_stage_text
    assert "停机按高→中→低均压" in two_stage_text
    assert "不代表真实容器几何" in two_stage_text
    assert "级间管压降" in two_stage_text
    assert "零容积代数代理" not in two_stage_text

    cascade_config = default_config()
    cascade_config.cycle.mode = RefrigerationCycleMode.CASCADE
    cascade_config.cycle.cascade.high_stage_refrigerant_name = "R410A"
    cascade_figure = system_architecture_figure(cascade_config)
    cascade_text = " ".join(
        str(annotation.text) for annotation in cascade_figure.layout.annotations
    )

    assert "复叠冷凝侧" in cascade_text
    assert "复叠蒸发侧" in cascade_text
    assert "HT 高温级闭环 · R410A · 独立充注" in cascade_text
    assert "Q_cascade" in cascade_text
    assert "仅换热" in cascade_text
    assert "系统级等效可运行" in cascade_text
    assert "LT/HT 双库存、压力与点位未独立求解" in cascade_text


@pytest.mark.parametrize(
    ("mode", "required_text"),
    (
        (RefrigerationCycleMode.AUTO_CASCADE, "高压相分离器"),
        (RefrigerationCycleMode.AUTO_CASCADE, "局部 x/y 组成"),
        (RefrigerationCycleMode.ECONOMIZED_VAPOR_INJECTION, "喷气支路"),
        (RefrigerationCycleMode.PARALLEL_DUAL_CIRCUIT, "独立压力"),
        (RefrigerationCycleMode.TRANSCRITICAL_CO2, "气体冷却器"),
    ),
)
def test_additional_architecture_diagrams_disclose_required_physics(
    mode,
    required_text,
) -> None:
    config = default_config()
    config.cycle.mode = mode
    figure = system_architecture_figure(config)
    text = " ".join(str(item.text) for item in figure.layout.annotations)
    assert required_text in text
    assert "系统级等效可运行" in text
    assert (
        "不是真实" in text
        or "未求解" in text
        or "不是跨临界真实解" in text
    )


@pytest.mark.parametrize(
    "mode",
    (
        RefrigerationCycleMode.AUTO_CASCADE,
        RefrigerationCycleMode.ECONOMIZED_VAPOR_INJECTION,
        RefrigerationCycleMode.PARALLEL_DUAL_CIRCUIT,
        RefrigerationCycleMode.TRANSCRITICAL_CO2,
    ),
)
def test_preview_architectures_show_liquid_loop_and_finite_evaporator_wall(
    mode,
) -> None:
    config = default_config()
    config.cycle.mode = mode

    figure = system_architecture_figure(config)
    text = " ".join(str(item.text) for item in figure.layout.annotations)

    assert "混合水箱" in text
    assert "循环泵<br>H-Q · 惯性" in text
    assert "热负载" in text
    assert "主蒸发器<br>液侧" in text
    assert "蒸发器壁面<br>C_wall" in text
    assert "Q_lw" in text
    assert "Q_wr" in text
    assert "仅经蒸发器壁面与冷媒换热" in text
    boundary_notes = [
        str(item.text)
        for item in figure.layout.annotations
        if "系统级等效可运行" in str(item.text)
    ]
    assert len(boundary_notes) == 1
    assert "<br>" in boundary_notes[0]
    purple_heat_arrows = [
        item
        for item in figure.layout.annotations
        if item.showarrow and item.arrowcolor == "#7C3AED"
    ]
    assert len(purple_heat_arrows) >= 2


def test_evi_diagram_maps_flash_tank_and_economizer_inputs_to_substructures() -> None:
    config = default_config()
    config.cycle.mode = RefrigerationCycleMode.ECONOMIZED_VAPOR_INJECTION
    config.cycle.economized_vapor_injection.flash_tank_volume_m3 = 0.0023
    config.cycle.economized_vapor_injection.economizer_ua_w_k = 777.0

    figure = system_architecture_figure(config)
    text = " ".join(str(item.text) for item in figure.layout.annotations)

    assert "方案 A · 闪蒸罐" in text
    assert "2.3 L" in text
    assert "方案 B · 经济器板换子结构" in text
    assert "UA 777 W/K" in text
    assert "不是两个部件同时串联" in text
    assert "第二阀、喷气混合焓与支路库存未求解" in text


def test_r744_diagram_switches_between_high_pressure_valve_and_ejector() -> None:
    config = default_config()
    config.cycle.mode = RefrigerationCycleMode.TRANSCRITICAL_CO2

    valve_figure = system_architecture_figure(config)
    valve_text = " ".join(
        str(item.text) for item in valve_figure.layout.annotations
    )
    assert "高压调节阀<br>等焓节流" in valve_text
    assert "高压阀拓扑" in valve_text
    assert "两相喷射器" not in valve_text
    assert "系统级等效可运行" in valve_text
    assert "不是跨临界真实解" in valve_text

    config.cycle.transcritical_co2.ejector_enabled = True
    ejector_figure = system_architecture_figure(config)
    ejector_text = " ".join(
        str(item.text) for item in ejector_figure.layout.annotations
    )
    assert "两相喷射器<br>高压动力喷嘴" in ejector_text
    assert "喷射器拓扑" in ejector_text
    assert "蒸发器回气 · 喷射器二次流" in ejector_text
    assert "分离器气相 → 压缩机吸气" in ejector_text
    assert "高压调节阀" not in ejector_text
    assert "条件不支持：喷射器已开启" in ejector_text
    assert "关闭喷射器后方可运行" in ejector_text


def test_custom_refrigerant_names_are_clipped_and_html_escaped_in_diagrams() -> None:
    config = default_config()
    config.cycle.mode = RefrigerationCycleMode.AUTO_CASCADE
    config.cycle.auto_cascade.mixture.components = (
        "<b>R12345678901234567890",
        "R23&unsafe",
    )

    figure = system_architecture_figure(config)
    text = " ".join(str(item.text) for item in figure.layout.annotations)

    assert "<b>R12345678901234567890" not in text
    assert "&lt;b&gt;R123" in text
    assert "R23&amp;unsafe" in text
    assert "…" in text


@pytest.mark.parametrize(
    "name",
    ("R404A", "R407C", "R448A", "R449A", "R507A", "R508B", "R513A"),
)
def test_predefined_blend_aliases_initialize_with_stable_critical_point(name) -> None:
    backend = CoolPropRefrigerantBackend(name)
    assert backend.backend_fluid_name.lower().endswith(".mix")
    assert backend.critical_pressure_pa > 0.0
    assert backend.critical_temperature_k is not None
    assert backend.maximum_saturation_pressure_pa < backend.critical_pressure_pa
    bubble_k = backend.saturation_temperature(1_000_000.0, quality=0.0)
    dew_k = backend.saturation_temperature(1_000_000.0, quality=1.0)
    assert bubble_k > backend.minimum_temperature_k
    assert dew_k > backend.minimum_temperature_k


def test_refrigerant_catalog_separates_cascade_roles_and_self_cascade_studies() -> None:
    high_stage = {
        item.designation
        for item in refrigerant_candidates(RefrigerantRole.CASCADE_HIGH_STAGE)
    }
    low_stage = {
        item.designation
        for item in refrigerant_candidates(RefrigerantRole.CASCADE_LOW_STAGE)
    }
    auto_study = {
        item.designation
        for item in refrigerant_candidates(
            RefrigerantRole.AUTO_CASCADE_PROPERTY_STUDY
        )
    }
    assert {"R513A", "R407C", "R448A", "R449A"} <= high_stage
    assert {"R23", "R508B", "R744", "R170"} <= low_stage
    assert auto_study == {"R441A", "R445A"}
    assert any(
        template.high_stage_refrigerant == "R448A"
        and template.low_stage_refrigerant == "R508B"
        for template in CASCADE_PAIR_TEMPLATES
    )


def test_two_stage_chart_builders_use_six_points_and_stage_specific_traces(
    two_stage_run,
) -> None:
    _, _, result = two_stage_run
    frame = result.time_series

    stage_figure = two_stage_compression_figure(frame)
    stage_trace_names = {
        str(trace.name)
        for trace in stage_figure.data
        if trace.showlegend is not False
    }
    assert {
        "一级压缩功",
        "二级压缩功",
        "中冷器排热",
        "低压",
        "中间压力（动态）",
        "高压",
        "一级排气",
        "二级排气",
        "一级质量流",
        "二级质量流",
    } == stage_trace_names
    assert "有限中间库存" in str(stage_figure.layout.title.text)
    assert "零容积代数代理" not in str(stage_figure.layout.title.text)

    hover_groups: dict[str, list] = {}
    for trace in stage_figure.data:
        meta = trace.meta if isinstance(trace.meta, dict) else {}
        if meta.get("role") == "value_sorted_hover":
            hover_groups.setdefault(str(meta["group"]), []).append(trace)

    assert {key: len(value) for key, value in hover_groups.items()} == {
        "power": 3,
        "pressure": 3,
        "temperature": 2,
        "mass_flow": 2,
    }
    for traces in hover_groups.values():
        traces.sort(key=lambda trace: int(trace.meta["rank"]))
        for sample_index in range(len(traces[0].y)):
            finite_values = [
                float(trace.y[sample_index])
                for trace in traces
                if pd.notna(trace.y[sample_index])
            ]
            assert finite_values == sorted(finite_values, reverse=True)
        assert all(trace.showlegend is False for trace in traces)

    # The visible line and legend order remains independent of the dynamic
    # hover rank, while non-finite points sort to the omitted final rank.
    visible_temperature = [
        trace
        for trace in stage_figure.data
        if str(trace.name) in {"一级排气", "二级排气"}
        and trace.showlegend is not False
    ]
    assert [str(trace.name) for trace in visible_temperature] == [
        "一级排气",
        "二级排气",
    ]

    nan_frame = frame.copy()
    nan_frame.loc[nan_frame.index[0], "low_stage_discharge_temperature_k"] = float(
        "nan"
    )
    nan_figure = two_stage_compression_figure(nan_frame)
    temperature_hover = [
        trace
        for trace in nan_figure.data
        if isinstance(trace.meta, dict)
        and trace.meta.get("role") == "value_sorted_hover"
        and trace.meta.get("group") == "temperature"
    ]
    temperature_hover.sort(key=lambda trace: int(trace.meta["rank"]))
    assert pd.notna(temperature_hover[0].y[0])
    assert temperature_hover[0].customdata[0][0] == "二级排气"
    assert pd.isna(temperature_hover[-1].y[0])

    whole_system = cycle_point_detail_figure(
        frame,
        view="whole_system",
        parameter="pressure",
    )
    whole_system_names = {str(trace.name) for trace in whole_system.data}
    assert len(whole_system_names) == 6
    assert "P2 一级排气" in whole_system_names
    assert "P3 中间库存出口 / 二级吸气" in whole_system_names
    assert "P4 二级排气" in whole_system_names

    low_stage = cycle_point_detail_figure(
        frame,
        view="component",
        component="low_stage_compressor",
        parameter="enthalpy",
    )
    assert {str(trace.name) for trace in low_stage.data} == {
        "一级压缩机吸气",
        "一级压缩机排气",
    }

    snapshot = refrigerant_loop_snapshot_figure(frame, variable="pressure")
    assert "双级集总动态" in str(snapshot.layout.title.text)
    marker_trace = snapshot.data[-1]
    terminal_labels = [str(item[0]) for item in marker_trace.customdata]
    assert len(terminal_labels) == 6
    assert terminal_labels[0].startswith("P1")
    assert terminal_labels[-1].startswith("P6")


def test_export_manifest_records_cycle_architecture_and_support_level(
    two_stage_run,
) -> None:
    config, scenario, result = two_stage_run
    label = scenario.label
    batch = ScenarioBatchResult(
        scenario_id=scenario.id,
        runs={label: result},
        comparison=pd.DataFrame({"case": [label], "success": [True]}),
        specs={label: scenario},
    )

    archive_bytes = build_result_archive(config, batch)

    with ZipFile(BytesIO(archive_bytes)) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        archived_config = json.loads(archive.read("config.json"))

    assert manifest["cycle_architecture"] == "two_stage_compression"
    assert manifest["cycle_transient_support_level"] == "equivalent"
    assert manifest["effective_cycle_architectures"] == {
        label: "two_stage_compression"
    }
    assert archived_config["cycle"]["mode"] == "two_stage_compression"
    assert archived_config["cycle"]["two_stage"][
        "intermediate_pressure_ratio"
    ] == pytest.approx(1.0)


def test_two_stage_reporting_preserves_external_cycle_physics_failure(
    two_stage_run,
) -> None:
    config, scenario, source_result = two_stage_run
    active = source_result.time_series.loc[
        source_result.time_series["compressor_path_active"].astype(bool)
    ]
    assert not active.empty

    frame = pd.DataFrame([active.iloc[-1].to_dict()] * 7)
    frame["time_s"] = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    frame["compressor_path_active"] = True
    frame["condenser_outlet_temperature_k"] = (
        config.ambient_temperature_k
        + config.refrigerant.minimum_condenser_outlet_approach_k
        + 5.0
    )
    frame["superheat_k"] = (
        config.controller.eev_superheat.low_superheat_close_k + 5.0
    )
    frame["subcool_k"] = 5.0
    frame["eev_outlet_vapor_quality"] = 0.25
    frame["eev_refrigerant_mass_flow_kg_s"] = 0.01
    frame["condenser_air_heat_w"] = -100.0

    summary = dict(source_result.summary)
    summary["completed"] = True
    for key in tuple(summary):
        if key.startswith("control_event_condenser_approach"):
            summary.pop(key)
    result = SimulationResult(
        time_series=frame,
        summary=summary,
        events=[],
        diagnostics=source_result.diagnostics,
    )
    report_scenario = scenario.model_copy(update={"duration_s": 60.0})

    physical = assess_cycle_physical_plausibility(
        frame,
        config,
        events=result.events,
        summary=result.summary,
    )
    assert physical.level == "risk"
    assert physical.passed is False
    assert "冷凝器对外排热方向" in physical.status

    assessment = assess_result(result, config, scenario.id)
    assert assessment.physical_plausibility_level == "risk"
    assert assessment.physical_plausibility_passed is False

    batch = ScenarioBatchResult(
        scenario_id=report_scenario.id,
        runs={report_scenario.label: result},
        comparison=pd.DataFrame(
            {"case": [report_scenario.label], "success": [True]}
        ),
        specs={report_scenario.label: report_scenario},
    )
    report = build_technical_report(
        batch,
        config,
        report_scenario.label,
    )
    assert report.assessment.physical_plausibility_level == "risk"
    assert report.assessment.physical_plausibility_passed is False
