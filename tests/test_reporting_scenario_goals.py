from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from liquid_cooling_sim.config import ScenarioId, default_config
from liquid_cooling_sim.engine import EventRecord, SimulationResult, SolverDiagnostics
from liquid_cooling_sim.reporting import CyclePhysicalAssessment, assess_result


def _diagnostics() -> SolverDiagnostics:
    return SolverDiagnostics(
        success=True,
        message="completed",
        method="BDF",
        fallback_used=False,
        function_evaluations=10,
        runtime_s=0.1,
        mass_drift_fraction=0.0,
        energy_residual_fraction=0.0,
        configured_charge_error_fraction=0.0,
    )


def _base_frame(times: list[float], flow_ratios: list[float], margins: list[float]):
    config = default_config()
    count = len(times)
    return pd.DataFrame(
        {
            "time_s": times,
            "tank_temperature_k": [config.tank.setpoint_k] * count,
            "freeze_margin_k": margins,
            "low_pressure_pa": [400_000.0] * count,
            "high_pressure_pa": [1_100_000.0] * count,
            "flow_m3_s": [
                config.pump.nominal_flow_m3_s * ratio for ratio in flow_ratios
            ],
            "eev_opening": [0.4] * count,
            "hot_gas_opening": [0.0] * count,
        }
    )


def _lockout_result(
    *,
    blocked: bool = True,
    include_lockout_field: bool = True,
    stop_time_s: float = 8.0,
    extra_events: list[EventRecord] | None = None,
) -> tuple[SimulationResult, object]:
    config = default_config()
    config.controller.min_on_s = 8.0
    config.controller.min_off_s = 3.0
    times = [float(value) for value in range(13)]
    frame = _base_frame(times, [1.0] * len(times), [20.0] * len(times))
    request = [time < 4.0 or time >= 9.0 for time in times]
    running = [time < 8.0 or time >= 11.0 for time in times]
    blocked_trace = [
        blocked and ((4.0 <= time < 8.0) or (9.0 <= time < 11.0))
        for time in times
    ]
    frame["compressor_request"] = request
    frame["compressor_running"] = running
    frame["compressor_request_blocked"] = blocked_trace
    if include_lockout_field:
        frame["compressor_lockout_remaining_s"] = [
            {4.0: 4.0, 5.0: 3.0, 6.0: 2.0, 7.0: 1.0, 9.0: 2.0, 10.0: 1.0}.get(
                time, 0.0
            )
            if blocked
            else 0.0
            for time in times
        ]
    events = [
        EventRecord(0.0, "compressor_lockout_request_schedule", "info", "schedule"),
        EventRecord(0.0, "normal_start", "info", "start"),
        EventRecord(stop_time_s, "normal_stop", "info", "stop"),
        EventRecord(stop_time_s + 3.0, "normal_start", "info", "restart"),
    ]
    events.extend(extra_events or [])
    return (
        SimulationResult(
            frame,
            {
                "completed": True,
                "initialization_steady": True,
                "compressor_lockout_request_injected": True,
            },
            events,
            _diagnostics(),
        ),
        config,
    )


def test_load_step_goal_cannot_override_failed_cycle_physics(monkeypatch) -> None:
    config = default_config()
    frame = _base_frame([0.0, 10.0, 20.0], [1.0] * 3, [20.0] * 3)
    result = SimulationResult(
        frame,
        {"completed": True, "initialization_steady": True},
        [],
        _diagnostics(),
    )
    fake_trial = SimpleNamespace(
        trial_valid=True,
        invalid_reasons=(),
        response_passed=True,
        new_steady_state_passed=True,
        new_steady_state_status="new_steady_state_reached",
    )
    failed_cycle = CyclePhysicalAssessment(
        status="持续窗口排热方向不成立",
        level="risk",
        passed=False,
        window_start_s=0.0,
        window_end_s=20.0,
        window_duration_s=20.0,
        transient_minimum_condenser_approach_k=5.0,
        sustained_minimum_condenser_approach_k=5.0,
        transient_minimum_superheat_k=5.0,
        sustained_minimum_superheat_k=5.0,
        sustained_two_phase_quality_fraction=1.0,
        sustained_condenser_rejection_w=-100.0,
        transient_excursion_recovered=False,
    )
    monkeypatch.setattr(
        "liquid_cooling_sim.reporting.assess_load_step_trial",
        lambda *args, **kwargs: fake_trial,
    )
    monkeypatch.setattr(
        "liquid_cooling_sim.reporting.assess_cycle_physical_plausibility",
        lambda *args, **kwargs: failed_cycle,
    )

    assessment = assess_result(result, config, ScenarioId.LOAD_STEP)

    assert assessment.goal_level == "attention"
    assert "不能宣称负载后达到新稳态" in assessment.goal_status
    assert "目标达成" not in assessment.goal_status


def test_lockout_goal_requires_real_blocking_and_verifies_both_minimum_times() -> None:
    result, config = _lockout_result()

    assessment = assess_result(result, config, ScenarioId.COMPRESSOR_LOCKOUT)

    assert assessment.goal_level == "within"
    assert "目标达成" in assessment.goal_status
    assert "最小运行 8.000 s" in assessment.goal_status
    assert "最小停机 3.000 s" in assessment.goal_status


def test_lockout_goal_calls_an_unblocked_trace_unexcited() -> None:
    result, config = _lockout_result(blocked=False)

    assessment = assess_result(result, config, ScenarioId.COMPRESSOR_LOCKOUT)

    assert assessment.goal_level == "attention"
    assert "试验未被有效激励" in assessment.goal_status


def test_lockout_goal_rejects_missing_evidence_and_minimum_time_violation() -> None:
    missing, config = _lockout_result(include_lockout_field=False)
    violation, _ = _lockout_result(stop_time_s=7.0)

    missing_assessment = assess_result(
        missing, config, ScenarioId.COMPRESSOR_LOCKOUT
    )
    violation_assessment = assess_result(
        violation, config, ScenarioId.COMPRESSOR_LOCKOUT
    )

    assert missing_assessment.goal_level == "incomplete"
    assert "compressor_lockout_remaining_s" in missing_assessment.goal_status
    assert violation_assessment.goal_level == "attention"
    assert "实测 7.000 s < 配置 8.000 s" in violation_assessment.goal_status


def test_lockout_goal_is_unassessable_when_safety_intervenes() -> None:
    result, config = _lockout_result(
        extra_events=[EventRecord(6.0, "safety_trip", "trip", "safety")]
    )

    assessment = assess_result(result, config, ScenarioId.COMPRESSOR_LOCKOUT)

    assert assessment.goal_level == "incomplete"
    assert "安全保护介入" in assessment.goal_status


def test_lockout_goal_reports_partial_evidence_when_window_ends_before_both_releases() -> None:
    result, config = _lockout_result()
    result.events[:] = [
        event
        for event in result.events
        if event.code == "compressor_lockout_request_schedule"
        or (event.code == "normal_start" and event.time_s == 0.0)
        or event.code == "normal_stop"
    ]

    assessment = assess_result(result, config, ScenarioId.COMPRESSOR_LOCKOUT)

    assert assessment.goal_level == "attention"
    assert "部分验证" in assessment.goal_status
    assert "不能宣称两类锁定都已完整验收" in assessment.goal_status


def _low_flow_result(
    *,
    protection_enabled: bool,
    margins: list[float],
    protected_events: bool = False,
) -> tuple[SimulationResult, object]:
    config = default_config()
    config.protection.enabled = protection_enabled
    times = [0.0, 5.0, 10.0, 15.0]
    frame = _base_frame(times, [1.0, 1.0, 0.50, 0.40], margins)
    events = [EventRecord(5.0, "flow_resistance_step", "info", "step")]
    if protected_events:
        events.extend(
            [
                EventRecord(10.0, "low_flow_trip", "warning", "low flow"),
                EventRecord(10.0, "safety_trip", "trip", "stop"),
            ]
        )
    elif not protection_enabled:
        # A disabled final veto still reports threshold alarms.  Without a
        # safety_trip, this is analysis evidence rather than an executed stop.
        events.append(EventRecord(10.0, "low_flow_trip", "warning", "threshold"))
    return (
        SimulationResult(
            frame,
            {"completed": True, "initialization_steady": True},
            events,
            _diagnostics(),
        ),
        config,
    )


def test_protected_low_flow_goal_requires_trip_before_zero_freeze_margin() -> None:
    result, config = _low_flow_result(
        protection_enabled=True,
        margins=[5.0, 5.0, 4.0, 3.0],
        protected_events=True,
    )

    assessment = assess_result(result, config, ScenarioId.LOW_FLOW_FREEZE)

    assert assessment.goal_level == "within"
    assert "低流量保护已触发安全停机" in assessment.goal_status
    assert "冻结裕量始终为正" in assessment.goal_status


@pytest.mark.parametrize(
    ("margins", "expected_text", "forbidden_text"),
    [
        ([5.0, 5.0, 4.7, 4.6], "仍为正值 4.600 K", "已越过零裕量"),
        ([5.0, 5.0, 1.0, -0.2], "已越过零裕量冻结边界", "仍为正值"),
    ],
)
def test_unprotected_low_flow_wording_distinguishes_risk_from_actual_crossing(
    margins: list[float],
    expected_text: str,
    forbidden_text: str,
) -> None:
    result, config = _low_flow_result(
        protection_enabled=False,
        margins=margins,
    )

    assessment = assess_result(result, config, ScenarioId.LOW_FLOW_FREEZE)

    assert assessment.goal_level == "within"
    assert "仅仿真分析" in assessment.goal_status
    assert expected_text in assessment.goal_status
    assert forbidden_text not in assessment.goal_status


def test_unprotected_low_flow_does_not_invent_freeze_risk_without_margin_erosion() -> None:
    result, config = _low_flow_result(
        protection_enabled=False,
        margins=[5.0, 5.0, 4.95, 4.9],
    )

    assessment = assess_result(result, config, ScenarioId.LOW_FLOW_FREEZE)

    assert assessment.goal_level == "attention"
    assert "未形成显著冻结风险证据" in assessment.goal_status
