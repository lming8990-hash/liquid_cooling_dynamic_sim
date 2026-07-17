"""Render traceable PNG evidence cards from the adversarial pytest JUnit file."""

from __future__ import annotations

import json
from pathlib import Path
import xml.etree.ElementTree as ET

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts" / "adversarial_review"
JUNIT = OUTPUT / "junit.xml"
FONT_PATH = Path(r"C:\Windows\Fonts\msyh.ttc")


REVIEWS = [
    (1, "PID微分方向", "控制", "升温1 K时D=-0.999，反而卸载制冷", "D>0，EEV增开且HGBP保持关闭", "test_rising_temperature_derivative_increases_cooling_demand"),
    (2, "非有限控制输入", "控制/安全", "NaN比较为假，存在保护旁路", "控制入口fail-fast；传感器故障立即跳机", "test_nonfinite_inputs_fail_fast_across_control_entry_points"),
    (3, "保护延时抖动", "控制/安全", "预警带轻微抖动会把累计清零", "预警带保持累计，真正恢复才清零", "test_low_flow_timer_survives_warning_band_jitter"),
    (4, "PID抗饱和", "控制", "普通一阶跟随也被冻结积分", "仅硬限幅、真实速率限幅或锁定冻结", "test_normal_first_order_following_does_not_freeze_integral"),
    (5, "保护锁存可观测", "控制/安全", "原始报警消失后锁存阶段无状态标识", "全清除延时持续输出protection_latched", "test_latched_alarm_remains_visible_after_raw_alarm_clears"),
    (6, "阀泄漏开度", "部件", "满开有效面积=1+leak，超过Cv", "leak+(1-leak)×opening，满开恰为Cv", "test_valve_leakage_interpolates_to_but_never_above_full_cv"),
    (7, "压缩机输入域", "部件", "超额转速可产生>100%排量；反压比未拒绝", "转速夹[0,1]且反压比/非有限输入拒绝", "test_compressor_clamps_speed_fraction_to_closed_unit_interval"),
    (8, "泵输入域", "部件", "负阻力/负密度被静默钳制", "非物理输入结构化失败，零转速严格零流量", "test_pump_rejects_invalid_density_resistance_and_speed"),
    (9, "区段比例有限性", "移动边界", "NaN区段可穿过归一化", "所有区段与最小比例先做finite门禁", "test_zone_normalization_rejects_non_finite_values_and_minimum"),
    (10, "质量矩阵病态", "移动边界", "奇异矩阵退化lstsq并可能产生巨大导数", "无量纲缩放+rank/condition/residual硬门禁", "test_rank_deficient_mass_matrix_fails_structurally"),
    (11, "运行压力锚点", "配置", "初态可落在高低压保护包络之外", "运行高低压锚点必须严格位于跳机阈值内", "test_round_11_running_pressure_anchors_must_be_inside_trip_envelope"),
    (12, "启停迟滞与死区", "配置/控制", "启停阈值可落入死区，造成逻辑歧义", "启停阈值必须严格位于死区两侧", "test_round_12_compressor_hysteresis_must_be_outside_deadband"),
    (13, "默认运行时长", "交付性能", "默认3600 s进入已知长阻塞路径", "默认改为已验证180 s演示档", "test_round_13_default_duration_is_the_verified_180_second_demo"),
    (14, "求解器假成功", "数值", "success=True但未到终点也被接纳", "终点未到自动转Radau", "test_round_14_success_without_reaching_endpoint_retries_radau"),
    (15, "非有限终态", "数值", "success=True+NaN终态绕过重试", "终态finite与形状门禁，失败双求解器", "test_round_15_nonfinite_solver_state_is_not_accepted_as_success"),
    (16, "失败时刻", "数值/诊断", "RHS在0.6 s失败却报告段起点0 s", "记录最后RHS评估时刻0.6 s", "test_round_16_rhs_failure_reports_last_evaluated_time"),
    (17, "输出采样网格", "数值/KPI", "控制周期5 s时1 s输出请求仅存0/5/10", "t_eval生成精确请求网格", "test_round_17_output_period_creates_the_requested_grid"),
    (18, "冷却液物性一致性", "液路/能量", "CoolProp成功仍用fallback密度/比热改变轨迹", "固定实际初始液体质量并使用真实h/cp", "test_round_18_successful_coolprop_path_does_not_use_fallback_rho_or_cp"),
    (19, "蒸发器第二定律", "热力学", "循环焓差覆盖UA热流，可能逆温差吸热", "保留UA方向并同时受循环与配置容量约束", "test_round_19_evaporator_heat_respects_direction_and_capacity"),
    (20, "冷凝流量指数", "换热", "公开flow_exponent对冷凝结果完全无影响", "外部流量比按指数缩放散热UA", "test_round_20_condenser_external_flow_parameter_changes_rejection"),
    (21, "投影与初态透明度", "守恒/初始化", "投影后漂亮残差掩盖投影前误差和初态松弛", "独立输出投影前M/U误差、修正范数和初态导数", "test_round_21_projection_and_initialization_are_independently_observable"),
    (22, "轨迹完成≠目标达成", "网页/报告", "4 s启动未降到设定值仍显示完成", "轨迹、目标、保护、数值质量四维判定", "test_startup_goal_is_not_conflated_with_trajectory_completion"),
    (23, "数值质量否决", "网页/报告", "1%守恒误差仍可能给出正常工程结论", "质量/能量/充注及投影误差独立降级", "test_numerical_quality_failure_downgrades_report"),
    (24, "保护禁用确认", "网页/安全", "关闭保护后可直接运行且导出缺标记", "全局红色横幅、二次确认、manifest留痕", "test_global_protection_disable_is_visible_on_every_page_and_requires_confirmation"),
    (25, "旧批次隔离", "网页/状态", "切换场景后旧云图仍作为主体展示", "默认隐藏，明确确认后才显示旧批次", "test_scenario_switch_hides_old_batch_until_explicitly_confirmed"),
    (26, "批次身份与可信矩阵", "网页/复现", "截图缺场景/配置/运行身份，易错配", "固定显示run_id、UTC、配置哈希和四维状态", "test_result_page_shows_identity_and_four_independent_statuses"),
]


def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_PATH), size=size)


def _wrap(draw: ImageDraw.ImageDraw, text: str, font, width: int) -> list[str]:
    lines: list[str] = []
    current = ""
    for char in text:
        candidate = current + char
        if draw.textlength(candidate, font=font) > width and current:
            lines.append(current)
            current = char
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def _statuses() -> dict[str, str]:
    root = ET.parse(JUNIT).getroot()
    statuses: dict[str, str] = {}
    for case in root.iter("testcase"):
        name = case.attrib.get("name", "")
        statuses[name] = "FAIL" if list(case) else "PASS"
    return statuses


def _matched_status(statuses: dict[str, str], needle: str) -> str:
    matches = [status for name, status in statuses.items() if needle in name]
    if not matches:
        return "MISSING"
    return "PASS" if all(status == "PASS" for status in matches) else "FAIL"


def render_card(review, status: str) -> None:
    number, title, layer, before, after, test_name = review
    image = Image.new("RGB", (1600, 900), "#f5f7fb")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((55, 45, 1545, 855), radius=30, fill="white", outline="#cbd5e1", width=3)
    draw.text((95, 80), f"对抗审查 #{number:02d}", font=_font(38), fill="#64748b")
    draw.text((95, 138), title, font=_font(60), fill="#0f172a")
    draw.rounded_rectangle((1240, 80, 1495, 160), radius=22, fill="#dcfce7" if status == "PASS" else "#fee2e2")
    draw.text((1305, 101), status, font=_font(36), fill="#166534" if status == "PASS" else "#991b1b")
    draw.text((95, 225), f"审查层：{layer}", font=_font(30), fill="#475569")

    draw.rounded_rectangle((95, 290, 755, 595), radius=24, fill="#fff1f2", outline="#fda4af", width=3)
    draw.text((135, 325), "整改前反例", font=_font(36), fill="#be123c")
    y = 390
    for line in _wrap(draw, before, _font(34), 575):
        draw.text((135, y), line, font=_font(34), fill="#881337")
        y += 54

    draw.polygon([(780, 430), (890, 430), (890, 385), (980, 445), (890, 505), (890, 460), (780, 460)], fill="#64748b")

    draw.rounded_rectangle((1010, 290, 1500, 595), radius=24, fill="#ecfdf5", outline="#6ee7b7", width=3)
    draw.text((1050, 325), "整改后门槛", font=_font(36), fill="#047857")
    y = 390
    for line in _wrap(draw, after, _font(34), 405):
        draw.text((1050, y), line, font=_font(34), fill="#065f46")
        y += 54

    draw.text((95, 650), "定向自动测试", font=_font(30), fill="#475569")
    y = 700
    for line in _wrap(draw, test_name, _font(29), 1360):
        draw.text((95, y), line, font=_font(29), fill="#1e293b")
        y += 44
    draw.text((95, 810), "生成依据：pytest JUnit + 当前工作区实现｜未经实测标定，仅用于趋势与控制研究", font=_font(23), fill="#64748b")
    image.save(OUTPUT / f"round_{number:02d}.png")


def render_overview(records: list[dict[str, object]]) -> None:
    image = Image.new("RGB", (2200, 1940), "#eef2ff")
    draw = ImageDraw.Draw(image)
    draw.text((90, 65), "液冷动态仿真｜26轮第一性原理对抗审查", font=_font(62), fill="#172554")
    passed = sum(item["status"] == "PASS" for item in records)
    draw.text((90, 145), f"定向门槛：{passed}/{len(records)} PASS", font=_font(38), fill="#166534" if passed == len(records) else "#991b1b")
    columns = 4
    cell_w, cell_h = 500, 220
    for index, item in enumerate(records):
        row, column = divmod(index, columns)
        x = 90 + column * 525
        y = 235 + row * 225
        passed_item = item["status"] == "PASS"
        draw.rounded_rectangle((x, y, x + cell_w, y + cell_h - 15), radius=20, fill="white", outline="#86efac" if passed_item else "#fca5a5", width=4)
        draw.text((x + 25, y + 22), f"#{item['round']:02d}", font=_font(28), fill="#64748b")
        draw.text((x + 105, y + 20), str(item["title"]), font=_font(31), fill="#0f172a")
        for line_index, line in enumerate(_wrap(draw, str(item["after"]), _font(23), 440)[:3]):
            draw.text((x + 25, y + 78 + line_index * 35), line, font=_font(23), fill="#334155")
        draw.text((x + 375, y + 158), str(item["status"]), font=_font(27), fill="#15803d" if passed_item else "#b91c1c")
    draw.text((90, 1875), "证据索引：artifacts/adversarial_review/round_01.png … round_26.png", font=_font(25), fill="#475569")
    image.save(OUTPUT / "overview.png")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    statuses = _statuses()
    records: list[dict[str, object]] = []
    for review in REVIEWS:
        status = _matched_status(statuses, review[5])
        render_card(review, status)
        records.append(
            {
                "round": review[0],
                "title": review[1],
                "layer": review[2],
                "before": review[3],
                "after": review[4],
                "test": review[5],
                "status": status,
                "image": f"round_{review[0]:02d}.png",
            }
        )
    render_overview(records)
    (OUTPUT / "review_manifest.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    missing = [item for item in records if item["status"] != "PASS"]
    if missing:
        raise SystemExit(f"evidence generation found non-passing reviews: {missing}")


if __name__ == "__main__":
    main()
