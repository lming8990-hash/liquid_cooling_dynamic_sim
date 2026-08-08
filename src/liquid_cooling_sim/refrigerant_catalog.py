"""Engineering refrigerant candidates for architecture studies.

The catalog is deliberately not a selection result.  A listed fluid only means
that the local CoolProp wrapper has a defined fixed-composition property path
and that the named role is worth evaluating.  Compressor envelopes, oil
return, charge limits, materials, safety rules and measured calibration remain
outside this metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class RefrigerantRole(StrEnum):
    CASCADE_HIGH_STAGE = "cascade_high_stage"
    CASCADE_LOW_STAGE = "cascade_low_stage"
    AUTO_CASCADE_PROPERTY_STUDY = "auto_cascade_property_study"


@dataclass(frozen=True, slots=True)
class RefrigerantCandidate:
    designation: str
    label: str
    coolprop_name: str
    kind: str
    safety_class: str
    roles: tuple[RefrigerantRole, ...]
    note: str

    @property
    def fixed_composition_blend(self) -> bool:
        return self.kind == "predefined_blend"


@dataclass(frozen=True, slots=True)
class CascadePairTemplate:
    id: str
    label: str
    high_stage_refrigerant: str
    low_stage_refrigerant: str
    risk_note: str


_CANDIDATES = (
    RefrigerantCandidate(
        "R134a", "R134a（高温级基准）", "R134a", "pure", "A1",
        (RefrigerantRole.CASCADE_HIGH_STAGE,),
        "常规高温级研究基准；仍需校核压缩机包络与法规。",
    ),
    RefrigerantCandidate(
        "R513A", "R513A（A1 近共沸混合冷媒）", "R513A", "predefined_blend", "A1",
        (RefrigerantRole.CASCADE_HIGH_STAGE,),
        "固定总组成物性；不模拟泄漏或分馏后的组成漂移。",
    ),
    RefrigerantCandidate(
        "R407C", "R407C（A1 有温滑混合冷媒）", "R407C", "predefined_blend", "A1",
        (RefrigerantRole.CASCADE_HIGH_STAGE,),
        "泡点与露点必须分开，不能用单一饱和温度替代。",
    ),
    RefrigerantCandidate(
        "R448A", "R448A（A1 有温滑混合冷媒）", "R448A", "predefined_blend", "A1",
        (RefrigerantRole.CASCADE_HIGH_STAGE,),
        "CoolProp 预定义固定组成；不能推断现场分馏状态。",
    ),
    RefrigerantCandidate(
        "R449A", "R449A（A1 有温滑混合冷媒）", "R449A", "predefined_blend", "A1",
        (RefrigerantRole.CASCADE_HIGH_STAGE,),
        "CoolProp 预定义固定组成；不能推断现场分馏状态。",
    ),
    RefrigerantCandidate(
        "R410A", "R410A（A1 高压混合冷媒）", "R410A", "predefined_blend", "A1",
        (RefrigerantRole.CASCADE_HIGH_STAGE,),
        "压力等级较高；必须重新标定压力保护与部件能力。",
    ),
    RefrigerantCandidate(
        "R454C", "R454C（A2L 有温滑混合冷媒）", "R454C", "predefined_blend", "A2L",
        (RefrigerantRole.CASCADE_HIGH_STAGE,),
        "可燃与分馏风险未由本工具评估。",
    ),
    RefrigerantCandidate(
        "R404A", "R404A（A1 遗留对照）", "R404A", "predefined_blend", "A1",
        (RefrigerantRole.CASCADE_HIGH_STAGE,),
        "仅作遗留方案对照；不代表环境法规适用性。",
    ),
    RefrigerantCandidate(
        "R507A", "R507A（A1 遗留对照）", "R507A", "predefined_blend", "A1",
        (RefrigerantRole.CASCADE_HIGH_STAGE,),
        "仅作遗留方案对照；不代表环境法规适用性。",
    ),
    RefrigerantCandidate(
        "R717", "R717 / NH₃（B2L）", "R717", "pure", "B2L",
        (RefrigerantRole.CASCADE_HIGH_STAGE,),
        "毒性、材料、机房通风与应急系统不在模型内。",
    ),
    RefrigerantCandidate(
        "R290", "R290（A3）", "R290", "pure", "A3",
        (RefrigerantRole.CASCADE_HIGH_STAGE,),
        "高可燃；只能作为受控研究候选。",
    ),
    RefrigerantCandidate(
        "R23", "R23（A1 深低温候选）", "R23", "pure", "A1",
        (RefrigerantRole.CASCADE_LOW_STAGE,),
        "需独立核对最低蒸发温度、排气温度和法规。",
    ),
    RefrigerantCandidate(
        "R508B", "R508B（A1 深低温混合冷媒）", "R508B", "predefined_blend", "A1",
        (RefrigerantRole.CASCADE_LOW_STAGE,),
        "近共沸固定组成低温候选；不适合作为靠大温滑分离的自复叠工质。",
    ),
    RefrigerantCandidate(
        "R744", "R744 / CO₂（A1，高压）", "R744", "pure", "A1",
        (RefrigerantRole.CASCADE_LOW_STAGE,),
        "不得低于三相点约 −56.6 ℃；还需高压、泄压与缺氧风险设计。",
    ),
    RefrigerantCandidate(
        "R170", "R170 / 乙烷（A3）", "R170", "pure", "A3",
        (RefrigerantRole.CASCADE_LOW_STAGE,),
        "高可燃；只能作为受控研究候选。",
    ),
    RefrigerantCandidate(
        "R441A", "R441A（A3，大温滑物性研究）", "R441A", "predefined_blend", "A3",
        (RefrigerantRole.AUTO_CASCADE_PROPERTY_STUDY,),
        "只开放固定组成物性/架构研究，不能代替动态分离与逐组分守恒。",
    ),
    RefrigerantCandidate(
        "R445A", "R445A（A2L，大温滑物性研究）", "R445A", "predefined_blend", "A2L",
        (RefrigerantRole.AUTO_CASCADE_PROPERTY_STUDY,),
        "只开放固定组成物性/架构研究，不能代替动态分离与逐组分守恒。",
    ),
)


CASCADE_PAIR_TEMPLATES = (
    CascadePairTemplate(
        "a1_reference",
        "A1 研究候选：R513A / R23",
        "R513A",
        "R23",
        "仍需分别校核两台压缩机、界面端差、油回和停机压力。",
    ),
    CascadePairTemplate(
        "a1_low_temperature_blends",
        "A1 混合冷媒候选：R448A / R508B",
        "R448A",
        "R508B",
        "两侧均按固定总组成物性；不计算泄漏分馏。",
    ),
    CascadePairTemplate(
        "a1_glide_reference",
        "A1 温滑候选：R449A / R23",
        "R449A",
        "R23",
        "高温级泡/露点与复叠换热夹点必须分别校核。",
    ),
    CascadePairTemplate(
        "legacy_reference",
        "遗留对照：R404A / R508B",
        "R404A",
        "R508B",
        "只作历史方案对照，不代表当前法规或环境适用性。",
    ),
    CascadePairTemplate(
        "natural_high_pressure",
        "天然工质候选：R717 / R744",
        "R717",
        "R744",
        "同时涉及毒性、高压、缺氧及 R744 三相点边界。",
    ),
    CascadePairTemplate(
        "hydrocarbon_research",
        "烃类研究候选：R290 / R170",
        "R290",
        "R170",
        "两级均为 A3；本工具不覆盖可燃风险设计。",
    ),
)


def refrigerant_candidates(role: RefrigerantRole) -> tuple[RefrigerantCandidate, ...]:
    return tuple(candidate for candidate in _CANDIDATES if role in candidate.roles)


def refrigerant_candidate(designation: str) -> RefrigerantCandidate | None:
    normalized = designation.strip().upper().removesuffix(".MIX")
    return next(
        (
            candidate
            for candidate in _CANDIDATES
            if candidate.designation.upper() == normalized
        ),
        None,
    )

