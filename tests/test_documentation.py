import re
import unittest
from pathlib import Path
from urllib.parse import unquote


PROJECT_ROOT = Path(__file__).resolve().parents[1]
README = PROJECT_ROOT / "README.md"
DOCS = PROJECT_ROOT / "docs"
STATUS = DOCS / "implementation_status.md"
DISCLAIMER = "未经实测标定，仅用于趋势与控制研究；不作为厂家选型、性能承诺或安全认证依据。"
TITLE = "液冷系统控制导向动态仿真原型"


def read_utf8(path: Path) -> str:
    content = path.read_bytes().decode("utf-8", errors="strict")
    if "\ufffd" in content:
        raise AssertionError(f"replacement character found in {path}")
    return content


class DocumentationTests(unittest.TestCase):
    def test_public_title_disclaimer_and_status_link_are_exact(self) -> None:
        readme = read_utf8(README)
        safety = read_utf8(DOCS / "safety_boundaries.md")
        status = read_utf8(STATUS)
        app_source = read_utf8(PROJECT_ROOT / "app.py")

        self.assertTrue(readme.startswith(f"# {TITLE}\n"))
        self.assertEqual(readme.count(DISCLAIMER), 1)
        self.assertEqual(safety.count(DISCLAIMER), 1)
        self.assertEqual(status.count(DISCLAIMER), 1)
        self.assertIn(f'page_title="{TITLE}"', app_source)
        self.assertIn(f'st.title("{TITLE}")', app_source)
        self.assertNotIn("液冷系统全瞬态动态仿真", readme + app_source)
        self.assertIn("[实现状态与验收边界](docs/implementation_status.md)", readme)
        self.assertTrue(STATUS.is_file())

    def test_model_equations_state_fixed_dimension_and_initialization_boundaries(self) -> None:
        equations = read_utf8(DOCS / "model_equations.md")

        self.assertIn("冷媒库存与经验区段动态", equations)
        self.assertIn("七个冷媒侧状态", equations)
        self.assertIn("45 s", equations)
        self.assertIn("不是 SciPy 的质量矩阵 DAE API", equations)
        self.assertIn("没有连续根定位的拓扑切换", equations)
        self.assertIn("没有状态维数变化或区段消失/重建的状态重映射算法", equations)
        self.assertIn("运行形态初值", equations)
        self.assertIn("有界 `least_squares`", equations)
        self.assertIn("SLSQP 最小化", equations)
        self.assertIn("没有证明全局唯一性", equations)
        self.assertIn("缩放导数无穷范数不超过 `0.02 s⁻¹`", equations)
        self.assertIn("负载阶跃报告会判为“试验无效”", equations)

    def test_status_records_unimplemented_and_unverified_acceptance_boundaries(self) -> None:
        status = read_utf8(STATUS)
        parameters = read_utf8(DOCS / "parameters.md")
        safety = read_utf8(DOCS / "safety_boundaries.md")

        self.assertIn("93 passed, 18 subtests passed", status)
        self.assertIn("98 passed, 23 subtests passed", status)
        self.assertIn("真实拓扑切换与状态重映射", status)
        self.assertIn("未实现", status)
        self.assertIn("3600 s 高精度 / 120 s", status)
        self.assertIn("未验收", status)
        self.assertIn("20 °C / 4 kW", status)
        self.assertIn("名义输入，不是已验收的容量标定点", status)
        self.assertIn("−10 °C / 2.2 kW", status)
        self.assertIn("尚未实现", status)
        for document in (parameters, safety):
            self.assertIn("20 °C", document)
            self.assertIn("4 kW", document)
            self.assertIn("−10 °C / 2.2 kW", document)
            self.assertIn("3600 s", document)
            self.assertIn("120 s", document)

    def test_solver_precision_and_long_run_evidence_are_described_exactly(self) -> None:
        parameters = read_utf8(DOCS / "parameters.md")
        status = read_utf8(STATUS)
        safety = read_utf8(DOCS / "safety_boundaries.md")

        self.assertIn(
            "加严容差通常会增加积分器内部步数、RHS 评估与 CoolProp 调用",
            parameters,
        )
        self.assertIn("守恒投影仍在每个控制周期末执行一次", parameters)
        self.assertNotIn("增加 CoolProp 调用与守恒投影次数", parameters)

        for document in (parameters, status, safety):
            self.assertIn("600 s 标准档在 124 s 命令上限内未完成", document)
            self.assertIn("3600 s 标准档在 184 s 命令上限内未完成", document)
            self.assertIn("3600 s 高精度在 129 s 硬上限内未完成", document)
            self.assertIn("高精度不超过 120 s 的门槛已实测未通过", document)
            self.assertIn("未生成 KPI", document)
        self.assertIn("不等同于守恒失败", status)
        self.assertIn("没有获得 1 h 守恒结果", status)
        self.assertNotIn("本任务没有运行 3600 s 高精度性能门槛", status)

    def test_event_semantics_distinguish_continuous_safety_roots_from_discrete_control(
        self,
    ) -> None:
        equations = read_utf8(DOCS / "model_equations.md")

        self.assertIn("不增加额外控制更新", equations)
        self.assertIn("成功到达事件时刻后", equations)
        self.assertIn(
            "PID、正常开停锁定、低流量延时与预警仍在控制采样点决策",
            equations,
        )
        self.assertIn(
            "高压、低压与冻结零延时边界在积分段内部使用终止根",
            equations,
        )
        self.assertIn("当前仍没有连续根定位的区段拓扑事件", equations)

    def test_r410a_controls_and_new_steady_state_boundaries_are_current(self) -> None:
        readme = read_utf8(README)
        parameters = read_utf8(DOCS / "parameters.md")
        preset = read_utf8(DOCS / "r410a_preset.md")
        safety = read_utf8(DOCS / "safety_boundaries.md")

        self.assertIn("R410A 充注量 1.40 kg", preset)
        self.assertIn("1.0/3.4 MPa", preset)
        self.assertIn("独立过热度", preset)
        self.assertIn("低过热关阀/恢复阈值 2/4 ℃", preset)
        self.assertIn("蒸发器/冷凝器外部流量比分别为 0.10/0.15", preset)
        self.assertIn("EEV 流量系数 1.2e−6", preset)
        self.assertIn("`rtol=1e−5`", preset)
        self.assertIn("`atol=1e−7`", preset)
        self.assertIn("minimum_condenser_outlet_approach_k", parameters)
        self.assertIn("负载后新稳态", readme)
        self.assertIn("短时缓冲抑制", readme + preset + safety)
        self.assertNotIn("R410A 充注量 1.50 kg", preset)
        self.assertNotIn("当前没有以过热度为反馈的独立 EEV 闭环", preset)

    def test_public_markdown_is_strict_utf8_and_local_links_resolve(self) -> None:
        markdown_files = [README, *sorted(DOCS.glob("*.md"))]
        link_pattern = re.compile(r"(?<!!)\[[^]]+\]\(([^)]+)\)")

        for markdown in markdown_files:
            with self.subTest(markdown=markdown.relative_to(PROJECT_ROOT)):
                content = read_utf8(markdown)
                for raw_target in link_pattern.findall(content):
                    target = raw_target.strip().split(maxsplit=1)[0].strip("<>")
                    if target.startswith(("http://", "https://", "mailto:", "#")):
                        continue
                    local_part = unquote(target.split("#", maxsplit=1)[0])
                    resolved = (markdown.parent / local_part).resolve()
                    self.assertTrue(
                        resolved.exists(),
                        f"broken local link in {markdown}: {raw_target}",
                    )


if __name__ == "__main__":
    unittest.main()
