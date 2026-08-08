"""Regression guard for Streamlit Plotly element identity.

The combined result view renders cloud, time-series, and cycle-point sections
in one Streamlit run.  System-equivalent cycles intentionally reuse two
figure builders across those sections, so every Plotly call in the combined
sections needs an explicit, section-scoped key.
"""

from __future__ import annotations

import ast
from pathlib import Path


RESULT_SECTION_FUNCTIONS = {
    "_render_cloud_result_section",
    "_render_timeseries_result_section",
    "_render_cycle_point_result_section",
}


def test_combined_result_plotly_elements_have_unique_explicit_keys() -> None:
    app_path = Path(__file__).parents[1] / "app.py"
    module = ast.parse(app_path.read_text(encoding="utf-8"))
    functions = {
        node.name: node
        for node in module.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }

    keys: list[str] = []
    unkeyed_lines: list[int] = []
    dynamic_key_lines: list[int] = []
    for function_name in RESULT_SECTION_FUNCTIONS:
        function = functions[function_name]
        for node in ast.walk(function):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "plotly_chart"
            ):
                continue
            key_values = [item.value for item in node.keywords if item.arg == "key"]
            if not key_values:
                unkeyed_lines.append(node.lineno)
                continue
            key_value = key_values[0]
            if not isinstance(key_value, ast.Constant) or not isinstance(
                key_value.value, str
            ):
                dynamic_key_lines.append(node.lineno)
                continue
            keys.append(key_value.value)

    assert not unkeyed_lines, f"unkeyed result Plotly calls at lines {unkeyed_lines}"
    assert not dynamic_key_lines, (
        f"non-literal result Plotly keys at lines {dynamic_key_lines}"
    )
    assert len(keys) == len(set(keys)), f"duplicate result Plotly keys: {keys}"
    assert len(keys) == 13
