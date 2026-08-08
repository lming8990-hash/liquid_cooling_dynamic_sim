import re
import tomllib
from pathlib import Path

from liquid_cooling_sim.web_theme import (
    COMPATIBILITY_RADIO_KEY,
    DASHBOARD_CSS,
    THEME_TOKENS,
)


def _css_body() -> str:
    assert DASHBOARD_CSS.startswith("<style>")
    assert DASHBOARD_CSS.endswith("</style>")
    return DASHBOARD_CSS.removeprefix("<style>").removesuffix("</style>")


def _rule_for(selector: str) -> str:
    match = re.search(
        rf"{re.escape(selector)}\s*\{{(?P<body>.*?)\}}",
        _css_body(),
        flags=re.DOTALL,
    )
    assert match is not None, f"missing CSS rule for {selector}"
    return match.group("body")


def test_theme_exports_reference_layout_tokens() -> None:
    assert THEME_TOKENS["sidebar_width"] == "256px"
    assert THEME_TOKENS["topbar_height"] == "68px"
    assert THEME_TOKENS["sidebar_background"] == "#0b1f3a"
    assert THEME_TOKENS["canvas_background"] == "#f4f7fb"
    assert THEME_TOKENS["card_background"] == "#ffffff"
    assert THEME_TOKENS["primary"] == "#1769e0"
    assert THEME_TOKENS["success"] == "#22a559"
    assert THEME_TOKENS["warning"] == "#f59e0b"
    assert THEME_TOKENS["danger"] == "#df3f40"


def test_css_uses_stable_streamlit_selectors_and_no_generated_classes() -> None:
    css = _css_body()
    for selector in (
        '[data-testid="stSidebar"]',
        '[data-testid="stHeader"]',
        '[data-testid="stAppViewContainer"]',
        '[data-testid="stMainBlockContainer"]',
        '[data-testid="stButton"] > button',
        '[data-testid="stDownloadButton"] > button',
        '[data-testid="stPlotlyChart"]',
        '[data-testid="stMetric"]',
    ):
        assert selector in css
    assert ".st-key-" in css
    assert "st-emotion-cache" not in css
    assert "css-" not in css


def test_desktop_layout_has_sidebar_topbar_cards_and_required_grids() -> None:
    css = _css_body()
    assert "--lc-sidebar-width: 256px" in css
    assert "--lc-topbar-height: 68px" in css
    assert "linear-gradient" in _rule_for('[data-testid="stSidebar"]')
    assert "var(--lc-sidebar-width)" in _rule_for('[data-testid="stSidebar"]')
    assert "var(--lc-topbar-height)" in _rule_for('[data-testid="stHeader"]')
    assert "background: var(--lc-card-bg)" in _rule_for(".lc-card")
    assert "repeat(7, minmax(0, 1fr))" in _rule_for(".lc-overview-grid")
    assert "grid-template-columns" in _rule_for(".lc-main-grid")
    assert "grid-template-columns" in _rule_for(".lc-main-grid--secondary")
    assert "minmax(0, 1fr)" in css


def test_css_covers_kpis_footer_buttons_focus_disabled_status_and_charts() -> None:
    css = _css_body()
    for selector in (
        ".lc-kpi-card",
        ".lc-footer",
        ".lc-status--success",
        ".lc-status--warning",
        ".lc-status--danger",
        ".lc-status--neutral",
        '[data-testid="stPlotlyChart"]',
    ):
        assert selector in css
    assert ":focus-visible" in css
    assert ":disabled" in css
    assert "cursor: not-allowed" in css
    assert "box-shadow" in _rule_for(".lc-card")


def test_desktop_footer_remains_in_document_flow_and_does_not_cover_charts() -> None:
    desktop = _css_body().split("@media (min-width: 1281px)", 1)[1]

    assert ".lc-footer {\n    position: relative;\n    inset: auto;" in desktop
    assert ".lc-footer {\n    position: fixed;" not in desktop


def test_native_streamlit_widgets_are_pinned_to_the_light_dashboard_theme() -> None:
    config_path = Path(__file__).parents[1] / ".streamlit" / "config.toml"
    with config_path.open("rb") as stream:
        theme = tomllib.load(stream)["theme"]

    assert theme == {
        "base": "light",
        "primaryColor": "#1769e0",
        "backgroundColor": "#f4f7fb",
        "secondaryBackgroundColor": "#ffffff",
        "textColor": "#14213a",
        "font": "sans serif",
    }

    popover_rule = _rule_for('[data-testid="stPopoverButton"]')
    assert "background: #ffffff !important" in popover_rule
    assert "color: var(--lc-text) !important" in popover_rule
    select_rule = _rule_for(
        '[data-testid="stSelectbox"] [data-baseweb="select"] > div'
    )
    assert "background: #ffffff !important" in select_rule


def test_sidebar_status_cards_remain_in_flow_and_cannot_cover_navigation() -> None:
    run_rule = _rule_for(".st-key-sidebar_run_status")
    protection_match = re.search(
        r"(?m)^\.st-key-sidebar_protection_status\s*\{\s*"
        r"(?P<body>position: static;.*?)\}",
        _css_body(),
        flags=re.DOTALL,
    )
    assert protection_match is not None
    protection_rule = protection_match.group("body")
    sidebar_rule = _rule_for('[data-testid="stSidebarContent"]')

    assert "position: static" in run_rule
    assert "position: static" in protection_rule
    assert "bottom:" not in run_rule
    assert "bottom:" not in protection_rule
    assert "overflow-y: auto" in sidebar_rule


def test_sidebar_brand_wraps_instead_of_clipping_the_product_name() -> None:
    brand_rule = _rule_for(".st-key-sidebar_brand h2")

    assert "white-space: normal" in brand_rule
    assert "overflow-wrap: anywhere" in brand_rule
    assert "text-wrap: balance" in brand_rule
    assert "white-space: nowrap" not in brand_rule


def test_css_defines_all_required_responsive_breakpoints() -> None:
    css = _css_body()
    assert "@media (min-width: 1440px)" in css
    assert "@media (min-width: 1025px) and (max-width: 1366px)" in css
    assert "@media (max-width: 1280px)" in css
    assert "@media (max-width: 1024px)" in css
    assert "@media (max-width: 768px)" in css


def test_narrow_layout_prevents_horizontal_overflow_and_collapses_grids() -> None:
    css = _css_body()
    assert "overflow-x: hidden" in css
    assert "max-width: 100%" in css
    tablet = css.split("@media (max-width: 1280px)", 1)[1].split(
        "@media (max-width: 1024px)", 1
    )[0]
    assert "height: auto" in tablet
    assert "overflow: visible" in tablet
    assert "position: static" in tablet
    mobile = css.split("@media (max-width: 768px)", 1)[1]
    assert "grid-template-columns: minmax(0, 1fr)" in mobile
    assert "width: min(88vw, 320px) !important" in mobile
    assert "display: block" in mobile
    assert "min-width: 0" in css


def test_mid_width_topbar_keeps_actions_on_one_line_without_clipping() -> None:
    css = _css_body()
    breakpoint = css.split(
        "@media (min-width: 1025px) and (max-width: 1366px)",
        1,
    )[1].split("@media (max-width: 1280px)", 1)[0]

    assert '.st-key-dashboard_topbar [data-testid="stHorizontalBlock"]' in breakpoint
    assert "grid-template-columns:" in breakpoint
    assert "minmax(116px, 1fr)" in breakpoint
    assert '.st-key-dashboard_topbar [data-testid="stColumn"]' in breakpoint
    assert "min-width: 0 !important" in breakpoint
    assert (
        '.st-key-dashboard_topbar [data-testid="stPopoverButton"]' in css
        and "white-space: nowrap" in css
    )
    assert (
        '.st-key-dashboard_topbar [data-testid="stCaptionContainer"] p' in css
        and "text-overflow: ellipsis" in css
    )


def test_mobile_analysis_panels_and_unit_controls_collapse_to_one_column() -> None:
    css = _css_body()
    analysis_breakpoint = css.split("@media (max-width: 1366px)", 1)[1].split(
        "@media (max-width: 1280px)", 1
    )[0]
    tablet = css.split("@media (max-width: 1024px)", 1)[1].split(
        "@media (max-width: 768px)", 1
    )[0]

    assert (
        '.st-key-analysis_two_panel [data-testid="stHorizontalBlock"]'
        in analysis_breakpoint
    )
    assert '.st-key-analysis_two_panel [data-testid="stColumn"]' in analysis_breakpoint
    assert "flex-direction: column" in analysis_breakpoint
    assert "flex: 1 1 100% !important" in analysis_breakpoint
    assert '.st-key-result_unit_controls [data-testid="stHorizontalBlock"]' in tablet
    assert '.st-key-result_unit_controls [data-testid="stColumn"]' in tablet
    assert "flex-direction: column" in tablet
    assert "flex: 1 1 100% !important" in tablet
    assert ".lc-footer" in tablet
    assert "width: 100%" in tablet
    assert "margin-left: 0" in tablet


def test_compatibility_radio_is_visually_hidden_but_remains_interactive() -> None:
    assert COMPATIBILITY_RADIO_KEY == "compat_page_radio"
    selector = f".st-key-{COMPATIBILITY_RADIO_KEY}"
    hidden_rule = _rule_for(selector)
    assert "position: absolute" in hidden_rule
    assert "width: 1px" in hidden_rule
    assert "height: 1px" in hidden_rule
    assert "clip-path: inset(50%)" in hidden_rule
    assert "display: none" not in hidden_rule
    assert "visibility: hidden" not in hidden_rule
    assert "pointer-events: none" not in hidden_rule
    focus_rule = _rule_for(f"{selector}:focus-within")
    assert "clip-path: none" in focus_rule
    assert "width: auto" in focus_rule
