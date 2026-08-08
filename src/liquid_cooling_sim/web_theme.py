"""Stable Streamlit dashboard theme used by the web entry point.

The selectors intentionally target Streamlit ``data-testid`` attributes and
explicit ``st-key-*`` classes only.  Generated Emotion class names change
between Streamlit releases and must not become part of the styling contract.

``DASHBOARD_CSS`` includes its own ``<style>`` wrapper so callers can inject it
with ``st.markdown(DASHBOARD_CSS, unsafe_allow_html=True)``.
"""

from __future__ import annotations

from types import MappingProxyType


COMPATIBILITY_RADIO_KEY = "compat_page_radio"

THEME_TOKENS = MappingProxyType(
    {
        "sidebar_width": "256px",
        "topbar_height": "68px",
        "sidebar_background": "#0b1f3a",
        "sidebar_background_deep": "#07162b",
        "canvas_background": "#f4f7fb",
        "card_background": "#ffffff",
        "border": "#dce4ef",
        "text": "#14213a",
        "text_muted": "#61708a",
        "primary": "#1769e0",
        "primary_hover": "#0f57c5",
        "success": "#22a559",
        "warning": "#f59e0b",
        "danger": "#df3f40",
        "neutral": "#6b7a90",
        "focus": "#70a9ff",
        "card_radius": "8px",
        "control_radius": "6px",
        "card_shadow": "0 1px 2px rgba(15, 31, 58, 0.06)",
    }
)


DASHBOARD_CSS = f"""<style>
:root {{
  --lc-sidebar-width: {THEME_TOKENS['sidebar_width']};
  --lc-topbar-height: {THEME_TOKENS['topbar_height']};
  --lc-sidebar-bg: {THEME_TOKENS['sidebar_background']};
  --lc-sidebar-bg-deep: {THEME_TOKENS['sidebar_background_deep']};
  --lc-canvas-bg: {THEME_TOKENS['canvas_background']};
  --lc-card-bg: {THEME_TOKENS['card_background']};
  --lc-border: {THEME_TOKENS['border']};
  --lc-text: {THEME_TOKENS['text']};
  --lc-text-muted: {THEME_TOKENS['text_muted']};
  --lc-primary: {THEME_TOKENS['primary']};
  --lc-primary-hover: {THEME_TOKENS['primary_hover']};
  --lc-success: {THEME_TOKENS['success']};
  --lc-warning: {THEME_TOKENS['warning']};
  --lc-danger: {THEME_TOKENS['danger']};
  --lc-neutral: {THEME_TOKENS['neutral']};
  --lc-focus: {THEME_TOKENS['focus']};
  --lc-card-radius: {THEME_TOKENS['card_radius']};
  --lc-control-radius: {THEME_TOKENS['control_radius']};
  --lc-card-shadow: {THEME_TOKENS['card_shadow']};
}}

html,
body {{
  max-width: 100%;
  overflow-x: hidden;
  background: var(--lc-canvas-bg);
}}

[data-testid="stAppViewContainer"] {{
  max-width: 100%;
  min-width: 0;
  overflow-x: hidden;
  color: var(--lc-text);
  background: var(--lc-canvas-bg);
  font-family: Inter, "Segoe UI", "Microsoft YaHei", sans-serif;
}}

[data-testid="stHeader"] {{
  display: none;
  min-height: var(--lc-topbar-height);
  height: var(--lc-topbar-height);
}}

[data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][aria-expanded="false"])
  [data-testid="stHeader"] {{
  display: block;
  z-index: 1000002;
}}

[data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][aria-expanded="false"])
  [data-testid="stHeader"] [data-testid="stAppDeployButton"],
[data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][aria-expanded="false"])
  [data-testid="stHeader"] [data-testid="stMainMenu"] {{
  display: none;
}}

[data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][aria-expanded="false"])
  .st-key-dashboard_topbar {{
  width: 100vw;
}}

[data-testid="stMainBlockContainer"] {{
  width: 100%;
  max-width: none;
  min-width: 0;
  padding: 0 15px 0 19px;
}}

[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {{
  gap: 0;
}}

[data-testid="stSidebar"] {{
  width: var(--lc-sidebar-width) !important;
  min-width: var(--lc-sidebar-width) !important;
  max-width: var(--lc-sidebar-width) !important;
  flex-basis: var(--lc-sidebar-width) !important;
  border-right: 1px solid rgba(112, 169, 255, 0.16);
  background: linear-gradient(180deg, var(--lc-sidebar-bg) 0%, var(--lc-sidebar-bg-deep) 100%);
}}

[data-testid="stSidebar"][aria-expanded="false"] {{
  transform: translateX(calc(0px - var(--lc-sidebar-width))) !important;
}}

[data-testid="stSidebar"] > div:first-child {{
  width: var(--lc-sidebar-width) !important;
  min-width: var(--lc-sidebar-width) !important;
  max-width: var(--lc-sidebar-width) !important;
  padding-top: 0.65rem;
  background: transparent;
}}

[data-testid="stSidebarContent"] {{
  position: relative;
  gap: 0 !important;
  padding: 0 10px !important;
  overflow-y: auto;
}}

[data-testid="stSidebarHeader"] {{
  position: absolute;
  top: 0;
  right: 0;
  z-index: 20;
  width: 2.5rem !important;
  height: 0 !important;
  min-height: 0 !important;
  overflow: visible;
}}

[data-testid="stLogoSpacer"] {{
  display: none;
}}

[data-testid="stSidebarCollapseButton"] {{
  position: absolute;
  top: 0.75rem;
  right: 0.25rem;
}}

[data-testid="stSidebarUserContent"] {{
  padding-bottom: 0 !important;
}}

[data-testid="stSidebarUserContent"] > [data-testid="stVerticalBlock"] {{
  min-height: calc(100vh - 0.65rem);
  padding-bottom: 5rem;
}}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {{
  color: #eef5ff;
}}

[data-testid="stSidebar"] [role="radiogroup"] {{
  gap: 0.3rem;
}}

[data-testid="stSidebar"] [role="radiogroup"] label {{
  min-height: 2.5rem;
  padding: 0.52rem 0.75rem;
  border: 1px solid transparent;
  border-radius: var(--lc-control-radius);
  transition: background-color 140ms ease, border-color 140ms ease;
}}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {{
  border-color: rgba(112, 169, 255, 0.32);
  background: rgba(69, 137, 235, 0.16);
}}

.lc-topbar {{
  display: flex;
  min-width: 0;
  min-height: var(--lc-topbar-height);
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  padding: 0.65rem 1rem;
  border: 1px solid var(--lc-border);
  border-radius: var(--lc-card-radius);
  background: var(--lc-card-bg);
}}

.lc-topbar__actions {{
  display: flex;
  min-width: 0;
  align-items: center;
  justify-content: flex-end;
  gap: 0.65rem;
  flex-wrap: wrap;
}}

.lc-card {{
  min-width: 0;
  overflow: hidden;
  border: 1px solid var(--lc-border);
  border-radius: var(--lc-card-radius);
  background: var(--lc-card-bg);
  box-shadow: var(--lc-card-shadow);
}}

.lc-card__header {{
  display: flex;
  min-height: 2.75rem;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
  padding: 0.7rem 1rem;
  border-bottom: 1px solid var(--lc-border);
  color: var(--lc-text);
  font-size: 0.95rem;
  font-weight: 700;
}}

.lc-card__body {{
  min-width: 0;
  padding: 1rem;
}}

.lc-overview-grid {{
  display: grid;
  grid-template-columns: repeat(7, minmax(0, 1fr));
  min-width: 0;
  overflow: hidden;
  border: 1px solid var(--lc-border);
  border-radius: var(--lc-card-radius);
  background: var(--lc-card-bg);
  box-shadow: var(--lc-card-shadow);
  height: 102px;
}}

.lc-overview-item {{
  min-width: 0;
  padding: 0.85rem 1rem;
  border-right: 1px solid var(--lc-border);
}}

.lc-overview-item:last-child {{
  border-right: 0;
}}

.lc-overview-label {{
  overflow: hidden;
  color: var(--lc-text-muted);
  font-size: 0.76rem;
  line-height: 1.3;
  text-overflow: ellipsis;
  white-space: nowrap;
}}

.lc-overview-value {{
  margin-top: 0.35rem;
  overflow-wrap: anywhere;
  color: var(--lc-text);
  font-size: 1.06rem;
  font-weight: 700;
  line-height: 1.25;
}}

.lc-overview-value small {{
  color: var(--lc-text-muted);
  font-size: 0.72rem;
  font-weight: 600;
}}

.lc-overview-detail {{
  margin-top: 0.22rem;
  overflow: hidden;
  color: var(--lc-text-muted);
  font-size: 0.7rem;
  line-height: 1.25;
  text-overflow: ellipsis;
  white-space: nowrap;
}}

.lc-main-grid {{
  display: grid;
  grid-template-columns: minmax(0, 1.6fr) minmax(0, 1fr) minmax(0, 1fr);
  min-width: 0;
  align-items: stretch;
  gap: 0.85rem;
}}

.lc-main-grid--secondary {{
  display: grid;
  grid-template-columns: minmax(0, 2fr) minmax(0, 0.72fr) minmax(0, 1.35fr);
  min-width: 0;
  align-items: stretch;
  gap: 0.85rem;
}}

.lc-kpi-stack {{
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  min-width: 0;
  gap: 0.55rem;
}}

.lc-kpi-card {{
  min-width: 0;
  padding: 0.82rem 0.9rem;
  border: 1px solid var(--lc-border);
  border-radius: var(--lc-control-radius);
  background: #fbfdff;
}}

.lc-kpi-card__value {{
  color: var(--lc-primary);
  font-size: 1.05rem;
  font-variant-numeric: tabular-nums;
  font-weight: 750;
}}

[data-testid="stMetric"] {{
  min-width: 0;
  padding: 0.78rem 0.85rem;
  border: 1px solid var(--lc-border);
  border-radius: var(--lc-control-radius);
  background: #fbfdff;
}}

.lc-status--success {{
  color: var(--lc-success);
  background: rgba(34, 165, 89, 0.08);
}}

.lc-status--warning {{
  color: #9a6300;
  background: rgba(245, 158, 11, 0.1);
}}

.lc-status--danger {{
  color: var(--lc-danger);
  background: rgba(223, 63, 64, 0.09);
}}

.lc-status--neutral {{
  color: var(--lc-neutral);
  background: rgba(107, 122, 144, 0.09);
}}

[data-testid="stPlotlyChart"] {{
  width: 100%;
  max-width: 100%;
  min-width: 0;
  overflow: hidden;
  border-radius: var(--lc-control-radius);
  background: var(--lc-card-bg);
}}

[data-testid="stDataFrame"] {{
  width: 100%;
  max-width: 100%;
  min-width: 0;
  overflow-x: auto;
}}

[data-testid="stButton"] button {{
  min-height: 2.35rem;
  border: 1px solid #cbd6e5;
  border-radius: var(--lc-control-radius);
  color: var(--lc-text);
  background: #ffffff;
  font-weight: 650;
  transition: border-color 140ms ease, background-color 140ms ease, box-shadow 140ms ease;
}}

[data-testid="stDownloadButton"] button {{
  min-height: 2.35rem;
  border: 1px solid #cbd6e5;
  border-radius: var(--lc-control-radius);
  color: var(--lc-text);
  background: #ffffff;
  font-weight: 650;
  transition: border-color 140ms ease, background-color 140ms ease, box-shadow 140ms ease;
}}

[data-testid="stPopoverButton"] {{
  min-height: 2.35rem;
  border: 1px solid #cbd6e5 !important;
  border-radius: var(--lc-control-radius) !important;
  color: var(--lc-text) !important;
  background: #ffffff !important;
  font-weight: 650;
  transition: border-color 140ms ease, background-color 140ms ease, box-shadow 140ms ease;
}}

[data-testid="stSelectbox"] [data-baseweb="select"] > div {{
  border-color: #cbd6e5 !important;
  color: var(--lc-text) !important;
  background: #ffffff !important;
}}

[data-baseweb="popover"] [role="listbox"],
[data-baseweb="popover"] [role="option"] {{
  color: var(--lc-text) !important;
  background: #ffffff !important;
}}

[data-testid="stButton"] button:hover {{
  border-color: var(--lc-primary);
  color: var(--lc-primary);
  background: #f4f8ff;
}}

[data-testid="stDownloadButton"] button:hover {{
  border-color: var(--lc-primary);
  color: var(--lc-primary);
  background: #f4f8ff;
}}

[data-testid="stPopoverButton"]:hover {{
  border-color: var(--lc-primary) !important;
  color: var(--lc-primary) !important;
  background: #f4f8ff !important;
}}

[data-testid="stButton"] button[kind="primary"] {{
  border-color: var(--lc-primary);
  color: #ffffff;
  background: var(--lc-primary);
}}

[data-testid="stButton"] button[kind="primary"]:hover {{
  border-color: var(--lc-primary-hover);
  color: #ffffff;
  background: var(--lc-primary-hover);
}}

[data-testid="stButton"] button:focus-visible {{
  outline: 3px solid var(--lc-focus);
  outline-offset: 2px;
  box-shadow: 0 0 0 4px rgba(112, 169, 255, 0.22);
}}

[data-testid="stDownloadButton"] button:focus-visible {{
  outline: 3px solid var(--lc-focus);
  outline-offset: 2px;
  box-shadow: 0 0 0 4px rgba(112, 169, 255, 0.22);
}}

[data-testid="stPopoverButton"]:focus-visible {{
  outline: 3px solid var(--lc-focus);
  outline-offset: 2px;
  box-shadow: 0 0 0 4px rgba(112, 169, 255, 0.22);
}}

[data-testid="stButton"] button:disabled {{
  cursor: not-allowed;
  border-color: #dfe5ed;
  color: #94a0b2;
  background: #edf1f5;
  opacity: 0.72;
}}

[data-testid="stDownloadButton"] button:disabled {{
  cursor: not-allowed;
  border-color: #dfe5ed;
  color: #94a0b2;
  background: #edf1f5;
  opacity: 0.72;
}}

.lc-footer {{
  display: flex;
  min-width: 0;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  padding: 0.85rem 1rem;
  border-top: 1px solid var(--lc-border);
  color: var(--lc-text-muted);
  background: rgba(255, 255, 255, 0.9);
  font-size: 0.78rem;
  flex-wrap: wrap;
}}

.st-key-legacy_app_contract,
.st-key-overview_compat_parameter_page {{
  display: none !important;
}}

.st-key-dashboard_topbar {{
  position: sticky;
  top: 0;
  z-index: 900;
  height: var(--lc-topbar-height);
  min-height: var(--lc-topbar-height);
  width: calc(100vw - var(--lc-sidebar-width));
  max-width: none;
  margin: 0 -15px 0 -19px;
  padding: 0.7rem 16px 0.7rem 50px;
  border-bottom: 1px solid var(--lc-border);
  background: rgba(255, 255, 255, 0.98);
  box-shadow: 0 1px 2px rgba(15, 31, 58, 0.04);
  backdrop-filter: blur(10px);
  box-sizing: border-box;
  overflow: hidden;
}}

.st-key-dashboard_topbar [data-testid="stHorizontalBlock"] {{
  min-height: 2.75rem;
  align-items: center;
}}

.st-key-toolbar_settings button {{
  min-width: 2.5rem;
  padding-right: 0.55rem;
  padding-left: 0.55rem;
}}

.st-key-toolbar_settings button p {{
  width: 0;
  overflow: hidden;
  font-size: 0;
}}

.st-key-dashboard_topbar [data-testid="stCaptionContainer"] {{
  margin: 0;
}}

.st-key-dashboard_topbar [data-testid="stPopoverButton"],
.st-key-toolbar_run_simulation button {{
  white-space: nowrap;
}}

.st-key-dashboard_topbar [data-testid="stCaptionContainer"] p {{
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}}

.lc-batch-id {{
  display: inline-flex;
  min-height: 2.25rem;
  max-width: 100%;
  align-items: center;
  padding: 0 0.75rem;
  overflow: hidden;
  border: 1px solid #cfdae8;
  border-radius: var(--lc-control-radius);
  color: var(--lc-text);
  background: #ffffff;
  font-size: 0.75rem;
  font-variant-numeric: tabular-nums;
  text-overflow: ellipsis;
  white-space: nowrap;
}}

.st-key-sidebar_brand {{
  min-height: 3.9rem;
  margin: -0.6rem -0.4rem 0.45rem;
  padding: 0.75rem 0.55rem 0.65rem;
  border-bottom: 1px solid rgba(148, 163, 184, 0.22);
}}

.st-key-sidebar_brand h2 {{
  margin: 0;
  color: #f8fbff !important;
  font-size: 1rem;
  line-height: 1.45;
  overflow-wrap: anywhere;
  text-wrap: balance;
  white-space: normal;
}}

.st-key-dashboard_nav [data-testid="stButton"] > button {{
  width: 100%;
  min-height: 2.45rem;
  justify-content: flex-start;
  border-color: transparent;
  color: #dbe8f8;
  background: transparent;
  font-size: 0.84rem;
  font-weight: 600;
}}

.st-key-dashboard_nav {{
  gap: 10px !important;
}}

.st-key-dashboard_nav [data-testid="stVerticalBlock"] {{
  gap: 2px !important;
}}

.st-key-dashboard_nav [data-testid="stExpander"] [data-testid="stButton"] > button {{
  min-height: 2.1rem;
  font-size: 0.79rem;
}}

.st-key-dashboard_nav [data-testid="stButton"] > button:hover {{
  border-color: rgba(112, 169, 255, 0.28);
  color: #ffffff;
  background: rgba(69, 137, 235, 0.14);
}}

.st-key-dashboard_nav [data-testid="stButton"] > button[kind="primary"] {{
  border-color: #2e6dd3;
  color: #ffffff;
  background: linear-gradient(90deg, #2458b8, #2d69d2);
  box-shadow: 0 5px 14px rgba(10, 55, 132, 0.24);
}}

.st-key-dashboard_nav [data-testid="stExpander"] {{
  border: 0;
  background: transparent;
}}

.st-key-dashboard_nav [data-testid="stExpander"] details summary {{
  min-height: 2.4rem;
  color: #dbe8f8;
  border-color: transparent !important;
  background: transparent !important;
  font-size: 0.84rem;
  font-weight: 600;
}}

.st-key-dashboard_nav [data-testid="stExpander"] details summary:hover {{
  background: rgba(69, 137, 235, 0.12) !important;
}}

.st-key-dashboard_nav [data-testid="stFileUploader"] {{
  padding: 0.35rem;
  border-radius: var(--lc-control-radius);
  background: rgba(255, 255, 255, 0.05);
}}

.st-key-sidebar_run_status,
.st-key-sidebar_protection_status {{
  margin-top: 0.85rem;
  border-color: rgba(148, 163, 184, 0.28) !important;
  background: rgba(15, 35, 62, 0.72);
}}

.st-key-sidebar_run_status {{
  position: static;
  width: auto !important;
  height: auto;
  min-height: 218px;
  margin: auto 0 0;
  padding: 0.75rem !important;
  gap: 0.25rem !important;
  overflow: visible;
}}

.st-key-sidebar_protection_status {{
  position: static;
  width: auto !important;
  height: auto;
  min-height: 82px;
  margin: 0.85rem 0 0;
  padding: 0.65rem !important;
  gap: 0.2rem !important;
  overflow: visible;
  border-color: rgba(248, 82, 82, 0.42) !important;
  background: rgba(105, 22, 37, 0.24);
}}

.st-key-sidebar_protection_status h5,
.st-key-sidebar_run_status h5 {{
  margin: 0;
  font-size: 0.82rem;
}}

.st-key-sidebar_protection_status [data-testid="stAlert"] {{
  min-height: 2rem;
  padding: 0.35rem 0.45rem;
  font-size: 0.76rem;
}}

.lc-sidebar-row {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
  padding: 0.22rem 0;
  color: #b9c8db;
  font-size: 0.75rem;
}}

.lc-sidebar-row strong {{
  overflow: hidden;
  color: #f8fbff;
  font-weight: 650;
  text-align: right;
  text-overflow: ellipsis;
  white-space: nowrap;
}}

.st-key-overview_middle,
.st-key-overview_bottom {{
  margin-top: 0.85rem;
}}

.st-key-overview_heading {{
  height: 31px;
  margin: 0.25rem 0 0.25rem;
  overflow: hidden;
}}

.st-key-overview_heading h2 {{
  margin: 0;
  color: var(--lc-text);
  font-size: 1.38rem;
  line-height: 1.35;
}}

.st-key-overview_middle [data-testid="stHorizontalBlock"] {{
  display: grid;
  grid-template-columns: minmax(0, 1.58fr) minmax(0, 1fr) minmax(0, 0.94fr);
  align-items: stretch;
  gap: 0.85rem;
}}

.st-key-overview_bottom [data-testid="stHorizontalBlock"] {{
  display: grid;
  grid-template-columns: minmax(0, 2.5fr) minmax(0, 1fr) minmax(0, 2.07fr);
  align-items: stretch;
  gap: 0.85rem;
}}

.st-key-overview_middle [data-testid="stColumn"],
.st-key-overview_bottom [data-testid="stColumn"] {{
  width: auto !important;
  min-width: 0 !important;
  flex: none !important;
}}

.st-key-overview_architecture,
.st-key-overview_key_status,
.st-key-overview_protection,
.st-key-overview_key_curve,
.st-key-overview_kpi,
.st-key-overview_refrigerant_loop {{
  min-width: 0;
  height: 100%;
  overflow: hidden;
  border-color: var(--lc-border) !important;
  border-radius: var(--lc-card-radius) !important;
  background: var(--lc-card-bg);
  box-shadow: var(--lc-card-shadow);
  min-height: 350px;
  gap: 0 !important;
}}

.st-key-overview_architecture h4,
.st-key-overview_key_status h4,
.st-key-overview_protection h4,
.st-key-overview_key_curve h4,
.st-key-overview_kpi h4,
.st-key-overview_refrigerant_loop h4 {{
  margin: -0.25rem -0.35rem 0.35rem;
  padding: 0.1rem 0.35rem 0.65rem;
  border-bottom: 1px solid var(--lc-border);
  color: var(--lc-text);
  font-size: 0.94rem;
}}

.st-key-overview_kpi [data-testid="stMetric"] {{
  padding: 0.1rem 0.3rem;
  border: 0;
  background: transparent;
}}

.st-key-overview_kpi [data-testid="stMetricLabel"] {{
  font-size: 0.71rem;
}}

.st-key-overview_kpi [data-testid="stMetricValue"] {{
  color: var(--lc-primary);
  font-size: 0.96rem;
}}

.st-key-overview_kpi [class*="st-key-overview_kpi_"] {{
  min-height: 3.15rem;
  padding: 0.2rem 0.35rem !important;
  gap: 0 !important;
  border-radius: var(--lc-control-radius) !important;
}}

.st-key-overview_protection [data-testid="stDivider"] {{
  height: 0.75rem;
  margin: 0;
}}

.st-key-overview_protection [class*="st-key-protection_row_"] {{
  min-height: 1.9rem;
  padding: 0.05rem 0;
  border-bottom: 1px solid #edf1f6;
}}

.st-key-overview_protection [class*="st-key-protection_row_"] {{
  grid-template-columns: minmax(0, 1fr) auto !important;
  gap: 0.35rem !important;
}}

.st-key-overview_protection [class*="st-key-protection_row_"] [data-testid="stCaptionContainer"] {{
  overflow: hidden;
  font-size: 0.74rem;
  text-overflow: ellipsis;
  white-space: nowrap;
}}

.st-key-overview_protection {{
  height: 350px;
}}

.lc-footer {{
  min-height: 60px;
  margin-top: 10px;
  position: relative;
  /* Streamlit gives the expanded sidebar a very high stacking index.  The
     product footer intentionally spans the complete viewport, so it must sit
     above the sidebar only in its own 60 px footer band. */
  z-index: 1000000;
  width: 100vw;
  margin-left: calc(0px - var(--lc-sidebar-width) - 19px);
  padding-right: 1.5rem;
  padding-left: 1.5rem;
  box-sizing: border-box;
}}

@media (min-width: 1281px) {{
  [data-testid="stMain"] {{
    position: relative;
    z-index: 1000000;
  }}

  .st-key-overview_middle {{
    position: relative;
    top: 16px;
  }}

  .st-key-overview_bottom {{
    position: relative;
    top: 11px;
  }}

  .lc-footer {{
    position: relative;
    inset: auto;
    width: 100vw;
    margin-top: 10px;
    margin-left: calc(0px - var(--lc-sidebar-width) - 19px);
  }}
}}

/*
 * Legacy route radios remain in the accessibility tree and can be reached by
 * keyboard/AppTest.  They are visually clipped instead of display:none, and
 * are temporarily restored when keyboard focus enters the container.
 */
.st-key-{COMPATIBILITY_RADIO_KEY} {{
  position: absolute !important;
  width: 1px !important;
  height: 1px !important;
  margin: -1px !important;
  padding: 0 !important;
  overflow: hidden !important;
  clip: rect(0, 0, 0, 0) !important;
  clip-path: inset(50%) !important;
  white-space: nowrap !important;
  border: 0 !important;
}}

.st-key-{COMPATIBILITY_RADIO_KEY}:focus-within {{
  position: fixed !important;
  top: 0.5rem !important;
  left: 0.5rem !important;
  z-index: 10000 !important;
  width: auto !important;
  height: auto !important;
  margin: 0 !important;
  padding: 0.5rem !important;
  overflow: visible !important;
  clip: auto !important;
  clip-path: none !important;
  white-space: normal !important;
  border: 2px solid var(--lc-focus) !important;
  border-radius: var(--lc-control-radius) !important;
  background: #ffffff !important;
}}

.st-key-dashboard_nav [data-testid="stWidgetLabel"] {{
  position: absolute;
  width: 1px;
  height: 1px;
  margin: -1px;
  padding: 0;
  overflow: hidden;
  clip: rect(0, 0, 0, 0);
  clip-path: inset(50%);
  white-space: nowrap;
  border: 0;
}}

@media (min-width: 1440px) {{
  [data-testid="stMainBlockContainer"] {{
    padding-right: 1.35rem;
    padding-left: 1.35rem;
  }}

  .lc-main-grid {{
    gap: 0.95rem;
  }}

  .lc-main-grid--secondary {{
    gap: 0.95rem;
  }}
}}

@media (max-width: 1366px) {{
  .st-key-analysis_two_panel [data-testid="stHorizontalBlock"] {{
    flex-direction: column;
  }}

  .st-key-analysis_two_panel [data-testid="stColumn"] {{
    width: 100% !important;
    min-width: 0 !important;
    flex: 1 1 100% !important;
  }}
}}

@media (min-width: 1025px) and (max-width: 1366px) {{
  .st-key-dashboard_topbar [data-testid="stHorizontalBlock"] {{
    display: grid;
    grid-template-columns:
      minmax(88px, 0.8fr)
      minmax(0, 1.6fr)
      minmax(120px, 1.1fr)
      minmax(116px, 1fr)
      minmax(116px, 1fr)
      42px;
    gap: 0.5rem;
  }}

  .st-key-dashboard_topbar [data-testid="stColumn"] {{
    width: auto !important;
    min-width: 0 !important;
    flex: none !important;
  }}
}}

@media (max-width: 1280px) {{
  .lc-overview-grid {{
    grid-template-columns: repeat(4, minmax(0, 1fr));
    height: auto;
    overflow: visible;
  }}

  .st-key-sidebar_run_status,
  .st-key-sidebar_protection_status {{
    position: static;
    width: auto !important;
    height: auto;
    min-height: 0;
    margin: 0.85rem 0 0;
    overflow: visible;
  }}

  .lc-overview-item {{
    border-bottom: 1px solid var(--lc-border);
  }}

  .lc-main-grid {{
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }}

  .lc-main-grid--secondary {{
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }}

  .st-key-overview_middle [data-testid="stHorizontalBlock"],
  .st-key-overview_bottom [data-testid="stHorizontalBlock"] {{
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }}

  .st-key-overview_middle [data-testid="stColumn"]:first-child,
  .st-key-overview_bottom [data-testid="stColumn"]:first-child {{
    grid-column: 1 / -1;
  }}

  .st-key-overview_middle [data-testid="stColumn"]:last-child,
  .st-key-overview_bottom [data-testid="stColumn"]:last-child {{
    grid-column: auto;
  }}
}}

@media (max-height: 860px) {{
  [data-testid="stSidebarContent"] {{
    overflow-y: auto;
    padding-bottom: 1rem !important;
  }}

  .st-key-sidebar_run_status,
  .st-key-sidebar_protection_status {{
    position: static;
    width: auto !important;
    height: auto;
    min-height: 0;
    margin: 0.85rem 0 0;
    overflow: visible;
  }}
}}

@media (max-width: 1024px) {{
  :root {{
    --lc-sidebar-width: 232px;
  }}

  .lc-overview-grid {{
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }}

  .lc-main-grid {{
    grid-template-columns: minmax(0, 1fr);
  }}

  .lc-main-grid--secondary {{
    grid-template-columns: minmax(0, 1fr);
  }}

  .lc-topbar {{
    align-items: flex-start;
    flex-direction: column;
  }}

  .lc-topbar__actions {{
    width: 100%;
    justify-content: flex-start;
  }}

  .st-key-dashboard_topbar [data-testid="stHorizontalBlock"] {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    height: auto;
  }}

  .st-key-dashboard_topbar {{
    width: 100%;
    height: auto;
    min-height: var(--lc-topbar-height);
    margin-right: 0;
    margin-left: 0;
    overflow: visible;
  }}

  .st-key-dashboard_topbar [data-testid="stColumn"] {{
    width: auto !important;
    min-width: 0 !important;
    flex: none !important;
  }}

  .st-key-result_unit_controls [data-testid="stHorizontalBlock"] {{
    flex-direction: column;
  }}

  .st-key-result_unit_controls [data-testid="stColumn"] {{
    width: 100% !important;
    min-width: 0 !important;
    flex: 1 1 100% !important;
  }}

  .lc-footer {{
    width: 100%;
    margin-left: 0;
  }}
}}

@media (max-width: 768px) {{
  html,
  body,
  [data-testid="stAppViewContainer"] {{
    width: 100%;
    max-width: 100%;
    min-width: 0;
    overflow-x: hidden;
  }}

  [data-testid="stSidebar"] {{
    width: min(88vw, 320px) !important;
    min-width: min(88vw, 320px) !important;
    max-width: min(88vw, 320px) !important;
    flex-basis: min(88vw, 320px) !important;
  }}

  [data-testid="stSidebar"] > div:first-child {{
    width: min(88vw, 320px) !important;
    min-width: min(88vw, 320px) !important;
    max-width: min(88vw, 320px) !important;
  }}

  [data-testid="stSidebar"][aria-expanded="false"] {{
    width: 300px !important;
    min-width: 300px !important;
    max-width: 300px !important;
    flex-basis: 300px !important;
    transform: translateX(-300px) !important;
  }}

  [data-testid="stSidebar"][aria-expanded="false"] > div:first-child {{
    width: 300px !important;
    min-width: 300px !important;
    max-width: 300px !important;
  }}

  [data-testid="stHeader"] {{
    display: block;
    min-height: 3.5rem;
    height: 3.5rem;
  }}

  [data-testid="stMainBlockContainer"] {{
    max-width: 100%;
    min-width: 0;
    padding: 0.75rem 0.65rem 4.5rem;
    overflow-x: hidden;
  }}

  .lc-overview-grid {{
    grid-template-columns: minmax(0, 1fr);
  }}

  .lc-main-grid {{
    grid-template-columns: minmax(0, 1fr);
  }}

  .lc-main-grid--secondary {{
    grid-template-columns: minmax(0, 1fr);
  }}

  .st-key-overview_middle [data-testid="stHorizontalBlock"],
  .st-key-overview_bottom [data-testid="stHorizontalBlock"] {{
    grid-template-columns: minmax(0, 1fr);
  }}

  .st-key-analysis_two_panel [data-testid="stHorizontalBlock"],
  .st-key-result_unit_controls [data-testid="stHorizontalBlock"] {{
    flex-direction: column;
  }}

  .st-key-analysis_two_panel [data-testid="stColumn"],
  .st-key-result_unit_controls [data-testid="stColumn"] {{
    width: 100% !important;
    min-width: 0 !important;
    flex: 1 1 100% !important;
  }}

  .st-key-overview_middle [data-testid="stColumn"]:last-child,
  .st-key-overview_bottom [data-testid="stColumn"]:last-child {{
    grid-column: auto;
  }}

  .lc-overview-item {{
    border-right: 0;
    border-bottom: 1px solid var(--lc-border);
  }}

  .lc-overview-item:last-child {{
    border-bottom: 0;
  }}

  .lc-card__body {{
    min-width: 0;
    padding: 0.75rem;
  }}

  .lc-topbar__actions {{
    display: grid;
    grid-template-columns: minmax(0, 1fr);
  }}

  [data-testid="stButton"] > button {{
    width: 100%;
    min-height: 2.75rem;
  }}

  [data-testid="stDownloadButton"] > button {{
    width: 100%;
    min-height: 2.75rem;
  }}

  [data-testid="stPlotlyChart"] {{
    max-width: 100%;
    min-width: 0;
    overflow-x: hidden;
  }}

  .lc-footer {{
    align-items: flex-start;
    flex-direction: column;
  }}

  .st-key-dashboard_topbar {{
    position: relative;
    width: calc(100% + 1.3rem);
    margin-right: -0.65rem;
    margin-left: -0.65rem;
    padding: 0.6rem 0.65rem;
  }}

  .st-key-dashboard_topbar [data-testid="stHorizontalBlock"] {{
    grid-template-columns: minmax(0, 1fr);
  }}

  .lc-footer {{
    top: 0;
    width: 100%;
    margin-left: 0;
  }}
}}
</style>"""


__all__ = ["COMPATIBILITY_RADIO_KEY", "DASHBOARD_CSS", "THEME_TOKENS"]
