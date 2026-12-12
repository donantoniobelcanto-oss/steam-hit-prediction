import base64
import datetime
import hashlib
import html
import io
import json
import math
import os
import re
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from train import (
    B_COL,
    P_COL,
    T_COL,
    W_COL,
    predict_batch,
    predict_single,
)

st.set_page_config(
    page_title="Steam Hit Prediction — Оценка потенциала релиза",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="collapsed",
)

MODEL_PATH = "model_bundle.joblib"
HERO_CANDIDATES = ["hero_banner.jpg", "hero_banner.png", "banner.jpg", "banner.png"]
EXPECTED_BUNDLE_VERSION = "pure_CPU_4m_v2"

FACTOR_LABELS = {
    W_COL: "Предзаказы (тыс. шт.)",
    T_COL: "Просмотры трейлера (тыс.)",
    P_COL: "Цена ($)",
    "Жанр": "Жанр",
    "Инди-игра": "Формат студии (инди)",
    "Размер команды": "Размер команды (чел.)",
    "Количество поддерживаемых языков": "Локализация (языки)",
    "Многопользовательский режим": "Мультиплеер",
    "Размер игры (ГБ)": "Объём игры (ГБ)",
    "Ранний доступ": "Ранний доступ",
    "Поддержка контроллеров": "Поддержка контроллеров",
    "Игровой движок": "Игровой движок",
    B_COL: "Бюджет издателя (тыс. $)",
}

MODEL_DISPLAY = {
    "LogReg": "LogReg (C=1.2 · вес 40%)",
    "SplineLogReg": "SplineLogReg (C=0.7 · вес 35%)",
    "CatBoost_d4": "CatBoost depth=4 (вес 13%)",
    "CatBoost_d1": "CatBoost depth=1 (вес 12%)",
}

STATE_SNAPSHOT_KEYS = [
    "genre", "engine", "indie", "team", "currency", "price_input",
    "multiplayer", "early_access", "controller", "langs", "size_gb",
    "na_wish", "na_trailer", "na_budget", "wishlists", "trailer_views", "budget",
]

STUDIO_SECTIONS = [
    ("factors", "Факторы и модели"),
    ("radar", "Радар и аналоги"),
    ("whatif", "Симулятор «Что, если»"),
    ("curves", "Кривые чувствительности"),
    ("ab", "Сравнение А/Б и история"),
]

# Единая строгая тёмная тема
THEME = {
    "a1": "#fb923c",
    "a2": "#f59e0b",
    "bg": "#090a0d",
    "surface": "rgba(18, 20, 26, 0.92)",
    "surface_solid": "#12141a",
    "input_bg": "#181b22",
    "btn_bg": "#181b22",
    "btn_hover": "#232731",
    "dropdown_bg": "#12141a",
    "dropdown_hover": "#20242d",
    "sel_opt_bg": "#2b1d12",
    "checkbox_bg": "#181b22",
    "checkbox_bd": "rgba(255, 255, 255, 0.28)",
    "check_mark": "#0b0c10",
    "tab_bg": "rgba(16, 18, 23, 0.94)",
    "tab_active": "linear-gradient(135deg, #fb923c, #f59e0b)",
    "tab_active_tx": "#0b0c10",
    "tab_inactive_tx": "#d4d4d8",
    "table_head": "#1a1d24",
    "table_row_alt": "rgba(14, 16, 20, 0.55)",
    "text": "#f4f4f6",
    "text_muted": "#a1a1aa",
    "border": "rgba(255, 255, 255, 0.10)",
    "track": "rgba(255, 255, 255, 0.11)",
    "zero": "#71717a",
    "thr": "#f4f4f6",
    "glow1": "rgba(251, 146, 60, 0.16)",
    "glow2": "rgba(245, 158, 11, 0.13)",
    "shadow": "0 8px 24px rgba(0, 0, 0, 0.42)",
    "shadow_hover": "0 12px 30px rgba(0, 0, 0, 0.54), 0 0 18px rgba(251, 146, 60, 0.16)",
    "green_bg": "rgba(16, 185, 129, 0.14)",
    "green_bd": "rgba(52, 211, 153, 0.38)",
    "green_tx": "#6ee7b7",
    "amber_bg": "rgba(245, 158, 11, 0.14)",
    "amber_bd": "rgba(251, 191, 36, 0.40)",
    "amber_tx": "#fde68a",
    "red_bg": "rgba(239, 68, 68, 0.14)",
    "red_bd": "rgba(248, 113, 113, 0.40)",
    "red_tx": "#fca5a5",
    "blue_bg": "rgba(251, 146, 60, 0.13)",
    "blue_bd": "rgba(251, 146, 60, 0.40)",
    "blue_tx": "#fed7aa",
    "grid_line": "rgba(255, 255, 255, 0.08)",
    "dot_stroke": "#f4f4f6",
}

def render_html(markup: str) -> None:
    """Рендерит HTML без риска превращения отступов в Markdown code-block."""
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def st_container_box(*, border: bool = True, key: str | None = None):
    """Совместимый st.container: добавляет .st-key-<key> в Streamlit 1.39+ с безопасным фолбеком."""
    if key:
        try:
            return st.container(border=border, key=key)
        except TypeError:
            pass
    return st.container(border=border)


@st.cache_data
def load_hero_image_data_uri() -> str:
    """Быстро читает баннер из папки проекта; пережимает через PIL только крупные изображения (>140 КБ)."""
    base_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "."
    for fname in HERO_CANDIDATES:
        for path in [fname, os.path.join(base_dir, fname)]:
            if os.path.isfile(path):
                ext = os.path.splitext(path)[1].lower().lstrip(".")
                mime = "image/png" if ext == "png" else "image/jpeg"
                fsize = os.path.getsize(path)
                if fsize <= 145_000:
                    with open(path, "rb") as f:
                        b64 = base64.b64encode(f.read()).decode("ascii")
                    return f"data:{mime};base64,{b64}"
                try:
                    from PIL import Image
                    with Image.open(path) as im:
                        im = im.convert("RGB")
                        im.thumbnail((1280, 640), Image.Resampling.BILINEAR)
                        buf = io.BytesIO()
                        im.save(buf, format="JPEG", quality=80, optimize=True)
                        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                    return f"data:image/jpeg;base64,{b64}"
                except Exception:
                    with open(path, "rb") as f:
                        b64 = base64.b64encode(f.read()).decode("ascii")
                    return f"data:{mime};base64,{b64}"
    return ""


@st.cache_data
def build_base_css() -> tuple[str, str]:
    """
    Возвращает статичный clean_css (без >, *, /*...*/) и статичный head_css.
    Фон #steam-bg-fx лежит на z-index: -1, родная геометрия #root / .stApp не трогается.
    """
    p = THEME
    a1, a2 = p["a1"], p["a2"]
    input_bg = p["input_bg"]

    clean_css = f"""
:root, .stApp {{
    color-scheme: dark;
    accent-color: {a1};
    --primary-color: {a1};
    --background-color: {p["bg"]};
    --secondary-background-color: {input_bg};
    --text-color: {p["text"]};
    --bg: {p["bg"]};
    --surface: {p["surface"]};
    --surface-solid: {p["surface_solid"]};
    --dropdown-bg: {p["dropdown_bg"]};
    --btn-bg: {p["btn_bg"]};
    --input-bg: {input_bg};
    --border: {p["border"]};
    --text: {p["text"]};
    --text-muted: {p["text_muted"]};
    --a1: {a1};
    --a2: {a2};
    --glow1: {p["glow1"]};
    --glow2: {p["glow2"]};
    --shadow: {p["shadow"]};
    --shadow-hover: {p["shadow_hover"]};
    --grid-line: {p["grid_line"]};
}}
html {{
    background-color: {p["bg"]} !important;
    color: {p["text"]} !important;
    font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, 'Helvetica Neue', Arial, sans-serif;
    font-size: 15px;
}}
body {{
    background: transparent !important;
    background-color: transparent !important;
    color: {p["text"]} !important;
    font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, 'Helvetica Neue', Arial, sans-serif;
    font-size: 15px;
}}
html, body, #root, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
    overflow-anchor: none !important;
}}
#root, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stMainBlockContainer"] {{
    background: transparent !important;
    background-color: transparent !important;
    color: {p["text"]} !important;
}}
#steam-bg-fx {{
    position: fixed;
    inset: 0;
    z-index: -1;
    pointer-events: none;
    overflow: hidden;
    contain: strict;
    transform: translateZ(0);
    background-color: {p["bg"]};
}}
.bg-grid {{
    position: absolute;
    inset: -60px;
    background-image:
        radial-gradient(rgba(255, 255, 255, 0.09) 1px, transparent 1px);
    background-size: 38px 38px;
    opacity: 0.28;
    animation: gridDrift 32s linear infinite;
}}
.bg-orb {{
    position: absolute;
    border-radius: 999px;
    will-change: transform;
}}
.bg-orb-1 {{
    width: 780px;
    height: 780px;
    left: -260px;
    top: -240px;
    background: radial-gradient(circle, rgba(251, 146, 60, 0.11) 0%, rgba(251, 146, 60, 0.04) 38%, transparent 70%);
    animation: orbFloat1 22s ease-in-out infinite alternate;
}}
.bg-orb-2 {{
    width: 760px;
    height: 760px;
    right: -250px;
    bottom: -220px;
    background: radial-gradient(circle, rgba(245, 158, 11, 0.09) 0%, rgba(245, 158, 11, 0.03) 38%, transparent 70%);
    animation: orbFloat2 26s ease-in-out infinite alternate;
}}
.bg-traces {{
    position: absolute;
    top: 0;
    bottom: 0;
    width: clamp(92px, 13.5vw, 215px);
    height: 100%;
    pointer-events: none;
    opacity: 0.78;
}}
.bg-traces-l {{
    left: 0;
}}
.bg-traces-r {{
    right: 0;
}}
.trace-base {{
    fill: none;
    stroke: rgba(251, 146, 60, 0.16);
    stroke-width: 1;
    vector-effect: non-scaling-stroke;
}}
.trace-base-dim {{
    fill: none;
    stroke: rgba(255, 255, 255, 0.08);
    stroke-width: 1;
    vector-effect: non-scaling-stroke;
}}
.trace-node {{
    fill: rgba(251, 146, 60, 0.38);
}}
.trace-pulse {{
    fill: none;
    stroke: {a1};
    stroke-width: 1.5;
    stroke-linecap: round;
    stroke-dasharray: 48 2752;
    stroke-dashoffset: 0;
    filter: drop-shadow(0 0 5px rgba(251, 146, 60, 0.58));
    animation: tracePulse var(--tdur, 18.5s) linear var(--tdel, 0s) infinite;
    will-change: stroke-dashoffset;
}}
.trace-pulse-alt {{
    stroke: {a2};
    stroke-dasharray: 42 2758;
    filter: drop-shadow(0 0 4px rgba(245, 158, 11, 0.48));
}}
@media (max-width: 1440px) {{
    .bg-traces {{
        opacity: 0.42;
    }}
}}
@media (max-width: 1180px) {{
    .bg-traces {{
        display: none;
    }}
}}
header[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stAppDeployButton"],
[data-testid="stDecoration"],
#MainMenu,
footer {{
    display: none !important;
    pointer-events: none !important;
    height: 0 !important;
}}
.block-container {{
    max-width: 1280px !important;
    padding-top: 1.1rem !important;
    padding-bottom: 3rem !important;
    margin: 0 auto !important;
}}
[data-stale="true"],
[data-testid="stAppViewContainer"] [data-stale="true"],
[data-testid="stElementContainer"][data-stale="true"],
[data-testid="stVerticalBlock"][data-stale="true"] {{
    opacity: 1 !important;
    filter: none !important;
    transition: none !important;
}}
[data-testid="stStatusWidget"] {{
    opacity: 0 !important;
    pointer-events: none !important;
}}
html body .stApp [data-testid="stNumberInputContainer"].steam-hold-active {{
    border-color: {a1} !important;
    box-shadow: 0 0 0 2px rgba(251, 146, 60, 0.35), 0 0 18px rgba(251, 146, 60, 0.28) !important;
}}
html body .stApp [data-testid="stNumberInput"] button.steam-hold-active {{
    background-color: rgba(251, 146, 60, 0.26) !important;
    color: #fff7ed !important;
}}
.gauge-tip {{
    transition: opacity 0.25s ease;
    pointer-events: none;
}}
label, .stMarkdown p, .stMarkdown li,
[data-testid="stCheckbox"] span, [data-testid="stCheckbox"] p,
[data-testid="stMetricValue"], [data-testid="stMetricValue"] div {{
    color: {p["text"]} !important;
}}
[data-testid="stWidgetLabel"] p {{
    color: #b4b8c4 !important;
    font-size: 0.80rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.01em !important;
}}
[data-testid="stWidgetLabel"] {{
    display: flex !important;
    align-items: center !important;
    justify-content: flex-start !important;
    gap: 0.42rem !important;
    margin-bottom: 0.24rem !important;
}}
[data-testid="stWidgetLabel"] div {{
    background: transparent !important;
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
}}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p,
[data-testid="stCaptionContainer"] {{
    color: {p["text_muted"]} !important;
}}
[data-testid="stMetric"] {{
    background-color: {p["surface"]} !important;
    border: 1px solid {p["border"]} !important;
    border-radius: 15px !important;
    padding: 0.95rem 1.15rem !important;
    box-shadow: {p["shadow"]} !important;
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease !important;
}}
[data-testid="stMetric"]:hover {{
    transform: translateY(-2px) !important;
    border-color: {a1} !important;
    box-shadow: {p["shadow_hover"]} !important;
}}
[data-testid="stMetricDelta"] {{
    background-color: {p["green_bg"]} !important;
    color: {p["green_tx"]} !important;
    border: 1px solid {p["green_bd"]} !important;
    border-radius: 999px !important;
    padding: 0.14rem 0.62rem !important;
    width: fit-content !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    margin-top: 0.3rem !important;
}}
[data-testid="stMetricDelta"] div,
[data-testid="stMetricDelta"] span {{
    color: {p["green_tx"]} !important;
    background: transparent !important;
}}
[data-testid="stMetricDelta"] svg {{
    fill: {p["green_tx"]} !important;
    color: {p["green_tx"]} !important;
}}
code {{
    background-color: {input_bg} !important;
    color: {a1} !important;
    padding: 0.14rem 0.44rem !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
}}
[data-testid="stVerticalBlockBorderWrapper"] {{
    background-color: {p["surface"]} !important;
    border: 1px solid {p["border"]} !important;
    border-radius: 18px !important;
    padding: 0.45rem 0.55rem !important;
    box-shadow: {p["shadow"]} !important;
}}
[data-testid="stExpander"] {{
    background-color: {p["surface"]} !important;
    border: 1px solid {p["border"]} !important;
    border-radius: 13px !important;
}}
[data-testid="stExpander"]:hover {{
    border-color: {a1} !important;
}}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p,
[data-testid="stExpander"] summary span {{
    background: transparent !important;
    color: {p["text_muted"]} !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
}}
[data-testid="stExpanderDetails"] {{
    background: transparent !important;
    color: {p["text"]} !important;
}}
[data-testid="stExpander"] svg {{
    fill: {p["text_muted"]} !important;
    color: {p["text_muted"]} !important;
}}
[data-testid="stWidgetLabel"] [data-testid="stTooltipIcon"],
[data-testid="stWidgetLabel"] [data-testid="stTooltipIcon"] [data-testid="stTooltipHoverTarget"],
[data-testid="stWidgetLabel"] [data-testid="stTooltipIcon"] div,
[data-testid="stWidgetLabel"] [data-testid="stTooltipIcon"] span,
[data-testid="stWidgetLabel"] [data-testid="stTooltipIcon"] button {{
    background: transparent !important;
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
    outline: none !important;
    padding: 0 !important;
    margin: 0 !important;
}}
[data-testid="stWidgetLabel"] [data-testid="stTooltipIcon"],
[data-testid="stWidgetLabel"] [data-testid="stTooltipIcon"] [data-testid="stTooltipHoverTarget"] {{
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    width: 18px !important;
    height: 18px !important;
    min-width: 18px !important;
    min-height: 18px !important;
    border-radius: 999px !important;
    line-height: 1 !important;
}}
[data-testid="stWidgetLabel"] [data-testid="stTooltipIcon"] svg {{
    width: 17px !important;
    height: 17px !important;
    display: block !important;
    background: transparent !important;
    overflow: visible !important;
    transition: transform 0.18s ease, filter 0.18s ease !important;
}}
[data-testid="stWidgetLabel"] [data-testid="stTooltipIcon"]:hover svg {{
    transform: scale(1.15) !important;
    filter: drop-shadow(0 0 6px rgba(251, 146, 60, 0.72)) !important;
}}
.stButton [data-testid="stTooltipHoverTarget"],
.stDownloadButton [data-testid="stTooltipHoverTarget"] {{
    width: 100% !important;
    display: block !important;
}}
html body [data-testid="stTooltipContent"],
html body div[data-baseweb="tooltip"],
html body div[data-baseweb="tooltip"] div {{
    background-color: {p["dropdown_bg"]} !important;
    color: {p["text"]} !important;
    border-color: {a1} !important;
    border-radius: 10px !important;
    font-size: 0.82rem !important;
}}
html body [data-testid="stTooltipContent"] p,
html body [data-testid="stTooltipContent"] span,
html body div[data-baseweb="tooltip"] p,
html body div[data-baseweb="tooltip"] span {{
    color: {p["text"]} !important;
}}
html body .stApp [data-testid="stSelectbox"] .react-aria-Group,
html body .stApp [data-testid="stSelectbox"] div[data-baseweb="select"],
html body .stApp .stSelectbox .react-aria-Group,
html body .stApp .stSelectbox div[data-baseweb="select"] {{
    background: linear-gradient(180deg, #1d212b 0%, #14171f 100%) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: 12px !important;
    overflow: hidden !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06), 0 2px 6px rgba(0, 0, 0, 0.24) !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease, background 0.2s ease !important;
}}
html body .stApp [data-testid="stSelectbox"] .react-aria-Group:hover,
html body .stApp [data-testid="stSelectbox"] div[data-baseweb="select"]:hover {{
    border-color: rgba(251, 146, 60, 0.68) !important;
    box-shadow: inset 3px 0 0 {a1}, inset 0 1px 0 rgba(255, 255, 255, 0.08), 0 0 12px {p["glow1"]} !important;
}}
html body .stApp [data-testid="stSelectbox"] .react-aria-Group:focus-within,
html body .stApp [data-testid="stSelectbox"] div[data-baseweb="select"]:focus-within {{
    border-color: {a1} !important;
    box-shadow: inset 3px 0 0 {a1}, 0 0 0 2px {p["glow1"]} !important;
}}
html body .stApp [data-testid="stSelectbox"] .react-aria-Group div,
html body .stApp [data-testid="stSelectbox"] div[data-baseweb="select"] div,
html body .stApp [data-testid="stSelectbox"] [role="combobox"],
html body .stApp [data-testid="stSelectbox"] input,
html body .stApp [data-testid="stSelectbox"] button {{
    background-color: transparent !important;
    color: {p["text"]} !important;
    -webkit-text-fill-color: {p["text"]} !important;
    caret-color: {a1} !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    border: none !important;
    box-shadow: none !important;
}}
html body .stApp [data-testid="stSelectbox"] svg {{
    fill: {p["text_muted"]} !important;
    color: {p["text_muted"]} !important;
    background-color: transparent !important;
    transition: color 0.18s ease, transform 0.18s ease !important;
}}
html body .stApp [data-testid="stSelectbox"] svg[data-chev-swapped="1"] {{
    fill: none !important;
    width: 16px !important;
    height: 16px !important;
}}
html body .stApp [data-testid="stSelectbox"]:hover svg[data-chev-swapped="1"] {{
    color: {a1} !important;
}}
html body .react-aria-Popover,
html body .react-aria-ListBox,
html body [role="listbox"],
html body div[data-baseweb="popover"],
html body div[data-baseweb="popover"] div,
html body ul[data-testid="stSelectboxVirtualDropdown"],
html body ul[data-testid="stSelectboxVirtualDropdown"] div {{
    background-color: {p["dropdown_bg"]} !important;
    color: {p["text"]} !important;
    -webkit-text-fill-color: {p["text"]} !important;
}}
html body .react-aria-Popover,
html body div[data-baseweb="popover"] {{
    border: 1px solid {p["border"]} !important;
    border-radius: 12px !important;
    box-shadow: {p["shadow"]} !important;
    overflow: hidden !important;
}}
html body [role="option"],
html body .react-aria-ListBoxItem,
html body div[data-baseweb="popover"] li,
html body ul[data-testid="stSelectboxVirtualDropdown"] li {{
    background-color: {p["dropdown_bg"]} !important;
    color: {p["text"]} !important;
    -webkit-text-fill-color: {p["text"]} !important;
    opacity: 1 !important;
    border-radius: 8px !important;
}}
html body [role="option"] div,
html body [role="option"] span,
html body .react-aria-ListBoxItem div,
html body .react-aria-ListBoxItem span,
html body div[data-baseweb="popover"] li div,
html body div[data-baseweb="popover"] li span {{
    background-color: transparent !important;
    color: {p["text"]} !important;
    -webkit-text-fill-color: {p["text"]} !important;
    opacity: 1 !important;
}}
html body [role="option"]:hover,
html body [role="option"][data-hovered="true"],
html body [role="option"][data-focused="true"],
html body .react-aria-ListBoxItem:hover,
html body .react-aria-ListBoxItem[data-focused="true"],
html body div[data-baseweb="popover"] li:hover {{
    background-color: {p["dropdown_hover"]} !important;
    color: {p["text"]} !important;
}}
html body [role="option"][aria-selected="true"],
html body [role="option"][data-selected="true"],
html body .react-aria-ListBoxItem[aria-selected="true"],
html body .react-aria-ListBoxItem[data-selected="true"],
html body div[data-baseweb="popover"] li[aria-selected="true"] {{
    background-color: {p["sel_opt_bg"]} !important;
    border-left: 3px solid {a1} !important;
    color: {a1} !important;
    font-weight: 700 !important;
}}
html body [role="option"][aria-selected="true"] div,
html body [role="option"][aria-selected="true"] span,
html body [role="option"][data-selected="true"] div,
html body [role="option"][data-selected="true"] span {{
    background-color: transparent !important;
    color: {a1} !important;
    -webkit-text-fill-color: {a1} !important;
    font-weight: 700 !important;
}}
html body .stApp [data-testid="stNumberInputContainer"] {{
    background: linear-gradient(180deg, #1c202a 0%, #14171f 100%) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: 12px !important;
    overflow: hidden !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05), 0 2px 6px rgba(0, 0, 0, 0.22) !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
}}
html body .stApp [data-testid="stNumberInputContainer"]:hover {{
    border-color: rgba(251, 146, 60, 0.68) !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.07), 0 0 12px {p["glow1"]} !important;
}}
html body .stApp [data-testid="stNumberInputContainer"]:focus-within {{
    border-color: {a1} !important;
    box-shadow: 0 0 0 2px {p["glow1"]} !important;
}}
html body .stApp [data-testid="stNumberInputContainer"] div,
html body .stApp [data-testid="stNumberInput"] div[data-baseweb="input"],
html body .stApp [data-testid="stNumberInput"] div[data-baseweb="base-input"] {{
    background-color: transparent !important;
    border-color: transparent !important;
    box-shadow: none !important;
}}
html body .stApp [data-testid="stNumberInput"] input {{
    background-color: transparent !important;
    color: {p["text"]} !important;
    -webkit-text-fill-color: {p["text"]} !important;
    caret-color: {a1} !important;
    font-weight: 600 !important;
    font-size: 0.90rem !important;
    font-variant-numeric: tabular-nums !important;
}}
html body .stApp [data-testid="stNumberInput"] input:disabled {{
    background-color: transparent !important;
    opacity: 0.42 !important;
}}
html body .stApp [data-testid="stTextInput"] div[data-baseweb="input"],
html body .stApp [data-testid="stTextInput"] div[data-baseweb="base-input"] {{
    background: linear-gradient(180deg, #1c202a 0%, #14171f 100%) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: 12px !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05), 0 2px 6px rgba(0, 0, 0, 0.22) !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
}}
html body .stApp [data-testid="stTextInput"] div[data-baseweb="base-input"] {{
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}}
html body .stApp [data-testid="stTextInput"] div[data-baseweb="input"]:hover {{
    border-color: rgba(251, 146, 60, 0.68) !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.07), 0 0 12px {p["glow1"]} !important;
}}
html body .stApp [data-testid="stTextInput"] div[data-baseweb="input"]:focus-within {{
    border-color: {a1} !important;
    box-shadow: 0 0 0 2px {p["glow1"]} !important;
}}
html body .stApp [data-testid="stTextInput"] input {{
    background-color: transparent !important;
    color: {p["text"]} !important;
    -webkit-text-fill-color: {p["text"]} !important;
    caret-color: {a1} !important;
    font-weight: 500 !important;
    font-size: 0.88rem !important;
}}
html body .stApp [data-testid="stTextInput"] input::placeholder {{
    color: {p["text_muted"]} !important;
    -webkit-text-fill-color: {p["text_muted"]} !important;
    opacity: 0.72 !important;
}}
html body .stApp [data-testid="stNumberInput"] button,
html body .stApp [data-testid="stNumberInputStepDown"],
html body .stApp [data-testid="stNumberInputStepUp"] {{
    background-color: rgba(255, 255, 255, 0.025) !important;
    color: #b4b8c4 !important;
    border: none !important;
    border-left: 1px solid rgba(255, 255, 255, 0.06) !important;
    border-radius: 0 !important;
    transition: background-color 0.16s ease, color 0.16s ease !important;
}}
html body .stApp [data-testid="stNumberInput"] button:disabled {{
    background-color: transparent !important;
    opacity: 0.36 !important;
}}
html body .stApp [data-testid="stNumberInput"] button:hover,
html body .stApp [data-testid="stNumberInputStepDown"]:hover,
html body .stApp [data-testid="stNumberInputStepUp"]:hover {{
    background-color: rgba(251, 146, 60, 0.16) !important;
    color: {a1} !important;
}}
html body .stApp [data-testid="stNumberInput"] button svg {{
    fill: currentColor !important;
    color: currentColor !important;
}}
html body .stApp [data-testid="stCheckbox"] label,
html body .stApp label[data-baseweb="checkbox"] {{
    background-color: transparent !important;
}}
html body .stApp [data-testid="stCheckbox"] label span:first-of-type,
html body .stApp label[data-baseweb="checkbox"] span:first-of-type {{
    background-color: {p["checkbox_bg"]} !important;
    border: 1.5px solid {p["checkbox_bd"]} !important;
    border-radius: 6px !important;
    transition: background-color 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease !important;
}}
html body .stApp [data-testid="stCheckbox"] label:hover span:first-of-type,
html body .stApp label[data-baseweb="checkbox"]:hover span:first-of-type {{
    border-color: {a1} !important;
    box-shadow: 0 0 8px {p["glow1"]} !important;
}}
html body .stApp [data-testid="stCheckbox"] label:has(input:checked) span:first-of-type,
html body .stApp label[data-baseweb="checkbox"]:has(input:checked) span:first-of-type {{
    background-color: {a1} !important;
    border-color: {a1} !important;
    box-shadow: 0 0 10px {p["glow1"]} !important;
}}
html body .stApp [data-testid="stCheckbox"] label:has(input:focus) span:first-of-type,
html body .stApp label[data-baseweb="checkbox"]:has(input:focus) span:first-of-type {{
    box-shadow: 0 0 0 3px {p["glow1"]} !important;
}}
html body .stApp [data-testid="stCheckbox"] label:has(input:checked) span:first-of-type svg,
html body .stApp label[data-baseweb="checkbox"]:has(input:checked) span:first-of-type svg {{
    fill: {p["check_mark"]} !important;
    color: {p["check_mark"]} !important;
}}
html body .stApp [data-testid="stRadio"] [role="radiogroup"] {{
    display: grid !important;
    grid-template-columns: repeat(3, minmax(0, 1fr)) !important;
    gap: 0.24rem !important;
    padding: 0.24rem !important;
    background: linear-gradient(180deg, #13161d 0%, #171b24 100%) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: 12px !important;
    box-shadow: inset 0 1px 2px rgba(0, 0, 0, 0.45) !important;
    width: 100% !important;
    min-height: 40px !important;
    align-items: stretch !important;
}}
html body .stApp [data-testid="stRadio"] [role="radiogroup"] label {{
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    margin: 0 !important;
    padding: 0.34rem 0.3rem !important;
    border-radius: 9px !important;
    border: 1px solid transparent !important;
    background: transparent !important;
    cursor: pointer !important;
    transition: background 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease !important;
}}
html body .stApp [data-testid="stRadio"] [role="radiogroup"] label:hover {{
    background: rgba(251, 146, 60, 0.11) !important;
    border-color: rgba(251, 146, 60, 0.28) !important;
}}
html body .stApp [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {{
    background: {p["tab_active"]} !important;
    border-color: rgba(255, 255, 255, 0.24) !important;
    box-shadow: 0 3px 12px rgba(251, 146, 60, 0.34) !important;
}}
html body .stApp [data-testid="stRadio"] [role="radiogroup"] label p,
html body .stApp [data-testid="stRadio"] [role="radiogroup"] label span {{
    color: #d4d4d8 !important;
    font-size: 0.81rem !important;
    font-weight: 600 !important;
    margin: 0 !important;
    white-space: nowrap !important;
}}
html body .stApp [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) p,
html body .stApp [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) span {{
    color: {p["tab_active_tx"]} !important;
    font-weight: 700 !important;
}}
[data-testid="stElementContainer"]:has(.feat-cards-anchor) {{
    display: none !important;
    height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
}}
.st-key-feat_cards,
[data-testid="stVerticalBlockBorderWrapper"]:has(.feat-cards-anchor) {{
    background: transparent !important;
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin: 0.35rem 0 0.1rem 0 !important;
}}
html body .stApp .st-key-feat_cards [data-testid="stCheckbox"],
html body .stApp [data-testid="stVerticalBlockBorderWrapper"]:has(.feat-cards-anchor) [data-testid="stCheckbox"] {{
    margin-bottom: 0.12rem !important;
}}
html body .stApp .st-key-feat_cards [data-testid="stCheckbox"] label,
html body .stApp [data-testid="stVerticalBlockBorderWrapper"]:has(.feat-cards-anchor) [data-testid="stCheckbox"] label {{
    width: 100% !important;
    min-height: 42px !important;
    padding: 0.46rem 0.72rem !important;
    border-radius: 12px !important;
    background: linear-gradient(180deg, #1b1f28 0%, #14171f 100%) !important;
    border: 1px solid rgba(255, 255, 255, 0.10) !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05) !important;
    display: flex !important;
    align-items: center !important;
    gap: 0.52rem !important;
    cursor: pointer !important;
    transition: border-color 0.18s ease, background 0.18s ease, box-shadow 0.18s ease, transform 0.15s ease !important;
}}
html body .stApp .st-key-feat_cards [data-testid="stCheckbox"] label:hover,
html body .stApp [data-testid="stVerticalBlockBorderWrapper"]:has(.feat-cards-anchor) [data-testid="stCheckbox"] label:hover {{
    border-color: rgba(251, 146, 60, 0.55) !important;
    background: linear-gradient(180deg, #212632 0%, #171b24 100%) !important;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.32), 0 0 10px rgba(251, 146, 60, 0.12) !important;
    transform: translateY(-1px) !important;
}}
html body .stApp .st-key-feat_cards [data-testid="stCheckbox"] label:has(input:checked),
html body .stApp [data-testid="stVerticalBlockBorderWrapper"]:has(.feat-cards-anchor) [data-testid="stCheckbox"] label:has(input:checked) {{
    background: linear-gradient(135deg, rgba(251, 146, 60, 0.16) 0%, rgba(245, 158, 11, 0.06) 100%) !important;
    border-color: rgba(251, 146, 60, 0.58) !important;
    box-shadow: inset 0 1px 0 rgba(255, 215, 170, 0.14), 0 0 14px rgba(251, 146, 60, 0.14) !important;
}}
html body .stApp .st-key-feat_cards [data-testid="stCheckbox"] label p,
html body .stApp [data-testid="stVerticalBlockBorderWrapper"]:has(.feat-cards-anchor) [data-testid="stCheckbox"] label p {{
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    color: #d4d4d8 !important;
    line-height: 1.22 !important;
}}
html body .stApp .st-key-feat_cards [data-testid="stCheckbox"] label:has(input:checked) p,
html body .stApp [data-testid="stVerticalBlockBorderWrapper"]:has(.feat-cards-anchor) [data-testid="stCheckbox"] label:has(input:checked) p {{
    color: #fff7ed !important;
}}
.form-telemetry-divider {{
    display: flex;
    align-items: center;
    gap: 0.55rem;
    margin: 0.85rem 0 0.85rem 0;
    height: 10px;
}}
.ftd-node {{
    width: 5px;
    height: 5px;
    transform: rotate(45deg);
    background: #12141a;
    border: 1px solid rgba(251, 146, 60, 0.78);
    box-shadow: 0 0 6px rgba(251, 146, 60, 0.42);
    flex-shrink: 0;
    display: block;
}}
.ftd-line {{
    flex: 1;
    height: 1px;
    display: block;
    background: linear-gradient(90deg, rgba(251, 146, 60, 0.42) 0%, rgba(255, 255, 255, 0.09) 48%, transparent 100%);
}}
html body .stApp [data-testid="stFileUploaderDropzone"] {{
    background-color: {p["surface"]} !important;
    border: 1.5px dashed {a1} !important;
    border-radius: 14px !important;
    color: {p["text"]} !important;
    padding: 1rem 1.25rem !important;
}}
html body .stApp [data-testid="stFileUploaderDropzone"] div {{
    background-color: transparent !important;
}}
html body .stApp [data-testid="stFileUploaderDropzone"] span,
html body .stApp [data-testid="stFileUploaderDropzone"] p {{
    color: {p["text"]} !important;
}}
html body .stApp [data-testid="stFileUploaderDropzone"] small {{
    color: {p["text_muted"]} !important;
}}
html body .stApp [data-testid="stFileUploaderDropzone"] svg {{
    fill: {a1} !important;
    color: {a1} !important;
}}
html body .stApp [data-testid="stFileUploader"] button {{
    background-color: {p["btn_bg"]} !important;
    color: {p["text"]} !important;
    border: 1px solid {p["border"]} !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 0.42rem 0.95rem !important;
}}
html body .stApp [data-testid="stFileUploader"] button:hover {{
    border-color: {a1} !important;
    background-color: {p["btn_hover"]} !important;
}}
html body .stApp [data-testid="stFileUploaderFile"] div,
html body .stApp [data-testid="stFileUploaderFile"] span {{
    color: {p["text"]} !important;
}}
hr {{
    border-color: {p["border"]} !important;
    margin: 1rem 0 !important;
}}
.topbar-label {{
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: {p["text_muted"]};
    display: flex;
    align-items: center;
    gap: 0.5rem;
    padding-top: 0.48rem;
}}
.live-dot {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: {a1};
    box-shadow: 0 0 10px {a1};
    animation: pulseDot 2s infinite ease-in-out;
    display: inline-block;
}}
.hero-banner {{
    position: relative;
    border-radius: 22px;
    overflow: hidden;
    border: 1px solid rgba(255, 255, 255, 0.14);
    padding: 1.9rem 2.25rem;
    margin-top: 0.25rem;
    margin-bottom: 1.55rem !important;
    background-size: 108% auto;
    background-position: var(--hbx, 85%) var(--hby, 50%);
    box-shadow: 0 16px 38px rgba(0, 0, 0, 0.44), 0 0 24px {p["glow1"]};
    transition: background-position 0.35s ease-out, border-color 0.25s ease, box-shadow 0.25s ease;
}}
.hero-banner:hover {{
    border-color: rgba(251, 146, 60, 0.38);
    box-shadow: 0 18px 42px rgba(0, 0, 0, 0.52), 0 0 30px rgba(251, 146, 60, 0.22);
}}
.hero-banner::after {{
    content: "";
    position: absolute;
    inset: 0;
    background: radial-gradient(420px circle at var(--hx, -500px) var(--hy, -500px), rgba(251, 146, 60, 0.18), rgba(245, 158, 11, 0.06) 45%, transparent 72%);
    pointer-events: none;
    z-index: 1;
}}
.hero-overlay {{
    position: absolute;
    inset: 0;
    background: linear-gradient(95deg, rgba(9, 10, 13, 0.94) 0%, rgba(14, 16, 21, 0.76) 46%, rgba(14, 16, 21, 0.16) 100%);
    pointer-events: none;
    z-index: 1;
}}
.hero-telemetry-svg {{
    position: absolute;
    top: 0;
    right: 0;
    width: 54%;
    height: 100%;
    pointer-events: none;
    z-index: 1;
    opacity: 0.68;
}}
.hero-trace-base {{
    fill: none;
    stroke: rgba(251, 146, 60, 0.21);
    stroke-width: 1;
    vector-effect: non-scaling-stroke;
}}
.hero-trace-soft {{
    fill: none;
    stroke: rgba(255, 255, 255, 0.09);
    stroke-width: 1;
    vector-effect: non-scaling-stroke;
}}
.hero-trace-pulse {{
    fill: none;
    stroke: {a1};
    stroke-width: 1.45;
    stroke-linecap: round;
    stroke-dasharray: 46 2154;
    filter: drop-shadow(0 0 5px rgba(251, 146, 60, 0.68));
    animation: heroTraceRun 16.5s linear -3.5s infinite;
}}
.hero-trace-node {{
    fill: #0d0f14;
    stroke: rgba(251, 146, 60, 0.55);
    stroke-width: 1.2;
}}
.hero-trace-dot {{
    fill: {a1};
    opacity: 0.72;
}}
@media (max-width: 820px) {{
    .hero-telemetry-svg {{
        display: none;
    }}
}}
.hero-content {{
    position: relative;
    z-index: 2;
    max-width: 680px;
    transform: translate3d(var(--htx, 0px), var(--hty, 0px), 0);
    transition: transform 0.28s ease-out;
    will-change: transform;
}}
.hero-badge {{
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.3rem 0.85rem;
    border-radius: 999px;
    background: rgba(18, 20, 26, 0.82);
    border: 1px solid rgba(255, 255, 255, 0.16);
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #e4e4e7;
    margin-bottom: 0.75rem;
}}
.hero-title {{
    font-size: 2.15rem;
    font-weight: 700;
    line-height: 1.15;
    letter-spacing: -0.025em;
    color: #f4f4f6;
    margin: 0 0 0.55rem 0;
}}
.hero-title span {{
    background: linear-gradient(100deg, {a1} 0%, #fdba74 26%, #fff7ed 46%, {a2} 68%, {a1} 100%);
    background-size: 230% 100%;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: titleSheen 6s ease-in-out infinite;
}}
.hero-subtitle {{
    font-size: 0.95rem;
    color: #d4d4d8;
    line-height: 1.5;
    margin: 0 0 1.1rem 0;
}}
.hero-pills {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.6rem;
}}
.hero-pill {{
    background: rgba(18, 20, 26, 0.80);
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 11px;
    padding: 0.38rem 0.82rem;
    font-size: 0.80rem;
    color: #d4d4d8;
}}
.hero-pill b {{
    color: #f4f4f6;
    font-variant-numeric: tabular-nums;
}}
[data-testid="stTabs"] {{
    margin-top: 0.4rem !important;
    position: relative !important;
    z-index: 3 !important;
}}
[data-testid="stTabs"]::before {{
    content: "";
    position: absolute;
    top: 1.85rem;
    left: 0;
    right: 0;
    height: 1px;
    background: linear-gradient(90deg, rgba(251, 146, 60, 0.36) 0%, rgba(251, 146, 60, 0.24) 46%, rgba(255, 255, 255, 0.08) 76%, transparent 100%);
    pointer-events: none;
    z-index: 0;
}}
[data-testid="stTabs"] [role="tablist"],
.stTabs [data-baseweb="tab-list"] {{
    position: relative !important;
    z-index: 2 !important;
    gap: 0.45rem !important;
    background-color: {p["tab_bg"]} !important;
    padding: 0.38rem !important;
    border-radius: 16px !important;
    border: 1px solid {p["border"]} !important;
    border-bottom: 1px solid {p["border"]} !important;
    width: fit-content !important;
    margin-top: 0.2rem !important;
    margin-bottom: 1.4rem !important;
    box-shadow: {p["shadow"]} !important;
}}
.steam-tab-pill {{
    position: absolute;
    top: 0;
    left: 0;
    border-radius: 12px;
    background: {p["tab_active"]};
    border: 1px solid rgba(255, 255, 255, 0.22);
    box-shadow: 0 5px 18px rgba(251, 146, 60, 0.32);
    pointer-events: none;
    z-index: 0;
    transition: transform 0.36s cubic-bezier(0.22, 1.15, 0.36, 1), width 0.36s cubic-bezier(0.22, 1.15, 0.36, 1), height 0.25s ease, opacity 0.2s ease;
    will-change: transform;
}}
[data-testid="stTabs"] [role="tablist"].has-slide-pill [role="tab"] {{
    position: relative !important;
    z-index: 1 !important;
}}
[data-testid="stTabs"] [role="tablist"].has-slide-pill [role="tab"][aria-selected="true"] {{
    background: transparent !important;
    border-color: transparent !important;
    box-shadow: none !important;
}}
[data-testid="stTabs"] [role="tab"],
.stTabs button[data-baseweb="tab"] {{
    height: 2.55rem !important;
    padding: 0 1.3rem !important;
    border-radius: 12px !important;
    font-size: 0.91rem !important;
    font-weight: 600 !important;
    color: {p["tab_inactive_tx"]} !important;
    border: 1px solid transparent !important;
    border-bottom: none !important;
    background: transparent !important;
    box-shadow: none !important;
    transition: background-color 0.2s ease, transform 0.2s ease !important;
}}
[data-testid="stTabs"] [role="tab"] p,
[data-testid="stTabs"] [role="tab"] span,
.stTabs button[data-baseweb="tab"] p,
.stTabs button[data-baseweb="tab"] span {{
    color: {p["tab_inactive_tx"]} !important;
    font-weight: 600 !important;
}}
[data-testid="stTabs"] [role="tab"]:hover,
.stTabs button[data-baseweb="tab"]:hover {{
    background-color: {p["glow1"]} !important;
    border-color: {p["border"]} !important;
}}
[data-testid="stTabs"] [role="tab"][aria-selected="true"],
.stTabs button[data-baseweb="tab"][aria-selected="true"] {{
    background: {p["tab_active"]} !important;
    color: {p["tab_active_tx"]} !important;
    border: 1px solid rgba(255, 255, 255, 0.22) !important;
    border-bottom: none !important;
    border-radius: 12px !important;
    box-shadow: 0 5px 16px {p["glow1"]} !important;
}}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] p,
[data-testid="stTabs"] [role="tab"][aria-selected="true"] span,
.stTabs button[data-baseweb="tab"][aria-selected="true"] p,
.stTabs button[data-baseweb="tab"][aria-selected="true"] span {{
    color: {p["tab_active_tx"]} !important;
    font-weight: 700 !important;
}}
[data-testid="stTabs"] [role="tab"]::after,
[data-testid="stTabs"] [role="tab"]::before,
[data-testid="stTabs"] [role="tablist"]::after,
[data-testid="stTabs"] [role="tablist"]::before,
[data-testid="stTabs"] .react-aria-SelectionIndicator,
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {{
    display: none !important;
    opacity: 0 !important;
    height: 0 !important;
    background: transparent !important;
    border: none !important;
}}
html body .stApp .stButton button,
html body .stApp .stDownloadButton button,
html body .stApp [data-testid="stBaseButton-secondary"],
html body .stApp [data-testid="baseButton-secondary"] {{
    position: relative !important;
    overflow: hidden !important;
    width: 100%;
    border-radius: 12px !important;
    border: 1px solid {p["border"]} !important;
    background: {p["btn_bg"]} !important;
    background-color: {p["btn_bg"]} !important;
    color: {p["text"]} !important;
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    padding: 0.55rem 0.85rem !important;
    box-shadow: {p["shadow"]} !important;
    transition: transform 0.18s ease, border-color 0.18s ease, background-color 0.18s ease, box-shadow 0.18s ease !important;
}}
html body .stApp .stButton button p,
html body .stApp .stButton button span,
html body .stApp .stDownloadButton button p,
html body .stApp .stDownloadButton button span {{
    color: {p["text"]} !important;
}}
html body .stApp .stButton button:hover:not(:disabled),
html body .stApp .stDownloadButton button:hover:not(:disabled) {{
    border-color: {a1} !important;
    background: {p["btn_hover"]} !important;
    background-color: {p["btn_hover"]} !important;
    transform: translateY(-2px) !important;
    box-shadow: {p["shadow_hover"]} !important;
}}
html body .stApp .stButton button:disabled,
html body .stApp .stDownloadButton button:disabled {{
    opacity: 0.38 !important;
    cursor: not-allowed !important;
    filter: grayscale(0.45) !important;
    border-color: rgba(255, 255, 255, 0.08) !important;
    background: rgba(18, 20, 26, 0.65) !important;
    background-color: rgba(18, 20, 26, 0.65) !important;
    box-shadow: none !important;
    transform: none !important;
}}
html body .stApp .stButton button:disabled p,
html body .stApp .stButton button:disabled span {{
    color: {p["text_muted"]} !important;
}}
html body .stApp .stButton button[kind="primary"],
html body .stApp [data-testid="stBaseButton-primary"],
html body .stApp [data-testid="baseButton-primary"] {{
    background: {p["tab_active"]} !important;
    border: 1px solid rgba(255, 255, 255, 0.24) !important;
    color: {p["tab_active_tx"]} !important;
    box-shadow: 0 5px 16px {p["glow1"]} !important;
}}
html body .stApp .stButton button[kind="primary"] p,
html body .stApp .stButton button[kind="primary"] span,
html body .stApp [data-testid="stBaseButton-primary"] p,
html body .stApp [data-testid="stBaseButton-primary"] span,
html body .stApp [data-testid="baseButton-primary"] p,
html body .stApp [data-testid="baseButton-primary"] span {{
    color: {p["tab_active_tx"]} !important;
}}
html body .stApp .stButton button[kind="primary"]:hover,
html body .stApp [data-testid="stBaseButton-primary"]:hover,
html body .stApp [data-testid="baseButton-primary"]:hover {{
    background: {p["tab_active"]} !important;
    color: {p["tab_active_tx"]} !important;
    filter: brightness(1.06);
    transform: translateY(-2px) !important;
}}
html body .stApp .stButton button:active,
html body .stApp .stDownloadButton button:active {{
    transform: scale(0.97) !important;
}}
html body .stApp .stButton button[kind="primary"]::after,
html body .stApp [data-testid="stBaseButton-primary"]::after {{
    content: "";
    position: absolute;
    inset: 0;
    background: linear-gradient(110deg, transparent 22%, rgba(255, 255, 255, 0.28) 50%, transparent 78%);
    transform: translateX(-130%);
    animation: btnSheen 0.72s cubic-bezier(0.22, 1, 0.36, 1) both;
    pointer-events: none;
}}
.steam-ripple {{
    position: absolute;
    border-radius: 999px;
    background: radial-gradient(circle, rgba(255, 255, 255, 0.55) 0%, rgba(251, 146, 60, 0.45) 45%, transparent 72%);
    transform: scale(0);
    opacity: 0.9;
    pointer-events: none;
    animation: steamRipple 0.56s cubic-bezier(0.16, 1, 0.3, 1) forwards;
    z-index: 4;
}}
#steam-svg-tip {{
    position: fixed;
    top: 0;
    left: 0;
    z-index: 99999;
    pointer-events: none;
    padding: 0.42rem 0.72rem;
    border-radius: 10px;
    background: rgba(14, 16, 21, 0.95);
    border: 1px solid rgba(251, 146, 60, 0.55);
    box-shadow: 0 10px 26px rgba(0, 0, 0, 0.55), 0 0 14px rgba(251, 146, 60, 0.24);
    color: {p["text"]};
    font-size: 0.80rem;
    font-weight: 600;
    line-height: 1.35;
    white-space: nowrap;
    opacity: 0;
    transform: translate3d(-9999px, -9999px, 0) scale(0.95);
    transition: opacity 0.14s ease, transform 0.10s ease-out;
}}
#steam-svg-tip.show {{
    opacity: 1;
}}
.curve-svg circle, .radar-svg circle {{
    transition: r 0.16s ease, filter 0.16s ease;
    cursor: pointer;
}}
.curve-svg circle:hover, .radar-svg circle:hover {{
    filter: drop-shadow(0 0 8px rgba(251, 146, 60, 0.9));
}}
.panel-card {{
    position: relative;
    contain: layout style;
    background-color: {p["surface"]};
    background-image: radial-gradient(360px circle at var(--mx, -400px) var(--my, -400px), rgba(251, 146, 60, 0.08), transparent 65%);
    border: 1px solid {p["border"]};
    border-radius: 18px;
    padding: 1.5rem 1.65rem;
    margin-bottom: 1.1rem;
    box-shadow: {p["shadow"]};
    transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
}}
.panel-card::before {{
    content: "";
    position: absolute;
    top: 0;
    left: 20px;
    right: 20px;
    height: 2px;
    background: linear-gradient(90deg, transparent, {a1}, {a2}, transparent);
    opacity: 0.58;
    border-radius: 999px;
}}
.panel-card:hover {{
    transform: translateY(-2px);
    border-color: {a1};
    box-shadow: {p["shadow_hover"]};
}}
.hud-result-card {{
    position: relative;
    overflow: hidden;
    contain: layout style;
    background-color: #13161d;
    background-image:
        radial-gradient(320px circle at 18% 22%, var(--zone-glow, rgba(251, 146, 60, 0.16)), transparent 72%),
        radial-gradient(360px circle at var(--mx, -400px) var(--my, -400px), rgba(251, 146, 60, 0.08), transparent 65%);
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 18px;
    padding: 1.55rem 1.7rem 1.45rem 1.7rem;
    margin-bottom: 0;
    box-shadow: 0 14px 36px rgba(0, 0, 0, 0.52), 0 0 32px var(--zone-glow, rgba(251, 146, 60, 0.14));
    transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
}}
.hud-result-card:hover {{
    transform: translateY(-2px);
    border-color: var(--zone-color, {a1});
    box-shadow: {p["shadow_hover"]}, 0 0 32px var(--zone-glow, rgba(251, 146, 60, 0.18));
}}
.hud-top-sweep {{
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 2.5px;
    background: linear-gradient(90deg, transparent 0%, var(--zone-color, {a1}) 48%, {a2} 65%, transparent 100%);
    opacity: 0.85;
    animation: hudTopSweep 0.78s cubic-bezier(0.22, 1, 0.36, 1) both;
}}
.hud-corner {{
    position: absolute;
    width: 14px;
    height: 14px;
    pointer-events: none;
    border-color: var(--zone-color, {a1});
    opacity: 0.75;
}}
.hud-c-tl {{ top: 8px; left: 8px; border-top: 2px solid; border-left: 2px solid; border-top-left-radius: 5px; }}
.hud-c-tr {{ top: 8px; right: 8px; border-top: 2px solid; border-right: 2px solid; border-top-right-radius: 5px; }}
.hud-c-bl {{ bottom: 8px; left: 8px; border-bottom: 2px solid; border-left: 2px solid; border-bottom-left-radius: 5px; }}
.hud-c-br {{ bottom: 8px; right: 8px; border-bottom: 2px solid; border-right: 2px solid; border-bottom-right-radius: 5px; }}
.hud-head-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    flex-wrap: wrap;
    margin-bottom: 0.95rem;
}}
.panel-label {{
    font-size: 0.76rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: {a1};
    margin-bottom: 0.85rem;
}}
.score-hero {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1.35rem;
    margin-bottom: 1.1rem;
}}
.gauge-wrap {{
    position: relative;
    width: 196px;
    height: 196px;
    flex-shrink: 0;
}}
.gauge-svg {{
    width: 196px;
    height: 196px;
    overflow: visible;
}}
.gauge-ring-rot {{
    transform-origin: 80px 80px;
    transform: rotate(-90deg);
}}
.gauge-outer-dash {{
    fill: none;
    stroke: rgba(255, 255, 255, 0.16);
    stroke-width: 1.4;
    stroke-dasharray: 3 5;
}}
.gauge-inner-ring {{
    fill: none;
    stroke: rgba(255, 255, 255, 0.14);
    stroke-width: 1;
}}
.gauge-bg {{
    fill: none;
    stroke: {p["track"]};
    stroke-width: 10.5;
}}
.gauge-fg {{
    fill: none;
    stroke-width: 10.5;
    stroke-linecap: round;
    stroke-dasharray: 364.42;
    transition: stroke 0.55s ease;
}}
.gauge-center {{
    position: absolute;
    inset: 0;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 0 18px;
    pointer-events: none;
}}
.gauge-num {{
    font-size: 2.05rem;
    font-weight: 800;
    color: {p["text"]};
    line-height: 1;
    letter-spacing: -0.025em;
    font-variant-numeric: tabular-nums;
}}
.gauge-sub {{
    font-size: 0.66rem;
    font-weight: 700;
    color: {p["text_muted"]};
    text-transform: uppercase;
    letter-spacing: 0.13em;
    margin-top: 0.24rem;
}}
.score-meta {{
    flex: 1;
    display: flex;
    flex-direction: column;
    gap: 0.58rem;
}}
.prob-unit {{
    font-size: 0.87rem;
    color: {p["text_muted"]};
    line-height: 1.45;
}}
.prob-unit b {{
    color: {p["text"]};
    font-variant-numeric: tabular-nums;
}}
.badge-row {{
    display: flex;
    align-items: center;
    gap: 0.5rem;
    flex-wrap: wrap;
}}
.prob-badge {{
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.40rem 0.96rem;
    border-radius: 999px;
    font-size: 0.84rem;
    font-weight: 700;
    white-space: nowrap;
    width: fit-content;
}}
.live-delta-pill {{
    display: inline-flex;
    align-items: center;
    gap: 0.25rem;
    padding: 0.26rem 0.68rem;
    border-radius: 999px;
    font-size: 0.77rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
    animation: deltaPop 0.36s cubic-bezier(0.22, 1.15, 0.36, 1) both;
}}
.delta-pill-up {{
    background: {p["green_bg"]};
    color: {p["green_tx"]};
    border: 1px solid {p["green_bd"]};
}}
.delta-pill-down {{
    background: {p["red_bg"]};
    color: {p["red_tx"]};
    border: 1px solid {p["red_bd"]};
}}
.hud-insight-line {{
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.38rem 0.75rem;
    padding: 0.56rem 0.88rem;
    margin: 0.25rem 0 0.85rem 0;
    border-radius: 11px;
    background: rgba(18, 20, 26, 0.78);
    border: 1px solid {p["border"]};
    font-size: 0.80rem;
    color: {p["text_muted"]};
    line-height: 1.4;
}}
.hud-insight-item {{
    display: inline-flex;
    align-items: center;
    gap: 0.32rem;
}}
.hud-insight-item b {{
    color: {p["text"]};
    font-weight: 600;
}}
.hud-insight-sep {{
    opacity: 0.35;
}}
.ins-pos {{
    color: #34d399;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
}}
.ins-neg {{
    color: #f87171;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
}}
.badge-dot {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
    animation: pulseDot 2s infinite ease-in-out;
}}
.badge-green {{ background: {p["green_bg"]}; color: {p["green_tx"]}; border: 1px solid {p["green_bd"]}; }}
.badge-green .badge-dot {{ background: #10b981; }}
.badge-amber {{ background: {p["amber_bg"]}; color: {p["amber_tx"]}; border: 1px solid {p["amber_bd"]}; }}
.badge-amber .badge-dot {{ background: #f59e0b; }}
.badge-red {{ background: {p["red_bg"]}; color: {p["red_tx"]}; border: 1px solid {p["red_bd"]}; }}
.badge-red .badge-dot {{ background: #ef4444; }}
.badge-blue {{ background: {p["blue_bg"]}; color: {p["blue_tx"]}; border: 1px solid {p["blue_bd"]}; }}
.consensus-box {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.65rem;
    flex-wrap: wrap;
    background-color: {input_bg};
    border: 1px solid {p["border"]};
    border-radius: 12px;
    padding: 0.55rem 0.85rem;
}}
.consensus-left {{
    display: flex;
    flex-direction: column;
    gap: 0.12rem;
}}
.consensus-kicker {{
    font-size: 0.69rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: {p["text_muted"]};
    font-weight: 600;
}}
.consensus-val {{
    font-size: 0.84rem;
    font-weight: 700;
    color: {p["text"]};
    font-variant-numeric: tabular-nums;
}}
.consensus-pill {{
    display: inline-flex;
    align-items: center;
    gap: 0.38rem;
    padding: 0.22rem 0.68rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 700;
    white-space: nowrap;
}}
.thr-legend-note {{
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.78rem;
    color: {p["text_muted"]};
}}
.thr-pip {{
    display: inline-block;
    width: 10px;
    height: 3px;
    border-radius: 2px;
    background: #f4f4f6;
    box-shadow: 0 0 6px rgba(244, 244, 246, 0.75);
}}
.radar-wrap {{
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 0.25rem 0;
}}
.radar-svg {{
    width: 100%;
    max-width: 390px;
    height: auto;
    overflow: visible;
}}
.radar-poly-game {{
    animation: radarPop 0.75s cubic-bezier(0.22, 1.15, 0.36, 1) both;
    transform-origin: 190px 150px;
}}
.radar-legend {{
    display: flex;
    justify-content: center;
    gap: 1.2rem;
    flex-wrap: wrap;
    font-size: 0.80rem;
    color: {p["text_muted"]};
    margin-top: 0.35rem;
}}
.radar-dot {{
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 3px;
    margin-right: 0.35rem;
    vertical-align: middle;
}}
.radar-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    padding: 0.55rem 0.65rem;
    border-radius: 10px;
    background-color: {input_bg};
    border: 1px solid {p["border"]};
    margin-bottom: 0.55rem;
}}
.radar-row:last-child {{
    margin-bottom: 0;
}}
.radar-axis-name {{
    font-size: 0.88rem;
    font-weight: 600;
    color: {p["text"]};
}}
.radar-axis-sub {{
    font-size: 0.77rem;
    color: {p["text_muted"]};
}}
.slice-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 1rem;
    margin-top: 0.35rem;
}}
.slice-card {{
    background-color: {input_bg};
    border: 1px solid {p["border"]};
    border-radius: 15px;
    padding: 1.15rem 1.25rem;
    display: flex;
    flex-direction: column;
    gap: 0.65rem;
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
}}
.slice-card:hover {{
    transform: translateY(-2px);
    border-color: {a1};
    box-shadow: {p["shadow_hover"]};
}}
.slice-top {{
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 0.6rem;
    flex-wrap: wrap;
}}
.slice-name {{
    font-size: 0.96rem;
    font-weight: 700;
    color: {p["text"]};
    line-height: 1.3;
}}
.slice-badge {{
    font-size: 0.73rem;
    font-weight: 600;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    white-space: nowrap;
}}
.slice-auc-row {{
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 0.6rem;
}}
.slice-auc-val {{
    font-size: 1.65rem;
    font-weight: 700;
    color: {p["text"]};
    line-height: 1;
    font-variant-numeric: tabular-nums;
}}
.slice-auc-lbl {{
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: {p["text_muted"]};
    font-weight: 600;
}}
.slice-bar-bg {{
    position: relative;
    height: 9px;
    background: {p["track"]};
    border-radius: 999px;
    overflow: hidden;
}}
.slice-bar-fill {{
    height: 100%;
    border-radius: 999px;
    transform-origin: left center;
    animation: growBar 0.55s ease-out both;
}}
.slice-meta-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
}}
.slice-chip {{
    background-color: {p["surface_solid"]};
    border: 1px solid {p["border"]};
    border-radius: 9px;
    padding: 0.26rem 0.65rem;
    font-size: 0.78rem;
    color: {p["text_muted"]};
    font-variant-numeric: tabular-nums;
}}
.slice-chip b {{
    color: {p["text"]};
}}
.slice-desc {{
    font-size: 0.82rem;
    color: {p["text_muted"]};
    line-height: 1.45;
    margin: 0;
}}
.dist-bar {{
    display: flex;
    width: 100%;
    height: 13px;
    border-radius: 999px;
    overflow: hidden;
    background-color: {p["track"]};
    margin: 0.35rem 0 0.95rem 0;
}}
.dist-seg-g {{ background: linear-gradient(90deg, #10b981, #34d399); height: 100%; }}
.dist-seg-a {{ background: linear-gradient(90deg, #f59e0b, #fbbf24); height: 100%; }}
.dist-seg-r {{ background: linear-gradient(90deg, #ef4444, #f87171); height: 100%; }}
.dist-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.85rem;
}}
.dist-card {{
    background-color: {input_bg};
    border: 1px solid {p["border"]};
    border-radius: 13px;
    padding: 0.85rem 1rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.6rem;
}}
.dist-title {{
    font-size: 0.78rem;
    font-weight: 600;
    color: {p["text_muted"]};
    margin-bottom: 0.18rem;
}}
.dist-num {{
    font-size: 1.25rem;
    font-weight: 700;
    color: {p["text"]};
    font-variant-numeric: tabular-nums;
}}
.port-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 1.05rem;
    margin-bottom: 1.05rem;
}}
.port-subhead {{
    font-size: 0.71rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: {p["text_muted"]};
    margin: 0.65rem 0 0.4rem 0;
}}
.port-subhead:first-of-type {{
    margin-top: 0;
}}
.port-item {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.65rem;
    padding: 0.46rem 0.68rem;
    border-radius: 10px;
    background-color: {input_bg};
    border: 1px solid {p["border"]};
    margin-bottom: 0.42rem;
}}
.port-item:last-child {{
    margin-bottom: 0;
}}
.port-item-left {{
    min-width: 0;
    display: flex;
    align-items: baseline;
    gap: 0.45rem;
    overflow: hidden;
}}
.port-num {{
    font-size: 0.74rem;
    font-weight: 700;
    color: {a1};
    font-variant-numeric: tabular-nums;
    flex-shrink: 0;
}}
.port-name {{
    font-size: 0.84rem;
    font-weight: 600;
    color: {p["text"]};
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}}
.port-genre {{
    font-size: 0.75rem;
    color: {p["text_muted"]};
    white-space: nowrap;
    flex-shrink: 0;
}}
.genre-row {{
    display: grid;
    grid-template-columns: 112px 1fr 94px;
    align-items: center;
    gap: 0.65rem;
    padding: 0.42rem 0.3rem;
    border-bottom: 1px solid {p["border"]};
    font-size: 0.83rem;
}}
.genre-row:last-child {{
    border-bottom: none;
}}
.genre-name {{
    color: {p["text"]};
    font-weight: 600;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}}
.genre-bar-bg {{
    height: 8px;
    background: {p["track"]};
    border-radius: 999px;
    overflow: hidden;
}}
.genre-bar-fill {{
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, {a1}, {a2});
    transform-origin: left center;
    animation: growBar 0.55s cubic-bezier(0.22, 1, 0.36, 1) both;
}}
.genre-stat {{
    text-align: right;
    font-variant-numeric: tabular-nums;
    color: {p["text"]};
    font-weight: 700;
    font-size: 0.80rem;
    white-space: nowrap;
}}
.genre-stat span {{
    color: {p["text_muted"]};
    font-weight: 500;
    font-size: 0.74rem;
}}
.strategy-strip {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.85rem;
    flex-wrap: wrap;
    background-color: {input_bg};
    border: 1px solid {p["border"]};
    border-radius: 13px;
    padding: 0.72rem 1rem;
    margin-top: 0.45rem;
    margin-bottom: 0.95rem;
}}
.strategy-meta {{
    font-size: 0.83rem;
    color: {p["text_muted"]};
    line-height: 1.4;
}}
.strategy-meta b {{
    color: {p["text"]};
}}
.import-banner {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.85rem;
    flex-wrap: wrap;
    background: {p["blue_bg"]};
    border: 1px solid {p["blue_bd"]};
    border-left: 4px solid {a1};
    border-radius: 13px;
    padding: 0.78rem 1.05rem;
    margin-bottom: 0.85rem;
    color: {p["blue_tx"]};
    font-size: 0.85rem;
    line-height: 1.45;
}}
.import-banner b {{
    color: {p["text"]};
}}
[data-testid="stElementContainer"]:has(.studio-dock-anchor),
[data-testid="stElementContainer"]:has(.action-dock-anchor) {{
    display: none !important;
    height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
}}
.st-key-studio_dock,
[data-testid="stVerticalBlockBorderWrapper"]:has(.studio-dock-anchor) {{
    position: relative !important;
    z-index: 4 !important;
    background-color: {p["tab_bg"]} !important;
    border: 1px solid {p["border"]} !important;
    border-radius: 15px !important;
    padding: 0.34rem 0.38rem !important;
    margin-bottom: 0.9rem !important;
    box-shadow: {p["shadow"]} !important;
}}
.st-key-studio_dock [data-testid="stHorizontalBlock"],
[data-testid="stVerticalBlockBorderWrapper"]:has(.studio-dock-anchor) [data-testid="stHorizontalBlock"] {{
    gap: 0.24rem !important;
    align-items: stretch !important;
}}
html body .stApp .st-key-studio_dock .stButton button,
html body .stApp [data-testid="stVerticalBlockBorderWrapper"]:has(.studio-dock-anchor) .stButton button {{
    width: 100% !important;
    min-height: 38px !important;
    height: 38px !important;
    padding: 0.3rem 0.42rem !important;
    border-radius: 10px !important;
    border: 1px solid transparent !important;
    background: transparent !important;
    background-color: transparent !important;
    color: {p["tab_inactive_tx"]} !important;
    font-size: 0.80rem !important;
    letter-spacing: -0.01em !important;
    font-weight: 600 !important;
    box-shadow: none !important;
    transform: none !important;
    white-space: nowrap !important;
}}
html body .stApp .st-key-studio_dock .stButton button:hover,
html body .stApp [data-testid="stVerticalBlockBorderWrapper"]:has(.studio-dock-anchor) .stButton button:hover {{
    background: {p["glow1"]} !important;
    background-color: {p["glow1"]} !important;
    border-color: {p["border"]} !important;
    color: {p["text"]} !important;
    box-shadow: none !important;
    transform: none !important;
}}
html body .stApp .st-key-studio_dock .stButton button[kind="primary"],
html body .stApp .st-key-studio_dock [data-testid="stBaseButton-primary"],
html body .stApp [data-testid="stVerticalBlockBorderWrapper"]:has(.studio-dock-anchor) .stButton button[kind="primary"],
html body .stApp [data-testid="stVerticalBlockBorderWrapper"]:has(.studio-dock-anchor) [data-testid="stBaseButton-primary"] {{
    background: {p["tab_active"]} !important;
    border: 1px solid rgba(255, 255, 255, 0.22) !important;
    color: {p["tab_active_tx"]} !important;
    font-weight: 700 !important;
    box-shadow: 0 4px 14px {p["glow1"]} !important;
    transform: none !important;
}}
html body .stApp .st-key-studio_dock .stButton button[kind="primary"] p,
html body .stApp .st-key-studio_dock .stButton button[kind="primary"] span,
html body .stApp .st-key-studio_dock [data-testid="stBaseButton-primary"] p,
html body .stApp .st-key-studio_dock [data-testid="stBaseButton-primary"] span,
html body .stApp [data-testid="stVerticalBlockBorderWrapper"]:has(.studio-dock-anchor) .stButton button[kind="primary"] p,
html body .stApp [data-testid="stVerticalBlockBorderWrapper"]:has(.studio-dock-anchor) .stButton button[kind="primary"] span,
html body .stApp [data-testid="stVerticalBlockBorderWrapper"]:has(.studio-dock-anchor) [data-testid="stBaseButton-primary"] p,
html body .stApp [data-testid="stVerticalBlockBorderWrapper"]:has(.studio-dock-anchor) [data-testid="stBaseButton-primary"] span {{
    color: {p["tab_active_tx"]} !important;
    font-weight: 700 !important;
}}
html body .stApp .st-key-studio_dock .stButton button[kind="primary"]:hover,
html body .stApp .st-key-studio_dock [data-testid="stBaseButton-primary"]:hover,
html body .stApp [data-testid="stVerticalBlockBorderWrapper"]:has(.studio-dock-anchor) .stButton button[kind="primary"]:hover,
html body .stApp [data-testid="stVerticalBlockBorderWrapper"]:has(.studio-dock-anchor) [data-testid="stBaseButton-primary"]:hover {{
    background: {p["tab_active"]} !important;
    filter: brightness(1.06);
    transform: none !important;
}}
[data-testid="stElementContainer"]:has(.hud-result-card) {{
    margin-bottom: -1rem !important;
}}
[data-testid="stElementContainer"]:has(.hud-result-card) [data-testid="stMarkdownContainer"] {{
    margin-bottom: 0 !important;
    padding-bottom: 0 !important;
}}
.hud-action-bridge {{
    position: relative;
    width: 100%;
    height: 24px;
    margin: 0 !important;
    padding: 0 !important;
    display: flex;
    align-items: center;
    justify-content: center;
    pointer-events: none;
    z-index: 1;
}}
.hud-bridge-center {{
    position: relative;
    display: flex;
    align-items: center;
    justify-content: center;
    height: 100%;
    width: 24px;
}}
.hud-bridge-center::before {{
    content: "";
    position: absolute;
    top: -1px;
    bottom: -1px;
    left: 50%;
    width: 2px;
    transform: translateX(-50%);
    background: linear-gradient(180deg, rgba(251, 146, 60, 0.62) 0%, rgba(251, 146, 60, 0.36) 100%);
}}
.hud-bridge-node {{
    width: 8px;
    height: 8px;
    transform: rotate(45deg);
    background: #12141a;
    border: 1.5px solid {a1};
    box-shadow: 0 0 8px rgba(251, 146, 60, 0.65);
    position: relative;
    z-index: 2;
    display: block;
    flex-shrink: 0;
}}
.st-key-action_dock,
[data-testid="stVerticalBlockBorderWrapper"]:has(.action-dock-anchor) {{
    position: relative !important;
    z-index: 2 !important;
    background-color: {p["surface"]} !important;
    border: 1px solid rgba(251, 146, 60, 0.22) !important;
    border-radius: 14px !important;
    padding: 0.42rem 0.46rem !important;
    margin-top: 0 !important;
    margin-bottom: 0.95rem !important;
    box-shadow: {p["shadow"]} !important;
}}
.st-key-action_dock [data-testid="stVerticalBlock"],
[data-testid="stVerticalBlockBorderWrapper"]:has(.action-dock-anchor) [data-testid="stVerticalBlock"] {{
    gap: 0 !important;
}}
.st-key-action_dock [data-testid="stHorizontalBlock"],
[data-testid="stVerticalBlockBorderWrapper"]:has(.action-dock-anchor) [data-testid="stHorizontalBlock"] {{
    display: grid !important;
    grid-template-columns: repeat(3, minmax(0, 1fr)) !important;
    gap: 0.42rem !important;
    align-items: stretch !important;
    width: 100% !important;
}}
.st-key-action_dock [data-testid="stColumn"],
.st-key-action_dock [data-testid="column"],
.st-key-action_dock [data-testid="stElementContainer"],
.st-key-action_dock .stButton,
.st-key-action_dock .stDownloadButton,
[data-testid="stVerticalBlockBorderWrapper"]:has(.action-dock-anchor) [data-testid="stColumn"],
[data-testid="stVerticalBlockBorderWrapper"]:has(.action-dock-anchor) [data-testid="column"],
[data-testid="stVerticalBlockBorderWrapper"]:has(.action-dock-anchor) [data-testid="stElementContainer"],
[data-testid="stVerticalBlockBorderWrapper"]:has(.action-dock-anchor) .stButton,
[data-testid="stVerticalBlockBorderWrapper"]:has(.action-dock-anchor) .stDownloadButton {{
    width: 100% !important;
    min-width: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
}}
html body .stApp .st-key-action_dock .stButton button,
html body .stApp .st-key-action_dock .stDownloadButton button,
html body .stApp [data-testid="stVerticalBlockBorderWrapper"]:has(.action-dock-anchor) .stButton button,
html body .stApp [data-testid="stVerticalBlockBorderWrapper"]:has(.action-dock-anchor) .stDownloadButton button {{
    width: 100% !important;
    min-height: 40px !important;
    height: 40px !important;
    padding: 0.38rem 0.55rem !important;
    border-radius: 10px !important;
    border: 1px solid {p["border"]} !important;
    background: {input_bg} !important;
    background-color: {input_bg} !important;
    box-shadow: none !important;
    transform: none !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    white-space: nowrap !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
}}
html body .stApp .st-key-action_dock .stButton button:hover,
html body .stApp .st-key-action_dock .stDownloadButton button:hover,
html body .stApp [data-testid="stVerticalBlockBorderWrapper"]:has(.action-dock-anchor) .stButton button:hover,
html body .stApp [data-testid="stVerticalBlockBorderWrapper"]:has(.action-dock-anchor) .stDownloadButton button:hover {{
    border-color: {a1} !important;
    background: {p["btn_hover"]} !important;
    background-color: {p["btn_hover"]} !important;
    box-shadow: none !important;
    transform: none !important;
}}
html body .stApp [data-testid="stVerticalBlockBorderWrapper"]:has(.preset-bar-anchor) .stButton button {{
    min-height: 38px !important;
    height: 38px !important;
    padding: 0.34rem 0.85rem !important;
    border-radius: 11px !important;
    border: 1px solid rgba(251, 146, 60, 0.36) !important;
    background: linear-gradient(180deg, rgba(251, 146, 60, 0.14) 0%, rgba(24, 27, 34, 0.92) 100%) !important;
    color: #fed7aa !important;
    box-shadow: none !important;
    transform: none !important;
}}
[data-testid="stVerticalBlockBorderWrapper"]:has(.preset-bar-anchor) {{
    background-color: rgba(13, 15, 20, 0.78) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 16px !important;
    box-shadow: none !important;
    padding: 0.55rem 0.68rem !important;
}}
.mkt-scale-wrap {{
    margin: 0.85rem 0 0.95rem 0;
    padding: 0.72rem 0.9rem 0.68rem 0.9rem;
    background-color: {input_bg};
    border: 1px solid {p["border"]};
    border-radius: 12px;
}}
.mkt-scale-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 0.72rem;
    color: {p["text_muted"]};
    margin-bottom: 0.48rem;
    gap: 0.5rem;
    flex-wrap: wrap;
}}
.mkt-scale-head b {{
    color: {p["text"]};
    font-variant-numeric: tabular-nums;
}}
.mkt-scale-track {{
    position: relative;
    height: 8px;
    border-radius: 999px;
    background: linear-gradient(90deg, rgba(239, 68, 68, 0.34) 0%, rgba(239, 68, 68, 0.34) 25%, rgba(245, 158, 11, 0.36) 25%, rgba(245, 158, 11, 0.36) 50%, rgba(16, 185, 129, 0.38) 50%, rgba(16, 185, 129, 0.38) 100%);
    overflow: visible;
}}
.mkt-scale-fill {{
    position: absolute;
    left: 0;
    top: 0;
    bottom: 0;
    border-radius: 999px;
    opacity: 0.85;
}}
.mkt-scale-tick {{
    position: absolute;
    top: -4px;
    bottom: -4px;
    width: 1.5px;
    background: rgba(255, 255, 255, 0.45);
}}
.mkt-scale-tick-thr {{
    background: #f4f4f6;
    width: 2px;
}}
.mkt-scale-dot {{
    position: absolute;
    top: 50%;
    width: 13px;
    height: 13px;
    border-radius: 999px;
    transform: translate(-50%, -50%);
    border: 2px solid #0b0c10;
    box-shadow: 0 0 10px var(--zone-color, {a1});
}}
.mkt-scale-foot {{
    display: flex;
    justify-content: space-between;
    font-size: 0.70rem;
    color: {p["text_muted"]};
    margin-top: 0.42rem;
    font-variant-numeric: tabular-nums;
}}
html body .stApp [data-testid="stVerticalBlockBorderWrapper"]:has(.preset-bar-anchor) .stButton button:hover {{
    border-style: solid !important;
    border-color: {a1} !important;
    background: {p["btn_hover"]} !important;
    box-shadow: none !important;
    transform: none !important;
}}
@media (max-width: 1120px) {{
    html body .stApp [data-testid="stVerticalBlockBorderWrapper"]:has(.studio-dock-anchor) .stButton button,
    html body .stApp [data-testid="stVerticalBlockBorderWrapper"]:has(.action-dock-anchor) .stButton button,
    html body .stApp [data-testid="stVerticalBlockBorderWrapper"]:has(.action-dock-anchor) .stDownloadButton button {{
        white-space: normal !important;
        height: auto !important;
    }}
}}
[data-testid="stVerticalBlockBorderWrapper"]:has(.studio-dock-anchor) {{
    position: relative !important;
    z-index: 4 !important;
}}
.st-key-ab_dock {{
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin: 0 0 0.55rem 0 !important;
}}
.st-key-ab_dock [data-testid="stColumn"] .stButton {{
    animation: abBtnDrop 0.36s cubic-bezier(0.22, 1, 0.36, 1) backwards;
}}
.st-key-ab_dock [data-testid="stColumn"]:nth-of-type(1) .stButton {{ animation-delay: 0ms; }}
.st-key-ab_dock [data-testid="stColumn"]:nth-of-type(2) .stButton {{ animation-delay: 55ms; }}
.st-key-ab_dock [data-testid="stColumn"]:nth-of-type(3) .stButton {{ animation-delay: 110ms; }}
.st-key-ab_dock [data-testid="stColumn"]:nth-of-type(4) .stButton {{ animation-delay: 165ms; }}
.st-key-ab_dock [data-testid="stColumn"] .stButton button {{
    border-color: rgba(251, 146, 60, 0.24) !important;
}}
@keyframes abBtnDrop {{
    0% {{ opacity: 0; transform: translate3d(0, -10px, 0); }}
    100% {{ opacity: 1; transform: translate3d(0, 0, 0); }}
}}
@media (prefers-reduced-motion: reduce) {{
    .st-key-ab_dock [data-testid="stColumn"] .stButton {{ animation: none !important; }}
}}
.ab-strip {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.85rem;
    flex-wrap: wrap;
    background-color: {p["surface"]};
    border: 1px solid {a1};
    border-radius: 15px;
    padding: 0.9rem 1.2rem;
    margin-bottom: 1rem;
    box-shadow: {p["shadow"]};
}}
.ab-strip-title {{
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: {a1};
    margin-bottom: 0.15rem;
}}
.ab-strip-vals {{
    font-size: 0.92rem;
    color: {p["text"]};
    font-variant-numeric: tabular-nums;
}}
.ab-delta-pill {{
    padding: 0.32rem 0.85rem;
    border-radius: 999px;
    font-size: 0.95rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
}}
.ab-grid {{
    display: grid;
    grid-template-columns: 1fr auto 1fr;
    gap: 1.15rem;
    align-items: center;
    margin-bottom: 1.15rem;
}}
.ab-card {{
    background-color: {input_bg};
    border: 1px solid {p["border"]};
    border-radius: 15px;
    padding: 1.15rem 1.3rem;
}}
.ab-big-num {{
    font-size: 2rem;
    font-weight: 700;
    color: {p["text"]};
    line-height: 1.1;
    margin: 0.25rem 0 0.35rem 0;
    font-variant-numeric: tabular-nums;
}}
.ab-vs-badge {{
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 0.7rem 1.15rem;
    border-radius: 16px;
    border: 1px solid {p["border"]};
    background-color: {input_bg};
    min-width: 120px;
    text-align: center;
}}
.glass-table-wrap {{
    width: 100%;
    overflow-x: auto;
    contain: layout style;
    border-radius: 13px;
    border: 1px solid {p["border"]};
    background-color: {input_bg};
}}
.glass-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.86rem;
    color: {p["text"]};
}}
.glass-table thead tr {{
    background-color: {p["table_head"]};
    border-bottom: 1px solid {p["border"]};
}}
.glass-table th {{
    text-align: left;
    padding: 0.78rem 1rem;
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: {p["text_muted"]};
    white-space: nowrap;
}}
.glass-table td {{
    padding: 0.74rem 1rem;
    border-bottom: 1px solid {p["border"]};
    color: {p["text"]};
    font-variant-numeric: tabular-nums;
}}
.glass-table tbody tr {{
    animation: rowFadeIn 0.32s cubic-bezier(0.22, 1, 0.36, 1) both;
}}
.glass-table tbody tr:nth-child(1) {{ animation-delay: 20ms; }}
.glass-table tbody tr:nth-child(2) {{ animation-delay: 50ms; }}
.glass-table tbody tr:nth-child(3) {{ animation-delay: 80ms; }}
.glass-table tbody tr:nth-child(4) {{ animation-delay: 110ms; }}
.glass-table tbody tr:nth-child(5) {{ animation-delay: 140ms; }}
.glass-table tbody tr:nth-child(6) {{ animation-delay: 170ms; }}
.glass-table tbody tr:nth-child(7) {{ animation-delay: 200ms; }}
.glass-table tbody tr:nth-child(8) {{ animation-delay: 230ms; }}
.glass-table tbody tr:nth-child(n+9) {{ animation-delay: 250ms; }}
.glass-table tbody tr:nth-child(even) {{
    background: {p["table_row_alt"]};
}}
.glass-table tbody tr:hover {{
    background: {p["glow1"]};
}}
.glass-table tbody tr:last-child td {{
    border-bottom: none;
}}
.num-col {{
    text-align: right !important;
}}
.zone-pill {{
    display: inline-block;
    padding: 0.2rem 0.62rem;
    border-radius: 999px;
    font-size: 0.77rem;
    font-weight: 600;
    white-space: nowrap;
}}
.curves-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 1.25rem;
}}
.curve-header {{
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 0.75rem;
    margin-bottom: 0.55rem;
    flex-wrap: wrap;
}}
.curve-title {{
    font-size: 0.96rem;
    font-weight: 700;
    color: {p["text"]};
}}
.curve-stat {{
    font-size: 0.79rem;
    font-weight: 600;
    color: {a1};
    background: {p["glow1"]};
    border: 1px solid {p["border"]};
    border-radius: 999px;
    padding: 0.22rem 0.72rem;
    white-space: nowrap;
}}
.curve-svg {{
    width: 100%;
    height: auto;
    display: block;
    overflow: visible;
}}
.curve-path {{
    fill: none;
    stroke-width: 2.8;
    stroke-linecap: round;
    stroke-linejoin: round;
    stroke-dasharray: 1200;
    animation: drawLine 0.75s ease-out both;
}}
.curve-foot {{
    display: flex;
    justify-content: space-between;
    gap: 0.6rem;
    flex-wrap: wrap;
    font-size: 0.79rem;
    color: {p["text_muted"]};
    margin-top: 0.55rem;
}}
.curve-foot b {{
    color: {p["text"]};
}}
.kpi-grid {{
    display: grid;
    grid-template-columns: 1.22fr 1.12fr 0.86fr;
    gap: 0.75rem;
    margin: 0.95rem 0;
}}
.kpi-card {{
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 78px;
    background-color: {input_bg};
    border: 1px solid {p["border"]};
    border-radius: 13px;
    padding: 0.82rem 0.98rem;
    transition: transform 0.2s ease, border-color 0.2s ease;
}}
.kpi-card:hover {{
    transform: translateY(-2px);
    border-color: {a1};
}}
.kpi-title {{
    font-size: 0.71rem;
    color: {p["text_muted"]};
    text-transform: uppercase;
    letter-spacing: 0.05em;
    line-height: 1.3;
    margin-bottom: 0.35rem;
}}
.kpi-val {{
    font-size: 1.14rem;
    font-weight: 800;
    line-height: 1.2;
    color: {p["text"]};
    font-variant-numeric: tabular-nums;
}}
.kpi-card-price {{
    border-color: rgba(251, 146, 60, 0.22);
}}
.kpi-val-price {{
    font-size: 1.48rem;
    font-weight: 800;
    line-height: 1.08;
    letter-spacing: -0.02em;
    color: #fff7ed;
    font-variant-numeric: tabular-nums;
}}
.val-box {{
    border-radius: 13px;
    padding: 0.82rem 1.05rem;
    font-size: 0.85rem;
    line-height: 1.5;
    border: 1px solid;
    margin-bottom: 1rem;
}}
.val-ok {{ background: {p["green_bg"]}; border-color: {p["green_bd"]}; color: {p["green_tx"]}; }}
.val-warn {{ background: {p["amber_bg"]}; border-color: {p["amber_bd"]}; color: {p["amber_tx"]}; }}
.val-err {{ background: {p["red_bg"]}; border-color: {p["red_bd"]}; color: {p["red_tx"]}; }}
.val-info {{ background: {p["blue_bg"]}; border-color: {p["blue_bd"]}; color: {p["blue_tx"]}; }}
.verdict-box {{
    border-radius: 13px;
    padding: 0.95rem 1.15rem;
    font-size: 0.90rem;
    line-height: 1.55;
    border-left: 4px solid;
    margin-top: 0.85rem;
    margin-bottom: 0;
}}
.verdict-green {{ background: {p["green_bg"]}; border-color: #10b981; color: {p["green_tx"]}; }}
.verdict-amber {{ background: {p["amber_bg"]}; border-color: #f59e0b; color: {p["amber_tx"]}; }}
.verdict-red {{ background: {p["red_bg"]}; border-color: #ef4444; color: {p["red_tx"]}; }}
.factor-row {{
    display: grid;
    grid-template-columns: 185px 1fr 72px;
    align-items: center;
    gap: 0.75rem;
    padding: 0.42rem 0.35rem;
    border-radius: 8px;
    font-size: 0.85rem;
    animation: rowFadeIn 0.34s cubic-bezier(0.22, 1, 0.36, 1) both;
}}
.factor-row:hover {{
    background-color: {p["glow1"]};
}}
.factor-name {{
    color: {p["text"]};
    font-weight: 500;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}}
.factor-track {{
    position: relative;
    height: 9px;
    background: {p["track"]};
    border-radius: 4px;
}}
.factor-zero {{
    position: absolute;
    left: 50%;
    top: 0;
    bottom: 0;
    width: 1px;
    background: rgba(255, 255, 255, 0.08);
    z-index: 1;
}}
.factor-bar {{
    position: absolute;
    top: 0;
    height: 100%;
    border-radius: 4px;
    z-index: 2;
    animation: growBar 0.56s cubic-bezier(0.22, 1, 0.36, 1) both;
}}
.factor-bar-pos {{
    transform-origin: left center;
}}
.factor-bar-neg {{
    transform-origin: right center;
}}
.factor-val {{
    text-align: right;
    font-variant-numeric: tabular-nums;
    font-weight: 600;
    font-size: 0.82rem;
    animation: rowFadeIn 0.38s cubic-bezier(0.22, 1, 0.36, 1) both;
}}
.val-pos {{ color: #10b981; }}
.val-neg {{ color: #ef4444; }}
.val-neu {{ color: {p["text_muted"]}; }}
.model-row {{
    display: grid;
    grid-template-columns: 220px 1fr 72px;
    align-items: center;
    gap: 0.85rem;
    padding: 0.6rem 0.35rem;
    border-bottom: 1px solid {p["border"]};
    font-size: 0.87rem;
    border-radius: 6px;
}}
.model-row:hover {{
    background-color: {p["glow1"]};
}}
.model-row:last-child {{ border-bottom: none; }}
.model-bar-bg {{
    height: 10px;
    background: {p["track"]};
    border-radius: 999px;
    overflow: hidden;
}}
.model-bar-fill {{
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, {a1}, {a2});
    transform-origin: left center;
    animation: growBar 0.55s ease-out both;
}}
.bench-pill-row {{
    display: flex;
    flex-direction: column;
    gap: 0.45rem;
    margin: 0.65rem 0 0.85rem 0;
}}
.bench-pill {{
    background-color: {input_bg};
    border: 1px solid {p["border"]};
    border-radius: 10px;
    padding: 0.48rem 0.88rem;
    font-size: 0.80rem;
    line-height: 1.38;
    color: {p["text_muted"]};
    width: 100%;
}}
.bench-pill b {{
    color: {p["text"]};
}}
.whatif-text {{
    font-size: 0.90rem;
    color: {p["text"]};
    line-height: 1.42;
    padding-top: 0.25rem;
}}
.whatif-delta {{
    font-size: 0.84rem;
    color: #10b981;
    font-weight: 700;
}}
.goal-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.9rem;
    margin-top: 0.55rem;
    margin-bottom: 0.65rem;
}}
.goal-card {{
    background-color: {input_bg};
    border: 1px solid {p["border"]};
    border-radius: 14px;
    padding: 0.95rem 1.05rem;
    display: flex;
    flex-direction: column;
    gap: 0.42rem;
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
}}
.goal-card:hover {{
    transform: translateY(-2px);
    border-color: {a1};
    box-shadow: {p["shadow_hover"]};
}}
.goal-kicker {{
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: {p["text_muted"]};
}}
.goal-main {{
    font-size: 1.24rem;
    font-weight: 800;
    color: {p["text"]};
    line-height: 1.2;
    font-variant-numeric: tabular-nums;
}}
.goal-sub {{
    font-size: 0.81rem;
    color: {p["text_muted"]};
    line-height: 1.42;
}}
.heatmap-wrap {{
    width: 100%;
    overflow-x: auto;
    padding: 0.15rem 0;
}}
.heatmap-svg {{
    width: 100%;
    max-width: 780px;
    height: auto;
    display: block;
    margin: 0 auto;
    overflow: visible;
}}
.heatmap-svg rect.hm-cell {{
    transition: filter 0.16s ease, opacity 0.16s ease;
    cursor: pointer;
}}
.heatmap-svg rect.hm-cell:hover {{
    filter: brightness(1.22) drop-shadow(0 0 8px rgba(251, 146, 60, 0.55));
}}
.hm-legend {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    margin-top: 0.75rem;
    font-size: 0.80rem;
    color: {p["text_muted"]};
}}
.hm-legend-items {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.9rem;
    align-items: center;
}}
.hm-swatch {{
    display: inline-block;
    width: 11px;
    height: 11px;
    border-radius: 3px;
    margin-right: 0.35rem;
    vertical-align: middle;
}}
.analog-summary {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    flex-wrap: wrap;
    margin-bottom: 0.85rem;
}}
.sim-bar-wrap {{
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
}}
.sim-bar-bg {{
    width: 54px;
    height: 7px;
    border-radius: 999px;
    background: {p["track"]};
    overflow: hidden;
    display: inline-block;
}}
.sim-bar-fill {{
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, {a1}, {a2});
    transform-origin: left center;
    animation: growBar 0.52s cubic-bezier(0.22, 1, 0.36, 1) both;
}}
.rec-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 1.15rem;
    margin-top: 0.85rem;
}}
@media (max-width: 900px) {{
    .rec-grid, .kpi-grid, .curves-grid, .ab-grid, .slice-grid, .dist-grid, .goal-grid, .port-grid {{ grid-template-columns: 1fr; }}
    .score-hero {{ flex-direction: column; align-items: flex-start; }}
}}
.rec-card {{
    background-color: {input_bg};
    border: 1px solid {p["border"]};
    border-radius: 14px;
    padding: 1.15rem 1.25rem;
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
}}
.rec-card:hover {{
    transform: translateY(-2px);
    border-color: {a1};
    box-shadow: {p["shadow_hover"]};
}}
.rec-title {{
    font-size: 0.94rem;
    font-weight: 700;
    color: {p["text"]};
    margin-bottom: 0.42rem;
}}
.rec-text {{
    font-size: 0.86rem;
    color: {p["text_muted"]};
    line-height: 1.55;
    margin: 0;
}}
.section-caption {{
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: {p["text_muted"]};
    margin: 0.15rem 0 0.6rem 0;
}}
.studio-telemetry-divider {{
    position: relative;
    display: flex;
    align-items: center;
    gap: 0.7rem;
    margin: 1.35rem 0 0.75rem 0;
    height: 14px;
    overflow: hidden;
}}
.std-div-line {{
    flex: 1;
    height: 1px;
    display: block;
    position: relative;
}}
.std-div-left {{
    background: linear-gradient(90deg, transparent 0%, rgba(255, 255, 255, 0.10) 28%, rgba(251, 146, 60, 0.42) 100%);
}}
.std-div-right {{
    background: linear-gradient(90deg, rgba(251, 146, 60, 0.42) 0%, rgba(255, 255, 255, 0.10) 72%, transparent 100%);
}}
.std-div-node {{
    width: 7px;
    height: 7px;
    transform: rotate(45deg);
    border: 1px solid {a1};
    background: #12141a;
    box-shadow: 0 0 8px rgba(251, 146, 60, 0.48);
    flex-shrink: 0;
    display: block;
    transition: transform 0.25s ease, box-shadow 0.25s ease, background-color 0.25s ease;
}}
.std-div-pulse {{
    position: absolute;
    top: 50%;
    left: 50%;
    width: 120px;
    height: 2px;
    margin-top: -1px;
    margin-left: -60px;
    background: linear-gradient(90deg, transparent 0%, {a1} 50%, transparent 100%);
    opacity: 0;
    pointer-events: none;
}}
.studio-telemetry-divider.is-pulsing .std-div-node {{
    background: {a1};
    box-shadow: 0 0 14px rgba(251, 146, 60, 0.9);
    transform: rotate(45deg) scale(1.28);
}}
.studio-telemetry-divider.is-pulsing .std-div-pulse {{
    animation: stdDividerPulse 0.72s cubic-bezier(0.22, 1, 0.36, 1) forwards;
}}
.studio-header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    margin: 0.15rem 0 0.75rem 0;
    flex-wrap: wrap;
}}
.footer-telemetry-divider {{
    position: relative;
    display: flex;
    align-items: center;
    gap: 0.65rem;
    margin: 2.15rem 0 0.72rem 0;
    height: 12px;
    opacity: 0.78;
}}
.ft-div-node {{
    width: 6px;
    height: 6px;
    transform: rotate(45deg);
    border: 1px solid rgba(251, 146, 60, 0.76);
    background: #12141a;
    box-shadow: 0 0 6px rgba(251, 146, 60, 0.40);
    flex-shrink: 0;
    display: block;
}}
.tech-footer {{
    margin-top: 0;
    padding: 0.25rem 0.2rem 0.4rem 0.2rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.75rem 1.4rem;
    font-size: 0.76rem;
    color: {p["text_muted"]};
}}
.tech-footer-left {{
    display: inline-flex;
    align-items: center;
    gap: 0.55rem;
    flex-wrap: wrap;
}}
.tech-footer-dot {{
    width: 6px;
    height: 6px;
    border-radius: 999px;
    background: {a1};
    box-shadow: 0 0 8px rgba(251, 146, 60, 0.65);
    display: inline-block;
    flex-shrink: 0;
}}
.tech-footer-brand {{
    color: {p["text"]};
    font-weight: 600;
}}
.tech-footer-sep {{
    opacity: 0.38;
}}
.tech-footer-right {{
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    flex-wrap: wrap;
    font-variant-numeric: tabular-nums;
}}
.tech-footer-chip {{
    padding: 0.18rem 0.55rem;
    border-radius: 7px;
    background: rgba(18, 20, 26, 0.86);
    border: 1px solid rgba(255, 255, 255, 0.09);
    color: #d4d4d8;
    font-size: 0.73rem;
}}
.tech-footer-chip b {{
    color: {p["text"]};
}}
.studio-title {{
    font-size: 1.18rem;
    font-weight: 700;
    color: {p["text"]};
}}
.mini-note {{
    font-size: 0.79rem;
    color: {p["text_muted"]};
    margin-top: 0.22rem;
    margin-bottom: 0.4rem;
}}
@keyframes gridDrift {{
    0% {{ transform: translate3d(0, 0, 0); }}
    100% {{ transform: translate3d(34px, 34px, 0); }}
}}
@keyframes orbFloat1 {{
    0% {{ transform: translate3d(0, 0, 0) scale(1); }}
    100% {{ transform: translate3d(90px, 65px, 0) scale(1.12); }}
}}
@keyframes orbFloat2 {{
    0% {{ transform: translate3d(0, 0, 0) scale(1); }}
    100% {{ transform: translate3d(-85px, 75px, 0) scale(1.08); }}
}}
@keyframes tracePulse {{
    0% {{ stroke-dashoffset: 2800; }}
    100% {{ stroke-dashoffset: 0; }}
}}
@keyframes heroTraceRun {{
    0% {{ stroke-dashoffset: 2200; }}
    100% {{ stroke-dashoffset: 0; }}
}}
@keyframes deltaPop {{
    0% {{ opacity: 0; transform: translateY(4px) scale(0.92); }}
    100% {{ opacity: 1; transform: translateY(0) scale(1); }}
}}
@keyframes stdDividerPulse {{
    0% {{ opacity: 0.95; transform: scaleX(0.35); }}
    55% {{ opacity: 0.85; transform: scaleX(7.5); }}
    100% {{ opacity: 0; transform: scaleX(13.5); }}
}}
@keyframes radarPop {{
    0% {{ opacity: 0; transform: scale(0.35); }}
    100% {{ opacity: 1; transform: scale(1); }}
}}
@keyframes growBar {{
    from {{ transform: scaleX(0); opacity: 0.45; }}
    to {{ transform: scaleX(1); opacity: 1; }}
}}
@keyframes rowFadeIn {{
    from {{ opacity: 0; transform: translate3d(0, 6px, 0); }}
    to {{ opacity: 1; transform: translate3d(0, 0, 0); }}
}}
@media (prefers-reduced-motion: reduce) {{
    .factor-row, .factor-bar, .factor-val, .glass-table tbody tr, .genre-bar-fill, .sim-bar-fill {{
        animation: none !important;
    }}
}}
@keyframes drawLine {{
    from {{ stroke-dashoffset: 1200; }}
    to {{ stroke-dashoffset: 0; }}
}}
@keyframes hudTopSweep {{
    0% {{ transform: scaleX(0.15) translateX(-45%); opacity: 0.2; }}
    55% {{ opacity: 1; }}
    100% {{ transform: scaleX(1) translateX(0); opacity: 0.85; }}
}}
@keyframes titleSheen {{
    0%, 100% {{ background-position: 0% 50%; }}
    50% {{ background-position: 100% 50%; }}
}}
@keyframes btnSheen {{
    0% {{ transform: translateX(-130%); }}
    100% {{ transform: translateX(130%); }}
}}
@keyframes steamRipple {{
    0% {{ transform: scale(0); opacity: 0.85; }}
    100% {{ transform: scale(2.8); opacity: 0; }}
}}
@keyframes pulseDot {{
    0%, 100% {{ transform: scale(1); opacity: 1; }}
    50% {{ transform: scale(1.3); opacity: 0.68; }}
}}
""".strip()

    exact_head_css = (
        clean_css
        + f"""
[data-testid="stElementContainer"]:has(> [data-testid="stCustomComponentV1"] > iframe[height="0"]),
[data-testid="stElementContainer"]:has(> div > iframe[height="0"]) {{
    position: fixed !important;
    top: 0 !important;
    left: 0 !important;
    width: 0 !important;
    height: 0 !important;
    opacity: 0 !important;
    pointer-events: none !important;
    overflow: hidden !important;
    margin: 0 !important;
    padding: 0 !important;
}}
.st-key-action_dock [data-testid="stColumn"]:nth-of-type(1) button,
.st-key-action_dock [data-testid="column"]:nth-of-type(1) button,
[data-testid="stVerticalBlockBorderWrapper"]:has(.action-dock-anchor) [data-testid="stColumn"]:nth-of-type(1) button,
[data-testid="stVerticalBlockBorderWrapper"]:has(.action-dock-anchor) [data-testid="column"]:nth-of-type(1) button {{
    border-left: 3px solid #fb923c !important;
}}
.st-key-action_dock [data-testid="stColumn"]:nth-of-type(2) button,
.st-key-action_dock [data-testid="column"]:nth-of-type(2) button,
[data-testid="stVerticalBlockBorderWrapper"]:has(.action-dock-anchor) [data-testid="stColumn"]:nth-of-type(2) button,
[data-testid="stVerticalBlockBorderWrapper"]:has(.action-dock-anchor) [data-testid="column"]:nth-of-type(2) button {{
    border-left: 3px solid #f59e0b !important;
}}
.st-key-action_dock [data-testid="stColumn"]:nth-of-type(3) button,
.st-key-action_dock [data-testid="column"]:nth-of-type(3) button,
[data-testid="stVerticalBlockBorderWrapper"]:has(.action-dock-anchor) [data-testid="stColumn"]:nth-of-type(3) button,
[data-testid="stVerticalBlockBorderWrapper"]:has(.action-dock-anchor) [data-testid="column"]:nth-of-type(3) button {{
    border-left: 3px solid #10b981 !important;
}}
[data-testid="stSelectbox"] div:has(> input[role="combobox"]),
[data-testid="stSelectbox"] div:has(> [role="combobox"]),
[data-testid="stSelectbox"] > div:last-child > div {{
    background: linear-gradient(180deg, #1d212b 0%, #14171f 100%) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: 12px !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06), 0 2px 6px rgba(0, 0, 0, 0.24) !important;
}}
[data-testid="stSelectbox"] > div:last-child > div:hover,
[data-testid="stSelectbox"] div:has(> [role="combobox"]):hover {{
    border-color: rgba(251, 146, 60, 0.68) !important;
    box-shadow: inset 3px 0 0 {a1}, inset 0 1px 0 rgba(255, 255, 255, 0.08), 0 0 12px {p["glow1"]} !important;
}}
[data-testid="stSelectbox"] > div:last-child > div:focus-within,
[data-testid="stSelectbox"] div:has(> [role="combobox"]):focus-within {{
    border-color: {a1} !important;
    box-shadow: inset 3px 0 0 {a1}, 0 0 0 2px {p["glow1"]} !important;
}}
[data-testid="stRadio"] [role="radiogroup"] label > div:first-of-type:not(:last-of-type) {{
    display: none !important;
    width: 0 !important;
    height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
}}
[data-testid="stRadio"] [role="radiogroup"] label > div:last-of-type {{
    margin: 0 !important;
    padding: 0 !important;
}}
[data-testid="stSelectbox"] > div:last-child > div > * {{
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
}}
[data-testid="stCheckbox"] label > span:first-child,
label[data-baseweb="checkbox"] > span:first-child {{
    background-color: {p["checkbox_bg"]} !important;
    border: 1.5px solid {p["checkbox_bd"]} !important;
    border-radius: 6px !important;
}}
[data-testid="stCheckbox"] label:has(input:checked) > span:first-child,
label[data-baseweb="checkbox"]:has(input:checked) > span:first-child {{
    background-color: {a1} !important;
    border-color: {a1} !important;
    box-shadow: 0 0 10px {p["glow1"]} !important;
}}
[data-testid="stWidgetLabel"] [data-testid="stTooltipIcon"],
[data-testid="stWidgetLabel"] [data-testid="stTooltipIcon"] * {{
    background: transparent !important;
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
    outline: none !important;
}}
"""
    )

    def _minify_css(raw: str) -> str:
        s = re.sub(r"\s+", " ", raw)
        s = re.sub(r"\s*([{}:;,>])\s*", r"\1", s)
        return s.strip()

    return _minify_css(clean_css), _minify_css(exact_head_css)


def render_runtime_shell(css: str, intro_seq: int, tab_sw_seq: int, tab_sw_idx: int) -> None:
    """Всегда занимает ровно 1 слот DOM (предотвращает сдвиг виджетов и прыжок скролла после Ctrl+F5)."""
    triggers = (
        f'<div id="steam-intro-trigger" data-seq="{intro_seq}" style="display:none;"></div>'
        f'<div id="steam-tab-switch-trigger" data-seq="{tab_sw_seq}" data-tab-idx="{tab_sw_idx}" style="display:none;"></div>'
    )
    if not st.session_state.get("_css_mounted", False):
        st.markdown(f"<style>{css}</style>{triggers}", unsafe_allow_html=True)
        st.session_state["_css_mounted"] = True
    else:
        st.markdown(triggers, unsafe_allow_html=True)


@st.cache_data
def _build_runtime_engine_html(head_css: str) -> str:
    """Собирает и кеширует JS-движок один раз за жизнь сервера (0 мс на повторных кликах)."""
    css_js = json.dumps(head_css)
    input_bg_js = json.dumps(THEME["input_bg"])
    dropdown_bg_js = json.dumps(THEME["dropdown_bg"])
    border_js = json.dumps(THEME["border"])
    text_js = json.dumps(THEME["text"])
    a1_js = json.dumps(THEME["a1"])
    a2_js = json.dumps(THEME["a2"])

    raw_html = f"""
        <script>
        (function() {{
            try {{
                var win = window.parent;
                var doc = win.document;

                if (win.__steamHeadObserver) {{
                    try {{ win.__steamHeadObserver.disconnect(); }} catch (e0) {{}}
                    win.__steamHeadObserver = null;
                }}
                if (win.__steamBodyObserver) {{
                    try {{ win.__steamBodyObserver.disconnect(); }} catch (e1) {{}}
                    win.__steamBodyObserver = null;
                }}
                if (win.__steamScrollObs) {{
                    try {{ win.__steamScrollObs.disconnect(); }} catch (e1b) {{}}
                    win.__steamScrollObs = null;
                }}
                if (win.__steamGaugeRaf) {{
                    try {{ win.cancelAnimationFrame(win.__steamGaugeRaf); }} catch (e2) {{}}
                    win.__steamGaugeRaf = 0;
                }}
                if (win.__steamGaugeTimer) {{
                    try {{ win.clearTimeout(win.__steamGaugeTimer); }} catch (e3) {{}}
                    win.__steamGaugeTimer = 0;
                }}

                var styleId = "steam-theme-head";
                var HEAD_CSS = {css_js};
                var el = doc.getElementById(styleId);
                if (!el) {{
                    el = doc.createElement("style");
                    el.id = styleId;
                    el.textContent = HEAD_CSS;
                    doc.head.appendChild(el);
                }} else if (el.textContent !== HEAD_CSS) {{
                    el.textContent = HEAD_CSS;
                }}
                doc.documentElement.style.colorScheme = "dark";

                var INPUT_BG = {input_bg_js};
                var DROP_BG = {dropdown_bg_js};
                var BORDER = {border_js};
                var TEXT_COL = {text_js};
                var A1 = {a1_js};
                var A2 = {a2_js};
                var BAD_BGS = {{
                    "rgb(45, 43, 39)": 1,
                    "rgb(38, 39, 48)": 1,
                    "rgb(30, 29, 26)": 1,
                    "rgb(58, 56, 52)": 1,
                    "rgb(49, 51, 63)": 1
                }};

                var INFO_SVG =
                    '<circle cx="12" cy="12" r="9.6" fill="rgba(251,146,60,0.12)" stroke="#fb923c" stroke-width="1.6"/>' +
                    '<line x1="12" y1="10.8" x2="12" y2="16.2" stroke="#fb923c" stroke-width="2.1" stroke-linecap="round"/>' +
                    '<circle cx="12" cy="7.4" r="1.25" fill="#fb923c" stroke="none"/>';
                var CHEV_SVG =
                    '<polyline points="6 9 12 15 18 9" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>';

                function ensureAnimatedBg() {{
                    var existing = doc.getElementById("steam-bg-fx");
                    if (existing && existing.getAttribute("data-bg-ver") === "traces-v2") {{
                        existing.style.zIndex = "-1";
                        return;
                    }}
                    if (existing) {{
                        existing.remove();
                    }}
                    var bg = doc.createElement("div");
                    bg.id = "steam-bg-fx";
                    bg.setAttribute("data-bg-ver", "traces-v2");

                    var leftSvg =
                        '<svg class="bg-traces bg-traces-l" viewBox="0 0 210 1000" preserveAspectRatio="xMinYMid slice" xmlns="http://www.w3.org/2000/svg">' +
                        '<path class="trace-base" d="M 32 0 L 32 215 L 82 265 L 82 575 L 38 619 L 38 1000"/>' +
                        '<path class="trace-base-dim" d="M 88 0 L 88 155 L 136 203 L 136 690 L 94 732 L 94 1000"/>' +
                        '<circle class="trace-node" cx="82" cy="265" r="2.4"/>' +
                        '<circle class="trace-node" cx="136" cy="690" r="2.1"/>' +
                        '<path class="trace-pulse" style="--tdur:18.5s;--tdel:-4.0s;" d="M 32 0 L 32 215 L 82 265 L 82 575 L 38 619 L 38 1000"/>' +
                        '</svg>';

                    var rightSvg =
                        '<svg class="bg-traces bg-traces-r" viewBox="0 0 210 1000" preserveAspectRatio="xMaxYMid slice" xmlns="http://www.w3.org/2000/svg">' +
                        '<path class="trace-base" d="M 178 0 L 178 245 L 128 295 L 128 625 L 172 669 L 172 1000"/>' +
                        '<path class="trace-base-dim" d="M 122 0 L 122 175 L 74 223 L 74 715 L 116 757 L 116 1000"/>' +
                        '<circle class="trace-node" cx="128" cy="295" r="2.4"/>' +
                        '<circle class="trace-node" cx="74" cy="715" r="2.1"/>' +
                        '<path class="trace-pulse trace-pulse-alt" style="--tdur:22.0s;--tdel:-13.5s;" d="M 178 0 L 178 245 L 128 295 L 128 625 L 172 669 L 172 1000"/>' +
                        '</svg>';

                    bg.innerHTML =
                        '<div class="bg-grid"></div>' +
                        '<div class="bg-orb bg-orb-1"></div>' +
                        '<div class="bg-orb bg-orb-2"></div>' +
                        leftSvg +
                        rightSvg;
                    doc.body.insertBefore(bg, doc.body.firstChild);
                }}

                function runCinematicIntro() {{
                    if (win.__steamIntroRunning) return;
                    win.__steamIntroRunning = true;
                    try {{
                        var old = doc.getElementById("steam-cine-splash");
                        if (old) old.remove();

                        var heroEl = doc.querySelector(".hero-banner");
                        var bgImg = heroEl ? win.getComputedStyle(heroEl).backgroundImage : "";
                        if (!bgImg || bgImg === "none") {{
                            bgImg = "radial-gradient(circle at 80% 45%, rgba(245,158,11,0.45), transparent 45%), linear-gradient(135deg, #090a0d, #1c1814)";
                        }}

                        var splash = doc.createElement("div");
                        splash.id = "steam-cine-splash";
                        splash.style.cssText =
                            "position:fixed;inset:0;z-index:999999;display:flex;align-items:center;justify-content:center;" +
                            "background:#090a0d;overflow:hidden;pointer-events:none;";

                        var bgLayer = doc.createElement("div");
                        bgLayer.style.cssText =
                            "position:absolute;inset:-4%;background-size:cover;background-position:center;" +
                            "transform-origin:center center;will-change:transform,opacity,filter;";
                        bgLayer.style.backgroundImage = bgImg;

                        var vig = doc.createElement("div");
                        vig.style.cssText =
                            "position:absolute;inset:0;background:radial-gradient(circle at center, rgba(9,10,13,0.22) 0%, rgba(9,10,13,0.92) 76%);";

                        var scan = doc.createElement("div");
                        scan.style.cssText =
                            "position:absolute;left:0;right:0;top:6%;height:3px;" +
                            "background:linear-gradient(90deg,transparent," + A1 + "," + A2 + ",transparent);" +
                            "box-shadow:0 0 26px " + A1 + ";will-change:transform,opacity;";

                        var emblem = doc.createElement("div");
                        emblem.style.cssText =
                            "position:relative;z-index:2;text-align:center;padding:1.45rem 2.5rem 1.65rem;" +
                            "border-radius:20px;background:rgba(18,20,26,0.80);border:1px solid rgba(251,146,60,0.42);" +
                            "box-shadow:0 24px 60px rgba(0,0,0,0.6),0 0 40px rgba(251,146,60,0.22);will-change:transform,opacity;";
                        emblem.innerHTML =
                            '<div style="font-size:0.75rem;font-weight:700;letter-spacing:0.22em;text-transform:uppercase;color:' + A1 + ';margin-bottom:0.45rem;">' +
                            'СИБИНТЕК-СОФТ × СГТУ · ML ANALYTICS STUDIO</div>' +
                            '<div style="font-size:2.35rem;font-weight:700;letter-spacing:-0.025em;color:' + TEXT_COL + ';margin-bottom:0.8rem;">' +
                            'Steam <span style="background:linear-gradient(95deg,' + A1 + ',' + A2 + ');-webkit-background-clip:text;-webkit-text-fill-color:transparent;">Hit Prediction</span></div>' +
                            '<div style="width:240px;height:3px;margin:0 auto;border-radius:999px;background:rgba(255,255,255,0.14);overflow:hidden;">' +
                            '<div id="steam-cine-bar" style="height:100%;border-radius:999px;background:linear-gradient(90deg,' + A1 + ',' + A2 + ');transform-origin:left center;"></div></div>';

                        splash.appendChild(bgLayer);
                        splash.appendChild(vig);
                        splash.appendChild(scan);
                        splash.appendChild(emblem);

                        win.__steamSelfMutating = true;
                        try {{ doc.body.appendChild(splash); }} finally {{ win.__steamSelfMutating = false; }}

                        bgLayer.animate([
                            {{ transform: "scale(1.32)", filter: "brightness(0.80) blur(5px)", opacity: 1 }},
                            {{ transform: "scale(1.03)", filter: "brightness(0.70) blur(0px)", opacity: 0.94, offset: 0.62 }},
                            {{ transform: "scale(0.95)", filter: "brightness(0.50) blur(2px)", opacity: 0 }}
                        ], {{ duration: 900, easing: "cubic-bezier(0.16, 1, 0.3, 1)", fill: "forwards" }});

                        scan.animate([
                            {{ transform: "translateY(0vh)", opacity: 0 }},
                            {{ transform: "translateY(16vh)", opacity: 0.95, offset: 0.2 }},
                            {{ transform: "translateY(88vh)", opacity: 0 }}
                        ], {{ duration: 740, easing: "cubic-bezier(0.22, 1, 0.36, 1)", fill: "forwards" }});

                        var barEl = emblem.querySelector("#steam-cine-bar");
                        if (barEl) {{
                            barEl.animate([
                                {{ transform: "scaleX(0)" }},
                                {{ transform: "scaleX(1)" }}
                            ], {{ duration: 620, easing: "cubic-bezier(0.22, 1, 0.36, 1)", fill: "forwards" }});
                        }}

                        emblem.animate([
                            {{ transform: "scale(1.09)", opacity: 0 }},
                            {{ transform: "scale(1.0)", opacity: 1, offset: 0.22 }},
                            {{ transform: "scale(0.99)", opacity: 1, offset: 0.68 }},
                            {{ transform: "scale(0.88) translateY(-24px)", opacity: 0 }}
                        ], {{ duration: 860, easing: "cubic-bezier(0.16, 1, 0.3, 1)", fill: "forwards" }});

                        function cleanupSplash() {{
                            win.__steamSelfMutating = true;
                            try {{
                                var sEl = doc.getElementById("steam-cine-splash");
                                if (sEl) sEl.remove();
                            }} finally {{
                                win.__steamSelfMutating = false;
                                win.__steamIntroRunning = false;
                            }}
                        }}

                        var splashAnim = splash.animate([
                            {{ opacity: 1 }},
                            {{ opacity: 1, offset: 0.64 }},
                            {{ opacity: 0 }}
                        ], {{ duration: 940, easing: "cubic-bezier(0.4, 0, 0.2, 1)", fill: "forwards" }});
                        splashAnim.onfinish = cleanupSplash;
                        win.setTimeout(cleanupSplash, 1150);

                        if (heroEl && heroEl.animate) {{
                            heroEl.animate([
                                {{ transform: "scale(1.06) translateY(-12px)", opacity: 0.15 }},
                                {{ transform: "scale(1.0) translateY(0)", opacity: 1 }}
                            ], {{ duration: 560, delay: 340, easing: "cubic-bezier(0.16, 1, 0.3, 1)", fill: "backwards" }});
                        }}

                        var tileSel = [
                            '[data-testid="stTabs"] [role="tablist"]',
                            '.stButton',
                            '.stDownloadButton',
                            '[data-testid="stVerticalBlockBorderWrapper"]',
                            '.panel-card',
                            '.hud-result-card',
                            '.val-box',
                            '[data-testid="stMetric"]',
                            '[data-testid="stFileUploaderDropzone"]',
                            '[data-testid="stExpander"]'
                        ].join(",");

                        var rawNodes = doc.querySelectorAll(tileSel);
                        var vhIntro = win.innerHeight || 900;
                        var tiles = [];
                        for (var i = 0; i < rawNodes.length; i++) {{
                            var n = rawNodes[i];
                            if (n.offsetParent === null) continue;
                            var r = n.getBoundingClientRect();
                            if (r.width < 10 || r.height < 10) continue;
                            if (r.top > vhIntro + 80 || r.bottom < -40) continue;
                            var hasParentInTiles = false;
                            for (var pIdx = 0; pIdx < tiles.length; pIdx++) {{
                                if (tiles[pIdx].contains(n)) {{
                                    hasParentInTiles = true;
                                    break;
                                }}
                            }}
                            if (hasParentInTiles) continue;
                            tiles.push(n);
                        }}

                        var dirs = [
                            {{ dx: -26, dy: 34, rx: 5, ry: 5 }},
                            {{ dx: 26, dy: 30, rx: 4, ry: -5 }},
                            {{ dx: 0, dy: 42, rx: 8, ry: 0 }},
                            {{ dx: -18, dy: 24, rx: -4, ry: 4 }},
                            {{ dx: 20, dy: 38, rx: 6, ry: -4 }}
                        ];

                        for (var t = 0; t < tiles.length; t++) {{
                            var tile = tiles[t];
                            if (!tile.animate) continue;
                            var hash = (t * 73 + 19) % 11;
                            var delay = 360 + hash * 34;
                            var d = dirs[(t * 3 + 1) % dirs.length];
                            tile.animate([
                                {{
                                    opacity: 0,
                                    transform: "perspective(950px) translate3d(" + d.dx + "px," + d.dy + "px,0) scale(0.90) rotateX(" + d.rx + "deg) rotateY(" + d.ry + "deg)"
                                }},
                                {{
                                    opacity: 1,
                                    transform: "perspective(950px) translate3d(0,-3px,0) scale(1.012) rotateX(0deg) rotateY(0deg)",
                                    offset: 0.74
                                }},
                                {{
                                    opacity: 1,
                                    transform: "perspective(950px) translate3d(0,0,0) scale(1) rotateX(0deg) rotateY(0deg)"
                                }}
                            ], {{
                                duration: 460,
                                delay: delay,
                                easing: "cubic-bezier(0.22, 1.12, 0.36, 1)",
                                fill: "backwards"
                            }});
                        }}
                    }} catch (err) {{
                        win.__steamIntroRunning = false;
                    }}
                }}

                function checkIntroTrigger() {{
                    var trig = doc.getElementById("steam-intro-trigger");
                    var hero = doc.querySelector(".hero-banner");
                    if (!trig || !hero) return;
                    var seq = trig.getAttribute("data-seq");
                    if (seq && seq !== win.__steamLastIntroSeq) {{
                        win.__steamLastIntroSeq = seq;
                        win.requestAnimationFrame(function() {{
                            runCinematicIntro();
                        }});
                    }}
                }}

                function checkTabSwitchTrigger() {{
                    var trig = doc.getElementById("steam-tab-switch-trigger");
                    if (!trig) return;
                    var seq = trig.getAttribute("data-seq") || "0";
                    if (typeof win.__steamLastTabSwitchSeq === "undefined") {{
                        win.__steamLastTabSwitchSeq = seq;
                        return;
                    }}
                    if (seq !== "0" && seq !== win.__steamLastTabSwitchSeq) {{
                        win.__steamLastTabSwitchSeq = seq;
                        var idx = parseInt(trig.getAttribute("data-tab-idx") || "0", 10);
                        win.requestAnimationFrame(function() {{
                            var tabs = doc.querySelectorAll('[data-testid="stTabs"] [role="tablist"] [role="tab"]');
                            if (tabs && tabs[idx]) {{
                                tabs[idx].click();
                                win.setTimeout(function() {{
                                    syncSlidingTabPill();
                                    animateGaugeNumber();
                                    try {{
                                        var tl = doc.querySelector('[data-testid="stTabs"]');
                                        if (tl && tl.scrollIntoView) {{
                                            tl.scrollIntoView({{ behavior: "smooth", block: "start" }});
                                        }}
                                    }} catch (eSc) {{}}
                                }}, 60);
                                win.setTimeout(function() {{
                                    syncSlidingTabPill();
                                    animateGaugeNumber();
                                }}, 190);
                            }}
                        }});
                    }}
                }}

                // 3. Честное синхронное наполнение круга Hit Score (дуга + светящаяся точка + цифра)
                function setGaugeVisual(numEl, ringEl, tipEl, pctVal) {{
                    var CIRC = 364.4247;
                    var clamped = Math.max(0, Math.min(pctVal, 100));
                    var offsetStr = (CIRC * (1 - clamped / 100)).toFixed(2);
                    if (numEl) {{
                        numEl.textContent = clamped.toFixed(1) + "%";
                    }}
                    if (ringEl) {{
                        ringEl.setAttribute("stroke-dashoffset", offsetStr);
                        ringEl.style.strokeDashoffset = offsetStr;
                    }}
                    if (tipEl) {{
                        var ang = -Math.PI / 2 + 2 * Math.PI * (clamped / 100);
                        tipEl.setAttribute("cx", (80 + 58 * Math.cos(ang)).toFixed(2));
                        tipEl.setAttribute("cy", (80 + 58 * Math.sin(ang)).toFixed(2));
                        tipEl.setAttribute("opacity", clamped > 0.5 ? "1" : "0");
                    }}
                }}

                function animateGaugeNumber() {{
                    var numEl = doc.querySelector(".gauge-num");
                    var ringEl = doc.querySelector(".gauge-fg");
                    var tipEl = doc.querySelector(".gauge-tip");
                    if (!numEl || numEl.offsetParent === null) return;

                    var targetAttr = numEl.getAttribute("data-target");
                    var startAttr = numEl.getAttribute("data-start");
                    if (!targetAttr) return;
                    var target = parseFloat(targetAttr);
                    if (isNaN(target)) return;

                    var animKey = (startAttr || "") + ">" + targetAttr;
                    if (numEl.getAttribute("data-anim-key") === animKey) return;
                    numEl.setAttribute("data-anim-key", animKey);

                    var parsedStart = startAttr !== null ? parseFloat(startAttr) : NaN;
                    var isFirst = (typeof win.__steamLastGauge !== "number");
                    var start = isFirst
                        ? (isNaN(parsedStart) ? 0.0 : parsedStart)
                        : win.__steamLastGauge;

                    if (win.__steamGaugeRaf) {{
                        win.cancelAnimationFrame(win.__steamGaugeRaf);
                        win.__steamGaugeRaf = 0;
                    }}
                    if (win.__steamGaugeTimer) {{
                        win.clearTimeout(win.__steamGaugeTimer);
                        win.__steamGaugeTimer = 0;
                    }}

                    if (!isFirst && Math.abs(target - start) < 0.08) {{
                        win.__steamLastGauge = target;
                        win.__steamSelfMutating = true;
                        try {{
                            setGaugeVisual(numEl, ringEl, tipEl, target);
                        }} finally {{
                            win.__steamSelfMutating = false;
                        }}
                        return;
                    }}

                    // Световая волна по верхней грани HUD-карточки при изменении прогноза
                    if (!isFirst) {{
                        var sweep = doc.querySelector(".hud-top-sweep");
                        if (sweep && sweep.animate) {{
                            sweep.animate([
                                {{ transform: "scaleX(0.18) translateX(-45%)", opacity: 0.25 }},
                                {{ transform: "scaleX(0.85) translateX(8%)", opacity: 1, offset: 0.55 }},
                                {{ transform: "scaleX(1) translateX(0)", opacity: 0.85 }}
                            ], {{ duration: 820, easing: "cubic-bezier(0.22, 1, 0.36, 1)" }});
                        }}
                    }}

                    win.__steamSelfMutating = true;
                    try {{
                        setGaugeVisual(numEl, ringEl, tipEl, start);
                    }} finally {{
                        win.__steamSelfMutating = false;
                    }}

                    function startSpin() {{
                        var t0 = performance.now();
                        var dur = isFirst ? 1320 : 1120;
                        function step(now) {{
                            var liveNum = doc.querySelector(".gauge-num");
                            var liveRing = doc.querySelector(".gauge-fg");
                            var liveTip = doc.querySelector(".gauge-tip");
                            if (!liveNum) {{
                                win.__steamGaugeRaf = 0;
                                return;
                            }}
                            var k = Math.min((now - t0) / dur, 1);
                            var ease = 1 - Math.pow(1 - k, 3.15);
                            var cur = start + (target - start) * ease;
                            win.__steamLastGauge = cur;
                            win.__steamSelfMutating = true;
                            try {{
                                setGaugeVisual(liveNum, liveRing, liveTip, k < 1 ? cur : target);
                            }} finally {{
                                win.__steamSelfMutating = false;
                            }}
                            if (k < 1) {{
                                win.__steamGaugeRaf = win.requestAnimationFrame(step);
                            }} else {{
                                win.__steamLastGauge = target;
                                win.__steamGaugeRaf = 0;
                            }}
                        }}
                        win.__steamGaugeRaf = win.requestAnimationFrame(step);
                    }}

                    if (isFirst) {{
                        var delayMs = win.__steamIntroRunning ? 680 : 80;
                        win.__steamGaugeTimer = win.setTimeout(function() {{
                            win.__steamGaugeTimer = 0;
                            startSpin();
                        }}, delayMs);
                    }} else {{
                        startSpin();
                    }}
                }}

                // 3b. Перетекающая капсула для главных вкладок (Sliding Pill)
                function syncSlidingTabPill() {{
                    var tablist = doc.querySelector('[data-testid="stTabs"] [role="tablist"]');
                    if (!tablist) return;
                    var activeTab = tablist.querySelector('[role="tab"][aria-selected="true"]');
                    if (!activeTab) return;

                    var pill = tablist.querySelector(".steam-tab-pill");
                    if (!pill) {{
                        pill = doc.createElement("div");
                        pill.className = "steam-tab-pill";
                        tablist.insertBefore(pill, tablist.firstChild);
                        tablist.classList.add("has-slide-pill");
                    }}

                    var tlRect = tablist.getBoundingClientRect();
                    var atRect = activeTab.getBoundingClientRect();
                    if (atRect.width < 10 || atRect.height < 10) return;

                    var left = atRect.left - tlRect.left;
                    var top = atRect.top - tlRect.top;
                    pill.style.width = atRect.width.toFixed(1) + "px";
                    pill.style.height = atRect.height.toFixed(1) + "px";
                    pill.style.transform = "translate3d(" + left.toFixed(1) + "px," + top.toFixed(1) + "px,0)";
                }}

                // 3c. Лёгкое появление карточек при переключении вкладки или раздела студии (~260 мс)
                function animateNodesIn(nodes) {{
                    for (var i = 0; i < nodes.length; i++) {{
                        var el = nodes[i];
                        if (!el || !el.animate || el.offsetParent === null) continue;
                        var r = el.getBoundingClientRect();
                        if (r.width < 10 || r.height < 10) continue;
                        if (r.top > win.innerHeight + 120) continue;
                        el.animate([
                            {{ opacity: 0, transform: "translate3d(0, 14px, 0) scale(0.985)" }},
                            {{ opacity: 1, transform: "translate3d(0, 0, 0) scale(1)" }}
                        ], {{
                            duration: 280,
                            delay: Math.min(i * 38, 220),
                            easing: "cubic-bezier(0.22, 1, 0.36, 1)",
                            fill: "backwards"
                        }});
                    }}
                }}

                function checkSwitchAnimations() {{
                    if (win.__steamIntroRunning) return;

                    // Смена главной вкладки
                    var activeTab = doc.querySelector('[data-testid="stTabs"] [role="tab"][aria-selected="true"]');
                    if (activeTab) {{
                        var tabTxt = (activeTab.textContent || "").trim();
                        if (win.__steamActiveTabTxt && win.__steamActiveTabTxt !== tabTxt) {{
                            var panels = doc.querySelectorAll('[data-testid="stTabs"] [role="tabpanel"]');
                            var visiblePanel = null;
                            for (var p = 0; p < panels.length; p++) {{
                                if (panels[p].offsetParent !== null) {{
                                    visiblePanel = panels[p];
                                    break;
                                }}
                            }}
                            if (visiblePanel) {{
                                var targets = visiblePanel.querySelectorAll('.panel-card, .hud-result-card, [data-testid="stMetric"], [data-testid="stVerticalBlockBorderWrapper"]');
                                animateNodesIn(targets);
                            }}
                        }}
                        win.__steamActiveTabTxt = tabTxt;
                    }}

                    // Универсальный поиск контейнера дока (работает в Streamlit 1.35..1.5x)
                    function findDockBox(keyCls, anchorSel) {{
                        var byKey = doc.querySelector("." + keyCls);
                        if (byKey) return byKey;
                        var anc = doc.querySelector(anchorSel);
                        if (!anc) return null;
                        return anc.closest('[data-testid="stVerticalBlockBorderWrapper"]')
                            || anc.closest('[data-testid="stVerticalBlock"]')
                            || anc.parentElement;
                    }}

                    // Смена раздела Аналитической студии
                    var dockBox = findDockBox("st-key-studio_dock", ".studio-dock-anchor");
                    if (dockBox) {{
                        var dockWrap = dockBox.closest('[data-testid="stLayoutWrapper"]')
                            || dockBox.closest('[data-testid="stElementContainer"]')
                            || dockBox;
                        var activeBtn = dockBox.querySelector('button[kind="primary"], [data-testid="stBaseButton-primary"]');
                        if (activeBtn) {{
                            var secTxt = (activeBtn.textContent || "").trim();
                            if (win.__steamActiveStudioTxt && win.__steamActiveStudioTxt !== secTxt) {{
                                var divEl = doc.getElementById("studio-telemetry-divider");
                                if (divEl) {{
                                    divEl.classList.remove("is-pulsing");
                                    void divEl.offsetWidth;
                                    divEl.classList.add("is-pulsing");
                                    if (win.__steamDivTimer) win.clearTimeout(win.__steamDivTimer);
                                    win.__steamDivTimer = win.setTimeout(function() {{
                                        var d = doc.getElementById("studio-telemetry-divider");
                                        if (d) d.classList.remove("is-pulsing");
                                    }}, 760);
                                }}
                                var studioNodes = [];
                                var sib = dockWrap ? dockWrap.nextElementSibling : null;
                                var steps = 0;
                                while (sib && steps < 6) {{
                                    if (sib.querySelectorAll) {{
                                        var found = sib.querySelectorAll('.panel-card, .val-box');
                                        for (var f = 0; f < found.length; f++) studioNodes.push(found[f]);
                                    }}
                                    sib = sib.nextElementSibling;
                                    steps++;
                                }}
                                animateNodesIn(studioNodes);
                            }}
                            win.__steamActiveStudioTxt = secTxt;
                        }}
                    }}
                }}

                // 3d. Подготовка мгновенных SVG-тултипов (перенос <title> -> data-tip)
                function upgradeSvgTooltips() {{
                    var circles = doc.querySelectorAll(".curve-svg circle, .radar-svg circle, .gauge-svg line, .gauge-svg circle, .heatmap-svg rect.hm-cell");
                    for (var i = 0; i < circles.length; i++) {{
                        var c = circles[i];
                        if (c.getAttribute("data-tip")) continue;
                        var t = c.querySelector("title");
                        if (t && t.textContent) {{
                            c.setAttribute("data-tip", t.textContent.trim());
                            t.remove();
                        }}
                    }}
                }}

                // 3e. Лёгкий Scroll Reveal только для блоков ниже видимой области
                function setupScrollReveal() {{
                    if (!win.IntersectionObserver) return;
                    if (!win.__steamScrollObs) {{
                        win.__steamScrollObs = new win.IntersectionObserver(function(entries) {{
                            for (var i = 0; i < entries.length; i++) {{
                                var en = entries[i];
                                if (en.isIntersecting) {{
                                    var tg = en.target;
                                    win.__steamScrollObs.unobserve(tg);
                                    if (tg.getAttribute("data-sr-done") !== "1") {{
                                        tg.setAttribute("data-sr-done", "1");
                                        if (tg.animate) {{
                                            tg.animate([
                                                {{ opacity: 0.15, transform: "translate3d(0, 18px, 0)" }},
                                                {{ opacity: 1, transform: "translate3d(0, 0, 0)" }}
                                            ], {{ duration: 360, easing: "cubic-bezier(0.22, 1, 0.36, 1)" }});
                                        }}
                                    }}
                                }}
                            }}
                        }}, {{ threshold: 0.08 }});
                    }}
                    var cards = doc.querySelectorAll('.panel-card, [data-testid="stMetric"]');
                    var vh = win.innerHeight || 800;
                    for (var j = 0; j < cards.length; j++) {{
                        var card = cards[j];
                        if (card.offsetParent === null) continue;
                        if (card.getAttribute("data-sr-bound") === "1") continue;
                        card.setAttribute("data-sr-bound", "1");
                        var rect = card.getBoundingClientRect();
                        if (rect.top > vh + 24) {{
                            win.__steamScrollObs.observe(card);
                        }} else {{
                            card.setAttribute("data-sr-done", "1");
                        }}
                    }}
                }}

                function patchWidgets() {{
                    if (win.__steamSelfMutating) return;
                    win.__steamSelfMutating = true;
                    try {{
                        ensureAnimatedBg();

                        var tipWraps = doc.querySelectorAll('[data-testid="stWidgetLabel"] [data-testid="stTooltipIcon"]');
                        for (var q = 0; q < tipWraps.length; q++) {{
                            var tw = tipWraps[q];
                            if (tw.getAttribute("data-tip-clean") !== "1") {{
                                tw.style.setProperty("background", "transparent", "important");
                                tw.style.setProperty("background-color", "transparent", "important");
                                tw.style.setProperty("border", "none", "important");
                                tw.style.setProperty("box-shadow", "none", "important");
                                tw.style.setProperty("padding", "0", "important");
                                var inner = tw.querySelectorAll("div, span, button");
                                for (var qi = 0; qi < inner.length; qi++) {{
                                    var ch = inner[qi];
                                    ch.style.setProperty("background", "transparent", "important");
                                    ch.style.setProperty("background-color", "transparent", "important");
                                    ch.style.setProperty("border", "none", "important");
                                    ch.style.setProperty("box-shadow", "none", "important");
                                    ch.style.setProperty("padding", "0", "important");
                                    ch.style.setProperty("outline", "none", "important");
                                }}
                                tw.setAttribute("data-tip-clean", "1");
                            }}
                            var svg = tw.querySelector("svg");
                            if (svg && svg.getAttribute("data-info-swapped") !== "2") {{
                                svg.setAttribute("viewBox", "0 0 24 24");
                                svg.innerHTML = INFO_SVG;
                                svg.setAttribute("data-info-swapped", "2");
                            }}
                        }}

                        var boxes = doc.querySelectorAll('[data-testid="stSelectbox"]');
                        for (var i = 0; i < boxes.length; i++) {{
                            var box = boxes[i];
                            if (box.getAttribute("data-sb-patched") !== "1") {{
                                var nodes = box.querySelectorAll("div, input, button");
                                for (var j = 0; j < nodes.length; j++) {{
                                    var nd = nodes[j];
                                    if (nd.closest && (
                                        nd.closest('[data-testid="stWidgetLabel"]') ||
                                        nd.closest('[data-testid="stTooltipIcon"]') ||
                                        nd.closest('[data-testid="stTooltipHoverTarget"]')
                                    )) continue;
                                    var cs = win.getComputedStyle(nd);
                                    if (BAD_BGS[cs.backgroundColor]) {{
                                        nd.style.setProperty("background-color", INPUT_BG, "important");
                                        nd.style.setProperty("border-color", BORDER, "important");
                                        nd.style.setProperty("border-radius", "12px", "important");
                                        nd.style.setProperty("color", TEXT_COL, "important");
                                    }}
                                }}
                                box.setAttribute("data-sb-patched", "1");
                            }}
                            var selSvgs = box.querySelectorAll("svg:not([data-chev-swapped='1'])");
                            for (var si = 0; si < selSvgs.length; si++) {{
                                var ssvg = selSvgs[si];
                                if (ssvg.closest && (
                                    ssvg.closest('[data-testid="stWidgetLabel"]') ||
                                    ssvg.closest('[data-testid="stTooltipIcon"]') ||
                                    ssvg.closest('[data-testid="stTooltipHoverTarget"]')
                                )) continue;
                                if (ssvg.getAttribute("title") === "Clear value") continue;
                                ssvg.setAttribute("viewBox", "0 0 24 24");
                                ssvg.innerHTML = CHEV_SVG;
                                ssvg.setAttribute("data-chev-swapped", "1");
                            }}
                        }}

                        var lists = doc.querySelectorAll('[role="listbox"], .react-aria-Popover, [data-baseweb="popover"]');
                        for (var k = 0; k < lists.length; k++) {{
                            var lst = lists[k];
                            if (lst.getAttribute("data-lst-patched") !== "1") {{
                                lst.style.setProperty("background-color", DROP_BG, "important");
                                lst.style.setProperty("border-color", BORDER, "important");
                                lst.setAttribute("data-lst-patched", "1");
                            }}
                            var opts = lst.querySelectorAll('[role="option"]:not([data-opt-patched="1"]), li:not([data-opt-patched="1"])');
                            for (var m = 0; m < opts.length; m++) {{
                                var op = opts[m];
                                var ocs = win.getComputedStyle(op);
                                if (BAD_BGS[ocs.backgroundColor]) {{
                                    op.style.setProperty("background-color", DROP_BG, "important");
                                }}
                                op.setAttribute("data-opt-patched", "1");
                            }}
                        }}

                        var tabWraps = doc.querySelectorAll('[data-testid="stTabs"]:not([data-tab-cleaned="1"])');
                        for (var t = 0; t < tabWraps.length; t++) {{
                            var tbw = tabWraps[t];
                            var tl = tbw.querySelector('[role="tablist"]');
                            if (tl) {{
                                tl.style.setProperty("border-bottom-color", BORDER, "important");
                                var bars = tl.parentElement ? tl.parentElement.querySelectorAll("div") : [];
                                for (var b = 0; b < bars.length; b++) {{
                                    var br = bars[b];
                                    if (br.getAttribute("role") === "tablist" || br.getAttribute("role") === "tabpanel") continue;
                                    if (br.classList && br.classList.contains("steam-tab-pill")) continue;
                                    if (br.contains(tl)) continue;
                                    var rect = br.getBoundingClientRect();
                                    if (rect.height > 0 && rect.height <= 4 && rect.width > 16) {{
                                        br.style.setProperty("display", "none", "important");
                                    }}
                                }}
                                tbw.setAttribute("data-tab-cleaned", "1");
                            }}
                        }}

                        checkTabSwitchTrigger();
                        syncSlidingTabPill();
                        upgradeSvgTooltips();
                        animateGaugeNumber();
                        checkIntroTrigger();
                        checkSwitchAnimations();
                        setupScrollReveal();
                    }} catch (err) {{}} finally {{
                        win.__steamSelfMutating = false;
                    }}
                }}

                // 4. Интерактив курсора: спотлайт карточек + параллакс Hero + мгновенные SVG-тултипы
                if (!win.__steamInteractiveBound) {{
                    var tipBox = doc.getElementById("steam-svg-tip");
                    if (!tipBox) {{
                        tipBox = doc.createElement("div");
                        tipBox.id = "steam-svg-tip";
                        win.__steamSelfMutating = true;
                        try {{ doc.body.appendChild(tipBox); }} finally {{ win.__steamSelfMutating = false; }}
                    }}

                    var lastMouseEv = null;
                    var mouseRafPending = false;
                    function processMouseMove() {{
                        mouseRafPending = false;
                        var ev = lastMouseEv;
                        if (!ev) return;
                        var tg = ev.target;
                        // A. Спотлайт карточек
                        var card = tg && tg.closest ? tg.closest(".panel-card, .hud-result-card") : null;
                        if (card) {{
                            var rect = card.getBoundingClientRect();
                            card.style.setProperty("--mx", (ev.clientX - rect.left).toFixed(0) + "px");
                            card.style.setProperty("--my", (ev.clientY - rect.top).toFixed(0) + "px");
                        }}

                        // B. Параллакс и спотлайт Hero-баннера
                        var hero = tg && tg.closest ? tg.closest(".hero-banner") : null;
                        if (hero) {{
                            var hr = hero.getBoundingClientRect();
                            var rx = (ev.clientX - hr.left) / Math.max(hr.width, 1);
                            var ry = (ev.clientY - hr.top) / Math.max(hr.height, 1);
                            hero.style.setProperty("--hx", (ev.clientX - hr.left).toFixed(0) + "px");
                            hero.style.setProperty("--hy", (ev.clientY - hr.top).toFixed(0) + "px");
                            hero.style.setProperty("--hbx", (82 + (rx - 0.5) * 8).toFixed(2) + "%");
                            hero.style.setProperty("--hby", (50 + (ry - 0.5) * 10).toFixed(2) + "%");
                            hero.style.setProperty("--htx", ((rx - 0.5) * -7).toFixed(1) + "px");
                            hero.style.setProperty("--hty", ((ry - 0.5) * -5).toFixed(1) + "px");
                            win.__steamLastHero = hero;
                        }} else if (win.__steamLastHero) {{
                            var lh = win.__steamLastHero;
                            lh.style.setProperty("--hx", "-500px");
                            lh.style.setProperty("--hy", "-500px");
                            lh.style.setProperty("--hbx", "85%");
                            lh.style.setProperty("--hby", "50%");
                            lh.style.setProperty("--htx", "0px");
                            lh.style.setProperty("--hty", "0px");
                            win.__steamLastHero = null;
                        }}

                        // C. Мгновенный SVG-тултип
                        var tipTarget = tg && tg.closest ? tg.closest("[data-tip]") : null;
                        var tBox = doc.getElementById("steam-svg-tip");
                        if (tBox) {{
                            if (tipTarget) {{
                                var txt = tipTarget.getAttribute("data-tip");
                                if (txt) {{
                                    if (tBox.textContent !== txt) tBox.textContent = txt;
                                    var tw = tBox.offsetWidth || 160;
                                    var tx = Math.min(ev.clientX + 14, (win.innerWidth || 1200) - tw - 14);
                                    var ty = Math.max(ev.clientY - 38, 10);
                                    tBox.style.transform = "translate3d(" + tx.toFixed(0) + "px," + ty.toFixed(0) + "px,0) scale(1)";
                                    tBox.classList.add("show");
                                }}
                            }} else if (tBox.classList.contains("show")) {{
                                tBox.classList.remove("show");
                            }}
                        }}
                    }}
                    doc.addEventListener("mousemove", function(ev) {{
                        lastMouseEv = ev;
                        if (!mouseRafPending) {{
                            mouseRafPending = true;
                            win.requestAnimationFrame(processMouseMove);
                        }}
                    }}, {{ passive: true }});

                    // D. Тактильный Ripple-отклик при клике на любую кнопку и вкладку
                    doc.addEventListener("pointerdown", function(ev) {{
                        var btn = ev.target && ev.target.closest ? ev.target.closest(".stButton button, .stDownloadButton button, [role='tab']") : null;
                        if (!btn || btn.disabled) return;
                        var rect = btn.getBoundingClientRect();
                        var size = Math.max(rect.width, rect.height) * 0.85;
                        var rip = doc.createElement("span");
                        rip.className = "steam-ripple";
                        rip.style.width = size.toFixed(0) + "px";
                        rip.style.height = size.toFixed(0) + "px";
                        rip.style.left = (ev.clientX - rect.left - size / 2).toFixed(0) + "px";
                        rip.style.top = (ev.clientY - rect.top - size / 2).toFixed(0) + "px";
                        win.__steamSelfMutating = true;
                        try {{
                            btn.appendChild(rip);
                        }} finally {{
                            win.__steamSelfMutating = false;
                        }}
                        win.setTimeout(function() {{
                            win.__steamSelfMutating = true;
                            try {{
                                if (rip.parentNode) rip.parentNode.removeChild(rip);
                            }} finally {{
                                win.__steamSelfMutating = false;
                            }}
                        }}, 580);
                    }}, {{ passive: true }});

                    // E. Скрытие SVG-тултипа при скролле или уходе курсора с окна
                    function hideSvgTip() {{
                        var tb = doc.getElementById("steam-svg-tip");
                        if (tb && tb.classList.contains("show")) tb.classList.remove("show");
                    }}
                    doc.addEventListener("mouseleave", hideSvgTip, {{ passive: true }});
                    win.addEventListener("scroll", hideSvgTip, true);

                    // F. Мгновенная синхронизация капсулы вкладок при клике, загрузке шрифтов и ресайзе
                    doc.addEventListener("click", function(ev) {{
                        var tabEl = ev.target && ev.target.closest ? ev.target.closest('[data-testid="stTabs"] [role="tab"]') : null;
                        if (tabEl) {{
                            hideSvgTip();
                            win.requestAnimationFrame(function() {{ syncSlidingTabPill(); }});
                            win.setTimeout(function() {{ syncSlidingTabPill(); animateGaugeNumber(); }}, 120);
                        }}
                    }}, true);
                    if (doc.fonts && doc.fonts.ready) {{
                        doc.fonts.ready.then(function() {{
                            if (win.__steamPatchFn) win.__steamPatchFn();
                        }});
                    }}
                    win.addEventListener("resize", function() {{
                        hideSvgTip();
                        if (win.__steamPatchFn) win.__steamPatchFn();
                    }}, {{ passive: true }});

                    win.__steamInteractiveBound = true;
                }}

                // 5. Удержание кнопок «−» и «+» с плавным ускорением и 1 финальным запросом в Streamlit
                if (!win.__steamHoldStepperBound) {{
                    var holdState = null;

                    function getHoldBounds(widgetRoot, inp) {{
                        var minAttr = parseFloat(inp.getAttribute("min"));
                        var maxAttr = parseFloat(inp.getAttribute("max"));
                        var minV = isNaN(minAttr) ? 0 : minAttr;
                        var maxV = isNaN(maxAttr) ? 100000 : maxAttr;
                        var lblEl = widgetRoot ? widgetRoot.querySelector('[data-testid="stWidgetLabel"]') : null;
                        var lbl = lblEl ? (lblEl.textContent || "").toLowerCase() : "";

                        if (isNaN(minAttr) && isNaN(maxAttr)) {{
                            if (lbl.indexOf("команд") !== -1) {{ minV = 1; maxV = 1000; }}
                            else if (lbl.indexOf("язык") !== -1) {{ minV = 1; maxV = 50; }}
                            else if (lbl.indexOf("объём") !== -1 || lbl.indexOf("объем") !== -1) {{ minV = 0.1; maxV = 500; }}
                            else if (lbl.indexOf("цен") !== -1) {{ minV = 0; maxV = 100; }}
                            else if (lbl.indexOf("предзаказ") !== -1 || lbl.indexOf("wishlist") !== -1) {{ minV = 0; maxV = 5000; }}
                            else if (lbl.indexOf("трейлер") !== -1) {{ minV = 0; maxV = 50000; }}
                            else if (lbl.indexOf("бюджет") !== -1) {{ minV = 1; maxV = 100000; }}
                        }}
                        return {{ minV: minV, maxV: maxV }};
                    }}

                    function countDecimals(num) {{
                        var s = String(num);
                        var dot = s.indexOf(".");
                        return dot === -1 ? 0 : Math.min(s.length - dot - 1, 2);
                    }}

                    function setInputNative(inp, valStr) {{
                        var desc = Object.getOwnPropertyDescriptor(win.HTMLInputElement.prototype, "value");
                        if (desc && desc.set) {{
                            desc.set.call(inp, valStr);
                        }} else {{
                            inp.value = valStr;
                        }}
                    }}

                    function stopHold(commit) {{
                        if (!holdState) return;
                        var stObj = holdState;
                        holdState = null;
                        if (stObj.timer) {{
                            win.clearTimeout(stObj.timer);
                            stObj.timer = 0;
                        }}
                        if (stObj.container) stObj.container.classList.remove("steam-hold-active");
                        if (stObj.btn) stObj.btn.classList.remove("steam-hold-active");

                        if (stObj.active && commit && stObj.inp && doc.body.contains(stObj.inp)) {{
                            win.__steamSuppressClickUntil = performance.now() + 380;
                            var finalStr = stObj.decimals > 0
                                ? stObj.curVal.toFixed(stObj.decimals)
                                : String(Math.round(stObj.curVal));
                            try {{
                                if (stObj.inp._valueTracker) {{
                                    stObj.inp._valueTracker.setValue(stObj.origStr);
                                }}
                                setInputNative(stObj.inp, finalStr);
                                stObj.inp.dispatchEvent(new win.Event("input", {{ bubbles: true }}));
                                stObj.inp.dispatchEvent(new win.Event("change", {{ bubbles: true }}));
                                stObj.inp.dispatchEvent(new win.KeyboardEvent("keydown", {{
                                    key: "Enter", code: "Enter", keyCode: 13, which: 13, bubbles: true
                                }}));
                                stObj.inp.dispatchEvent(new win.FocusEvent("blur", {{ bubbles: true }}));
                            }} catch (err) {{}}
                        }}
                    }}

                    doc.addEventListener("pointerdown", function(ev) {{
                        if (ev.pointerType === "mouse" && ev.button !== 0) return;
                        var btn = ev.target && ev.target.closest
                            ? ev.target.closest('[data-testid="stNumberInputStepDown"], [data-testid="stNumberInputStepUp"]')
                            : null;
                        if (!btn || btn.disabled) return;
                        var widgetRoot = btn.closest('[data-testid="stNumberInput"]');
                        if (!widgetRoot) return;
                        var inp = widgetRoot.querySelector("input");
                        if (!inp || inp.disabled) return;

                        stopHold(false);

                        var isUp = btn.getAttribute("data-testid") === "stNumberInputStepUp";
                        var stepAttr = parseFloat(inp.getAttribute("step"));
                        var baseStep = (isNaN(stepAttr) || stepAttr <= 0) ? 1 : stepAttr;
                        var curParsed = parseFloat(String(inp.value).replace(",", "."));
                        var curVal = isNaN(curParsed) ? 0 : curParsed;
                        var bounds = getHoldBounds(widgetRoot, inp);
                        var decimals = Math.max(countDecimals(baseStep), countDecimals(inp.value));
                        if (baseStep >= 1 && Math.abs(curVal - Math.round(curVal)) < 1e-6) {{
                            decimals = 0;
                        }}
                        var container = widgetRoot.querySelector('[data-testid="stNumberInputContainer"]');

                        holdState = {{
                            btn: btn,
                            inp: inp,
                            container: container,
                            dir: isUp ? 1 : -1,
                            baseStep: baseStep,
                            decimals: decimals,
                            minV: bounds.minV,
                            maxV: bounds.maxV,
                            curVal: curVal,
                            origStr: String(inp.value),
                            active: false,
                            startedAt: performance.now(),
                            timer: 0
                        }};

                        function tick() {{
                            if (!holdState) return;
                            var stObj = holdState;
                            if (!stObj.active) {{
                                stObj.active = true;
                                if (stObj.container) stObj.container.classList.add("steam-hold-active");
                                if (stObj.btn) stObj.btn.classList.add("steam-hold-active");
                            }}
                            var dt = performance.now() - stObj.startedAt;
                            var span = stObj.maxV - stObj.minV;
                            var mult = 1;
                            var delay = 92;
                            if (dt > 2400) {{
                                delay = 32;
                                mult = span >= 5000 ? 10 : (span >= 500 ? 5 : 2);
                            }} else if (dt > 1350) {{
                                delay = 44;
                                mult = span >= 2000 ? 5 : (span >= 300 ? 2 : 1);
                            }} else if (dt > 650) {{
                                delay = 62;
                                mult = span >= 5000 ? 2 : 1;
                            }}

                            var rawNext = stObj.curVal + stObj.dir * stObj.baseStep * mult;
                            var nextVal = Math.max(stObj.minV, Math.min(stObj.maxV, rawNext));
                            var pwr = Math.pow(10, stObj.decimals);
                            nextVal = Math.round(nextVal * pwr) / pwr;
                            stObj.curVal = nextVal;

                            var nextStr = stObj.decimals > 0
                                ? nextVal.toFixed(stObj.decimals)
                                : String(Math.round(nextVal));
                            setInputNative(stObj.inp, nextStr);

                            if ((stObj.dir > 0 && nextVal >= stObj.maxV) || (stObj.dir < 0 && nextVal <= stObj.minV)) {{
                                stObj.timer = 0;
                                return;
                            }}
                            stObj.timer = win.setTimeout(tick, delay);
                        }}

                        holdState.timer = win.setTimeout(tick, 260);
                    }}, true);

                    doc.addEventListener("pointerup", function() {{ stopHold(true); }}, true);
                    doc.addEventListener("pointercancel", function() {{ stopHold(true); }}, true);
                    win.addEventListener("blur", function() {{ stopHold(true); }}, true);
                    doc.addEventListener("keydown", function(ev) {{ if (ev.key === "Escape") stopHold(false); }}, true);

                    doc.addEventListener("click", function(ev) {{
                        if (!win.__steamSuppressClickUntil || performance.now() > win.__steamSuppressClickUntil) return;
                        var btn = ev.target && ev.target.closest
                            ? ev.target.closest('[data-testid="stNumberInputStepDown"], [data-testid="stNumberInputStepUp"]')
                            : null;
                        if (btn) {{
                            ev.preventDefault();
                            ev.stopPropagation();
                            ev.stopImmediatePropagation();
                        }}
                    }}, true);

                    win.__steamHoldStepperBound = true;
                }}

                win.__steamPatchScheduled = false;
                win.__steamPatchFn = function() {{
                    if (win.__steamPatchScheduled) return;
                    win.__steamPatchScheduled = true;
                    win.requestAnimationFrame(function() {{
                        win.__steamPatchScheduled = false;
                        patchWidgets();
                    }});
                }};

                var bodyObs = new MutationObserver(function(mutations) {{
                    if (win.__steamSelfMutating) return;
                    var hasRelevant = false;
                    for (var i = 0; i < mutations.length; i++) {{
                        var m = mutations[i];
                        var tg = m.target;
                        if (tg && tg.closest && (
                            tg.closest("#steam-cine-splash") ||
                            tg.closest("#steam-bg-fx") ||
                            tg.closest("#steam-svg-tip") ||
                            tg.closest(".steam-tab-pill") ||
                            tg.closest(".steam-ripple") ||
                            tg.closest(".gauge-num") ||
                            tg.closest(".gauge-fg") ||
                            tg.closest(".gauge-tip") ||
                            tg.closest('[data-testid="stTooltipContent"]') ||
                            tg.closest('[data-baseweb="tooltip"]')
                        )) {{
                            continue;
                        }}
                        if (m.type === "childList" && (m.addedNodes.length > 0 || m.removedNodes.length > 0)) {{
                            hasRelevant = true;
                            break;
                        }}
                        if (m.type === "attributes" && (m.attributeName === "data-seq" || m.attributeName === "aria-selected")) {{
                            hasRelevant = true;
                            break;
                        }}
                    }}
                    if (hasRelevant) win.__steamPatchFn();
                }});
                bodyObs.observe(doc.body, {{ childList: true, subtree: true, attributes: true, attributeFilter: ["data-seq", "aria-selected"] }});
                win.__steamBodyObserver = bodyObs;

                patchWidgets();
                win.setTimeout(patchWidgets, 90);
            }} catch (e) {{}}
        }})();
        </script>
        """
    return "\n".join(
        ln.strip()
        for ln in raw_html.splitlines()
        if ln.strip() and not ln.strip().startswith("//")
    )


def mount_runtime_engine(head_css: str) -> None:
    """Монтирует статичный кешированный iframe-движок (не пересобирает строку на кликах)."""
    components.html(_build_runtime_engine_html(head_css), height=0)


@st.cache_resource
def load_bundle():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


def make_row_key(row_dict: dict) -> tuple:
    """Устойчивый ключ для кеширования ML-расчётов при кликах по вкладкам и студии."""
    items = []
    for k in sorted(row_dict.keys()):
        v = row_dict[k]
        if isinstance(v, (float, np.floating)) and np.isnan(v):
            items.append((k, None))
        else:
            items.append((k, v))
    return tuple(items)


def _get_pred_cache_entry(row_key: tuple) -> dict:
    """LRU-кеш до 24 уникальных конфигураций игры (мгновенное переключение пресетов, А/Б и истории)."""
    pool = st.session_state.get("_pred_cache_lru")
    if not isinstance(pool, dict):
        pool = {}
        st.session_state["_pred_cache_lru"] = pool
    entry = pool.pop(row_key, None)
    if entry is None:
        entry = {}
    pool[row_key] = entry
    while len(pool) > 24:
        oldest_key = next(iter(pool))
        pool.pop(oldest_key, None)
    return entry


def get_cached_prediction(bundle: dict, row_dict: dict, row_key: tuple) -> dict:
    """Кеширует прогноз ансамбля в LRU-кеше session_state."""
    entry = _get_pred_cache_entry(row_key)
    if "pred" not in entry:
        entry["pred"] = predict_single(bundle, row_dict)
    return entry["pred"]


def get_cached_factors(bundle: dict, row_dict: dict, row_key: tuple, current_prob: float) -> pd.DataFrame:
    entry = _get_pred_cache_entry(row_key)
    if "factors" not in entry:
        entry["factors"] = explain_factors(bundle, row_dict, current_prob)
    return entry["factors"]


def get_cached_factors_html(bundle: dict, row_dict: dict, row_key: tuple, current_prob: float) -> str:
    entry = _get_pred_cache_entry(row_key)
    if "factors_html" not in entry:
        df_f = get_cached_factors(bundle, row_dict, row_key, current_prob)
        entry["factors_html"] = render_factors_html(df_f)
    return entry["factors_html"]


def get_cached_benches(bundle: dict, row_key: tuple, genre: str, price_usd: float, eff_wish: float, eff_trailer: float) -> dict:
    entry = _get_pred_cache_entry(row_key)
    if "benches" not in entry:
        entry["benches"] = compute_genre_benchmarks(bundle, genre, price_usd, eff_wish, eff_trailer)
    return entry["benches"]


def get_cached_whatif(bundle: dict, row_dict: dict, row_key: tuple, current_prob: float) -> list[dict]:
    entry = _get_pred_cache_entry(row_key)
    if "whatif" not in entry:
        entry["whatif"] = compute_what_if(bundle, row_dict, current_prob)
    return entry["whatif"]


def get_cached_curves(bundle: dict, row_dict: dict, row_key: tuple, eff_wish: float) -> tuple[dict, dict]:
    entry = _get_pred_cache_entry(row_key)
    if "curves" not in entry:
        entry["curves"] = compute_sensitivity_curves(bundle, row_dict, eff_wish)
    return entry["curves"]


def get_cached_goal_targets(
    bundle: dict,
    row_dict: dict,
    row_key: tuple,
    current_prob: float,
    thr_prob: float,
    eff_wish: float,
    eff_trailer: float,
) -> dict:
    entry = _get_pred_cache_entry(row_key)
    if "goal_targets" not in entry:
        entry["goal_targets"] = compute_goal_targets(bundle, row_dict, current_prob, thr_prob, eff_wish, eff_trailer)
    return entry["goal_targets"]


def get_cached_heatmap_2d(
    bundle: dict,
    row_dict: dict,
    row_key: tuple,
    cur_price: float,
    eff_wish: float,
) -> dict:
    entry = _get_pred_cache_entry(row_key)
    if "heatmap_2d" not in entry:
        entry["heatmap_2d"] = compute_heatmap_2d(bundle, row_dict, cur_price, eff_wish)
    return entry["heatmap_2d"]


def get_cached_analogs(
    market_data: dict | None,
    row_dict: dict,
    row_key: tuple,
    eff_wish: float,
    eff_trailer: float,
) -> dict | None:
    if market_data is None:
        return None
    entry = _get_pred_cache_entry(row_key)
    if "analogs" not in entry:
        entry["analogs"] = find_market_analogs(market_data, row_dict, eff_wish, eff_trailer, k=5)
    return entry["analogs"]


def validate_game_input(row_dict: dict) -> tuple[list[str], list[str]]:
    """Явная валидация входных признаков по физическим и бизнес-правилам."""
    errors = []
    warns = []

    team = row_dict.get("Размер команды")
    price = row_dict.get(P_COL)
    langs = row_dict.get("Количество поддерживаемых языков")
    size_gb = row_dict.get("Размер игры (ГБ)")
    wish = row_dict.get(W_COL)
    trailer = row_dict.get(T_COL)
    budget = row_dict.get(B_COL)
    indie = row_dict.get("Инди-игра", 0)

    if team is None or pd.isna(team) or team < 1 or team > 1000:
        errors.append("Размер команды должен быть в диапазоне 1–1000 чел.")
    if price is None or pd.isna(price) or price < 0 or price > 100:
        errors.append("Цена после конвертации в USD должна быть в диапазоне $0–$100.")
    if langs is None or pd.isna(langs) or langs < 1 or langs > 50:
        errors.append("Количество языков должно быть в диапазоне 1–50 шт.")
    if size_gb is None or pd.isna(size_gb) or size_gb <= 0 or size_gb > 500:
        errors.append("Объём игры должен быть в диапазоне 0.1–500 ГБ.")
    if not pd.isna(wish) and (wish < 0 or wish > 5000):
        errors.append("Предзаказы должны быть в диапазоне 0–5000 тыс. шт.")
    if not pd.isna(trailer) and (trailer < 0 or trailer > 50000):
        errors.append("Просмотры трейлера должны быть в диапазоне 0–50000 тыс.")
    if not pd.isna(budget) and (budget <= 0 or budget > 100000):
        errors.append("Бюджет издателя должен быть в диапазоне 1–100000 тыс. $.")

    if not pd.isna(wish) and not pd.isna(trailer) and wish > trailer and wish > 5:
        warns.append("Предзаказов больше, чем просмотров трейлера — проверьте, что оба значения введены в тысячах.")
    if indie == 1 and not pd.isna(team) and team > 100:
        warns.append(f"Указан статус «Инди-проект» при команде {int(team)} чел. — обычно инди-студии меньше.")
    if pd.isna(wish) and pd.isna(trailer):
        warns.append("Предзаказы и просмотры трейлера не указаны — для расчёта использована базовая оценка по параметрам игры (точность прогноза ниже).")
    elif pd.isna(wish):
        warns.append("Предзаказы не указаны — для расчёта использована базовая оценка по параметрам игры (точность чуть ниже).")

    return errors, warns


def compute_genre_benchmarks(bundle: dict, genre: str, price_usd: float, wish_val: float, trailer_val: float) -> dict:
    """Позиция игры внутри своего жанра (перцентиль и медиана жанра из train)."""
    gs = bundle.get("genre_stats", {})
    out = {}
    for short, raw_val, is_log in [
        ("wish", wish_val, True),
        ("trailer", trailer_val, True),
        ("price", price_usd, False),
    ]:
        st_block = gs.get(short)
        if not st_block:
            continue
        info = st_block["per_genre"].get(str(genre), st_block["global"])
        arr = info["sorted"]
        val_cmp = float(np.log(max(raw_val, 0.05))) if is_log else float(raw_val)
        pct = float(np.clip(np.searchsorted(arr, val_cmp, side="right") / max(len(arr), 1), 0.0, 1.0)) * 100.0
        med_raw = float(np.exp(info["median"])) if is_log else float(info["median"])
        out[short] = {"pct": pct, "median": med_raw}
    return out


def compute_model_consensus(models_dict: dict) -> tuple[str, str, float, str]:
    """Оценивает надёжность прогноза по разбросу оценок 4 моделей ансамбля."""
    vals = np.array(list(models_dict.values()), dtype=float) * 100.0
    spread = float(vals.max() - vals.min()) if len(vals) > 1 else 0.0
    if spread <= 10.0:
        return "Высокая", "badge-green", spread, "Все 4 модели дали близкий прогноз"
    if spread <= 22.0:
        return "Средняя", "badge-amber", spread, "Умеренный разброс между 4 моделями"
    return "Низкая", "badge-red", spread, "Модели разошлись в оценках"


def format_market_ratio_label(prob_pct: float, base_pct: float) -> str:
    """Понятное сравнение вероятности хита игры со средним по рынку Steam (20%)."""
    base_safe = max(float(base_pct), 1.0)
    ratio = float(prob_pct) / base_safe
    if ratio >= 1.15:
        return f"Выше в {ratio:.1f}×"
    if ratio <= 0.85:
        if prob_pct < 1.0:
            return "Сильно ниже"
        return f"Ниже в {base_safe / max(float(prob_pct), 0.1):.1f}×"
    return "На уровне рынка"


def render_hud_gauge_svg(
    prob: float,
    thr: float,
    ring_color: str,
    zone_glow: str,
    start_prob: float | None = None,
) -> str:
    """Крупный HUD-циферблат (196 px) с честным плавным наполнением дуги и маркером порога хита."""
    cx, cy = 80.0, 80.0
    r_main = 58.0
    circ = 2.0 * math.pi * r_main
    p_target = min(max(float(prob), 0.0), 1.0)
    p_start = p_target if start_prob is None else min(max(float(start_prob), 0.0), 1.0)
    ring_offset = circ * (1.0 - p_start)

    tip_ang = -math.pi / 2.0 + 2.0 * math.pi * p_start
    tip_x = cx + r_main * math.cos(tip_ang)
    tip_y = cy + r_main * math.sin(tip_ang)
    tip_op = "1" if p_start > 0.005 else "0"

    ticks = []
    for frac in [0.0, 0.25, 0.50, 0.75]:
        ang = -math.pi / 2.0 + 2.0 * math.pi * frac
        x1, y1 = cx + 68.0 * math.cos(ang), cy + 68.0 * math.sin(ang)
        x2, y2 = cx + 74.0 * math.cos(ang), cy + 74.0 * math.sin(ang)
        ticks.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="rgba(255,255,255,0.14)" stroke-width="1.4" stroke-linecap="round"/>'
        )

    thr_ang = -math.pi / 2.0 + 2.0 * math.pi * min(max(thr, 0.01), 0.99)
    tx1, ty1 = cx + 49.0 * math.cos(thr_ang), cy + 49.0 * math.sin(thr_ang)
    tx2, ty2 = cx + 72.5 * math.cos(thr_ang), cy + 72.5 * math.sin(thr_ang)
    thr_pct = thr * 100.0

    return (
        f'<svg class="gauge-svg" viewBox="0 0 160 160" xmlns="http://www.w3.org/2000/svg">'
        f'<circle class="gauge-outer-dash" cx="80" cy="80" r="71"></circle>'
        f'{"".join(ticks)}'
        f'<circle class="gauge-inner-ring" cx="80" cy="80" r="48.5"></circle>'
        f'<g class="gauge-ring-rot">'
        f'<circle class="gauge-bg" cx="80" cy="80" r="58"></circle>'
        f'<circle class="gauge-fg" cx="80" cy="80" r="58" stroke="{ring_color}" '
        f'data-start="{p_start * 100.0:.2f}" data-target="{p_target * 100.0:.2f}" '
        f'stroke-dashoffset="{ring_offset:.2f}" style="filter: drop-shadow(0 0 9px {zone_glow});"></circle>'
        f'</g>'
        f'<circle class="gauge-tip" cx="{tip_x:.2f}" cy="{tip_y:.2f}" r="4.6" fill="#f4f4f6" '
        f'stroke="{ring_color}" stroke-width="2.2" opacity="{tip_op}" '
        f'style="filter: drop-shadow(0 0 8px {ring_color});"></circle>'
        f'<line x1="{tx1:.1f}" y1="{ty1:.1f}" x2="{tx2:.1f}" y2="{ty2:.1f}" '
        f'stroke="#f4f4f6" stroke-width="2.6" stroke-linecap="round">'
        f'<title>Порог хита: {thr_pct:.0f}%</title></line>'
        f'<circle cx="{tx2:.1f}" cy="{ty2:.1f}" r="3.4" fill="#f4f4f6" stroke="#12141a" stroke-width="1.4">'
        f'<title>Порог хита: {thr_pct:.0f}%</title></circle>'
        f'</svg>'
    )

def compute_radar_axes(
    bundle: dict,
    genre: str,
    benches: dict,
    row_dict: dict,
    eff_wish: float,
    eff_trailer: float,
) -> list[dict]:
    """5-осевой профиль проекта (0–100) против медианы жанра/рынка."""
    base = bundle.get("baseline_game", {})
    w_pct = float(benches.get("wish", {}).get("pct", 50.0))
    w_med = float(benches.get("wish", {}).get("median", 20.0))
    t_pct = float(benches.get("trailer", {}).get("pct", 50.0))
    t_med = float(benches.get("trailer", {}).get("median", 60.0))
    p_pct = float(benches.get("price", {}).get("pct", 50.0))
    p_med = float(benches.get("price", {}).get("median", 19.99))

    langs = float(row_dict.get("Количество поддерживаемых языков", 8.0))
    base_langs = float(base.get("Количество поддерживаемых языков", 8.0))
    langs_score = float(np.clip(langs / max(base_langs * 2.0, 14.0) * 100.0, 8.0, 100.0))
    langs_med_score = float(np.clip(base_langs / max(base_langs * 2.0, 14.0) * 100.0, 8.0, 100.0))

    team = float(row_dict.get("Размер команды", 15.0))
    size_gb = float(row_dict.get("Размер игры (ГБ)", 10.0))
    base_team = max(float(base.get("Размер команды", 15.0)), 1.0)
    base_size = max(float(base.get("Размер игры (ГБ)", 10.0)), 0.5)
    scale_game = 0.5 * (math.log1p(team) / math.log1p(250.0)) + 0.5 * (math.log1p(size_gb) / math.log1p(80.0))
    scale_base = 0.5 * (math.log1p(base_team) / math.log1p(250.0)) + 0.5 * (math.log1p(base_size) / math.log1p(80.0))
    scale_score = float(np.clip(scale_game * 100.0, 8.0, 100.0))
    scale_med_score = float(np.clip(scale_base * 100.0, 8.0, 100.0))

    return [
        {
            "label": "Предзаказы",
            "val": w_pct,
            "med": 50.0,
            "detail": f"{eff_wish:.1f} тыс. · выше, чем у {w_pct:.0f}% игр жанра (в среднем {w_med:.1f} тыс.)",
        },
        {
            "label": "Трейлер",
            "val": t_pct,
            "med": 50.0,
            "detail": f"{eff_trailer:.0f} тыс. · выше, чем у {t_pct:.0f}% игр жанра (в среднем {t_med:.0f} тыс.)",
        },
        {
            "label": "Ценовой сегмент",
            "val": p_pct,
            "med": 50.0,
            "detail": f"${float(row_dict.get(P_COL, 0.0)):.2f} · выше, чем у {p_pct:.0f}% игр жанра (в среднем ${p_med:.2f})",
        },
        {
            "label": "Локализация",
            "val": langs_score,
            "med": langs_med_score,
            "detail": f"{int(langs)} яз. (база рынка: {int(base_langs)} яз.)",
        },
        {
            "label": "Масштаб проекта",
            "val": scale_score,
            "med": scale_med_score,
            "detail": f"{int(team)} чел. · {size_gb:.1f} ГБ (база: {int(base_team)} чел. · {base_size:.1f} ГБ)",
        },
    ]


def render_svg_radar(axes: list[dict]) -> str:
    """Чистый анимированный 5-осевой SVG-радар (Текущий проект vs Медиана жанра)."""
    W, H = 380, 300
    cx, cy, R = 190.0, 150.0, 102.0
    n = len(axes)
    angles = [-math.pi / 2.0 + 2.0 * math.pi * i / n for i in range(n)]

    def pt(val_pct: float, ang: float) -> tuple[float, float]:
        r = (max(min(val_pct, 100.0), 4.0) / 100.0) * R
        return cx + r * math.cos(ang), cy + r * math.sin(ang)

    rings = []
    for lv in [25, 50, 75, 100]:
        pts = [pt(lv, a) for a in angles]
        p_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        stroke_col = "rgba(251,146,60,0.34)" if lv == 50 else "rgba(255,255,255,0.11)"
        rings.append(f'<polygon points="{p_str}" fill="none" stroke="{stroke_col}" stroke-width="1"/>')

    spokes = []
    labels = []
    for ax, a in zip(axes, angles):
        ex, ey = pt(100.0, a)
        spokes.append(
            f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" stroke="rgba(255,255,255,0.12)" stroke-width="1"/>'
        )
        lx = cx + (R + 22.0) * math.cos(a)
        ly = cy + (R + 18.0) * math.sin(a)
        anchor = "middle"
        if math.cos(a) > 0.25:
            anchor = "start"
        elif math.cos(a) < -0.25:
            anchor = "end"
        labels.append(
            f'<text x="{lx:.1f}" y="{ly + 4:.1f}" text-anchor="{anchor}" fill="#d4d4d8" font-size="11.5" font-weight="600">'
            f'{html.escape(ax["label"])}</text>'
        )

    med_pts = [pt(ax["med"], a) for ax, a in zip(axes, angles)]
    med_poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in med_pts)

    game_pts = [pt(ax["val"], a) for ax, a in zip(axes, angles)]
    game_poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in game_pts)

    dots = []
    for ax, (gx, gy) in zip(axes, game_pts):
        dots.append(
            f'<circle cx="{gx:.1f}" cy="{gy:.1f}" r="4.5" fill="#fb923c" stroke="#f4f4f6" stroke-width="1.6">'
            f'<title>{html.escape(ax["label"])}: {html.escape(ax["detail"])}</title></circle>'
        )

    return (
        f'<div class="radar-wrap">'
        f'<svg class="radar-svg" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">'
        f'<defs>'
        f'<linearGradient id="radar-fill" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0%" stop-color="#fb923c" stop-opacity="0.38"/>'
        f'<stop offset="100%" stop-color="#f59e0b" stop-opacity="0.20"/>'
        f'</linearGradient>'
        f'</defs>'
        f'{"".join(rings)}'
        f'{"".join(spokes)}'
        f'<polygon points="{med_poly}" fill="rgba(255,255,255,0.05)" stroke="#a1a1aa" stroke-width="1.6" stroke-dasharray="5 4"/>'
        f'<polygon class="radar-poly-game" points="{game_poly}" fill="url(#radar-fill)" stroke="#fb923c" stroke-width="2.4"/>'
        f'{"".join(dots)}'
        f'{"".join(labels)}'
        f'</svg></div>'
        f'<div class="radar-legend">'
        f'<span><span class="radar-dot" style="background:#fb923c;"></span>Текущий проект</span>'
        f'<span><span class="radar-dot" style="background:#a1a1aa;"></span>Среднее по жанру / рынку</span>'
        f'</div>'
    )


def build_executive_report_html(
    row_dict: dict,
    pred_res: dict,
    df_exp: pd.DataFrame,
    badge_txt: str,
    verdict_txt: str,
    thr_pct: float,
    price_usd: float,
    na_wish: bool,
    na_trailer: bool,
    ens_auc: float = 0.89394,
    pub_lb: float = 0.87370,
    benches: dict | None = None,
    snap_a: dict | None = None,
) -> str:
    """Генерирует автономный HTML-отчёт для издателя с A4 PDF-вёрсткой (@media print), SVG-кольцом и шкалами факторов."""
    prob_val = float(pred_res["prob"])
    prob_pct = prob_val * 100.0
    now_str = datetime.datetime.now().strftime("%d.%m.%Y %H:%M")
    wish_str = f"Пропуск (оценка ~{pred_res['imputed_wish']:.1f} тыс.)" if na_wish else f"{float(row_dict[W_COL]):.1f} тыс."
    tr_str = f"Пропуск (оценка ~{pred_res['imputed_trailer']:.1f} тыс.)" if na_trailer else f"{float(row_dict[T_COL]):.0f} тыс."
    mp_str = "Да" if row_dict.get("Многопользовательский режим", 0) else "Нет"
    ea_str = "Да" if row_dict.get("Ранний доступ", 0) else "Нет"
    ctrl_str = "Да" if row_dict.get("Поддержка контроллеров", 0) else "Нет"
    indie_str = "Инди" if row_dict.get("Инди-игра", 0) else "AA / AAA"
    cons_lbl, _, cons_spread, _ = compute_model_consensus(pred_res["models"])

    # Компактное статичное SVG-кольцо Hit Score для PDF
    r_svg = 42.0
    circ_svg = 2.0 * math.pi * r_svg
    clamped_p = min(max(prob_val, 0.0), 1.0)
    dash_off = circ_svg * (1.0 - clamped_p)
    ring_col = "#10b981" if prob_val >= 0.50 else ("#f59e0b" if prob_val >= 0.25 else "#ef4444")
    thr_ang = -math.pi / 2.0 + 2.0 * math.pi * min(max(thr_pct / 100.0, 0.01), 0.99)
    tx1, ty1 = 56.0 + 35.0 * math.cos(thr_ang), 56.0 + 35.0 * math.sin(thr_ang)
    tx2, ty2 = 56.0 + 49.0 * math.cos(thr_ang), 56.0 + 49.0 * math.sin(thr_ang)
    pdf_gauge_svg = (
        f'<svg class="pdf-gauge" width="112" height="112" viewBox="0 0 112 112" xmlns="http://www.w3.org/2000/svg">'
        f'<circle cx="56" cy="56" r="{r_svg:.1f}" fill="none" stroke="rgba(161,161,170,0.22)" stroke-width="9"/>'
        f'<circle cx="56" cy="56" r="{r_svg:.1f}" fill="none" stroke="{ring_col}" stroke-width="9" '
        f'stroke-linecap="round" stroke-dasharray="{circ_svg:.2f}" stroke-dashoffset="{dash_off:.2f}" '
        f'transform="rotate(-90 56 56)"/>'
        f'<line x1="{tx1:.1f}" y1="{ty1:.1f}" x2="{tx2:.1f}" y2="{ty2:.1f}" stroke="#71717a" stroke-width="2.2" stroke-linecap="round"/>'
        f'<text x="56" y="54" text-anchor="middle" class="svg-num" font-size="20" font-weight="800">{prob_pct:.1f}%</text>'
        f'<text x="56" y="70" text-anchor="middle" class="svg-sub" font-size="9" font-weight="700" letter-spacing="1.2">HIT SCORE</text>'
        f'</svg>'
    )

    # Горизонтальные шкалы факторов
    max_abs_f = max(float(df_exp["Влияние"].abs().max()), 5.0) if len(df_exp) > 0 else 5.0
    factor_rows_list = []
    for _, r in df_exp.iterrows():
        val_f = float(r["Влияние"])
        bar_w = min((abs(val_f) / max_abs_f) * 48.0, 48.0)
        if val_f >= 0.05:
            bar_left = 50.0
            bar_cls = "fbar-pos"
            num_cls = "pos"
        elif val_f <= -0.05:
            bar_left = 50.0 - bar_w
            bar_cls = "fbar-neg"
            num_cls = "neg"
        else:
            bar_left = 50.0
            bar_w = 0.0
            bar_cls = "fbar-neu"
            num_cls = ""
        factor_rows_list.append(
            f'<tr>'
            f'<td style="width:38%;">{html.escape(str(r["Фактор"]))}</td>'
            f'<td style="width:44%;"><div class="ftrack"><span class="fzero"></span>'
            f'<span class="fbar {bar_cls}" style="left:{bar_left:.1f}%;width:{bar_w:.1f}%;"></span></div></td>'
            f'<td class="num {num_cls}" style="width:18%;">{val_f:+.1f}%</td>'
            f'</tr>'
        )
    factor_rows = "".join(factor_rows_list)

    model_rows = "".join(
        f'<tr><td>{html.escape(MODEL_DISPLAY.get(k, k))}</td><td class="num">{v * 100:.1f}%</td></tr>'
        for k, v in pred_res["models"].items()
    )

    bench_block = ""
    if benches:
        b_chips = []
        genre_esc = html.escape(str(row_dict.get("Жанр", "")))
        if "wish" in benches:
            bw = benches["wish"]
            b_chips.append(f'<span class="bchip">Предзаказы в {genre_esc}: <b>выше, чем у {bw["pct"]:.0f}% игр</b> (в среднем {bw["median"]:.1f} тыс.)</span>')
        if "price" in benches:
            bp = benches["price"]
            b_chips.append(f'<span class="bchip">Цена в {genre_esc}: <b>выше, чем у {bp["pct"]:.0f}% игр</b> (в среднем ${bp["median"]:.2f})</span>')
        if "trailer" in benches:
            bt = benches["trailer"]
            b_chips.append(f'<span class="bchip">Трейлер в {genre_esc}: <b>выше, чем у {bt["pct"]:.0f}% игр</b> (в среднем {bt["median"]:.0f} тыс.)</span>')
        if b_chips:
            bench_block = f'<div class="bench-strip section">{"".join(b_chips)}</div>'

    ab_block = ""
    if snap_a and isinstance(snap_a, dict) and "prob" in snap_a:
        a_pct = float(snap_a["prob"]) * 100.0
        diff_ab = prob_pct - a_pct
        diff_cls = "pos" if diff_ab >= 0.05 else ("neg" if diff_ab <= -0.05 else "")
        ab_block = (
            '<div class="section" style="margin-top:14px;">'
            '<h2>Сравнение с закреплённым Вариантом А</h2>'
            '<table>'
            f'<tr><td>Вариант А ({html.escape(str(snap_a.get("label", "Эталон")))} · {html.escape(str(snap_a.get("time", "")))})</td><td class="num">{a_pct:.1f}%</td></tr>'
            f'<tr><td>Текущий проект (Вариант Б)</td><td class="num">{prob_pct:.1f}%</td></tr>'
            f'<tr><td><b>Прирост Б − А</b></td><td class="num {diff_cls}"><b>{diff_ab:+.1f}%</b></td></tr>'
            '</table></div>'
        )

    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>Steam Hit Prediction — Отчёт издателю</title>
<style>
@page {{ size: A4 portrait; margin: 12mm; }}
* {{ box-sizing: border-box; }}
body {{
    font-family: 'Segoe UI', -apple-system, Arial, sans-serif;
    background: #090a0d;
    color: #f4f4f6;
    margin: 0;
    padding: 24px;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
}}
.wrap {{
    max-width: 840px;
    margin: 0 auto;
    background: #12141a;
    border: 1px solid #272a33;
    border-radius: 18px;
    padding: 24px 30px;
}}
.top-bar {{
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 16px;
}}
.print-actions {{
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 4px;
}}
.print-btn {{
    background: linear-gradient(135deg, #fb923c, #f59e0b);
    color: #0b0c10;
    border: none;
    border-radius: 10px;
    padding: 9px 16px;
    font-size: 13px;
    font-weight: 700;
    cursor: pointer;
    white-space: nowrap;
}}
.print-btn:hover {{ filter: brightness(1.08); }}
.print-hint {{ font-size: 11px; color: #a1a1aa; }}
.kicker {{ font-size: 11px; letter-spacing: 0.14em; text-transform: uppercase; color: #fb923c; font-weight: 700; }}
h1 {{ margin: 5px 0 5px; font-size: 22px; line-height: 1.2; }}
.meta {{ color: #a1a1aa; font-size: 12.5px; margin-bottom: 14px; }}
.hero {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 18px;
    background: #181b22;
    border: 1px solid #272a33;
    border-radius: 14px;
    padding: 14px 18px;
    margin-bottom: 14px;
}}
.hero-left {{
    display: flex;
    align-items: center;
    gap: 16px;
}}
.pdf-gauge {{ flex-shrink: 0; }}
.svg-num {{ fill: #f4f4f6; }}
.svg-sub {{ fill: #a1a1aa; }}
.score {{ font-size: 32px; font-weight: 800; color: #fb923c; line-height: 1.05; }}
.sub-score {{ font-size: 12px; color: #d4d4d8; margin-top: 4px; line-height: 1.4; }}
.badge {{
    display: inline-block;
    padding: 6px 14px;
    border-radius: 999px;
    background: rgba(251, 146, 60, 0.15);
    border: 1px solid #fb923c;
    font-weight: 700;
    font-size: 12.5px;
    white-space: nowrap;
}}
.bench-strip {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 12px;
}}
.bchip {{
    background: #181b22;
    border: 1px solid #272a33;
    border-radius: 999px;
    padding: 4px 11px;
    font-size: 11.5px;
    color: #a1a1aa;
}}
.bchip b {{ color: #f4f4f6; }}
.verdict {{
    background: #1d1814;
    border-left: 4px solid #fb923c;
    border-radius: 10px;
    padding: 11px 15px;
    margin-bottom: 15px;
    line-height: 1.48;
    font-size: 13px;
}}
.grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
.section {{ break-inside: avoid; page-break-inside: avoid; }}
h2 {{ font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.08em; color: #fb923c; margin: 0 0 7px; }}
table {{
    width: 100%;
    border-collapse: collapse;
    background: #181b22;
    border: 1px solid #272a33;
    border-radius: 10px;
    overflow: hidden;
    font-size: 12px;
}}
td {{ padding: 6px 10px; border-bottom: 1px solid #272a33; }}
tr:last-child td {{ border-bottom: none; }}
td.num {{ text-align: right; font-weight: 700; font-variant-numeric: tabular-nums; white-space: nowrap; }}
td.pos {{ color: #34d399; }}
td.neg {{ color: #f87171; }}
.ftrack {{
    position: relative;
    height: 8px;
    background: rgba(255, 255, 255, 0.09);
    border-radius: 4px;
    width: 100%;
}}
.fzero {{
    position: absolute;
    left: 50%;
    top: -1px;
    bottom: -1px;
    width: 1.5px;
    background: #71717a;
}}
.fbar {{
    position: absolute;
    top: 0;
    height: 100%;
    border-radius: 4px;
}}
.fbar-pos {{ background: #10b981; }}
.fbar-neg {{ background: #ef4444; }}
.fbar-neu {{ background: #a1a1aa; }}
.foot {{ margin-top: 16px; font-size: 11px; color: #a1a1aa; text-align: right; border-top: 1px solid #272a33; padding-top: 8px; }}
@media print {{
    body {{ background: #ffffff !important; color: #111318 !important; padding: 0 !important; }}
    .no-print {{ display: none !important; }}
    .wrap {{
        max-width: 100% !important;
        background: #ffffff !important;
        border: none !important;
        border-radius: 0 !important;
        padding: 0 !important;
    }}
    .kicker, h2 {{ color: #c2410c !important; }}
    .meta, .foot {{ color: #52525b !important; }}
    .hero {{
        background: #fafaf9 !important;
        border: 1px solid #d4d4d8 !important;
        padding: 12px 16px !important;
    }}
    .svg-num {{ fill: #111318 !important; }}
    .svg-sub {{ fill: #52525b !important; }}
    .score {{ color: #c2410c !important; }}
    .sub-score {{ color: #3f3f46 !important; }}
    .badge {{
        background: #fff7ed !important;
        color: #c2410c !important;
        border-color: #ea580c !important;
    }}
    .bchip {{
        background: #f5f5f4 !important;
        border-color: #d4d4d8 !important;
        color: #52525b !important;
    }}
    .bchip b {{ color: #111318 !important; }}
    .verdict {{
        background: #f5f5f4 !important;
        color: #111318 !important;
        border-left-color: #c2410c !important;
    }}
    table {{
        background: #ffffff !important;
        border: 1px solid #d4d4d8 !important;
    }}
    td {{ border-bottom: 1px solid #e4e4e7 !important; color: #111318 !important; padding: 5.5px 9px !important; }}
    td.pos {{ color: #047857 !important; }}
    td.neg {{ color: #b91c1c !important; }}
    .ftrack {{ background: #e4e4e7 !important; }}
    .fzero {{ background: #71717a !important; }}
    .fbar-pos {{ background: #059669 !important; }}
    .fbar-neg {{ background: #dc2626 !important; }}
    .foot {{ border-top-color: #d4d4d8 !important; }}
}}
</style>
</head>
<body>
<div class="wrap">
  <div class="top-bar">
    <div>
      <div class="kicker">СИБИНТЕК-СОФТ × СГТУ · Steam Hit Prediction</div>
      <h1>Отчёт оценки коммерческого потенциала релиза</h1>
    </div>
    <div class="print-actions no-print">
      <button class="print-btn" onclick="window.print()">Печать / Сохранить в PDF</button>
      <span class="print-hint">Ctrl+P → «Сохранить как PDF» (A4)</span>
    </div>
  </div>
  <div class="meta">Сформирован: {now_str} · Жанр: {html.escape(str(row_dict['Жанр']))} · Движок: {html.escape(str(row_dict['Игровой движок']))} · Цена: ${price_usd:.2f}</div>
  <div class="hero section">
    <div class="hero-left">
      {pdf_gauge_svg}
      <div>
        <div style="font-size:11px;color:#a1a1aa;text-transform:uppercase;font-weight:700;">Вероятность статуса «Хит»</div>
        <div class="score">{prob_pct:.1f}%</div>
        <div class="sub-score">Порог статуса «Хит»: {thr_pct:.0f}% · Итог: <b>{"Потенциальный хит" if prob_pct >= thr_pct else "Вне зоны хита"}</b><br>Надёжность прогноза (4 модели): {html.escape(cons_lbl)} (разброс {cons_spread:.1f}%)</div>
      </div>
    </div>
    <div class="badge">{html.escape(badge_txt)}</div>
  </div>
  {bench_block}
  <div class="verdict section">{html.escape(verdict_txt)}</div>
  <div class="grid section">
    <div>
      <h2>Ключевые параметры проекта</h2>
      <table>
        <tr><td>Жанр / Движок</td><td class="num">{html.escape(str(row_dict['Жанр']))} · {html.escape(str(row_dict['Игровой движок']))}</td></tr>
        <tr><td>Формат / Цена</td><td class="num">{indie_str} · ${price_usd:.2f}</td></tr>
        <tr><td>Команда / Объём</td><td class="num">{int(row_dict['Размер команды'])} чел. · {float(row_dict['Размер игры (ГБ)']):.1f} ГБ</td></tr>
        <tr><td>Локализация / Фичи</td><td class="num">{int(row_dict['Количество поддерживаемых языков'])} яз. · МП: {mp_str} · EA: {ea_str} · Пад: {ctrl_str}</td></tr>
        <tr><td>Предзаказы</td><td class="num">{html.escape(wish_str)}</td></tr>
        <tr><td>Просмотры трейлера</td><td class="num">{html.escape(tr_str)}</td></tr>
      </table>
    </div>
    <div>
      <h2>Прогноз 4 базовых моделей</h2>
      <table>{model_rows}</table>
    </div>
  </div>
  <div class="section" style="margin-top:14px;">
    <h2>Топ-7 факторов влияния (относительно средней игры)</h2>
    <table>{factor_rows}</table>
  </div>
  {ab_block}
  <div class="foot">Итоговый ансамбль (стекинг 4 моделей) · 3×10-Fold OOF ROC-AUC = {ens_auc:.5f} · Public LB = {pub_lb:.5f}</div>
</div>
</body>
</html>"""

def _interp_crossing_up(x_arr: np.ndarray, y_arr: np.ndarray, target_pct: float, min_x: float) -> tuple[float | None, float]:
    """Ищет минимальное x >= min_x, при котором кривая y_arr достигает target_pct."""
    mask = x_arr >= (min_x - 1e-6)
    xs = x_arr[mask]
    ys = y_arr[mask]
    if len(xs) == 0:
        return None, 0.0
    max_y = float(ys.max())
    idx = np.where(ys >= target_pct)[0]
    if len(idx) == 0:
        return None, max_y
    i = int(idx[0])
    if i == 0:
        return float(xs[0]), max_y
    x0, x1 = float(xs[i - 1]), float(xs[i])
    y0, y1 = float(ys[i - 1]), float(ys[i])
    if y1 <= y0 + 1e-6:
        return x1, max_y
    frac = np.clip((target_pct - y0) / (y1 - y0), 0.0, 1.0)
    return float(x0 + frac * (x1 - x0)), max_y


def _interp_floor_down(x_arr: np.ndarray, y_arr: np.ndarray, floor_pct: float, cur_x: float) -> float | None:
    """Для запаса прочности: минимальное x <= cur_x, при котором вероятность всё ещё >= floor_pct."""
    mask = x_arr <= (cur_x + 1e-6)
    xs = x_arr[mask]
    ys = y_arr[mask]
    if len(xs) == 0:
        return None
    idx = np.where(ys >= floor_pct)[0]
    if len(idx) == 0:
        return None
    i = int(idx[0])
    if i == 0:
        return float(xs[0])
    x0, x1 = float(xs[i - 1]), float(xs[i])
    y0, y1 = float(ys[i - 1]), float(ys[i])
    if y1 <= y0 + 1e-6:
        return x1
    frac = np.clip((floor_pct - y0) / (y1 - y0), 0.0, 1.0)
    return float(x0 + frac * (x1 - x0))


def compute_goal_targets(
    bundle: dict,
    row_dict: dict,
    current_prob: float,
    thr_prob: float,
    eff_wish: float,
    eff_trailer: float,
) -> dict:
    """Обратная задача к «Что, если»: минимальный рычаг для выхода в «Хит» или «≥50%» за 1 батч."""
    cur_pct = float(current_prob) * 100.0
    thr_pct = float(thr_prob) * 100.0
    cur_price = float(np.clip(row_dict.get(P_COL, 19.99), 0.0, 70.0))
    cur_w = max(float(eff_wish), 0.5)
    cur_t = max(float(eff_trailer), 1.0)

    if cur_pct < thr_pct:
        mode = "below_hit"
        target_pct = thr_pct
        target_name = f"статуса «Хит» ({thr_pct:.0f}%)"
    elif cur_pct < 50.0:
        mode = "mid_zone"
        target_pct = 50.0
        target_name = "зоны высокого потенциала (50%)"
    else:
        mode = "high_zone"
        target_pct = 50.0
        target_name = "зоны высокого потенциала (≥50%)"

    wish_grid = np.unique(np.round(np.concatenate([
        np.geomspace(0.5, 3000.0, 22),
        np.array([cur_w]),
    ]), 2))
    trailer_grid = np.unique(np.round(np.concatenate([
        np.geomspace(1.0, 25000.0, 20),
        np.array([cur_t]),
    ]), 1))
    price_grid = np.unique(np.round(np.concatenate([
        np.array([0.0, 9.99, 14.99, 19.99, 24.99, 29.99, 39.99, 49.99, 69.99]),
        np.linspace(0.0, 70.0, 11),
        np.array([cur_price]),
    ]), 2))
    combo_prices = np.array([cur_price, 9.99, 14.99, 19.99, 24.99, 29.99, 39.99, 49.99])

    rows = []
    for w in wish_grid:
        r = row_dict.copy()
        r[W_COL] = float(w)
        rows.append(r)
    n_w = len(wish_grid)

    for t in trailer_grid:
        r = row_dict.copy()
        r[T_COL] = float(t)
        rows.append(r)
    n_t = len(trailer_grid)

    for p in price_grid:
        r = row_dict.copy()
        r[P_COL] = float(p)
        rows.append(r)
    n_p = len(price_grid)

    prod_ui_base = {}
    prod_row_base = row_dict.copy()
    if prod_row_base.get("Многопользовательский режим", 0) == 0:
        prod_row_base["Многопользовательский режим"] = 1.0
        prod_ui_base["multiplayer"] = True
    if prod_row_base.get("Поддержка контроллеров", 0) == 0:
        prod_row_base["Поддержка контроллеров"] = 1.0
        prod_ui_base["controller"] = True
    if prod_row_base.get("Ранний доступ", 0) == 1:
        prod_row_base["Ранний доступ"] = 0.0
        prod_ui_base["early_access"] = False
    if float(prod_row_base.get("Количество поддерживаемых языков", 1.0)) < 12.0:
        prod_row_base["Количество поддерживаемых языков"] = 12.0
        prod_ui_base["langs"] = 12

    for cp in combo_prices:
        r = prod_row_base.copy()
        r[P_COL] = float(cp)
        rows.append(r)

    probs = predict_batch(bundle, pd.DataFrame(rows))["prob"] * 100.0
    w_probs = probs[:n_w]
    t_probs = probs[n_w : n_w + n_t]
    p_probs = probs[n_w + n_t : n_w + n_t + n_p]
    c_probs = probs[n_w + n_t + n_p :]

    cards = []

    if mode == "high_zone":
        # Запас прочности: до какого минимума Wishlists проект сохраняет Хит и ≥50%
        w_floor_hit = _interp_floor_down(wish_grid, w_probs, thr_pct, cur_w)
        w_floor_50 = _interp_floor_down(wish_grid, w_probs, 50.0, cur_w)
        if w_floor_hit is not None:
            margin_hit = max(cur_w - w_floor_hit, 0.0)
            cards.append({
                "id": "goal_margin_hit",
                "kicker": f"Запас до порога «Хит» ({thr_pct:.0f}%)",
                "main_val": f"до {w_floor_hit:.1f} тыс.",
                "sub": f"Текущий запас предзаказов: +{margin_hit:.1f} тыс. сверх минимума для статуса «Хит».",
                "badge_txt": "Запас прочности",
                "badge_cls": "badge-green",
                "btn_lbl": None,
                "ui_changes": None,
            })
        else:
            cards.append({
                "id": "goal_margin_hit",
                "kicker": "Запас по предзаказам",
                "main_val": f"{cur_w:.1f} тыс.",
                "sub": "Проект уверенно держит статус «Хит» по совокупности продуктовых и маркетинговых сигналов.",
                "badge_txt": "Устойчивый хит",
                "badge_cls": "badge-green",
                "btn_lbl": None,
                "ui_changes": None,
            })

        if w_floor_50 is not None:
            margin_50 = max(cur_w - w_floor_50, 0.0)
            cards.append({
                "id": "goal_margin_50",
                "kicker": "Нижняя граница зоны ≥50%",
                "main_val": f"от {w_floor_50:.1f} тыс.",
                "sub": f"Подушка безопасности в зелёной зоне: +{margin_50:.1f} тыс. предзаказов.",
                "badge_txt": "Зелёная зона",
                "badge_cls": "badge-blue",
                "btn_lbl": None,
                "ui_changes": None,
            })
        else:
            cards.append({
                "id": "goal_margin_50",
                "kicker": "Зелёная зона (≥50%)",
                "main_val": f"{cur_pct:.1f}%",
                "sub": "Потенциал держится выше 50% даже при снижении маркетинговой воронки.",
                "badge_txt": "Высокий запас",
                "badge_cls": "badge-green",
                "btn_lbl": None,
                "ui_changes": None,
            })

        best_p_idx = int(np.argmax(p_probs))
        best_p = float(price_grid[best_p_idx])
        best_p_prob = float(p_probs[best_p_idx])
        gain_p = best_p_prob - cur_pct
        if gain_p >= 0.4 and abs(best_p - cur_price) >= 0.5:
            cards.append({
                "id": "goal_opt_price_hi",
                "kicker": "Максимизация по цене",
                "main_val": f"${best_p:.2f} → {best_p_prob:.1f}%",
                "sub": f"Оптимальная цена даст ещё +{gain_p:.1f}% к текущему Hit Score.",
                "badge_txt": f"+{gain_p:.1f}%",
                "badge_cls": "badge-green",
                "btn_lbl": f"Применить ${best_p:.2f}",
                "ui_changes": {"currency": "USD ($)", "price_input": round(best_p, 2)},
            })
        else:
            cards.append({
                "id": "goal_opt_price_hi",
                "kicker": "Ценовое позиционирование",
                "main_val": f"${cur_price:.2f}",
                "sub": "Цена уже находится рядом с локальным максимумом для выбранного жанра.",
                "badge_txt": "В оптимуме",
                "badge_cls": "badge-green",
                "btn_lbl": None,
                "ui_changes": None,
            })
    else:
        # 1) Минимальные Wishlists до цели
        w_need, w_max_p = _interp_crossing_up(wish_grid, w_probs, target_pct, cur_w)
        if w_need is not None:
            w_round = round(max(w_need, cur_w + 0.5), 1)
            w_delta = max(w_round - cur_w, 0.0)
            w_mult = w_round / max(cur_w, 0.5)
            cards.append({
                "id": "goal_wish",
                "kicker": "Порог по предзаказам",
                "main_val": f"{w_round:.1f} тыс.",
                "sub": f"Нужно +{w_delta:.1f} тыс. (×{w_mult:.1f} к текущим) для выхода на {target_pct:.0f}%.",
                "badge_txt": "Достижимо",
                "badge_cls": "badge-green",
                "btn_lbl": f"Задать {w_round:.1f} тыс.",
                "ui_changes": {"na_wish": False, "wishlists": w_round},
            })
        else:
            cards.append({
                "id": "goal_wish",
                "kicker": "Порог по предзаказам",
                "main_val": f"макс. {w_max_p:.1f}%",
                "sub": f"Одними предзаказами (до 3000 тыс.) потолок — {w_max_p:.1f}%; нужно усиливать и продукт.",
                "badge_txt": "Нужен комплекс",
                "badge_cls": "badge-amber",
                "btn_lbl": None,
                "ui_changes": None,
            })

        # 2) Минимальные просмотры трейлера до цели
        t_need, t_max_p = _interp_crossing_up(trailer_grid, t_probs, target_pct, cur_t)
        if t_need is not None:
            t_round = float(round(max(t_need, cur_t + 5.0), 0))
            t_delta = max(t_round - cur_t, 0.0)
            cards.append({
                "id": "goal_trailer",
                "kicker": "Порог по трейлеру",
                "main_val": f"{t_round:.0f} тыс.",
                "sub": f"Нужно +{t_delta:.0f} тыс. просмотров для достижения {target_pct:.0f}%.",
                "badge_txt": "Достижимо",
                "badge_cls": "badge-green",
                "btn_lbl": f"Задать {t_round:.0f} тыс.",
                "ui_changes": {"na_trailer": False, "trailer_views": t_round},
            })
        else:
            cards.append({
                "id": "goal_trailer",
                "kicker": "Порог по трейлеру",
                "main_val": f"макс. {t_max_p:.1f}%",
                "sub": f"Одним трейлером потолок — {t_max_p:.1f}%. Главный рычаг — предзаказы и фичи.",
                "badge_txt": "Слабый рычаг",
                "badge_cls": "badge-amber",
                "btn_lbl": None,
                "ui_changes": None,
            })

        # 3) Оптимальная цена + продуктовые правки
        best_c_idx = int(np.argmax(c_probs))
        best_c_price = float(combo_prices[best_c_idx])
        best_c_prob = float(c_probs[best_c_idx])
        gain_c = best_c_prob - cur_pct
        combo_ui = dict(prod_ui_base)
        if abs(best_c_price - cur_price) >= 0.5:
            combo_ui["currency"] = "USD ($)"
            combo_ui["price_input"] = round(best_c_price, 2)

        if gain_c >= 0.4 and combo_ui:
            reached = best_c_prob >= target_pct
            cards.append({
                "id": "goal_combo",
                "kicker": "Цена + продуктовые фичи",
                "main_val": f"{best_c_prob:.1f}% (+{gain_c:.1f}%)",
                "sub": (
                    f"Оптимальная цена ${best_c_price:.2f} + фичи сразу выводят проект к цели!"
                    if reached else
                    f"Оптимальная цена ${best_c_price:.2f} + мультиплеер/локализация закрывают {min(gain_c / max(target_pct - cur_pct, 0.1) * 100.0, 99.0):.0f}% разрыва."
                ),
                "badge_txt": "Цель закрыта" if reached else "Усилитель",
                "badge_cls": "badge-green" if reached else "badge-blue",
                "btn_lbl": "Применить пакет",
                "ui_changes": combo_ui,
            })
        else:
            cards.append({
                "id": "goal_combo",
                "kicker": "Цена + продуктовые фичи",
                "main_val": f"{cur_pct:.1f}%",
                "sub": "Продуктовые параметры и цена уже близки к оптимуму — основной рост дадут предзаказы.",
                "badge_txt": "Оптимально",
                "badge_cls": "badge-blue",
                "btn_lbl": None,
                "ui_changes": None,
            })

    return {
        "mode": mode,
        "cur_pct": cur_pct,
        "target_pct": target_pct,
        "target_name": target_name,
        "gap_pp": max(target_pct - cur_pct, 0.0),
        "cards": cards,
    }


def compute_heatmap_2d(
    bundle: dict,
    row_dict: dict,
    cur_price: float,
    eff_wish: float,
) -> dict:
    """Считает 2D-матрицу Hit Score (7 цен × 7 уровней Wishlists) за один вызов predict_batch."""
    prices = np.array([0.0, 9.99, 14.99, 19.99, 29.99, 39.99, 59.99], dtype=float)
    wishes = np.array([2.0, 8.0, 20.0, 50.0, 100.0, 250.0, 600.0], dtype=float)

    rows = []
    for w in wishes:
        for p in prices:
            r = row_dict.copy()
            r[W_COL] = float(w)
            r[P_COL] = float(p)
            rows.append(r)

    probs = predict_batch(bundle, pd.DataFrame(rows))["prob"] * 100.0
    grid = probs.reshape(len(wishes), len(prices))

    cur_col = int(np.argmin(np.abs(prices - float(cur_price))))
    cur_row = int(np.argmin(np.abs(np.log10(wishes) - np.log10(max(float(eff_wish), 0.5)))))
    best_flat = int(np.argmax(grid))
    best_row, best_col = divmod(best_flat, len(prices))

    return {
        "prices": prices,
        "wishes": wishes,
        "grid": grid,
        "cur_row": cur_row,
        "cur_col": cur_col,
        "best_row": best_row,
        "best_col": best_col,
    }


def render_svg_heatmap_2d(hm: dict, thr_pct: float, genre: str) -> str:
    """Компактная SVG-тепловая карта «Цена × Wishlists» с зонированием и маркером текущей игры."""
    prices = hm["prices"]
    wishes = hm["wishes"]
    grid = hm["grid"]
    n_rows, n_cols = grid.shape

    cell_w, cell_h, gap = 76, 32, 6
    pad_l, pad_t, pad_r, pad_b = 78, 22, 18, 42
    W = pad_l + n_cols * cell_w + (n_cols - 1) * gap + pad_r
    H = pad_t + n_rows * cell_h + (n_rows - 1) * gap + pad_b

    def cell_style(val: float) -> tuple[str, str, str]:
        if val >= 50.0:
            alpha = 0.24 + min((val - 50.0) / 50.0, 1.0) * 0.42
            return f"rgba(16, 185, 129, {alpha:.2f})", "#a7f3d0", "Высокий потенциал"
        if val >= thr_pct:
            alpha = 0.20 + min((val - thr_pct) / max(50.0 - thr_pct, 1.0), 1.0) * 0.28
            return f"rgba(251, 146, 60, {alpha:.2f})", "#ffedd5", "Хит (выше порога)"
        if val >= 25.0:
            alpha = 0.18 + min((val - 25.0) / max(thr_pct - 25.0, 1.0), 1.0) * 0.24
            return f"rgba(234, 179, 8, {alpha:.2f})", "#fef08a", "Пограничная зона"
        alpha = 0.16 + min((25.0 - val) / 25.0, 1.0) * 0.22
        return f"rgba(239, 68, 68, {alpha:.2f})", "#fecaca", "Высокий риск"

    elems = []
    # Отрисовка сверху вниз: верхняя строка = максимальные Wishlists (600k), нижняя = 2k
    for vis_r in range(n_rows):
        r = n_rows - 1 - vis_r
        w_val = wishes[r]
        y = pad_t + vis_r * (cell_h + gap)
        w_lbl = f"{int(w_val)}k"
        elems.append(
            f'<text x="{pad_l - 12}" y="{y + cell_h / 2 + 4:.1f}" text-anchor="end" '
            f'fill="#a1a1aa" font-size="11" font-weight="600">{w_lbl}</text>'
        )
        for c in range(n_cols):
            p_val = prices[c]
            val = float(grid[r, c])
            x = pad_l + c * (cell_w + gap)
            fill, txt_col, zone_lbl = cell_style(val)
            is_cur = (r == hm["cur_row"] and c == hm["cur_col"])
            is_best = (r == hm["best_row"] and c == hm["best_col"])
            stroke = "#f4f4f6" if is_cur else ("rgba(52, 211, 153, 0.72)" if is_best else "rgba(255, 255, 255, 0.11)")
            sw = "2.2" if is_cur else ("1.5" if is_best else "1")
            p_lbl = "$0" if p_val == 0 else f"${p_val:.2f}"
            tip = f"Цена {p_lbl} · Предзаказы {w_lbl} → {val:.1f}% ({zone_lbl})"
            if is_cur:
                tip += " · Текущая игра"
            elems.append(
                f'<rect class="hm-cell" x="{x}" y="{y}" width="{cell_w}" height="{cell_h}" rx="7" '
                f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}">'
                f'<title>{html.escape(tip)}</title></rect>'
            )
            elems.append(
                f'<text x="{x + cell_w / 2:.1f}" y="{y + cell_h / 2 + 4.5:.1f}" text-anchor="middle" '
                f'fill="{txt_col}" font-size="12" font-weight="700" style="pointer-events:none;">{val:.0f}%</text>'
            )
            if is_cur:
                elems.append(
                    f'<circle cx="{x + 9}" cy="{y + 9}" r="3.2" fill="#fb923c" stroke="#f4f4f6" stroke-width="1.2" style="pointer-events:none;"/>'
                )
            elif is_best:
                elems.append(
                    f'<circle cx="{x + cell_w - 8}" cy="{y + 8}" r="3" fill="#10b981" stroke="#f4f4f6" stroke-width="1" style="pointer-events:none;"/>'
                )

    # Подписи оси X (цены)
    x_lbl_y = pad_t + n_rows * (cell_h + gap) + 14
    for c, p_val in enumerate(prices):
        x = pad_l + c * (cell_w + gap) + cell_w / 2
        p_lbl = "Free" if p_val == 0 else f"${p_val:.0f}" if abs(p_val - round(p_val)) < 0.05 else f"${p_val:.2f}"
        elems.append(
            f'<text x="{x:.1f}" y="{x_lbl_y:.1f}" text-anchor="middle" fill="#a1a1aa" font-size="11" font-weight="600">{p_lbl}</text>'
        )

    elems.append(
        f'<text x="16" y="{pad_t + (n_rows * (cell_h + gap)) / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 16 {pad_t + (n_rows * (cell_h + gap)) / 2:.1f})" '
        f'fill="#fb923c" font-size="11" font-weight="700" letter-spacing="0.06em">ПРЕДЗАКАЗЫ</text>'
    )
    elems.append(
        f'<text x="{pad_l + (n_cols * (cell_w + gap)) / 2:.1f}" y="{H - 4}" text-anchor="middle" '
        f'fill="#fb923c" font-size="11" font-weight="700" letter-spacing="0.06em">ЦЕНА В USD</text>'
    )

    best_p = prices[hm["best_col"]]
    best_w = wishes[hm["best_row"]]
    best_v = float(grid[hm["best_row"], hm["best_col"]])
    best_p_lbl = "$0" if best_p == 0 else f"${best_p:.2f}"

    return (
        f'<div class="heatmap-wrap">'
        f'<svg class="heatmap-svg" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">'
        f'{"".join(elems)}'
        f'</svg></div>'
        f'<div class="hm-legend">'
        f'<div class="hm-legend-items">'
        f'<span><span class="hm-swatch" style="background:rgba(239,68,68,0.45);"></span>&lt;25% риск</span>'
        f'<span><span class="hm-swatch" style="background:rgba(234,179,8,0.45);"></span>25–{thr_pct:.0f}%</span>'
        f'<span><span class="hm-swatch" style="background:rgba(251,146,60,0.52);"></span>Хит ({thr_pct:.0f}–50%)</span>'
        f'<span><span class="hm-swatch" style="background:rgba(16,185,129,0.58);"></span>≥50% потенциал</span>'
        f'<span><span class="hm-swatch" style="background:#fb923c;border:1.5px solid #f4f4f6;"></span>Текущая игра</span>'
        f'</div>'
        f'<div>Пик карты ({html.escape(genre)}): <b style="color:var(--text);">{best_p_lbl} × {int(best_w)}k → {best_v:.1f}%</b></div>'
        f'</div>'
    )


@st.cache_data
def load_train_market_df() -> dict | None:
    """Загружает train.csv (если есть в папке проекта) и подготавливает индекс ближайших аналогов."""
    base_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "."
    candidates = [
        "train.csv",
        os.path.join(base_dir, "train.csv"),
        os.path.join(base_dir, "data", "train.csv"),
    ]
    path = next((p for p in candidates if os.path.exists(p)), None)
    if path is None:
        return None
    try:
        df = pd.read_csv(path)
    except Exception:
        return None
    if len(df) < 5:
        return None

    # Автопоиск целевой бинарной колонки
    target_col = None
    for cand in ["Успех", "Хит", "Коммерческий успех", "hit", "is_hit", "target", "success", "y", "label"]:
        if cand in df.columns:
            target_col = cand
            break
    if target_col is None:
        for col in reversed(df.columns):
            vals = df[col].dropna().unique()
            if 1 <= len(vals) <= 2 and set(np.round(pd.to_numeric(vals, errors="coerce")).dropna().tolist()).issubset({0.0, 1.0}):
                if col not in ("Инди-игра", "Многопользовательский режим", "Ранний доступ", "Поддержка контроллеров"):
                    target_col = col
                    break
    if target_col is None:
        return None

    def _clean_num(col_name: str, low: float, high: float, default: float) -> np.ndarray:
        if col_name not in df.columns:
            return np.full(len(df), default, dtype=float)
        arr = pd.to_numeric(df[col_name], errors="coerce").to_numpy(dtype=float, copy=True)
        bad = np.isnan(arr) | (arr < low) | (arr > high)
        med = float(np.nanmedian(arr[~bad])) if (~bad).any() else default
        return np.where(bad, med, arr)

    wish_raw = _clean_num(W_COL, 0.0, 5000.0, 20.0)
    tr_raw = _clean_num(T_COL, 0.0, 50000.0, 60.0)
    price_raw = _clean_num(P_COL, 0.0, 100.0, 19.99)
    team_raw = _clean_num("Размер команды", 1.0, 1000.0, 15.0)
    indie_raw = _clean_num("Инди-игра", 0.0, 1.0, 1.0)
    mp_raw = _clean_num("Многопользовательский режим", 0.0, 1.0, 0.0)
    y_raw = pd.to_numeric(df[target_col], errors="coerce").fillna(0).to_numpy(dtype=int, copy=True)

    log_w = np.log1p(wish_raw)
    log_t = np.log1p(tr_raw)
    log_team = np.log1p(team_raw)

    names = (
        df["Название игры"].fillna("Без названия").astype(str).to_numpy(dtype=str, copy=True)
        if "Название игры" in df.columns else
        np.array([f"Игра #{i + 1}" for i in range(len(df))])
    )
    genres = df["Жанр"].fillna("Unknown").astype(str).to_numpy(dtype=str, copy=True) if "Жанр" in df.columns else np.full(len(df), "Unknown")

    return {
        "n_rows": len(df),
        "names": names,
        "genres": genres,
        "price": price_raw,
        "wish": wish_raw,
        "trailer": tr_raw,
        "team": team_raw,
        "indie": indie_raw,
        "mp": mp_raw,
        "y": y_raw,
        "log_w": log_w,
        "log_t": log_t,
        "log_team": log_team,
        "std_lw": max(float(np.std(log_w)), 1e-4),
        "std_lt": max(float(np.std(log_t)), 1e-4),
        "std_p": max(float(np.std(price_raw)), 1e-4),
        "std_lteam": max(float(np.std(log_team)), 1e-4),
    }


def find_market_analogs(
    market_data: dict,
    row_dict: dict,
    eff_wish: float,
    eff_trailer: float,
    k: int = 5,
) -> dict:
    """Находит k ближайших реальных игр из train.csv по профилю проекта."""
    genre = str(row_dict.get("Жанр", ""))
    price = float(row_dict.get(P_COL, 19.99))
    team = max(float(row_dict.get("Размер команды", 15.0)), 1.0)
    indie = float(row_dict.get("Инди-игра", 1.0))
    mp = float(row_dict.get("Многопользовательский режим", 0.0))
    lw = math.log1p(max(float(eff_wish), 0.0))
    lt = math.log1p(max(float(eff_trailer), 0.0))
    lteam = math.log1p(team)

    d_lw = (market_data["log_w"] - lw) / market_data["std_lw"]
    d_lt = (market_data["log_t"] - lt) / market_data["std_lt"]
    d_p = (market_data["price"] - price) / market_data["std_p"]
    d_lteam = (market_data["log_team"] - lteam) / market_data["std_lteam"]
    d_indie = market_data["indie"] - indie
    d_mp = market_data["mp"] - mp
    d_genre = (market_data["genres"] != genre).astype(float)

    dist = np.sqrt(
        1.45 * (d_lw ** 2)
        + 1.15 * (d_p ** 2)
        + 0.95 * (d_lteam ** 2)
        + 0.75 * (d_lt ** 2)
        + 0.55 * (d_indie ** 2)
        + 0.45 * (d_mp ** 2)
        + 1.80 * d_genre
    )

    k_eff = min(k, len(dist))
    top_idx = np.argpartition(dist, k_eff - 1)[:k_eff]
    top_idx = top_idx[np.argsort(dist[top_idx])]

    items = []
    for idx in top_idx:
        d_val = float(dist[idx])
        sim = float(np.clip(100.0 * math.exp(-0.36 * d_val), 52.0, 99.0))
        items.append({
            "name": str(market_data["names"][idx]),
            "genre": str(market_data["genres"][idx]),
            "price": float(market_data["price"][idx]),
            "team": int(round(float(market_data["team"][idx]))),
            "wish": float(market_data["wish"][idx]),
            "sim": sim,
            "is_hit": int(market_data["y"][idx]) == 1,
        })

    n_hits = sum(1 for it in items if it["is_hit"])
    return {
        "n_total_train": int(market_data["n_rows"]),
        "n_hits": n_hits,
        "hit_share_pct": (n_hits / max(len(items), 1)) * 100.0,
        "items": items,
    }


def render_analogs_panel_html(analogs: dict | None, genre: str) -> str:
    """Рендерит карточку ближайших аналогов из рынка (train.csv)."""
    if analogs is None:
        return (
            '<div class="panel-card">'
            '<div class="panel-label">Ближайшие аналоги из рынка (train.csv)</div>'
            '<div class="val-box val-info" style="margin-bottom:0;">'
            'Файл <code>train.csv</code> не найден рядом с <code>app.py</code>. '
            'Положите <code>train.csv</code> в папку проекта — здесь автоматически появятся 5 самых похожих '
            'реальных релизов с их фактическим статусом «Хит / Не хит».'
            '</div></div>'
        )

    n_hits = analogs["n_hits"]
    n_k = len(analogs["items"])
    share = analogs["hit_share_pct"]
    sum_cls = "badge-green" if share >= 60.0 else ("badge-amber" if share >= 35.0 else "badge-red")
    n_tr_fmt = f"{analogs['n_total_train']:,}".replace(",", " ")

    rows_html = []
    for it in analogs["items"]:
        hit_cls = "badge-green" if it["is_hit"] else "badge-red"
        hit_txt = "Хит" if it["is_hit"] else "Не хит"
        sim_w = max(min(it["sim"], 100.0), 10.0)
        rows_html.append(
            f'<tr>'
            f'<td><b>{html.escape(it["name"])}</b></td>'
            f'<td>{html.escape(it["genre"])}</td>'
            f'<td class="num-col">${it["price"]:.2f}</td>'
            f'<td class="num-col">{it["team"]} чел.</td>'
            f'<td class="num-col">{it["wish"]:.1f}k</td>'
            f'<td class="num-col"><span class="sim-bar-wrap">'
            f'<span class="sim-bar-bg"><span class="sim-bar-fill" style="width:{sim_w:.0f}%;"></span></span>'
            f'<b>{it["sim"]:.0f}%</b></span></td>'
            f'<td><span class="zone-pill {hit_cls}">{hit_txt}</span></td>'
            f'</tr>'
        )

    return (
        '<div class="panel-card">'
        '<div class="analog-summary">'
        '<div>'
        f'<div class="panel-label" style="margin-bottom:0.2rem;">Ближайшие аналоги из рынка ({n_tr_fmt} игр в train.csv)</div>'
        f'<div class="mini-note" style="margin:0;">Подбор по жанру ({html.escape(genre)}), цене, размеру команды, предзаказам и трейлеру</div>'
        '</div>'
        f'<span class="zone-pill {sum_cls}">Факт аналогов: {n_hits} из {n_k} хитов ({share:.0f}%)</span>'
        '</div>'
        '<div class="glass-table-wrap">'
        '<table class="glass-table">'
        '<thead><tr>'
        '<th>Релиз-аналог</th><th>Жанр</th><th class="num-col">Цена ($)</th>'
        '<th class="num-col">Команда</th><th class="num-col">Предзаказы</th>'
        '<th class="num-col">Сходство</th><th>Факт</th>'
        '</tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody>'
        '</table></div></div>'
    )


def compute_sensitivity_curves(bundle: dict, row_dict: dict, eff_wish: float) -> tuple[dict, dict]:
    """Считает две живые кривые чувствительности (Цена и Wishlists) одним быстрым батчем."""
    cur_price = float(np.clip(row_dict.get(P_COL, 19.99), 0.0, 100.0))
    max_p = max(70.0, cur_price)
    price_grid = np.unique(np.round(np.concatenate([
        np.array([0.0, 9.99, 14.99, 19.99, 24.99, 29.99, 39.99, 49.99, 69.99]),
        np.linspace(0.0, max_p, 11),
        np.array([cur_price]),
    ]), 2))

    max_w = max(250.0, eff_wish * 1.45)
    wish_grid = np.unique(np.round(np.concatenate([
        np.geomspace(1.0, max_w, 16),
        np.array([max(eff_wish, 0.5)]),
    ]), 2))

    rows_p = []
    for p in price_grid:
        r = row_dict.copy()
        r[P_COL] = float(p)
        rows_p.append(r)

    rows_w = []
    for w in wish_grid:
        r = row_dict.copy()
        r[W_COL] = float(w)
        rows_w.append(r)

    df_all = pd.DataFrame(rows_p + rows_w)
    probs_all = predict_batch(bundle, df_all)["prob"] * 100.0

    p_probs = probs_all[:len(price_grid)]
    w_probs = probs_all[len(price_grid):]

    return (
        {"x": price_grid, "y": p_probs, "cur_x": cur_price},
        {"x": wish_grid, "y": w_probs, "cur_x": max(eff_wish, 0.5)},
    )


def render_svg_curve(
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    cur_x: float,
    cur_y: float,
    thr_pct: float,
    chart_id: str,
    x_ticks: list[tuple[float, str]],
    use_log_x: bool = False,
    opt_point: tuple[float, float] | None = None,
    unit_fmt=lambda v: f"{v:.1f}",
) -> str:
    """Генерирует чёткий анимированный SVG-график."""
    W, H = 520, 210
    pad_l, pad_r, pad_t, pad_b = 44, 18, 16, 30
    plot_w = W - pad_l - pad_r
    plot_h = H - pad_t - pad_b
    dot_stroke = THEME["dot_stroke"]

    if use_log_x:
        tx = np.log10(np.clip(x_vals, 0.5, None))
        tx_min, tx_max = float(tx.min()), float(tx.max())
        map_x = lambda v: pad_l + ((np.log10(max(v, 0.5)) - tx_min) / max(tx_max - tx_min, 1e-6)) * plot_w
    else:
        x_min, x_max = float(x_vals.min()), float(x_vals.max())
        map_x = lambda v: pad_l + ((v - x_min) / max(x_max - x_min, 1e-6)) * plot_w

    map_y = lambda v: pad_t + (1.0 - np.clip(v, 0.0, 100.0) / 100.0) * plot_h

    pts = [(map_x(xv), map_y(yv)) for xv, yv in zip(x_vals, y_vals)]
    line_d = "M " + " L ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
    area_d = f"{line_d} L {pts[-1][0]:.1f},{pad_t + plot_h:.1f} L {pts[0][0]:.1f},{pad_t + plot_h:.1f} Z"

    grid_svg = []
    for yv in [0, 25, 50, 75, 100]:
        gy = map_y(yv)
        grid_svg.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{W - pad_r}" y2="{gy:.1f}" stroke="var(--grid-line)" stroke-width="1"/>'
            f'<text x="{pad_l - 8}" y="{gy + 3.5:.1f}" text-anchor="end" fill="var(--text-muted)" font-size="10.5">{yv}%</text>'
        )

    xticks_svg = []
    for xv, lbl in x_ticks:
        if x_vals.min() <= xv <= x_vals.max():
            gx = map_x(xv)
            xticks_svg.append(
                f'<text x="{gx:.1f}" y="{H - 8}" text-anchor="middle" fill="var(--text-muted)" font-size="10.5">{html.escape(lbl)}</text>'
            )

    thr_y = map_y(thr_pct)
    thr_svg = (
        f'<line x1="{pad_l}" y1="{thr_y:.1f}" x2="{W - pad_r}" y2="{thr_y:.1f}" '
        f'stroke="#f59e0b" stroke-width="1.4" stroke-dasharray="5 4" opacity="0.88"/>'
        f'<text x="{W - pad_r - 2}" y="{thr_y - 5:.1f}" text-anchor="end" fill="#f59e0b" font-size="10" font-weight="600">Порог хита ({thr_pct:.0f}%)</text>'
    )

    opt_svg = ""
    if opt_point is not None:
        ox, oy = map_x(opt_point[0]), map_y(opt_point[1])
        opt_svg = (
            f'<circle cx="{ox:.1f}" cy="{oy:.1f}" r="5.2" fill="#10b981" stroke="{dot_stroke}" stroke-width="1.8">'
            f'<title>Оптимум: {html.escape(unit_fmt(opt_point[0]))} → {opt_point[1]:.1f}%</title></circle>'
        )

    cx, cy = map_x(cur_x), map_y(cur_y)
    cur_svg = (
        f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{cx:.1f}" y2="{pad_t + plot_h:.1f}" '
        f'stroke="var(--a1)" stroke-width="1.3" stroke-dasharray="3 3" opacity="0.65"/>'
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="9.5" fill="var(--a1)" opacity="0.22"/>'
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="var(--a1)" stroke="{dot_stroke}" stroke-width="2">'
        f'<title>Текущая игра: {html.escape(unit_fmt(cur_x))} → {cur_y:.1f}%</title></circle>'
    )

    hover_dots = []
    step = max(len(x_vals) // 12, 1)
    for xv, yv in list(zip(x_vals, y_vals))[::step]:
        hx, hy = map_x(xv), map_y(yv)
        hover_dots.append(
            f'<circle cx="{hx:.1f}" cy="{hy:.1f}" r="5.5" fill="transparent">'
            f'<title>{html.escape(unit_fmt(xv))} → {yv:.1f}%</title></circle>'
        )

    return (
        f'<svg class="curve-svg" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">'
        f'<defs>'
        f'<linearGradient id="lg-{chart_id}" x1="0" y1="0" x2="1" y2="0">'
        f'<stop offset="0%" stop-color="var(--a1)"/><stop offset="100%" stop-color="var(--a2)"/>'
        f'</linearGradient>'
        f'<linearGradient id="ag-{chart_id}" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="var(--a1)" stop-opacity="0.30"/>'
        f'<stop offset="100%" stop-color="var(--a2)" stop-opacity="0.01"/>'
        f'</linearGradient>'
        f'</defs>'
        f'{"".join(grid_svg)}'
        f'{"".join(xticks_svg)}'
        f'{thr_svg}'
        f'<path d="{area_d}" fill="url(#ag-{chart_id})"/>'
        f'<path class="curve-path" d="{line_d}" stroke="url(#lg-{chart_id})"/>'
        f'{opt_svg}'
        f'{cur_svg}'
        f'{"".join(hover_dots)}'
        f'</svg>'
    )


def render_na_slices_cards_html(na_slices: list[dict]) -> str:
    """Сетка 2×2 с едиными карточками качества по наличию маркетинговых данных."""
    total_n = max(sum(int(item["n"]) for item in na_slices), 1)
    cards_html = []

    for item in na_slices:
        raw_name = str(item["slice"])
        disp_name = (
            raw_name.replace("Вишлисты", "Предзаказы")
            .replace("вишлисты", "предзаказы")
            .replace("вишлистов", "предзаказов")
            .replace("Wishlists", "Предзаказы")
        )
        n_val = int(item["n"])
        share_pct = (n_val / total_n) * 100.0
        hr = float(item["hit_rate"]) * 100.0
        auc = float(item["auc"])
        low = raw_name.lower()

        if "оба" in low:
            desc = "Основной режим: страница игры в Steam уже открыта, доступны и предзаказы, и просмотры трейлера."
        elif "трейлер" in low and "вишлист" not in low and "предзаказ" not in low:
            desc = "Ключевой сигнал (предзаказы) на месте — модель сохраняет максимальную точность даже без трейлера."
        elif ("вишлист" in low or "предзаказ" in low) and "трейлер" not in low:
            desc = "Стадия раннего питча: модель оценивает недостающие предзаказы по профилю игры и флагу пропуска."
        else:
            desc = "Экстремальный срез (мало примеров): прогноз строится только по жанру, цене, команде и фичам игры."

        if auc >= 0.90:
            badge_cls, badge_txt = "badge-green", "Отличная точность"
            bar_bg = "linear-gradient(90deg, #10b981, #34d399)"
        elif auc >= 0.85:
            badge_cls, badge_txt = "badge-blue", "Высокая точность"
            bar_bg = "linear-gradient(90deg, var(--a1), var(--a2))"
        elif auc >= 0.78:
            badge_cls, badge_txt = "badge-amber", "Режим питча"
            bar_bg = "linear-gradient(90deg, #f59e0b, #fbbf24)"
        else:
            badge_cls, badge_txt = "badge-red", "Базовый срез"
            bar_bg = "linear-gradient(90deg, #ef4444, #f87171)"

        bar_w = float(np.clip((auc - 0.50) / 0.50 * 100.0, 8.0, 100.0))
        n_fmt = f"{n_val:,}".replace(",", " ")

        cards_html.append(
            f'<div class="slice-card">'
            f'<div class="slice-top">'
            f'<div class="slice-name">{html.escape(disp_name)}</div>'
            f'<span class="slice-badge {badge_cls}">{badge_txt}</span>'
            f'</div>'
            f'<div class="slice-auc-row">'
            f'<div class="slice-auc-val">{auc:.4f}</div>'
            f'<div class="slice-auc-lbl">OOF ROC-AUC</div>'
            f'</div>'
            f'<div class="slice-bar-bg"><div class="slice-bar-fill" style="width:{bar_w:.1f}%; background:{bar_bg};"></div></div>'
            f'<div class="slice-meta-row">'
            f'<div class="slice-chip">Игр в train: <b>{n_fmt}</b> ({share_pct:.1f}%)</div>'
            f'<div class="slice-chip">Доля хитов: <b>{hr:.1f}%</b></div>'
            f'</div>'
            f'<p class="slice-desc">{html.escape(desc)}</p>'
            f'</div>'
        )

    return f'<div class="slice-grid">{"".join(cards_html)}</div>'


def get_batch_strategies(f1_thr: float) -> list[dict]:
    """Три стратегии отбора портфеля в пакетной оценке (Precision / F1 / Recall)."""
    f1_pct = round(float(f1_thr) * 100.0)
    return [
        {
            "id": "conservative",
            "btn_label": "Консервативный (55%)",
            "short": "Консервативный · высокий Precision",
            "thr": 0.55,
            "high_cut": 0.55,
            "low_cut": 0.30,
            "desc": "Жёсткий отбор под крупный бюджет: минимальный риск ложных ставок, в хиты попадают только лидеры ≥55%.",
            "badge_cls": "badge-green",
        },
        {
            "id": "balanced",
            "btn_label": f"Сбалансированный ({f1_pct}%)",
            "short": f"Сбалансированный · оптимум ({f1_pct}%)",
            "thr": float(f1_thr),
            "high_cut": 0.50,
            "low_cut": 0.25,
            "desc": "Оптимальный порог модели по метрике F1: лучший баланс между охватом будущих хитов и точностью отбора.",
            "badge_cls": "badge-blue",
        },
        {
            "id": "aggressive",
            "btn_label": "Агрессивный скаутинг (22%)",
            "short": "Агрессивный скаутинг · высокий Recall",
            "thr": 0.22,
            "high_cut": 0.40,
            "low_cut": 0.22,
            "desc": "Широкая воронка раннего скаутинга: максимум полноты (Recall), чтобы не упустить перспективный инди-хит.",
            "badge_cls": "badge-amber",
        },
    ]


def get_batch_strategy_cfg(strategy_id: str, f1_thr: float) -> dict:
    strategies = get_batch_strategies(f1_thr)
    for item in strategies:
        if item["id"] == strategy_id:
            return item
    return strategies[1]


def set_batch_strategy(strategy_id: str):
    st.session_state["batch_strategy"] = strategy_id
    st.session_state["batch_page_num"] = 1


def _to_bool_flag(val, default: bool = False) -> bool:
    if val is None or pd.isna(val):
        return default
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, float, np.integer, np.floating)):
        return float(val) >= 0.5
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "да", "y", "t"):
        return True
    if s in ("0", "false", "no", "нет", "n", "f"):
        return False
    return default


def _match_category(val, allowed: list[str], default: str) -> str:
    if val is None or pd.isna(val):
        return default
    s = str(val).strip()
    if s in allowed:
        return s
    low_map = {str(opt).strip().lower(): opt for opt in allowed}
    if s.lower() in low_map:
        return low_map[s.lower()]
    return default if default in allowed else (allowed[0] if allowed else s)


def extract_ui_state_from_csv_row(raw_row: dict, bundle: dict) -> tuple[dict, list[str]]:
    """Преобразует строку из загруженного CSV в валидное состояние формы вкладки 1."""
    baseline = bundle.get("baseline_game", {})
    genres = list(bundle.get("genres", ["RPG"]))
    engines = list(bundle.get("engines", ["Unreal Engine"]))
    notes = []

    genre = _match_category(raw_row.get("Жанр"), genres, DEFAULT_FORM_STATE["genre"])
    engine = _match_category(raw_row.get("Игровой движок"), engines, DEFAULT_FORM_STATE["engine"])

    # Команда
    team_num = pd.to_numeric(raw_row.get("Размер команды"), errors="coerce")
    if pd.isna(team_num) or team_num < 1 or team_num > 1000:
        team_val = int(round(float(baseline.get("Размер команды", DEFAULT_FORM_STATE["team"]))))
        if not pd.isna(team_num):
            notes.append(f"аномалия команды ({team_num:g}) заменена на {team_val} чел.")
    else:
        team_val = int(round(float(team_num)))

    # Объём (ГБ)
    size_num = pd.to_numeric(raw_row.get("Размер игры (ГБ)"), errors="coerce")
    if pd.isna(size_num) or size_num <= 0 or size_num > 500:
        size_val = round(float(baseline.get("Размер игры (ГБ)", DEFAULT_FORM_STATE["size_gb"])), 1)
        if not pd.isna(size_num):
            notes.append(f"аномалия объёма ({size_num:g} ГБ) заменена на {size_val} ГБ")
    else:
        size_val = round(float(size_num), 2)

    # Языки
    langs_num = pd.to_numeric(raw_row.get("Количество поддерживаемых языков"), errors="coerce")
    if pd.isna(langs_num) or langs_num < 1 or langs_num > 50:
        langs_val = int(round(float(baseline.get("Количество поддерживаемых языков", DEFAULT_FORM_STATE["langs"]))))
        if not pd.isna(langs_num):
            notes.append(f"аномалия языков ({langs_num:g}) заменена на {langs_val} шт.")
    else:
        langs_val = int(round(float(langs_num)))

    # Цена и валюта (поддержка USD / EUR / GBP и очистка отрицательных значений)
    currency_val = "USD ($)"
    price_num = pd.to_numeric(raw_row.get(P_COL), errors="coerce")
    if pd.isna(price_num):
        eur_num = pd.to_numeric(raw_row.get("Цена в евро"), errors="coerce")
        gbp_num = pd.to_numeric(raw_row.get("Цена в фунтах"), errors="coerce")
        if not pd.isna(eur_num) and 0 <= eur_num <= 100:
            currency_val = "EUR (€)"
            price_val = round(float(eur_num), 2)
        elif not pd.isna(gbp_num) and 0 <= gbp_num <= 100:
            currency_val = "GBP (£)"
            price_val = round(float(gbp_num), 2)
        else:
            price_val = round(float(baseline.get(P_COL, DEFAULT_FORM_STATE["price_input"])), 2)
            notes.append(f"пропуск цены заполнен средним значением (${price_val:.2f})")
    elif price_num < 0 or price_num > 100:
        price_val = round(float(baseline.get(P_COL, DEFAULT_FORM_STATE["price_input"])), 2)
        notes.append(f"аномалия цены ({price_num:g}) очищена → ${price_val:.2f}")
    else:
        price_val = round(float(price_num), 2)

    # Маркетинг и бюджет (корректная обработка пропусков)
    w_num = pd.to_numeric(raw_row.get(W_COL), errors="coerce")
    if pd.isna(w_num) or w_num < 0 or w_num > 5000:
        na_wish = True
        wish_val = 0.0
        if not pd.isna(w_num):
            notes.append(f"аномалия предзаказов ({w_num:g}) переведена в пропуск")
    else:
        na_wish = False
        wish_val = round(float(w_num), 1)

    t_num = pd.to_numeric(raw_row.get(T_COL), errors="coerce")
    if pd.isna(t_num) or t_num < 0 or t_num > 50000:
        na_trailer = True
        trailer_val = 0.0
        if not pd.isna(t_num):
            notes.append(f"аномалия трейлера ({t_num:g}) переведена в пропуск")
    else:
        na_trailer = False
        trailer_val = round(float(t_num), 1)

    b_num = pd.to_numeric(raw_row.get(B_COL), errors="coerce")
    if pd.isna(b_num) or b_num <= 0 or b_num > 100000:
        na_budget = True
        budget_val = 500.0
        if not pd.isna(b_num):
            notes.append(f"аномалия бюджета ({b_num:g}) переведена в «не раскрыт»")
    else:
        na_budget = False
        budget_val = round(float(b_num), 1)

    state_vals = {
        "genre": genre,
        "engine": engine,
        "indie": _to_bool_flag(raw_row.get("Инди-игра"), True),
        "team": team_val,
        "currency": currency_val,
        "price_input": price_val,
        "multiplayer": _to_bool_flag(raw_row.get("Многопользовательский режим"), False),
        "early_access": _to_bool_flag(raw_row.get("Ранний доступ"), False),
        "controller": _to_bool_flag(raw_row.get("Поддержка контроллеров"), False),
        "langs": langs_val,
        "size_gb": size_val,
        "na_wish": na_wish,
        "na_trailer": na_trailer,
        "na_budget": na_budget,
        "wishlists": wish_val,
        "trailer_views": trailer_val,
        "budget": budget_val,
    }
    return state_vals, notes


def load_batch_row_into_editor(raw_row: dict, bundle: dict, display_name: str, prob_pct: float):
    """Перебрасывает выбранную игру из пакетной оценки CSV во вкладку «Оценка одного проекта»."""
    state_vals, notes = extract_ui_state_from_csv_row(raw_row, bundle)
    for k, v in state_vals.items():
        st.session_state[k] = _coerce_state_value(k, v) if k in DEFAULT_FORM_STATE else v
    st.session_state["_imported_batch_info"] = {
        "name": display_name,
        "prob_pct": float(prob_pct),
        "notes": notes,
    }
    st.session_state["_ab_notice"] = None
    st.session_state["_tab_switch_idx"] = 0
    st.session_state["_tab_switch_seq"] = safe_int(st.session_state.get("_tab_switch_seq", 0), 0) + 1


def dismiss_imported_banner():
    st.session_state["_imported_batch_info"] = None


def get_cached_batch_predictions(bundle: dict, df_in: pd.DataFrame, source_tag: str) -> dict:
    """Кеширует predict_batch в session_state, чтобы переключение стратегий и фильтров было мгновенным."""
    head_sig = tuple(str(x) for x in df_in.iloc[0].tolist()) if len(df_in) > 0 else ()
    tail_sig = tuple(str(x) for x in df_in.iloc[-1].tolist()) if len(df_in) > 1 else ()
    sig = (source_tag, len(df_in), tuple(df_in.columns), head_sig, tail_sig)
    cache = st.session_state.get("_batch_pred_cache")
    if cache and cache.get("sig") == sig:
        return cache["res"]
    res = predict_batch(bundle, df_in)
    st.session_state["_batch_pred_cache"] = {"sig": sig, "res": res}
    return res


def render_batch_distribution_html(
    probs: np.ndarray,
    high_cut: float = 0.50,
    low_cut: float = 0.25,
    strategy_short: str = "",
) -> str:
    """Светофорная полоса и 3 карточки распределения портфеля под выбранную стратегию."""
    n = max(len(probs), 1)
    n_green = int((probs >= high_cut).sum())
    n_amber = int(((probs >= low_cut) & (probs < high_cut)).sum())
    n_red = int((probs < low_cut).sum())
    p_g = (n_green / n) * 100.0
    p_a = (n_amber / n) * 100.0
    p_r = (n_red / n) * 100.0
    hi_pct = int(round(high_cut * 100.0))
    lo_pct = int(round(low_cut * 100.0))
    strat_suffix = f" · {html.escape(strategy_short)}" if strategy_short else ""

    return (
        '<div class="panel-card" style="padding:1.2rem 1.4rem;">'
        f'<div class="panel-label" style="margin-bottom:0.55rem;">Светофорное распределение портфеля{strat_suffix}</div>'
        '<div class="dist-bar">'
        f'<div class="dist-seg-g" style="width:{p_g:.1f}%;" title="Высокий потенциал (≥{hi_pct}%): {n_green} ({p_g:.1f}%)"></div>'
        f'<div class="dist-seg-a" style="width:{p_a:.1f}%;" title="Пограничная ({lo_pct}–{hi_pct}%): {n_amber} ({p_a:.1f}%)"></div>'
        f'<div class="dist-seg-r" style="width:{p_r:.1f}%;" title="Высокий риск (<{lo_pct}%): {n_red} ({p_r:.1f}%)"></div>'
        '</div>'
        '<div class="dist-grid">'
        '<div class="dist-card">'
        f'<div><div class="dist-title">Высокий потенциал (≥{hi_pct}%)</div><div class="dist-num">{n_green} шт.</div></div>'
        f'<span class="zone-pill badge-green">{p_g:.1f}%</span>'
        '</div>'
        '<div class="dist-card">'
        f'<div><div class="dist-title">Пограничная зона ({lo_pct}–{hi_pct}%)</div><div class="dist-num">{n_amber} шт.</div></div>'
        f'<span class="zone-pill badge-amber">{p_a:.1f}%</span>'
        '</div>'
        '<div class="dist-card">'
        f'<div><div class="dist-title">Высокий риск (&lt;{lo_pct}%)</div><div class="dist-num">{n_red} шт.</div></div>'
        f'<span class="zone-pill badge-red">{p_r:.1f}%</span>'
        '</div>'
        '</div></div>'
    )


def render_batch_portfolio_insights_html(out_df: pd.DataFrame, thr_pct: float) -> str:
    """Двухколоночная сводка портфеля: Топ-3 лидеров/рисков + разрез по жанрам."""
    if len(out_df) == 0:
        return ""

    sorted_desc = out_df.sort_values("Вероятность хита (%)", ascending=False)
    top_n = min(3, len(sorted_desc))
    leaders = sorted_desc.head(top_n)
    rem_after_leaders = sorted_desc.iloc[top_n:]
    if len(rem_after_leaders) >= 3:
        risks = rem_after_leaders.tail(3).iloc[::-1]
    elif len(rem_after_leaders) > 0:
        risks = rem_after_leaders.iloc[::-1]
    else:
        risks = sorted_desc.tail(min(3, len(sorted_desc))).iloc[::-1]

    def _row_title(r) -> str:
        if "Название игры" in out_df.columns and not pd.isna(r["Название игры"]):
            return str(r["Название игры"])
        if "id" in out_df.columns and not pd.isna(r["id"]):
            return f"ID {r['id']}"
        return f"Игра №{int(r['№'])}"

    def _render_port_items(sub_df: pd.DataFrame, pill_cls: str) -> str:
        items = []
        for _, r in sub_df.iterrows():
            num_val = int(r["№"]) if "№" in out_df.columns else 0
            title = html.escape(_row_title(r))
            genre_part = ""
            if "Жанр" in out_df.columns and not pd.isna(r["Жанр"]):
                genre_part = f'<span class="port-genre">· {html.escape(str(r["Жанр"]))}</span>'
            prob_v = float(r["Вероятность хита (%)"])
            items.append(
                f'<div class="port-item">'
                f'<div class="port-item-left">'
                f'<span class="port-num">#{num_val}</span>'
                f'<span class="port-name" title="{title}">{title}</span>'
                f'{genre_part}'
                f'</div>'
                f'<span class="zone-pill {pill_cls}">{prob_v:.1f}%</span>'
                f'</div>'
            )
        return "".join(items)

    left_card = (
        '<div class="panel-card" style="margin-bottom:0; padding:1.25rem 1.4rem;">'
        '<div class="panel-label" style="margin-bottom:0.55rem;">Топ-3 лидера и Топ-3 зоны риска</div>'
        '<div class="port-subhead">Лучший коммерческий потенциал</div>'
        f'{_render_port_items(leaders, "badge-green")}'
        '<div class="port-subhead">Наибольший риск невостребованности</div>'
        f'{_render_port_items(risks, "badge-red")}'
        '</div>'
    )

    if "Жанр" in out_df.columns and out_df["Жанр"].dropna().nunique() > 0:
        tmp = out_df[["Жанр", "Вероятность хита (%)"]].copy()
        tmp["Жанр"] = tmp["Жанр"].fillna("Не указан").astype(str)
        tmp["_is_hit"] = (tmp["Вероятность хита (%)"] >= thr_pct).astype(int)
        grp = (
            tmp.groupby("Жанр", as_index=False)
            .agg(
                games=("Вероятность хита (%)", "count"),
                mean_prob=("Вероятность хита (%)", "mean"),
                hits=("_is_hit", "sum"),
            )
            .sort_values(["mean_prob", "games"], ascending=[False, False])
        )
        total_genres = len(grp)
        top_grp = grp.head(8)
        g_rows = []
        for _, gr in top_grp.iterrows():
            mp = float(gr["mean_prob"])
            bw = min(max(mp, 4.0), 100.0)
            g_cnt = int(gr["games"])
            g_hits = int(gr["hits"])
            g_rows.append(
                f'<div class="genre-row">'
                f'<div class="genre-name" title="{html.escape(str(gr["Жанр"]))}">{html.escape(str(gr["Жанр"]))}</div>'
                f'<div class="genre-bar-bg"><div class="genre-bar-fill" style="width:{bw:.1f}%;"></div></div>'
                f'<div class="genre-stat">{mp:.1f}% <span>({g_hits}/{g_cnt})</span></div>'
                f'</div>'
            )
        extra_note = f" · показаны топ-8 из {total_genres}" if total_genres > 8 else ""
        right_card = (
            '<div class="panel-card" style="margin-bottom:0; padding:1.25rem 1.4rem;">'
            '<div class="panel-label" style="margin-bottom:0.2rem;">Разрез по жанрам: средний Hit Score</div>'
            f'<div class="mini-note" style="margin:0 0 0.55rem 0;">В скобках: число хитов / всего игр по порогу ≥{thr_pct:.0f}%{extra_note}</div>'
            f'{"".join(g_rows)}'
            '</div>'
        )
    else:
        probs_s = out_df["Вероятность хита (%)"].to_numpy(dtype=float)
        q_rows = []
        for lbl, q in [("Топ-10% лучших игр", 90), ("Топ-25% игр", 75), ("Типовой уровень (середина)", 50), ("Нижние 25% игр", 25)]:
            qv = float(np.percentile(probs_s, q))
            q_rows.append(
                f'<div class="genre-row">'
                f'<div class="genre-name">{lbl}</div>'
                f'<div class="genre-bar-bg"><div class="genre-bar-fill" style="width:{min(max(qv, 4.0), 100.0):.1f}%;"></div></div>'
                f'<div class="genre-stat">{qv:.1f}%</div>'
                f'</div>'
            )
        right_card = (
            '<div class="panel-card" style="margin-bottom:0; padding:1.25rem 1.4rem;">'
            '<div class="panel-label" style="margin-bottom:0.55rem;">Распределение вероятности по портфелю</div>'
            f'{"".join(q_rows)}'
            '</div>'
        )

    return f'<div class="port-grid">{left_card}{right_card}</div>'


def build_portfolio_report_html(
    out_df: pd.DataFrame,
    strat_cfg: dict,
    n_anom_tot: int,
    n_na_tot: int,
    ens_auc: float = 0.89394,
    pub_lb: float = 0.87370,
) -> str:
    """Автономный HTML/PDF-отчёт по всему портфелю CSV (A4 @media print)."""
    now_str = datetime.datetime.now().strftime("%d.%m.%Y %H:%M")
    n_tot = max(len(out_df), 1)
    probs_pct = out_df["Вероятность хита (%)"].to_numpy(dtype=float)
    thr_pct = float(strat_cfg["thr"]) * 100.0
    n_hits = int((probs_pct >= thr_pct).sum())
    hit_share = n_hits / n_tot * 100.0
    hi_cnt = int((out_df["Зона"] == "Высокий потенциал").sum())
    mid_cnt = int((out_df["Зона"] == "Пограничная").sum())
    lo_cnt = int((out_df["Зона"] == "Высокий риск").sum())

    genre_section = ""
    if "Жанр" in out_df.columns and out_df["Жанр"].dropna().nunique() > 0:
        tmp = out_df[["Жанр", "Вероятность хита (%)"]].copy()
        tmp["Жанр"] = tmp["Жанр"].fillna("Не указан").astype(str)
        tmp["_hit"] = (tmp["Вероятность хита (%)"] >= thr_pct).astype(int)
        grp = (
            tmp.groupby("Жанр", as_index=False)
            .agg(games=("Вероятность хита (%)", "count"), mean_p=("Вероятность хита (%)", "mean"), hits=("_hit", "sum"))
            .sort_values(["mean_p", "games"], ascending=[False, False])
            .head(12)
        )
        g_rows = "".join(
            f'<tr><td>{html.escape(str(r["Жанр"]))}</td>'
            f'<td class="num">{int(r["games"])}</td>'
            f'<td class="num">{int(r["hits"])} ({int(r["hits"]) / max(int(r["games"]), 1) * 100:.0f}%)</td>'
            f'<td class="num"><b>{float(r["mean_p"]):.1f}%</b></td></tr>'
            for _, r in grp.iterrows()
        )
        genre_section = (
            '<div class="section" style="margin-top:16px;">'
            '<h2>Разрез портфеля по жанрам</h2>'
            '<table><thead><tr><th>Жанр</th><th class="num">Игр</th><th class="num">Хитов</th><th class="num">Средний Hit Score</th></tr></thead>'
            f'<tbody>{g_rows}</tbody></table></div>'
        )

    top_df = out_df.sort_values("Вероятность хита (%)", ascending=False).head(15)
    t_rows = []
    for _, r in top_df.iterrows():
        name_val = (
            str(r["Название игры"])
            if "Название игры" in out_df.columns and not pd.isna(r["Название игры"])
            else (f"ID {r['id']}" if "id" in out_df.columns else f"Игра №{int(r['№'])}")
        )
        g_val = str(r["Жанр"]) if "Жанр" in out_df.columns and not pd.isna(r["Жанр"]) else "—"
        zone_v = str(r["Зона"])
        z_cls = "pos" if zone_v == "Высокий потенциал" else ("neg" if zone_v == "Высокий риск" else "")
        t_rows.append(
            f'<tr><td class="num">#{int(r["№"])}</td><td><b>{html.escape(name_val)}</b></td>'
            f'<td>{html.escape(g_val)}</td><td class="num {z_cls}"><b>{float(r["Вероятность хита (%)"]):.1f}%</b></td>'
            f'<td>{html.escape(zone_v)}</td></tr>'
        )

    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>Steam Hit Prediction — Сводный отчёт по портфелю</title>
<style>
@page {{ size: A4 portrait; margin: 12mm; }}
* {{ box-sizing: border-box; }}
body {{
    font-family: 'Segoe UI', -apple-system, Arial, sans-serif;
    background: #090a0d; color: #f4f4f6; margin: 0; padding: 24px;
    -webkit-print-color-adjust: exact; print-color-adjust: exact;
}}
.wrap {{ max-width: 860px; margin: 0 auto; background: #12141a; border: 1px solid #272a33; border-radius: 18px; padding: 24px 30px; }}
.top-bar {{ display: flex; align-items: flex-start; justify-content: space-between; gap: 16px; }}
.print-btn {{ background: linear-gradient(135deg, #fb923c, #f59e0b); color: #0b0c10; border: none; border-radius: 10px; padding: 9px 16px; font-size: 13px; font-weight: 700; cursor: pointer; }}
.kicker {{ font-size: 11px; letter-spacing: 0.14em; text-transform: uppercase; color: #fb923c; font-weight: 700; }}
h1 {{ margin: 5px 0 5px; font-size: 22px; }}
h2 {{ font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.08em; color: #fb923c; margin: 0 0 8px; }}
.meta {{ color: #a1a1aa; font-size: 12.5px; margin-bottom: 14px; }}
.kpi {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 14px; }}
.kcard {{ background: #181b22; border: 1px solid #272a33; border-radius: 12px; padding: 11px 13px; }}
.klbl {{ font-size: 10.5px; text-transform: uppercase; color: #a1a1aa; margin-bottom: 4px; }}
.kval {{ font-size: 20px; font-weight: 800; color: #f4f4f6; }}
.ksub {{ font-size: 11px; color: #fb923c; margin-top: 2px; }}
.section {{ break-inside: avoid; page-break-inside: avoid; }}
table {{ width: 100%; border-collapse: collapse; background: #181b22; border: 1px solid #272a33; border-radius: 10px; overflow: hidden; font-size: 12px; }}
th {{ text-align: left; padding: 7px 10px; background: #1a1d24; color: #a1a1aa; font-size: 10.5px; text-transform: uppercase; border-bottom: 1px solid #272a33; }}
td {{ padding: 6px 10px; border-bottom: 1px solid #272a33; }}
tr:last-child td {{ border-bottom: none; }}
.num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
.pos {{ color: #34d399; }}
.neg {{ color: #f87171; }}
.foot {{ margin-top: 16px; font-size: 11px; color: #a1a1aa; text-align: right; border-top: 1px solid #272a33; padding-top: 8px; }}
@media print {{
    body {{ background: #fff !important; color: #111318 !important; padding: 0 !important; }}
    .no-print {{ display: none !important; }}
    .wrap {{ background: #fff !important; border: none !important; padding: 0 !important; max-width: 100% !important; }}
    .kicker, h2, .ksub {{ color: #c2410c !important; }}
    .meta, .foot, .klbl {{ color: #52525b !important; }}
    .kcard, table {{ background: #fff !important; border: 1px solid #d4d4d8 !important; }}
    .kval, td {{ color: #111318 !important; }}
    th {{ background: #f4f4f5 !important; color: #3f3f46 !important; border-bottom-color: #d4d4d8 !important; }}
    td {{ border-bottom-color: #e4e4e7 !important; }}
    .pos {{ color: #047857 !important; }}
    .neg {{ color: #b91c1c !important; }}
}}
</style>
</head>
<body>
<div class="wrap">
  <div class="top-bar">
    <div>
      <div class="kicker">СИБИНТЕК-СОФТ × СГТУ · Steam Hit Prediction</div>
      <h1>Сводный отчёт по портфелю релизов</h1>
    </div>
    <button class="print-btn no-print" onclick="window.print()">Печать / Сохранить в PDF</button>
  </div>
  <div class="meta">Сформирован: {now_str} · Стратегия: {html.escape(str(strat_cfg["short"]))} · Порог статуса «Хит»: ≥{thr_pct:.0f}%</div>
  <div class="kpi section">
    <div class="kcard"><div class="klbl">Всего игр</div><div class="kval">{len(out_df)}</div><div class="ksub">очищено аномалий: {n_anom_tot}</div></div>
    <div class="kcard"><div class="klbl">Прогноз «Хит»</div><div class="kval">{n_hits}</div><div class="ksub">{hit_share:.1f}% портфеля</div></div>
    <div class="kcard"><div class="klbl">Средний Hit Score</div><div class="kval">{probs_pct.mean():.1f}%</div><div class="ksub">типовой уровень: {np.median(probs_pct):.1f}%</div></div>
    <div class="kcard"><div class="klbl">Светофор (З / Ж / К)</div><div class="kval">{hi_cnt} / {mid_cnt} / {lo_cnt}</div><div class="ksub">пропусков: {n_na_tot}</div></div>
  </div>
  {genre_section}
  <div class="section" style="margin-top:16px;">
    <h2>Топ-{len(top_df)} проектов портфеля по вероятности хита</h2>
    <table>
      <thead><tr><th class="num">№</th><th>Проект</th><th>Жанр</th><th class="num">Hit Score</th><th>Зона</th></tr></thead>
      <tbody>{"".join(t_rows)}</tbody>
    </table>
  </div>
  <div class="foot">Ансамбль 4 моделей (стекинг) · 3×10-Fold OOF ROC-AUC = {ens_auc:.5f} · Public LB = {pub_lb:.5f}</div>
</div>
</body>
</html>"""


def render_batch_table_html(out_df: pd.DataFrame) -> str:
    """Единая тёмная таблица для пакетного скоринга (работает с пагинацией на любом объёме CSV)."""
    headers = "".join(f'<th>{html.escape(str(c))}</th>' for c in out_df.columns)
    rows_html = []
    for _, r in out_df.iterrows():
        cells = []
        for c in out_df.columns:
            val = r[c]
            if c == "№":
                cells.append(f'<td style="color:var(--a1); font-weight:700; white-space:nowrap;">#{int(val)}</td>')
            elif c == "Зона":
                cls = "badge-green" if val == "Высокий потенциал" else ("badge-amber" if val == "Пограничная" else "badge-red")
                cells.append(f'<td><span class="zone-pill {cls}">{html.escape(str(val))}</span></td>')
            elif c.startswith("Класс"):
                cls = "badge-green" if str(val) in ("Потенциальный хит", "Хит") else "badge-red"
                cells.append(f'<td><span class="zone-pill {cls}">{html.escape(str(val))}</span></td>')
            elif c == "Вероятность хита (%)":
                cells.append(f'<td class="num-col"><b>{float(val):.2f}%</b></td>')
            elif c in ("Вероятность (доля)", "Аномалий очищено"):
                cells.append(f'<td class="num-col">{html.escape(str(val))}</td>')
            else:
                cell_txt = "—" if (val is None or pd.isna(val)) else str(val)
                cells.append(f'<td>{html.escape(cell_txt)}</td>')
        rows_html.append(f'<tr>{"".join(cells)}</tr>')
    return (
        '<div class="glass-table-wrap" style="margin-bottom:0.9rem;">'
        f'<table class="glass-table"><thead><tr>{headers}</tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody></table></div>'
    )

def render_history_table_html(history: list[dict]) -> str:
    """Таблица истории проверок за сессию."""
    rows_html = []
    for idx, item in enumerate(history, start=1):
        prob_pct = float(item["prob"]) * 100.0
        zone = "Высокий потенциал" if prob_pct >= 50.0 else ("Пограничная" if prob_pct >= 25.0 else "Высокий риск")
        cls = "badge-green" if prob_pct >= 50.0 else ("badge-amber" if prob_pct >= 25.0 else "badge-red")
        w_txt = "пропуск" if item["state"]["na_wish"] else f"{float(item['state']['wishlists']):.1f}k"
        rows_html.append(
            f'<tr>'
            f'<td>#{idx}</td>'
            f'<td>{html.escape(item["time"])}</td>'
            f'<td><b>{html.escape(item["label"])}</b></td>'
            f'<td>{html.escape(item["state"]["genre"])}</td>'
            f'<td class="num-col">${float(item["price_usd"]):.2f}</td>'
            f'<td class="num-col">{w_txt}</td>'
            f'<td class="num-col"><b>{prob_pct:.1f}%</b></td>'
            f'<td><span class="zone-pill {cls}">{zone}</span></td>'
            f'</tr>'
        )
    return (
        '<div class="glass-table-wrap" style="margin-bottom:0.9rem;">'
        '<table class="glass-table">'
        '<thead><tr>'
        '<th>#</th><th>Время</th><th>Снимок</th><th>Жанр</th>'
        '<th class="num-col">Цена ($)</th><th class="num-col">Предзаказы</th>'
        '<th class="num-col">Hit Score</th><th>Зона</th>'
        '</tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody>'
        '</table></div>'
    )


def render_ab_diff_table_html(snap_a: dict, snap_b: dict) -> str:
    """Таблица отличий параметров между Вариантом А и Текущим Б."""
    fields = [
        ("Жанр", snap_a["state"]["genre"], snap_b["state"]["genre"]),
        ("Движок", snap_a["state"]["engine"], snap_b["state"]["engine"]),
        ("Цена (USD)", f"${snap_a['price_usd']:.2f}", f"${snap_b['price_usd']:.2f}"),
        ("Предзаказы", "пропуск" if snap_a["state"]["na_wish"] else f"{snap_a['state']['wishlists']:.1f} тыс.",
                      "пропуск" if snap_b["state"]["na_wish"] else f"{snap_b['state']['wishlists']:.1f} тыс."),
        ("Трейлер", "пропуск" if snap_a["state"]["na_trailer"] else f"{snap_a['state']['trailer_views']:.0f} тыс.",
                    "пропуск" if snap_b["state"]["na_trailer"] else f"{snap_b['state']['trailer_views']:.0f} тыс."),
        ("Команда", f"{int(snap_a['state']['team'])} чел.", f"{int(snap_b['state']['team'])} чел."),
        ("Объём", f"{float(snap_a['state']['size_gb']):.1f} ГБ", f"{float(snap_b['state']['size_gb']):.1f} ГБ"),
        ("Языки", f"{int(snap_a['state']['langs'])} шт.", f"{int(snap_b['state']['langs'])} шт."),
        ("Инди-проект", "Да" if snap_a["state"]["indie"] else "Нет", "Да" if snap_b["state"]["indie"] else "Нет"),
        ("Мультиплеер", "Да" if snap_a["state"]["multiplayer"] else "Нет", "Да" if snap_b["state"]["multiplayer"] else "Нет"),
        ("Ранний доступ (Early Access)", "Да" if snap_a["state"]["early_access"] else "Нет", "Да" if snap_b["state"]["early_access"] else "Нет"),
        ("Контроллеры", "Да" if snap_a["state"]["controller"] else "Нет", "Да" if snap_b["state"]["controller"] else "Нет"),
        ("Бюджет издателя", "не раскрыт" if snap_a["state"]["na_budget"] else f"{snap_a['state']['budget']:.0f} тыс. $",
                            "не раскрыт" if snap_b["state"]["na_budget"] else f"{snap_b['state']['budget']:.0f} тыс. $"),
    ]
    diffs = [(k, va, vb) for k, va, vb in fields if va != vb]
    if not diffs:
        return (
            '<div class="val-box val-info" style="margin-bottom:0;">'
            'Параметры <b>Варианта А</b> и <b>Текущего Б</b> сейчас совпадают. Измените любые поля в форме выше, чтобы увидеть разницу.'
            '</div>'
        )
    rows = "".join(
        f'<tr><td><b>{html.escape(k)}</b></td><td>{html.escape(va)}</td><td><b>{html.escape(vb)}</b></td></tr>'
        for k, va, vb in diffs
    )
    return (
        '<div class="glass-table-wrap">'
        '<table class="glass-table">'
        '<thead><tr><th>Изменённый параметр</th><th>Вариант А</th><th>Текущий Б</th></tr></thead>'
        f'<tbody>{rows}</tbody></table></div>'
    )


def explain_factors(bundle: dict, row_dict: dict, current_prob: float) -> pd.DataFrame:
    """Батчевый расчёт вклада всех 13 факторов за 1 вызов predict_batch."""
    baseline = bundle["baseline_game"]
    labels = []
    alt_rows = []
    for col, label in FACTOR_LABELS.items():
        alt = row_dict.copy()
        alt[col] = baseline[col]
        yr = alt.get("Год выпуска")
        if yr is not None and not pd.isna(yr):
            alt["Год выпуска"] = min(max(float(yr), 2012.0), 2025.0)
        labels.append(label)
        alt_rows.append(alt)

    alt_probs = predict_batch(bundle, pd.DataFrame(alt_rows))["prob"]
    deltas = (float(current_prob) - alt_probs) * 100.0
    df_imp = pd.DataFrame({"Фактор": labels, "Влияние": deltas})
    df_imp["abs"] = df_imp["Влияние"].abs()
    return df_imp.sort_values("abs", ascending=False).head(7).drop(columns=["abs"])


def compute_what_if(bundle: dict, row_dict: dict, current_prob: float) -> list[dict]:
    """Батчевая симуляция управляемых бизнес-рычагов за 1 вызов predict_batch."""
    scenarios = []
    wish = row_dict.get(W_COL)
    trailer = row_dict.get(T_COL)
    price = row_dict.get(P_COL, 0.0)
    langs = row_dict.get("Количество поддерживаемых языков", 1.0)

    if not pd.isna(wish):
        new_w = round(min(float(wish) * 1.5 + 5.0, 5000.0), 1)
        scenarios.append((
            "wish_up",
            f"Поднять предзаказы до {new_w:.1f} тыс. шт. (+50%)",
            {W_COL: new_w},
            {"na_wish": False, "wishlists": new_w},
        ))
    if not pd.isna(trailer):
        new_t = round(min(float(trailer) * 1.5 + 15.0, 50000.0), 0)
        scenarios.append((
            "trailer_up",
            f"Поднять просмотры трейлера до {new_t:.0f} тыс. (+50%)",
            {T_COL: new_t},
            {"na_trailer": False, "trailer_views": float(new_t)},
        ))
    if row_dict.get("Многопользовательский режим", 0) == 0:
        scenarios.append((
            "mp_on",
            "Добавить мультиплеер / кооператив",
            {"Многопользовательский режим": 1.0},
            {"multiplayer": True},
        ))
    if row_dict.get("Поддержка контроллеров", 0) == 0:
        scenarios.append((
            "ctrl_on",
            "Добавить поддержку контроллеров",
            {"Поддержка контроллеров": 1.0},
            {"controller": True},
        ))
    if row_dict.get("Ранний доступ", 0) == 1:
        scenarios.append((
            "ea_off",
            "Отказаться от Early Access (полный релиз)",
            {"Ранний доступ": 0.0},
            {"early_access": False},
        ))
    if langs < 12:
        scenarios.append((
            "langs_12",
            "Расширить локализацию до 12 языков",
            {"Количество поддерживаемых языков": 12.0},
            {"langs": 12},
        ))
    if price < 15.0:
        scenarios.append((
            "price_25",
            "Перевести цену в сегмент $24.99",
            {P_COL: 24.99},
            {"currency": "USD ($)", "price_input": 24.99},
        ))

    if not scenarios:
        return []

    alt_rows = []
    for _, _, row_changes, _ in scenarios:
        alt = row_dict.copy()
        alt.update(row_changes)
        yr = alt.get("Год выпуска")
        if yr is not None and not pd.isna(yr):
            alt["Год выпуска"] = min(max(float(yr), 2012.0), 2025.0)
        alt_rows.append(alt)

    alt_probs = predict_batch(bundle, pd.DataFrame(alt_rows))["prob"]

    results = []
    for (key_id, title, _, ui_changes), alt_prob in zip(scenarios, alt_probs):
        delta_pp = (float(alt_prob) - float(current_prob)) * 100.0
        if delta_pp > 0.3:
            results.append({
                "id": key_id,
                "title": title,
                "new_prob": float(alt_prob) * 100.0,
                "delta_pp": delta_pp,
                "ui_changes": ui_changes,
            })

    results.sort(key=lambda x: x["delta_pp"], reverse=True)
    return results[:4]


def render_factors_html(df_exp: pd.DataFrame) -> str:
    max_abs = max(float(df_exp["Влияние"].abs().max()), 5.0)
    rows_html = []
    for idx, (_, row) in enumerate(df_exp.iterrows()):
        name = html.escape(str(row["Фактор"]))
        val = float(row["Влияние"])
        width_pct = min((abs(val) / max_abs) * 48.0, 48.0)
        delay_ms = idx * 45

        if val >= 0.05:
            left_pct = 50.0
            bar_bg = "linear-gradient(90deg, #10b981, #34d399)"
            bar_dir_cls = "factor-bar-pos"
            val_cls = "val-pos"
            val_txt = f"+{val:.1f}%"
        elif val <= -0.05:
            left_pct = 50.0 - width_pct
            bar_bg = "linear-gradient(90deg, #f87171, #ef4444)"
            bar_dir_cls = "factor-bar-neg"
            val_cls = "val-neg"
            val_txt = f"{val:.1f}%"
        else:
            left_pct = 50.0
            width_pct = 0.0
            bar_bg = "#a1a1aa"
            bar_dir_cls = "factor-bar-pos"
            val_cls = "val-neu"
            val_txt = "0.0%"

        rows_html.append(
            f'<div class="factor-row" style="animation-delay:{delay_ms}ms;">'
            f'<div class="factor-name" title="{name}">{name}</div>'
            f'<div class="factor-track"><div class="factor-zero"></div>'
            f'<div class="factor-bar {bar_dir_cls}" style="left:{left_pct:.2f}%; width:{width_pct:.2f}%; background:{bar_bg}; animation-delay:{delay_ms + 50}ms;"></div></div>'
            f'<div class="factor-val {val_cls}" style="animation-delay:{delay_ms + 90}ms;">{val_txt}</div>'
            f'</div>'
        )
    return "<div>" + "".join(rows_html) + "</div>"


DEFAULT_FORM_STATE = {
    "genre": "RPG",
    "engine": "Unreal Engine",
    "indie": True,
    "team": 15,
    "currency": "USD ($)",
    "price_input": 19.99,
    "multiplayer": True,
    "early_access": False,
    "controller": True,
    "langs": 10,
    "size_gb": 12.0,
    "na_wish": False,
    "na_trailer": False,
    "na_budget": True,
    "wishlists": 55.0,
    "trailer_views": 180.0,
    "budget": 500.0,
}


def init_state():
    defaults = {
        **DEFAULT_FORM_STATE,
        "studio_sec_id": "factors",
        "baseline_a": None,
        "eval_history": [],
        "_ab_notice": None,
        "intro_seq": 1,
        "_use_demo_batch": False,
        "batch_strategy": "balanced",
        "batch_page_num": 1,
        "_imported_batch_info": None,
        "_tab_switch_seq": 0,
        "_tab_switch_idx": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def safe_int(val, default: int = 0) -> int:
    if isinstance(val, bool) or val is None:
        return default
    if isinstance(val, (int, np.integer)):
        return int(val)
    try:
        return int(val)
    except (ValueError, TypeError):
        return default


def replay_intro():
    st.session_state["intro_seq"] = safe_int(st.session_state.get("intro_seq", 1), 1) + 1


def reset_defaults():
    for k, v in DEFAULT_FORM_STATE.items():
        st.session_state[k] = v
    st.session_state["preset_selector"] = "custom"
    st.session_state["_imported_batch_info"] = None
    st.session_state["_ab_notice"] = None
    st.session_state["_delta_last_key"] = None
    st.session_state["_delta_last_prob"] = None
    st.session_state["_delta_last_pp"] = None


def set_studio_section(sec_id: str):
    st.session_state["studio_sec_id"] = sec_id


def capture_current_snapshot(prob: float, models: dict, price_usd: float, label: str = "") -> dict:
    st_copy = {k: st.session_state[k] for k in STATE_SNAPSHOT_KEYS}
    if not label:
        label = f"{st_copy['genre']} · ${price_usd:.0f}"
    return {
        "time": datetime.datetime.now().strftime("%H:%M:%S"),
        "label": label,
        "prob": float(prob),
        "models": dict(models),
        "price_usd": float(price_usd),
        "state": st_copy,
    }


def save_to_history(snapshot: dict):
    if not snapshot or not isinstance(snapshot, dict):
        return
    hist = list(st.session_state.get("eval_history", []))
    if hist and hist[0].get("state") == snapshot.get("state"):
        hist[0] = snapshot
    else:
        hist.insert(0, snapshot)
    st.session_state["eval_history"] = hist[:12]
    st.session_state["hist_selector"] = 0
    st.session_state["_ab_notice"] = None


def clear_history():
    st.session_state["eval_history"] = []
    st.session_state["hist_selector"] = 0
    st.session_state["_ab_notice"] = None


def _coerce_state_value(key: str, val):
    default_v = DEFAULT_FORM_STATE[key]
    if isinstance(default_v, bool):
        return bool(val)
    if isinstance(default_v, int) and not isinstance(default_v, bool):
        return int(round(float(val)))
    if isinstance(default_v, float):
        return float(val)
    return str(val)


def restore_snapshot(snapshot: dict):
    if not snapshot or not isinstance(snapshot, dict):
        return
    st_map = snapshot.get("state")
    if not isinstance(st_map, dict):
        return
    for k, default_v in DEFAULT_FORM_STATE.items():
        if k in st_map and st_map[k] is not None:
            try:
                st.session_state[k] = _coerce_state_value(k, st_map[k])
            except (ValueError, TypeError):
                st.session_state[k] = default_v
    st.session_state["_imported_batch_info"] = None
    st.session_state["_ab_notice"] = None


def restore_variant_a():
    snap_a = st.session_state.get("baseline_a")
    if not snap_a:
        st.session_state["_ab_notice"] = "Сначала нажмите «Закрепить как А», чтобы сохранить эталон."
        return
    restore_snapshot(snap_a)


def restore_selected_history():
    hist = st.session_state.get("eval_history", [])
    if not hist:
        return
    idx = safe_int(st.session_state.get("hist_selector", 0), 0)
    if idx < 0 or idx >= len(hist):
        idx = 0
    restore_snapshot(hist[idx])


def pin_variant_a(snapshot: dict):
    if not snapshot or not isinstance(snapshot, dict):
        return
    st.session_state["baseline_a"] = snapshot
    save_to_history(snapshot)
    st.session_state["_ab_notice"] = None


def clear_variant_a():
    if st.session_state.get("baseline_a") is None:
        st.session_state["_ab_notice"] = "Вариант А сейчас не закреплён."
        return
    st.session_state["baseline_a"] = None
    st.session_state["_ab_notice"] = None


PRESET_CONFIGS = {
    "indie_hit": dict(
        genre="RPG", engine="Unity", indie=True,
        team=15, currency="USD ($)", price_input=19.99, multiplayer=True,
        early_access=False, controller=True, langs=12, size_gb=8.0,
        na_wish=False, na_trailer=False, na_budget=True,
        wishlists=95.0, trailer_views=320.0, budget=500.0,
    ),
    "aaa_hit": dict(
        genre="Shooter", engine="Unreal Engine", indie=False,
        team=220, currency="USD ($)", price_input=49.99, multiplayer=True,
        early_access=False, controller=True, langs=16, size_gb=65.0,
        na_wish=False, na_trailer=False, na_budget=False,
        wishlists=180.0, trailer_views=750.0, budget=8500.0,
    ),
    "early_pitch": dict(
        genre="Strategy", engine="Unreal Engine", indie=True,
        team=24, currency="EUR (€)", price_input=24.99, multiplayer=True,
        early_access=False, controller=False, langs=10, size_gb=14.0,
        na_wish=True, na_trailer=False, na_budget=True,
        wishlists=0.0, trailer_views=210.0, budget=500.0,
    ),
    "risky": dict(
        genre="Puzzle", engine="Godot", indie=True,
        team=3, currency="USD ($)", price_input=0.0, multiplayer=False,
        early_access=True, controller=False, langs=2, size_gb=0.8,
        na_wish=False, na_trailer=False, na_budget=True,
        wishlists=2.5, trailer_views=8.0, budget=500.0,
    ),
}


def detect_active_preset() -> str | None:
    """Автоматически определяет, совпадает ли текущая форма с одним из 4 быстрых сценариев."""
    for p_id, cfg in PRESET_CONFIGS.items():
        matched = True
        for k, expected in cfg.items():
            cur = st.session_state.get(k)
            if k == "wishlists" and cfg.get("na_wish"):
                continue
            if k == "trailer_views" and cfg.get("na_trailer"):
                continue
            if k == "budget" and cfg.get("na_budget"):
                continue
            if isinstance(expected, bool):
                if bool(cur) != expected:
                    matched = False
                    break
            elif isinstance(expected, (int, float)):
                try:
                    if abs(float(cur) - float(expected)) > 1e-3:
                        matched = False
                        break
                except Exception:
                    matched = False
                    break
            else:
                if cur != expected:
                    matched = False
                    break
        if matched:
            return p_id
    return None


PRESET_OPTIONS = ["custom", "indie_hit", "aaa_hit", "early_pitch", "risky"]
PRESET_LABELS = {
    "custom": "Свой сценарий (вручную)",
    "indie_hit": "Перспективный инди-хит · RPG · $19.99",
    "aaa_hit": "Крупный AAA-релиз · Shooter · $49.99",
    "early_pitch": "Ранняя стадия · Strategy (без предзаказов)",
    "risky": "Рискованный проект · Puzzle · Free",
}


def apply_preset(preset: str):
    vals = PRESET_CONFIGS.get(preset, PRESET_CONFIGS["risky"])
    for k, v in vals.items():
        st.session_state[k] = v
    st.session_state["_imported_batch_info"] = None
    st.session_state["_ab_notice"] = None


def on_preset_select():
    chosen = st.session_state.get("preset_selector", "custom")
    if chosen in PRESET_CONFIGS:
        apply_preset(chosen)


def apply_ui_changes(changes: dict):
    for k, v in changes.items():
        if k in DEFAULT_FORM_STATE:
            st.session_state[k] = _coerce_state_value(k, v)
        else:
            st.session_state[k] = v
    st.session_state["_ab_notice"] = None


@st.cache_data
def build_demo_portfolio_df() -> pd.DataFrame:
    """Портфель из 8 разноплановых игр (включая пропуск Wishlists и 1 аномалию для наглядной проверки очистки)."""
    return pd.DataFrame(
        [
            {
                "id": 101, "Название игры": "Cyber Odyssey: Steam", "Жанр": "RPG", "Год выпуска": 2025,
                "Инди-игра": 1, "Размер команды": 18, "Цена в долларах": 24.99,
                "Многопользовательский режим": 1, "Ранний доступ": 0, "Поддержка контроллеров": 1,
                "Количество поддерживаемых языков": 12, "Размер игры (ГБ)": 14.5,
                "Добавления в список желаемого (тыс.)": 95.0, "Просмотры трейлера (тыс.)": 340.0,
                "Игровой движок": "Unreal Engine", "Возрастное ограничение": 16, "Бюджет издателя (тыс.)": np.nan,
            },
            {
                "id": 102, "Название игры": "Titan Protocol", "Жанр": "Shooter", "Год выпуска": 2025,
                "Инди-игра": 0, "Размер команды": 210, "Цена в долларах": 49.99,
                "Многопользовательский режим": 1, "Ранний доступ": 0, "Поддержка контроллеров": 1,
                "Количество поддерживаемых языков": 16, "Размер игры (ГБ)": 68.0,
                "Добавления в список желаемого (тыс.)": 185.0, "Просмотры трейлера (тыс.)": 790.0,
                "Игровой движок": "Unreal Engine", "Возрастное ограничение": 18, "Бюджет издателя (тыс.)": 8500.0,
            },
            {
                "id": 103, "Название игры": "Starforge Tactics", "Жанр": "Strategy", "Год выпуска": 2025,
                "Инди-игра": 1, "Размер команды": 22, "Цена в долларах": 29.99,
                "Многопользовательский режим": 1, "Ранний доступ": 0, "Поддержка контроллеров": 0,
                "Количество поддерживаемых языков": 10, "Размер игры (ГБ)": 12.0,
                "Добавления в список желаемого (тыс.)": np.nan, "Просмотры трейлера (тыс.)": 220.0,
                "Игровой движок": "Unity", "Возрастное ограничение": 12, "Бюджет издателя (тыс.)": np.nan,
            },
            {
                "id": 104, "Название игры": "Neon Drifter", "Жанр": "Action", "Год выпуска": 2024,
                "Инди-игра": 1, "Размер команды": 11, "Цена в долларах": 14.99,
                "Многопользовательский режим": 0, "Ранний доступ": 1, "Поддержка контроллеров": 1,
                "Количество поддерживаемых языков": 8, "Размер игры (ГБ)": 5.5,
                "Добавления в список желаемого (тыс.)": 28.0, "Просмотры трейлера (тыс.)": 110.0,
                "Игровой движок": "Unity", "Возрастное ограничение": 12, "Бюджет издателя (тыс.)": np.nan,
            },
            {
                "id": 105, "Название игры": "Hollow Bastion", "Жанр": "Adventure", "Год выпуска": 2025,
                "Инди-игра": 1, "Размер команды": 14, "Цена в долларах": 19.99,
                "Многопользовательский режим": 0, "Ранний доступ": 0, "Поддержка контроллеров": 1,
                "Количество поддерживаемых языков": 11, "Размер игры (ГБ)": 9.2,
                "Добавления в список желаемого (тыс.)": 62.0, "Просмотры трейлера (тыс.)": 205.0,
                "Игровой движок": "Unreal Engine", "Возрастное ограничение": 12, "Бюджет издателя (тыс.)": np.nan,
            },
            {
                "id": 106, "Название игры": "Farm & Craft Co-op", "Жанр": "Simulation", "Год выпуска": 2024,
                "Инди-игра": 1, "Размер команды": 7, "Цена в долларах": 12.99,
                "Многопользовательский режим": 1, "Ранний доступ": 1, "Поддержка контроллеров": 1,
                "Количество поддерживаемых языков": 6, "Размер игры (ГБ)": 3.4,
                "Добавления в список желаемого (тыс.)": 19.0, "Просмотры трейлера (тыс.)": 65.0,
                "Игровой движок": "Godot", "Возрастное ограничение": 6, "Бюджет издателя (тыс.)": np.nan,
            },
            {
                "id": 107, "Название игры": "Pixel Runner X (аномалия цены)", "Жанр": "Platformer", "Год выпуска": 2024,
                "Инди-игра": 1, "Размер команды": 4, "Цена в долларах": -9.99,
                "Многопользовательский режим": 0, "Ранний доступ": 1, "Поддержка контроллеров": 1,
                "Количество поддерживаемых языков": 3, "Размер игры (ГБ)": 1.1,
                "Добавления в список желаемого (тыс.)": 5.5, "Просмотры трейлера (тыс.)": 18.0,
                "Игровой движок": "Unity", "Возрастное ограничение": 6, "Бюджет издателя (тыс.)": np.nan,
            },
            {
                "id": 108, "Название игры": "Tiny Puzzle: Steam", "Жанр": "Puzzle", "Год выпуска": 2024,
                "Инди-игра": 1, "Размер команды": 2, "Цена в долларах": 0.0,
                "Многопользовательский режим": 0, "Ранний доступ": 1, "Поддержка контроллеров": 0,
                "Количество поддерживаемых языков": 2, "Размер игры (ГБ)": 0.5,
                "Добавления в список желаемого (тыс.)": 1.8, "Просмотры трейлера (тыс.)": 6.5,
                "Игровой движок": "Godot", "Возрастное ограничение": 3, "Бюджет издателя (тыс.)": np.nan,
            },
        ]
    )


@st.cache_data
def build_sample_csv_bytes() -> bytes:
    return build_demo_portfolio_df().to_csv(index=False).encode("utf-8-sig")


@st.cache_data
def build_tab3_models_card_html(metrics_items: tuple[tuple[str, float], ...]) -> str:
    sorted_metrics = sorted(metrics_items, key=lambda x: x[1], reverse=True)
    model_rows = []
    for name, score in sorted_metrics:
        width = max(min((score - 0.875) / 0.025 * 100.0, 100.0), 10.0)
        is_best = name == "Stacked Ensemble"
        lbl = "Итоговый ансамбль (стекинг)" if is_best else MODEL_DISPLAY.get(name, name)
        weight_style = "font-weight:700; color:var(--text);" if is_best else "color:var(--text-muted);"
        fill_style = (
            "background: linear-gradient(90deg, var(--a1), var(--a2)); box-shadow: 0 0 10px var(--glow1);"
            if is_best else
            "background: var(--a1); opacity: 0.75;"
        )
        model_rows.append(
            f'<div class="model-row">'
            f'<div style="{weight_style}">{html.escape(lbl)}</div>'
            f'<div class="model-bar-bg"><div class="model-bar-fill" style="width:{width:.1f}%; {fill_style}"></div></div>'
            f'<div style="text-align:right; font-variant-numeric:tabular-nums; {weight_style}">{score:.5f}</div>'
            f'</div>'
        )
    return (
        '<div class="panel-card">'
        '<div class="panel-label">Сравнение моделей (3×10-Fold Stratified CV, метрика ROC-AUC)</div>'
        f'{"".join(model_rows)}'
        '</div>'
    )


@st.cache_data
def build_tab3_slices_card_html(slices_key: tuple[tuple[str, int, float, float], ...]) -> str:
    if not slices_key:
        return ""
    na_slices = [
        {"slice": s, "n": n, "hit_rate": hr, "auc": auc}
        for s, n, hr, auc in slices_key
    ]
    return (
        '<div class="panel-card">'
        '<div class="panel-label">Анализ ошибок по наличию маркетинговых данных</div>'
        '<div class="mini-note" style="margin-top:-0.35rem; margin-bottom:0.85rem;">'
        'Как меняется качество ансамбля (OOF ROC-AUC) в зависимости от полноты предрелизных маркетинговых сигналов'
        '</div>'
        f'{render_na_slices_cards_html(na_slices)}'
        '</div>'
    )


@st.cache_data(max_entries=8)
def parse_uploaded_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
    """Кешированный парсер CSV с автоподбором кодировки (UTF-8 / Windows-1251), разделителя (, / ; / tab) и очисткой заголовков."""
    last_exc = None
    for enc in ("utf-8-sig", "utf-8", "cp1251", "latin1"):
        try:
            text = raw_bytes.decode(enc)
            non_empty = [ln for ln in text.splitlines() if ln.strip()]
            sample_line = non_empty[0] if non_empty else ""
            if sample_line.count(";") > sample_line.count(",") and sample_line.count(";") >= sample_line.count("\t"):
                sep = ";"
            elif sample_line.count("\t") > sample_line.count(","):
                sep = "\t"
            else:
                sep = ","
            df = pd.read_csv(io.StringIO(text), sep=sep)
            df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
            df = df.loc[:, ~df.columns.duplicated()]
            df = df.dropna(how="all").reset_index(drop=True)
            return df
        except Exception as exc:
            last_exc = exc
    raise last_exc if last_exc is not None else ValueError("Не удалось распознать формат CSV")


def main():
    bundle = load_bundle()
    init_state()

    base_css, head_css = build_base_css()
    mount_runtime_engine(head_css)

    intro_seq = safe_int(st.session_state.get("intro_seq", 1), 1)
    tab_sw_seq = safe_int(st.session_state.get("_tab_switch_seq", 0), 0)
    tab_sw_idx = safe_int(st.session_state.get("_tab_switch_idx", 0), 0)
    render_runtime_shell(base_css, intro_seq, tab_sw_seq, tab_sw_idx)

    hero_uri = load_hero_image_data_uri()
    if hero_uri:
        hero_bg_style = f"background-image: url('{hero_uri}');"
    else:
        hero_bg_style = (
            f"background-image: radial-gradient(circle at 82% 50%, {THEME['a2']}55, transparent 45%), "
            f"linear-gradient(125deg, #0c0d11 0%, #14151b 55%, #1f1812 100%);"
        )

    top_left, top_right = st.columns([4.8, 1.2])
    with top_left:
        render_html(
            '<div class="topbar-label">'
            '<span class="live-dot"></span>'
            'СИБИНТЕК-СОФТ × СГТУ · ML Analytics Studio'
            '</div>'
        )
    with top_right:
        st.button("Повторить заставку", key="replay_intro_btn", on_click=replay_intro)

    ens_auc_hdr = bundle["metrics"].get("Stacked Ensemble", 0.89394) if bundle else 0.89394
    pub_lb_hdr = bundle.get("public_lb", 0.87370) if bundle else 0.87370

    render_html(
        f"""
        <div class="hero-banner" style="{hero_bg_style}">
            <div class="hero-overlay"></div>
            <svg class="hero-telemetry-svg" viewBox="0 0 560 220" preserveAspectRatio="xMaxYMid slice" aria-hidden="true">
                <path class="hero-trace-base" d="M 180 218 L 262 136 L 404 136 L 468 72 L 560 72" />
                <path class="hero-trace-soft" d="M 248 0 L 292 44 L 446 44 L 490 0" />
                <path class="hero-trace-pulse" d="M 180 218 L 262 136 L 404 136 L 468 72 L 560 72" />
                <circle class="hero-trace-node" cx="262" cy="136" r="3" />
                <circle class="hero-trace-node" cx="404" cy="136" r="2.8" />
                <circle class="hero-trace-dot" cx="468" cy="72" r="2.5" />
            </svg>
            <div class="hero-content">
                <div class="hero-badge">
                    <span class="live-dot"></span>
                    ML-система · 4 базовые модели
                </div>
                <h1 class="hero-title">Прогноз <span>коммерческого успеха</span> игры в Steam</h1>
                <p class="hero-subtitle">
                    Интерактивная система дорелизного скоринга: валидация данных, импутация пропусков,
                    разбор факторов, радар-профиль, кривые чувствительности, симулятор «Что, если» и сравнение сценариев А/Б.
                </p>
                <div class="hero-pills">
                    <div class="hero-pill">3×10-Fold OOF AUC: <b>{ens_auc_hdr:.5f}</b></div>
                    <div class="hero-pill">Public LB: <b>{pub_lb_hdr:.5f}</b></div>
                    <div class="hero-pill">Калибровка теста: <b>20.1% к 20.0%</b></div>
                </div>
            </div>
        </div>
        <div style="height: 0.4rem;"></div>
        """
    )

    if bundle is None or bundle.get("version") != EXPECTED_BUNDLE_VERSION:
        st.error(
            "Актуальный файл модели `model_bundle.joblib` не найден или устарел. "
            "Запустите в папке проекта команду `py train.py` (или прогоните `steam_hit_prediction_final.ipynb`), "
            "затем обновите страницу."
        )
        st.stop()

    tab_pred, tab_batch, tab_info = st.tabs(
        ["Оценка одного проекта", "Пакетная оценка (CSV)", "Модель и метрики"]
    )

    # ==========================================================
    # ВКЛАДКА 1: ОЦЕНКА ОДНОГО ПРОЕКТА
    # ==========================================================
    with tab_pred:
        imp_info = st.session_state.get("_imported_batch_info")
        if imp_info:
            ib_col1, ib_col2 = st.columns([5.2, 0.8])
            notes_txt = ""
            if imp_info.get("notes"):
                notes_txt = "<br><span style='opacity:0.86;'>Очистка при переносе: " + html.escape("; ".join(imp_info["notes"])) + "</span>"
            with ib_col1:
                render_html(
                    f'<div class="import-banner">'
                    f'<div><b>Загружено из CSV в детальный разбор:</b> {html.escape(str(imp_info["name"]))} '
                    f'(прогноз в портфеле: <b>{float(imp_info["prob_pct"]):.1f}%</b>) — ниже доступны факторы, радар-профиль и аналоги.{notes_txt}</div>'
                    f'</div>'
                )
            with ib_col2:
                st.button("Скрыть", key="dismiss_imp_banner_btn", on_click=dismiss_imported_banner)

        col_form, col_res = st.columns([1.05, 1.0], gap="large")

        rate_eur = float(bundle.get("rate_eur_usd", 1.0846))
        rate_gbp = float(bundle.get("rate_gbp_usd", 1.2990))
        baseline = bundle["baseline_game"]

        with col_form:
            with st.container(border=True):
                st.session_state["preset_selector"] = detect_active_preset() or "custom"
                render_html('<div class="panel-label preset-bar-anchor" style="margin-bottom:0.42rem;">Быстрый сценарий (пресет)</div>')
                st.selectbox(
                    "Быстрый сценарий",
                    PRESET_OPTIONS,
                    format_func=lambda pid: PRESET_LABELS[pid],
                    key="preset_selector",
                    on_change=on_preset_select,
                    label_visibility="collapsed",
                )
                render_html('<div style="height:0.35rem;"></div>')
                st.button("Сбросить параметры к базовым", key="reset_form_btn", on_click=reset_defaults, use_container_width=True)

                render_html('<div class="form-telemetry-divider" aria-hidden="true"><span class="ftd-node"></span><span class="ftd-line"></span></div>')
                render_html('<div class="panel-label">1. Основные параметры (каждое поле влияет на прогноз)</div>')
                if bundle["genres"] and st.session_state.get("genre") not in bundle["genres"]:
                    st.session_state["genre"] = bundle["genres"][0]
                if bundle["engines"] and st.session_state.get("engine") not in bundle["engines"]:
                    st.session_state["engine"] = bundle["engines"][0]
                c1, c2 = st.columns(2)
                with c1:
                    genre = st.selectbox("Жанр", bundle["genres"], key="genre")
                    team = st.number_input(
                        "Размер команды (чел.)",
                        step=1,
                        key="team",
                        help="Инди: обычно 1–30 чел., AA: 30–100, AAA: 100+. Диапазон: 1–1000.",
                    )
                    size_gb = st.number_input(
                        "Объём игры (ГБ)",
                        step=0.5,
                        key="size_gb",
                        help="Косвенный сигнал масштаба контента. Диапазон: 0.1–500 ГБ.",
                    )
                    langs = st.number_input(
                        "Поддерживаемые языки (шт.)",
                        step=1,
                        key="langs",
                        help="Локализация на 10+ языков расширяет охват в Steam. Диапазон: 1–50.",
                    )
                with c2:
                    engine = st.selectbox(
                        "Игровой движок",
                        bundle["engines"],
                        key="engine",
                        help="Учитывается деревьями CatBoost (25% веса модели); из линейных моделей исключён.",
                    )
                    _curr_fmt = {"USD ($)": "$ USD", "EUR (€)": "€ EUR", "GBP (£)": "£ GBP"}
                    currency = st.radio(
                        "Валюта цены",
                        ["USD ($)", "EUR (€)", "GBP (£)"],
                        format_func=lambda c: _curr_fmt.get(c, c),
                        horizontal=True,
                        key="currency",
                    )
                    price_input = st.number_input(
                        f"Цена ({currency.split()[0]})",
                        step=0.5,
                        key="price_input",
                        help="Автоматически пересчитывается в USD по среднему курсу датасета ($0–$100).",
                    )
                    if currency.startswith("EUR"):
                        price_usd = float(price_input) * rate_eur
                        render_html(
                            f'<div class="mini-note">Конвертация в USD: <b>${price_usd:.2f}</b> (курс {rate_eur:.4f})</div>'
                        )
                    elif currency.startswith("GBP"):
                        price_usd = float(price_input) * rate_gbp
                        render_html(
                            f'<div class="mini-note">Конвертация в USD: <b>${price_usd:.2f}</b> (курс {rate_gbp:.4f})</div>'
                        )
                    else:
                        price_usd = float(price_input)

                with st_container_box(border=False, key="feat_cards"):
                    render_html('<div class="feat-cards-anchor"></div>')
                    f1, f2 = st.columns(2, gap="small")
                    with f1:
                        indie = st.checkbox("Инди-проект", key="indie")
                        multiplayer = st.checkbox("Мультиплеер", key="multiplayer")
                    with f2:
                        early_access = st.checkbox("Ранний доступ (EA)", key="early_access")
                        controller = st.checkbox("Поддержка контроллеров", key="controller")

                render_html('<div class="form-telemetry-divider" aria-hidden="true"><span class="ftd-node"></span><span class="ftd-line"></span></div>')
                render_html('<div class="panel-label">2. Предрелизный маркетинг и бюджет</div>')
                m1, m2 = st.columns(2)
                with m1:
                    na_wish = st.checkbox("Предзаказы неизвестны (пропуск)", key="na_wish")
                    wishlists = st.number_input(
                        "Предзаказы (тыс. шт.)",
                        step=1.0,
                        disabled=na_wish,
                        key="wishlists",
                        help="Главный фактор модели: 50+ тыс. предзаказов — сильная заявка на хит.",
                    )
                with m2:
                    na_trailer = st.checkbox("Трейлер неизвестен (пропуск)", key="na_trailer")
                    trailer_views = st.number_input(
                        "Просмотры трейлера (тыс. просм.)",
                        step=5.0,
                        disabled=na_trailer,
                        key="trailer_views",
                        help="Суммарный охват трейлеров до релиза (в тыс. просмотров).",
                    )

                b1, b2 = st.columns([1.0, 1.0])
                with b1:
                    na_budget = st.checkbox("Бюджет издателя не раскрыт (94% игр)", key="na_budget")
                with b2:
                    budget = st.number_input(
                        "Бюджет издателя (тыс. $)",
                        step=50.0,
                        disabled=na_budget,
                        key="budget",
                        help="Опциональный сигнал: известен только у ~6% релизов (1–100000 тыс. $).",
                    )

            with st.expander("Исключённые признаки (по результатам отбора на CV)"):
                st.markdown(
                    """
На этапе отбора признаков проверены и **исключены из модели**, поэтому намеренно убраны из формы ввода:
* **Год выпуска** — корреляция с остатками `0.0051` (шум, ухудшает CV).
* **Возрастное ограничение** — корреляция с остатками `0.0149` (ухудшает CV).
* **Платформа** — константа (`Steam` во всех 8000 строках).
* **Название игры** — проверено через структурные фичи и `TF-IDF` (OOF ROC-AUC `0.4957`, случайный шум).
* **id** — технический идентификатор, не участвует в обучении.
"""
                )

        row_dict = {
            "Жанр": genre,
            "Год выпуска": float(baseline.get("Год выпуска", 2020.0)),
            "Инди-игра": float(int(indie)),
            "Размер команды": float(team),
            P_COL: float(price_usd),
            "Многопользовательский режим": float(int(multiplayer)),
            "Ранний доступ": float(int(early_access)),
            "Поддержка контроллеров": float(int(controller)),
            "Количество поддерживаемых языков": float(langs),
            "Размер игры (ГБ)": float(size_gb),
            W_COL: np.nan if na_wish else float(wishlists),
            T_COL: np.nan if na_trailer else float(trailer_views),
            "Игровой движок": engine,
            "Возрастное ограничение": float(baseline.get("Возрастное ограничение", 12.0)),
            B_COL: np.nan if na_budget else float(budget),
        }

        errors, warns = validate_game_input(row_dict)
        row_key = make_row_key(row_dict)

        with col_res:
            if errors:
                err_items = "".join(f"<li>{html.escape(e)}</li>" for e in errors)
                render_html(
                    f'<div class="val-box val-err"><b>Ошибка валидации ввода (расчёт остановлен):</b>'
                    f'<ul style="margin:0.35rem 0 0 1.1rem;">{err_items}</ul></div>'
                )
                render_html('<div class="val-box val-info" style="margin-bottom:0;">Исправьте выделенные поля слева или нажмите <b>«Сброс»</b> — прогноз и аналитическая студия обновятся автоматически.</div>')
            else:

                if warns:
                    warn_items = "".join(f"<li>{html.escape(w)}</li>" for w in warns)
                    render_html(
                        f'<div class="val-box val-warn"><b>Проверка ввода (предупреждения):</b>'
                        f'<ul style="margin:0.3rem 0 0 1.1rem;">{warn_items}</ul></div>'
                    )
                else:
                    render_html(
                        '<div class="val-box val-ok"><b>Проверка ввода пройдена:</b> все параметры в допустимых физических диапазонах.</div>'
                    )

                pred_res = get_cached_prediction(bundle, row_dict, row_key)
                prob = pred_res["prob"]
                prob_pct = prob * 100.0
                thr = float(bundle["threshold"])
                thr_pct = thr * 100.0
                base_pct = float(bundle.get("base_hit_rate", 0.20)) * 100.0
                pred_class_txt = "Потенциальный хит" if prob >= thr else "Вне зоны хита"

                cur_snapshot = capture_current_snapshot(prob, pred_res["models"], price_usd)

                if prob >= 0.50:
                    badge_cls, badge_txt, ring_color, zone_glow, verdict_cls = (
                        "badge-green", "Высокий потенциал",
                        "#10b981", "rgba(16, 185, 129, 0.24)", "verdict-green"
                    )
                    verdict_txt = (
                        "Рекомендуется к изданию. Профиль игры соответствует успешным релизам Steam — "
                        "целесообразно выделять полный производственный и маркетинговый бюджет."
                    )
                elif prob >= 0.25:
                    badge_cls, badge_txt, ring_color, zone_glow, verdict_cls = (
                        "badge-amber", "Пограничная зона",
                        "#f59e0b", "rgba(245, 158, 11, 0.24)", "verdict-amber"
                    )
                    verdict_txt = (
                        "Требуется проверка гипотез. Вместо крупного контракта лучше выдать грант на демо-версию и "
                        "трейлер, после чего повторить скоринг по фактическим предзаказам."
                    )
                else:
                    badge_cls, badge_txt, ring_color, zone_glow, verdict_cls = (
                        "badge-red", "Высокий риск",
                        "#ef4444", "rgba(239, 68, 68, 0.24)", "verdict-red"
                    )
                    verdict_txt = (
                        "Высокий риск невостребованности. При текущих параметрах проект вряд ли окупит "
                        "масштабное продвижение — посмотрите управляемые рычаги в аналитической студии ниже."
                    )

                cons_lbl, cons_cls, cons_spread, cons_desc = compute_model_consensus(pred_res["models"])
                prev_gauge_prob = st.session_state.get("_prev_gauge_prob")
                start_gauge_prob = 0.0 if prev_gauge_prob is None else float(prev_gauge_prob)
                st.session_state["_prev_gauge_prob"] = float(prob)
                start_pct = start_gauge_prob * 100.0
                gauge_svg = render_hud_gauge_svg(prob, thr, ring_color, zone_glow, start_prob=start_gauge_prob)

                prev_delta_key = st.session_state.get("_delta_last_key")
                prev_delta_prob = st.session_state.get("_delta_last_prob")
                if prev_delta_key is None:
                    st.session_state["_delta_last_key"] = row_key
                    st.session_state["_delta_last_prob"] = float(prob)
                    st.session_state["_delta_last_pp"] = None
                elif prev_delta_key != row_key:
                    diff_pp_live = (float(prob) - float(prev_delta_prob)) * 100.0
                    st.session_state["_delta_last_key"] = row_key
                    st.session_state["_delta_last_prob"] = float(prob)
                    st.session_state["_delta_last_pp"] = diff_pp_live if abs(diff_pp_live) >= 0.05 else 0.0

                live_delta_pp = st.session_state.get("_delta_last_pp")
                live_delta_html = ""
                if live_delta_pp is not None and abs(float(live_delta_pp)) >= 0.05:
                    d_val = float(live_delta_pp)
                    d_cls = "delta-pill-up" if d_val > 0 else "delta-pill-down"
                    d_arrow = "▲" if d_val > 0 else "▼"
                    d_sign = "+" if d_val > 0 else "−"
                    live_delta_html = (
                        f'<span class="live-delta-pill {d_cls}" title="Изменение к предыдущему расчёту">'
                        f'{d_arrow} {d_sign}{abs(d_val):.1f}%</span>'
                    )

                df_exp_hud = get_cached_factors(bundle, row_dict, row_key, prob)
                pos_f = df_exp_hud[df_exp_hud["Влияние"] >= 0.1].sort_values("Влияние", ascending=False)
                neg_f = df_exp_hud[df_exp_hud["Влияние"] <= -0.1].sort_values("Влияние", ascending=True)
                insight_parts = []
                if len(pos_f) > 0:
                    r_pos = pos_f.iloc[0]
                    insight_parts.append(
                        f'<span class="hud-insight-item">Драйвер: <b>{html.escape(str(r_pos["Фактор"]))}</b> '
                        f'<span class="ins-pos">(+{float(r_pos["Влияние"]):.1f}%)</span></span>'
                    )
                if len(neg_f) > 0:
                    r_neg = neg_f.iloc[0]
                    insight_parts.append(
                        f'<span class="hud-insight-item">Тормоз: <b>{html.escape(str(r_neg["Фактор"]))}</b> '
                        f'<span class="ins-neg">(−{abs(float(r_neg["Влияние"])):.1f}%)</span></span>'
                    )
                if len(insight_parts) == 1:
                    if len(pos_f) > 1 and len(neg_f) == 0:
                        r_pos2 = pos_f.iloc[1]
                        insight_parts.append(
                            f'<span class="hud-insight-item">Также в плюсе: <b>{html.escape(str(r_pos2["Фактор"]))}</b> '
                            f'<span class="ins-pos">(+{float(r_pos2["Влияние"]):.1f}%)</span></span>'
                        )
                    elif len(neg_f) > 1 and len(pos_f) == 0:
                        r_neg2 = neg_f.iloc[1]
                        insight_parts.append(
                            f'<span class="hud-insight-item">Также давит: <b>{html.escape(str(r_neg2["Фактор"]))}</b> '
                            f'<span class="ins-neg">(−{abs(float(r_neg2["Влияние"])):.1f}%)</span></span>'
                        )
                if insight_parts:
                    insight_html = (
                        '<div class="hud-insight-line">'
                        + '<span class="hud-insight-sep">·</span>'.join(insight_parts)
                        + '</div>'
                    )
                else:
                    insight_html = (
                        '<div class="hud-insight-line">'
                        '<span class="hud-insight-item">Профиль факторов близок к среднерыночной базе.</span>'
                        '</div>'
                    )

                imp_note_parts = []
                if na_wish:
                    imp_note_parts.append(f"предзаказы ≈ <b>{pred_res['imputed_wish']:.1f} тыс. шт.</b>")
                if na_trailer:
                    imp_note_parts.append(f"трейлер ≈ <b>{pred_res['imputed_trailer']:.1f} тыс. просм.</b>")
                imp_html = ""
                if imp_note_parts:
                    imp_html = (
                        f'<div class="val-box val-info" style="margin-bottom:0.85rem;">'
                        f'<b>Учёт неполных данных:</b> недостающие сигналы оценены по профилю игры ({", ".join(imp_note_parts)}).</div>'
                    )

                eff_wish = pred_res["imputed_wish"] if na_wish else float(wishlists)
                eff_trailer = pred_res["imputed_trailer"] if na_trailer else float(trailer_views)
                benches = get_cached_benches(bundle, row_key, genre, price_usd, eff_wish, eff_trailer)
                bench_pills = []
                if "wish" in benches:
                    bw = benches["wish"]
                    bench_pills.append(
                        f'<div class="bench-pill">Предзаказы в жанре {html.escape(genre)}: <b>выше, чем у {bw["pct"]:.0f}% игр</b> (в среднем {bw["median"]:.1f} тыс.)</div>'
                    )
                if "price" in benches:
                    bp = benches["price"]
                    bench_pills.append(
                        f'<div class="bench-pill">Цена в жанре {html.escape(genre)}: <b>выше, чем у {bp["pct"]:.0f}% игр</b> (в среднем ${bp["median"]:.2f})</div>'
                    )
                bench_html = f'<div class="bench-pill-row">{"".join(bench_pills)}</div>' if bench_pills else ""

                render_html(
                    f"""
                    <div class="hud-result-card" style="--zone-color:{ring_color}; --zone-glow:{zone_glow};">
                        <div class="hud-top-sweep" data-k="{prob_pct:.2f}"></div>
                        <span class="hud-corner hud-c-tl"></span>
                        <span class="hud-corner hud-c-tr"></span>
                        <span class="hud-corner hud-c-bl"></span>
                        <span class="hud-corner hud-c-br"></span>
                        <div class="hud-head-row">
                            <div class="panel-label" style="margin-bottom:0;">Итоговый прогноз модели</div>
                            <div class="thr-legend-note" title="Минимальная оценка, с которой проект считается хитом"><span class="thr-pip"></span>Порог хита на дуге: <b>{thr_pct:.0f}%</b></div>
                        </div>
                        <div class="score-hero">
                            <div class="gauge-wrap">
                                {gauge_svg}
                                <div class="gauge-center">
                                    <div class="gauge-num" data-start="{start_pct:.2f}" data-target="{prob_pct:.2f}">{start_pct:.1f}%</div>
                                    <div class="gauge-sub">Hit Score</div>
                                </div>
                            </div>
                            <div class="score-meta">
                                <div class="badge-row">
                                    <div class="prob-badge {badge_cls}">
                                        <span class="badge-dot"></span>{badge_txt}
                                    </div>
                                    {live_delta_html}
                                </div>
                                <div class="prob-unit">Итоговая оценка потенциала релиза по совокупности параметров проекта</div>
                                <div class="consensus-box">
                                    <div class="consensus-left">
                                        <span class="consensus-kicker">Надёжность прогноза</span>
                                        <span class="consensus-val">{html.escape(cons_desc)}</span>
                                    </div>
                                    <span class="consensus-pill {cons_cls}">
                                        <span class="badge-dot"></span>{cons_lbl}
                                    </span>
                                </div>
                            </div>
                        </div>
                        <div class="mkt-scale-wrap">
                            <div class="mkt-scale-head">
                                <span>Позиция на шкале успеха: <b>{prob_pct:.1f}%</b></span>
                                <span>Средний рынок: <b>{base_pct:.0f}%</b> · Порог хита: <b>{thr_pct:.0f}%</b></span>
                            </div>
                            <div class="mkt-scale-track">
                                <div class="mkt-scale-fill" style="width:{min(max(prob_pct, 0.0), 100.0):.1f}%; background:{ring_color};"></div>
                                <div class="mkt-scale-tick" style="left:{base_pct:.1f}%;" title="Средний рынок Steam: {base_pct:.0f}% игр становятся хитами"></div>
                                <div class="mkt-scale-tick mkt-scale-tick-thr" style="left:{thr_pct:.1f}%;" title="Порог статуса «Хит»: {thr_pct:.0f}%"></div>
                                <div class="mkt-scale-dot" style="left:{min(max(prob_pct, 1.5), 98.5):.1f}%; background:{ring_color};"></div>
                            </div>
                            <div class="mkt-scale-foot">
                                <span>0% риск</span>
                                <span>25%</span>
                                <span>50% потенциал</span>
                                <span>100%</span>
                            </div>
                        </div>
                        <div class="kpi-grid">
                            <div class="kpi-card">
                                <div class="kpi-title">Вердикт (порог {thr_pct:.0f}%)</div>
                                <div class="kpi-val">{pred_class_txt}</div>
                            </div>
                            <div class="kpi-card">
                                <div class="kpi-title">К среднему по рынку ({base_pct:.0f}%)</div>
                                <div class="kpi-val">{format_market_ratio_label(prob_pct, base_pct)}</div>
                            </div>
                            <div class="kpi-card kpi-card-price">
                                <div class="kpi-title">Цена (USD)</div>
                                <div class="kpi-val-price">${price_usd:.2f}</div>
                            </div>
                        </div>
                        {bench_html}
                        {insight_html}
                        {imp_html}
                        <div class="verdict-box {verdict_cls}">{verdict_txt}</div>
                    </div>
                    <div class="hud-action-bridge" aria-hidden="true">
                        <span class="hud-bridge-center"><i class="hud-bridge-node"></i></span>
                    </div>
                    """
                )

                def _build_report_bytes() -> bytes:
                    df_f = get_cached_factors(bundle, row_dict, row_key, prob)
                    return build_executive_report_html(
                        row_dict, pred_res, df_f, badge_txt, verdict_txt, thr_pct, price_usd, na_wish, na_trailer,
                        ens_auc=ens_auc_hdr, pub_lb=pub_lb_hdr,
                        benches=benches, snap_a=st.session_state.get("baseline_a"),
                    ).encode("utf-8")

                report_fname = f"steam_report_{re.sub(r'[^a-zA-Z0-9_-]+', '_', str(genre).lower()).strip('_') or 'game'}.html"
                hist_cnt = len(st.session_state.get("eval_history", []))
                hist_btn_lbl = f"В историю ({hist_cnt})" if hist_cnt > 0 else "В историю"

                with st_container_box(border=True, key="action_dock"):
                    render_html('<div class="action-dock-anchor"></div>')
                    act1, act2, act3 = st.columns(3, gap="small")
                    with act1:
                        pin_lbl = "Обновить А" if st.session_state["baseline_a"] is not None else "Закрепить как А"
                        st.button(
                            pin_lbl,
                            key="pin_a_top",
                            on_click=pin_variant_a,
                            args=(cur_snapshot,),
                            use_container_width=True,
                        )
                    with act2:
                        st.button(
                            hist_btn_lbl,
                            key="save_hist_top",
                            on_click=save_to_history,
                            args=(cur_snapshot,),
                            use_container_width=True,
                        )
                    with act3:
                        try:
                            st.download_button(
                                label="Скачать отчёт",
                                data=_build_report_bytes,
                                file_name=report_fname,
                                mime="text/html",
                                key="dl_exec_report",
                                use_container_width=True,
                            )
                        except Exception:
                            st.download_button(
                                label="Скачать отчёт",
                                data=_build_report_bytes(),
                                file_name=report_fname,
                                mime="text/html",
                                key="dl_exec_report_fb",
                                use_container_width=True,
                            )

                snap_a = st.session_state.get("baseline_a")
                if snap_a is not None:
                    a_pct = snap_a["prob"] * 100.0
                    diff_ab = prob_pct - a_pct
                    ab_cls = "badge-green" if diff_ab >= 0.05 else ("badge-red" if diff_ab <= -0.05 else "badge-amber")
                    render_html(
                        f"""
                        <div class="ab-strip">
                            <div>
                                <div class="ab-strip-title">Активное сравнение А и Б</div>
                                <div class="ab-strip-vals">
                                    Вариант А ({html.escape(snap_a['label'])}): <b>{a_pct:.1f}%</b>
                                    &nbsp;→&nbsp; Текущий Б: <b>{prob_pct:.1f}%</b>
                                </div>
                            </div>
                            <div class="ab-delta-pill {ab_cls}">{diff_ab:+.1f}%</div>
                        </div>
                        """
                    )

        # ==========================================================
        # ЭТАЖ 2: АНАЛИТИЧЕСКАЯ СТУДИЯ
        # ==========================================================
        if not errors:
            render_html(
                '<div class="studio-telemetry-divider" id="studio-telemetry-divider" aria-hidden="true">'
                '<span class="std-div-line std-div-left"></span>'
                '<span class="std-div-node"></span>'
                '<span class="std-div-line std-div-right"></span>'
                '<span class="std-div-pulse"></span>'
                '</div>'
                '<div class="studio-header studio-rail-anchor">'
                '<div class="studio-title">Аналитическая студия проекта</div>'
                '<div class="mini-note" style="margin:0;">Выберите раздел для глубокого разбора — расчёты кешируются мгновенно</div>'
                '</div>'
            )

            active_sec = st.session_state.get("studio_sec_id", "factors")
            with st_container_box(border=True, key="studio_dock"):
                render_html('<div class="studio-dock-anchor"></div>')
                nav_cols = st.columns([0.92, 0.88, 1.18, 1.28, 1.28], gap="small")
                for col, (sec_id, sec_title) in zip(nav_cols, STUDIO_SECTIONS):
                    with col:
                        st.button(
                            sec_title,
                            key=f"nav_studio_{sec_id}",
                            type="primary" if active_sec == sec_id else "secondary",
                            on_click=set_studio_section,
                            args=(sec_id,),
                            use_container_width=True,
                        )

            if active_sec == "factors":
                factors_html = get_cached_factors_html(bundle, row_dict, row_key, prob)

                model_breakdown_rows = []
                for m_key, m_prob in pred_res["models"].items():
                    mp = m_prob * 100.0
                    m_lbl = MODEL_DISPLAY.get(m_key, m_key)
                    model_breakdown_rows.append(
                        f'<div class="model-row">'
                        f'<div style="color:var(--text-muted);">{html.escape(m_lbl)}</div>'
                        f'<div class="model-bar-bg"><div class="model-bar-fill" style="width:{min(max(mp, 2.0), 100.0):.1f}%;"></div></div>'
                        f'<div style="text-align:right; font-weight:700; font-variant-numeric:tabular-nums;">{mp:.1f}%</div>'
                        f'</div>'
                    )

                sc1, sc2 = st.columns([1.05, 1.0], gap="large")
                with sc1:
                    render_html(
                        f"""
                        <div class="panel-card">
                            <div class="panel-label">Вклад факторов (влияние на вероятность хита, %)</div>
                            {factors_html}
                        </div>
                        """
                    )
                with sc2:
                    tech_imp_note = (
                        '<div class="mini-note" style="margin-top:0.75rem; padding-top:0.55rem; border-top:1px solid var(--border); margin-bottom:0;">'
                        'Техническая справка: при пропусках предзаказов или трейлера значения восстанавливаются регрессией '
                        '<code>BayesianRidge</code> с учётом индикатора пропуска.'
                        '</div>'
                    )
                    render_html(
                        f"""
                        <div class="panel-card">
                            <div class="panel-label">Оценка отдельных моделей</div>
                            <div class="mini-note" style="margin-top:-0.35rem; margin-bottom:0.65rem;">
                                Разброс оценок 4 моделей: <b>{cons_spread:.1f}%</b> (надёжность: {html.escape(cons_lbl.lower())}) · итоговый прогноз объединяет линейные и древовидные алгоритмы.
                            </div>
                            {"".join(model_breakdown_rows)}
                            {tech_imp_note}
                        </div>
                        """
                    )

            elif active_sec == "radar":
                axes = compute_radar_axes(bundle, genre, benches, row_dict, eff_wish, eff_trailer)
                radar_svg = render_svg_radar(axes)

                axis_rows = []
                for ax in axes:
                    diff = ax["val"] - ax["med"]
                    if diff >= 12.0:
                        pill_cls, pill_txt = "badge-green", "Выше рынка"
                    elif diff <= -12.0:
                        pill_cls, pill_txt = "badge-red", "Ниже рынка"
                    else:
                        pill_cls, pill_txt = "badge-blue", "В норме"
                    axis_rows.append(
                        f'<div class="radar-row">'
                        f'<div><div class="radar-axis-name">{html.escape(ax["label"])}</div>'
                        f'<div class="radar-axis-sub">{html.escape(ax["detail"])}</div></div>'
                        f'<span class="zone-pill {pill_cls}">{pill_txt}</span>'
                        f'</div>'
                    )

                rc1, rc2 = st.columns([1.0, 1.05], gap="large")
                with rc1:
                    render_html(
                        f"""
                        <div class="panel-card">
                            <div class="panel-label">Радар-профиль проекта в жанре {html.escape(genre)}</div>
                            {radar_svg}
                        </div>
                        """
                    )
                with rc2:
                    render_html(
                        f"""
                        <div class="panel-card">
                            <div class="panel-label">Сравнение 5 осей со средними показателями жанра и рынка</div>
                            {"".join(axis_rows)}
                        </div>
                        """
                    )

                market_data = load_train_market_df()
                analogs_res = get_cached_analogs(market_data, row_dict, row_key, eff_wish, eff_trailer)
                render_html(render_analogs_panel_html(analogs_res, genre))

            elif active_sec == "whatif":
                goal_res = get_cached_goal_targets(bundle, row_dict, row_key, prob, thr, eff_wish, eff_trailer)
                with st.container(border=True):
                    if goal_res["mode"] == "high_zone":
                        g_hdr_note = (
                            f'<div class="val-box val-ok" style="margin-bottom:0.75rem;">'
                            f'<b>Цель достигнута ({goal_res["cur_pct"]:.1f}% ≥ 50%):</b> '
                            f'проект уже находится в зоне высокого потенциала. Ниже показан запас прочности и ценовой резерв.'
                            f'</div>'
                        )
                    else:
                        g_hdr_note = (
                            f'<div class="val-box val-info" style="margin-bottom:0.75rem;">'
                            f'<b>Сколько не хватает до {html.escape(goal_res["target_name"])}:</b> '
                            f'нужно добрать ещё <b>+{goal_res["gap_pp"]:.1f}%</b> (сейчас {goal_res["cur_pct"]:.1f}%). '
                            f'Модель рассчитала минимальные пороги по ключевым рычагам:'
                            f'</div>'
                        )
                    render_html('<div class="panel-label">Калькулятор цели: обратная задача к «Что, если»</div>' + g_hdr_note)
                    g_cols = st.columns(len(goal_res["cards"]), gap="medium")
                    for g_col, g_card in zip(g_cols, goal_res["cards"]):
                        with g_col:
                            render_html(
                                f'<div class="goal-card">'
                                f'<div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;">'
                                f'<span class="goal-kicker">{html.escape(g_card["kicker"])}</span>'
                                f'<span class="zone-pill {g_card["badge_cls"]}">{html.escape(g_card["badge_txt"])}</span>'
                                f'</div>'
                                f'<div class="goal-main">{html.escape(g_card["main_val"])}</div>'
                                f'<div class="goal-sub">{html.escape(g_card["sub"])}</div>'
                                f'</div>'
                            )
                            if g_card["btn_lbl"] and g_card["ui_changes"]:
                                st.button(
                                    g_card["btn_lbl"],
                                    key=f"apply_{g_card['id']}",
                                    on_click=apply_ui_changes,
                                    args=(g_card["ui_changes"],),
                                )

                render_html("<div style='height: 0.75rem;'></div>")
                what_ifs = get_cached_whatif(bundle, row_dict, row_key, prob)
                with st.container(border=True):
                    render_html('<div class="panel-label">Интерактивный симулятор «Что, если»: управляемые рычаги роста (в 1 клик)</div>')
                    if what_ifs:
                        for w in what_ifs:
                            wc1, wc2 = st.columns([3.6, 1.0])
                            with wc1:
                                render_html(
                                    f'<div class="whatif-text"><b>{html.escape(w["title"])}</b><br>'
                                    f'<span class="whatif-delta">+{w["delta_pp"]:.1f}% → {w["new_prob"]:.1f}%</span></div>'
                                )
                            with wc2:
                                st.button(
                                    "Применить",
                                    key=f"wf_{w['id']}",
                                    on_click=apply_ui_changes,
                                    args=(w["ui_changes"],),
                                )
                    else:
                        render_html(
                            '<div class="val-box val-ok" style="margin-bottom:0;">'
                            'Все ключевые управляемые рычаги (мультиплеер, контроллеры, широкая локализация, сильные предзаказы) уже активированы или близки к максимуму.'
                            '</div>'
                        )

            elif active_sec == "curves":
                p_curve, w_curve = get_cached_curves(bundle, row_dict, row_key, eff_wish)

                opt_p_idx = int(np.argmax(p_curve["y"]))
                opt_p_val = float(p_curve["x"][opt_p_idx])
                opt_p_prob = float(p_curve["y"][opt_p_idx])

                w_cur_y = float(np.interp(w_curve["cur_x"], w_curve["x"], w_curve["y"]))
                hit_cross = w_curve["x"][w_curve["y"] >= thr_pct]
                high_cross = w_curve["x"][w_curve["y"] >= 50.0]
                w_thr_txt = f"от {hit_cross[0]:.1f} тыс." if len(hit_cross) > 0 else f">{w_curve['x'][-1]:.0f} тыс."
                w_high_txt = f"от {high_cross[0]:.1f} тыс." if len(high_cross) > 0 else f">{w_curve['x'][-1]:.0f} тыс."

                svg_price = render_svg_curve(
                    x_vals=p_curve["x"],
                    y_vals=p_curve["y"],
                    cur_x=p_curve["cur_x"],
                    cur_y=prob_pct,
                    thr_pct=thr_pct,
                    chart_id="price-sens",
                    x_ticks=[(0, "$0"), (15, "$15"), (30, "$30"), (50, "$50"), (70, "$70"), (100, "$100")],
                    use_log_x=False,
                    opt_point=(opt_p_val, opt_p_prob),
                    unit_fmt=lambda v: f"${v:.2f}",
                )

                w_tick_candidates = [1, 5, 15, 50, 150, 500, 1500]
                w_ticks = [(v, f"{v}k") for v in w_tick_candidates if w_curve["x"].min() <= v <= w_curve["x"].max()]
                svg_wish = render_svg_curve(
                    x_vals=w_curve["x"],
                    y_vals=w_curve["y"],
                    cur_x=w_curve["cur_x"],
                    cur_y=w_cur_y,
                    thr_pct=thr_pct,
                    chart_id="wish-sens",
                    x_ticks=w_ticks,
                    use_log_x=True,
                    opt_point=None,
                    unit_fmt=lambda v: f"{v:.1f} тыс. предзаказов",
                )

                wish_cur_label = f"Восстановлено: ~{w_curve['cur_x']:.1f} тыс." if na_wish else f"Сейчас: {w_curve['cur_x']:.1f} тыс."

                render_html(
                    f"""
                    <div class="curves-grid">
                        <div class="panel-card">
                            <div class="curve-header">
                                <div class="curve-title">Цена ($) → Вероятность хита (%)</div>
                                <div class="curve-stat">Оптимум: ${opt_p_val:.2f} → {opt_p_prob:.1f}%</div>
                            </div>
                            {svg_price}
                            <div class="curve-foot">
                                <span>Текущая цена: <b>${p_curve["cur_x"]:.2f}</b> ({prob_pct:.1f}%)</span>
                                <span>Зелёная точка — максимум кривой для жанра <b>{html.escape(genre)}</b></span>
                            </div>
                        </div>
                        <div class="panel-card">
                            <div class="curve-header">
                                <div class="curve-title">Предзаказы (тыс. шт., лог-шкала) → Вероятность (%)</div>
                                <div class="curve-stat">Порог 50%: {w_high_txt}</div>
                            </div>
                            {svg_wish}
                            <div class="curve-foot">
                                <span>{wish_cur_label} → <b>{w_cur_y:.1f}%</b></span>
                                <span>Выход в «Хит» ({thr_pct:.0f}%): <b>{w_thr_txt}</b></span>
                            </div>
                        </div>
                    </div>
                    """
                )

                if abs(opt_p_val - p_curve["cur_x"]) >= 0.5 and (opt_p_prob - prob_pct) >= 0.3:
                    oc1, _ = st.columns([1.0, 1.0], gap="large")
                    with oc1:
                        st.button(
                            f"Применить оптимальную цену (${opt_p_val:.2f} · +{opt_p_prob - prob_pct:.1f}%)",
                            key="apply_opt_price_btn",
                            on_click=apply_ui_changes,
                            args=({"currency": "USD ($)", "price_input": round(opt_p_val, 2)},),
                        )

                hm_2d = get_cached_heatmap_2d(bundle, row_dict, row_key, price_usd, eff_wish)
                hm_svg = render_svg_heatmap_2d(hm_2d, thr_pct, genre)
                render_html(
                    f"""
                    <div class="panel-card" style="margin-top:0.35rem;">
                        <div class="curve-header">
                            <div class="curve-title">2D-карта «Цена × Предзаказы» — коридор коммерческого успеха</div>
                            <div class="curve-stat">Матрица 7×7 · наведите на ячейку для деталей</div>
                        </div>
                        {hm_svg}
                    </div>
                    """
                )

            else:
                snap_a = st.session_state.get("baseline_a")
                with st_container_box(border=False, key="ab_dock"):
                    bc1, bc2, bc3, bc4 = st.columns(4, gap="small")
                    with bc1:
                        ab_pin_lbl = "Обновить Вариант А" if snap_a is not None else "Закрепить как А"
                        st.button(
                            ab_pin_lbl,
                            key="ab_pin_btn",
                            on_click=pin_variant_a,
                            args=(cur_snapshot,),
                            use_container_width=True,
                        )
                    with bc2:
                        st.button(
                            "Вернуться к Варианту А",
                            key="ab_restore_btn",
                            on_click=restore_variant_a,
                            use_container_width=True,
                        )
                    with bc3:
                        st.button(
                            "Сбросить Вариант А",
                            key="ab_clear_btn",
                            on_click=clear_variant_a,
                            use_container_width=True,
                        )
                    with bc4:
                        st.button(
                            "Сохранить в историю",
                            key="ab_save_hist_btn",
                            on_click=save_to_history,
                            args=(cur_snapshot,),
                            use_container_width=True,
                        )

                ab_notice = st.session_state.get("_ab_notice")
                if ab_notice:
                    render_html(f'<div class="val-box val-warn" style="margin-top:0.55rem; margin-bottom:0.75rem;">{html.escape(str(ab_notice))}</div>')
                else:
                    render_html('<div style="height:0.55rem;"></div>')

                if snap_a is None:
                    render_html(
                        """
                        <div class="panel-card">
                            <div class="panel-label">Сравнение сценариев: Вариант А и Вариант Б</div>
                            <div class="val-box val-info" style="margin-bottom:0;">
                                Нажмите <b>«Закрепить как А»</b>, затем измените любые параметры игры в форме выше
                                (цену, жанр, предзаказы или мультиплеер) — здесь появится наглядная карточка сравнения
                                с дельтой вероятности, разбивкой по моделям и списком изменённых параметров.
                            </div>
                        </div>
                        """
                    )
                else:
                    a_pct = snap_a["prob"] * 100.0
                    diff_ab = prob_pct - a_pct
                    ab_cls = "badge-green" if diff_ab >= 0.05 else ("badge-red" if diff_ab <= -0.05 else "badge-amber")

                    m_diff_rows = []
                    for m_key, b_mp in pred_res["models"].items():
                        a_mp = snap_a["models"].get(m_key, b_mp) * 100.0
                        b_mp_pct = b_mp * 100.0
                        dm = b_mp_pct - a_mp
                        dm_cls = "val-pos" if dm >= 0.05 else ("val-neg" if dm <= -0.05 else "val-neu")
                        m_diff_rows.append(
                            f'<tr>'
                            f'<td>{html.escape(MODEL_DISPLAY.get(m_key, m_key))}</td>'
                            f'<td class="num-col">{a_mp:.1f}%</td>'
                            f'<td class="num-col"><b>{b_mp_pct:.1f}%</b></td>'
                            f'<td class="num-col"><span class="{dm_cls}" style="font-weight:700;">{dm:+.1f}%</span></td>'
                            f'</tr>'
                        )
                    m_diff_table = (
                        '<div class="glass-table-wrap" style="margin-bottom:1rem;">'
                        '<table class="glass-table"><thead><tr>'
                        '<th>Базовая модель</th><th class="num-col">Вариант А</th>'
                        '<th class="num-col">Текущий Б</th><th class="num-col">Дельта</th>'
                        f'</tr></thead><tbody>{"".join(m_diff_rows)}</tbody></table></div>'
                    )
                    diff_params_html = render_ab_diff_table_html(snap_a, cur_snapshot)

                    render_html(
                        f"""
                        <div class="panel-card">
                            <div class="panel-label">Сравнение сценариев: Вариант А и Текущий Б</div>
                            <div class="ab-grid">
                                <div class="ab-card">
                                    <div class="kpi-title">Вариант А · {html.escape(snap_a['time'])}</div>
                                    <div class="ab-big-num">{a_pct:.1f}%</div>
                                    <div class="mini-note" style="margin:0;">{html.escape(snap_a['label'])}</div>
                                </div>
                                <div class="ab-vs-badge">
                                    <div class="kpi-title" style="margin-bottom:0.35rem;">Прирост Б − А</div>
                                    <div class="ab-delta-pill {ab_cls}">{diff_ab:+.1f}%</div>
                                </div>
                                <div class="ab-card">
                                    <div class="kpi-title">Текущий Вариант Б</div>
                                    <div class="ab-big-num">{prob_pct:.1f}%</div>
                                    <div class="mini-note" style="margin:0;">{html.escape(cur_snapshot['label'])}</div>
                                </div>
                            </div>
                            {m_diff_table}
                            {diff_params_html}
                        </div>
                        """
                    )

                hist = st.session_state.get("eval_history", [])
                if hist:
                    render_html(
                        f"""
                        <div class="panel-card">
                            <div class="panel-label">История сохранённых проверок за сессию ({len(hist)} шт.)</div>
                            {render_history_table_html(hist)}
                        </div>
                        """
                    )
                    hc1, hc2, hc3 = st.columns([2.6, 1.2, 1.0])
                    hist_labels = [
                        f"#{i + 1} · {h['time']} · {h['label']} ({h['prob'] * 100:.1f}%)"
                        for i, h in enumerate(hist)
                    ]
                    raw_hs = st.session_state.get("hist_selector", 0)
                    if not isinstance(raw_hs, int) or isinstance(raw_hs, bool) or raw_hs < 0 or raw_hs >= len(hist):
                        st.session_state["hist_selector"] = 0
                    with hc1:
                        st.selectbox(
                            "Выберите снимок из истории",
                            list(range(len(hist))),
                            format_func=lambda i: hist_labels[i] if isinstance(i, int) and 0 <= i < len(hist_labels) else str(i),
                            label_visibility="collapsed",
                            key="hist_selector",
                        )
                    with hc2:
                        st.button(
                            "Загрузить в форму",
                            key="load_hist_btn",
                            on_click=restore_selected_history,
                            use_container_width=True,
                        )
                    with hc3:
                        st.button(
                            "Очистить историю",
                            key="clear_hist_btn",
                            on_click=clear_history,
                            use_container_width=True,
                        )
                else:
                    render_html(
                        """
                        <div class="panel-card">
                            <div class="panel-label">История проверок за сессию</div>
                            <div class="mini-note" style="margin:0;">
                                Пока нет сохранённых снимков. Нажмите <b>«В историю»</b> или <b>«Закрепить как А»</b>,
                                чтобы фиксировать проверенные игры и мгновенно переключаться между ними на защите.
                            </div>
                        </div>
                        """
                    )

    # ==========================================================
    # ВКЛАДКА 2: ПАКЕТНАЯ ОЦЕНКА (CSV)
    # ==========================================================
    with tab_batch:
        render_html(
            """
            <div class="panel-card">
                <div class="panel-label">Пакетный скоринг портфеля игр (CSV)</div>
                <p style="font-size:0.90rem; color:var(--text-muted); margin-bottom:0;">
                    Загрузите CSV-файл в формате <code>test.csv</code> или запустите встроенный демо-портфель из 8 игр в 1 клик.
                    Переключайте стратегию отбора портфеля (Precision / F1 / Recall) и перебрасывайте любую игру в детальный разбор факторов и радара.
                </p>
            </div>
            """
        )

        btn_demo_col, dl_col, up_col = st.columns([1.05, 1.05, 2.0], gap="medium")
        with up_col:
            uploaded_csv = st.file_uploader("Загрузить CSV-файл с играми", type=["csv"], label_visibility="collapsed")
        with btn_demo_col:
            has_upload = uploaded_csv is not None
            if st.session_state.get("_use_demo_batch", False):
                st.button(
                    "Сбросить демо-портфель",
                    key="clear_demo_batch_btn",
                    disabled=has_upload,
                    help="Уберите загруженный CSV (×), чтобы управлять демо-портфелем" if has_upload else None,
                    on_click=lambda: st.session_state.__setitem__("_use_demo_batch", False),
                )
            else:
                st.button(
                    "Демо-портфель (8 игр)",
                    key="load_demo_batch_btn",
                    type="primary",
                    disabled=has_upload,
                    help="Уберите загруженный CSV (×), чтобы включить демо-портфель" if has_upload else None,
                    on_click=lambda: st.session_state.__setitem__("_use_demo_batch", True),
                )
        with dl_col:
            st.download_button(
                label="Скачать шаблон CSV",
                data=build_sample_csv_bytes(),
                file_name="sample_games_template.csv",
                mime="text/csv",
            )

        df_in = None
        source_tag = ""
        if uploaded_csv is not None:
            try:
                raw_csv_bytes = uploaded_csv.getvalue()
                df_in = parse_uploaded_csv_bytes(raw_csv_bytes)
                file_digest = hashlib.md5(raw_csv_bytes).hexdigest()
                source_tag = f"upload:{getattr(uploaded_csv, 'name', 'csv')}:{len(raw_csv_bytes)}:{file_digest}"
            except Exception as exc:
                st.error(f"Не удалось прочитать CSV: {exc}")
                df_in = None
        elif st.session_state.get("_use_demo_batch", False):
            df_in = build_demo_portfolio_df()
            source_tag = "demo_portfolio_v1"

        if df_in is not None:
            expected_cols = set(FACTOR_LABELS.keys()) | {"Цена в евро", "Цена в фунтах"}
            matched_cols = expected_cols.intersection(set(df_in.columns))
            if len(df_in) == 0:
                st.warning("Загруженный файл пустой.")
                res_b = None
            elif not matched_cols:
                st.error(
                    "В CSV не найдено ни одной знакомой колонки модели (например: `Жанр`, `Цена в долларах`, "
                    "`Размер команды`, `Добавления в список желаемого (тыс.)`). Скачайте шаблон CSV кнопкой выше."
                )
                res_b = None
            else:
                if st.session_state.get("_last_batch_source_tag") != source_tag:
                    st.session_state["_last_batch_source_tag"] = source_tag
                    st.session_state["batch_page_num"] = 1
                    st.session_state["batch_search_query"] = ""
                try:
                    res_b = get_cached_batch_predictions(bundle, df_in, source_tag)
                except Exception as exc:
                    st.error(f"Ошибка скоринга CSV (проверьте названия и формат колонок): {exc}")
                    res_b = None
            if res_b is not None:
                probs = res_b["prob"]
                f1_thr = float(bundle["threshold"])
                strategies = get_batch_strategies(f1_thr)
                active_strat_id = st.session_state.get("batch_strategy", "balanced")
                strat_cfg = get_batch_strategy_cfg(active_strat_id, f1_thr)
                thr = float(strat_cfg["thr"])
                thr_pct_int = int(round(thr * 100.0))
                high_cut = float(strat_cfg["high_cut"])
                low_cut = float(strat_cfg["low_cut"])

                render_html('<div class="section-caption" style="margin-top:0.55rem;">Стратегия отбора портфеля (меняет только порог отбора — прогноз по каждой игре не меняется)</div>')
                sc1, sc2, sc3 = st.columns(3, gap="small")
                for col_s, st_item in zip([sc1, sc2, sc3], strategies):
                    with col_s:
                        st.button(
                            st_item["btn_label"],
                            key=f"batch_strat_{st_item['id']}",
                            type="primary" if st_item["id"] == strat_cfg["id"] else "secondary",
                            on_click=set_batch_strategy,
                            args=(st_item["id"],),
                        )

                port_sig = (source_tag, strat_cfg["id"])
                port_cache = st.session_state.get("_batch_port_cache")
                if not port_cache or port_cache.get("sig") != port_sig:
                    n_hits = int((probs >= thr).sum())
                    n_anom_tot = int(res_b["n_anom"].sum())
                    n_na_tot = int(res_b["n_na"].sum())
                    mean_prob_pct = float(probs.mean() * 100.0)
                    med_prob_pct = float(np.median(probs) * 100.0)
                    class_col_name = f"Класс (порог {thr_pct_int}%)"
                    out_df = pd.DataFrame(index=df_in.index)
                    out_df["№"] = np.arange(1, len(df_in) + 1, dtype=int)
                    if "id" in df_in.columns:
                        out_df["id"] = df_in["id"]
                    if "Название игры" in df_in.columns:
                        out_df["Название игры"] = df_in["Название игры"]
                    if "Жанр" in df_in.columns:
                        out_df["Жанр"] = df_in["Жанр"]
                    out_df["Вероятность хита (%)"] = np.round(probs * 100.0, 2)
                    out_df["Вероятность (доля)"] = np.round(probs, 5)
                    out_df[class_col_name] = np.where(probs >= thr, "Потенциальный хит", "Вне зоны хита")
                    out_df["Зона"] = np.where(
                        probs >= high_cut, "Высокий потенциал", np.where(probs >= low_cut, "Пограничная", "Высокий риск")
                    )
                    out_df["Аномалий очищено"] = res_b["n_anom"].astype(int)
                    genre_opts = ["Все жанры"] + (
                        sorted(out_df["Жанр"].dropna().astype(str).unique().tolist())
                        if "Жанр" in out_df.columns else []
                    )
                    port_cache = {
                        "sig": port_sig,
                        "n_hits": n_hits,
                        "n_anom_tot": n_anom_tot,
                        "n_na_tot": n_na_tot,
                        "mean_prob_pct": mean_prob_pct,
                        "med_prob_pct": med_prob_pct,
                        "out_df": out_df,
                        "genre_opts": genre_opts,
                        "dist_html": render_batch_distribution_html(probs, high_cut=high_cut, low_cut=low_cut, strategy_short=strat_cfg["short"]),
                        "insights_html": render_batch_portfolio_insights_html(out_df, thr_pct=float(thr_pct_int)),
                    }
                    st.session_state["_batch_port_cache"] = port_cache

                n_hits = port_cache["n_hits"]
                n_anom_tot = port_cache["n_anom_tot"]
                out_df = port_cache["out_df"]
                genre_opts = port_cache["genre_opts"]

                render_html(
                    f'<div class="strategy-strip">'
                    f'<div class="strategy-meta"><b>{html.escape(strat_cfg["short"])}:</b> {html.escape(strat_cfg["desc"])}</div>'
                    f'<span class="zone-pill {strat_cfg["badge_cls"]}">Порог «Хит»: ≥{thr_pct_int}% · отобрано {n_hits} из {len(df_in)}</span>'
                    f'</div>'
                )

                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Всего игр (шт.)", f"{len(df_in)}")
                k2.metric(f"Прогноз «Хит» (≥{thr_pct_int}%)", f"{n_hits}", f"{n_hits / len(df_in) * 100:.1f}% портфеля")
                k3.metric("Средний / типовой прогноз (%)", f"{port_cache['mean_prob_pct']:.1f}%", f"типовой {port_cache['med_prob_pct']:.1f}%")
                k4.metric("Очищено аномалий (шт.)", f"{n_anom_tot}", f"пропусков: {port_cache['n_na_tot']}")

                render_html("<div style='height:0.65rem;'></div>")
                render_html(port_cache["dist_html"])
                render_html(port_cache["insights_html"])

                fc0, fc1, fc2, fc3 = st.columns([1.65, 1.05, 1.05, 1.15])
                with fc0:
                    search_query = st.text_input(
                        "Поиск по названию, ID или №",
                        placeholder="Например: Cyber, 102 или #3",
                        key="batch_search_query",
                    )
                with fc1:
                    zone_filter = st.selectbox(
                        "Фильтр по зоне",
                        ["Все зоны", "Высокий потенциал", "Пограничная", "Высокий риск"],
                        key="batch_zone_filter",
                    )
                with fc2:
                    if st.session_state.get("batch_genre_filter") not in genre_opts:
                        st.session_state["batch_genre_filter"] = "Все жанры"
                    genre_filter = st.selectbox("Фильтр по жанру", genre_opts, key="batch_genre_filter")
                with fc3:
                    sort_mode = st.selectbox(
                        "Сортировка",
                        ["Сначала лучшие хиты", "Сначала высокий риск", "Исходный порядок"],
                        key="batch_sort_mode",
                    )

                filter_sig = (search_query.strip().lower(), zone_filter, genre_filter, sort_mode)
                if st.session_state.get("_last_batch_filter_sig") != filter_sig:
                    st.session_state["_last_batch_filter_sig"] = filter_sig
                    st.session_state["batch_page_num"] = 1

                view_sig = (port_sig, filter_sig)
                view_cache = st.session_state.get("_batch_view_cache")
                if not view_cache or view_cache.get("sig") != view_sig:
                    view_df = out_df.copy()
                    q_clean = search_query.strip()
                    if q_clean:
                        if q_clean.startswith("#") and q_clean[1:].isdigit():
                            num_target = int(q_clean[1:])
                            mask_q = view_df["№"] == num_target
                            if "id" in view_df.columns:
                                mask_q = mask_q | (view_df["id"].astype(str).str.strip() == str(num_target))
                            view_df = view_df[mask_q]
                        else:
                            q_low = q_clean.lower()
                            mask_q = view_df["№"].astype(str) == q_clean
                            for search_col in ("Название игры", "id", "Жанр"):
                                if search_col in view_df.columns:
                                    mask_q = mask_q | view_df[search_col].fillna("").astype(str).str.lower().str.contains(q_low, regex=False)
                            view_df = view_df[mask_q]
                    if zone_filter != "Все зоны":
                        view_df = view_df[view_df["Зона"] == zone_filter]
                    if genre_filter != "Все жанры" and "Жанр" in view_df.columns:
                        view_df = view_df[view_df["Жанр"].astype(str) == genre_filter]
                    if sort_mode == "Сначала лучшие хиты":
                        view_df = view_df.sort_values("Вероятность хита (%)", ascending=False)
                    elif sort_mode == "Сначала высокий риск":
                        view_df = view_df.sort_values("Вероятность хита (%)", ascending=True)

                    pick_indices = view_df.index.tolist()[:500]
                    pick_labels = {}
                    has_name_c = "Название игры" in view_df.columns
                    has_id_c = "id" in view_df.columns
                    has_genre_c = "Жанр" in view_df.columns
                    for pos_i, orig_idx in enumerate(pick_indices, start=1):
                        r_out = view_df.loc[orig_idx]
                        g_name = (
                            str(r_out["Название игры"])
                            if has_name_c and not pd.isna(r_out["Название игры"])
                            else (f"id {r_out['id']}" if has_id_c else f"Строка #{orig_idx + 1}")
                        )
                        g_genre = f" · {r_out['Жанр']}" if has_genre_c and not pd.isna(r_out["Жанр"]) else ""
                        row_num_i = int(r_out["№"]) if "№" in view_df.columns else pos_i
                        pick_labels[orig_idx] = f"#{row_num_i} · {g_name}{g_genre} ({float(r_out['Вероятность хита (%)']):.1f}%)"

                    view_cache = {
                        "sig": view_sig,
                        "view_df": view_df,
                        "pick_indices": pick_indices,
                        "pick_labels": pick_labels,
                        "page_htmls": {},
                    }
                    st.session_state["_batch_view_cache"] = view_cache

                view_df = view_cache["view_df"]
                page_size = 25
                total_rows = len(view_df)
                if total_rows == 0:
                    render_html(
                        '<div class="val-box val-info">По выбранным фильтрам игр не найдено.</div>'
                    )
                else:
                    total_pages = max(math.ceil(total_rows / page_size), 1)
                    if total_pages > 1:
                        pc1, pc2 = st.columns([3.0, 1.0])
                        with pc1:
                            render_html(
                                f'<div class="mini-note" style="padding-top:0.55rem;">Показано игр: <b>{total_rows}</b> из {len(out_df)} (по {page_size} на странице)</div>'
                            )
                        cur_bp = safe_int(st.session_state.get("batch_page_num", 1), 1)
                        if cur_bp > total_pages:
                            st.session_state["batch_page_num"] = total_pages
                        elif cur_bp < 1:
                            st.session_state["batch_page_num"] = 1
                        else:
                            st.session_state["batch_page_num"] = cur_bp
                        with pc2:
                            page_num = st.number_input(
                                f"Страница (1–{total_pages})",
                                min_value=1,
                                max_value=total_pages,
                                step=1,
                                key="batch_page_num",
                            )
                    else:
                        page_num = 1
                        render_html(
                            f'<div class="mini-note">Показано игр: <b>{total_rows}</b> из {len(out_df)}</div>'
                        )

                    page_key = int(page_num)
                    page_html = view_cache["page_htmls"].get(page_key)
                    if page_html is None:
                        start_idx = (page_key - 1) * page_size
                        page_df = view_df.iloc[start_idx : start_idx + page_size]
                        page_html = render_batch_table_html(page_df)
                        view_cache["page_htmls"][page_key] = page_html
                    render_html(page_html)

                    # Переброс выбранной игры из CSV во вкладку «Оценка одного проекта»
                    with st.container(border=True):
                        render_html(
                            '<div class="panel-label" style="margin-bottom:0.45rem;">Переброс игры из CSV в детальный разбор</div>'
                            '<div class="mini-note" style="margin-top:0; margin-bottom:0.55rem;">'
                            'Выберите любую строку из отфильтрованной таблицы — её параметры загрузятся в форму вкладки «Оценка одного проекта» в 1 клик.'
                            '</div>'
                        )
                        pick_indices = view_cache["pick_indices"]
                        pick_labels = view_cache["pick_labels"]

                        if st.session_state.get("batch_inspect_idx") not in pick_labels:
                            st.session_state["batch_inspect_idx"] = pick_indices[0]

                        tr1, tr2 = st.columns([2.8, 1.2], gap="medium")
                        with tr1:
                            sel_orig_idx = st.selectbox(
                                "Выберите игру для детального разбора",
                                pick_indices,
                                format_func=lambda idx: pick_labels[idx],
                                label_visibility="collapsed",
                                key="batch_inspect_idx",
                            )
                        sel_raw_row = df_in.loc[sel_orig_idx].to_dict()
                        sel_prob_pct = float(view_df.loc[sel_orig_idx, "Вероятность хита (%)"])
                        sel_disp_name = (
                            str(view_df.loc[sel_orig_idx, "Название игры"])
                            if "Название игры" in view_df.columns and not pd.isna(view_df.loc[sel_orig_idx, "Название игры"])
                            else (f"id {view_df.loc[sel_orig_idx, 'id']}" if "id" in view_df.columns else f"Игра #{sel_orig_idx + 1}")
                        )
                        with tr2:
                            st.button(
                                "Открыть в разборе →",
                                key="transfer_csv_row_btn",
                                type="primary",
                                on_click=load_batch_row_into_editor,
                                args=(sel_raw_row, bundle, sel_disp_name, sel_prob_pct),
                            )

                    render_html("<div style='height:0.45rem;'></div>")

                def _build_port_report_bytes() -> bytes:
                    return build_portfolio_report_html(
                        out_df, strat_cfg, n_anom_tot, int(res_b["n_na"].sum()),
                        ens_auc=ens_auc_hdr, pub_lb=pub_lb_hdr,
                    ).encode("utf-8")

                dl_b1, dl_b2 = st.columns(2, gap="medium")
                def _build_batch_csv_bytes() -> bytes:
                    return view_df.to_csv(index=False).encode("utf-8-sig")

                with dl_b1:
                    try:
                        st.download_button(
                            label=f"Скачать таблицу (predictions.csv · {len(view_df)} игр)",
                            data=_build_batch_csv_bytes,
                            file_name="predictions.csv",
                            mime="text/csv",
                            key="dl_batch_csv_btn",
                            use_container_width=True,
                        )
                    except Exception:
                        st.download_button(
                            label=f"Скачать таблицу (predictions.csv · {len(view_df)} игр)",
                            data=_build_batch_csv_bytes(),
                            file_name="predictions.csv",
                            mime="text/csv",
                            key="dl_batch_csv_btn_fb",
                            use_container_width=True,
                        )
                with dl_b2:
                    try:
                        st.download_button(
                            label="Скачать сводный отчёт портфеля (HTML / PDF)",
                            data=_build_port_report_bytes,
                            file_name="steam_portfolio_report.html",
                            mime="text/html",
                            key="dl_batch_report_btn",
                            use_container_width=True,
                        )
                    except Exception:
                        st.download_button(
                            label="Скачать сводный отчёт портфеля (HTML / PDF)",
                            data=_build_port_report_bytes(),
                            file_name="steam_portfolio_report.html",
                            mime="text/html",
                            key="dl_batch_report_btn_fb",
                            use_container_width=True,
                        )

    # ==========================================================
    # ВКЛАДКА 3: МОДЕЛЬ И МЕТРИКИ
    # ==========================================================
    with tab_info:
        ens_auc = bundle["metrics"].get("Stacked Ensemble", 0.89394)
        oof_std = bundle.get("oof_std", 0.0111)
        pub_lb = bundle.get("public_lb", 0.87370)
        adv_auc = bundle.get("adv_auc", 0.48564)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("3×10-Fold OOF ROC-AUC", f"{ens_auc:.5f}", f"±{oof_std:.4f}")
        m2.metric("Public Leaderboard", f"{pub_lb:.5f}", "+0.00027")
        m3.metric("Adversarial Validation", f"{adv_auc:.5f}", "сдвига нет")
        m4.metric("Оптимальный порог F1", f"{bundle['threshold'] * 100:.0f}%", f"F1 = {bundle['best_f1']:.4f}")

        render_html("<div style='height: 0.75rem;'></div>")

        metrics_key = tuple((str(k), float(v)) for k, v in bundle["metrics"].items())
        render_html(build_tab3_models_card_html(metrics_key))

        na_slices = bundle.get("na_slices", [])
        if na_slices:
            slices_key = tuple(
                (str(it["slice"]), int(it["n"]), float(it["hit_rate"]), float(it["auc"]))
                for it in na_slices
            )
            render_html(build_tab3_slices_card_html(slices_key))

        render_html(
            """
            <div class="panel-card">
                <div class="panel-label">Бизнес-рекомендации игровому издателю</div>
                <div class="rec-grid">
                    <div class="rec-card">
                        <div class="rec-title">1. Светофорный отбор портфеля</div>
                        <p class="rec-text">
                            Разделите проекты на три зоны: ниже 25% — высокий риск, 25–50% — выдача
                            ограниченного гранта на демо и трейлер с повторным скорингом, выше 50% — полное финансирование.
                        </p>
                    </div>
                    <div class="rec-card">
                        <div class="rec-title">2. Двухэтапный скоринг</div>
                        <p class="rec-text">
                            На стадии питча модель работает без предзаказов (ROC-AUC ≈ 0.80 за счёт оценки базового уровня и флагов пропуска).
                            После публикации страницы в Steam точность возрастает до 0.897+ ROC-AUC.
                        </p>
                    </div>
                    <div class="rec-card">
                        <div class="rec-title">3. Управляемые рычаги</div>
                        <p class="rec-text">
                            Ключевые точки роста помимо маркетинга — позиционирование цены в оптимальном сегменте
                            относительно жанра, расширение локализации и добавление мультиплеера.
                        </p>
                    </div>
                </div>
            </div>
            """
        )

    thr_pct_ftr = float(bundle.get("threshold", bundle.get("best_threshold", 0.36))) * 100.0
    render_html(
        f"""
        <div class="footer-telemetry-divider" aria-hidden="true">
            <span class="std-div-line std-div-left"></span>
            <span class="ft-div-node"></span>
            <span class="std-div-line std-div-right"></span>
        </div>
        <div class="tech-footer">
            <div class="tech-footer-left">
                <span class="tech-footer-dot"></span>
                <span class="tech-footer-brand">Steam Hit Prediction</span>
                <span class="tech-footer-sep">·</span>
                <span>Стекинг 4 моделей (LogReg + SplineLogReg + CatBoost d4/d1)</span>
            </div>
            <div class="tech-footer-right">
                <span class="tech-footer-chip">3×10-Fold OOF AUC: <b>{ens_auc_hdr:.5f}</b></span>
                <span class="tech-footer-chip">Public LB: <b>{pub_lb_hdr:.5f}</b></span>
                <span class="tech-footer-chip">Порог хита: <b>{thr_pct_ftr:.0f}%</b></span>
                <span class="tech-footer-chip">CPU · {EXPECTED_BUNDLE_VERSION}</span>
            </div>
        </div>
        """
    )


if __name__ == "__main__":
    main()
