import os
import html
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from train import preprocess_features

st.set_page_config(
    page_title="Оценка потенциала релиза",
    layout="wide",
    initial_sidebar_state="collapsed",
)

MODEL_PATH = "model_bundle.joblib"

BASELINE_GAME = {
    "Жанр": "Action",
    "Год выпуска": 2020,
    "Инди-игра": 1,
    "Размер команды": 12.0,
    "Цена в долларах": 14.5,
    "Многопользовательский режим": 0,
    "Ранний доступ": 0,
    "Поддержка контроллеров": 1.0,
    "Количество поддерживаемых языков": 7.0,
    "Размер игры (ГБ)": 2.8,
    "Добавления в список желаемого (тыс.)": 12.25,
    "Просмотры трейлера (тыс.)": 38.2,
    "Игровой движок": "Unity",
    "Возрастное ограничение": 12,
}

FACTOR_LABELS = {
    "Добавления в список желаемого (тыс.)": "Вишлисты",
    "Просмотры трейлера (тыс.)": "Просмотры трейлера",
    "Цена в долларах": "Цена",
    "Инди-игра": "Формат студии",
    "Размер команды": "Размер команды",
    "Жанр": "Жанр",
    "Игровой движок": "Игровой движок",
    "Количество поддерживаемых языков": "Локализация (языки)",
    "Многопользовательский режим": "Мультиплеер",
    "Размер игры (ГБ)": "Объем игры",
    "Ранний доступ": "Ранний доступ",
    "Поддержка контроллеров": "Поддержка контроллеров",
    "Возрастное ограничение": "Возрастной рейтинг",
    "Год выпуска": "Год релиза",
}

def inject_styles(dark_mode: bool):
    if dark_mode:
        t = {
            "bg": "#0e1117",
            "surface": "#161b22",
            "surface_soft": "#1c222b",
            "border": "#2d3543",
            "border_hover": "#4b5563",
            "text": "#f1f5f9",
            "text_muted": "#94a3b8",
            "tab_bg": "#161b22",
            "tab_active": "#262d39",
            "track": "#262d39",
            "zero": "#475569",
            "thr": "#e2e8f0",
            "green_bg": "rgba(22, 163, 74, 0.14)",
            "green_bd": "rgba(34, 197, 94, 0.35)",
            "green_tx": "#86efac",
            "amber_bg": "rgba(217, 119, 6, 0.14)",
            "amber_bd": "rgba(245, 158, 11, 0.35)",
            "amber_tx": "#fcd34d",
            "red_bg": "rgba(220, 38, 38, 0.14)",
            "red_bd": "rgba(239, 68, 68, 0.35)",
            "red_tx": "#fca5a5",
            "best_bar": "#60a5fa",
            "scheme": "dark",
        }
    else:
        t = {
            "bg": "#f8fafc",
            "surface": "#ffffff",
            "surface_soft": "#f1f5f9",
            "border": "#e2e8f0",
            "border_hover": "#94a3b8",
            "text": "#0f172a",
            "text_muted": "#475569",
            "tab_bg": "#eef2f6",
            "tab_active": "#ffffff",
            "track": "#e2e8f0",
            "zero": "#94a3b8",
            "thr": "#334155",
            "green_bg": "#f0fdf4",
            "green_bd": "#a7f3d0",
            "green_tx": "#14532d",
            "amber_bg": "#fffbeb",
            "amber_bd": "#fde68a",
            "amber_tx": "#78350f",
            "red_bg": "#fef2f2",
            "red_bd": "#fecaca",
            "red_tx": "#7f1d1d",
            "best_bar": "#0f172a",
            "scheme": "light",
        }

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        :root {{
            color-scheme: {t["scheme"]};
            --bg: {t["bg"]};
            --surface: {t["surface"]};
            --surface-soft: {t["surface_soft"]};
            --border: {t["border"]};
            --border-hover: {t["border_hover"]};
            --text: {t["text"]};
            --text-muted: {t["text_muted"]};
            --best-bar: {t["best_bar"]};
        }}

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }}

        .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
            background-color: var(--bg) !important;
            color: var(--text) !important;
        }}

        .block-container {{
            max-width: 1100px !important;
            padding-top: 2rem !important;
            padding-bottom: 3rem !important;
            margin: 0 auto !important;
        }}

        #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stAppDeployButton"] {{
            visibility: hidden;
        }}
        header[data-testid="stHeader"] {{
            background: transparent !important;
        }}

        /* Виджеты Streamlit под выбранную тему */
        label, .stMarkdown p, [data-testid="stWidgetLabel"] p,
        [data-testid="stCheckbox"] span, [data-testid="stToggle"] span {{
            color: var(--text) !important;
        }}
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: var(--surface) !important;
            border-color: var(--border) !important;
            border-radius: 12px !important;
        }}
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"] {{
            background-color: var(--surface-soft) !important;
            border-color: var(--border) !important;
            color: var(--text) !important;
        }}
        div[data-baseweb="select"] span,
        div[data-baseweb="input"] input {{
            color: var(--text) !important;
            -webkit-text-fill-color: var(--text) !important;
        }}
        div[data-baseweb="input"] input:disabled {{
            opacity: 0.45 !important;
        }}
        div[data-baseweb="popover"] ul,
        div[data-baseweb="menu"] {{
            background-color: var(--surface) !important;
            color: var(--text) !important;
            border: 1px solid var(--border) !important;
        }}
        div[data-baseweb="menu"] li:hover {{
            background-color: var(--surface-soft) !important;
        }}
        [data-testid="stNumberInput"] button {{
            background-color: var(--surface-soft) !important;
            color: var(--text) !important;
            border-color: var(--border) !important;
        }}
        hr {{
            border-color: var(--border) !important;
        }}

        /* Шапка */
        .app-header {{
            margin-bottom: 1.25rem;
            animation: fadeSlide 0.35s ease-out;
        }}
        .app-eyebrow {{
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: var(--text-muted);
            margin-bottom: 0.35rem;
        }}
        .app-title {{
            font-size: 1.85rem;
            font-weight: 700;
            color: var(--text);
            letter-spacing: -0.02em;
            line-height: 1.2;
            margin: 0 0 0.4rem 0;
        }}
        .app-subtitle {{
            font-size: 0.95rem;
            color: var(--text-muted);
            margin: 0;
        }}

        /* Вкладки */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 0.25rem;
            background: {t["tab_bg"]};
            padding: 0.28rem;
            border-radius: 10px;
            border: 1px solid var(--border);
            width: fit-content;
            margin-bottom: 1.25rem;
        }}
        .stTabs [data-baseweb="tab"] {{
            height: 2.25rem;
            padding: 0 1.05rem;
            border-radius: 7px;
            font-size: 0.88rem;
            font-weight: 500;
            color: var(--text-muted) !important;
            border: none !important;
            background: transparent;
            transition: all 0.2s ease;
        }}
        .stTabs [data-baseweb="tab"]:hover {{
            color: var(--text) !important;
        }}
        .stTabs [aria-selected="true"] {{
            background: {t["tab_active"]} !important;
            color: var(--text) !important;
            font-weight: 600;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.14);
        }}
        .stTabs [data-baseweb="tab-highlight"],
        .stTabs [data-baseweb="tab-border"] {{
            display: none !important;
        }}

        /* Кнопки-пресеты */
        div.stButton > button {{
            width: 100%;
            border-radius: 8px;
            border: 1px solid var(--border) !important;
            background: var(--surface) !important;
            color: var(--text) !important;
            font-size: 0.85rem;
            font-weight: 500;
            padding: 0.45rem 0.85rem;
            transition: all 0.18s ease;
        }}
        div.stButton > button:hover {{
            border-color: var(--border-hover) !important;
            background: var(--surface-soft) !important;
            transform: translateY(-1px);
        }}

        /* Карточки */
        .panel-card {{
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 1.35rem 1.4rem;
            animation: fadeSlide 0.3s ease-out;
        }}
        .panel-label {{
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--text-muted);
            margin-bottom: 0.6rem;
        }}
        .prob-row {{
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            gap: 1rem;
            margin-bottom: 0.65rem;
        }}
        .prob-value {{
            font-size: 2.55rem;
            font-weight: 700;
            color: var(--text);
            letter-spacing: -0.03em;
            line-height: 1;
        }}
        .prob-badge {{
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.28rem 0.7rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }}
        .badge-dot {{ width: 7px; height: 7px; border-radius: 50%; display: inline-block; }}
        .badge-green {{ background: {t["green_bg"]}; color: {t["green_tx"]}; border: 1px solid {t["green_bd"]}; }}
        .badge-green .badge-dot {{ background: #22c55e; }}
        .badge-amber {{ background: {t["amber_bg"]}; color: {t["amber_tx"]}; border: 1px solid {t["amber_bd"]}; }}
        .badge-amber .badge-dot {{ background: #f59e0b; }}
        .badge-red {{ background: {t["red_bg"]}; color: {t["red_tx"]}; border: 1px solid {t["red_bd"]}; }}
        .badge-red .badge-dot {{ background: #ef4444; }}

        /* Шкала вероятности */
        .meter-wrap {{
            position: relative;
            height: 10px;
            background: {t["track"]};
            border-radius: 999px;
            overflow: visible;
            margin: 0.9rem 0 0.45rem 0;
        }}
        .meter-fill {{
            height: 100%;
            border-radius: 999px;
            transition: width 0.45s cubic-bezier(0.22, 1, 0.36, 1), background-color 0.3s ease;
        }}
        .meter-threshold {{
            position: absolute;
            top: -4px;
            bottom: -4px;
            width: 2px;
            background: {t["thr"]};
            border-radius: 2px;
        }}
        .meter-caption {{
            display: flex;
            justify-content: space-between;
            font-size: 0.75rem;
            color: var(--text-muted);
            margin-bottom: 1rem;
        }}

        /* Вердикт */
        .verdict-box {{
            border-radius: 9px;
            padding: 0.85rem 1rem;
            font-size: 0.88rem;
            line-height: 1.48;
            border-left: 3px solid;
            margin-bottom: 1.25rem;
        }}
        .verdict-green {{ background: {t["green_bg"]}; border-color: #22c55e; color: {t["green_tx"]}; }}
        .verdict-amber {{ background: {t["amber_bg"]}; border-color: #f59e0b; color: {t["amber_tx"]}; }}
        .verdict-red {{ background: {t["red_bg"]}; border-color: #ef4444; color: {t["red_tx"]}; }}

        /* Вклад факторов */
        .factors-box {{ margin-top: 0.2rem; }}
        .factor-row {{
            display: grid;
            grid-template-columns: 138px 1fr 56px;
            align-items: center;
            gap: 0.65rem;
            padding: 0.32rem 0;
            font-size: 0.82rem;
        }}
        .factor-name {{
            color: var(--text);
            font-weight: 500;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        .factor-track {{
            position: relative;
            height: 8px;
            background: {t["track"]};
            border-radius: 4px;
        }}
        .factor-zero {{
            position: absolute;
            left: 50%;
            top: -2px;
            bottom: -2px;
            width: 1px;
            background: {t["zero"]};
        }}
        .factor-bar {{
            position: absolute;
            top: 0;
            height: 100%;
            border-radius: 3px;
            transition: width 0.4s cubic-bezier(0.22, 1, 0.36, 1), left 0.4s cubic-bezier(0.22, 1, 0.36, 1);
        }}
        .factor-val {{
            text-align: right;
            font-variant-numeric: tabular-nums;
            font-weight: 600;
            font-size: 0.79rem;
        }}
        .val-pos {{ color: #22c55e; }}
        .val-neg {{ color: #ef4444; }}
        .val-neu {{ color: var(--text-muted); }}

        /* Вторая вкладка */
        .model-row {{
            display: grid;
            grid-template-columns: 150px 1fr 72px;
            align-items: center;
            gap: 0.9rem;
            padding: 0.55rem 0;
            border-bottom: 1px solid var(--border);
            font-size: 0.88rem;
        }}
        .model-row:last-child {{ border-bottom: none; }}
        .model-bar-bg {{
            height: 8px;
            background: {t["track"]};
            border-radius: 999px;
            overflow: hidden;
        }}
        .model-bar-fill {{
            height: 100%;
            border-radius: 999px;
            background: #3b82f6;
        }}
        .rec-grid {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 1rem;
            margin-top: 0.75rem;
        }}
        @media (max-width: 820px) {{
            .rec-grid {{ grid-template-columns: 1fr; }}
        }}
        .rec-card {{
            background: var(--surface-soft);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 1rem 1.1rem;
        }}
        .rec-title {{
            font-size: 0.9rem;
            font-weight: 600;
            color: var(--text);
            margin-bottom: 0.4rem;
        }}
        .rec-text {{
            font-size: 0.84rem;
            color: var(--text-muted);
            line-height: 1.5;
            margin: 0;
        }}
        .section-caption {{
            font-size: 0.82rem;
            font-weight: 600;
            color: var(--text-muted);
            margin: 0.2rem 0 0.5rem 0;
        }}

        @keyframes fadeSlide {{
            from {{ opacity: 0; transform: translateY(5px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

@st.cache_resource
def load_bundle():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


def predict_proba_row(bundle: dict, row_dict: dict) -> float:
    safe_row = row_dict.copy()
    if safe_row.get("Год выпуска") is not None and not np.isnan(safe_row["Год выпуска"]):
        safe_row["Год выпуска"] = min(float(safe_row["Год выпуска"]), 2025.0)

    df = pd.DataFrame([safe_row])
    X = preprocess_features(df)
    X_e = bundle["enc"].transform(X)
    X_i = bundle["imp"].transform(X_e)
    X_s = bundle["sc"].transform(X_i)
    X_sp = bundle["sc_sp"].transform(bundle["sp"].transform(X_i))

    w = bundle["weights"]
    prob = (
        w["SplineLogReg"] * bundle["m_sp"].predict_proba(X_sp)[0, 1]
        + w["LogReg"] * bundle["m_lr"].predict_proba(X_s)[0, 1]
        + w["GBDT"] * bundle["m_gb"].predict_proba(X_i)[0, 1]
        + w["HGB"] * bundle["m_hgb"].predict_proba(X_i)[0, 1]
    )
    return float(np.clip(prob, 0.0, 1.0))


def explain_factors(bundle: dict, row_dict: dict) -> pd.DataFrame:
    current_prob = predict_proba_row(bundle, row_dict)
    rows = []
    for col, label in FACTOR_LABELS.items():
        alt = row_dict.copy()
        alt[col] = BASELINE_GAME[col]
        alt_prob = predict_proba_row(bundle, alt)
        delta_pp = (current_prob - alt_prob) * 100.0
        rows.append({"Фактор": label, "Влияние": delta_pp})
    df_imp = pd.DataFrame(rows)
    df_imp["abs"] = df_imp["Влияние"].abs()
    df_imp = df_imp.sort_values("abs", ascending=False).head(7).drop(columns=["abs"])
    return df_imp


def render_factors_html(df_exp: pd.DataFrame) -> str:
    max_abs = max(float(df_exp["Влияние"].abs().max()), 5.0)
    rows_html = []
    for _, row in df_exp.iterrows():
        name = html.escape(str(row["Фактор"]))
        val = float(row["Влияние"])
        width_pct = min((abs(val) / max_abs) * 48.0, 48.0)

        if val >= 0.05:
            left_pct = 50.0
            bar_color = "#16a34a"
            val_cls = "val-pos"
            val_txt = f"+{val:.1f} п.п."
        elif val <= -0.05:
            left_pct = 50.0 - width_pct
            bar_color = "#dc2626"
            val_cls = "val-neg"
            val_txt = f"{val:.1f} п.п."
        else:
            left_pct = 50.0
            width_pct = 0.0
            bar_color = "#94a3b8"
            val_cls = "val-neu"
            val_txt = "0.0 п.п."

        rows_html.append(
            f"""
            <div class="factor-row">
                <div class="factor-name" title="{name}">{name}</div>
                <div class="factor-track">
                    <div class="factor-zero"></div>
                    <div class="factor-bar" style="left:{left_pct:.2f}%; width:{width_pct:.2f}%; background:{bar_color};"></div>
                </div>
                <div class="factor-val {val_cls}">{val_txt}</div>
            </div>
            """
        )
    return '<div class="factors-box">' + "".join(rows_html) + "</div>"


def init_state():
    defaults = {
        "genre": "RPG",
        "engine": "Unreal Engine",
        "year": 2026,
        "age": 16,
        "indie": True,
        "team": 15,
        "price": 19.99,
        "multiplayer": True,
        "early_access": False,
        "controller": True,
        "langs": 10,
        "size_gb": 12.0,
        "no_marketing": False,
        "wishlists": 55.0,
        "trailer_views": 180.0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def apply_preset(preset: str):
    if preset == "indie_hit":
        vals = dict(
            genre="RPG", engine="Unity", year=2026, age=12, indie=True,
            team=15, price=19.99, multiplayer=True, early_access=False,
            controller=True, langs=12, size_gb=8.0, no_marketing=False,
            wishlists=95.0, trailer_views=320.0,
        )
    elif preset == "aaa_hit":
        vals = dict(
            genre="Shooter", engine="Unreal Engine", year=2026, age=18, indie=False,
            team=220, price=49.99, multiplayer=True, early_access=False,
            controller=True, langs=16, size_gb=65.0, no_marketing=False,
            wishlists=180.0, trailer_views=750.0,
        )
    else:
        vals = dict(
            genre="Puzzle", engine="Godot", year=2026, age=3, indie=True,
            team=3, price=0.0, multiplayer=False, early_access=True,
            controller=False, langs=2, size_gb=0.8, no_marketing=False,
            wishlists=2.5, trailer_views=8.0,
        )
    for k, v in vals.items():
        st.session_state[k] = v


def main():
    bundle = load_bundle()
    init_state()

    h_col, t_col = st.columns([5.2, 1.0])
    with t_col:
        dark_mode = st.toggle("Темная тема", value=True, key="dark_mode")
    inject_styles(dark_mode)

    with h_col:
        st.markdown(
            """
            <div class="app-header">
                <div class="app-eyebrow">Кейс 2 / Скоринг игрового портфеля</div>
                <h1 class="app-title">Прогноз коммерческого успеха компьютерной игры</h1>
                <p class="app-subtitle">
                    Оценка вероятности попадания проекта в хиты по дорелизным параметрам и анализ ключевых факторов
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if bundle is None:
        st.error(
            "Файл модели model_bundle.joblib не найден. "
            "Сначала выполните в командной строке: py train.py"
        )
        st.stop()

    tab_pred, tab_info = st.tabs(["Оценка проекта", "Модели и рекомендации"])

    with tab_pred:
        st.markdown('<div class="section-caption">Быстрые сценарии</div>', unsafe_allow_html=True)
        p1, p2, p3 = st.columns(3)
        with p1:
            if st.button("Перспективный инди-проект"):
                apply_preset("indie_hit")
                st.rerun()
        with p2:
            if st.button("Крупный AAA-шутер"):
                apply_preset("aaa_hit")
                st.rerun()
        with p3:
            if st.button("Рискованный проект"):
                apply_preset("risky")
                st.rerun()

        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

        col_form, col_res = st.columns([1.08, 1.0], gap="large")

        with col_form:
            with st.container(border=True):
                st.markdown('<div class="panel-label">Параметры игры</div>', unsafe_allow_html=True)
                c1, c2 = st.columns(2)
                with c1:
                    genre = st.selectbox("Жанр", bundle["genres"], key="genre")
                    engine = st.selectbox("Игровой движок", bundle["engines"], key="engine")
                    year = st.slider("Планируемый год релиза", 2012, 2028, key="year")
                    age = st.selectbox("Возрастное ограничение", bundle["age_ratings"], key="age")
                    team = st.number_input("Размер команды (чел.)", min_value=1, max_value=500, step=1, key="team")
                    price = st.number_input("Цена ($)", min_value=0.0, max_value=80.0, step=0.5, key="price")

                with c2:
                    langs = st.number_input("Поддерживаемые языки", min_value=1, max_value=30, step=1, key="langs")
                    size_gb = st.number_input("Размер игры (ГБ)", min_value=0.1, max_value=250.0, step=0.5, key="size_gb")
                    st.markdown("<div style='height: 0.35rem;'></div>", unsafe_allow_html=True)
                    indie = st.checkbox("Инди-проект", key="indie")
                    multiplayer = st.checkbox("Мультиплеер", key="multiplayer")
                    early_access = st.checkbox("Ранний доступ (Early Access)", key="early_access")
                    controller = st.checkbox("Поддержка контроллеров", key="controller")

                st.divider()
                st.markdown('<div class="panel-label">Дорелизный интерес аудитории</div>', unsafe_allow_html=True)
                no_marketing = st.checkbox(
                    "Маркетинговые данные еще не собраны",
                    key="no_marketing",
                )
                m1, m2 = st.columns(2)
                with m1:
                    wishlists = st.number_input(
                        "Вишлисты (тыс.)",
                        min_value=0.0,
                        max_value=2000.0,
                        step=1.0,
                        disabled=no_marketing,
                        key="wishlists",
                    )
                with m2:
                    trailer_views = st.number_input(
                        "Просмотры трейлера (тыс.)",
                        min_value=0.0,
                        max_value=20000.0,
                        step=5.0,
                        disabled=no_marketing,
                        key="trailer_views",
                    )

        row_dict = {
            "Жанр": genre,
            "Год выпуска": float(year),
            "Инди-игра": float(int(indie)),
            "Размер команды": float(team),
            "Цена в долларах": float(price),
            "Многопользовательский режим": float(int(multiplayer)),
            "Ранний доступ": float(int(early_access)),
            "Поддержка контроллеров": float(int(controller)),
            "Количество поддерживаемых языков": float(langs),
            "Размер игры (ГБ)": float(size_gb),
            "Добавления в список желаемого (тыс.)": np.nan if no_marketing else float(wishlists),
            "Просмотры трейлера (тыс.)": np.nan if no_marketing else float(trailer_views),
            "Игровой движок": engine,
            "Возрастное ограничение": float(age),
        }

        prob = predict_proba_row(bundle, row_dict)
        prob_pct = prob * 100.0
        thr_pct = bundle["threshold"] * 100.0

        if prob >= 0.50:
            badge_cls = "badge-green"
            badge_txt = "Высокий потенциал"
            bar_color = "#16a34a"
            verdict_cls = "verdict-green"
            verdict_txt = (
                "Рекомендуется к изданию. Профиль проекта соответствует успешным релизам — "
                "целесообразно выделять полный производственный и маркетинговый бюджет."
            )
        elif prob >= 0.25:
            badge_cls = "badge-amber"
            badge_txt = "Пограничная зона"
            bar_color = "#d97706"
            verdict_cls = "verdict-amber"
            verdict_txt = (
                "Требуется дополнительная проверка. Вместо крупного контракта лучше выдать "
                "ограниченный грант на демо-версию и трейлер, после чего повторить оценку по вишлистам."
            )
        else:
            badge_cls = "badge-red"
            badge_txt = "Высокий риск"
            bar_color = "#dc2626"
            verdict_cls = "verdict-red"
            verdict_txt = (
                "Высокий риск невостребованности. При текущих параметрах проект вряд ли окупит "
                "масштабное продвижение — стоит пересмотреть маркетинг, монетизацию или локализацию."
            )

        df_exp = explain_factors(bundle, row_dict)
        factors_html = render_factors_html(df_exp)

        with col_res:
            result_html = f"""
            <div class="panel-card">
                <div class="panel-label">Результат оценки</div>
                <div class="prob-row">
                    <div class="prob-value">{prob_pct:.1f}%</div>
                    <div class="prob-badge {badge_cls}">
                        <span class="badge-dot"></span>{badge_txt}
                    </div>
                </div>
                <div class="meter-wrap">
                    <div class="meter-fill" style="width:{prob_pct:.1f}%; background:{bar_color};"></div>
                    <div class="meter-threshold" style="left:{thr_pct:.1f}%;" title="Порог классификации"></div>
                </div>
                <div class="meter-caption">
                    <span>0%</span>
                    <span>Порог F1: {thr_pct:.0f}%</span>
                    <span>100%</span>
                </div>
                <div class="verdict-box {verdict_cls}">{verdict_txt}</div>
                <div class="panel-label">Влияние факторов относительно средней игры</div>
                {factors_html}
            </div>
            """
            st.markdown(result_html, unsafe_allow_html=True)

    with tab_info:
        sorted_metrics = sorted(bundle["metrics"].items(), key=lambda x: x[1], reverse=True)
        model_rows = []
        for name, score in sorted_metrics:
            width = max(min((score - 0.80) / 0.12 * 100.0, 100.0), 8.0)
            is_best = name == "Ensemble"
            weight_style = "font-weight:700; color:var(--text);" if is_best else "color:var(--text-muted);"
            fill_color = "var(--best-bar)" if is_best else "#3b82f6"
            model_rows.append(
                f"""
                <div class="model-row">
                    <div style="{weight_style}">{html.escape(name)}</div>
                    <div class="model-bar-bg">
                        <div class="model-bar-fill" style="width:{width:.1f}%; background:{fill_color};"></div>
                    </div>
                    <div style="text-align:right; font-variant-numeric:tabular-nums; {weight_style}">{score:.5f}</div>
                </div>
                """
            )

        st.markdown(
            f"""
            <div class="panel-card" style="margin-bottom: 1.25rem;">
                <div class="panel-label">Сравнение моделей (10-Fold Stratified CV, метрика ROC-AUC)</div>
                {"".join(model_rows)}
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="panel-card">
                <div class="panel-label">Рекомендации игровому издателю</div>
                <div class="rec-grid">
                    <div class="rec-card">
                        <div class="rec-title">1. Светофорный отбор портфеля</div>
                        <p class="rec-text">
                            Вместо бинарного решения «брать / не брать» разделите проекты на три зоны:
                            до 25% — отказ, 25–50% — тест трейлера и демо с повторным скорингом,
                            выше 50% — полное финансирование и промо.
                        </p>
                    </div>
                    <div class="rec-card">
                        <div class="rec-title">2. Двухэтапная оценка</div>
                        <p class="rec-text">
                            На стадии питча модель оценивает проект без маркетинга. После публикации
                            страницы и трейлера добавляются вишлисты и просмотры — именно они дают
                            максимальный прирост точности прогноза.
                        </p>
                    </div>
                    <div class="rec-card">
                        <div class="rec-title">3. Управляемые рычаги</div>
                        <p class="rec-text">
                            Расширение локализации, добавление мультиплеера и взвешенная ценовая политика
                            (сегмент $20–$50 против бесплатного распространения) статистически сильнее
                            всего повышают вероятность выхода игры в хиты.
                        </p>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()