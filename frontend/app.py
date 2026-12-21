import html
import io
import os
import sys
import textwrap
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import altair as alt
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd
import requests
import streamlit as st

from src.cloud_assistant import LightweightMedicalAssistant
from src.risk_service import load_risk_model, predict_risk_from_dict


def _get_config(key: str, default: str = "") -> str:
    val = os.getenv(key)
    if val:
        return val.strip()
    try:
        secret_val = st.secrets.get(key)
        if secret_val is not None:
            return str(secret_val).strip()
    except Exception:
        pass
    return default


APP_MODE = _get_config("APP_MODE", "auto").lower()  # "auto" | "api" | "standalone"
API_BASE = _get_config("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
HEALTH_URL = f"{API_BASE}/health"
PREDICT_URL = f"{API_BASE}/predict"
ASSISTANT_URL = f"{API_BASE}/ask-assistant"

FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

LOW_RISK_COLOR = "#1B7A43"
MEDIUM_RISK_COLOR = "#D97706"
HIGH_RISK_COLOR = "#DC2626"

GEN_HLTH_LABELS = {
    1: "1 — Excellent",
    2: "2 — Very Good",
    3: "3 — Good",
    4: "4 — Fair",
    5: "5 — Poor",
}

AGE_LABELS = {
    1: "1 — 18–24",
    2: "2 — 25–29",
    3: "3 — 30–34",
    4: "4 — 35–39",
    5: "5 — 40–44",
    6: "6 — 45–49",
    7: "7 — 50–54",
    8: "8 — 55–59",
    9: "9 — 60–64",
    10: "10 — 65–69",
    11: "11 — 70–74",
    12: "12 — 75–79",
    13: "13 — 80 or older",
}

SMOKING_SCALE_LABELS = {
    0: "0 — Rare / Never",
    1: "1 — Sometimes",
    2: "2 — Often",
}

SUGAR_INTAKE_OPTIONS = [
    "thrice a day",
    "twice a day",
    "once a day",
    "once in two days",
    "twice in a week",
    "once in a week",
    "in sugar cut",
]

FORM_DEFAULTS = {
    "bmi": 28.0,
    "age": 7,
    "gen_hlth": 3,
    "smoking_scale": 0,
    "sugar_intake": "once a day",
    "phys_hlth": 2,
    "ment_hlth": 2,
    "high_bp": 0,
    "high_chol": 0,
    "chol_check": 1,
    "stroke": 0,
    "heart_disease": 0,
    "diff_walk": 0,
    "phys_activity": 1,
    "fruits": 1,
    "veggies": 1,
    "hvy_alcohol": 0,
    "sex": 0,
}

PATIENT_PRESETS = {
    "low": {
        "label": "Load Low-Risk Profile",
        "values": {
            "bmi": 22.5,
            "age": 3,
            "gen_hlth": 1,
            "smoking_scale": 0,
            "sugar_intake": "once in a week",
            "phys_hlth": 0,
            "ment_hlth": 1,
            "high_bp": 0,
            "high_chol": 0,
            "chol_check": 1,
            "stroke": 0,
            "heart_disease": 0,
            "diff_walk": 0,
            "phys_activity": 1,
            "fruits": 1,
            "veggies": 1,
            "hvy_alcohol": 0,
            "sex": 0,
        },
    },
    "medium": {
        "label": "Load Medium-Risk Profile",
        "values": {
            "bmi": 29.5,
            "age": 8,
            "gen_hlth": 3,
            "smoking_scale": 1,
            "sugar_intake": "once a day",
            "phys_hlth": 5,
            "ment_hlth": 4,
            "high_bp": 1,
            "high_chol": 0,
            "chol_check": 1,
            "stroke": 0,
            "heart_disease": 0,
            "diff_walk": 0,
            "phys_activity": 0,
            "fruits": 1,
            "veggies": 0,
            "hvy_alcohol": 0,
            "sex": 1,
        },
    },
    "high": {
        "label": "Load High-Risk Profile",
        "values": {
            "bmi": 36.0,
            "age": 11,
            "gen_hlth": 5,
            "smoking_scale": 2,
            "sugar_intake": "thrice a day",
            "phys_hlth": 18,
            "ment_hlth": 10,
            "high_bp": 1,
            "high_chol": 1,
            "chol_check": 1,
            "stroke": 0,
            "heart_disease": 1,
            "diff_walk": 1,
            "phys_activity": 0,
            "fruits": 0,
            "veggies": 0,
            "hvy_alcohol": 0,
            "sex": 1,
        },
    },
}

STARTER_QUESTIONS = [
    "How does BMI relate to diabetes risk?",
    "Why do blood pressure and cholesterol matter?",
    "What daily habits help lower diabetes risk?",
    "What do Low, Medium, and High risk tiers mean?",
]

RISK_STYLES = {
    0: {
        "bg": "#f0fdf4",
        "border": "#bbf7d0",
        "accent": "#1b7a43",
        "badge_bg": "#dcfce7",
        "badge_text": "#166534",
        "summary": "Indicators align with a lower predicted risk profile. Keep reinforcing healthy daily habits.",
    },
    1: {
        "bg": "#fffbeb",
        "border": "#fde68a",
        "accent": "#d97706",
        "badge_bg": "#fef3c7",
        "badge_text": "#92400e",
        "summary": "Indicators show moderate risk signals. Targeted lifestyle adjustments can make a meaningful difference.",
    },
    2: {
        "bg": "#fef2f2",
        "border": "#fecaca",
        "accent": "#dc2626",
        "badge_bg": "#fee2e2",
        "badge_text": "#991b1b",
        "summary": "Indicators align with elevated risk patterns. Consider proactive lifestyle changes and formal clinical screening.",
    },
}

NAV_ITEMS = [
    ("intro", "Overview"),
    ("form", "Risk Screening"),
    ("results", "Results"),
    ("assistant", "Study Assistant"),
    ("insights", "Model & Insights"),
]

st.set_page_config(
    page_title="Diabetes Risk & Care Assistant",
    page_icon="🩺",
    layout="wide",
)


def init_session_state() -> None:
    """Initialize required session state keys and form defaults."""
    defaults = {
        "page": "intro",
        "prediction_result": None,
        "input_summary": "",
        "submitted_inputs": {},
        "chat_messages": [
            {
                "role": "assistant",
                "content": "Hi! Ask me general educational questions grounded in the approved medical reference material.",
            }
        ],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    for field, val in FORM_DEFAULTS.items():
        widget_key = f"form_{field}"
        if widget_key not in st.session_state:
            st.session_state[widget_key] = val


def apply_preset(preset_key: str) -> None:
    """Populate form widget state from a named patient preset."""
    preset = PATIENT_PRESETS[preset_key]["values"]
    for field, val in preset.items():
        st.session_state[f"form_{field}"] = val


@st.cache_resource
def get_local_risk_model():
    return load_risk_model()


@st.cache_resource
def get_local_assistant() -> LightweightMedicalAssistant:
    return LightweightMedicalAssistant()


def check_api_health() -> tuple[bool, str]:
    """Check FastAPI availability or report standalone in-process mode."""
    if APP_MODE == "standalone":
        return True, "Cloud Mode (Ready)"

    try:
        resp = requests.get(HEALTH_URL, timeout=1)
        if resp.ok and resp.json().get("status") == "ok":
            return True, "API Connected"
        if APP_MODE == "api":
            return False, f"API Error ({resp.status_code})"
    except requests.exceptions.RequestException:
        if APP_MODE == "api":
            return False, "API Offline"

    return True, "Standalone Mode"


def should_use_api() -> bool:
    if APP_MODE == "standalone":
        return False
    if APP_MODE == "api":
        return True
    try:
        resp = requests.get(HEALTH_URL, timeout=0.5)
        return resp.ok and resp.json().get("status") == "ok"
    except requests.exceptions.RequestException:
        return False


init_session_state()

st.markdown(
"""<style>
.stApp {
    background-color: #f8fafc;
    background-image:
        radial-gradient(#cbd5e1 1px, transparent 1px),
        radial-gradient(#cbd5e1 1px, #f8fafc 1px);
    background-size: 28px 28px;
    background-position: 0 0, 14px 14px;
    color: #0f172a;
}
.block-container {
    max-width: 1120px;
    background: rgba(255, 255, 255, 0.96);
    border-radius: 20px;
    padding: 2rem 2.4rem 3rem 2.4rem;
    margin-top: 1rem;
    margin-bottom: 2rem;
    box-shadow: 0 12px 32px rgba(15, 23, 42, 0.06);
}
[data-testid="stSidebar"] {
    background-color: #ffffff;
    border-right: 1px solid #e2e8f0;
}
h1, h2, h3, h4, h5, h6,
[data-testid="stHeading"] *,
.stMarkdown,
.stMarkdown p,
.stMarkdown li,
.stCaption,
[data-testid="stCaptionContainer"],
[data-testid="stWidgetLabel"] *,
label {
    color: #0f172a !important;
}
[data-testid="stMetricLabel"] * {
    color: #475569 !important;
}
[data-testid="stMetricValue"] * {
    color: #0f172a !important;
}
.hero-wrap {
    text-align: center;
    padding: 0.5rem 0 1rem 0;
    animation: fadeInUp 0.45s ease-out;
}
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(6px); }
    to { opacity: 1; transform: translateY(0); }
}
.hero-badge {
    display: inline-block;
    background: #eff6ff;
    color: #0b3c5d !important;
    border: 1px solid #bfdbfe;
    border-radius: 999px;
    padding: 0.28rem 0.9rem;
    font-size: 0.8rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    margin-bottom: 0.6rem;
}
.hero-title {
    font-size: clamp(1.9rem, 3.6vw, 2.75rem);
    font-weight: 800;
    letter-spacing: -0.03em;
    color: #0b132b !important;
    margin: 0;
    line-height: 1.15;
}
.hero-subtitle {
    color: #475569 !important;
    font-size: 1.03rem;
    max-width: 680px;
    margin: 0.55rem auto 0 auto;
}
.hero-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-left: 5px solid #0b3c5d;
    border-radius: 14px;
    padding: 1.25rem 1.4rem;
    margin-bottom: 1rem;
}
.hero-card h2 {
    margin: 0 0 0.4rem 0;
    color: #0f172a !important;
    font-size: 1.3rem;
}
.hero-card p {
    margin: 0;
    color: #334155 !important;
}
.info-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 1.1rem 1.2rem;
    height: 100%;
    margin-bottom: 0.85rem;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
}
.info-card h4 {
    margin: 0 0 0.35rem 0;
    color: #0b3c5d !important;
    font-size: 1.05rem;
}
.info-card p {
    margin: 0;
    color: #475569 !important;
    font-size: 0.93rem;
    line-height: 1.5;
}
.section-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 0.75rem 1rem;
    margin: 0.6rem 0 0.8rem 0;
}
.section-card h4 {
    margin: 0;
    color: #0b3c5d !important;
    font-size: 1rem;
}
.result-banner {
    border-radius: 14px;
    padding: 1.15rem 1.4rem;
    margin: 0.8rem 0 1.1rem 0;
}
.result-banner h3 {
    margin: 0.35rem 0 0.3rem 0;
    color: #0f172a !important;
    font-size: 1.35rem;
}
.result-banner p {
    margin: 0;
    color: #334155 !important;
    font-size: 0.95rem;
}
.tier-pill {
    display: inline-block;
    padding: 0.2rem 0.7rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.35rem 0.8rem;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
    margin-bottom: 0.75rem;
}
.status-online {
    background: #f0fdf4;
    color: #166534 !important;
    border: 1px solid #bbf7d0;
}
.status-offline {
    background: #fef2f2;
    color: #991b1b !important;
    border: 1px solid #fecaca;
}
.stButton > button,
.stDownloadButton > button {
    background-color: #ffffff !important;
    color: #0f172a !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 999px !important;
    padding: 0.48rem 1.25rem !important;
    font-weight: 600 !important;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05) !important;
    transition: all 0.15s ease;
}
.stButton > button:hover {
    background-color: #f8fafc !important;
    border-color: #0b3c5d !important;
    color: #0b3c5d !important;
}
[data-testid="stFormSubmitButton"] > button,
.stDownloadButton > button {
    background-color: #0b3c5d !important;
    color: #ffffff !important;
    border: 1px solid #0b3c5d !important;
    border-radius: 999px !important;
    padding: 0.55rem 1.35rem !important;
    font-weight: 600 !important;
    box-shadow: 0 3px 10px rgba(11, 60, 93, 0.18) !important;
    transition: all 0.15s ease;
}
[data-testid="stFormSubmitButton"] > button *,
.stDownloadButton > button * {
    color: #ffffff !important;
}
[data-testid="stFormSubmitButton"] > button:hover,
.stDownloadButton > button:hover {
    background-color: #1d5b84 !important;
    border-color: #1d5b84 !important;
    color: #ffffff !important;
}
/* Force light header and bottom chat bar (removes black bars in dark browser theme) */
[data-testid="stHeader"],
header[data-testid="stHeader"] {
    background-color: #ffffff !important;
    border-bottom: 1px solid #e2e8f0 !important;
}
[data-testid="stHeader"] * {
    color: #0f172a !important;
}
[data-testid="stBottom"],
[data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"] {
    background-color: #f8fafc !important;
    border-top: 1px solid #e2e8f0 !important;
}
[data-testid="stChatInput"],
[data-testid="stChatInput"] > div,
[data-testid="stChatInput"] textarea,
[data-testid="stChatInputTextArea"] {
    background-color: #ffffff !important;
    color: #0f172a !important;
    -webkit-text-fill-color: #0f172a !important;
    caret-color: #0b3c5d !important;
}
[data-testid="stChatInput"] {
    border: 1px solid #cbd5e1 !important;
    border-radius: 14px !important;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05) !important;
}
[data-testid="stChatInput"] textarea::placeholder,
[data-testid="stChatInputTextArea"]::placeholder {
    color: #64748b !important;
    -webkit-text-fill-color: #64748b !important;
}
/* Hide chart-only toolbar so users use the full report download button */
[data-testid="stVegaLiteChart"] [data-testid="stElementToolbar"] {
    display: none !important;
}
</style>""",
    unsafe_allow_html=True,
)


def render_sidebar() -> None:
    """Render sidebar navigation, live API health indicator, and demo note."""
    with st.sidebar:
        st.markdown("### 🩺 Diabetes Risk & Care")
        api_online, api_status = check_api_health()
        status_cls = "status-online" if api_online else "status-offline"
        dot = "●"
        st.markdown(
            f'<div class="status-pill {status_cls}"><span>{dot}</span><span>{api_status}</span></div>',
            unsafe_allow_html=True,
        )

        st.markdown("**Navigation**")
        for page_key, label in NAV_ITEMS:
            is_active = st.session_state.page == page_key
            btn_label = f"▸ {label}" if is_active else label
            if st.button(btn_label, key=f"nav_{page_key}", width="stretch"):
                st.session_state.page = page_key
                st.rerun()

        st.divider()
        st.caption(
            "Educational decision-support prototype powered by FastAPI, "
            "class-weighted XGBoost, and a grounded medical assistant."
        )


def render_header() -> None:
    """Render the unified top hero header."""
    st.markdown(
"""<div class="hero-wrap">
<div class="hero-badge">CDC BRFSS 2015 • Class-Weighted XGBoost • Grounded RAG</div>
<h1 class="hero-title">Diabetes Risk &amp; Care Assistant</h1>
<div class="hero-subtitle">Clear 3-tier risk screening, visual probability breakdown, and practical daily habits.</div>
</div>""",
        unsafe_allow_html=True,
    )


def build_lifestyle_advice(inputs: dict, risk_class: int | None = None) -> list[str]:
    """Generate personalized lifestyle tips based on submitted indicators and predicted risk."""
    tips = [
        "Intake more whole fruits and non-starchy vegetables daily instead of fruit juices.",
        "Cut sugar intake by reducing sugary drinks, sweets, desserts, and refined snacks.",
        "Cut alcohol intake or avoid heavy alcohol consumption to support healthy blood sugar and liver metabolism.",
        "Do regular physical exercise—such as brisk walking, cycling, or strength training most days of the week.",
        "Stay well hydrated with water and maintain consistent meal and sleep timings.",
    ]

    bmi = inputs.get("BMI")
    if isinstance(bmi, (int, float)) and bmi >= 25:
        tips.insert(0, f"Focus on gradual, sustainable weight management (your BMI is {bmi:.1f}).")

    if inputs.get("PhysActivity") == 0:
        tips.insert(1, "Start with light daily exercise (10–15 minute walks after meals) to build a steady habit.")

    if inputs.get("Fruits") == 0:
        tips.insert(1, "Prioritize daily fruit intake—add whole fruits like apple, guava, or berries to your meals.")

    if inputs.get("HvyAlcoholConsump") == 1:
        tips.insert(0, "Cut alcohol consumption right away, as heavy intake raises calorie load and affects glycemic control.")

    sugar_freq = str(inputs.get("SugarIntake", "")).lower()
    if sugar_freq in {"thrice a day", "twice a day", "once a day"}:
        tips.insert(
            1,
            f"Cut down frequent sugar intake (currently reported as '{sugar_freq}') and swap sweet beverages for water or unsweetened drinks.",
        )

    if risk_class == 2:
        tips.append("Consider scheduling a timely checkup with a healthcare professional for formal screening and guidance.")

    return list(dict.fromkeys(tips))


def generate_pdf_report(
    inputs: dict,
    chart_df: pd.DataFrame,
    advice_list: list[str],
    result: dict,
) -> bytes:
    """Generate a clean multi-page PDF report with inputs, bar chart, and habits."""
    risk_class = int(result.get("risk_class", 0))
    risk_label = str(result.get("risk_label", "N/A"))
    style = RISK_STYLES.get(risk_class, RISK_STYLES[0])
    bar_colors = [LOW_RISK_COLOR, MEDIUM_RISK_COLOR, HIGH_RISK_COLOR]

    hidden_keys = {"PhysActivity", "Fruits", "HvyAlcoholConsump", "SugarIntake"}
    visible_inputs = [(str(k), str(v)) for k, v in inputs.items() if k not in hidden_keys]

    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        # --- Page 1: Header, Risk Banner, Bar Chart, Submitted Inputs ---
        fig = plt.figure(figsize=(8.27, 11.69), facecolor="#ffffff")

        # Title & Subtitle
        fig.text(0.07, 0.945, "Diabetes Risk Assessment Report", fontsize=20, fontweight="bold", color="#0b132b")
        fig.text(
            0.07,
            0.922,
            "Educational Decision-Support Prototype  |  CDC BRFSS 2015 Class-Weighted XGBoost",
            fontsize=9.5,
            color="#475569",
        )

        # Predicted Tier Banner
        banner_ax = fig.add_axes([0.07, 0.825, 0.86, 0.082])
        banner_ax.set_axis_off()
        banner_rect = patches.FancyBboxPatch(
            (0, 0),
            1,
            1,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=style["bg"],
            edgecolor=style["accent"],
            linewidth=1.8,
        )
        banner_ax.add_patch(banner_rect)
        banner_ax.text(
            0.03,
            0.66,
            f"Predicted Tier: {risk_label} (Class {risk_class})",
            fontsize=13,
            fontweight="bold",
            color="#0f172a",
            va="center",
        )
        banner_ax.text(
            0.03,
            0.28,
            textwrap.fill(style["summary"], width=92),
            fontsize=9.2,
            color="#334155",
            va="center",
        )

        # Risk Probability Bar Chart
        chart_ax = fig.add_axes([0.11, 0.525, 0.80, 0.255], facecolor="#ffffff")
        tiers = chart_df["Risk Tier"].tolist()
        pcts = [float(p) for p in chart_df["Percentage"].tolist()]
        bars = chart_ax.bar(tiers, pcts, color=bar_colors[: len(tiers)], width=0.46, edgecolor="none", zorder=3)
        chart_ax.set_ylim(0, 108)
        chart_ax.set_ylabel("Probability (%)", fontsize=10, color="#0f172a", fontweight="bold")
        chart_ax.set_title("Class Probability Distribution", loc="left", fontsize=12, fontweight="bold", color="#0b3c5d", pad=10)
        chart_ax.grid(axis="y", color="#e2e8f0", linestyle="-", linewidth=0.8, zorder=0)
        chart_ax.spines["top"].set_visible(False)
        chart_ax.spines["right"].set_visible(False)
        chart_ax.spines["left"].set_color("#cbd5e1")
        chart_ax.spines["bottom"].set_color("#94a3b8")
        chart_ax.tick_params(colors="#1e293b", labelsize=9.5)
        for bar, pct in zip(bars, pcts):
            chart_ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 2.2,
                f"{pct:.1f}%",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
                color="#0f172a",
            )

        # Submitted Health Indicators (2-column table)
        fig.text(0.07, 0.465, "Submitted Health Indicators", fontsize=12.5, fontweight="bold", color="#0b3c5d")
        table_ax = fig.add_axes([0.07, 0.06, 0.86, 0.39])
        table_ax.set_axis_off()
        mid = (len(visible_inputs) + 1) // 2
        left_items = visible_inputs[:mid]
        right_items = visible_inputs[mid:]
        y_pos = 0.96
        row_step = 0.098
        for idx in range(mid):
            if idx % 2 == 0:
                bg_row = patches.Rectangle((0, y_pos - 0.045), 1.0, 0.088, facecolor="#f8fafc", edgecolor="none")
                table_ax.add_patch(bg_row)
            k_l, v_l = left_items[idx]
            table_ax.text(0.015, y_pos, f"{k_l}:", fontsize=8.8, fontweight="bold", color="#334155", va="center")
            table_ax.text(0.28, y_pos, v_l, fontsize=8.8, color="#0f172a", va="center")
            if idx < len(right_items):
                k_r, v_r = right_items[idx]
                table_ax.text(0.52, y_pos, f"{k_r}:", fontsize=8.8, fontweight="bold", color="#334155", va="center")
                table_ax.text(0.79, y_pos, v_r, fontsize=8.8, color="#0f172a", va="center")
            y_pos -= row_step

        fig.text(0.07, 0.03, "Page 1 of 2  |  Educational prototype only; not for clinical diagnosis.", fontsize=8.5, color="#64748b")
        pdf.savefig(fig)
        plt.close(fig)

        # --- Page 2: Recommended Habits to Follow ---
        fig2 = plt.figure(figsize=(8.27, 11.69), facecolor="#ffffff")
        fig2.text(0.07, 0.945, "Recommended Habits to Follow", fontsize=18, fontweight="bold", color="#0b132b")
        fig2.text(
            0.07,
            0.922,
            f"Personalized lifestyle guidance based on your screening inputs ({risk_label})",
            fontsize=9.5,
            color="#475569",
        )

        y_cursor = 0.87
        for idx, tip in enumerate(advice_list, start=1):
            wrapped = textwrap.fill(tip, width=86)
            line_count = wrapped.count("\n") + 1
            fig2.text(0.08, y_cursor, f"{idx}.", fontsize=10.5, fontweight="bold", color="#0b3c5d", va="top")
            fig2.text(0.115, y_cursor, wrapped, fontsize=10.5, color="#1e293b", va="top", linespacing=1.45)
            y_cursor -= 0.032 * line_count + 0.025

        fig2.text(
            0.07,
            0.03,
            "Page 2 of 2  |  Disclaimer: Educational decision-support prototype only; not a substitute for clinical diagnosis.",
            fontsize=8.5,
            color="#64748b",
        )
        pdf.savefig(fig2)
        plt.close(fig2)

    buf.seek(0)
    return buf.getvalue()


def build_svg_bar_chart(chart_df: pd.DataFrame) -> str:
    """Build a self-contained vertical SVG bar chart for the downloadable HTML report."""
    bar_colors = {
        "Low Risk (0)": LOW_RISK_COLOR,
        "Medium Risk (1)": MEDIUM_RISK_COLOR,
        "High Risk (2)": HIGH_RISK_COLOR,
    }
    svg_width, svg_height = 680, 260
    plot_left, plot_top, plot_bottom, plot_right = 60, 24, 210, 650
    plot_height = plot_bottom - plot_top
    plot_width = plot_right - plot_left

    grid_lines = []
    for pct_tick in (0, 25, 50, 75, 100):
        y = plot_bottom - (pct_tick / 100.0) * plot_height
        grid_lines.append(
            f'<line x1="{plot_left}" y1="{y:.1f}" x2="{plot_right}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1" />'
            f'<text x="{plot_left - 10}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">{pct_tick}%</text>'
        )

    bars = []
    n_bars = len(chart_df)
    slot_width = plot_width / max(n_bars, 1)
    bar_width = 76
    for idx, row in chart_df.reset_index(drop=True).iterrows():
        tier = str(row["Risk Tier"])
        pct = max(0.0, min(100.0, float(row["Percentage"])))
        color = bar_colors.get(tier, "#0b3c5d")
        bar_h = (pct / 100.0) * plot_height
        cx = plot_left + slot_width * (idx + 0.5)
        x = cx - bar_width / 2
        y = plot_bottom - bar_h
        bars.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width}" height="{bar_h:.1f}" rx="6" fill="{color}" />'
            f'<text x="{cx:.1f}" y="{max(y - 6, 14):.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">{pct:.1f}%</text>'
            f'<text x="{cx:.1f}" y="{plot_bottom + 20}" text-anchor="middle" font-size="12" font-weight="600" fill="#1e293b">{html.escape(tier)}</text>'
        )

    return (
        f'<svg viewBox="0 0 {svg_width} {svg_height}" width="100%" xmlns="http://www.w3.org/2000/svg" '
        f'style="background:#ffffff;border:1px solid #e2e8f0;border-radius:12px;margin-bottom:16px;">'
        + "".join(grid_lines)
        + f'<line x1="{plot_left}" y1="{plot_bottom}" x2="{plot_right}" y2="{plot_bottom}" stroke="#94a3b8" stroke-width="1.2" />'
        + "".join(bars)
        + "</svg>"
    )


def format_download_report(
    inputs: dict,
    chart_df: pd.DataFrame,
    advice_list: list[str],
    result: dict,
) -> str:
    """Build a self-contained, print-ready HTML report of inputs, bar chart, and habits."""
    risk_class = int(result.get("risk_class", 0))
    risk_label = html.escape(str(result.get("risk_label", "N/A")))
    style = RISK_STYLES.get(risk_class, RISK_STYLES[0])
    svg_chart = build_svg_bar_chart(chart_df)

    prob_rows_html = []
    bar_colors = {
        "Low Risk (0)": LOW_RISK_COLOR,
        "Medium Risk (1)": MEDIUM_RISK_COLOR,
        "High Risk (2)": HIGH_RISK_COLOR,
    }
    for _, row in chart_df.iterrows():
        tier = html.escape(str(row["Risk Tier"]))
        pct = float(row["Percentage"])
        color = bar_colors.get(str(row["Risk Tier"]), "#0b3c5d")
        prob_rows_html.append(
            f"""
            <div class="prob-row">
                <div class="prob-label"><span>{tier}</span><span><strong>{pct:.1f}%</strong></span></div>
                <div class="prob-track"><div class="prob-fill" style="width:{pct:.1f}%;background:{color};"></div></div>
            </div>"""
        )

    hidden_keys = {"PhysActivity", "Fruits", "HvyAlcoholConsump", "SugarIntake"}
    input_rows_html = "".join(
        f"<tr><th>{html.escape(str(k))}</th><td>{html.escape(str(v))}</td></tr>"
        for k, v in inputs.items()
        if k not in hidden_keys
    )
    advice_items_html = "".join(f"<li>{html.escape(tip)}</li>" for tip in advice_list)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Diabetes Risk Assessment Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f8fafc; color: #0f172a; margin: 0; padding: 32px 16px; }}
  .container {{ max-width: 820px; margin: 0 auto; background: #ffffff; border-radius: 16px; padding: 32px; box-shadow: 0 10px 28px rgba(15,23,42,0.08); }}
  h1 {{ margin: 0 0 6px 0; font-size: 1.75rem; color: #0b132b; }}
  .subtitle {{ color: #475569; margin: 0 0 24px 0; font-size: 0.95rem; }}
  .banner {{ background: {style['bg']}; border: 1px solid {style['border']}; border-left: 6px solid {style['accent']}; border-radius: 12px; padding: 16px 20px; margin-bottom: 24px; }}
  .banner h2 {{ margin: 0 0 6px 0; font-size: 1.25rem; }}
  .banner p {{ margin: 0; color: #334155; font-size: 0.94rem; }}
  h3 {{ margin: 24px 0 12px 0; color: #0b3c5d; border-bottom: 1px solid #e2e8f0; padding-bottom: 6px; }}
  .prob-row {{ margin-bottom: 12px; }}
  .prob-label {{ display: flex; justify-content: space-between; font-size: 0.92rem; margin-bottom: 4px; }}
  .prob-track {{ background: #e2e8f0; border-radius: 999px; height: 12px; overflow: hidden; }}
  .prob-fill {{ height: 100%; border-radius: 999px; }}
  ul {{ padding-left: 20px; line-height: 1.6; color: #1e293b; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.92rem; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #e2e8f0; }}
  th {{ width: 45%; color: #334155; font-weight: 600; }}
  .footer {{ margin-top: 28px; font-size: 0.82rem; color: #64748b; text-align: center; }}
</style>
</head>
<body>
  <div class="container">
    <h1>Diabetes Risk Assessment Report</h1>
    <p class="subtitle">Generated by the Diabetes Risk &amp; Care Assistant (Educational Decision-Support Prototype)</p>
    <div class="banner">
      <h2>Predicted Tier: {risk_label} (Class {risk_class})</h2>
      <p>{html.escape(style['summary'])}</p>
    </div>
    <h3>Risk Probability Bar Chart &amp; Breakdown</h3>
    {svg_chart}
    {''.join(prob_rows_html)}
    <h3>Recommended Habits to Follow</h3>
    <ul>{advice_items_html}</ul>
    <h3>Submitted Health Indicators</h3>
    <table>{input_rows_html}</table>
    <div class="footer">Disclaimer: Educational decision-support prototype only; not a substitute for clinical diagnosis.</div>
  </div>
</body>
</html>"""


def render_intro_page() -> None:
    """Render the landing overview page."""
    st.markdown(
"""<div class="hero-card">
<h2>Diabetes Risk Decision-Support Prototype</h2>
<p>An interactive health-screening tool that estimates whether an individual's lifestyle and clinical indicators align with <strong>Low</strong>, <strong>Medium</strong>, or <strong>High</strong> diabetes risk using a class-balanced XGBoost machine learning model.</p>
</div>""",
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
"""<div class="info-card">
<h4>1. Everyday Health Indicators</h4>
<p>Enter BMI, age group, general health, blood pressure, cholesterol, physical activity, smoking frequency, and sugar intake—or load a sample profile in one click.</p>
</div>""",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
"""<div class="info-card">
<h4>2. Instant 3-Tier Estimation</h4>
<p>Responses are scored by a FastAPI service running a class-weighted XGBoost model trained on CDC BRFSS data to catch medium- and high-risk patterns early.</p>
</div>""",
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
"""<div class="info-card">
<h4>3. Visual Breakdown &amp; Care</h4>
<p>Inspect class probabilities, review tailored daily habits, export an HTML report, and ask the grounded Study Assistant educational questions.</p>
</div>""",
            unsafe_allow_html=True,
        )

    st.caption("Disclaimer: Educational decision-support prototype only; not a substitute for clinical diagnosis.")

    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("Start Risk Screening →", width="stretch"):
            st.session_state.page = "form"
            st.rerun()
    with b2:
        if st.button("Open Study Assistant →", width="stretch"):
            st.session_state.page = "assistant"
            st.rerun()
    with b3:
        if st.button("Explore Model & Insights →", width="stretch"):
            st.session_state.page = "insights"
            st.rerun()


def render_form_page() -> None:
    """Render the health indicator questionnaire with one-click demo presets."""
    st.subheader("Health Indicator Questionnaire")
    st.caption("Load a sample patient profile for quick demonstration, or customize any indicator below.")

    p1, p2, p3 = st.columns(3)
    for col, preset_key in zip((p1, p2, p3), ("low", "medium", "high")):
        with col:
            if st.button(PATIENT_PRESETS[preset_key]["label"], key=f"preset_{preset_key}", width="stretch"):
                apply_preset(preset_key)
                st.rerun()

    with st.form("risk_form"):
        st.markdown('<div class="section-card"><h4>1. Body &amp; General Health</h4></div>', unsafe_allow_html=True)
        b1, b2 = st.columns(2)
        with b1:
            bmi = st.number_input("BMI", min_value=12.0, max_value=98.0, step=0.5, key="form_bmi")
            age = st.select_slider(
                "Age Group Scale",
                options=list(AGE_LABELS.keys()),
                format_func=lambda x: AGE_LABELS[x],
                key="form_age",
            )
            sex = st.selectbox("Sex", [0, 1], format_func=lambda x: "1 — Male" if x else "0 — Female", key="form_sex")
        with b2:
            gen_hlth = st.select_slider(
                "General Health Scale",
                options=list(GEN_HLTH_LABELS.keys()),
                format_func=lambda x: GEN_HLTH_LABELS[x],
                key="form_gen_hlth",
            )
            phys_hlth = st.slider(
                "Poor Physical Health Days (past 30 days)",
                min_value=0,
                max_value=30,
                key="form_phys_hlth",
            )
            ment_hlth = st.slider(
                "Poor Mental Health Days (past 30 days)",
                min_value=0,
                max_value=30,
                key="form_ment_hlth",
            )

        st.markdown('<div class="section-card"><h4>2. Medical History &amp; Mobility</h4></div>', unsafe_allow_html=True)
        m1, m2 = st.columns(2)
        with m1:
            high_bp = st.selectbox("High Blood Pressure", [0, 1], format_func=lambda x: "1 — Yes" if x else "0 — No", key="form_high_bp")
            high_chol = st.selectbox("High Cholesterol", [0, 1], format_func=lambda x: "1 — Yes" if x else "0 — No", key="form_high_chol")
            chol_check = st.selectbox("Cholesterol Check (past 5 yrs)", [1, 0], format_func=lambda x: "1 — Yes" if x else "0 — No", key="form_chol_check")
        with m2:
            stroke = st.selectbox("History of Stroke", [0, 1], format_func=lambda x: "1 — Yes" if x else "0 — No", key="form_stroke")
            heart_disease = st.selectbox("Heart Disease / Attack", [0, 1], format_func=lambda x: "1 — Yes" if x else "0 — No", key="form_heart_disease")
            diff_walk = st.selectbox("Difficulty Walking", [0, 1], format_func=lambda x: "1 — Yes" if x else "0 — No", key="form_diff_walk")

        st.markdown('<div class="section-card"><h4>3. Daily Lifestyle &amp; Habits</h4></div>', unsafe_allow_html=True)
        h1, h2 = st.columns(2)
        with h1:
            phys_activity = st.selectbox("Physical Activity (past 30 days)", [1, 0], format_func=lambda x: "1 — Yes" if x else "0 — No", key="form_phys_activity")
            fruits = st.selectbox("Consumes Fruits Daily", [1, 0], format_func=lambda x: "1 — Yes" if x else "0 — No", key="form_fruits")
            veggies = st.selectbox("Consumes Veggies Daily", [1, 0], format_func=lambda x: "1 — Yes" if x else "0 — No", key="form_veggies")
        with h2:
            smoking_scale = st.select_slider(
                "Cigarette Smoking Scale (Rare to Often)",
                options=list(SMOKING_SCALE_LABELS.keys()),
                format_func=lambda x: SMOKING_SCALE_LABELS[x],
                key="form_smoking_scale",
            )
            hvy_alcohol = st.selectbox("Heavy Alcohol Consumption", [0, 1], format_func=lambda x: "1 — Yes" if x else "0 — No", key="form_hvy_alcohol")
            sugar_intake = st.selectbox(
                "Sugar Intake Frequency",
                options=SUGAR_INTAKE_OPTIONS,
                format_func=lambda s: s.capitalize(),
                key="form_sugar_intake",
            )

        submitted = st.form_submit_button("Assess Diabetes Risk →", width="stretch")

    with st.expander("Model Input & Scope Note"):
        st.caption(
            "All 21 BRFSS features are sent to the XGBoost `/predict` endpoint. "
            "Socioeconomic/access baseline fields (`AnyHealthcare=1`, `NoDocbcCost=0`, `Education=4`, `Income=5`) "
            "are held at standard baseline defaults to keep the screening form concise, while `Sugar Intake Frequency` "
            "tailors the lifestyle guidance on the Results page."
        )

    if submitted:
        smoker_flag = 1 if smoking_scale >= 1 else 0
        payload = {
            "HighBP": high_bp,
            "HighChol": high_chol,
            "CholCheck": chol_check,
            "BMI": bmi,
            "Smoker": smoker_flag,
            "Stroke": stroke,
            "HeartDiseaseorAttack": heart_disease,
            "PhysActivity": phys_activity,
            "Fruits": fruits,
            "Veggies": veggies,
            "HvyAlcoholConsump": hvy_alcohol,
            "AnyHealthcare": 1,
            "NoDocbcCost": 0,
            "GenHlth": gen_hlth,
            "MentHlth": ment_hlth,
            "PhysHlth": phys_hlth,
            "DiffWalk": diff_walk,
            "Sex": sex,
            "Age": age,
            "Education": 4,
            "Income": 5,
        }

        display_inputs = {
            "BMI": bmi,
            "Age Group": AGE_LABELS[age],
            "General Health": GEN_HLTH_LABELS[gen_hlth],
            "Smoking Frequency": SMOKING_SCALE_LABELS[smoking_scale],
            "Sugar Intake": sugar_intake.capitalize(),
            "Poor Physical Health Days": phys_hlth,
            "Poor Mental Health Days": ment_hlth,
            "High Blood Pressure": "Yes" if high_bp else "No",
            "High Cholesterol": "Yes" if high_chol else "No",
            "Cholesterol Check (past 5 yrs)": "Yes" if chol_check else "No",
            "History of Stroke": "Yes" if stroke else "No",
            "Heart Disease / Attack": "Yes" if heart_disease else "No",
            "Difficulty Walking": "Yes" if diff_walk else "No",
            "Physical Activity (past 30 days)": "Yes" if phys_activity else "No",
            "Consumes Fruits Daily": "Yes" if fruits else "No",
            "Consumes Veggies Daily": "Yes" if veggies else "No",
            "Heavy Alcohol Consumption": "Yes" if hvy_alcohol else "No",
            "Sex": "Male" if sex else "Female",
            "PhysActivity": phys_activity,
            "Fruits": fruits,
            "HvyAlcoholConsump": hvy_alcohol,
            "SugarIntake": sugar_intake,
        }

        try:
            if should_use_api():
                resp = requests.post(PREDICT_URL, json=payload, timeout=10)
                resp.raise_for_status()
                prediction = resp.json()
            else:
                model = get_local_risk_model()
                prediction = predict_risk_from_dict(model, payload)

            st.session_state.prediction_result = prediction
            st.session_state.submitted_inputs = display_inputs
            st.session_state.input_summary = (
                f"BMI: {bmi} | Age Group: {AGE_LABELS[age]} | {GEN_HLTH_LABELS[gen_hlth]} | "
                f"Smoking: {SMOKING_SCALE_LABELS[smoking_scale]} | Sugar intake: {sugar_intake}"
            )
            st.session_state.page = "results"
            st.rerun()
        except requests.exceptions.RequestException as exc:
            st.error(f"Could not reach FastAPI backend at {PREDICT_URL}. Make sure Uvicorn is running. ({exc})")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")


def render_results_page() -> None:
    """Render color-coded risk prediction, probability chart, habits, and HTML export."""
    result = st.session_state.prediction_result
    if not result:
        st.info("No assessment has been run yet. Complete the Risk Screening form first.")
        if st.button("Go to Risk Screening →"):
            st.session_state.page = "form"
            st.rerun()
        return

    st.subheader("Risk Assessment Results")
    st.caption("Educational prototype only; not for clinical diagnosis.")

    risk_class = int(result.get("risk_class", 0))
    style = RISK_STYLES.get(risk_class, RISK_STYLES[0])
    probs = result["probabilities"]
    chart_df = pd.DataFrame(
        {
            "Risk Tier": ["Low Risk (0)", "Medium Risk (1)", "High Risk (2)"],
            "Probability": [probs["low_risk_0"], probs["medium_risk_1"], probs["high_risk_2"]],
            "Percentage": [
                round(probs["low_risk_0"] * 100, 1),
                round(probs["medium_risk_1"] * 100, 1),
                round(probs["high_risk_2"] * 100, 1),
            ],
        }
    )
    advice_list = build_lifestyle_advice(st.session_state.submitted_inputs, risk_class)
    pdf_bytes = generate_pdf_report(
        inputs=st.session_state.submitted_inputs,
        chart_df=chart_df,
        advice_list=advice_list,
        result=result,
    )

    st.markdown(
f"""<div class="result-banner" style="background:{style['bg']};border:1px solid {style['border']};border-left:6px solid {style['accent']};">
<span class="tier-pill" style="background:{style['badge_bg']};color:{style['badge_text']} !important;">Class {risk_class} • {result['risk_label']}</span>
<h3>Predicted Tier: {result['risk_label']}</h3>
<p>{style['summary']}</p>
<p style="margin-top:0.45rem;font-size:0.86rem;color:#475569 !important;">{st.session_state.input_summary}</p>
</div>""",
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Low Risk (0)", f"{probs['low_risk_0'] * 100:.1f}%")
    c2.metric("Medium Risk (1)", f"{probs['medium_risk_1'] * 100:.1f}%")
    c3.metric("High Risk (2)", f"{probs['high_risk_2'] * 100:.1f}%")

    bar_chart = (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=68)
        .encode(
            x=alt.X("Risk Tier:N", sort=None, title="Risk Category", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Probability:Q", title="Predicted Probability", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            color=alt.Color(
                "Risk Tier:N",
                scale=alt.Scale(
                    domain=["Low Risk (0)", "Medium Risk (1)", "High Risk (2)"],
                    range=[LOW_RISK_COLOR, MEDIUM_RISK_COLOR, HIGH_RISK_COLOR],
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Risk Tier:N", title="Tier"),
                alt.Tooltip("Percentage:Q", title="Probability (%)", format=".1f"),
            ],
        )
        .properties(height=340, title="Class Probability Distribution")
        .configure(background="#ffffff")
        .configure_view(strokeWidth=0, fill="#ffffff")
        .configure_axis(labelColor="#1e293b", titleColor="#0f172a", gridColor="#e2e8f0")
        .configure_title(color="#0f172a", fontSize=15, anchor="start")
    )

    st.altair_chart(bar_chart, width="stretch")

    st.subheader("Recommended Habits to Follow")
    for tip in advice_list:
        st.markdown(f"- {tip}")

    b1, b2 = st.columns([1, 1])
    with b1:
        st.download_button(
            label="Download Result (PDF)",
            data=pdf_bytes,
            file_name="diabetes_risk_report.pdf",
            mime="application/pdf",
            key="download_pdf_bottom",
            width="stretch",
        )
    with b2:
        if st.button("← Edit Screening Inputs", key="edit_inputs_bottom", width="stretch"):
            st.session_state.page = "form"
            st.rerun()


def send_assistant_question(question_text: str) -> None:
    """Append a user question, query FastAPI or the lightweight assistant, and record the reply."""
    q_clean = question_text.strip()
    if not q_clean:
        return

    st.session_state.chat_messages.append({"role": "user", "content": q_clean})
    try:
        if should_use_api():
            resp = requests.post(
                ASSISTANT_URL,
                json={"question": q_clean},
                timeout=120,
            )
            resp.raise_for_status()
            reply = resp.json().get("answer", "No response returned.")
        else:
            hf_token = _get_config("HF_TOKEN") or _get_config("HUGGINGFACEHUB_API_TOKEN")
            hf_model_id = _get_config("HF_MODEL_ID") or None
            assistant = get_local_assistant()
            reply = assistant.ask(q_clean, hf_token=hf_token or None, model_id=hf_model_id)
    except requests.exceptions.RequestException as exc:
        reply = f"Could not reach assistant endpoint at {ASSISTANT_URL}. ({exc})"
    except Exception as exc:
        reply = f"Assistant error: {exc}"

    st.session_state.chat_messages.append({"role": "assistant", "content": reply})


def render_assistant_page() -> None:
    """Render the grounded medical educational assistant with quick-prompt chips."""
    st.markdown(
"""<div class="hero-card">
<h2>Medical Educational Assistant</h2>
<p>Ask general educational questions grounded strictly in the approved reference guide. Clinical diagnosis, treatment plans, and medication/insulin dosages are not provided.</p>
</div>""",
        unsafe_allow_html=True,
    )

    top1, top2 = st.columns([3, 1])
    with top1:
        st.caption("Quick starter questions for live demo:")
    with top2:
        if st.button("Clear Chat", width="stretch"):
            st.session_state.chat_messages = [
                {
                    "role": "assistant",
                    "content": "Chat cleared. Ask an educational question from the approved medical context.",
                }
            ]
            st.rerun()

    q_cols = st.columns(2)
    for idx, starter in enumerate(STARTER_QUESTIONS):
        with q_cols[idx % 2]:
            if st.button(starter, key=f"starter_q_{idx}", width="stretch"):
                with st.spinner("Searching approved context..."):
                    send_assistant_question(starter)
                st.rerun()

    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt = st.chat_input("Ask an educational question about diabetes risk indicators...")
    if prompt and prompt.strip():
        with st.spinner("Searching approved context..."):
            send_assistant_question(prompt)
        st.rerun()


def render_model_insights_page() -> None:
    """Render system architecture summary and exploratory data analysis figures."""
    st.subheader("Model Architecture & Data Insights")
    st.caption("Supporting visuals from the CDC BRFSS 2015 dataset and class-weighted XGBoost pipeline.")

    a1, a2, a3 = st.columns(3)
    with a1:
        st.markdown(
"""<div class="info-card">
<h4>Frontend (Streamlit)</h4>
<p>Collects 18 everyday lifestyle &amp; health indicators, provides preset demo profiles, visualizes probabilities, and exports HTML reports.</p>
</div>""",
            unsafe_allow_html=True,
        )
    with a2:
        st.markdown(
"""<div class="info-card">
<h4>Scoring API (FastAPI)</h4>
<p>Validates 21 BRFSS features via Pydantic, serves <code>/predict</code> from the serialized XGBoost model, and exposes <code>/ask-assistant</code>.</p>
</div>""",
            unsafe_allow_html=True,
        )
    with a3:
        st.markdown(
"""<div class="info-card">
<h4>Grounded RAG Assistant</h4>
<p>Answers educational questions strictly from <code>approved_medical_edu.md</code> with safety guardrails against diagnosis or dosing.</p>
</div>""",
            unsafe_allow_html=True,
        )

    figures = [
        (
            "class_distribution.png",
            "Target Class Distribution (BRFSS 2015)",
            "Shows the natural class imbalance across No Diabetes (0), Prediabetes (1), and Diabetes (2)—motivating class-weighted training.",
        ),
        (
            "bmi_by_class.png",
            "BMI Distribution by Risk Class",
            "Illustrates how median BMI shifts upward across higher diabetes risk tiers.",
        ),
        (
            "correlation_heatmap.png",
            "Feature Correlation Heatmap",
            "Highlights relationships among General Health, High BP, High Cholesterol, BMI, Age, and Difficulty Walking.",
        ),
    ]

    for filename, title, caption in figures:
        img_path = FIGURES_DIR / filename
        st.markdown(f"#### {title}")
        if img_path.exists():
            st.image(str(img_path), width="stretch")
            st.caption(caption)
        else:
            st.warning(f"Figure not found at `{img_path}`.")


render_sidebar()
render_header()

if st.session_state.page == "intro":
    render_intro_page()
elif st.session_state.page == "results":
    render_results_page()
elif st.session_state.page == "assistant":
    render_assistant_page()
elif st.session_state.page == "insights":
    render_model_insights_page()
else:
    render_form_page()
