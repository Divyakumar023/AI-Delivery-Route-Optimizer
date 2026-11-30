"""AI-Based Intelligent Delivery Route Optimization System - Streamlit dashboard.
Run:  streamlit run app.py
Every number shown comes from loaded files or real computation; missing inputs produce messages."""
import json
from html import escape
import traceback

import numpy as np
import pandas as pd
import streamlit as st

import config
from src import data_loader as dl
from src import evaluate_model as ev
from src import pipeline, utils, visualization as viz
from src.route_optimizer import OptimizerError
from src.utils import MissingInputError, fmt_seconds

log = utils.setup_logging("app")
st.set_page_config(page_title="AI Delivery Route Optimizer", page_icon="🚚", layout="wide")

st.markdown("""
<style>
.stApp {
    --background-color:#0b1220;
    --secondary-background-color:#121d2e;
    --text-color:#e6edf7;
    --primary-color:#69a4ff;
    background:
        radial-gradient(800px circle at 12% 12%,rgba(49,104,181,.18),transparent 42%),
        radial-gradient(700px circle at 88% 78%,rgba(45,82,145,.13),transparent 45%),
        #0b1220;
    color:#e6edf7;
    color-scheme:dark;
    font-family:Inter,"Avenir Next",-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
    font-size:15px;
    line-height:1.55;
}
[data-testid="stAppViewContainer"],[data-testid="stMain"] {background:transparent;}
[data-testid="stMainBlockContainer"] {max-width:1480px;padding:2.1rem 3.2rem 3.4rem;}
[data-testid="stHeader"] {
    background:rgba(11,18,32,.68);backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px);
    border-bottom:1px solid rgba(164,193,232,.08);
}
[data-testid="stSidebar"] {
    background:rgba(12,23,40,.78);backdrop-filter:blur(18px);-webkit-backdrop-filter:blur(18px);
    border-right:1px solid rgba(164,193,232,.14);
}
[data-testid="stSidebar"] > div:first-child {background:rgba(12,23,40,.78);}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {color:#c0ccda;font-size:.86rem;line-height:1.6;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong {color:#f5f8fc;}
[data-testid="stMainBlockContainer"] p:not([class]),[data-testid="stMainBlockContainer"] li {
    color:#c7d3e3;line-height:1.65;
}
[data-testid="stCaptionContainer"] {color:#aebdd0;font-size:.86rem;line-height:1.6;}
[data-testid="stSidebar"] [role="radiogroup"] {gap:.28rem;}
[data-testid="stSidebar"] [role="radiogroup"] label {
    min-height:2.45rem;padding:.38rem .72rem;border-radius:.72rem;
    color:#d0dbea!important;transition:background .18s ease,color .18s ease,transform .18s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background:rgba(255,255,255,.07);color:#fff!important;transform:translateX(2px);
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background:linear-gradient(100deg,rgba(51,120,255,.24),rgba(51,120,255,.08));
    color:#fff!important;box-shadow:inset 3px 0 #5c9bff;
}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {color:#aebed2!important;}
[data-testid="stWidgetLabel"] p {color:#c2cede;font-weight:650;font-size:.9rem;}
[data-baseweb="select"] > div,[data-baseweb="input"] > div {
    border-color:rgba(145,176,220,.24)!important;border-radius:10px!important;
    background:rgba(21,34,56,.68)!important;backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px);
}
[data-baseweb="select"] > div:hover,[data-baseweb="input"] > div:focus-within {
    border-color:#5e94e2!important;box-shadow:0 0 0 3px rgba(83,145,232,.16)!important;
}
[data-baseweb="select"] *,[data-baseweb="popover"] *,[role="option"] {color:#e4ecf7;}
[data-baseweb="popover"] > div,[role="listbox"] {
    background:rgba(21,34,56,.96)!important;border-color:rgba(145,176,220,.24)!important;
    backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px);
}
[role="option"]:hover,[role="option"][aria-selected="true"] {background:#213653!important;}
[data-testid="stTextInput"] input,[data-testid="stNumberInput"] input,
[data-testid="stTextArea"] textarea {
    color:#eef4fc!important;background:rgba(21,34,56,.68)!important;
    backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px);
}
[data-testid="stSlider"] [role="slider"] {background:#69a4ff;border-color:#69a4ff;}
[data-testid="stRadio"] [role="radio"] {accent-color:#69a4ff;}
[data-testid="stCheckbox"] [role="checkbox"] {accent-color:#69a4ff;}
[data-testid="stButton"] > button,[data-testid="stDownloadButton"] > button {
    min-height:2.65rem;border-radius:10px;border:1px solid rgba(145,176,220,.22);
    background:rgba(21,34,56,.66);backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px);
    color:#e4ecf7;font-weight:680;transition:transform .18s ease,box-shadow .18s ease,border-color .18s ease;
}
[data-testid="stButton"] > button:hover,[data-testid="stDownloadButton"] > button:hover {
    transform:translateY(-1px);border-color:#598bd0;box-shadow:0 7px 18px rgba(0,0,0,.24);
}
[data-testid="stButton"] > button[kind="primary"] {
    color:#fff;background:linear-gradient(110deg,#2467d6,#3887f4);border:0;
    box-shadow:0 7px 18px rgba(43,111,218,.2);
}
[data-testid="stButton"] > button[kind="primary"]:hover {
    background:linear-gradient(110deg,#1d58bd,#2d74dd);box-shadow:0 10px 24px rgba(43,111,218,.28);
}
[data-testid="stTabs"] [role="tab"] {color:#aebdd0;font-weight:680;}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {color:#8fbdff;}
[data-testid="stDataFrame"],[data-testid="stTable"] {
    border:1px solid rgba(145,176,220,.2);border-radius:12px;overflow:hidden;
    background:rgba(17,29,46,.68);backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);
}
[data-testid="stDataFrame"] {background:rgba(17,29,46,.68)!important;}
[data-testid="stPlotlyChart"] {
    border:1px solid rgba(145,176,220,.2);border-radius:16px;overflow:hidden;
    background:linear-gradient(135deg,rgba(255,255,255,.045),rgba(255,255,255,.008) 52%),
        rgba(17,29,46,.48);
    box-shadow:0 10px 28px rgba(0,0,0,.2);backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px);
}
.js-plotly-plot .plotly .main-svg {background:transparent!important;}
.js-plotly-plot .plotly .bg {fill:rgba(17,29,46,.72)!important;stroke:rgba(145,176,220,.2)!important;}
.js-plotly-plot .plotly text {fill:#c7d3e3!important;}
.js-plotly-plot .plotly .gtitle {fill:#f1f5fb!important;}
.js-plotly-plot .plotly .gridlayer path,.js-plotly-plot .plotly .zerolinelayer path {stroke:#2a3b54!important;}
.js-plotly-plot .plotly .legend rect {fill:#152238!important;}
[data-testid="stAlert"] {
    border:1px solid rgba(145,176,220,.2);border-radius:12px;color:#e3ebf5;
    background:rgba(18,30,48,.72);backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);
}
[data-testid="stExpander"],[data-testid="stVerticalBlockBorderWrapper"] {
    border:1px solid rgba(145,176,220,.2);border-radius:12px;
    background:rgba(18,30,48,.58);backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);
}
h1,h2,h3 {color:#edf3fb;letter-spacing:-.035em;}
h2 {font-size:1.45rem!important;font-weight:760!important;margin-top:1.35rem!important;}
h3 {font-size:1.12rem!important;font-weight:720!important;}
.sidebar-brand {display:flex;align-items:center;gap:.72rem;padding:.35rem .25rem 1.3rem;}
.sidebar-brand-mark {
    display:grid;place-items:center;width:2.45rem;height:2.45rem;border-radius:.8rem;
    color:#fff;background:linear-gradient(145deg,#4c9aff,#2758bc);font-size:1.18rem;
    box-shadow:0 7px 18px rgba(35,104,219,.28);
}
.sidebar-brand-title {color:#f6f9fd;font-size:.98rem;font-weight:760;line-height:1.1;}
.sidebar-brand-sub {color:#a9b9ce;font-size:.72rem;letter-spacing:.11em;margin-top:.3rem;}
.page-header {
    position:relative;isolation:isolate;display:flex;align-items:center;justify-content:space-between;gap:1.2rem;
    margin:0 0 1.65rem;padding:0 0 1.25rem;border-bottom:1px solid #263850;
    animation:rise-in .42s ease both;overflow:visible;
}
.page-header-copy {position:relative;z-index:2;min-width:0;}
.page-eyebrow {color:#8dbbff;font-size:.8rem;font-weight:800;letter-spacing:.14em;margin-bottom:.48rem;}
.page-title {color:#f1f5fb;font-size:clamp(1.9rem,3.2vw,2.55rem);font-weight:780;letter-spacing:-.045em;line-height:1.1;}
.page-subtitle {color:#b8c7d9;font-size:1rem;line-height:1.65;margin-top:.55rem;max-width:800px;}
.page-route-art {
    position:absolute;z-index:0;right:4.7rem;top:50%;width:clamp(115px,18vw,190px);
    transform:translateY(-56%);opacity:.32;pointer-events:none;overflow:visible;
}
.header-route-track {fill:none;stroke:#4c83cb;stroke-width:2.4;stroke-linecap:round;stroke-dasharray:4 7;}
.header-route-flow {fill:none;stroke:#2875dc;stroke-width:2.6;stroke-linecap:round;stroke-dasharray:13 180;animation:header-route-flow 3.8s linear infinite;}
.header-route-halo {fill:#81b3f6;animation:header-node-pulse 2.4s ease-in-out infinite;}
.header-route-point {fill:#fff;stroke:#4388e6;stroke-width:3;}
.page-header-icon {
    position:relative;z-index:2;display:grid;place-items:center;flex:none;width:3.25rem;height:3.25rem;border-radius:1rem;
    color:#a5cbff;background:linear-gradient(145deg,rgba(42,70,108,.62),rgba(20,34,56,.58));font-size:1.5rem;
    border:1px solid rgba(157,192,239,.3);backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);
    animation:icon-breathe 3s ease-in-out infinite;
}
.hero-panel {
    position:relative;display:grid;grid-template-columns:1.2fr .8fr;align-items:center;gap:2rem;
    min-height:265px;padding:2.3rem 2.5rem;margin:.2rem 0 1.8rem;overflow:hidden;
    border:1px solid rgba(196,220,252,.22);border-radius:24px;
    color:#fff;background:linear-gradient(112deg,#102847 0%,#153d70 58%,#205aa2 100%);
    box-shadow:0 18px 42px rgba(21,53,95,.3);backdrop-filter:blur(18px) saturate(135%);
    -webkit-backdrop-filter:blur(18px) saturate(135%);animation:rise-in .5s ease both;
}
.hero-panel:before {
    content:"";position:absolute;width:420px;height:420px;right:-110px;top:-245px;border-radius:50%;
    background:radial-gradient(circle,rgba(115,174,255,.24),rgba(115,174,255,0) 68%);
}
.hero-copy,.hero-art {position:relative;z-index:1;}
.hero-kicker {color:#c5ddff;font-size:.8rem;font-weight:800;letter-spacing:.14em;margin:0 0 .85rem;}
.hero-title {color:#fff;font-size:clamp(2.15rem,4.2vw,3.15rem);font-weight:790;letter-spacing:-.05em;line-height:1.04;margin:0;}
.hero-title span {color:#8ec4ff;}
.hero-description {max-width:650px;color:#d9e5f4;font-size:1rem;line-height:1.7;margin:.9rem 0 0;}
.hero-tags {display:flex;flex-wrap:wrap;gap:.5rem;margin-top:1.15rem;}
.hero-tag {
    padding:.37rem .65rem;border:1px solid rgba(214,231,255,.28);border-radius:99px;
    background:rgba(255,255,255,.1);backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px);
    color:#edf4fd;font-size:.82rem;font-weight:680;
}
.hero-art {min-height:180px;display:grid;place-items:center;}
.route-graphic {width:min(100%,390px);height:auto;overflow:visible;}
.route-track {fill:none;stroke:rgba(210,231,255,.3);stroke-width:3;stroke-linecap:round;stroke-dasharray:7 9;}
.route-flow {fill:none;stroke:#8ec4ff;stroke-width:3;stroke-linecap:round;stroke-dasharray:12 145;animation:route-flow 3.5s linear infinite;}
.route-halo {fill:rgba(109,174,255,.14);animation:pulse 2.6s ease-in-out infinite;}
.route-point {fill:#fff;stroke:#69aaff;stroke-width:4;}
.hero-engine {
    position:absolute;right:0;bottom:-.2rem;padding:.75rem 1rem;border:1px solid rgba(255,255,255,.24);
    border-radius:13px;background:rgba(9,27,51,.58);box-shadow:0 8px 20px rgba(0,0,0,.22);
    backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);
}
.hero-engine small {display:block;color:#cbdcf1;font-size:.74rem;font-weight:750;letter-spacing:.12em;}
.hero-engine strong {display:block;color:#fff;font-size:.9rem;margin-top:.24rem;}
.hero-engine span {color:#91bdff;}
.section-kicker {color:#aebdd0;font-size:.8rem;font-weight:800;letter-spacing:.12em;margin:.2rem 0 .55rem;}
.metric-card {
    position:relative;min-height:112px;padding:1rem 1.1rem;overflow:hidden;
    border:1px solid rgba(153,187,233,.23);border-radius:15px;
    background:linear-gradient(135deg,rgba(255,255,255,.075),rgba(255,255,255,.018) 48%,rgba(76,132,204,.065)),
        rgba(18,30,48,.66);
    box-shadow:0 7px 22px rgba(0,0,0,.24);backdrop-filter:blur(16px) saturate(135%);
    -webkit-backdrop-filter:blur(16px) saturate(135%);
    transition:transform .2s ease,box-shadow .2s ease;
    animation:rise-in .45s ease both;
}
.metric-card:hover {transform:translateY(-3px);box-shadow:0 14px 28px rgba(0,0,0,.32);}
.metric-card:after {content:"";position:absolute;inset:0 auto 0 0;width:3px;background:#3479df;}
.metric-card.gray:after {background:#8192a8;}
.metric-card.green:after {background:#21a67a;}
.metric-top {display:flex;align-items:center;gap:.45rem;color:#b9c8da;font-size:.84rem;font-weight:700;line-height:1.45;}
.metric-dot {width:.42rem;height:.42rem;border-radius:50%;}
.metric-dot {background:#78adff;box-shadow:0 0 0 3px rgba(91,151,240,.15);}
.metric-card.gray .metric-dot {background:#a1b1c6;box-shadow:0 0 0 3px rgba(161,177,198,.12);}
.metric-card.green .metric-dot {background:#53d2a0;box-shadow:0 0 0 3px rgba(83,210,160,.13);}
.metric-value {color:#f0f5fc;font-size:1.75rem;font-weight:780;letter-spacing:-.04em;line-height:1.2;margin-top:.65rem;overflow-wrap:anywhere;}
.metric-note {color:#aebdd0;font-size:.82rem;margin-top:.28rem;}
[data-testid="stMainBlockContainer"] [data-testid="stElementContainer"] {animation:content-rise .42s ease both;}
@keyframes rise-in {from {transform:translateY(8px);} to {transform:translateY(0);}}
@keyframes content-rise {from {transform:translateY(7px);} to {transform:translateY(0);}}
@keyframes route-flow {to {stroke-dashoffset:-157;}}
@keyframes header-route-flow {to {stroke-dashoffset:-193;}}
@keyframes pulse {0%,100% {opacity:.55;transform:scale(.94);transform-origin:center;} 50% {opacity:1;transform:scale(1.07);transform-origin:center;}}
@keyframes header-node-pulse {0%,100% {opacity:.42;} 50% {opacity:1;}}
@keyframes icon-breathe {0%,100% {box-shadow:0 0 0 0 rgba(52,121,223,0);} 50% {box-shadow:0 0 0 5px rgba(52,121,223,.08);}}
@media (max-width:850px) {
    [data-testid="stMainBlockContainer"] {padding:1.4rem 1.25rem 2.5rem;}
    .hero-panel {grid-template-columns:1fr;padding:1.7rem;gap:.8rem;}
    .hero-art {min-height:130px;}
    .page-header-icon {width:2.7rem;height:2.7rem;}
    .page-route-art {display:block;top:.2rem;right:3.35rem;width:112px;transform:none;opacity:.24;}
}
@media (prefers-reduced-motion:reduce) {
    *,*:before,*:after {animation-duration:.01ms!important;animation-iteration-count:1!important;scroll-behavior:auto!important;transition-duration:.01ms!important;}
}
</style>""", unsafe_allow_html=True)


def kpi(col, label, value, style=""):
    tone = style if style in {"gray", "green"} else ""
    col.markdown(
        f'<div class="metric-card {tone}"><div class="metric-top"><span class="metric-dot"></span>'
        f'<span>{escape(str(label))}</span></div><div class="metric-value">{escape(str(value))}</div></div>',
        unsafe_allow_html=True,
    )


def page_header(title, subtitle, eyebrow, icon):
    st.markdown(
        f'<div class="page-header"><div class="page-header-copy">'
        f'<div class="page-eyebrow">{escape(eyebrow)}</div>'
        f'<div class="page-title">{escape(title)}</div>'
        f'<div class="page-subtitle">{escape(subtitle)}</div></div>'
        '<svg class="page-route-art" viewBox="0 0 200 70" aria-hidden="true">'
        '<path class="header-route-track" d="M8 49 C39 49 34 17 70 20 S111 58 143 34 S174 18 192 22"/>'
        '<path class="header-route-flow" d="M8 49 C39 49 34 17 70 20 S111 58 143 34 S174 18 192 22"/>'
        '<circle class="header-route-halo" cx="8" cy="49" r="8"/><circle class="header-route-point" cx="8" cy="49" r="4"/>'
        '<circle class="header-route-halo" cx="70" cy="20" r="7"/><circle class="header-route-point" cx="70" cy="20" r="3.5"/>'
        '<circle class="header-route-halo" cx="143" cy="34" r="7"/><circle class="header-route-point" cx="143" cy="34" r="3.5"/>'
        '<circle class="header-route-halo" cx="192" cy="22" r="8"/><circle class="header-route-point" cx="192" cy="22" r="4"/>'
        '</svg>'
        f'<div class="page-header-icon" aria-hidden="true">{escape(icon)}</div></div>',
        unsafe_allow_html=True,
    )


def friendly_error(e: Exception, where: str):
    """Show a short message to the user; keep the traceback in outputs/logs/app.log."""
    log.error("%s: %s\n%s", where, e, traceback.format_exc())
    if isinstance(e, (MissingInputError, FileNotFoundError, OptimizerError, ValueError)):
        st.error(str(e))
    else:
        st.error(f"{where} failed ({type(e).__name__}). Details were written to outputs/logs/app.log.")


# ----------------------------------------------------------------------------- cached loaders
@st.cache_data(show_spinner="Loading routes...")
def get_routes():
    return dl.load_routes_std()


@st.cache_data(show_spinner="Loading stops...")
def get_stops():
    return dl.load_stops_std()


@st.cache_data
def get_split():
    return dl.load_split_ids()


@st.cache_resource(show_spinner="Loading trained DNN...")
def get_predictor():
    from src.predict import TravelTimePredictor
    return TravelTimePredictor()


def try_load(fn):
    try:
        return fn(), None
    except Exception as e:      # missing files etc. -> message instead of traceback
        log.error("load failed: %s", e)
        return None, str(e)


def model_available() -> bool:
    return config.MODEL_PATH.exists() and utils.find_prepared_file("scaling_meta", required=False) is not None


def actual_available() -> bool:
    return utils.find_prepared_file("travel_times", required=False) is not None


PAGES = ["Home", "Dataset Overview", "Travel-Time Prediction", "Route Optimization", "Route Map",
         "Baseline Comparison", "Model Evaluation", "Performance Analytics", "About"]
PAGE_MARKS = {
    "Home": "⌂", "Dataset Overview": "▦", "Travel-Time Prediction": "⌁",
    "Route Optimization": "↗", "Route Map": "◎", "Baseline Comparison": "⇄",
    "Model Evaluation": "◉", "Performance Analytics": "▥", "About": "ⓘ",
}
st.sidebar.markdown(
    '<div class="sidebar-brand"><div class="sidebar-brand-mark">↗</div><div>'
    '<div class="sidebar-brand-title">Route intelligence</div>'
    '<div class="sidebar-brand-sub">AI LOGISTICS PLATFORM</div></div></div>',
    unsafe_allow_html=True,
)
page = st.sidebar.radio("Navigation", PAGES, format_func=lambda label: f"{PAGE_MARKS[label]}  {label}")
st.sidebar.markdown("---")
st.sidebar.caption("Data folder:\n`" + str(config.PREPARED_DIR) + "`\n\nChange with the PREPARED_DIR environment variable.")

routes, routes_err = try_load(get_routes)
stops, stops_err = try_load(get_stops)
split_df = try_load(get_split)[0] if routes is not None else None


# ============================================================================== HOME
if page == "Home":
    st.markdown("""
    <section class="hero-panel">
      <div class="hero-copy">
        <p class="hero-kicker">LAST-MILE INTELLIGENCE · AMAZON ROUTING DATA</p>
        <h1 class="hero-title">Plan smarter.<br><span>Deliver with precision.</span></h1>
        <p class="hero-description">A deep neural network estimates travel time between stops. OR-Tools turns those
        predictions into practical routes, benchmarked against established delivery heuristics.</p>
        <div class="hero-tags"><span class="hero-tag">Travel-time DNN</span>
        <span class="hero-tag">OR-Tools optimization</span><span class="hero-tag">Route analytics</span></div>
      </div>
      <div class="hero-art" aria-hidden="true">
        <svg class="route-graphic" viewBox="0 0 390 205" role="presentation">
          <path class="route-track" d="M37 145 C82 145 77 57 132 66 S197 158 238 122 S291 41 350 59"/>
          <path class="route-flow" d="M37 145 C82 145 77 57 132 66 S197 158 238 122 S291 41 350 59"/>
          <circle class="route-halo" cx="37" cy="145" r="20"/><circle class="route-point" cx="37" cy="145" r="7"/>
          <circle class="route-halo" cx="132" cy="66" r="16"/><circle class="route-point" cx="132" cy="66" r="6"/>
          <circle class="route-halo" cx="238" cy="122" r="16"/><circle class="route-point" cx="238" cy="122" r="6"/>
          <circle class="route-halo" cx="350" cy="59" r="20"/><circle class="route-point" cx="350" cy="59" r="7"/>
        </svg>
        <div class="hero-engine"><small>OPTIMIZATION ENGINE</small><strong>DNN <span>+</span> OR-Tools</strong></div>
      </div>
    </section>
    <div class="section-kicker">LIVE PROJECT SNAPSHOT</div>
    """, unsafe_allow_html=True)
    c = st.columns(4)
    kpi(c[0], "Delivery routes", f"{len(routes):,}" if routes is not None else "not loaded")
    n_stops = int((stops["type"] != "Station").sum()) if stops is not None else None
    kpi(c[1], "Delivery stops", f"{n_stops:,}" if n_stops is not None else "not loaded")
    pk = None
    if routes is not None and "n_packages" in routes:
        pk = routes["n_packages"].sum()
    elif stops is not None and "n_packages" in stops:
        pk = stops["n_packages"].sum()
    kpi(c[2], "Packages", f"{int(pk):,}" if pk is not None else "not available")
    metrics = ev.load_saved_metrics()
    sec = metrics.get("seconds") if metrics else None
    kpi(c[3], "DNN test MAE (s)", f"{sec['MAE']:.1f}" if sec else "not trained", "gray" if not sec else "green")
    st.write("")
    c = st.columns(3)
    kpi(c[0], "DNN model", "trained" if config.MODEL_PATH.exists() else "not trained", "green" if config.MODEL_PATH.exists() else "gray")
    runs = pd.read_csv(config.COMPARISON_LOG) if config.COMPARISON_LOG.exists() else None
    kpi(c[1], "Optimization runs logged", len(runs) // 3 if runs is not None else 0)
    kpi(c[2], "Actual travel-time file", "connected" if actual_available() else "missing", "green" if actual_available() else "gray")
    for msg in (routes_err, stops_err):
        if msg:
            st.warning(msg)
    if sec:
        st.subheader("DNN test metrics (seconds)")
        st.write(f"MAE **{sec['MAE']:.2f}**, RMSE **{sec['RMSE']:.2f}**, R² **{sec['R2']:.4f}** on {sec['n_samples']:,} held-out pairs.")
    else:
        st.info("The DNN has not been trained yet. Provide dnn_train/validation/test CSVs + dnn_scaling_metadata.json "
                "in the data folder, then run `python -m src.train_model`.")

# ============================================================================== DATASET OVERVIEW
elif page == "Dataset Overview":
    page_header("Dataset overview", "Explore the prepared delivery routes, stop-level features, and data quality.", "DATA FOUNDATION", "▦")
    if routes is None or stops is None:
        st.error(routes_err or stops_err)
        st.stop()
    tab1, tab2, tab3 = st.tabs(["Tables", "Distributions", "Missing values"])
    with tab1:
        st.subheader("Routes"); st.dataframe(routes.head(500), width="stretch")
        st.subheader("Stops (first 1,000 rows)"); st.dataframe(stops.head(1000), width="stretch")
        st.caption(f"{len(routes):,} routes, {len(stops):,} stop rows (includes one depot row per route).")
    with tab2:
        cust = stops[stops["type"] != "Station"]
        c1, c2 = st.columns(2)
        per_route = cust.groupby("route_id").size()
        c1.plotly_chart(viz.hist_fig(per_route, "Delivery stops per route", "Stops"), width="stretch")
        if "n_packages" in cust:
            c2.plotly_chart(viz.hist_fig(cust.groupby("route_id")["n_packages"].sum(), "Packages per route", "Packages"), width="stretch")
        c1, c2 = st.columns(2)
        c1.plotly_chart(viz.bar_counts_fig(stops["type"].value_counts(), "Stop-type distribution"), width="stretch")
        if "stop_service_time_s" in cust:
            c2.plotly_chart(viz.hist_fig(cust["stop_service_time_s"], "Service time per stop (s)", "Seconds", log_y=True), width="stretch")
        if "stop_volume_cm3" in cust:
            st.plotly_chart(viz.hist_fig(cust["stop_volume_cm3"], "Stop volume demand (cm³)", "cm³", log_y=True), width="stretch")
        if "has_time_window" in cust:
            share = float(cust["has_time_window"].astype(float).mean())
            st.write(f"**Time-window statistics:** {share:.1%} of delivery stops carry a time window.")
        if "route_score" in routes:
            st.plotly_chart(viz.bar_counts_fig(routes["route_score"].value_counts(), "Route score classes (Amazon quality label - not travel time)"), width="stretch")
    with tab3:
        mv = pd.DataFrame({"routes_missing": routes.isna().sum(), }).join(pd.DataFrame({"stops_missing": stops.isna().sum()}), how="outer").fillna(0).astype(int)
        st.dataframe(mv[(mv.routes_missing > 0) | (mv.stops_missing > 0)] if (mv.sum().sum() > 0) else mv.head(0))
        if mv.sum().sum() == 0:
            st.success("No missing values in the loaded routes/stops tables.")

# ============================================================================== PREDICTION
elif page == "Travel-Time Prediction":
    page_header("Travel-time prediction", "Estimate directed travel time between real stops using the trained neural network.", "PREDICTIVE MODEL", "⌁")
    if not model_available():
        st.warning("No trained model yet. Needed: `models/travel_time_dnn.keras` (created by `python -m src.train_model`) "
                   "and `dnn_scaling_metadata.json` in the data folder.")
        st.stop()
    if routes is None or stops is None:
        st.error(routes_err or stops_err); st.stop()
    rid = st.selectbox("Route", routes["route_id"].tolist())
    try:
        inst = dl.build_instance(rid, stops, routes)
    except Exception as e:
        friendly_error(e, "Loading route"); st.stop()
    labels = [("DEPOT " if i == 0 else f"#{i} ") + inst.node_ids[i] for i in range(inst.n)]
    c1, c2 = st.columns(2)
    o = c1.selectbox("Origin", range(inst.n), format_func=lambda i: labels[i], index=0)
    d = c2.selectbox("Destination", range(inst.n), format_func=lambda i: labels[i], index=min(1, inst.n - 1))
    compare_actual = st.checkbox("Also look up the actual travel time (scans travel_times_pairs.csv once per route; slow the first time)", value=False, disabled=not actual_available())
    if st.button("Predict travel time", type="primary"):
        try:
            if o == d:
                st.info("Origin and destination are the same stop: travel time is 0 s.")
            else:
                pred = get_predictor().predict_pair(inst, o, d)
                km = utils.haversine_m(inst.lat[o], inst.lng[o], inst.lat[d], inst.lng[d]) / 1000
                c = st.columns(3)
                kpi(c[0], "Predicted travel time", fmt_seconds(pred)); kpi(c[1], "Predicted seconds", f"{pred:,.0f}")
                kpi(c[2], "Straight-line distance (km)", f"{km:.2f}", "gray")
                if compare_actual:
                    with st.spinner("Scanning travel-time file..."):
                        act = dl.load_actual_matrix(inst).matrix[o, d]
                    st.write(f"**Actual:** {fmt_seconds(act)} ({act:,} s) | **Absolute error:** {abs(pred - act):,.0f} s")
        except Exception as e:
            friendly_error(e, "Prediction")

# ============================================================================== OPTIMIZATION
elif page == "Route Optimization":
    page_header("Intelligent route optimization", "Choose a scenario and cost source, then compare feasible routes under your selected constraints.", "ROUTE PLANNING", "↗")
    if routes is None or stops is None:
        st.error(routes_err or stops_err); st.stop()
    ids = routes["route_id"].tolist()
    if split_df is not None:
        sp = st.selectbox("Route subset", ["all"] + sorted(split_df["split"].unique().tolist()))
        if sp != "all":
            keep = set(split_df[split_df["split"] == sp]["route_id"].astype(str)); ids = [r for r in ids if r in keep]
    rid = st.selectbox("Route / scenario", ids)
    try:
        inst = dl.build_instance(rid, stops, routes)
    except Exception as e:
        friendly_error(e, "Loading route"); st.stop()
    c = st.columns(4)
    kpi(c[0], "Delivery stops", inst.n_customers)
    kpi(c[1], "Vehicle capacity (cm³)", f"{inst.capacity:,}" if inst.capacity else "n/a", "gray")
    kpi(c[2], "Total demand (cm³)", f"{int(inst.demand.sum()):,}" if inst.demand is not None else "n/a", "gray")
    kpi(c[3], "Stops with time windows", sum(t is not None for t in inst.tw) if inst.tw else 0, "gray")
    for n in inst.notes:
        st.caption("ℹ️ " + n)
    st.subheader("Settings")
    sources = {"haversine": pipeline.COST_SOURCES["haversine"]}
    if model_available():
        sources["dnn"] = pipeline.COST_SOURCES["dnn"]
    if actual_available():
        sources["actual"] = pipeline.COST_SOURCES["actual"]
    src_key = st.radio("Cost matrix", list(sources), format_func=lambda k: sources[k], horizontal=False)
    if "dnn" not in sources:
        st.caption("DNN costs unavailable until the model is trained.")
    eval_actual = st.checkbox("Score the routes with ACTUAL travel times (fair test of DNN-planned routes)",
                              value=False, disabled=not (src_key == "dnn" and "actual" in sources))
    algos = st.multiselect("Algorithms", pipeline.ALGORITHMS, default=pipeline.ALGORITHMS)
    c1, c2, c3 = st.columns(3)
    maxv = c1.number_input("Max vehicles (assumption, not a dataset value)", 1, 20, config.DEFAULT_MAX_VEHICLES)
    tl = c2.slider("OR-Tools time limit (s)", 1, 120, config.DEFAULT_SOLVER_TIME_LIMIT_S)
    twm = c3.selectbox("Time-window mode", ["soft", "hard"], disabled=not inst.has_tw)
    if inst.has_tw and twm == "hard":
        st.caption("Hard time windows are enforced by OR-Tools; baseline algorithms do not enforce them and may report violations.")
    hard_tw_unavailable = inst.has_tw and twm == "hard" and src_key == "haversine"
    if src_key == "haversine":
        st.warning("Straight-line costs are in metres and are NOT road distances; time windows/service times are not simulated in this mode.")
    if hard_tw_unavailable:
        st.warning("Hard time windows require travel-time costs. Select DNN-predicted or actual travel times.")
    if st.button("Optimize route", type="primary", disabled=not algos or hard_tw_unavailable):
        try:
            with st.spinner("Building cost matrix and optimizing..."):
                pred = get_predictor() if src_key == "dnn" else None
                plan = pipeline.get_cost_matrix(inst, src_key, pred)
                evm = pipeline.get_cost_matrix(inst, "actual") if eval_actual else None
                sols = pipeline.run_algorithms(inst, plan, algos, int(maxv), int(tl), twm, evm)
                pipeline.log_run(inst, src_key, "actual" if eval_actual else src_key, sols, int(maxv))
            st.session_state["last_run"] = {"inst": inst, "sols": sols, "source": src_key, "eval": "actual" if eval_actual else src_key, "label": plan.label}
        except Exception as e:
            friendly_error(e, "Optimization")
    lr = st.session_state.get("last_run")
    if lr and lr["inst"].route_id == inst.route_id:
        sols = lr["sols"]
        st.success(f"Results for route …{inst.route_id[-8:]} | planned with: {lr['label']} | scored with: {lr['eval']}")
        tbl = pipeline.solutions_to_table(sols)
        st.dataframe(tbl, width="stretch")
        pick = st.selectbox("Show delivery sequence for", list(sols))
        s = sols[pick]
        if s.metrics["violations"]:
            st.warning("Constraint violations: " + "; ".join(s.metrics["violations"]))
        else:
            st.success("All stops served; no constraint violations.")
        st.dataframe(pd.DataFrame(s.metrics["vehicle_summaries"]), width="stretch")
        seq = pipeline.sequence_table(inst, s)
        st.dataframe(seq, width="stretch", height=320)
        st.download_button("Download sequence (CSV)", seq.to_csv(index=False), f"sequence_{pick}_{inst.route_id[-8:]}.csv", "text/csv")

# ============================================================================== MAP
elif page == "Route Map":
    page_header("Interactive route map", "Inspect depot locations, stop order, and route paths from your latest optimization.", "SPATIAL VIEW", "◎")
    lr = st.session_state.get("last_run")
    if not lr:
        st.info("Run an optimization first (Route Optimization page). The map then shows the depot, stops and routes.")
        st.stop()
    algorithms = list(lr["sols"])
    if not algorithms:
        st.info("No algorithm routes are available to display.")
    else:
        st.caption(
            "Road paths and per-leg distances come from public OSRM using OpenStreetMap data. "
            "Exact stop coordinates are sent to its routing server; these map distances do not change optimization results."
        )
        st.caption(
            "Each algorithm has a separate map. OSRM's main route is its primary returned option, "
            "not a claim of global optimality."
        )
        for algorithm, tab in zip(algorithms, st.tabs(algorithms)):
            with tab:
                solution = lr["sols"][algorithm]
                leg_choices = viz.route_map_leg_choices(lr["inst"], solution)
                if not leg_choices:
                    st.info("This algorithm has no stop-to-stop legs to display.")
                    continue
                selected_leg = st.selectbox(
                    "Stop-to-stop leg",
                    leg_choices,
                    format_func=lambda leg: leg.label,
                    key=f"route-map-leg-{algorithm}",
                )
                try:
                    route_options = viz.get_road_route_options(
                        lr["inst"], selected_leg.origin, selected_leg.destination
                    )
                except viz.RoadRoutingError as exc:
                    st.error(f"Could not load road routes: {exc}")
                    continue
                option_index = st.selectbox(
                    "Available road routes",
                    range(len(route_options)),
                    format_func=lambda index: (
                        f"{route_options[index].label} · "
                        f"{route_options[index].distance_m / 1000:.2f} km · "
                        f"{route_options[index].duration_s / 60:.0f} min"
                        if route_options[index].duration_s is not None
                        else f"{route_options[index].label} · "
                             f"{route_options[index].distance_m / 1000:.2f} km · duration unavailable"
                    ),
                    key=(
                        f"route-map-option-{algorithm}-"
                        f"{selected_leg.vehicle_index}-{selected_leg.leg_index}"
                    ),
                )
                selected_option = route_options[option_index]
                duration = (
                    f"{selected_option.duration_s / 60:.0f} min"
                    if selected_option.duration_s is not None else "unavailable from OSRM"
                )
                st.caption(
                    f"Selected: {selected_option.label} · "
                    f"Road distance: {selected_option.distance_m / 1000:.2f} km · "
                    f"Estimated driving duration: {duration}"
                )
                if len(route_options) == 1:
                    st.info("No alternative road route available for this leg.")
                st.caption("The selected route is thick and solid; other returned options are dashed.")
                try:
                    m = viz.build_route_map(
                        lr["inst"],
                        lr["sols"],
                        [algorithm],
                        selected_leg=selected_leg,
                        route_options=route_options,
                        selected_option_index=option_index,
                    )
                except viz.RoadRoutingError as exc:
                    st.error(f"Could not load road routes: {exc}")
                    continue
                st.components.v1.html(m.get_root().render(), height=620, scrolling=False)
                st.caption("Green marker = selected leg start; red marker = selected leg destination; "
                           "black marker = depot. Hover over routes to see road distances. "
                           "Colours: one per vehicle when an algorithm uses multiple vehicles.")

# ============================================================================== COMPARISON
elif page == "Baseline Comparison":
    page_header("Baseline comparison", "Compare route cost and solver runtime across the available routing algorithms.", "ALGORITHM BENCHMARK", "⇄")
    lr = st.session_state.get("last_run")
    if not lr:
        st.info("Run an optimization with two or more algorithms first (Route Optimization page).")
        st.stop()
    t = pipeline.solutions_to_table(lr["sols"])
    st.dataframe(t, width="stretch")
    unit = "seconds" if t["cost_unit"].iloc[0] == "seconds" else "metres"
    c1, c2 = st.columns(2)
    c1.plotly_chart(viz.comparison_bar_fig(t, "total_travel_cost", f"Total travel cost ({unit})", unit), width="stretch")
    c2.plotly_chart(viz.comparison_bar_fig(t, "runtime_s", "Computation time (s)", "seconds"), width="stretch")
    if "OR-Tools" in lr["sols"] and len(lr["sols"]) > 1:
        ort = t.loc[t.algorithm == "OR-Tools", "total_travel_cost"].iloc[0]
        rows = [{"baseline": r.algorithm, "baseline cost": r.total_travel_cost, "OR-Tools cost": ort,
                 "improvement %": pipeline.improvement_pct(r.total_travel_cost, ort)} for r in t.itertuples() if r.algorithm != "OR-Tools"]
        st.subheader("OR-Tools improvement over baselines (this route; negative = OR-Tools worse)")
        st.dataframe(pd.DataFrame(rows).round(2), width="stretch")

# ============================================================================== MODEL EVAL
elif page == "Model Evaluation":
    page_header("DNN model evaluation", "Review measured prediction quality and training behavior using saved evaluation results.", "MODEL QUALITY", "◉")
    hist, metrics = ev.load_saved_history(), ev.load_saved_metrics()
    if not hist and not metrics:
        st.warning("No training results found. Train first: `python -m src.train_model` (needs prepared DNN files).")
        st.stop()
    if config.TRAIN_CONFIG_PATH.exists():
        cfg = json.loads(config.TRAIN_CONFIG_PATH.read_text())
        st.caption(f"Epochs run: {cfg['epochs_run']} | batch size {cfg['batch_size']} | seed {cfg['seed']} | features: {len(cfg['features'])} | train/val rows: {cfg['n_train']:,}/{cfg['n_val']:,}")
    if hist:
        st.plotly_chart(viz.training_loss_fig(hist), width="stretch")
    if metrics:
        sec = metrics.get("seconds")
        if sec:
            c = st.columns(4)
            kpi(c[0], "MAE (s)", f"{sec['MAE']:.2f}"); kpi(c[1], "RMSE (s)", f"{sec['RMSE']:.2f}")
            kpi(c[2], "MSE", f"{sec['MSE']:.1f}", "gray"); kpi(c[3], "R²", f"{sec['R2']:.4f}", "green")
        else:
            st.warning(metrics.get("note", "Metrics in seconds unavailable.")); st.json(metrics["scaled_units"])
        if config.PREDICTIONS_PATH.exists():
            dfp = pd.read_csv(config.PREDICTIONS_PATH)
            st.plotly_chart(viz.actual_vs_predicted_fig(dfp), width="stretch")
            c1, c2 = st.columns(2)
            if sec: c1.plotly_chart(viz.metrics_bar_fig(sec), width="stretch")
            c2.plotly_chart(viz.error_hist_fig(dfp), width="stretch")
            st.dataframe(dfp.head(200), width="stretch")
            st.download_button("Download prediction comparison (CSV)", dfp.to_csv(index=False), "dnn_test_predictions.csv", "text/csv")

# ============================================================================== ANALYTICS
elif page == "Performance Analytics":
    page_header("Performance analytics", "Track logged experiments, average route performance, and comparisons across scenarios.", "OPERATIONS INSIGHTS", "▥")
    with st.expander("Run a batch experiment now"):
        if routes is None:
            st.error(routes_err)
        else:
            c1, c2, c3 = st.columns(3)
            nr = c1.number_input("Number of routes", 1, 50, 5)
            src = c2.selectbox("Cost matrix", ["haversine"] + (["dnn"] if model_available() else []) + (["actual"] if actual_available() else []))
            tl = c3.slider("OR-Tools time limit per route (s)", 1, 30, 5)
            if st.button("Run batch", type="primary"):
                try:
                    rng = np.random.default_rng(config.RANDOM_SEED)
                    ids = list(rng.choice(routes["route_id"].tolist(), int(nr), replace=False))
                    bar = st.progress(0.0)
                    pred = get_predictor() if src == "dnn" else None
                    for k, rid in enumerate(ids, 1):
                        inst = dl.build_instance(rid, stops, routes)
                        plan = pipeline.get_cost_matrix(inst, src, pred)
                        sols = pipeline.run_algorithms(inst, plan, pipeline.ALGORITHMS, config.DEFAULT_MAX_VEHICLES, int(tl))
                        pipeline.log_run(inst, src, src, sols, config.DEFAULT_MAX_VEHICLES)
                        bar.progress(k / len(ids))
                    st.success("Batch finished.")
                except Exception as e:
                    friendly_error(e, "Batch experiment")
    if not config.COMPARISON_LOG.exists():
        st.info("No runs logged yet. Optimize a route or run a batch above."); st.stop()
    runs = pd.read_csv(config.COMPARISON_LOG)
    combo = st.selectbox("Cost matrix / scoring combination", sorted((runs.plan_source + " -> " + runs.eval_source).unique()))
    p, e = combo.split(" -> ")
    sub = runs[(runs.plan_source == p) & (runs.eval_source == e)]
    unit = sub.cost_unit.iloc[0]
    n_routes = sub.route_id.nunique()
    st.caption(f"{n_routes} routes, cost unit: {unit}. Averages are over routes that were run with all three algorithms.")
    agg = sub.groupby("algorithm").agg(mean_cost=("total_travel_cost", "mean"), mean_runtime_s=("runtime_s", "mean"),
                                       mean_vehicles=("n_vehicles", "mean"), violations=("n_violations", "sum"),
                                       feasible_share=("feasible", "mean")).reset_index()
    st.dataframe(agg.round(3), width="stretch")
    c1, c2 = st.columns(2)
    c1.plotly_chart(viz.comparison_bar_fig(agg, "mean_cost", f"Mean total cost ({unit})", unit), width="stretch")
    c2.plotly_chart(viz.comparison_bar_fig(agg, "mean_runtime_s", "Mean computation time (s)", "seconds"), width="stretch")
    piv = sub.pivot_table(index="route_id", columns="algorithm", values="total_travel_cost", aggfunc="last").dropna()
    if "OR-Tools" in piv and len(piv):
        out = []
        for b in [c for c in piv.columns if c != "OR-Tools"]:
            imp = 100 * (piv[b] - piv["OR-Tools"]) / piv[b]
            out.append({"baseline": b, "routes": len(piv), "mean improvement %": imp.mean(), "median %": imp.median(),
                        "routes where OR-Tools is better": int((piv["OR-Tools"] < piv[b]).sum())})
        st.subheader("OR-Tools improvement over baselines")
        st.dataframe(pd.DataFrame(out).round(2), width="stretch")
    st.download_button("Download all logged runs (CSV)", runs.to_csv(index=False), "comparison_runs.csv", "text/csv")

# ============================================================================== ABOUT
else:
    page_header("About the project", "How the prediction and optimization components work together—and what the results do and do not claim.", "PROJECT OVERVIEW", "ⓘ")
    st.markdown("""
**Problem.** Last-mile delivery is the most expensive part of logistics. Classical routing assumes fixed, geometric costs and ignores learned travel behaviour.

**Objectives.** (1) Predict travel time between stops with a DNN. (2) Optimise routes with Google OR-Tools using the predicted
directed travel-time matrix. (3) Compare with Nearest Neighbor and Clarke-Wright Savings. (4) Present everything in an interactive dashboard.

**Methodology.** Prepared Amazon Last Mile data → DNN (128-64-32, BatchNorm, Dropout 0.2, Adam, MSE) → directed cost matrix for one route →
OR-Tools CVRP(TW) / baselines → one shared evaluator (cost, vehicles, violations, runtime).

**Technology.** Python, TensorFlow/Keras, OR-Tools, Pandas/NumPy, Plotly, Folium, Streamlit.

**Honest limitations.** Vehicle count is a configurable assumption (one vehicle per Amazon route by default). Straight-line costs are a labelled fallback, not road distance.
Delivery priorities do not exist in the dataset and are not modelled. Time windows are used only if `stop_time_windows.csv` is supplied.
""")
