"""
Acequia Intelligence — Autonomous Agricultural Water Allocation Simulator
=========================================================================
Single-file Streamlit application. Synthetic farm, live drought simulation,
four allocation strategies compared side-by-side, FAO-56-style demand model,
SciPy LP optimization, mass-balance validation, agent recommendations, a
human approval gate backed by local SQLite, and a LIVE FIELD CAMERA view.

Field camera asset:
    Save the smart-irrigation photo as  farm_scene.jpg  next to this file and
    it becomes the live camera feed (graded + overlaid with live telemetry).
    Until then, a fully live SVG recreation of the same scene is streamed.

Run:
    pip install -r requirements.txt
    streamlit run app.py

No API keys. No network calls. All data is synthetic and clearly labeled.
SIMULATION ONLY — nothing here operates real irrigation hardware.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import sqlite3
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from textwrap import dedent

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.optimize import linprog

st.set_page_config(page_title="Acequia · Water Allocation Intelligence",
                   page_icon="💧", layout="wide", initial_sidebar_state="expanded")

# ─────────────────────────────────────────────────────────────────────────────
# Palette & static domain model
# ─────────────────────────────────────────────────────────────────────────────
INK, MUTED = "#e9f5ec", "#9db8a6"
WATER, WATER2, CROP, SOIL, DANGER, AGENT, OK = (
    "#22d3ee", "#38bdf8", "#a3e635", "#f59e0b", "#ef4444", "#c084fc", "#34d399")
START_DATE = date(2026, 6, 1)
TICK = 0.85  # seconds per live tick

STRATS = [
    {"name": "LP Optimizer",       "color": WATER,   "desc": "Benefit-maximizing linear program (HiGHS) under supply, conveyance & tree-survival constraints."},
    {"name": "Economic Greedy",    "color": CROP,    "desc": "Fills fields in descending order of marginal $ per m³ until supply runs out."},
    {"name": "Proportional Share", "color": "#fbbf24", "desc": "Everyone rations by the same fraction of demand; leftover water reused least-served-first."},
    {"name": "Seniority Priority", "color": AGENT,   "desc": "Historic water-rights order (1962 decree): senior parcels fill first, juniors absorb the deficit."},
]
STRAT_NAMES = [s["name"] for s in STRATS]
STRAT_COLOR = {s["name"]: s["color"] for s in STRATS}

SOILS = {"Sandy loam": (0.22, 0.10), "Loam": (0.30, 0.14),
         "Clay loam": (0.36, 0.20), "Silt loam": (0.32, 0.16)}
METHOD_EFF = {"Drip": 0.92, "Sprinkler": 0.78, "Furrow": 0.62}

CROPS_DEFAULT = pd.DataFrame([
    ("Citrus",   0.70, 0.50, 0.80, 12500, 1.4, True),
    ("Alfalfa",  1.10, 0.55, 1.10,  2600, 1.6, False),
    ("Maize",    1.15, 0.50, 1.25,  3400, 1.0, False),
    ("Grapes",   0.85, 0.45, 0.85, 14000, 1.5, True),
    ("Tomato",   1.10, 0.40, 1.05,  9500, 0.8, False),
    ("Wheat",    0.90, 0.55, 1.00,  1900, 1.2, False),
    ("Lettuce",  0.95, 0.30, 0.90, 11000, 0.5, False),
    ("Cotton",   1.05, 0.60, 0.85,  3100, 1.1, False),
    ("Onion",    1.00, 0.30, 1.10,  8200, 0.6, False),
    ("Sorghum",  0.85, 0.55, 0.90,  1500, 1.0, False),
    ("Pasture",  0.95, 0.60, 0.80,  1200, 0.8, False),
], columns=["Crop", "Kc", "MAD", "Ky", "Value ($/ha)", "Root (m)", "Tree floor"])

# zone: 0=North Ridge (canal)  1=Valley Floor (river)  2=East Mesa (wells)
FIELDS = [
    dict(code="F01", name="North Terrace", crop="Citrus",  area=38, soil="Loam",       zone=0, method="Drip",      sen=1,
         poly=[(3.5, 6.7), (5.4, 6.7), (5.4, 8.7), (3.5, 8.8)]),
    dict(code="F02", name="Ridge Block A", crop="Alfalfa", area=52, soil="Clay loam",  zone=0, method="Sprinkler", sen=4,
         poly=[(5.6, 6.7), (7.7, 6.7), (7.7, 8.8), (5.6, 8.7)]),
    dict(code="F03", name="Ridge Block B", crop="Maize",   area=44, soil="Loam",       zone=0, method="Sprinkler", sen=6,
         poly=[(7.9, 6.7), (9.8, 6.7), (9.8, 8.7), (7.9, 8.8)]),
    dict(code="F04", name="Sun Mesa",      crop="Grapes",  area=29, soil="Sandy loam", zone=0, method="Drip",      sen=2,
         poly=[(10.0, 6.7), (11.7, 6.7), (11.7, 8.6), (10.0, 8.7)]),
    dict(code="F05", name="River Bend",    crop="Tomato",  area=33, soil="Silt loam",  zone=1, method="Drip",      sen=3,
         poly=[(0.7, 4.0), (2.6, 4.0), (2.6, 5.9), (0.7, 5.9)]),
    dict(code="F06", name="Mid Valley",    crop="Maize",   area=61, soil="Clay loam",  zone=1, method="Furrow",    sen=8,
         poly=[(2.8, 3.9), (5.0, 3.9), (5.0, 5.9), (2.8, 5.9)]),
    dict(code="F07", name="South Flat",    crop="Wheat",   area=57, soil="Loam",       zone=1, method="Sprinkler", sen=10,
         poly=[(0.7, 2.2), (2.9, 2.2), (2.9, 3.8), (0.7, 3.8)]),
    dict(code="F08", name="Delta Plot",    crop="Lettuce", area=22, soil="Silt loam",  zone=1, method="Drip",      sen=5,
         poly=[(3.1, 2.2), (4.6, 2.2), (4.6, 3.7), (3.1, 3.7)]),
    dict(code="F09", name="Old Channel",   crop="Cotton",  area=48, soil="Sandy loam", zone=1, method="Furrow",    sen=9,
         poly=[(5.2, 3.6), (7.4, 3.6), (7.4, 5.8), (5.2, 5.8)]),
    dict(code="F10", name="East Mesa A",   crop="Onion",   area=26, soil="Sandy loam", zone=2, method="Drip",      sen=7,
         poly=[(8.0, 4.6), (9.6, 4.6), (9.6, 6.2), (8.0, 6.2)]),
    dict(code="F11", name="East Mesa B",   crop="Sorghum", area=45, soil="Sandy loam", zone=2, method="Sprinkler", sen=11,
         poly=[(9.8, 4.4), (11.7, 4.4), (11.7, 6.2), (9.8, 6.2)]),
    dict(code="F12", name="Dry Bench",     crop="Pasture", area=40, soil="Loam",       zone=2, method="Furrow",    sen=12,
         poly=[(8.2, 1.6), (11.6, 1.6), (11.6, 4.2), (8.2, 4.2)]),
]
NF = len(FIELDS)
ZONES = [
    dict(name="North Ridge", cap=11000, window="02:00–04:00"),
    dict(name="Valley Floor", cap=13500, window="03:30–05:30"),
    dict(name="East Mesa", cap=8200, window="04:30–06:00"),
]
SOURCES = [
    dict(name="Mirador Reservoir", short="Reservoir", icon="🏞️", cost=0.12, color=WATER2, zones=(0, 1)),
    dict(name="Verde River Intake", short="River", icon="🌊", cost=0.10, color=WATER, zones=(1,)),
    dict(name="Well A", short="Well A", icon="⛲", cost=0.16, color="#2dd4bf", zones=(2,)),
    dict(name="Well B", short="Well B", icon="⛲", cost=0.18, color=AGENT, zones=(2,)),
    dict(name="Recycled Water", short="Recycled", icon="♻️", cost=0.06, color=CROP, zones=(0, 1)),
]
NS, NZ = len(SOURCES), len(ZONES)
COST = np.array([s["cost"] for s in SOURCES])
ZONE_SRC = [[s for s in range(NS) if z in SOURCES[s]["zones"]] for z in range(NZ)]
ZONE_SRC = [sorted(ss_, key=lambda s: COST[s]) for ss_ in ZONE_SRC]
ZF = np.array([f["zone"] for f in FIELDS])
AREA = np.array([f["area"] for f in FIELDS], float)
EFF = np.array([METHOD_EFF[f["method"]] for f in FIELDS])
SEN = np.array([f["sen"] for f in FIELDS])
RES_CAP, RES_DEAD, RES_START, RES_RELEASE = 520_000.0, 60_000.0, 420_000.0, 14_000.0
INFLOW_BASE, RIVER_BASE, ENV_FLOW = 9_800.0, 9_500.0, 1_500.0
WELL_A, WELL_B, RECYC, EVAP = 5_200.0, 4_400.0, 1_600.0, 800.0
RECOVERY_DAYS, MAX_DEPTH = 6.0, 14.0
BASE_ZCAP = np.array([z["cap"] for z in ZONES], float)
PRESETS = {"Normal season": (1.00, 0.0), "Moderate drought": (0.68, 10.0),
           "Severe drought": (0.40, 22.0), "Custom": None}
SCENE_FILES = ("farm_scene.jpg", "farm_scene.jpeg", "farm_scene.png",
               "assets/farm_scene.jpg", "smart_irrigation.jpg", "acequia_field.jpg")


@dataclass
class Config:
    scenario: str
    supply: float
    heat: float
    canal: float
    well_fail: bool
    fail_day: int
    urgency: float
    horizon: int
    seed: int


# ─────────────────────────────────────────────────────────────────────────────
# Styling
# ─────────────────────────────────────────────────────────────────────────────
CSS = """
<style>
:root{--bg:#0b120e;--surface:#13221a;--surface2:#182b21;--line:#24402f;
--ink:#e9f5ec;--muted:#9db8a6;--water:#22d3ee;--crop:#a3e635;--soil:#f59e0b;
--danger:#ef4444;--agent:#c084fc;--ok:#34d399;}
html,body,[class*="st-"]{font-family:"Segoe UI",system-ui,-apple-system,sans-serif;}
.stApp{background:
 radial-gradient(1100px 600px at 8% -5%, rgba(34,211,238,.10), transparent 60%),
 radial-gradient(900px 550px at 95% 10%, rgba(163,230,53,.07), transparent 60%),
 radial-gradient(1000px 700px at 50% 110%, rgba(245,158,11,.06), transparent 60%),
 linear-gradient(165deg,#0b120e 0%,#0d1712 45%,#0b1410 100%);
 background-attachment:fixed;color:var(--ink);}
[data-testid="stHeader"]{background:transparent;}
[data-testid="stToolbar"]{display:none;}
#MainMenu,footer{visibility:hidden;}
.block-container{padding-top:1.0rem;padding-bottom:3rem;max-width:1560px;}
::-webkit-scrollbar{width:10px;height:10px;}
::-webkit-scrollbar-track{background:#0f1a14;border-radius:8px;}
::-webkit-scrollbar-thumb{background:linear-gradient(180deg,#155e63,#134e4a);border-radius:8px;border:2px solid #0f1a14;}
::-webkit-scrollbar-thumb:hover{background:linear-gradient(180deg,#22d3ee,#a3e635);}
*{scrollbar-width:thin;scrollbar-color:#155e63 #0f1a14;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0e1a13,#0c1510);
 border-right:1px solid var(--line);min-width:335px;}
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3{color:var(--ink);}
[data-testid="stSidebar"] label p{color:var(--muted);font-size:.86rem;}
[data-testid="stSidebar"] hr{border-color:var(--line);}
.brandbar{display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap;
 padding:14px 20px;border:1px solid var(--line);border-radius:18px;
 background:linear-gradient(120deg,rgba(24,43,33,.92),rgba(14,26,19,.94));
 box-shadow:0 18px 50px rgba(0,0,0,.45), inset 0 1px 0 rgba(233,245,236,.05);margin-bottom:10px;}
.wordmark{font-size:1.55rem;font-weight:800;letter-spacing:.22em;
 background:linear-gradient(90deg,#22d3ee,#a3e635 60%,#f59e0b);
 -webkit-background-clip:text;background-clip:text;color:transparent;}
.brand-sub{color:var(--muted);font-size:.72rem;letter-spacing:.28em;text-transform:uppercase;}
.chip{display:inline-flex;align-items:center;gap:6px;padding:5px 12px;border-radius:999px;
 border:1px solid var(--line);background:rgba(19,34,26,.85);color:var(--ink);
 font-size:.78rem;font-weight:600;white-space:nowrap;}
.chip.dim{color:var(--muted);font-weight:500;}
.live-dot{width:9px;height:9px;border-radius:50%;background:#ef4444;display:inline-block;
 animation:pulse .8s ease-in-out infinite;}
@keyframes pulse{0%,100%{box-shadow:0 0 0 0 rgba(239,68,68,.55);}50%{box-shadow:0 0 0 6px rgba(239,68,68,0);}}
.ribbon{display:flex;gap:10px;flex-wrap:wrap;margin:2px 0 10px 0;}
.kpi-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:12px 0;}
.kpi-card{border:1px solid var(--line);border-radius:16px;padding:12px 14px;
 background:linear-gradient(160deg,rgba(24,43,33,.9),rgba(15,26,20,.94));
 border-top:2px solid var(--accent,#22d3ee);
 box-shadow:0 10px 28px rgba(0,0,0,.35);animation:fadeUp .55s both;}
.kpi-card:nth-child(2){animation-delay:.05s}.kpi-card:nth-child(3){animation-delay:.1s}
.kpi-card:nth-child(4){animation-delay:.15s}.kpi-card:nth-child(5){animation-delay:.2s}
.kpi-card:nth-child(6){animation-delay:.25s}
@keyframes fadeUp{from{opacity:0;transform:translateY(10px);}to{opacity:1;transform:none;}}
.kpi-top{display:flex;justify-content:space-between;align-items:center;}
.kpi-label{color:var(--muted);font-size:.68rem;letter-spacing:.16em;font-weight:700;}
.kpi-delta{font-size:.7rem;font-weight:700;}
.kpi-value{font-size:1.65rem;font-weight:800;font-variant-numeric:tabular-nums;margin:2px 0;}
.kpi-unit{font-size:.85rem;color:var(--muted);font-weight:600;margin-left:3px;}
.kpi-foot{display:flex;justify-content:space-between;align-items:center;gap:8px;}
.kpi-cap{color:var(--muted);font-size:.68rem;}
.section-head{margin:14px 0 6px 0;animation:fadeUp .4s both;}
.section-title{font-size:1.25rem;font-weight:800;letter-spacing:.02em;}
.section-sub{color:var(--muted);font-size:.85rem;margin-top:2px;}
.panel{border:1px solid var(--line);border-radius:16px;padding:14px 16px;
 background:linear-gradient(160deg,rgba(24,43,33,.85),rgba(15,26,20,.92));margin-bottom:12px;}
.meter{margin:8px 0;}
.meter-head{display:flex;justify-content:space-between;font-size:.78rem;color:var(--ink);}
.meter-val{color:var(--muted);font-variant-numeric:tabular-nums;}
.meter-track{height:7px;border-radius:6px;background:rgba(233,245,236,.08);margin-top:4px;overflow:hidden;}
.meter-fill{height:100%;border-radius:6px;transition:width .5s ease;}
.badge{display:inline-block;padding:2px 9px;border-radius:999px;font-size:.68rem;font-weight:700;letter-spacing:.05em;}
.feed-card{border:1px solid var(--line);border-left:4px solid var(--sev,#22d3ee);border-radius:12px;
 padding:10px 14px;margin-bottom:8px;background:rgba(19,34,26,.8);animation:fadeUp .35s both;}
.feed-title{font-weight:700;font-size:.9rem;}
.feed-detail{color:var(--muted);font-size:.8rem;margin-top:3px;}
.sep-grid{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:8px 0 14px 0;}
.sep-card{border-radius:14px;padding:12px 16px;border:1px solid var(--line);font-size:.82rem;}
.sep-card b{font-size:.9rem;}
.stButton>button{border-radius:12px;border:1px solid var(--line);background:rgba(24,43,33,.9);
 color:var(--ink);font-weight:600;transition:all .18s ease;}
.stButton>button:hover{border-color:var(--water);color:var(--water);transform:translateY(-1px);
 box-shadow:0 6px 18px rgba(34,211,238,.15);}
.stButton>button[kind="primary"],[data-testid="baseButton-primary"]{
 background:linear-gradient(90deg,#a3e635,#22d3ee)!important;color:#06210f!important;border:none!important;font-weight:800;}
.stDownloadButton>button{border-radius:12px;border:1px solid #155e63;background:rgba(21,94,99,.25);color:var(--water);font-weight:600;}
.stDownloadButton>button:hover{border-color:var(--water);box-shadow:0 6px 18px rgba(34,211,238,.18);}
[data-testid="stRadio"] [role="radiogroup"]{gap:8px;flex-wrap:wrap;}
[data-testid="stRadio"] [role="radiogroup"] label{background:rgba(19,34,26,.9);border:1px solid var(--line);
 border-radius:999px;padding:7px 16px;margin:0;transition:all .18s ease;}
[data-testid="stRadio"] [role="radiogroup"] label>div:first-child{display:none;}
[data-testid="stRadio"] [role="radiogroup"] label p{font-weight:700;font-size:.85rem;color:var(--muted);}
[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked){
 background:linear-gradient(90deg,#22d3ee,#a3e635);border-color:transparent;box-shadow:0 6px 20px rgba(34,211,238,.25);}
[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) p{color:#06210f;}
[data-testid="stRadio"] [role="radiogroup"] label:hover{border-color:var(--water);}
.stProgress>div>div>div{background:linear-gradient(90deg,#22d3ee,#a3e635);}
[data-baseweb="slider"] div[role="slider"]{background:var(--water)!important;box-shadow:0 0 10px rgba(34,211,238,.6);}
[data-testid="stExpander"]{border:1px solid var(--line);border-radius:14px;background:rgba(19,34,26,.6);}
[data-testid="stExpander"] summary p{color:var(--ink);font-weight:600;}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:12px;}
.stAlert{border-radius:14px;border:1px solid var(--line);}
[data-testid="stToast"]{background:#13221a;border:1px solid var(--line);color:var(--ink);}
.stTextInput input,.stNumberInput input{background:rgba(19,34,26,.9)!important;color:var(--ink)!important;
 border-color:var(--line)!important;border-radius:10px!important;}
[data-testid="stSidebar"] .stButton>button{width:100%;}
hr{border-color:var(--line);}
.small-note{color:var(--muted);font-size:.74rem;}
/* ── Field camera ── */
.st-key-cam_frame{position:relative;border-radius:20px;overflow:hidden;border:1px solid #24402f;
 box-shadow:0 24px 70px rgba(0,0,0,.55), inset 0 0 0 1px rgba(34,211,238,.12);background:#0a1410;}
.st-key-cam_frame [data-testid="stImage"] img,.st-key-cam_frame img,.st-key-cam_frame svg.scene{
 width:100%;display:block;transition:filter .6s ease,transform .6s ease;transform-origin:50% 55%;}
.st-key-cam_frame [data-testid="stMarkdownContainer"]{line-height:0;}
.cam-hud-top{position:absolute;top:0;left:0;right:0;display:flex;justify-content:space-between;gap:8px;
 flex-wrap:wrap;padding:12px 14px;pointer-events:none;line-height:1.4;
 background:linear-gradient(180deg,rgba(6,14,10,.72),transparent);}
.cam-hud-bottom{position:absolute;left:0;right:0;bottom:0;padding:12px 14px;pointer-events:none;line-height:1.35;
 background:linear-gradient(0deg,rgba(6,14,10,.82),transparent);}
.cam-cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px;}
.cam-card{background:rgba(11,18,14,.74);backdrop-filter:blur(8px);border:1px solid rgba(34,211,238,.28);
 border-radius:12px;padding:8px 11px;}
.cam-card .l{color:#9db8a6;font-size:.6rem;letter-spacing:.14em;font-weight:700;}
.cam-card .v{color:#e9f5ec;font-size:1.12rem;font-weight:800;font-variant-numeric:tabular-nums;}
.cam-card .s{font-size:.66rem;font-weight:700;}
.cam-chip{display:inline-flex;align-items:center;gap:6px;padding:4px 11px;border-radius:999px;
 background:rgba(6,14,10,.72);border:1px solid rgba(34,211,238,.35);color:#e9f5ec;
 font-size:.72rem;font-weight:700;backdrop-filter:blur(6px);}
.cam-scan{position:absolute;left:0;right:0;height:70px;pointer-events:none;
 background:linear-gradient(180deg,transparent,rgba(34,211,238,.14),transparent);}
.cam-tint{position:absolute;inset:0;pointer-events:none;}
.cam-corner{position:absolute;width:26px;height:26px;border:2px solid rgba(34,211,238,.75);pointer-events:none;}
.sig{display:inline-flex;align-items:flex-end;gap:2px;height:14px;}
.sig i{width:3px;background:#22d3ee;border-radius:1px;display:inline-block;}
.ticker{overflow:hidden;border:1px solid var(--line);border-radius:12px;background:rgba(19,34,26,.8);
 padding:8px 0;margin:10px 0;position:relative;}
.ticker::before,.ticker::after{content:"";position:absolute;top:0;bottom:0;width:60px;z-index:2;}
.ticker::before{left:0;background:linear-gradient(90deg,#0f1a14,transparent);}
.ticker::after{right:0;background:linear-gradient(-90deg,#0f1a14,transparent);}
.ticker-track{display:inline-flex;gap:34px;white-space:nowrap;will-change:transform;}
.ticker-item{color:var(--muted);font-size:.78rem;font-weight:600;}
.ticker-item b{color:var(--ink);}
.st-key-sidecam{border-radius:14px;overflow:hidden;border:1px solid var(--line);margin:6px 0 2px 0;}
.st-key-sidecam img,.st-key-sidecam svg{width:100%;display:block;}
@media (max-width:900px){.kpi-grid{grid-template-columns:repeat(2,1fr);}
 .sep-grid{grid-template-columns:1fr;}.wordmark{font-size:1.2rem;}
 .cam-hud-bottom{position:static;background:rgba(6,14,10,.9);}
 .cam-hud-top{position:static;background:rgba(6,14,10,.9);}}
</style>
"""

# ─────────────────────────────────────────────────────────────────────────────
# Small rendering helpers
# ─────────────────────────────────────────────────────────────────────────────

def html(block: str) -> None:
    st.markdown(dedent(block).strip(), unsafe_allow_html=True)


def hex_rgba(h: str, a: float) -> str:
    h = h.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{a})"


def stress_color(ks: float) -> str:
    stops = [(0.0, (239, 68, 68)), (0.5, (245, 158, 11)), (1.0, (63, 185, 80))]
    ks = float(np.clip(ks, 0, 1))
    for (a, ca), (b, cb) in zip(stops[:-1], stops[1:]):
        if ks <= b:
            t = (ks - a) / (b - a)
            rgb = tuple(int(ca[i] + (cb[i] - ca[i]) * t) for i in range(3))
            return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
    return "#3fb950"


def spark(vals, color: str, w: int = 118, h: int = 30) -> str:
    v = np.asarray(vals, float)[-14:]
    if v.size < 2:
        v = np.array([0.0, 0.0])
    lo, hi = float(v.min()), float(v.max())
    rng = (hi - lo) or 1.0
    pts = " ".join(f"{i / (len(v) - 1) * w:.1f},{h - 3 - (x - lo) / rng * (h - 6):.1f}"
                   for i, x in enumerate(v))
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            f'<polygon points="0,{h} {pts} {w},{h}" fill="{color}" opacity="0.13"/>'
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round"/></svg>')


def ring(pct: float, color: str, size: int = 46) -> str:
    r = 18
    c = 2 * math.pi * r
    off = c * (1 - float(np.clip(pct, 0, 1)))
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 46 46">'
            f'<circle cx="23" cy="23" r="{r}" fill="none" stroke="rgba(233,245,236,.12)" stroke-width="5"/>'
            f'<circle cx="23" cy="23" r="{r}" fill="none" stroke="{color}" stroke-width="5" stroke-linecap="round" '
            f'stroke-dasharray="{c:.1f}" stroke-dashoffset="{off:.1f}" transform="rotate(-90 23 23)"/></svg>')


def kpi(label: str, value: str, unit: str, accent: str, delta: str, foot: str, cap: str) -> str:
    return (f'<div class="kpi-card" style="--accent:{accent}">'
            f'<div class="kpi-top"><span class="kpi-label">{label}</span><span class="kpi-delta">{delta}</span></div>'
            f'<div class="kpi-value">{value}<span class="kpi-unit">{unit}</span></div>'
            f'<div class="kpi-foot">{foot}<span class="kpi-cap">{cap}</span></div></div>')


def meter(label: str, used: float, cap: float, color: str, badge: str = "") -> str:
    pct = float(np.clip(used / max(cap, 1e-9), 0, 1)) * 100
    return (f'<div class="meter"><div class="meter-head"><span>{label} {badge}</span>'
            f'<span class="meter-val">{used:,.0f} / {cap:,.0f} m³</span></div>'
            f'<div class="meter-track"><div class="meter-fill" style="width:{pct:.0f}%;background:{color}"></div></div></div>')


def section_title(icon: str, title: str, sub: str) -> None:
    html(f'<div class="section-head"><div class="section-title">{icon} {title}</div>'
         f'<div class="section-sub">{sub}</div></div>')


def separation_banner() -> None:
    html("""
    <div class="sep-grid">
      <div class="sep-card" style="border-left:4px solid #22d3ee;background:rgba(34,211,238,.06)">
        <b>🧪 SIMULATED DEMAND — active</b><br>
        All crop water requirements are <b>model estimates</b> (FAO-56 style ETc·Ks soil-water balance)
        driven by <b>synthetic telemetry</b>: weather, soil moisture and source flows generated from a fixed seed.
      </div>
      <div class="sep-card" style="border-left:4px solid #f59e0b;background:rgba(245,158,11,.06)">
        <b>📏 MEASURED IRRIGATION REQUIREMENT — not connected</b><br>
        No calibrated soil probes, flow meters or agronomist-verified crop coefficients are attached.
        Real deployment requires field measurement, sensor validation and <b>human approval before any operation</b>.
      </div>
    </div>""")


def theme(fig: go.Figure, height: int = 380, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(16,26,20,.55)",
        font=dict(family="Segoe UI, sans-serif", color=INK, size=12),
        margin=dict(l=10, r=10, t=34, b=10), showlegend=legend,
        legend=dict(orientation="h", y=1.12, x=0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#13221a", bordercolor="#24402f", font=dict(color=INK)))
    fig.update_xaxes(gridcolor="rgba(163,230,53,.08)", zerolinecolor="rgba(233,245,236,.15)")
    fig.update_yaxes(gridcolor="rgba(163,230,53,.08)", zerolinecolor="rgba(233,245,236,.15)")
    return fig


PLOT_CFG = {"displayModeBar": False, "responsive": True}
STRESS_SCALE = [[0, "#ef4444"], [0.5, "#f59e0b"], [1, "#3fb950"]]

# ─────────────────────────────────────────────────────────────────────────────
# Field camera asset + live scene
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource
def field_scene() -> dict:
    """Load the smart-irrigation photo if the user saved it beside app.py."""
    for name in SCENE_FILES:
        p = Path(name)
        if p.exists():
            try:
                return {"bytes": p.read_bytes(), "kind": "photo", "source": f"local photo · {name}"}
            except OSError:
                continue
    return {"bytes": None, "kind": "schematic", "source": "live SVG recreation (offline)"}


def scene_grade(cfg: Config, run: dict, d: int, mode: str):
    """CSS grade tied to the live scenario; returns (filter, tint, label)."""
    if mode == "Auto (scenario-linked)":
        drought = float(np.clip((0.85 - cfg.supply) / 0.55, 0, 1))
        rain = float(run["weather"].rain[d]) > 0.5
        sep = 0.45 * drought
        sat = 1 + 0.35 * drought - (0.25 if rain else 0)
        hue = -14 * drought + (12 if rain else 0)
        bri = 1 - 0.10 * drought + 0.02 * cfg.heat / 35
        con = 1 + 0.08 * drought
        filt = (f"sepia({sep:.2f}) saturate({sat:.2f}) hue-rotate({hue:.0f}deg) "
                f"brightness({bri:.2f}) contrast({con:.2f})")
        label = "Drought grade" if drought > 0.35 else ("Rain-washed" if rain else "Daylight")
        tint = "rgba(245,158,11,.07)" if drought > 0.35 else ("rgba(56,189,248,.08)" if rain else "transparent")
        return filt, tint, label
    if mode == "Drought":
        return "sepia(.5) saturate(1.4) hue-rotate(-16deg) brightness(.92) contrast(1.1)", "rgba(245,158,11,.10)", "Drought"
    if mode == "Night ops":
        return "brightness(.42) contrast(1.15) saturate(.55)", "rgba(12,24,48,.45)", "Night ops"
    if mode == "Thermal stress":
        return "grayscale(1) sepia(1) saturate(4) hue-rotate(-35deg) contrast(1.2) brightness(1.05)", "rgba(239,68,68,.10)", "Thermal"
    return "none", "transparent", "Daylight"


def scene_svg(v: dict, clock: float) -> str:
    """Live SVG recreation of the smart-irrigation scene; motion is tick-driven
    so the feed freezes exactly when the simulation is paused."""
    ph = clock * 2 * math.pi * 0.8
    spray = [0.45 + 0.4 * abs(math.sin(ph + i * 1.1)) for i in range(4)]
    wifi = 0.35 + 0.6 * abs(math.sin(ph * 0.7))
    cloud_x = (clock * 7) % 160
    rows, leaves = [], []
    for i in range(7):
        x0b, x1b = -150 + i * 260, 40 + i * 260
        x0h, x1h = 690 + i * 22, 706 + i * 22
        rows.append(f'<polygon points="{x0b},1000 {x1b},1000 {x1h},565 {x0h},565" fill="url(#crop)"/>')
        rows.append(f'<polygon points="{x1b},1000 {x1b+26},1000 {x1h+3},565 {x1h},565" fill="#2c1f14"/>')
        for t in (0.18, 0.38, 0.6, 0.82):
            y = 1000 - t * 435
            xb = x0b + (x0h - x0b) * t + 60 * (1 - t)
            s = 26 * (1 - t) + 6
            leaves.append(f'<ellipse cx="{xb:.0f}" cy="{y:.0f}" rx="{s:.0f}" ry="{s*0.62:.0f}" fill="#3f9d4f"/>')
            leaves.append(f'<ellipse cx="{xb+s*0.8:.0f}" cy="{y-s*0.3:.0f}" rx="{s*0.7:.0f}" ry="{s*0.45:.0f}" fill="#57c268"/>')
    sprinklers = []
    for i, (sx, sy, sc) in enumerate([(560, 850, 1.0), (700, 760, 0.8), (820, 690, 0.62), (920, 635, 0.5)]):
        o = spray[i]
        sprinklers.append(f"""
        <g>
          <rect x="{sx-5*sc:.0f}" y="{sy-70*sc:.0f}" width="{10*sc:.0f}" height="{70*sc:.0f}" rx="3" fill="#1d7fd6"/>
          <rect x="{sx-7*sc:.0f}" y="{sy-78*sc:.0f}" width="{14*sc:.0f}" height="{10*sc:.0f}" rx="3" fill="#0d3a63"/>
          <path d="M{sx},{sy-76*sc:.0f} q{-90*sc:.0f},{-95*sc:.0f} {-185*sc:.0f},{-25*sc:.0f}" fill="none" stroke="rgba(255,255,255,{o:.2f})" stroke-width="{4*sc:.1f}" stroke-linecap="round"/>
          <path d="M{sx},{sy-76*sc:.0f} q{90*sc:.0f},{-95*sc:.0f} {185*sc:.0f},{-25*sc:.0f}" fill="none" stroke="rgba(220,245,255,{o*0.9:.2f})" stroke-width="{4*sc:.1f}" stroke-linecap="round"/>
          <path d="M{sx},{sy-76*sc:.0f} q{-45*sc:.0f},{-120*sc:.0f} {-110*sc:.0f},{-70*sc:.0f}" fill="none" stroke="rgba(34,211,238,{o*0.7:.2f})" stroke-width="{2.5*sc:.1f}"/>
          <path d="M{sx},{sy-76*sc:.0f} q{45*sc:.0f},{-120*sc:.0f} {110*sc:.0f},{-70*sc:.0f}" fill="none" stroke="rgba(34,211,238,{o*0.7:.2f})" stroke-width="{2.5*sc:.1f}"/>
          <circle cx="{sx-150*sc:.0f}" cy="{sy-100*sc:.0f}" r="{3*sc:.1f}" fill="rgba(255,255,255,{o:.2f})"/>
          <circle cx="{sx+150*sc:.0f}" cy="{sy-100*sc:.0f}" r="{3*sc:.1f}" fill="rgba(255,255,255,{o:.2f})"/>
        </g>""")
    panel_grid = "".join(f'<line x1="{75+i*52}" y1="{128-i*8.4}" x2="{118+i*52}" y2="{262-i*8.4}" stroke="#9fc4e8" stroke-width="1.4" opacity=".55"/>' for i in range(7))
    panel_grid += "".join(f'<line x1="{78+j*14}" y1="{128+j*44}" x2="{442+j*10}" y2="{70+j*44}" stroke="#9fc4e8" stroke-width="1.2" opacity=".45"/>' for j in range(3))
    icons = []
    icon_defs = [
        ("SOIL MOISTURE", v["moist"], '<path d="M0,-17 C0,-17 -13,3 -13,11 a13,13 0 0 0 26 0 C13,3 0,-17 0,-17Z" fill="none" stroke="#fff" stroke-width="3"/>'),
        ("TEMPERATURE", v["temp"], '<rect x="-4" y="-19" width="8" height="26" rx="4" fill="none" stroke="#fff" stroke-width="3"/><circle cx="0" cy="13" r="8" fill="#fff"/>'),
        ("WEATHER FORECAST", v["et0"], '<circle cx="9" cy="-9" r="8" fill="#fff"/><path d="M-16,8 a9,9 0 0 1 9,-9 a11,11 0 0 1 21,3 a7,7 0 0 1 -1,14 h-27 a8,8 0 0 1 -2,-8Z" fill="#fff"/>'),
        ("CROP STATUS", v["ks"], '<path d="M0,18 V-2 M0,2 C0,-8 -8,-12 -16,-12 C-16,-2 -8,2 0,2 M0,-2 C0,-12 8,-16 16,-16 C16,-6 8,-2 0,-2" fill="none" stroke="#fff" stroke-width="3"/>'),
        ("WATER USAGE", v["use"], '<path d="M0,-17 C0,-17 -13,3 -13,11 a13,13 0 0 0 26 0 C13,3 0,-17 0,-17Z" fill="#fff"/>'),
    ]
    for i, (lab, val, glyph) in enumerate(icon_defs):
        x = 520 + i * 178
        big = ' r="56"' if i == 2 else ' r="48"'
        icons.append(f"""
        <g transform="translate({x},128)">
          <circle cx="0" cy="0"{big} fill="rgba(255,255,255,.10)" stroke="#fff" stroke-width="2.4"/>
          <g transform="scale({'1.15' if i == 2 else '1'})">{glyph}</g>
          <text x="0" y="{78 if i == 2 else 70}" text-anchor="middle" fill="#fff" font-size="15" font-weight="700" letter-spacing="1">{lab}</text>
          <text x="0" y="{98 if i == 2 else 90}" text-anchor="middle" fill="#dff6ff" font-size="15" font-weight="600">{val}</text>
          <path d="M0,{104 if i == 2 else 96} L0,150 L{880-x},210" fill="none" stroke="rgba(255,255,255,.8)" stroke-width="2" stroke-dasharray="2 7"/>
        </g>""")
    status_col = v["status_color"]
    return f"""
<svg class="scene" viewBox="0 0 1500 1000" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Live smart irrigation field scene">
  <defs>
    <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#2f8fe0"/><stop offset=".55" stop-color="#7ec4f2"/><stop offset="1" stop-color="#d8f0fd"/>
    </linearGradient>
    <linearGradient id="soil" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#6b4a2c"/><stop offset="1" stop-color="#33220f"/>
    </linearGradient>
    <linearGradient id="crop" x1="0" y1="1" x2="0" y2="0">
      <stop offset="0" stop-color="#2f7a3c"/><stop offset="1" stop-color="#79c96f"/>
    </linearGradient>
    <linearGradient id="panel" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#12365e"/><stop offset="1" stop-color="#1d5c96"/>
    </linearGradient>
    <radialGradient id="sun" cx=".5" cy=".5" r=".5">
      <stop offset="0" stop-color="rgba(255,250,220,.95)"/><stop offset="1" stop-color="rgba(255,250,220,0)"/>
    </radialGradient>
  </defs>
  <rect width="1500" height="570" fill="url(#sky)"/>
  <circle cx="1230" cy="120" r="150" fill="url(#sun)"/>
  <g fill="rgba(255,255,255,.85)">
    <ellipse cx="{180+cloud_x:.0f}" cy="120" rx="90" ry="26"/><ellipse cx="{250+cloud_x:.0f}" cy="105" rx="60" ry="20"/>
    <ellipse cx="{1050-cloud_x:.0f}" cy="70" rx="80" ry="22"/><ellipse cx="{1320+cloud_x*0.4:.0f}" cy="230" rx="70" ry="18"/>
  </g>
  <path d="M0,470 L260,360 L470,455 L720,340 L980,460 L1230,370 L1500,465 L1500,570 L0,570 Z" fill="#5f8fb4" opacity=".75"/>
  <path d="M0,505 L200,430 L430,505 L700,420 L950,505 L1200,440 L1500,510 L1500,570 L0,570 Z" fill="#3f6f92" opacity=".8"/>
  <rect y="540" width="1500" height="40" fill="#2f6b3a"/>
  <g fill="#245229">{''.join(f'<ellipse cx="{x}" cy="548" rx="34" ry="18"/>' for x in range(30, 1500, 95))}</g>
  <rect y="565" width="1500" height="435" fill="url(#soil)"/>
  {''.join(rows)}
  {''.join(leaves)}
  <path d="M540,1000 L905,570" stroke="#101820" stroke-width="7" opacity=".8"/>
  {''.join(sprinklers)}
  <g>
    <rect x="212" y="255" width="26" height="600" rx="6" fill="#8a949c"/>
    <rect x="206" y="250" width="38" height="14" rx="4" fill="#6d777f"/>
    <polygon points="60,120 440,58 478,205 96,272" fill="url(#panel)" stroke="#dfe8ee" stroke-width="7"/>
    {panel_grid}
    <rect x="148" y="430" width="185" height="158" rx="12" fill="#f2f5f4" stroke="#c8d2d0" stroke-width="3"/>
    <rect x="163" y="446" width="155" height="126" rx="8" fill="#ffffff"/>
    <path d="M240,470 c0,-14 10,-20 22,-20 c0,14 -10,20 -22,20 M240,470 c0,-10 -8,-15 -17,-15 c0,10 8,15 17,15 M240,470 v10" fill="none" stroke="#2e8b46" stroke-width="3.4"/>
    <text x="240" y="505" text-anchor="middle" fill="#1f7a38" font-size="19" font-weight="800">ACEQUIA</text>
    <text x="240" y="527" text-anchor="middle" fill="#1f7a38" font-size="16" font-weight="800">WATER</text>
    <text x="240" y="549" text-anchor="middle" fill="#1f7a38" font-size="16" font-weight="800">INTELLIGENCE</text>
    <line x1="322" y1="430" x2="322" y2="330" stroke="#20262b" stroke-width="5"/>
    <circle cx="322" cy="326" r="5" fill="#20262b"/>
    <path d="M180,588 q-30,120 -60,220 M225,588 q-10,130 -30,230 M270,588 q20,120 10,225" fill="none" stroke="#14181c" stroke-width="6"/>
  </g>
  <g>
    <rect x="404" y="792" width="46" height="52" rx="8" fill="#f2f5f4" stroke="#c8d2d0" stroke-width="2.5"/>
    <rect x="418" y="742" width="12" height="52" rx="4" fill="#20262b"/>
    <path d="M406,844 l-6,52 M427,844 l0,56 M448,844 l6,50" stroke="#3a4148" stroke-width="6"/>
    <g stroke="#fff" fill="none" stroke-width="3.4" opacity="{wifi:.2f}">
      <path d="M410,724 a20,20 0 0 1 34,0"/><path d="M403,712 a30,30 0 0 1 48,0"/><path d="M396,700 a40,40 0 0 1 62,0"/>
    </g>
    <circle cx="427" cy="730" r="4" fill="#fff" opacity="{wifi:.2f}"/>
  </g>
  <g transform="translate(880,330)" opacity="{wifi:.2f}">
    <path d="M-26,0 a36,36 0 0 1 52,0 M-17,12 a24,24 0 0 1 34,0 M-8,24 a12,12 0 0 1 16,0" fill="none" stroke="#fff" stroke-width="4"/>
    <circle cx="0" cy="36" r="5" fill="#fff"/>
  </g>
  {''.join(icons)}
  <g transform="translate(1085,330) rotate(3)">
    <ellipse cx="150" cy="620" rx="170" ry="26" fill="rgba(0,0,0,.35)"/>
    <rect x="0" y="0" width="300" height="610" rx="38" fill="#101418" stroke="#2c343c" stroke-width="4"/>
    <rect x="12" y="14" width="276" height="582" rx="26" fill="#f4f7f5"/>
    <rect x="12" y="14" width="276" height="64" rx="26" fill="#1f6b35"/>
    <rect x="12" y="52" width="276" height="26" fill="#1f6b35"/>
    <text x="150" y="55" text-anchor="middle" fill="#fff" font-size="17" font-weight="800" letter-spacing="1">ACEQUIA IRRIGATION</text>
    <text x="34" y="52" fill="#fff" font-size="18">≡</text><text x="262" y="52" fill="#fff" font-size="16">🔔</text>
    <g font-family="Segoe UI, sans-serif">
      <rect x="24" y="94" width="122" height="112" rx="12" fill="#fff" stroke="#e2e8e4"/>
      <text x="36" y="118" fill="#5a6b60" font-size="11" font-weight="700">SOIL MOISTURE</text>
      <text x="36" y="156" fill="#173226" font-size="26" font-weight="800">{v["moist"]}</text>
      <text x="36" y="182" fill="{v["moist_col"]}" font-size="13" font-weight="700">{v["moist_state"]}</text>
      <rect x="154" y="94" width="122" height="112" rx="12" fill="#fff" stroke="#e2e8e4"/>
      <text x="166" y="118" fill="#5a6b60" font-size="11" font-weight="700">TEMPERATURE</text>
      <text x="166" y="156" fill="#173226" font-size="26" font-weight="800">{v["temp"]}</text>
      <text x="166" y="182" fill="{v["temp_col"]}" font-size="13" font-weight="700">{v["temp_state"]}</text>
      <rect x="24" y="216" width="122" height="112" rx="12" fill="#fff" stroke="#e2e8e4"/>
      <text x="36" y="240" fill="#5a6b60" font-size="11" font-weight="700">WEATHER</text>
      <text x="36" y="278" fill="#173226" font-size="22" font-weight="800">{v["et0"]}</text>
      <text x="36" y="304" fill="#5a6b60" font-size="12" font-weight="600">{v["weather_note"]}</text>
      <rect x="154" y="216" width="122" height="112" rx="12" fill="#fff" stroke="#e2e8e4"/>
      <text x="166" y="240" fill="#5a6b60" font-size="11" font-weight="700">WATER USAGE</text>
      <text x="166" y="278" fill="#173226" font-size="22" font-weight="800">{v["use"]}</text>
      <text x="166" y="304" fill="#5a6b60" font-size="12" font-weight="600">today · allocated</text>
      <rect x="24" y="338" width="252" height="130" rx="12" fill="#fff" stroke="#e2e8e4"/>
      <text x="36" y="362" fill="#5a6b60" font-size="11" font-weight="700">IRRIGATION STATUS</text>
      <circle cx="46" cy="392" r="12" fill="{status_col}"/>
      <text x="46" y="397" text-anchor="middle" fill="#fff" font-size="13" font-weight="800">{v["status_icon"]}</text>
      <text x="66" y="398" fill="#173226" font-size="16" font-weight="800">{v["status"]}</text>
      <text x="36" y="428" fill="#5a6b60" font-size="12" font-weight="600">Next irrigation</text>
      <text x="36" y="448" fill="#173226" font-size="14" font-weight="700">{v["window"]}</text>
      <rect x="24" y="486" width="252" height="52" rx="12" fill="#2e8b46"/>
      <text x="150" y="518" text-anchor="middle" fill="#fff" font-size="15" font-weight="800" letter-spacing="1">MANUAL IRRIGATION</text>
      <text x="150" y="566" text-anchor="middle" fill="#8a978e" font-size="10" font-weight="600">SIMULATED FEED · HUMAN APPROVAL REQUIRED</text>
    </g>
  </g>
</svg>"""


def field_status(run, d, f, active, fp):
    A = run["strats"][active]
    auto_key = (fp, active, d, FIELDS[f]["code"])
    man_key = (fp, "MANUAL", d, FIELDS[f]["code"])
    dec_a = st.session_state.decisions.get(auto_key)
    dec_m = st.session_state.decisions.get(man_key)
    window = f"Tonight {ZONES[ZF[f]]['window']}"
    if (dec_a and dec_a["decision"] == "APPROVED") or (dec_m and dec_m["decision"] == "APPROVED"):
        return "System Active", OK, "✓", window
    has_manual = any(m["fp"] == fp and m["day"] == d and m["f"] == f for m in st.session_state.manual_orders)
    if has_manual and not (dec_m and dec_m["decision"] == "REJECTED"):
        return "Awaiting approval", SOIL, "…", "On human approval"
    if float(A["alloc"][f, d]) > 50:
        if st.session_state.sb_autonomy.startswith("Supervised"):
            return "Awaiting approval", SOIL, "…", window
        return "Plan staged (advisory)", WATER, "≡", window
    return "Deficit mode", DANGER, "!", "No water today"


def render_fieldcam(run, d, active):
    cfg, fp, A, w = run["cfg"], run["fp"], run["strats"][active], run["weather"]
    scene = field_scene()
    section_title("🎥", "Live Field Camera",
                  "The district's solar-powered smart-irrigation node, streamed with live synthetic telemetry. "
                  "The feed is graded by the active scenario and <b>freezes exactly when you pause the simulation</b>. "
                  "Save the photo as <code>farm_scene.jpg</code> beside app.py to use it as the camera feed.")
    c1, c2, c3, c4, c5 = st.columns([2, 2.2, 1.6, 1.2, 1.2])
    code = c1.selectbox("📷 Camera target field", [f["code"] for f in FIELDS], key="cam_field")
    grade = c2.selectbox("🎨 Color grade", ["Auto (scenario-linked)", "Daylight", "Drought", "Night ops", "Thermal stress"], key="cam_grade")
    zoom = c3.slider("🔍 Zoom", 1.0, 1.8, step=0.05, key="cam_zoom")
    hud_on = c4.toggle("Telemetry HUD", key="cam_hud")
    scan_on = c5.toggle("Scan sweep", key="cam_scan")
    f = next(j for j, fld in enumerate(FIELDS) if fld["code"] == code)
    fld = FIELDS[f]
    fc, wp = SOILS[fld["soil"]]
    moist = (wp + (fc - wp) * (1 - float(A["dr"][f, d]) / run["taw"][f])) * 100
    ks = float(A["ks"][f, d])
    moist_state = "Optimal" if float(A["dr"][f, d]) <= run["raw"][f] else ("Low" if ks >= 0.5 else "Critical")
    moist_col = OK if moist_state == "Optimal" else (SOIL if moist_state == "Low" else DANGER)
    temp = float(w.tmax[d]); et0 = float(w.et0[d])
    temp_state = "Heatwave" if cfg.heat > 0 and 8 <= d + 1 <= 21 else "Normal"
    status, scol, sicon, window = field_status(run, d, f, active, fp)
    use = float(A["alloc"][f, d])
    vals = dict(moist=f"{moist:.1f}%", temp=f"{temp:.0f}°C", et0=f"ET₀ {et0:.1f}",
                ks=f"Ks {ks:.2f}", use=f"{use:,.0f} m³",
                moist_col=moist_col, moist_state=moist_state,
                temp_col=DANGER if temp_state == "Heatwave" else OK, temp_state=temp_state,
                weather_note=f"+{cfg.heat:.0f}% heat" if cfg.heat else "seasonal",
                status=status, status_color=scol, status_icon=sicon, window=window)
    filt, tint, grade_label = scene_grade(cfg, run, d, grade)
    paused = not st.session_state.playing
    complete = st.session_state.clock >= cfg.horizon
    if paused and not complete:
        filt += " grayscale(.35) brightness(.88)"
    clock = st.session_state.clock
    scan_top = (clock * 31) % 100
    sig_h = [4 + int(3 * abs(math.sin(clock * 2 + i))) + i * 2 for i in range(4)]
    sig = "".join(f'<i style="height:{h}px"></i>' for h in sig_h)
    feed_badge = ('<span class="cam-chip" style="border-color:#a3e635;color:#a3e635">🏁 SEASON COMPLETE</span>' if complete else
                  '<span class="cam-chip" style="border-color:#f59e0b;color:#f59e0b">⏸ FEED PAUSED</span>' if paused else
                  '<span class="cam-chip"><span class="live-dot"></span> LIVE · 1.2 fps</span>')
    day_date = (START_DATE + timedelta(days=d)).strftime("%b %d")
    st.markdown(
        f"<style>.st-key-cam_frame img,.st-key-cam_frame svg.scene{{filter:{filt};transform:scale({zoom:.2f});}}</style>",
        unsafe_allow_html=True)
    with st.container(key="cam_frame"):
        if scene["kind"] == "photo":
            st.image(scene["bytes"], use_container_width=True)
        else:
            html(scene_svg(vals, clock))
        top = (f'<div class="cam-hud-top"><div style="display:flex;gap:8px;flex-wrap:wrap">'
               f'{feed_badge}<span class="cam-chip">CAM-07 · {code} {fld["name"]}</span>'
               f'<span class="cam-chip">Day {d+1} · {day_date} · {ZONES[ZF[f]]["name"]}</span></div>'
               f'<div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">'
               f'<span class="cam-chip"><span class="sig">{sig}</span> LoRa link</span>'
               f'<span class="cam-chip" style="color:#9db8a6">🧪 SYNTHETIC FEED · {grade_label}</span></div></div>')
        cards = ""
        if hud_on:
            cards = (f'<div class="cam-hud-bottom"><div class="cam-cards">'
                     f'<div class="cam-card"><div class="l">SOIL MOISTURE</div><div class="v">{moist:.1f}%</div>'
                     f'<div class="s" style="color:{moist_col}">{moist_state} · vol.</div></div>'
                     f'<div class="cam-card"><div class="l">TEMPERATURE</div><div class="v">{temp:.0f}°C</div>'
                     f'<div class="s" style="color:{vals["temp_col"]}">{temp_state}</div></div>'
                     f'<div class="cam-card"><div class="l">WEATHER / ET₀</div><div class="v">{et0:.1f} mm</div>'
                     f'<div class="s" style="color:#9db8a6">rain {float(w.rain[d]):.1f} mm today</div></div>'
                     f'<div class="cam-card"><div class="l">WATER USAGE</div><div class="v">{use:,.0f} m³</div>'
                     f'<div class="s" style="color:#9db8a6">≈ {use*1000:,.0f} L · {fld["method"]}</div></div>'
                     f'<div class="cam-card"><div class="l">IRRIGATION STATUS</div>'
                     f'<div class="v" style="color:{scol};font-size:.95rem">{sicon} {status}</div>'
                     f'<div class="s" style="color:#9db8a6">{window}</div></div>'
                     f'</div></div>')
        scan = f'<div class="cam-scan" style="top:{scan_top:.0f}%"></div>' if scan_on else ""
        tint_div = f'<div class="cam-tint" style="background:{tint}"></div>' if tint != "transparent" else ""
        corners = ('<span class="cam-corner" style="top:10px;left:10px;border-right:none;border-bottom:none"></span>'
                   '<span class="cam-corner" style="top:10px;right:10px;border-left:none;border-bottom:none"></span>'
                   '<span class="cam-corner" style="bottom:10px;left:10px;border-right:none;border-top:none"></span>'
                   '<span class="cam-corner" style="bottom:10px;right:10px;border-left:none;border-top:none"></span>')
        html(top + tint_div + scan + corners + cards)
    st.caption(f"Feed source: {scene['source']} · grade: {grade_label} · the phone, sensors and sprinklers above mirror the live model state.")
    evs = [e for e in run["events"][active] if e["day"] <= d][-6:]
    items = "".join(f'<span class="ticker-item">Day {e["day"]+1} · <b>{e["title"]}</b> — {e["detail"]}</span>' for e in evs) or \
        '<span class="ticker-item"><b>Telemetry link established</b> — awaiting events</span>'
    shift = (clock * 2.2) % 50
    html(f'<div class="ticker"><div class="ticker-track" style="transform:translateX(-{shift:.1f}%)">{items}{items}</div></div>')
    m1, m2, m3 = st.columns([2, 2, 2.4])
    vol = m1.slider("📲 Manual irrigation volume (m³)", 100, 3000, step=50, key="man_vol")
    req = m2.button("📲 Request manual irrigation", type="primary", key="man_req", use_container_width=True)
    jump = m3.button("🤖 Open approval queue →", key="man_jump", use_container_width=True)
    if req:
        dup = any(m["fp"] == fp and m["day"] == d and m["f"] == f and
                  not st.session_state.decisions.get((fp, "MANUAL", d, code)) for m in st.session_state.manual_orders)
        if dup:
            st.toast("A manual request for this field/day is already awaiting approval", icon="⏳")
        else:
            st.session_state.manual_orders.append(dict(
                fp=fp, day=d, f=f, vol=float(vol),
                oid=f"MAN-{fp[:6].upper()}-{d+1:02d}-{code}", ts=datetime.now().isoformat()))
            st.toast(f"Manual order staged for {code} — a human must approve it in 🤖 Agent & Approvals", icon="📲")
            st.rerun(scope="fragment")
    if jump:
        st.session_state.nav = "🤖 Agent & Approvals"
        st.rerun(scope="fragment")
    t1, t2 = st.columns([7, 5], gap="medium")
    with t1:
        st.plotly_chart(fig_field_daily(run, d, f, active), use_container_width=True, config=PLOT_CFG, key="cam_field_fig")
    with t2:
        tdf = pd.DataFrame({
            "Day": np.arange(1, d + 2),
            "Moisture % vol": (wp + (fc - wp) * (1 - A["dr"][f, :d + 1] / run["taw"][f])) * 100,
            "Tmax °C": w.tmax[:d + 1].values, "ET₀ mm": w.et0[:d + 1].values,
            "Allocated m³": A["alloc"][f, :d + 1], "Ks": A["ks"][f, :d + 1]})
        st.dataframe(tdf.round(2), use_container_width=True, hide_index=True, height=300, key="cam_log")
        d1, d2 = st.columns(2)
        d1.download_button("⬇ Sensor snapshot (CSV)", tdf.round(3).to_csv(index=False),
                           file_name=f"fieldcam_{code}_day{d+1}.csv", mime="text/csv", key="cam_csv")
        if scene["kind"] == "photo":
            mime = "image/png" if scene["bytes"][:8].startswith(b"\x89PNG") else "image/jpeg"
            d2.download_button("⬇ Camera frame (image)", scene["bytes"],
                               file_name="farm_scene.jpg", mime=mime, key="cam_img_dl")
        else:
            d2.download_button("⬇ Camera frame (SVG)", scene_svg(vals, clock),
                               file_name=f"fieldcam_{code}_day{d+1}.svg", mime="image/svg+xml", key="cam_svg_dl")

# ─────────────────────────────────────────────────────────────────────────────
# Persistence — local SQLite audit trail
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource
def db() -> sqlite3.Connection:
    conn = sqlite3.connect("acequia_audit.db", check_same_thread=False)
    conn.execute("""CREATE TABLE IF NOT EXISTS approvals(
        id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, run_id TEXT, sim_day INTEGER,
        strategy TEXT, order_id TEXT, field TEXT, volume_m3 REAL, decision TEXT, note TEXT, actor TEXT)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS runs(
        run_id TEXT PRIMARY KEY, ts TEXT, seed INTEGER, scenario TEXT, horizon INTEGER, config_json TEXT)""")
    conn.commit()
    return conn


def db_log_run(run_id: str, cfg: Config) -> None:
    conn = db()
    conn.execute("INSERT OR IGNORE INTO runs VALUES(?,?,?,?,?,?)",
                 (run_id, datetime.now().isoformat(timespec="seconds"), cfg.seed,
                  cfg.scenario, cfg.horizon, json.dumps(asdict(cfg))))
    conn.commit()


def db_log_decision(run_id: str, day: int, strategy: str, order_id: str, field: str,
                    volume: float, decision: str, note: str) -> None:
    conn = db()
    conn.execute("INSERT INTO approvals(ts,run_id,sim_day,strategy,order_id,field,volume_m3,decision,note,actor) "
                 "VALUES(?,?,?,?,?,?,?,?,?,?)",
                 (datetime.now().isoformat(timespec="seconds"), run_id, day + 1, strategy,
                  order_id, field, float(volume), decision, note, "operator"))
    conn.execute("DELETE FROM approvals WHERE id NOT IN (SELECT id FROM approvals ORDER BY id DESC LIMIT 500)")
    conn.commit()


def db_audit_df() -> pd.DataFrame:
    return pd.read_sql_query("SELECT ts,run_id,sim_day,strategy,order_id,field,volume_m3,decision,note,actor "
                             "FROM approvals ORDER BY id DESC LIMIT 200", db())

# ─────────────────────────────────────────────────────────────────────────────
# Allocation engine
# ─────────────────────────────────────────────────────────────────────────────

def solve_lp(demand: np.ndarray, b: np.ndarray, urg: np.ndarray, floors: np.ndarray,
             caps_s: np.ndarray, caps_z: np.ndarray):
    """Maximize Σ benefit·urgency·x − water cost, s.t. demand / source / zone / survival-floor constraints."""
    pairs = [(f, s) for f in range(NF) for s in ZONE_SRC[ZF[f]]]
    n = len(pairs)
    c = np.array([-(b[f] * urg[f] - COST[s]) for f, s in pairs])
    rows, ub = [], []
    for f in range(NF):
        row = np.zeros(n)
        for i, (pf, _) in enumerate(pairs):
            if pf == f:
                row[i] = 1.0
        rows.append(row); ub.append(demand[f])
    for s in range(NS):
        row = np.zeros(n)
        for i, (_, ps) in enumerate(pairs):
            if ps == s:
                row[i] = 1.0
        rows.append(row); ub.append(caps_s[s])
    for z in range(NZ):
        row = np.zeros(n)
        for i, (pf, _) in enumerate(pairs):
            if ZF[pf] == z:
                row[i] = 1.0
        rows.append(row); ub.append(caps_z[z])
    for f in range(NF):
        if floors[f] > 1e-9:
            row = np.zeros(n)
            for i, (pf, _) in enumerate(pairs):
                if pf == f:
                    row[i] = -1.0
            rows.append(row); ub.append(-floors[f])
    res = linprog(c, A_ub=np.array(rows), b_ub=np.array(ub),
                  bounds=[(0.0, float(demand[f])) for f, _ in pairs], method="highs")
    r = np.zeros((NF, NS))
    if res.success:
        for i, (f, s) in enumerate(pairs):
            r[f, s] = max(0.0, res.x[i])
        return r.sum(axis=1), r, True
    return None, None, False


def make_router(caps_s: np.ndarray, caps_z: np.ndarray):
    cs, cz = caps_s.copy(), caps_z.copy()
    x, r = np.zeros(NF), np.zeros((NF, NS))

    def push(order, targets):
        for f in order:
            need = float(targets[f]) - x[f]
            for s in ZONE_SRC[ZF[f]]:
                if need <= 1e-9:
                    break
                take = min(need, cs[s], cz[ZF[f]])
                if take > 0:
                    r[f, s] += take; cs[s] -= take; cz[ZF[f]] -= take
                    x[f] += take; need -= take
    return push, x, r, cs


def allocate(name: str, demand, b, urg, floors, caps_s, caps_z):
    if name == "LP Optimizer":
        x, r, ok = solve_lp(demand, b, urg, floors, caps_s, caps_z)
        if ok:
            return x, r
        name = "Economic Greedy"  # graceful fallback, keeps run alive
    push, x, r, cs = make_router(caps_s, caps_z)
    orchard = [f for f in range(NF) if floors[f] > 1e-9]
    push(sorted(orchard, key=lambda f: SEN[f]), floors)
    if name == "Proportional Share":
        rem = np.maximum(0.0, demand - x)
        ratio = min(1.0, cs.sum() / max(rem.sum(), 1e-9))
        sat = x / np.maximum(demand, 1e-9)
        push(list(np.argsort(sat)), x + rem * ratio)
        push(list(np.argsort(x / np.maximum(demand, 1e-9))), demand)  # reuse leftovers
    elif name == "Seniority Priority":
        push(list(np.argsort(SEN)), demand)
    else:  # Economic Greedy
        push(list(np.argsort(-b)), demand)
    return x, r

# ─────────────────────────────────────────────────────────────────────────────
# Simulation core — deterministic, seeded, precomputed then played back live
# ─────────────────────────────────────────────────────────────────────────────

def crop_arrays(crops: pd.DataFrame):
    cm = crops.set_index("Crop")
    kc = np.array([cm.loc[f["crop"], "Kc"] for f in FIELDS], float)
    mad = np.array([cm.loc[f["crop"], "MAD"] for f in FIELDS], float)
    ky = np.array([cm.loc[f["crop"], "Ky"] for f in FIELDS], float)
    val = np.array([cm.loc[f["crop"], "Value ($/ha)"] for f in FIELDS], float)
    root = np.array([cm.loc[f["crop"], "Root (m)"] for f in FIELDS], float)
    tree = np.array([bool(cm.loc[f["crop"], "Tree floor"]) for f in FIELDS])
    fc = np.array([SOILS[f["soil"]][0] for f in FIELDS])
    wp = np.array([SOILS[f["soil"]][1] for f in FIELDS])
    taw = (fc - wp) * root * 1000.0  # mm
    return kc, mad, ky, val, tree, taw


def build_weather(cfg: Config, rng):
    H = cfg.horizon
    t = np.arange(H + 7)
    seasonal = 5.05 + 0.75 * np.sin(2 * np.pi * (t + 10) / 60)
    hump = np.clip(1 - np.abs(t - 14) / 7, 0, 1)
    et0 = np.clip(seasonal * (1 + cfg.heat / 100 * hump) + rng.normal(0, 0.32, H + 7), 2.5, 12)
    rain = np.where(rng.random(H + 7) < 0.09 * cfg.supply, rng.exponential(5.0, H + 7) + 1.0, 0.0)
    rain[H:] = 0.0
    tmax = 25 + 5 * np.sin(2 * np.pi * (t + 8) / 60) + 9 * cfg.heat / 100 * hump + rng.normal(0, 1.1, H + 7)
    return pd.DataFrame(dict(et0=et0, rain=rain, tmax=tmax)), hump


def simulate(cfg: Config, crops: pd.DataFrame) -> dict:
    H = cfg.horizon
    rng = np.random.default_rng(cfg.seed)
    kc, mad, ky, val, tree, taw = crop_arrays(crops)
    raw = mad * taw
    weather, hump = build_weather(cfg, rng)
    dr0 = taw * rng.uniform(0.30, 0.55, NF)
    inflow = INFLOW_BASE * cfg.supply
    caps_z = BASE_ZCAP * cfg.canal
    base_daily_rev = float((val * AREA).sum() / H)
    problem, strats, events = None, {}, {}

    for sd in STRATS:
        name = sd["name"]
        dr = dr0.copy()
        storage = RES_START
        A = {k: np.zeros((NF, H)) for k in
             ("alloc", "demand", "ks", "eta", "etc", "dp", "loss", "met", "dr", "resid", "floors")}
        A["route"] = np.zeros((NF, NS, H))
        A["store"] = np.zeros(H + 1)
        A["src_use"] = np.zeros((NS, H)); A["zone_use"] = np.zeros((NZ, H))
        A["caps_s"] = np.zeros((NS, H))
        for k in ("unmet", "jain", "rev_cum", "loss_cum", "cost_cum", "critical", "supply"):
            A[k] = np.zeros(H)
        ev, breached, prev_stage, heat_announced = [], set(), 0, False

        def add(day, sev, title, detail, **trace):
            ev.append(dict(day=day, sev=sev, title=title, detail=detail, trace=trace))

        add(0, "info", "Run initialized",
            f"Seed {cfg.seed} · {cfg.scenario} · {H}-day horizon · plan «{name}» staged for review.",
            signal="run.seed", value=cfg.seed, rule="bootstrap")

        for d in range(H):
            et0, rain_mm = float(weather.et0[d]), float(weather.rain[d])
            etc = kc * et0
            ks = np.where(dr <= raw, 1.0, np.clip((taw - dr) / np.maximum(taw - raw, 1e-9), 0, 1))
            demand_mm = np.clip(etc + np.maximum(0.0, dr - raw) / RECOVERY_DAYS, 0, MAX_DEPTH)
            demand = demand_mm * 10 * AREA / EFF
            well_b = WELL_B if not (cfg.well_fail and cfg.fail_day <= d + 1 <= cfg.fail_day + 4) else 0.0
            cs = np.array([min(RES_RELEASE, max(0.0, storage - RES_DEAD + inflow)),
                           max(0.0, RIVER_BASE * cfg.supply - ENV_FLOW), WELL_A, well_b, RECYC])
            b = val * ky * EFF / (H * np.maximum(etc, 0.5) * 10)
            urg = 1 + cfg.urgency * dr / taw
            floors = np.where(tree, np.minimum(demand, 0.35 * etc * 10 * AREA / EFF), 0.0)
            if floors.sum() > 0.9 * cs.sum():
                floors *= 0.9 * cs.sum() / floors.sum()
            if problem is None:
                problem = dict(demand=demand.copy(), b=b.copy(), urg=urg.copy(),
                               floors=floors.copy(), caps_s=cs.copy(), caps_z=caps_z.copy())
            x, r = allocate(name, demand, b, urg, floors, cs, caps_z)
            net_mm = x * EFF / (10 * AREA)
            inputs = rain_mm + net_mm
            eta = np.minimum(ks * etc, dr + inputs)
            dr_raw = dr + eta - inputs
            dp = np.maximum(0.0, -dr_raw)
            dr_new = np.clip(dr_raw, 0, taw)
            resid = inputs - eta - dp - (dr - dr_new)
            loss = val * AREA * ky * np.clip(1 - eta / np.maximum(etc, 1e-6), 0, 1) / H
            met = np.where(demand > 1.0, x / np.maximum(demand, 1e-9), 1.0)

            A["alloc"][:, d] = x; A["route"][:, :, d] = r; A["demand"][:, d] = demand
            A["ks"][:, d] = ks; A["eta"][:, d] = eta; A["etc"][:, d] = etc
            A["dp"][:, d] = dp; A["loss"][:, d] = loss; A["met"][:, d] = met
            A["dr"][:, d] = dr; A["resid"][:, d] = resid; A["floors"][:, d] = floors
            A["src_use"][:, d] = r.sum(axis=0); A["zone_use"][:, d] = np.bincount(ZF, weights=x, minlength=NZ)
            A["caps_s"][:, d] = cs; A["store"][d] = storage
            A["supply"][d] = cs.sum(); A["unmet"][d] = max(0.0, demand.sum() - x.sum())
            sm = met[demand > 1.0]
            A["jain"][d] = (sm.sum() ** 2 / (len(sm) * (sm ** 2).sum())) if len(sm) and (sm ** 2).sum() > 0 else 1.0
            A["loss_cum"][d] = (A["loss_cum"][d - 1] if d else 0) + loss.sum()
            A["rev_cum"][d] = base_daily_rev * (d + 1) - A["loss_cum"][d]
            A["cost_cum"][d] = (A["cost_cum"][d - 1] if d else 0) + float((r * COST).sum())
            A["critical"][d] = int((ks < 0.5).sum())

            release = float(r[:, 0].sum())
            evap_eff = min(EVAP, max(0.0, storage + inflow - release - RES_DEAD))
            s_new = storage + inflow - release - evap_eff
            spill = max(0.0, s_new - RES_CAP)
            storage = min(s_new, RES_CAP)
            pct = storage / RES_CAP
            stage = 0 if pct >= 0.6 else 1 if pct >= 0.4 else 2 if pct >= 0.25 else 3
            if stage > prev_stage:
                add(d, "warning" if stage < 3 else "critical", f"Drought Stage {stage} engaged",
                    f"Mirador Reservoir at {pct:.0%} of capacity. Rationing tightened to "
                    f"{cs.sum() / max(demand.sum(), 1):.0%} of gross demand.",
                    signal="reservoir.storage_pct", value=round(pct, 3), threshold=[0.6, 0.4, 0.25][min(stage - 1, 2)],
                    rule="stage = f(storage) → tighten rationing")
            prev_stage = stage
            if cfg.well_fail and d + 1 == cfg.fail_day:
                add(d, "critical", "Well B offline — simulated pump fault",
                    f"East Mesa loses {WELL_B:,.0f} m³/day for 5 days. Agent recommends deficit schedule "
                    "for F11 sorghum & F12 pasture; protect F10 onion.",
                    signal="well_b.flow", value=0, threshold=WELL_B, rule="fault window → reroute & deficit")
            if cfg.well_fail and d + 1 == cfg.fail_day + 5:
                add(d, "success", "Well B restored", "Pump repaired (simulated). East Mesa conveyance back to normal.",
                    signal="well_b.flow", value=WELL_B, rule="repair complete")
            if not heat_announced and cfg.heat > 0 and hump[d] > 0.05:
                heat_announced = True
                add(d, "warning", f"Heatwave: ET₀ +{cfg.heat:.0f}%",
                    "Reference evapotranspiration elevated through ~day 21. Demand forecast revised upward.",
                    signal="et0.anomaly", value=f"+{cfg.heat:.0f}%", rule="heat hump → raise forecast")
            if rain_mm > 0.5:
                add(d, "info", f"Rain event {rain_mm:.1f} mm",
                    "Precipitation credited to root-zone balance; irrigation demand relieved.",
                    signal="weather.rain_mm", value=round(rain_mm, 1), rule="rain → soil credit")
            for f in range(NF):
                if ks[f] < 0.5 and f not in breached:
                    breached.add(f)
                    add(d, "critical", f"Stress breach · {FIELDS[f]['code']} {FIELDS[f]['name']}",
                        f"{FIELDS[f]['crop']} Ks={ks[f]:.2f} (<0.50). Yield loss accruing — review allocation priority.",
                        signal=f"{FIELDS[f]['code']}.Ks", value=round(float(ks[f]), 2), threshold=0.5,
                        rule="Ks<0.5 → escalate")
            dr = dr_new
        A["store"][H] = storage
        strats[name] = A
        events[name] = ev

    fp_src = json.dumps([asdict(cfg), crops.round(4).to_dict("list")], sort_keys=True)
    fp = hashlib.sha1(fp_src.encode()).hexdigest()[:12]
    run = dict(cfg=cfg, crops=crops, fp=fp, weather=weather, strats=strats, events=events,
               problem=problem, taw=taw, raw=raw, dr0=dr0, kc=kc, ky=ky, val=val,
               meta=dict(area=float(AREA.sum()), baseline_rev=float((val * AREA).sum())))
    run["tests"] = validate_run(run)
    return run


def validate_run(run: dict) -> pd.DataFrame:
    """Feasibility, mass balance, shortage response, LP dominance, stability, determinism."""
    cfg, p, strats = run["cfg"], run["problem"], run["strats"]
    H = cfg.horizon
    rows = []
    viol, checks = 0.0, 0
    for name, A in strats.items():
        for d in range(H):
            viol = max(viol, float(np.max(A["src_use"][:, d] - A["caps_s"][:, d])),
                       float(np.max(A["zone_use"][:, d] - BASE_ZCAP * cfg.canal)),
                       float(np.max(A["alloc"][:, d] - A["demand"][:, d])),
                       float(np.max(A["floors"][:, d] - A["alloc"][:, d])),
                       float(-np.min(A["alloc"][:, d])))
            checks += NS + NZ + 3 * NF
    rows.append(("Allocation feasibility", checks, f"max violation {max(viol, 0):.2e} m³", "≤ 1e-4 m³", max(viol, 0) <= 1e-4))
    resid = max(float(np.abs(A["resid"]).max()) for A in strats.values())
    rows.append(("Soil water mass balance", 4 * H * NF, f"max |residual| {resid:.2e} mm", "≤ 1e-6 mm", resid <= 1e-6))
    xh, rh, okh = solve_lp(p["demand"], p["b"], p["urg"], p["floors"] * 0.5, p["caps_s"] * 0.5, p["caps_z"])
    use_ratio = xh.sum() / max(p["caps_s"].sum() * 0.5, 1e-9) if okh else 9.9
    unmet = p["demand"].sum() - (xh.sum() if okh else 0)
    rows.append(("Shortage response (50% supply)", 2, f"usage {use_ratio:.3f}·cap · unmet {unmet:,.0f} m³",
                 "usage ≤ 1.0 and unmet > 0", okh and use_ratio <= 1.0001 and unmet > 0))
    xl, rl, okl = solve_lp(p["demand"], p["b"], p["urg"], p["floors"], p["caps_s"], p["caps_z"])

    def obj(x, r):
        return float((p["b"] * p["urg"] * x).sum() - (r * COST).sum())

    margins = [obj(xl, rl) - obj(A["alloc"][:, 0], A["route"][:, :, 0])
               for n, A in strats.items() if n != "LP Optimizer"]
    mm = min(margins)
    rows.append(("LP dominates heuristics (day 1)", 3, f"min objective margin ${mm:,.2f}", "≥ −$0.01", okl and mm >= -0.01))
    xp, rp, okp = solve_lp(p["demand"], p["b"], p["urg"], p["floors"], p["caps_s"] * 1.01, p["caps_z"])
    dobj = abs(obj(xp, rp) - obj(xl, rl)) / max(abs(obj(xl, rl)), 1e-9) * 100 if okp and okl else 99.0
    rows.append(("Optimization stability (+1% supply)", 1, f"Δobjective {dobj:.3f}%", "≤ 2.0%", okp and dobj <= 2.0))
    xl2, _, ok2 = solve_lp(p["demand"], p["b"], p["urg"], p["floors"], p["caps_s"], p["caps_z"])
    dd = float(np.abs(xl - xl2).max()) if okl and ok2 else 9.9
    rows.append(("Solver determinism (re-solve)", 1, f"max |Δx| {dd:.2e} m³", "= 0", dd <= 1e-9))
    return pd.DataFrame(rows, columns=["Test", "Checks", "Observed", "Threshold", "Passed"])

# ─────────────────────────────────────────────────────────────────────────────
# Figures
# ─────────────────────────────────────────────────────────────────────────────

def fig_map(run: dict, d: int, active: str) -> go.Figure:
    A = run["strats"][active]
    fig = go.Figure()
    river = [(2.8, 9.2), (3.4, 7.0), (3.2, 5.2), (4.2, 3.4), (5.6, 1.6), (7.4, 0.4)]
    for w, a in [(9, 0.14), (5, 0.55)]:
        fig.add_trace(go.Scatter(x=[p[0] for p in river], y=[p[1] for p in river], mode="lines",
                                 line=dict(color=hex_rgba(WATER2, a), width=w), hoverinfo="skip"))
    res_poly = [(0.3, 9.0), (2.7, 9.0), (2.9, 10.5), (0.5, 10.6)]
    fig.add_trace(go.Scatter(x=[p[0] for p in res_poly] + [res_poly[0][0]],
                             y=[p[1] for p in res_poly] + [res_poly[0][1]], fill="toself",
                             fillcolor=hex_rgba(WATER2, 0.45), line=dict(color=WATER2, width=2),
                             hoverinfo="text", text=f"Mirador Reservoir<br>{A['store'][d]:,.0f} m³ ({A['store'][d]/RES_CAP:.0%})"))
    for pts, col in [([(2.8, 9.6), (3.5, 7.7)], WATER2), ([(2.6, 9.1), (1.7, 6.0)], WATER2),
                     ([(0.5, 6.2), (1.6, 5.0)], CROP)]:
        fig.add_trace(go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], mode="lines",
                                 line=dict(color=hex_rgba(col, 0.6), width=2.5, dash="dash"), hoverinfo="skip"))
    maxa = max(float(A["alloc"][:, d].max()), 1.0)
    cx, cy, labels, pulses = [], [], [], []
    for f, fld in enumerate(FIELDS):
        poly = fld["poly"]
        ks = float(A["ks"][f, d]); alloc = float(A["alloc"][f, d])
        irrigating = alloc > 50
        fig.add_trace(go.Scatter(
            x=[p[0] for p in poly] + [poly[0][0]], y=[p[1] for p in poly] + [poly[0][1]],
            fill="toself", fillcolor=hex_rgba(stress_color(ks), 0.55),
            line=dict(color=WATER if irrigating else "rgba(233,245,236,.28)", width=3 if irrigating else 1.2),
            hoverinfo="text",
            text=(f"<b>{fld['code']} · {fld['name']}</b><br>{fld['crop']} · {fld['area']} ha · {fld['soil']}<br>"
                  f"{fld['method']} (η={EFF[f]:.0%}) · {ZONES[ZF[f]]['name']}<br>"
                  f"Demand {A['demand'][f, d]:,.0f} m³ · Allocated {alloc:,.0f} m³ ({A['met'][f, d]:.0%})<br>"
                  f"Ks {ks:.2f} · Depletion {A['dr'][f, d]/run['taw'][f]:.0%} TAW")))
        mx, my = float(np.mean([p[0] for p in poly])), float(np.mean([p[1] for p in poly]))
        cx.append(mx); cy.append(my)
        labels.append(f"{fld['code']}<br>{A['met'][f, d]:.0%}")
        if irrigating:
            pulses.append((mx, my, 6 + 18 * math.sqrt(alloc / maxa)))
    fig.add_trace(go.Scatter(x=cx, y=cy, mode="text", text=labels,
                             textfont=dict(size=10, color=INK), hoverinfo="skip"))
    if pulses:
        fig.add_trace(go.Scatter(x=[p[0] for p in pulses], y=[p[1] for p in pulses], mode="markers",
                                 marker=dict(symbol="circle-open", color=WATER,
                                             size=[p[2] for p in pulses], line=dict(width=2, color=WATER)),
                                 hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[8.8, 11.3, 0.5, 4.2], y=[6.35, 6.35, 6.2, 3.4], mode="markers+text",
                             marker=dict(symbol=["circle", "circle", "square", "diamond"], size=12,
                                         color=["#2dd4bf", AGENT, CROP, WATER], line=dict(color=INK, width=1)),
                             text=["Well A", "Well B", "Recycled", "Intake"], textposition="top center",
                             textfont=dict(size=9, color=MUTED), hoverinfo="text",
                             hovertext=[f"{SOURCES[s]['name']}<br>{A['src_use'][s, d]:,.0f} / {A['caps_s'][s, d]:,.0f} m³ today"
                                        for s in (2, 3, 4, 1)]))
    fig.add_trace(go.Scatter(x=[0.01], y=[0.01], mode="markers", hoverinfo="skip",
                             marker=dict(color=[0, 1], colorscale=STRESS_SCALE, cmin=0, cmax=1, opacity=0, size=0.1,
                                         showscale=True, colorbar=dict(title=dict(text="Ks", font=dict(size=11)),
                                                                       thickness=10, len=0.55, x=1.01,
                                                                       tickvals=[0, 0.5, 1], ticktext=["stressed", "mild", "ok"]))))
    shapes = [dict(type="rect", x0=a, y0=b, x1=c, y1=d_, line=dict(color="rgba(163,230,53,.22)", width=1, dash="dot"))
              for a, b, c, d_ in [(3.3, 6.5, 11.9, 9.0), (0.5, 2.0, 7.6, 6.1), (7.8, 1.4, 11.9, 6.4)]]
    fig.update_layout(shapes=shapes, annotations=[
        dict(x=7.6, y=9.2, text="NORTH RIDGE · CANAL", showarrow=False, font=dict(size=9, color=MUTED)),
        dict(x=2.0, y=6.25, text="VALLEY FLOOR · RIVER", showarrow=False, font=dict(size=9, color=MUTED)),
        dict(x=9.9, y=1.15, text="EAST MESA · WELLS", showarrow=False, font=dict(size=9, color=MUTED)),
        dict(x=11.5, y=10.3, text="N ↑", showarrow=False, font=dict(size=13, color=INK)),
        dict(x=10.5, y=0.35, text="500 m", showarrow=False, font=dict(size=9, color=MUTED)),
        dict(x=1.6, y=9.75, text=f"{A['store'][d]/RES_CAP:.0%}", showarrow=False, font=dict(size=12, color=INK))])
    fig.add_shape(type="line", x0=9.5, y0=0.55, x1=11.5, y1=0.55, line=dict(color=MUTED, width=2))
    fig.update_layout(height=540, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(16,26,20,.5)",
                      margin=dict(l=0, r=0, t=6, b=0), showlegend=False, dragmode=False,
                      font=dict(family="Segoe UI", color=INK),
                      hoverlabel=dict(bgcolor="#13221a", bordercolor="#24402f"))
    fig.update_xaxes(visible=False, range=[-0.2, 12.2])
    fig.update_yaxes(visible=False, range=[0, 11], scaleanchor="x", scaleratio=1)
    return fig


def fig_sankey(run: dict, d: int, active: str) -> go.Figure:
    A = run["strats"][active]
    r = A["route"][:, :, d]
    labels, colors = [], []
    for s in range(NS):
        labels.append(f"{SOURCES[s]['short']}<br>{A['src_use'][s, d]:,.0f} m³"); colors.append(SOURCES[s]["color"])
    for z in range(NZ):
        labels.append(f"{ZONES[z]['name']}<br>{A['zone_use'][z, d]:,.0f} m³"); colors.append("#2e7d5b")
    for f in range(NF):
        labels.append(f"{FIELDS[f]['code']} {FIELDS[f]['crop']}"); colors.append(stress_color(float(A["ks"][f, d])))
    src, tgt, val, col = [], [], [], []
    for s in range(NS):
        for z in SOURCES[s]["zones"]:
            v = float(sum(r[f, s] for f in range(NF) if ZF[f] == z))
            if v > 1:
                src.append(s); tgt.append(NS + z); val.append(v); col.append(hex_rgba(SOURCES[s]["color"], 0.32))
    for f in range(NF):
        v = float(r[f].sum())
        if v > 1:
            src.append(NS + ZF[f]); tgt.append(NS + NZ + f); val.append(v)
            col.append(hex_rgba(stress_color(float(A["ks"][f, d])), 0.32))
    fig = go.Figure(go.Sankey(
        arrangement="snap",
        node=dict(label=labels, color=colors, pad=13, thickness=15,
                  line=dict(color="rgba(233,245,236,.2)", width=0.5)),
        link=dict(source=src, target=tgt, value=val, color=col,
                  hovertemplate="%{source.label} → %{target.label}<br>%{value:,.0f} m³<extra></extra>")))
    fig.update_layout(height=470, paper_bgcolor="rgba(0,0,0,0)", font=dict(family="Segoe UI", color=INK, size=11),
                      margin=dict(l=6, r=6, t=10, b=6))
    return fig


def fig_alloc_bars(run: dict, d: int, active: str) -> go.Figure:
    A = run["strats"][active]
    codes = [f["code"] for f in FIELDS][::-1]
    alloc = A["alloc"][:, d][::-1]
    unmet = np.maximum(0, A["demand"][:, d] - A["alloc"][:, d])[::-1]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=codes, x=alloc, orientation="h", name="Allocated", marker_color=WATER,
                         hovertemplate="%{y}: %{x:,.0f} m³ allocated<extra></extra>"))
    fig.add_trace(go.Bar(y=codes, x=unmet, orientation="h", name="Unmet demand",
                         marker_color=hex_rgba(DANGER, 0.32),
                         hovertemplate="%{y}: %{x:,.0f} m³ unmet<extra></extra>"))
    fig.update_layout(barmode="stack", xaxis_title="m³ today")
    return theme(fig, 400)


def fig_fan(run: dict, d: int, active: str) -> go.Figure:
    A, cfg, w = run["strats"][active], run["cfg"], run["weather"]
    H = cfg.horizon
    x = np.arange(1, H + 1)
    kc, eff, area = run["kc"], EFF, AREA
    fc_demand = np.array([float((kc * w.et0[t] * 10 * area / eff).sum()) for t in range(H + 7)])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=A["supply"][:H], name="Available supply", line=dict(color=WATER, width=2.5),
                             hovertemplate="Day %{x}: %{y:,.0f} m³ supply<extra></extra>"))
    fig.add_trace(go.Scatter(x=x[:d + 1], y=A["demand"][:H][:d + 1], name="Gross demand (simulated)",
                             line=dict(color=SOIL, width=2.5),
                             hovertemplate="Day %{x}: %{y:,.0f} m³ demand<extra></extra>"))
    lead = np.arange(d + 1, min(H, d + 8))
    if len(lead):
        fc = fc_demand[lead]; err = fc * (0.08 + 0.025 * (lead - d))
        fig.add_trace(go.Scatter(x=lead + 1, y=fc + err, mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=lead + 1, y=fc - err, mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor=hex_rgba(SOIL, 0.13), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=lead + 1, y=fc, name="7-day demand outlook",
                                 line=dict(color=SOIL, width=2, dash="dash"),
                                 hovertemplate="Day %{x}: %{y:,.0f} m³ forecast<extra></extra>"))
    fig.add_vline(x=d + 1, line=dict(color="rgba(233,245,236,.35)", width=1, dash="dot"))
    fig.update_xaxes(title="Simulation day"); fig.update_yaxes(title="m³ / day")
    return theme(fig, 380)


def fig_weather(run: dict, d: int) -> go.Figure:
    w = run["weather"]; H = run["cfg"].horizon
    x = np.arange(1, H + 1)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=x, y=w.rain[:H], name="Rain (mm)", marker_color=hex_rgba(WATER2, 0.6)), secondary_y=True)
    fig.add_trace(go.Scatter(x=x, y=w.et0[:H], name="ET₀ (mm/day)", line=dict(color=SOIL, width=2.5)), secondary_y=False)
    fig.add_trace(go.Scatter(x=x, y=w.tmax[:H], name="Tmax (°C)", line=dict(color=hex_rgba(DANGER, 0.8), width=1.8, dash="dot")), secondary_y=False)
    fig.add_vline(x=d + 1, line=dict(color="rgba(233,245,236,.35)", width=1, dash="dot"))
    fig.update_yaxes(title_text="ET₀ / °C", secondary_y=False, gridcolor="rgba(163,230,53,.08)")
    fig.update_yaxes(title_text="Rain mm", secondary_y=True, showgrid=False, range=[0, max(20, w.rain[:H].max() * 2)])
    return theme(fig, 380)


def fig_moisture(run: dict, d: int, sel: list, active: str) -> go.Figure:
    A = run["strats"][active]
    fig = go.Figure()
    hues = [WATER, CROP, SOIL, AGENT, "#fb923c", "#60a5fa", "#f87171", "#2dd4bf"]
    x = np.arange(1, d + 2)
    for i, code in enumerate(sel):
        f = next(j for j, fld in enumerate(FIELDS) if fld["code"] == code)
        fig.add_trace(go.Scatter(x=x, y=A["dr"][f, :d + 1] / run["taw"][f] * 100, name=f"{code} {FIELDS[f]['crop']}",
                                 line=dict(color=hues[i % len(hues)], width=2.2),
                                 hovertemplate="%{fullData.name}<br>Day %{x}: %{y:.0f}% TAW depleted<extra></extra>"))
    mad_mean = float(np.mean(run["raw"] / run["taw"])) * 100
    fig.add_hline(y=mad_mean, line=dict(color=hex_rgba(DANGER, 0.6), dash="dash", width=1.5),
                  annotation_text="mean readily-available limit", annotation_font_color=MUTED)
    fig.update_xaxes(title="Simulation day"); fig.update_yaxes(title="% of TAW depleted", range=[0, 100])
    return theme(fig, 360)


def fig_field_daily(run: dict, d: int, f: int, active: str) -> go.Figure:
    A = run["strats"][active]; H = run["cfg"].horizon
    x = np.arange(1, H + 1)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=x, y=A["demand"][f], name="Gross demand", marker_color=hex_rgba(SOIL, 0.35)), secondary_y=False)
    fig.add_trace(go.Bar(x=x[:d + 1], y=A["alloc"][f, :d + 1], name="Allocated", marker_color=WATER), secondary_y=False)
    fig.add_trace(go.Scatter(x=x[:d + 1], y=A["ks"][f, :d + 1], name="Ks (stress coeff.)",
                             line=dict(color=CROP, width=2.5)), secondary_y=True)
    fig.add_vline(x=d + 1, line=dict(color="rgba(233,245,236,.35)", width=1, dash="dot"))
    fig.update_yaxes(title_text="m³/day", secondary_y=False, gridcolor="rgba(163,230,53,.08)")
    fig.update_yaxes(title_text="Ks", secondary_y=True, range=[0, 1.05], showgrid=False)
    fig.update_layout(barmode="overlay")
    return theme(fig, 340)


def fig_rev_cum(run: dict, d: int) -> go.Figure:
    fig = go.Figure()
    x = np.arange(1, d + 2)
    for sd in STRATS:
        A = run["strats"][sd["name"]]
        y = A["rev_cum"][:d + 1] / 1000
        fig.add_trace(go.Scatter(x=x, y=y, name=sd["name"], line=dict(color=sd["color"], width=2.6),
                                 hovertemplate="%{fullData.name}<br>Day %{x}: $%{y:,.0f}k protected<extra></extra>"))
        fig.add_annotation(x=d + 1, y=float(y[-1]), text=sd["name"].split()[0], showarrow=False,
                           xanchor="left", font=dict(size=10, color=sd["color"]))
    fig.update_xaxes(title="Simulation day"); fig.update_yaxes(title="Revenue protected ($k, modeled)")
    return theme(fig, 380)


def strategy_summary(run: dict) -> pd.DataFrame:
    rows = []
    for sd in STRATS:
        A = run["strats"][sd["name"]]
        dem, alloc = A["demand"].sum(), A["alloc"].sum()
        rows.append(dict(Strategy=sd["name"],
                         **{"Demand met %": 100 * alloc / max(dem, 1e-9),
                            "Revenue protected $k": A["rev_cum"][-1] / 1000,
                            "Yield loss $k": A["loss_cum"][-1] / 1000,
                            "Equity (Jain)": float(A["jain"].mean()),
                            "Critical field-days": int(A["critical"].sum()),
                            "Water cost $k": A["cost_cum"][-1] / 1000,
                            "Unmet demand (m³)": float(A["unmet"].sum())}))
    return pd.DataFrame(rows)


def fig_tradeoff(run: dict, summary: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for _, row in summary.iterrows():
        fig.add_trace(go.Scatter(
            x=[row["Equity (Jain)"]], y=[row["Revenue protected $k"]], mode="markers+text",
            name=row["Strategy"], text=[row["Strategy"]], textposition="top center",
            textfont=dict(color=STRAT_COLOR[row["Strategy"]], size=11),
            marker=dict(size=14 + row["Demand met %"] * 0.45, color=STRAT_COLOR[row["Strategy"]],
                        line=dict(color=INK, width=1.2), opacity=0.9),
            hovertemplate=(f"<b>{row['Strategy']}</b><br>Equity {row['Equity (Jain)']:.3f}<br>"
                           f"Revenue ${row['Revenue protected $k']:,.0f}k<br>Demand met {row['Demand met %']:.0f}%<extra></extra>")))
    fig.update_xaxes(title="Equity — Jain fairness index →", range=[0.5, 1.06])
    fig.update_yaxes(title="Revenue protected ($k) →")
    return theme(fig, 380, legend=False)


def fig_heatmap(run: dict, d: int) -> go.Figure:
    z = []
    for f in range(NF):
        row = []
        for sd in STRATS:
            A = run["strats"][sd["name"]]
            dem = A["demand"][f, :d + 1].sum()
            row.append(float(A["alloc"][f, :d + 1].sum() / dem) if dem > 1 else 1.0)
        z.append(row)
    codes = [f"{f['code']} {f['crop']}" for f in FIELDS]
    fig = go.Figure(go.Heatmap(z=z[::-1], y=codes[::-1], x=[s["name"].split()[0] for s in STRATS],
                               colorscale=STRESS_SCALE, zmin=0, zmax=1,
                               texttemplate="%{z:.0%}", textfont=dict(size=11),
                               colorbar=dict(title="met", thickness=10, len=0.8),
                               hovertemplate="%{y} · %{x}<br>%{z:.0%} of demand met to date<extra></extra>"))
    return theme(fig, 430, legend=False)


def fig_balance(run: dict, d: int, active: str) -> go.Figure:
    A = run["strats"][active]; w = run["weather"]
    x = np.arange(1, d + 2)
    alloc = A["alloc"][:, :d + 1].sum(axis=0)
    net = (A["alloc"][:, :d + 1] * EFF[:, None]).sum(axis=0)
    rain_v = w.rain[:d + 1].values * 10 * AREA.sum()
    eta = (A["eta"][:, :d + 1] * 10 * AREA[:, None]).sum(axis=0)
    dp = (A["dp"][:, :d + 1] * 10 * AREA[:, None]).sum(axis=0)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=x, y=net, name="Net delivered to root zone", marker_color="#2dd4bf"))
    fig.add_trace(go.Bar(x=x, y=alloc - net, name="Application losses", marker_color="rgba(157,184,166,.35)"))
    fig.add_trace(go.Bar(x=x, y=rain_v, name="Rain input", marker_color=hex_rgba(WATER2, 0.65)))
    fig.add_trace(go.Scatter(x=x, y=eta, name="Actual ET (crop use)", line=dict(color=CROP, width=2.6)))
    fig.add_trace(go.Scatter(x=x, y=dp, name="Deep percolation", line=dict(color=SOIL, width=1.8, dash="dot")))
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title="Simulation day"); fig.update_yaxes(title="m³ / day (whole farm)")
    return theme(fig, 380)


def fig_storage(run: dict, d: int, active: str) -> go.Figure:
    A = run["strats"][active]; H = run["cfg"].horizon
    x = np.arange(1, H + 2)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=A["store"] / 1000, name="Full run (projection)",
                             line=dict(color=hex_rgba(WATER2, 0.3), width=1.5, dash="dot")))
    fig.add_trace(go.Scatter(x=x[:d + 2], y=A["store"][:d + 2] / 1000, name="Storage to date",
                             fill="tozeroy", fillcolor=hex_rgba(WATER2, 0.12), line=dict(color=WATER2, width=2.6)))
    fig.add_hline(y=RES_DEAD / 1000, line=dict(color=hex_rgba(DANGER, 0.7), dash="dash"),
                  annotation_text="dead pool", annotation_font_color=DANGER)
    fig.add_hline(y=RES_CAP / 1000, line=dict(color="rgba(233,245,236,.25)", dash="dot"),
                  annotation_text="capacity", annotation_font_color=MUTED)
    fig.update_xaxes(title="Simulation day"); fig.update_yaxes(title="Reservoir storage (thousand m³)")
    return theme(fig, 340)

# ─────────────────────────────────────────────────────────────────────────────
# Sections
# ─────────────────────────────────────────────────────────────────────────────

def render_command(run, d, active):
    A = run["strats"][active]
    section_title("🗺️", "Command Map",
                  f"Live parcel view · Day {d+1} dispatch under <b>{active}</b>. Cyan outlines = fields irrigating today; "
                  "fill color = crop water stress (Ks). Hover any parcel for its full water card.")
    left, right = st.columns([7, 5], gap="medium")
    with left:
        st.plotly_chart(fig_map(run, d, active), use_container_width=True, config=PLOT_CFG, key="cmd_map")
    with right:
        zhtml = ""
        for z in range(NZ):
            zhtml += meter(f"🚰 {ZONES[z]['name']} conveyance", float(A["zone_use"][z, d]),
                           BASE_ZCAP[z] * run["cfg"].canal, WATER)
        html(f'<div class="panel"><b>Zone conveyance — today</b>{zhtml}</div>')
        shtml = ""
        for s in range(NS):
            badge = ""
            if s == 3 and A["caps_s"][s, d] == 0:
                badge = '<span class="badge" style="background:rgba(239,68,68,.2);color:#f87171">FAULT</span>'
            if s == 0:
                badge = f'<span class="badge" style="background:rgba(56,189,248,.15);color:#38bdf8">{A["store"][d]/RES_CAP:.0%} full</span>'
            shtml += meter(f"{SOURCES[s]['icon']} {SOURCES[s]['name']}", float(A["src_use"][s, d]),
                           float(A["caps_s"][s, d]), SOURCES[s]["color"], badge)
        html(f'<div class="panel"><b>Source withdrawals — today</b>{shtml}'
             '<div class="small-note">Environmental flow of 1,500 m³/day is always reserved on the Verde River.</div></div>')
    st.plotly_chart(fig_sankey(run, d, active), use_container_width=True, config=PLOT_CFG, key="cmd_sankey")
    st.caption("Flow trace: every cubic meter from source → zone → field, exactly as routed by the active strategy.")
    c1, c2 = st.columns([6, 5], gap="medium")
    with c1:
        df = pd.DataFrame({
            "Field": [f["code"] for f in FIELDS], "Crop": [f["crop"] for f in FIELDS],
            "Zone": [ZONES[ZF[f]]["name"] for f in range(NF)],
            "Demand m³": A["demand"][:, d].round(0), "Allocated m³": A["alloc"][:, d].round(0),
            "Met %": (A["met"][:, d] * 100).round(1), "Ks": A["ks"][:, d].round(2)})
        st.dataframe(df, use_container_width=True, hide_index=True, height=430, key="cmd_tbl",
                     column_config={"Met %": st.column_config.ProgressColumn("Met %", min_value=0, max_value=100, format="%.0f%%"),
                                    "Ks": st.column_config.NumberColumn(format="%.2f")})
    with c2:
        st.plotly_chart(fig_alloc_bars(run, d, active), use_container_width=True, config=PLOT_CFG, key="cmd_bars")


def render_forecast(run, d, active):
    section_title("📈", "Forecast & Demand",
                  "FAO-56-style demand model on synthetic telemetry. Solid lines are simulated observations to today; "
                  "the dashed fan is the 7-day outlook with ensemble spread.")
    separation_banner()
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.plotly_chart(fig_fan(run, d, active), use_container_width=True, config=PLOT_CFG, key="fc_fan")
    with c2:
        st.plotly_chart(fig_weather(run, d), use_container_width=True, config=PLOT_CFG, key="fc_weather")
    sel = st.multiselect("Root-zone depletion trajectories (soil moisture telemetry, synthetic)",
                         [f["code"] for f in FIELDS], default=["F01", "F05", "F06", "F10"], key="moist_sel")
    if sel:
        st.plotly_chart(fig_moisture(run, d, sel, active), use_container_width=True, config=PLOT_CFG, key="fc_moist")
    st.divider()
    code = st.selectbox("🔎 Field inspector", [f["code"] for f in FIELDS], key="inspect_field")
    f = next(j for j, fld in enumerate(FIELDS) if fld["code"] == code)
    fld, A = FIELDS[f], run["strats"][active]
    html(f"""
    <div class="panel"><b>{fld['code']} · {fld['name']}</b> — {fld['crop']} · {fld['area']} ha · {fld['soil']} ·
    {fld['method']} (η={EFF[f]:.0%}) · {ZONES[ZF[f]]['name']} · water right #{fld['sen']}<br>
    <span class="small-note">Kc={run['kc'][f]:.2f} · Ky={run['ky'][f]:.2f} · TAW={run['taw'][f]:.0f} mm ·
    today: demand {A['demand'][f, d]:,.0f} m³ · allocated {A['alloc'][f, d]:,.0f} m³ ·
    Ks={A['ks'][f, d]:.2f} · depletion {A['dr'][f, d]/run['taw'][f]:.0%} of TAW ·
    modeled yield loss to date ${A['loss'][f, :d+1].sum():,.0f}</span></div>""")
    st.plotly_chart(fig_field_daily(run, d, f, active), use_container_width=True, config=PLOT_CFG, key="fc_field")
    st.caption("Crop coefficients, depletion limits (MAD), yield-response (Ky) and crop value are editable in the "
               "sidebar under **🌱 Crop parameters** — the whole simulation recomputes instantly.")


def render_lab(run, d, active):
    summary = strategy_summary(run)
    lp = summary.loc[summary.Strategy == "LP Optimizer"].iloc[0]
    pr = summary.loc[summary.Strategy == "Proportional Share"].iloc[0]
    section_title("⚖️", "Strategy Lab",
                  f"Same farm, same shortage, four policies over the full {run['cfg'].horizon}-day horizon. "
                  f"The optimizer protects <b>${lp['Revenue protected $k'] - pr['Revenue protected $k']:,.0f}k more</b> revenue "
                  f"than proportional rationing — at an equity cost of "
                  f"<b>{pr['Equity (Jain)'] - lp['Equity (Jain)']:.3f}</b> Jain index. Trade-offs are explicit, not hidden.")
    st.dataframe(summary, use_container_width=True, hide_index=True, key="lab_tbl",
                 column_config={"Demand met %": st.column_config.ProgressColumn("Demand met %", min_value=0, max_value=100, format="%.0f%%"),
                                "Revenue protected $k": st.column_config.NumberColumn(format="%.1f"),
                                "Yield loss $k": st.column_config.NumberColumn(format="%.1f"),
                                "Equity (Jain)": st.column_config.NumberColumn(format="%.3f"),
                                "Water cost $k": st.column_config.NumberColumn(format="%.1f"),
                                "Unmet demand (m³)": st.column_config.NumberColumn(format="%.0f")})
    best_rev = summary.loc[summary["Revenue protected $k"].idxmax(), "Strategy"]
    best_eq = summary.loc[summary["Equity (Jain)"].idxmax(), "Strategy"]
    html(f'<div class="ribbon"><span class="chip" style="border-color:{CROP}">🏆 Revenue: {best_rev}</span>'
         f'<span class="chip" style="border-color:{SOIL}">🤝 Equity: {best_eq}</span>'
         f'<span class="chip dim">Yield model: FAO-33 linear Ky proxy · revenue figures are modeled, not measured</span></div>')
    for sd in STRATS:
        html(f'<div class="small-note"><b style="color:{sd["color"]}">●</b> <b>{sd["name"]}</b> — {sd["desc"]}</div>')
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.plotly_chart(fig_rev_cum(run, d), use_container_width=True, config=PLOT_CFG, key="lab_rev")
        st.caption("Live race: cumulative modeled revenue protected, growing day by day as the simulation plays.")
    with c2:
        st.plotly_chart(fig_tradeoff(run, summary), use_container_width=True, config=PLOT_CFG, key="lab_trade")
        st.caption("The frontier: bubble size = share of demand met. No policy wins every axis — that is the decision.")
    st.plotly_chart(fig_heatmap(run, d), use_container_width=True, config=PLOT_CFG, key="lab_heat")
    st.caption("Per-field cumulative satisfaction to today under each policy — who each strategy chooses to sacrifice.")


def render_balance(run, d, active):
    A, w = run["strats"][active], run["weather"]
    section_title("💧", "Water Balance Report",
                  f"Daily farm-scale accounting under <b>{active}</b>. Every input, output and storage change is tracked; "
                  "the residual column proves the books close.")
    alloc = A["alloc"][:, :d + 1].sum(axis=0)
    net = (A["alloc"][:, :d + 1] * EFF[:, None]).sum(axis=0)
    rain_v = w.rain[:d + 1].values * 10 * AREA.sum()
    eta = (A["eta"][:, :d + 1] * 10 * AREA[:, None]).sum(axis=0)
    dp = (A["dp"][:, :d + 1] * 10 * AREA[:, None]).sum(axis=0)
    dr_m3 = A["dr"][:, :d + 1] * 10 * AREA[:, None]
    dr_prev = np.column_stack([run["dr0"], A["dr"][:, :d]]) * 10 * AREA[:, None]
    dsoil = (dr_prev - dr_m3).sum(axis=0)
    resid = np.abs(A["resid"][:, :d + 1]).max(axis=0)
    html(f'<div class="ribbon">'
         f'<span class="chip">Σ allocated {alloc.sum():,.0f} m³</span>'
         f'<span class="chip">Σ crop ET {eta.sum():,.0f} m³</span>'
         f'<span class="chip">Σ application losses {(alloc - net).sum():,.0f} m³</span>'
         f'<span class="chip">Σ rain {rain_v.sum():,.0f} m³</span>'
         f'<span class="chip" style="border-color:{OK};color:{OK}">max residual {resid.max():.2e} mm ✓ books close</span></div>')
    c1, c2 = st.columns([7, 5], gap="medium")
    with c1:
        st.plotly_chart(fig_balance(run, d, active), use_container_width=True, config=PLOT_CFG, key="bal_flow")
    with c2:
        st.plotly_chart(fig_storage(run, d, active), use_container_width=True, config=PLOT_CFG, key="bal_store")
    df = pd.DataFrame({
        "Day": np.arange(1, d + 2),
        "Date": [(START_DATE + timedelta(days=int(i))).strftime("%b %d") for i in range(d + 1)],
        "Supply cap m³": A["supply"][:d + 1].round(0),
        "Allocated m³": alloc.round(0), "Net delivered m³": net.round(0),
        "App losses m³": (alloc - net).round(0), "Rain m³": rain_v.round(0),
        "Crop ET m³": eta.round(0), "Deep perc m³": dp.round(0),
        "ΔSoil storage m³": dsoil.round(0),
        "Reservoir m³": A["store"][:d + 1].round(0),
        "Max residual mm": resid})
    st.dataframe(df, use_container_width=True, hide_index=True, height=420, key="bal_tbl",
                 column_config={"Max residual mm": st.column_config.NumberColumn(format="%.2e")})
    st.caption("ΔSoil storage > 0 means the root zone was mined (depletion grew) — deficit irrigation in action. "
               "Reservoir balance: storageₜ₊₁ = storageₜ + inflow − release − evaporation − spill (exact).")


def render_agent(run, d, active):
    A, cfg = run["strats"][active], run["cfg"]
    fp = run["fp"]
    autonomy = st.session_state.sb_autonomy
    supervised = autonomy.startswith("Supervised")
    pct = A["store"][d] / RES_CAP
    stage = 0 if pct >= 0.6 else 1 if pct >= 0.4 else 2 if pct >= 0.25 else 3
    ration = A["supply"][d] / max(A["demand"][:, d].sum(), 1)
    fault = cfg.well_fail and cfg.fail_day <= d + 1 <= cfg.fail_day + 4
    section_title("🤖", "Agent & Approvals",
                  "A transparent rule-based allocation agent monitors the run, explains every recommendation, "
                  "and stages irrigation orders. <b>No order is dispatched — even in simulation — without a human decision.</b>")
    html(f"""
    <div class="panel" style="border-left:4px solid {AGENT}">
      <b>Agent policy state</b> — Drought Stage <b>{stage}</b> · rationing at <b>{ration:.0%}</b> of gross demand ·
      reservoir <b>{pct:.0%}</b> · autonomy <b>{'Supervised (human approves)' if supervised else 'Advisory (recommend only)'}</b> ·
      active plan <b>{active}</b> {'· <span class="badge" style="background:rgba(239,68,68,.2);color:#f87171">WELL B FAULT</span>' if fault else ''}
      <div class="small-note" style="margin-top:6px">🛡 SIMULATION ONLY — no real hardware is connected. Any real-world irrigation
      operation requires certified sensors, agronomist sign-off and an authorized human approval workflow.</div>
    </div>""")
    evs = [e for e in run["events"][active] if e["day"] <= d]
    sev_col = {"info": WATER, "warning": SOIL, "critical": DANGER, "success": OK}
    st.markdown("**Recommendation feed** (latest first)")
    for e in list(reversed(evs))[:8]:
        html(f"""
        <div class="feed-card" style="--sev:{sev_col[e['sev']]}">
          <span class="badge" style="background:rgba(233,245,236,.08);color:{MUTED}">Day {e['day']+1}</span>
          <span class="badge" style="background:{hex_rgba(sev_col[e['sev']], .16)};color:{sev_col[e['sev']]}">{e['sev'].upper()}</span>
          <span class="feed-title"> {e['title']}</span>
          <div class="feed-detail">{e['detail']}</div>
        </div>""")
        with st.expander(f"Rule trace · {e['title']}"):
            st.json(e["trace"])
    st.divider()
    if not supervised:
        st.info("Advisory mode: the agent recommends but stages no orders. Switch autonomy to **Supervised** in the sidebar to review and approve a dispatch plan.")
        return
    st.markdown(f"**Irrigation order queue — Day {d+1} · plan {active}**")
    orders = []
    for f in range(NF):
        vol = float(A["alloc"][f, d])
        if vol < 50:
            continue
        oid = f"ORD-{fp[:6].upper()}-{d+1:02d}-{FIELDS[f]['code']}"
        key = (fp, active, d, FIELDS[f]["code"])
        dec = st.session_state.decisions.get(key)
        mix = ", ".join(f"{SOURCES[s]['short']} {A['route'][f, s, d]:,.0f}" for s in range(NS) if A["route"][f, s, d] > 1)
        orders.append(dict(oid=oid, key=key, field=FIELDS[f]["code"], crop=FIELDS[f]["crop"],
                           zone=ZONES[ZF[f]]["name"], vol=vol, mix=mix,
                           window=ZONES[ZF[f]]["window"],
                           status=dec["decision"] if dec else "PENDING"))
    for mo in st.session_state.manual_orders:
        if mo["fp"] == fp and mo["day"] == d:
            f = mo["f"]
            key = (fp, "MANUAL", d, FIELDS[f]["code"])
            dec = st.session_state.decisions.get(key)
            orders.append(dict(oid=mo["oid"], key=key, field=FIELDS[f]["code"], crop=FIELDS[f]["crop"],
                               zone=ZONES[ZF[f]]["name"], vol=mo["vol"],
                               mix="📲 Manual request · operator", window="On approval",
                               status=dec["decision"] if dec else "PENDING"))
    if not orders:
        st.info("No irrigation orders today (rain refill or zero allocation).")
        return
    odf = pd.DataFrame([{k: o[k] for k in ("oid", "field", "crop", "zone", "vol", "mix", "window", "status")} for o in orders])
    odf = odf.rename(columns={"oid": "Order", "field": "Field", "crop": "Crop", "zone": "Zone",
                              "vol": "Volume m³", "mix": "Source mix (m³)", "window": "Window", "status": "Status"})
    st.dataframe(odf, use_container_width=True, hide_index=True, height=330, key=f"queue_{d}_{active}",
                 column_config={"Volume m³": st.column_config.NumberColumn(format="%.0f")})
    pending = [o for o in orders if o["status"] == "PENDING"]
    sel = st.multiselect("Select orders to decide", [o["oid"] for o in pending], key=f"ordersel_{d}_{active}")
    note = st.text_input("Operator note (stored in the audit trail)", key="op_note", placeholder="e.g. verified soil probe readings on F05")
    b1, b2, b3 = st.columns(3)
    approve = b1.button(f"✅ Approve selected ({len(sel)})", type="primary", disabled=not sel, key=f"ap_{d}")
    reject = b2.button(f"⛔ Reject selected ({len(sel)})", disabled=not sel, key=f"rj_{d}")
    approve_all = b3.button(f"✅ Approve all pending ({len(pending)})", disabled=not pending, key=f"aa_{d}")

    def decide(order_list, decision):
        for o in order_list:
            st.session_state.decisions[o["key"]] = dict(decision=decision, note=note, ts=datetime.now().isoformat())
            db_log_decision(fp, d, active, o["oid"], o["field"], o["vol"], decision, note)
        st.toast(f"{len(order_list)} order(s) {decision.lower()} — logged to SQLite audit trail",
                 icon="✅" if decision == "APPROVED" else "⛔")

    if approve:
        decide([o for o in pending if o["oid"] in sel], "APPROVED"); st.rerun(scope="fragment")
    if reject:
        decide([o for o in pending if o["oid"] in sel], "REJECTED"); st.rerun(scope="fragment")
    if approve_all:
        decide(pending, "APPROVED"); st.rerun(scope="fragment")
    n_ap = sum(o["status"] == "APPROVED" for o in orders)
    n_rj = sum(o["status"] == "REJECTED" for o in orders)
    if n_ap:
        st.success(f"✅ {n_ap} order(s) approved by operator — dispatched to **simulated** actuators in tonight's window. "
                   f"{n_rj} rejected. 🔒 No real hardware connected.")
    approved_rows = [o for o in orders if o["status"] == "APPROVED"]
    if approved_rows:
        plan_csv = pd.DataFrame(approved_rows)[["oid", "field", "crop", "zone", "vol", "mix", "window"]].to_csv(index=False)
        st.download_button("⬇ Download approved irrigation plan (CSV)", plan_csv,
                           file_name=f"irrigation_plan_day{d+1}_{active.replace(' ', '_')}.csv",
                           mime="text/csv", key=f"plan_{d}")
    with st.expander("🗄 Audit trail (local SQLite · last 200 decisions · retained ≤500 rows)"):
        adf = db_audit_df()
        if adf.empty:
            st.caption("No decisions recorded yet. Approve or reject an order above.")
        else:
            st.dataframe(adf, use_container_width=True, hide_index=True, height=260, key="audit_tbl")
            st.download_button("⬇ Export audit trail (CSV)", adf.to_csv(index=False),
                               file_name="acequia_audit.csv", mime="text/csv", key="audit_dl")
            if not st.session_state.confirm_clear:
                if st.button("🗑 Clear audit log", key="clear1"):
                    st.session_state.confirm_clear = True; st.rerun(scope="fragment")
            else:
                c1, c2 = st.columns(2)
                if c1.button("⚠️ Confirm permanent delete", key="clear2"):
                    db().execute("DELETE FROM approvals"); db().commit()
                    st.session_state.confirm_clear = False
                    st.toast("Audit log cleared", icon="🗑"); st.rerun(scope="fragment")
                if c2.button("Cancel", key="clear3"):
                    st.session_state.confirm_clear = False; st.rerun(scope="fragment")


def render_validation(run, d, active):
    tests = run["tests"]
    passed = int(tests.Passed.sum())
    section_title("🧪", "Validation & Reproducibility",
                  "Every run is checked against acceptance conditions: constraint feasibility, exact mass balance, "
                  "shortage response, optimizer dominance, stability and determinism.")
    html(f'<div class="ribbon"><span class="chip" style="border-color:{OK if passed == len(tests) else DANGER};'
         f'color:{OK if passed == len(tests) else DANGER}">{"✅" if passed == len(tests) else "❌"} {passed}/{len(tests)} test groups passing</span>'
         f'<span class="chip">Σ {int(tests.Checks.sum()):,} individual checks</span>'
         f'<span class="chip dim">run {run["fp"]} · seed {run["cfg"].seed} · {run["cfg"].horizon} days</span></div>')
    tdf = tests.copy()
    tdf["Status"] = tdf.Passed.map({True: "✅ PASS", False: "❌ FAIL"})
    st.dataframe(tdf[["Test", "Checks", "Observed", "Threshold", "Status"]],
                 use_container_width=True, hide_index=True, key="val_tbl")
    if st.button("🔁 Re-run validation checks now", key="reval"):
        run["tests"] = validate_run(run)
        p = int(run["tests"].Passed.sum())
        st.toast(f"Validation re-run: {p}/{len(run['tests'])} passed", icon="🧪")
        st.rerun(scope="fragment")
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        html(f"""
        <div class="panel"><b>Reproducibility card</b><br>
        <span class="small-note">Run ID <b>{run['fp']}</b> · seed <b>{run['cfg'].seed}</b> ·
        scenario <b>{run['cfg'].scenario}</b> · supply factor {run['cfg'].supply:.2f} ·
        heatwave +{run['cfg'].heat:.0f}% · conveyance {run['cfg'].canal:.0%} ·
        Well B fault {'day ' + str(run['cfg'].fail_day) if run['cfg'].well_fail else 'off'} ·
        urgency weight {run['cfg'].urgency:.1f} · horizon {run['cfg'].horizon} d<br>
        Same seed + same parameters ⇒ byte-identical allocations (verified by the determinism test).
        Data and decisions persist locally in <b>acequia_audit.db</b>. No telemetry, no network calls.</span></div>""")
    with c2:
        summary = strategy_summary(run)
        bundle = dict(run_id=run["fp"], config=asdict(run["cfg"]),
                      crops=run["crops"].to_dict("list"),
                      metrics=summary.to_dict("list"),
                      tests=tests.drop(columns=["Passed"]).assign(Passed=tests.Passed.astype(bool)).to_dict("list"),
                      daily={n: dict(supply=A["supply"].tolist(), allocated=A["alloc"].sum(axis=0).tolist(),
                                     demand=A["demand"].sum(axis=0).tolist(),
                                     revenue_protected=A["rev_cum"].tolist(),
                                     reservoir=A["store"].tolist())
                             for n, A in run["strats"].items()})
        st.download_button("⬇ Full run report (JSON)", json.dumps(bundle, indent=2),
                           file_name=f"acequia_run_{run['fp']}.json", mime="application/json", key="val_json")
        rows = []
        for sd in STRATS:
            A = run["strats"][sd["name"]]
            for f in range(NF):
                rows.append(dict(strategy=sd["name"], day=d + 1, field=FIELDS[f]["code"], crop=FIELDS[f]["crop"],
                                 zone=ZONES[ZF[f]]["name"], demand_m3=round(float(A["demand"][f, d]), 1),
                                 allocated_m3=round(float(A["alloc"][f, d]), 1),
                                 met_frac=round(float(A["met"][f, d]), 4), ks=round(float(A["ks"][f, d]), 3)))
        st.download_button(f"⬇ Day-{d+1} allocations, all strategies (CSV)",
                           pd.DataFrame(rows).to_csv(index=False),
                           file_name=f"allocations_day{d+1}.csv", mime="text/csv", key="val_csv")
    separation_banner()
    with st.expander("📐 Model card & assumptions"):
        st.markdown("""
- **Demand (simulated):** ETc = Kc·ET₀; stress Ks per FAO-56 depletion model; gross demand = net / application efficiency.
  Daily net requirement = ETc + recovery of depletion above RAW over 6 days, capped at 14 mm/day.
- **Soil balance:** Drₜ₊₁ = clamp(Drₜ + ETa − rain − net delivered, 0, TAW); overflow becomes deep percolation; residual asserted ≈ 0.
- **Yield / revenue:** FAO-33 linear proxy, daily loss = value·area·Ky·(1 − ETa/ETc)/H. Modeled, not measured.
- **Optimizer:** linear program (SciPy/HiGHS) maximizing Σ benefit·urgency·x − water cost, subject to per-source caps,
  per-zone conveyance, per-field demand ceilings and citrus/table-grape survival floors (35% of ETc).
- **Fairness:** Jain index over per-field demand satisfaction. **Equity vs revenue is a policy choice, surfaced not hidden.**
- **Safety:** human approval gate on every staged order (including manual camera requests); SQLite audit trail;
  simulation-only — no hardware interface exists in this build.
        """)

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar & callbacks
# ─────────────────────────────────────────────────────────────────────────────
DEFAULTS = dict(sb_scenario="Severe drought", sb_supply=0.40, sb_heat=22.0, sb_canal=1.0,
                sb_fail=True, sb_failday=9, sb_urgency=0.8, sb_horizon=30, sb_seed=7,
                sb_speed=1.2, sb_strategy="LP Optimizer", sb_autonomy="Supervised (human approves)")
NAV = ["🎥 Field Cam", "🗺️ Command", "📈 Forecast & Demand", "⚖️ Strategy Lab",
       "💧 Water Balance", "🤖 Agent & Approvals", "🧪 Validation"]


def init_state():
    for k, v in DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = v
    for k, v in dict(clock=0.0, playing=True, nav=NAV[0], decisions={}, run=None,
                     last_fp=None, boot_toasted=False, complete_toasted=False,
                     confirm_clear=False, op_note="", manual_orders=[],
                     cam_field="F05", cam_grade="Auto (scenario-linked)", cam_zoom=1.0,
                     cam_hud=True, cam_scan=True, man_vol=600).items():
        if k not in st.session_state:
            st.session_state[k] = v


def on_scenario():
    p = PRESETS.get(st.session_state.sb_scenario)
    if p:
        st.session_state.sb_supply, st.session_state.sb_heat = p


def on_custom():
    st.session_state.sb_scenario = "Custom"


def do_reset():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v
    st.session_state.pop("crop_editor", None)
    st.session_state.clock = 0.0
    st.session_state.playing = True


def do_random():
    r = random.Random()
    sc = r.choice(["Normal season", "Moderate drought", "Severe drought"])
    st.session_state.sb_scenario = sc
    st.session_state.sb_supply, st.session_state.sb_heat = PRESETS[sc]
    st.session_state.sb_supply = float(np.clip(st.session_state.sb_supply + r.uniform(-0.1, 0.1), 0.3, 1.2))
    st.session_state.sb_scenario = "Custom"
    st.session_state.sb_canal = round(r.uniform(0.7, 1.0), 2)
    st.session_state.sb_fail = r.random() < 0.6
    st.session_state.sb_failday = r.randint(5, 20)
    st.session_state.sb_seed = r.randint(0, 9999)
    st.session_state.clock = 0.0
    st.session_state.playing = True


def sidebar() -> pd.DataFrame:
    with st.sidebar:
        html("""
        <div style="display:flex;align-items:center;gap:10px;margin-bottom:4px">
        <svg width="34" height="34" viewBox="0 0 40 40"><path d="M20 3 C20 3 8 18 8 26 a12 12 0 0 0 24 0 C32 18 20 3 20 3Z"
        fill="none" stroke="#22d3ee" stroke-width="2.5"/><path d="M13 27 q7 -6 14 0 M13 31 q7 -6 14 0"
        stroke="#a3e635" stroke-width="2" fill="none"/></svg>
        <div><div class="wordmark" style="font-size:1.1rem">ACEQUIA</div>
        <div class="brand-sub" style="font-size:.55rem">Water Allocation Intelligence</div></div></div>""")
        st.caption("Verde Valley Cooperative · District 7 — 495 ha · 12 fields · 3 zones · 5 sources")
        scene = field_scene()
        with st.container(key="sidecam"):
            if scene["kind"] == "photo":
                st.image(scene["bytes"], use_container_width=True)
            else:
                html('<svg viewBox="0 0 300 130" xmlns="http://www.w3.org/2000/svg">'
                     '<rect width="300" height="70" fill="#2f8fe0"/><rect y="70" width="300" height="60" fill="#3a2a1c"/>'
                     '<path d="M0,70 L80,45 L160,70 L240,50 L300,70 Z" fill="#3f6f92"/>'
                     '<g fill="#3f9d4f"><ellipse cx="40" cy="100" rx="30" ry="10"/><ellipse cx="120" cy="105" rx="34" ry="11"/>'
                     '<ellipse cx="210" cy="100" rx="30" ry="10"/><ellipse cx="280" cy="108" rx="26" ry="9"/></g>'
                     '<rect x="30" y="30" width="8" height="60" fill="#8a949c"/><polygon points="14,26 70,16 76,40 20,50" fill="#1d5c96" stroke="#dfe8ee" stroke-width="2"/>'
                     '<rect x="22" y="52" width="26" height="22" rx="3" fill="#f2f5f4"/><text x="35" y="66" text-anchor="middle" fill="#1f7a38" font-size="6" font-weight="800">ACEQUIA</text>'
                     '<path d="M150,80 q-25,-30 -50,-12 M150,80 q25,-30 50,-12" stroke="rgba(255,255,255,.8)" stroke-width="2.5" fill="none"/>'
                     '<rect x="147" y="80" width="6" height="22" fill="#1d7fd6"/>'
                     '<rect x="230" y="38" width="42" height="76" rx="8" fill="#101418"/><rect x="234" y="44" width="34" height="64" rx="4" fill="#f4f7f5"/>'
                     '<rect x="234" y="44" width="34" height="12" fill="#1f6b35"/><rect x="238" y="88" width="26" height="10" rx="3" fill="#2e8b46"/></svg>')
        st.caption("📷 District 7 field node — live telemetry in **🎥 Field Cam**")
        st.markdown("##### 🌦️ Scenario")
        st.selectbox("Supply scenario", list(PRESETS.keys()), key="sb_scenario", on_change=on_scenario)
        st.slider("Surface supply factor (inflow & river)", 0.30, 1.20, step=0.05, key="sb_supply", on_change=on_custom,
                  help="Scales reservoir inflow and river abstraction. Environmental flow is always reserved.")
        st.slider("Heatwave intensity (+ET₀ %)", 0.0, 35.0, step=1.0, key="sb_heat", on_change=on_custom)
        st.markdown("##### 🏗️ Infrastructure")
        st.slider("Conveyance capacity (%)", 0.5, 1.0, step=0.05, key="sb_canal",
                  format="%.2f", help="Scales canal/pipeline limits for all three zones.")
        st.toggle("Simulate Well B pump failure", key="sb_fail")
        st.slider("Failure starts (day)", 2, 25, key="sb_failday", disabled=not st.session_state.sb_fail)
        st.markdown("##### 🧠 Policy")
        st.selectbox("Active allocation strategy", STRAT_NAMES, key="sb_strategy")
        st.radio("Autonomy level", ["Supervised (human approves)", "Advisory (recommend only)"], key="sb_autonomy")
        st.slider("Stress urgency weight (LP)", 0.0, 2.0, step=0.1, key="sb_urgency",
                  help="Boosts optimizer weight for fields already depleting their root zone.")
        with st.expander("🌱 Crop parameters (editable)"):
            edited = st.data_editor(
                CROPS_DEFAULT, key="crop_editor", num_rows="fixed", hide_index=True,
                disabled=["Crop", "Root (m)", "Tree floor"], use_container_width=True, height=330,
                column_config={
                    "Kc": st.column_config.NumberColumn(min_value=0.3, max_value=1.4, step=0.05, format="%.2f"),
                    "MAD": st.column_config.NumberColumn(min_value=0.2, max_value=0.8, step=0.05, format="%.2f",
                                                         help="Management allowable depletion (fraction of TAW)"),
                    "Ky": st.column_config.NumberColumn(min_value=0.5, max_value=1.5, step=0.05, format="%.2f"),
                    "Value ($/ha)": st.column_config.NumberColumn(min_value=500, max_value=20000, step=100)})
        st.markdown("##### ⏱️ Playback & reproducibility")
        st.slider("Speed (sim days / second)", 0.5, 4.0, step=0.25, key="sb_speed")
        st.slider("Horizon (days)", 14, 60, step=1, key="sb_horizon")
        st.number_input("Random seed", 0, 9999, key="sb_seed")
        c1, c2 = st.columns(2)
        c1.button("↺ Reset", on_click=do_reset, key="btn_reset")
        c2.button("🎲 Randomize", on_click=do_random, key="btn_rand")
        st.divider()
        html('<div class="small-note">🛡 SIMULATION ONLY · synthetic data · local SQLite audit · '
             'offline after install · no API keys · human approval required for any real operation.<br>'
             'Tip: save the smart-irrigation photo as <b>farm_scene.jpg</b> beside app.py to use it as the camera feed.</div>')
    return edited.copy()

# ─────────────────────────────────────────────────────────────────────────────
# Live dashboard fragment
# ─────────────────────────────────────────────────────────────────────────────

@st.fragment(run_every=TICK)
def live_dashboard():
    run = st.session_state.run
    cfg: Config = run["cfg"]
    H = cfg.horizon
    active = st.session_state.sb_strategy
    A = run["strats"][active]

    hdr, rib, prog = st.container(), st.container(), st.container()
    t = st.columns([1.1, 1, 1, 1, 1.2, 4.2])
    play_label = "⏸ Pause" if st.session_state.playing else "▶ Play"
    if t[0].button(play_label, key="tr_play"):
        st.session_state.playing = not st.session_state.playing
        if st.session_state.playing and st.session_state.clock >= H:
            st.session_state.clock = 0.0
            st.session_state.complete_toasted = False
    if t[1].button("⏮ −1d", key="tr_back"):
        st.session_state.clock = max(0.0, st.session_state.clock - 1)
        st.session_state.playing = False
    if t[2].button("+1d ⏭", key="tr_fwd"):
        st.session_state.clock = min(float(H), st.session_state.clock + 1)
        st.session_state.playing = False
    if t[3].button("⏭⏭ End", key="tr_end"):
        st.session_state.clock = float(H)
        st.session_state.playing = False
    if t[4].button("⟲ Restart", key="tr_restart"):
        st.session_state.clock = 0.0
        st.session_state.playing = True
        st.session_state.complete_toasted = False
    t[5].markdown(f'<div style="text-align:right"><span class="chip dim">speed {st.session_state.sb_speed:.2f} d/s</span> '
                  f'<span class="chip" style="border-color:{STRAT_COLOR[active]};color:{STRAT_COLOR[active]}">{active}</span></div>',
                  unsafe_allow_html=True)

    if st.session_state.playing:
        st.session_state.clock = min(float(H), st.session_state.clock + st.session_state.sb_speed * TICK)
        if st.session_state.clock >= H and not st.session_state.complete_toasted:
            st.session_state.playing = False
            st.session_state.complete_toasted = True
            st.toast("Simulation complete — compare strategies in ⚖️ Strategy Lab, or ⟲ Restart", icon="🏁")
    d = min(int(st.session_state.clock), H - 1)
    day_date = (START_DATE + timedelta(days=d)).strftime("%b %d, %Y")
    complete = st.session_state.clock >= H
    badge = ('<span class="chip" style="border-color:#a3e635;color:#a3e635">✅ RUN COMPLETE</span>' if complete else
             '<span class="chip"><span class="live-dot"></span> LIVE</span>' if st.session_state.playing else
             '<span class="chip" style="border-color:#f59e0b;color:#f59e0b">⏸ PAUSED</span>')
    with hdr:
        html(f"""
        <div class="brandbar">
          <div style="display:flex;align-items:center;gap:14px">
            <svg width="44" height="44" viewBox="0 0 40 40"><path d="M20 3 C20 3 8 18 8 26 a12 12 0 0 0 24 0 C32 18 20 3 20 3Z"
            fill="rgba(34,211,238,.12)" stroke="#22d3ee" stroke-width="2.5"/>
            <path d="M13 27 q7 -6 14 0 M13 31 q7 -6 14 0" stroke="#a3e635" stroke-width="2" fill="none"/></svg>
            <div><div class="wordmark">ACEQUIA</div><div class="brand-sub">Autonomous Water Allocation Intelligence</div></div>
          </div>
          <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">
            <span class="chip">📅 Day {d+1}/{H} · {day_date}</span>
            <span class="chip">🌡️ ET₀ {run['weather'].et0[d]:.1f} mm · {run['weather'].tmax[d]:.0f}°C</span>
            {badge}
            <span class="chip" style="border-color:#f59e0b;color:#f59e0b">🛡 SIMULATION ONLY</span>
          </div>
        </div>""")
    with rib:
        sup, dem = float(A["supply"][d]), float(A["demand"][:, d].sum())
        html(f'<div class="ribbon">'
             f'<span class="chip" style="border-color:{DANGER if cfg.supply < 0.55 else SOIL}">{cfg.scenario} · supply factor {cfg.supply:.2f}</span>'
             f'<span class="chip">Supply {sup:,.0f} m³ vs demand {dem:,.0f} m³ → {sup/dem:.0%} coverage</span>'
             f'<span class="chip">🔥 ET₀ +{cfg.heat:.0f}% heatwave</span>'
             + (f'<span class="chip" style="border-color:{DANGER};color:#f87171">⚠ Well B fault day {cfg.fail_day}–{cfg.fail_day+4}</span>' if cfg.well_fail else '')
             + f'<span class="chip dim">{run["meta"]["area"]:.0f} ha · seed {cfg.seed} · run {run["fp"]}</span></div>')
    with prog:
        st.progress(min(1.0, st.session_state.clock / H),
                    text=f"Simulation clock — Day {d+1} of {H} · {day_date}")

    met_today = float(A["alloc"][:, d].sum() / max(A["demand"][:, d].sum(), 1e-9))
    met_prev = float(A["alloc"][:, d-1].sum() / max(A["demand"][:, d-1].sum(), 1e-9)) if d else met_today
    res_pct = A["store"][d] / RES_CAP
    rev = A["rev_cum"][d] / 1000
    crit = int(A["critical"][d])

    def delta(cur, prev, inv=False):
        dd = cur - prev
        good = (dd <= 0) if inv else (dd >= 0)
        col = OK if good else "#f87171"
        arrow = "▲" if dd >= 0 else "▼"
        return f'<span style="color:{col}">{arrow} {abs(dd):,.1f}</span>'

    html('<div class="kpi-grid">'
         + kpi("RESERVOIR", f"{res_pct:.0%}", "", WATER2,
               delta(res_pct * 100, (A["store"][d-1] / RES_CAP * 100) if d else res_pct * 100),
               ring(res_pct, WATER2), "Mirador storage")
         + kpi("SUPPLY TODAY", f"{A['supply'][d]:,.0f}", "m³", WATER,
               delta(A["supply"][d], A["supply"][d-1] if d else A["supply"][d]),
               spark(A["supply"][:d+1], WATER), "all sources")
         + kpi("DEMAND TODAY", f"{A['demand'][:, d].sum():,.0f}", "m³", SOIL,
               delta(A["demand"][:, d].sum(), A["demand"][:, d-1].sum() if d else A["demand"][:, d].sum(), inv=True),
               spark(A["demand"].sum(axis=0)[:d+1], SOIL), "simulated gross")
         + kpi("DEMAND MET", f"{met_today:.0%}", "", CROP,
               delta(met_today * 100, met_prev * 100), ring(met_today, CROP), active.split()[0])
         + kpi("REVENUE PROTECTED", f"${rev:,.0f}", "k", OK,
               delta(rev, (A["rev_cum"][d-1] / 1000) if d else rev),
               spark(A["rev_cum"][:d+1] / 1000, OK), "FAO-33 modeled")
         + kpi("FIELDS CRITICAL", f"{crit}", f"/ {NF}", DANGER if crit else OK,
               delta(crit, A["critical"][d-1] if d else crit, inv=True),
               spark(A["critical"][:d+1], DANGER if crit else OK), "Ks < 0.50")
         + "</div>")

    nav = st.radio("Section", NAV, horizontal=True, label_visibility="collapsed", key="nav")
    if nav == NAV[0]:
        render_fieldcam(run, d, active)
    elif nav == NAV[1]:
        render_command(run, d, active)
    elif nav == NAV[2]:
        render_forecast(run, d, active)
    elif nav == NAV[3]:
        render_lab(run, d, active)
    elif nav == NAV[4]:
        render_balance(run, d, active)
    elif nav == NAV[5]:
        render_agent(run, d, active)
    else:
        render_validation(run, d, active)
    html('<div class="small-note" style="margin-top:18px;text-align:center">'
         'Acequia Intelligence · synthetic data · FAO-56 / FAO-33 proxies · SciPy HiGHS optimization · '
         'human approval required for any real irrigation operation · © 2026 demo build</div>')

# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    init_state()
    st.markdown(CSS, unsafe_allow_html=True)
    crops = sidebar()
    cfg = Config(scenario=st.session_state.sb_scenario, supply=float(st.session_state.sb_supply),
                 heat=float(st.session_state.sb_heat), canal=float(st.session_state.sb_canal),
                 well_fail=bool(st.session_state.sb_fail), fail_day=int(st.session_state.sb_failday),
                 urgency=float(st.session_state.sb_urgency), horizon=int(st.session_state.sb_horizon),
                 seed=int(st.session_state.sb_seed))
    fp_src = json.dumps([asdict(cfg), crops.round(4).to_dict("list")], sort_keys=True)
    fp = hashlib.sha1(fp_src.encode()).hexdigest()[:12]
    if st.session_state.run is None or st.session_state.last_fp != fp:
        first = st.session_state.run is None
        st.session_state.run = simulate(cfg, crops)
        st.session_state.last_fp = fp
        st.session_state.clock = 0.0
        st.session_state.playing = True
        st.session_state.complete_toasted = False
        db_log_run(fp, cfg)
        if first and not st.session_state.boot_toasted:
            st.session_state.boot_toasted = True
            st.toast("▶ Live drought simulation running — the field camera is streaming", icon="💧")
        elif not first:
            st.toast("Scenario updated — simulation recomputed & restarted", icon="🔁")
    st.session_state.clock = min(st.session_state.clock, float(cfg.horizon))
    live_dashboard()


main()